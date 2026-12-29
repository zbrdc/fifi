//! Resident NVFP4 and MXFP8 matrix-vector product on Metal.
//!
//! Computes `y = outer * W * x` for ModelOpt NVFP4 (4-bit E2M1 + per-16 E4M3FN scale + f32 outer)
//! and MXFP8 (8-bit E4M3FN + per-32 E8M0 scale) matrices directly over mapped safetensors buffers.

use crate::EngError;

use super::super::context::{Grid, Shared};
use super::super::frame::Frame;
use super::super::native::Binding;
use super::super::{DeviceRange, MetalContext};
use super::{RANGE_ALIGN, overlaps, require_range};

const SOURCE: &str = include_str!("../native/fp_quant_matvec.metal");
const KERNEL: &str = "fp_quant_matvec";
const KERNEL_ACT: &str = "fp_quant_softcap_swiglu";
const KERNEL_WADD: &str = "fp_quant_weighted_add";
const KERNEL_MOE_W13: &str = "fp_quant_moe_w13_swiglu";
const KERNEL_MOE_W2: &str = "fp_quant_moe_w2";
const KERNEL_MOE_REDUCE: &str = "fp_quant_moe_reduce";
const KERNEL_MOE_W13_ROUTED: &str = "fp_quant_moe_w13_swiglu_routed";
const KERNEL_MOE_W2_ROUTED: &str = "fp_quant_moe_w2_routed";
const KERNEL_MOE_REDUCE_ROUTED: &str = "fp_quant_moe_reduce_routed";
const KERNEL_MOE_W13_GROUPED_NVFP4: &str = "fp_quant_moe_w13_swiglu_grouped_nvfp4";
const KERNEL_MOE_W13_GROUPED_MXFP8: &str = "fp_quant_moe_w13_swiglu_grouped_mxfp8";
const KERNEL_MOE_W2_GROUPED_NVFP4: &str = "fp_quant_moe_w2_grouped_nvfp4";
const KERNEL_MOE_W2_GROUPED_MXFP8: &str = "fp_quant_moe_w2_grouped_mxfp8";
const KERNEL_MOE_REDUCE_GROUPED: &str = "fp_quant_moe_reduce_grouped";
const ROWS_PER_THREADGROUP: usize = 8;
const THREADGROUP_WIDTH: usize = 256;
const GROUPED_MMA_TG_WIDTH: usize = 128;
const GROUPED_MMA_ROWS_PER_TG: usize = 32;
pub(crate) const FP_QUANT_MAX_MOE_EXPERTS: usize = 32;
pub(crate) const FP_QUANT_MOE_GROUP_TILE_M: usize = 32;
pub(crate) const FP_QUANT_MOE_INACTIVE_PAIR: u32 = u32::MAX;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FpQuantMode {
    Nvfp4,
    Mxfp8,
}

impl FpQuantMode {
    const fn code(self) -> u32 {
        match self {
            Self::Nvfp4 => 0,
            Self::Mxfp8 => 1,
        }
    }

    pub(crate) const fn group_size(self) -> usize {
        match self {
            Self::Nvfp4 => 16,
            Self::Mxfp8 => 32,
        }
    }

    pub(crate) fn byte_lengths(self, rows: usize, cols: usize) -> Option<(usize, usize)> {
        let group = self.group_size();
        if rows == 0 || cols == 0 || !cols.is_multiple_of(group) {
            return None;
        }
        let elems = rows.checked_mul(cols)?;
        let code_bytes = match self {
            Self::Nvfp4 => elems / 2,
            Self::Mxfp8 => elems,
        };
        let scale_bytes = elems / group;
        Some((code_bytes, scale_bytes))
    }
}

#[derive(Clone, Copy)]
pub(crate) struct FpQuantMoeSlot {
    pub(crate) expert_id: u32,
    pub(crate) w13_outer: f32,
    pub(crate) w2_outer: f32,
    pub(crate) route_weight: f32,
}

#[derive(Clone, Copy)]
pub(crate) struct FpQuantMoeCall<'b> {
    pub(crate) w13_mode: FpQuantMode,
    pub(crate) w13_codes: DeviceRange<'b>,
    pub(crate) w13_codes_off: usize,
    pub(crate) w13_scales: DeviceRange<'b>,
    pub(crate) w13_scales_off: usize,
    pub(crate) w2_mode: FpQuantMode,
    pub(crate) w2_codes: DeviceRange<'b>,
    pub(crate) w2_codes_off: usize,
    pub(crate) w2_scales: DeviceRange<'b>,
    pub(crate) w2_scales_off: usize,
    pub(crate) n_experts: usize,
    pub(crate) n_pairs: usize,
    pub(crate) hidden: usize,
    pub(crate) caps: [f32; 2],
    pub(crate) slots: &'b [FpQuantMoeSlot],
    pub(crate) x: DeviceRange<'b>,
    pub(crate) mid: DeviceRange<'b>,
    pub(crate) y_slots: DeviceRange<'b>,
    pub(crate) out: DeviceRange<'b>,
}

/// Device-routed MoE call consuming `ids` and `weights` directly from [`Frame::router_sigmoid`].
#[derive(Clone, Copy)]
pub(crate) struct FpQuantMoeRoutedCall<'b> {
    pub(crate) w13_mode: FpQuantMode,
    pub(crate) w13_codes: DeviceRange<'b>,
    pub(crate) w13_codes_off: usize,
    pub(crate) w13_scales: DeviceRange<'b>,
    pub(crate) w13_scales_off: usize,
    pub(crate) w2_mode: FpQuantMode,
    pub(crate) w2_codes: DeviceRange<'b>,
    pub(crate) w2_codes_off: usize,
    pub(crate) w2_scales: DeviceRange<'b>,
    pub(crate) w2_scales_off: usize,
    pub(crate) n_experts: usize,
    pub(crate) n_used: usize,
    pub(crate) n_pairs: usize,
    pub(crate) hidden: usize,
    pub(crate) caps: [f32; 2],
    pub(crate) ids: DeviceRange<'b>,
    pub(crate) weights: DeviceRange<'b>,
    pub(crate) w13_outer: DeviceRange<'b>,
    pub(crate) w2_outer: DeviceRange<'b>,
    pub(crate) x: DeviceRange<'b>,
    pub(crate) mid: DeviceRange<'b>,
    pub(crate) y_slots: DeviceRange<'b>,
    pub(crate) out: DeviceRange<'b>,
}

/// One expert-major work tile of up to [`FP_QUANT_MOE_GROUP_TILE_M`] (32) token assignments
/// sharing a single `expert_id` and contiguous `tile_toks`/`mid`/`y_slots` range
/// `pair_base..pair_base+count` (matching `struct FpQuantMoeGroup` in `fp_quant_matvec.metal`,
/// 32 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct FpQuantMoeGroup {
    pub(crate) expert_id: u32,
    pub(crate) count: u32,
    pub(crate) pair_base: u32,
    pub(crate) _pad0: u32,
    pub(crate) w13_outer: f32,
    pub(crate) w2_outer: f32,
    pub(crate) _pad1: u32,
    pub(crate) _pad2: u32,
}

const _: () = assert!(std::mem::size_of::<FpQuantMoeGroup>() == 32);

impl FpQuantMoeGroup {
    pub(crate) fn write_le_bytes(self, dst: &mut Vec<u8>) {
        dst.extend_from_slice(&self.expert_id.to_le_bytes());
        dst.extend_from_slice(&self.count.to_le_bytes());
        dst.extend_from_slice(&self.pair_base.to_le_bytes());
        dst.extend_from_slice(&self._pad0.to_le_bytes());
        dst.extend_from_slice(&self.w13_outer.to_bits().to_le_bytes());
        dst.extend_from_slice(&self.w2_outer.to_bits().to_le_bytes());
        dst.extend_from_slice(&self._pad1.to_le_bytes());
        dst.extend_from_slice(&self._pad2.to_le_bytes());
    }
}

/// Per-(token, slot) reduction descriptor preserving the original slot order (8 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct FpQuantMoeTokenSlot {
    pub(crate) pair_idx: u32,
    pub(crate) route_weight: f32,
}

const _: () = assert!(std::mem::size_of::<FpQuantMoeTokenSlot>() == 8);

impl FpQuantMoeTokenSlot {
    pub(crate) fn write_le_bytes(self, dst: &mut Vec<u8>) {
        dst.extend_from_slice(&self.pair_idx.to_le_bytes());
        dst.extend_from_slice(&self.route_weight.to_bits().to_le_bytes());
    }
}

/// Expert-grouped multi-row MoE call across `n_tokens` tokens in 3 Metal dispatches total.
#[derive(Clone, Copy)]
pub(crate) struct FpQuantMoeGroupedCall<'b> {
    pub(crate) w13_mode: FpQuantMode,
    pub(crate) w13_codes: DeviceRange<'b>,
    pub(crate) w13_codes_off: usize,
    pub(crate) w13_scales: DeviceRange<'b>,
    pub(crate) w13_scales_off: usize,
    pub(crate) w2_mode: FpQuantMode,
    pub(crate) w2_codes: DeviceRange<'b>,
    pub(crate) w2_codes_off: usize,
    pub(crate) w2_scales: DeviceRange<'b>,
    pub(crate) w2_scales_off: usize,
    pub(crate) n_experts: usize,
    pub(crate) n_tokens: usize,
    pub(crate) max_used: usize,
    pub(crate) n_pairs: usize,
    pub(crate) hidden: usize,
    pub(crate) n_groups: usize,
    pub(crate) total_pairs: usize,
    pub(crate) caps: [f32; 2],
    pub(crate) x: DeviceRange<'b>,
    pub(crate) mid: DeviceRange<'b>,
    pub(crate) y_slots: DeviceRange<'b>,
    pub(crate) out: DeviceRange<'b>,
    pub(crate) groups: DeviceRange<'b>,
    pub(crate) tile_toks: DeviceRange<'b>,
    pub(crate) token_slots: DeviceRange<'b>,
}

const MOE_PARAMS_BYTES: usize = 48 + FP_QUANT_MAX_MOE_EXPERTS * 16;

#[allow(clippy::too_many_arguments)]
fn pack_moe_params(
    n_pairs: u32,
    hidden: u32,
    mode: u32,
    codes_off: u32,
    scales_off: u32,
    expert_code_stride: u32,
    expert_scale_stride: u32,
    caps: [f32; 2],
    slots: &[FpQuantMoeSlot],
) -> [u8; MOE_PARAMS_BYTES] {
    let mut out = [0u8; MOE_PARAMS_BYTES];
    let header = [
        n_pairs,
        hidden,
        slots.len() as u32,
        mode,
        codes_off,
        scales_off,
        expert_code_stride,
        expert_scale_stride,
        caps[0].to_bits(),
        caps[1].to_bits(),
        0u32,
        0u32,
    ];
    for (i, word) in header.into_iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&word.to_le_bytes());
    }
    for (i, slot) in slots.iter().enumerate() {
        let base = 48 + i * 16;
        out[base..base + 4].copy_from_slice(&slot.expert_id.to_le_bytes());
        out[base + 4..base + 8].copy_from_slice(&slot.w13_outer.to_bits().to_le_bytes());
        out[base + 8..base + 12].copy_from_slice(&slot.w2_outer.to_bits().to_le_bytes());
        out[base + 12..base + 16].copy_from_slice(&slot.route_weight.to_bits().to_le_bytes());
    }
    out
}

type MoeStrides = ((usize, usize), (usize, usize));

fn pack_moe_header(words: [u32; 12]) -> [u8; 48] {
    let mut out = [0u8; 48];
    for (i, w) in words.into_iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
    }
    out
}

#[derive(Clone, Copy)]
pub(crate) struct FpQuantMatvecCall<'b> {
    pub(crate) mode: FpQuantMode,
    pub(crate) rows: usize,
    pub(crate) cols: usize,
    pub(crate) codes: DeviceRange<'b>,
    pub(crate) codes_off: usize,
    pub(crate) scales: DeviceRange<'b>,
    pub(crate) scales_off: usize,
    pub(crate) outer: f32,
    pub(crate) x: DeviceRange<'b>,
    pub(crate) y: DeviceRange<'b>,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct FpQuantParams {
    rows: u32,
    cols: u32,
    mode: u32,
    codes_off: u32,
    scales_off: u32,
    outer: f32,
    pad0: u32,
    pad1: u32,
}

const _: () = assert!(std::mem::size_of::<FpQuantParams>() == 32);

impl FpQuantParams {
    fn bytes(self) -> [u8; 32] {
        let mut out = [0u8; 32];
        let words = [
            self.rows,
            self.cols,
            self.mode,
            self.codes_off,
            self.scales_off,
            self.outer.to_bits(),
            self.pad0,
            self.pad1,
        ];
        for (slot, word) in out.as_chunks_mut::<4>().0.iter_mut().zip(words) {
            *slot = word.to_le_bytes();
        }
        out
    }
}

struct Plan {
    bindings: [Binding; 4],
    params: FpQuantParams,
    rows: usize,
}

impl MetalContext {
    pub(crate) fn fp_quant_matvec(&self, call: FpQuantMatvecCall<'_>) -> Result<(), EngError> {
        let mut frame = self.frame();
        frame.fp_quant_matvec(call)?;
        frame.drain().map(|_| ())
    }
}

impl Frame {
    pub(crate) fn fp_quant_matvec(&mut self, call: FpQuantMatvecCall<'_>) -> Result<(), EngError> {
        let plan = plan_fp_quant_matvec(self.shared(), call)?;
        let kernel = self.shared().kernel(KERNEL, SOURCE)?;
        let grid: Grid = [
            plan.rows.div_ceil(ROWS_PER_THREADGROUP) * THREADGROUP_WIDTH,
            1,
            1,
        ];
        self.encode(
            &kernel,
            &plan.bindings,
            &plan.params.bytes(),
            grid,
            [THREADGROUP_WIDTH, 1, 1],
            1,
        )
    }

    pub(crate) fn fp_quant_softcap_swiglu(
        &mut self,
        pairs: DeviceRange<'_>,
        out: DeviceRange<'_>,
        n_pairs: usize,
        gate_cap: f32,
        up_cap: f32,
    ) -> Result<(), EngError> {
        if n_pairs == 0
            || !gate_cap.is_finite()
            || gate_cap <= 0.0
            || !up_cap.is_finite()
            || up_cap <= 0.0
        {
            return Err(EngError::BadRequest(format!(
                "invalid Metal fp_quant_softcap_swiglu params: n_pairs={n_pairs} caps=({gate_cap}, {up_cap})"
            )));
        }
        let shared = self.shared();
        require_range(shared, "pairs", &pairs, n_pairs * 8, RANGE_ALIGN)?;
        require_range(shared, "out", &out, n_pairs * 4, RANGE_ALIGN)?;
        if overlaps(&out, &pairs) {
            return Err(EngError::BadRequest(
                "fp_quant_softcap_swiglu out overlaps pairs".to_owned(),
            ));
        }
        let mut params = [0u8; 16];
        params[0..4].copy_from_slice(&(n_pairs as u32).to_le_bytes());
        params[4..8].copy_from_slice(&gate_cap.to_bits().to_le_bytes());
        params[8..12].copy_from_slice(&up_cap.to_bits().to_le_bytes());
        let kernel = shared.kernel(KERNEL_ACT, SOURCE)?;
        let tg = 256usize.min(n_pairs.next_multiple_of(32));
        let grid: Grid = [n_pairs.div_ceil(tg) * tg, 1, 1];
        self.encode(
            &kernel,
            &[pairs.binding(), out.binding()],
            &params,
            grid,
            [tg, 1, 1],
            1,
        )
    }

    pub(crate) fn fp_quant_weighted_add(
        &mut self,
        dst: DeviceRange<'_>,
        src: DeviceRange<'_>,
        len: usize,
        scale: f32,
    ) -> Result<(), EngError> {
        if len == 0 || !scale.is_finite() {
            return Err(EngError::BadRequest(format!(
                "invalid Metal fp_quant_weighted_add params: len={len} scale={scale}"
            )));
        }
        let shared = self.shared();
        require_range(shared, "dst", &dst, len * 4, RANGE_ALIGN)?;
        require_range(shared, "src", &src, len * 4, RANGE_ALIGN)?;
        if overlaps(&dst, &src) {
            return Err(EngError::BadRequest(
                "fp_quant_weighted_add dst overlaps src".to_owned(),
            ));
        }
        let mut params = [0u8; 16];
        params[0..4].copy_from_slice(&(len as u32).to_le_bytes());
        params[4..8].copy_from_slice(&scale.to_bits().to_le_bytes());
        let kernel = shared.kernel(KERNEL_WADD, SOURCE)?;
        let tg = 256usize.min(len.next_multiple_of(32));
        let grid: Grid = [len.div_ceil(tg) * tg, 1, 1];
        self.encode(
            &kernel,
            &[dst.binding(), src.binding()],
            &params,
            grid,
            [tg, 1, 1],
            1,
        )
    }

    /// Encodes all active MoE experts (`w13+softcap_swiglu`, `w2`, `reduce`) in 3 parallel
    /// multi-expert dispatches over the contiguous 3D safetensors weight stacks.
    pub(crate) fn fp_quant_moe(&mut self, call: FpQuantMoeCall<'_>) -> Result<(), EngError> {
        let n_used = call.slots.len();
        if n_used == 0
            || n_used > FP_QUANT_MAX_MOE_EXPERTS
            || call.n_experts == 0
            || call.n_pairs == 0
            || call.hidden == 0
            || !call.caps[0].is_finite()
            || call.caps[0] <= 0.0
            || !call.caps[1].is_finite()
            || call.caps[1] <= 0.0
        {
            return Err(EngError::BadRequest(format!(
                "invalid Metal fp_quant_moe geometry: n_used={n_used} n_experts={} n_pairs={} hidden={} caps={:?}",
                call.n_experts, call.n_pairs, call.hidden, call.caps
            )));
        }
        let Some((w13_cstride, w13_sstride)) =
            call.w13_mode.byte_lengths(call.n_pairs * 2, call.hidden)
        else {
            return Err(EngError::BadRequest(format!(
                "invalid Metal fp_quant_moe w13 geometry {:?} {}x{}",
                call.w13_mode,
                call.n_pairs * 2,
                call.hidden
            )));
        };
        let Some((w2_cstride, w2_sstride)) = call.w2_mode.byte_lengths(call.hidden, call.n_pairs)
        else {
            return Err(EngError::BadRequest(format!(
                "invalid Metal fp_quant_moe w2 geometry {:?} {}x{}",
                call.w2_mode, call.hidden, call.n_pairs
            )));
        };
        for slot in call.slots {
            if (slot.expert_id as usize) >= call.n_experts
                || !slot.w13_outer.is_finite()
                || !slot.w2_outer.is_finite()
                || !slot.route_weight.is_finite()
            {
                return Err(EngError::BadRequest(format!(
                    "invalid Metal fp_quant_moe slot: id={} n_experts={}",
                    slot.expert_id, call.n_experts
                )));
            }
        }
        let w13_cneed = call
            .w13_codes_off
            .checked_add(w13_cstride.checked_mul(call.n_experts).ok_or_else(|| {
                EngError::BadRequest("fp_quant_moe w13 codes overflow".to_owned())
            })?)
            .ok_or_else(|| {
                EngError::BadRequest("fp_quant_moe w13 codes off overflow".to_owned())
            })?;
        let w13_sneed = call
            .w13_scales_off
            .checked_add(w13_sstride.checked_mul(call.n_experts).ok_or_else(|| {
                EngError::BadRequest("fp_quant_moe w13 scales overflow".to_owned())
            })?)
            .ok_or_else(|| {
                EngError::BadRequest("fp_quant_moe w13 scales off overflow".to_owned())
            })?;
        let w2_cneed = call
            .w2_codes_off
            .checked_add(
                w2_cstride.checked_mul(call.n_experts).ok_or_else(|| {
                    EngError::BadRequest("fp_quant_moe w2 codes overflow".to_owned())
                })?,
            )
            .ok_or_else(|| EngError::BadRequest("fp_quant_moe w2 codes off overflow".to_owned()))?;
        let w2_sneed = call
            .w2_scales_off
            .checked_add(w2_sstride.checked_mul(call.n_experts).ok_or_else(|| {
                EngError::BadRequest("fp_quant_moe w2 scales overflow".to_owned())
            })?)
            .ok_or_else(|| {
                EngError::BadRequest("fp_quant_moe w2 scales off overflow".to_owned())
            })?;
        let x_need = call.hidden * 4;
        let mid_need = n_used * call.n_pairs * 4;
        let yslots_need = n_used * call.hidden * 4;
        let out_need = call.hidden * 4;

        let shared = self.shared();
        require_range(shared, "w13_codes", &call.w13_codes, w13_cneed, RANGE_ALIGN)?;
        require_range(
            shared,
            "w13_scales",
            &call.w13_scales,
            w13_sneed,
            RANGE_ALIGN,
        )?;
        require_range(shared, "w2_codes", &call.w2_codes, w2_cneed, RANGE_ALIGN)?;
        require_range(shared, "w2_scales", &call.w2_scales, w2_sneed, RANGE_ALIGN)?;
        require_range(shared, "x", &call.x, x_need, RANGE_ALIGN)?;
        require_range(shared, "mid", &call.mid, mid_need, RANGE_ALIGN)?;
        require_range(shared, "y_slots", &call.y_slots, yslots_need, RANGE_ALIGN)?;
        require_range(shared, "out", &call.out, out_need, RANGE_ALIGN)?;
        if overlaps(&call.mid, &call.x)
            || overlaps(&call.y_slots, &call.mid)
            || overlaps(&call.out, &call.y_slots)
        {
            return Err(EngError::BadRequest(
                "Metal fp_quant_moe scratch/output buffers overlap".to_owned(),
            ));
        }

        let w13_params = pack_moe_params(
            call.n_pairs as u32,
            call.hidden as u32,
            call.w13_mode.code(),
            call.w13_codes_off as u32,
            call.w13_scales_off as u32,
            w13_cstride as u32,
            w13_sstride as u32,
            call.caps,
            call.slots,
        );
        let w2_params = pack_moe_params(
            call.n_pairs as u32,
            call.hidden as u32,
            call.w2_mode.code(),
            call.w2_codes_off as u32,
            call.w2_scales_off as u32,
            w2_cstride as u32,
            w2_sstride as u32,
            call.caps,
            call.slots,
        );

        let k_w13 = shared.kernel(KERNEL_MOE_W13, SOURCE)?;
        let k_w2 = shared.kernel(KERNEL_MOE_W2, SOURCE)?;
        let k_red = shared.kernel(KERNEL_MOE_REDUCE, SOURCE)?;

        self.encode(
            &k_w13,
            &[
                call.w13_codes.binding(),
                call.w13_scales.binding(),
                call.x.binding(),
                call.mid.binding(),
            ],
            &w13_params,
            [
                call.n_pairs.div_ceil(ROWS_PER_THREADGROUP) * THREADGROUP_WIDTH,
                n_used,
                1,
            ],
            [THREADGROUP_WIDTH, 1, 1],
            1,
        )?;
        self.encode(
            &k_w2,
            &[
                call.w2_codes.binding(),
                call.w2_scales.binding(),
                call.mid.binding(),
                call.y_slots.binding(),
            ],
            &w2_params,
            [
                call.hidden.div_ceil(ROWS_PER_THREADGROUP) * THREADGROUP_WIDTH,
                n_used,
                1,
            ],
            [THREADGROUP_WIDTH, 1, 1],
            1,
        )?;
        let tg_red = 256usize.min(call.hidden.next_multiple_of(32));
        self.encode(
            &k_red,
            &[call.y_slots.binding(), call.out.binding()],
            &w2_params,
            [call.hidden.div_ceil(tg_red) * tg_red, 1, 1],
            [tg_red, 1, 1],
            1,
        )
    }

    /// Encodes device-routed MoE (`w13+softcap_swiglu`, `w2`, `reduce`) reading `ids`/`weights`
    /// directly from [`Frame::router_sigmoid`] without a host roundtrip.
    pub(crate) fn fp_quant_moe_routed(
        &mut self,
        call: FpQuantMoeRoutedCall<'_>,
    ) -> Result<(), EngError> {
        let n_used = call.n_used;
        if n_used == 0
            || n_used > FP_QUANT_MAX_MOE_EXPERTS
            || call.n_experts == 0
            || call.n_pairs == 0
            || call.hidden == 0
            || !call.caps[0].is_finite()
            || call.caps[0] <= 0.0
            || !call.caps[1].is_finite()
            || call.caps[1] <= 0.0
        {
            return Err(EngError::BadRequest(format!(
                "invalid Metal fp_quant_moe_routed geometry: n_used={n_used} n_experts={} n_pairs={} hidden={}",
                call.n_experts, call.n_pairs, call.hidden
            )));
        }
        let Some((w13_cstride, w13_sstride)) =
            call.w13_mode.byte_lengths(call.n_pairs * 2, call.hidden)
        else {
            return Err(EngError::BadRequest(
                "invalid Metal fp_quant_moe_routed w13 geometry".to_owned(),
            ));
        };
        let Some((w2_cstride, w2_sstride)) = call.w2_mode.byte_lengths(call.hidden, call.n_pairs)
        else {
            return Err(EngError::BadRequest(
                "invalid Metal fp_quant_moe_routed w2 geometry".to_owned(),
            ));
        };
        let shared = self.shared();
        require_range(
            shared,
            "w13_codes",
            &call.w13_codes,
            call.w13_codes_off + w13_cstride * call.n_experts,
            RANGE_ALIGN,
        )?;
        require_range(
            shared,
            "w13_scales",
            &call.w13_scales,
            call.w13_scales_off + w13_sstride * call.n_experts,
            RANGE_ALIGN,
        )?;
        require_range(
            shared,
            "w2_codes",
            &call.w2_codes,
            call.w2_codes_off + w2_cstride * call.n_experts,
            RANGE_ALIGN,
        )?;
        require_range(
            shared,
            "w2_scales",
            &call.w2_scales,
            call.w2_scales_off + w2_sstride * call.n_experts,
            RANGE_ALIGN,
        )?;
        require_range(shared, "ids", &call.ids, n_used * 4, RANGE_ALIGN)?;
        require_range(shared, "weights", &call.weights, n_used * 4, RANGE_ALIGN)?;
        require_range(
            shared,
            "w13_outer",
            &call.w13_outer,
            call.n_experts * 4,
            RANGE_ALIGN,
        )?;
        require_range(
            shared,
            "w2_outer",
            &call.w2_outer,
            call.n_experts * 4,
            RANGE_ALIGN,
        )?;
        require_range(shared, "x", &call.x, call.hidden * 4, RANGE_ALIGN)?;
        require_range(
            shared,
            "mid",
            &call.mid,
            n_used * call.n_pairs * 4,
            RANGE_ALIGN,
        )?;
        require_range(
            shared,
            "y_slots",
            &call.y_slots,
            n_used * call.hidden * 4,
            RANGE_ALIGN,
        )?;
        require_range(shared, "out", &call.out, call.hidden * 4, RANGE_ALIGN)?;
        if overlaps(&call.mid, &call.x)
            || overlaps(&call.y_slots, &call.mid)
            || overlaps(&call.out, &call.y_slots)
        {
            return Err(EngError::BadRequest(
                "Metal fp_quant_moe_routed scratch/output buffers overlap".to_owned(),
            ));
        }

        let w13_p = pack_moe_header([
            call.n_pairs as u32,
            call.hidden as u32,
            n_used as u32,
            call.w13_mode.code(),
            call.w13_codes_off as u32,
            call.w13_scales_off as u32,
            w13_cstride as u32,
            w13_sstride as u32,
            call.caps[0].to_bits(),
            call.caps[1].to_bits(),
            call.n_experts as u32,
            0u32,
        ]);
        let w2_p = pack_moe_header([
            call.n_pairs as u32,
            call.hidden as u32,
            n_used as u32,
            call.w2_mode.code(),
            call.w2_codes_off as u32,
            call.w2_scales_off as u32,
            w2_cstride as u32,
            w2_sstride as u32,
            call.caps[0].to_bits(),
            call.caps[1].to_bits(),
            call.n_experts as u32,
            0u32,
        ]);
        let k_w13 = shared.kernel(KERNEL_MOE_W13_ROUTED, SOURCE)?;
        let k_w2 = shared.kernel(KERNEL_MOE_W2_ROUTED, SOURCE)?;
        let k_red = shared.kernel(KERNEL_MOE_REDUCE_ROUTED, SOURCE)?;
        self.encode(
            &k_w13,
            &[
                call.w13_codes.binding(),
                call.w13_scales.binding(),
                call.x.binding(),
                call.mid.binding(),
                call.ids.binding(),
                call.weights.binding(),
                call.w13_outer.binding(),
                call.w2_outer.binding(),
            ],
            &w13_p,
            [
                call.n_pairs.div_ceil(ROWS_PER_THREADGROUP) * THREADGROUP_WIDTH,
                n_used,
                1,
            ],
            [THREADGROUP_WIDTH, 1, 1],
            1,
        )?;
        self.encode(
            &k_w2,
            &[
                call.w2_codes.binding(),
                call.w2_scales.binding(),
                call.mid.binding(),
                call.y_slots.binding(),
                call.ids.binding(),
                call.weights.binding(),
                call.w13_outer.binding(),
                call.w2_outer.binding(),
            ],
            &w2_p,
            [
                call.hidden.div_ceil(ROWS_PER_THREADGROUP) * THREADGROUP_WIDTH,
                n_used,
                1,
            ],
            [THREADGROUP_WIDTH, 1, 1],
            1,
        )?;
        let tg_red = 256usize.min(call.hidden.next_multiple_of(32));
        self.encode(
            &k_red,
            &[
                call.y_slots.binding(),
                call.out.binding(),
                call.ids.binding(),
                call.weights.binding(),
                call.w13_outer.binding(),
                call.w2_outer.binding(),
            ],
            &w2_p,
            [call.hidden.div_ceil(tg_red) * tg_red, 1, 1],
            [tg_red, 1, 1],
            1,
        )
    }

    /// Encodes expert-grouped multi-row MoE (`w13+softcap_swiglu`, `w2`, `reduce`) across
    /// `n_tokens` tokens in 3 Metal dispatches total, reading each active expert tile's quantized
    /// weights once for up to [`FP_QUANT_MOE_GROUP_TILE_M`] tokens.
    pub(crate) fn fp_quant_moe_grouped(
        &mut self,
        call: FpQuantMoeGroupedCall<'_>,
    ) -> Result<(), EngError> {
        let ((w13_cstride, w13_sstride), (w2_cstride, w2_sstride)) =
            validate_fp_quant_moe_grouped(self.shared(), &call)?;
        let w13_p = pack_moe_header([
            call.n_pairs as u32,
            call.hidden as u32,
            call.n_groups as u32,
            call.w13_mode.code(),
            call.w13_codes_off as u32,
            call.w13_scales_off as u32,
            w13_cstride as u32,
            w13_sstride as u32,
            call.caps[0].to_bits(),
            call.caps[1].to_bits(),
            call.n_tokens as u32,
            call.max_used as u32,
        ]);
        let w2_p = pack_moe_header([
            call.n_pairs as u32,
            call.hidden as u32,
            call.n_groups as u32,
            call.w2_mode.code(),
            call.w2_codes_off as u32,
            call.w2_scales_off as u32,
            w2_cstride as u32,
            w2_sstride as u32,
            call.caps[0].to_bits(),
            call.caps[1].to_bits(),
            call.n_tokens as u32,
            call.max_used as u32,
        ]);
        self.encode_fp_quant_moe_grouped_passes(&call, &w13_p, &w2_p)
    }

    fn encode_fp_quant_moe_grouped_passes(
        &mut self,
        call: &FpQuantMoeGroupedCall<'_>,
        w13_p: &[u8; 48],
        w2_p: &[u8; 48],
    ) -> Result<(), EngError> {
        let shared = self.shared();
        let active_kernels = if call.n_groups > 0 {
            let w13_name = match call.w13_mode {
                FpQuantMode::Nvfp4 => KERNEL_MOE_W13_GROUPED_NVFP4,
                FpQuantMode::Mxfp8 => KERNEL_MOE_W13_GROUPED_MXFP8,
            };
            let w2_name = match call.w2_mode {
                FpQuantMode::Nvfp4 => KERNEL_MOE_W2_GROUPED_NVFP4,
                FpQuantMode::Mxfp8 => KERNEL_MOE_W2_GROUPED_MXFP8,
            };
            Some((
                shared.kernel(w13_name, SOURCE)?,
                shared.kernel(w2_name, SOURCE)?,
            ))
        } else {
            None
        };
        let k_red = shared.kernel(KERNEL_MOE_REDUCE_GROUPED, SOURCE)?;
        if let Some((k_w13, k_w2)) = active_kernels {
            self.encode(
                &k_w13,
                &[
                    call.w13_codes.binding(),
                    call.w13_scales.binding(),
                    call.x.binding(),
                    call.mid.binding(),
                    call.groups.binding(),
                    call.tile_toks.binding(),
                ],
                w13_p,
                [
                    call.n_pairs.div_ceil(GROUPED_MMA_ROWS_PER_TG / 2) * GROUPED_MMA_TG_WIDTH,
                    call.n_groups,
                    1,
                ],
                [GROUPED_MMA_TG_WIDTH, 1, 1],
                1,
            )?;
            self.encode(
                &k_w2,
                &[
                    call.w2_codes.binding(),
                    call.w2_scales.binding(),
                    call.mid.binding(),
                    call.y_slots.binding(),
                    call.groups.binding(),
                ],
                w2_p,
                [
                    call.hidden.div_ceil(GROUPED_MMA_ROWS_PER_TG) * GROUPED_MMA_TG_WIDTH,
                    call.n_groups,
                    1,
                ],
                [GROUPED_MMA_TG_WIDTH, 1, 1],
                1,
            )?;
        }
        let tg_red = 256usize.min(call.hidden.next_multiple_of(32));
        self.encode(
            &k_red,
            &[
                call.y_slots.binding(),
                call.out.binding(),
                call.token_slots.binding(),
            ],
            w2_p,
            [call.hidden.div_ceil(tg_red) * tg_red, call.n_tokens, 1],
            [tg_red, 1, 1],
            1,
        )
    }
}

fn validate_moe_grouped_geometry(call: &FpQuantMoeGroupedCall<'_>) -> Result<MoeStrides, EngError> {
    if call.n_tokens == 0
        || call.max_used == 0
        || call.n_experts == 0
        || call.n_pairs == 0
        || call.hidden == 0
        || !call.caps[0].is_finite()
        || call.caps[0] <= 0.0
        || !call.caps[1].is_finite()
        || call.caps[1] <= 0.0
    {
        return Err(EngError::BadRequest(format!(
            "invalid Metal fp_quant_moe_grouped geometry: n_tokens={} max_used={} n_experts={} n_pairs={} hidden={} caps={:?}",
            call.n_tokens, call.max_used, call.n_experts, call.n_pairs, call.hidden, call.caps
        )));
    }
    let Some((w13_cstride, w13_sstride)) =
        call.w13_mode.byte_lengths(call.n_pairs * 2, call.hidden)
    else {
        return Err(EngError::BadRequest(format!(
            "invalid Metal fp_quant_moe_grouped w13 geometry {:?} {}x{}",
            call.w13_mode,
            call.n_pairs * 2,
            call.hidden
        )));
    };
    let Some((w2_cstride, w2_sstride)) = call.w2_mode.byte_lengths(call.hidden, call.n_pairs)
    else {
        return Err(EngError::BadRequest(format!(
            "invalid Metal fp_quant_moe_grouped w2 geometry {:?} {}x{}",
            call.w2_mode, call.hidden, call.n_pairs
        )));
    };
    Ok(((w13_cstride, w13_sstride), (w2_cstride, w2_sstride)))
}

fn validate_moe_grouped_ranges(
    shared: &Shared,
    call: &FpQuantMoeGroupedCall<'_>,
    strides: MoeStrides,
) -> Result<(), EngError> {
    let ((w13_cstride, w13_sstride), (w2_cstride, w2_sstride)) = strides;
    require_range(
        shared,
        "w13_codes",
        &call.w13_codes,
        call.w13_codes_off + w13_cstride * call.n_experts,
        RANGE_ALIGN,
    )?;
    require_range(
        shared,
        "w13_scales",
        &call.w13_scales,
        call.w13_scales_off + w13_sstride * call.n_experts,
        RANGE_ALIGN,
    )?;
    require_range(
        shared,
        "w2_codes",
        &call.w2_codes,
        call.w2_codes_off + w2_cstride * call.n_experts,
        RANGE_ALIGN,
    )?;
    require_range(
        shared,
        "w2_scales",
        &call.w2_scales,
        call.w2_scales_off + w2_sstride * call.n_experts,
        RANGE_ALIGN,
    )?;
    require_range(
        shared,
        "x",
        &call.x,
        call.n_tokens * call.hidden * 4,
        RANGE_ALIGN,
    )?;
    require_range(
        shared,
        "out",
        &call.out,
        call.n_tokens * call.hidden * 4,
        RANGE_ALIGN,
    )?;
    require_range(
        shared,
        "token_slots",
        &call.token_slots,
        call.n_tokens * call.max_used * std::mem::size_of::<FpQuantMoeTokenSlot>(),
        RANGE_ALIGN,
    )?;
    Ok(())
}

fn validate_moe_grouped_scratch(
    shared: &Shared,
    call: &FpQuantMoeGroupedCall<'_>,
) -> Result<(), EngError> {
    if call.n_groups > 0 {
        require_range(
            shared,
            "mid",
            &call.mid,
            call.total_pairs * call.n_pairs * 4,
            RANGE_ALIGN,
        )?;
        require_range(
            shared,
            "y_slots",
            &call.y_slots,
            call.total_pairs * call.hidden * 4,
            RANGE_ALIGN,
        )?;
        require_range(
            shared,
            "groups",
            &call.groups,
            call.n_groups * std::mem::size_of::<FpQuantMoeGroup>(),
            RANGE_ALIGN,
        )?;
        require_range(
            shared,
            "tile_toks",
            &call.tile_toks,
            call.total_pairs * 4,
            RANGE_ALIGN,
        )?;
        if overlaps(&call.mid, &call.x)
            || overlaps(&call.y_slots, &call.mid)
            || overlaps(&call.out, &call.y_slots)
        {
            return Err(EngError::BadRequest(
                "Metal fp_quant_moe_grouped scratch/output buffers overlap".to_owned(),
            ));
        }
    }
    Ok(())
}

fn validate_fp_quant_moe_grouped(
    shared: &Shared,
    call: &FpQuantMoeGroupedCall<'_>,
) -> Result<MoeStrides, EngError> {
    let strides = validate_moe_grouped_geometry(call)?;
    validate_moe_grouped_ranges(shared, call, strides)?;
    validate_moe_grouped_scratch(shared, call)?;
    if call
        .n_tokens
        .checked_mul(call.hidden)
        .is_none_or(|n| n > u32::MAX as usize)
        || call
            .total_pairs
            .checked_mul(call.n_pairs)
            .is_none_or(|n| n > u32::MAX as usize)
    {
        return Err(EngError::BadRequest(
            "Metal fp_quant_moe_grouped activation index exceeds u32".to_owned(),
        ));
    }
    Ok(strides)
}

fn plan_fp_quant_matvec(shared: &Shared, call: FpQuantMatvecCall<'_>) -> Result<Plan, EngError> {
    let Some((code_bytes, scale_bytes)) = call.mode.byte_lengths(call.rows, call.cols) else {
        return Err(EngError::BadRequest(format!(
            "invalid Metal fp_quant_matvec geometry: {:?} {}x{}",
            call.mode, call.rows, call.cols
        )));
    };
    if !call.outer.is_finite() {
        return Err(EngError::BadRequest(format!(
            "Metal fp_quant_matvec outer scale must be finite, got {}",
            call.outer
        )));
    }
    let code_need = call
        .codes_off
        .checked_add(code_bytes)
        .ok_or_else(|| EngError::BadRequest("fp_quant_matvec codes offset overflows".to_owned()))?;
    let scale_need = call.scales_off.checked_add(scale_bytes).ok_or_else(|| {
        EngError::BadRequest("fp_quant_matvec scales offset overflows".to_owned())
    })?;
    let x_need = call
        .cols
        .checked_mul(4)
        .ok_or_else(|| EngError::BadRequest("fp_quant_matvec x size overflows".to_owned()))?;
    let y_need = call
        .rows
        .checked_mul(4)
        .ok_or_else(|| EngError::BadRequest("fp_quant_matvec y size overflows".to_owned()))?;

    require_range(shared, "codes", &call.codes, code_need, RANGE_ALIGN)?;
    require_range(shared, "scales", &call.scales, scale_need, RANGE_ALIGN)?;
    require_range(shared, "x", &call.x, x_need, RANGE_ALIGN)?;
    require_range(shared, "y", &call.y, y_need, RANGE_ALIGN)?;
    if overlaps(&call.y, &call.x)
        || overlaps(&call.y, &call.codes)
        || overlaps(&call.y, &call.scales)
    {
        return Err(EngError::BadRequest(
            "Metal fp_quant_matvec output overlaps input".to_owned(),
        ));
    }

    let rows = u32::try_from(call.rows)
        .map_err(|_| EngError::BadRequest("fp_quant_matvec rows overflow u32".to_owned()))?;
    let cols = u32::try_from(call.cols)
        .map_err(|_| EngError::BadRequest("fp_quant_matvec cols overflow u32".to_owned()))?;
    let codes_off = u32::try_from(call.codes_off)
        .map_err(|_| EngError::BadRequest("fp_quant_matvec codes_off overflows u32".to_owned()))?;
    let scales_off = u32::try_from(call.scales_off)
        .map_err(|_| EngError::BadRequest("fp_quant_matvec scales_off overflows u32".to_owned()))?;

    Ok(Plan {
        bindings: [
            call.codes.binding(),
            call.scales.binding(),
            call.x.binding(),
            call.y.binding(),
        ],
        params: FpQuantParams {
            rows,
            cols,
            mode: call.mode.code(),
            codes_off,
            scales_off,
            outer: call.outer,
            pad0: 0,
            pad1: 0,
        },
        rows: call.rows,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::nvfp4::E4M3_VALUES;

    const E2M1: [f32; 16] = [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ];

    fn read_f32(buf: &super::super::super::DeviceBuffer, n: usize) -> Vec<f32> {
        let raw = buf.read(0, n * 4).expect("read");
        raw.as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect()
    }

    #[test]
    fn metal_fp_quant_matvec_matches_cpu_for_nvfp4_and_mxfp8() {
        let ctx = MetalContext::new().expect("metal context");
        let rows = 17usize;
        // 544 = 34*16 = 17*32: exercises multi-wave SIMD loop and tail groups for both NVFP4 and MXFP8.
        let cols = 544usize;
        let x: Vec<f32> = (0..cols).map(|i| ((i % 11) as f32 - 5.0) * 0.13).collect();
        let x_bytes: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
        let x_buf = ctx.upload(&x_bytes).expect("upload x");
        let y_buf = ctx.allocate(rows * 4).expect("alloc y");

        // 1. NVFP4 with nonzero sub-word offset (codes_off = 3, scales_off = 1).
        let outer = 0.375f32;
        let mut codes = vec![0u8; 3];
        let mut scales = vec![0u8; 1];
        let mut expected = vec![0.0f32; rows];
        for (r, exp_slot) in expected.iter_mut().enumerate() {
            let mut sum = 0.0f32;
            for g in 0..(cols / 16) {
                let sc_byte = 0x30u8 + (((r * 7 + g * 5) % 24) as u8);
                scales.push(sc_byte);
                let sc = E4M3_VALUES[sc_byte as usize];
                let mut gdot = 0.0f32;
                for b in 0..8 {
                    let lo = ((r * 3 + g * 5 + b) % 16) as u8;
                    let hi = ((r * 5 + g * 3 + b * 7 + 1) % 16) as u8;
                    codes.push(lo | (hi << 4));
                    gdot += E2M1[lo as usize] * x[g * 16 + b * 2];
                    gdot += E2M1[hi as usize] * x[g * 16 + b * 2 + 1];
                }
                sum += sc * gdot;
            }
            *exp_slot = sum * outer;
        }
        codes.resize(codes.len().next_multiple_of(4), 0);
        scales.resize(scales.len().next_multiple_of(4), 0);
        let c_buf = ctx.upload(&codes).expect("upload nvfp4 codes");
        let s_buf = ctx.upload(&scales).expect("upload nvfp4 scales");
        ctx.fp_quant_matvec(FpQuantMatvecCall {
            mode: FpQuantMode::Nvfp4,
            rows,
            cols,
            codes: c_buf.range(0, c_buf.bytes()).expect("c range"),
            codes_off: 3,
            scales: s_buf.range(0, s_buf.bytes()).expect("s range"),
            scales_off: 1,
            outer,
            x: x_buf.range(0, cols * 4).expect("x range"),
            y: y_buf.range(0, rows * 4).expect("y range"),
        })
        .expect("nvfp4 matvec");
        let got = read_f32(&y_buf, rows);
        for (r, (&g, &e)) in got.iter().zip(&expected).enumerate() {
            assert!(
                (g - e).abs() <= 1e-4_f32.max(e.abs() * 1e-4),
                "nvfp4 row {r}: got {g}, expected {e}"
            );
        }

        // 2. MXFP8
        let mut codes8 = Vec::new();
        let mut scales8 = Vec::new();
        let mut expected8 = vec![0.0f32; rows];
        for (r, exp_slot) in expected8.iter_mut().enumerate() {
            let mut sum = 0.0f32;
            for g in 0..(cols / 32) {
                let sc_byte = 125u8 + (((r + g) % 5) as u8);
                scales8.push(sc_byte);
                let sc = f32::from_bits(u32::from(sc_byte) << 23);
                let mut gdot = 0.0f32;
                for i in 0..32 {
                    let w_byte = 0x20u8 + (((r * 13 + g * 7 + i * 3) % 64) as u8);
                    codes8.push(w_byte);
                    gdot += E4M3_VALUES[w_byte as usize] * x[g * 32 + i];
                }
                sum += sc * gdot;
            }
            *exp_slot = sum;
        }
        codes8.resize(codes8.len().next_multiple_of(4), 0);
        scales8.resize(scales8.len().next_multiple_of(4), 0);
        let c8_buf = ctx.upload(&codes8).expect("upload mxfp8 codes");
        let s8_buf = ctx.upload(&scales8).expect("upload mxfp8 scales");
        ctx.fp_quant_matvec(FpQuantMatvecCall {
            mode: FpQuantMode::Mxfp8,
            rows,
            cols,
            codes: c8_buf.range(0, c8_buf.bytes()).expect("c8 range"),
            codes_off: 0,
            scales: s8_buf.range(0, s8_buf.bytes()).expect("s8 range"),
            scales_off: 0,
            outer: 1.0,
            x: x_buf.range(0, cols * 4).expect("x range"),
            y: y_buf.range(0, rows * 4).expect("y range"),
        })
        .expect("mxfp8 matvec");
        let got8 = read_f32(&y_buf, rows);
        for (r, (&g, &e)) in got8.iter().zip(&expected8).enumerate() {
            assert!(
                (g - e).abs() <= 1e-4_f32.max(e.abs() * 1e-4),
                "mxfp8 row {r}: got {g}, expected {e}"
            );
        }
    }

    #[test]
    fn metal_fp_quant_softcap_swiglu_and_weighted_add_match_cpu() {
        let ctx = MetalContext::new().expect("metal context");
        let n_pairs = 517usize;
        let gate_cap = 30.0f32;
        let up_cap = 25.0f32;
        let pairs: Vec<f32> = (0..n_pairs * 2)
            .map(|i| (((i * 29 + 7) % 101) as f32 - 50.0) * 0.35)
            .collect();
        let pairs_bytes: Vec<u8> = pairs.iter().flat_map(|v| v.to_le_bytes()).collect();
        let pairs_buf = ctx.upload(&pairs_bytes).expect("upload pairs");
        let act_buf = ctx.allocate(n_pairs * 4).expect("alloc act");

        let dst_init: Vec<f32> = (0..n_pairs).map(|i| (i as f32) * 0.01 - 2.0).collect();
        let dst_bytes: Vec<u8> = dst_init.iter().flat_map(|v| v.to_le_bytes()).collect();
        let dst_buf = ctx.upload(&dst_bytes).expect("upload dst");
        let scale = 0.4375f32;

        let mut frame = ctx.frame();
        frame
            .fp_quant_softcap_swiglu(
                pairs_buf.range(0, n_pairs * 8).expect("pairs range"),
                act_buf.range(0, n_pairs * 4).expect("act range"),
                n_pairs,
                gate_cap,
                up_cap,
            )
            .expect("encode softcap swiglu");
        frame
            .fp_quant_weighted_add(
                dst_buf.range(0, n_pairs * 4).expect("dst range"),
                act_buf.range(0, n_pairs * 4).expect("src range"),
                n_pairs,
                scale,
            )
            .expect("encode weighted add");
        frame.drain().expect("drain frame");

        let got_act = read_f32(&act_buf, n_pairs);
        let got_dst = read_f32(&dst_buf, n_pairs);
        for i in 0..n_pairs {
            let g_in = pairs[i * 2];
            let u_in = pairs[i * 2 + 1];
            let g = gate_cap * (g_in / gate_cap).tanh();
            let u = up_cap * (u_in / up_cap).tanh();
            let want_act = g * (1.0 / (1.0 + (-g_in).exp())) * u;
            let want_dst = dst_init[i] + scale * want_act;
            assert!(
                (got_act[i] - want_act).abs() <= 1e-5 * want_act.abs().max(1.0),
                "softcap_swiglu[{i}]: got {} want {want_act}",
                got_act[i]
            );
            assert!(
                (got_dst[i] - want_dst).abs() <= 1e-5 * want_dst.abs().max(1.0),
                "weighted_add[{i}]: got {} want {want_dst}",
                got_dst[i]
            );
        }
    }

    #[test]
    fn metal_fp_quant_moe_fused_matches_per_expert_bit_for_bit() {
        let ctx = MetalContext::new().expect("metal context");
        let n_experts = 5usize;
        let hidden = 128usize;
        let n_pairs = 64usize;
        let caps = [30.0f32, 25.0f32];
        let x: Vec<f32> = (0..hidden)
            .map(|i| (((i * 19 + 3) % 29) as f32 - 14.0) * 0.08)
            .collect();
        let x_bytes: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
        let x_buf = ctx.upload(&x_bytes).expect("upload x");

        let slots = [
            FpQuantMoeSlot {
                expert_id: 3,
                w13_outer: 0.25,
                w2_outer: 0.5,
                route_weight: 0.4,
            },
            FpQuantMoeSlot {
                expert_id: 0,
                w13_outer: 0.0, // skipped zero-outer slot
                w2_outer: 0.5,
                route_weight: 0.2,
            },
            FpQuantMoeSlot {
                expert_id: 4,
                w13_outer: 0.375,
                w2_outer: 0.125,
                route_weight: 0.35,
            },
            FpQuantMoeSlot {
                expert_id: 1,
                w13_outer: 0.5,
                w2_outer: 0.25,
                route_weight: 0.25,
            },
        ];

        for mode in [FpQuantMode::Nvfp4, FpQuantMode::Mxfp8] {
            let (w13_cs, w13_ss) = mode.byte_lengths(n_pairs * 2, hidden).unwrap();
            let (w2_cs, w2_ss) = mode.byte_lengths(hidden, n_pairs).unwrap();
            let mut state = 0x1234_5678_9abc_def0u64 ^ (mode.code() as u64);
            let mut next_u8 = || -> u8 {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                (state >> 24) as u8
            };
            let mut make_stack = |n_bytes: usize, off: usize, is_scale: bool| {
                let mut v = vec![0u8; off];
                for _ in 0..n_bytes {
                    let b = next_u8();
                    v.push(if is_scale {
                        match mode {
                            FpQuantMode::Nvfp4 => 0x28 + (b % 28),
                            FpQuantMode::Mxfp8 => 124 + (b % 7),
                        }
                    } else if mode == FpQuantMode::Mxfp8 {
                        0x18 + (b % 48)
                    } else {
                        b
                    });
                }
                v.resize(v.len().next_multiple_of(4), 0);
                v
            };

            let w13_c = ctx
                .upload(&make_stack(n_experts * w13_cs, 3, false))
                .unwrap();
            let w13_s = ctx
                .upload(&make_stack(n_experts * w13_ss, 1, true))
                .unwrap();
            let w2_c = ctx
                .upload(&make_stack(n_experts * w2_cs, 2, false))
                .unwrap();
            let w2_s = ctx.upload(&make_stack(n_experts * w2_ss, 3, true)).unwrap();

            // Reference: sequential per-expert dispatches.
            let ref_pairs = ctx.allocate(n_pairs * 8).unwrap();
            let ref_mid = ctx.allocate(n_pairs * 4).unwrap();
            let ref_y = ctx.allocate(hidden * 4).unwrap();
            let ref_acc = ctx.allocate(hidden * 4).unwrap();
            let mut f_ref = ctx.frame();
            f_ref.zero(&ref_acc.range(0, hidden * 4).unwrap()).unwrap();
            for s in &slots {
                if s.w13_outer == 0.0 || s.w2_outer == 0.0 || s.route_weight == 0.0 {
                    continue;
                }
                let e = s.expert_id as usize;
                f_ref
                    .fp_quant_matvec(FpQuantMatvecCall {
                        mode,
                        rows: n_pairs * 2,
                        cols: hidden,
                        codes: w13_c.range(0, w13_c.bytes()).unwrap(),
                        codes_off: 3 + e * w13_cs,
                        scales: w13_s.range(0, w13_s.bytes()).unwrap(),
                        scales_off: 1 + e * w13_ss,
                        outer: s.w13_outer,
                        x: x_buf.range(0, hidden * 4).unwrap(),
                        y: ref_pairs.range(0, n_pairs * 8).unwrap(),
                    })
                    .unwrap();
                f_ref
                    .fp_quant_softcap_swiglu(
                        ref_pairs.range(0, n_pairs * 8).unwrap(),
                        ref_mid.range(0, n_pairs * 4).unwrap(),
                        n_pairs,
                        caps[0],
                        caps[1],
                    )
                    .unwrap();
                f_ref
                    .fp_quant_matvec(FpQuantMatvecCall {
                        mode,
                        rows: hidden,
                        cols: n_pairs,
                        codes: w2_c.range(0, w2_c.bytes()).unwrap(),
                        codes_off: 2 + e * w2_cs,
                        scales: w2_s.range(0, w2_s.bytes()).unwrap(),
                        scales_off: 3 + e * w2_ss,
                        outer: s.w2_outer,
                        x: ref_mid.range(0, n_pairs * 4).unwrap(),
                        y: ref_y.range(0, hidden * 4).unwrap(),
                    })
                    .unwrap();
                f_ref
                    .fp_quant_weighted_add(
                        ref_acc.range(0, hidden * 4).unwrap(),
                        ref_y.range(0, hidden * 4).unwrap(),
                        hidden,
                        s.route_weight,
                    )
                    .unwrap();
            }
            f_ref.drain().unwrap();
            let want = read_f32(&ref_acc, hidden);

            // Fused 3-dispatch parallel multi-expert MoE.
            let fused_mid = ctx.allocate(slots.len() * n_pairs * 4).unwrap();
            let fused_ys = ctx.allocate(slots.len() * hidden * 4).unwrap();
            let fused_out = ctx.allocate(hidden * 4).unwrap();
            let mut f_fused = ctx.frame();
            f_fused
                .fp_quant_moe(FpQuantMoeCall {
                    w13_mode: mode,
                    w13_codes: w13_c.range(0, w13_c.bytes()).unwrap(),
                    w13_codes_off: 3,
                    w13_scales: w13_s.range(0, w13_s.bytes()).unwrap(),
                    w13_scales_off: 1,
                    w2_mode: mode,
                    w2_codes: w2_c.range(0, w2_c.bytes()).unwrap(),
                    w2_codes_off: 2,
                    w2_scales: w2_s.range(0, w2_s.bytes()).unwrap(),
                    w2_scales_off: 3,
                    n_experts,
                    n_pairs,
                    hidden,
                    caps,
                    slots: &slots,
                    x: x_buf.range(0, hidden * 4).unwrap(),
                    mid: fused_mid.range(0, slots.len() * n_pairs * 4).unwrap(),
                    y_slots: fused_ys.range(0, slots.len() * hidden * 4).unwrap(),
                    out: fused_out.range(0, hidden * 4).unwrap(),
                })
                .unwrap();
            f_fused.drain().unwrap();
            let got = read_f32(&fused_out, hidden);

            for (i, (&g, &w)) in got.iter().zip(&want).enumerate() {
                assert_eq!(
                    g.to_bits(),
                    w.to_bits(),
                    "fused fp_quant_moe {mode:?} row {i}: got={g} ({:#x}) vs ref={w} ({:#x})",
                    g.to_bits(),
                    w.to_bits()
                );
            }

            // Device-routed fp_quant_moe_routed must match bit-for-bit.
            let mut ids_bytes = Vec::with_capacity(slots.len() * 4);
            let mut wt_bytes = Vec::with_capacity(slots.len() * 4);
            let mut w13_outer_tbl = vec![0.0f32; n_experts];
            let mut w2_outer_tbl = vec![0.0f32; n_experts];
            for s in &slots {
                ids_bytes.extend_from_slice(&(s.expert_id as i32).to_le_bytes());
                wt_bytes.extend_from_slice(&s.route_weight.to_le_bytes());
                w13_outer_tbl[s.expert_id as usize] = s.w13_outer;
                w2_outer_tbl[s.expert_id as usize] = s.w2_outer;
            }
            let ids_buf = ctx.upload(&ids_bytes).unwrap();
            let wt_buf = ctx.upload(&wt_bytes).unwrap();
            let w13_o_bytes: Vec<u8> = w13_outer_tbl.iter().flat_map(|v| v.to_le_bytes()).collect();
            let w2_o_bytes: Vec<u8> = w2_outer_tbl.iter().flat_map(|v| v.to_le_bytes()).collect();
            let w13_o_buf = ctx.upload(&w13_o_bytes).unwrap();
            let w2_o_buf = ctx.upload(&w2_o_bytes).unwrap();
            let routed_out = ctx.allocate(hidden * 4).unwrap();
            let mut f_routed = ctx.frame();
            f_routed
                .fp_quant_moe_routed(FpQuantMoeRoutedCall {
                    w13_mode: mode,
                    w13_codes: w13_c.range(0, w13_c.bytes()).unwrap(),
                    w13_codes_off: 3,
                    w13_scales: w13_s.range(0, w13_s.bytes()).unwrap(),
                    w13_scales_off: 1,
                    w2_mode: mode,
                    w2_codes: w2_c.range(0, w2_c.bytes()).unwrap(),
                    w2_codes_off: 2,
                    w2_scales: w2_s.range(0, w2_s.bytes()).unwrap(),
                    w2_scales_off: 3,
                    n_experts,
                    n_used: slots.len(),
                    n_pairs,
                    hidden,
                    caps,
                    ids: ids_buf.range(0, slots.len() * 4).unwrap(),
                    weights: wt_buf.range(0, slots.len() * 4).unwrap(),
                    w13_outer: w13_o_buf.range(0, n_experts * 4).unwrap(),
                    w2_outer: w2_o_buf.range(0, n_experts * 4).unwrap(),
                    x: x_buf.range(0, hidden * 4).unwrap(),
                    mid: fused_mid.range(0, slots.len() * n_pairs * 4).unwrap(),
                    y_slots: fused_ys.range(0, slots.len() * hidden * 4).unwrap(),
                    out: routed_out.range(0, hidden * 4).unwrap(),
                })
                .unwrap();
            f_routed.drain().unwrap();
            let got_routed = read_f32(&routed_out, hidden);
            for (i, (&g, &w)) in got_routed.iter().zip(&want).enumerate() {
                assert_eq!(
                    g.to_bits(),
                    w.to_bits(),
                    "routed fp_quant_moe {mode:?} row {i}: got={g} ({:#x}) vs ref={w} ({:#x})",
                    g.to_bits(),
                    w.to_bits()
                );
            }
        }
    }

    #[test]
    fn fp_quant_moe_grouped_matches_token_major_nvfp4_and_mxfp8() {
        let ctx = MetalContext::new().expect("Metal context");
        let n_experts = 6usize;
        let hidden = 64usize;
        let n_pairs = 32usize;
        let caps = [12.0f32, 10.0f32];
        // 35 tokens: expert 1 gets 35 tokens (splits into 32 [17..32 MMA] + 3 [1..4 reg]),
        // other experts exercise 5..16 MMA and 1..4 register regimes + zero-weight slots.
        let n_tokens = 35usize;
        let max_used = 4usize;

        for mode in [FpQuantMode::Nvfp4, FpQuantMode::Mxfp8] {
            let (w13_cs, w13_ss) = mode.byte_lengths(n_pairs * 2, hidden).unwrap();
            let (w2_cs, w2_ss) = mode.byte_lengths(hidden, n_pairs).unwrap();
            let finite_e4m3 = |b: u8| if (b & 0x7f) == 0x7f { b & 0xfe } else { b };
            let w13_c_raw: Vec<u8> = (0..n_experts * w13_cs)
                .map(|i| finite_e4m3(((i.wrapping_mul(37).wrapping_add(11)) & 0xff) as u8))
                .collect();
            let w13_s_raw: Vec<u8> = (0..n_experts * w13_ss)
                .map(|i| {
                    if mode == FpQuantMode::Nvfp4 {
                        ((i % 7) + 48) as u8
                    } else {
                        (125 + (i % 5)) as u8
                    }
                })
                .collect();
            let w2_c_raw: Vec<u8> = (0..n_experts * w2_cs)
                .map(|i| finite_e4m3(((i.wrapping_mul(53).wrapping_add(7)) & 0xff) as u8))
                .collect();
            let w2_s_raw: Vec<u8> = (0..n_experts * w2_ss)
                .map(|i| {
                    if mode == FpQuantMode::Nvfp4 {
                        ((i % 7) + 48) as u8
                    } else {
                        (125 + (i % 5)) as u8
                    }
                })
                .collect();
            let w13_outer: Vec<f32> = (0..n_experts).map(|e| 0.25 + 0.05 * e as f32).collect();
            let w2_outer: Vec<f32> = (0..n_experts).map(|e| 0.30 + 0.04 * e as f32).collect();

            let mut w13_c_pad = vec![0u8; 3];
            w13_c_pad.extend_from_slice(&w13_c_raw);
            w13_c_pad.resize(w13_c_pad.len().next_multiple_of(4), 0);
            let mut w13_s_pad = vec![0u8; 1];
            w13_s_pad.extend_from_slice(&w13_s_raw);
            w13_s_pad.resize(w13_s_pad.len().next_multiple_of(4), 0);
            let mut w2_c_pad = vec![0u8; 2];
            w2_c_pad.extend_from_slice(&w2_c_raw);
            w2_c_pad.resize(w2_c_pad.len().next_multiple_of(4), 0);
            let mut w2_s_pad = vec![0u8; 3];
            w2_s_pad.extend_from_slice(&w2_s_raw);
            w2_s_pad.resize(w2_s_pad.len().next_multiple_of(4), 0);
            let w13_c = ctx.upload(&w13_c_pad).unwrap();
            let w13_s = ctx.upload(&w13_s_pad).unwrap();
            let w2_c = ctx.upload(&w2_c_pad).unwrap();
            let w2_s = ctx.upload(&w2_s_pad).unwrap();

            let x_all: Vec<f32> = (0..n_tokens * hidden)
                .map(|i| ((i % 29) as f32 - 14.0) * 0.07)
                .collect();
            let x_bytes: Vec<u8> = x_all.iter().flat_map(|v| v.to_le_bytes()).collect();
            let x_buf = ctx.upload(&x_bytes).unwrap();

            // Build diverse routing: expert 1 hit by all 11 tokens (splits into 8 + 3 tiles),
            // some zero-weight slots, and varying slot counts (3 or 4).
            let mut per_tok_slots: Vec<Vec<FpQuantMoeSlot>> = Vec::with_capacity(n_tokens);
            for t in 0..n_tokens {
                let mut slots = vec![
                    FpQuantMoeSlot {
                        expert_id: 1,
                        w13_outer: w13_outer[1],
                        w2_outer: w2_outer[1],
                        route_weight: 0.45 - 0.02 * t as f32,
                    },
                    FpQuantMoeSlot {
                        expert_id: ((t + 2) % n_experts) as u32,
                        w13_outer: w13_outer[(t + 2) % n_experts],
                        w2_outer: w2_outer[(t + 2) % n_experts],
                        route_weight: if t == 5 { 0.0 } else { 0.30 },
                    },
                    FpQuantMoeSlot {
                        expert_id: ((t * 3) % n_experts) as u32,
                        w13_outer: w13_outer[(t * 3) % n_experts],
                        w2_outer: w2_outer[(t * 3) % n_experts],
                        route_weight: 0.25,
                    },
                ];
                if t % 2 == 0 {
                    let e = (t + 4) % n_experts;
                    slots.push(FpQuantMoeSlot {
                        expert_id: e as u32,
                        w13_outer: w13_outer[e],
                        w2_outer: w2_outer[e],
                        route_weight: 0.12,
                    });
                }
                per_tok_slots.push(slots);
            }

            // Reference: run existing token-major fp_quant_moe per token.
            let ref_mid = ctx.allocate(max_used * n_pairs * 4).unwrap();
            let ref_ys = ctx.allocate(max_used * hidden * 4).unwrap();
            let ref_out = ctx.allocate(n_tokens * hidden * 4).unwrap();
            let mut f_ref = ctx.frame();
            for (t, slots) in per_tok_slots.iter().enumerate() {
                f_ref
                    .fp_quant_moe(FpQuantMoeCall {
                        w13_mode: mode,
                        w13_codes: w13_c.range(0, w13_c.bytes()).unwrap(),
                        w13_codes_off: 3,
                        w13_scales: w13_s.range(0, w13_s.bytes()).unwrap(),
                        w13_scales_off: 1,
                        w2_mode: mode,
                        w2_codes: w2_c.range(0, w2_c.bytes()).unwrap(),
                        w2_codes_off: 2,
                        w2_scales: w2_s.range(0, w2_s.bytes()).unwrap(),
                        w2_scales_off: 3,
                        n_experts,
                        n_pairs,
                        hidden,
                        caps,
                        slots,
                        x: x_buf.range(t * hidden * 4, hidden * 4).unwrap(),
                        mid: ref_mid.range(0, slots.len() * n_pairs * 4).unwrap(),
                        y_slots: ref_ys.range(0, slots.len() * hidden * 4).unwrap(),
                        out: ref_out.range(t * hidden * 4, hidden * 4).unwrap(),
                    })
                    .unwrap();
            }
            f_ref.drain().unwrap();
            let want = read_f32(&ref_out, n_tokens * hidden);

            // Grouped: group active (t, s) pairs by expert_id into tiles of <= 32 with contiguous pair_base.
            let mut by_expert: Vec<Vec<(usize, usize, f32)>> = vec![Vec::new(); n_experts];
            let mut token_slots: Vec<FpQuantMoeTokenSlot> = vec![
                FpQuantMoeTokenSlot {
                    pair_idx: FP_QUANT_MOE_INACTIVE_PAIR,
                    route_weight: 0.0,
                };
                n_tokens * max_used
            ];
            for (t, slots) in per_tok_slots.iter().enumerate() {
                for (s, slot) in slots.iter().enumerate() {
                    if slot.w13_outer == 0.0 || slot.w2_outer == 0.0 || slot.route_weight == 0.0 {
                        continue;
                    }
                    by_expert[slot.expert_id as usize].push((t, s, slot.route_weight));
                }
            }
            let mut next_pair = 0u32;
            let mut groups = Vec::new();
            let mut tile_toks: Vec<u32> = Vec::new();
            for (eid, pairs) in by_expert.iter().enumerate() {
                for tile in pairs.chunks(FP_QUANT_MOE_GROUP_TILE_M) {
                    let pair_base = next_pair;
                    for &(t, s, rw) in tile {
                        tile_toks.push(t as u32);
                        token_slots[t * max_used + s] = FpQuantMoeTokenSlot {
                            pair_idx: next_pair,
                            route_weight: rw,
                        };
                        next_pair += 1;
                    }
                    groups.push(FpQuantMoeGroup {
                        expert_id: eid as u32,
                        count: tile.len() as u32,
                        pair_base,
                        _pad0: 0,
                        w13_outer: w13_outer[eid],
                        w2_outer: w2_outer[eid],
                        _pad1: 0,
                        _pad2: 0,
                    });
                }
            }
            // LPT order: heavy 17..32 and 5..16 tiles before 1..4 tails.
            groups.sort_by(|a, b| b.count.cmp(&a.count).then(a.expert_id.cmp(&b.expert_id)));
            let total_pairs = next_pair as usize;
            let mut grp_bytes =
                Vec::with_capacity(groups.len() * std::mem::size_of::<FpQuantMoeGroup>());
            for g in &groups {
                g.write_le_bytes(&mut grp_bytes);
            }
            let mut tok_bytes = Vec::with_capacity(tile_toks.len() * 4);
            for t in &tile_toks {
                tok_bytes.extend_from_slice(&t.to_le_bytes());
            }
            let mut ts_bytes = Vec::with_capacity(token_slots.len() * 8);
            for ts in &token_slots {
                ts.write_le_bytes(&mut ts_bytes);
            }
            let grp_buf = ctx.upload(&grp_bytes).unwrap();
            let tok_buf = ctx.upload(&tok_bytes).unwrap();
            let ts_buf = ctx.upload(&ts_bytes).unwrap();
            let g_mid = ctx.allocate(total_pairs * n_pairs * 4).unwrap();
            let g_ys = ctx.allocate(total_pairs * hidden * 4).unwrap();
            let g_out = ctx.allocate(n_tokens * hidden * 4).unwrap();

            let mut f_grp = ctx.frame();
            f_grp
                .fp_quant_moe_grouped(FpQuantMoeGroupedCall {
                    w13_mode: mode,
                    w13_codes: w13_c.range(0, w13_c.bytes()).unwrap(),
                    w13_codes_off: 3,
                    w13_scales: w13_s.range(0, w13_s.bytes()).unwrap(),
                    w13_scales_off: 1,
                    w2_mode: mode,
                    w2_codes: w2_c.range(0, w2_c.bytes()).unwrap(),
                    w2_codes_off: 2,
                    w2_scales: w2_s.range(0, w2_s.bytes()).unwrap(),
                    w2_scales_off: 3,
                    n_experts,
                    n_tokens,
                    max_used,
                    n_pairs,
                    hidden,
                    n_groups: groups.len(),
                    total_pairs,
                    caps,
                    x: x_buf.range(0, n_tokens * hidden * 4).unwrap(),
                    mid: g_mid.range(0, total_pairs * n_pairs * 4).unwrap(),
                    y_slots: g_ys.range(0, total_pairs * hidden * 4).unwrap(),
                    out: g_out.range(0, n_tokens * hidden * 4).unwrap(),
                    groups: grp_buf.range(0, grp_bytes.len()).unwrap(),
                    tile_toks: tok_buf.range(0, tok_bytes.len()).unwrap(),
                    token_slots: ts_buf.range(0, ts_bytes.len()).unwrap(),
                })
                .unwrap();
            f_grp.drain().unwrap();
            let got = read_f32(&g_out, n_tokens * hidden);
            let mut max_abs = 0.0f32;
            for (i, (&g, &w)) in got.iter().zip(&want).enumerate() {
                let diff = (g - w).abs();
                max_abs = max_abs.max(diff);
                assert!(
                    diff <= 1e-4 + 1e-4 * w.abs(),
                    "grouped fp_quant_moe {mode:?} elem {i} (tok={} col={}): got={g} vs ref={w} (diff={diff})",
                    i / hidden,
                    i % hidden,
                );
            }
            println!(
                "grouped fp_quant_moe {mode:?} n_tokens={n_tokens} groups={} max_abs_diff={max_abs:.3e}",
                groups.len()
            );
        }
    }
}
