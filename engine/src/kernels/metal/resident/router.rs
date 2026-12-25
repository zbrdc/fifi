//! The device router of a resident MoE step on Metal: logits against the F32 router matrix, softmax
//! or sigmoid top-k selection with renormalization. The router has an optional shared-expert gate
//! and an optional selection bias (`KernelRounded` or `HostRounded`). Fault reporting is atomic.
//!
//! Mirrors CUDA's `resident/router.rs`: every refusal happens before any native dispatch and
//! leaves every buffer intact.

#[cfg(test)]
mod tests;

use crate::EngError;

use super::super::context::{Grid, Shared};
use super::super::frame::Frame;
use super::super::native::Binding;
use super::super::{DeviceRange, MetalContext};
use super::{RANGE_ALIGN, overlaps, require_range};

const SOURCE: &str = include_str!("../native/router.metal");
const LOGITS_KERNEL: &str = "router_logits";
const LOGITS_MMA_KERNEL: &str = "router_logits_mma";
const SELECT_KERNEL: &str = "router_select";

const LOAD_ALIGN: usize = 16;
const LOGITS_THREADS: usize = 64;
const LOGITS_MMA_THREADS: usize = 128;
const LOGITS_MMA_TILE: usize = 32;
const SELECT_THREADS: usize = 32;

const FLAG_LOGITS_HAS_SHARED: u32 = 1;
const FLAG_SELECT_SIGMOID: u32 = 1;
const FLAG_SELECT_BIASED: u32 = 2;
const FLAG_SELECT_HOST_ROUNDED: u32 = 4;
const FLAG_SELECT_HAS_SHARED_GATE: u32 = 8;

/// Fault bit that the select kernel ORs into `status` for a faulty token row.
pub(crate) const ROUTER_STATUS_BIT: i32 = 1;

pub(crate) const MAX_ROWS: usize = 4096;
const MAX_HIDDEN: usize = 65536;
const MAX_EXPERTS: usize = 512;
const MAX_TOP_K: usize = 32;

/// Shape of one router dispatch.
#[derive(Debug, Clone, Copy)]
pub(crate) struct RouterShape {
    pub(crate) m: usize,
    pub(crate) hidden: usize,
    pub(crate) n_expert: usize,
    pub(crate) top_k: usize,
}

/// Router weights for [`RouterCall`].
pub(crate) struct RouterWeights<'b> {
    /// f32 `[n_expert][hidden]`, 16-byte aligned.
    pub(crate) w: DeviceRange<'b>,
    /// Optional f32 `[hidden]` shared-expert gate weight, 16-byte aligned.
    pub(crate) w_shared: Option<DeviceRange<'b>>,
}

/// Router outputs for [`RouterCall`].
pub(crate) struct RouterOut<'b> {
    /// i32 `[m][top_k]` in rank order. A faulty row holds -1.
    pub(crate) ids: DeviceRange<'b>,
    /// f32 `[m][top_k]` renormalized weights. A faulty row holds 0.
    pub(crate) weights: DeviceRange<'b>,
    /// Optional f32 `[m]` shared gate (`Some` iff `w_shared` is `Some`).
    pub(crate) shared_gate: Option<DeviceRange<'b>>,
    /// One i32 status word. On a fault, the select kernel ORs [`ROUTER_STATUS_BIT`] into it.
    pub(crate) status: DeviceRange<'b>,
}

/// Full softmax top-k router call (logits + select in two dispatches).
pub(crate) struct RouterCall<'b> {
    pub(crate) shape: RouterShape,
    pub(crate) x: DeviceRange<'b>,
    pub(crate) weights: RouterWeights<'b>,
    pub(crate) logits: DeviceRange<'b>,
    pub(crate) out: RouterOut<'b>,
}

/// Split router dot product call writing packed `[m][n_expert]` logits.
pub(crate) struct RouterLogitsCall<'a> {
    pub(crate) shape: RouterShape,
    pub(crate) x: DeviceRange<'a>,
    pub(crate) w: DeviceRange<'a>,
    pub(crate) logits: DeviceRange<'a>,
}

/// Optional selection bias for sigmoid top-k routing.
pub(crate) enum RouterSigmoidBias<'a> {
    KernelRounded(DeviceRange<'a>),
    HostRounded {
        values: DeviceRange<'a>,
        floor: f32,
        scale: f32,
    },
}

/// Split sigmoid top-k selection call over packed `[m][n_expert]` logits.
pub(crate) struct RouterSigmoidCall<'a> {
    pub(crate) shape: RouterShape,
    pub(crate) bias: Option<RouterSigmoidBias<'a>>,
    pub(crate) logits: DeviceRange<'a>,
    pub(crate) ids: DeviceRange<'a>,
    pub(crate) weights: DeviceRange<'a>,
    pub(crate) status: DeviceRange<'a>,
}

struct Bytes {
    x: usize,
    w: usize,
    w_shared: usize,
    logits: usize,
    picks: usize,
    gate: usize,
}

fn overflow() -> EngError {
    EngError::BadRequest("the Metal router sizes overflow".to_owned())
}

fn product(factors: &[usize]) -> Result<usize, EngError> {
    factors
        .iter()
        .try_fold(1usize, |acc, factor| acc.checked_mul(*factor))
        .ok_or_else(overflow)
}

fn bytes_of(shape: &RouterShape) -> Result<Bytes, EngError> {
    let columns = shape.n_expert.checked_add(1).ok_or_else(overflow)?;
    Ok(Bytes {
        x: product(&[shape.m, shape.hidden, 4])?,
        w: product(&[shape.n_expert, shape.hidden, 4])?,
        w_shared: product(&[shape.hidden, 4])?,
        logits: product(&[shape.m, columns, 4])?,
        picks: product(&[shape.m, shape.top_k, 4])?,
        gate: product(&[shape.m, 4])?,
    })
}

/// Scratch bytes for [`RouterCall::logits`] (`[m][n_expert + 1]`).
pub(crate) fn router_logits_bytes(shape: RouterShape) -> Result<usize, EngError> {
    check_shape(&shape)?;
    bytes_of(&shape).map(|b| b.logits)
}

/// Tightly packed logits bytes (`[m][n_expert]`) for split logits/sigmoid calls.
pub(crate) fn router_packed_logits_bytes(shape: RouterShape) -> Result<usize, EngError> {
    check_shape(&shape)?;
    let b = bytes_of(&shape)?;
    b.logits.checked_sub(b.gate).ok_or_else(overflow)
}

fn check_shape(shape: &RouterShape) -> Result<(), EngError> {
    let RouterShape {
        m,
        hidden,
        n_expert,
        top_k,
    } = *shape;
    let inside = (1..=MAX_ROWS).contains(&m)
        && hidden.is_multiple_of(4)
        && (4..=MAX_HIDDEN).contains(&hidden)
        && (1..=MAX_EXPERTS).contains(&n_expert)
        && (1..=n_expert.min(MAX_TOP_K)).contains(&top_k);
    if inside {
        return Ok(());
    }
    Err(EngError::BadRequest(format!(
        "the Metal router takes m 1 to {MAX_ROWS}, hidden a multiple of 4 up to {MAX_HIDDEN}, \
         n_expert 1 to {MAX_EXPERTS} and top_k 1 to min(n_expert, {MAX_TOP_K}); \
         got m {m}, hidden {hidden}, n_expert {n_expert}, top_k {top_k}"
    )))
}

fn check_regions(
    shared: &Shared,
    regions: &[(&'static str, &DeviceRange<'_>, usize, usize, bool)],
) -> Result<(), EngError> {
    for (index, &(name, range, bytes, align, written)) in regions.iter().enumerate() {
        require_range(shared, name, range, bytes, align)?;
        for &(other_name, other, _, _, other_written) in &regions[..index] {
            if (written || other_written) && overlaps(range, other) {
                return Err(EngError::BadRequest(format!(
                    "the Metal router {name} range overlaps the {other_name} range"
                )));
            }
        }
    }
    Ok(())
}

fn logits_params(
    hidden: usize,
    n_expert: usize,
    logit_stride: usize,
    flags: u32,
    m: usize,
) -> [u8; 20] {
    let mut bytes = [0u8; 20];
    bytes[0..4].copy_from_slice(&(hidden as u32).to_le_bytes());
    bytes[4..8].copy_from_slice(&(n_expert as u32).to_le_bytes());
    bytes[8..12].copy_from_slice(&(logit_stride as u32).to_le_bytes());
    bytes[12..16].copy_from_slice(&flags.to_le_bytes());
    bytes[16..20].copy_from_slice(&(m as u32).to_le_bytes());
    bytes
}

fn use_logits_mma(shape: &RouterShape) -> bool {
    shape.m >= 16
        && shape.n_expert >= 128
        && shape.hidden >= LOGITS_MMA_TILE
        && shape.hidden.is_multiple_of(LOGITS_MMA_TILE)
}

fn select_params(
    n_expert: usize,
    top_k: usize,
    logit_stride: usize,
    flags: u32,
    floor: f32,
    scale: f32,
) -> [u8; 24] {
    let mut bytes = [0u8; 24];
    bytes[0..4].copy_from_slice(&(n_expert as u32).to_le_bytes());
    bytes[4..8].copy_from_slice(&(top_k as u32).to_le_bytes());
    bytes[8..12].copy_from_slice(&(logit_stride as u32).to_le_bytes());
    bytes[12..16].copy_from_slice(&flags.to_le_bytes());
    bytes[16..20].copy_from_slice(&floor.to_le_bytes());
    bytes[20..24].copy_from_slice(&scale.to_le_bytes());
    bytes
}

impl MetalContext {
    pub(crate) fn router(&self, call: RouterCall<'_>) -> Result<(), EngError> {
        let mut frame = self.frame();
        frame.router(call)?;
        frame.drain().map(|_| ())
    }

    pub(crate) fn router_logits_rows(&self, call: RouterLogitsCall<'_>) -> Result<(), EngError> {
        let mut frame = self.frame();
        frame.router_logits_rows(call)?;
        frame.drain().map(|_| ())
    }

    pub(crate) fn router_sigmoid_select_rows(
        &self,
        call: RouterSigmoidCall<'_>,
    ) -> Result<(), EngError> {
        let mut frame = self.frame();
        frame.router_sigmoid_select_rows(call)?;
        frame.drain().map(|_| ())
    }
}

impl Frame {
    /// Encodes the softmax top-k router (logits + select) into the frame.
    pub(crate) fn router(&mut self, call: RouterCall<'_>) -> Result<(), EngError> {
        check_shape(&call.shape)?;
        if call.weights.w_shared.is_some() != call.out.shared_gate.is_some() {
            return Err(EngError::BadRequest(
                "the Metal router needs w_shared and shared_gate together or neither".to_owned(),
            ));
        }
        let need = bytes_of(&call.shape)?;
        let shared = self.shared();
        let mut regions: Vec<(&'static str, &DeviceRange<'_>, usize, usize, bool)> = vec![
            ("x", &call.x, need.x, LOAD_ALIGN, false),
            ("w", &call.weights.w, need.w, LOAD_ALIGN, false),
            ("logits", &call.logits, need.logits, RANGE_ALIGN, true),
            ("ids", &call.out.ids, need.picks, RANGE_ALIGN, true),
            ("weights", &call.out.weights, need.picks, RANGE_ALIGN, true),
            ("status", &call.out.status, 4, RANGE_ALIGN, true),
        ];
        if let Some(w_shared) = &call.weights.w_shared {
            regions.push(("w_shared", w_shared, need.w_shared, LOAD_ALIGN, false));
        }
        if let Some(gate) = &call.out.shared_gate {
            regions.push(("shared_gate", gate, need.gate, RANGE_ALIGN, true));
        }
        check_regions(shared, &regions)?;

        let has_shared = call.weights.w_shared.is_some();
        let rows = call.shape.n_expert + usize::from(has_shared);
        let logit_stride = call.shape.n_expert + 1;
        let use_mma = use_logits_mma(&call.shape);
        let logits_kernel = shared.kernel(
            if use_mma {
                LOGITS_MMA_KERNEL
            } else {
                LOGITS_KERNEL
            },
            SOURCE,
        )?;
        let select_kernel = shared.kernel(SELECT_KERNEL, SOURCE)?;

        let logits_bound = [
            call.x.binding(),
            call.weights.w.binding(),
            call.weights.w_shared.unwrap_or(call.weights.w).binding(),
            call.logits.binding(),
        ];
        let l_params = logits_params(
            call.shape.hidden,
            call.shape.n_expert,
            logit_stride,
            if has_shared {
                FLAG_LOGITS_HAS_SHARED
            } else {
                0
            },
            call.shape.m,
        );
        let (grid, tg): (Grid, [usize; 3]) = if use_mma {
            (
                [
                    rows.div_ceil(LOGITS_MMA_TILE) * LOGITS_MMA_THREADS,
                    call.shape.m.div_ceil(LOGITS_MMA_TILE),
                    1,
                ],
                [LOGITS_MMA_THREADS, 1, 1],
            )
        } else {
            (
                [rows.div_ceil(2) * LOGITS_THREADS, call.shape.m, 1],
                [LOGITS_THREADS, 1, 1],
            )
        };
        self.encode(&logits_kernel, &logits_bound, &l_params, grid, tg, 1)?;

        let select_bound = [
            call.logits.binding(),
            call.logits.binding(),
            call.out.ids.binding(),
            call.out.weights.binding(),
            call.out.shared_gate.unwrap_or(call.out.weights).binding(),
            call.out.status.binding(),
        ];
        let s_params = select_params(
            call.shape.n_expert,
            call.shape.top_k,
            logit_stride,
            if has_shared {
                FLAG_SELECT_HAS_SHARED_GATE
            } else {
                0
            },
            0.0,
            1.0,
        );
        self.encode(
            &select_kernel,
            &select_bound,
            &s_params,
            [call.shape.m * SELECT_THREADS, 1, 1],
            [SELECT_THREADS, 1, 1],
            1,
        )
    }

    /// Encodes packed `[m][n_expert]` router dot products into the frame.
    pub(crate) fn router_logits_rows(
        &mut self,
        call: RouterLogitsCall<'_>,
    ) -> Result<(), EngError> {
        check_shape(&call.shape)?;
        let need = bytes_of(&call.shape)?;
        let packed_logits = need.logits.checked_sub(need.gate).ok_or_else(overflow)?;
        let shared = self.shared();
        check_regions(
            shared,
            &[
                ("x", &call.x, need.x, LOAD_ALIGN, false),
                ("w", &call.w, need.w, LOAD_ALIGN, false),
                ("logits", &call.logits, packed_logits, RANGE_ALIGN, true),
            ],
        )?;
        let use_mma = use_logits_mma(&call.shape);
        let kernel = shared.kernel(
            if use_mma {
                LOGITS_MMA_KERNEL
            } else {
                LOGITS_KERNEL
            },
            SOURCE,
        )?;
        let bound = [
            call.x.binding(),
            call.w.binding(),
            call.w.binding(),
            call.logits.binding(),
        ];
        let params = logits_params(
            call.shape.hidden,
            call.shape.n_expert,
            call.shape.n_expert,
            0,
            call.shape.m,
        );
        let (grid, tg): (Grid, [usize; 3]) = if use_mma {
            (
                [
                    call.shape.n_expert.div_ceil(LOGITS_MMA_TILE) * LOGITS_MMA_THREADS,
                    call.shape.m.div_ceil(LOGITS_MMA_TILE),
                    1,
                ],
                [LOGITS_MMA_THREADS, 1, 1],
            )
        } else {
            (
                [
                    call.shape.n_expert.div_ceil(2) * LOGITS_THREADS,
                    call.shape.m,
                    1,
                ],
                [LOGITS_THREADS, 1, 1],
            )
        };
        self.encode(&kernel, &bound, &params, grid, tg, 1)
    }

    /// Encodes sigmoid top-k selection over packed `[m][n_expert]` logits into the frame.
    pub(crate) fn router_sigmoid_select_rows(
        &mut self,
        call: RouterSigmoidCall<'_>,
    ) -> Result<(), EngError> {
        check_shape(&call.shape)?;
        let need = bytes_of(&call.shape)?;
        let packed_logits = need.logits.checked_sub(need.gate).ok_or_else(overflow)?;
        let bias_bytes = product(&[call.shape.n_expert, 4])?;
        let shared = self.shared();

        let (flags, bias_range, floor, scale) = match &call.bias {
            Some(RouterSigmoidBias::KernelRounded(values)) => (
                FLAG_SELECT_SIGMOID | FLAG_SELECT_BIASED,
                Some(*values),
                0.0,
                1.0,
            ),
            Some(RouterSigmoidBias::HostRounded {
                values,
                floor,
                scale,
            }) => {
                if !floor.is_finite() || *floor <= 0.0 || !scale.is_finite() {
                    return Err(EngError::BadRequest(
                        "invalid Metal sigmoid normalization".into(),
                    ));
                }
                (
                    FLAG_SELECT_SIGMOID | FLAG_SELECT_BIASED | FLAG_SELECT_HOST_ROUNDED,
                    Some(*values),
                    *floor,
                    *scale,
                )
            }
            None => (FLAG_SELECT_SIGMOID, None, 0.0, 1.0),
        };

        let mut regions: Vec<(&'static str, &DeviceRange<'_>, usize, usize, bool)> = vec![
            ("logits", &call.logits, packed_logits, RANGE_ALIGN, false),
            ("ids", &call.ids, need.picks, RANGE_ALIGN, true),
            ("weights", &call.weights, need.picks, RANGE_ALIGN, true),
            ("status", &call.status, 4, RANGE_ALIGN, true),
        ];
        if let Some(bias) = &bias_range {
            regions.push(("bias", bias, bias_bytes, RANGE_ALIGN, false));
        }
        check_regions(shared, &regions)?;

        let kernel = shared.kernel(SELECT_KERNEL, SOURCE)?;
        let bound = [
            call.logits.binding(),
            bias_range.unwrap_or(call.logits).binding(),
            call.ids.binding(),
            call.weights.binding(),
            call.weights.binding(),
            call.status.binding(),
        ];
        let params = select_params(
            call.shape.n_expert,
            call.shape.top_k,
            call.shape.n_expert,
            flags,
            floor,
            scale,
        );
        self.encode(
            &kernel,
            &bound,
            &params,
            [call.shape.m * SELECT_THREADS, 1, 1],
            [SELECT_THREADS, 1, 1],
            1,
        )
    }
}
