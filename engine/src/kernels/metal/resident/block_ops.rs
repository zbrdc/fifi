//! Shared resident block operations on Metal.
//!
//! This module mirrors thirteen CUDA `resident/block_ops.rs` dispatches.
//! It covers static hyper-connection read, multi-stream broadcast, clamped squared ReLU,
//! and LayerNorm. It also covers sigmoid-bias top-k routing, weighted row reduction,
//! vector addition, and arbitrary-width RMSNorm. It also covers `hc_mean_rows`,
//! `hc_read_rows`, `situ_rows`, `gated_mul`, and `rda_pack_rows`.
//! RMSNorm and LayerNorm accumulate reductions in `f32` because Metal lacks `fp64`.
//! Every validation check returns `BadRequest` before any native call.

#[cfg(test)]
mod tests;

use crate::EngError;

use super::super::context::{Grid, Shared};
use super::super::frame::Frame;
use super::super::native::Binding;
use super::super::{DeviceRange, MetalContext};
use super::{RANGE_ALIGN, checked_byte_len, overlaps, require_range, write_words};

const SOURCE: &str = include_str!("../native/block_ops.metal");
const KERNEL_HC_STATIC_READ: &str = "hc_static_read_rows";
const KERNEL_CLAMPED_RELU2: &str = "clamped_relu2";
const KERNEL_SIGMOID_BIAS_ROUTE: &str = "sigmoid_bias_route_rows";
const KERNEL_RMS_PLAIN: &str = "rms_plain_rows";
const KERNEL_LAYER_NORM: &str = "layer_norm_rows";
const KERNEL_VEC_ADD: &str = "vec_add";
const KERNEL_ROWS_ADD_SCALED_BIAS: &str = "rows_add_scaled_bias";
const KERNEL_WEIGHTED_SUM_ROWS: &str = "weighted_sum_rows";
const KERNEL_HC_BROADCAST: &str = "hc_broadcast";
const KERNEL_HC_MEAN_ROWS: &str = "hc_mean_rows";
const KERNEL_HC_READ_ROWS: &str = "hc_read_rows";
const KERNEL_SITU_ROWS: &str = "situ_rows";
const KERNEL_GATED_MUL: &str = "gated_mul";
const KERNEL_RDA_PACK_ROWS: &str = "rda_pack_rows";

const HC_STREAMS: usize = 4;
const HC_MIXES: usize = 17;
const MAX_RDA_HEADS: usize = 256;
const MAX_RDA_HEAD_DIM: usize = 256;
const HALF_BYTES: usize = 2;

const WIDE_THREADS: usize = 256;
const ROUTE_THREADS: usize = 128;
const MAX_ROWS: usize = 65_535;
const MAX_BROADCAST_ROWS: usize = 65_536;
const MAX_HYPER: usize = 16;
const MAX_DIM: usize = 65_536;
const MAX_BROADCAST_DIM: usize = 16_384;
const MAX_WEIGHTED_ROWS: usize = 64;
const MAX_COUNT: usize = 1 << 30;
const MAX_EXPERTS: usize = 2_048;
const MAX_TOP_K: usize = 64;
const VALUE_BYTES: usize = 4;

/// Arguments for batched static hyper-connection stream collapse.
#[derive(Clone, Copy)]
pub(crate) struct HcStaticReadCall<'b> {
    pub(crate) rows: usize,
    pub(crate) hyper: usize,
    pub(crate) dim: usize,
    pub(crate) eps: f32,
    pub(crate) streams: DeviceRange<'b>,
    pub(crate) read_w: DeviceRange<'b>,
    pub(crate) norm_w: Option<DeviceRange<'b>>,
    pub(crate) out: DeviceRange<'b>,
}

/// Arguments for tanh-clamped squared ReLU (`clamp <= 0.0` runs unclamped).
#[derive(Clone, Copy)]
pub(crate) struct ClampedRelu2Call<'b> {
    pub(crate) count: usize,
    pub(crate) clamp: f32,
    pub(crate) x: DeviceRange<'b>,
    pub(crate) out: DeviceRange<'b>,
}

/// Arguments for batched radix-key sigmoid-bias top-k expert routing.
#[derive(Clone, Copy)]
pub(crate) struct SigmoidBiasRouteCall<'b> {
    pub(crate) rows: usize,
    pub(crate) experts: usize,
    pub(crate) top_k: usize,
    pub(crate) bias_on_logits: bool,
    pub(crate) routed_scale: f32,
    pub(crate) logits: DeviceRange<'b>,
    pub(crate) bias: DeviceRange<'b>,
    pub(crate) out_ids: DeviceRange<'b>,
    pub(crate) out_weights: DeviceRange<'b>,
}

/// Arguments for batched arbitrary-width weighted RMSNorm.
#[derive(Clone, Copy)]
pub(crate) struct RmsPlainCall<'b> {
    pub(crate) rows: usize,
    pub(crate) dim: usize,
    pub(crate) eps: f32,
    pub(crate) x: DeviceRange<'b>,
    pub(crate) w: DeviceRange<'b>,
    pub(crate) out: DeviceRange<'b>,
}

/// Arguments for batched arbitrary-width affine LayerNorm.
#[derive(Clone, Copy)]
pub(crate) struct LayerNormCall<'b> {
    pub(crate) rows: usize,
    pub(crate) dim: usize,
    pub(crate) eps: f32,
    pub(crate) x: DeviceRange<'b>,
    pub(crate) w: DeviceRange<'b>,
    pub(crate) b: DeviceRange<'b>,
    pub(crate) out: DeviceRange<'b>,
}

/// Arguments for elementwise vector addition `out[i] = a[i] + b[i]`.
#[derive(Clone, Copy)]
pub(crate) struct VecAddCall<'b> {
    pub(crate) count: usize,
    pub(crate) a: DeviceRange<'b>,
    pub(crate) b: DeviceRange<'b>,
    pub(crate) out: DeviceRange<'b>,
}

/// Arguments for in-place `x[r * dim + d] += scale * bias[d]`.
#[derive(Clone, Copy)]
pub(crate) struct RowsAddScaledBiasCall<'b> {
    pub(crate) rows: usize,
    pub(crate) dim: usize,
    pub(crate) scale: f32,
    pub(crate) x: DeviceRange<'b>,
    pub(crate) bias: DeviceRange<'b>,
}

/// Arguments for weighted row reduction `out[d] = sum_r weights[r] * rows[r * dim + d]`.
#[derive(Clone, Copy)]
pub(crate) struct WeightedSumRowsCall<'b> {
    pub(crate) count: usize,
    pub(crate) dim: usize,
    pub(crate) rows: DeviceRange<'b>,
    pub(crate) weights: DeviceRange<'b>,
    pub(crate) out: DeviceRange<'b>,
}

/// Arguments for bit-exact broadcast of `[rows, dim]` into `[rows, streams, dim]`.
#[derive(Clone, Copy)]
pub(crate) struct HcBroadcastCall<'b> {
    pub(crate) rows: usize,
    pub(crate) streams: usize,
    pub(crate) dim: usize,
    pub(crate) src: DeviceRange<'b>,
    pub(crate) dst: DeviceRange<'b>,
}

/// Arguments for per-row mean collapse of `[rows, streams, dim]` into `[rows, dim]`.
#[cfg_attr(
    not(test),
    allow(
        dead_code,
        reason = "consumed by Raon-1 Metal step wiring in #164 Phase 3"
    )
)]
#[derive(Clone, Copy)]
pub(crate) struct HcMeanRowsCall<'b> {
    pub(crate) rows: usize,
    pub(crate) streams: usize,
    pub(crate) dim: usize,
    pub(crate) resid: DeviceRange<'b>,
    pub(crate) out: DeviceRange<'b>,
}

/// Arguments for 4-stream mixed hyper-connection read with Helmert 4x3 chart solve.
#[cfg_attr(
    not(test),
    allow(
        dead_code,
        reason = "consumed by Raon-1 Metal step wiring in #164 Phase 3"
    )
)]
#[derive(Clone, Copy)]
pub(crate) struct HcReadCall<'b> {
    pub(crate) rows: usize,
    pub(crate) dim: usize,
    pub(crate) eps: f32,
    pub(crate) magnitude: f32,
    pub(crate) fn_dtype: crate::kernels::metal::DenseDtype,
    pub(crate) resid: DeviceRange<'b>,
    pub(crate) fn_weights: DeviceRange<'b>,
    pub(crate) base: DeviceRange<'b>,
    pub(crate) scale: DeviceRange<'b>,
    pub(crate) branch: DeviceRange<'b>,
    pub(crate) post: DeviceRange<'b>,
    pub(crate) comb: DeviceRange<'b>,
}

/// Arguments for SiTU gated FFN activation with optional tanh-clamped linear branch.
#[derive(Clone, Copy)]
pub(crate) struct SituRowsCall<'b> {
    pub(crate) rows: usize,
    pub(crate) width: usize,
    pub(crate) ld_gate: usize,
    pub(crate) ld_up: usize,
    pub(crate) gate_off: usize,
    pub(crate) up_off: usize,
    pub(crate) beta: f32,
    pub(crate) linear_beta: f32,
    pub(crate) gate: DeviceRange<'b>,
    pub(crate) up: DeviceRange<'b>,
    pub(crate) out: DeviceRange<'b>,
}

/// Arguments for elementwise gated multiplication `out[i] = x[i] * sigmoid(g[i])`.
#[cfg_attr(
    not(test),
    allow(
        dead_code,
        reason = "consumed by Raon-1 Metal step wiring in #164 Phase 3"
    )
)]
#[derive(Clone, Copy)]
pub(crate) struct GatedMulCall<'b> {
    pub(crate) count: usize,
    pub(crate) x: DeviceRange<'b>,
    pub(crate) g: DeviceRange<'b>,
    pub(crate) out: DeviceRange<'b>,
}

/// Arguments for channel-decay RDA scan input packing.
#[cfg_attr(
    not(test),
    allow(
        dead_code,
        reason = "consumed by Raon-1 Metal step wiring in #164 Phase 3"
    )
)]
#[derive(Clone, Copy)]
pub(crate) struct RdaPackCall<'b> {
    pub(crate) rows: usize,
    pub(crate) heads: usize,
    pub(crate) head_dim: usize,
    pub(crate) lower_bound: f32,
    pub(crate) g1: DeviceRange<'b>,
    pub(crate) dt_bias: DeviceRange<'b>,
    pub(crate) a: DeviceRange<'b>,
    pub(crate) beta: DeviceRange<'b>,
    pub(crate) delta: DeviceRange<'b>,
    pub(crate) g2: DeviceRange<'b>,
    pub(crate) qkv: DeviceRange<'b>,
    pub(crate) decay: DeviceRange<'b>,
    pub(crate) proj: DeviceRange<'b>,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct HcStaticReadParams {
    hyper: u32,
    dim: u32,
    rows: u32,
    has_norm: u32,
    eps: f32,
}

const _: () = assert!(std::mem::size_of::<HcStaticReadParams>() == 20);

#[repr(C)]
#[derive(Clone, Copy)]
struct ClampedRelu2Params {
    count: u32,
    clamp: f32,
}

const _: () = assert!(std::mem::size_of::<ClampedRelu2Params>() == 8);

#[repr(C)]
#[derive(Clone, Copy)]
struct SigmoidBiasRouteParams {
    experts: u32,
    top_k: u32,
    bias_on_logits: u32,
    rows: u32,
    routed_scale: f32,
}

const _: () = assert!(std::mem::size_of::<SigmoidBiasRouteParams>() == 20);

#[repr(C)]
#[derive(Clone, Copy)]
struct RmsPlainParams {
    dim: u32,
    rows: u32,
    eps: f32,
}

const _: () = assert!(std::mem::size_of::<RmsPlainParams>() == 12);

#[repr(C)]
#[derive(Clone, Copy)]
struct LayerNormParams {
    dim: u32,
    rows: u32,
    eps: f32,
}

const _: () = assert!(std::mem::size_of::<LayerNormParams>() == 12);

#[repr(C)]
#[derive(Clone, Copy)]
struct VecAddParams {
    count: u32,
}

const _: () = assert!(std::mem::size_of::<VecAddParams>() == 4);

#[repr(C)]
#[derive(Clone, Copy)]
struct RowsAddScaledBiasParams {
    rows: u32,
    dim: u32,
    scale: f32,
}

const _: () = assert!(std::mem::size_of::<RowsAddScaledBiasParams>() == 12);

#[repr(C)]
#[derive(Clone, Copy)]
struct WeightedSumRowsParams {
    count: u32,
    dim: u32,
}

const _: () = assert!(std::mem::size_of::<WeightedSumRowsParams>() == 8);

#[repr(C)]
#[derive(Clone, Copy)]
struct HcBroadcastParams {
    rows: u32,
    streams: u32,
    dim: u32,
}

const _: () = assert!(std::mem::size_of::<HcBroadcastParams>() == 12);

#[repr(C)]
#[derive(Clone, Copy)]
struct HcMeanRowsParams {
    rows: u32,
    streams: u32,
    dim: u32,
}

const _: () = assert!(std::mem::size_of::<HcMeanRowsParams>() == 12);

#[repr(C)]
#[derive(Clone, Copy)]
struct HcReadParams {
    rows: u32,
    dim: u32,
    eps: f32,
    magnitude: f32,
    fn_dtype: u32,
}

const _: () = assert!(std::mem::size_of::<HcReadParams>() == 20);

#[repr(C)]
#[derive(Clone, Copy)]
struct SituRowsParams {
    rows: u32,
    width: u32,
    ld_gate: u32,
    ld_up: u32,
    gate_off: u32,
    up_off: u32,
    beta: f32,
    linear_beta: f32,
}

const _: () = assert!(std::mem::size_of::<SituRowsParams>() == 32);

#[repr(C)]
#[derive(Clone, Copy)]
struct GatedMulParams {
    count: u32,
}

const _: () = assert!(std::mem::size_of::<GatedMulParams>() == 4);

#[repr(C)]
#[derive(Clone, Copy)]
struct RdaPackParams {
    rows: u32,
    heads: u32,
    head_dim: u32,
    lower_bound: f32,
}

const _: () = assert!(std::mem::size_of::<RdaPackParams>() == 16);

fn byte_len(factors: &[usize]) -> Result<usize, EngError> {
    checked_byte_len("block_ops", factors)
}

fn check_disjoint(
    a_name: &str,
    a: &DeviceRange<'_>,
    b_name: &str,
    b: &DeviceRange<'_>,
) -> Result<(), EngError> {
    if overlaps(a, b) {
        return Err(EngError::BadRequest(format!(
            "Metal block_ops {a_name} range overlaps {b_name} range"
        )));
    }
    Ok(())
}

impl HcStaticReadParams {
    fn bytes(self) -> [u8; 20] {
        write_words(&[
            self.hyper,
            self.dim,
            self.rows,
            self.has_norm,
            self.eps.to_bits(),
        ])
    }
}

impl ClampedRelu2Params {
    fn bytes(self) -> [u8; 8] {
        write_words(&[self.count, self.clamp.to_bits()])
    }
}

impl SigmoidBiasRouteParams {
    fn bytes(self) -> [u8; 20] {
        write_words(&[
            self.experts,
            self.top_k,
            self.bias_on_logits,
            self.rows,
            self.routed_scale.to_bits(),
        ])
    }
}

impl RmsPlainParams {
    fn bytes(self) -> [u8; 12] {
        write_words(&[self.dim, self.rows, self.eps.to_bits()])
    }
}

impl LayerNormParams {
    fn bytes(self) -> [u8; 12] {
        write_words(&[self.dim, self.rows, self.eps.to_bits()])
    }
}

impl VecAddParams {
    fn bytes(self) -> [u8; 4] {
        write_words(&[self.count])
    }
}

impl WeightedSumRowsParams {
    fn bytes(self) -> [u8; 8] {
        write_words(&[self.count, self.dim])
    }
}

impl HcBroadcastParams {
    fn bytes(self) -> [u8; 12] {
        write_words(&[self.rows, self.streams, self.dim])
    }
}

impl HcMeanRowsParams {
    fn bytes(self) -> [u8; 12] {
        write_words(&[self.rows, self.streams, self.dim])
    }
}

impl HcReadParams {
    fn bytes(self) -> [u8; 20] {
        write_words(&[
            self.rows,
            self.dim,
            self.eps.to_bits(),
            self.magnitude.to_bits(),
            self.fn_dtype,
        ])
    }
}

impl SituRowsParams {
    fn bytes(self) -> [u8; 32] {
        write_words(&[
            self.rows,
            self.width,
            self.ld_gate,
            self.ld_up,
            self.gate_off,
            self.up_off,
            self.beta.to_bits(),
            self.linear_beta.to_bits(),
        ])
    }
}

impl GatedMulParams {
    fn bytes(self) -> [u8; 4] {
        write_words(&[self.count])
    }
}

impl RdaPackParams {
    fn bytes(self) -> [u8; 16] {
        write_words(&[
            self.rows,
            self.heads,
            self.head_dim,
            self.lower_bound.to_bits(),
        ])
    }
}

fn strided_row_bytes(rows: usize, ld: usize, off: usize, width: usize) -> Result<usize, EngError> {
    if width == 0 {
        return Err(EngError::BadRequest(
            "Metal block_ops width must be positive".into(),
        ));
    }
    let end = off
        .checked_add(width)
        .ok_or_else(|| EngError::BadRequest("Metal block_ops row offset overflows".into()))?;
    if end > ld {
        return Err(EngError::BadRequest(format!(
            "Metal block_ops row slice [{off}..{end}) exceeds stride {ld}"
        )));
    }
    let prefix = rows
        .checked_sub(1)
        .and_then(|r| r.checked_mul(ld))
        .ok_or_else(|| EngError::BadRequest("Metal block_ops strided rows overflow".into()))?;
    let elems = prefix
        .checked_add(end)
        .ok_or_else(|| EngError::BadRequest("Metal block_ops strided length overflows".into()))?;
    byte_len(&[elems, VALUE_BYTES])
}

fn plan_hc_static_read(
    shared: &Shared,
    call: &HcStaticReadCall<'_>,
) -> Result<([Binding; 4], [u8; 20]), EngError> {
    if !(1..=MAX_ROWS).contains(&call.rows)
        || !(1..=MAX_HYPER).contains(&call.hyper)
        || !(1..=MAX_DIM).contains(&call.dim)
        || !call.eps.is_finite()
        || call.eps <= 0.0
    {
        return Err(EngError::BadRequest(format!(
            "invalid Metal hc_static_read geometry: rows={}, hyper={}, dim={}, eps={}",
            call.rows, call.hyper, call.dim, call.eps
        )));
    }
    let streams_need = byte_len(&[call.rows, call.hyper, call.dim, VALUE_BYTES])?;
    let read_need = byte_len(&[call.hyper, VALUE_BYTES])?;
    let norm_need = byte_len(&[call.dim, VALUE_BYTES])?;
    let out_need = byte_len(&[call.rows, call.dim, VALUE_BYTES])?;
    require_range(shared, "streams", &call.streams, streams_need, RANGE_ALIGN)?;
    require_range(shared, "read_w", &call.read_w, read_need, RANGE_ALIGN)?;
    require_range(shared, "out", &call.out, out_need, RANGE_ALIGN)?;
    check_disjoint("out", &call.out, "streams", &call.streams)?;
    check_disjoint("out", &call.out, "read_w", &call.read_w)?;
    let (has_norm, norm_binding) = match call.norm_w {
        Some(norm_w) => {
            require_range(shared, "norm_w", &norm_w, norm_need, RANGE_ALIGN)?;
            check_disjoint("out", &call.out, "norm_w", &norm_w)?;
            (1u32, norm_w.binding())
        }
        None => (0u32, call.read_w.binding()),
    };
    let params = HcStaticReadParams {
        hyper: call.hyper as u32,
        dim: call.dim as u32,
        rows: call.rows as u32,
        has_norm,
        eps: call.eps,
    };
    Ok((
        [
            call.streams.binding(),
            call.read_w.binding(),
            norm_binding,
            call.out.binding(),
        ],
        params.bytes(),
    ))
}

fn plan_clamped_relu2(
    shared: &Shared,
    call: &ClampedRelu2Call<'_>,
) -> Result<([Binding; 2], [u8; 8]), EngError> {
    if !(1..=MAX_COUNT).contains(&call.count) || !call.clamp.is_finite() {
        return Err(EngError::BadRequest(format!(
            "invalid Metal clamped_relu2 parameters: count={}, clamp={}",
            call.count, call.clamp
        )));
    }
    let need = byte_len(&[call.count, VALUE_BYTES])?;
    require_range(shared, "x", &call.x, need, RANGE_ALIGN)?;
    require_range(shared, "out", &call.out, need, RANGE_ALIGN)?;
    check_disjoint("out", &call.out, "x", &call.x)?;
    let params = ClampedRelu2Params {
        count: call.count as u32,
        clamp: call.clamp,
    };
    Ok(([call.x.binding(), call.out.binding()], params.bytes()))
}

fn plan_sigmoid_bias_route(
    shared: &Shared,
    call: &SigmoidBiasRouteCall<'_>,
) -> Result<([Binding; 4], [u8; 20]), EngError> {
    if !(1..=MAX_ROWS).contains(&call.rows)
        || !(1..=MAX_EXPERTS).contains(&call.experts)
        || !(1..=MAX_TOP_K).contains(&call.top_k)
        || call.top_k > call.experts
        || !call.routed_scale.is_finite()
    {
        return Err(EngError::BadRequest(format!(
            "invalid Metal sigmoid_bias_route geometry: rows={}, experts={}, top_k={}, scale={}",
            call.rows, call.experts, call.top_k, call.routed_scale
        )));
    }
    let logits_need = byte_len(&[call.rows, call.experts, VALUE_BYTES])?;
    let bias_need = byte_len(&[call.experts, VALUE_BYTES])?;
    let out_need = byte_len(&[call.rows, call.top_k, VALUE_BYTES])?;
    require_range(shared, "logits", &call.logits, logits_need, RANGE_ALIGN)?;
    require_range(shared, "bias", &call.bias, bias_need, RANGE_ALIGN)?;
    require_range(shared, "out_ids", &call.out_ids, out_need, RANGE_ALIGN)?;
    require_range(
        shared,
        "out_weights",
        &call.out_weights,
        out_need,
        RANGE_ALIGN,
    )?;
    check_disjoint("out_ids", &call.out_ids, "logits", &call.logits)?;
    check_disjoint("out_ids", &call.out_ids, "bias", &call.bias)?;
    check_disjoint("out_weights", &call.out_weights, "logits", &call.logits)?;
    check_disjoint("out_weights", &call.out_weights, "bias", &call.bias)?;
    check_disjoint("out_ids", &call.out_ids, "out_weights", &call.out_weights)?;
    let params = SigmoidBiasRouteParams {
        experts: call.experts as u32,
        top_k: call.top_k as u32,
        bias_on_logits: u32::from(call.bias_on_logits),
        rows: call.rows as u32,
        routed_scale: call.routed_scale,
    };
    Ok((
        [
            call.logits.binding(),
            call.bias.binding(),
            call.out_ids.binding(),
            call.out_weights.binding(),
        ],
        params.bytes(),
    ))
}

fn plan_rms_plain(
    shared: &Shared,
    call: &RmsPlainCall<'_>,
) -> Result<([Binding; 3], [u8; 12]), EngError> {
    if !(1..=MAX_ROWS).contains(&call.rows)
        || !(1..=MAX_DIM).contains(&call.dim)
        || !call.eps.is_finite()
        || call.eps <= 0.0
    {
        return Err(EngError::BadRequest(format!(
            "invalid Metal rms_plain geometry: rows={}, dim={}, eps={}",
            call.rows, call.dim, call.eps
        )));
    }
    let row_need = byte_len(&[call.rows, call.dim, VALUE_BYTES])?;
    let w_need = byte_len(&[call.dim, VALUE_BYTES])?;
    require_range(shared, "x", &call.x, row_need, RANGE_ALIGN)?;
    require_range(shared, "w", &call.w, w_need, RANGE_ALIGN)?;
    require_range(shared, "out", &call.out, row_need, RANGE_ALIGN)?;
    check_disjoint("out", &call.out, "x", &call.x)?;
    check_disjoint("out", &call.out, "w", &call.w)?;
    let params = RmsPlainParams {
        dim: call.dim as u32,
        rows: call.rows as u32,
        eps: call.eps,
    };
    Ok((
        [call.x.binding(), call.w.binding(), call.out.binding()],
        params.bytes(),
    ))
}

fn plan_layer_norm(
    shared: &Shared,
    call: &LayerNormCall<'_>,
) -> Result<([Binding; 4], [u8; 12]), EngError> {
    if !(1..=MAX_ROWS).contains(&call.rows)
        || !(1..=MAX_DIM).contains(&call.dim)
        || !call.eps.is_finite()
        || call.eps <= 0.0
    {
        return Err(EngError::BadRequest(format!(
            "invalid Metal layer_norm geometry: rows={}, dim={}, eps={}",
            call.rows, call.dim, call.eps
        )));
    }
    let row_need = byte_len(&[call.rows, call.dim, VALUE_BYTES])?;
    let param_need = byte_len(&[call.dim, VALUE_BYTES])?;
    require_range(shared, "x", &call.x, row_need, RANGE_ALIGN)?;
    require_range(shared, "w", &call.w, param_need, RANGE_ALIGN)?;
    require_range(shared, "b", &call.b, param_need, RANGE_ALIGN)?;
    require_range(shared, "out", &call.out, row_need, RANGE_ALIGN)?;
    check_disjoint("out", &call.out, "x", &call.x)?;
    check_disjoint("out", &call.out, "w", &call.w)?;
    check_disjoint("out", &call.out, "b", &call.b)?;
    let params = LayerNormParams {
        dim: call.dim as u32,
        rows: call.rows as u32,
        eps: call.eps,
    };
    Ok((
        [
            call.x.binding(),
            call.w.binding(),
            call.b.binding(),
            call.out.binding(),
        ],
        params.bytes(),
    ))
}

fn plan_vec_add(
    shared: &Shared,
    call: &VecAddCall<'_>,
) -> Result<([Binding; 3], [u8; 4]), EngError> {
    if !(1..=MAX_COUNT).contains(&call.count) {
        return Err(EngError::BadRequest(format!(
            "invalid Metal vec_add count: {}",
            call.count
        )));
    }
    let need = byte_len(&[call.count, VALUE_BYTES])?;
    require_range(shared, "a", &call.a, need, RANGE_ALIGN)?;
    require_range(shared, "b", &call.b, need, RANGE_ALIGN)?;
    require_range(shared, "out", &call.out, need, RANGE_ALIGN)?;
    check_disjoint("out", &call.out, "a", &call.a)?;
    check_disjoint("out", &call.out, "b", &call.b)?;
    let params = VecAddParams {
        count: call.count as u32,
    };
    Ok((
        [call.a.binding(), call.b.binding(), call.out.binding()],
        params.bytes(),
    ))
}

fn plan_rows_add_scaled_bias(
    shared: &Shared,
    call: &RowsAddScaledBiasCall<'_>,
) -> Result<([Binding; 2], [u8; 12]), EngError> {
    if !(1..=MAX_ROWS).contains(&call.rows)
        || !(1..=MAX_DIM).contains(&call.dim)
        || !call.scale.is_finite()
    {
        return Err(EngError::BadRequest(format!(
            "invalid Metal rows_add_scaled_bias geometry: rows={}, dim={}, scale={}",
            call.rows, call.dim, call.scale
        )));
    }
    let x_need = byte_len(&[call.rows, call.dim, VALUE_BYTES])?;
    let bias_need = byte_len(&[call.dim, VALUE_BYTES])?;
    require_range(shared, "x", &call.x, x_need, RANGE_ALIGN)?;
    require_range(shared, "bias", &call.bias, bias_need, RANGE_ALIGN)?;
    check_disjoint("x", &call.x, "bias", &call.bias)?;
    let params = RowsAddScaledBiasParams {
        rows: call.rows as u32,
        dim: call.dim as u32,
        scale: call.scale,
    };
    let mut bytes = [0u8; 12];
    bytes[0..4].copy_from_slice(&params.rows.to_le_bytes());
    bytes[4..8].copy_from_slice(&params.dim.to_le_bytes());
    bytes[8..12].copy_from_slice(&params.scale.to_le_bytes());
    Ok(([call.x.binding(), call.bias.binding()], bytes))
}

fn plan_weighted_sum_rows(
    shared: &Shared,
    call: &WeightedSumRowsCall<'_>,
) -> Result<([Binding; 3], [u8; 8]), EngError> {
    if !(1..=MAX_WEIGHTED_ROWS).contains(&call.count) || !(1..=MAX_DIM).contains(&call.dim) {
        return Err(EngError::BadRequest(format!(
            "invalid Metal weighted_sum_rows geometry: count={}, dim={}",
            call.count, call.dim
        )));
    }
    let rows_need = byte_len(&[call.count, call.dim, VALUE_BYTES])?;
    let weights_need = byte_len(&[call.count, VALUE_BYTES])?;
    let out_need = byte_len(&[call.dim, VALUE_BYTES])?;
    require_range(shared, "rows", &call.rows, rows_need, RANGE_ALIGN)?;
    require_range(shared, "weights", &call.weights, weights_need, RANGE_ALIGN)?;
    require_range(shared, "out", &call.out, out_need, RANGE_ALIGN)?;
    check_disjoint("out", &call.out, "rows", &call.rows)?;
    check_disjoint("out", &call.out, "weights", &call.weights)?;
    let params = WeightedSumRowsParams {
        count: call.count as u32,
        dim: call.dim as u32,
    };
    Ok((
        [
            call.rows.binding(),
            call.weights.binding(),
            call.out.binding(),
        ],
        params.bytes(),
    ))
}

fn plan_hc_broadcast(
    shared: &Shared,
    call: &HcBroadcastCall<'_>,
) -> Result<([Binding; 2], [u8; 12]), EngError> {
    if !(1..=MAX_BROADCAST_ROWS).contains(&call.rows)
        || !(1..=MAX_HYPER).contains(&call.streams)
        || !(1..=MAX_BROADCAST_DIM).contains(&call.dim)
    {
        return Err(EngError::BadRequest(format!(
            "invalid Metal hc_broadcast geometry: rows={}, streams={}, dim={}",
            call.rows, call.streams, call.dim
        )));
    }
    let src_need = byte_len(&[call.rows, call.dim, VALUE_BYTES])?;
    let dst_need = byte_len(&[call.rows, call.streams, call.dim, VALUE_BYTES])?;
    require_range(shared, "src", &call.src, src_need, RANGE_ALIGN)?;
    require_range(shared, "dst", &call.dst, dst_need, RANGE_ALIGN)?;
    check_disjoint("dst", &call.dst, "src", &call.src)?;
    let params = HcBroadcastParams {
        rows: call.rows as u32,
        streams: call.streams as u32,
        dim: call.dim as u32,
    };
    Ok(([call.src.binding(), call.dst.binding()], params.bytes()))
}

#[cfg_attr(
    not(test),
    allow(
        dead_code,
        reason = "consumed by Raon-1 Metal step wiring in #164 Phase 3"
    )
)]
fn plan_hc_mean_rows(
    shared: &Shared,
    call: &HcMeanRowsCall<'_>,
) -> Result<([Binding; 2], [u8; 12]), EngError> {
    if !(1..=MAX_ROWS).contains(&call.rows)
        || !(1..=MAX_HYPER).contains(&call.streams)
        || !(1..=MAX_DIM).contains(&call.dim)
    {
        return Err(EngError::BadRequest(format!(
            "invalid Metal hc_mean_rows geometry: rows={}, streams={}, dim={}",
            call.rows, call.streams, call.dim
        )));
    }
    let resid_need = byte_len(&[call.rows, call.streams, call.dim, VALUE_BYTES])?;
    let out_need = byte_len(&[call.rows, call.dim, VALUE_BYTES])?;
    require_range(shared, "resid", &call.resid, resid_need, RANGE_ALIGN)?;
    require_range(shared, "out", &call.out, out_need, RANGE_ALIGN)?;
    check_disjoint("out", &call.out, "resid", &call.resid)?;
    let params = HcMeanRowsParams {
        rows: call.rows as u32,
        streams: call.streams as u32,
        dim: call.dim as u32,
    };
    Ok(([call.resid.binding(), call.out.binding()], params.bytes()))
}

#[cfg_attr(
    not(test),
    allow(
        dead_code,
        reason = "consumed by Raon-1 Metal step wiring in #164 Phase 3"
    )
)]
fn plan_hc_read(
    shared: &Shared,
    call: &HcReadCall<'_>,
) -> Result<([Binding; 7], [u8; 20]), EngError> {
    if !(1..=MAX_ROWS).contains(&call.rows)
        || !(1..=MAX_BROADCAST_DIM).contains(&call.dim)
        || !call.eps.is_finite()
        || call.eps <= 0.0
        || !call.magnitude.is_finite()
        || call.magnitude <= 0.0
    {
        return Err(EngError::BadRequest(format!(
            "invalid Metal hc_read geometry: rows={}, dim={}, eps={}, magnitude={}",
            call.rows, call.dim, call.eps, call.magnitude
        )));
    }
    let resid_need = byte_len(&[call.rows, HC_STREAMS, call.dim, VALUE_BYTES])?;
    let fn_need = byte_len(&[HC_MIXES, HC_STREAMS, call.dim, HALF_BYTES])?;
    let base_need = byte_len(&[HC_MIXES, VALUE_BYTES])?;
    let scale_need = byte_len(&[HC_STREAMS, VALUE_BYTES])?;
    let branch_need = byte_len(&[call.rows, call.dim, VALUE_BYTES])?;
    let post_need = byte_len(&[call.rows, HC_STREAMS, VALUE_BYTES])?;
    let comb_need = byte_len(&[call.rows, HC_STREAMS, HC_STREAMS, VALUE_BYTES])?;
    require_range(shared, "resid", &call.resid, resid_need, RANGE_ALIGN)?;
    require_range(shared, "fn_weights", &call.fn_weights, fn_need, RANGE_ALIGN)?;
    require_range(shared, "base", &call.base, base_need, RANGE_ALIGN)?;
    require_range(shared, "scale", &call.scale, scale_need, RANGE_ALIGN)?;
    require_range(shared, "branch", &call.branch, branch_need, RANGE_ALIGN)?;
    require_range(shared, "post", &call.post, post_need, RANGE_ALIGN)?;
    require_range(shared, "comb", &call.comb, comb_need, RANGE_ALIGN)?;
    let outs = [
        ("branch", &call.branch),
        ("post", &call.post),
        ("comb", &call.comb),
    ];
    let ins = [
        ("resid", &call.resid),
        ("fn_weights", &call.fn_weights),
        ("base", &call.base),
        ("scale", &call.scale),
    ];
    for (on, ob) in outs {
        for (in_name, ib) in ins {
            check_disjoint(on, ob, in_name, ib)?;
        }
    }
    check_disjoint("branch", &call.branch, "post", &call.post)?;
    check_disjoint("branch", &call.branch, "comb", &call.comb)?;
    check_disjoint("post", &call.post, "comb", &call.comb)?;
    let fn_dtype = match call.fn_dtype {
        crate::kernels::metal::DenseDtype::F16 => 0,
        crate::kernels::metal::DenseDtype::Bf16 => 1,
    };
    let params = HcReadParams {
        rows: call.rows as u32,
        dim: call.dim as u32,
        eps: call.eps,
        magnitude: call.magnitude,
        fn_dtype,
    };
    Ok((
        [
            call.resid.binding(),
            call.fn_weights.binding(),
            call.base.binding(),
            call.scale.binding(),
            call.branch.binding(),
            call.post.binding(),
            call.comb.binding(),
        ],
        params.bytes(),
    ))
}

fn plan_situ_rows(
    shared: &Shared,
    call: &SituRowsCall<'_>,
) -> Result<([Binding; 3], [u8; 32]), EngError> {
    if !(1..=MAX_ROWS).contains(&call.rows)
        || !(1..=MAX_DIM).contains(&call.width)
        || !call.beta.is_finite()
        || call.beta <= 0.0
        || !call.linear_beta.is_finite()
    {
        return Err(EngError::BadRequest(format!(
            "invalid Metal situ_rows parameters: rows={}, width={}, beta={}, linear_beta={}",
            call.rows, call.width, call.beta, call.linear_beta
        )));
    }
    let gate_need = strided_row_bytes(call.rows, call.ld_gate, call.gate_off, call.width)?;
    let up_need = strided_row_bytes(call.rows, call.ld_up, call.up_off, call.width)?;
    let out_need = byte_len(&[call.rows, call.width, VALUE_BYTES])?;
    require_range(shared, "gate", &call.gate, gate_need, RANGE_ALIGN)?;
    require_range(shared, "up", &call.up, up_need, RANGE_ALIGN)?;
    require_range(shared, "out", &call.out, out_need, RANGE_ALIGN)?;
    check_disjoint("out", &call.out, "gate", &call.gate)?;
    check_disjoint("out", &call.out, "up", &call.up)?;
    let to_u32 = |name: &str, v: usize| -> Result<u32, EngError> {
        u32::try_from(v).map_err(|_| {
            EngError::BadRequest(format!("Metal situ_rows {name}={v} exceeds u32::MAX"))
        })
    };
    let params = SituRowsParams {
        rows: to_u32("rows", call.rows)?,
        width: to_u32("width", call.width)?,
        ld_gate: to_u32("ld_gate", call.ld_gate)?,
        ld_up: to_u32("ld_up", call.ld_up)?,
        gate_off: to_u32("gate_off", call.gate_off)?,
        up_off: to_u32("up_off", call.up_off)?,
        beta: call.beta,
        linear_beta: call.linear_beta,
    };
    Ok((
        [call.gate.binding(), call.up.binding(), call.out.binding()],
        params.bytes(),
    ))
}

#[cfg_attr(
    not(test),
    allow(
        dead_code,
        reason = "consumed by Raon-1 Metal step wiring in #164 Phase 3"
    )
)]
fn plan_gated_mul(
    shared: &Shared,
    call: &GatedMulCall<'_>,
) -> Result<([Binding; 3], [u8; 4]), EngError> {
    if !(1..=MAX_COUNT).contains(&call.count) {
        return Err(EngError::BadRequest(format!(
            "invalid Metal gated_mul count: {}",
            call.count
        )));
    }
    let need = byte_len(&[call.count, VALUE_BYTES])?;
    require_range(shared, "x", &call.x, need, RANGE_ALIGN)?;
    require_range(shared, "g", &call.g, need, RANGE_ALIGN)?;
    require_range(shared, "out", &call.out, need, RANGE_ALIGN)?;
    check_disjoint("out", &call.out, "x", &call.x)?;
    check_disjoint("out", &call.out, "g", &call.g)?;
    let params = GatedMulParams {
        count: call.count as u32,
    };
    Ok((
        [call.x.binding(), call.g.binding(), call.out.binding()],
        params.bytes(),
    ))
}

#[cfg_attr(
    not(test),
    allow(
        dead_code,
        reason = "consumed by Raon-1 Metal step wiring in #164 Phase 3"
    )
)]
fn plan_rda_pack_rows(
    shared: &Shared,
    call: &RdaPackCall<'_>,
) -> Result<([Binding; 9], [u8; 16]), EngError> {
    if !(1..=MAX_ROWS).contains(&call.rows)
        || !(1..=MAX_RDA_HEADS).contains(&call.heads)
        || !(1..=MAX_RDA_HEAD_DIM).contains(&call.head_dim)
        || !call.lower_bound.is_finite()
    {
        return Err(EngError::BadRequest(format!(
            "invalid Metal rda_pack_rows geometry: rows={}, heads={}, head_dim={}, lower_bound={}",
            call.rows, call.heads, call.head_dim, call.lower_bound
        )));
    }
    let width = call
        .heads
        .checked_mul(call.head_dim)
        .ok_or_else(|| EngError::BadRequest("Metal rda_pack_rows width overflows".into()))?;
    let proj_w = width
        .checked_add(call.heads)
        .ok_or_else(|| EngError::BadRequest("Metal rda_pack_rows proj width overflows".into()))?;
    let w_need = byte_len(&[call.rows, width, VALUE_BYTES])?;
    let dt_need = byte_len(&[width, VALUE_BYTES])?;
    let a_need = byte_len(&[call.heads, VALUE_BYTES])?;
    let hd_need = byte_len(&[call.rows, call.heads, VALUE_BYTES])?;
    let qkv_need = byte_len(&[call.rows, 3, width, VALUE_BYTES])?;
    let proj_need = byte_len(&[call.rows, proj_w, VALUE_BYTES])?;
    require_range(shared, "g1", &call.g1, w_need, RANGE_ALIGN)?;
    require_range(shared, "dt_bias", &call.dt_bias, dt_need, RANGE_ALIGN)?;
    require_range(shared, "a", &call.a, a_need, RANGE_ALIGN)?;
    require_range(shared, "beta", &call.beta, hd_need, RANGE_ALIGN)?;
    require_range(shared, "delta", &call.delta, hd_need, RANGE_ALIGN)?;
    require_range(shared, "g2", &call.g2, w_need, RANGE_ALIGN)?;
    require_range(shared, "qkv", &call.qkv, qkv_need, RANGE_ALIGN)?;
    require_range(shared, "decay", &call.decay, w_need, RANGE_ALIGN)?;
    require_range(shared, "proj", &call.proj, proj_need, RANGE_ALIGN)?;
    let outs = [
        ("qkv", &call.qkv),
        ("decay", &call.decay),
        ("proj", &call.proj),
    ];
    let ins = [
        ("g1", &call.g1),
        ("dt_bias", &call.dt_bias),
        ("a", &call.a),
        ("beta", &call.beta),
        ("delta", &call.delta),
        ("g2", &call.g2),
    ];
    for (on, ob) in outs {
        for (in_name, ib) in ins {
            check_disjoint(on, ob, in_name, ib)?;
        }
    }
    check_disjoint("qkv", &call.qkv, "decay", &call.decay)?;
    check_disjoint("qkv", &call.qkv, "proj", &call.proj)?;
    check_disjoint("decay", &call.decay, "proj", &call.proj)?;
    let params = RdaPackParams {
        rows: call.rows as u32,
        heads: call.heads as u32,
        head_dim: call.head_dim as u32,
        lower_bound: call.lower_bound,
    };
    Ok((
        [
            call.g1.binding(),
            call.dt_bias.binding(),
            call.a.binding(),
            call.beta.binding(),
            call.delta.binding(),
            call.g2.binding(),
            call.qkv.binding(),
            call.decay.binding(),
            call.proj.binding(),
        ],
        params.bytes(),
    ))
}

impl MetalContext {
    /// Runs one batched static hyper-connection read and waits for completion.
    pub(crate) fn hc_static_read_rows(&self, call: HcStaticReadCall<'_>) -> Result<(), EngError> {
        let mut frame = self.frame();
        frame.hc_static_read_rows(call)?;
        frame.drain().map(|_| ())
    }

    /// Runs one clamped squared ReLU dispatch and waits for completion.
    pub(crate) fn clamped_relu2(&self, call: ClampedRelu2Call<'_>) -> Result<(), EngError> {
        let mut frame = self.frame();
        frame.clamped_relu2(call)?;
        frame.drain().map(|_| ())
    }

    /// Runs one batched sigmoid-bias top-k routing dispatch and waits for completion.
    pub(crate) fn sigmoid_bias_route_rows(
        &self,
        call: SigmoidBiasRouteCall<'_>,
    ) -> Result<(), EngError> {
        let mut frame = self.frame();
        frame.sigmoid_bias_route_rows(call)?;
        frame.drain().map(|_| ())
    }

    /// Runs one batched arbitrary-width RMSNorm dispatch and waits for completion.
    pub(crate) fn rms_plain_rows(&self, call: RmsPlainCall<'_>) -> Result<(), EngError> {
        let mut frame = self.frame();
        frame.rms_plain_rows(call)?;
        frame.drain().map(|_| ())
    }

    /// Runs one batched arbitrary-width affine LayerNorm dispatch and waits for completion.
    pub(crate) fn layer_norm_rows(&self, call: LayerNormCall<'_>) -> Result<(), EngError> {
        let mut frame = self.frame();
        frame.layer_norm_rows(call)?;
        frame.drain().map(|_| ())
    }

    /// Runs one elementwise vector addition dispatch and waits for completion.
    pub(crate) fn vec_add(&self, call: VecAddCall<'_>) -> Result<(), EngError> {
        let mut frame = self.frame();
        frame.vec_add(call)?;
        frame.drain().map(|_| ())
    }

    /// Runs one in-place scaled row bias dispatch and waits for completion.
    #[cfg_attr(
        not(test),
        allow(dead_code, reason = "test helper matching Frame::rows_add_scaled_bias")
    )]
    pub(crate) fn rows_add_scaled_bias(
        &self,
        call: RowsAddScaledBiasCall<'_>,
    ) -> Result<(), EngError> {
        let mut frame = self.frame();
        frame.rows_add_scaled_bias(call)?;
        frame.drain().map(|_| ())
    }

    /// Runs one weighted row reduction dispatch and waits for completion.
    pub(crate) fn weighted_sum_rows(&self, call: WeightedSumRowsCall<'_>) -> Result<(), EngError> {
        let mut frame = self.frame();
        frame.weighted_sum_rows(call)?;
        frame.drain().map(|_| ())
    }

    /// Runs one bit-exact multi-stream broadcast dispatch and waits for completion.
    pub(crate) fn hc_broadcast(&self, call: HcBroadcastCall<'_>) -> Result<(), EngError> {
        let mut frame = self.frame();
        frame.hc_broadcast(call)?;
        frame.drain().map(|_| ())
    }

    /// Runs one per-row mean collapse dispatch and waits for completion.
    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "consumed by Raon-1 Metal step wiring in #164 Phase 3"
        )
    )]
    pub(crate) fn hc_mean_rows(&self, call: HcMeanRowsCall<'_>) -> Result<(), EngError> {
        let mut frame = self.frame();
        frame.hc_mean_rows(call)?;
        frame.drain().map(|_| ())
    }

    /// Runs one 4-stream mixed hyper-connection read dispatch and waits for completion.
    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "consumed by Raon-1 Metal step wiring in #164 Phase 3"
        )
    )]
    pub(crate) fn hc_read_rows(&self, call: HcReadCall<'_>) -> Result<(), EngError> {
        let mut frame = self.frame();
        frame.hc_read_rows(call)?;
        frame.drain().map(|_| ())
    }

    /// Runs one SiTU gated activation dispatch and waits for completion.
    #[cfg_attr(
        not(test),
        allow(dead_code, reason = "test helper matching Frame::situ_rows")
    )]
    pub(crate) fn situ_rows(&self, call: SituRowsCall<'_>) -> Result<(), EngError> {
        let mut frame = self.frame();
        frame.situ_rows(call)?;
        frame.drain().map(|_| ())
    }

    /// Runs one elementwise gated multiplication dispatch and waits for completion.
    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "consumed by Raon-1 Metal step wiring in #164 Phase 3"
        )
    )]
    pub(crate) fn gated_mul(&self, call: GatedMulCall<'_>) -> Result<(), EngError> {
        let mut frame = self.frame();
        frame.gated_mul(call)?;
        frame.drain().map(|_| ())
    }

    /// Runs one channel-decay RDA pack dispatch and waits for completion.
    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "consumed by Raon-1 Metal step wiring in #164 Phase 3"
        )
    )]
    pub(crate) fn rda_pack_rows(&self, call: RdaPackCall<'_>) -> Result<(), EngError> {
        let mut frame = self.frame();
        frame.rda_pack_rows(call)?;
        frame.drain().map(|_| ())
    }
}

impl Frame {
    /// Encodes one batched static hyper-connection read into the frame.
    pub(crate) fn hc_static_read_rows(
        &mut self,
        call: HcStaticReadCall<'_>,
    ) -> Result<(), EngError> {
        let shared = self.shared();
        let (bindings, params) = plan_hc_static_read(shared, &call)?;
        let kernel = shared.kernel(KERNEL_HC_STATIC_READ, SOURCE)?;
        let grid: Grid = [WIDE_THREADS, call.rows, 1];
        self.encode(&kernel, &bindings, &params, grid, [WIDE_THREADS, 1, 1], 1)
    }

    /// Encodes one clamped squared ReLU dispatch into the frame.
    pub(crate) fn clamped_relu2(&mut self, call: ClampedRelu2Call<'_>) -> Result<(), EngError> {
        let shared = self.shared();
        let (bindings, params) = plan_clamped_relu2(shared, &call)?;
        let kernel = shared.kernel(KERNEL_CLAMPED_RELU2, SOURCE)?;
        let grid: Grid = [call.count.div_ceil(WIDE_THREADS) * WIDE_THREADS, 1, 1];
        self.encode(&kernel, &bindings, &params, grid, [WIDE_THREADS, 1, 1], 1)
    }

    /// Encodes one batched sigmoid-bias top-k routing dispatch into the frame.
    pub(crate) fn sigmoid_bias_route_rows(
        &mut self,
        call: SigmoidBiasRouteCall<'_>,
    ) -> Result<(), EngError> {
        let shared = self.shared();
        let (bindings, params) = plan_sigmoid_bias_route(shared, &call)?;
        let kernel = shared.kernel(KERNEL_SIGMOID_BIAS_ROUTE, SOURCE)?;
        let grid: Grid = [ROUTE_THREADS, call.rows, 1];
        self.encode(&kernel, &bindings, &params, grid, [ROUTE_THREADS, 1, 1], 1)
    }

    /// Encodes one batched arbitrary-width RMSNorm dispatch into the frame.
    pub(crate) fn rms_plain_rows(&mut self, call: RmsPlainCall<'_>) -> Result<(), EngError> {
        let shared = self.shared();
        let (bindings, params) = plan_rms_plain(shared, &call)?;
        let kernel = shared.kernel(KERNEL_RMS_PLAIN, SOURCE)?;
        let grid: Grid = [WIDE_THREADS, call.rows, 1];
        self.encode(&kernel, &bindings, &params, grid, [WIDE_THREADS, 1, 1], 1)
    }

    /// Encodes one batched arbitrary-width affine LayerNorm dispatch into the frame.
    pub(crate) fn layer_norm_rows(&mut self, call: LayerNormCall<'_>) -> Result<(), EngError> {
        let shared = self.shared();
        let (bindings, params) = plan_layer_norm(shared, &call)?;
        let kernel = shared.kernel(KERNEL_LAYER_NORM, SOURCE)?;
        let grid: Grid = [WIDE_THREADS, call.rows, 1];
        self.encode(&kernel, &bindings, &params, grid, [WIDE_THREADS, 1, 1], 1)
    }

    /// Encodes one elementwise vector addition dispatch into the frame.
    pub(crate) fn vec_add(&mut self, call: VecAddCall<'_>) -> Result<(), EngError> {
        let shared = self.shared();
        let (bindings, params) = plan_vec_add(shared, &call)?;
        let kernel = shared.kernel(KERNEL_VEC_ADD, SOURCE)?;
        let grid: Grid = [call.count.div_ceil(WIDE_THREADS) * WIDE_THREADS, 1, 1];
        self.encode(&kernel, &bindings, &params, grid, [WIDE_THREADS, 1, 1], 1)
    }

    /// Encodes one in-place scaled row bias dispatch into the frame.
    pub(crate) fn rows_add_scaled_bias(
        &mut self,
        call: RowsAddScaledBiasCall<'_>,
    ) -> Result<(), EngError> {
        let shared = self.shared();
        let (bindings, params) = plan_rows_add_scaled_bias(shared, &call)?;
        let kernel = shared.kernel(KERNEL_ROWS_ADD_SCALED_BIAS, SOURCE)?;
        let grid: Grid = [call.dim.div_ceil(WIDE_THREADS) * WIDE_THREADS, call.rows, 1];
        self.encode(&kernel, &bindings, &params, grid, [WIDE_THREADS, 1, 1], 1)
    }

    /// Encodes one weighted row reduction dispatch into the frame.
    pub(crate) fn weighted_sum_rows(
        &mut self,
        call: WeightedSumRowsCall<'_>,
    ) -> Result<(), EngError> {
        let shared = self.shared();
        let (bindings, params) = plan_weighted_sum_rows(shared, &call)?;
        let kernel = shared.kernel(KERNEL_WEIGHTED_SUM_ROWS, SOURCE)?;
        let grid: Grid = [call.dim.div_ceil(WIDE_THREADS) * WIDE_THREADS, 1, 1];
        self.encode(&kernel, &bindings, &params, grid, [WIDE_THREADS, 1, 1], 1)
    }

    /// Encodes one bit-exact multi-stream broadcast dispatch into the frame.
    pub(crate) fn hc_broadcast(&mut self, call: HcBroadcastCall<'_>) -> Result<(), EngError> {
        let shared = self.shared();
        let (bindings, params) = plan_hc_broadcast(shared, &call)?;
        let kernel = shared.kernel(KERNEL_HC_BROADCAST, SOURCE)?;
        let grid: Grid = [WIDE_THREADS, call.rows, call.streams];
        self.encode(&kernel, &bindings, &params, grid, [WIDE_THREADS, 1, 1], 1)
    }

    /// Encodes one per-row mean collapse dispatch into the frame.
    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "consumed by Raon-1 Metal step wiring in #164 Phase 3"
        )
    )]
    pub(crate) fn hc_mean_rows(&mut self, call: HcMeanRowsCall<'_>) -> Result<(), EngError> {
        let shared = self.shared();
        let (bindings, params) = plan_hc_mean_rows(shared, &call)?;
        let kernel = shared.kernel(KERNEL_HC_MEAN_ROWS, SOURCE)?;
        let grid: Grid = [WIDE_THREADS, call.rows, 1];
        self.encode(&kernel, &bindings, &params, grid, [WIDE_THREADS, 1, 1], 1)
    }

    /// Encodes one 4-stream mixed hyper-connection read dispatch into the frame.
    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "consumed by Raon-1 Metal step wiring in #164 Phase 3"
        )
    )]
    pub(crate) fn hc_read_rows(&mut self, call: HcReadCall<'_>) -> Result<(), EngError> {
        let shared = self.shared();
        let (bindings, params) = plan_hc_read(shared, &call)?;
        let kernel = shared.kernel(KERNEL_HC_READ_ROWS, SOURCE)?;
        let grid: Grid = [WIDE_THREADS, call.rows, 1];
        self.encode(&kernel, &bindings, &params, grid, [WIDE_THREADS, 1, 1], 1)
    }

    /// Encodes one SiTU gated activation dispatch into the frame.
    pub(crate) fn situ_rows(&mut self, call: SituRowsCall<'_>) -> Result<(), EngError> {
        let shared = self.shared();
        let (bindings, params) = plan_situ_rows(shared, &call)?;
        let kernel = shared.kernel(KERNEL_SITU_ROWS, SOURCE)?;
        let grid: Grid = [WIDE_THREADS, call.rows, 1];
        self.encode(&kernel, &bindings, &params, grid, [WIDE_THREADS, 1, 1], 1)
    }

    /// Encodes one elementwise gated multiplication dispatch into the frame.
    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "consumed by Raon-1 Metal step wiring in #164 Phase 3"
        )
    )]
    pub(crate) fn gated_mul(&mut self, call: GatedMulCall<'_>) -> Result<(), EngError> {
        let shared = self.shared();
        let (bindings, params) = plan_gated_mul(shared, &call)?;
        let kernel = shared.kernel(KERNEL_GATED_MUL, SOURCE)?;
        let grid: Grid = [call.count.div_ceil(WIDE_THREADS) * WIDE_THREADS, 1, 1];
        self.encode(&kernel, &bindings, &params, grid, [WIDE_THREADS, 1, 1], 1)
    }

    /// Encodes one channel-decay RDA pack dispatch into the frame.
    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "consumed by Raon-1 Metal step wiring in #164 Phase 3"
        )
    )]
    pub(crate) fn rda_pack_rows(&mut self, call: RdaPackCall<'_>) -> Result<(), EngError> {
        let shared = self.shared();
        let (bindings, params) = plan_rda_pack_rows(shared, &call)?;
        let kernel = shared.kernel(KERNEL_RDA_PACK_ROWS, SOURCE)?;
        let grid: Grid = [WIDE_THREADS, call.rows, 1];
        self.encode(&kernel, &bindings, &params, grid, [WIDE_THREADS, 1, 1], 1)
    }
}
