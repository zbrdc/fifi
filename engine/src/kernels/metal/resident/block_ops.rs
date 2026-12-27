//! Shared resident block operations on Metal.
//!
//! This module mirrors eight CUDA `resident/block_ops.rs` dispatches.
//! It covers static hyper-connection read, multi-stream broadcast, clamped squared ReLU,
//! and LayerNorm. It also covers sigmoid-bias top-k routing, weighted row reduction,
//! vector addition, and arbitrary-width RMSNorm.
//! RMSNorm and LayerNorm accumulate reductions in `f32` because Metal lacks `fp64`.
//! Every validation check returns `BadRequest` before any native call.

#[cfg(test)]
mod tests;

use crate::EngError;

use super::super::context::{Grid, Shared};
use super::super::frame::Frame;
use super::super::native::Binding;
use super::super::{DeviceRange, MetalContext};
use super::{RANGE_ALIGN, overlaps, require_range};

const SOURCE: &str = include_str!("../native/block_ops.metal");
const KERNEL_HC_STATIC_READ: &str = "hc_static_read_rows";
const KERNEL_CLAMPED_RELU2: &str = "clamped_relu2";
const KERNEL_SIGMOID_BIAS_ROUTE: &str = "sigmoid_bias_route_rows";
const KERNEL_RMS_PLAIN: &str = "rms_plain_rows";
const KERNEL_LAYER_NORM: &str = "layer_norm_rows";
const KERNEL_VEC_ADD: &str = "vec_add";
const KERNEL_WEIGHTED_SUM_ROWS: &str = "weighted_sum_rows";
const KERNEL_HC_BROADCAST: &str = "hc_broadcast";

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

fn overflow() -> EngError {
    EngError::BadRequest("Metal block_ops byte size overflows".to_owned())
}

fn byte_len(factors: &[usize]) -> Result<usize, EngError> {
    factors
        .iter()
        .try_fold(1usize, |acc, f| acc.checked_mul(*f))
        .ok_or_else(overflow)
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

fn write_words<const B: usize>(words: &[u32]) -> [u8; B] {
    debug_assert_eq!(words.len() * 4, B);
    let mut out = [0u8; B];
    for (slot, &w) in words.iter().enumerate() {
        out[slot * 4..slot * 4 + 4].copy_from_slice(&w.to_le_bytes());
    }
    out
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
}
