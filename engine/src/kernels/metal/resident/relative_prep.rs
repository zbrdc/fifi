//! The prep of one relative attention row, the contract of the CUDA adapter's resident relative
//! prep (`kernels/cuda/resident/relative_prep.rs`, `relative_prep_direct`), which is the device op
//! of `family/step/attend/relative.rs`'s `prep_row`. One threadgroup of 128 threads a head
//! and plane. The query row is scaled channel by channel and clipped by head to `qk_limit`. The
//! relative coefficients are scaled channel by channel and clipped by head to `rel_limit`. A head's
//! scale is `min(1, limit / (sqrt(sum of squares) + 1e-6))`, the sum in the head's channel order.
//! The raw key and value are convolved with their taps (the newest lag first, channel-major)
//! and the newest history rows. The raw row is added, the norm `1 / sqrt(5)` is applied, and the
//! two histories shift in place to the raw rows, dropping the oldest. The key is clipped by head to
//! `qk_limit`. The value is normed by head, `1 / sqrt(sum / 128 + eps)`. The query and relative
//! rows are rewritten in place, the key and value rows are written from the raw rows. Every
//! operation is its own rounding. With a [`LogScale`] and the row's position, the clipped query
//! and relative values take `1 + alpha * ln((pos + 1) / floor)` more at a position of at least the
//! floor. They take exactly 1 below the floor. The CUDA kernel computes that scale on the device,
//! the logarithm in double. Metal has no `double` on Apple's GPUs (the compile probe of 2026-11-28
//! on an M4 Max). Thus the wrapper computes it here in f64, rounded once to f32. The kernel takes
//! it as a parameter. The shared status word is stored 0, and each head and plane stores its flag.
//! The flag is 1 for a gate that was not finite. It is the same for a sink of a query head that was
//! not finite. It is the same for a sum, a value or a result of the head that was not finite.
//!
//! [`Frame::relative_prep`] encodes one kernel into the open command buffer of a frame. The call
//! allocates nothing and copies nothing. The norm is computed here in f32, as the CUDA kernel
//! does on the device: `taps + 1`, the square root, the reciprocal, each rounded.
//!
//! Every refusal is a `BadRequest` and happens before any native call. The reason is that a status
//! from the native layer other than a missing device latches the backend terminal. A refused call
//! changes nothing.

use std::mem::size_of;

use crate::EngError;

use super::super::context::{Grid, Shared};
use super::super::frame::Frame;
use super::super::native::Binding;
use super::super::{DeviceRange, MetalContext};
use super::{RANGE_ALIGN, overlaps, require_range};

#[cfg(test)]
mod tests;

const SOURCE: &str = include_str!("../native/relative_prep.metal");
const KERNEL: &str = "relative_prep";
const DYNAMIC_KERNEL: &str = "relative_prep_dynamic";
const BATCH_KERNEL: &str = "relative_prep_batch";
const DYNAMIC_BATCH_KERNEL: &str = "relative_prep_dynamic_batch";
/// The channels of a head.
pub(crate) const PREP_WIDTH: usize = 128;
/// The taps of the key and value convolutions.
pub(crate) const PREP_TAPS: usize = 4;
/// The most query heads and the most K/V heads of one call, the CUDA adapter's maximum.
pub(crate) const PREP_MAX_HEADS: usize = 128;
/// The greatest position word, on both adapters.
const MAX_WORD: usize = (1 << 30) - 1;
/// Threads a threadgroup: one a channel.
const THREADS: usize = PREP_WIDTH;
const VALUE_BYTES: usize = 4;
/// The names of the fifteen ranges, in the kernel's order.
const NAMES: [&str; 15] = [
    "query row",
    "relative row",
    "raw key row",
    "raw value row",
    "key row",
    "value row",
    "sink logits",
    "gate logits",
    "query scale",
    "relative scale",
    "key taps",
    "value taps",
    "key history",
    "value history",
    "status words",
];

/// The kernel's parameters, the layout of `PrepParams` in the shader.
#[derive(Clone, Copy)]
struct PrepParams {
    queries: i32,
    kv: i32,
    dims: i32,
    history: i32,
    qk_limit: f32,
    rel_limit: f32,
    eps: f32,
    position_scale: f32,
    norm: f32,
}
const _: () = assert!(size_of::<PrepParams>() == 36);

/// The heads of one call.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct PrepShape {
    pub(crate) queries: usize,
    pub(crate) kv: usize,
    /// The relative dimensions of a query head, at most [`PREP_WIDTH`].
    pub(crate) dims: usize,
}

impl PrepShape {
    /// The words of the fifteen ranges, in [`NAMES`] order.
    fn words(self) -> [usize; 15] {
        let q = self.queries * PREP_WIDTH;
        let rel = self.queries * self.dims;
        let kv = self.kv * PREP_WIDTH;
        [
            q,
            rel,
            kv,
            kv,
            kv,
            kv,
            self.queries,
            q,
            q,
            rel,
            kv * PREP_TAPS,
            kv * PREP_TAPS,
            kv * (PREP_TAPS - 1),
            kv * (PREP_TAPS - 1),
            1 + 2 * (self.queries + self.kv),
        ]
    }
}

/// The scale of the clipped query and relative coefficients by the row's position, for a visit
/// that attends over the whole context. The scale is `1 + alpha * ln((pos + 1) / floor)` at a
/// position of at least `floor`, exactly 1 below it. A mirror of the CUDA adapter's `LogScale`,
/// which a Mac build cannot name. The same fields and the same rule.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct LogScale {
    pub(crate) floor: u32,
    pub(crate) alpha: f32,
}

impl LogScale {
    fn valid(self) -> bool {
        (1..=MAX_WORD as u32).contains(&self.floor) && self.alpha.is_finite() && self.alpha >= 0.0
    }
}

/// The limits and the epsilon of the prep, and the position scale of a visit that has one.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct PrepMath {
    pub(crate) qk_limit: f32,
    pub(crate) rel_limit: f32,
    pub(crate) eps: f32,
    pub(crate) log: Option<LogScale>,
}

/// One prep. The query and relative rows are rewritten in place. The key and value rows are written
/// from the raw rows. The histories are shifted in place. Every pair of ranges shares no byte.
#[derive(Clone, Copy)]
pub(crate) struct PrepCall<'b> {
    pub(crate) q: DeviceRange<'b>,
    pub(crate) relative: DeviceRange<'b>,
    pub(crate) raw_k: DeviceRange<'b>,
    pub(crate) raw_v: DeviceRange<'b>,
    pub(crate) k: DeviceRange<'b>,
    pub(crate) v: DeviceRange<'b>,
    pub(crate) sinks: DeviceRange<'b>,
    pub(crate) gates: DeviceRange<'b>,
    pub(crate) query_scale: DeviceRange<'b>,
    pub(crate) relative_scale: DeviceRange<'b>,
    pub(crate) key_taps: DeviceRange<'b>,
    pub(crate) value_taps: DeviceRange<'b>,
    pub(crate) key_history: DeviceRange<'b>,
    pub(crate) value_history: DeviceRange<'b>,
    pub(crate) status: DeviceRange<'b>,
    /// The row's position, given exactly for a call with `math.log`.
    pub(crate) position: Option<i32>,
    pub(crate) shape: PrepShape,
    /// The history rows the convolution reads: `history` lags, each of `kv * 128` words.
    pub(crate) history: usize,
    pub(crate) math: PrepMath,
}

/// A call after its checks: its bindings in the kernel's order, the shader and its parameters.
#[derive(Clone, Copy)]
struct PrepPlan {
    ranges: [Binding; 15],
    params: PrepParams,
}

impl MetalContext {
    /// One prep: a frame of one dispatch, drained.
    pub(crate) fn relative_prep(&self, call: PrepCall<'_>) -> Result<(), EngError> {
        let mut frame = self.frame();
        frame.relative_prep(call)?;
        frame.drain().map(|_| ())
    }
}

impl Frame {
    /// Encodes one prep into the frame.
    pub(crate) fn relative_prep(&mut self, call: PrepCall<'_>) -> Result<(), EngError> {
        let shared = self.shared();
        let plan = plan_prep(shared, &call)?;
        let function = shared.kernel(KERNEL, SOURCE)?;
        let PrepPlan { ranges, params } = plan;
        let bound: Vec<Binding> = ranges.into_iter().collect();
        let PrepParams {
            queries,
            kv,
            dims,
            history,
            qk_limit,
            rel_limit,
            eps,
            position_scale,
            norm,
        } = params;
        let ints = [queries, kv, dims, history];
        let floats = [qk_limit, rel_limit, eps, position_scale, norm];
        let mut bytes = [0u8; 36];
        for (slot, i) in ints.into_iter().enumerate() {
            bytes[slot * VALUE_BYTES..slot * VALUE_BYTES + VALUE_BYTES]
                .copy_from_slice(&i.to_le_bytes());
        }
        for (slot, f) in floats.into_iter().enumerate() {
            let at = (slot + ints.len()) * VALUE_BYTES;
            bytes[at..at + VALUE_BYTES].copy_from_slice(&f.to_le_bytes());
        }
        // One threadgroup a head and plane, 128 threads each.
        let groups = 2 * (params.queries as usize + params.kv as usize);
        let grid: Grid = [groups * THREADS, 1, 1];
        self.encode(&function, &bound, &bytes, grid, [THREADS, 1, 1], 1)
    }

    /// Encodes one global-visit prep with static + dynamic K/V taps (`norm = 1 / sqrt(2*taps + 1)`).
    pub(crate) fn relative_prep_dynamic(
        &mut self,
        call: PrepCall<'_>,
        dyn_k: DeviceRange<'_>,
        dyn_v: DeviceRange<'_>,
    ) -> Result<(), EngError> {
        let shared = self.shared();
        let mut plan = plan_prep(shared, &call)?;
        let dyn_bytes = call.shape.kv * PREP_TAPS * VALUE_BYTES;
        require_range(shared, "dynamic key taps", &dyn_k, dyn_bytes, RANGE_ALIGN)?;
        require_range(shared, "dynamic value taps", &dyn_v, dyn_bytes, RANGE_ALIGN)?;
        plan.params.norm = ((2 * PREP_TAPS + 1) as f32).sqrt().recip();
        let function = shared.kernel(DYNAMIC_KERNEL, SOURCE)?;
        let mut bound: Vec<Binding> = plan.ranges.into_iter().collect();
        bound.push(dyn_k.binding());
        bound.push(dyn_v.binding());
        let PrepParams {
            queries,
            kv,
            dims,
            history,
            qk_limit,
            rel_limit,
            eps,
            position_scale,
            norm,
        } = plan.params;
        let ints = [queries, kv, dims, history];
        let floats = [qk_limit, rel_limit, eps, position_scale, norm];
        let mut bytes = [0u8; 36];
        for (slot, i) in ints.into_iter().enumerate() {
            bytes[slot * VALUE_BYTES..slot * VALUE_BYTES + VALUE_BYTES]
                .copy_from_slice(&i.to_le_bytes());
        }
        for (slot, f) in floats.into_iter().enumerate() {
            let at = (slot + ints.len()) * VALUE_BYTES;
            bytes[at..at + VALUE_BYTES].copy_from_slice(&f.to_le_bytes());
        }
        let groups = 2 * (queries as usize + kv as usize);
        let grid: Grid = [groups * THREADS, 1, 1];
        self.encode(&function, &bound, &bytes, grid, [THREADS, 1, 1], 1)
    }

    /// Encodes causal multi-row relative prep across `n_tokens` sequential tokens.
    pub(crate) fn relative_prep_batch(
        &mut self,
        call: PrepCall<'_>,
        n_tokens: usize,
        pos_scales: DeviceRange<'_>,
        dynamic_taps: Option<(DeviceRange<'_>, DeviceRange<'_>)>,
    ) -> Result<(), EngError> {
        if n_tokens == 0 || i32::try_from(n_tokens).is_err() {
            return Err(EngError::BadRequest(format!(
                "relative prep batch requires n_tokens >= 1, got {n_tokens}"
            )));
        }
        let PrepShape { queries, kv, dims } = call.shape;
        let PrepMath {
            qk_limit,
            rel_limit,
            eps,
            log,
        } = call.math;
        if !(1..=PREP_MAX_HEADS).contains(&queries)
            || !(1..=PREP_MAX_HEADS).contains(&kv)
            || !(1..=PREP_WIDTH).contains(&dims)
            || call.history >= PREP_TAPS
        {
            return Err(EngError::BadRequest(format!(
                "invalid relative prep batch shape ({queries}, {kv}, {dims}, history={})",
                call.history
            )));
        }
        if ![qk_limit, rel_limit, eps]
            .into_iter()
            .all(|v| v.is_finite() && v > 0.0)
        {
            return Err(EngError::BadRequest(
                "relative prep batch takes finite positive limits and eps".to_owned(),
            ));
        }
        let shared = self.shared();
        let unit = call.shape.words();
        // Per-token ranges are indices 0..8 (`q, relative, raw_k, raw_v, k, v, sinks, gates`).
        // Shared ranges are indices 8..15 (`scales, taps, histories, status`).
        let ranges = [
            call.q,
            call.relative,
            call.raw_k,
            call.raw_v,
            call.k,
            call.v,
            call.sinks,
            call.gates,
            call.query_scale,
            call.relative_scale,
            call.key_taps,
            call.value_taps,
            call.key_history,
            call.value_history,
            call.status,
        ];
        for (idx, ((name, range), words)) in NAMES.into_iter().zip(&ranges).zip(unit).enumerate() {
            let need_words = if idx < 8 {
                words.checked_mul(n_tokens).ok_or_else(|| {
                    EngError::BadRequest("relative prep batch size overflow".to_owned())
                })?
            } else {
                words
            };
            require_range(shared, name, range, need_words * VALUE_BYTES, RANGE_ALIGN)?;
        }
        require_range(
            shared,
            "pos_scales",
            &pos_scales,
            n_tokens * VALUE_BYTES,
            RANGE_ALIGN,
        )?;
        for (i, (a, range)) in NAMES.into_iter().zip(&ranges).enumerate() {
            if let Some(b) = NAMES[..i]
                .iter()
                .zip(&ranges[..i])
                .find(|(_, other)| overlaps(range, other))
                .map(|(name, _)| *name)
            {
                return Err(EngError::BadRequest(format!(
                    "two ranges of the relative prep batch overlap: {b} and {a}"
                )));
            }
            if overlaps(range, &pos_scales) {
                return Err(EngError::BadRequest(format!(
                    "relative prep batch pos_scales overlaps {a}"
                )));
            }
        }
        let mut bound: Vec<Binding> = ranges.into_iter().map(|r| r.binding()).collect();
        let (kname, norm_val) = if let Some((dyn_k, dyn_v)) = dynamic_taps {
            let dyn_bytes = n_tokens
                .checked_mul(kv)
                .and_then(|v| v.checked_mul(PREP_TAPS * VALUE_BYTES))
                .ok_or_else(|| {
                    EngError::BadRequest("relative prep dynamic batch overflow".to_owned())
                })?;
            require_range(shared, "dynamic key taps", &dyn_k, dyn_bytes, RANGE_ALIGN)?;
            require_range(shared, "dynamic value taps", &dyn_v, dyn_bytes, RANGE_ALIGN)?;
            bound.push(dyn_k.binding());
            bound.push(dyn_v.binding());
            (
                DYNAMIC_BATCH_KERNEL,
                ((2 * PREP_TAPS + 1) as f32).sqrt().recip(),
            )
        } else {
            (BATCH_KERNEL, norm())
        };
        bound.push(pos_scales.binding());
        let ints = [
            queries as i32,
            kv as i32,
            dims as i32,
            call.history as i32,
            n_tokens as i32,
            i32::from(log.is_some()),
        ];
        let floats = [qk_limit, rel_limit, eps, norm_val];
        let mut bytes = [0u8; 40];
        for (slot, i) in ints.into_iter().enumerate() {
            bytes[slot * VALUE_BYTES..slot * VALUE_BYTES + VALUE_BYTES]
                .copy_from_slice(&i.to_le_bytes());
        }
        for (slot, f) in floats.into_iter().enumerate() {
            let at = (slot + ints.len()) * VALUE_BYTES;
            bytes[at..at + VALUE_BYTES].copy_from_slice(&f.to_le_bytes());
        }
        let function = shared.kernel(kname, SOURCE)?;
        let groups = 2 * (queries + kv);
        let grid: Grid = [groups * THREADS, 1, 1];
        self.encode(&function, &bound, &bytes, grid, [THREADS, 1, 1], 1)
    }
}

/// The rules of the CUDA adapter, in its order: the scale and its position, the shape. Then come
/// the limits, the fifteen ranges, each of its bytes, and the rule that every pair is apart.
fn plan_prep(shared: &Shared, call: &PrepCall<'_>) -> Result<PrepPlan, EngError> {
    let PrepCall {
        q,
        relative,
        raw_k,
        raw_v,
        k,
        v,
        sinks,
        gates,
        query_scale,
        relative_scale,
        key_taps,
        value_taps,
        key_history,
        value_history,
        status,
        position,
        shape,
        history,
        math,
    } = *call;
    let PrepMath {
        qk_limit,
        rel_limit,
        eps,
        log,
    } = math;
    if log.is_some() != position.is_some() {
        return Err(EngError::BadRequest(
            "a relative prep takes the row's position exactly when it scales by it".to_owned(),
        ));
    }
    if log.is_some_and(|scale| !scale.valid()) {
        let LogScale { floor, alpha } = log.unwrap_or(LogScale {
            floor: 0,
            alpha: 0.0,
        });
        return Err(EngError::BadRequest(format!(
            "the position scale takes a floor of 1 to {MAX_WORD} and a finite alpha of at least zero, got floor {floor}, alpha {alpha}"
        )));
    }
    let PrepShape { queries, kv, dims } = shape;
    if !(1..=PREP_MAX_HEADS).contains(&queries)
        || !(1..=PREP_MAX_HEADS).contains(&kv)
        || !(1..=PREP_WIDTH).contains(&dims)
        || history >= PREP_TAPS
    {
        return Err(EngError::BadRequest(format!(
            "the relative prep takes 1 to {PREP_MAX_HEADS} query heads, 1 to {PREP_MAX_HEADS} K/V heads, 1 to {PREP_WIDTH} relative dimensions and at most {} history rows, got {queries}, {kv}, {dims}, {history}",
            PREP_TAPS - 1
        )));
    }
    if ![qk_limit, rel_limit, eps]
        .into_iter()
        .all(|v| v.is_finite() && v > 0.0)
    {
        return Err(EngError::BadRequest(
            "the relative prep takes finite limits and an epsilon above zero".to_owned(),
        ));
    }
    let ranges = [
        q,
        relative,
        raw_k,
        raw_v,
        k,
        v,
        sinks,
        gates,
        query_scale,
        relative_scale,
        key_taps,
        value_taps,
        key_history,
        value_history,
        status,
    ];
    for ((name, range), words) in NAMES.into_iter().zip(&ranges).zip(shape.words()) {
        require_range(shared, name, range, words * VALUE_BYTES, RANGE_ALIGN)?;
    }
    for (i, (a, range)) in NAMES.into_iter().zip(&ranges).enumerate() {
        if let Some(b) = NAMES[..i]
            .iter()
            .zip(&ranges[..i])
            .find(|(_, other)| overlaps(range, other))
            .map(|(name, _)| *name)
        {
            return Err(EngError::BadRequest(format!(
                "two ranges of the relative prep overlap: {b} and {a}"
            )));
        }
    }
    Ok(PrepPlan {
        ranges: ranges.map(|range| range.binding()),
        params: PrepParams {
            queries: queries as i32,
            kv: kv as i32,
            dims: dims as i32,
            history: history as i32,
            qk_limit,
            rel_limit,
            eps,
            position_scale: match (log, position) {
                (Some(scale), Some(position)) => position_scale(position, scale),
                _ => 1.0,
            },
            norm: norm(),
        },
    })
}

/// The norm, as the CUDA kernel computes it on the device: `taps + 1` as f32, the square root,
/// the reciprocal, each rounded to nearest even.
fn norm() -> f32 {
    (PREP_TAPS as f32 + 1.0).sqrt().recip()
}

/// The position scale, the CUDA `log_query_scale` rule on the host: exactly 1 below the floor, else
/// `1 + alpha * ln((pos + 1) / floor)`. The division, the product and the add are each one
/// rounding, the logarithm in double and rounded once.
pub(crate) fn position_scale(position: i32, scale: LogScale) -> f32 {
    if position < scale.floor as i32 {
        return 1.0;
    }
    let n = (i64::from(position) + 1) as f32;
    let ratio = n / scale.floor as f32;
    1.0 + scale.alpha * (f64::from(ratio).ln() as f32)
}
