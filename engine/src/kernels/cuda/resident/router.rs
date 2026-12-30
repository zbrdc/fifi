//! The device router of the resident decode step computes logits against the F32 router matrix. It
//! computes softmax, the top `k` probabilities, and weights renormalized over the selected set. It
//! also computes a status bit for a faulty row, plus the sigmoid of the shared-expert gate for
//! models that have one.
//!
//! Routing runs on the device so that the expert ids never reach the host. The expert kernel reads
//! them from device memory.
//!
//! [`CudaContext::router`] queues two kernels on a [`DeviceStream`] and returns. It allocates
//! nothing, copies nothing, and never synchronizes. A fault in the queued work surfaces at the next
//! synchronize of the stream and latches the backend there. The caller owns the order. `x` must
//! hold its data before the call is queued. Any read of `ids`, `weights`, `shared_gate`,
//! and `status` must happen behind the stream (an event or a synchronize).
//!
//! The rule is the one of `route_experts` with `Router::SoftmaxTopK { renorm: true }`. It
//! computes `p = softmax(x . W^T)` over all `n_expert` logits. It ranks by `p` descending
//! and then by the lower expert index. It sets
//! `weights = p / (sum of the selected p in rank order)`. It sets
//! `shared_gate = sigmoid(dot(x, w_shared))`. The device does the exp and the sums in f32 with a
//! fixed order. Thus the values equal the host rule within the class R1 tolerance, not bit for
//! bit. The order of the logits does not depend on the launch. A call of 8 or more rows (a
//! prefill chunk) shares each load of the router matrix across a tile of tokens. A smaller call
//! (decode) uses one warp per dot product. Both give the same logit bits for every row. The sole
//! exception is the sign of an exact zero for any `hidden / 4` that is not a multiple of 512
//! (see `router.cu`).
//!
//! Fault convention: a row is faulty for a non-finite logit or a non-finite gate dot. A row is also
//! faulty for a softmax denominator or selected sum that is not a finite positive number. The
//! faulty row gets ids -1 in every slot, weights 0, and gate 0. An id outside `[0, n_expert)` makes
//! the expert kernel write NaN. The router also ORs [`ROUTER_STATUS_BIT`] into `status`. The router
//! never clears `status`. The step zeroes it at entry. A router fault read after an invalid step
//! state (status mask 4) is not a model fault.
//!
//! Every range is a checked [`DeviceRange`]. Before any native call, the wrapper proves that the
//! stream and every buffer belong to this context. It also proves the shape limits and that each
//! range is aligned and holds the bytes the call uses. It proves that the ranges the launch writes
//! overlap no other range of the call. `native::resident::router` and the C entry repeat these
//! checks. Thus a rejection is always a `BadRequest` here and never a terminal adapter failure. A
//! refused call changes nothing.
#![cfg_attr(
    not(test),
    expect(dead_code, reason = "staged for the resident decode step")
)]

use crate::EngError;
use crate::kernels::cuda::context::{
    Claim, CudaContext, DeviceRange, DeviceStream, require_apart, require_fit,
};
use crate::kernels::cuda::native::resident::RawRange;
use crate::kernels::cuda::native::resident::router::{
    RouterInts, RouterLogitsRaw, RouterRaw, RouterSigmoidBiasRaw, RouterSigmoidRaw, router_launch,
    router_logits_launch, router_sigmoid_launch,
};

pub(crate) const ROUTER_STATUS_BIT: i32 = 1;

pub(crate) const MAX_ROWS: usize = 4096;
const MAX_HIDDEN: usize = 65536;
const MAX_EXPERTS: usize = 512;
const MAX_TOP_K: usize = 32;

/// Qwen3.6 is `hidden` 2048, `n_expert` 256, `top_k` 8, `m` 1. Flash-Next is `hidden` 2560,
/// `n_expert` 512, `top_k` 10.
#[derive(Debug, Clone, Copy)]
pub(crate) struct RouterShape {
    pub(crate) m: usize,
    pub(crate) hidden: usize,
    pub(crate) n_expert: usize,
    pub(crate) top_k: usize,
}

pub(crate) struct RouterWeights<'b> {
    /// `[n_expert][hidden]`, expert-major (GGUF `ffn_gate_inp`).
    pub(crate) w: DeviceRange<'b>,
    /// `[hidden]` (GGUF `ffn_gate_inp_shexp`), or `None` for a model without a shared expert.
    /// Given together with `shared_gate`, or not at all.
    pub(crate) w_shared: Option<DeviceRange<'b>>,
}

pub(crate) struct RouterOut<'b> {
    /// i32 `[m][top_k]` in rank order. It holds -1 in every slot of a faulty row.
    pub(crate) ids: DeviceRange<'b>,
    /// f32 `[m][top_k]`, `p_i / sum(p)` over the selected set. It is 0 on a faulty row.
    pub(crate) weights: DeviceRange<'b>,
    /// f32 `[m]`, `sigmoid(dot(x, w_shared))`. It is 0 on a faulty row. This field is `Some` for
    /// the exact same calls as `w_shared`.
    pub(crate) shared_gate: Option<DeviceRange<'b>>,
    /// One device i32 word. The router ORs in [`ROUTER_STATUS_BIT`] for any faulty row. It holds at
    /// least 4 bytes and is 4-aligned.
    pub(crate) status: DeviceRange<'b>,
}

pub(crate) struct RouterCall<'b> {
    pub(crate) shape: RouterShape,
    /// f32 `[m][hidden]`, 16-byte aligned: the normalized row, not its fp16 pack.
    pub(crate) x: DeviceRange<'b>,
    pub(crate) weights: RouterWeights<'b>,
    /// f32 scratch `[m][n_expert + 1]` ([`router_logits_bytes`] bytes). The last column holds the
    /// shared-gate dot.
    pub(crate) logits: DeviceRange<'b>,
    pub(crate) out: RouterOut<'b>,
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
    EngError::BadRequest("the CUDA router sizes overflow".to_owned())
}

fn bytes_of(shape: &RouterShape) -> Result<Bytes, EngError> {
    let product = |factors: &[usize]| {
        factors
            .iter()
            .try_fold(1usize, |acc, factor| acc.checked_mul(*factor))
            .ok_or_else(overflow)
    };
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

pub(crate) fn router_logits_bytes(shape: RouterShape) -> Result<usize, EngError> {
    bytes_of(&shape).map(|bytes| bytes.logits)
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
        "the CUDA router takes m 1 to {MAX_ROWS}, hidden a multiple of 4 up to {MAX_HIDDEN}, \
         n_expert 1 to {MAX_EXPERTS} and top_k 1 to min(n_expert, {MAX_TOP_K}); \
         got m {m}, hidden {hidden}, n_expert {n_expert}, top_k {top_k}"
    )))
}

fn check_pair(call: &RouterCall<'_>) -> Result<(), EngError> {
    if call.weights.w_shared.is_some() == call.out.shared_gate.is_some() {
        return Ok(());
    }
    Err(EngError::BadRequest(
        "the CUDA router needs w_shared and shared_gate together or neither".to_owned(),
    ))
}

fn check_fit(call: &RouterCall<'_>, need: &Bytes) -> Result<(), EngError> {
    require_fit("x", &call.x, need.x, 16)?;
    require_fit("w", &call.weights.w, need.w, 16)?;
    if let Some(w_shared) = &call.weights.w_shared {
        require_fit("w_shared", w_shared, need.w_shared, 16)?;
    }
    require_fit("logits", &call.logits, need.logits, 4)?;
    require_fit("ids", &call.out.ids, need.picks, 4)?;
    require_fit("weights", &call.out.weights, need.picks, 4)?;
    if let Some(gate) = &call.out.shared_gate {
        require_fit("shared_gate", gate, need.gate, 4)?;
    }
    require_fit("status", &call.out.status, 4, 4)
}

fn check_apart<'b>(call: &RouterCall<'b>, need: &Bytes) -> Result<(), EngError> {
    let mut outputs = vec![
        Claim::of("ids", &call.out.ids, need.picks),
        Claim::of("weights", &call.out.weights, need.picks),
    ];
    if let Some(gate) = &call.out.shared_gate {
        outputs.push(Claim::of("shared_gate", gate, need.gate));
    }
    outputs.push(Claim::of("logits", &call.logits, need.logits));
    outputs.push(Claim::of("status", &call.out.status, 4));
    let mut inputs = vec![
        Claim::of("x", &call.x, need.x),
        Claim::of("w", &call.weights.w, need.w),
    ];
    if let Some(w_shared) = &call.weights.w_shared {
        inputs.push(Claim::of("w_shared", w_shared, need.w_shared));
    }
    for (index, output) in outputs.iter().enumerate() {
        for input in &inputs {
            require_apart(output, input)?;
        }
        for other in &outputs[index + 1..] {
            require_apart(output, other)?;
        }
    }
    Ok(())
}

fn to_int(name: &str, value: usize) -> Result<std::ffi::c_int, EngError> {
    std::ffi::c_int::try_from(value)
        .map_err(|_| EngError::BadRequest(format!("the CUDA router {name} exceeds i32")))
}

impl CudaContext {
    fn plan_router<'b>(&self, call: &RouterCall<'b>) -> Result<RouterRaw<'b>, EngError> {
        let raw = |range: &DeviceRange<'b>| self.raw_range(range);
        let optional = |range: &Option<DeviceRange<'b>>| -> Result<Option<RawRange<'b>>, EngError> {
            range.as_ref().map(raw).transpose()
        };
        let ranges = (
            raw(&call.x)?,
            raw(&call.weights.w)?,
            optional(&call.weights.w_shared)?,
            raw(&call.logits)?,
        );
        let outs = (
            raw(&call.out.ids)?,
            raw(&call.out.weights)?,
            optional(&call.out.shared_gate)?,
            raw(&call.out.status)?,
        );
        check_shape(&call.shape)?;
        check_pair(call)?;
        let need = bytes_of(&call.shape)?;
        check_fit(call, &need)?;
        check_apart(call, &need)?;
        let ints = RouterInts {
            m: to_int("m", call.shape.m)?,
            hidden: to_int("hidden", call.shape.hidden)?,
            n_expert: to_int("n_expert", call.shape.n_expert)?,
            top_k: to_int("top_k", call.shape.top_k)?,
        };
        Ok(RouterRaw {
            x: ranges.0,
            w: ranges.1,
            w_shared: ranges.2,
            logits: ranges.3,
            ids: outs.0,
            weights: outs.1,
            shared_gate: outs.2,
            status: outs.3,
            ints,
        })
    }

    /// Queues the router of `call` on `stream`. It queues the logits kernel, then the selection
    /// kernel. The selection kernel runs one warp per token row. It computes softmax, the top
    /// `top_k` by probability then lower index, renormalization, the gate, and the fault check. The
    /// call returns after both kernels are queued. It does not wait.
    pub(crate) fn router(
        &self,
        stream: &DeviceStream,
        call: RouterCall<'_>,
    ) -> Result<(), EngError> {
        self.ensure_usable()?;
        let args = self.plan_router(&call)?;
        self.launch_on(stream, move |raw| router_launch(raw, args))
    }
}

/// Split router dot product. Input and weight rows are BF16-precision F32 storage. Output is
/// tightly packed F32 [m,n_expert], for shared BF16 publication next.
pub(crate) struct RouterLogitsCall<'a> {
    pub(crate) shape: RouterShape,
    pub(crate) x: DeviceRange<'a>,
    pub(crate) w: DeviceRange<'a>,
    pub(crate) logits: DeviceRange<'a>,
}

/// Optional selection bias: experts are ranked by score + bias while the weights stay the
/// unbiased scores. F32 `[n_expert]`, shared by every row.
pub(crate) enum RouterSigmoidBias<'a> {
    /// The kernel's own F32 sigmoid, ties broken by expert index, weights `p / sum` over the
    /// selected experts, and an empty sum is a fault. The profile Raon-1 serves with.
    KernelRounded(DeviceRange<'a>),
    /// Scores rounded as the Rust host rounds them, ties broken like `total_cmp`, weights
    /// `scale * p / max(selected sum, floor)`.
    HostRounded {
        values: DeviceRange<'a>,
        floor: f32,
        scale: f32,
    },
}

/// Sigmoid top-k with selected-only F32 normalization and no shared gate.
/// The caller applies any model-specific publication to the logits before selection.
pub(crate) struct RouterSigmoidCall<'a> {
    pub(crate) shape: RouterShape,
    pub(crate) bias: Option<RouterSigmoidBias<'a>>,
    pub(crate) logits: DeviceRange<'a>,
    pub(crate) ids: DeviceRange<'a>,
    pub(crate) weights: DeviceRange<'a>,
    pub(crate) status: DeviceRange<'a>,
}

fn split_plan(shape: RouterShape) -> Result<(Bytes, RouterInts), EngError> {
    check_shape(&shape)?;
    let mut need = bytes_of(&shape)?;
    need.logits = need.logits.checked_sub(need.gate).ok_or_else(overflow)?;
    let ints = RouterInts {
        m: to_int("m", shape.m)?,
        hidden: to_int("hidden", shape.hidden)?,
        n_expert: to_int("n_expert", shape.n_expert)?,
        top_k: to_int("top_k", shape.top_k)?,
    };
    Ok((need, ints))
}

/// Tightly packed split logits, excluding the legacy shared-gate scratch column.
pub(crate) fn router_packed_logits_bytes(shape: RouterShape) -> Result<usize, EngError> {
    split_plan(shape).map(|(need, _)| need.logits)
}

fn check_split_regions(
    context: &CudaContext,
    regions: &[(&'static str, &DeviceRange<'_>, usize, usize, bool)],
) -> Result<(), EngError> {
    for (index, &(name, range, bytes, align, written)) in regions.iter().enumerate() {
        context.raw_range(range)?;
        require_fit(name, range, bytes, align)?;
        for &(other_name, other, other_bytes, _, other_written) in &regions[..index] {
            if written || other_written {
                require_apart(
                    &Claim::of(name, range, bytes),
                    &Claim::of(other_name, other, other_bytes),
                )?;
            }
        }
    }
    Ok(())
}

impl CudaContext {
    /// Enqueues all router dots at once, reusing the legacy decode/tiled F32 kernels.
    /// No allocation, copy, synchronization, shared gate or BF16 conversion occurs here.
    pub(crate) fn router_logits_rows(
        &self,
        stream: &DeviceStream,
        call: RouterLogitsCall<'_>,
    ) -> Result<(), EngError> {
        self.ensure_usable()?;
        let (need, ints) = split_plan(call.shape)?;
        check_split_regions(
            self,
            &[
                ("x", &call.x, need.x, 16, false),
                ("w", &call.w, need.w, 16, false),
                ("logits", &call.logits, need.logits, 4, true),
            ],
        )?;
        let io = RouterLogitsRaw {
            x: self.raw_range(&call.x)?,
            w: self.raw_range(&call.w)?,
            logits: self.raw_range(&call.logits)?,
            ints,
        };
        self.launch_on(stream, move |raw| router_logits_launch(raw, io))
    }

    /// Enqueues F32 sigmoid selection for every row. The kernel checks all raw logits. Faulty rows
    /// set status bit0, IDs -1, and zero gates. The kernel never clears status.
    pub(crate) fn router_sigmoid_select_rows(
        &self,
        stream: &DeviceStream,
        call: RouterSigmoidCall<'_>,
    ) -> Result<(), EngError> {
        self.ensure_usable()?;
        let (need, ints) = split_plan(call.shape)?;
        let mut regions = [
            ("logits", &call.logits, need.logits, 4, false),
            ("ids", &call.ids, need.picks, 4, true),
            ("weights", &call.weights, need.picks, 4, true),
            ("status", &call.status, 4, 4, true),
            ("bias", &call.logits, 0, 4, false),
        ];
        let bias_bytes = call.shape.n_expert * 4;
        let bias = match &call.bias {
            Some(RouterSigmoidBias::KernelRounded(values)) => {
                regions[4] = ("bias", values, bias_bytes, 4, false);
                Some(RouterSigmoidBiasRaw::KernelRounded(self.raw_range(values)?))
            }
            Some(RouterSigmoidBias::HostRounded {
                values,
                floor,
                scale,
            }) => {
                if !floor.is_finite() || *floor <= 0.0 || !scale.is_finite() {
                    return Err(EngError::BadRequest(
                        "invalid CUDA sigmoid normalization".into(),
                    ));
                }
                regions[4] = ("bias", values, bias_bytes, 4, false);
                Some(RouterSigmoidBiasRaw::HostRounded {
                    values: self.raw_range(values)?,
                    floor: *floor,
                    scale: *scale,
                })
            }
            None => None,
        };
        let count = 4 + usize::from(bias.is_some());
        check_split_regions(self, &regions[..count])?;
        let io = RouterSigmoidRaw {
            bias,
            logits: self.raw_range(&call.logits)?,
            ids: self.raw_range(&call.ids)?,
            weights: self.raw_range(&call.weights)?,
            status: self.raw_range(&call.status)?,
            ints,
        };
        self.launch_on(stream, move |raw| router_sigmoid_launch(raw, io))
    }
}

#[cfg(all(test, feature = "native-cuda"))]
mod split_tests;
#[cfg(all(test, feature = "native-cuda"))]
mod tests;
