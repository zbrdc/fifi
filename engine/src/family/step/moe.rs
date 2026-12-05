//! The routed feed-forward block of a chunk.
//!
//! A router scores every expert for every token row and keeps the best few with their
//! weights. A shared expert runs on every row. Each kept expert runs the gated feed-forward on
//! its row: its gate and up projections, the activation, its down projection. The block's
//! output is the shared expert's rows plus the weighted rows of the kept experts. A few rows
//! go through the experts token by token; a chunk goes grouped by expert where the backend and
//! stacks allow it, so every expert's weights are read once.

#[cfg(feature = "native-cuda")]
use super::experts::Picks;
use super::ffn;
use super::rows::{DefaultBuffer, DefaultDevice, Device, Out, Rows, StepIo, q8};
use super::scratch::Alloc;
use crate::EngError;
#[cfg(feature = "native-cuda")]
use crate::kernels::cuda::prefill::gemm_q::gemm_q_grouped_act_bytes;
#[cfg(feature = "native-cuda")]
use crate::kernels::cuda::resident::dense_gemv::{
    DenseDtype, GgufMoeCall, GgufMoePicks, GgufMoeSchedule, GgufMoeShape, GgufMoeWeights,
};
#[cfg(feature = "native-cuda")]
use crate::kernels::cuda::resident::router::{
    RouterLogitsCall, RouterShape, RouterSigmoidBias, RouterSigmoidCall,
};
#[cfg(feature = "native-cuda")]
use crate::kernels::cuda::resident::step_params::StepStatus;
#[cfg(feature = "native-cuda")]
use crate::kernels::cuda::{CudaContext, DeviceRange, DeviceStream};

/// Rows from which the experts run grouped on backends that support grouped execution.
pub(super) const GROUPED_FROM: usize = 9;

#[cfg(feature = "native-cuda")]
pub(super) fn product_q8_bytes(k: usize, cols: usize) -> Result<usize, EngError> {
    let k = k
        .checked_next_multiple_of(256)
        .ok_or_else(|| EngError::BadRequest("routed q8_1 width overflows".to_owned()))?;
    gemm_q_grouped_act_bytes(k, cols)
}

/// The tensors of one routed block by their names in the weight map.
pub(crate) struct Names {
    pub(crate) router: String,
    pub(crate) rule: Router,
    /// The gate, up and down stacks of the experts.
    pub(crate) stacks: [String; 3],
    /// The gate, up and down matrices of the shared expert.
    pub(crate) shared: [String; 3],
}

/// How a sigmoid router rounds its scores and scales its kept weights.
#[derive(Clone, Copy)]
pub(crate) enum SigmoidRule {
    /// The kernel's own f32 sigmoid, ties by expert index; the weights are the kept scores
    /// over their sum. The profile Raon-1 serves with.
    Device,
    /// Scores rounded as the Rust host rounds them, ties like `total_cmp`; a weight is `scale`
    /// times its score over the greater of the kept sum and `floor`.
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "constructed only by MiniCPM5's recipe, which no served profile runs yet, and by its tests"
        )
    )]
    Host { floor: f32, scale: f32 },
}

/// How a router turns its logits into the kept experts and their weights.
pub(crate) enum Router {
    /// A sigmoid per expert; `bias` names what is added to every expert's probability before
    /// the choice. The shared expert's output enters whole.
    Sigmoid { bias: String, rule: SigmoidRule },
    /// A softmax over the experts, renormalized over the kept ones. The shared expert's output
    /// enters scaled by the sigmoid of the row's product with the vector `shared_gate`.
    Softmax { shared_gate: String },
    /// A softmax over the experts, renormalized over the kept ones, with no shared expert
    /// (e.g. Mellum 2.1).
    #[cfg_attr(
        not(all(feature = "native-metal", target_os = "macos")),
        allow(dead_code)
    )]
    SoftmaxOnly,
}

impl Router {
    fn gates_shared(&self) -> bool {
        matches!(self, Self::Softmax { .. })
    }

    pub(crate) fn has_shared(&self) -> bool {
        !matches!(self, Self::SoftmaxOnly)
    }

    /// The f32 tensor the rule reads beside the router matrix.
    pub(crate) fn side(&self) -> &str {
        match self {
            Self::Sigmoid { bias, .. } => bias,
            Self::Softmax { shared_gate } => shared_gate,
            Self::SoftmaxOnly => "",
        }
    }
}

/// The widths of a routed block.
#[derive(Clone, Copy)]
pub(crate) struct Dims {
    pub(crate) hidden: usize,
    /// The inner width of an expert.
    pub(crate) inner: usize,
    pub(crate) experts: usize,
    pub(crate) used: usize,
    /// Whether the router gates the shared expert ([`Router::Softmax`]).
    pub(crate) gated_shared: bool,
}

/// Backend-neutral router geometry passed through [`Device`].
#[derive(Clone, Copy)]
pub(crate) struct RouteShape {
    pub(crate) m: usize,
    pub(crate) hidden: usize,
    pub(crate) n_expert: usize,
    pub(crate) top_k: usize,
}

/// Backend-neutral per-token routed-expert projection geometry passed through [`Device`].
#[derive(Clone, Copy)]
pub(crate) struct ExpertStep {
    pub(crate) x_per_slot: bool,
    pub(crate) y_slot_stride: usize,
    pub(crate) rows: usize,
    pub(crate) k: usize,
    pub(crate) n_expert: usize,
    pub(crate) n_used: usize,
}

/// Backend-neutral weighted expert combine geometry passed through [`Device`].
#[derive(Clone, Copy)]
pub(crate) struct CombineDims {
    pub(crate) m: usize,
    pub(crate) n: usize,
    pub(crate) top_k: usize,
    pub(crate) ld_down: usize,
}

/// The rows a per-token expert product reads.
pub(crate) enum ExpertInput<'a, D: Device = DefaultDevice> {
    Q8(D::Range<'a>),
    F32(D::Range<'a>),
}

impl<D: Device> Clone for ExpertInput<'_, D> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<D: Device> Copy for ExpertInput<'_, D> {}

/// The rows of a routed block, for chunks of up to `rows` token rows.
pub(crate) struct Scratch<B = DefaultBuffer> {
    logits: B,
    pub(crate) status: B,
    /// The kept experts of every row, i32 `[rows][used]`, and their weights.
    pub(crate) ids: B,
    pub(crate) weights: B,
    /// The `[gate | up]` rows of every kept expert.
    pub(super) gate_up: B,
    pub(super) act: B,
    pub(super) act_q8: B,
    pub(super) down: B,
    /// The shared expert's output rows.
    pub(super) shared: B,
    /// The shared expert's gate of every row and the zero rows its sum starts from, for a
    /// router that gates it.
    pub(super) gated: Option<(B, B)>,
    #[cfg(feature = "native-cuda")]
    pub(super) routed_q8: B,
    #[cfg(feature = "native-cuda")]
    pub(super) act_product_q8: B,
    #[cfg(feature = "native-cuda")]
    pub(super) ids_g: B,
    #[cfg(any(
        feature = "native-cuda",
        all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
    ))]
    pub(super) ids_src1: B,
    #[cfg(any(
        feature = "native-cuda",
        all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
    ))]
    pub(super) ids_dst: B,
    #[cfg(any(
        feature = "native-cuda",
        all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
    ))]
    pub(super) expert_bounds: B,
    #[cfg(all(
        feature = "native-metal",
        feature = "native-ane",
        target_os = "macos",
        target_arch = "aarch64"
    ))]
    pub(crate) ane_shared: Option<super::metal_ane::MetalAneShared>,
}

impl<B> Scratch<B> {
    pub(crate) fn new<A: Alloc<Buf = B>>(a: &A, d: Dims, rows: usize) -> Result<Self, EngError> {
        let slots = rows * d.used;
        #[cfg(all(
            not(feature = "native-cuda"),
            feature = "native-metal",
            target_os = "macos",
            target_arch = "aarch64"
        ))]
        let (dst_ints, bounds_ints) = (
            slots,
            crate::kernels::metal::moe_bounds_u32_len(d.experts, slots)?,
        );
        #[cfg(feature = "native-cuda")]
        let (dst_ints, bounds_ints) = (Picks::dst_ints(d.used, rows)?, d.experts + 1);
        Ok(Self {
            logits: a.floats(rows * (d.experts + 1))?,
            gated: if d.gated_shared {
                Some((a.floats(rows)?, a.zeroed(rows * d.hidden * 4)?))
            } else {
                None
            },
            status: a.zeroed(4)?,
            ids: a.floats(slots)?,
            weights: a.floats(slots)?,
            gate_up: a.floats(slots * 2 * d.inner)?,
            act: a.floats(slots * d.inner)?,
            act_q8: a.q8(d.inner, slots)?,
            down: a.floats(slots * d.hidden)?,
            shared: a.zeroed(rows * d.hidden * 4)?,
            #[cfg(feature = "native-cuda")]
            routed_q8: a.bytes(product_q8_bytes(d.hidden, slots)?)?,
            #[cfg(feature = "native-cuda")]
            act_product_q8: a.bytes(product_q8_bytes(d.inner, slots)?)?,
            #[cfg(feature = "native-cuda")]
            ids_g: a.floats(slots)?,
            #[cfg(any(
                feature = "native-cuda",
                all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
            ))]
            ids_src1: a.floats(slots)?,
            #[cfg(any(
                feature = "native-cuda",
                all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
            ))]
            ids_dst: a.floats(dst_ints)?,
            #[cfg(any(
                feature = "native-cuda",
                all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
            ))]
            expert_bounds: a.floats(bounds_ints)?,
            #[cfg(all(
                feature = "native-metal",
                feature = "native-ane",
                target_os = "macos",
                target_arch = "aarch64"
            ))]
            ane_shared: None,
        })
    }
}

/// The router faults of the chunks run since the last read, mapped through the status masks.
/// Every read clears the word for the next chunk, so a fault is read once: a step that resumes
/// after one is not refused for it again. The read waits for the chunk's kernels.
#[cfg(feature = "native-cuda")]
impl Scratch {
    pub(crate) fn take_router_fault(&self, stream: &DeviceStream) -> Result<(), EngError> {
        let mut bytes = [0_u8; 4];
        self.status.read_at(stream, 0, &mut bytes)?;
        self.status.write_at_enqueue(stream, 0, &[0_u8; 4])?;
        scratch_word_error(StepStatus(i32::from_le_bytes(bytes)))
    }
}

/// The fault a routed block's own status word carries: a mapped one, or else a bit no mask
/// names, which is a fault too because the read of that word clears it: an unread bit would
/// read as clean on every later chunk.
#[cfg(feature = "native-cuda")]
pub(crate) fn scratch_word_error(status: StepStatus) -> Result<(), EngError> {
    if let Some(error) = status.error() {
        return Err(error);
    }
    let unmapped = status.unknown_bits();
    if unmapped == 0 {
        return Ok(());
    }
    Err(EngError::Backend {
        operation: "route_experts",
        message: format!("the routed block's status word holds an unmapped mask {unmapped:#x}"),
    })
}

/// The block over `n` normed rows `x` into `out`, rows back to back, on device `D`. `join` is the
/// activation of every expert, `shared` the scratch of the shared expert's feed-forward (omitted
/// for [`Router::SoftmaxOnly`]).
#[allow(clippy::too_many_arguments)]
pub(crate) fn forward_on<D: Device>(
    io: &StepIo<'_, D>,
    names: &Names,
    (d, join): (Dims, ffn::Join),
    sc: &Scratch<D::Buffer>,
    shared: Option<ffn::Scratch<'_, D>>,
    x: Rows<'_, D>,
    n: usize,
    out: &D::Buffer,
) -> Result<(), EngError> {
    let (hidden, inner, used) = (d.hidden, d.inner, d.used);
    let Some(x_f32) = x.f32 else {
        return Err(EngError::BadRequest(format!(
            "{}: the router needs f32 rows",
            io.family
        )));
    };
    let shape = RouteShape {
        m: n,
        hidden,
        n_expert: d.experts,
        top_k: used,
    };
    if names.rule.gates_shared() != d.gated_shared {
        return Err(EngError::BadRequest(format!(
            "{}: the routed block's widths and its router rule disagree on the shared expert's gate",
            io.family
        )));
    }
    // Opt-in concurrent ANE shared expert: launched before the router so ANE executes in parallel
    // with Metal's router and routed experts, then joined immediately before moe_combine.
    let ane_pending = if names.rule.has_shared() {
        D::ane_shared_begin(
            io,
            sc,
            &names.shared[0],
            D::buffer_range(x_f32, 0, n * hidden * 4)?,
            n,
        )?
    } else {
        None
    };
    let status = D::buffer_range(&sc.status, 0, D::buffer_bytes(&sc.status))?;
    let gated = match (&names.rule, &sc.gated) {
        (Router::Sigmoid { bias, rule }, _) => {
            D::router_sigmoid(
                io,
                shape,
                D::buffer_range(x_f32, 0, n * hidden * 4)?,
                io.raw(&names.router)?,
                io.raw(bias)?,
                *rule,
                D::buffer_range(&sc.logits, 0, n * d.experts * 4)?,
                D::buffer_range(&sc.ids, 0, n * used * 4)?,
                D::buffer_range(&sc.weights, 0, n * used * 4)?,
                status,
            )?;
            None
        }
        (Router::Softmax { shared_gate }, Some((gate, zero))) => {
            let gate = D::buffer_range(gate, 0, n * 4)?;
            D::router_softmax(
                io,
                shape,
                D::buffer_range(x_f32, 0, n * hidden * 4)?,
                io.raw(&names.router)?,
                Some(io.raw(shared_gate)?),
                D::buffer_range(&sc.logits, 0, n * (d.experts + 1) * 4)?,
                D::buffer_range(&sc.ids, 0, n * used * 4)?,
                D::buffer_range(&sc.weights, 0, n * used * 4)?,
                Some(gate),
                status,
            )?;
            Some((gate, D::buffer_range(zero, 0, n * hidden * 4)?))
        }
        (Router::Softmax { .. }, None) => {
            return Err(EngError::BadRequest(format!(
                "{}: the routed block has no rows for the shared expert's gate",
                io.family
            )));
        }
        (Router::SoftmaxOnly, _) => {
            D::router_softmax(
                io,
                shape,
                D::buffer_range(x_f32, 0, n * hidden * 4)?,
                io.raw(&names.router)?,
                None,
                D::buffer_range(&sc.logits, 0, n * (d.experts + 1) * 4)?,
                D::buffer_range(&sc.ids, 0, n * used * 4)?,
                D::buffer_range(&sc.weights, 0, n * used * 4)?,
                None,
                status,
            )?;
            None
        }
    };
    // The shared expert first when present (unless already executing concurrently on ANE): its
    // output is the base the kept experts are summed onto; under Router::SoftmaxOnly, sc.shared
    // remains all zeros.
    if names.rule.has_shared() && ane_pending.is_none() {
        let Some(shared) = shared else {
            return Err(EngError::BadRequest(format!(
                "{}: the routed block requires shared expert scratch",
                io.family
            )));
        };
        let [shared_gate, shared_up, shared_down] = &names.shared;
        ffn::gated(
            io,
            ffn::Weights::named(io, shared_gate, shared_up, shared_down)?,
            join,
            x,
            n,
            shared,
            &sc.shared,
        )?;
    }
    let [gate, up, down] = &names.stacks;
    let gu_row = used * 2 * inner * 4;
    let stride = 2 * inner;
    let grouped = |name: &str| !io.exact && n >= GROUPED_FROM && D::moe_grouped_serves(io, name);
    let gate_up = grouped(gate) && grouped(up);
    let down_grouped = grouped(down);
    let ids = if gate_up || down_grouped {
        Some(D::moe_grouped_picks(io, d, sc, n)?)
    } else {
        None
    };
    let expert_f32 = io.exact || D::EXPERT_READS_F32;
    let fused_swiglu = !gate_up
        && !io.exact
        && matches!(join, ffn::Join::Swiglu)
        && (expert_f32
            || (!down_grouped && n * used <= 64 && inner >= 32 && inner.is_multiple_of(32)))
        && D::moe_fused_swiglu_serves(io, gate, up);
    if fused_swiglu {
        let act_row = used * inner * 4;
        let x_stride = q8(hidden, 1);
        for t in 0..n {
            let slot_ids = D::buffer_range(&sc.ids, t * used * 4, used * 4)?;
            let x_row = if expert_f32 {
                D::buffer_range(x_f32, t * hidden * 4, hidden * 4)?
            } else {
                D::buffer_range(x.q8, t * x_stride, x_stride)?
            };
            let act_out = D::buffer_range(&sc.act, t * act_row, act_row)?;
            D::matvec_expert_swiglu(
                io,
                io.native(gate)?,
                io.native(up)?,
                x_row,
                slot_ids,
                act_out,
                ExpertStep {
                    x_per_slot: false,
                    y_slot_stride: inner,
                    rows: inner,
                    k: hidden,
                    n_expert: d.experts,
                    n_used: used,
                },
            )?;
        }
        if !expert_f32 && !down_grouped {
            D::quantize_rows(
                io,
                D::buffer_range(&sc.act, 0, n * act_row)?,
                D::buffer_range(&sc.act_q8, 0, q8(inner, n * used))?,
                inner,
                n * used,
            )?;
        }
    } else {
        if let Some(ids) = ids.as_ref().filter(|_| gate_up) {
            D::moe_grouped_gate_up(
                io,
                [gate.as_str(), up.as_str()],
                d,
                ids,
                D::buffer_range(x_f32, 0, n * hidden * 4)?,
                sc,
                n,
            )?;
        } else {
            let gu_span = ((used - 1) * stride + inner) * 4;
            let x_stride = q8(hidden, 1);
            for t in 0..n {
                let slot_ids = D::buffer_range(&sc.ids, t * used * 4, used * 4)?;
                let row = if expert_f32 {
                    ExpertInput::F32(D::buffer_range(x_f32, t * hidden * 4, hidden * 4)?)
                } else {
                    ExpertInput::Q8(D::buffer_range(x.q8, t * x_stride, x_stride)?)
                };
                for (name, offset) in [(gate, 0), (up, inner * 4)] {
                    let y = D::buffer_range(&sc.gate_up, t * gu_row + offset, gu_span)?;
                    D::matvec_expert(
                        io,
                        io.native(name)?,
                        row,
                        slot_ids,
                        y,
                        ExpertStep {
                            x_per_slot: false,
                            y_slot_stride: stride,
                            rows: inner,
                            k: hidden,
                            n_expert: d.experts,
                            n_used: used,
                        },
                    )?;
                }
            }
        }
        let gu = D::buffer_range(&sc.gate_up, 0, n * gu_row)?;
        let scratch = ffn::Scratch {
            gate: Out {
                dst: gu,
                ld: stride,
                col_off: 0,
            },
            up: Out {
                dst: gu,
                ld: stride,
                col_off: inner,
            },
            // A swiglu writes its f32 rows first; the grouped down product, the exact route and
            // f32-input backends read them too.
            act: if down_grouped || expert_f32 || matches!(join, ffn::Join::Swiglu) {
                Rows::both(&sc.act_q8, &sc.act)
            } else {
                Rows::q8(&sc.act_q8)
            },
        };
        // Only the per-token q8_1 route needs quantized expert activations.
        ffn::joined(
            io,
            join,
            (n * used, inner),
            scratch,
            !down_grouped && !expert_f32,
        )?;
    }
    let e_stride = q8(inner, 1);
    if let Some(ids) = ids.as_ref().filter(|_| down_grouped) {
        D::moe_grouped_down(io, down, d, ids, sc, n)?;
    } else {
        for t in 0..n {
            let input = if expert_f32 {
                ExpertInput::F32(D::buffer_range(
                    &sc.act,
                    t * used * inner * 4,
                    used * inner * 4,
                )?)
            } else {
                ExpertInput::Q8(D::buffer_range(
                    &sc.act_q8,
                    t * used * e_stride,
                    used * e_stride,
                )?)
            };
            D::matvec_expert(
                io,
                io.native(down)?,
                input,
                D::buffer_range(&sc.ids, t * used * 4, used * 4)?,
                D::buffer_range(&sc.down, t * used * hidden * 4, used * hidden * 4)?,
                ExpertStep {
                    x_per_slot: true,
                    y_slot_stride: hidden,
                    rows: hidden,
                    k: inner,
                    n_expert: d.experts,
                    n_used: used,
                },
            )?;
        }
    }
    let shared_rows = D::buffer_range(&sc.shared, 0, n * hidden * 4)?;
    if let Some(pending) = ane_pending {
        D::ane_shared_finish(io, sc, pending, shared_rows)?;
    }
    D::moe_combine(
        io,
        CombineDims {
            m: n,
            n: hidden,
            top_k: used,
            ld_down: hidden,
        },
        // A gated shared expert is a term of the sum; an ungated one is what the sum starts from.
        match gated {
            Some((_, zero)) => zero,
            None => shared_rows,
        },
        D::buffer_range(&sc.down, 0, n * used * hidden * 4)?,
        D::buffer_range(&sc.weights, 0, n * used * 4)?,
        gated.map(|(gate, _)| (gate, shared_rows)),
        D::buffer_range(out, 0, n * hidden * 4)?,
    )
}

/// Runs only the CUDA router stage of a routed block into `sc.ids` and `sc.weights`, returning
/// `(shared_gate, zero_base)` for [`Router::Softmax`] or `None` otherwise.
#[cfg(feature = "native-cuda")]
pub(super) fn run_router_cuda<'a>(
    io: &StepIo<'a>,
    names: &Names,
    d: Dims,
    sc: &'a Scratch,
    x_f32: &crate::kernels::cuda::DeviceBuffer,
    n: usize,
) -> Result<Option<(DeviceRange<'a>, DeviceRange<'a>)>, EngError> {
    use super::rows::Cuda as CudaDev;
    let shape = RouteShape {
        m: n,
        hidden: d.hidden,
        n_expert: d.experts,
        top_k: d.used,
    };
    if names.rule.gates_shared() != d.gated_shared {
        return Err(EngError::BadRequest(format!(
            "{}: the routed block's widths and its router rule disagree on the shared expert's gate",
            io.family
        )));
    }
    let status = sc.status.range(0, sc.status.bytes())?;
    let x_range = x_f32.range(0, n * d.hidden * 4)?;
    let ids_range = sc.ids.range(0, n * d.used * 4)?;
    let weights_range = sc.weights.range(0, n * d.used * 4)?;
    match (&names.rule, &sc.gated) {
        (Router::Sigmoid { bias, rule }, _) => {
            CudaDev::router_sigmoid(
                io,
                shape,
                x_range,
                io.raw(&names.router)?,
                io.raw(bias)?,
                *rule,
                sc.logits.range(0, n * d.experts * 4)?,
                ids_range,
                weights_range,
                status,
            )?;
            Ok(None)
        }
        (Router::Softmax { shared_gate }, Some((gate, zero))) => {
            let gate = gate.range(0, n * 4)?;
            CudaDev::router_softmax(
                io,
                shape,
                x_range,
                io.raw(&names.router)?,
                Some(io.raw(shared_gate)?),
                sc.logits.range(0, n * (d.experts + 1) * 4)?,
                ids_range,
                weights_range,
                Some(gate),
                status,
            )?;
            Ok(Some((gate, zero.range(0, n * d.hidden * 4)?)))
        }
        (Router::Softmax { .. }, None) => Err(EngError::BadRequest(format!(
            "{}: the routed block has no rows for the shared expert's gate",
            io.family
        ))),
        (Router::SoftmaxOnly, _) => {
            CudaDev::router_softmax(
                io,
                shape,
                x_range,
                io.raw(&names.router)?,
                None,
                sc.logits.range(0, n * (d.experts + 1) * 4)?,
                ids_range,
                weights_range,
                None,
                status,
            )?;
            Ok(None)
        }
    }
}

/// Runs only the shared expert stage of a routed block into `&sc.shared`.
#[cfg(feature = "native-cuda")]
pub(super) fn run_shared_cuda(
    io: &StepIo<'_>,
    names: &Names,
    join: ffn::Join,
    sc: &Scratch,
    shared: Option<ffn::Scratch<'_>>,
    x: Rows<'_>,
    n: usize,
) -> Result<(), EngError> {
    if !names.rule.has_shared() {
        return Ok(());
    }
    let Some(shared) = shared else {
        return Err(EngError::BadRequest(format!(
            "{}: the routed block requires shared expert scratch",
            io.family
        )));
    };
    let [shared_gate, shared_up, shared_down] = &names.shared;
    ffn::gated(
        io,
        ffn::Weights::named(io, shared_gate, shared_up, shared_down)?,
        join,
        x,
        n,
        shared,
        &sc.shared,
    )
}

/// Whether `gate` and `up` native stacks support the fused in-house SwiGLU expert matvec.
#[cfg(feature = "native-cuda")]
pub(super) fn fused_moe_swiglu_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| crate::env_switch::rollback_default_on("FIFI_CUDA_FUSED_MOE_SWIGLU"))
}

#[cfg(feature = "native-cuda")]
pub(super) fn fused_swiglu_serves_weights(
    gate: &crate::kernels::cuda::NativeWeight,
    up: &crate::kernels::cuda::NativeWeight,
) -> bool {
    fused_moe_swiglu_enabled()
        && gate.quant() == up.quant()
        && gate.k() == up.k()
        && gate.n_rows() == up.n_rows()
        && gate.buffer().bytes() == up.buffer().bytes()
        && crate::kernels::cuda::resident::matvec_expert::ExpertKernel::of(up.quant())
            == crate::kernels::cuda::resident::matvec_expert::ExpertKernel::InHouse
}

/// Runs the routed gate/up/activation/down expert projections into `sc.down` without calling
/// `moe_combine`. Shared by [`run_stacks_cuda`] (full-resident) and
/// [`super::expert_store::CompactedExpertStore`] (so small-`n` cold-staged passes can overwrite
/// missed slots in `sc.down` and run `moe_combine` once in exact original pick order).
#[cfg(feature = "native-cuda")]
#[allow(clippy::too_many_arguments)]
pub(super) fn run_stacks_down_cuda(
    io: &StepIo<'_>,
    stacks: [&crate::kernels::cuda::NativeWeight; 3],
    n_expert: usize,
    (d, join): (Dims, ffn::Join),
    sc: &Scratch,
    ids_buf: &crate::kernels::cuda::DeviceBuffer,
    x: Rows<'_>,
    n: usize,
) -> Result<(), EngError> {
    use super::experts::{self, Picks};
    use super::rows::Cuda as CudaDev;
    use crate::kernels::cuda::prefill::grouped::{routed_gemm, routed_serves};

    let (hidden, inner, used) = (d.hidden, d.inner, d.used);
    let Some(x_f32) = x.f32 else {
        return Err(EngError::BadRequest(format!(
            "{}: the router needs f32 rows",
            io.family
        )));
    };
    let [gate, up, down] = stacks;
    let gu_row = used * 2 * inner * 4;
    let stride = 2 * inner;
    let grouped =
        |w: &crate::kernels::cuda::NativeWeight| !io.exact && n >= GROUPED_FROM && routed_serves(w);
    let gate_up = grouped(gate) && grouped(up);
    let down_grouped = grouped(down);
    let ids = if gate_up || down_grouped {
        Some(
            Picks {
                experts: n_expert,
                used,
                ids: ids_buf,
                ids_g: &sc.ids_g,
                ids_src1: &sc.ids_src1,
                ids_dst: &sc.ids_dst,
                expert_bounds: &sc.expert_bounds,
            }
            .ids(io, n)?,
        )
    } else {
        None
    };
    let expert_f32 = io.exact;
    let fused_swiglu = !gate_up
        && !io.exact
        && matches!(join, ffn::Join::Swiglu)
        && !down_grouped
        && n * used <= 64
        && inner >= 32
        && inner.is_multiple_of(32)
        && fused_swiglu_serves_weights(gate, up);
    if fused_swiglu {
        let act_row = used * inner * 4;
        let x_stride = q8(hidden, 1);
        for t in 0..n {
            let slot_ids = ids_buf.range(t * used * 4, used * 4)?;
            let x_row = x.q8.range(t * x_stride, x_stride)?;
            let act_out = sc.act.range(t * act_row, act_row)?;
            CudaDev::matvec_expert_swiglu(
                io,
                gate,
                up,
                x_row,
                slot_ids,
                act_out,
                ExpertStep {
                    x_per_slot: false,
                    y_slot_stride: inner,
                    rows: inner,
                    k: hidden,
                    n_expert,
                    n_used: used,
                },
            )?;
        }
        CudaDev::quantize_rows(
            io,
            sc.act.range(0, n * act_row)?,
            sc.act_q8.range(0, q8(inner, n * used))?,
            inner,
            n * used,
        )?;
    } else {
        if let Some(ids) = ids.as_ref().filter(|_| gate_up) {
            let slots = n * used;
            let q8_bytes = product_q8_bytes(hidden, slots)?;
            let x_routed = experts::token_rows(
                ids,
                x_f32.range(0, n * hidden * 4)?,
                hidden,
                sc.routed_q8.range(0, q8_bytes)?,
            );
            let gu_bytes = n * gu_row;
            routed_gemm(
                io.ctx,
                io.stream,
                gate,
                ids,
                &x_routed,
                stride,
                sc.gate_up.range(0, gu_bytes)?,
            )?;
            routed_gemm(
                io.ctx,
                io.stream,
                up,
                ids,
                &x_routed,
                stride,
                sc.gate_up.range(inner * 4, gu_bytes - inner * 4)?,
            )?;
        } else {
            let gu_span = ((used - 1) * stride + inner) * 4;
            let x_stride = q8(hidden, 1);
            for t in 0..n {
                let slot_ids = ids_buf.range(t * used * 4, used * 4)?;
                let row = if expert_f32 {
                    ExpertInput::F32(x_f32.range(t * hidden * 4, hidden * 4)?)
                } else {
                    ExpertInput::Q8(x.q8.range(t * x_stride, x_stride)?)
                };
                for (w, offset) in [(gate, 0), (up, inner * 4)] {
                    let y = sc.gate_up.range(t * gu_row + offset, gu_span)?;
                    CudaDev::matvec_expert(
                        io,
                        w,
                        row,
                        slot_ids,
                        y,
                        ExpertStep {
                            x_per_slot: false,
                            y_slot_stride: stride,
                            rows: inner,
                            k: hidden,
                            n_expert,
                            n_used: used,
                        },
                    )?;
                }
            }
        }
        let gu = sc.gate_up.range(0, n * gu_row)?;
        let scratch = ffn::Scratch {
            gate: Out {
                dst: gu,
                ld: stride,
                col_off: 0,
            },
            up: Out {
                dst: gu,
                ld: stride,
                col_off: inner,
            },
            act: if down_grouped || expert_f32 || matches!(join, ffn::Join::Swiglu) {
                Rows::both(&sc.act_q8, &sc.act)
            } else {
                Rows::q8(&sc.act_q8)
            },
        };
        ffn::joined(
            io,
            join,
            (n * used, inner),
            scratch,
            !down_grouped && !expert_f32,
        )?;
    }
    let e_stride = q8(inner, 1);
    if let Some(ids) = ids.as_ref().filter(|_| down_grouped) {
        let slots = n * used;
        let q8_bytes = product_q8_bytes(inner, slots)?;
        let x_routed = experts::slot_rows(
            ids,
            sc.act.range(0, slots * inner * 4)?,
            inner,
            sc.act_product_q8.range(0, q8_bytes)?,
        );
        routed_gemm(
            io.ctx,
            io.stream,
            down,
            ids,
            &x_routed,
            hidden,
            sc.down.range(0, slots * hidden * 4)?,
        )?;
    } else {
        for t in 0..n {
            let input = if expert_f32 {
                ExpertInput::F32(sc.act.range(t * used * inner * 4, used * inner * 4)?)
            } else {
                ExpertInput::Q8(sc.act_q8.range(t * used * e_stride, used * e_stride)?)
            };
            CudaDev::matvec_expert(
                io,
                down,
                input,
                ids_buf.range(t * used * 4, used * 4)?,
                sc.down.range(t * used * hidden * 4, used * hidden * 4)?,
                ExpertStep {
                    x_per_slot: true,
                    y_slot_stride: hidden,
                    rows: hidden,
                    k: inner,
                    n_expert,
                    n_used: used,
                },
            )?;
        }
    }
    Ok(())
}

#[cfg(feature = "native-cuda")]
#[allow(clippy::too_many_arguments)]
pub(super) fn run_stacks_cuda(
    io: &StepIo<'_>,
    stacks: [&crate::kernels::cuda::NativeWeight; 3],
    n_expert: usize,
    (d, join): (Dims, ffn::Join),
    sc: &Scratch,
    ids_buf: &crate::kernels::cuda::DeviceBuffer,
    weights_buf: &crate::kernels::cuda::DeviceBuffer,
    gated: Option<(DeviceRange<'_>, DeviceRange<'_>)>,
    x: Rows<'_>,
    n: usize,
    out: &crate::kernels::cuda::DeviceBuffer,
) -> Result<(), EngError> {
    use super::rows::Cuda as CudaDev;

    run_stacks_down_cuda(io, stacks, n_expert, (d, join), sc, ids_buf, x, n)?;
    let (hidden, used) = (d.hidden, d.used);
    let shared_rows = sc.shared.range(0, n * hidden * 4)?;
    CudaDev::moe_combine(
        io,
        CombineDims {
            m: n,
            n: hidden,
            top_k: used,
            ld_down: hidden,
        },
        match gated {
            Some((_, zero)) => zero,
            None => shared_rows,
        },
        sc.down.range(0, n * used * hidden * 4)?,
        weights_buf.range(0, n * used * 4)?,
        gated.map(|(gate, _)| (gate, shared_rows)),
        out.range(0, n * hidden * 4)?,
    )
}

/// One sigmoid router launch with a host-rounded per-expert bias, writing logits, top-k ids and
/// weights.
#[cfg(feature = "native-cuda")]
#[derive(Clone, Copy)]
pub(crate) struct HostRoundedRoute<'a> {
    pub(crate) shape: RouterShape,
    pub(crate) x: DeviceRange<'a>,
    pub(crate) w: DeviceRange<'a>,
    pub(crate) bias: DeviceRange<'a>,
    pub(crate) floor: f32,
    pub(crate) scale: f32,
    pub(crate) logits: DeviceRange<'a>,
    pub(crate) ids: DeviceRange<'a>,
    pub(crate) weights: DeviceRange<'a>,
    pub(crate) status: DeviceRange<'a>,
}

/// Scores experts and picks top-k ids and weights with a host-rounded sigmoid bias.
#[cfg(feature = "native-cuda")]
pub(crate) fn route_host_rounded(
    ctx: &CudaContext,
    stream: &DeviceStream,
    route: HostRoundedRoute<'_>,
) -> Result<(), EngError> {
    ctx.router_logits_rows(
        stream,
        RouterLogitsCall {
            shape: route.shape,
            x: route.x,
            w: route.w,
            logits: route.logits,
        },
    )?;
    ctx.router_sigmoid_select_rows(
        stream,
        RouterSigmoidCall {
            shape: route.shape,
            bias: Some(RouterSigmoidBias::HostRounded {
                values: route.bias,
                floor: route.floor,
                scale: route.scale,
            }),
            logits: route.logits,
            ids: route.ids,
            weights: route.weights,
            status: route.status,
        },
    )
}

/// One routed feed-forward row over fused gate-up and down GGUF stacks with per-expert scales and
/// a host-rounded sigmoid router bias.
#[cfg(feature = "native-cuda")]
pub(crate) struct StackedRow<'a> {
    pub(crate) route: HostRoundedRoute<'a>,
    pub(crate) moe: GgufMoeShape,
    pub(crate) dtypes: [DenseDtype; 2],
    pub(crate) caps: [f32; 2],
    pub(crate) stacks: [DeviceRange<'a>; 2],
    pub(crate) scales: [DeviceRange<'a>; 2],
    pub(crate) scratch: DeviceRange<'a>,
    pub(crate) out: DeviceRange<'a>,
    pub(crate) schedule: GgufMoeSchedule,
}

/// Routes one row with a host-rounded sigmoid bias and runs its kept experts through fused
/// gate-up and down GGUF stacks with per-expert scales.
#[cfg(feature = "native-cuda")]
pub(crate) fn stacked_row(
    ctx: &CudaContext,
    stream: &DeviceStream,
    row: StackedRow<'_>,
) -> Result<GgufMoeSchedule, EngError> {
    route_host_rounded(ctx, stream, row.route)?;
    ctx.gguf_moe_scheduled(
        stream,
        GgufMoeCall {
            shape: row.moe,
            dtypes: row.dtypes,
            caps: row.caps,
            picks: GgufMoePicks::Device {
                count: row.route.shape.top_k,
                ids: row.route.ids,
                weights: row.route.weights,
                scales: row.scales,
            },
            weights: GgufMoeWeights::Stacks(row.stacks),
            x: row.route.x,
            scratch: row.scratch,
            y: row.out,
        },
        row.schedule,
    )
}
