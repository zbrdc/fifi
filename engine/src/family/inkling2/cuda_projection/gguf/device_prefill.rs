//! Keep resident GGUF expert intermediates on the device during grouped prefill.
use crate::family::inkling2::switches::Switch;
use std::{
    collections::{BTreeMap, BTreeSet},
    ops::Range,
};

use super::{
    DEVICE_HEADROOM, GgufCuda, bad,
    streaming::{Matrix, PrefillRoute, group_route_ids},
};
use crate::{
    EngError,
    expert_tier::{ExpertId, ExpertPayloadSource},
    family::{inkling2::cpu_forward::ROUTE_NORMALIZATION_FLOOR, step::moe_heat_gpu::StepMoeHeat},
    kernels::cuda::{
        CudaContext, DeviceBuffer, DeviceRange, DeviceStream, PinnedBuf,
        prefill::{
            gemm_q::{
                GemmQBuildIdsCall, GemmQIds, GemmQIdsOut, GemmQIdsShape, GemmQMmidCall,
                GemmQQuantizeGatherCall, GemmQType, HostIds, K_ACT_GRID, K_MAX,
                gemm_q_grouped_act_bytes, ids_dst_ints,
            },
            grouped::{DqMmidCall, GroupedDqRows, GroupedWeight, SparseDqCall, grouped_dq_serves},
            row_ops::{ClippedExpertCall, IndexedRankSumCall, RowGatherCall, RowShape},
        },
        resident::{
            dense_gemv::{
                DenseDtype, DenseGemvCall, DenseGemvGroupCounts, DenseGemvShape, dense_gemv_bytes,
            },
            matvec_q::QuantType,
            router::{
                MAX_ROWS as ROUTER_MAX_ROWS, RouterLogitsCall, RouterShape, RouterSigmoidBias,
                RouterSigmoidCall, router_packed_logits_bytes,
            },
        },
    },
};

// The direct packed projection measurements favor GEMV for narrow expert groups.
const WMMA_MIN_ROWS: [usize; 2] = [16, 32];

#[derive(Clone, Copy, PartialEq, Eq)]
struct Geometry {
    hidden: usize,
    middle: usize,
    rank: usize,
    grouped_experts: usize,
    /// The router's experts when the rows route on the device, else 0.
    routed_experts: usize,
    /// The stack's experts when a stage runs on grouped `gemm_q_mmid`, else 0.
    tc_experts: usize,
}

impl Geometry {
    // Each window recomputes its layout. For the same tensor shape, bounding the
    // grouped metadata also bounds the padded prefix of the device and host arenas.
    fn can_serve(self, shape: Self) -> bool {
        self.hidden == shape.hidden
            && self.middle == shape.middle
            && self.rank == shape.rank
            && self.grouped_experts >= shape.grouped_experts
            && self.routed_experts >= shape.routed_experts
            && self.tc_experts >= shape.tc_experts
    }

    /// The smallest geometry that serves both, for one tensor shape.
    fn union(self, shape: Self) -> Self {
        if (self.hidden, self.middle, self.rank) != (shape.hidden, shape.middle, shape.rank) {
            return shape;
        }
        Self {
            grouped_experts: self.grouped_experts.max(shape.grouped_experts),
            routed_experts: self.routed_experts.max(shape.routed_experts),
            tc_experts: self.tc_experts.max(shape.tc_experts),
            ..shape
        }
    }
}

/// The host plan fills everything before `flag` and zeroes `flag`; on the host route it also
/// writes the inverse ids and weights, which a device route writes itself.
struct Layout {
    input: Range<usize>,
    row_ids: Range<usize>,
    gate_scales: Range<usize>,
    down_scales: Range<usize>,
    grouped: [Range<usize>; 2],
    flag: Range<usize>,
    inverse_ids: Range<usize>,
    weights: Range<usize>,
    route: Option<RouteSpans>,
    grouped_ids: Option<GroupedSpans>,
    output: Range<usize>,
    gathered: Range<usize>,
    gate: Range<usize>,
    middle: Range<usize>,
    down: Range<usize>,
}

/// The ids of a grouped tensor-core stage, which reads and writes the slots in their compact
/// order: the identity maps (`ids_dst`, `ids_src1`) and the expert bounds.
struct GroupedSpans {
    ids_dst: Range<usize>,
    ids_src1: Range<usize>,
    bounds: Range<usize>,
}

/// Device routing scratch: the bias, per-expert gate/down scales, and status word upload
/// together; on the host-planned path, the status, expert bounds and compact slot map read back.
struct RouteSpans {
    bias: Range<usize>,
    gate_scales: Range<usize>,
    down_scales: Range<usize>,
    status: Range<usize>,
    bounds: Range<usize>,
    ids_dst: Range<usize>,
    picks: Range<usize>,
    guarded: Range<usize>,
    logits: Range<usize>,
}

impl Layout {
    fn new(rows: usize, shape: Geometry) -> Option<Self> {
        Self::for_input(rows, shape, false)
    }

    fn for_input(rows: usize, shape: Geometry, retained: bool) -> Option<Self> {
        let slots = rows.checked_mul(shape.rank)?;
        let mut offset = 0usize;
        let mut span = |width: usize, height: usize| {
            let start = offset;
            offset = start.checked_add(width.checked_mul(height)?.checked_mul(4)?)?;
            Some(start..offset)
        };
        let input = span(if retained { 0 } else { rows }, shape.hidden)?;
        let row_ids = span(slots, 1)?;
        let gate_scales = span(slots, 1)?;
        let down_scales = span(slots, 1)?;
        let grouped = if shape.grouped_experts > 0 {
            let words = slots.checked_add(shape.grouped_experts)?.checked_add(1)?;
            [span(words, 1)?, span(words, 1)?]
        } else {
            [0..0, 0..0]
        };
        let grouped_ids = if shape.tc_experts > 0 {
            Some(GroupedSpans {
                ids_dst: span(ids_dst_ints(slots), 1)?,
                ids_src1: span(slots, 1)?,
                bounds: span(shape.tc_experts.checked_add(1)?, 1)?,
            })
        } else {
            None
        };
        let flag = span(1, 1)?;
        let inverse_ids = span(slots, 1)?;
        let weights = span(slots, 1)?;
        let experts = shape.routed_experts;
        let route = if experts > 0 {
            Some(RouteSpans {
                bias: span(experts, 1)?,
                gate_scales: span(experts, 1)?,
                down_scales: span(experts, 1)?,
                status: span(1, 1)?,
                bounds: span(experts.checked_add(1)?, 1)?,
                ids_dst: span(ids_dst_ints(slots), 1)?,
                picks: span(slots, 1)?,
                guarded: span(slots, 1)?,
                logits: span(rows, experts)?,
            })
        } else {
            None
        };
        if shape.grouped_experts > 0 || shape.tc_experts > 0 {
            // F32 vector loads in GEMM and the q8_1 gather of a tensor-core stage require packed
            // operands at 16-byte alignment.
            let end = route.as_ref().map_or(weights.end, |spans| spans.logits.end);
            span((4 - end / 4 % 4) % 4, 1)?;
        }
        Some(Self {
            input,
            row_ids,
            gate_scales,
            down_scales,
            grouped,
            flag,
            inverse_ids,
            weights,
            route,
            grouped_ids,
            output: span(rows, shape.hidden)?,
            gathered: span(slots, shape.hidden)?,
            gate: span(slots, shape.middle.checked_mul(2)?)?,
            middle: span(slots, shape.middle)?,
            down: span(slots, shape.hidden)?,
        })
    }

    fn fit(requested: usize, shape: Geometry, capacity: usize) -> Option<usize> {
        let mut hi = requested.min(DenseGemvShape::MAX_ACTIVATION_ROWS.checked_div(shape.rank)?);
        let mut lo = 0;
        while lo < hi {
            let mid = lo + (hi - lo).div_ceil(2);
            if Self::device_bytes(mid, shape).is_some_and(|bytes| bytes <= capacity) {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        (lo >= 2).then_some(lo)
    }

    fn device_bytes(rows: usize, shape: Geometry) -> Option<usize> {
        let base = Self::new(rows, shape)?.down.end;
        let gemm_q = match gemm_q_k(shape) {
            Some(k) => gemm_q_grouped_act_bytes(k, rows.checked_mul(shape.rank)?).ok()?,
            None => 0,
        };
        base.checked_add(gemm_q)
    }
}

fn gemm_q_k(shape: Geometry) -> Option<usize> {
    (shape.tc_experts > 0).then_some(())?;
    [shape.hidden, shape.middle]
        .into_iter()
        .filter(|&k| (K_ACT_GRID..=K_MAX).contains(&k) && k.is_multiple_of(K_ACT_GRID))
        .max()
}

fn spec_geometry(spec: &super::super::TextSpec, full: bool, tc: bool) -> Option<Geometry> {
    let experts = usize::try_from(spec.n_routed_experts).ok()?;
    Some(Geometry {
        hidden: usize::try_from(spec.hidden_size).ok()?,
        middle: usize::try_from(spec.intermediate_size).ok()?,
        rank: usize::try_from(spec.num_experts_per_tok).ok()?,
        grouped_experts: if full { experts } else { 0 },
        routed_experts: experts,
        tc_experts: if tc { experts } else { 0 },
    })
}

/// Maximum device arena useful at this model's context, before driver rounding.
pub(super) fn device_workspace_bytes(spec: &super::super::TextSpec, context: usize) -> Option<u64> {
    let shape = spec_geometry(spec, false, Switch::PrefillTensorCoreExperts.on())?;
    use crate::family::inkling2::{TextBackend, serve};
    let rows = context
        .min(serve::prefill_rows(TextBackend::Cuda).unwrap_or(serve::CUDA_PREFILL_ROWS))
        .min(DenseGemvShape::MAX_ACTIVATION_ROWS.checked_div(shape.rank)?);
    u64::try_from(Layout::new(rows, shape)?.down.end).ok()
}

#[derive(Default)]
pub(super) struct Workspace {
    scratch: Option<Scratch>,
    /// The rows of the server's prompt chunk ([`GgufCuda::plan_prompt_chunk`]).
    chunk_rows: usize,
}

struct Scratch {
    buffer: DeviceBuffer,
    /// The universal packed Q8_1 columns of a grouped `gemm_q_mmid` stage, when the geometry has one.
    gemm_q: Option<GemmQScratch>,
    stream: DeviceStream,
    host: PinnedBuf,
    rows: usize,
    geometry: Geometry,
}

struct GemmQScratch {
    buffer: DeviceBuffer,
}

impl GemmQScratch {
    /// The Q8_1 columns of `slots` slots of the widest `gemm_q`-eligible stage input.
    fn allocate(cuda: &CudaContext, slots: usize, k: usize) -> Result<Self, EngError> {
        let bytes = gemm_q_grouped_act_bytes(k, slots)?;
        Ok(Self {
            buffer: cuda.allocate(bytes)?,
        })
    }
}

impl Workspace {
    /// Releases any retained device and pinned prefill scratch immediately, returning reclaimed
    /// device VRAM bytes so phase residency transitions and progressive KV growth recover the full
    /// expert budget.
    pub(super) fn release(&mut self) -> u64 {
        let Some(scratch) = self.scratch.take() else {
            return 0;
        };
        let gemm_q_bytes = scratch
            .gemm_q
            .as_ref()
            .map_or(0, |q| q.buffer.bytes() as u64);
        (scratch.buffer.bytes() as u64).saturating_add(gemm_q_bytes)
    }

    fn cached(&mut self, shape: Geometry) -> Option<&mut Scratch> {
        self.scratch
            .as_mut()
            .filter(|buffer| buffer.geometry.can_serve(shape))
    }

    fn reserve(
        &mut self,
        cuda: &CudaContext,
        [requested, rows]: [usize; 2],
        shape: Geometry,
        min_free_after: u64,
    ) -> Result<bool, EngError> {
        let Some(layout) = Layout::new(rows, shape) else {
            return Ok(false);
        };
        let Some(scratch) = Scratch::allocate(cuda, rows, shape, &layout, min_free_after)? else {
            return Ok(false);
        };
        eprintln!(
            "Inkling CUDA device expert workspace {}",
            serde_json::json!({"requested_rows": requested, "admitted_rows": rows,
                "device_bytes": layout.down.end, "pinned_bytes": layout.output.end})
        );
        self.scratch = Some(scratch);
        Ok(true)
    }

    fn fit(
        &mut self,
        cuda: &CudaContext,
        requested: usize,
        shape: Geometry,
    ) -> Result<Option<&mut Scratch>, EngError> {
        if self
            .cached(shape)
            .is_some_and(|buffer| buffer.rows >= requested)
        {
            return Ok(self.cached(shape));
        }
        let free = cuda
            .memory_info()?
            .free
            .saturating_sub(DEVICE_HEADROOM as usize);
        let grown = self
            .scratch
            .as_ref()
            .map_or(shape, |buffer| buffer.geometry.union(shape));
        let Some(rows) = Layout::fit(requested.max(self.chunk_rows), grown, free) else {
            return Ok(self.cached(shape));
        };
        if self.cached(shape).is_some_and(|buffer| buffer.rows >= rows) {
            return Ok(self.cached(shape));
        }
        if !self.reserve(cuda, [requested, rows], grown, DEVICE_HEADROOM)? {
            return Ok(self.cached(shape));
        }
        Ok(self.scratch.as_mut())
    }
}

struct Projections<'a> {
    geometry: Geometry,
    caps: [f32; 2],
    dtypes: [DenseDtype; 2],
    min_wmma_rows: [Option<usize>; 2],
    exact_tile: bool,
    grouped_weights: [Option<GroupedWeight<'a, QuantType>>; 2],
    /// The stacks of the stages that run on grouped `gemm_q_mmid`, over every slot.
    tc_weights: [Option<GroupedWeight<'a>>; 2],
    matrices: BTreeMap<ExpertId, [Matrix<'a>; 2]>,
}

#[derive(Clone, Copy)]
pub(in crate::family::inkling2) enum ExpertPrefillRows<'a> {
    Host(&'a [PrefillRoute<'a>]),
    Resident {
        ids: &'a [&'a [usize]],
        hidden: usize,
        activations: DeviceRange<'a>,
    },
}

/// Single-stream deferred-status parameters for device-only expert routing:
/// `bias_scales` holds `[bias (E), gate_scales (E), down_scales (E)]` (`3 * E * 4` bytes)
/// already resident on the device, `status` is a 4-byte zeroed device word written by the
/// router and expert kernels and checked by the caller at chunk end, and `stream` is the
/// unified prefill stream.
#[derive(Clone, Copy)]
pub(in crate::family::inkling2) struct DeferredRoute<'a> {
    pub(in crate::family::inkling2) stream: &'a DeviceStream,
    pub(in crate::family::inkling2) bias_scales: DeviceRange<'a>,
    pub(in crate::family::inkling2) status: DeviceRange<'a>,
}

/// Prompt rows that route on the device: `activations` holds the normalized rows, `router`
/// names the layer's F32 router, and `bias` and `scale` are its expert bias and route scale.
/// When `deferred` is set and the device-only path applies with a device destination, routing
/// and experts execute directly on `deferred.stream` with zero host upload or sync.
pub(in crate::family::inkling2) struct DeviceRoute<'a> {
    pub(in crate::family::inkling2) router: &'a str,
    pub(in crate::family::inkling2) bias: &'a [f32],
    pub(in crate::family::inkling2) scale: f32,
    pub(in crate::family::inkling2) rank: usize,
    pub(in crate::family::inkling2) hidden: usize,
    pub(in crate::family::inkling2) activations: DeviceRange<'a>,
    pub(in crate::family::inkling2) deferred: Option<DeferredRoute<'a>>,
    pub(in crate::family::inkling2) record_routes: bool,
}

struct Router<'a> {
    w: DeviceRange<'a>,
    bias: &'a [f32],
    scale: f32,
}

/// The routed experts of a device route: the outputs, unless they went to a destination, and
/// each row's experts in rank order, `rank` per row.
pub(in crate::family::inkling2) struct DeviceRouted {
    pub(in crate::family::inkling2) outputs: Vec<Vec<f32>>,
    pub(in crate::family::inkling2) picks: Vec<usize>,
}

#[derive(Clone, Copy)]
enum RowRoutes<'a> {
    Host(&'a [PrefillRoute<'a>]),
    Resident(&'a [&'a [usize]]),
}

impl<'a> RowRoutes<'a> {
    fn len(self) -> usize {
        match self {
            Self::Host(r) => r.len(),
            Self::Resident(ids) => ids.len(),
        }
    }

    fn ids(self) -> impl Iterator<Item = &'a [usize]> {
        (0..self.len()).map(move |i| match self {
            Self::Host(r) => r[i].ids,
            Self::Resident(ids) => ids[i],
        })
    }

    fn window(self, span: Range<usize>) -> Self {
        match self {
            Self::Host(r) => Self::Host(&r[span]),
            Self::Resident(ids) => Self::Resident(&ids[span]),
        }
    }
}

impl<'a> ExpertPrefillRows<'a> {
    fn prepare(self) -> Option<(RowRoutes<'a>, usize, Option<DeviceRange<'a>>)> {
        match self {
            Self::Host(routes) => {
                let hidden = routes.first()?.input.len();
                if hidden == 0 || routes.iter().any(|r| r.input.len() != hidden) {
                    return None;
                }
                Some((RowRoutes::Host(routes), hidden, None))
            }
            Self::Resident {
                ids,
                hidden,
                activations,
            } => {
                // There are no host rows to fall back to on a mismatched range.
                admits_router_input(ids.len(), hidden, activations.bytes()).then_some((
                    RowRoutes::Resident(ids),
                    hidden,
                    Some(activations),
                ))
            }
        }
    }
}

impl GgufCuda {
    pub(in crate::family::inkling2) fn supports_grouped_verify(&self, layers: usize) -> bool {
        self.device_prefill.is_some()
            && self.moe_scratch.is_some()
            && !self
                .step
                .uses_q8_activations(DenseDtype::PackedGguf(crate::weights::GgufType::Q80))
            && self.resident.borrow().placement().full_layers().len() == layers
    }

    /// Sizes the device expert prefill scratch for prompt chunks, automatically scaling up when
    /// `auto` is given, all layers and attention are GPU-resident, and post-KV VRAM and host
    /// memory fit with full transient, lazy-decode, and headroom margins.
    pub(in crate::family::inkling2) fn plan_prompt_chunk(
        &self,
        spec: &super::super::TextSpec,
        context: usize,
        rows: usize,
        embed_bytes: u64,
        auto: Option<crate::family::engine_announce::AutoPrefillRequest<'_>>,
    ) -> Result<usize, EngError> {
        let Some(workspace) = &self.device_prefill else {
            return Ok(rows);
        };
        let mut admitted = rows;
        let fully_resident =
            self.resident.borrow().placement().full_layers().len() == spec.stored_layers()
                && self.resident_attention.is_some();
        if let Some(req) = auto.filter(|r| r.max_rows > rows && fully_resident)
            && let Some(shape) = spec_geometry(
                spec,
                true,
                Switch::PrefillTensorCoreExperts.on() && self.context.is_ampere().unwrap_or(false),
            )
            && let Some(max_act) = DenseGemvShape::MAX_ACTIVATION_ROWS.checked_div(shape.rank)
        {
            let layers = crate::family::inkling2::recipe::layers(spec);
            let blocks = crate::family::inkling2::recipe::peak_blocks(layers.iter(), 0);
            let attn_width = (spec.num_attention_heads * spec.head_dim)
                .max(spec.swa_num_attention_heads * spec.swa_head_dim)
                as usize;
            let growth = self.token_growth_reserve(spec, context).unwrap_or(0) as u64;
            let (post_persistent, decode_floor) =
                crate::family::engine_announce::post_startup_gpu_reserves(
                    embed_bytes,
                    spec.unpadded_vocab_size as usize,
                    shape.hidden,
                    layers.len(),
                    growth,
                );
            let headroom = DEVICE_HEADROOM.saturating_add(crate::family::mem::DEVICE.spare_min);
            admitted = req.plan_on_device(
                [
                    context,
                    max_act.min(ROUTER_MAX_ROWS),
                    shape.hidden,
                    shape.hidden.max(attn_width),
                    blocks,
                ],
                [
                    self.context.memory_info()?.free as u64,
                    post_persistent,
                    decode_floor,
                    headroom,
                ],
                |r| Layout::device_bytes(r, shape).and_then(|b| u64::try_from(b).ok()),
                |r, floor| {
                    workspace
                        .borrow_mut()
                        .reserve(&self.context, [r, r], shape, floor)
                },
            )?;
        }
        workspace.borrow_mut().chunk_rows = admitted;
        Ok(admitted)
    }

    pub(in crate::family::inkling2) fn supports_grouped_prefill(&self) -> bool {
        self.has_stream_banks()
            || (self.device_prefill.is_some()
                && !self.resident.borrow().placement().full_layers().is_empty())
    }

    pub(in crate::family::inkling2) fn prefills_device_layer(&self, layer: u32) -> bool {
        self.device_prefill.is_some() && !self.resident.borrow().placement().has_cold(layer)
    }

    /// Validate every routable expert and reserve scratch before a device-only input is produced.
    pub(in crate::family::inkling2) fn admit_device_prefill(
        &self,
        source: &mut impl ExpertPayloadSource,
        layer: u32,
        [rows, rank, hidden, experts]: [usize; 4],
        dtypes: [DenseDtype; 2],
        caps: [f32; 2],
    ) -> Result<bool, EngError> {
        let Some(workspace) = &self.device_prefill else {
            return Ok(false);
        };
        let resident = self.resident.borrow();
        if !resident.placement().full_layers().contains(&layer)
            || experts == 0
            || !self.valid_device_prefill(rows, rank, dtypes, caps)
        {
            return Ok(false);
        }
        let Some(projections) = self.prepare_device_experts(
            &resident,
            source,
            layer,
            0..experts,
            [rank, hidden],
            dtypes,
            caps,
        )?
        else {
            return Ok(false);
        };
        Ok(workspace
            .borrow_mut()
            .fit(&self.context, rows, projections.geometry)?
            .is_some())
    }

    fn valid_device_prefill(
        &self,
        rows: usize,
        rank: usize,
        dtypes: [DenseDtype; 2],
        caps: [f32; 2],
    ) -> bool {
        rows >= 2
            && (1..=32).contains(&rank)
            && caps.iter().all(|cap| cap.is_finite() && *cap > 0.0)
            && dtypes
                .iter()
                .all(|&dtype| dtype.is_packed_gguf() && !self.step.uses_q8_activations(dtype))
    }

    pub(in crate::family::inkling2) fn prefill_device_experts(
        &self,
        source: &mut impl ExpertPayloadSource,
        layer: u32,
        (batch, destination): (ExpertPrefillRows<'_>, Option<DeviceRange<'_>>),
        dtypes: [DenseDtype; 2],
        caps: [f32; 2],
        weight: impl Fn(usize, usize) -> f32,
    ) -> Result<Option<Vec<Vec<f32>>>, EngError> {
        let Some(workspace) = &self.device_prefill else {
            return Ok(None);
        };
        let Some((routes, hidden, retained)) = batch.prepare() else {
            return Ok(None);
        };
        if let Some(out) = destination
            && (!admits_router_input(routes.len(), hidden, out.bytes())
                || !out.offset().is_multiple_of(4))
        {
            return Err(bad(
                "incorrect CUDA expert output destination extent or alignment",
            ));
        }
        let rank = routes.ids().next().map_or(0, <[usize]>::len);
        if !self.valid_device_prefill(routes.len(), rank, dtypes, caps)
            || routes.ids().any(|ids| ids.len() != rank)
        {
            return Ok(None);
        }
        let resident = self.resident.borrow();
        let Some(projections) = self.prepare_device_experts(
            &resident,
            source,
            layer,
            routes.ids().flatten().copied().collect::<BTreeSet<_>>(),
            [rank, hidden],
            dtypes,
            caps,
        )?
        else {
            return Ok(None);
        };
        let cuda = &self.context;
        let mut workspace = workspace.borrow_mut();
        let Some(scratch) = workspace.fit(cuda, routes.len(), projections.geometry)? else {
            return Ok(None);
        };
        let mut output = Vec::with_capacity(if destination.is_some() {
            0
        } else {
            routes.len()
        });
        let mut counts = [DenseGemvGroupCounts::default(); 2];
        let mut grouped_slots = [0; 2];
        for first in (0..routes.len()).step_by(scratch.rows) {
            let routes = routes.window(first..(first + scratch.rows).min(routes.len()));
            // The checked full-batch extent bounds both products and every window.
            let input = retained
                .map(|batch| batch.slice(first * hidden * 4, routes.len() * hidden * 4))
                .transpose()?;
            let plan = RoutedWindow::prepare(
                &projections,
                layer,
                routes,
                retained.is_some(),
                |row, id| weight(first + row, id),
            )?;
            let target = destination
                .map(|out| out.slice(first * hidden * 4, routes.len() * hidden * 4))
                .transpose()?;
            let (rows, launches) = scratch.execute(cuda, &projections, &plan, (input, target))?;
            output.extend(rows);
            for (total, count) in counts.iter_mut().zip(launches) {
                total.wmma += count.wmma;
                total.exact_tiles += count.exact_tiles;
            }
            for (total, selection) in grouped_slots.iter_mut().zip(&plan.grouped) {
                *total += selection.as_ref().map_or(0, GroupedDqRows::selected);
            }
        }
        self.report_expert_prefill(
            layer,
            [routes.len(), scratch.rows],
            [retained, destination],
            (counts, grouped_slots),
        );
        Ok(Some(output))
    }

    /// Routes the prompt rows of `route` on the device and runs their experts. The router
    /// logits stay on the device; only the status, the expert bounds and the compact slot map
    /// come back, and the host plans the expert launches from them. Returns `None`, before any
    /// device work, when the device does not route these rows.
    pub(in crate::family::inkling2) fn route_device_experts(
        &self,
        source: &mut impl ExpertPayloadSource,
        layer: u32,
        (route, destination): (DeviceRoute<'_>, Option<DeviceRange<'_>>),
        dtypes: [DenseDtype; 2],
        caps: [f32; 2],
    ) -> Result<Option<DeviceRouted>, EngError> {
        let Some(workspace) = self
            .device_prefill
            .as_ref()
            .filter(|_| self.device_prompt_routing)
        else {
            return Ok(None);
        };
        let Some((weight, DenseDtype::F32)) = self.dense.get(route.router) else {
            return Ok(None);
        };
        let DeviceRoute {
            bias,
            scale,
            rank,
            hidden,
            activations,
            record_routes,
            ..
        } = route;
        let [experts, width] = weight.shape;
        let stride = hidden * size_of::<f32>();
        let rows = activations.bytes().checked_div(stride).unwrap_or(0);
        // Windows never exceed the router's row limit, which the grouped ids share.
        let shape = RouterShape {
            m: rows.clamp(1, ROUTER_MAX_ROWS),
            hidden,
            n_expert: experts,
            top_k: rank,
        };
        if width != hidden
            || bias.len() != experts
            || !scale.is_finite()
            || !admits_router_input(rows, hidden, activations.bytes())
            || !self.valid_device_prefill(rows, rank, dtypes, caps)
            || router_packed_logits_bytes(shape).is_err()
        {
            return Ok(None);
        }
        if let Some(out) = destination
            && (!admits_router_input(rows, hidden, out.bytes()) || !out.offset().is_multiple_of(4))
        {
            return Err(bad(
                "incorrect CUDA expert output destination extent or alignment",
            ));
        }
        let resident = self.resident.borrow();
        let Some(mut projections) = self.prepare_device_experts(
            &resident,
            source,
            layer,
            0..experts,
            [rank, hidden],
            dtypes,
            caps,
        )?
        else {
            return Ok(None);
        };
        projections.geometry.routed_experts = experts;
        let cuda = &self.context;
        let mut workspace = workspace.borrow_mut();
        let Some(scratch) = workspace.fit(cuda, rows, projections.geometry)? else {
            return Ok(None);
        };
        let router = Router {
            w: weight.codes.range(0, weight.codes.bytes())?,
            bias,
            scale,
        };
        let window = scratch.rows.min(ROUTER_MAX_ROWS);
        let stage_ready = |stage: usize| {
            let tc_ok = scratch.gemm_q.is_some()
                && projections.tc_weights[stage]
                    .is_some_and(|w| w.base.bytes() / w.stride_bytes == experts);
            let dq_ok = projections.grouped_weights[stage]
                .is_some_and(|w| w.base.bytes() / w.stride_bytes == experts);
            tc_ok || dq_ok
        };
        let device_only = !record_routes
            && Switch::PrefillDeviceOnlyExperts.on()
            && stage_ready(0)
            && stage_ready(1)
            && activations.offset().is_multiple_of(16)
            && stride.is_multiple_of(16)
            && projections.geometry.middle.is_multiple_of(4);
        let deferred = route.deferred.filter(|d| {
            device_only
                && destination.is_some()
                && d.bias_scales.bytes() == 3 * experts * size_of::<f32>()
                && d.status.bytes() == size_of::<u32>()
                && d.bias_scales.offset().is_multiple_of(4)
                && d.status.offset().is_multiple_of(4)
        });
        let mut routed = DeviceRouted {
            outputs: Vec::with_capacity(if destination.is_some() { 0 } else { rows }),
            picks: Vec::with_capacity(if device_only { 0 } else { rows * rank }),
        };
        let mut counts = [DenseGemvGroupCounts::default(); 2];
        let mut grouped_slots = [0; 2];
        if deferred.is_none()
            && let Some(d) = route.deferred
        {
            // Caller produced `activations` on `d.stream`, but fallback runs on `scratch.stream`.
            d.stream.synchronize()?;
        }
        for first in (0..rows).step_by(window) {
            let count = (rows - first).min(window);
            let input = activations.slice(first * stride, count * stride)?;
            let target = destination
                .map(|out| out.slice(first * stride, count * stride))
                .transpose()?;
            if let Some(d) = deferred {
                let target = target.ok_or_else(|| {
                    bad("deferred device-only expert prefill requires a device destination")
                })?;
                scratch.route_and_execute_device_only_deferred(
                    cuda,
                    d.stream,
                    &projections,
                    layer,
                    &router,
                    (input, target),
                    d.bias_scales,
                    d.status,
                    self.moe_heat.as_ref(),
                )?;
                continue;
            }
            if device_only {
                if let Some(heat) = self.moe_heat.as_ref() {
                    heat.fence_stream(&scratch.stream)?;
                }
                let rows = scratch.route_and_execute_device_only(
                    cuda,
                    &projections,
                    layer,
                    &router,
                    (input, target),
                    self.moe_heat.as_ref(),
                )?;
                routed.outputs.extend(rows);
                continue;
            }
            if let Some(heat) = self.moe_heat.as_ref() {
                heat.fence_stream(&scratch.stream)?;
            }
            let (plan, picks) = scratch.route(
                cuda,
                &projections,
                layer,
                &router,
                input,
                self.moe_heat.as_ref(),
            )?;
            if let Some(heat) = self.moe_heat.as_ref() {
                let ids: Vec<i32> = picks
                    .iter()
                    .map(|&e| i32::try_from(e).unwrap_or(-1))
                    .collect();
                heat.observe_host_ids(layer as usize, true, count, &ids);
            }
            let (rows, launches) =
                scratch.execute(cuda, &projections, &plan, (Some(input), target))?;
            routed.outputs.extend(rows);
            routed.picks.extend(picks);
            for (total, count) in counts.iter_mut().zip(launches) {
                total.wmma += count.wmma;
                total.exact_tiles += count.exact_tiles;
            }
            for (total, selection) in grouped_slots.iter_mut().zip(&plan.grouped) {
                *total += selection.as_ref().map_or(0, GroupedDqRows::selected);
            }
        }
        self.report_expert_prefill(
            layer,
            [rows, window],
            [Some(activations), destination],
            (counts, grouped_slots),
        );
        Ok(Some(routed))
    }

    fn report_expert_prefill(
        &self,
        layer: u32,
        [rows, window]: [usize; 2],
        [retained, destination]: [Option<DeviceRange<'_>>; 2],
        (counts, grouped_slots): ([DenseGemvGroupCounts; 2], [usize; 2]),
    ) {
        if self.prefill_report.is_none() {
            return;
        }
        eprintln!(
            "Inkling CUDA device expert prefill {}",
            serde_json::json!({"layer": layer, "rows": rows,
                "windows": rows.div_ceil(window),
                "router_input_h2d_bytes_saved": retained.map_or(0, |input| input.bytes()),
                "expert_output_d2h_bytes_avoided": destination.map_or(0, |out| out.bytes()),
                "wmma_gate_calls": counts[0].wmma, "wmma_down_calls": counts[1].wmma,
                "grouped_dq_gate_slots": grouped_slots[0], "grouped_dq_down_slots": grouped_slots[1],
                "exact_tile_gate_calls": counts[0].exact_tiles,
                "exact_tile_down_calls": counts[1].exact_tiles})
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare_device_experts<'a>(
        &'a self,
        resident: &'a super::residency::ResidentExperts,
        source: &mut impl ExpertPayloadSource,
        layer: u32,
        experts: impl IntoIterator<Item = usize>,
        [rank, hidden]: [usize; 2],
        dtypes: [DenseDtype; 2],
        caps: [f32; 2],
    ) -> Result<Option<Projections<'a>>, EngError> {
        let mut matrices = BTreeMap::new();
        let mut middle = 0;
        for expert in experts {
            let id = ExpertId {
                layer,
                expert: expert as u32,
            };
            let [gate, down] = Self::resident_prefill_matrices(resident, source, id)?;
            let width = down.shape[1];
            if width == 0
                || gate.scale == 0.0
                || down.scale == 0.0
                || [hidden, width] != down.shape
                || [2 * width, hidden] != gate.shape
                || (middle != 0 && width != middle)
            {
                return Ok(None);
            }
            middle = width;
            matrices.insert(id, [gate, down]);
        }
        if dense_gemv_bytes(DenseGemvShape::packed(1, 2 * middle, hidden), dtypes[0]).is_err()
            || dense_gemv_bytes(DenseGemvShape::packed(1, hidden, middle), dtypes[1]).is_err()
        {
            return Ok(None);
        }
        let shapes = [[2 * middle, hidden], [hidden, middle]];
        let (grouped_weights, grouped_experts, tc_weights, tc_experts) = if self
            .device_prefill_grouped_dq
            && self.device_prefill_wmma
        {
            let stacks = resident.original_layer(layer)?;
            let weights = std::array::from_fn(|stage| {
                grouped_weight(dtypes[stage], shapes[stage], stacks[stage])
            });
            let ampere = self.context.is_ampere().unwrap_or(false);
            let whole = (ampere && Switch::PrefillTensorCoreExperts.on())
                .then(|| resident.whole_layer(layer))
                .flatten();
            let tc = std::array::from_fn(|stage| {
                whole.and_then(|stacks| {
                    gemm_q_weight(&self.context, dtypes[stage], shapes[stage], stacks[stage])
                })
            });
            fn experts<T>(weights: &[Option<GroupedWeight<'_, T>>; 2]) -> usize {
                weights
                    .iter()
                    .flatten()
                    .next()
                    .map_or(0, |w| w.base.bytes() / w.stride_bytes)
            }
            (weights, experts(&weights), tc, experts(&tc))
        } else {
            ([None, None], 0, [None, None], 0)
        };
        Ok(Some(Projections {
            geometry: Geometry {
                hidden,
                middle,
                rank,
                grouped_experts,
                routed_experts: 0,
                tc_experts,
            },
            dtypes,
            min_wmma_rows: WMMA_MIN_ROWS.map(|rows| self.device_prefill_wmma.then_some(rows)),
            exact_tile: self.device_prefill_exact_tile,
            grouped_weights,
            tc_weights,
            caps,
            matrices,
        }))
    }
}

fn grouped_weight(
    dtype: DenseDtype,
    [n, k]: [usize; 2],
    base: DeviceRange<'_>,
) -> Option<GroupedWeight<'_, QuantType>> {
    let DenseDtype::PackedGguf(kind) = dtype else {
        return None;
    };
    let quant = QuantType::from_gguf(kind).filter(|&quant| grouped_dq_serves(quant))?;
    if !k.is_multiple_of(quant.block_size().max(64)) || !n.is_multiple_of(4) {
        return None;
    }
    let stride_bytes = quant.weight_bytes(n, k)?;
    if stride_bytes == 0
        || !base.bytes().is_multiple_of(stride_bytes)
        || !stride_bytes.is_multiple_of(2)
    {
        return None;
    }
    Some(GroupedWeight {
        base,
        ty: quant,
        k,
        n,
        stride_bytes,
    })
}

/// The stack of one stage on grouped `gemm_q_mmid`: a supported type (NVFP4 included; its
/// per-expert global scale is a slot scale, applied after the product like every other type's),
/// `k` on the type's reduction grid, and whole 16-byte-aligned expert matrices.
fn gemm_q_weight<'a>(
    ctx: &CudaContext,
    dtype: DenseDtype,
    [n, k]: [usize; 2],
    base: DeviceRange<'a>,
) -> Option<GroupedWeight<'a>> {
    let ty = match dtype {
        DenseDtype::PackedGguf(kind) => GemmQType::of_prefill(QuantType::from_gguf(kind)?)?,
        DenseDtype::GgufNvfp4 => GemmQType::Nvfp4,
        _ => return None,
    };
    if !ty.prefill_k_valid(ctx, k) || !n.is_multiple_of(4) {
        return None;
    }
    let stride_bytes = ty.weight_bytes(n, k)?;
    if stride_bytes == 0
        || !stride_bytes.is_multiple_of(16)
        || !base.bytes().is_multiple_of(stride_bytes)
    {
        return None;
    }
    Some(GroupedWeight {
        base,
        ty,
        k,
        n,
        stride_bytes,
    })
}

// The expert workspace is independent of the dense step arena. Consume only an
// exact whole-batch range after the producer's synchronous logits readback.
fn admits_router_input(rows: usize, hidden: usize, bytes: usize) -> bool {
    rows >= 2
        && hidden != 0
        && rows
            .checked_mul(hidden)
            .and_then(|n| n.checked_mul(size_of::<f32>()))
            == Some(bytes)
}

/// Each expert's slots in the expert-major order, experts ascending.
type ExpertGroups = Vec<(ExpertId, Range<usize>)>;

struct RoutedWindow {
    upload: Vec<[u8; 4]>,
    groups: ExpertGroups,
    grouped: [Option<GroupedDqRows>; 2],
    /// The host copy of the grouped ids the upload carries, when a stage runs on `gemm_q_mmid`.
    grouped_ids: Option<GroupedHost>,
    layout: Layout,
    rows: usize,
}

/// The compact slots map to themselves; `bounds[e]` is the first slot of expert `e`.
struct GroupedHost {
    ids_dst: Vec<i32>,
    bounds: Vec<i32>,
}

impl RoutedWindow {
    fn prepare(
        projections: &Projections<'_>,
        layer: u32,
        routes: RowRoutes<'_>,
        retained: bool,
        weight: impl Fn(usize, usize) -> f32,
    ) -> Result<Self, EngError> {
        let shape = projections.geometry;
        let layout = Layout::for_input(routes.len(), shape, retained)
            .ok_or_else(|| bad("expert prefill arena overflows"))?;
        let mut upload = vec![[0; 4]; layout.weights.end / 4];
        if !retained {
            let RowRoutes::Host(host) = routes else {
                return Err(bad("missing resident expert prefill input"));
            };
            for (dst, value) in upload[..layout.input.end / 4]
                .iter_mut()
                .zip(host.iter().flat_map(|route| route.input))
            {
                *dst = value.to_ne_bytes();
            }
        }
        let groups = pack_routes(
            &mut upload,
            &layout,
            shape.rank,
            group_route_ids(layer, routes.ids()),
            |id| {
                projections.matrices[&id]
                    .each_ref()
                    .map(|matrix| matrix.scale)
            },
            weight,
        )?;
        let grouped = pack_grouped_rows(projections, &layout, &groups, &mut upload);
        let grouped_ids = pack_grouped_ids(
            projections.geometry.tc_experts,
            &layout,
            &groups,
            &mut upload,
        )?;
        Ok(Self {
            upload,
            groups,
            grouped,
            grouped_ids,
            layout,
            rows: routes.len(),
        })
    }
}

fn pack_grouped_rows(
    projections: &Projections<'_>,
    layout: &Layout,
    groups: &[(ExpertId, Range<usize>)],
    upload: &mut [[u8; 4]],
) -> [Option<GroupedDqRows>; 2] {
    std::array::from_fn(|stage| {
        if projections.tc_weights[stage].is_some() {
            return None;
        }
        projections.grouped_weights[stage]?;
        let minimum = projections.min_wmma_rows[stage]?;
        let experts = projections.geometry.grouped_experts;
        let plan = GroupedDqRows::new(
            experts,
            layout.row_ids.len() / 4,
            minimum,
            groups
                .iter()
                .map(|(id, span)| (id.expert as usize, span.clone())),
        )?;
        let area = &layout.grouped[stage];
        for (dst, &word) in upload[area.start / 4..area.end / 4]
            .iter_mut()
            .zip(plan.ids().iter().chain(plan.bounds()))
        {
            *dst = word.to_ne_bytes();
        }
        Some(plan)
    })
}

/// Writes the grouped ids of `groups` into `upload`: every slot is its own compact column, so
/// the stage reads its input rows and writes its output rows in the order the other stages use.
fn pack_grouped_ids(
    experts: usize,
    layout: &Layout,
    groups: &[(ExpertId, Range<usize>)],
    upload: &mut [[u8; 4]],
) -> Result<Option<GroupedHost>, EngError> {
    let Some(spans) = &layout.grouped_ids else {
        return Ok(None);
    };
    let slots = spans.ids_src1.len() / 4;
    let mut bounds = vec![0i32; experts + 1];
    for (id, span) in groups {
        let expert = id.expert as usize;
        if expert >= experts {
            return Err(bad(
                "CUDA expert prefill routed an expert outside the expert stack",
            ));
        }
        bounds[expert + 1] = i32::try_from(span.len())
            .map_err(|_| bad("CUDA expert prefill slot count overflows"))?;
    }
    for e in 0..experts {
        bounds[e + 1] += bounds[e];
    }
    if usize::try_from(bounds[experts]).ok() != Some(slots) {
        return Err(bad("CUDA expert prefill groups do not cover every slot"));
    }
    let ids_dst: Vec<i32> = (0..slots)
        .map(|slot| {
            i32::try_from(slot).map_err(|_| bad("CUDA expert prefill slot count overflows"))
        })
        .collect::<Result<_, _>>()?;
    for (span, values) in [
        (&spans.ids_dst, &ids_dst),
        (&spans.ids_src1, &ids_dst),
        (&spans.bounds, &bounds),
    ] {
        for (dst, value) in upload[span.start / 4..].iter_mut().zip(values.iter()) {
            *dst = value.to_ne_bytes();
        }
    }
    Ok(Some(GroupedHost { ids_dst, bounds }))
}

fn pack_routes(
    upload: &mut [[u8; 4]],
    layout: &Layout,
    rank: usize,
    groups: BTreeMap<ExpertId, Vec<(usize, usize)>>,
    scales: impl Fn(ExpertId) -> [f32; 2],
    weight: impl Fn(usize, usize) -> f32,
) -> Result<Vec<(ExpertId, Range<usize>)>, EngError> {
    let mut next = 0;
    let mut batches = Vec::with_capacity(groups.len());
    for (id, lanes) in groups {
        let first = next;
        let [gate, down] = scales(id);
        for (row, lane) in lanes {
            let original = row * rank + lane;
            let weight = weight(row, id.expert as usize);
            if !weight.is_finite() {
                return Err(bad("CUDA expert routing requires finite weights"));
            }
            upload[layout.row_ids.start / 4 + next] = (row as i32).to_ne_bytes();
            upload[layout.inverse_ids.start / 4 + original] = (next as i32).to_ne_bytes();
            upload[layout.weights.start / 4 + original] = weight.to_ne_bytes();
            upload[layout.gate_scales.start / 4 + next] = gate.to_ne_bytes();
            upload[layout.down_scales.start / 4 + next] = down.to_ne_bytes();
            next += 1;
        }
        batches.push((id, first..next));
    }
    Ok(batches)
}

/// The host part of a device-grouped plan. `bounds` and `columns` are the device's expert
/// bounds and compact slot map (column to slot `row * rank + lane`), in expert order and row
/// order within an expert, as [`pack_routes`] groups them. Fills each column's row and expert
/// scales and returns the expert groups and each slot's expert.
fn pack_device_grouping(
    upload: &mut [[u8; 4]],
    layout: &Layout,
    (layer, rank): (u32, usize),
    (bounds, columns): (&[i32], &[i32]),
    scales: impl Fn(ExpertId) -> Option<[f32; 2]>,
) -> Result<(ExpertGroups, Vec<usize>), EngError> {
    let invalid = || bad("CUDA prompt routing returned an invalid expert grouping");
    let slots = columns.len();
    if bounds.first() != Some(&0) || bounds.last().copied() != i32::try_from(slots).ok() {
        return Err(invalid());
    }
    let mut groups = Vec::new();
    let mut picks = vec![0; slots];
    for (expert, pair) in bounds.windows(2).enumerate() {
        if pair[0] > pair[1] {
            return Err(invalid());
        }
        // The first bound is zero and the bounds rise to `slots`.
        let [start, end] = [pair[0], pair[1]].map(|bound| bound as usize);
        if start == end {
            continue;
        }
        let id = ExpertId {
            layer,
            expert: expert as u32,
        };
        let [gate, down] = scales(id).ok_or_else(invalid)?.map(f32::to_ne_bytes);
        for (column, &slot) in columns.iter().enumerate().take(end).skip(start) {
            let slot = usize::try_from(slot)
                .ok()
                .filter(|&slot| slot < slots)
                .ok_or_else(invalid)?;
            upload[layout.row_ids.start / 4 + column] = ((slot / rank) as i32).to_ne_bytes();
            upload[layout.gate_scales.start / 4 + column] = gate;
            upload[layout.down_scales.start / 4 + column] = down;
            picks[slot] = expert;
        }
        groups.push((id, start..end));
    }
    Ok((groups, picks))
}

impl Scratch {
    fn allocate(
        cuda: &CudaContext,
        rows: usize,
        geometry: Geometry,
        layout: &Layout,
        min_free_after: u64,
    ) -> Result<Option<Self>, EngError> {
        let allocate = || -> Result<_, EngError> {
            let buffer = cuda.allocate(layout.down.end)?;
            let gemm_q = match gemm_q_k(geometry) {
                Some(k) => Some(GemmQScratch::allocate(cuda, rows * geometry.rank, k)?),
                None => None,
            };
            if (cuda.memory_info()?.free as u64) < min_free_after {
                // Driver allocation granularity can exceed the logical extent.
                return Ok(None);
            }
            Ok(Some(Self {
                buffer,
                gemm_q,
                stream: cuda.stream()?,
                host: cuda.pinned_buf(layout.output.end)?,
                rows,
                geometry,
            }))
        };
        match allocate() {
            Err(EngError::MemoryPlan(_)) => Ok(None),
            other => other,
        }
    }

    /// Routes the rows of `input` on the device and groups their slots by expert there, then
    /// plans the window from the status, expert bounds and compact slot map that come back.
    /// The device holds the inverse ids and the route weights; the plan uploads the rest.
    /// Returns the plan and each row's experts in rank order.
    fn route(
        &mut self,
        cuda: &CudaContext,
        projections: &Projections<'_>,
        layer: u32,
        router: &Router<'_>,
        input: DeviceRange<'_>,
        moe_heat: Option<&StepMoeHeat>,
    ) -> Result<(RoutedWindow, Vec<usize>), EngError> {
        let shape = projections.geometry;
        let rows = input.bytes() / (shape.hidden * size_of::<f32>());
        let layout = Layout::for_input(rows, shape, true)
            .ok_or_else(|| bad("expert prefill arena overflows"))?;
        let spans = layout
            .route
            .as_ref()
            .ok_or_else(|| bad("expert prefill arena has no routing scratch"))?;
        let (experts, rank) = (shape.routed_experts, shape.rank);
        let slots = rows * rank;
        let mut sent: Vec<[u8; 4]> = Vec::with_capacity(3 * experts + 1);
        sent.extend(router.bias.iter().map(|b| b.to_ne_bytes()));
        sent.resize(3 * experts + 1, [0; 4]);
        self.host.write(spans.bias.start, sent.as_flattened())?;
        let queued = self.enqueue_route(
            cuda,
            (&layout, spans),
            layer,
            router,
            input,
            [rows, shape.hidden, rank],
            moe_heat,
        );
        // A launch can be refused after the bias upload has been queued.
        self.host.synchronize_after_enqueue(&self.stream, queued)?;
        let read_ints = |span: Range<usize>| -> Result<Vec<i32>, EngError> {
            let mut words = vec![[0; 4]; span.len() / 4];
            self.host.read(span.start, words.as_flattened_mut())?;
            Ok(words.into_iter().map(i32::from_ne_bytes).collect())
        };
        if read_ints(spans.status.clone())?[0] != 0 {
            return Err(bad(
                "CUDA prompt routing met a nonfinite router logit or an invalid expert",
            ));
        }
        let bounds = read_ints(spans.bounds.clone())?;
        let columns = read_ints(spans.ids_dst.start..spans.ids_dst.start + slots * 4)?;
        if bounds.len() != experts + 1 {
            return Err(bad(
                "CUDA prompt routing returned an invalid expert grouping",
            ));
        }
        let mut upload = vec![[0; 4]; layout.flag.end / 4];
        let (groups, picks) = pack_device_grouping(
            &mut upload,
            &layout,
            (layer, rank),
            (&bounds, &columns),
            |id| {
                projections
                    .matrices
                    .get(&id)
                    .map(|pair| pair.each_ref().map(|matrix| matrix.scale))
            },
        )?;
        let grouped = pack_grouped_rows(projections, &layout, &groups, &mut upload);
        let grouped_ids = pack_grouped_ids(
            projections.geometry.tc_experts,
            &layout,
            &groups,
            &mut upload,
        )?;
        Ok((
            RoutedWindow {
                upload,
                groups,
                grouped,
                grouped_ids,
                layout,
                rows,
            },
            picks,
        ))
    }

    /// Queues the bias upload, the router logits and selection, the grouped ids and the
    /// readback of the status, bounds and compact slot map.
    #[allow(clippy::too_many_arguments)]
    fn enqueue_route(
        &mut self,
        cuda: &CudaContext,
        (layout, spans): (&Layout, &RouteSpans),
        layer: u32,
        router: &Router<'_>,
        x: DeviceRange<'_>,
        [rows, hidden, rank]: [usize; 3],
        moe_heat: Option<&StepMoeHeat>,
    ) -> Result<(), EngError> {
        let experts = router.bias.len();
        let sent = self
            .buffer
            .range(spans.bias.start, spans.status.end - spans.bias.start)?;
        cuda.copy_from_pinned(&self.stream, &mut self.host, spans.bias.start, sent)?;
        let range = |span: &Range<usize>| self.buffer.range(span.start, span.len());
        let shape = RouterShape {
            m: rows,
            hidden,
            n_expert: experts,
            top_k: rank,
        };
        let logits = range(&spans.logits)?;
        let status = range(&spans.status)?;
        cuda.router_logits_rows(
            &self.stream,
            RouterLogitsCall {
                shape,
                x,
                w: router.w,
                logits,
            },
        )?;
        let picks = range(&spans.picks)?;
        cuda.router_sigmoid_select_rows(
            &self.stream,
            RouterSigmoidCall {
                shape,
                bias: Some(RouterSigmoidBias::HostRounded {
                    values: range(&spans.bias)?,
                    floor: ROUTE_NORMALIZATION_FLOOR,
                    scale: router.scale,
                }),
                logits,
                ids: picks,
                weights: range(&layout.weights)?,
                status,
            },
        )?;
        if let Some(heat) = moe_heat {
            heat.observe_range_gpu_only(cuda, &self.stream, layer as usize, true, rows, rank, picks)?;
        }
        cuda.gemm_q_build_ids(
            &self.stream,
            GemmQBuildIdsCall {
                shape: GemmQIdsShape {
                    n_experts: experts,
                    m: rows,
                    top_k: rank,
                },
                ids: picks,
                ids_g: range(&spans.guarded)?,
                ids_src1: range(&layout.inverse_ids)?,
                ids_dst: range(&spans.ids_dst)?,
                expert_bounds: range(&spans.bounds)?,
                status: Some(status),
            },
        )?;
        let back = spans.status.start..spans.ids_dst.start + rows * rank * 4;
        let returned = self.buffer.range(back.start, back.len())?;
        cuda.copy_to_pinned(&self.stream, returned, &mut self.host, back.start)
    }

    /// Runs one grouped expert stage in direct token-slot order on `ids`, picking `gemm_q_mmid`
    /// when available and falling back to `gemm_dq_mmid` for all other quant types and pre-Ampere.
    /// Launches one grouped expert stage on `stream` with device-built `ids`.
    fn project_device_stage(
        &self,
        cuda: &CudaContext,
        stream: &DeviceStream,
        projections: &Projections<'_>,
        ids: &GemmQIds<'_>,
        stage: usize,
        (x, dst): (DeviceRange<'_>, DeviceRange<'_>),
    ) -> Result<(), EngError> {
        let mshape = ids.shape();
        let slots = mshape.total_cols();
        let x_per_slot = stage == 1;
        if let (Some(w), Some(gemm_q)) = (projections.tc_weights[stage], self.gemm_q.as_ref())
            && w.base.bytes() / w.stride_bytes == mshape.n_experts
        {
            let q8 = gemm_q
                .buffer
                .range(0, gemm_q_grouped_act_bytes(w.k, slots)?)?;
            cuda.gemm_q_quantize_gather(
                stream,
                ids,
                GemmQQuantizeGatherCall {
                    k: w.k,
                    row_stride: w.k,
                    x_div: if x_per_slot { 1 } else { mshape.top_k },
                    src_rows: if x_per_slot { slots } else { mshape.m },
                    x,
                    y: q8,
                },
            )?;
            return cuda.gemm_q_mmid(
                stream,
                ids,
                GemmQMmidCall {
                    ty: w.ty,
                    k: w.k,
                    n: w.n,
                    expert_stride: w.stride_bytes,
                    ld: w.n,
                    col_off: 0,
                    w: w.base,
                    y: q8,
                    dst,
                    y_scale: None,
                },
            );
        }
        let Some(weight) = projections.grouped_weights[stage] else {
            return Err(bad("device-only expert stage has no grouped weight stack"));
        };
        cuda.gemm_dq_mmid(
            stream,
            DqMmidCall {
                shape: mshape,
                weight,
                ids,
                x,
                x_row_stride: weight.k,
                x_per_slot,
                y: dst,
                ld: weight.n,
                col_tile: 0,
            },
        )
    }

    /// Enqueues device-only routing and both grouped expert stages on `stream`, reading
    /// `[bias, gate_scales, down_scales]` from device ranges and OR-ing faults into `status`.
    #[allow(clippy::too_many_arguments)]
    fn enqueue_device_only_stages(
        &self,
        cuda: &CudaContext,
        stream: &DeviceStream,
        projections: &Projections<'_>,
        layer: u32,
        layout: &Layout,
        spans: &RouteSpans,
        rows: usize,
        router: &Router<'_>,
        (bias, gate_scales, down_scales, status): (
            DeviceRange<'_>,
            DeviceRange<'_>,
            DeviceRange<'_>,
            DeviceRange<'_>,
        ),
        (input, out): (DeviceRange<'_>, DeviceRange<'_>),
        moe_heat: Option<&StepMoeHeat>,
    ) -> Result<(), EngError> {
        let shape = projections.geometry;
        let (experts, rank) = (shape.routed_experts, shape.rank);
        let slots = rows * rank;
        let range = |span: &Range<usize>| self.buffer.range(span.start, span.len());
        let rshape = RouterShape {
            m: rows,
            hidden: shape.hidden,
            n_expert: experts,
            top_k: rank,
        };
        let logits = range(&spans.logits)?;
        cuda.router_logits_rows(
            stream,
            RouterLogitsCall {
                shape: rshape,
                x: input,
                w: router.w,
                logits,
            },
        )?;
        let picks = range(&spans.picks)?;
        cuda.router_sigmoid_select_rows(
            stream,
            RouterSigmoidCall {
                shape: rshape,
                bias: Some(RouterSigmoidBias::HostRounded {
                    values: bias,
                    floor: ROUTE_NORMALIZATION_FLOOR,
                    scale: router.scale,
                }),
                logits,
                ids: picks,
                weights: range(&layout.weights)?,
                status,
            },
        )?;
        if let Some(heat) = moe_heat {
            heat.observe_range(cuda, stream, layer as usize, true, rows, rank, picks)?;
        }
        let guarded = range(&spans.guarded)?;
        let ids = cuda.gemm_q_build_ids(
            stream,
            GemmQBuildIdsCall {
                shape: GemmQIdsShape {
                    n_experts: experts,
                    m: rows,
                    top_k: rank,
                },
                ids: picks,
                ids_g: guarded,
                ids_src1: range(&layout.inverse_ids)?,
                ids_dst: range(&spans.ids_dst)?,
                expert_bounds: range(&spans.bounds)?,
                status: Some(status),
            },
        )?;
        let gate = range(&layout.gate)?;
        self.project_device_stage(cuda, stream, projections, &ids, 0, (input, gate))?;
        let middle = range(&layout.middle)?;
        cuda.row_clipped_expert(
            stream,
            ClippedExpertCall {
                x: gate,
                scales: gate_scales,
                expert_ids: Some((guarded, experts)),
                out: middle,
                flag: status,
                shape: RowShape {
                    rows: slots,
                    columns: shape.middle,
                },
                caps: projections.caps,
            },
        )?;
        let down = range(&layout.down)?;
        self.project_device_stage(cuda, stream, projections, &ids, 1, (middle, down))?;
        cuda.row_indexed_rank_sum(
            stream,
            IndexedRankSumCall {
                x: down,
                inverse_ids: None,
                scales: down_scales,
                expert_ids: Some((guarded, experts)),
                weights: range(&layout.weights)?,
                out,
                flag: status,
                shape: RowShape {
                    rows,
                    columns: shape.hidden,
                },
                rank,
            },
        )
    }

    /// Single-stream deferred-status twin of [`Self::route_and_execute_device_only`]: reads
    /// pre-resolved `[bias, gate_scales, down_scales]` directly from `bias_scales` on device,
    /// combines any fault via bitwise OR into `status`, and performs zero host uploads or stream synchronizations.
    #[allow(clippy::too_many_arguments)]
    fn route_and_execute_device_only_deferred(
        &self,
        cuda: &CudaContext,
        stream: &DeviceStream,
        projections: &Projections<'_>,
        layer: u32,
        router: &Router<'_>,
        (input, destination): (DeviceRange<'_>, DeviceRange<'_>),
        bias_scales: DeviceRange<'_>,
        status: DeviceRange<'_>,
        moe_heat: Option<&StepMoeHeat>,
    ) -> Result<(), EngError> {
        let shape = projections.geometry;
        let rows = input.bytes() / (shape.hidden * size_of::<f32>());
        let layout = Layout::for_input(rows, shape, true)
            .ok_or_else(|| bad("expert prefill arena overflows"))?;
        let spans = layout
            .route
            .as_ref()
            .ok_or_else(|| bad("expert prefill arena has no routing scratch"))?;
        let ebytes = shape.routed_experts * size_of::<f32>();
        let bias = bias_scales.slice(0, ebytes)?;
        let gate_scales = bias_scales.slice(ebytes, ebytes)?;
        let down_scales = bias_scales.slice(2 * ebytes, ebytes)?;
        self.enqueue_device_only_stages(
            cuda,
            stream,
            projections,
            layer,
            &layout,
            spans,
            rows,
            router,
            (bias, gate_scales, down_scales, status),
            (input, destination),
            moe_heat,
        )
    }

    /// Routes and runs both grouped expert stages completely on the device with no mid-visit
    /// host sync, no D2H/CPU/H2D round-trip, and no `row_gather` copy.
    fn route_and_execute_device_only(
        &mut self,
        cuda: &CudaContext,
        projections: &Projections<'_>,
        layer: u32,
        router: &Router<'_>,
        (input, destination): (DeviceRange<'_>, Option<DeviceRange<'_>>),
        moe_heat: Option<&StepMoeHeat>,
    ) -> Result<Vec<Vec<f32>>, EngError> {
        let shape = projections.geometry;
        let rows = input.bytes() / (shape.hidden * size_of::<f32>());
        let layout = Layout::for_input(rows, shape, true)
            .ok_or_else(|| bad("expert prefill arena overflows"))?;
        let spans = layout
            .route
            .as_ref()
            .ok_or_else(|| bad("expert prefill arena has no routing scratch"))?;
        let experts = shape.routed_experts;
        let mut sent: Vec<[u8; 4]> = Vec::with_capacity(3 * experts + 1);
        sent.extend(router.bias.iter().map(|b| b.to_ne_bytes()));
        for stage in 0..2 {
            for expert in 0..experts {
                let id = ExpertId {
                    layer,
                    expert: expert as u32,
                };
                let scale =
                    projections.matrices.get(&id).ok_or_else(|| {
                        bad("missing expert scale for device-only expert prefill")
                    })?[stage]
                        .scale;
                sent.push(scale.to_ne_bytes());
            }
        }
        sent.push([0; 4]);
        self.host.write(spans.bias.start, sent.as_flattened())?;
        let queued = (|| -> Result<(), EngError> {
            let uploaded = self
                .buffer
                .range(spans.bias.start, spans.status.end - spans.bias.start)?;
            cuda.copy_from_pinned(&self.stream, &mut self.host, spans.bias.start, uploaded)?;
            let range = |span: &Range<usize>| self.buffer.range(span.start, span.len());
            let status = range(&spans.status)?;
            let out = match destination {
                Some(out) => out,
                None => range(&layout.output)?,
            };
            self.enqueue_device_only_stages(
                cuda,
                &self.stream,
                projections,
                layer,
                &layout,
                spans,
                rows,
                router,
                (
                    range(&spans.bias)?,
                    range(&spans.gate_scales)?,
                    range(&spans.down_scales)?,
                    status,
                ),
                (input, out),
                moe_heat,
            )?;
            cuda.copy_to_pinned(&self.stream, status, &mut self.host, spans.status.start)?;
            if destination.is_none() {
                cuda.copy_to_pinned(
                    &self.stream,
                    range(&layout.output)?,
                    &mut self.host,
                    layout.output.start,
                )?;
            }
            Ok(())
        })();
        self.host.synchronize_after_enqueue(&self.stream, queued)?;
        let mut status = [0u8; 4];
        self.host.read(spans.status.start, &mut status)?;
        if u32::from_ne_bytes(status) != 0 {
            return Err(bad(
                "CUDA device-only expert prefill met a nonfinite value or invalid route",
            ));
        }
        if destination.is_some() {
            return Ok(Vec::new());
        }
        let mut out = vec![[0; 4]; layout.output.len() / 4];
        self.host
            .read(layout.output.start, out.as_flattened_mut())?;
        Ok(out
            .chunks_exact(shape.hidden)
            .map(|row| row.iter().copied().map(f32::from_ne_bytes).collect())
            .collect())
    }

    fn execute(
        &mut self,
        cuda: &CudaContext,
        projections: &Projections<'_>,
        plan: &RoutedWindow,
        operands: (Option<DeviceRange<'_>>, Option<DeviceRange<'_>>),
    ) -> Result<(Vec<Vec<f32>>, [DenseGemvGroupCounts; 2]), EngError> {
        let l = &plan.layout;
        let upload = self.buffer.range(0, size_of_val(plan.upload.as_slice()))?;
        self.host.write(0, plan.upload.as_flattened())?;
        cuda.copy_from_pinned(&self.stream, &mut self.host, 0, upload)?;
        let result = self
            .enqueue(cuda, projections, plan, operands)
            .and_then(|counts| {
                // With a device destination, only status crosses the host boundary.
                let flag = self.buffer.range(l.flag.start, l.flag.len())?;
                cuda.copy_to_pinned(&self.stream, flag, &mut self.host, l.flag.start)?;
                if operands.1.is_none() {
                    let output = self.buffer.range(l.output.start, l.output.len())?;
                    cuda.copy_to_pinned(&self.stream, output, &mut self.host, l.output.start)?;
                }
                Ok(counts)
            });
        // A launch can be refused after the upload has been queued.
        let waited = self.host.synchronize(&self.stream);
        let counts = result?;
        waited?;
        let mut flag = [0; 4];
        self.host.read(l.flag.start, &mut flag)?;
        if u32::from_ne_bytes(flag) != 0 {
            return Err(bad(
                "CUDA expert prefill produced a nonfinite output or invalid route",
            ));
        }
        if operands.1.is_some() {
            return Ok((Vec::new(), counts));
        }
        let mut out = vec![[0; 4]; l.output.len() / 4];
        self.host.read(l.output.start, out.as_flattened_mut())?;
        let rows = out
            .chunks_exact(projections.geometry.hidden)
            .map(|row| row.iter().copied().map(f32::from_ne_bytes).collect())
            .collect();
        Ok((rows, counts))
    }

    fn enqueue(
        &self,
        cuda: &CudaContext,
        projections: &Projections<'_>,
        plan: &RoutedWindow,
        (retained, output): (Option<DeviceRange<'_>>, Option<DeviceRange<'_>>),
    ) -> Result<[DenseGemvGroupCounts; 2], EngError> {
        let l = &plan.layout;
        let shape = projections.geometry;
        let count = plan.rows * shape.rank;
        let range = |span: &Range<usize>| self.buffer.range(span.start, span.len());
        let flag = range(&l.flag)?;
        cuda.row_gather(
            &self.stream,
            RowGatherCall {
                x: match retained {
                    Some(input) => input,
                    None => range(&l.input)?,
                },
                indices: range(&l.row_ids)?,
                out: range(&l.gathered)?,
                flag,
                shape: RowShape {
                    rows: count,
                    columns: shape.hidden,
                },
                source_rows: plan.rows,
            },
        )?;
        let gate = self.project(cuda, projections, plan, 0)?;
        cuda.row_clipped_expert(
            &self.stream,
            ClippedExpertCall {
                x: range(&l.gate)?,
                scales: range(&l.gate_scales)?,
                expert_ids: None,
                out: range(&l.middle)?,
                flag,
                shape: RowShape {
                    rows: count,
                    columns: shape.middle,
                },
                caps: projections.caps,
            },
        )?;
        let down = self.project(cuda, projections, plan, 1)?;
        cuda.row_indexed_rank_sum(
            &self.stream,
            IndexedRankSumCall {
                x: range(&l.down)?,
                inverse_ids: Some(range(&l.inverse_ids)?),
                scales: range(&l.down_scales)?,
                expert_ids: None,
                weights: range(&l.weights)?,
                out: match output {
                    Some(range) => range,
                    None => range(&l.output)?,
                },
                flag,
                shape: RowShape {
                    rows: plan.rows,
                    columns: shape.hidden,
                },
                rank: shape.rank,
            },
        )?;
        Ok([gate, down])
    }

    /// One stage over every slot on grouped `gemm_q_mmid`: the compact input rows are quantized
    /// to universal Q8_1 columns, then each expert's columns run through its matrix into the
    /// compact output rows.
    fn project_gemm_q(
        &self,
        cuda: &CudaContext,
        projections: &Projections<'_>,
        plan: &RoutedWindow,
        weight: GroupedWeight<'_>,
        (x_span, y_span): (&Range<usize>, &Range<usize>),
    ) -> Result<(), EngError> {
        let missing = || bad("CUDA expert prefill gemm_q stage has no ids or scratch");
        let (host, spans, scratch) = (
            plan.grouped_ids.as_ref().ok_or_else(missing)?,
            plan.layout.grouped_ids.as_ref().ok_or_else(missing)?,
            self.gemm_q.as_ref().ok_or_else(missing)?,
        );
        let range = |span: &Range<usize>| self.buffer.range(span.start, span.len());
        let shape = GemmQIdsShape {
            n_experts: projections.geometry.tc_experts,
            m: plan.rows,
            top_k: projections.geometry.rank,
        };
        let ids = GemmQIds::wrap(
            shape,
            HostIds {
                ids_dst: &host.ids_dst,
                expert_bounds: &host.bounds,
            },
            (0, shape.total_cols()),
            GemmQIdsOut {
                ids_src1: range(&spans.ids_src1)?,
                ids_dst: range(&spans.ids_dst)?,
                expert_bounds: range(&spans.bounds)?,
            },
        )?;
        let q8 = scratch
            .buffer
            .range(0, gemm_q_grouped_act_bytes(weight.k, shape.total_cols())?)?;
        cuda.gemm_q_quantize_gather(
            &self.stream,
            &ids,
            GemmQQuantizeGatherCall {
                k: weight.k,
                row_stride: weight.k,
                x_div: 1,
                src_rows: shape.total_cols(),
                x: range(x_span)?,
                y: q8,
            },
        )?;
        cuda.gemm_q_mmid(
            &self.stream,
            &ids,
            GemmQMmidCall {
                ty: weight.ty,
                k: weight.k,
                n: weight.n,
                expert_stride: weight.stride_bytes,
                ld: weight.n,
                col_off: 0,
                w: weight.base,
                y: q8,
                dst: range(y_span)?,
                y_scale: None,
            },
        )
    }

    fn project(
        &self,
        cuda: &CudaContext,
        projections: &Projections<'_>,
        plan: &RoutedWindow,
        stage: usize,
    ) -> Result<DenseGemvGroupCounts, EngError> {
        let l = &plan.layout;
        let pair = [(&l.gathered, &l.gate), (&l.middle, &l.down)][stage];
        let (x_span, y_span) = pair;
        if let Some(weight) = projections.tc_weights[stage] {
            self.project_gemm_q(cuda, projections, plan, weight, pair)?;
            return Ok(DenseGemvGroupCounts::default());
        }
        let minimum = projections.min_wmma_rows[stage];
        let selection = plan.grouped[stage].as_ref();
        if let (Some(selection), Some(weight)) = (selection, projections.grouped_weights[stage]) {
            let range = |span: &Range<usize>| self.buffer.range(span.start, span.len());
            cuda.gemm_dq_sparse_rows(
                &self.stream,
                SparseDqCall {
                    weight,
                    plan: selection,
                    metadata: range(&l.grouped[stage])?,
                    x: range(x_span)?,
                    y: range(y_span)?,
                },
            )?;
        }
        let calls = plan
            .groups
            .iter()
            .filter(|(id, _)| selection.is_none_or(|plan| !plan.includes(id.expert as usize)))
            .map(|(id, slots)| {
                let matrix = &projections.matrices[id][stage];
                let [rows, cols] = matrix.shape;
                let span = |range: &Range<usize>, width| -> Result<DeviceRange<'_>, EngError> {
                    self.buffer.range(
                        range.start + slots.start * width * 4,
                        slots.len() * width * 4,
                    )
                };
                Ok(DenseGemvCall {
                    w: matrix.data,
                    x: span(x_span, cols)?,
                    y: span(y_span, rows)?,
                    shape: DenseGemvShape::packed(slots.len(), rows, cols),
                    dtype: projections.dtypes[stage],
                })
            })
            .collect::<Result<Vec<_>, EngError>>()?;
        if Switch::PrefillWeightPanels.on() {
            // Down is unwritten during gate; gate is dead after row_clipped_expert.
            // Both stages and all users of these spans are ordered on self.stream.
            let dead = if stage == 0 { &l.down } else { &l.gate };
            let pad = (16 - dead.start % 16) % 16;
            if dead.len() > pad {
                let tmp = self.buffer.range(dead.start + pad, dead.len() - pad)?;
                return cuda.dense_gemv_group_with_panels(
                    &self.stream,
                    &calls,
                    minimum,
                    projections.exact_tile,
                    tmp,
                );
            }
        }
        cuda.dense_gemv_group_with_tiles(&self.stream, &calls, minimum, projections.exact_tile)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grouped_gemm_q_ids_map_every_compact_slot_to_itself_within_expert_bounds() {
        let shape = Geometry {
            hidden: 256,
            middle: 128,
            rank: 2,
            grouped_experts: 4,
            routed_experts: 0,
            tc_experts: 4,
        };
        let layout = Layout::new(3, shape).unwrap();
        let spans = layout.grouped_ids.as_ref().unwrap();
        assert_eq!(spans.ids_dst.len() / 4, 6);
        assert!(spans.bounds.end <= layout.flag.start);
        let id = |expert| ExpertId { layer: 7, expert };
        let groups = [(id(0), 0..2), (id(2), 2..5), (id(3), 5..6)];
        let mut upload = vec![[0xff; 4]; layout.flag.end / 4];
        let host = pack_grouped_ids(4, &layout, &groups, &mut upload)
            .unwrap()
            .unwrap();
        assert_eq!(host.bounds, [0, 2, 2, 5, 6]);
        assert_eq!(host.ids_dst, [0, 1, 2, 3, 4, 5]);
        let words = |span: &Range<usize>, n: usize| -> Vec<i32> {
            upload[span.start / 4..span.start / 4 + n]
                .iter()
                .map(|w| i32::from_ne_bytes(*w))
                .collect()
        };
        assert_eq!(words(&spans.ids_dst, 6), host.ids_dst);
        assert_eq!(words(&spans.ids_src1, 6), host.ids_dst);
        assert_eq!(words(&spans.bounds, 5), host.bounds);
        let short = [(id(0), 0..2), (id(2), 2..5)];
        assert!(pack_grouped_ids(4, &layout, &short, &mut upload).is_err());
        let outside = [(id(0), 0..2), (id(4), 2..6)];
        assert!(pack_grouped_ids(4, &layout, &outside, &mut upload).is_err());
        let plain = Layout::new(
            3,
            Geometry {
                tc_experts: 0,
                ..shape
            },
        )
        .unwrap();
        assert!(plain.grouped_ids.is_none());
        assert!(
            pack_grouped_ids(0, &plain, &groups, &mut upload)
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn retained_router_rows_remove_only_input_from_expert_upload() {
        let shape = Geometry {
            hidden: 2304,
            middle: 512,
            rank: 8,
            grouped_experts: 0,
            routed_experts: 0,
            tc_experts: 0,
        };
        for rows in [2, 8, 31, 512] {
            let original = Layout::new(rows, shape).unwrap();
            let retained = Layout::for_input(rows, shape, true).unwrap();
            let saved = rows * shape.hidden * size_of::<f32>();
            assert!(admits_router_input(rows, shape.hidden, saved));
            assert!(!admits_router_input(rows, shape.hidden, saved - 1));
            assert!(retained.input.is_empty());
            assert_eq!(retained.row_ids.start, 0);
            assert_eq!(retained.flag.end + saved, original.flag.end);
            assert_eq!(retained.down.end + saved, original.down.end);
        }
        assert!(!admits_router_input(usize::MAX, 2, 0));
    }

    #[test]
    fn tensor_core_only_expert_stacks_align_their_activation_planes() {
        // Q4_K and Q6_K stacks take the tensor-core stage without the dequantizing grouped one.
        for routed_experts in [0, 128] {
            let shape = Geometry {
                hidden: 2304,
                middle: 1152,
                rank: 8,
                grouped_experts: 0,
                routed_experts,
                tc_experts: 128,
            };
            for rows in [1, 2, 3, 7, 31, 255, 256, 511, 512] {
                let layout = Layout::new(rows, shape).unwrap();
                for plane in [
                    &layout.output,
                    &layout.gathered,
                    &layout.gate,
                    &layout.middle,
                ] {
                    assert_eq!(plane.start % 16, 0, "rows {rows}, routed {routed_experts}");
                }
            }
        }
    }

    #[test]
    fn device_prompt_arena_fits_width_by_workspace_and_launch_bounds() {
        let shape = Geometry {
            hidden: 2304,
            middle: 512,
            rank: 8,
            grouped_experts: 0,
            routed_experts: 0,
            tc_experts: 0,
        };
        let single = Layout::new(1, shape).unwrap();
        let plan = Layout::new(512, shape).unwrap();
        assert_eq!(plan.input.len(), 512 * 2304 * 4);
        assert_eq!(plan.gate.len(), 512 * 8 * 2 * 512 * 4);
        assert_eq!(plan.down.end, 512 * (single.down.end - 4) + 4);
        assert_eq!(Layout::fit(512, shape, plan.down.end), Some(512));
        assert_eq!(Layout::fit(512, shape, plan.down.end - 1), Some(511));
        assert_eq!(Layout::fit(512, shape, single.down.end), None);
        assert_eq!(
            Layout::fit(usize::MAX, shape, usize::MAX),
            Some(DenseGemvShape::MAX_ACTIVATION_ROWS / 8)
        );
    }

    #[test]
    fn grouped_expert_workspace_serves_plain_and_smaller_grouped_layouts() {
        let largest = Geometry {
            hidden: 2304,
            middle: 1152,
            rank: 8,
            grouped_experts: 128,
            routed_experts: 0,
            tc_experts: 0,
        };
        let plain = Geometry {
            grouped_experts: 0,
            ..largest
        };
        assert!(!plain.can_serve(largest));
        let routed = Geometry {
            routed_experts: 128,
            tc_experts: 128,
            ..plain
        };
        let both = largest.union(routed);
        assert!(both.can_serve(largest) && both.can_serve(routed) && both.can_serve(plain));
        assert_eq!(largest.union(Geometry { rank: 4, ..plain }).rank, 4);
        assert!(!largest.can_serve(Geometry { rank: 4, ..plain }));
        assert!(!largest.can_serve(Geometry {
            hidden: 1152,
            ..plain
        }));
        assert!(!largest.can_serve(Geometry {
            middle: 512,
            ..plain
        }));
        let capacity = Layout::new(511, largest).unwrap();
        for experts in [0, 1, 31, 127, 128] {
            let shape = Geometry {
                grouped_experts: experts,
                ..largest
            };
            assert!(largest.can_serve(shape));
            for n in [2, 29, 511] {
                for retained in [false, true] {
                    let layout = Layout::for_input(n, shape, retained).unwrap();
                    assert!(layout.output.end <= capacity.output.end);
                    assert!(layout.down.end <= capacity.down.end);
                }
            }
        }
    }

    #[test]
    fn grouped_expert_layout_accounts_for_metadata_and_vector_alignment() {
        let shape = Geometry {
            hidden: 2304,
            middle: 1152,
            rank: 8,
            grouped_experts: 128,
            routed_experts: 0,
            tc_experts: 0,
        };
        for rows in [2, 31, 511, 512] {
            let full = Layout::new(rows, shape).unwrap();
            let retained = Layout::for_input(rows, shape, true).unwrap();
            for l in [&full, &retained] {
                assert_eq!(l.grouped[0].start, l.down_scales.end);
                assert_eq!(l.grouped[0].end, l.grouped[1].start);
                assert!(l.grouped[1].end <= l.flag.start);
                assert_eq!(l.grouped[1].len(), (rows * 8 + 129) * 4);
                assert_eq!(l.gathered.start % 16, 0);
                assert_eq!(l.middle.start % 16, 0);
            }
            assert_eq!(Layout::fit(rows, shape, full.down.end), Some(rows));
            assert_ne!(Layout::fit(rows, shape, full.down.end - 1), Some(rows));
        }
    }

    #[test]
    fn device_prompt_routes_keep_original_rank_and_expert_scale() {
        let shape = Geometry {
            hidden: 2,
            middle: 2,
            rank: 2,
            grouped_experts: 0,
            routed_experts: 0,
            tc_experts: 0,
        };
        let input = [0.0; 2];
        let routes = [
            PrefillRoute {
                ids: &[2, 0],
                input: &input,
            },
            PrefillRoute {
                ids: &[1, 2],
                input: &input,
            },
        ];
        let layout = Layout::new(routes.len(), shape).unwrap();
        let groups = group_route_ids(5, RowRoutes::Host(&routes).ids());
        let ids: [&[usize]; 2] = [&[2, 0], &[1, 2]];
        let resident = RowRoutes::Resident(&ids);
        assert_eq!(group_route_ids(5, resident.ids()), groups);
        assert_eq!(resident.window(1..2).ids().next(), Some(ids[1]));
        let mut upload = vec![[0; 4]; layout.weights.end / 4];
        let batches = pack_routes(
            &mut upload,
            &layout,
            shape.rank,
            groups,
            |id| {
                let expert = id.expert as f32;
                [expert + 2.0, expert + 3.0]
            },
            |row, id| (10 * (row + 1) + id) as f32,
        )
        .unwrap();
        let slot = |bytes: &Range<usize>, i| upload[bytes.start / 4 + i];
        let ints = |span: &Range<usize>| {
            std::array::from_fn::<_, 4, _>(|i| i32::from_ne_bytes(slot(span, i)))
        };
        let floats = |span: &Range<usize>| {
            std::array::from_fn::<_, 4, _>(|i| f32::from_ne_bytes(slot(span, i)))
        };
        assert_eq!(
            batches
                .iter()
                .map(|(id, slots)| (id.expert, slots.clone()))
                .collect::<Vec<_>>(),
            [(0, 0..1), (1, 1..2), (2, 2..4)]
        );
        assert_eq!(ints(&layout.row_ids), [0, 1, 0, 1]);
        assert_eq!(ints(&layout.inverse_ids), [2, 0, 1, 3]);
        assert_eq!(floats(&layout.gate_scales), [2.0, 3.0, 4.0, 4.0]);
        assert_eq!(floats(&layout.down_scales), [3.0, 4.0, 5.0, 5.0]);
        assert_eq!(floats(&layout.weights), [12.0, 10.0, 21.0, 22.0]);
    }

    #[test]
    fn device_grouping_plans_the_rows_and_scales_of_the_host_route() {
        let rank = 3;
        let experts = 7;
        let shape = Geometry {
            hidden: 4,
            middle: 4,
            rank,
            grouped_experts: 0,
            routed_experts: experts,
            tc_experts: 0,
        };
        let mut seed = 12345u64;
        let mut next = |bound: usize| {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 33) as usize % bound
        };
        for rows in [2, 5, 17] {
            // Distinct experts per row, as the router picks them.
            let picks: Vec<Vec<usize>> = (0..rows)
                .map(|_| {
                    let mut row = Vec::new();
                    while row.len() < rank {
                        let expert = next(experts);
                        if !row.contains(&expert) {
                            row.push(expert);
                        }
                    }
                    row
                })
                .collect();
            let scales = |id: ExpertId| {
                let expert = id.expert as f32;
                Some([expert + 0.5, expert + 1.5])
            };
            let layout = Layout::for_input(rows, shape, true).unwrap();
            let mut host = vec![[0; 4]; layout.weights.end / 4];
            let ids: Vec<&[usize]> = picks.iter().map(Vec::as_slice).collect();
            let host_groups = pack_routes(
                &mut host,
                &layout,
                rank,
                group_route_ids(5, RowRoutes::Resident(&ids).ids()),
                |id| scales(id).unwrap(),
                |_, _| 1.0,
            )
            .unwrap();
            // The device's grouping: experts in order, rows in order within an expert.
            let mut bounds = vec![0];
            let mut columns = Vec::new();
            for expert in 0..experts {
                for (row, picked) in picks.iter().enumerate() {
                    if let Some(lane) = picked.iter().position(|&e| e == expert) {
                        columns.push((row * rank + lane) as i32);
                    }
                }
                bounds.push(columns.len() as i32);
            }
            let mut device = vec![[0; 4]; layout.flag.end / 4];
            let (groups, slots) =
                pack_device_grouping(&mut device, &layout, (5, rank), (&bounds, &columns), scales)
                    .unwrap();
            assert_eq!(groups, host_groups);
            assert_eq!(slots, picks.concat());
            for span in [&layout.row_ids, &layout.gate_scales, &layout.down_scales] {
                assert_eq!(
                    device[span.start / 4..span.end / 4],
                    host[span.start / 4..span.end / 4]
                );
            }
            // The device's inverse map is the host's inverse ids.
            let mut inverse = vec![0; rows * rank];
            for (column, &slot) in columns.iter().enumerate() {
                inverse[slot as usize] = column as i32;
            }
            let span = &layout.inverse_ids;
            let host_inverse: Vec<i32> = host[span.start / 4..span.end / 4]
                .iter()
                .map(|word| i32::from_ne_bytes(*word))
                .collect();
            assert_eq!(inverse, host_inverse);
        }
        let layout = Layout::for_input(2, shape, true).unwrap();
        let mut upload = vec![[0; 4]; layout.flag.end / 4];
        let scales = |_| Some([1.0, 1.0]);
        for (bounds, columns) in [
            (vec![0, 3, 2, 6, 6, 6, 6, 6], vec![0, 1, 2, 3, 4, 5]),
            (vec![0, 3, 3, 3, 3, 3, 3, 5], vec![0, 1, 2, 3, 4, 5]),
            (vec![0, 3, 3, 3, 3, 3, 3, 6], vec![0, 1, 2, 3, 4, 6]),
        ] {
            assert!(
                pack_device_grouping(&mut upload, &layout, (5, rank), (&bounds, &columns), scales)
                    .is_err()
            );
        }
    }

    #[test]
    fn device_only_route_spans_and_retained_planes_stay_aligned() {
        let shape = Geometry {
            hidden: 2304,
            middle: 1536,
            rank: 8,
            grouped_experts: 128,
            routed_experts: 128,
            tc_experts: 128,
        };
        let capacity = Layout::new(512, shape).expect("capacity layout");
        for rows in [2, 17, 512] {
            let layout = Layout::for_input(rows, shape, true).expect("retained layout");
            let spans = layout.route.as_ref().expect("route spans");
            assert_eq!(spans.gate_scales.start, spans.bias.end);
            assert_eq!(spans.down_scales.start, spans.gate_scales.end);
            assert_eq!(spans.status.start, spans.down_scales.end);
            assert_eq!(
                spans.status.end - spans.bias.start,
                (3 * shape.routed_experts + 1) * 4
            );
            assert!(layout.output.end <= capacity.output.end);
            for span in [
                &layout.output,
                &layout.gathered,
                &layout.gate,
                &layout.middle,
                &layout.down,
            ] {
                assert_eq!(span.start % 16, 0, "plane {span:?} misaligned");
            }
        }
    }

    #[test]
    fn layout_fit_accounts_for_gemm_q_scratch_bytes() {
        let shape = Geometry {
            hidden: 2304,
            middle: 1152,
            rank: 8,
            grouped_experts: 64,
            routed_experts: 64,
            tc_experts: 64,
        };
        let arena_only = Layout::new(512, shape).unwrap().down.end;
        let with_gemm_q = Layout::device_bytes(512, shape).unwrap();
        assert!(with_gemm_q > arena_only);
        assert_eq!(Layout::fit(512, shape, with_gemm_q), Some(512));
        assert!(Layout::fit(512, shape, arena_only).unwrap() < 512);
    }
}
