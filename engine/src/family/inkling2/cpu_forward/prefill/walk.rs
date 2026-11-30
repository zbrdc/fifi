//! Unified single-stream Inkling CUDA prefill driven by the shared `family::step::recipe::Walk`.
//!
//! Every prefill stage — chunk embedding gather (`step::tail::Tail`), depth-attention seeding,
//! pass mark/rewind and residual seal/add (`step::depth::Depth`), attention & MLP controllers,
//! relative attention, device-only grouped MoE routing (`DeferredRoute`), and output short
//! convolutions — runs on one CUDA stream (`ResidentAttention::stream()`) with zero cross-stream
//! `cudaEventRecord` / `cudaStreamWaitEvent` edges and zero per-visit MoE host syncs.

use std::cell::RefCell;

use super::super::{
    ATTENTION_ROLES, MIX_EPS,
    controller_batch::name_refs,
};
use super::device_visit::{CONSTANTS, banked_enabled, projection_rows};
use super::{
    Attention, CpuForward, EngError, GgufTextWeights, VisitState, bad, control_names,
    prefill_projection_batch_enabled, resident_mlp,
};
use crate::family::inkling2::{
    cuda_projection::{
        DEVICE_HEADROOM,
        gguf::{
            ControlledRows, DeferredRoute,
            attention::{
                ResidentAttention,
                prefill::{self, PrefillConv},
            },
        },
    },
    phase_profile::Work,
    recipe,
    switches::Switch,
};
use crate::family::project::cuda::CudaWeights;
use crate::family::step::{
    depth::{self as step_depth, Depth, DepthSite, Mix},
    recipe::{Layer, Model, Repeat, Site, Stage, Walk},
    rows::StepIo,
    scratch::{Core, OnDevice},
    state::{Slots, State},
    tail::Tail,
    walk::{self, Half},
};
use crate::kernels::cuda::{
    CudaContext, DeviceBuffer, DeviceRange, DeviceStream, PinnedBuf,
    resident::{
        depth_attention::{MAX_BLOCKS, MAX_STATES},
        embed::EMBED_MAX_TOKENS,
    },
};

const WORD: usize = size_of::<f32>();

/// Pre-resolved constant slab uploaded once per pooled [`UnifiedPrefill`]:
/// `[layers * 12 * width]` visit constants, `[width]` `embed_norm.weight`, and
/// `[layers * 3 * experts]` MoE `[router_bias, gate_scales, down_scales]` (~2.58 MiB total).
struct UnifiedConstants {
    buf: DeviceBuffer,
    host_bias: Vec<Vec<f32>>,
    layers: usize,
    width: usize,
    experts: usize,
}

impl UnifiedConstants {
    fn upload(
        forward: &CpuForward,
        weights: &GgufTextWeights,
        context: &CudaContext,
    ) -> Result<Self, EngError> {
        let width = forward.hidden();
        let layers = forward.spec.stored_layers();
        let experts = forward.spec.n_routed_experts as usize;
        let visit_words = layers * CONSTANTS * width;
        let embed_norm_off = visit_words;
        let moe_off = embed_norm_off + width;
        let total_words = moe_off + layers * 3 * experts;
        let mut words = vec![0.0f32; total_words];
        let mut host_bias = Vec::with_capacity(layers);
        let core = &forward.spec.core;
        for physical in 0..layers {
            let layer = format!("model.llm.layers.{physical}");
            let prefix = format!("{layer}.mlp");
            let local = forward.spec.local_layer_ids.binary_search(&physical).is_ok();
            let banked = core.num_passes > 1 && (core.core_start..core.core_end).contains(&physical);
            forward.fill_visit_constants(
                &mut words[physical * CONSTANTS * width..][..CONSTANTS * width],
                physical,
                &layer,
                local,
                banked,
            )?;
            let bias = forward
                .weights
                .vec(&format!("{prefix}.gate.bias"), experts)?;
            let [gate_scales, down_scales] = weights.layer_expert_scales(&prefix, experts)?;
            let dst = &mut words[moe_off + physical * 3 * experts..][..3 * experts];
            dst[..experts].copy_from_slice(&bias);
            dst[experts..2 * experts].copy_from_slice(&gate_scales);
            dst[2 * experts..].copy_from_slice(&down_scales);
            host_bias.push(bias.into_owned());
        }
        let embed_norm = forward
            .weights
            .vec("model.llm.embed_norm.weight", width)?;
        words[embed_norm_off..][..width].copy_from_slice(&embed_norm);
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_ne_bytes()).collect();
        Ok(Self {
            buf: context.upload(&bytes)?,
            host_bias,
            layers,
            width,
            experts,
        })
    }

    fn visit_row(&self, physical: usize, index: usize) -> Result<DeviceRange<'_>, EngError> {
        let off = (physical * CONSTANTS + index) * self.width * WORD;
        self.buf.range(off, self.width * WORD)
    }

    fn embed_norm(&self) -> Result<DeviceRange<'_>, EngError> {
        let off = self.layers * CONSTANTS * self.width * WORD;
        self.buf.range(off, self.width * WORD)
    }

    fn moe_params(&self, physical: usize) -> Result<DeviceRange<'_>, EngError> {
        let off = ((self.layers * CONSTANTS + 1) * self.width + physical * 3 * self.experts) * WORD;
        self.buf.range(off, 3 * self.experts * WORD)
    }
}

/// Banked attention-controller pairs and gate health receipt buffers.
struct UnifiedControls {
    pairs: DeviceBuffer,
    health: DeviceBuffer,
    health_pinned: RefCell<PinnedBuf>,
}

/// Pooled single-stream Inkling CUDA prefill workspace driven by [`Walk`].
pub(super) struct UnifiedPrefill {
    layers: Vec<Layer>,
    blocks: Vec<usize>,
    planes: Vec<usize>,
    layout: Vec<recipe::Visit>,
    core: Core,
    state: State,
    empty_weights: CudaWeights,
    depth: DeviceBuffer,
    bank: Option<DeviceBuffer>,
    prelude: Option<DeviceBuffer>,
    health: DeviceBuffer,
    dummy_input: DeviceBuffer,
    inputs: DeviceBuffer,
    mlp: DeviceBuffer,
    controls: Option<UnifiedControls>,
    constants: UnifiedConstants,
    expert_status: DeviceBuffer,
    tail: Tail,
    cap_rows: usize,
    capacity: usize,
    width: usize,
    visits: usize,
}

impl UnifiedPrefill {
    fn can_fit(&self, rows: usize, width: usize, capacity: usize, visits: usize) -> bool {
        self.cap_rows >= rows
            && self.width == width
            && self.capacity == capacity
            && self.visits == visits
            && self.tail.chunk_capacity() >= rows
    }

    fn allocate(
        forward: &CpuForward,
        weights: &GgufTextWeights,
        context: &CudaContext,
        rows: usize,
        capacity: usize,
    ) -> Result<Option<Self>, EngError> {
        let width = forward.hidden();
        let vocab = forward.spec.vocab_size as usize;
        if weights.resident_embedding_bytes(width, vocab)?.is_none() {
            return Ok(None);
        }
        let had_embed = forward.has_shared_embedding();
        let embed = match forward.shared_embedding(context) {
            Ok(Some(embed)) => embed,
            Ok(None) | Err(EngError::MemoryPlan(_)) => return Ok(None),
            Err(error) => return Err(error),
        };
        let opened = (|| -> Result<Self, EngError> {
            let layers = recipe::layers(&forward.spec);
            if layers.len() != forward.visits.len() {
                return Err(bad("the Inkling recipe and visits differ in length"));
            }
            let layout = recipe::token_layout(&layers);
            let has_repeat = layers
                .iter()
                .any(|l| matches!(l.site, Site::DepthAttention { repeat: Repeat::Mark, .. }));
            let has_banked = layout.iter().any(|v| v.3.is_some());
            let plane_count = 1 + usize::from(has_banked);
            let blocks = step_depth::blocks(&layers);
            let planes = step_depth::planes(&layers, plane_count);
            let visits = layers.len();
            let device = OnDevice(context);
            let stride_bytes = (1 + capacity) * width * WORD;
            let state_bytes = rows * stride_bytes;
            // Allocate every device buffer before launching any async work so an OOM declines
            // cleanly with zero stream side effects.
            let core = Core::new_depth_only(&device, rows, width)?;
            let state = State::new(
                &device,
                Slots {
                    delta: 0,
                    ring: 0,
                    record: 0,
                    attend: 0,
                    plane: 0,
                    rows: 0,
                },
            )?;
            let empty_weights = CudaWeights::from_weights(Vec::new())?;
            let depth = context.allocate(state_bytes)?;
            let bank = has_banked
                .then(|| context.allocate(state_bytes))
                .transpose()?;
            let prelude = has_repeat
                .then(|| context.allocate(state_bytes))
                .transpose()?;
            let health = context.allocate(WORD)?;
            let dummy_input = context.allocate(WORD)?;
            let inputs = context.allocate(rows * 3 * width * WORD)?;
            let mlp = context.allocate(rows * width * WORD)?;
            let controls = if has_banked {
                let need_pairs = 3 * rows * 2 * width * WORD;
                let need_health = 3 * rows * 2 * WORD;
                Some(UnifiedControls {
                    pairs: context.allocate(need_pairs)?,
                    health: context.allocate(need_health)?,
                    health_pinned: RefCell::new(context.pinned_buf(need_health)?),
                })
            } else {
                None
            };
            let constants = UnifiedConstants::upload(forward, weights, context)?;
            let expert_status = context.allocate(visits.max(1) * WORD)?;
            let tail = Tail::from_shared_chunks(context, embed, vocab, rows)?;
            if (context.memory_info()?.free as u64) < DEVICE_HEADROOM {
                return Err(EngError::MemoryPlan(
                    "unified prefill workspace leaves insufficient GPU headroom".into(),
                ));
            }
            Ok(Self {
                layers,
                blocks,
                planes,
                layout,
                core,
                state,
                empty_weights,
                depth,
                bank,
                prelude,
                health,
                dummy_input,
                inputs,
                mlp,
                controls,
                constants,
                expert_status,
                tail,
                cap_rows: rows,
                capacity,
                width,
                visits,
            })
        })();
        match opened {
            Ok(ws) => Ok(Some(ws)),
            Err(EngError::MemoryPlan(_)) => {
                if !had_embed {
                    forward.release_unshared_embedding();
                }
                Ok(None)
            }
            Err(error) => {
                if !had_embed {
                    forward.release_unshared_embedding();
                }
                Err(error)
            }
        }
    }

    fn depth_site_view(&self) -> Depth<'_> {
        Depth {
            width: self.width,
            capacity: self.capacity,
            eps: MIX_EPS,
            states: &self.depth,
            bank: self.bank.as_ref(),
            mark: self.prelude.as_ref(),
            health: &self.health,
        }
    }
}

/// Optional test-only observer passed to the unified walk to capture chunk-end depth states
/// or inject a cancellation fault at `(visit, half, stage)`.
#[cfg(test)]
pub(super) struct WalkObserver {
    pub(super) end_streams: Option<Vec<super::super::Stream>>,
    pub(super) fail_at: Option<(usize, Half, Stage)>,
}

struct PendingVisit {
    attn_conv: Option<PrefillConv>,
    mlp_conv: Option<PrefillConv>,
    banked_attn_health: bool,
    banked_mlp_health: bool,
}

impl PendingVisit {
    fn empty() -> Self {
        Self {
            attn_conv: None,
            mlp_conv: None,
            banked_attn_health: false,
            banked_mlp_health: false,
        }
    }
}

/// Drains the unified stream on early error unwind before stack-local [`PrefillConv`] buffers
/// drop. Disarmed once ownership moves into `PendingVisit`.
struct StreamDrain<'a> {
    stream: &'a DeviceStream,
    armed: bool,
}

impl<'a> StreamDrain<'a> {
    fn new(stream: &'a DeviceStream) -> Self {
        Self {
            stream,
            armed: true,
        }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for StreamDrain<'_> {
    fn drop(&mut self) {
        if self.armed {
            let _ = self.stream.synchronize();
        }
    }
}

/// Single-stream [`Model`] implementation for Inkling multi-row prefill over [`Walk`].
struct PrefillStep<'a> {
    f: &'a CpuForward,
    weights: &'a GgufTextWeights,
    ctx: &'a CudaContext,
    attention: &'a ResidentAttention,
    ws: &'a UnifiedPrefill,
    tokens: &'a [u32],
    states: RefCell<&'a mut [VisitState]>,
    resident_mlp: RefCell<&'a mut resident_mlp::Workspace>,
    pending: RefCell<PendingVisit>,
    #[cfg(test)]
    observer: Option<RefCell<&'a mut WalkObserver>>,
}

impl PrefillStep<'_> {
    fn stream(&self) -> &DeviceStream {
        self.attention.stream()
    }

    /// Drains the unified stream and clears every pending pinned transfer before local buffers
    /// (such as any in-flight [`PrefillConv`]) are dropped on error.
    fn drain_on_error(&self) {
        let stream = self.stream();
        let _ = stream.synchronize();
        if let Some(controls) = &self.ws.controls {
            let _ = controls.health_pinned.borrow_mut().complete(stream);
        }
        self.resident_mlp.borrow_mut().complete_on(stream);
        // Drop any held PrefillConv buffers only after the stream is idle.
        let mut pending = self.pending.borrow_mut();
        pending.attn_conv = None;
        pending.mlp_conv = None;
        pending.banked_attn_health = false;
        pending.banked_mlp_health = false;
    }

    fn verify_banked_attn_health(&self, rows: usize) -> Result<(), EngError> {
        let Some(controls) = &self.ws.controls else {
            return Err(bad("unified walk missing attention controller health buffer"));
        };
        let mut pinned = controls.health_pinned.borrow_mut();
        pinned.complete(self.stream())?;
        let mut words = vec![0.0f32; 3 * rows * 2];
        pinned.read_f32(0, &mut words)?;
        if words.iter().any(|&w| w != 0.0) {
            return Err(bad("non-finite Inkling device controller gate"));
        }
        Ok(())
    }

    fn check_chunk_statuses(&self) -> Result<(), EngError> {
        let stream = self.stream();
        let mut health_word = [0u8; WORD];
        self.ws.health.read_at(stream, 0, &mut health_word)?;
        if f32::from_ne_bytes(health_word).to_bits() != 0 {
            return Err(bad("non-finite Inkling unified walk depth stream"));
        }
        let mut status_bytes = vec![0u8; self.ws.visits * WORD];
        self.ws
            .expert_status
            .read_at(stream, 0, &mut status_bytes)?;
        for (visit, chunk) in status_bytes.as_chunks::<WORD>().0.iter().enumerate() {
            if u32::from_ne_bytes(*chunk) != 0 {
                return Err(bad(format!(
                    "CUDA device-only expert prefill met a nonfinite value or invalid route on visit {visit}"
                )));
            }
        }
        Ok(())
    }
}

impl Model for PrefillStep<'_> {
    fn family(&self) -> &'static str {
        "inkling2"
    }

    fn layers(&self) -> &[Layer] {
        &self.ws.layers
    }

    fn io(&self, exact: bool) -> StepIo<'_> {
        StepIo {
            family: "inkling2",
            ctx: self.ctx,
            stream: self.stream(),
            weights: &self.ws.empty_weights,
            derived: None,
            product_q8: &self.ws.core.read_q8,
            fixup: &self.ws.core.fixup,
            exact,
        }
    }

    fn core(&self) -> &Core {
        &self.ws.core
    }

    fn state(&self) -> &State {
        &self.ws.state
    }

    fn hidden(&self) -> usize {
        self.ws.width
    }

    fn eps(&self) -> f32 {
        self.f.math.rms_norm_eps
    }

    fn depth_site(&self) -> Result<DepthSite<'_>, EngError> {
        Ok(DepthSite {
            depth: self.ws.depth_site_view(),
            blocks: &self.ws.blocks,
            planes: &self.ws.planes,
            input: &self.ws.dummy_input,
        })
    }

    fn depth_custom_read(&self, _visit: usize, _half: Half, _n: usize) -> bool {
        true
    }

    fn begin(&self, n: usize) -> Result<(), EngError> {
        let stream = self.stream();
        let width = self.ws.width;
        let stride = (1 + self.ws.capacity) * width * WORD;
        self.ws.depth.zero_at(stream, 0, n * stride)?;
        self.ws.health.zero_at(stream, 0, WORD)?;
        self.ws
            .expert_status
            .zero_at(stream, 0, self.ws.visits * WORD)?;
        let raw_rows = self.ws.mlp.range(0, n * width * WORD)?;
        self.ws
            .tail
            .gather_chunk_rows(self.ctx, stream, self.tokens, width, raw_rows)?;
        let embed_norm = self.ws.constants.embed_norm()?;
        self.ws.depth_site_view().seed_rows(
            self.ctx,
            stream,
            raw_rows,
            Some((embed_norm, self.f.math.rms_norm_eps)),
            0,
            n,
        )
    }

    fn relative(&self, visit: usize, slot: usize, n: usize, _p0: usize) -> Result<(), EngError> {
        let v = self.f.visits[visit];
        let physical = v.weight_layer;
        let layer = format!("model.llm.layers.{physical}");
        let width = self.ws.width;
        let plane = self.ws.planes[visit];
        let blocks = self.ws.blocks[visit];
        let bank = self.ws.layout[visit].3;
        let local = v.attention == Attention::Local;
        let eps = self.f.math.rms_norm_eps;
        let stream = self.stream();
        let depth = self.ws.depth_site_view();
        let bridge = self
            .f
            .prefill_bridge(&layer, v, true)?
            .ok_or_else(|| bad("unified walk lost prefill attention bridge"))?;
        let mut states = self.states.borrow_mut();
        let mut attn_conv = bridge
            .admit_conv_external(self.f, &states[slot], n)?
            .ok_or_else(|| EngError::MemoryPlan("unified walk attention conv out of memory".into()))?;
        let mut conv_guard = StreamDrain::new(stream);
        let keep = bridge.keep();
        if let Some((bank_blocks, first_block)) = bank {
            let controls = self
                .ws
                .controls
                .as_ref()
                .ok_or_else(|| bad("unified walk missing banked controller scratch"))?;
            let control_span = self.f.phase_span(Work::Controller);
            let prepare_span = self.f.phase_span(Work::AttentionControlPrepare);
            let pair_words = 2 * width;
            let plane_words = n * pair_words;
            let mixed = |role: usize, side: usize| {
                let at = (role * plane_words + side * width) * WORD;
                controls
                    .pairs
                    .range(at, ((n - 1) * pair_words + width) * WORD)
            };
            for role in 0..3 {
                let source = if local { 0 } else { role };
                depth.mix(
                    self.ctx,
                    stream,
                    Mix {
                        query: (physical > 0)
                            .then(|| self.ws.constants.visit_row(physical, source))
                            .transpose()?,
                        norm: None,
                        first_block: 0,
                        out: mixed(role, 0)?,
                        stride: pair_words,
                    },
                    (plane, blocks),
                    n,
                )?;
                depth.mix(
                    self.ctx,
                    stream,
                    Mix {
                        query: Some(self.ws.constants.visit_row(physical, 8 + role)?),
                        norm: None,
                        first_block,
                        out: mixed(role, 1)?,
                        stride: pair_words,
                    },
                    (plane ^ 1, bank_blocks),
                    n,
                )?;
            }
            drop(prepare_span);
            let gamma = |role: usize| {
                self.ws
                    .constants
                    .visit_row(physical, 3 + if local { 0 } else { role })
            };
            let control = ControlledRows {
                pairs: controls.pairs.range(0, 3 * plane_words * WORD)?,
                gammas: [gamma(0)?, gamma(1)?, gamma(2)?],
                health: controls.health.range(0, 3 * n * 2 * WORD)?,
                rows: n,
                hidden: width,
                gate_eps: MIX_EPS,
            };
            let names = ATTENTION_ROLES.map(|(role, _)| control_names(&layer, role));
            let shape = [self.f.spec.core.gate_rank as usize, width];
            let controllers = self
                .weights
                .attention_controllers(name_refs(&names), shape, n)?
                .ok_or_else(|| bad("unified walk lost banked attention controllers"))?;
            let ran = self.f.attention_requests(&layer, v.attention, |calls| {
                controllers.grouped_chained_device_tiles_on(
                    stream,
                    &control,
                    calls,
                    (eps, keep),
                    |host, range| {
                        let range =
                            range.ok_or_else(|| bad("missing resident Inkling query tile"))?;
                        bridge.consume_into(
                            self.f,
                            &mut states[slot],
                            host,
                            range,
                            &mut attn_conv,
                            &self.ws.core.mix_out,
                        )
                    },
                )
            })?;
            drop(control_span);
            if !ran {
                return Err(bad("unified walk banked attention controller declined mid-chunk"));
            }
            let health_range = controls.health.range(0, 3 * n * 2 * WORD)?;
            let mut pinned = controls.health_pinned.borrow_mut();
            self.ctx
                .copy_to_pinned(stream, health_range, &mut pinned, 0)?;
            let mut pending = self.pending.borrow_mut();
            conv_guard.disarm();
            pending.attn_conv = Some(attn_conv);
            pending.banked_attn_health = true;
            return Ok(());
        }

        let row_words = 3 * width;
        for role in 0..3 {
            let source = if local { 0 } else { role };
            depth.mix(
                self.ctx,
                stream,
                Mix {
                    query: (physical > 0)
                        .then(|| self.ws.constants.visit_row(physical, source))
                        .transpose()?,
                    norm: Some((self.ws.constants.visit_row(physical, 3 + source)?, eps)),
                    first_block: 0,
                    out: self
                        .ws
                        .inputs
                        .range(role * width * WORD, ((n - 1) * row_words + width) * WORD)?,
                    stride: row_words,
                },
                (plane, blocks),
                n,
            )?;
        }
        let widths = [width; 3];
        let projector = self
            .f
            .attention_requests(&layer, v.attention, |calls| {
                self.weights.prefill_projection(widths, calls)
            })?
            .ok_or_else(|| bad("unified walk lost unbanked attention projector"))?;
        let projected = projector.capacity_for(widths, keep)?;
        if bridge.tile_capacity().min(projected) < 2 {
            return Err(bad("unified walk attention tile capacity under 2"));
        }
        let mut first = 0;
        while first < n {
            let count = projection_rows(
                n - first,
                projected,
                Switch::PrefillTensorCoreProjections.on(),
            );
            let x = self
                .ws
                .inputs
                .range(first * row_words * WORD, count * row_words * WORD)?;
            let (host, side) = projector.tile_device_on(stream, x, (count, widths), keep)?;
            bridge.consume_into(
                self.f,
                &mut states[slot],
                host,
                side,
                &mut attn_conv,
                &self.ws.core.mix_out,
            )?;
            first += count;
        }
        let mut pending = self.pending.borrow_mut();
        conv_guard.disarm();
        pending.attn_conv = Some(attn_conv);
        pending.banked_attn_health = false;
        Ok(())
    }

    fn stacked_routed(&self, visit: usize, n: usize, _p0: usize) -> Result<(), EngError> {
        let v = self.f.visits[visit];
        let slot = v.state_slot;
        let physical = v.weight_layer;
        let layer = format!("model.llm.layers.{physical}");
        let prefix = format!("{layer}.mlp");
        let width = self.ws.width;
        let plane = self.ws.planes[visit];
        let seal = physical.is_multiple_of(self.f.spec.n_layers_per_attn_res_block);
        let blocks = self.ws.blocks[visit] + usize::from(seal);
        let bank = self.ws.layout[visit].3;
        let eps = self.f.math.rms_norm_eps;
        let stream = self.stream();
        let depth = self.ws.depth_site_view();
        let mut mlp_conv = {
            let states = self.states.borrow();
            self.f
                .admit_prompt_mlp_conv_external(&states[slot], &layer, n)?
                .ok_or_else(|| {
                    EngError::MemoryPlan("unified walk expert conv out of memory".into())
                })?
        };
        let mut conv_guard = StreamDrain::new(stream);
        let destination = mlp_conv.expert_destination()?;
        let deferred = DeferredRoute {
            stream,
            bias_scales: self.ws.constants.moe_params(physical)?,
            status: self.ws.expert_status.range(visit * WORD, WORD)?,
        };
        if let Some((bank_blocks, first_block)) = bank {
            let mut resident_mlp = self.resident_mlp.borrow_mut();
            let mlp = resident_mlp
                .admit_prevalidated_device(
                    self.f,
                    self.weights,
                    (physical, &layer, &prefix),
                    n,
                    &self.ws.constants.host_bias[physical],
                )?
                .ok_or_else(|| bad("unified walk lost banked resident MLP"))?;
            let pair_words = 2 * width;
            mlp.execute_device_on(
                self.f,
                n,
                deferred,
                |[pairs, gamma]| {
                    let half = |side: usize| {
                        pairs.slice(
                            side * width * WORD,
                            ((n - 1) * pair_words + width) * WORD,
                        )
                    };
                    depth.mix(
                        self.ctx,
                        stream,
                        Mix {
                            query: Some(self.ws.constants.visit_row(physical, 6)?),
                            norm: None,
                            first_block: 0,
                            out: half(0)?,
                            stride: pair_words,
                        },
                        (plane, blocks),
                        n,
                    )?;
                    depth.mix(
                        self.ctx,
                        stream,
                        Mix {
                            query: Some(self.ws.constants.visit_row(physical, 11)?),
                            norm: None,
                            first_block,
                            out: half(1)?,
                            stride: pair_words,
                        },
                        (plane ^ 1, bank_blocks),
                        n,
                    )?;
                    self.ctx.copy_device(
                        stream,
                        self.ws.constants.visit_row(physical, 7)?,
                        gamma,
                    )
                },
                destination,
            )?;
            self.pending.borrow_mut().banked_mlp_health = true;
        } else {
            let activations = self.ws.mlp.range(0, n * width * WORD)?;
            depth.mix(
                self.ctx,
                stream,
                Mix {
                    query: Some(self.ws.constants.visit_row(physical, 6)?),
                    norm: Some((self.ws.constants.visit_row(physical, 7)?, eps)),
                    first_block: 0,
                    out: activations,
                    stride: width,
                },
                (plane, blocks),
                n,
            )?;
            let router = format!("{prefix}.gate.weight");
            let expert_names = [
                format!("{prefix}.experts.w13_weight"),
                format!("{prefix}.experts.w2_weight"),
            ];
            let route = resident_mlp::Route {
                physical: physical as u32,
                weights: self.weights,
                router: &router,
                bias: &self.ws.constants.host_bias[physical],
                experts: &expert_names,
                caps: [self.f.math.mlp_gate_softcap, self.f.math.mlp_up_softcap],
            };
            route.dispatch_deferred(self.f, n, activations, destination, deferred)?;
            self.pending.borrow_mut().banked_mlp_health = false;
        }
        self.attention.enqueue_prefill_expert_conv_into(
            self.ctx,
            &mut mlp_conv,
            &self.ws.core.forward_out,
        )?;
        conv_guard.disarm();
        self.pending.borrow_mut().mlp_conv = Some(mlp_conv);
        Ok(())
    }

    fn tap(&self, visit: usize, half: Half, stage: Stage) -> Result<(), EngError> {
        #[cfg(test)]
        if let Some(observer) = &self.observer
            && observer.borrow().fail_at == Some((visit, half, stage))
        {
            return Err(bad("injected unified walk cancellation fault"));
        }
        if half != Half::Forward || stage != Stage::Apply {
            return Ok(());
        }
        let (attn_conv, mlp_conv, check_attn_health, check_mlp_health) = {
            let mut pending = self.pending.borrow_mut();
            let attn = pending
                .attn_conv
                .take()
                .ok_or_else(|| bad("unified walk missing pending attention conv"))?;
            let mlp = pending
                .mlp_conv
                .take()
                .ok_or_else(|| bad("unified walk missing pending expert conv"))?;
            let attn_health = std::mem::replace(&mut pending.banked_attn_health, false);
            let mlp_health = std::mem::replace(&mut pending.banked_mlp_health, false);
            (attn, mlp, attn_health, mlp_health)
        };
        let slot = self.f.visits[visit].state_slot;
        let rows = self.tokens.len();
        let mut states = self.states.borrow_mut();
        self.f
            .publish_visit_conv_tails_on_stream(&mut states[slot], attn_conv, mlp_conv)?;
        if check_attn_health {
            self.verify_banked_attn_health(rows)?;
        }
        if check_mlp_health {
            self.resident_mlp
                .borrow_mut()
                .verify_health_on(self.stream(), rows)?;
        }
        Ok(())
    }
}

/// Verifies every visit of `forward` can execute on [`UnifiedPrefill`] before mutating any
/// sequence or K/V ring state.
fn can_admit_all_visits(
    forward: &CpuForward,
    weights: &GgufTextWeights,
    resident_mlp: &mut resident_mlp::Workspace,
    rows: usize,
) -> Result<bool, EngError> {
    let width = forward.hidden();
    let experts = forward.spec.n_routed_experts as usize;
    let top_k = forward.spec.num_experts_per_tok as usize;
    let gate_rank = forward.spec.core.gate_rank as usize;
    let caps = [forward.math.mlp_gate_softcap, forward.math.mlp_up_softcap];
    let layers = recipe::layers(&forward.spec);
    let layout = recipe::token_layout(&layers);
    let widths = [width; 3];
    let mut checked_unbanked = vec![false; forward.spec.stored_layers()];
    let mut checked_banked = vec![false; forward.spec.stored_layers()];
    for (&visit, visit_layout) in forward.visits.iter().zip(&layout) {
        let physical = visit.weight_layer;
        let layer = format!("model.llm.layers.{physical}");
        let prefix = format!("{layer}.mlp");
        let banked = visit_layout.3.is_some();
        let Some(bridge) = forward.prefill_bridge(&layer, visit, true)? else {
            return Ok(false);
        };
        if bridge.tile_capacity() < 2 {
            return Ok(false);
        }
        if banked {
            if !checked_banked[physical] {
                let names = ATTENTION_ROLES.map(|(role, _)| control_names(&layer, role));
                let Some(controllers) =
                    weights.attention_controllers(name_refs(&names), [gate_rank, width], rows)?
                else {
                    return Ok(false);
                };
                if !forward.attention_requests(&layer, visit.attention, |calls| {
                    controllers.can_chain_device_tiles(calls, rows, bridge.keep())
                })? {
                    return Ok(false);
                }
                if resident_mlp
                    .admit(forward, weights, (physical, &layer, &prefix), rows)?
                    .is_none()
                {
                    return Ok(false);
                }
                checked_banked[physical] = true;
            }
        } else if !checked_unbanked[physical] {
            let router = format!("{prefix}.gate.weight");
            let expert_names = [
                format!("{prefix}.experts.w13_weight"),
                format!("{prefix}.experts.w2_weight"),
            ];
            if weights.resident_prefill_router_shape(physical as u32, &router, rows)
                != Some([experts, width])
            {
                return Ok(false);
            }
            if !weights.admit_resident_prefill_experts(
                expert_names.each_ref().map(String::as_str),
                physical as u32,
                [rows, top_k, width, experts],
                caps,
            )? {
                return Ok(false);
            }
            let Some(projector) = forward.attention_requests(&layer, visit.attention, |calls| {
                weights.prefill_projection(widths, calls)
            })?
            else {
                return Ok(false);
            };
            if bridge
                .tile_capacity()
                .min(projector.capacity_for(widths, bridge.keep())?)
                < 2
            {
                return Ok(false);
            }
            checked_unbanked[physical] = true;
        }
    }
    Ok(true)
}

/// Runs a full grouped prefill chunk through the shared single-stream [`Walk`], reusing
/// `pooled` when it fits. Returns `Ok(true)` when the chunk completed on the unified walk,
/// `Ok(false)` before modifying any state when the chunk declines and should fall back to the
/// legacy path, or `Err(...)` if a runtime fault occurred after state began advancing.
#[allow(clippy::too_many_arguments)]
pub(super) fn run_unified_chunk(
    pooled: &mut Option<UnifiedPrefill>,
    forward: &CpuForward,
    weights: &GgufTextWeights,
    states: &mut [VisitState],
    tokens: &[u32],
    resident_mlp: &mut resident_mlp::Workspace,
    #[cfg(test)] observer: Option<&mut WalkObserver>,
) -> Result<bool, EngError> {
    if !Switch::PrefillUnifiedWalk.on() {
        return Ok(false);
    }
    run_unified_chunk_inner(
        pooled,
        forward,
        weights,
        states,
        tokens,
        resident_mlp,
        #[cfg(test)]
        observer,
    )
}

#[allow(clippy::too_many_arguments)]
fn run_unified_chunk_inner(
    pooled: &mut Option<UnifiedPrefill>,
    forward: &CpuForward,
    weights: &GgufTextWeights,
    states: &mut [VisitState],
    tokens: &[u32],
    resident_mlp: &mut resident_mlp::Workspace,
    #[cfg(test)] observer: Option<&mut WalkObserver>,
) -> Result<bool, EngError> {
    let rows = tokens.len();
    if !Switch::PrefillDevicePrompt.on()
        || !Switch::PrefillDeviceEmbed.on()
        || !Switch::PrefillDeviceOnlyExperts.on()
        || !Switch::PrefillOutputConv.on()
        || !Switch::PrefillResidentExpertConv.on()
        || !prefill::enabled()
        || !prefill_projection_batch_enabled()
        || !prefill::resident_query_enabled()
        || !banked_enabled()
        || !resident_mlp::enabled()
        || forward.draft_window_enabled()
        || !forward.taps.is_empty()
        || forward.math.sconv_kernel_size != 4
        || weights.observes_experts()
        || std::env::var("FIFI_INKLING_DEBUG_PREFILL_ROUTES").as_deref() == Ok("1")
        || !(2..=MAX_STATES.min(EMBED_MAX_TOKENS)).contains(&rows)
    {
        return Ok(false);
    }
    let Some((context, attention)) = weights.resident_attention() else {
        return Ok(false);
    };
    let peak = super::peak_blocks(forward, 0, 0);
    if peak > MAX_BLOCKS {
        return Ok(false);
    }
    let capacity = peak.min(MAX_BLOCKS);
    let width = forward.hidden();
    let visits = forward.visits.len();
    let gate_rank = forward.spec.core.gate_rank as usize;
    // Drop any undersized pooled workspace BEFORE `can_admit_all_visits` so old buffers never
    // coexist in VRAM while expert or MLP controller workspaces grow.
    if pooled
        .as_ref()
        .is_some_and(|existing| !existing.can_fit(rows, width, capacity, visits))
    {
        *pooled = None;
    }
    let has_banked = pooled
        .as_ref()
        .is_some_and(|existing| existing.controls.is_some());
    // When a pooled `UnifiedPrefill` already fits `rows` (and `resident_mlp` fits when banked),
    // every layer's immutable resident weights, controllers, and expert stacks were already
    // validated on initial allocation — skip repeating the 48-visit / 3072-expert pre-flight scan.
    let already_admitted =
        pooled.is_some() && (!has_banked || resident_mlp.fits([rows, width, gate_rank]));
    if !already_admitted && !can_admit_all_visits(forward, weights, resident_mlp, rows)? {
        return Ok(false);
    }
    let ws = match pooled.take() {
        Some(existing) => existing,
        None => {
            let Some(fresh) = UnifiedPrefill::allocate(forward, weights, context, rows, capacity)?
            else {
                return Ok(false);
            };
            fresh
        }
    };
    // Pre-reserve both external-output convolution buffer sets before advancing any causal state
    // so tight VRAM (e.g. 512K or a short tail chunk missing exact-size conv pool reuse) declines
    // cleanly instead of failing mid-chunk.
    if !attention.prewarm_prefill_conv_external(context, [rows, width])? {
        drop(ws);
        return Ok(false);
    }
    // From here on the walk advances causal K/V and convolution state; any error fails the chunk
    // transactionally and drains the stream before dropping local buffers.
    let result = {
        let step = PrefillStep {
            f: forward,
            weights,
            ctx: context,
            attention,
            ws: &ws,
            tokens,
            states: RefCell::new(states),
            resident_mlp: RefCell::new(resident_mlp),
            pending: RefCell::new(PendingVisit::empty()),
            #[cfg(test)]
            observer: observer.map(RefCell::new),
        };
        let ran = walk::visits(&mut Walk(&step), rows, forward.position, |_, _| Ok(()))
            .and_then(|()| step.check_chunk_statuses());
        if ran.is_err() {
            step.drain_on_error();
        }
        #[cfg(test)]
        if ran.is_ok()
            && let Some(observer) = &step.observer
        {
            let last = ws.visits - 1;
            let seal = forward.visits[last]
                .weight_layer
                .is_multiple_of(forward.spec.n_layers_per_attn_res_block);
            let blocks = ws.blocks[last] + usize::from(seal);
            let plane = ws.planes[last];
            let depth = ws.depth_site_view();
            observer.borrow_mut().end_streams = Some(tests::download_depth_states(
                &depth,
                attention.stream(),
                plane,
                blocks,
                rows,
            ));
        }
        ran
    };
    result?;
    *pooled = Some(ws);
    static USED: std::sync::Once = std::sync::Once::new();
    USED.call_once(|| eprintln!("Inkling CUDA ran grouped prefill on the unified Walk"));
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::family::inkling2::cpu_forward::{Stream, Weights};

    /// Downloads `rows` states (current + `blocks` sealed rows each) from `depth` on `plane`.
    pub(super) fn download_depth_states(
        depth: &Depth<'_>,
        stream: &DeviceStream,
        plane: usize,
        blocks: usize,
        rows: usize,
    ) -> Vec<Stream> {
        let row_bytes = depth.width * WORD;
        let stride_bytes = (1 + depth.capacity) * row_bytes;
        let mut bytes = vec![0u8; rows * stride_bytes];
        depth
            .plane(plane)
            .unwrap()
            .read_at(stream, 0, &mut bytes)
            .unwrap();
        let floats = |slice: &[u8]| -> Vec<f32> {
            slice
                .as_chunks::<WORD>()
                .0
                .iter()
                .map(|w| f32::from_ne_bytes(*w))
                .collect()
        };
        bytes
            .chunks_exact(stride_bytes)
            .map(|state| {
                let current = floats(&state[..row_bytes]);
                let sealed = (0..blocks)
                    .map(|b| floats(&state[(1 + b) * row_bytes..(2 + b) * row_bytes]))
                    .collect();
                Stream::from_parts(current, sealed)
            })
            .collect()
    }

    fn assert_streams_bitwise_eq(label: &str, actual: &[Stream], expected: &[Stream]) {
        assert_eq!(actual.len(), expected.len(), "{label}: row count");
        for (r, (a, e)) in actual.iter().zip(expected).enumerate() {
            assert_eq!(
                a.block_count(),
                e.block_count(),
                "{label}: row {r} sealed block count"
            );
            let mut a_bytes = vec![0u8; (1 + a.block_count()) * a.current().len() * WORD];
            let mut e_bytes = vec![0u8; a_bytes.len()];
            a.write_device_state(&mut a_bytes);
            e.write_device_state(&mut e_bytes);
            if a_bytes != e_bytes {
                let first = a_bytes
                    .as_chunks::<WORD>()
                    .0
                    .iter()
                    .zip(e_bytes.as_chunks::<WORD>().0)
                    .enumerate()
                    .find(|(_, (x, y))| x != y)
                    .unwrap();
                let x = f32::from_ne_bytes(*first.1.0);
                let y = f32::from_ne_bytes(*first.1.1);
                panic!(
                    "{label}: row {r} word {} differed: {x} ({:#010x}) != {y} ({:#010x})",
                    first.0,
                    x.to_bits(),
                    y.to_bits()
                );
            }
        }
    }

    #[test]
    fn unified_walk_recipe_matches_device_prompt_blocks_and_planes() {
        let spec: crate::family::inkling2::TextSpec = serde_json::from_value(serde_json::json!({
            "model_type": "inkling2",
            "model_max_length": 4096,
            "vocab_size": 128,
            "unpadded_vocab_size": 128,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 24,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "swa_num_attention_heads": 4,
            "swa_num_key_value_heads": 2,
            "swa_head_dim": 16,
            "sliding_window_size": 128,
            "local_layer_ids": [0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, 16, 17, 18, 20, 21, 22],
            "n_layers_per_attn_res_block": 4,
            "n_routed_experts": 8,
            "num_experts_per_tok": 2,
            "n_shared_experts": 0,
            "loop_config": {
                "core_start": 8,
                "core_end": 20,
                "num_passes": 3,
                "gate_rank": 16,
                "is_varloop": false
            }
        }))
        .unwrap();
        let layers = recipe::layers(&spec);
        assert_eq!(layers.len(), 48);
        let blocks = step_depth::blocks(&layers);
        let planes = step_depth::planes(&layers, 2);
        let layout = recipe::token_layout(&layers);
        assert_eq!(layout.len(), 48);
        // Prelude (0..8) and pass 0 (8..20) run on plane 0 unbanked; pass 1 (20..32) rewinds to
        // plane 1 banked; pass 2 (32..44) rewinds back to plane 0 banked; coda (44..48) stays on
        // plane 0 unbanked.
        for visit in 0..20 {
            assert_eq!(planes[visit], 0, "visit {visit}");
            assert!(layout[visit].3.is_none(), "visit {visit} unbanked");
        }
        for visit in 20..32 {
            assert_eq!(planes[visit], 1, "visit {visit}");
            assert!(layout[visit].3.is_some(), "visit {visit} banked");
        }
        for visit in 32..44 {
            assert_eq!(planes[visit], 0, "visit {visit}");
            assert!(layout[visit].3.is_some(), "visit {visit} banked");
        }
        for visit in 44..48 {
            assert_eq!(planes[visit], 0, "visit {visit}");
            assert!(layout[visit].3.is_none(), "visit {visit} unbanked");
        }
        assert_eq!(blocks[8], blocks[20]);
        assert_eq!(blocks[8], blocks[32]);
        assert!(recipe::peak_blocks(layers.iter(), 0) <= MAX_BLOCKS);
    }

    #[test]
    fn device_stream_synced_and_pinned_complete_avoid_redundant_sync() {
        let Ok(ctx) = CudaContext::new() else {
            return;
        };
        let s1 = ctx.stream().unwrap();
        let s2 = ctx.stream().unwrap();
        let buf = ctx.upload(&42.0f32.to_ne_bytes()).unwrap();
        let mut pinned = ctx.pinned_buf(WORD).unwrap();
        ctx.copy_to_pinned(&s1, buf.range(0, WORD).unwrap(), &mut pinned, 0)
            .unwrap();
        // Wrong stream must be refused and leave the pending transfer intact.
        assert!(pinned.complete(&s2).is_err());
        // Synchronizing s1 proves completion; `complete(&s1)` clears pending without re-syncing.
        s1.synchronize().unwrap();
        pinned.complete(&s1).unwrap();
        let mut out = [0.0f32; 1];
        pinned.read_f32(0, &mut out).unwrap();
        assert_eq!(out[0].to_bits(), 42.0f32.to_bits());
        // Second copy without prior stream.synchronize() must synchronize inside `complete`.
        let buf2 = ctx.upload(&(-7.5f32).to_ne_bytes()).unwrap();
        ctx.copy_to_pinned(&s1, buf2.range(0, WORD).unwrap(), &mut pinned, 0)
            .unwrap();
        pinned.complete(&s1).unwrap();
        pinned.read_f32(0, &mut out).unwrap();
        assert_eq!(out[0].to_bits(), (-7.5f32).to_bits());
    }

    /// Runs a chunk through the legacy 5-stream `DevicePrompt` path and returns its chunk-end
    /// materialized depth streams (for direct bitwise comparison against [`UnifiedPrefill`]).
    fn run_legacy_chunk_with_streams(
        model: &mut CpuForward,
        tokens: &[u32],
    ) -> Result<Vec<Stream>, EngError> {
        model.materialize_token_rows()?;
        model.window = None;
        model.failed = true;
        let mut state = std::mem::take(&mut model.state);
        let Weights::Gguf(weights) = &model.weights else {
            return Err(bad("expected GGUF weights"));
        };
        let mut rows = Vec::new();
        let core = &model.spec.core;
        let width = core.core_end - core.core_start;
        let end = core.core_start + width * core.num_passes;
        let mut resident_mlp = resident_mlp::Workspace::default();
        let mut device = super::super::DeviceRun::new(true, None);
        for (index, &visit) in model.visits.iter().enumerate() {
            let slot = visit.state_slot;
            let pass_start = (core.core_start..end).contains(&slot)
                && (slot - core.core_start).is_multiple_of(width);
            let pass = pass_start.then(|| (slot - core.core_start) / width);
            let on_device = (pass_start || slot == end)
                && device.boundary(model, weights, &mut rows, (pass, banked_enabled()))?;
            assert!(
                !(pass_start || slot == end) || on_device,
                "legacy DevicePrompt declined boundary at visit {index}"
            );
            let ran = device.visit(
                model,
                visit,
                &mut state[slot],
                tokens,
                &mut rows,
                weights,
                index,
                Some(&mut resident_mlp),
            )?;
            assert!(ran, "legacy DevicePrompt declined visit {index}");
        }
        let _ = device.finish(model, &mut rows, true, false)?;
        let streams = rows.into_iter().map(|r| r.stream).collect();
        model.state = state;
        model.position += tokens.len();
        model.failed = false;
        Ok(streams)
    }

    /// Runs a chunk explicitly through [`run_unified_chunk_inner`], returning the final depth
    /// states and per-visit snapshots if requested.
    fn run_unified_chunk_with_streams(
        model: &mut CpuForward,
        pooled: &mut Option<UnifiedPrefill>,
        mlp_ws: &mut resident_mlp::Workspace,
        tokens: &[u32],
        fail_at: Option<(usize, Half, Stage)>,
    ) -> Result<Vec<Stream>, EngError> {
        model.materialize_token_rows()?;
        model.window = None;
        model.failed = true;
        let mut state = std::mem::take(&mut model.state);
        let Weights::Gguf(weights) = &model.weights else {
            return Err(bad("expected GGUF weights"));
        };
        let rows = tokens.len();
        let mut observer = WalkObserver {
            end_streams: None,
            fail_at,
        };
        let ran = run_unified_chunk_inner(
            pooled,
            model,
            weights,
            &mut state,
            tokens,
            mlp_ws,
            Some(&mut observer),
        )?;
        assert!(ran, "unified Walk declined chunk of {rows} rows");
        model.state = state;
        model.position += rows;
        model.failed = false;
        Ok(observer.end_streams.unwrap_or_default())
    }

    #[test]
    #[ignore = "requires leased CUDA and fully resident Inkling Mini GGUF"]
    fn unified_walk_matches_legacy_intermediate_states_and_chunks() {
        let path = std::env::var_os("FIFI_INKLING_MODEL_DIR").expect("set FIFI_INKLING_MODEL_DIR");
        // Test n=1 prefix, small multi-row chunks (5, 17), a full 2048-row chunk, and a
        // non-aligned final chunk (137) followed by 4 decode tokens (total = 2212 tokens).
        let chunk_sizes = [1usize, 5, 17, 2048, 137];
        let total_prefill: usize = chunk_sizes.iter().sum();
        let decode_steps = 4usize;
        let context = total_prefill + decode_steps + 16;

        let mut legacy = CpuForward::open(std::path::Path::new(&path), context).unwrap();
        legacy.enable_cuda(0).unwrap();
        let vocab = legacy.spec.unpadded_vocab_size as u32;
        let tokens: Vec<u32> = (0..total_prefill + decode_steps)
            .map(|i| 1 + ((i as u32).wrapping_mul(2654435761) % (vocab - 2)))
            .collect();

        // Run legacy first and save chunk-boundary snapshots + final depth states + decode logits,
        // then drop legacy before opening unified so both models never coexist in 24 GiB VRAM.
        let mut legacy_snapshots = Vec::new();
        let mut legacy_streams = Vec::new();
        let mut pos = 0usize;
        for &size in &chunk_sizes {
            let chunk = &tokens[pos..pos + size];
            if size == 1 {
                legacy.token(chunk[0], false).unwrap();
                legacy_streams.push(Vec::new());
            } else {
                legacy_streams.push(run_legacy_chunk_with_streams(&mut legacy, chunk).unwrap());
            }
            legacy_snapshots.push(legacy.snapshot().unwrap());
            pos += size;
        }
        let mut legacy_logits = Vec::new();
        for &tok in &tokens[total_prefill..total_prefill + decode_steps] {
            legacy_logits.push(legacy.token(tok, true).unwrap().unwrap());
        }
        drop(legacy);

        let mut unified = CpuForward::open(std::path::Path::new(&path), context).unwrap();
        unified.enable_cuda(0).unwrap();
        let mut pooled = None;
        let mut mlp_ws = resident_mlp::Workspace::default();
        pos = 0;
        for (ci, &size) in chunk_sizes.iter().enumerate() {
            let chunk = &tokens[pos..pos + size];
            if size == 1 {
                unified.token(chunk[0], false).unwrap();
            } else {
                let streams =
                    run_unified_chunk_with_streams(&mut unified, &mut pooled, &mut mlp_ws, chunk, None)
                        .unwrap();
                assert_streams_bitwise_eq(
                    &format!("chunk {ci} (size={size}) depth states"),
                    &streams,
                    &legacy_streams[ci],
                );
            }
            let snap = unified.snapshot().unwrap();
            let expected = &legacy_snapshots[ci];
            assert_eq!(snap.position, expected.position, "chunk {ci} position");
            assert_eq!(snap.visits.len(), expected.visits.len());
            for (v, (actual, want)) in snap.visits.iter().zip(&expected.visits).enumerate() {
                actual.bitwise_eq(want).unwrap_or_else(|e| {
                    panic!("chunk {ci} (size={size}) visit {v} state mismatch: {e}")
                });
            }
            pos += size;
        }
        // Release prefill pool before decode so TokenWorkspace opens cleanly (matching serve path).
        drop(pooled);
        drop(mlp_ws);
        let mut chained = 0usize;
        for (step, &tok) in tokens[total_prefill..total_prefill + decode_steps]
            .iter()
            .enumerate()
        {
            let logits = unified.token(tok, true).unwrap().unwrap();
            chained += usize::from(unified.resident_token.is_some());
            assert_eq!(logits.len(), legacy_logits[step].len());
            if let Some((i, (a, b))) = logits
                .iter()
                .zip(&legacy_logits[step])
                .enumerate()
                .find(|(_, (a, b))| a.to_bits() != b.to_bits())
            {
                panic!(
                    "decode step {step} logit[{i}] differed: {a} ({:#010x}) != {b} ({:#010x})",
                    a.to_bits(),
                    b.to_bits()
                );
            }
        }
        assert_eq!(
            chained, decode_steps,
            "prefill-to-decode transition did not stay on whole_resident_decode"
        );
        eprintln!(
            "U3a intermediate-state equivalence PASS: chunks={chunk_sizes:?} visits=48 bitwise_eq=100% decode_chained={chained}/{decode_steps}"
        );
    }

    #[test]
    #[ignore = "requires leased CUDA and fully resident Inkling Mini GGUF"]
    fn unified_walk_rollback_and_cancellation_safety() {
        let path = std::env::var_os("FIFI_INKLING_MODEL_DIR").expect("set FIFI_INKLING_MODEL_DIR");
        let mut model = CpuForward::open(std::path::Path::new(&path), 256).unwrap();
        model.enable_cuda(0).unwrap();
        let vocab = model.spec.unpadded_vocab_size as u32;
        let tokens: Vec<u32> = (0..40)
            .map(|i| 1 + ((i as u32).wrapping_mul(2654435761) % (vocab - 2)))
            .collect();

        // Establish a committed prefix and warm TokenWorkspace CUDA Graphs with a decode token.
        let mut pooled = None;
        let mut mlp_ws = resident_mlp::Workspace::default();
        run_unified_chunk_with_streams(&mut model, &mut pooled, &mut mlp_ws, &tokens[..8], None)
            .unwrap();
        let _ = model.token(tokens[8], true).unwrap().unwrap();
        assert!(
            model.resident_token.is_some(),
            "TokenWorkspace CUDA graph must be warmed before fault injection"
        );
        let prefix = model.snapshot().unwrap();
        assert_eq!(prefix.position, 9);

        // Clean reference continuation after `prefix`.
        run_unified_chunk_with_streams(&mut model, &mut pooled, &mut mlp_ws, &tokens[9..25], None)
            .unwrap();
        let ref_snap = model.snapshot().unwrap();
        let ref_logits = model.token(tokens[25], true).unwrap().unwrap();

        // Inject cancellation faults mid-attention, mid-MoE (banked pass 1), and at chunk end.
        let faults = [
            ("mid_attention_unbanked", (10, Half::Mixer, Stage::Apply)),
            ("mid_moe_banked_pass1", (25, Half::Forward, Stage::Branch)),
            ("chunk_boundary_coda", (47, Half::Forward, Stage::Apply)),
        ];
        for (label, fault) in faults {
            model.restore(&prefix);
            assert_eq!(model.position(), prefix.position);
            assert!(!model.failed);
            let err = run_unified_chunk_with_streams(
                &mut model,
                &mut pooled,
                &mut mlp_ws,
                &tokens[9..25],
                Some(fault),
            );
            assert!(err.is_err(), "{label}: expected injected fault");
            // Failed chunk must not publish partial state or advance position.
            assert!(model.failed, "{label}: failed flag must be latched");
            assert_eq!(
                model.position(),
                prefix.position,
                "{label}: position must not advance"
            );
            // Subsequent forward must be refused until restore/reset.
            assert!(
                model.token(tokens[9], true).is_err(),
                "{label}: failed sequence must refuse decode"
            );
            // Restore invalidates partial device K/V ring state and refreshes CUDA Graphs.
            model.restore(&prefix);
            assert!(!model.failed);
            assert_eq!(model.position(), prefix.position);
            // Retry the exact same chunk and decode continuation -> bitwise identical to reference!
            run_unified_chunk_with_streams(
                &mut model,
                &mut pooled,
                &mut mlp_ws,
                &tokens[9..25],
                None,
            )
            .unwrap();
            let recovered_snap = model.snapshot().unwrap();
            for (v, (actual, want)) in recovered_snap
                .visits
                .iter()
                .zip(&ref_snap.visits)
                .enumerate()
            {
                actual.bitwise_eq(want).unwrap_or_else(|e| {
                    panic!("{label}: recovered visit {v} state mismatch: {e}")
                });
            }
            let recovered_logits = model.token(tokens[25], true).unwrap().unwrap();
            assert!(
                recovered_logits
                    .iter()
                    .zip(&ref_logits)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "{label}: recovered decode logits differed from clean reference"
            );
            eprintln!("U3a rollback gate PASS: {label}");
        }
    }
}
