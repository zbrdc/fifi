//! The MoE block of a Flash-Next GGUF on the card: the native block that serves Qwen3.6's GGUF
//! (`qwen36::cuda::moe::run_moe_block`: the router, the merged expert matvecs over device ids,
//! the batched SwiGLU and q8_1 quantize, the shared expert and the combine) over this family's
//! buffers.
//!
//! The Flash-Next step hands the block the hyper-mixed row as F32 (`norm_row`) in the buffers of
//! its own plan; the native block reads that row as a q8_1 pack, so the first launch quantizes it
//! into a pack this struct owns, with the packs of the expert down projections and the shared
//! expert. The routed experts are native stacks held on the card (`trunk::expert_key`).

use super::{
    gguf_stream::{ExpertCache, StreamTotals},
    phases::Phases,
    step::{MoeBlock, refuse},
};
use crate::family::engine_owner::Handle;
use crate::{
    EngError,
    family::{
        decode_step::{
            launch::{Launch, MoeDims, RouteBufs},
            moe_bufs::MoeBufs as Exl3MoeBufs,
        },
        hf_names::layer_name,
        project::cuda::{CudaWeight, CudaWeights},
        qwen::flash_next::load::gguf::trunk::expert_key,
        qwen::qwen36::cuda::{
            mixer_weights::DenseWeight,
            moe::{
                ExpertBufs, MoeBuffers, MoeLayerWeights, Packs, StackWeights, run_moe_block,
                run_moe_ops,
            },
        },
        step::phase_clock::Marks,
    },
    kernels::cuda::{
        CudaContext, DeviceBuffer, DeviceRange, NativeWeight,
        resident::quantize_q8_1::{QuantizeCall, q8_1_bytes},
    },
};

/// The block over resident native expert stacks.
pub(in crate::family::qwen::flash_next) struct GgufMoe<'w> {
    weights: Handle<'w, CudaWeights>,
    moe: DeviceBuffer,
    down: DeviceBuffer,
    shared: DeviceBuffer,
    /// The cache of the experts when they do not all fit the card; `None` when they do.
    cache: Option<ExpertCache>,
    /// The phase clock of the decode step (the profile switch).
    clock: Marks,
}

fn pack(ctx: &CudaContext, k: usize, rows: usize) -> Result<DeviceBuffer, EngError> {
    let bytes = q8_1_bytes(k, rows).ok_or_else(|| refuse("a q8_1 pack size overflows".into()))?;
    ctx.upload(&vec![0u8; bytes])
}

impl<'w> GgufMoe<'w> {
    /// The block for a model of `dims` over the uploaded `weights`.
    pub(in crate::family::qwen::flash_next) fn new(
        ctx: &CudaContext,
        weights: impl Into<Handle<'w, CudaWeights>>,
        dims: &MoeDims,
        cache: Option<ExpertCache>,
    ) -> Result<Self, EngError> {
        Ok(Self {
            weights: weights.into(),
            moe: pack(ctx, dims.hidden, 1)?,
            down: pack(ctx, dims.inter, dims.top_k)?,
            shared: pack(ctx, dims.shared_inter, 1)?,
            cache,
            clock: Marks::default(),
        })
    }

    /// Attaches the phase clock of the decode step (the profile switch).
    pub(in crate::family::qwen::flash_next) fn set_phase_clock(&mut self, clock: Marks) {
        self.clock = clock;
    }

    pub(in crate::family::qwen::flash_next) fn arm_mailbox(&mut self) {
        if let Some(mb) = self.cache.as_mut().and_then(|c| c.mailbox.as_mut()) {
            mb.arm();
        }
    }
    pub(in crate::family::qwen::flash_next) fn finish_mailbox(
        &mut self,
        ctx: &CudaContext,
        stream: &crate::kernels::cuda::DeviceStream,
    ) -> Result<(), EngError> {
        self.cache
            .as_mut()
            .and_then(|c| c.mailbox.as_mut())
            .map_or(Ok(()), |mb| mb.finish(ctx, stream))
    }
    pub(in crate::family::qwen::flash_next) fn mailbox_totals(
        &self,
    ) -> Option<crate::family::step::mailbox_decode::MailboxTotals> {
        self.cache.as_ref().and_then(ExpertCache::mailbox_totals)
    }

    /// What the staging has moved and used so far, when any layer streams.
    pub(in crate::family::qwen::flash_next) fn stream_totals(&self) -> Option<StreamTotals> {
        self.cache.as_ref().map(ExpertCache::totals)
    }

    fn native(&self, key: &str) -> Result<&crate::kernels::cuda::NativeWeight, EngError> {
        match self.weights.get(key) {
            Some(CudaWeight::Native { weight, .. }) => Ok(weight),
            _ => Err(refuse(format!("{key} is not an uploaded native matrix"))),
        }
    }

    fn raw(&self, key: &str) -> Result<&DeviceBuffer, EngError> {
        match self.weights.get(key) {
            Some(CudaWeight::Raw { buffer, .. }) => Ok(buffer),
            _ => Err(refuse(format!("{key} is not an uploaded raw tensor"))),
        }
    }
}

fn whole(buffer: &DeviceBuffer) -> Result<DeviceRange<'_>, EngError> {
    buffer.range(0, buffer.bytes())
}

impl GgufMoe<'_> {
    /// The layer's weights over `stacks`: the three expert stacks resident or staged.
    fn layer_weights<'a>(
        &'a self,
        layer: usize,
        stacks: [&'a NativeWeight; 3],
    ) -> Result<MoeLayerWeights<'a>, EngError> {
        let at = |suffix: &str| layer_name(layer, suffix);
        Ok(MoeLayerWeights {
            router: self.raw(&at("mlp.gate.weight"))?,
            router_shared: self.raw(&at("mlp.shared_expert_gate.weight"))?,
            gate: StackWeights::Native(stacks[0]),
            up: StackWeights::Native(stacks[1]),
            down: StackWeights::Native(stacks[2]),
            shared_gate: DenseWeight::Native(self.native(&at("mlp.shared_expert.gate_proj"))?),
            shared_up: DenseWeight::Native(self.native(&at("mlp.shared_expert.up_proj"))?),
            shared_down: DenseWeight::Native(self.native(&at("mlp.shared_expert.down_proj"))?),
        })
    }

    /// The expert stacks of a layer whose experts are on the card.
    fn resident_stacks(&self, layer: usize) -> Result<[&NativeWeight; 3], EngError> {
        Ok([
            self.native(&expert_key(layer, "gate"))?,
            self.native(&expert_key(layer, "up"))?,
            self.native(&expert_key(layer, "down"))?,
        ])
    }

    fn buffers<'b>(
        &'b self,
        bufs: &'b Exl3MoeBufs<'b>,
        moe: DeviceRange<'b>,
        mb_route: Option<(DeviceRange<'b>, DeviceRange<'b>)>,
    ) -> Result<MoeBuffers<'b>, EngError> {
        let route = &bufs.route;
        let (ids, weights) = mb_route.unwrap_or((route.ids, route.weights));
        Ok(MoeBuffers {
            route: RouteBufs {
                resid_in: route.resid_in,
                resid_out: route.resid_out,
                norm_row: route.norm_row,
                logits: route.logits,
                ids,
                weights,
                shared_gate: route.shared_gate,
                status: route.status,
            },
            expert: ExpertBufs {
                packs: Packs::Q8 {
                    moe,
                    down: whole(&self.down)?,
                    shared: whole(&self.shared)?,
                },
                expert_gu: bufs.expert_gu,
                expert_down: bufs.expert_down,
                shared_gu: bufs.shared_gu,
                shared_out: bufs.shared_out,
            },
        })
    }
}

impl MoeBlock for GgufMoe<'_> {
    fn run(
        &mut self,
        launch: &Launch<'_>,
        layer: usize,
        _pos: usize,
        bufs: &Exl3MoeBufs<'_>,
        dims: &MoeDims,
    ) -> Result<(), EngError> {
        let moe = whole(&self.moe)?;
        self.clock.open(launch.stream, Phases::MoeRouter.index());
        launch.ctx.quantize_q8_1(
            launch.stream,
            QuantizeCall {
                x: bufs.route.norm_row,
                y: moe,
                k: dims.hidden,
                ncols: 1,
            },
        )?;
        if self.cache.is_none() {
            let weights = self.layer_weights(layer, self.resident_stacks(layer)?)?;
            let buffers = self.buffers(bufs, moe, None)?;
            return run_moe_block(launch, &weights, &buffers, dims);
        }
        // Overlap shared-expert dense launches on `launch.stream` with either opt-in zero-D2H
        // Mailbox classify/CPU serve (`FIFI_MOE_EVICT_MAILBOX=1`) or async pick D2H staging.
        let run_phase = |this: &Self, phase: u8, mb: Option<(DeviceRange<'_>, DeviceRange<'_>)>| {
            let cache = this
                .cache
                .as_ref()
                .ok_or_else(|| refuse("no expert cache".into()))?;
            let stacks = [
                cache.stack(layer, 0)?,
                cache.stack(layer, 1)?,
                cache.stack(layer, 2)?,
            ];
            let weights = this.layer_weights(layer, stacks)?;
            let buffers = this.buffers(bufs, moe, mb)?;
            run_moe_ops(launch, &weights, &buffers, dims, phase)
        };
        run_phase(self, 0, None)?;
        if let Some(mb) = self
            .cache
            .as_ref()
            .and_then(|c| c.mailbox.as_ref())
            .filter(|m| m.is_armed())
        {
            let route = mb.classify(
                launch.ctx,
                launch.stream,
                layer,
                bufs.route.ids,
                bufs.route.weights,
                bufs.route.norm_row,
            )?;
            self.clock.open(launch.stream, Phases::MoeShared.index());
            run_phase(self, 1, None)?;
            self.clock.open(launch.stream, Phases::MoeExperts.index());
            run_phase(self, 2, Some(route))?;
            return mb.wait_add(launch.ctx, launch.stream, bufs.route.resid_out);
        }
        self.cache
            .as_mut()
            .ok_or_else(|| refuse("no expert cache".into()))?
            .begin_picks(launch.stream, bufs.route.ids)?;
        self.clock.open(launch.stream, Phases::MoeShared.index());
        run_phase(self, 1, None)?;
        self.clock.open(launch.stream, Phases::MoeStage.index());
        self.cache
            .as_mut()
            .ok_or_else(|| refuse("no expert cache".into()))?
            .stage_and_upload_slots(launch.stream, bufs.route.ids, layer, dims.n_expert)?;
        self.clock.open(launch.stream, Phases::MoeExperts.index());
        run_phase(self, 2, None)
    }
}
