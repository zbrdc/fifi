//! Project directly from mapped GGUF matrices. Cold experts reuse fixed staging buffers.

use crate::family::inkling::inkling2::switches::Switch;
use std::{
    cell::RefCell,
    collections::BTreeMap,
    time::{Duration, Instant},
};

use super::{
    DEVICE_HEADROOM, DensePlan, DenseStep, DenseUpload, Resident, bad,
    dense::{ControllerRow, ControllerWeights, DraftHead, ResidentProjection},
    upload_tensor,
};
use crate::family::inkling::inkling2::cpu_weights::Projection;
use crate::{
    EngError,
    expert_tier::{ExpertId, ExpertPayloadSource, Placement},
    family::{
        mapped_file::MappedFile,
        mem::moe_evict::{
            EvictPlan, EvictPlanReason, ExpertMigration, MoeEvictConfig, MoeEvictController,
            MoeEvictReport, RebalancePlan,
        },
        mem::moe_heat::{MoeHeatConfig, MoeHeatGeometry, MoeHeatReport},
        mem::residency_transition::{ExpertGrowthLimit, WholeLayerPromotionOutcome},
        mem::resource_cost::resolve_cuda_context_link,
        step::moe_heat_gpu::StepMoeHeat,
    },
    kernels::cuda::{
        CudaContext, DeviceBuffer, DeviceRange, DeviceStream, PinnedUploader,
        plan::{Demand, admit},
        resident::dense_gemv::{
            DenseDtype, GgufMoeCall, GgufMoePicks, GgufMoeSchedule, GgufMoeShape, GgufMoeWeights,
        },
    },
    sched::job::PrefillBankReport,
    weights::{GgufType, repack_nvfp4_into},
};

pub(in crate::family::inkling::inkling2) mod attention;
mod cache;
mod cold_controller;
mod controller_residency;
mod controller_workspace;
pub(in crate::family::inkling::inkling2) use controller_workspace::PROMPT_TILES;
mod device_prefill;
mod grouped_controller_arithmetic;
mod residency;
mod resident_local;
pub(in crate::family::inkling::inkling2) mod resident_mlp;
mod resident_prefill;
pub(in crate::family::inkling::inkling2) mod router;
pub(in crate::family::inkling::inkling2) mod streaming;
mod token_controllers;

pub(in crate::family::inkling::inkling2) use resident_local::{
    ConvRows, LocalDecodeWidths, PrepWeights, ResidentLocalDecode,
};

pub(in crate::family::inkling::inkling2) use device_prefill::{
    DeferredRoute, DeviceRoute, DeviceRouted, ExpertPrefillRows,
};
pub(in crate::family::inkling::inkling2) use residency::{ExpertLayer, ExpertStack};
use residency::{PackedBudget, ResidentExperts};

pub(in crate::family::inkling::inkling2) struct GgufCuda {
    step: DenseStep,
    controlled_attention_step: Option<DenseStep>,
    draft_head: Option<DraftHead>,
    dense: Projections,
    token_controllers: Projections,
    /// The optional groups that no admission step placed on the device.
    unresident: UnresidentProjections,
    /// Why prefill and decode run without GPU relative attention, or `None` otherwise.
    host_attention: Option<&'static str>,
    packed_gguf: bool,
    group_projections: bool,
    group_attention: bool,
    batch_router: bool,
    reuse_router_input: bool,
    resident_attention: Option<attention::ResidentAttention>,
    hidden: usize,
    gate_rank: usize,
    moe_scratch: Option<ResidentMoe>,
    route_scratch: Option<router::RouteScratch>,
    decode_exact_q2_down: bool,
    batch_streamed: bool,
    prefill_resident: bool,
    device_prefill: Option<RefCell<device_prefill::Workspace>>,
    device_prefill_wmma: bool,
    device_prefill_grouped_dq: bool,
    device_prefill_exact_tile: bool,
    /// Prompt rows route on the device and only their expert grouping comes back.
    device_prompt_routing: bool,
    cold_controller: Option<cold_controller::Staging>,
    resident: RefCell<ResidentExperts>,
    routed_layers: usize,
    layer_visit_counts: Vec<usize>,
    experts_per_layer: u32,
    cache: RefCell<BTreeMap<u32, cache::LayerCache>>,
    cache_plan: RefCell<Option<cache::CachePlan>>,
    prefill_report: Option<RefCell<PrefillBankReport>>,
    moe_heat: Option<StepMoeHeat>,
    moe_evict: Option<RefCell<MoeEvictController>>,
    phase_residency: Option<RefCell<PhaseResidencyRuntime>>,
    /// True only for runtime per-expert compaction enabled by opt-in `FIFI_MOE_EVICT=1`.
    /// Kept false for `FIFI_MOE_EVICT` unset, including after the conditional startup
    /// whole-layer `ResidentAttention` fallback fires. Also kept false for explicit
    /// `FIFI_MOE_EVICT=0` rollback.
    runtime_per_expert_evict: bool,
    stream_banks: Option<RefCell<crate::expert_tier::CudaStreamBanks>>,
    expert_codes: DeviceBuffer,
    expert_scales: DeviceBuffer,
    packed: RefCell<Packed>,
    #[cfg(test)]
    forced_host_route_layers: RefCell<std::collections::BTreeSet<u32>>,
    context: CudaContext,
}

pub(in crate::family::inkling::inkling2) struct GgufDenseUpload<'a> {
    pub matrix: DenseUpload<'a>,
    pub dtype: DenseDtype,
}

type Projections = BTreeMap<String, (Resident, DenseDtype)>;

type ControllerOutput = Option<[Vec<f32>; 2]>;

/// Auxiliary Inkling-specific preseed/DMA state accompanying shared [`PhaseTransitionRuntime`].
struct InklingPhaseAux {
    uploader: Option<PinnedUploader>,
    /// Per-layer hot expert IDs preserved across `H -> I -> H` transitions (hottest first).
    warm_history: BTreeMap<u32, Vec<u32>>,
    /// Lightweight per-layer decayed routing frequency counts `[layer][expert]` observed across
    /// both prefill and decode so even Turn 1 `I -> H` can pre-seed hot experts.
    routing_counts: Vec<Vec<f32>>,
}

/// Runtime state for Arm J phase-aware expert residency.
/// Delegates breakeven, hysteresis, bandwidth calibration, and transactional transitions to
/// shared `family::mem::phase_residency` and `family::mem::residency_transition`.
struct PhaseResidencyRuntime {
    transition: crate::family::mem::residency_transition::PhaseTransitionRuntime,
    aux: InklingPhaseAux,
}

impl InklingPhaseAux {
    fn observe_routes(&mut self, layer: u32, ids: &[ExpertId]) {
        let Some(counts) = self.routing_counts.get_mut(layer as usize) else {
            return;
        };
        for c in counts.iter_mut() {
            *c *= 0.985;
        }
        for id in ids {
            if let Some(slot) = counts.get_mut(id.expert as usize) {
                *slot += 1.0;
            }
        }
    }

    fn merge_warm_history(&mut self, snapshot: BTreeMap<u32, Vec<u32>>) {
        for (layer, ids) in snapshot {
            if !ids.is_empty() {
                self.warm_history.insert(layer, ids);
            }
        }
    }

    /// Returns merged hot expert candidates for `layer` (hottest first): explicit cache policy
    /// snapshot from prior `Mode H` decode, augmented by decayed prefill/decode routing counts.
    fn hot_candidates(&self, layer: u32, limit: usize) -> Vec<u32> {
        let mut out = Vec::with_capacity(limit);
        if let Some(prev) = self.warm_history.get(&layer) {
            for &id in prev.iter().take(limit) {
                if !out.contains(&id) {
                    out.push(id);
                }
            }
        }
        if out.len() < limit
            && let Some(counts) = self.routing_counts.get(layer as usize)
        {
            let mut ranked: Vec<(u32, f32)> = counts
                .iter()
                .enumerate()
                .filter_map(|(idx, &c)| (c > 0.0).then_some((idx as u32, c)))
                .collect();
            ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            for (id, _) in ranked {
                if !out.contains(&id) {
                    out.push(id);
                    if out.len() >= limit {
                        break;
                    }
                }
            }
        }
        out
    }

    fn ensure_uploader(&mut self, ctx: &CudaContext) -> Option<&mut PinnedUploader> {
        if self.uploader.is_none() {
            self.uploader = PinnedUploader::new(ctx, PinnedUploader::DEFAULT_CHUNK_BYTES).ok();
        }
        self.uploader.as_mut()
    }
}

/// Thin Inkling adapter over the shared [`ResidencyTransitionTarget`] execution contract.
struct InklingTransitionTarget<'a, 'b> {
    cuda: &'a GgufCuda,
    aux: Option<&'a mut InklingPhaseAux>,
    layers: &'a [ExpertLayer<'b>],
    file: Option<&'a MappedFile>,
}

/// Names a candidate whose re-upload was refused. The promotion loop skips it without a receipt.
fn note_refused_candidate(cuda: &GgufCuda, layer: u32, need: u64, err: &EngError) {
    if !Switch::Profile.on() {
        return;
    }
    eprintln!(
        "Inkling prefill promotion candidate refused {}",
        serde_json::json!({
            "layer": layer,
            "need": need,
            "free": cuda.context.memory_info().map(|info| info.free).unwrap_or(0),
            "error": format!("{err:?}"),
        })
    );
}

impl crate::family::mem::residency_transition::ResidencyTransitionTarget
    for InklingTransitionTarget<'_, '_>
{
    fn free_device_bytes(&self) -> Result<u64, EngError> {
        Ok(self.cuda.context.memory_info()?.free as u64)
    }

    fn device_headroom_bytes(&self) -> Result<u64, EngError> {
        residency::device_headroom(&self.cuda.context)
    }

    fn memory_headroom_input(
        &self,
        reclaimable_bytes: u64,
        transient_peak_bytes: u64,
    ) -> Result<crate::family::mem::resource_cost::MemoryHeadroomInput, EngError> {
        self.cuda
            .memory_headroom_input(reclaimable_bytes, transient_peak_bytes)
    }

    fn resident_expert_bytes(&self) -> u64 {
        self.cuda.resident.borrow().bytes()
    }

    fn estimated_cache_bytes(&self) -> u64 {
        self.cuda.cache_bytes()
    }

    fn reusable_cache(&self) -> Option<(u64, usize)> {
        self.cuda.compatible_cache_usage()
    }

    fn total_whole_layers(&self) -> usize {
        self.cuda.resident.borrow().placement().full_layers().len()
    }

    fn synchronize_readers(&mut self, operation: &'static str) -> Result<(), EngError> {
        crate::kernels::cuda::device_synchronize().map_err(|err| EngError::Backend {
            operation,
            message: format!("CUDA synchronize failed during residency transition: {err:?}"),
        })
    }

    fn snapshot_warmth(&mut self) {
        if let Some(aux) = self.aux.as_deref_mut() {
            aux.merge_warm_history(self.cuda.snapshot_cache_warmth());
        }
    }

    fn release_transient_workspace(&mut self) -> u64 {
        self.cuda.release_prefill_workspace()
    }

    fn clear_disposable_cache(&mut self) -> (u64, usize) {
        self.cuda.clear_cache()
    }

    fn refill_disposable_cache(&mut self) -> Result<(u64, usize), EngError> {
        self.cuda.refill_cache()
    }

    fn plan_kv_growth(
        &self,
        needed_tokens: usize,
    ) -> Result<Option<crate::family::mem::residency_transition::KvGrowthPlan>, EngError> {
        let Some(ref attn) = self.cuda.resident_attention else {
            return Ok(None);
        };
        Ok(attn.progressive_growth_plan(needed_tokens)?.map(
            |(target_context, delta_bytes, one_visit_bytes)| {
                crate::family::mem::residency_transition::KvGrowthPlan {
                    target_context,
                    delta_bytes,
                    one_visit_bytes,
                }
            },
        ))
    }

    fn evict_whole_layers_for_headroom(
        &mut self,
        required_free: u64,
    ) -> Result<Vec<u32>, EngError> {
        let mut evicted = Vec::new();
        let mut resident = self.cuda.resident.borrow_mut();
        let mut candidates = resident.placement().full_layers();
        // Evict lowest-visit layers first, preserving the highest-visit core layer.
        candidates.sort_by_key(|&l| {
            (
                self.cuda
                    .layer_visit_counts
                    .get(l as usize)
                    .copied()
                    .unwrap_or(0),
                std::cmp::Reverse(l),
            )
        });
        for layer in candidates {
            if resident.placement().full_layers().len() <= 1
                || (self.cuda.context.memory_info()?.free as u64) >= required_free
            {
                break;
            }
            if resident.evict_whole_layer(layer) > 0 {
                evicted.push(layer);
            }
        }
        Ok(evicted)
    }

    fn resize_physical_kv(
        &mut self,
        target_context: usize,
        populated_tokens: usize,
        swap_floor_bytes: u64,
    ) -> Result<crate::family::mem::residency_transition::KvResizeOutcome, EngError> {
        let attn =
            self.cuda.resident_attention.as_ref().ok_or_else(|| {
                super::super::bad("progressive KV resize without resident attention")
            })?;
        let r = attn.resize_global_kv(
            &self.cuda.context,
            target_context,
            populated_tokens,
            swap_floor_bytes,
        )?;
        Ok(crate::family::mem::residency_transition::KvResizeOutcome {
            old_context: r.old_context,
            new_context: r.new_context,
            old_bytes: r.old_bytes,
            new_bytes: r.new_bytes,
            global_visits: r.global_visits,
            min_free_bytes: r.min_free_bytes,
        })
    }

    fn contract_physical_kv_to_initial(
        &mut self,
    ) -> Result<Option<crate::family::mem::residency_transition::KvResizeOutcome>, EngError> {
        let Some(ref attn) = self.cuda.resident_attention else {
            return Ok(None);
        };
        if !attn.should_contract_on_reset() {
            return Ok(None);
        }
        Ok(attn
            .contract_global_kv_to_initial(&self.cuda.context)?
            .map(
                |r| crate::family::mem::residency_transition::KvResizeOutcome {
                    old_context: r.old_context,
                    new_context: r.new_context,
                    old_bytes: r.old_bytes,
                    new_bytes: r.new_bytes,
                    global_visits: r.global_visits,
                    min_free_bytes: r.min_free_bytes,
                },
            ))
    }

    fn promote_whole_layers(
        &mut self,
        limit: ExpertGrowthLimit,
    ) -> Result<WholeLayerPromotionOutcome, (Vec<u32>, EngError)> {
        let headroom_bytes = limit.headroom_bytes;
        let Some(file) = self.file else {
            return Ok(Default::default());
        };
        let mut candidates: Vec<&ExpertLayer<'_>> = {
            let resident = self.cuda.resident.borrow();
            self.layers
                .iter()
                .filter(|l| {
                    arm_j_promotable_layer(
                        resident.is_compacted(l.layer),
                        resident.placement().has_cold(l.layer),
                    )
                })
                .collect()
        };
        candidates.sort_by_key(|l| {
            (
                std::cmp::Reverse(
                    self.cuda
                        .layer_visit_counts
                        .get(l.layer as usize)
                        .copied()
                        .unwrap_or(0),
                ),
                l.layer,
            )
        });

        let mut promoted = Vec::new();
        let mut bytes_migrated = 0u64;
        let mut min_free_bytes = self.cuda.free_device_bytes().unwrap_or(0);
        let mut pinned_dma = false;
        let mut uploader = self
            .aux
            .as_deref_mut()
            .and_then(|a| a.ensure_uploader(&self.cuda.context));
        let mut resident = self.cuda.resident.borrow_mut();
        for layer_ref in candidates {
            let need: u64 = layer_ref.parts.iter().map(|p| p.bytes.len() as u64).sum();
            let free = match self.cuda.free_device_bytes() {
                Ok(free) => free,
                Err(err) => return Err((promoted, err)),
            };
            if need > limit.remaining(free, bytes_migrated) {
                continue;
            }
            let ok = if let Some(up) = uploader.as_deref_mut() {
                match resident.reload_whole_layer_pinned(
                    &self.cuda.context,
                    up,
                    self.cuda.experts_per_layer,
                    layer_ref,
                    file,
                    headroom_bytes,
                ) {
                    Ok(true) => {
                        pinned_dma = true;
                        true
                    }
                    Ok(false) => break,
                    Err(err) => {
                        note_refused_candidate(self.cuda, layer_ref.layer, need, &err);
                        false
                    }
                }
            } else {
                match resident.reload_whole_layer_with_cache_hint(
                    &self.cuda.context,
                    self.cuda.experts_per_layer,
                    layer_ref,
                    file,
                    false,
                ) {
                    Ok(()) => {
                        let after = self.cuda.free_device_bytes().unwrap_or(0);
                        if after < headroom_bytes {
                            let _ = resident.evict_whole_layer(layer_ref.layer);
                            break;
                        }
                        true
                    }
                    Err(err) => {
                        note_refused_candidate(self.cuda, layer_ref.layer, need, &err);
                        false
                    }
                }
            };
            if ok {
                let after = self.cuda.free_device_bytes().unwrap_or(0);
                min_free_bytes = min_free_bytes.min(after);
                bytes_migrated = bytes_migrated.saturating_add(need);
                promoted.push(layer_ref.layer);
            }
        }
        if let Some(up) = uploader
            && let Err(err) = up.finish()
        {
            return Err((promoted, err));
        }
        Ok(WholeLayerPromotionOutcome {
            promoted_layers: promoted,
            bytes_migrated,
            min_free_bytes,
            pinned_dma,
        })
    }

    fn evict_whole_layers(&mut self, layers: &[u32]) -> u64 {
        let mut resident = self.cuda.resident.borrow_mut();
        let mut freed = 0u64;
        for &l in layers {
            if !resident.is_compacted(l) {
                freed = freed.saturating_add(resident.evict_whole_layer(l));
            }
        }
        freed
    }

    fn preseed_decode_cache(
        &mut self,
        fraction: f64,
        _new_cache_bytes: u64,
    ) -> Result<(usize, u64, f64), EngError> {
        let Some(aux) = self.aux.as_deref_mut() else {
            return Ok((0, 0, 0.0));
        };
        let t0 = Instant::now();
        let layer_map: BTreeMap<u32, &ExpertLayer<'_>> =
            self.layers.iter().map(|l| (l.layer, l)).collect();
        let mut per_layer_hot: Vec<(u32, Vec<u32>)> = Vec::new();
        {
            let cache = self.cuda.cache.borrow();
            let resident = self.cuda.resident.borrow();
            for (&lid, bank) in cache.iter() {
                let max_pre = ((bank.slot_count() as f64) * fraction).round() as usize;
                if max_pre == 0 {
                    continue;
                }
                let mut hot = aux.hot_candidates(lid, max_pre);
                hot.retain(|&expert| {
                    resident
                        .placement()
                        .placement(ExpertId { layer: lid, expert })
                        == Placement::Nvme
                });
                if !hot.is_empty() {
                    per_layer_hot.push((lid, hot));
                }
            }
        }
        if per_layer_hot.is_empty() {
            return Ok((0, 0, 0.0));
        }
        let Some(up) = aux.ensure_uploader(&self.cuda.context) else {
            return Ok((0, 0, 0.0));
        };
        let mut pending_all = Vec::with_capacity(per_layer_hot.len());
        let mut preseeded_experts = 0usize;
        let mut preseeded_bytes = 0u64;
        {
            let mut cache = self.cuda.cache.borrow_mut();
            for (lid, hot) in &per_layer_hot {
                let Some(bank) = cache.get_mut(lid) else {
                    continue;
                };
                let Some(&layer_ref) = layer_map.get(lid) else {
                    continue;
                };
                let (pending, bytes) = bank.enqueue_preseed(
                    &self.cuda.context,
                    up,
                    layer_ref,
                    self.cuda.experts_per_layer,
                    hot,
                    hot.len(),
                )?;
                if !pending.is_empty() {
                    preseeded_experts += pending.len();
                    preseeded_bytes = preseeded_bytes.saturating_add(bytes);
                    pending_all.push((*lid, pending));
                }
            }
        }
        up.finish()?;
        let mut cache = self.cuda.cache.borrow_mut();
        for (lid, pending) in pending_all {
            if let Some(bank) = cache.get_mut(&lid) {
                bank.commit_preseed(pending);
            }
        }
        Ok((
            preseeded_experts,
            preseeded_bytes,
            t0.elapsed().as_secs_f64() * 1e3,
        ))
    }
}

/// Optional projection groups that are not on the device. Every prefill tile stages such a
/// group from the host, so an engine keeps the slow path for its whole life.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(in crate::family::inkling::inkling2) struct UnresidentProjections {
    pub(in crate::family::inkling::inkling2) groups: usize,
    pub(in crate::family::inkling::inkling2) of: usize,
    bytes: u64,
}

impl UnresidentProjections {
    /// The `/v1/engines` row's `degradation` text, or `None` with every optional group resident.
    pub(in crate::family::inkling::inkling2) fn degradation(self) -> Option<String> {
        (self.groups > 0).then(|| {
            format!(
                "{} of {} projection groups stayed on the host; prefill stages them on every tile",
                self.groups, self.of
            )
        })
    }
}

/// How long a load's recovery window lasts. The window opens on the first missing allocation
/// that serving needs (GPU relative attention, or the optional projection groups under
/// `FIFI_INKLING_CUDA_WAIT_FOR_PROJECTIONS`). Every later wait of the same load runs only
/// until that instant, so a load never waits the grace twice. A load that still cannot admit the
/// attention fails (`FIFI_INKLING_CUDA_ALLOW_SLOW_FALLBACK` permits the host path). The groups stay
/// optional except where `FIFI_INKLING_CUDA_REQUIRE_RESIDENT_PROJECTIONS` refuses them.
const RECOVERY_GRACE: Duration = Duration::from_secs(5);
/// The pause before each retry in the window.
const RECOVERY_POLL: Duration = Duration::from_millis(100);

/// The load's one bounded recovery window ([`RECOVERY_GRACE`]).
#[derive(Default)]
struct RecoveryWindow {
    deadline: Option<Instant>,
}

impl RecoveryWindow {
    /// The instant every wait of this load shares. The first caller opens the window.
    fn deadline(&mut self) -> Instant {
        *self
            .deadline
            .get_or_insert_with(|| Instant::now() + RECOVERY_GRACE)
    }
}

pub(in crate::family::inkling::inkling2) use super::dense::{
    ControlledAttentionInput, ControlledRows, PrefillProjection, ResidentController,
};
use super::dense::{LocalInputs, LocalProjection};

pub(in crate::family::inkling::inkling2) struct LocalDecode<'a> {
    pub cursor: (usize, usize),
    pub prep: attention::LocalPrep<'a>,
    pub output: Option<attention::OutputProjection<'a>>,
}

type ControllerPayload<'a> = [&'a [u8]; 3];

enum BatchWeights<'a> {
    Resident(ControllerWeights<'a>),
    Cold(&'a cold_controller::Staging, ControllerPayload<'a>),
}

pub(in crate::family::inkling::inkling2) struct BatchController<'a> {
    cuda: &'a GgufCuda,
    step: &'a DenseStep,
    weights: BatchWeights<'a>,
    shape: [usize; 2],
    capacity: usize,
}

impl BatchController<'_> {
    pub(in crate::family::inkling::inkling2) fn project(
        &self,
        inputs: &[&[f32]],
        role: &str,
    ) -> Result<Vec<[Vec<f32>; 2]>, EngError> {
        let (weights, staged) = match self.weights {
            BatchWeights::Resident(weights) => (weights, false),
            BatchWeights::Cold(buffers, payload) => {
                (buffers.upload(&self.cuda.context, payload)?, true)
            }
        };
        let values = self
            .step
            .project_controller_batch_bounded(
                &self.cuda.context,
                inputs,
                weights,
                self.shape,
                self.capacity,
            )?
            .ok_or_else(|| bad("CUDA controller batch was not admitted"))?;
        if staged {
            static USED: std::sync::Once = std::sync::Once::new();
            USED.call_once(|| eprintln!("Inkling CUDA used staged prefill controller"));
            if self.cuda.prefill_report.is_some() {
                eprintln!(
                    "Inkling CUDA staged prefill controller {}",
                    serde_json::json!({"role": role, "rows": inputs.len()})
                );
            }
        }
        let receipt = || {
            serde_json::json!({
                "role": role, "rows": inputs.len(), "tiles": inputs.len().div_ceil(self.capacity),
            })
        };
        static USED: std::sync::Once = std::sync::Once::new();
        USED.call_once(|| eprintln!("Inkling CUDA used multirow controller {}", receipt()));
        if self.cuda.prefill_report.is_some() {
            eprintln!("Inkling CUDA multirow controller tile report {}", receipt());
        }
        Ok(values)
    }
}

pub(in crate::family::inkling::inkling2) struct ResidentMlpController<'a> {
    context: &'a CudaContext,
    weights: ControllerWeights<'a>,
}

impl ResidentMlpController<'_> {
    pub(in crate::family::inkling::inkling2) fn run<'a>(
        &self,
        scratch: &'a mut ResidentController,
        rows: (&[Vec<f32>], &[Vec<f32>], &[f32]),
        eps: (f32, f32),
    ) -> Result<DeviceRange<'a>, EngError> {
        scratch.run(self.context, self.weights, rows, eps)
    }

    pub(in crate::family::inkling::inkling2) fn run_written_on<'a>(
        &self,
        scratch: &'a mut ResidentController,
        stream: &DeviceStream,
        rows: usize,
        eps: (f32, f32),
    ) -> Result<DeviceRange<'a>, EngError> {
        scratch.run_written_on(self.context, stream, self.weights, rows, eps)
    }

    pub(in crate::family::inkling::inkling2) fn run_written_deferred_on<'a>(
        &self,
        scratch: &'a mut ResidentController,
        stream: &DeviceStream,
        rows: usize,
        eps: (f32, f32),
        health_dst: DeviceRange<'_>,
    ) -> Result<DeviceRange<'a>, EngError> {
        scratch.run_written_deferred_on(self.context, stream, self.weights, rows, eps, health_dst)
    }
}

pub(in crate::family::inkling::inkling2) struct AttentionControllers<'a> {
    cuda: &'a GgufCuda,
    weights: [Option<ControllerWeights<'a>>; 3],
    shape: [usize; 2],
}

impl AttentionControllers<'_> {
    pub(in crate::family::inkling::inkling2) fn grouped_chained_projections<const N: usize>(
        &self,
        inputs: &[[ControlledAttentionInput<'_>; 3]],
        requests: [Option<Projection<'_>>; N],
        eps: f32,
    ) -> Result<Option<Vec<[Vec<f32>; N]>>, EngError> {
        let mut result = Vec::with_capacity(inputs.len());
        let admitted =
            self.grouped_chained_tiles(inputs, requests, (eps, &[], None), |host, _| {
                result.extend(host);
                Ok(())
            })?;
        Ok(admitted.then_some(result))
    }

    /// The controllers, projections, step and tile rows of a chained tile run over `rows` rows,
    /// or none for a run that does not fit.
    #[allow(clippy::type_complexity)]
    fn chained_admission<'s, const N: usize>(
        &'s self,
        requests: [Option<Projection<'_>>; N],
        rows: usize,
        keep: &[usize],
    ) -> Result<
        Option<(
            [ControllerWeights<'s>; 3],
            [Option<ResidentProjection<'s>>; N],
            &'s DenseStep,
            usize,
        )>,
        EngError,
    > {
        let [Some(q), Some(k), Some(v)] = self.weights else {
            return Ok(None);
        };
        let Some(weights) = self
            .cuda
            .attention_group([self.shape[1]; 3], requests)
            .transpose()?
        else {
            return Ok(None);
        };
        if keep.iter().any(|&i| weights[i].is_none()) {
            return Ok(None);
        }
        let (step, capacity) = self.chained_workspace(&weights, rows, !keep.is_empty())?;
        Ok((capacity >= 2).then_some(([q, k, v], weights, step, capacity)))
    }

    /// Read-only pre-flight check that all three controllers, requested projections, and chained
    /// workspace capacity (`>= 2`) admit a single-stream device-tile run.
    pub(in crate::family::inkling::inkling2) fn can_chain_device_tiles<const N: usize>(
        &self,
        requests: [Option<Projection<'_>>; N],
        rows: usize,
        keep: &[usize],
    ) -> Result<bool, EngError> {
        Ok(self.chained_admission(requests, rows, keep)?.is_some())
    }

    /// Single-stream chained device attention tiles executing directly on `stream` with zero
    /// cross-stream event records or waits.
    #[allow(clippy::type_complexity)]
    pub(in crate::family::inkling::inkling2) fn grouped_chained_device_tiles_on<const N: usize>(
        &self,
        stream: &DeviceStream,
        rows: &ControlledRows<'_>,
        requests: [Option<Projection<'_>>; N],
        (eps, keep): (f32, &[usize]),
        mut consume: impl FnMut(Vec<[Vec<f32>; N]>, Option<DeviceRange<'_>>) -> Result<(), EngError>,
    ) -> Result<bool, EngError> {
        if rows.hidden != self.shape[1] {
            return Ok(false);
        }
        let Some((controllers, weights, step, capacity)) =
            self.chained_admission(requests, rows.rows, keep)?
        else {
            return Ok(false);
        };
        let arithmetic = grouped_controller_arithmetic::select();
        for first in (0..rows.rows).step_by(capacity) {
            let count = (rows.rows - first).min(capacity);
            let (host, device, deferred_health) = step
                .controlled_attention_device_batch_on(
                    &self.cuda.context,
                    stream,
                    (rows, (first, count)),
                    controllers,
                    weights,
                    (eps, arithmetic, keep),
                )?
                .ok_or_else(|| bad("admitted CUDA controlled attention batch declined"))?;
            if host.len() != count {
                if deferred_health {
                    let _ = step.drain_transfer_on(stream);
                }
                return Err(bad(
                    "CUDA controlled attention batch returned wrong row count",
                ));
            }
            let consumed = consume(host, device);
            if deferred_health {
                match consumed {
                    Ok(()) => step.finish_device_health_on(stream, 3 * count)?,
                    Err(err) => {
                        let _ = step.drain_transfer_on(stream);
                        return Err(err);
                    }
                }
            } else {
                consumed?;
            }
        }
        Ok(true)
    }

    /// Deferred single-stream [`Self::grouped_chained_device_tiles_on`]. Keeps both non-`keep`
    /// outputs and sidecar rows on the device. Copies each tile's `3 * count` controller-norm
    /// health words D2D into `health_dst`, with zero per-tile D2H copy or host synchronization.
    #[allow(clippy::type_complexity)]
    pub(in crate::family::inkling::inkling2) fn grouped_chained_device_tiles_deferred_on<
        const N: usize,
    >(
        &self,
        stream: &DeviceStream,
        rows: &ControlledRows<'_>,
        requests: [Option<Projection<'_>>; N],
        (eps, keep): (f32, &[usize]),
        health_dst: DeviceRange<'_>,
        mut consume: impl FnMut(
            usize,
            usize,
            Option<DeviceRange<'_>>,
            DeviceRange<'_>,
        ) -> Result<(), EngError>,
    ) -> Result<bool, EngError> {
        if rows.hidden != self.shape[1] {
            return Ok(false);
        }
        if health_dst.bytes() != 3 * rows.rows * size_of::<f32>() {
            return Err(bad("incorrect CUDA controlled attention health extent"));
        }
        let Some((controllers, weights, step, capacity)) =
            self.chained_admission(requests, rows.rows, keep)?
        else {
            return Ok(false);
        };
        let arithmetic = grouped_controller_arithmetic::select();
        let words = size_of::<f32>();
        for first in (0..rows.rows).step_by(capacity) {
            let count = (rows.rows - first).min(capacity);
            let tile_health = health_dst.slice(3 * first * words, 3 * count * words)?;
            let (host_out, side) = step
                .controlled_attention_device_batch_deferred_on(
                    &self.cuda.context,
                    stream,
                    (rows, (first, count)),
                    controllers,
                    weights,
                    (eps, arithmetic, keep),
                    tile_health,
                )?
                .ok_or_else(|| bad("admitted CUDA controlled attention batch declined"))?;
            let side = side.ok_or_else(|| bad("missing resident Inkling query tile"))?;
            consume(first, count, host_out, side)?;
        }
        Ok(true)
    }

    #[allow(clippy::type_complexity)]
    pub(in crate::family::inkling::inkling2) fn grouped_chained_tiles<const N: usize>(
        &self,
        inputs: &[[ControlledAttentionInput<'_>; 3]],
        requests: [Option<Projection<'_>>; N],
        (eps, keep, scales): (f32, &[usize], Option<&[[[f32; 2]; 3]]>),
        mut consume: impl FnMut(Vec<[Vec<f32>; N]>, Option<DeviceRange<'_>>) -> Result<(), EngError>,
    ) -> Result<bool, EngError> {
        let Some(([q, k, v], weights, step, capacity)) =
            self.chained_admission(requests, inputs.len(), keep)?
        else {
            return Ok(false);
        };
        if scales.is_some_and(|s| s.len() != inputs.len()) {
            return Err(bad("invalid Inkling controller gate scale row count"));
        }
        let arithmetic = grouped_controller_arithmetic::select();
        for (index, chunk) in inputs.chunks(capacity).enumerate() {
            let first = index * capacity;
            let tile_scales = scales.map(|s| &s[first..first + chunk.len()]);
            let (host, device) = step
                .controlled_attention_batch(
                    &self.cuda.context,
                    chunk,
                    [q, k, v],
                    weights,
                    (eps, arithmetic, keep, tile_scales),
                )?
                .ok_or_else(|| bad("admitted CUDA controlled attention batch declined"))?;
            if host.len() != chunk.len() {
                return Err(bad(
                    "CUDA controlled attention batch returned wrong row count",
                ));
            }
            consume(host, device)?;
        }
        if !keep.is_empty() && self.cuda.prefill_report.is_some() {
            eprintln!(
                "Inkling CUDA grouped query tiles {}",
                serde_json::json!({"rows": inputs.len(), "tile_rows": capacity,
                    "tiles": inputs.len().div_ceil(capacity),
                    "wide": !std::ptr::eq(step, &self.cuda.step),
                    "gate_upload_bytes_saved": scales.map_or(0, |s| s.len() * 6 * (self.shape[1] - 1) * 4)})
            );
        }
        Ok(true)
    }

    fn chained_workspace<const N: usize>(
        &self,
        weights: &[Option<ResidentProjection<'_>>; N],
        rows: usize,
        resident_query: bool,
    ) -> Result<(&DenseStep, usize), EngError> {
        let step = &self.cuda.step;
        let baseline = step
            .controlled_attention_batch_capacity(self.shape, *weights)?
            .unwrap_or(0);
        if resident_query
            && rows > baseline
            && let Some(wide) = &self.cuda.controlled_attention_step
        {
            let capacity = wide
                .controlled_attention_batch_capacity(self.shape, *weights)?
                .unwrap_or(0);
            let desired = controller_workspace::target_rows();
            let target = PROMPT_TILES
                .into_iter()
                .chain([controller_workspace::TILE_ROWS])
                .find(|&r| r <= capacity && r <= desired)
                .unwrap_or(controller_workspace::TILE_ROWS);
            if capacity >= target && target > baseline {
                return Ok((wide, target));
            }
        }
        Ok((step, baseline))
    }

    pub(in crate::family::inkling::inkling2) fn chained_projections<const N: usize>(
        &self,
        inputs: [ControlledAttentionInput<'_>; 3],
        requests: [Option<Projection<'_>>; N],
        eps: f32,
    ) -> Result<Option<[Vec<f32>; N]>, EngError> {
        let [Some(q), Some(k), Some(v)] = self.weights else {
            return Ok(None);
        };
        let Some(weights) = self.cuda.attention_group([self.shape[1]; 3], requests) else {
            return Ok(None);
        };
        self.cuda
            .step
            .controlled_attention(&self.cuda.context, inputs, [q, k, v], weights?, eps)
    }

    pub(in crate::family::inkling::inkling2) fn local_decode(
        &self,
        inputs: [ControlledAttentionInput<'_>; 3],
        requests: [Option<Projection<'_>>; 8],
        decode: LocalDecode<'_>,
    ) -> Result<Option<attention::LocalResult>, EngError> {
        let [Some(q), Some(k), Some(v)] = self.weights else {
            return Ok(None);
        };
        let eps = decode.prep.math.eps;
        self.cuda.local_decode(
            LocalInputs::Controlled(inputs, [q, k, v], eps),
            self.shape[1],
            requests,
            decode,
        )
    }

    pub(in crate::family::inkling::inkling2) fn project(
        &self,
        inputs: &[[&[f32]; 3]],
        multirow: bool,
    ) -> Result<Vec<[ControllerOutput; 3]>, EngError> {
        if multirow && inputs.len() > 1 {
            let capacity = self.cuda.step.controller_batch_capacity(self.shape)?;
            if capacity >= 2 {
                let controllers = self.weights.map(|weights| {
                    weights.map(|weights| BatchController {
                        cuda: self.cuda,
                        step: &self.cuda.step,
                        weights: BatchWeights::Resident(weights),
                        shape: self.shape,
                        capacity,
                    })
                });
                return project_controller_roles(controllers, inputs);
            }
        }
        let rows: Vec<_> = inputs
            .iter()
            .flat_map(|row| self.weights.into_iter().zip(row))
            .filter_map(|(weights, &input)| weights.map(|weights| ControllerRow { weights, input }))
            .collect();
        let values = self
            .cuda
            .step
            .controller_rows(&self.cuda.context, &rows, self.shape)?;
        if self.cuda.prefill_report.is_some() {
            eprintln!(
                "Inkling CUDA grouped controllers {}",
                serde_json::json!({"attention_rows": inputs.len(), "controller_rows": rows.len()})
            );
        }
        let mut values = values.into_iter();
        Ok(inputs
            .iter()
            .map(|_| {
                self.weights.map(|weights| {
                    weights.map(|_| {
                        values
                            .next()
                            .expect("each resident controller produced a row")
                    })
                })
            })
            .collect())
    }
}

pub(in crate::family::inkling::inkling2) fn project_controller_roles(
    controllers: [Option<BatchController<'_>>; 3],
    inputs: &[[&[f32]; 3]],
) -> Result<Vec<[ControllerOutput; 3]>, EngError> {
    let mut result = vec![[None, None, None]; inputs.len()];
    for (index, controller) in controllers.into_iter().enumerate() {
        let Some(controller) = controller else {
            continue;
        };
        let role = ["q", "k", "v"][index];
        let gates: Vec<_> = inputs.iter().map(|row| row[index]).collect();
        for (row, projection) in result.iter_mut().zip(controller.project(&gates, role)?) {
            row[index] = Some(projection);
        }
    }
    Ok(result)
}

fn projection_bytes(matrices: &[GgufDenseUpload<'_>]) -> u64 {
    matrices
        .iter()
        .map(|item| item.matrix.codes.len() as u64)
        .sum()
}

fn upload_projections(
    context: &CudaContext,
    matrices: &[GgufDenseUpload<'_>],
) -> Result<Projections, EngError> {
    matrices
        .iter()
        .map(|GgufDenseUpload { matrix, dtype }| {
            let codes = upload_tensor(context, matrix.codes)?;
            let weight = Resident {
                codes,
                shape: matrix.shape,
            };
            Ok((matrix.name.to_owned(), (weight, *dtype)))
        })
        .collect()
}

fn projection_group(name: &str) -> &str {
    name.rsplit_once('.').map_or(name, |(stem, _)| stem)
}

fn optional_groups<'a, 'm>(
    matrices: &'a [GgufDenseUpload<'m>],
) -> impl Iterator<Item = &'a [GgufDenseUpload<'m>]> + 'a {
    matrices.chunk_by(|a, b| projection_group(a.matrix.name) == projection_group(b.matrix.name))
}

fn upload_optional_projections(
    context: &CudaContext,
    matrices: &[GgufDenseUpload<'_>],
    dense: &mut Projections,
    headroom: u64,
    window: &mut RecoveryWindow,
) -> Result<(), EngError> {
    // A controller needs all three matrices resident to use one upload and readback.
    for group in optional_groups(matrices) {
        upload_group(context, group, dense, headroom)?;
    }
    if !Switch::WaitForProjections.on() {
        return Ok(());
    }
    let (of, mut left) = left_groups(matrices, |name| dense.contains_key(name));
    if left.is_empty() {
        return Ok(());
    }
    let started = Instant::now();
    let mut wait = DeviceWait {
        context,
        dense,
        headroom,
        deadline: window.deadline(),
    };
    let attempts = wait_for_left_groups(&mut wait, &mut left)?;
    eprintln!(
        "Inkling CUDA projection wait: {} ms, {} placement attempts, {} of {} projection \
         groups resident, {} left on the host",
        started.elapsed().as_millis(),
        attempts,
        of - left.len(),
        of,
        left.len()
    );
    Ok(())
}

/// What the wait needs: whether its grace is over, the pause before each round of attempts, and one
/// attempt at a group. `upload_optional_projections` supplies the device and the real clock. The
/// tests supply a script.
trait ProjectionWait {
    fn expired(&self) -> bool;
    fn pause(&mut self);
    fn try_place(&mut self, group: &[GgufDenseUpload<'_>]) -> Result<bool, EngError>;
}

/// Waits for the memory a transient consumer took and places the groups the first pass left. It
/// stops after no group is left, the grace is over, or an attempt fails. It runs before the
/// admission steps that read `dense` and free memory to decide the prefill path. A wait here
/// recovers the groups and keeps the fast decisions. Returns the number of placement attempts.
fn wait_for_left_groups(
    wait: &mut impl ProjectionWait,
    left: &mut Vec<&[GgufDenseUpload<'_>]>,
) -> Result<usize, EngError> {
    let mut attempts = 0;
    while !left.is_empty() && !wait.expired() {
        wait.pause();
        let mut index = 0;
        while index < left.len() {
            attempts += 1;
            if wait.try_place(left[index])? {
                left.swap_remove(index);
            } else {
                index += 1;
            }
        }
    }
    Ok(attempts)
}

/// The device and the real clock behind [`wait_for_left_groups`].
struct DeviceWait<'a> {
    context: &'a CudaContext,
    dense: &'a mut Projections,
    headroom: u64,
    deadline: Instant,
}

impl ProjectionWait for DeviceWait<'_> {
    fn expired(&self) -> bool {
        Instant::now() >= self.deadline
    }

    fn pause(&mut self) {
        std::thread::sleep(RECOVERY_POLL);
    }

    fn try_place(&mut self, group: &[GgufDenseUpload<'_>]) -> Result<bool, EngError> {
        upload_group(self.context, group, self.dense, self.headroom)
    }
}

/// What the admission wait of the relative attention needs: whether the recovery window is over,
/// the pause before each retry, and one admission attempt. The device supplies the real clock
/// and memory. The tests supply a script.
trait AdmissionWait {
    fn expired(&self) -> bool;
    fn pause(&mut self);
    fn try_admit(&mut self) -> Result<bool, EngError>;
}

/// Retries an admission that did not fit until it fits, the window is over, or an attempt
/// fails. Returns whether the allocation was admitted and how many attempts were made.
fn wait_for_admission(wait: &mut impl AdmissionWait) -> Result<(bool, usize), EngError> {
    let mut attempts = 0;
    while !wait.expired() {
        wait.pause();
        attempts += 1;
        if wait.try_admit()? {
            return Ok((true, attempts));
        }
    }
    Ok((false, attempts))
}

/// The device and the real clock behind [`wait_for_admission`].
struct DeviceAdmission<'a> {
    context: &'a CudaContext,
    charge_reserve: bool,
    /// The qualified progressive default of the attempt that left the plan unadmitted.
    progressive_default: bool,
    plan: Option<attention::Plan>,
    attention: Option<attention::ResidentAttention>,
    deadline: Instant,
}

impl AdmissionWait for DeviceAdmission<'_> {
    fn expired(&self) -> bool {
        Instant::now() >= self.deadline
    }

    fn pause(&mut self) {
        std::thread::sleep(RECOVERY_POLL);
    }

    fn try_admit(&mut self) -> Result<bool, EngError> {
        let plan = self
            .plan
            .take()
            .expect("the plan of an unadmitted attention");
        match plan.try_load_with_progressive_default(
            self.context,
            self.charge_reserve,
            self.progressive_default,
        )? {
            Ok(attention) => {
                self.attention = Some(attention);
                Ok(true)
            }
            Err(plan) => {
                self.plan = Some(plan);
                Ok(false)
            }
        }
    }
}

/// Waits in the recovery window for the memory the relative attention needs and retries its
/// admission. Serving needs it. Without it, prefill and decode run on the host path, about two
/// orders of magnitude slower, so a load that still cannot admit it fails. The opt-in
/// `FIFI_INKLING_CUDA_ALLOW_SLOW_FALLBACK` serves on the host path instead and the row says
/// so. The retry admits with the qualified progressive default of the attempt that left the
/// plan unadmitted.
fn recover_attention(
    plan: attention::Plan,
    context: &CudaContext,
    charge_reserve: bool,
    progressive_default: bool,
    window: &mut RecoveryWindow,
    host_attention: &mut Option<&'static str>,
) -> Result<Option<attention::ResidentAttention>, EngError> {
    let started = Instant::now();
    let required = plan.min_required_free_bytes(charge_reserve)?;
    let mut wait = DeviceAdmission {
        context,
        charge_reserve,
        progressive_default,
        plan: Some(plan),
        attention: None,
        deadline: window.deadline(),
    };
    let (admitted, attempts) = wait_for_admission(&mut wait)?;
    let free = context.memory_info()?.free as u64;
    eprintln!(
        "Inkling CUDA attention wait: {} ms, {} attempts, relative attention {}; needs {required} B, \
         {free} B free",
        started.elapsed().as_millis(),
        attempts,
        if admitted {
            "admitted"
        } else {
            "still not admitted"
        }
    );
    if admitted {
        return Ok(wait.attention);
    }
    if !Switch::AllowSlowFallback.on() {
        return Err(EngError::MemoryPlan(format!(
            "GPU relative attention is not admitted after a recovery wait of {} ms ({} attempts; \
             it needs {required} B and {free} B is free). Without it the engine would serve on \
             the host path, about two orders of magnitude slower, so it is not serviceable. \
             Reload the engine when the memory returns, or set \
             FIFI_INKLING_CUDA_ALLOW_SLOW_FALLBACK=1 to serve on the host path",
            started.elapsed().as_millis(),
            attempts,
        )));
    }
    *host_attention =
        Some("GPU relative attention is not admitted; prefill and decode run on the host path");
    Ok(None)
}

/// Uploads one group where free device memory covers it and leaves the headroom after it
/// becomes resident. `false` leaves the group on the host.
fn upload_group(
    context: &CudaContext,
    group: &[GgufDenseUpload<'_>],
    dense: &mut Projections,
    headroom: u64,
) -> Result<bool, EngError> {
    let free = (context.memory_info()?.free as u64).saturating_sub(headroom);
    if projection_bytes(group) > free {
        return Ok(false);
    }
    let uploaded = upload_projections(context, group)?;
    if (context.memory_info()?.free as u64) < headroom {
        return Ok(false);
    }
    dense.extend(uploaded);
    Ok(true)
}

/// The optional groups with a matrix `placed` does not know, and how many optional groups
/// there are.
fn left_groups<'a, 'm>(
    optional: &'a [GgufDenseUpload<'m>],
    placed: impl Fn(&str) -> bool,
) -> (usize, Vec<&'a [GgufDenseUpload<'m>]>) {
    let mut of = 0;
    let mut left = Vec::new();
    for group in optional_groups(optional) {
        of += 1;
        if !group.iter().all(|item| placed(item.matrix.name)) {
            left.push(group);
        }
    }
    (of, left)
}

/// Accounts the optional groups that no admission step placed. That lets the `/v1/engines` row
/// report whether this engine stages its controllers on every prefill tile for its whole life.
/// `refuse` fails the load instead. `waited` says whether the load waited first.
fn settle_projections(
    optional: &[GgufDenseUpload<'_>],
    placed: impl Fn(&str) -> bool,
    refuse: bool,
    waited: bool,
) -> Result<UnresidentProjections, EngError> {
    let (of, left) = left_groups(optional, placed);
    let bytes: u64 = left.iter().map(|group| projection_bytes(group)).sum();
    if !left.is_empty() && refuse {
        let later = if waited {
            format!(" and {} s later", RECOVERY_GRACE.as_secs())
        } else {
            String::new()
        };
        return Err(EngError::MemoryPlan(format!(
            "{} of {} projection groups ({} B) are not on the device when the load \
             reaches them{}: free device memory does not cover them, and the engine \
             would stage them on every prefill tile",
            left.len(),
            of,
            bytes,
            later,
        )));
    }
    let unresident = UnresidentProjections {
        groups: left.len(),
        of,
        bytes,
    };
    if unresident.groups > 0 {
        eprintln!(
            "Inkling CUDA left {} of {} projection groups ({} B) on the host: free device \
             memory did not cover them at load, so prefill stages them",
            unresident.groups, unresident.of, unresident.bytes
        );
    }
    Ok(unresident)
}

pub(in crate::family::inkling::inkling2) struct Options {
    pub direct: bool,
    pub packed: bool,
    pub group_projections: bool,
    pub stream: bool,
    pub budget: u64,
    pub cache_reserve: Option<u64>,
    pub resident_attention: Option<attention::Plan>,
    pub allow_device_routing: bool,
    pub context_limit: usize,
}

struct LoadPlans<'a> {
    hidden: usize,
    ff: usize,
    elements: usize,
    stage: [usize; 2],
    group_attention: bool,
    attention_rows: usize,
    batch_experts: bool,
    route_plan: Option<router::RoutePlan>,
    route_bytes: usize,
    plan: DensePlan,
    admission: crate::kernels::cuda::Admission,
    tensors: u64,
    required: Vec<GgufDenseUpload<'a>>,
    optional: Vec<GgufDenseUpload<'a>>,
}

fn build_dense_and_route_plan<'a>(
    dense: Vec<GgufDenseUpload<'a>>,
    spec: &super::TextSpec,
    layers: &[ExpertLayer<'_>],
    packed: bool,
    group_projections: bool,
    allow_device_routing: bool,
) -> Result<LoadPlans<'a>, EngError> {
    let hidden = spec.hidden_size as usize;
    let ff = spec.intermediate_size as usize;
    let rows = hidden.max(2 * ff);
    let shape = dense.iter().fold([rows, hidden.max(ff)], |[r, c], item| {
        [r.max(item.matrix.shape[0]), c.max(item.matrix.shape[1])]
    });
    let elements = rows * hidden.max(ff);
    let stage = [2 * elements, elements / 16];
    let group_attention = Switch::GroupAttention.on();
    let [rows, columns] = shape;
    let attention_rows = dense
        .iter()
        .filter(|item| item.matrix.name.contains(".attn."))
        .map(|item| item.matrix.shape[0])
        .max()
        .unwrap_or(0);
    let packed_outputs = if group_attention {
        rows.max(3 * hidden + 8 * attention_rows)
    } else {
        rows
    };
    let batch_experts = packed && Switch::BatchExperts.on();
    let device_route =
        allow_device_routing && group_projections && batch_experts && Switch::DeviceRouting.on();
    let route_shape = device_route.then(|| router::route_shape(spec));
    let route_plan = route_shape
        .map(|shape| router::RoutePlan::new(shape, layers))
        .transpose()?;
    let route_bytes = route_plan.as_ref().map_or(0, router::RoutePlan::bytes);
    let route_input = route_shape.map_or(0, |shape| hidden + shape.n_expert + 1);
    let plan = DensePlan::new(
        [packed_outputs, columns.max(route_input)],
        hidden,
        spec.core.gate_rank as usize,
    )?;
    let (required, optional): (Vec<_>, Vec<_>) = dense
        .into_iter()
        .partition(|item| item.dtype != DenseDtype::F32);
    let tensors = projection_bytes(&required);
    let (admission, _) = CudaContext::fixed_projection_plan(shape)?;
    Ok(LoadPlans {
        hidden,
        ff,
        elements,
        stage,
        group_attention,
        attention_rows,
        batch_experts,
        route_plan,
        route_bytes,
        plan,
        admission,
        tensors,
        required,
        optional,
    })
}

struct PreAdmitState {
    partial_resident_attention: bool,
    remaining_plan: Option<attention::Plan>,
    pre_admitted: Option<attention::ResidentAttention>,
    unadmitted: Option<attention::Plan>,
    unadmitted_progressive: bool,
    pre_attn_ms: f64,
}

struct LoadLayerStats {
    layer_expert_bytes: Vec<u64>,
    layer_visit_counts: Vec<usize>,
    total_file_expert_bytes: u64,
}

struct StreamUpgrade<'a> {
    batch_experts: bool,
    stream_banks: &'a mut Option<crate::expert_tier::CudaStreamBanks>,
    stream_plan: Option<crate::expert_tier::StreamBankPlan>,
    device_headroom: u64,
    batch_streamed: &'a mut bool,
    stream_bytes: &'a mut u64,
}

struct AttentionLoadInput<'a> {
    pre_admitted: Option<attention::ResidentAttention>,
    plan: Option<attention::Plan>,
    unadmitted: Option<attention::Plan>,
    unadmitted_progressive: bool,
    partial_resident_attention: bool,
    evict_cfg: &'a MoeEvictConfig,
    stats: &'a LoadLayerStats,
    window: &'a mut RecoveryWindow,
    stream: StreamUpgrade<'a>,
}

type AttentionLoadOutcome = (
    Option<attention::ResidentAttention>,
    Option<&'static str>,
    Vec<u32>,
);

struct GgufLoad<'a, 'b> {
    context: &'a CudaContext,
    spec: &'a super::TextSpec,
    opts: &'a Options,
    layers: &'a [ExpertLayer<'b>],
    file: &'a MappedFile,
}

impl GgufLoad<'_, '_> {
    fn pre_admit_partial_attention(
        &self,
        full_expert_fit: bool,
        mut resident_attention_plan: Option<attention::Plan>,
    ) -> Result<PreAdmitState, EngError> {
        // Qualified on constrained partial-fit packed CUDA (exact greedy parity, +48.5% prefill,
        // +33.7% decode, 0 OOMs up to 128K): activate automatically when env is unset, while
        // preserving explicit `FIFI_INKLING_CUDA_PARTIAL_RESIDENT_ATTENTION=0` rollback.
        let partial_resident_attention = Switch::PartialResidentAttention
            .value()
            .unwrap_or(self.opts.packed && !full_expert_fit);
        let t_pre_attn = Instant::now();
        let mut pre_admitted = None;
        let mut unadmitted = None;
        let mut unadmitted_progressive = false;
        if !full_expert_fit
            && partial_resident_attention
            && let Some(plan) = resident_attention_plan.take()
        {
            let charge_reserve = Switch::ResidentAttentionReserve.on();
            // Qualified constrained partial-fit path: enable progressive physical KV by default
            // unless explicitly disabled via `FIFI_PROGRESSIVE_KV=0`. A plan that this attempt
            // does not admit goes to the recovery window, which retries it with the same default.
            match plan.try_load_with_progressive_default(
                self.context,
                charge_reserve,
                self.opts.packed,
            )? {
                Ok(attn) => pre_admitted = Some(attn),
                Err(plan) => {
                    unadmitted = Some(plan);
                    unadmitted_progressive = true;
                }
            }
        }
        let pre_attn_ms = if pre_admitted.is_some() {
            t_pre_attn.elapsed().as_secs_f64() * 1e3
        } else {
            0.0
        };
        Ok(PreAdmitState {
            partial_resident_attention,
            remaining_plan: resident_attention_plan,
            pre_admitted,
            unadmitted,
            unadmitted_progressive,
            pre_attn_ms,
        })
    }

    fn summarize_expert_layers(&self, routed_layers: usize, experts: u32) -> LoadLayerStats {
        let mut layer_expert_bytes = vec![0u64; routed_layers];
        for layer in self.layers {
            let idx = layer.layer as usize;
            if idx < routed_layers && experts > 0 {
                let bytes: u64 = layer.parts.iter().map(|p| p.bytes.len() as u64).sum();
                layer_expert_bytes[idx] = (bytes / u64::from(experts)).max(1);
            }
        }
        let mut layer_visit_counts = vec![0usize; routed_layers];
        for visit in self.spec.visits() {
            if visit.weight_layer < routed_layers {
                layer_visit_counts[visit.weight_layer] += 1;
            }
        }
        let total_file_expert_bytes = self
            .layers
            .iter()
            .flat_map(|layer| layer.parts.iter())
            .map(|part| part.bytes.len() as u64)
            .sum();
        LoadLayerStats {
            layer_expert_bytes,
            layer_visit_counts,
            total_file_expert_bytes,
        }
    }

    fn maybe_upgrade_stream_banks(
        &self,
        stream_banks: &mut Option<crate::expert_tier::CudaStreamBanks>,
        stream_plan: Option<crate::expert_tier::StreamBankPlan>,
        device_headroom: u64,
    ) -> Result<Option<u64>, EngError> {
        let (Some(banks), Some(original)) = (stream_banks.as_mut(), stream_plan) else {
            return Ok(None);
        };
        let gplan = streaming::group_plan(
            self.layers,
            self.spec.n_routed_experts as usize,
            self.spec.num_experts_per_tok as usize,
            original,
        )?;
        let free = (self.context.memory_info()?.free as u64).saturating_sub(device_headroom);
        if gplan.bank_bytes() <= free {
            banks.replace_first(self.context, gplan)?;
            Ok(Some(original.bank_bytes() + gplan.bank_bytes()))
        } else {
            Ok(None)
        }
    }

    fn try_evict_for_resident_attention(
        &self,
        resident: &mut ResidentExperts,
        input: (
            attention::Plan,
            bool,
            &mut AttentionLoadInput<'_>,
            &mut Vec<u32>,
        ),
    ) -> Result<Result<attention::ResidentAttention, attention::Plan>, EngError> {
        let (plan, charge_reserve, load_in, evicted_layers) = input;
        let experts = self.spec.n_routed_experts as u32;
        let free_before = self.context.memory_info()?.free as u64;
        let required = plan.min_required_free_bytes(charge_reserve)?;
        let deficit_bytes = required.saturating_sub(free_before).max(1);
        let whole_layers = resident.placement().full_layers();
        let layer_vram: Vec<u64> = (0..load_in.stats.layer_expert_bytes.len())
            .map(|l| resident.layer_vram_bytes(l as u32))
            .collect();
        let Some(chosen) = select_whole_layers_for_deficit(
            &whole_layers,
            &layer_vram,
            &load_in.stats.layer_visit_counts,
            load_in.evict_cfg.max_evict_pct,
            deficit_bytes,
        ) else {
            return Ok(Err(plan));
        };
        if chosen.is_empty() {
            return Ok(Err(plan));
        }
        let mut freed_bytes = 0u64;
        for &l in &chosen {
            freed_bytes = freed_bytes.saturating_add(resident.evict_whole_layer(l));
        }
        match plan.try_load(self.context, charge_reserve)? {
            Ok(attn) => {
                if load_in.stream.batch_experts
                    && !*load_in.stream.batch_streamed
                    && batch_streamed_allowed(false, true)
                    && let Some(new_bytes) = self.maybe_upgrade_stream_banks(
                        load_in.stream.stream_banks,
                        load_in.stream.stream_plan,
                        load_in.stream.device_headroom,
                    )?
                {
                    *load_in.stream.stream_bytes = new_bytes;
                    *load_in.stream.batch_streamed = true;
                }
                let free_after = self.context.memory_info()?.free as u64;
                let chosen_visits: Vec<usize> = chosen
                    .iter()
                    .map(|&l| {
                        load_in
                            .stats
                            .layer_visit_counts
                            .get(l as usize)
                            .copied()
                            .unwrap_or(0)
                    })
                    .collect();
                let trigger = if load_in.evict_cfg.enabled {
                    "explicit"
                } else {
                    "conditional-default; FIFI_MOE_EVICT=0 disables"
                };
                eprintln!(
                    "Inkling cuda: moe_evict evicted {} experts across {} layers ({chosen:?}, visits={chosen_visits:?}, freed {:.1} MiB, trigger={trigger}) to unlock ResidentAttention (free {:.1} -> {:.1} MiB)",
                    chosen.len() * experts as usize,
                    chosen.len(),
                    freed_bytes as f64 / (1024.0 * 1024.0),
                    free_before as f64 / (1024.0 * 1024.0),
                    free_after as f64 / (1024.0 * 1024.0),
                );
                *evicted_layers = chosen;
                Ok(Ok(attn))
            }
            Err(plan) => {
                for &l in &chosen {
                    if let Some(layer_ref) = self.layers.iter().find(|entry| entry.layer == l) {
                        resident.reload_whole_layer(self.context, experts, layer_ref, self.file)?;
                    }
                }
                eprintln!(
                    "Inkling cuda: moe_evict could not unlock ResidentAttention (free_before={:.1} MiB, need={:.1} MiB); rolled back cleanly",
                    free_before as f64 / (1024.0 * 1024.0),
                    required as f64 / (1024.0 * 1024.0),
                );
                Ok(Err(plan))
            }
        }
    }

    fn resolve_resident_attention(
        &self,
        resident: &mut ResidentExperts,
        mut input: AttentionLoadInput<'_>,
    ) -> Result<AttentionLoadOutcome, EngError> {
        let mut evicted_layers: Vec<u32> = Vec::new();
        let mut host_attention: Option<&'static str> = None;
        let all_experts_at_attn =
            resident.placement().full_layers().len() == self.spec.stored_layers();
        let mut unadmitted = input.unadmitted.take();
        let pre_admitted = input.pre_admitted.take();
        let plan = input.plan.take();
        let resident_attention = if let Some(attn) = pre_admitted {
            let full = resident.placement().full_layers().len();
            let free = self.context.memory_info()?.free;
            eprintln!(
                "Inkling CUDA relative attention admitted with partial expert residency ({full}/{} full expert layers, {free} free device bytes)",
                self.spec.stored_layers(),
            );
            Some(attn)
        } else {
            match (
                plan,
                resident_attention_admission(all_experts_at_attn, input.partial_resident_attention),
            ) {
                (Some(plan), ResidentAttentionAdmission::Immediate) => {
                    let charge_reserve = Switch::ResidentAttentionReserve.on();
                    match plan.try_load(self.context, charge_reserve)? {
                        Ok(attn) => Some(attn),
                        Err(plan)
                            if input.evict_cfg.allows_conditional_default()
                                && self.opts.packed
                                && input.stream.stream_banks.is_some() =>
                        {
                            match self.try_evict_for_resident_attention(
                                resident,
                                (plan, charge_reserve, &mut input, &mut evicted_layers),
                            )? {
                                Ok(attn) => Some(attn),
                                Err(plan) => {
                                    unadmitted = Some(plan);
                                    None
                                }
                            }
                        }
                        Err(plan) => {
                            if input.evict_cfg.explicitly_disabled
                                && self.opts.packed
                                && input.stream.stream_banks.is_some()
                            {
                                eprintln!(
                                    "Inkling cuda: moe_evict skipped ResidentAttention fallback (explicitly disabled via FIFI_MOE_EVICT)"
                                );
                            }
                            unadmitted = Some(plan);
                            None
                        }
                    }
                }
                (Some(plan), ResidentAttentionAdmission::Partial) => {
                    let charge_reserve = Switch::ResidentAttentionReserve.on();
                    match plan.try_load(self.context, charge_reserve)? {
                        Ok(attn) => {
                            let full = resident.placement().full_layers().len();
                            let free = self.context.memory_info()?.free;
                            eprintln!(
                                "Inkling CUDA relative attention admitted with partial expert residency ({full}/{} full expert layers, {free} free device bytes)",
                                self.spec.stored_layers(),
                            );
                            Some(attn)
                        }
                        Err(plan) => {
                            unadmitted = Some(plan);
                            None
                        }
                    }
                }
                (Some(_), ResidentAttentionAdmission::Rejected) => {
                    eprintln!("Inkling CUDA relative attention requires resident expert weights");
                    host_attention = Some(
                        "GPU relative attention is off: the expert weights are not all resident",
                    );
                    None
                }
                (None, _) => None,
            }
        };
        let resident_attention = match unadmitted {
            Some(plan) => recover_attention(
                plan,
                self.context,
                Switch::ResidentAttentionReserve.on(),
                input.unadmitted_progressive,
                input.window,
                &mut host_attention,
            )?,
            None => resident_attention,
        };
        Ok((resident_attention, host_attention, evicted_layers))
    }

    fn admit_optional_projections_post_experts(
        &self,
        optional: &[GgufDenseUpload<'_>],
        dense: &mut Projections,
        resident_attention: Option<&attention::ResidentAttention>,
        window_and_flags: (&mut RecoveryWindow, u64, bool),
    ) -> Result<(), EngError> {
        let (window, device_headroom, device_prefill) = window_and_flags;
        let headroom = resident_attention.map_or(
            device_headroom,
            attention::ResidentAttention::projection_headroom,
        );
        upload_optional_projections(self.context, optional, dense, headroom, window)?;
        if self.opts.allow_device_routing
            && self.opts.group_projections
            && controller_residency::enabled()
            && resident_attention.is_some()
            && let Some(workspace) = controller_residency::expert_workspace(
                self.spec,
                self.opts.context_limit,
                device_prefill,
            )
        {
            controller_residency::admit(self.context, optional, dense, [headroom, workspace])?;
        }
        Ok(())
    }

    fn admit_token_controller_paths(
        &self,
        optional: &[GgufDenseUpload<'_>],
        dense: &Projections,
        state: (bool, bool, bool, bool, usize),
    ) -> Result<
        (
            Option<cold_controller::Staging>,
            Option<DenseStep>,
            Projections,
        ),
        EngError,
    > {
        let (
            full_expert_fit,
            all_experts_resident,
            device_prefill,
            has_resident_attention,
            attn_rows,
        ) = state;
        if !full_expert_fit || !self.opts.group_projections {
            return Ok((None, None, Projections::new()));
        }
        let hidden = self.spec.hidden_size as usize;
        let cold_controller = if self.spec.core.gate_rank != 0
            && Switch::StagePrefillControllers.on()
            && optional.iter().any(|item| {
                item.matrix.name.contains(".controllers.") && !dense.contains_key(item.matrix.name)
            }) {
            cold_controller::Staging::admit(
                self.context,
                [self.spec.core.gate_rank as usize, hidden],
            )?
        } else {
            None
        };
        let controlled_attention_step = if device_prefill
            && has_resident_attention
            && controller_workspace::enabled()
            && let Some(max_output) = attn_rows.checked_mul(8)
            && let Some(expert_bytes) =
                controller_residency::expert_workspace(self.spec, self.opts.context_limit, true)
        {
            controller_workspace::admit(
                self.context,
                [self.spec.core.gate_rank as usize, hidden, max_output],
                expert_bytes,
            )?
        } else {
            None
        };
        let token_controllers =
            if all_experts_resident && has_resident_attention && Switch::ResidentToken.on() {
                token_controllers::load(
                    self.context,
                    optional,
                    dense,
                    controller_residency::expert_workspace(
                        self.spec,
                        self.opts.context_limit,
                        device_prefill,
                    ),
                )?
            } else {
                Projections::new()
            };
        Ok((
            cold_controller,
            controlled_attention_step,
            token_controllers,
        ))
    }

    fn init_moe_heat_and_evict(
        &self,
        resident: &ResidentExperts,
        resident_attention: Option<&attention::ResidentAttention>,
        stats: &LoadLayerStats,
        evict_cfg: &MoeEvictConfig,
        evicted_layers: &[u32],
    ) -> Result<(Option<StepMoeHeat>, Option<RefCell<MoeEvictController>>), EngError> {
        let routed_layers = stats.layer_expert_bytes.len();
        let routed_visits = self.spec.visits().len();
        let experts_per_layer = self.spec.n_routed_experts as usize;
        let top_k = self.spec.num_experts_per_tok as usize;
        let total_experts = (routed_layers as u64)
            .saturating_mul(experts_per_layer as u64)
            .max(1);
        let resident_experts = resident.placement().resident_experts() as u64;
        let mean_expert_bytes = if resident_experts > 0 && resident.bytes() > 0 {
            (resident.bytes() / resident_experts).max(1)
        } else {
            (stats.total_file_expert_bytes / total_experts).max(1)
        };
        let fallback_kv_bytes = {
            let global_visits = self
                .spec
                .visits()
                .iter()
                .filter(|v| v.attention == super::super::Attention::Global)
                .count()
                .max(1) as u64;
            global_visits
                .saturating_mul(self.spec.num_key_value_heads)
                .saturating_mul(self.spec.head_dim)
                .saturating_mul(2 * size_of::<f32>() as u64)
                .max(1)
        };
        let kv_bytes_per_cell = resident_attention
            .map_or(fallback_kv_bytes, |attn| {
                attn.kv_bytes_per_global_position(self.spec)
            })
            .max(1);
        let geom = MoeHeatGeometry::with_default_granule(
            routed_layers,
            experts_per_layer,
            top_k,
            mean_expert_bytes,
            kv_bytes_per_cell,
        )
        .with_routed_visits_per_token(routed_visits);
        let evict_active = evict_cfg.enabled || !evicted_layers.is_empty();
        let force_gpu_heat = evict_cfg.enabled
            || (!evicted_layers.is_empty() && MoeHeatConfig::from_env()?.is_none());
        let heat = StepMoeHeat::from_env_or_gpu(self.context, "inkling2", geom, force_gpu_heat)?;
        let evict = if evict_active && routed_layers > 0 {
            let per_layer: Vec<u64> = stats
                .layer_expert_bytes
                .iter()
                .map(|&b| if b > 0 { b } else { mean_expert_bytes })
                .collect();
            let active_cfg = evict_cfg
                .enabled_for_eviction()
                .resolve_policy_for_packed_cuda(
                    self.context,
                    geom,
                    self.opts.packed,
                    !evict_cfg.enabled,
                )?;
            let mut ctrl =
                MoeEvictController::with_cuda_context(self.context, geom, active_cfg, per_layer)?;
            if !evicted_layers.is_empty() {
                let mut migrations = Vec::with_capacity(evicted_layers.len() * experts_per_layer);
                let (mut gross, mut dec_bytes, mut pre_bytes) = (0u64, 0u64, 0u64);
                let nominal_bytes_per_us = (ctrl.report().observed_pcie_gb_s * 1e3).max(1.0);
                for &l in evicted_layers {
                    let li = l as usize;
                    let eb = stats
                        .layer_expert_bytes
                        .get(li)
                        .copied()
                        .filter(|&b| b > 0)
                        .unwrap_or(mean_expert_bytes);
                    let visits = stats
                        .layer_visit_counts
                        .get(li)
                        .copied()
                        .unwrap_or(1)
                        .max(1) as u64;
                    let layer_dec = visits.saturating_mul(top_k as u64).saturating_mul(eb);
                    dec_bytes = dec_bytes.saturating_add(layer_dec);
                    pre_bytes = pre_bytes.saturating_add(
                        visits.saturating_mul(eb.saturating_mul(experts_per_layer as u64)),
                    );
                    let per_exp_us = ((layer_dec as f64
                        / (experts_per_layer.max(1) as f64 * nominal_bytes_per_us))
                        * 1_000.0)
                        .round()
                        .max(0.0) as u64;
                    for e in 0..experts_per_layer {
                        migrations.push(ExpertMigration {
                            layer: li,
                            expert: e,
                            bytes: eb,
                            marginal_decode_us_per_tok_x1000: per_exp_us,
                        });
                        gross = gross.saturating_add(eb);
                    }
                }
                ctrl.commit_plan(&EvictPlan {
                    reason: EvictPlanReason::PressureEvict,
                    epoch: 0,
                    gross_evict_bytes: gross,
                    restore_bytes: 0,
                    to_evict: migrations,
                    to_restore: Vec::new(),
                    resulting_net_reclaimed_bytes: gross
                        .saturating_sub(active_cfg.staging_reserve_bytes),
                    projected_decode_reload_us_per_tok: dec_bytes as f64 / nominal_bytes_per_us,
                    projected_prefill_bytes_per_k_tok: pre_bytes,
                });
            }
            let mode = if evict_cfg.enabled {
                "FIFI_MOE_EVICT=1"
            } else {
                "conditional-default"
            };
            eprintln!(
                "inkling2 cuda: moe_evict armed ({mode}, policy={} [{}], layers={routed_layers}, visits={routed_visits}, decode_budget={:.0} us/tok, prefill_budget={} MiB/1K, max_pct={}%)",
                active_cfg.policy.as_str(),
                active_cfg.policy_resolution_source(),
                active_cfg.decode_reload_budget_us_per_token,
                active_cfg.prefill_pcie_budget_bytes_per_k_tokens >> 20,
                active_cfg.max_evict_pct,
            );
            Some(RefCell::new(ctrl))
        } else {
            None
        };
        Ok((heat, evict))
    }

    fn init_phase_residency(
        &self,
        stats: &LoadLayerStats,
        resident: &ResidentExperts,
        device_headroom: u64,
        mut phase_cfg: crate::family::mem::phase_residency::PhaseResidencyConfig,
    ) -> Result<Option<RefCell<PhaseResidencyRuntime>>, EngError> {
        use crate::family::mem::phase_residency::{
            DEFAULT_MIN_NET_GAIN_MS, PhaseResidencyController, PhaseThroughput, ResidencyGeometry,
            ResidencyMode, TransitionCostModel,
        };
        use crate::family::mem::resource_cost::warm_upload_prior_gib_s;
        let routed_layers = stats.layer_expert_bytes.len();
        let experts = self.spec.n_routed_experts;
        if routed_layers == 0 || !phase_cfg.resolved_enabled(true) {
            return Ok(None);
        }
        phase_cfg.enabled = true;
        // Require at least ~1.5 s net savings by default when using pinned DMA so tiny
        // short-chat prompts (~39 tokens) stay in Mode H without churning VRAM.
        if (phase_cfg.min_net_gain_ms - DEFAULT_MIN_NET_GAIN_MS).abs() < 1e-6
            && std::env::var_os("FIFI_PHASE_RESIDENCY_MIN_GAIN_MS").is_none()
        {
            phase_cfg.min_net_gain_ms = 1_500.0;
        }
        let mut per_layer_total = vec![0u64; routed_layers];
        for layer in self.layers {
            if let Some(slot) = per_layer_total.get_mut(layer.layer as usize) {
                *slot = layer.parts.iter().map(|p| p.bytes.len() as u64).sum();
            }
        }
        let fallback_layer = (stats.total_file_expert_bytes / routed_layers as u64).max(1);
        for b in &mut per_layer_total {
            if *b == 0 {
                *b = fallback_layer;
            }
        }
        let free_above_headroom =
            (self.context.memory_info()?.free as u64).saturating_sub(device_headroom);
        let expert_budget_bytes = resident
            .bytes()
            .saturating_add(free_above_headroom)
            .min(self.opts.budget);
        let geom = ResidencyGeometry::new(
            per_layer_total,
            stats.layer_visit_counts.clone(),
            experts as usize,
            expert_budget_bytes,
        )?;
        let (hardware, _, initial_pcie) = resolve_cuda_context_link(self.context);
        let initial_warm_gb_s = warm_upload_prior_gib_s(initial_pcie, hardware);
        let cost_model = TransitionCostModel {
            // Prior from the negotiated link or the device class (refined online via EWMA).
            warm_pcie_gb_s: initial_warm_gb_s,
            cache_reuse_fraction: 0.0,
            decode_preseed_fraction: phase_cfg.preseed_fraction,
            slot_rebuild_ms: 150.0,
            temp_headroom_bytes: device_headroom.min(256 << 20),
            ..Default::default()
        };
        let mut ctrl = PhaseResidencyController::new(
            geom,
            phase_cfg,
            cost_model,
            PhaseThroughput {
                prefill_tok_s: 13.2,
                decode_tok_s: 8.5,
            },
            PhaseThroughput {
                prefill_tok_s: 27.5,
                decode_tok_s: 4.0,
            },
            ResidencyMode::DecodeAdaptiveCache,
        )
        .with_hardware(hardware);
        ctrl.observe_pcie_link(initial_pcie);
        eprintln!(
            "Inkling Arm J phase residency armed {}",
            serde_json::json!({
                "activation": phase_cfg.activation_label(),
                "expert_budget_bytes": expert_budget_bytes,
                "breakeven_margin": phase_cfg.breakeven_margin,
                "min_net_gain_ms": phase_cfg.min_net_gain_ms,
                "min_dwell_turns": phase_cfg.min_dwell_turns,
                "preseed_fraction": phase_cfg.preseed_fraction,
                "pcie_link_gen": initial_pcie.map(|l| l.generation),
                "pcie_link_width": initial_pcie.map(|l| l.width),
                "initial_warm_pcie_gb_s": (initial_warm_gb_s * 1000.0).round() / 1000.0,
                "initial_warm_prior_is_measured": false,
                "hardware_class": format!("{hardware:?}"),
                "initial_whole_layers": resident.placement().full_layers(),
            })
        );
        Ok(Some(RefCell::new(PhaseResidencyRuntime {
            transition: crate::family::mem::residency_transition::PhaseTransitionRuntime::new(ctrl),
            aux: InklingPhaseAux {
                uploader: None,
                warm_history: BTreeMap::new(),
                routing_counts: vec![vec![0.0; experts as usize]; routed_layers],
            },
        })))
    }
}

struct LoadSummary<'a, 'b> {
    spec: &'a super::TextSpec,
    opts: &'a Options,
    dense: &'a Projections,
    optional: &'a [GgufDenseUpload<'b>],
    resident: &'a ResidentExperts,
    route_scratch: Option<&'a router::RouteScratch>,
    has_moe_scratch: bool,
    plan_device_bytes: usize,
    stage: [usize; 2],
    stream_bytes: u64,
    q8_activations: bool,
    batch_streamed: bool,
    prefill_resident: bool,
    profile: bool,
    load_profile_on: bool,
    t_start: Instant,
    t_opt: Instant,
    ms: [f64; 4],
}

fn log_gguf_cuda_load(s: &LoadSummary<'_, '_>) {
    let sum_bytes = |kind: Option<DenseDtype>| {
        s.dense
            .values()
            .filter(|(_, dtype)| kind.is_none_or(|kind| kind == *dtype))
            .map(|(weight, _)| weight.codes.bytes() as u64)
            .sum::<u64>()
    };
    if let Some(scratch) = s.route_scratch {
        let layers: Vec<_> = s
            .resident
            .placement()
            .full_layers()
            .into_iter()
            .filter(|&layer| {
                scratch.has_layer(layer)
                    && s.dense
                        .get(&format!("model.llm.layers.{layer}.mlp.gate.weight"))
                        .is_some_and(|(_, dtype)| *dtype == DenseDtype::F32)
            })
            .collect();
        let visits = s
            .spec
            .visits()
            .iter()
            .filter(|visit| layers.contains(&(visit.weight_layer as u32)))
            .count();
        eprintln!(
            "Inkling GGUF CUDA device routing {}",
            serde_json::json!({"layers": layers, "visits": visits})
        );
    }
    if s.load_profile_on {
        let r = |v: f64| (v * 10.0).round() / 10.0;
        let [
            cuda_ctx_ms,
            dense_and_scratch_ms,
            expert_upload_ms,
            resident_attn_ms,
        ] = s.ms;
        eprintln!(
            "fifi: load_profile {}",
            serde_json::json!({
                "family": "inkling2",
                "phase": "gguf_cuda",
                "cuda_ctx_ms": r(cuda_ctx_ms),
                "dense_and_scratch_ms": r(dense_and_scratch_ms),
                "expert_upload_ms": r(expert_upload_ms),
                "resident_attn_ms": r(resident_attn_ms),
                "optional_proj_ms": r(s.t_opt.elapsed().as_secs_f64() * 1e3),
                "resident_dense_bytes": sum_bytes(None),
                "resident_expert_bytes": s.resident.bytes(),
                "total_ms": r(s.t_start.elapsed().as_secs_f64() * 1e3),
            })
        );
    }
    eprintln!(
        "Inkling GGUF CUDA projections {}",
        serde_json::json!({"resident_projection_count": s.dense.len(), "resident_bf16_bytes": sum_bytes(Some(DenseDtype::Bf16)), "resident_f32_bytes": sum_bytes(Some(DenseDtype::F32)), "resident_dense_bytes": sum_bytes(None), "packed_gguf": s.opts.packed, "q8_1_projection_activations": s.q8_activations, "batched_resident_experts": s.has_moe_scratch, "batched_streamed_experts": s.batch_streamed, "batched_resident_prefill": s.prefill_resident,
            "direct_resident_nvfp4": s.opts.direct || s.opts.packed, "cold_stream_device_bytes": s.stream_bytes, "packed_expert_staging_bytes": s.stage[0] + s.stage[1], "dense_stream_arena_bytes": s.plan_device_bytes,
            "resident_expert_bytes": s.resident.bytes(),
            "resident_expert_layers": s.resident.placement().full_layers(),
            "resident_expert_count": s.resident.placement().resident_experts()})
    );
    if s.profile {
        let admitted: Vec<_> = s
            .optional
            .iter()
            .map(|item| item.matrix.name)
            .filter(|name| s.dense.contains_key(*name))
            .collect();
        eprintln!(
            "Inkling GGUF CUDA optional projections {}",
            serde_json::json!(admitted)
        );
    }
}

struct ResidentMoe {
    shape: GgufMoeShape,
    scratch: DeviceBuffer,
}

struct Packed {
    codes: Vec<u8>,
    scales: Vec<u8>,
}

pub(in crate::family::inkling::inkling2) struct ExpertView<'a> {
    pub id: ExpertId,
    pub part: usize,
    pub kind: GgufType,
    pub shape: [usize; 2],
    pub bytes: &'a [u8],
    pub factor: f32,
}

impl GgufCuda {
    pub(in crate::family::inkling::inkling2) fn context(&self) -> &CudaContext {
        &self.context
    }

    /// The `/v1/engines` row's `degradation` text: what serving does without, or `None` with
    /// nothing missing.
    pub(in crate::family::inkling::inkling2) fn degradation(&self) -> Option<String> {
        let parts = [
            self.host_attention.map(str::to_owned),
            self.unresident.degradation(),
        ]
        .into_iter()
        .flatten()
        .collect::<Vec<_>>();
        (!parts.is_empty()).then(|| parts.join("; "))
    }

    pub(in crate::family::inkling::inkling2) fn moe_heat_disables_graph(&self) -> bool {
        self.moe_heat
            .as_ref()
            .is_some_and(StepMoeHeat::disables_graph)
    }

    pub(in crate::family::inkling::inkling2) fn record_moe_heat_graph_step(
        &self,
        captured: bool,
        replayed: bool,
    ) {
        if let Some(heat) = self.moe_heat.as_ref() {
            heat.record_graph_step(captured, replayed);
        }
    }

    pub(in crate::family::inkling::inkling2) fn on_moe_heat_step_end(
        &self,
        stream: &DeviceStream,
        is_prefill: bool,
    ) -> Result<(), EngError> {
        if let Some(heat) = self.moe_heat.as_ref() {
            heat.on_step_end(&self.context, stream, is_prefill)?;
        }
        Ok(())
    }

    pub(in crate::family::inkling::inkling2) fn bind_resource_ledger(
        &self,
        ledger: &std::sync::Arc<crate::family::mem::ResourceLedger>,
        adopt: bool,
    ) {
        let pinned = self
            .phase_residency
            .as_ref()
            .and_then(|rt| rt.borrow().aux.uploader.as_ref().map(|u| u.pinned_bytes()))
            .unwrap_or(0);
        self.resident
            .borrow_mut()
            .bind_resource_ledger(ledger, pinned, adopt);
    }

    pub(in crate::family::inkling::inkling2) fn on_host_moe_heat_step_end(
        &self,
        is_prefill: bool,
    ) -> Result<(), EngError> {
        if let Some(heat) = self.moe_heat.as_ref()
            && let Some(attn) = self.resident_attention.as_ref()
        {
            heat.on_step_end(&self.context, attn.stream(), is_prefill)?;
        }
        Ok(())
    }

    #[cfg(test)]
    pub(in crate::family::inkling::inkling2) fn evict_whole_layer_for_test(
        &self,
        layer: u32,
    ) -> u64 {
        self.resident.borrow_mut().evict_whole_layer(layer)
    }

    #[cfg(test)]
    pub(in crate::family::inkling::inkling2) fn cold_layers_for_test(&self) -> Vec<u32> {
        let resident = self.resident.borrow();
        (0..self.routed_layers as u32)
            .filter(|&l| resident.placement().has_cold(l))
            .collect()
    }

    #[cfg(test)]
    pub(in crate::family::inkling::inkling2) fn set_forced_host_route_layers_for_test(
        &self,
        layers: &[u32],
    ) {
        let mut set = self.forced_host_route_layers.borrow_mut();
        set.clear();
        set.extend(layers.iter().copied());
    }

    #[cfg(test)]
    pub(in crate::family::inkling::inkling2) fn batch_streamed_for_test(&self) -> bool {
        self.batch_streamed
    }

    pub(in crate::family::inkling::inkling2) fn fence_moe_heat_stream(
        &self,
        stream: &DeviceStream,
    ) -> Result<(), EngError> {
        if let Some(heat) = self.moe_heat.as_ref() {
            heat.fence_stream(stream)?;
        }
        Ok(())
    }

    pub(in crate::family::inkling::inkling2) fn moe_heat_report(&self) -> Option<MoeHeatReport> {
        self.moe_heat.as_ref().map(StepMoeHeat::report)
    }

    pub(in crate::family::inkling::inkling2) fn moe_heat_counts(
        &self,
    ) -> Option<crate::family::mem::moe_heat::MoeHeatCountsSnapshot> {
        let heat = self.moe_heat.as_ref()?;
        let attn = self.resident_attention.as_ref()?;
        let layer_map: Vec<usize> = (0..self.routed_layers).collect();
        crate::family::step::moe_heat_gpu::moe_heat_counts_from_map(
            Some(heat),
            &self.context,
            attn.stream(),
            &layer_map,
        )
    }

    fn sync_for_cassette(&self, synced: &mut bool) -> Result<(), EngError> {
        if !*synced {
            if let Some(attn) = self.resident_attention.as_ref() {
                attn.stream().synchronize()?;
            }
            crate::kernels::cuda::device_synchronize().map_err(|err| EngError::Backend {
                operation: "inkling2_cassette_sync",
                message: format!("CUDA synchronize failed for cassette swap: {err:?}"),
            })?;
            *synced = true;
        }
        Ok(())
    }

    pub(in crate::family::inkling::inkling2) fn validate_cassette_slice(
        &self,
        id: ExpertId,
        part: usize,
        slice_len: usize,
    ) -> Result<(), EngError> {
        self.resident
            .borrow()
            .validate_cassette_slice(id, part, self.experts_per_layer, slice_len)
    }

    pub(in crate::family::inkling::inkling2) fn read_cassette_slice(
        &self,
        id: ExpertId,
        part: usize,
        synced: &mut bool,
        out: &mut [u8],
    ) -> Result<bool, EngError> {
        self.resident.borrow().read_cassette_slice(
            &self.context,
            id,
            part,
            self.experts_per_layer,
            || self.sync_for_cassette(synced),
            out,
        )
    }

    pub(in crate::family::inkling::inkling2) fn write_cassette_slice(
        &self,
        id: ExpertId,
        part: usize,
        synced: &mut bool,
        data: &[u8],
    ) -> Result<bool, EngError> {
        let wrote = self.resident.borrow().write_cassette_slice(
            &self.context,
            id,
            part,
            self.experts_per_layer,
            || self.sync_for_cassette(synced),
            data,
        )?;
        if let Some(bank) = self.cache.borrow_mut().get_mut(&id.layer) {
            bank.invalidate_expert(id.expert);
        }
        Ok(wrote)
    }

    pub(in crate::family::inkling::inkling2) fn moe_evict_report(&self) -> Option<MoeEvictReport> {
        self.moe_evict.as_ref().map(|ctrl| ctrl.borrow().report())
    }

    pub(super) fn record_moe_evict_reload(&self, bytes: u64, elapsed_us: u64) {
        if let Some(ctrl) = self.moe_evict.as_ref() {
            ctrl.borrow_mut().record_physical_reload(bytes, elapsed_us);
        }
    }

    pub(super) fn observe_host_moe_ids(
        &self,
        layer: u32,
        is_prefill: bool,
        n_tokens: usize,
        ids: &[crate::expert_tier::ExpertId],
    ) {
        if let Some(heat) = self.moe_heat.as_ref()
            && !ids.is_empty()
        {
            let raw: Vec<i32> = ids.iter().map(|id| id.expert as i32).collect();
            heat.observe_host_ids(layer as usize, is_prefill, n_tokens, &raw);
        }
        if let Some(rt) = self.phase_residency.as_ref()
            && !ids.is_empty()
            && let Ok(mut guard) = rt.try_borrow_mut()
        {
            guard.aux.observe_routes(layer, ids);
        }
    }

    pub(in crate::family::inkling::inkling2) fn runtime_per_expert_evict_armed(&self) -> bool {
        self.runtime_per_expert_evict
            && self.packed_gguf
            && self.stream_banks.is_some()
            && self.moe_evict.is_some()
            && self.moe_heat.is_some()
    }

    pub(in crate::family::inkling::inkling2) fn free_vram_bytes(&self) -> Option<u64> {
        self.context.memory_info().ok().map(|info| info.free as u64)
    }

    pub(in crate::family::inkling::inkling2) fn has_evicted_experts(&self) -> bool {
        #[cfg(test)]
        if !self.forced_host_route_layers.borrow().is_empty() {
            return true;
        }
        if self
            .moe_evict
            .as_ref()
            .is_some_and(|ctrl| ctrl.borrow().has_evicted())
        {
            return true;
        }
        let resident = self.resident.borrow();
        (0..self.routed_layers as u32).any(|l| resident.placement().has_cold(l))
    }

    /// Runtime per-expert physical compaction driven by `MoeEvictController::plan`
    /// and live `StepMoeHeat` telemetry. Returns `(evicted_experts_delta, bytes_freed)`.
    pub(in crate::family::inkling::inkling2) fn reclaim_experts_for_demand(
        &self,
        layers: &[residency::ExpertLayer<'_>],
        file: &MappedFile,
        deficit_bytes: u64,
        prefill_active: bool,
    ) -> Result<(usize, u64), EngError> {
        use crate::family::mem::moe_evict::MemoryPressureDemand;
        use std::collections::BTreeSet;
        if !self.runtime_per_expert_evict
            || !self.packed_gguf
            || self.stream_banks.is_none()
            || deficit_bytes == 0
        {
            return Ok((0, 0));
        }
        let (Some(heat), Some(ctrl_cell)) = (self.moe_heat.as_ref(), self.moe_evict.as_ref())
        else {
            return Ok((0, 0));
        };
        let demand = MemoryPressureDemand {
            deficit_bytes,
            slack_bytes: 0,
            prefill_active,
            prefill_chunk_tokens: 512,
            allow_cold_boot: false,
            force_restore_all: false,
            ..Default::default()
        };
        let started = std::time::Instant::now();
        let free_before = self.free_vram_bytes().unwrap_or(0);
        crate::kernels::cuda::device_synchronize().map_err(|err| EngError::Backend {
            operation: "inkling2_compact_sync",
            message: format!("CUDA synchronize failed before eviction plan: {err:?}"),
        })?;
        let plan = heat.with_epoch_tracker(|tracker| ctrl_cell.borrow().plan(tracker, demand));
        let Some(plan) = plan else {
            return Ok((0, 0));
        };
        if plan.to_evict.is_empty() {
            return Ok((0, 0));
        }
        let n_exp = self.experts_per_layer as usize;
        let mut by_layer: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
        for mig in &plan.to_evict {
            by_layer
                .entry(mig.layer as u32)
                .or_default()
                .push(mig.expert);
        }
        let arm_j_promoted: BTreeSet<u32> = self
            .phase_residency
            .as_ref()
            .map(|rt| {
                rt.borrow()
                    .transition
                    .promoted_layers
                    .iter()
                    .copied()
                    .collect()
            })
            .unwrap_or_default();
        let mut resident = self.resident.borrow_mut();
        let mut total_freed = 0u64;
        let mut compacted_layers = BTreeSet::new();
        for (&lid, evict_exps) in &by_layer {
            let Some(layer) = layers.iter().find(|l| l.layer == lid) else {
                continue;
            };
            // Never commit phantom evictions against layers that are already wholly cold
            // (unloaded at startup, evicted by progressive KV, or managed by Arm J), and never
            // compact a layer currently promoted by Arm J (otherwise prepare_decode_residency or
            // reset_phase_residency would evict the compacted layer out from under MoeEvictController).
            if arm_j_promoted.contains(&lid)
                || (!resident.is_compacted(lid) && resident.placement().has_cold(lid))
            {
                continue;
            }
            let mut mask: Vec<bool> = (0..n_exp)
                .map(|e| {
                    resident
                        .placement()
                        .placement(crate::expert_tier::ExpertId {
                            layer: lid,
                            expert: e as u32,
                        })
                        == Placement::Gpu
                })
                .collect();
            for &e in evict_exps {
                if e < n_exp {
                    mask[e] = false;
                }
            }
            let delta = resident.apply_layer_mask(
                &self.context,
                self.experts_per_layer,
                layer,
                file,
                &mask,
            )?;
            if delta < 0 {
                total_freed = total_freed.saturating_add((-delta) as u64);
            }
            compacted_layers.insert(lid);
        }
        drop(resident);
        if compacted_layers.is_empty() {
            return Ok((0, 0));
        }
        let mut committed = plan;
        committed
            .to_evict
            .retain(|m| compacted_layers.contains(&(m.layer as u32)));
        let evicted_count = committed.to_evict.len();
        let _ = heat.with_epoch_tracker(|tracker| {
            ctrl_cell
                .borrow_mut()
                .commit_plan_with_heat(&committed, tracker, 512);
        });
        if evicted_count > 0 {
            let free_after = self.free_vram_bytes().unwrap_or(0);
            let rep = ctrl_cell.borrow().report();
            eprintln!(
                "inkling2 cuda: moe_evict compacted {evicted_count} experts across {} layers (total {}/{}, freed {:.1} MiB, net {:.1} MiB, free {:.1} -> {:.1} MiB, elapsed {:.1} ms, proj {:.3} ms/tok, pcie {:.1} GB/s)",
                compacted_layers.len(),
                rep.evicted_experts,
                rep.total_experts,
                total_freed as f64 / (1024.0 * 1024.0),
                rep.net_reclaimed_bytes as f64 / (1024.0 * 1024.0),
                free_before as f64 / (1024.0 * 1024.0),
                free_after as f64 / (1024.0 * 1024.0),
                started.elapsed().as_secs_f64() * 1_000.0,
                rep.projected_decode_reload_us_per_tok / 1_000.0,
                rep.observed_pcie_gb_s,
            );
        }
        Ok((evicted_count, total_freed))
    }

    /// Runtime per-expert restoration on idle VRAM slack driven by `MoeEvictController::plan`.
    /// Restores compacted/evicted layers back to contiguous `whole_layer` residency after all
    /// experts of a layer return to GPU. This enables `ResidentToken` CUDA Graph re-entry. Returns
    /// `(restored_experts_delta, bytes_restored)`.
    pub(in crate::family::inkling::inkling2) fn restore_experts_on_slack(
        &self,
        layers: &[residency::ExpertLayer<'_>],
        file: &MappedFile,
        slack_bytes: u64,
        prefill_active: bool,
    ) -> Result<(usize, u64), EngError> {
        use crate::family::mem::moe_evict::MemoryPressureDemand;
        use std::collections::BTreeSet;
        if !self.runtime_per_expert_evict || !self.packed_gguf || slack_bytes == 0 {
            return Ok((0, 0));
        }
        let (Some(heat), Some(ctrl_cell)) = (self.moe_heat.as_ref(), self.moe_evict.as_ref())
        else {
            return Ok((0, 0));
        };
        let demand = MemoryPressureDemand {
            deficit_bytes: 0,
            slack_bytes,
            prefill_active,
            prefill_chunk_tokens: 512,
            allow_cold_boot: false,
            force_restore_all: false,
            ..Default::default()
        };
        let started = std::time::Instant::now();
        let free_before = self.free_vram_bytes().unwrap_or(0);
        crate::kernels::cuda::device_synchronize().map_err(|err| EngError::Backend {
            operation: "inkling2_compact_sync",
            message: format!("CUDA synchronize failed before eviction plan: {err:?}"),
        })?;
        let plan = heat.with_epoch_tracker(|tracker| ctrl_cell.borrow().plan(tracker, demand));
        let Some(plan) = plan else {
            return Ok((0, 0));
        };
        if plan.to_restore.is_empty() {
            return Ok((0, 0));
        }
        let n_exp = self.experts_per_layer as usize;
        let mut by_layer: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
        for mig in &plan.to_restore {
            by_layer
                .entry(mig.layer as u32)
                .or_default()
                .push(mig.expert);
        }
        let arm_j_guard = self.phase_residency.as_ref().map(|rt| rt.borrow());
        let mut resident = self.resident.borrow_mut();
        let mut total_restored = 0u64;
        let mut restored_layers = BTreeSet::new();
        for (&lid, add_exps) in &by_layer {
            let phase_promoted = arm_j_guard
                .as_ref()
                .is_some_and(|rt| rt.transition.promoted_layers.contains(&lid));
            if !MoeEvictController::is_layer_restorable_by_evict(
                phase_promoted,
                resident.is_compacted(lid),
            ) {
                continue;
            }
            let Some(layer) = layers.iter().find(|l| l.layer == lid) else {
                continue;
            };
            let mut mask: Vec<bool> = (0..n_exp)
                .map(|e| {
                    resident
                        .placement()
                        .placement(crate::expert_tier::ExpertId {
                            layer: lid,
                            expert: e as u32,
                        })
                        == Placement::Gpu
                })
                .collect();
            for &e in add_exps {
                if e < n_exp {
                    mask[e] = true;
                }
            }
            let delta = resident.apply_layer_mask(
                &self.context,
                self.experts_per_layer,
                layer,
                file,
                &mask,
            )?;
            if delta > 0 {
                total_restored = total_restored.saturating_add(delta as u64);
            }
            restored_layers.insert(lid);
        }
        drop(resident);
        if restored_layers.is_empty() {
            return Ok((0, 0));
        }
        let mut committed = plan;
        committed
            .to_restore
            .retain(|m| restored_layers.contains(&(m.layer as u32)));
        let restored_count = committed.to_restore.len();
        let _ = heat.with_epoch_tracker(|tracker| {
            ctrl_cell
                .borrow_mut()
                .commit_plan_with_heat(&committed, tracker, 512);
        });
        if restored_count > 0 {
            let free_after = self.free_vram_bytes().unwrap_or(0);
            let rep = ctrl_cell.borrow().report();
            eprintln!(
                "inkling2 cuda: moe_evict restored {restored_count} experts across {} layers (remaining {}/{}, restored {:.1} MiB, free {:.1} -> {:.1} MiB, elapsed {:.1} ms, pcie {:.1} GB/s)",
                restored_layers.len(),
                rep.evicted_experts,
                rep.total_experts,
                total_restored as f64 / (1024.0 * 1024.0),
                free_before as f64 / (1024.0 * 1024.0),
                free_after as f64 / (1024.0 * 1024.0),
                started.elapsed().as_secs_f64() * 1_000.0,
                rep.observed_pcie_gb_s,
            );
        }
        Ok((restored_count, total_restored))
    }

    /// Evaluates opt-in adaptive zero-net-VRAM in-place expert swaps (`FIFI_MOE_EVICT_POLICY` !=
    /// `static`) at epoch boundaries for compacted layers. It is an O(1) no-op for the default
    /// static policy, with no compacted layers, or before cadence/epoch cooldown elapses.
    pub(in crate::family::inkling::inkling2) fn plan_compacted_rebalance(
        &self,
        is_prefill: bool,
        backing_is_nvme_default: bool,
    ) -> Option<RebalancePlan> {
        if !self.runtime_per_expert_evict
            || !self.packed_gguf
            || !self.resident.borrow().has_compacted_layers()
        {
            return None;
        }
        let (Some(heat), Some(ctrl_cell)) = (self.moe_heat.as_ref(), self.moe_evict.as_ref())
        else {
            return None;
        };
        let mut plan = heat.with_epoch_tracker(|tracker| {
            ctrl_cell.borrow_mut().plan_rebalance_if_due_for_device(
                tracker,
                is_prefill,
                backing_is_nvme_default,
                || crate::family::mem::resource_cost::cuda_memory_used_ratio(&self.context),
            )
        })??;
        let resident = self.resident.borrow();
        let experts = self.experts_per_layer;
        plan.retain_swaps(|s| {
            matches!(
                (
                    u32::try_from(s.layer),
                    u32::try_from(s.evict_expert),
                    u32::try_from(s.promote_expert),
                ),
                (Ok(l), Ok(e), Ok(p)) if resident.can_swap_compacted_slot(experts, l, e, p)
            )
        })
        .then_some(plan)
    }

    /// Executes a non-empty [`RebalancePlan`] in place against compacted `Bank::Original` slots
    /// with zero net VRAM delta, updating `ResidentExperts`, `MoeEvictController`, and PCIe
    /// timing calibration (kept strictly disjoint from cold reload counters).
    pub(in crate::family::inkling::inkling2) fn apply_compacted_rebalance<'a>(
        &self,
        plan: RebalancePlan,
        mut fetch_expert_parts: impl FnMut(u32, u32) -> Result<[&'a [u8]; 2], EngError>,
    ) -> Result<usize, EngError> {
        if plan.swaps.is_empty() {
            return Ok(0);
        }
        let (Some(heat), Some(ctrl_cell)) = (self.moe_heat.as_ref(), self.moe_evict.as_ref())
        else {
            return Ok(0);
        };
        // Pre-resolve every promoted expert's mapped GGUF slices before syncing or writing VRAM
        // so any binding error aborts cleanly with zero partial mutation.
        let mut resolved = Vec::with_capacity(plan.swaps.len());
        for swap in &plan.swaps {
            let layer = u32::try_from(swap.layer)
                .map_err(|_| bad("Inkling compacted swap layer overflows u32"))?;
            let evict = u32::try_from(swap.evict_expert)
                .map_err(|_| bad("Inkling compacted swap evict expert overflows u32"))?;
            let promote = u32::try_from(swap.promote_expert)
                .map_err(|_| bad("Inkling compacted swap promote expert overflows u32"))?;
            let parts = fetch_expert_parts(layer, promote)?;
            resolved.push((*swap, layer, evict, promote, parts));
        }

        // Fence all streams once per rebalance batch so no active kernel reads an evicted slot.
        crate::kernels::cuda::device_synchronize().map_err(|err| EngError::Backend {
            operation: "inkling2_moe_swap_sync",
            message: format!("CUDA synchronize failed before compacted expert swap: {err:?}"),
        })?;

        let started = Instant::now();
        let mut committed_swaps = Vec::with_capacity(resolved.len());
        let mut uploaded_bytes = 0u64;
        let mut swap_err: Option<EngError> = None;
        let mut torn_evict: Option<(usize, usize, u64)> = None;
        {
            let mut resident = self.resident.borrow_mut();
            for (swap, layer, evict, promote, parts) in resolved {
                if !resident.can_swap_compacted_slot(self.experts_per_layer, layer, evict, promote)
                {
                    continue;
                }
                match resident.swap_compacted_slot(
                    &self.context,
                    self.experts_per_layer,
                    layer,
                    evict,
                    promote,
                    parts,
                ) {
                    Ok(bytes) => {
                        uploaded_bytes = uploaded_bytes.saturating_add(bytes);
                        committed_swaps.push(swap);
                    }
                    Err(err) => {
                        // If `gate_buf` succeeded before `down_buf` failed, `swap_compacted_slot`
                        // fail-closed unmapped `evict` in `ResidentExperts`. Mirror that eviction
                        // into `MoeEvictController` so controller state never desyncs.
                        if resident.placement().placement(ExpertId {
                            layer,
                            expert: evict,
                        }) != Placement::Gpu
                        {
                            torn_evict = Some((swap.layer, swap.evict_expert, swap.bytes));
                        }
                        swap_err = Some(err);
                        break;
                    }
                }
            }
        }
        let elapsed_us = started.elapsed().as_micros().max(1) as u64;
        let (committed_count, summary) = heat
            .with_epoch_tracker(|tracker| {
                ctrl_cell.borrow_mut().commit_compacted_rebalance(
                    tracker,
                    plan.epoch,
                    committed_swaps,
                    swap_err.is_none().then_some((uploaded_bytes, elapsed_us)),
                    torn_evict,
                    512,
                )
            })
            .unwrap_or((0, None));
        if let Some((policy_str, total_swaps, pcie_gb_s)) = summary {
            eprintln!(
                "inkling2 cuda: moe_evict swapped {committed_count} experts at epoch {} (policy={policy_str}, {:.1} MiB in {:.2} ms, total_swaps={total_swaps}, pcie {pcie_gb_s:.1} GB/s)",
                plan.epoch,
                uploaded_bytes as f64 / (1024.0 * 1024.0),
                elapsed_us as f64 / 1_000.0,
            );
        }
        if let Some(err) = swap_err {
            return Err(err);
        }
        Ok(committed_count)
    }

    pub(crate) fn resident_attention(
        &self,
    ) -> Option<(&CudaContext, &attention::ResidentAttention)> {
        self.resident_attention
            .as_ref()
            .map(|attn| (&self.context, attn))
    }

    /// Ensures progressive physical global KV rings cover `needed_tokens`. Before growing, it
    /// reclaims adaptive expert cache slots, and lowest-visit whole layers as needed. It grows
    /// visit-by-visit via bit-exact D2D copy of `[0..populated_tokens]`. Returns `Ok(true)` for a
    /// call that resized global KV rings (caller must invalidate CUDA graphs).
    pub(crate) fn ensure_progressive_kv(
        &self,
        populated_tokens: usize,
        needed_tokens: usize,
    ) -> Result<bool, EngError> {
        self.ensure_progressive_kv_inner(populated_tokens, needed_tokens, true)
    }

    /// Releases any lazily retained prefill device expert workspace (`~142 MiB` on 512-row prompts)
    /// after a device synchronize. Thus phase transitions and progressive KV growth recover the
    /// full expert VRAM budget.
    fn release_prefill_workspace(&self) -> u64 {
        let Some(ws_cell) = self.device_prefill.as_ref() else {
            return 0;
        };
        ws_cell.borrow_mut().release()
    }

    /// Returns a calibrated [`ResourceCostEstimator`] reflecting this runtime's hardware class,
    /// negotiated PCIe link, and online transfer measurements for downstream tier planners.
    pub(in crate::family::inkling::inkling2) fn resolved_cost_estimator(
        &self,
    ) -> crate::family::mem::resource_cost::ResourceCostEstimator {
        if let Some(evict) = self.moe_evict.as_ref() {
            return evict.borrow().cost_estimator().clone();
        }
        if let Some(rt_cell) = self.phase_residency.as_ref() {
            return rt_cell
                .borrow()
                .transition
                .controller
                .cost_estimator()
                .clone();
        }
        crate::family::mem::resource_cost::resolve_cuda_cost_estimator(&self.context)
    }

    /// The device's free bytes: the figure the cache refill and the transitions plan against.
    pub(in crate::family::inkling::inkling2) fn free_device_bytes(&self) -> Result<u64, EngError> {
        Ok(self.context.memory_info()?.free as u64)
    }

    /// Builds an observation-only [`MemoryHeadroomInput`] snapshot from live CUDA memory
    /// facts so `ResourceCostEstimator::check_memory_admission` evaluates admission uniformly.
    fn memory_headroom_input(
        &self,
        reclaimable_bytes: u64,
        transient_peak_bytes: u64,
    ) -> Result<crate::family::mem::resource_cost::MemoryHeadroomInput, EngError> {
        crate::family::mem::resource_cost::cuda_memory_headroom_input(
            &self.context,
            reclaimable_bytes,
            transient_peak_bytes,
            1,
        )
    }

    fn ensure_progressive_kv_inner(
        &self,
        populated_tokens: usize,
        needed_tokens: usize,
        refill_after: bool,
    ) -> Result<bool, EngError> {
        use crate::family::mem::residency_transition::execute_kv_growth;
        let receipt = if let Some(ref rt_cell) = self.phase_residency {
            let mut rt = rt_cell.borrow_mut();
            let PhaseResidencyRuntime { transition, aux } = &mut *rt;
            let mut target = InklingTransitionTarget {
                cuda: self,
                aux: Some(aux),
                layers: &[],
                file: None,
            };
            execute_kv_growth(
                Some(transition),
                &mut target,
                populated_tokens,
                needed_tokens,
                refill_after,
            )?
        } else {
            let mut target = InklingTransitionTarget {
                cuda: self,
                aux: None,
                layers: &[],
                file: None,
            };
            execute_kv_growth(
                None,
                &mut target,
                populated_tokens,
                needed_tokens,
                refill_after,
            )?
        };
        if let Some(r) = receipt {
            eprintln!("Inkling progressive KV grow {}", r.to_json());
            return Ok(true);
        }
        Ok(false)
    }

    /// Coordinates progressive KV growth and Arm J (`FIFI_PHASE_RESIDENCY`)
    /// `Mode H -> Mode I` whole-layer promotion in one transactional pass via shared
    /// `family::mem::residency_transition`.
    pub(in crate::family::inkling::inkling2) fn prepare_prefill_residency(
        &self,
        layers: &[ExpertLayer<'_>],
        file: &MappedFile,
        populated_tokens: usize,
        needed_tokens: usize,
        total_fresh_prefill_tokens: usize,
    ) -> Result<bool, EngError> {
        use crate::family::mem::residency_transition::execute_prefill_transition;
        let pcie_link = resolve_cuda_context_link(&self.context).2;
        let mut rt_guard = self.phase_residency.as_ref().map(|rt| rt.borrow_mut());
        let (transition, aux) = match rt_guard.as_deref_mut() {
            Some(rt) => (Some(&mut rt.transition), Some(&mut rt.aux)),
            None => (None, None),
        };
        let mut target = InklingTransitionTarget {
            cuda: self,
            aux,
            layers,
            file: Some(file),
        };
        let outcome = execute_prefill_transition(
            transition,
            &mut target,
            populated_tokens,
            needed_tokens,
            total_fresh_prefill_tokens,
            pcie_link,
        );
        drop(rt_guard);
        let outcome = match outcome {
            Ok(outcome) => outcome,
            Err(err) => {
                if Switch::Profile.on() {
                    let (_, _, whole_layers) = self.residency_bytes();
                    eprintln!(
                        "Inkling prefill residency refused {}",
                        serde_json::json!({
                            "error": format!("{err:?}"),
                            "free": self.context.memory_info().map(|info| info.free).unwrap_or(0),
                            "whole_layers": whole_layers,
                        })
                    );
                }
                return Err(err);
            }
        };
        if let Some(kv) = &outcome.kv_growth {
            eprintln!("Inkling progressive KV grow {}", kv.to_json());
        }
        if let Some(promo) = &outcome.promotion {
            eprintln!("Inkling Arm J transition {}", promo.to_json());
        }
        Ok(outcome.any_changed())
    }

    /// Transitions Arm J from `Mode I` (`PrefillWholeLayer`) back to `Mode H`
    /// (`DecodeAdaptiveCache`) at decode entry via shared `family::mem::residency_transition`.
    pub(in crate::family::inkling::inkling2) fn prepare_decode_residency(
        &self,
        layers: &[ExpertLayer<'_>],
        expected_decode_tokens: usize,
    ) -> Result<bool, EngError> {
        use crate::family::mem::residency_transition::execute_decode_transition;
        let Some(ref rt_cell) = self.phase_residency else {
            return Ok(false);
        };
        let mut rt = rt_cell.borrow_mut();
        let PhaseResidencyRuntime { transition, aux } = &mut *rt;
        let mut target = InklingTransitionTarget {
            cuda: self,
            aux: Some(aux),
            layers,
            file: None,
        };
        let Some(receipt) =
            execute_decode_transition(transition, &mut target, expected_decode_tokens)?
        else {
            return Ok(false);
        };
        eprintln!("Inkling Arm J transition {}", receipt.to_json());
        Ok(true)
    }

    /// Returns Arm J cleanly to `DecodeAdaptiveCache` on session reset/cancellation before
    /// progressive KV contraction so promoted layers never leak across requests.
    pub(in crate::family::inkling::inkling2) fn reset_phase_residency(
        &self,
    ) -> Result<bool, EngError> {
        use crate::family::mem::residency_transition::execute_reset_phase;
        let Some(ref rt_cell) = self.phase_residency else {
            return Ok(false);
        };
        let mut rt = rt_cell.borrow_mut();
        let PhaseResidencyRuntime { transition, aux } = &mut *rt;
        let mut target = InklingTransitionTarget {
            cuda: self,
            aux: Some(aux),
            layers: &[],
            file: None,
        };
        execute_reset_phase(transition, &mut target)
    }

    /// Feeds observed prefill or decode throughput back into the online Arm J EWMA model.
    pub(in crate::family::inkling::inkling2) fn observe_phase_throughput(
        &self,
        is_prefill: bool,
        tokens: usize,
        elapsed_ms: f64,
    ) {
        if let Some(ref rt_cell) = self.phase_residency {
            rt_cell
                .borrow_mut()
                .transition
                .observe_throughput(is_prefill, tokens, elapsed_ms);
        }
    }

    /// Contracts progressive physical global KV rings back to the initial rung on an empty reset
    /// and immediately returns reclaimed VRAM to adaptive expert cache slots.
    pub(in crate::family::inkling::inkling2) fn contract_progressive_kv_on_reset(
        &self,
    ) -> Result<bool, EngError> {
        use crate::family::mem::residency_transition::execute_reset_contraction;
        let mut target = InklingTransitionTarget {
            cuda: self,
            aux: None,
            layers: &[],
            file: None,
        };
        let Some(receipt) = execute_reset_contraction(&mut target)? else {
            return Ok(false);
        };
        eprintln!("Inkling progressive KV contract {}", receipt.to_json());
        Ok(true)
    }

    pub(in crate::family::inkling::inkling2) fn relative_attention_projection(
        &self,
        name: &str,
        shape: [usize; 2],
    ) -> Result<Option<attention::OutputProjection<'_>>, EngError> {
        let Some(attention) = &self.resident_attention else {
            return Ok(None);
        };
        if attention.projected_rows() != Some(shape[0]) {
            return Ok(None);
        }
        let Some((weight, dtype)) = self.dense.get(name) else {
            return Ok(None);
        };
        if weight.shape != shape || self.step.uses_q8_activations(*dtype) {
            return Ok(None);
        }
        Ok(Some(attention::OutputProjection {
            weight: weight.codes.range(0, weight.codes.bytes())?,
            dtype: *dtype,
            rows: shape[0],
        }))
    }

    pub(in crate::family::inkling::inkling2) fn load(
        dense: Vec<GgufDenseUpload<'_>>,
        spec: &super::TextSpec,
        layers: Vec<ExpertLayer<'_>>,
        file: &MappedFile,
        mut opts: Options,
    ) -> Result<Self, EngError> {
        let load_profile_on = std::env::var("FIFI_LOAD_PROFILE").as_deref() == Ok("1");
        let t_start = std::time::Instant::now();
        let resident_attention = opts.resident_attention.take();
        let mut window = RecoveryWindow::default();
        let LoadPlans {
            hidden,
            ff,
            elements,
            stage,
            group_attention,
            attention_rows,
            batch_experts,
            route_plan,
            route_bytes,
            plan,
            admission,
            tensors,
            required,
            mut optional,
        } = build_dense_and_route_plan(
            dense,
            spec,
            &layers,
            opts.packed,
            opts.group_projections,
            opts.allow_device_routing,
        )?;
        let t_ctx = std::time::Instant::now();
        let context = CudaContext::with_admission_cache(&admission, Switch::AllocCache.on())?;
        let cuda_ctx_ms = t_ctx.elapsed().as_secs_f64() * 1e3;
        let t_dense = std::time::Instant::now();
        context.set_dense_group_policy(super::dense_group_policy());
        let prefill_resident = opts.packed && Switch::ResidentPrefill.on();
        let device_prefill = opts.packed && Switch::DeviceExpertPrefill.on();
        let stream_plan = opts
            .stream
            .then(|| streaming::plan(hidden, ff))
            .transpose()?;
        let mut stream_bytes = stream_plan.map_or(0, |plan| plan.device_bytes());
        let moe_shape = GgufMoeShape {
            hidden,
            middle: ff,
            experts: spec.n_routed_experts as usize,
        };
        let moe_bytes = if batch_experts {
            moe_shape
                .scratch_bytes(spec.num_experts_per_tok as usize)
                .ok_or_else(|| bad("CUDA GGUF expert group exceeds its limits"))?
        } else {
            0
        };
        let demand = Demand {
            tensors,
            work: (stage[0] + stage[1] + plan.device_bytes + moe_bytes + route_bytes) as u64
                + stream_bytes,
            kv_cache: 0,
            headroom: DEVICE_HEADROOM,
        };
        admit(&demand, context.memory_info()?.free as u64)?;
        let q8_activations = Switch::Q8Activations.on();
        let step = DenseStep::new(&context, &plan)?.with_q8_activations(q8_activations);
        let expert_codes = context.allocate(stage[0])?;
        let expert_scales = context.allocate(stage[1])?;
        let mut dense = upload_projections(&context, &required)?;
        let mut stream_banks = stream_plan
            .map(|plan| crate::expert_tier::CudaStreamBanks::new(&context, plan))
            .transpose()?;
        let moe_scratch = (moe_bytes > 0)
            .then(|| {
                context.allocate(moe_bytes).map(|scratch| ResidentMoe {
                    shape: moe_shape,
                    scratch,
                })
            })
            .transpose()?;
        let route_scratch = route_plan.map(|plan| plan.upload(&context)).transpose()?;
        let experts = spec.n_routed_experts as u32;
        let evict_cfg = MoeEvictConfig::from_env()?;
        let device_headroom = residency::device_headroom(&context)?;
        let full_expert_fit =
            opts.packed && residency::packed_model_fits(&context, &layers, opts.budget)?;
        let loader = GgufLoad {
            context: &context,
            spec,
            opts: &opts,
            layers: &layers,
            file,
        };
        let mut batch_streamed = false;
        // Keep the exact resident placement when the model fits with the original banks, unless
        // opt-in FIFI_MOE_EVICT=1 is armed so compacted layers execute through the same batched
        // `gguf_moe` kernel (mixed resident VRAM + DMA-staged evicted experts) as full layers.
        // A streamed group needs one larger slot; the second still serves serial prefill.
        if batch_experts
            && batch_streamed_allowed(full_expert_fit, evict_cfg.enabled)
            && let Some(new_bytes) = loader.maybe_upgrade_stream_banks(
                &mut stream_banks,
                stream_plan,
                device_headroom,
            )?
        {
            stream_bytes = new_bytes;
            batch_streamed = true;
        }
        optional.sort_by_key(|item| !item.matrix.name.ends_with(".mlp.gate.weight"));
        if !full_expert_fit {
            upload_optional_projections(
                &context,
                &optional,
                &mut dense,
                device_headroom,
                &mut window,
            )?;
        }
        let routed_layers = spec.stored_layers();
        let stats = loader.summarize_expert_layers(routed_layers, experts);
        let dense_and_scratch_ms = t_dense.elapsed().as_secs_f64() * 1e3;
        let pre = loader.pre_admit_partial_attention(full_expert_fit, resident_attention)?;
        let t_experts = std::time::Instant::now();
        let mut resident = if opts.packed {
            ResidentExperts::load_packed(
                &context,
                experts,
                &layers,
                file,
                PackedBudget {
                    total: opts.budget,
                    cache: opts.cache_reserve,
                },
            )?
        } else {
            ResidentExperts::load_nvfp4(&context, experts, &layers, file, opts.direct)?
        };
        let expert_upload_ms = t_experts.elapsed().as_secs_f64() * 1e3;
        let t_attn = std::time::Instant::now();
        let (resident_attention, host_attention, evicted_layers) = loader
            .resolve_resident_attention(
                &mut resident,
                AttentionLoadInput {
                    pre_admitted: pre.pre_admitted,
                    plan: pre.remaining_plan,
                    unadmitted: pre.unadmitted,
                    unadmitted_progressive: pre.unadmitted_progressive,
                    partial_resident_attention: pre.partial_resident_attention,
                    evict_cfg: &evict_cfg,
                    stats: &stats,
                    window: &mut window,
                    stream: StreamUpgrade {
                        batch_experts,
                        stream_banks: &mut stream_banks,
                        stream_plan,
                        device_headroom,
                        batch_streamed: &mut batch_streamed,
                        stream_bytes: &mut stream_bytes,
                    },
                },
            )?;
        let resident_attn_ms = pre.pre_attn_ms + t_attn.elapsed().as_secs_f64() * 1e3;
        let t_opt = std::time::Instant::now();
        let all_experts_resident = resident.placement().full_layers().len() == spec.stored_layers();
        // Admit optional dense projections after persistent state and resident experts.
        if full_expert_fit {
            loader.admit_optional_projections_post_experts(
                &optional,
                &mut dense,
                resident_attention.as_ref(),
                (&mut window, device_headroom, device_prefill),
            )?;
        }
        let profile = opts.stream && Switch::Profile.on();
        log_gguf_cuda_load(&LoadSummary {
            spec,
            opts: &opts,
            dense: &dense,
            optional: &optional,
            resident: &resident,
            route_scratch: route_scratch.as_ref(),
            has_moe_scratch: moe_scratch.is_some(),
            plan_device_bytes: plan.device_bytes,
            stage,
            stream_bytes,
            q8_activations,
            batch_streamed,
            prefill_resident,
            profile,
            load_profile_on,
            t_start,
            t_opt,
            ms: [
                cuda_ctx_ms,
                dense_and_scratch_ms,
                expert_upload_ms,
                resident_attn_ms,
            ],
        });
        let (cold_controller, controlled_attention_step, token_controllers) = loader
            .admit_token_controller_paths(
                &optional,
                &dense,
                (
                    full_expert_fit,
                    all_experts_resident,
                    device_prefill,
                    resident_attention.is_some(),
                    attention_rows,
                ),
            )?;
        let (moe_heat, moe_evict) = loader.init_moe_heat_and_evict(
            &resident,
            resident_attention.as_ref(),
            &stats,
            &evict_cfg,
            &evicted_layers,
        )?;
        let phase_cfg = crate::family::mem::phase_residency::PhaseResidencyConfig::from_env()?;
        let phase_residency = if opts.packed && !full_expert_fit {
            loader.init_phase_residency(&stats, &resident, device_headroom, phase_cfg)?
        } else {
            None
        };
        let unresident = settle_projections(
            &optional,
            |name| dense.contains_key(name),
            Switch::RequireResidentProjections.on(),
            Switch::WaitForProjections.on(),
        )?;
        let supports_sm75 = || {
            context
                .device_attributes()
                .is_ok_and(|attrs| attrs.compute_capability >= (7, 5))
        };
        Ok(Self {
            step,
            token_controllers,
            controlled_attention_step,
            draft_head: None,
            dense,
            unresident,
            host_attention,
            packed_gguf: opts.packed,
            group_projections: opts.group_projections,
            group_attention,
            batch_router: Switch::BatchRouter.on(),
            resident_attention,
            hidden,
            gate_rank: spec.core.gate_rank as usize,
            moe_scratch,
            decode_exact_q2_down: route_scratch.is_some()
                && Switch::DecodeExactQ2Down.on()
                && supports_sm75(),
            route_scratch,
            batch_streamed,
            prefill_resident,
            reuse_router_input: device_prefill && Switch::PrefillRouterInputReuse.on(),
            device_prefill: device_prefill.then(RefCell::default),
            device_prefill_wmma: device_prefill && Switch::DeviceExpertPrefillWmma.on(),
            device_prefill_grouped_dq: device_prefill
                && Switch::DeviceExpertPrefillGroupedDq.on()
                && supports_sm75(),
            device_prompt_routing: device_prefill && Switch::DeviceRouting.on(),
            device_prefill_exact_tile: device_prefill
                && Switch::DeviceExpertPrefillExactTile.on()
                // The kernels use SM75 tensor-core instructions. A refused diagnostic keeps
                // the baseline.
                && supports_sm75(),
            cold_controller,
            resident: RefCell::new(resident),
            routed_layers,
            layer_visit_counts: stats.layer_visit_counts,
            experts_per_layer: experts,
            cache: RefCell::default(),
            cache_plan: RefCell::default(),
            prefill_report: profile.then(RefCell::default),
            moe_heat,
            moe_evict,
            phase_residency,
            runtime_per_expert_evict: evict_cfg.enabled,
            stream_banks: stream_banks.map(RefCell::new),
            expert_codes,
            expert_scales,
            packed: RefCell::new(Packed {
                codes: vec![0; elements / 2],
                scales: vec![0; elements / 16],
            }),
            #[cfg(test)]
            forced_host_route_layers: Default::default(),
            context,
        })
    }

    pub(in crate::family::inkling::inkling2) fn enable_draft_head(
        &mut self,
        cap: f32,
    ) -> Result<(), EngError> {
        let (weight, dtype) = self.draft_head_weight()?;
        let head = DraftHead::new(&self.context, weight.shape, *dtype, cap)?;
        eprintln!("Inkling CUDA DSpark corrected head enabled");
        self.draft_head = Some(head);
        Ok(())
    }

    pub(in crate::family::inkling::inkling2) fn draft_greedy(
        &self,
        rows: [&[f32]; 2],
        vocab: usize,
        cap: f32,
    ) -> Result<Option<u32>, EngError> {
        let Some(head) = &self.draft_head else {
            return Ok(None);
        };
        let (weight, dtype) = self.draft_head_weight()?;
        if weight.shape[0] != vocab {
            return Err(bad("CUDA draft head vocabulary changed after admission"));
        }
        head.choose(&self.step, &self.context, (weight, *dtype), rows, cap)
            .map(Some)
    }

    fn draft_head_weight(&self) -> Result<&(Resident, DenseDtype), EngError> {
        self.dense
            .get(crate::family::inkling::inkling2::OUTPUT_HEAD)
            .ok_or_else(|| bad("CUDA draft head requires a resident GGUF vocabulary projection"))
    }

    pub(in crate::family::inkling::inkling2) fn project(
        &self,
        name: &str,
        rows: usize,
        x: &[f32],
    ) -> Option<Result<Vec<f32>, EngError>> {
        let (resident, dtype) = self.dense.get(name)?;
        if resident.shape != [rows, x.len()] {
            return Some(Err(bad(format!(
                "bad GGUF CUDA projection shape for {name}"
            ))));
        }
        Some(
            if *dtype == DenseDtype::F32 && name.ends_with(".mlp.gate.weight") {
                self.step.project_router(&self.context, resident, x)
            } else if *dtype == DenseDtype::Bf16 {
                self.step.project(&self.context, resident, x)
            } else {
                resident
                    .codes
                    .range(0, resident.codes.bytes())
                    .and_then(|raw| {
                        self.step.project_gguf(
                            &self.context,
                            None,
                            (*dtype, raw, resident.shape, 1.0),
                            x,
                        )
                    })
            },
        )
    }

    pub(in crate::family::inkling::inkling2) fn resident_head_supported(
        &self,
        shape: [usize; 2],
    ) -> bool {
        self.dense
            .get(crate::family::inkling::inkling2::OUTPUT_HEAD)
            .is_some_and(|(w, d)| {
                w.shape == shape && d.is_packed_gguf() && !self.step.uses_q8_activations(*d)
            })
    }

    pub(in crate::family::inkling::inkling2) fn resident_head_raw(
        &self,
    ) -> Option<(&DeviceBuffer, DenseDtype, [usize; 2])> {
        self.dense
            .get(crate::family::inkling::inkling2::OUTPUT_HEAD)
            .map(|(w, d)| (&w.codes, *d, w.shape))
    }

    pub(in crate::family::inkling::inkling2) fn enqueue_resident_head(
        &self,
        stream: &crate::kernels::cuda::DeviceStream,
        x: DeviceRange<'_>,
        y: DeviceRange<'_>,
        cap: f32,
    ) -> Result<(), EngError> {
        use crate::kernels::cuda::resident::dense_gemv::{DenseGemvCall, DenseGemvShape};
        let (w, d) = self
            .dense
            .get(crate::family::inkling::inkling2::OUTPUT_HEAD)
            .ok_or_else(|| bad("missing resident head"))?;
        let [rows, cols] = w.shape;
        self.context.dense_gemv(
            stream,
            DenseGemvCall {
                shape: DenseGemvShape::packed(1, rows, cols),
                dtype: *d,
                w: w.codes.range(0, w.codes.bytes())?,
                x,
                y,
            },
        )?;
        self.context.softcap_in_place(stream, y, rows, cap)
    }

    pub(in crate::family::inkling::inkling2) fn capped_head(
        &self,
        x: &[f32],
        rows: usize,
        cap: f32,
    ) -> Result<Option<Vec<f32>>, EngError> {
        let Some((weight, dtype)) = self
            .dense
            .get(crate::family::inkling::inkling2::OUTPUT_HEAD)
        else {
            return Ok(None);
        };
        if weight.shape != [rows, x.len()]
            || !dtype.is_packed_gguf()
            || !cap.is_finite()
            || cap <= 0.0
        {
            return Ok(None);
        }
        let output = self
            .step
            .capped_gguf_head(&self.context, (weight, *dtype), x, cap)?;
        static USED: std::sync::Once = std::sync::Once::new();
        USED.call_once(|| eprintln!("Inkling CUDA used resident vocabulary softcap"));
        Ok(Some(output))
    }

    pub(in crate::family::inkling::inkling2) fn batch_prefill_router(
        &self,
        layer: u32,
        name: &str,
    ) -> bool {
        // The cold path interleaves route observation with prediction for the
        // next token. Keep its existing ordering.
        self.batch_router
            && !self.resident.borrow().placement().has_cold(layer)
            && self
                .dense
                .get(name)
                .is_some_and(|(_, dtype)| *dtype == DenseDtype::F32)
    }

    pub(in crate::family::inkling::inkling2) fn prefill_router_logits(
        &self,
        name: &str,
        inputs: &[&[f32]],
        layer: u32,
        prompt: bool,
    ) -> Result<(Vec<f32>, Option<DeviceRange<'_>>), EngError> {
        let (weight, _) = self
            .dense
            .get(name)
            .ok_or_else(|| bad("missing resident prefill router projection"))?;
        let reuse = prompt && self.reuse_router_input && self.prefills_device_layer(layer);
        self.step.project_router_rows(
            &self.context,
            weight,
            inputs,
            reuse.then_some(&self.expert_codes),
        )
    }

    pub(in crate::family::inkling::inkling2) fn resident_prefill_router_shape(
        &self,
        layer: u32,
        name: &str,
        rows: usize,
    ) -> Option<[usize; 2]> {
        let (weight, _) = self.dense.get(name)?;
        (self.batch_prefill_router(layer, name) && self.step.admits_resident_router(weight, rows))
            .then_some(weight.shape)
    }

    pub(in crate::family::inkling::inkling2) fn resident_prefill_router_logits(
        &self,
        name: &str,
        input: DeviceRange<'_>,
    ) -> Result<Vec<f32>, EngError> {
        let (weight, _) = self
            .dense
            .get(name)
            .filter(|(_, dtype)| *dtype == DenseDtype::F32)
            .ok_or_else(|| bad("missing F32 CUDA prefill router"))?;
        self.step
            .project_resident_router_rows(&self.context, weight, input)
    }

    pub(in crate::family::inkling::inkling2) fn attention_projections<const N: usize>(
        &self,
        inputs: [&[f32]; 3],
        requests: [Option<Projection<'_>>; N],
    ) -> Option<Result<[Vec<f32>; N], EngError>> {
        let weights = self.attention_group(inputs.map(<[f32]>::len), requests)?;
        Some(weights.and_then(|weights| self.step.project_group(&self.context, inputs, weights)))
    }

    pub(in crate::family::inkling::inkling2) fn attention_projections_rows<const N: usize>(
        &self,
        inputs: &[[&[f32]; 3]],
        requests: [Option<Projection<'_>>; N],
        allow_q8_row_reuse: bool,
    ) -> Result<Option<Vec<[Vec<f32>; N]>>, EngError> {
        let Some(first) = inputs.first() else {
            return Ok(None);
        };
        let Some(weights) = self.attention_group(first.map(<[f32]>::len), requests) else {
            return Ok(None);
        };
        let projected =
            self.step
                .project_group_rows(&self.context, inputs, weights?, allow_q8_row_reuse)?;
        if projected.is_some() && self.prefill_report.is_some() {
            eprintln!(
                "Inkling CUDA batched attention projections: {} rows",
                inputs.len()
            );
        }
        Ok(projected)
    }

    pub(in crate::family::inkling::inkling2) fn prefill_projection(
        &self,
        widths: [usize; 3],
        requests: [Option<Projection<'_>>; 8],
    ) -> Result<Option<PrefillProjection<'_>>, EngError> {
        if !self.packed_gguf {
            return Ok(None);
        }
        let Some(weights) = self.attention_group(widths, requests).transpose()? else {
            return Ok(None);
        };
        if weights[..6].iter().any(Option::is_none) {
            return Ok(None);
        }
        let reuse = Switch::PrefillReuseExpertStage.on();
        let fallback = if reuse {
            self.expert_codes.bytes()
        } else {
            self.step.output_bytes()
        };
        let wide = self
            .controlled_attention_step
            .as_ref()
            .filter(|s| s.output_bytes() > fallback);
        let scratch = wide
            .is_none()
            .then_some(&self.expert_codes)
            .filter(|_| reuse);
        if scratch.is_some() {
            static USED: std::sync::Once = std::sync::Once::new();
            USED.call_once(|| {
                eprintln!("Inkling CUDA reused expert staging for attention projection")
            });
        }
        // Cold-expert calls upload each weight afresh and fence before returning;
        // attention finishes consuming its sidecar before this stage is reused.
        Ok(Some(PrefillProjection {
            context: &self.context,
            step: wide.unwrap_or(&self.step),
            weights,
            scratch,
        }))
    }

    pub(in crate::family::inkling::inkling2) fn plain_local_decode(
        &self,
        inputs: [&[f32]; 3],
        requests: [Option<Projection<'_>>; 8],
        decode: LocalDecode<'_>,
    ) -> Result<Option<attention::LocalResult>, EngError> {
        self.local_decode(
            LocalInputs::Plain(inputs),
            inputs[0].len(),
            requests,
            decode,
        )
    }

    fn local_decode(
        &self,
        inputs: LocalInputs<'_>,
        hidden: usize,
        requests: [Option<Projection<'_>>; 8],
        decode: LocalDecode<'_>,
    ) -> Result<Option<attention::LocalResult>, EngError> {
        let Some(attention) = &self.resident_attention else {
            return Ok(None);
        };
        if !self
            .step
            .local_inputs_fit(hidden, matches!(inputs, LocalInputs::Controlled(..)))
        {
            return Ok(None);
        }
        let Some(weights) = self.attention_group([hidden; 3], requests).transpose()? else {
            return Ok(None);
        };
        let [
            Some(q),
            Some(k),
            Some(v),
            Some(rel),
            Some(sinks),
            Some(gates),
            None,
            None,
        ] = weights
        else {
            return Ok(None);
        };
        let projections = LocalProjection {
            dense: &self.step,
            inputs,
            weights: [q, k, v, rel, sinks, gates],
        };
        attention.step_local(
            &self.context,
            decode.cursor,
            decode.prep,
            projections,
            decode.output,
        )
    }

    fn attention_group<const N: usize>(
        &self,
        widths: [usize; 3],
        requests: [Option<Projection<'_>>; N],
    ) -> Option<Result<[Option<ResidentProjection<'_>>; N], EngError>> {
        if !self.group_attention {
            return None;
        }
        let mut weights = [None; N];
        for (request, out) in requests.into_iter().zip(&mut weights) {
            let Some(p) = request else { continue };
            let (weight, dtype) = self.dense.get(p.name)?;
            if weight.shape != [p.rows, widths[p.input]] {
                return Some(Err(bad(format!(
                    "bad GGUF CUDA projection shape for {}",
                    p.name
                ))));
            }
            *out = Some(ResidentProjection {
                weight,
                dtype: *dtype,
                input: p.input,
            });
        }
        Some(Ok(weights))
    }

    pub(in crate::family::inkling::inkling2) fn controller(
        &self,
        names: [&str; 3],
        x: &[f32],
        shape: [usize; 2],
    ) -> Option<Result<[Vec<f32>; 2], EngError>> {
        Some(
            self.controller_weights(names, x.len(), shape)?
                .and_then(|weights| self.step.controller(&self.context, weights, x)),
        )
    }

    fn controller_weights(
        &self,
        names: [&str; 3],
        input_width: usize,
        shape: [usize; 2],
    ) -> Option<Result<ControllerWeights<'_>, EngError>> {
        self.resolve_controller_weights(names, input_width, shape, false)
    }

    fn resolve_controller_weights(
        &self,
        names: [&str; 3],
        input_width: usize,
        [rank, hidden]: [usize; 2],
        token: bool,
    ) -> Option<Result<ControllerWeights<'_>, EngError>> {
        if !self.group_projections {
            return None;
        }
        let shapes = [[rank, input_width], [hidden, rank], [hidden, rank]];
        let [a, b, c] = names.map(|name| {
            self.dense.get(name).or_else(|| {
                if token {
                    self.token_controllers.get(name)
                } else {
                    None
                }
            })
        });
        let weights = [a?, b?, c?];
        if weights
            .iter()
            .zip(shapes)
            .any(|((w, _), shape)| w.shape != shape)
        {
            return Some(Err(bad("bad GGUF CUDA controller projection shape")));
        }
        Some(Ok(weights.map(|(w, dtype)| (w, *dtype))))
    }

    pub(in crate::family::inkling::inkling2) fn resident_mlp_controller(
        &self,
        names: [&str; 3],
        shape @ [_, hidden, rank]: [usize; 3],
    ) -> Result<Option<ResidentMlpController<'_>>, EngError> {
        Ok(self
            .controller_weights(names, 2 * hidden, [rank, hidden])
            .transpose()?
            .filter(|&weights| ResidentController::admits(shape, weights))
            .map(|weights| ResidentMlpController {
                context: &self.context,
                weights,
            }))
    }

    pub(in crate::family::inkling::inkling2) fn stages_prefill_controllers(&self) -> bool {
        self.cold_controller.is_some()
    }

    pub(in crate::family::inkling::inkling2) fn batch_controller<'a>(
        &'a self,
        names: [&str; 3],
        shape: [usize; 2],
        rows: usize,
        cold_payload: impl FnOnce() -> Result<Option<ControllerPayload<'a>>, EngError>,
    ) -> Result<Option<BatchController<'a>>, EngError> {
        let capacity = self.step.controller_batch_capacity(shape)?;
        if rows < 2 || capacity < 2 {
            return Ok(None);
        }
        let weights = match self
            .controller_weights(names, 2 * shape[1], shape)
            .transpose()?
        {
            Some(weights) => BatchWeights::Resident(weights),
            None => {
                let Some(staging) = &self.cold_controller else {
                    return Ok(None);
                };
                let Some(payload) = cold_payload()? else {
                    return Ok(None);
                };
                BatchWeights::Cold(staging, payload)
            }
        };
        // The chained attention tile was synchronously consumed before the
        // MLP controller. Borrow its workspace, not any resident weights.
        let target = controller_workspace::target_rows();
        let mut selected = (&self.step, capacity);
        if target > capacity
            && Switch::PrefillWeightMlp.on()
            && let Some(wide) = &self.controlled_attention_step
        {
            let cap = wide.controller_batch_capacity(shape)?.min(target);
            if cap > capacity {
                selected = (wide, cap);
            }
        }
        Ok(Some(BatchController {
            cuda: self,
            step: selected.0,
            weights,
            shape,
            capacity: selected.1,
        }))
    }

    pub(in crate::family::inkling::inkling2) fn attention_controllers(
        &self,
        names: [[&str; 3]; 3],
        shape: [usize; 2],
        rows: usize,
    ) -> Result<Option<AttentionControllers<'_>>, EngError> {
        let mut weights = [None; 3];
        for (weight, names) in weights.iter_mut().zip(names) {
            *weight = self
                .controller_weights(names, 2 * shape[1], shape)
                .transpose()?;
        }
        if weights.iter().flatten().count().saturating_mul(rows) < 2
            || self.step.controller_capacity(shape[1])? < 2
        {
            return Ok(None);
        }
        Ok(Some(AttentionControllers {
            cuda: self,
            weights,
            shape,
        }))
    }

    pub(in crate::family::inkling::inkling2) fn expert_dtype(
        &self,
        kind: GgufType,
    ) -> Option<DenseDtype> {
        if self.packed_gguf || matches!(kind, GgufType::Bf16 | GgufType::Nvfp4) {
            DenseDtype::from_gguf(kind)
        } else {
            None
        }
    }

    pub(in crate::family::inkling::inkling2) fn expert(
        &self,
        expert: &ExpertView<'_>,
        x: &[f32],
    ) -> Option<Result<Vec<f32>, EngError>> {
        if self.packed_gguf {
            let dtype = self.expert_dtype(expert.kind)?;
            let is_gpu = self.resident.borrow().placement().placement(expert.id) == Placement::Gpu;
            return is_gpu.then(|| self.resident_packed_expert(expert, dtype, x));
        }
        match expert.kind {
            GgufType::Bf16 => Some(self.bf16_expert(expert, x)),
            GgufType::Nvfp4 => {
                if self.resident.borrow().placement().placement(expert.id) != Placement::Gpu
                    && !can_repack(expert.bytes)
                {
                    return None;
                }
                Some(self.nvfp4_expert(expert, x))
            }
            _ => None,
        }
    }

    pub(in crate::family::inkling::inkling2) fn batches_expert_layer(
        &self,
        layer: u32,
        dtypes: [DenseDtype; 2],
    ) -> bool {
        self.moe_scratch.is_some()
            && (!self.resident.borrow().placement().has_cold(layer)
                || (self.batch_streamed
                    && self.streams_layer(layer)
                    && !dtypes
                        .into_iter()
                        .any(|dtype| self.step.uses_q8_activations(dtype))))
    }

    pub(in crate::family::inkling::inkling2) fn expert_group(
        &self,
        source: &mut impl ExpertPayloadSource,
        group: streaming::ExpertGroup<'_>,
    ) -> Result<Vec<f32>, EngError> {
        if self.streams_layer(group.route.layer) {
            return self.stream_expert_group(source, &group);
        }
        let ids: Vec<ExpertId> = group
            .route
            .ids
            .iter()
            .map(|&expert| ExpertId {
                layer: group.route.layer,
                expert: expert as u32,
            })
            .collect();
        self.observe_host_moe_ids(group.route.layer, false, 1, &ids);
        let resident = self.resident.borrow();
        let stacks = resident.original_layer(group.route.layer)?;
        self.run_expert_group(None, &group, GgufMoeWeights::Stacks(stacks))
    }

    fn run_expert_group(
        &self,
        stream: Option<&DeviceStream>,
        group: &streaming::ExpertGroup<'_>,
        weights: GgufMoeWeights<'_>,
    ) -> Result<Vec<f32>, EngError> {
        let moe = self
            .moe_scratch
            .as_ref()
            .ok_or_else(|| bad("no CUDA GGUF expert scratch"))?;
        if group.route.input.len() != moe.shape.hidden {
            return Err(bad("CUDA GGUF expert group input width differs"));
        }
        let scratch = moe.scratch.range(0, moe.scratch.bytes())?;
        let schedule = GgufMoeSchedule {
            exact_q2_down: self.decode_exact_q2_down,
            q8_window: Switch::DecodeQ8Experts.on(),
            ..GgufMoeSchedule::default()
        };
        self.step
            .run_layer(&self.context, stream, group.route.input, |stream, x, y| {
                self.context
                    .gguf_moe_scheduled(
                        stream,
                        GgufMoeCall {
                            shape: moe.shape,
                            dtypes: group.dtypes,
                            caps: group.route.caps,
                            picks: GgufMoePicks::Host(group.picks),
                            weights,
                            x,
                            scratch,
                            y,
                        },
                        schedule,
                    )
                    .map(|_| ())
            })
    }

    fn resident_packed_expert(
        &self,
        expert: &ExpertView<'_>,
        dtype: DenseDtype,
        x: &[f32],
    ) -> Result<Vec<f32>, EngError> {
        let resident = self.resident.borrow();
        let Some(residency::Weight::Original(raw)) =
            resident.ranges(expert.id, expert.part, [expert.bytes.len(), 0])?
        else {
            return Err(bad("resident GGUF expert has no original packed weight"));
        };
        self.step.project_gguf(
            &self.context,
            None,
            (dtype, raw, expert.shape, expert.factor),
            x,
        )
    }

    fn bf16_expert(&self, expert: &ExpertView<'_>, x: &[f32]) -> Result<Vec<f32>, EngError> {
        self.context
            .upload_at(&self.expert_codes, 0, expert.bytes)?;
        let mut output =
            self.step
                .project_buffer(&self.context, &self.expert_codes, expert.shape, x)?;
        if expert.factor != 1.0 {
            for value in &mut output {
                *value *= expert.factor;
            }
        }
        Ok(output)
    }

    fn nvfp4_expert(&self, expert: &ExpertView<'_>, x: &[f32]) -> Result<Vec<f32>, EngError> {
        if expert.factor == 0.0 {
            return Ok(vec![0.0; expert.shape[0]]);
        }
        let n = expert.shape[0] * expert.shape[1];
        let resident = self.resident.borrow();
        if let Some(buffers) = resident.ranges(expert.id, expert.part, [n / 2, n / 16])? {
            return match buffers {
                residency::Weight::Original(raw) => self.step.project_gguf(
                    &self.context,
                    None,
                    (DenseDtype::GgufNvfp4, raw, expert.shape, expert.factor),
                    x,
                ),
                residency::Weight::Converted(pair) => self.project_nvfp4(pair, expert, x),
            };
        }
        let Packed { codes, scales } = &mut *self.packed.borrow_mut();
        let (codes, scales) = (&mut codes[..n / 2], &mut scales[..n / 16]);
        repack_nvfp4_into(expert.bytes, codes, scales)?;
        self.context.upload_at(&self.expert_codes, 0, codes)?;
        self.context.upload_at(&self.expert_scales, 0, scales)?;
        self.project_nvfp4(
            [
                self.expert_codes.range(0, codes.len())?,
                self.expert_scales.range(0, scales.len())?,
            ],
            expert,
            x,
        )
    }

    fn project_nvfp4(
        &self,
        [codes, scales]: [DeviceRange<'_>; 2],
        expert: &ExpertView<'_>,
        x: &[f32],
    ) -> Result<Vec<f32>, EngError> {
        self.context
            .nvfp4_matvec_range(codes, scales, expert.factor, expert.shape, x)
    }
}

pub(in crate::family::inkling::inkling2) fn can_repack(bytes: &[u8]) -> bool {
    let (blocks, tail) = bytes.as_chunks::<36>();
    // The GGUF unsigned scale 0xff has no E4M3FN representation.
    tail.is_empty() && blocks.iter().all(|b| !b[..4].contains(&0xff))
}

/// Selects the minimum set of whole resident expert layers needed to satisfy `deficit_bytes` under
/// `max_evict_pct`. It prefers single-visit outer layers over multi-visit looped core layers,
/// and larger VRAM layers first within the same visit count. Returns `None` for a safety cap
/// that cannot cover `deficit_bytes`, so uncompensated evictions are never attempted.
fn select_whole_layers_for_deficit(
    whole_layers: &[u32],
    layer_vram: &[u64],
    visit_counts: &[usize],
    max_evict_pct: u8,
    deficit_bytes: u64,
) -> Option<Vec<u32>> {
    if deficit_bytes == 0 {
        return Some(Vec::new());
    }
    let total_layers = layer_vram.len();
    let max_layers = (total_layers * usize::from(max_evict_pct)) / 100;
    if max_layers == 0 {
        return None;
    }
    let mut ranked: Vec<(u32, usize, u64)> = whole_layers
        .iter()
        .copied()
        .filter_map(|l| {
            let idx = l as usize;
            let bytes = layer_vram.get(idx).copied().unwrap_or(0);
            if bytes == 0 {
                return None;
            }
            let visits = visit_counts.get(idx).copied().unwrap_or(1).max(1);
            Some((l, visits, bytes))
        })
        .collect();
    ranked.sort_by_key(|&(l, visits, bytes)| (visits, std::cmp::Reverse(bytes), l));
    let mut chosen = Vec::new();
    let mut reclaimed = 0u64;
    for (l, _visits, bytes) in ranked.into_iter().take(max_layers) {
        chosen.push(l);
        reclaimed = reclaimed.saturating_add(bytes);
        if reclaimed >= deficit_bytes {
            return Some(chosen);
        }
    }
    None
}

#[cfg(test)]
mod moe_evict_tests {
    use super::select_whole_layers_for_deficit;

    #[test]
    fn outer_single_visit_layers_are_evicted_before_looped_core_layers() {
        // 24 physical layers: outer 0..6 and 18..24 visited 1x, core 6..18 visited 3x (48 visits).
        let whole: Vec<u32> = (0..24).collect();
        let mut visits = vec![1usize; 24];
        for v in &mut visits[6..18] {
            *v = 3;
        }
        let mut bytes = vec![600_000_000u64; 24];
        // Make outer layer 23 and 0 slightly larger than the rest so tie-breaking prefers them.
        bytes[23] = 700_000_000;
        bytes[0] = 680_000_000;
        // Core layer 10 is huge (900 MB) but visited 3x -> must NOT be chosen over 1x outer layers!
        bytes[10] = 900_000_000;

        // Zero deficit -> empty selection.
        assert_eq!(
            select_whole_layers_for_deficit(&whole, &bytes, &visits, 25, 0),
            Some(Vec::new())
        );

        // 1.3 GB deficit -> picks outer 23 (700 MB) + outer 0 (680 MB) = 1.38 GB; zero core layers!
        let picked =
            select_whole_layers_for_deficit(&whole, &bytes, &visits, 25, 1_300_000_000).unwrap();
        assert_eq!(picked, vec![23, 0]);
        assert!(picked.iter().all(|&l| visits[l as usize] == 1));

        // Uncoverable deficit under 25% cap (max 6 layers <= 3.78 GB) -> refuses cleanly (`None`).
        assert_eq!(
            select_whole_layers_for_deficit(&whole, &bytes, &visits, 25, 5_000_000_000),
            None
        );
    }

    #[test]
    fn batch_streamed_follows_effective_eviction_policy_and_honors_explicit_rollback() {
        use super::batch_streamed_for_env;
        // No-pressure full-resident load with default unset switch: stays off (zero extra VRAM).
        assert!(!batch_streamed_for_env(None, true, false));
        // Constrained partial-fit load with default unset switch: auto-arms qualified batched
        // streaming without manual env vars.
        assert!(batch_streamed_for_env(None, false, false));
        // Eviction active (explicit FIFI_MOE_EVICT=1 or conditional-default fallback), switch unset:
        // auto-arms batched gguf_moe execution for compacted/evicted layers.
        assert!(batch_streamed_for_env(None, true, true));
        assert!(batch_streamed_for_env(None, false, true));
        // Explicit FIFI_INKLING_CUDA_BATCH_STREAMED_EXPERTS=0 rollback: always disables even when
        // partial-fit or eviction is active.
        assert!(!batch_streamed_for_env(Some(false), false, false));
        assert!(!batch_streamed_for_env(Some(false), true, true));
        assert!(!batch_streamed_for_env(Some(false), false, true));
        // Explicit FIFI_INKLING_CUDA_BATCH_STREAMED_EXPERTS=1 opt-in: enables when partial-fit or
        // eviction active; keeps full-resident no-pressure loads untouched.
        assert!(batch_streamed_for_env(Some(true), false, false));
        assert!(batch_streamed_for_env(Some(true), true, true));
        assert!(!batch_streamed_for_env(Some(true), true, false));
    }

    #[test]
    fn arm_j_promotion_excludes_compacted_layers() {
        use super::arm_j_promotable_layer;

        // Whole cold layer is promotable by Arm J; full resident layer and per-expert compacted
        // layer must NEVER be promoted by Arm J (prevents desync with MoeEvictController).
        assert!(arm_j_promotable_layer(false, true));
        assert!(!arm_j_promotable_layer(false, false));
        assert!(!arm_j_promotable_layer(true, true));
        assert!(!arm_j_promotable_layer(true, false));
    }
}

/// Arm J promotes only whole cold layers, never per-expert compacted layers owned by
/// `MoeEvictController`. This prevents Arm J `prepare_decode_residency` from evicting a compacted
/// layer out from under adaptive replacement.
fn arm_j_promotable_layer(is_compacted: bool, has_cold: bool) -> bool {
    !is_compacted && has_cold
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ResidentAttentionAdmission {
    Immediate,
    Partial,
    Rejected,
}

fn resident_attention_admission(
    all_experts_resident: bool,
    partial_resident_attention: bool,
) -> ResidentAttentionAdmission {
    if all_experts_resident {
        ResidentAttentionAdmission::Immediate
    } else if partial_resident_attention {
        ResidentAttentionAdmission::Partial
    } else {
        ResidentAttentionAdmission::Rejected
    }
}

/// Resolves whether `stream_banks` upgrades to batched `gguf_moe` staging (`batch_streamed`).
/// Auto-arms with an engaged effective eviction policy (`evict_active`): explicit
/// `FIFI_MOE_EVICT=1` or conditional-default `ResidentAttention` fallback. It always honors an
/// explicit `FIFI_INKLING_CUDA_BATCH_STREAMED_EXPERTS=0/1` override for clean rollback.
fn batch_streamed_allowed(full_expert_fit: bool, evict_active: bool) -> bool {
    batch_streamed_for_env(
        Switch::BatchStreamedExperts.value(),
        full_expert_fit,
        evict_active,
    )
}

fn batch_streamed_for_env(
    env_override: Option<bool>,
    full_expert_fit: bool,
    evict_active: bool,
) -> bool {
    env_override.unwrap_or(true) && (!full_expert_fit || evict_active)
}

#[cfg(test)]
mod recovery_window_tests {
    use super::{RECOVERY_GRACE, RECOVERY_POLL, RecoveryWindow};
    use std::time::Instant;

    #[test]
    fn every_wait_of_a_load_shares_one_deadline() {
        let mut window = RecoveryWindow::default();
        let before = Instant::now();
        let first = window.deadline();
        assert!(first >= before + RECOVERY_GRACE);
        std::thread::sleep(RECOVERY_POLL);
        assert_eq!(
            window.deadline(),
            first,
            "a later wait must not open a second window"
        );
    }
}

#[cfg(test)]
mod attention_admission_tests {
    use super::{AdmissionWait, EngError, wait_for_admission};

    /// `fits_after` attempts do not fit, then one does; each pause moves the clock one poll.
    struct Script {
        now: usize,
        deadline: usize,
        fits_after: usize,
        attempts: usize,
    }

    impl AdmissionWait for Script {
        fn expired(&self) -> bool {
            self.now >= self.deadline
        }

        fn pause(&mut self) {
            self.now += 1;
        }

        fn try_admit(&mut self) -> Result<bool, EngError> {
            self.attempts += 1;
            Ok(self.attempts > self.fits_after)
        }
    }

    #[test]
    fn memory_that_returns_inside_the_window_is_admitted() {
        let mut script = Script {
            now: 0,
            deadline: 50,
            fits_after: 2,
            attempts: 0,
        };
        assert_eq!(wait_for_admission(&mut script).unwrap(), (true, 3));
    }

    #[test]
    fn the_window_ends_the_wait_when_the_memory_stays_away() {
        let mut script = Script {
            now: 0,
            deadline: 3,
            fits_after: 100,
            attempts: 0,
        };
        assert_eq!(wait_for_admission(&mut script).unwrap(), (false, 3));
    }

    #[test]
    fn an_attempt_that_fails_ends_the_wait_with_its_error() {
        struct Broken;

        impl AdmissionWait for Broken {
            fn expired(&self) -> bool {
                false
            }

            fn pause(&mut self) {}

            fn try_admit(&mut self) -> Result<bool, EngError> {
                Err(EngError::MemoryPlan("the device reports an error".into()))
            }
        }

        assert!(matches!(
            wait_for_admission(&mut Broken),
            Err(EngError::MemoryPlan(_))
        ));
    }
}

#[cfg(test)]
mod projection_wait_tests {
    use super::{
        DenseDtype, DenseUpload, EngError, GgufDenseUpload, ProjectionWait, RECOVERY_GRACE,
        RECOVERY_POLL, UnresidentProjections, left_groups, projection_bytes, settle_projections,
        wait_for_left_groups,
    };
    use std::time::Duration;

    const STAGED: &str = "stayed on the host; prefill stages them on every tile";

    fn upload<'a>(name: &'static str, codes: &'a [u8]) -> GgufDenseUpload<'a> {
        GgufDenseUpload {
            matrix: DenseUpload {
                name,
                codes,
                shape: [1, 1],
            },
            dtype: DenseDtype::F32,
        }
    }

    /// Free device memory per round (the last value repeats) and the clock each pause advances.
    struct Script {
        free: Vec<u64>,
        fail_on: Option<usize>,
        rounds: usize,
        attempts: usize,
        clock: Duration,
    }

    impl Script {
        fn new(free: Vec<u64>) -> Self {
            Self {
                free,
                fail_on: None,
                rounds: 0,
                attempts: 0,
                clock: Duration::ZERO,
            }
        }
    }

    impl ProjectionWait for Script {
        fn expired(&self) -> bool {
            self.clock >= RECOVERY_GRACE
        }

        fn pause(&mut self) {
            self.clock += RECOVERY_POLL;
            self.rounds += 1;
        }

        fn try_place(&mut self, group: &[GgufDenseUpload<'_>]) -> Result<bool, EngError> {
            self.attempts += 1;
            if self.fail_on == Some(self.rounds) {
                return Err(EngError::MemoryPlan("scripted failure".to_string()));
            }
            let round = self.rounds - 1;
            Ok(self.free[round.min(self.free.len() - 1)] >= projection_bytes(group))
        }
    }

    /// Memory that returns during the wait places every group, and the row then says nothing.
    #[test]
    fn memory_returning_during_the_wait_places_every_group() {
        let (a, b) = (vec![0u8; 4], vec![0u8; 8]);
        let optional = [
            upload("blk.0.attn_q_clip.weight", &a),
            upload("blk.1.attn_q_clip.weight", &b),
        ];
        let (of, mut left) = left_groups(&optional, |_| false);
        assert_eq!((of, left.len()), (2, 2));
        let mut script = Script::new(vec![3, 3, 5, 12]);
        let attempts = wait_for_left_groups(&mut script, &mut left).unwrap();
        assert_eq!(
            (left.len(), script.rounds, attempts, script.clock),
            (0, 4, 7, Duration::from_millis(400))
        );
        let settled = settle_projections(&optional, |_| true, true, true).unwrap();
        assert_eq!(settled.degradation(), None);
    }

    /// Memory that does not return ends the wait at the grace; the row then carries the text.
    #[test]
    fn memory_that_never_returns_ends_the_wait_at_the_grace() {
        let (a, b) = (vec![0u8; 4], vec![0u8; 8]);
        let optional = [
            upload("blk.0.attn_q_clip.weight", &a),
            upload("blk.1.attn_q_clip.weight", &b),
        ];
        let (_, mut left) = left_groups(&optional, |_| false);
        let mut script = Script::new(vec![3]);
        let attempts = wait_for_left_groups(&mut script, &mut left).unwrap();
        assert_eq!(
            (script.clock, script.rounds, attempts, left.len()),
            (RECOVERY_GRACE, 50, 100, 2)
        );

        let settled =
            settle_projections(&optional, |name| name.starts_with("blk.1"), false, true).unwrap();
        assert_eq!((settled.groups, settled.of), (1, 2));
        assert_eq!(
            settled.degradation(),
            Some(format!("1 of 2 projection groups {STAGED}"))
        );
        assert_eq!(UnresidentProjections::default().degradation(), None);
    }

    /// An attempt that fails ends the wait with its error at once.
    #[test]
    fn a_failing_attempt_ends_the_wait_with_its_error() {
        let (a, b) = (vec![0u8; 4], vec![0u8; 8]);
        let optional = [
            upload("blk.0.attn_q_clip.weight", &a),
            upload("blk.1.attn_q_clip.weight", &b),
        ];
        let (_, mut left) = left_groups(&optional, |_| false);
        let mut script = Script::new(vec![3]);
        script.fail_on = Some(2);
        let error = wait_for_left_groups(&mut script, &mut left).unwrap_err();
        assert!(matches!(error, EngError::MemoryPlan(text) if text == "scripted failure"));
        assert_eq!((script.rounds, script.attempts, left.len()), (2, 3, 2));
    }

    /// Nothing waits when every projection is resident.
    #[test]
    fn no_wait_when_every_projection_is_resident() {
        let mut script = Script::new(vec![]);
        let mut left = Vec::new();
        let attempts = wait_for_left_groups(&mut script, &mut left).unwrap();
        assert_eq!(
            (script.rounds, attempts, script.clock),
            (0, 0, Duration::ZERO)
        );
    }

    /// The opt-in refusal fails the load with or without the wait and names the wait only
    /// when it ran; without the refusal the same load settles as a degraded engine.
    #[test]
    fn the_refusal_names_the_wait_only_when_it_ran() {
        let (a, b) = (vec![0u8; 4], vec![0u8; 8]);
        let optional = [
            upload("blk.0.attn_q_clip.weight", &a),
            upload("blk.1.attn_q_clip.weight", &b),
        ];
        let text = |waited: bool| match settle_projections(&optional, |_| false, true, waited) {
            Err(EngError::MemoryPlan(text)) => text,
            other => panic!("expected a memory plan error, got {other:?}"),
        };
        assert_eq!(
            text(true),
            "2 of 2 projection groups (12 B) are not on the device when the load reaches them \
             and 5 s later: free device memory does not cover them, and the engine would \
             stage them on every prefill tile"
        );
        assert_eq!(
            text(false),
            "2 of 2 projection groups (12 B) are not on the device when the load reaches them: \
             free device memory does not cover them, and the engine would stage them on \
             every prefill tile"
        );
        let settled = settle_projections(&optional, |_| false, false, true).unwrap();
        assert_eq!(
            settled.degradation(),
            Some(format!("2 of 2 projection groups {STAGED}"))
        );
    }
}

#[cfg(test)]
mod left_groups_tests {
    use super::{DenseDtype, DenseUpload, GgufDenseUpload, left_groups};

    fn upload(name: &'static str) -> GgufDenseUpload<'static> {
        GgufDenseUpload {
            matrix: DenseUpload {
                name,
                codes: &[],
                shape: [1, 1],
            },
            dtype: DenseDtype::F32,
        }
    }

    /// A group is every optional matrix with one stem (in the Mini checkpoint each F32 tensor is
    /// its own group). A group counts as left when one of its matrices is not placed; a group
    /// whose matrices are all placed does not.
    #[test]
    fn a_group_is_left_when_any_of_its_matrices_is_not_placed() {
        let optional = [
            upload("blk.0.attn_q_clip.weight"),
            upload("blk.0.attn_k_conv.weight"),
            upload("blk.0.attn_v_conv.weight"),
        ];
        let (of, left) = left_groups(&optional, |name| name != "blk.0.attn_k_conv.weight");
        assert_eq!((of, left.len()), (3, 1));
        assert_eq!(left[0][0].matrix.name, "blk.0.attn_k_conv.weight");
        let (of, left) = left_groups(&optional, |_| true);
        assert_eq!((of, left.len()), (3, 0));

        // Two matrices of one stem are one group, left when either is not placed.
        let pair = [
            upload("blk.0.attn_norm.weight"),
            upload("blk.0.attn_rel_bias.weight"),
            upload("blk.0.attn_rel_bias.bias"),
        ];
        let (of, left) = left_groups(&pair, |name| name != "blk.0.attn_rel_bias.bias");
        assert_eq!((of, left.len()), (2, 1));
        assert_eq!(left[0].len(), 2);
    }

    #[test]
    fn resident_attention_admission_decouples_only_when_opt_in_switch_enabled() {
        use super::{ResidentAttentionAdmission as A, resident_attention_admission};

        assert_eq!(resident_attention_admission(true, false), A::Immediate);
        assert_eq!(resident_attention_admission(true, true), A::Immediate);
        assert_eq!(resident_attention_admission(false, false), A::Rejected);
        assert_eq!(resident_attention_admission(false, true), A::Partial);
    }
}
