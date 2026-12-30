//! Unified host-pinning, VRAM tier-splitting, context-budget, and load-plan arithmetic for
//! hybrid/routed-expert models.
//!
//! Combines four pure host-arithmetic planners into one shared home:
//! - [`HostTerms`], [`HostFrame`], and [`HostPinPlan`]: host RAM admission for pinned expert
//!   stores, stream-bank scratch, and auxiliary table staging over [`HostMemory`].
//! - [`TierShape`], [`TierInputs`], [`TierPlan`], [`SlotTable`], [`HotSet`], and [`RouteCounts`]:
//!   per-layer VRAM/host/disk routed-expert slot planning and popularity-profile classification.
//! - [`KvFormat`], [`KvGeometry`], [`ContextPlan`], and [`ContextBudget`]: context-dependent K/V +
//!   optional pooled-indexer sizing and longest-fitting context bisection.
//! - [`StreamedMoeLoadPlan`] and [`LoadPlan`]: pack/checkpoint load planner and [`PlanRows`]
//!   decision renderer.

use std::fmt;

use crate::{
    EngError,
    expert_tier::{ExpertId, Placement, Residency, policy::rank_hot_experts_per_layer},
    family::{
        admission_sketch::{
            ADMISSION_UNCERTAINTY_BAND_BYTES, CONTEXT_SEARCH_STEP, FIXED_ADMISSION_MARGIN_BYTES,
            PREFILL_PART_CHARGE_BYTES, PREFILL_SPARE_MIN_BYTES,
        },
        device_budget::KvPlan,
        expert_bank::{
            BankGeometry, HeterogeneousBankGeometry, HostMode,
            bank_tier::{TierBudget, TierChoice, choose_tier},
            layer_adaptive::{
                LayerCapacityPlan, LayerResponseCurves, solve_static_marginal_per_byte,
            },
            plan_error,
        },
        expert_placement::{ExpertPlacement, ExpertPlacementMode},
        plan_decision::{PlanDecision, PlanFixity},
        plan_rows::PlanRows,
        tier_budget::{
            BudgetError, ExpertSize, JointTieredMode, KvTierPlacement, KvTierSpec, TieredFitInput,
            TieredFitPlan, VramBudget, VramPlan, joint_tiered_mode_from_env,
            plan_tiered_banks_and_staging, plan_vram_tiered_kv,
        },
        tiered_classify::{Classified, LengthMismatch, classify_reference},
    },
};

pub(crate) use crate::family::mem::HostMemory;

const GIB: u64 = 1 << 30;
const MIB: u64 = 1 << 20;
const GIB_F64: f64 = (1u64 << 30) as f64;

/// Default host probe labels used by streamed expert-bank starts.
pub(crate) const HOST_LABELS: (&str, &str) = ("Flash-Next expert bank", "Flash-Next");

/// Host side of one plan: machine memory snapshot and process terms outside the pinned store.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct HostFrame {
    pub(crate) memory: HostMemory,
    pub(crate) terms: HostTerms,
}

impl HostFrame {
    pub(crate) fn new(memory: HostMemory, terms: HostTerms) -> Self {
        Self { memory, terms }
    }

    pub(crate) fn with_default_terms(memory: HostMemory) -> Self {
        Self::new(memory, HostTerms::DEFAULT)
    }
}

/// Host memory terms besides the pinned expert store.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct HostTerms {
    pub(crate) engine_heap: u64,
    pub(crate) margin: u64,
    pub(crate) ngram_cache_min: u64,
    pub(crate) ngram_staging_rows: u64,
    pub(crate) stream_slot_metadata: u64,
}

/// Host bytes per n-gram row in flight: 160 decoded F32 values plus row id and sort key (656 B).
pub(crate) const NGRAM_STAGING_BYTES_PER_ROW: u64 = 160 * 4 + 8 + 8;

impl HostTerms {
    pub(crate) const DEFAULT: Self = Self {
        engine_heap: 3 * GIB,
        margin: crate::family::mem::HOST_MARGIN_BYTES,
        ngram_cache_min: 0,
        ngram_staging_rows: 2 * 65_536,
        stream_slot_metadata: MIB,
    };

    pub(crate) fn ngram_staging_bytes(&self) -> Option<u64> {
        self.ngram_staging_rows
            .checked_mul(NGRAM_STAGING_BYTES_PER_ROW)
    }
}

/// Settled host allocation plan for an expert bank.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct HostPinPlan {
    pub(crate) mode: HostMode,
    pub(crate) places_per_layer: usize,
    pub(crate) store_bytes: u64,
    pub(crate) scratch_bytes: u64,
    pub(crate) ngram_staging_bytes: u64,
    pub(crate) os_floor: u64,
    pub(crate) process_bytes: u64,
    pub(crate) page_cache_left: u64,
}

impl HostPinPlan {
    pub(crate) fn expert_placement(
        &self,
        geometry: &BankGeometry,
        tier: TierChoice,
        disk_source_bytes: Option<u64>,
    ) -> ExpertPlacement {
        let mode = if geometry.slots == geometry.experts {
            ExpertPlacementMode::Resident
        } else if tier == TierChoice::Disk {
            ExpertPlacementMode::DiskStreamed
        } else {
            ExpertPlacementMode::HostStreamed
        };
        ExpertPlacement {
            mode,
            vram_bytes: (geometry.layers as u64)
                .checked_mul(geometry.slots as u64)
                .and_then(|slots| slots.checked_mul(geometry.record_bytes as u64)),
            ram_bytes: Some(self.store_bytes),
            disk_bytes: if mode == ExpertPlacementMode::DiskStreamed {
                disk_source_bytes
            } else {
                None
            },
            slots_per_layer: Some(geometry.slots),
            layer_slots_min_max: None,
        }
    }

    /// Reports placement for a [`HeterogeneousBankGeometry`] with exact summed physical device
    /// bytes. Omits `slots_per_layer` and populates `layer_slots_min_max` for geometries
    /// whose layers hold distinct slot counts.
    #[cfg_attr(
        not(test),
        allow(dead_code, reason = "heterogeneous layer-capacity contract")
    )]
    pub(crate) fn expert_placement_heterogeneous(
        &self,
        geometry: &HeterogeneousBankGeometry,
        tier: TierChoice,
        disk_source_bytes: Option<u64>,
    ) -> Result<ExpertPlacement, EngError> {
        let all_resident = geometry.layer_slots.iter().all(|&s| s == geometry.experts);
        let mode = if all_resident {
            ExpertPlacementMode::Resident
        } else if tier == TierChoice::Disk {
            ExpertPlacementMode::DiskStreamed
        } else {
            ExpertPlacementMode::HostStreamed
        };
        let uniform = geometry.is_uniform();
        Ok(ExpertPlacement {
            mode,
            vram_bytes: Some(geometry.total_device_bytes()?),
            ram_bytes: Some(self.store_bytes),
            disk_bytes: if mode == ExpertPlacementMode::DiskStreamed {
                disk_source_bytes
            } else {
                None
            },
            slots_per_layer: uniform,
            layer_slots_min_max: uniform.is_none().then(|| geometry.slot_bounds()),
        })
    }

    pub(crate) fn new(
        geometry: &BankGeometry,
        mode: HostMode,
        memory: &HostMemory,
        terms: &HostTerms,
    ) -> Result<Self, EngError> {
        let overflow = || plan_error("the host byte counts overflow".into());
        let places_per_layer = mode.places_per_layer(geometry);
        let store_bytes = (geometry.layers as u64)
            .checked_mul(places_per_layer as u64)
            .and_then(|places| places.checked_mul(geometry.record_bytes as u64))
            .ok_or_else(overflow)?;
        let scratch_bytes = 2 * (geometry.record_bytes as u64 + terms.stream_slot_metadata);
        let os_floor = memory.os_floor();
        let ngram_staging_bytes = terms.ngram_staging_bytes().ok_or_else(overflow)?;
        let process_bytes = store_bytes
            .checked_add(scratch_bytes)
            .and_then(|sum| sum.checked_add(ngram_staging_bytes))
            .and_then(|sum| sum.checked_add(terms.engine_heap))
            .and_then(|sum| sum.checked_add(terms.margin))
            .ok_or_else(overflow)?;
        let needed_now = process_bytes.checked_add(os_floor).ok_or_else(overflow)?;
        if needed_now > memory.available {
            return Err(plan_error(format!(
                "{store_bytes} pinned store bytes, {scratch_bytes} stream scratch, \
                 {ngram_staging_bytes} n-gram staging, {} heap and {} margin plus the {os_floor} \
                 byte OS floor need {needed_now} bytes, {} are available",
                terms.engine_heap, terms.margin, memory.available
            )));
        }
        let page_cache_left = memory.available - needed_now;
        if page_cache_left < terms.ngram_cache_min {
            return Err(plan_error(format!(
                "{page_cache_left} bytes of page cache are left of {} available; the n-gram \
                 page-cache floor is {}",
                memory.available, terms.ngram_cache_min
            )));
        }
        Ok(Self {
            mode,
            places_per_layer,
            store_bytes,
            scratch_bytes,
            ngram_staging_bytes,
            os_floor,
            process_bytes,
            page_cache_left,
        })
    }

    pub(crate) fn new_disk(
        geometry: &BankGeometry,
        memory: &HostMemory,
        terms: &HostTerms,
        ring_bytes: u64,
    ) -> Result<Self, EngError> {
        let overflow = || plan_error("the host byte counts overflow".into());
        let scratch_bytes = 2 * (geometry.record_bytes as u64 + terms.stream_slot_metadata);
        let os_floor = memory.os_floor();
        let ngram_staging_bytes = terms.ngram_staging_bytes().ok_or_else(overflow)?;
        let process_bytes = ring_bytes
            .checked_add(scratch_bytes)
            .and_then(|sum| sum.checked_add(ngram_staging_bytes))
            .and_then(|sum| sum.checked_add(terms.engine_heap))
            .and_then(|sum| sum.checked_add(terms.margin))
            .ok_or_else(overflow)?;
        let needed_now = process_bytes.checked_add(os_floor).ok_or_else(overflow)?;
        if needed_now > memory.available {
            return Err(plan_error(format!(
                "{ring_bytes} staging-ring bytes, {scratch_bytes} stream scratch, \
                 {ngram_staging_bytes} n-gram staging, {} heap and {} margin plus the {os_floor} \
                 byte OS floor need {needed_now} bytes, {} are available",
                terms.engine_heap, terms.margin, memory.available
            )));
        }
        let page_cache_left = memory.available - needed_now;
        if page_cache_left < terms.ngram_cache_min {
            return Err(plan_error(format!(
                "{page_cache_left} bytes of page cache are left of {} available; the n-gram \
                 page-cache floor is {}",
                memory.available, terms.ngram_cache_min
            )));
        }
        Ok(Self {
            mode: HostMode::Disk,
            places_per_layer: 0,
            store_bytes: 0,
            scratch_bytes,
            ngram_staging_bytes,
            os_floor,
            process_bytes,
            page_cache_left,
        })
    }

    pub(crate) fn choose_store_tier(
        geometry: &BankGeometry,
        memory: &HostMemory,
        terms: &HostTerms,
        ring_bytes: u64,
    ) -> Result<TierChoice, EngError> {
        let overflow = || plan_error("the host byte counts overflow".into());
        let record = geometry.record_bytes as u64;
        let slot = record
            .checked_add(terms.stream_slot_metadata)
            .ok_or_else(overflow)?;
        let staging = terms.ngram_staging_bytes().ok_or_else(overflow)?;
        let overhead_bytes = slot
            .checked_mul(2)
            .and_then(|scratch| scratch.checked_add(staging))
            .and_then(|sum| sum.checked_add(terms.engine_heap))
            .and_then(|sum| sum.checked_add(terms.margin))
            .and_then(|sum| sum.checked_add(memory.os_floor()))
            .ok_or_else(overflow)?;
        choose_tier(&TierBudget {
            record_bytes: record,
            layers: geometry.layers,
            experts: geometry.experts,
            slots: geometry.slots,
            max_spare_places: 1,
            min_spare_places: 1,
            overhead_bytes,
            cache_floor: terms.ngram_cache_min,
            ring_bytes,
            available: memory.available,
            card: None,
        })
        .map_err(
            |ladder| match Self::new(geometry, HostMode::Exclusive, memory, terms) {
                Err(refused) => EngError::MemoryPlan(format!(
                    "{}; the host budget cannot carry the exclusive store either: {}",
                    ladder.describe(),
                    refused.describe()
                )),
                Ok(_) => ladder,
            },
        )
    }

    pub(crate) fn bank_mode_tier(
        mode: Option<&str>,
        geometry: &BankGeometry,
        memory: &HostMemory,
        terms: &HostTerms,
        ring_bytes: u64,
    ) -> Result<TierChoice, EngError> {
        match mode {
            None | Some("") | Some("auto") => {
                Self::choose_store_tier(geometry, memory, terms, ring_bytes)
            }
            Some("inclusive") => Ok(TierChoice::Inclusive),
            Some("exclusive") => Ok(TierChoice::Exclusive { spare_places: 1 }),
            Some("disk") => Ok(TierChoice::Disk),
            Some(other) => Err(EngError::BadRequest(format!(
                "FIFI_FLASH_NEXT_BANK_MODE={other}: only auto, inclusive, exclusive and disk are \
                 valid"
            ))),
        }
    }
}

// ---- Routed-expert VRAM/host/disk tier plan --------------------------------

fn refuse_tier(detail: String) -> EngError {
    EngError::MemoryPlan(format!("Flash-Next expert tier: {detail}"))
}

fn budget_error(error: BudgetError) -> EngError {
    refuse_tier(format!("{error:?}"))
}

/// Geometry of uniform-size routed experts across layers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct TierShape {
    pub(crate) layers: usize,
    pub(crate) experts: usize,
    pub(crate) top_k: usize,
    pub(crate) expert_bytes: u64,
}

impl TierShape {
    pub(crate) fn from_pack(
        layers: usize,
        experts: usize,
        top_k: usize,
        total_expert_bytes: u64,
    ) -> Result<Self, EngError> {
        let count = (layers as u64)
            .checked_mul(experts as u64)
            .filter(|&count| count > 0)
            .ok_or_else(|| refuse_tier("the layer and expert counts must be nonzero".into()))?;
        if !total_expert_bytes.is_multiple_of(count) {
            return Err(refuse_tier(format!(
                "{total_expert_bytes} expert bytes do not divide over {layers} x {experts} experts"
            )));
        }
        Ok(Self {
            layers,
            experts,
            top_k,
            expert_bytes: total_expert_bytes / count,
        })
    }

    pub(crate) fn slot_cost(&self) -> u64 {
        self.layers as u64 * self.expert_bytes
    }
}

/// Pooled indexer key bytes per position under `format` (`0` for `idx_dim == 0` and `ratio > 0`).
pub(crate) fn indexer_key_bytes_for_format(
    idx_dim: u64,
    ratio: u64,
    format: crate::family::step::layout::QsaIndexFormat,
) -> Result<u64, EngError> {
    if ratio == 0 {
        return Err(refuse_tier(format!(
            "the indexer key of {idx_dim} {} values does not divide over {ratio} positions",
            format.label()
        )));
    }
    if idx_dim == 0 {
        return Ok(0);
    }
    let idx_dim_u32 = u32::try_from(idx_dim)
        .map_err(|_| refuse_tier("the indexer key dimension overflows u32".into()))?;
    let block_bytes = format.block_bytes(idx_dim_u32)? as u64;
    if format == crate::family::step::layout::QsaIndexFormat::F32
        && !block_bytes.is_multiple_of(ratio)
    {
        return Err(refuse_tier(format!(
            "the indexer key of {idx_dim} f32 values does not divide over {ratio} positions"
        )));
    }
    Ok(block_bytes.div_ceil(ratio))
}

/// Pooled f32 indexer key bytes per position (`0` for `idx_dim == 0` and `ratio > 0`).
pub(crate) fn indexer_key_bytes(idx_dim: u64, ratio: u64) -> Result<u64, EngError> {
    indexer_key_bytes_for_format(
        idx_dim,
        ratio,
        crate::family::step::layout::QsaIndexFormat::F32,
    )
}

/// Raw element-size K/V + pooled indexer bytes per position across `qsa_layers` attention layers.
pub(crate) fn position_bytes(
    qsa_layers: u64,
    heads_kv: u64,
    head_dim: u64,
    kv_elem_bytes: u64,
    (idx_dim, ratio): (u64, u64),
) -> Result<u64, EngError> {
    let format = match kv_elem_bytes {
        1 => crate::family::kv_format::KvFormat::Int8 {
            group: 1,
            scale_bytes: 0,
        },
        2 => crate::family::kv_format::KvFormat::F16,
        4 => crate::family::kv_format::KvFormat::F32,
        other => {
            return Err(refuse_tier(format!(
                "the K/V element size {other} bytes is neither 1, 2 nor 4"
            )));
        }
    };
    let kv =
        format.layer_position_bytes(crate::family::kv_format::KvRowShape { heads_kv, head_dim })?;
    indexer_key_bytes(idx_dim, ratio)?
        .checked_add(kv)
        .and_then(|per_position| per_position.checked_mul(qsa_layers))
        .ok_or_else(|| refuse_tier("the bytes of one position overflow".into()))
}

/// Measured VRAM + host inputs to [`TierPlan`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct TierInputs {
    pub(crate) shape: TierShape,
    pub(crate) vram: VramBudget,
    pub(crate) kv: KvPlan,
    pub(crate) host: HostFrame,
    pub(crate) ring_backing_bytes: u64,
}

impl TierInputs {
    pub(crate) fn measured(
        shape: TierShape,
        (trunk_bytes, state_bytes): (u64, u64),
        kv: KvPlan,
        free_vram: u64,
        host: HostFrame,
        ring_backing_bytes: u64,
    ) -> Self {
        let runtime_overhead_floor = crate::family::mem::DEVICE.runtime_overhead_floor;
        Self {
            shape,
            vram: VramBudget {
                usable: free_vram,
                non_expert: trunk_bytes.saturating_add(state_bytes),
                state: PREFILL_PART_CHARGE_BYTES as u64,
                arena: runtime_overhead_floor,
                desktop_reserve: FIXED_ADMISSION_MARGIN_BYTES as u64
                    + PREFILL_SPARE_MIN_BYTES as u64
                    + ADMISSION_UNCERTAINTY_BAND_BYTES,
            },
            kv,
            ring_backing_bytes,
            host,
        }
    }

    pub(crate) fn with_prefill_arena(mut self, bytes: u64) -> Result<Self, EngError> {
        self.vram.arena = self
            .vram
            .arena
            .checked_add(bytes)
            .ok_or_else(|| refuse_tier("prefill arena bytes overflow".into()))?;
        Ok(self)
    }

    #[cfg(test)]
    pub(crate) fn cost_model_3090(
        shape: TierShape,
        (trunk_bytes, state_bytes): (u64, u64),
        kv: KvPlan,
        ring_backing_bytes: u64,
    ) -> Self {
        Self {
            shape,
            vram: VramBudget {
                usable: 24 * GIB,
                non_expert: trunk_bytes + state_bytes,
                state: 64 * MIB,
                arena: 512 * MIB,
                desktop_reserve: 1400 * MIB,
            },
            kv,
            ring_backing_bytes,
            host: HostFrame::with_default_terms(HostMemory::from_pair(62 * GIB, 62 * GIB)),
        }
    }
}

/// Optional device-resident cold-staging specification solved jointly with hot expert banks.
#[cfg_attr(
    not(test),
    allow(
        dead_code,
        reason = "joint tiering input consumed by TierPlan::new_joint and tests"
    )
)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct TierStagingSpec {
    pub(crate) cold_unit_bytes: u64,
    pub(crate) legacy_cold_unit_bytes: u64,
    pub(crate) cold_min_slots: usize,
    pub(crate) cold_target_slots: usize,
    pub(crate) exact_slots: bool,
    pub(crate) min_slots: Option<usize>,
}

/// Settled VRAM/host/disk routed-expert tier split.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct TierPlan {
    shape: TierShape,
    slots_per_layer: usize,
    vram: VramPlan,
    kv_placement: KvTierPlacement,
    cold_bytes: u64,
    host_spare: u64,
    store_tier: TierChoice,
    device_stage: Option<TieredFitPlan>,
}

impl TierPlan {
    pub(crate) fn new(inputs: &TierInputs) -> Result<Self, EngError> {
        Self::new_joint(inputs, None, JointTieredMode::Legacy)
    }

    #[cfg_attr(
        not(test),
        allow(dead_code, reason = "opt-in joint tier fitting entrypoint")
    )]
    pub(crate) fn new_joint_from_env(
        inputs: &TierInputs,
        staging: Option<TierStagingSpec>,
    ) -> Result<Self, EngError> {
        let mode = joint_tiered_mode_from_env().map_err(budget_error)?;
        Self::new_joint(inputs, staging, mode)
    }

    pub(crate) fn new_joint(
        inputs: &TierInputs,
        staging: Option<TierStagingSpec>,
        mode: JointTieredMode,
    ) -> Result<Self, EngError> {
        Self::new_joint_with_kv_tiers(inputs, staging, mode, KvTierSpec::vram_only())
    }

    /// Tier-aware physical KV admission alongside routed-expert VRAM/host/disk planning.
    ///
    /// Deducts settled Host RAM KV (`kv_placement.host_bytes`) from host headroom before selecting
    /// the expert store tier (`Inclusive`, `Exclusive`, or `Disk`). This prevents active multi-tier
    /// KV and pinned expert weights from double-counting or overcommitting Host RAM.
    pub(crate) fn new_joint_with_kv_tiers(
        inputs: &TierInputs,
        staging: Option<TierStagingSpec>,
        mode: JointTieredMode,
        kv_tiers: KvTierSpec,
    ) -> Result<Self, EngError> {
        let shape = inputs.shape;
        if shape.top_k == 0 || shape.top_k > shape.experts {
            return Err(refuse_tier(format!(
                "top_k {} is outside 1..={}",
                shape.top_k, shape.experts
            )));
        }
        let min_slots = staging.and_then(|s| s.min_slots).unwrap_or(shape.top_k);
        let size = ExpertSize {
            bytes: shape.expert_bytes,
            layers: shape.layers,
        };
        let (mut vram, kv_placement) =
            plan_vram_tiered_kv(&inputs.vram, &inputs.kv, &size, min_slots, kv_tiers)
                .map_err(budget_error)?;
        let (slots_per_layer, device_stage) = if let Some(stage) = staging {
            let post_kv_free = vram
                .bank_bytes
                .checked_add(vram.vram_left)
                .and_then(|sum| sum.checked_add(inputs.vram.desktop_reserve))
                .ok_or_else(|| refuse_tier("the post-KV VRAM bytes overflow".into()))?;
            let fit = plan_tiered_banks_and_staging(
                &TieredFitInput {
                    free_bytes: post_kv_free,
                    reserve_bytes: inputs.vram.desktop_reserve,
                    slot_bytes_per_layer: shape.expert_bytes,
                    layers: shape.layers,
                    min_slots,
                    max_experts: shape.experts,
                    exact_slots: stage.exact_slots,
                    cold_unit_bytes: stage.cold_unit_bytes,
                    legacy_cold_unit_bytes: stage.legacy_cold_unit_bytes,
                    cold_min_slots: stage.cold_min_slots,
                    cold_target_slots: stage.cold_target_slots,
                },
                mode,
            )
            .map_err(budget_error)?;
            vram.bank_slots_per_layer = fit.slots_per_layer;
            vram.bank_bytes = fit.bank_bytes;
            vram.vram_left = fit.unallocated_vram_bytes;
            (fit.slots_per_layer, Some(fit))
        } else {
            (vram.bank_slots_per_layer.min(shape.experts), None)
        };
        let cold_bytes = (shape.experts - slots_per_layer) as u64 * shape.slot_cost();
        let record_bytes = usize::try_from(shape.expert_bytes)
            .map_err(|_| refuse_tier("the expert record does not fit usize".into()))?;
        let geometry = BankGeometry {
            layers: shape.layers,
            experts: shape.experts,
            top_k: shape.top_k,
            slots: slots_per_layer,
            record_bytes,
        };
        let HostFrame { memory, terms } = inputs.host;
        // Charge settled Host RAM KV bytes against host headroom before sizing pinned expert
        // backing so KV and expert stores cannot double-count Host RAM.
        let host_terms = HostTerms {
            engine_heap: terms
                .engine_heap
                .checked_add(kv_placement.host_bytes)
                .ok_or_else(|| refuse_tier("host terms + host KV bytes overflow".into()))?,
            ..terms
        };
        let ring = inputs.ring_backing_bytes;
        let outside = shape.experts - slots_per_layer;
        let kv_note = if kv_placement.host_bytes > 0 {
            format!(" alongside {} host-KV bytes", kv_placement.host_bytes)
        } else {
            String::new()
        };
        let missed = |why: String| {
            refuse_tier(format!(
                "{outside} experts outside the {slots_per_layer} slots of each layer need \
                 {cold_bytes} pinned host bytes{kv_note}, the host budget of {} bytes cannot carry them \
                 beside the process and the OS floor: {why}",
                memory.available
            ))
        };
        let tier = HostPinPlan::choose_store_tier(&geometry, &memory, &host_terms, ring)
            .map_err(|refused| missed(refused.describe()))?;
        let (store_tier, host_spare, cold_bytes) = match tier {
            TierChoice::Disk if ring == 0 => {
                let pinned = HostPinPlan::new(&geometry, HostMode::Exclusive, &memory, &host_terms);
                return Err(missed(match pinned {
                    Err(refused) => refused.describe(),
                    Ok(_) => "the ladder offered the disk tier without a ring".into(),
                }));
            }
            TierChoice::Disk => {
                let plan = HostPinPlan::new_disk(&geometry, &memory, &host_terms, ring)?;
                (TierChoice::Disk, plan.page_cache_left, 0)
            }
            TierChoice::Inclusive => {
                let plan = HostPinPlan::new(&geometry, HostMode::Inclusive, &memory, &host_terms)?;
                (tier, plan.page_cache_left, cold_bytes)
            }
            TierChoice::Exclusive { .. } => {
                let plan = HostPinPlan::new(&geometry, HostMode::Exclusive, &memory, &host_terms)?;
                (tier, plan.page_cache_left, cold_bytes)
            }
            TierChoice::CardTiered { .. } | TierChoice::CardDisk { .. } => {
                return Err(refuse_tier(
                    "the host ladder answered a card tier to a plan that passed no card figures"
                        .into(),
                ));
            }
        };
        Ok(Self {
            shape,
            slots_per_layer,
            vram,
            kv_placement,
            cold_bytes,
            host_spare,
            store_tier,
            device_stage,
        })
    }

    /// Settled physical KV position and byte split across VRAM, Host RAM, and Local NVMe.
    #[cfg_attr(
        not(test),
        allow(dead_code, reason = "tier-aware KV placement accessor (Slice R3.4)")
    )]
    pub(crate) fn kv_placement(&self) -> KvTierPlacement {
        self.kv_placement
    }

    /// Derives a [`KvTierSpec`] from authoritative [`super::ResourceLedger`] physical domain
    /// headroom without creating a second capacity table.
    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "authoritative ResourceLedger-derived KV tier constraints (Slice R3.4)"
        )
    )]
    pub(crate) fn kv_tier_spec_from_ledger(
        ledger: &super::ResourceLedger,
        vram_kv_cap_bytes: Option<u64>,
        allow_host_kv: bool,
        allow_nvme_kv: bool,
    ) -> KvTierSpec {
        let is_unified = ledger.topology().is_unified();
        let accel_avail = ledger.domain_headroom(super::PhysicalMemoryDomain::DiscreteDevice);
        let effective_vram_cap = if is_unified {
            Some(vram_kv_cap_bytes.map_or(accel_avail, |cap| cap.min(accel_avail)))
        } else {
            vram_kv_cap_bytes.map(|cap| cap.min(accel_avail))
        };
        let host_domain = if is_unified {
            super::PhysicalMemoryDomain::UnifiedMemory
        } else {
            super::PhysicalMemoryDomain::HostRam
        };
        let host_headroom = ledger.domain_headroom(host_domain);
        KvTierSpec {
            vram_kv_cap_bytes: effective_vram_cap,
            host_kv_allowed: if allow_host_kv {
                if is_unified {
                    host_headroom.saturating_sub(effective_vram_cap.unwrap_or(0))
                } else {
                    host_headroom
                }
            } else {
                0
            },
            nvme_kv_allowed: if allow_nvme_kv {
                ledger.domain_headroom(super::PhysicalMemoryDomain::LocalNvme)
            } else {
                0
            },
        }
    }

    /// Validates that this settled [`TierPlan`]'s physical KV and expert commitments fit within
    /// authoritative [`super::ResourceLedger`] domain headroom across discrete or unified
    /// topologies without double-counting unified memory.
    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "joint expert + multi-tier KV ResourceLedger admission check (Slice R3.4)"
        )
    )]
    pub(crate) fn validate_against_resource_ledger(
        &self,
        ledger: &super::ResourceLedger,
    ) -> Result<(), EngError> {
        let vram_need = self
            .kv_placement
            .vram_bytes
            .checked_add(self.bank_bytes())
            .and_then(|s| s.checked_add(self.cold_stage_bytes()))
            .ok_or_else(|| refuse_tier("device VRAM commitment sum overflows".into()))?;
        let host_need = self
            .kv_placement
            .host_bytes
            .checked_add(self.cold_bytes)
            .ok_or_else(|| refuse_tier("host RAM commitment sum overflows".into()))?;
        let nvme_need = self.kv_placement.nvme_bytes;

        if ledger.topology().is_unified() {
            let accel_avail = ledger.domain_headroom(super::PhysicalMemoryDomain::DiscreteDevice);
            if vram_need > accel_avail {
                return Err(refuse_tier(format!(
                    "unified accelerator KV + expert plan needs {vram_need} bytes \
                     (vram_kv={}, bank={}, cold_stage={}), exceeding accelerator working-set \
                     headroom {accel_avail} bytes",
                    self.kv_placement.vram_bytes,
                    self.bank_bytes(),
                    self.cold_stage_bytes(),
                )));
            }
            let unified_need = vram_need
                .checked_add(host_need)
                .ok_or_else(|| refuse_tier("unified memory commitment sum overflows".into()))?;
            let unified_avail = ledger.domain_headroom(super::PhysicalMemoryDomain::UnifiedMemory);
            if unified_need > unified_avail {
                return Err(refuse_tier(format!(
                    "combined unified KV + expert plan needs {unified_need} bytes \
                     (vram_kv={}, host_kv={}, bank={}, cold_stage={}, cold_host={}), \
                     exceeding unified headroom {unified_avail} bytes",
                    self.kv_placement.vram_bytes,
                    self.kv_placement.host_bytes,
                    self.bank_bytes(),
                    self.cold_stage_bytes(),
                    self.cold_bytes,
                )));
            }
        } else {
            let vram_avail = ledger.domain_headroom(super::PhysicalMemoryDomain::DiscreteDevice);
            if vram_need > vram_avail {
                return Err(refuse_tier(format!(
                    "combined VRAM KV + expert plan needs {vram_need} bytes \
                     (vram_kv={}, bank={}, cold_stage={}), exceeding device headroom {vram_avail} bytes",
                    self.kv_placement.vram_bytes,
                    self.bank_bytes(),
                    self.cold_stage_bytes(),
                )));
            }
            let host_avail = ledger.domain_headroom(super::PhysicalMemoryDomain::HostRam);
            if host_need > host_avail {
                return Err(refuse_tier(format!(
                    "combined Host RAM KV + expert plan needs {host_need} bytes \
                     (host_kv={}, cold_host={}), exceeding host headroom {host_avail} bytes",
                    self.kv_placement.host_bytes, self.cold_bytes,
                )));
            }
        }

        if nvme_need > 0 {
            let nvme_avail = ledger.domain_headroom(super::PhysicalMemoryDomain::LocalNvme);
            if nvme_need > nvme_avail {
                return Err(refuse_tier(format!(
                    "local NVMe KV spill needs {nvme_need} bytes, exceeding NVMe headroom {nvme_avail} bytes"
                )));
            }
        }
        Ok(())
    }

    pub(crate) fn slots_per_layer(&self) -> usize {
        self.slots_per_layer
    }

    pub(crate) fn bank_bytes(&self) -> u64 {
        self.slots_per_layer as u64 * self.shape.slot_cost()
    }

    pub(crate) fn cold_bytes(&self) -> u64 {
        self.cold_bytes
    }

    #[cfg_attr(
        not(test),
        allow(dead_code, reason = "joint tier staging breakdown accessor")
    )]
    pub(crate) fn device_stage(&self) -> Option<crate::family::tier_budget::TieredFitPlan> {
        self.device_stage
    }

    #[cfg_attr(
        not(test),
        allow(dead_code, reason = "device cold staging bytes accessor on TierPlan")
    )]
    pub(crate) fn cold_stage_bytes(&self) -> u64 {
        self.device_stage.map_or(0, |stage| stage.cold_bytes)
    }

    pub(crate) fn host_spare_bytes(&self) -> u64 {
        self.host_spare
    }

    pub(crate) fn store_tier(&self) -> TierChoice {
        self.store_tier
    }

    pub(crate) fn vram_left(&self) -> u64 {
        self.vram.vram_left
    }

    /// The settled whole-position VRAM/host KV split, exposed so step admission and ledger
    /// adoption consume the same `plan_vram` answer instead of re-deriving it.
    pub(crate) fn vram_plan(&self) -> VramPlan {
        self.vram
    }

    pub(crate) fn kv_vram_positions(&self) -> u64 {
        self.vram.kv_vram_positions
    }

    pub(crate) fn kv_host_positions(&self) -> u64 {
        self.vram.kv_host_positions
    }

    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "tier-aware NVMe KV position accessor (Slice R3.4)"
        )
    )]
    pub(crate) fn kv_nvme_positions(&self) -> u64 {
        self.kv_placement.nvme_positions
    }

    pub(crate) fn shape(&self) -> TierShape {
        self.shape
    }

    /// Computes a regularized per-layer slot allocation strictly bounded by `self.bank_bytes()`.
    #[cfg_attr(
        not(test),
        allow(dead_code, reason = "layer-adaptive TierPlan extension")
    )]
    pub(crate) fn plan_layer_capacities(
        &self,
        curves: &LayerResponseCurves,
        shrink_toward_uniform: f64,
    ) -> Result<(LayerCapacityPlan, HeterogeneousBankGeometry), EngError> {
        let plan =
            solve_static_marginal_per_byte(curves, self.bank_bytes(), shrink_toward_uniform)?;
        let geom = self.validate_layer_capacities(&plan, &curves.record_bytes)?;
        Ok((plan, geom))
    }

    /// Validates that a heterogeneous [`LayerCapacityPlan`] strictly conserves this [`TierPlan`]'s
    /// settled physical VRAM bank budget and layer/expert bounds.
    #[cfg_attr(
        not(test),
        allow(dead_code, reason = "layer-adaptive TierPlan extension")
    )]
    pub(crate) fn validate_layer_capacities(
        &self,
        plan: &LayerCapacityPlan,
        layer_record_bytes: &[u64],
    ) -> Result<HeterogeneousBankGeometry, EngError> {
        if plan.layer_slots.len() != self.shape.layers
            || layer_record_bytes.len() != self.shape.layers
        {
            return Err(refuse_tier(format!(
                "layer capacity plan has {} layers, expected {}",
                plan.layer_slots.len(),
                self.shape.layers
            )));
        }
        let geom = HeterogeneousBankGeometry::new(
            self.shape.experts,
            self.shape.top_k,
            plan.layer_slots.clone(),
            layer_record_bytes.to_vec(),
        )?;
        let exact_bytes = geom.total_device_bytes()?;
        if exact_bytes > self.bank_bytes() {
            return Err(refuse_tier(format!(
                "heterogeneous layer capacities need {exact_bytes} B, exceeding TierPlan bank budget {} B",
                self.bank_bytes()
            )));
        }
        Ok(geom)
    }

    /// Builds a [`HotSet`] honoring per-layer slot capacities `layer_slots` (generalizing
    /// [`Self::hot_set`]).
    #[cfg_attr(
        not(test),
        allow(dead_code, reason = "layer-adaptive TierPlan extension")
    )]
    pub(crate) fn hot_set_for_layers(
        &self,
        layer_slots: &[usize],
        counts: &[Vec<u64>],
    ) -> Result<HotSet, EngError> {
        let shape = self.shape;
        if shape.layers == 0 || shape.experts == 0 || layer_slots.len() != shape.layers {
            return Err(refuse_tier("invalid heterogeneous hot-set geometry".into()));
        }
        let held_by_layer =
            rank_hot_experts_per_layer(shape.layers, shape.experts, layer_slots, counts)
                .map_err(refuse_tier)?;
        let experts = u32::try_from(shape.experts)
            .map_err(|_| refuse_tier("the expert count does not fit u32".into()))?;
        let mut residency = Residency::default();
        let mut rows = Vec::with_capacity(shape.layers);
        for (layer, held) in held_by_layer.iter().enumerate() {
            let mut row = vec![-1i32; shape.experts];
            for (slot, &expert) in held.iter().enumerate() {
                row[usize::from(expert)] = slot as i32;
            }
            for (expert, &slot) in row.iter().enumerate() {
                let id = ExpertId {
                    layer: layer as u32,
                    expert: expert as u32,
                };
                let placement = if slot >= 0 {
                    Placement::Gpu
                } else {
                    Placement::Cpu
                };
                residency.set_placement(id, experts, placement)?;
            }
            rows.push(row);
        }
        Ok(HotSet {
            table: SlotTable {
                slots: layer_slots.iter().copied().max().unwrap_or(0),
                rows,
            },
            residency,
        })
    }

    pub(crate) fn hot_set(&self, counts: &[Vec<u64>]) -> Result<HotSet, EngError> {
        let shape = self.shape;
        if shape.layers == 0 || shape.experts == 0 || self.slots_per_layer > shape.experts {
            return Err(refuse_tier("invalid hot-set geometry".into()));
        }
        let uniform = vec![self.slots_per_layer; shape.layers];
        self.hot_set_for_layers(&uniform, counts)
    }
}

/// Per-layer slot table (`slot` or `-1` per expert) read by the device classifier.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SlotTable {
    slots: usize,
    rows: Vec<Vec<i32>>,
}

impl SlotTable {
    pub(crate) fn slots(&self) -> usize {
        self.slots
    }

    pub(crate) fn row(&self, layer: usize) -> &[i32] {
        self.rows.get(layer).map_or(&[], Vec::as_slice)
    }

    pub(crate) fn slot_of(&self, layer: usize, expert: usize) -> Option<usize> {
        let slot = *self.rows.get(layer)?.get(expert)?;
        usize::try_from(slot).ok()
    }

    pub(crate) fn classify(
        &self,
        layer: usize,
        ids: &[i32],
        weights: &[f32],
    ) -> Result<Classified, LengthMismatch> {
        classify_reference(self.row(layer), self.slots, ids, weights)
    }
}

/// Slot table paired with [`Residency`] placement map.
#[derive(Debug)]
pub(crate) struct HotSet {
    pub(crate) table: SlotTable,
    pub(crate) residency: Residency,
}

/// Router pick counts per `(layer, expert)` for [`TierPlan::hot_set`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct RouteCounts {
    counts: Vec<Vec<u64>>,
}

impl RouteCounts {
    pub(crate) fn new(layers: usize, experts: usize) -> Self {
        Self {
            counts: vec![vec![0; experts]; layers],
        }
    }

    pub(crate) fn record(&mut self, layer: usize, picks: &[u32]) -> Result<(), EngError> {
        let row = self
            .counts
            .get_mut(layer)
            .ok_or_else(|| refuse_tier(format!("layer {layer} is outside the profile")))?;
        for &expert in picks {
            *row.get_mut(expert as usize).ok_or_else(|| {
                refuse_tier(format!("expert {expert} is outside layer {layer}"))
            })? += 1;
        }
        Ok(())
    }

    pub(crate) fn counts(&self) -> &[Vec<u64>] {
        &self.counts
    }
}

// ---- Context-dependent K/V + expert-slot budget ----------------------------

/// Context search granule (1024 positions).
pub(crate) const CONTEXT_GRANULE: u64 = CONTEXT_SEARCH_STEP as u64;

fn refuse_context(label: &str, detail: String) -> EngError {
    EngError::MemoryPlan(format!("{label}: {detail}"))
}

/// Device K/V storage format for hybrid/indexed attention layers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum KvFormat {
    F16,
    Int8,
}

impl KvFormat {
    pub(crate) fn element_bytes(self) -> u64 {
        match self {
            Self::F16 => 2,
            Self::Int8 => 1,
        }
    }

    pub(crate) fn row_scale_bytes(self) -> u64 {
        match self {
            Self::F16 => 0,
            Self::Int8 => 4,
        }
    }

    pub(crate) fn has_kernels(self) -> bool {
        matches!(self, Self::F16)
    }
}

/// Attention + optional pooled-indexer K/V geometry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct KvGeometry {
    pub(crate) cached_layers: u64,
    pub(crate) heads_kv: u64,
    pub(crate) head_dim: u64,
    pub(crate) idx_dim: u64,
    pub(crate) ratio: u64,
}

fn shared_kv_format(
    label: &str,
    format: KvFormat,
    head_dim: u64,
) -> Result<crate::family::kv_format::KvFormat, EngError> {
    Ok(match format {
        KvFormat::F16 => crate::family::kv_format::KvFormat::F16,
        KvFormat::Int8 => crate::family::kv_format::KvFormat::Int8 {
            group: u32::try_from(head_dim).map_err(|_| {
                refuse_context(
                    label,
                    "the K/V head dimension does not fit the shared format".into(),
                )
            })?,
            scale_bytes: 4,
        },
    })
}

impl KvGeometry {
    pub(crate) fn position_bytes(&self, format: KvFormat) -> Result<u64, EngError> {
        self.position_bytes_with_index_format(
            "Flash-Next context budget",
            format,
            crate::family::step::layout::QsaIndexFormat::F32,
        )
    }

    pub(crate) fn position_bytes_labeled(
        &self,
        label: &str,
        format: KvFormat,
    ) -> Result<u64, EngError> {
        self.position_bytes_with_index_format(
            label,
            format,
            crate::family::step::layout::QsaIndexFormat::F32,
        )
    }

    pub(crate) fn position_bytes_with_index_format(
        &self,
        label: &str,
        format: KvFormat,
        index_format: crate::family::step::layout::QsaIndexFormat,
    ) -> Result<u64, EngError> {
        let kv = shared_kv_format(label, format, self.head_dim)?.layer_position_bytes(
            crate::family::kv_format::KvRowShape {
                heads_kv: self.heads_kv,
                head_dim: self.head_dim,
            },
        )?;
        self.cached_layers
            .checked_mul(
                kv.checked_add(indexer_key_bytes_for_format(
                    self.idx_dim,
                    self.ratio,
                    index_format,
                )?)
                .ok_or_else(|| {
                    refuse_context(label, "the bytes of one position overflow".into())
                })?,
            )
            .ok_or_else(|| refuse_context(label, "the bytes of one position overflow".into()))
    }
}

/// Settled context and expert placement plan.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ContextPlan {
    pub(crate) positions: u64,
    pub(crate) format: KvFormat,
    pub(crate) index_format: crate::family::step::layout::QsaIndexFormat,
    pub(crate) plan: TierPlan,
}

/// Context-parametrized routed-MoE memory planner.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ContextBudget {
    label: &'static str,
    base: TierInputs,
    geometry: KvGeometry,
    index_format: crate::family::step::layout::QsaIndexFormat,
}

impl ContextBudget {
    pub(crate) fn new(base: TierInputs, geometry: KvGeometry) -> Self {
        Self::new_labeled("Flash-Next context budget", base, geometry)
    }

    pub(crate) fn new_labeled(label: &'static str, base: TierInputs, geometry: KvGeometry) -> Self {
        Self {
            label,
            base,
            geometry,
            index_format: crate::family::step::layout::QsaIndexFormat::F32,
        }
    }

    pub(crate) fn with_index_format(
        mut self,
        index_format: crate::family::step::layout::QsaIndexFormat,
    ) -> Self {
        self.index_format = index_format;
        self
    }

    pub(crate) fn index_format(&self) -> crate::family::step::layout::QsaIndexFormat {
        self.index_format
    }

    pub(crate) fn geometry(&self) -> KvGeometry {
        self.geometry
    }

    pub(crate) fn plan_at_with(
        &self,
        positions: u64,
        format: KvFormat,
        kv_tiers: KvTierSpec,
        ledger: Option<&super::ResourceLedger>,
    ) -> Result<TierPlan, EngError> {
        if positions == 0 {
            return Err(refuse_context(
                self.label,
                "a context of zero positions".into(),
            ));
        }
        let mut inputs = self.base;
        inputs.kv = KvPlan {
            positions,
            bytes_per_position: self.geometry.position_bytes_with_index_format(
                self.label,
                format,
                self.index_format,
            )?,
        };
        let plan =
            TierPlan::new_joint_with_kv_tiers(&inputs, None, JointTieredMode::Legacy, kv_tiers)?;
        if let Some(ledger) = ledger {
            plan.validate_against_resource_ledger(ledger)?;
        }
        Ok(plan)
    }

    pub(crate) fn plan_at(&self, positions: u64, format: KvFormat) -> Result<TierPlan, EngError> {
        self.plan_at_with(positions, format, KvTierSpec::vram_only(), None)
    }

    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "tier-aware ContextBudget planning against ResourceLedger (Slice R3.4)"
        )
    )]
    pub(crate) fn plan_at_with_ledger(
        &self,
        positions: u64,
        format: KvFormat,
        ledger: &super::ResourceLedger,
        vram_kv_cap_bytes: Option<u64>,
        allow_host_kv: bool,
        allow_nvme_kv: bool,
    ) -> Result<TierPlan, EngError> {
        let kv_tiers = TierPlan::kv_tier_spec_from_ledger(
            ledger,
            vram_kv_cap_bytes,
            allow_host_kv,
            allow_nvme_kv,
        );
        self.plan_at_with(positions, format, kv_tiers, Some(ledger))
    }

    fn meets(&self, positions: u64, format: KvFormat, min_slots: usize) -> bool {
        self.meets_with(positions, format, min_slots, KvTierSpec::vram_only(), None)
    }

    fn meets_with(
        &self,
        positions: u64,
        format: KvFormat,
        min_slots: usize,
        kv_tiers: KvTierSpec,
        ledger: Option<&super::ResourceLedger>,
    ) -> bool {
        self.plan_at_with(positions, format, kv_tiers, ledger)
            .is_ok_and(|plan| plan.slots_per_layer() >= min_slots)
    }

    pub(crate) fn largest_context(
        &self,
        format: KvFormat,
        min_slots: usize,
        limit: u64,
    ) -> Option<u64> {
        self.largest_context_with(format, min_slots, limit, KvTierSpec::vram_only(), None)
    }

    pub(crate) fn largest_context_with(
        &self,
        format: KvFormat,
        min_slots: usize,
        limit: u64,
        kv_tiers: KvTierSpec,
        ledger: Option<&super::ResourceLedger>,
    ) -> Option<u64> {
        let top = u32::try_from(limit / CONTEXT_GRANULE * CONTEXT_GRANULE).ok()?;
        if top < CONTEXT_SEARCH_STEP {
            return None;
        }
        crate::family::card_fit::longest_where(top, &|positions: u32| {
            self.meets_with(u64::from(positions), format, min_slots, kv_tiers, ledger)
        })
        .map(u64::from)
    }

    pub(crate) fn resolve_with(
        &self,
        requested: u64,
        format: KvFormat,
        min_slots: usize,
        kv_tiers: KvTierSpec,
        ledger: Option<&super::ResourceLedger>,
    ) -> Result<ContextPlan, EngError> {
        if !format.has_kernels() {
            return Err(refuse_context(
                self.label,
                format!("{format:?} K/V has no attention kernel yet; plan it with plan_at"),
            ));
        }
        let shortfall = |detail: String| {
            let longest =
                match self.largest_context_with(format, min_slots, requested, kv_tiers, ledger) {
                    Some(positions) => {
                        format!("the longest context with {min_slots} slots is {positions}")
                    }
                    None => format!("no context keeps {min_slots} slots"),
                };
            refuse_context(
                self.label,
                format!("{requested} positions {detail}; {longest}"),
            )
        };
        let plan = self
            .plan_at_with(requested, format, kv_tiers, ledger)
            .map_err(|error| shortfall(format!("are refused ({})", error.describe())))?;
        if plan.slots_per_layer() < min_slots {
            return Err(shortfall(format!(
                "leave {} slots per layer",
                plan.slots_per_layer()
            )));
        }
        Ok(ContextPlan {
            positions: requested,
            format,
            index_format: self.index_format,
            plan,
        })
    }

    pub(crate) fn resolve(
        &self,
        requested: u64,
        format: KvFormat,
        min_slots: usize,
    ) -> Result<ContextPlan, EngError> {
        self.resolve_with(requested, format, min_slots, KvTierSpec::vram_only(), None)
    }

    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "tier-aware ContextBudget resolution against ResourceLedger (Slice R3.4)"
        )
    )]
    #[allow(
        clippy::too_many_arguments,
        reason = "mirrors StreamedMoeLoadPlan/TierPlan explicit ledger tier flags"
    )]
    pub(crate) fn resolve_with_ledger(
        &self,
        requested: u64,
        format: KvFormat,
        min_slots: usize,
        ledger: &super::ResourceLedger,
        vram_kv_cap_bytes: Option<u64>,
        allow_host_kv: bool,
        allow_nvme_kv: bool,
    ) -> Result<ContextPlan, EngError> {
        let kv_tiers = TierPlan::kv_tier_spec_from_ledger(
            ledger,
            vram_kv_cap_bytes,
            allow_host_kv,
            allow_nvme_kv,
        );
        self.resolve_with(requested, format, min_slots, kv_tiers, Some(ledger))
    }

    pub(crate) fn curve(
        &self,
        format: KvFormat,
        contexts: &[u64],
    ) -> Vec<(u64, Result<TierPlan, EngError>)> {
        contexts
            .iter()
            .map(|&positions| (positions, self.plan_at(positions, format)))
            .collect()
    }
}

// ---- Streamed MoE Load Plan & PlanRows -------------------------------------

/// Model-agnostic load planner joining trunk/recurrent/embedding/aux-table sizes with
/// [`ContextBudget`].
#[derive(Debug, Clone, Copy)]
pub(crate) struct StreamedMoeLoadPlan {
    pub(crate) label: &'static str,
    pub(crate) shape: TierShape,
    pub(crate) trunk_bytes: u64,
    pub(crate) embedding_bytes: u64,
    pub(crate) delta_state_bytes: u64,
    pub(crate) ngram_bytes: u64,
    budget: ContextBudget,
}

impl StreamedMoeLoadPlan {
    pub(crate) fn from_geometry(
        (label, budget_label): (&'static str, &'static str),
        shape: TierShape,
        geometry: KvGeometry,
        (trunk_bytes, embedding_bytes, delta_state_bytes, ngram_bytes): (u64, u64, u64, u64),
        mut card: TierInputs,
    ) -> Result<Self, EngError> {
        card.shape = shape;
        card.vram.non_expert = trunk_bytes.checked_add(delta_state_bytes).ok_or_else(|| {
            EngError::MemoryPlan(format!("{label} plan: the trunk and state bytes overflow"))
        })?;
        card.kv = KvPlan {
            positions: 1,
            bytes_per_position: 1,
        };
        Ok(Self {
            label,
            shape,
            trunk_bytes,
            embedding_bytes,
            delta_state_bytes,
            ngram_bytes,
            budget: ContextBudget::new_labeled(budget_label, card, geometry),
        })
    }

    pub(crate) fn with_index_format(
        mut self,
        index_format: crate::family::step::layout::QsaIndexFormat,
    ) -> Self {
        self.budget = self.budget.with_index_format(index_format);
        self
    }

    pub(crate) fn budget(&self) -> &ContextBudget {
        &self.budget
    }

    pub(crate) fn at_context_with(
        &self,
        requested: u64,
        format: KvFormat,
        min_slots: usize,
        kv_tiers: KvTierSpec,
        ledger: Option<&super::ResourceLedger>,
    ) -> Result<LoadPlan, EngError> {
        let context = self
            .budget
            .resolve_with(requested, format, min_slots, kv_tiers, ledger)?;
        let kv_bytes = requested
            .checked_mul(self.budget.geometry().position_bytes_with_index_format(
                self.budget.label,
                format,
                self.budget.index_format(),
            )?)
            .ok_or_else(|| {
                EngError::MemoryPlan(format!("{} plan: the K/V bytes overflow", self.label))
            })?;
        Ok(LoadPlan {
            label: self.label,
            context,
            trunk_bytes: self.trunk_bytes,
            embedding_bytes: self.embedding_bytes,
            ngram_bytes: self.ngram_bytes,
            kv_bytes,
        })
    }

    pub(crate) fn at_context(
        &self,
        requested: u64,
        format: KvFormat,
        min_slots: usize,
    ) -> Result<LoadPlan, EngError> {
        self.at_context_with(requested, format, min_slots, KvTierSpec::vram_only(), None)
    }

    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "tier-aware StreamedMoeLoadPlan resolution against ResourceLedger (Slice R3.4)"
        )
    )]
    #[allow(
        clippy::too_many_arguments,
        reason = "mirrors ContextBudget/TierPlan explicit ledger tier flags"
    )]
    pub(crate) fn at_context_with_ledger(
        &self,
        requested: u64,
        format: KvFormat,
        min_slots: usize,
        ledger: &super::ResourceLedger,
        vram_kv_cap_bytes: Option<u64>,
        allow_host_kv: bool,
        allow_nvme_kv: bool,
    ) -> Result<LoadPlan, EngError> {
        let kv_tiers = TierPlan::kv_tier_spec_from_ledger(
            ledger,
            vram_kv_cap_bytes,
            allow_host_kv,
            allow_nvme_kv,
        );
        self.at_context_with(requested, format, min_slots, kv_tiers, Some(ledger))
    }

    #[cfg_attr(
        not(any(test, all(feature = "native-cuda", target_os = "linux"))),
        allow(
            dead_code,
            reason = "Linux CUDA Flash-Next startup validation against ResourceLedger (Slice R3.4)"
        )
    )]
    pub(crate) fn at_context_with_facts(
        &self,
        requested: u64,
        format: KvFormat,
        min_slots: usize,
        facts: &super::Facts,
    ) -> Result<LoadPlan, EngError> {
        let ledger = super::ResourceLedger::from_host_facts(
            &facts.host,
            facts.card_total(),
            facts.card_free(),
            0,
        );
        self.at_context_with(
            requested,
            format,
            min_slots,
            KvTierSpec::vram_only(),
            Some(&ledger),
        )
    }
}

/// Settled load plan with [`PlanRows`] decision table and log formatting.
#[derive(Debug, Clone, Copy)]
pub(crate) struct LoadPlan {
    pub(crate) label: &'static str,
    pub(crate) context: ContextPlan,
    pub(crate) trunk_bytes: u64,
    pub(crate) embedding_bytes: u64,
    pub(crate) ngram_bytes: u64,
    pub(crate) kv_bytes: u64,
}

impl PlanRows for LoadPlan {
    fn plan_rows(&self) -> Vec<PlanDecision> {
        let plan = &self.context.plan;
        let row = |name: &str, chosen: String, fixed_at: PlanFixity| PlanDecision {
            name: name.to_string(),
            chosen,
            alternatives: Vec::new(),
            fixed_at,
            ..Default::default()
        };
        vec![
            row(
                "context",
                format!("{} positions", self.context.positions),
                PlanFixity::Start,
            ),
            row(
                "K/V",
                match self.context.index_format {
                    crate::family::step::layout::QsaIndexFormat::F32 => format!(
                        "{:?} {:.2} GiB",
                        self.context.format,
                        self.kv_bytes as f64 / GIB_F64
                    ),
                    crate::family::step::layout::QsaIndexFormat::Int8G32 => format!(
                        "{:?} (idx Int8G32) {:.2} GiB",
                        self.context.format,
                        self.kv_bytes as f64 / GIB_F64
                    ),
                },
                PlanFixity::Start,
            ),
            row(
                "trunk",
                format!("{:.2} GiB on the device", self.trunk_bytes as f64 / GIB_F64),
                PlanFixity::Load,
            ),
            row(
                "expert placement",
                format!(
                    "{} of {} experts per layer in VRAM ({:.2} GiB), {:.2} GiB pinned in host RAM",
                    plan.slots_per_layer(),
                    plan.shape().experts,
                    plan.bank_bytes() as f64 / GIB_F64,
                    plan.cold_bytes() as f64 / GIB_F64
                ),
                PlanFixity::Load,
            ),
            row(
                "embedding",
                format!("{:.2} GiB host", self.embedding_bytes as f64 / GIB_F64),
                PlanFixity::Load,
            ),
            row(
                "n-gram table",
                format!("{:.2} GiB local NVMe", self.ngram_bytes as f64 / GIB_F64),
                PlanFixity::Load,
            ),
        ]
    }
}

impl fmt::Display for LoadPlan {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: ", self.label)?;
        let mut first = true;
        for row in self.plan_rows() {
            if !first {
                write!(f, "; ")?;
            }
            first = false;
            write!(f, "{} {}", row.name, row.chosen)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod host_tests {
    use super::*;

    #[test]
    fn expert_placement_uses_final_slots_and_the_serving_backing_store() {
        let memory = HostMemory::with_floor(GIB, GIB, 0);
        let terms = HostTerms {
            engine_heap: 0,
            margin: 0,
            ..HostTerms::DEFAULT
        };
        let partial = BankGeometry::new(2, 8, 2, 3, 16).unwrap();
        let full = BankGeometry {
            slots: 8,
            ..partial
        };
        let measured_disk_bytes = Some(192);

        let inclusive = HostPinPlan::new(&partial, HostMode::Inclusive, &memory, &terms).unwrap();
        let report =
            inclusive.expert_placement(&partial, TierChoice::Inclusive, measured_disk_bytes);
        assert_eq!(report.mode, ExpertPlacementMode::HostStreamed);
        assert_eq!(report.vram_bytes, Some(96));
        assert_eq!(report.ram_bytes, Some(256));
        assert_eq!(report.disk_bytes, None);
        assert_eq!(report.slots_per_layer, Some(3));

        let exclusive = HostPinPlan::new(&partial, HostMode::Exclusive, &memory, &terms).unwrap();
        let report =
            exclusive.expert_placement(&partial, TierChoice::Exclusive { spare_places: 1 }, None);
        assert_eq!(report.mode, ExpertPlacementMode::HostStreamed);
        assert_eq!(report.ram_bytes, Some(192));

        let disk = HostPinPlan::new_disk(&partial, &memory, &terms, 4096).unwrap();
        let report = disk.expert_placement(&partial, TierChoice::Disk, measured_disk_bytes);
        assert_eq!(report.mode, ExpertPlacementMode::DiskStreamed);
        assert_eq!(report.ram_bytes, Some(0));
        assert_eq!(report.disk_bytes, measured_disk_bytes);
        assert_eq!(
            serde_json::to_value(report).unwrap(),
            serde_json::json!({"mode": "disk_streamed", "vram_bytes": 96, "ram_bytes": 0,
                               "disk_bytes": 192, "slots_per_layer": 3})
        );
        let resident = disk.expert_placement(&full, TierChoice::Disk, measured_disk_bytes);
        assert_eq!(resident.mode, ExpertPlacementMode::Resident);
        assert_eq!(resident.vram_bytes, Some(256));
        assert_eq!(resident.disk_bytes, None);
        assert!(
            serde_json::to_value(resident)
                .unwrap()
                .get("disk_bytes")
                .is_none()
        );
    }

    #[test]
    fn context_budget_int8g32_index_format_credits_282_mib_at_256k() {
        use crate::family::step::layout::QsaIndexFormat;
        let g = KvGeometry {
            cached_layers: 12,
            heads_kv: 2,
            head_dim: 256,
            idx_dim: 128,
            ratio: 4,
        };
        let f32_pos = g
            .position_bytes_with_index_format("test", KvFormat::F16, QsaIndexFormat::F32)
            .unwrap();
        let q8_pos = g
            .position_bytes_with_index_format("test", KvFormat::F16, QsaIndexFormat::Int8G32)
            .unwrap();
        assert_eq!(f32_pos, 26_112);
        assert_eq!(q8_pos, 24_984);
        assert_eq!((f32_pos - q8_pos) * 262_144, 282 * 1024 * 1024);

        let shape = TierShape {
            layers: 48,
            experts: 512,
            top_k: 10,
            expert_bytes: 1_000_000,
        };
        let host = HostMemory::with_floor(64 << 30, 48 << 30, 0);
        let inputs = TierInputs::measured(
            shape,
            (6 << 30, 0),
            KvPlan {
                positions: 1,
                bytes_per_position: 1,
            },
            22 << 30,
            HostFrame::new(host, HostTerms::DEFAULT),
            16 << 20,
        );
        let plan_f32 = StreamedMoeLoadPlan::from_geometry(
            ("test", "test"),
            shape,
            g,
            (6 << 30, 0, 0, 0),
            inputs,
        )
        .unwrap()
        .with_index_format(QsaIndexFormat::F32);
        let plan_q8 = StreamedMoeLoadPlan::from_geometry(
            ("test", "test"),
            shape,
            g,
            (6 << 30, 0, 0, 0),
            inputs,
        )
        .unwrap()
        .with_index_format(QsaIndexFormat::Int8G32);
        let load_f32 = plan_f32.at_context(262_144, KvFormat::F16, 11).unwrap();
        let load_q8 = plan_q8.at_context(262_144, KvFormat::F16, 11).unwrap();
        assert_eq!(load_f32.context.index_format, QsaIndexFormat::F32);
        assert_eq!(load_q8.context.index_format, QsaIndexFormat::Int8G32);
        assert_eq!(load_f32.kv_bytes - load_q8.kv_bytes, 282 * 1024 * 1024);
        assert!(
            load_q8.context.plan.slots_per_layer() > load_f32.context.plan.slots_per_layer(),
            "282 MiB saved at 256K must unlock extra expert slots in TierPlan"
        );
    }

    #[test]
    fn tier_plan_layer_capacities_conserve_bytes_and_refuse_over_budget() {
        let shape = TierShape {
            layers: 4,
            experts: 64,
            top_k: 4,
            expert_bytes: 2_000_000,
        };
        let host = HostMemory::with_floor(64 << 30, 48 << 30, 0);
        let inputs = TierInputs::measured(
            shape,
            (1 << 30, 0),
            KvPlan {
                positions: 1,
                bytes_per_position: 1,
            },
            4 << 30,
            HostFrame::new(host, HostTerms::DEFAULT),
            16 << 20,
        );
        let tier = TierPlan::new(&inputs).expect("tier plan");
        let record_bytes = vec![1_971_200u64, 2_176_000, 2_176_000, 2_662_400];
        let step = 4;
        let min_slots = 8;
        let max_slots = 64;
        let grid_len = (max_slots - min_slots) / step + 1;
        let curves = LayerResponseCurves {
            experts: 64,
            step,
            min_slots,
            max_slots,
            record_bytes: record_bytes.clone(),
            exposed_us: (0..4)
                .map(|l| {
                    (0..grid_len)
                        .map(|i| {
                            let c = min_slots + i * step;
                            let knee = if l == 0 || l == 3 { 52.0 } else { 20.0 };
                            ((knee - c as f64).max(0.0)).powi(2)
                        })
                        .collect()
                })
                .collect(),
        };
        let (plan, geom) = tier
            .plan_layer_capacities(&curves, 0.25)
            .expect("heterogeneous plan");
        assert!(geom.total_device_bytes().unwrap() <= tier.bank_bytes());
        assert_eq!(geom.layers(), 4);
        assert!(geom.slots_for_layer(0).unwrap() > geom.slots_for_layer(1).unwrap());

        // Negative control: explicitly refuse any plan exceeding TierPlan::bank_bytes().
        let mut over = plan.clone();
        over.layer_slots = vec![64; 4];
        let huge_rb = vec![tier.bank_bytes(); 4];
        assert!(tier.validate_layer_capacities(&over, &huge_rb).is_err());

        // Hot-set builder respects per-layer heterogeneous slot counts.
        let counts = vec![vec![1u64; 64]; 4];
        let hot = tier
            .hot_set_for_layers(&geom.layer_slots, &counts)
            .expect("hot set");
        for l in 0..4 {
            let resident = hot.table.rows[l].iter().filter(|&&s| s >= 0).count();
            assert_eq!(resident, geom.layer_slots[l]);
        }
    }

    #[test]
    fn tier_plan_tiered_kv_deducts_host_kv_and_validates_discrete_and_unified_ledgers() {
        use crate::family::mem::{
            PhysicalMemoryDomain, ResourceCategory, ResourceLedger, ResourceOwnerKind,
        };
        use std::sync::Arc;

        let shape = TierShape {
            layers: 4,
            experts: 64,
            top_k: 4,
            expert_bytes: 64 * MIB,
        };
        // 512K context @ 16 KiB/pos = 8 GiB total KV; 8 GiB usable VRAM cannot fit 8 GiB dense KV
        // alongside 2 GiB trunk/state/reserve + minimum expert bank.
        let kv = KvPlan {
            positions: 524_288,
            bytes_per_position: 16 * 1024,
        };
        let inputs = TierInputs {
            shape,
            vram: VramBudget {
                usable: 8 * GIB,
                non_expert: 2 * GIB,
                state: 64 * MIB,
                arena: 256 * MIB,
                desktop_reserve: 512 * MIB,
            },
            kv,
            host: HostFrame::with_default_terms(HostMemory::from_pair(64 * GIB, 32 * GIB)),
            ring_backing_bytes: 256 * MIB,
        };

        // Default VRAM-only planning refuses 8 GiB KV on an 8 GiB card.
        assert!(TierPlan::new(&inputs).is_err());

        // Tier-aware planning with a 1 GiB VRAM KV cap, 4 GiB host RAM KV, and 8 GiB NVMe KV
        // admits the full 512K context while keeping 16 VRAM slots (4 GiB) for hot experts and
        // 48 cold experts (12 GiB) in Host RAM.
        let discrete = Arc::new(ResourceLedger::discrete(8 * GIB, 24 * GIB));
        discrete.set_local_nvme_capacity(Some(16 * GIB));
        let spec = TierPlan::kv_tier_spec_from_ledger(&discrete, Some(GIB), true, true);
        assert_eq!(spec.host_kv_allowed, 24 * GIB);
        assert_eq!(spec.nvme_kv_allowed, 16 * GIB);

        let bounded_spec = KvTierSpec {
            vram_kv_cap_bytes: Some(GIB),
            host_kv_allowed: 4 * GIB,
            nvme_kv_allowed: 8 * GIB,
        };
        let plan =
            TierPlan::new_joint_with_kv_tiers(&inputs, None, JointTieredMode::Legacy, bounded_spec)
                .expect("tier-aware plan must admit 512K across VRAM+Host+NVMe");
        let kvp = plan.kv_placement();
        assert_eq!(kvp.total_positions(), kv.positions);
        assert_eq!(plan.kv_vram_positions(), kvp.vram_positions);
        assert_eq!(plan.kv_host_positions(), kvp.host_positions);
        assert_eq!(plan.kv_nvme_positions(), kvp.nvme_positions);
        assert_eq!(plan.vram_plan().kv_vram_positions, kvp.vram_positions);
        assert_eq!(plan.vram_plan().kv_host_positions, kvp.host_positions);
        assert_eq!(
            plan.kv_vram_positions() + plan.kv_host_positions() + plan.kv_nvme_positions(),
            kv.positions
        );
        assert_eq!(kvp.vram_bytes, GIB);
        assert_eq!(kvp.host_bytes, 4 * GIB);
        assert_eq!(kvp.nvme_bytes, 3 * GIB);
        assert_eq!(plan.slots_per_layer(), 16);
        assert_eq!(plan.bank_bytes(), 4 * GIB);
        assert_eq!(plan.cold_bytes(), 12 * GIB);
        plan.validate_against_resource_ledger(&discrete)
            .expect("fits discrete ledger");

        // Concurrent peer commitment on LocalNvme that shrinks NVMe headroom below 3 GiB causes
        // fail-closed refusal.
        let kv_owner = discrete.register_owner(ResourceOwnerKind::SessionPark, "peer_nvme_kv");
        let nvme_peer = discrete
            .try_reserve(
                kv_owner,
                PhysicalMemoryDomain::LocalNvme,
                ResourceCategory::GlobalKv,
                14 * GIB,
            )
            .expect("peer nvme reserve");
        assert!(plan.validate_against_resource_ledger(&discrete).is_err());
        drop(nvme_peer);

        // Boundary checks for top_k validation (`top_k == 0`, `top_k > experts`, `top_k == experts`).
        let top_k_zero = TierInputs {
            shape: TierShape { top_k: 0, ..shape },
            ..inputs
        };
        let err_zero = TierPlan::new_joint_with_kv_tiers(
            &top_k_zero,
            None,
            JointTieredMode::Legacy,
            bounded_spec,
        )
        .expect_err("top_k == 0 must be refused");
        assert!(format!("{err_zero:?}").contains("top_k 0 is outside 1..=64"));
        let top_k_over = TierInputs {
            shape: TierShape { top_k: 65, ..shape },
            ..inputs
        };
        let err_over = TierPlan::new_joint_with_kv_tiers(
            &top_k_over,
            None,
            JointTieredMode::Legacy,
            bounded_spec,
        )
        .expect_err("top_k > experts must be refused");
        assert!(format!("{err_over:?}").contains("top_k 65 is outside 1..=64"));
        let top_k_exact = TierInputs {
            shape: TierShape { top_k: 64, ..shape },
            vram: VramBudget {
                usable: 24 * GIB,
                ..inputs.vram
            },
            ..inputs
        };
        TierPlan::new_joint_with_kv_tiers(
            &top_k_exact,
            None,
            JointTieredMode::Legacy,
            bounded_spec,
        )
        .expect("top_k == experts must be accepted");

        // Joint Host RAM conservation: with total=32 GiB (os_floor=8 GiB) and HostTerms::DEFAULT
        // (engine_heap=3 GiB, margin=2 GiB, slot/ngram overhead ~212 MiB), 27 GiB available fits
        // 12 GiB cold experts (+1 spare 64 MiB slot = ~25.27 GiB total) when host KV is 0, but
        // CANNOT fit an extra 4 GiB host KV (~29.27 GiB total) without a disk ring.
        let no_host_kv_spec = KvTierSpec {
            vram_kv_cap_bytes: Some(GIB),
            host_kv_allowed: 0,
            nvme_kv_allowed: 8 * GIB,
        };
        let tight_host = TierInputs {
            host: HostFrame::with_default_terms(HostMemory::from_pair(32 * GIB, 27 * GIB)),
            ring_backing_bytes: 0,
            ..inputs
        };
        let fit_no_host_kv = TierPlan::new_joint_with_kv_tiers(
            &tight_host,
            None,
            JointTieredMode::Legacy,
            no_host_kv_spec,
        )
        .expect("27 GiB available fits 12 GiB cold experts when host KV is 0");
        assert_eq!(fit_no_host_kv.kv_placement().host_bytes, 0);
        let host_kv_err = TierPlan::new_joint_with_kv_tiers(
            &tight_host,
            None,
            JointTieredMode::Legacy,
            bounded_spec,
        )
        .expect_err("host KV + pinned experts must not double-count Host RAM");
        let host_kv_msg = format!("{host_kv_err:?}");
        assert!(
            host_kv_msg.contains("48 experts outside the 16 slots"),
            "unexpected outside-expert refusal text: {host_kv_msg}"
        );
        assert!(
            host_kv_msg.contains("alongside 4294967296 host-KV bytes"),
            "unexpected host-KV refusal note: {host_kv_msg}"
        );
        let no_host_kv_refuse = TierInputs {
            host: HostFrame::with_default_terms(HostMemory::from_pair(32 * GIB, 20 * GIB)),
            ring_backing_bytes: 0,
            ..inputs
        };
        let no_kv_err = TierPlan::new_joint_with_kv_tiers(
            &no_host_kv_refuse,
            None,
            JointTieredMode::Legacy,
            no_host_kv_spec,
        )
        .expect_err("20 GiB available refuses 12 GiB cold experts even without host KV");
        let no_kv_msg = format!("{no_kv_err:?}");
        assert!(
            no_kv_msg.contains("48 experts outside the 16 slots"),
            "unexpected outside-expert refusal text: {no_kv_msg}"
        );
        assert!(
            !no_kv_msg.contains("host-KV bytes"),
            "host-KV note must be omitted when host_bytes == 0: {no_kv_msg}"
        );

        // Discrete VRAM and Host RAM refusal symmetry.
        let tight_vram_discrete = ResourceLedger::discrete(4 * GIB, 32 * GIB);
        tight_vram_discrete.set_local_nvme_capacity(Some(16 * GIB));
        assert!(
            plan.validate_against_resource_ledger(&tight_vram_discrete)
                .is_err(),
            "discrete ledger with 4 GiB VRAM headroom must refuse 5 GiB VRAM plan"
        );
        let tight_host_discrete = ResourceLedger::discrete(12 * GIB, 12 * GIB);
        tight_host_discrete.set_local_nvme_capacity(Some(16 * GIB));
        assert!(
            plan.validate_against_resource_ledger(&tight_host_discrete)
                .is_err(),
            "discrete ledger with 12 GiB Host RAM headroom must refuse 16 GiB Host plan"
        );

        // Unified memory validation checks BOTH the accelerator working-set ceiling
        // (`DiscreteDevice` headroom vs `vram_need = 5 GiB`) AND the combined pool
        // (`vram_need + host_need = 21 GiB` vs `UnifiedMemory` headroom, zero double-counting).
        let capped_uma_refuse = ResourceLedger::unified(32 * GIB, Some(4 * GIB));
        capped_uma_refuse.set_local_nvme_capacity(Some(16 * GIB));
        let err = plan
            .validate_against_resource_ledger(&capped_uma_refuse)
            .expect_err("capped UMA 4 GiB working-set ceiling must refuse 5 GiB VRAM plan");
        assert!(
            format!("{err:?}").contains("working-set headroom"),
            "unexpected capped UMA error: {err:?}"
        );
        let capped_uma_admit = ResourceLedger::unified(32 * GIB, Some(5 * GIB));
        capped_uma_admit.set_local_nvme_capacity(Some(16 * GIB));
        plan.validate_against_resource_ledger(&capped_uma_admit)
            .expect("capped UMA 5 GiB working-set ceiling admits exact 5 GiB VRAM plan");

        let small_unified = ResourceLedger::unified(18 * GIB, Some(18 * GIB));
        small_unified.set_local_nvme_capacity(Some(16 * GIB));
        assert!(
            plan.validate_against_resource_ledger(&small_unified)
                .is_err()
        );
        let ample_unified = ResourceLedger::unified(32 * GIB, Some(28 * GIB));
        ample_unified.set_local_nvme_capacity(Some(16 * GIB));
        plan.validate_against_resource_ledger(&ample_unified)
            .expect("fits unified ledger without double-counting");
    }

    #[test]
    fn context_budget_and_streamed_load_plan_honor_discrete_and_unified_ledgers() {
        use crate::family::mem::{
            Facts, HostFacts, PhysicalMemoryDomain, ResourceLedger, ResourceOwnerKind,
        };

        let shape = TierShape {
            layers: 4,
            experts: 64,
            top_k: 4,
            expert_bytes: 64 * MIB,
        };
        let geom = KvGeometry {
            cached_layers: 4,
            heads_kv: 2,
            head_dim: 512,
            idx_dim: 0,
            ratio: 4,
        };
        assert_eq!(geom.position_bytes(KvFormat::F16).unwrap(), 16 * 1024);

        let inputs = TierInputs {
            shape,
            vram: VramBudget {
                usable: 8 * GIB,
                non_expert: 2 * GIB,
                state: 64 * MIB,
                arena: 256 * MIB,
                desktop_reserve: 512 * MIB,
            },
            kv: KvPlan {
                positions: 1,
                bytes_per_position: 1,
            },
            host: HostFrame::with_default_terms(HostMemory::from_pair(64 * GIB, 48 * GIB)),
            ring_backing_bytes: 256 * MIB,
        };
        let budget = ContextBudget::new_labeled("joint-test", inputs, geom);
        let load_planner = StreamedMoeLoadPlan::from_geometry(
            ("joint-test", "joint-test"),
            shape,
            geom,
            (2 * GIB, 0, 0, 0),
            inputs,
        )
        .unwrap();

        let discrete = std::sync::Arc::new(ResourceLedger::discrete(8 * GIB, 24 * GIB));
        discrete.set_local_nvme_capacity(Some(16 * GIB));

        // 1. With 24 GiB Host RAM headroom, 7 GiB host_kv + 12 GiB cold_host = 19 GiB <= 24 GiB
        //    admits and validates cleanly via `StreamedMoeLoadPlan::at_context_with_ledger`.
        let load_host = load_planner
            .at_context_with_ledger(524_288, KvFormat::F16, 16, &discrete, Some(GIB), true, true)
            .expect("24 GiB Host RAM admits 7 GiB host KV + 12 GiB cold experts");
        assert_eq!(load_host.context.plan.kv_vram_positions(), 65_536);
        assert_eq!(load_host.context.plan.kv_host_positions(), 458_752);
        assert_eq!(load_host.context.plan.kv_nvme_positions(), 0);
        assert_eq!(load_host.context.plan.slots_per_layer(), 16);
        assert_eq!(load_host.context.plan.cold_bytes(), 12 * GIB);
        assert_eq!(load_host.kv_bytes, 524_288 * 16 * 1024);

        // 2. Peer reserving 8 GiB Host RAM leaves 16 GiB < 7 GiB host_kv + 12 GiB cold_host
        //    (19 GiB), so `validate_against_resource_ledger` fails closed instead of overcommitting.
        let host_owner = discrete.register_owner(ResourceOwnerKind::SessionPark, "peer_host");
        let peer_host = discrete
            .try_reserve(
                host_owner,
                PhysicalMemoryDomain::HostRam,
                crate::family::mem::ResourceCategory::GlobalKv,
                8 * GIB,
            )
            .expect("peer host reserve");
        assert!(
            budget
                .plan_at_with_ledger(524_288, KvFormat::F16, &discrete, Some(GIB), true, true)
                .is_err()
        );
        drop(peer_host);

        // 3. When all experts fit in VRAM (`cold_host == 0`), a 4 GiB Host RAM + 16 GiB LocalNvme
        //    ledger automatically places 1 GiB in VRAM, 4 GiB in Host RAM, and spills the remaining
        //    3 GiB (196,608 positions) to LocalNvme, and refuses if peer NVMe shrinks headroom < 3 GiB.
        let resident_shape = TierShape {
            layers: 4,
            experts: 16,
            top_k: 4,
            expert_bytes: 64 * MIB,
        };
        let resident_budget = ContextBudget::new_labeled(
            "joint-3tier",
            TierInputs {
                shape: resident_shape,
                ..inputs
            },
            geom,
        );
        let three_tier = std::sync::Arc::new(ResourceLedger::discrete(8 * GIB, 4 * GIB));
        three_tier.set_local_nvme_capacity(Some(16 * GIB));
        let plan_3tier = resident_budget
            .plan_at_with_ledger(524_288, KvFormat::F16, &three_tier, Some(GIB), true, true)
            .expect("3-tier ledger admits 1 GiB VRAM + 4 GiB Host + 3 GiB NVMe");
        assert_eq!(plan_3tier.kv_vram_positions(), 65_536);
        assert_eq!(plan_3tier.kv_host_positions(), 262_144);
        assert_eq!(plan_3tier.kv_nvme_positions(), 196_608);

        let peer_owner = three_tier.register_owner(ResourceOwnerKind::SessionPark, "peer_nvme");
        let peer_nvme = three_tier
            .try_reserve(
                peer_owner,
                PhysicalMemoryDomain::LocalNvme,
                crate::family::mem::ResourceCategory::GlobalKv,
                14 * GIB,
            )
            .expect("peer nvme reserve");
        assert!(
            resident_budget
                .resolve_with_ledger(
                    524_288,
                    KvFormat::F16,
                    16,
                    &three_tier,
                    Some(GIB),
                    true,
                    true,
                )
                .is_err()
        );
        drop(peer_nvme);

        // Unified memory honors both accelerator working-set ceiling and single combined pool.
        let tight_uma = ResourceLedger::unified(24 * GIB, Some(4 * GIB));
        tight_uma.set_local_nvme_capacity(Some(16 * GIB));
        assert!(
            budget
                .resolve_with_ledger(
                    524_288,
                    KvFormat::F16,
                    16,
                    &tight_uma,
                    Some(GIB),
                    true,
                    true
                )
                .is_err()
        );

        let fit_uma = ResourceLedger::unified(32 * GIB, Some(5 * GIB));
        fit_uma.set_local_nvme_capacity(Some(16 * GIB));
        let uma_spec_1g = TierPlan::kv_tier_spec_from_ledger(&fit_uma, Some(GIB), true, true);
        assert_eq!(uma_spec_1g.vram_kv_cap_bytes, Some(GIB));
        assert_eq!(uma_spec_1g.host_kv_allowed, 31 * GIB);
        let uma_spec_6g = TierPlan::kv_tier_spec_from_ledger(&fit_uma, Some(6 * GIB), true, true);
        assert_eq!(uma_spec_6g.vram_kv_cap_bytes, Some(5 * GIB));
        assert_eq!(uma_spec_6g.host_kv_allowed, 27 * GIB);
        let uma_load = load_planner
            .at_context_with_ledger(524_288, KvFormat::F16, 16, &fit_uma, Some(GIB), true, true)
            .expect("UMA working-set + pool admits 512K without double-counting");
        assert_eq!(uma_load.context.plan.slots_per_layer(), 16);
        assert_eq!(uma_load.context.plan.cold_bytes(), 12 * GIB);

        // Facts-backed validation passes when Host + Card snapshot fits and refuses tight card.
        let host = HostFacts::from_meminfo(
            "facts-check",
            &format!(
                "MemTotal: {} kB\nMemAvailable: {} kB\n",
                (64 * GIB) >> 10,
                (48 * GIB) >> 10
            ),
            None,
        )
        .unwrap();
        let small_load = StreamedMoeLoadPlan::from_geometry(
            ("facts-test", "facts-test"),
            TierShape {
                layers: 2,
                experts: 16,
                top_k: 4,
                expert_bytes: 32 * MIB,
            },
            geom,
            (GIB, 0, 0, 0),
            TierInputs::measured(
                TierShape {
                    layers: 2,
                    experts: 16,
                    top_k: 4,
                    expert_bytes: 32 * MIB,
                },
                (0, 0),
                KvPlan {
                    positions: 1,
                    bytes_per_position: 1,
                },
                4 * GIB,
                HostFrame::with_default_terms(HostMemory::of(&host)),
                256 * MIB,
            ),
        )
        .unwrap();
        let ok_facts = Facts::with_host(host.clone()).with_card(6 * GIB, 8 * GIB);
        small_load
            .at_context_with_facts(4096, KvFormat::F16, 4, &ok_facts)
            .expect("matching Facts admits");
        let shortfall_facts = Facts::with_host(host.clone()).with_card(2 * GIB, 8 * GIB);
        let shortfall_err = small_load
            .at_context_with_facts(131_072, KvFormat::F16, 4, &shortfall_facts)
            .expect_err("2 GiB card refuses 128K F16 context with shortfall guidance");
        assert!(
            matches!(shortfall_err, EngError::MemoryPlan(_))
                && shortfall_err
                    .describe()
                    .contains("the longest context with 4 slots is"),
            "unexpected shortfall error: {shortfall_err:?}"
        );
        let tight_facts = Facts::with_host(host).with_card(512 * MIB, 8 * GIB);
        assert!(
            small_load
                .at_context_with_facts(4096, KvFormat::F16, 4, &tight_facts)
                .is_err()
        );
    }
}

#[cfg(test)]
pub(crate) mod tests;

#[cfg(test)]
mod budget_tests;
