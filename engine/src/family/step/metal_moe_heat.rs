//! Shared Metal MoE cassette swap and opt-in routed-expert heat telemetry helpers.
//!
//! Model-agnostic helpers reused by [`super::metal_runner::MetalStepRunner`] and
//! [`super::metal_hybrid_step::MetalHybridStep`]. All telemetry stays off by default.
//! Set `FIFI_MOE_HEAT_TELEMETRY` to enable it.

use std::cell::{Cell, RefCell};
use std::collections::{HashMap, HashSet};

use super::cassette::{CassetteApplyOutcome, CassetteSelectOp, CassetteTargetMetadata};
use super::recipe::{Forward, Layer};
use crate::EngError;
use crate::family::mem::moe_heat::{
    MoeHeatConfig, MoeHeatCountsSnapshot, MoeHeatGeometry, MoeHeatTracker,
};
use crate::kernels::metal::{DeviceBuffer, DeviceRange, Frame, MetalContext, MetalWeights};

const I32_BYTES: usize = size_of::<i32>();

fn parse_blk_layer(stack_name: &str) -> Option<usize> {
    let rest = stack_name.strip_prefix("blk.")?;
    rest.split('.').next()?.parse::<usize>().ok()
}

pub(super) fn error_outcome(op: &CassetteSelectOp, err: EngError) -> CassetteApplyOutcome {
    let (active_after, generation_after) = op
        .registry
        .lock()
        .map(|r| (r.active_id().is_some() || r.is_dirty(), r.generation()))
        .unwrap_or((false, 0));
    CassetteApplyOutcome {
        result: Err(err),
        invalidated: false,
        active_after,
        generation_after,
    }
}

/// Applies a step-boundary MoE cassette selection to `weights` within live Metal headroom.
///
/// Callers must drain queued Metal commands before calling this helper.
pub(crate) fn apply_metal_weights_cassette(
    ctx: &MetalContext,
    weights: &mut MetalWeights,
    expert_count: usize,
    op: &CassetteSelectOp,
) -> CassetteApplyOutcome {
    let working_set = match ctx.recommended_max_working_set_size() {
        Ok(bytes) => bytes as u64,
        Err(err) => return error_outcome(op, err),
    };
    let copy_budget = if working_set == 0 {
        u64::MAX
    } else {
        let margin = crate::family::mem::DEVICE.admission_margin;
        working_set
            .saturating_sub(margin)
            .saturating_sub(ctx.live_bytes() as u64)
    };
    let target = CassetteTargetMetadata {
        arch: weights.header_arch().map(str::to_owned),
        expert_count: Some(expert_count),
        source_file_size: weights.single_shard_file_size(),
    };
    crate::kernels::metal::execute_metal_cassette_op(ctx, weights, target, copy_budget, op)
}

fn layer_heat_key(visit: usize, forward: &Forward) -> Option<(Vec<String>, Option<&str>)> {
    match forward {
        Forward::Routed(names) => Some((names.stacks.to_vec(), Some(names.stacks[0].as_str()))),
        Forward::RoutedUngated { stacks, .. } => Some((stacks.to_vec(), Some(stacks[0].as_str()))),
        Forward::RoutedUngatedLatent(names) => {
            Some((names.stacks.to_vec(), Some(names.stacks[0].as_str())))
        }
        Forward::StackedRouted => Some((vec![format!("__stacked_visit_{visit}")], None)),
        Forward::Dense(_) | Forward::DenseUngated { .. } | Forward::None => None,
    }
}

fn build_layer_map(first_stacks: &[Option<&str>]) -> Vec<usize> {
    let mut parsed = Vec::with_capacity(first_stacks.len());
    let mut seen = HashSet::with_capacity(first_stacks.len());
    for first in first_stacks {
        match first.and_then(parse_blk_layer) {
            Some(idx) if seen.insert(idx) => parsed.push(idx),
            _ => return (0..first_stacks.len()).collect(),
        }
    }
    parsed
}

/// Blit-backed routed-MoE heat collector for Metal step runners.
///
/// Each routed visit copies its `i32` expert IDs into a dedicated slot inside one shared staging
/// buffer without waiting on the GPU. Host harvesting reads the completed slots after
/// `frame.drain()`. Every enabled `FIFI_MOE_HEAT_TELEMETRY` mode currently uses blit-backed host
/// harvesting on Metal because GPU-resident counters are not implemented for Metal.
pub(crate) struct MetalMoeHeat {
    staging: DeviceBuffer,
    visit_to_slot: Vec<Option<(usize, usize)>>,
    layer_map: Vec<usize>,
    top_k: usize,
    max_rows: usize,
    slot_bytes: usize,
    pending: RefCell<Vec<(usize, usize)>>,
    pending_rows: Cell<usize>,
    ids_scratch: RefCell<Vec<i32>>,
    tracker: RefCell<MoeHeatTracker>,
}

impl MetalMoeHeat {
    /// Builds a tracker from `FIFI_MOE_HEAT_TELEMETRY` for recipe layers.
    pub(crate) fn from_env_for_layers(
        ctx: &MetalContext,
        layers: &[Layer],
        experts: usize,
        top_k: usize,
        max_rows: usize,
    ) -> Result<Option<Self>, EngError> {
        let Some(cfg) = MoeHeatConfig::from_env()? else {
            return Ok(None);
        };
        Self::from_layers_with_config(ctx, layers, experts, top_k, max_rows, cfg)
    }

    /// Builds a tracker with an explicit configuration for recipe layers.
    pub(crate) fn from_layers_with_config(
        ctx: &MetalContext,
        layers: &[Layer],
        experts: usize,
        top_k: usize,
        max_rows: usize,
        cfg: MoeHeatConfig,
    ) -> Result<Option<Self>, EngError> {
        let mut group_ids: HashMap<Vec<String>, usize> = HashMap::new();
        let mut first_stacks: Vec<Option<&str>> = Vec::new();
        let mut visit_to_slot: Vec<Option<(usize, usize)>> = Vec::with_capacity(layers.len());
        let mut slot_count = 0usize;
        for (visit, layer) in layers.iter().enumerate() {
            let Some((key, first_stack)) = layer_heat_key(visit, &layer.forward) else {
                visit_to_slot.push(None);
                continue;
            };
            let routed_idx = if let Some(&idx) = group_ids.get(&key) {
                idx
            } else {
                let idx = first_stacks.len();
                group_ids.insert(key, idx);
                first_stacks.push(first_stack);
                idx
            };
            visit_to_slot.push(Some((slot_count, routed_idx)));
            slot_count += 1;
        }
        if first_stacks.is_empty() || slot_count == 0 {
            return Ok(None);
        }
        let layer_map = build_layer_map(&first_stacks);
        Self::allocate(
            ctx,
            visit_to_slot,
            layer_map,
            slot_count,
            experts,
            top_k,
            max_rows,
            cfg,
        )
    }

    /// Builds a tracker from `FIFI_MOE_HEAT_TELEMETRY` for block-indexed runners.
    pub(crate) fn from_env_for_blocks(
        ctx: &MetalContext,
        block_to_routed: Vec<Option<usize>>,
        layer_map: Vec<usize>,
        experts: usize,
        top_k: usize,
        max_rows: usize,
    ) -> Result<Option<Self>, EngError> {
        let Some(cfg) = MoeHeatConfig::from_env()? else {
            return Ok(None);
        };
        Self::from_block_map_with_config(
            ctx,
            block_to_routed,
            layer_map,
            experts,
            top_k,
            max_rows,
            cfg,
        )
    }

    /// Builds a tracker with an explicit configuration for block-indexed runners.
    pub(crate) fn from_block_map_with_config(
        ctx: &MetalContext,
        block_to_routed: Vec<Option<usize>>,
        layer_map: Vec<usize>,
        experts: usize,
        top_k: usize,
        max_rows: usize,
        cfg: MoeHeatConfig,
    ) -> Result<Option<Self>, EngError> {
        if layer_map.is_empty() {
            return Ok(None);
        }
        let mut visit_to_slot = Vec::with_capacity(block_to_routed.len());
        let mut slot_count = 0usize;
        for entry in block_to_routed {
            match entry {
                Some(routed_idx) => {
                    if routed_idx >= layer_map.len() {
                        return Err(EngError::BadRequest(format!(
                            "metal_moe_heat: routed index {routed_idx} outside layer_map len {}",
                            layer_map.len()
                        )));
                    }
                    visit_to_slot.push(Some((slot_count, routed_idx)));
                    slot_count += 1;
                }
                None => visit_to_slot.push(None),
            }
        }
        if slot_count == 0 {
            return Ok(None);
        }
        Self::allocate(
            ctx,
            visit_to_slot,
            layer_map,
            slot_count,
            experts,
            top_k,
            max_rows,
            cfg,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn allocate(
        ctx: &MetalContext,
        visit_to_slot: Vec<Option<(usize, usize)>>,
        layer_map: Vec<usize>,
        slot_count: usize,
        experts: usize,
        top_k: usize,
        max_rows: usize,
        cfg: MoeHeatConfig,
    ) -> Result<Option<Self>, EngError> {
        let slot_bytes = max_rows
            .checked_mul(top_k)
            .and_then(|v| v.checked_mul(I32_BYTES))
            .filter(|&v| v > 0)
            .ok_or_else(|| {
                EngError::BadRequest("metal_moe_heat: invalid staging slot size".to_owned())
            })?;
        let total_bytes = slot_count.checked_mul(slot_bytes).ok_or_else(|| {
            EngError::BadRequest("metal_moe_heat: staging bytes overflow".to_owned())
        })?;
        let geom = MoeHeatGeometry::with_default_granule(layer_map.len(), experts, top_k, 1, 1)
            .with_routed_visits_per_token(slot_count.max(layer_map.len()));
        let tracker = MoeHeatTracker::new(geom, cfg)?;
        let staging = ctx.allocate(total_bytes)?;
        Ok(Some(Self {
            staging,
            visit_to_slot,
            layer_map,
            top_k,
            max_rows,
            slot_bytes,
            pending: RefCell::new(Vec::with_capacity(slot_count)),
            pending_rows: Cell::new(0),
            ids_scratch: RefCell::new(Vec::with_capacity(max_rows * top_k)),
            tracker: RefCell::new(tracker),
        }))
    }

    /// Clears pending blit records before encoding a new step walk.
    pub(crate) fn begin_step(&self) {
        self.pending.borrow_mut().clear();
        self.pending_rows.set(0);
    }

    /// Enqueues a non-blocking device copy of routed expert IDs into this visit's staging slot.
    pub(crate) fn record_visit(
        &self,
        frame: &mut Frame,
        visit: usize,
        n: usize,
        ids: DeviceRange<'_>,
    ) -> Result<(), EngError> {
        let Some(Some((slot_idx, routed_idx))) = self.visit_to_slot.get(visit).copied() else {
            return Ok(());
        };
        if n == 0 {
            return Ok(());
        }
        if n > self.max_rows {
            return Err(EngError::BadRequest(format!(
                "metal_moe_heat: row count {n} exceeds max_rows {}",
                self.max_rows
            )));
        }
        let bytes = n
            .checked_mul(self.top_k)
            .and_then(|v| v.checked_mul(I32_BYTES))
            .ok_or_else(|| {
                EngError::BadRequest("metal_moe_heat: id byte length overflow".to_owned())
            })?;
        if ids.bytes() != bytes {
            return Err(EngError::BadRequest(format!(
                "metal_moe_heat: expected {bytes} id bytes, got {}",
                ids.bytes()
            )));
        }
        let dst = self.staging.range(slot_idx * self.slot_bytes, bytes)?;
        frame.copy(&ids, &dst)?;
        self.pending.borrow_mut().push((slot_idx, routed_idx));
        self.pending_rows.set(n);
        Ok(())
    }

    /// Harvests staged expert IDs into the heat tracker after `frame.drain()` succeeds.
    pub(crate) fn harvest_step(&self, is_prefill: bool) -> Result<(), EngError> {
        let pending = std::mem::take(&mut *self.pending.borrow_mut());
        let n = self.pending_rows.replace(0);
        if pending.is_empty() || n == 0 {
            return Ok(());
        }
        let bytes = n
            .checked_mul(self.top_k)
            .and_then(|v| v.checked_mul(I32_BYTES))
            .ok_or_else(|| {
                EngError::BadRequest("metal_moe_heat: harvest size overflow".to_owned())
            })?;
        let mut ids = self.ids_scratch.borrow_mut();
        let mut tracker = self.tracker.borrow_mut();
        for (slot_idx, routed_idx) in pending {
            let raw = self.staging.read(slot_idx * self.slot_bytes, bytes)?;
            ids.clear();
            ids.extend(
                raw.as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| i32::from_le_bytes(*c)),
            );
            tracker.observe_layer(routed_idx, is_prefill, n, &ids);
        }
        tracker.on_step_end(is_prefill);
        Ok(())
    }

    /// Returns cumulative per-`(layer, expert)` hit histograms.
    pub(crate) fn counts_snapshot(&self) -> Option<MoeHeatCountsSnapshot> {
        let tracker = self.tracker.borrow();
        MoeHeatCountsSnapshot::from_slices(
            self.layer_map.clone(),
            tracker.experts_per_layer(),
            tracker.decode_counts(),
            tracker.prefill_counts(),
        )
        .ok()
    }
}

#[cfg(test)]
mod tests {
    use super::layer_heat_key;
    use crate::family::step::recipe::{Forward, LatentUngatedNames};

    #[test]
    fn layer_heat_key_covers_routed_ungated_latent_and_non_routed_arms() {
        let latent = Forward::RoutedUngatedLatent(Box::new(LatentUngatedNames {
            shortcut: None,
            router: "blk.1.ffn_gate_inp.weight".into(),
            bias: "blk.1.exp_probs_b.bias".into(),
            latent_down: "blk.1.ffn_down_latent.weight".into(),
            routed_norm: "blk.1.ffn_routed_norm.weight".into(),
            latent_up: "blk.1.ffn_up_latent.weight".into(),
            stacks: [
                "blk.1.ffn_up_exps.weight".into(),
                "blk.1.ffn_down_exps.weight".into(),
            ],
            shared: None,
            store_slot: 0,
        }));
        assert_eq!(
            layer_heat_key(1, &latent),
            Some((
                vec![
                    "blk.1.ffn_up_exps.weight".to_owned(),
                    "blk.1.ffn_down_exps.weight".to_owned(),
                ],
                Some("blk.1.ffn_up_exps.weight"),
            ))
        );
        let dense = Forward::DenseUngated {
            up: "blk.0.ffn_up.weight".into(),
            down: "blk.0.ffn_down.weight".into(),
            clamp: 1.0,
        };
        assert_eq!(layer_heat_key(0, &dense), None);
        assert_eq!(layer_heat_key(2, &Forward::None), None);
    }
}
