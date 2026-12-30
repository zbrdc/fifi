//! Retain frequently selected expert pairs in the admitted VRAM left after whole layers.
use super::{ExpertLayer, GgufCuda, bad, streaming::Matrix};
use crate::family::inkling::inkling2::switches::Switch;
use crate::{
    EngError,
    expert_tier::{CudaBankLease, ExpertId, PolicyMode, TieredConfig, policy::ExpertPolicy},
    family::inkling::inkling2::TextSpec,
    kernels::cuda::{CudaContext, DeviceBuffer, DeviceRange, PinnedUploader},
};

type Part = ([usize; 2], f32);
pub(super) type PreseedPending = Vec<(usize, [Part; 2])>;
struct Slot {
    expert: Option<u32>,
    ready: Option<[Part; 2]>,
}

pub(super) struct LayerCache {
    policy: ExpertPolicy,
    slots: Vec<Slot>,
    arena: DeviceBuffer,
    bytes: [usize; 2],
    hits: u64,
    demand: u64,
    visits: u64,
    profile: bool,
}

pub(super) struct CachePlan {
    layout: Vec<(u32, [usize; 2])>,
    n_routed_experts: usize,
    num_experts_per_tok: usize,
    expert_budget: u64,
}

impl LayerCache {
    fn new(
        ctx: &CudaContext,
        n_routed_experts: usize,
        num_experts_per_tok: usize,
        slots: usize,
        bytes: [usize; 2],
        profile: bool,
    ) -> Result<Self, EngError> {
        let cfg = TieredConfig {
            layers: 1,
            experts: n_routed_experts,
            top_k: num_experts_per_tok,
            bank_slots_per_layer: slots,
            mode: PolicyMode::Adaptive,
            swaps_per_token: 1.,
            decay: 0.97,
        };
        let policy =
            ExpertPolicy::new(&cfg, None).map_err(|e| bad(format!("GGUF expert cache: {e}")))?;
        Ok(Self {
            policy,
            slots: (0..slots)
                .map(|_| Slot {
                    expert: None,
                    ready: None,
                })
                .collect(),
            arena: ctx.allocate(slots * (bytes[0] + bytes[1]))?,
            bytes,
            hits: 0,
            demand: 0,
            visits: 0,
            profile,
        })
    }

    pub(super) fn observe(&mut self, route: &[ExpertId]) -> Result<(), EngError> {
        let ids = route.iter().map(|id| id.expert as u16).collect();
        self.policy.observe(&[ids]);
        for swap in self.policy.boundary() {
            let victim = swap.evict.map(u32::from);
            let slot = self
                .slots
                .iter_mut()
                .find(|slot| slot.expert == victim)
                .ok_or_else(|| bad("adaptive GGUF cache lost its victim"))?;
            slot.expert = Some(u32::from(swap.promote));
            slot.ready = None;
        }
        Ok(())
    }

    fn assigned(&self, expert: u32) -> Option<usize> {
        self.slots.iter().position(|s| s.expert == Some(expert))
    }

    pub(super) fn invalidate_expert(&mut self, expert: u32) {
        for slot in &mut self.slots {
            if slot.expert == Some(expert) {
                slot.ready = None;
            }
        }
    }

    pub(super) fn hit(&self, expert: u32) -> Option<usize> {
        self.assigned(expert)
            .filter(|&slot| self.slots[slot].ready.is_some())
    }

    /// Returns up to `limit` hot expert IDs in this layer ordered hottest first (from decayed
    /// [`ExpertPolicy`] scores, appending any currently ready slot experts not yet ranked).
    pub(super) fn hot_experts(&self, limit: usize) -> Vec<u32> {
        let mut out: Vec<u32> = self
            .policy
            .ranked_hot(0, limit)
            .into_iter()
            .map(u32::from)
            .collect();
        if out.len() < limit {
            for slot in &self.slots {
                if slot.ready.is_some()
                    && let Some(e) = slot.expert
                    && !out.contains(&e)
                {
                    out.push(e);
                    if out.len() >= limit {
                        break;
                    }
                }
            }
        }
        out
    }

    /// Enqueues asynchronous pinned DMA uploads for up to `max_preseed` hot experts from `layer`
    /// into free cache slots of this bank. Caller MUST call `uploader.finish()` and then pass the
    /// returned pending descriptors to [`Self::commit_preseed`] before any decode kernel reads them.
    pub(super) fn enqueue_preseed(
        &mut self,
        ctx: &CudaContext,
        uploader: &mut PinnedUploader,
        layer: &ExpertLayer<'_>,
        experts_per_layer: u32,
        hot_ids: &[u32],
        max_preseed: usize,
    ) -> Result<(PreseedPending, u64), EngError> {
        let n = experts_per_layer as usize;
        let [gate, down] = &layer.parts;
        if n == 0
            || max_preseed == 0
            || gate.bytes.len() != self.bytes[0].saturating_mul(n)
            || down.bytes.len() != self.bytes[1].saturating_mul(n)
        {
            return Ok((Vec::new(), 0));
        }
        let b0 = self.bytes[0];
        let b1 = self.bytes[1];
        let slot_stride = b0 + b1;
        let shapes = [
            gate.shape.map(|d| d as usize),
            down.shape.map(|d| d as usize),
        ];
        let cap = max_preseed.min(self.slots.len());
        let mut pending = Vec::new();
        let mut total_bytes = 0u64;
        for &expert in hot_ids {
            if pending.len() >= cap {
                break;
            }
            if expert >= experts_per_layer || self.assigned(expert).is_some() {
                continue;
            }
            let Some(slot_idx) = self.slots.iter().position(|s| s.expert.is_none()) else {
                break;
            };
            if self.policy.preload(0, expert as u16).is_err() {
                break;
            }
            let e_idx = expert as usize;
            let g_slice = &gate.bytes[e_idx * b0..(e_idx + 1) * b0];
            let d_slice = &down.bytes[e_idx * b1..(e_idx + 1) * b1];
            let g_scale = crate::family::inkling::inkling2::gguf_weights::expert_scale(
                gate.tensor_scales,
                e_idx,
            )?;
            let d_scale = crate::family::inkling::inkling2::gguf_weights::expert_scale(
                down.tensor_scales,
                e_idx,
            )?;
            let off0 = slot_idx * slot_stride;
            let off1 = off0 + b0;
            uploader.upload(ctx, &self.arena, off0, g_slice)?;
            uploader.upload(ctx, &self.arena, off1, d_slice)?;
            self.slots[slot_idx].expert = Some(expert);
            self.slots[slot_idx].ready = None;
            pending.push((slot_idx, [(shapes[0], g_scale), (shapes[1], d_scale)]));
            total_bytes = total_bytes.saturating_add((b0 + b1) as u64);
        }
        Ok((pending, total_bytes))
    }

    /// Publishes pre-seeded slots after `uploader.finish()` has completed all queued DMA writes.
    pub(super) fn commit_preseed(&mut self, pending: PreseedPending) {
        for (slot_idx, parts) in pending {
            if let Some(slot) = self.slots.get_mut(slot_idx) {
                slot.ready = Some(parts);
            }
        }
    }

    pub(super) fn slot_count(&self) -> usize {
        self.slots.len()
    }

    fn range(&self, slot: usize, part: usize) -> Result<DeviceRange<'_>, EngError> {
        let start =
            slot * (self.bytes[0] + self.bytes[1]) + if part == 0 { 0 } else { self.bytes[0] };
        self.arena.range(start, self.bytes[part])
    }

    pub(super) fn part(&self, slot: usize, part: usize) -> Result<Matrix<'_>, EngError> {
        let (shape, scale) = self.slots[slot]
            .ready
            .ok_or_else(|| bad("unpublished cached GGUF expert"))?[part];
        Ok(Matrix {
            data: self.range(slot, part)?,
            shape,
            scale,
        })
    }

    /// Publish only after the stream has completed both device-to-device copies.
    /// A failed or partial promotion therefore remains a demand miss on retry.
    pub(super) fn finish(
        &mut self,
        ctx: &CudaContext,
        lease: CudaBankLease<'_>,
        id: ExpertId,
    ) -> Result<(), EngError> {
        self.finish_many(ctx, lease, &[id])
    }

    pub(super) fn finish_many(
        &mut self,
        ctx: &CudaContext,
        lease: CudaBankLease<'_>,
        ids: &[ExpertId],
    ) -> Result<(), EngError> {
        let mut ready = Vec::new();
        for &id in ids {
            let Some(slot) = self.assigned(id.expert) else {
                continue;
            };
            let copy = |index| -> Result<Part, EngError> {
                let part = lease.part(id, index)?;
                ctx.copy_device(lease.stream(), part.data, self.range(slot, index)?)?;
                Ok((part.shape.map(|d| d as usize), part.tensor_scale))
            };
            ready.push((slot, [copy(0)?, copy(1)?]));
        }
        lease.finish()?;
        for (slot, parts) in ready {
            self.slots[slot].ready = Some(parts);
        }
        Ok(())
    }

    pub(super) fn record(&mut self, layer: u32, demand: usize, hits: usize) {
        self.visits += 1;
        self.demand += demand as u64;
        self.hits += hits as u64;
        if self.profile && self.visits.is_multiple_of(16) {
            eprintln!(
                "Inkling GGUF expert cache traffic {}",
                serde_json::json!({
                    "layer":layer, "visits":self.visits, "demand":self.demand, "hits":self.hits,
                    "avoided_h2d_bytes":self.hits * (self.bytes[0] + self.bytes[1]) as u64
                })
            );
        }
    }
}

fn slot_counts(layout: &[(u32, [usize; 2])], mut budget: usize, experts: usize) -> Vec<usize> {
    let mut counts = vec![0; layout.len()];
    // Distribute one slot per eligible layer per round, in repeat-core priority order.
    for _ in 0..experts {
        let before = budget;
        for (count, (_, bytes)) in counts.iter_mut().zip(layout) {
            let size = bytes[0] + bytes[1];
            if size <= budget {
                budget -= size;
                *count += 1;
            }
        }
        if before == budget {
            break;
        }
    }
    counts
}

impl GgufCuda {
    pub(in crate::family::inkling::inkling2) fn enable_cache(
        &mut self,
        layout: Vec<(u32, [usize; 2])>,
        spec: &TextSpec,
        expert_budget: u64,
    ) -> Result<(), EngError> {
        *self.cache_plan.borrow_mut() = Some(CachePlan {
            layout,
            n_routed_experts: spec.n_routed_experts as usize,
            num_experts_per_tok: spec.num_experts_per_tok as usize,
            expert_budget,
        });
        let (bytes, count) = self.refill_cache()?;
        let headroom = super::residency::device_headroom(&self.context)?;
        let spare = (self.context.memory_info()?.free as u64).saturating_sub(headroom);
        let cap = spare.min(expert_budget.saturating_sub(self.resident.borrow().bytes()));
        let info = self.context.memory_info()?;
        eprintln!(
            "Inkling GGUF expert cache {}",
            serde_json::json!({
                "bytes":bytes,"slots":count,"layers":self.cache.borrow().len(),"budget_after_placement":cap,
                "headroom_bytes": headroom,
                "cuda_total_bytes": info.total,
                "free_device_bytes": info.free
            })
        );
        Ok(())
    }

    /// Snapshots per-layer hot expert IDs (ordered hottest first) from active cache banks so
    /// phase residency transitions can preserve cache warmth across `H -> I -> H`.
    pub(super) fn snapshot_cache_warmth(&self) -> std::collections::BTreeMap<u32, Vec<u32>> {
        let cache = self.cache.borrow();
        let mut out = std::collections::BTreeMap::new();
        for (&layer, bank) in cache.iter() {
            let hot = bank.hot_experts(bank.slot_count());
            if !hot.is_empty() {
                out.insert(layer, hot);
            }
        }
        out
    }

    pub(super) fn cache_bytes(&self) -> u64 {
        self.cache
            .borrow()
            .values()
            .map(|c| c.arena.bytes() as u64)
            .sum()
    }

    /// Drops every adaptive expert cache bank immediately (zero host writeback), returning
    /// `(reclaimed_bytes, reclaimed_slots)` so progressive KV growth can claim contiguous VRAM.
    pub(super) fn clear_cache(&self) -> (u64, usize) {
        let mut cache = self.cache.borrow_mut();
        let bytes: u64 = cache.values().map(|c| c.arena.bytes() as u64).sum();
        let slots: usize = cache.values().map(|c| c.slots.len()).sum();
        cache.clear();
        drop(cache);
        self.resident.borrow_mut().set_cache_bytes(0);
        (bytes, slots)
    }

    /// Device bytes of the resident whole experts and of the adaptive cache, and the whole-layer
    /// count, for the reset's profile line.
    pub(in crate::family::inkling::inkling2) fn residency_bytes(&self) -> (u64, u64, usize) {
        let resident = self.resident.borrow();
        (
            resident.bytes(),
            self.cache_bytes(),
            resident.placement().full_layers().len(),
        )
    }

    /// Rebuilds adaptive expert cache banks across cold layers down to the shared device headroom.
    pub(in crate::family::inkling::inkling2) fn refill_cache(
        &self,
    ) -> Result<(u64, usize), EngError> {
        struct CacheBytesGuard<'a>(&'a GgufCuda);
        impl Drop for CacheBytesGuard<'_> {
            fn drop(&mut self) {
                let bytes = self.0.cache_bytes();
                self.0.resident.borrow_mut().set_cache_bytes(bytes);
            }
        }
        let plan_guard = self.cache_plan.borrow();
        let Some(ref plan) = *plan_guard else {
            return Ok((0, 0));
        };
        // Drop any existing cache banks BEFORE querying free VRAM so contraction/rebalance
        // measures the full reclaimed budget instead of only the marginal delta.
        self.cache.borrow_mut().clear();
        self.resident.borrow_mut().set_cache_bytes(0);
        let _sync = CacheBytesGuard(self);
        let headroom = super::residency::device_headroom(&self.context)?;
        let free_before = self.context.memory_info()?.free as u64;
        let spare = free_before.saturating_sub(headroom);
        let cap = spare.min(
            plan.expert_budget
                .saturating_sub(self.resident.borrow().bytes()),
        );
        let slots = slot_counts(&plan.layout, cap as usize, plan.n_routed_experts);
        let profile = Switch::Profile.on();
        let mut cache = self.cache.borrow_mut();
        let mut running_bytes = 0u64;
        for (&(layer, parts), n) in plan.layout.iter().zip(slots).filter(|(_, n)| *n > 0) {
            let free = self.context.memory_info()?.free as u64;
            let slot_bytes = (parts[0] + parts[1]) as u64;
            let fit = free.saturating_sub(headroom) / slot_bytes;
            // The driver may round an allocation above the GGUF payload size.
            // Keep only banks whose measured allocation respects the shared floor.
            for n_slots in (1..=n.min(fit as usize)).rev() {
                let candidate_bytes = (n_slots as u64).saturating_mul(slot_bytes);
                let (bank, free_after) = {
                    let resident = self.resident.borrow();
                    let _transient = resident.scoped_transient(candidate_bytes);
                    let bank = LayerCache::new(
                        &self.context,
                        plan.n_routed_experts,
                        plan.num_experts_per_tok,
                        n_slots,
                        parts,
                        profile,
                    )?;
                    (bank, self.context.memory_info()?.free as u64)
                };
                if free_after >= headroom {
                    running_bytes = running_bytes.saturating_add(bank.arena.bytes() as u64);
                    cache.insert(layer, bank);
                    self.resident.borrow_mut().set_cache_bytes(running_bytes);
                    break;
                }
            }
        }
        let bytes: u64 = cache.values().map(|c| c.arena.bytes() as u64).sum();
        let count: usize = cache.values().map(|c| c.slots.len()).sum();
        drop(cache);
        drop(_sync);
        if profile {
            // The load, demotion and reset paths all refill here; only the load printed its result.
            eprintln!(
                "Inkling GGUF expert cache refill {}",
                serde_json::json!({
                    "bytes":bytes,"slots":count,"layers":self.cache.borrow().len(),
                    "free_before":free_before,"spare":spare,"cap":cap,
                    "expert_budget":plan.expert_budget,
                    "resident_bytes":self.resident.borrow().bytes(),
                    "free_after":self.context.memory_info().map(|info| info.free).unwrap_or(0)
                })
            );
        }
        Ok((bytes, count))
    }

    pub(in crate::family::inkling::inkling2) fn cached(&self, layer: usize, expert: usize) -> bool {
        self.cache
            .borrow()
            .get(&(layer as u32))
            .is_some_and(|bank| bank.hit(expert as u32).is_some())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn cache_slots_respect_bytes_layer_priority_and_expert_count() {
        let layout = [(6, [2, 1]), (0, [4, 2])];
        assert_eq!(slot_counts(&layout, 0, 3), [0, 0]);
        assert_eq!(slot_counts(&layout, 12, 3), [2, 1]);
        assert_eq!(slot_counts(&layout, 99, 3), [3, 3]);
    }
}
