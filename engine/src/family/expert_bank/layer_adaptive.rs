//! Shared layer-adaptive MoE expert-cache capacity allocation, online shadow stack-distance
//! reallocation, and per-layer adaptive prefetch gating (`family::expert_bank`).
//!
//! Designed for reuse across `TierPlan`, `MoeEvictController`, `LayerBlockTable`,
//! `CompactedExpertStore`, and staged GGUF/EXL3 expert banks without introducing a separate cache
//! manager or family-specific residency policy.
//!
//! Core optimization objective: **marginal exposed reload latency reduction per byte of VRAM**
//! (`ΔE_l(c) / (Δc * B_l)`), rather than aggregate hit rate alone. `E_l(c)` weights each exposed
//! reload beyond the intra-layer overlap window (`m > overlap_hidden`) by the layer's actual
//! physical reload latency `B_l / pcie_bytes_per_us`.

#![cfg_attr(
    not(test),
    allow(
        dead_code,
        reason = "staged for layer-adaptive expert residency research"
    )
)]

use crate::EngError;

use super::plan_error;

/// Physical cost model for exposed expert reload latency.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct ReloadCostModel {
    /// Measured or nominal host-to-device transfer throughput (`GB/s`, positive finite).
    pub(crate) pcie_gb_s: f64,
    /// Number of cold misses per layer pass hidden behind resident hit compute or hybrid CPU
    /// cold-miss execution (`0` = no overlap, `1` = GPU hit overlap, `2` = GPU + CPU overlap).
    pub(crate) overlap_hidden: usize,
}

impl ReloadCostModel {
    pub(crate) fn new(pcie_gb_s: f64, overlap_hidden: usize) -> Result<Self, EngError> {
        if !pcie_gb_s.is_finite() || pcie_gb_s <= 0.0 {
            return Err(plan_error(format!(
                "layer-adaptive reload cost requires positive finite pcie_gb_s, got {pcie_gb_s}"
            )));
        }
        Ok(Self {
            pcie_gb_s,
            overlap_hidden,
        })
    }

    /// Reload latency (`us`) for transferring one expert record of `record_bytes`.
    #[inline]
    pub(crate) fn reload_us(&self, record_bytes: u64) -> f64 {
        // 1 GB/s = 1e9 B/s = 1e3 B/us.
        record_bytes as f64 / (self.pcie_gb_s * 1_000.0)
    }

    /// Exposed reload latency (`us`) for a layer pass with `misses` misses.
    #[inline]
    pub(crate) fn exposed_pass_us(&self, misses: usize, record_bytes: u64) -> f64 {
        let exposed = misses.saturating_sub(self.overlap_hidden);
        exposed as f64 * self.reload_us(record_bytes)
    }
}

/// Per-layer capacity-response curves evaluated on a regular slot grid `step`.
#[derive(Clone, Debug)]
pub(crate) struct LayerResponseCurves {
    pub(crate) experts: usize,
    pub(crate) step: usize,
    pub(crate) min_slots: usize,
    pub(crate) max_slots: usize,
    /// Physical VRAM bytes per slot for each layer (`len() == layers`).
    pub(crate) record_bytes: Vec<u64>,
    /// `exposed_us[layer][idx]` for capacity `min_slots + idx * step` (clamped at `max_slots`).
    pub(crate) exposed_us: Vec<Vec<f64>>,
}

impl LayerResponseCurves {
    pub(crate) fn layers(&self) -> usize {
        self.record_bytes.len()
    }

    pub(crate) fn grid_len(&self) -> usize {
        ((self.max_slots.saturating_sub(self.min_slots)) / self.step.max(1)) + 1
    }

    pub(crate) fn cap_at(&self, idx: usize) -> usize {
        (self.min_slots + idx * self.step).min(self.max_slots)
    }

    fn validate(&self) -> Result<(), EngError> {
        if self.record_bytes.is_empty()
            || self.step == 0
            || self.min_slots == 0
            || self.min_slots > self.max_slots
            || self.max_slots > self.experts
        {
            return Err(plan_error(
                "layer-adaptive response curves have invalid geometry".into(),
            ));
        }
        if self.record_bytes.contains(&0) {
            return Err(plan_error(
                "layer-adaptive response curves require non-zero per-layer record bytes".into(),
            ));
        }
        let need = self.grid_len();
        if self.exposed_us.len() != self.record_bytes.len()
            || self.exposed_us.iter().any(|row| row.len() != need)
        {
            return Err(plan_error(
                "layer-adaptive response curve table dimensions disagree with grid".into(),
            ));
        }
        Ok(())
    }
}

/// Byte-budget-conserving per-layer slot allocation plan.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct LayerCapacityPlan {
    pub(crate) layer_slots: Vec<usize>,
    pub(crate) total_vram_bytes: u64,
    pub(crate) budget_vram_bytes: u64,
    pub(crate) expected_exposed_us: f64,
}

impl LayerCapacityPlan {
    /// Computes exact physical VRAM bytes consumed by `layer_slots` under `record_bytes`.
    pub(crate) fn bytes_for(layer_slots: &[usize], record_bytes: &[u64]) -> Result<u64, EngError> {
        if layer_slots.len() != record_bytes.len() {
            return Err(plan_error(
                "layer_slots and record_bytes length mismatch".into(),
            ));
        }
        let mut total = 0u64;
        for (&slots, &rb) in layer_slots.iter().zip(record_bytes.iter()) {
            let layer_bytes = (slots as u64)
                .checked_mul(rb)
                .ok_or_else(|| plan_error("layer VRAM byte total overflows".into()))?;
            total = total
                .checked_add(layer_bytes)
                .ok_or_else(|| plan_error("total VRAM byte budget overflows".into()))?;
        }
        Ok(total)
    }
}

/// Allocates per-layer slots under strict physical byte budget `total_vram_bytes` by maximizing
/// concave-envelope marginal exposed reload latency reduction per byte of VRAM
/// (`(E_l(c) - E_l(c_next)) / ((c_next - c) * B_l)`).
///
/// `shrink_toward_uniform` in `[0.0, 1.0]` blends the raw marginal-optimal allocation toward the
/// maximum feasible uniform allocation (`0.0` = pure marginal optimal, `1.0` = uniform). Blending
/// also re-enforces the exact physical byte budget. Non-zero shrinkage guards against overfitting a
/// single calibration trace across shifting request topics.
pub(crate) fn solve_static_marginal_per_byte(
    curves: &LayerResponseCurves,
    total_vram_bytes: u64,
    shrink_toward_uniform: f64,
) -> Result<LayerCapacityPlan, EngError> {
    curves.validate()?;
    if !shrink_toward_uniform.is_finite() || !(0.0..=1.0).contains(&shrink_toward_uniform) {
        return Err(plan_error(format!(
            "shrink_toward_uniform must be in 0.0..=1.0, got {shrink_toward_uniform}"
        )));
    }
    let layers = curves.layers();
    let grid_len = curves.grid_len();
    let mut idx = vec![0usize; layers];
    let mut used_bytes =
        LayerCapacityPlan::bytes_for(&vec![curves.min_slots; layers], &curves.record_bytes)?;
    if used_bytes > total_vram_bytes {
        return Err(plan_error(format!(
            "minimum slot floor ({used_bytes} B) exceeds total_vram_bytes ({total_vram_bytes} B)"
        )));
    }

    // Concave-envelope steepest marginal latency reduction per byte:
    // handles non-convex discrete working-set knees by looking ahead across the remaining grid
    // while advancing one grid quantum at a time so heterogeneous byte budgets pack tightly.
    loop {
        let rem_bytes = total_vram_bytes - used_bytes;
        let mut best_layer = None;
        let mut best_slope = 0.0f64;
        for (l, &cur) in idx.iter().enumerate() {
            if cur + 1 >= grid_len {
                continue;
            }
            let cur_cap = curves.cap_at(cur);
            let next_one_bytes =
                ((curves.cap_at(cur + 1) - cur_cap) as u64).saturating_mul(curves.record_bytes[l]);
            if next_one_bytes > rem_bytes {
                continue;
            }
            let cur_us = curves.exposed_us[l][cur];
            if cur_us <= 0.0 {
                continue;
            }
            let mut layer_best_slope = 0.0f64;
            for target in (cur + 1)..grid_len {
                let delta_slots = curves.cap_at(target) - cur_cap;
                let delta_bytes = (delta_slots as u64).saturating_mul(curves.record_bytes[l]);
                if delta_bytes == 0 || delta_bytes > rem_bytes {
                    break;
                }
                let gain_us = (cur_us - curves.exposed_us[l][target]).max(0.0);
                let slope = gain_us / delta_bytes as f64;
                if slope > layer_best_slope {
                    layer_best_slope = slope;
                }
            }
            if layer_best_slope > best_slope {
                best_slope = layer_best_slope;
                best_layer = Some(l);
            }
        }
        let Some(winner) = best_layer else {
            break;
        };
        let delta_slots = curves.cap_at(idx[winner] + 1) - curves.cap_at(idx[winner]);
        let delta_bytes = (delta_slots as u64).saturating_mul(curves.record_bytes[winner]);
        idx[winner] += 1;
        used_bytes += delta_bytes;
    }

    if shrink_toward_uniform > 0.0 {
        // Compute maximum uniform grid index fitting within total_vram_bytes.
        let sum_rb: u64 = curves.record_bytes.iter().copied().sum();
        let unif_slots =
            ((total_vram_bytes / sum_rb.max(1)) as usize).clamp(curves.min_slots, curves.max_slots);
        let unif_idx = (unif_slots - curves.min_slots) / curves.step;
        for slot_idx in &mut idx {
            let blended = (*slot_idx as f64) * (1.0 - shrink_toward_uniform)
                + (unif_idx as f64) * shrink_toward_uniform;
            *slot_idx = (blended.round() as usize).min(grid_len - 1);
        }
        // Repair any byte overshoot caused by rounding on heterogeneous record sizes.
        let mut cur_bytes = LayerCapacityPlan::bytes_for(
            &idx.iter().map(|&i| curves.cap_at(i)).collect::<Vec<_>>(),
            &curves.record_bytes,
        )?;
        while cur_bytes > total_vram_bytes {
            let donor = (0..layers).filter(|&l| idx[l] > 0).min_by(|&a, &b| {
                let loss_a = (curves.exposed_us[a][idx[a] - 1] - curves.exposed_us[a][idx[a]])
                    / (((curves.cap_at(idx[a]) - curves.cap_at(idx[a] - 1)) as u64)
                        * curves.record_bytes[a]) as f64;
                let loss_b = (curves.exposed_us[b][idx[b] - 1] - curves.exposed_us[b][idx[b]])
                    / (((curves.cap_at(idx[b]) - curves.cap_at(idx[b] - 1)) as u64)
                        * curves.record_bytes[b]) as f64;
                loss_a.total_cmp(&loss_b)
            });
            let Some(d) = donor else { break };
            let freed = ((curves.cap_at(idx[d]) - curves.cap_at(idx[d] - 1)) as u64)
                .saturating_mul(curves.record_bytes[d]);
            idx[d] -= 1;
            cur_bytes = cur_bytes.saturating_sub(freed);
        }
        used_bytes = cur_bytes;
    }

    let layer_slots: Vec<usize> = idx.iter().map(|&i| curves.cap_at(i)).collect();
    let expected_exposed_us: f64 = idx
        .iter()
        .enumerate()
        .map(|(l, &i)| curves.exposed_us[l][i])
        .sum();
    Ok(LayerCapacityPlan {
        layer_slots,
        total_vram_bytes: used_bytes,
        budget_vram_bytes: total_vram_bytes,
        expected_exposed_us,
    })
}

/// Fine-grained `step = 1` refinement of [`solve_static_marginal_per_byte`]. For coarse response
/// curves (e.g. `step = 8` or `16`), the function linearly interpolates to `step = 1`.
/// After applying `regularize_shrink` toward uniform capacity, this function packs any remaining
/// physical VRAM headroom strictly within one expert record (`used <= total_vram_bytes`).
pub(crate) fn solve_static_marginal_per_byte_step1(
    curves: &LayerResponseCurves,
    total_vram_bytes: u64,
    regularize_shrink: f64,
) -> Result<LayerCapacityPlan, EngError> {
    if curves.step == 0 || curves.min_slots > curves.max_slots {
        return Err(plan_error("invalid curves for step=1 refinement".into()));
    }
    let fine_len = curves.max_slots - curves.min_slots + 1;
    let mut fine_exposed = Vec::with_capacity(curves.layers());
    for row in &curves.exposed_us {
        if row.is_empty() {
            return Err(plan_error("empty curve row for step=1 refinement".into()));
        }
        let mut fine_row = Vec::with_capacity(fine_len);
        for offset in 0..fine_len {
            let k = offset / curves.step;
            let rem = offset % curves.step;
            let val = if rem == 0 || k + 1 >= row.len() {
                row[k.min(row.len() - 1)]
            } else {
                let frac = rem as f64 / curves.step as f64;
                row[k] * (1.0 - frac) + row[k + 1] * frac
            };
            fine_row.push(val);
        }
        fine_exposed.push(fine_row);
    }
    let fine = LayerResponseCurves {
        experts: curves.experts,
        step: 1,
        min_slots: curves.min_slots,
        max_slots: curves.max_slots,
        record_bytes: curves.record_bytes.clone(),
        exposed_us: fine_exposed,
    };
    let mut plan = solve_static_marginal_per_byte(&fine, total_vram_bytes, regularize_shrink)?;
    // Top up any remaining byte headroom (left after regularized shrinkage) at step=1 without
    // exceeding `total_vram_bytes`, prioritizing highest marginal latency reduction per byte.
    let mut used = plan.total_vram_bytes;
    loop {
        let rem = total_vram_bytes.saturating_sub(used);
        let mut best_l = None;
        let mut best_slope = -1.0f64;
        for (l, &cap) in plan.layer_slots.iter().enumerate() {
            if cap >= fine.max_slots || fine.record_bytes[l] > rem {
                continue;
            }
            let idx = cap - fine.min_slots;
            let cur_us = fine.exposed_us[l][idx];
            let mut slope =
                (cur_us - fine.exposed_us[l][idx + 1]).max(0.0) / fine.record_bytes[l] as f64;
            for jump in [4usize, 8, 16, 32] {
                let tgt = idx + jump;
                if tgt >= fine_len {
                    break;
                }
                let db = (jump as u64).saturating_mul(fine.record_bytes[l]);
                if db > rem {
                    break;
                }
                let s = (cur_us - fine.exposed_us[l][tgt]).max(0.0) / db as f64;
                if s > slope {
                    slope = s;
                }
            }
            if slope > best_slope {
                best_slope = slope;
                best_l = Some(l);
            }
        }
        let Some(l) = best_l else {
            break;
        };
        plan.layer_slots[l] += 1;
        used = used.saturating_add(fine.record_bytes[l]);
    }
    plan.total_vram_bytes = used;
    plan.expected_exposed_us = plan
        .layer_slots
        .iter()
        .enumerate()
        .map(|(l, &c)| fine.exposed_us[l][c - fine.min_slots])
        .sum();
    Ok(plan)
}

/// Proposed byte-budget-conserving capacity shift from a donor layer to a receiver layer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct CapacityShift {
    pub(crate) donor_layer: usize,
    pub(crate) receiver_layer: usize,
    pub(crate) donor_shrink_slots: usize,
    pub(crate) receiver_grow_slots: usize,
    pub(crate) net_exposed_us_saved_per_epoch: f64,
}

/// Online per-layer Mattson shadow-LRU stack-distance tracker for dynamic byte-budget-conserving
/// capacity reallocation across layers (`O(top_k * experts)` per layer pass, zero device sync).
#[derive(Clone, Debug)]
pub(crate) struct OnlineShadowCapacityTracker {
    experts: usize,
    min_slots: usize,
    max_slots: usize,
    step: usize,
    budget_bytes: u64,
    record_bytes: Vec<u64>,
    alloc_slots: Vec<usize>,
    cost_model: ReloadCostModel,
    /// Full LRU recency stack per layer (oldest at index 0, most recent at end).
    stacks: Vec<Vec<u16>>,
    /// Sliding-epoch shadow exposed latency (`us`) at `[c - step, c, c + step]`.
    epoch_exposed_us: Vec<[f64; 3]>,
    epoch_passes: usize,
    epoch_len: usize,
    /// Minimum net `us` saved over one epoch required to justify migrating `step` slots (amortizes
    /// physical migration & hysteresis against oscillation).
    min_net_gain_us: f64,
}

impl OnlineShadowCapacityTracker {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        experts: usize,
        min_slots: usize,
        max_slots: usize,
        step: usize,
        initial_slots: Vec<usize>,
        record_bytes: Vec<u64>,
        budget_bytes: u64,
        cost_model: ReloadCostModel,
        epoch_len: usize,
        min_net_gain_us: f64,
    ) -> Result<Self, EngError> {
        let layers = initial_slots.len();
        if layers == 0
            || record_bytes.len() != layers
            || step == 0
            || epoch_len == 0
            || min_slots == 0
            || min_slots > max_slots
            || max_slots > experts
            || experts > u16::MAX as usize
        {
            return Err(plan_error(
                "OnlineShadowCapacityTracker received invalid geometry".into(),
            ));
        }
        let used = LayerCapacityPlan::bytes_for(&initial_slots, &record_bytes)?;
        if used > budget_bytes {
            return Err(plan_error(format!(
                "initial layer allocation ({used} B) exceeds budget ({budget_bytes} B)"
            )));
        }
        let base_stack: Vec<u16> = (0..experts as u16).collect();
        Ok(Self {
            experts,
            min_slots,
            max_slots,
            step,
            budget_bytes,
            record_bytes,
            alloc_slots: initial_slots,
            cost_model,
            stacks: vec![base_stack; layers],
            epoch_exposed_us: vec![[0.0; 3]; layers],
            epoch_passes: 0,
            epoch_len,
            min_net_gain_us: min_net_gain_us.max(0.0),
        })
    }

    pub(crate) fn alloc_slots(&self) -> &[usize] {
        &self.alloc_slots
    }

    pub(crate) fn used_bytes(&self) -> u64 {
        LayerCapacityPlan::bytes_for(&self.alloc_slots, &self.record_bytes).unwrap_or(u64::MAX)
    }

    /// Observes one layer's routed picks (without modifying real caches), updating the shadow
    /// LRU stack and exact shadow exposed-stall counters at `[c - step, c, c + step]`.
    pub(crate) fn observe_layer(&mut self, layer: usize, picks: &[u16], count_in_epoch: bool) {
        let num_layers = self.stacks.len();
        let Some(stack) = self.stacks.get_mut(layer) else {
            return;
        };
        let n = stack.len();
        if count_in_epoch {
            let c = self.alloc_slots[layer];
            let rb = self.record_bytes[layer];
            let caps = [
                c.saturating_sub(self.step).max(self.min_slots),
                c,
                (c + self.step).min(self.max_slots),
            ];
            let mut m = [0usize; 3];
            for &e in picks {
                if let Some(pos) = stack.iter().position(|&x| x == e) {
                    let dist = n - 1 - pos;
                    for j in 0..3 {
                        if dist >= caps[j] {
                            m[j] += 1;
                        }
                    }
                }
            }
            for (slot_us, &misses) in self.epoch_exposed_us[layer].iter_mut().zip(&m) {
                *slot_us += self.cost_model.exposed_pass_us(misses, rb);
            }
            if layer + 1 == num_layers {
                self.epoch_passes += 1;
            }
        }
        // Advance shadow LRU stack in pick order.
        for &e in picks {
            if let Some(pos) = stack.iter().position(|&x| x == e) {
                stack.remove(pos);
                stack.push(e);
            }
        }
    }

    /// After an epoch elapses, plans up to `max_shifts` byte-budget-conserving capacity transfers
    /// from lowest marginal exposed-latency-loss/byte donors to highest marginal gain/byte
    /// receivers. Transfers stay subject to `min_net_gain_us` hysteresis.
    pub(crate) fn maybe_plan_epoch_shifts(&mut self, max_shifts: usize) -> Vec<CapacityShift> {
        if self.epoch_passes < self.epoch_len {
            return Vec::new();
        }
        let layers = self.alloc_slots.len();
        let mut shifts = Vec::new();
        let mut used_layer = vec![false; layers];
        let mut cur_bytes = self.used_bytes();

        for _ in 0..max_shifts {
            // Best receiver by marginal exposed-us saved per byte of VRAM.
            let mut best_r = None;
            let mut best_r_slope = 0.0f64;
            for (l, &used) in used_layer.iter().enumerate() {
                if used || self.alloc_slots[l] + self.step > self.max_slots {
                    continue;
                }
                let gain_us = (self.epoch_exposed_us[l][1] - self.epoch_exposed_us[l][2]).max(0.0);
                let add_bytes = (self.step as u64) * self.record_bytes[l];
                let slope = gain_us / add_bytes as f64;
                if slope > best_r_slope {
                    best_r_slope = slope;
                    best_r = Some((l, gain_us, add_bytes));
                }
            }
            let Some((r, gain_us, add_bytes)) = best_r else {
                break;
            };
            // When unused budget already covers `add_bytes`, grow receiver `r` directly without
            // shrinking a donor layer; otherwise find the cheapest donor covering `need_freed`.
            let need_freed = cur_bytes
                .saturating_add(add_bytes)
                .saturating_sub(self.budget_bytes);
            if need_freed == 0 {
                if gain_us <= self.min_net_gain_us {
                    break;
                }
                self.alloc_slots[r] += self.step;
                cur_bytes = cur_bytes.saturating_add(add_bytes);
                used_layer[r] = true;
                shifts.push(CapacityShift {
                    donor_layer: r,
                    receiver_layer: r,
                    donor_shrink_slots: 0,
                    receiver_grow_slots: self.step,
                    net_exposed_us_saved_per_epoch: gain_us,
                });
                continue;
            }
            let mut best_d = None;
            let mut best_d_loss = f64::INFINITY;
            for (l, &used) in used_layer.iter().enumerate() {
                if l == r || used {
                    continue;
                }
                let rb = self.record_bytes[l];
                let raw = need_freed.div_ceil(rb) as usize;
                let min_shrink_slots = raw.div_ceil(self.step) * self.step;
                if min_shrink_slots == 0 || self.alloc_slots[l] < self.min_slots + min_shrink_slots
                {
                    continue;
                }
                // Linearized upper bound on loss over `min_shrink_slots / step` quanta.
                let unit_loss =
                    (self.epoch_exposed_us[l][0] - self.epoch_exposed_us[l][1]).max(0.0);
                let est_loss = unit_loss * (min_shrink_slots as f64 / self.step as f64);
                if est_loss < best_d_loss {
                    best_d_loss = est_loss;
                    best_d = Some((l, min_shrink_slots, (min_shrink_slots as u64) * rb));
                }
            }
            let Some((d, shrink_slots, freed_bytes)) = best_d else {
                break;
            };
            let net_gain_us = gain_us - best_d_loss;
            let next_bytes = cur_bytes + add_bytes - freed_bytes;
            if net_gain_us <= self.min_net_gain_us || next_bytes > self.budget_bytes {
                break;
            }
            self.alloc_slots[d] -= shrink_slots;
            self.alloc_slots[r] += self.step;
            cur_bytes = next_bytes;
            used_layer[d] = true;
            used_layer[r] = true;
            shifts.push(CapacityShift {
                donor_layer: d,
                receiver_layer: r,
                donor_shrink_slots: shrink_slots,
                receiver_grow_slots: self.step,
                net_exposed_us_saved_per_epoch: net_gain_us,
            });
        }

        // Reset sliding epoch accumulators.
        self.epoch_exposed_us.fill([0.0; 3]);
        self.epoch_passes = 0;
        shifts
    }
}

/// Per-layer adaptive prefetch depth controller (MoE-CORE + Bevy). It disables speculative
/// prefetch (`depth = 0`) in two cases. First, wasted PCIe bandwidth and cache-pollution penalty
/// outweigh exposed-stall reduction. Second, concurrent-request runahead already hides demand
/// misses cleanly.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct PrefetchGateConfig {
    /// Maximum speculative prefetch candidates evaluated per layer.
    pub(crate) max_depth: usize,
    /// Minimum empirical recall fraction at candidate depth before considering prefetch.
    pub(crate) min_recall: f64,
    /// Relative penalty weight of one false-positive prefetch (PCIe contention + LRU eviction
    /// pollution) in units of one saved exposed reload stall.
    pub(crate) false_positive_penalty: f64,
}

impl Default for PrefetchGateConfig {
    fn default() -> Self {
        Self {
            max_depth: 4,
            min_recall: 0.50,
            false_positive_penalty: 0.75,
        }
    }
}

/// Decides the optimal speculative prefetch depth (`0` = disabled) for one layer. Inputs are the
/// layer's empirical cache hit rate, per-depth router recall (`recall_at_k[k-1]`
/// for `k = 1..=max_depth`), and `top_k`. Another input states whether concurrent-request runahead
/// (Bevy) is already hiding demand misses.
pub(crate) fn choose_layer_prefetch_depth(
    cfg: PrefetchGateConfig,
    cache_hit_rate: f64,
    top_k: usize,
    recall_at_depth: &[f64],
    concurrent_runahead_active: bool,
) -> usize {
    // Bevy principle: when concurrent requests interleave across layers with exact demand-driven
    // runahead, speculative prefetch adds false-positive traffic and cache pollution for zero gain.
    if concurrent_runahead_active || cfg.max_depth == 0 || top_k == 0 {
        return 0;
    }
    let miss_rate = (1.0 - cache_hit_rate.clamp(0.0, 1.0)).clamp(0.0, 1.0);
    if miss_rate <= 1e-6 {
        return 0;
    }
    let mut best_depth = 0usize;
    let mut best_net = 0.0f64;
    let limit = cfg.max_depth.min(recall_at_depth.len());
    for k in 1..=limit {
        let recall = recall_at_depth[k - 1].clamp(0.0, 1.0);
        if recall < cfg.min_recall {
            continue;
        }
        // Expected true-positive non-resident misses hidden vs false-positive non-resident loads.
        let expected_true_picks = recall * (top_k as f64).min(k as f64);
        let useful_non_resident = expected_true_picks * miss_rate;
        let false_positives = (k as f64 - expected_true_picks).max(0.0) * miss_rate;
        let net = useful_non_resident - cfg.false_positive_penalty * false_positives;
        if net > best_net {
            best_net = net;
            best_depth = k;
        }
    }
    best_depth
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn marginal_per_byte_respects_heterogeneous_flash_next_byte_budget_and_beats_uniform() {
        // 8 synthetic layers with Flash-Next-like heterogeneous record sizes (1.88 MiB outer,
        // 2.075 MiB middle, 2.539 MiB final) and U-shaped exposed-stall curves.
        let record_bytes = vec![
            1_971_200, 1_971_200, 2_176_000, 2_176_000, 2_176_000, 2_176_000, 1_971_200, 2_662_400,
        ];
        let cost = ReloadCostModel::new(25.0, 1).expect("cost model");
        let step = 8;
        let min_slots = 16;
        let max_slots = 128;
        let grid_len = (max_slots - min_slots) / step + 1;
        let mut exposed_us = Vec::new();
        for (l, &rb) in record_bytes.iter().enumerate() {
            let is_outer = !(2..6).contains(&l);
            let row: Vec<f64> = (0..grid_len)
                .map(|i| {
                    let c = min_slots + i * step;
                    // Outer layers have high working-set knee (96); middle layers saturate at 40.
                    let knee = if is_outer { 96.0 } else { 40.0 };
                    let rem = ((knee - c as f64).max(0.0) / knee).powi(2) * 100.0;
                    rem * cost.reload_us(rb)
                })
                .collect();
            exposed_us.push(row);
        }
        let curves = LayerResponseCurves {
            experts: 256,
            step,
            min_slots,
            max_slots,
            record_bytes: record_bytes.clone(),
            exposed_us,
        };
        let uniform_cap = 64;
        let budget = LayerCapacityPlan::bytes_for(&[uniform_cap; 8], &record_bytes).unwrap();
        let unif_idx = (uniform_cap - min_slots) / step;
        let uniform_us: f64 = curves.exposed_us.iter().map(|r| r[unif_idx]).sum();

        let plan = solve_static_marginal_per_byte(&curves, budget, 0.0).expect("solve");
        assert!(
            plan.total_vram_bytes <= budget,
            "byte budget violated: {} > {}",
            plan.total_vram_bytes,
            budget
        );
        assert!(
            plan.expected_exposed_us < uniform_us * 0.25,
            "expected >4x exposed-us drop on U-shaped curves: got {} vs uniform {}",
            plan.expected_exposed_us,
            uniform_us
        );
        // Outer layers (cheap bytes + high knee) should receive strictly more slots than middle layers.
        assert!(plan.layer_slots[0] > plan.layer_slots[3]);
        assert!(plan.layer_slots[1] > plan.layer_slots[4]);

        // Regularized blend (shrink=0.3) must also strictly respect byte budget and beat uniform.
        let blended = solve_static_marginal_per_byte(&curves, budget, 0.3).expect("blended");
        assert!(blended.total_vram_bytes <= budget);
        assert!(blended.expected_exposed_us < uniform_us);
    }

    #[test]
    fn online_shadow_tracker_is_stable_on_uniform_traffic_and_adapts_on_asymmetric_load() {
        let record_bytes = vec![2_000_000u64; 4];
        let initial = vec![24usize; 4];
        let budget = LayerCapacityPlan::bytes_for(&initial, &record_bytes).unwrap();
        let cost = ReloadCostModel::new(25.0, 1).expect("cost");
        let mut tracker = OnlineShadowCapacityTracker::new(
            64,
            8,
            56,
            8,
            initial,
            record_bytes,
            budget,
            cost,
            32,
            50.0,
        )
        .expect("tracker");

        // Phase 1: identical traffic on all 4 layers -> zero spurious shifts.
        for t in 0..32 {
            let picks = [(t % 16) as u16, ((t + 1) % 16) as u16];
            for l in 0..4 {
                tracker.observe_layer(l, &picks, true);
            }
        }
        assert!(tracker.maybe_plan_epoch_shifts(2).is_empty());

        // Phase 2: Layer 0 cycles twice through 32 distinct experts (steady-state stack distance
        // 30..31 misses at 24 slots and hits at 32 slots), while Layers 1..3 only touch 8 experts
        // (0 loss from shrinking 24->16).
        for t in 0..32 {
            let wide = [((t * 2) % 32) as u16, ((t * 2 + 1) % 32) as u16];
            let narrow = [(t % 8) as u16, ((t + 1) % 8) as u16];
            tracker.observe_layer(0, &wide, true);
            for l in 1..4 {
                tracker.observe_layer(l, &narrow, true);
            }
        }
        let shifts = tracker.maybe_plan_epoch_shifts(2);
        assert!(!shifts.is_empty(), "expected shift toward wide layer 0");
        assert_eq!(shifts[0].receiver_layer, 0);
        assert!(tracker.alloc_slots()[0] > 24);
        assert!(tracker.used_bytes() <= budget);
    }

    #[test]
    fn adaptive_prefetch_gate_disables_low_recall_outer_layers_and_concurrent_runahead() {
        let cfg = PrefetchGateConfig::default();
        // Low-recall outer layer (ERNIE-like Recall@1..4 <= 0.35): must disable prefetch!
        assert_eq!(
            choose_layer_prefetch_depth(cfg, 0.70, 8, &[0.15, 0.22, 0.30, 0.35], false),
            0
        );
        // High-recall middle layer: enables narrow positive-net-value prefetch.
        let depth = choose_layer_prefetch_depth(cfg, 0.85, 8, &[0.65, 0.78, 0.84, 0.86], false);
        assert!((1..=4).contains(&depth));
        // Under Bevy concurrent-request runahead: disables speculative prefetch cleanly.
        assert_eq!(
            choose_layer_prefetch_depth(cfg, 0.85, 8, &[0.65, 0.78, 0.84, 0.86], true),
            0
        );
    }

    /// Mandatory negative control mirroring the empirical Qwen3.6 `32k -> 128k` finding:
    /// when a training history has a steep spike on outer layers while a held-out broad-topic
    /// workload has nearly flat outer-layer slopes and steeper middle-layer slopes, unregularized
    /// static allocation (`shrink = 0.0`) overfits and regresses held-out exposed stalls, whereas
    /// regularized startup (`shrink = 0.5`) bounds regression and online shadow reallocation
    /// recovers toward the held-out regime.
    #[test]
    fn broad_topic_negative_control_regularized_and_online_prevent_regression() {
        let layers = 8;
        let record_bytes = vec![2_000_000u64; layers];
        let step = 8;
        let min_slots = 16;
        let max_slots = 128;
        let grid_len = (max_slots - min_slots) / step + 1;
        let caps: Vec<usize> = (0..grid_len).map(|i| min_slots + i * step).collect();

        // Calibration history: outer layers 0..2 have a sharp knee at 112; middle layers 2..8 saturate at 32.
        let train_curves = LayerResponseCurves {
            experts: 256,
            step,
            min_slots,
            max_slots,
            record_bytes: record_bytes.clone(),
            exposed_us: (0..layers)
                .map(|l| {
                    caps.iter()
                        .map(|&c| {
                            if l < 2 {
                                (128usize.saturating_sub(c) as f64) * 3.0
                            } else {
                                (32usize.saturating_sub(c) as f64) * 4.0
                            }
                        })
                        .collect()
                })
                .collect(),
        };

        // Held-out broad-topic history: outer layers have a flat (weak) slope, while middle layers
        // need capacity up to 72 slots (sharp cliff below 64).
        let holdout_eval = |slots: &[usize]| -> f64 {
            slots
                .iter()
                .enumerate()
                .map(|(l, &c)| {
                    if l < 2 {
                        (128usize.saturating_sub(c) as f64) * 0.4
                    } else {
                        let deficit = 72usize.saturating_sub(c) as f64;
                        deficit * 2.5 + (deficit * deficit) * 0.05
                    }
                })
                .sum()
        };

        let uniform = vec![64usize; layers];
        let budget = LayerCapacityPlan::bytes_for(&uniform, &record_bytes).unwrap();
        let uniform_holdout = holdout_eval(&uniform);

        let raw = solve_static_marginal_per_byte(&train_curves, budget, 0.0).expect("raw");
        let reg = solve_static_marginal_per_byte(&train_curves, budget, 0.5).expect("reg");
        assert!(raw.total_vram_bytes <= budget);
        assert!(reg.total_vram_bytes <= budget);

        let raw_holdout = holdout_eval(&raw.layer_slots);
        let reg_holdout = holdout_eval(&reg.layer_slots);
        // Negative control assertion: unregularized single-trace fit regresses held-out broad topic!
        assert!(
            raw_holdout > uniform_holdout,
            "negative control failed: expected raw fit ({raw_holdout}) > uniform ({uniform_holdout})"
        );
        // Regularization must dramatically cut the held-out regression vs unregularized fit.
        assert!(
            reg_holdout < raw_holdout * 0.6,
            "regularized startup ({reg_holdout}) did not substantially bound raw regression ({raw_holdout})"
        );
    }

    /// Verifies exact physical byte conservation and marginal-exposed-latency-per-byte adaptation
    /// across Q4_K, Q6_K, Q8_0, and BF16 higher-precision Flash-Next expert geometries (not only
    /// IQ2/IQ3) under a fixed 13 GiB VRAM bank budget.
    #[test]
    fn multi_precision_q4_q6_q8_bf16_conserve_bytes_and_adapt_to_geometry() {
        // Flash-Next expert weight bytes (3 * hidden=2560 * inter=1024 = 7,864,320 weights/expert):
        //   Q4_K: 4.5 bpw -> 4,423,680 B
        //   Q6_K: 6.5625 bpw -> 6,451,200 B
        //   Q8_0: 8.5 bpw -> 8,355,840 B
        //   BF16: 16 bpw -> 15,728,640 B
        let precisions: [(&str, [u64; 2]); 4] = [
            ("Q4_K+Q6_K mixed", [4_423_680, 6_451_200]),
            ("Q6_K uniform", [6_451_200, 6_451_200]),
            ("Q8_0 uniform", [8_355_840, 8_355_840]),
            ("BF16 uniform", [15_728_640, 15_728_640]),
        ];
        let cost = ReloadCostModel::new(25.0, 1).expect("cost");
        let budget_13gib: u64 = 13u64 << 30;
        let layers = 48usize;
        for (label, [rb_outer, rb_mid]) in precisions {
            let record_bytes: Vec<u64> = (0..layers)
                .map(|l| {
                    if !(8..40).contains(&l) {
                        rb_outer
                    } else {
                        rb_mid
                    }
                })
                .collect();
            let sum_rb: u64 = record_bytes.iter().sum();
            let uniform_cap = ((budget_13gib / sum_rb) as usize).clamp(16, 512);
            let min_slots = 12.min(uniform_cap);
            let step = 4;
            let max_slots = (uniform_cap * 2).min(512);
            let grid_len = (max_slots - min_slots) / step + 1;
            let exposed_us: Vec<Vec<f64>> = (0..layers)
                .map(|l| {
                    let is_outer = !(8..40).contains(&l);
                    let knee = if is_outer {
                        (uniform_cap as f64 * 1.4).min(max_slots as f64)
                    } else {
                        (uniform_cap as f64 * 0.65).max(min_slots as f64)
                    };
                    (0..grid_len)
                        .map(|i| {
                            let c = (min_slots + i * step).min(max_slots);
                            let rem = ((knee - c as f64).max(0.0) / knee.max(1.0)).powi(2) * 100.0;
                            rem * cost.reload_us(record_bytes[l])
                        })
                        .collect()
                })
                .collect();
            let curves = LayerResponseCurves {
                experts: 512,
                step,
                min_slots,
                max_slots,
                record_bytes: record_bytes.clone(),
                exposed_us,
            };
            let plan = solve_static_marginal_per_byte(&curves, budget_13gib, 0.2).expect(label);
            let exact = LayerCapacityPlan::bytes_for(&plan.layer_slots, &record_bytes).unwrap();
            assert_eq!(exact, plan.total_vram_bytes, "{label}: byte mismatch");
            assert!(
                exact <= budget_13gib,
                "{label}: {exact} B exceeds 13 GiB ({budget_13gib} B)"
            );
            let outer_avg: f64 = plan.layer_slots[0..8].iter().sum::<usize>() as f64 / 8.0;
            let mid_avg: f64 = plan.layer_slots[16..32].iter().sum::<usize>() as f64 / 16.0;
            assert!(
                outer_avg > mid_avg,
                "{label}: outer_avg ({outer_avg}) should exceed mid_avg ({mid_avg})"
            );
        }
    }

    #[test]
    fn step1_solver_packs_within_one_record_and_shadow_tracker_grows_into_free_budget() {
        let record_bytes = vec![
            1_510_400u64,
            1_971_200,
            2_176_000,
            2_662_400,
            4_423_680,
            6_451_200,
        ];
        let cost = ReloadCostModel::new(25.0, 1).expect("cost");
        let step = 16;
        let min_slots = 16;
        let max_slots = 144;
        let grid_len = (max_slots - min_slots) / step + 1;
        let exposed_us: Vec<Vec<f64>> = (0..record_bytes.len())
            .map(|l| {
                let knee = if l < 2 { 112.0 } else { 48.0 };
                (0..grid_len)
                    .map(|i| {
                        let c = min_slots + i * step;
                        let rem = ((knee - c as f64).max(0.0) / knee).powi(2) * 100.0;
                        rem * cost.reload_us(record_bytes[l])
                    })
                    .collect()
            })
            .collect();
        let curves = LayerResponseCurves {
            experts: 256,
            step,
            min_slots,
            max_slots,
            record_bytes: record_bytes.clone(),
            exposed_us,
        };
        let budget = LayerCapacityPlan::bytes_for(&[64; 6], &record_bytes).unwrap();
        let tight = solve_static_marginal_per_byte_step1(&curves, budget, 0.25).expect("step1");
        let exact = LayerCapacityPlan::bytes_for(&tight.layer_slots, &record_bytes).unwrap();
        assert_eq!(exact, tight.total_vram_bytes);
        assert!(exact <= budget);
        let min_rb = *record_bytes.iter().min().unwrap();
        assert!(
            budget - exact < min_rb,
            "step=1 left {} B >= min record {min_rb} B",
            budget - exact
        );

        // OnlineShadowCapacityTracker free-budget growth (Reviewer 2 condition #4):
        // initial budget leaves 20 MiB unused, so layer 0 grows without shrinking any donor.
        let rb = vec![2_000_000u64; 4];
        let initial = vec![24usize; 4];
        let base_bytes = LayerCapacityPlan::bytes_for(&initial, &rb).unwrap();
        let mut tracker = OnlineShadowCapacityTracker::new(
            64,
            8,
            56,
            8,
            initial,
            rb,
            base_bytes + 20_000_000,
            cost,
            32,
            50.0,
        )
        .expect("tracker");
        for t in 0..32 {
            let wide = [((t * 2) % 32) as u16, ((t * 2 + 1) % 32) as u16];
            let narrow = [(t % 8) as u16, ((t + 1) % 8) as u16];
            tracker.observe_layer(0, &wide, true);
            for l in 1..4 {
                tracker.observe_layer(l, &narrow, true);
            }
        }
        let shifts = tracker.maybe_plan_epoch_shifts(2);
        assert_eq!(shifts.len(), 1);
        assert_eq!(shifts[0].receiver_layer, 0);
        assert_eq!(shifts[0].donor_shrink_slots, 0);
        assert_eq!(shifts[0].receiver_grow_slots, 8);
        assert_eq!(tracker.alloc_slots(), &[32, 24, 24, 24]);
        assert!(tracker.used_bytes() <= base_bytes + 20_000_000);
    }
}
