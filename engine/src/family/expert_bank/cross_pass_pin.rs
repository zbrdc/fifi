//! Selective cross-pass pinning for looped MoE expert banks.
//!
//! Looped MoE models revisit core layers across multiple passes per token. Empirically,
//! stable core layers reuse most of their pass 0 experts in later passes, whereas the final
//! core layer exhibits high routing churn. [`SelectiveCrossPassLru`] pins pass 0 experts
//! across passes only on configured stable layers and leaves high-churn layers on standard
//! per-pass LRU.

use super::policy::LayerLru;
use super::{BankGeometry, HeterogeneousBankGeometry, PassPlan, SlotPolicy, SlotTable, bank_error};
use crate::EngError;

/// Per-layer LRU slot policy with selective cross-pass pinning of pass 0 experts.
#[derive(Debug, Clone)]
pub(crate) struct SelectiveCrossPassLru {
    geometry: HeterogeneousBankGeometry,
    num_passes: usize,
    pinned_layers: Vec<bool>,
    layers: Vec<LayerLru>,
    slot_rows: Vec<Vec<i32>>,
    residents: Vec<Vec<u16>>,
    pass_cursor: Vec<usize>,
    pass0_pins: Vec<Vec<bool>>,
    /// Pick order of pass 0 experts (oldest first) so tight capacities yield oldest pins first.
    pass0_pin_order: Vec<Vec<u16>>,
}

impl SelectiveCrossPassLru {
    /// Builds a selective cross-pass LRU policy starting from identity fill in every layer.
    pub(crate) fn new(
        geometry: BankGeometry,
        num_passes: usize,
        pinned_layers: Vec<bool>,
    ) -> Result<Self, EngError> {
        Self::new_heterogeneous(geometry.to_heterogeneous()?, num_passes, pinned_layers)
    }

    /// Generalizes [`Self::new`] to heterogeneous per-layer slot capacities
    /// (`geometry.layer_slots[layer]`).
    pub(crate) fn new_heterogeneous(
        geometry: HeterogeneousBankGeometry,
        num_passes: usize,
        pinned_layers: Vec<bool>,
    ) -> Result<Self, EngError> {
        let num_layers = geometry.layers();
        let experts = geometry.experts;
        if num_passes == 0 {
            return Err(bank_error("num_passes must be at least 1".into()));
        }
        if pinned_layers.len() != num_layers {
            return Err(bank_error(format!(
                "pinned_layers length {} does not match {num_layers} layers",
                pinned_layers.len(),
            )));
        }
        let layers = (0..num_layers)
            .map(|l| LayerLru::from_identity(experts, geometry.layer_slots[l]))
            .collect();
        let slot_rows = (0..num_layers)
            .map(|l| {
                let slots = geometry.layer_slots[l];
                (0..slots as i32)
                    .chain(std::iter::repeat_n(-1, experts - slots))
                    .collect()
            })
            .collect();
        let residents = (0..num_layers)
            .map(|l| (0..geometry.layer_slots[l] as u16).collect())
            .collect();
        Ok(Self {
            geometry,
            num_passes,
            pinned_layers,
            layers,
            slot_rows,
            residents,
            pass_cursor: vec![0; num_layers],
            pass0_pins: vec![vec![false; experts]; num_layers],
            pass0_pin_order: vec![Vec::new(); num_layers],
        })
    }

    /// Clears all cross-pass cursors and pass 0 pin sets at sequence or request boundaries.
    pub(crate) fn reset_cycle(&mut self) {
        self.pass_cursor.fill(0);
        for pins in &mut self.pass0_pins {
            pins.fill(false);
        }
        for order in &mut self.pass0_pin_order {
            order.clear();
        }
    }

    /// Returns the current pass cursor for `layer`, if `layer` is in range.
    pub(crate) fn pass_cursor(&self, layer: usize) -> Option<usize> {
        self.pass_cursor.get(layer).copied()
    }

    fn check_layer(&self, layer: usize) -> Result<(), EngError> {
        if layer >= self.geometry.layers() {
            return Err(bank_error(format!("layer {layer} is outside the bank")));
        }
        Ok(())
    }

    fn check_expert(&self, id: i32) -> Result<u16, EngError> {
        usize::try_from(id)
            .ok()
            .filter(|&expert| expert < self.geometry.experts)
            .map(|expert| expert as u16)
            .ok_or_else(|| bank_error(format!("expert {id} is outside the layer")))
    }

    fn apply_with_pin_budget(
        &self,
        layer: usize,
        order: &[u16],
        demanded: &[bool],
        apply_pins: bool,
    ) -> Result<(LayerLru, PassPlan), EngError> {
        let layer_slots = self.geometry.layer_slots[layer];
        let base_protected = demanded.iter().filter(|&&flag| flag).count();
        if base_protected > layer_slots {
            return Err(bank_error(format!(
                "{base_protected} protected experts exceed the {layer_slots} slots"
            )));
        }

        let current = &self.layers[layer];
        let mut protected = demanded.to_vec();
        if apply_pins {
            let pin_budget = layer_slots - base_protected;
            let mut added = 0usize;
            // Iterate newest-first so tight slot counts gracefully yield the oldest pass 0 pins.
            for &pinned in self.pass0_pin_order[layer].iter().rev() {
                if added >= pin_budget {
                    break;
                }
                let idx = usize::from(pinned);
                if self.pass0_pins[layer][idx] && current.is_resident(idx) && !protected[idx] {
                    protected[idx] = true;
                    added += 1;
                }
            }
        }

        let mut next = current.clone();
        let plan = next.apply(order, &protected).map_err(bank_error)?;
        Ok((next, plan))
    }

    fn commit_layer_plan(&mut self, layer: usize, next: LayerLru, plan: &PassPlan) {
        self.layers[layer] = next;
        for mv in &plan.moves {
            self.slot_rows[layer][usize::from(mv.outgoing)] = -1;
            self.slot_rows[layer][usize::from(mv.incoming)] = i32::from(mv.slot);
            self.residents[layer][usize::from(mv.slot)] = mv.incoming;
        }
    }
}

impl SlotTable for SelectiveCrossPassLru {
    fn slot_row(&self, layer: usize) -> &[i32] {
        self.slot_rows.get(layer).map_or(&[], Vec::as_slice)
    }

    fn expert_in_slot(&self, layer: usize, slot: usize) -> Option<u16> {
        self.residents.get(layer)?.get(slot).copied()
    }
}

impl SlotPolicy for SelectiveCrossPassLru {
    fn plan_pass(&mut self, layer: usize, picks: &[i32]) -> Result<PassPlan, EngError> {
        self.check_layer(layer)?;
        let mut demanded = vec![false; self.geometry.experts];
        let mut order = Vec::with_capacity(picks.len());
        for &id in picks {
            if id == -1 {
                continue;
            }
            let expert = self.check_expert(id)?;
            if !std::mem::replace(&mut demanded[usize::from(expert)], true) {
                order.push(expert);
            }
        }

        if order
            .iter()
            .any(|&expert| !self.layers[layer].is_resident(usize::from(expert)))
        {
            // Slot 0 acts as the resident filler while miss copies run.
            demanded[usize::from(self.residents[layer][0])] = true;
        }

        let pinning_active = self.pinned_layers[layer] && self.num_passes > 1;
        let apply_pins = pinning_active && self.pass_cursor[layer] > 0;
        let (next, plan) = self.apply_with_pin_budget(layer, &order, &demanded, apply_pins)?;
        self.commit_layer_plan(layer, next, &plan);

        if pinning_active {
            if self.pass_cursor[layer] == 0 {
                self.pass0_pins[layer].fill(false);
                self.pass0_pin_order[layer].clear();
                for &expert in &order {
                    self.pass0_pins[layer][usize::from(expert)] = true;
                    self.pass0_pin_order[layer].push(expert);
                }
                self.pass_cursor[layer] = 1;
            } else {
                self.pass_cursor[layer] += 1;
                if self.pass_cursor[layer] >= self.num_passes {
                    self.pass_cursor[layer] = 0;
                    self.pass0_pins[layer].fill(false);
                    self.pass0_pin_order[layer].clear();
                }
            }
        }

        Ok(plan)
    }

    fn admit(&mut self, layer: usize, experts_by_use: &[u16]) -> Result<PassPlan, EngError> {
        self.check_layer(layer)?;
        let mut demanded = vec![false; self.geometry.experts];
        let mut newest_first = Vec::new();
        let layer_slots = self.geometry.layer_slots[layer];
        for &expert in experts_by_use.iter().rev() {
            self.check_expert(i32::from(expert))?;
            if newest_first.len() < layer_slots
                && !std::mem::replace(&mut demanded[usize::from(expert)], true)
            {
                newest_first.push(expert);
            }
        }
        newest_first.reverse();

        let apply_pins =
            self.pinned_layers[layer] && self.num_passes > 1 && self.pass_cursor[layer] > 0;
        let (next, plan) =
            self.apply_with_pin_budget(layer, &newest_first, &demanded, apply_pins)?;
        self.commit_layer_plan(layer, next, &plan);
        Ok(plan)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selective_cross_pass_lru_refuses_invalid_inputs_atomically() {
        let geom = BankGeometry::new(4, 16, 4, 8, 64).unwrap();
        assert!(SelectiveCrossPassLru::new(geom, 0, vec![true; 4]).is_err());
        assert!(SelectiveCrossPassLru::new(geom, 3, vec![true; 3]).is_err());

        let mut policy =
            SelectiveCrossPassLru::new(geom, 3, vec![true, true, false, false]).unwrap();
        let before_row = policy.slot_row(0).to_vec();

        // Out-of-range layer and expert leave state unchanged.
        assert!(policy.plan_pass(4, &[0, 1, 2, 3]).is_err());
        assert!(policy.plan_pass(0, &[0, 1, 16, 3]).is_err());
        assert!(policy.plan_pass(0, &[0, -2, 2, 3]).is_err());
        assert_eq!(policy.slot_row(0), before_row.as_slice());
        assert_eq!(policy.pass_cursor(0), Some(0));

        // Router fault (-1) is skipped cleanly and duplicates count once.
        let plan = policy.plan_pass(0, &[0, -1, 1, 1, 8]).unwrap();
        assert_eq!(plan.distinct, 3);
        assert_eq!(plan.hits, 2);
        assert_eq!(plan.moves.len(), 1);
        assert_eq!(policy.pass_cursor(0), Some(1));
        // Slot 0 was protected when expert 8 missed, so slot 0 still holds expert 0.
        assert_eq!(policy.expert_in_slot(0, 0), Some(0));
    }

    #[test]
    fn tight_capacity_yields_oldest_pass0_pins_without_failing() {
        // Minimal legal slot count: top_k = 8, slots = 9.
        let geom = BankGeometry::new(1, 32, 8, 9, 64).unwrap();
        let mut policy = SelectiveCrossPassLru::new(geom, 3, vec![true]).unwrap();

        // Pass 0 picks 8 experts (one misses -> slot 0 protected, 8 experts pinned).
        let p0 = policy.plan_pass(0, &[0, 1, 2, 3, 4, 5, 6, 9]).unwrap();
        assert_eq!(p0.moves.len(), 1);
        assert_eq!(policy.pass_cursor(0), Some(1));

        // Pass 1 introduces 5 completely new misses alongside 3 hits: tight 9-slot capacity must
        // gracefully yield older pass 0 pins rather than failing with no unprotected victim.
        let p1 = policy.plan_pass(0, &[0, 1, 2, 10, 11, 12, 13, 14]).unwrap();
        assert_eq!(p1.moves.len(), 5);
        assert_eq!(policy.pass_cursor(0), Some(2));

        // Pass 2 completes the 3-pass cycle and resets cursor back to 0.
        let p2 = policy
            .plan_pass(0, &[0, 1, 10, 11, 15, 16, 17, 18])
            .unwrap();
        assert_eq!(p2.distinct, 8);
        assert_eq!(policy.pass_cursor(0), Some(0));

        // Verify reset_cycle clears mid-cycle pins.
        policy.plan_pass(0, &[0, 1, 2, 3, 4, 5, 6, 7]).unwrap();
        assert_eq!(policy.pass_cursor(0), Some(1));
        policy.reset_cycle();
        assert_eq!(policy.pass_cursor(0), Some(0));
    }

    #[test]
    fn selective_cross_pass_lru_admit_respects_pass0_pins_and_capacity() {
        let geom = BankGeometry::new(1, 32, 4, 10, 64).unwrap();
        let mut policy = SelectiveCrossPassLru::new(geom, 3, vec![true]).unwrap();

        let before = policy.slot_row(0).to_vec();
        assert!(policy.admit(1, &[0]).is_err());
        assert!(policy.admit(0, &[32]).is_err());
        assert_eq!(policy.slot_row(0), before.as_slice());
        assert_eq!(policy.pass_cursor(0), Some(0));

        policy.plan_pass(0, &[0, 1, 2, 3]).unwrap();
        assert_eq!(policy.pass_cursor(0), Some(1));

        // Admitting 6 cold experts places pass 0 pins 0..=3 at the LRU end without advancing cursor.
        let plan = policy.admit(0, &[10, 11, 12, 13, 14, 15]).unwrap();
        assert_eq!(plan.moves.len(), 6);
        assert_eq!(policy.pass_cursor(0), Some(1));
        for expert in [0usize, 1, 2, 3, 10, 11, 12, 13, 14, 15] {
            assert!(
                policy.slot_row(0)[expert] >= 0,
                "expected expert {expert} resident"
            );
        }

        // Admitting 4 more cold experts forces pinning to override LRU order: 0..=3 stay while
        // older unpinned admissions 10..=13 are evicted.
        let pinned_plan = policy.admit(0, &[16, 17, 18, 19]).unwrap();
        assert_eq!(pinned_plan.moves.len(), 4);
        assert_eq!(policy.pass_cursor(0), Some(1));
        for expert in [0usize, 1, 2, 3, 14, 15, 16, 17, 18, 19] {
            assert!(
                policy.slot_row(0)[expert] >= 0,
                "expected expert {expert} resident"
            );
        }
        for evicted in 10..=13usize {
            assert_eq!(
                policy.slot_row(0)[evicted],
                -1,
                "expected unpinned expert {evicted} evicted"
            );
        }

        // Admitting more than slot capacity keeps the newest 10 and yields pass 0 pins cleanly.
        let batch: Vec<u16> = (20..=30).collect();
        let over = policy.admit(0, &batch).unwrap();
        assert_eq!(over.moves.len(), 10);
        assert_eq!(policy.slot_row(0)[20], -1);
        for expert in 21..=30usize {
            assert!(
                policy.slot_row(0)[expert] >= 0,
                "expected expert {expert} resident"
            );
        }
    }
}
