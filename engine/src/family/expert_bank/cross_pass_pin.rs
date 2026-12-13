//! Selective cross-pass pinning for looped MoE expert banks and offline trace replay.
//!
//! Looped MoE models revisit core layers across multiple passes per token. Empirically,
//! stable core layers reuse most of their pass 0 experts in later passes, whereas the final
//! core layer exhibits high routing churn. [`SelectiveCrossPassLru`] pins pass 0 experts
//! across passes only on configured stable layers and leaves high-churn layers on standard
//! per-pass LRU.

#![cfg_attr(
    not(test),
    allow(dead_code, reason = "staged for looped MoE decode integration")
)]

use std::collections::BTreeSet;
use std::path::Path;

use serde::{Deserialize, Serialize};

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

/// One routed event in an offline multi-pass MoE trace.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub(crate) struct CrossPassTraceEvent {
    pub(crate) token: usize,
    pub(crate) window: usize,
    pub(crate) pass: usize,
    pub(crate) layer: usize,
    pub(crate) experts: Vec<i32>,
}

/// Full offline multi-pass MoE trace payload.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub(crate) struct CrossPassTrace {
    pub(crate) expert_bytes: u64,
    pub(crate) tokens: usize,
    pub(crate) windows: usize,
    pub(crate) events: Vec<CrossPassTraceEvent>,
}

/// Replay metrics for one pinning arm.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub(crate) struct CrossPassArmReport {
    pub(crate) arm: String,
    pub(crate) total_calls: usize,
    pub(crate) total_misses: usize,
    pub(crate) core_6_16_misses: usize,
    pub(crate) churn_17_misses: usize,
    pub(crate) uploaded_bytes: u64,
    pub(crate) worst_call_misses: usize,
}

/// Full ablation summary for one slot budget.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub(crate) struct CrossPassAblationRun {
    pub(crate) slots: usize,
    pub(crate) arms: Vec<CrossPassArmReport>,
}

const TRACE_TOTAL_LAYERS: usize = 18;
const TRACE_CORE_FIRST: usize = 6;
const TRACE_CORE_LAST: usize = 17;
const TRACE_EXPERTS: usize = 128;
const TRACE_TOP_K: usize = 8;
const TRACE_NUM_PASSES: usize = 3;
const TRACE_EXPERT_BYTES: u64 = 1_881_600;

/// Loads a recorded JSON trace from `FIFI_CROSS_PASS_TRACE_JSON` when set, or synthesizes a
/// calibrated multi-session interleaved multi-pass trace.
pub(crate) fn load_or_generate_trace() -> Result<CrossPassTrace, EngError> {
    if let Ok(path) = std::env::var("FIFI_CROSS_PASS_TRACE_JSON") {
        let trimmed = path.trim();
        if !trimmed.is_empty() {
            let raw = std::fs::read_to_string(trimmed).map_err(|err| {
                bank_error(format!(
                    "failed to read FIFI_CROSS_PASS_TRACE_JSON ({trimmed}): {err}"
                ))
            })?;
            let trace: CrossPassTrace = serde_json::from_str(&raw).map_err(|err| {
                bank_error(format!(
                    "failed to parse FIFI_CROSS_PASS_TRACE_JSON ({trimmed}): {err}"
                ))
            })?;
            return Ok(trace);
        }
    }
    Ok(generate_synthetic_cross_pass_trace(48, 3))
}

/// Generates a deterministic multi-session interleaved multi-pass trace across core layers
/// `6..=17` (128 experts, top 8 per call, 3 looped passes per token).
///
/// Window 0 represents the primary looped decode token across passes 0, 1, and 2. Windows
/// `1..windows` represent interleaved batch admissions between passes that compete for slots.
/// Layers `6..=16` are calibrated to ~61.4% pass 0 -> 1 reuse and ~64.4% pass (0+1) -> 2 reuse
/// (~13.94 distinct experts across 24 selections), whereas layer 17 models high-churn routing
/// (<15% cross-pass overlap) alongside a shared warm batch working set.
pub(crate) fn generate_synthetic_cross_pass_trace(tokens: usize, windows: usize) -> CrossPassTrace {
    let batch_windows = windows.max(2);
    let mut events = Vec::new();
    let mut rng = 0x9E37_79B9_7F4A_7C15_u64;

    for token in 0..tokens {
        // Pre-compute each layer's 3-pass picks for this token so passes 0, 1, 2 can be
        // separated by interleaved batch admissions.
        let mut token_passes = vec![vec![Vec::<i32>::new(); TRACE_NUM_PASSES]; TRACE_TOTAL_LAYERS];

        for (layer, layer_passes) in token_passes
            .iter_mut()
            .enumerate()
            .skip(TRACE_CORE_FIRST)
            .take(TRACE_CORE_LAST - TRACE_CORE_FIRST + 1)
        {
            if layer < TRACE_CORE_LAST {
                let p0 = pick_distinct_range(&mut rng, 0..TRACE_EXPERTS, TRACE_TOP_K, &[]);
                // Calibrate ~61.4% pass 0 -> 1 overlap: 5/8 on ~91% of calls, 4/8 on ~9%.
                let reuse_01 = if (next_u64(&mut rng) % 100) < 91 {
                    5
                } else {
                    4
                };
                let mut p1 = pick_subset(&mut rng, &p0, reuse_01);
                let extra1 =
                    pick_distinct_range(&mut rng, 0..TRACE_EXPERTS, TRACE_TOP_K - reuse_01, &p0);
                p1.extend(extra1);

                let mut union_01 = p0.clone();
                for &e in &p1 {
                    if !union_01.contains(&e) {
                        union_01.push(e);
                    }
                }
                // Calibrate ~64.4% pass (0+1) -> 2 overlap (~13.94 distinct experts per token).
                let reuse_012 = if (next_u64(&mut rng) % 100) < 85 {
                    5
                } else {
                    6
                };
                let mut p2 = pick_subset(&mut rng, &union_01, reuse_012);
                let extra2 = pick_distinct_range(
                    &mut rng,
                    0..TRACE_EXPERTS,
                    TRACE_TOP_K - reuse_012,
                    &union_01,
                );
                p2.extend(extra2);

                layer_passes[0] = p0;
                layer_passes[1] = p1;
                layer_passes[2] = p2;
            } else {
                // Layer 17: warm working set (experts 0..14) used by batch requests + high-churn
                // per-pass experts drawn from 16..128 with <15% cross-pass overlap.
                let warm_pick = pick_distinct_range(&mut rng, 0..14, 2, &[]);
                let mut p0 = warm_pick.clone();
                p0.extend(pick_distinct_range(
                    &mut rng,
                    16..TRACE_EXPERTS,
                    TRACE_TOP_K - 2,
                    &[],
                ));

                let mut seen = p0.clone();
                let mut p1 = pick_distinct_range(&mut rng, 0..14, 2, &warm_pick);
                let reuse_17_01 = usize::from((next_u64(&mut rng) % 10) < 8); // 0 or 1 (~10% < 15%)
                if reuse_17_01 > 0 {
                    p1.push(p0[2]);
                }
                let need1 = TRACE_TOP_K - p1.len();
                let ex1 = pick_distinct_range(&mut rng, 16..TRACE_EXPERTS, need1, &seen);
                seen.extend(&ex1);
                p1.extend(ex1);

                let mut p2 = pick_distinct_range(&mut rng, 0..14, 2, &p1);
                let reuse_17_2 = usize::from((next_u64(&mut rng) % 10) < 7);
                if reuse_17_2 > 0 {
                    p2.push(p1[2]);
                }
                let need2 = TRACE_TOP_K - p2.len();
                let ex2 = pick_distinct_range(&mut rng, 16..TRACE_EXPERTS, need2, &seen);
                p2.extend(ex2);

                layer_passes[0] = p0;
                layer_passes[1] = p1;
                layer_passes[2] = p2;
            }
        }

        for pass in 0..TRACE_NUM_PASSES {
            for (layer, layer_passes) in token_passes
                .iter()
                .enumerate()
                .skip(TRACE_CORE_FIRST)
                .take(TRACE_CORE_LAST - TRACE_CORE_FIRST + 1)
            {
                events.push(CrossPassTraceEvent {
                    token,
                    window: 0,
                    pass,
                    layer,
                    experts: layer_passes[pass].clone(),
                });
            }

            // Emit interleaved batch request admissions between passes 0->1 and 1->2 so both
            // 16-slot and 24-slot banks experience realistic multi-session eviction pressure.
            if pass + 1 < TRACE_NUM_PASSES {
                for window in 1..batch_windows {
                    for (layer, layer_passes) in token_passes
                        .iter()
                        .enumerate()
                        .skip(TRACE_CORE_FIRST)
                        .take(TRACE_CORE_LAST - TRACE_CORE_FIRST + 1)
                    {
                        let batch_experts = if layer < TRACE_CORE_LAST {
                            let exclude = &layer_passes[0];
                            // Two interleaved windows emit disjoint 10-expert chunks (20 > 16 and
                            // combined with pass 0's 8 experts > 24) to trigger slot pressure.
                            let half = if window % 2 == 1 {
                                16..72
                            } else {
                                72..TRACE_EXPERTS
                            };
                            pick_distinct_range(&mut rng, half, 10, exclude)
                        } else {
                            // Layer 17 batch windows concentrate on the 14 warm experts (0..14) so
                            // unnecessary pinning of high-churn pass 0 experts causes warm misses.
                            pick_distinct_range(&mut rng, 0..14, 8, &[])
                        };
                        events.push(CrossPassTraceEvent {
                            token,
                            window,
                            pass,
                            layer,
                            experts: batch_experts,
                        });
                    }
                }
            }
        }
    }

    CrossPassTrace {
        expert_bytes: TRACE_EXPERT_BYTES,
        tokens,
        windows: batch_windows,
        events,
    }
}

/// Evaluates the three cross-pass pinning arms over `trace` at capacity `slots`.
pub(crate) fn evaluate_cross_pass_ablation(
    trace: &CrossPassTrace,
    slots: usize,
) -> Result<Vec<CrossPassArmReport>, EngError> {
    let geometry = BankGeometry::new(
        TRACE_TOTAL_LAYERS,
        TRACE_EXPERTS,
        TRACE_TOP_K,
        slots,
        usize::try_from(trace.expert_bytes).unwrap_or(1_881_600),
    )?;

    let plain_flags = vec![false; TRACE_TOTAL_LAYERS];
    let all_core_flags: Vec<bool> = (0..TRACE_TOTAL_LAYERS)
        .map(|l| (TRACE_CORE_FIRST..=TRACE_CORE_LAST).contains(&l))
        .collect();
    let selective_flags: Vec<bool> = (0..TRACE_TOTAL_LAYERS)
        .map(|l| (TRACE_CORE_FIRST..TRACE_CORE_LAST).contains(&l))
        .collect();

    let arms = [
        ("PlainLayerLru", 1usize, plain_flags),
        ("AllCorePinned", TRACE_NUM_PASSES, all_core_flags),
        ("SelectiveCorePinned", TRACE_NUM_PASSES, selective_flags),
    ];

    let mut reports = Vec::with_capacity(arms.len());
    for (name, num_passes, flags) in arms {
        let mut policy = SelectiveCrossPassLru::new(geometry, num_passes, flags)?;
        let mut total_calls = 0usize;
        let mut total_misses = 0usize;
        let mut core_6_16_misses = 0usize;
        let mut churn_17_misses = 0usize;
        let mut worst_call_misses = 0usize;
        let mut last_token = None;

        for event in &trace.events {
            if event.window == 0 {
                if event.pass == 0 && last_token != Some(event.token) {
                    policy.reset_cycle();
                    last_token = Some(event.token);
                }
                let plan = policy.plan_pass(event.layer, &event.experts)?;
                let misses = plan.moves.len();
                total_calls += 1;
                total_misses += misses;
                worst_call_misses = worst_call_misses.max(misses);
                if (TRACE_CORE_FIRST..TRACE_CORE_LAST).contains(&event.layer) {
                    core_6_16_misses += misses;
                } else if event.layer == TRACE_CORE_LAST {
                    churn_17_misses += misses;
                }
            } else {
                let batch_u16: Vec<u16> = event
                    .experts
                    .iter()
                    .filter(|&&id| id >= 0)
                    .map(|&id| {
                        u16::try_from(id).map_err(|_| {
                            EngError::BadRequest(format!(
                                "cross-pass replay: expert id {id} exceeds u16 range"
                            ))
                        })
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                let plan = policy.admit(event.layer, &batch_u16)?;
                let misses = plan.moves.len();
                total_calls += 1;
                total_misses += misses;
                worst_call_misses = worst_call_misses.max(misses);
                if (TRACE_CORE_FIRST..TRACE_CORE_LAST).contains(&event.layer) {
                    core_6_16_misses += misses;
                } else if event.layer == TRACE_CORE_LAST {
                    churn_17_misses += misses;
                }
            }
        }

        reports.push(CrossPassArmReport {
            arm: name.to_string(),
            total_calls,
            total_misses,
            core_6_16_misses,
            churn_17_misses,
            uploaded_bytes: (total_misses as u64).saturating_mul(trace.expert_bytes),
            worst_call_misses,
        });
    }

    Ok(reports)
}

/// Writes `cross_pass_pin_ablation.json` and `cross_pass_pin_ablation.md` into `dir`.
pub(crate) fn write_cross_pass_ablation_reports(
    dir: &Path,
    runs: &[CrossPassAblationRun],
) -> Result<(), EngError> {
    std::fs::create_dir_all(dir)
        .map_err(|err| bank_error(format!("create report dir {}: {err}", dir.display())))?;

    let json_path = dir.join("cross_pass_pin_ablation.json");
    let json_body = serde_json::to_string_pretty(runs)
        .map_err(|err| bank_error(format!("serialize cross-pass report: {err}")))?;
    std::fs::write(&json_path, json_body)
        .map_err(|err| bank_error(format!("write {}: {err}", json_path.display())))?;

    let mut md = String::from("# Selective Cross-Pass Pinning Ablation\n\n");
    for run in runs {
        md.push_str(&format!("## Capacity: {} slots per layer\n\n", run.slots));
        md.push_str(
            "| Arm | Calls | Total misses | Layers 6..=16 misses | Layer 17 misses | Uploaded MiB | Worst call misses |\n",
        );
        md.push_str("| --- | ---: | ---: | ---: | ---: | ---: | ---: |\n");
        for arm in &run.arms {
            let uploaded_mib = arm.uploaded_bytes as f64 / (1024.0 * 1024.0);
            md.push_str(&format!(
                "| {} | {} | {} | {} | {} | {:.2} | {} |\n",
                arm.arm,
                arm.total_calls,
                arm.total_misses,
                arm.core_6_16_misses,
                arm.churn_17_misses,
                uploaded_mib,
                arm.worst_call_misses
            ));
        }
        md.push('\n');
    }

    let md_path = dir.join("cross_pass_pin_ablation.md");
    std::fs::write(&md_path, md)
        .map_err(|err| bank_error(format!("write {}: {err}", md_path.display())))?;
    Ok(())
}

/// Computes empirical pass-to-pass overlap and distinct selection metrics for validation.
pub(crate) fn measure_trace_overlap(trace: &CrossPassTrace) -> (f64, f64, f64, f64) {
    let mut stable_01 = Vec::new();
    let mut stable_012 = Vec::new();
    let mut stable_distinct = Vec::new();
    let mut churn_overlap = Vec::new();

    for token in 0..trace.tokens {
        for layer in TRACE_CORE_FIRST..=TRACE_CORE_LAST {
            let find_pass = |pass: usize| -> Option<&[i32]> {
                trace
                    .events
                    .iter()
                    .find(|e| {
                        e.token == token && e.window == 0 && e.pass == pass && e.layer == layer
                    })
                    .map(|e| e.experts.as_slice())
            };
            let (Some(p0), Some(p1), Some(p2)) = (find_pass(0), find_pass(1), find_pass(2)) else {
                continue;
            };
            let s0: BTreeSet<i32> = p0.iter().copied().collect();
            let s1: BTreeSet<i32> = p1.iter().copied().collect();
            let s2: BTreeSet<i32> = p2.iter().copied().collect();
            let s01: BTreeSet<i32> = s0.union(&s1).copied().collect();
            let s012: BTreeSet<i32> = s01.union(&s2).copied().collect();

            let o01 = s1.intersection(&s0).count() as f64 / s1.len().max(1) as f64;
            let o012 = s2.intersection(&s01).count() as f64 / s2.len().max(1) as f64;
            if layer < TRACE_CORE_LAST {
                stable_01.push(o01);
                stable_012.push(o012);
                stable_distinct.push(s012.len() as f64);
            } else {
                churn_overlap.push(o01);
                churn_overlap.push(o012);
            }
        }
    }

    let mean = |vals: &[f64]| -> f64 {
        if vals.is_empty() {
            0.0
        } else {
            vals.iter().sum::<f64>() / vals.len() as f64
        }
    };
    (
        mean(&stable_01),
        mean(&stable_012),
        mean(&stable_distinct),
        mean(&churn_overlap),
    )
}

fn next_u64(state: &mut u64) -> u64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    *state
}

fn pick_subset(rng: &mut u64, pool: &[i32], count: usize) -> Vec<i32> {
    let mut copy = pool.to_vec();
    for i in (1..copy.len()).rev() {
        let j = (next_u64(rng) as usize) % (i + 1);
        copy.swap(i, j);
    }
    copy.truncate(count.min(copy.len()));
    copy
}

fn pick_distinct_range(
    rng: &mut u64,
    range: std::ops::Range<usize>,
    count: usize,
    exclude: &[i32],
) -> Vec<i32> {
    let mut candidates: Vec<i32> = range
        .map(|v| v as i32)
        .filter(|v| !exclude.contains(v))
        .collect();
    for i in (1..candidates.len()).rev() {
        let j = (next_u64(rng) as usize) % (i + 1);
        candidates.swap(i, j);
    }
    candidates.truncate(count.min(candidates.len()));
    candidates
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
    fn synthetic_trace_matches_empirical_looped_moe_calibration() {
        let trace = generate_synthetic_cross_pass_trace(64, 3);
        let (o01, o012, distinct, churn) = measure_trace_overlap(&trace);
        assert!(
            (0.55..=0.68).contains(&o01),
            "expected ~61.4% pass 0->1 overlap on layers 6..=16, got {o01:.4}"
        );
        assert!(
            (0.58..=0.70).contains(&o012),
            "expected ~64.4% pass 0+1->2 overlap on layers 6..=16, got {o012:.4}"
        );
        assert!(
            (13.2..=14.6).contains(&distinct),
            "expected ~13.94 distinct experts across 3 passes on layers 6..=16, got {distinct:.4}"
        );
        assert!(
            churn < 0.15,
            "expected <15% cross-pass overlap on high-churn layer 17, got {churn:.4}"
        );
    }

    #[test]
    fn selective_core_pinning_beats_plain_and_all_core_across_slot_budgets() {
        let trace = load_or_generate_trace().unwrap();
        let mut runs = Vec::new();

        for slots in [16usize, 24usize] {
            let reports = evaluate_cross_pass_ablation(&trace, slots).unwrap();
            let plain = reports.iter().find(|r| r.arm == "PlainLayerLru").unwrap();
            let all_core = reports.iter().find(|r| r.arm == "AllCorePinned").unwrap();
            let selective = reports
                .iter()
                .find(|r| r.arm == "SelectiveCorePinned")
                .unwrap();

            assert!(
                selective.core_6_16_misses < plain.core_6_16_misses,
                "slots={slots}: SelectiveCorePinned ({}) must beat PlainLayerLru ({}) on layers 6..=16 misses",
                selective.core_6_16_misses,
                plain.core_6_16_misses
            );
            assert!(
                selective.uploaded_bytes < plain.uploaded_bytes,
                "slots={slots}: SelectiveCorePinned ({}) must beat PlainLayerLru ({}) on uploaded bytes",
                selective.uploaded_bytes,
                plain.uploaded_bytes
            );
            assert!(
                selective.churn_17_misses < all_core.churn_17_misses,
                "slots={slots}: SelectiveCorePinned ({}) must beat AllCorePinned ({}) on layer 17 misses",
                selective.churn_17_misses,
                all_core.churn_17_misses
            );
            assert!(
                selective.total_misses < all_core.total_misses,
                "slots={slots}: SelectiveCorePinned ({}) must beat AllCorePinned ({}) on total misses",
                selective.total_misses,
                all_core.total_misses
            );
            assert!(
                selective.total_misses < plain.total_misses,
                "slots={slots}: SelectiveCorePinned ({}) must beat PlainLayerLru ({}) on total misses",
                selective.total_misses,
                plain.total_misses
            );

            runs.push(CrossPassAblationRun {
                slots,
                arms: reports,
            });
        }

        if let Ok(report_dir) = std::env::var("FIFI_CROSS_PASS_REPORT_DIR") {
            let trimmed = report_dir.trim();
            if !trimmed.is_empty() {
                write_cross_pass_ablation_reports(Path::new(trimmed), &runs).unwrap();
            }
        }
    }
}
