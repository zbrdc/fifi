//! Property campaign for the pure tier planner (`plan_vram` and joint tier fitting).
//!
//! The reference model recomputes the split by maximality loops instead of reusing the
//! production division arithmetic. The loops pick the largest KV position count whose bytes
//! fit beside the minimum bank. Then they pick the largest whole-slot bank that fits beside
//! the chosen KV bytes. Structural budget invariants are checked independently of the
//! reference plan.

use std::cell::RefCell;

use proptest::prelude::*;
use proptest::test_runner::{Config, RngSeed, TestCaseError, TestError, TestRunner};

use crate::family::device_budget::KvPlan;
use crate::family::tier_budget::{
    BudgetError, ExpertSize, JointTieredMode, TieredFitInput, TieredFitPlan, VramBudget, VramPlan,
    plan_tiered_banks_and_staging, plan_vram,
};

use super::digest::SequenceDigest;
use super::report::{PropertyRun, bounded_cases, replay_hint, seed_for, started};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PlanInput {
    usable: u64,
    non_expert: u64,
    state: u64,
    arena: u64,
    desktop_reserve: u64,
    positions: u64,
    bytes_per_position: u64,
    expert_bytes: u64,
    layers: usize,
    min_slots: usize,
    host_kv_allowed: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct RefPlan {
    kv_vram_positions: u64,
    kv_host_positions: u64,
    bank_slots_per_layer: usize,
    bank_bytes: u64,
    vram_left: u64,
}

fn bad(what: &str) -> BudgetError {
    BudgetError::BadInput(String::from(what))
}

fn reference_vram(input: &PlanInput) -> Result<RefPlan, BudgetError> {
    if input.bytes_per_position == 0 {
        return Err(bad("reference: kv bytes_per_position must be nonzero"));
    }
    if input.expert_bytes == 0 {
        return Err(bad("reference: expert bytes must be nonzero"));
    }
    if input.layers == 0 {
        return Err(bad("reference: expert layers must be nonzero"));
    }
    let layers = u64::try_from(input.layers).map_err(|_| bad("reference: layers overflow"))?;
    let slot_cost = input
        .expert_bytes
        .checked_mul(layers)
        .ok_or_else(|| bad("reference: expert bytes * layers overflow"))?;
    let min_bank = (input.min_slots as u64)
        .checked_mul(slot_cost)
        .ok_or_else(|| bad("reference: minimum bank overflow"))?;
    let commitments = input
        .non_expert
        .checked_add(input.state)
        .and_then(|sum| sum.checked_add(input.arena))
        .and_then(|sum| sum.checked_add(input.desktop_reserve))
        .ok_or_else(|| bad("reference: commitments overflow"))?;
    let free = input
        .usable
        .checked_sub(commitments)
        .ok_or(BudgetError::Overcommitted {
            what: "reference: vram commitments",
            needed: commitments,
            available: input.usable,
        })?;
    if min_bank > free {
        return Err(BudgetError::Overcommitted {
            what: "reference: minimum expert bank",
            needed: min_bank,
            available: free,
        });
    }
    let kv_bytes = input
        .positions
        .checked_mul(input.bytes_per_position)
        .ok_or_else(|| bad("reference: kv bytes overflow"))?;
    let kv_budget = free - min_bank;

    // Maximal whole KV positions that fit beside the minimum bank.
    let mut kv_vram_positions = 0u64;
    while kv_vram_positions < input.positions {
        let next = kv_vram_positions + 1;
        match next.checked_mul(input.bytes_per_position) {
            Some(bytes) if bytes <= kv_budget => kv_vram_positions = next,
            _ => break,
        }
    }
    let kv_vram_bytes = kv_vram_positions
        .checked_mul(input.bytes_per_position)
        .ok_or_else(|| bad("reference: vram kv bytes overflow"))?;
    let kv_host_positions = input.positions - kv_vram_positions;
    let host_bytes = kv_host_positions
        .checked_mul(input.bytes_per_position)
        .ok_or_else(|| bad("reference: host kv bytes overflow"))?;
    if host_bytes > input.host_kv_allowed {
        return Err(BudgetError::KvDoesNotFit {
            kv_bytes,
            vram_for_kv: kv_vram_bytes,
            host_allowed: input.host_kv_allowed,
        });
    }

    // Maximal whole bank slots that fit beside the chosen KV bytes.
    let bank_free = free - kv_vram_bytes;
    let mut bank_slots = 0u64;
    loop {
        let next = bank_slots + 1;
        match next.checked_mul(slot_cost) {
            Some(bytes) if bytes <= bank_free => bank_slots = next,
            _ => break,
        }
    }
    let bank_bytes = bank_slots
        .checked_mul(slot_cost)
        .ok_or_else(|| bad("reference: bank bytes overflow"))?;
    let bank_slots_per_layer =
        usize::try_from(bank_slots).map_err(|_| bad("reference: bank slots overflow usize"))?;
    Ok(RefPlan {
        kv_vram_positions,
        kv_host_positions,
        bank_slots_per_layer,
        bank_bytes,
        vram_left: bank_free - bank_bytes,
    })
}

fn errors_equivalent(actual: &BudgetError, expected: &BudgetError) -> bool {
    match (actual, expected) {
        (BudgetError::BadInput(_), BudgetError::BadInput(_)) => true,
        (
            BudgetError::Overcommitted {
                needed: actual_needed,
                available: actual_available,
                ..
            },
            BudgetError::Overcommitted {
                needed: expected_needed,
                available: expected_available,
                ..
            },
        ) => actual_needed == expected_needed && actual_available == expected_available,
        (
            BudgetError::KvDoesNotFit {
                kv_bytes: actual_kv,
                vram_for_kv: actual_vram,
                host_allowed: actual_host,
            },
            BudgetError::KvDoesNotFit {
                kv_bytes: expected_kv,
                vram_for_kv: expected_vram,
                host_allowed: expected_host,
            },
        ) => {
            actual_kv == expected_kv && actual_vram == expected_vram && actual_host == expected_host
        }
        _ => false,
    }
}

fn check_vram_plan(input: &PlanInput, plan: &VramPlan) -> Result<(), String> {
    let layers = u64::try_from(input.layers).map_err(|_| "layers overflow".to_owned())?;
    let slot_cost = input
        .expert_bytes
        .checked_mul(layers)
        .ok_or_else(|| "slot cost overflow".to_owned())?;
    let commitments = input
        .non_expert
        .checked_add(input.state)
        .and_then(|sum| sum.checked_add(input.arena))
        .and_then(|sum| sum.checked_add(input.desktop_reserve))
        .ok_or_else(|| "commitments overflow".to_owned())?;
    let free = input
        .usable
        .checked_sub(commitments)
        .ok_or_else(|| "plan accepted an overcommitted budget".to_owned())?;
    let min_bank = (input.min_slots as u64)
        .checked_mul(slot_cost)
        .ok_or_else(|| "minimum bank overflow".to_owned())?;
    if min_bank > free {
        return Err("plan accepted a budget below the minimum bank".to_owned());
    }
    if plan.kv_vram_positions.checked_add(plan.kv_host_positions) != Some(input.positions) {
        return Err(format!(
            "KV split {} + {} != {}",
            plan.kv_vram_positions, plan.kv_host_positions, input.positions
        ));
    }
    let kv_vram_bytes = plan
        .kv_vram_positions
        .checked_mul(input.bytes_per_position)
        .ok_or_else(|| "VRAM KV bytes overflow".to_owned())?;
    if kv_vram_bytes > free - min_bank {
        return Err("VRAM KV bytes consume the minimum bank".to_owned());
    }
    if plan.kv_vram_positions < input.positions {
        let next = plan.kv_vram_positions + 1;
        if let Some(bytes) = next.checked_mul(input.bytes_per_position)
            && bytes <= free - min_bank
        {
            return Err("VRAM KV positions are not maximal".to_owned());
        }
    }
    let host_bytes = plan
        .kv_host_positions
        .checked_mul(input.bytes_per_position)
        .ok_or_else(|| "host KV bytes overflow".to_owned())?;
    if host_bytes > input.host_kv_allowed {
        return Err(format!(
            "host KV bytes {host_bytes} exceed allowance {}",
            input.host_kv_allowed
        ));
    }
    if (plan.bank_slots_per_layer as u64) < input.min_slots as u64 {
        return Err(format!(
            "bank slots {} below minimum {}",
            plan.bank_slots_per_layer, input.min_slots
        ));
    }
    let expected_bank_bytes = (plan.bank_slots_per_layer as u64)
        .checked_mul(slot_cost)
        .ok_or_else(|| "bank bytes overflow".to_owned())?;
    if plan.bank_bytes != expected_bank_bytes {
        return Err(format!(
            "bank bytes {} != slots * slot cost {expected_bank_bytes}",
            plan.bank_bytes
        ));
    }
    if plan.vram_left >= slot_cost {
        return Err(format!(
            "VRAM left {} still fits another slot of {slot_cost}",
            plan.vram_left
        ));
    }
    let total = kv_vram_bytes
        .checked_add(plan.bank_bytes)
        .and_then(|sum| sum.checked_add(plan.vram_left))
        .ok_or_else(|| "VRAM total overflow".to_owned())?;
    if total != free {
        return Err(format!("KV + bank + left {total} != free VRAM {free}"));
    }
    let expected_left = (free - kv_vram_bytes) % slot_cost;
    if plan.vram_left != expected_left {
        return Err(format!(
            "VRAM left {} != floor remainder {expected_left}",
            plan.vram_left
        ));
    }
    Ok(())
}

fn reference_cold_fit(
    spare: u64,
    unit_bytes: u64,
    cold_min_slots: usize,
    cold_target_slots: usize,
) -> Result<(usize, u64), BudgetError> {
    if cold_target_slots < cold_min_slots || unit_bytes == 0 || spare == 0 {
        return Ok((0, 0));
    }
    let slots = (spare / unit_bytes).min(cold_target_slots as u64);
    if slots < cold_min_slots as u64 {
        return Ok((0, 0));
    }
    let bytes = slots
        .checked_mul(unit_bytes)
        .ok_or_else(|| bad("reference: cold staging bytes overflow"))?;
    Ok((
        usize::try_from(slots).map_err(|_| bad("reference: cold slots overflow"))?,
        bytes,
    ))
}

fn reference_fit_hot(input: &TieredFitInput, non_expert: u64) -> Result<usize, BudgetError> {
    let reference = reference_vram(&PlanInput {
        usable: input.free_bytes,
        non_expert,
        state: 0,
        arena: 0,
        desktop_reserve: input.reserve_bytes,
        positions: 0,
        bytes_per_position: 1,
        expert_bytes: input.slot_bytes_per_layer,
        layers: input.layers,
        min_slots: input.min_slots,
        host_kv_allowed: 0,
    })?;
    Ok(if input.exact_slots {
        input.min_slots
    } else {
        reference.bank_slots_per_layer.min(input.max_experts)
    })
}

fn reference_tiered(
    input: &TieredFitInput,
    mode: JointTieredMode,
) -> Result<TieredFitPlan, BudgetError> {
    if input.min_slots == 0 || input.min_slots > input.max_experts {
        return Err(bad("reference: min_slots must be in 1..=max_experts"));
    }
    let layers = u64::try_from(input.layers).map_err(|_| bad("reference: layers overflow"))?;
    let slot_cost = layers
        .checked_mul(input.slot_bytes_per_layer)
        .ok_or_else(|| bad("reference: slot cost overflow"))?;

    let (slots_per_layer, cold_slots, cold_bytes) = match mode {
        JointTieredMode::Legacy => {
            let min_bank = (input.min_slots as u64)
                .checked_mul(slot_cost)
                .ok_or_else(|| bad("reference: minimum bank overflow"))?;
            let spare = input
                .free_bytes
                .saturating_sub(input.reserve_bytes)
                .saturating_sub(min_bank);
            let selector_unit = input.legacy_cold_unit_bytes.max(1);
            let (selected_cold, _) = reference_cold_fit(
                spare,
                selector_unit,
                input.cold_min_slots,
                input.cold_target_slots,
            )?;
            let cold_bytes = if selected_cold >= input.cold_min_slots {
                (selected_cold as u64)
                    .checked_mul(input.cold_unit_bytes)
                    .ok_or_else(|| bad("reference: cold staging bytes overflow"))?
            } else {
                0
            };
            let hot_slots = reference_fit_hot(input, cold_bytes)?;
            (
                hot_slots,
                if hot_slots >= input.min_slots {
                    selected_cold
                } else {
                    0
                },
                cold_bytes,
            )
        }
        JointTieredMode::HotFirst => {
            let hot_slots = reference_fit_hot(input, 0)?;
            let hot_bytes = (hot_slots as u64)
                .checked_mul(slot_cost)
                .ok_or_else(|| bad("reference: hot bank bytes overflow"))?;
            let spare = input
                .free_bytes
                .saturating_sub(input.reserve_bytes)
                .saturating_sub(hot_bytes);
            let (cold_slots, cold_bytes) = reference_cold_fit(
                spare,
                input.cold_unit_bytes,
                input.cold_min_slots,
                input.cold_target_slots,
            )?;
            (hot_slots, cold_slots, cold_bytes)
        }
        JointTieredMode::ColdTarget => {
            let full_hot = reference_fit_hot(input, 0)?;
            let full_hot_bytes = (full_hot as u64)
                .checked_mul(slot_cost)
                .ok_or_else(|| bad("reference: hot bank bytes overflow"))?;
            if input.exact_slots || full_hot == input.max_experts {
                let spare = input
                    .free_bytes
                    .saturating_sub(input.reserve_bytes)
                    .saturating_sub(full_hot_bytes);
                let (cold_slots, cold_bytes) = reference_cold_fit(
                    spare,
                    input.cold_unit_bytes,
                    input.cold_min_slots,
                    input.cold_target_slots,
                )?;
                (full_hot, cold_slots, cold_bytes)
            } else {
                let min_bank = (input.min_slots as u64)
                    .checked_mul(slot_cost)
                    .ok_or_else(|| bad("reference: minimum bank overflow"))?;
                let room_above_min = input
                    .free_bytes
                    .saturating_sub(input.reserve_bytes)
                    .saturating_sub(min_bank);
                let (cold_slots, cold_bytes) = reference_cold_fit(
                    room_above_min,
                    input.cold_unit_bytes,
                    input.cold_min_slots,
                    input.cold_target_slots,
                )?;
                let hot_slots = reference_fit_hot(input, cold_bytes)?;
                (hot_slots, cold_slots, cold_bytes)
            }
        }
    };

    let bank_bytes = (slots_per_layer as u64)
        .checked_mul(slot_cost)
        .ok_or_else(|| bad("reference: hot bank bytes overflow"))?;
    let unallocated = input
        .free_bytes
        .saturating_sub(input.reserve_bytes)
        .saturating_sub(bank_bytes)
        .saturating_sub(cold_bytes);
    Ok(TieredFitPlan {
        slots_per_layer,
        bank_bytes,
        cold_slots,
        cold_bytes,
        reserve_bytes: input.reserve_bytes,
        unallocated_vram_bytes: unallocated,
    })
}

fn check_tiered_plan(input: &TieredFitInput, plan: &TieredFitPlan) -> Result<(), String> {
    let layers = u64::try_from(input.layers).map_err(|_| "layers overflow".to_owned())?;
    let slot_cost = input
        .slot_bytes_per_layer
        .checked_mul(layers)
        .ok_or_else(|| "slot cost overflow".to_owned())?;
    let expected_bank = (plan.slots_per_layer as u64)
        .checked_mul(slot_cost)
        .ok_or_else(|| "bank bytes overflow".to_owned())?;
    if plan.bank_bytes != expected_bank {
        return Err(format!(
            "bank bytes {} != slots * slot cost {expected_bank}",
            plan.bank_bytes
        ));
    }
    let expected_cold = (plan.cold_slots as u64)
        .checked_mul(input.cold_unit_bytes)
        .ok_or_else(|| "cold bytes overflow".to_owned())?;
    if plan.cold_bytes != expected_cold {
        return Err(format!(
            "cold bytes {} != cold slots * cold unit {expected_cold}",
            plan.cold_bytes
        ));
    }
    if plan.cold_slots > input.cold_target_slots {
        return Err(format!(
            "cold slots {} exceed target {}",
            plan.cold_slots, input.cold_target_slots
        ));
    }
    if plan.cold_slots != 0 && plan.cold_slots < input.cold_min_slots {
        return Err(format!(
            "cold slots {} are nonzero but below minimum {}",
            plan.cold_slots, input.cold_min_slots
        ));
    }
    if plan.slots_per_layer < input.min_slots {
        return Err(format!(
            "hot slots {} below minimum {}",
            plan.slots_per_layer, input.min_slots
        ));
    }
    if plan.slots_per_layer > input.max_experts {
        return Err(format!(
            "hot slots {} exceed max experts {}",
            plan.slots_per_layer, input.max_experts
        ));
    }
    if plan.reserve_bytes != input.reserve_bytes {
        return Err(format!(
            "reserve {} != requested {}",
            plan.reserve_bytes, input.reserve_bytes
        ));
    }
    let total = plan
        .reserve_bytes
        .checked_add(plan.bank_bytes)
        .and_then(|sum| sum.checked_add(plan.cold_bytes))
        .ok_or_else(|| "plan total overflow".to_owned())?;
    if total > input.free_bytes {
        return Err(format!(
            "reserve + bank + cold {total} exceed free VRAM {}",
            input.free_bytes
        ));
    }
    let expected_unallocated = input.free_bytes - total;
    if plan.unallocated_vram_bytes != expected_unallocated {
        return Err(format!(
            "unallocated {} != free - total {expected_unallocated}",
            plan.unallocated_vram_bytes
        ));
    }
    Ok(())
}

fn plan_input_strategy() -> impl Strategy<Value = PlanInput> {
    (
        0u64..=4096,
        0u64..=1024,
        0u64..=1024,
        0u64..=1024,
        0u64..=1024,
        0u64..=64,
        0u64..=64,
        0u64..=256,
        0usize..=8,
        0usize..=8,
        0u64..=4096,
    )
        .prop_map(
            |(
                usable,
                non_expert,
                state,
                arena,
                desktop_reserve,
                positions,
                bytes_per_position,
                expert_bytes,
                layers,
                min_slots,
                host_kv_allowed,
            )| PlanInput {
                usable,
                non_expert,
                state,
                arena,
                desktop_reserve,
                positions,
                bytes_per_position,
                expert_bytes,
                layers,
                min_slots,
                host_kv_allowed,
            },
        )
}

fn tiered_input_strategy() -> impl Strategy<Value = TieredFitInput> {
    (
        0u64..=4096,
        0u64..=1024,
        0u64..=128,
        0usize..=8,
        0usize..=8,
        1usize..=8,
        any::<bool>(),
        0u64..=128,
        0u64..=128,
        0usize..=4,
        0usize..=8,
    )
        .prop_map(
            |(
                free_bytes,
                reserve_bytes,
                slot_bytes_per_layer,
                layers,
                min_slots,
                max_experts,
                exact_slots,
                cold_unit_bytes,
                legacy_cold_unit_bytes,
                cold_min_slots,
                cold_target_slots,
            )| TieredFitInput {
                free_bytes,
                reserve_bytes,
                slot_bytes_per_layer,
                layers,
                min_slots,
                max_experts,
                exact_slots,
                cold_unit_bytes,
                legacy_cold_unit_bytes,
                cold_min_slots,
                cold_target_slots,
            },
        )
}

fn run_vram_campaign(cases: u32) -> [u64; 4] {
    let name = "tier_plan.vram";
    let seed = seed_for(name);
    let started = started();
    let config = Config {
        cases,
        rng_seed: RngSeed::Fixed(seed),
        failure_persistence: None,
        max_shrink_iters: 4096,
        ..Config::default()
    };
    let mut runner = TestRunner::new(config);
    let outcomes = std::cell::Cell::new([0u64; 4]);
    let digest = RefCell::new(SequenceDigest::new());
    let result = runner.run(&plan_input_strategy(), |input| {
        digest.borrow_mut().add(&input);
        let production = plan_vram(
            &VramBudget {
                usable: input.usable,
                non_expert: input.non_expert,
                state: input.state,
                arena: input.arena,
                desktop_reserve: input.desktop_reserve,
            },
            &KvPlan {
                positions: input.positions,
                bytes_per_position: input.bytes_per_position,
            },
            &ExpertSize {
                bytes: input.expert_bytes,
                layers: input.layers,
            },
            input.min_slots,
            input.host_kv_allowed,
        );
        let outcome = match &production {
            Ok(_) => 0,
            Err(BudgetError::Overcommitted { .. }) => 1,
            Err(BudgetError::KvDoesNotFit { .. }) => 2,
            Err(BudgetError::BadInput(_)) => 3,
        };
        {
            let mut counts = outcomes.get();
            counts[outcome] += 1;
            outcomes.set(counts);
        }
        let reference = reference_vram(&input);
        match (production, reference) {
            (Ok(plan), Ok(expected)) => {
                let expected = VramPlan {
                    kv_vram_positions: expected.kv_vram_positions,
                    kv_host_positions: expected.kv_host_positions,
                    bank_slots_per_layer: expected.bank_slots_per_layer,
                    bank_bytes: expected.bank_bytes,
                    vram_left: expected.vram_left,
                };
                if plan != expected {
                    return Err(TestCaseError::fail(format!(
                        "plan_vram mismatch for {input:?}: production={plan:?} reference={expected:?}"
                    )));
                }
                check_vram_plan(&input, &plan).map_err(TestCaseError::fail)
            }
            (Err(actual), Err(expected)) => {
                if errors_equivalent(&actual, &expected) {
                    Ok(())
                } else {
                    Err(TestCaseError::fail(format!(
                        "plan_vram error mismatch for {input:?}: production={actual:?} reference={expected:?}"
                    )))
                }
            }
            (production, reference) => Err(TestCaseError::fail(format!(
                "plan_vram outcome mismatch for {input:?}: production={production:?} reference={reference:?}"
            ))),
        }
    });
    let elapsed = started.elapsed();
    let counts = outcomes.get();
    let digest = digest.into_inner().finish();
    let mut run = PropertyRun::new(
        name,
        seed,
        cases,
        elapsed,
        [
            ("ok", counts[0]),
            ("overcommitted", counts[1]),
            ("kv_does_not_fit", counts[2]),
            ("bad_input", counts[3]),
        ]
        .into_iter()
        .collect(),
    );
    run.sequence_digest = digest;
    run.result = if result.is_ok() { "ok" } else { "fail" };
    run.finish();
    match result {
        Ok(()) => counts,
        Err(TestError::Abort(reason)) => panic!("property {name} aborted: {reason}"),
        Err(TestError::Fail(reason, minimal)) => panic!(
            "property {name} failed: {reason}\nminimal input: {minimal:#?}\n{}",
            replay_hint(name, seed, &minimal)
        ),
    }
}

fn run_tiered_campaign(cases: u32) -> [u64; 3] {
    let name = "tier_plan.joint";
    let seed = seed_for(name);
    let started = started();
    let config = Config {
        cases,
        rng_seed: RngSeed::Fixed(seed),
        failure_persistence: None,
        max_shrink_iters: 4096,
        ..Config::default()
    };
    let mut runner = TestRunner::new(config);
    let coverage = std::cell::Cell::new([0u64; 3]);
    let digest = RefCell::new(SequenceDigest::new());
    let result = runner.run(&(tiered_input_strategy(), 0u8..3), |(input, mode_byte)| {
        let mode = match mode_byte % 3 {
            0 => JointTieredMode::Legacy,
            1 => JointTieredMode::HotFirst,
            _ => JointTieredMode::ColdTarget,
        };
        {
            let mut counts = coverage.get();
            counts[mode_byte as usize % 3] += 1;
            coverage.set(counts);
        }
        digest.borrow_mut().add(&(&input, mode));
        let production = plan_tiered_banks_and_staging(&input, mode);
        let reference = reference_tiered(&input, mode);
        match (production, reference) {
            (Ok(plan), Ok(expected)) => {
                if plan != expected {
                    return Err(TestCaseError::fail(format!(
                        "joint plan mismatch for {input:?} {mode:?}: production={plan:?} reference={expected:?}"
                    )));
                }
                check_tiered_plan(&input, &plan).map_err(TestCaseError::fail)
            }
            (Err(actual), Err(expected)) => {
                if errors_equivalent(&actual, &expected) {
                    Ok(())
                } else {
                    Err(TestCaseError::fail(format!(
                        "joint error mismatch for {input:?} {mode:?}: production={actual:?} reference={expected:?}"
                    )))
                }
            }
            (production, reference) => Err(TestCaseError::fail(format!(
                "joint outcome mismatch for {input:?} {mode:?}: production={production:?} reference={reference:?}"
            ))),
        }
    });
    let elapsed = started.elapsed();
    let counts = coverage.get();
    let digest = digest.into_inner().finish();
    let mut run = PropertyRun::new(
        name,
        seed,
        cases,
        elapsed,
        [
            ("legacy", counts[0]),
            ("hot_first", counts[1]),
            ("cold_target", counts[2]),
        ]
        .into_iter()
        .collect(),
    );
    run.sequence_digest = digest;
    run.result = if result.is_ok() { "ok" } else { "fail" };
    run.finish();
    match result {
        Ok(()) => counts,
        Err(TestError::Abort(reason)) => panic!("property {name} aborted: {reason}"),
        Err(TestError::Fail(reason, minimal)) => panic!(
            "property {name} failed: {reason}\nminimal input: {minimal:#?}\n{}",
            replay_hint(name, seed, &minimal)
        ),
    }
}

#[test]
fn plan_vram_matches_reference_and_preserves_budget_invariants() {
    let coverage = run_vram_campaign(bounded_cases());
    for (index, name) in ["ok", "overcommitted", "kv_does_not_fit", "bad_input"]
        .iter()
        .enumerate()
    {
        assert!(coverage[index] > 0, "outcome {name} was never generated");
    }
}

#[test]
fn joint_tier_fit_matches_reference_and_preserves_budget_invariants() {
    let coverage = run_tiered_campaign(bounded_cases());
    for (mode, count) in ["legacy", "hot_first", "cold_target"].iter().zip(coverage) {
        assert!(count > 0, "mode {mode} was never generated");
    }
}

#[test]
fn extended_tier_plan_campaign_is_opt_in() {
    if std::env::var_os("FIFI_PROPERTY_EXTENDED").is_none() {
        return;
    }
    let _ = run_vram_campaign(super::report::extended_cases());
    let _ = run_tiered_campaign(super::report::extended_cases());
}

#[test]
fn directed_tier_plan_arithmetic_boundaries_are_covered() {
    let cases = [
        // Minimum bank cannot fit at all.
        PlanInput {
            usable: 0,
            non_expert: 0,
            state: 0,
            arena: 0,
            desktop_reserve: 0,
            positions: 0,
            bytes_per_position: 1,
            expert_bytes: 1,
            layers: 1,
            min_slots: 1,
            host_kv_allowed: 0,
        },
        // One byte of free VRAM fits exactly one one-byte slot.
        PlanInput {
            usable: 1,
            non_expert: 0,
            state: 0,
            arena: 0,
            desktop_reserve: 0,
            positions: 0,
            bytes_per_position: 1,
            expert_bytes: 1,
            layers: 1,
            min_slots: 1,
            host_kv_allowed: 0,
        },
        // KV byte product overflows u64.
        PlanInput {
            usable: 8,
            non_expert: 0,
            state: 0,
            arena: 0,
            desktop_reserve: 0,
            positions: 2,
            bytes_per_position: u64::MAX,
            expert_bytes: 1,
            layers: 1,
            min_slots: 1,
            host_kv_allowed: 0,
        },
        // Slot cost overflows u64.
        PlanInput {
            usable: 8,
            non_expert: 0,
            state: 0,
            arena: 0,
            desktop_reserve: 0,
            positions: 0,
            bytes_per_position: 1,
            expert_bytes: u64::MAX,
            layers: 2,
            min_slots: 1,
            host_kv_allowed: 0,
        },
        // Commitment sum overflows u64.
        PlanInput {
            usable: u64::MAX,
            non_expert: u64::MAX,
            state: 1,
            arena: 0,
            desktop_reserve: 0,
            positions: 0,
            bytes_per_position: 1,
            expert_bytes: 1,
            layers: 1,
            min_slots: 1,
            host_kv_allowed: 0,
        },
        // Spill exceeds the host allowance.
        PlanInput {
            usable: 2,
            non_expert: 0,
            state: 0,
            arena: 0,
            desktop_reserve: 0,
            positions: 2,
            bytes_per_position: 1,
            expert_bytes: 1,
            layers: 1,
            min_slots: 1,
            host_kv_allowed: 0,
        },
        // plan_vram allows a zero minimum bank; the reference must agree.
        PlanInput {
            usable: 4,
            non_expert: 0,
            state: 0,
            arena: 0,
            desktop_reserve: 0,
            positions: 2,
            bytes_per_position: 1,
            expert_bytes: 1,
            layers: 1,
            min_slots: 0,
            host_kv_allowed: 0,
        },
    ];

    for input in cases {
        let production = plan_vram(
            &VramBudget {
                usable: input.usable,
                non_expert: input.non_expert,
                state: input.state,
                arena: input.arena,
                desktop_reserve: input.desktop_reserve,
            },
            &KvPlan {
                positions: input.positions,
                bytes_per_position: input.bytes_per_position,
            },
            &ExpertSize {
                bytes: input.expert_bytes,
                layers: input.layers,
            },
            input.min_slots,
            input.host_kv_allowed,
        );
        let reference = reference_vram(&input);
        match (production, reference) {
            (Ok(plan), Ok(expected)) => {
                assert_eq!(
                    plan,
                    VramPlan {
                        kv_vram_positions: expected.kv_vram_positions,
                        kv_host_positions: expected.kv_host_positions,
                        bank_slots_per_layer: expected.bank_slots_per_layer,
                        bank_bytes: expected.bank_bytes,
                        vram_left: expected.vram_left,
                    },
                    "directed boundary mismatch for {input:?}"
                );
                check_vram_plan(&input, &plan)
                    .unwrap_or_else(|reason| panic!("directed plan broke an invariant: {reason}"));
            }
            (Err(actual), Err(expected)) => {
                assert!(
                    errors_equivalent(&actual, &expected),
                    "directed error mismatch for {input:?}: {actual:?} vs {expected:?}"
                );
            }
            (production, reference) => {
                panic!("directed outcome mismatch for {input:?}: {production:?} vs {reference:?}")
            }
        }
    }

    let base = TieredFitInput {
        free_bytes: 1024,
        reserve_bytes: 0,
        slot_bytes_per_layer: 1,
        layers: 1,
        min_slots: 1,
        max_experts: 2,
        exact_slots: false,
        cold_unit_bytes: 1,
        legacy_cold_unit_bytes: 1,
        cold_min_slots: 0,
        cold_target_slots: 0,
    };
    let zero_min = TieredFitInput {
        min_slots: 0,
        ..base
    };
    assert!(matches!(
        plan_tiered_banks_and_staging(&zero_min, JointTieredMode::Legacy),
        Err(BudgetError::BadInput(_))
    ));
    let over_max = TieredFitInput {
        min_slots: 3,
        max_experts: 2,
        ..base
    };
    assert!(matches!(
        plan_tiered_banks_and_staging(&over_max, JointTieredMode::HotFirst),
        Err(BudgetError::BadInput(_))
    ));
}
