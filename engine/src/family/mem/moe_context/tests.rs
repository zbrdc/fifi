//! Compares the tier plan at the sizes of the 3.05 bpw pack on a 24 GiB card against the cost
//! model's slot counts. The residency cost model gives 143 slots at 262,144 tokens, 178 to 184 at
//! 131,072, and 206 to 212 at 32,768. With int8 K/V at 262,144 tokens, it gives about 174 slots.
//! Also compares the hot set against the classifier oracle at ten picks.

use super::*;

const GIB: u64 = 1 << 30;
const MIB: u64 = 1 << 20;
/// Routed experts of the 3.05 pack: 24,576 of 1,881,600 device bytes each.
const EXPERT_BYTES: u64 = 1_881_600;
/// Header-walk trunk: attention, DeltaNet, router, shared expert, hyper-connections and head.
const TRUNK_BYTES: u64 = 3_854_000_000;
/// 36 DeltaNet layers of 3 MiB of state.
const STATE_BYTES: u64 = 36 * 3 * MIB;

fn shape() -> TierShape {
    TierShape::from_pack(48, 512, 10, 24_576 * EXPERT_BYTES).unwrap()
}

/// K/V and indexer bytes of one position: 12 QSA layers, 2 KV heads of 256, indexer 128 per 4 positions.
fn position(elem: u64) -> u64 {
    position_bytes(12, 2, 256, elem, (128, 4)).unwrap()
}

pub(crate) fn inputs(positions: u64, elem: u64) -> TierInputs {
    TierInputs::cost_model_3090(
        shape(),
        (TRUNK_BYTES, STATE_BYTES),
        KvPlan {
            positions,
            bytes_per_position: position(elem),
        },
        0,
    )
}

fn slots(positions: u64, elem: u64) -> usize {
    TierPlan::new(&inputs(positions, elem))
        .unwrap()
        .slots_per_layer()
}

pub(crate) fn message(error: EngError) -> String {
    error.describe()
}

#[test]
fn the_shape_follows_the_pack_totals() {
    assert_eq!(shape().expert_bytes, 1_881_600);
    assert_eq!(shape().slot_cost(), 48 * 1_881_600);
    assert!(TierShape::from_pack(48, 512, 10, 24_576 * EXPERT_BYTES + 1).is_err());
    assert!(TierShape::from_pack(0, 512, 10, 0).is_err());
}

#[test]
fn a_position_costs_what_the_memory_budget_says() {
    // 24 KiB of f16 K/V plus 1.5 KiB of indexer keys per position; 6.375 GiB at 262,144.
    assert_eq!(position(2), 26_112);
    assert_eq!(262_144 * position(2), 6 * GIB + 3 * GIB / 8);
    assert_eq!(position(1), 13_824);
    assert!(position_bytes(12, 2, 256, 2, (128, 3)).is_err());
    assert!(position_bytes(12, 2, 256, 2, (128, 0)).is_err());
}

#[test]
fn the_slot_counts_track_the_cost_model_at_each_context() {
    // The plan is deterministic, so the counts are exact at these inputs (trunk 3,854,000,000 bytes,
    // 113,246,208 of state, reserves of 64 + 512 + 1400 MiB, 90,316,800 bytes per slot of all layers).
    // The int8 count is 178, not 177: 177 came from a trunk of 3.59 GiB rounded the other way.
    // The int8 count is optimistic, since int8 scale bytes are not counted yet.
    let near = |got: usize, want: usize, by: usize| got.abs_diff(want) <= by;
    let (long, mid, short, int8) = (
        slots(262_144, 2),
        slots(131_072, 2),
        slots(32_768, 2),
        slots(262_144, 1),
    );
    assert_eq!((long, mid, short, int8), (142, 180, 208, 178));
    assert!(near(long, 143, 3), "262,144 tokens f16: {long}");
    assert!((178..=184).contains(&mid), "131,072 tokens f16: {mid}");
    assert!((206..=212).contains(&short), "32,768 tokens f16: {short}");
    assert!(near(int8, 174, 4), "262,144 tokens int8: {int8}");
    assert!(
        long < mid && mid < short,
        "slots shrink as the context grows"
    );
}

#[test]
fn prefill_arena_charge_is_additive_and_off_inputs_are_identical() {
    let base = inputs(131_072, 2);
    assert_eq!(base.with_prefill_arena(0).unwrap(), base);
    let bytes = base.shape.slot_cost();
    let charged = base.with_prefill_arena(bytes).unwrap();
    assert_eq!(charged.vram.arena, base.vram.arena + bytes);
    let mut restored = charged;
    restored.vram.arena -= bytes;
    assert_eq!(restored, base);
    assert_eq!(
        TierPlan::new(&charged).unwrap().slots_per_layer(),
        TierPlan::new(&base).unwrap().slots_per_layer() - 1
    );
}

#[test]
fn prefill_arena_charge_refuses_overflow() {
    let base = inputs(131_072, 2);
    assert!(matches!(
        base.with_prefill_arena(u64::MAX),
        Err(EngError::MemoryPlan(message)) if message.contains("prefill arena")
    ));
}

#[test]
fn the_plan_accounts_for_every_byte() {
    let plan = TierPlan::new(&inputs(131_072, 2)).unwrap();
    let slots = plan.slots_per_layer() as u64;
    assert_eq!(plan.bank_bytes(), slots * 48 * EXPERT_BYTES);
    assert_eq!(plan.cold_bytes(), (512 - slots) * 48 * EXPERT_BYTES);
    let i = inputs(131_072, 2);
    let committed = i.vram.non_expert + i.vram.state + i.vram.arena + i.vram.desktop_reserve;
    assert_eq!(
        committed + 131_072 * position(2) + plan.bank_bytes() + plan.vram_left(),
        24 * GIB
    );
    assert!(plan.vram_left() < plan.shape().slot_cost());
    let vram = plan.vram_plan();
    assert_eq!(plan.kv_vram_positions(), vram.kv_vram_positions);
    assert_eq!(plan.kv_host_positions(), vram.kv_host_positions);
    assert_eq!(
        plan.kv_vram_positions() + plan.kv_host_positions(),
        131_072,
        "TierPlan exposes the same whole-position KV split plan_vram settled"
    );
    // 62 GiB hold the whole 24,576-record store beside the process terms and the 8 GiB floor,
    // so the one ladder takes the inclusive tier and the spare is what that plan leaves.
    assert_eq!(plan.store_tier(), TierChoice::Inclusive);
    let terms = HostTerms::DEFAULT;
    let process = 24_576 * EXPERT_BYTES
        + 2 * (EXPERT_BYTES + terms.stream_slot_metadata)
        + terms.ngram_staging_bytes().unwrap()
        + terms.engine_heap
        + terms.margin;
    assert_eq!(plan.host_spare_bytes(), 62 * GIB - 8 * GIB - process);
}

#[test]
fn a_small_model_is_fully_resident() {
    let mut small = inputs(1_024, 2);
    small.shape = TierShape::from_pack(4, 16, 10, 64 * EXPERT_BYTES).unwrap();
    let plan = TierPlan::new(&small).unwrap();
    assert_eq!(plan.slots_per_layer(), 16, "capped at the expert count");
    assert_eq!(plan.cold_bytes(), 0);
}

#[test]
fn a_context_that_does_not_fit_is_refused_by_name() {
    // The K/V never spills to the host: 2 million positions are 48 GiB of it.
    let text = message(TierPlan::new(&inputs(2_000_000, 2)).unwrap_err());
    assert!(text.contains("KvDoesNotFit"), "{text}");
    // A context that leaves room for fewer than top_k (10) slots in every layer.
    let positions =
        (24 * GIB - TRUNK_BYTES - STATE_BYTES - 1976 * MIB - 9 * 48 * EXPERT_BYTES) / position(2);
    let text = message(TierPlan::new(&inputs(positions, 2)).unwrap_err());
    assert!(
        text.contains("KvDoesNotFit") || text.contains("minimum expert bank"),
        "{text}"
    );
    // A trunk that leaves nothing.
    let mut full = inputs(1_024, 2);
    full.vram.non_expert = 24 * GIB;
    let text = message(TierPlan::new(&full).unwrap_err());
    assert!(text.contains("Overcommitted"), "{text}");
}

#[test]
fn cold_experts_that_exceed_the_pinned_host_budget_are_refused() {
    let mut tight = inputs(262_144, 2);
    tight.host = HostFrame::with_default_terms(HostMemory::from_pair(40 * GIB, 40 * GIB));
    let text = message(TierPlan::new(&tight).unwrap_err());
    assert!(text.contains("pinned host bytes"), "{text}");
    // A host below the process terms and the OS floor cannot carry any tier.
    let mut gone = inputs(262_144, 2);
    gone.host = HostFrame::with_default_terms(HostMemory::from_pair(8 * GIB, 8 * GIB));
    let text = message(TierPlan::new(&gone).unwrap_err());
    assert!(text.contains("pinned host bytes"), "{text}");
    assert!(text.contains("cannot carry"), "{text}");
    let mut wide = inputs(1_024, 2);
    wide.shape.top_k = 513;
    assert!(TierPlan::new(&wide).is_err());
}

/// Counts that favour experts by a fixed rule so the hot set is known. Expert `e` of layer `l`
/// scores `(e * 7 + l * 13) % 512`, a permutation of 0..512 in every layer. Thus every score
/// is distinct.
fn counts() -> Vec<Vec<u64>> {
    (0..48)
        .map(|layer| {
            (0..512)
                .map(|e| ((e * 7 + layer * 13) % 512) as u64)
                .collect()
        })
        .collect()
}

#[test]
fn the_hot_set_takes_the_hottest_experts_of_every_layer() {
    let plan = TierPlan::new(&inputs(131_072, 2)).unwrap();
    let slots = plan.slots_per_layer();
    let scores = counts();
    let hot = plan.hot_set(&scores).unwrap();
    assert_eq!(hot.table.slots(), slots);
    for (layer, layer_scores) in scores.iter().enumerate() {
        let row = hot.table.row(layer);
        assert_eq!(row.len(), 512);
        let held: Vec<usize> = (0..512).filter(|&e| row[e] >= 0).collect();
        assert_eq!(held.len(), slots, "layer {layer}");
        // Slots are 0..slots in expert-id order, each used once.
        let slot_ids: Vec<i32> = held.iter().map(|&e| row[e]).collect();
        assert_eq!(slot_ids, (0..slots as i32).collect::<Vec<_>>());
        // Every holder outscores every non-holder.
        let score = |e: usize| layer_scores[e];
        let weakest = held.iter().map(|&e| score(e)).min().unwrap();
        let strongest_cold = (0..512).filter(|e| row[*e] < 0).map(score).max();
        assert!(
            strongest_cold.is_none_or(|cold| cold < weakest),
            "layer {layer}"
        );
        for (expert, &slot) in row.iter().enumerate() {
            let want = if slot >= 0 {
                Placement::Gpu
            } else {
                Placement::Cpu
            };
            assert_eq!(
                hot.residency.placement(ExpertId {
                    layer: layer as u32,
                    expert: expert as u32
                }),
                want
            );
        }
    }
    assert_eq!(hot.residency.resident_experts(), slots * 48);
    assert!(hot.residency.full_layers().is_empty());
}

#[test]
fn ties_go_to_the_lowest_expert_id_and_the_profile_must_match_the_shape() {
    let plan = TierPlan::new(&inputs(131_072, 2)).unwrap();
    let flat = vec![vec![5u64; 512]; 48];
    let hot = plan.hot_set(&flat).unwrap();
    let held: Vec<usize> = (0..512).filter(|&e| hot.table.row(0)[e] >= 0).collect();
    assert_eq!(held, (0..plan.slots_per_layer()).collect::<Vec<_>>());
    assert!(plan.hot_set(&flat[..47]).is_err(), "a layer is missing");
    let mut short = flat.clone();
    short[3].pop();
    assert!(plan.hot_set(&short).is_err(), "a layer is short");
}

#[test]
fn ten_picks_classify_against_the_slot_table() {
    let plan = TierPlan::new(&inputs(131_072, 2)).unwrap();
    let hot = plan.hot_set(&counts()).unwrap();
    let layer = 5;
    let row = hot.table.row(layer);
    let resident: Vec<usize> = (0..512).filter(|&e| row[e] >= 0).collect();
    let cold: Vec<usize> = (0..512).filter(|&e| row[e] < 0).collect();
    assert!(resident.len() >= 6 && cold.len() >= 4);
    // Ten picks: six resident (in an interleaved order) and four cold.
    let picks = [
        resident[0],
        cold[0],
        resident[7],
        resident[1],
        cold[1],
        resident[2],
        cold[2],
        resident[3],
        cold[3],
        resident[9],
    ];
    let ids: Vec<i32> = picks.iter().map(|&e| e as i32).collect();
    let weights: Vec<f32> = (1..=10).map(|k| k as f32 / 55.0).collect();
    let got = hot.table.classify(layer, &ids, &weights).unwrap();
    assert_eq!(got.slot_ids.len(), 10);
    assert_eq!(got.word, 0);
    let missed: Vec<i32> = got.misses.iter().map(|&(id, _)| id).collect();
    assert_eq!(
        missed,
        vec![
            cold[0] as i32,
            cold[1] as i32,
            cold[2] as i32,
            cold[3] as i32
        ]
    );
    for (index, &expert) in picks.iter().enumerate() {
        match hot.table.slot_of(layer, expert) {
            Some(slot) => {
                assert_eq!(got.slot_ids[index], slot as i32);
                assert_eq!(got.weights[index].to_bits(), weights[index].to_bits());
            }
            None => {
                assert_eq!(got.slot_ids[index], 0, "a miss reads slot 0");
                assert_eq!(got.weights[index].to_bits(), 0.0f32.to_bits());
            }
        }
    }
    assert_eq!(hot.table.slot_of(layer, 512), None);
    assert!(hot.table.classify(layer, &ids, &weights[..9]).is_err());
}

#[test]
fn route_counts_record_picks_and_refuse_ids_outside_the_layer() {
    let mut counts = RouteCounts::new(2, 8);
    counts.record(1, &[3, 3, 7]).unwrap();
    counts.record(0, &[0]).unwrap();
    assert_eq!(counts.counts()[1][3], 2);
    assert_eq!(counts.counts()[1][7], 1);
    assert_eq!(counts.counts()[0][0], 1);
    assert!(counts.record(2, &[0]).is_err());
    assert!(counts.record(0, &[8]).is_err());
}

#[test]
fn a_plan_from_the_machine_charges_the_admission_ledger_and_follows_the_free_memory() {
    // A 24,576 MiB card with 1,160 MiB held by the desktop, and the 62 GiB host with 8 GiB in use.
    let free = 23_416 * MIB;
    let kv = KvPlan {
        positions: 262_144,
        bytes_per_position: position(2),
    };
    let measured = |free: u64, available: u64| {
        TierInputs::measured(
            shape(),
            (TRUNK_BYTES, STATE_BYTES),
            kv,
            free,
            HostFrame::with_default_terms(HostMemory::from_pair(62 * GIB, available)),
            0,
        )
    };
    let base = measured(free, 54 * GIB);
    // The ledger of `fifisrv check`: 64 MiB of state, the 384 MiB runtime floor, and the 256 MiB
    // admission margin + 64 MiB spare + 128 MiB band.
    assert_eq!(base.vram.usable, free);
    assert_eq!(
        (base.vram.state, base.vram.arena, base.vram.desktop_reserve),
        (64 * MIB, 384 * MIB, 448 * MIB)
    );
    let plan = TierPlan::new(&base).unwrap();
    let slots = plan.slots_per_layer();
    assert!((138..=146).contains(&slots), "{slots}");
    // Ten slots of free memory more or less move the count by ten: the plan follows the machine.
    let slot = shape().slot_cost();
    let ten_more = TierPlan::new(&measured(free + 10 * slot, 54 * GIB)).unwrap();
    assert_eq!(ten_more.slots_per_layer(), slots + 10);
    let ten_fewer = TierPlan::new(&measured(free - 10 * slot, 54 * GIB)).unwrap();
    assert_eq!(ten_fewer.slots_per_layer(), slots - 10);
    // A busy host: 32 GiB in use leaves 30 GiB, which cannot pin the 31 GiB of cold experts.
    let text = TierPlan::new(&measured(free, 30 * GIB))
        .unwrap_err()
        .describe();
    assert!(text.contains("pinned host bytes"), "{text}");
    // A quiet host keeps the 8 GiB OS floor back, the one floor of the host guard.
    assert_eq!(measured(free, 62 * GIB).host.memory.os_floor(), 8 * GIB);
}

/// c0 goldens (P4): `TierInputs::measured` as a literal struct. The part charge comes from the
/// family admission home. The four borrowed policy constants come from the family that measured
/// them. P4 moving them must not change a byte of this table.
#[test]
fn tier_inputs_measured_golden_struct() {
    let kv = KvPlan {
        positions: 131_072,
        bytes_per_position: 4096,
    };
    let inputs = TierInputs::measured(
        shape(),
        (7 * GIB, 512 * MIB),
        kv,
        22 * GIB,
        HostFrame::with_default_terms(HostMemory::from_pair(64 * GIB, 6 * GIB)),
        0,
    );
    assert_eq!(inputs.vram.usable, 22 * GIB);
    assert_eq!(inputs.vram.non_expert, 7 * GIB + 512 * MIB);
    assert_eq!(inputs.vram.state, 64 * MIB);
    assert_eq!(inputs.vram.arena, 384 * MIB);
    assert_eq!(inputs.vram.desktop_reserve, (256 + 64 + 128) * MIB);
    assert_eq!(inputs.kv.positions, 131_072);
    assert_eq!(inputs.kv.bytes_per_position, 4096);
    // The host frame is the host plan's: the machine, the OS floor of `family::mem` and the
    // default terms (heap, margin, staging) the start charges.
    assert_eq!(inputs.host.memory.total, 64 * GIB);
    assert_eq!(inputs.host.memory.available, 6 * GIB);
    assert_eq!(inputs.host.memory.os_floor(), 8 * GIB);
    assert_eq!(inputs.host.terms, HostTerms::DEFAULT);
}

#[test]
fn tier_plan_joint_staging_coordinates_hot_banks_and_host_tier() {
    use crate::family::tier_budget::JointTieredMode;

    let legacy_plain = TierPlan::new(&inputs(131_072, 2)).unwrap();
    let env_plain = TierPlan::new_joint_from_env(&inputs(131_072, 2), None).unwrap();
    assert_eq!(legacy_plain, env_plain);
    assert_eq!(legacy_plain.device_stage(), None);
    assert_eq!(legacy_plain.cold_stage_bytes(), 0);

    // Constrain free VRAM after KV/state/arena to ~14 slots + 10 MiB spare above reserve so
    // Legacy reserves 78 shared cold channels (~414 MiB) and drops hot slots from 14 to 9, while
    // HotFirst packs all 14 hot slots first and updates host cold tiering consistently.
    let shape_ref = shape();
    let kv = KvPlan {
        positions: 32_768,
        bytes_per_position: position(2),
    };
    let non_expert = TRUNK_BYTES + STATE_BYTES;
    let state = 64 * MIB;
    let arena = 512 * MIB;
    let reserve = 1400 * MIB;
    let kv_bytes = kv.positions * kv.bytes_per_position;
    let target_hot_bytes = 14 * shape_ref.slot_cost() + 10_000_000;
    let usable = non_expert + state + arena + reserve + kv_bytes + target_hot_bytes;
    let tight_inputs = TierInputs {
        shape: shape_ref,
        vram: VramBudget {
            usable,
            non_expert,
            state,
            arena,
            desktop_reserve: reserve,
        },
        kv,
        host: HostFrame::with_default_terms(HostMemory::from_pair(62 * GIB, 58 * GIB)),
        ring_backing_bytes: 0,
    };
    let staging = TierStagingSpec {
        cold_unit_bytes: 3 * EXPERT_BYTES,
        legacy_cold_unit_bytes: 3 * EXPERT_BYTES,
        cold_min_slots: 8,
        cold_target_slots: 78,
        exact_slots: false,
        min_slots: Some(8),
    };

    let legacy =
        TierPlan::new_joint(&tight_inputs, Some(staging), JointTieredMode::Legacy).unwrap();
    let hot_first =
        TierPlan::new_joint(&tight_inputs, Some(staging), JointTieredMode::HotFirst).unwrap();
    let cold_target =
        TierPlan::new_joint(&tight_inputs, Some(staging), JointTieredMode::ColdTarget).unwrap();

    assert_eq!(legacy.slots_per_layer(), 9);
    assert_eq!(legacy.device_stage().unwrap().cold_slots, 78);
    assert_eq!(hot_first.slots_per_layer(), 14);
    assert_eq!(hot_first.device_stage().unwrap().cold_slots, 0);
    assert_eq!(cold_target.slots_per_layer(), 9);
    assert_eq!(cold_target.device_stage().unwrap().cold_slots, 78);

    // Every byte of device VRAM is accounted for identically in joint plans.
    for plan in [legacy, hot_first, cold_target] {
        assert_eq!(
            non_expert
                + state
                + arena
                + reserve
                + kv_bytes
                + plan.bank_bytes()
                + plan.cold_stage_bytes()
                + plan.vram_left(),
            usable
        );
        assert_eq!(
            plan.cold_bytes(),
            (shape_ref.experts - plan.slots_per_layer()) as u64 * shape_ref.slot_cost()
        );
        assert_eq!(plan.store_tier(), TierChoice::Inclusive);
    }
    assert!(hot_first.cold_bytes() < legacy.cold_bytes());
}

#[test]
fn tier_plan_joint_staging_preserves_int8g32_indexer_coexistence() {
    use crate::family::{step::layout::QsaIndexFormat, tier_budget::JointTieredMode};

    let g = KvGeometry {
        cached_layers: 12,
        heads_kv: 2,
        head_dim: 256,
        idx_dim: 128,
        ratio: 4,
    };
    let f32_bpp = g
        .position_bytes_with_index_format("test", KvFormat::F16, QsaIndexFormat::F32)
        .unwrap();
    let q8_bpp = g
        .position_bytes_with_index_format("test", KvFormat::F16, QsaIndexFormat::Int8G32)
        .unwrap();
    let base_f32 = TierInputs::cost_model_3090(
        shape(),
        (TRUNK_BYTES, STATE_BYTES),
        KvPlan {
            positions: 262_144,
            bytes_per_position: f32_bpp,
        },
        0,
    );
    let base_q8 = TierInputs::cost_model_3090(
        shape(),
        (TRUNK_BYTES, STATE_BYTES),
        KvPlan {
            positions: 262_144,
            bytes_per_position: q8_bpp,
        },
        0,
    );
    let staging = TierStagingSpec {
        cold_unit_bytes: 3 * EXPERT_BYTES,
        legacy_cold_unit_bytes: 3 * EXPERT_BYTES,
        cold_min_slots: 8,
        cold_target_slots: 78,
        exact_slots: false,
        min_slots: None,
    };

    let plan_f32 =
        TierPlan::new_joint(&base_f32, Some(staging), JointTieredMode::HotFirst).unwrap();
    let plan_q8 = TierPlan::new_joint(&base_q8, Some(staging), JointTieredMode::HotFirst).unwrap();
    assert_eq!(
        plan_q8.slots_per_layer() - plan_f32.slots_per_layer(),
        3,
        "282 MiB QsaIndexFormat::Int8G32 savings at 256K unlocks 3 extra hot slots alongside joint staging"
    );
    assert_eq!(
        (TRUNK_BYTES + STATE_BYTES)
            + 64 * MIB
            + 512 * MIB
            + 1400 * MIB
            + 262_144 * q8_bpp
            + plan_q8.bank_bytes()
            + plan_q8.cold_stage_bytes()
            + plan_q8.vram_left(),
        24 * GIB
    );
}
