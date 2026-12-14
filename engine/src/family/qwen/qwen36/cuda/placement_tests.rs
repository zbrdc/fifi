//! Host-only planner qualification: asymmetric device profiles (the
//! 10 GB RTX 3080 and 12 GB RTX 3060 pair), overcommitment refusal, and
//! conservative tie-breaks. No GPU needed: profiles are injected.

use super::card_load::ModelWeights;
use super::dims::{KvMode, StepDims};
use crate::EngError;
use crate::family::decode_step::shard::{ShardRuns, ShardTable, VALUE_BLOCK};
use crate::family::qwen::qwen36::cuda::placement::{
    DeviceProfile, PlacementPlan, PlacementPolicy, PlacementRequest, plan_placement,
};
use crate::family::qwen::qwen36::host::HostShape;
use crate::family::{AttentionKind, FamilySpec, QWEN3_6_35B_A3B, gguf_model::Inventory};
use crate::weights::GgufType;

const MIB: u64 = 1024 * 1024;
const GIB: u64 = 1024 * MIB;

const EIGHT_LAYERS: &[AttentionKind] = &[
    AttentionKind::DeltaNet,
    AttentionKind::Full,
    AttentionKind::DeltaNet,
    AttentionKind::Full,
    AttentionKind::DeltaNet,
    AttentionKind::Full,
    AttentionKind::DeltaNet,
    AttentionKind::Full,
];

/// The real 35B geometry with eight layers and a rig vocabulary, experts
/// at the full 256: about 7.5 GiB at Q4_K. The real expert width matters
/// because the 256-value inter grain is what bounds any unequal split.
fn scaled_spec() -> FamilySpec {
    FamilySpec {
        layers: 8,
        vocab: 4096,
        layers_attention: EIGHT_LAYERS,
        ..QWEN3_6_35B_A3B
    }
}

fn rtx_3080_10g(free: u64) -> DeviceProfile {
    DeviceProfile {
        device: 0,
        name: "RTX 3080 10 GB".to_owned(),
        total_bytes: 10 * GIB,
        free_bytes: free,
        multiprocessors: 68,
        memory_bandwidth_bytes: 760_000_000_000,
        can_access: vec![true, true],
    }
}

fn rtx_3060_12g(free: u64) -> DeviceProfile {
    DeviceProfile {
        device: 1,
        name: "RTX 3060 12 GB".to_owned(),
        total_bytes: 12 * GIB,
        free_bytes: free,
        multiprocessors: 28,
        memory_bandwidth_bytes: 360_000_000_000,
        can_access: vec![true, true],
    }
}

fn plan_for(
    spec: &FamilySpec,
    profiles: &[DeviceProfile],
    quant: GgufType,
) -> Result<PlacementPlan, EngError> {
    plan_at(spec, profiles, quant, 4096, KvMode::Int8G32, 4)
}

fn plan_at(
    spec: &FamilySpec,
    profiles: &[DeviceProfile],
    quant: GgufType,
    context: u32,
    mode: KvMode,
    slots: usize,
) -> Result<PlacementPlan, EngError> {
    let shape = HostShape::from_spec(spec, 64)?;
    let inventory = Inventory::for_spec(spec)?;
    let policy = PlacementPolicy::default();
    let dims = StepDims::new(&shape, &inventory)?;
    let weights = ModelWeights::uniform(&inventory, quant)?;
    let request = PlacementRequest {
        dims: &dims,
        weights: &weights,
        kv_mode: mode,
        kv_capacity_rows: context as usize,
        delta_slots: slots,
        profiles,
        policy: &policy,
    };
    plan_placement(&request)
}

fn assert_no_overcommit(plan: &PlacementPlan) {
    for card in &plan.receipt.cards {
        assert!(
            card.planned_bytes + card.safety_reserve_bytes <= card.free_bytes,
            "{} overcommits: planned {} + reserve {} > free {}",
            card.name,
            card.planned_bytes,
            card.safety_reserve_bytes,
            card.free_bytes
        );
    }
}

/// The headline qualification: on a 10 GB 3080 + 12 GB 3060 pair, the
/// fast small card carries MORE of the sliceable mass than the slow big
/// card. Capacity alone would say the opposite; bandwidth is the only
/// distinguishing evidence, and the receipt says which class it is.
/// Qualified at Q8_0: its 32-value grain leaves the expert width 16
/// legal grains, so a bandwidth split is expressible at all (at Q4_K the
/// 256-value superblock pins the experts even; see the parity test).
#[test]
fn asymmetric_pair_splits_by_bandwidth_not_by_capacity() {
    let spec = scaled_spec();
    let profiles = [rtx_3080_10g(9_500 * MIB), rtx_3060_12g(11_000 * MIB)];
    let plan = plan_for(&spec, &profiles, GgufType::Q80).expect("the scaled model fits the pair");
    let shares: Vec<f64> = plan
        .receipt
        .cards
        .iter()
        .map(|c| c.share.unwrap())
        .collect();
    assert!(
        shares[0] > 0.55 && shares[0] > shares[1] + 0.05,
        "expected a clearly unequal split favoring the 3080, got {shares:?}; receipt {}",
        plan.receipt.to_json()
    );
    assert_no_overcommit(&plan);
    for run in plan.runs.kv_rows.iter().chain(&plan.runs.inter) {
        assert!(run.len().is_multiple_of(VALUE_BLOCK));
    }
    assert_eq!(plan.receipt.chosen, "bandwidth-waterfill");
    assert_eq!(plan.receipt.evidence, "device-properties");
}

/// The honest geometric limit, recorded: at Q4_K the 256-value superblock
/// gives the real 512-wide expert intermediate only two legal grains, so
/// experts pin 50/50 on any two-card plan. The planner still tilts every
/// freely splittable dim toward the faster card and still wins on makespan.
#[test]
fn at_q4k_the_real_expert_width_pins_experts_near_even() {
    let spec = scaled_spec();
    let profiles = [rtx_3080_10g(9_500 * MIB), rtx_3060_12g(11_000 * MIB)];
    let plan = plan_for(&spec, &profiles, GgufType::Q4K).expect("the Q4_K model fits the pair");
    let shares: Vec<f64> = plan
        .receipt
        .cards
        .iter()
        .map(|c| c.share.unwrap())
        .collect();
    assert!(
        (0.5..0.53).contains(&shares[0]),
        "Q4_K pins experts even: {shares:?}"
    );
    assert_eq!(plan.receipt.chosen, "bandwidth-waterfill");
    assert_eq!(plan.runs.inter, vec![0..256, 256..512]);
}

/// When the fast card is short on VRAM, the waterfill clamps it to its
/// budget and hands the remainder to the slow card — still no
/// overcommitment, and the receipt records the clamp. 3.5 GiB free leaves
/// room for exactly one inter grain past the fixed costs.
#[test]
fn a_fast_card_short_on_vram_is_clamped_to_its_budget() {
    let spec = scaled_spec();
    let profiles = [rtx_3080_10g(3_500 * MIB), rtx_3060_12g(11_000 * MIB)];
    let plan = plan_for(&spec, &profiles, GgufType::Q80).expect("the pair still fits overall");
    let shares: Vec<f64> = plan
        .receipt
        .cards
        .iter()
        .map(|c| c.share.unwrap())
        .collect();
    assert!(
        shares[0] < 0.5,
        "the 3.5 GiB-free 3080 must be clamped below half, got {shares:?}"
    );
    assert!(
        plan.receipt.cards[0].clamped,
        "card 0 must be marked clamped"
    );
    assert_no_overcommit(&plan);
}

/// The real 35B model does not fit a 10+12 GB pair at Q4_K; the planner
/// must refuse with numbers, not squeeze or split unevenly to fake fit.
#[test]
fn the_full_35b_is_refused_on_a_10_and_12_gib_pair() {
    let profiles = [rtx_3080_10g(9_500 * MIB), rtx_3060_12g(11_000 * MIB)];
    let err = plan_for(&QWEN3_6_35B_A3B, &profiles, GgufType::Q4K)
        .expect_err("the full model cannot fit 20.5 GiB of free VRAM");
    let message = format!("{err:?}");
    assert!(
        message.contains("placement")
            && (message.contains("no room") || message.contains("no feasible")),
        "refusal must name the cause: {message}"
    );
}

/// Identical devices: the evidence cannot distinguish any split, so the
/// plan is today's conservative even deal and the receipt says why.
#[test]
fn equal_cards_fall_back_to_the_conservative_even_deal() {
    let spec = scaled_spec();
    let profiles = [rtx_3060_12g(11_000 * MIB), rtx_3060_12g(11_000 * MIB)];
    let plan = plan_for(&spec, &profiles, GgufType::Q80).expect("identical cards fit");
    assert_eq!(plan.receipt.chosen, "conservative-even");
    assert_eq!(plan.receipt.evidence, "conservative");
    assert!(plan.receipt.reason.contains("cannot distinguish"));
    let kv_lens: Vec<usize> = plan.runs.kv_rows.iter().map(|r| r.len()).collect();
    assert!(
        kv_lens.iter().max().unwrap() - kv_lens.iter().min().unwrap() <= VALUE_BLOCK,
        "even deal runs differ by at most one block: {kv_lens:?}"
    );
    assert_no_overcommit(&plan);
}

/// One card: whole ranges everywhere, no placement decision to make.
#[test]
fn a_single_card_keeps_the_whole_ranges() {
    let spec = scaled_spec();
    let mut solo = rtx_3080_10g(9_500 * MIB);
    solo.can_access = vec![true];
    let profiles = vec![solo];
    let plan = plan_for(&spec, &profiles, GgufType::Q80).expect("one card loads whole");
    assert_eq!(plan.receipt.chosen, "single-card");
    assert_eq!(plan.runs.value_heads, vec![0..32]);
    assert!(plan.receipt.cards[0].share.is_none());
}

/// The qualified exchange needs direct peer access; a pair without it is
/// refused instead of silently assuming a transport that does not exist.
#[test]
fn a_pair_without_peer_access_is_refused() {
    let spec = scaled_spec();
    let mut slow = rtx_3060_12g(11_000 * MIB);
    slow.can_access = vec![false, true];
    let profiles = [rtx_3080_10g(9_500 * MIB), slow];
    let err = plan_for(&spec, &profiles, GgufType::Q80).expect_err("no peer access must refuse");
    assert!(
        format!("{err:?}").contains("peer"),
        "refusal must name the peer requirement: {err:?}"
    );
}

/// Planning is deterministic: the same inputs give the same plan.
#[test]
fn planning_is_deterministic() {
    let spec = scaled_spec();
    let profiles = [rtx_3080_10g(9_500 * MIB), rtx_3060_12g(11_000 * MIB)];
    assert_eq!(
        plan_for(&spec, &profiles, GgufType::Q80).unwrap(),
        plan_for(&spec, &profiles, GgufType::Q80).unwrap()
    );
}

/// The receipt is machine-readable JSON with the commitments inside.
#[test]
fn the_receipt_is_json_with_per_card_commitments() {
    let spec = scaled_spec();
    let profiles = [rtx_3080_10g(9_500 * MIB), rtx_3060_12g(11_000 * MIB)];
    let json = plan_for(&spec, &profiles, GgufType::Q80)
        .unwrap()
        .receipt
        .to_json();
    assert!(json.starts_with('{') && json.ends_with('}'));
    assert!(json.contains("\"evidence\":\"device-properties\""));
    assert!(json.contains("\"chosen\":\"bandwidth-waterfill\""));
    assert!(json.contains("\"sliced_weights_bytes\":"));
    assert!(json.contains("\"safety_reserve_bytes\":"));
    assert!(json.contains("\"peer_access\":[true,true]"));
    assert!(json.contains("\"device\":0") && json.contains("\"device\":1"));
}

/// The planner's runs validate under `from_runs`, and hand-broken runs
/// are refused by name: coverage gaps and mid-block cuts. The baseline
/// runs come from the table's own accessors, not hand-guessed dims.
#[test]
fn from_runs_refuses_broken_runs_by_name() {
    let spec = scaled_spec();
    let shape = HostShape::from_spec(&spec, 64).unwrap();
    let good = ShardTable::new(&shape, 2, 256).unwrap();
    let runs = ShardRuns {
        value_heads: (0..2).map(|c| good.value_heads(c).unwrap()).collect(),
        query_heads: (0..2).map(|c| good.query_heads(c).unwrap()).collect(),
        kv_rows: (0..2).map(|c| good.kv_rows(c).unwrap()).collect(),
        inter: (0..2).map(|c| good.expert_inter(c).unwrap()).collect(),
        shared_inter: (0..2).map(|c| good.shared_inter(c).unwrap()).collect(),
        vocab: (0..2).map(|c| good.head_rows(c).unwrap()).collect(),
    };
    assert_eq!(
        ShardTable::from_runs(&shape, 256, &runs).unwrap().cards(),
        good.cards()
    );
    let mut gap = runs.clone();
    gap.value_heads = vec![gap.value_heads[0].clone(), 17..32];
    let err = ShardTable::from_runs(&shape, 256, &gap).unwrap_err();
    assert!(format!("{err:?}").contains("not contiguous"), "{err:?}");
    let mut cut = runs.clone();
    cut.kv_rows = vec![0..30, 30..cut.kv_rows[1].end];
    let err = ShardTable::from_runs(&shape, 256, &cut).unwrap_err();
    assert!(format!("{err:?}").contains("splits"), "{err:?}");
}

/// The exchange machinery tops out at four cards; five refuse.
#[test]
fn five_devices_are_refused() {
    let spec = scaled_spec();
    let profiles: Vec<DeviceProfile> = (0..5)
        .map(|i| DeviceProfile {
            device: i,
            name: format!("card {i}"),
            total_bytes: 12 * GIB,
            free_bytes: 11_000 * MIB,
            multiprocessors: 28,
            memory_bandwidth_bytes: 360_000_000_000,
            can_access: vec![true; 5],
        })
        .collect();
    let err = plan_for(&spec, &profiles, GgufType::Q80).expect_err("five devices must refuse");
    assert!(format!("{err:?}").contains("four"), "{err:?}");
}

/// The decode kernel serves exactly 8 query heads per K/V head, so runs
/// that deal query heads finely and K/V rows independently (both whole,
/// contiguous, full coverage) still refuse: the card holding a query
/// group must own that group's K/V head.
#[test]
fn from_runs_refuses_decoupled_kv() {
    let spec = FamilySpec {
        heads_q: 32,
        heads_kv: 4,
        ..scaled_spec()
    };
    let shape = HostShape::from_spec(&spec, 64).unwrap();
    let good = ShardTable::new(&shape, 2, 256).unwrap();
    assert_eq!(
        good.query_heads(0).unwrap(),
        0..16,
        "32 query heads deal 16/16 in whole 8-groups"
    );
    let runs = ShardRuns {
        value_heads: (0..2).map(|c| good.value_heads(c).unwrap()).collect(),
        query_heads: (0..2).map(|c| good.query_heads(c).unwrap()).collect(),
        // Whole heads, contiguous, full coverage — but 1 head on card 0
        // against its 16 query heads (2 groups).
        kv_rows: vec![
            0..shape.attn.head_dim,
            shape.attn.head_dim..4 * shape.attn.head_dim,
        ],
        inter: (0..2).map(|c| good.expert_inter(c).unwrap()).collect(),
        shared_inter: (0..2).map(|c| good.shared_inter(c).unwrap()).collect(),
        vocab: (0..2).map(|c| good.head_rows(c).unwrap()).collect(),
    };
    let err = ShardTable::from_runs(&shape, 256, &runs).unwrap_err();
    assert!(
        format!("{err:?}").contains("groups 8 query heads per K/V head"),
        "{err:?}"
    );
}

/// A shape whose attention is not the kernel's 8-per-head grouping
/// refuses at table construction, single card included.
#[test]
fn non_kernel_head_ratio_refuses() {
    let spec = FamilySpec {
        heads_q: 32,
        heads_kv: 8,
        ..scaled_spec()
    };
    let shape = HostShape::from_spec(&spec, 64).unwrap();
    let err = ShardTable::new(&shape, 1, 256).unwrap_err();
    assert!(
        format!("{err:?}").contains("8-per-head grouping"),
        "{err:?}"
    );
}

/// Qwen3.6 has 16 query heads = two whole 8-groups: three cards cannot
/// each own a group, so the plan refuses by name instead of dealing
/// fractional heads the kernel cannot run.
#[test]
fn three_cards_refuse_on_two_query_groups() {
    let spec = scaled_spec();
    let profiles: Vec<DeviceProfile> = (0..3)
        .map(|i| DeviceProfile {
            device: i,
            name: format!("card {i}"),
            total_bytes: 12 * GIB,
            free_bytes: 11_000 * MIB,
            multiprocessors: 28,
            memory_bandwidth_bytes: 360_000_000_000,
            can_access: vec![true; 3],
        })
        .collect();
    let err = plan_for(&spec, &profiles, GgufType::Q80).expect_err("3 cards must refuse");
    assert!(
        format!("{err:?}").contains("attention query heads has 2 blocks for 3 cards"),
        "{err:?}"
    );
}

/// With only two query groups, the q/KV split is 50/50 no matter what
/// bandwidth says: the receipt must say so instead of presenting a
/// bandwidth-proportional deal the kernels cannot realize.
#[test]
fn unequal_bandwidth_reports_geometry_cap() {
    let spec = scaled_spec();
    let profiles = vec![rtx_3080_10g(9_800 * MIB), rtx_3060_12g(11_600 * MIB)];
    let plan = plan_for(&spec, &profiles, GgufType::Q4K).expect("the pair fits");
    assert_eq!(plan.receipt.chosen, "bandwidth-waterfill");
    assert!(
        plan.receipt
            .geometry_capped
            .iter()
            .any(|d| d == "attention query heads"),
        "capped dims: {:?}",
        plan.receipt.geometry_capped
    );
    assert!(plan.receipt.reason.contains("geometry-capped"));
    assert!(
        !plan
            .receipt
            .geometry_capped
            .iter()
            .any(|d| d == "vocabulary"),
        "the fine-grained vocab dim must not be flagged"
    );
    // The realized q split is the forced 8/8, kernels-legal.
    assert_eq!(plan.table.query_heads(0).unwrap(), 0..8);
    assert_eq!(plan.table.query_heads(1).unwrap(), 8..16);
}

#[test]
fn the_real_shape_deals_rows_the_native_matvec_accepts() {
    use crate::family::qwen::qwen36::cuda::pinned::ROTARY_DIM;
    let shape = HostShape::from_spec(&QWEN3_6_35B_A3B, ROTARY_DIM).expect("shape");
    // The deployed pair with tonight's host-expert relief folded in.
    let mut p0 = rtx_3060_12g(11_292 * MIB);
    p0.free_bytes += 1_342_177_280;
    let mut p1 = rtx_3080_10g(9_060 * MIB);
    p1.free_bytes += 3_489_660_928;
    let profiles = [p0, p1];
    let PlacementPlan { runs, table, .. } = plan_at(
        &QWEN3_6_35B_A3B,
        &profiles,
        GgufType::Q4K,
        131072,
        KvMode::Int8G32,
        1,
    )
    .expect("a feasible plan");
    // Every dealt dimension covers its whole total exactly, and the two
    // dimensions whose rows resolve through the native matvec move in
    // multiples of four rows on every card.
    let lens =
        |runs: &Vec<std::ops::Range<usize>>| runs.iter().map(|r| r.len()).collect::<Vec<_>>();
    for (what, got, total) in [
        ("value heads", &runs.value_heads, shape.delta.value_heads),
        ("query heads", &runs.query_heads, shape.attn.heads_q),
        (
            "kv rows",
            &runs.kv_rows,
            shape.attn.heads_kv * shape.attn.head_dim,
        ),
        ("vocab", &runs.vocab, shape.vocab),
    ] {
        let per_card = lens(got);
        assert_eq!(per_card.iter().sum::<usize>(), total, "{what} coverage");
        if what == "value heads" || what == "vocab" {
            for (card, len) in per_card.iter().enumerate() {
                assert_eq!(
                    len % 4,
                    0,
                    "{what} card {card} rows {len} break the native matvec"
                );
            }
        }
    }
    for card in 0..2 {
        let vh = table.value_heads(card).expect("value heads").len();
        assert_eq!(vh % 4, 0, "card {card} beta/alpha rows {vh}");
    }
}

#[test]
fn long_context_receipt_charges_the_kv_heads_held_by_each_card() {
    use crate::family::decode_step::state_layout::KvPool;

    let spec = FamilySpec {
        heads_q: 32,
        heads_kv: 4,
        ..scaled_spec()
    };
    let shape = HostShape::from_spec(&spec, 64).unwrap();
    let inventory = Inventory::for_spec(&spec).unwrap();
    let dims = StepDims::new(&shape, &inventory).unwrap();
    let weights = ModelWeights::uniform(&inventory, GgufType::Q80).unwrap();
    let profiles = [rtx_3080_10g(16 * GIB), rtx_3060_12g(16 * GIB)].map(|p| DeviceProfile {
        total_bytes: 24 * GIB,
        name: "test GPU".into(),
        ..p
    });
    for mode in [KvMode::Int8G32, KvMode::Fp16] {
        for capacity in [2_049, 262_144] {
            let req = PlacementRequest {
                dims: &dims,
                weights: &weights,
                kv_mode: mode,
                kv_capacity_rows: capacity,
                delta_slots: 1,
                profiles: &profiles,
                policy: &PlacementPolicy::default(),
            };
            let plan = plan_placement(&req).unwrap();
            assert_ne!(plan.runs.kv_rows[0].len(), plan.runs.kv_rows[1].len());
            for (card, receipt) in plan.receipt.cards.iter().enumerate() {
                let heads = plan.table.kv_rows(card).unwrap().len() / shape.attn.head_dim;
                let actual = KvPool::new_with_heads(&dims, mode, capacity, heads).unwrap();
                assert_eq!(
                    receipt.kv_cache_bytes, actual.total as u64,
                    "card {card}, {heads} heads"
                );
            }
            assert_no_overcommit(&plan);
        }
    }
}

#[test]
fn peer_placement_admits_when_each_local_cache_fits_the_card_exactly() {
    let spec = scaled_spec();
    let shape = HostShape::from_spec(&spec, 64).unwrap();
    let inventory = Inventory::for_spec(&spec).unwrap();
    let dims = StepDims::new(&shape, &inventory).unwrap();
    let weights = ModelWeights::uniform(&inventory, GgufType::Q4K).unwrap();
    let profiles = [rtx_3060_12g(11_000 * MIB), rtx_3060_12g(11_000 * MIB)];
    let policy = PlacementPolicy::default();
    let request = |profiles| PlacementRequest {
        dims: &dims,
        weights: &weights,
        kv_mode: KvMode::Int8G32,
        kv_capacity_rows: 262_144,
        delta_slots: 1,
        profiles,
        policy: &policy,
    };
    let base = plan_placement(&request(&profiles)).unwrap();
    let mut tight = profiles.clone();
    for (profile, card) in tight.iter_mut().zip(&base.receipt.cards) {
        profile.free_bytes = card.planned_bytes + card.safety_reserve_bytes;
    }
    let exact = plan_placement(&request(&tight)).unwrap();
    assert_eq!(base.runs, exact.runs);
    for card in exact.receipt.cards {
        assert_eq!(
            card.planned_bytes + card.safety_reserve_bytes,
            card.free_bytes
        );
    }
    // No alternate split can recover space when both devices have no room for KV.
    let mut starved = tight.clone();
    for profile in &mut starved {
        profile.free_bytes = policy.safety_reserve_bytes + policy.cuda_overhead_bytes;
    }
    assert!(plan_placement(&request(&starved)).is_err());
}

#[test]
fn the_35b_256k_plan_charges_1360_mib_of_kv_per_peer() {
    let spec = QWEN3_6_35B_A3B;
    let shape = HostShape::from_spec(&spec, 64).unwrap();
    let inventory = Inventory::for_spec(&spec).unwrap();
    let dims = StepDims::new(&shape, &inventory).unwrap();
    let weights = ModelWeights::uniform(&inventory, GgufType::Q4K).unwrap();
    let profiles = [rtx_3080_10g(20 * GIB), rtx_3060_12g(20 * GIB)].map(|p| DeviceProfile {
        total_bytes: 24 * GIB,
        name: "test GPU".into(),
        ..p
    });
    let request = PlacementRequest {
        dims: &dims,
        weights: &weights,
        kv_mode: KvMode::Int8G32,
        kv_capacity_rows: 262_144,
        delta_slots: 1,
        profiles: &profiles,
        policy: &PlacementPolicy::default(),
    };
    let plan = plan_placement(&request).unwrap();
    for card in &plan.receipt.cards {
        assert_eq!(card.kv_cache_bytes, 1360 * MIB);
    }
    assert_no_overcommit(&plan);
}

#[test]
fn mixed_tensor_types_determine_cut_alignment_and_match_the_upload_manifest() {
    let spec = scaled_spec();
    let inventory = Inventory::for_spec(&spec).unwrap();
    let shape = HostShape::from_spec(&spec, 64).unwrap();
    let dims = StepDims::new(&shape, &inventory).unwrap();
    let weights = ModelWeights::from_types(&inventory, |name, allowed| {
        let ty = if name.ends_with("ffn_down_exps.weight") {
            GgufType::Q6K
        } else {
            GgufType::Q80
        };
        Ok(if allowed.contains(&ty) {
            ty
        } else {
            allowed[0]
        })
    })
    .unwrap();
    assert_eq!(
        weights.get("blk.0.ffn_gate_exps.weight").unwrap().ty,
        GgufType::Q80
    );
    assert_eq!(
        weights.get("blk.0.ffn_down_exps.weight").unwrap().ty,
        GgufType::Q6K
    );
    assert_eq!(weights.column_block, 256);
    let plan = plan_placement(&PlacementRequest {
        dims: &dims,
        weights: &weights,
        kv_mode: KvMode::Int8G32,
        kv_capacity_rows: 2048,
        delta_slots: 1,
        profiles: &[rtx_3080_10g(10 * GIB), rtx_3060_12g(12 * GIB)],
        policy: &PlacementPolicy::default(),
    })
    .unwrap();
    let uploads = super::card_load::checkpoint_card_loads(&plan.table, &weights).unwrap();
    for (card, manifest) in plan.receipt.cards.iter().zip(uploads) {
        assert_eq!(card.sliced_weights_bytes, manifest.sliced_bytes);
        assert_eq!(card.replicated_weights_bytes, manifest.whole_bytes);
        assert_eq!(card.embedding_bytes, manifest.solo_bytes);
    }
}

#[test]
#[ignore = "requires the Qwen3.6 35B GGUF checkpoint on disk; CPU only"]
fn checkpoint_placement_matches_the_two_card_manifest_at_256k() {
    let dir = std::env::var_os("FIFI_QWEN36_MODEL_DIR").expect("set the model directory");
    let (model, _) =
        super::start::open_gguf(std::path::Path::new(&dir), false, false, None).unwrap();
    let inventory = Inventory::for_spec(&QWEN3_6_35B_A3B).unwrap();
    let shape = HostShape::from_spec(&QWEN3_6_35B_A3B, 64).unwrap();
    let dims = StepDims::new(&shape, &inventory).unwrap();
    let weights = ModelWeights::from_checkpoint(&inventory, model.weights.header()).unwrap();
    let profiles = [
        DeviceProfile {
            total_bytes: 24 * GIB,
            ..rtx_3080_10g(22 * GIB)
        },
        DeviceProfile {
            total_bytes: 24 * GIB,
            ..rtx_3060_12g(22 * GIB)
        },
    ];
    let plan = plan_placement(&PlacementRequest {
        dims: &dims,
        weights: &weights,
        kv_mode: KvMode::Int8G32,
        kv_capacity_rows: 262_144,
        delta_slots: 1,
        profiles: &profiles,
        policy: &PlacementPolicy::default(),
    })
    .unwrap();
    let manifests = super::card_load::checkpoint_card_loads(&plan.table, &weights).unwrap();
    use crate::kernels::cuda::peer_ring::{RingTransport, uniform_routes};
    let options = super::start::step_options(
        262_144,
        crate::family::project::cuda::WeightLayout::Native,
        KvMode::Int8G32,
    )
    .unwrap();
    let uploads = manifests
        .iter()
        .enumerate()
        .map(|(i, load)| super::card_weights::card_upload_plan(load, i))
        .collect::<Vec<_>>();
    let keys = [
        "cuda:pci:0000:0b:00.0".to_owned(),
        "cuda:pci:0000:0c:00.0".to_owned(),
    ];
    let demand = super::card_step::CardStack::startup_demand(
        &dims,
        &options,
        &plan.table,
        &keys,
        &uniform_routes(2, RingTransport::HostStaged),
        &model.weights,
        &uploads,
        None,
    )
    .unwrap();
    use super::step_plan::{KernelScratch, StepPlan};
    use crate::family::decode_step::state_layout::StateLayout;
    use crate::kernels::cuda::peer_ring::{MailboxLayout, combine_moe_sum_from_env};
    let values = shape.hidden * (shape.moe.top_k + usize::from(combine_moe_sum_from_env()));
    let mailbox = MailboxLayout::new(2, values).unwrap();
    let stage = (values * size_of::<f32>()) as u64;
    // Two sources and two edges, each double-buffered, plus the pinned GGUF's largest whole-row upload.
    assert_eq!(demand.pinned_bytes(), 8 * stage + 2 * 67_108_752);
    let workspace = crate::family::project::cuda::served_admission()
        .workspace_bytes()
        .unwrap();
    let words = StateLayout::new(&dims, &options).unwrap().words.total as u64;
    let scratch = KernelScratch::for_dims(&dims, 1, options.kv_mode).unwrap();
    assert_eq!(demand.devices().len(), 2);
    let rotary = if crate::family::yarn_policy::env_scale_override()
        .unwrap()
        .is_some()
    {
        (shape.attn.rotary_dim / 2 * size_of::<f32>()) as u64
    } else {
        0
    };
    println!("CHECKPOINT_STARTUP model_only=true rotary={rotary} {demand:?}");
    for (i, (card, manifest)) in plan.receipt.cards.iter().zip(manifests).enumerate() {
        let device = &demand.devices()[i];
        assert_eq!(device.key, keys[i]);
        assert_eq!(
            device.free_floor,
            super::start::load_options(0, false)
                .reserve
                .headroom
                .max(super::pinned::min_free_after_load().unwrap() as u64)
        );
        let step = StepPlan::for_card(&dims, &plan.table, i, &options, &scratch).unwrap();
        let expected = manifest.upload_bytes()
            + card.kv_cache_bytes
            + card.delta_state_bytes
            + words
            + workspace
            + step.arena_bytes() as u64
            + rotary
            + 4
            + mailbox.total_bytes() as u64
            + 2 * stage;
        assert_eq!(device.startup, expected);
        assert_eq!(device.peak, expected);
        assert_eq!(card.kv_cache_bytes, 1_426_063_360);
        assert_eq!(card.sliced_weights_bytes, manifest.sliced_bytes);
        assert_eq!(card.replicated_weights_bytes, manifest.whole_bytes);
        assert_eq!(card.embedding_bytes, manifest.solo_bytes);
        println!(
            "card {i} checkpoint upload {} bytes, KV {} bytes",
            manifest.upload_bytes(),
            card.kv_cache_bytes
        );
    }
}

/// Real checkpoint, real free bytes. This is a read-only preflight; placement
/// success would still require startup admission before attempting a load.
#[cfg(target_os = "linux")]
#[test]
#[ignore = "requires the physical CUDA pair and local 35B GGUF"]
fn physical_checkpoint_preflight() {
    use crate::family::qwen::qwen36::cuda::pinned::ROTARY_DIM;
    use crate::kernels::cuda::{device_present, peer::probe_device_set, record_device_test_passed};
    let name = "physical_checkpoint_preflight";
    assert!(device_present(name));
    let dir = std::env::var_os("FIFI_QWEN36_MODEL_DIR").unwrap();
    let (model, _) =
        super::start::open_gguf(std::path::Path::new(&dir), false, false, None).unwrap();
    let inventory = Inventory::for_spec(&QWEN3_6_35B_A3B).unwrap();
    let shape = HostShape::from_spec(&QWEN3_6_35B_A3B, ROTARY_DIM).unwrap();
    let dims = StepDims::new(&shape, &inventory).unwrap();
    let weights = ModelWeights::from_checkpoint(&inventory, model.weights.header()).unwrap();
    let policy = PlacementPolicy::default();
    // Probe requires ascending ordinals. Keep one observed snapshot and
    // reorder both axes of the peer matrix with the physical card rows.
    let snapshot = probe_device_set(&[0, 1]).unwrap();
    for order in [[0, 1], [1, 0]] {
        let facts = order.map(|i: usize| {
            let mut row = snapshot[i].clone();
            row.can_access = order.map(|j| snapshot[i].can_access[j]).to_vec();
            row
        });
        let profiles = super::placement::profiles_from_facts(&facts);
        println!("PHYSICAL_PROFILE order={order:?} facts={facts:?} policy={policy:?}");
        for rows in [2048, 262144] {
            let req = PlacementRequest {
                dims: &dims,
                kv_mode: KvMode::Int8G32,
                weights: &weights,
                kv_capacity_rows: rows,
                delta_slots: 1,
                profiles: &profiles,
                policy: &policy,
            };
            match plan_placement(&req) {
                Ok(plan) => println!(
                    "PHYSICAL_PLACEMENT order={order:?} kv=Int8G32 rows={rows} startup_pending=true reason={}",
                    plan.receipt.reason
                ),
                Err(err) => {
                    let why = err.describe();
                    assert!(
                        why.contains("no feasible placement")
                            || why.contains("no room for sliced weights"),
                        "{why}"
                    );
                    println!(
                        "PHYSICAL_REFUSAL order={order:?} kv=Int8G32 rows={rows} reason={why}"
                    );
                }
            }
        }
    }
    record_device_test_passed(name);
}

/// Distinguish an infeasible split from a capacity shortfall. Account the
/// actual even manifest even on refusal; this is not an admission decision.
#[cfg(target_os = "linux")]
#[test]
#[ignore = "requires three physical CUDA devices and the local 35B GGUF"]
fn physical_checkpoint_capacity_matrix() {
    use super::{
        card_load::checkpoint_card_loads,
        card_step::CardStack,
        card_weights::card_upload_plan,
        pinned::ROTARY_DIM,
        placement::{TpPlacementBackend, profiles_from_facts},
        start::{open_gguf, step_options},
        step_plan::{KernelScratch, StepPlan},
    };
    use crate::family::{
        decode_step::state_layout::StateLayout,
        project::cuda::{WeightLayout, served_admission},
    };
    use crate::kernels::cuda::{
        device_present,
        peer::probe_device_set,
        peer_ring::{RingTransport, uniform_routes},
        record_device_test_passed,
    };
    let name = "physical_checkpoint_capacity_matrix";
    assert!(device_present(name));
    let dir = std::env::var_os("FIFI_QWEN36_MODEL_DIR").unwrap();
    let (model, _) = open_gguf(std::path::Path::new(&dir), false, false, None).unwrap();
    let spec = &QWEN3_6_35B_A3B;
    let inventory = Inventory::for_spec(spec).unwrap();
    let shape = HostShape::from_spec(spec, ROTARY_DIM).unwrap();
    let dims = StepDims::new(&shape, &inventory).unwrap();
    let weights = ModelWeights::from_checkpoint(&inventory, model.weights.header()).unwrap();
    let policy = PlacementPolicy::default();
    let snapshot = probe_device_set(&[0, 1, 2]).unwrap();
    println!("CAPACITY_PROBE facts={snapshot:?} policy={policy:?}");
    // Geometry is independent of device order and free memory. Do not
    // classify an unsupported whole-group split as a lack of VRAM.
    let err = ShardTable::new(&shape, 3, weights.column_block)
        .unwrap_err()
        .describe();
    assert!(
        err.contains("attention query heads has 2 blocks for 3 cards"),
        "{err}"
    );
    println!("CAPACITY_GEOMETRY cards=3 refused={err}");
    let even = ShardTable::new(&shape, 2, weights.column_block).unwrap();
    let loads = checkpoint_card_loads(&even, &weights).unwrap();
    let uploads = loads
        .iter()
        .enumerate()
        .map(|(i, l)| card_upload_plan(l, i))
        .collect::<Vec<_>>();
    use crate::kernels::cuda::peer_ring::{MailboxLayout, combine_moe_sum_from_env};
    let values = shape.hidden * (shape.moe.top_k + usize::from(combine_moe_sum_from_env()));
    let mailbox = MailboxLayout::new(2, values).unwrap();
    let transport = (mailbox.total_bytes() + 2 * values * size_of::<f32>()) as u64;
    let rotary = if crate::family::yarn_policy::env_scale_override()
        .unwrap()
        .is_some()
    {
        (shape.attn.rotary_dim / 2 * size_of::<f32>()) as u64
    } else {
        0
    };
    // Two tokens is the smallest context accepted by the serving API.
    for rows in [2, 2048, 262144] {
        let options = step_options(rows, WeightLayout::Native, KvMode::Int8G32).unwrap();
        let scratch = KernelScratch::for_dims(&dims, 1, options.kv_mode).unwrap();
        let demand = CardStack::startup_demand(
            &dims,
            &options,
            &even,
            &["even:lead".into(), "even:peer".into()],
            &uniform_routes(2, RingTransport::HostStaged),
            &model.weights,
            &uploads,
            None,
        )
        .unwrap();
        println!(
            "CAPACITY_SHARED rows={rows} peak_pin={} retained_pin={}",
            demand.pinned_bytes(),
            demand.settled_pin
        );
        for (card, (load, dev)) in loads.iter().zip(demand.devices()).enumerate() {
            let heads = even.kv_rows(card).unwrap().len() / shape.attn.head_dim;
            let state = StateLayout::new_with_kv_heads(&dims, &options, heads).unwrap();
            let arena = StepPlan::for_card(&dims, &even, card, &options, &scratch)
                .unwrap()
                .arena_bytes();
            let workspace = served_admission().workspace_bytes().unwrap();
            let status = size_of::<u32>() as u64;
            let expected = load.upload_bytes()
                + state.bytes().unwrap() as u64
                + workspace
                + arena as u64
                + status
                + transport
                + rotary;
            assert_eq!(dev.startup, expected);
            assert_eq!(dev.peak, expected);
            println!(
                "CAPACITY_EVEN rows={rows} card={card} sliced={} replicated={} embedding={} kv={} delta={} words={} arena={arena} workspace={workspace} status={status} transport={transport} rotary={rotary} peak={} floor={}",
                load.sliced_bytes,
                load.whole_bytes,
                load.solo_bytes,
                state.kv.total,
                state.delta.total,
                state.words.total,
                dev.peak,
                dev.free_floor
            );
        }
        for order in [[0, 1], [1, 0], [0, 2], [2, 0], [1, 2], [2, 1]] {
            let facts = order.map(|i: usize| {
                let mut row = snapshot[i].clone();
                row.can_access = order.map(|j| snapshot[i].can_access[j]).to_vec();
                row
            });
            let profiles = profiles_from_facts(&facts);
            let req = PlacementRequest {
                dims: &dims,
                kv_mode: options.kv_mode,
                weights: &weights,
                kv_capacity_rows: options.context_tokens,
                delta_slots: options.delta_slots,
                profiles: &profiles,
                policy: &policy,
            };
            for (card, load) in loads.iter().enumerate() {
                assert_eq!(
                    req.card_weight_bytes(&even, card).unwrap(),
                    (load.sliced_bytes, load.whole_bytes, load.solo_bytes)
                );
                assert_eq!(
                    req.minimum_kv_bytes().unwrap(),
                    req.kv_bytes(&even, card).unwrap()
                );
            }
            let result = match plan_placement(&req) {
                Ok(plan) => {
                    assert_no_overcommit(&plan);
                    // Waterfill can pick a different split. Rebuild the actual
                    // upload, scratch and state requirements for those runs;
                    // the placement policy's reserve is not the loader floor.
                    let selected = checkpoint_card_loads(&plan.table, &weights).unwrap();
                    let plans = selected
                        .iter()
                        .enumerate()
                        .map(|(i, l)| card_upload_plan(l, i))
                        .collect::<Vec<_>>();
                    let startup = CardStack::startup_demand(
                        &dims,
                        &options,
                        &plan.table,
                        &["chosen:lead".into(), "chosen:peer".into()],
                        &uniform_routes(2, RingTransport::HostStaged),
                        &model.weights,
                        &plans,
                        None,
                    )
                    .unwrap();
                    for (i, d) in startup.devices().iter().enumerate() {
                        let free = profiles[i].free_bytes;
                        let fits = d.peak.checked_add(d.free_floor).unwrap() <= free;
                        println!(
                            "CAPACITY_CHOSEN rows={rows} lead={} peer={} card={i} free={free} peak={} floor={} fits={fits} pin={}",
                            order[0],
                            order[1],
                            d.peak,
                            d.free_floor,
                            startup.pinned_bytes()
                        );
                    }
                    format!("startup_pending {}", plan.receipt.reason)
                }
                Err(e) => {
                    let why = e.describe();
                    assert!(
                        why.contains("no feasible placement")
                            || why.contains("no room for sliced weights"),
                        "{why}"
                    );
                    format!("refused {why}")
                }
            };
            println!(
                "CAPACITY_PAIR rows={rows} lead={} peer={} free0={} free1={} result={result}",
                order[0], order[1], profiles[0].free_bytes, profiles[1].free_bytes
            );
        }
    }
    record_device_test_passed(name);
}
