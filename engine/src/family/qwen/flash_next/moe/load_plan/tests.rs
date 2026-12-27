//! The load plan comes from the real Flash-Next config and a header-walk report. The report has the
//! sizes the walk found on the 3.05 bpw pack (2026-11-04: 74,041 matrices, 51.37 GB of device
//! bytes). For a `FIFI_FLASH_NEXT_EXL3_PACK` value that names the sparse pack, the load plan also
//! comes from the sparse pack's own headers.

use super::*;
use crate::family::qwen::flash_next::load::model_shape;

const CONFIG: &[u8] =
    include_bytes!("../../../../../../tests/fixtures/qwen3_8_flash_next_config.json");
const GIB_U: u64 = 1 << 30;
const EXPERT_BYTES: u64 = 1_881_600;

fn plan_from_config(trunk_bytes: u64, ngram_bytes: u64) -> FlashLoadPlan {
    let (model, kinds) = model_shape(CONFIG).unwrap();
    let experts = 24_576 * EXPERT_BYTES;
    let embedding_bytes = (model.vocab as u64) * (model.moe.hidden as u64 * 2);
    FlashLoadPlan::from_sizes(
        &model,
        &kinds,
        (
            TierShape::from_pack(48, 512, 10, experts).unwrap(),
            trunk_bytes,
            embedding_bytes,
        ),
        ngram_bytes,
        card(),
    )
    .unwrap()
}

fn card() -> TierInputs {
    let shape = TierShape::from_pack(48, 512, 10, 24_576 * EXPERT_BYTES).unwrap();
    TierInputs::cost_model_3090(
        shape,
        (0, 0),
        KvPlan {
            positions: 1,
            bytes_per_position: 1,
        },
        0,
    )
}

#[test]
fn the_plan_reads_every_size_from_the_pack_and_the_config() {
    let plan = plan_from_config(3_854_000_000, 32_640_183_408);
    assert_eq!(
        (plan.shape.layers, plan.shape.experts, plan.shape.top_k),
        (48, 512, 10)
    );
    assert_eq!(plan.shape.expert_bytes, EXPERT_BYTES);
    assert_eq!(plan.trunk_bytes, 3_854_000_000);
    assert_eq!(plan.embedding_bytes, 1_271_398_400);
    // 48 value heads x 128 x 128 recurrent values and a 3 x 10,240 conv ring, f32, in 36 DeltaNet layers.
    assert_eq!(
        plan.delta_state_bytes,
        36 * (48 * 128 * 128 + 3 * 10_240) * 4
    );
    let geometry = plan.budget().geometry();
    assert_eq!(
        (
            geometry.cached_layers,
            geometry.heads_kv,
            geometry.head_dim,
            geometry.idx_dim,
            geometry.ratio
        ),
        (12, 2, 256, 128, 4)
    );
}

#[test]
fn a_served_context_settles_slots_and_names_every_part_in_the_load_line() {
    let plan = plan_from_config(3_854_000_000, 32_640_183_408);
    let long = plan.at_context(262_144, KvFormat::F16, 100).unwrap();
    let mid = plan.at_context(131_072, KvFormat::F16, 100).unwrap();
    let (long_slots, mid_slots) = (
        long.context.plan.slots_per_layer(),
        mid.context.plan.slots_per_layer(),
    );
    // The real delta state is 117.7 MB (112.2 MiB), a little over the 108 MiB (36 x 3 MiB) stand-in of
    // the tier plan's own tests (4.4 MB, far below the 90 MB of a slot).
    assert!((140..=146).contains(&long_slots), "{long_slots}");
    assert!((178..=184).contains(&mid_slots), "{mid_slots}");
    assert_eq!(long.kv_bytes, 262_144 * 26_112);
    let line = long.to_string();
    for part in [
        "context 262144 positions",
        "K/V F16 6.38 GiB",
        "trunk 3.59 GiB",
        &format!("{long_slots} of 512 experts per layer"),
        "pinned in host RAM",
        "embedding 1.18 GiB host",
        "n-gram table 30.40 GiB local NVMe",
    ] {
        assert!(line.contains(part), "{part:?} missing from {line}");
    }
    // VRAM parts and the left-over account for the card, as in the tier plan's own check.
    let vram = long.trunk_bytes
        + plan.delta_state_bytes
        + long.kv_bytes
        + long.context.plan.bank_bytes()
        + long.context.plan.vram_left();
    assert!(vram < 24 * GIB_U, "{vram}");
    assert!(
        24 * GIB_U - vram < 2 * GIB_U,
        "reserves are about 2 GiB: {vram}"
    );
}

#[test]
fn a_context_that_keeps_too_few_slots_is_refused_with_the_longest_that_works() {
    let plan = plan_from_config(3_854_000_000, 0);
    let text = plan
        .at_context(262_144, KvFormat::F16, 160)
        .unwrap_err()
        .describe();
    assert!(
        text.contains("the longest context with 160 slots is"),
        "{text}"
    );
    let text = plan
        .at_context(131_072, KvFormat::Int8, 100)
        .unwrap_err()
        .describe();
    assert!(text.contains("no attention kernel yet"), "{text}");
}

#[test]
fn the_load_line_is_one_literal_line() {
    // The full line, as one literal, so a reworded value or unit fails
    // rather than slipping past a contains-check.
    let plan = plan_from_config(3_854_000_000, 32_640_183_408);
    let long = plan.at_context(262_144, KvFormat::F16, 100).unwrap();
    assert_eq!(
        long.to_string(),
        "Flash-Next load: context 262144 positions; K/V F16 6.38 GiB; trunk 3.59 GiB on the device; \
         expert placement 142 of 512 experts per layer in VRAM (11.94 GiB), 31.12 GiB pinned in host RAM; \
         embedding 1.18 GiB host; n-gram table 30.40 GiB local NVMe"
    );
    use crate::family::plan_decision::PlanFixity;
    let rows = long.plan_rows();
    let fixities: Vec<(&str, PlanFixity)> =
        rows.iter().map(|r| (r.name.as_str(), r.fixed_at)).collect();
    assert_eq!(
        fixities,
        vec![
            ("context", PlanFixity::Start),
            ("K/V", PlanFixity::Start),
            ("trunk", PlanFixity::Load),
            ("expert placement", PlanFixity::Load),
            ("embedding", PlanFixity::Load),
            ("n-gram table", PlanFixity::Load),
        ]
    );
    assert!(rows.iter().all(|r| r.alternatives.is_empty()));
}

#[test]
fn the_load_line_is_the_rows_render() {
    // The line start prints at load is exactly the decision rows the
    // preflight prints, joined — the same function of the same plan.
    let plan = plan_from_config(3_854_000_000, 32_640_183_408);
    let load = plan.at_context(4_096, KvFormat::F16, 100).unwrap();
    let joined = format!(
        "Flash-Next load: {}",
        load.plan_rows()
            .iter()
            .map(|row| format!("{} {}", row.name, row.chosen))
            .collect::<Vec<_>>()
            .join("; ")
    );
    assert_eq!(load.to_string(), joined);
}

#[test]
fn start_prints_the_rows_render_at_load() {
    // The load log line is the plan's own render: start prints `{load}`
    // after it builds the plan, never a second hand-written summary.
    let source = include_str!("../../load/gguf/start.rs");
    let build = &source[source.find("fn plan(").expect("plan builder")..];
    let plan = build
        .find("plan.at_context_with_facts(")
        .expect("the plan at context");
    let eprint = build.find("eprintln!(").expect("load eprintln");
    let print = build[eprint..]
        .find("\"{load}")
        .map(|off| eprint + off)
        .expect("the load line prints the plan render");
    assert!(plan < print);
}
