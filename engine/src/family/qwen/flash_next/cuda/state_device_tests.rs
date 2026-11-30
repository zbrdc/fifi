//! Device test of the Flash-Next arena plans: allocate the state arena and the decode step arena at
//! a 32K context on the GPU, check every tensor is a checked view of the planned size, and free
//! both. Needs a GPU and about 0.9 GiB (state 0.9 GiB at 32K, step arena a few MiB). No weights.

use super::{
    state::{FlashGeometry, StatePlan, StateSlot},
    state_tests::real,
    step_plan::{Slot, StepOptions, StepPlan},
};
use crate::{
    family::qwen::flash_next::moe::context_budget::KvFormat,
    kernels::cuda::{CudaContext, device_present},
};

const POSITIONS: usize = 32_768;

#[test]
#[ignore = "needs a GPU (about 0.9 GiB)"]
fn the_state_and_step_arenas_allocate_at_32k_and_free_cleanly() {
    assert!(
        device_present("Flash-Next arena plans"),
        "a GPU is required"
    );
    let (_, geometry): (_, FlashGeometry) = real();
    let ctx = CudaContext::new().expect("context");
    let state_plan = StatePlan::new(&geometry, POSITIONS, KvFormat::F16).expect("state plan");
    let step_plan =
        StepPlan::new(&geometry, 1, POSITIONS, &StepOptions::for_sm_count(82)).expect("step plan");
    {
        let state = ctx.arena(&state_plan.arena_tensors()).expect("state arena");
        let step = ctx.arena(&step_plan.arena_tensors()).expect("step arena");
        assert_eq!(state.bytes(), state_plan.arena_bytes());
        assert_eq!(step.bytes(), step_plan.arena_bytes());
        for &(slot, bytes) in state_plan.slots() {
            let index = state_plan.index(slot).expect("planned");
            assert_eq!(
                state.tensor(index).expect("view").bytes(),
                bytes,
                "{slot:?}"
            );
        }
        for planned in step_plan.slots() {
            let index = step_plan.index(planned.slot).expect("planned");
            assert_eq!(
                step.tensor(index).expect("view").bytes(),
                planned.bytes,
                "{:?}",
                planned.slot
            );
        }
        // The words block and the stream are views of the planned size.
        let last = state_plan.index(StateSlot::Words).expect("words");
        let words = state.tensor(last).expect("words view");
        let stream = step
            .tensor(step_plan.index(Slot::Stream).expect("stream"))
            .expect("view");
        assert!(words.bytes() >= 768 && stream.bytes() == 40 * 1024);
    }
    // Both arenas are dropped here; a third allocation of the same size must succeed again.
    let again = ctx
        .arena(&state_plan.arena_tensors())
        .expect("state arena again");
    assert_eq!(again.bytes(), state_plan.arena_bytes());
}

#[test]
#[ignore = "needs a GPU (< 64 MiB)"]
fn arena_state_plan_exports_and_imports_canonical_snapshot_over_poisoned_arena() {
    use crate::family::{
        AttentionKind,
        decode_step::arena_state::{ArenaStatePlan, WORDS_BYTES},
        kv_format::{KvFormat as SharedKvFormat, KvRowShape},
        step::layout::{AttentionSpec, POISON_BYTE, QsaIndexerSpec, StepStateLayout},
    };

    assert!(
        device_present("ArenaStatePlan canonical snapshot round-trip"),
        "a GPU is required"
    );
    let ctx = CudaContext::new().expect("context");
    let stream = ctx.stream().expect("stream");
    let indexer = QsaIndexerSpec::new(4, 128).expect("indexer");
    let qsa = AttentionSpec::uniform(
        SharedKvFormat::F16,
        KvRowShape {
            heads_kv: 2,
            head_dim: 256,
        },
        None,
    )
    .with_indexer(indexer);
    let layout = StepStateLayout::builder(128)
        .recurrent(2, 3 * 512, 4 * 128 * 128)
        .extra_fixed_bytes(4_096)
        .push_attention(qsa)
        .push_attention(qsa)
        .finalize()
        .expect("layout");
    let layers = [
        AttentionKind::DeltaNet,
        AttentionKind::Qsa,
        AttentionKind::DeltaNet,
        AttentionKind::Qsa,
    ];
    let plan = ArenaStatePlan::from_layout(layout, &layers).expect("arena plan");

    let src = ctx.arena(&plan.arena_tensors()).expect("src arena");
    let dst = ctx.arena(&plan.arena_tensors()).expect("dst arena");

    // Populate `src` with distinct non-zero bytes per slot and poison-fill `dst` with 0xA5.
    for (idx, &(slot, bytes)) in plan.slots().iter().enumerate() {
        let pattern: Vec<u8> = (0..bytes)
            .map(|at| ((at * 17 + idx * 31 + 7) & 0xFF) as u8)
            .collect();
        plan.write_slot(&src, &stream, slot, &pattern)
            .expect("write src slot");
    }
    let poison = vec![POISON_BYTE; dst.bytes()];
    dst.buffer()
        .write_at(&stream, 0, &poison)
        .expect("poison dst");

    // Export at non-multiple-of-ratio position count `fed = 97` (`cap_blocks = 25`), import into
    // poisoned `dst`, and verify bit-identical re-export plus zeroed `Words`.
    let snap = plan.export_snapshot(&src, &stream, 97).expect("export");
    let restored_fed = plan.import_snapshot(&dst, &stream, &snap).expect("import");
    assert_eq!(restored_fed, 97);
    let reexported = plan
        .export_snapshot(&dst, &stream, 97)
        .expect("re-export after import");
    assert_eq!(reexported.buffer(), snap.buffer());
    let words = plan
        .read_slot(&dst, &stream, StateSlot::Words)
        .expect("read words");
    assert_eq!(words, vec![0u8; WORDS_BYTES]);
}
