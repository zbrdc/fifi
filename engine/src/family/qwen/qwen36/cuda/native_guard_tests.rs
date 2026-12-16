//! CPU tests of the NATIVE construction guards: the pinned fused-row column offsets, the layout
//! accessor's mixed refusal and the rows % 4 / column refusals. CPU only.
use super::common_tests::dims;
use super::dims::KvMode;
use super::mixer_ops::{BlockOp, block_ops, block_ops_with, check_native_column};
use super::step::moe_override_uniform;
use super::step_plan::{Phase, Slot};
use crate::EngError;
use crate::family::AttentionKind;
use crate::family::decode_step::dense_spec::{DenseSpec, check_dense};
use crate::family::decode_step::mixer_geometry::{MixerGeometry, check_native_dense};
use crate::family::gguf_model::Role;
use crate::family::project::cuda::{
    TensorKind, WeightLayout, check_sliced_override, load_layout, tiled_override_admission,
};

fn geometry() -> MixerGeometry {
    MixerGeometry::new(&dims()).expect("geometry")
}

#[test]
fn the_native_projection_columns_are_aligned() {
    let g = geometry();
    let (d, a) = (&g.delta, &g.attn);
    assert_eq!(
        (d.z_off, d.beta_off, d.alpha_off, d.ld),
        (8192, 12288, 12320, 12352)
    );
    assert_eq!((a.k_off, a.v_off, a.ld), (8192, 8704, 9216));
    for kind in [AttentionKind::DeltaNet, AttentionKind::Full] {
        assert!(
            block_ops(kind, &g, WeightLayout::Native, KvMode::Fp16, false).is_ok(),
            "{kind:?}"
        );
    }
}

/// The tiled-experts hybrid's epilogue under a Native load: with `moe_tiled` the block ends in
/// the fp16 `NormPack` (the overridden expert stacks read the pack), not the native `NormQ8`.
#[test]
fn the_native_moe_tiled_epilogue_packs_fp16() {
    let g = geometry();
    for kind in [AttentionKind::DeltaNet, AttentionKind::Full] {
        let hybrid =
            block_ops_with(false, kind, &g, WeightLayout::Native, KvMode::Fp16, true).expect("ops");
        match hybrid.last().expect("epilogue") {
            BlockOp::NormPack {
                phase,
                weight,
                delta,
                xf,
                norm_out,
            } => {
                assert_eq!(*phase, Phase::AddNorm, "{kind:?}");
                assert_eq!(*weight, Role::PostAttentionNorm, "{kind:?}");
                assert_eq!(*delta, Some(Slot::MixOut), "{kind:?}");
                assert_eq!(*xf, Slot::XfMoe, "{kind:?}");
                assert_eq!(*norm_out, Some(Slot::NormRow), "{kind:?}");
            }
            other => panic!("the hybrid epilogue must pack fp16, got {other:?}"),
        }
        let native = block_ops(kind, &g, WeightLayout::Native, KvMode::Fp16, false).expect("ops");
        match native.last().expect("epilogue") {
            BlockOp::NormQ8 { q8, norm_out, .. } => {
                assert_eq!(*q8, Slot::Q8Moe, "{kind:?}");
                assert_eq!(*norm_out, Slot::NormRow, "{kind:?}");
            }
            other => panic!("the native epilogue must stay NormQ8, got {other:?}"),
        }
    }
}

/// The tiled-head override fails closed: a name no tensor of the load carries (a typo) refuses
/// instead of silently loading the head native; on the other layouts the override is inert.
#[test]
fn a_tiled_override_that_names_no_tensor_of_the_load_refuses() {
    let names = ["model.layers.0.mlp.down_proj.weight"];
    let listed = |name: &str| vec![name.to_owned()];
    assert!(tiled_override_admission(WeightLayout::Native, &names, &listed(names[0])).is_ok());
    assert!(
        tiled_override_admission(WeightLayout::Tiled, &names, &listed("not-in-the-load"))
            .expect("inert")
            .is_empty()
    );
    match tiled_override_admission(WeightLayout::Native, &names, &listed("output.weigth.typo")) {
        Err(EngError::Checkpoint(message)) => assert!(
            message.contains("not part of this load") && message.contains("output.weigth.typo"),
            "{message}"
        ),
        other => panic!("a typo override must refuse, got {other:?}"),
    }
}

/// A name that is both sliced and overridden to tiles refuses: slices plan rows from the
/// weight's own shape, and only the native readers take those shapes.
#[test]
fn a_sliced_tiled_override_refuses() {
    assert!(check_sliced_override("n", WeightLayout::Tiled, false).is_ok());
    assert!(check_sliced_override("n", WeightLayout::Native, true).is_ok());
    match check_sliced_override("a.output", WeightLayout::Tiled, true) {
        Err(EngError::Checkpoint(message)) => assert!(
            message.contains("cannot override a name to tiles") && message.contains("a.output"),
            "{message}"
        ),
        other => panic!("a sliced override must refuse, got {other:?}"),
    }
}

/// The tiled-experts hybrid must be uniform across layers: one packs kind serves every layer.
#[test]
fn a_mixed_expert_stack_override_refuses() {
    assert!(matches!(moe_override_uniform(&[]), Ok(false)));
    assert!(matches!(moe_override_uniform(&[true; 40]), Ok(true)));
    assert!(matches!(moe_override_uniform(&[false; 40]), Ok(false)));
    let mixed: Vec<bool> = [vec![true; 20], vec![false; 20]].concat();
    match moe_override_uniform(&mixed) {
        Err(EngError::Checkpoint(message)) => {
            assert!(message.contains("every layer"), "{message}")
        }
        other => panic!("a mixed override must refuse, got {other:?}"),
    }
}

/// A load that mixes the two layouts is refused naming the tensor that broke the one-layout rule;
/// a raw-only load has no quantized reader and answers Tiled. Pure: names and kinds only.
#[test]
fn a_mixed_layout_is_refused_naming_the_tensor() {
    let ok = |tensors: &[(&str, TensorKind)]| load_layout(tensors.iter().copied());
    assert_eq!(
        ok(&[("a", TensorKind::Tiled), ("b", TensorKind::Raw)]),
        Ok(WeightLayout::Tiled)
    );
    assert_eq!(
        ok(&[("a", TensorKind::Raw), ("b", TensorKind::Native)]),
        Ok(WeightLayout::Native)
    );
    assert_eq!(ok(&[("a", TensorKind::Raw)]), Ok(WeightLayout::Tiled));
    match ok(&[("a", TensorKind::Tiled), ("b", TensorKind::Native)]) {
        Err(EngError::Checkpoint(message)) => {
            assert!(message.contains("tensor b"), "{message}");
            assert!(
                message.contains("Native") && message.contains("Tiled"),
                "{message}"
            );
        }
        other => panic!("a mixed load must be refused: {other:?}"),
    }
    // The native tensor first names the tiled one as the one that broke it.
    match ok(&[("a", TensorKind::Native), ("b", TensorKind::Tiled)]) {
        Err(EngError::Checkpoint(message)) => assert!(message.contains("tensor b"), "{message}"),
        other => panic!("a mixed load must be refused: {other:?}"),
    }
}

/// The typed refusals of the NATIVE construction (an unsupported type or row count; the type half
/// is the embed's Q4_K rule and the mixed-layout rule above): a native dense weight of
/// rows % 4 != 0, a wrong shape, and the two reachable column guards, each case reaching its own
/// guard with every earlier check satisfied.
#[test]
fn an_unsupported_type_or_row_count_is_refused_at_construction() {
    let spec = DenseSpec {
        role: Role::AttnQkv,
        rows: 8192,
        k: 2048,
    };
    // The valid native shape passes; a wrong k or row count is the shape guard's; the rows%4
    // case carries a spec of EXACTLY that ragged row count, so only the row-group guard can
    // refuse it. The two column guards follow, each reaching its own arm.
    assert!(check_native_dense("w", (8192, 2048), &spec).is_ok());
    assert!(check_dense("w", (8192, 4096, None), &spec).is_err());
    assert!(check_dense("w", (8196, 2048, None), &spec).is_err());
    let ragged = DenseSpec {
        role: Role::SsmBeta,
        rows: 8190,
        k: 2048,
    };
    let refused = |result: Result<(), EngError>, needle: &str| match result {
        Err(EngError::Checkpoint(message)) => assert!(message.contains(needle), "{message}"),
        other => panic!("the native construction must refuse: {other:?}"),
    };
    refused(
        check_native_dense("w", (8190, 2048), &ragged),
        "multiple of 4",
    );
    refused(
        check_native_column(Role::AttnQkv, usize::MAX / 2, 4, usize::MAX),
        "overflows",
    );
    refused(
        check_native_column(Role::SsmBeta, 12288, 33, 12320),
        "past the fused row",
    );
    // The same pair one column shorter fits (the offset arm is a pinned statement: col * 4 is a
    // multiple of 4 for every col, so no input reaches it).
    assert!(check_native_column(Role::SsmBeta, 12288, 32, 12320).is_ok());
}

/// The head and the final norm name only slots their layout's plan holds, and the native final
/// norm's f32 scratch row is its own slot live exactly at FINAL_NORM (NormRow's bytes may belong to
/// a slot live at FINAL_NORM, so the fused producer's mandatory row needs a home that cannot alias
/// anything live).
#[test]
fn the_head_and_final_norm_name_only_live_slots_of_their_layout() {
    use super::common_tests::plan_of;
    use super::step_plan::{Phase, Slot};
    let native = plan_of(&super::common_tests::dims(), WeightLayout::Native);
    let tiled = plan_of(&super::common_tests::dims(), WeightLayout::Tiled);
    let has = |plan: &super::step_plan::StepPlan, slot: Slot| plan.index(slot).is_some();
    // final_norm: Tiled reads the last residual and writes XfFinal; Native writes Q8Final and
    // the FinalNormRow scratch beside reading the residual (not a plan slot).
    assert!(has(&tiled, Slot::XfFinal), "the tiled plan holds XfFinal");
    for slot in [Slot::Q8Final, Slot::FinalNormRow] {
        assert!(has(&native, slot), "the native plan holds {slot:?}");
    }
    // lm_head: the tiled arm reads XfFinal; the native arm reads Q8Final; both write Logits.
    assert!(has(&tiled, Slot::Logits) && has(&native, Slot::Logits));
    // The tiled-head hybrid: the native plan now ALWAYS holds XfFinal (live through LM_HEAD,
    // because the plan cannot know whether the loaded head is tiled - the vendored head
    // matmul reads the pack). In a plain native run it is dead bytes the matvec head never
    // touches.
    assert!(
        has(&native, Slot::XfFinal),
        "the tiled-head hybrid's pack slot is missing from the native plan"
    );
    let xf = native.index(Slot::XfFinal).expect("the hybrid pack");
    let xf_planned = native.tensors()[xf];
    assert_eq!(
        (xf_planned.first, xf_planned.last),
        (Phase::FinalNorm as usize, Phase::LmHead as usize),
        "the hybrid pack must live through the head's read"
    );
    // The scratch row lives exactly at FINAL_NORM, dead before the head reads its pack.
    let at = native.index(Slot::FinalNormRow).expect("the scratch row");
    let planned = native.tensors()[at];
    assert_eq!(
        (planned.first, planned.last),
        (Phase::FinalNorm as usize, Phase::FinalNorm as usize)
    );
}
