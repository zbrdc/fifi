//! SenseNova dense-block placement tests against a real SenseNova checkpoint.

use crate::expert_tier::BlockBacking;
use crate::family::project::Projector;
use crate::family::qwen::sensenova::weights::LoopWeights;
use crate::family::step::chunk_identity::gguf_model_and_tokenizer_digests;
use crate::family::step::dense_blocks::test_support::{
    DEFAULT_TRANSFER_CHUNK_BYTES, HEAD_TAIL_BLOCK, partition_layer_tensors,
};
use crate::family::step::dense_blocks::{
    DensePlacementPolicy, DenseVisitStep, DenseWeightBlockEntry, DenseWeightRegistry,
    ResolvedTensorFootprint, RuntimeWeightRepr, open_dense_card_weights,
};
use crate::family::step::loop_step::step::{LoopStep, looped};
use crate::family::step::trunk_recipe::layers;
use crate::kernels::cuda::{CudaContext, device_present};
use crate::weights::{GgufLimits, GgufWeights};
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::Arc;

#[test]
fn sensenova_loop9b_real_gguf_header_placement_when_present() {
    let Ok(path) = std::env::var("SENSENOVA_GGUF") else {
        eprintln!("skipped: set SENSENOVA_GGUF to the released SenseNova-Loop-9B GGUF");
        return;
    };
    let file = Arc::new(
        GgufWeights::open_any_type(
            &PathBuf::from(path),
            GgufLimits {
                max_header_bytes: 32 << 20,
                max_tensor_bytes: 8 << 30,
            },
            None,
        )
        .unwrap(),
    );
    let weights = LoopWeights::open(file.clone()).unwrap();
    let model = looped(
        weights.shape(),
        weights.plan().visits(),
        weights.rope(),
        crate::family::kv_format::policy::CheckpointIdentity::fixture(),
    );
    let (model_layers, _) = layers(&model.visits, model.blocks);
    let (model_digest, _) = gguf_model_and_tokenizer_digests(file.header());
    let steps: Vec<DenseVisitStep> = model
        .visits
        .iter()
        .zip(model_layers.iter())
        .map(|(visit, layer)| {
            let (attention_tensors, dense_tensors) = partition_layer_tensors(layer);
            DenseVisitStep {
                physical_block: visit.block,
                attention_tensors,
                dense_tensors,
            }
        })
        .collect();
    let registry = DenseWeightRegistry::build_from_schedule(
        model_digest,
        Some(file.header()),
        &steps,
        DEFAULT_TRANSFER_CHUNK_BYTES,
        true,
        |name| {
            let t = file.header().tensor(name)?;
            Some(ResolvedTensorFootprint {
                repr: RuntimeWeightRepr::NativeGguf(t.ggml_type()),
                device_bytes: t.byte_len(),
                host_mapped_bytes: 0,
                backing: BlockBacking::DeviceDirect { device_id: 0 },
            })
        },
    )
    .unwrap();

    assert_eq!(registry.kind_counts(), (32, 33));
    assert!(registry.total_revisited_logical_bytes() > registry.unique_device_bytes());
    let trunk_bytes: u64 = registry
        .entries()
        .iter()
        .filter(|e| e.physical_block != HEAD_TAIL_BLOCK)
        .map(DenseWeightBlockEntry::total_bytes)
        .sum();
    for pct in [50u64, 75u64] {
        let budget = (trunk_bytes * pct) / 100;
        let fixed = registry.evaluate_placement(DensePlacementPolicy::FixedPrefix, budget, None);
        let freq = registry.evaluate_placement(
            DensePlacementPolicy::FrequencyAndTransferCost,
            budget,
            None,
        );
        let belady =
            registry.evaluate_placement(DensePlacementPolicy::DeterministicNextUse, budget, None);
        eprintln!(
            "act4 gguf_header sensenova placement pct={pct}% budget={budget} fixed={fixed:?} freq={freq:?} next_use={belady:?}"
        );
        assert!(freq.recurrent_visit_hits > fixed.recurrent_visit_hits);
        assert!(freq.pcie_bytes_transferred_per_pass < fixed.pcie_bytes_transferred_per_pass);
        assert!(belady.pcie_bytes_avoided_per_pass >= fixed.pcie_bytes_avoided_per_pass);
    }
}

#[test]
fn device_sensenova_dense_blocks_open_and_evaluate_placement_parity() {
    let test_name =
        "dense_blocks::device_sensenova_dense_blocks_open_and_evaluate_placement_parity";
    if !device_present(test_name) {
        return;
    }
    let Ok(path) = std::env::var("SENSENOVA_GGUF") else {
        eprintln!("skipped: set SENSENOVA_GGUF to the released SenseNova-Loop-9B GGUF");
        return;
    };
    let file = Arc::new(
        GgufWeights::open_any_type(
            &PathBuf::from(path),
            GgufLimits {
                max_header_bytes: 32 << 20,
                max_tensor_bytes: 8 << 30,
            },
            None,
        )
        .unwrap(),
    );
    let weights = LoopWeights::open(file.clone()).unwrap();
    let model = looped(
        weights.shape(),
        weights.plan().visits(),
        weights.rope(),
        crate::family::kv_format::policy::CheckpointIdentity::fixture(),
    );
    let ctx = Rc::new(CudaContext::new().unwrap());
    let (loaded, maybe_registry) = open_dense_card_weights(&ctx, &file, &model).unwrap();
    let registry = maybe_registry.expect("CUDA load must produce DenseWeightRegistry");

    assert_eq!(registry.kind_counts(), (32, 33));
    registry
        .verify_non_double_counting(
            loaded.physical_device_bytes() as u64,
            loaded.host_mapped_bytes() as u64,
        )
        .unwrap();
    assert!(registry.total_revisited_logical_bytes() > registry.unique_device_bytes());

    let trunk_bytes: u64 = registry
        .entries()
        .iter()
        .filter(|e| e.physical_block != HEAD_TAIL_BLOCK)
        .map(DenseWeightBlockEntry::total_bytes)
        .sum();
    for pct in [50u64, 75u64] {
        let budget = (trunk_bytes * pct) / 100;
        let fixed = registry.evaluate_placement(DensePlacementPolicy::FixedPrefix, budget, None);
        let freq = registry.evaluate_placement(
            DensePlacementPolicy::FrequencyAndTransferCost,
            budget,
            None,
        );
        let belady =
            registry.evaluate_placement(DensePlacementPolicy::DeterministicNextUse, budget, None);
        eprintln!(
            "act4 dense_blocks sensenova placement pct={pct}% budget={budget} fixed={fixed:?} freq={freq:?} next_use={belady:?}"
        );
        assert!(freq.recurrent_visit_hits >= fixed.recurrent_visit_hits);
        assert!(freq.pcie_bytes_transferred_per_pass <= fixed.pcie_bytes_transferred_per_pass);
        if pct == 75 {
            assert!(freq.recurrent_visit_hits > fixed.recurrent_visit_hits);
            assert!(freq.pcie_bytes_transferred_per_pass < fixed.pcie_bytes_transferred_per_pass);
        }
    }

    let mut step = LoopStep::open_model_with_kv(
        ctx.clone(),
        &loaded,
        &model,
        weights.plan().routing(),
        64,
        false,
    )
    .unwrap();
    let prompt = [248045u32, 846, 198, 3710];
    let h = weights.shape().hidden;
    let mut projector = weights.projector();
    let embed = projector.rows(weights.token_embd(), &prompt).unwrap();
    let read_logits = |step: &LoopStep<'_>| -> Vec<f32> {
        step.stream().synchronize().unwrap();
        let buf = step.logits_row();
        let mut raw = vec![0u8; buf.bytes()];
        ctx.download(buf, &mut raw).unwrap();
        raw.as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect()
    };

    let mut first_pass = Vec::new();
    for (pos, _) in prompt.iter().enumerate() {
        step.decode(&embed[pos * h..(pos + 1) * h], pos).unwrap();
        let row = read_logits(&step);
        assert!(
            row.iter().all(|v| v.is_finite()),
            "non-finite logit on pass 1"
        );
        first_pass = row;
    }
    step.reset().unwrap();
    let mut second_pass = Vec::new();
    for (pos, _) in prompt.iter().enumerate() {
        step.decode(&embed[pos * h..(pos + 1) * h], pos).unwrap();
        let row = read_logits(&step);
        assert!(
            row.iter().all(|v| v.is_finite()),
            "non-finite logit on pass 2"
        );
        second_pass = row;
    }
    let max_diff = first_pass
        .iter()
        .zip(second_pass.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert_eq!(max_diff, 0.0, "reset parity drifted: max_diff={max_diff}");
}
