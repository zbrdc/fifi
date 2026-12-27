//! Partial, allocation-free budget for the staged persistent routed owner.
//! This is not full-model admission: trunk, head, state, arena, policy heap and
//! transient allocations are not included.
#![cfg_attr(
    not(test),
    allow(dead_code, reason = "staged for GGUF decode admission")
)]

use std::ops::Range;

#[cfg(test)]
use super::tensors::Place;
use super::{
    GgufModel,
    expert_layout::{ExpertLayout, ExpertStacks},
};
use crate::{EngError, family::mem::moe_context::LoadPlan};

#[derive(Debug, PartialEq, Eq)]
pub(in super::super::super) struct RoutedBudget {
    pub stacks: usize,
    pub pinned_records: usize,
}

fn add_layer(total: &mut RoutedBudget, stack: usize, record: usize) -> Result<(), EngError> {
    let overflow = || EngError::BadRequest("GGUF staged routed budget overflow".into());
    let stacks = total.stacks.checked_add(stack).ok_or_else(overflow)?;
    let pinned_records = total
        .pinned_records
        .checked_add(record)
        .ok_or_else(overflow)?;
    *total = RoutedBudget {
        stacks,
        pinned_records,
    };
    Ok(())
}

/// Reconciles a planned staged [`LoadPlan`](crate::family::mem::moe_context::LoadPlan) with the
/// actual allocations of `gguf_start::make`:
/// - `kv_bytes` is set once to `step_context_bytes` (the combined `QsaK + QsaV + QsaIndexKeys`
///   arena allocation, preventing double-counting of `IndexKeys`),
/// - device experts record the actually built `top_k + 1` bank stacks (`device_expert_bytes`) with
///   zero device prefill-ring staging,
/// - and beside the per-layer [`PinnedDiskRefill`](super::expert_layout::PinnedDiskRefill) staging
///   bytes (`host_staging_bytes`), host allocations record zero pinned cold-expert store.
pub(crate) fn staged_load_args(
    load: &LoadPlan,
    step_context_bytes: u64,
    device_expert_bytes: u64,
    host_staging_bytes: u64,
) -> (LoadPlan, (Option<u64>, u64), (u64, u64)) {
    let mut adopted = *load;
    adopted.kv_bytes = step_context_bytes;
    (
        adopted,
        (Some(device_expert_bytes), 0),
        (0, host_staging_bytes),
    )
}

/// Exact persistent stack and pinned-record payloads for the selected window.
/// Scratch and other allocations must be admitted separately.
pub(in super::super::super) fn routed_budget(
    model: &GgufModel,
    layers: Range<usize>,
    slots: usize,
) -> Result<RoutedBudget, EngError> {
    if layers.start >= layers.end || layers.end > model.config().layers() {
        return Err(EngError::BadRequest(
            "GGUF staged routed budget: invalid layer window".into(),
        ));
    }
    let dims = &model.config().dims;
    if slots <= dims.top_k as usize || slots > dims.experts as usize {
        return Err(EngError::BadRequest(
            "GGUF staged routed budget: invalid slot count".into(),
        ));
    }
    let mut total = RoutedBudget {
        stacks: 0,
        pinned_records: 0,
    };
    for layer in layers {
        let layout = ExpertLayout::for_layer(model, layer)?;
        let stack = ExpertStacks::new(&layout, slots)?;
        add_layer(&mut total, stack.bytes, layout.bytes)?;
    }
    Ok(total)
}

/// Checked mapped-form estimate for one group. This must be compared against actual uploads. It is
/// not itself a bound on driver overhead or future uploader changes.
#[cfg(test)]
pub(in super::super::super) fn upload_group_mapped(
    model: &GgufModel,
    layer: Option<usize>,
) -> Result<usize, EngError> {
    if layer.is_some_and(|layer| layer >= model.config().layers()) {
        return Err(EngError::BadRequest(
            "invalid GGUF mapped group layer".into(),
        ));
    }
    let overflow = || EngError::MemoryPlan("GGUF mapped group size overflows".into());
    let mut total = 0usize;
    for entry in model
        .map()
        .entries()
        .iter()
        .filter(|entry| entry.place == Place::Device && entry.layer == layer)
    {
        // The staged form of the map: the bytes the staged uploader holds the tensor in.
        let bytes = usize::try_from(entry.staged_device_bytes()).map_err(|_| overflow())?;
        total = total.checked_add(bytes).ok_or_else(overflow)?;
    }
    if total == 0 {
        return Err(EngError::BadRequest("empty GGUF mapped group".into()));
    }
    Ok(total)
}

/// Conservative one-group device payload for the current staged uploader. The function charges
/// every device-mapped entry in the group at the larger of its stored bytes and an F32 expansion.
/// PLE entries are deliberately included even though the staged trunk does not upload them. This is
/// not a bound on allocator overhead or temporary workspaces.
#[cfg(test)]
pub(in super::super::super) fn upload_group_upper(
    model: &GgufModel,
    layer: Option<usize>,
) -> Result<usize, EngError> {
    let overflow = || EngError::MemoryPlan("GGUF staged upload bound overflows".into());
    if layer.is_some_and(|layer| layer >= model.config().layers()) {
        return Err(EngError::BadRequest(
            "invalid GGUF upload bound layer".into(),
        ));
    }
    let mut entries = 0usize;
    let mut total = 0usize;
    for entry in model
        .map()
        .entries()
        .iter()
        .filter(|entry| entry.place == Place::Device && entry.layer == layer)
    {
        entries += 1;
        let elements = entry
            .dims
            .iter()
            .try_fold(1usize, |value, &dim| {
                value.checked_mul(usize::try_from(dim).ok()?)
            })
            .filter(|&value| value > 0)
            .ok_or_else(overflow)?;
        let expanded = elements
            .checked_mul(size_of::<f32>())
            .ok_or_else(overflow)?;
        let stored = usize::try_from(entry.bytes).map_err(|_| overflow())?;
        total = total
            .checked_add(expanded.max(stored))
            .ok_or_else(overflow)?;
    }
    if entries == 0 {
        return Err(EngError::BadRequest("empty GGUF upload group".into()));
    }
    Ok(total)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::family::qwen::flash_next::load::gguf::{
        expert_layout::ExpertAllocation,
        testkit::{Spec, write_flash},
    };

    #[test]
    fn model_windows_sum_exact_stacks_and_each_pinned_record() {
        let file = write_flash(&Spec::default());
        let model = GgufModel::open(&file.first).unwrap().unwrap();
        let layers = model.config().layers();
        let slots = model.config().dims.top_k as usize + 1;
        let allocation = ExpertAllocation::for_model(&model, slots).unwrap();
        let full = routed_budget(&model, 0..layers, slots).unwrap();
        assert_eq!(full.stacks, allocation.device_bytes);
        let records: Vec<_> = (0..layers)
            .map(|layer| ExpertLayout::for_layer(&model, layer).unwrap().bytes)
            .collect();
        assert_eq!(full.pinned_records, records.iter().sum::<usize>());
        assert!(full.pinned_records > allocation.staging_bytes);
        let partial = routed_budget(&model, 1..3, slots).unwrap();
        assert_eq!(
            partial.stacks,
            allocation.layer_bytes[1..3].iter().sum::<usize>()
        );
        assert_eq!(partial.pinned_records, records[1..3].iter().sum::<usize>());
        assert!(routed_budget(&model, 0..0, slots).is_err());
        assert!(routed_budget(&model, 0..layers + 1, slots).is_err());
        assert!(routed_budget(&model, 0..1, slots - 1).is_err());
        assert!(routed_budget(&model, 0..1, model.config().dims.experts as usize + 1).is_err());
        for layer in 0..layers {
            let mapped: u64 = model
                .map()
                .entries()
                .iter()
                .filter(|entry| entry.place == Place::Device && entry.layer == Some(layer))
                .map(|entry| entry.staged_device_bytes())
                .sum();
            assert_eq!(
                upload_group_mapped(&model, Some(layer)).unwrap() as u64,
                mapped
            );
            assert!(upload_group_upper(&model, Some(layer)).unwrap() as u64 >= mapped);
        }
        assert!(
            upload_group_upper(&model, None).unwrap() as u64
                >= model
                    .map()
                    .entries()
                    .iter()
                    .filter(|entry| entry.place == Place::Device && entry.layer.is_none())
                    .map(|entry| entry.staged_device_bytes())
                    .sum::<u64>()
        );
        assert!(upload_group_upper(&model, Some(layers)).is_err());
    }

    #[test]
    fn sums_records_and_checks_overflow() {
        let mut total = RoutedBudget {
            stacks: 0,
            pinned_records: 0,
        };
        add_layer(&mut total, 20, 7).unwrap();
        add_layer(&mut total, 30, 11).unwrap();
        assert_eq!(
            total,
            RoutedBudget {
                stacks: 50,
                pinned_records: 18
            }
        );
        assert!(add_layer(&mut total, usize::MAX, 1).is_err());
        assert_eq!(total.stacks, 50);
    }

    fn qsa_step_context_bytes(
        model: &GgufModel,
        positions: usize,
        kv_storage: crate::family::kv_format::KvFormat,
        index_format: crate::family::step::layout::QsaIndexFormat,
    ) -> u64 {
        use crate::family::{
            kv_format::KvRowShape,
            step::layout::{AttentionSpec, QsaIndexerSpec, StepStateLayout},
        };
        let model_shape = model.config().model_shape().unwrap();
        let cached_layers = model.config().kinds().iter().filter(|&&qsa| qsa).count();
        let qsa_dims = model_shape.qsa.dims();
        let indexer =
            QsaIndexerSpec::with_format(qsa_dims.ratio, qsa_dims.idx_dim, index_format).unwrap();
        let spec = AttentionSpec::uniform(
            kv_storage,
            KvRowShape {
                heads_kv: u64::from(qsa_dims.heads_kv),
                head_dim: u64::from(qsa_dims.head_dim),
            },
            None,
        )
        .with_indexer(indexer);
        let mut builder = StepStateLayout::builder(positions);
        for _ in 0..cached_layers {
            builder = builder.push_attention(spec);
        }
        builder.finalize().unwrap().kv_exact_bytes() as u64
    }

    #[test]
    fn staged_load_ledger_adopts_kv_plus_index_keys_once_and_matches_actual_slots() {
        use super::super::plan::Card;
        use crate::family::{
            kv_format::KvFormat as StorageKvFormat,
            mem::{
                HostFacts, HostMemory, PhysicalMemoryDomain, ResourceCategory, ResourceLedger,
                resource_ledger::TierPlanAdoption,
            },
            qwen::flash_next::moe::context_budget::KvFormat,
            step::layout::QsaIndexFormat,
        };

        const GIB: u64 = 1 << 30;
        const MIB: u64 = 1 << 20;
        const POSITIONS: usize = 262_144;

        let file = write_flash(&Spec::default());
        let model = GgufModel::open(&file.first).unwrap().unwrap();
        let layers = model.config().layers();
        let slots = model.config().top_k() + 1;
        let routed = routed_budget(&model, 0..layers, slots).unwrap();
        let allocation = ExpertAllocation::for_model(&model, slots).unwrap();
        assert_eq!(routed.stacks, allocation.device_bytes);

        let facts = HostFacts::from_meminfo(
            "staged-gguf-ledger",
            &format!(
                "MemTotal: {} kB\nMemAvailable: {} kB\n",
                (128 * GIB) >> 10,
                (96 * GIB) >> 10
            ),
            None,
        )
        .unwrap()
        .with_process_resident(2 * GIB);

        let total_vram = 64 * GIB;
        let free_before = 48 * GIB;
        let card = Card {
            free_vram: free_before,
            host: HostMemory::of(&facts),
            ring_budget: 0,
        };
        let staged_plan = model.load_plan_staged(card).unwrap();

        let mut kv_totals = [0u64; 2];
        for (i, index_format) in [QsaIndexFormat::F32, QsaIndexFormat::Int8G32]
            .into_iter()
            .enumerate()
        {
            let load = staged_plan
                .with_index_format(index_format)
                .at_context(POSITIONS as u64, KvFormat::F16, slots)
                .unwrap();
            assert!(
                load.context.plan.slots_per_layer() > slots,
                "planner capacity exceeds gguf_start top_k+1 bank, requiring actual device_expert_bytes"
            );

            let step_context_bytes =
                qsa_step_context_bytes(&model, POSITIONS, StorageKvFormat::F16, index_format);
            assert_eq!(step_context_bytes, load.kv_bytes);
            kv_totals[i] = step_context_bytes;

            let (adopted, (dev_experts, dev_staging), (host_experts, host_staging)) =
                staged_load_args(
                    &load,
                    step_context_bytes,
                    routed.stacks as u64,
                    routed.pinned_records as u64,
                );
            assert_eq!(dev_experts, Some(routed.stacks as u64));
            assert_eq!(dev_staging, 0);
            assert_eq!(host_experts, 0);
            assert_eq!(host_staging, routed.pinned_records as u64);

            let extra_device_overhead = 512 * MIB;
            let post_alloc_used = adopted.trunk_bytes
                + step_context_bytes
                + routed.stacks as u64
                + extra_device_overhead;
            let ledger = ResourceLedger::from_host_facts(
                &facts,
                total_vram,
                total_vram - post_alloc_used,
                0,
            );
            ledger.adopt_tier_plan(TierPlanAdoption {
                plan: &adopted.context.plan,
                dense_bytes: adopted.trunk_bytes,
                kv_bytes: adopted.kv_bytes,
                device_staging_bytes: dev_staging,
                device_expert_bytes: dev_experts,
                host_expert_bytes: Some(host_experts),
                host_staging_bytes: host_staging,
            });
            let snap = ledger.snapshot();
            let dev = snap.domain(PhysicalMemoryDomain::DiscreteDevice);
            assert_eq!(
                dev.committed_physical_bytes(),
                post_alloc_used,
                "{index_format:?}: total VRAM must conserve without double-counting IndexKeys"
            );
            assert_eq!(
                dev.external_usage_bytes, extra_device_overhead,
                "{index_format:?}: only un-adopted runtime/scratch overhead remains in external_usage_bytes"
            );
            assert_eq!(
                snap.category(
                    PhysicalMemoryDomain::DiscreteDevice,
                    ResourceCategory::GlobalKv
                )
                .backed_bytes,
                step_context_bytes,
                "{index_format:?}: GlobalKv charges KV + IndexKeys once"
            );
            assert_eq!(
                snap.category(
                    PhysicalMemoryDomain::DiscreteDevice,
                    ResourceCategory::DenseWeights
                )
                .backed_bytes,
                adopted.trunk_bytes
            );
            assert_eq!(
                snap.category(
                    PhysicalMemoryDomain::DiscreteDevice,
                    ResourceCategory::ExpertWeights
                )
                .backed_bytes,
                routed.stacks as u64
            );
            assert_eq!(
                snap.category(
                    PhysicalMemoryDomain::HostRam,
                    ResourceCategory::ExpertWeights
                )
                .backed_bytes,
                0
            );
            let host_staging_metrics = snap.category(
                PhysicalMemoryDomain::HostRam,
                ResourceCategory::StagingBuffers,
            );
            assert_eq!(
                host_staging_metrics.backed_bytes,
                routed.pinned_records as u64
            );
            assert_eq!(
                host_staging_metrics.pinned_bytes,
                routed.pinned_records as u64
            );
        }
        // 12 QSA layers * (262,144 / 4 = 65,536 blocks) * (512 - 136 = 376 B) = 295,698,432 B (282 MiB).
        assert_eq!(kv_totals[0] - kv_totals[1], 295_698_432);
    }

    #[test]
    fn staged_load_args_reconciles_f32_cache_and_unaligned_context_without_double_counting() {
        use super::super::plan::Card;
        use crate::family::{
            kv_format::KvFormat as StorageKvFormat,
            mem::{
                HostFacts, HostMemory, PhysicalMemoryDomain, ProductionLedgerTopology,
                ResourceCategory, ResourceLedger, resource_ledger::TierPlanAdoption,
            },
            qwen::flash_next::moe::context_budget::KvFormat,
            step::layout::QsaIndexFormat,
        };

        const GIB: u64 = 1 << 30;
        const MIB: u64 = 1 << 20;
        const POSITIONS: usize = 4_097;

        let file = write_flash(&Spec::default());
        let model = GgufModel::open(&file.first).unwrap().unwrap();
        let layers = model.config().layers();
        let slots = model.config().top_k() + 1;
        let routed = routed_budget(&model, 0..layers, slots).unwrap();
        let facts = HostFacts::from_meminfo(
            "staged-gguf-f32-kv",
            &format!(
                "MemTotal: {} kB\nMemAvailable: {} kB\n",
                (128 * GIB) >> 10,
                (96 * GIB) >> 10
            ),
            None,
        )
        .unwrap();
        let load = model
            .load_plan_staged(Card {
                free_vram: 48 * GIB,
                host: HostMemory::of(&facts),
                ring_budget: 0,
            })
            .unwrap()
            .with_index_format(QsaIndexFormat::Int8G32)
            .at_context(POSITIONS as u64, KvFormat::F16, slots)
            .unwrap();

        let step_context_bytes = qsa_step_context_bytes(
            &model,
            POSITIONS,
            StorageKvFormat::F32,
            QsaIndexFormat::Int8G32,
        );
        assert!(step_context_bytes > load.kv_bytes);

        let (adopted, (dev_experts, dev_staging), (host_experts, host_staging)) = staged_load_args(
            &load,
            step_context_bytes,
            routed.stacks as u64,
            routed.pinned_records as u64,
        );
        assert_eq!(adopted.kv_bytes, step_context_bytes);

        let extra_unified_overhead = 512 * MIB;
        let allocated_total = adopted.trunk_bytes
            + step_context_bytes
            + routed.stacks as u64
            + routed.pinned_records as u64;
        let unified_total = 128 * GIB;
        let rss_after_alloc = allocated_total + extra_unified_overhead;
        let unified_facts =
            HostFacts::from_unified(unified_total).with_process_resident(rss_after_alloc);
        let unified = ResourceLedger::from_production_topology(ProductionLedgerTopology::Unified {
            facts: &unified_facts,
            dynamic_available_bytes: Some(unified_total - rss_after_alloc),
            working_set_ceiling_bytes: Some(96 * GIB),
            accelerator_static_reserve_bytes: 0,
        });
        let before_total = unified
            .snapshot()
            .domain(PhysicalMemoryDomain::UnifiedMemory)
            .committed_physical_bytes();
        unified.adopt_tier_plan(TierPlanAdoption {
            plan: &adopted.context.plan,
            dense_bytes: adopted.trunk_bytes,
            kv_bytes: adopted.kv_bytes,
            device_staging_bytes: dev_staging,
            device_expert_bytes: dev_experts,
            host_expert_bytes: Some(host_experts),
            host_staging_bytes: host_staging,
        });
        let snap = unified.snapshot();
        assert_eq!(
            snap.category(
                PhysicalMemoryDomain::UnifiedMemory,
                ResourceCategory::GlobalKv
            )
            .backed_bytes,
            step_context_bytes
        );
        assert_eq!(
            snap.category(
                PhysicalMemoryDomain::UnifiedMemory,
                ResourceCategory::StagingBuffers
            )
            .pinned_bytes,
            routed.pinned_records as u64
        );
        assert_eq!(
            snap.category(
                PhysicalMemoryDomain::UnifiedMemory,
                ResourceCategory::ExecutionWorkspace
            )
            .backed_bytes,
            extra_unified_overhead
        );
        assert_eq!(
            snap.domain(PhysicalMemoryDomain::UnifiedMemory)
                .committed_physical_bytes(),
            before_total,
            "unified adopt_tier_plan must conserve total physical RAM without host+device double-counting"
        );
    }
}
