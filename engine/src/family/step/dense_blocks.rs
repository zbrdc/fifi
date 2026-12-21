//! Shared immutable dense-weight and attention-projection block descriptors and placement
//! evaluation over existing [`LayerBlockTable`], [`BlockGranularity`], and [`Visit`] contracts.
//!
//! Phase 1 separates immutable block registration from physical memory ownership so existing
//! resident allocations (`CudaWeights`, `ResourceCategory::DenseWeights`) are accounted once
//! per unique physical block (across looped visits) without double counting or creating a second
//! weight store or replacement controller.

use std::collections::{BTreeMap, BTreeSet};

use sha2::{Digest, Sha256};

use crate::EngError;
use crate::expert_tier::{
    BlockBacking, BlockGranularity, LayerBlockTable, LogicalBlockId, LogicalBlockKind,
};
use crate::weights::{GgufHeader, GgufType};

#[cfg(feature = "native-cuda")]
use crate::family::project::cuda::{BorrowedLoader, CudaWeights, TensorKind};
#[cfg(feature = "native-cuda")]
use crate::family::step::chunk_identity::gguf_model_and_tokenizer_digests;
#[cfg(feature = "native-cuda")]
use crate::family::step::recipe::{Forward, Layer, Mixer, Site, dense_tensors, gate_fuses};
#[cfg(feature = "native-cuda")]
use crate::family::step::trunk_recipe::{Model, Visit, layers, tensors};
#[cfg(feature = "native-cuda")]
use crate::kernels::cuda::CudaContext;
#[cfg(feature = "native-cuda")]
use crate::weights::GgufWeights;

const IMMUTABLE_WEIGHT_DOMAIN: &[u8] = b"fifi-immutable-weight-v1";
const HEAD_TAIL_BLOCK: u32 = u32::MAX;
const DEFAULT_TRANSFER_CHUNK_BYTES: u64 = 2 * 1024 * 1024;
const DEFAULT_PCIE_NS_PER_BYTE: f64 = 1.0 / 24.0; // ~24 GB/s PCIe Gen4 baseline prior when uncalibrated

/// Runtime tensor representation on device/host, kept distinct from on-disk [`GgufType`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum RuntimeWeightRepr {
    NativeGguf(GgufType),
    TiledNative,
    RawF32,
    HostMapped(GgufType),
}

impl RuntimeWeightRepr {
    const fn tag(self) -> u8 {
        match self {
            Self::NativeGguf(_) => 1,
            Self::TiledNative => 2,
            Self::RawF32 => 3,
            Self::HostMapped(_) => 5,
        }
    }
}

/// Resolved runtime sizing & representation for one tensor inside a physical weight block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ResolvedTensorFootprint {
    pub(crate) repr: RuntimeWeightRepr,
    pub(crate) device_bytes: u64,
    pub(crate) host_mapped_bytes: u64,
    pub(crate) backing: BlockBacking,
}

/// Portable single-visit step input decoupled from any specific model family's recipe type.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct DenseVisitStep {
    pub(crate) physical_block: usize,
    pub(crate) attention_tensors: Vec<String>,
    pub(crate) dense_tensors: Vec<String>,
}

/// Unambiguous immutable identity of a tensor weight bound to checkpoint ownership, checkpoint
/// location, stored format, and runtime representation (never keyed on `Visit.block` alone).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ImmutableTensorIdentity {
    pub(crate) name: String,
    pub(crate) ggml_type: GgufType,
    pub(crate) runtime_repr: RuntimeWeightRepr,
    pub(crate) shard: usize,
    pub(crate) abs_offset: u64,
    pub(crate) file_bytes: u64,
    pub(crate) device_bytes: u64,
    pub(crate) host_mapped_bytes: u64,
    pub(crate) identity_digest: [u8; 32],
}

impl ImmutableTensorIdentity {
    fn from_header(
        model_digest: [u8; 32],
        kind: LogicalBlockKind,
        name: &str,
        header: Option<&GgufHeader>,
        footprint: ResolvedTensorFootprint,
    ) -> Self {
        let tensor = header.and_then(|h| h.tensor(name));
        let ggml_type = tensor.map_or_else(
            || match footprint.repr {
                RuntimeWeightRepr::NativeGguf(t) | RuntimeWeightRepr::HostMapped(t) => t,
                _ => GgufType::F32,
            },
            |t| t.ggml_type(),
        );
        let shard = tensor.map_or(0, |t| t.shard());
        let abs_offset = tensor.map_or(0, |t| t.abs_offset());
        let file_bytes = tensor.map_or(footprint.device_bytes, |t| t.byte_len());
        let mut h = Sha256::new();
        h.update(IMMUTABLE_WEIGHT_DOMAIN);
        h.update(model_digest);
        h.update([block_kind_tag(kind)]);
        h.update((name.len() as u64).to_le_bytes());
        h.update(name.as_bytes());
        h.update([ggml_type_tag(ggml_type), footprint.repr.tag()]);
        h.update((shard as u64).to_le_bytes());
        h.update(abs_offset.to_le_bytes());
        h.update(file_bytes.to_le_bytes());
        if let Some(t) = tensor {
            h.update((t.dims().len() as u64).to_le_bytes());
            for &dim in t.dims() {
                h.update(dim.to_le_bytes());
            }
        }
        Self {
            name: name.to_owned(),
            ggml_type,
            runtime_repr: footprint.repr,
            shard,
            abs_offset,
            file_bytes,
            device_bytes: footprint.device_bytes,
            host_mapped_bytes: footprint.host_mapped_bytes,
            identity_digest: h.finalize().into(),
        }
    }
}

/// Deduplicated physical immutable weight block (`DenseWeight` or `AttentionProj`) tracked via
/// [`LayerBlockTable`] and [`BlockGranularity`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct DenseWeightBlockEntry {
    pub(crate) physical_block: u32,
    pub(crate) kind: LogicalBlockKind,
    pub(crate) logical_id: LogicalBlockId,
    pub(crate) table: LayerBlockTable,
    pub(crate) tensors: Vec<ImmutableTensorIdentity>,
    pub(crate) device_bytes: u64,
    pub(crate) host_mapped_bytes: u64,
    pub(crate) visit_count: usize,
    pub(crate) visit_positions: Vec<usize>,
    pub(crate) backing: BlockBacking,
}

impl DenseWeightBlockEntry {
    pub(crate) fn total_bytes(&self) -> u64 {
        self.device_bytes.saturating_add(self.host_mapped_bytes)
    }
}

/// Authoritative descriptor registry over deduplicated dense and attention-projection blocks for
/// one loaded model checkpoint.
#[derive(Clone, Debug)]
pub(crate) struct DenseWeightRegistry {
    model_digest: [u8; 32],
    entries: Vec<DenseWeightBlockEntry>,
    trunk_visit_blocks: Vec<usize>,
    unique_device_bytes: u64,
    unique_host_mapped_bytes: u64,
    total_revisited_logical_bytes: u64,
}

impl DenseWeightRegistry {
    /// Builds deduplicated [`LayerBlockTable`] descriptors from portable visit steps and a tensor
    /// footprint resolver, optionally including global head tensors (`output.weight`,
    /// `output_norm.weight`).
    pub(crate) fn build_from_schedule(
        model_digest: [u8; 32],
        header: Option<&GgufHeader>,
        visit_steps: &[DenseVisitStep],
        transfer_chunk_bytes: u64,
        include_head_tail: bool,
        mut resolve: impl FnMut(&str) -> Option<ResolvedTensorFootprint>,
    ) -> Result<Self, EngError> {
        let short_digest: [u8; 8] = model_digest[..8]
            .try_into()
            .map_err(|_| EngError::MemoryPlan("dense_blocks: invalid digest slice".into()))?;
        let chunk_bytes = transfer_chunk_bytes.max(256);

        let mut grouped: BTreeMap<(u32, LogicalBlockKind), PendingBlock> = BTreeMap::new();
        let mut claimed_tensors = BTreeSet::new();

        for (visit_idx, step) in visit_steps.iter().enumerate() {
            let physical_block = u32::try_from(step.physical_block).unwrap_or(u32::MAX - 1);
            record_kind_visit(
                &mut grouped,
                &mut claimed_tensors,
                physical_block,
                LogicalBlockKind::AttentionProj,
                visit_idx,
                &step.attention_tensors,
                &mut resolve,
            );
            record_kind_visit(
                &mut grouped,
                &mut claimed_tensors,
                physical_block,
                LogicalBlockKind::DenseWeight,
                visit_idx,
                &step.dense_tensors,
                &mut resolve,
            );
        }

        if include_head_tail {
            let tail_names = vec!["output.weight".to_owned(), "output_norm.weight".to_owned()];
            record_kind_visit(
                &mut grouped,
                &mut claimed_tensors,
                HEAD_TAIL_BLOCK,
                LogicalBlockKind::DenseWeight,
                usize::MAX,
                &tail_names,
                &mut resolve,
            );
        }

        let mut entries = Vec::with_capacity(grouped.len());
        let mut unique_device_bytes = 0u64;
        let mut unique_host_mapped_bytes = 0u64;
        let mut total_revisited_logical_bytes = 0u64;

        for ((physical_block, kind), pending) in grouped {
            if pending.tensor_footprints.is_empty() {
                continue;
            }
            let entry = materialize_entry(
                model_digest,
                short_digest,
                header,
                physical_block,
                kind,
                pending,
                chunk_bytes,
            )?;
            unique_device_bytes = unique_device_bytes.saturating_add(entry.device_bytes);
            unique_host_mapped_bytes =
                unique_host_mapped_bytes.saturating_add(entry.host_mapped_bytes);
            let visits_factor = (entry.visit_count as u64).max(1);
            total_revisited_logical_bytes = total_revisited_logical_bytes
                .saturating_add(entry.total_bytes().saturating_mul(visits_factor));
            entries.push(entry);
        }

        Ok(Self {
            model_digest,
            entries,
            trunk_visit_blocks: visit_steps.iter().map(|s| s.physical_block).collect(),
            unique_device_bytes,
            unique_host_mapped_bytes,
            total_revisited_logical_bytes,
        })
    }

    /// Production constructor from a loaded native CUDA dense model and its `GgufHeader`.
    #[cfg(feature = "native-cuda")]
    pub(crate) fn from_cuda_load(
        header: &GgufHeader,
        visits: &[Visit],
        layers: &[Layer],
        weights: &CudaWeights,
        device_id: u32,
        transfer_chunk_bytes: u64,
    ) -> Result<Self, EngError> {
        if visits.len() != layers.len() {
            return Err(EngError::BadRequest(format!(
                "dense_blocks: visit count ({}) differs from layer count ({})",
                visits.len(),
                layers.len()
            )));
        }
        let (model_digest, _) = gguf_model_and_tokenizer_digests(header);
        let steps: Vec<DenseVisitStep> = visits
            .iter()
            .zip(layers.iter())
            .map(|(visit, layer)| {
                let (attention_tensors, dense_tensors) = partition_layer_tensors(layer);
                DenseVisitStep {
                    physical_block: visit.block,
                    attention_tensors,
                    dense_tensors,
                }
            })
            .collect();
        Self::build_from_schedule(
            model_digest,
            Some(header),
            &steps,
            transfer_chunk_bytes.max(DEFAULT_TRANSFER_CHUNK_BYTES),
            true,
            |name| {
                let w = weights.get(name)?;
                let ggml_type = match w {
                    crate::family::project::cuda::CudaWeight::Native { weight, .. } => {
                        weight.quant().gguf()
                    }
                    _ => header.tensor(name).map_or(GgufType::F32, |t| t.ggml_type()),
                };
                let device_bytes = w.physical_device_bytes() as u64;
                let host_mapped_bytes = w.host_mapped_bytes() as u64;
                let repr = if host_mapped_bytes > 0 && device_bytes == 0 {
                    RuntimeWeightRepr::HostMapped(ggml_type)
                } else {
                    match w.kind() {
                        TensorKind::Native => RuntimeWeightRepr::NativeGguf(ggml_type),
                        TensorKind::Tiled => RuntimeWeightRepr::TiledNative,
                        TensorKind::Raw => RuntimeWeightRepr::RawF32,
                    }
                };
                let backing = if device_bytes > 0 {
                    BlockBacking::DeviceDirect { device_id }
                } else if host_mapped_bytes > 0 {
                    BlockBacking::HostPinned
                } else {
                    BlockBacking::Unassigned
                };
                Some(ResolvedTensorFootprint {
                    repr,
                    device_bytes,
                    host_mapped_bytes,
                    backing,
                })
            },
        )
    }

    #[cfg(test)]
    pub(crate) fn model_digest(&self) -> [u8; 32] {
        self.model_digest
    }

    #[cfg(test)]
    pub(crate) fn short_digest(&self) -> [u8; 8] {
        self.model_digest[..8].try_into().unwrap_or([0; 8])
    }

    #[cfg(test)]
    pub(crate) fn entries(&self) -> &[DenseWeightBlockEntry] {
        &self.entries
    }

    #[cfg(test)]
    pub(crate) fn unique_device_bytes(&self) -> u64 {
        self.unique_device_bytes
    }

    #[cfg(test)]
    pub(crate) fn unique_host_mapped_bytes(&self) -> u64 {
        self.unique_host_mapped_bytes
    }

    #[cfg(test)]
    pub(crate) fn total_revisited_logical_bytes(&self) -> u64 {
        self.total_revisited_logical_bytes
    }

    pub(crate) fn kind_counts(&self) -> (usize, usize) {
        let mut attn = 0usize;
        let mut dense = 0usize;
        for entry in &self.entries {
            match entry.kind {
                LogicalBlockKind::AttentionProj => attn += 1,
                LogicalBlockKind::DenseWeight => dense += 1,
                _ => {}
            }
        }
        (attn, dense)
    }

    /// Verifies that descriptor totals do not exceed or double-count actual resident ownership.
    pub(crate) fn verify_non_double_counting(
        &self,
        actual_device_bytes: u64,
        actual_host_mapped_bytes: u64,
    ) -> Result<(), EngError> {
        if self.unique_device_bytes != actual_device_bytes
            || self.unique_host_mapped_bytes != actual_host_mapped_bytes
        {
            return Err(EngError::MemoryPlan(format!(
                "dense_blocks accounting mismatch: descriptors(dev={}, host={}) != physical(dev={}, host={})",
                self.unique_device_bytes,
                self.unique_host_mapped_bytes,
                actual_device_bytes,
                actual_host_mapped_bytes
            )));
        }
        Ok(())
    }

    pub(crate) fn profile_summary(&self) -> serde_json::Value {
        let (attn_blocks, dense_blocks) = self.kind_counts();
        let trunk_bytes: u64 = self
            .entries
            .iter()
            .filter(|e| e.physical_block != HEAD_TAIL_BLOCK)
            .map(DenseWeightBlockEntry::total_bytes)
            .sum();
        let half_budget = trunk_bytes / 2;
        let fixed_50 =
            self.evaluate_placement(DensePlacementPolicy::FixedPrefix, half_budget, None);
        let freq_50 = self.evaluate_placement(
            DensePlacementPolicy::FrequencyAndTransferCost,
            half_budget,
            None,
        );
        let next_50 = self.evaluate_placement(
            DensePlacementPolicy::DeterministicNextUse,
            half_budget,
            None,
        );
        serde_json::json!({
            "attn_blocks": attn_blocks,
            "dense_blocks": dense_blocks,
            "unique_device_bytes": self.unique_device_bytes,
            "unique_host_mapped_bytes": self.unique_host_mapped_bytes,
            "total_revisited_logical_bytes": self.total_revisited_logical_bytes,
            "model_short_digest": format!(
                "{:02x}{:02x}{:02x}{:02x}",
                self.model_digest[0],
                self.model_digest[1],
                self.model_digest[2],
                self.model_digest[3]
            ),
            "placement_50pct": {
                "trunk_bytes": trunk_bytes,
                "budget_bytes": half_budget,
                "fixed_prefix": fixed_50.to_json(),
                "frequency_transfer_cost": freq_50.to_json(),
                "deterministic_next_use": next_50.to_json(),
            },
        })
    }

    /// Evaluates persistent vs bounded streaming placement policies across this registry's trunk
    /// schedule under an identical `physical_budget_bytes`.
    pub(crate) fn evaluate_placement(
        &self,
        policy: DensePlacementPolicy,
        physical_budget_bytes: u64,
        transfer_ns_per_byte: Option<f64>,
    ) -> DensePlacementEvaluation {
        let ns_per_byte = transfer_ns_per_byte
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(DEFAULT_PCIE_NS_PER_BYTE);

        let trunk_blocks = collect_trunk_physical_blocks(&self.entries);
        let schedule = expand_visit_schedule(&self.trunk_visit_blocks, &trunk_blocks);
        let resident_mask = match policy {
            DensePlacementPolicy::FixedPrefix => {
                select_fixed_prefix(&trunk_blocks, physical_budget_bytes)
            }
            DensePlacementPolicy::FrequencyAndTransferCost => {
                select_frequency_transfer_cost(&trunk_blocks, physical_budget_bytes)
            }
            DensePlacementPolicy::DeterministicNextUse => {
                return simulate_deterministic_next_use(
                    policy,
                    &trunk_blocks,
                    &schedule,
                    physical_budget_bytes,
                    ns_per_byte,
                );
            }
        };

        score_static_persistent_mask(
            policy,
            &trunk_blocks,
            &schedule,
            &resident_mask,
            ns_per_byte,
        )
    }

    /// Deterministic next-use prefetch candidate ahead of `current_visit`: returns the first
    /// non-resident physical block along cyclic `Visit` order.
    #[cfg(test)]
    pub(crate) fn next_prefetch_block(
        &self,
        current_visit: usize,
        resident_physical_blocks: &BTreeSet<u32>,
    ) -> Option<u32> {
        let len = self.trunk_visit_blocks.len();
        if len == 0 {
            return None;
        }
        for step in 1..=len {
            let idx = (current_visit % len + step % len) % len;
            let block = u32::try_from(self.trunk_visit_blocks[idx]).ok()?;
            if !resident_physical_blocks.contains(&block) {
                return Some(block);
            }
        }
        None
    }
}

/// Shared CUDA load helper for native dense/looped lineage models (`Model`).
#[cfg(feature = "native-cuda")]
pub(crate) fn load_native_cuda_model(
    ctx: &std::rc::Rc<CudaContext>,
    file: &GgufWeights,
    model: &Model,
) -> Result<CudaWeights, EngError> {
    let (model_layers, _) = layers(&model.visits, model.blocks);
    let dense = dense_tensors(&model_layers, Some("output.weight"));
    let fuses = gate_fuses(&model_layers, model.shape.head_dim);
    BorrowedLoader::load_native_dense(ctx, file, &tensors(&model_layers), &dense, &fuses)
}

/// Loads a dense CUDA `Model` and registers deduplicated `DenseWeight` / `AttentionProj`
/// descriptors without double counting looped visits.
#[cfg(feature = "native-cuda")]
pub(crate) fn open_dense_card_weights(
    ctx: &std::rc::Rc<CudaContext>,
    gguf: &GgufWeights,
    model: &Model,
) -> Result<(CudaWeights, Option<DenseWeightRegistry>), EngError> {
    let loaded = load_native_cuda_model(ctx, gguf, model)?;
    let (model_layers, _) = layers(&model.visits, model.blocks);
    let dev_id = u32::try_from(ctx.device()).unwrap_or(0);
    let registry = DenseWeightRegistry::from_cuda_load(
        gguf.header(),
        &model.visits,
        &model_layers,
        &loaded,
        dev_id,
        DEFAULT_TRANSFER_CHUNK_BYTES,
    )?;
    registry.verify_non_double_counting(
        loaded.physical_device_bytes() as u64,
        loaded.host_mapped_bytes() as u64,
    )?;
    Ok((loaded, Some(registry)))
}

/// Shared structured `load_profile` logger for card load telemetry.
#[cfg(feature = "native-cuda")]
pub(crate) fn log_card_load_profile(
    profile_on: bool,
    timings_ms: [f64; 5],
    dense_blocks: Option<&DenseWeightRegistry>,
) {
    if !profile_on {
        return;
    }
    let [
        cuda_ctx_ms,
        gguf_open_ms,
        weights_upload_ms,
        step_init_ms,
        total_ms,
    ] = timings_ms;
    let r = |v: f64| (v * 10.0).round() / 10.0;
    let dense_info = dense_blocks.map(DenseWeightRegistry::profile_summary);
    eprintln!(
        "fifi: load_profile {}",
        serde_json::json!({
            "family": "qwen36",
            "phase": "load_card_step",
            "cuda_ctx_ms": r(cuda_ctx_ms),
            "gguf_open_ms": r(gguf_open_ms),
            "weights_upload_ms": r(weights_upload_ms),
            "step_init_ms": r(step_init_ms),
            "total_ms": r(total_ms),
            "dense_blocks": dense_info,
        })
    );
}

/// Strategy under evaluation for immutable weight residency under a constrained physical budget.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DensePlacementPolicy {
    /// Comparison baseline only: retain lowest physical block indices (`0..k`) that fit.
    FixedPrefix,
    /// Belady cyclic MIN lookahead across ordered `Visit` steps.
    DeterministicNextUse,
    /// Repeated-layer access frequency + measured transfer cost per byte, tie-broken by shortest
    /// next-use distance across visits.
    FrequencyAndTransferCost,
}

/// Quantified transfer, residency, and recurrent-reuse metrics under one physical budget.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct DensePlacementEvaluation {
    pub(crate) policy: DensePlacementPolicy,
    pub(crate) resident_unique_blocks: usize,
    pub(crate) resident_bytes: u64,
    pub(crate) pcie_bytes_transferred_per_pass: u64,
    pub(crate) pcie_bytes_avoided_per_pass: u64,
    pub(crate) reloads_per_pass: usize,
    pub(crate) recurrent_visit_hits: usize,
    pub(crate) estimated_transfer_ms_per_pass: f64,
}

impl DensePlacementEvaluation {
    fn to_json(&self) -> serde_json::Value {
        let policy = match self.policy {
            DensePlacementPolicy::FixedPrefix => "fixed_prefix",
            DensePlacementPolicy::DeterministicNextUse => "deterministic_next_use",
            DensePlacementPolicy::FrequencyAndTransferCost => "frequency_transfer_cost",
        };
        serde_json::json!({
            "policy": policy,
            "resident_unique_blocks": self.resident_unique_blocks,
            "resident_bytes": self.resident_bytes,
            "pcie_bytes_transferred_per_pass": self.pcie_bytes_transferred_per_pass,
            "pcie_bytes_avoided_per_pass": self.pcie_bytes_avoided_per_pass,
            "reloads_per_pass": self.reloads_per_pass,
            "recurrent_visit_hits": self.recurrent_visit_hits,
            "estimated_transfer_ms_per_pass": (self.estimated_transfer_ms_per_pass * 100.0).round() / 100.0,
        })
    }
}

struct PendingBlock {
    tensor_footprints: Vec<(String, ResolvedTensorFootprint)>,
    visit_positions: Vec<usize>,
    backing: BlockBacking,
}

#[derive(Clone, Copy)]
struct TrunkPhysicalBlock {
    physical_block: u32,
    bytes: u64,
    visits_per_pass: usize,
    first_visit_pos: usize,
}

fn collect_trunk_physical_blocks(entries: &[DenseWeightBlockEntry]) -> Vec<TrunkPhysicalBlock> {
    let mut per_block: BTreeMap<u32, TrunkPhysicalBlock> = BTreeMap::new();
    for entry in entries {
        if entry.physical_block == HEAD_TAIL_BLOCK {
            continue;
        }
        let first_pos = entry.visit_positions.first().copied().unwrap_or(usize::MAX);
        per_block
            .entry(entry.physical_block)
            .and_modify(|agg| {
                agg.bytes = agg.bytes.saturating_add(entry.total_bytes());
                agg.visits_per_pass = agg.visits_per_pass.max(entry.visit_count);
                agg.first_visit_pos = agg.first_visit_pos.min(first_pos);
            })
            .or_insert(TrunkPhysicalBlock {
                physical_block: entry.physical_block,
                bytes: entry.total_bytes(),
                visits_per_pass: entry.visit_count.max(1),
                first_visit_pos: first_pos,
            });
    }
    per_block.into_values().collect()
}

fn expand_visit_schedule(
    visit_blocks: &[usize],
    trunk_blocks: &[TrunkPhysicalBlock],
) -> Vec<usize> {
    let index_by_block: BTreeMap<u32, usize> = trunk_blocks
        .iter()
        .enumerate()
        .map(|(i, b)| (b.physical_block, i))
        .collect();
    visit_blocks
        .iter()
        .filter_map(|&b| {
            u32::try_from(b)
                .ok()
                .and_then(|u| index_by_block.get(&u).copied())
        })
        .collect()
}

fn select_fixed_prefix(blocks: &[TrunkPhysicalBlock], budget_bytes: u64) -> Vec<bool> {
    let mut resident = vec![false; blocks.len()];
    let mut used = 0u64;
    for (idx, blk) in blocks.iter().enumerate() {
        if blk.bytes > 0 && used.saturating_add(blk.bytes) <= budget_bytes {
            used = used.saturating_add(blk.bytes);
            resident[idx] = true;
        }
    }
    resident
}

fn select_frequency_transfer_cost(blocks: &[TrunkPhysicalBlock], budget_bytes: u64) -> Vec<bool> {
    let mut indices: Vec<usize> = (0..blocks.len()).collect();
    indices.sort_by(|&a, &b| {
        let ba = &blocks[a];
        let bb = &blocks[b];
        // Maximize transfers avoided per byte (= visits_per_pass since transfer cost is proportional
        // to bytes), breaking ties by earlier first_visit_pos (shorter initial wait distance).
        bb.visits_per_pass
            .cmp(&ba.visits_per_pass)
            .then_with(|| ba.first_visit_pos.cmp(&bb.first_visit_pos))
            .then_with(|| ba.physical_block.cmp(&bb.physical_block))
    });
    let mut resident = vec![false; blocks.len()];
    let mut used = 0u64;
    for idx in indices {
        let bytes = blocks[idx].bytes;
        if bytes > 0 && used.saturating_add(bytes) <= budget_bytes {
            used = used.saturating_add(bytes);
            resident[idx] = true;
        }
    }
    resident
}

fn score_static_persistent_mask(
    policy: DensePlacementPolicy,
    blocks: &[TrunkPhysicalBlock],
    schedule: &[usize],
    resident_mask: &[bool],
    ns_per_byte: f64,
) -> DensePlacementEvaluation {
    let resident_bytes: u64 = blocks
        .iter()
        .zip(resident_mask)
        .filter(|(_, res)| **res)
        .map(|(b, _)| b.bytes)
        .sum();
    let resident_unique_blocks = resident_mask.iter().filter(|&&r| r).count();

    let mut transferred = 0u64;
    let mut avoided = 0u64;
    let mut reloads = 0usize;
    let mut recurrent_hits = 0usize;
    let mut visit_seen_in_pass = vec![0usize; blocks.len()];

    for &blk_idx in schedule {
        let blk_bytes = blocks[blk_idx].bytes;
        visit_seen_in_pass[blk_idx] += 1;
        if resident_mask[blk_idx] {
            avoided = avoided.saturating_add(blk_bytes);
            if visit_seen_in_pass[blk_idx] > 1 {
                recurrent_hits += 1;
            }
        } else {
            transferred = transferred.saturating_add(blk_bytes);
            reloads += 1;
        }
    }

    DensePlacementEvaluation {
        policy,
        resident_unique_blocks,
        resident_bytes,
        pcie_bytes_transferred_per_pass: transferred,
        pcie_bytes_avoided_per_pass: avoided,
        reloads_per_pass: reloads,
        recurrent_visit_hits: recurrent_hits,
        estimated_transfer_ms_per_pass: (transferred as f64 * ns_per_byte) / 1e6,
    }
}

fn simulate_deterministic_next_use(
    policy: DensePlacementPolicy,
    blocks: &[TrunkPhysicalBlock],
    schedule: &[usize],
    budget_bytes: u64,
    ns_per_byte: f64,
) -> DensePlacementEvaluation {
    let n = schedule.len();
    if n == 0 || blocks.is_empty() {
        return DensePlacementEvaluation {
            policy,
            resident_unique_blocks: 0,
            resident_bytes: 0,
            pcie_bytes_transferred_per_pass: 0,
            pcie_bytes_avoided_per_pass: 0,
            reloads_per_pass: 0,
            recurrent_visit_hits: 0,
            estimated_transfer_ms_per_pass: 0.0,
        };
    }

    // Pre-seed steady-state lookahead cache using repeated-layer priority, then run two cyclic
    // passes and measure the second (steady-state token pass).
    let mut in_cache = select_frequency_transfer_cost(blocks, budget_bytes);
    let mut used_bytes: u64 = blocks
        .iter()
        .zip(&in_cache)
        .filter(|(_, r)| **r)
        .map(|(b, _)| b.bytes)
        .sum();

    let mut transferred = 0u64;
    let mut avoided = 0u64;
    let mut reloads = 0usize;
    let mut recurrent_hits = 0usize;

    for pass in 0..2 {
        let mut seen_this_pass = vec![0usize; blocks.len()];
        for (pos, &blk_idx) in schedule.iter().enumerate() {
            seen_this_pass[blk_idx] += 1;
            let bytes = blocks[blk_idx].bytes;
            if in_cache[blk_idx] {
                if pass == 1 {
                    avoided = avoided.saturating_add(bytes);
                    if seen_this_pass[blk_idx] > 1 {
                        recurrent_hits += 1;
                    }
                }
                continue;
            }
            if pass == 1 {
                transferred = transferred.saturating_add(bytes);
                reloads += 1;
            }
            if bytes > budget_bytes {
                continue;
            }
            while used_bytes.saturating_add(bytes) > budget_bytes {
                let Some(victim) = pick_furthest_next_use(&in_cache, schedule, pos) else {
                    break;
                };
                in_cache[victim] = false;
                used_bytes = used_bytes.saturating_sub(blocks[victim].bytes);
            }
            if used_bytes.saturating_add(bytes) <= budget_bytes {
                in_cache[blk_idx] = true;
                used_bytes = used_bytes.saturating_add(bytes);
            }
        }
    }

    DensePlacementEvaluation {
        policy,
        resident_unique_blocks: in_cache.iter().filter(|&&r| r).count(),
        resident_bytes: used_bytes,
        pcie_bytes_transferred_per_pass: transferred,
        pcie_bytes_avoided_per_pass: avoided,
        reloads_per_pass: reloads,
        recurrent_visit_hits: recurrent_hits,
        estimated_transfer_ms_per_pass: (transferred as f64 * ns_per_byte) / 1e6,
    }
}

fn pick_furthest_next_use(in_cache: &[bool], schedule: &[usize], pos: usize) -> Option<usize> {
    let n = schedule.len();
    let mut best_victim = None;
    let mut best_dist = 0usize;
    for (cand, &present) in in_cache.iter().enumerate() {
        if !present {
            continue;
        }
        let dist = (1..=n)
            .find(|&d| schedule[(pos + d) % n] == cand)
            .unwrap_or(n + 1);
        if dist >= best_dist {
            best_dist = dist;
            best_victim = Some(cand);
        }
    }
    best_victim
}

#[cfg(feature = "native-cuda")]
fn partition_layer_tensors(layer: &Layer) -> (Vec<String>, Vec<String>) {
    let mut attn = Vec::new();
    if let Some(norm) = &layer.norms[0] {
        attn.push(norm.clone());
    }
    match &layer.mixer {
        Mixer::Delta { names, .. } => {
            attn.extend(names.tensors().into_iter().map(str::to_owned));
        }
        Mixer::Mamba { names, .. } => {
            attn.extend(names.tensors().into_iter().map(str::to_owned));
        }
        Mixer::Attend { scoring, .. } => attn.extend(scoring.tensors()),
        Mixer::None => {}
    }

    let mut dense = Vec::new();
    if let Some(norm) = &layer.norms[1] {
        dense.push(norm.clone());
    }
    match &layer.site {
        Site::Routed { routers, .. } => dense.extend(routers.iter().flatten().cloned()),
        Site::Mixed { halves } => dense.extend(halves.iter().flatten().cloned()),
        Site::Gated { halves } => dense.extend(halves.iter().flatten().cloned()),
        Site::StaticHyper { halves } => dense.extend(halves.iter().flatten().cloned()),
        Site::PostNorm { post, scale, .. } => {
            dense.extend(post.iter().cloned());
            dense.extend(scale.iter().cloned());
        }
        Site::DepthAttention { queries, .. } => {
            dense.extend(queries.iter().flatten().cloned());
        }
        Site::Plain => {}
    }
    match &layer.forward {
        Forward::Dense(names) => dense.extend(names.iter().cloned()),
        Forward::DenseUngated { up, down, .. } => {
            dense.push(up.clone());
            dense.push(down.clone());
        }
        _ => {}
    }
    (attn, dense)
}

fn record_kind_visit(
    grouped: &mut BTreeMap<(u32, LogicalBlockKind), PendingBlock>,
    claimed_tensors: &mut BTreeSet<String>,
    physical_block: u32,
    kind: LogicalBlockKind,
    visit_idx: usize,
    names: &[String],
    resolve: &mut impl FnMut(&str) -> Option<ResolvedTensorFootprint>,
) {
    let entry = grouped
        .entry((physical_block, kind))
        .or_insert(PendingBlock {
            tensor_footprints: Vec::new(),
            visit_positions: Vec::new(),
            backing: BlockBacking::Unassigned,
        });
    if visit_idx != usize::MAX {
        entry.visit_positions.push(visit_idx);
    }
    for name in names {
        if !claimed_tensors.insert(name.clone()) {
            continue;
        }
        let Some(fp) = resolve(name) else {
            continue;
        };
        if matches!(entry.backing, BlockBacking::Unassigned) {
            entry.backing = fp.backing;
        }
        entry.tensor_footprints.push((name.clone(), fp));
    }
}

fn materialize_entry(
    model_digest: [u8; 32],
    short_digest: [u8; 8],
    header: Option<&GgufHeader>,
    physical_block: u32,
    kind: LogicalBlockKind,
    pending: PendingBlock,
    chunk_bytes: u64,
) -> Result<DenseWeightBlockEntry, EngError> {
    let device_id = match pending.backing {
        BlockBacking::DeviceDirect { device_id } => device_id,
        _ => 0,
    };
    let mut tensors = Vec::with_capacity(pending.tensor_footprints.len());
    let mut device_bytes = 0u64;
    let mut host_mapped_bytes = 0u64;
    for (name, fp) in pending.tensor_footprints {
        let ident = ImmutableTensorIdentity::from_header(model_digest, kind, &name, header, fp);
        device_bytes = device_bytes.saturating_add(ident.device_bytes);
        host_mapped_bytes = host_mapped_bytes.saturating_add(ident.host_mapped_bytes);
        tensors.push(ident);
    }
    let total_bytes = device_bytes.saturating_add(host_mapped_bytes);
    let block_count = u32::try_from(tensors.len().max(1)).unwrap_or(u32::MAX);
    let mut table = LayerBlockTable::new_full_direct_chunked(
        short_digest,
        kind,
        physical_block,
        block_count,
        device_id,
        total_bytes,
        chunk_bytes,
    );
    if let Some(gran) = BlockGranularity::for_transfer_chunk(
        (total_bytes / u64::from(block_count)).max(1),
        chunk_bytes,
    ) {
        table.set_granularity(gran);
    }
    Ok(DenseWeightBlockEntry {
        physical_block,
        kind,
        logical_id: LogicalBlockId::new(short_digest, kind, physical_block, 0),
        table,
        tensors,
        device_bytes,
        host_mapped_bytes,
        visit_count: pending.visit_positions.len(),
        visit_positions: pending.visit_positions,
        backing: pending.backing,
    })
}

const fn block_kind_tag(kind: LogicalBlockKind) -> u8 {
    match kind {
        LogicalBlockKind::RoutedExpert => 1,
        LogicalBlockKind::DenseWeight => 2,
        LogicalBlockKind::AttentionProj => 3,
        LogicalBlockKind::SharedExpert => 4,
        LogicalBlockKind::KvShard => 5,
    }
}

const fn ggml_type_tag(ty: GgufType) -> u8 {
    match ty {
        GgufType::F32 => 0,
        GgufType::F16 => 1,
        GgufType::Bf16 => 2,
        GgufType::F64 => 3,
        GgufType::I8 => 4,
        GgufType::I16 => 5,
        GgufType::I32 => 6,
        GgufType::I64 => 7,
        GgufType::Q40 => 8,
        GgufType::Q41 => 9,
        GgufType::Q50 => 10,
        GgufType::Q51 => 11,
        GgufType::Q80 => 12,
        GgufType::Mxfp4 => 13,
        GgufType::Nvfp4 => 14,
        GgufType::Q20 => 15,
        GgufType::Q2K => 16,
        GgufType::Q3K => 17,
        GgufType::Q4K => 18,
        GgufType::Q5K => 19,
        GgufType::Q6K => 20,
        GgufType::Iq2Xxs => 21,
        GgufType::Iq2Xs => 22,
        GgufType::Iq2S => 23,
        GgufType::Iq3Xxs => 24,
        GgufType::Iq3S => 25,
        GgufType::Iq1S => 26,
        GgufType::Iq1M => 27,
        GgufType::Iq4Nl => 28,
        GgufType::Iq4Xs => 29,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn visit_step_for(block: usize) -> DenseVisitStep {
        let stem = format!("blk.{block}");
        let mut attn = vec![format!("{stem}.attn_norm.weight")];
        if block.is_multiple_of(4) {
            attn.extend([
                format!("{stem}.attn_qkv_gate.weight"),
                format!("{stem}.ssm_out.weight"),
            ]);
        } else {
            attn.extend([
                format!("{stem}.attn_q.weight"),
                format!("{stem}.attn_k.weight"),
                format!("{stem}.attn_v.weight"),
                format!("{stem}.attn_output.weight"),
            ]);
        }
        let dense = vec![
            format!("{stem}.post_attention_norm.weight"),
            format!("{stem}.ffn_gate.weight"),
            format!("{stem}.ffn_up.weight"),
            format!("{stem}.ffn_down.weight"),
        ];
        DenseVisitStep {
            physical_block: block,
            attention_tensors: attn,
            dense_tensors: dense,
        }
    }

    fn looped_sensenova_schedule() -> Vec<DenseVisitStep> {
        // Mirrors SenseNova-Loop-9B topology: 32 physical blocks across 56 logical visits
        // (`loop = [4, 28) * 2`).
        (0..56usize)
            .map(|il| {
                let p = if il < 4 {
                    il
                } else if il < 52 {
                    4 + (il - 4) % 24
                } else {
                    il - 24
                };
                let block = if p < 28 { p } else { p + 24 };
                visit_step_for(block)
            })
            .collect()
    }

    fn non_looped_schedule(blocks: usize) -> Vec<DenseVisitStep> {
        (0..blocks).map(visit_step_for).collect()
    }

    #[test]
    fn registers_dense_and_attention_blocks_without_loop_double_counting() {
        let steps = looped_sensenova_schedule();
        let digest = [0x11u8; 32];
        let registry = DenseWeightRegistry::build_from_schedule(
            digest,
            None,
            &steps,
            2 * 1024 * 1024,
            true,
            |name| {
                let bytes = if name == "output.weight" {
                    512 * 1024
                } else {
                    128 * 1024
                };
                Some(ResolvedTensorFootprint {
                    repr: RuntimeWeightRepr::NativeGguf(GgufType::Q4K),
                    device_bytes: bytes,
                    host_mapped_bytes: 0,
                    backing: BlockBacking::DeviceDirect { device_id: 0 },
                })
            },
        )
        .expect("registry builds");

        assert_eq!(registry.model_digest(), digest);
        let (attn_cnt, dense_cnt) = registry.kind_counts();
        assert_eq!(attn_cnt, 32, "32 unique AttentionProj physical blocks");
        assert_eq!(
            dense_cnt, 33,
            "32 unique trunk DenseWeight blocks + 1 output tail block"
        );
        assert!(
            registry.unique_device_bytes() < registry.total_revisited_logical_bytes(),
            "looped revisits must not double-count physical weight bytes"
        );
        registry
            .verify_non_double_counting(registry.unique_device_bytes(), 0)
            .expect("exact parity with unique physical resident bytes");
        assert!(
            registry
                .verify_non_double_counting(registry.total_revisited_logical_bytes(), 0)
                .is_err()
        );
        let summary = registry.profile_summary();
        assert_eq!(summary["attn_blocks"], 32);
        assert_eq!(summary["dense_blocks"], 33);
    }

    #[test]
    fn immutable_identities_distinguish_models_and_representations() {
        let steps = non_looped_schedule(8);
        let build = |digest: [u8; 32], repr: RuntimeWeightRepr| {
            DenseWeightRegistry::build_from_schedule(digest, None, &steps, 1 << 20, false, |_| {
                Some(ResolvedTensorFootprint {
                    repr,
                    device_bytes: 64 * 1024,
                    host_mapped_bytes: 0,
                    backing: BlockBacking::DeviceDirect { device_id: 0 },
                })
            })
            .unwrap()
        };

        let reg_a = build([0xAA; 32], RuntimeWeightRepr::NativeGguf(GgufType::Q4K));
        let reg_b = build([0xBB; 32], RuntimeWeightRepr::NativeGguf(GgufType::Q4K));
        let reg_q8 = build([0xAA; 32], RuntimeWeightRepr::NativeGguf(GgufType::Q80));

        assert_ne!(reg_a.short_digest(), reg_b.short_digest());
        assert_ne!(reg_a.entries()[0].logical_id, reg_b.entries()[0].logical_id);
        assert_ne!(
            reg_a.entries()[0].tensors[0].identity_digest,
            reg_q8.entries()[0].tensors[0].identity_digest,
            "identical model+block index with distinct runtime representation must diverge"
        );
    }

    #[test]
    fn repeated_layer_and_next_use_policies_outperform_fixed_prefix_on_looped_schedule() {
        let steps = looped_sensenova_schedule();
        // Uniform per-physical-layer footprint so each block `0..55` carries exact equal weight.
        let registry = DenseWeightRegistry::build_from_schedule(
            [0x55; 32],
            None,
            &steps,
            2 * 1024 * 1024,
            false,
            |name| {
                let bytes = if name.ends_with(".attn_norm.weight") {
                    1_000_000u64
                } else {
                    0
                };
                Some(ResolvedTensorFootprint {
                    repr: RuntimeWeightRepr::NativeGguf(GgufType::Q4K),
                    device_bytes: bytes,
                    host_mapped_bytes: 0,
                    backing: BlockBacking::DeviceDirect { device_id: 0 },
                })
            },
        )
        .unwrap();

        // Physical budget fitting 24 of 32 physical layers (~the 24 looped blocks `4..28`).
        let budget = 24 * 1_000_000u64;
        let fixed = registry.evaluate_placement(DensePlacementPolicy::FixedPrefix, budget, None);
        let freq = registry.evaluate_placement(
            DensePlacementPolicy::FrequencyAndTransferCost,
            budget,
            None,
        );
        let belady =
            registry.evaluate_placement(DensePlacementPolicy::DeterministicNextUse, budget, None);

        assert_eq!(fixed.resident_bytes, budget);
        assert_eq!(freq.resident_bytes, budget);
        assert!(belady.resident_bytes <= budget);
        assert!(
            freq.pcie_bytes_transferred_per_pass < fixed.pcie_bytes_transferred_per_pass,
            "repeated-layer retention must transfer fewer PCIe bytes than fixed prefix ({} vs {})",
            freq.pcie_bytes_transferred_per_pass,
            fixed.pcie_bytes_transferred_per_pass
        );
        assert!(freq.recurrent_visit_hits > fixed.recurrent_visit_hits);
        assert!(
            belady.pcie_bytes_avoided_per_pass >= fixed.pcie_bytes_avoided_per_pass,
            "deterministic next-use lookahead must avoid at least as many bytes as fixed prefix"
        );
        assert!(freq.estimated_transfer_ms_per_pass < fixed.estimated_transfer_ms_per_pass);
        assert!(freq.reloads_per_pass < fixed.reloads_per_pass);

        let resident: BTreeSet<u32> = (4..28).collect();
        assert_eq!(registry.next_prefetch_block(0, &resident), Some(1));
        assert_eq!(registry.next_prefetch_block(51, &resident), Some(52));
    }

    #[test]
    fn non_looped_64_layer_dense_schedule_tracks_prefetch_under_tight_budget() {
        let steps = non_looped_schedule(64);
        let registry = DenseWeightRegistry::build_from_schedule(
            [0x27; 32],
            None,
            &steps,
            2 * 1024 * 1024,
            false,
            |_| {
                Some(ResolvedTensorFootprint {
                    repr: RuntimeWeightRepr::NativeGguf(GgufType::Bf16),
                    device_bytes: 512 * 1024,
                    host_mapped_bytes: 0,
                    backing: BlockBacking::DeviceDirect { device_id: 0 },
                })
            },
        )
        .unwrap();

        let total_physical = registry.unique_device_bytes();
        let half_budget = total_physical / 2;
        let fixed =
            registry.evaluate_placement(DensePlacementPolicy::FixedPrefix, half_budget, None);
        let next_use = registry.evaluate_placement(
            DensePlacementPolicy::DeterministicNextUse,
            half_budget,
            None,
        );

        assert!(fixed.resident_unique_blocks >= 31 && fixed.resident_unique_blocks <= 33);
        assert!(next_use.resident_bytes <= half_budget);
        assert_eq!(next_use.recurrent_visit_hits, 0);
        assert_eq!(registry.unique_host_mapped_bytes(), 0);
    }
}

#[cfg(all(test, feature = "native-cuda"))]
mod native_cuda_tests {
    use super::*;
    use crate::family::project::Projector;
    use crate::family::qwen::sensenova::weights::LoopWeights;
    use crate::family::step::loop_step::step::{LoopStep, looped};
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
            let fixed =
                registry.evaluate_placement(DensePlacementPolicy::FixedPrefix, budget, None);
            let freq = registry.evaluate_placement(
                DensePlacementPolicy::FrequencyAndTransferCost,
                budget,
                None,
            );
            let belady = registry.evaluate_placement(
                DensePlacementPolicy::DeterministicNextUse,
                budget,
                None,
            );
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
            let fixed =
                registry.evaluate_placement(DensePlacementPolicy::FixedPrefix, budget, None);
            let freq = registry.evaluate_placement(
                DensePlacementPolicy::FrequencyAndTransferCost,
                budget,
                None,
            );
            let belady = registry.evaluate_placement(
                DensePlacementPolicy::DeterministicNextUse,
                budget,
                None,
            );
            eprintln!(
                "act4 dense_blocks sensenova placement pct={pct}% budget={budget} fixed={fixed:?} freq={freq:?} next_use={belady:?}"
            );
            assert!(freq.recurrent_visit_hits >= fixed.recurrent_visit_hits);
            assert!(freq.pcie_bytes_transferred_per_pass <= fixed.pcie_bytes_transferred_per_pass);
            if pct == 75 {
                assert!(freq.recurrent_visit_hits > fixed.recurrent_visit_hits);
                assert!(
                    freq.pcie_bytes_transferred_per_pass < fixed.pcie_bytes_transferred_per_pass
                );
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
}
