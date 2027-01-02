//! Loader-derived checkpoint resolution and runtime memory admission.
//!
//! Co-resident worker admission resolves the active checkpoint files using each model family's own
//! loader rules. It validates quantization metadata and shard headers without creating a CUDA
//! context in the coordinator. It deduplicates hard links and symbolic links by physical file
//! identity. It accounts for runtime weight expansion, persistent allocations, temporary
//! loading/staging buffers, KV cache, recurrent state, execution workspace, and canonical device
//! headroom from `family::mem::DEVICE`.
//!
//! Admission fails closed with a structured `memory_plan:` refusal for a supported checkpoint that
//! cannot be resolved reliably. It fails the same way for an entry that names a format excluded
//! from the active execution path.

use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::EngError;
use crate::family::cell_pool::INITIAL_CELLS;
use crate::family::engine_announce::bounded_context;
use crate::family::host_shape::HostShape;
use crate::family::kv_format::{KvFormat, KvPlanePair, KvRowShape};
use crate::family::mem::moe_evict::MoeEvictConfig;
#[cfg(any(feature = "server", test))]
use crate::family::mem::resource_ledger::ResourceLedger;
use crate::family::mem::{DEVICE, hybrid_kv};
use crate::family::minicpm::minicpm5::{self, MiniCPM5Spec};
use crate::family::nemochonk::project::{
    CUDA_HOST_STAGING_RESERVE, cuda_demand_geometry_from_header, cuda_dense_device_bytes,
};
use crate::family::qwen::qwen36::settings::{
    ROTARY_DIM, cache_growth_per_position, check_weight_format, delta_state_bytes,
};
use crate::family::settings_types::{Activation, KvDtype, parse_kv_dtype};
use crate::family::slot_request::SlotRequest;
use crate::family::spec::{NEMOTRON_BOLT_E4B, QWEN3_6_35B_A3B};
#[cfg(any(
    test,
    all(feature = "native-cuda", target_os = "linux"),
    all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
))]
use crate::family::step::expert_placement::swa_kv_base_reserve;
use crate::family::step::expert_placement::{
    DevicePlacementBudget, HostPlacementBudget, PlacementTopology, RoutedWeightRole,
    RoutedWeightSummary, is_routed_expert_stack_name, kv_device_reserve, plan_routed_host_spill,
    resolve_host_expert_bytes_override, startup_host_expert_target,
};
use crate::family::step::layout::{QsaIndexFormat, QsaIndexerSpec};
#[cfg(any(
    test,
    all(feature = "native-cuda", target_os = "linux"),
    all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
))]
use crate::family::step::prefill_geometry::DEFAULT_CHUNK_ROWS;
use crate::family::step::step_kv_plane_pair_with_default;
use crate::family::{
    flint,
    gemma::gemma4,
    gguf_model, gguf_select,
    inkling::{inkling2, inkling2_mini},
    muse_glimmer, nemochonk,
    nemotron::{nemotron_h_moe, nemotron35},
    qwen::flash_next,
    qwen::qwen36,
    qwen::sensenova,
    raon::raon1,
};
use crate::weights::{
    GgufHeader, GgufLimits, GgufType, IndexedSafetensorsPlan, ResolvedFileSet,
    gguf_q8_0_encoded_bytes, gguf_tensor_native_bytes, resolve_indexed_safetensors,
    resolve_referenced_files, resolve_single_or_split_gguf, resolve_single_or_split_gguf_any_type,
};

use crate::family::serve_config::{EngineConfig, FAKE_FAMILY};

const MINICPM5_ARCHITECTURE: &str = crate::family::minicpm::minicpm5::ARCHITECTURE;
const RAON1_ARCHITECTURE: &str = crate::family::raon::raon1::serve::FAMILY;

const DEFAULT_HEADER_LIMIT: u64 = 100_000_000;
const DEFAULT_TENSOR_LIMIT: u64 = 1 << 30;
#[cfg(any(
    test,
    all(feature = "native-cuda", target_os = "linux"),
    all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
))]
const FLINT_HEADER_LIMIT: u64 = 128 * 1024 * 1024;
#[cfg(any(
    test,
    all(feature = "native-cuda", target_os = "linux"),
    all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
))]
const FLINT_TENSOR_LIMIT: u64 = 8 * 1024 * 1024 * 1024;
const CONFIG_JSON_LIMIT: u64 = 1024 * 1024;
const QWEN35MOE_ARCHITECTURE: &str = "qwen35moe";
const FLASH_NEXT_GGUF_ARCHITECTURE: &str = "qwen4exp";
#[cfg(any(
    test,
    all(feature = "native-cuda", target_os = "linux"),
    all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
))]
const FLINT_GGUF_ARCHITECTURE: &str = "flint";
const NGRAM_EMBEDDING_FILE: &str = "ngram_embedding.safetensors";
const MIB: u64 = 1024 * 1024;
const RAON_ASYNC_STAGE_BYTES: u64 = 2 * 16 * MIB;
const RAON_STEP_PARAMS_BYTES: u64 = 4096;
const Q36_MAX_CONTEXT_FLOOR: u32 = INITIAL_CELLS as u32;

/// Discrete or unified memory domain of a worker.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PhysicalBackendDomain {
    DiscreteGpu,
    UnifiedMemory,
}

/// Target physical budget passed to loader-converged pre-spawn demand planning.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PhysicalAdmissionBudget {
    pub free_device_bytes: Option<u64>,
    pub outstanding_device_reservations_bytes: u64,
    pub host_available_bytes: Option<u64>,
    pub topology: PlacementTopology,
}

/// Structured runtime memory demand breakdown for pre-spawn admission.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RuntimeMemoryDemand {
    pub family: String,
    pub referenced_files: Vec<PathBuf>,
    pub unique_file_bytes: u64,
    pub deduplicated_links: usize,
    /// Model trunk, attention, norm, output, and device-resident routed experts. Raon-1 counts the
    /// device embedding table here.
    pub weights_device_bytes: u64,
    /// Upload repack/widening (Q8_0, small half->F32 vectors, MLA factors, conv taps, alignment).
    pub expansion_and_repack_bytes: u64,
    /// Inference state: global/SWA KV caches, DeltaNet/Mamba/RDA recurrent state, QSA indexer state.
    pub inference_state_bytes: u64,
    /// Execution workspace and temporary allocation/upload peak buffers.
    pub workspace_and_peak_bytes: u64,
    /// Device-side persistent runtime allocations and staging buffers.
    pub persistent_and_staging_bytes: u64,
    /// Host RAM / pinned DMA staging (`HostLedger`) and host-spilled experts/embeddings.
    pub host_pinned_and_staging_bytes: u64,
    /// Host-resident persistent backing retained post-load (`HostRam` experts / embeddings).
    pub host_persistent_bytes: u64,
    /// Canonical reserve from `family::mem::DEVICE`.
    pub headroom_bytes: u64,
}

impl RuntimeMemoryDemand {
    /// Total runtime device memory required for clean startup and admitted execution.
    pub fn total_device_bytes(&self) -> u64 {
        self.weights_device_bytes
            .saturating_add(self.expansion_and_repack_bytes)
            .saturating_add(self.inference_state_bytes)
            .saturating_add(self.workspace_and_peak_bytes)
            .saturating_add(self.persistent_and_staging_bytes)
            .saturating_add(self.headroom_bytes)
    }

    /// Total host RAM demand (pinned staging + host-spilled weights/state) during worker startup.
    pub fn total_host_bytes(&self) -> u64 {
        self.host_pinned_and_staging_bytes
            .max(self.host_persistent_bytes)
    }

    /// Deduplicated single-pool aggregate byte demand for unified-memory hosts (`PhysicalMemoryDomain::UnifiedMemory`),
    /// avoiding double-counting shared host/device weights and staging buffers.
    #[allow(
        dead_code,
        reason = "used by unified-memory domain checks and unit tests on Linux/macOS"
    )]
    pub(crate) fn unified_aggregate_bytes(&self) -> u64 {
        self.weights_device_bytes
            .saturating_add(self.expansion_and_repack_bytes)
            .saturating_add(self.inference_state_bytes)
            .saturating_add(self.workspace_and_peak_bytes)
            .saturating_add(
                self.persistent_and_staging_bytes
                    .max(self.total_host_bytes()),
            )
            .saturating_add(self.headroom_bytes)
    }

    /// Ceiling MiB requirement used against measured physical free VRAM.
    pub fn required_mib(&self) -> u64 {
        self.total_device_bytes().div_ceil(MIB)
    }

    /// Ceiling MiB requirement for host RAM (`HostRam` / `HostLedger`).
    pub fn required_host_mib(&self) -> u64 {
        self.total_host_bytes().div_ceil(MIB)
    }

    /// Maps device resource components into canonical [`PhysicalMemoryDomain`] /
    /// [`ResourceCategory`] tuples (non-zero entries only).
    #[cfg(any(feature = "server", test))]
    pub(crate) fn device_ledger_requests(
        &self,
    ) -> Vec<(crate::family::mem::resource_ledger::ResourceCategory, u64)> {
        use crate::family::mem::resource_ledger::ResourceCategory;
        let weights_and_exp = self
            .weights_device_bytes
            .saturating_add(self.expansion_and_repack_bytes);
        let ws_and_headroom = self
            .workspace_and_peak_bytes
            .saturating_add(self.headroom_bytes);
        [
            (ResourceCategory::DenseWeights, weights_and_exp),
            (ResourceCategory::GlobalKv, self.inference_state_bytes),
            (ResourceCategory::ExecutionWorkspace, ws_and_headroom),
            (
                ResourceCategory::StagingBuffers,
                self.persistent_and_staging_bytes,
            ),
        ]
        .into_iter()
        .filter(|&(_, bytes)| bytes > 0)
        .collect()
    }

    /// What the parent requires per category once the plan is materialized, without the
    /// provisional margin it reserved at admission.
    ///
    /// The margin is the parent's own: it is not a commitment to anyone. Thus it is neither a
    /// finalized requirement nor an outstanding commitment. A later reconciliation may reclaim it
    /// after an authoritative report establishes the category's state.
    #[cfg(feature = "server")]
    pub(crate) fn device_finalized_requirements(
        &self,
    ) -> Vec<(crate::family::mem::resource_ledger::ResourceCategory, u64)> {
        use crate::family::mem::resource_ledger::ResourceCategory;
        let weights_and_exp = self
            .weights_device_bytes
            .saturating_add(self.expansion_and_repack_bytes);
        [
            (ResourceCategory::DenseWeights, weights_and_exp),
            (ResourceCategory::GlobalKv, self.inference_state_bytes),
            (
                ResourceCategory::ExecutionWorkspace,
                self.workspace_and_peak_bytes,
            ),
            (
                ResourceCategory::StagingBuffers,
                self.persistent_and_staging_bytes,
            ),
        ]
        .into_iter()
        .filter(|&(_, bytes)| bytes > 0)
        .collect()
    }

    /// Splits host RAM demand into `(persistent_expert_bytes, transient_staging_bytes)`.
    pub fn split_host_bytes(&self) -> (u64, u64) {
        let persistent = self.host_persistent_bytes;
        let transient = self.total_host_bytes().saturating_sub(persistent);
        (persistent, transient)
    }

    /// Formats component byte breakdown for admission diagnostics and HTTP 409 bodies.
    pub fn describe_breakdown(&self) -> String {
        let mib = |bytes: u64| bytes.div_ceil(MIB);
        format!(
            "files={} ({} MiB unique, {} deduplicated link(s)), device weights {} MiB, expansion/repack {} MiB, kv/recurrent/qsa state {} MiB, workspace/peak {} MiB, staging/persistent {} MiB, host pinned/spilled {} MiB, headroom {} MiB",
            self.referenced_files.len(),
            mib(self.unique_file_bytes),
            self.deduplicated_links,
            mib(self.weights_device_bytes),
            mib(self.expansion_and_repack_bytes),
            mib(self.inference_state_bytes),
            mib(self.workspace_and_peak_bytes),
            mib(self.persistent_and_staging_bytes),
            mib(self.total_host_bytes()),
            mib(self.headroom_bytes),
        )
    }
}

fn refuse_plan(engine: &EngineConfig, detail: impl std::fmt::Display) -> String {
    format!(
        "memory_plan: co-resident admission refused for {} ({}): {detail}",
        engine.id, engine.family
    )
}

fn map_eng_err(engine: &EngineConfig, err: EngError) -> String {
    refuse_plan(engine, err.describe())
}

fn default_gguf_limits() -> GgufLimits {
    GgufLimits {
        max_header_bytes: DEFAULT_HEADER_LIMIT,
        max_tensor_bytes: DEFAULT_TENSOR_LIMIT,
    }
}

#[cfg(any(
    test,
    all(feature = "native-cuda", target_os = "linux"),
    all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
))]
fn flint_gguf_limits() -> GgufLimits {
    GgufLimits {
        max_header_bytes: FLINT_HEADER_LIMIT,
        max_tensor_bytes: FLINT_TENSOR_LIMIT,
    }
}

fn read_bounded_bytes(path: &Path, limit: u64) -> Result<Vec<u8>, EngError> {
    use std::io::Read;
    let file = fs::File::open(path).map_err(|error| {
        EngError::Checkpoint(format!("cannot open {}: {error}", path.display()))
    })?;
    let mut out = Vec::new();
    file.take(limit + 1)
        .read_to_end(&mut out)
        .map_err(|error| {
            EngError::Checkpoint(format!("cannot read {}: {error}", path.display()))
        })?;
    if out.len() as u64 > limit {
        return Err(EngError::MemoryPlan(format!(
            "metadata file {} exceeds {limit} bytes",
            path.display()
        )));
    }
    Ok(out)
}

/// Resolves the exact deduplicated physical checkpoint files referenced by an engine's
/// loader without initializing a GPU context.
pub fn resolved_checkpoint_files(engine: &EngineConfig) -> Result<Vec<PathBuf>, String> {
    if engine.family == FAKE_FAMILY {
        return Ok(Vec::new());
    }
    Ok(plan_runtime_memory_demand(engine)?.referenced_files)
}

/// Refuses explicit multi-device CUDA plans at callers that can fund only a scalar device pool.
pub fn check_scalar_worker_device_set(engine: &EngineConfig) -> Result<(), String> {
    if matches!(
        engine.family.as_str(),
        qwen36::factory::FAMILY | qwen36::factory::DENSE_FAMILY
    ) && let Some(devices) = engine.qwen36.as_ref().and_then(|q| q.cuda_devices.as_ref())
        && devices.len() > 1
    {
        return Err(refuse_plan(
            engine,
            format!(
                "cuda_devices {devices:?} requires per-device worker grants; scalar worker admission cannot fund the device set"
            ),
        ));
    }
    Ok(())
}

/// Resolves checkpoint shards via the active family's loader rules and computes its
/// runtime device memory demand before spawning a worker process.
pub fn plan_runtime_memory_demand(engine: &EngineConfig) -> Result<RuntimeMemoryDemand, String> {
    plan_runtime_memory_demand_for_budget(engine, PhysicalAdmissionBudget::default())
}

/// The admission budget a supervisor builds from its ledger's physical headroom.
#[cfg(any(feature = "server", test))]
pub(crate) fn admission_budget_from_ledger(
    ledger: &ResourceLedger,
    backend: PhysicalBackendDomain,
) -> PhysicalAdmissionBudget {
    let dev_domain = ledger.canonical_device_domain();
    let host_domain = ledger.canonical_host_domain();
    let free_device_bytes =
        (ledger.domain_capacity(dev_domain) > 0).then(|| ledger.domain_headroom(dev_domain));
    let host_available_bytes =
        (ledger.domain_capacity(host_domain) > 0).then(|| ledger.domain_headroom(host_domain));
    let topology = match backend {
        PhysicalBackendDomain::DiscreteGpu => PlacementTopology::Discrete,
        PhysicalBackendDomain::UnifiedMemory => PlacementTopology::Unified {
            working_set_ceiling_bytes: free_device_bytes,
        },
    };
    PhysicalAdmissionBudget {
        free_device_bytes,
        outstanding_device_reservations_bytes: 0,
        host_available_bytes,
        topology,
    }
}

/// Converged loader-derived memory demand planning parameterized by the target device/host budget.
pub fn plan_runtime_memory_demand_for_budget(
    engine: &EngineConfig,
    budget: PhysicalAdmissionBudget,
) -> Result<RuntimeMemoryDemand, String> {
    match engine.family.as_str() {
        f if f == FAKE_FAMILY => Ok(RuntimeMemoryDemand {
            family: engine.family.clone(),
            referenced_files: Vec::new(),
            unique_file_bytes: 0,
            deduplicated_links: 0,
            weights_device_bytes: 0,
            expansion_and_repack_bytes: 0,
            inference_state_bytes: 0,
            workspace_and_peak_bytes: 0,
            persistent_and_staging_bytes: 0,
            host_pinned_and_staging_bytes: 0,
            host_persistent_bytes: 0,
            headroom_bytes: DEVICE.bolt_headroom,
        }),
        f if f == gemma4::FAMILY => plan_bolt_demand(engine),
        f if f == raon1::serve::FAMILY => plan_raon1_demand(engine, budget),
        f if f == qwen36::factory::FAMILY => plan_q36_demand(engine, false, budget),
        f if f == qwen36::factory::DENSE_FAMILY => plan_q36_demand(engine, true, budget),
        f if f == flash_next::factory::FAMILY => plan_flash_next_demand(engine, budget),
        f if f == nemotron35::factory::FAMILY => plan_nemotron35_demand(engine),
        f if f == nemotron_h_moe::FAMILY => plan_nemotron_h_moe_demand(engine),
        f if f == inkling2::FAMILY => plan_inkling2_demand(engine),
        f if f == flint::FAMILY => plan_flint_demand(engine, budget),
        f if f == inkling2_mini::FAMILY => plan_inkling2_mini_demand(engine),
        f if f == minicpm5::serve::FAMILY => plan_minicpm5_demand(engine),
        f if f == sensenova::FAMILY => plan_sensenova_demand(engine, budget),
        f if f == sensenova::decision::FAMILY => plan_sensenova_decision_demand(engine, budget),
        f if f == nemochonk::FAMILY => plan_nemochonk_demand(engine, budget),
        f if f == crate::family::mellum::FAMILY => plan_mellum_demand(engine),
        f if f == muse_glimmer::FAMILY => plan_muse_glimmer_demand(engine),
        f if f == crate::family::step::vulkan_serve::FAMILY => plan_vulkan_dense_demand(engine),
        other => Err(refuse_plan(
            engine,
            format!("unrecognized family {other:?}"),
        )),
    }
}

fn require_nonempty_files(engine: &EngineConfig, files: &ResolvedFileSet) -> Result<(), String> {
    if files.unique_files.is_empty() || files.unique_bytes == 0 {
        return Err(refuse_plan(
            engine,
            "resolved checkpoint carries zero weight bytes",
        ));
    }
    Ok(())
}

fn has_gguf_checkpoint(model_dir: &Path) -> bool {
    if gguf_select::is_gguf_file(model_dir) || gguf_select::is_gguf(model_dir) {
        return true;
    }
    model_dir.is_dir()
        && gguf_select::candidates(model_dir).is_ok_and(|(_, files)| !files.is_empty())
}

fn plan_bolt_demand(engine: &EngineConfig) -> Result<RuntimeMemoryDemand, String> {
    let candidates =
        gemma4::serve::bolt_files(&engine.model_dir).map_err(|e| map_eng_err(engine, e))?;
    let selected = candidates
        .first()
        .ok_or_else(|| refuse_plan(engine, "no valid Bolt GGUF checkpoint resolved"))?;
    let path_list = vec![selected.path.clone()];
    let files = resolve_referenced_files(&path_list).map_err(|e| map_eng_err(engine, e))?;
    require_nonempty_files(engine, &files)?;

    let (weights, spelling) =
        gemma4::open_bolt_weights(&selected.path).map_err(|e| map_eng_err(engine, e))?;

    let mut weights_device_bytes = 0u64;
    let mut largest_tensor_bytes = 0u64;
    let mut alignment_padding = 0u64;
    let mut merged_ple_bytes = 0u64;

    for tensor in weights.header().tensors() {
        let dev_bytes = gguf_tensor_native_bytes(tensor.name(), tensor.ggml_type(), tensor.dims())
            .map_err(|e| map_eng_err(engine, e))?;
        weights_device_bytes = weights_device_bytes.saturating_add(dev_bytes);
        largest_tensor_bytes = largest_tensor_bytes.max(dev_bytes);
        // Reserve 256-byte CUDA allocation alignment granularity per device tensor buffer.
        alignment_padding = alignment_padding.saturating_add(256);
        if spelling.per_layer_token_embd() == Some(tensor.name()) {
            merged_ple_bytes = dev_bytes;
        }
    }

    let min_context = u64::from(engine.context_limit.unwrap_or(INITIAL_CELLS as u32));
    let full_kv_per_pos = hybrid_kv::spec_full_kv8_bytes_per_position(&NEMOTRON_BOLT_E4B)
        .ok_or_else(|| refuse_plan(engine, "Bolt full KV size unavailable"))?;
    let seq_cost = hybrid_kv::spec_hybrid_seq_cost(&NEMOTRON_BOLT_E4B, 64)
        .ok_or_else(|| refuse_plan(engine, "Bolt sequence cost unavailable"))?;
    let kv_bytes = full_kv_per_pos.saturating_mul(min_context);

    // Scratch vectors, Q8_1 prefill activations (for max 64-row ladder), logits, and draw buffers.
    let spec = &NEMOTRON_BOLT_E4B;
    let hidden = u64::from(spec.hidden);
    let vocab = u64::from(spec.vocab);
    let ffn = spec
        .feed_forward
        .map_or(0u64, |f| u64::from(f.intermediate));
    let layers = u64::from(spec.layers);
    let heads = u64::from(spec.heads_q);
    let global_head = u64::from(spec.full_head_dim());
    let kv_heads = u64::from(spec.full_heads_kv());
    let ple = 256u64;
    let prefill_rows = 64u64;

    let scratch_floats = 6 * hidden
        + 3 * ffn
        + 2 * layers * ple
        + 3 * ple
        + 3 * heads * global_head
        + 2 * kv_heads * global_head
        + global_head
        + 2 * vocab;
    let draw_bytes = 8 * vocab * 4;
    let q8_qk_bytes =
        gguf_q8_0_encoded_bytes("bolt.qk_dump", &[global_head, prefill_rows * heads]).unwrap_or(0);
    let scratch_bytes = scratch_floats * 4 + draw_bytes + q8_qk_bytes;

    // Temporary loading stage: either merged PLE host-to-per-layer buffer or largest tensor upload.
    let loading_stage_bytes = merged_ple_bytes.max(largest_tensor_bytes);

    Ok(RuntimeMemoryDemand {
        family: engine.family.clone(),
        referenced_files: files.unique_files,
        unique_file_bytes: files.unique_bytes,
        deduplicated_links: files.deduplicated_links,
        weights_device_bytes,
        expansion_and_repack_bytes: alignment_padding,
        inference_state_bytes: kv_bytes.saturating_add(seq_cost.fixed),
        workspace_and_peak_bytes: scratch_bytes,
        persistent_and_staging_bytes: loading_stage_bytes,
        host_pinned_and_staging_bytes: loading_stage_bytes.min(DEVICE.part_charge),
        host_persistent_bytes: 0,
        headroom_bytes: DEVICE.bolt_headroom,
    })
}

/// The tensor walk of a Raon-1 file: the upload expansion and the routed-weight summary. The walk
/// skips the tensors in its exclusion list. `token_embd.weight` is one of them: the demand adds
/// its bytes on its own.
fn raon1_weight_walk(
    engine: &EngineConfig,
    header: &GgufHeader,
) -> Result<(u64, RoutedWeightSummary), String> {
    let excluded = [
        "token_embd.weight",
        "attn_k_b.weight",
        "attn_v_b.weight",
        "ssm_conv1d_q.weight",
        "ssm_conv1d_k.weight",
        "ssm_conv1d_v.weight",
    ];
    let mut split_entries = Vec::new();
    let mut expansion_bytes = 0u64;
    for tensor in header.tensors() {
        let name = tensor.name();
        if excluded.iter().any(|s| name == *s || name.ends_with(s)) {
            continue;
        }
        let ty = tensor.ggml_type();
        let dims = tensor.dims();
        let native =
            gguf_tensor_native_bytes(name, ty, dims).map_err(|e| map_eng_err(engine, e))?;
        let is_plain_dense = dims.len() == 2 && ty.is_plain_float() && dims[0].is_multiple_of(32);
        let dev = if is_plain_dense {
            let q8 = gguf_q8_0_encoded_bytes(name, dims).map_err(|e| map_eng_err(engine, e))?;
            if q8 > native {
                expansion_bytes = expansion_bytes.saturating_add(q8 - native);
            }
            q8
        } else {
            let stored = tensor.byte_len();
            if native > stored {
                expansion_bytes = expansion_bytes.saturating_add(native - stored);
            }
            native
        };
        let role = if is_routed_expert_stack_name(name) {
            if dims.len() == 3 && ty.is_host_mapped_expert_quant() {
                RoutedWeightRole::RoutedSpillable
            } else {
                RoutedWeightRole::RoutedNonSpillable
            }
        } else {
            RoutedWeightRole::NonRouted
        };
        split_entries.push((role, dev));
    }
    let summary =
        RoutedWeightSummary::from_entries(split_entries).map_err(|e| map_eng_err(engine, e))?;
    Ok((expansion_bytes, summary))
}

fn plan_raon1_demand(
    engine: &EngineConfig,
    budget: PhysicalAdmissionBudget,
) -> Result<RuntimeMemoryDemand, String> {
    let files = gguf_select::of_architecture(&engine.model_dir, RAON1_ARCHITECTURE)
        .map_err(|e| map_eng_err(engine, e))?;
    let selected = files
        .first()
        .ok_or_else(|| refuse_plan(engine, "no valid Raon-1 GGUF checkpoint resolved"))?;
    let model = raon1::open_raon1(&selected.path, None).map_err(|e| map_eng_err(engine, e))?;
    let resolved = resolve_referenced_files(&[model.path().to_path_buf()])
        .map_err(|e| map_eng_err(engine, e))?;
    require_nonempty_files(engine, &resolved)?;

    let spec = model.spec();
    let hy = raon1::reference::hyper(&model, spec).map_err(|e| map_eng_err(engine, e))?;
    if !hy.weights_norm {
        return Err(refuse_plan(
            engine,
            "raon1: normalized top-k router weights are required",
        ));
    }
    let header = model.header();
    let embed_table_bytes = embedding_table_bytes(header);
    let (expansion_bytes, summary) = raon1_weight_walk(engine, header)?;

    let context_cells = u64::from(engine.context_limit.unwrap_or(INITIAL_CELLS as u32));
    #[cfg(feature = "native-cuda")]
    let (kv_bytes, fixed_state, scratch_bytes, headroom_base, extra_expansion) = {
        let (_, _, _, [kv_per_pos, work_base, scratch_bytes]) =
            raon1::cuda::plan_demand_summary(spec, &hy, 0).map_err(|e| map_eng_err(engine, e))?;
        let taps = (spec.layers.saturating_sub(spec.mla_layers.len()) as u64)
            .saturating_mul(3 * spec.heads * spec.head_dim * spec.conv_kernel * 4);
        let mla = (spec.mla_layers.len() as u64)
            .saturating_mul(2 * spec.heads * spec.kv_latent * spec.head_dim * 4);
        (
            context_cells.saturating_mul(kv_per_pos),
            work_base
                .saturating_sub(mla)
                .saturating_sub(taps)
                .saturating_sub(scratch_bytes),
            scratch_bytes,
            DEVICE.raon_headroom,
            mla.saturating_add(taps),
        )
    };
    #[cfg(not(feature = "native-cuda"))]
    let (kv_bytes, fixed_state, scratch_bytes, headroom_base, extra_expansion) = {
        let passes = raon1::planned_loop_passes().map_err(|e| map_eng_err(engine, e))?;
        raon1::validate_loop_core(spec, passes).map_err(|e| map_eng_err(engine, e))?;
        let extra = (passes.saturating_sub(1)) as u64;
        let loop_mla = spec
            .mla_layers
            .iter()
            .filter(|&&l| (raon1::LOOP_CORE.0..=raon1::LOOP_CORE.1).contains(&l))
            .count() as u64;
        let base_mla = spec.mla_layers.len() as u64;
        let total_mla = base_mla.saturating_add(extra.saturating_mul(loop_mla));
        let loop_rda =
            ((raon1::LOOP_CORE.1 - raon1::LOOP_CORE.0 + 1) as u64).saturating_sub(loop_mla);
        let base_rda = (spec.layers.saturating_sub(spec.mla_layers.len())) as u64;
        let total_rda = base_rda.saturating_add(extra.saturating_mul(loop_rda));
        let width = spec.heads * spec.head_dim;
        let mla = total_mla.saturating_div(total_mla.max(1)).saturating_mul(
            (spec.mla_layers.len() as u64)
                .saturating_mul(2 * spec.heads * spec.kv_latent * spec.head_dim * 4),
        );
        let taps = base_rda.saturating_mul(3 * width * spec.conv_kernel * 4);
        let rec_per_visit = spec.heads * spec.head_dim * spec.head_dim * 4
            + 3 * width * spec.conv_kernel.saturating_sub(1) * 4;
        let kv_per_pos = total_mla.saturating_mul(spec.kv_a_width).saturating_mul(2);
        let chunk = 64u64;
        let ws = (chunk * spec.hidden * 8
            + chunk * 3 * width * 3
            + chunk * spec.dense_inter * 4
            + spec.vocab)
            * 4;
        (
            context_cells.saturating_mul(kv_per_pos),
            total_rda.saturating_mul(rec_per_visit),
            ws,
            DEVICE.raon_headroom,
            mla.saturating_add(taps),
        )
    };
    let expansion_and_repack_bytes = expansion_bytes.saturating_add(extra_expansion);
    let persistent_and_staging_bytes =
        RAON_ASYNC_STAGE_BYTES.saturating_add(RAON_STEP_PARAMS_BYTES);
    // The card load keeps the device embedding table beside the weights (`raon1::cuda::step_fixed_demand`),
    // so the admission carries its bytes in the same two places: the KV reserve basis and the resident weights.
    let non_kv_base = expansion_and_repack_bytes
        .saturating_add(fixed_state)
        .saturating_add(scratch_bytes)
        .saturating_add(persistent_and_staging_bytes)
        .saturating_add(headroom_base)
        .saturating_add(embed_table_bytes);
    let kv_per_cell = kv_bytes.checked_div(context_cells.max(1)).unwrap_or(0);
    let device_reserve_bytes = kv_device_reserve("raon1", non_kv_base, kv_per_cell, context_cells)
        .map_err(|e| map_eng_err(engine, e))?;
    let (resident_weights, host_spilled) = resolve_spill_for_budget(
        "raon1",
        &summary,
        device_reserve_bytes,
        &["FIFI_HOST_EXPERT_BYTES"],
        budget,
    )
    .map_err(|e| map_eng_err(engine, e))?;

    Ok(RuntimeMemoryDemand {
        family: engine.family.clone(),
        referenced_files: resolved.unique_files,
        unique_file_bytes: resolved.unique_bytes,
        deduplicated_links: resolved.deduplicated_links,
        weights_device_bytes: resident_weights.saturating_add(embed_table_bytes),
        expansion_and_repack_bytes,
        inference_state_bytes: fixed_state.saturating_add(kv_bytes),
        workspace_and_peak_bytes: scratch_bytes,
        persistent_and_staging_bytes,
        host_pinned_and_staging_bytes: RAON_ASYNC_STAGE_BYTES.saturating_add(host_spilled),
        host_persistent_bytes: host_spilled,
        headroom_bytes: headroom_base,
    })
}

/// Step architecture geometry passed to [`resolve_dormant_kv_bytes`].
#[cfg_attr(
    not(feature = "native-cuda"),
    allow(
        dead_code,
        reason = "fields are read only when feature native-cuda resolves dormant step reserve"
    )
)]
struct DormantReserveSpec {
    family: &'static str,
    counts: [usize; 4],
    heads: [usize; 3],
    kv_pair: KvPlanePair,
    rope: (usize, [usize; 4], f32, f32, usize),
    target_kv: usize,
    sessions: usize,
    exact_sessions: bool,
    piece_rows: usize,
    sliding: bool,
    has_sinks: bool,
}

#[cfg(feature = "native-cuda")]
fn resolve_dormant_kv_bytes_with_cfg(
    engine: &EngineConfig,
    eligible: bool,
    desc: DormantReserveSpec,
    dense_kv: u64,
    cfg: Option<&crate::family::step::dormant_exec::DormantExecConfig>,
) -> Result<(bool, u64, u64, u64), String> {
    if !eligible || desc.sliding || desc.has_sinks {
        return Ok((false, dense_kv, 0, 0));
    }
    let spec = crate::family::step::dormant_exec::StepPlanSpec::from_parts(
        desc.family,
        desc.counts,
        desc.heads,
        desc.kv_pair == KvPlanePair::INT8_G32,
        desc.rope,
    )
    .with_kv_pair(desc.kv_pair);
    let plan = match cfg {
        Some(c) => crate::family::step::dormant_exec::dormant_startup_gpu_reserve_plan_with_cfg(
            &spec,
            c,
            desc.target_kv,
            desc.sessions,
            desc.exact_sessions,
            desc.piece_rows,
        ),
        None => crate::family::step::dormant_exec::dormant_startup_gpu_reserve_plan(
            &spec,
            desc.target_kv,
            desc.sessions,
            desc.exact_sessions,
            desc.piece_rows,
        ),
    }
    .map_err(|e| map_eng_err(engine, e))?;
    Ok(match plan {
        Some(dp) => (
            true,
            dp.gpu_total_bytes,
            dp.host_pinned_staging_bytes,
            dp.host_park_commitment_bytes,
        ),
        None => (false, dense_kv, 0, 0),
    })
}

fn resolve_dormant_kv_bytes(
    engine: &EngineConfig,
    eligible: bool,
    desc: DormantReserveSpec,
    dense_kv: u64,
) -> Result<(bool, u64, u64, u64), String> {
    #[cfg(feature = "native-cuda")]
    {
        resolve_dormant_kv_bytes_with_cfg(engine, eligible, desc, dense_kv, None)
    }
    #[cfg(not(feature = "native-cuda"))]
    {
        let _ = (engine, eligible, desc);
        Ok((false, dense_kv, 0, 0))
    }
}

fn plan_q36_demand(
    engine: &EngineConfig,
    dense_only: bool,
    budget: PhysicalAdmissionBudget,
) -> Result<RuntimeMemoryDemand, String> {
    if let Some(opts) = &engine.qwen36 {
        check_weight_format(opts.weight_format.as_deref()).map_err(|e| map_eng_err(engine, e))?;
    }

    if dense_only {
        if !cfg!(all(
            feature = "native-mlx",
            target_os = "macos",
            target_arch = "aarch64"
        )) {
            return Err(refuse_plan(
                engine,
                "qwen3_8_27b_dense requires native-mlx on Apple Silicon",
            ));
        }
        let pack =
            resolve_indexed_safetensors(&engine.model_dir).map_err(|e| map_eng_err(engine, e))?;
        let spec = &crate::family::spec::QWEN3_8_27B_DENSE;
        let state = delta_state_bytes(spec).map_err(|e| map_eng_err(engine, e))?;
        let ctx = engine
            .qwen36
            .as_ref()
            .and_then(|q| q.context_limit)
            .or(engine.context_limit)
            .unwrap_or(Q36_MAX_CONTEXT_FLOOR);
        let kv_per_pos = cache_growth_per_position(spec, KvDtype::F32, Activation::Bf16)
            .map_err(|e| map_eng_err(engine, e))?;
        let host_stage = pack.largest_tensor_bytes.min(DEVICE.part_charge);
        return Ok(RuntimeMemoryDemand {
            family: engine.family.clone(),
            referenced_files: pack.files.unique_files,
            unique_file_bytes: pack.files.unique_bytes,
            deduplicated_links: pack.files.deduplicated_links,
            weights_device_bytes: pack.payload_bytes,
            expansion_and_repack_bytes: 0,
            inference_state_bytes: state.saturating_add(kv_per_pos.saturating_mul(u64::from(ctx))),
            workspace_and_peak_bytes: DEVICE.spare_min,
            persistent_and_staging_bytes: pack.largest_tensor_bytes,
            host_pinned_and_staging_bytes: host_stage,
            host_persistent_bytes: 0,
            headroom_bytes: DEVICE.load_headroom,
        });
    }

    // Qwen3.6-35B-A3B on CUDA strictly serves GGUF (EXL3 pack on CUDA is retired).
    let is_mlx = cfg!(all(
        feature = "native-mlx",
        target_os = "macos",
        target_arch = "aarch64"
    ));
    if !has_gguf_checkpoint(&engine.model_dir) {
        if is_mlx
            && engine
                .model_dir
                .join("model.safetensors.index.json")
                .is_file()
        {
            let pack = resolve_indexed_safetensors(&engine.model_dir)
                .map_err(|e| map_eng_err(engine, e))?;
            let state = delta_state_bytes(&QWEN3_6_35B_A3B).map_err(|e| map_eng_err(engine, e))?;
            let host_stage = pack.largest_tensor_bytes.min(DEVICE.part_charge);
            return Ok(RuntimeMemoryDemand {
                family: engine.family.clone(),
                referenced_files: pack.files.unique_files,
                unique_file_bytes: pack.files.unique_bytes,
                deduplicated_links: pack.files.deduplicated_links,
                weights_device_bytes: pack.payload_bytes,
                expansion_and_repack_bytes: 0,
                inference_state_bytes: state,
                workspace_and_peak_bytes: DEVICE.spare_min,
                persistent_and_staging_bytes: pack.largest_tensor_bytes,
                host_pinned_and_staging_bytes: host_stage,
                host_persistent_bytes: 0,
                headroom_bytes: DEVICE.load_headroom,
            });
        }
        return Err(refuse_plan(
            engine,
            "qwen3_6_35b_a3b requires a valid GGUF checkpoint on CUDA",
        ));
    }

    let candidates = gguf_select::of_architecture(&engine.model_dir, QWEN35MOE_ARCHITECTURE)
        .map_err(|e| map_eng_err(engine, e))?;
    let selected = candidates
        .first()
        .ok_or_else(|| refuse_plan(engine, "no Qwen3.6 qwen35moe GGUF file resolved"))?;
    let sha_pin = engine
        .qwen36
        .as_ref()
        .and_then(|q| q.gguf_sha256.as_deref());
    let model = gguf_model::open_qwen3_6_35b_a3b(&selected.path, sha_pin)
        .map_err(|e| map_eng_err(engine, e))?;
    let resolved =
        resolve_referenced_files(model.weights.paths()).map_err(|e| map_eng_err(engine, e))?;
    require_nonempty_files(engine, &resolved)?;

    let dense_set: HashSet<&str> = model.plan().dense_names().into_iter().collect();
    let header = model.weights.header();
    let (dense_bytes, _expert_bytes, expansion_bytes, largest_tensor, routed_summary) =
        account_gguf_split_tensors(header, Some(&dense_set), &[], false)
            .map_err(|e| map_eng_err(engine, e))?;

    // The one reader of the `kv_dtype` member is the executor's `parse_kv_dtype`, so admission
    // plans the bytes `cache_growth_per_position` assigns to the parsed form. The arm's own form
    // gate (`cuda/start.rs::kv_mode_of`) can still refuse a parsed form at start (`bf16` is an
    // MLX-arm form). An unset member keeps the Q8 plan: the start picks the form from the free
    // card (`Q36Settings::kv_auto`).
    let kv_mode = match engine.qwen36.as_ref().and_then(|q| q.kv_dtype.as_deref()) {
        Some(text) => parse_kv_dtype(text).map_err(|e| map_eng_err(engine, e))?,
        None => KvDtype::Q8,
    };
    let kv_per_pos = cache_growth_per_position(&QWEN3_6_35B_A3B, kv_mode, Activation::Bf16)
        .map_err(|e| map_eng_err(engine, e))?;
    let ctx = engine
        .qwen36
        .as_ref()
        .and_then(|q| q.context_limit)
        .or(engine.context_limit)
        .unwrap_or(Q36_MAX_CONTEXT_FLOOR);
    let delta_state = delta_state_bytes(&QWEN3_6_35B_A3B).map_err(|e| map_eng_err(engine, e))?;
    let tiered = engine.qwen36.as_ref().and_then(|q| q.tiered);
    let max_seqs_opt = engine.qwen36.as_ref().and_then(|q| q.max_seqs);
    let (dormant_bounded, kv_bytes, dormant_host_pinned, dormant_host_park) =
        resolve_dormant_kv_bytes(
            engine,
            !is_mlx && tiered.is_none() && matches!(kv_mode, KvDtype::Q8),
            DormantReserveSpec {
                family: "qwen",
                counts: [30, 0, 0, 10],
                heads: [16, 2, 256],
                kv_pair: if matches!(kv_mode, KvDtype::Q8) {
                    KvPlanePair::INT8_G32
                } else {
                    KvPlanePair::F16
                },
                rope: (ROTARY_DIM as usize, [0; 4], 10_000_000.0, 1.0, 262_144),
                target_kv: ctx as usize,
                sessions: max_seqs_opt.unwrap_or(1),
                exact_sessions: max_seqs_opt.is_some(),
                piece_rows: 256,
                sliding: false,
                has_sinks: false,
            },
            kv_per_pos.saturating_mul(u64::from(ctx)),
        )?;
    let inference_state_bytes = delta_state.saturating_add(kv_bytes);
    let workspace_and_peak_bytes = DEVICE.part_charge.saturating_add(DEVICE.spare_min);
    let staging_peak = largest_tensor.min(DEVICE.part_charge);
    let persistent_base = DEVICE
        .load_unplanned
        .saturating_add(largest_tensor.min(128 * MIB));

    let (weights_device_bytes, persistent_and_staging_bytes, host_spilled_experts, headroom_bytes) =
        if let Some(tiered_opts) = tiered {
            let fixed_before_tiered = dense_bytes
                .saturating_add(expansion_bytes)
                .saturating_add(inference_state_bytes)
                .saturating_add(workspace_and_peak_bytes)
                .saturating_add(persistent_base)
                .saturating_add(DEVICE.admission_margin);
            let free_after_fixed = if let Some(free_dev) = budget.free_device_bytes {
                let avail = free_dev.saturating_sub(budget.outstanding_device_reservations_bytes);
                let Some(rest) = avail.checked_sub(fixed_before_tiered) else {
                    return Err(refuse_plan(
                        engine,
                        format!(
                            "tiered overcommitted: fixed non-expert demand {fixed_before_tiered} B exceeds available device budget {avail} B"
                        ),
                    ));
                };
                Some(rest)
            } else {
                None
            };
            let host_shape = HostShape::from_spec(&QWEN3_6_35B_A3B, ROTARY_DIM)
                .map_err(|e| map_eng_err(engine, e))?;
            let slot_req = match tiered_opts.slots {
                Some(SlotRequest::Exactly(n)) => Some(n),
                Some(SlotRequest::Fit) | None => None,
            };
            let summary = qwen36::tiered::plan_tiered_demand_from_header(
                header,
                &host_shape,
                slot_req,
                free_after_fixed,
                (DEVICE.load_headroom, 0),
            )
            .map_err(|e| map_eng_err(engine, e))?;
            (
                dense_bytes.saturating_add(summary.hot_bank_bytes),
                persistent_base.saturating_add(summary.cold_staging_bytes),
                summary.host_cold_bytes,
                summary
                    .fit_plan
                    .reserve_bytes
                    .saturating_add(DEVICE.admission_margin),
            )
        } else {
            let base_non_kv = delta_state
                .saturating_add(expansion_bytes)
                .saturating_add(workspace_and_peak_bytes)
                .saturating_add(persistent_base)
                .saturating_add(DEVICE.load_headroom)
                .saturating_add(DEVICE.admission_margin);
            let device_reserve = if dormant_bounded {
                base_non_kv
                    .checked_add(kv_bytes)
                    .ok_or_else(|| refuse_plan(engine, "bounded dormant device reserve overflow"))?
            } else {
                kv_device_reserve("q36", base_non_kv, kv_per_pos, u64::from(ctx))
                    .map_err(|e| map_eng_err(engine, e))?
            };
            let (resident_weights, spilled) = resolve_spill_for_budget(
                "q36",
                &routed_summary,
                device_reserve,
                &["FIFI_HOST_EXPERT_BYTES"],
                budget,
            )
            .map_err(|e| map_eng_err(engine, e))?;
            (
                resident_weights,
                persistent_base,
                spilled,
                DEVICE.load_headroom.saturating_add(DEVICE.admission_margin),
            )
        };

    let host_persistent_bytes = host_spilled_experts
        .saturating_add(dormant_host_park)
        .saturating_add(dormant_host_pinned);
    Ok(RuntimeMemoryDemand {
        family: engine.family.clone(),
        referenced_files: resolved.unique_files,
        unique_file_bytes: resolved.unique_bytes,
        deduplicated_links: resolved.deduplicated_links,
        weights_device_bytes,
        expansion_and_repack_bytes: expansion_bytes,
        inference_state_bytes,
        workspace_and_peak_bytes,
        persistent_and_staging_bytes,
        host_pinned_and_staging_bytes: host_persistent_bytes.saturating_add(staging_peak),
        host_persistent_bytes,
        headroom_bytes,
    })
}

/// Computes `(dense_bytes, expert_bytes, expansion_bytes, largest_tensor_bytes, routed_summary)` for a GGUF header.
///
/// With `dense_set` as `Some(set)`, the function sizes the matrices in `set` with Q8_0 promotion.
/// With `None`, Q8_0 promotion applies to the 2D plain-float matrices (except `output.weight`
/// and excluded tensors).
fn account_gguf_split_tensors(
    header: &GgufHeader,
    dense_set: Option<&HashSet<&str>>,
    excluded: &[&str],
    check_native: bool,
) -> Result<(u64, u64, u64, u64, RoutedWeightSummary), EngError> {
    let mut dense_bytes = 0u64;
    let mut expert_bytes = 0u64;
    let mut expansion_bytes = 0u64;
    let mut largest_tensor = 0u64;
    let mut role_entries = Vec::new();

    for tensor in header.tensors() {
        let name = tensor.name();
        if excluded.contains(&name) {
            continue;
        }
        let ty = tensor.ggml_type();
        let dims = tensor.dims();
        let native = match gguf_tensor_native_bytes(name, ty, dims) {
            Ok(n) => n,
            Err(_) if !check_native => tensor.byte_len(),
            Err(err) => return Err(err),
        };
        let is_dense_q8 = dims.len() == 2
            && ty.is_plain_float()
            && match dense_set {
                Some(set) => set.contains(name),
                None => name != "output.weight" && !name.ends_with("_exps.weight"),
            };
        let dev = if is_dense_q8 && dims[0].is_multiple_of(32) {
            let q8 = gguf_q8_0_encoded_bytes(name, dims)?;
            if q8 > native {
                expansion_bytes = expansion_bytes.saturating_add(q8 - native);
            }
            q8
        } else {
            let stored = tensor.byte_len();
            if native > stored {
                expansion_bytes = expansion_bytes.saturating_add(native - stored);
            }
            native
        };
        largest_tensor = largest_tensor.max(dev);
        let is_exps = name.ends_with("_exps.weight") || is_routed_expert_stack_name(name);
        let role = if !is_exps {
            dense_bytes = dense_bytes.saturating_add(dev);
            RoutedWeightRole::NonRouted
        } else {
            expert_bytes = expert_bytes.saturating_add(dev);
            if dims.len() == 3
                && is_routed_expert_stack_name(name)
                && ty.is_host_mapped_expert_quant()
            {
                RoutedWeightRole::RoutedSpillable
            } else {
                RoutedWeightRole::RoutedNonSpillable
            }
        };
        role_entries.push((role, dev));
    }
    let summary = RoutedWeightSummary::from_entries(role_entries)?;
    Ok((
        dense_bytes,
        expert_bytes,
        expansion_bytes,
        largest_tensor,
        summary,
    ))
}

struct FlashNextStateDims {
    qsa_layers: u64,
    delta_layers: u64,
    heads_kv: u32,
    head_dim: u32,
    ratio: u32,
    idx_dim: u32,
    value_heads: u64,
    key_dim: u64,
    value_dim: u64,
    conv_dim: u64,
    conv_kernel: u64,
    hyper_width: u64,
    ple_conv: u32,
    ngram: u32,
}

fn flash_next_state_bytes(
    dims: FlashNextStateDims,
    ctx: u64,
    index_format: QsaIndexFormat,
) -> (u64, u64) {
    let row = KvRowShape {
        heads_kv: u64::from(dims.heads_kv),
        head_dim: u64::from(dims.head_dim),
    };
    let kv_per_pos = KvFormat::F16.layer_position_bytes(row).unwrap_or(0);
    let qsa_kv = dims
        .qsa_layers
        .saturating_mul(kv_per_pos)
        .saturating_mul(ctx);
    let qsa_idx = QsaIndexerSpec::with_format(dims.ratio, dims.idx_dim, index_format)
        .ok()
        .map_or(0, |spec| {
            let per_layer =
                spec.index_key_bytes(ctx as usize)
                    .unwrap_or(0)
                    .saturating_add(spec.raw_ring_bytes().unwrap_or(0)) as u64;
            dims.qsa_layers.saturating_mul(per_layer)
        });
    let delta_per_layer = dims
        .value_heads
        .saturating_mul(dims.key_dim)
        .saturating_mul(dims.value_dim)
        .saturating_add(
            dims.conv_dim
                .saturating_mul(dims.conv_kernel.saturating_sub(1)),
        )
        .saturating_mul(4);
    let delta_state = dims.delta_layers.saturating_mul(delta_per_layer);
    let ple_ring = dims
        .hyper_width
        .saturating_mul(u64::from(dims.ple_conv.saturating_sub(1)))
        .saturating_mul(u64::from(dims.ngram))
        .saturating_mul(4);
    (
        qsa_kv
            .saturating_add(qsa_idx)
            .saturating_add(delta_state)
            .saturating_add(ple_ring),
        DEVICE.part_charge.saturating_add(DEVICE.spare_min),
    )
}

fn flash_next_pack_state_bytes(
    config_bytes: &[u8],
    ctx: u64,
    index_format: QsaIndexFormat,
) -> (u64, u64) {
    let Ok((shape, kinds)) = flash_next::model_shape(config_bytes) else {
        return (DEVICE.spare_min, DEVICE.part_charge);
    };
    let qsa_layers = kinds.iter().filter(|&&q| q).count() as u64;
    let delta_layers = (kinds.len() as u64).saturating_sub(qsa_layers);
    let q = shape.qsa.dims();
    let d = &shape.delta;
    let ple = shape.ple.dims();
    flash_next_state_bytes(
        FlashNextStateDims {
            qsa_layers,
            delta_layers,
            heads_kv: q.heads_kv,
            head_dim: q.head_dim,
            ratio: q.ratio,
            idx_dim: q.idx_dim,
            value_heads: d.value_heads() as u64,
            key_dim: d.key_dim() as u64,
            value_dim: d.value_dim() as u64,
            conv_dim: d.conv_dim() as u64,
            conv_kernel: d.conv_kernel() as u64,
            hyper_width: u64::try_from(shape.hyper.width()).unwrap_or(0),
            ple_conv: ple.conv_kernel,
            ngram: ple.ngram,
        },
        ctx,
        index_format,
    )
}

#[cfg(any(
    test,
    all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
))]
fn qwen4exp_meta_u32(engine: &EngineConfig, header: &GgufHeader, key: &str) -> Result<u32, String> {
    header
        .meta_u32(key)
        .filter(|&v| v > 0)
        .ok_or_else(|| refuse_plan(engine, format!("missing or zero metadata key {key}")))
}

#[cfg(any(
    test,
    all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
))]
fn parse_qwen4exp_compress_ratios(
    engine: &EngineConfig,
    weights: &crate::weights::GgufWeights,
) -> Result<(u64, u64, u32), String> {
    let ratios = weights
        .read_meta_u32_array("qwen4exp.attention.compress_ratios", 4096)
        .map_err(|e| map_eng_err(engine, e))?
        .ok_or_else(|| {
            refuse_plan(
                engine,
                "missing qwen4exp.attention.compress_ratios metadata",
            )
        })?;
    let mut qsa_layers = 0u64;
    let mut ratio: Option<u32> = None;
    for &entry in &ratios {
        if entry == 0 {
            continue;
        }
        if let Some(prev) = ratio
            && prev != entry
        {
            return Err(refuse_plan(
                engine,
                "qwen4exp attention layers disagree on their compress ratio",
            ));
        }
        ratio = Some(entry);
        qsa_layers += 1;
    }
    let ratio = ratio.ok_or_else(|| {
        refuse_plan(
            engine,
            "qwen4exp.attention.compress_ratios has no attention layer",
        )
    })?;
    let delta_layers = (ratios.len() as u64).saturating_sub(qsa_layers);
    Ok((qsa_layers, delta_layers, ratio))
}

#[cfg(any(
    test,
    all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
))]
fn plan_flash_next_metal_gguf_demand(
    engine: &EngineConfig,
    gguf_path: &Path,
    index_format: QsaIndexFormat,
) -> Result<RuntimeMemoryDemand, String> {
    const NGRAM_TABLE: &str = "per_layer_token_embd.weight";
    let limits = GgufLimits {
        max_header_bytes: 256 << 20,
        max_tensor_bytes: 1 << 40,
    };
    let (weights, files) = resolve_single_or_split_gguf_any_type(gguf_path, limits)
        .map_err(|e| map_eng_err(engine, e))?;
    require_nonempty_files(engine, &files)?;
    let header = weights.header();
    let (qsa_layers, delta_layers, ratio) = parse_qwen4exp_compress_ratios(engine, &weights)?;
    let idx_dim = qwen4exp_meta_u32(engine, header, "qwen4exp.attention.indexer.key_length")?;
    QsaIndexerSpec::with_format(ratio, idx_dim, index_format)
        .map_err(|e| map_eng_err(engine, e))?;
    let heads_kv = qwen4exp_meta_u32(engine, header, "qwen4exp.attention.head_count_kv")?;
    let head_dim = qwen4exp_meta_u32(engine, header, "qwen4exp.attention.key_length")?;
    let key_heads = u64::from(qwen4exp_meta_u32(
        engine,
        header,
        "qwen4exp.ssm.group_count",
    )?);
    let key_dim = u64::from(qwen4exp_meta_u32(
        engine,
        header,
        "qwen4exp.ssm.state_size",
    )?);
    let value_heads = u64::from(qwen4exp_meta_u32(
        engine,
        header,
        "qwen4exp.ssm.time_step_rank",
    )?);
    let conv_kernel = u64::from(qwen4exp_meta_u32(
        engine,
        header,
        "qwen4exp.ssm.conv_kernel",
    )?);
    let branches = u64::from(qwen4exp_meta_u32(
        engine,
        header,
        "qwen4exp.hyper_connection.count",
    )?);
    let hidden = u64::from(qwen4exp_meta_u32(
        engine,
        header,
        "qwen4exp.embedding_length",
    )?);
    let ple_conv = qwen4exp_meta_u32(engine, header, "qwen4exp.ple.conv_kernel")?;
    let ngram = qwen4exp_meta_u32(engine, header, "qwen4exp.ple.ngram_size")?;
    let max_positions = qwen4exp_meta_u32(engine, header, "qwen4exp.context_length")?;
    let ctx_cap = max_positions.min(flash_next::metal_serve::METAL_FLASH_NEXT_MAX_CONTEXT_LIMIT);
    let ctx = u64::from(match engine.context_limit {
        Some(limit) => limit.min(ctx_cap),
        None => ctx_cap.min(flash_next::metal_serve::METAL_FLASH_NEXT_DEFAULT_CONTEXT_LIMIT),
    });
    let conv_dim = 2u64
        .saturating_mul(key_heads)
        .saturating_mul(key_dim)
        .saturating_add(value_heads.saturating_mul(key_dim));
    let (inference_state_bytes, workspace_and_peak_bytes) = flash_next_state_bytes(
        FlashNextStateDims {
            qsa_layers,
            delta_layers,
            heads_kv,
            head_dim,
            ratio,
            idx_dim,
            value_heads,
            key_dim,
            value_dim: key_dim,
            conv_dim,
            conv_kernel,
            hyper_width: branches.saturating_mul(hidden),
            ple_conv,
            ngram,
        },
        ctx,
        index_format,
    );
    let mut weights_device_bytes = 0u64;
    let mut largest_device_tensor = 0u64;
    let mut ngram_bytes = 0u64;
    for tensor in header.tensors() {
        let len = tensor.byte_len();
        if tensor.name() == NGRAM_TABLE {
            ngram_bytes = ngram_bytes.saturating_add(len);
        } else {
            weights_device_bytes = weights_device_bytes.saturating_add(len);
            largest_device_tensor = largest_device_tensor.max(len);
        }
    }
    Ok(RuntimeMemoryDemand {
        family: engine.family.clone(),
        referenced_files: files.unique_files,
        unique_file_bytes: files.unique_bytes,
        deduplicated_links: files.deduplicated_links,
        weights_device_bytes,
        expansion_and_repack_bytes: 0,
        inference_state_bytes,
        workspace_and_peak_bytes,
        persistent_and_staging_bytes: DEVICE.load_unplanned.saturating_add(largest_device_tensor),
        host_pinned_and_staging_bytes: DEVICE.part_charge.saturating_add(ngram_bytes),
        host_persistent_bytes: ngram_bytes,
        headroom_bytes: DEVICE.load_headroom.saturating_add(DEVICE.admission_margin),
    })
}

fn resolve_spill_for_budget(
    label: &'static str,
    summary: &RoutedWeightSummary,
    device_reserve_bytes: u64,
    override_env_vars: &[&str],
    budget: PhysicalAdmissionBudget,
) -> Result<(u64, u64), EngError> {
    let moe_cfg = MoeEvictConfig::from_env()?;
    let (explicit_override, _) =
        resolve_host_expert_bytes_override(override_env_vars, |var| std::env::var_os(var))?;
    plan_spill_for_budget(
        label,
        summary,
        device_reserve_bytes,
        budget,
        moe_cfg.enable_override,
        explicit_override,
    )
}

fn plan_spill_for_budget(
    label: &'static str,
    summary: &RoutedWeightSummary,
    device_reserve_bytes: u64,
    budget: PhysicalAdmissionBudget,
    eviction: Option<bool>,
    explicit_override: Option<u64>,
) -> Result<(u64, u64), EngError> {
    let explicit_override = startup_host_expert_target(label, eviction, explicit_override)?;
    let free_device_bytes = budget.free_device_bytes.unwrap_or(u64::MAX);
    let plan = plan_routed_host_spill(
        label,
        summary,
        DevicePlacementBudget {
            free_device_bytes,
            device_reserve_bytes,
            outstanding_reservations_bytes: budget.outstanding_device_reservations_bytes,
            temporary_staging_bytes: 0,
            topology: budget.topology,
        },
        HostPlacementBudget {
            unreserved_host_bytes: budget.host_available_bytes.unwrap_or(u64::MAX / 2),
            host_headroom_bytes: 0,
            prior_host_commitments_bytes: 0,
            temporary_staging_bytes: 0,
        },
        explicit_override,
    )?;
    Ok((plan.resident_device_bytes, plan.planned_host_bytes))
}

fn plan_flash_next_pack_demand(
    engine: &EngineConfig,
    ctx: u64,
    index_format: QsaIndexFormat,
) -> Result<RuntimeMemoryDemand, String> {
    let config_path = engine.model_dir.join("config.json");
    let config_bytes =
        read_bounded_bytes(&config_path, CONFIG_JSON_LIMIT).map_err(|e| map_eng_err(engine, e))?;
    let pack =
        resolve_indexed_safetensors(&engine.model_dir).map_err(|e| map_eng_err(engine, e))?;

    let mut all_paths = pack.files.unique_files.clone();
    let ngram = engine.model_dir.join(NGRAM_EMBEDDING_FILE);
    let ngram_bytes = if ngram.exists() {
        let len = fs::metadata(&ngram).map_or(0, |m| m.len());
        all_paths.push(ngram);
        len
    } else {
        0
    };
    let resolved = resolve_referenced_files(&all_paths).map_err(|e| map_eng_err(engine, e))?;
    require_nonempty_files(engine, &resolved)?;

    let (expansion, trunk_bytes) = flash_next_pack_runtime_bytes(&pack);
    let (inference_state_bytes, workspace_and_peak_bytes) =
        flash_next_pack_state_bytes(&config_bytes, ctx, index_format);

    Ok(RuntimeMemoryDemand {
        family: engine.family.clone(),
        referenced_files: resolved.unique_files,
        unique_file_bytes: resolved.unique_bytes,
        deduplicated_links: resolved
            .deduplicated_links
            .saturating_add(pack.files.deduplicated_links),
        weights_device_bytes: trunk_bytes,
        expansion_and_repack_bytes: expansion,
        inference_state_bytes,
        workspace_and_peak_bytes,
        persistent_and_staging_bytes: DEVICE
            .load_unplanned
            .saturating_add(pack.largest_tensor_bytes),
        host_pinned_and_staging_bytes: DEVICE.part_charge.saturating_add(ngram_bytes),
        host_persistent_bytes: ngram_bytes,
        headroom_bytes: DEVICE.load_headroom.saturating_add(DEVICE.admission_margin),
    })
}

fn plan_flash_next_demand(
    engine: &EngineConfig,
    budget: PhysicalAdmissionBudget,
) -> Result<RuntimeMemoryDemand, String> {
    let config_path = engine.model_dir.join("config.json");
    let index_path = engine.model_dir.join("model.safetensors.index.json");
    let is_mlx = cfg!(all(
        feature = "native-mlx",
        target_os = "macos",
        target_arch = "aarch64"
    ));
    if config_path.is_file() && index_path.is_file() && !has_gguf_checkpoint(&engine.model_dir) {
        if is_mlx {
            let ctx = u64::from(engine.context_limit.unwrap_or(INITIAL_CELLS as u32));
            let index_format = QsaIndexFormat::from_env().map_err(|e| map_eng_err(engine, e))?;
            return plan_flash_next_pack_demand(engine, ctx, index_format);
        }
        return Err(refuse_plan(
            engine,
            "qwen3_8_flash_next requires a valid qwen4exp GGUF checkpoint on CUDA (EXL3 packs are retired)",
        ));
    }

    // Flash-Next GGUF checkpoint (`qwen4exp`)
    let candidates = gguf_select::of_architecture(&engine.model_dir, FLASH_NEXT_GGUF_ARCHITECTURE)
        .map_err(|e| map_eng_err(engine, e))?;
    let selected = candidates
        .first()
        .ok_or_else(|| refuse_plan(engine, "no Flash-Next qwen4exp GGUF resolved"))?;

    #[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
    {
        let _ = budget;
        let index_format = QsaIndexFormat::from_env().map_err(|e| map_eng_err(engine, e))?;
        plan_flash_next_metal_gguf_demand(engine, &selected.path, index_format)
    }

    #[cfg(all(
        not(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")),
        any(test, all(feature = "native-cuda", target_os = "linux"))
    ))]
    {
        use crate::family::admission_sketch::{
            ADMISSION_UNCERTAINTY_BAND_BYTES, FIXED_ADMISSION_MARGIN_BYTES, PREFILL_SPARE_MIN_BYTES,
        };
        use crate::family::mem::moe_context::{HostMemory, KvFormat as TierKvFormat};
        use flash_next::load::gguf::{GgufModel, plan::Card, plan::stack_alignment_reserve};

        let model = GgufModel::open(&selected.path)
            .map_err(|e| map_eng_err(engine, e))?
            .ok_or_else(|| refuse_plan(engine, "no Flash-Next qwen4exp GGUF resolved"))?;
        let files =
            resolve_referenced_files(model.shard_paths()).map_err(|e| map_eng_err(engine, e))?;
        require_nonempty_files(engine, &files)?;

        let ring_budget = flash_next::settings::ring_budget_bytes(
            std::env::var("INFERENCE_FLASH_NEXT_RING_BUDGET")
                .ok()
                .as_deref(),
        )
        .map_err(|e| map_eng_err(engine, e))?;
        let index_format = QsaIndexFormat::from_env().map_err(|e| map_eng_err(engine, e))?;
        let ctx_u32 = engine
            .context_limit
            .unwrap_or(INITIAL_CELLS as u32)
            .min(model.config().max_positions);
        let ctx = u64::from(ctx_u32);
        let min_slots = model.expert_slot_floor(engine.flash_next.as_ref().and_then(|o| o.slots));
        let host_avail = budget.host_available_bytes.unwrap_or(u64::MAX / 2);
        let host = HostMemory::with_floor(host_avail, host_avail, 0);
        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
        let decode_rows = {
            let requested_rows = engine
                .flash_next
                .as_ref()
                .and_then(|options| options.max_seqs)
                .unwrap_or(1);
            crate::family::step::qualified_direct_rows(
                usize::try_from(requested_rows).unwrap_or(usize::MAX),
            )
        };

        let resolve_for = |free_vram: u64| -> Result<
            (flash_next::moe::load_plan::FlashLoadPlan, u64),
            EngError,
        > {
            let card = Card {
                free_vram,
                host,
                ring_budget,
            };
            #[cfg(all(feature = "native-cuda", target_os = "linux"))]
            {
                let (plan, arena) = model.load_plan_with_decode_arena_rows(
                    card,
                    ctx_u32 as usize,
                    0,
                    decode_rows,
                )?;
                Ok((plan.with_index_format(index_format), arena))
            }
            #[cfg(not(all(feature = "native-cuda", target_os = "linux")))]
            {
                let plan = model.load_plan_staged(card)?;
                Ok((plan.with_index_format(index_format), 0))
            }
        };

        let free_vram = match budget.free_device_bytes {
            Some(free) => free.saturating_sub(budget.outstanding_device_reservations_bytes),
            None => {
                let (probe_plan, probe_arena) =
                    resolve_for(u64::MAX / 2).map_err(|e| map_eng_err(engine, e))?;
                let probe_load = probe_plan
                    .at_context(ctx, TierKvFormat::F16, min_slots)
                    .map_err(|e| map_eng_err(engine, e))?;
                let shape = probe_load.context.plan.shape();
                let fixed_reserves = DEVICE
                    .runtime_overhead_floor
                    .saturating_add(DEVICE.part_charge)
                    .saturating_add(FIXED_ADMISSION_MARGIN_BYTES as u64)
                    .saturating_add(PREFILL_SPARE_MIN_BYTES as u64)
                    .saturating_add(ADMISSION_UNCERTAINTY_BAND_BYTES);
                probe_load
                    .trunk_bytes
                    .saturating_add(probe_plan.delta_state_bytes)
                    .saturating_add(probe_load.kv_bytes)
                    .saturating_add((min_slots as u64).saturating_mul(shape.slot_cost()))
                    .saturating_add(probe_arena)
                    .saturating_add(ring_budget)
                    .saturating_add(
                        stack_alignment_reserve(shape.layers)
                            .map_err(|e| map_eng_err(engine, e))?,
                    )
                    .saturating_add(fixed_reserves)
            }
        };

        let (plan, decode_arena) = resolve_for(free_vram).map_err(|e| map_eng_err(engine, e))?;
        let load = plan
            .at_context(ctx, TierKvFormat::F16, min_slots)
            .map_err(|e| map_eng_err(engine, e))?;
        let align_reserve = stack_alignment_reserve(load.context.plan.shape().layers)
            .map_err(|e| map_eng_err(engine, e))?;
        let host_persistent = load
            .embedding_bytes
            .saturating_add(load.context.plan.cold_bytes());
        Ok(RuntimeMemoryDemand {
            family: engine.family.clone(),
            referenced_files: files.unique_files,
            unique_file_bytes: files.unique_bytes,
            deduplicated_links: files.deduplicated_links,
            weights_device_bytes: load
                .trunk_bytes
                .saturating_add(load.context.plan.bank_bytes()),
            expansion_and_repack_bytes: 0,
            inference_state_bytes: load.kv_bytes.saturating_add(plan.delta_state_bytes),
            workspace_and_peak_bytes: decode_arena
                .saturating_add(DEVICE.part_charge)
                .saturating_add(DEVICE.runtime_overhead_floor),
            persistent_and_staging_bytes: ring_budget.saturating_add(align_reserve),
            host_pinned_and_staging_bytes: host_persistent
                .saturating_add(files.unique_bytes.min(DEVICE.part_charge)),
            host_persistent_bytes: host_persistent,
            headroom_bytes: (FIXED_ADMISSION_MARGIN_BYTES as u64)
                .saturating_add(PREFILL_SPARE_MIN_BYTES as u64)
                .saturating_add(ADMISSION_UNCERTAINTY_BAND_BYTES),
        })
    }

    #[cfg(not(any(
        test,
        all(feature = "native-cuda", target_os = "linux"),
        all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
    )))]
    {
        let _ = (selected, budget);
        Err(refuse_plan(
            engine,
            "Flash-Next qwen4exp GGUF requires --features native-cuda on Linux or --features native-metal on Apple Silicon",
        ))
    }
}

fn flash_next_pack_runtime_bytes(pack: &IndexedSafetensorsPlan) -> (u64, u64) {
    (0, pack.payload_bytes)
}

fn sum_non_expert_gguf_bytes(header: &GgufHeader) -> (u64, u64) {
    let mut non_expert = 0u64;
    let mut expansion = 0u64;
    for tensor in header.tensors() {
        if tensor.name().contains("_exps") || tensor.name().contains("ngram") {
            continue;
        }
        let native = gguf_tensor_native_bytes(tensor.name(), tensor.ggml_type(), tensor.dims())
            .unwrap_or_else(|_| tensor.byte_len());
        let stored = tensor.byte_len();
        if native > stored {
            expansion = expansion.saturating_add(native - stored);
        }
        non_expert = non_expert.saturating_add(native);
    }
    (non_expert, expansion)
}

fn plan_nemotron35_demand(engine: &EngineConfig) -> Result<RuntimeMemoryDemand, String> {
    let cfg_path = engine.model_dir.join("config.json");
    let cfg_bytes =
        read_bounded_bytes(&cfg_path, CONFIG_JSON_LIMIT).map_err(|e| map_eng_err(engine, e))?;
    let spec = nemotron35::NemotronTextSpec::from_config(&cfg_bytes)
        .map_err(|e| map_eng_err(engine, e))?;
    let pack =
        resolve_indexed_safetensors(&engine.model_dir).map_err(|e| map_eng_err(engine, e))?;
    require_nonempty_files(engine, &pack.files)?;

    // Dense payload estimate from index + per-token KV state reservation for Nemotron-H.
    let geometry = spec.geometry();
    let attention_layers = spec
        .block_order()
        .iter()
        .filter(|kind| matches!(kind, nemotron35::NemotronBlockKind::Attention))
        .count() as u64;
    let kv_bytes_per_pos = u64::from(geometry.num_key_value_heads)
        .saturating_mul(u64::from(geometry.head_dim))
        .saturating_mul(4)
        .saturating_mul(attention_layers);
    let ctx = u64::from(engine.context_limit.unwrap_or(INITIAL_CELLS as u32));

    Ok(RuntimeMemoryDemand {
        family: engine.family.clone(),
        referenced_files: pack.files.unique_files,
        unique_file_bytes: pack.files.unique_bytes,
        deduplicated_links: pack.files.deduplicated_links,
        weights_device_bytes: pack.payload_bytes,
        expansion_and_repack_bytes: 0,
        inference_state_bytes: kv_bytes_per_pos.saturating_mul(ctx),
        workspace_and_peak_bytes: DEVICE.spare_min.saturating_add(pack.largest_tensor_bytes),
        persistent_and_staging_bytes: DEVICE.load_unplanned,
        host_pinned_and_staging_bytes: pack.largest_tensor_bytes.min(DEVICE.part_charge),
        host_persistent_bytes: 0,
        headroom_bytes: DEVICE.load_headroom,
    })
}

fn plan_nemotron_h_moe_demand(engine: &EngineConfig) -> Result<RuntimeMemoryDemand, String> {
    let host_spill = resolve_host_expert_bytes_override(&["FIFI_HOST_EXPERT_BYTES"], |var| {
        std::env::var_os(var)
    })
    .map_err(|e| map_eng_err(engine, e))?
    .0;
    plan_nemotron_h_moe_demand_with(
        engine,
        cfg!(all(feature = "native-cuda", target_os = "linux")),
        host_spill,
    )
}

fn plan_nemotron_h_moe_demand_with(
    engine: &EngineConfig,
    cuda_route: bool,
    host_spill: Option<u64>,
) -> Result<RuntimeMemoryDemand, String> {
    let gguf_path = nemotron_h_moe::weights::select_gguf(&engine.model_dir)
        .map_err(|e| map_eng_err(engine, e))?;
    let header =
        crate::weights::shared_header(&gguf_path, nemotron_h_moe::weights::LIMITS.max_header_bytes)
            .map_err(|e| map_eng_err(engine, e))?;
    let spec = nemotron_h_moe::NemotronHMoeSpec::from_header_file(&header, &gguf_path)
        .map_err(|e| map_eng_err(engine, e))?;
    let file_bytes = std::fs::metadata(&gguf_path)
        .map(|m| m.len())
        .map_err(|e| refuse_plan(engine, format!("stat {}: {e}", gguf_path.display())))?;
    let ctx = engine
        .context_limit
        .unwrap_or(INITIAL_CELLS as u32)
        .min(spec.context_length);
    let state_bytes = spec
        .canonical_state_layout(ctx)
        .and_then(|l| l.standalone_bytes())
        .map_err(|e| map_eng_err(engine, e))?;

    let (
        weights_device_bytes,
        expansion_and_repack_bytes,
        inference_state_bytes,
        workspace_and_peak_bytes,
        persistent_and_staging_bytes,
        host_pinned_and_staging_bytes,
        host_persistent_bytes,
    ) = if cuda_route {
        // Matches nemotron_h_moe::serve::start_cuda_engine (token_embd stays in embed reserve).
        #[cfg(feature = "native-cuda")]
        let dense_owned = crate::family::step::recipe::dense_tensors(
            &spec.recipe_layers(),
            Some("output.weight"),
        );
        #[cfg(feature = "native-cuda")]
        let dense_set_owned: HashSet<&str> = dense_owned.iter().map(String::as_str).collect();
        #[cfg(feature = "native-cuda")]
        let dense_set = Some(&dense_set_owned);
        #[cfg(not(feature = "native-cuda"))]
        let dense_set: Option<&HashSet<&str>> = None;
        let (dense_bytes, expert_bytes, expansion_bytes, _, summary) =
            account_gguf_split_tensors(&header, dense_set, &["token_embd.weight"], true)
                .map_err(|e| map_eng_err(engine, e))?;
        let spilled_experts = host_spill.map_or(0, |s| s.min(summary.spillable_routed_bytes));
        let kept_experts = expert_bytes.saturating_sub(spilled_experts);
        (
            dense_bytes.saturating_add(kept_experts),
            expansion_bytes,
            state_bytes,
            DEVICE.spare_min,
            embed_table_keep_free_bytes(&header).saturating_add(DEVICE.load_unplanned),
            spilled_experts.saturating_add(file_bytes.min(DEVICE.part_charge)),
            spilled_experts,
        )
    } else {
        (
            0,
            0,
            0,
            0,
            0,
            state_bytes,
            file_bytes.saturating_add(state_bytes),
        )
    };

    Ok(RuntimeMemoryDemand {
        family: engine.family.clone(),
        referenced_files: vec![gguf_path],
        unique_file_bytes: file_bytes,
        deduplicated_links: 0,
        weights_device_bytes,
        expansion_and_repack_bytes,
        inference_state_bytes,
        workspace_and_peak_bytes,
        persistent_and_staging_bytes,
        host_pinned_and_staging_bytes,
        host_persistent_bytes,
        headroom_bytes: DEVICE.load_headroom,
    })
}

fn plan_inkling2_demand(engine: &EngineConfig) -> Result<RuntimeMemoryDemand, String> {
    let mut paths = Vec::new();
    let (weights_device_bytes, expansion_bytes, kv_state_bytes) = if let Some(gguf_path) =
        inkling2::gguf_path(&engine.model_dir).map_err(|e| map_eng_err(engine, e))?
    {
        let plan = inkling2::GgufPlan::open(&gguf_path).map_err(|e| map_eng_err(engine, e))?;
        paths.push(gguf_path);
        let (dense_bytes, expansion) = sum_non_expert_gguf_bytes(&plan.header);
        let ctx_u32 = engine.context_limit.unwrap_or(INITIAL_CELLS as u32);
        let kv_plan = plan
            .spec
            .kv_plan(ctx_u32)
            .map_err(|e| map_eng_err(engine, e))?;
        (dense_bytes, expansion, kv_plan.windowed_bytes)
    } else {
        let cfg_path = engine.model_dir.join("config.json");
        let _cfg =
            read_bounded_bytes(&cfg_path, CONFIG_JSON_LIMIT).map_err(|e| map_eng_err(engine, e))?;
        let pack =
            resolve_indexed_safetensors(&engine.model_dir).map_err(|e| map_eng_err(engine, e))?;
        paths.extend(pack.files.unique_files);
        (pack.payload_bytes, 0, DEVICE.spare_min)
    };

    let ctx = engine.context_limit.unwrap_or(INITIAL_CELLS as u32) as usize;
    let draft_workspace = if let Ok(Some(draft)) = inkling2::configured_draft(ctx) {
        draft.workspace_bytes
    } else {
        0
    };
    let resolved = resolve_referenced_files(&paths).map_err(|e| map_eng_err(engine, e))?;
    require_nonempty_files(engine, &resolved)?;

    Ok(RuntimeMemoryDemand {
        family: engine.family.clone(),
        referenced_files: resolved.unique_files,
        unique_file_bytes: resolved.unique_bytes,
        deduplicated_links: resolved.deduplicated_links,
        weights_device_bytes,
        expansion_and_repack_bytes: expansion_bytes,
        inference_state_bytes: kv_state_bytes,
        workspace_and_peak_bytes: draft_workspace,
        persistent_and_staging_bytes: DEVICE.load_unplanned,
        host_pinned_and_staging_bytes: resolved.unique_bytes.min(DEVICE.part_charge),
        host_persistent_bytes: 0,
        headroom_bytes: DEVICE.load_headroom,
    })
}

fn embed_table_keep_free_bytes(header: &GgufHeader) -> u64 {
    let base = DEVICE
        .runtime_overhead_floor
        .max(DEVICE.embedding_table_reserve);
    base.saturating_add(embedding_table_bytes(header))
}

/// Whether a device gather reads a table of `kind` as stored: a plain float or a type with a native
/// kernel. [`embedding_table_bytes`] counts only such a table, and a test pins `EmbedTable::gathers`,
/// the card path's rule, to it on every GGUF type.
fn table_gathers_on_device(kind: GgufType) -> bool {
    kind.is_plain_float() || kind.has_native_kernel()
}

/// The bytes of `token_embd.weight` for a type that gathers on the device. Any other type counts
/// as `0`.
fn embedding_table_bytes(header: &GgufHeader) -> u64 {
    header
        .tensor("token_embd.weight")
        .filter(|t| table_gathers_on_device(t.ggml_type()))
        .map_or(0, |t| t.byte_len())
}

#[cfg(any(
    test,
    all(feature = "native-cuda", target_os = "linux"),
    all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
))]
fn plan_flint_gguf_demand_with_pair(
    engine: &EngineConfig,
    weights: &crate::weights::GgufWeights,
    flint: &flint::recipe::FlintGgufSpec,
    files: ResolvedFileSet,
    budget: PhysicalAdmissionBudget,
    full_pair: KvPlanePair,
) -> Result<RuntimeMemoryDemand, String> {
    let header = weights.header();
    let (_, _, expansion_bytes, _, routed_summary) =
        account_gguf_split_tensors(header, None, &[], false).map_err(|e| map_eng_err(engine, e))?;

    let swa_layers = flint.is_swa.iter().filter(|&&f| f).count();
    let full_layers = flint.block_count.saturating_sub(swa_layers) as u64;
    let row = KvRowShape {
        heads_kv: flint.heads_kv as u64,
        head_dim: flint.head_dim as u64,
    };
    let layer_per_pos = full_pair
        .layer_position_bytes(row)
        .map_err(|e| map_eng_err(engine, e))?;
    let swa_per_pos = KvFormat::F16
        .layer_position_bytes(row)
        .map_err(|e| map_eng_err(engine, e))?;
    let target_ctx =
        u64::from(engine.context_limit.unwrap_or(INITIAL_CELLS as u32)).min(flint.context as u64);
    let full_kv_per_cell = full_layers.saturating_mul(layer_per_pos);
    let slack = DEFAULT_CHUNK_ROWS as usize;
    let swa_slots = (flint.sliding_window as u64).saturating_add(slack as u64);
    let swa_bytes = (swa_layers as u64)
        .saturating_mul(swa_slots)
        .saturating_mul(swa_per_pos);
    let dense_full_kv = full_kv_per_cell.saturating_mul(target_ctx);
    let dormant_q8 = full_pair == KvPlanePair::INT8_G32;
    let (_, full_kv_bytes, dormant_host_pinned, dormant_host_park) = resolve_dormant_kv_bytes(
        engine,
        dormant_q8,
        DormantReserveSpec {
            family: "flint",
            counts: [0, 0, 0, flint.block_count],
            heads: [flint.heads_q, flint.heads_kv, flint.head_dim],
            kv_pair: full_pair,
            rope: (flint.rot_dims, [0; 4], flint.freq_base, 1.0, flint.context),
            target_kv: target_ctx as usize,
            sessions: 1,
            exact_sessions: false,
            piece_rows: slack,
            sliding: swa_layers > 0,
            has_sinks: flint.has_sinks.iter().any(|&s| s),
        },
        dense_full_kv,
    )?;
    let keep_free = embed_table_keep_free_bytes(header);
    let swa_base = swa_kv_base_reserve(
        keep_free,
        swa_layers,
        flint.sliding_window,
        slack,
        flint.heads_kv,
        flint.head_dim,
    );
    let swa_full_reserve = swa_base
        .checked_add(full_kv_bytes)
        .ok_or_else(|| refuse_plan(engine, "flint device reserve overflow"))?;
    let headroom_bytes = DEVICE.flint_headroom.max(DEVICE.load_headroom);
    let spill_reserve = swa_full_reserve
        .saturating_add(headroom_bytes.saturating_sub(DEVICE.load_headroom))
        .saturating_add(DEVICE.spare_min)
        .saturating_add(expansion_bytes);
    let (resident_weights, spilled_experts) = resolve_spill_for_budget(
        "flint",
        &routed_summary,
        spill_reserve,
        &["FIFI_HOST_EXPERT_BYTES"],
        budget,
    )
    .map_err(|e| map_eng_err(engine, e))?;
    let host_persistent = spilled_experts
        .saturating_add(dormant_host_park)
        .saturating_add(dormant_host_pinned);

    Ok(RuntimeMemoryDemand {
        family: engine.family.clone(),
        referenced_files: files.unique_files,
        unique_file_bytes: files.unique_bytes,
        deduplicated_links: files.deduplicated_links,
        weights_device_bytes: resident_weights,
        expansion_and_repack_bytes: expansion_bytes,
        inference_state_bytes: swa_bytes.saturating_add(full_kv_bytes),
        workspace_and_peak_bytes: DEVICE.spare_min,
        persistent_and_staging_bytes: keep_free
            .saturating_add(DEVICE.load_unplanned)
            .saturating_add(DEVICE.uncertainty_band),
        host_pinned_and_staging_bytes: host_persistent.saturating_add(DEVICE.part_charge),
        host_persistent_bytes: host_persistent,
        headroom_bytes,
    })
}

fn plan_flint_demand(
    engine: &EngineConfig,
    budget: PhysicalAdmissionBudget,
) -> Result<RuntimeMemoryDemand, String> {
    if has_gguf_checkpoint(&engine.model_dir) {
        #[cfg(not(any(
            test,
            all(feature = "native-cuda", target_os = "linux"),
            all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
        )))]
        {
            let _ = budget;
            return Err(refuse_plan(
                engine,
                "Flint GGUF requires --features native-cuda on Linux or --features native-metal on Apple Silicon",
            ));
        }
        #[cfg(any(
            test,
            all(feature = "native-cuda", target_os = "linux"),
            all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
        ))]
        {
            let candidates =
                gguf_select::of_architecture(&engine.model_dir, FLINT_GGUF_ARCHITECTURE)
                    .map_err(|e| map_eng_err(engine, e))?;
            let selected = candidates
                .first()
                .ok_or_else(|| refuse_plan(engine, "no valid Flint GGUF checkpoint resolved"))?;
            let (weights, files) =
                resolve_single_or_split_gguf_any_type(&selected.path, flint_gguf_limits())
                    .map_err(|e| map_eng_err(engine, e))?;
            require_nonempty_files(engine, &files)?;

            let flint = flint::recipe::FlintGgufSpec::from_weights(&weights)
                .map_err(|e| map_eng_err(engine, e))?;
            let is_metal = cfg!(all(
                feature = "native-metal",
                target_os = "macos",
                target_arch = "aarch64"
            ));
            let full_pair = if is_metal {
                KvPlanePair::F16
            } else {
                step_kv_plane_pair_with_default(
                    flint.heads_q,
                    flint.heads_kv,
                    flint.head_dim,
                    false,
                )
                .map_err(|e| map_eng_err(engine, e))?
            };
            return plan_flint_gguf_demand_with_pair(
                engine, &weights, &flint, files, budget, full_pair,
            );
        }
    }

    if !cfg!(all(
        feature = "native-mlx",
        target_os = "macos",
        target_arch = "aarch64"
    )) {
        return Err(refuse_plan(
            engine,
            "Flint safetensors requires --features native-mlx on Apple Silicon (or supply a Flint GGUF checkpoint)",
        ));
    }
    let pack =
        resolve_indexed_safetensors(&engine.model_dir).map_err(|e| map_eng_err(engine, e))?;
    let mut files_to_resolve = pack.files.unique_files.clone();
    let ngram = engine.model_dir.join(NGRAM_EMBEDDING_FILE);
    if ngram.exists() {
        files_to_resolve.push(ngram);
    }
    let resolved =
        resolve_referenced_files(&files_to_resolve).map_err(|e| map_eng_err(engine, e))?;
    require_nonempty_files(engine, &resolved)?;
    Ok(RuntimeMemoryDemand {
        family: engine.family.clone(),
        referenced_files: resolved.unique_files,
        unique_file_bytes: resolved.unique_bytes,
        deduplicated_links: resolved.deduplicated_links,
        weights_device_bytes: pack.payload_bytes,
        expansion_and_repack_bytes: 0,
        inference_state_bytes: 0,
        workspace_and_peak_bytes: DEVICE.spare_min,
        persistent_and_staging_bytes: pack.largest_tensor_bytes,
        host_pinned_and_staging_bytes: pack.largest_tensor_bytes.min(DEVICE.part_charge),
        host_persistent_bytes: 0,
        headroom_bytes: DEVICE.load_headroom,
    })
}

fn plan_inkling2_mini_demand(engine: &EngineConfig) -> Result<RuntimeMemoryDemand, String> {
    if !(cfg!(all(
        feature = "native-mlx",
        target_os = "macos",
        target_arch = "aarch64"
    )) || cfg!(all(
        feature = "native-metal",
        target_os = "macos",
        target_arch = "aarch64"
    ))) {
        return Err(refuse_plan(
            engine,
            "inkling2_mini requires Apple Silicon native-mlx or native-metal execution",
        ));
    }
    let pack =
        resolve_indexed_safetensors(&engine.model_dir).map_err(|e| map_eng_err(engine, e))?;
    require_nonempty_files(engine, &pack.files)?;
    Ok(RuntimeMemoryDemand {
        family: engine.family.clone(),
        referenced_files: pack.files.unique_files,
        unique_file_bytes: pack.files.unique_bytes,
        deduplicated_links: pack.files.deduplicated_links,
        weights_device_bytes: pack.payload_bytes,
        expansion_and_repack_bytes: 0,
        inference_state_bytes: 0,
        workspace_and_peak_bytes: DEVICE.spare_min,
        persistent_and_staging_bytes: pack.largest_tensor_bytes,
        host_pinned_and_staging_bytes: pack.largest_tensor_bytes.min(DEVICE.part_charge),
        host_persistent_bytes: 0,
        headroom_bytes: DEVICE.load_headroom,
    })
}

fn plan_minicpm5_from_parts(
    engine: &EngineConfig,
    header: &GgufHeader,
    spec: MiniCPM5Spec,
    files: ResolvedFileSet,
) -> Result<RuntimeMemoryDemand, String> {
    let kv_pair = step_kv_plane_pair_with_default(
        spec.heads as usize,
        spec.kv_heads as usize,
        spec.head_dim as usize,
        false,
    )
    .map_err(|e| map_eng_err(engine, e))?;
    let eviction = MoeEvictConfig::from_env()
        .map_err(|e| map_eng_err(engine, e))?
        .enable_override;
    let host_spill = resolve_host_expert_bytes_override(&["FIFI_HOST_EXPERT_BYTES"], |var| {
        std::env::var_os(var)
    })
    .map_err(|e| map_eng_err(engine, e))?
    .0;
    plan_minicpm5_from_parts_with_pair(engine, header, spec, files, kv_pair, eviction, host_spill)
}

fn plan_minicpm5_from_parts_with_pair(
    engine: &EngineConfig,
    header: &GgufHeader,
    spec: MiniCPM5Spec,
    files: ResolvedFileSet,
    kv_pair: KvPlanePair,
    eviction: Option<bool>,
    host_spill: Option<u64>,
) -> Result<RuntimeMemoryDemand, String> {
    // MiniCPM5 streams `token_embd.weight` from host storage via `FileEmbedding` and uploads all
    // transformer layers + `output_norm.weight` + `output.weight` to CUDA via the shared `LoopStep` loader.
    let (dense_bytes, expert_bytes, expansion_bytes, _, _) =
        account_gguf_split_tensors(header, None, &["token_embd.weight"], true)
            .map_err(|e| map_eng_err(engine, e))?;
    let host_spill = startup_host_expert_target(MINICPM5_ARCHITECTURE, eviction, host_spill)
        .map_err(|e| map_eng_err(engine, e))?;
    let kept_experts = match host_spill {
        Some(spill) => expert_bytes.saturating_sub(spill),
        None => expert_bytes,
    };
    let spilled_experts = expert_bytes.saturating_sub(kept_experts);

    let (heads_q, heads_kv, head_dim) = (
        spec.heads as usize,
        spec.kv_heads as usize,
        spec.head_dim as usize,
    );
    let per_slot = kv_pair
        .layer_position_bytes(KvRowShape {
            heads_kv: spec.kv_heads,
            head_dim: spec.head_dim,
        })
        .map_err(|e| map_eng_err(engine, e))?;
    let ctx = u64::from(engine.context_limit.unwrap_or(INITIAL_CELLS as u32)).min(spec.context);
    let dense_kv = (spec.layers as u64)
        .saturating_mul(per_slot)
        .saturating_mul(ctx);
    let dormant_q8 = kv_pair == KvPlanePair::INT8_G32;
    let (_, kv_bytes, dormant_host_pinned, dormant_host_park) = resolve_dormant_kv_bytes(
        engine,
        dormant_q8,
        DormantReserveSpec {
            family: MINICPM5_ARCHITECTURE,
            counts: [0, 0, 0, spec.layers],
            heads: [heads_q, heads_kv, head_dim],
            kv_pair,
            rope: (
                head_dim,
                [0; 4],
                spec.rope_theta,
                1.0,
                spec.context as usize,
            ),
            target_kv: ctx as usize,
            sessions: 1,
            exact_sessions: false,
            piece_rows: 256,
            sliding: false,
            has_sinks: false,
        },
        dense_kv,
    )?;
    let host_persistent = spilled_experts
        .saturating_add(dormant_host_park)
        .saturating_add(dormant_host_pinned);

    Ok(RuntimeMemoryDemand {
        family: engine.family.clone(),
        referenced_files: files.unique_files,
        unique_file_bytes: files.unique_bytes,
        deduplicated_links: files.deduplicated_links,
        weights_device_bytes: dense_bytes.saturating_add(kept_experts),
        expansion_and_repack_bytes: expansion_bytes,
        inference_state_bytes: kv_bytes,
        workspace_and_peak_bytes: DEVICE.spare_min,
        persistent_and_staging_bytes: DEVICE
            .runtime_overhead_floor
            .saturating_add(DEVICE.load_unplanned),
        host_pinned_and_staging_bytes: host_persistent
            .saturating_add(files.unique_bytes.min(DEVICE.part_charge)),
        host_persistent_bytes: host_persistent,
        // Matches MiniCPM5's 2 GiB GPU runtime headroom (`minicpm5/serve.rs:65`).
        headroom_bytes: DEVICE.load_headroom.saturating_mul(2),
    })
}

fn plan_minicpm5_demand(engine: &EngineConfig) -> Result<RuntimeMemoryDemand, String> {
    let candidates = gguf_select::of_architecture(&engine.model_dir, MINICPM5_ARCHITECTURE)
        .map_err(|e| map_eng_err(engine, e))?;
    let selected = candidates
        .first()
        .ok_or_else(|| refuse_plan(engine, "no valid MiniCPM5 GGUF checkpoint resolved"))?;
    let model = minicpm5::open_minicpm5_15b_a2b5(&selected.path, None)
        .map_err(|e| map_eng_err(engine, e))?;
    let resolved = resolve_referenced_files(&[model.path().to_path_buf()])
        .map_err(|e| map_eng_err(engine, e))?;
    require_nonempty_files(engine, &resolved)?;
    plan_minicpm5_from_parts(engine, model.header(), model.spec(), resolved)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NemoCudaHost {
    Off,
    Discrete,
    Unified,
}

fn nemochonk_cuda_enabled() -> bool {
    nemochonk::serve::cuda_enabled_for_gguf()
}

fn nemochonk_cuda_host_for_budget(
    cuda_enabled: bool,
    budget: PhysicalAdmissionBudget,
) -> NemoCudaHost {
    if !cuda_enabled {
        NemoCudaHost::Off
    } else if matches!(budget.topology, PlacementTopology::Unified { .. }) {
        NemoCudaHost::Unified
    } else {
        NemoCudaHost::Discrete
    }
}

fn plan_nemochonk_demand(
    engine: &EngineConfig,
    budget: PhysicalAdmissionBudget,
) -> Result<RuntimeMemoryDemand, String> {
    let cuda_host = nemochonk_cuda_host_for_budget(nemochonk_cuda_enabled(), budget);
    plan_nemochonk_demand_with_cuda(engine, budget, cuda_host)
}

fn plan_nemochonk_demand_with_cuda(
    engine: &EngineConfig,
    budget: PhysicalAdmissionBudget,
    cuda_host: NemoCudaHost,
) -> Result<RuntimeMemoryDemand, String> {
    match nemochonk::serve::select_backend(&engine.model_dir).map_err(|e| map_eng_err(engine, e))? {
        nemochonk::serve::Backend::Gguf(path) => {
            plan_nemochonk_gguf_demand(engine, &path, budget, cuda_host)
        }
        nemochonk::serve::Backend::Checkpoint(directory) => {
            plan_nemochonk_checkpoint_demand_at(engine, &directory, budget)
        }
    }
}

fn plan_nemochonk_gguf_demand(
    engine: &EngineConfig,
    path: &Path,
    budget: PhysicalAdmissionBudget,
    cuda_host: NemoCudaHost,
) -> Result<RuntimeMemoryDemand, String> {
    let (weights, files) = resolve_single_or_split_gguf_any_type(path, nemochonk::weights::LIMITS)
        .map_err(|e| map_eng_err(engine, e))?;
    require_nonempty_files(engine, &files)?;
    let geometry =
        nemochonk::weights::validate_metadata(&weights).map_err(|e| map_eng_err(engine, e))?;
    let trained_context = u32::try_from(geometry.context).map_err(|_| {
        refuse_plan(
            engine,
            format!(
                "NemoChonk context length {} exceeds the serving limit",
                geometry.context
            ),
        )
    })?;
    let limit = bounded_context(nemochonk::FAMILY, engine.context_limit, trained_context)
        .map_err(|e| map_eng_err(engine, e))?;
    let state_bytes = nemochonk::step::state_bytes_at(&geometry, limit as usize);
    plan_nemochonk_gguf_parts(
        engine,
        weights.header(),
        &geometry,
        state_bytes,
        files,
        budget,
        cuda_host,
    )
}

fn plan_nemochonk_gguf_parts(
    engine: &EngineConfig,
    header: &GgufHeader,
    geometry: &nemochonk::weights::Geometry,
    state_bytes: u64,
    files: ResolvedFileSet,
    budget: PhysicalAdmissionBudget,
    cuda_host: NemoCudaHost,
) -> Result<RuntimeMemoryDemand, String> {
    let no_promotion: HashSet<&str> = HashSet::new();
    if cuda_host == NemoCudaHost::Off {
        let (dense_bytes, expert_bytes, expansion, _, _) =
            account_gguf_split_tensors(header, Some(&no_promotion), &[], false)
                .map_err(|e| map_eng_err(engine, e))?;
        let total_weight_bytes = dense_bytes.saturating_add(expert_bytes);
        let host_demand = total_weight_bytes
            .saturating_add(expansion)
            .saturating_add(state_bytes);
        if let Some(host_avail) = budget.host_available_bytes
            && host_avail < host_demand
        {
            return Err(refuse_plan(
                engine,
                format!("CPU NemoChonk host RAM demand {host_demand} B exceeds {host_avail} B"),
            ));
        }
        return Ok(RuntimeMemoryDemand {
            family: engine.family.clone(),
            referenced_files: files.unique_files,
            unique_file_bytes: files.unique_bytes,
            deduplicated_links: files.deduplicated_links,
            weights_device_bytes: 0,
            expansion_and_repack_bytes: 0,
            inference_state_bytes: 0,
            workspace_and_peak_bytes: 0,
            persistent_and_staging_bytes: 0,
            host_pinned_and_staging_bytes: 0,
            host_persistent_bytes: host_demand,
            headroom_bytes: 0,
        });
    }

    if matches!(budget.topology, PlacementTopology::Unified { .. })
        || cuda_host == NemoCudaHost::Unified
    {
        return Err(refuse_plan(
            engine,
            "CUDA NemoChonk requires discrete device and host memory; unified topology is refused",
        ));
    }
    let cuda =
        cuda_demand_geometry_from_header(header, geometry).map_err(|e| map_eng_err(engine, e))?;
    let dense_bytes =
        cuda_dense_device_bytes(header, geometry).map_err(|e| map_eng_err(engine, e))?;
    let overflow = |what: &str| {
        refuse_plan(
            engine,
            format!("CUDA NemoChonk {what} byte count overflows u64"),
        )
    };
    let headroom = DEVICE.expert_tier_headroom;
    let fixed_device_no_stage = dense_bytes
        .checked_add(state_bytes)
        .and_then(|bytes| bytes.checked_add(cuda.workspace_bytes))
        .and_then(|bytes| bytes.checked_add(headroom))
        .ok_or_else(|| overflow("device demand"))?;
    let all_resident_bytes = cuda
        .layer_bytes
        .iter()
        .try_fold(0u64, |sum, &b| sum.checked_add(b))
        .ok_or_else(|| overflow("resident layers"))?;
    let free_avail = budget
        .free_device_bytes
        .map(|free| free.saturating_sub(budget.outstanding_device_reservations_bytes));
    let (resident_layers, resident_bytes, staging_vram_bytes) = match free_avail {
        // An unconstrained plan is the conservative upper bound: every MoE layer
        // is charged resident with zero staging banks.
        None => (cuda.layer_bytes.len(), all_resident_bytes, 0),
        Some(avail)
            if fixed_device_no_stage
                .checked_add(all_resident_bytes)
                .is_some_and(|sum| sum <= avail) =>
        {
            (cuda.layer_bytes.len(), all_resident_bytes, 0)
        }
        Some(avail) => {
            let fixed_with_stage = fixed_device_no_stage
                .checked_add(cuda.stage_vram_bytes)
                .ok_or_else(|| overflow("device demand"))?;
            if avail < fixed_with_stage {
                return Err(refuse_plan(
                    engine,
                    format!(
                        "CUDA NemoChonk device demand {fixed_with_stage} B exceeds available device budget {avail} B"
                    ),
                ));
            }
            let mut spare = avail - fixed_with_stage;
            let mut resident = 0usize;
            let mut bytes = 0u64;
            for &lb in &cuda.layer_bytes {
                if lb > spare {
                    break;
                }
                spare -= lb;
                bytes = bytes
                    .checked_add(lb)
                    .ok_or_else(|| overflow("resident layers"))?;
                resident += 1;
            }
            (resident, bytes, cuda.stage_vram_bytes)
        }
    };
    let weights_device_bytes = dense_bytes
        .checked_add(resident_bytes)
        .ok_or_else(|| overflow("weights"))?;

    let cold = &cuda.layer_bytes[resident_layers..];
    let (host_pinned_and_staging_bytes, host_persistent_bytes) = if cold.is_empty() {
        (0, 0)
    } else {
        let fixed_host = cuda
            .stage_host_ring_bytes
            .checked_add(CUDA_HOST_STAGING_RESERVE)
            .ok_or_else(|| overflow("host demand"))?;
        let pinned_bytes = match budget.host_available_bytes {
            Some(avail) => {
                if avail < fixed_host {
                    return Err(refuse_plan(
                        engine,
                        format!("CUDA NemoChonk host RAM demand {fixed_host} B exceeds {avail} B"),
                    ));
                }
                let mask = crate::family::mem::layer_rung::plan_host_pinned_with_spare(
                    cold,
                    avail - fixed_host,
                );
                cold.iter()
                    .zip(mask)
                    .filter(|&(_, pinned)| pinned)
                    .try_fold(0u64, |sum, (&lb, _)| sum.checked_add(lb))
                    .ok_or_else(|| overflow("pinned layers"))?
            }
            None => 0,
        };
        let host_staging = fixed_host
            .checked_add(pinned_bytes)
            .ok_or_else(|| overflow("host staging"))?;
        (host_staging, pinned_bytes)
    };

    Ok(RuntimeMemoryDemand {
        family: engine.family.clone(),
        referenced_files: files.unique_files,
        unique_file_bytes: files.unique_bytes,
        deduplicated_links: files.deduplicated_links,
        weights_device_bytes,
        expansion_and_repack_bytes: 0,
        inference_state_bytes: state_bytes,
        workspace_and_peak_bytes: cuda.workspace_bytes,
        persistent_and_staging_bytes: staging_vram_bytes,
        host_pinned_and_staging_bytes,
        host_persistent_bytes,
        headroom_bytes: headroom,
    })
}

fn plan_nemochonk_checkpoint_demand_at(
    engine: &EngineConfig,
    directory: &Path,
    budget: PhysicalAdmissionBudget,
) -> Result<RuntimeMemoryDemand, String> {
    let manifest =
        nemochonk::CheckpointManifest::open(directory).map_err(|e| map_eng_err(engine, e))?;
    let mut paths = vec![
        directory.join("params.json"),
        directory.join("consolidated.safetensors.index.json"),
    ];
    paths.extend(manifest.shard_paths());
    let files = resolve_referenced_files(&paths).map_err(|e| map_eng_err(engine, e))?;
    require_nonempty_files(engine, &files)?;
    let payload_bytes = manifest.payload_bytes;
    let geometry = crate::family::nemochonk::checkpoint_weights::geometry_from_manifest(&manifest)
        .map_err(|e| map_eng_err(engine, e))?;
    let trained_context = u32::try_from(geometry.context).map_err(|_| {
        refuse_plan(
            engine,
            format!(
                "NemoChonk context length {} exceeds the serving limit",
                geometry.context
            ),
        )
    })?;
    let limit = bounded_context(nemochonk::FAMILY, engine.context_limit, trained_context)
        .map_err(|e| map_eng_err(engine, e))?;
    let state_bytes = nemochonk::step::state_bytes_at(&geometry, limit as usize);
    let host_demand = payload_bytes.saturating_add(state_bytes);
    if let Some(host_avail) = budget.host_available_bytes
        && host_avail < host_demand
    {
        return Err(refuse_plan(
            engine,
            format!("CPU NemoChonk host RAM demand {host_demand} B exceeds {host_avail} B"),
        ));
    }
    Ok(RuntimeMemoryDemand {
        family: engine.family.clone(),
        referenced_files: files.unique_files,
        unique_file_bytes: files.unique_bytes,
        deduplicated_links: files.deduplicated_links,
        weights_device_bytes: 0,
        expansion_and_repack_bytes: 0,
        inference_state_bytes: 0,
        workspace_and_peak_bytes: 0,
        persistent_and_staging_bytes: 0,
        host_pinned_and_staging_bytes: 0,
        host_persistent_bytes: host_demand,
        headroom_bytes: 0,
    })
}

fn plan_sensenova_demand(
    engine: &EngineConfig,
    budget: PhysicalAdmissionBudget,
) -> Result<RuntimeMemoryDemand, String> {
    let cuda_enabled = std::env::var("FIFI_SENSENOVA_CUDA").is_ok_and(|v| v == "1");
    plan_sensenova_demand_with(engine, cuda_enabled, budget)
}

fn plan_sensenova_demand_with(
    engine: &EngineConfig,
    cuda_enabled: bool,
    budget: PhysicalAdmissionBudget,
) -> Result<RuntimeMemoryDemand, String> {
    let path =
        sensenova::serve::select_gguf(&engine.model_dir).map_err(|e| map_eng_err(engine, e))?;
    let (weights, files) = resolve_single_or_split_gguf_any_type(&path, default_gguf_limits())
        .map_err(|e| map_eng_err(engine, e))?;
    require_nonempty_files(engine, &files)?;
    let header = weights.header();
    let (total_weight_bytes, _, expansion, _, _) =
        account_gguf_split_tensors(header, None, &[], false).map_err(|e| map_eng_err(engine, e))?;
    let embed_keep = embed_table_keep_free_bytes(header);

    if cuda_enabled {
        let loop_weights = sensenova::weights::LoopWeights::open(Arc::new(weights))
            .map_err(|e| map_eng_err(engine, e))?;
        return sensenova_cuda_from_loop(
            engine,
            &loop_weights,
            total_weight_bytes,
            expansion,
            embed_keep,
            files,
        );
    }

    // Host CPU-only execution (`FIFI_SENSENOVA_CUDA != 1`) consumes zero device VRAM and holds
    // weights plus host expansion/scratch in RAM.
    let host_demand = total_weight_bytes.saturating_add(expansion);
    if let Some(host_avail) = budget.host_available_bytes
        && host_avail < host_demand
    {
        return Err(refuse_plan(
            engine,
            format!("CPU SenseNova host RAM demand {host_demand} B exceeds {host_avail} B"),
        ));
    }

    Ok(RuntimeMemoryDemand {
        family: engine.family.clone(),
        referenced_files: files.unique_files.clone(),
        unique_file_bytes: files.unique_bytes,
        deduplicated_links: files.deduplicated_links,
        weights_device_bytes: 0,
        expansion_and_repack_bytes: 0,
        inference_state_bytes: 0,
        workspace_and_peak_bytes: 0,
        persistent_and_staging_bytes: 0,
        host_pinned_and_staging_bytes: 0,
        host_persistent_bytes: host_demand,
        headroom_bytes: 0,
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DecisionAdmissionBackend {
    Cpu,
    Cuda,
    Metal,
}

fn resolve_decision_backend(
    cuda_raw: Option<&str>,
    metal_raw: Option<&str>,
    cuda_compiled: bool,
    metal_compiled: bool,
    free_device_bytes: Option<u64>,
    required_bytes: u64,
) -> Result<DecisionAdmissionBackend, EngError> {
    let cuda_explicit = sensenova::decision::switch_setting(cuda_raw)?;
    let metal_explicit = sensenova::decision::metal_switch_setting(metal_raw)?;
    if cuda_compiled {
        if metal_explicit == Some(true) {
            return Err(EngError::BadRequest(
                "--device metal and FIFI_SENSENOVA_DECISION_METAL=1 need a build with the native Metal feature on Apple silicon".to_string(),
            ));
        }
        let use_cuda = match cuda_explicit {
            Some(on) => on,
            None => free_device_bytes.is_none_or(|free| free >= required_bytes),
        };
        return Ok(if use_cuda {
            DecisionAdmissionBackend::Cuda
        } else {
            DecisionAdmissionBackend::Cpu
        });
    }
    if metal_compiled {
        if cuda_explicit == Some(true) {
            return Err(EngError::BadRequest(
                "--device cuda and FIFI_SENSENOVA_DECISION_CUDA=1 need a build with the native CUDA feature on Linux".to_string(),
            ));
        }
        let use_metal = match metal_explicit {
            Some(on) => on,
            None => free_device_bytes.is_none_or(|free| free >= required_bytes),
        };
        return Ok(if use_metal {
            DecisionAdmissionBackend::Metal
        } else {
            DecisionAdmissionBackend::Cpu
        });
    }
    if cuda_explicit == Some(true) {
        return Err(EngError::BadRequest(
            "--device cuda and FIFI_SENSENOVA_DECISION_CUDA=1 need a build with the native CUDA feature on Linux".to_string(),
        ));
    }
    if metal_explicit == Some(true) {
        return Err(EngError::BadRequest(
            "--device metal and FIFI_SENSENOVA_DECISION_METAL=1 need a build with the native Metal feature on Apple silicon".to_string(),
        ));
    }
    Ok(DecisionAdmissionBackend::Cpu)
}

fn plan_sensenova_decision_demand(
    engine: &EngineConfig,
    budget: PhysicalAdmissionBudget,
) -> Result<RuntimeMemoryDemand, String> {
    let path =
        sensenova::decision::select_gguf(&engine.model_dir).map_err(|e| map_eng_err(engine, e))?;
    let (weights, files) =
        resolve_single_or_split_gguf_any_type(&path, sensenova::decision::LIMITS)
            .map_err(|e| map_eng_err(engine, e))?;
    require_nonempty_files(engine, &files)?;
    let (total_weight_bytes, _, expansion, _, _) =
        account_gguf_split_tensors(weights.header(), None, &[], false)
            .map_err(|e| map_eng_err(engine, e))?;
    let staged_bytes = sensenova::decision::STAGED_WEIGHT_BYTES as u64;
    let headroom = sensenova::decision::ACTIVATION_HEADROOM_BYTES as u64;
    let cuda_raw = sensenova::decision::switch_raw();
    let metal_raw = sensenova::decision::metal_switch_raw();
    let backend = resolve_decision_backend(
        cuda_raw.as_deref(),
        metal_raw.as_deref(),
        cfg!(all(feature = "native-cuda", target_os = "linux")),
        cfg!(all(
            feature = "native-metal",
            target_os = "macos",
            target_arch = "aarch64"
        )),
        budget.free_device_bytes,
        staged_bytes.saturating_add(headroom),
    )
    .map_err(|e| map_eng_err(engine, e))?;
    let on_device = backend != DecisionAdmissionBackend::Cpu;
    let host_embd_bytes = weights
        .header()
        .tensor("token_embd.weight")
        .map_or(0, |info| info.byte_len());
    let host_demand = if on_device {
        host_embd_bytes
    } else {
        total_weight_bytes.saturating_add(expansion)
    };
    if !on_device
        && let Some(host_avail) = budget.host_available_bytes
        && host_avail < host_demand
    {
        return Err(refuse_plan(
            engine,
            format!(
                "CPU SenseNova-Decision host RAM demand {host_demand} B exceeds {host_avail} B"
            ),
        ));
    }
    Ok(RuntimeMemoryDemand {
        family: engine.family.clone(),
        referenced_files: files.unique_files.clone(),
        unique_file_bytes: files.unique_bytes,
        deduplicated_links: files.deduplicated_links,
        weights_device_bytes: if on_device { staged_bytes } else { 0 },
        expansion_and_repack_bytes: 0,
        inference_state_bytes: 0,
        workspace_and_peak_bytes: 0,
        persistent_and_staging_bytes: 0,
        host_pinned_and_staging_bytes: 0,
        host_persistent_bytes: host_demand,
        headroom_bytes: if on_device { headroom } else { 0 },
    })
}

#[cfg(test)]
mod decision_admission_tests {
    use super::{DecisionAdmissionBackend, resolve_decision_backend};

    #[test]
    fn decision_backend_honors_cuda_metal_and_cpu_tri_state_rules() {
        let req = 7_410_462_720u64;
        for word in ["0", "false", "off"] {
            assert_eq!(
                resolve_decision_backend(Some(word), None, true, false, Some(req * 2), req)
                    .unwrap(),
                DecisionAdmissionBackend::Cpu
            );
            assert_eq!(
                resolve_decision_backend(None, Some(word), false, true, Some(req * 2), req)
                    .unwrap(),
                DecisionAdmissionBackend::Cpu
            );
        }
        assert_eq!(
            resolve_decision_backend(Some("1"), None, true, false, Some(1024), req).unwrap(),
            DecisionAdmissionBackend::Cuda
        );
        assert_eq!(
            resolve_decision_backend(None, None, true, false, Some(req - 1), req).unwrap(),
            DecisionAdmissionBackend::Cpu
        );
        assert_eq!(
            resolve_decision_backend(None, None, true, false, Some(req), req).unwrap(),
            DecisionAdmissionBackend::Cuda
        );
        assert_eq!(
            resolve_decision_backend(None, Some("1"), false, true, Some(1024), req).unwrap(),
            DecisionAdmissionBackend::Metal
        );
        assert_eq!(
            resolve_decision_backend(None, None, false, true, Some(req - 1), req).unwrap(),
            DecisionAdmissionBackend::Cpu
        );
        assert_eq!(
            resolve_decision_backend(None, None, false, true, Some(req), req).unwrap(),
            DecisionAdmissionBackend::Metal
        );
        assert_eq!(
            resolve_decision_backend(None, None, false, false, Some(req * 2), req).unwrap(),
            DecisionAdmissionBackend::Cpu
        );
        assert!(resolve_decision_backend(None, Some("1"), true, false, Some(req), req).is_err());
        assert!(resolve_decision_backend(Some("1"), None, false, true, Some(req), req).is_err());
        assert!(resolve_decision_backend(Some("1"), None, false, false, Some(req), req).is_err());
        assert!(resolve_decision_backend(None, Some("1"), false, false, Some(req), req).is_err());
        assert!(
            resolve_decision_backend(Some("maybe"), None, true, false, Some(req), req).is_err()
        );
        assert!(
            resolve_decision_backend(None, Some("maybe"), false, true, Some(req), req).is_err()
        );
        assert_eq!(
            resolve_decision_backend(None, None, true, false, None, req).unwrap(),
            DecisionAdmissionBackend::Cuda
        );
        assert_eq!(
            resolve_decision_backend(None, None, false, true, None, req).unwrap(),
            DecisionAdmissionBackend::Metal
        );
        assert_eq!(
            resolve_decision_backend(None, None, false, false, None, req).unwrap(),
            DecisionAdmissionBackend::Cpu
        );
    }
}

fn sensenova_cuda_kv_and_recurrent(
    shape: &crate::family::step::loop_shape::LoopShape,
    plan: &sensenova::LoopPlan,
    ctx: u64,
    kv_pair: KvPlanePair,
) -> Result<(u64, u64), EngError> {
    let delta_slots = plan.recurrent.iter().filter(|&&is_rec| is_rec).count() as u64;
    let attend_slots = plan.recurrent.iter().filter(|&&is_rec| !is_rec).count() as u64;
    let row = KvRowShape {
        heads_kv: shape.heads_kv as u64,
        head_dim: shape.head_dim as u64,
    };
    let per_slot_per_pos = kv_pair.layer_position_bytes(row)?;
    let kv_bytes = attend_slots
        .saturating_mul(per_slot_per_pos)
        .saturating_mul(ctx);
    let rec_per_slot = (shape.delta_value_heads * shape.delta_key_dim * shape.delta_value_dim
        + shape.conv_dim() * shape.conv_kernel.saturating_sub(1)) as u64
        * 4;
    Ok((kv_bytes, delta_slots.saturating_mul(rec_per_slot)))
}

fn sensenova_cuda_from_loop(
    engine: &EngineConfig,
    loop_weights: &sensenova::weights::LoopWeights,
    weight_bytes: u64,
    expansion: u64,
    embed_keep: u64,
    files: ResolvedFileSet,
) -> Result<RuntimeMemoryDemand, String> {
    let shape = loop_weights.shape();
    let plan = loop_weights.plan();
    // No device has been selected, so no receipt's backend class can be established here: the
    // automatic default is F16 and only an explicit operator form reserves compact planes.
    let default_q8 = false;
    let kv_pair =
        step_kv_plane_pair_with_default(shape.heads_q, shape.heads_kv, shape.head_dim, default_q8)
            .map_err(|e| map_eng_err(engine, e))?;
    let ctx =
        u64::from(engine.context_limit.unwrap_or(INITIAL_CELLS as u32)).min(shape.context as u64);
    let (dense_kv, recurrent_bytes) = sensenova_cuda_kv_and_recurrent(shape, plan, ctx, kv_pair)
        .map_err(|e| map_eng_err(engine, e))?;
    let delta_slots = plan.recurrent.iter().filter(|&&r| r).count();
    let attend_slots = plan.recurrent.len().saturating_sub(delta_slots);
    let rope = loop_weights.rope();
    let dormant_q8 = kv_pair == KvPlanePair::INT8_G32;
    let (_, kv_bytes, dormant_host_pinned, dormant_host_park) = resolve_dormant_kv_bytes(
        engine,
        dormant_q8,
        DormantReserveSpec {
            family: sensenova::ARCHITECTURE,
            counts: [delta_slots, 0, 0, attend_slots],
            heads: [shape.heads_q, shape.heads_kv, shape.head_dim],
            kv_pair,
            rope: (
                rope.dims,
                rope.sections,
                rope.freq_base,
                rope.factor,
                rope.original_context,
            ),
            target_kv: ctx as usize,
            sessions: 1,
            exact_sessions: false,
            piece_rows: 256,
            sliding: false,
            has_sinks: false,
        },
        dense_kv,
    )?;
    let host_persistent = dormant_host_park.saturating_add(dormant_host_pinned);

    Ok(RuntimeMemoryDemand {
        family: engine.family.clone(),
        referenced_files: files.unique_files.clone(),
        unique_file_bytes: files.unique_bytes,
        deduplicated_links: files.deduplicated_links,
        weights_device_bytes: weight_bytes,
        expansion_and_repack_bytes: expansion,
        inference_state_bytes: kv_bytes.saturating_add(recurrent_bytes),
        workspace_and_peak_bytes: DEVICE.spare_min,
        persistent_and_staging_bytes: DEVICE.load_unplanned.saturating_add(embed_keep),
        host_pinned_and_staging_bytes: host_persistent
            .saturating_add(files.unique_bytes.min(DEVICE.part_charge)),
        host_persistent_bytes: host_persistent,
        headroom_bytes: DEVICE.load_headroom,
    })
}

fn plan_mellum_demand(engine: &EngineConfig) -> Result<RuntimeMemoryDemand, String> {
    if !cfg!(all(
        feature = "native-metal",
        target_os = "macos",
        target_arch = "aarch64"
    )) {
        return Err(refuse_plan(
            engine,
            "mellum2_1 requires Apple Silicon native-metal",
        ));
    }
    let candidates =
        gguf_select::candidates(&engine.model_dir).map_err(|e| map_eng_err(engine, e))?;
    let selected = candidates
        .1
        .first()
        .ok_or_else(|| refuse_plan(engine, "no GGUF checkpoint resolved for mellum2_1"))?;
    let (weights, files) = resolve_single_or_split_gguf(&selected.path, default_gguf_limits())
        .map_err(|e| map_eng_err(engine, e))?;
    require_nonempty_files(engine, &files)?;
    let (device_bytes, expansion) = sum_non_expert_gguf_bytes(weights.header());
    Ok(RuntimeMemoryDemand {
        family: engine.family.clone(),
        referenced_files: files.unique_files.clone(),
        unique_file_bytes: files.unique_bytes,
        deduplicated_links: files.deduplicated_links,
        weights_device_bytes: device_bytes,
        expansion_and_repack_bytes: expansion,
        inference_state_bytes: 0,
        workspace_and_peak_bytes: DEVICE.spare_min,
        persistent_and_staging_bytes: DEVICE.load_unplanned,
        host_pinned_and_staging_bytes: files.unique_bytes.min(DEVICE.part_charge),
        host_persistent_bytes: 0,
        headroom_bytes: DEVICE.load_headroom,
    })
}

fn plan_vulkan_dense_demand(engine: &EngineConfig) -> Result<RuntimeMemoryDemand, String> {
    if !cfg!(feature = "native-vulkan") {
        return Err(refuse_plan(
            engine,
            "vulkan_dense requires --features native-vulkan",
        ));
    }
    let candidates =
        gguf_select::candidates(&engine.model_dir).map_err(|e| map_eng_err(engine, e))?;
    let selected = candidates
        .1
        .first()
        .ok_or_else(|| refuse_plan(engine, "no GGUF checkpoint resolved for vulkan_dense"))?;
    let (weights, files) = resolve_single_or_split_gguf(&selected.path, default_gguf_limits())
        .map_err(|e| map_eng_err(engine, e))?;
    require_nonempty_files(engine, &files)?;
    let (device_bytes, expansion) = sum_non_expert_gguf_bytes(weights.header());
    Ok(RuntimeMemoryDemand {
        family: engine.family.clone(),
        referenced_files: files.unique_files.clone(),
        unique_file_bytes: files.unique_bytes,
        deduplicated_links: files.deduplicated_links,
        weights_device_bytes: device_bytes,
        expansion_and_repack_bytes: expansion,
        inference_state_bytes: 0,
        workspace_and_peak_bytes: DEVICE.spare_min,
        persistent_and_staging_bytes: DEVICE.load_unplanned,
        host_pinned_and_staging_bytes: files.unique_bytes.min(DEVICE.part_charge),
        host_persistent_bytes: 0,
        headroom_bytes: DEVICE.load_headroom,
    })
}

fn plan_muse_glimmer_demand(engine: &EngineConfig) -> Result<RuntimeMemoryDemand, String> {
    #[cfg(not(any(
        test,
        all(feature = "native-cuda", target_os = "linux"),
        all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
    )))]
    {
        Err(refuse_plan(
            engine,
            "Muse Glimmer GGUF requires --features native-cuda on Linux or --features native-metal on Apple Silicon",
        ))
    }
    #[cfg(any(
        test,
        all(feature = "native-cuda", target_os = "linux"),
        all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
    ))]
    {
        #[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
        muse_glimmer::metal_serve::check_muse_metal_backend(engine.context_limit)
            .map_err(|e| map_eng_err(engine, e))?;
        let candidates = gguf_select::of_architecture(&engine.model_dir, muse_glimmer::ARCH)
            .map_err(|e| map_eng_err(engine, e))?;
        let selected = candidates
            .first()
            .ok_or_else(|| refuse_plan(engine, "no valid Muse Glimmer GGUF checkpoint resolved"))?;
        // Matches start_muse_glimmer in server/run.rs.
        let limits = crate::weights::GgufLimits {
            max_header_bytes: 128 << 20,
            max_tensor_bytes: 8 << 30,
        };
        let (weights, files) = resolve_single_or_split_gguf_any_type(&selected.path, limits)
            .map_err(|e| map_eng_err(engine, e))?;
        require_nonempty_files(engine, &files)?;
        let spec = muse_glimmer::recipe::MuseGlimmerGgufSpec::from_weights(&weights)
            .map_err(|e| map_eng_err(engine, e))?;
        let header = weights.header();
        let (weights_device_bytes, expansion_bytes) = sum_non_expert_gguf_bytes(header);
        let inference_state_bytes = muse_glimmer_kv_bytes(engine, &spec)?;
        let keep_free = embed_table_keep_free_bytes(header);
        Ok(RuntimeMemoryDemand {
            family: engine.family.clone(),
            referenced_files: files.unique_files,
            unique_file_bytes: files.unique_bytes,
            deduplicated_links: files.deduplicated_links,
            weights_device_bytes,
            expansion_and_repack_bytes: expansion_bytes,
            inference_state_bytes,
            workspace_and_peak_bytes: DEVICE.spare_min,
            persistent_and_staging_bytes: keep_free.saturating_add(DEVICE.load_unplanned),
            host_pinned_and_staging_bytes: files.unique_bytes.min(DEVICE.part_charge),
            host_persistent_bytes: 0,
            headroom_bytes: DEVICE.load_headroom,
        })
    }
}

#[cfg(any(
    test,
    all(feature = "native-cuda", target_os = "linux"),
    all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
))]
fn muse_glimmer_kv_bytes(
    engine: &EngineConfig,
    spec: &muse_glimmer::recipe::MuseGlimmerGgufSpec,
) -> Result<u64, String> {
    let is_metal = cfg!(all(
        feature = "native-metal",
        target_os = "macos",
        target_arch = "aarch64"
    ));
    let full_pair = if is_metal {
        KvPlanePair::F16
    } else {
        step_kv_plane_pair_with_default(spec.heads_q, spec.heads_kv, spec.head_dim, false)
            .map_err(|e| map_eng_err(engine, e))?
    };
    muse_glimmer_kv_bytes_for_pair(engine, spec, full_pair, is_metal)
}

#[cfg(any(
    test,
    all(feature = "native-cuda", target_os = "linux"),
    all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
))]
fn muse_glimmer_kv_bytes_for_pair(
    engine: &EngineConfig,
    spec: &muse_glimmer::recipe::MuseGlimmerGgufSpec,
    full_pair: crate::family::kv_format::KvPlanePair,
    cap_metal: bool,
) -> Result<u64, String> {
    const PIECE_ROWS: u64 = 512;
    let swa_layers = spec.is_swa.iter().filter(|&&swa| swa).count() as u64;
    let full_layers = (spec.block_count as u64).saturating_sub(swa_layers);
    let row = KvRowShape {
        heads_kv: spec.heads_kv as u64,
        head_dim: spec.head_dim as u64,
    };
    let full_per_pos = full_pair
        .layer_position_bytes(row)
        .map_err(|e| map_eng_err(engine, e))?;
    let swa_per_pos = KvFormat::F16
        .layer_position_bytes(row)
        .map_err(|e| map_eng_err(engine, e))?;
    // Matches start_muse_glimmer default (`spec.context.min(DEFAULT_CONTEXT_LIMIT)`)
    // and caps Apple Silicon native-metal at MAX_CONTEXT_LIMIT.
    let ctx_cap = if cap_metal {
        (spec.context as u64).min(u64::from(muse_glimmer::metal_serve::MAX_CONTEXT_LIMIT))
    } else {
        spec.context as u64
    };
    let default_ctx = u64::from(muse_glimmer::metal_serve::DEFAULT_CONTEXT_LIMIT);
    let target_ctx = match engine.context_limit {
        Some(limit) => u64::from(limit).min(ctx_cap),
        None => ctx_cap.min(default_ctx),
    };
    let swa_slots = (spec.sliding_window as u64).saturating_add(PIECE_ROWS);
    let swa_bytes = swa_layers
        .saturating_mul(swa_slots)
        .saturating_mul(swa_per_pos);
    let full_bytes = full_layers
        .saturating_mul(target_ctx)
        .saturating_mul(full_per_pos);
    Ok(swa_bytes.saturating_add(full_bytes))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::weights::GgufType;

    fn test_engine(id: &str, family: &str, model_dir: PathBuf) -> EngineConfig {
        EngineConfig {
            id: id.to_string(),
            model_dir,
            tokenizer_dir: PathBuf::from("/tmp/tok"),
            family: family.to_string(),
            backend: None,
            model: Some(id.to_string()),
            context_limit: Some(4096),
            fake: None,
            flash_next: None,
            qwen36: None,
            nemotron: None,
            gemma4: None,
            think_replay: None,
            notice_toolwrap: None,
            spell_check: None,
            spell_check_terms: None,
            prefix_reuse: None,
            kv_cache: None,
            slo: None,
        }
    }

    fn write_minimal_sensenova_gguf(path: &Path, payload_floats: usize) {
        let mut out = b"GGUF".to_vec();
        out.extend_from_slice(&3u32.to_le_bytes()); // v3
        out.extend_from_slice(&1u64.to_le_bytes()); // 1 tensor
        out.extend_from_slice(&2u64.to_le_bytes()); // 2 kv entries

        fn push_str(buf: &mut Vec<u8>, s: &str) {
            buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
            buf.extend_from_slice(s.as_bytes());
        }
        push_str(&mut out, "general.architecture");
        out.extend_from_slice(&8u32.to_le_bytes()); // STRING
        push_str(&mut out, "sensenova_loop");

        push_str(&mut out, "general.alignment");
        out.extend_from_slice(&4u32.to_le_bytes()); // U32
        out.extend_from_slice(&32u32.to_le_bytes());

        // Tensor: "token_embd.weight" [payload_floats] F16
        push_str(&mut out, "token_embd.weight");
        out.extend_from_slice(&1u32.to_le_bytes()); // n_dims = 1
        out.extend_from_slice(&(payload_floats as u64).to_le_bytes());
        out.extend_from_slice(&GgufType::F16.id().to_le_bytes());
        out.extend_from_slice(&0u64.to_le_bytes()); // offset 0

        while !out.len().is_multiple_of(32) {
            out.push(0);
        }
        out.resize(out.len() + payload_floats * 2, 0);
        fs::write(path, out).unwrap();
    }

    fn write_minimal_flint_gguf(
        path: &Path,
        is_swa: &[bool],
        dense_cols: usize,
        expert_cols: usize,
    ) {
        write_minimal_flint_gguf_with_heads(path, is_swa, dense_cols, expert_cols, 8);
    }

    fn write_minimal_flint_gguf_with_heads(
        path: &Path,
        is_swa: &[bool],
        dense_cols: usize,
        expert_cols: usize,
        heads_q: u32,
    ) {
        let mut out = b"GGUF".to_vec();
        let n_tensors = 2u64 + is_swa.len() as u64;
        out.extend_from_slice(&3u32.to_le_bytes()); // v3
        out.extend_from_slice(&n_tensors.to_le_bytes());
        let kv_count_at = out.len();
        out.extend_from_slice(&0u64.to_le_bytes());
        let mut kv_count = 0u64;

        let push_str = |buf: &mut Vec<u8>, s: &str| {
            buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
            buf.extend_from_slice(s.as_bytes());
        };
        let push_kv_str = |buf: &mut Vec<u8>, cnt: &mut u64, k: &str, v: &str| {
            push_str(buf, k);
            buf.extend_from_slice(&8u32.to_le_bytes());
            push_str(buf, v);
            *cnt += 1;
        };
        let push_kv_u32 = |buf: &mut Vec<u8>, cnt: &mut u64, k: &str, v: u32| {
            push_str(buf, k);
            buf.extend_from_slice(&4u32.to_le_bytes());
            buf.extend_from_slice(&v.to_le_bytes());
            *cnt += 1;
        };
        let push_kv_f32 = |buf: &mut Vec<u8>, cnt: &mut u64, k: &str, v: f32| {
            push_str(buf, k);
            buf.extend_from_slice(&6u32.to_le_bytes());
            buf.extend_from_slice(&v.to_le_bytes());
            *cnt += 1;
        };
        let push_kv_bools = |buf: &mut Vec<u8>, cnt: &mut u64, k: &str, flags: &[bool]| {
            push_str(buf, k);
            buf.extend_from_slice(&9u32.to_le_bytes());
            buf.extend_from_slice(&7u32.to_le_bytes());
            buf.extend_from_slice(&(flags.len() as u64).to_le_bytes());
            for &f in flags {
                buf.push(u8::from(f));
            }
            *cnt += 1;
        };

        push_kv_str(&mut out, &mut kv_count, "general.architecture", "flint");
        push_kv_u32(&mut out, &mut kv_count, "general.alignment", 32);
        push_kv_u32(
            &mut out,
            &mut kv_count,
            "flint.block_count",
            is_swa.len() as u32,
        );
        push_kv_u32(&mut out, &mut kv_count, "flint.embedding_length", 256);
        push_kv_u32(
            &mut out,
            &mut kv_count,
            "flint.attention.head_count",
            heads_q,
        );
        push_kv_u32(&mut out, &mut kv_count, "flint.attention.head_count_kv", 4);
        push_kv_u32(&mut out, &mut kv_count, "flint.attention.key_length", 128);
        push_kv_u32(&mut out, &mut kv_count, "flint.attention.value_length", 128);
        push_kv_f32(
            &mut out,
            &mut kv_count,
            "flint.attention.layer_norm_rms_epsilon",
            1e-6,
        );
        push_kv_u32(
            &mut out,
            &mut kv_count,
            "flint.attention.sliding_window",
            512,
        );
        push_kv_u32(&mut out, &mut kv_count, "flint.context_length", 32_768);
        push_kv_u32(&mut out, &mut kv_count, "flint.expert_count", 4);
        push_kv_u32(&mut out, &mut kv_count, "flint.expert_used_count", 1);
        push_kv_u32(
            &mut out,
            &mut kv_count,
            "flint.expert_feed_forward_length",
            256,
        );
        push_kv_u32(
            &mut out,
            &mut kv_count,
            "flint.expert_shared_feed_forward_length",
            256,
        );
        push_kv_bools(
            &mut out,
            &mut kv_count,
            "flint.attention.sliding_window_pattern",
            is_swa,
        );
        push_kv_bools(
            &mut out,
            &mut kv_count,
            "flint.attention.rope_pattern",
            is_swa,
        );
        push_str(&mut out, "tokenizer.ggml.tokens");
        out.extend_from_slice(&9u32.to_le_bytes());
        out.extend_from_slice(&8u32.to_le_bytes());
        out.extend_from_slice(&2u64.to_le_bytes());
        push_str(&mut out, "a");
        push_str(&mut out, "b");
        kv_count += 1;
        out[kv_count_at..kv_count_at + 8].copy_from_slice(&kv_count.to_le_bytes());

        let mut off = 0u64;
        // Tensor 0: blk.0.attn_q.weight [dense_cols, 1] F16 -> promoted to Q8_0 (34 bytes per 32)
        push_str(&mut out, "blk.0.attn_q.weight");
        out.extend_from_slice(&2u32.to_le_bytes());
        out.extend_from_slice(&(dense_cols as u64).to_le_bytes());
        out.extend_from_slice(&1u64.to_le_bytes());
        out.extend_from_slice(&GgufType::F16.id().to_le_bytes());
        out.extend_from_slice(&off.to_le_bytes());
        off = off
            .saturating_add((dense_cols * 2) as u64)
            .next_multiple_of(32);

        // Tensor 1: blk.0.ffn_gate_exps.weight [expert_cols, 1, 1] Q4_K (144 B per 256)
        push_str(&mut out, "blk.0.ffn_gate_exps.weight");
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(expert_cols as u64).to_le_bytes());
        out.extend_from_slice(&1u64.to_le_bytes());
        out.extend_from_slice(&1u64.to_le_bytes());
        out.extend_from_slice(&GgufType::Q4K.id().to_le_bytes());
        out.extend_from_slice(&off.to_le_bytes());
        off = off
            .saturating_add(((expert_cols / 256) * 144) as u64)
            .next_multiple_of(32);

        // Tensors 2..: required shared expert tensor per routed layer
        for i in 0..is_swa.len() {
            push_str(&mut out, &format!("blk.{i}.ffn_gate_shexp.weight"));
            out.extend_from_slice(&2u32.to_le_bytes());
            out.extend_from_slice(&32u64.to_le_bytes());
            out.extend_from_slice(&1u64.to_le_bytes());
            out.extend_from_slice(&GgufType::F16.id().to_le_bytes());
            out.extend_from_slice(&off.to_le_bytes());
            off = off.saturating_add(64).next_multiple_of(32);
        }

        while !out.len().is_multiple_of(32) {
            out.push(0);
        }
        let header_len = out.len() as u64;
        fs::write(path, &out).unwrap();
        let file = fs::OpenOptions::new().write(true).open(path).unwrap();
        file.set_len(header_len + off).unwrap();
    }

    fn write_sparse_q36_gguf(path: &Path) {
        let inventory = gguf_model::Inventory::for_spec(&QWEN3_6_35B_A3B).unwrap();
        let mut out = b"GGUF".to_vec();
        let tensors = inventory.tensors();
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&5u64.to_le_bytes());

        let push_str = |buf: &mut Vec<u8>, s: &str| {
            buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
            buf.extend_from_slice(s.as_bytes());
        };
        let push_u32 = |buf: &mut Vec<u8>, k: &str, v: u32| {
            push_str(buf, k);
            buf.extend_from_slice(&4u32.to_le_bytes());
            buf.extend_from_slice(&v.to_le_bytes());
        };
        push_str(&mut out, "general.architecture");
        out.extend_from_slice(&8u32.to_le_bytes());
        push_str(&mut out, "qwen35moe");
        push_u32(&mut out, "qwen35moe.block_count", QWEN3_6_35B_A3B.layers);
        push_u32(
            &mut out,
            "qwen35moe.embedding_length",
            QWEN3_6_35B_A3B.hidden,
        );
        push_u32(&mut out, "qwen35moe.expert_count", QWEN3_6_35B_A3B.experts);
        push_u32(
            &mut out,
            "qwen35moe.expert_used_count",
            QWEN3_6_35B_A3B.top_k,
        );

        let mut off = 0u64;
        for item in tensors {
            let ty = match item.path() {
                gguf_model::TensorPath::DeviceF32 => GgufType::F32,
                gguf_model::TensorPath::DeviceTiled => {
                    if is_routed_expert_stack_name(&item.name) {
                        GgufType::Q4K
                    } else {
                        GgufType::Q80
                    }
                }
            };
            push_str(&mut out, &item.name);
            out.extend_from_slice(&(item.dims.len() as u32).to_le_bytes());
            for &d in &item.dims {
                out.extend_from_slice(&d.to_le_bytes());
            }
            out.extend_from_slice(&ty.id().to_le_bytes());
            out.extend_from_slice(&off.to_le_bytes());
            let elems: u64 = item.dims.iter().product();
            let bytes = elems / ty.block_elems() * ty.block_bytes();
            off = off.saturating_add(bytes).next_multiple_of(32);
        }
        while !out.len().is_multiple_of(32) {
            out.push(0);
        }
        let header_len = out.len() as u64;
        fs::write(path, &out).unwrap();
        let file = fs::OpenOptions::new().write(true).open(path).unwrap();
        file.set_len(header_len + off).unwrap();
    }

    fn write_sparse_raon1_gguf(path: &Path) {
        let spec = raon1::raon_1_mini_preview();
        let expected = spec.inventory();
        let mut out = b"GGUF".to_vec();
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(expected.len() as u64).to_le_bytes());
        let kv_count_at = out.len();
        out.extend_from_slice(&0u64.to_le_bytes());
        let mut kv_count = 0u64;

        let push_str = |buf: &mut Vec<u8>, s: &str| {
            buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
            buf.extend_from_slice(s.as_bytes());
        };
        let push_u32 = |buf: &mut Vec<u8>, cnt: &mut u64, k: &str, v: u64| {
            push_str(buf, k);
            buf.extend_from_slice(&4u32.to_le_bytes());
            buf.extend_from_slice(&(v as u32).to_le_bytes());
            *cnt += 1;
        };
        let push_f32 = |buf: &mut Vec<u8>, cnt: &mut u64, k: &str, v: f32| {
            push_str(buf, k);
            buf.extend_from_slice(&6u32.to_le_bytes());
            buf.extend_from_slice(&v.to_le_bytes());
            *cnt += 1;
        };
        push_str(&mut out, "general.architecture");
        out.extend_from_slice(&8u32.to_le_bytes());
        push_str(&mut out, "raon1");
        kv_count += 1;
        for (k, v) in [
            ("raon1.block_count", spec.layers as u64),
            ("raon1.embedding_length", spec.hidden),
            ("raon1.vocab_size", spec.vocab),
            ("raon1.attention.head_count", spec.heads),
            ("raon1.attention.q_lora_rank", spec.q_lora),
            ("raon1.attention.kv_lora_rank", spec.kv_latent),
            ("raon1.attention.key_length", spec.kv_a_width),
            ("raon1.attention.key_length_mla", spec.key_mla),
            ("raon1.attention.value_length", spec.kv_latent),
            ("raon1.attention.value_length_mla", spec.v_head),
            ("raon1.kda.head_dim", spec.head_dim),
            ("raon1.ssm.conv_kernel", spec.conv_kernel),
            ("raon1.ssm.time_step_rank", spec.time_step_rank),
            ("raon1.expert_count", spec.experts),
            ("raon1.expert_used_count", spec.experts_used),
            ("raon1.expert_shared_count", 1),
            ("raon1.expert_feed_forward_length", spec.moe_inter),
            ("raon1.feed_forward_length", spec.dense_inter),
            ("raon1.leading_dense_block_count", spec.leading_dense as u64),
            ("raon1.hyper_connection.count", spec.streams),
            ("raon1.expert_gating_func", 2),
            (
                "raon1.rope.dimension_count",
                spec.kv_a_width - spec.kv_latent,
            ),
        ] {
            push_u32(&mut out, &mut kv_count, k, v);
        }
        for (k, v) in [
            ("raon1.expert_weights_scale", 1.0f32),
            ("raon1.attention.layer_norm_rms_epsilon", 1e-6),
            ("raon1.attention.latent_norm_rms_epsilon", 1e-6),
            ("raon1.hyper_connection.epsilon", 1e-6),
            ("raon1.hyper_connection.magnitude", 1.0),
            ("raon1.activation.situ_beta", 1.0),
            ("raon1.activation.situ_linear_beta", 0.5),
            ("raon1.kda.gate_lower_bound", -5.0),
        ] {
            push_f32(&mut out, &mut kv_count, k, v);
        }
        push_str(&mut out, "raon1.expert_weights_norm");
        out.extend_from_slice(&7u32.to_le_bytes()); // BOOL
        out.push(1);
        kv_count += 1;
        out[kv_count_at..kv_count_at + 8].copy_from_slice(&kv_count.to_le_bytes());

        let mut off = 0u64;
        for item in &expected {
            push_str(&mut out, &item.name);
            out.extend_from_slice(&(item.dims.len() as u32).to_le_bytes());
            for &d in &item.dims {
                out.extend_from_slice(&d.to_le_bytes());
            }
            out.extend_from_slice(&item.ty.id().to_le_bytes());
            out.extend_from_slice(&off.to_le_bytes());
            let elems: u64 = item.dims.iter().product();
            let bytes = elems / item.ty.block_elems() * item.ty.block_bytes();
            off = off.saturating_add(bytes).next_multiple_of(32);
        }
        while !out.len().is_multiple_of(32) {
            out.push(0);
        }
        let header_len = out.len() as u64;
        fs::write(path, &out).unwrap();
        let file = fs::OpenOptions::new().write(true).open(path).unwrap();
        file.set_len(header_len + off).unwrap();
    }

    #[test]
    fn fails_closed_on_missing_corrupt_and_unsupported_checkpoints() {
        let dir = tempfile::tempdir().unwrap();
        let bad_gguf = dir.path().join("bad.gguf");
        fs::write(&bad_gguf, vec![0u8; 4 * 1024 * 1024]).unwrap();

        let bolt = test_engine("bolt", "gemma4", dir.path().to_path_buf());
        let err = plan_runtime_memory_demand(&bolt).expect_err("zero-filled gguf must fail");
        assert!(err.starts_with("memory_plan: "), "{err}");

        let minicpm = test_engine("minicpm", "minicpm5", dir.path().to_path_buf());
        let err = plan_runtime_memory_demand(&minicpm)
            .expect_err("zero-filled minicpm5 gguf must fail closed");
        assert!(err.starts_with("memory_plan: "), "{err}");

        let q36_exl3_dir = tempfile::tempdir().unwrap();
        fs::write(
            q36_exl3_dir.path().join("model.safetensors.index.json"),
            br#"{"weight_map":{"a":"m.safetensors"}}"#,
        )
        .unwrap();
        let q36 = test_engine("q36", "qwen3_6_35b_a3b", q36_exl3_dir.path().to_path_buf());
        let err = plan_runtime_memory_demand(&q36)
            .expect_err("retired/non-gguf format on CUDA must fail closed");
        assert!(err.starts_with("memory_plan: "), "{err}");

        let missing = test_engine("raon", "raon1", dir.path().join("does-not-exist"));
        assert!(plan_runtime_memory_demand(&missing).is_err());
    }

    #[test]
    fn sensenova_gguf_resolves_ignores_unrelated_bins_and_accounts_expansion_and_headroom() {
        let dir = tempfile::tempdir().unwrap();
        let gguf = dir.path().join("model.gguf");
        // 16384 F16 elems = 32768 bytes (< SMALL_VECTOR_BYTES 1 MiB) -> expands 2x to F32 in CPU RAM.
        write_minimal_sensenova_gguf(&gguf, 16_384);
        // Unrelated files in the same directory are excluded.
        fs::write(
            dir.path().join("extraneous.bin"),
            vec![1u8; 16 * 1024 * 1024],
        )
        .unwrap();

        let engine = test_engine("sense", "sensenova", dir.path().to_path_buf());
        let demand = plan_runtime_memory_demand_with_sensenova(&engine, false)
            .expect("valid CPU-mode gguf resolves");
        assert_eq!(demand.referenced_files.len(), 1);
        assert_eq!(demand.unique_file_bytes, fs::metadata(&gguf).unwrap().len());
        // Host CPU mode (`FIFI_SENSENOVA_CUDA != 1`) consumes zero GPU VRAM and tracks RAM demand.
        assert_eq!(demand.weights_device_bytes, 0);
        assert_eq!(demand.total_device_bytes(), 0);
        assert_eq!(demand.required_mib(), 0);
        assert!(demand.host_persistent_bytes > 32_768);

        // Tight host RAM refuses CPU-mode SenseNova cleanly.
        let tight = plan_sensenova_demand_with(
            &engine,
            false,
            PhysicalAdmissionBudget {
                host_available_bytes: Some(1024),
                ..Default::default()
            },
        )
        .expect_err("tight host RAM must refuse CPU-mode SenseNova");
        assert!(tight.starts_with("memory_plan: "), "{tight}");

        // Corrupt GGUF fails closed even when CUDA KV sizing is enabled.
        let bad_dir = tempfile::tempdir().unwrap();
        fs::write(bad_dir.path().join("bad.gguf"), vec![0u8; 4096]).unwrap();
        let bad_sense = test_engine("sense-bad", "sensenova", bad_dir.path().to_path_buf());
        assert!(plan_runtime_memory_demand_with_sensenova(&bad_sense, true).is_err());
    }

    fn plan_runtime_memory_demand_with_sensenova(
        engine: &EngineConfig,
        cuda_enabled: bool,
    ) -> Result<RuntimeMemoryDemand, String> {
        plan_sensenova_demand_with(engine, cuda_enabled, PhysicalAdmissionBudget::default())
    }

    #[test]
    fn flint_gguf_sizes_swa_full_kv_and_routed_weights() {
        let dir = tempfile::tempdir().unwrap();
        let gguf = dir.path().join("flint.gguf");
        // 4 layers: 3 sliding-window + 1 full attention.
        write_minimal_flint_gguf(&gguf, &[true, true, true, false], 256, 2048);

        let engine = test_engine("flint", "flint", dir.path().to_path_buf());
        let demand = plan_runtime_memory_demand(&engine).expect("flint gguf resolves");
        assert_eq!(demand.referenced_files.len(), 1);
        assert_eq!(
            demand.headroom_bytes,
            DEVICE.load_headroom.max(DEVICE.flint_headroom)
        );
        // 1 full layer at ctx 4096 + 3 SWA layers at (512 + 1024), 4 kv heads * 128 * 2 * 2 = 2048 B/pos.
        let expected_kv = (3 * (512 + u64::from(DEFAULT_CHUNK_ROWS)) + 4096) * 2048;
        assert_eq!(demand.inference_state_bytes, expected_kv);
        assert_eq!(demand.workspace_and_peak_bytes, DEVICE.spare_min);
    }

    #[test]
    fn forced_eviction_requires_full_start_before_any_rebalance() {
        use RoutedWeightRole::{NonRouted, RoutedNonSpillable, RoutedSpillable};
        for entries in [
            vec![(RoutedSpillable, 1_000)],
            vec![
                (NonRouted, 100),
                (RoutedNonSpillable, 100),
                (RoutedSpillable, 800),
            ],
        ] {
            let summary = RoutedWeightSummary::from_entries(entries).unwrap();
            let plan = |free, target| {
                let budget = PhysicalAdmissionBudget {
                    free_device_bytes: Some(free),
                    outstanding_device_reservations_bytes: 20,
                    ..Default::default()
                };
                plan_spill_for_budget("test", &summary, 30, budget, Some(true), target)
            };
            for target in [None, Some(0)] {
                assert_eq!(plan(1_050, target).unwrap(), (1_000, 0));
                assert!(matches!(plan(1_049, target), Err(EngError::MemoryPlan(_))));
            }
            for target in [1, 1_001] {
                let err = plan(1_050, Some(target)).unwrap_err();
                assert!(matches!(err, EngError::MemoryPlan(ref msg)
                    if msg.contains("FIFI_MOE_EVICT") && msg.contains("FIFI_HOST_EXPERT_BYTES")));
            }
        }
    }

    #[test]
    fn forced_eviction_respects_unified_memory_ceiling() {
        let summary =
            RoutedWeightSummary::from_entries([(RoutedWeightRole::RoutedSpillable, 1_000)])
                .unwrap();
        let plan = |ceiling, target| {
            let budget = PhysicalAdmissionBudget {
                topology: PlacementTopology::Unified {
                    working_set_ceiling_bytes: Some(ceiling),
                },
                ..Default::default()
            };
            plan_spill_for_budget("test", &summary, 0, budget, Some(true), target)
        };
        assert!(matches!(plan(999, None), Err(EngError::MemoryPlan(_))));
        assert_eq!(plan(1_000, None).unwrap(), (1_000, 0));
        assert!(matches!(plan(1_000, Some(1)), Err(EngError::MemoryPlan(_))));
    }

    #[test]
    fn automatic_and_disabled_eviction_keep_whole_stack_mapping() {
        let summary =
            RoutedWeightSummary::from_entries([(RoutedWeightRole::RoutedSpillable, 500); 2])
                .unwrap();
        for enable_override in [None, Some(false)] {
            let plan = |free, target| {
                let budget = PhysicalAdmissionBudget {
                    free_device_bytes: Some(free),
                    ..Default::default()
                };
                plan_spill_for_budget("test", &summary, 0, budget, enable_override, target)
            };
            assert_eq!(plan(1_000, None).unwrap(), (1_000, 0));
            assert_eq!(plan(999, None).unwrap(), (500, 500));
            assert_eq!(plan(1_000, Some(1)).unwrap(), (500, 500));
            assert!(matches!(plan(999, Some(0)), Err(EngError::MemoryPlan(_))));
        }
    }

    #[test]
    fn minicpm5_parts_size_kv_and_exclude_host_embedding() {
        let dir = tempfile::tempdir().unwrap();
        let gguf = dir.path().join("mini.gguf");
        write_minimal_sensenova_gguf(&gguf, 16_384);
        let weights =
            crate::weights::GgufWeights::open_any_type(&gguf, default_gguf_limits(), None).unwrap();
        let files = resolve_referenced_files(&[gguf]).unwrap();
        let engine = test_engine("mini", "minicpm5", dir.path().to_path_buf());
        let demand = plan_minicpm5_from_parts(
            &engine,
            weights.header(),
            minicpm5::MINICPM5_15B_A2B5,
            files,
        )
        .unwrap();
        // Only token_embd.weight was present, which stays on host FileEmbedding -> 0 device weight bytes!
        assert_eq!(demand.weights_device_bytes, 0);
        // 28 * 2 * 128 * 4 = 28672 B/pos * 4096 context
        assert_eq!(demand.inference_state_bytes, 28_672u64 * 4096);
        assert_eq!(demand.workspace_and_peak_bytes, DEVICE.spare_min);
        assert_eq!(demand.headroom_bytes, 2 * DEVICE.load_headroom);
        // Unified pool rollup avoids double-counting host staging on unified systems.
        assert!(
            demand.unified_aggregate_bytes()
                < demand.total_device_bytes() + demand.total_host_bytes()
        );
    }

    #[test]
    fn sensenova_cuda_kv_geometry_sizes_q8_and_recurrent_state() {
        let shape = crate::family::step::loop_shape::LoopShape {
            hidden: 4096,
            feed_forward: 12288,
            heads_q: 16,
            heads_kv: 4,
            head_dim: 256,
            delta_key_heads: 16,
            delta_key_dim: 128,
            delta_value_heads: 32,
            delta_value_dim: 128,
            conv_kernel: 4,
            vocab: 248_320,
            context: 131_072,
            eps: 1e-6,
        };
        // 42 DeltaNet + 14 full-attention trunk visits.
        let mut recurrent = vec![true; 56];
        for i in (3..56).step_by(4) {
            recurrent[i] = false;
        }
        let attend_slots = recurrent.iter().filter(|&&r| !r).count() as u64;
        let delta_slots = recurrent.iter().filter(|&&r| r).count() as u64;
        let plan = sensenova::LoopPlan {
            loop_start: 8,
            loop_end: 20,
            loop_count: 3,
            mhc_start: 0,
            mhc_end: 32,
            mhc_iterations: 4,
            mhc_pre_scale: 1.0,
            mhc_fixed_identity: false,
            recurrent,
        };
        let (kv_q8, rec_q8) =
            sensenova_cuda_kv_and_recurrent(&shape, &plan, 4096, KvPlanePair::INT8_G32).unwrap();
        let (kv_f16, rec_f16) =
            sensenova_cuda_kv_and_recurrent(&shape, &plan, 4096, KvPlanePair::F16).unwrap();
        assert_eq!(rec_q8, rec_f16);
        assert!(rec_q8 > 0 && delta_slots > 0);
        // Q8 Int8G32 per plane: 4*256 + 4*(256/32)*2 = 1088 B -> 2176 B/slot/pos.
        assert_eq!(kv_q8, attend_slots * 2176 * 4096);
        // F16 per plane: 4*256*2 = 2048 B -> 4096 B/slot/pos.
        assert_eq!(kv_f16, attend_slots * 4096 * 4096);
        let int4_pair = crate::family::step::resolve_step_kv_plane_pair(
            shape.heads_q,
            shape.heads_kv,
            shape.head_dim,
            Some("int4_g32"),
            false,
        )
        .unwrap();
        let k8v4_pair = crate::family::step::resolve_step_kv_plane_pair(
            shape.heads_q,
            shape.heads_kv,
            shape.head_dim,
            Some("k8v4_sym"),
            false,
        )
        .unwrap();
        let int6_pair = crate::family::step::resolve_step_kv_plane_pair(
            shape.heads_q,
            shape.heads_kv,
            shape.head_dim,
            Some("int6_g32"),
            false,
        )
        .unwrap();
        let (kv_int4, rec_int4) =
            sensenova_cuda_kv_and_recurrent(&shape, &plan, 4096, int4_pair).unwrap();
        let (kv_k8v4, rec_k8v4) =
            sensenova_cuda_kv_and_recurrent(&shape, &plan, 4096, k8v4_pair).unwrap();
        let (kv_int6, rec_int6) =
            sensenova_cuda_kv_and_recurrent(&shape, &plan, 4096, int6_pair).unwrap();
        assert_eq!(rec_int4, rec_f16);
        assert_eq!(rec_k8v4, rec_f16);
        assert_eq!(rec_int6, rec_f16);
        assert_eq!(kv_int4, attend_slots * 1152 * 4096);
        assert_eq!(kv_k8v4, attend_slots * 1664 * 4096);
        assert_eq!(kv_int6, attend_slots * 1664 * 4096);
        assert!(kv_int4 < kv_k8v4 && kv_k8v4 < kv_q8 && kv_q8 < kv_f16);
    }

    #[test]
    fn flash_next_pack_deduplicates_ngram_symlink_excludes_extra_files_and_cuda_refuses() {
        let dir = tempfile::tempdir().unwrap();
        fs::write(
            dir.path().join("config.json"),
            br#"{"quantization_config":{"quant_method":"exl3","version":"1.4.9"},"hidden_size":2048}"#,
        )
        .unwrap();

        let mut st_bytes = Vec::new();
        let header = br#"{"w":{"dtype":"F32","shape":[4,4],"data_offsets":[0,64]}}"#;
        st_bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
        st_bytes.extend_from_slice(header);
        st_bytes.extend_from_slice(&[0u8; 64]);
        let shard = dir.path().join("model-00001-of-00001.safetensors");
        fs::write(&shard, &st_bytes).unwrap();
        // Hard-link ngram_embedding.safetensors to shard to test inode deduplication.
        fs::hard_link(&shard, dir.path().join("ngram_embedding.safetensors")).unwrap();
        fs::write(
            dir.path().join("model.safetensors.index.json"),
            br#"{"weight_map":{"w":"model-00001-of-00001.safetensors"}}"#,
        )
        .unwrap();
        // Extra unreferenced safetensors file is excluded.
        fs::write(
            dir.path().join("unreferenced.safetensors"),
            vec![0u8; 32 * 1024 * 1024],
        )
        .unwrap();

        let engine = test_engine("flash", "qwen3_8_flash_next", dir.path().to_path_buf());
        if !cfg!(all(
            feature = "native-mlx",
            target_os = "macos",
            target_arch = "aarch64"
        )) {
            let err = plan_runtime_memory_demand(&engine)
                .expect_err("EXL3 safetensors pack on CUDA must fail closed");
            assert!(err.contains("memory_plan:"), "{err}");
        }
        let demand =
            plan_flash_next_pack_demand(&engine, 4096, QsaIndexFormat::F32).expect("pack sizes");
        assert_eq!(demand.referenced_files.len(), 1);
        assert_eq!(demand.unique_file_bytes, st_bytes.len() as u64);
        assert_eq!(demand.deduplicated_links, 1);
        assert!(demand.headroom_bytes >= DEVICE.load_headroom);
        assert!(
            demand
                .describe_breakdown()
                .contains("kv/recurrent/qsa state")
        );
    }

    #[test]
    fn flash_next_qsa_indexer_and_deltanet_state_sizing() {
        let full_cfg = br#"{
          "quantization":{"mode":"affine","bits":4,"group_size":64},
          "text_config": {
            "vocab_size": 248320,
            "hidden_size": 2048,
            "rms_norm_eps": 1e-6,
            "num_hidden_layers": 4,
            "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "rope_parameters": { "rope_theta": 1000000.0, "partial_rotary_factor": 0.25 },
            "linear_num_key_heads": 8,
            "linear_key_head_dim": 128,
            "linear_num_value_heads": 16,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "num_experts": 128,
            "num_experts_per_tok": 8,
            "moe_intermediate_size": 1024,
            "shared_expert_intermediate_size": 1024,
            "hc_count": 4,
            "hc_lowrank": 16,
            "indexer_n_heads": 8,
            "indexer_head_dim": 128,
            "indexer_compress_ratio": 4,
            "indexer_budget": 2048,
            "ngram_size": 3,
            "heads_per_ngram": 4,
            "ple_embed_dim": 128,
            "ple_conv_kernel_size": 4,
            "ple_layer_ids": [1],
            "eos_token_id": 2
          }
        }"#;
        assert!(flash_next::model_shape(full_cfg).is_ok());
        let (f32_state, ws) = flash_next_pack_state_bytes(full_cfg, 4096, QsaIndexFormat::F32);
        let (q8_state, _) = flash_next_pack_state_bytes(full_cfg, 4096, QsaIndexFormat::Int8G32);
        assert!(ws >= DEVICE.part_charge + DEVICE.spare_min);
        assert!(f32_state > q8_state);
    }

    #[test]
    fn fake_family_returns_zero_checkpoint_bytes_with_canonical_reserve() {
        let engine = test_engine("mock", "fake", PathBuf::from("/nonexistent/fake"));
        let demand = plan_runtime_memory_demand(&engine).expect("fake family resolves cleanly");
        assert_eq!(demand.weights_device_bytes, 0);
        assert_eq!(demand.headroom_bytes, DEVICE.bolt_headroom);
        assert_eq!(demand.required_mib(), DEVICE.bolt_headroom / MIB);
    }

    #[test]
    fn flint_gguf_budget_spills_routed_stacks_to_host_and_fails_unified_domain() {
        let dir = tempfile::tempdir().unwrap();
        let gguf = dir.path().join("flint.gguf");
        // 512 MiB-scale routed expert stack (262_144 * 32 * 144 / 256? No: 262_144*4 Q4K = 589_824 B).
        // Use 524_288 * 256 / 256 * 144 = 75_497_472 B (~72 MiB) routed stack so budget constraints
        // force clean whole-stack spillover vs refusal cleanly without multi-GiB test allocation.
        write_minimal_flint_gguf(&gguf, &[true, false], 256, 256 * 524_288);
        let engine = test_engine("flint", "flint", dir.path().to_path_buf());

        let unspilled = plan_runtime_memory_demand(&engine).expect("unconstrained flint resolves");
        assert_eq!(unspilled.host_persistent_bytes, 0);
        assert!(unspilled.weights_device_bytes >= 75_000_000);

        // Tight budget that fits dense/reserve/KV (~1860 MiB) but cannot hold the 72 MiB routed stack
        // triggers automatic whole-stack spillover via `plan_routed_host_spill`.
        let tight_dev = unspilled.total_device_bytes() - 10 * MIB;
        let spilled = plan_runtime_memory_demand_for_budget(
            &engine,
            PhysicalAdmissionBudget {
                free_device_bytes: Some(tight_dev),
                host_available_bytes: Some(2 * 1024 * MIB),
                ..Default::default()
            },
        )
        .expect("tight discrete budget spills routed stack to host");
        assert!(spilled.host_persistent_bytes > 0);
        assert!(spilled.total_device_bytes() <= tight_dev);

        // Unified memory shares DRAM with host and fails closed rather than claiming host spill.
        let unified_err = plan_runtime_memory_demand_for_budget(
            &engine,
            PhysicalAdmissionBudget {
                free_device_bytes: Some(tight_dev),
                host_available_bytes: Some(2 * 1024 * MIB),
                topology: PlacementTopology::Unified {
                    working_set_ceiling_bytes: None,
                },
                ..Default::default()
            },
        )
        .expect_err("unified memory cannot relieve VRAM via host spill");
        assert!(unified_err.starts_with("memory_plan: "), "{unified_err}");
    }

    #[test]
    fn q36_tiered_gguf_uses_joint_tier_budget_and_fails_closed_on_invalid_slots() {
        use crate::family::qwen::qwen36::settings::{Q36Options, TieredOptions};

        let dir = tempfile::tempdir().unwrap();
        let gguf = dir.path().join("q36.gguf");
        write_sparse_q36_gguf(&gguf);

        let mut engine = test_engine("q36", "qwen3_6_35b_a3b", dir.path().to_path_buf());
        engine.qwen36 = Some(Q36Options {
            tiered: Some(TieredOptions {
                slots: Some(SlotRequest::Fit),
                ..TieredOptions::default()
            }),
            context_limit: Some(2048),
            ..Q36Options::default()
        });

        let demand_24g = plan_runtime_memory_demand_for_budget(
            &engine,
            PhysicalAdmissionBudget {
                free_device_bytes: Some(24 * 1024 * MIB),
                ..Default::default()
            },
        )
        .expect("24 GiB Q36 tiered joint fit succeeds");
        assert!(demand_24g.total_device_bytes() <= 24 * 1024 * MIB);
        assert!(demand_24g.headroom_bytes >= DEVICE.load_headroom + DEVICE.admission_margin);

        // 16 GiB requires host cold-expert spill; tighter 10 GiB spills even more cold experts.
        let demand_16g = plan_runtime_memory_demand_for_budget(
            &engine,
            PhysicalAdmissionBudget {
                free_device_bytes: Some(16 * 1024 * MIB),
                ..Default::default()
            },
        )
        .expect("16 GiB Q36 tiered joint fit succeeds");
        assert!(demand_16g.total_device_bytes() <= 16 * 1024 * MIB);
        assert!(demand_16g.host_persistent_bytes > 0);
        assert!(demand_16g.weights_device_bytes < demand_24g.weights_device_bytes);

        let demand_10g = plan_runtime_memory_demand_for_budget(
            &engine,
            PhysicalAdmissionBudget {
                free_device_bytes: Some(10 * 1024 * MIB),
                ..Default::default()
            },
        )
        .expect("10 GiB Q36 tiered joint fit succeeds");
        assert!(demand_10g.total_device_bytes() <= 10 * 1024 * MIB);
        assert!(demand_10g.weights_device_bytes < demand_16g.weights_device_bytes);
        assert!(demand_10g.host_persistent_bytes > demand_16g.host_persistent_bytes);

        // Impossible budget refuses with memory_plan error.
        let starved = plan_runtime_memory_demand_for_budget(
            &engine,
            PhysicalAdmissionBudget {
                free_device_bytes: Some(512 * MIB),
                ..Default::default()
            },
        )
        .expect_err("512 MiB budget must refuse Q36 tiered");
        assert!(starved.starts_with("memory_plan: "), "{starved}");

        // Out-of-range explicit slots (> 256 experts) fail closed.
        engine
            .qwen36
            .as_mut()
            .unwrap()
            .tiered
            .as_mut()
            .unwrap()
            .slots = Some(SlotRequest::Exactly(257));
        let bad_slots = plan_runtime_memory_demand(&engine).expect_err("257 slots must refuse");
        assert!(bad_slots.starts_with("memory_plan: "), "{bad_slots}");
    }

    /// Plans the Q36 GGUF engine in `dir`, which holds `write_sparse_q36_gguf`'s checkpoint, naming
    /// `kv_dtype` at a 2,048 context.
    fn q36_kv_demand(dir: &Path, kv_dtype: Option<&str>) -> Result<RuntimeMemoryDemand, String> {
        use crate::family::qwen::qwen36::settings::Q36Options;

        let mut engine = test_engine("q36", "qwen3_6_35b_a3b", dir.to_path_buf());
        engine.qwen36 = Some(Q36Options {
            kv_dtype: kv_dtype.map(str::to_string),
            context_limit: Some(2048),
            ..Q36Options::default()
        });
        plan_runtime_memory_demand(&engine)
    }

    /// The KV bytes per position of a planned Q36 demand. The demand carries
    /// `delta_state + kv_per_pos * ctx`, and a form other than Q8 carries no dormant plan, so the
    /// growth reads straight off it.
    fn q36_planned_kv_bytes_per_position(demand: &RuntimeMemoryDemand) -> u64 {
        demand
            .inference_state_bytes
            .saturating_sub(delta_state_bytes(&QWEN3_6_35B_A3B).unwrap())
            / 2048
    }

    /// The KV growth per position the executor reserves for `kv_dtype`: the typed reader the CUDA
    /// load calls, feeding the one growth authority.
    fn executor_kv_bytes_per_position(kv_dtype: &str) -> u64 {
        use crate::family::qwen::qwen36::settings::kv_dtype_of;
        use crate::family::settings_types::Backend;

        let kv = kv_dtype_of(Some(kv_dtype), Backend::Cuda).expect("the executor accepts the form");
        cache_growth_per_position(&QWEN3_6_35B_A3B, kv, Activation::Bf16).unwrap()
    }

    #[test]
    fn q36_bf16_kv_dtype_plans_the_executor_bf16_bytes_per_position() {
        let dir = tempfile::tempdir().unwrap();
        write_sparse_q36_gguf(&dir.path().join("q36.gguf"));

        let planned = q36_planned_kv_bytes_per_position(
            &q36_kv_demand(dir.path(), Some("bf16")).expect("bf16 plans"),
        );
        assert_eq!(
            planned,
            executor_kv_bytes_per_position("bf16"),
            "admission plans the form the executor reserves"
        );
        // bf16 sits strictly between Q8 and F32, so the retired `bf16 -> Q8` plan fails the
        // equality above.
        let (q8_bytes, f32_bytes) = (
            executor_kv_bytes_per_position("q8"),
            executor_kv_bytes_per_position("f32"),
        );
        assert!(
            q8_bytes < planned && planned < f32_bytes,
            "q8 {q8_bytes} < bf16 {planned} < f32 {f32_bytes}"
        );
    }

    #[test]
    fn q36_fp16_and_unknown_kv_dtype_are_refused_by_admission_and_executor_alike() {
        use crate::family::qwen::qwen36::settings::kv_dtype_of;
        use crate::family::settings_types::Backend;

        let dir = tempfile::tempdir().unwrap();
        write_sparse_q36_gguf(&dir.path().join("q36.gguf"));
        for text in ["f16", "fp16", "Q8", "int8", ""] {
            let executor =
                kv_dtype_of(Some(text), Backend::Cuda).expect_err("the executor refuses the value");
            let refused = q36_kv_demand(dir.path(), Some(text))
                .expect_err("admission refuses the value the executor refuses");
            assert!(refused.starts_with("memory_plan: "), "{text:?}: {refused}");
            assert!(
                refused.contains(&executor.describe()),
                "{text:?}: admission must name the parser's refusal; got {refused}"
            );
        }
    }

    #[test]
    fn q36_f32_q8_and_unset_kv_dtype_keep_their_plans() {
        let dir = tempfile::tempdir().unwrap();
        write_sparse_q36_gguf(&dir.path().join("q36.gguf"));

        let f32_demand = q36_kv_demand(dir.path(), Some("f32")).expect("f32 plans");
        assert_eq!(
            q36_planned_kv_bytes_per_position(&f32_demand),
            executor_kv_bytes_per_position("f32"),
            "f32 keeps planning the F32 form"
        );
        // `q8` and an unset member take the same plan: Q8, the dormant one where the build has it.
        let q8_demand = q36_kv_demand(dir.path(), Some("q8")).expect("q8 plans");
        let unset_demand = q36_kv_demand(dir.path(), None).expect("an unset member plans");
        assert_eq!(
            q8_demand, unset_demand,
            "an unset kv_dtype keeps the Q8 plan"
        );
    }

    #[test]
    fn flash_next_gguf_uses_load_plan_staged_and_honors_budget() {
        use flash_next::load::gguf::testkit::{Spec, write_flash};

        let written = write_flash(&Spec::default());
        let mut engine = test_engine(
            "flash-gguf",
            "qwen3_8_flash_next",
            written.dir.path().to_path_buf(),
        );
        engine.context_limit = Some(4096);

        let min_demand = plan_runtime_memory_demand(&engine).expect("Flash-Next GGUF resolves");
        assert!(min_demand.weights_device_bytes > 0);
        assert!(min_demand.inference_state_bytes > 0);
        assert!(min_demand.workspace_and_peak_bytes > 0);

        let dev_24g = 24 * 1024 * MIB;
        let demand_24g = plan_runtime_memory_demand_for_budget(
            &engine,
            PhysicalAdmissionBudget {
                free_device_bytes: Some(dev_24g),
                ..Default::default()
            },
        )
        .expect("24 GiB Flash-Next GGUF plan succeeds");
        assert!(demand_24g.total_device_bytes() <= dev_24g);

        let tiny = plan_runtime_memory_demand_for_budget(
            &engine,
            PhysicalAdmissionBudget {
                free_device_bytes: Some(2 * 1024 * MIB),
                ..Default::default()
            },
        )
        .expect_err("2 GiB budget must fail closed on Flash-Next GGUF");
        assert!(tiny.starts_with("memory_plan: "), "{tiny}");

        let options = engine.flash_next.get_or_insert_default();
        options.slots = Some(512);
        let full = plan_runtime_memory_demand(&engine).expect("explicit bank");
        assert!(full.weights_device_bytes > min_demand.weights_device_bytes);
        let tight = plan_runtime_memory_demand_for_budget(
            &engine,
            PhysicalAdmissionBudget {
                free_device_bytes: Some(dev_24g),
                ..Default::default()
            },
        )
        .expect_err("the full bank cannot fit the smaller grant");
        assert!(tight.contains("512 slots"), "{tight}");
    }

    #[test]
    fn raon1_loop_passes_parser_and_budget_accounting() {
        let dir = tempfile::tempdir().unwrap();
        let gguf = dir.path().join("raon1.gguf");
        write_sparse_raon1_gguf(&gguf);
        let engine = test_engine("raon1", "raon1", dir.path().to_path_buf());

        let demand = plan_runtime_memory_demand(&engine).expect("sparse Raon-1 GGUF resolves");
        assert!(demand.weights_device_bytes > 0);
        assert!(demand.expansion_and_repack_bytes > 0);
        assert!(demand.inference_state_bytes > 0);
        assert_eq!(demand.headroom_bytes, DEVICE.raon_headroom);

        // Tight budget that spills routed expert stacks works cleanly on discrete GPUs and fails
        // on UnifiedMemory.
        let tight = demand.total_device_bytes() - 10 * MIB;
        let spilled = plan_runtime_memory_demand_for_budget(
            &engine,
            PhysicalAdmissionBudget {
                free_device_bytes: Some(tight),
                host_available_bytes: Some(32 * 1024 * MIB),
                ..Default::default()
            },
        )
        .expect("tight Raon-1 budget spills whole routed stacks");
        assert!(spilled.host_persistent_bytes > 0);
        assert!(spilled.total_device_bytes() <= tight);

        let unified_err = plan_runtime_memory_demand_for_budget(
            &engine,
            PhysicalAdmissionBudget {
                free_device_bytes: Some(tight),
                host_available_bytes: Some(32 * 1024 * MIB),
                topology: PlacementTopology::Unified {
                    working_set_ceiling_bytes: None,
                },
                ..Default::default()
            },
        )
        .expect_err("Raon-1 unified memory cannot spill to host");
        assert!(unified_err.starts_with("memory_plan: "), "{unified_err}");
    }

    /// The card load keeps the device embedding table beside the weights, so the demand's weights are
    /// the walk's device bytes plus the table's bytes. The headroom stays the Raon-1 reserve alone.
    #[test]
    fn raon1_demand_carries_the_device_embedding_table() {
        let dir = tempfile::tempdir().unwrap();
        let gguf = dir.path().join("raon1.gguf");
        write_sparse_raon1_gguf(&gguf);
        let engine = test_engine("raon1", "raon1", dir.path().to_path_buf());
        let weights =
            crate::weights::GgufWeights::open_any_type(&gguf, default_gguf_limits(), None).unwrap();
        let table = embedding_table_bytes(weights.header());
        assert!(table > 0, "the sparse file's table gathers on the device");
        let (_, summary) =
            raon1_weight_walk(&engine, weights.header()).expect("the sparse file's walk resolves");

        let demand = plan_runtime_memory_demand_for_budget(
            &engine,
            PhysicalAdmissionBudget {
                free_device_bytes: Some(u64::MAX),
                host_available_bytes: Some(32 * 1024 * MIB),
                ..Default::default()
            },
        )
        .expect("the sparse Raon-1 GGUF resolves under an unlimited budget");
        assert_eq!(
            demand.weights_device_bytes,
            summary.total_device_bytes().unwrap().saturating_add(table)
        );
        assert_eq!(demand.headroom_bytes, DEVICE.raon_headroom);
    }

    /// The device reserve of the Raon-1 plan carries the table's bytes too: `non_kv_base` is the KV
    /// reserve basis. A budget that fits every weight where the reserve leaves the table out makes
    /// the plan spill routed stacks to the host. One table higher, every weight stays on the device.
    /// An unlimited budget cannot show this, because it absorbs the reserve. The fit test of the
    /// plan is non-strict (`free_device_bytes >= required_bytes`), and both budgets equal their
    /// demand exactly; a strict comparison breaks both cases by one byte.
    #[test]
    fn raon1_device_reserve_carries_the_device_embedding_table() {
        let dir = tempfile::tempdir().unwrap();
        let gguf = dir.path().join("raon1.gguf");
        write_sparse_raon1_gguf(&gguf);
        let engine = test_engine("raon1", "raon1", dir.path().to_path_buf());
        let weights =
            crate::weights::GgufWeights::open_any_type(&gguf, default_gguf_limits(), None).unwrap();
        let table = embedding_table_bytes(weights.header());
        let (_, summary) =
            raon1_weight_walk(&engine, weights.header()).expect("the sparse file's walk resolves");
        let walk_total = summary.total_device_bytes().unwrap();
        let plan = |free: u64| {
            plan_runtime_memory_demand_for_budget(
                &engine,
                PhysicalAdmissionBudget {
                    free_device_bytes: Some(free),
                    host_available_bytes: Some(32 * 1024 * MIB),
                    ..Default::default()
                },
            )
        };
        let unlimited =
            plan(u64::MAX).expect("the sparse Raon-1 GGUF resolves under an unlimited budget");
        assert_eq!(unlimited.host_persistent_bytes, 0);
        let all_weights = walk_total.saturating_add(table);
        assert_eq!(unlimited.weights_device_bytes, all_weights);
        // The unlimited plan's device total is every weight and the reserve with the table. Take
        // the weights out of it and the table's bytes are left: the walk's bytes beside that budget
        // fit every weight where the reserve leaves the table out.
        let fits_without_table = walk_total
            .saturating_add(unlimited.total_device_bytes())
            .saturating_sub(unlimited.weights_device_bytes);
        let spilled = plan(fits_without_table)
            .expect("a budget short of the table's bytes spills routed stacks to the host");
        assert!(
            spilled.host_persistent_bytes >= table,
            "{} spilled, the table is {table}",
            spilled.host_persistent_bytes
        );
        assert!(spilled.total_device_bytes() <= fits_without_table);
        let fits_with_table = fits_without_table.saturating_add(table);
        let resident = plan(fits_with_table)
            .expect("a budget with the table's bytes keeps every weight on the device");
        assert_eq!(resident.host_persistent_bytes, 0);
        assert_eq!(resident.weights_device_bytes, all_weights);
    }

    /// The admission counts a table that gathers on the device. `EmbedTable::gathers` is the card
    /// path's own rule for that; the two must agree on every GGUF type.
    #[cfg(feature = "native-cuda")]
    #[test]
    fn the_admission_table_filter_equals_the_card_path_gather_rule() {
        use crate::kernels::cuda::resident::embed::EmbedTable;
        let mut seen = 0;
        for id in 0..=1024u32 {
            let Ok(kind) = GgufType::from_id(id) else {
                continue;
            };
            seen += 1;
            assert_eq!(
                EmbedTable::gathers(kind),
                table_gathers_on_device(kind),
                "{kind:?}"
            );
        }
        assert!(seen > 20, "{seen} types");
    }

    #[cfg(feature = "native-cuda")]
    #[test]
    fn cross_family_dormant_reserve_covers_minicpm5_sensenova_and_skips_flint_sliding() {
        use crate::family::step::dormant_exec::{DormantExecConfig, DormantMode};
        let mut cfg = DormantExecConfig::for_test();
        cfg.mode = DormantMode::Exact;
        cfg.compact_vram = true;
        cfg.high_watermark_blocks = 512;
        cfg.low_watermark_blocks = 384;
        cfg.park_budget_bytes = 4 << 30;
        let engine = test_engine("cross", "minicpm5", PathBuf::from("/tmp"));

        for (label, desc, max_kv) in [
            (
                "minicpm5_g16_d128",
                DormantReserveSpec {
                    family: MINICPM5_ARCHITECTURE,
                    counts: [0, 0, 0, 40],
                    heads: [32, 2, 128],
                    kv_pair: KvPlanePair::INT8_G32,
                    rope: (128, [0; 4], 10_000.0, 1.0, 262_144),
                    target_kv: 131_072,
                    sessions: 1,
                    exact_sessions: false,
                    piece_rows: 256,
                    sliding: false,
                    has_sinks: false,
                },
                // 40 layers * 514 hot blocks * 69,632 B + 6,586,368 B working set = 1,438,220,288 B
                // (vs 2,852,126,720 B full dense 131K KV).
                3 * (512 * 1024 * 1024),
            ),
            (
                "sensenova_g4_d256",
                DormantReserveSpec {
                    family: sensenova::ARCHITECTURE,
                    counts: [42, 0, 0, 14],
                    heads: [16, 4, 256],
                    kv_pair: KvPlanePair::INT8_G32,
                    rope: (64, [0; 4], 10_000_000.0, 1.0, 131_072),
                    target_kv: 131_072,
                    sessions: 1,
                    exact_sessions: false,
                    piece_rows: 256,
                    sliding: false,
                    has_sinks: false,
                },
                2u64 << 30,
            ),
            (
                "flint_nonsliding_g8_d128",
                DormantReserveSpec {
                    family: "flint",
                    counts: [0, 0, 0, 8],
                    heads: [32, 4, 128],
                    kv_pair: KvPlanePair::INT8_G32,
                    rope: (64, [0; 4], 10_000.0, 1.0, 131_072),
                    target_kv: 131_072,
                    sessions: 1,
                    exact_sessions: false,
                    piece_rows: 256,
                    sliding: false,
                    has_sinks: false,
                },
                1u64 << 30,
            ),
        ] {
            let (bounded, kv, pin, park) =
                resolve_dormant_kv_bytes_with_cfg(&engine, true, desc, u64::MAX, Some(&cfg))
                    .unwrap_or_else(|e| panic!("{label}: {e}"));
            assert!(bounded, "{label}");
            assert!(kv < max_kv && pin > 0 && park > 0, "{label}: kv={kv}");
        }

        let (bounded_flint, kv_flint, pin_flint, park_flint) = resolve_dormant_kv_bytes_with_cfg(
            &engine,
            true,
            DormantReserveSpec {
                family: "flint",
                counts: [0, 0, 0, 8],
                heads: [32, 4, 128],
                kv_pair: KvPlanePair::INT8_G32,
                rope: (64, [0; 4], 10_000.0, 1.0, 131_072),
                target_kv: 131_072,
                sessions: 1,
                exact_sessions: false,
                piece_rows: 256,
                sliding: true,
                has_sinks: false,
            },
            123_456,
            Some(&cfg),
        )
        .expect("flint sliding fallback");
        assert!(!bounded_flint);
        assert_eq!((kv_flint, pin_flint, park_flint), (123_456, 0, 0));

        let (bounded_sinks, kv_sinks, pin_sinks, park_sinks) = resolve_dormant_kv_bytes_with_cfg(
            &engine,
            true,
            DormantReserveSpec {
                family: "flint",
                counts: [0, 0, 0, 8],
                heads: [32, 4, 128],
                kv_pair: KvPlanePair::INT8_G32,
                rope: (64, [0; 4], 10_000.0, 1.0, 131_072),
                target_kv: 131_072,
                sessions: 1,
                exact_sessions: false,
                piece_rows: 256,
                sliding: false,
                has_sinks: true,
            },
            654_321,
            Some(&cfg),
        )
        .expect("flint sinks fallback");
        assert!(!bounded_sinks);
        assert_eq!((kv_sinks, pin_sinks, park_sinks), (654_321, 0, 0));
    }

    #[cfg(feature = "native-cuda")]
    #[test]
    fn dormant_reserve_negative_control_excludes_packed_kv_pairs() {
        use crate::family::step::dormant_exec::{DormantExecConfig, DormantMode};
        let mut cfg = DormantExecConfig::for_test();
        cfg.mode = DormantMode::Exact;
        cfg.compact_vram = true;
        cfg.high_watermark_blocks = 512;
        cfg.low_watermark_blocks = 384;
        cfg.park_budget_bytes = 4 << 30;
        let engine = test_engine("neg", "minicpm5", PathBuf::from("/tmp"));
        let dense_kv = 2_000_000_000u64;

        let make_desc = |kv_pair| DormantReserveSpec {
            family: MINICPM5_ARCHITECTURE,
            counts: [0, 0, 0, 40],
            heads: [32, 2, 128],
            kv_pair,
            rope: (128, [0; 4], 10_000.0, 1.0, 262_144),
            target_kv: 131_072,
            sessions: 1,
            exact_sessions: false,
            piece_rows: 256,
            sliding: false,
            has_sinks: false,
        };

        let (bounded_q8, kv_q8, pin_q8, park_q8) = resolve_dormant_kv_bytes_with_cfg(
            &engine,
            true,
            make_desc(KvPlanePair::INT8_G32),
            dense_kv,
            Some(&cfg),
        )
        .expect("int8 control");
        assert!(bounded_q8 && kv_q8 < dense_kv && pin_q8 > 0 && park_q8 > 0);

        for pair in [
            KvPlanePair::INT4_SYM_G32,
            KvPlanePair::K8V4_SYM_G32,
            KvPlanePair::INT6_SYM_G32,
            KvPlanePair::F16,
        ] {
            let (bounded, kv, pin, park) = resolve_dormant_kv_bytes_with_cfg(
                &engine,
                true,
                make_desc(pair),
                dense_kv,
                Some(&cfg),
            )
            .expect("non-int8 negative control");
            assert!(
                !bounded && (kv, pin, park) == (dense_kv, 0, 0),
                "pair={pair:?} must not use Int8G32 dormant pool"
            );
        }
    }

    fn nemochonk_fixture_engine(dir: &Path) -> EngineConfig {
        let mut engine = test_engine("nemo", "nemochonk", dir.to_path_buf());
        engine.context_limit = Some(32);
        engine
    }

    #[test]
    fn nemochonk_cuda_plan_charges_shared_device_host_and_resident_tiers() {
        use crate::family::mem::resource_ledger::ResourceCategory;

        let dir = tempfile::tempdir().unwrap();
        let gguf =
            crate::family::nemochonk::gguf::tests::write_admission_four_moe_fixture(dir.path());
        let engine = nemochonk_fixture_engine(dir.path());
        let (weights, _) =
            resolve_single_or_split_gguf_any_type(&gguf, nemochonk::weights::LIMITS).unwrap();
        let geometry = nemochonk::weights::validate_metadata(&weights).unwrap();
        let state_bytes = nemochonk::step::state_bytes_at(&geometry, 32);
        let plan_geom = cuda_demand_geometry_from_header(weights.header(), &geometry).unwrap();
        assert_eq!(plan_geom.layer_bytes.len(), 4);
        assert!(
            plan_geom
                .layer_bytes
                .iter()
                .all(|&b| b == plan_geom.layer_bytes[0])
        );
        let layer_bytes = plan_geom.layer_bytes[0];
        let no_budget = plan_nemochonk_demand_with_cuda(
            &engine,
            PhysicalAdmissionBudget::default(),
            NemoCudaHost::Discrete,
        )
        .expect("NemoChonk CUDA plan without budget");
        assert!(no_budget.weights_device_bytes > 4 * layer_bytes);
        assert_eq!(no_budget.inference_state_bytes, state_bytes);
        assert_eq!(no_budget.persistent_and_staging_bytes, 0);
        assert_eq!(no_budget.host_persistent_bytes, 0);
        assert_eq!(no_budget.host_pinned_and_staging_bytes, 0);
        let global_kv: u64 = no_budget
            .device_ledger_requests()
            .iter()
            .filter(|(category, _)| *category == ResourceCategory::GlobalKv)
            .map(|(_, bytes)| *bytes)
            .sum();
        assert_eq!(global_kv, state_bytes);

        // When free VRAM covers all 4 MoE layers, staging VRAM and host staging stay zero.
        let fixed_device_no_stage = no_budget.total_device_bytes() - 4 * layer_bytes;
        let all_fit = plan_nemochonk_demand_with_cuda(
            &engine,
            PhysicalAdmissionBudget {
                free_device_bytes: Some(fixed_device_no_stage + 4 * layer_bytes),
                ..Default::default()
            },
            NemoCudaHost::Discrete,
        )
        .expect("all MoE layers fit resident");
        assert_eq!(all_fit.weights_device_bytes, no_budget.weights_device_bytes);
        assert_eq!(all_fit.persistent_and_staging_bytes, 0);
        assert_eq!(all_fit.total_host_bytes(), 0);

        // Below all-resident, staging VRAM activates and leaves cold layers for host pinning.
        let fixed_with_stage = fixed_device_no_stage + plan_geom.stage_vram_bytes;
        let one_resident = plan_nemochonk_demand_with_cuda(
            &engine,
            PhysicalAdmissionBudget {
                free_device_bytes: Some(fixed_with_stage + layer_bytes),
                ..Default::default()
            },
            NemoCudaHost::Discrete,
        )
        .expect("one resident layer with staging banks");
        assert_eq!(
            one_resident.weights_device_bytes + 3 * layer_bytes,
            no_budget.weights_device_bytes
        );
        assert_eq!(
            one_resident.persistent_and_staging_bytes,
            plan_geom.stage_vram_bytes
        );
        let fixed_host = plan_geom.stage_host_ring_bytes + CUDA_HOST_STAGING_RESERVE;
        assert_eq!(one_resident.host_pinned_and_staging_bytes, fixed_host);
        assert_eq!(one_resident.host_persistent_bytes, 0);
        assert!(one_resident.total_device_bytes() <= fixed_with_stage + layer_bytes);

        let tight = plan_nemochonk_demand_with_cuda(
            &engine,
            PhysicalAdmissionBudget {
                free_device_bytes: Some(fixed_with_stage - 1),
                ..Default::default()
            },
            NemoCudaHost::Discrete,
        )
        .expect_err("one byte below fixed staged device demand refuses");
        assert!(tight.starts_with("memory_plan: "), "{tight}");

        // Host budget caps pinned cold layers without double-charging device state_bytes.
        let ring = crate::family::mem::layer_rung::STAGE_CHUNK_RING_BYTES;
        let accepted = plan_nemochonk_demand_with_cuda(
            &engine,
            PhysicalAdmissionBudget {
                free_device_bytes: Some(fixed_with_stage + layer_bytes),
                host_available_bytes: Some(fixed_host + ring + layer_bytes),
                ..Default::default()
            },
            NemoCudaHost::Discrete,
        )
        .expect("host budget for one pinned layer");
        assert_eq!(accepted.host_persistent_bytes, layer_bytes);
        assert_eq!(
            accepted.host_pinned_and_staging_bytes,
            fixed_host + layer_bytes
        );
        assert!(accepted.total_host_bytes() <= fixed_host + ring + layer_bytes);

        let refused_host = plan_nemochonk_demand_with_cuda(
            &engine,
            PhysicalAdmissionBudget {
                free_device_bytes: Some(fixed_with_stage + layer_bytes),
                host_available_bytes: Some(fixed_host - 1),
                ..Default::default()
            },
            NemoCudaHost::Discrete,
        )
        .expect_err("host budget below fixed host demand refuses");
        assert!(refused_host.starts_with("memory_plan: "), "{refused_host}");

        // A large artifact is not charged as host persistent memory.
        let huge = 53u64 << 30;
        let files = ResolvedFileSet {
            unique_files: vec![gguf.clone()],
            unique_bytes: huge,
            deduplicated_links: 0,
        };
        let state_64 = nemochonk::step::state_bytes_at(&geometry, 64);
        let bounded = plan_nemochonk_gguf_parts(
            &engine,
            weights.header(),
            &geometry,
            state_64,
            files,
            PhysicalAdmissionBudget {
                free_device_bytes: Some(8 * 1024 * MIB),
                host_available_bytes: Some(1024 * MIB),
                ..Default::default()
            },
            NemoCudaHost::Discrete,
        )
        .expect("bounded host demand");
        assert!(bounded.total_host_bytes() < huge / 16);
        assert_eq!(bounded.inference_state_bytes, state_64);
        assert!(bounded.total_device_bytes() > 0);

        let unified = plan_nemochonk_demand_with_cuda(
            &engine,
            PhysicalAdmissionBudget {
                free_device_bytes: Some(8 * 1024 * MIB),
                host_available_bytes: Some(8 * 1024 * MIB),
                topology: PlacementTopology::Unified {
                    working_set_ceiling_bytes: None,
                },
                ..Default::default()
            },
            NemoCudaHost::Discrete,
        )
        .expect_err("unified topology must be refused");
        assert!(unified.starts_with("memory_plan: "), "{unified}");

        let unified_host = plan_nemochonk_demand_with_cuda(
            &engine,
            PhysicalAdmissionBudget {
                free_device_bytes: Some(8 * 1024 * MIB),
                host_available_bytes: Some(8 * 1024 * MIB),
                ..Default::default()
            },
            NemoCudaHost::Unified,
        )
        .expect_err("integrated UMA host must be refused");
        assert!(unified_host.starts_with("memory_plan: "), "{unified_host}");
    }

    #[test]
    fn nemochonk_cuda_host_for_budget_follows_budget_topology() {
        let discrete = PhysicalAdmissionBudget {
            topology: PlacementTopology::Discrete,
            ..Default::default()
        };
        let unified = PhysicalAdmissionBudget {
            topology: PlacementTopology::Unified {
                working_set_ceiling_bytes: Some(8 * 1024 * MIB),
            },
            ..Default::default()
        };
        assert_eq!(
            nemochonk_cuda_host_for_budget(false, discrete),
            NemoCudaHost::Off
        );
        assert_eq!(
            nemochonk_cuda_host_for_budget(false, unified),
            NemoCudaHost::Off
        );
        assert_eq!(
            nemochonk_cuda_host_for_budget(true, discrete),
            NemoCudaHost::Discrete
        );
        assert_eq!(
            nemochonk_cuda_host_for_budget(true, unified),
            NemoCudaHost::Unified
        );
    }

    #[test]
    fn nemochonk_supervisor_ledger_budget_reserves_resident_and_pinned_layers() {
        use crate::family::mem::resource_ledger::ResourceCategory;

        let dir = tempfile::tempdir().unwrap();
        let gguf =
            crate::family::nemochonk::gguf::tests::write_admission_four_moe_fixture(dir.path());
        let engine = nemochonk_fixture_engine(dir.path());
        let (weights, _) =
            resolve_single_or_split_gguf_any_type(&gguf, nemochonk::weights::LIMITS).unwrap();
        let geometry = nemochonk::weights::validate_metadata(&weights).unwrap();
        let plan_geom = cuda_demand_geometry_from_header(weights.header(), &geometry).unwrap();
        assert_eq!(plan_geom.layer_bytes.len(), 4);
        assert!(
            plan_geom
                .layer_bytes
                .iter()
                .all(|&b| b == plan_geom.layer_bytes[0])
        );
        let layer_bytes = plan_geom.layer_bytes[0];
        let all = plan_nemochonk_demand_with_cuda(
            &engine,
            PhysicalAdmissionBudget::default(),
            NemoCudaHost::Discrete,
        )
        .expect("unconstrained four-MoE plan");
        assert!(all.weights_device_bytes > 4 * layer_bytes);
        let fixed_with_stage =
            all.total_device_bytes() - 4 * layer_bytes + plan_geom.stage_vram_bytes;
        let ring = crate::family::mem::layer_rung::STAGE_CHUNK_RING_BYTES;
        let fixed_host = plan_geom.stage_host_ring_bytes + CUDA_HOST_STAGING_RESERVE;
        // Ledger headroom funds one resident layer on device and one cold pinned layer on host.
        let ledger = ResourceLedger::discrete(
            fixed_with_stage + layer_bytes,
            fixed_host + ring + layer_bytes,
        );
        let budget = admission_budget_from_ledger(&ledger, PhysicalBackendDomain::DiscreteGpu);
        assert_eq!(
            budget.free_device_bytes,
            Some(fixed_with_stage + layer_bytes)
        );
        assert_eq!(
            budget.host_available_bytes,
            Some(fixed_host + ring + layer_bytes)
        );
        let demand = plan_nemochonk_demand_with_cuda(&engine, budget, NemoCudaHost::Discrete)
            .expect("supervised plan");
        assert_eq!(
            demand.weights_device_bytes + 3 * layer_bytes,
            all.weights_device_bytes
        );
        assert_eq!(
            demand.persistent_and_staging_bytes,
            plan_geom.stage_vram_bytes
        );
        assert_eq!(demand.host_persistent_bytes, layer_bytes);
        let requests = demand.device_ledger_requests();
        let dense: u64 = requests
            .iter()
            .filter(|(category, _)| *category == ResourceCategory::DenseWeights)
            .map(|(_, bytes)| *bytes)
            .sum();
        assert_eq!(dense, demand.weights_device_bytes);
        let global_kv: u64 = requests
            .iter()
            .filter(|(category, _)| *category == ResourceCategory::GlobalKv)
            .map(|(_, bytes)| *bytes)
            .sum();
        assert_eq!(global_kv, demand.inference_state_bytes);
        let total_device: u64 = requests.iter().map(|(_, bytes)| *bytes).sum();
        assert_eq!(total_device, demand.total_device_bytes());
        let (persistent, transient) = demand.split_host_bytes();
        assert_eq!(persistent, demand.host_persistent_bytes);
        assert!(transient >= CUDA_HOST_STAGING_RESERVE);
    }

    #[test]
    fn nemochonk_supervisor_cgroup_budget_matches_loader_pin_budget() {
        use crate::family::mem::{HostFacts, HostMemory};

        let dir = tempfile::tempdir().unwrap();
        let gguf =
            crate::family::nemochonk::gguf::tests::write_admission_four_moe_fixture(dir.path());
        let engine = nemochonk_fixture_engine(dir.path());
        let (weights, _) =
            resolve_single_or_split_gguf_any_type(&gguf, nemochonk::weights::LIMITS).unwrap();
        let geometry = nemochonk::weights::validate_metadata(&weights).unwrap();
        let plan_geometry = cuda_demand_geometry_from_header(weights.header(), &geometry).unwrap();
        assert_eq!(plan_geometry.layer_bytes.len(), 4);
        assert!(
            plan_geometry
                .layer_bytes
                .iter()
                .all(|&b| b == plan_geometry.layer_bytes[0])
        );
        let layer_bytes = plan_geometry.layer_bytes[0];
        let ring = crate::family::mem::layer_rung::STAGE_CHUNK_RING_BYTES;
        let all = plan_nemochonk_demand_with_cuda(
            &engine,
            PhysicalAdmissionBudget::default(),
            NemoCudaHost::Discrete,
        )
        .expect("unconstrained four-MoE plan");
        let fixed_with_stage =
            all.total_device_bytes() - 4 * layer_bytes + plan_geometry.stage_vram_bytes;
        let fixed_host = plan_geometry.stage_host_ring_bytes + CUDA_HOST_STAGING_RESERVE;
        // A cgroup whose payload room leaves exactly one pinned layer after the ring.
        let cgroup_remaining = 2 * (1u64 << 30) + fixed_host + ring + layer_bytes + 1;
        let facts = HostFacts::from_meminfo(
            "supervisor cgroup test",
            "MemTotal: 67108864 kB\nMemAvailable: 52428800 kB\n",
            Some(cgroup_remaining),
        )
        .unwrap();
        let loader_payload_spare = HostMemory::of(&facts).payload_spare();
        assert_eq!(loader_payload_spare, fixed_host + ring + layer_bytes + 1);
        let ledger =
            ResourceLedger::from_host_facts(&facts, 24 * (1u64 << 30), fixed_with_stage, 0);
        let budget = admission_budget_from_ledger(&ledger, PhysicalBackendDomain::DiscreteGpu);
        assert_eq!(budget.free_device_bytes, Some(fixed_with_stage));
        assert_eq!(budget.host_available_bytes, Some(loader_payload_spare));
        let demand = plan_nemochonk_demand_with_cuda(&engine, budget, NemoCudaHost::Discrete)
            .expect("cgroup ledger plan");
        let planned_pinned = demand.host_persistent_bytes / layer_bytes;
        assert_eq!(planned_pinned, 1);
        let loader_spare = loader_payload_spare
            .saturating_sub(plan_geometry.stage_host_ring_bytes)
            .saturating_sub(CUDA_HOST_STAGING_RESERVE);
        let mask = crate::family::mem::layer_rung::plan_host_pinned_with_spare(
            &[layer_bytes; 4],
            loader_spare,
        );
        assert_eq!(mask, [true, false, false, false]);
        let loader_pinned = mask.into_iter().filter(|&pinned| pinned).count() as u64;
        assert_eq!(loader_pinned, planned_pinned);
        assert_eq!(demand.host_persistent_bytes, loader_pinned * layer_bytes);
    }

    #[test]
    fn nemochonk_cuda_plan_accounts_mixed_quant_gsq_rco_layers_and_staging() {
        let dir = tempfile::tempdir().unwrap();
        let gguf =
            crate::family::nemochonk::gguf::tests::write_admission_four_moe_mixed_quant_fixture(
                dir.path(),
            );
        let engine = nemochonk_fixture_engine(dir.path());
        let (weights, _) =
            resolve_single_or_split_gguf_any_type(&gguf, nemochonk::weights::LIMITS).unwrap();
        let weights = std::sync::Arc::new(weights);
        let geometry = nemochonk::weights::validate_metadata(&weights).unwrap();
        let plan_geom = cuda_demand_geometry_from_header(weights.header(), &geometry).unwrap();
        assert_eq!(
            plan_geom.layer_bytes,
            vec![1_441_792, 1_802_240, 2_899_968, 3_342_336]
        );
        assert_eq!(plan_geom.stage_vram_bytes, 6_815_744);
        assert_eq!(plan_geom.stage_host_ring_bytes, 1_114_112);

        let all = plan_nemochonk_demand_with_cuda(
            &engine,
            PhysicalAdmissionBudget::default(),
            NemoCudaHost::Discrete,
        )
        .expect("unconstrained mixed-quant plan");
        assert_eq!(all.persistent_and_staging_bytes, 0);

        let total_layers = 9_486_336u64;
        let fixed_with_stage = all.total_device_bytes() - total_layers + plan_geom.stage_vram_bytes;
        let fixed_host = plan_geom.stage_host_ring_bytes + CUDA_HOST_STAGING_RESERVE;
        let ring = crate::family::mem::layer_rung::STAGE_CHUNK_RING_BYTES;

        let one_resident = plan_nemochonk_demand_with_cuda(
            &engine,
            PhysicalAdmissionBudget {
                free_device_bytes: Some(fixed_with_stage + 1_441_792),
                ..Default::default()
            },
            NemoCudaHost::Discrete,
        )
        .expect("mixed-quant plan with layer 0 resident");
        assert_eq!(
            one_resident.weights_device_bytes,
            all.weights_device_bytes - 8_044_544
        );
        assert_eq!(one_resident.persistent_and_staging_bytes, 6_815_744);

        let pin_l2 = plan_nemochonk_demand_with_cuda(
            &engine,
            PhysicalAdmissionBudget {
                free_device_bytes: Some(fixed_with_stage + 1_441_792),
                host_available_bytes: Some(fixed_host + ring + 2_899_968),
                ..Default::default()
            },
            NemoCudaHost::Discrete,
        )
        .expect("layer_rung pins layer 2 when layer 3 exceeds spare");
        assert_eq!(pin_l2.host_persistent_bytes, 2_899_968);

        let pin_l3 = plan_nemochonk_demand_with_cuda(
            &engine,
            PhysicalAdmissionBudget {
                free_device_bytes: Some(fixed_with_stage + 1_441_792),
                host_available_bytes: Some(fixed_host + ring + 3_342_336),
                ..Default::default()
            },
            NemoCudaHost::Discrete,
        )
        .expect("layer_rung pins largest layer 3 when it fits");
        assert_eq!(pin_l3.host_persistent_bytes, 3_342_336);

        let _opened = nemochonk::weights::Weights::open(weights)
            .expect("mixed-quant GSQ-RCO fixture opens cleanly");

        let bad_dir = tempfile::tempdir().unwrap();
        let bad_gguf = crate::family::nemochonk::gguf::tests::write_admission_f32_expert_fixture(
            bad_dir.path(),
        );
        let (bad_weights, _) =
            resolve_single_or_split_gguf_any_type(&bad_gguf, nemochonk::weights::LIMITS).unwrap();
        let bad_weights = std::sync::Arc::new(bad_weights);
        let bad_geom = nemochonk::weights::validate_metadata(&bad_weights).unwrap();
        assert!(cuda_demand_geometry_from_header(bad_weights.header(), &bad_geom).is_err());
        assert!(nemochonk::weights::Weights::open(bad_weights).is_err());
    }

    #[test]
    fn nemochonk_cuda_start_refuses_integrated_uma_host() {
        let denied = crate::family::mem::require_discrete_cuda_host(true)
            .expect_err("integrated UMA host must refuse the CUDA start boundary");
        assert!(
            denied.describe().contains("unified/integrated UMA"),
            "{}",
            denied.describe()
        );
        crate::family::mem::require_discrete_cuda_host(false)
            .expect("discrete host passes the CUDA start boundary");
    }

    #[test]
    fn nemochonk_cuda_plan_is_not_applied_without_native_cuda() {
        let dir = tempfile::tempdir().unwrap();
        crate::family::nemochonk::gguf::tests::write_admission_fixture(dir.path());
        let engine = nemochonk_fixture_engine(dir.path());
        let cpu = plan_nemochonk_demand_with_cuda(
            &engine,
            PhysicalAdmissionBudget {
                free_device_bytes: Some(8 * 1024 * MIB),
                host_available_bytes: Some(8 * 1024 * MIB),
                ..Default::default()
            },
            NemoCudaHost::Off,
        )
        .expect("host-only NemoChonk plan");
        assert_eq!(cpu.weights_device_bytes, 0);
        assert_eq!(cpu.total_device_bytes(), 0);
        assert!(cpu.host_persistent_bytes > 0);
    }

    #[test]
    fn nemochonk_checkpoint_stays_host_only_and_mixed_selects_gguf() {
        let dir = tempfile::tempdir().unwrap();
        crate::family::nemochonk::checkpoint::tests::write_admission_fixture(dir.path());
        let engine = nemochonk_fixture_engine(dir.path());
        let checkpoint = plan_nemochonk_demand_with_cuda(
            &engine,
            PhysicalAdmissionBudget {
                free_device_bytes: Some(8 * 1024 * MIB),
                host_available_bytes: Some(8 * 1024 * MIB),
                ..Default::default()
            },
            NemoCudaHost::Discrete,
        )
        .expect("checkpoint plan");
        assert_eq!(checkpoint.weights_device_bytes, 0);
        assert_eq!(checkpoint.total_device_bytes(), 0);
        assert!(checkpoint.host_persistent_bytes > 0);

        // A directory with both a GGUF set and checkpoint files selects GGUF, as start_engine does.
        crate::family::nemochonk::gguf::tests::write_admission_fixture(dir.path());
        let mixed = plan_nemochonk_demand_with_cuda(
            &engine,
            PhysicalAdmissionBudget {
                free_device_bytes: Some(8 * 1024 * MIB),
                host_available_bytes: Some(1024 * MIB),
                ..Default::default()
            },
            NemoCudaHost::Discrete,
        )
        .expect("mixed model selects GGUF");
        assert!(mixed.weights_device_bytes > 0);
        assert!(mixed.total_device_bytes() > 0);
    }

    #[test]
    fn muse_glimmer_demand_computes_swa_and_full_kv_and_caps_default_ctx() {
        let dir = tempfile::tempdir().unwrap();
        let gguf = dir.path().join("muse.gguf");
        crate::family::muse_glimmer::recipe::test_gguf::write_test_muse_gguf(
            &gguf,
            &[true, true, true, false],
            true,
        );

        let limits = crate::weights::GgufLimits {
            max_header_bytes: 128 << 20,
            max_tensor_bytes: 8 << 30,
        };
        let weights = crate::weights::GgufWeights::open_any_type(&gguf, limits, None)
            .expect("open synthetic muse gguf");
        let spec = muse_glimmer::recipe::MuseGlimmerGgufSpec::from_weights(&weights)
            .expect("parse synthetic muse spec");

        let mut engine = test_engine("muse", muse_glimmer::FAMILY, dir.path().to_path_buf());
        engine.context_limit = Some(4096);
        let f16 = crate::family::kv_format::KvPlanePair::F16;
        // 3 * (2048 + 512) * 1024 + 1 * 4096 * 1024 = 7,864,320 + 4,194,304 = 12,058,624
        assert_eq!(
            muse_glimmer_kv_bytes_for_pair(&engine, &spec, f16, false).expect("muse 4k kv"),
            12_058_624
        );

        engine.context_limit = None;
        // Default target_ctx is spec.context.min(32_768): 7,864,320 + 33,554,432 = 41,418,752
        assert_eq!(
            muse_glimmer_kv_bytes_for_pair(&engine, &spec, f16, false).expect("muse default kv"),
            41_418_752
        );

        engine.context_limit = Some(524_288);
        let metal_cap = u64::from(muse_glimmer::metal_serve::MAX_CONTEXT_LIMIT);
        let expected_metal = 7_864_320 + metal_cap * 1024;
        assert_eq!(
            muse_glimmer_kv_bytes_for_pair(&engine, &spec, f16, true).expect("muse metal cap kv"),
            expected_metal
        );

        #[cfg(not(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")))]
        {
            let demand = plan_muse_glimmer_demand(&engine).expect("plan_muse_glimmer_demand");
            assert!(demand.weights_device_bytes > 0);
            assert!(demand.inference_state_bytes > 0);
        }
    }

    #[test]
    fn flint_gguf_admission_sizes_f16_q8_and_packed_kv_pairs() {
        let dir = tempfile::tempdir().unwrap();
        let gguf = dir.path().join("flint_packed.gguf");
        // heads_q=32, heads_kv=4, head_dim=128 -> G=8, D=128 (admitted for packed Step KV pairs).
        write_minimal_flint_gguf_with_heads(&gguf, &[true, true, true, false], 256, 2048, 32);
        let (weights, files) =
            resolve_single_or_split_gguf_any_type(&gguf, flint_gguf_limits()).unwrap();
        let spec = flint::recipe::FlintGgufSpec::from_weights(&weights).unwrap();
        let engine = test_engine("flint-kv", "flint", dir.path().to_path_buf());
        let cases = [
            (None, 17_825_792u64),
            (Some("q8"), 13_893_632u64),
            (Some("int4_g32"), 11_796_480u64),
            (Some("k8v4_sym"), 12_845_056u64),
        ];
        let mut totals = Vec::new();
        for (raw, expected_kv) in cases {
            let pair = crate::family::step::resolve_step_kv_plane_pair(
                spec.heads_q,
                spec.heads_kv,
                spec.head_dim,
                raw,
                false,
            )
            .expect("resolve flint kv pair");
            let demand = plan_flint_gguf_demand_with_pair(
                &engine,
                &weights,
                &spec,
                files.clone(),
                PhysicalAdmissionBudget::default(),
                pair,
            )
            .expect("plan flint with pair");
            assert_eq!(demand.inference_state_bytes, expected_kv, "raw={raw:?}");
            totals.push(demand.total_device_bytes());
        }
        let [f16_total, q8_total, int4_total, k8v4_total] =
            [totals[0], totals[1], totals[2], totals[3]];
        assert!(int4_total < k8v4_total && k8v4_total < q8_total && q8_total < f16_total);
        // Full-attention KV difference across 4096 cells matches (2048 - 576) * 4096 = 6,029,312 B.
        assert_eq!(f16_total - int4_total, 6_029_312);
        assert!(
            crate::family::step::resolve_step_kv_plane_pair(
                spec.heads_q,
                spec.heads_kv,
                spec.head_dim,
                Some("bogus"),
                false,
            )
            .is_err()
        );
    }

    #[test]
    fn minicpm5_gguf_admission_sizes_f16_q8_and_packed_kv_pairs() {
        let dir = tempfile::tempdir().unwrap();
        let gguf = dir.path().join("mini_packed.gguf");
        write_minimal_sensenova_gguf(&gguf, 16_384);
        let weights =
            crate::weights::GgufWeights::open_any_type(&gguf, default_gguf_limits(), None).unwrap();
        let files = resolve_referenced_files(&[gguf]).unwrap();
        let spec = minicpm5::MINICPM5_15B_A2B5;
        let engine = test_engine("mini-kv", "minicpm5", dir.path().to_path_buf());
        let cases = [
            (None, 28_672u64 * 4096),
            (Some("q8"), 15_232u64 * 4096),
            (Some("int4_g32"), 8_064u64 * 4096),
            (Some("k8v4_sym"), 11_648u64 * 4096),
        ];
        let mut kvs = Vec::new();
        for (raw, expected_kv) in cases {
            let pair = crate::family::step::resolve_step_kv_plane_pair(
                spec.heads as usize,
                spec.kv_heads as usize,
                spec.head_dim as usize,
                raw,
                false,
            )
            .expect("resolve minicpm5 kv pair");
            let demand = plan_minicpm5_from_parts_with_pair(
                &engine,
                weights.header(),
                spec,
                files.clone(),
                pair,
                None,
                None,
            )
            .expect("plan minicpm5 with pair");
            assert_eq!(demand.inference_state_bytes, expected_kv, "raw={raw:?}");
            kvs.push(demand.inference_state_bytes);
        }
        assert!(kvs[2] < kvs[3] && kvs[3] < kvs[1] && kvs[1] < kvs[0]);

        // The eviction store uploads every expert, so forced eviction cannot count on host bytes.
        let plan = |eviction, host_spill| {
            plan_minicpm5_from_parts_with_pair(
                &engine,
                weights.header(),
                spec,
                files.clone(),
                KvPlanePair::INT8_G32,
                eviction,
                host_spill,
            )
        };
        let err = plan(Some(true), Some(1)).unwrap_err();
        assert!(err.contains("FIFI_MOE_EVICT=1"), "{err}");
        assert!(plan(Some(true), None).is_ok() && plan(None, Some(1)).is_ok());
    }

    #[test]
    fn muse_glimmer_gguf_admission_sizes_f16_q8_and_packed_kv_pairs() {
        let dir = tempfile::tempdir().unwrap();
        let gguf = dir.path().join("muse_packed.gguf");
        crate::family::muse_glimmer::recipe::test_gguf::write_test_muse_gguf(
            &gguf,
            &[true, true, true, false],
            true,
        );
        let limits = crate::weights::GgufLimits {
            max_header_bytes: 128 << 20,
            max_tensor_bytes: 8 << 30,
        };
        let weights = crate::weights::GgufWeights::open_any_type(&gguf, limits, None).unwrap();
        let spec = muse_glimmer::recipe::MuseGlimmerGgufSpec::from_weights(&weights).unwrap();
        let mut engine = test_engine("muse-kv", muse_glimmer::FAMILY, dir.path().to_path_buf());
        engine.context_limit = Some(4096);
        let cases = [
            (None, 12_058_624u64),
            (Some("q8"), 10_092_544u64),
            (Some("int4_g32"), 9_043_968u64),
            (Some("k8v4_sym"), 9_568_256u64),
        ];
        let mut kvs = Vec::new();
        for (raw, expected_kv) in cases {
            let pair = crate::family::step::resolve_step_kv_plane_pair(
                spec.heads_q,
                spec.heads_kv,
                spec.head_dim,
                raw,
                false,
            )
            .expect("resolve muse kv pair");
            let kv = muse_glimmer_kv_bytes_for_pair(&engine, &spec, pair, false)
                .expect("muse kv for pair");
            assert_eq!(kv, expected_kv, "raw={raw:?}");
            kvs.push(kv);
        }
        assert!(kvs[2] < kvs[3] && kvs[3] < kvs[1] && kvs[1] < kvs[0]);
        assert_eq!(
            muse_glimmer_kv_bytes_for_pair(&engine, &spec, KvPlanePair::F16, true)
                .expect("muse metal f16 kv"),
            12_058_624
        );
        assert!(
            crate::family::step::resolve_step_kv_plane_pair(
                spec.heads_q,
                spec.heads_kv,
                spec.head_dim,
                Some("bogus"),
                false,
            )
            .is_err()
        );
    }

    #[test]
    fn nemotron_h_moe_demand_accounts_cuda_weights_state_spill_and_cpu_host() {
        let dir = tempfile::tempdir().unwrap();
        let gguf = dir.path().join("nemotron_h_moe.gguf");
        nemotron_h_moe::step::tests::write_tiny_gguf_with_ctx(&gguf, -0.5, 64);

        let mut engine = test_engine("nemotron", nemotron_h_moe::FAMILY, dir.path().to_path_buf());
        engine.context_limit = Some(32);

        let cuda = plan_nemotron_h_moe_demand_with(&engine, true, None).expect("cuda demand");
        assert!(cuda.weights_device_bytes > 0);
        assert!(cuda.inference_state_bytes > 0);
        assert_eq!(cuda.workspace_and_peak_bytes, DEVICE.spare_min);
        assert!(cuda.persistent_and_staging_bytes > DEVICE.load_unplanned);
        assert_eq!(cuda.host_persistent_bytes, 0);

        // Non-spillable F32 routed stacks are not subtracted by FIFI_HOST_EXPERT_BYTES.
        let spilled =
            plan_nemotron_h_moe_demand_with(&engine, true, Some(4096)).expect("spilled demand");
        assert_eq!(spilled.weights_device_bytes, cuda.weights_device_bytes);
        assert_eq!(spilled.host_persistent_bytes, 0);
        assert_eq!(
            spilled.host_pinned_and_staging_bytes,
            cuda.host_pinned_and_staging_bytes
        );

        let cpu = plan_nemotron_h_moe_demand_with(&engine, false, None).expect("cpu demand");
        assert_eq!(cpu.weights_device_bytes, 0);
        assert_eq!(cpu.expansion_and_repack_bytes, 0);
        assert_eq!(cpu.inference_state_bytes, 0);
        assert_eq!(cpu.workspace_and_peak_bytes, 0);
        assert_eq!(cpu.persistent_and_staging_bytes, 0);
        assert!(cpu.host_persistent_bytes >= cpu.unique_file_bytes);
    }

    fn write_minimal_qwen4exp_gguf(path: &Path, compress_ratios: &[u32], idx_dim: u32) {
        let mut out = b"GGUF".to_vec();
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&3u64.to_le_bytes());
        let kv_count_at = out.len();
        out.extend_from_slice(&0u64.to_le_bytes());
        let mut kv_count = 0u64;
        let push_str = |buf: &mut Vec<u8>, s: &str| {
            buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
            buf.extend_from_slice(s.as_bytes());
        };
        push_str(&mut out, "general.architecture");
        out.extend_from_slice(&8u32.to_le_bytes());
        push_str(&mut out, "qwen4exp");
        kv_count += 1;
        let mut push_u32 = |key: &str, val: u32| {
            push_str(&mut out, key);
            out.extend_from_slice(&4u32.to_le_bytes());
            out.extend_from_slice(&val.to_le_bytes());
            kv_count += 1;
        };
        push_u32("general.alignment", 32);
        push_u32("qwen4exp.attention.head_count_kv", 2);
        push_u32("qwen4exp.attention.key_length", 256);
        push_u32("qwen4exp.attention.indexer.key_length", idx_dim);
        push_u32("qwen4exp.ssm.group_count", 4);
        push_u32("qwen4exp.ssm.state_size", 128);
        push_u32("qwen4exp.ssm.time_step_rank", 8);
        push_u32("qwen4exp.ssm.conv_kernel", 4);
        push_u32("qwen4exp.hyper_connection.count", 4);
        push_u32("qwen4exp.embedding_length", 256);
        push_u32("qwen4exp.ple.conv_kernel", 4);
        push_u32("qwen4exp.ple.ngram_size", 3);
        push_u32("qwen4exp.context_length", 65_536);
        push_str(&mut out, "qwen4exp.attention.compress_ratios");
        out.extend_from_slice(&9u32.to_le_bytes());
        out.extend_from_slice(&4u32.to_le_bytes());
        out.extend_from_slice(&(compress_ratios.len() as u64).to_le_bytes());
        for &r in compress_ratios {
            out.extend_from_slice(&r.to_le_bytes());
        }
        kv_count += 1;
        out[kv_count_at..kv_count_at + 8].copy_from_slice(&kv_count.to_le_bytes());
        let mut off = 0u64;
        for (name, rows) in [
            ("token_embd.weight", 32u64),
            ("blk.0.ffn_gate_exps.weight", 64u64),
            ("per_layer_token_embd.weight", 16u64),
        ] {
            push_str(&mut out, name);
            out.extend_from_slice(&2u32.to_le_bytes());
            out.extend_from_slice(&256u64.to_le_bytes());
            out.extend_from_slice(&rows.to_le_bytes());
            out.extend_from_slice(&GgufType::F16.id().to_le_bytes());
            out.extend_from_slice(&off.to_le_bytes());
            off += 256 * rows * 2;
        }
        while !out.len().is_multiple_of(32) {
            out.push(0);
        }
        let data_start = out.len() as u64;
        let mut file = fs::File::create(path).expect("create qwen4exp gguf");
        std::io::Write::write_all(&mut file, &out).expect("write qwen4exp header");
        file.set_len(data_start + off)
            .expect("extend qwen4exp payload");
    }

    #[test]
    fn flash_next_metal_gguf_admission_sizes_f32_and_int8_index_and_excludes_ngram() {
        let dir = tempfile::tempdir().unwrap();
        let gguf = dir.path().join("qwen4exp.gguf");
        write_minimal_qwen4exp_gguf(&gguf, &[0, 0, 0, 4], 128);
        let mut engine = test_engine(
            "flash-metal",
            "qwen3_8_flash_next",
            dir.path().to_path_buf(),
        );
        engine.context_limit = Some(4096);

        let f32_demand = plan_flash_next_metal_gguf_demand(&engine, &gguf, QsaIndexFormat::F32)
            .expect("metal f32 demand");
        let int8_demand =
            plan_flash_next_metal_gguf_demand(&engine, &gguf, QsaIndexFormat::Int8G32)
                .expect("metal int8 demand");

        assert_eq!(f32_demand.weights_device_bytes, 49_152);
        assert_eq!(f32_demand.expansion_and_repack_bytes, 0);
        assert_eq!(f32_demand.host_persistent_bytes, 8_192);
        assert_eq!(
            f32_demand.host_pinned_and_staging_bytes,
            DEVICE.part_charge + 8_192
        );
        assert_eq!(f32_demand.inference_state_bytes, 10_598_400);
        assert_eq!(int8_demand.inference_state_bytes, 10_213_376);
        assert_eq!(
            f32_demand.inference_state_bytes - int8_demand.inference_state_bytes,
            385_024
        );
        assert_eq!(
            f32_demand.workspace_and_peak_bytes,
            DEVICE.part_charge + DEVICE.spare_min
        );
        assert_eq!(
            f32_demand.headroom_bytes,
            DEVICE.load_headroom + DEVICE.admission_margin
        );
    }

    #[test]
    fn flash_next_metal_gguf_admission_fails_closed_on_unaligned_int8_and_bad_ratios() {
        let dir = tempfile::tempdir().unwrap();
        let unaligned = dir.path().join("unaligned.gguf");
        write_minimal_qwen4exp_gguf(&unaligned, &[0, 0, 0, 4], 30);
        let mut engine = test_engine(
            "flash-metal",
            "qwen3_8_flash_next",
            dir.path().to_path_buf(),
        );
        engine.context_limit = Some(4096);
        assert!(
            plan_flash_next_metal_gguf_demand(&engine, &unaligned, QsaIndexFormat::Int8G32)
                .is_err()
        );
        assert!(
            plan_flash_next_metal_gguf_demand(&engine, &unaligned, QsaIndexFormat::F32).is_ok()
        );

        let bad_ratios = dir.path().join("bad_ratios.gguf");
        write_minimal_qwen4exp_gguf(&bad_ratios, &[0, 4, 0, 8], 128);
        assert!(
            plan_flash_next_metal_gguf_demand(&engine, &bad_ratios, QsaIndexFormat::F32).is_err()
        );

        let no_qsa = dir.path().join("no_qsa.gguf");
        write_minimal_qwen4exp_gguf(&no_qsa, &[0, 0, 0, 0], 128);
        assert!(plan_flash_next_metal_gguf_demand(&engine, &no_qsa, QsaIndexFormat::F32).is_err());
    }
}
