//! Loader-derived checkpoint resolution and runtime memory admission.
//!
//! Co-resident worker admission resolves the active checkpoint files using each
//! model family's own loader rules, validates quantization metadata and shard
//! headers without creating a CUDA context in the coordinator, deduplicates
//! hard links and symbolic links by physical file identity, and accounts for
//! runtime weight expansion, persistent allocations, temporary loading/staging
//! buffers, KV cache, recurrent state, execution workspace, and canonical
//! device headroom from `family::mem::DEVICE`.
//!
//! Whenever a supported checkpoint cannot be resolved reliably, or an entry
//! names a format excluded from the active execution path, admission fails
//! closed with a structured `memory_plan:` refusal.

use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::EngError;
use crate::family::cell_pool::INITIAL_CELLS;
use crate::family::kv_format::{KvFormat, KvRowShape};
use crate::family::mem::moe_evict::{HARD_MAX_EVICT_PCT, MoeEvictConfig};
use crate::family::mem::{DEVICE, hybrid_kv};
use crate::family::minicpm::minicpm5::{self, MiniCPM5Spec};
use crate::family::qwen::qwen36::settings::{
    Activation, KvDtype, SlotRequest, cache_growth_per_position, check_weight_format,
    delta_state_bytes,
};
use crate::family::spec::{NEMOTRON_BOLT_E4B, QWEN3_6_35B_A3B};
use crate::family::step::expert_placement::resolve_host_expert_bytes_override;
use crate::family::step::layout::{QsaIndexFormat, QsaIndexerSpec};
use crate::family::step::prefill_geometry::DEFAULT_CHUNK_ROWS;
use crate::family::step::step_q8_kv_enabled_with_default;
use crate::family::{
    flint, gemma::gemma4, gguf_model, gguf_select, inkling2, inkling2_mini, nemotron::nemotron35,
    qwen::flash_next, qwen::qwen36, qwen::sensenova, raon::raon1, step::metal_serve,
};
use crate::weights::{
    GgufHeader, GgufLimits, GgufWeights, IndexedSafetensorsPlan, MetaValue, ResolvedFileSet,
    gguf_q8_0_encoded_bytes, gguf_tensor_native_bytes, resolve_indexed_safetensors,
    resolve_referenced_files, resolve_single_or_split_gguf, resolve_single_or_split_gguf_any_type,
};

use super::config::{EngineConfig, MINICPM5_ARCHITECTURE, RAON1_ARCHITECTURE};
use super::fake;

const DEFAULT_HEADER_LIMIT: u64 = 100_000_000;
const DEFAULT_TENSOR_LIMIT: u64 = 1 << 30;
const FLINT_HEADER_LIMIT: u64 = 128 * 1024 * 1024;
const FLINT_TENSOR_LIMIT: u64 = 8 * 1024 * 1024 * 1024;
const CONFIG_JSON_LIMIT: u64 = 1024 * 1024;
const QWEN35MOE_ARCHITECTURE: &str = "qwen35moe";
const FLASH_NEXT_GGUF_ARCHITECTURE: &str = "qwen4exp";
const FLINT_GGUF_ARCHITECTURE: &str = "flint";
const NGRAM_EMBEDDING_FILE: &str = "ngram_embedding.safetensors";
const MIB: u64 = 1024 * 1024;
const RAON_ASYNC_STAGE_BYTES: u64 = 2 * 16 * MIB;
const RAON_STEP_PARAMS_BYTES: u64 = 4096;
const RAON_KV_BYTES_PER_POSITION: u64 = 7 * 576 * 2;
const Q36_MAX_CONTEXT_FLOOR: u32 = INITIAL_CELLS as u32;

/// Structured runtime memory demand breakdown for pre-spawn admission.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct RuntimeMemoryDemand {
    #[allow(dead_code, reason = "diagnostic family label attached to demand plans")]
    pub(crate) family: String,
    pub(crate) referenced_files: Vec<PathBuf>,
    pub(crate) unique_file_bytes: u64,
    pub(crate) deduplicated_links: usize,
    /// Model trunk, attention, norm, output, and device-resident routed experts.
    pub(crate) weights_device_bytes: u64,
    /// Upload repack/widening (Q8_0, small half->F32 vectors, MLA factors, conv taps, alignment).
    pub(crate) expansion_and_repack_bytes: u64,
    /// Inference state: global/SWA KV caches, DeltaNet/Mamba/RDA recurrent state, QSA indexer state.
    pub(crate) inference_state_bytes: u64,
    /// Execution workspace and temporary allocation/upload peak buffers.
    pub(crate) workspace_and_peak_bytes: u64,
    /// Device-side persistent runtime allocations and staging buffers.
    pub(crate) persistent_and_staging_bytes: u64,
    /// Host RAM / pinned DMA staging (`HostLedger`) and host-spilled experts/embeddings.
    pub(crate) host_pinned_and_staging_bytes: u64,
    /// Host-resident persistent backing retained post-load (`HostRam` experts / embeddings).
    pub(crate) host_persistent_bytes: u64,
    /// Canonical reserve from `family::mem::DEVICE`.
    pub(crate) headroom_bytes: u64,
}

impl RuntimeMemoryDemand {
    /// Total runtime device memory required for clean startup and admitted execution.
    pub(crate) fn total_device_bytes(&self) -> u64 {
        self.weights_device_bytes
            .saturating_add(self.expansion_and_repack_bytes)
            .saturating_add(self.inference_state_bytes)
            .saturating_add(self.workspace_and_peak_bytes)
            .saturating_add(self.persistent_and_staging_bytes)
            .saturating_add(self.headroom_bytes)
    }

    /// Total host RAM demand (pinned staging + host-spilled weights/state) during worker startup.
    pub(crate) fn total_host_bytes(&self) -> u64 {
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
    pub(crate) fn required_mib(&self) -> u64 {
        self.total_device_bytes().div_ceil(MIB)
    }

    /// Ceiling MiB requirement for host RAM (`HostRam` / `HostLedger`).
    pub(crate) fn required_host_mib(&self) -> u64 {
        self.total_host_bytes().div_ceil(MIB)
    }

    /// Formats component byte breakdown for admission diagnostics and HTTP 409 bodies.
    pub(crate) fn describe_breakdown(&self) -> String {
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
pub(crate) fn resolved_checkpoint_files(engine: &EngineConfig) -> Result<Vec<PathBuf>, String> {
    if engine.family == fake::FAMILY {
        return Ok(Vec::new());
    }
    Ok(plan_runtime_memory_demand(engine)?.referenced_files)
}

/// Resolves checkpoint shards via the active family's loader rules and computes its
/// runtime device memory demand before spawning a worker process.
pub(crate) fn plan_runtime_memory_demand(
    engine: &EngineConfig,
) -> Result<RuntimeMemoryDemand, String> {
    match engine.family.as_str() {
        f if f == fake::FAMILY => Ok(RuntimeMemoryDemand {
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
        f if f == raon1::serve::FAMILY => plan_raon1_demand(engine),
        f if f == qwen36::factory::FAMILY => plan_q36_demand(engine, false),
        f if f == qwen36::factory::DENSE_FAMILY => plan_q36_demand(engine, true),
        f if f == flash_next::factory::FAMILY => plan_flash_next_demand(engine),
        f if f == nemotron35::factory::FAMILY => plan_nemotron35_demand(engine),
        f if f == inkling2::FAMILY => plan_inkling2_demand(engine),
        f if f == flint::FAMILY => plan_flint_demand(engine),
        f if f == inkling2_mini::FAMILY => plan_inkling2_mini_demand(engine),
        f if f == minicpm5::serve::FAMILY => plan_minicpm5_demand(engine),
        f if f == sensenova::FAMILY => plan_sensenova_demand(engine),
        f if f == metal_serve::MELLUM_FAMILY => plan_mellum_demand(engine),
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

fn plan_raon1_demand(engine: &EngineConfig) -> Result<RuntimeMemoryDemand, String> {
    let files = gguf_select::of_architecture(&engine.model_dir, RAON1_ARCHITECTURE)
        .map_err(|e| map_eng_err(engine, e))?;
    let selected = files
        .first()
        .ok_or_else(|| refuse_plan(engine, "no valid Raon-1 GGUF checkpoint resolved"))?;
    let model = raon1::open_raon_1_mini_preview(&selected.path, None)
        .map_err(|e| map_eng_err(engine, e))?;
    let resolved = resolve_referenced_files(&[model.path().to_path_buf()])
        .map_err(|e| map_eng_err(engine, e))?;
    require_nonempty_files(engine, &resolved)?;

    let spec = model.spec();
    let header = model.header();
    let mut weights_device_bytes = 0u64;
    let mut expansion_bytes = 0u64;

    for tensor in header.tensors() {
        let name = tensor.name();
        let ty = tensor.ggml_type();
        let dims = tensor.dims();
        let native =
            gguf_tensor_native_bytes(name, ty, dims).map_err(|e| map_eng_err(engine, e))?;
        let is_plain_dense_matrix =
            dims.len() == 2 && ty.is_plain_float() && dims[0].is_multiple_of(32);
        if is_plain_dense_matrix {
            let encoded =
                gguf_q8_0_encoded_bytes(name, dims).map_err(|e| map_eng_err(engine, e))?;
            weights_device_bytes = weights_device_bytes.saturating_add(encoded);
            if encoded > native {
                expansion_bytes = expansion_bytes.saturating_add(encoded - native);
            }
        } else {
            weights_device_bytes = weights_device_bytes.saturating_add(native);
            // Small F16/BF16 vectors widen to F32 at upload relative to stored bytes.
            let stored = tensor.byte_len();
            if native > stored {
                expansion_bytes = expansion_bytes.saturating_add(native - stored);
            }
        }
    }

    // Runtime F32 expansions matching `raon1/cuda.rs`:
    // 1. Dequantized F32 MLA k_b and v_b factor buffers per MLA layer
    // 2. Joined F32 convolution taps across DeltaNet layers
    let mla_factor_bytes = (spec.mla_layers.len() as u64)
        .saturating_mul(2)
        .saturating_mul(spec.heads)
        .saturating_mul(spec.kv_latent)
        .saturating_mul(spec.head_dim)
        .saturating_mul(4);
    let rda_layers = (spec.layers.saturating_sub(spec.mla_layers.len())) as u64;
    let width = spec.heads * spec.head_dim;
    let joined_conv_taps = rda_layers
        .saturating_mul(3)
        .saturating_mul(width)
        .saturating_mul(spec.conv_kernel)
        .saturating_mul(4);
    expansion_bytes = expansion_bytes
        .saturating_add(mla_factor_bytes)
        .saturating_add(joined_conv_taps);

    // Recurrent DeltaNet state + conv ring + MLA latent KV cache + scratch.
    let recurrent_per_layer = spec.heads * spec.head_dim * spec.head_dim * 4
        + 3 * width * spec.conv_kernel.saturating_sub(1) * 4;
    let fixed_state = rda_layers.saturating_mul(recurrent_per_layer);
    let context_cells = u64::from(engine.context_limit.unwrap_or(INITIAL_CELLS as u32));
    let kv_bytes = context_cells.saturating_mul(RAON_KV_BYTES_PER_POSITION);
    let chunk = 64u64;
    let scratch_bytes = (chunk * spec.hidden * 8
        + chunk * 3 * width * 3
        + chunk * spec.dense_inter * 4
        + spec.vocab)
        * 4;

    Ok(RuntimeMemoryDemand {
        family: engine.family.clone(),
        referenced_files: resolved.unique_files,
        unique_file_bytes: resolved.unique_bytes,
        deduplicated_links: resolved.deduplicated_links,
        weights_device_bytes,
        expansion_and_repack_bytes: expansion_bytes,
        inference_state_bytes: fixed_state.saturating_add(kv_bytes),
        workspace_and_peak_bytes: scratch_bytes,
        persistent_and_staging_bytes: RAON_ASYNC_STAGE_BYTES.saturating_add(RAON_STEP_PARAMS_BYTES),
        host_pinned_and_staging_bytes: RAON_ASYNC_STAGE_BYTES,
        host_persistent_bytes: 0,
        headroom_bytes: DEVICE.raon_headroom,
    })
}

fn plan_q36_demand(engine: &EngineConfig, dense_only: bool) -> Result<RuntimeMemoryDemand, String> {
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
    let (dense_bytes, expert_bytes, expansion_bytes, largest_tensor) =
        account_gguf_split_tensors(header, Some(&dense_set), &[], false)
            .map_err(|e| map_eng_err(engine, e))?;

    let tiered = engine.qwen36.as_ref().and_then(|q| q.tiered);
    let (weights_device_bytes, host_spilled_experts, headroom_bytes) =
        if let Some(tiered_opts) = tiered {
            let total_experts = u64::from(QWEN3_6_35B_A3B.experts);
            let per_expert = expert_bytes.checked_div(total_experts).unwrap_or(0);
            let held_slots = match tiered_opts.slots {
                Some(SlotRequest::Exactly(n)) => u64::try_from(n).unwrap_or(total_experts),
                Some(SlotRequest::Fit) | None => 8u64.min(total_experts),
            };
            let tier_experts = per_expert.saturating_mul(held_slots);
            let spilled = expert_bytes.saturating_sub(tier_experts);
            (
                dense_bytes.saturating_add(tier_experts),
                spilled,
                DEVICE.expert_tier_headroom,
            )
        } else {
            (
                dense_bytes.saturating_add(expert_bytes),
                0,
                DEVICE.load_headroom,
            )
        };

    let kv_mode = match engine.qwen36.as_ref().and_then(|q| q.kv_dtype.as_deref()) {
        Some("f32" | "fp16") => KvDtype::F32,
        _ => KvDtype::Q8,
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
    let inference_state_bytes =
        delta_state.saturating_add(kv_per_pos.saturating_mul(u64::from(ctx)));
    let workspace_and_peak_bytes = DEVICE.part_charge.saturating_add(DEVICE.spare_min);
    let staging_peak = largest_tensor.min(DEVICE.part_charge);

    Ok(RuntimeMemoryDemand {
        family: engine.family.clone(),
        referenced_files: resolved.unique_files,
        unique_file_bytes: resolved.unique_bytes,
        deduplicated_links: resolved.deduplicated_links,
        weights_device_bytes,
        expansion_and_repack_bytes: expansion_bytes,
        inference_state_bytes,
        workspace_and_peak_bytes,
        persistent_and_staging_bytes: DEVICE
            .load_unplanned
            .saturating_add(largest_tensor.min(128 * MIB)),
        host_pinned_and_staging_bytes: host_spilled_experts.saturating_add(staging_peak),
        host_persistent_bytes: host_spilled_experts,
        headroom_bytes: headroom_bytes.saturating_add(DEVICE.admission_margin),
    })
}

/// Computes `(dense_bytes, expert_bytes, expansion_bytes, largest_tensor_bytes)` for a GGUF header.
///
/// When `dense_set` is `Some(set)`, matrices in `set` are sized with Q8_0 promotion; when `None`,
/// 2D plain-float matrices (except `output.weight` and excluded tensors) are promoted to Q8_0.
fn account_gguf_split_tensors(
    header: &GgufHeader,
    dense_set: Option<&HashSet<&str>>,
    excluded: &[&str],
    check_native: bool,
) -> Result<(u64, u64, u64, u64), EngError> {
    let mut dense_bytes = 0u64;
    let mut expert_bytes = 0u64;
    let mut expansion_bytes = 0u64;
    let mut largest_tensor = 0u64;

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
        if name.ends_with("_exps.weight") {
            expert_bytes = expert_bytes.saturating_add(dev);
        } else {
            dense_bytes = dense_bytes.saturating_add(dev);
        }
    }
    Ok((dense_bytes, expert_bytes, expansion_bytes, largest_tensor))
}

fn flash_next_exl3_state_bytes(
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
    let row = KvRowShape {
        heads_kv: u64::from(q.heads_kv),
        head_dim: u64::from(q.head_dim),
    };
    let kv_per_pos = KvFormat::F16.layer_position_bytes(row).unwrap_or(0);
    let qsa_kv = qsa_layers.saturating_mul(kv_per_pos).saturating_mul(ctx);
    let qsa_idx = QsaIndexerSpec::with_format(q.ratio, q.idx_dim, index_format)
        .ok()
        .map_or(0, |spec| {
            let per_layer =
                spec.index_key_bytes(ctx as usize)
                    .unwrap_or(0)
                    .saturating_add(spec.raw_ring_bytes().unwrap_or(0)) as u64;
            qsa_layers.saturating_mul(per_layer)
        });
    let delta_per_layer = (d.value_heads() * d.key_dim() * d.value_dim()
        + d.conv_dim() * d.conv_kernel().saturating_sub(1)) as u64
        * 4;
    let delta_state = delta_layers.saturating_mul(delta_per_layer);
    let ple = shape.ple.dims();
    let ple_ring = u64::try_from(shape.hyper.width()).unwrap_or(0)
        * u64::from(ple.conv_kernel.saturating_sub(1))
        * u64::from(ple.ngram)
        * 4;
    (
        qsa_kv
            .saturating_add(qsa_idx)
            .saturating_add(delta_state)
            .saturating_add(ple_ring),
        DEVICE.part_charge.saturating_add(DEVICE.spare_min),
    )
}

fn plan_flash_next_demand(engine: &EngineConfig) -> Result<RuntimeMemoryDemand, String> {
    let config_path = engine.model_dir.join("config.json");
    let index_path = engine.model_dir.join("model.safetensors.index.json");
    if config_path.is_file() && index_path.is_file() {
        let config_bytes = read_bounded_bytes(&config_path, CONFIG_JSON_LIMIT)
            .map_err(|e| map_eng_err(engine, e))?;
        let _exl3_cfg = crate::weights::exl3::Config::from_json(&config_bytes)
            .map_err(|e| map_eng_err(engine, e))?;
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

        let (expansion, trunk_bytes) = flash_next_pack_runtime_bytes(&engine.model_dir, &pack);
        let ctx = u64::from(engine.context_limit.unwrap_or(INITIAL_CELLS as u32));
        let index_format = QsaIndexFormat::from_env().map_err(|e| map_eng_err(engine, e))?;
        let (inference_state_bytes, workspace_and_peak_bytes) =
            flash_next_exl3_state_bytes(&config_bytes, ctx, index_format);

        return Ok(RuntimeMemoryDemand {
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
        });
    }

    // Flash-Next GGUF checkpoint (`qwen4exp`)
    let candidates = gguf_select::of_architecture(&engine.model_dir, FLASH_NEXT_GGUF_ARCHITECTURE)
        .map_err(|e| map_eng_err(engine, e))?;
    let selected = candidates
        .first()
        .ok_or_else(|| refuse_plan(engine, "no Flash-Next EXL3 pack or qwen4exp GGUF resolved"))?;
    let (weights, files) = resolve_single_or_split_gguf(&selected.path, default_gguf_limits())
        .map_err(|e| map_eng_err(engine, e))?;
    require_nonempty_files(engine, &files)?;
    let (trunk_bytes, expansion) = sum_non_expert_gguf_bytes(weights.header());

    Ok(RuntimeMemoryDemand {
        family: engine.family.clone(),
        referenced_files: files.unique_files,
        unique_file_bytes: files.unique_bytes,
        deduplicated_links: files.deduplicated_links,
        weights_device_bytes: trunk_bytes,
        expansion_and_repack_bytes: expansion,
        inference_state_bytes: DEVICE.spare_min,
        workspace_and_peak_bytes: DEVICE.part_charge,
        persistent_and_staging_bytes: DEVICE.load_unplanned,
        host_pinned_and_staging_bytes: files.unique_bytes.min(DEVICE.part_charge),
        host_persistent_bytes: 0,
        headroom_bytes: DEVICE.load_headroom,
    })
}

fn flash_next_pack_runtime_bytes(_dir: &Path, pack: &IndexedSafetensorsPlan) -> (u64, u64) {
    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    if let Ok(ckpt) = crate::weights::exl3::Checkpoint::open(_dir)
        && let Ok(report) = flash_next::inspect_flash_pack(&ckpt.source, &ckpt.model_config)
    {
        let trunk = report.device_bytes;
        let expansion = trunk.saturating_sub(pack.payload_bytes);
        return (expansion, trunk);
    }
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

struct FlintHeaderKv {
    full_layers: u64,
    swa_layers: u64,
    heads_kv: u64,
    head_dim: u64,
    sliding_window: u64,
    context: u64,
}

fn read_flint_header_kv(weights: &GgufWeights) -> Result<FlintHeaderKv, EngError> {
    let header = weights.header();
    let u32_key = |suffix: &str| -> Result<u64, EngError> {
        let key = format!("{FLINT_GGUF_ARCHITECTURE}.{suffix}");
        header
            .meta_u32(&key)
            .map(u64::from)
            .filter(|&v| v > 0)
            .ok_or_else(|| {
                EngError::Checkpoint(format!("flint: {key} is missing, zero, or not u32"))
            })
    };
    let block_count = u32_key("block_count")? as usize;
    let heads_kv = u32_key("attention.head_count_kv")?;
    let head_dim = u32_key("attention.key_length")?;
    let context = u32_key("context_length")?;

    let pattern_key = format!("{FLINT_GGUF_ARCHITECTURE}.attention.sliding_window_pattern");
    let Some(MetaValue::Array(arr)) = header.meta(&pattern_key) else {
        return Err(EngError::Checkpoint(format!(
            "flint: {pattern_key} is missing or not an array"
        )));
    };
    if arr.elem_type != 7 || arr.len as usize != block_count {
        return Err(EngError::Checkpoint(format!(
            "flint: {pattern_key} must be bool[{block_count}] (got elem_type={}, len={})",
            arr.elem_type, arr.len
        )));
    }
    let span =
        usize::try_from(arr.byte_range.end.saturating_sub(arr.byte_range.start)).map_err(|_| {
            EngError::Checkpoint("flint: sliding_window_pattern range overflows".into())
        })?;
    if span != block_count {
        return Err(EngError::Checkpoint(format!(
            "flint: {pattern_key} byte length {span} differs from {block_count}"
        )));
    }
    let mut flags = vec![0u8; span];
    weights.read_header_range(arr.byte_range.start, &mut flags)?;
    let swa_layers = flags.iter().filter(|&&b| b != 0).count() as u64;
    let full_layers = (block_count as u64).saturating_sub(swa_layers);
    let sliding_window = if swa_layers > 0 {
        u32_key("attention.sliding_window")?
    } else {
        header
            .meta_u32(&format!(
                "{FLINT_GGUF_ARCHITECTURE}.attention.sliding_window"
            ))
            .map_or(0, u64::from)
    };
    Ok(FlintHeaderKv {
        full_layers,
        swa_layers,
        heads_kv,
        head_dim,
        sliding_window,
        context,
    })
}

fn adjust_expert_bytes_with(
    expert_bytes: u64,
    moe_cfg: &MoeEvictConfig,
    host_spill: Option<u64>,
) -> (u64, u64) {
    if moe_cfg.enable_override == Some(true) {
        let evict_pct = u64::from(moe_cfg.max_evict_pct.min(HARD_MAX_EVICT_PCT));
        let evict_cap = expert_bytes.saturating_mul(evict_pct) / 100;
        let spilled = match host_spill {
            Some(spill) => spill.max(evict_cap).min(expert_bytes),
            None => evict_cap,
        };
        let kept = expert_bytes.saturating_sub(spilled);
        return (kept, spilled);
    }
    match host_spill {
        Some(spill) => {
            let kept = expert_bytes.saturating_sub(spill);
            (kept, expert_bytes.saturating_sub(kept))
        }
        None => (expert_bytes, 0),
    }
}

fn adjust_expert_bytes_for_env(
    expert_bytes: u64,
    override_env_vars: &[&str],
) -> Result<(u64, u64), EngError> {
    let moe_cfg = MoeEvictConfig::from_env()?;
    let (host_spill, _) =
        resolve_host_expert_bytes_override(override_env_vars, |var| std::env::var_os(var))?;
    Ok(adjust_expert_bytes_with(expert_bytes, &moe_cfg, host_spill))
}

fn embed_table_keep_free_bytes(header: &GgufHeader) -> u64 {
    let base = DEVICE
        .runtime_overhead_floor
        .max(DEVICE.embedding_table_reserve);
    let table_bytes = header
        .tensor("token_embd.weight")
        .filter(|t| t.ggml_type().is_plain_float() || t.ggml_type().has_native_kernel())
        .map_or(0, |t| t.byte_len());
    base.saturating_add(table_bytes)
}

fn plan_flint_demand(engine: &EngineConfig) -> Result<RuntimeMemoryDemand, String> {
    if has_gguf_checkpoint(&engine.model_dir) {
        if !cfg!(any(
            test,
            all(feature = "native-cuda", target_os = "linux"),
            all(
                feature = "native-metal",
                target_os = "macos",
                target_arch = "aarch64"
            )
        )) {
            return Err(refuse_plan(
                engine,
                "Flint GGUF requires --features native-cuda on Linux or --features native-metal on Apple Silicon",
            ));
        }
        let candidates = gguf_select::of_architecture(&engine.model_dir, FLINT_GGUF_ARCHITECTURE)
            .map_err(|e| map_eng_err(engine, e))?;
        let selected = candidates
            .first()
            .ok_or_else(|| refuse_plan(engine, "no valid Flint GGUF checkpoint resolved"))?;
        let (weights, files) =
            resolve_single_or_split_gguf_any_type(&selected.path, flint_gguf_limits())
                .map_err(|e| map_eng_err(engine, e))?;
        require_nonempty_files(engine, &files)?;

        let kv_geom = read_flint_header_kv(&weights).map_err(|e| map_eng_err(engine, e))?;
        let header = weights.header();
        let (dense_bytes, expert_bytes, expansion_bytes, _largest) =
            account_gguf_split_tensors(header, None, &[], false)
                .map_err(|e| map_eng_err(engine, e))?;
        let (kept_experts, spilled_experts) = adjust_expert_bytes_for_env(
            expert_bytes,
            &["FIFI_HOST_EXPERT_BYTES", "FIFI_FLINT_HOST_EXPERT_BYTES"],
        )
        .map_err(|e| map_eng_err(engine, e))?;

        let row = KvRowShape {
            heads_kv: kv_geom.heads_kv,
            head_dim: kv_geom.head_dim,
        };
        let layer_per_pos = KvFormat::F16
            .layer_position_bytes(row)
            .map_err(|e| map_eng_err(engine, e))?;
        let target_ctx =
            u64::from(engine.context_limit.unwrap_or(INITIAL_CELLS as u32)).min(kv_geom.context);
        let swa_slots = kv_geom
            .sliding_window
            .saturating_add(u64::from(DEFAULT_CHUNK_ROWS));
        let swa_bytes = kv_geom
            .swa_layers
            .saturating_mul(swa_slots)
            .saturating_mul(layer_per_pos);
        let full_kv_bytes = kv_geom
            .full_layers
            .saturating_mul(target_ctx)
            .saturating_mul(layer_per_pos);
        let keep_free = embed_table_keep_free_bytes(header);

        return Ok(RuntimeMemoryDemand {
            family: engine.family.clone(),
            referenced_files: files.unique_files,
            unique_file_bytes: files.unique_bytes,
            deduplicated_links: files.deduplicated_links,
            weights_device_bytes: dense_bytes.saturating_add(kept_experts),
            expansion_and_repack_bytes: expansion_bytes,
            inference_state_bytes: swa_bytes.saturating_add(full_kv_bytes),
            workspace_and_peak_bytes: DEVICE.spare_min,
            persistent_and_staging_bytes: keep_free
                .saturating_add(DEVICE.load_unplanned)
                .saturating_add(DEVICE.uncertainty_band),
            host_pinned_and_staging_bytes: spilled_experts.saturating_add(DEVICE.part_charge),
            host_persistent_bytes: spilled_experts,
            headroom_bytes: DEVICE.flint_headroom.max(DEVICE.load_headroom),
        });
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
    // MiniCPM5 streams `token_embd.weight` from host storage via `FileEmbedding` and uploads all
    // transformer layers + `output_norm.weight` + `output.weight` to CUDA (`minicpm5/step.rs`).
    let (dense_bytes, expert_bytes, expansion_bytes, _) =
        account_gguf_split_tensors(header, None, &["token_embd.weight"], true)
            .map_err(|e| map_eng_err(engine, e))?;
    let host_spill = resolve_host_expert_bytes_override(&["FIFI_HOST_EXPERT_BYTES"], |var| {
        std::env::var_os(var)
    })
    .map_err(|e| map_eng_err(engine, e))?
    .0;
    let kept_experts = match host_spill {
        Some(spill) => expert_bytes.saturating_sub(spill),
        None => expert_bytes,
    };
    let spilled_experts = expert_bytes.saturating_sub(kept_experts);

    let bytes_per_cell = (spec.layers as u64)
        .saturating_mul(spec.kv_heads)
        .saturating_mul(spec.head_dim)
        .saturating_mul(4);
    let ctx = u64::from(engine.context_limit.unwrap_or(INITIAL_CELLS as u32)).min(spec.context);
    let kv_bytes = bytes_per_cell.saturating_mul(ctx);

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
        host_pinned_and_staging_bytes: spilled_experts
            .saturating_add(files.unique_bytes.min(DEVICE.part_charge)),
        host_persistent_bytes: spilled_experts,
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

fn plan_sensenova_demand(engine: &EngineConfig) -> Result<RuntimeMemoryDemand, String> {
    let cuda_enabled = std::env::var("FIFI_SENSENOVA_CUDA").is_ok_and(|v| v == "1");
    plan_sensenova_demand_with(engine, cuda_enabled)
}

fn plan_sensenova_demand_with(
    engine: &EngineConfig,
    cuda_enabled: bool,
) -> Result<RuntimeMemoryDemand, String> {
    let path =
        sensenova::serve::select_gguf(&engine.model_dir).map_err(|e| map_eng_err(engine, e))?;
    let (weights, files) = resolve_single_or_split_gguf_any_type(&path, default_gguf_limits())
        .map_err(|e| map_eng_err(engine, e))?;
    require_nonempty_files(engine, &files)?;
    let header = weights.header();
    let (total_weight_bytes, _, expansion, _) =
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

    Ok(RuntimeMemoryDemand {
        family: engine.family.clone(),
        referenced_files: files.unique_files.clone(),
        unique_file_bytes: files.unique_bytes,
        deduplicated_links: files.deduplicated_links,
        weights_device_bytes: total_weight_bytes,
        expansion_and_repack_bytes: expansion,
        inference_state_bytes: 0,
        workspace_and_peak_bytes: DEVICE.spare_min,
        persistent_and_staging_bytes: DEVICE.load_unplanned,
        host_pinned_and_staging_bytes: files.unique_bytes.min(DEVICE.part_charge),
        host_persistent_bytes: 0,
        headroom_bytes: DEVICE.load_headroom,
    })
}

fn sensenova_cuda_kv_and_recurrent(
    shape: &sensenova::weights::LoopShape,
    plan: &sensenova::LoopPlan,
    ctx: u64,
    q8_kv: bool,
) -> Result<(u64, u64), EngError> {
    let delta_slots = plan.recurrent.iter().filter(|&&is_rec| is_rec).count() as u64;
    let attend_slots = plan.recurrent.iter().filter(|&&is_rec| !is_rec).count() as u64;
    let kv_format = if q8_kv {
        KvFormat::Int8 {
            group: 32,
            scale_bytes: 2,
        }
    } else {
        KvFormat::F16
    };
    let row = KvRowShape {
        heads_kv: shape.heads_kv as u64,
        head_dim: shape.head_dim as u64,
    };
    let per_slot_per_pos = kv_format.layer_position_bytes(row)?;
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
    let default_q8 = shape.heads_q == 16 && shape.heads_kv == 4 && shape.head_dim == 256;
    let q8_kv =
        step_q8_kv_enabled_with_default(shape.heads_q, shape.heads_kv, shape.head_dim, default_q8);
    let ctx =
        u64::from(engine.context_limit.unwrap_or(INITIAL_CELLS as u32)).min(shape.context as u64);
    let (kv_bytes, recurrent_bytes) = sensenova_cuda_kv_and_recurrent(shape, plan, ctx, q8_kv)
        .map_err(|e| map_eng_err(engine, e))?;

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
        host_pinned_and_staging_bytes: files.unique_bytes.min(DEVICE.part_charge),
        host_persistent_bytes: 0,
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
        let mut out = b"GGUF".to_vec();
        out.extend_from_slice(&3u32.to_le_bytes()); // v3
        out.extend_from_slice(&2u64.to_le_bytes()); // 2 tensors
        out.extend_from_slice(&8u64.to_le_bytes()); // 8 kv entries

        let push_str = |buf: &mut Vec<u8>, s: &str| {
            buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
            buf.extend_from_slice(s.as_bytes());
        };
        let push_kv_u32 = |buf: &mut Vec<u8>, k: &str, v: u32| {
            push_str(buf, k);
            buf.extend_from_slice(&4u32.to_le_bytes());
            buf.extend_from_slice(&v.to_le_bytes());
        };

        push_str(&mut out, "general.architecture");
        out.extend_from_slice(&8u32.to_le_bytes());
        push_str(&mut out, "flint");

        push_kv_u32(&mut out, "general.alignment", 32);
        push_kv_u32(&mut out, "flint.block_count", is_swa.len() as u32);
        push_kv_u32(&mut out, "flint.attention.head_count_kv", 4);
        push_kv_u32(&mut out, "flint.attention.key_length", 128);
        push_kv_u32(&mut out, "flint.attention.sliding_window", 512);
        push_kv_u32(&mut out, "flint.context_length", 32_768);

        push_str(&mut out, "flint.attention.sliding_window_pattern");
        out.extend_from_slice(&9u32.to_le_bytes()); // ARRAY
        out.extend_from_slice(&7u32.to_le_bytes()); // BOOL
        out.extend_from_slice(&(is_swa.len() as u64).to_le_bytes());
        for &flag in is_swa {
            out.push(u8::from(flag));
        }

        // Tensor 0: blk.0.attn_q.weight [dense_cols, 1] F16 -> promoted to Q8_0 (34 bytes per 32)
        push_str(&mut out, "blk.0.attn_q.weight");
        out.extend_from_slice(&2u32.to_le_bytes());
        out.extend_from_slice(&(dense_cols as u64).to_le_bytes());
        out.extend_from_slice(&1u64.to_le_bytes());
        out.extend_from_slice(&GgufType::F16.id().to_le_bytes());
        out.extend_from_slice(&0u64.to_le_bytes());

        let t0_bytes = ((dense_cols * 2) as u64).next_multiple_of(32);
        // Tensor 1: blk.0.ffn_gate_exps.weight [expert_cols, 1] Q4_K (144 B per 256)
        push_str(&mut out, "blk.0.ffn_gate_exps.weight");
        out.extend_from_slice(&2u32.to_le_bytes());
        out.extend_from_slice(&(expert_cols as u64).to_le_bytes());
        out.extend_from_slice(&1u64.to_le_bytes());
        out.extend_from_slice(&GgufType::Q4K.id().to_le_bytes());
        out.extend_from_slice(&t0_bytes.to_le_bytes());

        while !out.len().is_multiple_of(32) {
            out.push(0);
        }
        let t1_bytes = (expert_cols / 256) * 144;
        out.resize(out.len() + t0_bytes as usize + t1_bytes, 0);
        fs::write(path, out).unwrap();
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
        // 16384 F16 elems = 32768 bytes (< SMALL_VECTOR_BYTES 1 MiB) -> expands 2x to F32 on device!
        write_minimal_sensenova_gguf(&gguf, 16_384);
        // Unrelated files in the same directory are excluded.
        fs::write(
            dir.path().join("extraneous.bin"),
            vec![1u8; 16 * 1024 * 1024],
        )
        .unwrap();

        let engine = test_engine("sense", "sensenova", dir.path().to_path_buf());
        let demand =
            plan_runtime_memory_demand_with_sensenova(&engine, false).expect("valid gguf resolves");
        assert_eq!(demand.referenced_files.len(), 1);
        assert_eq!(demand.unique_file_bytes, fs::metadata(&gguf).unwrap().len());
        // Expansion (+32768 B for small F16->F32) + headroom + unplanned >> raw file bytes!
        assert!(demand.expansion_and_repack_bytes > 0);
        assert!(demand.total_device_bytes() > demand.unique_file_bytes);
        assert!(demand.required_mib() >= (DEVICE.load_headroom / MIB));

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
        plan_sensenova_demand_with(engine, cuda_enabled)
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

        // `FIFI_MOE_EVICT` never assumes 100% expert offload (respects `MoeEvictConfig::max_evict_pct` <= 50%).
        let default_evict = MoeEvictConfig {
            enable_override: Some(true),
            ..MoeEvictConfig::default()
        };
        assert_eq!(
            adjust_expert_bytes_with(1_000, &default_evict, None),
            (750, 250)
        );
        let max50_evict = MoeEvictConfig {
            enable_override: Some(true),
            max_evict_pct: 90,
            ..MoeEvictConfig::default()
        };
        assert_eq!(
            adjust_expert_bytes_with(1_000, &max50_evict, None),
            (500, 500)
        );
    }

    #[test]
    fn minicpm5_parts_size_kv_and_exclude_host_embedding() {
        let dir = tempfile::tempdir().unwrap();
        let gguf = dir.path().join("mini.gguf");
        write_minimal_sensenova_gguf(&gguf, 16_384);
        let weights = GgufWeights::open_any_type(&gguf, default_gguf_limits(), None).unwrap();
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
        let shape = sensenova::weights::LoopShape {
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
        let (kv_q8, rec_q8) = sensenova_cuda_kv_and_recurrent(&shape, &plan, 4096, true).unwrap();
        let (kv_f16, rec_f16) =
            sensenova_cuda_kv_and_recurrent(&shape, &plan, 4096, false).unwrap();
        assert_eq!(rec_q8, rec_f16);
        assert!(rec_q8 > 0 && delta_slots > 0);
        // Q8 Int8G32 per plane: 4*256 + 4*(256/32)*2 = 1088 B -> 2176 B/slot/pos.
        assert_eq!(kv_q8, attend_slots * 2176 * 4096);
        // F16 per plane: 4*256*2 = 2048 B -> 4096 B/slot/pos.
        assert_eq!(kv_f16, attend_slots * 4096 * 4096);
    }

    #[test]
    fn flash_next_exl3_pack_deduplicates_ngram_symlink_and_excludes_extra_files() {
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
        let demand = plan_runtime_memory_demand(&engine).expect("flash pack resolves");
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
          "quantization_config":{"quant_method":"exl3","version":"1.4.9"},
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
        let (f32_state, ws) = flash_next_exl3_state_bytes(full_cfg, 4096, QsaIndexFormat::F32);
        let (q8_state, _) = flash_next_exl3_state_bytes(full_cfg, 4096, QsaIndexFormat::Int8G32);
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
}
