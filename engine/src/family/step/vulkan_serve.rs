//! Library-side Vulkan serving helpers over [`crate::family::mem::resource_ledger::ResourceLedger`],
//! [`crate::family::mem::host_ledger::HostLedger`], and [`crate::family::executor::SerialDecode`].
//!
//! All admission checks reuse [`crate::family::mem::DEVICE`] and [`HostFacts`]. No parallel
//! resource ledger or server dependency exists in this module.

use std::path::Path;
use std::sync::Arc;

use crate::EngError;
use crate::family::mem::DEVICE;
use crate::family::mem::HostFacts;
use crate::family::mem::resource_ledger::{
    CommittedAllocation, PhysicalMemoryDomain, ProductionLedgerTopology, ResourceCategory,
    ResourceLedger, ResourceOwnerId, ResourceOwnerKind, StepLayoutLedgerInput,
};
use crate::family::step::layout::StepStateLayout;
use crate::sched::worker::{Engine, ReadyNote};
use crate::tokenizer::TokenizerBundle;

#[cfg(feature = "native-vulkan")]
use crate::family::executor::SerialDecode;
#[cfg(feature = "native-vulkan")]
use crate::family::mem::host_ledger::HostLedger;
#[cfg(feature = "native-vulkan")]
use crate::family::step::vulkan_runner::{VulkanStepRunner, VulkanTokenStepper};
#[cfg(feature = "native-vulkan")]
use crate::kernels::vulkan::VulkanContext;
#[cfg(feature = "native-vulkan")]
use crate::tokenizer::protocol::ChatProtocol;

/// Canonical family name for opt-in dense GGUF serving on Vulkan.
pub const FAMILY: &str = "vulkan_dense";

/// Default context limit in tokens for `vulkan_dense` serving.
pub const DEFAULT_CONTEXT_LIMIT: u32 = 4096;

/// Maximum context limit in tokens accepted by `vulkan_dense` serving.
pub const MAX_CONTEXT_LIMIT: u32 = 32_768;

/// Maximum GGUF header bytes inspected for protocol detection (128 MiB).
#[cfg(feature = "native-vulkan")]
const GGUF_HEADER_LIMIT_BYTES: u64 = 128 << 20;

/// Default prompt prefill chunk size in tokens for dense Vulkan serving.
pub(crate) const VULKAN_DEFAULT_PREFILL_CHUNK: usize = 64;

/// Maximum prompt prefill chunk size in tokens admitted by dense Vulkan serving.
pub(crate) const VULKAN_MAX_PREFILL_CHUNK: usize = 256;

/// Physical memory topology classification for a Vulkan device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum VulkanMemoryKind {
    /// Dedicated device-local VRAM separate from host RAM.
    Discrete,
    /// Shared physical memory pool used by integrated, virtual, or CPU devices.
    Unified,
}

impl VulkanMemoryKind {
    /// Returns the primary accelerator [`PhysicalMemoryDomain`] for this memory class.
    pub(crate) const fn device_domain(self) -> PhysicalMemoryDomain {
        match self {
            Self::Discrete => PhysicalMemoryDomain::DiscreteDevice,
            Self::Unified => PhysicalMemoryDomain::UnifiedMemory,
        }
    }

    /// Returns the [`PhysicalMemoryDomain`] that holds host staging buffers.
    pub(crate) const fn staging_domain(self) -> PhysicalMemoryDomain {
        match self {
            Self::Discrete => PhysicalMemoryDomain::HostRam,
            Self::Unified => PhysicalMemoryDomain::UnifiedMemory,
        }
    }
}

/// Memory footprint summary for one Vulkan runner instance.
///
/// On unified and CPU devices, `device_local_bytes` is the reported accelerator ceiling. Do not
/// add `host_visible_heap_bytes` to `device_local_bytes`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct VulkanMemorySummary {
    pub(crate) kind: VulkanMemoryKind,
    pub(crate) device_local_bytes: u64,
    pub(crate) weights_bytes: u64,
    pub(crate) kv_bytes: u64,
    pub(crate) workspace_bytes: u64,
    pub(crate) host_staging_bytes: u64,
}

impl VulkanMemorySummary {
    /// Returns total device-side bytes for weights, KV planes, and workspace scratch.
    pub(crate) const fn device_used_bytes(self) -> u64 {
        self.weights_bytes
            .saturating_add(self.kv_bytes)
            .saturating_add(self.workspace_bytes)
    }
}

/// RAII handle holding authoritative [`ResourceLedger`] commitments for one Vulkan runner.
#[derive(Debug)]
pub(crate) struct VulkanLedgerCommitments {
    owner: ResourceOwnerId,
    _weights: CommittedAllocation,
    _workspace: CommittedAllocation,
    _staging: CommittedAllocation,
}

impl VulkanLedgerCommitments {
    /// Returns the registered owner identifier inside the authoritative [`ResourceLedger`].
    #[cfg(test)]
    pub(crate) const fn owner(&self) -> ResourceOwnerId {
        self.owner
    }
}

fn bytes_to_gib(bytes: u64) -> f64 {
    bytes as f64 / (1024.0 * 1024.0 * 1024.0)
}

/// Resolves and checks the prompt prefill chunk size against `context_limit`.
///
/// # Errors
///
/// Returns [`EngError::BadRequest`] for a zero `context_limit`, zero chunk, or chunk above
/// [`VULKAN_MAX_PREFILL_CHUNK`].
pub(crate) fn resolve_vulkan_prefill_chunk(
    requested: Option<usize>,
    context_limit: usize,
) -> Result<usize, EngError> {
    if context_limit == 0 {
        return Err(EngError::BadRequest(
            "vulkan serving requires context_limit above zero".to_owned(),
        ));
    }
    let chunk = match requested {
        None => VULKAN_DEFAULT_PREFILL_CHUNK.min(context_limit),
        Some(0) => {
            return Err(EngError::BadRequest(
                "vulkan prefill chunk must be above zero".to_owned(),
            ));
        }
        Some(value) if value > VULKAN_MAX_PREFILL_CHUNK => {
            return Err(EngError::BadRequest(format!(
                "vulkan prefill chunk {value} exceeds maximum {VULKAN_MAX_PREFILL_CHUNK}"
            )));
        }
        Some(value) => value.min(context_limit),
    };
    Ok(chunk)
}

/// Checks device and host admission for `summary` using [`DEVICE`] and `host_facts`.
///
/// Discrete devices check device-local bytes against `device_local_bytes` and admit host staging
/// through `host_facts`. Unified devices check the combined footprint against both `host_facts`
/// and `device_local_bytes` without double-counting pools.
///
/// # Errors
///
/// Returns [`EngError::MemoryPlan`] for any footprint above the available budget.
pub(crate) fn check_vulkan_memory_admission(
    family: &str,
    summary: &VulkanMemorySummary,
    host_facts: &HostFacts,
    cache_rows: usize,
) -> Result<(), EngError> {
    let margin = DEVICE.admission_margin;
    let device_used = summary.device_used_bytes();
    match summary.kind {
        VulkanMemoryKind::Discrete => {
            let required = device_used.saturating_add(margin);
            if summary.device_local_bytes > 0 && required > summary.device_local_bytes {
                return Err(EngError::MemoryPlan(format!(
                    "{family} vulkan: cache_rows={cache_rows} requires {:.2} GiB (weights {:.2} GiB + KV {:.2} GiB + workspace {:.2} GiB + {:.2} GiB margin) above device VRAM {:.2} GiB",
                    bytes_to_gib(required),
                    bytes_to_gib(summary.weights_bytes),
                    bytes_to_gib(summary.kv_bytes),
                    bytes_to_gib(summary.workspace_bytes),
                    bytes_to_gib(margin),
                    bytes_to_gib(summary.device_local_bytes),
                )));
            }
            host_facts.admit_payload(summary.host_staging_bytes, "vulkan host staging")
        }
        VulkanMemoryKind::Unified => {
            let combined = device_used.saturating_add(summary.host_staging_bytes);
            let required = combined.saturating_add(margin);
            if summary.device_local_bytes > 0 && required > summary.device_local_bytes {
                return Err(EngError::MemoryPlan(format!(
                    "{family} vulkan: cache_rows={cache_rows} requires {:.2} GiB (weights {:.2} GiB + KV {:.2} GiB + workspace {:.2} GiB + staging {:.2} GiB + {:.2} GiB margin) above unified limit {:.2} GiB",
                    bytes_to_gib(required),
                    bytes_to_gib(summary.weights_bytes),
                    bytes_to_gib(summary.kv_bytes),
                    bytes_to_gib(summary.workspace_bytes),
                    bytes_to_gib(summary.host_staging_bytes),
                    bytes_to_gib(margin),
                    bytes_to_gib(summary.device_local_bytes),
                )));
            }
            host_facts.admit_payload(combined, "vulkan unified footprint")
        }
    }
}

/// Builds an authoritative [`ResourceLedger`] and records Vulkan weights, workspace, staging,
/// and KV layout commitments.
///
/// Expects pre-allocation `host_facts` and `summary.device_local_bytes` so discrete and unified
/// pools record each allocation once without double-counting external usage. Dropping the returned
/// [`VulkanLedgerCommitments`] releases the committed allocations from the ledger. Each runner
/// expects its own dedicated ledger (`active_sessions: 1`).
///
/// # Errors
///
/// Returns [`EngError`] for an invalid [`StepStateLayout`] metric computation.
pub(crate) fn build_vulkan_resource_ledger(
    summary: &VulkanMemorySummary,
    host_facts: &HostFacts,
    layout: &StepStateLayout,
    populated_rows: usize,
) -> Result<(Arc<ResourceLedger>, VulkanLedgerCommitments), EngError> {
    let margin = DEVICE.admission_margin;
    let topology = match summary.kind {
        VulkanMemoryKind::Discrete => ProductionLedgerTopology::Discrete {
            facts: host_facts,
            device_capacity_bytes: summary.device_local_bytes,
            device_free_bytes: summary.device_local_bytes,
            device_static_reserve_bytes: margin,
        },
        VulkanMemoryKind::Unified => ProductionLedgerTopology::Unified {
            facts: host_facts,
            dynamic_available_bytes: Some(host_facts.budget()),
            working_set_ceiling_bytes: (summary.device_local_bytes > 0)
                .then_some(summary.device_local_bytes),
            accelerator_static_reserve_bytes: margin,
        },
    };
    let ledger = Arc::new(ResourceLedger::from_production_topology(topology));
    let owner = ledger.register_owner(ResourceOwnerKind::Engine, "vulkan-dense");
    let dev_domain = summary.kind.device_domain();
    let staging_domain = summary.kind.staging_domain();
    let weights = ledger.record_committed(
        owner,
        dev_domain,
        ResourceCategory::DenseWeights,
        summary.weights_bytes,
    );
    let workspace = ledger.record_committed(
        owner,
        dev_domain,
        ResourceCategory::ExecutionWorkspace,
        summary.workspace_bytes,
    );
    let staging = ledger.record_committed(
        owner,
        staging_domain,
        ResourceCategory::StagingBuffers,
        summary.host_staging_bytes,
    );
    ledger.record_step_state_layout(StepLayoutLedgerInput {
        domain: dev_domain,
        layout,
        populated_rows,
        active_sessions: 1,
        warm_idle_sessions: 0,
    })?;
    Ok((
        ledger,
        VulkanLedgerCommitments {
            owner,
            _weights: weights,
            _workspace: workspace,
            _staging: staging,
        },
    ))
}

/// Maps a Vulkan physical device type to its [`VulkanMemoryKind`].
#[cfg(feature = "native-vulkan")]
pub(crate) fn memory_kind_for_device_type(
    device_type: ash::vk::PhysicalDeviceType,
) -> VulkanMemoryKind {
    match device_type {
        ash::vk::PhysicalDeviceType::DISCRETE_GPU => VulkanMemoryKind::Discrete,
        _ => VulkanMemoryKind::Unified,
    }
}

/// Opens a standalone [`SerialDecode`] over [`VulkanStepRunner`] backed by the authoritative
/// [`HostLedger`] load window and [`ResourceLedger`].
///
/// # Errors
///
/// Returns [`EngError::BadRequest`] for invalid context or chunk settings,
/// [`EngError::MemoryPlan`] for failed host or device admission, and
/// [`EngError::Checkpoint`] or [`EngError::Backend`] for model or Vulkan errors.
#[cfg(feature = "native-vulkan")]
pub(crate) fn open_vulkan_serial_decode(
    ctx: VulkanContext,
    path: &Path,
    eos: Vec<u32>,
    sampler_vocab: usize,
    context_limit: usize,
    max_chunk: Option<usize>,
) -> Result<SerialDecode<VulkanTokenStepper>, EngError> {
    let _load_guard = HostLedger::begin_load();
    let chunk = resolve_vulkan_prefill_chunk(max_chunk, context_limit)?;
    let cache_rows = context_limit;
    let host_facts = HostFacts::read("vulkan step", "vulkan step")?;
    let (est_family, estimated) =
        VulkanStepRunner::estimate_gguf_memory_summary(&ctx, path, cache_rows, chunk)?;
    check_vulkan_memory_admission(est_family, &estimated, &host_facts, cache_rows)?;
    let runner = VulkanStepRunner::open_gguf(ctx, path, cache_rows, chunk)?;
    let (ledger, commitments) = build_vulkan_resource_ledger(
        &runner.memory_summary(),
        &host_facts,
        runner.state_layout(),
        0,
    )?;
    let stepper = VulkanTokenStepper::new(runner)
        .with_ledger(Arc::clone(&ledger))
        .with_commitments(commitments);
    Ok(SerialDecode::new(stepper, eos, sampler_vocab, context_limit).with_resource_ledger(ledger))
}

/// Checks build feature and context bounds for `vulkan_dense`.
///
/// # Errors
///
/// Returns [`EngError::BadRequest`] for builds without `native-vulkan` or invalid context limits.
pub fn check_vulkan_dense_backend(context_limit: Option<u32>) -> Result<(), EngError> {
    if !cfg!(feature = "native-vulkan") {
        return Err(EngError::BadRequest(
            "engine config: vulkan_dense requires --features native-vulkan".to_owned(),
        ));
    }
    if let Some(limit) = context_limit
        && !(2..=MAX_CONTEXT_LIMIT).contains(&limit)
    {
        return Err(EngError::BadRequest(format!(
            "engine config: vulkan_dense context_limit must be between 2 and {MAX_CONTEXT_LIMIT}, found {limit}"
        )));
    }
    Ok(())
}

#[cfg(feature = "native-vulkan")]
fn load_bundle_with_protocol(
    gguf_path: &Path,
    tokenizer_dir: &Path,
    protocol: ChatProtocol,
) -> Result<TokenizerBundle, EngError> {
    if tokenizer_dir.as_os_str().is_empty() {
        crate::tokenizer::gguf::bundle_from_lone_gguf_for(gguf_path, protocol)
    } else if crate::family::gguf_select::is_gguf_file(tokenizer_dir) {
        crate::tokenizer::gguf::bundle_from_lone_gguf_for(tokenizer_dir, protocol)
    } else {
        TokenizerBundle::load_observed_for(tokenizer_dir, protocol)
    }
}

#[cfg(any(test, feature = "native-vulkan"))]
fn is_non_thinking_qwen_template_error(err: &EngError) -> bool {
    matches!(
        err,
        EngError::Checkpoint(msg)
            if msg == "qwen protocol chat template produced identical output for thinking on and off"
                || (msg.starts_with("qwen protocol chat template ")
                    && ((msg.contains("does not honor open suffix ")
                        && msg.ends_with(" under thinking toggle"))
                        || ((msg.contains("does not emit ") || msg.contains("still emits "))
                            && (msg.ends_with(" when thinking is on")
                                || msg.ends_with(" when thinking is off")))))
                || (msg.starts_with("qwen protocol requires token ")
                    && msg.ends_with(" in the tokenizer vocabulary"))
    )
}

#[cfg(feature = "native-vulkan")]
fn load_vulkan_bundle(
    gguf_path: &Path,
    tokenizer_dir: &Path,
    arch: &str,
) -> Result<TokenizerBundle, EngError> {
    if matches!(arch, "qwen2" | "qwen3" | "qwen3vl") {
        match load_bundle_with_protocol(gguf_path, tokenizer_dir, crate::family::QWEN_PROTOCOL) {
            Ok(bundle) => return Ok(bundle),
            Err(err) if is_non_thinking_qwen_template_error(&err) => {
                tracing::warn!(
                    arch,
                    reason = %err.describe(),
                    "vulkan_dense: falling back from QWEN_PROTOCOL to ChatProtocol::GENERIC for non-thinking template"
                );
                return load_bundle_with_protocol(gguf_path, tokenizer_dir, ChatProtocol::GENERIC);
            }
            Err(err) => return Err(err),
        }
    }
    load_bundle_with_protocol(gguf_path, tokenizer_dir, ChatProtocol::GENERIC)
}

/// Starts an opt-in dense GGUF Vulkan engine over [`open_vulkan_serial_decode`] and
/// [`crate::family::engine_announce::spawn_planned_engine`].
///
/// Concurrency is currently one session (`SerialDecode`) pending pooled Vulkan session support.
///
/// # Errors
///
/// Returns [`EngError`] for missing features, invalid model or tokenizer paths, admission
/// failures, or Vulkan initialization errors.
#[cfg(feature = "native-vulkan")]
pub fn start_vulkan_dense_entry(
    model_dir: &Path,
    tokenizer_dir: &Path,
    context_limit: Option<u32>,
    ready_note: ReadyNote,
) -> Result<(Engine, TokenizerBundle, u32), EngError> {
    use crate::family::engine_announce::spawn_planned_engine;
    use crate::family::gguf_model::read_architecture;
    use crate::family::gguf_select;
    use crate::family::session::DecodeSession;

    check_vulkan_dense_backend(context_limit)?;
    let gguf_path = if gguf_select::is_gguf_file(model_dir) {
        model_dir.to_path_buf()
    } else {
        let (_, files) = gguf_select::candidates(model_dir)?;
        files
            .into_iter()
            .next()
            .map(|file| file.path)
            .ok_or_else(|| {
                EngError::Checkpoint(format!(
                    "no GGUF checkpoint found for vulkan_dense in {}",
                    model_dir.display()
                ))
            })?
    };
    let header = crate::weights::shared_header(&gguf_path, GGUF_HEADER_LIMIT_BYTES)?;
    let arch = read_architecture(&header, EngError::Checkpoint)?;
    let bundle = load_vulkan_bundle(&gguf_path, tokenizer_dir, arch)?;
    let resolved_ctx = context_limit.unwrap_or(DEFAULT_CONTEXT_LIMIT);
    let eos = bundle.eos_token_ids().to_vec();
    let sampler_vocab = usize::try_from(bundle.vocab_size())
        .map_err(|_| EngError::Checkpoint("tokenizer vocabulary exceeds usize".to_owned()))?;
    let chunk = resolve_vulkan_prefill_chunk(None, resolved_ctx as usize)?;
    let (engine, announced_ctx) =
        spawn_planned_engine(chunk, ready_note, FAMILY, move |stages, announce| {
            stages.begin("opening Vulkan dense GGUF");
            let ctx = VulkanContext::from_env()?;
            let executor = open_vulkan_serial_decode(
                ctx,
                &gguf_path,
                eos,
                sampler_vocab,
                resolved_ctx as usize,
                Some(chunk),
            )?;
            announce(resolved_ctx);
            Ok((executor, DecodeSession::default()))
        })?;
    Ok((engine, bundle, announced_ctx))
}

/// Refuses `vulkan_dense` startup on builds without `native-vulkan`.
///
/// # Errors
///
/// Returns [`EngError::BadRequest`] naming the required feature flag.
#[cfg(not(feature = "native-vulkan"))]
pub fn start_vulkan_dense_entry(
    _model_dir: &Path,
    _tokenizer_dir: &Path,
    context_limit: Option<u32>,
    _ready_note: ReadyNote,
) -> Result<(Engine, TokenizerBundle, u32), EngError> {
    check_vulkan_dense_backend(context_limit)?;
    unreachable!("non-Vulkan vulkan_dense start is rejected by check_vulkan_dense_backend")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::family::kv_format::{KvFormat, KvRowShape};
    use crate::family::step::layout::PositionEncoding;

    const GIB: u64 = 1024 * 1024 * 1024;

    fn sample_facts(total_gib: u64, avail_gib: u64) -> HostFacts {
        let meminfo = format!(
            "MemTotal: {} kB\nMemAvailable: {} kB\n",
            total_gib * 1024 * 1024,
            avail_gib * 1024 * 1024,
        );
        HostFacts::from_meminfo("vulkan-test", &meminfo, None).expect("synthetic host facts")
    }

    fn sample_layout(rows: usize) -> StepStateLayout {
        StepStateLayout::builder(rows)
            .position_encoding(PositionEncoding::rotary(
                64, 10_000.0, 1.0, 4096, [0; 3], None,
            ))
            .attention_uniform(
                4,
                KvFormat::F16,
                KvRowShape {
                    heads_kv: 4,
                    head_dim: 64,
                },
                None,
            )
            .finalize()
            .expect("synthetic layout")
    }

    #[test]
    fn discrete_admission_accepts_fitting_and_rejects_oversized_vram() {
        let facts = sample_facts(32, 24);
        let fits = VulkanMemorySummary {
            kind: VulkanMemoryKind::Discrete,
            device_local_bytes: 16 * GIB,
            weights_bytes: 8 * GIB,
            kv_bytes: 2 * GIB,
            workspace_bytes: GIB,
            host_staging_bytes: 128 * 1024 * 1024,
        };
        check_vulkan_memory_admission("dense", &fits, &facts, 2048).expect("fits in 16 GiB");

        let too_large = VulkanMemorySummary {
            weights_bytes: 14 * GIB,
            ..fits
        };
        let err = check_vulkan_memory_admission("dense", &too_large, &facts, 2048)
            .expect_err("exceeds 16 GiB VRAM");
        assert!(matches!(err, EngError::MemoryPlan(_)));
    }

    #[test]
    fn unified_admission_uses_shared_pool_without_double_counting() {
        let facts = sample_facts(32, 16);
        let fits = VulkanMemorySummary {
            kind: VulkanMemoryKind::Unified,
            device_local_bytes: 12 * GIB,
            weights_bytes: 6 * GIB,
            kv_bytes: GIB,
            workspace_bytes: 512 * 1024 * 1024,
            host_staging_bytes: 64 * 1024 * 1024,
        };
        check_vulkan_memory_admission("dense", &fits, &facts, 1024).expect("fits in unified pool");

        let exceeds_limit = VulkanMemorySummary {
            weights_bytes: 11 * GIB,
            ..fits
        };
        let err = check_vulkan_memory_admission("dense", &exceeds_limit, &facts, 1024)
            .expect_err("exceeds unified device ceiling");
        assert!(matches!(err, EngError::MemoryPlan(_)));
    }

    #[test]
    fn resolve_vulkan_prefill_chunk_validates_and_clamps() {
        assert_eq!(
            resolve_vulkan_prefill_chunk(None, 2048).expect("default"),
            VULKAN_DEFAULT_PREFILL_CHUNK
        );
        assert_eq!(resolve_vulkan_prefill_chunk(None, 16).expect("clamped"), 16);
        assert_eq!(
            resolve_vulkan_prefill_chunk(Some(128), 512).expect("explicit"),
            128
        );
        assert_eq!(
            resolve_vulkan_prefill_chunk(Some(128), 32).expect("explicit clamped"),
            32
        );
        assert!(matches!(
            resolve_vulkan_prefill_chunk(None, 0),
            Err(EngError::BadRequest(_))
        ));
        assert!(matches!(
            resolve_vulkan_prefill_chunk(Some(0), 128),
            Err(EngError::BadRequest(_))
        ));
        assert!(matches!(
            resolve_vulkan_prefill_chunk(Some(VULKAN_MAX_PREFILL_CHUNK + 1), 512),
            Err(EngError::BadRequest(_))
        ));
    }

    #[test]
    fn build_vulkan_resource_ledger_records_discrete_weights_kv_workspace_and_staging() {
        let facts = sample_facts(64, 48);
        let layout = sample_layout(256);
        let summary = VulkanMemorySummary {
            kind: VulkanMemoryKind::Discrete,
            device_local_bytes: 24 * GIB,
            weights_bytes: 4 * GIB,
            kv_bytes: layout.kv_exact_bytes() as u64,
            workspace_bytes: 256 * 1024 * 1024,
            host_staging_bytes: 32 * 1024 * 1024,
        };
        let (ledger, commitments) =
            build_vulkan_resource_ledger(&summary, &facts, &layout, 16).expect("build ledger");
        assert!(ledger.owner_snapshot(commitments.owner()).is_some());
        let snap = ledger.snapshot();
        assert_eq!(
            snap.category(
                PhysicalMemoryDomain::DiscreteDevice,
                ResourceCategory::DenseWeights
            )
            .backed_bytes,
            summary.weights_bytes
        );
        assert_eq!(
            snap.category(
                PhysicalMemoryDomain::DiscreteDevice,
                ResourceCategory::ExecutionWorkspace
            )
            .backed_bytes,
            summary.workspace_bytes
        );
        assert_eq!(
            snap.category(
                PhysicalMemoryDomain::HostRam,
                ResourceCategory::StagingBuffers
            )
            .backed_bytes,
            summary.host_staging_bytes
        );
        assert_eq!(
            snap.category(
                PhysicalMemoryDomain::DiscreteDevice,
                ResourceCategory::GlobalKv
            )
            .backed_bytes,
            layout.kv_exact_bytes() as u64
        );
        assert!(
            snap.category(
                PhysicalMemoryDomain::DiscreteDevice,
                ResourceCategory::GlobalKv
            )
            .occupied_bytes
                > 0
        );
        let dev_overhead = snap.domain_overhead[PhysicalMemoryDomain::DiscreteDevice.index()];
        assert_eq!(dev_overhead.external_usage_bytes, 0);
        assert_eq!(dev_overhead.static_reserve_bytes, DEVICE.admission_margin);
        let dev_snap = snap.domain(PhysicalMemoryDomain::DiscreteDevice);
        assert_eq!(dev_snap.backed_bytes, summary.device_used_bytes());
        assert_eq!(dev_snap.external_usage_bytes, 0);
    }

    #[test]
    fn build_vulkan_resource_ledger_records_unified_domain_and_releases_on_drop() {
        let facts = sample_facts(32, 20);
        let layout = sample_layout(128);
        let summary = VulkanMemorySummary {
            kind: VulkanMemoryKind::Unified,
            device_local_bytes: 16 * GIB,
            weights_bytes: 2 * GIB,
            kv_bytes: layout.kv_exact_bytes() as u64,
            workspace_bytes: 128 * 1024 * 1024,
            host_staging_bytes: 16 * 1024 * 1024,
        };
        let (ledger, commitments) =
            build_vulkan_resource_ledger(&summary, &facts, &layout, 0).expect("build ledger");
        let snap_live = ledger.snapshot();
        assert_eq!(
            snap_live
                .category(
                    PhysicalMemoryDomain::UnifiedMemory,
                    ResourceCategory::DenseWeights
                )
                .backed_bytes,
            summary.weights_bytes
        );
        assert_eq!(
            snap_live
                .category(
                    PhysicalMemoryDomain::UnifiedMemory,
                    ResourceCategory::StagingBuffers
                )
                .backed_bytes,
            summary.host_staging_bytes
        );
        assert_eq!(
            snap_live
                .category(
                    PhysicalMemoryDomain::DiscreteDevice,
                    ResourceCategory::DenseWeights
                )
                .backed_bytes,
            0
        );
        drop(commitments);
        let snap_dropped = ledger.snapshot();
        assert_eq!(
            snap_dropped
                .category(
                    PhysicalMemoryDomain::UnifiedMemory,
                    ResourceCategory::DenseWeights
                )
                .backed_bytes,
            0
        );
        assert_eq!(
            snap_dropped
                .category(
                    PhysicalMemoryDomain::UnifiedMemory,
                    ResourceCategory::StagingBuffers
                )
                .backed_bytes,
            0
        );
    }

    #[test]
    fn check_vulkan_dense_backend_enforces_feature_and_context_bounds() {
        if cfg!(feature = "native-vulkan") {
            check_vulkan_dense_backend(None).expect("default context accepted");
            check_vulkan_dense_backend(Some(2)).expect("minimum context accepted");
            check_vulkan_dense_backend(Some(MAX_CONTEXT_LIMIT)).expect("maximum context accepted");
            for bad in [0, 1, MAX_CONTEXT_LIMIT + 1] {
                assert!(
                    matches!(
                        check_vulkan_dense_backend(Some(bad)),
                        Err(EngError::BadRequest(_))
                    ),
                    "expected BadRequest for context_limit={bad}"
                );
            }
        } else {
            let err = check_vulkan_dense_backend(Some(128)).expect_err("feature required");
            assert!(matches!(err, EngError::BadRequest(msg) if msg.contains("native-vulkan")));
        }
    }

    #[test]
    fn non_thinking_qwen_template_fallback_stays_fail_closed() {
        assert!(is_non_thinking_qwen_template_error(&EngError::Checkpoint(
            "qwen protocol chat template produced identical output for thinking on and off"
                .to_owned()
        )));
        assert!(is_non_thinking_qwen_template_error(&EngError::Checkpoint(
            "qwen protocol chat template does not honor open suffix \"<think>\" under thinking toggle"
                .to_owned()
        )));
        assert!(is_non_thinking_qwen_template_error(&EngError::Checkpoint(
            "qwen protocol chat template does not emit \"<think>\" when thinking is on".to_owned()
        )));
        assert!(is_non_thinking_qwen_template_error(&EngError::Checkpoint(
            "qwen protocol chat template still emits \"<think>\" when thinking is off".to_owned()
        )));
        assert!(is_non_thinking_qwen_template_error(&EngError::Checkpoint(
            "qwen protocol requires token \"<think>\" in the tokenizer vocabulary".to_owned()
        )));
        assert!(!is_non_thinking_qwen_template_error(&EngError::Checkpoint(
            "qwen protocol chat template does not emit \"<tool_call>\" in tool probe".to_owned()
        )));
        assert!(!is_non_thinking_qwen_template_error(&EngError::Checkpoint(
            "qwen protocol chat template failed thinking-on load probe: syntax".to_owned()
        )));
        assert!(!is_non_thinking_qwen_template_error(&EngError::Checkpoint(
            "corrupt gguf header".to_owned()
        )));
        assert!(!is_non_thinking_qwen_template_error(&EngError::BadRequest(
            "qwen protocol chat template produced identical output for thinking on and off"
                .to_owned()
        )));
    }
}
