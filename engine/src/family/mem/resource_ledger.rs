//! Shared physical-resource accounting ledger across discrete CUDA, Native Metal, MLX, and
//! Tegra unified-memory execution backends.
//!
//! Tracks sixteen orthogonal physical and logical memory/storage quantities across ten workload
//! [`ResourceCategory`] classes and four explicit [`PhysicalMemoryDomain`] pools (`DiscreteDevice`,
//! `HostRam`, `UnifiedMemory`, and `LocalNvme`). Hot-path atomic test updates and snapshots
//! perform zero heap allocations using `#[repr(C, align(64))]` [`AtomicU64`] slots, while
//! authoritative reservations, RAII allocations, VMM hooks, and pool telemetry reconcile cleanly
//! through [`ResourceLedger`].
//!
//! On [`MemoryTopology::Unified`] hosts (Apple Silicon Metal, Apple Silicon MLX, and NVIDIA
//! Jetson/Tegra integrated memory), CPU and GPU share one physical DRAM pool. Aggregate physical
//! rollups enforce single-pool capacity and deduplicate mirrored host/device views of the same
//! resource category. Thus shared physical RAM is never double-counted as both host and device
//! capacity. `LocalNvme` accounts spill and KV disk quotas separately from physical RAM/VRAM.
//!
//! Authoritative production construction runs through [`ResourceLedger::from_production_topology`]
//! (or its convenience wrappers [`ResourceLedger::from_current_host`]
//! and [`ResourceLedger::cuda_contexts_arc`]). It keeps **physical topology, static capacity,
//! dynamic availability, working-set policy ceilings, and outstanding commitments** strictly
//! distinct. Runtime owners construct one shared `Arc<ResourceLedger>` at the coordinator/runtime
//! boundary and inject it into workers, executors, steppers, KV pools,
//! and [`ResourceLedgerVmmHooks`]. `TierPlan` remains the placement-planning authority.
//! `ResourceLedger` owns accounting only.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, Weak};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::fill::TierReceipt;
use super::host::{HostFacts, Provenance};
pub(crate) use super::host_ledger::PHYSICAL_DOMAIN_COUNT;
use super::host_ledger::{
    CrossProcessPool, CrossProcessQuarantineRecord, CrossProcessSnapshot, CrossProcessTopologyKind,
    HostLedger, HostPhysicalBridge, IssuedGrantSpec, LocalPhysicalState, WorkerGrantSpec,
    encode_worker_grant_env,
};

const _: () = assert!(PhysicalMemoryDomain::COUNT == PHYSICAL_DOMAIN_COUNT);
use super::accounting_report::VerifiedExcess;
use super::moe_context::TierPlan;
use super::phase_residency::{ProgressiveKvArbitrator, ProgressiveKvConfig};
#[cfg(any(test, target_os = "macos"))]
use super::unified::{ExpertBytes, MacMemory};
use crate::EngError;
use crate::family::cell_pool::CellPool;
use crate::family::expert_bank::bank_tier::TierChoice;
use crate::family::expert_bank::host_tier::SlabPhysicalAccounting;
use crate::family::kv_disk::SharedDiskBudgetSnapshot;
use crate::family::step::layout::StepStateLayout;
use crate::kernels::vmm_core::{VmmAccountingHooks, VmmCreditToken, VmmPhysicalToken};
use crate::sched::paged_pool::{PagedBlockPool, PrefixBlockCache};

/// Opt-in environment switch that emits structured JSON resource-ledger receipts (`0` default).
pub(crate) const RESOURCE_AUDIT_ENV: &str = "FIFI_RESOURCE_AUDIT";

/// Schema identifier emitted in structured `FIFI_RESOURCE_AUDIT=1` diagnostic receipts.
pub(crate) const RESOURCE_AUDIT_SCHEMA: &str = "fifi.resource_audit.v1";

/// Physical memory pool domain where an allocation or reserve resides.
#[repr(usize)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum PhysicalMemoryDomain {
    /// Dedicated accelerator memory on a discrete GPU (PCIe / NVLink VRAM).
    DiscreteDevice = 0,
    /// System DRAM on a host with a separate discrete accelerator (pageable or pinned RAM).
    HostRam = 1,
    /// Single shared physical DRAM pool addressable by both CPU and integrated accelerator
    /// (Apple Silicon Metal, Apple Silicon MLX, NVIDIA Jetson / Tegra unified memory).
    UnifiedMemory = 2,
    /// Local NVMe backing store for KV disk persistence and Honeycomb spill tiers (disjoint from
    /// host RAM and device VRAM capacity rollups).
    LocalNvme = 3,
}

impl PhysicalMemoryDomain {
    pub(crate) const COUNT: usize = 4;

    pub(crate) const ALL: [Self; Self::COUNT] = [
        Self::DiscreteDevice,
        Self::HostRam,
        Self::UnifiedMemory,
        Self::LocalNvme,
    ];

    #[inline]
    pub(crate) const fn index(self) -> usize {
        self as usize
    }

    #[inline]
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::DiscreteDevice => "discrete_device",
            Self::HostRam => "host_ram",
            Self::UnifiedMemory => "unified_memory",
            Self::LocalNvme => "local_nvme",
        }
    }
}

/// Logical/functional workload resource category tracked inside each [`PhysicalMemoryDomain`].
#[repr(usize)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum ResourceCategory {
    /// Non-routed trunk, attention, norm, embedding, and output head weights.
    DenseWeights = 0,
    /// Routed MoE expert stacks, compacted banks, and adaptive expert cache slots.
    ExpertWeights = 1,
    /// Full/global linear or block-paged attention KV planes and sparse-indexer keys.
    GlobalKv = 2,
    /// Bounded circular-ring KV planes for sliding-window attention visits.
    SlidingWindowKv = 3,
    /// Non-pageable recurrent state records and short causal convolution rings (DeltaNet, Mamba, RDA).
    RecurrentState = 4,
    /// Ephemeral prefill/decode activation arenas, Q8 scratch, and split-KV reduction workspaces.
    ExecutionWorkspace = 5,
    /// Pinned host bounce rings and device cold-expert or restore DMA staging banks.
    StagingBuffers = 6,
    /// Captured execution graph pools and per-node parameter descriptors (e.g. CUDA Graphs).
    GraphResources = 7,
    /// Draft-model weights/caches, verification trees, and hidden-state tap buffers.
    SpeculativeState = 8,
    /// Parked/cached session state copies, prefix-store entries, and semantic anchors.
    SessionState = 9,
}

impl ResourceCategory {
    pub(crate) const COUNT: usize = 10;

    pub(crate) const ALL: [Self; Self::COUNT] = [
        Self::DenseWeights,
        Self::ExpertWeights,
        Self::GlobalKv,
        Self::SlidingWindowKv,
        Self::RecurrentState,
        Self::ExecutionWorkspace,
        Self::StagingBuffers,
        Self::GraphResources,
        Self::SpeculativeState,
        Self::SessionState,
    ];

    #[inline]
    pub(crate) const fn index(self) -> usize {
        self as usize
    }

    #[inline]
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::DenseWeights => "dense_weights",
            Self::ExpertWeights => "expert_weights",
            Self::GlobalKv => "global_kv",
            Self::SlidingWindowKv => "sliding_window_kv",
            Self::RecurrentState => "recurrent_state",
            Self::ExecutionWorkspace => "execution_workspace",
            Self::StagingBuffers => "staging_buffers",
            Self::GraphResources => "graph_resources",
            Self::SpeculativeState => "speculative_state",
            Self::SessionState => "session_state",
        }
    }
}

/// Hardware memory topology governing cross-domain physical aggregation rules.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub(crate) enum MemoryTopology {
    /// Separate device VRAM and host DRAM physical pools.
    Discrete {
        device_capacity_bytes: u64,
        host_capacity_bytes: u64,
    },
    /// Single unified physical DRAM pool shared by CPU and accelerator.
    /// `working_set_ceiling_bytes` bounds accelerator wiring inside `unified_capacity_bytes`
    /// and never adds physical capacity.
    Unified {
        unified_capacity_bytes: u64,
        working_set_ceiling_bytes: Option<u64>,
    },
}

impl MemoryTopology {
    #[inline]
    pub(crate) const fn is_unified(self) -> bool {
        matches!(self, Self::Unified { .. })
    }

    #[inline]
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Discrete { .. } => "discrete",
            Self::Unified { .. } => "unified",
        }
    }

    /// Total physical RAM/VRAM capacity across independent hardware memory pools.
    ///
    /// On [`Self::Unified`], returns `unified_capacity_bytes` once — never summing host RAM and
    /// accelerator working-set budgets.
    #[inline]
    pub(crate) const fn total_physical_capacity_bytes(self) -> u64 {
        match self {
            Self::Discrete {
                device_capacity_bytes,
                host_capacity_bytes,
            } => device_capacity_bytes.saturating_add(host_capacity_bytes),
            Self::Unified {
                unified_capacity_bytes,
                ..
            } => unified_capacity_bytes,
        }
    }

    /// Effective accelerator-addressable budget before static reserves.
    #[inline]
    pub(crate) const fn accelerator_budget_bytes(self) -> u64 {
        match self {
            Self::Discrete {
                device_capacity_bytes,
                ..
            } => device_capacity_bytes,
            Self::Unified {
                unified_capacity_bytes,
                working_set_ceiling_bytes,
            } => match working_set_ceiling_bytes {
                Some(ceiling) if ceiling < unified_capacity_bytes => ceiling,
                _ => unified_capacity_bytes,
            },
        }
    }
}

/// Exact sixteen-metric accounting tuple for a category, domain, or topology rollup.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct ResourceMetrics {
    /// Capacity exposed to the workload (e.g. advertised max context KV or full MoE checkpoint).
    pub(crate) logical_bytes: u64,
    /// Actual physical memory currently allocated or mapped (including unmapped-allocated
    /// and owner-independent quarantined handles whose physical release is unconfirmed so far).
    pub(crate) backed_bytes: u64,
    /// Physical storage currently holding valid, useful data (numerical payload plus sidecars).
    pub(crate) occupied_bytes: u64,
    /// Memory actively required by currently executing operations.
    pub(crate) live_bytes: u64,
    /// High-water mark of simultaneous execution demand.
    pub(crate) peak_live_bytes: u64,
    /// Guaranteed future physical allocations promised to admitted work (e.g. reservation credits).
    pub(crate) outstanding_credits: u64,
    /// Physical storage referenced by two or more logical consumers (e.g. CoW KV blocks, shared weights).
    pub(crate) shared_bytes: u64,
    /// Backed physical capacity that can be safely released without aborting live work.
    pub(crate) reclaimable_bytes: u64,
    /// Capacity withheld by admission policy (e.g. OS floor, VRAM headroom, static recurrent reserve).
    pub(crate) static_reserve_bytes: u64,
    /// Temporary extra memory required during state transitions (e.g. contiguous KV `old + new` resize).
    pub(crate) transient_peak_bytes: u64,
    /// Driver context, display/firmware, and unrelated process consumption on the same pool.
    pub(crate) external_usage_bytes: u64,
    /// Explicitly pinned non-reclaimable host memory (e.g. CUDA `cudaHostAlloc` / `cudaHostRegister`,
    /// which `nvidia.ko` pins outside Linux `VmPin`/`RLIMIT_MEMLOCK` visibility).
    pub(crate) pinned_bytes: u64,
    /// Granularity-aligned virtual address space reserved without physical backing.
    pub(crate) reserved_va_bytes: u64,
    /// Subset of `backed_bytes` held under owner-independent fail-closed quarantine until physical
    /// release (`cuMemRelease`) positively succeeds. Conservatively blocks conflicting admission and
    /// is never counted as reclaimable.
    pub(crate) quarantined_bytes: u64,
    /// Metadata / quantization scale / zero-point / block-exponent / sparse-indexer key bytes held
    /// alongside numerical payloads inside `occupied_bytes` / `backed_bytes`.
    pub(crate) sidecar_bytes: u64,
    /// Physical alignment / chunk-granularity / slab padding bytes beyond useful workload data.
    pub(crate) padding_bytes: u64,
}

/// Multi-consumer accounting breakdown cleanly separating numerical payload, logical capacity,
/// reserved VA, committed physical backing, occupied backing, sidecars/padding, quarantined
/// commitments, and safely reclaimable capacity.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct ResourceAccountingReport {
    pub(crate) numerical_payload_bytes: u64,
    pub(crate) logical_bytes: u64,
    pub(crate) reserved_va_bytes: u64,
    pub(crate) committed_physical_bytes: u64,
    pub(crate) backed_bytes: u64,
    pub(crate) occupied_bytes: u64,
    pub(crate) sidecar_bytes: u64,
    pub(crate) padding_bytes: u64,
    pub(crate) quarantined_bytes: u64,
    pub(crate) reclaimable_bytes: u64,
    pub(crate) outstanding_credits: u64,
}

impl ResourceMetrics {
    pub(crate) const ZERO: Self = Self {
        logical_bytes: 0,
        backed_bytes: 0,
        occupied_bytes: 0,
        live_bytes: 0,
        peak_live_bytes: 0,
        outstanding_credits: 0,
        shared_bytes: 0,
        reclaimable_bytes: 0,
        static_reserve_bytes: 0,
        transient_peak_bytes: 0,
        external_usage_bytes: 0,
        pinned_bytes: 0,
        reserved_va_bytes: 0,
        quarantined_bytes: 0,
        sidecar_bytes: 0,
        padding_bytes: 0,
    };

    #[inline]
    pub(crate) const fn is_zero(&self) -> bool {
        self.logical_bytes == 0
            && self.backed_bytes == 0
            && self.occupied_bytes == 0
            && self.live_bytes == 0
            && self.peak_live_bytes == 0
            && self.outstanding_credits == 0
            && self.shared_bytes == 0
            && self.reclaimable_bytes == 0
            && self.static_reserve_bytes == 0
            && self.transient_peak_bytes == 0
            && self.external_usage_bytes == 0
            && self.pinned_bytes == 0
            && self.reserved_va_bytes == 0
            && self.quarantined_bytes == 0
            && self.sidecar_bytes == 0
            && self.padding_bytes == 0
    }

    /// Steady-state physical commitment against pool capacity (`max(backed, quarantined) + credits + reserve + external`).
    #[inline]
    pub(crate) const fn committed_physical_bytes(&self) -> u64 {
        max_u64(self.backed_bytes, self.quarantined_bytes)
            .saturating_add(self.outstanding_credits)
            .saturating_add(self.static_reserve_bytes)
            .saturating_add(self.external_usage_bytes)
    }

    /// Logical workload payload bytes before subtracting alignment or block-stride padding.
    #[cfg(test)]
    #[inline]
    pub(crate) const fn logical_payload_before_padding_bytes(&self) -> u64 {
        self.occupied_bytes.saturating_sub(self.padding_bytes)
    }

    #[inline]
    const fn saturating_add_metrics(&self, rhs: &Self) -> Self {
        Self {
            logical_bytes: self.logical_bytes.saturating_add(rhs.logical_bytes),
            backed_bytes: self.backed_bytes.saturating_add(rhs.backed_bytes),
            occupied_bytes: self.occupied_bytes.saturating_add(rhs.occupied_bytes),
            live_bytes: self.live_bytes.saturating_add(rhs.live_bytes),
            peak_live_bytes: self.peak_live_bytes.saturating_add(rhs.peak_live_bytes),
            outstanding_credits: self
                .outstanding_credits
                .saturating_add(rhs.outstanding_credits),
            shared_bytes: self.shared_bytes.saturating_add(rhs.shared_bytes),
            reclaimable_bytes: self.reclaimable_bytes.saturating_add(rhs.reclaimable_bytes),
            static_reserve_bytes: self
                .static_reserve_bytes
                .saturating_add(rhs.static_reserve_bytes),
            transient_peak_bytes: self
                .transient_peak_bytes
                .saturating_add(rhs.transient_peak_bytes),
            external_usage_bytes: self
                .external_usage_bytes
                .saturating_add(rhs.external_usage_bytes),
            pinned_bytes: self.pinned_bytes.saturating_add(rhs.pinned_bytes),
            reserved_va_bytes: self.reserved_va_bytes.saturating_add(rhs.reserved_va_bytes),
            quarantined_bytes: self.quarantined_bytes.saturating_add(rhs.quarantined_bytes),
            sidecar_bytes: self.sidecar_bytes.saturating_add(rhs.sidecar_bytes),
            padding_bytes: self.padding_bytes.saturating_add(rhs.padding_bytes),
        }
    }

    /// Worst-case physical footprint during an active transition (`committed_physical + transient_peak`).
    #[inline]
    pub(crate) const fn transition_envelope_bytes(&self) -> u64 {
        self.committed_physical_bytes()
            .saturating_add(self.transient_peak_bytes)
    }

    /// Physical backing saved by decoupling logical capacity from physical allocation.
    #[inline]
    pub(crate) const fn virtualization_savings_bytes(&self) -> u64 {
        self.logical_bytes
            .saturating_sub(max_u64(self.backed_bytes, self.quarantined_bytes))
    }

    /// Allocated physical slack not currently populated by valid data (`backed - occupied`).
    #[inline]
    pub(crate) const fn unoccupied_backed_bytes(&self) -> u64 {
        self.backed_bytes.saturating_sub(self.occupied_bytes)
    }

    /// Pure numerical payload bytes inside occupied storage (`occupied - sidecar`).
    #[inline]
    pub(crate) const fn numerical_payload_bytes(&self) -> u64 {
        let sidecar = min_u64(self.sidecar_bytes, self.occupied_bytes);
        self.occupied_bytes.saturating_sub(sidecar)
    }

    /// Healthy (non-quarantined) physical backing bytes.
    #[inline]
    pub(crate) const fn healthy_backed_bytes(&self) -> u64 {
        self.backed_bytes.saturating_sub(self.quarantined_bytes)
    }

    /// Reclaimable physical capacity guaranteed disjoint from quarantined allocations.
    #[inline]
    pub(crate) const fn effectively_reclaimable_bytes(&self) -> u64 {
        min_u64(self.reclaimable_bytes, self.healthy_backed_bytes())
    }

    /// Reserved virtual address span currently lacking physical backing (`reserved_va - backed`).
    #[inline]
    pub(crate) const fn va_unbacked_slack_bytes(&self) -> u64 {
        self.reserved_va_bytes.saturating_sub(self.backed_bytes)
    }

    /// Returns the orthogonal multi-consumer accounting breakdown for reporting and verification.
    #[inline]
    pub(crate) const fn accounting_report(&self) -> ResourceAccountingReport {
        ResourceAccountingReport {
            numerical_payload_bytes: self.numerical_payload_bytes(),
            logical_bytes: self.logical_bytes,
            reserved_va_bytes: self.reserved_va_bytes,
            committed_physical_bytes: self.committed_physical_bytes(),
            backed_bytes: self.backed_bytes,
            occupied_bytes: self.occupied_bytes,
            sidecar_bytes: self.sidecar_bytes,
            padding_bytes: self.padding_bytes,
            quarantined_bytes: self.quarantined_bytes,
            reclaimable_bytes: self.effectively_reclaimable_bytes(),
            outstanding_credits: self.outstanding_credits,
        }
    }

    /// Component-wise saturating sum across disjoint categories or disjoint physical pools.
    #[inline]
    pub(crate) const fn saturating_add(self, rhs: Self) -> Self {
        Self {
            logical_bytes: self.logical_bytes.saturating_add(rhs.logical_bytes),
            backed_bytes: self.backed_bytes.saturating_add(rhs.backed_bytes),
            occupied_bytes: self.occupied_bytes.saturating_add(rhs.occupied_bytes),
            live_bytes: self.live_bytes.saturating_add(rhs.live_bytes),
            peak_live_bytes: self.peak_live_bytes.saturating_add(rhs.peak_live_bytes),
            outstanding_credits: self
                .outstanding_credits
                .saturating_add(rhs.outstanding_credits),
            shared_bytes: self.shared_bytes.saturating_add(rhs.shared_bytes),
            reclaimable_bytes: self.reclaimable_bytes.saturating_add(rhs.reclaimable_bytes),
            static_reserve_bytes: self
                .static_reserve_bytes
                .saturating_add(rhs.static_reserve_bytes),
            transient_peak_bytes: self
                .transient_peak_bytes
                .saturating_add(rhs.transient_peak_bytes),
            external_usage_bytes: self
                .external_usage_bytes
                .saturating_add(rhs.external_usage_bytes),
            pinned_bytes: self.pinned_bytes.saturating_add(rhs.pinned_bytes),
            reserved_va_bytes: self.reserved_va_bytes.saturating_add(rhs.reserved_va_bytes),
            quarantined_bytes: self.quarantined_bytes.saturating_add(rhs.quarantined_bytes),
            sidecar_bytes: self.sidecar_bytes.saturating_add(rhs.sidecar_bytes),
            padding_bytes: self.padding_bytes.saturating_add(rhs.padding_bytes),
        }
    }

    /// Component-wise maximum used to deduplicate mirrored host/device views of the same resource
    /// category on unified-memory platforms.
    #[inline]
    pub(crate) const fn component_max(self, rhs: Self) -> Self {
        Self {
            logical_bytes: max_u64(self.logical_bytes, rhs.logical_bytes),
            backed_bytes: max_u64(self.backed_bytes, rhs.backed_bytes),
            occupied_bytes: max_u64(self.occupied_bytes, rhs.occupied_bytes),
            live_bytes: max_u64(self.live_bytes, rhs.live_bytes),
            peak_live_bytes: max_u64(self.peak_live_bytes, rhs.peak_live_bytes),
            outstanding_credits: max_u64(self.outstanding_credits, rhs.outstanding_credits),
            shared_bytes: max_u64(self.shared_bytes, rhs.shared_bytes),
            reclaimable_bytes: max_u64(self.reclaimable_bytes, rhs.reclaimable_bytes),
            static_reserve_bytes: max_u64(self.static_reserve_bytes, rhs.static_reserve_bytes),
            transient_peak_bytes: max_u64(self.transient_peak_bytes, rhs.transient_peak_bytes),
            external_usage_bytes: max_u64(self.external_usage_bytes, rhs.external_usage_bytes),
            pinned_bytes: max_u64(self.pinned_bytes, rhs.pinned_bytes),
            reserved_va_bytes: max_u64(self.reserved_va_bytes, rhs.reserved_va_bytes),
            quarantined_bytes: max_u64(self.quarantined_bytes, rhs.quarantined_bytes),
            sidecar_bytes: max_u64(self.sidecar_bytes, rhs.sidecar_bytes),
            padding_bytes: max_u64(self.padding_bytes, rhs.padding_bytes),
        }
    }
}

#[inline]
const fn max_u64(a: u64, b: u64) -> u64 {
    if a >= b { a } else { b }
}

#[inline]
const fn min_u64(a: u64, b: u64) -> u64 {
    if a <= b { a } else { b }
}

/// Attribution report separating physical allocation reclamation, admission-reserve release, and
/// avoided transition spikes between a `baseline` and `candidate` measurement.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct ResourceSavingsAttribution {
    /// Reduction in actual physical memory allocated/mapped (`baseline.backed - candidate.backed`).
    pub(crate) reclaimed_physical_backed_bytes: u64,
    /// Reduction in withheld static reserves and reservation credits without conflating them with
    /// freed physical allocations.
    pub(crate) released_admission_reserve_bytes: u64,
    /// Reduction in temporary transition spikes (`baseline.transient_peak - candidate.transient_peak`).
    pub(crate) avoided_transient_peak_bytes: u64,
    /// Total reduction in worst-case transition envelope.
    pub(crate) net_envelope_reduction_bytes: u64,
}

impl ResourceSavingsAttribution {
    #[inline]
    pub(crate) const fn compare(baseline: &ResourceMetrics, candidate: &ResourceMetrics) -> Self {
        let base_reserve = baseline
            .static_reserve_bytes
            .saturating_add(baseline.outstanding_credits);
        let cand_reserve = candidate
            .static_reserve_bytes
            .saturating_add(candidate.outstanding_credits);
        Self {
            reclaimed_physical_backed_bytes: baseline
                .backed_bytes
                .saturating_sub(candidate.backed_bytes),
            released_admission_reserve_bytes: base_reserve.saturating_sub(cand_reserve),
            avoided_transient_peak_bytes: baseline
                .transient_peak_bytes
                .saturating_sub(candidate.transient_peak_bytes),
            net_envelope_reduction_bytes: baseline
                .transition_envelope_bytes()
                .saturating_sub(candidate.transition_envelope_bytes()),
        }
    }
}

/// Cache-line-aligned lock-free atomic slot storing the sixteen metrics for one `(domain, category)`.
#[repr(C, align(64))]
#[derive(Debug, Default)]
struct AtomicMetricSlot {
    logical_bytes: AtomicU64,
    backed_bytes: AtomicU64,
    occupied_bytes: AtomicU64,
    live_bytes: AtomicU64,
    peak_live_bytes: AtomicU64,
    outstanding_credits: AtomicU64,
    shared_bytes: AtomicU64,
    reclaimable_bytes: AtomicU64,
    static_reserve_bytes: AtomicU64,
    transient_peak_bytes: AtomicU64,
    external_usage_bytes: AtomicU64,
    pinned_bytes: AtomicU64,
    reserved_va_bytes: AtomicU64,
    quarantined_bytes: AtomicU64,
    sidecar_bytes: AtomicU64,
    padding_bytes: AtomicU64,
}

impl AtomicMetricSlot {
    const fn new() -> Self {
        Self {
            logical_bytes: AtomicU64::new(0),
            backed_bytes: AtomicU64::new(0),
            occupied_bytes: AtomicU64::new(0),
            live_bytes: AtomicU64::new(0),
            peak_live_bytes: AtomicU64::new(0),
            outstanding_credits: AtomicU64::new(0),
            shared_bytes: AtomicU64::new(0),
            reclaimable_bytes: AtomicU64::new(0),
            static_reserve_bytes: AtomicU64::new(0),
            transient_peak_bytes: AtomicU64::new(0),
            external_usage_bytes: AtomicU64::new(0),
            pinned_bytes: AtomicU64::new(0),
            reserved_va_bytes: AtomicU64::new(0),
            quarantined_bytes: AtomicU64::new(0),
            sidecar_bytes: AtomicU64::new(0),
            padding_bytes: AtomicU64::new(0),
        }
    }

    #[inline]
    fn store(&self, m: ResourceMetrics) {
        let peak = max_u64(m.peak_live_bytes, m.live_bytes);
        self.logical_bytes.store(m.logical_bytes, Ordering::Relaxed);
        self.backed_bytes.store(m.backed_bytes, Ordering::Relaxed);
        self.occupied_bytes
            .store(m.occupied_bytes, Ordering::Relaxed);
        self.live_bytes.store(m.live_bytes, Ordering::Relaxed);
        self.peak_live_bytes.fetch_max(peak, Ordering::Relaxed);
        self.outstanding_credits
            .store(m.outstanding_credits, Ordering::Relaxed);
        self.shared_bytes.store(m.shared_bytes, Ordering::Relaxed);
        self.reclaimable_bytes
            .store(m.reclaimable_bytes, Ordering::Relaxed);
        self.static_reserve_bytes
            .store(m.static_reserve_bytes, Ordering::Relaxed);
        self.transient_peak_bytes
            .store(m.transient_peak_bytes, Ordering::Relaxed);
        self.external_usage_bytes
            .store(m.external_usage_bytes, Ordering::Relaxed);
        self.pinned_bytes.store(m.pinned_bytes, Ordering::Relaxed);
        self.reserved_va_bytes
            .store(m.reserved_va_bytes, Ordering::Relaxed);
        self.quarantined_bytes
            .store(m.quarantined_bytes, Ordering::Relaxed);
        self.sidecar_bytes.store(m.sidecar_bytes, Ordering::Relaxed);
        self.padding_bytes.store(m.padding_bytes, Ordering::Relaxed);
    }

    #[inline]
    fn reset_all(&self) {
        self.logical_bytes.store(0, Ordering::Relaxed);
        self.backed_bytes.store(0, Ordering::Relaxed);
        self.occupied_bytes.store(0, Ordering::Relaxed);
        self.live_bytes.store(0, Ordering::Relaxed);
        self.peak_live_bytes.store(0, Ordering::Relaxed);
        self.outstanding_credits.store(0, Ordering::Relaxed);
        self.shared_bytes.store(0, Ordering::Relaxed);
        self.reclaimable_bytes.store(0, Ordering::Relaxed);
        self.static_reserve_bytes.store(0, Ordering::Relaxed);
        self.transient_peak_bytes.store(0, Ordering::Relaxed);
        self.external_usage_bytes.store(0, Ordering::Relaxed);
        self.pinned_bytes.store(0, Ordering::Relaxed);
        self.reserved_va_bytes.store(0, Ordering::Relaxed);
        self.quarantined_bytes.store(0, Ordering::Relaxed);
        self.sidecar_bytes.store(0, Ordering::Relaxed);
        self.padding_bytes.store(0, Ordering::Relaxed);
    }

    #[inline]
    fn load(&self) -> ResourceMetrics {
        let live = self.live_bytes.load(Ordering::Relaxed);
        let peak = max_u64(self.peak_live_bytes.load(Ordering::Relaxed), live);
        ResourceMetrics {
            logical_bytes: self.logical_bytes.load(Ordering::Relaxed),
            backed_bytes: self.backed_bytes.load(Ordering::Relaxed),
            occupied_bytes: self.occupied_bytes.load(Ordering::Relaxed),
            live_bytes: live,
            peak_live_bytes: peak,
            outstanding_credits: self.outstanding_credits.load(Ordering::Relaxed),
            shared_bytes: self.shared_bytes.load(Ordering::Relaxed),
            reclaimable_bytes: self.reclaimable_bytes.load(Ordering::Relaxed),
            static_reserve_bytes: self.static_reserve_bytes.load(Ordering::Relaxed),
            transient_peak_bytes: self.transient_peak_bytes.load(Ordering::Relaxed),
            external_usage_bytes: self.external_usage_bytes.load(Ordering::Relaxed),
            pinned_bytes: self.pinned_bytes.load(Ordering::Relaxed),
            reserved_va_bytes: self.reserved_va_bytes.load(Ordering::Relaxed),
            quarantined_bytes: self.quarantined_bytes.load(Ordering::Relaxed),
            sidecar_bytes: self.sidecar_bytes.load(Ordering::Relaxed),
            padding_bytes: self.padding_bytes.load(Ordering::Relaxed),
        }
    }
}

/// Fixed-size, stack-copyable point-in-time snapshot of [`ResourceLedger`].
///
/// Contains zero heap pointers (`Copy`), so taking or passing snapshots on hot scheduler ticks
/// incurs zero heap allocations.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ResourceLedgerSnapshot {
    pub(crate) topology: MemoryTopology,
    pub(crate) categories:
        [[ResourceMetrics; ResourceCategory::COUNT]; PhysicalMemoryDomain::COUNT],
    pub(crate) domain_overhead: [ResourceMetrics; PhysicalMemoryDomain::COUNT],
    pub(crate) domains: [ResourceMetrics; PhysicalMemoryDomain::COUNT],
    pub(crate) effective_physical: ResourceMetrics,
    pub(crate) unified_accel_committed_bytes: u64,
    pub(crate) local_nvme_capacity_bytes: Option<u64>,
}

impl ResourceLedgerSnapshot {
    #[inline]
    pub(crate) const fn category(
        &self,
        domain: PhysicalMemoryDomain,
        category: ResourceCategory,
    ) -> ResourceMetrics {
        self.categories[domain.index()][category.index()]
    }

    #[inline]
    pub(crate) const fn domain(&self, domain: PhysicalMemoryDomain) -> ResourceMetrics {
        self.domains[domain.index()]
    }

    #[inline]
    pub(crate) const fn local_nvme(&self) -> ResourceMetrics {
        self.domains[PhysicalMemoryDomain::LocalNvme.index()]
    }

    /// Returns the multi-consumer physical/logical accounting report across effective shared RAM/VRAM.
    #[inline]
    pub(crate) const fn accounting_report(&self) -> ResourceAccountingReport {
        self.effective_physical.accounting_report()
    }

    /// Returns the multi-consumer physical/logical accounting report for `domain` (returning the
    /// deduplicated unified pool view on [`MemoryTopology::Unified`] except `LocalNvme`).
    #[inline]
    pub(crate) const fn domain_report(
        &self,
        domain: PhysicalMemoryDomain,
    ) -> ResourceAccountingReport {
        if self.topology.is_unified() && !matches!(domain, PhysicalMemoryDomain::LocalNvme) {
            self.effective_physical.accounting_report()
        } else {
            self.domains[domain.index()].accounting_report()
        }
    }

    /// Converts a snapshot view of `domain` into [`MemoryHeadroomInput`] for estimator checks. Uses
    /// the deduplicated aggregate on platforms that share one unified physical pool.
    #[allow(
        clippy::wrong_self_convention,
        reason = "ResourceLedgerSnapshot is large (~2 KiB); pass by reference"
    )]
    pub(crate) fn to_headroom_input(
        &self,
        domain: PhysicalMemoryDomain,
        transient_peak_bytes: u64,
        active_sessions: usize,
    ) -> crate::family::mem::resource_cost::MemoryHeadroomInput {
        if let (
            MemoryTopology::Unified {
                unified_capacity_bytes,
                ..
            },
            PhysicalMemoryDomain::DiscreteDevice,
        ) = (self.topology, domain)
        {
            let capacity_bytes = self.topology.accelerator_budget_bytes();
            let dev_metrics = self.domain(PhysicalMemoryDomain::DiscreteDevice);
            let pool_avail = unified_capacity_bytes
                .saturating_sub(self.effective_physical.committed_physical_bytes());
            let dev_used = dev_metrics
                .committed_physical_bytes()
                .saturating_add(self.unified_accel_committed_bytes);
            let accel_avail = capacity_bytes.saturating_sub(dev_used);
            let effective_avail = pool_avail.min(accel_avail);
            let committed_physical_bytes = capacity_bytes.saturating_sub(effective_avail);
            let reclaimable_bytes = dev_metrics
                .effectively_reclaimable_bytes()
                .min(committed_physical_bytes);
            let transient_peak_bytes = dev_metrics.transient_peak_bytes.max(transient_peak_bytes);
            return crate::family::mem::resource_cost::MemoryHeadroomInput {
                capacity_bytes,
                committed_physical_bytes,
                reclaimable_bytes,
                transient_peak_bytes,
                active_sessions,
            };
        }
        let capacity_bytes = match (self.topology, domain) {
            (
                MemoryTopology::Discrete {
                    device_capacity_bytes,
                    ..
                },
                PhysicalMemoryDomain::DiscreteDevice,
            ) => device_capacity_bytes,
            (
                MemoryTopology::Discrete {
                    host_capacity_bytes,
                    ..
                },
                PhysicalMemoryDomain::HostRam,
            ) => host_capacity_bytes,
            (
                MemoryTopology::Unified {
                    unified_capacity_bytes,
                    ..
                },
                PhysicalMemoryDomain::UnifiedMemory | PhysicalMemoryDomain::HostRam,
            ) => unified_capacity_bytes,
            (_, PhysicalMemoryDomain::LocalNvme) => {
                self.local_nvme_capacity_bytes.unwrap_or_else(|| {
                    let nvme = self.local_nvme();
                    nvme.logical_bytes.max(nvme.committed_physical_bytes())
                })
            }
            _ => 0,
        };
        let metrics = if self.topology.is_unified() && domain != PhysicalMemoryDomain::LocalNvme {
            self.effective_physical
        } else {
            self.domain(domain)
        };
        let committed_physical_bytes = metrics.committed_physical_bytes();
        let reclaimable_bytes = metrics
            .effectively_reclaimable_bytes()
            .min(committed_physical_bytes);
        let transient_peak_bytes = metrics.transient_peak_bytes.max(transient_peak_bytes);
        crate::family::mem::resource_cost::MemoryHeadroomInput {
            capacity_bytes,
            committed_physical_bytes,
            reclaimable_bytes,
            transient_peak_bytes,
            active_sessions,
        }
    }

    /// Formats a structured JSON diagnostic receipt (`fifi.resource_audit.v1`) on the cold path.
    pub(crate) fn audit_value(&self, engine: &str, stage: &str) -> Value {
        let mut domain_map = serde_json::Map::with_capacity(PhysicalMemoryDomain::COUNT);
        for dom in PhysicalMemoryDomain::ALL {
            let m = self.domain(dom);
            let show_memory_domain = match dom {
                PhysicalMemoryDomain::UnifiedMemory => self.topology.is_unified(),
                PhysicalMemoryDomain::DiscreteDevice | PhysicalMemoryDomain::HostRam => {
                    !self.topology.is_unified()
                }
                PhysicalMemoryDomain::LocalNvme => false,
            };
            if !m.is_zero() || show_memory_domain {
                domain_map.insert(
                    dom.as_str().to_owned(),
                    serde_json::to_value(m).unwrap_or(Value::Null),
                );
            }
        }

        let mut active_categories = Vec::new();
        for dom in PhysicalMemoryDomain::ALL {
            for cat in ResourceCategory::ALL {
                let m = self.category(dom, cat);
                if !m.is_zero() {
                    active_categories.push(json!({
                        "domain": dom.as_str(),
                        "category": cat.as_str(),
                        "metrics": m,
                    }));
                }
            }
        }

        let report = self.accounting_report();
        json!({
            "schema_version": RESOURCE_AUDIT_SCHEMA,
            "engine": engine,
            "stage": stage,
            "topology": self.topology,
            "total_physical_capacity_bytes": self.topology.total_physical_capacity_bytes(),
            "accelerator_budget_bytes": self.topology.accelerator_budget_bytes(),
            "effective_physical": self.effective_physical,
            "accounting_report": report,
            "committed_physical_bytes": report.committed_physical_bytes,
            "reserved_va_bytes": report.reserved_va_bytes,
            "quarantined_bytes": report.quarantined_bytes,
            "reclaimable_bytes": report.reclaimable_bytes,
            "numerical_payload_bytes": report.numerical_payload_bytes,
            "sidecar_bytes": report.sidecar_bytes,
            "padding_bytes": report.padding_bytes,
            "transition_envelope_bytes": self.effective_physical.transition_envelope_bytes(),
            "virtualization_savings_bytes": self.effective_physical.virtualization_savings_bytes(),
            "domains": domain_map,
            "categories": active_categories,
        })
    }

    /// Serializes [`Self::audit_value`] as a compact single-line JSON receipt string.
    pub(crate) fn audit_json(&self, engine: &str, stage: &str) -> String {
        serde_json::to_string(&self.audit_value(engine, stage)).unwrap_or_else(|_| "{}".into())
    }
}

/// Classification of a registered [`ResourceOwnerId`] inside [`ResourceLedger`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum ResourceOwnerKind {
    Engine,
    ResidencyModel,
    SessionPark,
    ProgressiveKv,
    ExpertPool,
    HostStepState,
    PagedKv,
    Staging,
    /// Shared vision or video projector weights and ephemeral workspace (#174).
    VisionEncoder,
}

/// Stable identifier issued by [`ResourceLedger::register_owner`] for multi-owner accounting,
/// scoped [`LedgerReservation`] admission, and cross-domain transfers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub(crate) struct ResourceOwnerId(u64);

/// Copyable point-in-time accounting view for a single registered [`ResourceOwnerId`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct OwnerLedgerSnapshot {
    pub(crate) owner_id: u64,
    pub(crate) kind: Option<ResourceOwnerKind>,
    pub(crate) logical_bytes: u64,
    pub(crate) reserved_va_bytes: u64,
    pub(crate) reserved_credits_bytes: u64,
    pub(crate) backed_bytes: u64,
    pub(crate) quarantined_bytes: u64,
    pub(crate) occupied_bytes: u64,
    pub(crate) live_bytes: u64,
    pub(crate) peak_live_bytes: u64,
    pub(crate) domain_backed: [u64; PhysicalMemoryDomain::COUNT],
    pub(crate) domain_reserved: [u64; PhysicalMemoryDomain::COUNT],
    pub(crate) domain_quarantined: [u64; PhysicalMemoryDomain::COUNT],
}

impl OwnerLedgerSnapshot {
    /// Non-quarantined physical backing owned by this owner.
    #[inline]
    pub(crate) const fn healthy_backed_bytes(&self) -> u64 {
        self.backed_bytes.saturating_sub(self.quarantined_bytes)
    }
}

/// Authoritative record of one quarantined physical allocation handle retained inside
/// [`ResourceLedger`] independently of its originating buffer/pool/worker lifetime.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct QuarantinedPhysicalRecord {
    pub(crate) token: VmmPhysicalToken,
    pub(crate) owner: ResourceOwnerId,
    pub(crate) domain: PhysicalMemoryDomain,
    pub(crate) category: ResourceCategory,
    pub(crate) bytes: u64,
    pub(crate) reason: &'static str,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct VmmCreditEntry {
    owner: ResourceOwnerId,
    domain: PhysicalMemoryDomain,
    slot_dom: PhysicalMemoryDomain,
    category: ResourceCategory,
    remaining_bytes: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct VmmPhysicalEntry {
    owner: ResourceOwnerId,
    domain: PhysicalMemoryDomain,
    slot_dom: PhysicalMemoryDomain,
    category: ResourceCategory,
    bytes: u64,
    quarantined: bool,
    quarantine_reason: Option<&'static str>,
}

/// Error returned for [`ResourceLedger::try_reserve`] or a cross-pool transfer that cannot be
/// admitted against authoritative domain/topology capacity.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ResourceReserveError {
    pub(crate) owner: ResourceOwnerId,
    pub(crate) domain: PhysicalMemoryDomain,
    pub(crate) category: ResourceCategory,
    pub(crate) requested_bytes: u64,
    pub(crate) available_bytes: u64,
    pub(crate) reason: &'static str,
}

impl std::fmt::Display for ResourceReserveError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "resource reserve refused (owner={}, domain={}, category={}, requested={}B, available={}B): {}",
            self.owner.0,
            self.domain.as_str(),
            self.category.as_str(),
            self.requested_bytes,
            self.available_bytes,
            self.reason
        )
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct LocalNvmeSourceEntry {
    total_quota_bytes: u64,
    kv: ResourceMetrics,
    hc: ResourceMetrics,
    overhead_bytes: u64,
}

#[derive(Default, Debug)]
struct ReservationBook {
    next_owner_id: u64,
    next_vmm_id: u64,
    next_grant_id: u64,
    local_nvme_capacity_bytes: Option<u64>,
    local_nvme_sources: BTreeMap<u64, LocalNvmeSourceEntry>,
    owners: BTreeMap<ResourceOwnerId, OwnerLedgerSnapshot>,
    vmm_credits: BTreeMap<u64, VmmCreditEntry>,
    vmm_physical_handles: BTreeMap<u64, VmmPhysicalEntry>,
    snapshot_overlays: [[ResourceMetrics; ResourceCategory::COUNT]; PhysicalMemoryDomain::COUNT],
    owner_overlays: BTreeMap<
        ResourceOwnerId,
        [[ResourceMetrics; ResourceCategory::COUNT]; PhysicalMemoryDomain::COUNT],
    >,
    additive_slots: [[ResourceMetrics; ResourceCategory::COUNT]; PhysicalMemoryDomain::COUNT],
    snapshot_unattributed_external: [u64; PhysicalMemoryDomain::COUNT],
    snapshot_unattributed_rss: [u64; PhysicalMemoryDomain::COUNT],
    issued_grants: BTreeMap<u64, IssuedGrantSpec>,
    claim_grant: Option<WorkerGrantSpec>,
    worker_set: Option<worker_set::ClaimedMember>,
}

#[cfg(any(test, all(feature = "native-cuda", target_os = "linux")))]
pub(crate) struct StagingPin {
    ledger: Arc<ResourceLedger>,
    bytes: u64,
}

#[cfg(any(test, all(feature = "native-cuda", target_os = "linux")))]
impl Drop for StagingPin {
    fn drop(&mut self) {
        let ledger = &self.ledger;
        ledger.with_cross_process_book_lock(|cp, book| {
            let _pub = ledger.publish_guard(book);
            ledger.adjust_additive_locked(
                book,
                ledger.canonical_host_domain(),
                ResourceCategory::StagingBuffers,
                |s| s.pinned_bytes -= self.bytes,
            );
            ledger.publish_cross_process_best_effort(cp, book);
        });
    }
}

/// What the parent admitted for one category, and what it still owes it. Both are the parent's
/// own facts: the planning contract states the requirement, the admission owner the credit. A
/// worker's report may describe what it committed, but it cannot change either figure.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CategoryCommitment {
    pub(crate) domain: PhysicalMemoryDomain,
    pub(crate) category: ResourceCategory,
    pub(crate) requirement_bytes: u64,
    pub(crate) outstanding_credit_bytes: u64,
}

/// Request parameters for registering a parent-to-worker resource budget grant via
/// [`ResourceLedger::issue_worker_grant`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct IssueWorkerGrantInput {
    pub(crate) device_key: Option<String>,
    pub(crate) strict_ceiling: bool,
    pub(crate) authorized_bytes: [u64; PhysicalMemoryDomain::COUNT],
    pub(crate) parent_backed_bytes: [u64; PhysicalMemoryDomain::COUNT],
    pub(crate) unified_accel_authorized: u64,
    pub(crate) unified_accel_parent_backed: u64,
    /// The version of the commitment this grant carries. See `WorkerGrantSpec::commitment_version`.
    pub(crate) commitment_version: u64,
    /// What the parent admitted, per category. Both issuance paths carry the same representation.
    pub(crate) category_commitments: Vec<CategoryCommitment>,
}

/// Scoped RAII guard keeping an issued worker budget grant live in [`ResourceLedger`] and the
/// shared [`HostLedger`] cross-process directory until the child stops, fails, or is reaped.
#[derive(Debug)]
pub(crate) struct IssuedWorkerGrantGuard {
    ledger: Arc<ResourceLedger>,
    grant_id: u64,
    parent_instance_id: u64,
    directory: PathBuf,
    device_key: Option<String>,
    strict_ceiling: bool,
    /// The parent's commitment version, carried to the worker in the grant.
    commitment_version: u64,
    /// The parent's own category commitments, which only the parent may change.
    category_commitments: Mutex<Vec<CategoryCommitment>>,
    /// The newest snapshot sequence already reconciled against this grant.
    settled_sequence: AtomicU64,
    /// The newest allocation generation accepted for this grant. A stale report from an older
    /// backing generation is refused before any release.
    settled_allocation_generation: AtomicU64,
    /// Changes each time the parent changes what this grant commits. Thus an eligibility decision
    /// taken against an earlier state cannot authorize a release against a later one.
    reservation_version: AtomicU64,
    authorized_bytes: Mutex<[u64; PhysicalMemoryDomain::COUNT]>,
    unified_accel_authorized: AtomicU64,
    backed_reservations: Mutex<Vec<LedgerReservation>>,
    active: AtomicBool,
}

impl IssuedWorkerGrantGuard {
    #[inline]
    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "grant identity accessor used in tests and telemetry"
        )
    )]
    /// Accepts only a snapshot sequence newer than every sequence already reconciled against this
    /// grant. Thus a duplicate, reordered, or replayed report settles nothing.
    pub(crate) fn claim_sequence(&self, sequence: u64) -> bool {
        let mut current = self.settled_sequence.load(Ordering::Acquire);
        loop {
            if sequence <= current {
                return false;
            }
            match self.settled_sequence.compare_exchange_weak(
                current,
                sequence,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return true,
                Err(next) => current = next,
            }
        }
    }

    /// The newest snapshot sequence already reconciled against this grant.
    pub(crate) fn settled_sequence(&self) -> u64 {
        self.settled_sequence.load(Ordering::Acquire)
    }

    /// Whether a report's allocation generation is current: present, non-zero, and not older
    /// than the newest generation this grant already accepted.
    pub(crate) fn accepts_allocation_generation(&self, generation: u64) -> bool {
        generation != 0 && generation >= self.settled_allocation_generation.load(Ordering::Acquire)
    }

    /// The newest allocation generation this grant has accepted.
    pub(crate) fn settled_allocation_generation(&self) -> u64 {
        self.settled_allocation_generation.load(Ordering::Acquire)
    }

    /// Records the allocation generation a settled observation described. A generation older
    /// than one already accepted is refused.
    pub(crate) fn claim_allocation_generation(&self, generation: u64) -> bool {
        if generation == 0 {
            return false;
        }
        let mut current = self.settled_allocation_generation.load(Ordering::Acquire);
        loop {
            if generation < current {
                return false;
            }
            if generation == current {
                return true;
            }
            match self.settled_allocation_generation.compare_exchange_weak(
                current,
                generation,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return true,
                Err(next) => current = next,
            }
        }
    }

    /// The version of what this grant currently commits.
    pub(crate) fn reservation_version(&self) -> u64 {
        self.reservation_version.load(Ordering::Acquire)
    }

    /// Records that the parent changed what this grant commits. Every eligibility decision taken
    /// before this point is stale from here on.
    pub(crate) fn bump_reservation_version(&self) -> u64 {
        self.reservation_version.fetch_add(1, Ordering::AcqRel) + 1
    }

    /// The parent's commitments, as they stand now.
    pub(crate) fn category_commitments(&self) -> Vec<CategoryCommitment> {
        self.category_commitments
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    /// Replaces what the parent requires and still owes for one category. Only the parent may call
    /// this. A report never changes a commitment.
    pub(crate) fn set_category_commitment(
        &self,
        category: ResourceCategory,
        requirement_bytes: u64,
        outstanding_credit_bytes: u64,
    ) {
        let mut guard = self
            .category_commitments
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(found) = guard.iter_mut().find(|c| c.category == category)
            && (found.requirement_bytes != requirement_bytes
                || found.outstanding_credit_bytes != outstanding_credit_bytes)
        {
            found.requirement_bytes = requirement_bytes;
            found.outstanding_credit_bytes = outstanding_credit_bytes;
            drop(guard);
            self.bump_reservation_version();
        }
    }

    /// The commitment identity a report from this grant's worker must carry, and its version.
    pub(crate) fn commitment(&self) -> (String, u64) {
        (
            format!("{}:{}", self.parent_instance_id, self.grant_id),
            self.commitment_version,
        )
    }

    pub(crate) const fn grant_id(&self) -> u64 {
        self.grant_id
    }

    #[inline]
    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "parent instance identity accessor used in tests and telemetry"
        )
    )]
    pub(crate) const fn parent_instance_id(&self) -> u64 {
        self.parent_instance_id
    }

    #[cfg_attr(
        not(test),
        allow(dead_code, reason = "read by cross-process integration and unit tests")
    )]
    pub(crate) fn authorized_bytes(&self) -> [u64; PhysicalMemoryDomain::COUNT] {
        *self
            .authorized_bytes
            .lock()
            .unwrap_or_else(|e| e.into_inner())
    }

    /// Returns the structured grant payload passed to a spawned worker via
    /// [`super::HOST_LEDGER_WORKER_GRANT_ENV`].
    pub(crate) fn worker_grant_spec(&self) -> WorkerGrantSpec {
        WorkerGrantSpec {
            directory: self.directory.clone(),
            parent_pid: std::process::id(),
            parent_instance_id: self.parent_instance_id,
            grant_id: self.grant_id,
            device_key: self.device_key.clone(),
            commitment_version: self.commitment_version,
            strict_ceiling: self.strict_ceiling,
            authorized_bytes: *self
                .authorized_bytes
                .lock()
                .unwrap_or_else(|e| e.into_inner()),
            unified_accel_authorized: self.unified_accel_authorized.load(Ordering::Relaxed),
        }
    }

    /// Serializes [`Self::worker_grant_spec`] for child process environment propagation.
    pub(crate) fn encoded_env(&self) -> Result<String, EngError> {
        encode_worker_grant_env(&self.worker_grant_spec())
    }

    /// Reconciles authorized and parent-backed budgets dynamically (e.g., after post-load VRAM
    /// measurement or worker growth) while preserving single-atomic aggregate accounting.
    pub(crate) fn update_budgets(
        &self,
        authorized_bytes: [u64; PhysicalMemoryDomain::COUNT],
        parent_backed_bytes: [u64; PhysicalMemoryDomain::COUNT],
        unified_accel_authorized: u64,
        unified_accel_parent_backed: u64,
    ) -> Result<(), EngError> {
        if !self.active.load(Ordering::Acquire) {
            return Ok(());
        }
        self.ledger.with_cross_process_book_lock(|cp, book| {
            let CrossProcessLock::Locked { bridge, guard } = cp else {
                return Err(match cp {
                    CrossProcessLock::Failed { error, .. } => {
                        EngError::MemoryPlan(error.describe())
                    }
                    CrossProcessLock::Detached => EngError::MemoryPlan(
                        "host ledger bridge detached before updating worker grant".to_owned(),
                    ),
                    CrossProcessLock::Locked { .. } => unreachable!(),
                });
            };
            let prev = book
                .issued_grants
                .get(&self.grant_id)
                .cloned()
                .ok_or_else(|| {
                    EngError::BadRequest(format!("unknown worker grant {}", self.grant_id))
                })?;
            if prev.device_set.is_some() {
                return Err(EngError::MemoryPlan(
                    "cannot resize a single member of a worker set".into(),
                ));
            }
            if let Some(entry) = book.issued_grants.get_mut(&self.grant_id) {
                entry.authorized_bytes = authorized_bytes;
                entry.parent_backed_bytes = parent_backed_bytes;
                entry.unified_accel_authorized = unified_accel_authorized;
                entry.unified_accel_parent_backed = unified_accel_parent_backed;
            }
            if let Err(err) =
                bridge.publish_state_locked(guard, &self.ledger.local_physical_state_locked(book))
            {
                book.issued_grants.insert(self.grant_id, prev);
                return Err(err);
            }
            *self
                .authorized_bytes
                .lock()
                .unwrap_or_else(|e| e.into_inner()) = authorized_bytes;
            self.unified_accel_authorized
                .store(unified_accel_authorized, Ordering::Relaxed);
            Ok(())
        })
    }

    /// Atomically commits a parent reservation under this grant, counting only net physical growth
    /// not already claimed by child workers under the same grant ID.
    pub(crate) fn commit_reservation_bytes(
        &self,
        res: LedgerReservation,
        actual_backed_bytes: u64,
        occupied_bytes: u64,
        live_bytes: u64,
    ) -> Result<CommittedAllocation, (LedgerReservation, ResourceReserveError)> {
        let gid = self.active.load(Ordering::Acquire).then_some(self.grant_id);
        self.ledger.commit_reservation_for_grant(
            res,
            gid,
            actual_backed_bytes,
            occupied_bytes,
            live_bytes,
        )
    }

    /// Atomically records committed backing (checking grant-deduplicated headroom for
    /// `check_headroom` set to true) and associates it with this worker grant.
    pub(crate) fn record_committed_under_grant(
        &self,
        owner: ResourceOwnerId,
        domain: PhysicalMemoryDomain,
        category: ResourceCategory,
        backed_bytes: u64,
        check_headroom: bool,
    ) -> Result<CommittedAllocation, ResourceReserveError> {
        let gid = self.active.load(Ordering::Acquire).then_some(self.grant_id);
        self.ledger.record_committed_for_grant(
            owner,
            gid,
            domain,
            category,
            backed_bytes,
            check_headroom,
        )
    }
}

impl Drop for IssuedWorkerGrantGuard {
    fn drop(&mut self) {
        if !self.active.swap(false, Ordering::AcqRel) {
            return;
        }
        let mut owned = self
            .backed_reservations
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let drained: Vec<LedgerReservation> = owned.drain(..).collect();
        drop(owned);
        self.ledger.release_worker_grant(self.grant_id, drained);
    }
}

/// Scoped RAII reservation handle issued by [`ResourceLedger::try_reserve`].
///
/// Uncommitted credits stay accounted under `outstanding_credits` until either converted into
/// committed physical backing via [`Self::commit`] / [`Self::commit_bytes`], migrated via
/// [`Self::try_transfer`], or released cleanly on [`Self::cancel`] or `Drop`.
#[derive(Debug)]
pub(crate) struct LedgerReservation {
    ledger: Arc<ResourceLedger>,
    owner: ResourceOwnerId,
    domain: PhysicalMemoryDomain,
    category: ResourceCategory,
    reserved_bytes: u64,
    active: bool,
}

impl LedgerReservation {
    #[inline]
    pub(crate) const fn owner(&self) -> ResourceOwnerId {
        self.owner
    }

    #[inline]
    pub(crate) const fn reserved_bytes(&self) -> u64 {
        if self.active { self.reserved_bytes } else { 0 }
    }

    #[inline]
    pub(crate) const fn domain(&self) -> PhysicalMemoryDomain {
        self.domain
    }

    #[inline]
    pub(crate) const fn category(&self) -> ResourceCategory {
        self.category
    }

    /// Splits `bytes` out of this active reservation into an independent child [`LedgerReservation`]
    /// without double-reserving headroom or mutating ledger credit totals.
    pub(crate) fn split(&mut self, bytes: u64) -> Result<LedgerReservation, ResourceReserveError> {
        if !self.active || bytes > self.reserved_bytes {
            return Err(ResourceReserveError {
                owner: self.owner,
                domain: self.domain,
                category: self.category,
                requested_bytes: bytes,
                available_bytes: self.reserved_bytes(),
                reason: "split exceeds remaining LedgerReservation credits",
            });
        }
        self.reserved_bytes -= bytes;
        Ok(LedgerReservation {
            ledger: Arc::clone(&self.ledger),
            owner: self.owner,
            domain: self.domain,
            category: self.category,
            reserved_bytes: bytes,
            active: bytes > 0,
        })
    }

    /// Commits the full reserved byte budget as backed, occupied, and live physical memory.
    pub(crate) fn commit(self) -> CommittedAllocation {
        let bytes = self.reserved_bytes;
        self.commit_bytes(bytes, bytes, bytes)
            .expect("committing full reserved bytes matches already-reserved capacity")
    }

    /// Atomically transitions `self.reserved_bytes` out of `outstanding_credits` and commits
    /// `actual_backed_bytes` of backed physical memory with `occupied_bytes` and `live_bytes`.
    ///
    /// For `actual_backed_bytes > self.reserved_bytes`, admission checks the extra delta against
    /// domain headroom atomically before transitioning. On refusal, `self` stays untouched and the
    /// reservation can still be rolled back cleanly on drop.
    pub(crate) fn commit_bytes(
        self,
        actual_backed_bytes: u64,
        occupied_bytes: u64,
        live_bytes: u64,
    ) -> Result<CommittedAllocation, (Self, ResourceReserveError)> {
        if !self.active {
            return Ok(CommittedAllocation {
                ledger: Arc::clone(&self.ledger),
                owner: self.owner,
                domain: self.domain,
                category: self.category,
                backed_bytes: 0,
                occupied_bytes: 0,
                live_bytes: 0,
                verified_allocation_generation: 0,
                active: false,
            });
        }
        let ledger = Arc::clone(&self.ledger);
        ledger.commit_reservation_for_grant(
            self,
            None,
            actual_backed_bytes,
            occupied_bytes,
            live_bytes,
        )
    }

    /// Atomically migrates this reservation across owners, categories, or physical domains.
    ///
    /// Crossing into a different physical memory pool checks headroom on the destination pool
    /// before releasing the source credits. On error, the original reservation remains intact.
    pub(crate) fn try_transfer(
        &mut self,
        to_owner: ResourceOwnerId,
        to_domain: PhysicalMemoryDomain,
        to_category: ResourceCategory,
    ) -> Result<(), ResourceReserveError> {
        if !self.active
            || (self.owner == to_owner && self.domain == to_domain && self.category == to_category)
        {
            return Ok(());
        }
        let ledger = &self.ledger;
        ledger.with_cross_process_book_lock(|cp, book| {
            ledger.check_transfer_headroom_with_cp_locked(
                cp,
                book,
                to_owner,
                self.domain,
                to_domain,
                to_category,
                self.reserved_bytes,
            )?;
            let _pub = ledger.publish_guard(book);
            let from_owner = self.owner;
            let from_domain = self.domain;
            let from_category = self.category;
            let bytes = self.reserved_bytes;
            ledger.transfer_credits_locked(
                book,
                from_owner,
                from_domain,
                from_category,
                to_owner,
                to_domain,
                to_category,
                bytes,
            );
            if ledger.publish_cross_process_locked(cp, book).is_err() {
                ledger.transfer_credits_locked(
                    book,
                    to_owner,
                    to_domain,
                    to_category,
                    from_owner,
                    from_domain,
                    from_category,
                    bytes,
                );
                return Err(ResourceReserveError {
                    owner: to_owner,
                    domain: to_domain,
                    category: to_category,
                    requested_bytes: bytes,
                    available_bytes: 0,
                    reason: "cross-process host ledger publish failed",
                });
            }
            self.owner = to_owner;
            self.domain = to_domain;
            self.category = to_category;
            Ok(())
        })
    }

    /// Cancels this reservation explicitly, releasing all held credits immediately.
    pub(crate) fn cancel(self) {
        drop(self);
    }
}

impl Drop for LedgerReservation {
    fn drop(&mut self) {
        if !self.active {
            return;
        }
        self.active = false;
        let bytes = self.reserved_bytes;
        self.ledger.with_cross_process_book_lock(|cp, book| {
            let _pub = self.ledger.publish_guard(book);
            self.ledger
                .release_credits_locked(book, self.owner, self.domain, self.category, bytes);
            self.ledger.publish_cross_process_best_effort(cp, book);
        });
    }
}

/// Scoped RAII handle accounting logical capacity and reserved VA space on [`ResourceLedger`]
/// (normalized via `slot_domain` on unified-memory topologies) without consuming physical headroom.
#[derive(Debug)]
pub(crate) struct LogicalReservation {
    ledger: Arc<ResourceLedger>,
    owner: ResourceOwnerId,
    domain: PhysicalMemoryDomain,
    category: ResourceCategory,
    logical_bytes: u64,
    reserved_va_bytes: u64,
    active: bool,
}

impl LogicalReservation {
    #[inline]
    pub(crate) const fn logical_bytes(&self) -> u64 {
        if self.active { self.logical_bytes } else { 0 }
    }

    #[inline]
    pub(crate) const fn reserved_va_bytes(&self) -> u64 {
        if self.active {
            self.reserved_va_bytes
        } else {
            0
        }
    }

    /// Releases the logical capacity and reserved VA contribution explicitly.
    pub(crate) fn cancel(self) {
        drop(self);
    }
}

impl Drop for LogicalReservation {
    fn drop(&mut self) {
        if !self.active {
            return;
        }
        self.active = false;
        let logical = self.logical_bytes;
        let va = self.reserved_va_bytes;
        let mut book = self.ledger.lock_book();
        let slot_dom = self.ledger.slot_domain(self.domain);
        self.ledger
            .adjust_additive_locked(&mut book, slot_dom, self.category, |slot| {
                slot.logical_bytes = slot.logical_bytes.saturating_sub(logical);
                slot.reserved_va_bytes = slot.reserved_va_bytes.saturating_sub(va);
            });
        if let Some(st) = book.owners.get_mut(&self.owner) {
            st.logical_bytes = st.logical_bytes.saturating_sub(logical);
            st.reserved_va_bytes = st.reserved_va_bytes.saturating_sub(va);
        }
    }
}

/// Scoped RAII handle owning committed physical backing in [`ResourceLedger`].
///
/// Automatically decrements backed, occupied, and live bytes for both category and registered owner
/// upon release on teardown, rollback, or drop.
#[derive(Debug)]
pub(crate) struct CommittedAllocation {
    ledger: Arc<ResourceLedger>,
    owner: ResourceOwnerId,
    domain: PhysicalMemoryDomain,
    category: ResourceCategory,
    backed_bytes: u64,
    occupied_bytes: u64,
    live_bytes: u64,
    /// Newest allocation generation whose report authorized a release or occupancy update.
    verified_allocation_generation: u64,
    active: bool,
}

impl CommittedAllocation {
    #[cfg(all(test, feature = "native-cuda", target_os = "linux"))]
    pub(crate) fn assert_funded_by(&self, ledger: &Arc<ResourceLedger>) {
        assert!(
            self.active && Arc::ptr_eq(&self.ledger, ledger),
            "state bound to a different ledger than its backing"
        );
    }

    #[inline]
    pub(crate) const fn owner(&self) -> ResourceOwnerId {
        self.owner
    }

    #[inline]
    pub(crate) const fn domain(&self) -> PhysicalMemoryDomain {
        self.domain
    }

    #[inline]
    pub(crate) const fn category(&self) -> ResourceCategory {
        self.category
    }

    #[inline]
    pub(crate) const fn backed_bytes(&self) -> u64 {
        if self.active { self.backed_bytes } else { 0 }
    }

    #[inline]
    pub(crate) const fn occupied_bytes(&self) -> u64 {
        if self.active { self.occupied_bytes } else { 0 }
    }

    #[inline]
    pub(crate) const fn live_bytes(&self) -> u64 {
        if self.active { self.live_bytes } else { 0 }
    }

    /// Updates occupied and live byte watermark within committed `backed_bytes`.
    pub(crate) fn update_occupancy(&mut self, occupied_bytes: u64, live_bytes: u64) {
        if !self.active {
            return;
        }
        let next_occ = occupied_bytes.min(self.backed_bytes);
        let next_live = live_bytes.min(self.backed_bytes);
        let prev_occ = self.occupied_bytes;
        let prev_live = self.live_bytes;
        let mut book = self.ledger.lock_book();
        let slot_dom = self.ledger.slot_domain(self.domain);
        self.ledger
            .adjust_additive_locked(&mut book, slot_dom, self.category, |slot| {
                slot.occupied_bytes = slot
                    .occupied_bytes
                    .saturating_sub(prev_occ)
                    .saturating_add(next_occ);
                slot.live_bytes = slot
                    .live_bytes
                    .saturating_sub(prev_live)
                    .saturating_add(next_live);
            });
        if let Some(st) = book.owners.get_mut(&self.owner) {
            st.occupied_bytes = st
                .occupied_bytes
                .saturating_sub(prev_occ)
                .saturating_add(next_occ);
            st.live_bytes = st
                .live_bytes
                .saturating_sub(prev_live)
                .saturating_add(next_live);
            st.peak_live_bytes = max_u64(st.peak_live_bytes, st.live_bytes);
        }
        self.occupied_bytes = next_occ;
        self.live_bytes = next_live;
    }

    /// Releases committed backing the parent no longer requires, in one cross-process
    /// transaction, using only a [`VerifiedExcess`] token produced by an authoritative accounting
    /// report. The token must match this allocation's domain, category, current backed bytes,
    /// and generation. Thus a stale, foreign, absent, or unbound claim releases nothing. Occupied
    /// and live watermarks shrink with the backing that held them,
    /// so `live <= occupied <= backed` still holds. Logical reservation and reserved VA are
    /// untouched. Returns the bytes actually released.
    pub(crate) fn release_backed(&mut self, authorization: VerifiedExcess) -> u64 {
        if !self.active
            || authorization.bytes() == 0
            || authorization.domain() != self.domain
            || authorization.category() != self.category
            || authorization.parent_backed_bytes() != self.backed_bytes
            || authorization.allocation_generation() == 0
            || authorization.allocation_generation() < self.verified_allocation_generation
        {
            return 0;
        }
        let released = authorization.bytes().min(self.backed_bytes);
        if released == 0 {
            return 0;
        }
        let occupied = self.occupied_bytes.min(released);
        let live = self.live_bytes.min(released);
        self.ledger.with_cross_process_book_lock(|cp, book| {
            let _pub = self.ledger.publish_guard(book);
            let slot_dom = self.ledger.slot_domain(self.domain);
            self.ledger
                .adjust_additive_locked(book, slot_dom, self.category, |slot| {
                    slot.backed_bytes = slot.backed_bytes.saturating_sub(released);
                    slot.occupied_bytes = slot.occupied_bytes.saturating_sub(occupied);
                    slot.live_bytes = slot.live_bytes.saturating_sub(live);
                });
            if self.ledger.is_unified_accel(self.domain) {
                saturating_fetch_sub(&self.ledger.unified_accel_backed, released);
            }
            if let Some(st) = book.owners.get_mut(&self.owner) {
                let d = self.domain.index();
                st.backed_bytes = st.backed_bytes.saturating_sub(released);
                st.domain_backed[d] = st.domain_backed[d].saturating_sub(released);
                st.occupied_bytes = st.occupied_bytes.saturating_sub(occupied);
                st.live_bytes = st.live_bytes.saturating_sub(live);
            }
            self.ledger.publish_cross_process_best_effort(cp, book);
        });
        self.backed_bytes = self.backed_bytes.saturating_sub(released);
        self.occupied_bytes = self.occupied_bytes.saturating_sub(occupied);
        self.live_bytes = self.live_bytes.saturating_sub(live);
        self.verified_allocation_generation = authorization.allocation_generation();
        released
    }

    /// Atomically migrates committed physical backing between owners, categories, or domains.
    pub(crate) fn try_transfer(
        &mut self,
        to_owner: ResourceOwnerId,
        to_domain: PhysicalMemoryDomain,
        to_category: ResourceCategory,
    ) -> Result<(), ResourceReserveError> {
        if !self.active
            || (self.owner == to_owner && self.domain == to_domain && self.category == to_category)
        {
            return Ok(());
        }
        let ledger = &self.ledger;
        ledger.with_cross_process_book_lock(|cp, book| {
            ledger.check_transfer_headroom_with_cp_locked(
                cp,
                book,
                to_owner,
                self.domain,
                to_domain,
                to_category,
                self.backed_bytes,
            )?;
            let _pub = ledger.publish_guard(book);
            let from_owner = self.owner;
            let from_domain = self.domain;
            let from_category = self.category;
            let backed = self.backed_bytes;
            let occupied = self.occupied_bytes;
            let live = self.live_bytes;
            ledger.transfer_committed_locked(
                book,
                from_owner,
                from_domain,
                from_category,
                to_owner,
                to_domain,
                to_category,
                backed,
                occupied,
                live,
            );
            if ledger.publish_cross_process_locked(cp, book).is_err() {
                ledger.transfer_committed_locked(
                    book,
                    to_owner,
                    to_domain,
                    to_category,
                    from_owner,
                    from_domain,
                    from_category,
                    backed,
                    occupied,
                    live,
                );
                return Err(ResourceReserveError {
                    owner: to_owner,
                    domain: to_domain,
                    category: to_category,
                    requested_bytes: backed,
                    available_bytes: 0,
                    reason: "cross-process host ledger publish failed",
                });
            }
            self.owner = to_owner;
            self.domain = to_domain;
            self.category = to_category;
            Ok(())
        })
    }
}

impl Drop for CommittedAllocation {
    fn drop(&mut self) {
        if !self.active {
            return;
        }
        self.active = false;
        let backed = self.backed_bytes;
        let occupied = self.occupied_bytes;
        let live = self.live_bytes;
        self.ledger.with_cross_process_book_lock(|cp, book| {
            let _pub = self.ledger.publish_guard(book);
            let slot_dom = self.ledger.slot_domain(self.domain);
            self.ledger
                .adjust_additive_locked(book, slot_dom, self.category, |slot| {
                    slot.backed_bytes = slot.backed_bytes.saturating_sub(backed);
                    slot.occupied_bytes = slot.occupied_bytes.saturating_sub(occupied);
                    slot.live_bytes = slot.live_bytes.saturating_sub(live);
                });
            if self.ledger.is_unified_accel(self.domain) {
                saturating_fetch_sub(&self.ledger.unified_accel_backed, backed);
            }
            if let Some(st) = book.owners.get_mut(&self.owner) {
                let d = self.domain.index();
                st.backed_bytes = st.backed_bytes.saturating_sub(backed);
                st.domain_backed[d] = st.domain_backed[d].saturating_sub(backed);
                st.occupied_bytes = st.occupied_bytes.saturating_sub(occupied);
                st.live_bytes = st.live_bytes.saturating_sub(live);
            }
            self.ledger.publish_cross_process_best_effort(cp, book);
        });
    }
}

/// Unwind-safe writer-serialized seqlock bracket preventing lock-free [`ResourceLedger::snapshot`]
/// readers from observing intermediate states across multi-field or multi-slot transactions.
struct PublishGuard<'a> {
    seq: &'a AtomicU64,
    next_even: Option<u64>,
}

impl Drop for PublishGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        if let Some(even) = self.next_even {
            self.seq.store(even, Ordering::Release);
        }
    }
}

#[derive(Clone, Copy)]
enum CrossProcessLock<'a> {
    Detached,
    Locked {
        bridge: &'a HostPhysicalBridge,
        guard: &'a super::host_ledger::BridgeLockGuard<'a>,
    },
    Failed {
        #[allow(dead_code)]
        bridge: &'a HostPhysicalBridge,
        error: &'a EngError,
    },
}

static SHARED_DEVICE_LEDGERS: OnceLock<Mutex<BTreeMap<String, Weak<ResourceLedger>>>> =
    OnceLock::new();

/// The snapshot taken before KV mapping may cover previously loaded conventional experts,
/// but never this engine's new KV. A registry join must not deduct another engine's baseline.
#[cfg(any(feature = "native-cuda", test))]
#[derive(Clone)]
pub(crate) struct VmmAdmission {
    pub(crate) ledger: Arc<ResourceLedger>,
    pub(crate) snapshot_covers_experts: bool,
}

#[cfg(any(feature = "native-cuda", test))]
impl VmmAdmission {
    fn acquire(
        key: &str,
        supplied: Option<&Arc<ResourceLedger>>,
        build: impl FnOnce() -> Result<Arc<ResourceLedger>, EngError>,
    ) -> Result<Self, EngError> {
        let (ledger, inserted) =
            ResourceLedger::shared_or_insert_for_device(key, || match supplied {
                Some(existing) => {
                    #[cfg(feature = "native-cuda")]
                    existing.check_stepper_worker_grant(key)?;
                    Ok(Arc::clone(existing))
                }
                None => build(),
            })?;
        if supplied.is_some_and(|s| !Arc::ptr_eq(s, &ledger)) {
            return Err(EngError::MemoryPlan(
                "VMM backing conflicts with the live device ledger".into(),
            ));
        }
        #[cfg(feature = "native-cuda")]
        ledger.check_stepper_worker_grant(key)?;
        Ok(Self {
            ledger,
            snapshot_covers_experts: inserted && supplied.is_none(),
        })
    }

    #[cfg(feature = "native-cuda")]
    pub(crate) fn cuda(
        ctx: &crate::kernels::cuda::CudaContext,
        supplied: Option<Arc<ResourceLedger>>,
    ) -> Result<Self, EngError> {
        let key = ctx.physical_device_key();
        // A worker set must already have been claimed; never open an independent scalar ledger.
        let worker = ResourceLedger::cuda_worker_set_arc(std::slice::from_ref(ctx))?;
        Self::acquire(&key, supplied.as_ref().or(worker.as_ref()), || {
            ResourceLedger::cuda_device_snapshot(key.clone(), ctx.memory_info()?)
        })
    }
}

/// Lock-free, fixed-size shared physical-resource accounting ledger.
#[derive(Debug)]
pub(crate) struct ResourceLedger {
    topology: MemoryTopology,
    snapshot_seq: AtomicU64,
    slots: [[AtomicMetricSlot; ResourceCategory::COUNT]; PhysicalMemoryDomain::COUNT],
    domain_overhead: [AtomicMetricSlot; PhysicalMemoryDomain::COUNT],
    domain_peak_live: [AtomicU64; PhysicalMemoryDomain::COUNT],
    unified_accel_reserved: AtomicU64,
    unified_accel_backed: AtomicU64,
    local_nvme_capacity_has: AtomicBool,
    local_nvme_capacity_bytes: AtomicU64,
    cross_process_active: AtomicBool,
    cross_process: Mutex<Option<Arc<HostPhysicalBridge>>>,
    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    step_owner: OnceLock<ResourceOwnerId>,
    book: Mutex<ReservationBook>,
}

const fn empty_category_row() -> [AtomicMetricSlot; ResourceCategory::COUNT] {
    [
        AtomicMetricSlot::new(),
        AtomicMetricSlot::new(),
        AtomicMetricSlot::new(),
        AtomicMetricSlot::new(),
        AtomicMetricSlot::new(),
        AtomicMetricSlot::new(),
        AtomicMetricSlot::new(),
        AtomicMetricSlot::new(),
        AtomicMetricSlot::new(),
        AtomicMetricSlot::new(),
    ]
}

const fn empty_overlay_row() -> [ResourceMetrics; ResourceCategory::COUNT] {
    [ResourceMetrics::ZERO; ResourceCategory::COUNT]
}

const fn empty_overlay_matrix()
-> [[ResourceMetrics; ResourceCategory::COUNT]; PhysicalMemoryDomain::COUNT] {
    [
        empty_overlay_row(),
        empty_overlay_row(),
        empty_overlay_row(),
        empty_overlay_row(),
    ]
}

impl ResourceLedger {
    /// Creates a zeroed ledger for `topology`.
    pub(crate) const fn new(topology: MemoryTopology) -> Self {
        Self {
            topology,
            snapshot_seq: AtomicU64::new(0),
            slots: [
                empty_category_row(),
                empty_category_row(),
                empty_category_row(),
                empty_category_row(),
            ],
            domain_overhead: [
                AtomicMetricSlot::new(),
                AtomicMetricSlot::new(),
                AtomicMetricSlot::new(),
                AtomicMetricSlot::new(),
            ],
            domain_peak_live: [
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
            ],
            unified_accel_reserved: AtomicU64::new(0),
            unified_accel_backed: AtomicU64::new(0),
            local_nvme_capacity_has: AtomicBool::new(false),
            local_nvme_capacity_bytes: AtomicU64::new(0),
            cross_process_active: AtomicBool::new(false),
            cross_process: Mutex::new(None),
            #[cfg(all(feature = "native-cuda", target_os = "linux"))]
            step_owner: OnceLock::new(),
            book: Mutex::new(ReservationBook {
                next_owner_id: 1,
                next_vmm_id: 1,
                next_grant_id: 1,
                local_nvme_capacity_bytes: None,
                local_nvme_sources: BTreeMap::new(),
                owners: BTreeMap::new(),
                vmm_credits: BTreeMap::new(),
                vmm_physical_handles: BTreeMap::new(),
                snapshot_overlays: empty_overlay_matrix(),
                owner_overlays: BTreeMap::new(),
                additive_slots: empty_overlay_matrix(),
                snapshot_unattributed_external: [0; PhysicalMemoryDomain::COUNT],
                snapshot_unattributed_rss: [0; PhysicalMemoryDomain::COUNT],
                issued_grants: BTreeMap::new(),
                claim_grant: None,
                worker_set: None,
            }),
        }
    }

    fn lock_book(&self) -> MutexGuard<'_, ReservationBook> {
        self.book.lock().unwrap_or_else(|e| e.into_inner())
    }

    #[inline]
    fn with_cross_process_book_lock<R>(
        &self,
        f: impl FnOnce(CrossProcessLock<'_>, &mut ReservationBook) -> R,
    ) -> R {
        loop {
            if !self.cross_process_active.load(Ordering::Acquire) {
                let mut book = self.lock_book();
                if self.cross_process_active.load(Ordering::Acquire) {
                    continue;
                }
                return f(CrossProcessLock::Detached, &mut book);
            }
            let bridge_opt = self
                .cross_process
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clone();
            let Some(bridge_arc) = bridge_opt else {
                let mut book = self.lock_book();
                if self.cross_process_active.load(Ordering::Acquire) {
                    continue;
                }
                return f(CrossProcessLock::Detached, &mut book);
            };
            match bridge_arc.lock_exclusive() {
                Ok(guard) => {
                    let mut book = self.lock_book();
                    let same_bridge = self
                        .cross_process
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .as_ref()
                        .is_some_and(|cur| Arc::ptr_eq(cur, &bridge_arc));
                    if !same_bridge && self.cross_process_active.load(Ordering::Acquire) {
                        drop(book);
                        drop(guard);
                        continue;
                    }
                    return f(
                        CrossProcessLock::Locked {
                            bridge: &bridge_arc,
                            guard: &guard,
                        },
                        &mut book,
                    );
                }
                Err(err) => {
                    let mut book = self.lock_book();
                    return f(
                        CrossProcessLock::Failed {
                            bridge: &bridge_arc,
                            error: &err,
                        },
                        &mut book,
                    );
                }
            }
        }
    }

    fn local_physical_state_locked(&self, book: &ReservationBook) -> LocalPhysicalState {
        let mut healthy_backed_bytes = [0u64; PhysicalMemoryDomain::COUNT];
        let mut outstanding_credits = [0u64; PhysicalMemoryDomain::COUNT];
        for (d, row) in self.slots.iter().enumerate() {
            for slot in row {
                let backed = slot.backed_bytes.load(Ordering::Relaxed);
                let quar = slot.quarantined_bytes.load(Ordering::Relaxed);
                healthy_backed_bytes[d] =
                    healthy_backed_bytes[d].saturating_add(backed.saturating_sub(quar));
                outstanding_credits[d] = outstanding_credits[d]
                    .saturating_add(slot.outstanding_credits.load(Ordering::Relaxed));
            }
        }
        let unified_accel_quar: u64 = book
            .vmm_physical_handles
            .values()
            .filter(|entry| entry.quarantined && self.is_unified_accel(entry.domain))
            .map(|entry| entry.bytes)
            .fold(0u64, u64::saturating_add);
        let unified_accel_healthy_backed = self
            .unified_accel_backed
            .load(Ordering::Relaxed)
            .saturating_sub(unified_accel_quar);
        let unified_accel_credits = self.unified_accel_reserved.load(Ordering::Relaxed);
        LocalPhysicalState {
            claim_free_floor: book
                .worker_set
                .as_ref()
                .map_or(0, |member| member.free_floor),
            pinned_host_bytes: self.slots[self.canonical_host_domain().index()]
                .iter()
                .map(|s| s.pinned_bytes.load(Ordering::Relaxed))
                .chain(
                    book.issued_grants
                        .values()
                        .filter_map(|g| g.device_set.map(|set| set.pinned)),
                )
                .fold(0, u64::saturating_add),
            healthy_backed_bytes,
            outstanding_credits,
            unified_accel_healthy_backed,
            unified_accel_credits,
            claim_grant: book
                .claim_grant
                .as_ref()
                .map(|g| (g.parent_instance_id, g.grant_id)),
            issued_grants: book.issued_grants.values().cloned().collect(),
        }
    }

    fn publish_cross_process_locked(
        &self,
        cp: CrossProcessLock<'_>,
        book: &ReservationBook,
    ) -> Result<(), EngError> {
        match cp {
            CrossProcessLock::Detached => Ok(()),
            CrossProcessLock::Failed { error, .. } => Err(EngError::MemoryPlan(error.describe())),
            CrossProcessLock::Locked { bridge, guard } => {
                bridge.publish_state_locked(guard, &self.local_physical_state_locked(book))
            }
        }
    }

    fn publish_cross_process_best_effort(&self, cp: CrossProcessLock<'_>, book: &ReservationBook) {
        if let Err(err) = self.publish_cross_process_locked(cp, book) {
            eprintln!(
                "resource_ledger: warning: failed to update cross-process host ledger state: {}",
                err.describe()
            );
        }
    }

    /// Enters the writer-serialized publish window while `self.book` is held.
    ///
    /// Nested calls inside the same `book` transaction return a no-op guard so the outermost
    /// transaction publishes all slot, overhead, and unified-accelerator updates atomically.
    #[inline]
    fn publish_guard<'a>(&'a self, _book: &ReservationBook) -> PublishGuard<'a> {
        let cur = self.snapshot_seq.load(Ordering::Relaxed);
        if (cur & 1) == 0 {
            self.snapshot_seq
                .store(cur.wrapping_add(1), Ordering::Relaxed);
            std::sync::atomic::fence(Ordering::AcqRel);
            PublishGuard {
                seq: &self.snapshot_seq,
                next_even: Some(cur.wrapping_add(2)),
            }
        } else {
            PublishGuard {
                seq: &self.snapshot_seq,
                next_even: None,
            }
        }
    }

    #[inline]
    fn sync_slot_locked(
        &self,
        book: &ReservationBook,
        domain: PhysicalMemoryDomain,
        category: ResourceCategory,
    ) -> ResourceMetrics {
        let _pub = self.publish_guard(book);
        let d = domain.index();
        let c = category.index();
        let mut combined = book.snapshot_overlays[d][c].saturating_add(book.additive_slots[d][c]);
        for overlay in book.owner_overlays.values() {
            combined = combined.saturating_add(overlay[d][c]);
        }
        self.slots[d][c].store(combined);
        self.refresh_domain_peak(domain);
        combined
    }

    #[inline]
    fn adjust_additive_locked(
        &self,
        book: &mut ReservationBook,
        slot_dom: PhysicalMemoryDomain,
        category: ResourceCategory,
        f: impl FnOnce(&mut ResourceMetrics),
    ) -> ResourceMetrics {
        let entry = &mut book.additive_slots[slot_dom.index()][category.index()];
        f(entry);
        entry.peak_live_bytes = max_u64(entry.peak_live_bytes, entry.live_bytes);
        self.sync_slot_locked(book, slot_dom, category)
    }

    #[inline]
    fn set_category_for_owner_locked(
        &self,
        book: &mut ReservationBook,
        owner: Option<ResourceOwnerId>,
        domain: PhysicalMemoryDomain,
        category: ResourceCategory,
        mut metrics: ResourceMetrics,
    ) {
        let d = domain.index();
        let c = category.index();
        match owner {
            None => {
                metrics.peak_live_bytes = max_u64(
                    book.snapshot_overlays[d][c].peak_live_bytes,
                    max_u64(metrics.peak_live_bytes, metrics.live_bytes),
                );
                book.snapshot_overlays[d][c] = metrics;
            }
            Some(owner_id) => {
                let mat = book
                    .owner_overlays
                    .entry(owner_id)
                    .or_insert_with(empty_overlay_matrix);
                metrics.peak_live_bytes = max_u64(
                    mat[d][c].peak_live_bytes,
                    max_u64(metrics.peak_live_bytes, metrics.live_bytes),
                );
                mat[d][c] = metrics;
            }
        }
        let _ = self.sync_slot_locked(book, domain, category);
    }

    #[inline]
    fn set_category_locked(
        &self,
        book: &mut ReservationBook,
        domain: PhysicalMemoryDomain,
        category: ResourceCategory,
        metrics: ResourceMetrics,
    ) {
        self.set_category_for_owner_locked(book, None, domain, category, metrics);
    }

    #[inline]
    pub(crate) fn slot_domain(&self, domain: PhysicalMemoryDomain) -> PhysicalMemoryDomain {
        if self.topology.is_unified() && !matches!(domain, PhysicalMemoryDomain::LocalNvme) {
            PhysicalMemoryDomain::UnifiedMemory
        } else {
            domain
        }
    }

    #[inline]
    fn is_unified_accel(&self, domain: PhysicalMemoryDomain) -> bool {
        self.topology.is_unified() && domain == PhysicalMemoryDomain::DiscreteDevice
    }

    #[inline]
    fn same_physical_pool(&self, a: PhysicalMemoryDomain, b: PhysicalMemoryDomain) -> bool {
        if a == b {
            return true;
        }
        self.topology.is_unified()
            && a != PhysicalMemoryDomain::LocalNvme
            && b != PhysicalMemoryDomain::LocalNvme
    }

    #[allow(clippy::too_many_arguments)]
    fn check_transfer_headroom_with_cp_locked(
        &self,
        cp: CrossProcessLock<'_>,
        book: &ReservationBook,
        to_owner: ResourceOwnerId,
        from_domain: PhysicalMemoryDomain,
        to_domain: PhysicalMemoryDomain,
        to_category: ResourceCategory,
        requested_bytes: u64,
    ) -> Result<(), ResourceReserveError> {
        debug_assert_eq!(
            self.snapshot_seq.load(Ordering::Relaxed) & 1,
            0,
            "ResourceLedger::check_transfer_headroom_with_cp_locked called while PublishGuard is active"
        );
        if from_domain == to_domain {
            return Ok(());
        }
        if self.same_physical_pool(from_domain, to_domain) {
            // Within a unified physical pool, moving host/unified bytes into DiscreteDevice
            // leaves total physical pool usage unchanged while still bounded by the accelerator ceiling.
            if to_domain == PhysicalMemoryDomain::DiscreteDevice {
                let available_bytes = match cp {
                    CrossProcessLock::Detached => {
                        let accel_cap = self.topology.accelerator_budget_bytes();
                        let snap = self.snapshot();
                        let accel_used = snap
                            .domain(PhysicalMemoryDomain::DiscreteDevice)
                            .committed_physical_bytes()
                            .saturating_add(snap.unified_accel_committed_bytes);
                        accel_cap.saturating_sub(accel_used)
                    }
                    CrossProcessLock::Failed { .. } => {
                        return Err(ResourceReserveError {
                            owner: to_owner,
                            domain: to_domain,
                            category: to_category,
                            requested_bytes,
                            available_bytes: 0,
                            reason: "cross-process host ledger check failed",
                        });
                    }
                    CrossProcessLock::Locked { bridge, guard } => {
                        let peer_snap = match bridge.snapshot_peers_locked(guard) {
                            Ok(s) => s,
                            Err(_) => {
                                return Err(ResourceReserveError {
                                    owner: to_owner,
                                    domain: to_domain,
                                    category: to_category,
                                    requested_bytes,
                                    available_bytes: 0,
                                    reason: "cross-process host ledger check failed",
                                });
                            }
                        };
                        let self_state = self.local_physical_state_locked(book);
                        let over_d = self.domain_overhead
                            [PhysicalMemoryDomain::DiscreteDevice.index()]
                        .load();
                        peer_snap.headroom_for_self(
                            bridge.instance_id(),
                            bridge.device_key(),
                            &self_state,
                            book.claim_grant.as_ref(),
                            CrossProcessPool::UnifiedAccel,
                            self.topology.accelerator_budget_bytes(),
                            over_d
                                .static_reserve_bytes
                                .saturating_add(over_d.outstanding_credits),
                            over_d.external_usage_bytes,
                        )
                    }
                };
                if requested_bytes > available_bytes {
                    return Err(ResourceReserveError {
                        owner: to_owner,
                        domain: to_domain,
                        category: to_category,
                        requested_bytes,
                        available_bytes,
                        reason: "insufficient accelerator working-set ceiling headroom",
                    });
                }
            }
            return Ok(());
        }
        self.check_headroom_with_cp_locked(
            cp,
            book,
            to_owner,
            to_domain,
            to_category,
            requested_bytes,
        )
    }

    fn domain_capacity_for_reserve(
        &self,
        book: &ReservationBook,
        domain: PhysicalMemoryDomain,
    ) -> u64 {
        match (self.topology, domain) {
            (
                MemoryTopology::Discrete {
                    device_capacity_bytes,
                    ..
                },
                PhysicalMemoryDomain::DiscreteDevice,
            ) => device_capacity_bytes,
            (
                MemoryTopology::Discrete {
                    host_capacity_bytes,
                    ..
                },
                PhysicalMemoryDomain::HostRam,
            ) => host_capacity_bytes,
            (MemoryTopology::Discrete { .. }, PhysicalMemoryDomain::UnifiedMemory) => 0,
            (MemoryTopology::Unified { .. }, PhysicalMemoryDomain::DiscreteDevice) => {
                self.topology.accelerator_budget_bytes()
            }
            (
                MemoryTopology::Unified { .. },
                PhysicalMemoryDomain::HostRam | PhysicalMemoryDomain::UnifiedMemory,
            ) => self.topology.total_physical_capacity_bytes(),
            (_, PhysicalMemoryDomain::LocalNvme) => book
                .local_nvme_capacity_bytes
                .unwrap_or_else(|| self.local_nvme_logical_or_cap(book)),
        }
    }

    fn local_nvme_logical_or_cap(&self, _book: &ReservationBook) -> u64 {
        debug_assert_eq!(
            self.snapshot_seq.load(Ordering::Relaxed) & 1,
            0,
            "ResourceLedger::local_nvme_logical_or_cap called while PublishGuard is active"
        );
        let mut sum = 0u64;
        for slot in &self.slots[PhysicalMemoryDomain::LocalNvme.index()] {
            sum = sum.saturating_add(slot.logical_bytes.load(Ordering::Relaxed));
        }
        sum.saturating_add(
            self.domain_overhead[PhysicalMemoryDomain::LocalNvme.index()]
                .static_reserve_bytes
                .load(Ordering::Relaxed),
        )
    }

    fn domain_headroom_locked(&self, book: &ReservationBook, domain: PhysicalMemoryDomain) -> u64 {
        debug_assert_eq!(
            self.snapshot_seq.load(Ordering::Relaxed) & 1,
            0,
            "ResourceLedger::domain_headroom_locked called while PublishGuard is active"
        );
        let snap = self.snapshot();
        if self.topology.is_unified() && !matches!(domain, PhysicalMemoryDomain::LocalNvme) {
            let pool_cap = self.topology.total_physical_capacity_bytes();
            let pool_used = snap.effective_physical.committed_physical_bytes();
            let pool_avail = pool_cap.saturating_sub(pool_used);
            if domain == PhysicalMemoryDomain::DiscreteDevice {
                let accel_cap = self.topology.accelerator_budget_bytes();
                let accel_used = snap
                    .domain(PhysicalMemoryDomain::DiscreteDevice)
                    .committed_physical_bytes()
                    .saturating_add(snap.unified_accel_committed_bytes);
                return pool_avail.min(accel_cap.saturating_sub(accel_used));
            }
            return pool_avail;
        }
        let cap = self.domain_capacity_for_reserve(book, domain);
        let used = snap.domain(domain).committed_physical_bytes();
        cap.saturating_sub(used)
    }

    fn domain_headroom_with_cp_locked(
        &self,
        cp: CrossProcessLock<'_>,
        book: &ReservationBook,
        domain: PhysicalMemoryDomain,
    ) -> Result<u64, EngError> {
        let CrossProcessLock::Locked { bridge, guard } = cp else {
            return match cp {
                CrossProcessLock::Detached => Ok(self.domain_headroom_locked(book, domain)),
                CrossProcessLock::Failed { error, .. } => {
                    Err(EngError::MemoryPlan(error.describe()))
                }
                CrossProcessLock::Locked { .. } => unreachable!(),
            };
        };
        let peer_snap = bridge.snapshot_peers_locked(guard)?;
        let self_state = self.local_physical_state_locked(book);
        if self.topology.is_unified() && !matches!(domain, PhysicalMemoryDomain::LocalNvme) {
            let snap = self.snapshot();
            let over_u = snap.domain_overhead[PhysicalMemoryDomain::UnifiedMemory.index()];
            let over_d = snap.domain_overhead[PhysicalMemoryDomain::DiscreteDevice.index()];
            let over_h = snap.domain_overhead[PhysicalMemoryDomain::HostRam.index()];
            let eff_over = over_u.component_max(over_d).component_max(over_h);
            let pool_avail = peer_snap.headroom_for_self(
                bridge.instance_id(),
                bridge.device_key(),
                &self_state,
                book.claim_grant.as_ref(),
                CrossProcessPool::UnifiedMemory,
                self.topology.total_physical_capacity_bytes(),
                eff_over
                    .static_reserve_bytes
                    .saturating_add(eff_over.outstanding_credits),
                eff_over.external_usage_bytes,
            );
            if domain == PhysicalMemoryDomain::DiscreteDevice {
                let accel_avail = peer_snap.headroom_for_self(
                    bridge.instance_id(),
                    bridge.device_key(),
                    &self_state,
                    book.claim_grant.as_ref(),
                    CrossProcessPool::UnifiedAccel,
                    self.topology.accelerator_budget_bytes(),
                    over_d
                        .static_reserve_bytes
                        .saturating_add(over_d.outstanding_credits),
                    over_d.external_usage_bytes,
                );
                return Ok(pool_avail.min(accel_avail));
            }
            return Ok(pool_avail);
        }
        Ok(self.separate_pool_headroom(bridge, book, &peer_snap, &self_state, domain, 0))
    }

    fn separate_pool_headroom(
        &self,
        bridge: &HostPhysicalBridge,
        book: &ReservationBook,
        peer_snap: &CrossProcessSnapshot,
        self_state: &LocalPhysicalState,
        domain: PhysicalMemoryDomain,
        free_floor: u64,
    ) -> u64 {
        let cp_pool = match domain {
            PhysicalMemoryDomain::DiscreteDevice => CrossProcessPool::DiscreteDevice,
            PhysicalMemoryDomain::HostRam => CrossProcessPool::HostRam,
            PhysicalMemoryDomain::UnifiedMemory => CrossProcessPool::UnifiedMemory,
            PhysicalMemoryDomain::LocalNvme => CrossProcessPool::LocalNvme,
        };
        let mut cap = self.domain_capacity_for_reserve(book, domain);
        if domain == PhysicalMemoryDomain::DiscreteDevice {
            let floor = peer_snap.device_free_floor(bridge.device_key(), self_state);
            cap = cap.saturating_sub(floor.max(free_floor));
        }
        let overhead = self.domain_overhead[domain.index()].load();
        peer_snap.headroom_for_self(
            bridge.instance_id(),
            bridge.device_key(),
            self_state,
            book.claim_grant.as_ref(),
            cp_pool,
            cap,
            overhead
                .static_reserve_bytes
                .saturating_add(overhead.outstanding_credits),
            overhead.external_usage_bytes,
        )
    }

    fn check_headroom_with_cp_locked(
        &self,
        cp: CrossProcessLock<'_>,
        book: &ReservationBook,
        owner: ResourceOwnerId,
        domain: PhysicalMemoryDomain,
        category: ResourceCategory,
        requested_bytes: u64,
    ) -> Result<(), ResourceReserveError> {
        let available_bytes = match self.domain_headroom_with_cp_locked(cp, book, domain) {
            Ok(avail) => avail,
            Err(_) => {
                return Err(ResourceReserveError {
                    owner,
                    domain,
                    category,
                    requested_bytes,
                    available_bytes: 0,
                    reason: "cross-process host ledger check failed",
                });
            }
        };
        if requested_bytes > available_bytes {
            let reason = if book.claim_grant.as_ref().is_some_and(|g| g.strict_ceiling) {
                "insufficient physical domain or worker grant headroom"
            } else {
                "insufficient physical domain headroom"
            };
            return Err(ResourceReserveError {
                owner,
                domain,
                category,
                requested_bytes,
                available_bytes,
                reason,
            });
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn check_grant_commit_headroom_with_cp_locked(
        &self,
        cp: CrossProcessLock<'_>,
        book: &ReservationBook,
        owner: ResourceOwnerId,
        grant_id: Option<u64>,
        domain: PhysicalMemoryDomain,
        category: ResourceCategory,
        extra_bytes: u64,
        total_requested_bytes: u64,
    ) -> Result<(), ResourceReserveError> {
        let Some(gid) = grant_id else {
            return self.check_headroom_with_cp_locked(
                cp,
                book,
                owner,
                domain,
                category,
                extra_bytes,
            );
        };
        let CrossProcessLock::Locked { bridge, guard } = cp else {
            return self.check_headroom_with_cp_locked(
                cp,
                book,
                owner,
                domain,
                category,
                extra_bytes,
            );
        };
        let peer_snap = match bridge.snapshot_peers_locked(guard) {
            Ok(snap) => snap,
            Err(_) => {
                return Err(ResourceReserveError {
                    owner,
                    domain,
                    category,
                    requested_bytes: total_requested_bytes,
                    available_bytes: 0,
                    reason: "cross-process host ledger check failed",
                });
            }
        };
        let slot_dom = self.slot_domain(domain);
        let cp_pool = match slot_dom {
            PhysicalMemoryDomain::DiscreteDevice => CrossProcessPool::DiscreteDevice,
            PhysicalMemoryDomain::HostRam => CrossProcessPool::HostRam,
            PhysicalMemoryDomain::UnifiedMemory => CrossProcessPool::UnifiedMemory,
            PhysicalMemoryDomain::LocalNvme => CrossProcessPool::LocalNvme,
        };
        let avail_pool = self
            .domain_headroom_with_cp_locked(cp, book, slot_dom)
            .unwrap_or(0);
        let net_extra = if let Some(entry) = book.issued_grants.get(&gid) {
            if entry.device_set.is_some() {
                return Err(ResourceReserveError {
                    owner,
                    domain,
                    category,
                    requested_bytes: total_requested_bytes,
                    available_bytes: 0,
                    reason: "cannot grow a single member of a worker set",
                });
            }
            let old_p = entry.parent_backed_bytes[slot_dom.index()];
            let child_sum = peer_snap.children_sum_for_grant(
                bridge.instance_id(),
                gid,
                bridge.device_key(),
                cp_pool,
            );
            old_p
                .saturating_add(extra_bytes)
                .max(child_sum)
                .saturating_sub(old_p.max(child_sum))
        } else {
            extra_bytes
        };
        if net_extra > avail_pool {
            return Err(ResourceReserveError {
                owner,
                domain,
                category,
                requested_bytes: total_requested_bytes,
                available_bytes: avail_pool,
                reason: "insufficient physical domain headroom",
            });
        }
        if self.is_unified_accel(domain) {
            let accel_avail = self
                .domain_headroom_with_cp_locked(cp, book, PhysicalMemoryDomain::DiscreteDevice)
                .unwrap_or(0);
            let net_accel = if let Some(entry) = book.issued_grants.get(&gid) {
                let old_p = entry.unified_accel_parent_backed;
                let child_sum = peer_snap.children_sum_for_grant(
                    bridge.instance_id(),
                    gid,
                    bridge.device_key(),
                    CrossProcessPool::UnifiedAccel,
                );
                old_p
                    .saturating_add(extra_bytes)
                    .max(child_sum)
                    .saturating_sub(old_p.max(child_sum))
            } else {
                extra_bytes
            };
            if net_accel > accel_avail {
                return Err(ResourceReserveError {
                    owner,
                    domain,
                    category,
                    requested_bytes: total_requested_bytes,
                    available_bytes: accel_avail,
                    reason: "insufficient accelerator working-set ceiling headroom",
                });
            }
        }
        Ok(())
    }

    fn apply_grant_commit_delta_locked(
        &self,
        book: &mut ReservationBook,
        grant_id: Option<u64>,
        domain: PhysicalMemoryDomain,
        extra_bytes: u64,
    ) -> Option<(u64, IssuedGrantSpec)> {
        let gid = grant_id?;
        if extra_bytes == 0 {
            return None;
        }
        let prev = book.issued_grants.get(&gid).cloned()?;
        let slot_dom = self.slot_domain(domain);
        if let Some(entry) = book.issued_grants.get_mut(&gid) {
            let idx = slot_dom.index();
            entry.parent_backed_bytes[idx] =
                entry.parent_backed_bytes[idx].saturating_add(extra_bytes);
            if !entry.strict_ceiling {
                entry.authorized_bytes[idx] =
                    entry.authorized_bytes[idx].max(entry.parent_backed_bytes[idx]);
            }
            if self.is_unified_accel(domain) {
                entry.unified_accel_parent_backed = entry
                    .unified_accel_parent_backed
                    .saturating_add(extra_bytes);
                if !entry.strict_ceiling {
                    entry.unified_accel_authorized = entry
                        .unified_accel_authorized
                        .max(entry.unified_accel_parent_backed);
                }
            }
        }
        Some((gid, prev))
    }

    fn commit_reservation_for_grant(
        self: &Arc<Self>,
        mut res: LedgerReservation,
        grant_id: Option<u64>,
        actual_backed_bytes: u64,
        occupied_bytes: u64,
        live_bytes: u64,
    ) -> Result<CommittedAllocation, (LedgerReservation, ResourceReserveError)> {
        if !res.active {
            return Ok(self.inactive_committed(res.owner, res.domain, res.category));
        }
        let outcome = self.with_cross_process_book_lock(|cp, book| {
            let extra = actual_backed_bytes.saturating_sub(res.reserved_bytes);
            if extra > 0 {
                self.check_grant_commit_headroom_with_cp_locked(
                    cp,
                    book,
                    res.owner,
                    grant_id,
                    res.domain,
                    res.category,
                    extra,
                    actual_backed_bytes,
                )?;
            }
            let _pub = self.publish_guard(book);
            let prev_grant =
                self.apply_grant_commit_delta_locked(book, grant_id, res.domain, extra);
            let alloc = self.commit_allocation_locked(
                book,
                res.owner,
                res.domain,
                res.category,
                res.reserved_bytes,
                actual_backed_bytes,
                occupied_bytes,
                live_bytes,
            );
            if let Err(err) = self.publish_cross_process_locked(cp, book) {
                if let Some((gid, old_spec)) = prev_grant {
                    book.issued_grants.insert(gid, old_spec);
                }
                let occ = alloc.occupied_bytes;
                let live = alloc.live_bytes;
                let mut tmp = alloc;
                tmp.active = false;
                self.undo_commit_allocation_locked(
                    book,
                    res.owner,
                    res.domain,
                    res.category,
                    res.reserved_bytes,
                    actual_backed_bytes,
                    occ,
                    live,
                );
                return Err(ResourceReserveError {
                    owner: res.owner,
                    domain: res.domain,
                    category: res.category,
                    requested_bytes: actual_backed_bytes,
                    available_bytes: 0,
                    reason: if err.describe().contains("cross-process") {
                        "cross-process host ledger publish failed"
                    } else {
                        "host ledger publish failed"
                    },
                });
            }
            Ok(alloc)
        });
        match outcome {
            Ok(alloc) => {
                res.active = false;
                Ok(alloc)
            }
            Err(err) => Err((res, err)),
        }
    }

    fn record_committed_for_grant(
        self: &Arc<Self>,
        owner: ResourceOwnerId,
        grant_id: Option<u64>,
        domain: PhysicalMemoryDomain,
        category: ResourceCategory,
        backed_bytes: u64,
        check_headroom: bool,
    ) -> Result<CommittedAllocation, ResourceReserveError> {
        if backed_bytes == 0 {
            return Ok(self.inactive_committed(owner, domain, category));
        }
        self.with_cross_process_book_lock(|cp, book| {
            if check_headroom {
                self.check_grant_commit_headroom_with_cp_locked(
                    cp,
                    book,
                    owner,
                    grant_id,
                    domain,
                    category,
                    backed_bytes,
                    backed_bytes,
                )?;
            }
            let _pub = self.publish_guard(book);
            let prev_grant =
                self.apply_grant_commit_delta_locked(book, grant_id, domain, backed_bytes);
            let alloc = self.commit_allocation_locked(
                book,
                owner,
                domain,
                category,
                0,
                backed_bytes,
                backed_bytes,
                backed_bytes,
            );
            if check_headroom {
                if let Err(err) = self.publish_cross_process_locked(cp, book) {
                    if let Some((gid, old_spec)) = prev_grant {
                        book.issued_grants.insert(gid, old_spec);
                    }
                    let occ = alloc.occupied_bytes;
                    let live = alloc.live_bytes;
                    let mut tmp = alloc;
                    tmp.active = false;
                    self.undo_commit_allocation_locked(
                        book,
                        owner,
                        domain,
                        category,
                        0,
                        backed_bytes,
                        occ,
                        live,
                    );
                    return Err(ResourceReserveError {
                        owner,
                        domain,
                        category,
                        requested_bytes: backed_bytes,
                        available_bytes: 0,
                        reason: if err.describe().contains("cross-process") {
                            "cross-process host ledger publish failed"
                        } else {
                            "host ledger publish failed"
                        },
                    });
                }
            } else {
                self.publish_cross_process_best_effort(cp, book);
            }
            Ok(alloc)
        })
    }

    /// Registers a named resource owner and initializes its copyable [`OwnerLedgerSnapshot`].
    pub(crate) fn register_owner(&self, kind: ResourceOwnerKind, _label: &str) -> ResourceOwnerId {
        let mut book = self.lock_book();
        let id = ResourceOwnerId(book.next_owner_id);
        book.next_owner_id = book.next_owner_id.saturating_add(1);
        book.owners.insert(
            id,
            OwnerLedgerSnapshot {
                owner_id: id.0,
                kind: Some(kind),
                ..OwnerLedgerSnapshot::default()
            },
        );
        id
    }

    /// Returns a copyable (`Copy`) point-in-time snapshot of one registered owner's usage.
    pub(crate) fn owner_snapshot(&self, owner: ResourceOwnerId) -> Option<OwnerLedgerSnapshot> {
        self.lock_book().owners.get(&owner).copied()
    }

    /// Removes per-owner overlay categories on teardown without disturbing sibling owners sharing
    /// this [`ResourceLedger`] or aggregate additive allocations.
    #[cfg_attr(
        not(feature = "native-cuda"),
        allow(
            dead_code,
            reason = "called when native CUDA DeviceStepper drops and cleans owner overlay"
        )
    )]
    pub(crate) fn remove_owner_overlay(&self, owner: ResourceOwnerId) {
        self.with_cross_process_book_lock(|cp, book| {
            let Some(removed) = book.owner_overlays.remove(&owner) else {
                return;
            };
            let _pub = self.publish_guard(book);
            for (d, row) in removed.iter().enumerate() {
                for (c, metrics) in row.iter().enumerate() {
                    if !metrics.is_zero() {
                        let _ = self.sync_slot_locked(
                            book,
                            PhysicalMemoryDomain::ALL[d],
                            ResourceCategory::ALL[c],
                        );
                    }
                }
            }
            self.publish_cross_process_best_effort(cp, book);
        });
    }

    /// Returns remaining reservable physical headroom (in bytes) for `domain` without
    /// double-counting on unified memory topologies. Includes live cross-process
    /// [`HostLedger`] commitments and surviving quarantines where attached. Fails closed to
    /// `0` on ledger read error.
    pub(crate) fn domain_headroom(&self, domain: PhysicalMemoryDomain) -> u64 {
        self.with_cross_process_book_lock(|cp, book| {
            self.domain_headroom_with_cp_locked(cp, book, domain)
                .unwrap_or(0)
        })
    }

    /// Attaches a cross-process [`HostLedger`] physical-coordination directory onto this ledger.
    /// Reaps stale dead-PID records and reconciles initial backed peer/quarantine usage out of
    /// local startup external baselines. Publishes this instance's commitments atomically,
    /// and optionally claims a parent worker grant.
    pub(crate) fn attach_host_ledger(
        &self,
        directory: PathBuf,
        device_key: Option<String>,
        claim_grant: Option<WorkerGrantSpec>,
    ) -> Result<(), EngError> {
        self.attach_host_ledger_for_pid(directory, std::process::id(), device_key, claim_grant)
    }

    pub(crate) fn attach_host_ledger_for_pid(
        &self,
        directory: PathBuf,
        pid: u32,
        device_key: Option<String>,
        claim_grant: Option<WorkerGrantSpec>,
    ) -> Result<(), EngError> {
        let topo_kind = if self.topology.is_unified() {
            CrossProcessTopologyKind::Unified
        } else {
            CrossProcessTopologyKind::Discrete
        };
        let prev_inst_id = self
            .cross_process
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map(|b| b.instance_id());
        let new_bridge = Arc::new(HostPhysicalBridge::new(
            directory, pid, device_key, topo_kind,
        ));
        let prev = {
            let guard = new_bridge.lock_exclusive()?;
            let mut peer_snap = new_bridge.snapshot_peers_locked(&guard)?;
            if let Some(prev_id) = prev_inst_id {
                peer_snap.peers.retain(|peer| peer.instance_id != prev_id);
            }
            let mut book = self.lock_book();
            if book.worker_set.is_some()
                || book.issued_grants.values().any(|g| g.device_set.is_some())
            {
                return Err(EngError::MemoryPlan(
                    "cannot reattach a worker set member".into(),
                ));
            }
            if let Some(grant) = claim_grant.as_ref().or(book.claim_grant.as_ref()) {
                self.check_worker_grant_device(&new_bridge, grant.device_key.as_deref())?;
                if grant.directory != new_bridge.directory() {
                    return Err(EngError::MemoryPlan(
                        "worker grant directory mismatch".to_owned(),
                    ));
                }
            }
            if let Some(grant) = claim_grant {
                // An attached child may outlive its parent. A new claim needs a live issuer.
                let matches = peer_snap.peers.iter().any(|parent| {
                    parent.instance_id == grant.parent_instance_id
                        && parent.pid == grant.parent_pid
                        && parent.device_key == grant.device_key
                        && parent.state.issued_grants.iter().any(|issued| {
                            issued.device_set.is_none()
                                && issued.grant_id == grant.grant_id
                                && issued.device_key == grant.device_key
                                && issued.strict_ceiling == grant.strict_ceiling
                        })
                });
                if !matches {
                    return Err(EngError::MemoryPlan(
                        "worker grant does not match a live parent grant".to_owned(),
                    ));
                }
                book.claim_grant = Some(grant);
            }
            {
                let _pub = self.publish_guard(&book);
                self.reconcile_external_with_peers_locked(
                    &mut book,
                    &peer_snap,
                    new_bridge.device_key(),
                );
            }
            new_bridge.publish_state_locked(&guard, &self.local_physical_state_locked(&book))?;
            let prev = self
                .cross_process
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .replace(Arc::clone(&new_bridge));
            self.cross_process_active.store(true, Ordering::Release);
            drop(book);
            prev
        };
        // Release `book` and `guard` before dropping `new_bridge` / `prev`, whose `Drop` acquires
        // `HostPhysicalBridge::lock_exclusive` to remove its stale `.phys.` file.
        drop(new_bridge);
        drop(prev);
        Ok(())
    }

    fn reconcile_external_with_peers_locked(
        &self,
        book: &mut ReservationBook,
        peer_snap: &CrossProcessSnapshot,
        dev_key: Option<&str>,
    ) {
        let mut pairs: [(PhysicalMemoryDomain, CrossProcessPool); 3] = [
            (
                PhysicalMemoryDomain::DiscreteDevice,
                CrossProcessPool::DiscreteDevice,
            ),
            (PhysicalMemoryDomain::HostRam, CrossProcessPool::HostRam),
            (
                PhysicalMemoryDomain::UnifiedMemory,
                CrossProcessPool::UnifiedMemory,
            ),
        ];
        if self.topology.is_unified() {
            pairs[0].1 = CrossProcessPool::UnifiedAccel;
        }
        for (dom, pool) in pairs {
            if self.topology.is_unified() && dom == PhysicalMemoryDomain::HostRam {
                continue;
            }
            if !self.topology.is_unified() && dom == PhysicalMemoryDomain::UnifiedMemory {
                continue;
            }
            let backed = peer_snap.initial_backed_for_reconcile(dev_key, pool);
            if backed == 0 {
                continue;
            }
            let d = dom.index();
            saturating_fetch_sub(&self.domain_overhead[d].external_usage_bytes, backed);
            book.snapshot_unattributed_external[d] =
                book.snapshot_unattributed_external[d].saturating_sub(backed);
        }
    }

    /// Returns whether this ledger currently coordinates cross-process via `HostLedger`.
    #[cfg_attr(
        not(test),
        allow(dead_code, reason = "queried by integration tests and coordinators")
    )]
    pub(crate) fn has_cross_process_ledger(&self) -> bool {
        self.cross_process_active.load(Ordering::Acquire)
    }

    /// Returns true for any other live process or surviving quarantine record in the attached
    /// cross-process `HostLedger` directory for this ledger's physical pool/device.
    pub(crate) fn has_cross_process_peers(&self) -> Result<bool, EngError> {
        self.with_cross_process_book_lock(|cp, _book| match cp {
            CrossProcessLock::Detached => Ok(false),
            CrossProcessLock::Failed { error, .. } => Err(EngError::MemoryPlan(error.describe())),
            CrossProcessLock::Locked { bridge, guard } => {
                let snap = bridge.snapshot_peers_locked(guard)?;
                Ok(snap.has_active_peers_for_device(bridge.device_key()))
            }
        })
    }

    /// Returns the live bridge instance identifier with cross-process coordination attached.
    #[cfg_attr(
        not(test),
        allow(dead_code, reason = "read by cross-process quarantine recovery tests")
    )]
    /// The parent commitment this worker's ledger was admitted under: the reservation identity the
    /// worker reports with, and the parent's commitment version. `None` without a parent-issued
    /// grant, in which case a report cannot bind and the parent keeps its commitment.
    pub(crate) fn claim_grant_commitment(&self) -> Option<(String, u64)> {
        let book = self.lock_book();
        let grant = book.claim_grant.as_ref()?;
        Some((
            format!("{}:{}", grant.parent_instance_id, grant.grant_id),
            grant.commitment_version,
        ))
    }

    pub(crate) fn cross_process_instance_id(&self) -> Option<u64> {
        if !self.cross_process_active.load(Ordering::Acquire) {
            return None;
        }
        self.cross_process
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map(|b| b.instance_id())
    }

    /// Returns the attached cross-process device key.
    pub(crate) fn cross_process_device_key(&self) -> Option<String> {
        if !self.cross_process_active.load(Ordering::Acquire) {
            return None;
        }
        self.cross_process
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .and_then(|b| b.device_key().map(str::to_owned))
    }

    /// Returns all active cross-process quarantine records persisted in the attached `HostLedger`
    /// directory (preserving handles whose owning processes have died).
    #[cfg_attr(
        not(test),
        allow(dead_code, reason = "read by cross-process quarantine recovery tests")
    )]
    pub(crate) fn cross_process_quarantined_records(
        &self,
    ) -> Result<Vec<CrossProcessQuarantineRecord>, EngError> {
        self.with_cross_process_book_lock(|cp, _book| match cp {
            CrossProcessLock::Detached => Ok(Vec::new()),
            CrossProcessLock::Failed { error, .. } => Err(EngError::MemoryPlan(error.describe())),
            CrossProcessLock::Locked { bridge, guard } => {
                Ok(bridge.snapshot_peers_locked(guard)?.quarantines)
            }
        })
    }

    fn check_worker_grant_device(
        &self,
        bridge: &HostPhysicalBridge,
        key: Option<&str>,
    ) -> Result<(), EngError> {
        // Host-only ledgers can share a worker's host budget without owning a CUDA context.
        if let MemoryTopology::Discrete {
            device_capacity_bytes,
            ..
        } = self.topology
            && (device_capacity_bytes > 0 || bridge.device_key().is_some())
            && key != bridge.device_key()
        {
            return Err(EngError::MemoryPlan(format!(
                "worker grant device {key:?} does not match attached device {:?}",
                bridge.device_key()
            )));
        }
        Ok(())
    }

    /// Cached and caller-supplied ledgers skip startup attachment. Check before adopting backing.
    #[cfg(feature = "native-cuda")]
    pub(crate) fn check_stepper_worker_grant(&self, key: &str) -> Result<(), EngError> {
        let Some(raw) = HostLedger::worker_grant_raw()? else {
            if self.lock_book().worker_set.is_some() {
                return Err(EngError::MemoryPlan("missing worker set payload".into()));
            }
            return Ok(());
        };
        let scalar = if raw.trim_start().starts_with('[') {
            None
        } else {
            Some(super::host_ledger::decode_worker_grant_env(&raw)?)
        };
        self.with_cross_process_book_lock(|cp, book| match cp {
            CrossProcessLock::Locked { bridge, .. }
                if bridge.pid() == std::process::id()
                    && (self.topology.is_unified() || bridge.device_key() == Some(key))
                    && match &scalar {
                        Some(grant) => {
                            book.worker_set.is_none() && book.claim_grant.as_ref() == Some(grant)
                        }
                        None => book
                            .worker_set
                            .as_ref()
                            .is_some_and(|member| member.payload.as_ref() == raw),
                    } =>
            {
                Ok(())
            }
            CrossProcessLock::Failed { error, .. } => Err(EngError::MemoryPlan(error.describe())),
            _ => Err(EngError::MemoryPlan(format!(
                "device {key} has no matching worker grant"
            ))),
        })
    }

    /// Issues an explicit parent-to-worker budget grant without creating new reservations in the
    /// parent ledger. Suitable for a caller that already reserved/committed backing in parent
    /// or wants a strict dynamic ceiling on child allocations.
    pub(crate) fn issue_worker_grant(
        self: &Arc<Self>,
        input: IssueWorkerGrantInput,
    ) -> Result<IssuedWorkerGrantGuard, EngError> {
        self.with_cross_process_book_lock(|cp, book| {
            let CrossProcessLock::Locked { bridge, guard } = cp else {
                return Err(match cp {
                    CrossProcessLock::Failed { error, .. } => {
                        EngError::MemoryPlan(error.describe())
                    }
                    CrossProcessLock::Detached => EngError::MemoryPlan(
                        "cannot issue cross-process worker grant without attached HostLedger"
                            .to_owned(),
                    ),
                    CrossProcessLock::Locked { .. } => unreachable!(),
                });
            };
            self.check_worker_grant_device(bridge, input.device_key.as_deref())?;
            let grant_id = book.next_grant_id;
            book.next_grant_id = book.next_grant_id.saturating_add(1);
            let spec = IssuedGrantSpec {
                grant_id,
                device_key: input.device_key.clone(),
                strict_ceiling: input.strict_ceiling,
                authorized_bytes: input.authorized_bytes,
                parent_backed_bytes: input.parent_backed_bytes,
                unified_accel_authorized: input.unified_accel_authorized,
                unified_accel_parent_backed: input.unified_accel_parent_backed,
                device_set: None,
            };
            book.issued_grants.insert(grant_id, spec);
            if let Err(err) =
                bridge.publish_state_locked(guard, &self.local_physical_state_locked(book))
            {
                book.issued_grants.remove(&grant_id);
                return Err(err);
            }
            Ok(IssuedWorkerGrantGuard {
                ledger: Arc::clone(self),
                grant_id,
                parent_instance_id: bridge.instance_id(),
                directory: bridge.directory().to_path_buf(),
                device_key: input.device_key,
                strict_ceiling: input.strict_ceiling,
                commitment_version: input.commitment_version,
                category_commitments: Mutex::new(input.category_commitments),
                settled_sequence: AtomicU64::new(0),
                settled_allocation_generation: AtomicU64::new(0),
                reservation_version: AtomicU64::new(0),
                authorized_bytes: Mutex::new(input.authorized_bytes),
                unified_accel_authorized: AtomicU64::new(input.unified_accel_authorized),
                backed_reservations: Mutex::new(Vec::new()),
                active: AtomicBool::new(true),
            })
        })
    }

    /// Atomically reserves parent `LedgerReservation`s across requested `(domain, category, bytes)`
    /// tuples AND issues a parent-to-worker grant claiming them under a single `HostLedger` lock.
    pub(crate) fn try_reserve_and_issue_worker_grant(
        self: &Arc<Self>,
        owner: ResourceOwnerId,
        requests: &[(PhysicalMemoryDomain, ResourceCategory, u64)],
        device_key: Option<String>,
        strict_ceiling: bool,
        commitment_version: u64,
    ) -> Result<IssuedWorkerGrantGuard, EngError> {
        self.with_cross_process_book_lock(|cp, book| {
            let CrossProcessLock::Locked { bridge, guard } = cp else {
                return Err(match cp {
                    CrossProcessLock::Failed { error, .. } => {
                        EngError::MemoryPlan(error.describe())
                    }
                    CrossProcessLock::Detached => EngError::MemoryPlan(
                        "cannot reserve and issue worker grant without attached HostLedger"
                            .to_owned(),
                    ),
                    CrossProcessLock::Locked { .. } => unreachable!(),
                });
            };
            self.check_worker_grant_device(bridge, device_key.as_deref())?;
            // Check per-pool cumulative demand atomically against cross-process headroom before mutating.
            let mut per_dom_sum = [0u64; PhysicalMemoryDomain::COUNT];
            let mut unified_pool_sum = 0u64;
            let mut unified_accel_sum = 0u64;
            for &(dom, _, bytes) in requests {
                if bytes == 0 {
                    continue;
                }
                if self.topology.is_unified() && !matches!(dom, PhysicalMemoryDomain::LocalNvme) {
                    unified_pool_sum = unified_pool_sum.saturating_add(bytes);
                    if dom == PhysicalMemoryDomain::DiscreteDevice {
                        unified_accel_sum = unified_accel_sum.saturating_add(bytes);
                    }
                } else {
                    per_dom_sum[dom.index()] = per_dom_sum[dom.index()].saturating_add(bytes);
                }
            }
            for dom in PhysicalMemoryDomain::ALL {
                let d = dom.index();
                if per_dom_sum[d] > 0 {
                    self.check_headroom_with_cp_locked(
                        cp,
                        book,
                        owner,
                        dom,
                        ResourceCategory::DenseWeights,
                        per_dom_sum[d],
                    )
                    .map_err(|e| EngError::MemoryPlan(e.to_string()))?;
                }
            }
            if unified_pool_sum > 0 {
                self.check_headroom_with_cp_locked(
                    cp,
                    book,
                    owner,
                    PhysicalMemoryDomain::UnifiedMemory,
                    ResourceCategory::DenseWeights,
                    unified_pool_sum,
                )
                .map_err(|e| EngError::MemoryPlan(e.to_string()))?;
            }
            if unified_accel_sum > 0 {
                self.check_headroom_with_cp_locked(
                    cp,
                    book,
                    owner,
                    PhysicalMemoryDomain::DiscreteDevice,
                    ResourceCategory::DenseWeights,
                    unified_accel_sum,
                )
                .map_err(|e| EngError::MemoryPlan(e.to_string()))?;
            }

            let _pub = self.publish_guard(book);
            let mut parent_backed = [0u64; PhysicalMemoryDomain::COUNT];
            let mut reservations = Vec::with_capacity(requests.len());
            let mut accel_backed = 0u64;
            for &(dom, cat, bytes) in requests {
                if bytes == 0 {
                    continue;
                }
                let res = self.reserve_credits_locked(book, owner, dom, cat, bytes);
                let slot_dom = self.slot_domain(dom);
                parent_backed[slot_dom.index()] =
                    parent_backed[slot_dom.index()].saturating_add(bytes);
                if self.is_unified_accel(dom) {
                    accel_backed = accel_backed.saturating_add(bytes);
                }
                reservations.push(res);
            }
            let grant_id = book.next_grant_id;
            book.next_grant_id = book.next_grant_id.saturating_add(1);
            let spec = IssuedGrantSpec {
                grant_id,
                device_key: device_key.clone(),
                strict_ceiling,
                authorized_bytes: parent_backed,
                parent_backed_bytes: parent_backed,
                unified_accel_authorized: accel_backed,
                unified_accel_parent_backed: accel_backed,
                device_set: None,
            };
            book.issued_grants.insert(grant_id, spec);
            if let Err(err) =
                bridge.publish_state_locked(guard, &self.local_physical_state_locked(book))
            {
                book.issued_grants.remove(&grant_id);
                for mut res in reservations {
                    res.active = false;
                    self.release_credits_locked(
                        book,
                        res.owner,
                        res.domain,
                        res.category,
                        res.reserved_bytes,
                    );
                }
                return Err(err);
            }
            Ok(IssuedWorkerGrantGuard {
                ledger: Arc::clone(self),
                grant_id,
                parent_instance_id: bridge.instance_id(),
                directory: bridge.directory().to_path_buf(),
                device_key,
                strict_ceiling,
                commitment_version,
                category_commitments: Mutex::new(
                    requests
                        .iter()
                        .map(|(domain, category, bytes)| CategoryCommitment {
                            domain: *domain,
                            category: *category,
                            requirement_bytes: *bytes,
                            outstanding_credit_bytes: 0,
                        })
                        .collect(),
                ),
                settled_sequence: AtomicU64::new(0),
                settled_allocation_generation: AtomicU64::new(0),
                reservation_version: AtomicU64::new(0),
                authorized_bytes: Mutex::new(parent_backed),
                unified_accel_authorized: AtomicU64::new(accel_backed),
                backed_reservations: Mutex::new(reservations),
                active: AtomicBool::new(true),
            })
        })
    }

    fn release_worker_grant(&self, grant_id: u64, mut reservations: Vec<LedgerReservation>) {
        self.with_cross_process_book_lock(|cp, book| {
            let _pub = self.publish_guard(book);
            for res in &mut reservations {
                if res.active {
                    res.active = false;
                    self.release_credits_locked(
                        book,
                        res.owner,
                        res.domain,
                        res.category,
                        res.reserved_bytes,
                    );
                }
            }
            book.issued_grants.remove(&grant_id);
            self.publish_cross_process_best_effort(cp, book);
        });
    }

    fn reserve_credits_locked(
        self: &Arc<Self>,
        book: &mut ReservationBook,
        owner: ResourceOwnerId,
        domain: PhysicalMemoryDomain,
        category: ResourceCategory,
        bytes: u64,
    ) -> LedgerReservation {
        let slot_dom = self.slot_domain(domain);
        self.adjust_additive_locked(book, slot_dom, category, |slot| {
            slot.outstanding_credits = slot.outstanding_credits.saturating_add(bytes);
        });
        if self.is_unified_accel(domain) {
            saturating_fetch_add(&self.unified_accel_reserved, bytes);
        }
        let d = domain.index();
        let st = book
            .owners
            .entry(owner)
            .or_insert_with(|| OwnerLedgerSnapshot {
                owner_id: owner.0,
                ..OwnerLedgerSnapshot::default()
            });
        st.reserved_credits_bytes = st.reserved_credits_bytes.saturating_add(bytes);
        st.domain_reserved[d] = st.domain_reserved[d].saturating_add(bytes);
        LedgerReservation {
            ledger: Arc::clone(self),
            owner,
            domain,
            category,
            reserved_bytes: bytes,
            active: true,
        }
    }

    fn release_credits_locked(
        &self,
        book: &mut ReservationBook,
        owner: ResourceOwnerId,
        domain: PhysicalMemoryDomain,
        category: ResourceCategory,
        bytes: u64,
    ) {
        let slot_dom = self.slot_domain(domain);
        self.adjust_additive_locked(book, slot_dom, category, |slot| {
            slot.outstanding_credits = slot.outstanding_credits.saturating_sub(bytes);
        });
        if self.is_unified_accel(domain) {
            saturating_fetch_sub(&self.unified_accel_reserved, bytes);
        }
        if let Some(st) = book.owners.get_mut(&owner) {
            let d = domain.index();
            st.reserved_credits_bytes = st.reserved_credits_bytes.saturating_sub(bytes);
            st.domain_reserved[d] = st.domain_reserved[d].saturating_sub(bytes);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn transfer_credits_locked(
        &self,
        book: &mut ReservationBook,
        from_owner: ResourceOwnerId,
        from_domain: PhysicalMemoryDomain,
        from_category: ResourceCategory,
        to_owner: ResourceOwnerId,
        to_domain: PhysicalMemoryDomain,
        to_category: ResourceCategory,
        bytes: u64,
    ) {
        let from_slot_dom = self.slot_domain(from_domain);
        let to_slot_dom = self.slot_domain(to_domain);
        if from_slot_dom != to_slot_dom || from_category != to_category {
            self.adjust_additive_locked(book, from_slot_dom, from_category, |slot| {
                slot.outstanding_credits = slot.outstanding_credits.saturating_sub(bytes);
            });
            self.adjust_additive_locked(book, to_slot_dom, to_category, |slot| {
                slot.outstanding_credits = slot.outstanding_credits.saturating_add(bytes);
            });
        }
        match (
            self.is_unified_accel(from_domain),
            self.is_unified_accel(to_domain),
        ) {
            (true, false) => {
                saturating_fetch_sub(&self.unified_accel_reserved, bytes);
            }
            (false, true) => {
                saturating_fetch_add(&self.unified_accel_reserved, bytes);
            }
            _ => {}
        }
        if let Some(src_owner) = book.owners.get_mut(&from_owner) {
            let sd = from_domain.index();
            src_owner.reserved_credits_bytes =
                src_owner.reserved_credits_bytes.saturating_sub(bytes);
            src_owner.domain_reserved[sd] = src_owner.domain_reserved[sd].saturating_sub(bytes);
        }
        let td = to_domain.index();
        let dst_owner = book
            .owners
            .entry(to_owner)
            .or_insert_with(|| OwnerLedgerSnapshot {
                owner_id: to_owner.0,
                ..OwnerLedgerSnapshot::default()
            });
        dst_owner.reserved_credits_bytes = dst_owner.reserved_credits_bytes.saturating_add(bytes);
        dst_owner.domain_reserved[td] = dst_owner.domain_reserved[td].saturating_add(bytes);
    }

    #[allow(clippy::too_many_arguments)]
    fn transfer_committed_locked(
        &self,
        book: &mut ReservationBook,
        from_owner: ResourceOwnerId,
        from_domain: PhysicalMemoryDomain,
        from_category: ResourceCategory,
        to_owner: ResourceOwnerId,
        to_domain: PhysicalMemoryDomain,
        to_category: ResourceCategory,
        backed: u64,
        occupied: u64,
        live: u64,
    ) {
        let from_slot_dom = self.slot_domain(from_domain);
        let to_slot_dom = self.slot_domain(to_domain);
        if from_slot_dom != to_slot_dom || from_category != to_category {
            self.adjust_additive_locked(book, from_slot_dom, from_category, |src| {
                src.backed_bytes = src.backed_bytes.saturating_sub(backed);
                src.occupied_bytes = src.occupied_bytes.saturating_sub(occupied);
                src.live_bytes = src.live_bytes.saturating_sub(live);
            });
            self.adjust_additive_locked(book, to_slot_dom, to_category, |dst| {
                dst.backed_bytes = dst.backed_bytes.saturating_add(backed);
                dst.occupied_bytes = dst.occupied_bytes.saturating_add(occupied);
                dst.live_bytes = dst.live_bytes.saturating_add(live);
            });
        }
        match (
            self.is_unified_accel(from_domain),
            self.is_unified_accel(to_domain),
        ) {
            (true, false) => {
                saturating_fetch_sub(&self.unified_accel_backed, backed);
            }
            (false, true) => {
                saturating_fetch_add(&self.unified_accel_backed, backed);
            }
            _ => {}
        }
        if let Some(src_owner) = book.owners.get_mut(&from_owner) {
            let sd = from_domain.index();
            src_owner.backed_bytes = src_owner.backed_bytes.saturating_sub(backed);
            src_owner.domain_backed[sd] = src_owner.domain_backed[sd].saturating_sub(backed);
            src_owner.occupied_bytes = src_owner.occupied_bytes.saturating_sub(occupied);
            src_owner.live_bytes = src_owner.live_bytes.saturating_sub(live);
        }
        let td = to_domain.index();
        let dst_owner = book
            .owners
            .entry(to_owner)
            .or_insert_with(|| OwnerLedgerSnapshot {
                owner_id: to_owner.0,
                ..OwnerLedgerSnapshot::default()
            });
        dst_owner.backed_bytes = dst_owner.backed_bytes.saturating_add(backed);
        dst_owner.domain_backed[td] = dst_owner.domain_backed[td].saturating_add(backed);
        dst_owner.occupied_bytes = dst_owner.occupied_bytes.saturating_add(occupied);
        dst_owner.live_bytes = dst_owner.live_bytes.saturating_add(live);
        dst_owner.peak_live_bytes = max_u64(dst_owner.peak_live_bytes, dst_owner.live_bytes);
    }

    #[allow(clippy::too_many_arguments)]
    fn undo_commit_allocation_locked(
        &self,
        book: &mut ReservationBook,
        owner: ResourceOwnerId,
        domain: PhysicalMemoryDomain,
        category: ResourceCategory,
        restore_reserved_bytes: u64,
        undo_backed_bytes: u64,
        undo_occupied_bytes: u64,
        undo_live_bytes: u64,
    ) {
        let slot_dom = self.slot_domain(domain);
        self.adjust_additive_locked(book, slot_dom, category, |slot| {
            if restore_reserved_bytes > 0 {
                slot.outstanding_credits = slot
                    .outstanding_credits
                    .saturating_add(restore_reserved_bytes);
            }
            slot.backed_bytes = slot.backed_bytes.saturating_sub(undo_backed_bytes);
            slot.occupied_bytes = slot.occupied_bytes.saturating_sub(undo_occupied_bytes);
            slot.live_bytes = slot.live_bytes.saturating_sub(undo_live_bytes);
        });
        if restore_reserved_bytes > 0 && self.is_unified_accel(domain) {
            saturating_fetch_add(&self.unified_accel_reserved, restore_reserved_bytes);
        }
        if self.is_unified_accel(domain) {
            saturating_fetch_sub(&self.unified_accel_backed, undo_backed_bytes);
        }
        if let Some(st) = book.owners.get_mut(&owner) {
            let d = domain.index();
            if restore_reserved_bytes > 0 {
                st.reserved_credits_bytes = st
                    .reserved_credits_bytes
                    .saturating_add(restore_reserved_bytes);
                st.domain_reserved[d] =
                    st.domain_reserved[d].saturating_add(restore_reserved_bytes);
            }
            st.backed_bytes = st.backed_bytes.saturating_sub(undo_backed_bytes);
            st.domain_backed[d] = st.domain_backed[d].saturating_sub(undo_backed_bytes);
            st.occupied_bytes = st.occupied_bytes.saturating_sub(undo_occupied_bytes);
            st.live_bytes = st.live_bytes.saturating_sub(undo_live_bytes);
        }
    }

    /// Returns the total physical capacity configured on `domain` (`0` for
    /// absent/unprobed domains).
    pub(crate) fn domain_capacity(&self, domain: PhysicalMemoryDomain) -> u64 {
        let book = self.lock_book();
        self.domain_capacity_for_reserve(&book, domain)
    }

    #[allow(clippy::too_many_arguments)]
    fn commit_allocation_locked(
        self: &Arc<Self>,
        book: &mut ReservationBook,
        owner: ResourceOwnerId,
        domain: PhysicalMemoryDomain,
        category: ResourceCategory,
        released_reserved_bytes: u64,
        actual_backed_bytes: u64,
        occupied_bytes: u64,
        live_bytes: u64,
    ) -> CommittedAllocation {
        let _pub = self.publish_guard(book);
        let occ = occupied_bytes.min(actual_backed_bytes);
        let live = live_bytes.min(actual_backed_bytes);
        let slot_dom = self.slot_domain(domain);
        self.adjust_additive_locked(book, slot_dom, category, |slot| {
            if released_reserved_bytes > 0 {
                slot.outstanding_credits = slot
                    .outstanding_credits
                    .saturating_sub(released_reserved_bytes);
            }
            slot.backed_bytes = slot.backed_bytes.saturating_add(actual_backed_bytes);
            slot.occupied_bytes = slot.occupied_bytes.saturating_add(occ);
            slot.live_bytes = slot.live_bytes.saturating_add(live);
        });
        if released_reserved_bytes > 0 && self.is_unified_accel(domain) {
            saturating_fetch_sub(&self.unified_accel_reserved, released_reserved_bytes);
        }
        if self.is_unified_accel(domain) {
            saturating_fetch_add(&self.unified_accel_backed, actual_backed_bytes);
        }
        let d = domain.index();
        let st = book
            .owners
            .entry(owner)
            .or_insert_with(|| OwnerLedgerSnapshot {
                owner_id: owner.0,
                kind: None,
                ..OwnerLedgerSnapshot::default()
            });
        if released_reserved_bytes > 0 {
            st.reserved_credits_bytes = st
                .reserved_credits_bytes
                .saturating_sub(released_reserved_bytes);
            st.domain_reserved[d] = st.domain_reserved[d].saturating_sub(released_reserved_bytes);
        }
        st.backed_bytes = st.backed_bytes.saturating_add(actual_backed_bytes);
        st.domain_backed[d] = st.domain_backed[d].saturating_add(actual_backed_bytes);
        st.occupied_bytes = st.occupied_bytes.saturating_add(occ);
        st.live_bytes = st.live_bytes.saturating_add(live);
        st.peak_live_bytes = max_u64(st.peak_live_bytes, st.live_bytes);
        CommittedAllocation {
            ledger: Arc::clone(self),
            owner,
            domain,
            category,
            backed_bytes: actual_backed_bytes,
            occupied_bytes: occ,
            live_bytes: live,
            verified_allocation_generation: 0,
            active: true,
        }
    }

    fn inactive_committed(
        self: &Arc<Self>,
        owner: ResourceOwnerId,
        domain: PhysicalMemoryDomain,
        category: ResourceCategory,
    ) -> CommittedAllocation {
        CommittedAllocation {
            ledger: Arc::clone(self),
            owner,
            domain,
            category,
            backed_bytes: 0,
            occupied_bytes: 0,
            live_bytes: 0,
            verified_allocation_generation: 0,
            active: false,
        }
    }

    /// Records an additive post-snapshot committed allocation (`bytes`) under `owner` without
    /// consuming startup baseline (`snapshot_unattributed_external` or `snapshot_unattributed_rss`).
    pub(crate) fn record_committed(
        self: &Arc<Self>,
        owner: ResourceOwnerId,
        domain: PhysicalMemoryDomain,
        category: ResourceCategory,
        bytes: u64,
    ) -> CommittedAllocation {
        if bytes == 0 {
            return self.inactive_committed(owner, domain, category);
        }
        self.with_cross_process_book_lock(|cp, book| {
            let _pub = self.publish_guard(book);
            let alloc = self
                .commit_allocation_locked(book, owner, domain, category, 0, bytes, bytes, bytes);
            self.publish_cross_process_best_effort(cp, book);
            alloc
        })
    }

    fn reclassify_preallocated_locked(
        &self,
        book: &mut ReservationBook,
        domain: PhysicalMemoryDomain,
        category: ResourceCategory,
        bytes: u64,
        deduct_own_rss: bool,
    ) {
        if bytes == 0 {
            return;
        }
        let _pub = self.publish_guard(book);
        let d = domain.index();
        let mut rem = bytes;
        let deduct_rss = |book: &mut ReservationBook, rem: &mut u64| {
            if *rem == 0 || (!deduct_own_rss && category == ResourceCategory::ExecutionWorkspace) {
                return;
            }
            let from_rss = book.snapshot_unattributed_rss[d].min(*rem);
            if from_rss > 0 {
                book.snapshot_unattributed_rss[d] -= from_rss;
                let exec_idx = ResourceCategory::ExecutionWorkspace.index();
                let exec = &mut book.snapshot_overlays[d][exec_idx];
                exec.backed_bytes = exec.backed_bytes.saturating_sub(from_rss);
                exec.occupied_bytes = exec.occupied_bytes.saturating_sub(from_rss);
                exec.live_bytes = exec.live_bytes.saturating_sub(from_rss);
                let _ = self.sync_slot_locked(book, domain, ResourceCategory::ExecutionWorkspace);
                *rem -= from_rss;
            }
        };
        let deduct_ext = |book: &mut ReservationBook, rem: &mut u64| {
            if *rem == 0 {
                return;
            }
            let from_ext = book.snapshot_unattributed_external[d].min(*rem);
            if from_ext > 0 {
                book.snapshot_unattributed_external[d] -= from_ext;
                saturating_fetch_sub(&self.domain_overhead[d].external_usage_bytes, from_ext);
                *rem -= from_ext;
            }
        };
        if domain == PhysicalMemoryDomain::HostRam {
            deduct_rss(book, &mut rem);
            deduct_ext(book, &mut rem);
        } else {
            deduct_ext(book, &mut rem);
            deduct_rss(book, &mut rem);
        }
    }

    fn set_adopted_category_for_owner_locked(
        &self,
        book: &mut ReservationBook,
        owner: Option<ResourceOwnerId>,
        domain: PhysicalMemoryDomain,
        category: ResourceCategory,
        metrics: ResourceMetrics,
        reclassify_external: bool,
    ) {
        let _pub = self.publish_guard(book);
        let d = domain.index();
        let c = category.index();
        if reclassify_external {
            let prev_backed = match owner {
                None => book.snapshot_overlays[d][c].backed_bytes,
                Some(ow) => book
                    .owner_overlays
                    .get(&ow)
                    .map_or(0, |m| m[d][c].backed_bytes),
            };
            let delta = metrics.backed_bytes.saturating_sub(prev_backed);
            if delta > 0 {
                self.reclassify_preallocated_locked(book, domain, category, delta, false);
            }
        }
        self.set_category_for_owner_locked(book, owner, domain, category, metrics);
    }

    fn set_adopted_category_locked(
        &self,
        book: &mut ReservationBook,
        domain: PhysicalMemoryDomain,
        category: ResourceCategory,
        metrics: ResourceMetrics,
    ) {
        self.set_adopted_category_for_owner_locked(book, None, domain, category, metrics, true);
    }

    /// Attributes already-allocated backing (`bytes`) onto `owner`, converting any matching
    /// startup snapshot baseline (`external_usage_bytes` or initial `ExecutionWorkspace` RSS)
    /// without double-counting host or accelerator usage.
    pub(crate) fn adopt_preallocated(
        self: &Arc<Self>,
        owner: ResourceOwnerId,
        domain: PhysicalMemoryDomain,
        category: ResourceCategory,
        bytes: u64,
    ) -> CommittedAllocation {
        if bytes == 0 {
            return self.inactive_committed(owner, domain, category);
        }
        self.with_cross_process_book_lock(|cp, book| {
            let _pub = self.publish_guard(book);
            let slot_dom = self.slot_domain(domain);
            self.reclassify_preallocated_locked(book, slot_dom, category, bytes, true);
            let alloc = self
                .commit_allocation_locked(book, owner, domain, category, 0, bytes, bytes, bytes);
            self.publish_cross_process_best_effort(cp, book);
            alloc
        })
    }

    /// Reclassifies initial pre-allocated device KV and recurrent backing onto an owner-scoped
    /// overlay. Deducts startup baseline only for `reclassify_external` set to true. Thus shared
    /// multi-stepper adoption neither clobbers nor double-deducts sibling steppers.
    #[cfg_attr(
        not(feature = "native-cuda"),
        allow(
            dead_code,
            reason = "called by native CUDA DeviceStepper construction and tests"
        )
    )]
    pub(crate) fn adopt_preallocated_categories_for_owner(
        &self,
        owner: Option<ResourceOwnerId>,
        domain: PhysicalMemoryDomain,
        global_kv_bytes: u64,
        swa_kv_bytes: u64,
        recurrent_bytes: u64,
        reclassify_external: bool,
    ) {
        if global_kv_bytes == 0 && swa_kv_bytes == 0 && recurrent_bytes == 0 {
            return;
        }
        let slot_dom = self.slot_domain(domain);
        self.with_cross_process_book_lock(|cp, book| {
            let _pub = self.publish_guard(book);
            if global_kv_bytes > 0 {
                self.set_adopted_category_for_owner_locked(
                    book,
                    owner,
                    slot_dom,
                    ResourceCategory::GlobalKv,
                    ResourceMetrics {
                        logical_bytes: global_kv_bytes,
                        backed_bytes: global_kv_bytes,
                        ..ResourceMetrics::default()
                    },
                    reclassify_external,
                );
            }
            if swa_kv_bytes > 0 {
                self.set_adopted_category_for_owner_locked(
                    book,
                    owner,
                    slot_dom,
                    ResourceCategory::SlidingWindowKv,
                    ResourceMetrics {
                        logical_bytes: swa_kv_bytes,
                        backed_bytes: swa_kv_bytes,
                        ..ResourceMetrics::default()
                    },
                    reclassify_external,
                );
            }
            if recurrent_bytes > 0 {
                self.set_adopted_category_for_owner_locked(
                    book,
                    owner,
                    slot_dom,
                    ResourceCategory::RecurrentState,
                    ResourceMetrics {
                        logical_bytes: recurrent_bytes,
                        backed_bytes: recurrent_bytes,
                        occupied_bytes: recurrent_bytes,
                        live_bytes: recurrent_bytes,
                        peak_live_bytes: recurrent_bytes,
                        ..ResourceMetrics::default()
                    },
                    reclassify_external,
                );
            }
            self.publish_cross_process_best_effort(cp, book);
        });
    }

    /// Reclassifies initial pre-allocated device KV and recurrent backing out of the startup
    /// external/RSS snapshot onto `GlobalKv`, `SlidingWindowKv`, and `RecurrentState`.
    pub(crate) fn adopt_preallocated_categories(
        &self,
        domain: PhysicalMemoryDomain,
        global_kv_bytes: u64,
        swa_kv_bytes: u64,
        recurrent_bytes: u64,
    ) {
        self.adopt_preallocated_categories_for_owner(
            None,
            domain,
            global_kv_bytes,
            swa_kv_bytes,
            recurrent_bytes,
            true,
        );
    }

    fn set_local_nvme_capacity_locked(
        &self,
        book: &mut ReservationBook,
        capacity_bytes: Option<u64>,
    ) {
        let _pub = self.publish_guard(book);
        book.local_nvme_capacity_bytes = capacity_bytes;
        match capacity_bytes {
            Some(cap) => {
                self.local_nvme_capacity_bytes.store(cap, Ordering::Relaxed);
                self.local_nvme_capacity_has.store(true, Ordering::Release);
            }
            None => {
                self.local_nvme_capacity_has.store(false, Ordering::Release);
                self.local_nvme_capacity_bytes.store(0, Ordering::Relaxed);
            }
        }
    }

    /// Configures an explicit physical quota bound for [`PhysicalMemoryDomain::LocalNvme`].
    pub(crate) fn set_local_nvme_capacity(&self, capacity_bytes: Option<u64>) {
        let mut book = self.lock_book();
        self.set_local_nvme_capacity_locked(&mut book, capacity_bytes);
    }

    /// Atomically checks available capacity on `domain` and reserves `bytes` under `owner`.
    ///
    /// Returns a scoped [`LedgerReservation`] RAII handle. Dropping it
    /// before [`LedgerReservation::commit`] automatically releases 100% of the reserved credits.
    pub(crate) fn try_reserve(
        self: &Arc<Self>,
        owner: ResourceOwnerId,
        domain: PhysicalMemoryDomain,
        category: ResourceCategory,
        bytes: u64,
    ) -> Result<LedgerReservation, ResourceReserveError> {
        self.with_cross_process_book_lock(|cp, book| {
            self.check_headroom_with_cp_locked(cp, book, owner, domain, category, bytes)?;
            let _pub = self.publish_guard(book);
            let res = self.reserve_credits_locked(book, owner, domain, category, bytes);
            if self.publish_cross_process_locked(cp, book).is_err() {
                let mut tmp = res;
                tmp.active = false;
                self.release_credits_locked(book, owner, domain, category, bytes);
                return Err(ResourceReserveError {
                    owner,
                    domain,
                    category,
                    requested_bytes: bytes,
                    available_bytes: 0,
                    reason: "cross-process host ledger publish failed",
                });
            }
            Ok(res)
        })
    }

    /// Reserves logical capacity and/or virtual address space on the topology-normalized domain
    /// slot without consuming physical headroom. Dropping the returned [`LogicalReservation`]
    /// releases both cleanly.
    pub(crate) fn reserve_logical(
        self: &Arc<Self>,
        owner: ResourceOwnerId,
        domain: PhysicalMemoryDomain,
        category: ResourceCategory,
        logical_bytes: u64,
        reserved_va_bytes: u64,
    ) -> LogicalReservation {
        if logical_bytes == 0 && reserved_va_bytes == 0 {
            return LogicalReservation {
                ledger: Arc::clone(self),
                owner,
                domain,
                category,
                logical_bytes: 0,
                reserved_va_bytes: 0,
                active: false,
            };
        }
        let mut book = self.lock_book();
        let slot_dom = self.slot_domain(domain);
        self.adjust_additive_locked(&mut book, slot_dom, category, |slot| {
            slot.logical_bytes = slot.logical_bytes.saturating_add(logical_bytes);
            slot.reserved_va_bytes = slot.reserved_va_bytes.saturating_add(reserved_va_bytes);
        });
        let st = book
            .owners
            .entry(owner)
            .or_insert_with(|| OwnerLedgerSnapshot {
                owner_id: owner.0,
                ..OwnerLedgerSnapshot::default()
            });
        st.logical_bytes = st.logical_bytes.saturating_add(logical_bytes);
        st.reserved_va_bytes = st.reserved_va_bytes.saturating_add(reserved_va_bytes);
        LogicalReservation {
            ledger: Arc::clone(self),
            owner,
            domain,
            category,
            logical_bytes,
            reserved_va_bytes,
            active: true,
        }
    }

    /// Creates authoritative [`ResourceLedgerVmmHooks`] binding VMM allocations, credits, VA, and
    /// owner-independent quarantine onto `(owner, domain, category)` of this ledger.
    pub(crate) fn vmm_hooks(
        self: &Arc<Self>,
        owner: ResourceOwnerId,
        domain: PhysicalMemoryDomain,
        category: ResourceCategory,
    ) -> ResourceLedgerVmmHooks {
        ResourceLedgerVmmHooks::new(Arc::clone(self), owner, domain, category)
    }

    /// Convenience builder binding VMM hooks onto `self.canonical_device_domain()`.
    pub(crate) fn device_vmm_hooks(
        self: &Arc<Self>,
        owner: ResourceOwnerId,
        category: ResourceCategory,
    ) -> ResourceLedgerVmmHooks {
        ResourceLedgerVmmHooks::for_device(Arc::clone(self), owner, category)
    }

    /// Returns all currently quarantined physical handles retained inside this ledger (independent
    /// of whether their original buffer, pool, worker, or model has dropped).
    pub(crate) fn quarantined_records(&self) -> Vec<QuarantinedPhysicalRecord> {
        let book = self.lock_book();
        book.vmm_physical_handles
            .iter()
            .filter_map(|(&id, entry)| {
                entry.quarantined.then_some(QuarantinedPhysicalRecord {
                    token: VmmPhysicalToken {
                        id,
                        bytes: entry.bytes,
                    },
                    owner: entry.owner,
                    domain: entry.domain,
                    category: entry.category,
                    bytes: entry.bytes,
                    reason: entry.quarantine_reason.unwrap_or("quarantined"),
                })
            })
            .collect()
    }

    /// Releases a previously quarantined VMM physical handle ONLY once after external resolution
    /// positively establishes that `cuMemRelease` succeeded. Refuses live (non-quarantined)
    /// handles, double-release, or unknown/mismatched tokens without underflow.
    pub(crate) fn confirm_quarantined_release(
        &self,
        token: VmmPhysicalToken,
    ) -> Result<u64, EngError> {
        self.with_cross_process_book_lock(|cp, book| {
            let Some(&peek) = book.vmm_physical_handles.get(&token.id) else {
                return Err(EngError::BadRequest(format!(
                    "VMM physical handle {} is unknown or already released",
                    token.id
                )));
            };
            if peek.bytes != token.bytes {
                return Err(EngError::BadRequest(format!(
                    "VMM physical handle {} size mismatch: expected {} bytes, got {}",
                    token.id, peek.bytes, token.bytes
                )));
            }
            if !peek.quarantined {
                return Err(EngError::BadRequest(format!(
                    "VMM physical handle {} is still live (not quarantined) and cannot be confirmed-released",
                    token.id
                )));
            }
            match cp {
                CrossProcessLock::Detached => {}
                CrossProcessLock::Failed { error, .. } => {
                    return Err(EngError::MemoryPlan(error.describe()));
                }
                CrossProcessLock::Locked { bridge, guard } => {
                    bridge.confirm_remove_quarantine_locked(guard, token.id, token.bytes)?;
                }
            }
            let released = self.release_vmm_physical_locked(book, token, true)?;
            self.publish_cross_process_best_effort(cp, book);
            Ok(released)
        })
    }

    /// Releases virtual address reservation accounting conservatively left behind after a buffer
    /// entered quarantine and deferred `cuMemAddressFree` until physical handles resolved.
    pub(crate) fn confirm_vmm_va_release(
        &self,
        owner: ResourceOwnerId,
        domain: PhysicalMemoryDomain,
        category: ResourceCategory,
        va_bytes: u64,
        logical_bytes: u64,
    ) {
        self.on_vmm_va_released(owner, domain, category, va_bytes, logical_bytes);
    }

    fn reserve_vmm_credit(
        &self,
        owner: ResourceOwnerId,
        domain: PhysicalMemoryDomain,
        category: ResourceCategory,
        bytes: u64,
    ) -> Result<VmmCreditToken, EngError> {
        if bytes == 0 {
            return Ok(VmmCreditToken { id: 0, bytes: 0 });
        }
        self.with_cross_process_book_lock(|cp, book| {
            self.check_headroom_with_cp_locked(cp, book, owner, domain, category, bytes)
                .map_err(|err| EngError::MemoryPlan(err.to_string()))?;
            let _pub = self.publish_guard(book);
            let slot_dom = self.slot_domain(domain);
            let id = book.next_vmm_id;
            book.next_vmm_id = book.next_vmm_id.saturating_add(1);
            book.vmm_credits.insert(
                id,
                VmmCreditEntry {
                    owner,
                    domain,
                    slot_dom,
                    category,
                    remaining_bytes: bytes,
                },
            );
            self.adjust_additive_locked(book, slot_dom, category, |slot| {
                slot.outstanding_credits = slot.outstanding_credits.saturating_add(bytes);
            });
            if self.is_unified_accel(domain) {
                saturating_fetch_add(&self.unified_accel_reserved, bytes);
            }
            let d = domain.index();
            let st = book
                .owners
                .entry(owner)
                .or_insert_with(|| OwnerLedgerSnapshot {
                    owner_id: owner.0,
                    ..OwnerLedgerSnapshot::default()
                });
            st.reserved_credits_bytes = st.reserved_credits_bytes.saturating_add(bytes);
            st.domain_reserved[d] = st.domain_reserved[d].saturating_add(bytes);
            if let Err(err) = self.publish_cross_process_locked(cp, book) {
                book.vmm_credits.remove(&id);
                self.release_credits_locked(book, owner, domain, category, bytes);
                return Err(err);
            }
            Ok(VmmCreditToken { id, bytes })
        })
    }

    fn adopt_reservation_as_vmm_credit(
        &self,
        mut reservation: LedgerReservation,
    ) -> Result<VmmCreditToken, EngError> {
        if !std::ptr::eq(self, Arc::as_ptr(&reservation.ledger)) {
            return Err(EngError::BadRequest(
                "cannot adopt LedgerReservation issued by another ResourceLedger".to_owned(),
            ));
        }
        if !reservation.active || reservation.reserved_bytes == 0 {
            reservation.active = false;
            return Ok(VmmCreditToken { id: 0, bytes: 0 });
        }
        let mut book = self.lock_book();
        let bytes = reservation.reserved_bytes;
        let owner = reservation.owner;
        let domain = reservation.domain;
        let category = reservation.category;
        let slot_dom = self.slot_domain(domain);
        reservation.active = false;
        let id = book.next_vmm_id;
        book.next_vmm_id = book.next_vmm_id.saturating_add(1);
        book.vmm_credits.insert(
            id,
            VmmCreditEntry {
                owner,
                domain,
                slot_dom,
                category,
                remaining_bytes: bytes,
            },
        );
        Ok(VmmCreditToken { id, bytes })
    }

    fn commit_vmm_allocated(
        &self,
        fallback_owner: ResourceOwnerId,
        fallback_domain: PhysicalMemoryDomain,
        fallback_category: ResourceCategory,
        credit: VmmCreditToken,
    ) -> VmmPhysicalToken {
        self.with_cross_process_book_lock(|cp, book| {
            let (owner, domain, slot_dom, category, consumed_credit) =
                if let Some(mut entry) = book.vmm_credits.remove(&credit.id) {
                    let consumed = credit.bytes.min(entry.remaining_bytes);
                    entry.remaining_bytes -= consumed;
                    if entry.remaining_bytes > 0 {
                        book.vmm_credits.insert(credit.id, entry);
                    }
                    (
                        entry.owner,
                        entry.domain,
                        entry.slot_dom,
                        entry.category,
                        consumed,
                    )
                } else {
                    (
                        fallback_owner,
                        fallback_domain,
                        self.slot_domain(fallback_domain),
                        fallback_category,
                        0,
                    )
                };

            let _pub = self.publish_guard(book);
            if consumed_credit > 0 && self.is_unified_accel(domain) {
                saturating_fetch_sub(&self.unified_accel_reserved, consumed_credit);
            }
            if credit.bytes > 0 && self.is_unified_accel(domain) {
                saturating_fetch_add(&self.unified_accel_backed, credit.bytes);
            }

            self.adjust_additive_locked(book, slot_dom, category, |slot| {
                if consumed_credit > 0 {
                    slot.outstanding_credits =
                        slot.outstanding_credits.saturating_sub(consumed_credit);
                }
                slot.backed_bytes = slot.backed_bytes.saturating_add(credit.bytes);
            });

            let d = domain.index();
            let st = book
                .owners
                .entry(owner)
                .or_insert_with(|| OwnerLedgerSnapshot {
                    owner_id: owner.0,
                    ..OwnerLedgerSnapshot::default()
                });
            if consumed_credit > 0 {
                st.reserved_credits_bytes =
                    st.reserved_credits_bytes.saturating_sub(consumed_credit);
                st.domain_reserved[d] = st.domain_reserved[d].saturating_sub(consumed_credit);
            }
            st.backed_bytes = st.backed_bytes.saturating_add(credit.bytes);
            st.domain_backed[d] = st.domain_backed[d].saturating_add(credit.bytes);

            let phys_id = book.next_vmm_id;
            book.next_vmm_id = book.next_vmm_id.saturating_add(1);
            book.vmm_physical_handles.insert(
                phys_id,
                VmmPhysicalEntry {
                    owner,
                    domain,
                    slot_dom,
                    category,
                    bytes: credit.bytes,
                    quarantined: false,
                    quarantine_reason: None,
                },
            );
            self.publish_cross_process_best_effort(cp, book);
            VmmPhysicalToken {
                id: phys_id,
                bytes: credit.bytes,
            }
        })
    }

    fn mark_vmm_quarantined(&self, physical: &VmmPhysicalToken, reason: &'static str) {
        self.with_cross_process_book_lock(|cp, book| {
            let Some(entry) = book.vmm_physical_handles.get_mut(&physical.id).copied() else {
                return;
            };
            if entry.quarantined {
                return;
            }
            match cp {
                CrossProcessLock::Locked { bridge, guard } => {
                    let rec = CrossProcessQuarantineRecord {
                        owner_pid: bridge.pid(),
                        instance_id: bridge.instance_id(),
                        handle_id: physical.id,
                        owner_id: entry.owner.0,
                        domain: entry.domain.index() as u8,
                        slot_dom: entry.slot_dom.index() as u8,
                        category: entry.category.index() as u8,
                        device_key: bridge.device_key().map(str::to_owned),
                        bytes: entry.bytes,
                        unified_accel: self.is_unified_accel(entry.domain),
                        reason: reason.to_owned(),
                    };
                    if let Err(err) = bridge.write_quarantine_locked(guard, &rec) {
                        eprintln!(
                            "resource_ledger: warning: failed persisting quarantine record for handle {}: {} (retaining physical backing under healthy accounting)",
                            physical.id,
                            err.describe()
                        );
                        return;
                    }
                }
                CrossProcessLock::Failed { error, .. } => {
                    eprintln!(
                        "resource_ledger: warning: host ledger lock failed persisting quarantine record for handle {}: {} (retaining physical backing under healthy accounting)",
                        physical.id,
                        error.describe()
                    );
                    return;
                }
                CrossProcessLock::Detached => {}
            }
            if let Some(stored) = book.vmm_physical_handles.get_mut(&physical.id) {
                stored.quarantined = true;
                stored.quarantine_reason = Some(reason);
            }
            self.adjust_additive_locked(book, entry.slot_dom, entry.category, |slot| {
                slot.quarantined_bytes = slot.quarantined_bytes.saturating_add(entry.bytes);
            });
            if let Some(st) = book.owners.get_mut(&entry.owner) {
                let d = entry.domain.index();
                st.quarantined_bytes = st.quarantined_bytes.saturating_add(entry.bytes);
                st.domain_quarantined[d] = st.domain_quarantined[d].saturating_add(entry.bytes);
            }
            self.publish_cross_process_best_effort(cp, book);
        });
    }

    fn release_vmm_physical_locked(
        &self,
        book: &mut ReservationBook,
        physical: VmmPhysicalToken,
        require_quarantined: bool,
    ) -> Result<u64, EngError> {
        let Some(&peek) = book.vmm_physical_handles.get(&physical.id) else {
            return Err(EngError::BadRequest(format!(
                "VMM physical handle {} is unknown or already released",
                physical.id
            )));
        };
        if peek.bytes != physical.bytes {
            return Err(EngError::BadRequest(format!(
                "VMM physical handle {} size mismatch: expected {} bytes, got {}",
                physical.id, peek.bytes, physical.bytes
            )));
        }
        if require_quarantined && !peek.quarantined {
            return Err(EngError::BadRequest(format!(
                "VMM physical handle {} is still live (not quarantined) and cannot be confirmed-released",
                physical.id
            )));
        }
        let _pub = self.publish_guard(book);
        let entry = book
            .vmm_physical_handles
            .remove(&physical.id)
            .expect("verified present");
        if self.is_unified_accel(entry.domain) {
            saturating_fetch_sub(&self.unified_accel_backed, entry.bytes);
        }
        self.adjust_additive_locked(book, entry.slot_dom, entry.category, |slot| {
            slot.backed_bytes = slot.backed_bytes.saturating_sub(entry.bytes);
            if entry.quarantined {
                slot.quarantined_bytes = slot.quarantined_bytes.saturating_sub(entry.bytes);
            }
        });
        if let Some(st) = book.owners.get_mut(&entry.owner) {
            let d = entry.domain.index();
            st.backed_bytes = st.backed_bytes.saturating_sub(entry.bytes);
            st.domain_backed[d] = st.domain_backed[d].saturating_sub(entry.bytes);
            if entry.quarantined {
                st.quarantined_bytes = st.quarantined_bytes.saturating_sub(entry.bytes);
                st.domain_quarantined[d] = st.domain_quarantined[d].saturating_sub(entry.bytes);
            }
        }
        Ok(entry.bytes)
    }

    fn release_vmm_physical(&self, physical: VmmPhysicalToken) {
        self.with_cross_process_book_lock(|cp, book| {
            let was_quarantined = book
                .vmm_physical_handles
                .get(&physical.id)
                .is_some_and(|e| e.quarantined);
            if let Ok(released) = self.release_vmm_physical_locked(book, physical, false) {
                if was_quarantined && let CrossProcessLock::Locked { bridge, guard } = cp {
                    let _ = bridge.confirm_remove_quarantine_locked(guard, physical.id, released);
                }
                self.publish_cross_process_best_effort(cp, book);
            }
        });
    }

    fn cancel_vmm_credit(&self, credit: VmmCreditToken) {
        if credit.id == 0 || credit.bytes == 0 {
            return;
        }
        self.with_cross_process_book_lock(|cp, book| {
            let Some(mut entry) = book.vmm_credits.remove(&credit.id) else {
                return;
            };
            let cancel_bytes = credit.bytes.min(entry.remaining_bytes);
            entry.remaining_bytes -= cancel_bytes;
            if entry.remaining_bytes > 0 {
                book.vmm_credits.insert(credit.id, entry);
            }
            if cancel_bytes == 0 {
                return;
            }
            let _pub = self.publish_guard(book);
            if self.is_unified_accel(entry.domain) {
                saturating_fetch_sub(&self.unified_accel_reserved, cancel_bytes);
            }
            self.adjust_additive_locked(book, entry.slot_dom, entry.category, |slot| {
                slot.outstanding_credits = slot.outstanding_credits.saturating_sub(cancel_bytes);
            });
            if let Some(st) = book.owners.get_mut(&entry.owner) {
                let d = entry.domain.index();
                st.reserved_credits_bytes = st.reserved_credits_bytes.saturating_sub(cancel_bytes);
                st.domain_reserved[d] = st.domain_reserved[d].saturating_sub(cancel_bytes);
            }
            self.publish_cross_process_best_effort(cp, book);
        });
    }

    fn on_vmm_va_reserved(
        &self,
        owner: ResourceOwnerId,
        domain: PhysicalMemoryDomain,
        category: ResourceCategory,
        va_bytes: u64,
        logical_bytes: u64,
    ) {
        if va_bytes == 0 && logical_bytes == 0 {
            return;
        }
        let mut book = self.lock_book();
        let slot_dom = self.slot_domain(domain);
        self.adjust_additive_locked(&mut book, slot_dom, category, |slot| {
            slot.reserved_va_bytes = slot.reserved_va_bytes.saturating_add(va_bytes);
            slot.logical_bytes = slot.logical_bytes.saturating_add(logical_bytes);
        });
        let st = book
            .owners
            .entry(owner)
            .or_insert_with(|| OwnerLedgerSnapshot {
                owner_id: owner.0,
                ..OwnerLedgerSnapshot::default()
            });
        st.reserved_va_bytes = st.reserved_va_bytes.saturating_add(va_bytes);
        st.logical_bytes = st.logical_bytes.saturating_add(logical_bytes);
    }

    fn on_vmm_va_released(
        &self,
        owner: ResourceOwnerId,
        domain: PhysicalMemoryDomain,
        category: ResourceCategory,
        va_bytes: u64,
        logical_bytes: u64,
    ) {
        if va_bytes == 0 && logical_bytes == 0 {
            return;
        }
        let mut book = self.lock_book();
        let slot_dom = self.slot_domain(domain);
        self.adjust_additive_locked(&mut book, slot_dom, category, |slot| {
            slot.reserved_va_bytes = slot.reserved_va_bytes.saturating_sub(va_bytes);
            slot.logical_bytes = slot.logical_bytes.saturating_sub(logical_bytes);
        });
        if let Some(st) = book.owners.get_mut(&owner) {
            st.reserved_va_bytes = st.reserved_va_bytes.saturating_sub(va_bytes);
            st.logical_bytes = st.logical_bytes.saturating_sub(logical_bytes);
        }
    }

    /// Creates a discrete device + host DRAM ledger.
    pub(crate) const fn discrete(device_capacity_bytes: u64, host_capacity_bytes: u64) -> Self {
        Self::new(MemoryTopology::Discrete {
            device_capacity_bytes,
            host_capacity_bytes,
        })
    }

    /// Creates a unified-memory ledger (Apple Silicon Metal/MLX or NVIDIA Jetson/Tegra).
    pub(crate) const fn unified(
        unified_capacity_bytes: u64,
        working_set_ceiling_bytes: Option<u64>,
    ) -> Self {
        Self::new(MemoryTopology::Unified {
            unified_capacity_bytes,
            working_set_ceiling_bytes,
        })
    }

    #[inline]
    pub(crate) const fn topology(&self) -> MemoryTopology {
        self.topology
    }

    /// Canonical accelerator domain for this topology (`UnifiedMemory` on unified systems,
    /// `DiscreteDevice` on discrete-GPU hosts).
    #[inline]
    pub(crate) const fn canonical_device_domain(&self) -> PhysicalMemoryDomain {
        if self.topology.is_unified() {
            PhysicalMemoryDomain::UnifiedMemory
        } else {
            PhysicalMemoryDomain::DiscreteDevice
        }
    }

    /// Canonical host domain for this topology (`UnifiedMemory` on unified systems,
    /// `HostRam` on discrete-GPU hosts).
    #[inline]
    pub(crate) const fn canonical_host_domain(&self) -> PhysicalMemoryDomain {
        if self.topology.is_unified() {
            PhysicalMemoryDomain::UnifiedMemory
        } else {
            PhysicalMemoryDomain::HostRam
        }
    }

    /// Replaces the snapshot overlay metrics of `(domain, category)` while preserving additive
    /// allocations, VMM physical handles/quarantine, and monotonic `peak_live_bytes`.
    #[inline]
    pub(super) fn set_category(
        &self,
        domain: PhysicalMemoryDomain,
        category: ResourceCategory,
        metrics: ResourceMetrics,
    ) {
        self.with_cross_process_book_lock(|cp, book| {
            self.set_category_locked(book, domain, category, metrics);
            self.publish_cross_process_best_effort(cp, book);
        });
    }

    #[cfg(test)]
    pub(crate) fn set_category_for_test(
        &self,
        domain: PhysicalMemoryDomain,
        category: ResourceCategory,
        metrics: ResourceMetrics,
    ) {
        self.set_category(domain, category, metrics);
    }

    /// The next grant id the reservation book would issue.
    #[cfg(test)]
    pub(crate) fn next_grant_id(&self) -> u64 {
        self.lock_book().next_grant_id
    }

    /// The accelerator budget of the ledger's topology.
    #[cfg(test)]
    pub(crate) fn accelerator_budget_bytes(&self) -> u64 {
        self.topology.accelerator_budget_bytes()
    }

    /// Resets `(domain, category)` including its `peak_live_bytes` high-water mark.
    #[cfg(test)]
    #[inline]
    pub(super) fn clear_category(&self, domain: PhysicalMemoryDomain, category: ResourceCategory) {
        self.with_cross_process_book_lock(|cp, book| {
            let _pub = self.publish_guard(book);
            let d = domain.index();
            let c = category.index();
            book.snapshot_overlays[d][c] = ResourceMetrics::ZERO;
            for overlay in book.owner_overlays.values_mut() {
                overlay[d][c] = ResourceMetrics::ZERO;
            }
            book.additive_slots[d][c] = ResourceMetrics::ZERO;
            self.slots[d][c].reset_all();
            self.publish_cross_process_best_effort(cp, book);
        });
    }

    #[inline]
    fn set_domain_overhead_locked(
        &self,
        book: &ReservationBook,
        domain: PhysicalMemoryDomain,
        static_reserve_bytes: u64,
        external_usage_bytes: u64,
    ) {
        let _pub = self.publish_guard(book);
        let slot = &self.domain_overhead[domain.index()];
        slot.static_reserve_bytes
            .store(static_reserve_bytes, Ordering::Relaxed);
        slot.external_usage_bytes
            .store(external_usage_bytes, Ordering::Relaxed);
    }

    /// Sets pool-wide admission reserve (`static_reserve_bytes`) and driver/other-process usage
    /// (`external_usage_bytes`) for `domain`.
    #[inline]
    pub(crate) fn set_domain_overhead(
        &self,
        domain: PhysicalMemoryDomain,
        static_reserve_bytes: u64,
        external_usage_bytes: u64,
    ) {
        let book = self.lock_book();
        self.set_domain_overhead_locked(&book, domain, static_reserve_bytes, external_usage_bytes);
    }

    /// Hot-path update of `backed_bytes` and `occupied_bytes` for `(domain, category)`.
    #[cfg(test)]
    #[inline]
    pub(super) fn update_backing(
        &self,
        domain: PhysicalMemoryDomain,
        category: ResourceCategory,
        backed_bytes: u64,
        occupied_bytes: u64,
    ) {
        let mut book = self.lock_book();
        let _pub = self.publish_guard(&book);
        let slot_dom = self.slot_domain(domain);
        let overlay = &mut book.snapshot_overlays[slot_dom.index()][category.index()];
        overlay.backed_bytes = backed_bytes;
        overlay.occupied_bytes = occupied_bytes;
        let _ = self.sync_slot_locked(&book, slot_dom, category);
    }

    /// Domain-normalized additive increment of `backed_bytes` (returns new value).
    #[inline]
    pub(super) fn add_backed_bytes(
        &self,
        domain: PhysicalMemoryDomain,
        category: ResourceCategory,
        delta: u64,
    ) -> u64 {
        self.with_cross_process_book_lock(|cp, book| {
            let _pub = self.publish_guard(book);
            let slot_dom = self.slot_domain(domain);
            if delta > 0 && self.is_unified_accel(domain) {
                saturating_fetch_add(&self.unified_accel_backed, delta);
            }
            let val = self
                .adjust_additive_locked(book, slot_dom, category, |slot| {
                    slot.backed_bytes = slot.backed_bytes.saturating_add(delta);
                })
                .backed_bytes;
            self.publish_cross_process_best_effort(cp, book);
            val
        })
    }

    /// Domain-normalized additive decrement of `backed_bytes` (returns new value).
    #[inline]
    pub(super) fn sub_backed_bytes(
        &self,
        domain: PhysicalMemoryDomain,
        category: ResourceCategory,
        delta: u64,
    ) -> u64 {
        self.with_cross_process_book_lock(|cp, book| {
            let _pub = self.publish_guard(book);
            let slot_dom = self.slot_domain(domain);
            if delta > 0 && self.is_unified_accel(domain) {
                saturating_fetch_sub(&self.unified_accel_backed, delta);
            }
            let val = self
                .adjust_additive_locked(book, slot_dom, category, |slot| {
                    slot.backed_bytes = slot.backed_bytes.saturating_sub(delta);
                })
                .backed_bytes;
            self.publish_cross_process_best_effort(cp, book);
            val
        })
    }

    /// Domain-normalized additive increment of `logical_bytes` (e.g. quota limit reservation).
    #[inline]
    pub(super) fn add_logical_bytes(
        &self,
        domain: PhysicalMemoryDomain,
        category: ResourceCategory,
        delta: u64,
    ) -> u64 {
        let mut book = self.lock_book();
        let slot_dom = self.slot_domain(domain);
        self.adjust_additive_locked(&mut book, slot_dom, category, |slot| {
            slot.logical_bytes = slot.logical_bytes.saturating_add(delta);
        })
        .logical_bytes
    }

    /// Domain-normalized additive decrement of `logical_bytes`.
    #[inline]
    pub(super) fn sub_logical_bytes(
        &self,
        domain: PhysicalMemoryDomain,
        category: ResourceCategory,
        delta: u64,
    ) -> u64 {
        let mut book = self.lock_book();
        let slot_dom = self.slot_domain(domain);
        self.adjust_additive_locked(&mut book, slot_dom, category, |slot| {
            slot.logical_bytes = slot.logical_bytes.saturating_sub(delta);
        })
        .logical_bytes
    }

    /// Domain-normalized RAII byte charge increment (`backed`, `occupied`, `live`, `peak_live`)
    /// used by host `Quota` / `Charge` and derived-state allocations.
    #[inline]
    pub(super) fn add_charged_bytes(
        &self,
        domain: PhysicalMemoryDomain,
        category: ResourceCategory,
        delta: u64,
    ) {
        if delta == 0 {
            return;
        }
        self.with_cross_process_book_lock(|cp, book| {
            let _pub = self.publish_guard(book);
            let slot_dom = self.slot_domain(domain);
            if self.is_unified_accel(domain) {
                saturating_fetch_add(&self.unified_accel_backed, delta);
            }
            let _ = self.adjust_additive_locked(book, slot_dom, category, |slot| {
                slot.backed_bytes = slot.backed_bytes.saturating_add(delta);
                slot.occupied_bytes = slot.occupied_bytes.saturating_add(delta);
                slot.live_bytes = slot.live_bytes.saturating_add(delta);
            });
            self.publish_cross_process_best_effort(cp, book);
        });
    }

    /// Domain-normalized RAII byte charge release (`backed`, `occupied`, `live`) on `Charge`/`Quota` drop.
    #[inline]
    pub(super) fn sub_charged_bytes(
        &self,
        domain: PhysicalMemoryDomain,
        category: ResourceCategory,
        delta: u64,
    ) {
        if delta == 0 {
            return;
        }
        self.with_cross_process_book_lock(|cp, book| {
            let _pub = self.publish_guard(book);
            let slot_dom = self.slot_domain(domain);
            if self.is_unified_accel(domain) {
                saturating_fetch_sub(&self.unified_accel_backed, delta);
            }
            let _ = self.adjust_additive_locked(book, slot_dom, category, |slot| {
                slot.backed_bytes = slot.backed_bytes.saturating_sub(delta);
                slot.occupied_bytes = slot.occupied_bytes.saturating_sub(delta);
                slot.live_bytes = slot.live_bytes.saturating_sub(delta);
            });
            self.publish_cross_process_best_effort(cp, book);
        });
    }

    /// Hot-path atomic update of `live_bytes`, monotonically updating category and domain
    /// `peak_live_bytes`.
    #[cfg(test)]
    #[inline]
    pub(super) fn set_live_bytes(
        &self,
        domain: PhysicalMemoryDomain,
        category: ResourceCategory,
        live_bytes: u64,
    ) {
        let slot = &self.slots[domain.index()][category.index()];
        slot.live_bytes.store(live_bytes, Ordering::Relaxed);
        slot.peak_live_bytes
            .fetch_max(live_bytes, Ordering::Relaxed);
        self.refresh_domain_peak(domain);
    }

    /// Hot-path atomic reservation credit acquisition (`outstanding_credits += delta`).
    #[cfg(test)]
    #[inline]
    pub(super) fn add_credits(
        &self,
        domain: PhysicalMemoryDomain,
        category: ResourceCategory,
        delta: u64,
    ) -> u64 {
        let slot = &self.slots[domain.index()][category.index()];
        saturating_fetch_add(&slot.outstanding_credits, delta)
    }

    /// Hot-path atomic reservation credit release (`outstanding_credits -= delta`).
    #[cfg(test)]
    #[inline]
    pub(super) fn sub_credits(
        &self,
        domain: PhysicalMemoryDomain,
        category: ResourceCategory,
        delta: u64,
    ) -> u64 {
        let slot = &self.slots[domain.index()][category.index()];
        saturating_fetch_sub(&slot.outstanding_credits, delta)
    }

    /// Hot-path atomic update of `shared_bytes` and `reclaimable_bytes`.
    #[cfg(test)]
    #[inline]
    pub(super) fn set_sharing_and_reclaimable(
        &self,
        domain: PhysicalMemoryDomain,
        category: ResourceCategory,
        shared_bytes: u64,
        reclaimable_bytes: u64,
    ) {
        let slot = &self.slots[domain.index()][category.index()];
        slot.shared_bytes.store(shared_bytes, Ordering::Relaxed);
        slot.reclaimable_bytes
            .store(reclaimable_bytes, Ordering::Relaxed);
    }

    /// Domain-normalized update of `transient_peak_bytes` (e.g. during contiguous KV resize or phase swap).
    #[inline]
    pub(super) fn set_transient_peak_bytes(
        &self,
        domain: PhysicalMemoryDomain,
        category: ResourceCategory,
        transient_peak_bytes: u64,
    ) {
        let mut book = self.lock_book();
        let slot_dom = self.slot_domain(domain);
        book.snapshot_overlays[slot_dom.index()][category.index()].transient_peak_bytes =
            transient_peak_bytes;
        let _ = self.sync_slot_locked(&book, slot_dom, category);
    }

    /// Hot-path update of `transient_peak_bytes` across `GlobalKv` and `RecurrentState` together
    /// (zero heap allocations, used while a contiguous per-part resize holds old and new planes).
    #[inline]
    pub(crate) fn set_transient_peak_pair(
        &self,
        domain: PhysicalMemoryDomain,
        global_kv_bytes: u64,
        recurrent_bytes: u64,
    ) {
        let mut book = self.lock_book();
        let _pub = self.publish_guard(&book);
        let slot_dom = self.slot_domain(domain);
        book.snapshot_overlays[slot_dom.index()][ResourceCategory::GlobalKv.index()]
            .transient_peak_bytes = global_kv_bytes;
        let _ = self.sync_slot_locked(&book, slot_dom, ResourceCategory::GlobalKv);
        book.snapshot_overlays[slot_dom.index()][ResourceCategory::RecurrentState.index()]
            .transient_peak_bytes = recurrent_bytes;
        let _ = self.sync_slot_locked(&book, slot_dom, ResourceCategory::RecurrentState);
    }

    /// Hot-path update of explicitly pinned host bytes (`cudaHostAlloc` / `cudaHostRegister`),
    /// tracked independently of Linux `/proc/self/status` `VmPin`/`VmLck` because `nvidia.ko` leaves them `0`.
    #[cfg(test)]
    #[inline]
    pub(super) fn set_pinned_bytes(
        &self,
        domain: PhysicalMemoryDomain,
        category: ResourceCategory,
        pinned_bytes: u64,
    ) {
        let mut book = self.lock_book();
        let _pub = self.publish_guard(&book);
        let slot_dom = self.slot_domain(domain);
        book.snapshot_overlays[slot_dom.index()][category.index()].pinned_bytes = pinned_bytes;
        let _ = self.sync_slot_locked(&book, slot_dom, category);
    }

    /// Domain-normalized additive increment of `pinned_bytes` (returns combined value). Reserve the
    /// pinned subset before allocating buffers. The host reservation already pays for the RAM. This
    /// guard only consumes the tighter pin allowance.
    #[cfg(any(test, all(feature = "native-cuda", target_os = "linux")))]
    pub(crate) fn try_pin_staging(self: &Arc<Self>, bytes: u64) -> Result<StagingPin, EngError> {
        self.with_cross_process_book_lock(|cp, book| {
            let domain = self.canonical_host_domain();
            let category = ResourceCategory::StagingBuffers;
            if book.worker_set.is_some() {
                let CrossProcessLock::Locked { bridge, guard } = cp else {
                    return Err(EngError::MemoryPlan(
                        "no live worker set pin authority".into(),
                    ));
                };
                let state = self.local_physical_state_locked(book);
                let available = bridge.snapshot_peers_locked(guard)?.headroom_for_self(
                    bridge.instance_id(),
                    bridge.device_key(),
                    &state,
                    book.claim_grant.as_ref(),
                    CrossProcessPool::PinnedHost,
                    u64::MAX,
                    0,
                    0,
                );
                if bytes > available {
                    return Err(EngError::MemoryPlan(format!(
                        "worker set pin headroom: requested={bytes}, available={available}"
                    )));
                }
            }
            let total = book.additive_slots[domain.index()][category.index()]
                .pinned_bytes
                .checked_add(bytes)
                .ok_or_else(|| EngError::MemoryPlan("pin overflow".into()))?;
            let _pub = self.publish_guard(book);
            self.adjust_additive_locked(book, domain, category, |s| s.pinned_bytes = total);
            if let Err(err) = self.publish_cross_process_locked(cp, book) {
                self.adjust_additive_locked(book, domain, category, |s| s.pinned_bytes -= bytes);
                return Err(err);
            }
            Ok(StagingPin {
                ledger: Arc::clone(self),
                bytes,
            })
        })
    }

    #[inline]
    fn refresh_domain_peak(&self, domain: PhysicalMemoryDomain) {
        let d = domain.index();
        let mut live_sum = self.domain_overhead[d].live_bytes.load(Ordering::Relaxed);
        for slot in &self.slots[d] {
            live_sum = live_sum.saturating_add(slot.live_bytes.load(Ordering::Relaxed));
        }
        self.domain_peak_live[d].fetch_max(live_sum, Ordering::Relaxed);
    }

    /// Captures a point-in-time [`ResourceLedgerSnapshot`] on the stack with zero heap allocation.
    #[inline]
    pub(crate) fn snapshot(&self) -> ResourceLedgerSnapshot {
        self.snapshot_inner(|| {}).0
    }

    #[cfg(test)]
    #[inline]
    fn snapshot_counting_retries(&self) -> (ResourceLedgerSnapshot, u64) {
        self.snapshot_inner(|| {})
    }

    #[inline]
    fn snapshot_inner(&self, mut on_retry: impl FnMut()) -> (ResourceLedgerSnapshot, u64) {
        let mut retries = 0u64;
        let (
            domain_overhead,
            categories,
            domain_peaks,
            local_nvme_capacity_bytes,
            unified_accel_committed_bytes,
        ) = loop {
            let seq1 = self.snapshot_seq.load(Ordering::Acquire);
            if (seq1 & 1) != 0 {
                retries = retries.saturating_add(1);
                on_retry();
                std::hint::spin_loop();
                continue;
            }
            let domain_overhead: [ResourceMetrics; PhysicalMemoryDomain::COUNT] =
                std::array::from_fn(|d| self.domain_overhead[d].load());
            let categories: [[ResourceMetrics; ResourceCategory::COUNT];
                PhysicalMemoryDomain::COUNT] =
                std::array::from_fn(|d| std::array::from_fn(|c| self.slots[d][c].load()));
            let domain_peaks: [u64; PhysicalMemoryDomain::COUNT] =
                std::array::from_fn(|d| self.domain_peak_live[d].load(Ordering::Relaxed));
            let local_nvme_capacity_bytes = if self.local_nvme_capacity_has.load(Ordering::Acquire)
            {
                Some(self.local_nvme_capacity_bytes.load(Ordering::Relaxed))
            } else {
                None
            };
            let unified_accel_committed_bytes = self
                .unified_accel_reserved
                .load(Ordering::Relaxed)
                .saturating_add(self.unified_accel_backed.load(Ordering::Relaxed));

            std::sync::atomic::fence(Ordering::Acquire);
            let seq2 = self.snapshot_seq.load(Ordering::Relaxed);
            if seq1 == seq2 {
                break (
                    domain_overhead,
                    categories,
                    domain_peaks,
                    local_nvme_capacity_bytes,
                    unified_accel_committed_bytes,
                );
            }
            retries = retries.saturating_add(1);
            on_retry();
            std::hint::spin_loop();
        };

        let domains: [ResourceMetrics; PhysicalMemoryDomain::COUNT] = std::array::from_fn(|d| {
            let over = domain_overhead[d];
            let mut sum = over;
            let mut cat_peak_max = over.peak_live_bytes;
            for &m in &categories[d] {
                sum = sum.saturating_add(m);
                cat_peak_max = max_u64(cat_peak_max, m.peak_live_bytes);
            }
            let dom_peak = domain_peaks[d];
            sum.peak_live_bytes = max_u64(max_u64(dom_peak, sum.live_bytes), cat_peak_max);
            sum
        });

        let effective_physical = match self.topology {
            MemoryTopology::Discrete { .. } => {
                let d0 = domains[PhysicalMemoryDomain::DiscreteDevice.index()];
                let d1 = domains[PhysicalMemoryDomain::HostRam.index()];
                let d2 = domains[PhysicalMemoryDomain::UnifiedMemory.index()];
                d0.saturating_add(d1).saturating_add(d2)
            }
            MemoryTopology::Unified { .. } => {
                let over_u = domain_overhead[PhysicalMemoryDomain::UnifiedMemory.index()];
                let over_d = domain_overhead[PhysicalMemoryDomain::DiscreteDevice.index()];
                let over_h = domain_overhead[PhysicalMemoryDomain::HostRam.index()];
                let mut total = over_u.component_max(over_d).component_max(over_h);
                let cats_u = &categories[PhysicalMemoryDomain::UnifiedMemory.index()];
                let cats_d = &categories[PhysicalMemoryDomain::DiscreteDevice.index()];
                let cats_h = &categories[PhysicalMemoryDomain::HostRam.index()];
                for ((&mu, &md), &mh) in cats_u.iter().zip(cats_d).zip(cats_h) {
                    total = total.saturating_add(mu.component_max(md).component_max(mh));
                }
                total
            }
        };

        (
            ResourceLedgerSnapshot {
                topology: self.topology,
                categories,
                domain_overhead,
                domains,
                effective_physical,
                unified_accel_committed_bytes,
                local_nvme_capacity_bytes,
            },
            retries,
        )
    }

    /// Formats a JSON diagnostic receipt using tri-state `FIFI_RESOURCE_AUDIT` override resolution
    /// (`env_override.unwrap_or(default_for_qualified_path)`).
    pub(crate) fn maybe_format_audit_receipt_with_env(
        &self,
        engine: &str,
        stage: &str,
        env_raw: Option<&str>,
    ) -> Result<Option<String>, EngError> {
        let env_override = parse_resource_audit_override(env_raw)?;
        if !resolve_qualified_switch(env_override, false) {
            return Ok(None);
        }
        Ok(Some(self.snapshot().audit_json(engine, stage)))
    }

    /// Emits a structured JSON receipt line to stderr for `FIFI_RESOURCE_AUDIT` resolving to `true`
    /// (`default_for_qualified_path = false` until qualified).
    pub(crate) fn maybe_emit_audit_receipt(&self, engine: &str, stage: &str) -> Option<String> {
        if !resource_audit_enabled() {
            return None;
        }
        let line = self.snapshot().audit_json(engine, stage);
        eprintln!("resource_audit: {line}");
        Some(line)
    }

    /// Derives and records [`ResourceCategory::GlobalKv`], [`ResourceCategory::SlidingWindowKv`],
    /// and [`ResourceCategory::RecurrentState`] entries from a checked [`StepStateLayout`].
    pub(crate) fn record_step_state_layout(
        &self,
        input: StepLayoutLedgerInput<'_>,
    ) -> Result<(), EngError> {
        let total_sessions = input
            .active_sessions
            .saturating_add(input.warm_idle_sessions);
        let active = input.active_sessions as u64;
        let idle = input.warm_idle_sessions as u64;
        let total = total_sessions as u64;
        let logical_rows = input.layout.rows();
        let populated = input.populated_rows.min(logical_rows);

        let mut global_logical_one = 0u64;
        let mut global_backed_one = 0u64;
        let mut global_occupied_one = 0u64;
        let mut swa_logical_one = 0u64;
        let mut swa_backed_one = 0u64;
        let mut swa_occupied_one = 0u64;

        for visit in input.layout.attention() {
            let k_pos = visit.k_format.plane_position_bytes(visit.row_shape)?;
            let v_pos = match visit.v_format {
                Some(vf) => vf.plane_position_bytes(visit.row_shape)?,
                None => 0,
            };
            let idx_logical = match visit.indexer {
                Some(idx) => idx.index_key_bytes(logical_rows)? as u64,
                None => 0,
            };
            let idx_occupied = match visit.indexer {
                Some(idx) => idx.index_key_bytes(populated)? as u64,
                None => 0,
            };
            let kv_pos = k_pos.saturating_add(v_pos);
            let backed = (visit.k_plane_bytes as u64)
                .saturating_add(visit.v_plane_bytes as u64)
                .saturating_add(visit.index_key_bytes as u64);
            let logical = (logical_rows as u64)
                .saturating_mul(kv_pos)
                .saturating_add(idx_logical)
                .max(backed);

            if visit.sliding.is_some() {
                let kept_rows = populated.min(visit.physical_rows) as u64;
                let occupied = kept_rows.saturating_mul(kv_pos).min(backed);
                swa_logical_one = swa_logical_one.saturating_add(logical);
                swa_backed_one = swa_backed_one.saturating_add(backed);
                swa_occupied_one = swa_occupied_one.saturating_add(occupied);
            } else {
                let occupied = (populated as u64)
                    .saturating_mul(kv_pos)
                    .saturating_add(idx_occupied)
                    .min(backed);
                global_logical_one = global_logical_one.saturating_add(logical);
                global_backed_one = global_backed_one.saturating_add(backed);
                global_occupied_one = global_occupied_one.saturating_add(occupied);
            }
        }

        let rec_exact_one = (input.layout.recurrent_exact_bytes() as u64)
            .saturating_add(input.layout.extra_fixed().bytes as u64)
            .saturating_add(input.layout.qsa_raw_rings_bytes() as u64);
        let rec_backed_one = (input.layout.recurrent_slab_bytes() as u64)
            .saturating_add(input.layout.extra_fixed().aligned_bytes as u64)
            .saturating_add(input.layout.qsa_raw_rings_bytes() as u64)
            .max(rec_exact_one);
        let rec_occ_active = if populated > 0 { rec_exact_one } else { 0 };

        let slot_dom = self.slot_domain(input.domain);
        let mut global_sidecar_one = 0u64;
        for visit in input.layout.attention() {
            if visit.sliding.is_none()
                && let Some(idx) = visit.indexer
            {
                global_sidecar_one =
                    global_sidecar_one.saturating_add(idx.index_key_bytes(populated)? as u64);
            }
        }
        self.with_cross_process_book_lock(|cp, book| {
            let _pub = self.publish_guard(book);
            self.set_category_locked(
                book,
                slot_dom,
                ResourceCategory::GlobalKv,
                ResourceMetrics {
                    logical_bytes: total.saturating_mul(global_logical_one),
                    backed_bytes: total.saturating_mul(global_backed_one),
                    occupied_bytes: active.saturating_mul(global_occupied_one),
                    live_bytes: active.saturating_mul(global_occupied_one),
                    peak_live_bytes: active.saturating_mul(global_occupied_one),
                    reclaimable_bytes: idle.saturating_mul(global_backed_one),
                    sidecar_bytes: active
                        .saturating_mul(global_sidecar_one)
                        .min(active.saturating_mul(global_occupied_one)),
                    ..ResourceMetrics::default()
                },
            );
            self.set_category_locked(
                book,
                slot_dom,
                ResourceCategory::SlidingWindowKv,
                ResourceMetrics {
                    logical_bytes: total.saturating_mul(swa_logical_one),
                    backed_bytes: total.saturating_mul(swa_backed_one),
                    occupied_bytes: active.saturating_mul(swa_occupied_one),
                    live_bytes: active.saturating_mul(swa_occupied_one),
                    peak_live_bytes: active.saturating_mul(swa_occupied_one),
                    reclaimable_bytes: idle.saturating_mul(swa_backed_one),
                    ..ResourceMetrics::default()
                },
            );
            self.set_category_locked(
                book,
                slot_dom,
                ResourceCategory::RecurrentState,
                ResourceMetrics {
                    logical_bytes: total.saturating_mul(rec_exact_one),
                    backed_bytes: total.saturating_mul(rec_backed_one),
                    occupied_bytes: active.saturating_mul(rec_occ_active),
                    live_bytes: active.saturating_mul(rec_occ_active),
                    peak_live_bytes: active.saturating_mul(rec_occ_active),
                    reclaimable_bytes: idle.saturating_mul(rec_backed_one),
                    ..ResourceMetrics::default()
                },
            );
            self.publish_cross_process_best_effort(cp, book);
        });
        Ok(())
    }

    /// Derives [`ResourceCategory::GlobalKv`] and [`ResourceCategory::ExpertWeights`] ledger
    /// entries from a [`ProgressiveKvArbitrator`] and its [`ProgressiveKvConfig`].
    pub(crate) fn record_progressive_kv_arbitrator(&self, input: ProgressiveKvLedgerInput<'_>) {
        let physical_tokens = input.arbitrator.physical_tokens();
        let populated = input.populated_tokens.min(physical_tokens);
        let logical_kv = input.config.kv_bytes_for(input.config.logical_max_tokens);
        let rung_kv = input.config.kv_bytes_for(physical_tokens);
        let backed_kv = input.backed_kv_bytes.unwrap_or(rung_kv);
        let fallback_occupied = if populated == 0 {
            input.config.fixed_kv_base_bytes
        } else {
            input.config.kv_bytes_for(populated)
        };
        let slot_dom = self.slot_domain(input.domain);
        self.with_cross_process_book_lock(|cp, book| {
            let _pub = self.publish_guard(book);
            let prev = match input.owner {
                Some(owner) => book
                    .owner_overlays
                    .get(&owner)
                    .map(|overlay| overlay[slot_dom.index()][ResourceCategory::GlobalKv.index()]),
                None => Some(
                    book.snapshot_overlays[slot_dom.index()][ResourceCategory::GlobalKv.index()],
                ),
            }
            .unwrap_or(ResourceMetrics::ZERO);
            let occupied_kv = input
                .occupied_kv_bytes
                .unwrap_or(fallback_occupied)
                .min(backed_kv);
            let reclaimable_kv = input
                .reclaimable_kv_bytes
                .unwrap_or(prev.reclaimable_bytes)
                .min(backed_kv);
            self.set_category_for_owner_locked(
                book,
                input.owner,
                slot_dom,
                ResourceCategory::GlobalKv,
                ResourceMetrics {
                    logical_bytes: max_u64(logical_kv, backed_kv),
                    backed_bytes: backed_kv,
                    occupied_bytes: occupied_kv,
                    // `occupied` is active payload; idle capacity is tracked as reclaimable
                    // backing rather than subtracted from active occupancy.
                    live_bytes: occupied_kv,
                    peak_live_bytes: max_u64(prev.peak_live_bytes, occupied_kv),
                    outstanding_credits: prev.outstanding_credits,
                    shared_bytes: prev.shared_bytes,
                    reclaimable_bytes: reclaimable_kv,
                    transient_peak_bytes: prev.transient_peak_bytes,
                    ..ResourceMetrics::default()
                },
            );

            if input.record_expert_weights {
                let alloc = input.arbitrator.current_allocation();
                let backed_experts = alloc.total_bytes();
                let logical_experts = max_u64(input.total_expert_logical_bytes, backed_experts);
                self.set_category_for_owner_locked(
                    book,
                    input.owner,
                    slot_dom,
                    ResourceCategory::ExpertWeights,
                    ResourceMetrics {
                        logical_bytes: logical_experts,
                        backed_bytes: backed_experts,
                        occupied_bytes: backed_experts,
                        live_bytes: alloc.whole_bytes,
                        peak_live_bytes: backed_experts,
                        reclaimable_bytes: alloc.cache_bytes,
                        ..ResourceMetrics::default()
                    },
                );
            }
            self.publish_cross_process_best_effort(cp, book);
        });
    }

    /// Derives [`ResourceCategory::GlobalKv`] and [`ResourceCategory::RecurrentState`] metrics from
    /// authoritative pooled KV backing, avoiding ceiling-as-physical billing and GPU CoW blow-ups.
    ///
    /// Reconciles cleanly with concurrent additive allocations (`CommittedAllocation`, `Quota`,
    /// and VMM physical/quarantined handles) on `(domain, GlobalKv)`. Thus pooled snapshot updates
    /// never clobber live additive commitments or cause double-subtraction on RAII drops.
    pub(crate) fn record_pooled_kv(&self, input: PooledKvLedgerInput<'_>) {
        self.record_pooled_kv_for_owner(None, input);
    }

    /// Owner-scoped variant of [`Self::record_pooled_kv`] allowing multiple steppers sharing one
    /// [`ResourceLedger`] to track independent pooled KV overlays without clobbering siblings.
    pub(crate) fn record_pooled_kv_for_owner(
        &self,
        owner: Option<ResourceOwnerId>,
        input: PooledKvLedgerInput<'_>,
    ) {
        let slot_dom = self.slot_domain(input.domain);
        self.with_cross_process_book_lock(|cp, book| {
            let _pub = self.publish_guard(book);
            self.write_pooled_kv_locked(book, owner, slot_dom, input, None);
            self.publish_cross_process_best_effort(cp, book);
        });
    }

    /// Publishes expert `ExpertWeights`/`StagingBuffers` and pooled KV `GlobalKv`/`RecurrentState`
    /// in ONE ledger transaction under the shared progressive arbitrator. The KV summary remains
    /// authoritative for physical backing, liveness, and shared-block metrics. The arbitrator
    /// contributes only the logical KV ceiling and the model's total logical expert bytes.
    pub(crate) fn record_coordinated_expert_kv(&self, input: CoordinatedExpertKvLedgerInput<'_>) {
        let slot_dom = self.slot_domain(input.pooled_kv.domain);
        let budget = CoordinatedPooledKvBudget {
            logical_kv_bytes: input.config.kv_bytes_for(input.config.logical_max_tokens),
        };
        self.with_cross_process_book_lock(|cp, book| {
            let _pub = self.publish_guard(book);
            self.write_pooled_kv_locked(book, input.owner, slot_dom, input.pooled_kv, Some(budget));
            if let Some(mut expert) = input.expert {
                expert.logical_expert_bytes = max_u64(
                    expert.logical_expert_bytes,
                    input.arbitrator.total_expert_logical_bytes(),
                );
                self.write_expert_residency_locked(book, input.expert_owner, expert);
            }
            self.publish_cross_process_best_effort(cp, book);
        });
    }

    #[allow(clippy::too_many_lines)]
    fn write_pooled_kv_locked(
        &self,
        book: &mut ReservationBook,
        owner: Option<ResourceOwnerId>,
        slot_dom: PhysicalMemoryDomain,
        input: PooledKvLedgerInput<'_>,
        coordinator: Option<CoordinatedPooledKvBudget>,
    ) -> u64 {
        let d = slot_dom.index();
        let c = ResourceCategory::GlobalKv.index();
        let prev = match owner {
            Some(owner_id) => book.owner_overlays.get(&owner_id).map(|m| m[d][c]),
            None => Some(book.snapshot_overlays[d][c]),
        }
        .unwrap_or(ResourceMetrics::ZERO);
        let budget_logical = coordinator.map_or(0, |b| b.logical_kv_bytes);
        let fixed = match input.summary {
            PooledKvBackingSummary::LinearPerPart {
                fixed_bytes_per_part,
                bytes_per_cell,
            } => {
                if bytes_per_cell == 0 {
                    self.set_category_for_owner_locked(
                        book,
                        owner,
                        slot_dom,
                        ResourceCategory::GlobalKv,
                        ResourceMetrics::default(),
                    );
                } else {
                    let backed = input.backed_linear_kv_bytes;
                    let logical = input.logical_kv_bytes.max(backed).max(budget_logical);
                    let occupied = input
                        .active_occupied_tokens
                        .saturating_mul(bytes_per_cell)
                        .min(backed);
                    let reclaimable = input.warm_idle_kv_bytes.min(backed);
                    let credits =
                        (input.pending_credit_cells as u64).saturating_mul(bytes_per_cell);
                    let transient_peak_bytes = if coordinator.is_some() {
                        input.transient_resize_bytes.max(prev.transient_peak_bytes)
                    } else {
                        input.transient_resize_bytes
                    };
                    self.set_category_for_owner_locked(
                        book,
                        owner,
                        slot_dom,
                        ResourceCategory::GlobalKv,
                        ResourceMetrics {
                            logical_bytes: logical,
                            backed_bytes: backed,
                            occupied_bytes: occupied,
                            live_bytes: occupied,
                            peak_live_bytes: occupied,
                            outstanding_credits: credits,
                            reclaimable_bytes: reclaimable,
                            transient_peak_bytes,
                            shared_bytes: if coordinator.is_some() {
                                prev.shared_bytes
                            } else {
                                0
                            },
                            ..ResourceMetrics::default()
                        },
                    );
                }
                fixed_bytes_per_part
            }
            PooledKvBackingSummary::PagedCowPool {
                fixed_bytes_per_part,
                bytes_per_block,
                block_tokens,
                slab_backed_bytes,
                usable_blocks,
                in_use_blocks,
                shared_blocks,
                logical_ref_blocks,
                evictable_blocks,
                pending_unpin_blocks: _,
                reserved_private_blocks: _,
                transient_cow_blocks: _,
                active_owner_blocks: _,
                dormant_owner_blocks: _,
                owner_live_blocks,
                cache_only_blocks: _,
            } => {
                let bpb = bytes_per_block;
                let bt = block_tokens.max(1) as u64;
                let logical_from_ceil = (input.logical_ceiling_cells as u64)
                    .div_ceil(bt)
                    .saturating_mul(bpb);
                let logical_from_refs = (logical_ref_blocks as u64).saturating_mul(bpb);
                let backed = slab_backed_bytes;
                let logical = logical_from_ceil
                    .max(logical_from_refs)
                    .max(backed)
                    .max(budget_logical);
                let occupied = (in_use_blocks as u64).saturating_mul(bpb).min(backed);
                let shared = (shared_blocks as u64).saturating_mul(bpb).min(occupied);
                let reclaimable = (evictable_blocks as u64).saturating_mul(bpb).min(occupied);
                // Prefer the verified owner-pin liveness figure; while owner pins are
                // unverified, fall back to only the cache-exclusive exclusion.
                let live = owner_live_blocks
                    .map(|blocks| (blocks as u64).saturating_mul(bpb).min(occupied))
                    .unwrap_or_else(|| occupied.saturating_sub(reclaimable));
                let free_in_slab = usable_blocks
                    .saturating_sub(in_use_blocks)
                    .saturating_add(evictable_blocks);
                let pending_blocks = input.pending_credit_cells.div_ceil(block_tokens.max(1));
                let unbacked_credits =
                    (pending_blocks.saturating_sub(free_in_slab) as u64).saturating_mul(bpb);
                let transient_peak_bytes = if coordinator.is_some() {
                    prev.transient_peak_bytes
                } else {
                    0
                };
                self.set_category_for_owner_locked(
                    book,
                    owner,
                    slot_dom,
                    ResourceCategory::GlobalKv,
                    ResourceMetrics {
                        logical_bytes: logical,
                        backed_bytes: backed,
                        occupied_bytes: occupied,
                        live_bytes: live,
                        peak_live_bytes: occupied,
                        outstanding_credits: unbacked_credits,
                        shared_bytes: shared,
                        reclaimable_bytes: reclaimable,
                        transient_peak_bytes,
                        ..ResourceMetrics::default()
                    },
                );
                fixed_bytes_per_part
            }
        };
        if fixed > 0 {
            let backed_rec = (input.total_parts as u64).saturating_mul(fixed);
            let reclaim_rec = (input.reclaimable_parts as u64)
                .saturating_mul(fixed)
                .min(backed_rec);
            let live_rec = backed_rec.saturating_sub(reclaim_rec);
            let logical_rec = (input.logical_parts_ceiling.max(input.total_parts) as u64)
                .saturating_mul(fixed)
                .max(backed_rec);
            self.set_category_for_owner_locked(
                book,
                owner,
                slot_dom,
                ResourceCategory::RecurrentState,
                ResourceMetrics {
                    logical_bytes: logical_rec,
                    backed_bytes: backed_rec,
                    occupied_bytes: live_rec,
                    live_bytes: live_rec,
                    peak_live_bytes: live_rec,
                    reclaimable_bytes: reclaim_rec,
                    ..ResourceMetrics::default()
                },
            );
        }
        fixed
    }

    /// Publishes non-physical-slab occupancy, CoW sharing, sidecar/padding, reclaimability, and
    /// logical ceiling telemetry for VMM-backed pooled KV consumers (`GpuKvBlockPool` /
    /// `StepProgressiveKvCoordinator`) whose physical `backed_bytes`, `reserved_va_bytes`,
    /// `quarantined_bytes`, and `outstanding_credits` are already tracked via [`ResourceLedgerVmmHooks`].
    pub(crate) fn record_pooled_kv_vmm_telemetry(&self, input: PooledKvVmmTelemetryInput) {
        let slot_dom = self.slot_domain(input.domain);
        self.with_cross_process_book_lock(|cp, book| {
            let _pub = self.publish_guard(book);
            let additive =
                book.additive_slots[slot_dom.index()][ResourceCategory::GlobalKv.index()];
            let healthy_backed = additive
                .backed_bytes
                .saturating_sub(additive.quarantined_bytes);
            let d = slot_dom.index();
            let c = ResourceCategory::GlobalKv.index();
            let mut other_occ = 0u64;
            let mut other_reclaim = 0u64;
            let mut other_live = 0u64;
            if input.owner.is_some() {
                other_occ = other_occ.saturating_add(book.snapshot_overlays[d][c].occupied_bytes);
                other_reclaim =
                    other_reclaim.saturating_add(book.snapshot_overlays[d][c].reclaimable_bytes);
                other_live = other_live.saturating_add(book.snapshot_overlays[d][c].live_bytes);
            }
            for (&ow, mat) in &book.owner_overlays {
                if input.owner == Some(ow) {
                    continue;
                }
                other_occ = other_occ.saturating_add(mat[d][c].occupied_bytes);
                other_reclaim = other_reclaim.saturating_add(mat[d][c].reclaimable_bytes);
                other_live = other_live.saturating_add(mat[d][c].live_bytes);
            }
            let occupied = input.occupied_bytes.min(
                healthy_backed
                    .saturating_sub(additive.occupied_bytes)
                    .saturating_sub(other_occ),
            );
            let sidecar = input.sidecar_bytes.min(occupied);
            let reclaimable = input.reclaimable_bytes.min(
                healthy_backed
                    .saturating_sub(additive.reclaimable_bytes)
                    .saturating_sub(other_reclaim),
            );
            let live = input
                .live_bytes
                .unwrap_or_else(|| occupied.saturating_sub(reclaimable))
                .min(occupied)
                .min(
                    healthy_backed
                        .saturating_sub(additive.live_bytes)
                        .saturating_sub(other_live),
                );
            let shared = input.shared_bytes.min(occupied);
            let owner_logical = input
                .owner
                .and_then(|ow| book.owners.get(&ow))
                .map_or(additive.logical_bytes, |st| st.logical_bytes);
            let logical_overlay = input.logical_ceiling_bytes.saturating_sub(owner_logical);

            self.set_category_for_owner_locked(
                book,
                input.owner,
                slot_dom,
                ResourceCategory::GlobalKv,
                ResourceMetrics {
                    logical_bytes: logical_overlay,
                    occupied_bytes: occupied,
                    live_bytes: live,
                    peak_live_bytes: occupied,
                    shared_bytes: shared,
                    reclaimable_bytes: reclaimable,
                    transient_peak_bytes: input.transient_peak_bytes,
                    sidecar_bytes: sidecar,
                    padding_bytes: input.padding_bytes,
                    ..ResourceMetrics::default()
                },
            );
            if input.recurrent_backed_bytes > 0 || input.recurrent_logical_bytes > 0 {
                let rec_reclaim = input
                    .recurrent_reclaimable_bytes
                    .min(input.recurrent_backed_bytes);
                let rec_live = input.recurrent_backed_bytes.saturating_sub(rec_reclaim);
                self.set_category_for_owner_locked(
                    book,
                    input.owner,
                    slot_dom,
                    ResourceCategory::RecurrentState,
                    ResourceMetrics {
                        logical_bytes: input
                            .recurrent_logical_bytes
                            .max(input.recurrent_backed_bytes),
                        backed_bytes: input.recurrent_backed_bytes,
                        occupied_bytes: rec_live,
                        live_bytes: rec_live,
                        peak_live_bytes: rec_live,
                        reclaimable_bytes: rec_reclaim,
                        ..ResourceMetrics::default()
                    },
                );
            }
            self.publish_cross_process_best_effort(cp, book);
        });
    }

    /// Derives [`ResourceCategory::GlobalKv`] metrics from a shared [`CellPool`].
    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "legacy CellPool test helper retained beside record_pooled_kv"
        )
    )]
    pub(crate) fn record_cell_pool(&self, input: CellPoolLedgerInput<'_>) {
        let total_cells = input.pool.total();
        let used_cells = input.pool.used();
        let active_cells = used_cells.saturating_sub(input.warm_idle_cells);
        let idle_cells = used_cells.min(input.warm_idle_cells);
        let logical_cells = input.logical_ceiling_cells.max(total_cells);

        let bpc = input.bytes_per_cell;
        let logical_bytes = (logical_cells as u64).saturating_mul(bpc);
        let backed_bytes = (total_cells as u64).saturating_mul(bpc);
        let occupied_bytes = (active_cells as u64).saturating_mul(bpc);
        let reclaimable_bytes = (idle_cells as u64).saturating_mul(bpc);
        let outstanding_credits = (input.outstanding_credit_cells as u64).saturating_mul(bpc);
        let transient_peak_bytes = (input.transient_resize_cells as u64).saturating_mul(bpc);

        let slot_dom = self.slot_domain(input.domain);
        self.with_cross_process_book_lock(|cp, book| {
            self.set_category_locked(
                book,
                slot_dom,
                ResourceCategory::GlobalKv,
                ResourceMetrics {
                    logical_bytes,
                    backed_bytes,
                    occupied_bytes,
                    live_bytes: occupied_bytes,
                    peak_live_bytes: occupied_bytes,
                    outstanding_credits,
                    reclaimable_bytes,
                    transient_peak_bytes,
                    ..ResourceMetrics::default()
                },
            );
            self.publish_cross_process_best_effort(cp, book);
        });
    }

    /// Derives [`ResourceCategory::GlobalKv`] CoW block sharing, physical backing, and idle leaf
    /// reclaimability from a Honeycomb [`PagedBlockPool`] and optional [`PrefixBlockCache`].
    #[allow(
        dead_code,
        reason = "shared PagedBlockPool ledger adapter wired from paged pool callers"
    )]
    pub(crate) fn record_paged_block_pool(&self, input: PagedPoolLedgerInput<'_>) {
        let bpb = input.bytes_per_block;
        let usable = input.pool.usable_blocks() as u64;
        let mut logical_refs = 0u64;
        let mut in_use_blocks = 0u64;
        let mut shared_blocks = 0u64;

        for blk in 1..input.pool.total_blocks() {
            let rc = input.pool.refcount(blk as u32).unwrap_or(0);
            if rc > 0 {
                in_use_blocks += 1;
                logical_refs = logical_refs.saturating_add(u64::from(rc));
                if rc >= 2 {
                    shared_blocks += 1;
                }
            }
        }

        let evictable_blocks = input
            .prefix_cache
            .map_or(0, |cache| cache.evictable_blocks(input.pool) as u64);
        let backed_bytes = usable.saturating_mul(bpb);
        let occupied_bytes = in_use_blocks.saturating_mul(bpb);
        let logical_bytes = max_u64(logical_refs.saturating_mul(bpb), backed_bytes);
        let active_bytes = in_use_blocks
            .saturating_sub(evictable_blocks)
            .saturating_mul(bpb);

        let slot_dom = self.slot_domain(input.domain);
        self.with_cross_process_book_lock(|cp, book| {
            self.set_category_locked(
                book,
                slot_dom,
                ResourceCategory::GlobalKv,
                ResourceMetrics {
                    logical_bytes,
                    backed_bytes,
                    occupied_bytes,
                    live_bytes: active_bytes,
                    peak_live_bytes: occupied_bytes,
                    outstanding_credits: (input.outstanding_credit_blocks as u64)
                        .saturating_mul(bpb),
                    shared_bytes: shared_blocks.saturating_mul(bpb),
                    reclaimable_bytes: evictable_blocks.saturating_mul(bpb),
                    ..ResourceMetrics::default()
                },
            );
            self.publish_cross_process_best_effort(cp, book);
        });
    }

    /// Constructs a unified-memory [`ResourceLedger`] directly from Apple Silicon [`MacMemory`]
    /// without double-counting shared RAM across host and Metal working-set views.
    #[cfg(any(test, target_os = "macos"))]
    pub(crate) fn from_mac_memory(input: MacUnifiedLedgerInput) -> Result<Self, EngError> {
        let budget = input.mac.budget();
        let ledger = Self::unified(input.mac.physical_bytes, Some(budget));
        let dom = PhysicalMemoryDomain::UnifiedMemory;
        let dense = input.dense_weight_bytes;
        let workspace = input.workspace_bytes;
        let kv = input.kv_backed_bytes;
        let occupied = input.kv_occupied_bytes.min(kv);
        let (logical, experts) = input.experts.map_or((0, 0), |exp| {
            (
                exp.total_bytes,
                if input.streaming_experts {
                    exp.stage_bytes
                } else {
                    exp.total_bytes
                },
            )
        });
        let backed = [dense, experts, kv, workspace]
            .into_iter()
            .try_fold(0u64, u64::checked_add)
            .ok_or_else(|| EngError::MemoryPlan("unified startup backing overflow".into()))?;
        let external = input.available_bytes.map_or(0, |avail| {
            input
                .mac
                .physical_bytes
                .saturating_sub(avail)
                .saturating_sub(backed)
        });
        ledger.set_domain_overhead(
            dom,
            input.mac.physical_bytes.saturating_sub(budget),
            external,
        );
        ledger.apply_startup_cross_process_config(Some("unified".into()), true)?;
        // The backend has already materialized these buffers. Check the whole
        // startup footprint and publish it under the same peer lock before serving.
        ledger.with_cross_process_book_lock(|cp, book| {
            if !matches!(cp, CrossProcessLock::Detached) {
                let free = ledger.domain_headroom_with_cp_locked(
                    cp,
                    book,
                    PhysicalMemoryDomain::DiscreteDevice,
                )?;
                if backed > free {
                    return Err(EngError::MemoryPlan(format!(
                        "unified startup needs {backed} bytes, {free} available"
                    )));
                }
                // Accelerator ceiling view, not a second physical allocation.
                ledger.unified_accel_backed.store(backed, Ordering::Relaxed);
            }
            for (category, logical_bytes, backed_bytes, live_bytes) in [
                (ResourceCategory::DenseWeights, dense, dense, dense),
                (ResourceCategory::ExpertWeights, logical, experts, experts),
                (
                    ResourceCategory::GlobalKv,
                    input.kv_logical_bytes.max(kv),
                    kv,
                    occupied,
                ),
                (
                    ResourceCategory::ExecutionWorkspace,
                    workspace,
                    workspace,
                    workspace,
                ),
            ] {
                ledger.set_category_locked(
                    book,
                    dom,
                    category,
                    ResourceMetrics {
                        logical_bytes,
                        backed_bytes,
                        occupied_bytes: live_bytes,
                        live_bytes,
                        ..ResourceMetrics::default()
                    },
                );
            }
            ledger.publish_cross_process_locked(cp, book)
        })?;
        Ok(ledger)
    }

    /// Builds a unified-memory [`ResourceLedger`] from [`crate::family::mem::mac_memory`] without
    /// double-counting shared RAM across host and Metal working-set views.
    ///
    /// Uses `metal_bytes_override` for a caller (such as a `native-metal` runner built without
    /// `native-mlx`) that already queried Metal's recommended working set. Falls back to
    /// [`Self::host_arc`] on `mac_memory()` returning `None`. Coordination failures propagate.
    #[cfg(all(
        target_os = "macos",
        target_arch = "aarch64",
        any(feature = "native-metal", feature = "native-mlx")
    ))]
    pub(crate) fn from_current_mac(
        metal_bytes_override: Option<u64>,
        dense_weight_bytes: u64,
        experts: Option<ExpertBytes>,
        streaming_experts: bool,
        kv_backed_bytes: u64,
        workspace_bytes: u64,
    ) -> Result<Arc<Self>, EngError> {
        Self::from_mac_option(
            crate::family::mem::mac_memory(),
            metal_bytes_override,
            dense_weight_bytes,
            experts,
            streaming_experts,
            kv_backed_bytes,
            workspace_bytes,
        )
    }

    /// Builds a unified-memory [`ResourceLedger`] from a
    /// `(dense_bytes, total_weight_bytes, stage_bytes)` split for routed experts streaming
    /// from disk.
    #[cfg(all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64"))]
    pub(crate) fn from_current_mac_split(
        dense_bytes: u64,
        total_weight_bytes: u64,
        cached_expert_bytes: u64,
        streaming: bool,
    ) -> Result<Arc<Self>, EngError> {
        let experts = streaming.then(|| ExpertBytes {
            total_bytes: total_weight_bytes.saturating_sub(dense_bytes),
            stage_bytes: cached_expert_bytes,
        });
        Self::from_current_mac(None, dense_bytes, experts, streaming, 0, 0)
    }

    #[cfg(any(
        test,
        all(
            target_os = "macos",
            target_arch = "aarch64",
            any(feature = "native-metal", feature = "native-mlx")
        )
    ))]
    fn from_mac_option(
        memory: Option<MacMemory>,
        metal_bytes_override: Option<u64>,
        dense_weight_bytes: u64,
        experts: Option<ExpertBytes>,
        streaming_experts: bool,
        kv_backed_bytes: u64,
        workspace_bytes: u64,
    ) -> Result<Arc<Self>, EngError> {
        let Some(mut mac) = memory else {
            if HostLedger::env_override() != Some(false)
                && (HostLedger::enabled() || HostLedger::worker_grant_raw()?.is_some())
            {
                return Err(EngError::MemoryPlan(
                    "missing unified startup memory facts".into(),
                ));
            }
            return Ok(Self::host_arc());
        };
        if let Some(bytes) = metal_bytes_override.filter(|&b| b > 0) {
            mac.metal_bytes = Some(bytes);
        }
        Self::from_mac_memory(MacUnifiedLedgerInput {
            mac,
            dense_weight_bytes,
            experts,
            streaming_experts,
            kv_logical_bytes: kv_backed_bytes,
            kv_backed_bytes,
            kv_occupied_bytes: kv_backed_bytes,
            workspace_bytes,
            available_bytes: None,
        })
        .map(Arc::new)
    }

    /// Constructs a discrete-GPU [`ResourceLedger`] from a startup [`TierReceipt`].
    #[allow(
        dead_code,
        reason = "CUDA tier receipt adapter exercised in test suites and CUDA tier planners"
    )]
    pub(crate) fn from_tier_receipt(
        receipt: &TierReceipt,
        host_capacity_bytes: u64,
        device_static_reserve_bytes: u64,
        host_static_reserve_bytes: u64,
    ) -> Self {
        let ledger = Self::discrete(receipt.card_total, host_capacity_bytes);
        let dev = PhysicalMemoryDomain::DiscreteDevice;
        let host = PhysicalMemoryDomain::HostRam;

        ledger.set_category(
            dev,
            ResourceCategory::DenseWeights,
            ResourceMetrics {
                logical_bytes: receipt.dense_bytes,
                backed_bytes: receipt.dense_bytes,
                occupied_bytes: receipt.dense_bytes,
                live_bytes: receipt.dense_bytes,
                peak_live_bytes: receipt.dense_bytes,
                ..ResourceMetrics::default()
            },
        );

        let expert_logical = receipt.bytes_on_card.saturating_add(receipt.bytes_streamed);
        if expert_logical > 0 {
            ledger.set_category(
                dev,
                ResourceCategory::ExpertWeights,
                ResourceMetrics {
                    logical_bytes: expert_logical,
                    backed_bytes: receipt.bytes_on_card,
                    occupied_bytes: receipt.bytes_on_card,
                    live_bytes: receipt.bytes_on_card,
                    peak_live_bytes: receipt.bytes_on_card,
                    ..ResourceMetrics::default()
                },
            );
        }

        let kv_backed = receipt.cache.map_or(0, |c| c.bytes);
        if kv_backed > 0 {
            ledger.set_category(
                dev,
                ResourceCategory::GlobalKv,
                ResourceMetrics {
                    logical_bytes: kv_backed,
                    backed_bytes: kv_backed,
                    occupied_bytes: 0,
                    ..ResourceMetrics::default()
                },
            );
        }

        if receipt.bytes_pinned > 0 {
            ledger.set_category(
                host,
                ResourceCategory::StagingBuffers,
                ResourceMetrics {
                    logical_bytes: receipt.bytes_pinned,
                    backed_bytes: receipt.bytes_pinned,
                    occupied_bytes: receipt.bytes_pinned,
                    pinned_bytes: receipt.bytes_pinned,
                    ..ResourceMetrics::default()
                },
            );
        }

        let own_card = receipt
            .dense_bytes
            .saturating_add(receipt.bytes_on_card)
            .saturating_add(kv_backed);
        let card_external = receipt.card_used().saturating_sub(own_card);
        ledger.set_domain_overhead(dev, device_static_reserve_bytes, card_external);
        ledger.set_domain_overhead(host, host_static_reserve_bytes, 0);
        ledger
    }

    /// Constructs an authoritative [`ResourceLedger`] from live [`ProductionLedgerTopology`]
    /// inputs. Keeps physical topology, static capacity, dynamic availability, working-set policy
    /// ceiling, and outstanding commitments strictly distinct across discrete and unified hosts.
    pub(crate) fn from_production_topology(input: ProductionLedgerTopology<'_>) -> Self {
        match input {
            ProductionLedgerTopology::Discrete {
                facts,
                device_capacity_bytes,
                device_free_bytes,
                device_static_reserve_bytes,
            } => {
                let rss = facts.process_resident();
                let others_promised = facts.others_promised();
                let ledger = Self::discrete(device_capacity_bytes, facts.total());
                let host_headroom = facts.payload_spare_unreserved();
                let host_budget = facts.budget();
                let host_external_base = facts
                    .total()
                    .saturating_sub(host_budget)
                    .saturating_sub(rss);
                // The host domain keeps the same payload headroom the loader reads: under a
                // binding cgroup that is the cgroup room less the host margin (including
                // reclaimable file cache), not the host OS floor deducted a second time.
                let (host_static_reserve, host_external) = if host_budget >= host_headroom {
                    (host_budget - host_headroom, host_external_base)
                } else {
                    let credit = (host_headroom - host_budget).min(host_external_base);
                    (0, host_external_base - credit)
                };
                {
                    let mut book = ledger.lock_book();
                    let _pub = ledger.publish_guard(&book);
                    ledger.set_domain_overhead_locked(
                        &book,
                        PhysicalMemoryDomain::HostRam,
                        host_static_reserve,
                        host_external,
                    );
                    ledger.record_host_ledger_promises_locked(&book, others_promised);
                    ledger.apply_discrete_device_snapshot_locked(
                        &mut book,
                        device_capacity_bytes,
                        device_free_bytes,
                        device_static_reserve_bytes,
                    );
                    book.snapshot_unattributed_external[PhysicalMemoryDomain::HostRam.index()] =
                        host_external;
                    book.snapshot_unattributed_rss[PhysicalMemoryDomain::HostRam.index()] = rss;
                    if rss > 0 {
                        ledger.set_category_locked(
                            &mut book,
                            PhysicalMemoryDomain::HostRam,
                            ResourceCategory::ExecutionWorkspace,
                            ResourceMetrics {
                                logical_bytes: rss,
                                backed_bytes: rss,
                                occupied_bytes: rss,
                                live_bytes: rss,
                                peak_live_bytes: rss,
                                ..ResourceMetrics::default()
                            },
                        );
                    }
                }
                ledger
            }
            ProductionLedgerTopology::Unified {
                facts,
                dynamic_available_bytes,
                working_set_ceiling_bytes,
                accelerator_static_reserve_bytes,
            } => {
                let rss = facts.process_resident();
                let others_promised = facts.others_promised();
                let static_reserve = facts.os_floor().max(accelerator_static_reserve_bytes);
                let host_policy_cap = facts.total().saturating_sub(static_reserve);
                let effective_working_set = working_set_ceiling_bytes
                    .map(|ceiling| ceiling.min(host_policy_cap))
                    .unwrap_or(host_policy_cap);
                let ledger = Self::unified(facts.total(), Some(effective_working_set));
                let avail = dynamic_available_bytes
                    .unwrap_or_else(|| facts.budget())
                    .min(facts.total());
                let external = facts.total().saturating_sub(avail).saturating_sub(rss);
                {
                    let mut book = ledger.lock_book();
                    let _pub = ledger.publish_guard(&book);
                    ledger.set_domain_overhead_locked(
                        &book,
                        PhysicalMemoryDomain::UnifiedMemory,
                        static_reserve,
                        external,
                    );
                    ledger.record_host_ledger_promises_locked(&book, others_promised);
                    book.snapshot_unattributed_external
                        [PhysicalMemoryDomain::UnifiedMemory.index()] = external;
                    book.snapshot_unattributed_rss[PhysicalMemoryDomain::UnifiedMemory.index()] =
                        rss;
                    if rss > 0 {
                        ledger.set_category_locked(
                            &mut book,
                            PhysicalMemoryDomain::UnifiedMemory,
                            ResourceCategory::ExecutionWorkspace,
                            ResourceMetrics {
                                logical_bytes: rss,
                                backed_bytes: rss,
                                occupied_bytes: rss,
                                live_bytes: rss,
                                peak_live_bytes: rss,
                                ..ResourceMetrics::default()
                            },
                        );
                    }
                }
                ledger
            }
        }
    }

    /// Constructs an authoritative [`ResourceLedger`] from live host/device facts without duplicating
    /// host memory authorities (`Unified` for integrated-memory systems, `Discrete` otherwise).
    pub(crate) fn from_host_facts(
        facts: &HostFacts,
        device_total_bytes: u64,
        device_free_bytes: u64,
        device_static_reserve_bytes: u64,
    ) -> Self {
        if matches!(facts.provenance(), Provenance::Unified) {
            return Self::from_production_topology(ProductionLedgerTopology::Unified {
                facts,
                dynamic_available_bytes: None,
                working_set_ceiling_bytes: (device_total_bytes > 0).then_some(device_total_bytes),
                accelerator_static_reserve_bytes: device_static_reserve_bytes,
            });
        }
        Self::from_production_topology(ProductionLedgerTopology::Discrete {
            facts,
            device_capacity_bytes: device_total_bytes,
            device_free_bytes,
            device_static_reserve_bytes,
        })
    }

    fn apply_discrete_device_snapshot_locked(
        &self,
        book: &mut ReservationBook,
        device_total_bytes: u64,
        device_free_bytes: u64,
        device_static_reserve_bytes: u64,
    ) {
        if device_total_bytes == 0 {
            return;
        }
        let dev_used = device_total_bytes.saturating_sub(device_free_bytes);
        let dev_external = dev_used.saturating_sub(device_static_reserve_bytes);
        self.set_domain_overhead_locked(
            book,
            PhysicalMemoryDomain::DiscreteDevice,
            device_static_reserve_bytes,
            dev_external,
        );
        book.snapshot_unattributed_external[PhysicalMemoryDomain::DiscreteDevice.index()] =
            dev_external;
    }

    fn apply_discrete_device_snapshot(
        &self,
        device_total_bytes: u64,
        device_free_bytes: u64,
        device_static_reserve_bytes: u64,
    ) {
        let mut book = self.lock_book();
        self.apply_discrete_device_snapshot_locked(
            &mut book,
            device_total_bytes,
            device_free_bytes,
            device_static_reserve_bytes,
        );
    }

    /// Creates a discrete device + host DRAM ledger initialized with the measured device reserve
    /// and pre-existing external device usage (`device_total - device_free - static_reserve`).
    pub(crate) fn discrete_with_device_snapshot(
        device_total_bytes: u64,
        device_free_bytes: u64,
        device_static_reserve_bytes: u64,
        host_capacity_bytes: u64,
    ) -> Self {
        let ledger = Self::discrete(device_total_bytes, host_capacity_bytes);
        ledger.apply_discrete_device_snapshot(
            device_total_bytes,
            device_free_bytes,
            device_static_reserve_bytes,
        );
        ledger
    }

    fn fail_closed_startup_ledger(device_total_bytes: u64) -> Self {
        let blocked = Self::discrete(device_total_bytes, 0);
        {
            let book = blocked.lock_book();
            for dom in PhysicalMemoryDomain::ALL {
                blocked.set_domain_overhead_locked(&book, dom, u64::MAX / 2, 0);
            }
        }
        blocked
    }

    fn apply_startup_cross_process_config(
        &self,
        passed_device_key: Option<String>,
        has_device: bool,
    ) -> Result<(), EngError> {
        if HostLedger::env_override() == Some(false) {
            return Ok(());
        }
        if let Some(grant) = HostLedger::worker_grant_from_env()? {
            let dir = grant.directory.clone();
            let dev_key = passed_device_key.or_else(|| {
                if has_device {
                    grant.device_key.clone()
                } else {
                    None
                }
            });
            return self.attach_host_ledger(dir, dev_key, Some(grant));
        }
        if HostLedger::enabled() {
            return self.attach_host_ledger(
                HostLedger::shared_directory(),
                passed_device_key,
                None,
            );
        }
        Ok(())
    }

    /// Fail-closed variant of [`Self::from_current_host`] returning `Err` on malformed
    /// `FIFI_HOST_LEDGER_WORKER_GRANT` or failed `HostLedger` cross-process attachment.
    pub(crate) fn try_from_current_host_with_device_key(
        device_total_bytes: u64,
        device_free_bytes: u64,
        device_static_reserve_bytes: u64,
        device_key: Option<String>,
    ) -> Result<Self, EngError> {
        let ledger = match HostFacts::read("resource_ledger", "resource_ledger") {
            Err(_) => Self::discrete_with_device_snapshot(
                device_total_bytes,
                device_free_bytes,
                device_static_reserve_bytes,
                0,
            ),
            Ok(facts) => {
                if matches!(facts.provenance(), Provenance::Unified)
                    || super::unified::is_integrated_uma_host()
                {
                    #[cfg(target_os = "macos")]
                    let (dynamic_available_bytes, detected_working_set) = {
                        let avail = super::unified::available_memory_bytes();
                        let mac_ws = super::unified::mac_memory().and_then(|mac| {
                            match (mac.metal_bytes, mac.ceiling_bytes) {
                                (Some(m), Some(c)) => Some(m.min(c)),
                                (Some(m), None) => Some(m),
                                (None, Some(c)) => Some(c),
                                (None, None) => None,
                            }
                        });
                        (avail, mac_ws)
                    };
                    #[cfg(not(target_os = "macos"))]
                    let (dynamic_available_bytes, detected_working_set): (
                        Option<u64>,
                        Option<u64>,
                    ) = (None, None);
                    let working_set_ceiling_bytes = if device_total_bytes > 0 {
                        Some(device_total_bytes)
                    } else {
                        detected_working_set
                    };
                    Self::from_production_topology(ProductionLedgerTopology::Unified {
                        facts: &facts,
                        dynamic_available_bytes,
                        working_set_ceiling_bytes,
                        accelerator_static_reserve_bytes: device_static_reserve_bytes,
                    })
                } else {
                    Self::from_production_topology(ProductionLedgerTopology::Discrete {
                        facts: &facts,
                        device_capacity_bytes: device_total_bytes,
                        device_free_bytes,
                        device_static_reserve_bytes,
                    })
                }
            }
        };
        let eff_key = if ledger.topology().is_unified() {
            Some(device_key.unwrap_or_else(|| "unified".to_owned()))
        } else {
            device_key
        };
        ledger.apply_startup_cross_process_config(eff_key, device_total_bytes > 0)?;
        Ok(ledger)
    }

    /// Authoritative startup constructor reading [`HostFacts`] once cleanly. Resolves either
    /// unified (Apple Silicon Metal/MLX or Tegra/Jetson UMA) or discrete topology for the current
    /// host without duplicating host capacity. Fails closed to zero headroom on an explicit worker
    /// grant or active cross-process `HostLedger` failing validation/attachment.
    pub(crate) fn from_current_host(
        device_total_bytes: u64,
        device_free_bytes: u64,
        device_static_reserve_bytes: u64,
    ) -> Self {
        match Self::try_from_current_host_with_device_key(
            device_total_bytes,
            device_free_bytes,
            device_static_reserve_bytes,
            None,
        ) {
            Ok(ledger) => ledger,
            Err(err) => {
                eprintln!(
                    "resource_ledger: fail-closed startup cross-process host ledger error: {}",
                    err.describe()
                );
                Self::fail_closed_startup_ledger(device_total_bytes)
            }
        }
    }

    /// Constructs a fresh, unshared host [`ResourceLedger`] from [`Self::from_current_host`].
    pub(crate) fn host_arc() -> Arc<Self> {
        Arc::new(Self::from_current_host(0, 0, 0))
    }

    /// Returns a process-wide shared `Arc<ResourceLedger>` keyed by canonical `device_key`,
    /// or inserts one built by `build()` with no live reference existing for that physical device.
    /// Returns `(ledger, is_new_shared)` where `is_new_shared` is `true` only for the creator.
    #[cfg_attr(
        not(feature = "native-cuda"),
        allow(
            dead_code,
            reason = "called by native CUDA DeviceStepper construction and tests"
        )
    )]
    pub(crate) fn shared_or_insert_for_device<F>(
        device_key: &str,
        build: F,
    ) -> Result<(Arc<Self>, bool), EngError>
    where
        F: FnOnce() -> Result<Arc<Self>, EngError>,
    {
        let map = SHARED_DEVICE_LEDGERS.get_or_init(|| Mutex::new(BTreeMap::new()));
        {
            let mut guard = map.lock().unwrap_or_else(|e| e.into_inner());
            guard.retain(|_, weak| weak.strong_count() > 0);
            if let Some(existing) = guard.get(device_key).and_then(Weak::upgrade) {
                return Ok((existing, false));
            }
        }
        let candidate = build()?;
        let mut guard = map.lock().unwrap_or_else(|e| e.into_inner());
        guard.retain(|_, weak| weak.strong_count() > 0);
        if let Some(existing) = guard.get(device_key).and_then(Weak::upgrade) {
            return Ok((existing, false));
        }
        guard.insert(device_key.to_owned(), Arc::downgrade(&candidate));
        Ok((candidate, true))
    }

    /// Returns the canonical ledger key for a single CUDA context (`"unified"` on integrated GPUs).
    #[cfg(feature = "native-cuda")]
    pub(crate) fn cuda_device_key(context: &crate::kernels::cuda::CudaContext) -> String {
        if context.is_integrated().unwrap_or(false) {
            "unified".to_owned()
        } else {
            context.physical_device_key()
        }
    }

    /// Convenience shared CUDA + host ledger reading live device memory info across one or more
    /// `contexts` without duplicating host memory reads. Uses unified physical accounting for
    /// attached CUDA contexts that all report integrated/UMA topology (e.g., NVIDIA Jetson/Tegra).
    #[cfg(feature = "native-cuda")]
    pub(crate) fn cuda_contexts_arc(
        contexts: &[crate::kernels::cuda::CudaContext],
    ) -> Result<Arc<Self>, EngError> {
        if let Some(ledger) = Self::cuda_worker_set_arc(contexts)? {
            return Ok(ledger);
        }
        // One context that already bound its VmmAdmission ledger keeps that ledger:
        // a fresh snapshot here would split one device across two ledgers.
        if contexts.len() == 1
            && let Some(ledger) = contexts[0].backing_ledger()?
        {
            return Ok(ledger);
        }
        let mut total = 0u64;
        let mut free = 0u64;
        for ctx in contexts {
            let info = ctx.memory_info()?;
            total = total.saturating_add(info.total as u64);
            free = free.saturating_add(info.free as u64);
        }
        let integrated = !contexts.is_empty()
            && contexts
                .iter()
                .all(|ctx| ctx.is_integrated().unwrap_or(false));
        let dev_key = if integrated {
            Some("unified".to_owned())
        } else if contexts.len() == 1 {
            Some(Self::cuda_device_key(&contexts[0]))
        } else if !contexts.is_empty() {
            Some(
                contexts
                    .iter()
                    .map(crate::kernels::cuda::CudaContext::physical_device_key)
                    .collect::<Vec<_>>()
                    .join(","),
            )
        } else {
            None
        };
        if integrated && let Ok(facts) = HostFacts::read("resource_ledger", "resource_ledger") {
            let ledger = Self::from_production_topology(ProductionLedgerTopology::Unified {
                facts: &facts,
                dynamic_available_bytes: None,
                working_set_ceiling_bytes: (total > 0).then_some(total),
                accelerator_static_reserve_bytes: 0,
            });
            ledger.apply_startup_cross_process_config(dev_key, total > 0)?;
            return Ok(Arc::new(ledger));
        }
        Self::try_from_current_host_with_device_key(total, free, 0, dev_key).map(Arc::new)
    }

    /// Use the same runtime floor whether the load is admitted before upload
    /// or a conventional owner takes its first snapshot after upload.
    #[cfg(feature = "native-cuda")]
    pub(crate) fn cuda_device_snapshot(
        key: String,
        info: crate::kernels::cuda::MemoryInfo,
    ) -> Result<Arc<Self>, EngError> {
        Self::try_from_current_host_with_device_key(
            info.total as u64,
            info.free as u64,
            super::DEVICE.runtime_overhead_floor,
            Some(key),
        )
        .map(Arc::new)
    }

    /// Convenience shared CUDA + host ledger reading live device memory info from `context`.
    #[cfg(feature = "native-cuda")]
    pub(crate) fn cuda_arc(
        context: &crate::kernels::cuda::CudaContext,
    ) -> Result<Arc<Self>, EngError> {
        Self::cuda_contexts_arc(std::slice::from_ref(context))
    }

    /// Initializes a shared CUDA + host ledger for `context`, reclassifies startup [`LoadPlan`]
    /// weights, KV cache, expert banks, and host/device staging rings cleanly without
    /// double-counting (`device_allocs = (device_expert_bytes, device_staging_bytes)`,
    /// `host_allocs = (host_expert_bytes, host_staging_bytes)`).
    #[cfg(feature = "native-cuda")]
    pub(crate) fn adopt_cuda_load(
        context: &crate::kernels::cuda::CudaContext,
        load: &crate::family::mem::moe_context::LoadPlan,
        (device_expert_bytes, device_staging_bytes): (Option<u64>, u64),
        (host_expert_bytes, host_staging_bytes): (u64, u64),
    ) -> Result<Arc<Self>, EngError> {
        let ledger = Self::cuda_arc(context)?;
        if ledger.lock_book().worker_set.is_some() {
            return Err(EngError::MemoryPlan(
                "worker sets cannot adopt a scalar CUDA load".into(),
            ));
        }
        ledger.adopt_tier_plan(TierPlanAdoption {
            plan: &load.context.plan,
            dense_bytes: load.trunk_bytes,
            kv_bytes: load.kv_bytes,
            device_staging_bytes,
            device_expert_bytes,
            host_expert_bytes: Some(host_expert_bytes),
            host_staging_bytes,
        });
        Ok(ledger)
    }

    /// Initializes a shared CUDA + host ledger across `contexts` and binds every per-card
    /// `ResidentState` cleanly without double-counting host or device pools.
    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    pub(crate) fn cuda_contexts_for_states(
        contexts: &[crate::kernels::cuda::CudaContext],
        states: &[crate::family::decode_step::state::ResidentState],
    ) -> Result<Arc<Self>, EngError> {
        let ledger = Self::cuda_contexts_arc(contexts)?;
        for state in states {
            state.bind_resource_ledger(&ledger);
        }
        Ok(ledger)
    }

    fn apply_tier_plan(&self, input: TierPlanAdoption<'_>, adopt_preallocated: bool) {
        let dev = self.canonical_device_domain();
        let host = self.canonical_host_domain();
        let shape = input.plan.shape();
        let total_expert_bytes = (shape.experts as u64).saturating_mul(shape.slot_cost());
        let banked = input
            .device_expert_bytes
            .unwrap_or_else(|| input.plan.bank_bytes());
        let default_cold = match input.plan.store_tier() {
            TierChoice::Inclusive | TierChoice::Exclusive { .. } => input.plan.cold_bytes(),
            TierChoice::Disk | TierChoice::CardTiered { .. } | TierChoice::CardDisk { .. } => 0,
        };
        let cold_pinned = input.host_expert_bytes.unwrap_or(default_cold);

        self.with_cross_process_book_lock(|cp, book| {
            let write_cat = |book: &mut ReservationBook,
                             domain: PhysicalMemoryDomain,
                             cat: ResourceCategory,
                             m| {
                if adopt_preallocated {
                    self.set_adopted_category_locked(book, domain, cat, m);
                } else {
                    self.set_category_locked(book, domain, cat, m);
                }
            };
            let _pub = self.publish_guard(book);
            if input.dense_bytes > 0 {
                write_cat(
                    book,
                    dev,
                    ResourceCategory::DenseWeights,
                    ResourceMetrics {
                        logical_bytes: input.dense_bytes,
                        backed_bytes: input.dense_bytes,
                        occupied_bytes: input.dense_bytes,
                        live_bytes: input.dense_bytes,
                        peak_live_bytes: input.dense_bytes,
                        ..ResourceMetrics::default()
                    },
                );
            }
            write_cat(
                book,
                dev,
                ResourceCategory::ExpertWeights,
                ResourceMetrics {
                    logical_bytes: total_expert_bytes.max(banked),
                    backed_bytes: banked,
                    occupied_bytes: banked,
                    live_bytes: banked,
                    peak_live_bytes: banked,
                    ..ResourceMetrics::default()
                },
            );
            if input.kv_bytes > 0 {
                write_cat(
                    book,
                    dev,
                    ResourceCategory::GlobalKv,
                    ResourceMetrics {
                        logical_bytes: input.kv_bytes,
                        backed_bytes: input.kv_bytes,
                        occupied_bytes: input.kv_bytes,
                        live_bytes: input.kv_bytes,
                        peak_live_bytes: input.kv_bytes,
                        ..ResourceMetrics::default()
                    },
                );
            }
            if host == dev {
                let total_staging = input
                    .device_staging_bytes
                    .saturating_add(input.host_staging_bytes);
                if total_staging > 0 {
                    write_cat(
                        book,
                        dev,
                        ResourceCategory::StagingBuffers,
                        ResourceMetrics {
                            logical_bytes: total_staging,
                            backed_bytes: total_staging,
                            occupied_bytes: total_staging,
                            live_bytes: total_staging,
                            peak_live_bytes: total_staging,
                            pinned_bytes: input.host_staging_bytes,
                            ..ResourceMetrics::default()
                        },
                    );
                }
            } else {
                if cold_pinned > 0 {
                    write_cat(
                        book,
                        host,
                        ResourceCategory::ExpertWeights,
                        ResourceMetrics {
                            logical_bytes: cold_pinned,
                            backed_bytes: cold_pinned,
                            occupied_bytes: cold_pinned,
                            pinned_bytes: cold_pinned,
                            ..ResourceMetrics::default()
                        },
                    );
                }
                if input.device_staging_bytes > 0 {
                    write_cat(
                        book,
                        dev,
                        ResourceCategory::StagingBuffers,
                        ResourceMetrics {
                            logical_bytes: input.device_staging_bytes,
                            backed_bytes: input.device_staging_bytes,
                            occupied_bytes: input.device_staging_bytes,
                            live_bytes: input.device_staging_bytes,
                            peak_live_bytes: input.device_staging_bytes,
                            ..ResourceMetrics::default()
                        },
                    );
                }
                if input.host_staging_bytes > 0 {
                    write_cat(
                        book,
                        host,
                        ResourceCategory::StagingBuffers,
                        ResourceMetrics {
                            logical_bytes: input.host_staging_bytes,
                            backed_bytes: input.host_staging_bytes,
                            occupied_bytes: input.host_staging_bytes,
                            pinned_bytes: input.host_staging_bytes,
                            ..ResourceMetrics::default()
                        },
                    );
                }
            }
            self.publish_cross_process_best_effort(cp, book);
        });
    }

    /// Reclassifies post-allocation [`TierPlan`] dense weights, expert banks, KV cache, host cold
    /// store, and staging rings out of the startup external/RSS snapshot without double-counting.
    #[cfg_attr(
        not(feature = "native-cuda"),
        allow(
            dead_code,
            reason = "called by native CUDA streamed-MoE starts and conservation tests"
        )
    )]
    pub(crate) fn adopt_tier_plan(&self, input: TierPlanAdoption<'_>) {
        self.apply_tier_plan(input, true);
    }

    /// Records settled expert and host-tier commitments from [`TierPlan`] into the canonical device
    /// and host domains without double-counting unified-memory hosts.
    #[cfg_attr(
        not(any(test, feature = "native-cuda")),
        allow(
            dead_code,
            reason = "called by native CUDA streamed-MoE starts and tests"
        )
    )]
    pub(crate) fn record_tier_plan(&self, plan: &TierPlan, kv_bytes: u64) {
        self.apply_tier_plan(TierPlanAdoption::for_plan(plan, kv_bytes), false);
    }

    fn record_host_ledger_promises_locked(
        &self,
        book: &ReservationBook,
        others_promised_bytes: u64,
    ) {
        let _pub = self.publish_guard(book);
        let dom = self.canonical_host_domain();
        let slot = &self.domain_overhead[dom.index()];
        slot.outstanding_credits
            .store(others_promised_bytes, Ordering::Relaxed);
    }

    /// Records cross-process host memory promises admitted through `HostLedger` into the canonical
    /// host domain (`HostRam` on discrete hosts, `UnifiedMemory` on unified systems). Concurrently
    /// loading processes thus appear in `outstanding_credits` without double-counting host RAM.
    pub(crate) fn record_host_ledger_promises(&self, others_promised_bytes: u64) {
        let book = self.lock_book();
        self.record_host_ledger_promises_locked(&book, others_promised_bytes);
    }

    /// Allocates a globally unique non-zero source ID for independent [`LocalNvmeBudgetInput`]
    /// publishers sharing a [`ResourceLedger`]. Source ID `0` is reserved for direct calls.
    pub(crate) fn next_local_nvme_source_id() -> u64 {
        static NEXT_ID: AtomicU64 = AtomicU64::new(1);
        NEXT_ID.fetch_add(1, Ordering::Relaxed)
    }

    /// Lazily initializes and returns the non-zero `source_id` stored in `slot`.
    pub(crate) fn get_or_init_local_nvme_source_id(slot: &AtomicU64) -> u64 {
        let cur = slot.load(Ordering::Acquire);
        if cur != 0 {
            return cur;
        }
        let next = Self::next_local_nvme_source_id();
        match slot.compare_exchange(0, next, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => next,
            Err(existing) => existing,
        }
    }

    /// Clears any standalone `source_id` published to `prev_ledger` during rebinding onto a
    /// different [`ResourceLedger`] instance.
    pub(crate) fn clear_local_nvme_source_on_rebind(
        slot: &AtomicU64,
        prev_ledger: Option<&Arc<Self>>,
        new_ledger: &Arc<Self>,
    ) {
        if let Some(prev) = prev_ledger
            && !Arc::ptr_eq(prev, new_ledger)
        {
            let prev_id = slot.swap(0, Ordering::AcqRel);
            if prev_id != 0 {
                prev.clear_local_nvme_budget_for(prev_id);
            }
        }
    }

    fn eval_local_nvme_source(input: &LocalNvmeBudgetInput) -> LocalNvmeSourceEntry {
        let kv_reclaim = input
            .kv_disk_reclaimable_bytes
            .unwrap_or(if input.kv_disk_active_readers == 0 {
                input.kv_disk_used_bytes
            } else {
                0
            })
            .min(input.kv_disk_used_bytes);
        let kv_live = if input.kv_disk_active_readers > 0 {
            input.kv_disk_used_bytes.saturating_sub(kv_reclaim)
        } else {
            0
        };
        let hc_phys = input
            .honeycomb_physical_bytes
            .unwrap_or(input.honeycomb_used_bytes)
            .max(input.honeycomb_used_bytes);
        let hc_unpinned_used = input
            .honeycomb_reclaimable_bytes
            .unwrap_or(if input.honeycomb_active_readers == 0 {
                input.honeycomb_used_bytes
            } else {
                0
            })
            .min(input.honeycomb_used_bytes);
        let hc_live = if input.honeycomb_active_readers > 0 {
            input.honeycomb_used_bytes.saturating_sub(hc_unpinned_used)
        } else {
            0
        };
        let hc_holes = hc_phys.saturating_sub(input.honeycomb_used_bytes);
        let hc_reclaimable_holes = input
            .honeycomb_trailing_reclaimable_bytes
            .map_or(hc_holes, |trailing| trailing.min(hc_holes));
        let partitioned = input
            .kv_disk_quota_bytes
            .saturating_add(input.honeycomb_quota_bytes);
        LocalNvmeSourceEntry {
            total_quota_bytes: input.total_quota_bytes,
            kv: ResourceMetrics {
                logical_bytes: input.kv_disk_quota_bytes,
                backed_bytes: input.kv_disk_used_bytes,
                occupied_bytes: input.kv_disk_committed_bytes.max(input.kv_disk_used_bytes),
                live_bytes: kv_live,
                peak_live_bytes: input.kv_disk_used_bytes,
                outstanding_credits: input.kv_disk_in_flight_bytes,
                reclaimable_bytes: kv_reclaim,
                padding_bytes: input.kv_disk_padding_bytes,
                ..ResourceMetrics::default()
            },
            hc: ResourceMetrics {
                logical_bytes: input.honeycomb_quota_bytes,
                backed_bytes: hc_phys,
                occupied_bytes: input
                    .honeycomb_committed_bytes
                    .max(input.honeycomb_used_bytes),
                live_bytes: hc_live,
                peak_live_bytes: hc_phys,
                outstanding_credits: input.honeycomb_in_flight_bytes,
                reclaimable_bytes: hc_unpinned_used.saturating_add(hc_reclaimable_holes),
                padding_bytes: input.honeycomb_padding_bytes,
                ..ResourceMetrics::default()
            },
            overhead_bytes: input.total_quota_bytes.saturating_sub(partitioned),
        }
    }

    fn republish_local_nvme_sources_locked(
        &self,
        cp: CrossProcessLock<'_>,
        book: &mut ReservationBook,
    ) {
        let dom = PhysicalMemoryDomain::LocalNvme;
        let mut total_quota_bytes = 0u64;
        let mut overhead_bytes = 0u64;
        let mut kv_total = ResourceMetrics::ZERO;
        let mut hc_total = ResourceMetrics::ZERO;
        for entry in book.local_nvme_sources.values() {
            total_quota_bytes = total_quota_bytes.saturating_add(entry.total_quota_bytes);
            overhead_bytes = overhead_bytes.saturating_add(entry.overhead_bytes);
            kv_total = kv_total.saturating_add_metrics(&entry.kv);
            hc_total = hc_total.saturating_add_metrics(&entry.hc);
        }
        let _pub = self.publish_guard(book);
        self.set_local_nvme_capacity_locked(
            book,
            (!book.local_nvme_sources.is_empty()).then_some(total_quota_bytes),
        );
        self.set_category_locked(book, dom, ResourceCategory::GlobalKv, kv_total);
        self.set_category_locked(book, dom, ResourceCategory::SessionState, hc_total);
        self.set_domain_overhead_locked(book, dom, overhead_bytes, 0);
        self.publish_cross_process_best_effort(cp, book);
    }

    /// Records local NVMe tier accounting (`SharedDiskBudget` + Honeycomb NVMe spill) inside
    /// [`PhysicalMemoryDomain::LocalNvme`] without conflating local disk quotas with host RAM or
    /// device VRAM physical capacity.
    pub(crate) fn record_local_nvme_budget(&self, input: LocalNvmeBudgetInput) {
        self.record_local_nvme_budget_for(0, input);
    }

    /// Records local NVMe tier accounting keyed by `source_id` so independent NVMe publishers
    /// sharing one [`ResourceLedger`] aggregate cleanly across `GlobalKv` and `SessionState`.
    pub(crate) fn record_local_nvme_budget_for(&self, source_id: u64, input: LocalNvmeBudgetInput) {
        let entry = Self::eval_local_nvme_source(&input);
        self.with_cross_process_book_lock(|cp, book| {
            book.local_nvme_sources.insert(source_id, entry);
            self.republish_local_nvme_sources_locked(cp, book);
        });
    }

    /// Clears a previously published `source_id` entry after that storage tier tears down
    /// or transfers ownership onto a shared [`crate::family::kv_disk::SharedDiskBudget`].
    pub(crate) fn clear_local_nvme_budget_for(&self, source_id: u64) {
        self.with_cross_process_book_lock(|cp, book| {
            if book.local_nvme_sources.remove(&source_id).is_some() {
                self.republish_local_nvme_sources_locked(cp, book);
            }
        });
    }

    /// Records authoritative block-granular expert residency and staging occupancy (from shared
    /// [`crate::expert_tier::LayerBlockTable`] / [`crate::expert_tier::LayerOccupancySnapshot`])
    /// across canonical device and host domains without double-counting unified-memory hosts.
    ///
    /// For `input.adopt_preallocated` set to `true`, startup allocations are reclassified out of
    /// `snapshot_unattributed_external` / `snapshot_unattributed_rss` so total committed physical
    /// bytes are conserved. Explicitly pinned CUDA host buffers (`host_pinned_*`) are recorded in
    /// `pinned_bytes` independently of OS page-cache mapped weights.
    pub(crate) fn record_expert_residency(&self, input: ExpertResidencyLedgerInput) {
        self.record_expert_residency_for_owner(None, input);
    }

    /// Owner-scoped variant of [`Self::record_expert_residency`] that publishes block-granular
    /// expert weights and staging (device VRAM, pinned host RAM, and pageable host transfer
    /// staging) under a dedicated [`ResourceOwnerId`] overlay (`ResourceOwnerKind::ExpertPool`).
    /// Concurrent KV/Honeycomb `StagingBuffers` or `SessionState` overlays on the same
    /// [`ResourceLedger`] are thus summed additively and never overwritten.
    pub(crate) fn record_expert_residency_for_owner(
        &self,
        owner: Option<ResourceOwnerId>,
        input: ExpertResidencyLedgerInput,
    ) {
        self.with_cross_process_book_lock(|cp, book| {
            let _pub = self.publish_guard(book);
            self.write_expert_residency_locked(book, owner, input);
            self.publish_cross_process_best_effort(cp, book);
        });
    }

    fn write_expert_residency_locked(
        &self,
        book: &mut ReservationBook,
        owner: Option<ResourceOwnerId>,
        input: ExpertResidencyLedgerInput,
    ) {
        let dev = self.canonical_device_domain();
        let host = self.canonical_host_domain();
        let occ = input.occupancy;
        let dev_backed = occ
            .resident_bytes
            .saturating_add(occ.draining_bytes)
            .saturating_add(occ.poisoned_bytes);
        let dev_live = if occ.pinned_live_bytes > 0 {
            occ.pinned_live_bytes
        } else {
            occ.resident_bytes
        };
        let dev_staging = occ.staging_bytes.saturating_add(input.device_staging_bytes);
        let dev_staging_reclaimable = input.device_staging_reclaimable_bytes.min(dev_staging);
        let host_staging = input
            .host_pinned_staging_bytes
            .saturating_add(input.host_pageable_staging_bytes);
        let dev_transient = occ
            .temporary_peak_bytes
            .saturating_add(input.transient_migration_bytes);
        let write_cat = |book: &mut ReservationBook,
                         domain: PhysicalMemoryDomain,
                         cat: ResourceCategory,
                         mut m: ResourceMetrics| {
            let prev_peak = match owner {
                None => book.snapshot_overlays[domain.index()][cat.index()].peak_live_bytes,
                Some(ow) => book
                    .owner_overlays
                    .get(&ow)
                    .map_or(0, |mat| mat[domain.index()][cat.index()].peak_live_bytes),
            };
            m.peak_live_bytes = prev_peak.max(m.peak_live_bytes).max(m.live_bytes);
            if input.adopt_preallocated {
                self.set_adopted_category_for_owner_locked(book, owner, domain, cat, m, true);
            } else {
                self.set_category_for_owner_locked(book, owner, domain, cat, m);
            }
        };
        if host == dev {
            // Single shared physical pool (`UnifiedMemory`): sum distinct physical allocations
            // once without mirroring across discrete device + host slots.
            let total_backed = dev_backed.saturating_add(input.host_pinned_expert_bytes);
            let total_occupied = occ
                .resident_bytes
                .saturating_add(input.host_pinned_expert_bytes);
            let total_live = dev_live.saturating_add(input.host_pinned_expert_bytes);
            write_cat(
                book,
                dev,
                ResourceCategory::ExpertWeights,
                ResourceMetrics {
                    logical_bytes: input.logical_expert_bytes.max(total_backed),
                    backed_bytes: total_backed,
                    occupied_bytes: total_occupied,
                    live_bytes: total_live,
                    peak_live_bytes: total_live,
                    reclaimable_bytes: occ.reclaimable_bytes,
                    transient_peak_bytes: dev_transient,
                    pinned_bytes: input.host_pinned_expert_bytes,
                    quarantined_bytes: occ.poisoned_bytes,
                    ..ResourceMetrics::default()
                },
            );
            let total_staging = dev_staging.saturating_add(host_staging);
            write_cat(
                book,
                dev,
                ResourceCategory::StagingBuffers,
                ResourceMetrics {
                    logical_bytes: total_staging,
                    backed_bytes: total_staging,
                    occupied_bytes: total_staging,
                    live_bytes: total_staging,
                    peak_live_bytes: total_staging,
                    reclaimable_bytes: dev_staging_reclaimable,
                    pinned_bytes: input.host_pinned_staging_bytes,
                    ..ResourceMetrics::default()
                },
            );
        } else {
            write_cat(
                book,
                dev,
                ResourceCategory::ExpertWeights,
                ResourceMetrics {
                    logical_bytes: input.logical_expert_bytes.max(dev_backed),
                    backed_bytes: dev_backed,
                    occupied_bytes: occ.resident_bytes,
                    live_bytes: dev_live,
                    peak_live_bytes: dev_live,
                    reclaimable_bytes: occ.reclaimable_bytes,
                    transient_peak_bytes: dev_transient,
                    quarantined_bytes: occ.poisoned_bytes,
                    ..ResourceMetrics::default()
                },
            );
            write_cat(
                book,
                dev,
                ResourceCategory::StagingBuffers,
                ResourceMetrics {
                    logical_bytes: dev_staging,
                    backed_bytes: dev_staging,
                    occupied_bytes: dev_staging,
                    live_bytes: dev_staging,
                    peak_live_bytes: dev_staging,
                    reclaimable_bytes: dev_staging_reclaimable,
                    ..ResourceMetrics::default()
                },
            );
            write_cat(
                book,
                host,
                ResourceCategory::ExpertWeights,
                ResourceMetrics {
                    logical_bytes: input.host_pinned_expert_bytes,
                    backed_bytes: input.host_pinned_expert_bytes,
                    occupied_bytes: input.host_pinned_expert_bytes,
                    live_bytes: input.host_pinned_expert_bytes,
                    peak_live_bytes: input.host_pinned_expert_bytes,
                    pinned_bytes: input.host_pinned_expert_bytes,
                    ..ResourceMetrics::default()
                },
            );
            write_cat(
                book,
                host,
                ResourceCategory::StagingBuffers,
                ResourceMetrics {
                    logical_bytes: host_staging,
                    backed_bytes: host_staging,
                    occupied_bytes: host_staging,
                    live_bytes: host_staging,
                    peak_live_bytes: host_staging,
                    pinned_bytes: input.host_pinned_staging_bytes,
                    ..ResourceMetrics::default()
                },
            );
        }
    }

    /// Scopes a transient expert-migration peak (`bytes`, e.g. temporary dual-slab D2D compaction
    /// or restoration overlap) in `(canonical_device_domain(), ExpertWeights)` and restores the
    /// prior peak on drop.
    pub(crate) fn scoped_expert_transient_peak(&self, bytes: u64) -> ExpertTransientPeakGuard<'_> {
        let domain = self.canonical_device_domain();
        let mut book = self.lock_book();
        let idx = ResourceCategory::ExpertWeights.index();
        let prev = book.snapshot_overlays[domain.index()][idx].transient_peak_bytes;
        let peak = prev.max(bytes);
        book.snapshot_overlays[domain.index()][idx].transient_peak_bytes = peak;
        let _ = self.sync_slot_locked(&book, domain, ResourceCategory::ExpertWeights);
        ExpertTransientPeakGuard {
            ledger: self,
            domain,
            prev,
        }
    }

    /// Synthesizes shared device + host headroom inputs for
    /// [`super::moe_evict::MemoryPressureDemand::from_shared_headroom`] from the authoritative
    /// ledger snapshot. Optionally folds in a fresher live driver `live_device_free` observation
    /// conservatively (taking the higher committed figure).
    pub(crate) fn pressure_headroom(
        &self,
        live_device_free: Option<u64>,
        transient_migration_bytes: u64,
        active_sessions: usize,
    ) -> PressureHeadroomSnapshot {
        let snap = self.snapshot();
        let dev = self.canonical_device_domain();
        let host = self.canonical_host_domain();
        let mut device_headroom =
            snap.to_headroom_input(dev, transient_migration_bytes, active_sessions.max(1));
        if let Some(free_now) = live_device_free
            && device_headroom.capacity_bytes > 0
        {
            let live_committed = device_headroom.capacity_bytes.saturating_sub(free_now);
            if live_committed > device_headroom.committed_physical_bytes {
                device_headroom.committed_physical_bytes = live_committed;
                device_headroom.reclaimable_bytes = device_headroom
                    .reclaimable_bytes
                    .min(device_headroom.committed_physical_bytes);
            }
        }
        let dev_metrics = if snap.topology.is_unified() {
            snap.effective_physical
        } else {
            snap.domain(dev)
        };
        let host_metrics = if snap.topology.is_unified() {
            snap.effective_physical
        } else {
            snap.domain(host)
        };
        let host_headroom = snap.to_headroom_input(host, 0, active_sessions.max(1));
        let host_available_bytes = if host_headroom.capacity_bytes > 0 {
            Some(
                host_headroom
                    .capacity_bytes
                    .saturating_sub(host_headroom.committed_physical_bytes),
            )
        } else {
            None
        };
        PressureHeadroomSnapshot {
            device: device_headroom,
            outstanding_commitment_bytes: dev_metrics.outstanding_credits,
            transient_migration_overlap_bytes: dev_metrics
                .transient_peak_bytes
                .max(transient_migration_bytes),
            host_available_bytes,
            host_pinned_bytes: host_metrics.pinned_bytes,
        }
    }
}

/// Pure-value input binding shared [`crate::expert_tier::LayerBlockTable`] /
/// [`crate::expert_tier::LayerOccupancySnapshot`] expert residency and CUDA-pinned staging into
/// [`ResourceLedger::record_expert_residency`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ExpertResidencyLedgerInput {
    pub(crate) logical_expert_bytes: u64,
    pub(crate) occupancy: crate::expert_tier::LayerOccupancySnapshot,
    pub(crate) device_staging_bytes: u64,
    pub(crate) device_staging_reclaimable_bytes: u64,
    pub(crate) host_pinned_expert_bytes: u64,
    pub(crate) host_pinned_staging_bytes: u64,
    pub(crate) host_pageable_staging_bytes: u64,
    pub(crate) transient_migration_bytes: u64,
    pub(crate) adopt_preallocated: bool,
}

/// RAII guard restoring `(domain, ExpertWeights).transient_peak_bytes` after a temporary
/// dual-slab compaction or restoration overlap finishes or unwinds.
pub(crate) struct ExpertTransientPeakGuard<'a> {
    ledger: &'a ResourceLedger,
    domain: PhysicalMemoryDomain,
    prev: u64,
}

impl Drop for ExpertTransientPeakGuard<'_> {
    fn drop(&mut self) {
        self.ledger.set_transient_peak_bytes(
            self.domain,
            ResourceCategory::ExpertWeights,
            self.prev,
        );
    }
}

impl ResourceLedger {
    /// Convenience helper for optional ledger holders to publish `LayerOccupancySnapshot` +
    /// CUDA-pinned host bytes in a single line.
    pub(crate) fn sync_expert_residency_opt(
        ledger: Option<&Arc<Self>>,
        occupancy: crate::expert_tier::LayerOccupancySnapshot,
        logical_expert_bytes: u64,
        device_staging_bytes: u64,
        host_pinned_expert_bytes: u64,
        host_pinned_staging_bytes: u64,
        adopt_preallocated: bool,
    ) {
        if let Some(l) = ledger {
            l.record_expert_residency(ExpertResidencyLedgerInput {
                logical_expert_bytes,
                occupancy,
                device_staging_bytes,
                device_staging_reclaimable_bytes: 0,
                host_pinned_expert_bytes,
                host_pinned_staging_bytes,
                host_pageable_staging_bytes: 0,
                transient_migration_bytes: 0,
                adopt_preallocated,
            });
        }
    }

    /// Updates dynamically allocated CUDA page-locked host expert-cache bytes without rewriting
    /// unrelated device expert, KV, or dense-weight ledger metrics.
    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    pub(crate) fn update_host_pinned_expert_bytes(&self, old_bytes: u64, new_bytes: u64) {
        let dev = self.canonical_device_domain();
        let host = self.canonical_host_domain();
        self.with_cross_process_book_lock(|cp, book| {
            let _pub = self.publish_guard(book);
            if host == dev {
                let mut cur =
                    book.snapshot_overlays[dev.index()][ResourceCategory::ExpertWeights.index()];
                cur.backed_bytes = cur
                    .backed_bytes
                    .saturating_sub(old_bytes)
                    .saturating_add(new_bytes);
                cur.occupied_bytes = cur
                    .occupied_bytes
                    .saturating_sub(old_bytes)
                    .saturating_add(new_bytes);
                cur.live_bytes = cur
                    .live_bytes
                    .saturating_sub(old_bytes)
                    .saturating_add(new_bytes);
                cur.pinned_bytes = cur
                    .pinned_bytes
                    .saturating_sub(old_bytes)
                    .saturating_add(new_bytes);
                cur.logical_bytes = cur.logical_bytes.max(cur.backed_bytes);
                cur.peak_live_bytes = cur.peak_live_bytes.max(cur.live_bytes);
                self.set_category_locked(book, dev, ResourceCategory::ExpertWeights, cur);
            } else {
                let prev_peak = book.snapshot_overlays[host.index()]
                    [ResourceCategory::ExpertWeights.index()]
                .peak_live_bytes;
                self.set_category_locked(
                    book,
                    host,
                    ResourceCategory::ExpertWeights,
                    ResourceMetrics {
                        logical_bytes: new_bytes,
                        backed_bytes: new_bytes,
                        occupied_bytes: new_bytes,
                        live_bytes: new_bytes,
                        peak_live_bytes: prev_peak.max(new_bytes),
                        pinned_bytes: new_bytes,
                        ..ResourceMetrics::default()
                    },
                );
            }
            self.publish_cross_process_best_effort(cp, book);
        });
    }

    /// Initializes a shared CUDA + host [`ResourceLedger`] from a startup [`TierReceipt`] and
    /// immediately adopts dense, KV, and block-granular expert/pinned allocations without
    /// double-counting unified-memory hosts.
    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    pub(crate) fn adopt_cuda_tier_receipt(
        context: &crate::kernels::cuda::CudaContext,
        receipt: Option<&TierReceipt>,
        occupancy: Option<crate::expert_tier::LayerOccupancySnapshot>,
        host_pinned_expert_bytes: u64,
        host_pinned_staging_bytes: u64,
    ) -> Result<Arc<Self>, EngError> {
        let ledger = Self::cuda_arc(context)?;
        if ledger.lock_book().worker_set.is_some() {
            return Err(EngError::MemoryPlan(
                "worker sets cannot adopt a scalar tier receipt".into(),
            ));
        }
        let dev = ledger.canonical_device_domain();
        if let Some(r) = receipt {
            let mut book = ledger.lock_book();
            let _pub = ledger.publish_guard(&book);
            if r.dense_bytes > 0 {
                ledger.set_adopted_category_locked(
                    &mut book,
                    dev,
                    ResourceCategory::DenseWeights,
                    ResourceMetrics {
                        logical_bytes: r.dense_bytes,
                        backed_bytes: r.dense_bytes,
                        occupied_bytes: r.dense_bytes,
                        live_bytes: r.dense_bytes,
                        peak_live_bytes: r.dense_bytes,
                        ..ResourceMetrics::default()
                    },
                );
            }
            if let Some(kv) = r.cache
                && kv.bytes > 0
            {
                ledger.set_adopted_category_locked(
                    &mut book,
                    dev,
                    ResourceCategory::GlobalKv,
                    ResourceMetrics {
                        logical_bytes: kv.bytes,
                        backed_bytes: kv.bytes,
                        occupied_bytes: kv.bytes,
                        live_bytes: kv.bytes,
                        peak_live_bytes: kv.bytes,
                        ..ResourceMetrics::default()
                    },
                );
            }
        }
        let logical = receipt
            .map(|r| r.bytes_on_card.saturating_add(r.bytes_streamed))
            .unwrap_or(0);
        let occ = occupancy.unwrap_or_else(|| {
            let on_card = receipt.map_or(0, |r| r.bytes_on_card);
            crate::expert_tier::LayerOccupancySnapshot {
                resident_bytes: on_card,
                reclaimable_bytes: on_card,
                ..crate::expert_tier::LayerOccupancySnapshot::default()
            }
        });
        ledger.record_expert_residency(ExpertResidencyLedgerInput {
            logical_expert_bytes: logical,
            occupancy: occ,
            device_staging_bytes: 0,
            device_staging_reclaimable_bytes: 0,
            host_pinned_expert_bytes,
            host_pinned_staging_bytes,
            host_pageable_staging_bytes: 0,
            transient_migration_bytes: 0,
            adopt_preallocated: true,
        });
        Ok(ledger)
    }
}

/// Authoritative device + host headroom synthesis produced by [`ResourceLedger::pressure_headroom`]
/// for direct consumption by [`super::moe_evict::MemoryPressureDemand::from_shared_headroom`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PressureHeadroomSnapshot {
    pub(crate) device: crate::family::mem::resource_cost::MemoryHeadroomInput,
    pub(crate) outstanding_commitment_bytes: u64,
    pub(crate) transient_migration_overlap_bytes: u64,
    pub(crate) host_available_bytes: Option<u64>,
    pub(crate) host_pinned_bytes: u64,
}

/// Shared binding adapter connecting any `LayerBlockTable` owner (`CompactedExpertStore`,
/// Inkling-2 `ResidentExperts`, Qwen3.6 `TieredRuntime`, Flash-Next `ExpertCache`) to an
/// optional authoritative [`ResourceLedger`] without per-family accounting boilerplate.
#[derive(Default)]
pub(crate) struct ExpertLedgerBinding {
    ledger: Option<Arc<ResourceLedger>>,
    owner: Option<ResourceOwnerId>,
    logical_expert_bytes: u64,
    host_pinned_expert_bytes: u64,
    host_pinned_staging_bytes: u64,
    device_staging_reclaimable: bool,
    /// Authoritative pageable host staging commitment for this binding. `sync_input` updates it
    /// monotonically (`fetch_max`) so stale caller snapshots passing `0` (such
    /// as `input_for_bank_tier`) never remove a previously committed pageable staging allocation.
    host_pageable_staging_bytes: AtomicU64,
}

impl Drop for ExpertLedgerBinding {
    fn drop(&mut self) {
        if let (Some(ledger), Some(owner)) = (self.ledger.as_ref(), self.owner.take()) {
            ledger.remove_owner_overlay(owner);
        }
    }
}

impl ExpertLedgerBinding {
    pub(crate) fn bind(
        &mut self,
        ledger: &Arc<ResourceLedger>,
        logical_expert_bytes: u64,
        device_staging_bytes: u64,
        host_pinned_staging_bytes: u64,
        occupancy: crate::expert_tier::LayerOccupancySnapshot,
        adopt_preallocated: bool,
    ) {
        self.bind_with_host_pinned(
            ledger,
            logical_expert_bytes,
            device_staging_bytes,
            0,
            host_pinned_staging_bytes,
            occupancy,
            adopt_preallocated,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn bind_with_host_pinned(
        &mut self,
        ledger: &Arc<ResourceLedger>,
        logical_expert_bytes: u64,
        device_staging_bytes: u64,
        host_pinned_expert_bytes: u64,
        host_pinned_staging_bytes: u64,
        occupancy: crate::expert_tier::LayerOccupancySnapshot,
        adopt_preallocated: bool,
    ) {
        self.bind_with_host_pinned_inner(
            ledger,
            logical_expert_bytes,
            device_staging_bytes,
            host_pinned_expert_bytes,
            host_pinned_staging_bytes,
            occupancy,
            adopt_preallocated,
            false,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn bind_with_host_pinned_inner(
        &mut self,
        ledger: &Arc<ResourceLedger>,
        logical_expert_bytes: u64,
        device_staging_bytes: u64,
        host_pinned_expert_bytes: u64,
        host_pinned_staging_bytes: u64,
        occupancy: crate::expert_tier::LayerOccupancySnapshot,
        adopt_preallocated: bool,
        device_staging_reclaimable: bool,
    ) {
        let same_ledger = self
            .ledger
            .as_ref()
            .is_some_and(|cur| Arc::ptr_eq(cur, ledger));
        if !same_ledger {
            if let (Some(prev), Some(prev_owner)) = (self.ledger.as_ref(), self.owner.take()) {
                prev.remove_owner_overlay(prev_owner);
            }
            self.owner =
                Some(ledger.register_owner(ResourceOwnerKind::ExpertPool, "expert_ledger_binding"));
            self.host_pageable_staging_bytes.store(0, Ordering::Release);
        } else if self.owner.is_none() {
            self.owner =
                Some(ledger.register_owner(ResourceOwnerKind::ExpertPool, "expert_ledger_binding"));
        }
        self.ledger = Some(Arc::clone(ledger));
        self.logical_expert_bytes = logical_expert_bytes.max(occupancy.resident_bytes);
        self.host_pinned_expert_bytes = host_pinned_expert_bytes;
        self.host_pinned_staging_bytes = host_pinned_staging_bytes;
        self.device_staging_reclaimable = device_staging_reclaimable;
        self.sync_with_host_pinned(
            occupancy,
            device_staging_bytes,
            host_pinned_expert_bytes,
            host_pinned_staging_bytes,
            adopt_preallocated && !same_ledger,
        );
    }

    pub(crate) fn bind_input(
        &mut self,
        ledger: &Arc<ResourceLedger>,
        input: ExpertResidencyLedgerInput,
    ) {
        let same_ledger = self
            .ledger
            .as_ref()
            .is_some_and(|cur| Arc::ptr_eq(cur, ledger));
        if !same_ledger {
            if let (Some(prev), Some(prev_owner)) = (self.ledger.as_ref(), self.owner.take()) {
                prev.remove_owner_overlay(prev_owner);
            }
            self.owner =
                Some(ledger.register_owner(ResourceOwnerKind::ExpertPool, "expert_ledger_binding"));
            self.host_pageable_staging_bytes
                .store(input.host_pageable_staging_bytes, Ordering::Release);
        } else {
            if self.owner.is_none() {
                self.owner = Some(
                    ledger.register_owner(ResourceOwnerKind::ExpertPool, "expert_ledger_binding"),
                );
            }
            self.host_pageable_staging_bytes
                .fetch_max(input.host_pageable_staging_bytes, Ordering::AcqRel);
        }
        self.ledger = Some(Arc::clone(ledger));
        self.logical_expert_bytes = input
            .logical_expert_bytes
            .max(input.occupancy.resident_bytes);
        self.host_pinned_expert_bytes = input.host_pinned_expert_bytes;
        self.host_pinned_staging_bytes = input.host_pinned_staging_bytes;
        self.device_staging_reclaimable = false;
        self.sync_input(ExpertResidencyLedgerInput {
            adopt_preallocated: input.adopt_preallocated && !same_ledger,
            ..input
        });
    }

    pub(crate) fn sync_input(&self, input: ExpertResidencyLedgerInput) {
        let authoritative_pageable = self
            .host_pageable_staging_bytes
            .fetch_max(input.host_pageable_staging_bytes, Ordering::AcqRel)
            .max(input.host_pageable_staging_bytes);
        if let Some(ledger) = self.ledger.as_ref() {
            ledger.record_expert_residency_for_owner(
                self.owner,
                ExpertResidencyLedgerInput {
                    logical_expert_bytes: self
                        .logical_expert_bytes
                        .max(input.logical_expert_bytes)
                        .max(input.occupancy.resident_bytes),
                    host_pageable_staging_bytes: authoritative_pageable,
                    ..input
                },
            );
        }
    }

    pub(crate) fn input_for_bank_tier(
        bytes: [u64; 5],
        mut occupancy: crate::expert_tier::LayerOccupancySnapshot,
    ) -> ExpertResidencyLedgerInput {
        let [
            logical,
            min_resident,
            device_staging,
            host_pinned_expert,
            host_pinned_staging,
        ] = bytes;
        occupancy.resident_bytes = occupancy.resident_bytes.max(min_resident);
        ExpertResidencyLedgerInput {
            logical_expert_bytes: logical.max(occupancy.resident_bytes),
            occupancy,
            device_staging_bytes: device_staging,
            device_staging_reclaimable_bytes: 0,
            host_pinned_expert_bytes: host_pinned_expert,
            host_pinned_staging_bytes: host_pinned_staging,
            host_pageable_staging_bytes: 0,
            transient_migration_bytes: 0,
            adopt_preallocated: false,
        }
    }

    pub(crate) fn sync(
        &self,
        occupancy: crate::expert_tier::LayerOccupancySnapshot,
        adopt_preallocated: bool,
    ) {
        self.sync_device_staging(occupancy, 0, adopt_preallocated);
    }

    /// Updates expert occupancy and device staging bytes while preserving host commitments.
    pub(crate) fn sync_device_staging(
        &self,
        occupancy: crate::expert_tier::LayerOccupancySnapshot,
        device_staging_bytes: u64,
        adopt_preallocated: bool,
    ) {
        self.sync_with_host_pinned(
            occupancy,
            device_staging_bytes,
            self.host_pinned_expert_bytes,
            self.host_pinned_staging_bytes,
            adopt_preallocated,
        );
    }

    pub(crate) fn sync_with(
        &self,
        occupancy: crate::expert_tier::LayerOccupancySnapshot,
        device_staging_bytes: u64,
        host_pinned_staging_bytes: u64,
        adopt_preallocated: bool,
    ) {
        self.sync_with_host_pinned(
            occupancy,
            device_staging_bytes,
            self.host_pinned_expert_bytes,
            host_pinned_staging_bytes,
            adopt_preallocated,
        );
    }

    pub(crate) fn sync_with_host_pinned(
        &self,
        occupancy: crate::expert_tier::LayerOccupancySnapshot,
        device_staging_bytes: u64,
        host_pinned_expert_bytes: u64,
        host_pinned_staging_bytes: u64,
        adopt_preallocated: bool,
    ) {
        if let Some(ledger) = self.ledger.as_ref() {
            ledger.record_expert_residency_for_owner(
                self.owner,
                ExpertResidencyLedgerInput {
                    logical_expert_bytes: self.logical_expert_bytes.max(occupancy.resident_bytes),
                    occupancy,
                    device_staging_bytes,
                    device_staging_reclaimable_bytes: if self.device_staging_reclaimable {
                        device_staging_bytes
                    } else {
                        0
                    },
                    host_pinned_expert_bytes,
                    host_pinned_staging_bytes,
                    host_pageable_staging_bytes: self
                        .host_pageable_staging_bytes
                        .load(Ordering::Acquire),
                    transient_migration_bytes: 0,
                    adopt_preallocated,
                },
            );
        }
    }

    pub(crate) fn bind_tables<'a>(
        &mut self,
        ledger: &Arc<ResourceLedger>,
        tables: impl IntoIterator<Item = &'a crate::expert_tier::LayerBlockTable>,
        device_staging_bytes: u64,
        host_pinned_staging_bytes: u64,
        adopt_preallocated: bool,
    ) {
        self.bind_tables_inner(
            ledger,
            tables,
            device_staging_bytes,
            host_pinned_staging_bytes,
            adopt_preallocated,
            false,
        );
    }

    /// Binds `LayerBlockTable` owners whose device staging bytes represent a reclaimable cache.
    pub(crate) fn bind_tables_reclaimable<'a>(
        &mut self,
        ledger: &Arc<ResourceLedger>,
        tables: impl IntoIterator<Item = &'a crate::expert_tier::LayerBlockTable>,
        device_staging_bytes: u64,
        host_pinned_staging_bytes: u64,
        adopt_preallocated: bool,
    ) {
        self.bind_tables_inner(
            ledger,
            tables,
            device_staging_bytes,
            host_pinned_staging_bytes,
            adopt_preallocated,
            true,
        );
    }

    fn bind_tables_inner<'a>(
        &mut self,
        ledger: &Arc<ResourceLedger>,
        tables: impl IntoIterator<Item = &'a crate::expert_tier::LayerBlockTable>,
        device_staging_bytes: u64,
        host_pinned_staging_bytes: u64,
        adopt_preallocated: bool,
        device_staging_reclaimable: bool,
    ) {
        let mut logical = 0u64;
        let mut occ = crate::expert_tier::LayerOccupancySnapshot::default();
        for t in tables {
            logical = logical.saturating_add(t.total_logical_bytes());
            occ = occ.saturating_add(t.occupancy_snapshot());
        }
        self.bind_with_host_pinned_inner(
            ledger,
            logical,
            device_staging_bytes,
            0,
            host_pinned_staging_bytes,
            occ,
            adopt_preallocated,
            device_staging_reclaimable,
        );
    }

    pub(crate) fn scoped_transient(&self, bytes: u64) -> Option<ExpertTransientPeakGuard<'_>> {
        self.ledger
            .as_ref()
            .map(|l| l.scoped_expert_transient_peak(bytes))
    }
}

/// Pure-value local NVMe tier input matching [`SharedDiskBudgetSnapshot`] across KV disk and
/// Honeycomb spill without requiring a direct allocator coupling inside `ResourceLedger`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct LocalNvmeBudgetInput {
    pub(crate) total_quota_bytes: u64,
    pub(crate) kv_disk_quota_bytes: u64,
    pub(crate) honeycomb_quota_bytes: u64,
    pub(crate) kv_disk_committed_bytes: u64,
    pub(crate) honeycomb_committed_bytes: u64,
    pub(crate) kv_disk_used_bytes: u64,
    pub(crate) honeycomb_used_bytes: u64,
    pub(crate) kv_disk_in_flight_bytes: u64,
    pub(crate) honeycomb_in_flight_bytes: u64,
    pub(crate) kv_disk_reclaimable_bytes: Option<u64>,
    pub(crate) honeycomb_reclaimable_bytes: Option<u64>,
    pub(crate) honeycomb_physical_bytes: Option<u64>,
    pub(crate) kv_disk_active_readers: u64,
    pub(crate) honeycomb_active_readers: u64,
    pub(crate) kv_disk_padding_bytes: u64,
    pub(crate) honeycomb_padding_bytes: u64,
    /// Strictly unfenced trailing slab holes eligible for truncation where set. Otherwise falls
    /// back to `honeycomb_physical_bytes - honeycomb_used_bytes`.
    pub(crate) honeycomb_trailing_reclaimable_bytes: Option<u64>,
}

impl LocalNvmeBudgetInput {
    /// Builds a ledger input directly from [`SharedDiskBudgetSnapshot`] and Honeycomb NVMe
    /// slab physical allocation bytes while preserving active reader fences and in-flight transfers.
    pub(crate) fn from_shared_disk_snapshot(
        snap: &SharedDiskBudgetSnapshot,
        honeycomb_physical_bytes: u64,
    ) -> Self {
        Self {
            total_quota_bytes: snap.total_quota_bytes,
            kv_disk_quota_bytes: snap.kv_disk_quota_bytes,
            honeycomb_quota_bytes: snap.honeycomb_quota_bytes,
            kv_disk_committed_bytes: snap.kv_disk_used_bytes,
            honeycomb_committed_bytes: snap.honeycomb_used_bytes,
            kv_disk_used_bytes: snap.kv_disk_used_bytes,
            honeycomb_used_bytes: snap.honeycomb_used_bytes,
            kv_disk_in_flight_bytes: snap.kv_disk_in_flight_bytes,
            honeycomb_in_flight_bytes: snap.honeycomb_in_flight_bytes,
            honeycomb_physical_bytes: Some(honeycomb_physical_bytes),
            kv_disk_active_readers: snap.kv_disk_active_readers,
            honeycomb_active_readers: snap.honeycomb_active_readers,
            ..Default::default()
        }
    }

    /// Builds a ledger input combining [`SharedDiskBudgetSnapshot`] with fine-grained
    /// [`SlabPhysicalAccounting`] (separating logical payload, extent padding, filesystem physical
    /// blocks, outstanding admission commitments, in-flight writes, and shrinkable trailing slots).
    ///
    /// Note that [`SharedDiskBudgetSnapshot::honeycomb_used_bytes`] tracks the hole-inclusive
    /// high-water committed slab footprint. In contrast,
    /// [`SlabPhysicalAccounting::aligned_extent_bytes`] reports the occupied live-slot extents.
    /// Keeping `honeycomb_used_bytes` / `honeycomb_committed_bytes` at
    /// `slab.aligned_extent_bytes` preserves interior holes and trailing shrinkable slots
    /// separately from occupied live payload.
    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "consumed by unified NVMe spill callers alongside SharedDiskBudget wiring"
        )
    )]
    pub(crate) fn from_shared_disk_and_slab(
        snap: &SharedDiskBudgetSnapshot,
        slab: &SlabPhysicalAccounting,
    ) -> Self {
        let reference_slab_bytes = slab.apparent_file_bytes.max(slab.physical_allocated_bytes);
        let extra_sibling_bytes = snap
            .honeycomb_used_bytes
            .saturating_sub(reference_slab_bytes);
        let backed = slab
            .physical_allocated_bytes
            .saturating_add(extra_sibling_bytes);
        let mut input = Self::from_shared_disk_snapshot(snap, backed);
        input.honeycomb_committed_bytes = slab.aligned_extent_bytes;
        input.honeycomb_used_bytes = slab.aligned_extent_bytes;
        input.honeycomb_in_flight_bytes = snap
            .honeycomb_in_flight_bytes
            .max(slab.in_flight_reservation_bytes);
        input.honeycomb_padding_bytes = slab.padding_overhead_bytes;
        input.honeycomb_trailing_reclaimable_bytes = Some(slab.reclaimable_bytes);
        input
    }
}

/// Builder inputs for [`ResourceLedger::record_step_state_layout`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct StepLayoutLedgerInput<'a> {
    pub(crate) domain: PhysicalMemoryDomain,
    pub(crate) layout: &'a StepStateLayout,
    pub(crate) populated_rows: usize,
    pub(crate) active_sessions: usize,
    pub(crate) warm_idle_sessions: usize,
}

/// Builder inputs for [`ResourceLedger::record_progressive_kv_arbitrator`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct ProgressiveKvLedgerInput<'a> {
    /// Owner whose overlay receives these metrics. `None` records the shared base overlay.
    pub(crate) owner: Option<ResourceOwnerId>,
    pub(crate) domain: PhysicalMemoryDomain,
    pub(crate) arbitrator: &'a ProgressiveKvArbitrator,
    pub(crate) config: &'a ProgressiveKvConfig,
    pub(crate) total_expert_logical_bytes: u64,
    pub(crate) populated_tokens: usize,
    /// Actual physical KV bytes backed by the owner's parts where known. `None` falls back to the
    /// arbitrary rung geometry (`kv_bytes_for(physical_tokens)`) for unit-test callers.
    pub(crate) backed_kv_bytes: Option<u64>,
    /// Actual materialized KV bytes owned by live/retained parts where known.
    pub(crate) occupied_kv_bytes: Option<u64>,
    /// Actual reclaimable idle KV bytes where known.
    pub(crate) reclaimable_kv_bytes: Option<u64>,
    /// Whether to derive `ExpertWeights` from the arbitrator's allocation plan. Production calls
    /// this `false` while the real expert store owns `ExpertWeights` through
    /// `record_expert_residency`. Recording the plan on top would bill a logical budget
    /// as physical backing.
    pub(crate) record_expert_weights: bool,
}

#[derive(Clone, Copy, Debug)]
struct CoordinatedPooledKvBudget {
    logical_kv_bytes: u64,
}

/// Builder inputs for [`ResourceLedger::record_coordinated_expert_kv`].
///
/// One ledger transaction publishes both actual pooled KV backing/reclaimability (including
/// shared-GPU CoW owner liveness) and actual routed-expert `ExpertWeights` + staging occupancy from
/// the same [`ProgressiveKvArbitrator`] budget. Physical facts remain authoritative. The arbitrator
/// only supplies the logical KV ceiling and expert model total. Thus no plan budget is billed
/// as physical backing and no category is written twice.
#[derive(Clone, Copy)]
pub(crate) struct CoordinatedExpertKvLedgerInput<'a> {
    pub(crate) owner: Option<ResourceOwnerId>,
    pub(crate) pooled_kv: PooledKvLedgerInput<'a>,
    pub(crate) arbitrator: &'a ProgressiveKvArbitrator,
    pub(crate) config: &'a ProgressiveKvConfig,
    pub(crate) populated_tokens: usize,
    /// Actual routed-expert residency owned by the shared expert store, where present. `None`
    /// leaves expert metrics absent rather than publishing a synthetic zero or budget figure.
    pub(crate) expert: Option<ExpertResidencyLedgerInput>,
    /// Owner overlay under which [`CompactedExpertStore`] tracks its `ExpertWeights` /
    /// `StagingBuffers`, preventing double-counting between `sync_resource_ledger` and coordinated
    /// pooled-KV publication.
    pub(crate) expert_owner: Option<ResourceOwnerId>,
}

/// Authoritative backing geometry and block/cell occupancy summary for [`ResourceLedger::record_pooled_kv`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum PooledKvBackingSummary {
    /// Independently allocated per-part linear KV planes (`fixed + cells * bytes_per_cell`),
    /// where `bytes_per_cell == 0` marks fixed-size or non-linear host parts.
    LinearPerPart {
        fixed_bytes_per_part: u64,
        bytes_per_cell: u64,
    },
    /// Shared GPU Copy-on-Write block pool (`GpuKvBlockPool`), tracking physical slab backing and
    /// deduplicated block references independently of per-sequence logical ceilings.
    PagedCowPool {
        fixed_bytes_per_part: u64,
        bytes_per_block: u64,
        block_tokens: usize,
        slab_backed_bytes: u64,
        usable_blocks: usize,
        in_use_blocks: usize,
        shared_blocks: usize,
        logical_ref_blocks: usize,
        evictable_blocks: usize,
        pending_unpin_blocks: usize,
        reserved_private_blocks: usize,
        transient_cow_blocks: usize,
        /// Unique physical blocks pinned by active CoW handles (owner-pin checks passed).
        active_owner_blocks: Option<usize>,
        /// Unique physical blocks pinned by dormant/recall/retained handles
        /// (owner-pin checks passed).
        dormant_owner_blocks: Option<usize>,
        /// Unique live physical blocks (`active ∪ dormant ∪ transient ∪ pending-unpin`), or `None`
        /// for a pool containing a pin no named owner accounts for.
        owner_live_blocks: Option<usize>,
        /// Unique physical blocks referenced only by the prefix cache
        /// (owner-pin checks passed).
        cache_only_blocks: Option<usize>,
    },
}

/// Authoritative physical backing, logical capacity, occupancy, reclaimability, and transient
/// peak inputs for [`ResourceLedger::record_pooled_kv`].
#[derive(Clone, Copy)]
pub(crate) struct PooledKvLedgerInput<'a> {
    pub(crate) domain: PhysicalMemoryDomain,
    #[allow(
        dead_code,
        reason = "retains pooled CellPool reference beside backing summary"
    )]
    pub(crate) pool: &'a CellPool,
    pub(crate) summary: PooledKvBackingSummary,
    pub(crate) total_parts: usize,
    pub(crate) reclaimable_parts: usize,
    pub(crate) logical_parts_ceiling: usize,
    pub(crate) backed_linear_kv_bytes: u64,
    pub(crate) logical_kv_bytes: u64,
    pub(crate) active_occupied_tokens: u64,
    pub(crate) warm_idle_kv_bytes: u64,
    pub(crate) pending_credit_cells: usize,
    pub(crate) logical_ceiling_cells: usize,
    pub(crate) transient_resize_bytes: u64,
}

/// Builder inputs for [`ResourceLedger::adopt_tier_plan`] and [`ResourceLedger::record_tier_plan`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct TierPlanAdoption<'a> {
    pub(crate) plan: &'a TierPlan,
    pub(crate) dense_bytes: u64,
    pub(crate) kv_bytes: u64,
    pub(crate) device_staging_bytes: u64,
    pub(crate) device_expert_bytes: Option<u64>,
    pub(crate) host_expert_bytes: Option<u64>,
    pub(crate) host_staging_bytes: u64,
}

impl<'a> TierPlanAdoption<'a> {
    pub(crate) const fn for_plan(plan: &'a TierPlan, kv_bytes: u64) -> Self {
        Self {
            plan,
            dense_bytes: 0,
            kv_bytes,
            device_staging_bytes: 0,
            device_expert_bytes: None,
            host_expert_bytes: None,
            host_staging_bytes: 0,
        }
    }
}

/// Builder inputs for [`ResourceLedger::record_cell_pool`].
#[allow(
    dead_code,
    reason = "retained for unit tests comparing legacy CellPool input"
)]
#[derive(Clone, Copy)]
pub(crate) struct CellPoolLedgerInput<'a> {
    pub(crate) domain: PhysicalMemoryDomain,
    pub(crate) pool: &'a CellPool,
    pub(crate) bytes_per_cell: u64,
    pub(crate) logical_ceiling_cells: usize,
    pub(crate) warm_idle_cells: usize,
    pub(crate) outstanding_credit_cells: usize,
    pub(crate) transient_resize_cells: usize,
}

/// Builder inputs for [`ResourceLedger::record_paged_block_pool`].
pub(crate) struct PagedPoolLedgerInput<'a> {
    pub(crate) domain: PhysicalMemoryDomain,
    pub(crate) pool: &'a PagedBlockPool,
    pub(crate) prefix_cache: Option<&'a PrefixBlockCache>,
    pub(crate) bytes_per_block: u64,
    pub(crate) outstanding_credit_blocks: usize,
}

/// Builder inputs for [`ResourceLedger::from_mac_memory`].
#[cfg(any(test, target_os = "macos"))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct MacUnifiedLedgerInput {
    pub(crate) mac: MacMemory,
    pub(crate) dense_weight_bytes: u64,
    pub(crate) experts: Option<ExpertBytes>,
    pub(crate) streaming_experts: bool,
    pub(crate) kv_logical_bytes: u64,
    pub(crate) kv_backed_bytes: u64,
    pub(crate) kv_occupied_bytes: u64,
    pub(crate) workspace_bytes: u64,
    pub(crate) available_bytes: Option<u64>,
}

/// Authoritative topology and runtime inputs for constructing the production [`ResourceLedger`]
/// via [`ResourceLedger::from_production_topology`], keeping physical topology, static capacity,
/// dynamic availability, working-set policy ceilings, and outstanding commitments strictly distinct.
#[derive(Clone, Copy, Debug)]
pub(crate) enum ProductionLedgerTopology<'a> {
    /// Separate host DRAM (`HostFacts`) and discrete GPU VRAM snapshot.
    Discrete {
        facts: &'a HostFacts,
        device_capacity_bytes: u64,
        device_free_bytes: u64,
        device_static_reserve_bytes: u64,
    },
    /// Single unified physical DRAM pool shared by host CPU and integrated accelerator (Apple
    /// Silicon Metal/MLX or NVIDIA Jetson/Tegra). `working_set_ceiling_bytes` bounds accelerator
    /// working sets inside the shared pool and never adds physical capacity.
    Unified {
        facts: &'a HostFacts,
        dynamic_available_bytes: Option<u64>,
        working_set_ceiling_bytes: Option<u64>,
        accelerator_static_reserve_bytes: u64,
    },
}

/// Non-physical-slab KV occupancy, CoW sharing, sidecar/padding, reclaimability, and logical
/// ceiling inputs for [`ResourceLedger::record_pooled_kv_vmm_telemetry`].
///
/// Designed for VMM-backed pooled consumers (`GpuKvBlockPool` / `StepProgressiveKvCoordinator`)
/// whose physical `backed_bytes`, `reserved_va_bytes`, `quarantined_bytes`, and
/// `outstanding_credits` are already owned additively by [`ResourceLedgerVmmHooks`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PooledKvVmmTelemetryInput {
    pub(crate) domain: PhysicalMemoryDomain,
    pub(crate) owner: Option<ResourceOwnerId>,
    pub(crate) logical_ceiling_bytes: u64,
    pub(crate) occupied_bytes: u64,
    pub(crate) sidecar_bytes: u64,
    pub(crate) padding_bytes: u64,
    pub(crate) shared_bytes: u64,
    pub(crate) reclaimable_bytes: u64,
    /// Checked owner-pin live bytes after the caller's shared-slab owner verifier established every
    /// pin. `None` keeps the previous occupancy-minus-reclaimable estimate.
    pub(crate) live_bytes: Option<u64>,
    pub(crate) transient_peak_bytes: u64,
    pub(crate) recurrent_backed_bytes: u64,
    pub(crate) recurrent_logical_bytes: u64,
    pub(crate) recurrent_reclaimable_bytes: u64,
}

/// Authoritative [`ResourceLedger`]-backed implementation of [`VmmAccountingHooks`].
///
/// Binds VMM virtual reservations, admission credits, aggregate `VmmCreditSubdivider` slices,
/// `cuMemCreate` physical commitments, owner-independent quarantine survival, and established
/// physical releases directly onto one shared `Arc<ResourceLedger>`.
#[derive(Clone, Debug)]
pub(crate) struct ResourceLedgerVmmHooks {
    ledger: Arc<ResourceLedger>,
    owner: ResourceOwnerId,
    domain: PhysicalMemoryDomain,
    category: ResourceCategory,
}

impl ResourceLedgerVmmHooks {
    pub(crate) fn new(
        ledger: Arc<ResourceLedger>,
        owner: ResourceOwnerId,
        domain: PhysicalMemoryDomain,
        category: ResourceCategory,
    ) -> Self {
        Self {
            ledger,
            owner,
            domain,
            category,
        }
    }

    pub(crate) fn for_device(
        ledger: Arc<ResourceLedger>,
        owner: ResourceOwnerId,
        category: ResourceCategory,
    ) -> Self {
        let domain = ledger.canonical_device_domain();
        Self::new(ledger, owner, domain, category)
    }

    #[inline]
    pub(crate) fn ledger(&self) -> &Arc<ResourceLedger> {
        &self.ledger
    }

    #[inline]
    pub(crate) const fn owner(&self) -> ResourceOwnerId {
        self.owner
    }

    #[inline]
    pub(crate) const fn domain(&self) -> PhysicalMemoryDomain {
        self.domain
    }

    #[inline]
    pub(crate) const fn category(&self) -> ResourceCategory {
        self.category
    }

    fn check_reservation_match(
        &self,
        reservation: &LedgerReservation,
        op: &str,
    ) -> Result<(), EngError> {
        if !Arc::ptr_eq(&self.ledger, &reservation.ledger) {
            return Err(EngError::BadRequest(format!(
                "cannot {op} LedgerReservation issued by another ResourceLedger"
            )));
        }
        if reservation.owner() != self.owner
            || reservation.domain() != self.domain
            || reservation.category() != self.category
        {
            return Err(EngError::BadRequest(format!(
                "LedgerReservation metadata mismatch for VMM {op} (hook=({}, {}, {}), reservation=({}, {}, {}))",
                self.owner.0,
                self.domain.as_str(),
                self.category.as_str(),
                reservation.owner().0,
                reservation.domain().as_str(),
                reservation.category().as_str(),
            )));
        }
        Ok(())
    }

    /// Adopts an already-admitted [`LedgerReservation`] into a VMM credit token with zero double
    /// reservation (suitable for `VmmCreditSubdivider::from_pre_reserved`).
    pub(crate) fn adopt_reservation(
        &self,
        reservation: LedgerReservation,
    ) -> Result<VmmCreditToken, EngError> {
        self.check_reservation_match(&reservation, "adopt")?;
        self.ledger.adopt_reservation_as_vmm_credit(reservation)
    }

    /// Carves `bytes` out of an active aggregate `parent` [`LedgerReservation`] into a VMM credit
    /// token with zero double reservation.
    pub(crate) fn slice_reservation(
        &self,
        parent: &mut LedgerReservation,
        bytes: u64,
    ) -> Result<VmmCreditToken, EngError> {
        self.check_reservation_match(parent, "slice")?;
        let child = parent
            .split(bytes)
            .map_err(|err| EngError::MemoryPlan(err.to_string()))?;
        self.ledger.adopt_reservation_as_vmm_credit(child)
    }
}

impl VmmAccountingHooks for ResourceLedgerVmmHooks {
    fn reserve_physical(&self, bytes: u64) -> Result<VmmCreditToken, EngError> {
        self.ledger
            .reserve_vmm_credit(self.owner, self.domain, self.category, bytes)
    }

    fn commit_allocated(&self, credit: VmmCreditToken) -> VmmPhysicalToken {
        self.ledger
            .commit_vmm_allocated(self.owner, self.domain, self.category, credit)
    }

    fn mark_quarantined(&self, physical: &VmmPhysicalToken, reason: &'static str) {
        self.ledger.mark_vmm_quarantined(physical, reason);
    }

    fn release_physical(&self, physical: VmmPhysicalToken) {
        self.ledger.release_vmm_physical(physical);
    }

    fn cancel_credit(&self, credit: VmmCreditToken) {
        self.ledger.cancel_vmm_credit(credit);
    }

    fn on_va_reserved(&self, va_bytes: u64, logical_bytes: u64) {
        self.ledger.on_vmm_va_reserved(
            self.owner,
            self.domain,
            self.category,
            va_bytes,
            logical_bytes,
        );
    }

    fn on_va_released(&self, va_bytes: u64, logical_bytes: u64) {
        self.ledger.on_vmm_va_released(
            self.owner,
            self.domain,
            self.category,
            va_bytes,
            logical_bytes,
        );
    }
}

/// Parses a tri-state environment override (`None` for unset/`auto`, `Some(false)` for
/// `0`/`false`/`off`/`no`, `Some(true)` for `1`/`true`/`on`/`yes`) so switches resolve
/// via `env_override.unwrap_or(default_for_qualified_path)`.
pub(crate) fn parse_tristate_switch(
    var_name: &str,
    raw: Option<&str>,
) -> Result<Option<bool>, EngError> {
    crate::env_switch::parse_auto_or_bool(var_name, raw).map_err(EngError::BadRequest)
}

/// Resolves a tri-state user override against the hardware/path qualification default.
/// The default starts `false` during qualification and becomes `true` automatically on
/// qualified hardware/paths while preserving `=0` (`Some(false)`) rollback and `=1`
/// (`Some(true)`) opt-in on unqualified paths.
#[inline]
pub(crate) const fn resolve_qualified_switch(
    env_override: Option<bool>,
    default_for_qualified_path: bool,
) -> bool {
    match env_override {
        Some(explicit) => explicit,
        None => default_for_qualified_path,
    }
}

/// Parses `FIFI_RESOURCE_AUDIT` into a tri-state `Option<bool>` override.
pub(crate) fn parse_resource_audit_override(raw: Option<&str>) -> Result<Option<bool>, EngError> {
    parse_tristate_switch(RESOURCE_AUDIT_ENV, raw)
}

/// Resolves `FIFI_RESOURCE_AUDIT` against `default_for_qualified_path` (`false` until qualified).
pub(crate) fn resource_audit_enabled_for_path(default_for_qualified_path: bool) -> bool {
    let raw = std::env::var(RESOURCE_AUDIT_ENV).ok();
    let env_override = match parse_resource_audit_override(raw.as_deref()) {
        Ok(val) => val,
        Err(err) => {
            eprintln!(
                "resource_ledger: warning: ignoring invalid {RESOURCE_AUDIT_ENV}: {}",
                err.describe()
            );
            None
        }
    };
    resolve_qualified_switch(env_override, default_for_qualified_path)
}

/// Returns `true` for an armed `FIFI_RESOURCE_AUDIT` (`default_for_qualified_path = false`).
pub(crate) fn resource_audit_enabled() -> bool {
    resource_audit_enabled_for_path(false)
}

#[inline]
fn saturating_fetch_add(atom: &AtomicU64, delta: u64) -> u64 {
    let mut cur = atom.load(Ordering::Relaxed);
    loop {
        let next = cur.saturating_add(delta);
        match atom.compare_exchange_weak(cur, next, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => return next,
            Err(actual) => cur = actual,
        }
    }
}

#[inline]
fn saturating_fetch_sub(atom: &AtomicU64, delta: u64) -> u64 {
    let mut cur = atom.load(Ordering::Relaxed);
    loop {
        let next = cur.saturating_sub(delta);
        match atom.compare_exchange_weak(cur, next, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => return next,
            Err(actual) => cur = actual,
        }
    }
}

#[cfg(test)]
mod alloc_probe {
    #![allow(unsafe_code)]

    use std::alloc::{GlobalAlloc, Layout, System};
    use std::cell::Cell;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static ACTIVE_GUARDS: AtomicUsize = AtomicUsize::new(0);

    thread_local! {
        static RECORDING: Cell<bool> = const { Cell::new(false) };
        static ALLOCS: Cell<u64> = const { Cell::new(0) };
        static BYTES: Cell<u64> = const { Cell::new(0) };
    }

    pub(super) struct CountingSystemAlloc;

    // SAFETY: Forwards every allocator call unchanged to `std::alloc::System`, touching only
    // lock-free atomics and `const`-initialized thread-local `Cell` counters on opted-in threads.
    unsafe impl GlobalAlloc for CountingSystemAlloc {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            if ACTIVE_GUARDS.load(Ordering::Relaxed) != 0 {
                let _ = RECORDING.try_with(|rec| {
                    if rec.get() {
                        let _ = ALLOCS.try_with(|c| c.set(c.get().saturating_add(1)));
                        let _ =
                            BYTES.try_with(|b| b.set(b.get().saturating_add(layout.size() as u64)));
                    }
                });
            }
            // SAFETY: Delegated directly to the standard system allocator.
            unsafe { System.alloc(layout) }
        }

        unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
            if ACTIVE_GUARDS.load(Ordering::Relaxed) != 0 {
                let _ = RECORDING.try_with(|rec| {
                    if rec.get() {
                        let _ = ALLOCS.try_with(|c| c.set(c.get().saturating_add(1)));
                        let _ =
                            BYTES.try_with(|b| b.set(b.get().saturating_add(layout.size() as u64)));
                    }
                });
            }
            // SAFETY: Delegated directly to the standard system allocator.
            unsafe { System.alloc_zeroed(layout) }
        }

        unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
            if ACTIVE_GUARDS.load(Ordering::Relaxed) != 0 {
                let _ = RECORDING.try_with(|rec| {
                    if rec.get() {
                        let _ = ALLOCS.try_with(|c| c.set(c.get().saturating_add(1)));
                        let _ = BYTES.try_with(|b| b.set(b.get().saturating_add(new_size as u64)));
                    }
                });
            }
            // SAFETY: Delegated directly to the standard system allocator.
            unsafe { System.realloc(ptr, layout, new_size) }
        }

        unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
            // SAFETY: Delegated directly to the standard system allocator.
            unsafe { System.dealloc(ptr, layout) }
        }
    }

    #[global_allocator]
    static GLOBAL_TEST_ALLOC: CountingSystemAlloc = CountingSystemAlloc;

    pub(super) struct ThreadAllocGuard;

    impl ThreadAllocGuard {
        pub(super) fn start() -> Self {
            RECORDING.with(|r| r.set(false));
            ALLOCS.with(|c| c.set(0));
            BYTES.with(|b| b.set(0));
            ACTIVE_GUARDS.fetch_add(1, Ordering::SeqCst);
            RECORDING.with(|r| r.set(true));
            Self
        }

        pub(super) fn counts(&self) -> (u64, u64) {
            (ALLOCS.with(Cell::get), BYTES.with(Cell::get))
        }
    }

    impl Drop for ThreadAllocGuard {
        fn drop(&mut self) {
            RECORDING.with(|r| r.set(false));
            ACTIVE_GUARDS.fetch_sub(1, Ordering::SeqCst);
        }
    }
}

pub(crate) mod worker_set;

#[cfg(test)]
mod tests {
    use std::hint::black_box;
    use std::time::Instant;

    use super::alloc_probe::ThreadAllocGuard;
    use super::*;
    use crate::family::kv_format::{KvFormat, KvRowShape};
    use crate::family::mem::fill::{CacheFigure, LayerTier};
    use crate::family::mem::phase_residency::{DEFAULT_DECODE_CACHE_FRACTION, ResidencyGeometry};
    use crate::family::step::layout::{KV_INT8_G32, QsaIndexerSpec, SlidingWindow};

    const MIB: u64 = 1 << 20;
    const GIB: u64 = 1 << 30;

    #[test]
    fn unified_memory_never_double_counts_shared_ram_capacity_or_mirrored_views() {
        // 36 GiB Apple Silicon host with 28 GiB Metal recommended working set.
        let mac = MacMemory {
            physical_bytes: 36 * GIB,
            metal_bytes: Some(28 * GIB),
            ceiling_bytes: None,
        };
        let ledger = ResourceLedger::from_mac_memory(MacUnifiedLedgerInput {
            mac,
            dense_weight_bytes: 2 * GIB,
            experts: Some(ExpertBytes {
                total_bytes: 18 * GIB,
                stage_bytes: 512 * MIB,
            }),
            streaming_experts: true,
            kv_logical_bytes: 8 * GIB,
            kv_backed_bytes: 2 * GIB,
            kv_occupied_bytes: 512 * MIB,
            workspace_bytes: 256 * MIB,
            available_bytes: Some(26 * GIB),
        })
        .unwrap();

        let snap = ledger.snapshot();
        // Physical pool capacity is strictly 36 GiB (never 36 + 28 = 64 GiB).
        assert_eq!(snap.topology.total_physical_capacity_bytes(), 36 * GIB);
        assert_eq!(snap.topology.accelerator_budget_bytes(), 28 * GIB);
        assert_eq!(
            snap.domain(PhysicalMemoryDomain::DiscreteDevice),
            ResourceMetrics::default()
        );
        assert_eq!(
            snap.domain(PhysicalMemoryDomain::HostRam),
            ResourceMetrics::default()
        );

        let eff = snap.effective_physical;
        let expected_backed = 2 * GIB + 512 * MIB + 2 * GIB + 256 * MIB;
        assert_eq!(eff.backed_bytes, expected_backed);
        assert_eq!(eff.logical_bytes, 2 * GIB + 18 * GIB + 8 * GIB + 256 * MIB);
        // Budget is min(host_budget(36 GiB)=30 GiB, metal=28 GiB) = 28 GiB -> 8 GiB static reserve.
        assert_eq!(eff.static_reserve_bytes, 8 * GIB);
        assert_eq!(
            eff.external_usage_bytes,
            (36 * GIB) - (26 * GIB) - expected_backed
        );

        // Now simulate a Tegra/Metal cross-platform probe that mirrors the same zero-copy dense
        // weights (4 GiB) and OS reserve (2 GiB) into both HostRam and DiscreteDevice on Unified.
        let tegra = ResourceLedger::unified(16 * GIB, None);
        let zero_copy_dense = ResourceMetrics {
            logical_bytes: 4 * GIB,
            backed_bytes: 4 * GIB,
            occupied_bytes: 4 * GIB,
            live_bytes: 4 * GIB,
            peak_live_bytes: 4 * GIB,
            ..ResourceMetrics::default()
        };
        tegra.set_category(
            PhysicalMemoryDomain::HostRam,
            ResourceCategory::DenseWeights,
            zero_copy_dense,
        );
        tegra.set_category(
            PhysicalMemoryDomain::DiscreteDevice,
            ResourceCategory::DenseWeights,
            zero_copy_dense,
        );
        tegra.set_domain_overhead(PhysicalMemoryDomain::HostRam, 2 * GIB, GIB);
        tegra.set_domain_overhead(PhysicalMemoryDomain::DiscreteDevice, 2 * GIB, GIB);

        let tegra_snap = tegra.snapshot();
        assert_eq!(
            tegra_snap.topology.total_physical_capacity_bytes(),
            16 * GIB
        );
        assert_eq!(
            tegra_snap.effective_physical.backed_bytes,
            4 * GIB,
            "mirrored zero-copy host + device views on unified memory must count physical RAM once"
        );
        assert_eq!(tegra_snap.effective_physical.static_reserve_bytes, 2 * GIB);
        assert_eq!(tegra_snap.effective_physical.external_usage_bytes, GIB);
    }

    #[test]
    fn mac_startup_coordinates_one_pool_before_serving() {
        // Keep process-global overrides isolated from other tests.
        use crate::family::mem::{HOST_LEDGER_VAR, HOST_LEDGER_WORKER_GRANT_ENV};
        let name = std::thread::current().name().unwrap().to_owned();
        if std::env::var("MAC_STARTUP_TEST").as_deref() != Ok(&name) {
            let dir = tempfile::tempdir().unwrap();
            for mode in ["on", "off", "malformed"] {
                let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
                cmd.args(["--exact", &name, "--test-threads=1"])
                    .env("MAC_STARTUP_TEST", &name)
                    .env("XDG_RUNTIME_DIR", dir.path())
                    .env(HOST_LEDGER_VAR, if mode == "off" { "0" } else { "1" })
                    .env_remove(HOST_LEDGER_WORKER_GRANT_ENV);
                if mode == "malformed" {
                    cmd.env(HOST_LEDGER_WORKER_GRANT_ENV, "invalid");
                }
                let out = cmd.output().unwrap();
                assert!(
                    out.status.success()
                        && String::from_utf8_lossy(&out.stdout).contains("1 passed"),
                    "{mode}: {}",
                    String::from_utf8_lossy(&out.stdout)
                );
            }
            return;
        }
        let mac = MacMemory {
            physical_bytes: 36 * GIB,
            metal_bytes: Some(12 * GIB),
            ceiling_bytes: None,
        };
        let open =
            |bytes| ResourceLedger::from_mac_option(Some(mac), None, bytes, None, false, 0, 0);
        if std::env::var_os(HOST_LEDGER_WORKER_GRANT_ENV).is_some() {
            assert!(open(GIB).is_err());
            return;
        }
        let first = open(8 * GIB).unwrap();
        if !HostLedger::enabled() {
            assert!(!first.has_cross_process_ledger());
            assert!(open(8 * GIB).is_ok());
            return;
        }
        assert!(first.has_cross_process_ledger());
        assert!(open(5 * GIB).is_err());
        let other = open(4 * GIB).unwrap();
        assert_eq!(first.domain_headroom(PhysicalMemoryDomain::HostRam), 0);
        drop(first);
        assert_eq!(
            other.domain_headroom(PhysicalMemoryDomain::DiscreteDevice),
            8 * GIB
        );
    }

    #[test]
    fn from_mac_option_applies_metal_override_and_falls_back_to_host_arc() {
        if !crate::test_support::enter_without_host_ledger(
            "family::mem::resource_ledger::tests::from_mac_option_applies_metal_override_and_falls_back_to_host_arc",
        ) {
            return;
        }
        let mac = MacMemory {
            physical_bytes: 36 * GIB,
            metal_bytes: None,
            ceiling_bytes: None,
        };
        let ledger = ResourceLedger::from_mac_option(
            Some(mac),
            Some(28 * GIB),
            2 * GIB,
            Some(ExpertBytes {
                total_bytes: 18 * GIB,
                stage_bytes: 512 * MIB,
            }),
            true,
            256 * MIB,
            128 * MIB,
        )
        .unwrap();
        let snap = ledger.snapshot();
        assert_eq!(snap.topology.total_physical_capacity_bytes(), 36 * GIB);
        assert_eq!(snap.topology.accelerator_budget_bytes(), 28 * GIB);
        assert_eq!(
            snap.domain(PhysicalMemoryDomain::DiscreteDevice),
            ResourceMetrics::default()
        );
        assert_eq!(
            snap.domain(PhysicalMemoryDomain::HostRam),
            ResourceMetrics::default()
        );
        assert_eq!(
            snap.effective_physical.backed_bytes,
            2 * GIB + 512 * MIB + 256 * MIB + 128 * MIB
        );

        let fallback =
            ResourceLedger::from_mac_option(None, Some(28 * GIB), 0, None, false, 0, 0).unwrap();
        let fallback_snap = fallback.snapshot();
        let unified = fallback_snap.domain(PhysicalMemoryDomain::UnifiedMemory);
        if fallback_snap.topology.is_unified() {
            // On unified-memory hosts, host_arc() populates live OS static_reserve/external_usage.
            assert_eq!(unified.backed_bytes, 0);
            assert_eq!(unified.occupied_bytes, 0);
            assert_eq!(unified.live_bytes, 0);
            assert_eq!(unified.outstanding_credits, 0);
        } else {
            assert_eq!(unified, ResourceMetrics::default());
        }
    }

    #[test]
    fn discrete_topology_sums_separate_device_and_host_pools_and_separates_savings_classes() {
        let receipt = TierReceipt::from_layers(
            (24 * GIB, 2 * GIB),
            3 * GIB,
            256,
            &[LayerTier {
                slots: 200,
                slot_bytes: 2 * MIB,
            }; 20],
            256 * MIB,
        )
        .with_cache(CacheFigure {
            cells: 32_768,
            bytes: 2 * GIB,
        });

        let ledger = ResourceLedger::from_tier_receipt(&receipt, 64 * GIB, GIB, 8 * GIB);
        let baseline = ledger.snapshot();
        assert_eq!(
            baseline.topology.total_physical_capacity_bytes(),
            24 * GIB + 64 * GIB
        );
        let dev_before = baseline.domain(PhysicalMemoryDomain::DiscreteDevice);
        let host_before = baseline.domain(PhysicalMemoryDomain::HostRam);
        assert_eq!(
            dev_before.backed_bytes,
            3 * GIB + (20 * 200 * 2 * MIB) + 2 * GIB
        );
        assert_eq!(host_before.backed_bytes, 256 * MIB);
        assert_eq!(
            baseline.effective_physical.backed_bytes,
            dev_before.backed_bytes + host_before.backed_bytes
        );

        // Simulate baseline contiguous KV resize transient spike + static recurrent reserve,
        // then compare against virtualized candidate with smaller backed KV, lower reserve, and
        // zero transient copy peak.
        let before = ResourceMetrics {
            logical_bytes: 8 * GIB,
            backed_bytes: 4 * GIB,
            occupied_bytes: GIB,
            outstanding_credits: 512 * MIB,
            static_reserve_bytes: 2 * GIB,
            transient_peak_bytes: 4 * GIB,
            ..ResourceMetrics::default()
        };
        let after = ResourceMetrics {
            logical_bytes: 8 * GIB,
            backed_bytes: GIB,
            occupied_bytes: GIB,
            outstanding_credits: 256 * MIB,
            static_reserve_bytes: GIB,
            transient_peak_bytes: 0,
            ..ResourceMetrics::default()
        };
        let attr = ResourceSavingsAttribution::compare(&before, &after);
        assert_eq!(attr.reclaimed_physical_backed_bytes, 3 * GIB);
        assert_eq!(attr.released_admission_reserve_bytes, GIB + 256 * MIB);
        assert_eq!(attr.avoided_transient_peak_bytes, 4 * GIB);
        assert_eq!(
            attr.net_envelope_reduction_bytes,
            (3 * GIB) + (GIB + 256 * MIB) + (4 * GIB)
        );
    }

    #[test]
    fn builders_derive_exact_metrics_from_step_layout_arbitrator_cell_pool_and_cow_blocks() {
        // 1. StepStateLayout with global QSA visit, sliding-window visit, and DeltaNet state.
        let swa = SlidingWindow::new(512, 128, 640).expect("swa");
        let qsa = QsaIndexerSpec::new(64, 128).expect("qsa");
        let shape = KvRowShape {
            heads_kv: 2,
            head_dim: 128,
        };
        let layout = StepStateLayout::builder(8_192)
            .recurrent(4, 384, 4_096)
            .extra_fixed_bytes(1_024)
            .push_attention(
                crate::family::step::layout::AttentionSpec::uniform(KV_INT8_G32, shape, None)
                    .with_indexer(qsa),
            )
            .attention_uniform(1, KvFormat::F16, shape, Some(swa))
            .finalize()
            .expect("layout");

        let ledger = ResourceLedger::discrete(24 * GIB, 64 * GIB);
        ledger
            .record_step_state_layout(StepLayoutLedgerInput {
                domain: PhysicalMemoryDomain::DiscreteDevice,
                layout: &layout,
                populated_rows: 2_048,
                active_sessions: 2,
                warm_idle_sessions: 1,
            })
            .expect("record step layout");
        let snap = ledger.snapshot();
        let swa_m = snap.category(
            PhysicalMemoryDomain::DiscreteDevice,
            ResourceCategory::SlidingWindowKv,
        );
        // SWA ring physical rows = 640 while logical rows = 8192 -> virtualization savings > 0!
        assert!(
            swa_m.logical_bytes > swa_m.backed_bytes,
            "SWA ring virtualizes 8192 logical rows in 640 physical rows: {swa_m:?}"
        );
        assert!(swa_m.reclaimable_bytes > 0);
        let rec_m = snap.category(
            PhysicalMemoryDomain::DiscreteDevice,
            ResourceCategory::RecurrentState,
        );
        assert!(rec_m.occupied_bytes > 0 && rec_m.reclaimable_bytes > 0);

        // 2. ProgressiveKvArbitrator: logical 64K vs initial 4K physical rung.
        let p_cfg = ProgressiveKvConfig {
            logical_max_tokens: 65_536,
            fixed_kv_base_bytes: 16 * MIB,
            kv_bytes_per_token: 16_384,
            total_arbitrable_bytes: 4 * GIB,
            initial_physical_tokens: 4_096,
            block_tokens: 128,
            growth_headroom_tokens: 256,
            growth_step_tokens: None,
        };
        let geom = ResidencyGeometry::uniform(16, 128, 256 * MIB, 3 * GIB).expect("geom");
        let total_experts = geom.total_expert_bytes();
        let arb = ProgressiveKvArbitrator::new(p_cfg.clone(), geom, DEFAULT_DECODE_CACHE_FRACTION)
            .expect("arb");
        ledger.record_progressive_kv_arbitrator(ProgressiveKvLedgerInput {
            owner: None,
            domain: PhysicalMemoryDomain::DiscreteDevice,
            arbitrator: &arb,
            config: &p_cfg,
            total_expert_logical_bytes: total_experts,
            populated_tokens: 1_024,
            backed_kv_bytes: None,
            occupied_kv_bytes: None,
            reclaimable_kv_bytes: None,
            record_expert_weights: true,
        });
        let p_snap = ledger.snapshot();
        let kv_m = p_snap.category(
            PhysicalMemoryDomain::DiscreteDevice,
            ResourceCategory::GlobalKv,
        );
        assert_eq!(
            kv_m.virtualization_savings_bytes(),
            arb.saved_vs_fixed_bytes()
        );
        let exp_m = p_snap.category(
            PhysicalMemoryDomain::DiscreteDevice,
            ResourceCategory::ExpertWeights,
        );
        assert_eq!(
            exp_m.reclaimable_bytes,
            arb.current_allocation().cache_bytes
        );

        // 3. CellPool with active + warm-idle leases, credits, and transient resize peak.
        let cpool = CellPool::new(16_384);
        let _active_lease = cpool.lease(4_096).expect("active");
        let _idle_lease = cpool.lease(2_048).expect("idle");
        ledger.record_cell_pool(CellPoolLedgerInput {
            domain: PhysicalMemoryDomain::DiscreteDevice,
            pool: &cpool,
            bytes_per_cell: 4_096,
            logical_ceiling_cells: 65_536,
            warm_idle_cells: 2_048,
            outstanding_credit_cells: 1_024,
            transient_resize_cells: 6_144,
        });
        let c_snap = ledger.snapshot();
        let c_kv = c_snap.category(
            PhysicalMemoryDomain::DiscreteDevice,
            ResourceCategory::GlobalKv,
        );
        assert_eq!(c_kv.backed_bytes, 16_384 * 4_096);
        assert_eq!(c_kv.occupied_bytes, 4_096 * 4_096);
        assert_eq!(c_kv.reclaimable_bytes, 2_048 * 4_096);
        assert_eq!(c_kv.outstanding_credits, 1_024 * 4_096);
        assert_eq!(c_kv.transient_peak_bytes, 6_144 * 4_096);

        // 4. PagedBlockPool CoW fork: shared_bytes reflects refcount >= 2 physical blocks.
        let mut bpool = PagedBlockPool::new(65).expect("bpool");
        let parent = bpool.allocate(4).expect("alloc 4");
        let fork = bpool
            .fork_sequence(&parent, 4 * 128, 128)
            .expect("cow fork");
        assert_eq!(fork.child_blocks.len(), 4);
        ledger.record_paged_block_pool(PagedPoolLedgerInput {
            domain: PhysicalMemoryDomain::DiscreteDevice,
            pool: &bpool,
            prefix_cache: None,
            bytes_per_block: 65_536,
            outstanding_credit_blocks: 2,
        });
        let b_snap = ledger.snapshot();
        let b_kv = b_snap.category(
            PhysicalMemoryDomain::DiscreteDevice,
            ResourceCategory::GlobalKv,
        );
        assert_eq!(b_kv.occupied_bytes, 4 * 65_536);
        assert_eq!(b_kv.shared_bytes, 4 * 65_536);
        assert_eq!(b_kv.outstanding_credits, 2 * 65_536);
    }

    #[test]
    fn progressive_kv_arbitrator_ledger_keeps_actual_physical_backing_distinct_from_rung_ceiling() {
        let ledger = ResourceLedger::discrete(24 * GIB, 64 * GIB);
        let cfg = ProgressiveKvConfig {
            logical_max_tokens: 65_536,
            fixed_kv_base_bytes: 16 * MIB,
            kv_bytes_per_token: 16_384,
            total_arbitrable_bytes: 4 * GIB,
            initial_physical_tokens: 4_096,
            block_tokens: 128,
            growth_headroom_tokens: 256,
            growth_step_tokens: None,
        };
        let geom = ResidencyGeometry::uniform(16, 128, 256 * MIB, 3 * GIB).expect("geom");
        let total_experts = geom.total_expert_bytes();
        let arb = ProgressiveKvArbitrator::new(cfg.clone(), geom, DEFAULT_DECODE_CACHE_FRACTION)
            .expect("arb");
        let actual_backed = 7 * MIB;
        let actual_occupied = 3 * MIB;
        let actual_reclaimable = MIB;
        ledger.record_progressive_kv_arbitrator(ProgressiveKvLedgerInput {
            owner: None,
            domain: PhysicalMemoryDomain::DiscreteDevice,
            arbitrator: &arb,
            config: &cfg,
            total_expert_logical_bytes: total_experts,
            populated_tokens: 1_024,
            backed_kv_bytes: Some(actual_backed),
            occupied_kv_bytes: Some(actual_occupied),
            reclaimable_kv_bytes: Some(actual_reclaimable),
            record_expert_weights: true,
        });
        let snap = ledger.snapshot();
        let kv = snap.category(
            PhysicalMemoryDomain::DiscreteDevice,
            ResourceCategory::GlobalKv,
        );
        assert_eq!(kv.backed_bytes, actual_backed);
        assert_eq!(kv.logical_bytes, cfg.kv_bytes_for(cfg.logical_max_tokens));
        assert_eq!(kv.occupied_bytes, actual_occupied);
        assert_eq!(kv.live_bytes, actual_occupied);
        assert_eq!(kv.reclaimable_bytes, actual_reclaimable);
        let experts = snap.category(
            PhysicalMemoryDomain::DiscreteDevice,
            ResourceCategory::ExpertWeights,
        );
        assert_eq!(experts.backed_bytes, arb.current_allocation().total_bytes());
    }

    #[test]
    fn coordinated_expert_kv_publishes_actual_backing_once_and_preserves_shared_cow_metrics() {
        let ledger = ResourceLedger::discrete(24 * GIB, 64 * GIB);
        let cfg = ProgressiveKvConfig {
            logical_max_tokens: 65_536,
            fixed_kv_base_bytes: 16 * MIB,
            kv_bytes_per_token: 16_384,
            total_arbitrable_bytes: 4 * GIB,
            initial_physical_tokens: 4_096,
            block_tokens: 128,
            growth_headroom_tokens: 256,
            growth_step_tokens: None,
        };
        let geom = ResidencyGeometry::uniform(16, 128, 256 * MIB, 3 * GIB).expect("geom");
        let arb = ProgressiveKvArbitrator::new(cfg.clone(), geom, DEFAULT_DECODE_CACHE_FRACTION)
            .expect("arb");
        let pool = CellPool::new(16_384);
        let summary = PooledKvBackingSummary::PagedCowPool {
            fixed_bytes_per_part: 2 * MIB,
            bytes_per_block: 64 * 1024,
            block_tokens: 128,
            slab_backed_bytes: 8 * MIB,
            usable_blocks: 128,
            in_use_blocks: 64,
            shared_blocks: 16,
            logical_ref_blocks: 96,
            evictable_blocks: 24,
            pending_unpin_blocks: 2,
            reserved_private_blocks: 0,
            transient_cow_blocks: 0,
            active_owner_blocks: Some(32),
            dormant_owner_blocks: Some(16),
            owner_live_blocks: Some(48),
            cache_only_blocks: Some(8),
        };
        let occ = crate::expert_tier::LayerOccupancySnapshot {
            resident_bytes: 512 * MIB,
            staging_bytes: 32 * MIB,
            draining_bytes: 0,
            poisoned_bytes: 0,
            pinned_live_bytes: 384 * MIB,
            reclaimable_bytes: 128 * MIB,
            resident_blocks: 128,
            ..crate::expert_tier::LayerOccupancySnapshot::default()
        };
        ledger.record_coordinated_expert_kv(CoordinatedExpertKvLedgerInput {
            owner: None,
            pooled_kv: PooledKvLedgerInput {
                domain: PhysicalMemoryDomain::DiscreteDevice,
                pool: &pool,
                summary,
                total_parts: 2,
                reclaimable_parts: 1,
                logical_parts_ceiling: 2,
                backed_linear_kv_bytes: 0,
                logical_kv_bytes: 0,
                active_occupied_tokens: 0,
                warm_idle_kv_bytes: 0,
                pending_credit_cells: 0,
                logical_ceiling_cells: 131_072,
                transient_resize_bytes: 0,
            },
            arbitrator: &arb,
            config: &cfg,
            populated_tokens: 1_024,
            expert: Some(ExpertResidencyLedgerInput {
                logical_expert_bytes: 2 * GIB,
                occupancy: occ,
                device_staging_bytes: 0,
                device_staging_reclaimable_bytes: 0,
                host_pinned_expert_bytes: 256 * MIB,
                host_pinned_staging_bytes: 16 * MIB,
                host_pageable_staging_bytes: 0,
                transient_migration_bytes: 0,
                adopt_preallocated: false,
            }),
            expert_owner: None,
        });
        let snap = ledger.snapshot();
        let kv = snap.category(
            PhysicalMemoryDomain::DiscreteDevice,
            ResourceCategory::GlobalKv,
        );
        assert_eq!(kv.backed_bytes, 8 * MIB);
        assert_eq!(kv.occupied_bytes, 4 * MIB);
        assert_eq!(kv.live_bytes, 3 * MIB);
        assert_eq!(kv.shared_bytes, MIB);
        assert_eq!(kv.reclaimable_bytes, 3 * MIB / 2);
        assert_eq!(kv.logical_bytes, cfg.kv_bytes_for(cfg.logical_max_tokens));

        let experts = snap.category(
            PhysicalMemoryDomain::DiscreteDevice,
            ResourceCategory::ExpertWeights,
        );
        assert_eq!(experts.backed_bytes, 512 * MIB);
        assert_eq!(experts.occupied_bytes, 512 * MIB);
        assert_eq!(experts.live_bytes, 384 * MIB);
        assert_eq!(experts.reclaimable_bytes, 128 * MIB);
        assert_eq!(
            experts.logical_bytes,
            (2 * GIB).max(arb.total_expert_logical_bytes())
        );
        assert_eq!(
            snap.category(
                PhysicalMemoryDomain::DiscreteDevice,
                ResourceCategory::StagingBuffers,
            )
            .backed_bytes,
            32 * MIB
        );
        assert_eq!(
            snap.category(
                PhysicalMemoryDomain::HostRam,
                ResourceCategory::ExpertWeights,
            )
            .pinned_bytes,
            256 * MIB
        );
        assert_eq!(
            snap.category(
                PhysicalMemoryDomain::HostRam,
                ResourceCategory::StagingBuffers,
            )
            .pinned_bytes,
            16 * MIB
        );
        assert_eq!(
            snap.domain(PhysicalMemoryDomain::DiscreteDevice)
                .committed_physical_bytes(),
            (8 + 4 + 512 + 32) * MIB,
            "KV and actual experts publish once each with no synthetic plan overlay"
        );
        assert_eq!(
            snap.domain(PhysicalMemoryDomain::HostRam)
                .committed_physical_bytes(),
            (256 + 16) * MIB
        );
    }

    #[test]
    fn coordinated_expert_kv_on_unified_counts_host_pinned_once() {
        let ledger = ResourceLedger::unified(32 * GIB, Some(24 * GIB));
        let cfg = ProgressiveKvConfig {
            logical_max_tokens: 65_536,
            fixed_kv_base_bytes: 16 * MIB,
            kv_bytes_per_token: 16_384,
            total_arbitrable_bytes: 4 * GIB,
            initial_physical_tokens: 4_096,
            block_tokens: 128,
            growth_headroom_tokens: 256,
            growth_step_tokens: None,
        };
        let geom = ResidencyGeometry::uniform(16, 128, 256 * MIB, 3 * GIB).expect("geom");
        let arb = ProgressiveKvArbitrator::new(cfg.clone(), geom, DEFAULT_DECODE_CACHE_FRACTION)
            .expect("arb");
        let pool = CellPool::new(16_384);
        let summary = PooledKvBackingSummary::PagedCowPool {
            fixed_bytes_per_part: 2 * MIB,
            bytes_per_block: 64 * 1024,
            block_tokens: 128,
            slab_backed_bytes: 8 * MIB,
            usable_blocks: 128,
            in_use_blocks: 64,
            shared_blocks: 16,
            logical_ref_blocks: 96,
            evictable_blocks: 24,
            pending_unpin_blocks: 2,
            reserved_private_blocks: 0,
            transient_cow_blocks: 0,
            active_owner_blocks: Some(32),
            dormant_owner_blocks: Some(16),
            owner_live_blocks: Some(48),
            cache_only_blocks: Some(8),
        };
        let occ = crate::expert_tier::LayerOccupancySnapshot {
            resident_bytes: 512 * MIB,
            staging_bytes: 32 * MIB,
            draining_bytes: 0,
            poisoned_bytes: 0,
            pinned_live_bytes: 384 * MIB,
            reclaimable_bytes: 128 * MIB,
            resident_blocks: 128,
            ..crate::expert_tier::LayerOccupancySnapshot::default()
        };
        ledger.record_coordinated_expert_kv(CoordinatedExpertKvLedgerInput {
            owner: None,
            pooled_kv: PooledKvLedgerInput {
                domain: PhysicalMemoryDomain::DiscreteDevice,
                pool: &pool,
                summary,
                total_parts: 2,
                reclaimable_parts: 1,
                logical_parts_ceiling: 2,
                backed_linear_kv_bytes: 0,
                logical_kv_bytes: 0,
                active_occupied_tokens: 0,
                warm_idle_kv_bytes: 0,
                pending_credit_cells: 0,
                logical_ceiling_cells: 131_072,
                transient_resize_bytes: 0,
            },
            arbitrator: &arb,
            config: &cfg,
            populated_tokens: 1_024,
            expert: Some(ExpertResidencyLedgerInput {
                logical_expert_bytes: 2 * GIB,
                occupancy: occ,
                device_staging_bytes: 0,
                device_staging_reclaimable_bytes: 0,
                host_pinned_expert_bytes: 256 * MIB,
                host_pinned_staging_bytes: 16 * MIB,
                host_pageable_staging_bytes: 0,
                transient_migration_bytes: 0,
                adopt_preallocated: false,
            }),
            expert_owner: None,
        });
        let snap = ledger.snapshot();
        assert_eq!(
            snap.domain(PhysicalMemoryDomain::DiscreteDevice)
                .committed_physical_bytes(),
            0
        );
        assert_eq!(
            snap.domain(PhysicalMemoryDomain::HostRam)
                .committed_physical_bytes(),
            0
        );
        let unified = snap.domain(PhysicalMemoryDomain::UnifiedMemory);
        assert_eq!(
            unified.committed_physical_bytes(),
            (8 + 4 + 512 + 256 + 32 + 16) * MIB,
            "host-pinned experts/staging share UnifiedMemory and are charged once"
        );
        assert_eq!(unified.pinned_bytes, (256 + 16) * MIB);
        let expert_metrics = snap.category(
            PhysicalMemoryDomain::UnifiedMemory,
            ResourceCategory::ExpertWeights,
        );
        assert_eq!(expert_metrics.backed_bytes, (512 + 256) * MIB);
        assert_eq!(expert_metrics.live_bytes, (384 + 256) * MIB);
        assert_eq!(
            snap.category(
                PhysicalMemoryDomain::UnifiedMemory,
                ResourceCategory::GlobalKv,
            )
            .shared_bytes,
            MIB
        );
        assert_eq!(
            snap.effective_physical.committed_physical_bytes(),
            unified.committed_physical_bytes()
        );
    }

    #[test]
    fn coordinated_expert_kv_uses_expert_owner_overlay_without_double_counting() {
        let ledger = ResourceLedger::discrete(24 * GIB, 64 * GIB);
        let expert_owner =
            ledger.register_owner(ResourceOwnerKind::ExpertPool, "compacted_expert_store");
        let kv_owner = ledger.register_owner(ResourceOwnerKind::PagedKv, "pooled_kv");
        let cfg = ProgressiveKvConfig {
            logical_max_tokens: 65_536,
            fixed_kv_base_bytes: 16 * MIB,
            kv_bytes_per_token: 16_384,
            total_arbitrable_bytes: 4 * GIB,
            initial_physical_tokens: 4_096,
            block_tokens: 128,
            growth_headroom_tokens: 256,
            growth_step_tokens: None,
        };
        let geom = ResidencyGeometry::uniform(16, 128, 256 * MIB, 3 * GIB).expect("geom");
        let arb = ProgressiveKvArbitrator::new(cfg.clone(), geom, DEFAULT_DECODE_CACHE_FRACTION)
            .expect("arb");
        let pool = CellPool::new(16_384);
        let occ = crate::expert_tier::LayerOccupancySnapshot {
            resident_bytes: 512 * MIB,
            staging_bytes: 32 * MIB,
            pinned_live_bytes: 384 * MIB,
            reclaimable_bytes: 128 * MIB,
            resident_blocks: 128,
            ..crate::expert_tier::LayerOccupancySnapshot::default()
        };
        let expert_in = ExpertResidencyLedgerInput {
            logical_expert_bytes: 2 * GIB,
            occupancy: occ,
            device_staging_bytes: 0,
            device_staging_reclaimable_bytes: 0,
            host_pinned_expert_bytes: 256 * MIB,
            host_pinned_staging_bytes: 16 * MIB,
            host_pageable_staging_bytes: 8 * MIB,
            transient_migration_bytes: 0,
            adopt_preallocated: false,
        };
        ledger.record_expert_residency_for_owner(Some(expert_owner), expert_in);
        ledger.record_coordinated_expert_kv(CoordinatedExpertKvLedgerInput {
            owner: Some(kv_owner),
            pooled_kv: PooledKvLedgerInput {
                domain: PhysicalMemoryDomain::DiscreteDevice,
                pool: &pool,
                summary: PooledKvBackingSummary::LinearPerPart {
                    fixed_bytes_per_part: 2 * MIB,
                    bytes_per_cell: 16_384,
                },
                total_parts: 1,
                reclaimable_parts: 0,
                logical_parts_ceiling: 1,
                backed_linear_kv_bytes: 8 * MIB,
                logical_kv_bytes: 8 * MIB,
                active_occupied_tokens: 256,
                warm_idle_kv_bytes: 0,
                pending_credit_cells: 0,
                logical_ceiling_cells: 131_072,
                transient_resize_bytes: 0,
            },
            arbitrator: &arb,
            config: &cfg,
            populated_tokens: 1_024,
            expert: Some(expert_in),
            expert_owner: Some(expert_owner),
        });
        let snap = ledger.snapshot();
        assert_eq!(
            snap.category(
                PhysicalMemoryDomain::DiscreteDevice,
                ResourceCategory::ExpertWeights,
            )
            .backed_bytes,
            512 * MIB,
            "coordinated publish must update expert_owner rather than adding a snapshot overlay"
        );
        assert_eq!(
            snap.category(
                PhysicalMemoryDomain::HostRam,
                ResourceCategory::StagingBuffers,
            )
            .backed_bytes,
            (16 + 8) * MIB
        );
        ledger.remove_owner_overlay(expert_owner);
        let after = ledger.snapshot();
        assert_eq!(
            after
                .category(
                    PhysicalMemoryDomain::DiscreteDevice,
                    ResourceCategory::ExpertWeights,
                )
                .backed_bytes,
            0
        );
        assert_eq!(
            after
                .category(
                    PhysicalMemoryDomain::DiscreteDevice,
                    ResourceCategory::GlobalKv,
                )
                .backed_bytes,
            8 * MIB
        );
    }

    #[test]
    fn audit_receipt_switch_parses_cleanly_and_emits_structured_json_schema() {
        let ledger = ResourceLedger::discrete(24 * GIB, 64 * GIB);
        ledger.set_category(
            PhysicalMemoryDomain::DiscreteDevice,
            ResourceCategory::DenseWeights,
            ResourceMetrics {
                logical_bytes: 4 * GIB,
                backed_bytes: 4 * GIB,
                occupied_bytes: 4 * GIB,
                live_bytes: 4 * GIB,
                peak_live_bytes: 4 * GIB,
                ..ResourceMetrics::default()
            },
        );

        assert_eq!(
            ledger
                .maybe_format_audit_receipt_with_env("e1", "startup", None)
                .unwrap(),
            None
        );
        assert_eq!(
            ledger
                .maybe_format_audit_receipt_with_env("e1", "startup", Some("0"))
                .unwrap(),
            None
        );
        assert!(
            ledger
                .maybe_format_audit_receipt_with_env("e1", "startup", Some("bogus"))
                .is_err()
        );

        // Verify tri-state Option<bool> resolution across unqualified (default=false) and
        // qualified (default=true) paths, including explicit =0 rollback on qualified targets.
        let unset_override = parse_resource_audit_override(None).unwrap();
        let auto_override = parse_resource_audit_override(Some("auto")).unwrap();
        let force_off = parse_resource_audit_override(Some("0")).unwrap();
        let force_on = parse_resource_audit_override(Some("1")).unwrap();
        assert_eq!(unset_override, None);
        assert_eq!(auto_override, None);
        assert_eq!(force_off, Some(false));
        assert_eq!(force_on, Some(true));
        assert!(!resolve_qualified_switch(unset_override, false));
        assert!(resolve_qualified_switch(unset_override, true));
        assert!(
            !resolve_qualified_switch(force_off, true),
            "explicit =0 must roll back even on a qualified default-on path"
        );
        assert!(
            resolve_qualified_switch(force_on, false),
            "explicit =1 must opt in even on an unqualified default-off path"
        );

        let raw = ledger
            .maybe_format_audit_receipt_with_env("e1", "startup", Some("1"))
            .unwrap()
            .expect("armed");
        let doc: Value = serde_json::from_str(&raw).expect("valid json");
        assert_eq!(doc["schema_version"], RESOURCE_AUDIT_SCHEMA);
        assert_eq!(doc["engine"], "e1");
        assert_eq!(doc["stage"], "startup");
        assert_eq!(doc["topology"]["mode"], "discrete");
        assert_eq!(doc["effective_physical"]["backed_bytes"], 4 * GIB);
    }

    /// The run of the hot path that the two tests below measure: one snapshot per twelve
    /// updates, 130,000 operations in total.
    const HOT_PATH_UPDATE_ITERS: u64 = 120_000;
    const HOT_PATH_SNAPSHOT_STRIDE: u64 = 12;

    /// Runs the hot path under the thread-local allocation probe. Returns the heap allocations,
    /// the allocated bytes and the nanoseconds per operation.
    fn timed_hot_path() -> (u64, u64, f64) {
        let ledger = ResourceLedger::discrete(24 * GIB, 64 * GIB);
        // Warm once before measuring: on macOS pthread::Mutex lazily allocates its
        // 64 B OnceBox on the first lock() call, independent of steady-state updates.
        ledger.update_backing(
            PhysicalMemoryDomain::DiscreteDevice,
            ResourceCategory::DenseWeights,
            0,
            0,
        );
        let _ = black_box(ledger.snapshot());
        let guard = ThreadAllocGuard::start();
        let t0 = Instant::now();
        let mut checksum = 0u64;

        for i in 0..HOT_PATH_UPDATE_ITERS {
            let cat = ResourceCategory::ALL[(i as usize) % ResourceCategory::COUNT];
            let dom = if (i & 1) == 0 {
                PhysicalMemoryDomain::DiscreteDevice
            } else {
                PhysicalMemoryDomain::HostRam
            };
            let bytes = (i & 1023) * 4096;
            ledger.update_backing(dom, cat, bytes, bytes / 2);
            ledger.set_live_bytes(dom, cat, bytes / 2);
            let _ = ledger.add_credits(dom, cat, 4096);
            let _ = ledger.sub_credits(dom, cat, 4096);
            if i.is_multiple_of(HOT_PATH_SNAPSHOT_STRIDE) {
                let snap = black_box(ledger.snapshot());
                checksum = checksum.wrapping_add(snap.effective_physical.backed_bytes);
            }
        }

        let elapsed = t0.elapsed();
        let (allocs, alloc_bytes) = guard.counts();
        drop(guard);

        black_box(checksum);
        let total_ops = HOT_PATH_UPDATE_ITERS + (HOT_PATH_UPDATE_ITERS / HOT_PATH_SNAPSHOT_STRIDE);
        let ns_per_op = elapsed.as_nanos() as f64 / total_ops as f64;
        eprintln!(
            "resource_ledger_hot_path: ops={total_ops} (updates={HOT_PATH_UPDATE_ITERS}, snapshots={}), elapsed_ms={:.3}, ns_per_op={ns_per_op:.2}, heap_allocs={allocs}",
            HOT_PATH_UPDATE_ITERS / HOT_PATH_SNAPSHOT_STRIDE,
            elapsed.as_secs_f64() * 1000.0
        );
        (allocs, alloc_bytes, ns_per_op)
    }

    #[test]
    fn hot_path_100k_updates_and_snapshots_perform_zero_heap_allocations() {
        // First self-check that the thread-local allocator probe catches real allocations.
        {
            let probe_check = ThreadAllocGuard::start();
            let v: Vec<u64> = black_box(vec![1, 2, 3, 4]);
            let (allocs, bytes) = probe_check.counts();
            assert!(allocs >= 1 && bytes >= 32, "probe must catch Vec alloc");
            drop(v);
        }

        let (allocs, alloc_bytes, _) = timed_hot_path();
        assert_eq!(
            allocs, 0,
            "expected 0 heap allocations in hot path over {HOT_PATH_UPDATE_ITERS} updates, got {allocs} ({alloc_bytes} B)"
        );
        assert_eq!(alloc_bytes, 0);
    }

    #[test]
    #[ignore = "time bound needs an exclusive CPU slot (#560), run from engine/: fifi-build --label fix-560-bound --max-sec 3600 --exclusive -- cargo test --locked --lib -- --ignored --exact --nocapture family::mem::resource_ledger::tests::hot_path_overhead_stays_under_5000_ns_per_op"]
    fn hot_path_overhead_stays_under_5000_ns_per_op() {
        // An unoptimized build on an idle host measures 1,600-1,700 ns/op and a release build
        // 15-60 ns/op. The same unoptimized build measured 8,300-10,000 ns/op with zero
        // allocations during a parallel host suite run (#560), so the bound runs only under
        // controlled admission.
        let (_, _, ns_per_op) = timed_hot_path();
        assert!(
            ns_per_op < 5_000.0,
            "hot-path ResourceLedger overhead {ns_per_op:.2} ns/op exceeded 5,000 ns/op bound"
        );
    }

    #[test]
    fn local_nvme_domain_pinned_host_bytes_and_host_ledger_promises_isolate_from_ram_vram_totals() {
        let ledger = Arc::new(ResourceLedger::discrete(24 * GIB, 64 * GIB));
        ledger.set_category(
            PhysicalMemoryDomain::DiscreteDevice,
            ResourceCategory::DenseWeights,
            ResourceMetrics {
                logical_bytes: 8 * GIB,
                backed_bytes: 8 * GIB,
                occupied_bytes: 8 * GIB,
                live_bytes: 8 * GIB,
                peak_live_bytes: 8 * GIB,
                ..ResourceMetrics::default()
            },
        );
        // Track driver-pinned host staging ring explicitly even when OS VmPin/VmLck reads 0.
        ledger.update_backing(
            PhysicalMemoryDomain::HostRam,
            ResourceCategory::StagingBuffers,
            128 * MIB,
            128 * MIB,
        );
        ledger.set_pinned_bytes(
            PhysicalMemoryDomain::HostRam,
            ResourceCategory::StagingBuffers,
            128 * MIB,
        );
        drop(ledger.try_pin_staging(64 * MIB).unwrap());
        ledger.record_host_ledger_promises(512 * MIB);

        // Local NVMe budget accounting must stay isolated from RAM+VRAM effective_physical sums.
        ledger.record_local_nvme_budget(LocalNvmeBudgetInput {
            total_quota_bytes: 16 * GIB,
            kv_disk_quota_bytes: 8 * GIB,
            honeycomb_quota_bytes: 8 * GIB,
            kv_disk_used_bytes: 3 * GIB,
            honeycomb_used_bytes: 2 * GIB,
            kv_disk_in_flight_bytes: 64 * MIB,
            honeycomb_in_flight_bytes: 32 * MIB,
            kv_disk_active_readers: 1,
            honeycomb_active_readers: 0,
            ..LocalNvmeBudgetInput::default()
        });

        let snap = ledger.snapshot();
        assert_eq!(snap.topology.total_physical_capacity_bytes(), 88 * GIB);
        assert_eq!(
            snap.effective_physical.backed_bytes,
            8 * GIB + 128 * MIB,
            "LocalNvme backed bytes must not inflate RAM+VRAM effective_physical"
        );
        assert_eq!(snap.effective_physical.pinned_bytes, 128 * MIB);
        assert_eq!(snap.effective_physical.outstanding_credits, 512 * MIB);

        let nvme = snap.local_nvme();
        assert_eq!(nvme.logical_bytes, 16 * GIB);
        assert_eq!(nvme.backed_bytes, 5 * GIB);
        assert_eq!(nvme.live_bytes, 3 * GIB);
        assert_eq!(nvme.reclaimable_bytes, 2 * GIB);
        assert_eq!(nvme.outstanding_credits, 96 * MIB);

        let doc = snap.audit_value("e1", "part_c_m1_test");
        assert!(doc["domains"].get("local_nvme").is_some());
    }

    #[test]
    fn local_nvme_budget_from_shared_snapshot_and_slab_preserves_all_buckets() {
        let ledger = ResourceLedger::discrete(24 * GIB, 64 * GIB);
        let shared = SharedDiskBudgetSnapshot {
            total_quota_bytes: 16 * GIB,
            kv_disk_quota_bytes: 8 * GIB,
            honeycomb_quota_bytes: 8 * GIB,
            kv_disk_used_bytes: 1024 * 1024,
            honeycomb_used_bytes: 143_360,
            kv_disk_in_flight_bytes: 65_536,
            honeycomb_in_flight_bytes: 28_672,
            kv_disk_active_readers: 1,
            honeycomb_active_readers: 2,
            contention_events: 0,
        };
        let slab = SlabPhysicalAccounting {
            logical_payload_bytes: 128_000,
            aligned_extent_bytes: 143_360,
            padding_overhead_bytes: 15_360,
            apparent_file_bytes: 229_376,
            physical_allocated_bytes: 229_376,
            in_flight_reservation_bytes: 28_672,
            reclaimable_bytes: 57_344,
        };

        // Direct snapshot retains active readers and in-flight transfers.
        ledger.record_local_nvme_budget(LocalNvmeBudgetInput::from_shared_disk_snapshot(
            &shared, 229_376,
        ));
        let snap_basic = ledger.snapshot();
        let hc_basic = snap_basic.category(
            PhysicalMemoryDomain::LocalNvme,
            ResourceCategory::SessionState,
        );
        assert_eq!(hc_basic.live_bytes, 143_360);
        assert_eq!(hc_basic.outstanding_credits, 28_672);

        // Slab-aware snapshot keeps interior holes separate from trailing reclaimable slots and
        // preserves payload vs padding vs physical allocation while readers pin live slots, even
        // when SharedDiskBudgetSnapshot::honeycomb_used_bytes reports the full hole-inclusive
        // high-water slab footprint (`229_376`).
        let hole_inclusive_shared = SharedDiskBudgetSnapshot {
            honeycomb_used_bytes: 229_376,
            ..shared
        };
        ledger.record_local_nvme_budget(LocalNvmeBudgetInput::from_shared_disk_and_slab(
            &hole_inclusive_shared,
            &slab,
        ));
        let snap_pinned = ledger.snapshot();
        let kv_pinned =
            snap_pinned.category(PhysicalMemoryDomain::LocalNvme, ResourceCategory::GlobalKv);
        let hc_pinned = snap_pinned.category(
            PhysicalMemoryDomain::LocalNvme,
            ResourceCategory::SessionState,
        );
        assert_eq!(kv_pinned.live_bytes, 1024 * 1024);
        assert_eq!(kv_pinned.reclaimable_bytes, 0);
        assert_eq!(kv_pinned.outstanding_credits, 65_536);

        assert_eq!(hc_pinned.logical_bytes, 8 * GIB);
        assert_eq!(hc_pinned.backed_bytes, 229_376);
        assert_eq!(hc_pinned.occupied_bytes, 143_360);
        assert_eq!(hc_pinned.padding_bytes, 15_360);
        assert_eq!(hc_pinned.logical_payload_before_padding_bytes(), 128_000);
        assert_eq!(hc_pinned.live_bytes, 143_360);
        assert_eq!(hc_pinned.reclaimable_bytes, 57_344);
        assert_eq!(hc_pinned.outstanding_credits, 28_672);
        assert!(hc_pinned.live_bytes + hc_pinned.reclaimable_bytes <= hc_pinned.backed_bytes);

        // Dropping active Honeycomb readers releases live slots alongside trailing shrinkable ones.
        let unpinned = SharedDiskBudgetSnapshot {
            honeycomb_active_readers: 0,
            ..hole_inclusive_shared
        };
        ledger.record_local_nvme_budget(LocalNvmeBudgetInput::from_shared_disk_and_slab(
            &unpinned, &slab,
        ));
        let snap_unpinned = ledger.snapshot();
        let hc_unpinned = snap_unpinned.category(
            PhysicalMemoryDomain::LocalNvme,
            ResourceCategory::SessionState,
        );
        assert_eq!(hc_unpinned.live_bytes, 0);
        assert_eq!(hc_unpinned.reclaimable_bytes, 200_704);
        assert!(hc_unpinned.reclaimable_bytes <= hc_unpinned.backed_bytes);
    }

    #[test]
    fn independent_local_nvme_sources_aggregate_without_clobbering_and_clear_on_release() {
        let ledger = ResourceLedger::discrete(24 * GIB, 64 * GIB);
        let kv_source = ResourceLedger::next_local_nvme_source_id();
        let hc_source = ResourceLedger::next_local_nvme_source_id();
        assert_ne!(kv_source, 0);
        assert_ne!(kv_source, hc_source);

        ledger.record_local_nvme_budget_for(
            kv_source,
            LocalNvmeBudgetInput {
                total_quota_bytes: 8 * GIB,
                kv_disk_quota_bytes: 8 * GIB,
                kv_disk_used_bytes: 512 * MIB,
                kv_disk_committed_bytes: 512 * MIB,
                kv_disk_in_flight_bytes: 16 * MIB,
                kv_disk_active_readers: 1,
                ..LocalNvmeBudgetInput::default()
            },
        );
        ledger.record_local_nvme_budget_for(
            hc_source,
            LocalNvmeBudgetInput {
                total_quota_bytes: 4 * GIB,
                honeycomb_quota_bytes: 4 * GIB,
                honeycomb_physical_bytes: Some(256 * MIB),
                honeycomb_used_bytes: 192 * MIB,
                honeycomb_committed_bytes: 192 * MIB,
                honeycomb_padding_bytes: 12 * MIB,
                honeycomb_in_flight_bytes: 8 * MIB,
                honeycomb_trailing_reclaimable_bytes: Some(64 * MIB),
                honeycomb_active_readers: 1,
                ..LocalNvmeBudgetInput::default()
            },
        );

        let snap = ledger.snapshot();
        let kv = snap.category(PhysicalMemoryDomain::LocalNvme, ResourceCategory::GlobalKv);
        let hc = snap.category(
            PhysicalMemoryDomain::LocalNvme,
            ResourceCategory::SessionState,
        );
        assert_eq!(kv.logical_bytes, 8 * GIB);
        assert_eq!(kv.backed_bytes, 512 * MIB);
        assert_eq!(kv.live_bytes, 512 * MIB);
        assert_eq!(kv.outstanding_credits, 16 * MIB);

        assert_eq!(hc.logical_bytes, 4 * GIB);
        assert_eq!(hc.backed_bytes, 256 * MIB);
        assert_eq!(hc.occupied_bytes, 192 * MIB);
        assert_eq!(hc.padding_bytes, 12 * MIB);
        assert_eq!(hc.reclaimable_bytes, 64 * MIB);
        assert_eq!(hc.outstanding_credits, 8 * MIB);
        assert_eq!(snap.local_nvme().logical_bytes, 12 * GIB);

        ledger.clear_local_nvme_budget_for(hc_source);
        let after_clear = ledger.snapshot();
        assert_eq!(
            after_clear
                .category(
                    PhysicalMemoryDomain::LocalNvme,
                    ResourceCategory::SessionState
                )
                .backed_bytes,
            0
        );
        assert_eq!(
            after_clear
                .category(PhysicalMemoryDomain::LocalNvme, ResourceCategory::GlobalKv)
                .backed_bytes,
            512 * MIB
        );
        assert_eq!(after_clear.local_nvme().logical_bytes, 8 * GIB);
    }

    #[test]
    fn pinned_bytes_survive_concurrent_staging_reservations_and_commits() {
        let ledger = Arc::new(ResourceLedger::discrete(24 * GIB, 64 * GIB));
        let first_owner = ledger.register_owner(ResourceOwnerKind::Staging, "peer-ring-stage");
        let first_res = ledger
            .try_reserve(
                first_owner,
                PhysicalMemoryDomain::HostRam,
                ResourceCategory::StagingBuffers,
                32 * MIB,
            )
            .expect("reserve first staging");
        let first_alloc = first_res
            .commit_bytes(32 * MIB, 32 * MIB, 32 * MIB)
            .expect("commit first staging");
        let pin = ledger.try_pin_staging(32 * MIB).unwrap();
        assert_eq!(
            ledger
                .snapshot()
                .category(
                    PhysicalMemoryDomain::HostRam,
                    ResourceCategory::StagingBuffers
                )
                .pinned_bytes,
            32 * MIB
        );

        let second_owner =
            ledger.register_owner(ResourceOwnerKind::Staging, "concurrent-staging-check");
        let second_res = ledger
            .try_reserve(
                second_owner,
                PhysicalMemoryDomain::HostRam,
                ResourceCategory::StagingBuffers,
                16 * MIB,
            )
            .expect("reserve second staging");
        let second_alloc = second_res
            .commit_bytes(16 * MIB, 16 * MIB, 16 * MIB)
            .expect("commit second staging");
        assert_eq!(
            ledger
                .snapshot()
                .category(
                    PhysicalMemoryDomain::HostRam,
                    ResourceCategory::StagingBuffers,
                )
                .pinned_bytes,
            32 * MIB
        );
        drop(second_alloc);
        assert_eq!(
            ledger
                .snapshot()
                .category(
                    PhysicalMemoryDomain::HostRam,
                    ResourceCategory::StagingBuffers,
                )
                .pinned_bytes,
            32 * MIB
        );

        drop(pin);
        assert_eq!(
            ledger
                .snapshot()
                .category(
                    PhysicalMemoryDomain::HostRam,
                    ResourceCategory::StagingBuffers
                )
                .pinned_bytes,
            0
        );
        drop(first_alloc);
        assert_eq!(
            ledger
                .snapshot()
                .category(
                    PhysicalMemoryDomain::HostRam,
                    ResourceCategory::StagingBuffers,
                )
                .pinned_bytes,
            0
        );
    }

    #[test]
    fn multi_owner_reservations_transfers_rollback_and_tier_plan_preserve_conservation() {
        use super::super::HostMemory;
        use super::super::moe_context::{HostFrame, TierInputs, TierShape};
        use crate::family::device_budget::KvPlan;

        let ledger = Arc::new(ResourceLedger::discrete(1024, 2048));
        let owner_a = ledger.register_owner(ResourceOwnerKind::Engine, "engine-a");
        let owner_b = ledger.register_owner(ResourceOwnerKind::ExpertPool, "expert-b");
        assert_eq!(
            ledger.domain_headroom(PhysicalMemoryDomain::DiscreteDevice),
            1024
        );

        // Uncommitted reservation reduces headroom & releasing it on Drop restores 100%.
        {
            let r_drop = ledger
                .try_reserve(
                    owner_a,
                    PhysicalMemoryDomain::DiscreteDevice,
                    ResourceCategory::GlobalKv,
                    600,
                )
                .expect("600 B fits inside 1024 B");
            assert_eq!(
                ledger.domain_headroom(PhysicalMemoryDomain::DiscreteDevice),
                424
            );
            let err = ledger
                .try_reserve(
                    owner_b,
                    PhysicalMemoryDomain::DiscreteDevice,
                    ResourceCategory::ExpertWeights,
                    500,
                )
                .expect_err("only 424 B remain");
            assert_eq!(err.requested_bytes, 500);
            assert_eq!(err.available_bytes, 424);
            drop(r_drop);
        }
        assert_eq!(
            ledger.domain_headroom(PhysicalMemoryDomain::DiscreteDevice),
            1024
        );

        // Commit owner_a, transfer partially within headroom, fail over-capacity transfer with
        // atomic rollback, then drop allocation to reclaim cleanly.
        let r_a = ledger
            .try_reserve(
                owner_a,
                PhysicalMemoryDomain::DiscreteDevice,
                ResourceCategory::GlobalKv,
                800,
            )
            .expect("800 B fits");
        let mut alloc_a = r_a.commit();
        let s_a = ledger.owner_snapshot(owner_a).expect("owner_a snapshot");
        assert_eq!(s_a.backed_bytes, 800);
        assert_eq!(s_a.reserved_credits_bytes, 0);

        // Cross-domain transfer to HostRam succeeds (800 <= 2048).
        alloc_a
            .try_transfer(
                owner_b,
                PhysicalMemoryDomain::HostRam,
                ResourceCategory::ExpertWeights,
            )
            .expect("cross-domain transfer fits in HostRam");
        assert_eq!(
            ledger.domain_headroom(PhysicalMemoryDomain::DiscreteDevice),
            1024
        );
        assert_eq!(ledger.domain_headroom(PhysicalMemoryDomain::HostRam), 1248);
        assert_eq!(ledger.owner_snapshot(owner_a).unwrap().backed_bytes, 0);
        assert_eq!(ledger.owner_snapshot(owner_b).unwrap().backed_bytes, 800);

        // Attempting transfer back when DiscreteDevice has only 400 B free fails atomically.
        let block = ledger
            .try_reserve(
                owner_a,
                PhysicalMemoryDomain::DiscreteDevice,
                ResourceCategory::DenseWeights,
                700,
            )
            .unwrap()
            .commit();
        assert!(
            alloc_a
                .try_transfer(
                    owner_a,
                    PhysicalMemoryDomain::DiscreteDevice,
                    ResourceCategory::GlobalKv,
                )
                .is_err()
        );
        // Unchanged after failed transfer rollback:
        assert_eq!(ledger.owner_snapshot(owner_b).unwrap().backed_bytes, 800);
        assert_eq!(ledger.owner_snapshot(owner_a).unwrap().backed_bytes, 700);
        drop(block);
        drop(alloc_a);
        assert_eq!(
            ledger.domain_headroom(PhysicalMemoryDomain::DiscreteDevice),
            1024
        );
        assert_eq!(ledger.domain_headroom(PhysicalMemoryDomain::HostRam), 2048);

        // Concurrent multi-owner admission preserves exact total domain headroom.
        std::thread::scope(|scope| {
            for t in 0..8u64 {
                let l = Arc::clone(&ledger);
                scope.spawn(move || {
                    let ow = l.register_owner(ResourceOwnerKind::HostStepState, "worker");
                    for _ in 0..16 {
                        if let Ok(res) = l.try_reserve(
                            ow,
                            PhysicalMemoryDomain::DiscreteDevice,
                            ResourceCategory::ExecutionWorkspace,
                            128 + (t % 3) * 16,
                        ) {
                            let c = res.commit();
                            std::thread::yield_now();
                            drop(c);
                        }
                    }
                });
            }
        });
        assert_eq!(
            ledger.domain_headroom(PhysicalMemoryDomain::DiscreteDevice),
            1024
        );

        // Unified memory TierPlan never double-counts host cold bytes against UnifiedMemory.
        let unified = ResourceLedger::unified(64 * GIB, Some(48 * GIB));
        let inputs = TierInputs::measured(
            TierShape::from_pack(4, 16, 2, 16 * 1024).unwrap(),
            (512 * MIB, 0),
            KvPlan {
                positions: 1024,
                bytes_per_position: 1024,
            },
            8 * GIB,
            HostFrame::with_default_terms(HostMemory::with_floor(32 * GIB, 16 * GIB, 2 * GIB)),
            0,
        );
        let plan = TierPlan::new(&inputs).unwrap();
        unified.record_tier_plan(&plan, 1024 * 1024);
        let usnap = unified.snapshot();
        assert_eq!(
            usnap
                .category(
                    PhysicalMemoryDomain::UnifiedMemory,
                    ResourceCategory::ExpertWeights
                )
                .pinned_bytes,
            0,
            "Unified host == dev must not write duplicate host pinned ExpertWeights"
        );
        assert_eq!(
            usnap
                .category(
                    PhysicalMemoryDomain::UnifiedMemory,
                    ResourceCategory::GlobalKv
                )
                .backed_bytes,
            1024 * 1024
        );
        let uhead = usnap.to_headroom_input(PhysicalMemoryDomain::UnifiedMemory, 64 * MIB, 2);
        assert_eq!(uhead.capacity_bytes, 64 * GIB);
        assert_eq!(uhead.transient_peak_bytes, 64 * MIB);
        assert_eq!(uhead.active_sessions, 2);
        assert_eq!(
            uhead.committed_physical_bytes,
            usnap.effective_physical.committed_physical_bytes()
        );
        let dhead = ledger
            .snapshot()
            .to_headroom_input(PhysicalMemoryDomain::DiscreteDevice, 0, 1);
        assert_eq!(dhead.capacity_bytes, 1024);
        assert_eq!(dhead.committed_physical_bytes, 0);
        assert_eq!(dhead.active_sessions, 1);
    }

    #[test]
    fn record_committed_preserves_unattributed_baseline_and_unified_headroom_rules() {
        // 1. discrete_with_device_snapshot preserves free/reserve overhead without HostFacts.
        let baseline = Arc::new(ResourceLedger::discrete_with_device_snapshot(
            1000, 400, 100, 2000,
        ));
        let owner = baseline.register_owner(ResourceOwnerKind::ResidencyModel, "post_snap");
        let before = baseline
            .snapshot()
            .domain(PhysicalMemoryDomain::DiscreteDevice);
        assert_eq!(before.static_reserve_bytes, 100);
        assert_eq!(before.external_usage_bytes, 500);
        assert_eq!(before.committed_physical_bytes(), 600);

        // Post-snapshot record_committed must add to external/reserve rather than consuming it.
        let post = baseline.record_committed(
            owner,
            PhysicalMemoryDomain::DiscreteDevice,
            ResourceCategory::GlobalKv,
            250,
        );
        let after = baseline
            .snapshot()
            .domain(PhysicalMemoryDomain::DiscreteDevice);
        assert_eq!(after.external_usage_bytes, 500);
        assert_eq!(after.backed_bytes, 250);
        assert_eq!(after.committed_physical_bytes(), 850);
        drop(post);
        assert_eq!(
            baseline
                .snapshot()
                .domain(PhysicalMemoryDomain::DiscreteDevice)
                .committed_physical_bytes(),
            600
        );

        // 2. Unified topology transfer & headroom:
        //    pool = 1000, working_set_ceiling = 600.
        //    Host already uses 500 -> pool_avail = 500, accel_avail = 600.
        //    Transferring 550 HostRam -> DiscreteDevice must succeed (> pool_avail, <= accel_avail),
        //    while transferring 550 more HostRam -> DiscreteDevice must fail on accel ceiling.
        let unified = Arc::new(ResourceLedger::unified(1000, Some(600)));
        let o_host = unified.register_owner(ResourceOwnerKind::Engine, "host");
        let o_dev = unified.register_owner(ResourceOwnerKind::Engine, "dev");
        let mut res_big = unified
            .try_reserve(
                o_host,
                PhysicalMemoryDomain::HostRam,
                ResourceCategory::ExpertWeights,
                550,
            )
            .expect("host reserve within 1000 pool");
        assert!(
            res_big
                .try_transfer(
                    o_dev,
                    PhysicalMemoryDomain::DiscreteDevice,
                    ResourceCategory::ExpertWeights,
                )
                .is_ok(),
            "in-pool migration up to working_set_ceiling=600 must not falsely trip pool_avail=450"
        );
        let mut extra = unified
            .try_reserve(
                o_host,
                PhysicalMemoryDomain::HostRam,
                ResourceCategory::GlobalKv,
                100,
            )
            .expect("total committed 650 fits 1000 pool");
        assert!(
            extra
                .try_transfer(
                    o_dev,
                    PhysicalMemoryDomain::DiscreteDevice,
                    ResourceCategory::GlobalKv,
                )
                .is_err(),
            "migrating into DiscreteDevice must enforce working_set_ceiling=600"
        );
        extra.cancel();
        let udev = unified
            .snapshot()
            .to_headroom_input(PhysicalMemoryDomain::DiscreteDevice, 0, 1);
        assert_eq!(udev.capacity_bytes, 600);
        // Pool used 550 (avail 450), DiscreteDevice used 550 (avail 50) -> min avail 50 -> committed 550.
        assert_eq!(udev.committed_physical_bytes, 550);
        drop(res_big);

        // If host fills 700 of the 1000 pool, DiscreteDevice capacity 600 sees only pool_avail=300 left.
        let mut h700 = unified
            .try_reserve(
                o_host,
                PhysicalMemoryDomain::HostRam,
                ResourceCategory::StagingBuffers,
                700,
            )
            .unwrap()
            .commit();
        let udev2 =
            unified
                .snapshot()
                .to_headroom_input(PhysicalMemoryDomain::DiscreteDevice, 0, 1);
        assert_eq!(udev2.capacity_bytes, 600);
        assert_eq!(
            udev2
                .capacity_bytes
                .saturating_sub(udev2.committed_physical_bytes),
            300
        );
        assert!(
            h700.try_transfer(
                o_dev,
                PhysicalMemoryDomain::DiscreteDevice,
                ResourceCategory::StagingBuffers,
            )
            .is_err(),
            "700 > working_set_ceiling=600 must fail even for committed transfer"
        );
        drop(h700);

        // 3. LocalNvme to_headroom_input honors explicit capacity and falls back to logical/committed bytes when unset.
        let o_nvme = unified.register_owner(ResourceOwnerKind::SessionPark, "nvme");
        let _nvme_keep = unified.record_committed(
            o_nvme,
            PhysicalMemoryDomain::LocalNvme,
            ResourceCategory::SessionState,
            300,
        );
        assert_eq!(
            unified
                .snapshot()
                .to_headroom_input(PhysicalMemoryDomain::LocalNvme, 0, 1)
                .capacity_bytes,
            300
        );
        unified.add_logical_bytes(
            PhysicalMemoryDomain::LocalNvme,
            ResourceCategory::SessionState,
            1024,
        );
        assert_eq!(
            unified
                .snapshot()
                .to_headroom_input(PhysicalMemoryDomain::LocalNvme, 0, 1)
                .capacity_bytes,
            1024
        );
        unified.set_local_nvme_capacity(Some(2048));
        let nvme_in = unified
            .snapshot()
            .to_headroom_input(PhysicalMemoryDomain::LocalNvme, 0, 1);
        assert_eq!(nvme_in.capacity_bytes, 2048);
        assert_eq!(nvme_in.committed_physical_bytes, 300);
    }

    #[test]
    fn post_allocation_adopt_tier_plan_conserves_device_and_host_physical_totals() {
        use super::super::HostMemory;
        use super::super::moe_context::{HostFrame, TierInputs, TierShape};
        use crate::family::device_budget::KvPlan;

        let facts = HostFacts::from_meminfo(
            "test",
            &format!(
                "MemTotal: {} kB\nMemAvailable: {} kB\n",
                (64 * GIB) >> 10,
                (52 * GIB) >> 10
            ),
            None,
        )
        .unwrap()
        .with_process_resident(4 * GIB);
        let floor = facts.os_floor();

        // Simulate post-allocation CUDA snapshot after trunk (2G), bank (8G), kv (2G),
        // dev ring (1G), and driver overhead (1G) => 14G used, 10G free of 24G.
        let ledger = ResourceLedger::from_host_facts(&facts, 24 * GIB, 10 * GIB, 0);
        let dev_before = ledger
            .snapshot()
            .domain(PhysicalMemoryDomain::DiscreteDevice);
        let host_before = ledger.snapshot().domain(PhysicalMemoryDomain::HostRam);
        assert_eq!(dev_before.committed_physical_bytes(), 14 * GIB);
        let expected_host_committed = floor + (64 * GIB - 52 * GIB);
        assert_eq!(
            host_before.committed_physical_bytes(),
            expected_host_committed
        );

        let inputs = TierInputs::measured(
            TierShape::from_pack(4, 16, 2, 256 * MIB).unwrap(),
            (2 * GIB, 0),
            KvPlan {
                positions: 1024,
                bytes_per_position: 2 * MIB,
            },
            10 * GIB,
            HostFrame::with_default_terms(HostMemory::of(&facts)),
            0,
        );
        let plan = TierPlan::new(&inputs).unwrap();

        ledger.adopt_tier_plan(TierPlanAdoption {
            plan: &plan,
            dense_bytes: 2 * GIB,
            kv_bytes: 2 * GIB,
            device_staging_bytes: GIB,
            device_expert_bytes: Some(8 * GIB),
            host_expert_bytes: Some(3 * GIB),
            host_staging_bytes: 512 * MIB,
        });

        let snap = ledger.snapshot();
        let dev = snap.domain(PhysicalMemoryDomain::DiscreteDevice);
        let host = snap.domain(PhysicalMemoryDomain::HostRam);
        assert_eq!(
            dev.committed_physical_bytes(),
            14 * GIB,
            "adopt_tier_plan must conserve total post-allocation device VRAM without double-counting"
        );
        assert!(dev.committed_physical_bytes() <= 24 * GIB);
        assert_eq!(dev.external_usage_bytes, GIB);
        assert_eq!(
            snap.category(
                PhysicalMemoryDomain::DiscreteDevice,
                ResourceCategory::DenseWeights
            )
            .backed_bytes,
            2 * GIB
        );
        assert_eq!(
            snap.category(
                PhysicalMemoryDomain::DiscreteDevice,
                ResourceCategory::ExpertWeights
            )
            .backed_bytes,
            8 * GIB
        );
        assert_eq!(
            snap.category(
                PhysicalMemoryDomain::DiscreteDevice,
                ResourceCategory::GlobalKv
            )
            .backed_bytes,
            2 * GIB
        );
        assert_eq!(
            snap.category(
                PhysicalMemoryDomain::DiscreteDevice,
                ResourceCategory::StagingBuffers
            )
            .backed_bytes,
            GIB
        );
        assert_eq!(
            host.committed_physical_bytes(),
            expected_host_committed,
            "adopt_tier_plan must reclassify host cold/staging from RSS+external without inflating total"
        );
        assert_eq!(
            snap.category(
                PhysicalMemoryDomain::HostRam,
                ResourceCategory::ExpertWeights
            )
            .pinned_bytes,
            3 * GIB
        );
        assert_eq!(
            snap.category(
                PhysicalMemoryDomain::HostRam,
                ResourceCategory::StagingBuffers
            )
            .pinned_bytes,
            512 * MIB
        );
    }

    #[test]
    fn failed_admission_and_transfer_rollback_preserve_zero_leak_conservation() {
        let ledger = Arc::new(ResourceLedger::discrete(1000, 2000));
        let owner = ledger.register_owner(ResourceOwnerKind::PagedKv, "tx");

        let res = ledger
            .try_reserve(
                owner,
                PhysicalMemoryDomain::DiscreteDevice,
                ResourceCategory::GlobalKv,
                400,
            )
            .expect("400 fits");
        assert_eq!(
            ledger.domain_headroom(PhysicalMemoryDomain::DiscreteDevice),
            600
        );

        // Extra commit delta exceeding remaining 600 must refuse and preserve the 400 reservation.
        let (res, err) = res
            .commit_bytes(1100, 1100, 1100)
            .expect_err("1100 exceeds 1000");
        assert_eq!(err.requested_bytes, 700);
        assert_eq!(err.available_bytes, 600);
        assert_eq!(
            ledger.domain_headroom(PhysicalMemoryDomain::DiscreteDevice),
            600
        );
        assert_eq!(res.reserved_bytes(), 400);

        // Over-capacity reservation must fail with zero state change.
        assert!(
            ledger
                .try_reserve(
                    owner,
                    PhysicalMemoryDomain::DiscreteDevice,
                    ResourceCategory::GlobalKv,
                    601,
                )
                .is_err()
        );
        assert_eq!(
            ledger.domain_headroom(PhysicalMemoryDomain::DiscreteDevice),
            600
        );

        // Dropping the intact reservation returns all 400 credits cleanly.
        drop(res);
        assert_eq!(
            ledger.domain_headroom(PhysicalMemoryDomain::DiscreteDevice),
            1000
        );
        let snap = ledger.snapshot();
        assert_eq!(snap.effective_physical.outstanding_credits, 0);
        assert_eq!(snap.effective_physical.backed_bytes, 0);
    }

    #[test]
    fn concurrent_reservations_capacity_exhaustion_and_cancellation_preserve_conservation() {
        let cap_dev = 4096u64;
        let cap_host = 8192u64;
        let ledger = Arc::new(ResourceLedger::discrete(cap_dev, cap_host));

        std::thread::scope(|scope| {
            for tid in 0..12u64 {
                let l = Arc::clone(&ledger);
                scope.spawn(move || {
                    let ow = l.register_owner(ResourceOwnerKind::Engine, "concurrent");
                    for iter in 0..48u64 {
                        let req = 256 + ((tid + iter) % 5) * 128;
                        if let Ok(mut res) = l.try_reserve(
                            ow,
                            PhysicalMemoryDomain::DiscreteDevice,
                            ResourceCategory::GlobalKv,
                            req,
                        ) {
                            let snap = l.snapshot();
                            assert!(
                                snap.domain(PhysicalMemoryDomain::DiscreteDevice)
                                    .committed_physical_bytes()
                                    <= cap_dev
                            );
                            if iter.is_multiple_of(3) {
                                let _ = res.try_transfer(
                                    ow,
                                    PhysicalMemoryDomain::HostRam,
                                    ResourceCategory::StagingBuffers,
                                );
                                res.cancel();
                            } else if iter.is_multiple_of(2) {
                                if let Ok(alloc) = res.commit_bytes(req, req / 2, req / 2) {
                                    std::thread::yield_now();
                                    drop(alloc);
                                }
                            } else {
                                let mut alloc = res.commit();
                                let _ = alloc.try_transfer(
                                    ow,
                                    PhysicalMemoryDomain::HostRam,
                                    ResourceCategory::ExpertWeights,
                                );
                                drop(alloc);
                            }
                        }
                        let snap = l.snapshot();
                        assert!(
                            snap.domain(PhysicalMemoryDomain::DiscreteDevice)
                                .committed_physical_bytes()
                                <= cap_dev
                        );
                        assert!(
                            snap.domain(PhysicalMemoryDomain::HostRam)
                                .committed_physical_bytes()
                                <= cap_host
                        );
                    }
                });
            }
        });

        let final_snap = ledger.snapshot();
        assert_eq!(final_snap.effective_physical.committed_physical_bytes(), 0);
        assert_eq!(final_snap.effective_physical.outstanding_credits, 0);
        assert_eq!(
            ledger.domain_headroom(PhysicalMemoryDomain::DiscreteDevice),
            cap_dev
        );
        assert_eq!(
            ledger.domain_headroom(PhysicalMemoryDomain::HostRam),
            cap_host
        );
    }

    #[test]
    fn snapshot_never_observes_torn_commit_or_transfer() {
        // 1. Committed transfers ping-ponging across domains & categories preserve exact conservation.
        let cap_dev = 1024u64;
        let cap_host = 1024u64;
        let discrete = Arc::new(ResourceLedger::discrete(cap_dev, cap_host));
        let mut initial_allocs = Vec::with_capacity(4);
        let mut transfer_owners = Vec::with_capacity(4);
        for i in 0..4u64 {
            let ow = discrete.register_owner(ResourceOwnerKind::Engine, "xfer");
            let alloc = discrete
                .try_reserve(
                    ow,
                    PhysicalMemoryDomain::DiscreteDevice,
                    ResourceCategory::GlobalKv,
                    256,
                )
                .unwrap()
                .commit();
            initial_allocs.push(alloc);
            transfer_owners.push((i, ow));
        }

        let stop_xfer = AtomicBool::new(false);
        let observed_xfer = AtomicU64::new(0);
        let retries_xfer = AtomicU64::new(0);
        std::thread::scope(|scope| {
            let mut readers = Vec::new();
            for _ in 0..4 {
                let l = Arc::clone(&discrete);
                let stop_ref = &stop_xfer;
                let count_ref = &observed_xfer;
                let retries_ref = &retries_xfer;
                readers.push(scope.spawn(move || {
                    loop {
                        let (snap, retries) = l.snapshot_counting_retries();
                        assert_eq!(
                            snap.effective_physical.committed_physical_bytes(),
                            1024,
                            "torn cross-domain/category transfer observed in snapshot"
                        );
                        assert!(
                            snap.domain(PhysicalMemoryDomain::DiscreteDevice)
                                .committed_physical_bytes()
                                <= cap_dev
                        );
                        assert!(
                            snap.domain(PhysicalMemoryDomain::HostRam)
                                .committed_physical_bytes()
                                <= cap_host
                        );
                        retries_ref.fetch_add(retries, Ordering::Relaxed);
                        count_ref.fetch_add(1, Ordering::Relaxed);
                        if stop_ref.load(Ordering::Acquire) {
                            break;
                        }
                        std::hint::spin_loop();
                    }
                }));
            }
            let writers: Vec<_> = initial_allocs
                .into_iter()
                .zip(transfer_owners)
                .map(|(mut alloc, (_i, ow))| {
                    scope.spawn(move || {
                        for _ in 0..500u64 {
                            alloc
                                .try_transfer(
                                    ow,
                                    PhysicalMemoryDomain::DiscreteDevice,
                                    ResourceCategory::ExpertWeights,
                                )
                                .unwrap();
                            alloc
                                .try_transfer(
                                    ow,
                                    PhysicalMemoryDomain::HostRam,
                                    ResourceCategory::GlobalKv,
                                )
                                .unwrap();
                            alloc
                                .try_transfer(
                                    ow,
                                    PhysicalMemoryDomain::HostRam,
                                    ResourceCategory::ExpertWeights,
                                )
                                .unwrap();
                            alloc
                                .try_transfer(
                                    ow,
                                    PhysicalMemoryDomain::DiscreteDevice,
                                    ResourceCategory::GlobalKv,
                                )
                                .unwrap();
                        }
                        alloc
                    })
                })
                .collect();
            let kept_allocs: Vec<_> = writers.into_iter().map(|w| w.join().unwrap()).collect();
            stop_xfer.store(true, Ordering::Release);
            for r in readers {
                r.join().unwrap();
            }
            drop(kept_allocs);
        });
        assert!(observed_xfer.load(Ordering::Relaxed) > 0);
        assert_eq!(
            discrete
                .snapshot()
                .effective_physical
                .committed_physical_bytes(),
            0
        );

        // 2. Tight capacity-ceiling reserve -> commit_bytes -> transfer -> drop churn.
        let stop_commit = AtomicBool::new(false);
        let observed_commit = AtomicU64::new(0);
        let retries_commit = AtomicU64::new(0);
        std::thread::scope(|scope| {
            let mut readers = Vec::new();
            for _ in 0..4 {
                let l = Arc::clone(&discrete);
                let stop_ref = &stop_commit;
                let count_ref = &observed_commit;
                let retries_ref = &retries_commit;
                readers.push(scope.spawn(move || {
                    loop {
                        let (snap, retries) = l.snapshot_counting_retries();
                        let dev = snap.domain(PhysicalMemoryDomain::DiscreteDevice);
                        let host = snap.domain(PhysicalMemoryDomain::HostRam);
                        assert!(
                            dev.committed_physical_bytes() <= cap_dev,
                            "torn DiscreteDevice commit exceeded cap_dev: {:?}",
                            dev
                        );
                        assert!(
                            host.committed_physical_bytes() <= cap_host,
                            "torn HostRam transfer/commit exceeded cap_host: {:?}",
                            host
                        );
                        assert!(
                            snap.effective_physical.committed_physical_bytes() <= 1024,
                            "torn effective_physical exceeded maximum live 4x256 total"
                        );
                        assert!(dev.live_bytes <= dev.occupied_bytes);
                        assert!(dev.occupied_bytes <= dev.backed_bytes);
                        retries_ref.fetch_add(retries, Ordering::Relaxed);
                        count_ref.fetch_add(1, Ordering::Relaxed);
                        if stop_ref.load(Ordering::Acquire) {
                            break;
                        }
                        std::hint::spin_loop();
                    }
                }));
            }
            let mut writers = Vec::new();
            for iter_seed in 0..4u64 {
                let l = Arc::clone(&discrete);
                writers.push(scope.spawn(move || {
                    let ow = l.register_owner(ResourceOwnerKind::PagedKv, "commit-churn");
                    for iter in 0..600u64 {
                        let mut res = l
                            .try_reserve(
                                ow,
                                PhysicalMemoryDomain::DiscreteDevice,
                                ResourceCategory::GlobalKv,
                                256,
                            )
                            .expect("4 threads of 256 always fit in cap 1024");
                        if (iter + iter_seed).is_multiple_of(2) {
                            let mut alloc = res.commit_bytes(256, 192, 128).expect("exact commit");
                            alloc
                                .try_transfer(
                                    ow,
                                    PhysicalMemoryDomain::HostRam,
                                    ResourceCategory::ExpertWeights,
                                )
                                .expect("host has 1024 cap");
                            drop(alloc);
                        } else {
                            res.try_transfer(
                                ow,
                                PhysicalMemoryDomain::HostRam,
                                ResourceCategory::StagingBuffers,
                            )
                            .expect("reservation xfer fits");
                            res.try_transfer(
                                ow,
                                PhysicalMemoryDomain::DiscreteDevice,
                                ResourceCategory::GlobalKv,
                            )
                            .expect("return xfer fits");
                            let alloc = res.commit();
                            drop(alloc);
                        }
                    }
                }));
            }
            for w in writers {
                w.join().unwrap();
            }
            stop_commit.store(true, Ordering::Release);
            for r in readers {
                r.join().unwrap();
            }
        });
        assert!(observed_commit.load(Ordering::Relaxed) > 0);
        assert_eq!(
            discrete
                .snapshot()
                .effective_physical
                .committed_physical_bytes(),
            0
        );

        // 3. Unified-memory slot + unified_accel_committed_bytes stay synchronized across transfers.
        let unified = Arc::new(ResourceLedger::unified(2048, Some(1024)));
        let mut uma_allocs = Vec::with_capacity(4);
        let mut uma_owners = Vec::with_capacity(4);
        for _ in 0..4 {
            let ow = unified.register_owner(ResourceOwnerKind::Engine, "uma-xfer");
            let alloc = unified
                .try_reserve(
                    ow,
                    PhysicalMemoryDomain::DiscreteDevice,
                    ResourceCategory::GlobalKv,
                    256,
                )
                .unwrap()
                .commit();
            uma_allocs.push(alloc);
            uma_owners.push(ow);
        }
        let stop_uma = AtomicBool::new(false);
        let observed_uma = AtomicU64::new(0);
        let retries_uma = AtomicU64::new(0);
        std::thread::scope(|scope| {
            let mut readers = Vec::new();
            for _ in 0..4 {
                let l = Arc::clone(&unified);
                let stop_ref = &stop_uma;
                let count_ref = &observed_uma;
                let retries_ref = &retries_uma;
                readers.push(scope.spawn(move || {
                    loop {
                        let (snap, retries) = l.snapshot_counting_retries();
                        assert_eq!(snap.effective_physical.committed_physical_bytes(), 1024);
                        assert!(snap.unified_accel_committed_bytes <= 1024);
                        assert!(snap.unified_accel_committed_bytes.is_multiple_of(256));
                        retries_ref.fetch_add(retries, Ordering::Relaxed);
                        count_ref.fetch_add(1, Ordering::Relaxed);
                        if stop_ref.load(Ordering::Acquire) {
                            break;
                        }
                        std::hint::spin_loop();
                    }
                }));
            }
            let writers: Vec<_> = uma_allocs
                .into_iter()
                .zip(uma_owners)
                .map(|(mut alloc, ow)| {
                    scope.spawn(move || {
                        for _ in 0..500u64 {
                            alloc
                                .try_transfer(
                                    ow,
                                    PhysicalMemoryDomain::UnifiedMemory,
                                    ResourceCategory::GlobalKv,
                                )
                                .unwrap();
                            alloc
                                .try_transfer(
                                    ow,
                                    PhysicalMemoryDomain::DiscreteDevice,
                                    ResourceCategory::ExpertWeights,
                                )
                                .unwrap();
                        }
                        alloc
                    })
                })
                .collect();
            let kept_uma_allocs: Vec<_> = writers.into_iter().map(|w| w.join().unwrap()).collect();
            stop_uma.store(true, Ordering::Release);
            for r in readers {
                r.join().unwrap();
            }
            drop(kept_uma_allocs);
        });
        assert!(observed_uma.load(Ordering::Relaxed) > 0);
        let uma_end = unified.snapshot();
        assert_eq!(uma_end.effective_physical.committed_physical_bytes(), 0);
        assert_eq!(uma_end.unified_accel_committed_bytes, 0);
        let _ = (
            retries_xfer.load(Ordering::Relaxed),
            retries_commit.load(Ordering::Relaxed),
            retries_uma.load(Ordering::Relaxed),
        );

        // 4. Deterministic reader-retry, coherent post-publish snapshot, writer serialization,
        //    and conservation under explicit PublishGuard contention.
        let ow4 = discrete.register_owner(ResourceOwnerKind::Engine, "seqlock-contention");
        let alloc_keep = discrete
            .try_reserve(
                ow4,
                PhysicalMemoryDomain::DiscreteDevice,
                ResourceCategory::GlobalKv,
                512,
            )
            .unwrap()
            .commit();
        let alloc_move = discrete
            .try_reserve(
                ow4,
                PhysicalMemoryDomain::DiscreteDevice,
                ResourceCategory::GlobalKv,
                512,
            )
            .unwrap()
            .commit();
        assert_eq!(
            discrete
                .snapshot()
                .effective_physical
                .committed_physical_bytes(),
            1024
        );

        let reader_spun_odd = AtomicBool::new(false);
        let writer_entered = AtomicBool::new(false);
        let writer_blocked_completed = AtomicBool::new(false);
        let observed_retries = AtomicU64::new(0);
        std::thread::scope(|scope| {
            let mut book = discrete.lock_book();
            let pub_guard = discrete.publish_guard(&book);
            // Half-applied cross-domain move: source decremented to 512 while PublishGuard is odd.
            discrete.adjust_additive_locked(
                &mut book,
                PhysicalMemoryDomain::DiscreteDevice,
                ResourceCategory::GlobalKv,
                |slot| {
                    slot.backed_bytes = slot.backed_bytes.saturating_sub(512);
                    slot.occupied_bytes = slot.occupied_bytes.saturating_sub(512);
                    slot.live_bytes = slot.live_bytes.saturating_sub(512);
                },
            );

            let l_reader = Arc::clone(&discrete);
            let spun_ref = &reader_spun_odd;
            let retries_ref = &observed_retries;
            let reader_handle = scope.spawn(move || {
                let (snap, retries) = l_reader.snapshot_inner(|| {
                    spun_ref.store(true, Ordering::Release);
                });
                assert_eq!(
                    snap.effective_physical.backed_bytes, 1024,
                    "reader must never observe the half-applied 512-byte intermediate state"
                );
                assert_eq!(
                    snap.domain(PhysicalMemoryDomain::DiscreteDevice)
                        .backed_bytes,
                    512
                );
                assert_eq!(snap.domain(PhysicalMemoryDomain::HostRam).backed_bytes, 512);
                assert!(
                    snap.effective_physical.committed_physical_bytes() <= 1280
                        && snap
                            .domain(PhysicalMemoryDomain::DiscreteDevice)
                            .committed_physical_bytes()
                            <= 768
                );
                retries_ref.store(retries, Ordering::Release);
            });

            let l_writer = Arc::clone(&discrete);
            let w_entered_ref = &writer_entered;
            let w_done_ref = &writer_blocked_completed;
            let writer_handle = scope.spawn(move || {
                w_entered_ref.store(true, Ordering::Release);
                let mut extra = l_writer
                    .try_reserve(
                        ow4,
                        PhysicalMemoryDomain::DiscreteDevice,
                        ResourceCategory::GlobalKv,
                        256,
                    )
                    .expect("writer serializes cleanly on book after active publish completes");
                w_done_ref.store(true, Ordering::Release);
                extra
                    .try_transfer(
                        ow4,
                        PhysicalMemoryDomain::HostRam,
                        ResourceCategory::StagingBuffers,
                    )
                    .expect("256 fits in HostRam 1024 ceiling");
                extra.cancel();
            });

            while !reader_spun_odd.load(Ordering::Acquire) {
                std::thread::yield_now();
            }
            while !writer_entered.load(Ordering::Acquire) {
                std::thread::yield_now();
            }
            std::thread::yield_now();
            assert!(
                !writer_blocked_completed.load(Ordering::Acquire),
                "concurrent writer must wait on serialized book lock until active transaction finishes"
            );

            // Finish second half of cross-domain move before ending PublishGuard and unlocking book.
            discrete.adjust_additive_locked(
                &mut book,
                PhysicalMemoryDomain::HostRam,
                ResourceCategory::ExpertWeights,
                |slot| {
                    slot.backed_bytes = slot.backed_bytes.saturating_add(512);
                    slot.occupied_bytes = slot.occupied_bytes.saturating_add(512);
                    slot.live_bytes = slot.live_bytes.saturating_add(512);
                },
            );
            drop(pub_guard);
            drop(book);

            reader_handle.join().unwrap();
            writer_handle.join().unwrap();
        });
        assert!(
            observed_retries.load(Ordering::Acquire) >= 1,
            "lock-free snapshot reader must retry under odd PublishGuard contention"
        );
        assert!(writer_blocked_completed.load(Ordering::Acquire));

        {
            let mut book = discrete.lock_book();
            let _pub = discrete.publish_guard(&book);
            discrete.adjust_additive_locked(
                &mut book,
                PhysicalMemoryDomain::HostRam,
                ResourceCategory::ExpertWeights,
                |slot| {
                    slot.backed_bytes = slot.backed_bytes.saturating_sub(512);
                    slot.occupied_bytes = slot.occupied_bytes.saturating_sub(512);
                    slot.live_bytes = slot.live_bytes.saturating_sub(512);
                },
            );
            discrete.adjust_additive_locked(
                &mut book,
                PhysicalMemoryDomain::DiscreteDevice,
                ResourceCategory::GlobalKv,
                |slot| {
                    slot.backed_bytes = slot.backed_bytes.saturating_add(512);
                    slot.occupied_bytes = slot.occupied_bytes.saturating_add(512);
                    slot.live_bytes = slot.live_bytes.saturating_add(512);
                },
            );
        }
        drop(alloc_move);
        drop(alloc_keep);
        let post_phase4 = discrete.snapshot();
        assert_eq!(post_phase4.effective_physical.committed_physical_bytes(), 0);
        assert_eq!(
            discrete.domain_headroom(PhysicalMemoryDomain::DiscreteDevice),
            cap_dev
        );
        assert_eq!(
            discrete.domain_headroom(PhysicalMemoryDomain::HostRam),
            cap_host
        );
    }

    #[test]
    fn discrete_vs_unified_memory_domain_and_mixed_reservation_conservation() {
        use super::super::HostMemory;
        use super::super::moe_context::{HostFrame, TierInputs, TierShape};
        use crate::family::device_budget::KvPlan;

        // 1. Discrete topology separates device VRAM and host DRAM capacities strictly.
        let disc = Arc::new(ResourceLedger::discrete(24 * GIB, 64 * GIB));
        let d_ow = disc.register_owner(ResourceOwnerKind::Engine, "discrete");
        let _d1 = disc
            .try_reserve(
                d_ow,
                PhysicalMemoryDomain::DiscreteDevice,
                ResourceCategory::GlobalKv,
                8 * GIB,
            )
            .unwrap()
            .commit();
        let _d2 = disc
            .try_reserve(
                d_ow,
                PhysicalMemoryDomain::HostRam,
                ResourceCategory::GlobalKv,
                8 * GIB,
            )
            .unwrap()
            .commit();
        let dsnap = disc.snapshot();
        assert_eq!(dsnap.topology.total_physical_capacity_bytes(), 88 * GIB);
        assert_eq!(dsnap.effective_physical.backed_bytes, 16 * GIB);

        // 2. Unified topology accounts HostRam + DiscreteDevice + UnifiedMemory against one pool,
        //    never collapsing distinct HostRam and DiscreteDevice allocations via component_max,
        //    while capping DiscreteDevice reservations at working_set_ceiling.
        let u_facts = HostFacts::from_unified(36 * GIB).with_process_resident(2 * GIB);
        let unified = Arc::new(ResourceLedger::from_host_facts(
            &u_facts,
            28 * GIB,
            26 * GIB,
            0,
        ));
        let us_before = unified.snapshot();
        assert_eq!(us_before.topology.total_physical_capacity_bytes(), 36 * GIB);
        assert_eq!(us_before.topology.accelerator_budget_bytes(), 28 * GIB);
        let floor = u_facts.os_floor();
        let base_committed = us_before.effective_physical.committed_physical_bytes();
        assert_eq!(base_committed, floor + 2 * GIB);

        // adopt_tier_plan on unified system must preserve base_committed (no host double-count).
        let inputs = TierInputs::measured(
            TierShape::from_pack(2, 8, 2, 128 * MIB).unwrap(),
            (GIB, 0),
            KvPlan {
                positions: 512,
                bytes_per_position: 512 * 1024,
            },
            4 * GIB,
            HostFrame::with_default_terms(HostMemory::with_floor(36 * GIB, 30 * GIB, 4 * GIB)),
            0,
        );
        let plan = TierPlan::new(&inputs).unwrap();
        unified.adopt_tier_plan(TierPlanAdoption {
            plan: &plan,
            dense_bytes: GIB,
            kv_bytes: 256 * MIB,
            device_staging_bytes: 128 * MIB,
            device_expert_bytes: Some(512 * MIB),
            host_expert_bytes: Some(GIB),
            host_staging_bytes: 128 * MIB,
        });
        let us_adopted = unified.snapshot();
        assert_eq!(
            us_adopted.effective_physical.committed_physical_bytes(),
            base_committed,
            "unified adopt_tier_plan must not double-count shared physical RAM"
        );
        assert_eq!(
            us_adopted
                .category(
                    PhysicalMemoryDomain::UnifiedMemory,
                    ResourceCategory::StagingBuffers
                )
                .backed_bytes,
            256 * MIB
        );

        // Mixed-domain distinct reservations on Unified must be additive across categories & domains.
        let u_clean = Arc::new(ResourceLedger::unified(36 * GIB, Some(16 * GIB)));
        let o_host = u_clean.register_owner(ResourceOwnerKind::HostStepState, "host");
        let o_dev = u_clean.register_owner(ResourceOwnerKind::PagedKv, "dev");
        let h_alloc = u_clean
            .try_reserve(
                o_host,
                PhysicalMemoryDomain::HostRam,
                ResourceCategory::GlobalKv,
                10 * GIB,
            )
            .unwrap()
            .commit();
        let d_alloc = u_clean
            .try_reserve(
                o_dev,
                PhysicalMemoryDomain::DiscreteDevice,
                ResourceCategory::GlobalKv,
                10 * GIB,
            )
            .unwrap()
            .commit();
        let u_mix = u_clean.snapshot();
        assert_eq!(
            u_mix.effective_physical.committed_physical_bytes(),
            20 * GIB,
            "distinct HostRam + DiscreteDevice reservations on Unified must sum, never component_max"
        );
        // Remaining DiscreteDevice accelerator ceiling is 16G - 10G = 6G.
        assert_eq!(
            u_clean.domain_headroom(PhysicalMemoryDomain::DiscreteDevice),
            6 * GIB
        );
        assert!(
            u_clean
                .try_reserve(
                    o_dev,
                    PhysicalMemoryDomain::DiscreteDevice,
                    ResourceCategory::ExpertWeights,
                    7 * GIB,
                )
                .is_err()
        );
        drop(d_alloc);
        drop(h_alloc);
        assert_eq!(
            u_clean
                .snapshot()
                .effective_physical
                .committed_physical_bytes(),
            0
        );
    }

    #[test]
    fn adopt_tier_plan_qsa_index_keys_charged_once_in_global_kv_without_double_counting() {
        use super::super::HostMemory;
        use super::super::moe_context::{
            HostFrame, KvFormat, KvGeometry, StreamedMoeLoadPlan, TierInputs, TierShape,
        };
        use crate::family::device_budget::KvPlan;
        use crate::family::step::layout::QsaIndexFormat;

        let facts = HostFacts::from_meminfo(
            "qsa-ledger",
            &format!(
                "MemTotal: {} kB\nMemAvailable: {} kB\n",
                (64 * GIB) >> 10,
                (52 * GIB) >> 10
            ),
            None,
        )
        .unwrap()
        .with_process_resident(2 * GIB);

        // Flash-Next 48-layer / 12-QSA-layer geometry at 256K admitted capacity under a 21 GiB budget.
        let shape = TierShape::from_pack(48, 512, 10, 512 * 48 * 2_046_400).unwrap();
        let geometry = KvGeometry {
            cached_layers: 12,
            heads_kv: 2,
            head_dim: 256,
            idx_dim: 128,
            ratio: 4,
        };
        let trunk_bytes = 3_993_326_080u64;
        let delta_state_bytes = 117_669_888u64;
        let lease_free = 21 * GIB;
        let base_inputs = TierInputs::measured(
            shape,
            (trunk_bytes, delta_state_bytes),
            KvPlan {
                positions: 1,
                bytes_per_position: 1,
            },
            lease_free,
            HostFrame::with_default_terms(HostMemory::of(&facts)),
            256 * MIB,
        );
        let plan_base = StreamedMoeLoadPlan::from_geometry(
            ("qsa-test", "qsa-test-budget"),
            shape,
            geometry,
            (trunk_bytes, 0, delta_state_bytes, 0),
            base_inputs,
        )
        .unwrap();

        let load_f32 = plan_base
            .with_index_format(QsaIndexFormat::F32)
            .at_context(262_144, KvFormat::F16, 11)
            .unwrap();
        let load_q8 = plan_base
            .with_index_format(QsaIndexFormat::Int8G32)
            .at_context(262_144, KvFormat::F16, 11)
            .unwrap();

        // Exact 256K QSA index savings: 12 layers * 65,536 blocks * (512 - 136) B = 295,698,432 B (282 MiB).
        assert_eq!(load_f32.kv_bytes - load_q8.kv_bytes, 295_698_432);
        assert_eq!(
            load_q8.context.plan.slots_per_layer() - load_f32.context.plan.slots_per_layer(),
            3
        );

        // Adopt post-allocation device memory for both formats: QSA IndexKeys are already packed in
        // load.kv_bytes (ArenaStatePlan) and adopted ONCE under ResourceCategory::GlobalKv.
        let total_vram = 24 * GIB;
        let driver_overhead = 512 * MIB;
        for (load, label) in [(&load_f32, "f32"), (&load_q8, "int8g32")] {
            let bank_bytes = load.context.plan.bank_bytes();
            let post_alloc_used = trunk_bytes + load.kv_bytes + bank_bytes + driver_overhead;
            let free_after = total_vram - post_alloc_used;
            let ledger = ResourceLedger::from_host_facts(&facts, total_vram, free_after, 0);
            ledger.adopt_tier_plan(TierPlanAdoption {
                plan: &load.context.plan,
                dense_bytes: load.trunk_bytes,
                kv_bytes: load.kv_bytes,
                device_staging_bytes: 0,
                device_expert_bytes: Some(bank_bytes),
                host_expert_bytes: Some(0),
                host_staging_bytes: 0,
            });
            let snap = ledger.snapshot();
            let dev = snap.domain(PhysicalMemoryDomain::DiscreteDevice);
            assert_eq!(
                dev.committed_physical_bytes(),
                post_alloc_used,
                "{label}: adopting QSA arena kv+index bytes must conserve physical VRAM without double-counting"
            );
            assert_eq!(
                dev.external_usage_bytes, driver_overhead,
                "{label}: only non-adopted driver overhead remains in external_usage_bytes"
            );
            assert_eq!(
                snap.category(
                    PhysicalMemoryDomain::DiscreteDevice,
                    ResourceCategory::GlobalKv
                )
                .backed_bytes,
                load.kv_bytes,
                "{label}: GlobalKv adopts combined KV planes + QSA IndexKeys exactly once"
            );
            assert_eq!(
                snap.category(
                    PhysicalMemoryDomain::DiscreteDevice,
                    ResourceCategory::ExpertWeights
                )
                .backed_bytes,
                bank_bytes
            );
        }
    }

    #[test]
    fn record_expert_residency_conserves_discrete_totals_and_separates_pinned_host_bytes() {
        let total_vram = 24 * GIB;
        let free_vram = 6 * GIB; // 18 GiB already allocated on device at startup
        let ledger =
            ResourceLedger::discrete_with_device_snapshot(total_vram, free_vram, 0, 64 * GIB);
        let before = ledger.snapshot();
        assert_eq!(
            before
                .domain(PhysicalMemoryDomain::DiscreteDevice)
                .committed_physical_bytes(),
            18 * GIB
        );

        let occ = crate::expert_tier::LayerOccupancySnapshot {
            resident_bytes: 12 * GIB,
            staging_bytes: 64 << 20,
            draining_bytes: 32 << 20,
            poisoned_bytes: 16 << 20,
            pinned_live_bytes: 2 * GIB,
            reclaimable_bytes: 10 * GIB,
            temporary_peak_bytes: 96 << 20,
            resident_blocks: 240,
            staging_blocks: 2,
            draining_blocks: 1,
            poisoned_blocks: 1,
        };
        ledger.record_expert_residency(ExpertResidencyLedgerInput {
            logical_expert_bytes: 16 * GIB,
            occupancy: occ,
            device_staging_bytes: 64 << 20,
            device_staging_reclaimable_bytes: 0,
            host_pinned_expert_bytes: 4 * GIB,
            host_pinned_staging_bytes: 128 << 20,
            host_pageable_staging_bytes: 0,
            transient_migration_bytes: 0,
            adopt_preallocated: true,
        });

        let snap = ledger.snapshot();
        let dev = snap.domain(PhysicalMemoryDomain::DiscreteDevice);
        let host = snap.domain(PhysicalMemoryDomain::HostRam);
        // Startup adoption reclassifies device bytes from unattributed external without inflating committed VRAM.
        assert_eq!(dev.committed_physical_bytes(), 18 * GIB);
        let dev_exp = snap.category(
            PhysicalMemoryDomain::DiscreteDevice,
            ResourceCategory::ExpertWeights,
        );
        assert_eq!(dev_exp.logical_bytes, 16 * GIB);
        assert_eq!(dev_exp.backed_bytes, (12 * GIB) + (32 << 20) + (16 << 20));
        assert_eq!(dev_exp.occupied_bytes, 12 * GIB);
        assert_eq!(dev_exp.live_bytes, 2 * GIB);
        assert_eq!(dev_exp.reclaimable_bytes, 10 * GIB);
        assert_eq!(dev_exp.transient_peak_bytes, 96 << 20);
        let dev_stage = snap.category(
            PhysicalMemoryDomain::DiscreteDevice,
            ResourceCategory::StagingBuffers,
        );
        assert_eq!(dev_stage.backed_bytes, 128 << 20);
        assert_eq!(host.pinned_bytes, (4 * GIB) + (128 << 20));

        // Scoped transient guard raises ExpertWeights transient peak and restores on drop.
        {
            let _guard = ledger.scoped_expert_transient_peak(512 << 20);
            let during = ledger.pressure_headroom(Some(5 * GIB), 0, 4);
            assert_eq!(during.transient_migration_overlap_bytes, 512 << 20);
            // Live driver free (5 GiB -> 19 GiB committed) is more conservative than 18 GiB snapshot.
            assert_eq!(during.device.committed_physical_bytes, 19 * GIB);
            assert_eq!(during.host_pinned_bytes, (4 * GIB) + (128 << 20));
        }
        let after = ledger.snapshot();
        assert_eq!(
            after
                .category(
                    PhysicalMemoryDomain::DiscreteDevice,
                    ResourceCategory::ExpertWeights,
                )
                .transient_peak_bytes,
            96 << 20
        );
    }

    #[test]
    fn record_expert_residency_on_unified_topology_avoids_double_counting() {
        let ledger = ResourceLedger::unified(32 * GIB, Some(24 * GIB));
        let occ = crate::expert_tier::LayerOccupancySnapshot {
            resident_bytes: 8 * GIB,
            staging_bytes: 64 << 20,
            reclaimable_bytes: 4 * GIB,
            resident_blocks: 128,
            ..crate::expert_tier::LayerOccupancySnapshot::default()
        };
        ledger.record_expert_residency(ExpertResidencyLedgerInput {
            logical_expert_bytes: 12 * GIB,
            occupancy: occ,
            device_staging_bytes: 0,
            device_staging_reclaimable_bytes: 0,
            host_pinned_expert_bytes: 2 * GIB,
            host_pinned_staging_bytes: 64 << 20,
            host_pageable_staging_bytes: 0,
            transient_migration_bytes: 0,
            adopt_preallocated: false,
        });
        let snap = ledger.snapshot();
        assert_eq!(
            snap.domain(PhysicalMemoryDomain::DiscreteDevice)
                .committed_physical_bytes(),
            0
        );
        assert_eq!(
            snap.domain(PhysicalMemoryDomain::HostRam)
                .committed_physical_bytes(),
            0
        );
        let unified = snap.domain(PhysicalMemoryDomain::UnifiedMemory);
        assert_eq!(
            unified.committed_physical_bytes(),
            (10 * GIB) + (128 << 20),
            "distinct expert + pinned staging allocations charged once in UnifiedMemory"
        );
        assert_eq!(unified.pinned_bytes, (2 * GIB) + (64 << 20));
        assert_eq!(
            snap.effective_physical.committed_physical_bytes(),
            unified.committed_physical_bytes()
        );
    }

    #[test]
    fn owner_scoped_expert_and_kv_staging_sum_additively_and_prevent_overcommit_discrete() {
        // 24 GiB VRAM + 32 GiB Host RAM + 16 GiB Local NVMe (representative RTX 3090 workstation).
        let ledger = Arc::new(ResourceLedger::discrete(24 * GIB, 32 * GIB));
        let kv_owner = ledger.register_owner(ResourceOwnerKind::SessionPark, "honeycomb-kv");
        let exp_owner = ledger.register_owner(ResourceOwnerKind::ExpertPool, "expert-store");

        // 1. Active KV commits 8 GiB VRAM + 256 MiB VRAM staging + 1 GiB Host RAM staging.
        let kv_vram = ledger
            .try_reserve(
                kv_owner,
                PhysicalMemoryDomain::DiscreteDevice,
                ResourceCategory::GlobalKv,
                8 * GIB,
            )
            .expect("admit 8 GiB active KV VRAM")
            .commit();
        let kv_vram_stage = ledger
            .try_reserve(
                kv_owner,
                PhysicalMemoryDomain::DiscreteDevice,
                ResourceCategory::StagingBuffers,
                256 * MIB,
            )
            .expect("admit 256 MiB KV VRAM staging")
            .commit();
        let kv_host_stage = ledger
            .try_reserve(
                kv_owner,
                PhysicalMemoryDomain::HostRam,
                ResourceCategory::StagingBuffers,
                GIB,
            )
            .expect("admit 1 GiB KV host staging")
            .commit();
        // Record 12 GiB Local NVMe KV + Honeycomb usage inside the 16 GiB NVMe quota.
        ledger.record_local_nvme_budget(LocalNvmeBudgetInput {
            total_quota_bytes: 16 * GIB,
            kv_disk_quota_bytes: 8 * GIB,
            kv_disk_used_bytes: 6 * GIB,
            kv_disk_committed_bytes: 6 * GIB,
            honeycomb_quota_bytes: 8 * GIB,
            honeycomb_used_bytes: 6 * GIB,
            honeycomb_committed_bytes: 6 * GIB,
            honeycomb_physical_bytes: Some(6 * GIB),
            ..Default::default()
        });

        // 2. Concurrent ExpertPool publishes 14 GiB VRAM experts + 128 MiB VRAM staging
        //    + 2 GiB pinned host experts + 64 MiB pinned staging + 192 MiB pageable transfer_host_buf.
        let occ = crate::expert_tier::LayerOccupancySnapshot {
            resident_bytes: 14 * GIB,
            staging_bytes: 128 * MIB,
            reclaimable_bytes: 10 * GIB,
            resident_blocks: 256,
            staging_blocks: 2,
            ..crate::expert_tier::LayerOccupancySnapshot::default()
        };
        ledger.record_expert_residency_for_owner(
            Some(exp_owner),
            ExpertResidencyLedgerInput {
                logical_expert_bytes: 20 * GIB,
                occupancy: occ,
                device_staging_bytes: 0,
                device_staging_reclaimable_bytes: 0,
                host_pinned_expert_bytes: 2 * GIB,
                host_pinned_staging_bytes: 64 * MIB,
                host_pageable_staging_bytes: 192 * MIB,
                transient_migration_bytes: 0,
                adopt_preallocated: false,
            },
        );

        // Both StagingBuffers overlays must add without clobbering across VRAM and Host RAM.
        let snap = ledger.snapshot();
        assert_eq!(
            snap.category(
                PhysicalMemoryDomain::DiscreteDevice,
                ResourceCategory::StagingBuffers
            )
            .backed_bytes,
            (256 + 128) * MIB,
            "KV and ExpertPool VRAM staging must sum additively"
        );
        let host_stage = snap.category(
            PhysicalMemoryDomain::HostRam,
            ResourceCategory::StagingBuffers,
        );
        assert_eq!(
            host_stage.backed_bytes,
            GIB + (64 + 192) * MIB,
            "KV staging + ExpertPool pinned + pageable transfer_host_buf must sum additively"
        );
        assert_eq!(
            host_stage.pinned_bytes,
            64 * MIB,
            "pageable transfer_host_buf must not inflate pinned_bytes"
        );

        // 3. Overcommit refusal: VRAM has 24 GiB - (8 + 14) GiB - 384 MiB = 1664 MiB left.
        //    A 2 GiB KV expansion must be refused while ExpertPool holds its residency.
        let vram_over = ledger.try_reserve(
            kv_owner,
            PhysicalMemoryDomain::DiscreteDevice,
            ResourceCategory::GlobalKv,
            2 * GIB,
        );
        assert!(
            vram_over.is_err(),
            "combined expert + KV + staging must refuse VRAM overcommit"
        );
        // Host RAM has 32 GiB - (1 GiB + 2 GiB + 256 MiB) = 28.75 GiB left -> 30 GiB refused.
        let host_over = ledger.try_reserve(
            kv_owner,
            PhysicalMemoryDomain::HostRam,
            ResourceCategory::SessionState,
            30 * GIB,
        );
        assert!(
            host_over.is_err(),
            "combined expert + KV host staging must refuse Host RAM overcommit"
        );
        // Local NVMe has 16 GiB - 12 GiB = 4 GiB left -> 5 GiB refused.
        let nvme_over = ledger.try_reserve(
            kv_owner,
            PhysicalMemoryDomain::LocalNvme,
            ResourceCategory::SessionState,
            5 * GIB,
        );
        assert!(
            nvme_over.is_err(),
            "shared Local NVMe budget must refuse overcommit"
        );

        // 4. Releasing ExpertPool overlay restores exact VRAM/RAM headroom while preserving KV.
        ledger.remove_owner_overlay(exp_owner);
        let after = ledger.snapshot();
        assert_eq!(
            after
                .category(
                    PhysicalMemoryDomain::DiscreteDevice,
                    ResourceCategory::StagingBuffers
                )
                .backed_bytes,
            256 * MIB,
            "removing ExpertPool overlay must preserve KV VRAM staging intact"
        );
        assert_eq!(
            after
                .category(
                    PhysicalMemoryDomain::HostRam,
                    ResourceCategory::StagingBuffers
                )
                .backed_bytes,
            GIB,
            "removing ExpertPool overlay must preserve KV Host RAM staging intact"
        );
        // Now the 2 GiB KV expansion succeeds cleanly.
        let admitted = ledger
            .try_reserve(
                kv_owner,
                PhysicalMemoryDomain::DiscreteDevice,
                ResourceCategory::GlobalKv,
                2 * GIB,
            )
            .expect("2 GiB KV expansion succeeds after ExpertPool release");
        drop(admitted);
        drop(kv_host_stage);
        drop(kv_vram_stage);
        drop(kv_vram);
    }

    #[test]
    fn expert_ledger_binding_and_kv_staging_coexist_on_unified_topology_without_double_count() {
        let ledger = Arc::new(ResourceLedger::unified(32 * GIB, Some(24 * GIB)));
        let kv_owner = ledger.register_owner(ResourceOwnerKind::SessionPark, "unified-kv");
        let kv_stage = ledger
            .try_reserve(
                kv_owner,
                PhysicalMemoryDomain::HostRam,
                ResourceCategory::StagingBuffers,
                512 * MIB,
            )
            .expect("admit unified KV staging")
            .commit();

        {
            let mut binding = ExpertLedgerBinding::default();
            let occ = crate::expert_tier::LayerOccupancySnapshot {
                resident_bytes: 8 * GIB,
                staging_bytes: 64 * MIB,
                reclaimable_bytes: 4 * GIB,
                resident_blocks: 128,
                ..crate::expert_tier::LayerOccupancySnapshot::default()
            };
            binding.bind_with_host_pinned(&ledger, 12 * GIB, 0, 2 * GIB, 64 * MIB, occ, false);

            let snap = ledger.snapshot();
            let unified = snap.domain(PhysicalMemoryDomain::UnifiedMemory);
            // 512 MiB KV staging + 8 GiB resident experts + 2 GiB pinned experts + 128 MiB expert staging.
            assert_eq!(
                unified.committed_physical_bytes(),
                (10 * GIB) + (640 * MIB),
                "unified KV + ExpertLedgerBinding must sum additively once without double-counting"
            );
            assert_eq!(
                snap.category(
                    PhysicalMemoryDomain::UnifiedMemory,
                    ResourceCategory::StagingBuffers
                )
                .backed_bytes,
                640 * MIB
            );
        }

        // Dropping ExpertLedgerBinding removes only its ExpertPool owner overlay, leaving KV intact.
        let after = ledger.snapshot();
        assert_eq!(
            after
                .domain(PhysicalMemoryDomain::UnifiedMemory)
                .committed_physical_bytes(),
            512 * MIB
        );
        drop(kv_stage);
        assert_eq!(
            ledger
                .snapshot()
                .domain(PhysicalMemoryDomain::UnifiedMemory)
                .committed_physical_bytes(),
            0
        );
    }

    #[test]
    fn logical_and_va_reservations_normalize_unified_domain_and_preserve_savings() {
        let ledger = Arc::new(ResourceLedger::unified(36 * GIB, Some(28 * GIB)));
        let owner = ledger.register_owner(ResourceOwnerKind::PagedKv, "unified-va");

        // Reserve logical + VA via DiscreteDevice and add logical bytes via HostRam on a Unified
        // ledger; all logical/VA accounting must land in UnifiedMemory matching CommittedAllocation.
        let log_guard = ledger.reserve_logical(
            owner,
            PhysicalMemoryDomain::DiscreteDevice,
            ResourceCategory::GlobalKv,
            16 * GIB,
            16 * GIB + 64 * MIB,
        );
        ledger.add_logical_bytes(
            PhysicalMemoryDomain::HostRam,
            ResourceCategory::GlobalKv,
            2 * GIB,
        );
        let quota = Arc::new(crate::family::mem::quota::Quota::with_resource_ledger(
            (128 * MIB) as usize,
            (512 * MIB) as usize,
            Arc::clone(&ledger),
            PhysicalMemoryDomain::HostRam,
            ResourceCategory::GlobalKv,
        ));
        let physical = ledger
            .try_reserve(
                owner,
                PhysicalMemoryDomain::DiscreteDevice,
                ResourceCategory::GlobalKv,
                4 * GIB,
            )
            .expect("4 GiB fits")
            .commit();

        let snap = ledger.snapshot();
        // Raw DiscreteDevice / HostRam slots must stay zeroed because slot_domain normalized both to UnifiedMemory.
        assert_eq!(
            snap.category(
                PhysicalMemoryDomain::DiscreteDevice,
                ResourceCategory::GlobalKv
            ),
            ResourceMetrics::ZERO
        );
        assert_eq!(
            snap.category(PhysicalMemoryDomain::HostRam, ResourceCategory::GlobalKv),
            ResourceMetrics::ZERO
        );
        let um = snap.category(
            PhysicalMemoryDomain::UnifiedMemory,
            ResourceCategory::GlobalKv,
        );
        assert_eq!(um.logical_bytes, 18 * GIB + 512 * MIB);
        assert_eq!(um.reserved_va_bytes, 16 * GIB + 64 * MIB);
        assert_eq!(um.backed_bytes, 4 * GIB + 128 * MIB);
        assert_eq!(
            um.virtualization_savings_bytes(),
            (18 * GIB + 512 * MIB) - (4 * GIB + 128 * MIB)
        );
        assert_eq!(
            snap.effective_physical.virtualization_savings_bytes(),
            um.virtualization_savings_bytes()
        );
        // Logical + VA reservations must consume zero physical headroom beyond actual physical backing,
        // while HostRam quota deducts from the unified pool without eating the DiscreteDevice ceiling.
        assert_eq!(
            ledger.domain_headroom(PhysicalMemoryDomain::DiscreteDevice),
            24 * GIB
        );
        assert_eq!(
            ledger.domain_headroom(PhysicalMemoryDomain::UnifiedMemory),
            32 * GIB - 128 * MIB
        );

        ledger.sub_logical_bytes(
            PhysicalMemoryDomain::HostRam,
            ResourceCategory::GlobalKv,
            2 * GIB,
        );
        drop(quota);
        drop(physical);
        log_guard.cancel();

        let end = ledger.snapshot();
        assert_eq!(
            end.effective_physical,
            ResourceMetrics {
                peak_live_bytes: 4 * GIB + 128 * MIB,
                ..ResourceMetrics::ZERO
            }
        );
        assert_eq!(
            ledger.domain_headroom(PhysicalMemoryDomain::DiscreteDevice),
            28 * GIB
        );
    }

    #[test]
    fn record_pooled_kv_reconciles_with_additive_allocations_vmm_and_quarantine() {
        let ledger = Arc::new(ResourceLedger::discrete(24 * GIB, 64 * GIB));
        let add_owner = ledger.register_owner(ResourceOwnerKind::Engine, "additive");
        let vmm_owner = ledger.register_owner(ResourceOwnerKind::PagedKv, "vmm");
        let quota_owner = Arc::new(crate::family::mem::quota::Quota::with_resource_ledger(
            (256 * MIB) as usize,
            GIB as usize,
            Arc::clone(&ledger),
            PhysicalMemoryDomain::DiscreteDevice,
            ResourceCategory::GlobalKv,
        ));
        let additive_alloc = ledger
            .try_reserve(
                add_owner,
                PhysicalMemoryDomain::DiscreteDevice,
                ResourceCategory::GlobalKv,
                2 * GIB,
            )
            .unwrap()
            .commit();
        let hooks = ledger.vmm_hooks(
            vmm_owner,
            PhysicalMemoryDomain::DiscreteDevice,
            ResourceCategory::GlobalKv,
        );
        let c_live = hooks.reserve_physical(GIB).unwrap();
        let p_live = hooks.commit_allocated(c_live);
        let c_quar = hooks.reserve_physical(512 * MIB).unwrap();
        let p_quar = hooks.commit_allocated(c_quar);
        hooks.mark_quarantined(&p_quar, "interleave_test_quarantine");

        // Interleave record_pooled_kv updates before and after additive mutations/drops.
        let dummy_pool = CellPool::new(1024);
        let push_pooled = |backed_kv: u64, credits_cells: usize| {
            ledger.record_pooled_kv(PooledKvLedgerInput {
                domain: PhysicalMemoryDomain::DiscreteDevice,
                pool: &dummy_pool,
                summary: PooledKvBackingSummary::LinearPerPart {
                    fixed_bytes_per_part: 0,
                    bytes_per_cell: 1 << 20,
                },
                total_parts: 2,
                reclaimable_parts: 0,
                logical_parts_ceiling: 4,
                backed_linear_kv_bytes: backed_kv,
                logical_kv_bytes: 8 * GIB,
                active_occupied_tokens: 1024,
                warm_idle_kv_bytes: 0,
                pending_credit_cells: credits_cells,
                logical_ceiling_cells: 8192,
                transient_resize_bytes: 0,
            });
        };

        push_pooled(4 * GIB, 128);
        let m1 = ledger.snapshot().category(
            PhysicalMemoryDomain::DiscreteDevice,
            ResourceCategory::GlobalKv,
        );
        // Expected backed = 4G (pooled) + 2G (CommittedAllocation) + 256M (Quota) + 1G (live VMM) + 512M (quar VMM)
        assert_eq!(m1.backed_bytes, 7 * GIB + 768 * MIB);
        assert_eq!(m1.outstanding_credits, 128 * MIB);
        assert_eq!(m1.quarantined_bytes, 512 * MIB);

        // Dropping additive allocation & Quota while pooled is active must neither underflow nor
        // clobber pooled backing, nor release quarantined VMM backing.
        drop(additive_alloc);
        drop(quota_owner);
        hooks.release_physical(p_live);

        let m2 = ledger.snapshot().category(
            PhysicalMemoryDomain::DiscreteDevice,
            ResourceCategory::GlobalKv,
        );
        assert_eq!(m2.backed_bytes, 4 * GIB + 512 * MIB);
        assert_eq!(m2.quarantined_bytes, 512 * MIB);

        // Clearing pooled KV via PagedCowPool(0) / bytes_per_cell=0 must leave quarantined bytes intact!
        ledger.record_pooled_kv(PooledKvLedgerInput {
            domain: PhysicalMemoryDomain::DiscreteDevice,
            pool: &dummy_pool,
            summary: PooledKvBackingSummary::LinearPerPart {
                fixed_bytes_per_part: 0,
                bytes_per_cell: 0,
            },
            total_parts: 0,
            reclaimable_parts: 0,
            logical_parts_ceiling: 0,
            backed_linear_kv_bytes: 0,
            logical_kv_bytes: 0,
            active_occupied_tokens: 0,
            warm_idle_kv_bytes: 0,
            pending_credit_cells: 0,
            logical_ceiling_cells: 0,
            transient_resize_bytes: 0,
        });
        let m3 = ledger.snapshot().category(
            PhysicalMemoryDomain::DiscreteDevice,
            ResourceCategory::GlobalKv,
        );
        assert_eq!(m3.backed_bytes, 512 * MIB);
        assert_eq!(m3.quarantined_bytes, 512 * MIB);
        assert_eq!(
            ledger.domain_headroom(PhysicalMemoryDomain::DiscreteDevice),
            24 * GIB - 512 * MIB
        );

        assert_eq!(
            ledger.confirm_quarantined_release(p_quar).unwrap(),
            512 * MIB
        );
        assert_eq!(
            ledger.snapshot().category(
                PhysicalMemoryDomain::DiscreteDevice,
                ResourceCategory::GlobalKv
            ),
            ResourceMetrics {
                peak_live_bytes: 3 * GIB + 256 * MIB,
                ..ResourceMetrics::ZERO
            }
        );
    }

    #[test]
    fn vmm_hooks_aggregate_credit_subdivision_concurrent_and_partial_conservation() {
        use crate::kernels::vmm_core::VmmCreditSubdivider;

        let cap = 1024 * MIB;
        let ledger = Arc::new(ResourceLedger::discrete(cap, 2 * GIB));
        let owner = ledger.register_owner(ResourceOwnerKind::ProgressiveKv, "subdivider");
        let hooks = ledger.vmm_hooks(
            owner,
            PhysicalMemoryDomain::DiscreteDevice,
            ResourceCategory::GlobalKv,
        );

        // 1. Deterministic parent/child split + partial commitment + child release before parent drop.
        let mut parent = ledger
            .try_reserve(
                owner,
                PhysicalMemoryDomain::DiscreteDevice,
                ResourceCategory::GlobalKv,
                256 * MIB,
            )
            .expect("reserve 256 MiB parent");
        assert_eq!(
            ledger.domain_headroom(PhysicalMemoryDomain::DiscreteDevice),
            cap - 256 * MIB
        );

        let other_ledger = Arc::new(ResourceLedger::discrete(cap, 2 * GIB));
        let other_owner_foreign =
            other_ledger.register_owner(ResourceOwnerKind::ProgressiveKv, "foreign");
        let mut foreign_res = other_ledger
            .try_reserve(
                other_owner_foreign,
                PhysicalMemoryDomain::DiscreteDevice,
                ResourceCategory::GlobalKv,
                64 * MIB,
            )
            .unwrap();
        assert!(hooks.slice_reservation(&mut foreign_res, 32 * MIB).is_err());
        assert_eq!(foreign_res.reserved_bytes(), 64 * MIB);
        foreign_res.cancel();

        let slice_tok = hooks
            .slice_reservation(&mut parent, 128 * MIB)
            .expect("slice 128 MiB without double-reservation");
        // Slicing must not change total outstanding credits (zero double reservation!).
        assert_eq!(parent.reserved_bytes(), 128 * MIB);
        assert_eq!(
            ledger.domain_headroom(PhysicalMemoryDomain::DiscreteDevice),
            cap - 256 * MIB
        );

        let (child1, child2) = {
            let mut sub = VmmCreditSubdivider::from_pre_reserved(&hooks, slice_tok);
            let s1 = sub.take_slice(32 * MIB).unwrap();
            let s2 = sub.take_slice(48 * MIB).unwrap();
            let unused = sub.take_slice(16 * MIB).unwrap();
            sub.return_slice(unused);
            let p1 = hooks.commit_allocated(s1);
            let p2 = hooks.commit_allocated(s2);
            // Subdivider drops here -> remaining 48 MiB of the 128 MiB slice returns cleanly!
            (p1, p2)
        };
        let mid_snap = ledger.snapshot();
        let mid_cat = mid_snap.category(
            PhysicalMemoryDomain::DiscreteDevice,
            ResourceCategory::GlobalKv,
        );
        assert_eq!(mid_cat.backed_bytes, 80 * MIB);
        assert_eq!(mid_cat.outstanding_credits, 128 * MIB);
        assert_eq!(
            ledger.domain_headroom(PhysicalMemoryDomain::DiscreteDevice),
            cap - 208 * MIB
        );

        // Release child1 while parent still holds 128 MiB unspent credit -> exact credit preserved!
        hooks.release_physical(child1);
        assert_eq!(
            ledger
                .snapshot()
                .category(
                    PhysicalMemoryDomain::DiscreteDevice,
                    ResourceCategory::GlobalKv
                )
                .outstanding_credits,
            128 * MIB
        );
        assert_eq!(
            ledger
                .snapshot()
                .category(
                    PhysicalMemoryDomain::DiscreteDevice,
                    ResourceCategory::GlobalKv
                )
                .backed_bytes,
            48 * MIB
        );

        // Release parent before child2 -> child2 stays conservatively backed until its own release!
        parent.cancel();
        assert_eq!(
            ledger
                .snapshot()
                .category(
                    PhysicalMemoryDomain::DiscreteDevice,
                    ResourceCategory::GlobalKv
                )
                .outstanding_credits,
            0
        );
        assert_eq!(
            ledger
                .snapshot()
                .category(
                    PhysicalMemoryDomain::DiscreteDevice,
                    ResourceCategory::GlobalKv
                )
                .backed_bytes,
            48 * MIB
        );
        hooks.release_physical(child2);
        assert_eq!(
            ledger.domain_headroom(PhysicalMemoryDomain::DiscreteDevice),
            cap
        );

        // 2. Concurrent multi-threaded aggregate subdivision, partial commit, cancellation, and drop.
        std::thread::scope(|scope| {
            for t in 0..8u64 {
                let l = Arc::clone(&ledger);
                scope.spawn(move || {
                    let ow = l.register_owner(ResourceOwnerKind::Engine, "conc-sub");
                    let hk = l.vmm_hooks(
                        ow,
                        PhysicalMemoryDomain::DiscreteDevice,
                        ResourceCategory::GlobalKv,
                    );
                    for iter in 0..24u64 {
                        let agg_bytes = (8 + ((t + iter) % 4) * 4) * MIB;
                        if let Ok(mut agg) = l.try_reserve(
                            ow,
                            PhysicalMemoryDomain::DiscreteDevice,
                            ResourceCategory::GlobalKv,
                            agg_bytes,
                        ) {
                            let child_res = agg.split(agg_bytes / 2).expect("split half");
                            let tok = hk.adopt_reservation(child_res).expect("adopt");
                            let mut sub = VmmCreditSubdivider::from_pre_reserved(&hk, tok);
                            let mut tokens = Vec::new();
                            while sub.remaining_bytes() >= 2 * MIB && tokens.len() < 2 {
                                let sl = sub.take_slice(2 * MIB).unwrap();
                                tokens.push(hk.commit_allocated(sl));
                            }
                            if iter.is_multiple_of(3) {
                                sub.finish();
                                agg.cancel();
                            } else {
                                drop(agg);
                                drop(sub);
                            }
                            for p in tokens {
                                hk.release_physical(p);
                            }
                        }
                        let snap = l.snapshot();
                        assert!(
                            snap.domain(PhysicalMemoryDomain::DiscreteDevice)
                                .committed_physical_bytes()
                                <= cap
                        );
                    }
                });
            }
        });

        let end_snap = ledger.snapshot();
        assert_eq!(end_snap.effective_physical.committed_physical_bytes(), 0);
        assert_eq!(end_snap.effective_physical.outstanding_credits, 0);
        assert_eq!(end_snap.effective_physical.backed_bytes, 0);
        assert_eq!(
            ledger.domain_headroom(PhysicalMemoryDomain::DiscreteDevice),
            cap
        );
    }

    #[test]
    fn owner_independent_quarantine_survives_buffer_pool_drop_and_refuses_double_release() {
        use crate::family::execution_identity::DeviceRef;
        use crate::kernels::vmm_core::{
            VmmBackingCore, VmmDeviceCapabilities, VmmDriverError, VmmDriverOps, VmmProbeSnapshot,
        };
        use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};

        #[derive(Clone, Default)]
        struct HostQuarantineDriver {
            terminal: Arc<AtomicBool>,
            next_handle: Arc<AtomicU64>,
        }

        impl VmmDriverOps for HostQuarantineDriver {
            fn device_ordinal(&self) -> i32 {
                0
            }
            fn is_terminal(&self) -> bool {
                self.terminal.load(AtomicOrdering::Acquire)
            }
            fn capture_window_open(&self) -> bool {
                false
            }
            fn reserve_va(&self, _bytes: usize, _alignment: usize) -> Result<u64, VmmDriverError> {
                Ok(0x1_0000_0000)
            }
            fn free_va(&self, _va: u64, _bytes: usize) -> Result<(), VmmDriverError> {
                Ok(())
            }
            fn create_physical(&self, _bytes: usize) -> Result<u64, VmmDriverError> {
                Ok(self.next_handle.fetch_add(1, AtomicOrdering::Relaxed) + 1)
            }
            fn release_physical(&self, _handle: u64) -> Result<(), VmmDriverError> {
                Ok(())
            }
            fn map_chunk(
                &self,
                _va: u64,
                _bytes: usize,
                _handle: u64,
            ) -> Result<(), VmmDriverError> {
                Ok(())
            }
            fn set_access_rw(&self, _va: u64, _bytes: usize) -> Result<(), VmmDriverError> {
                Ok(())
            }
            fn set_access_none(&self, _va: u64, _bytes: usize) -> Result<(), VmmDriverError> {
                Ok(())
            }
            fn unmap_chunk(&self, _va: u64, _bytes: usize) -> Result<(), VmmDriverError> {
                Ok(())
            }
            fn zero_and_fence(&self, _va: u64, _bytes: usize) -> Result<(), VmmDriverError> {
                Ok(())
            }
            fn wait_fence(&self, _fence_id: u64) -> Result<(), VmmDriverError> {
                Ok(())
            }
        }

        let g = (2 * MIB) as usize;
        let dev_cap = 4 * (2 * MIB);
        let ledger = Arc::new(ResourceLedger::discrete(dev_cap, 16 * MIB));
        let model_owner = ledger.register_owner(ResourceOwnerKind::ResidencyModel, "kv-owner");
        let other_owner = ledger.register_owner(ResourceOwnerKind::Engine, "competing-model");

        let dev_ref = DeviceRef {
            name: Some("test-gpu".to_owned()),
            uuid: None,
            compute_capability: Some("8.6".to_owned()),
            sm_count: Some(82),
            vram_total_bytes: Some(dev_cap),
            driver: None,
            cuda_runtime: None,
            unified_addressing: Some(true),
            managed_memory: Some(true),
            integrated: None,
            pcie_link: None,
        };
        let caps = VmmDeviceCapabilities::evaluate(
            0,
            &dev_ref,
            false,
            VmmProbeSnapshot {
                supported: true,
                min_granularity: g,
                recommended_granularity: g,
                refusal_hint: None,
            },
        );
        let drv = HostQuarantineDriver::default();

        // Scope owns buffer + hooks; buffer closes while backend is terminal so chunk 0..2
        // quarantine inside ResourceLedger before buffer + hooks drop completely.
        {
            let hooks = ledger.vmm_hooks(
                model_owner,
                PhysicalMemoryDomain::DiscreteDevice,
                ResourceCategory::GlobalKv,
            );
            let mut vmm =
                VmmBackingCore::reserve(drv.clone(), hooks, &caps, 3 * g, Some(g)).expect("va");
            vmm.map_chunks(0..2, 1, &|| false).expect("map 2 chunks");
            drv.terminal.store(true, AtomicOrdering::Release);
            drop(vmm);
        }

        // Live non-quarantined VMM handles must be refused by confirm_quarantined_release.
        let live_hooks = ledger.vmm_hooks(
            other_owner,
            PhysicalMemoryDomain::DiscreteDevice,
            ResourceCategory::GlobalKv,
        );
        let live_tok = live_hooks.commit_allocated(live_hooks.reserve_physical(2 * MIB).unwrap());
        assert!(
            ledger.confirm_quarantined_release(live_tok).is_err(),
            "confirm_quarantined_release must refuse live non-quarantined VMM physical handles"
        );
        live_hooks.release_physical(live_tok);

        // Original buffer and hooks are gone; ResourceLedger MUST retain quarantined physical
        // commitments AND VA reservation and conservatively refuse conflicting admission.
        let records = ledger.quarantined_records();
        assert_eq!(records.len(), 2);
        assert_eq!(records[0].owner, model_owner);
        assert_eq!(records[0].bytes, 2 * MIB);
        let snap = ledger.snapshot();
        let cat = snap.category(
            PhysicalMemoryDomain::DiscreteDevice,
            ResourceCategory::GlobalKv,
        );
        assert_eq!(cat.quarantined_bytes, 4 * MIB);
        assert_eq!(cat.backed_bytes, 4 * MIB);
        assert_eq!(cat.reserved_va_bytes, 6 * MIB);
        assert_eq!(cat.logical_bytes, 6 * MIB);
        assert_eq!(cat.effectively_reclaimable_bytes(), 0);
        assert_eq!(
            ledger.domain_headroom(PhysicalMemoryDomain::DiscreteDevice),
            4 * MIB
        );
        assert!(
            ledger
                .try_reserve(
                    other_owner,
                    PhysicalMemoryDomain::DiscreteDevice,
                    ResourceCategory::DenseWeights,
                    4 * MIB + 1,
                )
                .is_err(),
            "conflicting admission exceeding remaining 4 MiB headroom must fail while 4 MiB quarantined"
        );
        let ow_snap = ledger.owner_snapshot(model_owner).unwrap();
        assert_eq!(ow_snap.quarantined_bytes, 4 * MIB);
        assert_eq!(ow_snap.healthy_backed_bytes(), 0);

        // Confirm physical release handle by handle and reject duplicate release without underflow.
        for rec in &records {
            assert_eq!(
                ledger.confirm_quarantined_release(rec.token).unwrap(),
                2 * MIB
            );
            assert!(
                ledger.confirm_quarantined_release(rec.token).is_err(),
                "double-release of physical handle must fail safely without underflow"
            );
        }
        ledger.confirm_vmm_va_release(
            model_owner,
            PhysicalMemoryDomain::DiscreteDevice,
            ResourceCategory::GlobalKv,
            6 * MIB,
            6 * MIB,
        );
        assert!(ledger.quarantined_records().is_empty());
        assert_eq!(
            ledger.domain_headroom(PhysicalMemoryDomain::DiscreteDevice),
            dev_cap
        );
        assert_eq!(ledger.snapshot().effective_physical, ResourceMetrics::ZERO);
    }

    #[test]
    fn multi_consumer_reporting_and_production_unified_constructors_keep_concepts_distinct() {
        // 1. Concurrent resident models + VMM pooled telemetry + quantized KV
        //    sidecars & padding without physical/logical double counting.
        let ledger = Arc::new(ResourceLedger::discrete(24 * GIB, 64 * GIB));
        let model_a = ledger.register_owner(ResourceOwnerKind::ResidencyModel, "model-a");
        let model_b = ledger.register_owner(ResourceOwnerKind::ResidencyModel, "model-b");
        let hooks_a = ledger.vmm_hooks(
            model_a,
            PhysicalMemoryDomain::DiscreteDevice,
            ResourceCategory::GlobalKv,
        );
        let hooks_b = ledger.vmm_hooks(
            model_b,
            PhysicalMemoryDomain::DiscreteDevice,
            ResourceCategory::GlobalKv,
        );
        hooks_a.on_va_reserved(4 * GIB, 4 * GIB);
        let pa = hooks_a.commit_allocated(hooks_a.reserve_physical(512 * MIB).unwrap());
        hooks_b.on_va_reserved(2 * GIB, 2 * GIB);
        let pb = hooks_b.commit_allocated(hooks_b.reserve_physical(256 * MIB).unwrap());

        ledger.record_pooled_kv_vmm_telemetry(PooledKvVmmTelemetryInput {
            domain: PhysicalMemoryDomain::DiscreteDevice,
            owner: Some(model_a),
            logical_ceiling_bytes: 6 * GIB,
            occupied_bytes: 600 * MIB,
            sidecar_bytes: 88 * MIB,
            padding_bytes: 16 * MIB,
            shared_bytes: 128 * MIB,
            reclaimable_bytes: 64 * MIB,
            live_bytes: None,
            transient_peak_bytes: 32 * MIB,
            recurrent_backed_bytes: 128 * MIB,
            recurrent_logical_bytes: 256 * MIB,
            recurrent_reclaimable_bytes: 32 * MIB,
        });

        let report = ledger.snapshot().accounting_report();
        // Logical capacity sums model_a pooled ceiling (6G) + model_b VMM logical (2G) + rec (256M)
        assert_eq!(report.logical_bytes, 8 * GIB + 256 * MIB);
        assert_eq!(report.reserved_va_bytes, 6 * GIB);
        // Physical backed is NEVER double-counted by VMM telemetry: 512M + 256M + 128M (rec)
        assert_eq!(report.backed_bytes, 896 * MIB);
        assert_eq!(report.sidecar_bytes, 88 * MIB);
        assert_eq!(report.padding_bytes, 16 * MIB);
        assert_eq!(
            report.numerical_payload_bytes,
            report.occupied_bytes - report.sidecar_bytes
        );
        assert_eq!(report.reclaimable_bytes, 96 * MIB);

        // Verify coexisting non-VMM additive CommittedAllocation clamps VMM telemetry overlay so
        // combined.occupied_bytes <= combined.healthy_backed_bytes().
        let co_owner = ledger.register_owner(ResourceOwnerKind::Engine, "coexist");
        let co_alloc = ledger
            .try_reserve(
                co_owner,
                PhysicalMemoryDomain::DiscreteDevice,
                ResourceCategory::GlobalKv,
                128 * MIB,
            )
            .unwrap()
            .commit();
        ledger.record_pooled_kv_vmm_telemetry(PooledKvVmmTelemetryInput {
            domain: PhysicalMemoryDomain::DiscreteDevice,
            owner: Some(model_a),
            logical_ceiling_bytes: 6 * GIB,
            occupied_bytes: 768 * MIB,
            sidecar_bytes: 64 * MIB,
            padding_bytes: 16 * MIB,
            shared_bytes: 128 * MIB,
            reclaimable_bytes: 64 * MIB,
            live_bytes: None,
            transient_peak_bytes: 0,
            recurrent_backed_bytes: 0,
            recurrent_logical_bytes: 0,
            recurrent_reclaimable_bytes: 0,
        });
        let co_cat = ledger.snapshot().category(
            PhysicalMemoryDomain::DiscreteDevice,
            ResourceCategory::GlobalKv,
        );
        assert_eq!(co_cat.backed_bytes, 896 * MIB);
        assert!(co_cat.occupied_bytes <= co_cat.healthy_backed_bytes());
        assert_eq!(co_cat.occupied_bytes, 896 * MIB);
        drop(co_alloc);

        hooks_a.release_physical(pa);
        hooks_b.release_physical(pb);
        hooks_a.on_va_released(4 * GIB, 4 * GIB);
        hooks_b.on_va_released(2 * GIB, 2 * GIB);

        // 2. Production unified constructor preserves topology, static capacity, dynamic availability,
        //    working-set policy ceiling, and HostLedger commitments strictly distinct even when Linux
        //    meminfo (`Tegra` / `Jetson`) supplies HostFacts.
        let tegra_facts = HostFacts::from_meminfo(
            "tegra",
            &format!(
                "MemTotal: {} kB\nMemAvailable: {} kB\n",
                (32 * GIB) >> 10,
                (20 * GIB) >> 10
            ),
            None,
        )
        .unwrap()
        .with_process_resident(2 * GIB)
        .with_others_promised(GIB);
        let uma_ledger =
            ResourceLedger::from_production_topology(ProductionLedgerTopology::Unified {
                facts: &tegra_facts,
                dynamic_available_bytes: None,
                working_set_ceiling_bytes: Some(24 * GIB),
                accelerator_static_reserve_bytes: 0,
            });
        let usnap = uma_ledger.snapshot();
        assert_eq!(usnap.topology.total_physical_capacity_bytes(), 32 * GIB);
        assert_eq!(usnap.topology.accelerator_budget_bytes(), 24 * GIB);
        assert_eq!(
            usnap.effective_physical.static_reserve_bytes,
            tegra_facts.os_floor()
        );
        assert_eq!(usnap.effective_physical.external_usage_bytes, 10 * GIB);
        assert_eq!(usnap.effective_physical.outstanding_credits, GIB);
        let pool_avail = (20 * GIB) - tegra_facts.os_floor() - GIB;
        assert_eq!(
            uma_ledger.domain_headroom(PhysicalMemoryDomain::UnifiedMemory),
            pool_avail
        );
        // With 24 GiB working-set ceiling exceeding pool_avail, DiscreteDevice headroom is bounded
        // cleanly by the shared physical pool without exceeding pool_avail.
        assert_eq!(
            uma_ledger.domain_headroom(PhysicalMemoryDomain::DiscreteDevice),
            pool_avail
        );

        // When working-set policy ceiling (10 GiB) sits below pool_avail, DiscreteDevice enforces
        // the policy ceiling independently while UnifiedMemory preserves full pool availability.
        let capped_uma =
            ResourceLedger::from_production_topology(ProductionLedgerTopology::Unified {
                facts: &tegra_facts,
                dynamic_available_bytes: None,
                working_set_ceiling_bytes: Some(10 * GIB),
                accelerator_static_reserve_bytes: 0,
            });
        assert_eq!(
            capped_uma.domain_headroom(PhysicalMemoryDomain::DiscreteDevice),
            10 * GIB
        );
        assert_eq!(
            capped_uma.domain_headroom(PhysicalMemoryDomain::UnifiedMemory),
            pool_avail
        );
    }

    #[test]
    fn vmm_admission_shares_one_device_budget_before_mapping() {
        let key = "test:vmm-admission";
        assert!(
            VmmAdmission::acquire(key, None, || Err(EngError::MemoryPlan("open".into()))).is_err()
        );
        let build = || {
            Ok(Arc::new(ResourceLedger::discrete_with_device_snapshot(
                12 * MIB,
                8 * MIB,
                0,
                0,
            )))
        };
        let gate = std::sync::Barrier::new(2);
        let open = || {
            gate.wait();
            VmmAdmission::acquire(key, None, build).unwrap()
        };
        let (a, b) = std::thread::scope(|scope| {
            let peer = scope.spawn(open);
            (open(), peer.join().unwrap())
        });
        assert_ne!(a.snapshot_covers_experts, b.snapshot_covers_experts);
        assert!(Arc::ptr_eq(&a.ledger, &b.ledger));
        let (ordinary, fresh) =
            ResourceLedger::shared_or_insert_for_device(key, || unreachable!()).unwrap();
        assert!(!fresh && Arc::ptr_eq(&ordinary, &a.ledger));
        let other = VmmAdmission::acquire("test:vmm-peer", None, build).unwrap();
        assert!(!Arc::ptr_eq(&other.ledger, &a.ledger));
        assert!(VmmAdmission::acquire(key, Some(&other.ledger), build).is_err());

        let dev = PhysicalMemoryDomain::DiscreteDevice;
        let kv = a.ledger.device_vmm_hooks(
            a.ledger.register_owner(ResourceOwnerKind::PagedKv, "kv"),
            ResourceCategory::GlobalKv,
        );
        let experts = b.ledger.device_vmm_hooks(
            b.ledger
                .register_owner(ResourceOwnerKind::ExpertPool, "experts"),
            ResourceCategory::ExpertWeights,
        );
        let (lhs, rhs) = std::thread::scope(|scope| {
            let peer = scope.spawn(|| experts.reserve_physical(5 * MIB));
            (kv.reserve_physical(5 * MIB), peer.join().unwrap())
        });
        match (lhs, rhs) {
            (Ok(credit), Err(EngError::MemoryPlan(_))) => kv.cancel_credit(credit),
            (Err(EngError::MemoryPlan(_)), Ok(credit)) => experts.cancel_credit(credit),
            _ => panic!("only one opener can fit beside external usage"),
        }
        let mapped = kv.commit_allocated(kv.reserve_physical(8 * MIB).unwrap());
        drop(a);
        assert!(experts.reserve_physical(1).is_err());
        assert_eq!(other.ledger.domain_headroom(dev), 8 * MIB);
        kv.release_physical(mapped);
        assert_eq!(b.ledger.domain_headroom(dev), 8 * MIB);
        drop((kv, experts, ordinary, b));
        assert!(
            VmmAdmission::acquire(key, None, build)
                .unwrap()
                .snapshot_covers_experts
        );
    }

    #[test]
    fn shared_or_insert_for_device_shares_ledger_and_isolates_owner_overlays() {
        let key = format!("cuda:pci:0000:fe:{:02x}.0", std::process::id() & 0xff);
        let (l1, new1) = ResourceLedger::shared_or_insert_for_device(&key, || {
            Ok(Arc::new(ResourceLedger::discrete_with_device_snapshot(
                24 * GIB,
                20 * GIB,
                0,
                32 * GIB,
            )))
        })
        .unwrap();
        assert!(new1);
        let (l2, new2) = ResourceLedger::shared_or_insert_for_device(&key, || {
            panic!("second construction for same device key must reuse existing shared ledger")
        })
        .unwrap();
        assert!(!new2);
        assert!(Arc::ptr_eq(&l1, &l2));

        let ow1 = l1.register_owner(ResourceOwnerKind::Engine, "stepper-a");
        let ow2 = l2.register_owner(ResourceOwnerKind::Engine, "stepper-b");
        l1.adopt_preallocated_categories_for_owner(
            Some(ow1),
            PhysicalMemoryDomain::DiscreteDevice,
            2 * GIB,
            0,
            512 * MIB,
            true,
        );
        // Joining owner (`is_new_shared == false`) keeps external untouched and preserves ow1!
        l2.adopt_preallocated_categories_for_owner(
            Some(ow2),
            PhysicalMemoryDomain::DiscreteDevice,
            3 * GIB,
            0,
            256 * MIB,
            false,
        );

        let snap = l1.snapshot();
        assert_eq!(
            snap.category(
                PhysicalMemoryDomain::DiscreteDevice,
                ResourceCategory::GlobalKv
            )
            .backed_bytes,
            5 * GIB
        );
        assert_eq!(
            snap.category(
                PhysicalMemoryDomain::DiscreteDevice,
                ResourceCategory::RecurrentState
            )
            .backed_bytes,
            768 * MIB
        );
        // External usage was 4 GiB; ow1 reclassified 2.5 GiB -> 1.5 GiB left; ow2 must not
        // double-deduct from 1.5 GiB.
        assert_eq!(
            snap.domain_overhead[PhysicalMemoryDomain::DiscreteDevice.index()].external_usage_bytes,
            GIB + 512 * MIB
        );

        l1.remove_owner_overlay(ow1);
        let after_drop1 = l2.snapshot();
        assert_eq!(
            after_drop1
                .category(
                    PhysicalMemoryDomain::DiscreteDevice,
                    ResourceCategory::GlobalKv
                )
                .backed_bytes,
            3 * GIB
        );
        assert_eq!(
            after_drop1
                .category(
                    PhysicalMemoryDomain::DiscreteDevice,
                    ResourceCategory::RecurrentState
                )
                .backed_bytes,
            256 * MIB
        );

        drop(l1);
        drop(l2);
        let (_, recreated) = ResourceLedger::shared_or_insert_for_device(&key, || {
            Ok(Arc::new(ResourceLedger::discrete(24 * GIB, 32 * GIB)))
        })
        .unwrap();
        assert!(recreated, "Weak entry must clear after all Arcs drop");
    }

    #[test]
    fn cross_process_grant_identity_rejects_misdirected_parent_backing() {
        let dir = tempfile::tempdir().unwrap();
        let a = Some("cuda:pci:0000:01:00.0".to_owned());
        let b = Some("cuda:pci:0000:02:00.0".to_owned());
        let parent = Arc::new(ResourceLedger::discrete(8 * GIB, 16 * GIB));
        parent
            .attach_host_ledger(dir.path().into(), a.clone(), None)
            .unwrap();
        let owner = parent.register_owner(ResourceOwnerKind::Engine, "parent");
        let device = PhysicalMemoryDomain::DiscreteDevice;
        let host = PhysicalMemoryDomain::HostRam;
        let demand = [
            (device, ResourceCategory::DenseWeights, 3 * GIB),
            (host, ResourceCategory::DenseWeights, GIB),
        ];
        let reserved =
            parent.try_reserve_and_issue_worker_grant(owner, &demand, b.clone(), true, 1);
        let issued = parent.issue_worker_grant(IssueWorkerGrantInput {
            device_key: b.clone(),
            authorized_bytes: [3 * GIB, GIB, 0, 0],
            strict_ceiling: true,
            ..Default::default()
        });
        assert!(
            reserved.is_err() && issued.is_err(),
            "wrong key accepted: reserve={}, issue={}",
            reserved.is_ok(),
            issued.is_ok()
        );
        assert_eq!(parent.domain_headroom(device), 8 * GIB);
        assert_eq!(parent.domain_headroom(host), 16 * GIB);
        // A's slack cannot fund B, even when B is short by a single byte.
        let other = Arc::new(ResourceLedger::discrete(3 * GIB - 1, 16 * GIB));
        other
            .attach_host_ledger(dir.path().into(), b.clone(), None)
            .unwrap();
        let other_owner = other.register_owner(ResourceOwnerKind::Engine, "other");
        assert!(
            other
                .try_reserve_and_issue_worker_grant(other_owner, &demand, b, true, 1)
                .is_err()
        );
        assert_eq!(other.domain_headroom(device), 3 * GIB - 1);
        assert_eq!(parent.domain_headroom(host), 16 * GIB);
        let retry = parent
            .try_reserve_and_issue_worker_grant(owner, &demand, a, true, 1)
            .unwrap();
        assert_eq!(retry.grant_id(), 1);
        assert_eq!(parent.domain_headroom(device), 5 * GIB);
        assert_eq!(parent.domain_headroom(host), 15 * GIB);
        assert_eq!(other.domain_headroom(host), 15 * GIB);
        assert_eq!(other.domain_headroom(device), 3 * GIB - 1);
        drop(retry);
        assert_eq!(parent.domain_headroom(device), 8 * GIB);
        assert_eq!(parent.domain_headroom(host), 16 * GIB);
    }

    #[test]
    fn cross_process_grant_identity_rejects_wrong_device_before_child_publication() {
        let dir = tempfile::tempdir().unwrap();
        let a = Some("cuda:pci:0000:01:00.0".to_owned());
        let b = Some("cuda:pci:0000:02:00.0".to_owned());
        let parent = Arc::new(ResourceLedger::discrete(8 * GIB, 16 * GIB));
        parent
            .attach_host_ledger(dir.path().into(), a.clone(), None)
            .unwrap();
        let owner = parent.register_owner(ResourceOwnerKind::Engine, "parent");
        let device = PhysicalMemoryDomain::DiscreteDevice;
        let grant = parent
            .try_reserve_and_issue_worker_grant(
                owner,
                &[(device, ResourceCategory::DenseWeights, 3 * GIB)],
                a.clone(),
                false,
                1,
            )
            .unwrap();
        let child = Arc::new(ResourceLedger::discrete(4 * GIB, 16 * GIB));
        let result = child.attach_host_ledger(
            dir.path().into(),
            b.clone(),
            Some(grant.worker_grant_spec()),
        );
        assert!(
            result.is_err(),
            "wrong-device child attached with {} B headroom",
            child.domain_headroom(device)
        );
        let mut relabeled = grant.worker_grant_spec();
        relabeled.device_key = b.clone();
        assert!(
            child
                .attach_host_ledger(dir.path().into(), b, Some(relabeled))
                .is_err()
        );
        assert!(!child.has_cross_process_ledger());
        assert!(!parent.has_cross_process_peers().unwrap());
        let spec = grant.worker_grant_spec();
        child
            .attach_host_ledger(dir.path().into(), a.clone(), Some(spec.clone()))
            .unwrap();
        assert!(parent.has_cross_process_peers().unwrap());
        let child_owner = child.register_owner(ResourceOwnerKind::Engine, "child");
        let backing = child
            .try_reserve(child_owner, device, ResourceCategory::DenseWeights, GIB)
            .unwrap()
            .commit();
        drop(grant);
        assert_eq!(parent.domain_headroom(device), 7 * GIB);
        let stale = ResourceLedger::discrete(8 * GIB, 16 * GIB);
        assert!(
            stale
                .attach_host_ledger(dir.path().into(), a, Some(spec))
                .is_err()
        );
        assert!(!stale.has_cross_process_ledger());
        drop(backing);
        assert_eq!(parent.domain_headroom(device), 8 * GIB);
    }

    #[test]
    fn cross_process_discrete_races_grants_quarantine_and_dead_pid_reaping() {
        let dir = tempfile::tempdir().expect("tempdir");
        let ledger_dir = dir.path().to_path_buf();
        let dev_key = Some("cuda:pci:0000:01:00.0".to_owned());

        // 1. Late joiner deduplicates already-backed peer memory out of initial external baseline.
        let p1 = Arc::new(ResourceLedger::discrete(10 * GIB, 16 * GIB));
        p1.attach_host_ledger(ledger_dir.clone(), dev_key.clone(), None)
            .expect("attach p1");
        let ow1 = p1.register_owner(ResourceOwnerKind::Engine, "p1");
        let a1 = p1
            .try_reserve(
                ow1,
                PhysicalMemoryDomain::DiscreteDevice,
                ResourceCategory::DenseWeights,
                4 * GIB,
            )
            .expect("reserve p1 4G")
            .commit();

        // Suppose hardware reports 5 GiB used = 1 GiB driver external + 4 GiB backed by p1.
        let p2 = Arc::new(ResourceLedger::discrete_with_device_snapshot(
            10 * GIB,
            5 * GIB,
            0,
            16 * GIB,
        ));
        p2.attach_host_ledger(ledger_dir.clone(), dev_key.clone(), None)
            .expect("attach p2");
        assert_eq!(
            p2.domain_headroom(PhysicalMemoryDomain::DiscreteDevice),
            5 * GIB,
            "p2 must not double-count p1's 4 GiB in both external baseline and peer file"
        );
        drop(a1);
        assert_eq!(
            p2.domain_headroom(PhysicalMemoryDomain::DiscreteDevice),
            9 * GIB,
            "freeing p1 restores 4 GiB to p2 immediately"
        );
        drop(p2);

        // 2. Concurrent multi-ledger admission race: only one of two 6 GiB contenders can fit in 10 GiB.
        let c1 = Arc::new(ResourceLedger::discrete(10 * GIB, 16 * GIB));
        let c2 = Arc::new(ResourceLedger::discrete(10 * GIB, 16 * GIB));
        c1.attach_host_ledger(ledger_dir.clone(), dev_key.clone(), None)
            .expect("attach c1");
        c2.attach_host_ledger(ledger_dir.clone(), dev_key.clone(), None)
            .expect("attach c2");

        let winners = std::thread::scope(|s| {
            let l1 = Arc::clone(&c1);
            let l2 = Arc::clone(&c2);
            let t1 = s.spawn(move || {
                let ow = l1.register_owner(ResourceOwnerKind::Engine, "c1");
                l1.try_reserve(
                    ow,
                    PhysicalMemoryDomain::DiscreteDevice,
                    ResourceCategory::DenseWeights,
                    6 * GIB,
                )
            });
            let t2 = s.spawn(move || {
                let ow = l2.register_owner(ResourceOwnerKind::Engine, "c2");
                l2.try_reserve(
                    ow,
                    PhysicalMemoryDomain::DiscreteDevice,
                    ResourceCategory::DenseWeights,
                    6 * GIB,
                )
            });
            let mut ok = Vec::new();
            let mut errs = 0usize;
            for res in [t1.join().unwrap(), t2.join().unwrap()] {
                match res {
                    Ok(r) => ok.push(r),
                    Err(_) => errs += 1,
                }
            }
            assert_eq!(
                ok.len(),
                1,
                "exactly one contender may admit 6 GiB in 10 GiB"
            );
            assert_eq!(errs, 1);
            ok
        });
        assert_eq!(
            c1.domain_headroom(PhysicalMemoryDomain::DiscreteDevice),
            4 * GIB
        );
        assert_eq!(
            c2.domain_headroom(PhysicalMemoryDomain::DiscreteDevice),
            4 * GIB
        );
        drop(winners);
        drop(c2);
        drop(c1);

        // 3. Parent-to-worker grant subdivision, anti-double-counting, strict ceiling, dynamic growth.
        let parent = Arc::new(ResourceLedger::discrete(10 * GIB, 16 * GIB));
        parent
            .attach_host_ledger(ledger_dir.clone(), dev_key.clone(), None)
            .expect("attach parent");
        let p_ow = parent.register_owner(ResourceOwnerKind::ResidencyModel, "worker-slot");
        let grant = parent
            .try_reserve_and_issue_worker_grant(
                p_ow,
                &[(
                    PhysicalMemoryDomain::DiscreteDevice,
                    ResourceCategory::DenseWeights,
                    4 * GIB,
                )],
                dev_key.clone(),
                true,
                1,
            )
            .expect("issue 4G grant");

        let bystander = Arc::new(ResourceLedger::discrete(10 * GIB, 16 * GIB));
        bystander
            .attach_host_ledger(ledger_dir.clone(), dev_key.clone(), None)
            .expect("attach bystander");
        assert_eq!(
            bystander.domain_headroom(PhysicalMemoryDomain::DiscreteDevice),
            6 * GIB
        );

        let child = Arc::new(ResourceLedger::discrete(10 * GIB, 16 * GIB));
        child
            .attach_host_ledger(
                ledger_dir.clone(),
                dev_key.clone(),
                Some(grant.worker_grant_spec()),
            )
            .expect("attach child");
        let c_ow = child.register_owner(ResourceOwnerKind::Engine, "worker");
        let c_alloc = child
            .try_reserve(
                c_ow,
                PhysicalMemoryDomain::DiscreteDevice,
                ResourceCategory::DenseWeights,
                3 * GIB,
            )
            .expect("child reserves 3G inside 4G grant")
            .commit();
        // Aggregate must remain max(4G, 3G) = 4G, zero double-counting!
        assert_eq!(
            bystander.domain_headroom(PhysicalMemoryDomain::DiscreteDevice),
            6 * GIB
        );
        // Exceeding strict 4G grant ceiling (+2G => 5G > 4G) must refuse despite 6G global headroom!
        assert!(
            child
                .try_reserve(
                    c_ow,
                    PhysicalMemoryDomain::DiscreteDevice,
                    ResourceCategory::GlobalKv,
                    2 * GIB,
                )
                .is_err()
        );
        // Dynamic budget expansion by parent allows +2G immediately without restarting worker.
        grant
            .update_budgets([6 * GIB, 0, 0, 0], [4 * GIB, 0, 0, 0], 0, 0)
            .expect("expand grant ceiling to 6G");
        let c_grow = child
            .try_reserve(
                c_ow,
                PhysicalMemoryDomain::DiscreteDevice,
                ResourceCategory::GlobalKv,
                2 * GIB,
            )
            .expect("child grows to 5G under expanded 6G grant")
            .commit();
        assert_eq!(
            bystander.domain_headroom(PhysicalMemoryDomain::DiscreteDevice),
            5 * GIB,
            "aggregate tracks max(4G backed, 5G child) = 5G"
        );

        // 4. Child enters quarantine for 1 GiB and crashes (dead PID): quarantine survives crash and
        //    blocks bystander until explicit confirmed release (double-release refused).
        let hooks = child.device_vmm_hooks(c_ow, ResourceCategory::GlobalKv);
        let q_cred = hooks.reserve_physical(GIB).expect("reserve vmm 1G");
        let q_tok = hooks.commit_allocated(q_cred);
        let child_inst = child.cross_process_instance_id().expect("child instance");
        hooks.mark_quarantined(&q_tok, "graph_capture_still_live");
        assert_eq!(
            bystander.domain_headroom(PhysicalMemoryDomain::DiscreteDevice),
            4 * GIB
        );

        // Simulate abrupt child crash: replace `.phys.` with a dead PID record while keeping `quar.`
        let dead_pid = i32::MAX as u32;
        let dead_rec_path = ledger_dir.join(format!("{dead_pid}.phys.{child_inst:016x}.json"));
        let live_rec_path = ledger_dir.join(format!(
            "{}.phys.{child_inst:016x}.json",
            std::process::id()
        ));
        if live_rec_path.exists() {
            std::fs::rename(&live_rec_path, &dead_rec_path).expect("simulate dead pid file");
        }
        std::mem::forget(c_grow);
        std::mem::forget(c_alloc);
        std::mem::forget(child);
        drop(grant);

        // Dead child healthy allocations are reaped, but 1 GiB quarantine stays active!
        assert_eq!(
            bystander.domain_headroom(PhysicalMemoryDomain::DiscreteDevice),
            9 * GIB
        );
        let quar_recs = bystander
            .cross_process_quarantined_records()
            .expect("list cross-process quarantines");
        assert_eq!(quar_recs.len(), 1);
        assert_eq!(quar_recs[0].instance_id, child_inst);
        assert_eq!(quar_recs[0].bytes, GIB);

        assert_eq!(
            HostLedger::confirm_cross_process_quarantined_release(
                &ledger_dir,
                child_inst,
                q_tok.id,
                GIB,
            )
            .expect("confirm quarantine release"),
            GIB
        );
        assert!(
            HostLedger::confirm_cross_process_quarantined_release(
                &ledger_dir,
                child_inst,
                q_tok.id,
                GIB,
            )
            .is_err(),
            "double release must fail closed"
        );
        assert_eq!(
            bystander.domain_headroom(PhysicalMemoryDomain::DiscreteDevice),
            10 * GIB
        );

        drop(bystander);
        drop(parent);
        drop(p1);
    }

    #[test]
    fn cross_process_unified_topology_conserves_single_pool_and_accel_ceiling() {
        let dir = tempfile::tempdir().expect("tempdir");
        let ledger_dir = dir.path().to_path_buf();
        let ukey = Some("unified".to_owned());

        let u1 = Arc::new(ResourceLedger::unified(16 * GIB, Some(10 * GIB)));
        let u2 = Arc::new(ResourceLedger::unified(16 * GIB, Some(10 * GIB)));
        u1.attach_host_ledger(ledger_dir.clone(), ukey.clone(), None)
            .expect("attach u1");
        u2.attach_host_ledger(ledger_dir.clone(), ukey.clone(), None)
            .expect("attach u2");

        let ow1 = u1.register_owner(ResourceOwnerKind::Engine, "u1");
        let ow2 = u2.register_owner(ResourceOwnerKind::Engine, "u2");

        // u1 takes 6 GiB accelerator memory -> leaves 10 GiB shared pool and 4 GiB accel ceiling.
        let r_dev = u1
            .try_reserve(
                ow1,
                PhysicalMemoryDomain::DiscreteDevice,
                ResourceCategory::DenseWeights,
                6 * GIB,
            )
            .expect("u1 reserves 6G accel")
            .commit();
        // u2 takes 5 GiB host memory from the same shared pool -> total 11 GiB of 16 GiB used.
        let r_host = u2
            .try_reserve(
                ow2,
                PhysicalMemoryDomain::HostRam,
                ResourceCategory::ExpertWeights,
                5 * GIB,
            )
            .expect("u2 reserves 5G host")
            .commit();

        assert_eq!(u1.domain_headroom(PhysicalMemoryDomain::HostRam), 5 * GIB);
        assert_eq!(
            u1.domain_headroom(PhysicalMemoryDomain::UnifiedMemory),
            5 * GIB
        );
        assert_eq!(
            u1.domain_headroom(PhysicalMemoryDomain::DiscreteDevice),
            4 * GIB,
            "accel headroom bounded by min(16-11=5G pool, 10-6=4G accel ceiling)"
        );

        // If u2 takes another 2 GiB HostRam (total 13 GiB -> 3 GiB pool left), accel headroom drops
        // to min(3G pool, 4G accel) = 3 GiB cleanly without double counting.
        let r_host2 = u2
            .try_reserve(
                ow2,
                PhysicalMemoryDomain::HostRam,
                ResourceCategory::StagingBuffers,
                2 * GIB,
            )
            .expect("u2 reserves +2G host")
            .commit();
        assert_eq!(
            u1.domain_headroom(PhysicalMemoryDomain::DiscreteDevice),
            3 * GIB
        );

        drop(r_host2);
        drop(r_host);
        drop(r_dev);
        assert_eq!(
            u2.domain_headroom(PhysicalMemoryDomain::UnifiedMemory),
            16 * GIB
        );
        assert_eq!(
            u2.domain_headroom(PhysicalMemoryDomain::DiscreteDevice),
            10 * GIB
        );
    }

    #[test]
    fn attach_host_ledger_reattach_same_and_different_dir_without_deadlock() {
        let dir1 = tempfile::tempdir().expect("tempdir 1");
        let dir2 = tempfile::tempdir().expect("tempdir 2");
        let dev_key = Some("cuda:pci:0000:aa:00.0".to_owned());
        let dev = PhysicalMemoryDomain::DiscreteDevice;

        let ledger = Arc::new(ResourceLedger::discrete_with_device_snapshot(
            12 * GIB,
            10 * GIB,
            0,
            0,
        ));
        let ow = ledger.register_owner(ResourceOwnerKind::Engine, "reattach");
        let alloc = ledger
            .try_reserve(ow, dev, ResourceCategory::DenseWeights, 3 * GIB)
            .expect("reserve 3G")
            .commit();

        ledger
            .attach_host_ledger(dir1.path().to_path_buf(), dev_key.clone(), None)
            .expect("initial attach");
        let inst1 = ledger.cross_process_instance_id().expect("inst1");
        assert_eq!(ledger.domain_headroom(dev), 7 * GIB);

        // Re-attaching to the SAME directory must swap and drop the previous bridge outside locks
        // without self-deadlock and preserve external usage (2G) + committed allocation (3G).
        ledger
            .attach_host_ledger(dir1.path().to_path_buf(), dev_key.clone(), None)
            .expect("reattach same directory");
        let inst2 = ledger.cross_process_instance_id().expect("inst2");
        assert_ne!(inst1, inst2);
        assert_eq!(ledger.domain_headroom(dev), 7 * GIB);
        let phys_in_dir1 = std::fs::read_dir(dir1.path())
            .expect("read dir1")
            .filter_map(Result::ok)
            .filter(|e| e.file_name().to_string_lossy().contains(".phys."))
            .count();
        assert_eq!(phys_in_dir1, 1);

        // Re-attaching to a DIFFERENT directory publishes clean state there and removes old record.
        ledger
            .attach_host_ledger(dir2.path().to_path_buf(), dev_key, None)
            .expect("reattach dir2");
        assert_eq!(ledger.domain_headroom(dev), 7 * GIB);
        let phys_in_dir1_after = std::fs::read_dir(dir1.path())
            .expect("read dir1 after move")
            .filter_map(Result::ok)
            .filter(|e| e.file_name().to_string_lossy().contains(".phys."))
            .count();
        let phys_in_dir2_after = std::fs::read_dir(dir2.path())
            .expect("read dir2 after move")
            .filter_map(Result::ok)
            .filter(|e| e.file_name().to_string_lossy().contains(".phys."))
            .count();
        assert_eq!(phys_in_dir1_after, 0);
        assert_eq!(phys_in_dir2_after, 1);
        drop(alloc);
    }

    #[test]
    fn generated_expert_transfer_commit_or_cancel_conserves_each_pool() {
        for seed in [0x51a7_c4e2_9b3d_1047, 1, 0x1c39_8735_298d_976e, u64::MAX] {
            replay_expert_transfer(seed, 4096);
        }
    }

    // Failures identify a seed and prefix length. Replay a shorter prefix without changing
    // the operation stream; arbitrary subsequence deletion is not equivalent to reseeding.
    fn replay_expert_transfer(seed: u64, steps: usize) {
        // Independent reference: a resident record is (physical pool, bytes).
        // During migration both old and new backing must fit until commit.
        let caps = [29, 43, 61];
        let ledgers = [
            Arc::new(ResourceLedger::discrete(caps[0], 0)),
            Arc::new(ResourceLedger::discrete(caps[1], 0)),
            Arc::new(ResourceLedger::discrete(0, caps[2])),
        ];
        let domains = [
            PhysicalMemoryDomain::DiscreteDevice,
            PhysicalMemoryDomain::DiscreteDevice,
            PhysicalMemoryDomain::HostRam,
        ];
        let own = ledgers
            .each_ref()
            .map(|l| l.register_owner(ResourceOwnerKind::ExpertPool, "generated"));
        let category = ResourceCategory::ExpertWeights;
        let mut actual: [Option<CommittedAllocation>; 16] = std::array::from_fn(|_| None);
        let mut model: [Option<(usize, u64)>; 16] = [None; 16];
        let mut random = seed;
        let mut partial_rollbacks = 0;
        let mut smaller_commits = 0;
        for step in 0..steps {
            random = random
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let id = ((random >> 32) as usize) % model.len();
            let pool = ((random >> 38) as usize) % caps.len();
            let bytes = 1 + (random >> 44) % 17;
            let current = model[id];
            let used = |j: usize| {
                model
                    .iter()
                    .flatten()
                    .filter(|(p, _)| *p == j)
                    .map(|(_, n)| n)
                    .sum::<u64>()
            };
            let at = format!("seed={seed:#018x} prefix={} id={id} pool={pool}", step + 1);
            match (random >> 52) % 6 {
                0 => {
                    drop(actual[id].take());
                    model[id] = None;
                }
                op => {
                    let bytes = current.map_or(bytes, |(_, n)| n);
                    let before = used(pool);
                    if current.is_some_and(|(p, _)| p == pool) {
                        continue;
                    }
                    let candidate =
                        ledgers[pool].try_reserve(own[pool], domains[pool], category, bytes);
                    assert_eq!(candidate.is_ok(), before + bytes <= caps[pool], "{at}");
                    if let Ok(mut res) = candidate {
                        assert_eq!(
                            ledgers[pool].domain_headroom(domains[pool]),
                            caps[pool] - before - bytes,
                            "{at}"
                        );
                        match op {
                            1 => res.cancel(),
                            2 => {
                                assert!(res.split(bytes + 1).is_err(), "{at}");
                                assert_eq!(res.reserved_bytes(), bytes, "{at}");
                                res.cancel();
                            }
                            3 => {
                                let commit = res.commit();
                                // Refuse the second allocation of a two-part candidate by one
                                // byte, after the first has already become physical backing.
                                let extra = caps[pool] - before - bytes + 1;
                                assert_eq!(
                                    ledgers[pool]
                                        .snapshot()
                                        .category(domains[pool], category)
                                        .backed_bytes,
                                    before + bytes,
                                    "{at}"
                                );
                                assert!(
                                    ledgers[pool]
                                        .try_reserve(own[pool], domains[pool], category, extra)
                                        .is_err(),
                                    "{at}"
                                );
                                drop(commit);
                                partial_rollbacks += 1;
                            }
                            _ => {
                                // New records can commit less than their initially reserved size.
                                // Migrations preserve the source payload size.
                                let committed = if op == 4 && current.is_none() {
                                    bytes.div_ceil(2)
                                } else {
                                    bytes
                                };
                                let commit =
                                    res.commit_bytes(committed, committed, committed).unwrap();
                                smaller_commits += usize::from(committed < bytes);
                                drop(actual[id].replace(commit));
                                model[id] = Some((pool, committed));
                            }
                        }
                    }
                }
            }
            for j in 0..caps.len() {
                let expected: u64 = model
                    .iter()
                    .flatten()
                    .filter(|(p, _)| *p == j)
                    .map(|(_, n)| n)
                    .sum();
                let snap = ledgers[j].snapshot().category(domains[j], category);
                assert_eq!(snap.backed_bytes, expected, "observed_pool={j} {at}");
                assert_eq!(snap.outstanding_credits, 0, "observed_pool={j} {at}");
                assert_eq!(
                    ledgers[j].domain_headroom(domains[j]),
                    caps[j] - expected,
                    "observed_pool={j} {at}"
                );
            }
        }
        eprintln!(
            "transfer accounting seed={seed:#018x} steps={steps} partial_rollbacks={partial_rollbacks} smaller_commits={smaller_commits}"
        );
        if steps == 4096 {
            assert!(
                partial_rollbacks > 0 && smaller_commits > 0,
                "seed={seed:#018x}"
            );
        }
        drop(actual);
        for j in 0..caps.len() {
            assert_eq!(ledgers[j].domain_headroom(domains[j]), caps[j]);
        }
    }

    #[test]
    fn shared_vmm_pooled_telemetry_isolates_owners_and_cleans_independently() {
        let ledger = Arc::new(ResourceLedger::discrete(24 * GIB, 32 * GIB));
        let ow1 = ledger.register_owner(ResourceOwnerKind::Engine, "vmm-pool-1");
        let ow2 = ledger.register_owner(ResourceOwnerKind::Engine, "vmm-pool-2");
        let dev = PhysicalMemoryDomain::DiscreteDevice;

        let h1 = ledger.vmm_hooks(ow1, dev, ResourceCategory::GlobalKv);
        let h2 = ledger.vmm_hooks(ow2, dev, ResourceCategory::GlobalKv);
        let p1 = h1.commit_allocated(h1.reserve_physical(GIB).unwrap());
        let p2 = h2.commit_allocated(h2.reserve_physical(2 * GIB).unwrap());

        ledger.record_pooled_kv_vmm_telemetry(PooledKvVmmTelemetryInput {
            domain: dev,
            owner: Some(ow1),
            logical_ceiling_bytes: 4 * GIB,
            occupied_bytes: 512 * MIB,
            sidecar_bytes: 64 * MIB,
            padding_bytes: 8 * MIB,
            shared_bytes: 128 * MIB,
            reclaimable_bytes: 32 * MIB,
            live_bytes: None,
            transient_peak_bytes: 16 * MIB,
            recurrent_backed_bytes: 256 * MIB,
            recurrent_logical_bytes: 512 * MIB,
            recurrent_reclaimable_bytes: 64 * MIB,
        });
        ledger.record_pooled_kv_vmm_telemetry(PooledKvVmmTelemetryInput {
            domain: dev,
            owner: Some(ow2),
            logical_ceiling_bytes: 8 * GIB,
            occupied_bytes: 1_536 * MIB,
            sidecar_bytes: 128 * MIB,
            padding_bytes: 16 * MIB,
            shared_bytes: 256 * MIB,
            reclaimable_bytes: 64 * MIB,
            live_bytes: None,
            transient_peak_bytes: 32 * MIB,
            recurrent_backed_bytes: 512 * MIB,
            recurrent_logical_bytes: GIB,
            recurrent_reclaimable_bytes: 128 * MIB,
        });

        let kv = ledger.snapshot().category(dev, ResourceCategory::GlobalKv);
        assert_eq!(kv.backed_bytes, 3 * GIB);
        assert_eq!(kv.occupied_bytes, (512 + 1_536) * MIB);
        assert_eq!(kv.sidecar_bytes, (64 + 128) * MIB);
        assert_eq!(kv.padding_bytes, (8 + 16) * MIB);
        assert_eq!(kv.shared_bytes, (128 + 256) * MIB);
        assert_eq!(kv.reclaimable_bytes, (32 + 64) * MIB);

        let rec = ledger
            .snapshot()
            .category(dev, ResourceCategory::RecurrentState);
        assert_eq!(rec.backed_bytes, (256 + 512) * MIB);
        assert_eq!(rec.logical_bytes, 512 * MIB + GIB);
        assert_eq!(rec.reclaimable_bytes, (64 + 128) * MIB);

        // Dropping/cleaning ow1 overlay preserves ow2's GlobalKv + RecurrentState telemetry intact.
        ledger.remove_owner_overlay(ow1);
        let kv_after = ledger.snapshot().category(dev, ResourceCategory::GlobalKv);
        assert_eq!(kv_after.occupied_bytes, 1_536 * MIB);
        assert_eq!(kv_after.sidecar_bytes, 128 * MIB);
        assert_eq!(kv_after.padding_bytes, 16 * MIB);
        let rec_after = ledger
            .snapshot()
            .category(dev, ResourceCategory::RecurrentState);
        assert_eq!(rec_after.backed_bytes, 512 * MIB);
        assert_eq!(rec_after.logical_bytes, GIB);
        assert_eq!(rec_after.reclaimable_bytes, 128 * MIB);

        ledger.remove_owner_overlay(ow2);
        h1.release_physical(p1);
        h2.release_physical(p2);
    }

    #[test]
    fn pooled_vmm_telemetry_uses_verified_owner_live_and_clamps_to_occupied() {
        let ledger = Arc::new(ResourceLedger::discrete(24 * GIB, 32 * GIB));
        let owner = ledger.register_owner(ResourceOwnerKind::Engine, "vmm-owner-live");
        let dev = PhysicalMemoryDomain::DiscreteDevice;
        let hooks = ledger.vmm_hooks(owner, dev, ResourceCategory::GlobalKv);
        let physical = hooks.commit_allocated(hooks.reserve_physical(GIB).unwrap());
        let input = |live_bytes: Option<u64>| PooledKvVmmTelemetryInput {
            domain: dev,
            owner: Some(owner),
            logical_ceiling_bytes: 4 * GIB,
            occupied_bytes: 512 * MIB,
            sidecar_bytes: 0,
            padding_bytes: 0,
            shared_bytes: 128 * MIB,
            reclaimable_bytes: 32 * MIB,
            live_bytes,
            transient_peak_bytes: 0,
            recurrent_backed_bytes: 0,
            recurrent_logical_bytes: 0,
            recurrent_reclaimable_bytes: 0,
        };
        ledger.record_pooled_kv_vmm_telemetry(input(Some(400 * MIB)));
        let kv = ledger.snapshot().category(dev, ResourceCategory::GlobalKv);
        assert_eq!(
            kv.live_bytes,
            400 * MIB,
            "verified owner liveness overrides occupancy-minus-reclaimable"
        );
        ledger.record_pooled_kv_vmm_telemetry(input(Some(600 * MIB)));
        let clamped = ledger.snapshot().category(dev, ResourceCategory::GlobalKv);
        assert_eq!(clamped.live_bytes, 512 * MIB, "live is clamped to occupied");
        hooks.release_physical(physical);
    }

    #[test]
    fn expert_ledger_binding_input_preserves_pageable_staging_and_exact_buf_growth() {
        use crate::family::mem::host::HostFacts;

        let ledger = Arc::new(ResourceLedger::discrete(24 * GIB, 32 * GIB));
        let kv_owner = ledger.register_owner(ResourceOwnerKind::ProgressiveKv, "kv_peer_staging");
        let kv_stage_res = ledger
            .try_reserve(
                kv_owner,
                PhysicalMemoryDomain::HostRam,
                ResourceCategory::StagingBuffers,
                32 * MIB,
            )
            .expect("concurrent KV staging reserve");
        let mut binding = ExpertLedgerBinding::default();
        let mut staging_buf: Vec<u8> = vec![0u8; 1_000_000];

        let meminfo = "MemTotal: 67108864 kB\nMemAvailable: 33554432 kB\n";
        // Covers net increase (100_000 B) but NOT transient reallocation peak (1_100_000 B).
        let net_only = HostFacts::from_meminfo(
            "test",
            meminfo,
            Some(crate::family::mem::HOST_MARGIN_BYTES + 512 * 1024),
        )
        .expect("net-only facts");
        // Covers full transient reallocation peak (1_100_000 B).
        let peak_ample = HostFacts::from_meminfo(
            "test",
            meminfo,
            Some(crate::family::mem::HOST_MARGIN_BYTES + 1_200_000),
        )
        .expect("peak-ample facts");

        let make_input = |pageable: u64, adopt: bool| ExpertResidencyLedgerInput {
            logical_expert_bytes: 2 * GIB,
            occupancy: crate::expert_tier::LayerOccupancySnapshot {
                resident_bytes: GIB,
                resident_blocks: 8,
                ..Default::default()
            },
            device_staging_bytes: 0,
            device_staging_reclaimable_bytes: 0,
            host_pinned_expert_bytes: 0,
            host_pinned_staging_bytes: 64 * MIB,
            host_pageable_staging_bytes: pageable,
            transient_migration_bytes: 0,
            adopt_preallocated: adopt,
        };

        binding.bind_input(&ledger, make_input(staging_buf.capacity() as u64, true));
        let initial_stage = ledger.snapshot().category(
            PhysicalMemoryDomain::HostRam,
            ResourceCategory::StagingBuffers,
        );
        assert_eq!(initial_stage.backed_bytes, 64 * MIB + 1_000_000);
        assert_eq!(initial_stage.pinned_bytes, 64 * MIB);
        assert_eq!(initial_stage.outstanding_credits, 32 * MIB);

        // Stale caller snapshot reporting 0 (e.g. `input_for_bank_tier`) must NOT overwrite the
        // binding's authoritative 1_000_000 B pageable staging commitment.
        binding.sync_input(make_input(0, false));
        assert_eq!(
            ledger
                .snapshot()
                .category(
                    PhysicalMemoryDomain::HostRam,
                    ResourceCategory::StagingBuffers
                )
                .backed_bytes,
            64 * MIB + 1_000_000
        );

        // Refused transient-peak growth leaves buffer capacity and ledger commitment unchanged.
        assert!(
            net_only
                .admit_and_resize_exact_buf(&mut staging_buf, 1_100_000, "test binding growth")
                .is_err()
        );
        assert_eq!(staging_buf.capacity(), 1_000_000);
        assert_eq!(
            ledger
                .snapshot()
                .category(
                    PhysicalMemoryDomain::HostRam,
                    ResourceCategory::StagingBuffers
                )
                .backed_bytes,
            64 * MIB + 1_000_000
        );

        // Admitted transient-peak growth succeeds, updates the binding monotonically, and stays
        // retained across subsequent stale-0 syncs.
        assert!(
            peak_ample
                .admit_and_resize_exact_buf(&mut staging_buf, 1_100_000, "test binding growth")
                .expect("admitted transient-peak growth")
        );
        let new_cap = staging_buf.capacity() as u64;
        assert!(new_cap >= 1_100_000 && new_cap <= peak_ample.payload_spare());
        binding.sync_input(make_input(new_cap, false));
        binding.sync_input(make_input(0, false));
        let grown_stage = ledger.snapshot().category(
            PhysicalMemoryDomain::HostRam,
            ResourceCategory::StagingBuffers,
        );
        assert_eq!(grown_stage.backed_bytes, 64 * MIB + new_cap);
        assert_eq!(grown_stage.pinned_bytes, 64 * MIB);
        assert_eq!(grown_stage.outstanding_credits, 32 * MIB);

        // Dropping the binding removes only its expert overlay while preserving concurrent KV
        // staging reservations intact.
        drop(binding);
        let after_drop = ledger.snapshot().category(
            PhysicalMemoryDomain::HostRam,
            ResourceCategory::StagingBuffers,
        );
        assert_eq!(after_drop.backed_bytes, 0);
        assert_eq!(after_drop.pinned_bytes, 0);
        assert_eq!(after_drop.outstanding_credits, 32 * MIB);
        drop(kv_stage_res);
        assert_eq!(
            ledger
                .snapshot()
                .category(
                    PhysicalMemoryDomain::HostRam,
                    ResourceCategory::StagingBuffers
                )
                .outstanding_credits,
            0
        );
    }

    #[test]
    fn expert_ledger_binding_same_ledger_rebinds_preserve_monotonic_pageable_staging() {
        let ledger1 = Arc::new(ResourceLedger::discrete(24 * GIB, 32 * GIB));
        let ledger2 = Arc::new(ResourceLedger::discrete(24 * GIB, 32 * GIB));
        let kv_owner1 = ledger1.register_owner(ResourceOwnerKind::ProgressiveKv, "kv_l1");
        let kv_res1 = ledger1
            .try_reserve(
                kv_owner1,
                PhysicalMemoryDomain::HostRam,
                ResourceCategory::StagingBuffers,
                16 * MIB,
            )
            .expect("kv reserve l1");
        let kv_owner2 = ledger2.register_owner(ResourceOwnerKind::ProgressiveKv, "kv_l2");
        let kv_res2 = ledger2
            .try_reserve(
                kv_owner2,
                PhysicalMemoryDomain::HostRam,
                ResourceCategory::StagingBuffers,
                24 * MIB,
            )
            .expect("kv reserve l2");

        let make_input = |pageable: u64, adopt: bool| ExpertResidencyLedgerInput {
            logical_expert_bytes: 2 * GIB,
            occupancy: crate::expert_tier::LayerOccupancySnapshot {
                resident_bytes: GIB,
                resident_blocks: 8,
                ..Default::default()
            },
            device_staging_bytes: 0,
            device_staging_reclaimable_bytes: 0,
            host_pinned_expert_bytes: 0,
            host_pinned_staging_bytes: 64 * MIB,
            host_pageable_staging_bytes: pageable,
            transient_migration_bytes: 0,
            adopt_preallocated: adopt,
        };

        let mut binding = ExpertLedgerBinding::default();
        binding.bind_input(&ledger1, make_input(1_000_000, true));
        assert_eq!(
            ledger1
                .snapshot()
                .category(
                    PhysicalMemoryDomain::HostRam,
                    ResourceCategory::StagingBuffers
                )
                .backed_bytes,
            64 * MIB + 1_000_000
        );

        // Same-ledger `bind_input` carrying stale 0 must preserve authoritative 1_000_000 B.
        binding.bind_input(&ledger1, make_input(0, false));
        assert_eq!(
            binding.host_pageable_staging_bytes.load(Ordering::Acquire),
            1_000_000
        );
        assert_eq!(
            ledger1
                .snapshot()
                .category(
                    PhysicalMemoryDomain::HostRam,
                    ResourceCategory::StagingBuffers
                )
                .backed_bytes,
            64 * MIB + 1_000_000
        );

        // Same-ledger `bind_with_host_pinned` must also preserve authoritative 1_000_000 B.
        binding.bind_with_host_pinned(
            &ledger1,
            2 * GIB,
            0,
            0,
            64 * MIB,
            crate::expert_tier::LayerOccupancySnapshot {
                resident_bytes: GIB,
                resident_blocks: 8,
                ..Default::default()
            },
            false,
        );
        assert_eq!(
            binding.host_pageable_staging_bytes.load(Ordering::Acquire),
            1_000_000
        );
        assert_eq!(
            ledger1
                .snapshot()
                .category(
                    PhysicalMemoryDomain::HostRam,
                    ResourceCategory::StagingBuffers
                )
                .backed_bytes,
            64 * MIB + 1_000_000
        );

        // Monotonic increase on same-ledger `bind_input` advances the authoritative value and
        // stays preserved across subsequent stale-zero `bind_input` and `bind_with_host_pinned`.
        binding.bind_input(&ledger1, make_input(1_500_000, false));
        binding.bind_input(&ledger1, make_input(500_000, false));
        binding.bind_with_host_pinned(
            &ledger1,
            2 * GIB,
            0,
            0,
            64 * MIB,
            crate::expert_tier::LayerOccupancySnapshot {
                resident_bytes: GIB,
                resident_blocks: 8,
                ..Default::default()
            },
            false,
        );
        assert_eq!(
            binding.host_pageable_staging_bytes.load(Ordering::Acquire),
            1_500_000
        );
        assert_eq!(
            ledger1
                .snapshot()
                .category(
                    PhysicalMemoryDomain::HostRam,
                    ResourceCategory::StagingBuffers
                )
                .backed_bytes,
            64 * MIB + 1_500_000
        );

        // Rebinding to a DIFFERENT ledger removes only the expert overlay from `ledger1` (leaving
        // `kv_res1` intact) and resets `host_pageable_staging_bytes` for the newly bound owner.
        binding.bind_input(&ledger2, make_input(250_000, true));
        let l1_after = ledger1.snapshot().category(
            PhysicalMemoryDomain::HostRam,
            ResourceCategory::StagingBuffers,
        );
        assert_eq!(l1_after.backed_bytes, 0);
        assert_eq!(l1_after.outstanding_credits, 16 * MIB);
        assert_eq!(
            binding.host_pageable_staging_bytes.load(Ordering::Acquire),
            250_000
        );
        let l2_stage = ledger2.snapshot().category(
            PhysicalMemoryDomain::HostRam,
            ResourceCategory::StagingBuffers,
        );
        assert_eq!(l2_stage.backed_bytes, 64 * MIB + 250_000);
        assert_eq!(l2_stage.outstanding_credits, 24 * MIB);

        // Dropping the binding removes only its owner overlay from `ledger2`, preserving `kv_res2`.
        drop(binding);
        let l2_after = ledger2.snapshot().category(
            PhysicalMemoryDomain::HostRam,
            ResourceCategory::StagingBuffers,
        );
        assert_eq!(l2_after.backed_bytes, 0);
        assert_eq!(l2_after.outstanding_credits, 24 * MIB);
        drop(kv_res1);
        drop(kv_res2);
    }

    #[test]
    fn a_grant_accepts_only_nonzero_monotonic_allocation_generations() {
        let dir = tempfile::tempdir().expect("temp dir");
        let ledger = Arc::new(ResourceLedger::discrete(24 * GIB, 8 * GIB));
        ledger
            .attach_host_ledger(dir.path().join("host-ledger"), None, None)
            .expect("attach host ledger");
        let grant = ledger
            .issue_worker_grant(IssueWorkerGrantInput {
                device_key: None,
                strict_ceiling: false,
                authorized_bytes: [0; PhysicalMemoryDomain::COUNT],
                parent_backed_bytes: [0; PhysicalMemoryDomain::COUNT],
                unified_accel_authorized: 0,
                unified_accel_parent_backed: 0,
                commitment_version: 1,
                category_commitments: Vec::new(),
            })
            .expect("issue grant");
        assert!(!grant.accepts_allocation_generation(0));
        assert!(!grant.claim_allocation_generation(0));
        assert_eq!(grant.settled_allocation_generation(), 0);
        assert!(grant.accepts_allocation_generation(1));
        assert!(grant.claim_allocation_generation(1));
        assert_eq!(grant.settled_allocation_generation(), 1);
        assert!(grant.accepts_allocation_generation(1));
        assert!(grant.claim_allocation_generation(1));
        assert!(grant.claim_allocation_generation(3));
        assert_eq!(grant.settled_allocation_generation(), 3);
        assert!(!grant.accepts_allocation_generation(2));
        assert!(!grant.claim_allocation_generation(2));
        assert_eq!(
            grant.settled_allocation_generation(),
            3,
            "an older generation never rewinds the accepted generation"
        );
    }

    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    #[test]
    fn host_pinned_expert_bytes_updates_discrete_and_unified_ledgers() {
        let discrete = ResourceLedger::discrete(24 * GIB, 32 * GIB);
        let host = discrete.canonical_host_domain();
        let dev = discrete.canonical_device_domain();
        assert_ne!(host, dev);
        discrete.update_host_pinned_expert_bytes(0, 128 * MIB);
        let snap1 = discrete.snapshot();
        assert_eq!(
            snap1
                .category(host, ResourceCategory::ExpertWeights)
                .pinned_bytes,
            128 * MIB
        );
        assert_eq!(
            snap1
                .category(host, ResourceCategory::ExpertWeights)
                .backed_bytes,
            128 * MIB
        );
        discrete.update_host_pinned_expert_bytes(128 * MIB, 256 * MIB);
        let snap2 = discrete.snapshot();
        assert_eq!(
            snap2
                .category(host, ResourceCategory::ExpertWeights)
                .pinned_bytes,
            256 * MIB
        );
        assert_eq!(
            snap2
                .category(host, ResourceCategory::ExpertWeights)
                .peak_live_bytes,
            256 * MIB
        );

        let unified = ResourceLedger::unified(64 * GIB, None);
        let udev = unified.canonical_device_domain();
        assert_eq!(udev, unified.canonical_host_domain());
        unified.update_host_pinned_expert_bytes(0, 64 * MIB);
        let usnap1 = unified.snapshot();
        assert_eq!(
            usnap1
                .category(udev, ResourceCategory::ExpertWeights)
                .pinned_bytes,
            64 * MIB
        );
        assert_eq!(
            usnap1
                .category(udev, ResourceCategory::ExpertWeights)
                .backed_bytes,
            64 * MIB
        );
        unified.update_host_pinned_expert_bytes(64 * MIB, 96 * MIB);
        let usnap2 = unified.snapshot();
        assert_eq!(
            usnap2
                .category(udev, ResourceCategory::ExpertWeights)
                .pinned_bytes,
            96 * MIB
        );
        assert_eq!(
            usnap2
                .category(udev, ResourceCategory::ExpertWeights)
                .peak_live_bytes,
            96 * MIB
        );
    }

    #[test]
    fn expert_ledger_binding_sync_device_staging_tracks_cache_and_preserves_host_staging() {
        let ledger = Arc::new(ResourceLedger::discrete(4 * GIB, 8 * GIB));
        let dev = PhysicalMemoryDomain::DiscreteDevice;
        let host = PhysicalMemoryDomain::HostRam;
        let mut binding = ExpertLedgerBinding::default();
        let occ = crate::expert_tier::LayerOccupancySnapshot {
            resident_bytes: 512 * MIB,
            ..Default::default()
        };
        binding.bind_input(
            &ledger,
            ExpertResidencyLedgerInput {
                logical_expert_bytes: GIB,
                occupancy: occ,
                device_staging_bytes: 64 * MIB,
                device_staging_reclaimable_bytes: 0,
                host_pinned_expert_bytes: 32 * MIB,
                host_pinned_staging_bytes: 16 * MIB,
                host_pageable_staging_bytes: 8 * MIB,
                transient_migration_bytes: 0,
                adopt_preallocated: false,
            },
        );
        let s0 = ledger.snapshot();
        assert_eq!(
            s0.category(dev, ResourceCategory::ExpertWeights)
                .occupied_bytes,
            512 * MIB
        );
        assert_eq!(
            s0.category(dev, ResourceCategory::StagingBuffers)
                .occupied_bytes,
            64 * MIB
        );
        assert_eq!(
            s0.category(host, ResourceCategory::ExpertWeights)
                .pinned_bytes,
            32 * MIB
        );
        assert_eq!(
            s0.category(host, ResourceCategory::StagingBuffers)
                .occupied_bytes,
            24 * MIB
        );
        assert_eq!(
            s0.category(host, ResourceCategory::StagingBuffers)
                .pinned_bytes,
            16 * MIB
        );

        binding.sync_device_staging(occ, 96 * MIB, false);
        let s1 = ledger.snapshot();
        assert_eq!(
            s1.category(dev, ResourceCategory::StagingBuffers)
                .occupied_bytes,
            96 * MIB
        );
        assert_eq!(
            s1.category(host, ResourceCategory::ExpertWeights)
                .pinned_bytes,
            32 * MIB
        );
        assert_eq!(
            s1.category(host, ResourceCategory::StagingBuffers)
                .occupied_bytes,
            24 * MIB
        );
        assert_eq!(
            s1.category(host, ResourceCategory::StagingBuffers)
                .pinned_bytes,
            16 * MIB
        );

        binding.sync_device_staging(occ, 0, false);
        let s2 = ledger.snapshot();
        assert_eq!(
            s2.category(dev, ResourceCategory::StagingBuffers)
                .occupied_bytes,
            0
        );
        assert_eq!(
            s2.category(dev, ResourceCategory::StagingBuffers)
                .peak_live_bytes,
            96 * MIB
        );
        assert_eq!(
            s2.category(dev, ResourceCategory::ExpertWeights)
                .occupied_bytes,
            512 * MIB
        );
        assert_eq!(
            s2.category(host, ResourceCategory::ExpertWeights)
                .pinned_bytes,
            32 * MIB
        );
        assert_eq!(
            s2.category(host, ResourceCategory::StagingBuffers)
                .occupied_bytes,
            24 * MIB
        );
        assert_eq!(
            s2.category(host, ResourceCategory::StagingBuffers)
                .pinned_bytes,
            16 * MIB
        );

        let unified = Arc::new(ResourceLedger::unified(8 * GIB, None));
        let udev = PhysicalMemoryDomain::UnifiedMemory;
        let mut ubinding = ExpertLedgerBinding::default();
        ubinding.bind(&unified, GIB, 64 * MIB, 16 * MIB, occ, false);
        ubinding.sync_device_staging(occ, 96 * MIB, false);
        let us1 = unified.snapshot();
        assert_eq!(
            us1.category(udev, ResourceCategory::StagingBuffers)
                .occupied_bytes,
            112 * MIB
        );
        assert_eq!(
            us1.category(udev, ResourceCategory::StagingBuffers)
                .pinned_bytes,
            16 * MIB
        );
        ubinding.sync_device_staging(occ, 0, false);
        let us2 = unified.snapshot();
        assert_eq!(
            us2.category(udev, ResourceCategory::StagingBuffers)
                .occupied_bytes,
            16 * MIB
        );
        assert_eq!(
            us2.category(udev, ResourceCategory::StagingBuffers)
                .peak_live_bytes,
            112 * MIB
        );
    }

    #[test]
    fn expert_ledger_binding_scoped_transient_isolates_snapshot_and_owner_overlays() {
        let occ = crate::expert_tier::LayerOccupancySnapshot {
            resident_bytes: 512 * MIB,
            ..Default::default()
        };

        let ledger = Arc::new(ResourceLedger::discrete(4 * GIB, 8 * GIB));
        let dev = PhysicalMemoryDomain::DiscreteDevice;
        let mut binding = ExpertLedgerBinding::default();
        binding.bind(&ledger, GIB, 64 * MIB, 16 * MIB, occ, false);

        {
            let _guard = binding
                .scoped_transient(256 * MIB)
                .expect("bound ledger returns transient peak guard");
            assert_eq!(
                ledger
                    .snapshot()
                    .category(dev, ResourceCategory::ExpertWeights)
                    .transient_peak_bytes,
                256 * MIB
            );
            binding.sync_device_staging(occ, 96 * MIB, false);
            let during = ledger.snapshot();
            assert_eq!(
                during
                    .category(dev, ResourceCategory::ExpertWeights)
                    .transient_peak_bytes,
                256 * MIB
            );
            assert_eq!(
                during
                    .category(dev, ResourceCategory::ExpertWeights)
                    .occupied_bytes,
                512 * MIB
            );
            assert_eq!(
                during
                    .category(dev, ResourceCategory::StagingBuffers)
                    .occupied_bytes,
                96 * MIB
            );
        }

        let after = ledger.snapshot();
        assert_eq!(
            after
                .category(dev, ResourceCategory::ExpertWeights)
                .transient_peak_bytes,
            0
        );
        assert_eq!(
            after
                .category(dev, ResourceCategory::ExpertWeights)
                .occupied_bytes,
            512 * MIB
        );
        assert_eq!(
            after
                .category(dev, ResourceCategory::StagingBuffers)
                .occupied_bytes,
            96 * MIB
        );
        assert_eq!(
            after
                .category(dev, ResourceCategory::StagingBuffers)
                .peak_live_bytes,
            96 * MIB
        );

        let unified = Arc::new(ResourceLedger::unified(8 * GIB, None));
        let udev = PhysicalMemoryDomain::UnifiedMemory;
        let mut ubinding = ExpertLedgerBinding::default();
        ubinding.bind(&unified, GIB, 64 * MIB, 16 * MIB, occ, false);
        {
            let _guard = ubinding
                .scoped_transient(192 * MIB)
                .expect("bound unified ledger returns transient peak guard");
            ubinding.sync_device_staging(occ, 80 * MIB, false);
            let during = unified.snapshot();
            assert_eq!(
                during
                    .category(udev, ResourceCategory::ExpertWeights)
                    .transient_peak_bytes,
                192 * MIB
            );
            assert_eq!(
                during
                    .category(udev, ResourceCategory::StagingBuffers)
                    .occupied_bytes,
                96 * MIB
            );
        }
        let uafter = unified.snapshot();
        assert_eq!(
            uafter
                .category(udev, ResourceCategory::ExpertWeights)
                .transient_peak_bytes,
            0
        );
        assert_eq!(
            uafter
                .category(udev, ResourceCategory::StagingBuffers)
                .occupied_bytes,
            96 * MIB
        );
        assert_eq!(
            uafter
                .category(udev, ResourceCategory::StagingBuffers)
                .pinned_bytes,
            16 * MIB
        );
    }

    #[test]
    fn expert_ledger_binding_reclaimable_device_staging_flows_into_headroom() {
        let occ = crate::expert_tier::LayerOccupancySnapshot {
            resident_bytes: 512 * MIB,
            ..Default::default()
        };

        // 1. Discrete reclaimable device staging flows into StagingBuffers and pressure_headroom.
        let discrete = Arc::new(ResourceLedger::discrete(4 * GIB, 8 * GIB));
        let dev = PhysicalMemoryDomain::DiscreteDevice;
        let host = PhysicalMemoryDomain::HostRam;
        let mut binding = ExpertLedgerBinding::default();
        binding.bind_tables_reclaimable(
            &discrete,
            std::iter::empty::<&crate::expert_tier::LayerBlockTable>(),
            64 * MIB,
            16 * MIB,
            false,
        );
        binding.sync_device_staging(occ, 64 * MIB, false);
        assert_eq!(
            discrete
                .snapshot()
                .category(dev, ResourceCategory::StagingBuffers)
                .reclaimable_bytes,
            64 * MIB
        );
        assert_eq!(
            discrete
                .snapshot()
                .category(host, ResourceCategory::StagingBuffers)
                .reclaimable_bytes,
            0
        );
        assert_eq!(
            discrete
                .pressure_headroom(None, 0, 1)
                .device
                .reclaimable_bytes,
            64 * MIB
        );
        binding.sync_device_staging(occ, 96 * MIB, false);
        assert_eq!(
            discrete
                .pressure_headroom(None, 0, 1)
                .device
                .reclaimable_bytes,
            96 * MIB
        );
        binding.sync_device_staging(occ, 0, false);
        assert_eq!(
            discrete
                .snapshot()
                .category(dev, ResourceCategory::StagingBuffers)
                .reclaimable_bytes,
            0
        );
        assert_eq!(
            discrete
                .pressure_headroom(None, 0, 1)
                .device
                .reclaimable_bytes,
            0
        );

        // 2. Unified topology keeps host_pinned_staging_bytes non-reclaimable.
        let unified = Arc::new(ResourceLedger::unified(8 * GIB, None));
        let udev = PhysicalMemoryDomain::UnifiedMemory;
        let mut ubinding = ExpertLedgerBinding::default();
        ubinding.bind_tables_reclaimable(
            &unified,
            std::iter::empty::<&crate::expert_tier::LayerBlockTable>(),
            80 * MIB,
            16 * MIB,
            false,
        );
        ubinding.sync_device_staging(occ, 80 * MIB, false);
        let us = unified.snapshot();
        let ustage = us.category(udev, ResourceCategory::StagingBuffers);
        assert_eq!(ustage.occupied_bytes, 96 * MIB);
        assert_eq!(ustage.pinned_bytes, 16 * MIB);
        assert_eq!(ustage.reclaimable_bytes, 80 * MIB);
        assert_eq!(
            unified
                .pressure_headroom(None, 0, 1)
                .device
                .reclaimable_bytes,
            80 * MIB
        );

        // 3. Oversized device_staging_reclaimable_bytes clamps to dev_staging.
        let clamp = ResourceLedger::discrete(4 * GIB, 8 * GIB);
        clamp.record_expert_residency(ExpertResidencyLedgerInput {
            logical_expert_bytes: GIB,
            occupancy: occ,
            device_staging_bytes: 32 * MIB,
            device_staging_reclaimable_bytes: 128 * MIB,
            host_pinned_expert_bytes: 0,
            host_pinned_staging_bytes: 0,
            host_pageable_staging_bytes: 0,
            transient_migration_bytes: 0,
            adopt_preallocated: false,
        });
        assert_eq!(
            clamp
                .snapshot()
                .category(dev, ResourceCategory::StagingBuffers)
                .reclaimable_bytes,
            32 * MIB
        );

        // 4. Default bind_tables keeps StagingBuffers non-reclaimable.
        let non_reclaim = Arc::new(ResourceLedger::discrete(4 * GIB, 8 * GIB));
        let mut nbinding = ExpertLedgerBinding::default();
        nbinding.bind_tables(
            &non_reclaim,
            std::iter::empty::<&crate::expert_tier::LayerBlockTable>(),
            64 * MIB,
            16 * MIB,
            false,
        );
        nbinding.sync_device_staging(occ, 64 * MIB, false);
        assert_eq!(
            non_reclaim
                .snapshot()
                .category(dev, ResourceCategory::StagingBuffers)
                .reclaimable_bytes,
            0
        );
        assert_eq!(
            non_reclaim
                .pressure_headroom(None, 0, 1)
                .device
                .reclaimable_bytes,
            0
        );

        // 5. Same-ledger rebind to bind_tables or bind_input clears device_staging_reclaimable.
        let rebind = Arc::new(ResourceLedger::discrete(4 * GIB, 8 * GIB));
        let mut rbinding = ExpertLedgerBinding::default();
        rbinding.bind_tables_reclaimable(
            &rebind,
            std::iter::empty::<&crate::expert_tier::LayerBlockTable>(),
            64 * MIB,
            0,
            false,
        );
        rbinding.bind_tables(
            &rebind,
            std::iter::empty::<&crate::expert_tier::LayerBlockTable>(),
            64 * MIB,
            0,
            false,
        );
        rbinding.sync_device_staging(occ, 64 * MIB, false);
        assert_eq!(
            rebind
                .snapshot()
                .category(dev, ResourceCategory::StagingBuffers)
                .reclaimable_bytes,
            0
        );
        rbinding.bind_tables_reclaimable(
            &rebind,
            std::iter::empty::<&crate::expert_tier::LayerBlockTable>(),
            64 * MIB,
            0,
            false,
        );
        rbinding.bind_input(
            &rebind,
            ExpertResidencyLedgerInput {
                logical_expert_bytes: GIB,
                occupancy: occ,
                device_staging_bytes: 64 * MIB,
                device_staging_reclaimable_bytes: 0,
                host_pinned_expert_bytes: 0,
                host_pinned_staging_bytes: 0,
                host_pageable_staging_bytes: 0,
                transient_migration_bytes: 0,
                adopt_preallocated: false,
            },
        );
        rbinding.sync_device_staging(occ, 64 * MIB, false);
        assert_eq!(
            rebind
                .snapshot()
                .category(dev, ResourceCategory::StagingBuffers)
                .reclaimable_bytes,
            0
        );

        // 6. occ.staging_bytes stays non-reclaimable alongside reclaimable device_staging_bytes.
        let mixed_occ = crate::expert_tier::LayerOccupancySnapshot {
            resident_bytes: 512 * MIB,
            staging_bytes: 16 * MIB,
            ..Default::default()
        };
        let mixed = Arc::new(ResourceLedger::discrete(4 * GIB, 8 * GIB));
        let mut mbinding = ExpertLedgerBinding::default();
        mbinding.bind_tables_reclaimable(
            &mixed,
            std::iter::empty::<&crate::expert_tier::LayerBlockTable>(),
            64 * MIB,
            0,
            false,
        );
        mbinding.sync_device_staging(mixed_occ, 64 * MIB, false);
        let mstage = mixed
            .snapshot()
            .category(dev, ResourceCategory::StagingBuffers);
        assert_eq!(mstage.occupied_bytes, 80 * MIB);
        assert_eq!(mstage.reclaimable_bytes, 64 * MIB);
    }

    #[test]
    fn try_reserve_and_issue_worker_grant_enforces_unified_pool_and_accel_ceilings() {
        let dir = tempfile::tempdir().expect("tempdir");
        let ukey = Some("unified".to_owned());
        let ledger = Arc::new(ResourceLedger::unified(16 * GIB, Some(10 * GIB)));
        ledger.set_local_nvme_capacity(Some(4 * GIB));
        ledger
            .attach_host_ledger(dir.path().to_path_buf(), ukey.clone(), None)
            .expect("attach unified ledger");
        let owner = ledger.register_owner(ResourceOwnerKind::Engine, "parent");
        let unified = PhysicalMemoryDomain::UnifiedMemory;
        let accel = PhysicalMemoryDomain::DiscreteDevice;
        let nvme = PhysicalMemoryDomain::LocalNvme;

        // Cumulative unified_pool_sum (9G + 8G = 17G > 16G) must refuse even though each leg fits.
        let over_pool = ledger.try_reserve_and_issue_worker_grant(
            owner,
            &[
                (unified, ResourceCategory::DenseWeights, 9 * GIB),
                (accel, ResourceCategory::DenseWeights, 8 * GIB),
            ],
            ukey.clone(),
            true,
            1,
        );
        assert!(over_pool.is_err(), "17G combined must exceed 16G pool");

        // unified_accel_sum (11G > 10G) must refuse even though total pool demand (12G) fits.
        let over_accel = ledger.try_reserve_and_issue_worker_grant(
            owner,
            &[
                (unified, ResourceCategory::DenseWeights, GIB),
                (accel, ResourceCategory::DenseWeights, 11 * GIB),
            ],
            ukey.clone(),
            true,
            1,
        );
        assert!(over_accel.is_err(), "11G accel must exceed 10G ceiling");

        // LocalNvme demand stays on per_dom_sum instead of inflating unified_pool_sum
        // (14G unified <= 16G and 3G nvme <= 4G, whereas 14G + 3G = 17G > 16G).
        let with_nvme = ledger
            .try_reserve_and_issue_worker_grant(
                owner,
                &[
                    (unified, ResourceCategory::DenseWeights, 14 * GIB),
                    (nvme, ResourceCategory::GlobalKv, 3 * GIB),
                ],
                ukey.clone(),
                true,
                1,
            )
            .expect("LocalNvme must not charge unified_pool_sum");
        assert_eq!(ledger.domain_headroom(unified), 2 * GIB);
        assert_eq!(ledger.domain_headroom(nvme), GIB);
        drop(with_nvme);

        // Valid unified + accel grant reserves both shared pool and accelerator ceiling.
        let grant = ledger
            .try_reserve_and_issue_worker_grant(
                owner,
                &[
                    (unified, ResourceCategory::DenseWeights, 7 * GIB),
                    (accel, ResourceCategory::DenseWeights, 5 * GIB),
                ],
                ukey,
                true,
                1,
            )
            .expect("12G pool and 5G accel fit");
        assert_eq!(ledger.domain_headroom(unified), 4 * GIB);
        assert_eq!(ledger.domain_headroom(accel), 4 * GIB);
        assert_eq!(
            ledger.unified_accel_reserved.load(Ordering::Relaxed),
            5 * GIB
        );
        drop(grant);
        assert_eq!(ledger.domain_headroom(unified), 16 * GIB);
        assert_eq!(ledger.domain_headroom(accel), 10 * GIB);
        assert_eq!(ledger.unified_accel_reserved.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn undo_and_commit_allocation_locked_preserve_unified_credits_and_owner_totals() {
        let ledger = Arc::new(ResourceLedger::unified(16 * GIB, Some(10 * GIB)));
        let owner = ledger.register_owner(ResourceOwnerKind::Engine, "rollback");
        let accel = PhysicalMemoryDomain::DiscreteDevice;
        let slot_dom = ledger.slot_domain(accel);
        let cat = ResourceCategory::DenseWeights;

        // 1. Roll back a credit-backed commit and verify slot, owner, and unified atomics restore.
        let mut book = ledger.lock_book();
        let _pub = ledger.publish_guard(&book);
        let mut res = ledger.reserve_credits_locked(&mut book, owner, accel, cat, 6 * GIB);
        res.active = false;
        let mut alloc = ledger.commit_allocation_locked(
            &mut book,
            owner,
            accel,
            cat,
            6 * GIB,
            5 * GIB,
            4 * GIB,
            3 * GIB,
        );
        alloc.active = false;
        let reserved_after_commit = ledger.unified_accel_reserved.load(Ordering::Relaxed);
        let backed_after_commit = ledger.unified_accel_backed.load(Ordering::Relaxed);

        ledger.undo_commit_allocation_locked(
            &mut book,
            owner,
            accel,
            cat,
            6 * GIB,
            5 * GIB,
            4 * GIB,
            3 * GIB,
        );
        drop(_pub);
        let st = book.owners.get(&owner).cloned().expect("owner present");
        drop(book);
        assert_eq!(reserved_after_commit, 0);
        assert_eq!(backed_after_commit, 5 * GIB);
        let snap = ledger.snapshot().category(slot_dom, cat);
        assert_eq!(snap.outstanding_credits, 6 * GIB);
        assert_eq!(snap.backed_bytes, 0);
        assert_eq!(snap.occupied_bytes, 0);
        assert_eq!(snap.live_bytes, 0);
        assert_eq!(
            ledger.unified_accel_reserved.load(Ordering::Relaxed),
            6 * GIB
        );
        assert_eq!(ledger.unified_accel_backed.load(Ordering::Relaxed), 0);
        assert_eq!(st.reserved_credits_bytes, 6 * GIB);
        assert_eq!(st.domain_reserved[accel.index()], 6 * GIB);
        assert_eq!(st.backed_bytes, 0);
        assert_eq!(st.domain_backed[accel.index()], 0);
        assert_eq!(st.occupied_bytes, 0);
        assert_eq!(st.live_bytes, 0);

        // 2. Non-zero credit commit and undo on HostRam (is_unified_accel == false) must leave
        //    unified_accel_reserved untouched (kills && -> || on commit:3704 and undo:3650).
        let host = PhysicalMemoryDomain::HostRam;
        let mut book2 = ledger.lock_book();
        let _pub2 = ledger.publish_guard(&book2);
        let mut hres = ledger.reserve_credits_locked(&mut book2, owner, host, cat, 2 * GIB);
        hres.active = false;
        let mut halloc = ledger.commit_allocation_locked(
            &mut book2,
            owner,
            host,
            cat,
            2 * GIB,
            2 * GIB,
            2 * GIB,
            2 * GIB,
        );
        halloc.active = false;
        let accel_res_after_host_commit = ledger.unified_accel_reserved.load(Ordering::Relaxed);
        ledger.undo_commit_allocation_locked(
            &mut book2,
            owner,
            host,
            cat,
            2 * GIB,
            2 * GIB,
            2 * GIB,
            2 * GIB,
        );
        drop(_pub2);
        drop(book2);
        let accel_res_after_host_undo = ledger.unified_accel_reserved.load(Ordering::Relaxed);
        assert_eq!(accel_res_after_host_commit, 6 * GIB);
        assert_eq!(accel_res_after_host_undo, 6 * GIB);

        // 3. Zero-credit commit and undo on unified accel must leave held credits untouched.
        let mut book3 = ledger.lock_book();
        let _pub3 = ledger.publish_guard(&book3);
        let mut zero_alloc = ledger.commit_allocation_locked(
            &mut book3,
            owner,
            accel,
            cat,
            0,
            3 * GIB,
            3 * GIB,
            2 * GIB,
        );
        zero_alloc.active = false;
        let reserved_after_zero_commit = ledger.unified_accel_reserved.load(Ordering::Relaxed);
        let backed_after_zero_commit = ledger.unified_accel_backed.load(Ordering::Relaxed);
        ledger.undo_commit_allocation_locked(
            &mut book3,
            owner,
            accel,
            cat,
            0,
            3 * GIB,
            3 * GIB,
            2 * GIB,
        );
        drop(_pub3);
        let st3 = book3.owners.get(&owner).cloned().expect("owner present");
        drop(book3);
        assert_eq!(reserved_after_zero_commit, 6 * GIB);
        assert_eq!(backed_after_zero_commit, 3 * GIB);
        // Step 2 left 2 GiB reserved on HostRam, which shares the unified pool slot.
        let snap3 = ledger.snapshot().category(slot_dom, cat);
        assert_eq!(snap3.outstanding_credits, 8 * GIB);
        assert_eq!(snap3.backed_bytes, 0);
        assert_eq!(
            ledger.unified_accel_reserved.load(Ordering::Relaxed),
            6 * GIB
        );
        assert_eq!(ledger.unified_accel_backed.load(Ordering::Relaxed), 0);
        assert_eq!(st3.reserved_credits_bytes, 8 * GIB);
        assert_eq!(st3.domain_reserved[accel.index()], 6 * GIB);
        assert_eq!(st3.domain_reserved[host.index()], 2 * GIB);
        assert_eq!(st3.backed_bytes, 0);
        assert_eq!(st3.domain_backed[accel.index()], 0);
    }
}
