//! Deterministic discrete-event simulator for Honeycomb KV residency,
//! dependency-aware GDN checkpoint retention, predictive prefetching,
//! and tier-aware SLO scheduling across GPU, peer GPU, host RAM, and local NVMe.
//!
//! All simulation clocks use integer nanoseconds (`u64`) and deterministic PRNG
//! sequences so ablation comparisons across hardware profiles, policy arms,
//! and workloads are bit-reproducible.

use std::cmp::Reverse;
use std::collections::{BTreeSet, BinaryHeap, HashMap, HashSet, VecDeque};
use std::fmt::Write as _;
use std::path::Path;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::EngError;

const MIB: u64 = 1024 * 1024;
const KIB: u64 = 1024;

/// Default block width in tokens (`128` tokens per logical cross-layer KV block).
pub const DEFAULT_BLOCK_TOKENS: usize = 128;
/// Default count of full-attention layers interleaved with recurrent GDN+MoE visits.
pub const DEFAULT_ATTN_LAYERS: usize = 10;
/// Per-layer KV payload bytes for one `128`-token block (`136 KiB`).
pub const DEFAULT_PER_LAYER_BLOCK_BYTES: u64 = 139_264;
/// Cross-layer logical block payload bytes (`10 * 139_264 = 1,392,640 B`, ~`1.328 MiB`).
pub const DEFAULT_BLOCK_BYTES: u64 = DEFAULT_ATTN_LAYERS as u64 * DEFAULT_PER_LAYER_BLOCK_BYTES;
/// Recurrent GDN checkpoint state size (`384 KiB`) carried on suffix/fork anchor blocks.
pub const DEFAULT_GDN_CHECKPOINT_BYTES: u64 = 384 * KIB;

/// Cryptographic scope digest binding prefix and block lookups to one tenant or
/// explicitly shared tenant group.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct TenantCacheScope(pub [u8; 32]);

impl TenantCacheScope {
    /// Derives a deterministic `TenantCacheScope` from a tenant or group label via SHA-256.
    pub fn from_label(label: &str) -> Self {
        let mut hasher = Sha256::new();
        hasher.update(b"fifi-tenant-scope-v1:");
        hasher.update(label.as_bytes());
        Self(hasher.finalize().into())
    }
}

/// Content-addressed lookup key pairing tenant isolation with a rolling prefix/block digest.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct BlockKey {
    pub scope: TenantCacheScope,
    pub content_digest: [u8; 32],
}

impl BlockKey {
    fn splitmix64(mut x: u64) -> u64 {
        x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        x ^ (x >> 31)
    }

    fn compute(
        scope: TenantCacheScope,
        prefix_seed: u64,
        block_index: usize,
        branch_salt: u64,
    ) -> Self {
        let base =
            prefix_seed ^ ((block_index as u64).rotate_left(17)) ^ branch_salt.rotate_left(41);
        let w0 = Self::splitmix64(base ^ 0x1111_1111_1111_1111).to_le_bytes();
        let w1 = Self::splitmix64(base ^ 0x2222_2222_2222_2222).to_le_bytes();
        let w2 = Self::splitmix64(base ^ 0x3333_3333_3333_3333).to_le_bytes();
        let w3 = Self::splitmix64(base ^ 0x4444_4444_4444_4444).to_le_bytes();
        let mut content_digest = [0u8; 32];
        content_digest[0..8].copy_from_slice(&w0);
        content_digest[8..16].copy_from_slice(&w1);
        content_digest[16..24].copy_from_slice(&w2);
        content_digest[24..32].copy_from_slice(&w3);
        Self {
            scope,
            content_digest,
        }
    }
}

/// Storage tier in the Honeycomb residency hierarchy.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum StorageTier {
    PrimaryGpu,
    PeerGpu,
    HostRam,
    LocalNvme,
    Dropped,
}

/// Calibrated hardware and hybrid model execution profile.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HardwareProfile {
    pub name: String,
    pub block_tokens: usize,
    pub attn_layers: usize,
    pub per_layer_block_bytes: u64,
    pub block_bytes: u64,
    pub gdn_checkpoint_bytes: u64,
    pub primary_pool_bytes: u64,
    pub primary_kv_blocks: usize,
    pub peer_pool_bytes: u64,
    pub peer_kv_blocks: usize,
    pub ram_pool_bytes: u64,
    pub ram_kv_blocks: usize,
    pub nvme_pool_bytes: u64,
    pub nvme_kv_blocks: usize,
    pub staging_slots: usize,
    pub pcie_h2d_gb_s: f64,
    pub pcie_dma_setup_us: f64,
    pub peer_p2p_gb_s: f64,
    pub peer_event_setup_us: f64,
    pub nvme_seq_gb_s: f64,
    pub nvme_extent_setup_us: f64,
    pub nvme_uncoalesced_setup_us: f64,
    pub prefill_tok_s: f64,
    pub gdn_replay_tok_s: f64,
    pub decode_step_ms: f64,
}

impl HardwareProfile {
    /// Calibrated single RTX 3090 preset (`2,048 MiB` primary KV, `4,096 MiB` RAM `ParkStore`,
    /// `65,536 MiB` local NVMe `NvmeSpillFile`, no peer GPU).
    pub fn single_gpu_3090() -> Self {
        Self {
            name: "single_gpu_3090".to_string(),
            block_tokens: DEFAULT_BLOCK_TOKENS,
            attn_layers: DEFAULT_ATTN_LAYERS,
            per_layer_block_bytes: DEFAULT_PER_LAYER_BLOCK_BYTES,
            block_bytes: DEFAULT_BLOCK_BYTES,
            gdn_checkpoint_bytes: DEFAULT_GDN_CHECKPOINT_BYTES,
            primary_pool_bytes: 2048 * MIB,
            primary_kv_blocks: 1505,
            peer_pool_bytes: 0,
            peer_kv_blocks: 0,
            ram_pool_bytes: 4096 * MIB,
            ram_kv_blocks: 3000,
            nvme_pool_bytes: 65536 * MIB,
            nvme_kv_blocks: 48000,
            staging_slots: 32,
            pcie_h2d_gb_s: 14.0,
            pcie_dma_setup_us: 80.0,
            peer_p2p_gb_s: 0.0,
            peer_event_setup_us: 0.0,
            nvme_seq_gb_s: 3.5,
            nvme_extent_setup_us: 220.0,
            nvme_uncoalesced_setup_us: 95.0,
            prefill_tok_s: 3600.0,
            gdn_replay_tok_s: 5200.0,
            decode_step_ms: 7.3,
        }
    }

    /// Calibrated dual-GPU preset: RTX 3080 (`1,024 MiB` primary KV) + RTX 3060
    /// (`6,144 MiB` `PeerKvTier` over PCIe P2P at `12.5 GB/s` and `18 us` `wait_peer_event`).
    pub fn dual_gpu_3080_3060_p2p() -> Self {
        Self {
            name: "dual_gpu_3080_3060_p2p".to_string(),
            block_tokens: DEFAULT_BLOCK_TOKENS,
            attn_layers: DEFAULT_ATTN_LAYERS,
            per_layer_block_bytes: DEFAULT_PER_LAYER_BLOCK_BYTES,
            block_bytes: DEFAULT_BLOCK_BYTES,
            gdn_checkpoint_bytes: DEFAULT_GDN_CHECKPOINT_BYTES,
            primary_pool_bytes: 1024 * MIB,
            primary_kv_blocks: 752,
            peer_pool_bytes: 6144 * MIB,
            peer_kv_blocks: 4515,
            ram_pool_bytes: 4096 * MIB,
            ram_kv_blocks: 3000,
            nvme_pool_bytes: 65536 * MIB,
            nvme_kv_blocks: 48000,
            staging_slots: 32,
            pcie_h2d_gb_s: 11.0,
            pcie_dma_setup_us: 80.0,
            peer_p2p_gb_s: 12.5,
            peer_event_setup_us: 18.0,
            nvme_seq_gb_s: 3.5,
            nvme_extent_setup_us: 220.0,
            nvme_uncoalesced_setup_us: 95.0,
            prefill_tok_s: 3600.0,
            gdn_replay_tok_s: 5200.0,
            decode_step_ms: 7.3,
        }
    }

    /// Validates profile parameters and byte capacities.
    pub fn validate(&self) -> Result<(), EngError> {
        if self.block_tokens == 0 || self.attn_layers == 0 || self.block_bytes == 0 {
            return Err(EngError::BadRequest(
                "HardwareProfile requires positive block_tokens, attn_layers, and block_bytes"
                    .into(),
            ));
        }
        if self.primary_pool_bytes < self.block_bytes || self.primary_kv_blocks == 0 {
            return Err(EngError::BadRequest(
                "HardwareProfile requires at least one primary GPU KV block".into(),
            ));
        }
        if self.ram_pool_bytes < self.block_bytes || self.staging_slots == 0 {
            return Err(EngError::BadRequest(
                "HardwareProfile requires positive RAM pool and staging slots".into(),
            ));
        }
        if self.pcie_h2d_gb_s <= 0.0
            || self.nvme_seq_gb_s <= 0.0
            || self.prefill_tok_s <= 0.0
            || self.gdn_replay_tok_s <= 0.0
            || self.decode_step_ms <= 0.0
        {
            return Err(EngError::BadRequest(
                "HardwareProfile requires positive bandwidth and compute rates".into(),
            ));
        }
        Ok(())
    }

    /// Whether a secondary PCIe peer GPU tier is enabled.
    pub fn has_peer_tier(&self) -> bool {
        self.peer_pool_bytes > 0 && self.peer_kv_blocks > 0 && self.peer_p2p_gb_s > 0.0
    }

    /// Compute window per full-attention layer (`decode_step_ms / attn_layers`, `0.73 ms` default).
    pub fn compute_per_layer_ms(&self) -> f64 {
        self.decode_step_ms / self.attn_layers as f64
    }

    fn tier_capacity_bytes(&self, tier: StorageTier) -> u64 {
        match tier {
            StorageTier::PrimaryGpu => self.primary_pool_bytes,
            StorageTier::PeerGpu => self.peer_pool_bytes,
            StorageTier::HostRam => self.ram_pool_bytes,
            StorageTier::LocalNvme => self.nvme_pool_bytes,
            StorageTier::Dropped => u64::MAX,
        }
    }

    fn resident_bytes(&self, is_gdn_anchor: bool, kv_footprint_scale: u64) -> u64 {
        let kv = self.block_bytes * kv_footprint_scale.max(1);
        if is_gdn_anchor {
            kv + self.gdn_checkpoint_bytes
        } else {
            kv
        }
    }
}

/// Victim selection policy when a tier exceeds its capacity.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum EvictionPolicy {
    /// Pure recency (`last_access_ns`), oblivious to GDN dependency chains and sharers.
    Lru,
    /// Junction-pinned LRU: retains shared fork-junction checkpoints and deprioritizes
    /// superseded earlier-turn checkpoints of linear conversations.
    JunctionPinnedLru,
    /// GreedyDual-Size with linear+quadratic recurrent `state_cost` and aging watermark `L`.
    GreedyDualSizeStateCost,
    /// Dependency-aware, GDN-checkpoint-aware, tier-differential value scoring.
    CostAware,
}

/// Predictive background promotion policy.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum PrefetchPolicy {
    /// Reactive restoration only when a request starts executing.
    Off,
    /// Enqueue-time storage prefetch only (begins on queue arrival, never prior to enqueue).
    EnqueueOnly,
    /// Causal engine telemetry only: queue lookahead + historical pause-duration hazard.
    CausalTelemetry { lead_time_ms: f64 },
    /// Engine telemetry + advisory `AgentRuntimeHint` signals emitted at pause time.
    CausalPlusAgentHints { lead_time_ms: f64 },
}

/// KV restoration synchronization across attention layers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum RestoreMode {
    /// Wait for all 10 layers of every missing block before starting token 0 execution.
    BulkBarrier,
    /// Overlap `layer 1..9` transfers on `copy_stream`/`peer_stream` behind `layer 0..8`
    /// `GDN + MoE` compute (`compute_per_layer_ms`).
    LayerPipelined,
}

/// Prefix sharing behavior across subagent branch bursts.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum BranchSharing {
    /// Each branch duplicates its own prefix blocks and pays independent fork cost.
    Disabled,
    /// Immutable full prefix blocks + fork GDN checkpoint are shared; only the partial
    /// tail block (`fork_len % 128 != 0`) is copied per branch.
    CopyOnWrite,
}

/// Admission queue ordering policy.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum QueuePolicy {
    /// Strict arrival-time ordering (`arrival_ns`).
    Fifo,
    /// Cache-aware longest-prefix-match ordering.
    CacheAwareLpm,
    /// Cache-aware longest-prefix-match with response-ratio aging.
    CacheAwareLpmWithAging,
    /// Prioritizes hot/peer-resident requests that meet `ttft_slo_ms` while staging cold
    /// NVMe requests in the background, bounded by `max_cold_deferral_ms`.
    TierAwareSlo {
        ttft_slo_ms: f64,
        max_cold_deferral_ms: f64,
    },
}

/// Transfer batching granularity across PCIe and NVMe.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum TransferGranularity {
    /// Individual `128`-token blocks (`136 KiB` uncoalesced NVMe layer ops).
    PerBlock128,
    /// Coalesces contiguous cold block runs `[b..b+k)` up to `max_blocks` into single extents.
    CoalescedSuperblock { max_blocks: usize },
}

/// Secondary Peer GPU retention strategy on multi-GPU configurations.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum PeerRetentionPolicy {
    /// Populate Peer GPU only when Primary GPU evicts blocks.
    ReactiveDemote,
    /// Keep warm paused/shared suffix & branch blocks cached in Peer GPU when spare room exists.
    PredictiveWarmCache,
}

/// Canonical 11-arm identifier (5 competitive reference baselines + 6 Honeycomb arms).
#[allow(non_camel_case_types)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum PolicyArm {
    RefIdleSlotRamPark,
    RefPreemptRecomputeOnly,
    RefJunctionPinnedLru,
    RefStateCostGdsfF16,
    RefStateCostGdsfQ8,
    ArmA_ExistingLru,
    ArmB_GdnCostEviction,
    ArmC_CostPlusPrefetch,
    ArmD_CostPlusTierScheduling,
    ArmE_CombinedEngineOnly,
    ArmF_CombinedWithAgentHints,
}

impl PolicyArm {
    /// All 11 deterministic arms (5 competitive references + 6 Honeycomb arms).
    pub const ALL: [PolicyArm; 11] = [
        PolicyArm::RefIdleSlotRamPark,
        PolicyArm::RefPreemptRecomputeOnly,
        PolicyArm::RefJunctionPinnedLru,
        PolicyArm::RefStateCostGdsfF16,
        PolicyArm::RefStateCostGdsfQ8,
        PolicyArm::ArmA_ExistingLru,
        PolicyArm::ArmB_GdnCostEviction,
        PolicyArm::ArmC_CostPlusPrefetch,
        PolicyArm::ArmD_CostPlusTierScheduling,
        PolicyArm::ArmE_CombinedEngineOnly,
        PolicyArm::ArmF_CombinedWithAgentHints,
    ];

    /// Stable human-readable label for tables and JSON reports.
    pub fn as_str(self) -> &'static str {
        match self {
            PolicyArm::RefIdleSlotRamPark => "RefIdleSlotRamPark",
            PolicyArm::RefPreemptRecomputeOnly => "RefPreemptRecomputeOnly",
            PolicyArm::RefJunctionPinnedLru => "RefJunctionPinnedLru",
            PolicyArm::RefStateCostGdsfF16 => "RefStateCostGdsfF16",
            PolicyArm::RefStateCostGdsfQ8 => "RefStateCostGdsfQ8",
            PolicyArm::ArmA_ExistingLru => "ArmA_ExistingLru",
            PolicyArm::ArmB_GdnCostEviction => "ArmB_GdnCostEviction",
            PolicyArm::ArmC_CostPlusPrefetch => "ArmC_CostPlusPrefetch",
            PolicyArm::ArmD_CostPlusTierScheduling => "ArmD_CostPlusTierScheduling",
            PolicyArm::ArmE_CombinedEngineOnly => "ArmE_CombinedEngineOnly",
            PolicyArm::ArmF_CombinedWithAgentHints => "ArmF_CombinedWithAgentHints",
        }
    }

    /// Constructs the composable [`HoneycombPolicy`] corresponding to this arm.
    pub fn policy(self) -> HoneycombPolicy {
        match self {
            PolicyArm::RefIdleSlotRamPark => HoneycombPolicy {
                name: self.as_str().to_string(),
                arm: Some(self),
                eviction: EvictionPolicy::Lru,
                prefetch: PrefetchPolicy::Off,
                restore: RestoreMode::BulkBarrier,
                branch_sharing: BranchSharing::CopyOnWrite,
                queue: QueuePolicy::Fifo,
                transfer: TransferGranularity::PerBlock128,
                peer_retention: PeerRetentionPolicy::ReactiveDemote,
                tenant_isolation_enforced: true,
                admission_shedding_enabled: true,
                peer_tier_enabled: false,
                ram_offload_enabled: true,
                nvme_offload_enabled: false,
                whole_slot_idle_ram_park: true,
                kv_footprint_scale: 1,
            },
            PolicyArm::RefPreemptRecomputeOnly => HoneycombPolicy {
                name: self.as_str().to_string(),
                arm: Some(self),
                eviction: EvictionPolicy::Lru,
                prefetch: PrefetchPolicy::Off,
                restore: RestoreMode::BulkBarrier,
                branch_sharing: BranchSharing::CopyOnWrite,
                queue: QueuePolicy::Fifo,
                transfer: TransferGranularity::PerBlock128,
                peer_retention: PeerRetentionPolicy::ReactiveDemote,
                tenant_isolation_enforced: true,
                admission_shedding_enabled: true,
                peer_tier_enabled: false,
                ram_offload_enabled: false,
                nvme_offload_enabled: false,
                whole_slot_idle_ram_park: false,
                kv_footprint_scale: 1,
            },
            PolicyArm::RefJunctionPinnedLru => HoneycombPolicy {
                name: self.as_str().to_string(),
                arm: Some(self),
                eviction: EvictionPolicy::JunctionPinnedLru,
                prefetch: PrefetchPolicy::Off,
                restore: RestoreMode::BulkBarrier,
                branch_sharing: BranchSharing::CopyOnWrite,
                queue: QueuePolicy::CacheAwareLpm,
                transfer: TransferGranularity::PerBlock128,
                peer_retention: PeerRetentionPolicy::ReactiveDemote,
                tenant_isolation_enforced: true,
                admission_shedding_enabled: true,
                peer_tier_enabled: false,
                ram_offload_enabled: true,
                nvme_offload_enabled: true,
                whole_slot_idle_ram_park: false,
                kv_footprint_scale: 1,
            },
            PolicyArm::RefStateCostGdsfF16 => HoneycombPolicy {
                name: self.as_str().to_string(),
                arm: Some(self),
                eviction: EvictionPolicy::GreedyDualSizeStateCost,
                prefetch: PrefetchPolicy::EnqueueOnly,
                restore: RestoreMode::BulkBarrier,
                branch_sharing: BranchSharing::CopyOnWrite,
                queue: QueuePolicy::CacheAwareLpmWithAging,
                transfer: TransferGranularity::PerBlock128,
                peer_retention: PeerRetentionPolicy::ReactiveDemote,
                tenant_isolation_enforced: true,
                admission_shedding_enabled: true,
                peer_tier_enabled: false,
                ram_offload_enabled: true,
                nvme_offload_enabled: true,
                whole_slot_idle_ram_park: false,
                kv_footprint_scale: 2,
            },
            PolicyArm::RefStateCostGdsfQ8 => HoneycombPolicy {
                name: self.as_str().to_string(),
                arm: Some(self),
                eviction: EvictionPolicy::GreedyDualSizeStateCost,
                prefetch: PrefetchPolicy::EnqueueOnly,
                restore: RestoreMode::BulkBarrier,
                branch_sharing: BranchSharing::CopyOnWrite,
                queue: QueuePolicy::CacheAwareLpmWithAging,
                transfer: TransferGranularity::PerBlock128,
                peer_retention: PeerRetentionPolicy::ReactiveDemote,
                tenant_isolation_enforced: true,
                admission_shedding_enabled: true,
                peer_tier_enabled: false,
                ram_offload_enabled: true,
                nvme_offload_enabled: true,
                whole_slot_idle_ram_park: false,
                kv_footprint_scale: 1,
            },
            PolicyArm::ArmA_ExistingLru => HoneycombPolicy {
                name: self.as_str().to_string(),
                arm: Some(self),
                eviction: EvictionPolicy::Lru,
                prefetch: PrefetchPolicy::Off,
                restore: RestoreMode::BulkBarrier,
                branch_sharing: BranchSharing::Disabled,
                queue: QueuePolicy::Fifo,
                transfer: TransferGranularity::PerBlock128,
                peer_retention: PeerRetentionPolicy::ReactiveDemote,
                tenant_isolation_enforced: true,
                admission_shedding_enabled: true,
                peer_tier_enabled: true,
                ram_offload_enabled: true,
                nvme_offload_enabled: true,
                whole_slot_idle_ram_park: false,
                kv_footprint_scale: 1,
            },
            PolicyArm::ArmB_GdnCostEviction => HoneycombPolicy {
                name: self.as_str().to_string(),
                arm: Some(self),
                eviction: EvictionPolicy::CostAware,
                prefetch: PrefetchPolicy::Off,
                restore: RestoreMode::BulkBarrier,
                branch_sharing: BranchSharing::CopyOnWrite,
                queue: QueuePolicy::Fifo,
                transfer: TransferGranularity::PerBlock128,
                peer_retention: PeerRetentionPolicy::ReactiveDemote,
                tenant_isolation_enforced: true,
                admission_shedding_enabled: true,
                peer_tier_enabled: true,
                ram_offload_enabled: true,
                nvme_offload_enabled: true,
                whole_slot_idle_ram_park: false,
                kv_footprint_scale: 1,
            },
            PolicyArm::ArmC_CostPlusPrefetch => HoneycombPolicy {
                name: self.as_str().to_string(),
                arm: Some(self),
                eviction: EvictionPolicy::CostAware,
                prefetch: PrefetchPolicy::CausalTelemetry {
                    lead_time_ms: 350.0,
                },
                restore: RestoreMode::BulkBarrier,
                branch_sharing: BranchSharing::CopyOnWrite,
                queue: QueuePolicy::Fifo,
                transfer: TransferGranularity::PerBlock128,
                peer_retention: PeerRetentionPolicy::PredictiveWarmCache,
                tenant_isolation_enforced: true,
                admission_shedding_enabled: true,
                peer_tier_enabled: true,
                ram_offload_enabled: true,
                nvme_offload_enabled: true,
                whole_slot_idle_ram_park: false,
                kv_footprint_scale: 1,
            },
            PolicyArm::ArmD_CostPlusTierScheduling => HoneycombPolicy {
                name: self.as_str().to_string(),
                arm: Some(self),
                eviction: EvictionPolicy::CostAware,
                prefetch: PrefetchPolicy::Off,
                restore: RestoreMode::BulkBarrier,
                branch_sharing: BranchSharing::CopyOnWrite,
                queue: QueuePolicy::TierAwareSlo {
                    ttft_slo_ms: 500.0,
                    max_cold_deferral_ms: 600.0,
                },
                transfer: TransferGranularity::PerBlock128,
                peer_retention: PeerRetentionPolicy::ReactiveDemote,
                tenant_isolation_enforced: true,
                admission_shedding_enabled: true,
                peer_tier_enabled: true,
                ram_offload_enabled: true,
                nvme_offload_enabled: true,
                whole_slot_idle_ram_park: false,
                kv_footprint_scale: 1,
            },
            PolicyArm::ArmE_CombinedEngineOnly => HoneycombPolicy {
                name: self.as_str().to_string(),
                arm: Some(self),
                eviction: EvictionPolicy::CostAware,
                prefetch: PrefetchPolicy::CausalTelemetry {
                    lead_time_ms: 350.0,
                },
                restore: RestoreMode::LayerPipelined,
                branch_sharing: BranchSharing::CopyOnWrite,
                queue: QueuePolicy::TierAwareSlo {
                    ttft_slo_ms: 500.0,
                    max_cold_deferral_ms: 600.0,
                },
                transfer: TransferGranularity::CoalescedSuperblock { max_blocks: 8 },
                peer_retention: PeerRetentionPolicy::PredictiveWarmCache,
                tenant_isolation_enforced: true,
                admission_shedding_enabled: true,
                peer_tier_enabled: true,
                ram_offload_enabled: true,
                nvme_offload_enabled: true,
                whole_slot_idle_ram_park: false,
                kv_footprint_scale: 1,
            },
            PolicyArm::ArmF_CombinedWithAgentHints => HoneycombPolicy {
                name: self.as_str().to_string(),
                arm: Some(self),
                eviction: EvictionPolicy::CostAware,
                prefetch: PrefetchPolicy::CausalPlusAgentHints {
                    lead_time_ms: 350.0,
                },
                restore: RestoreMode::LayerPipelined,
                branch_sharing: BranchSharing::CopyOnWrite,
                queue: QueuePolicy::TierAwareSlo {
                    ttft_slo_ms: 500.0,
                    max_cold_deferral_ms: 600.0,
                },
                transfer: TransferGranularity::CoalescedSuperblock { max_blocks: 8 },
                peer_retention: PeerRetentionPolicy::PredictiveWarmCache,
                tenant_isolation_enforced: true,
                admission_shedding_enabled: true,
                peer_tier_enabled: true,
                ram_offload_enabled: true,
                nvme_offload_enabled: true,
                whole_slot_idle_ram_park: false,
                kv_footprint_scale: 1,
            },
        }
    }
}

/// Composable simulator policy configuration across all optimization axes.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HoneycombPolicy {
    pub name: String,
    pub arm: Option<PolicyArm>,
    pub eviction: EvictionPolicy,
    pub prefetch: PrefetchPolicy,
    pub restore: RestoreMode,
    pub branch_sharing: BranchSharing,
    pub queue: QueuePolicy,
    pub transfer: TransferGranularity,
    pub peer_retention: PeerRetentionPolicy,
    pub tenant_isolation_enforced: bool,
    pub admission_shedding_enabled: bool,
    pub peer_tier_enabled: bool,
    pub ram_offload_enabled: bool,
    pub nvme_offload_enabled: bool,
    pub whole_slot_idle_ram_park: bool,
    pub kv_footprint_scale: u64,
}

impl HoneycombPolicy {
    /// Returns all 11 deterministic ablation arm policies (5 competitive references + 6 Honeycomb arms).
    pub fn ablation_suite() -> Vec<HoneycombPolicy> {
        PolicyArm::ALL.iter().map(|arm| arm.policy()).collect()
    }
}

/// Kind of advisory hint emitted by an agent runtime at pause or fork time.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum AgentHintEvent {
    ToolWait,
    SubagentFork,
    Cancel,
}

/// Advisory runtime hint emitted at tool-call pause / subagent fork time.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AgentRuntimeHint {
    pub hint_id: usize,
    pub emit_ns: u64,
    pub session_id: usize,
    pub scope: TenantCacheScope,
    pub prefix_seed: u64,
    pub prefix_tokens: usize,
    pub event: AgentHintEvent,
    pub expected_resume_ms: f64,
    pub retain_prefix: bool,
    pub branch_count: usize,
}

/// Category of request in a workload trace.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum RequestKind {
    InteractiveChat,
    MultiTurnResume,
    SubagentBranch,
    ColdLongContext,
    TenantIsolationProbe,
}

/// One simulated inference request in a deterministic [`WorkloadTrace`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SimRequest {
    pub req_id: usize,
    pub session_id: usize,
    pub tenant_index: usize,
    pub scope: TenantCacheScope,
    pub arrival_ns: u64,
    pub kind: RequestKind,
    /// Shared/cached prefix seed identifying the token sequence prior to `new_tokens`.
    pub prefix_seed: u64,
    /// Number of tokens in the logical prefix (`0` for a fresh cold prompt with no prior history).
    pub prefix_tokens: usize,
    /// Additional unique tokens generated/prefilled for this turn or branch.
    pub new_tokens: usize,
    /// Distinct branch identifier for subagent bursts (`0` for main trunk).
    pub branch_id: usize,
    /// Whether this request's prefix blocks start pre-parked on `LocalNvme`.
    pub pre_parked_on_nvme: bool,
    /// Per-request TTFT SLO target in milliseconds.
    pub ttft_slo_ms: f64,
    /// Optional cancellation offset after `arrival_ns` (models mid-queue/mid-transfer aborts).
    pub cancel_after_ms: Option<f64>,
    /// Expected number of branches sharing this prefix (`1` for normal sessions, `4` for forks).
    pub expected_sharers: usize,
    /// Whether this session expects future turns (causal hint for `p_reuse`).
    pub multi_turn_active: bool,
}

impl SimRequest {
    fn total_tokens(&self) -> usize {
        self.prefix_tokens + self.new_tokens
    }
}

/// Canonical workload selector.
#[allow(non_camel_case_types)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum WorkloadId {
    W1_MultiUserChat,
    W2_CodingAgents,
    W3_MemoryPressure,
    W4_Adversarial,
}

impl WorkloadId {
    /// All four canonical workloads.
    pub const ALL: [WorkloadId; 4] = [
        WorkloadId::W1_MultiUserChat,
        WorkloadId::W2_CodingAgents,
        WorkloadId::W3_MemoryPressure,
        WorkloadId::W4_Adversarial,
    ];

    /// Stable human-readable label.
    pub fn as_str(self) -> &'static str {
        match self {
            WorkloadId::W1_MultiUserChat => "W1_MultiUserChat",
            WorkloadId::W2_CodingAgents => "W2_CodingAgents",
            WorkloadId::W3_MemoryPressure => "W3_MemoryPressure",
            WorkloadId::W4_Adversarial => "W4_Adversarial",
        }
    }
}

/// Deterministic seeded trace of requests and advisory pause/fork hints.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WorkloadTrace {
    pub workload_id: WorkloadId,
    pub seed: u64,
    pub requests: Vec<SimRequest>,
    pub hints: Vec<AgentRuntimeHint>,
}

/// Simple deterministic 64-bit SplitMix PRNG (no external dependencies).
struct DeterministicRng {
    state: u64,
}

impl DeterministicRng {
    fn new(seed: u64) -> Self {
        Self {
            state: seed ^ 0x9e37_79b9_7f4a_7c15,
        }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn range_u64(&mut self, lo: u64, hi_inclusive: u64) -> u64 {
        if hi_inclusive <= lo {
            return lo;
        }
        lo + (self.next_u64() % (hi_inclusive - lo + 1))
    }

    fn range_usize(&mut self, lo: usize, hi_inclusive: usize) -> usize {
        self.range_u64(lo as u64, hi_inclusive as u64) as usize
    }
}

fn tenant_scopes() -> [TenantCacheScope; 3] {
    [
        TenantCacheScope::from_label("tenant-alpha"),
        TenantCacheScope::from_label("tenant-beta"),
        TenantCacheScope::from_label("tenant-gamma"),
    ]
}

impl WorkloadTrace {
    /// Generates one of the four canonical deterministic workloads (`W1`–`W4`).
    pub fn generate(workload_id: WorkloadId, seed: u64) -> Self {
        match workload_id {
            WorkloadId::W1_MultiUserChat => Self::w1_multi_user_chat(seed),
            WorkloadId::W2_CodingAgents => Self::w2_coding_agents(seed),
            WorkloadId::W3_MemoryPressure => Self::w3_memory_pressure(seed),
            WorkloadId::W4_Adversarial => Self::w4_adversarial(seed),
        }
    }

    /// `W1_MultiUserChat`: 16 conversations with `8K–128K` contexts and intermittent inactivity.
    pub fn w1_multi_user_chat(seed: u64) -> Self {
        let mut rng = DeterministicRng::new(seed ^ 0x1111_2222);
        let scopes = tenant_scopes();
        let mut requests = Vec::new();
        let mut hints = Vec::new();
        let mut req_id = 0usize;
        let mut hint_id = 0usize;

        for conv in 0..16usize {
            let tenant_idx = conv % 3;
            let scope = scopes[tenant_idx];
            let prefix_seed = 0x10_0000 + conv as u64;
            let mut t_ms = (conv as u64) * 6_000 + rng.range_u64(0, 400);
            let mut ctx_tokens = rng.range_usize(24, 64) * 1024;
            let turns = 6usize;

            for turn in 0..turns {
                let delta = rng.range_usize(192, 384);
                let prefix_tokens = ctx_tokens;
                ctx_tokens = (ctx_tokens + delta).min(128 * 1024);

                requests.push(SimRequest {
                    req_id,
                    session_id: conv,
                    tenant_index: tenant_idx,
                    scope,
                    arrival_ns: t_ms * 1_000_000,
                    kind: if turn == 0 {
                        RequestKind::InteractiveChat
                    } else {
                        RequestKind::MultiTurnResume
                    },
                    prefix_seed,
                    prefix_tokens,
                    new_tokens: delta,
                    branch_id: 0,
                    pre_parked_on_nvme: turn == 0,
                    ttft_slo_ms: if turn == 0 { 1_000.0 } else { 500.0 },
                    cancel_after_ms: None,
                    expected_sharers: 1,
                    multi_turn_active: turn + 1 < turns,
                });
                req_id += 1;

                if turn + 1 < turns {
                    let base_pause = 6_000 + (conv as u64 % 4) * 2_000;
                    let jitter = rng.range_u64(0, 1_200);
                    let pause_ms = base_pause + jitter;
                    let emit_ms = t_ms + 30;
                    hints.push(AgentRuntimeHint {
                        hint_id,
                        emit_ns: emit_ms * 1_000_000,
                        session_id: conv,
                        scope,
                        prefix_seed,
                        prefix_tokens: ctx_tokens,
                        event: AgentHintEvent::ToolWait,
                        expected_resume_ms: pause_ms as f64,
                        retain_prefix: true,
                        branch_count: 1,
                    });
                    hint_id += 1;
                    t_ms += pause_ms;
                }
            }
        }

        finalize_trace(WorkloadId::W1_MultiUserChat, seed, requests, hints)
    }

    /// `W2_CodingAgents`: 12 coding sessions with `64K–100K` shared repository prefixes,
    /// tool-call pauses, 4-way subagent forks (`fork_len % 128 != 0`), and tenant isolation probes.
    pub fn w2_coding_agents(seed: u64) -> Self {
        let mut rng = DeterministicRng::new(seed ^ 0x3333_4444);
        let scopes = tenant_scopes();
        let shared_group = TenantCacheScope::from_label("shared-engineering-group");
        let mut requests = Vec::new();
        let mut hints = Vec::new();
        let mut req_id = 0usize;
        let mut hint_id = 0usize;

        // 12 concurrent multi-turn coding sessions (`32K–80K` growing contexts with tool-call pauses).
        for sess in 0..12usize {
            let tenant_idx = sess % 3;
            let scope = scopes[tenant_idx];
            let prefix_seed = 0x20_0000 + sess as u64;
            let mut t_ms = (sess as u64) * 6_000 + rng.range_u64(0, 400);
            let base_ctx = (32 + (sess % 4) * 16) * 1024;
            let turns = 4usize;
            let mut cur_ctx = base_ctx;

            for idx in 0..turns {
                let new_tokens = rng.range_usize(192, 384);
                let prefix_tokens = cur_ctx;
                cur_ctx += new_tokens;
                requests.push(SimRequest {
                    req_id,
                    session_id: sess,
                    tenant_index: tenant_idx,
                    scope,
                    arrival_ns: t_ms * 1_000_000,
                    kind: if idx == 0 {
                        RequestKind::InteractiveChat
                    } else {
                        RequestKind::MultiTurnResume
                    },
                    prefix_seed,
                    prefix_tokens,
                    new_tokens,
                    branch_id: 0,
                    pre_parked_on_nvme: idx == 0,
                    ttft_slo_ms: if idx == 0 { 1_500.0 } else { 500.0 },
                    cancel_after_ms: None,
                    expected_sharers: 1,
                    multi_turn_active: idx + 1 < turns,
                });
                req_id += 1;

                if idx + 1 < turns {
                    let pause_ms = rng.range_u64(6_000, 13_000);
                    hints.push(AgentRuntimeHint {
                        hint_id,
                        emit_ns: (t_ms + 40) * 1_000_000,
                        session_id: sess,
                        scope,
                        prefix_seed,
                        prefix_tokens: cur_ctx,
                        event: AgentHintEvent::ToolWait,
                        expected_resume_ms: pause_ms as f64,
                        retain_prefix: true,
                        branch_count: 1,
                    });
                    hint_id += 1;
                    t_ms += pause_ms;
                }
            }
        }

        // 8 bursts of 4-way subagent forks from `64K–100K` shared repo prefixes
        // with non-block-aligned fork length (`fork_len % 128 != 0`, e.g., +64 tokens).
        for burst in 0..8usize {
            let tenant_idx = burst % 3;
            let scope = scopes[tenant_idx];
            let sess = 100 + burst;
            let prefix_seed = 0x30_0000 + burst as u64;
            let trunk_ms = 24_000 + (burst as u64) * 12_000;
            let fork_len = (64 + (burst % 3) * 18) * 1024 + 64; // % 128 == 64

            requests.push(SimRequest {
                req_id,
                session_id: sess,
                tenant_index: tenant_idx,
                scope,
                arrival_ns: trunk_ms * 1_000_000,
                kind: RequestKind::InteractiveChat,
                prefix_seed,
                prefix_tokens: fork_len - 512,
                new_tokens: 512,
                branch_id: 0,
                pre_parked_on_nvme: true,
                ttft_slo_ms: 1_500.0,
                cancel_after_ms: None,
                expected_sharers: 4,
                multi_turn_active: true,
            });
            req_id += 1;

            let fork_delay_ms = rng.range_u64(1_800, 3_200);
            hints.push(AgentRuntimeHint {
                hint_id,
                emit_ns: (trunk_ms + 30) * 1_000_000,
                session_id: sess,
                scope,
                prefix_seed,
                prefix_tokens: fork_len,
                event: AgentHintEvent::SubagentFork,
                expected_resume_ms: fork_delay_ms as f64,
                retain_prefix: true,
                branch_count: 4,
            });
            hint_id += 1;

            for branch in 1..=4usize {
                let branch_cont = rng.range_usize(192, 384);
                requests.push(SimRequest {
                    req_id,
                    session_id: sess,
                    tenant_index: tenant_idx,
                    scope,
                    arrival_ns: (trunk_ms + fork_delay_ms + (branch as u64) * 40) * 1_000_000,
                    kind: RequestKind::SubagentBranch,
                    prefix_seed,
                    prefix_tokens: fork_len,
                    new_tokens: branch_cont,
                    branch_id: branch,
                    pre_parked_on_nvme: false,
                    ttft_slo_ms: 500.0,
                    cancel_after_ms: None,
                    expected_sharers: 4,
                    multi_turn_active: false,
                });
                req_id += 1;
            }
        }

        // Cross-tenant and explicit same-group prefix isolation probes (identical `prefix_seed`).
        let probe_seed = 0x40_0001;
        let probe_len = 4096;
        for (i, scope) in [scopes[0], scopes[1], shared_group, shared_group]
            .into_iter()
            .enumerate()
        {
            requests.push(SimRequest {
                req_id,
                session_id: 200 + i,
                tenant_index: i % 3,
                scope,
                arrival_ns: (135_000 + (i as u64) * 2_500) * 1_000_000,
                kind: RequestKind::TenantIsolationProbe,
                prefix_seed: probe_seed,
                prefix_tokens: if i == 0 || i == 2 { 0 } else { probe_len },
                new_tokens: if i == 0 || i == 2 { probe_len } else { 256 },
                branch_id: 0,
                pre_parked_on_nvme: false,
                ttft_slo_ms: 1_500.0,
                cancel_after_ms: None,
                expected_sharers: 1,
                multi_turn_active: false,
            });
            req_id += 1;
        }

        finalize_trace(WorkloadId::W2_CodingAgents, seed, requests, hints)
    }

    /// `W3_MemoryPressure`: `32K–256K` sessions whose combined KV substantially exceeds
    /// GPU VRAM and host RAM, stressing `RAM -> NVMe` spill and overload admission shedding.
    pub fn w3_memory_pressure(seed: u64) -> Self {
        let mut rng = DeterministicRng::new(seed ^ 0x5555_6666);
        let scopes = tenant_scopes();
        let mut requests = Vec::new();
        let mut hints = Vec::new();
        let mut req_id = 0usize;
        let mut hint_id = 0usize;

        // 12 cold long-context requests (`128K–256K`) parked on NVMe arriving alongside
        // 24 hot interactive `32K` turns and 18 heavy `32K–64K` multi-turn sessions (`rho ~ 0.85-1.05`).
        for cold in 0..12usize {
            let tenant_idx = cold % 3;
            let scope = scopes[tenant_idx];
            let ctx = rng.range_usize(128, 256) * 1024;
            let arr_ms = 2_000 + (cold as u64) * 6_500;
            requests.push(SimRequest {
                req_id,
                session_id: 300 + cold,
                tenant_index: tenant_idx,
                scope,
                arrival_ns: arr_ms * 1_000_000,
                kind: RequestKind::ColdLongContext,
                prefix_seed: 0x50_0000 + cold as u64,
                prefix_tokens: ctx,
                new_tokens: 256,
                branch_id: 0,
                pre_parked_on_nvme: true,
                ttft_slo_ms: 2_200.0,
                cancel_after_ms: None,
                expected_sharers: 1,
                multi_turn_active: false,
            });
            req_id += 1;
        }

        for sess in 0..18usize {
            let tenant_idx = sess % 3;
            let scope = scopes[tenant_idx];
            let prefix_seed = 0x60_0000 + sess as u64;
            let mut t_ms = 500 + (sess as u64) * 4_200 + rng.range_u64(0, 300);
            let base_ctx = rng.range_usize(32, 64) * 1024;
            let mut cur_ctx = base_ctx;
            for turn in 0..3usize {
                let new_tokens = rng.range_usize(256, 384);
                let prefix_tokens = cur_ctx;
                cur_ctx += new_tokens;
                requests.push(SimRequest {
                    req_id,
                    session_id: 400 + sess,
                    tenant_index: tenant_idx,
                    scope,
                    arrival_ns: t_ms * 1_000_000,
                    kind: if turn == 0 {
                        RequestKind::InteractiveChat
                    } else {
                        RequestKind::MultiTurnResume
                    },
                    prefix_seed,
                    prefix_tokens,
                    new_tokens,
                    branch_id: 0,
                    pre_parked_on_nvme: turn == 0,
                    ttft_slo_ms: if turn == 0 { 1_500.0 } else { 500.0 },
                    cancel_after_ms: None,
                    expected_sharers: 1,
                    multi_turn_active: turn + 1 < 3,
                });
                req_id += 1;

                if turn + 1 < 3 {
                    let pause_ms = rng.range_u64(4_500, 8_500);
                    hints.push(AgentRuntimeHint {
                        hint_id,
                        emit_ns: (t_ms + 25) * 1_000_000,
                        session_id: 400 + sess,
                        scope,
                        prefix_seed,
                        prefix_tokens: cur_ctx,
                        event: AgentHintEvent::ToolWait,
                        expected_resume_ms: pause_ms as f64,
                        retain_prefix: true,
                        branch_count: 1,
                    });
                    hint_id += 1;
                    t_ms += pause_ms;
                }
            }
        }

        // Interactive burst of 24 `32K` turns competing with cold NVMe restores.
        for hot in 0..24usize {
            let hot_sess = hot % 6;
            let tenant_idx = hot_sess % 3;
            let scope = scopes[tenant_idx];
            let arr_ms = 3_000 + (hot as u64) * 3_200;
            requests.push(SimRequest {
                req_id,
                session_id: 500 + hot_sess,
                tenant_index: tenant_idx,
                scope,
                arrival_ns: arr_ms * 1_000_000,
                kind: RequestKind::InteractiveChat,
                prefix_seed: 0x70_0000 + hot_sess as u64,
                prefix_tokens: 32 * 1024,
                new_tokens: 256,
                branch_id: 0,
                pre_parked_on_nvme: hot < 6,
                ttft_slo_ms: 500.0,
                cancel_after_ms: None,
                expected_sharers: 1,
                multi_turn_active: true,
            });
            req_id += 1;
        }

        finalize_trace(WorkloadId::W3_MemoryPressure, seed, requests, hints)
    }

    /// `W4_Adversarial`: inaccurate `expected_resume_ms` / false-positive hints, thundering-herd
    /// simultaneous resumes, mid-queue/mid-transfer cancellations, and cold-session starvation stress.
    pub fn w4_adversarial(seed: u64) -> Self {
        let mut rng = DeterministicRng::new(seed ^ 0x7777_8888);
        let scopes = tenant_scopes();
        let mut requests = Vec::new();
        let mut hints = Vec::new();
        let mut req_id = 0usize;

        // 16 sessions establish 16K–32K prefixes cleanly, then pause with inaccurate/false hints,
        // followed by a thundering-herd simultaneous resume around t = 160,000 ms.
        for (hint_id, sess) in (0..16usize).enumerate() {
            let tenant_idx = sess % 3;
            let scope = scopes[tenant_idx];
            let prefix_seed = 0x80_0000 + sess as u64;
            let init_ctx = rng.range_usize(16, 32) * 1024;
            let init_ms = (sess as u64) * 8_500;

            requests.push(SimRequest {
                req_id,
                session_id: 600 + sess,
                tenant_index: tenant_idx,
                scope,
                arrival_ns: init_ms * 1_000_000,
                kind: RequestKind::InteractiveChat,
                prefix_seed,
                prefix_tokens: 0,
                new_tokens: init_ctx,
                branch_id: 0,
                pre_parked_on_nvme: false,
                ttft_slo_ms: 10_000.0,
                cancel_after_ms: None,
                expected_sharers: 1,
                multi_turn_active: true,
            });
            req_id += 1;

            let is_false_positive = sess % 4 == 0;
            let wrong_expected_ms = if sess % 2 == 0 { 450.0 } else { 6500.0 };
            hints.push(AgentRuntimeHint {
                hint_id,
                emit_ns: (init_ms + 60) * 1_000_000,
                session_id: 600 + sess,
                scope,
                prefix_seed,
                prefix_tokens: init_ctx,
                event: AgentHintEvent::ToolWait,
                expected_resume_ms: wrong_expected_ms,
                retain_prefix: true,
                branch_count: 1,
            });

            if !is_false_positive {
                let herd_ms = 160_000 + rng.range_u64(0, 120);
                let cancel_after_ms = if sess % 5 == 1 {
                    Some(rng.range_u64(15, 45) as f64)
                } else {
                    None
                };
                requests.push(SimRequest {
                    req_id,
                    session_id: 600 + sess,
                    tenant_index: tenant_idx,
                    scope,
                    arrival_ns: herd_ms * 1_000_000,
                    kind: RequestKind::MultiTurnResume,
                    prefix_seed,
                    prefix_tokens: init_ctx,
                    new_tokens: 256,
                    branch_id: 0,
                    pre_parked_on_nvme: false,
                    ttft_slo_ms: 500.0,
                    cancel_after_ms,
                    expected_sharers: 1,
                    multi_turn_active: false,
                });
                req_id += 1;
            }
        }

        // Cold NVMe 192K–256K sessions spaced 3.5 s apart competing with fast 24K hot turns
        // (`new_tokens = 256`) to stress bounded cold-session starvation (`cold_session_wait_p99_ms`).
        for cold in 0..8usize {
            let tenant_idx = cold % 3;
            let scope = scopes[tenant_idx];
            let cold_ms = 180_000 + (cold as u64) * 3_500;
            requests.push(SimRequest {
                req_id,
                session_id: 700 + cold,
                tenant_index: tenant_idx,
                scope,
                arrival_ns: cold_ms * 1_000_000,
                kind: RequestKind::ColdLongContext,
                prefix_seed: 0x90_0000 + cold as u64,
                prefix_tokens: rng.range_usize(192, 256) * 1024,
                new_tokens: 256,
                branch_id: 0,
                pre_parked_on_nvme: true,
                ttft_slo_ms: 2_500.0,
                cancel_after_ms: None,
                expected_sharers: 1,
                multi_turn_active: false,
            });
            req_id += 1;
        }

        for hot in 0..32usize {
            let hot_sess = hot % 8;
            let tenant_idx = hot_sess % 3;
            let scope = scopes[tenant_idx];
            let hot_ms = 180_050 + (hot as u64) * 850;
            let cancel_after_ms = if hot % 8 == 3 { Some(20.0) } else { None };
            requests.push(SimRequest {
                req_id,
                session_id: 800 + hot_sess,
                tenant_index: tenant_idx,
                scope,
                arrival_ns: hot_ms * 1_000_000,
                kind: RequestKind::InteractiveChat,
                prefix_seed: 0xA0_0000 + hot_sess as u64,
                prefix_tokens: 24 * 1024,
                new_tokens: 256,
                branch_id: 0,
                pre_parked_on_nvme: hot < 8,
                ttft_slo_ms: 500.0,
                cancel_after_ms,
                expected_sharers: 1,
                multi_turn_active: true,
            });
            req_id += 1;
        }

        finalize_trace(WorkloadId::W4_Adversarial, seed, requests, hints)
    }
}

fn finalize_trace(
    workload_id: WorkloadId,
    seed: u64,
    mut requests: Vec<SimRequest>,
    mut hints: Vec<AgentRuntimeHint>,
) -> WorkloadTrace {
    requests.sort_by_key(|r| (r.arrival_ns, r.req_id));
    for (idx, r) in requests.iter_mut().enumerate() {
        r.req_id = idx;
    }
    hints.sort_by_key(|h| (h.emit_ns, h.hint_id));
    for (idx, h) in hints.iter_mut().enumerate() {
        h.hint_id = idx;
    }
    WorkloadTrace {
        workload_id,
        seed,
        requests,
        hints,
    }
}

/// Complete aggregate metrics produced by one simulation run.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SimulationMetrics {
    pub policy_name: String,
    pub hardware_name: String,
    pub workload_name: String,
    pub total_requests: usize,
    pub completed_requests: usize,
    pub rejected_requests: usize,
    pub cancelled_requests: usize,
    pub ttft_p50_ms: f64,
    pub ttft_p95_ms: f64,
    pub ttft_p99_ms: f64,
    pub mean_ttft_ms: f64,
    pub resume_stall_p50_ms: f64,
    pub resume_stall_p95_ms: f64,
    pub resume_stall_p99_ms: f64,
    pub slo_goodput_rps: f64,
    pub ttft_slo_miss_rate_pct: f64,
    pub max_queue_wait_ms: f64,
    pub cold_session_wait_p99_ms: f64,
    pub recall_fault_rate_pct: f64,
    pub gpu_hit_rate_pct: f64,
    pub peer_hit_rate_pct: f64,
    pub ram_hit_rate_pct: f64,
    pub nvme_hit_rate_pct: f64,
    pub recompute_tokens: u64,
    pub recurrent_replay_ms: f64,
    pub pcie_bytes_transferred: u64,
    pub nvme_bytes_transferred: u64,
    pub nvme_bytes_read: u64,
    pub nvme_io_ops: u64,
    pub peer_p2p_bytes_transferred: u64,
    pub prefetch_hit_rate_pct: f64,
    pub wasted_prefetch_bytes: u64,
    pub peak_gpu_bytes: u64,
    pub peak_ram_bytes: u64,
    pub peak_gpu_mib: f64,
    pub peak_ram_mib: f64,
    pub cross_tenant_hits: u64,
    pub total_tokens_served: u64,
    pub total_joules: f64,
    pub joules_per_token: f64,
    pub tokens_per_joule: f64,
    pub active_compute_joules: f64,
    pub recompute_joules: f64,
    pub gpu_stall_joules: f64,
    pub dma_transfer_joules: f64,
    pub wasted_prefetch_joules: f64,
    pub peer_device_idle_joules: f64,
}

/// Checkpoint cadence in blocks (`16` blocks = `2,048` tokens between recurrent GDN anchors).
const GDN_CHECKPOINT_STRIDE_BLOCKS: usize = 16;

#[derive(Clone, Debug)]
struct BlockMeta {
    scope: TenantCacheScope,
    prefix_seed: u64,
    block_idx: usize,
    is_gdn_anchor: bool,
    next_ckpt_block: usize,
    bytes: u64,
    tier: StorageTier,
    clean_in_peer: bool,
    clean_in_ram: bool,
    clean_in_nvme: bool,
    last_access_ns: u64,
    active_pins: usize,
    known_sharers: usize,
    multi_turn_active: bool,
    superseded: bool,
    hint_retained_until_ns: u64,
    pending_deadline_ns: Option<u64>,
    prefetched_tag: Option<PrefetchTag>,
}

#[derive(Clone, Copy, Debug)]
struct PrefetchTag {
    bytes: u64,
    accounted: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum SimEventKind {
    RequestArrival(usize),
    HintEmit(usize),
    HintPrefetchTrigger(usize),
    CausalPrefetchTrigger { session_id: usize, epoch: u64 },
    GpuStepComplete(usize),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct SimEvent {
    time_ns: u64,
    seq: u64,
    kind: SimEventKind,
}

#[derive(Clone, Debug)]
struct RequestExecResult {
    req_id: usize,
    completion_ns: u64,
    ttft_ms: f64,
    resume_stall_ms: Option<f64>,
    queue_wait_ms: f64,
    cold_wait_ms: Option<f64>,
    met_slo: bool,
}

/// Causal per-session pause-duration history tracker.
#[derive(Default)]
struct SessionPauseHistory {
    last_done_ns_by_session: HashMap<usize, u64>,
    observed_pauses_ns_by_session: HashMap<usize, VecDeque<u64>>,
    global_observed_pauses_ns: VecDeque<u64>,
    session_gen: HashMap<usize, u64>,
    last_prefix_by_session: HashMap<usize, (TenantCacheScope, u64, usize)>,
}

impl SessionPauseHistory {
    fn record_arrival(&mut self, session_id: usize, now_ns: u64) {
        if let Some(done_ns) = self.last_done_ns_by_session.remove(&session_id)
            && now_ns > done_ns
        {
            let pause_ns = now_ns - done_ns;
            let hist = self
                .observed_pauses_ns_by_session
                .entry(session_id)
                .or_default();
            if hist.len() >= 8 {
                hist.pop_front();
            }
            hist.push_back(pause_ns);
            if self.global_observed_pauses_ns.len() >= 32 {
                self.global_observed_pauses_ns.pop_front();
            }
            self.global_observed_pauses_ns.push_back(pause_ns);
        }
        let epoch = self.session_gen.entry(session_id).or_insert(0);
        *epoch += 1;
    }

    fn record_completion(
        &mut self,
        session_id: usize,
        scope: TenantCacheScope,
        prefix_seed: u64,
        total_blocks: usize,
        now_ns: u64,
    ) -> u64 {
        self.last_done_ns_by_session.insert(session_id, now_ns);
        self.last_prefix_by_session
            .insert(session_id, (scope, prefix_seed, total_blocks));
        let epoch = self.session_gen.entry(session_id).or_insert(0);
        *epoch += 1;
        *epoch
    }

    /// Returns a strictly causal lower-quartile/median pause prediction in ns, if enough
    /// history exists for this session or globally.
    fn predict_pause_ns(&self, session_id: usize) -> Option<u64> {
        let samples = self
            .observed_pauses_ns_by_session
            .get(&session_id)
            .filter(|v| !v.is_empty())
            .or_else(|| {
                (!self.global_observed_pauses_ns.is_empty())
                    .then_some(&self.global_observed_pauses_ns)
            })?;
        let mut sorted: Vec<u64> = samples.iter().copied().collect();
        sorted.sort_unstable();
        // 40th percentile conservative trigger avoids firing too late while bounding false leads.
        Some(sorted[(sorted.len() * 2) / 5])
    }
}

/// Core discrete-event Honeycomb simulator state.
struct Simulator<'a> {
    hw: &'a HardwareProfile,
    policy: &'a HoneycombPolicy,
    trace: &'a WorkloadTrace,

    now_ns: u64,
    event_seq: u64,
    events: BinaryHeap<Reverse<SimEvent>>,

    // Tier resident maps and byte accounting.
    blocks: HashMap<BlockKey, BlockMeta>,
    gpu_blocks: HashSet<BlockKey>,
    peer_blocks: HashSet<BlockKey>,
    ram_blocks: HashSet<BlockKey>,
    nvme_blocks: HashSet<BlockKey>,
    /// Fast surviving checkpoint index per `(scope, prefix_seed)` in GPU / Peer / RAM.
    surviving_ckpts: HashMap<(TenantCacheScope, u64), BTreeSet<usize>>,
    /// Tracks content digests ever stored across any tenant to prove `cross_tenant_hits == 0`.
    content_owner_scope: HashMap<[u8; 32], HashSet<TenantCacheScope>>,

    gpu_used_bytes: u64,
    peer_used_bytes: u64,
    ram_used_bytes: u64,
    nvme_used_bytes: u64,
    peak_gpu_bytes: u64,
    peak_ram_bytes: u64,
    gdsf_watermark: [f64; 4],

    // Shared link & compute resource clocks.
    gpu_compute_busy_until_ns: u64,
    pcie_busy_until_ns: u64,
    peer_p2p_busy_until_ns: u64,
    nvme_busy_until_ns: u64,
    staging_slot_free_at_ns: Vec<u64>,

    // Active execution & queue state.
    running_req_id: Option<usize>,
    running_pinned_keys: Vec<BlockKey>,
    ready_queue: VecDeque<usize>,
    cancelled_req_ids: HashSet<usize>,
    pause_history: SessionPauseHistory,
    active_hint_for_session: HashMap<usize, AgentRuntimeHint>,
    /// Causal EWMA of hint/causal prefetch hit precision for the energy break-even gate.
    hint_precision_ewma: f64,
    causal_precision_ewma: f64,

    // Accumulated counters & energy accounting.
    results: Vec<RequestExecResult>,
    rejected_requests: usize,
    cancelled_requests: usize,
    total_prefix_blocks_requested: u64,
    recall_fault_blocks: u64,
    gpu_hits: u64,
    peer_hits: u64,
    ram_hits: u64,
    nvme_hits: u64,
    recompute_tokens: u64,
    recurrent_replay_ms: f64,
    pcie_bytes_transferred: u64,
    nvme_bytes_transferred: u64,
    nvme_bytes_read: u64,
    nvme_io_ops: u64,
    peer_p2p_bytes_transferred: u64,
    prefetch_hits: u64,
    prefetch_attempts: u64,
    wasted_prefetch_bytes: u64,
    cross_tenant_hits: u64,
    total_tokens_served: u64,
    active_compute_joules: f64,
    recompute_joules: f64,
    gpu_stall_joules: f64,
    wasted_prefetch_joules: f64,
}

/// Public entry point: runs one simulation for (`hw`, `policy`, `trace`).
pub fn run_simulation(
    hw: &HardwareProfile,
    policy: &HoneycombPolicy,
    trace: &WorkloadTrace,
) -> Result<SimulationMetrics, EngError> {
    hw.validate()?;
    let mut sim = Simulator::new(hw, policy, trace);
    sim.seed_pre_parked_nvme();
    sim.run();
    Ok(sim.finish_metrics())
}

/// Per-request execution observation exposed for strict causality and trace verification.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RequestObservation {
    pub req_id: usize,
    pub completion_ns: u64,
    pub ttft_ms: f64,
    pub queue_wait_ms: f64,
    pub resume_stall_ms: Option<f64>,
    pub met_slo: bool,
}

/// Runs a simulation and returns both aggregate metrics and ordered per-request observations.
pub fn run_simulation_with_observations(
    hw: &HardwareProfile,
    policy: &HoneycombPolicy,
    trace: &WorkloadTrace,
) -> Result<(SimulationMetrics, Vec<RequestObservation>), EngError> {
    hw.validate()?;
    let mut sim = Simulator::new(hw, policy, trace);
    sim.seed_pre_parked_nvme();
    sim.run();
    let metrics = sim.finish_metrics();
    let obs = sim
        .results
        .iter()
        .map(|r| RequestObservation {
            req_id: r.req_id,
            completion_ns: r.completion_ns,
            ttft_ms: r.ttft_ms,
            queue_wait_ms: r.queue_wait_ms,
            resume_stall_ms: r.resume_stall_ms,
            met_slo: r.met_slo,
        })
        .collect();
    Ok((metrics, obs))
}

/// Result row for one (`hardware`, `workload`, `arm`) evaluation in the ablation suite.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AblationEntry {
    pub hardware: String,
    pub workload: WorkloadId,
    pub arm: PolicyArm,
    pub metrics: SimulationMetrics,
}

/// Complete ablation report across both calibrated hardware presets, all 4 workloads, and all 6 arms.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AblationSuiteReport {
    pub schema_version: u32,
    pub seed: u64,
    pub hardware_profiles: Vec<HardwareProfile>,
    pub entries: Vec<AblationEntry>,
}

/// Runs the full 6-arm x 4-workload x 2-hardware ablation suite deterministically.
pub fn run_full_ablation_suite(seed: u64) -> Result<AblationSuiteReport, EngError> {
    let profiles = vec![
        HardwareProfile::single_gpu_3090(),
        HardwareProfile::dual_gpu_3080_3060_p2p(),
    ];
    let policies = HoneycombPolicy::ablation_suite();
    let traces: Vec<WorkloadTrace> = WorkloadId::ALL
        .iter()
        .map(|&wid| WorkloadTrace::generate(wid, seed))
        .collect();

    let mut entries = Vec::with_capacity(profiles.len() * traces.len() * policies.len());
    for hw in &profiles {
        for trace in &traces {
            for policy in &policies {
                let arm = policy.arm.ok_or_else(|| {
                    EngError::BadRequest("ablation suite policy missing arm tag".into())
                })?;
                let metrics = run_simulation(hw, policy, trace)?;
                entries.push(AblationEntry {
                    hardware: hw.name.clone(),
                    workload: trace.workload_id,
                    arm,
                    metrics,
                });
            }
        }
    }

    Ok(AblationSuiteReport {
        schema_version: 1,
        seed,
        hardware_profiles: profiles,
        entries,
    })
}

impl AblationSuiteReport {
    /// Formats the suite report into readable Markdown summary tables.
    pub fn to_markdown(&self) -> String {
        let mut out = String::new();
        writeln!(out, "# Honeycomb Residency & Scheduling Policy Ablation").ok();
        writeln!(out).ok();
        writeln!(out, "Deterministic seed: `{}`", self.seed).ok();
        writeln!(out).ok();

        for hw in &self.hardware_profiles {
            writeln!(
                out,
                "## Hardware: `{}` (Primary {} MiB, Peer {} MiB, RAM {} MiB, NVMe {} MiB)",
                hw.name,
                hw.primary_pool_bytes / MIB,
                hw.peer_pool_bytes / MIB,
                hw.ram_pool_bytes / MIB,
                hw.nvme_pool_bytes / MIB
            )
            .ok();
            writeln!(out).ok();

            for &wid in &WorkloadId::ALL {
                writeln!(out, "### Workload: `{}`", wid.as_str()).ok();
                writeln!(out).ok();
                writeln!(
                    out,
                    "| Policy Arm | TTFT P50 (ms) | TTFT P95 (ms) | TTFT P99 (ms) | Goodput (req/s) | Rej / Canc | Recall Fault (%) | Wasted Prefetch (MiB) | PCIe (GiB) | NVMe (GiB) | Peer P2P (GiB) | Peak GPU / RAM (MiB) | Cold Wait P99 (ms) | GDN Replay (ms) | Total (J) | J/tok | tok/J | Stall+Recomp (J) | Cross-Tenant |"
                )
                .ok();
                writeln!(
                    out,
                    "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
                )
                .ok();

                for entry in self
                    .entries
                    .iter()
                    .filter(|e| e.hardware == hw.name && e.workload == wid)
                {
                    let m = &entry.metrics;
                    writeln!(
                        out,
                        "| `{}` | {:.2} | {:.2} | {:.2} | {:.2} | {} / {} | {:.2} | {:.2} | {:.2} | {:.2} | {:.2} | {:.1} / {:.1} | {:.2} | {:.1} | {:.0} | {:.4} | {:.2} | {:.0} | {} |",
                        entry.arm.as_str(),
                        m.ttft_p50_ms,
                        m.ttft_p95_ms,
                        m.ttft_p99_ms,
                        m.slo_goodput_rps,
                        m.rejected_requests,
                        m.cancelled_requests,
                        m.recall_fault_rate_pct,
                        m.wasted_prefetch_bytes as f64 / MIB as f64,
                        m.pcie_bytes_transferred as f64 / (1024.0 * MIB as f64),
                        m.nvme_bytes_transferred as f64 / (1024.0 * MIB as f64),
                        m.peer_p2p_bytes_transferred as f64 / (1024.0 * MIB as f64),
                        m.peak_gpu_mib,
                        m.peak_ram_mib,
                        m.cold_session_wait_p99_ms,
                        m.recurrent_replay_ms,
                        m.total_joules,
                        m.joules_per_token,
                        m.tokens_per_joule,
                        m.gpu_stall_joules + m.recompute_joules,
                        m.cross_tenant_hits,
                    )
                    .ok();
                }
                writeln!(out).ok();
            }
        }
        out
    }

    /// Writes `honeycomb_policy_ablation.json` and `honeycomb_policy_ablation.md` to `dir`.
    pub fn write_to_dir(&self, dir: &Path) -> Result<(), EngError> {
        std::fs::create_dir_all(dir).map_err(|e| EngError::Backend {
            operation: "create_report_dir",
            message: e.to_string(),
        })?;
        let json_path = dir.join("honeycomb_policy_ablation.json");
        let md_path = dir.join("honeycomb_policy_ablation.md");

        let json = serde_json::to_string_pretty(self).map_err(|e| EngError::Backend {
            operation: "serialize_ablation_json",
            message: e.to_string(),
        })?;
        std::fs::write(&json_path, json).map_err(|e| EngError::Backend {
            operation: "write_ablation_json",
            message: e.to_string(),
        })?;
        std::fs::write(&md_path, self.to_markdown()).map_err(|e| EngError::Backend {
            operation: "write_ablation_md",
            message: e.to_string(),
        })?;
        Ok(())
    }
}

impl<'a> Simulator<'a> {
    fn new(hw: &'a HardwareProfile, policy: &'a HoneycombPolicy, trace: &'a WorkloadTrace) -> Self {
        let mut events = BinaryHeap::new();
        let mut seq = 0u64;
        for req in &trace.requests {
            events.push(Reverse(SimEvent {
                time_ns: req.arrival_ns,
                seq,
                kind: SimEventKind::RequestArrival(req.req_id),
            }));
            seq += 1;
        }
        for hint in &trace.hints {
            events.push(Reverse(SimEvent {
                time_ns: hint.emit_ns,
                seq,
                kind: SimEventKind::HintEmit(hint.hint_id),
            }));
            seq += 1;
        }

        Self {
            hw,
            policy,
            trace,
            now_ns: 0,
            event_seq: seq,
            events,
            blocks: HashMap::new(),
            gpu_blocks: HashSet::new(),
            peer_blocks: HashSet::new(),
            ram_blocks: HashSet::new(),
            nvme_blocks: HashSet::new(),
            surviving_ckpts: HashMap::new(),
            content_owner_scope: HashMap::new(),
            gpu_used_bytes: 0,
            peer_used_bytes: 0,
            ram_used_bytes: 0,
            nvme_used_bytes: 0,
            peak_gpu_bytes: 0,
            peak_ram_bytes: 0,
            gdsf_watermark: [0.0; 4],
            gpu_compute_busy_until_ns: 0,
            pcie_busy_until_ns: 0,
            peer_p2p_busy_until_ns: 0,
            nvme_busy_until_ns: 0,
            staging_slot_free_at_ns: vec![0; hw.staging_slots],
            running_req_id: None,
            running_pinned_keys: Vec::new(),
            ready_queue: VecDeque::new(),
            cancelled_req_ids: HashSet::new(),
            pause_history: SessionPauseHistory::default(),
            active_hint_for_session: HashMap::new(),
            hint_precision_ewma: 0.85,
            causal_precision_ewma: 0.80,
            results: Vec::new(),
            rejected_requests: 0,
            cancelled_requests: 0,
            total_prefix_blocks_requested: 0,
            recall_fault_blocks: 0,
            gpu_hits: 0,
            peer_hits: 0,
            ram_hits: 0,
            nvme_hits: 0,
            recompute_tokens: 0,
            recurrent_replay_ms: 0.0,
            pcie_bytes_transferred: 0,
            nvme_bytes_transferred: 0,
            nvme_bytes_read: 0,
            nvme_io_ops: 0,
            peer_p2p_bytes_transferred: 0,
            prefetch_hits: 0,
            prefetch_attempts: 0,
            wasted_prefetch_bytes: 0,
            cross_tenant_hits: 0,
            total_tokens_served: 0,
            active_compute_joules: 0.0,
            recompute_joules: 0.0,
            gpu_stall_joules: 0.0,
            wasted_prefetch_joules: 0.0,
        }
    }

    fn push_event(&mut self, time_ns: u64, kind: SimEventKind) {
        let seq = self.event_seq;
        self.event_seq += 1;
        self.events.push(Reverse(SimEvent { time_ns, seq, kind }));
    }

    fn effective_scope(&self, scope: TenantCacheScope) -> TenantCacheScope {
        if self.policy.tenant_isolation_enforced {
            scope
        } else {
            TenantCacheScope([0u8; 32])
        }
    }

    fn make_block_key(
        &self,
        scope: TenantCacheScope,
        prefix_seed: u64,
        block_idx: usize,
        branch_salt: u64,
    ) -> BlockKey {
        BlockKey::compute(
            self.effective_scope(scope),
            prefix_seed,
            block_idx,
            branch_salt,
        )
    }

    fn keys_for_range(
        &self,
        req: &SimRequest,
        start_block: usize,
        end_block_excl: usize,
        full_prefix_blocks: usize,
    ) -> Vec<(usize, BlockKey, bool, usize)> {
        let mut out = Vec::with_capacity(end_block_excl.saturating_sub(start_block));
        let last_block_idx = req.total_tokens().saturating_sub(1) / self.hw.block_tokens;
        let cow_enabled = self.policy.branch_sharing == BranchSharing::CopyOnWrite;

        for idx in start_block..end_block_excl {
            let branch_salt = if (!cow_enabled && req.branch_id > 0) || idx >= full_prefix_blocks {
                req.branch_id as u64
            } else {
                0
            };
            let key = self.make_block_key(req.scope, req.prefix_seed, idx, branch_salt);
            let is_fork_anchor = req.branch_id > 0 && cow_enabled && idx + 1 == full_prefix_blocks;
            let is_turn_anchor = idx == last_block_idx || (idx % GDN_CHECKPOINT_STRIDE_BLOCKS == 0);
            let is_gdn_anchor = is_fork_anchor || is_turn_anchor;
            let prev_ckpt = (idx / GDN_CHECKPOINT_STRIDE_BLOCKS) * GDN_CHECKPOINT_STRIDE_BLOCKS;
            let next_ckpt = prev_ckpt + GDN_CHECKPOINT_STRIDE_BLOCKS;
            out.push((idx, key, is_gdn_anchor, next_ckpt));
        }
        out
    }

    fn seed_pre_parked_nvme(&mut self) {
        if !self.policy.nvme_offload_enabled {
            return;
        }
        let mut seen = HashSet::new();
        for req in self.trace.requests.clone() {
            if !req.pre_parked_on_nvme || req.prefix_tokens == 0 {
                continue;
            }
            let full_prefix_blocks = req.prefix_tokens / self.hw.block_tokens;
            let descriptors = self.keys_for_range(&req, 0, full_prefix_blocks, full_prefix_blocks);
            for (idx, key, is_gdn_anchor, next_ckpt) in descriptors {
                if !seen.insert(key) {
                    continue;
                }
                let bytes = self
                    .hw
                    .resident_bytes(is_gdn_anchor, self.policy.kv_footprint_scale);
                if self.nvme_used_bytes + bytes > self.hw.nvme_pool_bytes {
                    self.evict_tier_for_bytes(StorageTier::LocalNvme, bytes);
                }
                let meta = BlockMeta {
                    scope: req.scope,
                    prefix_seed: req.prefix_seed,
                    block_idx: idx,
                    is_gdn_anchor,
                    next_ckpt_block: next_ckpt,
                    bytes,
                    tier: StorageTier::LocalNvme,
                    clean_in_peer: false,
                    clean_in_ram: false,
                    clean_in_nvme: true,
                    last_access_ns: 0,
                    active_pins: 0,
                    known_sharers: req.expected_sharers.max(1),
                    multi_turn_active: false,
                    superseded: false,
                    hint_retained_until_ns: 0,
                    pending_deadline_ns: None,
                    prefetched_tag: None,
                };
                self.blocks.insert(key, meta);
                self.insert_into_tier_accounting(key, StorageTier::LocalNvme, bytes);
            }
        }
    }

    fn record_surviving_ckpt(
        &mut self,
        scope: TenantCacheScope,
        prefix_seed: u64,
        block_idx: usize,
    ) {
        if block_idx.is_multiple_of(GDN_CHECKPOINT_STRIDE_BLOCKS) {
            self.surviving_ckpts
                .entry((scope, prefix_seed))
                .or_default()
                .insert(block_idx);
        }
    }

    fn remove_surviving_ckpt(&mut self, key: &BlockKey) {
        if let Some(m) = self.blocks.get(key)
            && m.block_idx.is_multiple_of(GDN_CHECKPOINT_STRIDE_BLOCKS)
            && let Some(set) = self.surviving_ckpts.get_mut(&(m.scope, m.prefix_seed))
        {
            set.remove(&m.block_idx);
        }
    }

    fn insert_into_tier_accounting(&mut self, key: BlockKey, tier: StorageTier, bytes: u64) {
        match tier {
            StorageTier::PrimaryGpu => {
                if self.gpu_blocks.insert(key) {
                    self.gpu_used_bytes += bytes;
                    self.peak_gpu_bytes = self.peak_gpu_bytes.max(self.gpu_used_bytes);
                    if let Some(m) = self
                        .blocks
                        .get(&key)
                        .map(|m| (m.scope, m.prefix_seed, m.block_idx))
                    {
                        self.record_surviving_ckpt(m.0, m.1, m.2);
                    }
                }
            }
            StorageTier::PeerGpu => {
                if self.peer_blocks.insert(key) {
                    self.peer_used_bytes += bytes;
                    if let Some(m) = self
                        .blocks
                        .get(&key)
                        .map(|m| (m.scope, m.prefix_seed, m.block_idx))
                    {
                        self.record_surviving_ckpt(m.0, m.1, m.2);
                    }
                }
            }
            StorageTier::HostRam => {
                if self.ram_blocks.insert(key) {
                    self.ram_used_bytes += bytes;
                    self.peak_ram_bytes = self.peak_ram_bytes.max(self.ram_used_bytes);
                    if let Some(m) = self
                        .blocks
                        .get(&key)
                        .map(|m| (m.scope, m.prefix_seed, m.block_idx))
                    {
                        self.record_surviving_ckpt(m.0, m.1, m.2);
                    }
                }
            }
            StorageTier::LocalNvme => {
                if self.nvme_blocks.insert(key) {
                    self.nvme_used_bytes += bytes;
                }
            }
            StorageTier::Dropped => {}
        }
    }

    fn remove_from_tier_accounting(&mut self, key: &BlockKey, tier: StorageTier, bytes: u64) {
        match tier {
            StorageTier::PrimaryGpu => {
                if self.gpu_blocks.remove(key) {
                    self.gpu_used_bytes = self.gpu_used_bytes.saturating_sub(bytes);
                    self.remove_surviving_ckpt(key);
                }
            }
            StorageTier::PeerGpu => {
                if self.peer_blocks.remove(key) {
                    self.peer_used_bytes = self.peer_used_bytes.saturating_sub(bytes);
                    self.remove_surviving_ckpt(key);
                }
            }
            StorageTier::HostRam => {
                if self.ram_blocks.remove(key) {
                    self.ram_used_bytes = self.ram_used_bytes.saturating_sub(bytes);
                    self.remove_surviving_ckpt(key);
                }
            }
            StorageTier::LocalNvme => {
                if self.nvme_blocks.remove(key) {
                    self.nvme_used_bytes = self.nvme_used_bytes.saturating_sub(bytes);
                }
            }
            StorageTier::Dropped => {}
        }
    }

    fn tier_used_bytes(&self, tier: StorageTier) -> u64 {
        match tier {
            StorageTier::PrimaryGpu => self.gpu_used_bytes,
            StorageTier::PeerGpu => self.peer_used_bytes,
            StorageTier::HostRam => self.ram_used_bytes,
            StorageTier::LocalNvme => self.nvme_used_bytes,
            StorageTier::Dropped => 0,
        }
    }

    fn tier_keys(&self, tier: StorageTier) -> Vec<BlockKey> {
        match tier {
            StorageTier::PrimaryGpu => self.gpu_blocks.iter().copied().collect(),
            StorageTier::PeerGpu => self.peer_blocks.iter().copied().collect(),
            StorageTier::HostRam => self.ram_blocks.iter().copied().collect(),
            StorageTier::LocalNvme => self.nvme_blocks.iter().copied().collect(),
            StorageTier::Dropped => Vec::new(),
        }
    }

    fn next_demotion_tier(&self, tier: StorageTier) -> StorageTier {
        match tier {
            StorageTier::PrimaryGpu => {
                if self.policy.peer_tier_enabled && self.hw.has_peer_tier() {
                    StorageTier::PeerGpu
                } else if self.policy.ram_offload_enabled {
                    StorageTier::HostRam
                } else {
                    StorageTier::Dropped
                }
            }
            StorageTier::PeerGpu => {
                if self.policy.ram_offload_enabled {
                    StorageTier::HostRam
                } else {
                    StorageTier::Dropped
                }
            }
            StorageTier::HostRam => {
                if self.policy.nvme_offload_enabled {
                    StorageTier::LocalNvme
                } else {
                    StorageTier::Dropped
                }
            }
            StorageTier::LocalNvme | StorageTier::Dropped => StorageTier::Dropped,
        }
    }

    fn tier_watermark_idx(tier: StorageTier) -> usize {
        match tier {
            StorageTier::PrimaryGpu => 0,
            StorageTier::PeerGpu => 1,
            StorageTier::HostRam => 2,
            StorageTier::LocalNvme | StorageTier::Dropped => 3,
        }
    }

    /// Linear + quadratic rebuild cost calibrated to Qwen3.6-35B-A3B prefill
    /// across token span `[a_tok, b_tok]` from nearest surviving ancestor checkpoint `a_tok`.
    fn rebuild_cost_ms(&self, a_tok: usize, b_tok: usize) -> f64 {
        let a = a_tok as f64;
        let b = b_tok as f64;
        let d_linear_ms_per_tok = 1000.0 / self.hw.prefill_tok_s;
        let e_quad_ms = 0.15;
        d_linear_ms_per_tok * (b - a).max(0.0) + e_quad_ms * ((b * b - a * a).max(0.0) / 200_000.0)
    }

    fn nearest_upstream_ckpt_block(&self, meta: &BlockMeta) -> usize {
        self.surviving_ckpts
            .get(&(meta.scope, meta.prefix_seed))
            .and_then(|set| set.range(..meta.block_idx).next_back().copied())
            .unwrap_or(0)
    }

    fn block_eviction_score(&self, meta: &BlockMeta, tier: StorageTier) -> f64 {
        match self.policy.eviction {
            EvictionPolicy::Lru => return meta.last_access_ns as f64,
            EvictionPolicy::JunctionPinnedLru => {
                if meta.is_gdn_anchor && meta.known_sharers > 1 {
                    return 1e18 + meta.last_access_ns as f64;
                }
                if meta.is_gdn_anchor && meta.superseded {
                    return 0.0;
                }
                return meta.last_access_ns as f64;
            }
            EvictionPolicy::GreedyDualSizeStateCost => {
                let upstream_ckpt = self.nearest_upstream_ckpt_block(meta);
                let a_tok = upstream_ckpt * self.hw.block_tokens;
                let b_tok = (meta.block_idx + 1) * self.hw.block_tokens;
                let rebuild_ms = self.rebuild_cost_ms(a_tok, b_tok);
                let l_watermark = self.gdsf_watermark[Self::tier_watermark_idx(tier)];
                let unit_mib = (meta.bytes as f64 / MIB as f64).max(1e-6);
                return l_watermark + rebuild_ms / unit_mib;
            }
            EvictionPolicy::CostAware => {}
        }

        let resident_mib = meta.bytes as f64 / MIB as f64;
        let idle_s = (self.now_ns.saturating_sub(meta.last_access_ns)) as f64 / 1e9;
        let base_p = if self.now_ns <= meta.hint_retained_until_ns {
            0.95
        } else if meta.multi_turn_active {
            0.80 * (-idle_s / 14.0).exp()
        } else if meta.known_sharers > 1 {
            0.75 * (-idle_s / 10.0).exp()
        } else {
            0.20 * (-idle_s / 6.0).exp()
        };

        // Upstream dependency replay span from nearest surviving upstream GDN checkpoint.
        let upstream_ckpt = self.nearest_upstream_ckpt_block(meta);
        let upstream_tokens =
            ((meta.block_idx.saturating_sub(upstream_ckpt)) + 1) * self.hw.block_tokens;
        let downstream_tokens = if meta.is_gdn_anchor {
            (meta.next_ckpt_block.saturating_sub(meta.block_idx)) * self.hw.block_tokens
        } else {
            0
        };
        let recompute_cost_ms =
            ((upstream_tokens + downstream_tokens) as f64 / self.hw.gdn_replay_tok_s) * 1000.0
                + (self.hw.block_tokens as f64 / self.hw.prefill_tok_s) * 1000.0;

        let next_tier = self.next_demotion_tier(tier);
        let next_tier_reload_ms = match next_tier {
            StorageTier::PeerGpu => {
                if self.peer_used_bytes + meta.bytes > self.hw.peer_pool_bytes && meta.is_gdn_anchor
                {
                    recompute_cost_ms
                } else {
                    (meta.bytes as f64 / (self.hw.peer_p2p_gb_s * 1e9)) * 1000.0
                        + self.hw.peer_event_setup_us / 1000.0
                }
            }
            StorageTier::HostRam => {
                let ram_reload = (meta.bytes as f64 / (self.hw.pcie_h2d_gb_s * 1e9)) * 1000.0
                    + self.hw.pcie_dma_setup_us / 1000.0;
                // Under RAM pressure, evicting an anchor past RAM forces NVMe/re-walk risk.
                if self.ram_used_bytes + meta.bytes > self.hw.ram_pool_bytes * 9 / 10
                    && meta.is_gdn_anchor
                {
                    ram_reload
                        + (downstream_tokens.max(512) as f64 / self.hw.gdn_replay_tok_s) * 1000.0
                } else {
                    ram_reload
                }
            }
            StorageTier::LocalNvme => {
                let nvme_reload = (meta.bytes as f64 / (self.hw.nvme_seq_gb_s * 1e9)) * 1000.0
                    + (self.hw.attn_layers as f64 * self.hw.nvme_uncoalesced_setup_us) / 1000.0;
                if meta.is_gdn_anchor {
                    // Dropping GDN checkpoint out of GPU+RAM ParkStore exposes downstream replay.
                    nvme_reload
                        + (downstream_tokens.max(1024) as f64 / self.hw.gdn_replay_tok_s) * 1000.0
                } else {
                    nvme_reload
                }
            }
            StorageTier::Dropped => recompute_cost_ms,
            StorageTier::PrimaryGpu => 0.0,
        };

        let effective_cost = recompute_cost_ms.min(next_tier_reload_ms);
        let refcount_boost = 1.0 + 0.5 * (meta.known_sharers.saturating_sub(1)) as f64;
        let deadline_boost = match meta.pending_deadline_ns {
            Some(dl) if dl.saturating_sub(self.now_ns) < 350_000_000 => 2.0,
            Some(_) => 1.35,
            None => 1.0,
        };

        (base_p * effective_cost / resident_mib) * refcount_boost * deadline_boost
    }

    /// Evicts unpinned victims from `tier` until `bytes_needed` fits under capacity,
    /// freeing a small watermark headroom (`<= 64` blocks) to amortize full-tier scans.
    /// Returns `true` if space was freed, `false` if only pinned blocks remain.
    fn evict_tier_for_bytes(&mut self, tier: StorageTier, bytes_needed: u64) -> bool {
        let cap = self.hw.tier_capacity_bytes(tier);
        let headroom = (cap / 20).min(64 * self.hw.block_bytes);
        while self.tier_used_bytes(tier) + bytes_needed > cap {
            let excess = (self.tier_used_bytes(tier) + bytes_needed + headroom).saturating_sub(cap);
            let target_count = (excess.div_ceil(self.hw.block_bytes.max(1)) as usize).clamp(1, 512);
            let candidates = self.tier_keys(tier);
            let mut scored: Vec<(f64, u64, BlockKey)> = Vec::with_capacity(candidates.len());
            for key in candidates {
                let Some(meta) = self.blocks.get(&key) else {
                    continue;
                };
                if meta.active_pins > 0 {
                    continue;
                }
                let score = self.block_eviction_score(meta, tier);
                scored.push((score, meta.last_access_ns, key));
            }
            if scored.is_empty() {
                return false;
            }
            let take = target_count.min(scored.len());
            if take < scored.len() {
                scored.select_nth_unstable_by(take - 1, |a, b| {
                    a.0.total_cmp(&b.0)
                        .then_with(|| a.1.cmp(&b.1))
                        .then_with(|| a.2.cmp(&b.2))
                });
            }
            scored.truncate(take);
            scored.sort_by(|a, b| {
                a.0.total_cmp(&b.0)
                    .then_with(|| a.1.cmp(&b.1))
                    .then_with(|| a.2.cmp(&b.2))
            });

            let target_used = cap.saturating_sub(bytes_needed + headroom);
            for (victim_score, _, victim_key) in scored {
                if self.tier_used_bytes(tier) <= target_used {
                    break;
                }
                if self.policy.eviction == EvictionPolicy::GreedyDualSizeStateCost {
                    let idx = Self::tier_watermark_idx(tier);
                    self.gdsf_watermark[idx] = self.gdsf_watermark[idx].max(victim_score);
                }
                self.demote_single_block(victim_key, tier);
            }
        }
        true
    }

    fn demote_single_block(&mut self, key: BlockKey, from_tier: StorageTier) {
        let Some(meta) = self.blocks.get(&key).cloned() else {
            return;
        };
        if let Some(tag) = meta.prefetched_tag
            && !tag.accounted
            && from_tier == StorageTier::PrimaryGpu
        {
            self.wasted_prefetch_bytes += tag.bytes;
            self.wasted_prefetch_joules += 1.5e-9 * tag.bytes as f64;
            if let Some(m) = self.blocks.get_mut(&key)
                && let Some(t) = m.prefetched_tag.as_mut()
            {
                t.accounted = true;
            }
            if matches!(
                self.policy.prefetch,
                PrefetchPolicy::CausalPlusAgentHints { .. }
            ) {
                self.hint_precision_ewma *= 0.90;
            } else {
                self.causal_precision_ewma *= 0.90;
            }
        }

        // Whole-slot idle RAM park drop: when HostRam fills, evict the whole idle slot cleanly.
        if from_tier == StorageTier::HostRam && self.policy.whole_slot_idle_ram_park {
            let slot_keys: Vec<BlockKey> = self
                .ram_blocks
                .iter()
                .copied()
                .filter(|k| {
                    self.blocks
                        .get(k)
                        .is_some_and(|m| m.scope == meta.scope && m.prefix_seed == meta.prefix_seed)
                })
                .collect();
            for sk in slot_keys {
                if let Some(sm) = self.blocks.get_mut(&sk) {
                    let b = sm.bytes;
                    sm.tier = StorageTier::Dropped;
                    self.remove_from_tier_accounting(&sk, StorageTier::HostRam, b);
                }
            }
            return;
        }

        self.remove_from_tier_accounting(&key, from_tier, meta.bytes);
        let dest = self.next_demotion_tier(from_tier);

        match dest {
            StorageTier::PeerGpu => {
                if self.evict_tier_for_bytes(StorageTier::PeerGpu, meta.bytes) {
                    if !meta.clean_in_peer {
                        self.peer_p2p_bytes_transferred += meta.bytes;
                        let dur_ns = self.transfer_duration_ns(
                            StorageTier::PrimaryGpu,
                            StorageTier::PeerGpu,
                            1,
                            meta.bytes,
                        );
                        let start = self.peer_p2p_busy_until_ns.max(self.now_ns);
                        self.peer_p2p_busy_until_ns = start + dur_ns;
                    }
                    self.insert_into_tier_accounting(key, StorageTier::PeerGpu, meta.bytes);
                    if let Some(m) = self.blocks.get_mut(&key) {
                        m.tier = StorageTier::PeerGpu;
                        m.clean_in_peer = true;
                    }
                    return;
                }
                // Fall through to HostRam if Peer couldn't make space.
                self.demote_to_ram_or_below(key, meta);
            }
            StorageTier::HostRam => {
                self.demote_to_ram_or_below(key, meta);
            }
            StorageTier::LocalNvme => {
                self.demote_to_nvme_or_drop(key, meta);
            }
            StorageTier::Dropped | StorageTier::PrimaryGpu => {
                if let Some(m) = self.blocks.get_mut(&key) {
                    m.tier = StorageTier::Dropped;
                }
            }
        }
    }

    fn demote_to_ram_or_below(&mut self, key: BlockKey, meta: BlockMeta) {
        if self.evict_tier_for_bytes(StorageTier::HostRam, meta.bytes) {
            if !meta.clean_in_ram {
                self.pcie_bytes_transferred += meta.bytes;
                let dur_ns = self.transfer_duration_ns(
                    StorageTier::PrimaryGpu,
                    StorageTier::HostRam,
                    1,
                    meta.bytes,
                );
                let start = self.pcie_busy_until_ns.max(self.now_ns);
                self.pcie_busy_until_ns = start + dur_ns;
            }
            self.insert_into_tier_accounting(key, StorageTier::HostRam, meta.bytes);
            if let Some(m) = self.blocks.get_mut(&key) {
                m.tier = StorageTier::HostRam;
                m.clean_in_ram = true;
            }
        } else {
            self.demote_to_nvme_or_drop(key, meta);
        }
    }

    fn demote_to_nvme_or_drop(&mut self, key: BlockKey, meta: BlockMeta) {
        if self.evict_tier_for_bytes(StorageTier::LocalNvme, meta.bytes) {
            if !meta.clean_in_nvme {
                self.nvme_bytes_transferred += meta.bytes;
                self.nvme_io_ops += self.nvme_ops_for_run(1);
                let dur_ns = self.transfer_duration_ns(
                    StorageTier::HostRam,
                    StorageTier::LocalNvme,
                    1,
                    meta.bytes,
                );
                let start = self.nvme_busy_until_ns.max(self.now_ns);
                self.nvme_busy_until_ns = start + dur_ns;
            }
            self.insert_into_tier_accounting(key, StorageTier::LocalNvme, meta.bytes);
            if let Some(m) = self.blocks.get_mut(&key) {
                m.tier = StorageTier::LocalNvme;
                m.clean_in_nvme = true;
            }
        } else if let Some(m) = self.blocks.get_mut(&key) {
            m.tier = StorageTier::Dropped;
        }
    }

    fn nvme_ops_for_run(&self, run_blocks: usize) -> u64 {
        match self.policy.transfer {
            TransferGranularity::PerBlock128 => (run_blocks * self.hw.attn_layers) as u64,
            TransferGranularity::CoalescedSuperblock { max_blocks } => {
                let stride = max_blocks.max(1);
                let extents = run_blocks.div_ceil(stride);
                (extents * self.hw.attn_layers) as u64
            }
        }
    }

    /// Computes per-layer transfer duration (in ns) for a contiguous run of `run_blocks` blocks.
    fn transfer_per_layer_ns(
        &self,
        src: StorageTier,
        dst: StorageTier,
        run_blocks: usize,
        run_bytes: u64,
    ) -> u64 {
        let per_layer_bytes = run_bytes as f64 / self.hw.attn_layers as f64;
        let setup_us_per_layer = match (src, dst) {
            (StorageTier::PeerGpu, StorageTier::PrimaryGpu)
            | (StorageTier::PrimaryGpu, StorageTier::PeerGpu) => match self.policy.transfer {
                TransferGranularity::PerBlock128 => {
                    (run_blocks as f64 * self.hw.peer_event_setup_us) / self.hw.attn_layers as f64
                }
                TransferGranularity::CoalescedSuperblock { max_blocks } => {
                    let extents = run_blocks.div_ceil(max_blocks.max(1));
                    (extents as f64 * self.hw.peer_event_setup_us) / self.hw.attn_layers as f64
                }
            },
            (StorageTier::LocalNvme, _) | (_, StorageTier::LocalNvme) => {
                match self.policy.transfer {
                    TransferGranularity::PerBlock128 => {
                        run_blocks as f64 * self.hw.nvme_uncoalesced_setup_us
                    }
                    TransferGranularity::CoalescedSuperblock { max_blocks } => {
                        let stride = max_blocks.max(1);
                        let full = run_blocks / stride;
                        let rem = run_blocks % stride;
                        let rem_setup = if rem >= 3 {
                            self.hw.nvme_extent_setup_us
                        } else {
                            rem as f64 * self.hw.nvme_uncoalesced_setup_us
                        };
                        full as f64 * self.hw.nvme_extent_setup_us + rem_setup
                    }
                }
            }
            _ => match self.policy.transfer {
                TransferGranularity::PerBlock128 => {
                    (run_blocks as f64 * self.hw.pcie_dma_setup_us) / self.hw.attn_layers as f64
                }
                TransferGranularity::CoalescedSuperblock { max_blocks } => {
                    let extents = run_blocks.div_ceil(max_blocks.max(1));
                    (extents as f64 * self.hw.pcie_dma_setup_us) / self.hw.attn_layers as f64
                }
            },
        };

        let bw_gb_s = match (src, dst) {
            (StorageTier::PeerGpu, StorageTier::PrimaryGpu)
            | (StorageTier::PrimaryGpu, StorageTier::PeerGpu) => self.hw.peer_p2p_gb_s,
            (StorageTier::LocalNvme, _) | (_, StorageTier::LocalNvme) => self.hw.nvme_seq_gb_s,
            _ => self.hw.pcie_h2d_gb_s,
        };
        let xfer_us = (per_layer_bytes / (bw_gb_s * 1e9)) * 1e6;
        ((setup_us_per_layer + xfer_us) * 1000.0).ceil() as u64
    }

    fn transfer_duration_ns(
        &self,
        src: StorageTier,
        dst: StorageTier,
        run_blocks: usize,
        run_bytes: u64,
    ) -> u64 {
        self.transfer_per_layer_ns(src, dst, run_blocks, run_bytes) * self.hw.attn_layers as u64
    }

    fn acquire_staging_slot(&mut self, at_ns: u64, hold_ns: u64) -> u64 {
        let mut best_idx = 0usize;
        let mut best_free = self.staging_slot_free_at_ns[0];
        for (i, &free_ns) in self.staging_slot_free_at_ns.iter().enumerate().skip(1) {
            if free_ns < best_free {
                best_free = free_ns;
                best_idx = i;
            }
        }
        let start = at_ns.max(best_free);
        self.staging_slot_free_at_ns[best_idx] = start + hold_ns;
        start
    }

    fn run(&mut self) {
        while let Some(Reverse(ev)) = self.events.pop() {
            self.now_ns = ev.time_ns;
            match ev.kind {
                SimEventKind::RequestArrival(req_id) => {
                    self.handle_arrival(req_id);
                }
                SimEventKind::HintEmit(hint_id) => {
                    self.handle_hint_emit(hint_id);
                }
                SimEventKind::HintPrefetchTrigger(hint_id) => {
                    self.handle_hint_prefetch_trigger(hint_id);
                }
                SimEventKind::CausalPrefetchTrigger { session_id, epoch } => {
                    self.handle_causal_prefetch_trigger(session_id, epoch);
                }
                SimEventKind::GpuStepComplete(req_id) => {
                    self.handle_step_complete(req_id);
                }
            }
        }
    }

    fn handle_arrival(&mut self, req_id: usize) {
        let req = self.trace.requests[req_id].clone();
        self.pause_history
            .record_arrival(req.session_id, self.now_ns);

        // JunctionPinnedLru immediately deprioritizes superseded checkpoints from earlier turns
        // of the same linear conversation when a subsequent turn arrives.
        if self.policy.eviction == EvictionPolicy::JunctionPinnedLru && req.branch_id == 0 {
            let full_prefix = req.prefix_tokens / self.hw.block_tokens;
            let supersede_limit = full_prefix.saturating_sub(1);
            for b in 0..supersede_limit {
                let key = self.make_block_key(req.scope, req.prefix_seed, b, 0);
                if let Some(m) = self.blocks.get_mut(&key)
                    && m.known_sharers <= 1
                {
                    m.superseded = true;
                }
            }
        }

        if self.policy.admission_shedding_enabled {
            // Shed extreme queue saturation when backlog exceeds 3.0x request TTFT SLO
            // (`max_queue_depth` equivalent without dropping uncontended cold turns).
            let est_backlog_ms = self.estimated_queue_backlog_ms();
            let shed_ceiling_ms = (req.ttft_slo_ms * 3.0).max(2_200.0);
            if self.ready_queue.len() >= 14 && est_backlog_ms > shed_ceiling_ms {
                self.rejected_requests += 1;
                return;
            }
        }

        self.ready_queue.push_back(req_id);

        // Queue lookahead / enqueue-time prefetch when enabled and another request is running.
        if self.running_req_id.is_some() && !matches!(self.policy.prefetch, PrefetchPolicy::Off) {
            self.prefetch_queued_request(req_id);
        }

        if self.running_req_id.is_none() {
            self.try_dispatch_next();
        }
    }

    fn estimated_queue_backlog_ms(&self) -> f64 {
        let mut ms = (self.gpu_compute_busy_until_ns.saturating_sub(self.now_ns)) as f64 / 1e6;
        for &qid in &self.ready_queue {
            let r = &self.trace.requests[qid];
            ms += (r.new_tokens as f64 / self.hw.prefill_tok_s) * 1000.0 + self.hw.decode_step_ms;
        }
        ms
    }

    fn handle_hint_emit(&mut self, hint_id: usize) {
        let hint = self.trace.hints[hint_id].clone();
        if !matches!(
            self.policy.prefetch,
            PrefetchPolicy::CausalPlusAgentHints { .. }
        ) {
            return;
        }
        if hint.event == AgentHintEvent::Cancel {
            self.active_hint_for_session.remove(&hint.session_id);
            return;
        }

        let lead_ms = match self.policy.prefetch {
            PrefetchPolicy::CausalPlusAgentHints { lead_time_ms } => lead_time_ms,
            _ => return,
        };
        self.active_hint_for_session
            .insert(hint.session_id, hint.clone());

        if hint.retain_prefix {
            let full_blocks = hint.prefix_tokens / self.hw.block_tokens;
            let retain_until =
                hint.emit_ns + ((hint.expected_resume_ms + 300.0).max(200.0) * 1e6) as u64;
            for b in 0..full_blocks {
                let key = self.make_block_key(hint.scope, hint.prefix_seed, b, 0);
                if let Some(m) = self.blocks.get_mut(&key) {
                    m.hint_retained_until_ns = m.hint_retained_until_ns.max(retain_until);
                    m.known_sharers = m.known_sharers.max(hint.branch_count);
                }
            }
        }

        let trigger_offset_ms = (hint.expected_resume_ms - lead_ms).max(10.0);
        let trigger_ns = hint.emit_ns + (trigger_offset_ms * 1e6) as u64;
        self.push_event(trigger_ns, SimEventKind::HintPrefetchTrigger(hint_id));
    }

    fn handle_hint_prefetch_trigger(&mut self, hint_id: usize) {
        if !matches!(
            self.policy.prefetch,
            PrefetchPolicy::CausalPlusAgentHints { .. }
        ) {
            return;
        }
        let hint = self.trace.hints[hint_id].clone();
        if !self.active_hint_for_session.contains_key(&hint.session_id) {
            return;
        }
        let full_blocks = hint.prefix_tokens / self.hw.block_tokens;
        self.prefetch_prefix_blocks(hint.scope, hint.prefix_seed, full_blocks);
    }

    fn handle_causal_prefetch_trigger(&mut self, session_id: usize, epoch: u64) {
        if !matches!(
            self.policy.prefetch,
            PrefetchPolicy::CausalTelemetry { .. } | PrefetchPolicy::CausalPlusAgentHints { .. }
        ) {
            return;
        }
        if self.pause_history.session_gen.get(&session_id).copied() != Some(epoch) {
            return;
        }
        if let Some(&(scope, prefix_seed, total_blocks)) =
            self.pause_history.last_prefix_by_session.get(&session_id)
        {
            self.prefetch_prefix_blocks(scope, prefix_seed, total_blocks);
        }
    }

    /// Energy break-even gate for predictive prefetch (`Arms C, E, F`):
    /// `p_resume * avoided_stall_joules >= (1.0 - p_resume) * dma_joules`
    /// where `dma_joules` includes direct DMA transfer energy (`1.5 nJ/B` PCIe/P2P, `2.2 nJ/B` NVMe)
    /// plus displacement risk under tight pool occupancy.
    fn passes_energy_break_even_gate(
        &self,
        meta: &BlockMeta,
        dst: StorageTier,
        p_resume: f64,
    ) -> bool {
        if matches!(
            self.policy.prefetch,
            PrefetchPolicy::Off | PrefetchPolicy::EnqueueOnly
        ) {
            return true;
        }
        let dma_j = match (meta.tier, dst) {
            (StorageTier::LocalNvme, _) => 2.2e-9 * meta.bytes as f64,
            _ => 1.5e-9 * meta.bytes as f64,
        };
        let dst_fill =
            self.tier_used_bytes(dst) as f64 / self.hw.tier_capacity_bytes(dst).max(1) as f64;
        let displacement_risk_j = if dst_fill > 0.85 { 0.04 } else { 0.0 };
        let effective_dma_j = dma_j + displacement_risk_j;

        let stall_dur_s =
            self.transfer_duration_ns(meta.tier, StorageTier::PrimaryGpu, 1, meta.bytes) as f64
                / 1e9;
        let avoided_stall_j = 180.0 * stall_dur_s
            + if meta.is_gdn_anchor {
                340.0 * (self.hw.block_tokens as f64 / self.hw.gdn_replay_tok_s)
            } else {
                0.0
            };

        p_resume * avoided_stall_j >= (1.0 - p_resume) * effective_dma_j
    }

    fn prefetch_queued_request(&mut self, req_id: usize) {
        let req = self.trace.requests[req_id].clone();
        let full_prefix_blocks = req.prefix_tokens / self.hw.block_tokens;
        if full_prefix_blocks == 0 {
            return;
        }
        // Stage up to 64 cold/warm prefix blocks into RAM / Peer while foreground executes.
        let descriptors = self.keys_for_range(&req, 0, full_prefix_blocks, full_prefix_blocks);
        let mut budget = 64usize;
        for (_idx, key, _is_anchor, _) in descriptors {
            if budget == 0 {
                break;
            }
            let Some(meta) = self.blocks.get(&key).cloned() else {
                continue;
            };
            match meta.tier {
                StorageTier::LocalNvme => {
                    if self.nvme_busy_until_ns > self.now_ns + 50_000_000 {
                        break;
                    }
                    if self.passes_energy_break_even_gate(&meta, StorageTier::HostRam, 0.90)
                        && self.promote_to_ram_background(key, &meta)
                    {
                        budget -= 1;
                    }
                }
                StorageTier::HostRam
                    if self.policy.peer_tier_enabled && self.hw.has_peer_tier() =>
                {
                    if self.peer_p2p_busy_until_ns > self.now_ns + 30_000_000 {
                        break;
                    }
                    if self.passes_energy_break_even_gate(&meta, StorageTier::PeerGpu, 0.90)
                        && self.promote_to_peer_background(key, &meta)
                    {
                        budget -= 1;
                    }
                }
                _ => {}
            }
        }
    }

    fn prefetch_prefix_blocks(
        &mut self,
        scope: TenantCacheScope,
        prefix_seed: u64,
        full_blocks: usize,
    ) {
        let p_resume = if matches!(
            self.policy.prefetch,
            PrefetchPolicy::CausalPlusAgentHints { .. }
        ) {
            self.hint_precision_ewma
        } else {
            self.causal_precision_ewma
        };

        // Bound speculative promotion to non-saturated bandwidth and at most 64 blocks per burst
        // so speculative traffic does not evict hot active data or starve foreground work.
        let mut promoted = 0usize;
        for b in (0..full_blocks).rev() {
            if promoted >= 64 {
                break;
            }
            let key = self.make_block_key(scope, prefix_seed, b, 0);
            let Some(meta) = self.blocks.get(&key).cloned() else {
                continue;
            };
            match meta.tier {
                StorageTier::LocalNvme => {
                    if self.nvme_busy_until_ns > self.now_ns + 80_000_000 {
                        break;
                    }
                    if self.passes_energy_break_even_gate(&meta, StorageTier::HostRam, p_resume)
                        && self.promote_to_ram_background(key, &meta)
                    {
                        promoted += 1;
                    }
                }
                StorageTier::HostRam => {
                    if self.policy.peer_tier_enabled && self.hw.has_peer_tier() {
                        if self.passes_energy_break_even_gate(&meta, StorageTier::PeerGpu, p_resume)
                            && self.promote_to_peer_background(key, &meta)
                        {
                            promoted += 1;
                        }
                    } else if self.gpu_used_bytes + meta.bytes <= self.hw.primary_pool_bytes
                        && self.passes_energy_break_even_gate(
                            &meta,
                            StorageTier::PrimaryGpu,
                            p_resume,
                        )
                        && self.promote_to_gpu_background(key, &meta)
                    {
                        promoted += 1;
                    }
                }
                StorageTier::PeerGpu
                    if self.gpu_used_bytes + meta.bytes <= self.hw.primary_pool_bytes
                        && self.passes_energy_break_even_gate(
                            &meta,
                            StorageTier::PrimaryGpu,
                            p_resume,
                        )
                        && self.promote_to_gpu_background(key, &meta) =>
                {
                    promoted += 1;
                }
                _ => {}
            }
        }
    }

    fn promote_to_ram_background(&mut self, key: BlockKey, meta: &BlockMeta) -> bool {
        if !self.policy.ram_offload_enabled
            || !self.evict_tier_for_bytes(StorageTier::HostRam, meta.bytes)
        {
            return false;
        }
        let dur_ns =
            self.transfer_duration_ns(StorageTier::LocalNvme, StorageTier::HostRam, 1, meta.bytes);
        let stage_start = self.acquire_staging_slot(self.now_ns, dur_ns);
        let start = self.nvme_busy_until_ns.max(stage_start);
        self.nvme_busy_until_ns = start + dur_ns;
        self.nvme_bytes_transferred += meta.bytes;
        self.nvme_bytes_read += meta.bytes;
        self.nvme_io_ops += self.nvme_ops_for_run(1);
        self.prefetch_attempts += 1;

        self.remove_from_tier_accounting(&key, StorageTier::LocalNvme, meta.bytes);
        self.insert_into_tier_accounting(key, StorageTier::HostRam, meta.bytes);
        if let Some(m) = self.blocks.get_mut(&key) {
            m.tier = StorageTier::HostRam;
            m.clean_in_ram = true;
            m.prefetched_tag = Some(PrefetchTag {
                bytes: meta.bytes,
                accounted: false,
            });
        }
        true
    }

    fn promote_to_peer_background(&mut self, key: BlockKey, meta: &BlockMeta) -> bool {
        if !self.policy.peer_tier_enabled
            || !self.evict_tier_for_bytes(StorageTier::PeerGpu, meta.bytes)
        {
            return false;
        }
        let dur_ns =
            self.transfer_duration_ns(StorageTier::HostRam, StorageTier::PeerGpu, 1, meta.bytes);
        let stage_start = self.acquire_staging_slot(self.now_ns, dur_ns);
        let start = self.pcie_busy_until_ns.max(stage_start);
        self.pcie_busy_until_ns = start + dur_ns;
        self.pcie_bytes_transferred += meta.bytes;
        self.prefetch_attempts += 1;

        self.remove_from_tier_accounting(&key, StorageTier::HostRam, meta.bytes);
        self.insert_into_tier_accounting(key, StorageTier::PeerGpu, meta.bytes);
        if let Some(m) = self.blocks.get_mut(&key) {
            m.tier = StorageTier::PeerGpu;
            m.clean_in_peer = true;
            m.prefetched_tag = Some(PrefetchTag {
                bytes: meta.bytes,
                accounted: false,
            });
        }
        true
    }

    fn promote_to_gpu_background(&mut self, key: BlockKey, meta: &BlockMeta) -> bool {
        let src = meta.tier;
        if !self.evict_tier_for_bytes(StorageTier::PrimaryGpu, meta.bytes) {
            return false;
        }
        let dur_ns = self.transfer_duration_ns(src, StorageTier::PrimaryGpu, 1, meta.bytes);
        let stage_start = self.acquire_staging_slot(self.now_ns, dur_ns);
        match src {
            StorageTier::PeerGpu => {
                let start = self.peer_p2p_busy_until_ns.max(stage_start);
                self.peer_p2p_busy_until_ns = start + dur_ns;
                self.peer_p2p_bytes_transferred += meta.bytes;
            }
            StorageTier::HostRam => {
                let start = self.pcie_busy_until_ns.max(stage_start);
                self.pcie_busy_until_ns = start + dur_ns;
                self.pcie_bytes_transferred += meta.bytes;
            }
            _ => return false,
        }
        self.prefetch_attempts += 1;
        self.remove_from_tier_accounting(&key, src, meta.bytes);
        self.insert_into_tier_accounting(key, StorageTier::PrimaryGpu, meta.bytes);
        if let Some(m) = self.blocks.get_mut(&key) {
            m.tier = StorageTier::PrimaryGpu;
            m.prefetched_tag = Some(PrefetchTag {
                bytes: meta.bytes,
                accounted: false,
            });
        }
        true
    }

    fn prune_cancelled_queue_entries(&mut self) {
        let now_ns = self.now_ns;
        let trace = self.trace;
        let mut kept = VecDeque::with_capacity(self.ready_queue.len());
        while let Some(qid) = self.ready_queue.pop_front() {
            let r = &trace.requests[qid];
            if let Some(cancel_ms) = r.cancel_after_ms
                && now_ns >= r.arrival_ns + (cancel_ms * 1e6) as u64
            {
                self.cancelled_req_ids.insert(qid);
                self.cancelled_requests += 1;
                continue;
            }
            kept.push_back(qid);
        }
        self.ready_queue = kept;
    }

    fn pick_next_request_pos(&self) -> Option<usize> {
        if self.ready_queue.is_empty() {
            return None;
        }
        match self.policy.queue {
            QueuePolicy::Fifo => Some(0),
            QueuePolicy::CacheAwareLpm => {
                let mut best_pos = 0usize;
                let mut best_key = (i64::MAX, u64::MAX);
                for (pos, &qid) in self.ready_queue.iter().enumerate() {
                    let r = &self.trace.requests[qid];
                    let cached = self.cached_prefix_match_blocks(r) as i64;
                    let cand = (-cached, r.arrival_ns);
                    if cand < best_key {
                        best_key = cand;
                        best_pos = pos;
                    }
                }
                Some(best_pos)
            }
            QueuePolicy::CacheAwareLpmWithAging => {
                let mut best_pos = 0usize;
                let mut best_score = f64::NEG_INFINITY;
                for (pos, &qid) in self.ready_queue.iter().enumerate() {
                    let r = &self.trace.requests[qid];
                    let total_prefix = (r.prefix_tokens / self.hw.block_tokens).max(1) as f64;
                    let cached = self.cached_prefix_match_blocks(r) as f64;
                    let lpm_frac = 0.25 + cached / total_prefix;
                    let wait_ms = (self.now_ns.saturating_sub(r.arrival_ns)) as f64 / 1e6;
                    let est_service_ms = (r.new_tokens as f64 / self.hw.prefill_tok_s) * 1000.0
                        + self.quick_estimate_restore_ms(r)
                        + self.hw.decode_step_ms;
                    let response_ratio = 1.0 + wait_ms / est_service_ms.max(1.0);
                    let score = lpm_frac * response_ratio;
                    if score > best_score {
                        best_score = score;
                        best_pos = pos;
                    }
                }
                Some(best_pos)
            }
            QueuePolicy::TierAwareSlo {
                ttft_slo_ms,
                max_cold_deferral_ms,
            } => {
                // Strict starvation bound: if any queued request has waited >= `max_cold_deferral_ms`
                // (or near it), dispatch the oldest starved request immediately.
                for (pos, &qid) in self.ready_queue.iter().enumerate() {
                    let r = &self.trace.requests[qid];
                    let wait_ms = (self.now_ns.saturating_sub(r.arrival_ns)) as f64 / 1e6;
                    if wait_ms >= max_cold_deferral_ms - 40.0 {
                        return Some(pos);
                    }
                }

                // Otherwise prefer warm/hot requests that can satisfy `ttft_slo_ms` over cold NVMe
                // restores, breaking ties by remaining SLO slack and arrival time.
                let mut best_pos = 0usize;
                let mut best_key = (u8::MAX, i64::MAX, u64::MAX);
                for (pos, &qid) in self.ready_queue.iter().enumerate() {
                    let r = &self.trace.requests[qid];
                    let wait_ms = (self.now_ns.saturating_sub(r.arrival_ns)) as f64 / 1e6;
                    let est_restore_ms = self.quick_estimate_restore_ms(r);
                    let est_compute_ms = (r.new_tokens as f64 / self.hw.prefill_tok_s) * 1000.0
                        + self.hw.decode_step_ms;
                    let est_total_ms = wait_ms + est_restore_ms + est_compute_ms;
                    let req_slo = r.ttft_slo_ms.min(ttft_slo_ms.max(r.ttft_slo_ms));
                    let tier_bucket = if est_restore_ms < 25.0 && est_total_ms <= req_slo {
                        0
                    } else if est_restore_ms < 120.0 && est_total_ms <= req_slo * 1.25 {
                        1
                    } else {
                        2
                    };
                    let slack_us = ((req_slo - est_total_ms) * 1000.0) as i64;
                    let cand_key = (tier_bucket, slack_us, r.arrival_ns);
                    if cand_key < best_key {
                        best_key = cand_key;
                        best_pos = pos;
                    }
                }
                Some(best_pos)
            }
        }
    }

    fn cached_prefix_match_blocks(&self, req: &SimRequest) -> usize {
        let full_prefix = req.prefix_tokens / self.hw.block_tokens;
        if full_prefix == 0 {
            return 0;
        }
        let descriptors = self.keys_for_range(req, 0, full_prefix, full_prefix);
        let mut matched = 0usize;
        for (_, key, _, _) in descriptors {
            if self.blocks.get(&key).is_some_and(|m| {
                matches!(
                    m.tier,
                    StorageTier::PrimaryGpu | StorageTier::PeerGpu | StorageTier::HostRam
                )
            }) {
                matched += 1;
            }
        }
        matched
    }

    fn quick_estimate_restore_ms(&self, req: &SimRequest) -> f64 {
        let full_prefix = req.prefix_tokens / self.hw.block_tokens;
        if full_prefix == 0 {
            return 0.0;
        }
        let descriptors = self.keys_for_range(req, 0, full_prefix, full_prefix);
        let mut nvme_blocks = 0usize;
        let mut ram_blocks = 0usize;
        let mut peer_blocks = 0usize;
        for (_, key, _, _) in descriptors {
            match self.blocks.get(&key).map(|m| m.tier) {
                Some(StorageTier::PrimaryGpu) => {}
                Some(StorageTier::PeerGpu) => peer_blocks += 1,
                Some(StorageTier::HostRam) => ram_blocks += 1,
                Some(StorageTier::LocalNvme) => nvme_blocks += 1,
                Some(StorageTier::Dropped) | None => nvme_blocks += 1,
            }
        }
        (peer_blocks as f64 * 0.13) + (ram_blocks as f64 * 0.18) + (nvme_blocks as f64 * 0.70)
    }

    fn try_dispatch_next(&mut self) {
        self.prune_cancelled_queue_entries();
        let Some(pos) = self.pick_next_request_pos() else {
            return;
        };
        let req_id = self.ready_queue.remove(pos).expect("valid queue index");
        self.execute_request(req_id);
    }

    fn execute_request(&mut self, req_id: usize) {
        let req = self.trace.requests[req_id].clone();
        self.running_req_id = Some(req_id);
        self.active_hint_for_session.remove(&req.session_id);

        let queue_wait_ms = (self.now_ns.saturating_sub(req.arrival_ns)) as f64 / 1e6;
        let full_prefix_blocks = req.prefix_tokens / self.hw.block_tokens;
        let total_tokens = req.total_tokens();
        let total_blocks = total_tokens.div_ceil(self.hw.block_tokens);

        let prefix_desc = self.keys_for_range(&req, 0, full_prefix_blocks, full_prefix_blocks);
        let new_desc =
            self.keys_for_range(&req, full_prefix_blocks, total_blocks, full_prefix_blocks);

        // Classify prefix blocks and check cross-tenant isolation.
        let mut peer_runs: Vec<(usize, u64)> = Vec::new();
        let mut ram_runs: Vec<(usize, u64)> = Vec::new();
        let mut nvme_runs: Vec<(usize, u64)> = Vec::new();
        let mut dropped_blocks = 0usize;
        let mut missing_from_gpu = 0usize;
        let mut gdn_replay_tokens = 0usize;

        let mut last_tier: Option<StorageTier> = None;
        let mut last_idx: Option<usize> = None;

        for (idx, key, is_gdn_anchor, _) in &prefix_desc {
            self.total_prefix_blocks_requested += 1;

            // Cross-tenant aliasing check.
            let owners = self
                .content_owner_scope
                .entry(key.content_digest)
                .or_default();
            if !self.policy.tenant_isolation_enforced && owners.iter().any(|&s| s != req.scope) {
                self.cross_tenant_hits += 1;
            }
            owners.insert(req.scope);

            let meta_opt = self.blocks.get(key).cloned();
            let tier = meta_opt.as_ref().map_or(StorageTier::Dropped, |m| m.tier);
            let bytes = self
                .hw
                .resident_bytes(*is_gdn_anchor, self.policy.kv_footprint_scale);

            if let Some(m) = &meta_opt
                && let Some(tag) = m.prefetched_tag
                && !tag.accounted
            {
                self.prefetch_hits += 1;
                if let Some(mut_m) = self.blocks.get_mut(key)
                    && let Some(t) = mut_m.prefetched_tag.as_mut()
                {
                    t.accounted = true;
                }
                if matches!(
                    self.policy.prefetch,
                    PrefetchPolicy::CausalPlusAgentHints { .. }
                ) {
                    self.hint_precision_ewma = 0.90 * self.hint_precision_ewma + 0.10;
                } else {
                    self.causal_precision_ewma = 0.90 * self.causal_precision_ewma + 0.10;
                }
            }

            match tier {
                StorageTier::PrimaryGpu => {
                    self.gpu_hits += 1;
                    last_tier = None;
                    last_idx = None;
                }
                StorageTier::PeerGpu => {
                    self.peer_hits += 1;
                    missing_from_gpu += 1;
                    push_run(
                        &mut peer_runs,
                        &mut last_tier,
                        &mut last_idx,
                        tier,
                        *idx,
                        bytes,
                    );
                }
                StorageTier::HostRam => {
                    self.ram_hits += 1;
                    missing_from_gpu += 1;
                    push_run(
                        &mut ram_runs,
                        &mut last_tier,
                        &mut last_idx,
                        tier,
                        *idx,
                        bytes,
                    );
                }
                StorageTier::LocalNvme => {
                    self.nvme_hits += 1;
                    missing_from_gpu += 1;
                    push_run(
                        &mut nvme_runs,
                        &mut last_tier,
                        &mut last_idx,
                        tier,
                        *idx,
                        bytes,
                    );
                }
                StorageTier::Dropped => {
                    missing_from_gpu += 1;
                    dropped_blocks += 1;
                    last_tier = None;
                    last_idx = None;
                }
            }
        }
        self.recall_fault_blocks += missing_from_gpu as u64;

        // Check recurrent GDN checkpoint & interior block dependency-chain survival!
        // Moving a block to Peer/RAM/NVMe preserves its exact KV+state bytes without GDN replay;
        // ANY Dropped block (interior, anchor, or suffix) forces forward replay across
        // `[surviving_ckpt_block ..= idx]` from the nearest surviving upstream anchor.
        if full_prefix_blocks > 0 && dropped_blocks > 0 {
            let mut replayed = vec![false; full_prefix_blocks];
            let mut nearest_surviving_ckpt = 0usize;
            for (idx, key, is_anchor, _) in &prefix_desc {
                let tier = self
                    .blocks
                    .get(key)
                    .map_or(StorageTier::Dropped, |m| m.tier);
                if *is_anchor && tier != StorageTier::Dropped {
                    nearest_surviving_ckpt = *idx;
                }
                if tier == StorageTier::Dropped {
                    for slot in &mut replayed[nearest_surviving_ckpt..=*idx] {
                        *slot = true;
                    }
                }
            }
            let covered_blocks = replayed.into_iter().filter(|&r| r).count();
            gdn_replay_tokens = covered_blocks * self.hw.block_tokens;
        }

        // Compute per-layer transfer durations across peer, RAM, and NVMe runs.
        let mut per_layer_ns = vec![0u64; self.hw.attn_layers];
        let mut total_peer_bytes = 0u64;
        let mut total_pcie_bytes = 0u64;
        let mut total_nvme_read_bytes = 0u64;
        let mut total_nvme_ops = 0u64;

        for (run_blocks, run_bytes) in &peer_runs {
            total_peer_bytes += *run_bytes;
            let pl = self.transfer_per_layer_ns(
                StorageTier::PeerGpu,
                StorageTier::PrimaryGpu,
                *run_blocks,
                *run_bytes,
            );
            for slot in &mut per_layer_ns {
                *slot += pl;
            }
        }
        for (run_blocks, run_bytes) in &ram_runs {
            total_pcie_bytes += *run_bytes;
            let pl = self.transfer_per_layer_ns(
                StorageTier::HostRam,
                StorageTier::PrimaryGpu,
                *run_blocks,
                *run_bytes,
            );
            for slot in &mut per_layer_ns {
                *slot += pl;
            }
        }
        for (run_blocks, run_bytes) in &nvme_runs {
            total_nvme_read_bytes += *run_bytes;
            total_pcie_bytes += *run_bytes;
            total_nvme_ops += self.nvme_ops_for_run(*run_blocks);
            let pl_nvme = self.transfer_per_layer_ns(
                StorageTier::LocalNvme,
                StorageTier::HostRam,
                *run_blocks,
                *run_bytes,
            );
            let pl_pcie = self.transfer_per_layer_ns(
                StorageTier::HostRam,
                StorageTier::PrimaryGpu,
                *run_blocks,
                *run_bytes,
            );
            for slot in &mut per_layer_ns {
                *slot += pl_nvme + pl_pcie;
            }
        }

        let total_transfer_ns: u64 = per_layer_ns.iter().sum();
        let link_delay_ns = self
            .nvme_busy_until_ns
            .max(self.pcie_busy_until_ns)
            .max(self.peer_p2p_busy_until_ns)
            .saturating_sub(self.now_ns);

        // Mid-transfer or mid-step cancellation check (`W4_Adversarial`).
        let transfer_wall_ns = link_delay_ns + total_transfer_ns;
        if let Some(cancel_ms) = req.cancel_after_ms {
            let cancel_at_ns = req.arrival_ns + (cancel_ms * 1e6) as u64;
            let est_step_ns = (self.hw.decode_step_ms * 1e6) as u64
                + ((req.new_tokens as f64 / self.hw.prefill_tok_s) * 1e9) as u64;
            let finish_window_ns = self.now_ns + transfer_wall_ns + est_step_ns;
            if cancel_at_ns < finish_window_ns {
                let frac = if transfer_wall_ns > 0 {
                    ((cancel_at_ns.saturating_sub(self.now_ns)) as f64 / transfer_wall_ns as f64)
                        .clamp(0.05, 1.0)
                } else {
                    0.0
                };
                let wasted_pcie = (total_pcie_bytes as f64 * frac) as u64;
                let wasted_nvme = (total_nvme_read_bytes as f64 * frac) as u64;
                let wasted_peer = (total_peer_bytes as f64 * frac) as u64;
                self.pcie_bytes_transferred += wasted_pcie;
                self.nvme_bytes_transferred += wasted_nvme;
                self.nvme_bytes_read += wasted_nvme;
                self.nvme_io_ops += (total_nvme_ops as f64 * frac).ceil() as u64;
                self.peer_p2p_bytes_transferred += wasted_peer;
                self.wasted_prefetch_bytes += wasted_pcie + wasted_peer + wasted_nvme;
                self.wasted_prefetch_joules +=
                    1.5e-9 * (wasted_pcie + wasted_peer) as f64 + 2.2e-9 * wasted_nvme as f64;
                self.cancelled_req_ids.insert(req_id);
                self.cancelled_requests += 1;
                let abort_done_ns = cancel_at_ns.max(self.now_ns + 500_000);
                self.gpu_compute_busy_until_ns = abort_done_ns;
                self.push_event(abort_done_ns, SimEventKind::GpuStepComplete(req_id));
                return;
            }
        }

        // Charge completed transfers.
        self.peer_p2p_bytes_transferred += total_peer_bytes;
        self.pcie_bytes_transferred += total_pcie_bytes;
        self.nvme_bytes_transferred += total_nvme_read_bytes;
        self.nvme_bytes_read += total_nvme_read_bytes;
        self.nvme_io_ops += total_nvme_ops;

        // 16-bit KV footprint (`kv_footprint_scale == 2`) takes 1.25x longer decode step per token
        // than Int8G32 KV due to 2x KV HBM bandwidth.
        let decode_step_scale =
            1.0 + 0.25 * (self.policy.kv_footprint_scale.saturating_sub(1)) as f64;
        let effective_decode_step_ms = self.hw.decode_step_ms * decode_step_scale;
        let compute_layer_ns =
            ((effective_decode_step_ms / self.hw.attn_layers as f64) * 1e6) as u64;
        let restore_plus_step_ns = match self.policy.restore {
            RestoreMode::BulkBarrier => total_transfer_ns + (effective_decode_step_ms * 1e6) as u64,
            RestoreMode::LayerPipelined => {
                // Stall on layer 0 transfer + compute/transfer overlap for layers 1..9.
                let mut ns = per_layer_ns[0];
                for &pl in &per_layer_ns[1..] {
                    ns += compute_layer_ns.max(pl);
                }
                ns + compute_layer_ns
            }
        };
        let restore_stall_only_ns =
            restore_plus_step_ns.saturating_sub((effective_decode_step_ms * 1e6) as u64);

        // Charge recurrent GDN replay + new-token prefill (including partial fork tail copy).
        let partial_fork_tail_tokens =
            if req.branch_id > 0 && !req.prefix_tokens.is_multiple_of(self.hw.block_tokens) {
                req.prefix_tokens % self.hw.block_tokens
            } else {
                0
            };
        let unshared_fork_penalty_tokens =
            if self.policy.branch_sharing == BranchSharing::Disabled && req.branch_id > 0 {
                full_prefix_blocks * self.hw.block_tokens
            } else {
                0
            };

        let gdn_replay_ms = (gdn_replay_tokens as f64 / self.hw.gdn_replay_tok_s) * 1000.0;
        let base_prefill_tokens = req.new_tokens + partial_fork_tail_tokens;
        let recompute_prefill_tokens = unshared_fork_penalty_tokens;
        let prefill_tokens = base_prefill_tokens + recompute_prefill_tokens;
        let new_prefill_ms = (prefill_tokens as f64 / self.hw.prefill_tok_s) * 1000.0;

        self.recompute_tokens += (gdn_replay_tokens + unshared_fork_penalty_tokens) as u64;
        self.recurrent_replay_ms += gdn_replay_ms;
        self.total_tokens_served += req.new_tokens as u64;

        // Energy accounting (Joules):
        // - Active compute (~320 W): normal new-token prefill + effective decode step
        // - Recompute (~340 W): recurrent GDN checkpoint replay + unshared/dropped prefill recompute
        // - GPU foreground stall (~180 W): unoverlapped restore + link wait
        let active_compute_s = (base_prefill_tokens as f64 / self.hw.prefill_tok_s)
            + (effective_decode_step_ms / 1000.0);
        let recompute_s =
            (gdn_replay_ms / 1000.0) + (recompute_prefill_tokens as f64 / self.hw.prefill_tok_s);
        let stall_s = (link_delay_ns + restore_stall_only_ns) as f64 / 1e9;
        self.active_compute_joules += 320.0 * active_compute_s;
        self.recompute_joules += 340.0 * recompute_s;
        self.gpu_stall_joules += 180.0 * stall_s;

        // Materialize & pin all needed blocks in Primary GPU, respecting strict VRAM cap!
        let mut pinned = Vec::with_capacity(prefix_desc.len() + new_desc.len());
        let mut unpin_cursor = 0usize;
        for (idx, key, is_gdn_anchor, next_ckpt) in prefix_desc.into_iter().chain(new_desc) {
            let bytes = self
                .hw
                .resident_bytes(is_gdn_anchor, self.policy.kv_footprint_scale);
            let existing = self.blocks.get(&key).map(|m| (m.tier, m.bytes));
            if existing.map(|(t, _)| t) != Some(StorageTier::PrimaryGpu) {
                if let Some((et, old_bytes)) = existing {
                    self.remove_from_tier_accounting(&key, et, old_bytes);
                }
                while !self.evict_tier_for_bytes(StorageTier::PrimaryGpu, bytes) {
                    // Sequence working set exceeds total Primary GPU capacity (e.g., 256K or
                    // 16-bit KV footprint on 1,024 MiB card): release oldest rolled window pins
                    // so completed earlier chunks can demote cleanly while obeying the VRAM cap.
                    while unpin_cursor < pinned.len() {
                        let old_key = pinned[unpin_cursor];
                        unpin_cursor += 1;
                        if let Some(m) = self.blocks.get_mut(&old_key)
                            && m.active_pins > 0
                        {
                            m.active_pins -= 1;
                            break;
                        }
                    }
                    if unpin_cursor >= pinned.len() {
                        break;
                    }
                }
                if self.gpu_used_bytes + bytes <= self.hw.primary_pool_bytes {
                    self.insert_into_tier_accounting(key, StorageTier::PrimaryGpu, bytes);
                }
            }
            if self.gpu_blocks.contains(&key)
                && let Some((StorageTier::PrimaryGpu, old_bytes)) =
                    self.blocks.get(&key).map(|m| (m.tier, m.bytes))
                && old_bytes != bytes
            {
                let diff = bytes as i64 - old_bytes as i64;
                if diff > 0 {
                    let extra = diff as u64;
                    while !self.evict_tier_for_bytes(StorageTier::PrimaryGpu, extra) {
                        while unpin_cursor < pinned.len() {
                            let old_key = pinned[unpin_cursor];
                            unpin_cursor += 1;
                            if old_key != key
                                && let Some(m) = self.blocks.get_mut(&old_key)
                                && m.active_pins > 0
                            {
                                m.active_pins -= 1;
                                break;
                            }
                        }
                        if unpin_cursor >= pinned.len() {
                            break;
                        }
                    }
                    if self.gpu_used_bytes + extra <= self.hw.primary_pool_bytes {
                        self.gpu_used_bytes += extra;
                    } else {
                        self.remove_from_tier_accounting(&key, StorageTier::PrimaryGpu, old_bytes);
                    }
                } else {
                    self.gpu_used_bytes = self.gpu_used_bytes.saturating_sub((-diff) as u64);
                }
                self.peak_gpu_bytes = self.peak_gpu_bytes.max(self.gpu_used_bytes);
            }
            if let Some(m) = self.blocks.get_mut(&key) {
                if self.gpu_blocks.contains(&key) {
                    m.bytes = bytes;
                    m.tier = StorageTier::PrimaryGpu;
                    m.active_pins += 1;
                } else {
                    m.tier = StorageTier::Dropped;
                }
                m.last_access_ns = self.now_ns;
                m.known_sharers = m.known_sharers.max(req.expected_sharers);
                m.multi_turn_active = req.multi_turn_active;
                m.superseded = false;
            } else {
                let inserted_gpu = self.gpu_blocks.contains(&key);
                self.blocks.insert(
                    key,
                    BlockMeta {
                        scope: req.scope,
                        prefix_seed: req.prefix_seed,
                        block_idx: idx,
                        is_gdn_anchor,
                        next_ckpt_block: next_ckpt,
                        bytes,
                        tier: if inserted_gpu {
                            StorageTier::PrimaryGpu
                        } else {
                            StorageTier::Dropped
                        },
                        clean_in_peer: false,
                        clean_in_ram: false,
                        clean_in_nvme: false,
                        last_access_ns: self.now_ns,
                        active_pins: usize::from(inserted_gpu),
                        known_sharers: req.expected_sharers.max(1),
                        multi_turn_active: req.multi_turn_active,
                        superseded: false,
                        hint_retained_until_ns: 0,
                        pending_deadline_ns: None,
                        prefetched_tag: None,
                    },
                );
                if inserted_gpu {
                    self.record_surviving_ckpt(req.scope, req.prefix_seed, idx);
                }
            }
            if self.gpu_blocks.contains(&key) {
                pinned.push(key);
            }
        }
        self.running_pinned_keys = pinned;

        let gdn_replay_ns = (gdn_replay_ms * 1e6) as u64;
        let new_prefill_ns = (new_prefill_ms * 1e6) as u64;
        let exec_dur_ns = link_delay_ns + restore_plus_step_ns + gdn_replay_ns + new_prefill_ns;
        let done_ns = self.now_ns + exec_dur_ns;
        self.gpu_compute_busy_until_ns = done_ns;

        let restore_stall_ms = (link_delay_ns + restore_stall_only_ns) as f64 / 1e6 + gdn_replay_ms;
        let ttft_ms = queue_wait_ms + (exec_dur_ns as f64 / 1e6);
        let met_slo = ttft_ms <= req.ttft_slo_ms;

        self.results.push(RequestExecResult {
            req_id,
            completion_ns: done_ns,
            ttft_ms,
            resume_stall_ms: (req.prefix_tokens > 0).then_some(restore_stall_ms),
            queue_wait_ms,
            cold_wait_ms: (req.kind == RequestKind::ColdLongContext).then_some(queue_wait_ms),
            met_slo,
        });

        self.push_event(done_ns, SimEventKind::GpuStepComplete(req_id));
    }

    fn handle_step_complete(&mut self, req_id: usize) {
        for key in self.running_pinned_keys.drain(..) {
            if let Some(m) = self.blocks.get_mut(&key) {
                m.active_pins = m.active_pins.saturating_sub(1);
                m.last_access_ns = self.now_ns;
            }
        }
        self.running_req_id = None;

        if !self.cancelled_req_ids.contains(&req_id) {
            let req = &self.trace.requests[req_id];
            let total_blocks = req.total_tokens() / self.hw.block_tokens;
            let epoch = self.pause_history.record_completion(
                req.session_id,
                req.scope,
                req.prefix_seed,
                total_blocks,
                self.now_ns,
            );

            // Schedule causal telemetry-only predictive prefetch from session pause history!
            if req.multi_turn_active
                && let PrefetchPolicy::CausalTelemetry { lead_time_ms }
                | PrefetchPolicy::CausalPlusAgentHints { lead_time_ms } = self.policy.prefetch
                && let Some(pred_pause_ns) = self.pause_history.predict_pause_ns(req.session_id)
            {
                let lead_ns = (lead_time_ms * 1e6) as u64;
                let delay_ns = pred_pause_ns.saturating_sub(lead_ns).max(10_000_000);
                self.push_event(
                    self.now_ns + delay_ns,
                    SimEventKind::CausalPrefetchTrigger {
                        session_id: req.session_id,
                        epoch,
                    },
                );
            }

            // Dual-GPU PredictiveWarmCache: proactively mirror tail/suffix blocks to Peer GPU
            // when spare peer bandwidth and space exist.
            if self.policy.peer_tier_enabled
                && self.hw.has_peer_tier()
                && self.policy.peer_retention == PeerRetentionPolicy::PredictiveWarmCache
                && req.multi_turn_active
            {
                let warm_count = total_blocks.min(32);
                let start_b = total_blocks.saturating_sub(warm_count);
                for b in start_b..total_blocks {
                    let key = self.make_block_key(req.scope, req.prefix_seed, b, 0);
                    if let Some(m) = self.blocks.get_mut(&key)
                        && !m.clean_in_peer
                        && self.peer_used_bytes + m.bytes <= self.hw.peer_pool_bytes
                    {
                        m.clean_in_peer = true;
                        self.peer_p2p_bytes_transferred += m.bytes;
                    }
                }
            }
        }

        self.try_dispatch_next();
    }

    fn finish_metrics(&mut self) -> SimulationMetrics {
        // Any remaining unaccounted prefetched blocks at simulation end count as wasted prefetch.
        for meta in self.blocks.values() {
            if let Some(tag) = meta.prefetched_tag
                && !tag.accounted
            {
                self.wasted_prefetch_bytes += tag.bytes;
                self.wasted_prefetch_joules += 1.5e-9 * tag.bytes as f64;
            }
        }

        let mut ttfts: Vec<f64> = self.results.iter().map(|r| r.ttft_ms).collect();
        let mut stalls: Vec<f64> = self
            .results
            .iter()
            .filter_map(|r| r.resume_stall_ms)
            .collect();
        let mut cold_waits: Vec<f64> = self.results.iter().filter_map(|r| r.cold_wait_ms).collect();

        let completed = self.results.len();
        let met_slo = self.results.iter().filter(|r| r.met_slo).count();
        let total_span_s = (self.now_ns.max(1) as f64) / 1e9;
        let slo_goodput_rps = met_slo as f64 / total_span_s;
        let ttft_slo_miss_rate_pct = if completed == 0 {
            0.0
        } else {
            100.0 * (completed - met_slo) as f64 / completed as f64
        };
        let max_queue_wait_ms = self
            .results
            .iter()
            .map(|r| r.queue_wait_ms)
            .fold(0.0f64, f64::max);

        let mean_ttft_ms = if completed == 0 {
            0.0
        } else {
            ttfts.iter().sum::<f64>() / completed as f64
        };

        let denom = self.total_prefix_blocks_requested.max(1) as f64;
        let recall_fault_rate_pct = 100.0 * self.recall_fault_blocks as f64 / denom;
        let gpu_hit_rate_pct = 100.0 * self.gpu_hits as f64 / denom;
        let peer_hit_rate_pct = 100.0 * self.peer_hits as f64 / denom;
        let ram_hit_rate_pct = 100.0 * self.ram_hits as f64 / denom;
        let nvme_hit_rate_pct = 100.0 * self.nvme_hits as f64 / denom;
        let prefetch_hit_rate_pct = if self.prefetch_attempts == 0 {
            0.0
        } else {
            100.0 * (self.prefetch_hits.min(self.prefetch_attempts)) as f64
                / self.prefetch_attempts as f64
        };

        let dma_transfer_joules = 1.5e-9
            * (self.pcie_bytes_transferred + self.peer_p2p_bytes_transferred) as f64
            + 2.2e-9 * self.nvme_bytes_transferred as f64;
        let peer_device_idle_joules = if self.hw.has_peer_tier() && self.policy.peer_tier_enabled {
            22.0 * total_span_s
        } else {
            0.0
        };
        let total_joules = self.active_compute_joules
            + self.recompute_joules
            + self.gpu_stall_joules
            + dma_transfer_joules
            + self.wasted_prefetch_joules
            + peer_device_idle_joules;
        let joules_per_token = total_joules / self.total_tokens_served.max(1) as f64;
        let tokens_per_joule = self.total_tokens_served as f64 / total_joules.max(1e-9);

        SimulationMetrics {
            policy_name: self.policy.name.clone(),
            hardware_name: self.hw.name.clone(),
            workload_name: self.trace.workload_id.as_str().to_string(),
            total_requests: self.trace.requests.len(),
            completed_requests: completed,
            rejected_requests: self.rejected_requests,
            cancelled_requests: self.cancelled_requests,
            ttft_p50_ms: percentile(&mut ttfts, 0.50),
            ttft_p95_ms: percentile(&mut ttfts, 0.95),
            ttft_p99_ms: percentile(&mut ttfts, 0.99),
            mean_ttft_ms,
            resume_stall_p50_ms: percentile(&mut stalls, 0.50),
            resume_stall_p95_ms: percentile(&mut stalls, 0.95),
            resume_stall_p99_ms: percentile(&mut stalls, 0.99),
            slo_goodput_rps,
            ttft_slo_miss_rate_pct,
            max_queue_wait_ms,
            cold_session_wait_p99_ms: percentile(&mut cold_waits, 0.99),
            recall_fault_rate_pct,
            gpu_hit_rate_pct,
            peer_hit_rate_pct,
            ram_hit_rate_pct,
            nvme_hit_rate_pct,
            recompute_tokens: self.recompute_tokens,
            recurrent_replay_ms: self.recurrent_replay_ms,
            pcie_bytes_transferred: self.pcie_bytes_transferred,
            nvme_bytes_transferred: self.nvme_bytes_transferred,
            nvme_bytes_read: self.nvme_bytes_read,
            nvme_io_ops: self.nvme_io_ops,
            peer_p2p_bytes_transferred: self.peer_p2p_bytes_transferred,
            prefetch_hit_rate_pct,
            wasted_prefetch_bytes: self.wasted_prefetch_bytes,
            peak_gpu_bytes: self.peak_gpu_bytes,
            peak_ram_bytes: self.peak_ram_bytes,
            peak_gpu_mib: self.peak_gpu_bytes as f64 / MIB as f64,
            peak_ram_mib: self.peak_ram_bytes as f64 / MIB as f64,
            cross_tenant_hits: self.cross_tenant_hits,
            total_tokens_served: self.total_tokens_served,
            total_joules,
            joules_per_token,
            tokens_per_joule,
            active_compute_joules: self.active_compute_joules,
            recompute_joules: self.recompute_joules,
            gpu_stall_joules: self.gpu_stall_joules,
            dma_transfer_joules,
            wasted_prefetch_joules: self.wasted_prefetch_joules,
            peer_device_idle_joules,
        }
    }
}

fn push_run(
    target: &mut Vec<(usize, u64)>,
    last_tier: &mut Option<StorageTier>,
    last_idx: &mut Option<usize>,
    tier: StorageTier,
    idx: usize,
    bytes: u64,
) {
    if *last_tier == Some(tier)
        && let Some(prev) = *last_idx
        && idx == prev + 1
        && let Some((cnt, b)) = target.last_mut()
    {
        *cnt += 1;
        *b += bytes;
        *last_idx = Some(idx);
        return;
    }
    target.push((1, bytes));
    *last_tier = Some(tier);
    *last_idx = Some(idx);
}

fn percentile(values: &mut [f64], p: f64) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    values.sort_by(|a, b| a.total_cmp(b));
    let rank = ((values.len() - 1) as f64 * p).round() as usize;
    values[rank.min(values.len() - 1)]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hardware_profiles_validate_and_match_calibrated_constants() {
        let single = HardwareProfile::single_gpu_3090();
        single.validate().expect("single_gpu_3090 valid");
        assert_eq!(single.primary_kv_blocks, 1505);
        assert_eq!(single.block_bytes, 1_392_640);
        assert_eq!(single.gdn_checkpoint_bytes, 384 * 1024);
        assert!(!single.has_peer_tier());
        assert!((single.compute_per_layer_ms() - 0.73).abs() < 1e-9);

        let dual = HardwareProfile::dual_gpu_3080_3060_p2p();
        dual.validate().expect("dual_gpu_3080_3060_p2p valid");
        assert!(dual.has_peer_tier());
        assert_eq!(dual.peer_pool_bytes, 6144 * MIB);
        assert!((dual.peer_p2p_gb_s - 12.5).abs() < 1e-9);
    }

    #[test]
    fn simulation_is_deterministic_for_identical_seed_and_policy() {
        let hw = HardwareProfile::single_gpu_3090();
        let trace = WorkloadTrace::generate(WorkloadId::W2_CodingAgents, 42);
        let policy = PolicyArm::ArmE_CombinedEngineOnly.policy();
        let m1 = run_simulation(&hw, &policy, &trace).expect("run 1");
        let m2 = run_simulation(&hw, &policy, &trace).expect("run 2");
        assert_eq!(m1, m2);
    }

    #[test]
    fn tenant_isolation_blocks_cross_tenant_hits_while_allowing_group_sharing() {
        let hw = HardwareProfile::single_gpu_3090();
        let policy = PolicyArm::ArmE_CombinedEngineOnly.policy();
        let tenant_a = TenantCacheScope::from_label("tenant-a");
        let tenant_b = TenantCacheScope::from_label("tenant-b");
        let group = TenantCacheScope::from_label("shared-group");
        let trace = WorkloadTrace {
            workload_id: WorkloadId::W2_CodingAgents,
            seed: 7,
            requests: vec![
                SimRequest {
                    req_id: 0,
                    session_id: 1,
                    tenant_index: 0,
                    scope: tenant_a,
                    arrival_ns: 0,
                    kind: RequestKind::TenantIsolationProbe,
                    prefix_seed: 999,
                    prefix_tokens: 0,
                    new_tokens: 16 * 1024,
                    branch_id: 0,
                    pre_parked_on_nvme: false,
                    ttft_slo_ms: 500.0,
                    cancel_after_ms: None,
                    expected_sharers: 1,
                    multi_turn_active: false,
                },
                SimRequest {
                    req_id: 1,
                    session_id: 2,
                    tenant_index: 1,
                    scope: tenant_b,
                    arrival_ns: 20_000_000_000,
                    kind: RequestKind::TenantIsolationProbe,
                    prefix_seed: 999,
                    prefix_tokens: 16 * 1024,
                    new_tokens: 1024,
                    branch_id: 0,
                    pre_parked_on_nvme: false,
                    ttft_slo_ms: 500.0,
                    cancel_after_ms: None,
                    expected_sharers: 1,
                    multi_turn_active: false,
                },
                SimRequest {
                    req_id: 2,
                    session_id: 3,
                    tenant_index: 0,
                    scope: group,
                    arrival_ns: 40_000_000_000,
                    kind: RequestKind::TenantIsolationProbe,
                    prefix_seed: 999,
                    prefix_tokens: 0,
                    new_tokens: 16 * 1024,
                    branch_id: 0,
                    pre_parked_on_nvme: false,
                    ttft_slo_ms: 500.0,
                    cancel_after_ms: None,
                    expected_sharers: 1,
                    multi_turn_active: false,
                },
                SimRequest {
                    req_id: 3,
                    session_id: 4,
                    tenant_index: 1,
                    scope: group,
                    arrival_ns: 60_000_000_000,
                    kind: RequestKind::TenantIsolationProbe,
                    prefix_seed: 999,
                    prefix_tokens: 16 * 1024,
                    new_tokens: 1024,
                    branch_id: 0,
                    pre_parked_on_nvme: false,
                    ttft_slo_ms: 500.0,
                    cancel_after_ms: None,
                    expected_sharers: 1,
                    multi_turn_active: false,
                },
            ],
            hints: vec![],
        };

        let m = run_simulation(&hw, &policy, &trace).expect("isolation check");
        assert_eq!(m.cross_tenant_hits, 0);
        // Request 1 misses all 128 blocks (16K), Request 3 hits all 128 blocks (50% GPU hit rate).
        assert!((m.gpu_hit_rate_pct - 50.0).abs() < 1e-6);
    }

    #[test]
    fn memory_capacity_caps_are_never_exceeded_under_heavy_pressure() {
        let trace = WorkloadTrace::generate(WorkloadId::W3_MemoryPressure, 2026);
        for hw in [
            HardwareProfile::single_gpu_3090(),
            HardwareProfile::dual_gpu_3080_3060_p2p(),
        ] {
            for arm in [
                PolicyArm::RefStateCostGdsfF16,
                PolicyArm::ArmA_ExistingLru,
                PolicyArm::ArmE_CombinedEngineOnly,
                PolicyArm::ArmF_CombinedWithAgentHints,
            ] {
                let policy = arm.policy();
                let m = run_simulation(&hw, &policy, &trace).expect("pressure run");
                assert!(
                    m.peak_gpu_bytes <= hw.primary_pool_bytes,
                    "peak_gpu_bytes {} exceeded cap {} on {} / {}",
                    m.peak_gpu_bytes,
                    hw.primary_pool_bytes,
                    hw.name,
                    policy.name
                );
                assert!(
                    m.peak_ram_bytes <= hw.ram_pool_bytes,
                    "peak_ram_bytes {} exceeded cap {} on {} / {}",
                    m.peak_ram_bytes,
                    hw.ram_pool_bytes,
                    hw.name,
                    policy.name
                );
                assert_eq!(m.cross_tenant_hits, 0);
            }
        }
    }

    #[test]
    fn arm_c_and_arm_e_are_strictly_causal_under_future_trace_perturbation() {
        let hw = HardwareProfile::single_gpu_3090();
        let cutoff_ns = 20_000_000_000u64; // 20.0 s cutoff
        let full_trace = WorkloadTrace::generate(WorkloadId::W1_MultiUserChat, 77);
        let mut truncated_trace = full_trace.clone();
        truncated_trace
            .requests
            .retain(|r| r.arrival_ns <= cutoff_ns);
        truncated_trace.hints.retain(|h| h.emit_ns <= cutoff_ns);

        for arm in [
            PolicyArm::ArmC_CostPlusPrefetch,
            PolicyArm::ArmE_CombinedEngineOnly,
        ] {
            let policy = arm.policy();
            let (_, obs_full) =
                run_simulation_with_observations(&hw, &policy, &full_trace).expect("full");
            let (_, obs_trunc) =
                run_simulation_with_observations(&hw, &policy, &truncated_trace).expect("trunc");

            let before_full: Vec<&RequestObservation> = obs_full
                .iter()
                .filter(|o| o.completion_ns <= cutoff_ns)
                .collect();
            let before_trunc: Vec<&RequestObservation> = obs_trunc
                .iter()
                .filter(|o| o.completion_ns <= cutoff_ns)
                .collect();
            assert!(!before_full.is_empty());
            assert_eq!(
                before_full,
                before_trunc,
                "non-causal divergence detected in {}",
                arm.as_str()
            );
        }
    }

    #[test]
    fn dependency_chain_replay_charges_recurrent_replay_ms_when_unbacked_or_preempted() {
        let hw = HardwareProfile::single_gpu_3090();
        let trace = WorkloadTrace::generate(WorkloadId::W3_MemoryPressure, 333);
        let m_recompute = run_simulation(&hw, &PolicyArm::RefPreemptRecomputeOnly.policy(), &trace)
            .expect("RefPreemptRecomputeOnly");
        assert!(m_recompute.recurrent_replay_ms > 0.0);
        assert!(m_recompute.recompute_tokens > 0);
    }

    #[test]
    fn cow_branch_sharing_reduces_recompute_on_non_aligned_four_way_forks() {
        let hw = HardwareProfile::single_gpu_3090();
        let scope = TenantCacheScope::from_label("fork-tenant");
        let fork_len = 64 * 1024 + 64; // non-128-aligned fork boundary
        let mut requests = vec![SimRequest {
            req_id: 0,
            session_id: 1,
            tenant_index: 0,
            scope,
            arrival_ns: 0,
            kind: RequestKind::InteractiveChat,
            prefix_seed: 4242,
            prefix_tokens: 0,
            new_tokens: fork_len,
            branch_id: 0,
            pre_parked_on_nvme: false,
            ttft_slo_ms: 500.0,
            cancel_after_ms: None,
            expected_sharers: 4,
            multi_turn_active: true,
        }];
        for b in 1..=4usize {
            requests.push(SimRequest {
                req_id: b,
                session_id: 1,
                tenant_index: 0,
                scope,
                arrival_ns: 50_000_000_000 + b as u64 * 10_000_000,
                kind: RequestKind::SubagentBranch,
                prefix_seed: 4242,
                prefix_tokens: fork_len,
                new_tokens: 4096,
                branch_id: b,
                pre_parked_on_nvme: false,
                ttft_slo_ms: 500.0,
                cancel_after_ms: None,
                expected_sharers: 4,
                multi_turn_active: false,
            });
        }
        let trace = WorkloadTrace {
            workload_id: WorkloadId::W2_CodingAgents,
            seed: 9,
            requests,
            hints: vec![],
        };

        let mut no_cow = PolicyArm::ArmB_GdnCostEviction.policy();
        no_cow.branch_sharing = BranchSharing::Disabled;
        let m_off = run_simulation(&hw, &no_cow, &trace).expect("cow off");
        let m_on =
            run_simulation(&hw, &PolicyArm::ArmB_GdnCostEviction.policy(), &trace).expect("cow on");
        assert!(m_on.recompute_tokens < m_off.recompute_tokens);
        assert!(m_on.ttft_p95_ms < m_off.ttft_p95_ms);
    }

    #[test]
    fn coalesced_superblocks_and_layer_pipelining_improve_nvme_restore() {
        let hw = HardwareProfile::single_gpu_3090();
        let scope = TenantCacheScope::from_label("cold-nvme");
        let trace = WorkloadTrace {
            workload_id: WorkloadId::W3_MemoryPressure,
            seed: 13,
            requests: vec![SimRequest {
                req_id: 0,
                session_id: 1,
                tenant_index: 0,
                scope,
                arrival_ns: 0,
                kind: RequestKind::ColdLongContext,
                prefix_seed: 777,
                prefix_tokens: 64 * 1024,
                new_tokens: 512,
                branch_id: 0,
                pre_parked_on_nvme: true,
                ttft_slo_ms: 500.0,
                cancel_after_ms: None,
                expected_sharers: 1,
                multi_turn_active: false,
            }],
            hints: vec![],
        };

        let base = PolicyArm::ArmB_GdnCostEviction.policy();
        let mut pipelined_coalesced = base.clone();
        pipelined_coalesced.restore = RestoreMode::LayerPipelined;
        pipelined_coalesced.transfer = TransferGranularity::CoalescedSuperblock { max_blocks: 8 };

        let m_base = run_simulation(&hw, &base, &trace).expect("base");
        let m_opt = run_simulation(&hw, &pipelined_coalesced, &trace).expect("opt");
        assert!(m_opt.nvme_io_ops < m_base.nvme_io_ops);
        assert!(m_opt.resume_stall_p50_ms < m_base.resume_stall_p50_ms);
    }

    #[test]
    fn adversarial_workload_exercises_cancellations_wasted_prefetch_and_bounded_cold_wait() {
        let hw = HardwareProfile::single_gpu_3090();
        let trace = WorkloadTrace::generate(WorkloadId::W4_Adversarial, 101);
        let m_arm_a =
            run_simulation(&hw, &PolicyArm::ArmA_ExistingLru.policy(), &trace).expect("ArmA W4");
        let m_arm_e = run_simulation(&hw, &PolicyArm::ArmE_CombinedEngineOnly.policy(), &trace)
            .expect("ArmE W4");
        let m_arm_f = run_simulation(
            &hw,
            &PolicyArm::ArmF_CombinedWithAgentHints.policy(),
            &trace,
        )
        .expect("ArmF W4");

        assert!(m_arm_f.cancelled_requests > 0);
        assert!(m_arm_f.wasted_prefetch_bytes > 0);
        assert!(m_arm_e.slo_goodput_rps >= m_arm_a.slo_goodput_rps);
        assert!(m_arm_e.cold_session_wait_p99_ms < 2_500.0);
    }

    #[test]
    fn honeycomb_reduces_joules_per_token_and_stall_recompute_energy_vs_baselines() {
        let hw = HardwareProfile::single_gpu_3090();
        for wid in [WorkloadId::W2_CodingAgents, WorkloadId::W3_MemoryPressure] {
            let trace = WorkloadTrace::generate(wid, 555);
            let m_recomp =
                run_simulation(&hw, &PolicyArm::RefPreemptRecomputeOnly.policy(), &trace)
                    .expect("RefPreemptRecomputeOnly");
            let m_arm_a =
                run_simulation(&hw, &PolicyArm::ArmA_ExistingLru.policy(), &trace).expect("ArmA");
            let m_arm_e = run_simulation(&hw, &PolicyArm::ArmE_CombinedEngineOnly.policy(), &trace)
                .expect("ArmE");
            let m_arm_f = run_simulation(
                &hw,
                &PolicyArm::ArmF_CombinedWithAgentHints.policy(),
                &trace,
            )
            .expect("ArmF");

            for m in [&m_recomp, &m_arm_a, &m_arm_e, &m_arm_f] {
                assert!(m.total_joules > 0.0);
                assert!(m.joules_per_token > 0.0);
                assert!(m.tokens_per_joule > 0.0);
            }

            let e_overhead_arm_a = m_arm_a.gpu_stall_joules + m_arm_a.recompute_joules;
            let e_overhead_recomp = m_recomp.gpu_stall_joules + m_recomp.recompute_joules;
            for (name, m_opt) in [("ArmE", &m_arm_e), ("ArmF", &m_arm_f)] {
                let e_overhead_opt = m_opt.gpu_stall_joules + m_opt.recompute_joules;
                assert!(
                    m_opt.joules_per_token <= m_arm_a.joules_per_token,
                    "{} joules_per_token ({:.5}) > ArmA ({:.5}) on {}",
                    name,
                    m_opt.joules_per_token,
                    m_arm_a.joules_per_token,
                    wid.as_str()
                );
                assert!(
                    m_opt.joules_per_token <= m_recomp.joules_per_token,
                    "{} joules_per_token ({:.5}) > RefPreemptRecomputeOnly ({:.5}) on {}",
                    name,
                    m_opt.joules_per_token,
                    m_recomp.joules_per_token,
                    wid.as_str()
                );
                assert!(
                    e_overhead_opt <= e_overhead_arm_a && e_overhead_opt <= e_overhead_recomp,
                    "{} stall+recompute ({:.1} J) exceeded ArmA ({:.1} J) or Recomp ({:.1} J) on {}",
                    name,
                    e_overhead_opt,
                    e_overhead_arm_a,
                    e_overhead_recomp,
                    wid.as_str()
                );
                assert!(m_opt.slo_goodput_rps >= m_arm_a.slo_goodput_rps);
            }
        }
    }

    #[test]
    fn full_eleven_arm_ablation_suite_runs_and_optionally_writes_reports() {
        let suite = run_full_ablation_suite(20261129).expect("full ablation suite");
        // 2 hardware presets * 4 workloads * 11 policy arms = 88 entries.
        assert_eq!(suite.entries.len(), 88);
        for entry in &suite.entries {
            let hw = suite
                .hardware_profiles
                .iter()
                .find(|h| h.name == entry.hardware)
                .expect("hw profile");
            assert!(
                entry.metrics.peak_gpu_bytes <= hw.primary_pool_bytes,
                "peak_gpu_bytes {} exceeded cap {} on {} / {} / {}",
                entry.metrics.peak_gpu_bytes,
                hw.primary_pool_bytes,
                entry.hardware,
                entry.workload.as_str(),
                entry.arm.as_str()
            );
            assert!(
                entry.metrics.peak_ram_bytes <= hw.ram_pool_bytes,
                "peak_ram_bytes {} exceeded cap {} on {} / {} / {}",
                entry.metrics.peak_ram_bytes,
                hw.ram_pool_bytes,
                entry.hardware,
                entry.workload.as_str(),
                entry.arm.as_str()
            );
            assert_eq!(entry.metrics.cross_tenant_hits, 0);
            assert!(entry.metrics.completed_requests > 0);
        }

        // Verify ArmE achieves positive SLO goodput across all 4 workloads and outperforms ArmA
        // and RefPreemptRecomputeOnly on CodingAgents and MemoryPressure.
        for hw_name in ["single_gpu_3090", "dual_gpu_3080_3060_p2p"] {
            for wid in WorkloadId::ALL {
                let arm_e = suite
                    .entries
                    .iter()
                    .find(|e| {
                        e.hardware == hw_name
                            && e.workload == wid
                            && e.arm == PolicyArm::ArmE_CombinedEngineOnly
                    })
                    .expect("ArmE");
                assert!(
                    arm_e.metrics.slo_goodput_rps > 0.0,
                    "expected positive ArmE slo_goodput_rps on {} / {}",
                    hw_name,
                    wid.as_str()
                );
            }
            for wid in [WorkloadId::W2_CodingAgents, WorkloadId::W3_MemoryPressure] {
                let arm_a = suite
                    .entries
                    .iter()
                    .find(|e| {
                        e.hardware == hw_name
                            && e.workload == wid
                            && e.arm == PolicyArm::ArmA_ExistingLru
                    })
                    .expect("ArmA");
                let arm_e = suite
                    .entries
                    .iter()
                    .find(|e| {
                        e.hardware == hw_name
                            && e.workload == wid
                            && e.arm == PolicyArm::ArmE_CombinedEngineOnly
                    })
                    .expect("ArmE");
                assert!(
                    arm_e.metrics.slo_goodput_rps >= arm_a.metrics.slo_goodput_rps,
                    "expected ArmE goodput ({:.2}) >= ArmA ({:.2}) on {} / {}",
                    arm_e.metrics.slo_goodput_rps,
                    arm_a.metrics.slo_goodput_rps,
                    hw_name,
                    wid.as_str()
                );
                assert!(
                    arm_e.metrics.ttft_p95_ms <= arm_a.metrics.ttft_p95_ms,
                    "expected ArmE ttft_p95 ({:.2}) <= ArmA ({:.2}) on {} / {}",
                    arm_e.metrics.ttft_p95_ms,
                    arm_a.metrics.ttft_p95_ms,
                    hw_name,
                    wid.as_str()
                );
            }
        }

        if let Ok(dir) = std::env::var("HONEYCOMB_SIM_REPORT_DIR")
            && !dir.is_empty()
        {
            suite
                .write_to_dir(Path::new(&dir))
                .expect("write ablation reports");
        }
    }
}
