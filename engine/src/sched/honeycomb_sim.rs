//! Deterministic discrete-event simulator for Honeycomb KV residency, dependency-aware GDN
//! checkpoint retention, predictive prefetching, and tier-aware SLO scheduling. The scheduling
//! spans GPU, peer GPU, host RAM, and local NVMe.
//!
//! All simulation clocks use integer nanoseconds (`u64`) and deterministic PRNG
//! sequences so ablation comparisons across hardware profiles, policy arms,
//! and workloads are bit-reproducible.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet, VecDeque};
use std::fmt::Write as _;
use std::path::Path;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::EngError;
use crate::family::mem::resource_cost::{
    ContentionState, EnergyProfile, HardwareClass, ResourceCostEstimator, StorageCalibrationInput,
    TransferChannel,
};

const MIB: u64 = 1024 * 1024;

/// Default block width in tokens (`128` tokens per logical cross-layer KV block).
pub const DEFAULT_BLOCK_TOKENS: usize = 128;
/// Default count of full-attention layers interleaved with recurrent GDN+MoE visits.
pub const DEFAULT_ATTN_LAYERS: usize = 10;
/// Calibrated `Int8G32` KV footprint per token across all 10 attention layers (`10,880` B/token).
pub const DEFAULT_KV_BYTES_PER_TOKEN: u64 = 10_880;
/// Per-layer KV payload bytes for one `128`-token block (`136 KiB` = `139,264` B).
pub const DEFAULT_PER_LAYER_BLOCK_BYTES: u64 = 139_264;
/// Cross-layer logical KV block payload bytes (`128 * 10_880 = 1,392,640 B`, `1.328125 MiB`).
pub const DEFAULT_KV_BYTES_PER_BLOCK: u64 =
    DEFAULT_BLOCK_TOKENS as u64 * DEFAULT_KV_BYTES_PER_TOKEN;
/// Cross-layer logical block payload bytes (`10 * 139_264 = 1,392,640 B`).
pub const DEFAULT_BLOCK_BYTES: u64 = DEFAULT_KV_BYTES_PER_BLOCK;
/// Exact `f32` recurrent GDN + conv snapshot size across 30 DeltaNet layers:
/// `30 * (8192 * 3 + 32 * 128 * 128) * 4 = 65,863,680 B` (`62.8125 MiB`).
pub const DEFAULT_GDN_CHECKPOINT_BYTES: u64 = 65_863_680;
/// Default Semantic GDN Anchor RAM budget (`512 MiB` = `536,870,912 B`, holding `8` exact anchors).
pub const DEFAULT_GDN_ANCHOR_BUDGET_BYTES: u64 = 512 * MIB;
/// Calibrated RTX 3090 `CellPool` capacity (`253,271` cells after weights/arenas).
pub const DEFAULT_CELL_POOL_TOTAL_CELLS: usize = 253_271;
/// Initial cell lease per active `PooledSessions` slot (`1,024` cells).
pub const DEFAULT_INITIAL_SESSION_CELLS: usize = 1_024;
/// Maximum concurrent active slots in `PooledSessions` on RTX 3090.
pub const DEFAULT_MAX_SEQS: usize = 8;

/// Semantic boundary kind for budgeted recurrent GDN anchors.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum SemanticAnchorKind {
    Root,
    TurnPreThink,
    PostDecode,
    Fork,
}

/// Cryptographic scope digest binding prefix and block lookups to one tenant or
/// explicitly shared tenant group.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct TenantCacheScope(pub [u8; 32]);

impl TenantCacheScope {
    /// Shared global scope used only with `tenant_isolation_enforced == false`.
    pub const GLOBAL: Self = Self([0u8; 32]);

    /// Derives a deterministic `TenantCacheScope` from a tenant or group label via SHA-256.
    pub fn from_label(label: &str) -> Self {
        let mut hasher = Sha256::new();
        hasher.update(b"fifi-tenant-scope-v1:");
        hasher.update(label.as_bytes());
        Self(hasher.finalize().into())
    }

    /// Returns `self` for enforced isolation, or [`Self::GLOBAL`] for enabled cross-tenant sharing.
    pub fn effective(self, tenant_isolation_enforced: bool) -> Self {
        if tenant_isolation_enforced {
            self
        } else {
            Self::GLOBAL
        }
    }
}

/// Content-addressed lookup key pairing tenant isolation with a rolling causal prefix
/// and recurrent-basis digest. Dirty versions are tracked separately from [`BlockKey`].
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

    fn zero_basis() -> [u64; 4] {
        [
            0x6a09_e667_f3bc_c908,
            0xbb67_ae85_84ca_a73b,
            0x3c6e_f372_fe94_f82b,
            0xa54f_f53a_5f1d_36f1,
        ]
    }

    fn zero_chain() -> [u64; 4] {
        [
            0x510e_527f_ade6_82d1,
            0x9b05_688c_2b3e_6c1f,
            0x1f83_d9ab_fb41_bd6b,
            0x5be0_cd19_137e_2179,
        ]
    }

    /// Advances the rolling prefix chain and recurrent-state basis across one `128`-token block
    /// and returns `(BlockKey, next_chain, next_basis)`.
    pub fn compute_causal(
        scope: TenantCacheScope,
        tenant_isolation_enforced: bool,
        prefix_seed: u64,
        block_index: usize,
        branch_salt: u64,
        prev_chain: [u64; 4],
        prev_basis: [u64; 4],
    ) -> (Self, [u64; 4], [u64; 4]) {
        let eff_scope = scope.effective(tenant_isolation_enforced);
        let salt_mix =
            prefix_seed ^ ((block_index as u64).rotate_left(17)) ^ branch_salt.rotate_left(41);
        let c0 = Self::splitmix64(prev_chain[0] ^ salt_mix ^ 0x1111_1111_1111_1111);
        let c1 = Self::splitmix64(prev_chain[1] ^ c0 ^ 0x2222_2222_2222_2222);
        let c2 = Self::splitmix64(prev_chain[2] ^ c1 ^ 0x3333_3333_3333_3333);
        let c3 = Self::splitmix64(prev_chain[3] ^ c2 ^ 0x4444_4444_4444_4444);
        let next_chain = [c0, c1, c2, c3];

        let b0 = Self::splitmix64(prev_basis[0] ^ c0 ^ 0x5555_5555_5555_5555);
        let b1 = Self::splitmix64(prev_basis[1] ^ c1 ^ 0x6666_6666_6666_6666);
        let b2 = Self::splitmix64(prev_basis[2] ^ c2 ^ 0x7777_7777_7777_7777);
        let b3 = Self::splitmix64(prev_basis[3] ^ c3 ^ 0x8888_8888_8888_8888);
        let next_basis = [b0, b1, b2, b3];

        let mut content_digest = [0u8; 32];
        content_digest[0..8].copy_from_slice(&(c0 ^ b0).to_le_bytes());
        content_digest[8..16].copy_from_slice(&(c1 ^ b1).to_le_bytes());
        content_digest[16..24].copy_from_slice(&(c2 ^ b2).to_le_bytes());
        content_digest[24..32].copy_from_slice(&(c3 ^ b3).to_le_bytes());
        (
            Self {
                scope: eff_scope,
                content_digest,
            },
            next_chain,
            next_basis,
        )
    }

    /// Convenience constructor deriving a standalone block key (honoring `tenant_isolation_enforced`).
    pub fn compute_with_isolation(
        scope: TenantCacheScope,
        tenant_isolation_enforced: bool,
        prefix_seed: u64,
        block_index: usize,
        branch_salt: u64,
    ) -> Self {
        Self::compute_causal(
            scope,
            tenant_isolation_enforced,
            prefix_seed,
            block_index,
            branch_salt,
            Self::zero_chain(),
            Self::zero_basis(),
        )
        .0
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
    pub kv_bytes_per_token: u64,
    pub per_layer_block_bytes: u64,
    pub block_bytes: u64,
    pub gdn_checkpoint_bytes: u64,
    pub cell_pool_total_cells: usize,
    pub initial_session_cells: usize,
    pub max_seqs: usize,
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
    pub nvme_write_gb_s: f64,
    pub nvme_extent_setup_us: f64,
    pub nvme_uncoalesced_setup_us: f64,
    pub prefill_tok_s: f64,
    pub gdn_replay_tok_s: f64,
    pub decode_step_ms: f64,
    pub idle_power_w: f64,
    pub downclock_tail_power_w: f64,
    pub downclock_lag_s: f64,
    pub decode_power_w: f64,
    pub prefill_power_w: f64,
    pub stall_power_w: f64,
}

impl HardwareProfile {
    /// Calibrated single RTX 3090 preset (`24 GiB`, Qwen3.6-35B-A3B `Int8G32`,
    /// `253,271` `CellPool` cells, `3,200 MiB` Host RAM, `65,536 MiB` local NVMe).
    pub fn single_gpu_3090() -> Self {
        let primary_pool_bytes = DEFAULT_CELL_POOL_TOTAL_CELLS as u64 * DEFAULT_KV_BYTES_PER_TOKEN;
        let primary_kv_blocks = DEFAULT_CELL_POOL_TOTAL_CELLS / DEFAULT_BLOCK_TOKENS;
        let ram_pool_bytes = 3200 * MIB;
        let ram_kv_blocks = (ram_pool_bytes / DEFAULT_BLOCK_BYTES) as usize;
        Self {
            name: "single_gpu_3090".to_string(),
            block_tokens: DEFAULT_BLOCK_TOKENS,
            attn_layers: DEFAULT_ATTN_LAYERS,
            kv_bytes_per_token: DEFAULT_KV_BYTES_PER_TOKEN,
            per_layer_block_bytes: DEFAULT_PER_LAYER_BLOCK_BYTES,
            block_bytes: DEFAULT_BLOCK_BYTES,
            gdn_checkpoint_bytes: DEFAULT_GDN_CHECKPOINT_BYTES,
            cell_pool_total_cells: DEFAULT_CELL_POOL_TOTAL_CELLS,
            initial_session_cells: DEFAULT_INITIAL_SESSION_CELLS,
            max_seqs: DEFAULT_MAX_SEQS,
            primary_pool_bytes,
            primary_kv_blocks,
            peer_pool_bytes: 0,
            peer_kv_blocks: 0,
            ram_pool_bytes,
            ram_kv_blocks,
            nvme_pool_bytes: 65536 * MIB,
            nvme_kv_blocks: 48000,
            staging_slots: 32,
            pcie_h2d_gb_s: 18.5,
            pcie_dma_setup_us: 12.0,
            peer_p2p_gb_s: 0.0,
            peer_event_setup_us: 0.0,
            nvme_seq_gb_s: 3.2,
            nvme_write_gb_s: 2.4,
            nvme_extent_setup_us: 220.0,
            nvme_uncoalesced_setup_us: 95.0,
            prefill_tok_s: 4500.0,
            gdn_replay_tok_s: 5200.0,
            decode_step_ms: 7.62,
            idle_power_w: 109.5,
            downclock_tail_power_w: 185.0,
            downclock_lag_s: 18.5,
            decode_power_w: 285.0,
            prefill_power_w: 316.0,
            stall_power_w: 185.0,
        }
    }

    /// Calibrated dual-GPU preset: RTX 3080 (`1,024 MiB` primary KV) + RTX 3060
    /// (`6,144 MiB` peer KV tier over PCIe P2P at `12.5 GB/s` and `18 us` event wait).
    pub fn dual_gpu_3080_3060_p2p() -> Self {
        let primary_pool_bytes = 1024 * MIB;
        let primary_kv_blocks = (primary_pool_bytes / DEFAULT_BLOCK_BYTES) as usize;
        let cell_pool_total_cells = primary_kv_blocks * DEFAULT_BLOCK_TOKENS;
        let ram_pool_bytes = 3200 * MIB;
        let ram_kv_blocks = (ram_pool_bytes / DEFAULT_BLOCK_BYTES) as usize;
        Self {
            name: "dual_gpu_3080_3060_p2p".to_string(),
            block_tokens: DEFAULT_BLOCK_TOKENS,
            attn_layers: DEFAULT_ATTN_LAYERS,
            kv_bytes_per_token: DEFAULT_KV_BYTES_PER_TOKEN,
            per_layer_block_bytes: DEFAULT_PER_LAYER_BLOCK_BYTES,
            block_bytes: DEFAULT_BLOCK_BYTES,
            gdn_checkpoint_bytes: DEFAULT_GDN_CHECKPOINT_BYTES,
            cell_pool_total_cells,
            initial_session_cells: DEFAULT_INITIAL_SESSION_CELLS,
            max_seqs: DEFAULT_MAX_SEQS,
            primary_pool_bytes,
            primary_kv_blocks,
            peer_pool_bytes: 6144 * MIB,
            peer_kv_blocks: 4515,
            ram_pool_bytes,
            ram_kv_blocks,
            nvme_pool_bytes: 65536 * MIB,
            nvme_kv_blocks: 48000,
            staging_slots: 32,
            pcie_h2d_gb_s: 11.0,
            pcie_dma_setup_us: 18.0,
            peer_p2p_gb_s: 12.5,
            peer_event_setup_us: 18.0,
            nvme_seq_gb_s: 3.2,
            nvme_write_gb_s: 2.4,
            nvme_extent_setup_us: 220.0,
            nvme_uncoalesced_setup_us: 95.0,
            prefill_tok_s: 4500.0,
            gdn_replay_tok_s: 5200.0,
            decode_step_ms: 7.62,
            idle_power_w: 109.5,
            downclock_tail_power_w: 185.0,
            downclock_lag_s: 18.5,
            decode_power_w: 285.0,
            prefill_power_w: 316.0,
            stall_power_w: 185.0,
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
        if self.primary_pool_bytes < self.block_bytes
            || self.primary_kv_blocks == 0
            || self.cell_pool_total_cells < self.block_tokens
            || self.initial_session_cells == 0
            || self.max_seqs == 0
        {
            return Err(EngError::BadRequest(
                "HardwareProfile requires positive GPU KV pool, CellPool cells, and max_seqs"
                    .into(),
            ));
        }
        if self.ram_pool_bytes < self.block_bytes || self.staging_slots == 0 {
            return Err(EngError::BadRequest(
                "HardwareProfile requires positive RAM pool and staging slots".into(),
            ));
        }
        if self.pcie_h2d_gb_s <= 0.0
            || self.nvme_seq_gb_s <= 0.0
            || self.nvme_write_gb_s <= 0.0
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

    /// Compute window per full-attention layer (`decode_step_ms / attn_layers`, `0.762 ms` default).
    pub fn compute_per_layer_ms(&self) -> f64 {
        self.decode_step_ms / self.attn_layers as f64
    }

    /// Calibrated batched decode step duration (ms) for `batch_size` concurrent active rows.
    /// Fitted to RTX 3090 measurements (`7.62 ms @ B=1`, `~12.2 ms @ B=2`, `~21.3 ms @ B=4`, `~39.6 ms @ B=8`).
    pub fn batched_decode_step_ms(&self, batch_size: usize, kv_footprint_scale: u64) -> f64 {
        let b = batch_size.max(1) as f64;
        let kv_scale = 1.0 + 0.25 * (kv_footprint_scale.saturating_sub(1)) as f64;
        self.decode_step_ms * kv_scale * (1.0 + 0.60 * (b - 1.0))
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

    fn kv_block_bytes(&self, kv_footprint_scale: u64) -> u64 {
        self.block_bytes * kv_footprint_scale.max(1)
    }
}

/// Victim selection policy for a tier that exceeds its capacity.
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
    /// Reactive restoration only for a request that starts executing.
    Off,
    /// Enqueue-time storage prefetch only (starts on queue arrival, never prior to enqueue).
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
    /// Branches share the immutable full prefix blocks + fork GDN checkpoint. Each branch copies
    /// only the partial tail block (`fork_len % 128 != 0`).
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
    /// Populate Peer GPU only on block eviction from Primary GPU.
    ReactiveDemote,
    /// Keep warm paused/shared suffix & branch blocks cached in Peer GPU. The policy requires spare
    /// room in Peer GPU.
    PredictiveWarmCache,
}

/// Pressure-aware hysteresis and idle-timeout thresholds governing physical session parking.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PressureHysteresisConfig {
    /// Lower `CellPool` utilization threshold (`0.0..high_watermark`) clearing pressure mode.
    pub low_watermark: f64,
    /// Upper `CellPool` utilization threshold (`low_watermark..=1.0`) entering pressure mode.
    pub high_watermark: f64,
    /// Maximum duration (ms) an idle session stays resident in VRAM without pressure.
    pub idle_timeout_ms: f64,
}

impl Default for PressureHysteresisConfig {
    fn default() -> Self {
        Self {
            low_watermark: 0.70,
            high_watermark: 0.85,
            idle_timeout_ms: 15_000.0,
        }
    }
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
                gdn_anchor_budget_bytes: DEFAULT_GDN_ANCHOR_BUDGET_BYTES,
                session_parking_enabled: false,
                monolithic_prefix_store: false,
                pressure_hysteresis: None,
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
                gdn_anchor_budget_bytes: 0,
                session_parking_enabled: false,
                monolithic_prefix_store: false,
                pressure_hysteresis: None,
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
                gdn_anchor_budget_bytes: DEFAULT_GDN_ANCHOR_BUDGET_BYTES,
                session_parking_enabled: true,
                monolithic_prefix_store: false,
                pressure_hysteresis: None,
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
                gdn_anchor_budget_bytes: DEFAULT_GDN_ANCHOR_BUDGET_BYTES,
                session_parking_enabled: true,
                monolithic_prefix_store: false,
                pressure_hysteresis: None,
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
                gdn_anchor_budget_bytes: DEFAULT_GDN_ANCHOR_BUDGET_BYTES,
                session_parking_enabled: true,
                monolithic_prefix_store: false,
                pressure_hysteresis: None,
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
                peer_tier_enabled: false,
                ram_offload_enabled: true,
                nvme_offload_enabled: false,
                whole_slot_idle_ram_park: false,
                kv_footprint_scale: 1,
                gdn_anchor_budget_bytes: 0,
                session_parking_enabled: false,
                monolithic_prefix_store: true,
                pressure_hysteresis: None,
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
                gdn_anchor_budget_bytes: DEFAULT_GDN_ANCHOR_BUDGET_BYTES,
                session_parking_enabled: true,
                monolithic_prefix_store: false,
                pressure_hysteresis: None,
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
                gdn_anchor_budget_bytes: DEFAULT_GDN_ANCHOR_BUDGET_BYTES,
                session_parking_enabled: true,
                monolithic_prefix_store: false,
                pressure_hysteresis: None,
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
                gdn_anchor_budget_bytes: DEFAULT_GDN_ANCHOR_BUDGET_BYTES,
                session_parking_enabled: true,
                monolithic_prefix_store: false,
                pressure_hysteresis: None,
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
                gdn_anchor_budget_bytes: DEFAULT_GDN_ANCHOR_BUDGET_BYTES,
                session_parking_enabled: true,
                monolithic_prefix_store: false,
                pressure_hysteresis: None,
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
                gdn_anchor_budget_bytes: DEFAULT_GDN_ANCHOR_BUDGET_BYTES,
                session_parking_enabled: true,
                monolithic_prefix_store: false,
                pressure_hysteresis: None,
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
    pub gdn_anchor_budget_bytes: u64,
    pub session_parking_enabled: bool,
    pub monolithic_prefix_store: bool,
    #[serde(default)]
    pub pressure_hysteresis: Option<PressureHysteresisConfig>,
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
    /// Optional shared root/system prefix seed preceding session-specific tokens.
    #[serde(default)]
    pub shared_prefix_seed: Option<u64>,
    /// Length in tokens of the shared root/system prefix (`0` for an absent prefix).
    #[serde(default)]
    pub shared_prefix_tokens: usize,
}

impl SimRequest {
    fn total_tokens(&self) -> usize {
        self.prefix_tokens + self.new_tokens
    }

    fn decode_steps(&self) -> usize {
        (self.new_tokens / 8).clamp(8, 32)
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

    /// `W1_MultiUserChat`: 16 conversations with realistic `4K–8K` capacity-safe contexts,
    /// a shared `4,224`-token system prefix per tenant, and intermittent tool-wait inactivity.
    pub fn w1_multi_user_chat(seed: u64) -> Self {
        let mut rng = DeterministicRng::new(seed ^ 0x1111_2222);
        let scopes = tenant_scopes();
        let mut requests = Vec::new();
        let mut hints = Vec::new();
        let mut req_id = 0usize;
        let mut hint_id = 0usize;
        let shared_root_tokens = 4_224usize;

        for conv in 0..16usize {
            let tenant_idx = conv % 3;
            let scope = scopes[tenant_idx];
            let shared_seed = 0x10_CAFE + tenant_idx as u64;
            let prefix_seed = 0x10_0000 + conv as u64;
            let mut t_ms = (conv as u64) * 6_000 + rng.range_u64(0, 400);
            let body_tokens = rng.range_usize(1, 4) * 1024;
            let mut ctx_tokens = shared_root_tokens + body_tokens;
            let turns = 6usize;

            for turn in 0..turns {
                let (prefix_tokens, new_tokens, ttft_slo_ms) = if turn == 0 {
                    if conv < 3 {
                        (0, ctx_tokens, 3_000.0)
                    } else {
                        (shared_root_tokens, body_tokens, 3_000.0)
                    }
                } else {
                    let delta = rng.range_usize(192, 384);
                    let p = ctx_tokens;
                    ctx_tokens = (ctx_tokens + delta).min(128 * 1024);
                    (p, delta, 500.0)
                };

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
                    new_tokens,
                    branch_id: 0,
                    pre_parked_on_nvme: false,
                    ttft_slo_ms,
                    cancel_after_ms: None,
                    expected_sharers: if turn == 0 && conv < 3 { 5 } else { 1 },
                    multi_turn_active: turn + 1 < turns,
                    shared_prefix_seed: Some(shared_seed),
                    shared_prefix_tokens: shared_root_tokens,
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

    /// `W2_CodingAgents`: 12 coding sessions with `16K–40K` repository contexts,
    /// tool-call pauses, 4-way subagent forks (`fork_len % 128 != 0`), and tenant isolation probes.
    pub fn w2_coding_agents(seed: u64) -> Self {
        let mut rng = DeterministicRng::new(seed ^ 0x3333_4444);
        let scopes = tenant_scopes();
        let shared_group = TenantCacheScope::from_label("shared-engineering-group");
        let mut requests = Vec::new();
        let mut hints = Vec::new();
        let mut req_id = 0usize;
        let mut hint_id = 0usize;

        // 12 concurrent multi-turn coding sessions (`8K–20K` growing contexts with tool-call pauses).
        for sess in 0..12usize {
            let tenant_idx = sess % 3;
            let scope = scopes[tenant_idx];
            let prefix_seed = 0x20_0000 + sess as u64;
            let mut t_ms = (sess as u64) * 8_000 + rng.range_u64(0, 400);
            let base_ctx = (8 + (sess % 4) * 4) * 1024;
            let turns = 4usize;
            let mut cur_ctx = base_ctx;

            for idx in 0..turns {
                let step_tokens = rng.range_usize(192, 384);
                let (prefix_tokens, new_tokens, ttft_slo_ms) = if idx == 0 {
                    cur_ctx += step_tokens;
                    (0, cur_ctx, 8_000.0)
                } else {
                    let p = cur_ctx;
                    cur_ctx += step_tokens;
                    (p, step_tokens, 500.0)
                };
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
                    pre_parked_on_nvme: false,
                    ttft_slo_ms,
                    cancel_after_ms: None,
                    expected_sharers: 1,
                    multi_turn_active: idx + 1 < turns,
                    shared_prefix_seed: None,
                    shared_prefix_tokens: 0,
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

        // 8 bursts of 4-way subagent forks from `16K–32K` shared repo prefixes
        // with non-block-aligned fork length (`fork_len % 128 != 0`, e.g., +64 tokens).
        for burst in 0..8usize {
            let tenant_idx = burst % 3;
            let scope = scopes[tenant_idx];
            let sess = 100 + burst;
            let prefix_seed = 0x30_0000 + burst as u64;
            let trunk_ms = 98_000 + (burst as u64) * 14_000;
            let fork_len = (16 + (burst % 3) * 8) * 1024 + 64; // % 128 == 64

            requests.push(SimRequest {
                req_id,
                session_id: sess,
                tenant_index: tenant_idx,
                scope,
                arrival_ns: trunk_ms * 1_000_000,
                kind: RequestKind::InteractiveChat,
                prefix_seed,
                prefix_tokens: 0,
                new_tokens: fork_len,
                branch_id: 0,
                pre_parked_on_nvme: false,
                ttft_slo_ms: 10_000.0,
                cancel_after_ms: None,
                expected_sharers: 4,
                multi_turn_active: true,
                shared_prefix_seed: None,
                shared_prefix_tokens: 0,
            });
            req_id += 1;

            let fork_delay_ms = rng.range_u64(7_500, 9_500);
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
                    shared_prefix_seed: None,
                    shared_prefix_tokens: 0,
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
                arrival_ns: (215_000 + (i as u64) * 2_500) * 1_000_000,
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
                shared_prefix_seed: None,
                shared_prefix_tokens: 0,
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
                shared_prefix_seed: None,
                shared_prefix_tokens: 0,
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
                    shared_prefix_seed: None,
                    shared_prefix_tokens: 0,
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
                shared_prefix_seed: None,
                shared_prefix_tokens: 0,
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
                shared_prefix_seed: None,
                shared_prefix_tokens: 0,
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
                    shared_prefix_seed: None,
                    shared_prefix_tokens: 0,
                });
                req_id += 1;
            }
        }

        // Cold NVMe 128K–192K sessions spaced 4.5 s apart competing with fast 24K hot turns
        // (`new_tokens = 256`) to stress bounded cold-session starvation (`cold_session_wait_p99_ms`).
        for cold in 0..8usize {
            let tenant_idx = cold % 3;
            let scope = scopes[tenant_idx];
            let cold_ms = 180_000 + (cold as u64) * 4_500;
            requests.push(SimRequest {
                req_id,
                session_id: 700 + cold,
                tenant_index: tenant_idx,
                scope,
                arrival_ns: cold_ms * 1_000_000,
                kind: RequestKind::ColdLongContext,
                prefix_seed: 0x90_0000 + cold as u64,
                prefix_tokens: rng.range_usize(128, 192) * 1024,
                new_tokens: 256,
                branch_id: 0,
                pre_parked_on_nvme: true,
                ttft_slo_ms: 2_500.0,
                cancel_after_ms: None,
                expected_sharers: 1,
                multi_turn_active: false,
                shared_prefix_seed: None,
                shared_prefix_tokens: 0,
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
                shared_prefix_seed: None,
                shared_prefix_tokens: 0,
            });
            req_id += 1;
        }

        finalize_trace(WorkloadId::W4_Adversarial, seed, requests, hints)
    }

    /// Generates a synthetic multi-user calibration trace mirroring the `capacity_safe`
    /// (`memory_pressure == false`) or `memory_pressure` (`memory_pressure == true`)
    /// RTX 3090 regime across `concurrency` (`4`, `8`, `16`) clients.
    pub fn calibration_multiuser(memory_pressure: bool, concurrency: usize, seed: u64) -> Self {
        let mut rng = DeterministicRng::new(seed ^ 0xCA11_B4A7);
        let scopes = tenant_scopes();
        let mut requests = Vec::new();
        let mut hints = Vec::new();
        let mut req_id = 0usize;

        let clients = concurrency.max(4);
        let ttft_slo_ms = if memory_pressure { 12_000.0 } else { 3_000.0 };
        let shared_root_seed = 0xCAFE_0001u64;
        let shared_root_tokens = 4_224usize;

        for (hint_id, client) in (0..clients).enumerate() {
            let tenant_idx = client % 3;
            let scope = scopes[tenant_idx];
            let sess_id = 1000 + client;
            let base_arr_ms = (client as u64) * 35 + rng.range_u64(0, 20);
            let client_seed = 0xB0_0000 + client as u64;

            // Turn 1: shared system root + client-unique body (`~26K` under pressure, `~4.8K` safe)
            let body_tokens = if memory_pressure {
                rng.range_usize(20, 26) * 1024
            } else {
                rng.range_usize(512, 1024)
            };
            let turn1_prefix = shared_root_tokens;
            let turn1_total = turn1_prefix + body_tokens;

            requests.push(SimRequest {
                req_id,
                session_id: sess_id,
                tenant_index: tenant_idx,
                scope,
                arrival_ns: base_arr_ms * 1_000_000,
                kind: RequestKind::InteractiveChat,
                prefix_seed: client_seed,
                prefix_tokens: if client == 0 { 0 } else { turn1_prefix },
                new_tokens: if client == 0 {
                    turn1_total
                } else {
                    body_tokens
                },
                branch_id: 0,
                pre_parked_on_nvme: false,
                ttft_slo_ms,
                cancel_after_ms: None,
                expected_sharers: if client == 0 { clients } else { 1 },
                multi_turn_active: true,
                shared_prefix_seed: Some(shared_root_seed),
                shared_prefix_tokens: shared_root_tokens,
            });
            req_id += 1;

            // Turn 2: follow-up / tool-return resuming the client's full Turn 1 context.
            let pause_ms = if memory_pressure {
                2_200 + (client as u64) * 120
            } else {
                900 + (client as u64) * 80
            };
            hints.push(AgentRuntimeHint {
                hint_id,
                emit_ns: (base_arr_ms + 30) * 1_000_000,
                session_id: sess_id,
                scope,
                prefix_seed: client_seed,
                prefix_tokens: turn1_total,
                event: AgentHintEvent::ToolWait,
                expected_resume_ms: pause_ms as f64,
                retain_prefix: true,
                branch_count: 1,
            });

            requests.push(SimRequest {
                req_id,
                session_id: sess_id,
                tenant_index: tenant_idx,
                scope,
                arrival_ns: (base_arr_ms + pause_ms) * 1_000_000,
                kind: RequestKind::MultiTurnResume,
                prefix_seed: client_seed,
                prefix_tokens: turn1_total,
                new_tokens: 256,
                branch_id: 0,
                pre_parked_on_nvme: false,
                ttft_slo_ms,
                cancel_after_ms: None,
                expected_sharers: 1,
                multi_turn_active: false,
                shared_prefix_seed: Some(shared_root_seed),
                shared_prefix_tokens: shared_root_tokens,
            });
            req_id += 1;
        }

        // One cancelled turn + cold recovery per wave of 4 clients.
        for g in 0..(clients / 4).max(1) {
            let tenant_idx = g % 3;
            let scope = scopes[tenant_idx];
            let cold_tokens = if memory_pressure { 28 * 1024 } else { 4096 };
            requests.push(SimRequest {
                req_id,
                session_id: 2000 + g,
                tenant_index: tenant_idx,
                scope,
                arrival_ns: (150 + (g as u64) * 100) * 1_000_000,
                kind: RequestKind::InteractiveChat,
                prefix_seed: 0xC0_0000 + g as u64,
                prefix_tokens: 0,
                new_tokens: cold_tokens,
                branch_id: 0,
                pre_parked_on_nvme: false,
                ttft_slo_ms,
                cancel_after_ms: Some(15.0),
                expected_sharers: 1,
                multi_turn_active: false,
                shared_prefix_seed: None,
                shared_prefix_tokens: 0,
            });
            req_id += 1;
        }

        let wid = if memory_pressure {
            WorkloadId::W3_MemoryPressure
        } else {
            WorkloadId::W1_MultiUserChat
        };
        finalize_trace(wid, seed, requests, hints)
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
    pub joules_per_completed_tok: f64,
    pub joules_per_timely_tok: f64,
    pub tokens_per_joule: f64,
    pub active_compute_joules: f64,
    pub recompute_joules: f64,
    pub gpu_stall_joules: f64,
    pub idle_tail_joules: f64,
    pub loaded_idle_joules: f64,
    pub dma_transfer_joules: f64,
    pub wasted_prefetch_joules: f64,
    pub peer_device_idle_joules: f64,
    pub reclaimed_cells_total: u64,
    pub dedup_blocks_reused: u64,
    pub nvme_write_amplification: f64,
    pub deferred_alloc_failures: u64,
}

const CELL_GRANULE: usize = 1024;

fn grow_target(current: usize, needed: usize, ceiling: usize) -> usize {
    let wanted = needed.max(current.saturating_add(current / 2));
    wanted
        .div_ceil(CELL_GRANULE)
        .saturating_mul(CELL_GRANULE)
        .min(ceiling)
        .max(needed.min(ceiling))
}

#[derive(Clone, Debug)]
struct BlockMeta {
    scope: TenantCacheScope,
    raw_scope: TenantCacheScope,
    prefix_seed: u64,
    block_idx: usize,
    bytes: u64,
    tier: StorageTier,
    clean_in_peer: bool,
    clean_in_ram: bool,
    clean_in_nvme: bool,
    dirty: bool,
    dirty_version: u64,
    last_access_ns: u64,
    active_pins: usize,
    known_sharers: usize,
    multi_turn_active: bool,
    superseded: bool,
    hint_retained_until_ns: u64,
    pending_deadline_ns: Option<u64>,
    prefetched_tag: Option<PrefetchTag>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
struct AnchorKey {
    scope: TenantCacheScope,
    block_digest: [u8; 32],
    token_pos: usize,
}

#[derive(Clone, Debug)]
struct GdnAnchorMeta {
    kind: SemanticAnchorKind,
    token_pos: usize,
    bytes: u64,
    tier: StorageTier,
    last_access_ns: u64,
    known_sharers: usize,
    multi_turn_active: bool,
    superseded: bool,
    clean_in_nvme: bool,
}

#[derive(Clone, Debug)]
struct MonolithicSnapshot {
    scope: TenantCacheScope,
    prefix_seed: u64,
    branch_id: usize,
    token_pos: usize,
    bytes: u64,
    last_access_ns: u64,
    is_root: bool,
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
    IdleSlotTimeout { last_used_ns: u64 },
    FirstTokenComplete(usize),
    BatchedDecodeComplete,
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
    completed_tokens: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SlotPhase {
    Prefilling,
    Decoding,
    WaitingGrowth,
}

#[derive(Clone, Debug)]
struct ActiveSlot {
    req_id: usize,
    effective_scope: TenantCacheScope,
    prefix_seed: u64,
    branch_id: usize,
    prompt_tokens: usize,
    cells_leased: usize,
    remaining_decode_steps: usize,
    phase: SlotPhase,
    pinned_keys: Vec<BlockKey>,
    all_keys: Vec<(usize, BlockKey, bool)>,
    shared_root_key: Option<(usize, BlockKey)>,
    fork_key: Option<(usize, BlockKey)>,
    pre_think_key: Option<(usize, BlockKey)>,
    post_decode_key: Option<(usize, BlockKey)>,
    decode_tokens_total: usize,
}

#[derive(Clone, Debug)]
struct IdleSlot {
    effective_scope: TenantCacheScope,
    prefix_seed: u64,
    branch_id: usize,
    tokens_held: usize,
    cells_leased: usize,
    last_used_ns: u64,
    pinned_keys: Vec<BlockKey>,
    all_keys: Vec<(usize, BlockKey, bool)>,
}

struct BlockDesc {
    block_idx: usize,
    key: BlockKey,
    is_newly_generated: bool,
}

struct PrefixKeySpec {
    scope: TenantCacheScope,
    prefix_seed: u64,
    shared_prefix_seed: Option<u64>,
    shared_prefix_tokens: usize,
    full_prefix_blocks: usize,
    total_blocks: usize,
    branch_id: usize,
}

#[derive(Clone, Copy)]
struct LastSessionPrefix {
    scope: TenantCacheScope,
    prefix_seed: u64,
    shared_prefix_seed: Option<u64>,
    shared_prefix_tokens: usize,
    total_blocks: usize,
}

/// Causal per-session pause-duration history tracker.
#[derive(Default)]
struct SessionPauseHistory {
    last_done_ns_by_session: HashMap<usize, u64>,
    observed_pauses_ns_by_session: HashMap<usize, VecDeque<u64>>,
    global_observed_pauses_ns: VecDeque<u64>,
    session_gen: HashMap<usize, u64>,
    last_prefix_by_session: HashMap<usize, LastSessionPrefix>,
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
        prefix: LastSessionPrefix,
        now_ns: u64,
    ) -> u64 {
        self.last_done_ns_by_session.insert(session_id, now_ns);
        self.last_prefix_by_session.insert(session_id, prefix);
        let epoch = self.session_gen.entry(session_id).or_insert(0);
        *epoch += 1;
        *epoch
    }

    /// For enough history of this session or globally, returns a strictly causal
    /// lower-quartile/median pause prediction in ns.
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
        Some(sorted[(sorted.len() * 2) / 5])
    }
}

/// Core discrete-event Honeycomb simulator state.
struct Simulator<'a> {
    hw: &'a HardwareProfile,
    policy: &'a HoneycombPolicy,
    trace: &'a WorkloadTrace,
    cost_estimator: ResourceCostEstimator,

    now_ns: u64,
    event_seq: u64,
    events: BinaryHeap<Reverse<SimEvent>>,

    // Block-deduplicated KV storage across tiers.
    blocks: HashMap<BlockKey, BlockMeta>,
    gpu_blocks: HashSet<BlockKey>,
    peer_blocks: HashSet<BlockKey>,
    ram_blocks: HashSet<BlockKey>,
    nvme_blocks: HashSet<BlockKey>,

    // Budgeted Semantic GDN Anchor store (Root, TurnPreThink, PostDecode, Fork).
    anchors: HashMap<AnchorKey, GdnAnchorMeta>,
    ram_anchors: HashSet<AnchorKey>,
    nvme_anchors: HashSet<AnchorKey>,
    ram_anchor_used_bytes: u64,

    // Monolithic PrefixStore snapshots (used when `monolithic_prefix_store == true`).
    monolithic_snapshots: Vec<MonolithicSnapshot>,
    monolithic_ram_used_bytes: u64,

    // Whole-slot parked GDN states in Host RAM (used when `whole_slot_idle_ram_park == true`):
    // maps `(scope, prefix_seed)` -> `(parked_token_pos, gdn_bytes)`.
    whole_slot_ram_gdn: HashMap<(TenantCacheScope, u64), (usize, u64)>,
    whole_slot_ram_gdn_bytes: u64,

    // Tier byte accounting & NVMe freelist.
    gpu_used_bytes: u64,
    peer_used_bytes: u64,
    ram_kv_used_bytes: u64,
    nvme_used_bytes: u64,
    nvme_freelist_bytes: u64,
    nvme_file_allocated_bytes: u64,
    unique_dirty_nvme_keys: HashSet<BlockKey>,
    unique_anchor_nvme_keys: HashSet<AnchorKey>,
    unique_dirty_nvme_bytes: u64,
    peak_gpu_bytes: u64,
    peak_ram_bytes: u64,
    gdsf_watermark: [f64; 4],

    // PooledSessions + CellPool state.
    cell_pool_used_cells: usize,
    active_slots: Vec<ActiveSlot>,
    idle_slots: Vec<IdleSlot>,
    under_pressure: bool,
    decode_tick_scheduled: bool,

    // Shared link, compute, & NVML power clocks.
    gpu_compute_busy_until_ns: u64,
    last_gpu_active_end_ns: u64,
    pcie_busy_until_ns: u64,
    peer_p2p_busy_until_ns: u64,
    nvme_busy_until_ns: u64,
    staging_slot_free_at_ns: Vec<u64>,

    ready_queue: VecDeque<usize>,
    cancelled_req_ids: HashSet<usize>,
    pause_history: SessionPauseHistory,
    active_hint_for_session: HashMap<usize, AgentRuntimeHint>,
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
    nvme_bytes_written: u64,
    nvme_io_ops: u64,
    peer_p2p_bytes_transferred: u64,
    prefetch_hits: u64,
    prefetch_attempts: u64,
    wasted_prefetch_bytes: u64,
    cross_tenant_hits: u64,
    total_tokens_served: u64,
    timely_tokens_served: u64,
    active_compute_joules: f64,
    recompute_joules: f64,
    gpu_stall_joules: f64,
    idle_tail_joules: f64,
    loaded_idle_joules: f64,
    wasted_prefetch_joules: f64,
    reclaimed_cells_total: u64,
    dedup_blocks_reused: u64,
    deferred_alloc_failures: u64,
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
    /// First-token emission timestamp (`ttft_done_ns`).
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

/// Complete ablation report across both calibrated hardware presets, all 4 workloads, and all 11 arms.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AblationSuiteReport {
    pub schema_version: u32,
    pub seed: u64,
    pub hardware_profiles: Vec<HardwareProfile>,
    pub entries: Vec<AblationEntry>,
}

/// Runs the full 11-arm x 4-workload x 2-hardware ablation suite deterministically.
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
                    "| Policy Arm | TTFT P50 (ms) | TTFT P95 (ms) | TTFT P99 (ms) | Goodput (req/s) | Rej / Canc | Recall Fault (%) | Wasted Prefetch (MiB) | PCIe (GiB) | NVMe (GiB) | Peer P2P (GiB) | Peak GPU / RAM (MiB) | Cold Wait P99 (ms) | GDN Replay (ms) | Total (J) | J/comp | J/timely | tok/J | Stall+Recomp (J) | Reclaimed Cells | Dedup Reused | NVMe WA | Alloc Fails | Cross-Tenant |"
                )
                .ok();
                writeln!(
                    out,
                    "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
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
                        "| `{}` | {:.2} | {:.2} | {:.2} | {:.2} | {} / {} | {:.2} | {:.2} | {:.2} | {:.2} | {:.2} | {:.1} / {:.1} | {:.2} | {:.1} | {:.0} | {:.4} | {:.4} | {:.2} | {:.0} | {} | {} | {:.3} | {} | {} |",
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
                        m.joules_per_completed_tok,
                        m.joules_per_timely_tok,
                        m.tokens_per_joule,
                        m.gpu_stall_joules + m.recompute_joules,
                        m.reclaimed_cells_total,
                        m.dedup_blocks_reused,
                        m.nvme_write_amplification,
                        m.deferred_alloc_failures,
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

struct PrefixClassification {
    lcp_kv_blocks: usize,
    missing_from_gpu: usize,
    gap_tokens: usize,
    prefix_miss_tokens: usize,
    peer_runs: Vec<(usize, u64)>,
    ram_runs: Vec<(usize, u64)>,
    nvme_runs: Vec<(usize, u64)>,
    anchor_tier: Option<StorageTier>,
}

struct MaterializedSlotBlocks {
    pinned: Vec<BlockKey>,
    slot_keys: Vec<(usize, BlockKey, bool)>,
    shared_root_key: Option<(usize, BlockKey)>,
    fork_key: Option<(usize, BlockKey)>,
    pre_think_key: Option<(usize, BlockKey)>,
    post_decode_key: Option<(usize, BlockKey)>,
}

impl<'a> Simulator<'a> {
    fn transfer_channel_for(src: StorageTier, dst: StorageTier) -> TransferChannel {
        match (src, dst) {
            (StorageTier::PeerGpu, StorageTier::PrimaryGpu)
            | (StorageTier::PrimaryGpu, StorageTier::PeerGpu) => TransferChannel::PeerLink,
            (StorageTier::LocalNvme, _) if dst != StorageTier::LocalNvme => {
                TransferChannel::NvmeRead
            }
            (_, StorageTier::LocalNvme) => TransferChannel::NvmeWrite,
            (StorageTier::PrimaryGpu, _) => TransferChannel::DeviceToHostPcie,
            _ => TransferChannel::HostToDevicePcie,
        }
    }

    fn build_cost_estimator(hw: &HardwareProfile) -> ResourceCostEstimator {
        let energy = EnergyProfile {
            stall_watts: hw.stall_power_w,
            pcie_joules_per_byte: 1.5e-9,
            nvme_joules_per_byte: 2.2e-9,
            peer_joules_per_byte: 1.5e-9,
        };
        let mut estimator =
            ResourceCostEstimator::new(HardwareClass::DiscreteCuda).with_energy_profile(energy);
        estimator.ingest_storage_profile(
            StorageCalibrationInput {
                seq_read_bps: hw.nvme_seq_gb_s * 1e9,
                seq_read_p95_bps: None,
                seq_read_samples: 1,
                write_bps: (hw.nvme_write_gb_s > 0.0).then_some(hw.nvme_write_gb_s * 1e9),
                h2d_bps: (hw.pcie_h2d_gb_s > 0.0).then_some(hw.pcie_h2d_gb_s * 1e9),
                d2h_bps: (hw.pcie_h2d_gb_s > 0.0).then_some(hw.pcie_h2d_gb_s * 1e9),
                learned_overlap: None,
                read_age_secs: 0.0,
                runtime_degraded: false,
                payload_bytes_hint: hw.block_bytes,
            },
            0.0,
        );
        if hw.peer_p2p_gb_s > 0.0 {
            let sample_bytes = hw.block_bytes.max(1);
            let elapsed_ms = (sample_bytes as f64 / (hw.peer_p2p_gb_s * 1e9)) * 1_000.0;
            estimator.record_transfer(
                TransferChannel::PeerLink,
                sample_bytes,
                elapsed_ms,
                ContentionState::Idle,
                0.0,
            );
        }
        estimator
    }

    fn new(hw: &'a HardwareProfile, policy: &'a HoneycombPolicy, trace: &'a WorkloadTrace) -> Self {
        let cost_estimator = Self::build_cost_estimator(hw);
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
            cost_estimator,
            now_ns: 0,
            event_seq: seq,
            events,
            blocks: HashMap::new(),
            gpu_blocks: HashSet::new(),
            peer_blocks: HashSet::new(),
            ram_blocks: HashSet::new(),
            nvme_blocks: HashSet::new(),
            anchors: HashMap::new(),
            ram_anchors: HashSet::new(),
            nvme_anchors: HashSet::new(),
            ram_anchor_used_bytes: 0,
            monolithic_snapshots: Vec::new(),
            monolithic_ram_used_bytes: 0,
            whole_slot_ram_gdn: HashMap::new(),
            whole_slot_ram_gdn_bytes: 0,
            gpu_used_bytes: 0,
            peer_used_bytes: 0,
            ram_kv_used_bytes: 0,
            nvme_used_bytes: 0,
            nvme_freelist_bytes: 0,
            nvme_file_allocated_bytes: 0,
            unique_dirty_nvme_keys: HashSet::new(),
            unique_anchor_nvme_keys: HashSet::new(),
            unique_dirty_nvme_bytes: 0,
            peak_gpu_bytes: 0,
            peak_ram_bytes: 0,
            gdsf_watermark: [0.0; 4],
            cell_pool_used_cells: 0,
            active_slots: Vec::new(),
            idle_slots: Vec::new(),
            under_pressure: false,
            decode_tick_scheduled: false,
            gpu_compute_busy_until_ns: 0,
            last_gpu_active_end_ns: 0,
            pcie_busy_until_ns: 0,
            peer_p2p_busy_until_ns: 0,
            nvme_busy_until_ns: 0,
            staging_slot_free_at_ns: vec![0; hw.staging_slots],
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
            nvme_bytes_written: 0,
            nvme_io_ops: 0,
            peer_p2p_bytes_transferred: 0,
            prefetch_hits: 0,
            prefetch_attempts: 0,
            wasted_prefetch_bytes: 0,
            cross_tenant_hits: 0,
            total_tokens_served: 0,
            timely_tokens_served: 0,
            active_compute_joules: 0.0,
            recompute_joules: 0.0,
            gpu_stall_joules: 0.0,
            idle_tail_joules: 0.0,
            loaded_idle_joules: 0.0,
            wasted_prefetch_joules: 0.0,
            reclaimed_cells_total: 0,
            dedup_blocks_reused: 0,
            deferred_alloc_failures: 0,
        }
    }

    fn push_event(&mut self, time_ns: u64, kind: SimEventKind) {
        let seq = self.event_seq;
        self.event_seq += 1;
        self.events.push(Reverse(SimEvent { time_ns, seq, kind }));
    }

    fn effective_scope(&self, scope: TenantCacheScope) -> TenantCacheScope {
        scope.effective(self.policy.tenant_isolation_enforced)
    }

    fn effective_cell_pool_cap(&self) -> usize {
        (self.hw.cell_pool_total_cells / self.policy.kv_footprint_scale.max(1) as usize).max(1)
    }

    fn cell_pool_free(&self) -> usize {
        self.effective_cell_pool_cap()
            .saturating_sub(self.cell_pool_used_cells)
    }

    fn ram_used_bytes(&self) -> u64 {
        self.ram_kv_used_bytes
            + self.ram_anchor_used_bytes
            + self.monolithic_ram_used_bytes
            + self.whole_slot_ram_gdn_bytes
    }

    fn keys_for_params(&self, spec: PrefixKeySpec) -> Vec<BlockDesc> {
        let mut out = Vec::with_capacity(spec.total_blocks);
        let cow_enabled = self.policy.branch_sharing == BranchSharing::CopyOnWrite;
        let shared_blocks = if spec.shared_prefix_seed.is_some() {
            (spec.shared_prefix_tokens / self.hw.block_tokens).min(spec.total_blocks)
        } else {
            0
        };
        let mut chain = BlockKey::zero_chain();
        let mut basis = BlockKey::zero_basis();

        for idx in 0..spec.total_blocks {
            let (seed, branch_salt) = if idx < shared_blocks {
                (spec.shared_prefix_seed.unwrap_or(spec.prefix_seed), 0)
            } else {
                let salt = if (!cow_enabled && spec.branch_id > 0) || idx >= spec.full_prefix_blocks
                {
                    spec.branch_id as u64
                } else {
                    0
                };
                (spec.prefix_seed, salt)
            };
            let (key, next_chain, next_basis) = BlockKey::compute_causal(
                spec.scope,
                self.policy.tenant_isolation_enforced,
                seed,
                idx,
                branch_salt,
                chain,
                basis,
            );
            chain = next_chain;
            basis = next_basis;
            out.push(BlockDesc {
                block_idx: idx,
                key,
                is_newly_generated: idx >= spec.full_prefix_blocks,
            });
        }
        out
    }

    fn keys_for_request(&self, req: &SimRequest) -> Vec<BlockDesc> {
        let full_prefix_blocks = req.prefix_tokens / self.hw.block_tokens;
        let total_blocks = req.total_tokens().div_ceil(self.hw.block_tokens);
        self.keys_for_params(PrefixKeySpec {
            scope: req.scope,
            prefix_seed: req.prefix_seed,
            shared_prefix_seed: req.shared_prefix_seed,
            shared_prefix_tokens: req.shared_prefix_tokens,
            full_prefix_blocks,
            total_blocks,
            branch_id: req.branch_id,
        })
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
            let descriptors = self.keys_for_params(PrefixKeySpec {
                scope: req.scope,
                prefix_seed: req.prefix_seed,
                shared_prefix_seed: req.shared_prefix_seed,
                shared_prefix_tokens: req.shared_prefix_tokens,
                full_prefix_blocks,
                total_blocks: full_prefix_blocks,
                branch_id: req.branch_id,
            });
            let block_bytes = self.hw.kv_block_bytes(self.policy.kv_footprint_scale);
            let eff_scope = self.effective_scope(req.scope);
            for desc in &descriptors {
                if !seen.insert(desc.key) {
                    continue;
                }
                if self.nvme_used_bytes + block_bytes > self.hw.nvme_pool_bytes {
                    self.evict_tier_for_bytes(StorageTier::LocalNvme, block_bytes);
                }
                let meta = BlockMeta {
                    scope: eff_scope,
                    raw_scope: req.scope,
                    prefix_seed: req.prefix_seed,
                    block_idx: desc.block_idx,
                    bytes: block_bytes,
                    tier: StorageTier::LocalNvme,
                    clean_in_peer: false,
                    clean_in_ram: false,
                    clean_in_nvme: true,
                    dirty: false,
                    dirty_version: 0,
                    last_access_ns: 0,
                    active_pins: 0,
                    known_sharers: req.expected_sharers.max(1),
                    multi_turn_active: false,
                    superseded: false,
                    hint_retained_until_ns: 0,
                    pending_deadline_ns: None,
                    prefetched_tag: None,
                };
                self.blocks.insert(desc.key, meta);
                self.insert_into_tier_accounting(desc.key, StorageTier::LocalNvme, block_bytes);
            }

            if let Some(last_desc) = descriptors.last() {
                let kind = if req.expected_sharers > 1 || req.branch_id > 0 {
                    SemanticAnchorKind::Fork
                } else {
                    SemanticAnchorKind::PostDecode
                };
                let token_pos = full_prefix_blocks * self.hw.block_tokens;
                self.insert_anchor_in_tier(
                    AnchorKey {
                        scope: eff_scope,
                        block_digest: last_desc.key.content_digest,
                        token_pos,
                    },
                    kind,
                    token_pos,
                    StorageTier::LocalNvme,
                    req.expected_sharers.max(1),
                    req.multi_turn_active,
                );
            }
            if req.shared_prefix_seed.is_some() && req.shared_prefix_tokens >= self.hw.block_tokens
            {
                let shared_blocks =
                    (req.shared_prefix_tokens / self.hw.block_tokens).min(descriptors.len());
                if shared_blocks > 0 {
                    let root_desc = &descriptors[shared_blocks - 1];
                    let root_pos = shared_blocks * self.hw.block_tokens;
                    self.insert_anchor_in_tier(
                        AnchorKey {
                            scope: eff_scope,
                            block_digest: root_desc.key.content_digest,
                            token_pos: root_pos,
                        },
                        SemanticAnchorKind::Root,
                        root_pos,
                        StorageTier::LocalNvme,
                        req.expected_sharers.max(2),
                        true,
                    );
                }
            }
        }
    }

    fn insert_anchor_in_tier(
        &mut self,
        key: AnchorKey,
        kind: SemanticAnchorKind,
        token_pos: usize,
        tier: StorageTier,
        known_sharers: usize,
        multi_turn_active: bool,
    ) {
        let bytes = self.hw.gdn_checkpoint_bytes;
        if let Some(existing) = self.anchors.get_mut(&key) {
            existing.last_access_ns = self.now_ns;
            existing.known_sharers = existing.known_sharers.max(known_sharers);
            existing.multi_turn_active |= multi_turn_active;
            existing.superseded = false;
            if kind == SemanticAnchorKind::Root || kind == SemanticAnchorKind::Fork {
                existing.kind = kind;
            }
            if existing.tier == StorageTier::HostRam || tier != StorageTier::HostRam {
                return;
            }
        }

        match tier {
            StorageTier::HostRam => {
                if self.policy.gdn_anchor_budget_bytes < bytes || self.hw.ram_pool_bytes < bytes {
                    return;
                }
                while self.ram_anchor_used_bytes + bytes > self.policy.gdn_anchor_budget_bytes {
                    if !self.evict_one_ram_anchor() {
                        return;
                    }
                }
                if !self.evict_tier_for_bytes(StorageTier::HostRam, bytes) {
                    return;
                }
                if let Some(prev) = self.anchors.get(&key).map(|a| a.tier) {
                    self.remove_anchor_from_tier(key, prev, bytes);
                }
                if self.ram_anchors.insert(key) {
                    self.pcie_bytes_transferred += bytes;
                    let dur_ns = self.transfer_duration_ns(
                        StorageTier::PrimaryGpu,
                        StorageTier::HostRam,
                        1,
                        bytes,
                    );
                    let start = self.pcie_busy_until_ns.max(self.now_ns);
                    self.pcie_busy_until_ns = start + dur_ns;
                    self.ram_anchor_used_bytes += bytes;
                    self.peak_ram_bytes = self.peak_ram_bytes.max(self.ram_used_bytes());
                }
                self.anchors.insert(
                    key,
                    GdnAnchorMeta {
                        kind,
                        token_pos,
                        bytes,
                        tier: StorageTier::HostRam,
                        last_access_ns: self.now_ns,
                        known_sharers,
                        multi_turn_active,
                        superseded: false,
                        clean_in_nvme: false,
                    },
                );
            }
            StorageTier::LocalNvme => {
                if !self.policy.nvme_offload_enabled {
                    return;
                }
                if self.nvme_used_bytes + bytes > self.hw.nvme_pool_bytes
                    && !self.evict_tier_for_bytes(StorageTier::LocalNvme, bytes)
                {
                    return;
                }
                if self.nvme_anchors.insert(key) {
                    self.nvme_used_bytes += bytes;
                }
                self.anchors.insert(
                    key,
                    GdnAnchorMeta {
                        kind,
                        token_pos,
                        bytes,
                        tier: StorageTier::LocalNvme,
                        last_access_ns: self.now_ns,
                        known_sharers,
                        multi_turn_active,
                        superseded: false,
                        clean_in_nvme: true,
                    },
                );
            }
            _ => {}
        }
    }

    fn remove_anchor_from_tier(&mut self, key: AnchorKey, tier: StorageTier, bytes: u64) {
        match tier {
            StorageTier::HostRam if self.ram_anchors.remove(&key) => {
                self.ram_anchor_used_bytes = self.ram_anchor_used_bytes.saturating_sub(bytes);
            }
            StorageTier::LocalNvme if self.nvme_anchors.remove(&key) => {
                self.nvme_used_bytes = self.nvme_used_bytes.saturating_sub(bytes);
                self.nvme_freelist_bytes += bytes;
            }
            _ => {}
        }
    }

    fn anchor_eviction_score(&self, meta: &GdnAnchorMeta) -> f64 {
        match self.policy.eviction {
            EvictionPolicy::Lru => meta.last_access_ns as f64,
            EvictionPolicy::JunctionPinnedLru => {
                if meta.known_sharers > 1 || meta.kind == SemanticAnchorKind::Root {
                    1e18 + meta.last_access_ns as f64
                } else if meta.superseded {
                    0.0
                } else {
                    meta.last_access_ns as f64
                }
            }
            EvictionPolicy::GreedyDualSizeStateCost | EvictionPolicy::CostAware => {
                if meta.superseded {
                    return 0.0;
                }
                let idle_s = self.now_ns.saturating_sub(meta.last_access_ns) as f64 / 1e9;
                let kind_weight = match meta.kind {
                    SemanticAnchorKind::Root => 4.0,
                    SemanticAnchorKind::Fork => 3.0,
                    SemanticAnchorKind::PostDecode => 2.0,
                    SemanticAnchorKind::TurnPreThink => 1.5,
                };
                let fanout = meta.known_sharers.max(1) as f64;
                let active_boost = if meta.multi_turn_active { 2.0 } else { 1.0 };
                let replay_ms = (meta.token_pos.max(self.hw.block_tokens) as f64
                    / self.hw.gdn_replay_tok_s)
                    * 1000.0;
                kind_weight * fanout * active_boost * replay_ms * (-idle_s / 20.0).exp()
            }
        }
    }

    fn evict_one_ram_anchor(&mut self) -> bool {
        let mut best: Option<(f64, u64, AnchorKey)> = None;
        for &ak in &self.ram_anchors {
            let Some(meta) = self.anchors.get(&ak) else {
                continue;
            };
            let score = self.anchor_eviction_score(meta);
            let replace = match best {
                None => true,
                Some((bs, bt, bk)) => {
                    score.total_cmp(&bs) == std::cmp::Ordering::Less
                        || (score.total_cmp(&bs) == std::cmp::Ordering::Equal
                            && (meta.last_access_ns, ak) < (bt, bk))
                }
            };
            if replace {
                best = Some((score, meta.last_access_ns, ak));
            }
        }
        let Some((_, _, victim_key)) = best else {
            return false;
        };
        let Some(meta) = self.anchors.get(&victim_key).cloned() else {
            return false;
        };
        self.remove_anchor_from_tier(victim_key, StorageTier::HostRam, meta.bytes);
        if self.policy.nvme_offload_enabled
            && !meta.superseded
            && self.evict_tier_for_bytes(StorageTier::LocalNvme, meta.bytes)
        {
            if !meta.clean_in_nvme {
                self.nvme_bytes_transferred += meta.bytes;
                self.nvme_bytes_written += meta.bytes;
                self.nvme_io_ops += 1;
                let use_free = self.nvme_freelist_bytes.min(meta.bytes);
                self.nvme_freelist_bytes -= use_free;
                self.nvme_file_allocated_bytes += meta.bytes - use_free;
                if self.unique_anchor_nvme_keys.insert(victim_key) {
                    self.unique_dirty_nvme_bytes += meta.bytes;
                }
                let dur_ns = self.transfer_duration_ns(
                    StorageTier::HostRam,
                    StorageTier::LocalNvme,
                    1,
                    meta.bytes,
                );
                let start = self.nvme_busy_until_ns.max(self.now_ns);
                self.nvme_busy_until_ns = start + dur_ns;
            }
            self.nvme_anchors.insert(victim_key);
            self.nvme_used_bytes += meta.bytes;
            if let Some(m) = self.anchors.get_mut(&victim_key) {
                m.tier = StorageTier::LocalNvme;
                m.clean_in_nvme = true;
            }
        } else if let Some(m) = self.anchors.get_mut(&victim_key) {
            m.tier = StorageTier::Dropped;
        }
        true
    }

    fn evict_one_nvme_anchor(&mut self) -> bool {
        let mut best: Option<(f64, u64, AnchorKey)> = None;
        for &ak in &self.nvme_anchors {
            let Some(meta) = self.anchors.get(&ak) else {
                continue;
            };
            let score = self.anchor_eviction_score(meta);
            let replace = match best {
                None => true,
                Some((bs, bt, bk)) => {
                    score.total_cmp(&bs) == std::cmp::Ordering::Less
                        || (score.total_cmp(&bs) == std::cmp::Ordering::Equal
                            && (meta.last_access_ns, ak) < (bt, bk))
                }
            };
            if replace {
                best = Some((score, meta.last_access_ns, ak));
            }
        }
        let Some((_, _, victim_key)) = best else {
            return false;
        };
        let bytes = self
            .anchors
            .get(&victim_key)
            .map_or(self.hw.gdn_checkpoint_bytes, |m| m.bytes);
        self.remove_anchor_from_tier(victim_key, StorageTier::LocalNvme, bytes);
        if let Some(m) = self.anchors.get_mut(&victim_key) {
            m.clean_in_nvme = false;
            m.tier = if self.ram_anchors.contains(&victim_key) {
                StorageTier::HostRam
            } else {
                StorageTier::Dropped
            };
        }
        true
    }

    fn save_monolithic_snapshot(
        &mut self,
        scope: TenantCacheScope,
        prefix_seed: u64,
        branch_id: usize,
        token_pos: usize,
        is_root: bool,
    ) {
        if !self.policy.ram_offload_enabled || token_pos == 0 {
            return;
        }
        let bytes = self.hw.gdn_checkpoint_bytes + token_pos as u64 * self.hw.kv_bytes_per_token;
        if bytes > self.hw.ram_pool_bytes {
            return;
        }
        if let Some(existing) = self.monolithic_snapshots.iter_mut().find(|s| {
            s.scope == scope
                && s.prefix_seed == prefix_seed
                && s.branch_id == branch_id
                && s.token_pos == token_pos
        }) {
            existing.last_access_ns = self.now_ns;
            existing.is_root |= is_root;
            return;
        }
        if is_root {
            while self
                .monolithic_snapshots
                .iter()
                .filter(|s| s.is_root)
                .count()
                >= 2
            {
                let Some(victim_idx) = self
                    .monolithic_snapshots
                    .iter()
                    .enumerate()
                    .filter(|(_, s)| s.is_root)
                    .min_by_key(|(_, s)| s.last_access_ns)
                    .map(|(i, _)| i)
                else {
                    break;
                };
                let removed = self.monolithic_snapshots.swap_remove(victim_idx);
                self.monolithic_ram_used_bytes =
                    self.monolithic_ram_used_bytes.saturating_sub(removed.bytes);
            }
        }
        while self.ram_used_bytes() + bytes > self.hw.ram_pool_bytes {
            if self.monolithic_snapshots.is_empty() {
                return;
            }
            let victim_idx = self
                .monolithic_snapshots
                .iter()
                .enumerate()
                .min_by_key(|(_, s)| (u8::from(s.is_root), s.last_access_ns))
                .map(|(i, _)| i)
                .unwrap_or(0);
            let removed = self.monolithic_snapshots.swap_remove(victim_idx);
            self.monolithic_ram_used_bytes =
                self.monolithic_ram_used_bytes.saturating_sub(removed.bytes);
        }
        self.pcie_bytes_transferred += bytes;
        let dur_ns =
            self.transfer_duration_ns(StorageTier::PrimaryGpu, StorageTier::HostRam, 1, bytes);
        let start = self.pcie_busy_until_ns.max(self.now_ns);
        self.pcie_busy_until_ns = start + dur_ns;

        self.monolithic_ram_used_bytes += bytes;
        self.peak_ram_bytes = self.peak_ram_bytes.max(self.ram_used_bytes());
        self.monolithic_snapshots.push(MonolithicSnapshot {
            scope,
            prefix_seed,
            branch_id,
            token_pos,
            bytes,
            last_access_ns: self.now_ns,
            is_root,
        });
    }

    fn insert_into_tier_accounting(&mut self, key: BlockKey, tier: StorageTier, bytes: u64) {
        match tier {
            StorageTier::PrimaryGpu => {
                if self.gpu_blocks.insert(key) {
                    self.gpu_used_bytes += bytes;
                    self.peak_gpu_bytes = self.peak_gpu_bytes.max(self.gpu_used_bytes);
                }
            }
            StorageTier::PeerGpu => {
                if self.peer_blocks.insert(key) {
                    self.peer_used_bytes += bytes;
                }
            }
            StorageTier::HostRam => {
                if self.ram_blocks.insert(key) {
                    self.ram_kv_used_bytes += bytes;
                    self.peak_ram_bytes = self.peak_ram_bytes.max(self.ram_used_bytes());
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

    fn fastest_resident_tier(&self, key: &BlockKey) -> StorageTier {
        if self.gpu_blocks.contains(key) {
            StorageTier::PrimaryGpu
        } else if self.peer_blocks.contains(key) {
            StorageTier::PeerGpu
        } else if self.ram_blocks.contains(key) {
            StorageTier::HostRam
        } else if self.nvme_blocks.contains(key) {
            StorageTier::LocalNvme
        } else {
            StorageTier::Dropped
        }
    }

    fn clear_shadow_copies(&mut self, key: &BlockKey, bytes: u64) {
        self.remove_from_tier_accounting(key, StorageTier::PeerGpu, bytes);
        self.remove_from_tier_accounting(key, StorageTier::HostRam, bytes);
        self.remove_from_tier_accounting(key, StorageTier::LocalNvme, bytes);
    }

    fn remove_from_tier_accounting(&mut self, key: &BlockKey, tier: StorageTier, bytes: u64) {
        match tier {
            StorageTier::PrimaryGpu => {
                if self.gpu_blocks.remove(key) {
                    self.gpu_used_bytes = self.gpu_used_bytes.saturating_sub(bytes);
                }
            }
            StorageTier::PeerGpu => {
                if self.peer_blocks.remove(key) {
                    self.peer_used_bytes = self.peer_used_bytes.saturating_sub(bytes);
                }
                if let Some(m) = self.blocks.get_mut(key) {
                    m.clean_in_peer = false;
                }
            }
            StorageTier::HostRam => {
                if self.ram_blocks.remove(key) {
                    self.ram_kv_used_bytes = self.ram_kv_used_bytes.saturating_sub(bytes);
                }
                if let Some(m) = self.blocks.get_mut(key) {
                    m.clean_in_ram = false;
                }
            }
            StorageTier::LocalNvme => {
                if self.nvme_blocks.remove(key) {
                    self.nvme_used_bytes = self.nvme_used_bytes.saturating_sub(bytes);
                    self.nvme_freelist_bytes += bytes;
                }
                if let Some(m) = self.blocks.get_mut(key) {
                    m.clean_in_nvme = false;
                }
            }
            StorageTier::Dropped => {}
        }
        let next_tier = self.fastest_resident_tier(key);
        if let Some(m) = self.blocks.get_mut(key) {
            m.tier = next_tier;
        }
    }

    fn tier_used_bytes(&self, tier: StorageTier) -> u64 {
        match tier {
            StorageTier::PrimaryGpu => self.gpu_used_bytes,
            StorageTier::PeerGpu => self.peer_used_bytes,
            StorageTier::HostRam => self.ram_used_bytes(),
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
                if self.policy.monolithic_prefix_store {
                    StorageTier::Dropped
                } else if self.policy.peer_tier_enabled && self.hw.has_peer_tier() {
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

    fn rebuild_cost_ms(&self, a_tok: usize, b_tok: usize) -> f64 {
        let a = a_tok as f64;
        let b = b_tok as f64;
        let d_linear_ms_per_tok = 1000.0 / self.hw.prefill_tok_s;
        let e_quad_ms = 0.15;
        d_linear_ms_per_tok * (b - a).max(0.0) + e_quad_ms * ((b * b - a * a).max(0.0) / 200_000.0)
    }

    fn block_eviction_score(&self, meta: &BlockMeta, tier: StorageTier) -> f64 {
        match self.policy.eviction {
            EvictionPolicy::Lru => return meta.last_access_ns as f64,
            EvictionPolicy::JunctionPinnedLru => {
                if meta.known_sharers > 1 {
                    return 1e18 + meta.last_access_ns as f64;
                }
                if meta.superseded {
                    return 0.0;
                }
                return meta.last_access_ns as f64;
            }
            EvictionPolicy::GreedyDualSizeStateCost => {
                let a_tok = 0usize;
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

        let recompute_cost_ms =
            ((meta.block_idx + 1) * self.hw.block_tokens) as f64 / self.hw.prefill_tok_s * 1000.0;

        let next_tier = if tier == StorageTier::PrimaryGpu && meta.clean_in_peer {
            StorageTier::PeerGpu
        } else if (tier == StorageTier::PrimaryGpu || tier == StorageTier::PeerGpu)
            && meta.clean_in_ram
        {
            StorageTier::HostRam
        } else if matches!(
            tier,
            StorageTier::PrimaryGpu | StorageTier::PeerGpu | StorageTier::HostRam
        ) && meta.clean_in_nvme
        {
            StorageTier::LocalNvme
        } else {
            self.next_demotion_tier(tier)
        };
        let has_clean_shadow = (tier == StorageTier::PrimaryGpu
            && (meta.clean_in_peer || meta.clean_in_ram || meta.clean_in_nvme))
            || (tier == StorageTier::PeerGpu && (meta.clean_in_ram || meta.clean_in_nvme))
            || (tier == StorageTier::HostRam && meta.clean_in_nvme);
        let next_tier_reload_ms = match next_tier {
            StorageTier::PeerGpu => {
                let (xfer_ms, _, _, _) = self.cost_estimator.estimate_transfer_ms(
                    TransferChannel::PeerLink,
                    meta.bytes,
                    ContentionState::Idle,
                    0.0,
                );
                xfer_ms + self.hw.peer_event_setup_us / 1000.0
            }
            StorageTier::HostRam => {
                let (xfer_ms, _, _, _) = self.cost_estimator.estimate_transfer_ms(
                    TransferChannel::HostToDevicePcie,
                    meta.bytes,
                    ContentionState::Idle,
                    0.0,
                );
                xfer_ms + self.hw.pcie_dma_setup_us / 1000.0
            }
            StorageTier::LocalNvme => {
                let (xfer_ms, _, _, _) = self.cost_estimator.estimate_transfer_ms(
                    TransferChannel::NvmeRead,
                    meta.bytes,
                    ContentionState::Idle,
                    0.0,
                );
                xfer_ms + (self.hw.attn_layers as f64 * self.hw.nvme_uncoalesced_setup_us) / 1000.0
            }
            StorageTier::Dropped => recompute_cost_ms,
            StorageTier::PrimaryGpu => 0.0,
        };

        let spill_penalty = if has_clean_shadow { 0.75 } else { 1.0 };
        let effective_cost = recompute_cost_ms.min(next_tier_reload_ms) * spill_penalty;
        let refcount_boost = 1.0 + 0.5 * (meta.known_sharers.saturating_sub(1)) as f64;
        let deadline_boost = match meta.pending_deadline_ns {
            Some(dl) if dl.saturating_sub(self.now_ns) < 350_000_000 => 2.0,
            Some(_) => 1.35,
            None => 1.0,
        };

        (base_p * effective_cost / resident_mib.max(1e-6)) * refcount_boost * deadline_boost
    }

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
                if tier == StorageTier::HostRam
                    && (self.evict_one_ram_anchor() || self.evict_one_whole_slot_ram_gdn())
                {
                    continue;
                }
                if tier == StorageTier::LocalNvme && self.evict_one_nvme_anchor() {
                    continue;
                }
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
            self.wasted_prefetch_joules += self.cost_estimator.energy_profile().estimate_energy_j(
                TransferChannel::HostToDevicePcie,
                tag.bytes,
                0.0,
            );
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

        // Whole-slot idle RAM park drop: when HostRam fills, evict the whole idle slot (KV + GDN)
        // atomically so partial KV without its GDN checkpoint is never left behind.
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
                if let Some(b) = self.blocks.get(&sk).map(|m| m.bytes) {
                    self.remove_from_tier_accounting(&sk, StorageTier::HostRam, b);
                }
            }
            if let Some((_, gdn_b)) = self
                .whole_slot_ram_gdn
                .remove(&(meta.scope, meta.prefix_seed))
            {
                self.whole_slot_ram_gdn_bytes = self.whole_slot_ram_gdn_bytes.saturating_sub(gdn_b);
            }
            return;
        }

        self.remove_from_tier_accounting(&key, from_tier, meta.bytes);
        let dest = self.next_demotion_tier(from_tier);

        match dest {
            StorageTier::PeerGpu => {
                let bytes_needed = if self.peer_blocks.contains(&key) {
                    0
                } else {
                    meta.bytes
                };
                if self.evict_tier_for_bytes(StorageTier::PeerGpu, bytes_needed) {
                    if !meta.clean_in_peer || meta.dirty {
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
                    let tier_now = self.fastest_resident_tier(&key);
                    if let Some(m) = self.blocks.get_mut(&key) {
                        m.tier = tier_now;
                        m.clean_in_peer = true;
                        m.dirty = false;
                    }
                    return;
                }
                self.demote_to_ram_or_below(key, meta);
            }
            StorageTier::HostRam => {
                self.demote_to_ram_or_below(key, meta);
            }
            StorageTier::LocalNvme => {
                self.demote_to_nvme_or_drop(key, meta);
            }
            StorageTier::Dropped | StorageTier::PrimaryGpu => {
                let tier_now = self.fastest_resident_tier(&key);
                if let Some(m) = self.blocks.get_mut(&key) {
                    m.tier = tier_now;
                }
            }
        }
    }

    fn demote_to_ram_or_below(&mut self, key: BlockKey, meta: BlockMeta) {
        let bytes_needed = if self.ram_blocks.contains(&key) {
            0
        } else {
            meta.bytes
        };
        if self.evict_tier_for_bytes(StorageTier::HostRam, bytes_needed) {
            if !meta.clean_in_ram || meta.dirty {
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
            let tier_now = self.fastest_resident_tier(&key);
            if let Some(m) = self.blocks.get_mut(&key) {
                m.tier = tier_now;
                m.clean_in_ram = true;
                m.dirty = false;
            }
        } else {
            self.demote_to_nvme_or_drop(key, meta);
        }
    }

    fn demote_to_nvme_or_drop(&mut self, key: BlockKey, meta: BlockMeta) {
        let bytes_needed = if self.nvme_blocks.contains(&key) {
            0
        } else {
            meta.bytes
        };
        if self.evict_tier_for_bytes(StorageTier::LocalNvme, bytes_needed) {
            if !meta.clean_in_nvme || meta.dirty {
                self.nvme_bytes_transferred += meta.bytes;
                self.nvme_bytes_written += meta.bytes;
                self.nvme_io_ops += self.nvme_ops_for_run(1);
                if !self.nvme_blocks.contains(&key) {
                    let use_free = self.nvme_freelist_bytes.min(meta.bytes);
                    self.nvme_freelist_bytes -= use_free;
                    self.nvme_file_allocated_bytes += meta.bytes - use_free;
                }
                if self.unique_dirty_nvme_keys.insert(key) {
                    self.unique_dirty_nvme_bytes += meta.bytes;
                }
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
            let tier_now = self.fastest_resident_tier(&key);
            if let Some(m) = self.blocks.get_mut(&key) {
                m.tier = tier_now;
                m.clean_in_nvme = true;
                m.dirty = false;
            }
        } else {
            let tier_now = self.fastest_resident_tier(&key);
            if let Some(m) = self.blocks.get_mut(&key) {
                m.tier = tier_now;
            }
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

        let channel = Self::transfer_channel_for(src, dst);
        let xfer_us = if per_layer_bytes > 0.0 {
            let bytes_u64 = (per_layer_bytes.round() as u64).max(1);
            let (exp_ms, _, _, _) = self.cost_estimator.estimate_transfer_ms(
                channel,
                bytes_u64,
                ContentionState::Idle,
                0.0,
            );
            exp_ms * (per_layer_bytes / bytes_u64 as f64) * 1_000.0
        } else {
            0.0
        };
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
                SimEventKind::IdleSlotTimeout { last_used_ns } => {
                    self.handle_idle_slot_timeout(last_used_ns);
                }
                SimEventKind::FirstTokenComplete(req_id) => {
                    self.handle_first_token_complete(req_id);
                }
                SimEventKind::BatchedDecodeComplete => {
                    self.handle_batched_decode_complete();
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
            let descriptors = self.keys_for_params(PrefixKeySpec {
                scope: req.scope,
                prefix_seed: req.prefix_seed,
                shared_prefix_seed: req.shared_prefix_seed,
                shared_prefix_tokens: req.shared_prefix_tokens,
                full_prefix_blocks: full_prefix,
                total_blocks: supersede_limit,
                branch_id: 0,
            });
            let eff_scope = self.effective_scope(req.scope);
            for desc in descriptors {
                if let Some(m) = self.blocks.get_mut(&desc.key)
                    && m.known_sharers <= 1
                {
                    m.superseded = true;
                }
                let pos = (desc.block_idx + 1) * self.hw.block_tokens;
                let ak = AnchorKey {
                    scope: eff_scope,
                    block_digest: desc.key.content_digest,
                    token_pos: pos,
                };
                if let Some(a) = self.anchors.get_mut(&ak)
                    && a.known_sharers <= 1
                    && a.kind != SemanticAnchorKind::Root
                {
                    a.superseded = true;
                }
            }
        }

        if self.policy.admission_shedding_enabled {
            let est_backlog_ms = self.estimated_queue_backlog_ms();
            let shed_ceiling_ms = (req.ttft_slo_ms * 3.0).max(2_200.0);
            if self.ready_queue.len() >= 14 && est_backlog_ms > shed_ceiling_ms {
                self.rejected_requests += 1;
                return;
            }
        }

        self.ready_queue.push_back(req_id);

        if !self.active_slots.is_empty() && !matches!(self.policy.prefetch, PrefetchPolicy::Off) {
            self.prefetch_queued_request(req_id);
        }

        self.dispatch_gpu_work();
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
            let descriptors = self.keys_for_params(PrefixKeySpec {
                scope: hint.scope,
                prefix_seed: hint.prefix_seed,
                shared_prefix_seed: None,
                shared_prefix_tokens: 0,
                full_prefix_blocks: full_blocks,
                total_blocks: full_blocks,
                branch_id: 0,
            });
            for desc in descriptors {
                if let Some(m) = self.blocks.get_mut(&desc.key) {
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
        self.prefetch_prefix_blocks(hint.scope, hint.prefix_seed, None, 0, full_blocks);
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
        if let Some(&last) = self.pause_history.last_prefix_by_session.get(&session_id) {
            self.prefetch_prefix_blocks(
                last.scope,
                last.prefix_seed,
                last.shared_prefix_seed,
                last.shared_prefix_tokens,
                last.total_blocks,
            );
        }
    }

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
        let ep = self.cost_estimator.energy_profile();
        let channel = Self::transfer_channel_for(meta.tier, dst);
        let dma_j = ep.estimate_energy_j(channel, meta.bytes, 0.0);
        let dst_fill =
            self.tier_used_bytes(dst) as f64 / self.hw.tier_capacity_bytes(dst).max(1) as f64;
        let displacement_risk_j = if dst_fill > 0.85 { 0.04 } else { 0.0 };
        let effective_dma_j = dma_j + displacement_risk_j;

        let stall_dur_ms =
            self.transfer_duration_ns(meta.tier, StorageTier::PrimaryGpu, 1, meta.bytes) as f64
                / 1e6;
        let avoided_stall_j = ep.estimate_energy_j(channel, 0, stall_dur_ms);

        p_resume * avoided_stall_j >= (1.0 - p_resume) * effective_dma_j
    }

    fn prefetch_queued_request(&mut self, req_id: usize) {
        let req = self.trace.requests[req_id].clone();
        let full_prefix_blocks = req.prefix_tokens / self.hw.block_tokens;
        if full_prefix_blocks == 0 {
            return;
        }
        let descriptors = self.keys_for_params(PrefixKeySpec {
            scope: req.scope,
            prefix_seed: req.prefix_seed,
            shared_prefix_seed: req.shared_prefix_seed,
            shared_prefix_tokens: req.shared_prefix_tokens,
            full_prefix_blocks,
            total_blocks: full_prefix_blocks,
            branch_id: req.branch_id,
        });
        let mut budget = 64usize;
        for desc in descriptors {
            if budget == 0 {
                break;
            }
            let Some(meta) = self.blocks.get(&desc.key).cloned() else {
                break;
            };
            match meta.tier {
                StorageTier::LocalNvme => {
                    if self.nvme_busy_until_ns > self.now_ns + 50_000_000 {
                        break;
                    }
                    if self.passes_energy_break_even_gate(&meta, StorageTier::HostRam, 0.90)
                        && self.promote_to_ram_background(desc.key, &meta)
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
                        && self.promote_to_peer_background(desc.key, &meta)
                    {
                        budget -= 1;
                    }
                }
                StorageTier::Dropped => break,
                _ => {}
            }
        }
    }

    fn prefetch_prefix_blocks(
        &mut self,
        scope: TenantCacheScope,
        prefix_seed: u64,
        shared_prefix_seed: Option<u64>,
        shared_prefix_tokens: usize,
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

        let descriptors = self.keys_for_params(PrefixKeySpec {
            scope,
            prefix_seed,
            shared_prefix_seed,
            shared_prefix_tokens,
            full_prefix_blocks: full_blocks,
            total_blocks: full_blocks,
            branch_id: 0,
        });
        let mut promoted = 0usize;
        for desc in descriptors.into_iter().rev() {
            if promoted >= 64 {
                break;
            }
            let Some(meta) = self.blocks.get(&desc.key).cloned() else {
                continue;
            };
            match meta.tier {
                StorageTier::LocalNvme => {
                    if self.nvme_busy_until_ns > self.now_ns + 80_000_000 {
                        break;
                    }
                    if self.passes_energy_break_even_gate(&meta, StorageTier::HostRam, p_resume)
                        && self.promote_to_ram_background(desc.key, &meta)
                    {
                        promoted += 1;
                    }
                }
                StorageTier::HostRam => {
                    if self.policy.peer_tier_enabled && self.hw.has_peer_tier() {
                        if self.passes_energy_break_even_gate(&meta, StorageTier::PeerGpu, p_resume)
                            && self.promote_to_peer_background(desc.key, &meta)
                        {
                            promoted += 1;
                        }
                    } else if self.gpu_used_bytes + meta.bytes <= self.hw.primary_pool_bytes
                        && self.passes_energy_break_even_gate(
                            &meta,
                            StorageTier::PrimaryGpu,
                            p_resume,
                        )
                        && self.promote_to_gpu_background(desc.key, &meta)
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
                        && self.promote_to_gpu_background(desc.key, &meta) =>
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
                for (pos, &qid) in self.ready_queue.iter().enumerate() {
                    let r = &self.trace.requests[qid];
                    let wait_ms = (self.now_ns.saturating_sub(r.arrival_ns)) as f64 / 1e6;
                    if wait_ms >= max_cold_deferral_ms - 40.0 {
                        return Some(pos);
                    }
                }

                let mut best_pos = 0usize;
                let mut best_key = (u8::MAX, i64::MAX, u64::MAX);
                for (pos, &qid) in self.ready_queue.iter().enumerate() {
                    let r = &self.trace.requests[qid];
                    let wait_ms = (self.now_ns.saturating_sub(r.arrival_ns)) as f64 / 1e6;
                    let est_restore_ms = self.quick_estimate_restore_ms(r);
                    let est_compute_ms = (r.new_tokens as f64 / self.hw.prefill_tok_s) * 1000.0
                        + self.hw.decode_step_ms;
                    let est_total_ms = wait_ms + est_restore_ms + est_compute_ms;
                    let req_slo = r.ttft_slo_ms.min(ttft_slo_ms);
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

    /// Strict Longest Common Prefix (`LCP`) in warm/hot tiers (`PrimaryGpu`, `PeerGpu`, `HostRam`),
    /// breaking immediately at the first missing block so interior blocks are never counted.
    fn cached_prefix_match_blocks(&self, req: &SimRequest) -> usize {
        let full_prefix = req.prefix_tokens / self.hw.block_tokens;
        if full_prefix == 0 {
            return 0;
        }
        if self.policy.monolithic_prefix_store {
            let eff_scope = self.effective_scope(req.scope);
            let max_pos = req.prefix_tokens.min(req.total_tokens().saturating_sub(1));
            let idle_match = self
                .idle_slots
                .iter()
                .filter(|s| {
                    s.effective_scope == eff_scope
                        && s.prefix_seed == req.prefix_seed
                        && s.branch_id == req.branch_id
                })
                .map(|s| s.tokens_held.min(max_pos))
                .max()
                .unwrap_or(0);
            let snap_match = self
                .monolithic_snapshots
                .iter()
                .filter(|s| {
                    s.scope == eff_scope
                        && ((s.prefix_seed == req.prefix_seed && s.branch_id == req.branch_id)
                            || (req.shared_prefix_seed == Some(s.prefix_seed)
                                && s.token_pos <= req.shared_prefix_tokens))
                        && s.token_pos <= max_pos
                })
                .map(|s| s.token_pos)
                .max()
                .unwrap_or(0);
            return idle_match.max(snap_match) / self.hw.block_tokens;
        }

        let descriptors = self.keys_for_params(PrefixKeySpec {
            scope: req.scope,
            prefix_seed: req.prefix_seed,
            shared_prefix_seed: req.shared_prefix_seed,
            shared_prefix_tokens: req.shared_prefix_tokens,
            full_prefix_blocks: full_prefix,
            total_blocks: full_prefix,
            branch_id: req.branch_id,
        });
        let mut matched = 0usize;
        for desc in descriptors {
            let hit = self.blocks.get(&desc.key).is_some_and(|m| {
                matches!(
                    m.tier,
                    StorageTier::PrimaryGpu | StorageTier::PeerGpu | StorageTier::HostRam
                )
            });
            if !hit {
                break;
            }
            matched += 1;
        }
        matched
    }

    fn quick_estimate_restore_ms(&self, req: &SimRequest) -> f64 {
        let full_prefix = req.prefix_tokens / self.hw.block_tokens;
        if full_prefix == 0 {
            return 0.0;
        }
        let descriptors = self.keys_for_params(PrefixKeySpec {
            scope: req.scope,
            prefix_seed: req.prefix_seed,
            shared_prefix_seed: req.shared_prefix_seed,
            shared_prefix_tokens: req.shared_prefix_tokens,
            full_prefix_blocks: full_prefix,
            total_blocks: full_prefix,
            branch_id: req.branch_id,
        });
        let mut nvme_blocks = 0usize;
        let mut ram_blocks = 0usize;
        let mut peer_blocks = 0usize;
        let mut hit_gap = false;
        for desc in descriptors {
            if hit_gap {
                nvme_blocks += 1;
                continue;
            }
            match self.blocks.get(&desc.key).map(|m| m.tier) {
                Some(StorageTier::PrimaryGpu) => {}
                Some(StorageTier::PeerGpu) => peer_blocks += 1,
                Some(StorageTier::HostRam) => ram_blocks += 1,
                Some(StorageTier::LocalNvme) => nvme_blocks += 1,
                Some(StorageTier::Dropped) | None => {
                    hit_gap = true;
                    nvme_blocks += 1;
                }
            }
        }
        (peer_blocks as f64 * 0.13) + (ram_blocks as f64 * 0.18) + (nvme_blocks as f64 * 0.70)
    }

    fn record_gpu_active_interval(&mut self, start_ns: u64, end_ns: u64) {
        if start_ns > self.last_gpu_active_end_ns {
            let gap_ns = start_ns - self.last_gpu_active_end_ns;
            let lag_ns = (self.hw.downclock_lag_s * 1e9) as u64;
            let tail_ns = gap_ns.min(lag_ns);
            let settled_ns = gap_ns.saturating_sub(lag_ns);
            self.idle_tail_joules += self.hw.downclock_tail_power_w * (tail_ns as f64 / 1e9);
            self.loaded_idle_joules += self.hw.idle_power_w * (settled_ns as f64 / 1e9);
        }
        self.last_gpu_active_end_ns = self.last_gpu_active_end_ns.max(end_ns);
    }

    fn park_dirty_slot_keys(&mut self, all_keys: &[(usize, BlockKey, bool)], async_copy: bool) {
        if !self.policy.ram_offload_enabled {
            return;
        }
        for &(_, key, newly_generated) in all_keys {
            let Some(meta) = self.blocks.get(&key).cloned() else {
                continue;
            };
            if !newly_generated && meta.clean_in_ram {
                continue;
            }
            let bytes_needed = if self.ram_blocks.contains(&key) {
                0
            } else {
                meta.bytes
            };
            if self.evict_tier_for_bytes(StorageTier::HostRam, bytes_needed) {
                if !meta.clean_in_ram || newly_generated {
                    let bytes = meta.bytes;
                    self.pcie_bytes_transferred += bytes;
                    if !async_copy {
                        let dur_ns = self.transfer_duration_ns(
                            StorageTier::PrimaryGpu,
                            StorageTier::HostRam,
                            1,
                            bytes,
                        );
                        let start = self.pcie_busy_until_ns.max(self.now_ns);
                        self.pcie_busy_until_ns = start + dur_ns;
                    }
                    self.insert_into_tier_accounting(key, StorageTier::HostRam, bytes);
                }
                let tier_now = self.fastest_resident_tier(&key);
                if let Some(m) = self.blocks.get_mut(&key) {
                    m.clean_in_ram = self.ram_blocks.contains(&key);
                    m.dirty = false;
                    m.tier = tier_now;
                }
            }
        }
    }

    fn update_pressure_state(&mut self, hyst: PressureHysteresisConfig) -> bool {
        let cap = self.effective_cell_pool_cap().max(1) as f64;
        let util = self.cell_pool_used_cells as f64 / cap;
        if util >= hyst.high_watermark {
            self.under_pressure = true;
        } else if util <= hyst.low_watermark {
            self.under_pressure = false;
        }
        self.under_pressure
    }

    fn release_idle_slot(&mut self, slot: IdleSlot) {
        if self.policy.session_parking_enabled && !slot.all_keys.is_empty() {
            self.park_dirty_slot_keys(&slot.all_keys, self.policy.pressure_hysteresis.is_some());
            self.reclaimed_cells_total += slot.cells_leased as u64;
        }
        self.cell_pool_used_cells = self.cell_pool_used_cells.saturating_sub(slot.cells_leased);
        for key in slot.pinned_keys {
            if let Some(m) = self.blocks.get_mut(&key) {
                m.active_pins = m.active_pins.saturating_sub(1);
                m.last_access_ns = self.now_ns;
            }
        }
    }

    fn handle_idle_slot_timeout(&mut self, last_used_ns: u64) {
        let mut idx = 0;
        while idx < self.idle_slots.len() {
            if self.idle_slots[idx].last_used_ns == last_used_ns {
                let slot = self.idle_slots.swap_remove(idx);
                self.release_idle_slot(slot);
            } else {
                idx += 1;
            }
        }
        if let Some(hyst) = self.policy.pressure_hysteresis {
            self.update_pressure_state(hyst);
        }
        self.dispatch_gpu_work();
    }

    fn evict_one_idle_slot_lru(&mut self) -> bool {
        if self.idle_slots.is_empty() {
            return false;
        }
        let victim_idx = self
            .idle_slots
            .iter()
            .enumerate()
            .min_by_key(|(_, s)| s.last_used_ns)
            .map(|(i, _)| i)
            .unwrap_or(0);
        let slot = self.idle_slots.swap_remove(victim_idx);
        self.release_idle_slot(slot);
        true
    }

    /// Implements `Pool::take` for `monolithic_prefix_store` and pressure-gated `idle_slots`. It
    /// reuses any matching retained idle slot in O(1). It reclaims oldest idle slots on demand for
    /// the room that `cell_pool_free()` or `high_watermark` requires.
    fn try_lease_cells_for_admission(&mut self, req: &SimRequest) -> Option<(usize, usize)> {
        let cap = self.effective_cell_pool_cap();
        let initial = self.hw.initial_session_cells.min(cap);
        let needed = req.total_tokens().min(cap).max(initial);
        let target = grow_target(initial, needed, cap);

        if (self.policy.monolithic_prefix_store || self.policy.pressure_hysteresis.is_some())
            && !self.idle_slots.is_empty()
        {
            let eff_scope = self.effective_scope(req.scope);
            let match_pos = self.idle_slots.iter().position(|s| {
                s.effective_scope == eff_scope
                    && s.prefix_seed == req.prefix_seed
                    && s.branch_id == req.branch_id
            });
            if match_pos.is_some() || self.policy.monolithic_prefix_store {
                let pop_pos = match_pos.unwrap_or(0);
                let idle_cells = self.idle_slots[pop_pos].cells_leased;
                if self.cell_pool_free() + idle_cells >= needed {
                    let mut reused = self.idle_slots.swap_remove(pop_pos);
                    let idle_match_pos = if match_pos.is_some() {
                        reused.all_keys.clear();
                        reused.tokens_held.min(req.prefix_tokens)
                    } else {
                        0
                    };
                    self.release_idle_slot(reused);
                    let lease = if self.cell_pool_free() >= target {
                        target
                    } else {
                        needed
                    };
                    self.cell_pool_used_cells += lease;
                    if let Some(hyst) = self.policy.pressure_hysteresis
                        && self.update_pressure_state(hyst)
                    {
                        while !self.idle_slots.is_empty() && self.update_pressure_state(hyst) {
                            self.evict_one_idle_slot_lru();
                        }
                    }
                    return Some((lease, idle_match_pos));
                }
                if self.policy.monolithic_prefix_store {
                    self.deferred_alloc_failures += 1;
                    return None;
                }
            }
        }

        if let Some(hyst) = self.policy.pressure_hysteresis {
            let projected_util = (self.cell_pool_used_cells + target) as f64 / cap.max(1) as f64;
            if projected_util >= hyst.high_watermark {
                self.under_pressure = true;
                while !self.idle_slots.is_empty()
                    && ((self.cell_pool_used_cells + target) as f64 / cap.max(1) as f64
                        > hyst.low_watermark
                        || self.cell_pool_free() < target)
                {
                    self.evict_one_idle_slot_lru();
                }
                self.update_pressure_state(hyst);
            }
        }

        if self.cell_pool_free() >= target {
            self.cell_pool_used_cells += target;
            return Some((target, 0));
        }
        if !self.idle_slots.is_empty() {
            while self.cell_pool_free() < target && self.evict_one_idle_slot_lru() {}
            if self.cell_pool_free() >= target {
                self.cell_pool_used_cells += target;
                return Some((target, 0));
            }
        }
        if self.cell_pool_free() >= needed {
            self.cell_pool_used_cells += needed;
            return Some((needed, 0));
        }
        self.deferred_alloc_failures += 1;
        None
    }

    fn evict_one_whole_slot_ram_gdn(&mut self) -> bool {
        let Some(victim_key) = self.whole_slot_ram_gdn.keys().min().copied() else {
            return false;
        };
        if let Some((_, gdn_b)) = self.whole_slot_ram_gdn.remove(&victim_key) {
            self.whole_slot_ram_gdn_bytes = self.whole_slot_ram_gdn_bytes.saturating_sub(gdn_b);
            return true;
        }
        false
    }

    fn try_resume_waiting_growth_slots(&mut self) {
        let cap = self.effective_cell_pool_cap();
        loop {
            let mut idx = 0usize;
            while idx < self.active_slots.len() {
                if self.active_slots[idx].phase != SlotPhase::WaitingGrowth {
                    idx += 1;
                    continue;
                }
                let leased = self.active_slots[idx].cells_leased;
                let needed = (self.active_slots[idx].prompt_tokens
                    + self.active_slots[idx].decode_tokens_total)
                    .min(cap);
                let min_extra = needed.saturating_sub(leased);
                if self.cell_pool_free() >= min_extra {
                    let target = grow_target(leased, needed, cap);
                    let extra = target.saturating_sub(leased);
                    let alloc = if self.cell_pool_free() >= extra {
                        extra
                    } else {
                        min_extra
                    };
                    self.cell_pool_used_cells += alloc;
                    self.active_slots[idx].cells_leased += alloc;
                    self.active_slots[idx].phase = SlotPhase::Decoding;
                }
                idx += 1;
            }

            let has_progress = self
                .active_slots
                .iter()
                .any(|s| matches!(s.phase, SlotPhase::Prefilling | SlotPhase::Decoding));
            if has_progress {
                break;
            }
            let Some(pos) = self
                .active_slots
                .iter()
                .position(|s| s.phase == SlotPhase::WaitingGrowth)
            else {
                break;
            };

            // Deadlock breaker: clamp the oldest waiting slot to its leased cells; if zero decode
            // steps fit, complete it immediately and loop so remaining waiting slots can resume.
            let leased = self.active_slots[pos].cells_leased;
            let prompt = self.active_slots[pos].prompt_tokens;
            let avail_decode = leased.saturating_sub(prompt);
            self.active_slots[pos].remaining_decode_steps = self.active_slots[pos]
                .remaining_decode_steps
                .min(avail_decode);
            if self.active_slots[pos].remaining_decode_steps == 0 {
                let finished = self.active_slots.swap_remove(pos);
                self.complete_finished_slot(finished);
                continue;
            }
            self.active_slots[pos].phase = SlotPhase::Decoding;
            break;
        }
    }

    fn dispatch_gpu_work(&mut self) {
        if self.gpu_compute_busy_until_ns > self.now_ns {
            return;
        }
        self.prune_cancelled_queue_entries();
        self.try_resume_waiting_growth_slots();

        if self.active_slots.len() < self.hw.max_seqs
            && let Some(pos) = self.pick_next_request_pos()
        {
            let req_id = self.ready_queue[pos];
            let req = self.trace.requests[req_id].clone();

            let slot_ok = if !self.policy.session_parking_enabled
                && !self.policy.whole_slot_idle_ram_park
                && self.active_slots.len() + self.idle_slots.len() >= self.hw.max_seqs
            {
                if !self.idle_slots.is_empty() {
                    self.evict_one_idle_slot_lru()
                } else {
                    false
                }
            } else {
                true
            };

            if slot_ok
                && let Some((leased_cells, idle_match_pos)) =
                    self.try_lease_cells_for_admission(&req)
            {
                self.ready_queue.remove(pos);
                self.execute_prefill_and_first_token(req_id, leased_cells, idle_match_pos);
                return;
            }
        }

        if !self.decode_tick_scheduled
            && self
                .active_slots
                .iter()
                .any(|s| s.phase == SlotPhase::Decoding)
        {
            self.launch_batched_decode_window();
        }
    }

    fn classify_monolithic_prefix(
        &mut self,
        req: &SimRequest,
        eff_scope: TenantCacheScope,
        idle_match_pos: usize,
    ) -> PrefixClassification {
        let full_prefix_blocks = req.prefix_tokens / self.hw.block_tokens;
        let max_pos = req.prefix_tokens.min(req.total_tokens().saturating_sub(1));
        let bounded_idle = idle_match_pos.min(max_pos);

        let snap_idx_opt = self
            .monolithic_snapshots
            .iter()
            .enumerate()
            .filter(|(_, s)| {
                s.scope == eff_scope
                    && ((s.prefix_seed == req.prefix_seed && s.branch_id == req.branch_id)
                        || (req.shared_prefix_seed == Some(s.prefix_seed)
                            && s.token_pos <= req.shared_prefix_tokens))
                    && s.token_pos <= max_pos
            })
            .max_by_key(|(_, s)| s.token_pos)
            .map(|(i, _)| i);

        let snap_match_pos = snap_idx_opt
            .map(|i| self.monolithic_snapshots[i].token_pos)
            .unwrap_or(0);
        let matched_tokens = bounded_idle.max(snap_match_pos).min(req.prefix_tokens);
        let matched_blocks = (matched_tokens / self.hw.block_tokens).min(full_prefix_blocks);
        self.total_prefix_blocks_requested += full_prefix_blocks as u64;

        let mut ram_runs = Vec::new();
        let mut missing_from_gpu = 0usize;
        if bounded_idle >= snap_match_pos && bounded_idle > 0 {
            self.gpu_hits += matched_blocks as u64;
        } else if let Some(si) = snap_idx_opt {
            self.monolithic_snapshots[si].last_access_ns = self.now_ns;
            let snap_bytes = self.monolithic_snapshots[si].bytes;
            self.ram_hits += matched_blocks as u64;
            missing_from_gpu += matched_blocks;
            ram_runs.push((matched_blocks.max(1), snap_bytes));
        }
        missing_from_gpu += full_prefix_blocks.saturating_sub(matched_blocks);
        let prefix_miss_tokens = req.prefix_tokens.saturating_sub(matched_tokens);
        PrefixClassification {
            lcp_kv_blocks: matched_blocks,
            missing_from_gpu,
            gap_tokens: 0,
            prefix_miss_tokens,
            peer_runs: Vec::new(),
            ram_runs,
            nvme_runs: Vec::new(),
            anchor_tier: None,
        }
    }

    fn classify_block_dedup_prefix(
        &mut self,
        req: &SimRequest,
        all_descs: &[BlockDesc],
        eff_scope: TenantCacheScope,
        block_bytes: u64,
    ) -> PrefixClassification {
        let full_prefix_blocks = req.prefix_tokens / self.hw.block_tokens;
        let max_anchor_pos = req.prefix_tokens.min(req.total_tokens().saturating_sub(1));
        let mut peer_runs: Vec<(usize, u64)> = Vec::new();
        let mut ram_runs: Vec<(usize, u64)> = Vec::new();
        let mut nvme_runs: Vec<(usize, u64)> = Vec::new();
        let mut last_tier: Option<StorageTier> = None;
        let mut last_idx: Option<usize> = None;
        let mut hit_gap = false;
        let mut lcp_kv_blocks = 0usize;
        let mut missing_from_gpu = 0usize;
        let mut deepest_anchor_pos = 0usize;
        let mut deepest_anchor_tier: Option<StorageTier> = None;

        for desc in all_descs.iter().take(full_prefix_blocks) {
            self.total_prefix_blocks_requested += 1;
            if hit_gap {
                missing_from_gpu += 1;
                continue;
            }
            let meta_opt = self.blocks.get(&desc.key).cloned();
            let tier = meta_opt.as_ref().map_or(StorageTier::Dropped, |m| m.tier);
            if tier == StorageTier::Dropped {
                hit_gap = true;
                missing_from_gpu += 1;
                last_tier = None;
                last_idx = None;
                continue;
            }

            lcp_kv_blocks += 1;
            if let Some(m) = &meta_opt {
                if m.raw_scope != req.scope && !self.policy.tenant_isolation_enforced {
                    self.cross_tenant_hits += 1;
                }
                if m.last_access_ns < self.now_ns || desc.block_idx < full_prefix_blocks {
                    self.dedup_blocks_reused += 1;
                }
                if let Some(tag) = m.prefetched_tag
                    && !tag.accounted
                {
                    self.prefetch_hits += 1;
                    if let Some(mut_m) = self.blocks.get_mut(&desc.key)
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
            }

            let block_end_pos = (desc.block_idx + 1) * self.hw.block_tokens;
            if block_end_pos <= max_anchor_pos {
                let ak = AnchorKey {
                    scope: eff_scope,
                    block_digest: desc.key.content_digest,
                    token_pos: block_end_pos,
                };
                if let Some(a) = self.anchors.get_mut(&ak)
                    && a.tier != StorageTier::Dropped
                {
                    a.last_access_ns = self.now_ns;
                    if a.token_pos >= deepest_anchor_pos {
                        deepest_anchor_pos = a.token_pos;
                        deepest_anchor_tier = Some(a.tier);
                    }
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
                        desc.block_idx,
                        block_bytes,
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
                        desc.block_idx,
                        block_bytes,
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
                        desc.block_idx,
                        block_bytes,
                    );
                }
                StorageTier::Dropped => {}
            }
        }

        let lcp_kv_tokens = lcp_kv_blocks * self.hw.block_tokens;
        if self.policy.whole_slot_idle_ram_park
            && lcp_kv_blocks > 0
            && let Some(&(parked_pos, _)) =
                self.whole_slot_ram_gdn.get(&(eff_scope, req.prefix_seed))
        {
            let bounded_pos = parked_pos.min(lcp_kv_tokens);
            if bounded_pos > deepest_anchor_pos {
                deepest_anchor_pos = bounded_pos;
                deepest_anchor_tier = Some(StorageTier::HostRam);
            }
        }

        let gap_tokens = lcp_kv_tokens.saturating_sub(deepest_anchor_pos);
        let prefix_miss_tokens = req.prefix_tokens.saturating_sub(lcp_kv_tokens);
        let anchor_tier = (deepest_anchor_pos > 0)
            .then_some(deepest_anchor_tier)
            .flatten();
        PrefixClassification {
            lcp_kv_blocks,
            missing_from_gpu,
            gap_tokens,
            prefix_miss_tokens,
            peer_runs,
            ram_runs,
            nvme_runs,
            anchor_tier,
        }
    }

    fn materialize_gpu_blocks(
        &mut self,
        req: &SimRequest,
        eff_scope: TenantCacheScope,
        all_descs: &[BlockDesc],
        lcp_kv_blocks: usize,
        block_bytes: u64,
    ) -> MaterializedSlotBlocks {
        let total_tokens = req.total_tokens();
        let full_prefix_blocks = req.prefix_tokens / self.hw.block_tokens;
        let mut pinned = Vec::with_capacity(all_descs.len());
        let mut unpin_cursor = 0usize;
        let mut slot_keys = Vec::with_capacity(all_descs.len());
        let mut shared_root_key = None;
        let mut fork_key = None;
        let mut pre_think_key = None;
        let mut post_decode_key = None;

        let shared_blocks = if req.shared_prefix_seed.is_some() {
            (req.shared_prefix_tokens / self.hw.block_tokens).min(all_descs.len())
        } else {
            0
        };
        let full_end_blocks = (total_tokens / self.hw.block_tokens).min(all_descs.len());

        for desc in all_descs {
            let key = desc.key;
            let idx = desc.block_idx;
            let newly_generated = desc.is_newly_generated || idx >= lcp_kv_blocks;
            slot_keys.push((idx, key, newly_generated));
            if shared_blocks > 0 && idx + 1 == shared_blocks {
                shared_root_key = Some(((idx + 1) * self.hw.block_tokens, key));
            }
            if (req.expected_sharers > 1 || req.branch_id > 0)
                && full_prefix_blocks > 0
                && idx + 1 == full_prefix_blocks
            {
                fork_key = Some(((idx + 1) * self.hw.block_tokens, key));
            } else if full_prefix_blocks > 0 && idx + 1 == full_prefix_blocks {
                pre_think_key = Some(((idx + 1) * self.hw.block_tokens, key));
            }
            if full_end_blocks > 0 && idx + 1 == full_end_blocks {
                post_decode_key = Some(((idx + 1) * self.hw.block_tokens, key));
            }

            if newly_generated && let Some(old_bytes) = self.blocks.get(&key).map(|m| m.bytes) {
                self.clear_shadow_copies(&key, old_bytes);
            }

            if !self.gpu_blocks.contains(&key) {
                while !self.evict_tier_for_bytes(StorageTier::PrimaryGpu, block_bytes) {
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
                if self.gpu_used_bytes + block_bytes <= self.hw.primary_pool_bytes {
                    self.insert_into_tier_accounting(key, StorageTier::PrimaryGpu, block_bytes);
                }
            }

            let tier_now = self.fastest_resident_tier(&key);
            let in_gpu = self.gpu_blocks.contains(&key);
            if let Some(m) = self.blocks.get_mut(&key) {
                if in_gpu {
                    m.bytes = block_bytes;
                    m.active_pins += 1;
                    if newly_generated {
                        m.dirty = true;
                        m.dirty_version += 1;
                    }
                }
                m.tier = tier_now;
                m.last_access_ns = self.now_ns;
                m.known_sharers = m.known_sharers.max(req.expected_sharers);
                m.multi_turn_active = req.multi_turn_active;
                m.superseded = false;
            } else {
                self.blocks.insert(
                    key,
                    BlockMeta {
                        scope: eff_scope,
                        raw_scope: req.scope,
                        prefix_seed: req.prefix_seed,
                        block_idx: idx,
                        bytes: block_bytes,
                        tier: tier_now,
                        clean_in_peer: false,
                        clean_in_ram: false,
                        clean_in_nvme: false,
                        dirty: newly_generated,
                        dirty_version: 1,
                        last_access_ns: self.now_ns,
                        active_pins: usize::from(in_gpu),
                        known_sharers: req.expected_sharers.max(1),
                        multi_turn_active: req.multi_turn_active,
                        superseded: false,
                        hint_retained_until_ns: 0,
                        pending_deadline_ns: None,
                        prefetched_tag: None,
                    },
                );
            }
            if in_gpu {
                pinned.push(key);
            }
        }
        MaterializedSlotBlocks {
            pinned,
            slot_keys,
            shared_root_key,
            fork_key,
            pre_think_key,
            post_decode_key,
        }
    }

    fn execute_prefill_and_first_token(
        &mut self,
        req_id: usize,
        leased_cells: usize,
        idle_match_pos: usize,
    ) {
        let req = self.trace.requests[req_id].clone();
        self.active_hint_for_session.remove(&req.session_id);

        let queue_wait_ms = (self.now_ns.saturating_sub(req.arrival_ns)) as f64 / 1e6;
        let total_tokens = req.total_tokens();
        let all_descs = self.keys_for_request(&req);
        let eff_scope = self.effective_scope(req.scope);
        let block_bytes = self.hw.kv_block_bytes(self.policy.kv_footprint_scale);

        let cls = if self.policy.monolithic_prefix_store {
            self.classify_monolithic_prefix(&req, eff_scope, idle_match_pos)
        } else {
            self.classify_block_dedup_prefix(&req, &all_descs, eff_scope, block_bytes)
        };
        let lcp_kv_blocks = cls.lcp_kv_blocks;
        let gap_tokens = cls.gap_tokens;
        let prefix_miss_tokens = cls.prefix_miss_tokens;
        let peer_runs = cls.peer_runs;
        let ram_runs = cls.ram_runs;
        let nvme_runs = cls.nvme_runs;
        let anchor_transfer_tier = cls.anchor_tier;
        self.recall_fault_blocks += cls.missing_from_gpu as u64;

        let mut per_layer_ns = vec![0u64; self.hw.attn_layers];
        let mut total_peer_bytes = 0u64;
        let mut total_pcie_bytes = 0u64;
        let mut total_nvme_read_bytes = 0u64;
        let mut total_nvme_ops = 0u64;
        let mut peer_xfer_ns = 0u64;
        let mut pcie_xfer_ns = 0u64;
        let mut nvme_xfer_ns = 0u64;

        for (run_blocks, run_bytes) in &peer_runs {
            total_peer_bytes += *run_bytes;
            let pl = self.transfer_per_layer_ns(
                StorageTier::PeerGpu,
                StorageTier::PrimaryGpu,
                *run_blocks,
                *run_bytes,
            );
            peer_xfer_ns += pl * self.hw.attn_layers as u64;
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
            pcie_xfer_ns += pl * self.hw.attn_layers as u64;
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
            nvme_xfer_ns += pl_nvme * self.hw.attn_layers as u64;
            pcie_xfer_ns += pl_pcie * self.hw.attn_layers as u64;
            for slot in &mut per_layer_ns {
                *slot += pl_nvme + pl_pcie;
            }
        }

        let mut anchor_restore_ns = 0u64;
        if let Some(a_tier) = anchor_transfer_tier {
            let a_bytes = self.hw.gdn_checkpoint_bytes;
            match a_tier {
                StorageTier::HostRam => {
                    total_pcie_bytes += a_bytes;
                    let dur = self.transfer_duration_ns(
                        StorageTier::HostRam,
                        StorageTier::PrimaryGpu,
                        1,
                        a_bytes,
                    );
                    pcie_xfer_ns += dur;
                    anchor_restore_ns = dur;
                }
                StorageTier::LocalNvme => {
                    total_nvme_read_bytes += a_bytes;
                    total_pcie_bytes += a_bytes;
                    total_nvme_ops += 1;
                    let d_nvme = self.transfer_duration_ns(
                        StorageTier::LocalNvme,
                        StorageTier::HostRam,
                        1,
                        a_bytes,
                    );
                    let d_pcie = self.transfer_duration_ns(
                        StorageTier::HostRam,
                        StorageTier::PrimaryGpu,
                        1,
                        a_bytes,
                    );
                    nvme_xfer_ns += d_nvme;
                    pcie_xfer_ns += d_pcie;
                    anchor_restore_ns = d_nvme + d_pcie;
                }
                _ => {}
            }
        }

        let total_transfer_ns: u64 = per_layer_ns.iter().sum::<u64>() + anchor_restore_ns;
        let mut link_delay_ns = 0u64;
        if total_peer_bytes > 0 {
            link_delay_ns =
                link_delay_ns.max(self.peer_p2p_busy_until_ns.saturating_sub(self.now_ns));
        }
        if total_pcie_bytes > 0 {
            link_delay_ns = link_delay_ns.max(self.pcie_busy_until_ns.saturating_sub(self.now_ns));
        }
        if total_nvme_read_bytes > 0 {
            link_delay_ns = link_delay_ns.max(self.nvme_busy_until_ns.saturating_sub(self.now_ns));
        }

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
                if wasted_peer > 0 {
                    self.peer_p2p_busy_until_ns = self.peer_p2p_busy_until_ns.max(self.now_ns)
                        + (peer_xfer_ns as f64 * frac) as u64;
                }
                if wasted_pcie > 0 {
                    self.pcie_busy_until_ns = self.pcie_busy_until_ns.max(self.now_ns)
                        + (pcie_xfer_ns as f64 * frac) as u64;
                }
                if wasted_nvme > 0 {
                    self.nvme_busy_until_ns = self.nvme_busy_until_ns.max(self.now_ns)
                        + (nvme_xfer_ns as f64 * frac) as u64;
                }
                let ep = self.cost_estimator.energy_profile();
                self.wasted_prefetch_bytes += wasted_pcie + wasted_peer + wasted_nvme;
                self.wasted_prefetch_joules +=
                    ep.estimate_energy_j(TransferChannel::HostToDevicePcie, wasted_pcie, 0.0)
                        + ep.estimate_energy_j(TransferChannel::PeerLink, wasted_peer, 0.0)
                        + ep.estimate_energy_j(TransferChannel::NvmeRead, wasted_nvme, 0.0);
                self.cancelled_req_ids.insert(req_id);
                self.cancelled_requests += 1;
                let abort_done_ns = cancel_at_ns.max(self.now_ns + 500_000);
                self.record_gpu_active_interval(self.now_ns, abort_done_ns);
                self.gpu_compute_busy_until_ns = abort_done_ns;
                self.active_slots.push(ActiveSlot {
                    req_id,
                    effective_scope: eff_scope,
                    prefix_seed: req.prefix_seed,
                    branch_id: req.branch_id,
                    prompt_tokens: total_tokens,
                    cells_leased: leased_cells,
                    remaining_decode_steps: 0,
                    phase: SlotPhase::Prefilling,
                    pinned_keys: Vec::new(),
                    all_keys: Vec::new(),
                    shared_root_key: None,
                    fork_key: None,
                    pre_think_key: None,
                    post_decode_key: None,
                    decode_tokens_total: 0,
                });
                self.push_event(abort_done_ns, SimEventKind::FirstTokenComplete(req_id));
                return;
            }
        }

        // Charge completed transfers and advance busy clocks for the links used.
        self.peer_p2p_bytes_transferred += total_peer_bytes;
        self.pcie_bytes_transferred += total_pcie_bytes;
        self.nvme_bytes_transferred += total_nvme_read_bytes;
        self.nvme_bytes_read += total_nvme_read_bytes;
        self.nvme_io_ops += total_nvme_ops;
        if peer_xfer_ns > 0 {
            self.peer_p2p_busy_until_ns =
                self.peer_p2p_busy_until_ns.max(self.now_ns) + peer_xfer_ns;
        }
        if pcie_xfer_ns > 0 {
            self.pcie_busy_until_ns = self.pcie_busy_until_ns.max(self.now_ns) + pcie_xfer_ns;
        }
        if nvme_xfer_ns > 0 {
            self.nvme_busy_until_ns = self.nvme_busy_until_ns.max(self.now_ns) + nvme_xfer_ns;
        }

        let decode_step_scale =
            1.0 + 0.25 * (self.policy.kv_footprint_scale.saturating_sub(1)) as f64;
        let effective_decode_step_ms = self.hw.decode_step_ms * decode_step_scale;
        let compute_layer_ns =
            ((effective_decode_step_ms / self.hw.attn_layers as f64) * 1e6) as u64;
        let restore_plus_step_ns = match self.policy.restore {
            RestoreMode::BulkBarrier => total_transfer_ns + (effective_decode_step_ms * 1e6) as u64,
            RestoreMode::LayerPipelined => {
                let mut ns = per_layer_ns[0];
                for &pl in &per_layer_ns[1..] {
                    ns += compute_layer_ns.max(pl);
                }
                ns + compute_layer_ns + anchor_restore_ns
            }
        };
        let restore_stall_only_ns =
            restore_plus_step_ns.saturating_sub((effective_decode_step_ms * 1e6) as u64);

        let gdn_replay_ms = (gap_tokens as f64 / self.hw.gdn_replay_tok_s) * 1000.0;
        let base_prefill_tokens = req.new_tokens;
        let recompute_prefill_tokens = prefix_miss_tokens;
        let prefill_tokens = base_prefill_tokens + recompute_prefill_tokens;
        let new_prefill_ms = (prefill_tokens as f64 / self.hw.prefill_tok_s) * 1000.0;

        self.recompute_tokens += (gap_tokens + prefix_miss_tokens) as u64;
        self.recurrent_replay_ms += gdn_replay_ms;
        self.total_tokens_served += req.new_tokens as u64;

        let active_compute_s = (base_prefill_tokens as f64 / self.hw.prefill_tok_s)
            + (effective_decode_step_ms / 1000.0);
        let recompute_s =
            (gdn_replay_ms / 1000.0) + (recompute_prefill_tokens as f64 / self.hw.prefill_tok_s);
        let stall_s = (link_delay_ns + restore_stall_only_ns) as f64 / 1e9;
        self.active_compute_joules += self.hw.prefill_power_w * active_compute_s;
        self.recompute_joules += self.hw.prefill_power_w * recompute_s;
        self.gpu_stall_joules += self.hw.stall_power_w * stall_s;

        let mat =
            self.materialize_gpu_blocks(&req, eff_scope, &all_descs, lcp_kv_blocks, block_bytes);

        let gdn_replay_ns = (gdn_replay_ms * 1e6) as u64;
        let new_prefill_ns = (new_prefill_ms * 1e6) as u64;
        let exec_dur_ns = link_delay_ns + restore_plus_step_ns + gdn_replay_ns + new_prefill_ns;
        let ttft_done_ns = self.now_ns + exec_dur_ns;
        self.record_gpu_active_interval(self.now_ns, ttft_done_ns);
        self.gpu_compute_busy_until_ns = ttft_done_ns;

        let restore_stall_ms = (link_delay_ns + restore_stall_only_ns) as f64 / 1e6 + gdn_replay_ms;
        let ttft_ms = queue_wait_ms + (exec_dur_ns as f64 / 1e6);
        let met_slo = ttft_ms <= req.ttft_slo_ms;
        let decode_steps = req.decode_steps();
        let completed_tokens = (req.new_tokens + decode_steps) as u64;
        if met_slo {
            self.timely_tokens_served += completed_tokens;
        }

        self.results.push(RequestExecResult {
            req_id,
            completion_ns: ttft_done_ns,
            ttft_ms,
            resume_stall_ms: (req.prefix_tokens > 0).then_some(restore_stall_ms),
            queue_wait_ms,
            cold_wait_ms: (req.kind == RequestKind::ColdLongContext).then_some(queue_wait_ms),
            met_slo,
            completed_tokens,
        });

        self.active_slots.push(ActiveSlot {
            req_id,
            effective_scope: eff_scope,
            prefix_seed: req.prefix_seed,
            branch_id: req.branch_id,
            prompt_tokens: total_tokens,
            cells_leased: leased_cells,
            remaining_decode_steps: decode_steps,
            phase: SlotPhase::Prefilling,
            pinned_keys: mat.pinned,
            all_keys: mat.slot_keys,
            shared_root_key: mat.shared_root_key,
            fork_key: mat.fork_key,
            pre_think_key: mat.pre_think_key,
            post_decode_key: mat.post_decode_key,
            decode_tokens_total: decode_steps,
        });

        self.push_event(ttft_done_ns, SimEventKind::FirstTokenComplete(req_id));
    }

    fn handle_first_token_complete(&mut self, req_id: usize) {
        if self.cancelled_req_ids.contains(&req_id) {
            if let Some(pos) = self.active_slots.iter().position(|s| s.req_id == req_id) {
                let slot = self.active_slots.swap_remove(pos);
                self.cell_pool_used_cells =
                    self.cell_pool_used_cells.saturating_sub(slot.cells_leased);
                for key in slot.pinned_keys {
                    if let Some(m) = self.blocks.get_mut(&key) {
                        m.active_pins = m.active_pins.saturating_sub(1);
                    }
                }
            }
            self.dispatch_gpu_work();
            return;
        }

        let cap = self.effective_cell_pool_cap();
        if let Some(pos) = self.active_slots.iter().position(|s| s.req_id == req_id) {
            let leased = self.active_slots[pos].cells_leased;
            let prompt_cells = self.active_slots[pos].prompt_tokens;
            let dec_total = self.active_slots[pos].decode_tokens_total;
            let needed = (prompt_cells + dec_total).min(cap);
            if needed <= leased {
                self.active_slots[pos].phase = SlotPhase::Decoding;
            } else {
                let target = grow_target(leased, needed, cap);
                let extra = target.saturating_sub(leased);
                if self.cell_pool_free() >= extra {
                    self.cell_pool_used_cells += extra;
                    self.active_slots[pos].cells_leased += extra;
                    self.active_slots[pos].phase = SlotPhase::Decoding;
                } else {
                    let min_extra = needed.saturating_sub(leased);
                    if self.cell_pool_free() >= min_extra {
                        self.cell_pool_used_cells += min_extra;
                        self.active_slots[pos].cells_leased += min_extra;
                        self.active_slots[pos].phase = SlotPhase::Decoding;
                    } else {
                        self.deferred_alloc_failures += 1;
                        self.active_slots[pos].phase = SlotPhase::WaitingGrowth;
                    }
                }
            }
        }
        self.dispatch_gpu_work();
    }

    fn launch_batched_decode_window(&mut self) {
        let decoding_slots: Vec<usize> = self
            .active_slots
            .iter()
            .filter(|s| s.phase == SlotPhase::Decoding && s.remaining_decode_steps > 0)
            .map(|s| s.remaining_decode_steps)
            .collect();
        if decoding_slots.is_empty() {
            return;
        }
        let batch_size = decoding_slots.len();
        let min_rem = decoding_slots.into_iter().min().unwrap_or(1);
        let steps = min_rem.min(8);
        let step_ms = self
            .hw
            .batched_decode_step_ms(batch_size, self.policy.kv_footprint_scale);
        let window_dur_ns = (steps as f64 * step_ms * 1e6).ceil() as u64;
        let done_ns = self.now_ns + window_dur_ns;

        self.record_gpu_active_interval(self.now_ns, done_ns);
        self.gpu_compute_busy_until_ns = done_ns;
        self.decode_tick_scheduled = true;
        self.active_compute_joules += self.hw.decode_power_w * (window_dur_ns as f64 / 1e9);
        self.total_tokens_served += (batch_size * steps) as u64;

        for slot in &mut self.active_slots {
            if slot.phase == SlotPhase::Decoding {
                slot.remaining_decode_steps = slot.remaining_decode_steps.saturating_sub(steps);
            }
        }
        self.push_event(done_ns, SimEventKind::BatchedDecodeComplete);
    }

    fn handle_batched_decode_complete(&mut self) {
        self.decode_tick_scheduled = false;
        let mut finished = Vec::new();
        let mut idx = 0;
        while idx < self.active_slots.len() {
            if self.active_slots[idx].phase == SlotPhase::Decoding
                && self.active_slots[idx].remaining_decode_steps == 0
            {
                finished.push(self.active_slots.swap_remove(idx));
            } else {
                idx += 1;
            }
        }
        for slot in finished {
            self.complete_finished_slot(slot);
        }
        self.dispatch_gpu_work();
    }

    fn complete_finished_slot(&mut self, slot: ActiveSlot) {
        let req = self.trace.requests[slot.req_id].clone();
        let total_blocks = req.total_tokens() / self.hw.block_tokens;

        if self.policy.session_parking_enabled {
            let async_saves = self.policy.pressure_hysteresis.is_some();
            if self.policy.ram_offload_enabled && self.policy.gdn_anchor_budget_bytes > 0 {
                if let Some((pos, key)) = slot.shared_root_key {
                    self.insert_anchor_in_tier(
                        AnchorKey {
                            scope: slot.effective_scope,
                            block_digest: key.content_digest,
                            token_pos: pos,
                        },
                        SemanticAnchorKind::Root,
                        pos,
                        StorageTier::HostRam,
                        req.expected_sharers.max(2),
                        true,
                    );
                }
                if let Some((pos, key)) = slot.fork_key {
                    self.insert_anchor_in_tier(
                        AnchorKey {
                            scope: slot.effective_scope,
                            block_digest: key.content_digest,
                            token_pos: pos,
                        },
                        SemanticAnchorKind::Fork,
                        pos,
                        StorageTier::HostRam,
                        req.expected_sharers.max(2),
                        req.multi_turn_active,
                    );
                } else if let Some((pos, key)) = slot.pre_think_key {
                    self.insert_anchor_in_tier(
                        AnchorKey {
                            scope: slot.effective_scope,
                            block_digest: key.content_digest,
                            token_pos: pos,
                        },
                        SemanticAnchorKind::TurnPreThink,
                        pos,
                        StorageTier::HostRam,
                        req.expected_sharers.max(1),
                        req.multi_turn_active,
                    );
                }
                if let Some((pos, key)) = slot.post_decode_key {
                    self.insert_anchor_in_tier(
                        AnchorKey {
                            scope: slot.effective_scope,
                            block_digest: key.content_digest,
                            token_pos: pos,
                        },
                        SemanticAnchorKind::PostDecode,
                        pos,
                        StorageTier::HostRam,
                        req.expected_sharers.max(1),
                        req.multi_turn_active,
                    );
                }
            }

            if let Some(hyst) = self.policy.pressure_hysteresis {
                let pressured = self.update_pressure_state(hyst);
                if !pressured {
                    let stamp = self.now_ns;
                    self.idle_slots.push(IdleSlot {
                        effective_scope: slot.effective_scope,
                        prefix_seed: slot.prefix_seed,
                        branch_id: slot.branch_id,
                        tokens_held: req.total_tokens(),
                        cells_leased: slot.cells_leased,
                        last_used_ns: stamp,
                        pinned_keys: slot.pinned_keys,
                        all_keys: slot.all_keys,
                    });
                    let timeout_ns = (hyst.idle_timeout_ms.max(1.0) * 1e6) as u64;
                    self.push_event(
                        stamp + timeout_ns,
                        SimEventKind::IdleSlotTimeout {
                            last_used_ns: stamp,
                        },
                    );
                } else {
                    self.park_dirty_slot_keys(&slot.all_keys, async_saves);
                    for key in slot.pinned_keys {
                        if let Some(m) = self.blocks.get_mut(&key) {
                            m.active_pins = m.active_pins.saturating_sub(1);
                            m.last_access_ns = self.now_ns;
                        }
                    }
                    self.cell_pool_used_cells =
                        self.cell_pool_used_cells.saturating_sub(slot.cells_leased);
                    self.reclaimed_cells_total += slot.cells_leased as u64;
                    while !self.idle_slots.is_empty() && self.update_pressure_state(hyst) {
                        self.evict_one_idle_slot_lru();
                    }
                }
            } else {
                self.park_dirty_slot_keys(&slot.all_keys, false);
                for key in slot.pinned_keys {
                    if let Some(m) = self.blocks.get_mut(&key) {
                        m.active_pins = m.active_pins.saturating_sub(1);
                        m.last_access_ns = self.now_ns;
                    }
                }
                self.cell_pool_used_cells =
                    self.cell_pool_used_cells.saturating_sub(slot.cells_leased);
                self.reclaimed_cells_total += slot.cells_leased as u64;
            }
        } else if self.policy.monolithic_prefix_store {
            // Baseline `ArmA`: saves `SaveKind::Root` (up to 2) + full monolithic RAM snapshot
            // and retains at most 1 idle slot in `Pool::free` (`idle_trim: None`), immediately
            // dropping any excess finished session.
            if let Some(root_seed) = req.shared_prefix_seed
                && req.shared_prefix_tokens > 0
            {
                self.save_monolithic_snapshot(
                    slot.effective_scope,
                    root_seed,
                    0,
                    req.shared_prefix_tokens,
                    true,
                );
            }
            self.save_monolithic_snapshot(
                slot.effective_scope,
                slot.prefix_seed,
                slot.branch_id,
                req.total_tokens(),
                false,
            );
            if self.idle_slots.is_empty() {
                self.idle_slots.push(IdleSlot {
                    effective_scope: slot.effective_scope,
                    prefix_seed: slot.prefix_seed,
                    branch_id: slot.branch_id,
                    tokens_held: req.total_tokens(),
                    cells_leased: slot.cells_leased,
                    last_used_ns: self.now_ns,
                    pinned_keys: slot.pinned_keys,
                    all_keys: Vec::new(),
                });
            } else {
                for key in slot.pinned_keys {
                    if let Some(m) = self.blocks.get_mut(&key) {
                        m.active_pins = m.active_pins.saturating_sub(1);
                        m.last_access_ns = self.now_ns;
                    }
                }
                self.cell_pool_used_cells =
                    self.cell_pool_used_cells.saturating_sub(slot.cells_leased);
            }
        } else if self.policy.whole_slot_idle_ram_park {
            // `RefIdleSlotRamPark`: parks whole slot KV blocks and GDN state into HostRam,
            // charging PCIe D2H and releasing all `CellLease` cells.
            if self.policy.ram_offload_enabled {
                for &(_, key, newly_generated) in &slot.all_keys {
                    let Some(meta) = self.blocks.get(&key).cloned() else {
                        continue;
                    };
                    if !newly_generated && meta.clean_in_ram {
                        continue;
                    }
                    let bytes_needed = if self.ram_blocks.contains(&key) {
                        0
                    } else {
                        meta.bytes
                    };
                    if self.evict_tier_for_bytes(StorageTier::HostRam, bytes_needed) {
                        let bytes = meta.bytes;
                        self.pcie_bytes_transferred += bytes;
                        let dur_ns = self.transfer_duration_ns(
                            StorageTier::PrimaryGpu,
                            StorageTier::HostRam,
                            1,
                            bytes,
                        );
                        let start = self.pcie_busy_until_ns.max(self.now_ns);
                        self.pcie_busy_until_ns = start + dur_ns;
                        self.insert_into_tier_accounting(key, StorageTier::HostRam, bytes);
                        let tier_now = self.fastest_resident_tier(&key);
                        if let Some(m) = self.blocks.get_mut(&key) {
                            m.clean_in_ram = self.ram_blocks.contains(&key);
                            m.dirty = false;
                            m.tier = tier_now;
                        }
                    }
                }
                let gdn_bytes = self.hw.gdn_checkpoint_bytes;
                let parked_pos = (req.total_tokens() / self.hw.block_tokens) * self.hw.block_tokens;
                let gdn_key = (slot.effective_scope, slot.prefix_seed);
                let gdn_needed = if self.whole_slot_ram_gdn.contains_key(&gdn_key) {
                    0
                } else {
                    gdn_bytes
                };
                if self.evict_tier_for_bytes(StorageTier::HostRam, gdn_needed)
                    && self.ram_used_bytes() + gdn_needed <= self.hw.ram_pool_bytes
                {
                    self.pcie_bytes_transferred += gdn_bytes;
                    let dur_ns = self.transfer_duration_ns(
                        StorageTier::PrimaryGpu,
                        StorageTier::HostRam,
                        1,
                        gdn_bytes,
                    );
                    let start = self.pcie_busy_until_ns.max(self.now_ns);
                    self.pcie_busy_until_ns = start + dur_ns;
                    if self
                        .whole_slot_ram_gdn
                        .insert(gdn_key, (parked_pos, gdn_bytes))
                        .is_none()
                    {
                        self.whole_slot_ram_gdn_bytes += gdn_bytes;
                    }
                    self.peak_ram_bytes = self.peak_ram_bytes.max(self.ram_used_bytes());
                }
            }
            for key in slot.pinned_keys {
                if let Some(m) = self.blocks.get_mut(&key) {
                    m.active_pins = m.active_pins.saturating_sub(1);
                    m.last_access_ns = self.now_ns;
                }
            }
            self.cell_pool_used_cells = self.cell_pool_used_cells.saturating_sub(slot.cells_leased);
            self.reclaimed_cells_total += slot.cells_leased as u64;
        } else {
            // `RefPreemptRecomputeOnly`: release slot cells cleanly without offloading.
            for key in slot.pinned_keys {
                if let Some(m) = self.blocks.get_mut(&key) {
                    m.active_pins = m.active_pins.saturating_sub(1);
                    m.last_access_ns = self.now_ns;
                }
            }
            self.cell_pool_used_cells = self.cell_pool_used_cells.saturating_sub(slot.cells_leased);
        }

        let epoch = self.pause_history.record_completion(
            req.session_id,
            LastSessionPrefix {
                scope: req.scope,
                prefix_seed: req.prefix_seed,
                shared_prefix_seed: req.shared_prefix_seed,
                shared_prefix_tokens: req.shared_prefix_tokens,
                total_blocks,
            },
            self.now_ns,
        );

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

        if self.policy.peer_tier_enabled
            && self.hw.has_peer_tier()
            && self.policy.peer_retention == PeerRetentionPolicy::PredictiveWarmCache
            && req.multi_turn_active
        {
            let descs = self.keys_for_request(&req);
            let warm_count = descs.len().min(32);
            let start_b = descs.len().saturating_sub(warm_count);
            for desc in &descs[start_b..] {
                let Some(meta) = self.blocks.get(&desc.key).cloned() else {
                    continue;
                };
                if meta.clean_in_peer {
                    continue;
                }
                if self.evict_tier_for_bytes(StorageTier::PeerGpu, meta.bytes) {
                    let dur_ns = self.transfer_duration_ns(
                        StorageTier::PrimaryGpu,
                        StorageTier::PeerGpu,
                        1,
                        meta.bytes,
                    );
                    let start = self.peer_p2p_busy_until_ns.max(self.now_ns);
                    self.peer_p2p_busy_until_ns = start + dur_ns;
                    self.peer_p2p_bytes_transferred += meta.bytes;
                    self.insert_into_tier_accounting(desc.key, StorageTier::PeerGpu, meta.bytes);
                    let tier_now = self.fastest_resident_tier(&desc.key);
                    if let Some(m) = self.blocks.get_mut(&desc.key) {
                        m.clean_in_peer = true;
                        m.tier = tier_now;
                    }
                }
            }
        }
    }

    fn finish_metrics(&mut self) -> SimulationMetrics {
        let ep = self.cost_estimator.energy_profile();
        // Account for any remaining unaccounted prefetched blocks at simulation end.
        for meta in self.blocks.values() {
            if let Some(tag) = meta.prefetched_tag
                && !tag.accounted
            {
                self.wasted_prefetch_bytes += tag.bytes;
                self.wasted_prefetch_joules +=
                    ep.estimate_energy_j(TransferChannel::HostToDevicePcie, tag.bytes, 0.0);
            }
        }
        // Account for trailing GPU idle/downclock window up to simulation end.
        self.record_gpu_active_interval(self.now_ns, self.now_ns);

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

        let dma_transfer_joules =
            ep.estimate_energy_j(
                TransferChannel::HostToDevicePcie,
                self.pcie_bytes_transferred,
                0.0,
            ) + ep.estimate_energy_j(
                TransferChannel::PeerLink,
                self.peer_p2p_bytes_transferred,
                0.0,
            ) + ep.estimate_energy_j(TransferChannel::NvmeRead, self.nvme_bytes_transferred, 0.0);
        let peer_device_idle_joules = if self.hw.has_peer_tier() && self.policy.peer_tier_enabled {
            22.0 * total_span_s
        } else {
            0.0
        };
        let total_joules = self.active_compute_joules
            + self.recompute_joules
            + self.gpu_stall_joules
            + self.idle_tail_joules
            + self.loaded_idle_joules
            + dma_transfer_joules
            + peer_device_idle_joules;
        let completed_tokens: u64 = self.results.iter().map(|r| r.completed_tokens).sum();
        let joules_per_token = total_joules / self.total_tokens_served.max(1) as f64;
        let joules_per_completed_tok = total_joules / completed_tokens.max(1) as f64;
        let joules_per_timely_tok = if self.timely_tokens_served > 0 {
            total_joules / self.timely_tokens_served as f64
        } else {
            f64::INFINITY
        };
        let tokens_per_joule = self.total_tokens_served as f64 / total_joules.max(1e-9);
        let nvme_write_amplification = if self.nvme_bytes_written == 0 {
            0.0
        } else {
            self.nvme_bytes_written as f64 / self.unique_dirty_nvme_bytes.max(1) as f64
        };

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
            joules_per_completed_tok,
            joules_per_timely_tok,
            tokens_per_joule,
            active_compute_joules: self.active_compute_joules,
            recompute_joules: self.recompute_joules,
            gpu_stall_joules: self.gpu_stall_joules,
            idle_tail_joules: self.idle_tail_joules,
            loaded_idle_joules: self.loaded_idle_joules,
            dma_transfer_joules,
            wasted_prefetch_joules: self.wasted_prefetch_joules,
            peer_device_idle_joules,
            reclaimed_cells_total: self.reclaimed_cells_total,
            dedup_blocks_reused: self.dedup_blocks_reused,
            nvme_write_amplification,
            deferred_alloc_failures: self.deferred_alloc_failures,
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
        assert_eq!(single.primary_kv_blocks, 1978);
        assert_eq!(single.block_bytes, 1_392_640);
        assert_eq!(single.kv_bytes_per_token, 10_880);
        assert_eq!(single.gdn_checkpoint_bytes, 65_863_680);
        assert_eq!(single.cell_pool_total_cells, 253_271);
        assert_eq!(single.initial_session_cells, 1_024);
        assert_eq!(single.max_seqs, 8);
        assert!(!single.has_peer_tier());
        assert!((single.compute_per_layer_ms() - 0.762).abs() < 1e-9);
        assert!((single.idle_power_w - 109.5).abs() < 1e-9);
        assert!((single.downclock_lag_s - 18.5).abs() < 1e-9);
        assert!((single.batched_decode_step_ms(1, 1) - 7.62).abs() < 1e-9);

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
                    shared_prefix_seed: None,
                    shared_prefix_tokens: 0,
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
                    shared_prefix_seed: None,
                    shared_prefix_tokens: 0,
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
                    shared_prefix_seed: None,
                    shared_prefix_tokens: 0,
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
                    shared_prefix_seed: None,
                    shared_prefix_tokens: 0,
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
        // When KV blocks fit in GPU VRAM (`W1_MultiUserChat`) without GDN anchor checkpoints
        // (`RefPreemptRecomputeOnly`), resumes hit KV cache and must pay forward GDN replay.
        let w1_trace = WorkloadTrace::generate(WorkloadId::W1_MultiUserChat, 333);
        let m_w1 = run_simulation(&hw, &PolicyArm::RefPreemptRecomputeOnly.policy(), &w1_trace)
            .expect("RefPreemptRecomputeOnly W1");
        assert!(m_w1.gpu_hit_rate_pct > 0.0);
        assert!(m_w1.recurrent_replay_ms > 0.0);
        assert!(m_w1.recompute_tokens > 0);

        // Under memory pressure (`W3_MemoryPressure`), evicted KV requires full prefill recompute.
        let w3_trace = WorkloadTrace::generate(WorkloadId::W3_MemoryPressure, 333);
        let m_w3 = run_simulation(&hw, &PolicyArm::RefPreemptRecomputeOnly.policy(), &w3_trace)
            .expect("RefPreemptRecomputeOnly W3");
        assert!(m_w3.recompute_tokens > 0);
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
            shared_prefix_seed: None,
            shared_prefix_tokens: 0,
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
                shared_prefix_seed: None,
                shared_prefix_tokens: 0,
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
                shared_prefix_seed: None,
                shared_prefix_tokens: 0,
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

    #[test]
    fn strict_lcp_never_counts_interior_blocks_and_couples_gdn_anchor_gap() {
        let hw = HardwareProfile::single_gpu_3090();
        let policy = PolicyArm::ArmE_CombinedEngineOnly.policy();
        let scope = TenantCacheScope::from_label("lcp-tenant");
        let trace = WorkloadTrace {
            workload_id: WorkloadId::W1_MultiUserChat,
            seed: 19,
            requests: vec![SimRequest {
                req_id: 0,
                session_id: 1,
                tenant_index: 0,
                scope,
                arrival_ns: 0,
                kind: RequestKind::MultiTurnResume,
                prefix_seed: 1111,
                prefix_tokens: 32 * 128,
                new_tokens: 256,
                branch_id: 0,
                pre_parked_on_nvme: false,
                ttft_slo_ms: 500.0,
                cancel_after_ms: None,
                expected_sharers: 1,
                multi_turn_active: false,
                shared_prefix_seed: None,
                shared_prefix_tokens: 0,
            }],
            hints: vec![],
        };

        // Case 1: Block 0 is missing while blocks 1..32 are in HostRam -> LCP must be 0.
        let mut sim_gap = Simulator::new(&hw, &policy, &trace);
        let descs = sim_gap.keys_for_request(&trace.requests[0]);
        for desc in descs.iter().skip(1).take(31) {
            sim_gap.blocks.insert(
                desc.key,
                BlockMeta {
                    scope: sim_gap.effective_scope(scope),
                    raw_scope: scope,
                    prefix_seed: 1111,
                    block_idx: desc.block_idx,
                    bytes: hw.block_bytes,
                    tier: StorageTier::HostRam,
                    clean_in_peer: false,
                    clean_in_ram: true,
                    clean_in_nvme: false,
                    dirty: false,
                    dirty_version: 0,
                    last_access_ns: 0,
                    active_pins: 0,
                    known_sharers: 1,
                    multi_turn_active: false,
                    superseded: false,
                    hint_retained_until_ns: 0,
                    pending_deadline_ns: None,
                    prefetched_tag: None,
                },
            );
            sim_gap.insert_into_tier_accounting(desc.key, StorageTier::HostRam, hw.block_bytes);
        }
        assert_eq!(sim_gap.cached_prefix_match_blocks(&trace.requests[0]), 0);
        sim_gap.run();
        let m_gap = sim_gap.finish_metrics();
        assert_eq!(m_gap.ram_hit_rate_pct, 0.0);
        assert_eq!(m_gap.recompute_tokens, 32 * 128);

        // Case 2: All 32 KV blocks exist in HostRam, but deepest GDN anchor is at 8 * 128 = 1024 ->
        // gap (4096 - 1024 = 3072 tokens) must require forward GDN replay.
        let mut sim_partial_anchor = Simulator::new(&hw, &policy, &trace);
        let eff_scope = sim_partial_anchor.effective_scope(scope);
        for desc in descs.iter().take(32) {
            sim_partial_anchor.blocks.insert(
                desc.key,
                BlockMeta {
                    scope: eff_scope,
                    raw_scope: scope,
                    prefix_seed: 1111,
                    block_idx: desc.block_idx,
                    bytes: hw.block_bytes,
                    tier: StorageTier::HostRam,
                    clean_in_peer: false,
                    clean_in_ram: true,
                    clean_in_nvme: false,
                    dirty: false,
                    dirty_version: 0,
                    last_access_ns: 0,
                    active_pins: 0,
                    known_sharers: 1,
                    multi_turn_active: false,
                    superseded: false,
                    hint_retained_until_ns: 0,
                    pending_deadline_ns: None,
                    prefetched_tag: None,
                },
            );
            sim_partial_anchor.insert_into_tier_accounting(
                desc.key,
                StorageTier::HostRam,
                hw.block_bytes,
            );
        }
        sim_partial_anchor.insert_anchor_in_tier(
            AnchorKey {
                scope: eff_scope,
                block_digest: descs[7].key.content_digest,
                token_pos: 8 * 128,
            },
            SemanticAnchorKind::Root,
            8 * 128,
            StorageTier::HostRam,
            1,
            true,
        );
        assert_eq!(
            sim_partial_anchor.cached_prefix_match_blocks(&trace.requests[0]),
            32
        );
        sim_partial_anchor.run();
        let m_partial = sim_partial_anchor.finish_metrics();
        assert_eq!(m_partial.ram_hit_rate_pct, 100.0);
        assert_eq!(m_partial.recompute_tokens, 24 * 128);

        // Case 3: Adding a PostDecode anchor at 32 * 128 = 4096 eliminates GDN replay completely.
        let mut sim_exact_anchor = Simulator::new(&hw, &policy, &trace);
        for desc in descs.iter().take(32) {
            sim_exact_anchor.blocks.insert(
                desc.key,
                BlockMeta {
                    scope: eff_scope,
                    raw_scope: scope,
                    prefix_seed: 1111,
                    block_idx: desc.block_idx,
                    bytes: hw.block_bytes,
                    tier: StorageTier::HostRam,
                    clean_in_peer: false,
                    clean_in_ram: true,
                    clean_in_nvme: false,
                    dirty: false,
                    dirty_version: 0,
                    last_access_ns: 0,
                    active_pins: 0,
                    known_sharers: 1,
                    multi_turn_active: false,
                    superseded: false,
                    hint_retained_until_ns: 0,
                    pending_deadline_ns: None,
                    prefetched_tag: None,
                },
            );
            sim_exact_anchor.insert_into_tier_accounting(
                desc.key,
                StorageTier::HostRam,
                hw.block_bytes,
            );
        }
        sim_exact_anchor.insert_anchor_in_tier(
            AnchorKey {
                scope: eff_scope,
                block_digest: descs[31].key.content_digest,
                token_pos: 32 * 128,
            },
            SemanticAnchorKind::PostDecode,
            32 * 128,
            StorageTier::HostRam,
            1,
            true,
        );
        sim_exact_anchor.run();
        let m_exact = sim_exact_anchor.finish_metrics();
        assert_eq!(m_exact.recompute_tokens, 0);
    }

    #[test]
    fn block_key_honors_tenant_isolation_toggle_on_shared_system_prefix() {
        let tenant_a = TenantCacheScope::from_label("client-alpha");
        let tenant_b = TenantCacheScope::from_label("client-beta");
        let shared_root_tokens = 4_224usize;
        let shared_seed = 0xCAFE_BEEFu64;

        // With isolation OFF, shared prefix blocks map to GLOBAL [0u8; 32].
        let k_a_off = BlockKey::compute_with_isolation(tenant_a, false, shared_seed, 0, 0);
        let k_b_off = BlockKey::compute_with_isolation(tenant_b, false, shared_seed, 0, 0);
        assert_eq!(k_a_off.scope, TenantCacheScope::GLOBAL);
        assert_eq!(k_a_off, k_b_off);

        // With isolation ON, distinct tenants produce strictly disjoint BlockKeys.
        let k_a_on = BlockKey::compute_with_isolation(tenant_a, true, shared_seed, 0, 0);
        let k_b_on = BlockKey::compute_with_isolation(tenant_b, true, shared_seed, 0, 0);
        assert_ne!(k_a_on, k_b_on);

        let hw = HardwareProfile::single_gpu_3090();
        let trace = WorkloadTrace {
            workload_id: WorkloadId::W1_MultiUserChat,
            seed: 91,
            requests: vec![
                SimRequest {
                    req_id: 0,
                    session_id: 1,
                    tenant_index: 0,
                    scope: tenant_a,
                    arrival_ns: 0,
                    kind: RequestKind::InteractiveChat,
                    prefix_seed: 1001,
                    prefix_tokens: 0,
                    new_tokens: shared_root_tokens + 512,
                    branch_id: 0,
                    pre_parked_on_nvme: false,
                    ttft_slo_ms: 1_000.0,
                    cancel_after_ms: None,
                    expected_sharers: 2,
                    multi_turn_active: false,
                    shared_prefix_seed: Some(shared_seed),
                    shared_prefix_tokens: shared_root_tokens,
                },
                SimRequest {
                    req_id: 1,
                    session_id: 2,
                    tenant_index: 1,
                    scope: tenant_b,
                    arrival_ns: 5_000_000_000,
                    kind: RequestKind::InteractiveChat,
                    prefix_seed: 2002,
                    prefix_tokens: shared_root_tokens,
                    new_tokens: 512,
                    branch_id: 0,
                    pre_parked_on_nvme: false,
                    ttft_slo_ms: 1_000.0,
                    cancel_after_ms: None,
                    expected_sharers: 1,
                    multi_turn_active: false,
                    shared_prefix_seed: Some(shared_seed),
                    shared_prefix_tokens: shared_root_tokens,
                },
            ],
            hints: vec![],
        };

        let m_iso_on = run_simulation(&hw, &PolicyArm::ArmE_CombinedEngineOnly.policy(), &trace)
            .expect("iso on");
        assert_eq!(m_iso_on.cross_tenant_hits, 0);
        assert_eq!(m_iso_on.gpu_hit_rate_pct, 0.0);

        let mut shared_policy = PolicyArm::ArmE_CombinedEngineOnly.policy();
        shared_policy.tenant_isolation_enforced = false;
        let m_iso_off = run_simulation(&hw, &shared_policy, &trace).expect("iso off");
        assert_eq!(m_iso_off.gpu_hit_rate_pct, 100.0);
        assert!(m_iso_off.dedup_blocks_reused >= 33);
    }

    #[test]
    fn pooled_sessions_and_session_parking_eliminate_idle_cell_starvation() {
        let hw = HardwareProfile::single_gpu_3090();
        let scopes = tenant_scopes();

        // Part A: 16 sequential 32K requests reuse `ArmA`'s 1 retained idle slot via `Pool::take`
        // (`deferred_alloc_failures == 0`), while `ArmE` parks immediately reclaiming all cells.
        let mut seq_requests = Vec::new();
        for i in 0..16usize {
            seq_requests.push(SimRequest {
                req_id: i,
                session_id: i,
                tenant_index: i % 3,
                scope: scopes[i % 3],
                arrival_ns: (i as u64) * 8_500_000_000,
                kind: RequestKind::InteractiveChat,
                prefix_seed: 0xD000 + i as u64,
                prefix_tokens: 0,
                new_tokens: 32 * 1024,
                branch_id: 0,
                pre_parked_on_nvme: false,
                ttft_slo_ms: 10_000.0,
                cancel_after_ms: None,
                expected_sharers: 1,
                multi_turn_active: true,
                shared_prefix_seed: None,
                shared_prefix_tokens: 0,
            });
        }
        let seq_trace = WorkloadTrace {
            workload_id: WorkloadId::W3_MemoryPressure,
            seed: 44,
            requests: seq_requests,
            hints: vec![],
        };
        let seq_a =
            run_simulation(&hw, &PolicyArm::ArmA_ExistingLru.policy(), &seq_trace).expect("ArmA");
        let seq_e = run_simulation(
            &hw,
            &PolicyArm::ArmE_CombinedEngineOnly.policy(),
            &seq_trace,
        )
        .expect("ArmE");
        assert_eq!(seq_a.deferred_alloc_failures, 0);
        assert_eq!(seq_a.reclaimed_cells_total, 0);
        assert_eq!(seq_e.deferred_alloc_failures, 0);
        assert!(seq_e.reclaimed_cells_total > 0);

        // Part B: When live concurrent demand exceeds `cell_pool_total_cells` (`253,271`), admission
        // genuinely defers without overcommitting `CellPool`, while `ArmE` reclaims cells immediately
        // upon each completion.
        let pressure_trace = WorkloadTrace {
            workload_id: WorkloadId::W3_MemoryPressure,
            seed: 45,
            requests: vec![
                SimRequest {
                    req_id: 0,
                    session_id: 0,
                    tenant_index: 0,
                    scope: scopes[0],
                    arrival_ns: 0,
                    kind: RequestKind::InteractiveChat,
                    prefix_seed: 0xE000,
                    prefix_tokens: 0,
                    new_tokens: 130 * 1024,
                    branch_id: 0,
                    pre_parked_on_nvme: false,
                    ttft_slo_ms: 40_000.0,
                    cancel_after_ms: None,
                    expected_sharers: 1,
                    multi_turn_active: false,
                    shared_prefix_seed: None,
                    shared_prefix_tokens: 0,
                },
                SimRequest {
                    req_id: 1,
                    session_id: 1,
                    tenant_index: 1,
                    scope: scopes[1],
                    arrival_ns: 1_000_000_000,
                    kind: RequestKind::InteractiveChat,
                    prefix_seed: 0xE001,
                    prefix_tokens: 0,
                    new_tokens: 130 * 1024,
                    branch_id: 0,
                    pre_parked_on_nvme: false,
                    ttft_slo_ms: 80_000.0,
                    cancel_after_ms: None,
                    expected_sharers: 1,
                    multi_turn_active: false,
                    shared_prefix_seed: None,
                    shared_prefix_tokens: 0,
                },
            ],
            hints: vec![],
        };
        let ov_a = run_simulation(&hw, &PolicyArm::ArmA_ExistingLru.policy(), &pressure_trace)
            .expect("overlap ArmA");
        let ov_e = run_simulation(
            &hw,
            &PolicyArm::ArmE_CombinedEngineOnly.policy(),
            &pressure_trace,
        )
        .expect("overlap ArmE");
        assert!(ov_a.deferred_alloc_failures > 0);
        assert!(ov_e.deferred_alloc_failures > 0);
        assert_eq!(ov_a.reclaimed_cells_total, 0);
        assert!(ov_e.reclaimed_cells_total > 0);
    }

    #[test]
    fn downclock_hysteresis_charges_18_5s_tail_and_109_5w_loaded_idle() {
        let hw = HardwareProfile::single_gpu_3090();
        let scope = TenantCacheScope::from_label("idle-power");
        let trace = WorkloadTrace {
            workload_id: WorkloadId::W1_MultiUserChat,
            seed: 3,
            requests: vec![
                SimRequest {
                    req_id: 0,
                    session_id: 1,
                    tenant_index: 0,
                    scope,
                    arrival_ns: 0,
                    kind: RequestKind::InteractiveChat,
                    prefix_seed: 1,
                    prefix_tokens: 0,
                    new_tokens: 512,
                    branch_id: 0,
                    pre_parked_on_nvme: false,
                    ttft_slo_ms: 2_000.0,
                    cancel_after_ms: None,
                    expected_sharers: 1,
                    multi_turn_active: false,
                    shared_prefix_seed: None,
                    shared_prefix_tokens: 0,
                },
                SimRequest {
                    req_id: 1,
                    session_id: 2,
                    tenant_index: 0,
                    scope,
                    arrival_ns: 30_000_000_000, // 30 s later -> 18.5s tail + ~11.3s settled idle
                    kind: RequestKind::InteractiveChat,
                    prefix_seed: 2,
                    prefix_tokens: 0,
                    new_tokens: 512,
                    branch_id: 0,
                    pre_parked_on_nvme: false,
                    ttft_slo_ms: 2_000.0,
                    cancel_after_ms: None,
                    expected_sharers: 1,
                    multi_turn_active: false,
                    shared_prefix_seed: None,
                    shared_prefix_tokens: 0,
                },
            ],
            hints: vec![],
        };

        let m = run_simulation(&hw, &PolicyArm::ArmE_CombinedEngineOnly.policy(), &trace)
            .expect("idle power");
        // 18.5s * 185W = 3,422.5 J
        assert!((m.idle_tail_joules - 18.5 * 185.0).abs() < 1e-3);
        // Remaining ~11s at 109.5W (~1,200 J)
        assert!(m.loaded_idle_joules > 1_150.0 && m.loaded_idle_joules < 1_300.0);
    }

    #[test]
    fn rtx3090_calibration_reproduces_capacity_safe_vs_memory_pressure_split() {
        let hw = HardwareProfile::single_gpu_3090();
        let arm_a = PolicyArm::ArmA_ExistingLru.policy();
        let arm_e = PolicyArm::ArmE_CombinedEngineOnly.policy();

        for conc in [4usize, 8, 16] {
            let safe_trace = WorkloadTrace::calibration_multiuser(false, conc, 2026);
            let safe_a = run_simulation(&hw, &arm_a, &safe_trace).expect("safe ArmA");
            let safe_e = run_simulation(&hw, &arm_e, &safe_trace).expect("safe ArmE");
            assert!(safe_a.slo_goodput_rps > 0.0);
            assert!(safe_e.slo_goodput_rps >= safe_a.slo_goodput_rps * 0.95);

            let pressure_trace = WorkloadTrace::calibration_multiuser(true, conc, 2026);
            let pres_a = run_simulation(&hw, &arm_a, &pressure_trace).expect("pressure ArmA");
            let pres_e = run_simulation(&hw, &arm_e, &pressure_trace).expect("pressure ArmE");

            // Under memory pressure, Honeycomb session parking + Semantic GDN Anchors reclaims
            // 100% of idle CellLeases and improves SLO goodput & energy efficiency.
            assert!(
                pres_e.deferred_alloc_failures <= pres_a.deferred_alloc_failures,
                "conc={conc}: expected ArmE alloc failures ({}) <= ArmA ({})",
                pres_e.deferred_alloc_failures,
                pres_a.deferred_alloc_failures
            );
            assert!(
                pres_e.reclaimed_cells_total > pres_a.reclaimed_cells_total,
                "conc={conc}: expected ArmE reclaimed cells > ArmA"
            );
            assert!(
                pres_e.dedup_blocks_reused > 0,
                "conc={conc}: expected positive block dedup reuse"
            );
            assert!(
                pres_e.nvme_write_amplification >= 1.0 && pres_e.nvme_write_amplification <= 2.5,
                "conc={conc}: expected bounded NVMe WA in [1.0, 2.5], got {}",
                pres_e.nvme_write_amplification
            );
            assert!(
                pres_e.slo_goodput_rps >= pres_a.slo_goodput_rps,
                "conc={conc}: expected ArmE goodput ({:.3}) >= ArmA ({:.3})",
                pres_e.slo_goodput_rps,
                pres_a.slo_goodput_rps
            );
            assert!(
                pres_e.joules_per_timely_tok <= pres_a.joules_per_timely_tok,
                "conc={conc}: expected ArmE J/timely_tok ({:.3}) <= ArmA ({:.3})",
                pres_e.joules_per_timely_tok,
                pres_a.joules_per_timely_tok
            );
        }
    }

    #[test]
    fn waiting_growth_loop_completes_multiple_zero_slack_slots_with_empty_queue() {
        let hw = HardwareProfile::single_gpu_3090();
        let policy = PolicyArm::ArmE_CombinedEngineOnly.policy();
        let scope = TenantCacheScope::from_label("wait-growth");
        let cap = hw.cell_pool_total_cells;
        let lease_a = 126_635usize;
        let lease_b = cap - lease_a;
        assert_eq!(lease_a + lease_b, cap);

        // Subcase 1: two concurrent `WaitingGrowth` slots both at `avail_decode == 0` with an empty
        // `ready_queue`. Both must drain without stalling and return `cell_pool_used_cells` to 0.
        let trace_two = WorkloadTrace {
            workload_id: WorkloadId::W3_MemoryPressure,
            seed: 99,
            requests: (0..2usize)
                .map(|i| SimRequest {
                    req_id: i,
                    session_id: i,
                    tenant_index: 0,
                    scope,
                    arrival_ns: 0,
                    kind: RequestKind::InteractiveChat,
                    prefix_seed: 0xF000 + i as u64,
                    prefix_tokens: 0,
                    new_tokens: if i == 0 { lease_a } else { lease_b },
                    branch_id: 0,
                    pre_parked_on_nvme: false,
                    ttft_slo_ms: 60_000.0,
                    cancel_after_ms: None,
                    expected_sharers: 1,
                    multi_turn_active: false,
                    shared_prefix_seed: None,
                    shared_prefix_tokens: 0,
                })
                .collect(),
            hints: vec![],
        };

        let mut sim = Simulator::new(&hw, &policy, &trace_two);
        sim.events.clear();
        sim.ready_queue.clear();
        sim.cell_pool_used_cells = cap;
        for (i, leased) in [lease_a, lease_b].into_iter().enumerate() {
            sim.results.push(RequestExecResult {
                req_id: i,
                completion_ns: 1_000_000,
                ttft_ms: 1.0,
                resume_stall_ms: None,
                queue_wait_ms: 0.0,
                cold_wait_ms: None,
                met_slo: true,
                completed_tokens: (leased + 16) as u64,
            });
            sim.active_slots.push(ActiveSlot {
                req_id: i,
                effective_scope: scope,
                prefix_seed: 0xF000 + i as u64,
                branch_id: 0,
                prompt_tokens: leased,
                cells_leased: leased,
                remaining_decode_steps: 16,
                phase: SlotPhase::WaitingGrowth,
                pinned_keys: Vec::new(),
                all_keys: Vec::new(),
                shared_root_key: None,
                fork_key: None,
                pre_think_key: None,
                post_decode_key: None,
                decode_tokens_total: 16,
            });
        }

        sim.dispatch_gpu_work();
        sim.run();
        assert!(sim.active_slots.is_empty());
        assert_eq!(sim.cell_pool_used_cells, 0);
        let m = sim.finish_metrics();
        assert_eq!(m.completed_requests, m.total_requests);

        // Subcase 2: 3 `WaitingGrowth` slots at `avail_decode == 0` where completing Slot 0 frees
        // cells for Slots 1 and 2 to resume into `Decoding` and complete cleanly.
        let trace_three = WorkloadTrace {
            workload_id: WorkloadId::W3_MemoryPressure,
            seed: 100,
            requests: (0..3usize)
                .map(|i| SimRequest {
                    req_id: i,
                    session_id: i,
                    tenant_index: 0,
                    scope,
                    arrival_ns: 0,
                    kind: RequestKind::InteractiveChat,
                    prefix_seed: 0xF100 + i as u64,
                    prefix_tokens: 0,
                    new_tokens: match i {
                        0 | 1 => 100_000,
                        _ => cap - 200_000,
                    },
                    branch_id: 0,
                    pre_parked_on_nvme: false,
                    ttft_slo_ms: 60_000.0,
                    cancel_after_ms: None,
                    expected_sharers: 1,
                    multi_turn_active: false,
                    shared_prefix_seed: None,
                    shared_prefix_tokens: 0,
                })
                .collect(),
            hints: vec![],
        };
        let mut sim3 = Simulator::new(&hw, &policy, &trace_three);
        sim3.events.clear();
        sim3.ready_queue.clear();
        sim3.cell_pool_used_cells = cap;
        for (i, leased) in [100_000usize, 100_000, cap - 200_000]
            .into_iter()
            .enumerate()
        {
            sim3.results.push(RequestExecResult {
                req_id: i,
                completion_ns: 1_000_000,
                ttft_ms: 1.0,
                resume_stall_ms: None,
                queue_wait_ms: 0.0,
                cold_wait_ms: None,
                met_slo: true,
                completed_tokens: (leased + 16) as u64,
            });
            sim3.active_slots.push(ActiveSlot {
                req_id: i,
                effective_scope: scope,
                prefix_seed: 0xF100 + i as u64,
                branch_id: 0,
                prompt_tokens: leased,
                cells_leased: leased,
                remaining_decode_steps: 16,
                phase: SlotPhase::WaitingGrowth,
                pinned_keys: Vec::new(),
                all_keys: Vec::new(),
                shared_root_key: None,
                fork_key: None,
                pre_think_key: None,
                post_decode_key: None,
                decode_tokens_total: 16,
            });
        }
        sim3.dispatch_gpu_work();
        sim3.run();
        assert!(sim3.active_slots.is_empty());
        assert_eq!(sim3.cell_pool_used_cells, 0);
        let m3 = sim3.finish_metrics();
        assert_eq!(m3.completed_requests, m3.total_requests);
    }

    #[test]
    fn calibrate_pressure_hysteresis_thresholds() {
        let hw = HardwareProfile::single_gpu_3090();
        let seed = 2026_1129;
        let w1 = WorkloadTrace::generate(WorkloadId::W1_MultiUserChat, seed);
        let w2 = WorkloadTrace::generate(WorkloadId::W2_CodingAgents, seed);
        let w3 = WorkloadTrace::generate(WorkloadId::W3_MemoryPressure, seed);
        let w4 = WorkloadTrace::generate(WorkloadId::W4_Adversarial, seed);

        let arm_a = PolicyArm::ArmA_ExistingLru.policy();
        let eager = PolicyArm::ArmE_CombinedEngineOnly.policy();
        let base_w1_a = run_simulation(&hw, &arm_a, &w1).unwrap();
        let base_w1_eager = run_simulation(&hw, &eager, &w1).unwrap();
        let base_w3_eager = run_simulation(&hw, &eager, &w3).unwrap();

        let candidates = [
            (0.50, 0.75, 10_000.0),
            (0.65, 0.80, 15_000.0),
            (0.70, 0.85, 15_000.0),
            (0.80, 0.92, 30_000.0),
        ];

        println!(
            "=== Hysteresis Sweep vs ArmA (W1 P50={:.2}ms PCIe={:.2}GiB) & Eager (W1 P50={:.2}ms PCIe={:.2}GiB, W3 P50={:.2}ms goodput={:.2}) ===",
            base_w1_a.ttft_p50_ms,
            base_w1_a.pcie_bytes_transferred as f64 / (1024.0 * MIB as f64),
            base_w1_eager.ttft_p50_ms,
            base_w1_eager.pcie_bytes_transferred as f64 / (1024.0 * MIB as f64),
            base_w3_eager.ttft_p50_ms,
            base_w3_eager.slo_goodput_rps,
        );

        for (low, high, idle_ms) in candidates {
            let mut pol = eager.clone();
            pol.pressure_hysteresis = Some(PressureHysteresisConfig {
                low_watermark: low,
                high_watermark: high,
                idle_timeout_ms: idle_ms,
            });
            let m1 = run_simulation(&hw, &pol, &w1).unwrap();
            let m2 = run_simulation(&hw, &pol, &w2).unwrap();
            let m3 = run_simulation(&hw, &pol, &w3).unwrap();
            let m4 = run_simulation(&hw, &pol, &w4).unwrap();
            println!(
                "  wm=({:.2},{:.2}) idle={:.0}ms | W1: P50={:.2}ms PCIe={:.2}GiB J/tok={:.4} | W2: P50={:.2}ms PCIe={:.2}GiB J/tok={:.4} | W3: P50={:.2}ms goodput={:.2} J/timely={:.4} | W4: P50={:.2}ms goodput={:.2}",
                low,
                high,
                idle_ms,
                m1.ttft_p50_ms,
                m1.pcie_bytes_transferred as f64 / (1024.0 * MIB as f64),
                m1.joules_per_completed_tok,
                m2.ttft_p50_ms,
                m2.pcie_bytes_transferred as f64 / (1024.0 * MIB as f64),
                m2.joules_per_completed_tok,
                m3.ttft_p50_ms,
                m3.slo_goodput_rps,
                m3.joules_per_timely_tok,
                m4.ttft_p50_ms,
                m4.slo_goodput_rps,
            );
            if (low - 0.70).abs() < 1e-9 && (high - 0.85).abs() < 1e-9 {
                // Under W1 capacity-safe chat, pressure-gated retention cuts PCIe traffic vs eager
                // parking and avoids ArmA's recall faults while preserving W3 memory-pressure goodput.
                assert!(m1.pcie_bytes_transferred <= base_w1_eager.pcie_bytes_transferred);
                assert!(m1.ttft_p50_ms <= base_w1_eager.ttft_p50_ms);
                assert_eq!(m3.rejected_requests, 0);
                assert!(m3.slo_goodput_rps >= 0.50);
                assert_eq!(m4.cross_tenant_hits, 0);
            }
        }
    }

    #[test]
    fn simulator_cost_estimator_derives_transfer_and_energy_from_hardware_profile() {
        let hw3090 = HardwareProfile::single_gpu_3090();
        let est3090 = Simulator::build_cost_estimator(&hw3090);
        let pcie_ms_per_mb = est3090
            .estimate_transfer_ms(
                TransferChannel::HostToDevicePcie,
                1_000_000,
                ContentionState::Idle,
                0.0,
            )
            .0;
        assert!(
            pcie_ms_per_mb > 0.04 && pcie_ms_per_mb < 0.08,
            "{pcie_ms_per_mb}"
        );
        assert!((est3090.energy_profile().stall_watts - hw3090.stall_power_w).abs() < 1e-9);
        assert!((est3090.energy_profile().nvme_joules_per_byte - 2.2e-9).abs() < 1e-18);

        let hw_p2p = HardwareProfile::dual_gpu_3080_3060_p2p();
        let est_p2p = Simulator::build_cost_estimator(&hw_p2p);
        let p2p_ms = est_p2p
            .estimate_transfer_ms(
                TransferChannel::PeerLink,
                1_000_000,
                ContentionState::Idle,
                0.0,
            )
            .0;
        assert!(p2p_ms > 0.06 && p2p_ms < 0.12, "{p2p_ms}");
    }
}
