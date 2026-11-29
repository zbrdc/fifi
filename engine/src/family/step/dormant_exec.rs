//! Shared dormant-recall executor for resident step loops (`native-cuda`).
//!
//! Coordinates [`SparseExec`] sketch/score/top-K/decode kernels, [`DormantRecallStage`]
//! 3-tier VRAM/RAM/local-NVMe block movement, compact physical hot-slot KV pools, and
//! Arm C (`sparse`) vs Arm D (`exact`) execution modes.

use std::cell::{Cell, RefCell};
use std::collections::BTreeSet;
use std::path::PathBuf;
use std::time::Instant;

use super::attend::{self, Cache, Dims, Q8Attend, plane_bytes, plane_scales_offset};
use super::dormant_stage::{AdaptiveTopkPolicy, BlockPlaneLayout, ChunkId, DormantRecallStage};
use super::rows::{Cuda, StepIo};
use super::scratch::{Alloc, Core, Count, OnDevice, Widths, Zeroed};
use super::sparse_exec::{SparseConfig, SparseExec, SparseGeometry};
use super::state::{Slots, State};
use crate::EngError;
use crate::family::engine_announce::{ContextBudget, plan_context};
use crate::family::kv_format::{KvFormat, KvRowShape};
use crate::kernels::cuda::prefill::gemm_q::{gemm_q_act_bytes, gemm_q_fixup_bytes_for_sm};
use crate::kernels::cuda::resident::attn_decode::{AttnSpan, AttnSplit};
use crate::kernels::cuda::resident::attn_decode_q8::{
    AttnDecodeQ8Call, AttnQ8Shape, attn_q8_part_bytes,
};
use crate::kernels::cuda::resident::attn_prep::{
    AttnPrepRowsCall, AttnPrepShape, RopeParams, SlotMode,
};
use crate::kernels::cuda::resident::kv8_append::{Kv8CodeScale, Kv8Data, Kv8Shape};
use crate::kernels::cuda::resident::sparse_decode::{SparseDecodeData, SparseDecodeShape};
use crate::kernels::cuda::resident::sparse_score::{SparseScoreData, SparseScoreShape};
use crate::kernels::cuda::resident::sparse_sketch::{SparseSketchData, SparseSketchShape};
use crate::kernels::cuda::resident::sparse_topk::{SparseTopkData, SparseTopkShape};
use crate::kernels::cuda::{CudaContext, DeviceBuffer, DeviceRange, DeviceStream};
use crate::sched::dormant_recall::{BlockResidency, DormantBlockConfig, DormantBlockTracker};

const BLOCK_TOKENS_DEFAULT: usize = 128;
const SINK_BLOCKS_DEFAULT: usize = 2;
const RECENT_BLOCKS_DEFAULT: usize = 17;
const HOT_BLOCKS_DEFAULT: usize = 128;
const RANK_DEFAULT: usize = 16;
const ADAPTIVE_EVERY_DEFAULT: usize = 8;
const SELECT_EVERY_DEFAULT: usize = 8;
const EXPAND_HOT_BLOCKS_DEFAULT: usize = 64;
const MAX_ASYNC_H2D_SLICE: usize = 16 * 1024;
const MAX_COLD_PROMOTIONS_PER_STEP: usize = 8;
const SINK_DEFAULT: usize = 256;
const RECENT_DEFAULT: usize = 2048;
const TOPK_DEFAULT: usize = 2048;
const MAX_TOPK_DEFAULT: usize = 4096;
const EMA_DECAY_DEFAULT: f32 = 0.75;
const STALL_THRESHOLD_DEFAULT: f32 = 0.10;
const DEFAULT_PARK_MIB: u64 = 256;

fn bad_request(detail: impl Into<String>) -> EngError {
    EngError::BadRequest(format!("dormant_exec: {}", detail.into()))
}

fn parse_bool_env(name: &str, default: bool) -> Result<bool, EngError> {
    match std::env::var(name) {
        Err(std::env::VarError::NotPresent) => Ok(default),
        Err(e) => Err(bad_request(format!("{name}: {e}"))),
        Ok(v) if v == "1" || v.eq_ignore_ascii_case("true") || v.eq_ignore_ascii_case("on") => {
            Ok(true)
        }
        Ok(v) if v == "0" || v.eq_ignore_ascii_case("false") || v.eq_ignore_ascii_case("off") => {
            Ok(false)
        }
        Ok(v) => Err(bad_request(format!("invalid {name}={v:?}"))),
    }
}

fn parse_usize_env(name: &str, default: usize) -> Result<usize, EngError> {
    match std::env::var(name) {
        Err(std::env::VarError::NotPresent) => Ok(default),
        Err(e) => Err(bad_request(format!("{name}: {e}"))),
        Ok(v) => v
            .parse::<usize>()
            .map_err(|e| bad_request(format!("invalid {name}={v:?}: {e}"))),
    }
}

fn parse_f32_env(name: &str, default: f32) -> Result<f32, EngError> {
    match std::env::var(name) {
        Err(std::env::VarError::NotPresent) => Ok(default),
        Err(e) => Err(bad_request(format!("{name}: {e}"))),
        Ok(v) => v
            .parse::<f32>()
            .map_err(|e| bad_request(format!("invalid {name}={v:?}: {e}"))),
    }
}

/// Execution mode for dormant recall.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DormantMode {
    /// Arm C: GPU sparse scoring + top-K selection + on-demand recall + compact hot KV pool.
    Sparse,
    /// Arm D: eviction + zeroing + full forced recall before exact `attn_decode_q8`.
    Exact,
}

impl DormantMode {
    #[cfg(test)]
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Sparse => "sparse",
            Self::Exact => "exact",
        }
    }
}

/// Validated configuration for [`StepDormantExecutor`].
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct DormantExecConfig {
    pub(crate) mode: DormantMode,
    pub(crate) block_tokens: usize,
    pub(crate) sink_blocks: usize,
    pub(crate) recent_blocks: usize,
    pub(crate) low_watermark_blocks: usize,
    pub(crate) high_watermark_blocks: usize,
    pub(crate) top_k: usize,
    pub(crate) adaptive_every: usize,
    pub(crate) min_top_k: usize,
    pub(crate) max_top_k: usize,
    pub(crate) target_mass: f32,
    pub(crate) rank: usize,
    pub(crate) sink: usize,
    pub(crate) recent: usize,
    pub(crate) ema_decay: f32,
    pub(crate) stall_threshold: f32,
    pub(crate) zero_evicted: bool,
    pub(crate) compact_vram: bool,
    pub(crate) park_budget_bytes: u64,
    pub(crate) nvme_dir: Option<PathBuf>,
}

impl DormantExecConfig {
    /// Reads configuration from process environment variables. Returns `Ok(None)` when
    /// `FIFI_KV_DORMANT_RECALL` is unset or `0`.
    pub(crate) fn from_env() -> Result<Option<Self>, EngError> {
        let armed = parse_bool_env("FIFI_KV_DORMANT_RECALL", false)?;
        if !armed {
            return Ok(None);
        }
        let mode = match std::env::var("FIFI_KV_DORMANT_MODE") {
            Err(std::env::VarError::NotPresent) => DormantMode::Sparse,
            Err(e) => return Err(bad_request(format!("FIFI_KV_DORMANT_MODE: {e}"))),
            Ok(v) if v.eq_ignore_ascii_case("sparse") => DormantMode::Sparse,
            Ok(v) if v.eq_ignore_ascii_case("exact") => DormantMode::Exact,
            Ok(v) => return Err(bad_request(format!("invalid FIFI_KV_DORMANT_MODE={v:?}"))),
        };
        let high_watermark_blocks =
            parse_usize_env("FIFI_KV_DORMANT_HOT_BLOCKS", HOT_BLOCKS_DEFAULT)?;
        if high_watermark_blocks < 6 {
            return Err(bad_request(format!(
                "FIFI_KV_DORMANT_HOT_BLOCKS ({high_watermark_blocks}) must be >= 6"
            )));
        }
        let bt = BLOCK_TOKENS_DEFAULT;
        let max_prot = (high_watermark_blocks * 3 / 4).saturating_sub(2).max(2);
        let sink_blocks = SINK_BLOCKS_DEFAULT.min(max_prot / 2).max(1);
        let recent_blocks = RECENT_BLOCKS_DEFAULT.min(max_prot - sink_blocks).max(1);
        let low_watermark_blocks = (high_watermark_blocks * 3 / 4)
            .max(sink_blocks + recent_blocks + 1)
            .min(high_watermark_blocks);
        let default_sink = SINK_DEFAULT.min(sink_blocks * bt);
        let default_recent = RECENT_DEFAULT.min(recent_blocks.saturating_sub(1).max(1) * bt);
        let sink = parse_usize_env("FIFI_KV_DORMANT_SINK", default_sink)?;
        let recent = parse_usize_env("FIFI_KV_DORMANT_RECENT", default_recent)?;
        let min_top_k = parse_usize_env("FIFI_KV_DORMANT_MIN_TOPK", 128)?;
        let max_top_k = parse_usize_env("FIFI_KV_DORMANT_MAX_TOPK", MAX_TOPK_DEFAULT)?;
        let top_k = parse_usize_env("FIFI_KV_DORMANT_TOPK", TOPK_DEFAULT.min(max_top_k))?;
        let rank = parse_usize_env("FIFI_KV_DORMANT_RANK", RANK_DEFAULT)?;
        let adaptive_every =
            parse_usize_env("FIFI_KV_DORMANT_ADAPTIVE_EVERY", ADAPTIVE_EVERY_DEFAULT)?;
        let target_mass = parse_f32_env("FIFI_KV_DORMANT_TARGET_MASS", 0.97)?;
        let zero_evicted = parse_bool_env("FIFI_KV_DORMANT_ZERO_EVICTED", true)?;
        let compact_vram = parse_bool_env("FIFI_KV_DORMANT_COMPACT_VRAM", true)?;

        let park_budget_bytes = match std::env::var("FIFI_KV_DORMANT_PARK_KIB") {
            Ok(v) => {
                let kib = v.parse::<u64>().map_err(|e| {
                    bad_request(format!("invalid FIFI_KV_DORMANT_PARK_KIB={v:?}: {e}"))
                })?;
                kib.checked_mul(1024)
                    .ok_or_else(|| bad_request("FIFI_KV_DORMANT_PARK_KIB overflows u64"))?
            }
            Err(std::env::VarError::NotPresent) => {
                let mib = match std::env::var("FIFI_KV_DORMANT_PARK_MIB") {
                    Ok(v) => v.parse::<u64>().map_err(|e| {
                        bad_request(format!("invalid FIFI_KV_DORMANT_PARK_MIB={v:?}: {e}"))
                    })?,
                    Err(std::env::VarError::NotPresent) => DEFAULT_PARK_MIB,
                    Err(e) => return Err(bad_request(format!("FIFI_KV_DORMANT_PARK_MIB: {e}"))),
                };
                mib.checked_mul(1024 * 1024)
                    .ok_or_else(|| bad_request("FIFI_KV_DORMANT_PARK_MIB overflows u64"))?
            }
            Err(e) => return Err(bad_request(format!("FIFI_KV_DORMANT_PARK_KIB: {e}"))),
        };
        let nvme_dir = match std::env::var("FIFI_KV_DORMANT_NVME_DIR") {
            Ok(v) if !v.trim().is_empty() => {
                let p = PathBuf::from(v);
                crate::storage_guard::require_local(&p, "dormant NVMe spill directory")?;
                Some(p)
            }
            _ => None,
        };

        let cfg = Self {
            mode,
            block_tokens: bt,
            sink_blocks,
            recent_blocks,
            low_watermark_blocks,
            high_watermark_blocks,
            top_k,
            adaptive_every,
            min_top_k,
            max_top_k,
            target_mass,
            rank,
            sink,
            recent,
            ema_decay: EMA_DECAY_DEFAULT,
            stall_threshold: STALL_THRESHOLD_DEFAULT,
            zero_evicted,
            compact_vram,
            park_budget_bytes,
            nvme_dir,
        };
        cfg.validate()?;
        Ok(Some(cfg))
    }

    pub(crate) fn validate(&self) -> Result<(), EngError> {
        if self.high_watermark_blocks < 6 {
            return Err(bad_request(format!(
                "high_watermark_blocks ({}) must be >= 6",
                self.high_watermark_blocks
            )));
        }
        DormantBlockConfig {
            block_tokens: self.block_tokens,
            sink_blocks: self.sink_blocks,
            recent_blocks: self.recent_blocks,
            low_watermark_blocks: self.low_watermark_blocks,
            high_watermark_blocks: self.high_watermark_blocks,
            ema_decay: self.ema_decay,
            dormant_mass_stall_threshold: self.stall_threshold,
        }
        .validate()?;
        AdaptiveTopkPolicy {
            min_top_k: self.min_top_k,
            max_top_k: self.max_top_k,
            target_mass: self.target_mass,
            block_tokens: self.block_tokens,
            sink: self.sink,
            recent: self.recent,
        }
        .validate()?;
        if self.top_k < self.min_top_k || self.top_k > self.max_top_k {
            return Err(bad_request(format!(
                "top_k ({}) must lie in [min_top_k={}, max_top_k={}]",
                self.top_k, self.min_top_k, self.max_top_k
            )));
        }
        if self.park_budget_bytes == 0 {
            return Err(bad_request("park_budget_bytes must be nonzero"));
        }
        if let Some(dir) = &self.nvme_dir {
            crate::storage_guard::require_local(dir, "dormant NVMe spill directory")?;
        }
        Ok(())
    }
}

/// Telemetry snapshot for one session.
#[cfg(test)]
#[derive(Clone, Debug, Default)]
pub(crate) struct DormantStepReport {
    pub(crate) mode: &'static str,
    pub(crate) compacted: bool,
    pub(crate) hot_kv_bytes: u64,
    pub(crate) dense_kv_bytes: u64,
    pub(crate) sparse_plane_bytes: u64,
    pub(crate) peak_park_bytes: u64,
    pub(crate) nvme_write_bytes: u64,
    pub(crate) nvme_read_bytes: u64,
    pub(crate) blocks_demoted: u64,
    pub(crate) blocks_promoted: u64,
    pub(crate) fault_visits: u64,
    pub(crate) zero_fault_visits: u64,
    pub(crate) fault_rate: f64,
    pub(crate) chosen_topk_mean: f64,
    pub(crate) recall_us_p50: f64,
    pub(crate) recall_us_p95: f64,
    pub(crate) recall_us_p99: f64,
    pub(crate) recall_us_mean: f64,
    pub(crate) fallbacks: u64,
}

#[cfg(test)]
impl DormantStepReport {
    pub(crate) fn to_json_value(&self) -> serde_json::Value {
        serde_json::json!({
            "mode": self.mode,
            "compacted": self.compacted,
            "hot_kv_bytes": self.hot_kv_bytes,
            "dense_kv_bytes": self.dense_kv_bytes,
            "sparse_plane_bytes": self.sparse_plane_bytes,
            "peak_park_bytes": self.peak_park_bytes,
            "nvme_write_bytes": self.nvme_write_bytes,
            "nvme_read_bytes": self.nvme_read_bytes,
            "blocks_demoted": self.blocks_demoted,
            "blocks_promoted": self.blocks_promoted,
            "fault_visits": self.fault_visits,
            "zero_fault_visits": self.zero_fault_visits,
            "fault_rate": self.fault_rate,
            "chosen_topk_mean": self.chosen_topk_mean,
            "recall_us_p50": self.recall_us_p50,
            "recall_us_p95": self.recall_us_p95,
            "recall_us_p99": self.recall_us_p99,
            "recall_us_mean": self.recall_us_mean,
            "fallbacks": self.fallbacks,
        })
    }

    pub(crate) fn to_json_line(&self) -> String {
        self.to_json_value().to_string()
    }
}

#[derive(Default)]
struct DormantTelemetry {
    blocks_demoted: u64,
    blocks_promoted: u64,
    fault_visits: u64,
    zero_fault_visits: u64,
    chosen_topk_sum: u64,
    chosen_topk_samples: u64,
    recall_us: Vec<f64>,
    decode_steps: u64,
}

impl DormantTelemetry {
    fn reset(&mut self) {
        *self = Self::default();
    }

    fn record_visit(
        &mut self,
        promoted: usize,
        demoted: usize,
        chosen_top_k: usize,
        recall_us: f64,
    ) {
        self.blocks_promoted += promoted as u64;
        self.blocks_demoted += demoted as u64;
        if promoted > 0 {
            self.fault_visits += 1;
        } else {
            self.zero_fault_visits += 1;
        }
        self.chosen_topk_sum += chosen_top_k as u64;
        self.chosen_topk_samples += 1;
        self.recall_us.push(recall_us);
    }
}

struct CompactSlot {
    hot_cells: usize,
    scales_offset: usize,
    logical_to_phys: Vec<Option<usize>>,
    phys_to_logical: Vec<Option<usize>>,
    free_phys: Vec<usize>,
}

impl CompactSlot {
    fn new(
        full_blocks: usize,
        hot_pool_blocks: usize,
        block_tokens: usize,
        hkv: usize,
        hd: usize,
    ) -> Self {
        let hot_cells = hot_pool_blocks * block_tokens;
        Self {
            hot_cells,
            scales_offset: plane_scales_offset(hot_cells, hkv, hd),
            logical_to_phys: vec![None; full_blocks],
            phys_to_logical: vec![None; hot_pool_blocks],
            free_phys: (0..hot_pool_blocks).rev().collect(),
        }
    }

    fn alloc_phys(&mut self, logical_block: usize) -> Option<usize> {
        if let Some(p) = self.logical_to_phys.get(logical_block).copied().flatten() {
            return Some(p);
        }
        let phys = self.free_phys.pop()?;
        self.logical_to_phys[logical_block] = Some(phys);
        self.phys_to_logical[phys] = Some(logical_block);
        Some(phys)
    }

    fn free_logical(&mut self, logical_block: usize) -> Option<usize> {
        let phys = self.logical_to_phys.get_mut(logical_block)?.take()?;
        self.phys_to_logical[phys] = None;
        self.free_phys.push(phys);
        Some(phys)
    }

    fn phys_of(&self, logical_block: usize) -> Option<usize> {
        self.logical_to_phys.get(logical_block).copied().flatten()
    }
}

struct SlotScratch {
    phys_pos: DeviceBuffer,
    phys_indices: DeviceBuffer,
    phys_counts: DeviceBuffer,
}

struct SlotReuseCache {
    valid: bool,
    cached_cand_hi: usize,
    gpu_written_up_to: usize,
    steps_since_select: usize,
    mid_phys: Vec<Vec<u32>>,
}

/// Shared dormant recall executor wired into [`LoopStep`].
pub(crate) struct StepDormantExecutor {
    config: DormantExecConfig,
    sparse: SparseExec,
    stages: RefCell<Vec<DormantRecallStage>>,
    compact: RefCell<Option<Vec<CompactSlot>>>,
    slot_scratch: Vec<SlotScratch>,
    reuse: RefCell<Vec<SlotReuseCache>>,
    host_scores_raw: RefCell<Vec<u8>>,
    host_indices: RefCell<Vec<u32>>,
    host_counts: RefCell<Vec<u32>>,
    phys_indices_host: RefCell<Vec<u32>>,
    phys_upload_bytes: RefCell<Vec<u8>>,
    current_top_k: RefCell<usize>,
    epoch: RefCell<u64>,
    pending_running_reset: Cell<bool>,
    force_adaptive_next: Cell<bool>,
    telemetry: RefCell<DormantTelemetry>,
    expand_hot_blocks: usize,
    select_every: usize,
    heads_kv: usize,
    head_dim: usize,
    full_cache_rows: usize,
}

fn make_chunk_id(epoch: u64, slot: usize, block_idx: usize) -> ChunkId {
    let mut id = [0u8; 32];
    id[..8].copy_from_slice(&epoch.to_le_bytes());
    id[8..16].copy_from_slice(&(slot as u64).to_le_bytes());
    id[16..24].copy_from_slice(&(block_idx as u64).to_le_bytes());
    id[24..32].copy_from_slice(b"fifi-kv5");
    id
}

fn q8_format() -> KvFormat {
    KvFormat::Int8 {
        group: 32,
        scale_bytes: 2,
    }
}

fn kv_planes_with_bases<'a>(
    k: &'a DeviceBuffer,
    v: &'a DeviceBuffer,
    scales_offset: usize,
) -> [(&'a DeviceBuffer, usize); 4] {
    [(k, 0), (k, scales_offset), (v, 0), (v, scales_offset)]
}

#[cfg(test)]
fn percentile(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() as f64 - 1.0) * q).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn is_block_protected(block: usize, visible_keys: usize, cfg: &DormantExecConfig) -> bool {
    let bt = cfg.block_tokens;
    let num_blocks = visible_keys.div_ceil(bt);
    let sink_end = cfg.sink_blocks.max(cfg.sink.div_ceil(bt));
    let recent_win_start = visible_keys.saturating_sub(cfg.recent) / bt;
    let recent_blk_start = num_blocks.saturating_sub(cfg.recent_blocks);
    let recent_start = recent_win_start.min(recent_blk_start);
    block < sink_end || block >= recent_start
}

impl StepDormantExecutor {
    /// Device bytes per cached position added by [`SparseExec`] (`sketch` + `scores`).
    pub(crate) fn per_position_bytes(layers: usize, n_kv_head: usize, rank: usize) -> u64 {
        (layers * n_kv_head * rank * 2 + n_kv_head * 4) as u64
    }

    /// Fixed (capacity-independent) device bytes allocated by [`SparseExec`] and slot scratch.
    pub(crate) fn fixed_bytes(n_kv_head: usize, head_dim: usize, cfg: &DormantExecConfig) -> u64 {
        let row = cfg.max_top_k + cfg.sink + cfg.recent;
        let exp_row = row + SELECT_EVERY_DEFAULT + EXPAND_HOT_BLOCKS_DEFAULT * cfg.block_tokens;
        let sparse_fixed =
            n_kv_head * cfg.rank * head_dim * 4 + n_kv_head * row * 4 + n_kv_head * 4 + 4;
        let scratch_est = 16 * (4 + n_kv_head * exp_row * 4 + n_kv_head * 4);
        (sparse_fixed + scratch_est) as u64
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        ctx: &CudaContext,
        layers: usize,
        heads_q: usize,
        heads_kv: usize,
        head_dim: usize,
        capacity: usize,
        mut config: DormantExecConfig,
    ) -> Result<Self, EngError> {
        if config.sink + config.recent >= capacity && capacity >= 4 {
            config.sink = config.sink.min(capacity / 8).max(1);
            config.recent = config.recent.min(capacity / 2).max(1);
            if config.sink + config.recent >= capacity {
                config.sink = 1;
                config.recent = (capacity / 2).max(1);
            }
        }
        if config.max_top_k > capacity {
            config.max_top_k = capacity.max(config.min_top_k);
            config.top_k = config.top_k.min(config.max_top_k);
        }
        config.validate()?;
        let default_select_every = if capacity <= 4096 {
            1
        } else {
            SELECT_EVERY_DEFAULT
        };
        let select_every =
            parse_usize_env("FIFI_KV_DORMANT_SELECT_EVERY", default_select_every)?.max(1);
        let expand_hot_blocks =
            parse_usize_env("FIFI_KV_DORMANT_EXPAND_BLOCKS", EXPAND_HOT_BLOCKS_DEFAULT)?
                .min(config.low_watermark_blocks);

        let geom = SparseGeometry {
            n_q_head: heads_q,
            n_kv_head: heads_kv,
            head_dim,
            layers,
            capacity,
        };
        let sparse_cfg = SparseConfig {
            rank: config.rank,
            top_k: config.max_top_k,
            sink: config.sink,
            recent: config.recent,
        };
        let sparse = SparseExec::new(ctx, geom, sparse_cfg, 0)?;

        let layout = BlockPlaneLayout::symmetric(
            q8_format(),
            KvRowShape {
                heads_kv: heads_kv as u64,
                head_dim: head_dim as u64,
            },
            capacity,
            config.block_tokens,
        )?;
        let tracker_cfg = DormantBlockConfig {
            block_tokens: config.block_tokens,
            sink_blocks: config.sink_blocks,
            recent_blocks: config.recent_blocks,
            low_watermark_blocks: config.low_watermark_blocks,
            high_watermark_blocks: config.high_watermark_blocks,
            ema_decay: config.ema_decay,
            dormant_mass_stall_threshold: config.stall_threshold,
        };
        let per_layer_park = (config.park_budget_bytes / (layers.max(1) as u64)).max(1);
        let mut stages = Vec::with_capacity(layers);
        let mut slot_scratch = Vec::with_capacity(layers);
        let mut reuse = Vec::with_capacity(layers);
        let max_row = config.max_top_k + config.sink + config.recent;
        let exp_max_row = max_row + select_every + expand_hot_blocks * config.block_tokens;
        for slot in 0..layers {
            let tracker = DormantBlockTracker::new(tracker_cfg)?;
            let stage = DormantRecallStage::new_with_spill(
                ctx,
                tracker,
                layout.clone(),
                per_layer_park,
                config.nvme_dir.as_deref(),
                (slot as u64) + 1,
            )?;
            stages.push(stage);
            slot_scratch.push(SlotScratch {
                phys_pos: ctx.allocate(4)?,
                phys_indices: ctx.allocate(heads_kv * exp_max_row * 4)?,
                phys_counts: ctx.allocate(heads_kv * 4)?,
            });
            reuse.push(SlotReuseCache {
                valid: false,
                cached_cand_hi: 0,
                gpu_written_up_to: 0,
                steps_since_select: 0,
                mid_phys: (0..heads_kv)
                    .map(|_| Vec::with_capacity(exp_max_row))
                    .collect(),
            });
        }

        let current_top_k = config.top_k;
        Ok(Self {
            config,
            sparse,
            stages: RefCell::new(stages),
            compact: RefCell::new(None),
            slot_scratch,
            reuse: RefCell::new(reuse),
            host_scores_raw: RefCell::new(Vec::new()),
            host_indices: RefCell::new(vec![0; heads_kv * max_row]),
            host_counts: RefCell::new(vec![0; heads_kv]),
            phys_indices_host: RefCell::new(vec![0; heads_kv * exp_max_row]),
            phys_upload_bytes: RefCell::new(vec![0; heads_kv * exp_max_row * 4]),
            current_top_k: RefCell::new(current_top_k),
            epoch: RefCell::new(1),
            pending_running_reset: Cell::new(false),
            force_adaptive_next: Cell::new(true),
            telemetry: RefCell::new(DormantTelemetry::default()),
            expand_hot_blocks,
            select_every,
            heads_kv,
            head_dim,
            full_cache_rows: capacity,
        })
    }

    fn invalidate_all_reuse(&self) {
        for r in self.reuse.borrow_mut().iter_mut() {
            r.valid = false;
            r.gpu_written_up_to = 0;
            r.steps_since_select = 0;
        }
    }

    fn invalidate_slot_reuse(&self, slot: usize) {
        if let Some(r) = self.reuse.borrow_mut().get_mut(slot) {
            r.valid = false;
            r.gpu_written_up_to = 0;
            r.steps_since_select = 0;
        }
    }

    pub(crate) fn can_capture_graph(&self, pos: usize) -> bool {
        pos < self.config.sink + self.config.recent && !self.has_capped_blocks()
    }

    pub(crate) fn has_capped_blocks(&self) -> bool {
        self.compact.borrow().is_some()
            || self
                .stages
                .borrow()
                .iter()
                .any(|s| s.tracker().capped_blocks() > 0)
    }

    pub(crate) fn is_compacted(&self) -> bool {
        self.compact.borrow().is_some()
    }

    pub(crate) fn note_prefill_chunk(&self, p0: usize, rows: usize) {
        if p0 == 0 && self.pending_running_reset.replace(false) {
            self.sparse.note_restore(0);
        }
        self.sparse.note_prefill(p0, rows);
    }

    /// Runs `sparse_sketch_chunk` for `cache.slot`.
    pub(crate) fn sketch_chunk(
        &self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        slot: usize,
        k_rows: DeviceRange<'_>,
        p0: usize,
        n: usize,
    ) -> Result<(), EngError> {
        let Some(plane_idx) = self.sparse.plane_of(slot) else {
            return Err(bad_request(format!("attention slot {slot} out of range")));
        };
        ctx.sparse_sketch_chunk(
            stream,
            SparseSketchShape {
                rows: n,
                n_kv_head: self.heads_kv,
                head_dim: self.head_dim,
                rank: self.config.rank,
                cells: self.full_cache_rows,
            },
            SparseSketchData {
                k: k_rows,
                basis: self.sparse.basis_range()?,
                sketch: self.sparse.sketch_plane(plane_idx)?,
            },
            p0,
        )
    }

    /// Restores any `CappedStub` blocks overlapping `[0..p0 + n)` before `attn_prefill` runs.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prepare_chunk(
        &self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        slot: usize,
        k: &DeviceBuffer,
        v: &DeviceBuffer,
        p0: usize,
        n: usize,
    ) -> Result<(), EngError> {
        let visible_keys = p0 + n;
        self.ensure_hot_through(ctx, stream, slot, k, v, visible_keys)
    }

    fn ensure_hot_through(
        &self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        slot: usize,
        k: &DeviceBuffer,
        v: &DeviceBuffer,
        visible_keys: usize,
    ) -> Result<(), EngError> {
        let mut stages = self.stages.borrow_mut();
        let stage = stages
            .get_mut(slot)
            .ok_or_else(|| bad_request(format!("attention slot {slot} out of range")))?;
        if stage.tracker().capped_blocks() == 0 {
            return Ok(());
        }
        let bt = self.config.block_tokens;
        let need_blocks = visible_keys.div_ceil(bt).min(stage.tracker().num_blocks());
        let mut capped = Vec::new();
        for b in 0..need_blocks {
            if let Some(BlockResidency::CappedStub { chunk_id }) = stage.tracker().residency(b) {
                capped.push((b, chunk_id));
            }
        }
        if capped.is_empty() {
            return Ok(());
        }
        let scales_offset = plane_scales_offset(self.full_cache_rows, self.heads_kv, self.head_dim);
        let planes = kv_planes_with_bases(k, v, scales_offset);
        let plan = crate::sched::dormant_recall::RecallPlan {
            promotions: capped.clone(),
            demotions: Vec::new(),
            stall_for_recall: true,
            dormant_mass_share: 1.0,
            hot_blocks: stage.tracker().hot_blocks() + capped.len(),
            capped_blocks: stage.tracker().capped_blocks() - capped.len(),
        };
        let committed = need_blocks * bt;
        let t0 = Instant::now();
        let stats = stage.execute_plan_at(
            ctx,
            stream,
            &planes,
            self.full_cache_rows,
            committed.min(visible_keys.max(need_blocks)),
            &plan,
            |b| b,
            |b| b,
            self.config.zero_evicted,
            true,
        )?;
        for &(b, _) in &capped {
            stage.tracker_mut().mark_hot(b);
        }
        let us = t0.elapsed().as_secs_f64() * 1e6;
        self.telemetry
            .borrow_mut()
            .record_visit(stats.promoted_blocks, 0, 0, us);
        Ok(())
    }

    /// Handles an entire `At::Row` Q8 attention visit when dormant recall is active.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn rotary_row(
        &self,
        io: &StepIo<'_, Cuda>,
        dims: Dims,
        cache: Cache<'_, Cuda>,
        q8_cfg: Q8Attend<'_, Cuda>,
        ld: usize,
        n: usize,
        p0: usize,
        proj: DeviceRange<'_>,
        q_norm: DeviceRange<'_>,
        k_norm: DeviceRange<'_>,
        inv_freq: Option<DeviceRange<'_>>,
        query: DeviceRange<'_>,
        part: &DeviceBuffer,
        attended: DeviceRange<'_>,
        pos_word: DeviceRange<'_>,
        kv_len_word: DeviceRange<'_>,
        status_word: DeviceRange<'_>,
    ) -> Result<(), EngError> {
        if p0 == 0 && self.pending_running_reset.replace(false) {
            self.sparse.note_restore(0);
        }
        let (hq, hkv, hd) = (dims.heads, dims.kv_heads, dims.head_dim);
        let rope = RopeParams {
            eps: dims.eps,
            rope_base: dims.freq_base,
        };
        let k_rows = q8_cfg.k_rows.range(0, n * hkv * hd * 4)?;
        let v_rows = q8_cfg.v_rows.range(0, n * hkv * hd * 4)?;
        io.ctx.attn_prep_rows(
            io.stream,
            AttnPrepRowsCall {
                shape: AttnPrepShape {
                    m: n,
                    n_head: hq,
                    n_kv_head: hkv,
                    head_dim: hd,
                    n_rot: dims.rot_dims,
                    has_gate: true,
                    slot: SlotMode::Position,
                    rows: self.full_cache_rows,
                    ld,
                },
                rope,
                admit_pos: 0,
                proj,
                q_norm,
                k_norm,
                k_rows,
                v_rows,
                q: query,
                pos: pos_word,
                status: status_word,
                inv_freq,
            },
        )?;

        let compact_cells = {
            let compact = self.compact.borrow();
            compact
                .as_ref()
                .map(|v| (v[cache.slot].hot_cells, v[cache.slot].scales_offset))
        };
        if let Some((hot_cells, hot_scales_offset)) = compact_cells {
            if n != 1 {
                return Err(bad_request(
                    "multi-row At::Row is not valid while compacted; expand_for_prefill must run first",
                ));
            }
            let phys_pos = self.ensure_append_slot_compacted(
                io.ctx, io.stream, cache.slot, cache.k, cache.v, p0,
            )?;
            let phys_buf = &self.slot_scratch[cache.slot].phys_pos;
            phys_buf.write_at_enqueue(io.stream, 0, &(phys_pos as i32).to_le_bytes())?;
            let code_bytes = hot_cells * hkv * hd;
            let scale_bytes = hot_cells * hkv * (hd / 32) * 2;
            io.ctx.kv8_append(
                io.stream,
                Kv8Shape::linear(1, hkv, hd, hot_cells, Kv8CodeScale::StoredHalf),
                Kv8Data {
                    k: k_rows,
                    v: v_rows,
                    k_codes: cache.k.range(0, code_bytes)?,
                    k_scales: cache.k.range(hot_scales_offset, scale_bytes)?,
                    v_codes: cache.v.range(0, code_bytes)?,
                    v_scales: cache.v.range(hot_scales_offset, scale_bytes)?,
                },
                phys_buf.range(0, 4)?,
                status_word,
            )?;
        } else {
            let code_bytes = self.full_cache_rows * hkv * hd;
            let scale_bytes = self.full_cache_rows * hkv * (hd / 32) * 2;
            let scales_offset = plane_scales_offset(self.full_cache_rows, hkv, hd);
            io.ctx.kv8_append(
                io.stream,
                Kv8Shape::linear(n, hkv, hd, self.full_cache_rows, Kv8CodeScale::StoredHalf),
                Kv8Data {
                    k: k_rows,
                    v: v_rows,
                    k_codes: cache.k.range(0, code_bytes)?,
                    k_scales: cache.k.range(scales_offset, scale_bytes)?,
                    v_codes: cache.v.range(0, code_bytes)?,
                    v_scales: cache.v.range(scales_offset, scale_bytes)?,
                },
                pos_word,
                status_word,
            )?;
        }

        let plane_idx = self
            .sparse
            .plane_of(cache.slot)
            .ok_or_else(|| bad_request(format!("attention slot {} out of range", cache.slot)))?;
        io.ctx.sparse_sketch(
            io.stream,
            SparseSketchShape {
                rows: n,
                n_kv_head: hkv,
                head_dim: hd,
                rank: self.config.rank,
                cells: self.full_cache_rows,
            },
            SparseSketchData {
                k: k_rows,
                basis: self.sparse.basis_range()?,
                sketch: self.sparse.sketch_plane(plane_idx)?,
            },
            pos_word,
            status_word,
        )?;

        if n > 1 {
            self.ensure_hot_through(io.ctx, io.stream, cache.slot, cache.k, cache.v, p0 + n)?;
            return self.launch_dense_q8_decode(
                io,
                dims,
                cache,
                ld,
                n,
                query,
                proj,
                part,
                attended,
                kv_len_word,
            );
        }

        let visible_keys = p0 + 1;
        let dense_cutoff = self.config.sink + self.config.recent + *self.current_top_k.borrow();
        if !self.is_compacted() && visible_keys <= dense_cutoff {
            self.ensure_hot_through(
                io.ctx,
                io.stream,
                cache.slot,
                cache.k,
                cache.v,
                visible_keys,
            )?;
            return self.launch_dense_q8_decode(
                io,
                dims,
                cache,
                ld,
                1,
                query,
                proj,
                part,
                attended,
                kv_len_word,
            );
        }

        match self.config.mode {
            DormantMode::Exact => {
                self.ensure_hot_through(
                    io.ctx,
                    io.stream,
                    cache.slot,
                    cache.k,
                    cache.v,
                    visible_keys,
                )?;
                self.launch_dense_q8_decode(
                    io,
                    dims,
                    cache,
                    ld,
                    1,
                    query,
                    proj,
                    part,
                    attended,
                    kv_len_word,
                )
            }
            DormantMode::Sparse => {
                if !self.sparse.sketch_covers(p0) {
                    if self.is_compacted() {
                        return Err(bad_request(format!(
                            "sketch prefix does not cover position {p0} while compacted"
                        )));
                    }
                    self.ensure_hot_through(
                        io.ctx,
                        io.stream,
                        cache.slot,
                        cache.k,
                        cache.v,
                        visible_keys,
                    )?;
                    return self.launch_dense_q8_decode(
                        io,
                        dims,
                        cache,
                        ld,
                        1,
                        query,
                        proj,
                        part,
                        attended,
                        kv_len_word,
                    );
                }
                self.launch_sparse_decode(
                    io,
                    dims,
                    cache,
                    p0,
                    query,
                    proj,
                    attended,
                    pos_word,
                    status_word,
                )
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_dense_q8_decode(
        &self,
        io: &StepIo<'_, Cuda>,
        dims: Dims,
        cache: Cache<'_, Cuda>,
        ld: usize,
        n: usize,
        query: DeviceRange<'_>,
        proj: DeviceRange<'_>,
        part: &DeviceBuffer,
        attended: DeviceRange<'_>,
        kv_len_word: DeviceRange<'_>,
    ) -> Result<(), EngError> {
        let (hq, hkv, hd) = (dims.heads, dims.kv_heads, dims.head_dim);
        let cells = cache.rows;
        let scales_offset = plane_scales_offset(cells, hkv, hd);
        let code_bytes = cells * hkv * hd;
        let scale_bytes = cells * hkv * (hd / 32) * 2;
        let split = AttnSplit {
            max_splits: dims.row_splits,
            min_keys: AttnSplit::Q8.min_keys,
        };
        io.ctx.attn_decode_q8(
            io.stream,
            AttnDecodeQ8Call {
                shape: AttnQ8Shape {
                    m: n,
                    n_head: hq,
                    n_kv_head: hkv,
                    head_dim: hd,
                    cells,
                    ld,
                },
                span: AttnSpan::FULL,
                split,
                scale: dims.scale,
                q: query,
                proj: Some(proj),
                k_codes: cache.k.range(0, code_bytes)?,
                k_scales: cache.k.range(scales_offset, scale_bytes)?,
                v_codes: cache.v.range(0, code_bytes)?,
                v_scales: cache.v.range(scales_offset, scale_bytes)?,
                kv_len: kv_len_word,
                part: part.range(0, attn_q8_part_bytes(n, hkv, hd, dims.row_splits)?)?,
                out: attended,
            },
        )
    }

    fn ensure_append_slot_compacted(
        &self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        slot: usize,
        k: &DeviceBuffer,
        v: &DeviceBuffer,
        p0: usize,
    ) -> Result<usize, EngError> {
        let bt = self.config.block_tokens;
        let logical_block = p0 / bt;
        let mut compact_guard = self.compact.borrow_mut();
        let compact = compact_guard
            .as_mut()
            .ok_or_else(|| bad_request("expected compact pool"))?;
        let cs = &mut compact[slot];
        if let Some(phys) = cs.phys_of(logical_block) {
            return Ok(phys * bt + (p0 % bt));
        }
        self.invalidate_slot_reuse(slot);
        if cs.free_phys.is_empty() {
            let mut stages = self.stages.borrow_mut();
            let stage = &mut stages[slot];
            let visible_keys = p0 + 1;
            let victim = cs
                .phys_to_logical
                .iter()
                .flatten()
                .copied()
                .filter(|&b| {
                    b != logical_block && !is_block_protected(b, visible_keys, &self.config)
                })
                .min_by(|&a, &b| {
                    let ua = stage.tracker().utility(a).unwrap_or(0.0);
                    let ub = stage.tracker().utility(b).unwrap_or(0.0);
                    ua.total_cmp(&ub).then_with(|| a.cmp(&b))
                })
                .ok_or_else(|| bad_request("compact pool exhausted with no evictable victim"))?;
            let victim_phys = cs.free_logical(victim).expect("victim was mapped");
            let epoch = *self.epoch.borrow();
            let chunk_id = make_chunk_id(epoch, slot, victim);
            let planes = kv_planes_with_bases(k, v, cs.scales_offset);
            let committed_for_victim = ((victim + 1) * bt).min(p0.max((victim + 1) * bt));
            let valid_tokens = (committed_for_victim - victim * bt).min(bt);
            stage.demote_block_at(
                ctx,
                stream,
                &planes,
                cs.hot_cells,
                victim,
                victim_phys,
                valid_tokens,
                chunk_id,
                false,
            )?;
            stage.tracker_mut().mark_capped(victim, chunk_id);
            self.telemetry.borrow_mut().blocks_demoted += 1;
        }
        let phys = cs
            .alloc_phys(logical_block)
            .ok_or_else(|| bad_request("compact pool allocation failed"))?;
        drop(compact_guard);
        self.invalidate_slot_reuse(slot);
        Ok(phys * bt + (p0 % bt))
    }

    fn enqueue_phys_selection(
        &self,
        stream: &DeviceStream,
        slot: usize,
        hkv: usize,
        exp_row_stride: usize,
        phys_indices: &[u32],
        phys_counts: &[u32],
    ) -> Result<(), EngError> {
        {
            let mut upload = self.phys_upload_bytes.borrow_mut();
            for (kvh, &cnt_u32) in phys_counts.iter().enumerate().take(hkv) {
                let head_cnt = (cnt_u32 as usize).min(exp_row_stride);
                let head_bytes = head_cnt * 4;
                if head_bytes == 0 {
                    continue;
                }
                if upload.len() < head_bytes {
                    upload.resize(head_bytes, 0);
                }
                let src_base = kvh * exp_row_stride;
                for (chunk, &val) in upload[..head_bytes]
                    .as_chunks_mut::<4>()
                    .0
                    .iter_mut()
                    .zip(&phys_indices[src_base..src_base + head_cnt])
                {
                    *chunk = val.to_le_bytes();
                }
                let dev_base = src_base * 4;
                let mut off = 0_usize;
                while off < head_bytes {
                    let slice_len = (head_bytes - off).min(MAX_ASYNC_H2D_SLICE);
                    self.slot_scratch[slot].phys_indices.write_at_enqueue(
                        stream,
                        dev_base + off,
                        &upload[off..off + slice_len],
                    )?;
                    off += slice_len;
                }
            }
        }
        let mut cnt_bytes = [0_u8; 64 * 4];
        let cnt_len = hkv * 4;
        for (chunk, &val) in cnt_bytes[..cnt_len]
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(&phys_counts[..hkv])
        {
            *chunk = val.to_le_bytes();
        }
        self.slot_scratch[slot]
            .phys_counts
            .write_at_enqueue(stream, 0, &cnt_bytes[..cnt_len])
    }

    #[allow(clippy::too_many_arguments)]
    fn try_launch_reused_sparse_decode(
        &self,
        io: &StepIo<'_, Cuda>,
        dims: Dims,
        cache: Cache<'_, Cuda>,
        visible_keys: usize,
        plane_idx: usize,
        query: DeviceRange<'_>,
        proj: DeviceRange<'_>,
        attended: DeviceRange<'_>,
        status_word: DeviceRange<'_>,
    ) -> Result<bool, EngError> {
        if self.select_every <= 1 || self.force_adaptive_next.get() {
            return Ok(false);
        }
        let slot = cache.slot;
        let (hq, hkv, hd) = (dims.heads, dims.kv_heads, dims.head_dim);
        let bt = self.config.block_tokens;
        let chosen_top_k = *self.current_top_k.borrow();
        let row_stride = chosen_top_k + self.config.sink + self.config.recent;
        let exp_row_stride = row_stride + self.select_every + self.expand_hot_blocks * bt;

        let (cached_cand_hi, gpu_written_up_to) = {
            let reuse = self.reuse.borrow();
            let r = &reuse[slot];
            if !r.valid
                || r.steps_since_select >= self.select_every
                || r.gpu_written_up_to < r.cached_cand_hi
                || visible_keys < r.gpu_written_up_to
                || visible_keys - r.gpu_written_up_to > self.select_every
                || visible_keys - r.cached_cand_hi > self.config.recent + self.select_every
            {
                return Ok(false);
            }
            (r.cached_cand_hi, r.gpu_written_up_to)
        };

        let t0 = Instant::now();
        let delta_len = visible_keys - gpu_written_up_to;
        let mut phys_counts = [0_u32; 64];
        let mut delta_bytes = [0_u8; 64 * 4];
        let target_cells_and_scales = {
            let mut reuse = self.reuse.borrow_mut();
            let r = &mut reuse[slot];
            let compact_guard = self.compact.borrow();
            if let Some(compact_vec) = compact_guard.as_ref() {
                let cs = &compact_vec[slot];
                let first_blk = gpu_written_up_to / bt;
                let last_blk = visible_keys.div_ceil(bt);
                for b in first_blk..last_blk {
                    if cs.phys_of(b).is_none() {
                        r.valid = false;
                        return Ok(false);
                    }
                }
                for (i, t) in (gpu_written_up_to..visible_keys).enumerate() {
                    let phys = cs.phys_of(t / bt).expect("verified recent hot block");
                    let val = (phys * bt + (t % bt)) as u32;
                    delta_bytes[i * 4..(i + 1) * 4].copy_from_slice(&val.to_le_bytes());
                }
                let prev_recent = gpu_written_up_to - cached_cand_hi;
                for (kvh, cnt_out) in phys_counts.iter_mut().enumerate().take(hkv) {
                    let mid_len = r.mid_phys[kvh].len();
                    if delta_len > 0 {
                        let dev_word = kvh * exp_row_stride + mid_len + prev_recent;
                        self.slot_scratch[slot].phys_indices.write_at_enqueue(
                            io.stream,
                            dev_word * 4,
                            &delta_bytes[..delta_len * 4],
                        )?;
                    }
                    *cnt_out = (mid_len + (visible_keys - cached_cand_hi)) as u32;
                }
                r.gpu_written_up_to = visible_keys;
                r.steps_since_select += 1;
                (cs.hot_cells, cs.scales_offset)
            } else {
                let stages = self.stages.borrow();
                let tracker = stages[slot].tracker();
                let first_blk = gpu_written_up_to / bt;
                let last_blk = visible_keys.div_ceil(bt);
                for b in first_blk..last_blk {
                    if !matches!(tracker.residency(b), Some(BlockResidency::Hot)) {
                        r.valid = false;
                        return Ok(false);
                    }
                }
                for (i, t) in (gpu_written_up_to..visible_keys).enumerate() {
                    let val = t as u32;
                    delta_bytes[i * 4..(i + 1) * 4].copy_from_slice(&val.to_le_bytes());
                }
                let prev_recent = gpu_written_up_to - cached_cand_hi;
                for (kvh, cnt_out) in phys_counts.iter_mut().enumerate().take(hkv) {
                    let mid_len = r.mid_phys[kvh].len();
                    if delta_len > 0 {
                        let dev_word = kvh * exp_row_stride + mid_len + prev_recent;
                        self.slot_scratch[slot].phys_indices.write_at_enqueue(
                            io.stream,
                            dev_word * 4,
                            &delta_bytes[..delta_len * 4],
                        )?;
                    }
                    *cnt_out = (mid_len + (visible_keys - cached_cand_hi)) as u32;
                }
                r.gpu_written_up_to = visible_keys;
                r.steps_since_select += 1;
                (
                    self.full_cache_rows,
                    plane_scales_offset(self.full_cache_rows, hkv, hd),
                )
            }
        };

        let mut cnt_bytes = [0_u8; 64 * 4];
        let cnt_len = hkv * 4;
        for (chunk, &val) in cnt_bytes[..cnt_len]
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(&phys_counts[..hkv])
        {
            *chunk = val.to_le_bytes();
        }
        self.slot_scratch[slot].phys_counts.write_at_enqueue(
            io.stream,
            0,
            &cnt_bytes[..cnt_len],
        )?;

        let us = t0.elapsed().as_secs_f64() * 1e6;
        self.telemetry
            .borrow_mut()
            .record_visit(0, 0, chosen_top_k, us);
        self.sparse.note_launch(plane_idx);

        let (cells, scales_offset) = target_cells_and_scales;
        let code_bytes = cells * hkv * hd;
        let scale_bytes = cells * hkv * (hd / 32) * 2;
        let phys_idx_bytes = hkv * exp_row_stride * 4;
        io.ctx.sparse_decode(
            io.stream,
            SparseDecodeShape {
                n_kv_head: hkv,
                n_head: hq,
                head_dim: hd,
                cells,
                row: exp_row_stride,
                scale: dims.scale,
            },
            SparseDecodeData {
                q: query,
                k_codes: cache.k.range(0, code_bytes)?,
                k_scales: cache.k.range(scales_offset, scale_bytes)?,
                v_codes: cache.v.range(0, code_bytes)?,
                v_scales: cache.v.range(scales_offset, scale_bytes)?,
                indices: self.slot_scratch[slot]
                    .phys_indices
                    .range(0, phys_idx_bytes)?,
                counts: self.slot_scratch[slot].phys_counts.range(0, hkv * 4)?,
                out: attended,
                proj: Some(proj),
                status: status_word,
            },
        )?;
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_sparse_decode(
        &self,
        io: &StepIo<'_, Cuda>,
        dims: Dims,
        cache: Cache<'_, Cuda>,
        p0: usize,
        query: DeviceRange<'_>,
        proj: DeviceRange<'_>,
        attended: DeviceRange<'_>,
        pos_word: DeviceRange<'_>,
        status_word: DeviceRange<'_>,
    ) -> Result<(), EngError> {
        let (hq, hkv, hd) = (dims.heads, dims.kv_heads, dims.head_dim);
        let visible_keys = p0 + 1;
        let sink = self.config.sink;
        let recent = self.config.recent;
        let bt = self.config.block_tokens;
        let plane_idx = self
            .sparse
            .plane_of(cache.slot)
            .ok_or_else(|| bad_request(format!("attention slot {} out of range", cache.slot)))?;
        if self.try_launch_reused_sparse_decode(
            io,
            dims,
            cache,
            visible_keys,
            plane_idx,
            query,
            proj,
            attended,
            status_word,
        )? {
            return Ok(());
        }
        let scores_range = self.sparse.scores_range()?;

        // Variance-preserving scale for unit-norm orthonormal projection basis:
        // E[||B q||^2] = (rank / head_dim) ||q||^2, so scaling by sqrt(head_dim / rank)
        // preserves full-dimensional distractor logit variance and restores GQA softmax contrast.
        let score_scale = dims.scale * ((hd as f32) / (self.config.rank as f32)).sqrt();
        io.ctx.sparse_score(
            io.stream,
            SparseScoreShape {
                n_q_head: hq,
                n_kv_head: hkv,
                head_dim: hd,
                rank: self.config.rank,
                cells: self.full_cache_rows,
                sink,
                recent,
                scale: score_scale,
            },
            SparseScoreData {
                q: query,
                basis: self.sparse.basis_range()?,
                sketch: self.sparse.sketch_plane(plane_idx)?,
                scores: scores_range,
            },
            pos_word,
            status_word,
        )?;

        let t0 = Instant::now();
        let adaptive_step = self.force_adaptive_next.get()
            || (self.config.adaptive_every > 0
                && self
                    .telemetry
                    .borrow()
                    .decode_steps
                    .is_multiple_of(self.config.adaptive_every as u64));

        let chosen_top_k = *self.current_top_k.borrow();
        let topk_shape = SparseTopkShape {
            n_kv_head: hkv,
            cells: self.full_cache_rows,
            top_k: chosen_top_k,
            sink,
            recent,
        };
        let idx_range = self
            .sparse
            .indices_range()?
            .slice(0, topk_shape.index_bytes())?;
        let cnt_range = self.sparse.counts_range()?;
        io.ctx.sparse_topk(
            io.stream,
            topk_shape,
            SparseTopkData {
                scores: scores_range,
                indices: idx_range,
                counts: cnt_range,
            },
            pos_word,
            status_word,
        )?;

        // Read indices + counts (<= 8.5 KiB) for physical slot remap and cluster detection.
        let mut host_idx_bytes = vec![0u8; topk_shape.index_bytes()];
        let mut host_cnt_bytes = vec![0u8; topk_shape.count_bytes()];
        self.sparse
            .indices_buffer()
            .read_at(io.stream, 0, &mut host_idx_bytes)?;
        self.sparse
            .counts_buffer()
            .read_at(io.stream, 0, &mut host_cnt_bytes)?;

        let row_stride = chosen_top_k + sink + recent;
        {
            let mut host_indices = self.host_indices.borrow_mut();
            let mut host_counts = self.host_counts.borrow_mut();
            for (d, bytes) in host_indices[..hkv * row_stride]
                .iter_mut()
                .zip(host_idx_bytes.as_chunks::<4>().0)
            {
                *d = u32::from_le_bytes(*bytes);
            }
            for (d, bytes) in host_counts[..hkv]
                .iter_mut()
                .zip(host_cnt_bytes.as_chunks::<4>().0)
            {
                *d = u32::from_le_bytes(*bytes);
            }
        }

        let num_blocks = visible_keys.div_ceil(bt);
        let mut block_counts = vec![0_u32; num_blocks];
        let mut total_picks = 0_u64;
        {
            let host_indices = self.host_indices.borrow();
            let host_counts = self.host_counts.borrow();
            for (kvh, &cnt_u32) in host_counts.iter().enumerate().take(hkv) {
                let cnt = cnt_u32 as usize;
                let take = cnt.saturating_sub(sink + recent);
                let head_row = &host_indices[kvh * row_stride..kvh * row_stride + take];
                for &cell in head_row {
                    let b = (cell as usize) / bt;
                    if b < num_blocks {
                        block_counts[b] += 1;
                        total_picks += 1;
                    }
                }
            }
        }

        let per_block_mass: Vec<f32> = if adaptive_step {
            let cand_len = visible_keys - sink - recent;
            let need_raw = cand_len * 4;
            let mut raw = self.host_scores_raw.borrow_mut();
            if raw.len() < need_raw {
                raw.resize(need_raw, 0);
            }
            let scores_buf = self.sparse.scores_buffer();
            let mut per_block_f64 = vec![0.0_f64; num_blocks];
            for kvh in 0..hkv {
                let dev_off = (kvh * self.full_cache_rows + sink) * 4;
                scores_buf.read_at(io.stream, dev_off, &mut raw[..need_raw])?;
                let mut head_sum = 0.0_f64;
                for bytes in raw[..need_raw].as_chunks::<4>().0 {
                    let s = f32::from_le_bytes(*bytes);
                    if s.is_finite() && s > 0.0 {
                        head_sum += f64::from(s);
                    }
                }
                let inv_head = if head_sum > 0.0 {
                    1.0 / (head_sum * (hkv as f64))
                } else {
                    1.0 / ((cand_len.max(1) * hkv) as f64)
                };
                if head_sum > 0.0 {
                    for (offset, bytes) in raw[..need_raw].as_chunks::<4>().0.iter().enumerate() {
                        let s = f32::from_le_bytes(*bytes);
                        if s.is_finite() && s > 0.0 {
                            per_block_f64[(sink + offset) / bt] += f64::from(s) * inv_head;
                        }
                    }
                } else {
                    for offset in 0..cand_len {
                        per_block_f64[(sink + offset) / bt] += inv_head;
                    }
                }
            }
            per_block_f64.into_iter().map(|m| m as f32).collect()
        } else {
            let inv = if total_picks > 0 {
                1.0 / (total_picks as f32)
            } else {
                0.0
            };
            block_counts.iter().map(|&c| (c as f32) * inv).collect()
        };

        // Cap active selected blocks strictly at `low_watermark_blocks - protected_count` so
        // steady-state hot residency never triggers sawtooth high->low->high thrashing, and gate
        // cold `CappedStub` promotions on genuine above-background concentration.
        let protected_count = (0..num_blocks)
            .filter(|&b| is_block_protected(b, visible_keys, &self.config))
            .count();
        let max_active = self
            .config
            .low_watermark_blocks
            .saturating_sub(protected_count);
        let cand_blocks = num_blocks.saturating_sub(protected_count).max(1);
        let min_cold_mass = (2.0 / (cand_blocks as f32)).clamp(0.0008, 0.15);
        let expected_hits = (total_picks as f32) / (cand_blocks as f32);
        let max_block_hits = ((hkv * bt * 3) / 4).max(1) as u32;
        let min_cold_hits = ((expected_hits * 4.0).ceil() as u32)
            .max(24)
            .min(max_block_hits);

        let slot = cache.slot;
        let selected_blocks: Vec<usize> = {
            let stages = self.stages.borrow();
            let tracker = stages[slot].tracker();
            let mut ranked_blocks: Vec<usize> = (0..num_blocks)
                .filter(|&b| {
                    !is_block_protected(b, visible_keys, &self.config)
                        && (per_block_mass[b] > 0.0 || block_counts[b] > 0)
                })
                .collect();
            ranked_blocks.sort_by(|&a, &b| {
                per_block_mass[b]
                    .total_cmp(&per_block_mass[a])
                    .then_with(|| block_counts[b].cmp(&block_counts[a]))
                    .then_with(|| a.cmp(&b))
            });

            let mut chosen = Vec::with_capacity(max_active);
            let mut cum_mass = 0.0_f32;
            let mut cold_promoted = 0_usize;
            for (rank_idx, b) in ranked_blocks.into_iter().enumerate() {
                if chosen.len() >= max_active {
                    break;
                }
                let is_hot = matches!(tracker.residency(b), Some(BlockResidency::Hot));
                if is_hot {
                    chosen.push(b);
                    cum_mass += per_block_mass[b];
                } else if cold_promoted < MAX_COLD_PROMOTIONS_PER_STEP {
                    let strong = if adaptive_step {
                        (per_block_mass[b] >= min_cold_mass && cum_mass < self.config.target_mass)
                            || (rank_idx < 4 && per_block_mass[b] >= min_cold_mass * 0.75)
                    } else {
                        block_counts[b] >= min_cold_hits
                    };
                    if strong {
                        chosen.push(b);
                        cum_mass += per_block_mass[b];
                        cold_promoted += 1;
                    }
                }
            }
            chosen.sort_unstable();
            chosen
        };

        let epoch = *self.epoch.borrow();
        let exp_row_stride = row_stride + self.select_every + self.expand_hot_blocks * bt;
        let cand_hi = visible_keys - recent;
        let mut compact_guard = self.compact.borrow_mut();

        if let Some(compact_vec) = compact_guard.as_mut() {
            let cs = &mut compact_vec[slot];
            let selected_set: BTreeSet<usize> = selected_blocks.iter().copied().collect();

            let mut stages = self.stages.borrow_mut();
            let stage = &mut stages[slot];
            let mut plan = stage.tracker_mut().observe_and_plan(
                visible_keys,
                &per_block_mass,
                &selected_blocks,
                |b| make_chunk_id(epoch, slot, b),
            )?;

            // Capture physical slots for demotions before freeing them.
            let mut demote_phys = std::collections::BTreeMap::new();
            for &(b, _) in &plan.demotions {
                if let Some(p) = cs.phys_of(b) {
                    demote_phys.insert(b, p);
                }
            }

            // Free any extra cold non-selected/non-protected blocks if promotions exceed free slots.
            let freed_by_plan = demote_phys.len();
            if plan.promotions.len() > cs.free_phys.len() + freed_by_plan {
                let need_extra = plan.promotions.len() - (cs.free_phys.len() + freed_by_plan);
                let mut candidates: Vec<usize> = cs
                    .phys_to_logical
                    .iter()
                    .flatten()
                    .copied()
                    .filter(|&b| {
                        !demote_phys.contains_key(&b)
                            && !selected_set.contains(&b)
                            && !is_block_protected(b, visible_keys, &self.config)
                            && matches!(stage.tracker().residency(b), Some(BlockResidency::Hot))
                    })
                    .collect();
                candidates.sort_by(|&a, &b| {
                    let ua = stage.tracker().utility(a).unwrap_or(0.0);
                    let ub = stage.tracker().utility(b).unwrap_or(0.0);
                    ua.total_cmp(&ub).then_with(|| a.cmp(&b))
                });
                candidates.truncate(need_extra);
                for b in candidates {
                    if let Some(p) = cs.phys_of(b) {
                        let cid = make_chunk_id(epoch, slot, b);
                        demote_phys.insert(b, p);
                        plan.demotions.push((b, cid));
                        stage.tracker_mut().mark_capped(b, cid);
                    }
                }
            }

            let mut promote_phys = std::collections::BTreeMap::new();
            for &(b, _) in &plan.demotions {
                let _ = cs.free_logical(b);
            }
            for &(b, _) in &plan.promotions {
                let p = cs.alloc_phys(b).ok_or_else(|| {
                    bad_request(format!("compact slot exhausted promoting block {b}"))
                })?;
                promote_phys.insert(b, p);
            }

            let planes = kv_planes_with_bases(cache.k, cache.v, cs.scales_offset);
            let stats = stage.execute_plan_at(
                io.ctx,
                io.stream,
                &planes,
                cs.hot_cells,
                visible_keys,
                &plan,
                |b| demote_phys[&b],
                |b| promote_phys[&b],
                false,
                true,
            )?;

            // Expand all 128 cells of the top `expand_hot_blocks` highest-relevance hot blocks so
            // full semantic/induction blocks in VRAM are attended with exact Q8 KV.
            let mut hot_cands: Vec<(usize, f32)> = cs
                .phys_to_logical
                .iter()
                .flatten()
                .copied()
                .filter(|&b| b < num_blocks && !is_block_protected(b, visible_keys, &self.config))
                .map(|b| {
                    let score = per_block_mass[b].max(stage.tracker().utility(b).unwrap_or(0.0));
                    (b, score)
                })
                .filter(|&(_, s)| s > 0.0)
                .collect();
            hot_cands.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            hot_cands.truncate(self.expand_hot_blocks);
            let expand_blocks: Vec<usize> = hot_cands.into_iter().map(|(b, _)| b).collect();
            let expand_set: BTreeSet<usize> = expand_blocks.iter().copied().collect();

            let mut phys_counts = [0_u32; 64];
            let mut mid_lens = [0_usize; 64];
            {
                let host_indices = self.host_indices.borrow();
                let host_counts = self.host_counts.borrow();
                let mut phys_indices_host = self.phys_indices_host.borrow_mut();
                for kvh in 0..hkv {
                    let cnt = host_counts[kvh] as usize;
                    let take = cnt.saturating_sub(sink + recent);
                    let sink_end_in_row = (take + sink).min(cnt);
                    let mut out_len = 0_usize;
                    for &eb in &expand_blocks {
                        if let Some(phys) = cs.phys_of(eb) {
                            let t_lo = (eb * bt).max(sink);
                            let t_hi = ((eb + 1) * bt).min(cand_hi);
                            for t in t_lo..t_hi {
                                phys_indices_host[kvh * exp_row_stride + out_len] =
                                    (phys * bt + (t % bt)) as u32;
                                out_len += 1;
                            }
                        }
                    }
                    for &cell in &host_indices[kvh * row_stride..kvh * row_stride + take] {
                        let b = (cell as usize) / bt;
                        if !expand_set.contains(&b)
                            && let Some(phys) = cs.phys_of(b)
                        {
                            phys_indices_host[kvh * exp_row_stride + out_len] =
                                (phys * bt + (cell as usize % bt)) as u32;
                            out_len += 1;
                        }
                    }
                    for &cell in
                        &host_indices[kvh * row_stride + take..kvh * row_stride + sink_end_in_row]
                    {
                        let b = (cell as usize) / bt;
                        if let Some(phys) = cs.phys_of(b) {
                            phys_indices_host[kvh * exp_row_stride + out_len] =
                                (phys * bt + (cell as usize % bt)) as u32;
                            out_len += 1;
                        }
                    }
                    mid_lens[kvh] = out_len;
                    for &cell in
                        &host_indices[kvh * row_stride + sink_end_in_row..kvh * row_stride + cnt]
                    {
                        let b = (cell as usize) / bt;
                        if let Some(phys) = cs.phys_of(b) {
                            phys_indices_host[kvh * exp_row_stride + out_len] =
                                (phys * bt + (cell as usize % bt)) as u32;
                            out_len += 1;
                        }
                    }
                    phys_counts[kvh] = out_len as u32;
                }
            }
            {
                let phys_indices_host = self.phys_indices_host.borrow();
                let mut reuse = self.reuse.borrow_mut();
                let r = &mut reuse[slot];
                let expect_recent = visible_keys - cand_hi;
                let mut all_recent_ok = self.select_every <= 64;
                for (kvh, &mlen) in mid_lens.iter().enumerate().take(hkv) {
                    r.mid_phys[kvh].clear();
                    r.mid_phys[kvh].extend_from_slice(
                        &phys_indices_host[kvh * exp_row_stride..kvh * exp_row_stride + mlen],
                    );
                    if (phys_counts[kvh] as usize) != mlen + expect_recent {
                        all_recent_ok = false;
                    }
                }
                r.cached_cand_hi = cand_hi;
                r.gpu_written_up_to = visible_keys;
                r.steps_since_select = 1;
                r.valid = self.select_every > 1 && all_recent_ok;
                self.enqueue_phys_selection(
                    io.stream,
                    slot,
                    hkv,
                    exp_row_stride,
                    &phys_indices_host,
                    &phys_counts,
                )?;
            }
            let phys_idx_bytes = hkv * exp_row_stride * 4;
            let phys_idx_range = self.slot_scratch[slot]
                .phys_indices
                .range(0, phys_idx_bytes)?;
            let cnt_range = self.slot_scratch[slot].phys_counts.range(0, hkv * 4)?;

            let us = t0.elapsed().as_secs_f64() * 1e6;
            self.telemetry.borrow_mut().record_visit(
                stats.promoted_blocks,
                stats.demoted_blocks,
                chosen_top_k,
                us,
            );
            self.sparse.note_launch(plane_idx);

            let code_bytes = cs.hot_cells * hkv * hd;
            let scale_bytes = cs.hot_cells * hkv * (hd / 32) * 2;
            return io.ctx.sparse_decode(
                io.stream,
                SparseDecodeShape {
                    n_kv_head: hkv,
                    n_head: hq,
                    head_dim: hd,
                    cells: cs.hot_cells,
                    row: exp_row_stride,
                    scale: dims.scale,
                },
                SparseDecodeData {
                    q: query,
                    k_codes: cache.k.range(0, code_bytes)?,
                    k_scales: cache.k.range(cs.scales_offset, scale_bytes)?,
                    v_codes: cache.v.range(0, code_bytes)?,
                    v_scales: cache.v.range(cs.scales_offset, scale_bytes)?,
                    indices: phys_idx_range,
                    counts: cnt_range,
                    out: attended,
                    proj: Some(proj),
                    status: status_word,
                },
            );
        }

        // Uncompacted sparse path (full_cache_rows).
        let mut stages = self.stages.borrow_mut();
        let stage = &mut stages[slot];
        let plan = stage.tracker_mut().observe_and_plan(
            visible_keys,
            &per_block_mass,
            &selected_blocks,
            |b| make_chunk_id(epoch, slot, b),
        )?;
        let scales_offset = plane_scales_offset(self.full_cache_rows, hkv, hd);
        let planes = kv_planes_with_bases(cache.k, cache.v, scales_offset);
        let stats = stage.execute_plan_at(
            io.ctx,
            io.stream,
            &planes,
            self.full_cache_rows,
            visible_keys,
            &plan,
            |b| b,
            |b| b,
            self.config.zero_evicted,
            true,
        )?;

        let mut hot_cands: Vec<(usize, f32)> = (0..num_blocks)
            .filter(|&b| {
                !is_block_protected(b, visible_keys, &self.config)
                    && matches!(stage.tracker().residency(b), Some(BlockResidency::Hot))
            })
            .map(|b| {
                let score = per_block_mass[b].max(stage.tracker().utility(b).unwrap_or(0.0));
                (b, score)
            })
            .filter(|&(_, s)| s > 0.0)
            .collect();
        hot_cands.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        hot_cands.truncate(self.expand_hot_blocks);
        let expand_blocks: Vec<usize> = hot_cands.into_iter().map(|(b, _)| b).collect();
        let expand_set: BTreeSet<usize> = expand_blocks.iter().copied().collect();

        let mut phys_counts = [0_u32; 64];
        let mut mid_lens = [0_usize; 64];
        {
            let host_indices = self.host_indices.borrow();
            let host_counts = self.host_counts.borrow();
            let mut phys_indices_host = self.phys_indices_host.borrow_mut();
            for kvh in 0..hkv {
                let cnt = host_counts[kvh] as usize;
                let take = cnt.saturating_sub(sink + recent);
                let sink_end_in_row = (take + sink).min(cnt);
                let mut out_len = 0_usize;
                for &eb in &expand_blocks {
                    let t_lo = (eb * bt).max(sink);
                    let t_hi = ((eb + 1) * bt).min(cand_hi);
                    for t in t_lo..t_hi {
                        phys_indices_host[kvh * exp_row_stride + out_len] = t as u32;
                        out_len += 1;
                    }
                }
                for &cell in &host_indices[kvh * row_stride..kvh * row_stride + take] {
                    let b = (cell as usize) / bt;
                    if !expand_set.contains(&b)
                        && matches!(stage.tracker().residency(b), Some(BlockResidency::Hot))
                    {
                        phys_indices_host[kvh * exp_row_stride + out_len] = cell;
                        out_len += 1;
                    }
                }
                for &cell in
                    &host_indices[kvh * row_stride + take..kvh * row_stride + sink_end_in_row]
                {
                    phys_indices_host[kvh * exp_row_stride + out_len] = cell;
                    out_len += 1;
                }
                mid_lens[kvh] = out_len;
                for &cell in
                    &host_indices[kvh * row_stride + sink_end_in_row..kvh * row_stride + cnt]
                {
                    phys_indices_host[kvh * exp_row_stride + out_len] = cell;
                    out_len += 1;
                }
                phys_counts[kvh] = out_len as u32;
            }
        }
        drop(stages);
        {
            let phys_indices_host = self.phys_indices_host.borrow();
            let mut reuse = self.reuse.borrow_mut();
            let r = &mut reuse[slot];
            let expect_recent = visible_keys - cand_hi;
            let mut all_recent_ok = self.select_every <= 64;
            for (kvh, &mlen) in mid_lens.iter().enumerate().take(hkv) {
                r.mid_phys[kvh].clear();
                r.mid_phys[kvh].extend_from_slice(
                    &phys_indices_host[kvh * exp_row_stride..kvh * exp_row_stride + mlen],
                );
                if (phys_counts[kvh] as usize) != mlen + expect_recent {
                    all_recent_ok = false;
                }
            }
            r.cached_cand_hi = cand_hi;
            r.gpu_written_up_to = visible_keys;
            r.steps_since_select = 1;
            r.valid = self.select_every > 1 && all_recent_ok;
            self.enqueue_phys_selection(
                io.stream,
                slot,
                hkv,
                exp_row_stride,
                &phys_indices_host,
                &phys_counts,
            )?;
        }
        let phys_idx_bytes = hkv * exp_row_stride * 4;

        let us = t0.elapsed().as_secs_f64() * 1e6;
        self.telemetry.borrow_mut().record_visit(
            stats.promoted_blocks,
            stats.demoted_blocks,
            chosen_top_k,
            us,
        );
        self.sparse.note_launch(plane_idx);

        let code_bytes = self.full_cache_rows * hkv * hd;
        let scale_bytes = self.full_cache_rows * hkv * (hd / 32) * 2;
        io.ctx.sparse_decode(
            io.stream,
            SparseDecodeShape {
                n_kv_head: hkv,
                n_head: hq,
                head_dim: hd,
                cells: self.full_cache_rows,
                row: exp_row_stride,
                scale: dims.scale,
            },
            SparseDecodeData {
                q: query,
                k_codes: cache.k.range(0, code_bytes)?,
                k_scales: cache.k.range(scales_offset, scale_bytes)?,
                v_codes: cache.v.range(0, code_bytes)?,
                v_scales: cache.v.range(scales_offset, scale_bytes)?,
                indices: self.slot_scratch[slot]
                    .phys_indices
                    .range(0, phys_idx_bytes)?,
                counts: self.slot_scratch[slot].phys_counts.range(0, hkv * 4)?,
                out: attended,
                proj: Some(proj),
                status: status_word,
            },
        )
    }

    /// Ensures `State` is expanded back to `full_cache_rows` before a multi-row `prefill`.
    pub(crate) fn expand_for_prefill(
        &self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        state: &mut State,
        p0: usize,
    ) -> Result<(), EngError> {
        if p0 == 0 && self.pending_running_reset.replace(false) {
            self.sparse.note_restore(0);
        }
        if self.is_compacted() {
            self.expand_state_to_full(ctx, stream, state, p0)?;
        }
        Ok(())
    }

    /// Seals prefill `[p0 .. p0 + total_rows)`, demotes cold blocks past `high_watermark_blocks`,
    /// and compacts `State` KV pools in Arm C (`Sparse`) when configured.
    pub(crate) fn seal_prefill(
        &self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        state: &mut State,
        p0: usize,
        total_rows: usize,
    ) -> Result<(), EngError> {
        if p0 == 0 && self.pending_running_reset.replace(false) {
            self.sparse.note_restore(0);
        }
        self.sparse.note_prefill(p0, total_rows);
        self.force_adaptive_next.set(true);
        self.invalidate_all_reuse();
        let committed = p0 + total_rows;
        self.demote_and_maybe_compact(ctx, stream, state, committed)
    }

    /// Advances `sketch_prefix` after one decode step at `pos`, triggers Arm D periodic
    /// re-eviction every `block_tokens`, and compacts `State` if Arm C just crossed `high_watermark`.
    pub(crate) fn after_decode_step(
        &self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        state: &mut State,
        pos: usize,
    ) -> Result<(), EngError> {
        if pos == 0 && self.pending_running_reset.replace(false) {
            self.sparse.note_restore(0);
        }
        self.sparse.note_appended(pos);
        self.force_adaptive_next.set(false);
        self.telemetry.borrow_mut().decode_steps += 1;
        let visible_keys = pos + 1;
        let bt = self.config.block_tokens;
        let num_blocks = visible_keys.div_ceil(bt);
        if num_blocks <= self.config.high_watermark_blocks {
            return Ok(());
        }
        if self.config.mode == DormantMode::Exact && visible_keys.is_multiple_of(bt) {
            self.demote_cold_uncompacted(ctx, stream, state, visible_keys)?;
        } else if self.config.mode == DormantMode::Sparse
            && self.config.compact_vram
            && !self.is_compacted()
        {
            self.demote_and_maybe_compact(ctx, stream, state, visible_keys)?;
        }
        Ok(())
    }

    fn demote_cold_uncompacted(
        &self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        state: &State,
        committed: usize,
    ) -> Result<(), EngError> {
        let bt = self.config.block_tokens;
        let num_blocks = committed.div_ceil(bt);
        if num_blocks <= self.config.high_watermark_blocks {
            return Ok(());
        }
        self.invalidate_all_reuse();
        let recency = recency_masses(num_blocks);
        let epoch = *self.epoch.borrow();
        let scales_offset = plane_scales_offset(self.full_cache_rows, self.heads_kv, self.head_dim);
        let mut stages = self.stages.borrow_mut();
        for (slot, stage) in stages.iter_mut().enumerate() {
            let plan = stage
                .tracker_mut()
                .observe_and_plan(committed, &recency, &[], |b| make_chunk_id(epoch, slot, b))?;
            if plan.demotions.is_empty() && plan.promotions.is_empty() {
                continue;
            }
            let cache = state.cache(slot)?;
            let planes = kv_planes_with_bases(cache.k, cache.v, scales_offset);
            let stats = stage.execute_plan_at(
                ctx,
                stream,
                &planes,
                self.full_cache_rows,
                committed,
                &plan,
                |b| b,
                |b| b,
                self.config.zero_evicted,
                true,
            )?;
            self.telemetry.borrow_mut().blocks_demoted += stats.demoted_blocks as u64;
            self.telemetry.borrow_mut().blocks_promoted += stats.promoted_blocks as u64;
        }
        Ok(())
    }

    fn demote_and_maybe_compact(
        &self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        state: &mut State,
        committed: usize,
    ) -> Result<(), EngError> {
        let bt = self.config.block_tokens;
        let num_blocks = committed.div_ceil(bt);
        if num_blocks <= self.config.high_watermark_blocks {
            return Ok(());
        }
        self.demote_cold_uncompacted(ctx, stream, state, committed)?;
        if self.config.mode != DormantMode::Sparse
            || !self.config.compact_vram
            || self.is_compacted()
        {
            return Ok(());
        }
        let full_blocks = self.full_cache_rows.div_ceil(bt);
        let extra = 2;
        let hot_pool_blocks = self.config.high_watermark_blocks + extra;
        if hot_pool_blocks >= full_blocks {
            return Ok(());
        }

        let stages = self.stages.borrow();
        let mut compact_slots = Vec::with_capacity(stages.len());
        let hot_cells = hot_pool_blocks * bt;
        let hot_plane_bytes = plane_bytes(hot_cells, self.heads_kv, self.head_dim, true);
        let full_scales_offset =
            plane_scales_offset(self.full_cache_rows, self.heads_kv, self.head_dim);
        let hot_scales_offset = plane_scales_offset(hot_cells, self.heads_kv, self.head_dim);

        for (slot, stage) in stages.iter().enumerate() {
            let mut cs = CompactSlot::new(
                full_blocks,
                hot_pool_blocks,
                bt,
                self.heads_kv,
                self.head_dim,
            );
            let k_hot = ctx.allocate(hot_plane_bytes)?;
            let v_hot = ctx.allocate(hot_plane_bytes)?;
            k_hot.zero_at(stream, 0, hot_plane_bytes)?;
            v_hot.zero_at(stream, 0, hot_plane_bytes)?;

            let cache = state.cache(slot)?;
            let full_planes = kv_planes_with_bases(cache.k, cache.v, full_scales_offset);
            let hot_planes = kv_planes_with_bases(&k_hot, &v_hot, hot_scales_offset);

            for b in 0..num_blocks {
                if matches!(stage.tracker().residency(b), Some(BlockResidency::Hot)) {
                    let phys = cs
                        .alloc_phys(b)
                        .ok_or_else(|| bad_request("hot blocks exceed initial compact pool"))?;
                    let valid_tokens = (committed - b * bt).min(bt);
                    copy_block_d2d(
                        ctx,
                        stream,
                        &full_planes,
                        self.full_cache_rows,
                        b,
                        &hot_planes,
                        hot_cells,
                        phys,
                        valid_tokens,
                        bt,
                        self.heads_kv,
                        self.head_dim,
                    )?;
                }
            }
            stream.synchronize()?;
            state.replace_attend_cache(slot, k_hot, v_hot, hot_cells)?;
            compact_slots.push(cs);
        }
        *self.compact.borrow_mut() = Some(compact_slots);
        self.invalidate_all_reuse();
        Ok(())
    }

    fn expand_state_to_full(
        &self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        state: &mut State,
        restore_rows: usize,
    ) -> Result<(), EngError> {
        self.invalidate_all_reuse();
        let Some(compact_slots) = self.compact.borrow_mut().take() else {
            return Ok(());
        };
        let bt = self.config.block_tokens;
        let full_plane_bytes =
            plane_bytes(self.full_cache_rows, self.heads_kv, self.head_dim, true);
        let full_scales_offset =
            plane_scales_offset(self.full_cache_rows, self.heads_kv, self.head_dim);
        let mut stages = self.stages.borrow_mut();

        for (slot, cs) in compact_slots.into_iter().enumerate() {
            let k_full = ctx.allocate(full_plane_bytes)?;
            let v_full = ctx.allocate(full_plane_bytes)?;
            k_full.zero_at(stream, 0, full_plane_bytes)?;
            v_full.zero_at(stream, 0, full_plane_bytes)?;
            let hot_cache = state.cache(slot)?;
            let hot_planes = kv_planes_with_bases(hot_cache.k, hot_cache.v, cs.scales_offset);
            let full_planes = kv_planes_with_bases(&k_full, &v_full, full_scales_offset);

            let stage = &mut stages[slot];
            let keep_blocks = restore_rows.div_ceil(bt).min(stage.tracker().num_blocks());
            let mut capped_to_restore = Vec::new();
            for b in 0..keep_blocks {
                if let Some(phys) = cs.phys_of(b) {
                    let valid_tokens = (restore_rows - b * bt).min(bt);
                    copy_block_d2d(
                        ctx,
                        stream,
                        &hot_planes,
                        cs.hot_cells,
                        phys,
                        &full_planes,
                        self.full_cache_rows,
                        b,
                        valid_tokens,
                        bt,
                        self.heads_kv,
                        self.head_dim,
                    )?;
                } else if let Some(BlockResidency::CappedStub { chunk_id }) =
                    stage.tracker().residency(b)
                {
                    capped_to_restore.push((b, chunk_id));
                }
            }
            if !capped_to_restore.is_empty() {
                let plan = crate::sched::dormant_recall::RecallPlan {
                    promotions: capped_to_restore.clone(),
                    demotions: Vec::new(),
                    stall_for_recall: true,
                    dormant_mass_share: 1.0,
                    hot_blocks: stage.tracker().hot_blocks() + capped_to_restore.len(),
                    capped_blocks: stage.tracker().capped_blocks() - capped_to_restore.len(),
                };
                stage.execute_plan_at(
                    ctx,
                    stream,
                    &full_planes,
                    self.full_cache_rows,
                    restore_rows,
                    &plan,
                    |b| b,
                    |b| b,
                    false,
                    true,
                )?;
                for &(b, _) in &capped_to_restore {
                    stage.tracker_mut().mark_hot(b);
                }
            }
            stream.synchronize()?;
            state.replace_attend_cache(slot, k_full, v_full, self.full_cache_rows)?;
        }
        Ok(())
    }

    pub(crate) fn reset(
        &self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        state: &mut State,
    ) -> Result<(), EngError> {
        let had_compact = self.compact.borrow_mut().take().is_some();
        if had_compact {
            let full_plane_bytes =
                plane_bytes(self.full_cache_rows, self.heads_kv, self.head_dim, true);
            let n_slots = self.stages.borrow().len();
            for slot in 0..n_slots {
                let k_full = ctx.allocate(full_plane_bytes)?;
                let v_full = ctx.allocate(full_plane_bytes)?;
                k_full.zero_at(stream, 0, full_plane_bytes)?;
                v_full.zero_at(stream, 0, full_plane_bytes)?;
                state.replace_attend_cache(slot, k_full, v_full, self.full_cache_rows)?;
            }
        }
        self.pending_running_reset.set(false);
        self.force_adaptive_next.set(true);
        self.invalidate_all_reuse();
        self.sparse.note_restore(0);
        *self.current_top_k.borrow_mut() = self.config.top_k;
        *self.epoch.borrow_mut() += 1;
        self.telemetry.borrow_mut().reset();
        for stage in self.stages.borrow_mut().iter_mut() {
            stage.reset()?;
        }
        Ok(())
    }

    pub(crate) fn reset_running(
        &self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        state: &mut State,
    ) -> Result<(), EngError> {
        let max_committed = self
            .stages
            .borrow()
            .iter()
            .map(|s| s.tracker().num_blocks() * self.config.block_tokens)
            .max()
            .unwrap_or(0);
        if self.is_compacted() {
            self.expand_state_to_full(ctx, stream, state, max_committed)?;
        } else {
            let n_slots = self.stages.borrow().len();
            for slot in 0..n_slots {
                let cache = state.cache(slot)?;
                self.ensure_hot_through(ctx, stream, slot, cache.k, cache.v, max_committed)?;
            }
        }
        *self.epoch.borrow_mut() += 1;
        // Preserve `sketch_prefix` until the caller either calls `put_back(&kept)` or starts a
        // new sequence at position 0.
        self.pending_running_reset.set(true);
        self.force_adaptive_next.set(true);
        self.invalidate_all_reuse();
        for stage in self.stages.borrow_mut().iter_mut() {
            stage.drain_pending()?;
            stage.clear_capping_for_running_reset();
        }
        Ok(())
    }

    pub(crate) fn put_back(
        &self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        state: &mut State,
        kept_rows: usize,
    ) -> Result<(), EngError> {
        if self.is_compacted() {
            self.expand_state_to_full(ctx, stream, state, kept_rows)?;
        } else {
            let n_slots = self.stages.borrow().len();
            for slot in 0..n_slots {
                let cache = state.cache(slot)?;
                self.ensure_hot_through(ctx, stream, slot, cache.k, cache.v, kept_rows)?;
            }
        }
        *self.epoch.borrow_mut() += 1;
        self.pending_running_reset.set(false);
        self.force_adaptive_next.set(true);
        self.invalidate_all_reuse();
        for stage in self.stages.borrow_mut().iter_mut() {
            stage.drain_pending()?;
            stage.rewind_to(kept_rows, true);
        }
        self.sparse.note_restore(kept_rows);
        self.demote_and_maybe_compact(ctx, stream, state, kept_rows)
    }

    #[cfg(test)]
    pub(crate) fn report(&self, state: &State) -> DormantStepReport {
        let stages = self.stages.borrow();
        let tel = self.telemetry.borrow();
        let compacted = self.is_compacted();
        let dense_plane =
            plane_bytes(self.full_cache_rows, self.heads_kv, self.head_dim, true) as u64;
        let dense_kv_bytes = (stages.len() as u64) * 2 * dense_plane;
        let hot_kv_bytes = if compacted {
            (0..stages.len())
                .filter_map(|slot| state.cache(slot).ok())
                .map(|c| (c.k.bytes() + c.v.bytes()) as u64)
                .sum()
        } else {
            let bt = self.config.block_tokens;
            let block_bytes = stages
                .first()
                .and_then(|s| s.layout().block_payload_bytes(bt).ok())
                .unwrap_or(0) as u64;
            stages
                .iter()
                .map(|s| (s.tracker().hot_blocks() as u64) * block_bytes)
                .sum()
        };
        let peak_park_bytes: u64 = stages.iter().map(DormantRecallStage::peak_park_bytes).sum();
        let nvme_write_bytes: u64 = stages
            .iter()
            .map(DormantRecallStage::nvme_write_bytes)
            .sum();
        let nvme_read_bytes: u64 = stages.iter().map(DormantRecallStage::nvme_read_bytes).sum();
        let total_visits = tel.fault_visits + tel.zero_fault_visits;
        let fault_rate = if total_visits > 0 {
            (tel.fault_visits as f64) / (total_visits as f64)
        } else {
            0.0
        };
        let chosen_topk_mean = if tel.chosen_topk_samples > 0 {
            (tel.chosen_topk_sum as f64) / (tel.chosen_topk_samples as f64)
        } else {
            0.0
        };
        let mut sorted = tel.recall_us.clone();
        sorted.sort_by(f64::total_cmp);
        let recall_us_mean = if sorted.is_empty() {
            0.0
        } else {
            sorted.iter().sum::<f64>() / (sorted.len() as f64)
        };
        DormantStepReport {
            mode: self.config.mode.as_str(),
            compacted,
            hot_kv_bytes,
            dense_kv_bytes,
            sparse_plane_bytes: self.sparse.admitted_bytes,
            peak_park_bytes,
            nvme_write_bytes,
            nvme_read_bytes,
            blocks_demoted: tel.blocks_demoted,
            blocks_promoted: tel.blocks_promoted,
            fault_visits: tel.fault_visits,
            zero_fault_visits: tel.zero_fault_visits,
            fault_rate,
            chosen_topk_mean,
            recall_us_p50: percentile(&sorted, 0.50),
            recall_us_p95: percentile(&sorted, 0.95),
            recall_us_p99: percentile(&sorted, 0.99),
            recall_us_mean,
            fallbacks: self.sparse.fallbacks(),
        }
    }
}

fn recency_masses(num_blocks: usize) -> Vec<f32> {
    if num_blocks == 0 {
        return Vec::new();
    }
    let preamble = (num_blocks / 8).min(16);
    let mut raw: Vec<f64> = (0..num_blocks)
        .map(|b| {
            if b < preamble {
                (num_blocks + preamble - b) as f64
            } else {
                (b + 1) as f64
            }
        })
        .collect();
    let sum: f64 = raw.iter().sum::<f64>().max(1.0);
    for v in &mut raw {
        *v /= sum;
    }
    raw.into_iter().map(|v| v as f32).collect()
}

#[allow(clippy::too_many_arguments)]
fn copy_block_d2d(
    ctx: &CudaContext,
    stream: &DeviceStream,
    src_planes: &[(&DeviceBuffer, usize); 4],
    src_cap: usize,
    src_block: usize,
    dst_planes: &[(&DeviceBuffer, usize); 4],
    dst_cap: usize,
    dst_block: usize,
    valid_tokens: usize,
    block_tokens: usize,
    heads_kv: usize,
    head_dim: usize,
) -> Result<(), EngError> {
    if valid_tokens == 0 {
        return Ok(());
    }
    let scale_cell = (head_dim / 32) * 2;
    let cell_sizes = [head_dim, scale_cell, head_dim, scale_cell];
    for (p, &cell_bytes) in cell_sizes.iter().enumerate() {
        let (src_buf, src_base) = src_planes[p];
        let (dst_buf, dst_base) = dst_planes[p];
        let len = valid_tokens * cell_bytes;
        for h in 0..heads_kv {
            let src_off = src_base + (h * src_cap + src_block * block_tokens) * cell_bytes;
            let dst_off = dst_base + (h * dst_cap + dst_block * block_tokens) * cell_bytes;
            ctx.copy_device(
                stream,
                src_buf.range(src_off, len)?,
                dst_buf.range(dst_off, len)?,
            )?;
        }
    }
    Ok(())
}

/// Shared step state sizing descriptor for VRAM planning.
pub(crate) struct StepPlanSpec {
    pub(crate) family: &'static str,
    pub(crate) delta_slots: usize,
    pub(crate) ring_floats: usize,
    pub(crate) record_floats: usize,
    pub(crate) attend_slots: usize,
    pub(crate) heads_q: usize,
    pub(crate) heads_kv: usize,
    pub(crate) head_dim: usize,
    pub(crate) q8_default_on: bool,
}

pub(crate) fn step_bytes_per_position(spec: &StepPlanSpec) -> Result<u64, EngError> {
    let q8 = attend::step_q8_kv_enabled_with_default(
        spec.heads_q,
        spec.heads_kv,
        spec.head_dim,
        spec.q8_default_on,
    );
    let dormant = DormantExecConfig::from_env()?;
    if dormant.is_some() && !q8 {
        return Err(EngError::BadRequest(
            "FIFI_KV_DORMANT_RECALL=1 requires FIFI_STEP_KV_FORMAT=q8 and group=8, head_dim=256"
                .into(),
        ));
    }
    let sparse_per_pos = dormant.as_ref().map_or(0, |c| {
        StepDormantExecutor::per_position_bytes(spec.attend_slots, spec.heads_kv, c.rank)
    });
    let counted = |rows: usize| -> Result<u64, EngError> {
        let count = Count::default();
        State::new(
            &count,
            Slots {
                delta: spec.delta_slots,
                ring: spec.ring_floats,
                record: spec.record_floats,
                attend: spec.attend_slots,
                plane: plane_bytes(rows, spec.heads_kv, spec.head_dim, q8),
                rows,
            },
        )?;
        Ok(count.total() + (rows as u64) * sparse_per_pos)
    };
    Ok(counted(2)? - counted(1)?)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn plan_step_rows<P>(
    ctx: &CudaContext,
    spec: &StepPlanSpec,
    trained: usize,
    requested: Option<usize>,
    keep_free: u64,
    floor: usize,
    probe_open: impl FnOnce(bool) -> Result<P, EngError>,
) -> Result<(usize, bool, Option<DormantExecConfig>), EngError> {
    plan_context(
        spec.family,
        ContextBudget {
            free: u64::MAX,
            fixed: 0,
            per_position: 0,
            trained,
            requested,
            floor,
            align: 1,
        },
    )?;
    let per_position = step_bytes_per_position(spec)?;
    let q8 = attend::step_q8_kv_enabled_with_default(
        spec.heads_q,
        spec.heads_kv,
        spec.head_dim,
        spec.q8_default_on,
    );
    let dormant = DormantExecConfig::from_env()?;
    let dormant_fixed = dormant.as_ref().map_or(0, |c| {
        StepDormantExecutor::fixed_bytes(spec.heads_kv, spec.head_dim, c)
    });
    let probe = probe_open(q8)?;
    let free = u64::try_from(ctx.memory_info()?.free).unwrap_or(u64::MAX);
    drop(probe);
    let rows = plan_context(
        spec.family,
        ContextBudget {
            free,
            fixed: keep_free.saturating_add(dormant_fixed),
            per_position,
            trained,
            requested,
            floor,
            align: 1,
        },
    )?;
    Ok((rows, q8, dormant))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn open_step_state_and_dormant(
    ctx: &CudaContext,
    spec: &StepPlanSpec,
    delta_key_dim: usize,
    delta_value_dim: usize,
    conv_kernel: usize,
    hidden: usize,
    feed_forward: usize,
    row_splits: usize,
    cache_rows: usize,
    q8_kv: bool,
    dormant_cfg: Option<DormantExecConfig>,
) -> Result<(State, Option<StepDormantExecutor>), EngError> {
    attend::check_loop_geometry(
        spec.heads_q,
        spec.heads_kv,
        spec.head_dim,
        delta_key_dim,
        delta_value_dim,
        conv_kernel,
        hidden,
        feed_forward,
        row_splits,
    )?;
    let cache_bytes = plane_bytes(cache_rows, spec.heads_kv, spec.head_dim, q8_kv);
    let state = State::new(
        &Zeroed(OnDevice(ctx)),
        Slots {
            delta: spec.delta_slots,
            ring: spec.ring_floats,
            record: spec.record_floats,
            attend: spec.attend_slots,
            plane: cache_bytes,
            rows: cache_rows,
        },
    )?;
    let Some(cfg) = dormant_cfg else {
        return Ok((state, None));
    };
    if !q8_kv || !attend::q8_kv_geometry_ok(spec.heads_q, spec.heads_kv, spec.head_dim) {
        return Err(EngError::BadRequest(
            "FIFI_KV_DORMANT_RECALL=1 requires q8 KV format and group=8, head_dim=256".into(),
        ));
    }
    let exec = StepDormantExecutor::new(
        ctx,
        spec.attend_slots,
        spec.heads_q,
        spec.heads_kv,
        spec.head_dim,
        cache_rows,
        cfg,
    )?;
    Ok((state, Some(exec)))
}

pub(crate) fn step_native_head_row(
    io: &StepIo<'_, Cuda>,
    output_norm: &DeviceBuffer,
    eps: f32,
    head_weight: &crate::kernels::cuda::NativeWeight,
    core: &Core,
    row: usize,
    hidden: usize,
) -> Result<(), EngError> {
    let head = super::head::Head {
        norm: Some(StepIo::whole(output_norm)?),
        eps,
        weight: super::head::HeadWeight::Native(head_weight),
        softcap: None,
        normed: core.normed_rows(),
        logits: &core.logits,
    };
    let last = floats(&core.resid[core.cur.get()], row * hidden, hidden)?;
    head.logits(io, last)
}

pub(crate) fn open_step_moe(
    ctx: &CudaContext,
    experts: Option<(usize, usize)>,
    hidden: usize,
    inner: usize,
    rows: usize,
) -> Result<Option<(super::moe::Dims, super::moe::Scratch)>, EngError> {
    let Some((experts, used)) = experts else {
        return Ok(None);
    };
    let dims = super::moe::Dims {
        hidden,
        inner,
        experts,
        used,
        gated_shared: true,
    };
    let scratch = super::moe::Scratch::new(&Zeroed(OnDevice(ctx)), dims, rows)?;
    Ok(Some((dims, scratch)))
}

pub(crate) fn floats(
    buffer: &DeviceBuffer,
    at: usize,
    len: usize,
) -> Result<DeviceRange<'_>, EngError> {
    buffer.range(at * 4, len * 4)
}

pub(crate) fn bytes_range(buffer: &DeviceBuffer, len: usize) -> Result<DeviceRange<'_>, EngError> {
    buffer.range(0, len)
}

pub(crate) fn le_f32(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn open_step_core_and_acts(
    ctx: &CudaContext,
    rows: usize,
    hidden: usize,
    feed_forward: usize,
    proj: usize,
    conv: usize,
    value_width: usize,
    q_width: usize,
    vocab: usize,
    nsm: usize,
) -> Result<(Core, DeviceBuffer, DeviceBuffer), EngError> {
    let a = OnDevice(ctx);
    let core = Core::new(
        &Zeroed(OnDevice(ctx)),
        Widths {
            rows,
            hidden,
            streams: 1,
            proj,
            conv,
            read: value_width,
            product: feed_forward.max(hidden).max(value_width).max(q_width),
            vocab,
            fixup: gemm_q_fixup_bytes_for_sm(nsm)?,
        },
    )?;
    let q8a = a.zeroed(gemm_q_act_bytes(q_width, rows)?)?;
    let q8f = a.zeroed(gemm_q_act_bytes(feed_forward, rows)?)?;
    Ok((core, q8a, q8f))
}
