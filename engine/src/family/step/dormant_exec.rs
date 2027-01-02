//! Shared dormant-recall executor for resident step loops (`native-cuda`).
//!
//! Coordinates [`SparseExec`] sketch/score/top-K/decode kernels, [`DormantRecallStage`]
//! 3-tier VRAM/RAM/local-NVMe block movement, compact physical hot-slot KV pools, and
//! Arm C (`sparse`) vs Arm D (`exact`) execution modes.

use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::path::PathBuf;
use std::rc::Rc;
#[cfg(unix)]
use std::sync::Arc;
use std::time::Instant;

use sha2::{Digest, Sha256};

use super::attend::{self, Cache, Dims, Q8Attend, plane_bytes, plane_scales_offset};
use super::chunk_identity::{
    BlockChainEntry, CausalChunkNamespace, CausalNamespaceSpec, RollingPrefixChain,
    RopeAndLayoutSpec, SequenceAtom, advance_recurrent_basis, gdn_zero_basis,
    gguf_model_and_tokenizer_digests, raw_embed_digest,
};
use super::dormant_stage::{
    AdaptiveTopkPolicy, BlockPlaneLayout, ChunkId, DormantRecallStage, HoneycombStorageConfig,
};
#[cfg(unix)]
use super::kv_prefetch::{
    LayerAheadPrefetcher, NvmeSpillPrefetchBackend, PrefetchProducerMode, PrefetchRingConfig,
    PrefetchScratch, parse_layer_ahead_prefetch_env,
};
use super::layout::{AttentionSpec, KV_INT8_G32, QsaIndexerSpec, RecurrentKind, StepStateLayout};
use super::peer_tier::{PeerTierConfig, SharedPeerPool};
use super::progressive_kv::{
    PhaseResidencySpec, StepProgressiveKvCoordinator, StepProgressiveKvEnv,
};
use super::recipe::{Layer, Mixer, Scoring};
use super::rows::{Cuda, StepIo};
use super::scratch::{Core, Count, OnDevice, Zeroed};
use super::sparse_exec::{SparseConfig, SparseExec, SparseGeometry};
use super::state::State;
use crate::EngError;
use crate::family::engine_announce::{ContextBudget, plan_context};
#[cfg(unix)]
use crate::family::kv_disk::SharedDiskBudget;
use crate::family::kv_format::{KvFormat, KvRowShape, KvTransformMeta};
use crate::kernels::cuda::PinnedPingPong;
#[cfg(test)]
use crate::kernels::cuda::TimingEvent;
use crate::kernels::cuda::prefill::attn_prefill::{
    AttnKvStorage, AttnPrefillCall, AttnPrefillSegment, AttnPrefillShape, CPF_ATTN_MIN_KEYS,
    CPF_ATTN_PART_CAP, CPF_ATTN_Q_TILE, CpfAttnGeometry, CpfAttnPlan, CpfAttnSplit,
    cpf_attn_launch_plan, cpf_attn_part_bytes, kv8_plane_view,
};
use crate::kernels::cuda::prefill::attn_prep_chunk::{
    AttnPrepChunkCall, AttnPrepChunkShape, PrepChunkMode,
};
use crate::kernels::cuda::resident::attn_decode::{AttnSpan, AttnSplit};
use crate::kernels::cuda::resident::attn_decode_q8::paged::{
    PagedQ8Input, PagedQ8Page, PagedQ8Range, PagedQ8Scratch,
};
use crate::kernels::cuda::resident::attn_decode_q8::{
    AttnDecodeQ8Call, AttnQ8Shape, PAGED_SPLITS, attn_q8_part_bytes_for, paged_range_active_splits,
};
use crate::kernels::cuda::resident::attn_prep::{
    AttnPrepRowsCall, AttnPrepShape, RopeParams, SlotMode,
};
use crate::kernels::cuda::resident::gpu_kv_pool::{GpuKvBlockPool, GpuKvSequenceHandle};
use crate::kernels::cuda::resident::kv8_append::{
    Kv8CodeScale, Kv8Data, Kv8Shape, MAX_CHUNK_ROWS as KV8_MAX_CHUNK_ROWS,
};
use crate::kernels::cuda::resident::kv8_block_table::kv8_bt_valid_block_tokens;
use crate::kernels::cuda::resident::sparse_block_sketch::{
    BlockSketchAppendData, BlockSketchAppendFusedData, BlockSketchAppendShape,
    BlockSketchScoreShape,
};
use crate::kernels::cuda::resident::sparse_decode::{
    SPARSE_DECODE_MAX_SPLITS, SparseDecodeData, SparseDecodeShape, sparse_decode_part_bytes,
};
use crate::kernels::cuda::resident::sparse_score::{SparseScoreData, SparseScoreShape};
use crate::kernels::cuda::resident::sparse_sketch::{SparseSketchData, SparseSketchShape};
use crate::kernels::cuda::resident::sparse_topk::{
    SparseBlockMassData, SparseBlockMassShape, SparseTopkShape,
};
use crate::kernels::cuda::{
    CudaContext, DeviceBuffer, DeviceEvent, DeviceRange, DeviceStream, PinnedBuf,
};
use crate::kernels::kv8_cpu_attn::{Kv8ColdBlockRef, Kv8CpuAttnEngine};
use crate::sched::dormant_recall::{BlockResidency, DormantBlockConfig, DormantBlockTracker};
use crate::sched::paged_pool::NULL_BLOCK;
use crate::weights::GgufHeader;

const BLOCK_TOKENS_DEFAULT: usize = 128;
const BLOCK_TOKENS_MIN: usize = 16;
const BLOCK_TOKENS_MAX: usize = 256;
const SINK_BLOCKS_DEFAULT: usize = 2;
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
const BOUNDED_WAVE_Q_BATCH: usize = 1;
const BOUNDED_DEFAULT_PAGE_BLOCKS: usize = 32;
const BOUNDED_MAX_PAGE_BLOCKS: usize = 64;
const PREFILL_COLD_BLOCKS_DEFAULT: usize = 64;
const PREFILL_SPARSE_SAMPLES: usize = 8;
const NVME_ALIGN_BYTES: u64 = 4096;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct DefaultBlockCounts {
    hot_blocks: usize,
    sink_blocks: usize,
    recent_blocks: usize,
    prefill_cold_blocks: usize,
}

fn scale_blocks_for_block_tokens(default_blocks_at_128: usize, block_tokens: usize) -> usize {
    default_blocks_at_128
        .saturating_mul(BLOCK_TOKENS_DEFAULT)
        .div_ceil(block_tokens.max(1))
        .max(1)
}

fn scale_recent_blocks_for_block_tokens(block_tokens: usize) -> usize {
    RECENT_DEFAULT
        .div_ceil(block_tokens.max(1))
        .saturating_add(1)
}

fn resolve_default_block_counts(block_tokens: usize) -> DefaultBlockCounts {
    DefaultBlockCounts {
        hot_blocks: scale_blocks_for_block_tokens(HOT_BLOCKS_DEFAULT, block_tokens),
        sink_blocks: scale_blocks_for_block_tokens(SINK_BLOCKS_DEFAULT, block_tokens),
        recent_blocks: scale_recent_blocks_for_block_tokens(block_tokens),
        prefill_cold_blocks: scale_blocks_for_block_tokens(
            PREFILL_COLD_BLOCKS_DEFAULT,
            block_tokens,
        ),
    }
}

fn bad_request(detail: impl Into<String>) -> EngError {
    EngError::BadRequest(format!("dormant_exec: {}", detail.into()))
}

fn parse_bool_env(name: &str, default: bool) -> Result<bool, EngError> {
    let raw = crate::env_switch::read_env_opt(name, std::env::var(name)).map_err(bad_request)?;
    crate::env_switch::parse_bool_with_default(name, raw.as_deref(), default, false)
        .map_err(bad_request)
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

fn parse_block_tokens_value(raw: Option<&str>) -> Result<usize, EngError> {
    let Some(v) = raw else {
        return Ok(BLOCK_TOKENS_DEFAULT);
    };
    let parsed = v
        .parse::<usize>()
        .map_err(|e| bad_request(format!("invalid FIFI_KV_DORMANT_BLOCK_TOKENS={v:?}: {e}")))?;
    if parsed == 0 {
        return Ok(BLOCK_TOKENS_DEFAULT);
    }
    if !parsed.is_power_of_two() || !(BLOCK_TOKENS_MIN..=BLOCK_TOKENS_MAX).contains(&parsed) {
        return Err(bad_request(format!(
            "FIFI_KV_DORMANT_BLOCK_TOKENS ({parsed}) must be 0 or a power of two in {BLOCK_TOKENS_MIN}..={BLOCK_TOKENS_MAX}"
        )));
    }
    Ok(parsed)
}

fn parse_block_tokens_env() -> Result<usize, EngError> {
    match std::env::var("FIFI_KV_DORMANT_BLOCK_TOKENS") {
        Err(std::env::VarError::NotPresent) => parse_block_tokens_value(None),
        Err(e) => Err(bad_request(format!("FIFI_KV_DORMANT_BLOCK_TOKENS: {e}"))),
        Ok(v) => parse_block_tokens_value(Some(&v)),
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
    pub(crate) host_attn: bool,
    pub(crate) sparse_prefill: bool,
    pub(crate) block_sketch: bool,
    pub(crate) block_only: bool,
    /// Optional Quest sub-block token width (`0` defaults to `block_tokens`).
    pub(crate) block_sketch_sub_tokens: usize,
    pub(crate) prefill_cold_blocks: usize,
    pub(crate) park_budget_bytes: u64,
    pub(crate) nvme_dir: Option<PathBuf>,
    pub(crate) nvme_max_bytes: Option<u64>,
    pub(crate) peer: Option<PeerTierConfig>,
}

impl DormantExecConfig {
    /// Returns the consolidated session-pool-independent tier storage configuration.
    pub(crate) fn storage_config(&self) -> HoneycombStorageConfig {
        HoneycombStorageConfig {
            block_tokens: self.block_tokens,
            park_budget_bytes: self.park_budget_bytes,
            nvme_dir: self.nvme_dir.clone(),
            nvme_max_bytes: self.nvme_max_bytes,
            peer: self.peer,
        }
    }

    /// Reads configuration from process environment variables. Returns `Ok(None)` for an unset
    /// or `0` `FIFI_KV_DORMANT_RECALL`.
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
        let bt = parse_block_tokens_env()?;
        let defaults = resolve_default_block_counts(bt);
        let high_watermark_blocks =
            parse_usize_env("FIFI_KV_DORMANT_HOT_BLOCKS", defaults.hot_blocks)?;
        if high_watermark_blocks < 6 {
            return Err(bad_request(format!(
                "FIFI_KV_DORMANT_HOT_BLOCKS ({high_watermark_blocks}) must be >= 6"
            )));
        }
        let max_prot = (high_watermark_blocks * 3 / 4).saturating_sub(2).max(2);
        let sink_blocks = defaults.sink_blocks.min(max_prot / 2).max(1);
        let recent_blocks = defaults.recent_blocks.min(max_prot - sink_blocks).max(1);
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
        let host_attn = parse_bool_env("FIFI_KV_DORMANT_HOST_ATTN", false)?;
        let sparse_prefill = parse_bool_env("FIFI_KV_DORMANT_SPARSE_PREFILL", false)?;
        let block_sketch = parse_bool_env("FIFI_KV_DORMANT_BLOCK_SKETCH", false)?;
        let block_only = parse_bool_env("FIFI_KV_DORMANT_BLOCK_ONLY", false)?;
        let block_sketch_sub_tokens =
            parse_usize_env("FIFI_KV_DORMANT_BLOCK_SKETCH_SUB_TOKENS", 0)?;
        let prefill_cold_blocks = parse_usize_env(
            "FIFI_KV_DORMANT_PREFILL_COLD_BLOCKS",
            defaults.prefill_cold_blocks,
        )?;
        let storage = HoneycombStorageConfig::from_env(bt)?;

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
            host_attn,
            sparse_prefill,
            block_sketch,
            block_only,
            block_sketch_sub_tokens,
            prefill_cold_blocks,
            park_budget_bytes: storage.park_budget_bytes,
            nvme_dir: storage.nvme_dir,
            nvme_max_bytes: storage.nvme_max_bytes,
            peer: storage.peer,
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
        if self.prefill_cold_blocks == 0 {
            return Err(bad_request(
                "FIFI_KV_DORMANT_PREFILL_COLD_BLOCKS must be >= 1",
            ));
        }
        if self.sparse_prefill && self.mode != DormantMode::Sparse {
            return Err(bad_request(
                "FIFI_KV_DORMANT_SPARSE_PREFILL=1 requires FIFI_KV_DORMANT_MODE=sparse",
            ));
        }
        if self.block_sketch {
            if !self.sparse_prefill || self.mode != DormantMode::Sparse {
                return Err(bad_request(
                    "FIFI_KV_DORMANT_BLOCK_SKETCH=1 requires FIFI_KV_DORMANT_MODE=sparse and FIFI_KV_DORMANT_SPARSE_PREFILL=1",
                ));
            }
            if !self.rank.is_multiple_of(2) {
                return Err(bad_request(format!(
                    "FIFI_KV_DORMANT_BLOCK_SKETCH=1 requires even FIFI_KV_DORMANT_RANK (got {})",
                    self.rank
                )));
            }
        }
        if self.block_only && !self.block_sketch {
            return Err(bad_request(
                "FIFI_KV_DORMANT_BLOCK_ONLY=1 requires FIFI_KV_DORMANT_BLOCK_SKETCH=1",
            ));
        }
        if self.block_sketch_sub_tokens != 0 {
            if !self.block_sketch {
                return Err(bad_request(
                    "FIFI_KV_DORMANT_BLOCK_SKETCH_SUB_TOKENS requires FIFI_KV_DORMANT_BLOCK_SKETCH=1",
                ));
            }
            if self.block_sketch_sub_tokens > self.block_tokens
                || !self
                    .block_tokens
                    .is_multiple_of(self.block_sketch_sub_tokens)
            {
                return Err(bad_request(format!(
                    "FIFI_KV_DORMANT_BLOCK_SKETCH_SUB_TOKENS ({}) must evenly divide block_tokens ({})",
                    self.block_sketch_sub_tokens, self.block_tokens
                )));
            }
        }
        self.storage_config().validate()?;
        Ok(())
    }

    pub(crate) fn effective_block_sketch_sub_tokens(&self) -> usize {
        if self.block_sketch_sub_tokens == 0 {
            self.block_tokens
        } else {
            self.block_sketch_sub_tokens
        }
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
    pub(crate) nvme_direct_read_bytes: u64,
    pub(crate) nvme_page_cache_read_bytes: u64,
    pub(crate) nvme_read_requests: u64,
    pub(crate) nvme_read_io_ns: u64,
    pub(crate) nvme_read_verify_ns: u64,
    pub(crate) nvme_direct_io_active: bool,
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
    pub(crate) prefill_select_us: u64,
    pub(crate) prefill_waves_us: u64,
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
            "nvme_direct_read_bytes": self.nvme_direct_read_bytes,
            "nvme_page_cache_read_bytes": self.nvme_page_cache_read_bytes,
            "nvme_read_requests": self.nvme_read_requests,
            "nvme_read_io_ns": self.nvme_read_io_ns,
            "nvme_read_verify_ns": self.nvme_read_verify_ns,
            "nvme_direct_io_active": self.nvme_direct_io_active,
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
            "prefill_select_us": self.prefill_select_us,
            "prefill_waves_us": self.prefill_waves_us,
            "fallbacks": self.fallbacks,
        })
    }

    pub(crate) fn to_json_line(&self) -> String {
        self.to_json_value().to_string()
    }
}

const MAX_RECALL_SAMPLES: usize = 4096;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PrefillGpuSpanKind {
    Prep,
    Kv8,
    Sketch,
    LinearAttn,
    Select,
    WaveWait,
    WavePart,
    WaveMerge,
    WaveCombine,
}

#[cfg(test)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct PrefillGpuBreakdown {
    pub(crate) prep_us: f64,
    pub(crate) kv8_us: f64,
    pub(crate) sketch_us: f64,
    pub(crate) linear_attn_us: f64,
    pub(crate) select_gpu_us: f64,
    pub(crate) wave_wait_us: f64,
    pub(crate) wave_part_us: f64,
    pub(crate) wave_merge_us: f64,
    pub(crate) wave_combine_us: f64,
    pub(crate) kv8_launches: u64,
    pub(crate) wave_launches: u64,
    pub(crate) dropped_spans: u64,
}

#[cfg(test)]
impl PrefillGpuBreakdown {
    pub(crate) fn wave_total_gpu_us(&self) -> f64 {
        self.wave_wait_us + self.wave_part_us + self.wave_merge_us + self.wave_combine_us
    }

    pub(crate) fn total_gpu_us(&self) -> f64 {
        self.prep_us
            + self.kv8_us
            + self.sketch_us
            + self.linear_attn_us
            + self.select_gpu_us
            + self.wave_total_gpu_us()
    }
}

#[cfg(test)]
struct PrefillGpuSpan {
    kind: PrefillGpuSpanKind,
    start_idx: usize,
    end_idx: Option<usize>,
}

#[cfg(test)]
struct PrefillGpuMarks {
    events: Vec<TimingEvent>,
    spans: Vec<PrefillGpuSpan>,
    next_event: usize,
    kv8_launches: u64,
    wave_launches: u64,
    dropped_spans: u64,
}

#[cfg(test)]
impl PrefillGpuMarks {
    fn new(ctx: &CudaContext, max_spans: usize) -> Result<Self, EngError> {
        let cap = max_spans
            .checked_mul(2)
            .ok_or_else(|| bad_request("prefill GPU timing span capacity overflow"))?;
        let mut events = Vec::with_capacity(cap);
        for _ in 0..cap {
            events.push(ctx.event_timing()?);
        }
        Ok(Self {
            events,
            spans: Vec::with_capacity(max_spans),
            next_event: 0,
            kv8_launches: 0,
            wave_launches: 0,
            dropped_spans: 0,
        })
    }

    fn record_start(
        &mut self,
        stream: &DeviceStream,
        kind: PrefillGpuSpanKind,
    ) -> Result<Option<usize>, EngError> {
        if self.next_event + 2 > self.events.len() {
            self.dropped_spans = self.dropped_spans.saturating_add(1);
            return Ok(None);
        }
        let start_idx = self.next_event;
        self.next_event += 2;
        stream.record_timing(&self.events[start_idx])?;
        let span_idx = self.spans.len();
        self.spans.push(PrefillGpuSpan {
            kind,
            start_idx,
            end_idx: None,
        });
        Ok(Some(span_idx))
    }

    fn record_end(&mut self, stream: &DeviceStream, span: Option<usize>) -> Result<(), EngError> {
        let Some(idx) = span else {
            return Ok(());
        };
        let end_idx = self.spans[idx].start_idx + 1;
        stream.record_timing(&self.events[end_idx])?;
        self.spans[idx].end_idx = Some(end_idx);
        Ok(())
    }

    fn drain(&mut self, stream: &DeviceStream) -> Result<PrefillGpuBreakdown, EngError> {
        let mut out = PrefillGpuBreakdown {
            kv8_launches: self.kv8_launches,
            wave_launches: self.wave_launches,
            dropped_spans: self.dropped_spans,
            ..Default::default()
        };
        if !self.spans.is_empty() {
            stream.synchronize()?;
            for span in &self.spans {
                let Some(end_idx) = span.end_idx else {
                    continue;
                };
                let us =
                    f64::from(self.events[span.start_idx].elapsed_ms_since(&self.events[end_idx])?)
                        * 1_000.0;
                match span.kind {
                    PrefillGpuSpanKind::Prep => out.prep_us += us,
                    PrefillGpuSpanKind::Kv8 => out.kv8_us += us,
                    PrefillGpuSpanKind::Sketch => out.sketch_us += us,
                    PrefillGpuSpanKind::LinearAttn => out.linear_attn_us += us,
                    PrefillGpuSpanKind::Select => out.select_gpu_us += us,
                    PrefillGpuSpanKind::WaveWait => out.wave_wait_us += us,
                    PrefillGpuSpanKind::WavePart => out.wave_part_us += us,
                    PrefillGpuSpanKind::WaveMerge => out.wave_merge_us += us,
                    PrefillGpuSpanKind::WaveCombine => out.wave_combine_us += us,
                }
            }
        }
        self.spans.clear();
        self.next_event = 0;
        self.kv8_launches = 0;
        self.wave_launches = 0;
        self.dropped_spans = 0;
        Ok(out)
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
    recall_us: VecDeque<f64>,
    recall_us_total: f64,
    recall_us_samples: u64,
    prefill_select_ns: u64,
    prefill_waves_ns: u64,
    decode_steps: u64,
    cold_waves: u64,
    cold_waves_overlapped: u64,
    cold_wave_host_waits: u64,
    cold_wave_host_wait_ns: u64,
}

impl DormantTelemetry {
    fn reset(&mut self) {
        *self = Self::default();
    }

    fn record_prefill_select(&mut self, ns: u64) {
        self.prefill_select_ns = self.prefill_select_ns.saturating_add(ns);
    }

    fn record_prefill_waves(&mut self, ns: u64) {
        self.prefill_waves_ns = self.prefill_waves_ns.saturating_add(ns);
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
        self.recall_us_total += recall_us;
        self.recall_us_samples += 1;
        if self.recall_us.len() >= MAX_RECALL_SAMPLES {
            self.recall_us.pop_front();
        }
        self.recall_us.push_back(recall_us);
    }

    /// Records one cold wave staged by the tiered decode path.
    /// `overlapped` is true for a pack that started during GPU compute.
    /// `host_waits` counts the host-blocking waits on the slot's transfer.
    /// `host_wait_ns` is their total time in nanoseconds.
    fn record_cold_wave(&mut self, overlapped: bool, host_waits: u64, host_wait_ns: u64) {
        self.cold_waves += 1;
        if overlapped {
            self.cold_waves_overlapped += 1;
        }
        self.cold_wave_host_waits = self.cold_wave_host_waits.saturating_add(host_waits);
        self.cold_wave_host_wait_ns = self.cold_wave_host_wait_ns.saturating_add(host_wait_ns);
    }
}

#[derive(Clone)]
struct CompactSlot {
    hot_cells: usize,
    scales_offset: usize,
    logical_to_phys: Vec<Option<usize>>,
    phys_to_logical: Vec<Option<usize>>,
    free_phys: Vec<usize>,
    /// Length of the longest contiguous prefix `0..k` mapped linearly (`phys == logical`).
    linear_hot_prefix_blocks: usize,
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
            linear_hot_prefix_blocks: 0,
        }
    }

    fn has_linear_prefix(&self, num_blocks: usize) -> bool {
        self.linear_hot_prefix_blocks >= num_blocks
    }

    fn advance_linear_prefix(&mut self) {
        while self.linear_hot_prefix_blocks < self.phys_to_logical.len()
            && self
                .logical_to_phys
                .get(self.linear_hot_prefix_blocks)
                .copied()
                == Some(Some(self.linear_hot_prefix_blocks))
        {
            self.linear_hot_prefix_blocks += 1;
        }
    }

    fn alloc_phys(&mut self, logical_block: usize) -> Option<usize> {
        if let Some(p) = self.logical_to_phys.get(logical_block).copied().flatten() {
            return Some(p);
        }
        let phys = self.free_phys.pop()?;
        self.logical_to_phys[logical_block] = Some(phys);
        self.phys_to_logical[phys] = Some(logical_block);
        if phys == logical_block && logical_block == self.linear_hot_prefix_blocks {
            self.advance_linear_prefix();
        }
        Some(phys)
    }

    fn free_logical(&mut self, logical_block: usize) -> Option<usize> {
        let phys = self.logical_to_phys.get_mut(logical_block)?.take()?;
        self.phys_to_logical[phys] = None;
        self.free_phys.push(phys);
        if logical_block < self.linear_hot_prefix_blocks {
            self.linear_hot_prefix_blocks = logical_block;
        }
        Some(phys)
    }

    fn phys_of(&self, logical_block: usize) -> Option<usize> {
        self.logical_to_phys.get(logical_block).copied().flatten()
    }

    /// Returns `true` iff `logical_block` is already mapped linearly (`phys == logical_block`) or
    /// physical slot `logical_block` is currently free and available to claim linearly.
    fn can_claim_linear_phys(&self, logical_block: usize) -> bool {
        match self.logical_to_phys.get(logical_block).copied() {
            Some(Some(p)) => p == logical_block,
            Some(None) => self.phys_to_logical.get(logical_block) == Some(&None),
            None => false,
        }
    }

    /// Maps `logical_block -> logical_block`. Removes `logical_block` from `free_phys` regardless
    /// of any higher physical indices that `put_back` previously pushed onto the LIFO free list.
    fn claim_linear_phys(&mut self, logical_block: usize) -> bool {
        if !self.can_claim_linear_phys(logical_block) {
            return false;
        }
        if self.logical_to_phys[logical_block] == Some(logical_block) {
            return true;
        }
        let Some(pos) = self.free_phys.iter().rposition(|&p| p == logical_block) else {
            return false;
        };
        self.free_phys.swap_remove(pos);
        self.logical_to_phys[logical_block] = Some(logical_block);
        self.phys_to_logical[logical_block] = Some(logical_block);
        if logical_block == self.linear_hot_prefix_blocks {
            self.advance_linear_prefix();
        }
        true
    }
}

/// Inputs that size one session's parked compact table.
struct SessionTableSpec {
    capacity_rows: usize,
    block_tokens: usize,
    hot_pool_blocks: Option<usize>,
    heads_kv: usize,
    head_dim: usize,
    n_slots: usize,
}

/// One session's parked compact table, one slot per layer stage. The table is `None` for an
/// executor without a bounded hot pool. Every session's table carries the executor's capacity
/// blocks, because a part never exceeds the executor's capacity.
fn session_compact_tables(spec: &SessionTableSpec) -> Option<Vec<CompactSlot>> {
    let hot_pool_blocks = spec.hot_pool_blocks?;
    let full_blocks = spec.capacity_rows.div_ceil(spec.block_tokens.max(1));
    Some(
        (0..spec.n_slots)
            .map(|_| {
                CompactSlot::new(
                    full_blocks,
                    hot_pool_blocks,
                    spec.block_tokens,
                    spec.heads_kv,
                    spec.head_dim,
                )
            })
            .collect(),
    )
}

/// The compact mapping one session owns. It holds the session's slot tables, the reuse caches
/// that describe them, and the logical rows the tables carry. The executor holds the active
/// session's mapping. Every other session parks its own in [`ExecSessionState`].
struct SessionMapping {
    compact: Option<Vec<CompactSlot>>,
    reuse: Vec<SlotReuseCache>,
    logical_rows: usize,
}

impl SessionMapping {
    /// Installs `incoming` and returns the mapping it displaces, so the caller parks the outgoing
    /// session's table with the outgoing session.
    fn swap_with(&mut self, incoming: SessionMapping) -> SessionMapping {
        SessionMapping {
            compact: std::mem::replace(&mut self.compact, incoming.compact),
            reuse: std::mem::replace(&mut self.reuse, incoming.reuse),
            logical_rows: std::mem::replace(&mut self.logical_rows, incoming.logical_rows),
        }
    }
}

struct SlotScratch {
    phys_pos: DeviceBuffer,
    phys_indices: DeviceBuffer,
    phys_counts: DeviceBuffer,
}

/// Host-RAM cold-KV attention partial state (`FIFI_KV_DORMANT_HOST_ATTN=1`). Computes exact FP32
/// online-softmax partials over RAM-resident cold KV blocks directly in host DDR5. Transfers
/// only `q` D2H (`16 KiB`) and one partial slot H2D (`16.125 KiB`) instead of streaming cold KV
/// across PCIe.
struct HostColdAttnState {
    engine: Kv8CpuAttnEngine,
    q_pinned: PinnedBuf,
    q_host: Vec<f32>,
    q_ready_ev: DeviceEvent,
    q_done_ev: DeviceEvent,
    part_pinned: PinnedBuf,
    part_done_ev: DeviceEvent,
    #[cfg(test)]
    visits: u64,
}

impl HostColdAttnState {
    fn new(
        ctx: &CudaContext,
        heads_q: usize,
        heads_kv: usize,
        head_dim: usize,
    ) -> Result<Self, EngError> {
        let physical_cores = std::thread::available_parallelism()
            .map(|n| (n.get() / 2).max(1))
            .unwrap_or(4)
            .clamp(1, 16);
        let engine = Kv8CpuAttnEngine::new(physical_cores)?;
        let q_floats = heads_q
            .checked_mul(head_dim)
            .ok_or_else(|| bad_request("host cold attn q size overflow"))?;
        let q_bytes = q_floats
            .checked_mul(4)
            .ok_or_else(|| bad_request("host cold attn q byte overflow"))?;
        let gqa = heads_q / heads_kv.max(1);
        let part_bytes = heads_kv
            .checked_mul(gqa)
            .and_then(|v| v.checked_mul(head_dim + 2))
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| bad_request("host cold attn partial byte overflow"))?;
        Ok(Self {
            engine,
            q_pinned: ctx.pinned_buf(q_bytes.max(16))?,
            q_host: vec![0.0; q_floats],
            q_ready_ev: ctx.event()?,
            q_done_ev: ctx.host_sync_event()?,
            part_pinned: ctx.pinned_buf(part_bytes.max(16))?,
            part_done_ev: ctx.host_sync_event()?,
            #[cfg(test)]
            visits: 0,
        })
    }

    fn drain_pending(&mut self) -> Result<(), EngError> {
        if self.q_pinned.pending_stream().is_some() {
            self.q_pinned.wait(&self.q_done_ev)?;
        }
        if self.part_pinned.pending_stream().is_some() {
            self.part_pinned.wait(&self.part_done_ev)?;
        }
        Ok(())
    }
}

/// One prefill attention wave: either packed strictly-past full blocks (`key_origin = 0`)
/// or a contiguous logical range (`key_origin = start`, preserving exact causal masking).
#[derive(Clone, Copy)]
enum WaveSpec<'a> {
    PackedPast(&'a [usize]),
    Contiguous { start: usize, end: usize },
}

impl WaveSpec<'_> {
    fn segment(self, block_tokens: usize) -> (usize, usize) {
        match self {
            Self::PackedPast(blks) => (0, blks.len() * block_tokens),
            Self::Contiguous { start, end } => (start, end - start),
        }
    }
}

struct BoundedHotExec {
    hot_pool_blocks: usize,
    hot_pool_rows: usize,
    page_cells: usize,
    stage_k: [DeviceBuffer; 2],
    stage_v: [DeviceBuffer; 2],
    stage_scales_offset: usize,
    stage_copy_stream: DeviceStream,
    stage_copy_done: [DeviceEvent; 2],
    stage_append_done: DeviceEvent,
    stage_compute_done: [DeviceEvent; 2],
    /// Recorded on the main stream at every session switch. The staging copy stream waits on it
    /// before any later staging, so the incoming session's staging is ordered behind the outgoing
    /// session's main-stream work.
    session_switch_done: DeviceEvent,
    stage_in_use: Cell<[bool; 2]>,
    /// Test-only: how many session-switch fences the staging copy stream waited on. The wait is
    /// a cross-stream ordering, so no host-visible state reports it without this counter.
    #[cfg(test)]
    switch_fence_waits: Cell<u64>,
    cold_ping_pong: RefCell<PinnedPingPong>,
    host_attn: Option<RefCell<HostColdAttnState>>,
    paged_scratches: RefCell<Vec<PagedQ8Scratch>>,
    phys_pos_buf: DeviceBuffer,
}

struct SlotReuseCache {
    valid: bool,
    cached_cand_hi: usize,
    gpu_written_up_to: usize,
    steps_since_select: usize,
    mid_phys: Vec<Vec<u32>>,
}

/// Shared dormant-step context bundle borrowed from a [`StepModelHost`].
pub(crate) type DormantParts<'a> = (
    &'a CudaContext,
    &'a DeviceStream,
    &'a mut State,
    &'a StepDormantExecutor,
);

struct ExecSessionState {
    prefix_chain: RollingPrefixChain,
    initial_recurrent_basis: [u8; 32],
    explicit_token_range: (usize, usize),
    pending_running_reset: bool,
    /// This session's compact mapping while another session is active.
    compact: Option<Vec<CompactSlot>>,
    reuse: Vec<SlotReuseCache>,
    logical_rows: usize,
}

/// RAII ownership handle tying one [`crate::family::step::loop_step::step::sessions::LoopPart`]
/// sequence to its per-session dormant tracker and prefix chain. Thus dropping a part (cancel,
/// trim, eviction, or shutdown) always releases unshared cold-tier blocks.
pub(crate) struct DormantSessionGuard {
    exec: Rc<StepDormantExecutor>,
    session_id: u64,
}

impl DormantSessionGuard {
    pub(crate) fn session_id(&self) -> u64 {
        self.session_id
    }
}

impl Drop for DormantSessionGuard {
    fn drop(&mut self) {
        // A drop cannot report, so the release still runs and its drain error is discarded here;
        // the release path itself returns it for the callers that can surface it.
        let _ = self.exec.release_session(self.session_id);
    }
}

#[cfg(unix)]
struct DormantPrefetchRuntime {
    prefetcher: LayerAheadPrefetcher<NvmeSpillPrefetchBackend>,
    backend: NvmeSpillPrefetchBackend,
    scratch: PrefetchScratch,
}

#[cfg(unix)]
fn init_dormant_prefetch(
    layers: usize,
    capacity: usize,
    block_tokens: usize,
) -> Result<Option<RefCell<DormantPrefetchRuntime>>, EngError> {
    if !parse_layer_ahead_prefetch_env()? {
        return Ok(None);
    }
    let max_blocks_per_layer = capacity.div_ceil(block_tokens.max(1)).max(1);
    let cfg = PrefetchRingConfig {
        ring_slots: 2,
        max_blocks_per_layer,
        producer: PrefetchProducerMode::PredictiveLeadOne,
    };
    let prefetcher = LayerAheadPrefetcher::new(cfg)?;
    let backend = NvmeSpillPrefetchBackend::new(layers)?;
    let scratch = PrefetchScratch::with_capacity(max_blocks_per_layer);
    Ok(Some(RefCell::new(DormantPrefetchRuntime {
        prefetcher,
        backend,
        scratch,
    })))
}

/// Shared dormant recall executor wired into [`LoopStep`].
pub(crate) struct StepDormantExecutor {
    config: DormantExecConfig,
    sparse: Option<SparseExec>,
    bounded: Option<BoundedHotExec>,
    cow_backed: bool,
    /// Session parts the physical plan that built this executor funded. The pooled decode gate
    /// reads it and refuses more than one session for a single-session plan.
    planned_sessions: usize,
    // Declare `prefetch` before `stages` so the worker joins and releases cloned fds before slab drop.
    #[cfg(unix)]
    prefetch: Option<RefCell<DormantPrefetchRuntime>>,
    stages: RefCell<Vec<DormantRecallStage>>,
    compact: RefCell<Option<Vec<CompactSlot>>>,
    slot_scratch: Vec<SlotScratch>,
    reuse: RefCell<Vec<SlotReuseCache>>,
    /// Logical rows the active session's compact table was sized for.
    logical_rows: RefCell<usize>,
    host_scores_raw: RefCell<Vec<u8>>,
    host_indices: RefCell<Vec<u32>>,
    host_counts: RefCell<Vec<u32>>,
    phys_indices_host: RefCell<Vec<u32>>,
    phys_upload_bytes: RefCell<Vec<u8>>,
    current_top_k: RefCell<usize>,
    active_session_id: Cell<u64>,
    next_session_id: Cell<u64>,
    exec_sessions: RefCell<HashMap<u64, ExecSessionState>>,
    prefix_chain: RefCell<RollingPrefixChain>,
    initial_recurrent_basis: RefCell<[u8; 32]>,
    delta_slots: usize,
    _peer_pool: Option<Rc<SharedPeerPool>>,
    #[cfg(unix)]
    shared_disk_budget: RefCell<Option<Arc<SharedDiskBudget>>>,
    resource_ledger: RefCell<Option<Arc<crate::family::mem::resource_ledger::ResourceLedger>>>,
    standalone_nvme_source_id: std::sync::atomic::AtomicU64,
    explicit_token_range: Cell<(usize, usize)>,
    pending_running_reset: Cell<bool>,
    force_adaptive_next: Cell<bool>,
    /// First fault a settle recorded. It is never cleared: a switch that abandoned its settle
    /// must not be followed by a step.
    fatal: RefCell<Option<EngError>>,
    #[cfg(test)]
    fail_next_drain: Cell<bool>,
    #[cfg(test)]
    fail_next_drain_reason: Cell<&'static str>,
    #[cfg(test)]
    last_sparse_prefill_selected: RefCell<Vec<usize>>,
    #[cfg(test)]
    prefill_timing_armed: Cell<bool>,
    #[cfg(test)]
    prefill_gpu_marks: RefCell<Option<PrefillGpuMarks>>,
    telemetry: RefCell<DormantTelemetry>,
    expand_hot_blocks: usize,
    select_every: usize,
    heads_kv: usize,
    head_dim: usize,
    full_cache_rows: usize,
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

fn dispatch_sparse_decode(
    ctx: &CudaContext,
    stream: &DeviceStream,
    part: &DeviceBuffer,
    shape: SparseDecodeShape,
    data: SparseDecodeData<'_>,
    score_ordered: bool,
) -> Result<(), EngError> {
    let per_split = sparse_decode_part_bytes(shape.n_head, shape.head_dim, 1)?;
    let max_splits_buf = part
        .bytes()
        .checked_div(per_split)
        .unwrap_or(1)
        .min(SPARSE_DECODE_MAX_SPLITS);
    let n_tiles = shape.row.div_ceil(64);
    let splits = (n_tiles / 2).clamp(1, max_splits_buf.max(1));
    if splits > 1 {
        let part_bytes = sparse_decode_part_bytes(shape.n_head, shape.head_dim, splits)?;
        ctx.sparse_decode_split_dispatch(
            stream,
            shape,
            splits,
            part.range(0, part_bytes)?,
            data,
            score_ordered,
        )
    } else {
        ctx.sparse_decode_dispatch(stream, shape, data, score_ordered)
    }
}

fn percentile(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() as f64 - 1.0) * q).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn rank_sparse_candidates(
    num_blocks: usize,
    visible_keys: usize,
    cfg: &DormantExecConfig,
    per_block_mass: &[f32],
    block_counts: &[u32],
) -> Vec<usize> {
    let mut ranked: Vec<usize> = (0..num_blocks)
        .filter(|&b| {
            !is_block_protected(b, visible_keys, cfg)
                && (per_block_mass[b] > 0.0 || block_counts.get(b).copied().unwrap_or(0) > 0)
        })
        .collect();
    ranked.sort_by(|&a, &b| {
        per_block_mass[b]
            .total_cmp(&per_block_mass[a])
            .then_with(|| {
                block_counts
                    .get(b)
                    .copied()
                    .unwrap_or(0)
                    .cmp(&block_counts.get(a).copied().unwrap_or(0))
            })
            .then_with(|| a.cmp(&b))
    });
    ranked
}

/// Pools Quest sub-block softmax masses into one logical KV block. Takes the per-KV-head max across
/// sub-blocks and sums across `hkv` heads. The max prevents filler sub-blocks from diluting
/// single-token needles.
fn pool_block_sketch_max(
    raw: &[u8],
    hkv: usize,
    stride_sub_blocks: usize,
    sub_per_blk: usize,
    total_sub_blocks: usize,
    block_idx: usize,
    tag: &str,
) -> Result<f64, EngError> {
    let sb_lo = block_idx * sub_per_blk;
    let sb_hi = (sb_lo + sub_per_blk).min(total_sub_blocks);
    let mut sum = 0.0_f64;
    for kvh in 0..hkv {
        let mut head_max = 0.0_f64;
        for sb in sb_lo..sb_hi {
            let off = (kvh * stride_sub_blocks + sb) * 4;
            let v = f32::from_le_bytes(raw[off..off + 4].try_into().expect("4-byte f32 slice"));
            if !v.is_finite() || v < 0.0 {
                return Err(bad_request(format!(
                    "{tag} received invalid block score {v} at head={kvh} sub_block={sb}"
                )));
            }
            head_max = head_max.max(f64::from(v));
        }
        sum += head_max;
    }
    Ok(sum)
}

/// Builds identical physical-cell index rows for all `hkv` heads in `block_only` mode:
/// ranked hot candidate blocks clipped to `[sink, cand_hi)` up to `cand_tokens_budget`, then
/// mandatory sink `[0, sink)`, recording `mid_len`, then mandatory recent `[cand_hi, visible_keys)`.
#[allow(clippy::too_many_arguments)]
fn fill_block_only_phys_rows(
    phys_indices_host: &mut [u32],
    hkv: usize,
    exp_row_stride: usize,
    expand_blocks: &[usize],
    sink: usize,
    cand_hi: usize,
    visible_keys: usize,
    bt: usize,
    cand_tokens_budget: usize,
    mut map_cell: impl FnMut(usize) -> Option<u32>,
) -> (usize, u32) {
    if hkv == 0 || exp_row_stride == 0 {
        return (0, 0);
    }
    let mut out_len = 0_usize;
    let mut cand_used = 0_usize;
    for &eb in expand_blocks {
        let t_lo = (eb * bt).max(sink);
        let t_hi = ((eb + 1) * bt).min(cand_hi);
        let span = t_hi.saturating_sub(t_lo);
        if span == 0 || cand_used + span > cand_tokens_budget {
            continue;
        }
        let before = out_len;
        for t in t_lo..t_hi {
            if let Some(phys) = map_cell(t) {
                phys_indices_host[out_len] = phys;
                out_len += 1;
            }
        }
        cand_used += out_len - before;
    }
    let sink_end = sink.min(cand_hi);
    for t in 0..sink_end {
        if let Some(phys) = map_cell(t) {
            phys_indices_host[out_len] = phys;
            out_len += 1;
        }
    }
    let mid_len = out_len;
    for t in cand_hi..visible_keys {
        if let Some(phys) = map_cell(t) {
            phys_indices_host[out_len] = phys;
            out_len += 1;
        }
    }
    if out_len > 0 {
        for kvh in 1..hkv {
            let dst = kvh * exp_row_stride;
            phys_indices_host.copy_within(0..out_len, dst);
        }
    }
    (mid_len, out_len as u32)
}

#[allow(clippy::too_many_arguments)]
fn normalize_block_sums_to_mass(
    raw: &[u8],
    hkv: usize,
    stride_blocks: usize,
    num_blocks: usize,
    bt: usize,
    sink: usize,
    visible_keys: usize,
    recent: usize,
) -> Vec<f32> {
    if num_blocks == 0 || hkv == 0 {
        return Vec::new();
    }
    let cand_len = visible_keys.saturating_sub(sink + recent);
    let cand_end = visible_keys.saturating_sub(recent);
    let head_bytes = num_blocks * 4;
    let mut per_block_f64 = vec![0.0_f64; num_blocks];
    for kvh in 0..hkv {
        let head_off = kvh * stride_blocks * 4;
        let head_slice = &raw[head_off..head_off + head_bytes];
        let mut head_sum = 0.0_f64;
        for bytes in head_slice.as_chunks::<4>().0 {
            let s = f32::from_le_bytes(*bytes);
            if s.is_finite() && s > 0.0 {
                head_sum += f64::from(s);
            }
        }
        if head_sum > 0.0 {
            let inv_head = 1.0 / (head_sum * (hkv as f64));
            for (b, bytes) in head_slice.as_chunks::<4>().0.iter().enumerate() {
                let s = f32::from_le_bytes(*bytes);
                if s.is_finite() && s > 0.0 {
                    per_block_f64[b] += f64::from(s) * inv_head;
                }
            }
        } else {
            let inv_head = 1.0 / ((cand_len.max(1) * hkv) as f64);
            for (b, slot) in per_block_f64.iter_mut().enumerate() {
                let lo = (b * bt).max(sink);
                let hi = ((b + 1) * bt).min(cand_end);
                let overlap = hi.saturating_sub(lo);
                if overlap > 0 {
                    *slot += (overlap as f64) * inv_head;
                }
            }
        }
    }
    per_block_f64.into_iter().map(|m| m as f32).collect()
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

#[derive(Clone, Copy)]
enum WaveStagingSource<'a> {
    Bounded {
        cache: Cache<'a, Cuda>,
    },
    Cow {
        cache_slot: usize,
        pool: &'a GpuKvBlockPool,
        handle: &'a GpuKvSequenceHandle,
    },
}

impl WaveStagingSource<'_> {
    fn stage_slot(self) -> usize {
        match self {
            Self::Bounded { cache } => cache.slot,
            Self::Cow { cache_slot, .. } => cache_slot,
        }
    }
}

/// Selects the lowest-utility eviction victim in a single pass with zero heap allocation. Uses
/// three precedence tiers: (0) non-protected blocks, (1) protected non-sink blocks, and (2) any
/// non-`in_protected` block.
fn select_eviction_victim(
    phys_to_logical: &[Option<usize>],
    sink_blocks: usize,
    in_protected: impl Fn(usize) -> bool,
    is_block_protected: impl Fn(usize) -> bool,
    utility: impl Fn(usize) -> f32,
) -> Option<usize> {
    let mut best: Option<(u8, f32, usize)> = None;
    for b in phys_to_logical.iter().flatten().copied() {
        if in_protected(b) {
            continue;
        }
        let tier = if !is_block_protected(b) {
            0u8
        } else if b >= sink_blocks {
            1u8
        } else {
            2u8
        };
        if let Some((bt, _, _)) = best
            && tier > bt
        {
            continue;
        }
        let u = utility(b);
        let replace = match best {
            None => true,
            Some((bt, bu, bb)) => {
                tier < bt || (tier == bt && u.total_cmp(&bu).then_with(|| b.cmp(&bb)).is_lt())
            }
        };
        if replace {
            best = Some((tier, u, b));
        }
    }
    best.map(|(_, _, b)| b)
}

struct BoundedHotInit<'a> {
    ctx: &'a CudaContext,
    config: &'a DormantExecConfig,
    sparse: Option<&'a SparseExec>,
    stages: &'a [DormantRecallStage],
    layers: usize,
    heads_q: usize,
    heads_kv: usize,
    head_dim: usize,
    capacity: usize,
}

struct BoundedHotPoolSpec {
    hot_pool_blocks: usize,
    hot_pool_rows: usize,
    page_cells: usize,
    wave_q_batch: usize,
}

struct PrefillScoreSpec<'a> {
    dims: Dims,
    plane_idx: usize,
    q_sub: DeviceRange<'a>,
    q_row_bytes: usize,
    batch_len: usize,
    tail_blk: usize,
    past_end: usize,
    score_scale: f32,
    n_samples: usize,
    need_span_bytes: usize,
    status_word: DeviceRange<'a>,
    basis_range: DeviceRange<'a>,
    cold_candidates: &'a [usize],
}

struct CompactTailRecallParams<'a> {
    chain: &'a RollingPrefixChain,
    telemetry: &'a RefCell<DormantTelemetry>,
    bt: usize,
    full_blocks: usize,
    kept_rows: usize,
    slot: usize,
    chunk_id: ChunkId,
}

struct BoundedAppendParams<'a> {
    hot_cells: usize,
    hot_scales_offset: usize,
    n: usize,
    p0: usize,
    k_rows: DeviceRange<'a>,
    v_rows: DeviceRange<'a>,
    pos_word: DeviceRange<'a>,
    status_word: DeviceRange<'a>,
}

struct NonboundedAppendParams<'a> {
    compact_cells: Option<(usize, usize)>,
    n: usize,
    p0: usize,
    k_rows: DeviceRange<'a>,
    v_rows: DeviceRange<'a>,
    pos_word: DeviceRange<'a>,
    status_word: DeviceRange<'a>,
}

struct SparseSketchRow<'a> {
    slot: usize,
    n: usize,
    k_rows: DeviceRange<'a>,
    pos_word: DeviceRange<'a>,
    status_word: DeviceRange<'a>,
}

struct BoundedDispatchArgs<'a> {
    ld: usize,
    n: usize,
    p0: usize,
    has_gate: bool,
    query: DeviceRange<'a>,
    proj: DeviceRange<'a>,
    part: &'a DeviceBuffer,
    attended: DeviceRange<'a>,
    pos_word: DeviceRange<'a>,
    kv_len_word: DeviceRange<'a>,
    status_word: DeviceRange<'a>,
}

struct HotDenseArgs<'a> {
    ld: usize,
    n: usize,
    up_to: usize,
    has_gate: bool,
    query: DeviceRange<'a>,
    proj: DeviceRange<'a>,
    part: &'a DeviceBuffer,
    attended: DeviceRange<'a>,
    kv_len_word: DeviceRange<'a>,
}

struct SparseScoreResult {
    adaptive_step: bool,
    block_counts: Vec<u32>,
    total_picks: u64,
    per_block_mass: Vec<f32>,
}

struct BlockOnlyScoreReq<'a> {
    plane_idx: usize,
    visible_keys: usize,
    num_blocks: usize,
    score_scale: f32,
    query: DeviceRange<'a>,
}

struct TokenSketchScoreReq<'a> {
    plane_idx: usize,
    visible_keys: usize,
    num_blocks: usize,
    chosen_top_k: usize,
    row_stride: usize,
    score_scale: f32,
    query: DeviceRange<'a>,
    pos_word: DeviceRange<'a>,
    kv_len_word: DeviceRange<'a>,
    status_word: DeviceRange<'a>,
}

struct CompactEvictCtx<'a> {
    chain: &'a RollingPrefixChain,
    config: &'a DormantExecConfig,
    slot: usize,
    visible_keys: usize,
    selected_set: &'a BTreeSet<usize>,
}

struct SparsePlanExecReq<'a> {
    chain: &'a RollingPrefixChain,
    visible_keys: usize,
    num_blocks: usize,
    chosen_top_k: usize,
    row_stride: usize,
    exp_row_stride: usize,
    cand_hi: usize,
    per_block_mass: &'a [f32],
    selected_blocks: &'a [usize],
}

struct TokenSparseRowLayout {
    hkv: usize,
    row_stride: usize,
    exp_row_stride: usize,
    bt: usize,
    sink: usize,
    recent: usize,
    cand_hi: usize,
}

struct TokenSparseRowsIn<'a> {
    host_indices: &'a [u32],
    host_counts: &'a [u32],
    expand_blocks: &'a [usize],
    expand_set: &'a BTreeSet<usize>,
}

struct SparseExecutedPlan {
    cells: usize,
    scales_offset: usize,
    stats: crate::family::step::dormant_stage::StageStepStats,
    phys_counts: [u32; 64],
    mid_lens: [usize; 64],
}

struct SparseDecodeFinalizeReq<'a> {
    plane_idx: usize,
    visible_keys: usize,
    cand_hi: usize,
    exp_row_stride: usize,
    chosen_top_k: usize,
    has_gate: bool,
    t0: Instant,
    query: DeviceRange<'a>,
    proj: DeviceRange<'a>,
    part: &'a DeviceBuffer,
    attended: DeviceRange<'a>,
    status_word: DeviceRange<'a>,
}

fn plan_sparse_recall(
    stage: &mut DormantRecallStage,
    chain: &RollingPrefixChain,
    slot: usize,
    bt: usize,
    visible_keys: usize,
    per_block_mass: &[f32],
    selected_blocks: &[usize],
) -> Result<crate::sched::dormant_recall::RecallPlan, EngError> {
    let mut tmp = stage.tracker().clone();
    let plan = tmp.observe_and_plan_bounded(
        visible_keys,
        per_block_mass,
        selected_blocks,
        |b| chain.chunk_id(b, slot).unwrap_or([0; 32]),
        true,
        |promos, cands| {
            let cand_meta: Vec<(usize, ChunkId, u64, usize)> = cands
                .iter()
                .map(|&(b, cid)| {
                    let v = chain.block(b).map_or(1, |e| e.version);
                    let vt = chain.valid_tokens(b).unwrap_or(bt).min(bt);
                    (b, cid, v, vt)
                })
                .collect();
            stage.admissible_demotion_limit_with_promotions(promos, &cand_meta)
        },
    )?;
    *stage.tracker_mut() = tmp;
    Ok(plan)
}

fn evict_extra_compact_blocks(
    cs: &mut CompactSlot,
    stage: &mut DormantRecallStage,
    tracker_snap: &crate::sched::dormant_recall::TrackerSnapshot,
    plan: &mut crate::sched::dormant_recall::RecallPlan,
    demote_phys: &mut BTreeMap<usize, usize>,
    ctx: &CompactEvictCtx<'_>,
) -> Result<(), EngError> {
    let freed_by_plan = demote_phys.len();
    if plan.promotions.len() <= cs.free_phys.len() + freed_by_plan {
        return Ok(());
    }
    let bt = ctx.config.block_tokens;
    let need_extra = plan.promotions.len() - (cs.free_phys.len() + freed_by_plan);
    let mut candidates: Vec<usize> = cs
        .phys_to_logical
        .iter()
        .flatten()
        .copied()
        .filter(|&b| {
            !demote_phys.contains_key(&b)
                && !ctx.selected_set.contains(&b)
                && !is_block_protected(b, ctx.visible_keys, ctx.config)
                && matches!(stage.tracker().residency(b), Some(BlockResidency::Hot))
        })
        .collect();
    candidates.sort_by(|&a, &b| {
        let ua = stage.tracker().utility(a).unwrap_or(0.0);
        let ub = stage.tracker().utility(b).unwrap_or(0.0);
        ua.total_cmp(&ub).then_with(|| a.cmp(&b))
    });
    candidates.truncate(need_extra);
    if candidates.len() < need_extra {
        stage.tracker_mut().restore_snapshot(tracker_snap.clone());
        return Err(bad_request(
            "compact pool exhausted with insufficient evictable blocks for promotion",
        ));
    }
    let mut combined_cands: Vec<(usize, ChunkId, u64, usize)> = plan
        .demotions
        .iter()
        .map(|&(b, cid)| {
            let v = ctx.chain.block(b).map_or(1, |e| e.version);
            let vt = ctx.chain.valid_tokens(b).unwrap_or(bt).min(bt);
            (b, cid, v, vt)
        })
        .collect();
    for &b in &candidates {
        let cid = ctx.chain.chunk_id(b, ctx.slot).unwrap_or([0; 32]);
        let v = ctx.chain.block(b).map_or(1, |e| e.version);
        let vt = ctx.chain.valid_tokens(b).unwrap_or(bt).min(bt);
        combined_cands.push((b, cid, v, vt));
    }
    if stage.admissible_demotion_limit_with_promotions(&plan.promotions, &combined_cands)
        < combined_cands.len()
    {
        stage.tracker_mut().restore_snapshot(tracker_snap.clone());
        return Err(EngError::MemoryPlan(
            "dormant_exec: cold tier capacity exhausted for compact promotions".to_owned(),
        ));
    }
    for b in candidates {
        if let Some(p) = cs.phys_of(b) {
            let cid = ctx.chain.chunk_id(b, ctx.slot).unwrap_or([0; 32]);
            demote_phys.insert(b, p);
            plan.demotions.push((b, cid));
            stage.tracker_mut().mark_capped(b, cid);
        }
    }
    Ok(())
}

fn rank_expand_blocks(
    cands: impl Iterator<Item = usize>,
    tracker: &DormantBlockTracker,
    per_block_mass: &[f32],
    block_only: bool,
    expand_hot_blocks: usize,
) -> (Vec<usize>, BTreeSet<usize>) {
    let mut hot_cands: Vec<(usize, f32)> = cands
        .map(|b| (b, per_block_mass[b].max(tracker.utility(b).unwrap_or(0.0))))
        .filter(|&(_, s)| s > 0.0)
        .collect();
    hot_cands.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    if !block_only {
        hot_cands.truncate(expand_hot_blocks);
    }
    let expand_blocks: Vec<usize> = hot_cands.into_iter().map(|(b, _)| b).collect();
    let expand_set: BTreeSet<usize> = expand_blocks.iter().copied().collect();
    (expand_blocks, expand_set)
}

fn fill_token_sparse_phys_rows(
    phys_indices_host: &mut [u32],
    layout: TokenSparseRowLayout,
    rows: TokenSparseRowsIn<'_>,
    map_cand: impl Fn(usize) -> Option<usize>,
    map_prot: impl Fn(usize) -> Option<usize>,
) -> ([u32; 64], [usize; 64]) {
    let mut phys_counts = [0_u32; 64];
    let mut mid_lens = [0_usize; 64];
    for kvh in 0..layout.hkv {
        let cnt = rows.host_counts[kvh] as usize;
        let take = cnt.saturating_sub(layout.sink + layout.recent);
        let sink_end_in_row = (take + layout.sink).min(cnt);
        let row_base = kvh * layout.row_stride;
        let out_base = kvh * layout.exp_row_stride;
        let mut out_len = 0_usize;
        for &eb in rows.expand_blocks {
            if let Some(phys) = map_cand(eb) {
                let t_lo = (eb * layout.bt).max(layout.sink);
                let t_hi = ((eb + 1) * layout.bt).min(layout.cand_hi);
                for t in t_lo..t_hi {
                    phys_indices_host[out_base + out_len] =
                        (phys * layout.bt + (t % layout.bt)) as u32;
                    out_len += 1;
                }
            }
        }
        for &cell in &rows.host_indices[row_base..row_base + take] {
            let b = (cell as usize) / layout.bt;
            if !rows.expand_set.contains(&b)
                && let Some(phys) = map_cand(b)
            {
                phys_indices_host[out_base + out_len] =
                    (phys * layout.bt + (cell as usize % layout.bt)) as u32;
                out_len += 1;
            }
        }
        for &cell in &rows.host_indices[row_base + take..row_base + sink_end_in_row] {
            let b = (cell as usize) / layout.bt;
            if let Some(phys) = map_prot(b) {
                phys_indices_host[out_base + out_len] =
                    (phys * layout.bt + (cell as usize % layout.bt)) as u32;
                out_len += 1;
            }
        }
        mid_lens[kvh] = out_len;
        for &cell in &rows.host_indices[row_base + sink_end_in_row..row_base + cnt] {
            let b = (cell as usize) / layout.bt;
            if let Some(phys) = map_prot(b) {
                phys_indices_host[out_base + out_len] =
                    (phys * layout.bt + (cell as usize % layout.bt)) as u32;
                out_len += 1;
            }
        }
        phys_counts[kvh] = out_len as u32;
    }
    (phys_counts, mid_lens)
}

fn attach_peer_pool_tiers(
    ctx: &CudaContext,
    layers: usize,
    layout: BlockPlaneLayout,
    config: &DormantExecConfig,
    peer_pool: Option<Rc<SharedPeerPool>>,
    stages: &mut [DormantRecallStage],
) -> Result<Option<Rc<SharedPeerPool>>, EngError> {
    let session_peer_cap = config.peer.map(|p| p.budget_bytes()).transpose()?;
    if let Some(pool) = peer_pool {
        let layouts = vec![layout; layers];
        let tiers = if ctx.device() == pool.peer_ctx().device() {
            #[cfg(test)]
            {
                pool.allocate_shared_tiers_loopback(ctx, &layouts, session_peer_cap)?
            }
            #[cfg(not(test))]
            {
                pool.allocate_shared_tiers(ctx, &layouts, session_peer_cap)?
            }
        } else {
            pool.allocate_shared_tiers(ctx, &layouts, session_peer_cap)?
        };
        for (stage, tier) in stages.iter_mut().zip(tiers) {
            stage.attach_peer_tier(Rc::clone(pool.peer_ctx()), tier)?;
        }
        Ok(Some(pool))
    } else if let Some(peer_cfg) = config.peer {
        let layouts = vec![layout; layers];
        let pool = SharedPeerPool::get_or_open(ctx.device(), &peer_cfg)?;
        let tiers = pool.allocate_shared_tiers(ctx, &layouts, session_peer_cap)?;
        for (stage, tier) in stages.iter_mut().zip(tiers) {
            stage.attach_peer_tier(Rc::clone(pool.peer_ctx()), tier)?;
        }
        Ok(Some(pool))
    } else {
        Ok(None)
    }
}

fn build_bounded_hot_exec(
    init: BoundedHotInit<'_>,
    pool: BoundedHotPoolSpec,
) -> Result<(BoundedHotExec, Vec<CompactSlot>), EngError> {
    let BoundedHotInit {
        ctx,
        config,
        sparse,
        stages,
        layers,
        heads_q,
        heads_kv,
        head_dim,
        capacity,
    } = init;
    let BoundedHotPoolSpec {
        hot_pool_blocks,
        hot_pool_rows,
        page_cells,
        wave_q_batch,
    } = pool;
    let stage_plane_bytes = plane_bytes(page_cells, heads_kv, head_dim, true);
    let stage_k = [
        ctx.allocate(stage_plane_bytes)?,
        ctx.allocate(stage_plane_bytes)?,
    ];
    let stage_v = [
        ctx.allocate(stage_plane_bytes)?,
        ctx.allocate(stage_plane_bytes)?,
    ];
    let stage_scales_offset = plane_scales_offset(page_cells, heads_kv, head_dim);
    let stage_copy_stream = ctx.stream()?;
    let stage_copy_done = [ctx.event()?, ctx.event()?];
    let stage_append_done = ctx.event()?;
    let stage_compute_done = [ctx.event()?, ctx.event()?];
    let session_switch_done = ctx.event()?;
    let cold_slot_bytes = page_cells
        .checked_mul(stages[0].layout().token_bytes())
        .ok_or_else(|| bad_request("cold ping-pong byte size overflow"))?
        .max(1);
    let cold_ping_pong = PinnedPingPong::new(ctx, cold_slot_bytes)?;
    if config.sparse_prefill {
        eprintln!(
            "dormant_exec: FIFI_KV_DORMANT_SPARSE_PREFILL=1 active (prefill_cold_blocks={}, samples={PREFILL_SPARSE_SAMPLES})",
            config.prefill_cold_blocks,
        );
    }
    if config.block_sketch
        && let Some(sp) = sparse
    {
        let sub_bt = sp.sketch_block_tokens();
        let ratio = (sub_bt as f64) / 2.0;
        if config.block_only {
            eprintln!(
                "dormant_exec: FIFI_KV_DORMANT_BLOCK_ONLY=1 active (bounds_bytes={}, block_scores_bytes={}, sketch_bytes={}, scores_bytes={}, sub_block_tokens={sub_bt}, compression={ratio:.1}x)",
                sp.block_bounds_bytes(),
                sp.block_scores_bytes(),
                sp.sketch_bytes(),
                sp.scores_bytes(),
            );
        } else {
            eprintln!(
                "dormant_exec: FIFI_KV_DORMANT_BLOCK_SKETCH=1 active (bounds_bytes={}, block_scores_bytes={}, sub_block_tokens={sub_bt}, compression={ratio:.1}x; decode per-token sketch retained)",
                sp.block_bounds_bytes(),
                sp.block_scores_bytes(),
            );
        }
    }
    let host_attn = if config.host_attn {
        let state = HostColdAttnState::new(ctx, heads_q, heads_kv, head_dim)?;
        eprintln!(
            "dormant_exec: FIFI_KV_DORMANT_HOST_ATTN=1 active (threads={}, heads_q={heads_q}, heads_kv={heads_kv}, head_dim={head_dim})",
            state.engine.threads(),
        );
        Some(RefCell::new(state))
    } else {
        None
    };
    let paged_shape = AttnQ8Shape {
        m: 1,
        n_head: heads_q,
        n_kv_head: heads_kv,
        head_dim,
        cells: capacity,
        ld: 0,
    };
    let mut paged_scratches = Vec::with_capacity(wave_q_batch);
    for _ in 0..wave_q_batch {
        paged_scratches.push(ctx.paged_q8_scratch(paged_shape, page_cells)?);
    }
    let phys_pos_buf = ctx.allocate(4)?;
    let full_blocks = capacity.div_ceil(config.block_tokens);
    let compact_slots = (0..layers)
        .map(|_| {
            CompactSlot::new(
                full_blocks,
                hot_pool_blocks,
                config.block_tokens,
                heads_kv,
                head_dim,
            )
        })
        .collect();
    Ok((
        BoundedHotExec {
            hot_pool_blocks,
            hot_pool_rows,
            page_cells,
            stage_k,
            stage_v,
            stage_scales_offset,
            stage_copy_stream,
            stage_copy_done,
            stage_append_done,
            stage_compute_done,
            session_switch_done,
            stage_in_use: Cell::new([false, false]),
            #[cfg(test)]
            switch_fence_waits: Cell::new(0),
            cold_ping_pong: RefCell::new(cold_ping_pong),
            host_attn,
            paged_scratches: RefCell::new(paged_scratches),
            phys_pos_buf,
        },
        compact_slots,
    ))
}

fn recall_compact_partial_tail(
    ctx: &CudaContext,
    stream: &DeviceStream,
    stage: &mut DormantRecallStage,
    cs: &mut CompactSlot,
    planes: &[(&DeviceBuffer, usize); 4],
    params: CompactTailRecallParams<'_>,
) -> Result<(), EngError> {
    let chain = params.chain;
    let full_blocks = params.full_blocks;
    if cs.free_phys.is_empty() {
        let victim = cs
            .phys_to_logical
            .iter()
            .flatten()
            .copied()
            .filter(|&b| b != full_blocks)
            .min_by(|&a, &b| {
                let ua = stage.tracker().utility(a).unwrap_or(0.0);
                let ub = stage.tracker().utility(b).unwrap_or(0.0);
                ua.total_cmp(&ub).then_with(|| a.cmp(&b))
            })
            .ok_or_else(|| {
                bad_request(format!(
                    "compact pool exhausted recalling partial tail block {full_blocks}"
                ))
            })?;
        let victim_phys = cs.phys_of(victim).expect("victim was mapped");
        let (v_cid, v_ver) = chain
            .id_and_version(victim, params.slot)
            .ok_or_else(|| bad_request(format!("missing causal chain entry for block {victim}")))?;
        let v_tokens = chain
            .valid_tokens(victim)
            .unwrap_or(params.bt)
            .min(params.bt);
        if stage.admissible_demotion_limit(&[(victim, v_cid, v_ver, v_tokens)]) == 0 {
            return Err(EngError::MemoryPlan(format!(
                "dormant_exec: cold tier capacity exhausted evicting block {victim} during put_back"
            )));
        }
        stage.demote_block_at_versioned(
            ctx,
            stream,
            planes,
            cs.hot_cells,
            victim,
            victim_phys,
            v_tokens,
            v_cid,
            v_ver,
            false,
        )?;
        let _ = cs.free_logical(victim);
        stage.tracker_mut().mark_capped(victim, v_cid);
        params.telemetry.borrow_mut().blocks_demoted += 1;
    }
    let phys = cs.alloc_phys(full_blocks).ok_or_else(|| {
        bad_request(format!(
            "compact pool exhausted recalling partial tail block {full_blocks}"
        ))
    })?;
    let plan = crate::sched::dormant_recall::RecallPlan {
        promotions: vec![(full_blocks, params.chunk_id)],
        demotions: Vec::new(),
        stall_for_recall: true,
        dormant_mass_share: 1.0,
        hot_blocks: stage.tracker().hot_blocks() + 1,
        capped_blocks: stage.tracker().capped_blocks() - 1,
    };
    if let Err(err) = stage.execute_plan_at_versioned(
        ctx,
        stream,
        planes,
        cs.hot_cells,
        params.kept_rows,
        &plan,
        |b| b,
        |_| phys,
        |b| chain.block(b).map_or(1, |e| e.version),
        false,
        true,
    ) {
        let _ = cs.free_logical(full_blocks);
        return Err(err);
    }
    stage.tracker_mut().mark_hot(full_blocks);
    Ok(())
}

type OpenedDormantStages = (
    Vec<DormantRecallStage>,
    Vec<SlotScratch>,
    Vec<SlotReuseCache>,
);

#[allow(clippy::too_many_arguments)]
fn open_dormant_stages(
    ctx: &CudaContext,
    layers: usize,
    heads_kv: usize,
    tracker_cfg: DormantBlockConfig,
    layout: &BlockPlaneLayout,
    stage_storage: &HoneycombStorageConfig,
    #[cfg(unix)] shared_disk_budget: Option<&Arc<SharedDiskBudget>>,
    #[cfg(not(unix))] _shared_disk_budget: (),
    is_sparse: bool,
    exp_max_row: usize,
) -> Result<OpenedDormantStages, EngError> {
    let mut stages = Vec::with_capacity(layers);
    let mut slot_scratch = Vec::with_capacity(if is_sparse { layers } else { 0 });
    let mut reuse = Vec::with_capacity(if is_sparse { layers } else { 0 });
    #[cfg(unix)]
    let mut shared_uring: Option<super::dormant_stage::SharedUringReader> = None;
    for slot in 0..layers {
        let tracker = DormantBlockTracker::new(tracker_cfg)?;
        #[cfg(unix)]
        let stage = DormantRecallStage::from_storage_config_with_budget_and_uring(
            ctx,
            tracker,
            layout.clone(),
            stage_storage,
            (slot as u64) + 1,
            shared_disk_budget.cloned(),
            slot == 0,
            shared_uring.as_ref(),
        )?;
        #[cfg(unix)]
        if shared_uring.is_none() {
            shared_uring = stage.shared_uring_reader();
        }
        #[cfg(not(unix))]
        let stage = DormantRecallStage::from_storage_config(
            ctx,
            tracker,
            layout.clone(),
            stage_storage,
            (slot as u64) + 1,
        )?;
        stages.push(stage);
        if is_sparse {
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
    }
    Ok((stages, slot_scratch, reuse))
}

impl StepDormantExecutor {
    /// Device bytes per cached position added by [`SparseExec`] (`sketch` + `scores`).
    pub(crate) fn per_position_bytes(layers: usize, n_kv_head: usize, rank: usize) -> u64 {
        (layers * n_kv_head * rank * 2 + n_kv_head * 4) as u64
    }

    /// Fixed (capacity-independent) device bytes allocated by [`SparseExec`] and slot scratch.
    pub(crate) fn fixed_bytes(n_kv_head: usize, head_dim: usize, cfg: &DormantExecConfig) -> u64 {
        let row = cfg.max_top_k + cfg.sink + cfg.recent;
        let exp_row = row
            + SELECT_EVERY_DEFAULT
            + scale_blocks_for_block_tokens(EXPAND_HOT_BLOCKS_DEFAULT, cfg.block_tokens)
                * cfg.block_tokens;
        let sparse_fixed =
            n_kv_head * cfg.rank * head_dim * 4 + n_kv_head * row * 4 + n_kv_head * 4 + 4;
        let scratch_est = 16 * (4 + n_kv_head * exp_row * 4 + n_kv_head * 4);
        (sparse_fixed + scratch_est) as u64
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new_with_peer_pool(
        ctx: &CudaContext,
        layers: usize,
        heads_q: usize,
        heads_kv: usize,
        head_dim: usize,
        capacity: usize,
        delta_slots: usize,
        config: DormantExecConfig,
        namespace: CausalChunkNamespace,
        peer_pool: Option<Rc<SharedPeerPool>>,
    ) -> Result<Self, EngError> {
        Self::new_with_peer_pool_and_plan(
            ctx,
            layers,
            heads_q,
            heads_kv,
            head_dim,
            capacity,
            delta_slots,
            config,
            namespace,
            peer_pool,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new_with_peer_pool_and_plan(
        ctx: &CudaContext,
        layers: usize,
        heads_q: usize,
        heads_kv: usize,
        head_dim: usize,
        capacity: usize,
        delta_slots: usize,
        mut config: DormantExecConfig,
        namespace: CausalChunkNamespace,
        peer_pool: Option<Rc<SharedPeerPool>>,
        physical_plan: Option<DormantPhysicalPlan>,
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
        let expand_hot_blocks = parse_usize_env(
            "FIFI_KV_DORMANT_EXPAND_BLOCKS",
            scale_blocks_for_block_tokens(EXPAND_HOT_BLOCKS_DEFAULT, config.block_tokens),
        )?
        .min(config.low_watermark_blocks);

        let sparse = if config.mode == DormantMode::Sparse {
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
            Some(SparseExec::new_with_sketch_options(
                ctx,
                geom,
                sparse_cfg,
                0,
                config.block_tokens,
                config.block_sketch,
                config.block_only,
                config.effective_block_sketch_sub_tokens(),
            )?)
        } else {
            None
        };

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
        let per_layer_nvme = config
            .nvme_max_bytes
            .map(|total| total / (layers.max(1) as u64));
        #[cfg(unix)]
        let shared_disk_budget = config
            .nvme_dir
            .as_ref()
            .map(|dir| {
                let budget = SharedDiskBudget::partition(
                    config.nvme_max_bytes.unwrap_or(u64::MAX / 2),
                    None,
                    false,
                );
                if dir.exists() {
                    budget.attach_local_storage_backing_if_unset(
                        dir,
                        crate::family::kv_disk::MIN_FREE_RESERVE,
                    )?;
                }
                Ok::<_, EngError>(budget)
            })
            .transpose()?;
        let stage_storage = HoneycombStorageConfig {
            block_tokens: config.block_tokens,
            park_budget_bytes: per_layer_park,
            nvme_dir: config.nvme_dir.clone(),
            nvme_max_bytes: per_layer_nvme,
            peer: None,
        };
        let is_sparse = config.mode == DormantMode::Sparse;
        let max_row = config.max_top_k + config.sink + config.recent;
        let exp_max_row = max_row + select_every + expand_hot_blocks * config.block_tokens;
        #[cfg(unix)]
        let (mut stages, slot_scratch, reuse) = open_dormant_stages(
            ctx,
            layers,
            heads_kv,
            tracker_cfg,
            &layout,
            &stage_storage,
            shared_disk_budget.as_ref(),
            is_sparse,
            exp_max_row,
        )?;
        #[cfg(not(unix))]
        let (mut stages, slot_scratch, reuse) = open_dormant_stages(
            ctx,
            layers,
            heads_kv,
            tracker_cfg,
            &layout,
            &stage_storage,
            (),
            is_sparse,
            exp_max_row,
        )?;
        let active_peer_pool =
            attach_peer_pool_tiers(ctx, layers, layout, &config, peer_pool, &mut stages)?;

        let planned_sessions = physical_plan.as_ref().map_or(1, |p| p.sessions.max(1));
        let (bounded, initial_compact) = match physical_plan.map(|p| p.backing) {
            Some(DormantGpuBackingMode::BoundedHotPool {
                hot_pool_blocks,
                hot_pool_rows,
                page_cells,
                wave_q_batch,
            }) => {
                let (bounded, compact_slots) = build_bounded_hot_exec(
                    BoundedHotInit {
                        ctx,
                        config: &config,
                        sparse: sparse.as_ref(),
                        stages: &stages,
                        layers,
                        heads_q,
                        heads_kv,
                        head_dim,
                        capacity,
                    },
                    BoundedHotPoolSpec {
                        hot_pool_blocks,
                        hot_pool_rows,
                        page_cells,
                        wave_q_batch,
                    },
                )?;
                (Some(bounded), Some(compact_slots))
            }
            _ => (None, None),
        };

        let current_top_k = config.top_k;
        let prefix_chain = RollingPrefixChain::new(namespace, config.block_tokens)?;
        let full_cache_rows = capacity;
        #[cfg(unix)]
        let prefetch = init_dormant_prefetch(layers, capacity, config.block_tokens)?;
        Ok(Self {
            config,
            sparse,
            bounded,
            cow_backed: false,
            planned_sessions,
            #[cfg(unix)]
            prefetch,
            stages: RefCell::new(stages),
            compact: RefCell::new(initial_compact),
            slot_scratch,
            reuse: RefCell::new(reuse),
            logical_rows: RefCell::new(full_cache_rows),
            host_scores_raw: RefCell::new(Vec::new()),
            host_indices: RefCell::new(if is_sparse {
                vec![0; heads_kv * max_row]
            } else {
                Vec::new()
            }),
            host_counts: RefCell::new(if is_sparse {
                vec![0; heads_kv]
            } else {
                Vec::new()
            }),
            phys_indices_host: RefCell::new(if is_sparse {
                vec![0; heads_kv * exp_max_row]
            } else {
                Vec::new()
            }),
            phys_upload_bytes: RefCell::new(if is_sparse {
                vec![0; heads_kv * exp_max_row * 4]
            } else {
                Vec::new()
            }),
            current_top_k: RefCell::new(current_top_k),
            active_session_id: Cell::new(0),
            next_session_id: Cell::new(1),
            exec_sessions: RefCell::new(HashMap::new()),
            prefix_chain: RefCell::new(prefix_chain),
            initial_recurrent_basis: RefCell::new(gdn_zero_basis()),
            delta_slots,
            _peer_pool: active_peer_pool,
            #[cfg(unix)]
            shared_disk_budget: RefCell::new(shared_disk_budget),
            resource_ledger: RefCell::new(None),
            standalone_nvme_source_id: std::sync::atomic::AtomicU64::new(0),
            explicit_token_range: Cell::new((0, 0)),
            pending_running_reset: Cell::new(false),
            force_adaptive_next: Cell::new(true),
            fatal: RefCell::new(None),
            #[cfg(test)]
            fail_next_drain: Cell::new(false),
            #[cfg(test)]
            fail_next_drain_reason: Cell::new(""),
            #[cfg(test)]
            last_sparse_prefill_selected: RefCell::new(Vec::new()),
            #[cfg(test)]
            prefill_timing_armed: Cell::new(false),
            #[cfg(test)]
            prefill_gpu_marks: RefCell::new(None),
            telemetry: RefCell::new(DormantTelemetry::default()),
            expand_hot_blocks,
            select_every,
            heads_kv,
            head_dim,
            full_cache_rows,
        })
    }

    /// Attaches `ledger` when present and returns the root session lifetime guard.
    pub(crate) fn attach_ledger_and_root_guard(
        self: &std::rc::Rc<Self>,
        ledger: Option<&Arc<crate::family::mem::resource_ledger::ResourceLedger>>,
    ) -> DormantSessionGuard {
        if let Some(ledger) = ledger {
            self.attach_resource_ledger(ledger);
        }
        self.root_session_guard()
    }

    #[cfg(unix)]
    pub(crate) fn shared_disk_budget(&self) -> Option<Arc<SharedDiskBudget>> {
        self.shared_disk_budget.borrow().as_ref().map(Arc::clone)
    }

    #[cfg(unix)]
    pub(crate) fn attach_shared_disk_budget(&self, budget: &Arc<SharedDiskBudget>) {
        if self
            .shared_disk_budget
            .borrow()
            .as_ref()
            .is_some_and(|cur| Arc::ptr_eq(cur, budget))
        {
            self.sync_nvme_resource_ledger();
            return;
        }
        for stage in self.stages.borrow_mut().iter_mut() {
            stage.attach_shared_disk_budget(Arc::clone(budget));
        }
        *self.shared_disk_budget.borrow_mut() = Some(Arc::clone(budget));
        let prev_standalone = self
            .standalone_nvme_source_id
            .swap(0, std::sync::atomic::Ordering::AcqRel);
        let ledger = self.resource_ledger.borrow().as_ref().map(Arc::clone);
        if let Some(ref ledger) = ledger {
            if prev_standalone != 0 {
                ledger.clear_local_nvme_budget_for(prev_standalone);
            }
            budget.attach_resource_ledger(ledger);
        } else {
            self.sync_nvme_resource_ledger();
        }
    }

    pub(crate) fn attach_resource_ledger(
        &self,
        ledger: &Arc<crate::family::mem::resource_ledger::ResourceLedger>,
    ) {
        let prev = self
            .resource_ledger
            .borrow_mut()
            .replace(Arc::clone(ledger));
        crate::family::mem::resource_ledger::ResourceLedger::clear_local_nvme_source_on_rebind(
            &self.standalone_nvme_source_id,
            prev.as_ref(),
            ledger,
        );
        if let Some(budget) = self.shared_disk_budget() {
            budget.attach_resource_ledger(ledger);
        } else {
            self.sync_nvme_resource_ledger();
        }
    }

    /// Binds an optional newly opened `StepDormantExecutor` onto `ledger` and wraps the executor in
    /// `Rc`. For a present executor, acquires the root session lifetime guard.
    pub(crate) fn bind_dormant_init(
        dormant: Option<Self>,
        ledger: Option<&Arc<crate::family::mem::resource_ledger::ResourceLedger>>,
    ) -> (Option<std::rc::Rc<Self>>, Option<DormantSessionGuard>) {
        let dormant = dormant.map(std::rc::Rc::new);
        let guard = dormant
            .as_ref()
            .map(|exec| exec.attach_ledger_and_root_guard(ledger));
        (dormant, guard)
    }

    /// Reconciles one authoritative `SharedDiskBudget` and `ResourceLedger` across an
    /// already-opened [`SessionParkStore`](crate::family::session_park::SessionParkStore)
    /// and [`StepDormantExecutor`].
    pub(crate) fn reconcile_opened_session_park(
        dormant: Option<&Self>,
        opened: &mut crate::family::session_park::OpenedSessionPark,
        vmm_ledger: Option<&Arc<crate::family::mem::resource_ledger::ResourceLedger>>,
    ) {
        let (park, shared_disk) = opened;
        if let Some(exec) = dormant {
            #[cfg(unix)]
            if let Some((_, budget)) = shared_disk.as_ref() {
                exec.attach_shared_disk_budget(budget);
            } else if let Some(dormant_budget) = exec.shared_disk_budget()
                && let Some(p) = park.as_mut()
            {
                p.attach_shared_disk_budget(dormant_budget);
            }
            if let Some(ledger) = vmm_ledger {
                exec.attach_resource_ledger(ledger);
            }
        }
        #[cfg(not(unix))]
        let _ = shared_disk;
        if let (Some(p), Some(ledger)) = (park.as_ref(), vmm_ledger) {
            p.telemetry_arc().attach_resource_ledger(Arc::clone(ledger));
        }
    }

    /// Opens the optional step session park and reconciles one authoritative
    /// `SharedDiskBudget` and `ResourceLedger` across `SessionParkStore` and
    /// `StepDormantExecutor`.
    pub(crate) fn open_park(
        ctx: &crate::kernels::cuda::CudaContext,
        spec: &StepPlanSpec,
        opts: (
            bool,
            Option<usize>,
            Option<&crate::family::kv_disk::Resolved>,
        ),
        dormant: &Option<std::rc::Rc<Self>>,
        vmm_ledger: Option<&Arc<crate::family::mem::resource_ledger::ResourceLedger>>,
    ) -> Result<crate::family::session_park::OpenedSessionPark, EngError> {
        let (q8_kv, funded_sessions, kv_cache) = opts;
        let mut opened =
            crate::family::session_park::SessionParkStore::from_loop_step_env_with_kv_cache(
                ctx,
                spec,
                (q8_kv, funded_sessions),
                kv_cache,
            )?;
        Self::reconcile_opened_session_park(dormant.as_deref(), &mut opened, vmm_ledger);
        Ok(opened)
    }

    pub(crate) fn nvme_physical_accounting(
        &self,
    ) -> Option<crate::family::expert_bank::host_tier::SlabPhysicalAccounting> {
        let mut total: Option<crate::family::expert_bank::host_tier::SlabPhysicalAccounting> = None;
        for stage in self.stages.borrow().iter() {
            if let Some(acct) = stage.nvme_physical_accounting() {
                total = Some(match total {
                    Some(prev) => prev.saturating_add(acct),
                    None => acct,
                });
            }
        }
        total
    }

    pub(crate) fn sync_nvme_resource_ledger(&self) {
        #[cfg(unix)]
        {
            if let Some(budget) = self.shared_disk_budget() {
                budget.sync_resource_ledger();
                return;
            }
        }
        let Some(ledger) = self.resource_ledger.borrow().as_ref().map(Arc::clone) else {
            return;
        };
        if let Some(slab) = self.nvme_physical_accounting()
            && (slab.physical_allocated_bytes > 0
                || slab.aligned_extent_bytes > 0
                || slab.in_flight_reservation_bytes > 0
                || slab.reclaimable_bytes > 0)
        {
            let source_id =
                crate::family::mem::resource_ledger::ResourceLedger::get_or_init_local_nvme_source_id(
                    &self.standalone_nvme_source_id,
                );
            ledger.record_local_nvme_budget_for(
                source_id,
                crate::family::mem::resource_ledger::LocalNvmeBudgetInput {
                    honeycomb_physical_bytes: Some(slab.physical_allocated_bytes),
                    honeycomb_committed_bytes: slab.aligned_extent_bytes,
                    honeycomb_used_bytes: slab.aligned_extent_bytes,
                    honeycomb_padding_bytes: slab.padding_overhead_bytes,
                    honeycomb_in_flight_bytes: slab.in_flight_reservation_bytes,
                    honeycomb_trailing_reclaimable_bytes: Some(slab.reclaimable_bytes),
                    ..Default::default()
                },
            );
        } else {
            let prev_standalone = self
                .standalone_nvme_source_id
                .swap(0, std::sync::atomic::Ordering::AcqRel);
            if prev_standalone != 0 {
                ledger.clear_local_nvme_budget_for(prev_standalone);
            }
        }
    }

    /// Computes exact GPU working-set bytes (linear wave staging + paged online-softmax scratch)
    /// needed to combine `StepCowPool` with `StepDormantExecutor` for `logical_rows` and
    /// `hot_pool_blocks`.
    pub(crate) fn cow_dormant_working_set_bytes(
        logical_rows: usize,
        hot_pool_blocks: usize,
        heads_q: usize,
        heads_kv: usize,
        head_dim: usize,
        block_tokens: usize,
    ) -> Result<u64, EngError> {
        let page_cells = bounded_page_cells_for(logical_rows, hot_pool_blocks, block_tokens)?;
        bounded_working_set_bytes(page_cells, heads_q, heads_kv, head_dim)
    }

    /// Constructs a `StepDormantExecutor` backed by a shared [`GpuKvBlockPool`] as its physical hot
    /// tier, with no duplicate linear KV buffers or `CompactSlot` tables. Shares the exact
    /// `DormantRecallStage` RAM/NVMe cold tiers and linear wave staging buffers.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new_cow_backed(
        ctx: &CudaContext,
        layers: usize,
        heads_q: usize,
        heads_kv: usize,
        head_dim: usize,
        capacity: usize,
        hot_pool_blocks: usize,
        delta_slots: usize,
        config: DormantExecConfig,
        namespace: CausalChunkNamespace,
    ) -> Result<Self, EngError> {
        if config.mode != DormantMode::Exact {
            return Err(bad_request(
                "FIFI_HONEYCOMB_GPU_COW=1 with FIFI_KV_DORMANT_RECALL=1 currently requires FIFI_KV_DORMANT_MODE=exact",
            ));
        }
        if !kv8_bt_valid_block_tokens(config.block_tokens) {
            return Err(bad_request(format!(
                "FIFI_HONEYCOMB_GPU_COW=1 with FIFI_KV_DORMANT_RECALL=1 requires block_tokens in {{16, 32, 64, 128, 256}} (got {})",
                config.block_tokens
            )));
        }
        if config.peer.is_some() {
            return Err(bad_request(
                "FIFI_HONEYCOMB_GPU_COW=1 with FIFI_KV_DORMANT_RECALL=1 does not support PeerKvTier",
            ));
        }
        let page_cells =
            bounded_page_cells_for(capacity, hot_pool_blocks.max(1), config.block_tokens)?;
        let stage_plane_bytes = plane_bytes(page_cells, heads_kv, head_dim, true);
        let stage_k = [
            ctx.allocate(stage_plane_bytes)?,
            ctx.allocate(stage_plane_bytes)?,
        ];
        let stage_v = [
            ctx.allocate(stage_plane_bytes)?,
            ctx.allocate(stage_plane_bytes)?,
        ];
        let stage_scales_offset = plane_scales_offset(page_cells, heads_kv, head_dim);
        let stage_copy_stream = ctx.stream()?;
        let stage_copy_done = [ctx.event()?, ctx.event()?];
        let stage_append_done = ctx.event()?;
        let stage_compute_done = [ctx.event()?, ctx.event()?];
        let session_switch_done = ctx.event()?;
        let paged_shape = AttnQ8Shape {
            m: 1,
            n_head: heads_q,
            n_kv_head: heads_kv,
            head_dim,
            cells: capacity,
            ld: 0,
        };
        let mut paged_scratches = Vec::with_capacity(BOUNDED_WAVE_Q_BATCH);
        for _ in 0..BOUNDED_WAVE_Q_BATCH {
            paged_scratches.push(ctx.paged_q8_scratch(paged_shape, page_cells)?);
        }
        let phys_pos_buf = ctx.allocate(4)?;
        let mut exec = Self::new_with_peer_pool_and_plan(
            ctx,
            layers,
            heads_q,
            heads_kv,
            head_dim,
            capacity,
            delta_slots,
            config,
            namespace,
            None,
            None,
        )?;
        let cold_slot_bytes = page_cells
            .checked_mul(exec.stages.borrow()[0].layout().token_bytes())
            .ok_or_else(|| bad_request("cold ping-pong byte size overflow"))?
            .max(1);
        let cold_ping_pong = PinnedPingPong::new(ctx, cold_slot_bytes)?;
        if exec.config.host_attn {
            eprintln!(
                "dormant_exec: FIFI_KV_DORMANT_HOST_ATTN=1 is not yet wired on cow_backed dormant recall; using PCIe-staged cold waves"
            );
        }
        exec.bounded = Some(BoundedHotExec {
            hot_pool_blocks: hot_pool_blocks.max(1),
            hot_pool_rows: hot_pool_blocks
                .max(1)
                .saturating_mul(exec.config.block_tokens),
            page_cells,
            stage_k,
            stage_v,
            stage_scales_offset,
            stage_copy_stream,
            stage_copy_done,
            stage_append_done,
            stage_compute_done,
            session_switch_done,
            stage_in_use: Cell::new([false, false]),
            #[cfg(test)]
            switch_fence_waits: Cell::new(0),
            cold_ping_pong: RefCell::new(cold_ping_pong),
            host_attn: None,
            paged_scratches: RefCell::new(paged_scratches),
            phys_pos_buf,
        });
        exec.cow_backed = true;
        Ok(exec)
    }

    /// Settles the executor-wide staging for a session switch and re-records every stage event on
    /// `stream`. A later wait then orders behind the outgoing session's queued work. An event
    /// whose last record was never made, or was made inside a capture, stops being an error to
    /// wait on.
    ///
    /// The caller runs this while the outgoing session's state is still installed. A swapped-in
    /// state may not be the one those kernels read.
    ///
    /// The first fault is latched: a later step reads it back through [`Self::check_latched`]
    /// instead of stepping onto staging whose settle failed.
    pub(crate) fn settle_for_session_switch(&self, stream: &DeviceStream) -> Result<(), EngError> {
        let res = self.settle_staging_behind_switch_fence(stream);
        if let Err(err) = res {
            let mut fatal = self.fatal.borrow_mut();
            if fatal.is_none() {
                *fatal = Some(err.clone());
            }
            return Err(err);
        }
        Ok(())
    }

    /// Fences the switch, then quiesces the executor-wide staging behind that fence.
    ///
    /// The main stream records the fence and the staging copy stream waits on it. The incoming
    /// session's staging is then ordered behind the outgoing session's main-stream work. The
    /// drains, the stage slots and the re-recorded stage events all follow the fence. The staging
    /// buffers and paged scratches hold no session content, so nothing is reset here.
    fn settle_staging_behind_switch_fence(&self, stream: &DeviceStream) -> Result<(), EngError> {
        let Some(bounded) = &self.bounded else {
            return Ok(());
        };
        stream.record(&bounded.session_switch_done)?;
        bounded
            .stage_copy_stream
            .wait(&bounded.session_switch_done)?;
        #[cfg(test)]
        bounded
            .switch_fence_waits
            .set(bounded.switch_fence_waits.get() + 1);
        #[cfg(test)]
        if self.fail_next_drain.replace(false) {
            return Err(bad_request(format!(
                "dormant settle drain failed (test fault hook): {}",
                self.fail_next_drain_reason.get()
            )));
        }
        bounded.cold_ping_pong.borrow_mut().drain_pending()?;
        if let Some(ha) = &bounded.host_attn {
            ha.borrow_mut().drain_pending()?;
        }
        bounded.stage_copy_stream.synchronize()?;
        bounded.stage_in_use.set([false, false]);
        for ev in &bounded.stage_copy_done {
            stream.record(ev)?;
        }
        for ev in &bounded.stage_compute_done {
            stream.record(ev)?;
        }
        stream.record(&bounded.stage_append_done)?;
        Ok(())
    }

    /// Returns the first fault this executor latched. An executor that latched none returns
    /// `Ok(())`.
    ///
    /// Every step entry point calls this before any device work, so a failed settle is never
    /// followed by a step.
    ///
    /// The latch convention of this executor:
    ///
    /// - An entry that steps or changes executor state asks the latch first. It returns the
    ///   latched fault. Such an entry steps, records the chain atoms of a step, resets device
    ///   state, selects or guards a session, or changes the namespace. A counter entry that
    ///   advances executor state (`note_tokens`, `note_prefill_chunk`) asks too. A latched
    ///   executor takes no step and advances no counter.
    /// - The snapshot and park entries ask first, ahead of every read and write, on the dormant
    ///   executor they take: `export_step_snapshot`, `import_step_snapshot`,
    ///   `StepCowPart::save_park_anchor` and `StepCowPart::restore_park_anchor` in `cow_kv.rs`.
    ///   `reset_running` asks too, ahead of the layer-ahead prefetch drain and the pending-reset
    ///   marker. A latched executor exports, imports, saves and restores nothing, and starts no
    ///   new sequence.
    /// - `release_session` does not ask: the release must always run, and it returns the drain
    ///   error afterwards. `set_namespace` asks after its no-op return, so a call that changes
    ///   nothing stays permitted. Constructors, attachers, getters and the ledger sync do not
    ///   ask: they step no device work.
    /// - The device-work entries do not ask. The step paths to them sit behind an asking entry:
    ///   `rotary_row`, `run_cow_tiered_attention`, `read_cow_cold_block` and
    ///   `commit_verify_window`. A step reaches `evict_cow_blocks_if_needed` through
    ///   `ensure_cow_writable`, whose dormant branch asks before the eviction. The snapshot and
    ///   park paths reach `read_cow_cold_block`, `park_cow_cold_block`,
    ///   `note_cow_restored_tokens` and `note_imported_snapshot` only behind the asking entries
    ///   above. `note_imported_snapshot` may also reset the sparse bounds and demote cold blocks
    ///   on the stream.
    /// - `set_recurrent_basis` changes executor state, and tests are its only callers.
    pub(crate) fn check_latched(&self) -> Result<(), EngError> {
        match self.fatal.borrow().as_ref() {
            Some(err) => Err(err.clone()),
            None => Ok(()),
        }
    }

    /// Arms the settle's first drain to fail once. Test-only fault hook: the drain type offers no
    /// cheaper fault than an error return, so the hook short-circuits the drain call itself.
    #[cfg(test)]
    pub(crate) fn test_arm_fail_next_drain(&self, reason: &'static str) {
        self.fail_next_drain.set(true);
        self.fail_next_drain_reason.set(reason);
    }

    /// Test-only: latch a fault as a failed settle does, without staging a session switch.
    #[cfg(test)]
    pub(crate) fn test_latch(&self, reason: &'static str) {
        let mut fatal = self.fatal.borrow_mut();
        if fatal.is_none() {
            *fatal = Some(bad_request(format!(
                "dormant executor latched (test fault hook): {}",
                reason
            )));
        }
    }

    /// Test-only: how many session-switch fences the staging copy stream waited on.
    #[cfg(test)]
    pub(crate) fn test_switch_fence_waits(&self) -> u64 {
        self.bounded
            .as_ref()
            .map_or(0, |bounded| bounded.switch_fence_waits.get())
    }

    /// Test-only: the key staging plane of one stage slot. `None` without a bounded hot pool or
    /// for a slot the pool does not have. A staging plane holds no session content, so reading or
    /// writing one changes no production behaviour.
    #[cfg(test)]
    pub(crate) fn test_stage_plane(&self, slot: usize) -> Option<&DeviceBuffer> {
        self.bounded.as_ref()?.stage_k.get(slot)
    }

    /// Test-only: the stream every staging copy is enqueued on. `None` without a bounded hot pool.
    #[cfg(test)]
    pub(crate) fn test_stage_copy_stream(&self) -> Option<&DeviceStream> {
        self.bounded
            .as_ref()
            .map(|bounded| &bounded.stage_copy_stream)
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

    fn has_any_cold_blocks(&self) -> bool {
        self.stages
            .borrow()
            .iter()
            .any(|s| s.tracker().capped_blocks() > 0)
    }

    pub(crate) fn can_capture_graph(&self, pos: usize) -> bool {
        if self.fatal.borrow().is_some() {
            return false;
        }
        if let Some(bounded) = &self.bounded {
            // Preserve the GPU-resident CUDA Graph fast path whenever all positions fit linearly
            // inside the bounded hot pool (`0` cold blocks); stop one token before `hot_pool_rows`
            // so eager eviction takes over cleanly at the hot-pool boundary.
            if pos + 1 >= bounded.hot_pool_rows || self.has_any_cold_blocks() {
                return false;
            }
            if self.sparse.as_ref().is_some_and(|s| !s.bounds_all_ready()) {
                return false;
            }
            if self.config.mode == DormantMode::Sparse
                && pos >= self.config.sink + self.config.recent
            {
                return false;
            }
            let bt = self.config.block_tokens;
            let num_blocks = pos.div_ceil(bt);
            let append_blk = pos / bt;
            let compact = self.compact.borrow();
            let Some(slots) = compact.as_ref() else {
                return false;
            };
            return slots.iter().all(|cs| {
                cs.has_linear_prefix(num_blocks) && cs.can_claim_linear_phys(append_blk)
            });
        }
        pos < self.config.sink + self.config.recent && !self.has_capped_blocks()
    }

    pub(crate) fn can_capture_graph_with_cow(
        &self,
        pos: usize,
        cow_has_cold_blocks: Option<bool>,
    ) -> bool {
        if self.cow_backed {
            return cow_has_cold_blocks == Some(false);
        }
        self.can_capture_graph(pos)
    }

    pub(crate) fn has_capped_blocks(&self) -> bool {
        self.compact.borrow().is_some() || self.has_any_cold_blocks()
    }

    pub(crate) fn is_compacted(&self) -> bool {
        self.compact.borrow().is_some()
    }

    pub(crate) fn is_bounded_hot_pool(&self) -> bool {
        self.bounded.is_some() && !self.cow_backed
    }

    /// Session parts the physical plan that built this executor funded.
    pub(crate) fn planned_sessions(&self) -> usize {
        self.planned_sessions
    }

    pub(crate) fn is_cow_backed(&self) -> bool {
        self.cow_backed
    }

    pub(crate) fn hot_pool_blocks(&self) -> Option<usize> {
        self.bounded.as_ref().map(|b| b.hot_pool_blocks)
    }

    /// Physical rows every session part's KV plane pair holds under a bounded hot pool. The
    /// executor fixes its compact geometry from this value, so every part must match it.
    pub(crate) fn bounded_part_kv_rows(&self) -> Option<usize> {
        self.bounded
            .as_ref()
            .filter(|_| !self.cow_backed)
            .map(|b| b.hot_pool_rows)
    }

    fn reset_bounded_hot_pool(
        &self,
        stream: &DeviceStream,
        state: &State,
        bounded: &BoundedHotExec,
    ) -> Result<(), EngError> {
        bounded.cold_ping_pong.borrow_mut().drain_pending()?;
        bounded.stage_copy_stream.synchronize()?;
        if let Some(ha) = &bounded.host_attn {
            ha.borrow_mut().drain_pending()?;
        }
        if let Some(sparse) = &self.sparse {
            sparse.note_restore(0);
        }
        self.invalidate_all_reuse();
        self.force_adaptive_next.set(true);
        let bt = self.config.block_tokens;
        let logical_rows = *self.logical_rows.borrow();
        let full_blocks = logical_rows.div_ceil(bt.max(1));
        let hot_plane_bytes =
            plane_bytes(bounded.hot_pool_rows, self.heads_kv, self.head_dim, true);
        let n_slots = self.stages.borrow().len();
        for slot in 0..n_slots {
            let cache = state.cache(slot)?;
            cache.k.zero_at(stream, 0, hot_plane_bytes)?;
            cache.v.zero_at(stream, 0, hot_plane_bytes)?;
        }
        let fresh_slots = (0..n_slots)
            .map(|_| {
                CompactSlot::new(
                    full_blocks,
                    bounded.hot_pool_blocks,
                    bt,
                    self.heads_kv,
                    self.head_dim,
                )
            })
            .collect::<Vec<CompactSlot>>();
        // The fresh table belongs to the active session, whose mapping lives in the executor's
        // own fields: `select_session` removes a session from `exec_sessions` when it becomes
        // active, so no parked entry names the active id.
        *self.compact.borrow_mut() = Some(fresh_slots);
        Ok(())
    }

    fn prealloc_full_planes(
        &self,
        ctx: &CudaContext,
        n_slots: usize,
    ) -> Result<Vec<(DeviceBuffer, DeviceBuffer)>, EngError> {
        let full_plane_bytes =
            plane_bytes(self.full_cache_rows, self.heads_kv, self.head_dim, true);
        let mut out = Vec::with_capacity(n_slots);
        for _ in 0..n_slots {
            let k_full = ctx.allocate(full_plane_bytes)?;
            let v_full = ctx.allocate(full_plane_bytes)?;
            out.push((k_full, v_full));
        }
        Ok(out)
    }

    fn basis_for_block(&self, block_idx: usize, prev_entry: Option<&BlockChainEntry>) -> [u8; 32] {
        if block_idx == 0 {
            *self.initial_recurrent_basis.borrow()
        } else if let Some(prev) = prev_entry {
            advance_recurrent_basis(prev.recurrent_basis, prev.rolling_digest, self.delta_slots)
        } else {
            *self.initial_recurrent_basis.borrow()
        }
    }

    pub(crate) fn mode(&self) -> DormantMode {
        self.config.mode
    }

    pub(crate) fn active_session_id(&self) -> u64 {
        self.active_session_id.get()
    }

    pub(crate) fn root_session_guard(self: &Rc<Self>) -> DormantSessionGuard {
        DormantSessionGuard {
            exec: Rc::clone(self),
            session_id: 0,
        }
    }

    /// Builds the mapping one session parks while another session is active. Its table carries
    /// the executor's capacity blocks. Its reuse caches mirror the executor's active table, so an
    /// installed table keeps the slot indexing the dispatch paths use.
    fn new_session_mapping(&self) -> SessionMapping {
        let n_slots = self.stages.borrow().len();
        let compact = session_compact_tables(&SessionTableSpec {
            capacity_rows: self.full_cache_rows,
            block_tokens: self.config.block_tokens,
            hot_pool_blocks: self
                .bounded
                .as_ref()
                .filter(|_| !self.cow_backed)
                .map(|b| b.hot_pool_blocks),
            heads_kv: self.heads_kv,
            head_dim: self.head_dim,
            n_slots,
        });
        let reuse = {
            let active = self.reuse.borrow();
            (0..active.len())
                .map(|slot| SlotReuseCache {
                    valid: false,
                    cached_cand_hi: 0,
                    gpu_written_up_to: 0,
                    steps_since_select: 0,
                    mid_phys: active[slot]
                        .mid_phys
                        .iter()
                        .map(|v| Vec::with_capacity(v.capacity()))
                        .collect(),
                })
                .collect()
        };
        SessionMapping {
            compact,
            reuse,
            logical_rows: self.full_cache_rows,
        }
    }

    pub(crate) fn new_session_guard(self: &Rc<Self>) -> Result<DormantSessionGuard, EngError> {
        self.check_latched()?;
        let sid = self.next_session_id.get();
        self.next_session_id.set(
            sid.checked_add(1)
                .ok_or_else(|| bad_request("dormant session id counter exhausted"))?,
        );
        let ns = self.prefix_chain.borrow().namespace();
        let chain = RollingPrefixChain::new(ns, self.config.block_tokens)?;
        {
            let mut stages = self.stages.borrow_mut();
            for (idx, stage) in stages.iter_mut().enumerate() {
                if let Err(err) = stage.create_session(sid) {
                    for prev in stages.iter_mut().take(idx) {
                        prev.release_session(sid);
                    }
                    return Err(err);
                }
            }
        }
        let mapping = self.new_session_mapping();
        self.exec_sessions.borrow_mut().insert(
            sid,
            ExecSessionState {
                prefix_chain: chain,
                initial_recurrent_basis: gdn_zero_basis(),
                explicit_token_range: (0, 0),
                pending_running_reset: false,
                compact: mapping.compact,
                reuse: mapping.reuse,
                logical_rows: mapping.logical_rows,
            },
        );
        Ok(DormantSessionGuard {
            exec: Rc::clone(self),
            session_id: sid,
        })
    }

    #[cfg(unix)]
    fn flush_prefetch_side_effects(&self, rt: &mut DormantPrefetchRuntime) {
        let stats = rt.backend.take_pending_stats();
        let failures = rt.backend.take_pending_failures();
        if stats.is_empty() && failures.is_empty() {
            return;
        }
        let mut stages = self.stages.borrow_mut();
        for (layer, layer_stats) in stats {
            if let Some(stage) = stages.get_mut(layer) {
                stage.commit_cold_wave_stats(&layer_stats);
            }
        }
        for failure in failures {
            if let Some(stage) = stages.get_mut(failure.target_layer) {
                stage.purge_failed_nvme_plan(&failure.plan, failure.bad_cids);
            }
        }
    }

    #[cfg(unix)]
    fn drain_layer_ahead_prefetch(&self) -> Result<(), EngError> {
        let Some(rt_cell) = &self.prefetch else {
            return Ok(());
        };
        let mut rt_guard = rt_cell.borrow_mut();
        let rt = &mut *rt_guard;
        let res = rt.prefetcher.drain_all(&mut rt.backend);
        rt.backend.clear_completed();
        self.flush_prefetch_side_effects(rt);
        res.map(|_| ())
    }

    #[cfg(unix)]
    fn complete_layer_ahead_prefetch(
        &self,
        layer: usize,
        cold_blocks: &[(usize, ChunkId)],
    ) -> Result<super::dormant_stage::PrefetchedBlocksMap, EngError> {
        let Some(rt_cell) = &self.prefetch else {
            return Ok(HashMap::new());
        };
        let exact_missing: Vec<(usize, ChunkId)> = {
            let stages = self.stages.borrow();
            let stage = &stages[layer];
            cold_blocks
                .iter()
                .copied()
                .filter(|&(b, cid)| !stage.is_ram_resident(b, cid))
                .collect()
        };
        let mut rt_guard = rt_cell.borrow_mut();
        let rt = &mut *rt_guard;
        let res = rt.prefetcher.complete_and_bind_into(
            &mut rt.backend,
            layer,
            &exact_missing,
            &mut rt.scratch,
        );
        self.flush_prefetch_side_effects(rt);
        res?;
        Ok(rt.backend.take_completed_blocks(layer))
    }

    #[cfg(unix)]
    fn submit_next_layer_prefetch(
        &self,
        current_layer: usize,
        visible_keys: usize,
    ) -> Result<(), EngError> {
        let Some(rt_cell) = &self.prefetch else {
            return Ok(());
        };
        let next_layer = current_layer.saturating_add(1);
        let num_layers = self.stages.borrow().len();
        if next_layer >= num_layers {
            return Ok(());
        }
        let bt = self.config.block_tokens;
        let num_blocks = visible_keys.div_ceil(bt);
        let picked_blocks: Vec<usize> = {
            let compact = self.compact.borrow();
            let Some(slots) = compact.as_ref() else {
                return Ok(());
            };
            let cs = &slots[next_layer];
            let chain = self.prefix_chain.borrow();
            let stages = self.stages.borrow();
            let stage = &stages[next_layer];
            let Some(spill) = stage.nvme_spill() else {
                return Ok(());
            };
            let tracker = stage.tracker();
            let mut picks = Vec::new();
            for b in 0..num_blocks {
                if cs.phys_of(b).is_some() {
                    continue;
                }
                let Some((cid, _)) = chain.id_and_version(b, next_layer) else {
                    continue;
                };
                if matches!(tracker.residency(b), Some(crate::sched::dormant_recall::BlockResidency::CappedStub { chunk_id }) if chunk_id == cid)
                    && spill.contains(b, cid)
                {
                    picks.push(b);
                }
            }
            picks
        };
        if picked_blocks.is_empty() {
            return Ok(());
        }
        let mut rt_guard = rt_cell.borrow_mut();
        let rt = &mut *rt_guard;
        let has_plan = {
            let stages = self.stages.borrow();
            let stage = &stages[next_layer];
            rt.prefetcher.select_ahead_into(
                current_layer,
                num_layers,
                stage.tracker(),
                &picked_blocks,
                |b, cid| stage.is_ram_resident(b, cid),
                &mut rt.scratch,
            )?
        };
        if !has_plan || rt.scratch.plan.nvme_misses.is_empty() {
            return Ok(());
        }
        let (handle, budget, plan) = {
            let stages = self.stages.borrow();
            let Some(spill) = stages[next_layer].nvme_spill() else {
                return Ok(());
            };
            let plan = spill.prepare_blocks_batch(&rt.scratch.plan.nvme_misses);
            if plan.meta_by_req().len() != rt.scratch.plan.nvme_misses.len() {
                return Ok(());
            }
            let handle = match rt.backend.cached_handle(next_layer) {
                Some(h) => h,
                None => {
                    let h = spill.try_clone_read_handle()?;
                    rt.backend.cache_handle(next_layer, h.clone());
                    h
                }
            };
            (handle, spill.shared_budget_arc(), plan)
        };
        rt.backend
            .stage_layer_plan(next_layer, handle, budget, plan)?;
        if let Err(err) = rt
            .prefetcher
            .submit_missing_from_scratch(&mut rt.backend, &rt.scratch)
        {
            rt.backend.clear_staged_submit();
            return Err(err);
        }
        Ok(())
    }

    pub(crate) fn select_session(
        &self,
        session_id: u64,
        stream: &DeviceStream,
    ) -> Result<(), EngError> {
        self.check_latched()?;
        let prev_sid = self.active_session_id.get();
        if session_id == prev_sid {
            // The id already installed exchanges nothing: the mapping, the stages and the events
            // they recorded stay as they are, so there is no stage switch for the settle to
            // order. Fencing here would put a cross-stream wait on every same-id call, including
            // the calls that run inside a capture.
            return Ok(());
        }
        // The staging is executor-wide, so the outgoing session's transfers and kernels have to be
        // settled before any stage switches. This runs ahead of every mutation of this function,
        // so a failed settle leaves the previous session installed. The settle fences `stream`
        // and re-records the stage events on it, so every wait left after this point either
        // follows a record of its own flow or is ordered behind the switch fence.
        self.settle_for_session_switch(stream)?;
        #[cfg(unix)]
        self.drain_layer_ahead_prefetch()?;
        let mut next_exec = self
            .exec_sessions
            .borrow_mut()
            .remove(&session_id)
            .ok_or_else(|| bad_request(format!("unknown dormant session_id {session_id}")))?;
        {
            let mut stages = self.stages.borrow_mut();
            for (idx, stage) in stages.iter_mut().enumerate() {
                if let Err(err) = stage.switch_session(session_id) {
                    for prev in stages.iter_mut().take(idx) {
                        let _ = prev.switch_session(prev_sid);
                    }
                    self.exec_sessions
                        .borrow_mut()
                        .insert(session_id, next_exec);
                    return Err(err);
                }
            }
        }
        // The compact mapping is per session: install the incoming session's table and park the
        // outgoing one, so the incoming session never reads or allocates through the outgoing
        // session's table.
        let mut active = SessionMapping {
            compact: self.compact.borrow_mut().take(),
            reuse: std::mem::take(&mut *self.reuse.borrow_mut()),
            logical_rows: *self.logical_rows.borrow(),
        };
        let outgoing = active.swap_with(SessionMapping {
            compact: next_exec.compact.take(),
            reuse: std::mem::take(&mut next_exec.reuse),
            logical_rows: next_exec.logical_rows,
        });
        *self.compact.borrow_mut() = active.compact;
        *self.reuse.borrow_mut() = active.reuse;
        *self.logical_rows.borrow_mut() = active.logical_rows;
        let prev_exec = ExecSessionState {
            prefix_chain: std::mem::replace(
                &mut *self.prefix_chain.borrow_mut(),
                next_exec.prefix_chain,
            ),
            initial_recurrent_basis: std::mem::replace(
                &mut *self.initial_recurrent_basis.borrow_mut(),
                next_exec.initial_recurrent_basis,
            ),
            explicit_token_range: self
                .explicit_token_range
                .replace(next_exec.explicit_token_range),
            pending_running_reset: self
                .pending_running_reset
                .replace(next_exec.pending_running_reset),
            compact: outgoing.compact,
            reuse: outgoing.reuse,
            logical_rows: outgoing.logical_rows,
        };
        self.exec_sessions.borrow_mut().insert(prev_sid, prev_exec);
        self.active_session_id.set(session_id);
        self.invalidate_all_reuse();
        self.force_adaptive_next.set(true);
        Ok(())
    }

    /// Releases `session_id`'s per-session executor and stage state.
    ///
    /// The release always runs. The drain error is returned afterwards, so a caller that can
    /// report a fault never loses it. The session's state is never left behind.
    pub(crate) fn release_session(&self, session_id: u64) -> Result<(), EngError> {
        #[cfg(unix)]
        let drain_res = self.drain_layer_ahead_prefetch();
        #[cfg(not(unix))]
        let drain_res: Result<(), EngError> = Ok(());
        if session_id == self.active_session_id.get() {
            self.prefix_chain.borrow_mut().reset();
            *self.initial_recurrent_basis.borrow_mut() = gdn_zero_basis();
            self.explicit_token_range.set((0, 0));
            self.pending_running_reset.set(false);
            // The compact table belongs to the released session. Left installed, the next switch
            // parks it under the released id, so it is dropped here. Every executor that holds a
            // compact table builds it for a bounded hot pool, so a dense executor drops nothing.
            // `logical_rows` is the executor's capacity and stays.
            let _ = self.compact.borrow_mut().take();
            // The reuse records are indexed by slot on every executor, so they are cleared in
            // place: one invalid record per slot stays, and no session content survives.
            for record in self.reuse.borrow_mut().iter_mut() {
                record.valid = false;
                record.cached_cand_hi = 0;
                record.gpu_written_up_to = 0;
                record.steps_since_select = 0;
                for mid in record.mid_phys.iter_mut() {
                    mid.clear();
                }
            }
        } else {
            self.exec_sessions.borrow_mut().remove(&session_id);
        }
        for stage in self.stages.borrow_mut().iter_mut() {
            stage.release_session(session_id);
        }
        drain_res
    }

    /// Replaces the namespace for this executor, clearing staged caches so old-namespace blocks
    /// can never be matched or restored under the new model/tokenizer/adapter/tenant identity.
    pub(crate) fn set_namespace(&self, ns: CausalChunkNamespace) -> Result<(), EngError> {
        if self.prefix_chain.borrow().namespace() == ns {
            return Ok(());
        }
        // A latched executor takes no new namespace: every later step would refuse it.
        self.check_latched()?;
        #[cfg(unix)]
        self.drain_layer_ahead_prefetch()?;
        self.prefix_chain.borrow_mut().set_namespace(ns);
        for sess in self.exec_sessions.borrow_mut().values_mut() {
            sess.prefix_chain.set_namespace(ns);
        }
        self.explicit_token_range.set((0, 0));
        self.invalidate_all_reuse();
        for stage in self.stages.borrow_mut().iter_mut() {
            stage.reset()?;
        }
        self.sync_nvme_resource_ledger();
        Ok(())
    }

    /// Sets the starting recurrent-state basis (e.g., an imported checkpoint/snapshot digest).
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn set_recurrent_basis(&self, basis: [u8; 32]) {
        *self.initial_recurrent_basis.borrow_mut() = basis;
    }

    #[cfg(test)]
    pub(crate) fn chain_block_id(
        &self,
        block_idx: usize,
        layer_slot: usize,
    ) -> Option<(ChunkId, u64)> {
        self.prefix_chain
            .borrow()
            .id_and_version(block_idx, layer_slot)
    }

    #[cfg(test)]
    pub(crate) fn peer_pool(&self) -> Option<&Rc<SharedPeerPool>> {
        self._peer_pool.as_ref()
    }

    pub(crate) fn block_tokens(&self) -> usize {
        self.config.block_tokens
    }

    pub(crate) fn committed_tokens(&self) -> usize {
        self.prefix_chain.borrow().committed_tokens()
    }

    pub(crate) fn commit_verify_window(
        &self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        state: &mut State,
        base_pos: usize,
        kept_rows: usize,
        window_len: usize,
    ) -> Result<(), EngError> {
        let committed_rows = base_pos + kept_rows;
        if kept_rows < window_len && self.committed_tokens() > committed_rows {
            self.put_back(ctx, stream, state, committed_rows)?;
        }
        if kept_rows > 0 {
            self.seal_prefill(ctx, stream, state, base_pos, kept_rows)?;
        }
        Ok(())
    }

    fn write_chain_atoms(&self, p0: usize, atoms: &[SequenceAtom]) -> Result<(), EngError> {
        let dirty = {
            let initial_basis = *self.initial_recurrent_basis.borrow();
            let delta_slots = self.delta_slots;
            self.prefix_chain
                .borrow_mut()
                .write_atoms_at(p0, atoms, |b, prev| {
                    if b == 0 {
                        initial_basis
                    } else if let Some(prev) = prev {
                        advance_recurrent_basis(
                            prev.recurrent_basis,
                            prev.rolling_digest,
                            delta_slots,
                        )
                    } else {
                        initial_basis
                    }
                })?
        };
        if !dirty.is_empty() {
            let mut stages = self.stages.borrow_mut();
            for stage in stages.iter_mut() {
                for &b in &dirty {
                    stage.invalidate_block(b);
                }
            }
        }
        Ok(())
    }

    fn handle_pending_running_reset_at_zero(
        &self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        state: &mut State,
    ) -> Result<(), EngError> {
        // A latched executor writes no plane, no table and no chain.
        self.check_latched()?;
        if !self.pending_running_reset.get() {
            return Ok(());
        }
        if !self.cow_backed
            && let Some(bounded) = &self.bounded
        {
            self.reset_bounded_hot_pool(stream, state, bounded)?;
        } else if !self.cow_backed && self.compact.borrow().is_some() {
            let full_plane_bytes =
                plane_bytes(self.full_cache_rows, self.heads_kv, self.head_dim, true);
            let n_slots = self.stages.borrow().len();
            let full_bufs = self.prealloc_full_planes(ctx, n_slots)?;
            for (k_full, v_full) in &full_bufs {
                k_full.zero_at(stream, 0, full_plane_bytes)?;
                v_full.zero_at(stream, 0, full_plane_bytes)?;
            }
            stream.synchronize()?;
            let _ = self.compact.borrow_mut().take();
            for (slot, (k_full, v_full)) in full_bufs.into_iter().enumerate() {
                state.replace_attend_cache(slot, k_full, v_full, self.full_cache_rows)?;
            }
        }
        self.pending_running_reset.set(false);
        self.invalidate_all_reuse();
        if let Some(sparse) = &self.sparse {
            sparse.note_restore(0);
            sparse.reset_bounds_from(ctx, stream, 0)?;
        }
        self.explicit_token_range.set((0, 0));
        *self.initial_recurrent_basis.borrow_mut() = gdn_zero_basis();
        self.prefix_chain.borrow_mut().reset();
        for stage in self.stages.borrow_mut().iter_mut() {
            stage.reset()?;
        }
        self.sync_nvme_resource_ledger();
        Ok(())
    }

    /// Records explicit real token ids `[p0 .. p0 + tokens.len())` into [`RollingPrefixChain`],
    /// invalidating any dirty parked block entries before device execution.
    pub(crate) fn note_tokens(
        &self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        state: &mut State,
        p0: usize,
        tokens: &[u32],
    ) -> Result<(), EngError> {
        // A latched executor records no chain atom and resets no plane.
        self.check_latched()?;
        if p0 == 0 {
            self.handle_pending_running_reset_at_zero(ctx, stream, state)?;
        }
        let atoms: Vec<SequenceAtom> = tokens.iter().copied().map(SequenceAtom::TokenId).collect();
        self.write_chain_atoms(p0, &atoms)?;
        self.explicit_token_range
            .set((p0, p0.saturating_add(tokens.len())));
        Ok(())
    }

    /// Records prefill token ids. For `tokens` equal to `None` without a prior
    /// [`Self::note_tokens`] call for `[p0 .. p0 + rows)`, records SHA-256 raw-embedding
    /// digests instead.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_prefill_tokens(
        &self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        state: &mut State,
        p0: usize,
        tokens: Option<&[u32]>,
        embed_rows: &[f32],
        hidden: usize,
    ) -> Result<(), EngError> {
        // A latched executor records no chain atom and resets no plane.
        self.check_latched()?;
        let rows = embed_rows.len() / hidden;
        if tokens.is_none()
            && self.explicit_token_range.replace((0, 0)) == (p0, p0.saturating_add(rows))
        {
            return Ok(());
        }
        if p0 == 0 {
            self.handle_pending_running_reset_at_zero(ctx, stream, state)?;
        }
        let atoms: Vec<SequenceAtom> = match tokens {
            Some(toks) => toks.iter().copied().map(SequenceAtom::TokenId).collect(),
            None => embed_rows
                .chunks_exact(hidden)
                .map(|row| SequenceAtom::RawEmbedDigest(raw_embed_digest(row)))
                .collect(),
        };
        self.write_chain_atoms(p0, &atoms)
    }

    /// Records one decode token id. For `token` equal to `None` without a prior
    /// [`Self::note_tokens`] call for `pos`, records a SHA-256 raw-embedding digest instead.
    pub(crate) fn record_decode_token(
        &self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        state: &mut State,
        pos: usize,
        token: Option<u32>,
        embed_row: &[f32],
    ) -> Result<(), EngError> {
        // A latched executor records no chain atom and resets no plane.
        self.check_latched()?;
        if token.is_none()
            && self.explicit_token_range.replace((0, 0)) == (pos, pos.saturating_add(1))
        {
            return Ok(());
        }
        if pos == 0 {
            self.handle_pending_running_reset_at_zero(ctx, stream, state)?;
        }
        let atom = match token {
            Some(tok) => SequenceAtom::TokenId(tok),
            None => SequenceAtom::RawEmbedDigest(raw_embed_digest(embed_row)),
        };
        self.write_chain_atoms(pos, &[atom])
    }

    pub(crate) fn note_prefill_chunk(&self, p0: usize, rows: usize) -> Result<(), EngError> {
        // A latched executor records no chunk counter.
        self.check_latched()?;
        if let Some(sparse) = &self.sparse {
            sparse.note_prefill(p0, rows);
        }
        Ok(())
    }

    /// Runs on `cache.slot` for an allocated `SparseExec`. For enabled block sketches, calls
    /// `sparse_block_sketch_append_chunk_fused`. Otherwise calls `sparse_sketch_chunk`.
    pub(crate) fn sketch_chunk(
        &self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        slot: usize,
        k_rows: DeviceRange<'_>,
        p0: usize,
        n: usize,
    ) -> Result<(), EngError> {
        // The chunk preparation in `rows` calls this directly, so it is not reached only through
        // an entry point that asks the latch: a latched executor writes no sketch.
        self.check_latched()?;
        let Some(sparse) = &self.sparse else {
            return Ok(());
        };
        let Some(plane_idx) = sparse.plane_of(slot) else {
            return Err(bad_request(format!("attention slot {slot} out of range")));
        };
        if sparse.block_only_enabled() {
            ctx.sparse_block_sketch_append_chunk(
                stream,
                BlockSketchAppendShape {
                    rows: n,
                    n_kv_head: self.heads_kv,
                    head_dim: self.head_dim,
                    rank: self.config.rank,
                    cells: self.full_cache_rows,
                    block_tokens: sparse.sketch_block_tokens(),
                    blocks: sparse.sketch_blocks(),
                },
                BlockSketchAppendData {
                    k: k_rows,
                    basis: sparse.basis_range()?,
                    bounds: sparse.block_bounds_plane(plane_idx)?,
                },
                p0,
            )?;
        } else if sparse.block_sketch_enabled() {
            ctx.sparse_block_sketch_append_chunk_fused(
                stream,
                BlockSketchAppendShape {
                    rows: n,
                    n_kv_head: self.heads_kv,
                    head_dim: self.head_dim,
                    rank: self.config.rank,
                    cells: self.full_cache_rows,
                    block_tokens: sparse.sketch_block_tokens(),
                    blocks: sparse.sketch_blocks(),
                },
                BlockSketchAppendFusedData {
                    k: k_rows,
                    basis: sparse.basis_range()?,
                    sketch: sparse.sketch_plane(plane_idx)?,
                    bounds: sparse.block_bounds_plane(plane_idx)?,
                },
                p0,
            )?;
        } else {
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
                    basis: sparse.basis_range()?,
                    sketch: sparse.sketch_plane(plane_idx)?,
                },
                p0,
            )?;
        }
        Ok(())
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
        cache_rows: usize,
        p0: usize,
        n: usize,
    ) -> Result<(), EngError> {
        // The chunk preparation in `rows` calls this directly, so it is not reached only through
        // an entry point that asks the latch: a latched executor restores no block.
        self.check_latched()?;
        let visible_keys = p0 + n;
        // This path carries no state, so it reads the scale base from the planes it was handed.
        self.ensure_hot_through(ctx, stream, slot, k, v, cache_rows, visible_keys, false)
    }

    /// Restores any `CappedStub` blocks overlapping `[0..visible_keys)` across every attention
    /// layer of `state` (used before `grow_part`, `export_snapshot`, and batched `step_window_sub`).
    pub(crate) fn ensure_hot_through_state(
        &self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        state: &State,
        visible_keys: usize,
    ) -> Result<(), EngError> {
        self.check_latched()?;
        if self.cow_backed {
            return Ok(());
        }
        if self.is_compacted() {
            return Err(bad_request(
                "cannot recall logical state blocks while dormant KV pool is compacted",
            ));
        }
        let n_slots = self.stages.borrow().len();
        for slot in 0..n_slots {
            let cache = state.cache(slot)?;
            self.ensure_hot_through(
                ctx,
                stream,
                slot,
                cache.k,
                cache.v,
                cache.rows,
                visible_keys,
                state.bounded_kv_rows().is_some(),
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn ensure_hot_through(
        &self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        slot: usize,
        k: &DeviceBuffer,
        v: &DeviceBuffer,
        cache_rows: usize,
        visible_keys: usize,
        bounded_kv: bool,
    ) -> Result<(), EngError> {
        let mut stages = self.stages.borrow_mut();
        let stage = stages
            .get_mut(slot)
            .ok_or_else(|| bad_request(format!("attention slot {slot} out of range")))?;
        if stage.tracker().capped_blocks() == 0 {
            if visible_keys > 0 && stage.tracker().num_blocks() > 0 {
                self.telemetry.borrow_mut().zero_fault_visits += 1;
            }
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
            if visible_keys > 0 {
                self.telemetry.borrow_mut().zero_fault_visits += 1;
            }
            return Ok(());
        }
        // The bounded append and dispatch paths read their scale base from the compact mapping, so
        // this reader takes the same base for a state whose planes are bounded to that pool. A
        // state the pool does not bound carries its own planes, and its scale base is the one its
        // own physical rows give.
        let pool_scales_offset = if bounded_kv {
            self.compact
                .borrow()
                .as_ref()
                .and_then(|slots| slots.get(slot).map(|cs| cs.scales_offset))
        } else {
            None
        };
        let scales_offset = pool_scales_offset
            .unwrap_or_else(|| plane_scales_offset(cache_rows, self.heads_kv, self.head_dim));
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
        let chain = self.prefix_chain.borrow();
        let stats = stage.execute_plan_at_versioned(
            ctx,
            stream,
            &planes,
            cache_rows,
            committed.min(visible_keys.max(need_blocks)),
            &plan,
            |b| b,
            |b| b,
            |b| chain.block(b).map_or(1, |e| e.version),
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

    /// Handles an entire `At::Row` Q8 attention visit for active dormant recall.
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
        has_gate: bool,
        proj: DeviceRange<'_>,
        norms: Option<(DeviceRange<'_>, DeviceRange<'_>)>,
        inv_freq: Option<DeviceRange<'_>>,
        query: DeviceRange<'_>,
        part: &DeviceBuffer,
        attended: DeviceRange<'_>,
        pos_word: DeviceRange<'_>,
        kv_len_word: DeviceRange<'_>,
        status_word: DeviceRange<'_>,
    ) -> Result<(), EngError> {
        let (hq, hkv, hd) = (dims.heads, dims.kv_heads, dims.head_dim);
        if !q8_cfg.kv_transform.is_none() {
            return Err(bad_request(format!(
                "dormant recall does not support KV transform {}",
                q8_cfg.kv_transform.tag()
            )));
        }
        let rope = RopeParams {
            eps: dims.eps,
            rope_base: dims.freq_base,
        };
        let k_rows = q8_cfg.k_rows.range(0, n * hkv * hd * 4)?;
        let v_rows = q8_cfg.v_rows.range(0, n * hkv * hd * 4)?;
        let prep_rows = if self.is_compacted() {
            self.full_cache_rows
        } else {
            cache.rows
        };
        io.ctx.attn_prep_rows(
            io.stream,
            AttnPrepRowsCall {
                shape: AttnPrepShape {
                    m: n,
                    n_head: hq,
                    n_kv_head: hkv,
                    head_dim: hd,
                    n_rot: dims.rot_dims,
                    has_gate,
                    slot: SlotMode::Position,
                    rows: prep_rows,
                    ld,
                },
                rope,
                admit_pos: 0,
                proj,
                norms,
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
        if let Some(bounded) = &self.bounded {
            let (hot_cells, hot_scales_offset) = compact_cells
                .ok_or_else(|| bad_request("bounded hot pool missing compact slot table"))?;
            self.append_bounded_hot_row(
                io,
                dims,
                cache,
                bounded,
                BoundedAppendParams {
                    hot_cells,
                    hot_scales_offset,
                    n,
                    p0,
                    k_rows,
                    v_rows,
                    pos_word,
                    status_word,
                },
            )?;
            self.append_sparse_sketch(
                io,
                dims,
                SparseSketchRow {
                    slot: cache.slot,
                    n,
                    k_rows,
                    pos_word,
                    status_word,
                },
            )?;
            return self.dispatch_bounded_row(
                io,
                dims,
                cache,
                bounded,
                BoundedDispatchArgs {
                    ld,
                    n,
                    p0,
                    has_gate,
                    query,
                    proj,
                    part,
                    attended,
                    pos_word,
                    kv_len_word,
                    status_word,
                },
            );
        }
        self.append_nonbounded_row(
            io,
            dims,
            cache,
            NonboundedAppendParams {
                compact_cells,
                n,
                p0,
                k_rows,
                v_rows,
                pos_word,
                status_word,
            },
        )?;
        self.append_sparse_sketch(
            io,
            dims,
            SparseSketchRow {
                slot: cache.slot,
                n,
                k_rows,
                pos_word,
                status_word,
            },
        )?;

        if n > 1 {
            return self.ensure_hot_and_dense_decode(
                io,
                dims,
                cache,
                HotDenseArgs {
                    ld,
                    n,
                    up_to: p0 + n,
                    has_gate,
                    query,
                    proj,
                    part,
                    attended,
                    kv_len_word,
                },
            );
        }

        let visible_keys = p0 + 1;
        let dense_cutoff = self.config.sink + self.config.recent + *self.current_top_k.borrow();
        if !self.is_compacted() && visible_keys <= dense_cutoff {
            return self.ensure_hot_and_dense_decode(
                io,
                dims,
                cache,
                HotDenseArgs {
                    ld,
                    n: 1,
                    up_to: visible_keys,
                    has_gate,
                    query,
                    proj,
                    part,
                    attended,
                    kv_len_word,
                },
            );
        }

        match self.config.mode {
            DormantMode::Exact => self.ensure_hot_and_dense_decode(
                io,
                dims,
                cache,
                HotDenseArgs {
                    ld,
                    n: 1,
                    up_to: visible_keys,
                    has_gate,
                    query,
                    proj,
                    part,
                    attended,
                    kv_len_word,
                },
            ),
            DormantMode::Sparse => {
                if self.is_compacted() && visible_keys <= self.config.sink + self.config.recent {
                    return Err(bad_request(format!(
                        "compacted sparse decode requires visible_keys ({visible_keys}) > sink + recent ({})",
                        self.config.sink + self.config.recent
                    )));
                }
                let sparse = self
                    .sparse
                    .as_ref()
                    .ok_or_else(|| bad_request("sparse executor unavailable"))?;
                if !sparse.sketch_covers(p0) {
                    if self.is_compacted() {
                        return Err(bad_request(format!(
                            "sketch prefix does not cover position {p0} while compacted"
                        )));
                    }
                    return self.ensure_hot_and_dense_decode(
                        io,
                        dims,
                        cache,
                        HotDenseArgs {
                            ld,
                            n: 1,
                            up_to: visible_keys,
                            has_gate,
                            query,
                            proj,
                            part,
                            attended,
                            kv_len_word,
                        },
                    );
                }
                self.launch_sparse_decode(
                    io,
                    dims,
                    cache,
                    p0,
                    has_gate,
                    query,
                    proj,
                    part,
                    attended,
                    [pos_word, kv_len_word, status_word],
                )
            }
        }
    }

    fn dispatch_bounded_row(
        &self,
        io: &StepIo<'_, Cuda>,
        dims: Dims,
        cache: Cache<'_, Cuda>,
        bounded: &BoundedHotExec,
        args: BoundedDispatchArgs<'_>,
    ) -> Result<(), EngError> {
        let visible_end = args.p0 + args.n;
        if self.is_linear_hot_prefix(cache.slot, visible_end) {
            return self.launch_dense_q8_decode(
                io,
                dims,
                cache,
                args.ld,
                args.n,
                args.has_gate,
                args.query,
                args.proj,
                args.part,
                args.attended,
                args.kv_len_word,
            );
        }
        if args.n == 1
            && self.config.mode == DormantMode::Sparse
            && let Some(sparse) = &self.sparse
            && sparse.sketch_covers(args.p0)
            && visible_end > self.config.sink + self.config.recent
        {
            return self.launch_sparse_decode(
                io,
                dims,
                cache,
                args.p0,
                args.has_gate,
                args.query,
                args.proj,
                args.part,
                args.attended,
                [args.pos_word, args.kv_len_word, args.status_word],
            );
        }
        self.run_bounded_paged_attention(
            io,
            dims,
            cache,
            bounded,
            args.ld,
            args.n,
            args.p0,
            args.has_gate,
            args.proj,
            args.query,
            args.attended,
        )
    }

    fn ensure_hot_and_dense_decode(
        &self,
        io: &StepIo<'_, Cuda>,
        dims: Dims,
        cache: Cache<'_, Cuda>,
        args: HotDenseArgs<'_>,
    ) -> Result<(), EngError> {
        // This path carries no state, so it reads the scale base from the planes it was handed.
        self.ensure_hot_through(
            io.ctx, io.stream, cache.slot, cache.k, cache.v, cache.rows, args.up_to, false,
        )?;
        self.launch_dense_q8_decode(
            io,
            dims,
            cache,
            args.ld,
            args.n,
            args.has_gate,
            args.query,
            args.proj,
            args.part,
            args.attended,
            args.kv_len_word,
        )
    }

    fn append_bounded_hot_row(
        &self,
        io: &StepIo<'_, Cuda>,
        dims: Dims,
        cache: Cache<'_, Cuda>,
        bounded: &BoundedHotExec,
        params: BoundedAppendParams<'_>,
    ) -> Result<(), EngError> {
        let (hkv, hd) = (dims.kv_heads, dims.head_dim);
        if params.n != 1 {
            return self.append_chunk_into_bounded_hot_pool(
                io.ctx,
                io.stream,
                cache,
                params.hot_cells,
                params.hot_scales_offset,
                params.p0,
                params.n,
                params.k_rows,
                params.v_rows,
            );
        }
        let bt = self.config.block_tokens;
        let logical_block = params.p0 / bt;
        let code_bytes = params.hot_cells * hkv * hd;
        let scale_bytes = params.hot_cells * hkv * (hd / 32) * 2;
        let linear_hot_append = params.p0 < params.hot_cells
            && !self.has_any_cold_blocks()
            && self.is_linear_hot_prefix(cache.slot, params.p0)
            && self
                .compact
                .borrow()
                .as_ref()
                .and_then(|v| v.get(cache.slot))
                .is_some_and(|cs| cs.can_claim_linear_phys(logical_block));
        let append_pos = if linear_hot_append {
            // Claim `logical_block -> phys == logical_block` explicitly (immune to LIFO
            // `free_phys` order after `put_back`) without any host-to-device `phys_pos`
            // write so CUDA Graph capture & replay stay sound while `0` blocks are cold.
            let claimed = {
                let mut compact = self.compact.borrow_mut();
                compact
                    .as_mut()
                    .and_then(|v| v.get_mut(cache.slot))
                    .is_some_and(|cs| cs.claim_linear_phys(logical_block))
            };
            if !claimed {
                return Err(EngError::Checkpoint(format!(
                    "bounded hot pool failed to claim linear physical block {logical_block}"
                )));
            }
            self.stages.borrow_mut()[cache.slot]
                .tracker_mut()
                .ensure_hot_block(logical_block, params.p0 + 1);
            params.pos_word
        } else {
            let phys_pos = self.ensure_append_slot_compacted_excluding(
                io.ctx,
                io.stream,
                cache.slot,
                cache.k,
                cache.v,
                params.p0,
                params.p0 + 1,
                Some((logical_block, logical_block)),
            )?;
            bounded.phys_pos_buf.write_at_enqueue(
                io.stream,
                0,
                &(phys_pos as i32).to_le_bytes(),
            )?;
            bounded.phys_pos_buf.range(0, 4)?
        };
        io.ctx.kv8_append(
            io.stream,
            Kv8Shape::linear(1, hkv, hd, params.hot_cells, Kv8CodeScale::StoredHalf),
            Kv8Data {
                k: params.k_rows,
                v: params.v_rows,
                k_codes: cache.k.range(0, code_bytes)?,
                k_scales: cache.k.range(params.hot_scales_offset, scale_bytes)?,
                v_codes: cache.v.range(0, code_bytes)?,
                v_scales: cache.v.range(params.hot_scales_offset, scale_bytes)?,
            },
            append_pos,
            params.status_word,
        )
    }

    fn append_nonbounded_row(
        &self,
        io: &StepIo<'_, Cuda>,
        dims: Dims,
        cache: Cache<'_, Cuda>,
        params: NonboundedAppendParams<'_>,
    ) -> Result<(), EngError> {
        let (hkv, hd) = (dims.kv_heads, dims.head_dim);
        if let Some((hot_cells, hot_scales_offset)) = params.compact_cells {
            if params.n != 1 {
                return Err(bad_request(
                    "multi-row At::Row is not valid while compacted; expand_for_prefill must run first",
                ));
            }
            let phys_pos = self.ensure_append_slot_compacted(
                io.ctx, io.stream, cache.slot, cache.k, cache.v, params.p0,
            )?;
            let phys_buf = &self.slot_scratch[cache.slot].phys_pos;
            phys_buf.write_at_enqueue(io.stream, 0, &(phys_pos as i32).to_le_bytes())?;
            let code_bytes = hot_cells * hkv * hd;
            let scale_bytes = hot_cells * hkv * (hd / 32) * 2;
            io.ctx.kv8_append(
                io.stream,
                Kv8Shape::linear(1, hkv, hd, hot_cells, Kv8CodeScale::StoredHalf),
                Kv8Data {
                    k: params.k_rows,
                    v: params.v_rows,
                    k_codes: cache.k.range(0, code_bytes)?,
                    k_scales: cache.k.range(hot_scales_offset, scale_bytes)?,
                    v_codes: cache.v.range(0, code_bytes)?,
                    v_scales: cache.v.range(hot_scales_offset, scale_bytes)?,
                },
                phys_buf.range(0, 4)?,
                params.status_word,
            )
        } else {
            let cells = cache.rows;
            let code_bytes = cells * hkv * hd;
            let scale_bytes = cells * hkv * (hd / 32) * 2;
            let scales_offset = plane_scales_offset(cells, hkv, hd);
            io.ctx.kv8_append(
                io.stream,
                Kv8Shape::linear(params.n, hkv, hd, cells, Kv8CodeScale::StoredHalf),
                Kv8Data {
                    k: params.k_rows,
                    v: params.v_rows,
                    k_codes: cache.k.range(0, code_bytes)?,
                    k_scales: cache.k.range(scales_offset, scale_bytes)?,
                    v_codes: cache.v.range(0, code_bytes)?,
                    v_scales: cache.v.range(scales_offset, scale_bytes)?,
                },
                params.pos_word,
                params.status_word,
            )
        }
    }

    fn append_sparse_sketch(
        &self,
        io: &StepIo<'_, Cuda>,
        dims: Dims,
        row: SparseSketchRow<'_>,
    ) -> Result<(), EngError> {
        let Some(sparse) = &self.sparse else {
            return Ok(());
        };
        let (hkv, hd) = (dims.kv_heads, dims.head_dim);
        let plane_idx = sparse
            .plane_of(row.slot)
            .ok_or_else(|| bad_request(format!("attention slot {} out of range", row.slot)))?;
        if sparse.block_only_enabled() {
            io.ctx.sparse_block_sketch_append(
                io.stream,
                BlockSketchAppendShape {
                    rows: row.n,
                    n_kv_head: hkv,
                    head_dim: hd,
                    rank: self.config.rank,
                    cells: self.full_cache_rows,
                    block_tokens: sparse.sketch_block_tokens(),
                    blocks: sparse.sketch_blocks(),
                },
                BlockSketchAppendData {
                    k: row.k_rows,
                    basis: sparse.basis_range()?,
                    bounds: sparse.block_bounds_plane(plane_idx)?,
                },
                row.pos_word,
                row.status_word,
            )
        } else if sparse.block_sketch_enabled() {
            io.ctx.sparse_block_sketch_append_fused(
                io.stream,
                BlockSketchAppendShape {
                    rows: row.n,
                    n_kv_head: hkv,
                    head_dim: hd,
                    rank: self.config.rank,
                    cells: self.full_cache_rows,
                    block_tokens: sparse.sketch_block_tokens(),
                    blocks: sparse.sketch_blocks(),
                },
                BlockSketchAppendFusedData {
                    k: row.k_rows,
                    basis: sparse.basis_range()?,
                    sketch: sparse.sketch_plane(plane_idx)?,
                    bounds: sparse.block_bounds_plane(plane_idx)?,
                },
                row.pos_word,
                row.status_word,
            )
        } else {
            io.ctx.sparse_sketch(
                io.stream,
                SparseSketchShape {
                    rows: row.n,
                    n_kv_head: hkv,
                    head_dim: hd,
                    rank: self.config.rank,
                    cells: self.full_cache_rows,
                },
                SparseSketchData {
                    k: row.k_rows,
                    basis: sparse.basis_range()?,
                    sketch: sparse.sketch_plane(plane_idx)?,
                },
                row.pos_word,
                row.status_word,
            )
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
        has_gate: bool,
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
                proj: has_gate.then_some(proj),
                k_codes: cache.k.range(0, code_bytes)?,
                k_scales: cache.k.range(scales_offset, scale_bytes)?,
                v_codes: cache.v.range(0, code_bytes)?,
                v_scales: cache.v.range(scales_offset, scale_bytes)?,
                kv_len: kv_len_word,
                part: part.range(0, attn_q8_part_bytes_for(n, hq, hd, dims.row_splits)?)?,
                out: attended,
            },
        )
    }

    /// Handles an entire `At::Chunk` Q8 prefill visit for active [`BoundedHotExec`]. Appends into
    /// the bounded hot pool and evicts cold victims to RAM/NVMe on demand. Uses fast native
    /// `attn_prefill` while the prefix stays linearly hot. Switches to exact multi-wave
    /// [`PagedQ8Pass`] scans after logical length exceeds physical hot-pool capacity.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn rotary_chunk_bounded(
        &self,
        io: &StepIo<'_, Cuda>,
        dims: Dims,
        cache: Cache<'_, Cuda>,
        q8_cfg: Q8Attend<'_, Cuda>,
        ld: usize,
        n: usize,
        p0: usize,
        has_gate: bool,
        proj: DeviceRange<'_>,
        norms: Option<(DeviceRange<'_>, DeviceRange<'_>)>,
        inv_freq: Option<DeviceRange<'_>>,
        query: DeviceRange<'_>,
        part: &DeviceBuffer,
        attended: DeviceRange<'_>,
        sm_count: usize,
    ) -> Result<(), EngError> {
        // The rotary chunk path in `rows` calls this directly, so it is not reached only through
        // an entry point that asks the latch: a latched executor appends nothing.
        self.check_latched()?;
        let bounded = self
            .bounded
            .as_ref()
            .ok_or_else(|| bad_request("rotary_chunk_bounded called without bounded hot pool"))?;
        if !q8_cfg.kv_transform.is_none() {
            return Err(bad_request(format!(
                "bounded dormant recall does not support KV transform {}",
                q8_cfg.kv_transform.tag()
            )));
        }
        if cache.ring > 0 || cache.window.is_some() {
            return Err(bad_request(
                "bounded dormant recall requires linear attention caches",
            ));
        }
        let (hq, hkv, hd) = (dims.heads, dims.kv_heads, dims.head_dim);
        let rope = RopeParams {
            eps: dims.eps,
            rope_base: dims.freq_base,
        };
        let k_rows = q8_cfg.k_rows.range(0, n * hkv * hd * 4)?;
        let v_rows = q8_cfg.v_rows.range(0, n * hkv * hd * 4)?;
        let s_prep = self.mark_prefill_start(io.stream, PrefillGpuSpanKind::Prep)?;
        io.ctx.attn_prep_chunk(
            io.stream,
            AttnPrepChunkCall {
                shape: AttnPrepChunkShape {
                    m: n,
                    n_head: hq,
                    n_kv_head: hkv,
                    head_dim: hd,
                    n_rot: dims.rot_dims,
                    has_gate,
                    slot: SlotMode::Position,
                    rows: self.full_cache_rows,
                    ld,
                    p0: p0 as i64,
                },
                rope,
                proj,
                norms,
                q: query,
                mode: PrepChunkMode::RowsOut { k_rows, v_rows },
                status: None,
                inv_freq,
            },
        )?;
        self.mark_prefill_end(io.stream, s_prep)?;
        let (hot_cells, hot_scales_offset) = {
            let compact = self.compact.borrow();
            let cs = &compact
                .as_ref()
                .ok_or_else(|| bad_request("bounded hot pool missing compact slot table"))?
                [cache.slot];
            (cs.hot_cells, cs.scales_offset)
        };
        let s_kv8 = self.mark_prefill_start(io.stream, PrefillGpuSpanKind::Kv8)?;
        self.append_chunk_into_bounded_hot_pool(
            io.ctx,
            io.stream,
            cache,
            hot_cells,
            hot_scales_offset,
            p0,
            n,
            k_rows,
            v_rows,
        )?;
        self.mark_prefill_end(io.stream, s_kv8)?;
        let s_sketch = self.mark_prefill_start(io.stream, PrefillGpuSpanKind::Sketch)?;
        self.sketch_chunk(io.ctx, io.stream, cache.slot, k_rows, p0, n)?;
        self.mark_prefill_end(io.stream, s_sketch)?;
        let visible_end = p0 + n;
        if self.is_linear_hot_prefix(cache.slot, visible_end) {
            let code_bytes = hot_cells * hkv * hd;
            let scale_bytes = hot_cells * hkv * (hd / 32) * 2;
            let k_codes = cache.k.range(0, code_bytes)?;
            let k_scales = cache.k.range(hot_scales_offset, scale_bytes)?;
            let v_codes = cache.v.range(0, code_bytes)?;
            let v_scales = cache.v.range(hot_scales_offset, scale_bytes)?;
            let plan = cpf_attn_launch_plan(
                CpfAttnGeometry {
                    m: n,
                    n_head: hq,
                    n_kv_head: hkv,
                    head_dim: hd,
                },
                visible_end,
                0,
                sm_count,
            )?;
            let s_lin = self.mark_prefill_start(io.stream, PrefillGpuSpanKind::LinearAttn)?;
            io.ctx.attn_prefill(
                io.stream,
                AttnPrefillCall {
                    storage: AttnKvStorage::Q8Affine {
                        group_size: 32,
                        signed: true,
                    },
                    kv_views: Some([
                        kv8_plane_view(k_codes, k_scales, hot_cells, hd),
                        kv8_plane_view(v_codes, v_scales, hot_cells, hd),
                    ]),
                    shape: AttnPrefillShape {
                        m: n,
                        n_head: hq,
                        n_kv_head: hkv,
                        head_dim: hd,
                        cache_rows: hot_cells,
                        ld,
                        p0: p0 as i64,
                    },
                    span: AttnSpan::FULL,
                    split: CpfAttnSplit {
                        max_splits: plan.max_splits,
                        min_keys: plan.min_keys,
                    },
                    q_tile: CPF_ATTN_Q_TILE,
                    scale: dims.scale,
                    q: query,
                    proj: has_gate.then_some(proj),
                    sinks: None,
                    k_cache: k_codes,
                    v_cache: v_codes,
                    part: part.range(0, part.bytes())?,
                    out: attended,
                    status: None,
                },
            )?;
            self.mark_prefill_end(io.stream, s_lin)?;
            return Ok(());
        }
        self.run_bounded_prefill_waves(
            io, dims, cache, bounded, ld, n, p0, has_gate, proj, query, part, attended,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn run_bounded_prefill_waves(
        &self,
        io: &StepIo<'_, Cuda>,
        dims: Dims,
        cache: Cache<'_, Cuda>,
        bounded: &BoundedHotExec,
        ld: usize,
        n: usize,
        p0: usize,
        has_gate: bool,
        proj: DeviceRange<'_>,
        query: DeviceRange<'_>,
        part: &DeviceBuffer,
        attended: DeviceRange<'_>,
    ) -> Result<(), EngError> {
        self.check_latched()?;
        self.run_waves_prefill(
            io,
            dims,
            bounded,
            ld,
            n,
            p0,
            has_gate,
            proj,
            query,
            part,
            attended,
            WaveStagingSource::Bounded { cache },
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn run_waves_prefill(
        &self,
        io: &StepIo<'_, Cuda>,
        dims: Dims,
        bounded: &BoundedHotExec,
        ld: usize,
        n: usize,
        p0: usize,
        has_gate: bool,
        proj: DeviceRange<'_>,
        query: DeviceRange<'_>,
        part: &DeviceBuffer,
        attended: DeviceRange<'_>,
        source: WaveStagingSource<'_>,
    ) -> Result<(), EngError> {
        let (hq, hkv, hd) = (dims.heads, dims.kv_heads, dims.head_dim);
        let page_cells = bounded.page_cells;
        let max_groups = (p0 + n).div_ceil(page_cells).max(1);
        let slot_cap = max_groups
            .max(if self.config.sparse_prefill { 2 } else { 1 })
            .min(2);
        let part_cap = part.bytes().min(CPF_ATTN_PART_CAP);
        let tile_part_bytes = cpf_attn_part_bytes(
            CpfAttnGeometry {
                m: CPF_ATTN_Q_TILE,
                n_head: hq,
                n_kv_head: hkv,
                head_dim: hd,
            },
            CpfAttnPlan {
                q_tile: CPF_ATTN_Q_TILE,
                max_splits: slot_cap,
                min_keys: CPF_ATTN_MIN_KEYS,
            },
        )?;
        if n <= 1 || part_cap < tile_part_bytes {
            return self.run_waves_paged(
                io, dims, bounded, ld, n, p0, has_gate, proj, query, attended, source,
            );
        }
        let max_tiles = (part_cap / tile_part_bytes).max(1);
        // Clamp below attn_prefill MAX_TOKENS (65535), aligned to CPF_ATTN_Q_TILE (8).
        let m_batch = max_tiles.saturating_mul(CPF_ATTN_Q_TILE).min(65528).min(n);
        let q_row_bytes = hq * hd * 4;
        let proj_row_bytes = ld * 4;
        let proj_gate_bytes = hq * hd * 2 * 4;
        let stage_code_bytes = page_cells * hkv * hd;
        let stage_scale_bytes = page_cells * hkv * (hd / 32) * 2;
        let storage = AttnKvStorage::Q8Affine {
            group_size: 32,
            signed: true,
        };
        let stage_slot = source.stage_slot();
        // Ensure no prior decode cold-wave DMA owns pinned slots before reusing them for prefill.
        {
            let mut ping_pong = bounded.cold_ping_pong.borrow_mut();
            ping_pong.wait_if_pending(0)?;
            ping_pong.wait_if_pending(1)?;
        }
        // Order async wave copy stream after preceding chunk KV appends on compute stream.
        io.stream.record(&bounded.stage_append_done)?;
        bounded.stage_copy_stream.wait(&bounded.stage_append_done)?;

        #[cfg(unix)]
        let mut committed_nvme_stats: Vec<crate::family::session_park::SlabBatchMetrics> =
            Vec::new();
        #[cfg(unix)]
        let mut failed_nvme: Option<(
            super::dormant_stage::ColdWaveReadPlan,
            Vec<ChunkId>,
            EngError,
        )> = None;

        let scope_res: Result<(), EngError> = {
            let stages = self.stages.borrow();
            let stage = &stages[stage_slot];
            let mut ping_pong = bounded.cold_ping_pong.borrow_mut();

            std::thread::scope(|scope| {
                #[cfg(not(unix))]
                let _ = scope;
                #[cfg(unix)]
                type PrefetchHandle<'scope> = std::thread::ScopedJoinHandle<
                    'scope,
                    (
                        super::dormant_stage::ColdWaveReadPlan,
                        Result<
                            crate::family::session_park::CoalescedSlabReadSummary,
                            (Vec<ChunkId>, EngError),
                        >,
                    ),
                >;

                enum WavePrefetch<'scope> {
                    Ready,
                    #[cfg(unix)]
                    PendingNvme {
                        t0: Instant,
                        dst_blks: Vec<usize>,
                        handle: PrefetchHandle<'scope>,
                    },
                    #[cfg(not(unix))]
                    _Phantom(std::marker::PhantomData<&'scope ()>),
                }

                let stage_cold = |plan: &super::dormant_stage::ColdWaveReadPlan,
                                  dst_blks: &[usize],
                                  #[cfg(unix)] nvme_summary: Option<
                    crate::family::session_park::CoalescedSlabReadSummary,
                >,
                                  buf_idx: usize,
                                  ping_pong: &mut PinnedPingPong,
                                  t0: Instant,
                                  #[cfg(unix)] stats_out: &mut Vec<
                    crate::family::session_park::SlabBatchMetrics,
                >|
                 -> Result<(), EngError> {
                    #[cfg(unix)]
                    if let Some(summary) = nvme_summary.as_ref() {
                        stats_out.push(summary.metrics());
                    }
                    let stage_planes = kv_planes_with_bases(
                        &bounded.stage_k[buf_idx],
                        &bounded.stage_v[buf_idx],
                        bounded.stage_scales_offset,
                    );
                    let (staged, _bytes, _tokens) = stage.stage_prepared_cold_wave_at_async(
                        io.ctx,
                        &bounded.stage_copy_stream,
                        ping_pong,
                        buf_idx,
                        None,
                        &stage_planes,
                        page_cells,
                        plan,
                        dst_blks,
                        #[cfg(unix)]
                        nvme_summary,
                    )?;
                    let us = t0.elapsed().as_secs_f64() * 1e6;
                    self.telemetry.borrow_mut().record_visit(staged, 0, 0, us);
                    Ok(())
                };

                let prepare_wave = |wave: WaveSpec<'_>,
                                    buf_idx: usize,
                                    ping_pong: &mut PinnedPingPong,
                                    #[cfg(unix)] stats_out: &mut Vec<
                    crate::family::session_park::SlabBatchMetrics,
                >|
                 -> Result<WavePrefetch<'_>, EngError> {
                    let in_use = bounded.stage_in_use.get();
                    if in_use[buf_idx] {
                        bounded
                            .stage_copy_stream
                            .wait(&bounded.stage_compute_done[buf_idx])?;
                    }
                    let cold_blocks = self.stage_hot_collect_cold_spec(
                        io.ctx,
                        &bounded.stage_copy_stream,
                        bounded,
                        buf_idx,
                        source,
                        wave,
                    )?;
                    if cold_blocks.is_empty() {
                        self.telemetry.borrow_mut().zero_fault_visits += 1;
                        bounded
                            .stage_copy_stream
                            .record(&bounded.stage_copy_done[buf_idx])?;
                        return Ok(WavePrefetch::Ready);
                    }
                    let cold_reqs: Vec<(usize, ChunkId)> =
                        cold_blocks.iter().map(|&(b, cid, _)| (b, cid)).collect();
                    let dst_blks: Vec<usize> = cold_blocks.iter().map(|&(_, _, d)| d).collect();
                    let t0 = Instant::now();
                    let plan = stage.prepare_cold_wave_read(&cold_reqs)?;
                    #[cfg(unix)]
                    if let Some(spill) = stage.nvme_spill().filter(|_| plan.nvme_plan().is_some()) {
                        let handle = scope.spawn(move || {
                            let res = spill.execute_blocks_batch_readonly(
                                plan.nvme_plan().expect("checked nvme plan"),
                            );
                            (plan, res)
                        });
                        return Ok(WavePrefetch::PendingNvme {
                            t0,
                            dst_blks,
                            handle,
                        });
                    }
                    stage_cold(
                        &plan,
                        &dst_blks,
                        #[cfg(unix)]
                        None,
                        buf_idx,
                        ping_pong,
                        t0,
                        #[cfg(unix)]
                        stats_out,
                    )?;
                    bounded
                        .stage_copy_stream
                        .record(&bounded.stage_copy_done[buf_idx])?;
                    Ok(WavePrefetch::Ready)
                };

                let mut r0 = 0usize;
                while r0 < n {
                    let r1 = (r0 + m_batch).min(n);
                    let batch_len = r1 - r0;
                    let batch_p0 = p0 + r0;
                    let batch_end = p0 + r1;
                    let q_sub = query.slice(r0 * q_row_bytes, batch_len * q_row_bytes)?;
                    let out_sub = attended.slice(r0 * q_row_bytes, batch_len * q_row_bytes)?;
                    let proj_sub = has_gate
                        .then(|| {
                            proj.slice(
                                r0 * proj_row_bytes,
                                (batch_len - 1) * proj_row_bytes + proj_gate_bytes,
                            )
                        })
                        .transpose()?;
                    let bt = self.config.block_tokens;
                    let page_blocks = (page_cells / bt).max(1);
                    let t_sel = Instant::now();
                    let s_sel = self.mark_prefill_start(io.stream, PrefillGpuSpanKind::Select)?;
                    let selected_past = self.sparse_prefill_select_past(
                        io,
                        dims,
                        bounded,
                        source,
                        q_sub,
                        q_row_bytes,
                        batch_p0,
                        batch_len,
                    )?;
                    self.mark_prefill_end(io.stream, s_sel)?;
                    self.telemetry
                        .borrow_mut()
                        .record_prefill_select(t_sel.elapsed().as_nanos() as u64);
                    let t_waves = Instant::now();
                    let mut wave_plan: Vec<WaveSpec<'_>> = Vec::new();
                    if let Some(ref past) = selected_past {
                        for chunk in past.chunks(page_blocks) {
                            wave_plan.push(WaveSpec::PackedPast(chunk));
                        }
                        let tail_start = (batch_p0 / bt) * bt;
                        let mut ws = tail_start;
                        while ws < batch_end {
                            let we = (ws + page_cells).min(batch_end);
                            wave_plan.push(WaveSpec::Contiguous { start: ws, end: we });
                            ws = we;
                        }
                    } else {
                        let batch_groups = batch_end.div_ceil(page_cells).max(1);
                        for group in 0..batch_groups {
                            let ws = group * page_cells;
                            let we = ((group + 1) * page_cells).min(batch_end);
                            wave_plan.push(WaveSpec::Contiguous { start: ws, end: we });
                        }
                    }
                    let num_waves = wave_plan.len();
                    let batch_splits = num_waves.min(2);
                    let split = CpfAttnSplit {
                        max_splits: batch_splits,
                        min_keys: CPF_ATTN_MIN_KEYS,
                    };
                    let part_bytes = cpf_attn_part_bytes(
                        CpfAttnGeometry {
                            m: batch_len,
                            n_head: hq,
                            n_kv_head: hkv,
                            head_dim: hd,
                        },
                        CpfAttnPlan {
                            q_tile: CPF_ATTN_Q_TILE,
                            max_splits: batch_splits,
                            min_keys: CPF_ATTN_MIN_KEYS,
                        },
                    )?;
                    let part_sub = part.range(0, part_bytes)?;
                    let shape = AttnPrefillShape {
                        m: batch_len,
                        n_head: hq,
                        n_kv_head: hkv,
                        head_dim: hd,
                        cache_rows: page_cells,
                        ld,
                        p0: batch_p0 as i64,
                    };
                    let make_call = |cur: usize| -> Result<AttnPrefillCall<'_>, EngError> {
                        let k_codes = bounded.stage_k[cur].range(0, stage_code_bytes)?;
                        let k_scales = bounded.stage_k[cur]
                            .range(bounded.stage_scales_offset, stage_scale_bytes)?;
                        let v_codes = bounded.stage_v[cur].range(0, stage_code_bytes)?;
                        let v_scales = bounded.stage_v[cur]
                            .range(bounded.stage_scales_offset, stage_scale_bytes)?;
                        Ok(AttnPrefillCall {
                            storage,
                            kv_views: Some([
                                kv8_plane_view(k_codes, k_scales, page_cells, hd),
                                kv8_plane_view(v_codes, v_scales, page_cells, hd),
                            ]),
                            shape,
                            span: AttnSpan::FULL,
                            split,
                            q_tile: CPF_ATTN_Q_TILE,
                            scale: dims.scale,
                            q: q_sub,
                            proj: proj_sub,
                            sinks: None,
                            k_cache: k_codes,
                            v_cache: v_codes,
                            part: part_sub,
                            out: out_sub,
                            status: None,
                        })
                    };

                    let mut cur_prefetch = prepare_wave(
                        wave_plan[0],
                        0,
                        &mut ping_pong,
                        #[cfg(unix)]
                        &mut committed_nvme_stats,
                    )?;
                    for (group, &wave) in wave_plan.iter().enumerate() {
                        let cur = group & 1;
                        let (wave_origin, wave_rows) = wave.segment(bt);
                        #[cfg(unix)]
                        if let WavePrefetch::PendingNvme {
                            t0,
                            dst_blks,
                            handle,
                        } = cur_prefetch
                        {
                            let (plan_w, nvme_res) = handle.join().map_err(|_| {
                                EngError::Checkpoint(
                                    "dormant_exec: NVMe prefill-wave prefetch worker panicked"
                                        .to_owned(),
                                )
                            })?;
                            match nvme_res {
                                Ok(summary) => {
                                    stage_cold(
                                        &plan_w,
                                        &dst_blks,
                                        Some(summary),
                                        cur,
                                        &mut ping_pong,
                                        t0,
                                        &mut committed_nvme_stats,
                                    )?;
                                    bounded
                                        .stage_copy_stream
                                        .record(&bounded.stage_copy_done[cur])?;
                                }
                                Err((bad_cids, err)) => {
                                    failed_nvme = Some((plan_w, bad_cids, err));
                                    return Ok(());
                                }
                            }
                        }

                        let s_wait =
                            self.mark_prefill_start(io.stream, PrefillGpuSpanKind::WaveWait)?;
                        io.stream.wait(&bounded.stage_copy_done[cur])?;
                        self.mark_prefill_end(io.stream, s_wait)?;
                        let next_prefetch = if group + 1 < num_waves {
                            let nxt = (group + 1) & 1;
                            let nxt_wave = wave_plan[group + 1];
                            // Enqueue GPU wave `group` first so wave `group + 1` CPU pack + H2D/NVMe runs concurrently.
                            let s_part =
                                self.mark_prefill_start(io.stream, PrefillGpuSpanKind::WavePart)?;
                            io.ctx.attn_prefill_part(
                                io.stream,
                                make_call(cur)?,
                                AttnPrefillSegment {
                                    key_origin: wave_origin,
                                    key_rows: wave_rows,
                                    part_index: usize::from(group > 0),
                                },
                            )?;
                            self.mark_prefill_end(io.stream, s_part)?;
                            self.note_prefill_wave_launch();
                            if group > 0 {
                                let s_merge = self
                                    .mark_prefill_start(io.stream, PrefillGpuSpanKind::WaveMerge)?;
                                io.ctx
                                    .attn_prefill_merge(io.stream, make_call(cur)?, 0, 1)?;
                                self.mark_prefill_end(io.stream, s_merge)?;
                                self.note_prefill_wave_launch();
                            }
                            io.stream.record(&bounded.stage_compute_done[cur])?;
                            let mut in_use = bounded.stage_in_use.get();
                            in_use[cur] = true;
                            bounded.stage_in_use.set(in_use);
                            prepare_wave(
                                nxt_wave,
                                nxt,
                                &mut ping_pong,
                                #[cfg(unix)]
                                &mut committed_nvme_stats,
                            )?
                        } else {
                            let s_part =
                                self.mark_prefill_start(io.stream, PrefillGpuSpanKind::WavePart)?;
                            io.ctx.attn_prefill_part(
                                io.stream,
                                make_call(cur)?,
                                AttnPrefillSegment {
                                    key_origin: wave_origin,
                                    key_rows: wave_rows,
                                    part_index: usize::from(group > 0),
                                },
                            )?;
                            self.mark_prefill_end(io.stream, s_part)?;
                            self.note_prefill_wave_launch();
                            io.stream.record(&bounded.stage_compute_done[cur])?;
                            let mut in_use = bounded.stage_in_use.get();
                            in_use[cur] = true;
                            bounded.stage_in_use.set(in_use);
                            WavePrefetch::Ready
                        };
                        cur_prefetch = next_prefetch;
                    }
                    let last_cur = (num_waves - 1) & 1;
                    let s_comb =
                        self.mark_prefill_start(io.stream, PrefillGpuSpanKind::WaveCombine)?;
                    io.ctx
                        .attn_prefill_combine(io.stream, make_call(last_cur)?)?;
                    self.mark_prefill_end(io.stream, s_comb)?;
                    self.note_prefill_wave_launch();
                    self.telemetry
                        .borrow_mut()
                        .record_prefill_waves(t_waves.elapsed().as_nanos() as u64);
                    r0 = r1;
                }
                Ok(())
            })
        };

        #[cfg(unix)]
        {
            if !committed_nvme_stats.is_empty() || failed_nvme.is_some() {
                let mut stages = self.stages.borrow_mut();
                if !committed_nvme_stats.is_empty() {
                    stages[stage_slot].commit_cold_wave_stats(&committed_nvme_stats);
                }
                if let Some((bad_plan, bad_cids, err)) = failed_nvme {
                    let _ = bounded.stage_copy_stream.synchronize();
                    stages[stage_slot].purge_failed_cold_wave(&bad_plan, bad_cids);
                    return Err(err);
                }
            }
        }
        if let Err(err) = scope_res {
            let _ = bounded.stage_copy_stream.synchronize();
            return Err(err);
        }
        Ok(())
    }

    /// Merges adjacent source/destination hot-pool segments up to `max_rows` so prefill issues one
    /// `kv8_chunk` call per contiguous run rather than one per block.
    fn push_kv8_run(
        runs: &mut Vec<(usize, usize, usize)>,
        row_off: usize,
        run_len: usize,
        phys_pos: usize,
        max_rows: usize,
    ) {
        if run_len == 0 {
            return;
        }
        if let Some(last) = runs.last_mut()
            && last.0.checked_add(last.1) == Some(row_off)
            && last.2.checked_add(last.1) == Some(phys_pos)
            && last
                .1
                .checked_add(run_len)
                .is_some_and(|sum| sum <= max_rows)
        {
            last.1 += run_len;
            return;
        }
        runs.push((row_off, run_len, phys_pos));
    }

    #[allow(clippy::too_many_arguments)]
    fn append_chunk_into_bounded_hot_pool(
        &self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        cache: Cache<'_, Cuda>,
        hot_cells: usize,
        hot_scales_offset: usize,
        p0: usize,
        n: usize,
        k_rows: DeviceRange<'_>,
        v_rows: DeviceRange<'_>,
    ) -> Result<(), EngError> {
        if n == 0 {
            return Ok(());
        }
        let bt = self.config.block_tokens;
        let hkv = self.heads_kv;
        let hd = self.head_dim;
        let row_bytes = hkv * hd * 4;
        let code_bytes = hot_cells * hkv * hd;
        let scale_bytes = hot_cells * hkv * (hd / 32) * 2;
        let k_codes = cache.k.range(0, code_bytes)?;
        let k_scales = cache.k.range(hot_scales_offset, scale_bytes)?;
        let v_codes = cache.v.range(0, code_bytes)?;
        let v_scales = cache.v.range(hot_scales_offset, scale_bytes)?;
        let first_blk = p0 / bt;
        let last_blk = (p0 + n - 1) / bt;
        let mut runs: Vec<(usize, usize, usize)> = Vec::with_capacity(4);
        let mut cur = p0;
        while cur < p0 + n {
            let blk = cur / bt;
            let run_end = ((blk + 1) * bt).min(p0 + n);
            let run_len = run_end - cur;
            let phys_pos = self.ensure_append_slot_compacted_excluding(
                ctx,
                stream,
                cache.slot,
                cache.k,
                cache.v,
                cur,
                run_end,
                Some((first_blk, last_blk)),
            )?;
            Self::push_kv8_run(&mut runs, cur - p0, run_len, phys_pos, KV8_MAX_CHUNK_ROWS);
            cur = run_end;
        }
        for (row_off, run_len, phys_pos) in runs {
            let k_slice = k_rows.slice(row_off * row_bytes, run_len * row_bytes)?;
            let v_slice = v_rows.slice(row_off * row_bytes, run_len * row_bytes)?;
            ctx.kv8_chunk(
                stream,
                Kv8Shape::linear(run_len, hkv, hd, hot_cells, Kv8CodeScale::StoredHalf),
                Kv8Data {
                    k: k_slice,
                    v: v_slice,
                    k_codes,
                    k_scales,
                    v_codes,
                    v_scales,
                },
                phys_pos,
            )?;
            self.note_prefill_kv8_launch();
        }
        Ok(())
    }

    fn is_linear_hot_prefix(&self, slot: usize, visible_end: usize) -> bool {
        let bt = self.config.block_tokens;
        let compact = self.compact.borrow();
        let Some(cs) = compact.as_ref().and_then(|v| v.get(slot)) else {
            return false;
        };
        if visible_end > cs.hot_cells {
            return false;
        }
        let num_blocks = visible_end.div_ceil(bt);
        cs.has_linear_prefix(num_blocks)
    }

    fn partition_prefill_past_blocks(
        &self,
        source: WaveStagingSource<'_>,
        tail_blk: usize,
    ) -> Result<(Vec<usize>, Vec<usize>), EngError> {
        let mut selected = Vec::new();
        let mut cold_candidates = Vec::new();
        let recent_lo = tail_blk.saturating_sub(self.config.recent_blocks);
        match source {
            WaveStagingSource::Bounded { cache } => {
                let compact = self.compact.borrow();
                let cs = &compact
                    .as_ref()
                    .ok_or_else(|| bad_request("bounded hot pool missing compact slot table"))?
                    [cache.slot];
                for b in 0..tail_blk {
                    let mandatory = b < self.config.sink_blocks || b >= recent_lo;
                    if mandatory || cs.phys_of(b).is_some() {
                        selected.push(b);
                    } else {
                        cold_candidates.push(b);
                    }
                }
            }
            WaveStagingSource::Cow { handle, .. } => {
                let host_blocks = handle.host_blocks();
                for b in 0..tail_blk {
                    let mandatory = b < self.config.sink_blocks || b >= recent_lo;
                    let hot = host_blocks.get(b).copied().unwrap_or(NULL_BLOCK) != NULL_BLOCK;
                    if mandatory || hot {
                        selected.push(b);
                    } else {
                        cold_candidates.push(b);
                    }
                }
            }
        }
        Ok((selected, cold_candidates))
    }

    fn score_prefill_block_sketch(
        &self,
        io: &StepIo<'_, Cuda>,
        sparse: &SparseExec,
        spec: &PrefillScoreSpec<'_>,
        raw: &mut [u8],
        max_mass: &mut [f64],
    ) -> Result<bool, EngError> {
        if !sparse.bounds_covers(spec.plane_idx, spec.tail_blk) {
            return Ok(false);
        }
        let (hq, hkv, hd) = (spec.dims.heads, spec.dims.kv_heads, spec.dims.head_dim);
        let stride_sub_blocks = sparse.sketch_blocks();
        let sub_bt = sparse.sketch_block_tokens();
        let sub_per_blk = sparse.sketch_sub_blocks_per_block();
        let past_sub_blocks = spec.past_end.div_ceil(sub_bt).min(stride_sub_blocks);
        let (q_range, q_stride_floats, q_total_rows) = if spec.n_samples == 1 {
            (
                spec.q_sub
                    .slice((spec.batch_len - 1) * spec.q_row_bytes, spec.q_row_bytes)?,
                0,
                0,
            )
        } else {
            (spec.q_sub, hq * hd, spec.batch_len)
        };
        let status = sparse.score_blocks_and_read(
            io.ctx,
            io.stream,
            BlockSketchScoreShape {
                n_samples: spec.n_samples,
                q_stride_floats,
                n_q_head: hq,
                n_kv_head: hkv,
                head_dim: hd,
                rank: self.config.rank,
                blocks: stride_sub_blocks,
                past_blocks: past_sub_blocks,
                scale: spec.score_scale,
                q_total_rows,
            },
            q_range,
            sparse.block_bounds_plane(spec.plane_idx)?,
            spec.need_span_bytes,
            raw,
        )?;
        if status != 0 {
            return Err(bad_request(format!(
                "sparse prefill scoring raised status mask {status:#x}"
            )));
        }
        for &b in spec.cold_candidates {
            max_mass[b] = pool_block_sketch_max(
                raw,
                hkv,
                stride_sub_blocks,
                sub_per_blk,
                past_sub_blocks,
                b,
                "sparse block sketch",
            )?;
        }
        Ok(true)
    }

    fn score_prefill_token_sketch(
        &self,
        io: &StepIo<'_, Cuda>,
        bounded: &BoundedHotExec,
        sparse: &SparseExec,
        spec: &PrefillScoreSpec<'_>,
        raw: &mut [u8],
        max_mass: &mut [f64],
    ) -> Result<(), EngError> {
        let (hq, hkv, hd) = (spec.dims.heads, spec.dims.kv_heads, spec.dims.head_dim);
        let bt = self.config.block_tokens;
        let stride_blocks = sparse.blocks();
        let past_pos = (spec.past_end - 1) as i32;
        bounded
            .phys_pos_buf
            .write_at_enqueue(io.stream, 0, &past_pos.to_le_bytes())?;
        let pos_word = bounded.phys_pos_buf.range(0, 4)?;
        let scores_range = sparse.scores_range()?;
        let sketch_range = sparse.sketch_plane(spec.plane_idx)?;
        let block_sums_range = sparse.block_sums_range()?;
        for s in 0..spec.n_samples {
            let row_s = if spec.n_samples == 1 {
                spec.batch_len - 1
            } else {
                (s * (spec.batch_len - 1)) / (spec.n_samples - 1)
            };
            let q_row = spec
                .q_sub
                .slice(row_s * spec.q_row_bytes, spec.q_row_bytes)?;
            io.ctx.sparse_score(
                io.stream,
                SparseScoreShape {
                    n_q_head: hq,
                    n_kv_head: hkv,
                    head_dim: hd,
                    rank: self.config.rank,
                    cells: self.full_cache_rows,
                    sink: 0,
                    recent: 0,
                    scale: spec.score_scale,
                },
                SparseScoreData {
                    q: q_row,
                    basis: spec.basis_range,
                    sketch: sketch_range,
                    scores: scores_range,
                },
                pos_word,
                spec.status_word,
            )?;
            io.ctx.sparse_block_mass(
                io.stream,
                SparseBlockMassShape {
                    n_kv_head: hkv,
                    cells: self.full_cache_rows,
                    block_tokens: bt,
                    sink: 0,
                    recent: 0,
                },
                SparseBlockMassData {
                    scores: scores_range,
                    block_sums: block_sums_range,
                },
                pos_word,
                spec.status_word,
            )?;
            sparse
                .block_sums_buffer()?
                .read_at(io.stream, 0, &mut raw[..spec.need_span_bytes])?;
            for &b in spec.cold_candidates {
                let mut sum = 0.0_f64;
                for kvh in 0..hkv {
                    let off = (kvh * stride_blocks + b) * 4;
                    let v =
                        f32::from_le_bytes(raw[off..off + 4].try_into().expect("4-byte f32 slice"));
                    if !v.is_finite() || v < 0.0 {
                        return Err(bad_request(format!(
                            "sparse prefill received invalid block mass {v} at head={kvh} block={b}"
                        )));
                    }
                    sum += f64::from(v);
                }
                if sum > max_mass[b] {
                    max_mass[b] = sum;
                }
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn sparse_prefill_select_past(
        &self,
        io: &StepIo<'_, Cuda>,
        dims: Dims,
        bounded: &BoundedHotExec,
        source: WaveStagingSource<'_>,
        q_sub: DeviceRange<'_>,
        q_row_bytes: usize,
        batch_p0: usize,
        batch_len: usize,
    ) -> Result<Option<Vec<usize>>, EngError> {
        if !self.config.sparse_prefill {
            return Ok(None);
        }
        let bt = self.config.block_tokens;
        let tail_blk = batch_p0 / bt;
        if tail_blk == 0 {
            return Ok(None);
        }
        let sparse = self.sparse.as_ref().ok_or_else(|| {
            bad_request("FIFI_KV_DORMANT_SPARSE_PREFILL=1 requires sparse executor state")
        })?;
        let plane_idx = sparse
            .plane_of(source.stage_slot())
            .ok_or_else(|| bad_request("sparse prefill attention slot out of range"))?;

        let (mut selected, mut cold_candidates) =
            self.partition_prefill_past_blocks(source, tail_blk)?;
        if cold_candidates.len() <= self.config.prefill_cold_blocks {
            return Ok(None);
        }

        let (hkv, hd) = (dims.kv_heads, dims.head_dim);
        let past_end = tail_blk * bt;
        if !sparse.sketch_covers(past_end) {
            return Ok(None);
        }
        sparse.clear_status(io.stream)?;
        let status_word = sparse.status_range()?;
        let basis_range = sparse.basis_range()?;
        let score_scale = dims.scale * ((hd as f32) / (self.config.rank as f32)).sqrt();
        let stride_blocks = sparse.blocks();
        let stride_sub_blocks = sparse.sketch_blocks();
        let sub_bt = sparse.sketch_block_tokens();
        let past_sub_blocks = past_end.div_ceil(sub_bt).min(stride_sub_blocks);
        let need_span_bytes = if self.config.block_sketch {
            ((hkv - 1) * stride_sub_blocks + past_sub_blocks) * 4
        } else {
            ((hkv - 1) * stride_blocks + tail_blk) * 4
        };
        let n_samples = PREFILL_SPARSE_SAMPLES.min(batch_len).max(1);
        let mut max_mass = vec![0.0_f64; tail_blk];
        let mut already_checked_status = false;

        {
            let mut raw = self.host_scores_raw.borrow_mut();
            if raw.len() < need_span_bytes {
                raw.resize(need_span_bytes, 0);
            }
            let spec = PrefillScoreSpec {
                dims,
                plane_idx,
                q_sub,
                q_row_bytes,
                batch_len,
                tail_blk,
                past_end,
                score_scale,
                n_samples,
                need_span_bytes,
                status_word,
                basis_range,
                cold_candidates: &cold_candidates,
            };
            if self.config.block_sketch {
                if !self.score_prefill_block_sketch(io, sparse, &spec, &mut raw, &mut max_mass)? {
                    return Ok(None);
                }
                already_checked_status = true;
            } else {
                self.score_prefill_token_sketch(
                    io,
                    bounded,
                    sparse,
                    &spec,
                    &mut raw,
                    &mut max_mass,
                )?;
            }
        }
        if !already_checked_status {
            let mut status_bytes = [0u8; 4];
            sparse
                .status_buffer()
                .read_at(io.stream, 0, &mut status_bytes)?;
            let status = u32::from_le_bytes(status_bytes);
            if status != 0 {
                return Err(bad_request(format!(
                    "sparse prefill scoring raised status mask {status:#x}"
                )));
            }
        }

        cold_candidates
            .sort_by(|&a, &b| max_mass[b].total_cmp(&max_mass[a]).then_with(|| a.cmp(&b)));
        cold_candidates.truncate(self.config.prefill_cold_blocks);
        selected.extend_from_slice(&cold_candidates);
        selected.sort_unstable();
        #[cfg(test)]
        {
            *self.last_sparse_prefill_selected.borrow_mut() = selected.clone();
        }
        Ok(Some(selected))
    }

    #[allow(clippy::too_many_arguments)]
    fn stage_hot_collect_cold_spec(
        &self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        bounded: &BoundedHotExec,
        buf_idx: usize,
        source: WaveStagingSource<'_>,
        wave: WaveSpec<'_>,
    ) -> Result<Vec<(usize, ChunkId, usize)>, EngError> {
        let blks = match wave {
            WaveSpec::Contiguous { start, end } => {
                return self
                    .stage_hot_collect_cold(ctx, stream, bounded, buf_idx, source, start, end);
            }
            WaveSpec::PackedPast(blks) => blks,
        };
        let bt = self.config.block_tokens;
        let stage_planes = kv_planes_with_bases(
            &bounded.stage_k[buf_idx],
            &bounded.stage_v[buf_idx],
            bounded.stage_scales_offset,
        );
        let mut cold_blocks = Vec::new();
        let stage_slot = source.stage_slot();
        match source {
            WaveStagingSource::Bounded { cache } => {
                let compact = self.compact.borrow();
                let cs = &compact
                    .as_ref()
                    .ok_or_else(|| bad_request("bounded hot pool missing compact slot table"))?
                    [cache.slot];
                let hot_planes = kv_planes_with_bases(cache.k, cache.v, cs.scales_offset);
                let chain = self.prefix_chain.borrow();
                let mut hot_run: Option<(usize, usize, usize)> = None;
                let flush_hot_run =
                    |run: &mut Option<(usize, usize, usize)>| -> Result<(), EngError> {
                        if let Some((src_phys, dst_blk, tokens)) = run.take() {
                            copy_block_d2d(
                                ctx,
                                stream,
                                &hot_planes,
                                cs.hot_cells,
                                src_phys,
                                &stage_planes,
                                bounded.page_cells,
                                dst_blk,
                                tokens,
                                bt,
                                self.heads_kv,
                                self.head_dim,
                            )?;
                        }
                        Ok(())
                    };
                for (dst_blk, &b) in blks.iter().enumerate() {
                    if let Some(phys) = cs.phys_of(b) {
                        let can_extend = match hot_run {
                            Some((src0, dst0, toks)) => {
                                toks.is_multiple_of(bt)
                                    && src0 + (toks / bt) == phys
                                    && dst0 + (toks / bt) == dst_blk
                            }
                            None => false,
                        };
                        if can_extend {
                            if let Some((_, _, toks)) = hot_run.as_mut() {
                                *toks += bt;
                            }
                        } else {
                            flush_hot_run(&mut hot_run)?;
                            hot_run = Some((phys, dst_blk, bt));
                        }
                    } else {
                        flush_hot_run(&mut hot_run)?;
                        let (chunk_id, _version) =
                            chain.id_and_version(b, stage_slot).ok_or_else(|| {
                                bad_request(format!(
                                    "sparse prefill wave missing causal chain identity for cold block {b}"
                                ))
                            })?;
                        cold_blocks.push((b, chunk_id, dst_blk));
                    }
                }
                flush_hot_run(&mut hot_run)?;
            }
            WaveStagingSource::Cow {
                cache_slot,
                pool,
                handle,
            } => {
                let host_blocks = handle.host_blocks();
                let chain = self.prefix_chain.borrow();
                for (dst_blk, &b) in blks.iter().enumerate() {
                    let phys = host_blocks.get(b).copied().unwrap_or(NULL_BLOCK);
                    if phys != NULL_BLOCK {
                        pool.copy_phys_block_to_linear_stage(
                            ctx,
                            stream,
                            cache_slot,
                            phys,
                            &bounded.stage_k[buf_idx],
                            &bounded.stage_v[buf_idx],
                            bounded.stage_scales_offset,
                            bounded.stage_scales_offset,
                            bounded.page_cells,
                            dst_blk,
                        )?;
                    } else {
                        let (chunk_id, _version) =
                            chain.id_and_version(b, stage_slot).ok_or_else(|| {
                                bad_request(format!(
                                    "sparse prefill cow wave missing causal chain identity for cold block {b}"
                                ))
                            })?;
                        cold_blocks.push((b, chunk_id, dst_blk));
                    }
                }
            }
        }
        Ok(cold_blocks)
    }

    #[allow(clippy::too_many_arguments)]
    fn stage_hot_collect_cold(
        &self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        bounded: &BoundedHotExec,
        buf_idx: usize,
        source: WaveStagingSource<'_>,
        wave_start: usize,
        wave_end: usize,
    ) -> Result<Vec<(usize, ChunkId, usize)>, EngError> {
        let bt = self.config.block_tokens;
        let blk_start = wave_start / bt;
        let blk_end = wave_end.div_ceil(bt);
        let stage_planes = kv_planes_with_bases(
            &bounded.stage_k[buf_idx],
            &bounded.stage_v[buf_idx],
            bounded.stage_scales_offset,
        );
        let mut cold_blocks = Vec::new();
        let stage_slot = source.stage_slot();
        match source {
            WaveStagingSource::Bounded { cache } => {
                let compact = self.compact.borrow();
                let cs = &compact
                    .as_ref()
                    .ok_or_else(|| bad_request("bounded hot pool missing compact slot table"))?
                    [cache.slot];
                let hot_planes = kv_planes_with_bases(cache.k, cache.v, cs.scales_offset);
                let chain = self.prefix_chain.borrow();
                // Coalesce contiguous hot physical runs into single D2D copies (up to 32x fewer
                // cuMemcpyDtoDAsync calls per wave).
                let mut hot_run: Option<(usize, usize, usize)> = None; // (src_phys_start, dst_blk_start, tokens)
                let flush_hot_run =
                    |run: &mut Option<(usize, usize, usize)>| -> Result<(), EngError> {
                        if let Some((src_phys, dst_blk, tokens)) = run.take() {
                            copy_block_d2d(
                                ctx,
                                stream,
                                &hot_planes,
                                cs.hot_cells,
                                src_phys,
                                &stage_planes,
                                bounded.page_cells,
                                dst_blk,
                                tokens,
                                bt,
                                self.heads_kv,
                                self.head_dim,
                            )?;
                        }
                        Ok(())
                    };
                for b in blk_start..blk_end {
                    let dst_blk = b - blk_start;
                    let valid_tokens = (wave_end - b * bt).min(bt);
                    if let Some(phys) = cs.phys_of(b) {
                        let can_extend = match hot_run {
                            Some((src0, dst0, toks)) => {
                                toks.is_multiple_of(bt)
                                    && src0 + (toks / bt) == phys
                                    && dst0 + (toks / bt) == dst_blk
                            }
                            None => false,
                        };
                        if can_extend {
                            if let Some((_, _, toks)) = hot_run.as_mut() {
                                *toks += valid_tokens;
                            }
                        } else {
                            flush_hot_run(&mut hot_run)?;
                            hot_run = Some((phys, dst_blk, valid_tokens));
                        }
                    } else {
                        flush_hot_run(&mut hot_run)?;
                        let (chunk_id, _version) =
                            chain.id_and_version(b, stage_slot).ok_or_else(|| {
                                bad_request(format!(
                                    "bounded wave missing causal chain identity for cold block {b}"
                                ))
                            })?;
                        cold_blocks.push((b, chunk_id, dst_blk));
                    }
                }
                flush_hot_run(&mut hot_run)?;
            }
            WaveStagingSource::Cow {
                cache_slot,
                pool,
                handle,
            } => {
                let host_blocks = handle.host_blocks();
                let chain = self.prefix_chain.borrow();
                for b in blk_start..blk_end {
                    let dst_blk = b - blk_start;
                    let phys = host_blocks.get(b).copied().unwrap_or(NULL_BLOCK);
                    if phys != NULL_BLOCK {
                        pool.copy_phys_block_to_linear_stage(
                            ctx,
                            stream,
                            cache_slot,
                            phys,
                            &bounded.stage_k[buf_idx],
                            &bounded.stage_v[buf_idx],
                            bounded.stage_scales_offset,
                            bounded.stage_scales_offset,
                            bounded.page_cells,
                            dst_blk,
                        )?;
                    } else {
                        let (chunk_id, _version) =
                            chain.id_and_version(b, stage_slot).ok_or_else(|| {
                                bad_request(format!(
                                    "cow tiered wave missing causal chain identity for cold block {b}"
                                ))
                            })?;
                        cold_blocks.push((b, chunk_id, dst_blk));
                    }
                }
            }
        }
        Ok(cold_blocks)
    }

    #[allow(clippy::too_many_arguments)]
    fn stage_wave_blocking(
        &self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        bounded: &BoundedHotExec,
        source: WaveStagingSource<'_>,
        wave_start: usize,
        wave_end: usize,
    ) -> Result<(), EngError> {
        bounded.cold_ping_pong.borrow_mut().wait_if_pending(0)?;
        let stage_planes = kv_planes_with_bases(
            &bounded.stage_k[0],
            &bounded.stage_v[0],
            bounded.stage_scales_offset,
        );
        let cold_blocks =
            self.stage_hot_collect_cold(ctx, stream, bounded, 0, source, wave_start, wave_end)?;
        if !cold_blocks.is_empty() {
            let t0 = Instant::now();
            let (staged, _bytes) = {
                let mut stages = self.stages.borrow_mut();
                stages[source.stage_slot()].stage_parked_blocks_readonly(
                    ctx,
                    stream,
                    &stage_planes,
                    bounded.page_cells,
                    &cold_blocks,
                )?
            };
            let us = t0.elapsed().as_secs_f64() * 1e6;
            self.telemetry.borrow_mut().record_visit(staged, 0, 0, us);
        } else {
            self.telemetry.borrow_mut().zero_fault_visits += 1;
        }
        Ok(())
    }

    /// Fast multi-split decode path for `BoundedHotExec` (`n == 1`) with cold blocks:
    /// - Attends ALL hot physical blocks directly in-place in `cache.k`/`cache.v` across
    ///   coalesced contiguous physical ranges (ZERO D2D copy, saturating all GPU SMs).
    /// - Streams ONLY cold blocks into double-buffered `stage_k[0..2]`/`stage_v[0..2]` on
    ///   `stage_copy_stream` using slab-major bulk H2D transfers (`8` calls/wave) overlapped
    ///   with hot-pool and prior-wave GPU attention (ZERO CPU `compute_stream` drains).
    #[allow(clippy::too_many_arguments)]
    fn run_bounded_tiered_decode_attention(
        &self,
        io: &StepIo<'_, Cuda>,
        dims: Dims,
        cache: Cache<'_, Cuda>,
        bounded: &BoundedHotExec,
        p0: usize,
        has_gate: bool,
        proj: DeviceRange<'_>,
        query: DeviceRange<'_>,
        attended: DeviceRange<'_>,
    ) -> Result<bool, EngError> {
        self.check_latched()?;
        let (hq, hkv, hd) = (dims.heads, dims.kv_heads, dims.head_dim);
        let bt = self.config.block_tokens;
        let visible_keys = p0 + 1;
        let num_blocks = visible_keys.div_ceil(bt);
        let page_cells = bounded.page_cells;
        let page_blocks = (page_cells / bt).max(1);

        let (hot_cells, hot_scales_offset, hot_ranges, cold_blocks) = {
            let compact = self.compact.borrow();
            let cs = &compact
                .as_ref()
                .ok_or_else(|| bad_request("bounded hot pool missing compact slot table"))?
                [cache.slot];
            let chain = self.prefix_chain.borrow();
            let mut hot_entries: Vec<(usize, usize)> = Vec::with_capacity(cs.hot_cells / bt);
            let mut cold_entries: Vec<(usize, ChunkId, usize)> = Vec::new();
            for b in 0..num_blocks {
                let valid_tokens = (visible_keys - b * bt).min(bt);
                if let Some(phys) = cs.phys_of(b) {
                    hot_entries.push((phys, valid_tokens));
                } else {
                    let (chunk_id, _version) =
                        chain.id_and_version(b, cache.slot).ok_or_else(|| {
                            bad_request(format!(
                                "bounded decode missing causal chain identity for cold block {b}"
                            ))
                        })?;
                    cold_entries.push((b, chunk_id, valid_tokens));
                }
            }
            hot_entries.sort_unstable_by_key(|&(phys, _)| phys);
            let mut ranges: Vec<(usize, usize)> = Vec::new();
            for (phys, valid_tokens) in hot_entries {
                let first_key = phys * bt;
                let can_extend = ranges.last().is_some_and(|&(r_first, r_len)| {
                    r_len.is_multiple_of(bt) && r_first + r_len == first_key
                });
                if can_extend {
                    ranges.last_mut().expect("checked non-empty").1 += valid_tokens;
                } else {
                    ranges.push((first_key, valid_tokens));
                }
            }
            (cs.hot_cells, cs.scales_offset, ranges, cold_entries)
        };

        let hot_keys_total: usize = hot_ranges.iter().map(|&(_, len)| len).sum();
        let cold_keys_total: usize = cold_blocks.iter().map(|&(_, _, vt)| vt).sum();
        if hot_keys_total + cold_keys_total != visible_keys {
            return Err(EngError::Checkpoint(format!(
                "bounded decode key partition mismatch: hot({hot_keys_total}) + cold({cold_keys_total}) != visible({visible_keys})"
            )));
        }

        // When `FIFI_KV_DORMANT_HOST_ATTN=1` is armed, partition RAM-resident cold blocks for
        // direct host-DDR5 AVX-512 partial evaluation (zero cold-KV PCIe transfer) and stream only
        // remaining NVMe-resident blocks over PCIe.
        let (ram_cold_entries, gpu_cold_blocks) =
            if bounded.host_attn.is_some() && !cold_blocks.is_empty() {
                let pairs: Vec<(usize, ChunkId)> =
                    cold_blocks.iter().map(|&(b, cid, _)| (b, cid)).collect();
                self.stages.borrow()[cache.slot].partition_ram_cold_payloads_readonly(&pairs)?
            } else {
                (
                    Vec::new(),
                    cold_blocks.iter().map(|&(b, cid, _)| (b, cid)).collect(),
                )
            };
        let has_ram_partial = !ram_cold_entries.is_empty();
        let host_slots = usize::from(has_ram_partial);

        // Group remaining PCIe-staged cold blocks into contiguous waves.
        let cold_waves: Vec<Vec<(usize, ChunkId)>> = gpu_cold_blocks
            .chunks(page_blocks)
            .map(|chunk| chunk.to_vec())
            .collect();

        #[cfg(unix)]
        let mut prefetched_hits =
            self.complete_layer_ahead_prefetch(cache.slot, &gpu_cold_blocks)?;

        let num_hot_ranges = hot_ranges.len();
        let num_cold_waves = cold_waves.len();
        if num_hot_ranges + num_cold_waves + host_slots == 0
            || num_hot_ranges + num_cold_waves + host_slots > PAGED_SPLITS
        {
            // Fall back to the legacy wave-by-wave loop if excessively fragmented.
            return Ok(false);
        }

        // Budget `PAGED_SPLITS` (128) across hot ranges + cold waves + optional host partial slot.
        const MIN_SPLIT_KEYS: usize = 128;
        let max_cold_budget = PAGED_SPLITS
            .saturating_sub(num_hot_ranges + host_slots)
            .min(48);
        let cold_splits_per_wave = max_cold_budget
            .checked_div(num_cold_waves)
            .map_or(0, |splits| splits.clamp(1, 16));
        let reserved_cold_slots = num_cold_waves * cold_splits_per_wave + host_slots;
        let hot_slot_budget = PAGED_SPLITS.saturating_sub(reserved_cold_slots);
        let mut hot_splits: Vec<usize> = vec![1; num_hot_ranges];
        let extra_hot = hot_slot_budget.saturating_sub(num_hot_ranges);
        if extra_hot > 0 && hot_keys_total > 0 {
            let mut used = num_hot_ranges;
            for (i, &(_, len)) in hot_ranges.iter().enumerate() {
                let share = ((len as u128 * extra_hot as u128) / (hot_keys_total as u128)) as usize;
                let max_useful = len.div_ceil(MIN_SPLIT_KEYS).max(1);
                let target = (1 + share).min(max_useful);
                let add = target.saturating_sub(1).min(hot_slot_budget - used);
                hot_splits[i] += add;
                used += add;
            }
            if used < hot_slot_budget
                && let Some((best_i, _)) =
                    hot_ranges.iter().enumerate().max_by_key(|(_, (_, l))| *l)
            {
                let max_useful = hot_ranges[best_i].1.div_ceil(MIN_SPLIT_KEYS).max(1);
                let cap_add = max_useful.saturating_sub(hot_splits[best_i]);
                hot_splits[best_i] += (hot_slot_budget - used).min(cap_add);
            }
        }
        // Sanity check total active slots <= PAGED_SPLITS before dispatching.
        let planned_hot_active: usize = hot_ranges
            .iter()
            .zip(&hot_splits)
            .map(|(&(_, len), &s)| paged_range_active_splits(len, s, MIN_SPLIT_KEYS))
            .sum();
        if planned_hot_active + reserved_cold_slots > PAGED_SPLITS {
            return Ok(false);
        }

        #[cfg(unix)]
        self.submit_next_layer_prefetch(cache.slot, visible_keys)?;

        let q_row_bytes = hq * hd * 4;
        let proj_gate_bytes = hq * hd * 2 * 4;
        let hot_code_bytes = hot_cells * hkv * hd;
        let hot_scale_bytes = hot_cells * hkv * (hd / 32) * 2;
        let stage_code_bytes = page_cells * hkv * hd;
        let stage_scale_bytes = page_cells * hkv * (hd / 32) * 2;

        let mut scratches = bounded.paged_scratches.borrow_mut();
        let mut ping_pong = bounded.cold_ping_pong.borrow_mut();
        let q_row = query.slice(0, q_row_bytes)?;

        // Overlap Step 1a: if computing RAM-cold attention on the host, enqueue the tiny 16 KiB
        // query D2H on `stage_copy_stream` right after `attn_prep` (before GPU hot attention).
        if has_ram_partial && let Some(ha_cell) = &bounded.host_attn {
            let mut ha_guard = ha_cell.borrow_mut();
            let ha = &mut *ha_guard;
            if ha.q_pinned.pending_stream().is_some() {
                ha.q_pinned.wait(&ha.q_done_ev)?;
            }
            io.stream.record(&ha.q_ready_ev)?;
            bounded.stage_copy_stream.wait(&ha.q_ready_ev)?;
            io.ctx
                .copy_to_pinned(&bounded.stage_copy_stream, q_row, &mut ha.q_pinned, 0)?;
            bounded.stage_copy_stream.record(&ha.q_done_ev)?;
        }

        let mut pass = scratches[0].begin(
            io.ctx,
            io.stream,
            PagedQ8Input {
                q: q_row,
                visible_keys,
                scale: dims.scale,
            },
        )?;

        let hot_k_codes = cache.k.range(0, hot_code_bytes)?;
        let hot_k_scales = cache.k.range(hot_scales_offset, hot_scale_bytes)?;
        let hot_v_codes = cache.v.range(0, hot_code_bytes)?;
        let hot_v_scales = cache.v.range(hot_scales_offset, hot_scale_bytes)?;

        #[cfg(unix)]
        let mut committed_nvme_stats: Vec<crate::family::session_park::SlabBatchMetrics> =
            Vec::new();
        #[cfg(unix)]
        let mut failed_nvme: Option<(
            super::dormant_stage::ColdWaveReadPlan,
            Vec<ChunkId>,
            EngError,
        )> = None;

        let scope_res: Result<(), EngError> = {
            let stages = self.stages.borrow();
            let stage = &stages[cache.slot];

            // Ranges already pushed on `io.stream`, so a wave staged after them packs in parallel
            // with GPU compute. The count comes from the pushes themselves, not from the loop's
            // shape.
            let pushed_ranges = Cell::new(0usize);

            let stage_prepared_wave = |plan: &super::dormant_stage::ColdWaveReadPlan,
                                       #[cfg(unix)] nvme_summary: Option<
                crate::family::session_park::CoalescedSlabReadSummary,
            >,
                                       buf_idx: usize,
                                       ping_pong: &mut PinnedPingPong,
                                       t0: Instant,
                                       #[cfg(unix)] stats_out: &mut Vec<
                crate::family::session_park::SlabBatchMetrics,
            >|
             -> Result<usize, EngError> {
                #[cfg(unix)]
                if let Some(summary) = nvme_summary.as_ref() {
                    stats_out.push(summary.metrics());
                }
                let stage_planes = kv_planes_with_bases(
                    &bounded.stage_k[buf_idx],
                    &bounded.stage_v[buf_idx],
                    bounded.stage_scales_offset,
                );
                let in_use = bounded.stage_in_use.get();
                let prev_done = in_use[buf_idx].then_some(&bounded.stage_compute_done[buf_idx]);
                // Other users of this ping-pong pair wait without taking the counters, so only the
                // waits this wave's staging adds are its own.
                let (waits_before, wait_ns_before) = ping_pong.take_host_wait_stats();
                let (staged, _bytes, wave_tokens) = stage.stage_prepared_cold_wave_async(
                    io.ctx,
                    &bounded.stage_copy_stream,
                    ping_pong,
                    buf_idx,
                    prev_done,
                    &stage_planes,
                    page_cells,
                    plan,
                    #[cfg(unix)]
                    nvme_summary,
                )?;
                let us = t0.elapsed().as_secs_f64() * 1e6;
                let (host_waits, host_wait_ns) = ping_pong.take_host_wait_stats();
                let mut tel = self.telemetry.borrow_mut();
                tel.record_visit(staged, 0, 0, us);
                tel.record_cold_wave(
                    pushed_ranges.get() > 0,
                    host_waits.saturating_sub(waits_before),
                    host_wait_ns.saturating_sub(wait_ns_before),
                );
                Ok(wave_tokens)
            };

            std::thread::scope(|scope| {
                #[cfg(not(unix))]
                let _ = scope;
                #[cfg(unix)]
                type PrefetchHandle<'scope> = std::thread::ScopedJoinHandle<
                    'scope,
                    (
                        super::dormant_stage::ColdWaveReadPlan,
                        Result<
                            crate::family::session_park::CoalescedSlabReadSummary,
                            (Vec<ChunkId>, EngError),
                        >,
                    ),
                >;

                let mut wave_tokens_buf = [0usize; 2];
                let mut deferred_wave0: Option<(super::dormant_stage::ColdWaveReadPlan, Instant)> =
                    None;
                #[cfg(unix)]
                let mut pending_nvme: Option<(Instant, PrefetchHandle<'_>)> = None;

                // Overlap Step 1b: prepare Cold Wave 0. If Wave 0 hits NVMe, spawn its coalesced
                // O_DIRECT + parallel SHA-256 read on a scoped worker thread so it overlaps GPU
                // hot-pool attention and optional host-RAM attention; if Wave 0 is pure RAM,
                // keep its plan and stage it after the hot ranges are on `io.stream`.
                if !cold_waves.is_empty() {
                    let t0 = Instant::now();
                    #[cfg(unix)]
                    let plan0 = if prefetched_hits.is_empty() {
                        stage.prepare_cold_wave_read(&cold_waves[0])?
                    } else {
                        stage.prepare_cold_wave_read_with_prefetched(
                            &cold_waves[0],
                            &mut prefetched_hits,
                        )?
                    };
                    #[cfg(not(unix))]
                    let plan0 = stage.prepare_cold_wave_read(&cold_waves[0])?;
                    #[cfg(unix)]
                    let nvme_spill = stage.nvme_spill().filter(|_| plan0.nvme_plan().is_some());
                    #[cfg(unix)]
                    if let Some(spill) = nvme_spill {
                        let handle = scope.spawn(move || {
                            let res = spill.execute_blocks_batch_readonly(
                                plan0.nvme_plan().expect("checked nvme plan"),
                            );
                            (plan0, res)
                        });
                        pending_nvme = Some((t0, handle));
                    } else {
                        deferred_wave0 = Some((plan0, t0));
                    }
                    #[cfg(not(unix))]
                    {
                        deferred_wave0 = Some((plan0, t0));
                    }
                } else if !has_ram_partial {
                    self.telemetry.borrow_mut().zero_fault_visits += 1;
                }

                // Overlap Step 2: attend ALL hot physical ranges directly in-place in `cache.k/v`
                // (ZERO D2D copies, multi-split across all SMs).
                for (&(first_key, key_count), &num_splits) in hot_ranges.iter().zip(&hot_splits) {
                    pass.push_range(PagedQ8Range {
                        cells: hot_cells,
                        first_key,
                        key_count,
                        num_splits,
                        min_keys: MIN_SPLIT_KEYS,
                        k_codes: hot_k_codes,
                        k_scales: hot_k_scales,
                        v_codes: hot_v_codes,
                        v_scales: hot_v_scales,
                    })?;
                    pushed_ranges.set(pushed_ranges.get() + 1);
                }

                // A pure-RAM Wave 0 stages here, not before the hot ranges: its pack then
                // overlaps the hot-pool attention just launched.
                if let Some((plan0, t0)) = deferred_wave0 {
                    #[cfg(unix)]
                    {
                        wave_tokens_buf[0] = stage_prepared_wave(
                            &plan0,
                            None,
                            0,
                            &mut ping_pong,
                            t0,
                            &mut committed_nvme_stats,
                        )?;
                    }
                    #[cfg(not(unix))]
                    {
                        wave_tokens_buf[0] = stage_prepared_wave(&plan0, 0, &mut ping_pong, t0)?;
                    }
                }

                // Overlap Step 2b: IN PARALLEL WITH GPU hot-pool attention (and Wave 0 NVMe read),
                // compute the exact FP32 online-softmax partial over all RAM-resident cold blocks
                // directly in host DDR5, then upload only the 16.125 KiB partial slot to `part`.
                if has_ram_partial && let Some(ha_cell) = &bounded.host_attn {
                    let t0 = Instant::now();
                    let mut ha_guard = ha_cell.borrow_mut();
                    let ha = &mut *ha_guard;
                    ha.q_pinned.wait(&ha.q_done_ev)?;
                    ha.q_pinned.read_f32(0, &mut ha.q_host)?;
                    let ram_refs: Vec<Kv8ColdBlockRef<'_>> = ram_cold_entries
                        .iter()
                        .map(|(vt, payload)| Kv8ColdBlockRef {
                            valid_tokens: *vt,
                            payload: payload.kv_rows.as_slice(),
                        })
                        .collect();
                    let cpu_partial = ha
                        .engine
                        .attend_cold_blocks(hq, hkv, hd, dims.scale, &ha.q_host, &ram_refs)?;
                    if ha.part_pinned.pending_stream().is_some() {
                        ha.part_pinned.wait(&ha.part_done_ev)?;
                    }
                    pass.push_host_partial(
                        &cpu_partial,
                        &bounded.stage_copy_stream,
                        &mut ha.part_pinned,
                        &ha.part_done_ev,
                    )?;
                    #[cfg(test)]
                    {
                        ha.visits += 1;
                    }
                    let us = t0.elapsed().as_secs_f64() * 1e6;
                    self.telemetry
                        .borrow_mut()
                        .record_visit(ram_cold_entries.len(), 0, 0, us);
                }

                // Overlap Step 3: double-buffered cold-wave attention with asynchronous NVMe
                // prefetch. Join Wave `w` (if prefetched), pack zero-copy & enqueue H2D, launch
                // Wave `w` on `io.stream`, then immediately launch Wave `w + 1` NVMe O_DIRECT +
                // SHA-256 prefetch (or RAM H2D) in parallel with Wave `w` GPU compute.
                for w in 0..num_cold_waves {
                    let cur = w & 1;
                    #[cfg(unix)]
                    if let Some((t0, handle)) = pending_nvme.take() {
                        let (plan_w, nvme_res) = handle.join().map_err(|_| {
                            EngError::Checkpoint(
                                "dormant_exec: NVMe cold-wave prefetch worker panicked".to_owned(),
                            )
                        })?;
                        match nvme_res {
                            Ok(summary) => {
                                wave_tokens_buf[cur] = stage_prepared_wave(
                                    &plan_w,
                                    Some(summary),
                                    cur,
                                    &mut ping_pong,
                                    t0,
                                    &mut committed_nvme_stats,
                                )?;
                            }
                            Err((bad_cids, err)) => {
                                failed_nvme = Some((plan_w, bad_cids, err));
                                return Ok(());
                            }
                        }
                    }

                    io.stream.wait(ping_pong.slot_pair_mut(cur).1)?;
                    let k_codes = bounded.stage_k[cur].range(0, stage_code_bytes)?;
                    let k_scales = bounded.stage_k[cur]
                        .range(bounded.stage_scales_offset, stage_scale_bytes)?;
                    let v_codes = bounded.stage_v[cur].range(0, stage_code_bytes)?;
                    let v_scales = bounded.stage_v[cur]
                        .range(bounded.stage_scales_offset, stage_scale_bytes)?;
                    pass.push_range(PagedQ8Range {
                        cells: page_cells,
                        first_key: 0,
                        key_count: wave_tokens_buf[cur],
                        num_splits: cold_splits_per_wave,
                        min_keys: MIN_SPLIT_KEYS,
                        k_codes,
                        k_scales,
                        v_codes,
                        v_scales,
                    })?;
                    pushed_ranges.set(pushed_ranges.get() + 1);
                    io.stream.record(&bounded.stage_compute_done[cur])?;
                    let mut in_use = bounded.stage_in_use.get();
                    in_use[cur] = true;
                    bounded.stage_in_use.set(in_use);

                    if w + 1 < num_cold_waves {
                        let nxt = (w + 1) & 1;
                        let t_nxt = Instant::now();
                        #[cfg(unix)]
                        let plan_nxt = if prefetched_hits.is_empty() {
                            stage.prepare_cold_wave_read(&cold_waves[w + 1])?
                        } else {
                            stage.prepare_cold_wave_read_with_prefetched(
                                &cold_waves[w + 1],
                                &mut prefetched_hits,
                            )?
                        };
                        #[cfg(not(unix))]
                        let plan_nxt = stage.prepare_cold_wave_read(&cold_waves[w + 1])?;
                        #[cfg(unix)]
                        let nvme_spill = stage
                            .nvme_spill()
                            .filter(|_| plan_nxt.nvme_plan().is_some());
                        #[cfg(unix)]
                        if let Some(spill) = nvme_spill {
                            let handle = scope.spawn(move || {
                                let res = spill.execute_blocks_batch_readonly(
                                    plan_nxt.nvme_plan().expect("checked nvme plan"),
                                );
                                (plan_nxt, res)
                            });
                            pending_nvme = Some((t_nxt, handle));
                        } else {
                            wave_tokens_buf[nxt] = stage_prepared_wave(
                                &plan_nxt,
                                None,
                                nxt,
                                &mut ping_pong,
                                t_nxt,
                                &mut committed_nvme_stats,
                            )?;
                        }
                        #[cfg(not(unix))]
                        {
                            wave_tokens_buf[nxt] =
                                stage_prepared_wave(&plan_nxt, nxt, &mut ping_pong, t_nxt)?;
                        }
                    }
                }
                Ok(())
            })
        };

        #[cfg(unix)]
        {
            if !committed_nvme_stats.is_empty() || failed_nvme.is_some() {
                let mut stages = self.stages.borrow_mut();
                if !committed_nvme_stats.is_empty() {
                    stages[cache.slot].commit_cold_wave_stats(&committed_nvme_stats);
                }
                if let Some((bad_plan, bad_cids, err)) = failed_nvme {
                    stages[cache.slot].purge_failed_cold_wave(&bad_plan, bad_cids);
                    return Err(err);
                }
            }
        }
        scope_res?;

        let proj_row = has_gate
            .then(|| proj.slice(0, proj_gate_bytes))
            .transpose()?;
        let out_row = attended.slice(0, q_row_bytes)?;
        pass.finish_ranges(proj_row, out_row)?;
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_bounded_paged_attention(
        &self,
        io: &StepIo<'_, Cuda>,
        dims: Dims,
        cache: Cache<'_, Cuda>,
        bounded: &BoundedHotExec,
        ld: usize,
        n: usize,
        p0: usize,
        has_gate: bool,
        proj: DeviceRange<'_>,
        query: DeviceRange<'_>,
        attended: DeviceRange<'_>,
    ) -> Result<(), EngError> {
        if n == 1
            && self.run_bounded_tiered_decode_attention(
                io, dims, cache, bounded, p0, has_gate, proj, query, attended,
            )?
        {
            return Ok(());
        }
        self.run_waves_paged(
            io,
            dims,
            bounded,
            ld,
            n,
            p0,
            has_gate,
            proj,
            query,
            attended,
            WaveStagingSource::Bounded { cache },
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn run_waves_paged(
        &self,
        io: &StepIo<'_, Cuda>,
        dims: Dims,
        bounded: &BoundedHotExec,
        ld: usize,
        n: usize,
        p0: usize,
        has_gate: bool,
        proj: DeviceRange<'_>,
        query: DeviceRange<'_>,
        attended: DeviceRange<'_>,
        source: WaveStagingSource<'_>,
    ) -> Result<(), EngError> {
        let (hq, hkv, hd) = (dims.heads, dims.kv_heads, dims.head_dim);
        let page_cells = bounded.page_cells;
        let q_row_bytes = hq * hd * 4;
        let proj_gate_bytes = hq * hd * 2 * 4;
        let stage_code_bytes = page_cells * hkv * hd;
        let stage_scale_bytes = page_cells * hkv * (hd / 32) * 2;
        let mut scratches = bounded.paged_scratches.borrow_mut();
        let max_batch = scratches.len().max(1);

        let mut r0 = 0;
        while r0 < n {
            let r1 = (r0 + max_batch).min(n);
            let batch_len = r1 - r0;
            let max_visible = p0 + r1;
            let max_groups = max_visible.div_ceil(page_cells);

            let mut passes = Vec::with_capacity(batch_len);
            for (local_i, scratch) in scratches.iter_mut().take(batch_len).enumerate() {
                let row_idx = r0 + local_i;
                let q_row = query.slice(row_idx * q_row_bytes, q_row_bytes)?;
                passes.push(scratch.begin(
                    io.ctx,
                    io.stream,
                    PagedQ8Input {
                        q: q_row,
                        visible_keys: p0 + row_idx + 1,
                        scale: dims.scale,
                    },
                )?);
            }
            for group in 0..max_groups {
                let wave_start = group * page_cells;
                let wave_end = ((group + 1) * page_cells).min(max_visible);
                self.stage_wave_blocking(io.ctx, io.stream, bounded, source, wave_start, wave_end)?;
                let k_codes = bounded.stage_k[0].range(0, stage_code_bytes)?;
                let k_scales =
                    bounded.stage_k[0].range(bounded.stage_scales_offset, stage_scale_bytes)?;
                let v_codes = bounded.stage_v[0].range(0, stage_code_bytes)?;
                let v_scales =
                    bounded.stage_v[0].range(bounded.stage_scales_offset, stage_scale_bytes)?;
                for (local_i, pass) in passes.iter_mut().enumerate() {
                    let vis_i = p0 + r0 + local_i + 1;
                    if wave_start < vis_i {
                        pass.push(PagedQ8Page {
                            group,
                            k_codes,
                            k_scales,
                            v_codes,
                            v_scales,
                        })?;
                    }
                }
                io.stream.record(&bounded.stage_compute_done[0])?;
                let mut in_use = bounded.stage_in_use.get();
                in_use[0] = true;
                bounded.stage_in_use.set(in_use);
            }
            for (local_i, pass) in passes.into_iter().enumerate() {
                let row_idx = r0 + local_i;
                let proj_row = has_gate
                    .then(|| proj.slice(row_idx * ld * 4, proj_gate_bytes))
                    .transpose()?;
                let out_row = attended.slice(row_idx * q_row_bytes, q_row_bytes)?;
                pass.finish(proj_row, out_row)?;
            }
            r0 = r1;
        }
        Ok(())
    }

    /// Runs tiered GPU-CoW + RAM/NVMe attention for a `GpuKvSequenceHandle` that has at least one
    /// cold (`NULL_BLOCK`) entry, reusing the shared Tensor-Core `attn_prefill_part`/`merge`/`combine`
    /// wave engine for `n > 1` and `PagedQ8Pass` for `n == 1`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_cow_tiered_attention(
        &self,
        io: &StepIo<'_, Cuda>,
        dims: Dims,
        cache_slot: usize,
        pool: &GpuKvBlockPool,
        handle: &GpuKvSequenceHandle,
        ld: usize,
        n: usize,
        p0: usize,
        has_gate: bool,
        proj: DeviceRange<'_>,
        query: DeviceRange<'_>,
        part: &DeviceBuffer,
        attended: DeviceRange<'_>,
    ) -> Result<(), EngError> {
        let bounded = self.bounded.as_ref().ok_or_else(|| {
            bad_request("run_cow_tiered_attention requires cow-backed bounded wave scratch")
        })?;
        self.run_waves_prefill(
            io,
            dims,
            bounded,
            ld,
            n,
            p0,
            has_gate,
            proj,
            query,
            part,
            attended,
            WaveStagingSource::Cow {
                cache_slot,
                pool,
                handle,
            },
        )
    }

    /// Evicts oldest eligible full blocks from `handle` into `DormantRecallStage` (RAM -> NVMe)
    /// and unpins them from `pool`. Eviction runs for physical free blocks below `min_free_blocks`
    /// or for `handle.hot_block_count()` above `high_watermark_blocks`. Returns the number of
    /// evicted logical blocks.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn evict_cow_blocks_if_needed(
        &self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        pool: &mut GpuKvBlockPool,
        handle: &mut GpuKvSequenceHandle,
        visible_end: usize,
        protected_range: Option<(usize, usize)>,
        min_free_blocks: usize,
    ) -> Result<usize, EngError> {
        if !self.cow_backed || visible_end < self.config.block_tokens {
            return Ok(0);
        }
        let bt = self.config.block_tokens;
        let full_blocks = visible_end / bt;
        if full_blocks == 0 {
            return Ok(0);
        }
        let avail_before = pool.try_ensure_available_blocks(min_free_blocks)?;
        let need_pressure = min_free_blocks.saturating_sub(avail_before);
        let hot_now = handle.hot_block_count();
        let need_watermark = if hot_now > self.config.high_watermark_blocks {
            hot_now.saturating_sub(self.config.low_watermark_blocks)
        } else {
            0
        };
        if need_pressure == 0 && need_watermark == 0 {
            return Ok(0);
        }

        let in_protected =
            |b: usize| -> bool { protected_range.is_some_and(|(lo, hi)| b >= lo && b <= hi) };
        let mut normal_candidates = Vec::new();
        let mut recent_candidates = Vec::new();
        let mut sink_candidates = Vec::new();
        for b in 0..full_blocks {
            if in_protected(b) {
                continue;
            }
            if !handle.is_block_hot(b) {
                continue;
            }
            if !is_block_protected(b, visible_end, &self.config) {
                normal_candidates.push(b);
            } else if b >= self.config.sink_blocks {
                recent_candidates.push(b);
            } else {
                sink_candidates.push(b);
            }
        }
        let layer_block_bytes = {
            let stages = self.stages.borrow();
            stages
                .first()
                .ok_or_else(|| bad_request("cow dormant eviction has zero attention layers"))?
                .layout()
                .block_payload_bytes(bt)?
        };
        let n_layers = self.stages.borrow().len();
        let mut evicted_count = 0usize;

        let try_evict_list = |pool: &mut GpuKvBlockPool,
                              handle: &mut GpuKvSequenceHandle,
                              candidates: &[usize],
                              allow_watermark_only: bool,
                              evicted_count: &mut usize|
         -> Result<(), EngError> {
            for &b in candidates {
                let cur_avail = pool.available_blocks();
                let still_pressure = cur_avail < min_free_blocks;
                let still_watermark = allow_watermark_only
                    && *evicted_count < need_watermark
                    && handle.hot_block_count() > self.config.low_watermark_blocks;
                if !still_pressure && !still_watermark {
                    break;
                }
                let phys = handle.host_blocks().get(b).copied().unwrap_or(NULL_BLOCK);
                if phys == NULL_BLOCK {
                    continue;
                }
                let mut layer_chunks = Vec::with_capacity(n_layers);
                {
                    let chain = self.prefix_chain.borrow();
                    for slot in 0..n_layers {
                        let (chunk_id, version) =
                            chain.id_and_version(b, slot).ok_or_else(|| {
                                bad_request(format!(
                                    "cow dormant eviction missing causal chain for block {b} layer {slot}"
                                ))
                            })?;
                        layer_chunks.push((chunk_id, version));
                    }
                }
                // Park all attention layers into RAM/NVMe BEFORE unpinning from GPU CoW pool.
                for (slot, &(chunk_id, version)) in layer_chunks.iter().enumerate() {
                    let already = self.stages.borrow()[slot].has_parked_chunk(b, chunk_id, bt);
                    if !already {
                        let mut buf = vec![0u8; layer_block_bytes];
                        let nread = pool.read_phys_block_packed(stream, slot, phys, &mut buf)?;
                        if nread != layer_block_bytes {
                            return Err(EngError::Checkpoint(format!(
                                "cow dormant packed read {nread} B != expected {layer_block_bytes} B"
                            )));
                        }
                        self.stages.borrow_mut()[slot]
                            .park_packed_block_bytes(b, bt, chunk_id, version, buf)?;
                    }
                }
                let freed_now = pool.evict_logical_block_from_handle(
                    ctx,
                    stream,
                    handle,
                    b,
                    self.config.zero_evicted,
                )?;
                {
                    let mut stages = self.stages.borrow_mut();
                    for (slot, &(chunk_id, _)) in layer_chunks.iter().enumerate() {
                        stages[slot].tracker_mut().ensure_hot_block(b, visible_end);
                        stages[slot].tracker_mut().mark_capped(b, chunk_id);
                    }
                }
                *evicted_count += 1;
                {
                    let mut tel = self.telemetry.borrow_mut();
                    tel.blocks_demoted = tel.blocks_demoted.saturating_add(n_layers as u64);
                }
                if !freed_now && still_pressure {
                    let _ = pool.try_ensure_available_blocks(min_free_blocks)?;
                }
            }
            Ok(())
        };

        try_evict_list(pool, handle, &normal_candidates, true, &mut evicted_count)?;
        if pool.available_blocks() < min_free_blocks {
            try_evict_list(pool, handle, &recent_candidates, false, &mut evicted_count)?;
        }
        if pool.available_blocks() < min_free_blocks {
            try_evict_list(pool, handle, &sink_candidates, false, &mut evicted_count)?;
        }
        Ok(evicted_count)
    }

    /// Reads SHA-256-validated packed `BlockPlaneLayout` bytes for a cold block (`NULL_BLOCK`) in
    /// `slot`. Honeycomb `save_loop_step_cow_anchor` and snapshot export call this method.
    pub(crate) fn read_cow_cold_block(
        &self,
        slot: usize,
        logical_block: usize,
    ) -> Result<Vec<u8>, EngError> {
        let (chunk_id, _version) = self
            .prefix_chain
            .borrow()
            .id_and_version(logical_block, slot)
            .ok_or_else(|| {
                bad_request(format!(
                    "read_cow_cold_block missing causal chain for block {logical_block} slot {slot}"
                ))
            })?;
        let mut stages = self.stages.borrow_mut();
        let stage = stages
            .get_mut(slot)
            .ok_or_else(|| bad_request(format!("attention slot {slot} out of range")))?;
        stage.read_parked_block_bytes_readonly(logical_block, chunk_id)
    }

    /// Parks packed `BlockPlaneLayout` bytes for a cold block into `slot`'s `DormantRecallStage`.
    /// Runs during restoration of a Honeycomb anchor whose length exceeds the GPU CoW hot pool.
    pub(crate) fn park_cow_cold_block(
        &self,
        slot: usize,
        logical_block: usize,
        valid_tokens: usize,
        raw_bytes: &[u8],
    ) -> Result<(), EngError> {
        let (chunk_id, version) = self
            .prefix_chain
            .borrow()
            .id_and_version(logical_block, slot)
            .ok_or_else(|| {
                bad_request(format!(
                    "park_cow_cold_block missing causal chain for block {logical_block} slot {slot}"
                ))
            })?;
        let mut stages = self.stages.borrow_mut();
        let stage = stages
            .get_mut(slot)
            .ok_or_else(|| bad_request(format!("attention slot {slot} out of range")))?;
        stage.park_packed_block_bytes(
            logical_block,
            valid_tokens,
            chunk_id,
            version,
            raw_bytes.to_vec(),
        )?;
        stage.tracker_mut().ensure_hot_block(
            logical_block,
            (logical_block + 1).saturating_mul(self.config.block_tokens),
        );
        stage.tracker_mut().mark_capped(logical_block, chunk_id);
        drop(stages);
        self.sync_nvme_resource_ledger();
        Ok(())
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
        self.ensure_append_slot_compacted_excluding(
            ctx,
            stream,
            slot,
            k,
            v,
            p0,
            p0 + 1,
            Some((logical_block, logical_block)),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn ensure_append_slot_compacted_excluding(
        &self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        slot: usize,
        k: &DeviceBuffer,
        v: &DeviceBuffer,
        p0: usize,
        committed_end: usize,
        protected_range: Option<(usize, usize)>,
    ) -> Result<usize, EngError> {
        let bt = self.config.block_tokens;
        let logical_block = p0 / bt;
        let mut compact_guard = self.compact.borrow_mut();
        let compact = compact_guard
            .as_mut()
            .ok_or_else(|| bad_request("expected compact pool"))?;
        let cs = &mut compact[slot];
        if let Some(phys) = cs.phys_of(logical_block) {
            self.stages.borrow_mut()[slot]
                .tracker_mut()
                .ensure_hot_block(logical_block, committed_end);
            return Ok(phys * bt + (p0 % bt));
        }
        self.invalidate_slot_reuse(slot);
        let in_protected = |b: usize| -> bool {
            b == logical_block || protected_range.is_some_and(|(lo, hi)| b >= lo && b <= hi)
        };
        if cs.free_phys.is_empty() {
            let mut stages = self.stages.borrow_mut();
            let stage = &mut stages[slot];
            let visible_keys = committed_end.max(p0 + 1);
            let victim = select_eviction_victim(
                &cs.phys_to_logical,
                self.config.sink_blocks,
                in_protected,
                |b| is_block_protected(b, visible_keys, &self.config),
                |b| stage.tracker().utility(b).unwrap_or(0.0),
            )
            .ok_or_else(|| bad_request("compact pool exhausted with no evictable victim"))?;
            let victim_phys = cs.phys_of(victim).expect("victim was mapped");
            let chain = self.prefix_chain.borrow();
            let (chunk_id, version) = chain.id_and_version(victim, slot).ok_or_else(|| {
                bad_request(format!("missing causal chain entry for block {victim}"))
            })?;
            let valid_tokens = chain.valid_tokens(victim).unwrap_or(bt).min(bt);
            if stage.admissible_demotion_limit(&[(victim, chunk_id, version, valid_tokens)]) == 0 {
                return Err(EngError::MemoryPlan(format!(
                    "dormant_exec: cold tier capacity exhausted evicting compact block {victim}"
                )));
            }
            let planes = kv_planes_with_bases(k, v, cs.scales_offset);
            stage.demote_block_at_versioned(
                ctx,
                stream,
                &planes,
                cs.hot_cells,
                victim,
                victim_phys,
                valid_tokens,
                chunk_id,
                version,
                false,
            )?;
            let _ = cs.free_logical(victim);
            stage.tracker_mut().ensure_hot_block(victim, visible_keys);
            stage.tracker_mut().mark_capped(victim, chunk_id);
            self.telemetry.borrow_mut().blocks_demoted += 1;
        }
        let phys = cs
            .alloc_phys(logical_block)
            .ok_or_else(|| bad_request("compact pool allocation failed"))?;
        {
            let mut stages = self.stages.borrow_mut();
            let stage = &mut stages[slot];
            if !p0.is_multiple_of(bt)
                && let Some(BlockResidency::CappedStub { chunk_id }) =
                    stage.tracker().residency(logical_block)
            {
                let planes = kv_planes_with_bases(k, v, cs.scales_offset);
                let chain = self.prefix_chain.borrow();
                let plan = crate::sched::dormant_recall::RecallPlan {
                    promotions: vec![(logical_block, chunk_id)],
                    demotions: Vec::new(),
                    stall_for_recall: true,
                    dormant_mass_share: 1.0,
                    hot_blocks: stage.tracker().hot_blocks() + 1,
                    capped_blocks: stage.tracker().capped_blocks() - 1,
                };
                if let Err(err) = stage.execute_plan_at_versioned(
                    ctx,
                    stream,
                    &planes,
                    cs.hot_cells,
                    p0,
                    &plan,
                    |b| b,
                    |_| phys,
                    |b| chain.block(b).map_or(1, |e| e.version),
                    false,
                    true,
                ) {
                    let _ = cs.free_logical(logical_block);
                    return Err(err);
                }
            }
            stage
                .tracker_mut()
                .ensure_hot_block(logical_block, committed_end);
        }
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
        has_gate: bool,
        query: DeviceRange<'_>,
        proj: DeviceRange<'_>,
        part: &DeviceBuffer,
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
        if let Some(sparse) = &self.sparse {
            sparse.note_launch(plane_idx);
        }

        let (cells, scales_offset) = target_cells_and_scales;
        let code_bytes = cells * hkv * hd;
        let scale_bytes = cells * hkv * (hd / 32) * 2;
        let phys_idx_bytes = hkv * exp_row_stride * 4;
        dispatch_sparse_decode(
            io.ctx,
            io.stream,
            part,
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
                proj: has_gate.then_some(proj),
                status: status_word,
            },
            self.sparse.as_ref().is_some_and(SparseExec::score_ordered),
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
        has_gate: bool,
        query: DeviceRange<'_>,
        proj: DeviceRange<'_>,
        part: &DeviceBuffer,
        attended: DeviceRange<'_>,
        step_words: [DeviceRange<'_>; 3],
    ) -> Result<(), EngError> {
        let [pos_word, kv_len_word, status_word] = step_words;
        let hd = dims.head_dim;
        let visible_keys = p0 + 1;
        let sink = self.config.sink;
        let recent = self.config.recent;
        let bt = self.config.block_tokens;
        let slot = cache.slot;
        let sparse = self
            .sparse
            .as_ref()
            .ok_or_else(|| bad_request("sparse executor unavailable"))?;
        let plane_idx = sparse
            .plane_of(slot)
            .ok_or_else(|| bad_request(format!("attention slot {slot} out of range")))?;
        if self.try_launch_reused_sparse_decode(
            io,
            dims,
            cache,
            visible_keys,
            plane_idx,
            has_gate,
            query,
            proj,
            part,
            attended,
            status_word,
        )? {
            return Ok(());
        }
        // Variance-preserving scale for unit-norm orthonormal projection basis:
        // E[||B q||^2] = (rank / head_dim) ||q||^2, so scaling by sqrt(head_dim / rank)
        // preserves full-dimensional distractor logit variance and restores GQA softmax contrast.
        let score_scale = dims.scale * ((hd as f32) / (self.config.rank as f32)).sqrt();
        let t0 = Instant::now();
        let chosen_top_k = *self.current_top_k.borrow();
        let row_stride = chosen_top_k + sink + recent;
        let num_blocks = visible_keys.div_ceil(bt);
        let score = if sparse.block_only_enabled() {
            self.score_sparse_block_only(
                io,
                dims,
                sparse,
                BlockOnlyScoreReq {
                    plane_idx,
                    visible_keys,
                    num_blocks,
                    score_scale,
                    query,
                },
            )?
        } else {
            self.score_sparse_token_sketch(
                io,
                dims,
                sparse,
                TokenSketchScoreReq {
                    plane_idx,
                    visible_keys,
                    num_blocks,
                    chosen_top_k,
                    row_stride,
                    score_scale,
                    query,
                    pos_word,
                    kv_len_word,
                    status_word,
                },
            )?
        };
        let selected_blocks =
            self.select_sparse_active_blocks(slot, visible_keys, num_blocks, &score);
        let exp_row_stride = row_stride + self.select_every + self.expand_hot_blocks * bt;
        let cand_hi = visible_keys - recent;
        let executed = {
            let chain = self.prefix_chain.borrow();
            let plan_req = SparsePlanExecReq {
                chain: &chain,
                visible_keys,
                num_blocks,
                chosen_top_k,
                row_stride,
                exp_row_stride,
                cand_hi,
                per_block_mass: &score.per_block_mass,
                selected_blocks: &selected_blocks,
            };
            let mut compact_guard = self.compact.borrow_mut();
            if let Some(compact_vec) = compact_guard.as_mut() {
                self.execute_compact_sparse_plan(
                    io,
                    dims,
                    cache,
                    sparse,
                    &mut compact_vec[slot],
                    &plan_req,
                )?
            } else {
                drop(compact_guard);
                self.execute_uncompacted_sparse_plan(io, dims, cache, sparse, &plan_req)?
            }
        };
        self.finalize_sparse_decode(
            io,
            dims,
            cache,
            sparse,
            &executed,
            SparseDecodeFinalizeReq {
                plane_idx,
                visible_keys,
                cand_hi,
                exp_row_stride,
                chosen_top_k,
                has_gate,
                t0,
                query,
                proj,
                part,
                attended,
                status_word,
            },
        )
    }

    fn score_sparse_block_only(
        &self,
        io: &StepIo<'_, Cuda>,
        dims: Dims,
        sparse: &SparseExec,
        req: BlockOnlyScoreReq<'_>,
    ) -> Result<SparseScoreResult, EngError> {
        let (hq, hkv, hd) = (dims.heads, dims.kv_heads, dims.head_dim);
        if !sparse.bounds_covers(req.plane_idx, req.num_blocks) {
            return Err(bad_request(format!(
                "sparse block_only decode bounds do not cover {} visible blocks",
                req.num_blocks
            )));
        }
        sparse.clear_status(io.stream)?;
        let stride_sub_blocks = sparse.sketch_blocks();
        let sub_bt = sparse.sketch_block_tokens();
        let sub_per_blk = sparse.sketch_sub_blocks_per_block();
        let past_sub_blocks = req.visible_keys.div_ceil(sub_bt).min(stride_sub_blocks);
        let need_span_bytes = ((hkv - 1) * stride_sub_blocks + past_sub_blocks) * 4;
        let mut raw = self.host_scores_raw.borrow_mut();
        if raw.len() < need_span_bytes {
            raw.resize(need_span_bytes, 0);
        }
        let status = sparse.score_blocks_and_read(
            io.ctx,
            io.stream,
            BlockSketchScoreShape {
                n_samples: 1,
                q_stride_floats: 0,
                n_q_head: hq,
                n_kv_head: hkv,
                head_dim: hd,
                rank: self.config.rank,
                blocks: stride_sub_blocks,
                past_blocks: past_sub_blocks,
                scale: req.score_scale,
                q_total_rows: 0,
            },
            req.query,
            sparse.block_bounds_plane(req.plane_idx)?,
            need_span_bytes,
            &mut raw,
        )?;
        if status != 0 {
            return Err(bad_request(format!(
                "sparse block_only decode scoring raised status mask {status:#x}"
            )));
        }
        let mut block_raw = vec![0.0_f64; req.num_blocks];
        let mut total_mass = 0.0_f64;
        for (b, dst) in block_raw.iter_mut().enumerate().take(req.num_blocks) {
            if is_block_protected(b, req.visible_keys, &self.config) {
                continue;
            }
            let sum = pool_block_sketch_max(
                &raw,
                hkv,
                stride_sub_blocks,
                sub_per_blk,
                past_sub_blocks,
                b,
                "sparse block_only decode",
            )?;
            *dst = sum;
            total_mass += sum;
        }
        let per_block_mass = if total_mass > 0.0 {
            block_raw
                .into_iter()
                .map(|v| (v / total_mass) as f32)
                .collect()
        } else {
            vec![0.0_f32; req.num_blocks]
        };
        Ok(SparseScoreResult {
            adaptive_step: true,
            block_counts: Vec::new(),
            total_picks: 0,
            per_block_mass,
        })
    }

    fn score_sparse_token_sketch(
        &self,
        io: &StepIo<'_, Cuda>,
        dims: Dims,
        sparse: &SparseExec,
        req: TokenSketchScoreReq<'_>,
    ) -> Result<SparseScoreResult, EngError> {
        let (hq, hkv, hd) = (dims.heads, dims.kv_heads, dims.head_dim);
        let sink = self.config.sink;
        let recent = self.config.recent;
        let bt = self.config.block_tokens;
        let scores_range = sparse.scores_range()?;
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
                scale: req.score_scale,
            },
            SparseScoreData {
                q: req.query,
                basis: sparse.basis_range()?,
                sketch: sparse.sketch_plane(req.plane_idx)?,
                scores: scores_range,
            },
            req.pos_word,
            req.status_word,
        )?;
        let adaptive_step = self.force_adaptive_next.get()
            || (self.config.adaptive_every > 0
                && self
                    .telemetry
                    .borrow()
                    .decode_steps
                    .is_multiple_of(self.config.adaptive_every as u64));
        let topk_shape = SparseTopkShape {
            n_kv_head: hkv,
            cells: self.full_cache_rows,
            top_k: req.chosen_top_k,
            sink,
            recent,
        };
        sparse.launch_topk(
            io.ctx,
            io.stream,
            req.chosen_top_k,
            req.pos_word,
            req.kv_len_word,
            req.status_word,
        )?;
        if adaptive_step {
            io.ctx.sparse_block_mass(
                io.stream,
                SparseBlockMassShape {
                    n_kv_head: hkv,
                    cells: self.full_cache_rows,
                    block_tokens: bt,
                    sink,
                    recent,
                },
                SparseBlockMassData {
                    scores: scores_range,
                    block_sums: sparse.block_sums_range()?,
                },
                req.pos_word,
                req.status_word,
            )?;
        }
        // Read indices + counts (<= 8.5 KiB) for physical slot remap and cluster detection.
        let mut host_idx_bytes = vec![0u8; topk_shape.index_bytes()];
        let mut host_cnt_bytes = vec![0u8; topk_shape.count_bytes()];
        sparse
            .indices_buffer()
            .read_at(io.stream, 0, &mut host_idx_bytes)?;
        sparse
            .counts_buffer()
            .read_at(io.stream, 0, &mut host_cnt_bytes)?;
        {
            let mut host_indices = self.host_indices.borrow_mut();
            let mut host_counts = self.host_counts.borrow_mut();
            for (d, bytes) in host_indices[..hkv * req.row_stride]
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
        let mut block_counts = vec![0_u32; req.num_blocks];
        let mut total_picks = 0_u64;
        {
            let host_indices = self.host_indices.borrow();
            let host_counts = self.host_counts.borrow();
            for (kvh, &cnt_u32) in host_counts.iter().enumerate().take(hkv) {
                let cnt = cnt_u32 as usize;
                let take = cnt.saturating_sub(sink + recent);
                let head_row = &host_indices[kvh * req.row_stride..kvh * req.row_stride + take];
                for &cell in head_row {
                    let b = (cell as usize) / bt;
                    if b < req.num_blocks {
                        block_counts[b] += 1;
                        total_picks += 1;
                    }
                }
            }
        }
        let per_block_mass = if adaptive_step {
            let stride_blocks = sparse.blocks();
            let need_span_bytes = ((hkv - 1) * stride_blocks + req.num_blocks) * 4;
            let mut raw = self.host_scores_raw.borrow_mut();
            if raw.len() < need_span_bytes {
                raw.resize(need_span_bytes, 0);
            }
            sparse
                .block_sums_buffer()?
                .read_at(io.stream, 0, &mut raw[..need_span_bytes])?;
            normalize_block_sums_to_mass(
                &raw[..need_span_bytes],
                hkv,
                stride_blocks,
                req.num_blocks,
                bt,
                sink,
                req.visible_keys,
                recent,
            )
        } else {
            let inv = if total_picks > 0 {
                1.0 / (total_picks as f32)
            } else {
                0.0
            };
            block_counts.iter().map(|&c| (c as f32) * inv).collect()
        };
        Ok(SparseScoreResult {
            adaptive_step,
            block_counts,
            total_picks,
            per_block_mass,
        })
    }

    fn select_sparse_active_blocks(
        &self,
        slot: usize,
        visible_keys: usize,
        num_blocks: usize,
        score: &SparseScoreResult,
    ) -> Vec<usize> {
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
        let expected_hits = (score.total_picks as f32) / (cand_blocks as f32);
        let max_block_hits = ((self.heads_kv * self.config.block_tokens * 3) / 4).max(1) as u32;
        let min_cold_hits = ((expected_hits * 4.0).ceil() as u32)
            .max(24)
            .min(max_block_hits);
        let stages = self.stages.borrow();
        let tracker = stages[slot].tracker();
        let ranked_blocks = rank_sparse_candidates(
            num_blocks,
            visible_keys,
            &self.config,
            &score.per_block_mass,
            &score.block_counts,
        );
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
                cum_mass += score.per_block_mass[b];
            } else if cold_promoted < MAX_COLD_PROMOTIONS_PER_STEP {
                let strong = if score.adaptive_step {
                    (score.per_block_mass[b] >= min_cold_mass && cum_mass < self.config.target_mass)
                        || (rank_idx < 4 && score.per_block_mass[b] >= min_cold_mass * 0.75)
                } else {
                    score.block_counts.get(b).copied().unwrap_or(0) >= min_cold_hits
                };
                if strong {
                    chosen.push(b);
                    cum_mass += score.per_block_mass[b];
                    cold_promoted += 1;
                }
            }
        }
        chosen.sort_unstable();
        chosen
    }

    fn execute_compact_sparse_plan(
        &self,
        io: &StepIo<'_, Cuda>,
        dims: Dims,
        cache: Cache<'_, Cuda>,
        sparse: &SparseExec,
        cs: &mut CompactSlot,
        req: &SparsePlanExecReq<'_>,
    ) -> Result<SparseExecutedPlan, EngError> {
        let bt = self.config.block_tokens;
        let slot = cache.slot;
        let selected_set: BTreeSet<usize> = req.selected_blocks.iter().copied().collect();
        let mut stages = self.stages.borrow_mut();
        let stage = &mut stages[slot];
        let tracker_snap = stage.tracker().snapshot();
        let mut plan = plan_sparse_recall(
            stage,
            req.chain,
            slot,
            bt,
            req.visible_keys,
            req.per_block_mass,
            req.selected_blocks,
        )?;
        // Capture physical slots for demotions before freeing them.
        let mut demote_phys = BTreeMap::new();
        for &(b, _) in &plan.demotions {
            if let Some(p) = cs.phys_of(b) {
                demote_phys.insert(b, p);
            }
        }
        evict_extra_compact_blocks(
            cs,
            stage,
            &tracker_snap,
            &mut plan,
            &mut demote_phys,
            &CompactEvictCtx {
                chain: req.chain,
                config: &self.config,
                slot,
                visible_keys: req.visible_keys,
                selected_set: &selected_set,
            },
        )?;
        let saved_l2p = cs.logical_to_phys.clone();
        let saved_p2l = cs.phys_to_logical.clone();
        let saved_free = cs.free_phys.clone();
        let saved_linear_prefix = cs.linear_hot_prefix_blocks;
        let mut promote_phys = BTreeMap::new();
        for &(b, _) in &plan.demotions {
            let _ = cs.free_logical(b);
        }
        for &(b, _) in &plan.promotions {
            let Some(p) = cs.alloc_phys(b) else {
                cs.logical_to_phys = saved_l2p;
                cs.phys_to_logical = saved_p2l;
                cs.free_phys = saved_free;
                cs.linear_hot_prefix_blocks = saved_linear_prefix;
                stage.tracker_mut().restore_snapshot(tracker_snap);
                return Err(bad_request(format!(
                    "compact slot exhausted promoting block {b}"
                )));
            };
            promote_phys.insert(b, p);
        }
        let planes = kv_planes_with_bases(cache.k, cache.v, cs.scales_offset);
        let stats = match stage.execute_plan_at_versioned(
            io.ctx,
            io.stream,
            &planes,
            cs.hot_cells,
            req.visible_keys,
            &plan,
            |b| demote_phys[&b],
            |b| promote_phys[&b],
            |b| req.chain.block(b).map_or(1, |e| e.version),
            false,
            true,
        ) {
            Ok(stats) => stats,
            Err(err) => {
                cs.logical_to_phys = saved_l2p;
                cs.phys_to_logical = saved_p2l;
                cs.free_phys = saved_free;
                cs.linear_hot_prefix_blocks = saved_linear_prefix;
                stage.tracker_mut().restore_snapshot(tracker_snap);
                return Err(err);
            }
        };
        // Expand all cells of the top `expand_hot_blocks` highest-relevance hot blocks so
        // full semantic/induction blocks in VRAM are attended with exact Q8 KV.
        let (expand_blocks, expand_set) = rank_expand_blocks(
            cs.phys_to_logical.iter().flatten().copied().filter(|&b| {
                b < req.num_blocks && !is_block_protected(b, req.visible_keys, &self.config)
            }),
            stage.tracker(),
            req.per_block_mass,
            sparse.block_only_enabled(),
            self.expand_hot_blocks,
        );
        let hkv = dims.kv_heads;
        let (phys_counts, mid_lens) = if sparse.block_only_enabled() {
            let mut phys_indices_host = self.phys_indices_host.borrow_mut();
            let (mlen, cnt) = fill_block_only_phys_rows(
                &mut phys_indices_host,
                hkv,
                req.exp_row_stride,
                &expand_blocks,
                self.config.sink,
                req.cand_hi,
                req.visible_keys,
                bt,
                req.chosen_top_k + self.expand_hot_blocks * bt,
                |t| cs.phys_of(t / bt).map(|p| (p * bt + (t % bt)) as u32),
            );
            let mut counts = [0_u32; 64];
            let mut lens = [0_usize; 64];
            lens[..hkv].fill(mlen);
            counts[..hkv].fill(cnt);
            (counts, lens)
        } else {
            let host_indices = self.host_indices.borrow();
            let host_counts = self.host_counts.borrow();
            let mut phys_indices_host = self.phys_indices_host.borrow_mut();
            fill_token_sparse_phys_rows(
                &mut phys_indices_host,
                TokenSparseRowLayout {
                    hkv,
                    row_stride: req.row_stride,
                    exp_row_stride: req.exp_row_stride,
                    bt,
                    sink: self.config.sink,
                    recent: self.config.recent,
                    cand_hi: req.cand_hi,
                },
                TokenSparseRowsIn {
                    host_indices: &host_indices,
                    host_counts: &host_counts,
                    expand_blocks: &expand_blocks,
                    expand_set: &expand_set,
                },
                |b| cs.phys_of(b),
                |b| cs.phys_of(b),
            )
        };
        Ok(SparseExecutedPlan {
            cells: cs.hot_cells,
            scales_offset: cs.scales_offset,
            stats,
            phys_counts,
            mid_lens,
        })
    }

    fn execute_uncompacted_sparse_plan(
        &self,
        io: &StepIo<'_, Cuda>,
        dims: Dims,
        cache: Cache<'_, Cuda>,
        sparse: &SparseExec,
        req: &SparsePlanExecReq<'_>,
    ) -> Result<SparseExecutedPlan, EngError> {
        let hkv = dims.kv_heads;
        let hd = dims.head_dim;
        let bt = self.config.block_tokens;
        let slot = cache.slot;
        let mut stages = self.stages.borrow_mut();
        let stage = &mut stages[slot];
        let tracker_snap = stage.tracker().snapshot();
        let plan = plan_sparse_recall(
            stage,
            req.chain,
            slot,
            bt,
            req.visible_keys,
            req.per_block_mass,
            req.selected_blocks,
        )?;
        let scales_offset = plane_scales_offset(self.full_cache_rows, hkv, hd);
        let planes = kv_planes_with_bases(cache.k, cache.v, scales_offset);
        let stats = match stage.execute_plan_at_versioned(
            io.ctx,
            io.stream,
            &planes,
            self.full_cache_rows,
            req.visible_keys,
            &plan,
            |b| b,
            |b| b,
            |b| req.chain.block(b).map_or(1, |e| e.version),
            self.config.zero_evicted,
            true,
        ) {
            Ok(stats) => stats,
            Err(err) => {
                stage.tracker_mut().restore_snapshot(tracker_snap);
                return Err(err);
            }
        };
        let (expand_blocks, expand_set) = rank_expand_blocks(
            (0..req.num_blocks).filter(|&b| {
                !is_block_protected(b, req.visible_keys, &self.config)
                    && matches!(stage.tracker().residency(b), Some(BlockResidency::Hot))
            }),
            stage.tracker(),
            req.per_block_mass,
            sparse.block_only_enabled(),
            self.expand_hot_blocks,
        );
        let (phys_counts, mid_lens) = if sparse.block_only_enabled() {
            let mut phys_indices_host = self.phys_indices_host.borrow_mut();
            let (mlen, cnt) = fill_block_only_phys_rows(
                &mut phys_indices_host,
                hkv,
                req.exp_row_stride,
                &expand_blocks,
                self.config.sink,
                req.cand_hi,
                req.visible_keys,
                bt,
                req.chosen_top_k + self.expand_hot_blocks * bt,
                |t| {
                    matches!(stage.tracker().residency(t / bt), Some(BlockResidency::Hot))
                        .then_some(t as u32)
                },
            );
            let mut counts = [0_u32; 64];
            let mut lens = [0_usize; 64];
            lens[..hkv].fill(mlen);
            counts[..hkv].fill(cnt);
            (counts, lens)
        } else {
            let host_indices = self.host_indices.borrow();
            let host_counts = self.host_counts.borrow();
            let mut phys_indices_host = self.phys_indices_host.borrow_mut();
            fill_token_sparse_phys_rows(
                &mut phys_indices_host,
                TokenSparseRowLayout {
                    hkv,
                    row_stride: req.row_stride,
                    exp_row_stride: req.exp_row_stride,
                    bt,
                    sink: self.config.sink,
                    recent: self.config.recent,
                    cand_hi: req.cand_hi,
                },
                TokenSparseRowsIn {
                    host_indices: &host_indices,
                    host_counts: &host_counts,
                    expand_blocks: &expand_blocks,
                    expand_set: &expand_set,
                },
                |b| matches!(stage.tracker().residency(b), Some(BlockResidency::Hot)).then_some(b),
                Some,
            )
        };
        Ok(SparseExecutedPlan {
            cells: self.full_cache_rows,
            scales_offset,
            stats,
            phys_counts,
            mid_lens,
        })
    }

    fn finalize_sparse_decode(
        &self,
        io: &StepIo<'_, Cuda>,
        dims: Dims,
        cache: Cache<'_, Cuda>,
        sparse: &SparseExec,
        executed: &SparseExecutedPlan,
        req: SparseDecodeFinalizeReq<'_>,
    ) -> Result<(), EngError> {
        let (hq, hkv, hd) = (dims.heads, dims.kv_heads, dims.head_dim);
        let slot = cache.slot;
        {
            let phys_indices_host = self.phys_indices_host.borrow();
            let mut reuse = self.reuse.borrow_mut();
            let r = &mut reuse[slot];
            let expect_recent = req.visible_keys - req.cand_hi;
            let mut all_recent_ok = self.select_every <= 64;
            for (kvh, &mlen) in executed.mid_lens.iter().enumerate().take(hkv) {
                r.mid_phys[kvh].clear();
                r.mid_phys[kvh].extend_from_slice(
                    &phys_indices_host[kvh * req.exp_row_stride..kvh * req.exp_row_stride + mlen],
                );
                if (executed.phys_counts[kvh] as usize) != mlen + expect_recent {
                    all_recent_ok = false;
                }
            }
            r.cached_cand_hi = req.cand_hi;
            r.gpu_written_up_to = req.visible_keys;
            r.steps_since_select = 1;
            r.valid = self.select_every > 1 && all_recent_ok;
            self.enqueue_phys_selection(
                io.stream,
                slot,
                hkv,
                req.exp_row_stride,
                &phys_indices_host,
                &executed.phys_counts,
            )?;
        }
        let phys_idx_bytes = hkv * req.exp_row_stride * 4;
        let phys_idx_range = self.slot_scratch[slot]
            .phys_indices
            .range(0, phys_idx_bytes)?;
        let cnt_range = self.slot_scratch[slot].phys_counts.range(0, hkv * 4)?;
        let us = req.t0.elapsed().as_secs_f64() * 1e6;
        self.telemetry.borrow_mut().record_visit(
            executed.stats.promoted_blocks,
            executed.stats.demoted_blocks,
            req.chosen_top_k,
            us,
        );
        sparse.note_launch(req.plane_idx);
        let code_bytes = executed.cells * hkv * hd;
        let scale_bytes = executed.cells * hkv * (hd / 32) * 2;
        dispatch_sparse_decode(
            io.ctx,
            io.stream,
            req.part,
            SparseDecodeShape {
                n_kv_head: hkv,
                n_head: hq,
                head_dim: hd,
                cells: executed.cells,
                row: req.exp_row_stride,
                scale: dims.scale,
            },
            SparseDecodeData {
                q: req.query,
                k_codes: cache.k.range(0, code_bytes)?,
                k_scales: cache.k.range(executed.scales_offset, scale_bytes)?,
                v_codes: cache.v.range(0, code_bytes)?,
                v_scales: cache.v.range(executed.scales_offset, scale_bytes)?,
                indices: phys_idx_range,
                counts: cnt_range,
                out: req.attended,
                proj: req.has_gate.then_some(req.proj),
                status: req.status_word,
            },
            sparse.score_ordered(),
        )
    }

    /// Records prefill token surrogates not explicitly noted. Ensures `State` expands back to
    /// `full_cache_rows` before a multi-row `prefill`.
    pub(crate) fn expand_for_prefill(
        &self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        state: &mut State,
        p0: usize,
        embed_rows: &[f32],
        hidden: usize,
    ) -> Result<(), EngError> {
        self.record_prefill_tokens(ctx, stream, state, p0, None, embed_rows, hidden)?;
        if self.is_compacted() && !self.is_bounded_hot_pool() {
            self.expand_state_to_full(ctx, stream, state, p0)?;
        }
        Ok(())
    }

    /// Seals prefill `[p0 .. p0 + total_rows)` and demotes cold blocks past
    /// `high_watermark_blocks`. For configured compaction, compacts `State` KV pools in
    /// Arm C (`Sparse`).
    pub(crate) fn seal_prefill(
        &self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        state: &mut State,
        p0: usize,
        total_rows: usize,
    ) -> Result<(), EngError> {
        self.check_latched()?;
        if p0 == 0 {
            self.handle_pending_running_reset_at_zero(ctx, stream, state)?;
        }
        if let Some(sparse) = &self.sparse {
            sparse.note_prefill(p0, total_rows);
        }
        self.force_adaptive_next.set(true);
        self.invalidate_all_reuse();
        if self.is_bounded_hot_pool() || self.cow_backed {
            return Ok(());
        }
        let committed = p0 + total_rows;
        self.demote_and_maybe_compact(ctx, stream, state, committed)
    }

    /// Advances `sketch_prefix` after one decode step at `pos` and triggers Arm D periodic
    /// re-eviction every `block_tokens`. Compacts `State` after Arm C crosses `high_watermark`.
    pub(crate) fn after_decode_step(
        &self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        state: &mut State,
        pos: usize,
    ) -> Result<(), EngError> {
        // A latched executor advances no tracker, writes no compact table and demotes nothing.
        self.check_latched()?;
        if pos == 0 {
            self.handle_pending_running_reset_at_zero(ctx, stream, state)?;
        }
        if let Some(sparse) = &self.sparse {
            sparse.note_appended(pos);
        }
        self.force_adaptive_next.set(false);
        self.telemetry.borrow_mut().decode_steps += 1;
        if let Some(bounded) = &self.bounded {
            // Keep CompactSlot and tracker synchronized during CUDA Graph replay while all blocks
            // remain linearly hot (`0` cold blocks), claiming the exact linear slot `phys == blk`.
            if pos < bounded.hot_pool_rows && !self.has_any_cold_blocks() {
                let bt = self.config.block_tokens;
                let blk = pos / bt;
                let mut compact = self.compact.borrow_mut();
                let mut stages = self.stages.borrow_mut();
                if let Some(slots) = compact.as_mut() {
                    for (slot_idx, cs) in slots.iter_mut().enumerate() {
                        if cs.phys_of(blk).is_none()
                            && cs.has_linear_prefix(blk)
                            && cs.can_claim_linear_phys(blk)
                        {
                            let _ = cs.claim_linear_phys(blk);
                        }
                        if let Some(stage) = stages.get_mut(slot_idx) {
                            stage.tracker_mut().ensure_hot_block(blk, pos + 1);
                        }
                    }
                }
            }
            return Ok(());
        }
        if self.cow_backed {
            return Ok(());
        }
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
        {
            let chain = self.prefix_chain.borrow();
            let mut stages = self.stages.borrow_mut();
            for (slot, stage) in stages.iter_mut().enumerate() {
                let tracker_snap = stage.tracker().snapshot();
                let plan = {
                    let mut tmp = stage.tracker().clone();
                    let p = tmp.observe_and_plan_bounded(
                        committed,
                        &recency,
                        &[],
                        |b| chain.chunk_id(b, slot).unwrap_or([0; 32]),
                        false,
                        |promos, cands| {
                            let cand_meta: Vec<(usize, ChunkId, u64, usize)> = cands
                                .iter()
                                .map(|&(b, cid)| {
                                    let v = chain.block(b).map_or(1, |e| e.version);
                                    let vt = chain.valid_tokens(b).unwrap_or(bt).min(bt);
                                    (b, cid, v, vt)
                                })
                                .collect();
                            stage.admissible_demotion_limit_with_promotions(promos, &cand_meta)
                        },
                    )?;
                    *stage.tracker_mut() = tmp;
                    p
                };
                if plan.demotions.is_empty() && plan.promotions.is_empty() {
                    continue;
                }
                let cache = state.cache(slot)?;
                let scales_offset = plane_scales_offset(cache.rows, self.heads_kv, self.head_dim);
                let planes = kv_planes_with_bases(cache.k, cache.v, scales_offset);
                let stats = match stage.execute_plan_at_versioned(
                    ctx,
                    stream,
                    &planes,
                    cache.rows,
                    committed,
                    &plan,
                    |b| b,
                    |b| b,
                    |b| chain.block(b).map_or(1, |e| e.version),
                    self.config.zero_evicted,
                    true,
                ) {
                    Ok(stats) => stats,
                    Err(err) => {
                        stage.tracker_mut().restore_snapshot(tracker_snap);
                        return Err(err);
                    }
                };
                self.telemetry.borrow_mut().blocks_demoted += stats.demoted_blocks as u64;
                self.telemetry.borrow_mut().blocks_promoted += stats.promoted_blocks as u64;
            }
        }
        self.sync_nvme_resource_ledger();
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

        // Pass 1: pre-allocate all compacted hot buffers across every layer before mutating State.
        let mut prepared = Vec::with_capacity(stages.len());
        for (slot, stage) in stages.iter().enumerate() {
            let _ = state.cache(slot)?;
            let mut cs = CompactSlot::new(
                full_blocks,
                hot_pool_blocks,
                bt,
                self.heads_kv,
                self.head_dim,
            );
            let k_hot = ctx.allocate(hot_plane_bytes)?;
            let v_hot = ctx.allocate(hot_plane_bytes)?;
            for b in 0..num_blocks {
                if matches!(stage.tracker().residency(b), Some(BlockResidency::Hot)) {
                    let _ = cs
                        .alloc_phys(b)
                        .ok_or_else(|| bad_request("hot blocks exceed initial compact pool"))?;
                }
            }
            prepared.push((slot, cs, k_hot, v_hot));
        }

        // Pass 2: zero and copy hot blocks into the pre-allocated buffers.
        for (slot, cs, k_hot, v_hot) in &prepared {
            k_hot.zero_at(stream, 0, hot_plane_bytes)?;
            v_hot.zero_at(stream, 0, hot_plane_bytes)?;
            let cache = state.cache(*slot)?;
            let full_planes = kv_planes_with_bases(cache.k, cache.v, full_scales_offset);
            let hot_planes = kv_planes_with_bases(k_hot, v_hot, hot_scales_offset);

            for b in 0..num_blocks {
                if let Some(phys) = cs.phys_of(b) {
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
        }
        stream.synchronize()?;

        // Pass 3: commit replaced attend caches and `self.compact` atomically once all copies succeed.
        for (slot, cs, k_hot, v_hot) in prepared {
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
        let compact_guard = self.compact.borrow();
        let Some(compact_slots) = compact_guard.as_deref() else {
            return Ok(());
        };
        let bt = self.config.block_tokens;
        let full_plane_bytes =
            plane_bytes(self.full_cache_rows, self.heads_kv, self.head_dim, true);
        let full_scales_offset =
            plane_scales_offset(self.full_cache_rows, self.heads_kv, self.head_dim);
        let mut stages = self.stages.borrow_mut();

        // Pass 1: pre-allocate full buffers across all layers before touching State or trackers.
        let mut prepared_full = self.prealloc_full_planes(ctx, compact_slots.len())?;
        let mut tracker_snaps = Vec::with_capacity(stages.len());
        let mut park_snaps = Vec::with_capacity(stages.len());
        let mut restored_blocks_per_slot: Vec<Vec<usize>> = vec![Vec::new(); stages.len()];

        // Pass 2: copy hot blocks and recall capped blocks into the new full buffers; on any error,
        // roll back every touched tracker and ParkStore snapshot while keeping `State` and
        // `self.compact` intact.
        let stage_res: Result<(), EngError> = (|| {
            let chain = self.prefix_chain.borrow();
            for ((slot, cs), (k_full, v_full)) in compact_slots
                .iter()
                .enumerate()
                .zip(prepared_full.iter_mut())
            {
                k_full.zero_at(stream, 0, full_plane_bytes)?;
                v_full.zero_at(stream, 0, full_plane_bytes)?;
                let hot_cache = state.cache(slot)?;
                let hot_planes = kv_planes_with_bases(hot_cache.k, hot_cache.v, cs.scales_offset);
                let full_planes = kv_planes_with_bases(k_full, v_full, full_scales_offset);

                let stage = &mut stages[slot];
                tracker_snaps.push(stage.tracker_snapshot());
                park_snaps.push(None);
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
                    if let Some(entry) = park_snaps.last_mut() {
                        *entry = Some(stage.park_store_snapshot());
                    }
                    let plan = crate::sched::dormant_recall::RecallPlan {
                        promotions: capped_to_restore.clone(),
                        demotions: Vec::new(),
                        stall_for_recall: true,
                        dormant_mass_share: 1.0,
                        hot_blocks: stage.tracker().hot_blocks() + capped_to_restore.len(),
                        capped_blocks: stage.tracker().capped_blocks() - capped_to_restore.len(),
                    };
                    stage.execute_plan_at_versioned(
                        ctx,
                        stream,
                        &full_planes,
                        self.full_cache_rows,
                        restore_rows,
                        &plan,
                        |b| b,
                        |b| b,
                        |b| chain.block(b).map_or(1, |e| e.version),
                        false,
                        true,
                    )?;
                    restored_blocks_per_slot[slot] =
                        capped_to_restore.into_iter().map(|(b, _)| b).collect();
                }
            }
            stream.synchronize()
        })();

        if let Err(err) = stage_res {
            for (slot, (tsnap, psnap)) in tracker_snaps.into_iter().zip(park_snaps).enumerate() {
                stages[slot].restore_tracker_snapshot(tsnap);
                if let Some(psnap) = psnap {
                    stages[slot].restore_park_store_snapshot(psnap);
                }
            }
            return Err(err);
        }

        // Pass 3: commit tracker hot markings, replace all attend caches, and clear `self.compact`.
        for (slot, (k_full, v_full)) in prepared_full.into_iter().enumerate() {
            for b in restored_blocks_per_slot[slot].iter().copied() {
                stages[slot].tracker_mut().mark_hot(b);
            }
            state.replace_attend_cache(slot, k_full, v_full, self.full_cache_rows)?;
        }
        drop(stages);
        drop(compact_guard);
        let _ = self.compact.borrow_mut().take();
        Ok(())
    }

    pub(crate) fn reset(
        &self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        state: &mut State,
    ) -> Result<(), EngError> {
        // A latched executor replaces no plane, no table and no chain.
        self.check_latched()?;
        #[cfg(unix)]
        self.drain_layer_ahead_prefetch()?;
        if !self.cow_backed
            && let Some(bounded) = &self.bounded
        {
            self.reset_bounded_hot_pool(stream, state, bounded)?;
        } else if !self.cow_backed && self.compact.borrow().is_some() {
            let full_plane_bytes =
                plane_bytes(self.full_cache_rows, self.heads_kv, self.head_dim, true);
            let n_slots = self.stages.borrow().len();
            let full_bufs = self.prealloc_full_planes(ctx, n_slots)?;
            for (k_full, v_full) in &full_bufs {
                k_full.zero_at(stream, 0, full_plane_bytes)?;
                v_full.zero_at(stream, 0, full_plane_bytes)?;
            }
            stream.synchronize()?;
            let _ = self.compact.borrow_mut().take();
            for (slot, (k_full, v_full)) in full_bufs.into_iter().enumerate() {
                state.replace_attend_cache(slot, k_full, v_full, self.full_cache_rows)?;
            }
        }
        self.explicit_token_range.set((0, 0));
        self.pending_running_reset.set(false);
        self.force_adaptive_next.set(true);
        self.invalidate_all_reuse();
        if let Some(sparse) = &self.sparse {
            sparse.note_restore(0);
            sparse.reset_bounds_from(ctx, stream, 0)?;
        }
        *self.current_top_k.borrow_mut() = self.config.top_k;
        *self.initial_recurrent_basis.borrow_mut() = gdn_zero_basis();
        self.prefix_chain.borrow_mut().reset();
        if self.exec_sessions.borrow().is_empty() {
            self.telemetry.borrow_mut().reset();
        }
        for stage in self.stages.borrow_mut().iter_mut() {
            stage.reset()?;
        }
        self.sync_nvme_resource_ledger();
        Ok(())
    }

    /// Synchronizes the active cow-backed session's causal prefix chain and tracker after a
    /// Honeycomb anchor or snapshot restore of `fed` tokens (without touching `State` planes).
    pub(crate) fn note_cow_restored_tokens(
        &self,
        tokens: &[u32],
        fed: usize,
    ) -> Result<(), EngError> {
        self.explicit_token_range.set((0, 0));
        self.pending_running_reset.set(false);
        self.force_adaptive_next.set(true);
        self.invalidate_all_reuse();
        *self.initial_recurrent_basis.borrow_mut() = gdn_zero_basis();
        self.prefix_chain.borrow_mut().reset();
        for stage in self.stages.borrow_mut().iter_mut() {
            stage.reset()?;
        }
        if fed == 0 {
            return Ok(());
        }
        if tokens.len() < fed {
            return Err(bad_request(format!(
                "cow restore of {fed} tokens requires at least {fed} prefix tokens"
            )));
        }
        let atoms: Vec<SequenceAtom> = tokens[..fed]
            .iter()
            .copied()
            .map(SequenceAtom::TokenId)
            .collect();
        self.write_chain_atoms(0, &atoms)?;
        for stage in self.stages.borrow_mut().iter_mut() {
            stage.tracker_mut().seed_hot(fed);
        }
        Ok(())
    }

    /// Synchronizes the active session's dormant tracker and causal prefix chain after a host
    /// `StateSnapshot` is imported directly onto device KV buffers (all `[0..fed)` are resident).
    pub(crate) fn note_imported_snapshot(
        &self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        state: &mut State,
        tokens: Option<&[u32]>,
        fed: usize,
    ) -> Result<(), EngError> {
        self.explicit_token_range.set((0, 0));
        self.pending_running_reset.set(false);
        self.force_adaptive_next.set(true);
        self.invalidate_all_reuse();
        if let Some(sparse) = &self.sparse {
            sparse.note_restore(fed);
            sparse.reset_bounds_from(ctx, stream, fed)?;
        }
        *self.initial_recurrent_basis.borrow_mut() = gdn_zero_basis();
        self.prefix_chain.borrow_mut().reset();
        for stage in self.stages.borrow_mut().iter_mut() {
            stage.reset()?;
        }
        if !self.cow_backed
            && let Some(bounded) = &self.bounded
        {
            let bt = self.config.block_tokens;
            let full_blocks = self.full_cache_rows.div_ceil(bt);
            let n_slots = self.stages.borrow().len();
            let fresh_slots = (0..n_slots)
                .map(|_| {
                    CompactSlot::new(
                        full_blocks,
                        bounded.hot_pool_blocks,
                        bt,
                        self.heads_kv,
                        self.head_dim,
                    )
                })
                .collect();
            *self.compact.borrow_mut() = Some(fresh_slots);
        }
        if fed == 0 {
            return Ok(());
        }
        let Some(toks) = tokens.filter(|t| t.len() >= fed) else {
            return Err(bad_request(format!(
                "imported snapshot of {fed} tokens requires at least {fed} prefix tokens for causal dormant identity"
            )));
        };
        let atoms: Vec<SequenceAtom> = toks[..fed]
            .iter()
            .copied()
            .map(SequenceAtom::TokenId)
            .collect();
        self.write_chain_atoms(0, &atoms)?;
        let bt = self.config.block_tokens;
        let num_blocks = fed.div_ceil(bt);
        for stage in self.stages.borrow_mut().iter_mut() {
            stage.tracker_mut().seed_hot(fed);
        }
        if self.cow_backed {
            return Ok(());
        }
        if let Some(bounded) = &self.bounded {
            if fed > bounded.hot_pool_rows {
                return Err(bad_request(format!(
                    "imported snapshot of {fed} tokens exceeds bounded hot pool rows {}",
                    bounded.hot_pool_rows
                )));
            }
            if let Some(compact_vec) = self.compact.borrow_mut().as_mut() {
                for cs in compact_vec.iter_mut() {
                    for b in 0..num_blocks {
                        if cs.alloc_phys(b) != Some(b) {
                            return Err(bad_request(format!(
                                "bounded compact slot failed linear mapping for imported block {b}"
                            )));
                        }
                    }
                }
            }
            return Ok(());
        }
        if self.config.mode == DormantMode::Exact && num_blocks > self.config.high_watermark_blocks
        {
            self.demote_cold_uncompacted(ctx, stream, state, fed)?;
        }
        Ok(())
    }

    pub(crate) fn reset_running(&self) -> Result<(), EngError> {
        // A latched executor drains no prefetch and sets no pending-reset marker.
        self.check_latched()?;
        #[cfg(unix)]
        self.drain_layer_ahead_prefetch()?;
        // Preserve KV planes, cold tiers, `prefix_chain`, and `sketch_prefix` until the caller
        // either calls `put_back(&kept)` or starts a fresh sequence at position 0.
        self.explicit_token_range.set((0, 0));
        self.pending_running_reset.set(true);
        self.force_adaptive_next.set(true);
        self.invalidate_all_reuse();
        for stage in self.stages.borrow_mut().iter_mut() {
            stage.drain_pending()?;
        }
        Ok(())
    }

    fn put_back_compact(
        &self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        state: &mut State,
        kept_rows: usize,
    ) -> Result<bool, EngError> {
        let bt = self.config.block_tokens;
        let full_blocks = kept_rows / bt;
        let has_partial_tail = !kept_rows.is_multiple_of(bt);
        let keep_blocks = kept_rows.div_ceil(bt);
        let mut compact_guard = self.compact.borrow_mut();
        let Some(compact_vec) = compact_guard.as_mut() else {
            return Ok(false);
        };
        let mut stages = self.stages.borrow_mut();
        for (slot, (cs, stage)) in compact_vec.iter_mut().zip(stages.iter_mut()).enumerate() {
            stage.drain_pending()?;
            for b in keep_blocks..cs.logical_to_phys.len() {
                let _ = cs.free_logical(b);
            }
            if has_partial_tail
                && let Some(BlockResidency::CappedStub { chunk_id }) =
                    stage.tracker().residency(full_blocks)
            {
                let cache = state.cache(slot)?;
                let planes = kv_planes_with_bases(cache.k, cache.v, cs.scales_offset);
                let chain = self.prefix_chain.borrow();
                recall_compact_partial_tail(
                    ctx,
                    stream,
                    stage,
                    cs,
                    &planes,
                    CompactTailRecallParams {
                        chain: &chain,
                        telemetry: &self.telemetry,
                        bt,
                        full_blocks,
                        kept_rows,
                        slot,
                        chunk_id,
                    },
                )?;
            }
            stage.rewind_to(kept_rows, false);
            if has_partial_tail {
                stage.tracker_mut().mark_hot(full_blocks);
            }
        }
        Ok(true)
    }

    fn recall_uncompacted_partial_tail(
        &self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        state: &mut State,
        kept_rows: usize,
        full_blocks: usize,
    ) -> Result<(), EngError> {
        let n_slots = self.stages.borrow().len();
        for slot in 0..n_slots {
            let is_tail_capped = {
                let stages = self.stages.borrow();
                matches!(
                    stages[slot].tracker().residency(full_blocks),
                    Some(BlockResidency::CappedStub { .. })
                )
            };
            if !is_tail_capped {
                continue;
            }
            let cache = state.cache(slot)?;
            let mut stages = self.stages.borrow_mut();
            let stage = &mut stages[slot];
            if let Some(BlockResidency::CappedStub { chunk_id }) =
                stage.tracker().residency(full_blocks)
            {
                let scales_offset = plane_scales_offset(cache.rows, self.heads_kv, self.head_dim);
                let planes = kv_planes_with_bases(cache.k, cache.v, scales_offset);
                let chain = self.prefix_chain.borrow();
                let plan = crate::sched::dormant_recall::RecallPlan {
                    promotions: vec![(full_blocks, chunk_id)],
                    demotions: Vec::new(),
                    stall_for_recall: true,
                    dormant_mass_share: 1.0,
                    hot_blocks: stage.tracker().hot_blocks() + 1,
                    capped_blocks: stage.tracker().capped_blocks() - 1,
                };
                stage.execute_plan_at_versioned(
                    ctx,
                    stream,
                    &planes,
                    cache.rows,
                    kept_rows,
                    &plan,
                    |b| b,
                    |b| b,
                    |b| chain.block(b).map_or(1, |e| e.version),
                    self.config.zero_evicted,
                    true,
                )?;
                stage.tracker_mut().mark_hot(full_blocks);
            }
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
        // A latched executor rewinds no chain, no table and no plane.
        self.check_latched()?;
        #[cfg(unix)]
        self.drain_layer_ahead_prefetch()?;
        self.explicit_token_range.set((0, 0));
        self.pending_running_reset.set(false);
        self.force_adaptive_next.set(true);
        self.invalidate_all_reuse();

        let bt = self.config.block_tokens;
        let full_blocks = kept_rows / bt;
        let has_partial_tail = !kept_rows.is_multiple_of(bt);

        if self.is_compacted()
            && !self.is_bounded_hot_pool()
            && kept_rows <= self.config.sink + self.config.recent
        {
            self.expand_state_to_full(ctx, stream, state, kept_rows)?;
        }

        if self.put_back_compact(ctx, stream, state, kept_rows)? {
            let _ = self
                .prefix_chain
                .borrow_mut()
                .rewind_to(kept_rows, |b, prev| self.basis_for_block(b, prev));
            if let Some(sparse) = &self.sparse {
                sparse.note_restore(kept_rows);
                sparse.reset_bounds_from(ctx, stream, kept_rows)?;
            }
            self.sync_nvme_resource_ledger();
            return Ok(());
        }

        if self.cow_backed {
            let _ = self
                .prefix_chain
                .borrow_mut()
                .rewind_to(kept_rows, |b, prev| self.basis_for_block(b, prev));
            for stage in self.stages.borrow_mut().iter_mut() {
                stage.drain_pending()?;
                stage.rewind_to(kept_rows, false);
                if has_partial_tail {
                    stage.tracker_mut().mark_hot(full_blocks);
                }
            }
            return Ok(());
        }

        // Uncompacted: do NOT recall cold full blocks `< full_blocks`. Recall only a partial
        // tail block if `kept_rows` fell inside a currently cold block, then rewind cold tiers.
        if has_partial_tail {
            self.recall_uncompacted_partial_tail(ctx, stream, state, kept_rows, full_blocks)?;
        }
        let _ = self
            .prefix_chain
            .borrow_mut()
            .rewind_to(kept_rows, |b, prev| self.basis_for_block(b, prev));
        for stage in self.stages.borrow_mut().iter_mut() {
            stage.drain_pending()?;
            stage.rewind_to(kept_rows, false);
            if has_partial_tail {
                stage.tracker_mut().mark_hot(full_blocks);
            }
        }
        if let Some(sparse) = &self.sparse {
            sparse.note_restore(kept_rows);
            sparse.reset_bounds_from(ctx, stream, kept_rows)?;
        }
        self.demote_and_maybe_compact(ctx, stream, state, kept_rows)
    }

    /// Builds a portable production telemetry snapshot across all layers and active sessions.
    pub(crate) fn production_report(&self, state: &State) -> crate::sched::job::DormantReport {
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
                .map(|s| (s.total_hot_blocks() as u64) * block_bytes)
                .sum()
        };
        let peak_park_bytes: u64 = stages.iter().map(DormantRecallStage::peak_park_bytes).sum();
        let nvme_write_bytes: u64 = stages
            .iter()
            .map(DormantRecallStage::nvme_write_bytes)
            .sum();
        let nvme_read_bytes: u64 = stages.iter().map(DormantRecallStage::nvme_read_bytes).sum();
        let mut peer = crate::sched::job::PeerTierReport::default();
        for stage in stages.iter() {
            if let Some(pt) = stage.peer_telemetry() {
                peer.blocks_parked = peer.blocks_parked.saturating_add(pt.blocks_parked_peer);
                peer.blocks_recalled = peer.blocks_recalled.saturating_add(pt.blocks_recalled_peer);
                peer.blocks_spilled = peer
                    .blocks_spilled
                    .saturating_add(pt.blocks_spilled_from_peer);
                peer.bytes_h2p = peer.bytes_h2p.saturating_add(pt.bytes_h2p);
                peer.bytes_p2h = peer.bytes_p2h.saturating_add(pt.bytes_p2h);
                peer.bytes_spilled = peer
                    .bytes_spilled
                    .saturating_add(pt.bytes_spilled_from_peer);
            }
        }
        let mut sorted: Vec<f64> = tel.recall_us.iter().copied().collect();
        sorted.sort_by(f64::total_cmp);
        let recall_us_mean = if sorted.is_empty() {
            0.0
        } else {
            sorted.iter().sum::<f64>() / (sorted.len() as f64)
        };
        crate::sched::job::DormantReport {
            mode: self.config.mode.as_str(),
            compacted,
            hot_kv_bytes,
            dense_kv_bytes,
            peak_park_bytes,
            nvme_write_bytes,
            nvme_read_bytes,
            blocks_demoted: tel.blocks_demoted,
            blocks_promoted: tel.blocks_promoted,
            fault_visits: tel.fault_visits,
            zero_fault_visits: tel.zero_fault_visits,
            recall_us_p50: percentile(&sorted, 0.50).round().max(0.0) as u64,
            recall_us_p95: percentile(&sorted, 0.95).round().max(0.0) as u64,
            recall_us_p99: percentile(&sorted, 0.99).round().max(0.0) as u64,
            recall_us_mean: recall_us_mean.round().max(0.0) as u64,
            recall_us_total: tel.recall_us_total.round().max(0.0) as u64,
            recall_us_samples: tel.recall_us_samples,
            recall_us_window_samples: sorted.len() as u64,
            recall_us_window_cap: MAX_RECALL_SAMPLES as u64,
            cold_waves: tel.cold_waves,
            cold_waves_overlapped: tel.cold_waves_overlapped,
            cold_wave_host_waits: tel.cold_wave_host_waits,
            cold_wave_host_wait_us: tel.cold_wave_host_wait_ns / 1_000,
            prefill_select_us: tel.prefill_select_ns / 1_000,
            prefill_waves_us: tel.prefill_waves_ns / 1_000,
            peer,
        }
    }

    /// Returns aggregate `(direct_nvme_read_bytes, page_cache_read_bytes, read_requests, io_ns, verify_ns, direct_io_active)` across all stages.
    #[cfg(test)]
    pub(crate) fn arm_prefill_gpu_timing(
        &self,
        ctx: &CudaContext,
        max_spans: usize,
    ) -> Result<(), EngError> {
        if max_spans == 0 {
            *self.prefill_gpu_marks.borrow_mut() = None;
            self.prefill_timing_armed.set(false);
            return Ok(());
        }
        let marks = PrefillGpuMarks::new(ctx, max_spans)?;
        *self.prefill_gpu_marks.borrow_mut() = Some(marks);
        self.prefill_timing_armed.set(true);
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn drain_prefill_gpu_timings(
        &self,
        stream: &DeviceStream,
    ) -> Result<PrefillGpuBreakdown, EngError> {
        let mut guard = self.prefill_gpu_marks.borrow_mut();
        match guard.as_mut() {
            Some(marks) => marks.drain(stream),
            None => Ok(PrefillGpuBreakdown::default()),
        }
    }

    #[cfg(test)]
    fn mark_prefill_start(
        &self,
        stream: &DeviceStream,
        kind: PrefillGpuSpanKind,
    ) -> Result<Option<usize>, EngError> {
        if !self.prefill_timing_armed.get() {
            return Ok(None);
        }
        let mut guard = self.prefill_gpu_marks.borrow_mut();
        match guard.as_mut() {
            Some(marks) => marks.record_start(stream, kind),
            None => Ok(None),
        }
    }

    #[cfg(not(test))]
    #[inline]
    fn mark_prefill_start(
        &self,
        _stream: &DeviceStream,
        _kind: PrefillGpuSpanKind,
    ) -> Result<Option<usize>, EngError> {
        Ok(None)
    }

    #[cfg(test)]
    fn mark_prefill_end(&self, stream: &DeviceStream, span: Option<usize>) -> Result<(), EngError> {
        if span.is_none() {
            return Ok(());
        }
        let mut guard = self.prefill_gpu_marks.borrow_mut();
        match guard.as_mut() {
            Some(marks) => marks.record_end(stream, span),
            None => Ok(()),
        }
    }

    #[cfg(not(test))]
    #[inline]
    fn mark_prefill_end(
        &self,
        _stream: &DeviceStream,
        _span: Option<usize>,
    ) -> Result<(), EngError> {
        Ok(())
    }

    #[cfg(test)]
    fn note_prefill_kv8_launch(&self) {
        if !self.prefill_timing_armed.get() {
            return;
        }
        if let Some(marks) = self.prefill_gpu_marks.borrow_mut().as_mut() {
            marks.kv8_launches = marks.kv8_launches.saturating_add(1);
        }
    }

    #[cfg(not(test))]
    #[inline]
    fn note_prefill_kv8_launch(&self) {}

    #[cfg(test)]
    fn note_prefill_wave_launch(&self) {
        if !self.prefill_timing_armed.get() {
            return;
        }
        if let Some(marks) = self.prefill_gpu_marks.borrow_mut().as_mut() {
            marks.wave_launches = marks.wave_launches.saturating_add(1);
        }
    }

    #[cfg(not(test))]
    #[inline]
    fn note_prefill_wave_launch(&self) {}

    #[cfg(test)]
    pub(crate) fn nvme_read_telemetry(&self) -> (u64, u64, u64, u64, u64, bool) {
        let stages = self.stages.borrow();
        #[cfg(unix)]
        {
            (
                stages
                    .iter()
                    .map(DormantRecallStage::nvme_direct_read_bytes)
                    .sum(),
                stages
                    .iter()
                    .map(DormantRecallStage::nvme_page_cache_read_bytes)
                    .sum(),
                stages
                    .iter()
                    .map(DormantRecallStage::nvme_read_requests)
                    .sum(),
                stages.iter().map(DormantRecallStage::nvme_read_io_ns).sum(),
                stages
                    .iter()
                    .map(DormantRecallStage::nvme_read_verify_ns)
                    .sum(),
                stages.iter().any(DormantRecallStage::nvme_direct_io_active),
            )
        }
        #[cfg(not(unix))]
        {
            let _ = stages;
            (0, 0, 0, 0, 0, false)
        }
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
                .map(|s| (s.total_hot_blocks() as u64) * block_bytes)
                .sum()
        };
        let peak_park_bytes: u64 = stages.iter().map(DormantRecallStage::peak_park_bytes).sum();
        let nvme_write_bytes: u64 = stages
            .iter()
            .map(DormantRecallStage::nvme_write_bytes)
            .sum();
        let nvme_read_bytes: u64 = stages.iter().map(DormantRecallStage::nvme_read_bytes).sum();
        drop(stages);
        let (
            nvme_direct_read_bytes,
            nvme_page_cache_read_bytes,
            nvme_read_requests,
            nvme_read_io_ns,
            nvme_read_verify_ns,
            nvme_direct_io_active,
        ) = self.nvme_read_telemetry();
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
        let mut sorted: Vec<f64> = tel.recall_us.iter().copied().collect();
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
            sparse_plane_bytes: self.sparse.as_ref().map_or(0, |s| s.admitted_bytes),
            peak_park_bytes,
            nvme_write_bytes,
            nvme_read_bytes,
            nvme_direct_read_bytes,
            nvme_page_cache_read_bytes,
            nvme_read_requests,
            nvme_read_io_ns,
            nvme_read_verify_ns,
            nvme_direct_io_active,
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
            prefill_select_us: tel.prefill_select_ns / 1_000,
            prefill_waves_us: tel.prefill_waves_ns / 1_000,
            fallbacks: self.sparse.as_ref().map_or(0, SparseExec::fallbacks),
        }
    }
}

impl Drop for StepDormantExecutor {
    fn drop(&mut self) {
        let id = self
            .standalone_nvme_source_id
            .load(std::sync::atomic::Ordering::Acquire);
        if id != 0
            && let Some(ledger) = self.resource_ledger.get_mut().take()
        {
            ledger.clear_local_nvme_budget_for(id);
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
#[derive(Clone, Debug)]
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
    /// Optional authoritative K/V plane format pair. A set value overrides the `q8_kv` bool.
    pub(crate) kv_pair: Option<crate::family::kv_format::KvPlanePair>,
    /// Canonical KV transform / stored-representation metadata for attention visits.
    pub(crate) kv_transform: KvTransformMeta,
    /// Sparse-attention indexer geometry for indexer-scored model visits. Without this geometry,
    /// the layout gives the attention visits no pooled key plane, and the walk refuses the read.
    pub(crate) indexer: Option<QsaIndexerSpec>,
    /// Optional per-attention-visit sliding window spec (e.g., Flint mixed Full + SWA rings). For
    /// `None`, every attention visit uses uniform linear storage (`None`).
    pub(crate) sliding_per_slot: Option<Vec<Option<crate::family::step::layout::SlidingWindow>>>,
    /// Optional per-attention-visit authoritative K/V plane pair overrides (heterogeneous
    /// active-session precision derived from [`KvPrecisionPolicy::pair_for_visit`]).
    pub(crate) visit_kv_pairs: Option<Vec<crate::family::kv_format::KvPlanePair>>,
    /// True for a plan with any attention visit carrying learned attention sinks (`attn_sinks`).
    pub(crate) has_sinks: bool,
    /// Enables single-plane F16 latent KV storage (`Scoring::Latent`).
    pub(crate) single_plane_kv: bool,
    /// `(rot_dims, sections, freq_base, factor, original_context)`.
    pub(crate) rope_params: (usize, [usize; 4], f32, f32, usize),
    pub(crate) model_digest: [u8; 32],
    pub(crate) tokenizer_digest: [u8; 32],
    pub(crate) adapter_digest: [u8; 32],
    pub(crate) rope_digest: [u8; 32],
    pub(crate) tenant_scope: [u8; 32],
    pub(crate) recurrent_kind: RecurrentKind,
}

impl StepPlanSpec {
    pub(crate) fn from_parts(
        family: &'static str,
        slots: [usize; 4],
        heads: [usize; 3],
        q8_default_on: bool,
        rope_params: (usize, [usize; 4], f32, f32, usize),
    ) -> Self {
        let [delta_slots, ring_floats, record_floats, attend_slots] = slots;
        let [heads_q, heads_kv, head_dim] = heads;
        Self::with_geometry(
            family,
            delta_slots,
            ring_floats,
            record_floats,
            attend_slots,
            heads_q,
            heads_kv,
            head_dim,
            q8_default_on,
            rope_params,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn with_geometry(
        family: &'static str,
        delta_slots: usize,
        ring_floats: usize,
        record_floats: usize,
        attend_slots: usize,
        heads_q: usize,
        heads_kv: usize,
        head_dim: usize,
        q8_default_on: bool,
        rope_params: (usize, [usize; 4], f32, f32, usize),
    ) -> Self {
        let mut model_h = Sha256::new();
        model_h.update(b"fifi-step-model-v1");
        model_h.update(family.as_bytes());
        model_h.update((heads_q as u64).to_le_bytes());
        model_h.update((heads_kv as u64).to_le_bytes());
        model_h.update((head_dim as u64).to_le_bytes());
        model_h.update((attend_slots as u64).to_le_bytes());
        model_h.update((delta_slots as u64).to_le_bytes());
        let model_digest: [u8; 32] = model_h.finalize().into();

        let (rot_dims, rope_sections, freq_base, rope_factor, original_context) = rope_params;
        let rope_digest = RopeAndLayoutSpec {
            k_format: q8_format(),
            v_format: q8_format(),
            heads_kv,
            head_dim,
            block_tokens: BLOCK_TOKENS_DEFAULT,
            attend_slots,
            delta_slots,
            rot_dims,
            rope_sections,
            freq_base,
            rope_factor,
            original_context,
        }
        .digest_with_transform(true, KvTransformMeta::NONE);

        Self {
            family,
            delta_slots,
            ring_floats,
            record_floats,
            attend_slots,
            heads_q,
            heads_kv,
            head_dim,
            q8_default_on,
            kv_pair: None,
            kv_transform: KvTransformMeta::NONE,
            indexer: None,
            sliding_per_slot: None,
            visit_kv_pairs: None,
            has_sinks: false,
            single_plane_kv: false,
            rope_params,
            model_digest,
            tokenizer_digest: Sha256::digest(b"fifi-default-tokenizer-v1").into(),
            adapter_digest: Sha256::digest(b"fifi-no-adapter-v1").into(),
            rope_digest,
            tenant_scope: Sha256::digest(b"fifi-default-tenant-v1").into(),
            recurrent_kind: RecurrentKind::DeltaNet,
        }
    }

    /// Sets the recurrent mixer kind (`RecurrentKind::Mamba` vs `RecurrentKind::DeltaNet`).
    pub(crate) fn with_recurrent_kind(mut self, kind: RecurrentKind) -> Self {
        self.recurrent_kind = kind;
        self
    }

    /// Attaches an authoritative K/V plane format pair to this plan spec.
    pub(crate) const fn with_kv_pair(
        mut self,
        kv_pair: crate::family::kv_format::KvPlanePair,
    ) -> Self {
        self.kv_pair = Some(kv_pair);
        self
    }

    /// Binds the plan spec to the one precision resolution the caller already made through
    /// [`crate::family::kv_format::policy::KvPrecisionPolicy::resolve`]. Admission and layout then
    /// consume the resolved pair. They never re-decide or silently downgrade precision.
    pub(crate) const fn with_precision_resolution(
        mut self,
        resolution: &crate::family::kv_format::policy::KvPrecisionResolution,
    ) -> Self {
        self.kv_pair = Some(resolution.effective);
        self
    }

    /// Carries the pair the precision policy resolved on this plan. An indexer-scored plan always
    /// stays on the reference form. Such a plan keeps no pair and refuses a packed one, because
    /// the pair would only mis-size a plan the executor runs as f16.
    pub(crate) fn with_resolved_pair(
        mut self,
        resolution: &crate::family::kv_format::policy::KvPrecisionResolution,
    ) -> Result<Self, EngError> {
        if self.indexer.is_none() {
            self.kv_pair = Some(resolution.effective);
            return Ok(self);
        }
        if super::is_packed_kv_pair(resolution.effective) {
            return Err(EngError::BadRequest(
                "a packed FIFI_STEP_KV_FORMAT pair does not serve an indexer-scored plan".into(),
            ));
        }
        Ok(self)
    }

    /// Attaches canonical KV transform / stored-representation metadata to this plan spec.
    pub(crate) const fn with_kv_transform(mut self, kv_transform: KvTransformMeta) -> Self {
        self.kv_transform = kv_transform;
        self
    }

    /// Declares per-attention-visit sliding window ring bounds (mixed Full + SWA topologies).
    pub(crate) fn with_sliding_per_slot(
        mut self,
        sliding: Vec<Option<crate::family::step::layout::SlidingWindow>>,
    ) -> Result<Self, EngError> {
        if sliding.len() != self.attend_slots {
            return Err(EngError::BadRequest(format!(
                "{}: sliding_per_slot length {} does not match {} attention slots",
                self.family,
                sliding.len(),
                self.attend_slots
            )));
        }
        self.sliding_per_slot = Some(sliding);
        Ok(self)
    }

    /// Returns `true` for a plan where at least one attention visit carries a sliding-window
    /// ring bound.
    pub(crate) fn has_sliding_windows(&self) -> bool {
        self.sliding_per_slot
            .as_deref()
            .is_some_and(|windows| windows.iter().any(Option::is_some))
    }

    /// Declares whether any attention visit carries learned attention sinks (`attn_sinks`).
    pub(crate) const fn with_has_sinks(mut self, has_sinks: bool) -> Self {
        self.has_sinks = has_sinks;
        self
    }

    /// Number of full linear-attention slots (excluding fixed sliding-window rings).
    pub(crate) fn global_attend_slots(&self) -> usize {
        match &self.sliding_per_slot {
            Some(windows) => windows.iter().filter(|w| w.is_none()).count(),
            None => self.attend_slots,
        }
    }

    /// Marks attention visits as single-plane F16 latent KV (`Scoring::Latent`).
    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "consumed by Raon-1 LoopStep migration in #164 Slice 2.3"
        )
    )]
    pub(crate) const fn with_single_plane_kv(mut self) -> Self {
        self.single_plane_kv = true;
        self
    }

    /// Fails closed for dormant KV recall on an unsupported topology (single-plane latent KV,
    /// sliding-window rings, or learned attention sinks).
    pub(crate) fn check_dormant_topology_support(&self) -> Result<(), EngError> {
        if self.single_plane_kv || self.has_sliding_windows() || self.has_sinks {
            return Err(EngError::BadRequest(format!(
                "{}: FIFI_KV_DORMANT_RECALL=1 does not yet support single-plane latent KV, sliding-window rings, or learned attention sinks",
                self.family
            )));
        }
        Ok(())
    }

    /// Refuses a non-indexer plan that resolves an unqualified non-float KV format without
    /// `FIFI_STEP_KV_EXPERIMENTAL=1`.
    pub(crate) fn check_kv_experimental(&self) -> Result<(), EngError> {
        self.check_kv_experimental_with(crate::family::step::step_kv_experimental_opt_in())
    }

    /// Pure core of [`Self::check_kv_experimental`] taking the opt-in flag explicitly.
    pub(crate) fn check_kv_experimental_with(
        &self,
        experimental_opt_in: bool,
    ) -> Result<(), EngError> {
        if self.indexer.is_some() {
            return Ok(());
        }
        crate::family::step::check_spec_kv_experimental(
            self.kv_pair,
            self.q8_default_on,
            self.resolved_kv_pair()?,
            experimental_opt_in,
        )
    }

    /// Refuses unsupported KV formats or dormant topologies before reading model weights.
    pub(crate) fn preflight_card_open(&self) -> Result<(), EngError> {
        self.check_kv_experimental()?;
        if DormantExecConfig::from_env()?.is_some() {
            self.check_dormant_topology_support()?;
        }
        Ok(())
    }

    /// Declares explicit per-attention-visit K/V plane pairs (including per-visit transforms) for
    /// heterogeneous active-session cache precision.
    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "used by heterogeneous StepPlanSpec builders and tests"
        )
    )]
    pub(crate) fn with_visit_kv_pairs(
        mut self,
        pairs: Vec<crate::family::kv_format::KvPlanePair>,
    ) -> Result<Self, EngError> {
        if pairs.len() != self.attend_slots {
            return Err(EngError::BadRequest(format!(
                "{}: visit_kv_pairs length {} does not match {} attention slots",
                self.family,
                pairs.len(),
                self.attend_slots
            )));
        }
        self.visit_kv_pairs = Some(pairs);
        Ok(self)
    }

    /// Declares the sparse-attention indexer of this plan's attention visits.
    pub(crate) fn with_indexer(mut self, indexer: QsaIndexerSpec) -> Self {
        self.indexer = Some(indexer);
        self
    }

    /// Returns the indexer `(ratio, idx_dim)` shared by all sparse visits.
    /// Returns `None` for dense-only attention visits.
    /// Refuses mixed dense and sparse visits, multi-head keys, and conflicting geometries.
    fn indexer_geometry_of_layers(layers: &[Layer]) -> Result<Option<(u32, u32)>, EngError> {
        let mut found: Option<(u32, u32, u32)> = None;
        let (mut dense, mut sparse) = (0usize, 0usize);
        for layer in layers {
            let Mixer::Attend { scoring, .. } = &layer.mixer else {
                continue;
            };
            let Scoring::Sparse { indexer, .. } = scoring else {
                dense += 1;
                continue;
            };
            sparse += 1;
            let g = indexer.geometry;
            if g.key_heads != 1 {
                return Err(EngError::BadRequest(format!(
                    "the shared step pools one indexer key head; the visit declares {}",
                    g.key_heads
                )));
            }
            match found {
                None => found = Some((g.ratio, g.head_dim, g.heads)),
                Some((ratio, idx_dim, heads))
                    if (ratio, idx_dim, heads) != (g.ratio, g.head_dim, g.heads) =>
                {
                    return Err(EngError::BadRequest(
                        "the visits name two indexer geometries; one plan carries one".to_owned(),
                    ));
                }
                Some(_) => {}
            }
        }
        if sparse > 0 && dense > 0 {
            return Err(EngError::BadRequest(format!(
                "the visits mix {sparse} indexer-scored and {dense} dense attention layers; one \
                 plan carries one indexer"
            )));
        }
        Ok(found.map(|(ratio, idx_dim, _)| (ratio, idx_dim)))
    }

    /// The one indexer geometry that the built layers' sparse visits agree on, or `None` for
    /// all-dense attention visits. One plan carries one indexer for all its attention slots.
    /// Thus this function refuses by name visits that mix indexed and dense attention or name
    /// two geometries. A plan must not give a dense visit a pooled key plane or guess between
    /// two geometries.
    #[cfg(test)]
    pub(crate) fn indexer_of_layers(layers: &[Layer]) -> Result<Option<QsaIndexerSpec>, EngError> {
        let Some((ratio, idx_dim)) = Self::indexer_geometry_of_layers(layers)? else {
            return Ok(None);
        };
        let format = crate::family::step::layout::QsaIndexFormat::from_env()?;
        Ok(Some(QsaIndexerSpec::with_format(ratio, idx_dim, format)?))
    }

    /// d3: the planned decision a sparse plan embodies, in the shared row the capability
    /// preflight renders and the execution profile carries. A plan without an indexer has no
    /// such row because there is no sparse decision to record. Stays under cfg(test) while tests
    /// are the only callers. Its documented consumers stay the capability preflight and the
    /// execution profile.
    #[cfg(test)]
    pub(crate) fn sparse_decision(&self) -> Option<crate::family::plan_decision::PlanDecision> {
        self.indexer.map(|i| i.decision(self.attend_slots))
    }

    /// Sets the plan's indexer from the layers it places.
    /// An existing explicit indexer keeps its format on matching `ratio` and `idx_dim`.
    /// A mismatch returns an error.
    pub(crate) fn with_layers_of(mut self, layers: &[Layer]) -> Result<Self, EngError> {
        if let Some((ratio, idx_dim)) = Self::indexer_geometry_of_layers(layers)? {
            if let Some(existing) = self.indexer {
                if existing.ratio != ratio || existing.idx_dim != idx_dim {
                    return Err(EngError::BadRequest(format!(
                        "{}: explicit indexer ({}, {}) does not match layer indexer ({}, {})",
                        self.family, existing.ratio, existing.idx_dim, ratio, idx_dim
                    )));
                }
            } else {
                let format = crate::family::step::layout::QsaIndexFormat::from_env()?;
                let inferred = QsaIndexerSpec::with_format(ratio, idx_dim, format)?;
                self = self.with_indexer(inferred);
            }
        }
        Ok(self)
    }

    /// Whether this plan's KV cache uses 8-bit storage. An indexer-scored plan is always f16
    /// because the sparse read refuses 8-bit keys and values by name. The qualification of a dense
    /// step does not apply to a step with indexed visits. Resolves the active [`KvPlanePair`] for
    /// this plan spec. Uses an explicit `kv_pair`, or otherwise `FIFI_STEP_KV_FORMAT`
    /// or `q8_default_on` within admitted geometry.
    pub(crate) fn resolved_kv_pair(
        &self,
    ) -> Result<crate::family::kv_format::KvPlanePair, EngError> {
        use crate::family::kv_format::{KvFormat, KvPlanePair, KvTransformMeta};
        if let Some(pair) = self.kv_pair {
            return Ok(pair);
        }
        if self.single_plane_kv || self.indexer.is_some() {
            return Ok(KvPlanePair::uniform(KvFormat::F16, KvTransformMeta::NONE));
        }
        super::step_kv_plane_pair_with_default(
            self.heads_q,
            self.heads_kv,
            self.head_dim,
            self.q8_default_on,
        )
    }

    /// Canonical format label for capability and serving telemetry (`"int8-g32"`, `"f16"`, or the
    /// authoritative [`KvPlanePair::spec_tag`] for genuine packed representations).
    pub(crate) fn kv_format_label(&self, q8_kv: bool) -> &'static str {
        if let Some(pair) = self.kv_pair
            && (super::is_packed_kv_pair(pair)
                || (pair.k == crate::family::kv_format::KvFormat::F32
                    && pair.v == crate::family::kv_format::KvFormat::F32))
        {
            return pair.spec_tag();
        }
        if q8_kv { "int8-g32" } else { "f16" }
    }

    /// True for active quantized or packed KV storage. That representation allocates f32 k/v row
    /// scratch alongside packed planes rather than F16 direct append.
    pub(crate) fn q8_kv(&self) -> Result<bool, EngError> {
        if self.single_plane_kv || self.indexer.is_some() {
            return Ok(false);
        }
        // The authoritative pair resolver refuses a malformed override here too, so
        // admission, allocation and execution agree on the refusal.
        Ok(!self.resolved_kv_pair()?.k.is_float())
    }

    /// Returns `true` for an unindexed `Int8G32` KV plane pair, the sole representation
    /// supported by bounded hot-pool dormant recall.
    pub(crate) fn is_int8_g32_kv(&self) -> Result<bool, EngError> {
        if self.indexer.is_some() {
            return Ok(false);
        }
        Ok(self.resolved_kv_pair()? == crate::family::kv_format::KvPlanePair::INT8_G32)
    }

    /// Binds this plan spec to an opened GGUF checkpoint/tokenizer, adapter, and tenant scope.
    pub(crate) fn apply_gguf_identity(
        &mut self,
        header: &GgufHeader,
        adapter_digest: [u8; 32],
        tenant_scope: [u8; 32],
    ) {
        let (model_digest, tokenizer_digest) = gguf_model_and_tokenizer_digests(header);
        self.model_digest = model_digest;
        self.tokenizer_digest = tokenizer_digest;
        self.adapter_digest = adapter_digest;
        self.tenant_scope = tenant_scope;
    }

    pub(crate) fn default_card_tenant_scope(header: &GgufHeader) -> [u8; 32] {
        let mut scope_h = Sha256::new();
        scope_h.update(b"fifi-card-tenant-v1");
        scope_h.update(std::process::id().to_le_bytes());
        scope_h.update(header.file_len().to_le_bytes());
        scope_h.finalize().into()
    }

    pub(crate) fn sync_gguf_identity(
        &mut self,
        dormant: Option<&StepDormantExecutor>,
        header: &GgufHeader,
        with_card_scope: bool,
    ) -> Result<(), EngError> {
        let tenant = if with_card_scope {
            Self::default_card_tenant_scope(header)
        } else {
            self.tenant_scope
        };
        self.apply_gguf_identity(header, self.adapter_digest, tenant);
        // The identity is applied before `set_namespace` can refuse. A latched executor never
        // steps again, so the order is harmless.
        if let Some(d) = dormant {
            d.set_namespace(self.causal_namespace(d.block_tokens()))?;
        }
        Ok(())
    }

    pub(crate) fn causal_namespace(&self, block_tokens: usize) -> CausalChunkNamespace {
        let (rot_dims, rope_sections, freq_base, rope_factor, original_context) = self.rope_params;
        let layout_digest = RopeAndLayoutSpec {
            k_format: q8_format(),
            v_format: q8_format(),
            heads_kv: self.heads_kv,
            head_dim: self.head_dim,
            block_tokens,
            attend_slots: self.attend_slots,
            delta_slots: self.delta_slots,
            rot_dims,
            rope_sections,
            freq_base,
            rope_factor,
            original_context,
        }
        .digest_with_transform(true, KvTransformMeta::NONE);
        let mut rope_h = Sha256::new();
        rope_h.update(self.rope_digest);
        rope_h.update(layout_digest);
        if self.recurrent_kind != RecurrentKind::DeltaNet {
            rope_h.update(self.recurrent_kind.record_role_kind().as_bytes());
        }
        let rope_and_layout_digest: [u8; 32] = rope_h.finalize().into();

        CausalChunkNamespace::from_spec(&CausalNamespaceSpec {
            model_digest: self.model_digest,
            tokenizer_digest: self.tokenizer_digest,
            adapter_digest: self.adapter_digest,
            rope_and_layout_digest,
            tenant_scope: self.tenant_scope,
        })
    }
    pub(crate) fn state_layout(
        &self,
        rows: usize,
        q8_kv: bool,
    ) -> Result<StepStateLayout, EngError> {
        let mut builder = StepStateLayout::builder(rows);
        if self.delta_slots > 0 {
            builder = builder.recurrent_with_kind(
                self.recurrent_kind,
                self.delta_slots,
                self.ring_floats,
                self.record_floats,
            );
        }
        if self.attend_slots > 0 {
            if self.single_plane_kv {
                if q8_kv
                    || self
                        .kv_pair
                        .is_some_and(|p| p != crate::family::kv_format::KvPlanePair::F16)
                {
                    return Err(EngError::BadRequest(format!(
                        "{}: single-plane latent KV requires f16 KV, not {:?}",
                        self.family, self.kv_pair
                    )));
                }
                if self.indexer.is_some()
                    || self.sliding_per_slot.is_some()
                    || self.visit_kv_pairs.is_some()
                {
                    return Err(EngError::BadRequest(format!(
                        "{}: single-plane latent KV cannot be combined with indexer, sliding windows, or per-visit KV overrides",
                        self.family
                    )));
                }
                let shape = KvRowShape {
                    heads_kv: self.heads_kv as u64,
                    head_dim: self.head_dim as u64,
                };
                builder = (0..self.attend_slots).fold(builder, |b, _| {
                    b.push_attention(AttentionSpec::single_plane(KvFormat::F16, shape, None))
                });
                return builder.finalize();
            }
            // The sparse read refuses 8-bit keys and values by name (attend::mix_sparse); an
            // indexed plan that asked for them would build a state that cannot run a token.
            if self.indexer.is_some() && q8_kv {
                return Err(EngError::BadRequest(format!(
                    "{}: an indexer-scored attention visit needs f16 KV, not the 8-bit cache",
                    self.family
                )));
            }
            let (k_fmt, v_fmt) = match self.kv_pair {
                Some(pair) => (pair.k, pair.v),
                None => {
                    if q8_kv
                        && let Ok(pair) = super::step_kv_plane_pair_with_default(
                            self.heads_q,
                            self.heads_kv,
                            self.head_dim,
                            self.q8_default_on,
                        )
                        && super::is_packed_kv_pair(pair)
                    {
                        (pair.k, pair.v)
                    } else {
                        let fmt = if q8_kv { KV_INT8_G32 } else { KvFormat::F16 };
                        (fmt, fmt)
                    }
                }
            };
            let shape = KvRowShape {
                heads_kv: self.heads_kv as u64,
                head_dim: self.head_dim as u64,
            };
            let default_global =
                crate::family::kv_format::KvPlanePair::asymmetric(k_fmt, v_fmt, self.kv_transform);
            let ring_fallback = crate::family::kv_format::KvPlanePair::F16;
            let default_policy = crate::family::kv_format::KvPrecisionPolicy::default();
            if let Some(pairs) = &self.visit_kv_pairs
                && pairs.len() != self.attend_slots
            {
                return Err(EngError::BadRequest(format!(
                    "{}: visit_kv_pairs length {} does not match {} attention slots",
                    self.family,
                    pairs.len(),
                    self.attend_slots
                )));
            }
            let make_spec =
                |slot: usize, sw: Option<crate::family::step::layout::SlidingWindow>| {
                    let pair = match self
                        .visit_kv_pairs
                        .as_ref()
                        .and_then(|pairs| pairs.get(slot))
                        .copied()
                    {
                        Some(explicit) => explicit,
                        None => default_policy.pair_for_visit(
                            slot,
                            sw.is_some(),
                            default_global,
                            ring_fallback,
                        ),
                    };
                    AttentionSpec::asymmetric(pair.k, pair.v, shape, sw)
                        .with_transform(pair.transform)
                };
            builder = match (self.indexer, &self.sliding_per_slot) {
                (Some(indexer), None) => (0..self.attend_slots).fold(builder, |b, slot| {
                    b.push_attention(make_spec(slot, None).with_indexer(indexer))
                }),
                (Some(_), Some(_)) => {
                    return Err(EngError::BadRequest(format!(
                        "{}: sparse indexer attention with mixed sliding windows is not supported",
                        self.family
                    )));
                }
                (None, Some(windows)) => {
                    if windows.len() != self.attend_slots {
                        return Err(EngError::BadRequest(format!(
                            "{}: sliding_per_slot length {} does not match {} attention slots",
                            self.family,
                            windows.len(),
                            self.attend_slots
                        )));
                    }
                    windows.iter().enumerate().fold(builder, |b, (slot, &sw)| {
                        b.push_attention(make_spec(slot, sw))
                    })
                }
                (None, None) => (0..self.attend_slots)
                    .fold(builder, |b, slot| b.push_attention(make_spec(slot, None))),
            };
        }
        builder.finalize()
    }
}

pub(crate) fn step_bytes_per_position(spec: &StepPlanSpec) -> Result<u64, EngError> {
    let q8 = spec.q8_kv()?;
    let dormant = DormantExecConfig::from_env()?;
    if dormant.is_some() {
        if !q8 {
            return Err(EngError::BadRequest(
                "FIFI_KV_DORMANT_RECALL=1 requires FIFI_STEP_KV_FORMAT=q8 and supported GQA geometry (G in {4, 8} at head_dim=256 or G in {8, 16} at head_dim=128)"
                    .into(),
            ));
        }
        if super::is_packed_kv_pair(spec.resolved_kv_pair()?) {
            return Err(EngError::BadRequest(
                "FIFI_KV_DORMANT_RECALL=1 does not support a packed FIFI_STEP_KV_FORMAT pair"
                    .into(),
            ));
        }
        spec.check_dormant_topology_support()?;
    }
    let sparse_per_pos = dormant.as_ref().map_or(0, |c| {
        if c.mode == DormantMode::Exact || c.block_only {
            0
        } else {
            StepDormantExecutor::per_position_bytes(
                spec.global_attend_slots(),
                spec.heads_kv,
                c.rank,
            )
        }
    });
    // Marginal per-position growth (excluding fixed sliding rings when `sliding_per_slot` is set,
    // computed analytically from visit layouts without subregion alignment-aliasing drift).
    let per_position = if spec.sliding_per_slot.is_some() {
        spec.state_layout(1, q8)?.global_kv_bytes_per_position()?
    } else {
        spec.state_layout(1, q8)?.kv_bytes_per_position()?
    };
    per_position.checked_add(sparse_per_pos).ok_or_else(|| {
        EngError::MemoryPlan(format!(
            "{}: step per-position total byte overflow",
            spec.family
        ))
    })
}

/// Total device bytes of a single [`State`] at `rows` KV positions, derived directly from
/// [`StepPlanSpec::state_layout`] and [`State::from_layout`].
fn count_state_bytes(spec: &StepPlanSpec, rows: usize, q8_kv: bool) -> Result<u64, EngError> {
    let count = Count::default();
    let layout = spec.state_layout(rows, q8_kv)?;
    State::from_layout(&count, &layout)?;
    Ok(count.total())
}

/// Planned per-category physical requirement for an admitted step layout, in the order
/// `(GlobalKv, SlidingWindowKv, RecurrentState)`. These are the exact backing figures the state
/// layout allocates at `rows` (the dense admitted capacity). Progressive/VMM starts may materialize
/// less initially. The accounting report keeps planned requirements distinct from actual backing.
pub(crate) fn step_planned_category_bytes(
    spec: &StepPlanSpec,
    rows: usize,
    q8_kv: bool,
) -> Result<(u64, u64, u64), EngError> {
    let layout = spec.state_layout(rows, q8_kv)?;
    let mut global_kv = 0u64;
    let mut sliding_window_kv = 0u64;
    for visit in layout.attention() {
        let visit_bytes = (visit.k_plane_bytes as u64)
            .checked_add(visit.v_plane_bytes as u64)
            .and_then(|v| v.checked_add(visit.index_key_bytes as u64))
            .ok_or_else(|| {
                EngError::MemoryPlan(format!("{}: planned KV category overflow", spec.family))
            })?;
        if visit.sliding.is_some() {
            sliding_window_kv = sliding_window_kv.checked_add(visit_bytes).ok_or_else(|| {
                EngError::MemoryPlan(format!(
                    "{}: planned sliding-window KV overflow",
                    spec.family
                ))
            })?;
        } else {
            global_kv = global_kv.checked_add(visit_bytes).ok_or_else(|| {
                EngError::MemoryPlan(format!("{}: planned global KV overflow", spec.family))
            })?;
        }
    }
    let recurrent_state = (layout.recurrent_slab_bytes() as u64)
        .checked_add(layout.extra_fixed().aligned_bytes as u64)
        .and_then(|v| v.checked_add(layout.qsa_raw_rings_bytes() as u64))
        .ok_or_else(|| {
            EngError::MemoryPlan(format!(
                "{}: planned recurrent category overflow",
                spec.family
            ))
        })?;
    Ok((global_kv, sliding_window_kv, recurrent_state))
}

/// Fixed device bytes per [`State`] independent of KV cache row count (e.g., DeltaNet recurrent
/// rings and records), derived directly from [`StepPlanSpec::state_layout`] and
/// [`State::from_layout`].
pub(crate) fn step_session_fixed_bytes(spec: &StepPlanSpec, q8_kv: bool) -> Result<u64, EngError> {
    let at_one = count_state_bytes(spec, 1, q8_kv)?;
    let at_two = count_state_bytes(spec, 2, q8_kv)?;
    let per_pos = at_two.checked_sub(at_one).ok_or_else(|| {
        EngError::MemoryPlan(format!(
            "{}: canonical state layout byte count was non-monotonic ({at_one} -> {at_two})",
            spec.family
        ))
    })?;
    at_one.checked_sub(per_pos).ok_or_else(|| {
        EngError::MemoryPlan(format!(
            "{}: canonical state layout fixed-byte underflow ({at_one} < {per_pos})",
            spec.family
        ))
    })
}

/// Pure per-position KV byte footprint of a [`StepPlanSpec`] derived from canonical state layout
/// (independent of process environment variables).
pub(crate) fn step_layout_kv_bytes_per_token(
    spec: &StepPlanSpec,
    q8_kv: bool,
) -> Result<u64, EngError> {
    let at_one = count_state_bytes(spec, 1, q8_kv)?;
    let at_two = count_state_bytes(spec, 2, q8_kv)?;
    at_two.checked_sub(at_one).ok_or_else(|| {
        EngError::MemoryPlan(format!(
            "{}: canonical state layout byte count was non-monotonic ({at_one} -> {at_two})",
            spec.family
        ))
    })
}

/// Builds a [`StepProgressiveKvCoordinator`] from a [`StepPlanSpec`] and routed expert geometry
/// using canonical state-layout byte rates (`fixed_kv_base_bytes` and `kv_bytes_per_token`).
#[cfg_attr(
    not(test),
    allow(
        dead_code,
        reason = "shared progressive KV test helper over StepPlanSpec"
    )
)]
pub(crate) fn build_step_progressive_kv(
    spec: &StepPlanSpec,
    q8_kv: bool,
    logical_max_tokens: usize,
    total_arbitrable_bytes: u64,
    geometry: crate::family::mem::phase_residency::ResidencyGeometry,
    env: &StepProgressiveKvEnv,
    phase_spec: Option<PhaseResidencySpec>,
) -> Result<Option<StepProgressiveKvCoordinator>, EngError> {
    let fixed_kv_base_bytes = step_session_fixed_bytes(spec, q8_kv)?;
    let kv_bytes_per_token = step_layout_kv_bytes_per_token(spec, q8_kv)?;
    super::progressive_kv::build_step_progressive_kv_from_rates(
        fixed_kv_base_bytes,
        kv_bytes_per_token,
        logical_max_tokens,
        total_arbitrable_bytes,
        geometry,
        env,
        phase_spec,
    )
}

/// Decomposed multi-session device reserve under an explicit [`DynamicRecurrentReserveConfig`].
///
/// Multi-session serving (`sessions > 1`) can hold up to `sessions + 1` resident [`State`] buffers
/// simultaneously. These buffers are `1` executing in the step, `sessions - 1` parked in other
/// slots, and `1` separate idle part. The idle part's `INITIAL_CELLS` KV planes are never leased
/// from `CellPool`. Under static reserve, this withholds all `sessions` fixed-state footprints,
/// shared [`crate::family::card_fit::SESSION_PLAN_SLACK_BYTES`], and the idle part's
/// `INITIAL_CELLS` KV footprint. Under `FIFI_DYNAMIC_RECURRENT_RESERVE=1`, startup withholds only
/// `min_active_sessions` active slots. That equals
/// `(min_active_sessions - 1) + 1 = min_active_sessions` fixed-state footprints beyond
/// `probe_open`. This unlocks `(sessions - min_active_sessions) * per_session_fixed` bytes for
/// single-session KV and experts. Meanwhile, [`PooledSessions`] tracks additional concurrent
/// sessions via dynamic `CellPool` slack credits.
pub(crate) fn step_pooled_session_reserve_parts_with_policy(
    spec: &StepPlanSpec,
    q8_kv: bool,
    sessions: usize,
    policy: crate::family::pooled_sessions::DynamicRecurrentReserveConfig,
) -> Result<
    (
        crate::family::pooled_sessions::DynamicRecurrentReservePlan,
        u64,
        u64,
    ),
    EngError,
> {
    step_pooled_session_reserve_parts_with_policy_and_default(
        spec,
        q8_kv,
        sessions,
        policy,
        crate::family::pooled_sessions::QUALIFIED_DEFAULT_DYNAMIC_RECURRENT_RESERVE,
    )
}

pub(crate) fn step_pooled_session_reserve_parts_with_policy_and_default(
    spec: &StepPlanSpec,
    q8_kv: bool,
    sessions: usize,
    policy: crate::family::pooled_sessions::DynamicRecurrentReserveConfig,
    qualified_default: bool,
) -> Result<
    (
        crate::family::pooled_sessions::DynamicRecurrentReservePlan,
        u64,
        u64,
    ),
    EngError,
> {
    if sessions <= 1 {
        let zero = crate::family::pooled_sessions::DynamicRecurrentReservePlan {
            reserve_bytes: 0,
            static_reserve_bytes: 0,
            unlocked_bytes: 0,
            backed_active_sessions: sessions.max(1),
            dynamic_credit_sessions: 0,
        };
        return Ok((zero, 0, 0));
    }
    let per_session_fixed = step_session_fixed_bytes(spec, q8_kv)?;
    let idle_total = count_state_bytes(spec, crate::family::cell_pool::INITIAL_CELLS, q8_kv)?;
    let idle_kv_bytes = idle_total.checked_sub(per_session_fixed).ok_or_else(|| {
        EngError::MemoryPlan(format!(
            "{}: idle state layout underflow ({idle_total} < {per_session_fixed})",
            spec.family
        ))
    })?;
    let plan = policy
        .plan_reserve_bytes(per_session_fixed, idle_kv_bytes, sessions, qualified_default)
        .ok_or_else(|| {
            EngError::MemoryPlan(format!(
                "{}: pooled session reserve overflow for {sessions} sessions ({per_session_fixed} B/session + {idle_kv_bytes} B idle KV)",
                spec.family
            ))
        })?;
    Ok((plan, per_session_fixed, idle_kv_bytes))
}

/// Pure policy-parameterized additional device bytes reserved for `sessions` concurrent pooled
/// sessions (`0` for single-session serving).
#[allow(
    dead_code,
    reason = "shared dynamic recurrent reserve helper exercised by CUDA admission and unit tests"
)]
pub(crate) fn step_pooled_session_reserve_with_policy(
    spec: &StepPlanSpec,
    q8_kv: bool,
    sessions: usize,
    policy: crate::family::pooled_sessions::DynamicRecurrentReserveConfig,
) -> Result<u64, EngError> {
    Ok(
        step_pooled_session_reserve_parts_with_policy(spec, q8_kv, sessions, policy)?
            .0
            .reserve_bytes,
    )
}

/// The indexer's own fixed bytes: each indexed visit's open-block raw-key ring plus its first
/// pooled key block. These bytes equal the layout's fixed bytes with the indexer minus the
/// fixed bytes without the indexer. This difference includes the alignment padding the layout
/// charges. A plan without a sparse visit costs nothing. These bytes do not grow with the row
/// count. The ring backs the open block at every capacity, and the block overhang is one block
/// per visit.
pub(crate) fn step_indexer_fixed_bytes(spec: &StepPlanSpec, q8_kv: bool) -> Result<u64, EngError> {
    if spec.indexer.is_none() {
        return Ok(0);
    }
    let indexed = step_session_fixed_bytes(spec, q8_kv)?;
    let mut plain = spec.clone();
    plain.indexer = None;
    let dense = step_session_fixed_bytes(&plain, q8_kv)?;
    indexed.checked_sub(dense).ok_or_else(|| {
        EngError::MemoryPlan(format!(
            "{}: indexer fixed bytes underflow ({indexed} < {dense})",
            spec.family
        ))
    })
}

/// Additional device bytes that must stay free beyond the single-session probe [`State`] for
/// `sessions` concurrent sessions in [`crate::family::pooled_sessions::PooledSessions`].
/// Single-session serving (`sessions <= 1`) builds no `PooledSessions` and no idle part (`0` B).
#[cfg_attr(
    not(test),
    allow(
        dead_code,
        reason = "generic host fallback retained alongside CUDA capability-resolved entrypoint"
    )
)]
pub(crate) fn step_pooled_session_reserve(
    spec: &StepPlanSpec,
    q8_kv: bool,
    sessions: usize,
) -> Result<u64, EngError> {
    let policy = crate::family::pooled_sessions::DynamicRecurrentReserveConfig::from_env()?;
    step_pooled_session_reserve_with_policy(spec, q8_kv, sessions, policy)
}

/// CUDA capability-resolved multi-session reserve matching CUDA step row planning (`!device_is_integrated()`).
pub(crate) fn step_pooled_session_reserve_for_cuda(
    spec: &StepPlanSpec,
    q8_kv: bool,
    sessions: usize,
) -> Result<u64, EngError> {
    let policy = crate::family::pooled_sessions::DynamicRecurrentReserveConfig::from_env()?;
    let qualified_default =
        crate::family::pooled_sessions::DynamicRecurrentReserveConfig::qualified_default_cuda()?;
    Ok(step_pooled_session_reserve_parts_with_policy_and_default(
        spec,
        q8_kv,
        sessions,
        policy,
        qualified_default,
    )?
    .0
    .reserve_bytes)
}

/// External host/storage environment inputs for physical dormant admission planning.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct DormantPhysicalInputs {
    /// Available host RAM budget (`HostFacts::read().spare()`, which already accounts for OS
    /// floor, cgroup limits, and `HostLedger` peer promises).
    pub(crate) host_avail_bytes: Option<u64>,
    /// Free bytes on the filesystem containing `cfg.nvme_dir` (`kv_disk::free_bytes`).
    pub(crate) nvme_fs_free_bytes: Option<u64>,
    /// Maximum rows per prefill piece so the bounded hot pool always covers one active chunk.
    pub(crate) prefill_chunk_rows: usize,
    /// Device bytes the caller can still spend on the dormant GPU plan: its device budget minus
    /// the fixed reservations it already charged. The pre-load startup reserve plan measures no
    /// budget and passes `None`.
    pub(crate) device_kv_budget_bytes: Option<u64>,
}

impl DormantPhysicalInputs {
    pub(crate) fn probe(
        cfg: Option<&DormantExecConfig>,
        prefill_chunk_rows: usize,
    ) -> Result<Self, EngError> {
        let host_avail_bytes = if cfg.is_some() {
            Some(
                crate::family::mem::HostFacts::read("dormant_exec", "dormant physical admission")?
                    .spare(),
            )
        } else {
            None
        };
        let nvme_fs_free_bytes = cfg
            .and_then(|c| c.nvme_dir.as_deref())
            .and_then(crate::family::kv_disk::free_bytes);
        Ok(Self {
            host_avail_bytes,
            nvme_fs_free_bytes,
            prefill_chunk_rows,
            device_kv_budget_bytes: None,
        })
    }
}

/// Physical GPU KV backing mode resolved for dormant recall.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DormantGpuBackingMode {
    Dense,
    BoundedHotPool {
        hot_pool_blocks: usize,
        hot_pool_rows: usize,
        page_cells: usize,
        wave_q_batch: usize,
    },
}

/// Authoritative physical tier breakdown for a dormant-recall admission decision. The admission
/// gate refuses a plan whose bytes exceed the measured device budget. The planner does not.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DormantPhysicalPlan {
    pub(crate) logical_rows: usize,
    pub(crate) logical_blocks: usize,
    pub(crate) logical_kv_bytes: u64,
    pub(crate) backing: DormantGpuBackingMode,
    pub(crate) gpu_kv_bytes: u64,
    pub(crate) gpu_recall_working_set_bytes: u64,
    pub(crate) gpu_simultaneous_bytes: u64,
    pub(crate) gpu_sparse_bytes: u64,
    pub(crate) gpu_total_bytes: u64,
    pub(crate) host_pinned_staging_bytes: u64,
    pub(crate) host_park_commitment_bytes: u64,
    pub(crate) required_cold_bytes: u64,
    pub(crate) effective_ram_cold_bytes: u64,
    pub(crate) nvme_required_bytes: u64,
    pub(crate) nvme_usable_bytes: u64,
    /// Device bytes the caller could still spend on this plan. `None` means the caller measured
    /// no budget.
    pub(crate) device_kv_budget_bytes: Option<u64>,
    /// Session parts this plan funds. Each session part allocates its own bounded-geometry K/V
    /// plane pair of `hot_pool_rows` rows, and staging stays executor-wide.
    pub(crate) sessions: usize,
}

fn align_up_u64(val: u64, align: u64) -> Option<u64> {
    let rem = val % align;
    if rem == 0 {
        Some(val)
    } else {
        val.checked_add(align - rem)
    }
}

/// Per-block metadata overhead charged by `ParkStore` (`ParkKey::byte_len()` for a 1-token block
/// key: `3 * 32 + 4 + sizeof(ParkProfile) + 4 = 105 B`) plus the 32-byte SHA-256 digest in
/// `ParkedPayload::state` (`137 B` total), matching `admissible_demotion_limit_with_promotions`.
const PARK_BLOCK_OVERHEAD_BYTES: u64 =
    (3 * 32 + 4 + std::mem::size_of::<crate::family::parking::ParkProfile>() + 4 + 32) as u64;

fn bounded_hot_geometry_ok(spec: &StepPlanSpec, q8_kv: bool, block_tokens: usize) -> bool {
    q8_kv
        && spec.global_attend_slots() > 0
        && (1..=64).contains(&spec.heads_kv)
        && block_tokens > 0
        && (block_tokens.is_multiple_of(64) || 64usize.is_multiple_of(block_tokens))
        && spec.kv_transform.is_none()
        && !spec.has_sinks
        && !spec.has_sliding_windows()
        && crate::family::step::q8_kv_geometry_ok(spec.heads_q, spec.heads_kv, spec.head_dim)
}

/// Shared bounded recall working-set bytes (paged partial scratch across all `heads_q` plus
/// 4 linear wave-staging planes) for both standalone dormant plans and CoW-backed pools.
fn bounded_working_set_bytes(
    page_cells: usize,
    heads_q: usize,
    heads_kv: usize,
    head_dim: usize,
) -> Result<u64, EngError> {
    let paged_one = attn_q8_part_bytes_for(1, heads_q, head_dim, PAGED_SPLITS)? as u64;
    let paged_total = (BOUNDED_WAVE_Q_BATCH as u64)
        .checked_mul(paged_one)
        .ok_or_else(|| EngError::MemoryPlan("dormant paged scratch overflow".into()))?;
    let wave_stage = 4_u64
        .checked_mul(plane_bytes(page_cells, heads_kv, head_dim, true) as u64)
        .ok_or_else(|| EngError::MemoryPlan("dormant wave stage overflow".into()))?;
    paged_total
        .checked_add(wave_stage)
        .ok_or_else(|| EngError::MemoryPlan("dormant working set overflow".into()))
}

fn sparse_bounded_geometry_ok(
    spec: &StepPlanSpec,
    cfg: &DormantExecConfig,
    logical_rows: usize,
) -> bool {
    cfg.mode != DormantMode::Sparse
        || SparseGeometry {
            n_q_head: spec.heads_q,
            n_kv_head: spec.heads_kv,
            head_dim: spec.head_dim,
            layers: spec.global_attend_slots(),
            capacity: logical_rows,
        }
        .check(&SparseConfig {
            rank: cfg.rank,
            top_k: cfg.max_top_k,
            sink: cfg.sink,
            recent: cfg.recent,
        })
        .is_ok()
}

fn bounded_hot_pool_blocks(cfg: &DormantExecConfig, prefill_chunk_rows: usize) -> usize {
    let bt = cfg.block_tokens.max(1);
    let chunk_blocks = prefill_chunk_rows.div_ceil(bt).saturating_add(1);
    cfg.high_watermark_blocks
        .saturating_add(2)
        .max(chunk_blocks.saturating_add(1))
}

/// Qualified default for automatic hot-pool sizing. Every target keeps the fixed pool until a
/// device receipt covers the budget-sized pool.
fn hot_pool_auto_qualified_default() -> bool {
    false
}

/// Resolves `FIFI_KV_DORMANT_HOT_POOL_AUTO` through the shared tri-state resolver. An explicit
/// value wins and an unset or empty variable takes the qualified default. `0`, `false`, `off` and
/// `no` keep the fixed pool for rollback.
fn hot_pool_auto_from(raw: Option<&str>) -> Result<bool, EngError> {
    crate::env_switch::resolve_tri_state_override(
        "FIFI_KV_DORMANT_HOT_POOL_AUTO",
        None,
        raw,
        hot_pool_auto_qualified_default(),
    )
    .map_err(bad_request)
}

fn hot_pool_auto_wanted() -> Result<bool, EngError> {
    let raw = crate::env_switch::read_env_opt(
        "FIFI_KV_DORMANT_HOT_POOL_AUTO",
        std::env::var("FIFI_KV_DORMANT_HOT_POOL_AUTO"),
    )
    .map_err(bad_request)?;
    hot_pool_auto_from(raw.as_deref())
}

/// Sizes the bounded hot pool against the device budget the caller measured. `floor_blocks` is
/// the fixed pool the watermarks and the prefill chunk require. The pool grows to cover the
/// admitted rows while the whole GPU plan stays inside the budget. A budget that cannot hold the
/// floor keeps the floor, and the admission gate refuses the plan as it does today. A geometry
/// with no attention slots never plans a bounded pool, so the block size is positive here.
fn bounded_hot_pool_blocks_for_budget(
    floor_blocks: usize,
    logical_blocks: usize,
    block_bytes_all_layers: u64,
    fixed_plan_bytes: u64,
    device_kv_budget_bytes: Option<u64>,
) -> usize {
    let Some(budget) = device_kv_budget_bytes else {
        return floor_blocks;
    };
    let pool_budget = budget.saturating_sub(fixed_plan_bytes);
    let budget_blocks =
        usize::try_from(pool_budget / block_bytes_all_layers.max(1)).unwrap_or(usize::MAX);
    logical_blocks.min(budget_blocks).max(floor_blocks)
}

/// Bytes a dense plan spends on its simultaneous compact pool. Sparse mode with VRAM compaction
/// charges these bytes. Every other plan charges zero.
fn dense_simultaneous_bytes(
    spec: &StepPlanSpec,
    cfg: &DormantExecConfig,
    logical_blocks: usize,
    bt: usize,
) -> Result<u64, EngError> {
    if cfg.mode != DormantMode::Sparse
        || !cfg.compact_vram
        || cfg.high_watermark_blocks.saturating_add(2) >= logical_blocks
    {
        return Ok(0);
    }
    let compact_rows = cfg
        .high_watermark_blocks
        .saturating_add(2)
        .checked_mul(bt)
        .ok_or_else(|| EngError::MemoryPlan("dormant simultaneous compact rows overflow".into()))?;
    (spec.global_attend_slots() as u64)
        .checked_mul(2)
        .and_then(|v| {
            v.checked_mul(plane_bytes(compact_rows, spec.heads_kv, spec.head_dim, true) as u64)
        })
        .ok_or_else(|| EngError::MemoryPlan("dormant simultaneous compact overflow".into()))
}

/// Whether a bounded hot pool can back `sessions` session parts at `logical_rows`.
/// Each session part allocates its own bounded-geometry K/V plane pair of `hot_pool_rows` rows,
/// and staging stays executor-wide. One session keeps every mode that plans a pool today. More
/// than one session requires exact mode, because each part then holds its own plane pair.
fn bounded_hot_pool_ok(
    spec: &StepPlanSpec,
    cfg: &DormantExecConfig,
    q8_kv: bool,
    logical_rows: usize,
    prefill_chunk_rows: usize,
    sessions: usize,
) -> bool {
    let bt = cfg.block_tokens.max(1);
    cfg.compact_vram
        && cfg.peer.is_none()
        && (sessions <= 1 || cfg.mode == DormantMode::Exact)
        && bounded_hot_geometry_ok(spec, q8_kv, bt)
        && sparse_bounded_geometry_ok(spec, cfg, logical_rows)
        && bounded_hot_pool_blocks(cfg, prefill_chunk_rows) < logical_rows.div_ceil(bt)
}

fn bounded_page_cells_for(
    logical_rows: usize,
    hot_pool_blocks: usize,
    bt: usize,
) -> Result<usize, EngError> {
    if bt == 0 || !(bt.is_multiple_of(64) || 64usize.is_multiple_of(bt)) {
        return Err(bad_request(format!(
            "bounded_page_cells_for requires block_tokens dividing or multiplying 64 (got {bt})"
        )));
    }
    let max_page_blocks = scale_blocks_for_block_tokens(BOUNDED_MAX_PAGE_BLOCKS, bt);
    let default_page_blocks = scale_blocks_for_block_tokens(BOUNDED_DEFAULT_PAGE_BLOCKS, bt);
    let max_logical = PAGED_SPLITS
        .checked_mul(max_page_blocks)
        .and_then(|v| v.checked_mul(bt))
        .ok_or_else(|| EngError::MemoryPlan("bounded dormant paged capacity overflow".into()))?;
    if logical_rows > max_logical {
        return Err(EngError::MemoryPlan(format!(
            "dormant_exec: logical context {logical_rows} exceeds bounded exact paged ceiling {max_logical}"
        )));
    }
    let tile_blocks = 64usize.div_ceil(bt);
    let min_page_blocks = logical_rows.div_ceil(PAGED_SPLITS * bt).max(tile_blocks);
    let default_blocks = default_page_blocks.min(hot_pool_blocks.max(1));
    let page_blocks = min_page_blocks
        .max(default_blocks)
        .div_ceil(tile_blocks)
        .saturating_mul(tile_blocks)
        .min(max_page_blocks);
    Ok(page_blocks * bt)
}

fn dormant_cold_tier_capacities(
    spec: &StepPlanSpec,
    cfg: &DormantExecConfig,
    block_payload_per_layer: u64,
    inputs: DormantPhysicalInputs,
) -> Result<(u64, u64), EngError> {
    let layers = spec.global_attend_slots().max(1) as u64;
    let per_layer_park = (cfg.park_budget_bytes / layers).max(1);
    let per_block_park_charge = block_payload_per_layer
        .checked_add(PARK_BLOCK_OVERHEAD_BYTES)
        .ok_or_else(|| EngError::MemoryPlan("dormant RAM park block charge overflow".into()))?;
    let ram_blocks_per_layer = per_layer_park / per_block_park_charge.max(1);
    let effective_ram_cold_bytes = layers
        .checked_mul(ram_blocks_per_layer)
        .and_then(|v| v.checked_mul(block_payload_per_layer))
        .ok_or_else(|| EngError::MemoryPlan("dormant RAM cold capacity overflow".into()))?;

    let nvme_usable_bytes = if cfg.nvme_dir.is_some() {
        let Some(free_fs) = inputs.nvme_fs_free_bytes else {
            return Ok((effective_ram_cold_bytes, 0));
        };
        let slab_cap = crate::family::kv_disk::slab_capacity_from_free(cfg.nvme_max_bytes, free_fs)
            .unwrap_or_default();
        let aligned_stride = align_up_u64(block_payload_per_layer, NVME_ALIGN_BYTES)
            .ok_or_else(|| EngError::MemoryPlan("dormant NVMe stride overflow".into()))?;
        let per_layer_cap = slab_cap / layers;
        let nvme_blocks_per_layer = per_layer_cap / aligned_stride.max(1);
        layers
            .checked_mul(nvme_blocks_per_layer)
            .and_then(|v| v.checked_mul(block_payload_per_layer))
            .ok_or_else(|| EngError::MemoryPlan("dormant NVMe usable capacity overflow".into()))?
    } else {
        0
    };
    Ok((effective_ram_cold_bytes, nvme_usable_bytes))
}

fn cow_backed_block_tokens_ok(gpu_cow_on: bool, bt: usize) -> bool {
    gpu_cow_on && kv8_bt_valid_block_tokens(bt)
}

fn dormant_sparse_gpu_bytes(
    spec: &StepPlanSpec,
    cfg: &DormantExecConfig,
    logical_rows: usize,
    logical_blocks: usize,
) -> Result<u64, EngError> {
    if cfg.mode != DormantMode::Sparse {
        return Ok(0);
    }
    let global_slots = spec.global_attend_slots();
    let hkv = spec.heads_kv;
    let hd = spec.head_dim;
    let fixed = StepDormantExecutor::fixed_bytes(hkv, hd, cfg);
    let per_pos = if cfg.block_only {
        0
    } else {
        StepDormantExecutor::per_position_bytes(global_slots, hkv, cfg.rank)
    };
    let block_sums = (logical_blocks as u64)
        .checked_mul(hkv as u64)
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(|| EngError::MemoryPlan("dormant block_sums bytes overflow".into()))?;
    let block_sketch_extra = if cfg.block_sketch {
        let sub_blocks = logical_rows.div_ceil(cfg.effective_block_sketch_sub_tokens()) as u64;
        let bounds = (global_slots as u64)
            .checked_mul(hkv as u64)
            .and_then(|v| v.checked_mul(sub_blocks))
            .and_then(|v| v.checked_mul(2))
            .and_then(|v| v.checked_mul(cfg.rank as u64))
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| EngError::MemoryPlan("dormant block_bounds bytes overflow".into()))?;
        let scores = sub_blocks
            .checked_mul(hkv as u64)
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| EngError::MemoryPlan("dormant block_scores bytes overflow".into()))?;
        bounds
            .checked_add(scores)
            .and_then(|v| {
                v.checked_add(super::sparse_exec::score_partials_bytes(
                    spec.heads_q,
                    cfg.rank,
                ))
            })
            .ok_or_else(|| EngError::MemoryPlan("dormant block_sketch bytes overflow".into()))?
    } else {
        0
    };
    (logical_rows as u64)
        .checked_mul(per_pos)
        .and_then(|v| v.checked_add(fixed))
        .and_then(|v| v.checked_add(block_sums))
        .and_then(|v| v.checked_add(block_sketch_extra))
        .ok_or_else(|| EngError::MemoryPlan("dormant sparse bytes overflow".into()))
}

/// Plans physical GPU, host RAM, pinned staging, and local NVMe requirements for active dormant
/// recall at `logical_rows` with the fixed pool. Fails closed for any tier that cannot cover its
/// commitment. The session planner calls [`plan_dormant_physical_backing_with_auto`] with the
/// resolved switch, so this entry never reads the environment.
/// Only the tests call it, so it compiles with them.
#[cfg(test)]
pub(crate) fn plan_dormant_physical_backing(
    spec: &StepPlanSpec,
    cfg: &DormantExecConfig,
    q8_kv: bool,
    logical_rows: usize,
    sessions: usize,
    inputs: DormantPhysicalInputs,
) -> Result<DormantPhysicalPlan, EngError> {
    plan_dormant_physical_backing_with_auto(spec, cfg, q8_kv, logical_rows, sessions, inputs, false)
}

/// The pool size the automatic sizing switch asks for.
/// `None` means the switch cannot size the pool, so the fixed pool stands.
/// A bad block size from the page-cell probe is the caller's error, so it is returned here.
#[allow(clippy::too_many_arguments)]
fn auto_hot_pool_blocks(
    spec: &StepPlanSpec,
    cfg: &DormantExecConfig,
    logical_rows: usize,
    logical_blocks: usize,
    bt: usize,
    floor_blocks: usize,
    block_bytes_all_layers: u64,
    device_kv_budget_bytes: Option<u64>,
) -> Result<Option<usize>, EngError> {
    if device_kv_budget_bytes.is_none() {
        return Ok(None);
    }
    let hkv = spec.heads_kv;
    let hd = spec.head_dim;
    // Price the bytes the plan spends beside the pool's own KV at the largest page cells this
    // context can use, so the sized plan stays inside the budget for every pool size.
    let page_cells = match bounded_page_cells_for(logical_rows, logical_blocks, bt) {
        Ok(page_cells) => page_cells,
        // Above the paged ceiling the fixed path reports the error.
        Err(err @ EngError::BadRequest(_)) => return Err(err),
        Err(_) => return Ok(None),
    };
    let fixed_plan_bytes = bounded_working_set_bytes(page_cells, spec.heads_q, hkv, hd)?
        .saturating_add(dormant_sparse_gpu_bytes(
            spec,
            cfg,
            logical_rows,
            logical_blocks,
        )?)
        .saturating_add(dense_simultaneous_bytes(spec, cfg, logical_blocks, bt)?);
    Ok(Some(bounded_hot_pool_blocks_for_budget(
        floor_blocks,
        logical_blocks,
        block_bytes_all_layers,
        fixed_plan_bytes,
        device_kv_budget_bytes,
    )))
}

/// Plans the physical backing with the automatic hot-pool sizing switch resolved by the caller.
/// Tests and the pre-load reserve plan do not read the environment.
#[allow(clippy::too_many_arguments)]
pub(crate) fn plan_dormant_physical_backing_with_auto(
    spec: &StepPlanSpec,
    cfg: &DormantExecConfig,
    q8_kv: bool,
    logical_rows: usize,
    sessions: usize,
    inputs: DormantPhysicalInputs,
    hot_pool_auto: bool,
) -> Result<DormantPhysicalPlan, EngError> {
    if !q8_kv {
        return Err(EngError::BadRequest(
            "FIFI_KV_DORMANT_RECALL=1 requires q8 KV format".into(),
        ));
    }
    spec.check_dormant_topology_support()?;
    let bt = cfg.block_tokens.max(1);
    let logical_blocks = logical_rows.div_ceil(bt);
    let global_slots = spec.global_attend_slots();
    let layers = global_slots as u64;
    let hkv = spec.heads_kv;
    let hd = spec.head_dim;
    let block_payload_per_layer = (2 * plane_bytes(bt, hkv, hd, true)) as u64;
    let block_bytes_all_layers = layers
        .checked_mul(block_payload_per_layer)
        .ok_or_else(|| EngError::MemoryPlan("dormant block bytes overflow".into()))?;
    let logical_kv_bytes = layers
        .checked_mul(2)
        .and_then(|v| v.checked_mul(plane_bytes(logical_rows, hkv, hd, true) as u64))
        .ok_or_else(|| EngError::MemoryPlan("dormant logical KV bytes overflow".into()))?;

    let floor_blocks = bounded_hot_pool_blocks(cfg, inputs.prefill_chunk_rows);
    let auto_blocks = if hot_pool_auto {
        auto_hot_pool_blocks(
            spec,
            cfg,
            logical_rows,
            logical_blocks,
            bt,
            floor_blocks,
            block_bytes_all_layers,
            inputs.device_kv_budget_bytes,
        )?
    } else {
        None
    };
    let hot_pool_blocks = auto_blocks.unwrap_or(floor_blocks);
    let gpu_cow_on =
        crate::family::session_park::gpu_cow_wanted_with_default(false).unwrap_or(false);
    // The gate keeps the lane's session policy and main's rule that the pool this plan carries
    // stays under the logical blocks. An automatically sized pool reaches the logical block
    // count when the budget covers every row, and main plans that case as dense.
    let use_bounded = bounded_hot_pool_ok(
        spec,
        cfg,
        q8_kv,
        logical_rows,
        inputs.prefill_chunk_rows,
        sessions,
    ) && hot_pool_blocks < logical_blocks;
    // Every pooled part allocates its own plane pair. A CoW-backed executor keeps one pair, because
    // its parts hold no private planes.
    let pool_sessions: u64 = if cow_backed_block_tokens_ok(gpu_cow_on, bt) {
        1
    } else {
        sessions.max(1) as u64
    };
    // Pooled construction allocates one part, swaps it in, drops the resident state and allocates
    // again, so a transient pool exists beside the funded parts until the first part is dropped.
    // Admission has to cover the peak the executor reaches and not only its steady state, so a
    // plan above one session charges that one extra pool. A single-session plan keeps its charge,
    // because single-session serving builds no pooled part at all.
    let pool_charge_sessions: u64 = if pool_sessions > 1 {
        pool_sessions + 1
    } else {
        pool_sessions
    };

    let (
        backing,
        gpu_kv_bytes,
        gpu_recall_working_set_bytes,
        gpu_simultaneous_bytes,
        gpu_sparse_bytes,
        pinned_blocks_per_layer,
    ) = if use_bounded {
        let hot_pool_rows = hot_pool_blocks
            .checked_mul(bt)
            .ok_or_else(|| EngError::MemoryPlan("dormant hot_pool_rows overflow".into()))?;
        let page_cells = bounded_page_cells_for(logical_rows, hot_pool_blocks, bt)?;
        let wave_q_batch = BOUNDED_WAVE_Q_BATCH;
        let gpu_kv = layers
            .checked_mul(2)
            .and_then(|v| v.checked_mul(plane_bytes(hot_pool_rows, hkv, hd, true) as u64))
            .and_then(|v| v.checked_mul(pool_charge_sessions))
            .ok_or_else(|| EngError::MemoryPlan("dormant hot GPU KV overflow".into()))?;
        let working_set = bounded_working_set_bytes(page_cells, spec.heads_q, hkv, hd)?;
        let sparse_bytes = dormant_sparse_gpu_bytes(spec, cfg, logical_rows, logical_blocks)?;
        (
            DormantGpuBackingMode::BoundedHotPool {
                hot_pool_blocks,
                hot_pool_rows,
                page_cells,
                wave_q_batch,
            },
            gpu_kv,
            working_set,
            0_u64,
            sparse_bytes,
            (page_cells / bt).max(1) as u64,
        )
    } else {
        let sparse_bytes = dormant_sparse_gpu_bytes(spec, cfg, logical_rows, logical_blocks)?;
        let simultaneous = dense_simultaneous_bytes(spec, cfg, logical_blocks, bt)?;
        (
            DormantGpuBackingMode::Dense,
            logical_kv_bytes,
            0_u64,
            simultaneous,
            sparse_bytes,
            MAX_COLD_PROMOTIONS_PER_STEP.max(1) as u64,
        )
    };

    let gpu_total_bytes = gpu_kv_bytes
        .checked_add(gpu_recall_working_set_bytes)
        .and_then(|v| v.checked_add(gpu_simultaneous_bytes))
        .and_then(|v| v.checked_add(gpu_sparse_bytes))
        .ok_or_else(|| EngError::MemoryPlan("dormant total GPU bytes overflow".into()))?;

    let pinned_staging_slots = if use_bounded {
        // Per-layer `stages[slot].pinned` plus the 2-slot shared `BoundedHotExec::cold_ping_pong`.
        layers
            .checked_add(2)
            .ok_or_else(|| EngError::MemoryPlan("dormant pinned slot count overflow".into()))?
    } else {
        layers
    };
    let scores_pinned_bytes = if cfg.mode == DormantMode::Sparse && cfg.block_sketch {
        let sub_blocks = logical_rows.div_ceil(cfg.effective_block_sketch_sub_tokens()) as u64;
        sub_blocks
            .checked_mul(hkv as u64)
            .and_then(|v| v.checked_mul(4))
            .and_then(|v| v.checked_add(4))
            .ok_or_else(|| EngError::MemoryPlan("dormant scores_pinned bytes overflow".into()))?
    } else {
        0
    };
    let host_pinned_staging_bytes = pinned_staging_slots
        .checked_mul(pinned_blocks_per_layer)
        .and_then(|v| v.checked_mul(block_payload_per_layer))
        .and_then(|v| v.checked_add(scores_pinned_bytes))
        .ok_or_else(|| EngError::MemoryPlan("dormant pinned staging bytes overflow".into()))?;

    let kept_hot_blocks = if use_bounded {
        cfg.low_watermark_blocks.min(hot_pool_blocks)
    } else {
        cfg.low_watermark_blocks
    };
    let evicts_cold = if use_bounded {
        logical_blocks > hot_pool_blocks
    } else {
        logical_blocks > cfg.high_watermark_blocks
    };
    let cold_blocks_needed = if evicts_cold {
        logical_blocks.saturating_sub(kept_hot_blocks)
    } else {
        0
    };
    let required_cold_bytes = (cold_blocks_needed as u64)
        .checked_mul(block_bytes_all_layers)
        .ok_or_else(|| EngError::MemoryPlan("dormant required cold bytes overflow".into()))?;

    let (effective_ram_cold_bytes, nvme_usable_bytes) =
        dormant_cold_tier_capacities(spec, cfg, block_payload_per_layer, inputs)?;
    let host_park_commitment_bytes = required_cold_bytes.min(cfg.park_budget_bytes);

    let host_total_required = host_park_commitment_bytes
        .checked_add(host_pinned_staging_bytes)
        .ok_or_else(|| EngError::MemoryPlan("dormant host commitment overflow".into()))?;
    if let Some(host_avail) = inputs.host_avail_bytes
        && host_total_required > host_avail
    {
        return Err(EngError::MemoryPlan(format!(
            "{}: dormant physical admission refused: host RAM commitment {:.1} MiB \
             (park {:.1} MiB + pinned staging {:.1} MiB) exceeds available host spare {:.1} MiB",
            spec.family,
            host_total_required as f64 / (1024.0 * 1024.0),
            host_park_commitment_bytes as f64 / (1024.0 * 1024.0),
            host_pinned_staging_bytes as f64 / (1024.0 * 1024.0),
            host_avail as f64 / (1024.0 * 1024.0),
        )));
    }

    let nvme_required_bytes = required_cold_bytes.saturating_sub(effective_ram_cold_bytes);
    if nvme_required_bytes > nvme_usable_bytes {
        let hint = if cfg.nvme_dir.is_none() {
            "FIFI_KV_DORMANT_NVME_DIR is unset"
        } else {
            "FIFI_KV_DORMANT_NVME_MAX_MIB or local filesystem free space is insufficient"
        };
        return Err(EngError::MemoryPlan(format!(
            "{}: dormant physical admission refused for {logical_rows} logical rows: \
             cold KV requires {:.1} MiB (RAM park holds {:.1} MiB, NVMe needs {:.1} MiB, \
             NVMe usable {:.1} MiB; {hint})",
            spec.family,
            required_cold_bytes as f64 / (1024.0 * 1024.0),
            effective_ram_cold_bytes as f64 / (1024.0 * 1024.0),
            nvme_required_bytes as f64 / (1024.0 * 1024.0),
            nvme_usable_bytes as f64 / (1024.0 * 1024.0),
        )));
    }

    Ok(DormantPhysicalPlan {
        logical_rows,
        logical_blocks,
        logical_kv_bytes,
        backing,
        gpu_kv_bytes,
        gpu_recall_working_set_bytes,
        gpu_simultaneous_bytes,
        gpu_sparse_bytes,
        gpu_total_bytes,
        host_pinned_staging_bytes,
        host_park_commitment_bytes,
        required_cold_bytes,
        effective_ram_cold_bytes,
        nvme_required_bytes,
        nvme_usable_bytes,
        device_kv_budget_bytes: inputs.device_kv_budget_bytes,
        sessions: sessions.max(1),
    })
}

/// Whether the plan keeps every admitted row in the hot pool.
/// Bounded mode requires a pool smaller than the admitted rows, so only a dense plan covers them.
/// A `false` answer is the thrash condition for a prompt longer than the pool.
/// A dense plan still recalls above its high watermark, so this is about pool size only.
fn bounded_pool_covers_admitted_rows(plan: &DormantPhysicalPlan) -> bool {
    matches!(plan.backing, DormantGpuBackingMode::Dense)
}

/// Charges every planned session for the cold blocks its own part parks.
///
/// [`plan_dormant_physical_backing`] prices the cold tiers for the session count it plans and
/// keeps its own GPU pool charge. A start can name more sessions than the pools it reserves.
/// Each session parks its own cold working set, so the required cold bytes scale by
/// `cold_sessions`. The host park commitment stays capped by the park budget. The NVMe
/// requirement derives from the scaled cold bytes. The planner compares the scaled numbers with
/// the measured host and NVMe capacities. A start that admits one session can then be refused.
fn charge_cold_bytes_for_sessions(
    spec: &StepPlanSpec,
    cfg: &DormantExecConfig,
    plan: DormantPhysicalPlan,
    cold_sessions: usize,
    host_avail_bytes: Option<u64>,
) -> Result<DormantPhysicalPlan, EngError> {
    let cold_sessions = cold_sessions.max(1) as u64;
    if cold_sessions == 1 {
        return Ok(plan);
    }
    let required_cold_bytes = plan
        .required_cold_bytes
        .checked_mul(cold_sessions)
        .ok_or_else(|| EngError::MemoryPlan("dormant required cold bytes overflow".into()))?;
    let host_park_commitment_bytes = required_cold_bytes.min(cfg.park_budget_bytes);
    let nvme_required_bytes = required_cold_bytes.saturating_sub(plan.effective_ram_cold_bytes);
    let host_total_required = host_park_commitment_bytes
        .checked_add(plan.host_pinned_staging_bytes)
        .ok_or_else(|| EngError::MemoryPlan("dormant host commitment overflow".into()))?;
    if let Some(host_avail) = host_avail_bytes
        && host_total_required > host_avail
    {
        return Err(EngError::MemoryPlan(format!(
            "{}: dormant physical admission refused: host RAM commitment {:.1} MiB \
             (park {:.1} MiB + pinned staging {:.1} MiB) exceeds available host spare {:.1} MiB",
            spec.family,
            host_total_required as f64 / (1024.0 * 1024.0),
            host_park_commitment_bytes as f64 / (1024.0 * 1024.0),
            plan.host_pinned_staging_bytes as f64 / (1024.0 * 1024.0),
            host_avail as f64 / (1024.0 * 1024.0),
        )));
    }
    if nvme_required_bytes > plan.nvme_usable_bytes {
        let hint = if cfg.nvme_dir.is_none() {
            "FIFI_KV_DORMANT_NVME_DIR is unset"
        } else {
            "FIFI_KV_DORMANT_NVME_MAX_MIB or local filesystem free space is insufficient"
        };
        return Err(EngError::MemoryPlan(format!(
            "{}: dormant physical admission refused for {} logical rows: \
             cold KV requires {:.1} MiB (RAM park holds {:.1} MiB, NVMe needs {:.1} MiB, \
             NVMe usable {:.1} MiB; {hint})",
            spec.family,
            plan.logical_rows,
            required_cold_bytes as f64 / (1024.0 * 1024.0),
            plan.effective_ram_cold_bytes as f64 / (1024.0 * 1024.0),
            nvme_required_bytes as f64 / (1024.0 * 1024.0),
            plan.nvme_usable_bytes as f64 / (1024.0 * 1024.0),
        )));
    }
    Ok(DormantPhysicalPlan {
        required_cold_bytes,
        host_park_commitment_bytes,
        nvme_required_bytes,
        ..plan
    })
}

/// Computes the startup GPU reserve plan using an explicit `DormantExecConfig` (zero env reads).
/// The GPU pool charge follows the planned session count. The cold tiers are charged for every
/// session the start names.
pub(crate) fn dormant_startup_gpu_reserve_plan_with_cfg(
    spec: &StepPlanSpec,
    cfg: &DormantExecConfig,
    target_kv: usize,
    sessions: usize,
    exact_sessions: bool,
    prefill_chunk_rows: usize,
) -> Result<Option<DormantPhysicalPlan>, EngError> {
    if !cfg.compact_vram || cfg.peer.is_some() {
        return Ok(None);
    }
    let q8_kv = spec.is_int8_g32_kv()?;
    // An unnamed session count still reserves one pool: the funded count is unknown here.
    let planned_sessions = if exact_sessions { sessions.max(1) } else { 1 };
    if !bounded_hot_pool_ok(
        spec,
        cfg,
        q8_kv,
        target_kv,
        prefill_chunk_rows,
        planned_sessions,
    ) {
        return Ok(None);
    }
    let inputs = DormantPhysicalInputs::probe(Some(cfg), prefill_chunk_rows)?;
    // The reserve is taken before weights load and measures no device budget, so it plans the
    // fixed pool; the session planner sizes against its measured budget.
    let plan = plan_dormant_physical_backing_with_auto(
        spec,
        cfg,
        q8_kv,
        target_kv,
        planned_sessions,
        inputs,
        false,
    )?;
    // The pool charge stays with the physical plan; the cold tiers follow every named session.
    let host_avail = inputs.host_avail_bytes;
    let plan = charge_cold_bytes_for_sessions(spec, cfg, plan, sessions, host_avail)?;
    match plan.backing {
        DormantGpuBackingMode::BoundedHotPool { .. } => Ok(Some(plan)),
        DormantGpuBackingMode::Dense => Ok(None),
    }
}

/// Computes the startup GPU reserve plan for armed bounded hot-pool dormant recall. Weight loaders
/// (`step/loop_step/serve.rs`) and runtime admission (`family/admission.rs`) then reserve the
/// actual physical hot-pool + staging footprint instead of dense full-context KV bytes.
pub(crate) fn dormant_startup_gpu_reserve_plan(
    spec: &StepPlanSpec,
    target_kv: usize,
    sessions: usize,
    exact_sessions: bool,
    prefill_chunk_rows: usize,
) -> Result<Option<DormantPhysicalPlan>, EngError> {
    let Some(cfg) = DormantExecConfig::from_env()? else {
        return Ok(None);
    };
    dormant_startup_gpu_reserve_plan_with_cfg(
        spec,
        &cfg,
        target_kv,
        sessions,
        exact_sessions,
        prefill_chunk_rows,
    )
}

fn resolve_dormant_or_dense_reserve(
    plan: Option<DormantPhysicalPlan>,
    family: &str,
    base_reserve: u64,
    kv_per_cell: u64,
    dense_fallback_kv: usize,
) -> Result<u64, EngError> {
    if let Some(dormant_plan) = plan {
        base_reserve
            .checked_add(dormant_plan.gpu_total_bytes)
            .ok_or_else(|| {
                EngError::MemoryPlan(format!(
                    "{family}: bounded dormant startup reserve overflow"
                ))
            })
    } else {
        crate::family::step::expert_placement::kv_device_reserve(
            family,
            base_reserve,
            kv_per_cell,
            u64::try_from(dense_fallback_kv).unwrap_or(u64::MAX),
        )
    }
}

/// Resolves startup GPU KV reserve bytes using an explicit [`DormantExecConfig`] (zero
/// env reads). Uses `dormant_target_kv` for applicable bounded hot-pool dormant
/// recall. Otherwise falls back to `base_reserve + kv_per_cell * dense_fallback_kv`
/// via [`crate::family::step::expert_placement::kv_device_reserve`].
#[cfg_attr(not(test), allow(dead_code))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn dormant_startup_gpu_reserve_bytes_with_cfg(
    spec: &StepPlanSpec,
    cfg: &DormantExecConfig,
    base_reserve: u64,
    kv_per_cell: u64,
    dormant_target_kv: usize,
    dense_fallback_kv: usize,
    sessions: usize,
    exact_sessions: bool,
    piece_rows: usize,
) -> Result<u64, EngError> {
    let plan = dormant_startup_gpu_reserve_plan_with_cfg(
        spec,
        cfg,
        dormant_target_kv,
        sessions,
        exact_sessions,
        piece_rows,
    )?;
    resolve_dormant_or_dense_reserve(
        plan,
        spec.family,
        base_reserve,
        kv_per_cell,
        dense_fallback_kv,
    )
}

/// Resolves startup GPU KV reserve bytes through [`dormant_startup_gpu_reserve_plan`] for
/// applicable bounded hot-pool dormant recall (`dormant_target_kv`). Otherwise falls back to
/// `base_reserve + kv_per_cell * dense_fallback_kv` via
/// [`crate::family::step::expert_placement::kv_device_reserve`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn dormant_startup_gpu_reserve_bytes(
    spec: &StepPlanSpec,
    base_reserve: u64,
    kv_per_cell: u64,
    dormant_target_kv: usize,
    dense_fallback_kv: usize,
    sessions: usize,
    exact_sessions: bool,
    piece_rows: usize,
) -> Result<u64, EngError> {
    let plan = dormant_startup_gpu_reserve_plan(
        spec,
        dormant_target_kv,
        sessions,
        exact_sessions,
        piece_rows,
    )?;
    resolve_dormant_or_dense_reserve(
        plan,
        spec.family,
        base_reserve,
        kv_per_cell,
        dense_fallback_kv,
    )
}

/// Returns `true` to bypass progressive-KV initial dense capping (`8192` rows). CUDA step row
/// planning can then plan full logical context directly via bounded hot-pool dormant recall.
#[allow(clippy::too_many_arguments)]
pub(crate) fn dormant_should_bypass_progressive_kv(
    spec: &StepPlanSpec,
    trained: usize,
    requested: Option<usize>,
    sessions: usize,
    exact_sessions: bool,
    prefill_chunk_rows: usize,
    free_vram: u64,
    keep_free: u64,
) -> Result<bool, EngError> {
    let Some(cfg) = DormantExecConfig::from_env()? else {
        return Ok(false);
    };
    if !cfg.compact_vram || cfg.peer.is_some() || (exact_sessions && sessions > 1) {
        return Ok(false);
    }
    let q8_kv = spec.is_int8_g32_kv()?;
    let bt = cfg.block_tokens.max(1);
    let target = requested.map_or(trained, |r| r.min(trained));
    if !bounded_hot_geometry_ok(spec, q8_kv, bt) || !sparse_bounded_geometry_ok(spec, &cfg, target)
    {
        return Ok(false);
    }
    let hot_pool_blocks = bounded_hot_pool_blocks(&cfg, prefill_chunk_rows);
    if hot_pool_blocks >= target.div_ceil(bt) {
        return Ok(false);
    }
    if sessions <= 1 || cfg.mode == DormantMode::Sparse {
        return Ok(true);
    }
    let per_pos = step_bytes_per_position(spec)?;
    let two_session_dense = per_pos
        .saturating_mul(target as u64)
        .saturating_mul(2)
        .saturating_add(keep_free);
    Ok(two_session_dense > free_vram)
}

/// Measured physical-tier capacity and existing commitments for one step admission.
///
/// The device figure is the caller's live free VRAM. The planner subtracts outstanding device
/// commitments because a reservation made but not yet materialized is still owed. The planner
/// charges staging and transient peak bytes because they occupy VRAM before the admitted KV
/// survives. The caller expresses host and local-NVMe spill capacities only for an existing
/// physically-backed tier explicitly authorized for live KV. An absent or unauthorized tier
/// contributes exactly zero bytes. This is a pure value: constructing it performs no I/O
/// and allocates nothing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct StepTierBudget {
    pub(crate) free_device_bytes: u64,
    pub(crate) outstanding_device_bytes: u64,
    pub(crate) staging_device_bytes: u64,
    pub(crate) transient_device_bytes: u64,
    pub(crate) host_available_bytes: Option<u64>,
    pub(crate) host_outstanding_bytes: u64,
    pub(crate) host_kv_authorized: bool,
    pub(crate) local_nvme_available_bytes: Option<u64>,
    pub(crate) local_nvme_outstanding_bytes: u64,
    pub(crate) local_nvme_kv_authorized: bool,
}

impl StepTierBudget {
    /// A device-only snapshot for the legacy scalar planner entrypoints and live starts that do
    /// not yet have a physically-backed host/NVMe KV spill tier.
    pub(crate) const fn device_only(free_device_bytes: u64) -> Self {
        Self {
            free_device_bytes,
            outstanding_device_bytes: 0,
            staging_device_bytes: 0,
            transient_device_bytes: 0,
            host_available_bytes: None,
            host_outstanding_bytes: 0,
            host_kv_authorized: false,
            local_nvme_available_bytes: None,
            local_nvme_outstanding_bytes: 0,
            local_nvme_kv_authorized: false,
        }
    }

    /// Device bytes left for fixed state and admitted KV after existing commitments and the
    /// staging/transient peaks the admission must cover.
    pub(crate) fn device_budget_bytes(&self, family: &str) -> Result<u64, EngError> {
        self.free_device_bytes
            .checked_sub(self.outstanding_device_bytes)
            .and_then(|v| v.checked_sub(self.staging_device_bytes))
            .and_then(|v| v.checked_sub(self.transient_device_bytes))
            .ok_or_else(|| {
                EngError::MemoryPlan(format!(
                    "{family}: tier admission commitments exceed free device bytes \
                     ({} free - {} outstanding - {} staging - {} transient)",
                    self.free_device_bytes,
                    self.outstanding_device_bytes,
                    self.staging_device_bytes,
                    self.transient_device_bytes,
                ))
            })
    }

    /// Authorized, physically-backed host spill capacity after host commitments. Unknown or
    /// unauthorized host capacity is zero, never an assumed OS figure.
    pub(crate) fn host_kv_capacity_bytes(&self, family: &str) -> Result<u64, EngError> {
        if !self.host_kv_authorized {
            return Ok(0);
        }
        let Some(available) = self.host_available_bytes else {
            return Ok(0);
        };
        available
            .checked_sub(self.host_outstanding_bytes)
            .ok_or_else(|| {
                EngError::MemoryPlan(format!(
                    "{family}: host commitments {} exceed available host KV tier {available}",
                    self.host_outstanding_bytes
                ))
            })
    }

    /// Authorized, physically-backed local-NVMe spill capacity after NVMe commitments. Unknown
    /// or unauthorized NVMe capacity is zero, never an assumed filesystem figure.
    pub(crate) fn local_nvme_kv_capacity_bytes(&self, family: &str) -> Result<u64, EngError> {
        if !self.local_nvme_kv_authorized {
            return Ok(0);
        }
        let Some(available) = self.local_nvme_available_bytes else {
            return Ok(0);
        };
        available
            .checked_sub(self.local_nvme_outstanding_bytes)
            .ok_or_else(|| {
                EngError::MemoryPlan(format!(
                    "{family}: local NVMe commitments {} exceed available NVMe KV tier {available}",
                    self.local_nvme_outstanding_bytes
                ))
            })
    }

    /// Derives physical tier capacities from an authoritative [`ResourceLedger`] alongside
    /// the card's live `free_device_bytes`.
    ///
    /// On unified memory, host and accelerator allocations share one
    /// [`PhysicalMemoryDomain::UnifiedMemory`] pool, so any host spill capacity only counts
    /// headroom strictly above `free_device_bytes` (`unified_headroom - device_free`),
    /// preventing double-counting.
    pub(crate) fn from_ledger(
        ledger: &crate::family::mem::ResourceLedger,
        free_device_bytes: u64,
        staging_device_bytes: u64,
        transient_device_bytes: u64,
        allow_host_kv: bool,
        allow_nvme_kv: bool,
    ) -> Self {
        use crate::family::mem::{PhysicalMemoryDomain, moe_context::TierPlan};

        let kv_spec =
            TierPlan::kv_tier_spec_from_ledger(ledger, None, allow_host_kv, allow_nvme_kv);
        let accel_headroom = ledger.domain_headroom(PhysicalMemoryDomain::DiscreteDevice);
        let (bounded_dev, host_available_bytes) = if ledger.topology().is_unified() {
            let unified_headroom = ledger.domain_headroom(PhysicalMemoryDomain::UnifiedMemory);
            let bounded_dev = accel_headroom.min(unified_headroom).min(free_device_bytes);
            let host_extra = allow_host_kv.then_some(unified_headroom.saturating_sub(bounded_dev));
            (bounded_dev, host_extra)
        } else {
            (
                accel_headroom.min(free_device_bytes),
                allow_host_kv.then_some(kv_spec.host_kv_allowed),
            )
        };
        Self {
            free_device_bytes: bounded_dev,
            outstanding_device_bytes: 0,
            staging_device_bytes,
            transient_device_bytes,
            host_available_bytes,
            host_outstanding_bytes: 0,
            host_kv_authorized: allow_host_kv,
            local_nvme_available_bytes: allow_nvme_kv.then_some(kv_spec.nvme_kv_allowed),
            local_nvme_outstanding_bytes: 0,
            local_nvme_kv_authorized: allow_nvme_kv,
        }
    }
}

/// Physical placement of one admitted step KV plan across the device, host and local NVMe.
///
/// `device_positions + host_positions + local_nvme_positions == rows` and each tier's byte figure
/// is exactly its positions times `bytes_per_position`. An unauthorized or unknown tier has zero
/// position and byte figures.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct StepKvTierPlan {
    pub(crate) rows: usize,
    pub(crate) bytes_per_position: u64,
    pub(crate) device_positions: u64,
    pub(crate) host_positions: u64,
    pub(crate) local_nvme_positions: u64,
    pub(crate) device_kv_bytes: u64,
    pub(crate) host_kv_bytes: u64,
    pub(crate) local_nvme_kv_bytes: u64,
    pub(crate) device_budget_bytes: u64,
    pub(crate) device_staging_bytes: u64,
    pub(crate) device_transient_bytes: u64,
    pub(crate) outstanding_device_bytes: u64,
    pub(crate) host_capacity_bytes: u64,
    pub(crate) local_nvme_capacity_bytes: u64,
}

/// Outcome of pure shared-planner admission for a `StepPlanSpec` step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct StepSessionPlan {
    pub(crate) rows: usize,
    pub(crate) funded_sessions: usize,
    pub(crate) backed_recurrent_sessions: usize,
    pub(crate) session_reserve: u64,
    pub(crate) unlocked_recurrent_bytes: u64,
    pub(crate) per_session_fixed: u64,
    pub(crate) idle_kv_bytes: u64,
    pub(crate) dormant_plan: Option<DormantPhysicalPlan>,
    /// Tier placement for non-dormant admission. Dormant recall keeps its own authoritative
    /// [`DormantPhysicalPlan`] that already prices every tier. That plan is never
    /// double-planned here.
    pub(crate) tier_plan: Option<StepKvTierPlan>,
}

#[allow(
    clippy::too_many_arguments,
    reason = "explicit scalar tier admission inputs shared with the existing context planner"
)]
fn plan_step_kv_tiers(
    family: &str,
    rows: usize,
    per_position: u64,
    device_budget: u64,
    fixed: u64,
    host_capacity: u64,
    nvme_capacity: u64,
    tiers: StepTierBudget,
) -> Result<StepKvTierPlan, EngError> {
    let row_count = u64::try_from(rows)
        .map_err(|_| EngError::MemoryPlan(format!("{family}: admitted row count overflow")))?;
    let (device_positions, host_positions, nvme_positions, device_bytes, host_bytes, nvme_bytes) =
        if per_position == 0 {
            (row_count, 0, 0, 0, 0, 0)
        } else {
            let device_for_kv = device_budget.checked_sub(fixed).ok_or_else(|| {
                EngError::MemoryPlan(format!(
                    "{family}: fixed requirements {fixed} exceed device tier budget {device_budget}"
                ))
            })?;
            let host_positions_cap = host_capacity.checked_div(per_position).ok_or_else(|| {
                EngError::MemoryPlan(format!("{family}: host KV tier capacity overflow"))
            })?;
            let nvme_positions_cap = nvme_capacity.checked_div(per_position).ok_or_else(|| {
                EngError::MemoryPlan(format!("{family}: NVMe KV tier capacity overflow"))
            })?;
            let spill_positions_cap = host_positions_cap
                .checked_add(nvme_positions_cap)
                .ok_or_else(|| EngError::MemoryPlan(format!("{family}: tier capacity overflow")))?;
            let spill_allowed = spill_positions_cap
                .checked_mul(per_position)
                .ok_or_else(|| {
                    EngError::MemoryPlan(format!("{family}: spill capacity overflow"))
                })?;
            let kv = crate::family::device_budget::KvPlan {
                positions: row_count,
                bytes_per_position: per_position,
            };
            let split =
                crate::family::tier_budget::split_kv_tiers(device_for_kv, &kv, spill_allowed)
                    .map_err(|err| {
                        EngError::MemoryPlan(format!(
                            "{family}: tier KV admission refused: {err:?}"
                        ))
                    })?;
            let host_positions = split.spill_positions.min(host_positions_cap);
            let nvme_positions = split.spill_positions - host_positions;
            if nvme_positions > nvme_positions_cap {
                return Err(EngError::MemoryPlan(format!(
                    "{family}: local NVMe spill {nvme_positions} positions exceeds its capacity {nvme_positions_cap}"
                )));
            }
            let host_bytes = host_positions
                .checked_mul(per_position)
                .ok_or_else(|| EngError::MemoryPlan(format!("{family}: host KV bytes overflow")))?;
            let nvme_bytes = nvme_positions
                .checked_mul(per_position)
                .ok_or_else(|| EngError::MemoryPlan(format!("{family}: NVMe KV bytes overflow")))?;
            (
                split.vram_positions,
                host_positions,
                nvme_positions,
                split.vram_bytes,
                host_bytes,
                nvme_bytes,
            )
        };
    if device_positions
        .checked_add(host_positions)
        .and_then(|v| v.checked_add(nvme_positions))
        != Some(row_count)
    {
        return Err(EngError::MemoryPlan(format!(
            "{family}: tier positions {device_positions}+{host_positions}+{nvme_positions} do not conserve admitted rows {row_count}"
        )));
    }
    Ok(StepKvTierPlan {
        rows,
        bytes_per_position: per_position,
        device_positions,
        host_positions,
        local_nvme_positions: nvme_positions,
        device_kv_bytes: device_bytes,
        host_kv_bytes: host_bytes,
        local_nvme_kv_bytes: nvme_bytes,
        device_budget_bytes: device_budget,
        device_staging_bytes: tiers.staging_device_bytes,
        device_transient_bytes: tiers.transient_device_bytes,
        outstanding_device_bytes: tiers.outstanding_device_bytes,
        host_capacity_bytes: host_capacity,
        local_nvme_capacity_bytes: nvme_capacity,
    })
}

impl StepKvTierPlan {
    /// Validates that this admitted KV tier split fits within authoritative [`ResourceLedger`]
    /// domain headroom across discrete or unified topologies without double-counting unified
    /// memory.
    pub(crate) fn validate_against_resource_ledger(
        &self,
        ledger: &crate::family::mem::ResourceLedger,
    ) -> Result<(), EngError> {
        use crate::family::mem::PhysicalMemoryDomain;

        let device_need = self
            .device_kv_bytes
            .checked_add(self.device_staging_bytes)
            .and_then(|v| v.checked_add(self.device_transient_bytes))
            .ok_or_else(|| {
                EngError::MemoryPlan("step tier plan: device KV byte sum overflows".into())
            })?;
        if ledger.topology().is_unified() {
            let accel_avail = ledger.domain_headroom(PhysicalMemoryDomain::DiscreteDevice);
            if device_need > accel_avail {
                return Err(EngError::MemoryPlan(format!(
                    "step tier plan: unified device KV {device_need} exceeds working-set headroom {accel_avail}"
                )));
            }
            let unified_need = device_need.checked_add(self.host_kv_bytes).ok_or_else(|| {
                EngError::MemoryPlan("step tier plan: unified KV byte sum overflows".into())
            })?;
            let unified_avail = ledger.domain_headroom(PhysicalMemoryDomain::UnifiedMemory);
            if unified_need > unified_avail {
                return Err(EngError::MemoryPlan(format!(
                    "step tier plan: combined unified KV {unified_need} exceeds unified headroom {unified_avail}"
                )));
            }
        } else {
            let dev_avail = ledger.domain_headroom(PhysicalMemoryDomain::DiscreteDevice);
            if device_need > dev_avail {
                return Err(EngError::MemoryPlan(format!(
                    "step tier plan: device KV {device_need} exceeds device headroom {dev_avail}"
                )));
            }
            if self.host_kv_bytes > 0 {
                let host_avail = ledger.domain_headroom(PhysicalMemoryDomain::HostRam);
                if self.host_kv_bytes > host_avail {
                    return Err(EngError::MemoryPlan(format!(
                        "step tier plan: host KV {} exceeds host headroom {host_avail}",
                        self.host_kv_bytes
                    )));
                }
            }
        }
        if self.local_nvme_kv_bytes > 0 {
            let nvme_avail = ledger.domain_headroom(PhysicalMemoryDomain::LocalNvme);
            if self.local_nvme_kv_bytes > nvme_avail {
                return Err(EngError::MemoryPlan(format!(
                    "step tier plan: local NVMe KV {} exceeds NVMe headroom {nvme_avail}",
                    self.local_nvme_kv_bytes
                )));
            }
        }
        Ok(())
    }
}

pub(crate) fn validate_step_kv_tier_against_ledger(
    tier_plan: Option<&StepKvTierPlan>,
    ledger: Option<&crate::family::mem::ResourceLedger>,
) -> Result<(), EngError> {
    if let (Some(plan), Some(ledger)) = (tier_plan, ledger) {
        plan.validate_against_resource_ledger(ledger)?;
    }
    Ok(())
}

#[cfg(all(feature = "native-cuda", target_os = "linux"))]
pub(crate) fn resolve_vmm_ledger_and_validate_tier(
    ctx: &CudaContext,
    kv_vmm_eligible: bool,
    expert_store: Option<&crate::family::step::expert_store::CompactedExpertStore>,
    tier_plan: Option<&StepKvTierPlan>,
) -> Result<
    (
        crate::kernels::vmm_core::VmmSwitchConfig,
        Option<crate::family::mem::resource_ledger::VmmAdmission>,
    ),
    EngError,
> {
    let vmm_switch_cfg = crate::kernels::vmm_core::VmmSwitchConfig::from_env()?;
    let vmm_ledger = crate::family::step::expert_store::resolve_shared_vmm_ledger(
        ctx,
        vmm_switch_cfg,
        kv_vmm_eligible,
        expert_store,
    )?;
    validate_step_kv_tier_against_ledger(
        tier_plan,
        vmm_ledger.as_ref().map(|a| a.ledger.as_ref()),
    )?;
    Ok((vmm_switch_cfg, vmm_ledger))
}

pub(crate) fn step_planned_categories_if(
    spec: &StepPlanSpec,
    rows: usize,
    q8_kv: bool,
    has_tier_plan: bool,
) -> Result<Option<(u64, u64, u64)>, EngError> {
    if has_tier_plan {
        Ok(Some(step_planned_category_bytes(spec, rows, q8_kv)?))
    } else {
        Ok(None)
    }
}

pub(crate) fn plan_device_kv_tier_against_ledger(
    family: &str,
    rows: usize,
    per_position: u64,
    free_vram: u64,
    keep_free: u64,
    ledger: Option<&crate::family::mem::ResourceLedger>,
) -> Result<StepKvTierPlan, EngError> {
    let tiers = ledger.map_or_else(
        || StepTierBudget::device_only(free_vram),
        |l| StepTierBudget::from_ledger(l, free_vram, 0, 0, false, false),
    );
    let device_budget = tiers.device_budget_bytes(family)?;
    let host_capacity = tiers.host_kv_capacity_bytes(family)?;
    let nvme_capacity = tiers.local_nvme_kv_capacity_bytes(family)?;
    let plan = plan_step_kv_tiers(
        family,
        rows,
        per_position,
        device_budget,
        keep_free,
        host_capacity,
        nvme_capacity,
        tiers,
    )?;
    if let Some(ledger) = ledger {
        plan.validate_against_resource_ledger(ledger)?;
    }
    Ok(plan)
}

#[cfg(all(feature = "native-cuda", target_os = "linux"))]
pub(crate) fn plan_device_kv_tier_for_store(
    ctx: &CudaContext,
    family: &str,
    rows: usize,
    per_position: u64,
    keep_free: u64,
    expert_store: Option<&crate::family::step::expert_store::CompactedExpertStore>,
) -> Result<StepKvTierPlan, EngError> {
    let free = u64::try_from(ctx.memory_info()?.free).unwrap_or(0);
    let ledger = expert_store
        .and_then(crate::family::step::expert_store::CompactedExpertStore::resource_ledger);
    plan_device_kv_tier_against_ledger(
        family,
        rows,
        per_position,
        free,
        keep_free,
        ledger.as_deref(),
    )
}

#[allow(
    dead_code,
    clippy::too_many_arguments,
    reason = "pure default-policy planner entrypoint retained for deterministic unit tests"
)]
pub(crate) fn plan_step_rows_for_free(
    spec: &StepPlanSpec,
    q8_kv: bool,
    per_position: u64,
    dormant_fixed: u64,
    free: u64,
    keep_free: u64,
    trained: usize,
    requested: Option<usize>,
    floor: usize,
    sessions: usize,
    exact_sessions: bool,
    multi_session_supported: bool,
) -> Result<StepSessionPlan, EngError> {
    plan_step_rows_for_free_with_recurrent_policy(
        spec,
        q8_kv,
        per_position,
        dormant_fixed,
        free,
        keep_free,
        trained,
        requested,
        floor,
        sessions,
        exact_sessions,
        multi_session_supported,
        crate::family::pooled_sessions::DynamicRecurrentReserveConfig::default(),
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn plan_step_rows_for_free_with_recurrent_policy(
    spec: &StepPlanSpec,
    q8_kv: bool,
    per_position: u64,
    dormant_fixed: u64,
    free: u64,
    keep_free: u64,
    trained: usize,
    requested: Option<usize>,
    floor: usize,
    sessions: usize,
    exact_sessions: bool,
    multi_session_supported: bool,
    recurrent_policy: crate::family::pooled_sessions::DynamicRecurrentReserveConfig,
) -> Result<StepSessionPlan, EngError> {
    plan_step_rows_for_free_with_recurrent_policy_and_default(
        spec,
        q8_kv,
        per_position,
        dormant_fixed,
        free,
        keep_free,
        trained,
        requested,
        floor,
        sessions,
        exact_sessions,
        multi_session_supported,
        recurrent_policy,
        crate::family::pooled_sessions::QUALIFIED_DEFAULT_DYNAMIC_RECURRENT_RESERVE,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn plan_step_rows_for_free_with_recurrent_policy_and_default(
    spec: &StepPlanSpec,
    q8_kv: bool,
    per_position: u64,
    dormant_fixed: u64,
    free: u64,
    keep_free: u64,
    trained: usize,
    requested: Option<usize>,
    floor: usize,
    sessions: usize,
    exact_sessions: bool,
    multi_session_supported: bool,
    recurrent_policy: crate::family::pooled_sessions::DynamicRecurrentReserveConfig,
    qualified_default: bool,
) -> Result<StepSessionPlan, EngError> {
    plan_step_rows_for_free_with_dormant(
        spec,
        q8_kv,
        per_position,
        dormant_fixed,
        free,
        keep_free,
        trained,
        requested,
        floor,
        sessions,
        exact_sessions,
        multi_session_supported,
        recurrent_policy,
        qualified_default,
        None,
        DormantPhysicalInputs::default(),
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn plan_step_rows_for_free_with_dormant(
    spec: &StepPlanSpec,
    q8_kv: bool,
    per_position: u64,
    dormant_fixed: u64,
    free: u64,
    keep_free: u64,
    trained: usize,
    requested: Option<usize>,
    floor: usize,
    sessions: usize,
    exact_sessions: bool,
    multi_session_supported: bool,
    recurrent_policy: crate::family::pooled_sessions::DynamicRecurrentReserveConfig,
    qualified_default: bool,
    dormant: Option<&DormantExecConfig>,
    dormant_inputs: DormantPhysicalInputs,
) -> Result<StepSessionPlan, EngError> {
    plan_step_rows_for_free_with_tiers(
        spec,
        q8_kv,
        per_position,
        dormant_fixed,
        StepTierBudget::device_only(free),
        keep_free,
        trained,
        requested,
        floor,
        sessions,
        exact_sessions,
        multi_session_supported,
        recurrent_policy,
        qualified_default,
        dormant,
        dormant_inputs,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn plan_step_rows_for_free_with_tiers(
    spec: &StepPlanSpec,
    q8_kv: bool,
    per_position: u64,
    dormant_fixed: u64,
    tiers: StepTierBudget,
    keep_free: u64,
    trained: usize,
    requested: Option<usize>,
    floor: usize,
    sessions: usize,
    exact_sessions: bool,
    multi_session_supported: bool,
    recurrent_policy: crate::family::pooled_sessions::DynamicRecurrentReserveConfig,
    qualified_default: bool,
    dormant: Option<&DormantExecConfig>,
    dormant_inputs: DormantPhysicalInputs,
) -> Result<StepSessionPlan, EngError> {
    let device_budget = tiers.device_budget_bytes(spec.family)?;
    let host_capacity = tiers.host_kv_capacity_bytes(spec.family)?;
    let nvme_capacity = tiers.local_nvme_kv_capacity_bytes(spec.family)?;
    // Only whole positions of an authorized spill tier are admittable; an unusable tail on one
    // tier cannot combine with another tier's tail to make a position that neither can back.
    let whole_positions_bytes = |capacity: u64, tier: &str| -> Result<u64, EngError> {
        if per_position == 0 {
            return Ok(0);
        }
        (capacity / per_position)
            .checked_mul(per_position)
            .ok_or_else(|| {
                EngError::MemoryPlan(format!("{}: {tier} capacity overflow", spec.family))
            })
    };
    let usable_host_capacity = whole_positions_bytes(host_capacity, "host KV")?;
    let usable_nvme_capacity = whole_positions_bytes(nvme_capacity, "local NVMe KV")?;
    let total_budget = device_budget
        .checked_add(usable_host_capacity)
        .and_then(|v| v.checked_add(usable_nvme_capacity))
        .ok_or_else(|| {
            EngError::MemoryPlan(format!("{}: tier admission capacity overflow", spec.family))
        })?;
    // Validate static bounds (`BadRequest`) once up front so invalid context arguments are never
    // masked by a `MemoryPlan` session step-down.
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
    let target = if !multi_session_supported && !exact_sessions {
        1
    } else {
        sessions.max(1)
    };
    let try_plan = |candidate: usize| -> Result<StepSessionPlan, EngError> {
        let (rec_plan, per_session_fixed, idle_kv_bytes) =
            step_pooled_session_reserve_parts_with_policy_and_default(
                spec,
                q8_kv,
                candidate,
                recurrent_policy,
                qualified_default,
            )?;
        let session_reserve = rec_plan.reserve_bytes;
        // With one session nothing else reserves the visit's own fixed bytes: the pooled part is
        // not built (`session_reserve` is zero) and the probe state opens and drops before the
        // free-byte measurement. Charge the indexer's raw ring and its open key block here, so a
        // sparse plan's rows are priced against the bytes its state allocates. With more than one
        // session the pooled part (`per_session_fixed`, measured from the same layout) carries
        // them already.
        let indexer_room = if candidate == 1 {
            step_indexer_fixed_bytes(spec, q8_kv)?
        } else {
            0
        };
        let sliding_room = if candidate == 1 && spec.delta_slots == 0 && spec.has_sliding_windows()
        {
            count_state_bytes(spec, 1, q8_kv)?.saturating_sub(per_position)
        } else {
            0
        };
        let base_fixed = keep_free
            .checked_add(session_reserve)
            .and_then(|v| v.checked_add(indexer_room))
            .and_then(|v| v.checked_add(sliding_room))
            .ok_or_else(|| {
                EngError::MemoryPlan(format!(
                    "{}: reserved memory budget overflow ({keep_free} + {session_reserve} + {indexer_room})",
                    spec.family
                ))
            })?;
        // A bounded plan gives every session part its own hot-pool plane pair, so a part below the
        // pool cannot hold the executor's geometry.
        let bounded_part_rows = dormant
            .filter(|cfg| {
                candidate > 1
                    && bounded_hot_pool_ok(
                        spec,
                        cfg,
                        q8_kv,
                        requested.unwrap_or(trained),
                        dormant_inputs.prefill_chunk_rows,
                        candidate,
                    )
            })
            .map(|cfg| {
                bounded_hot_pool_blocks(cfg, dormant_inputs.prefill_chunk_rows)
                    .saturating_mul(cfg.block_tokens.max(1))
            })
            .unwrap_or(0);
        let effective_floor = if candidate > 1 {
            let min_pool = candidate
                .checked_mul(crate::family::cell_pool::INITIAL_CELLS)
                .ok_or_else(|| {
                    EngError::MemoryPlan(format!(
                        "{}: pooled session minimum KV cell count overflow for {candidate} sessions",
                        spec.family
                    ))
                })?;
            let ceiling_cap = requested.map_or(trained, |req| req.min(trained));
            if min_pool > ceiling_cap {
                return Err(EngError::MemoryPlan(format!(
                    "{}: {candidate} concurrent sessions require at least {min_pool} initial KV cells, exceeding context limit {ceiling_cap}",
                    spec.family
                )));
            }
            if requested.is_none() {
                floor.max(min_pool).max(bounded_part_rows)
            } else {
                floor
            }
        } else {
            floor
        };
        let dormant_inputs = DormantPhysicalInputs {
            device_kv_budget_bytes: Some(device_budget.saturating_sub(base_fixed)),
            ..dormant_inputs
        };
        if let Some(cfg) = dormant {
            spec.check_dormant_topology_support()?;
            let bt = cfg.block_tokens.max(1);
            let global_slots = spec.global_attend_slots();
            let hot_pool_blocks = bounded_hot_pool_blocks(cfg, dormant_inputs.prefill_chunk_rows);
            let bounded_eligible = bounded_hot_pool_ok(
                spec,
                cfg,
                q8_kv,
                requested.unwrap_or(trained),
                dormant_inputs.prefill_chunk_rows,
                candidate,
            );
            let target_rows = if let Some(req) = requested {
                req
            } else {
                let block_payload_per_layer =
                    (2 * plane_bytes(bt, spec.heads_kv, spec.head_dim, true)) as u64;
                let block_bytes_all_layers =
                    (global_slots.max(1) as u64).saturating_mul(block_payload_per_layer);
                let (eff_ram_cold, nvme_usable) = dormant_cold_tier_capacities(
                    spec,
                    cfg,
                    block_payload_per_layer,
                    dormant_inputs,
                )?;
                let max_cold_rows =
                    |kept_hot_blocks: usize, pinned_slots: u64, pinned_blocks: u64| -> usize {
                        let pinned_bytes = pinned_slots
                            .saturating_mul(pinned_blocks)
                            .saturating_mul(block_payload_per_layer);
                        let ram_cold = match dormant_inputs.host_avail_bytes {
                            Some(avail) => eff_ram_cold.min(avail.saturating_sub(pinned_bytes)),
                            None => eff_ram_cold,
                        };
                        let cold_blocks =
                            ram_cold.saturating_add(nvme_usable) / block_bytes_all_layers.max(1);
                        kept_hot_blocks
                            .saturating_add(usize::try_from(cold_blocks).unwrap_or(usize::MAX))
                            .saturating_mul(bt)
                    };
                if bounded_eligible {
                    let max_paged = PAGED_SPLITS
                        .saturating_mul(scale_blocks_for_block_tokens(BOUNDED_MAX_PAGE_BLOCKS, bt))
                        .saturating_mul(bt);
                    let kept_hot = cfg.low_watermark_blocks.min(hot_pool_blocks);
                    let candidate_upper = trained.min(max_paged);
                    let upper_page_blocks =
                        bounded_page_cells_for(candidate_upper, hot_pool_blocks, bt)? / bt;
                    let cap_by_cold = max_cold_rows(
                        kept_hot,
                        (global_slots as u64).saturating_add(2),
                        upper_page_blocks as u64,
                    );
                    let cap_by_sparse_vram = if cfg.mode == DormantMode::Sparse {
                        let hot_kv =
                            (global_slots as u64)
                                .saturating_mul(2)
                                .saturating_mul(plane_bytes(
                                    hot_pool_blocks * bt,
                                    spec.heads_kv,
                                    spec.head_dim,
                                    true,
                                ) as u64);
                        let page_cells = upper_page_blocks.saturating_mul(bt).max(bt);
                        let working = bounded_working_set_bytes(
                            page_cells,
                            spec.heads_q,
                            spec.heads_kv,
                            spec.head_dim,
                        )?;
                        let block_sketch_per_block = if cfg.block_sketch {
                            let sub_per_blk =
                                (bt / cfg.effective_block_sketch_sub_tokens()).max(1) as u64;
                            (global_slots as u64)
                                .saturating_mul(spec.heads_kv as u64)
                                .saturating_mul(sub_per_blk)
                                .saturating_mul(2)
                                .saturating_mul(cfg.rank as u64)
                                .saturating_mul(2)
                                .saturating_add(
                                    (spec.heads_kv as u64)
                                        .saturating_mul(sub_per_blk)
                                        .saturating_mul(4),
                                )
                        } else {
                            0
                        };
                        let block_sketch_fixed = if cfg.block_sketch {
                            super::sparse_exec::score_partials_bytes(spec.heads_q, cfg.rank)
                        } else {
                            0
                        };
                        let fixed = base_fixed
                            .saturating_add(dormant_fixed)
                            .saturating_add(hot_kv)
                            .saturating_add(working)
                            .saturating_add(block_sketch_per_block)
                            .saturating_add(block_sketch_fixed);
                        let sparse_per_pos = if cfg.block_only {
                            block_sketch_per_block.div_ceil(bt as u64).max(1)
                        } else {
                            StepDormantExecutor::per_position_bytes(
                                global_slots,
                                spec.heads_kv,
                                cfg.rank,
                            )
                            .saturating_add(block_sketch_per_block.div_ceil(bt as u64))
                            .max(1)
                        };
                        usize::try_from(device_budget.saturating_sub(fixed) / sparse_per_pos)
                            .unwrap_or(usize::MAX)
                    } else {
                        usize::MAX
                    };
                    let capped = candidate_upper.min(cap_by_cold).min(cap_by_sparse_vram);
                    if capped < effective_floor {
                        return Err(EngError::MemoryPlan(format!(
                            "{}: dormant bounded physical capacity ({capped} rows) is below floor {effective_floor}",
                            spec.family
                        )));
                    }
                    capped
                } else {
                    let simultaneous_sparse = if cfg.mode == DormantMode::Sparse
                        && cfg.compact_vram
                        && cfg.high_watermark_blocks.saturating_add(2) < trained.div_ceil(bt)
                    {
                        let compact_rows = cfg.high_watermark_blocks.saturating_add(2) * bt;
                        (global_slots as u64)
                            .saturating_mul(2)
                            .saturating_mul(plane_bytes(
                                compact_rows,
                                spec.heads_kv,
                                spec.head_dim,
                                q8_kv,
                            ) as u64)
                    } else {
                        0
                    };
                    let fixed = base_fixed
                        .checked_add(dormant_fixed)
                        .and_then(|v| v.checked_add(simultaneous_sparse))
                        .ok_or_else(|| {
                            EngError::MemoryPlan(format!(
                                "{}: dormant fixed memory budget overflow",
                                spec.family
                            ))
                        })?;
                    let gpu_rows = plan_context(
                        spec.family,
                        ContextBudget {
                            free: device_budget,
                            fixed,
                            per_position,
                            trained,
                            requested: None,
                            floor: effective_floor,
                            align: 1,
                        },
                    )?;
                    let capped = if gpu_rows.div_ceil(bt) > cfg.high_watermark_blocks {
                        let cap_by_cold = max_cold_rows(
                            cfg.low_watermark_blocks,
                            global_slots as u64,
                            MAX_COLD_PROMOTIONS_PER_STEP.max(1) as u64,
                        )
                        .max(cfg.high_watermark_blocks.saturating_mul(bt));
                        gpu_rows.min(cap_by_cold)
                    } else {
                        gpu_rows
                    };
                    if capped < effective_floor {
                        return Err(EngError::MemoryPlan(format!(
                            "{}: dormant cold-tier capacity ({capped} rows) is below floor {effective_floor}",
                            spec.family
                        )));
                    }
                    capped
                }
            };
            if bounded_part_rows > target_rows {
                return Err(EngError::MemoryPlan(format!(
                    "{}: a bounded hot pool of {bounded_part_rows} rows does not fit the {target_rows} planned rows of a session part",
                    spec.family
                )));
            }
            let dp = plan_dormant_physical_backing_with_auto(
                spec,
                cfg,
                q8_kv,
                target_rows,
                candidate,
                dormant_inputs,
                hot_pool_auto_wanted()?,
            )?;
            let gpu_needed = base_fixed.checked_add(dp.gpu_total_bytes).ok_or_else(|| {
                EngError::MemoryPlan(format!(
                    "{}: dormant GPU memory budget overflow ({base_fixed} + {})",
                    spec.family, dp.gpu_total_bytes
                ))
            })?;
            if gpu_needed > device_budget {
                return Err(EngError::MemoryPlan(format!(
                    "{}: dormant physical admission refused for {target_rows} logical rows \
                     ({:?}): need {:.1} MiB GPU ({:.1} MiB fixed + {:.1} MiB hot/dense KV + \
                     {:.1} MiB recall staging + {:.1} MiB simultaneous + {:.1} MiB sparse), \
                     only {:.1} MiB free",
                    spec.family,
                    dp.backing,
                    gpu_needed as f64 / (1024.0 * 1024.0),
                    base_fixed as f64 / (1024.0 * 1024.0),
                    dp.gpu_kv_bytes as f64 / (1024.0 * 1024.0),
                    dp.gpu_recall_working_set_bytes as f64 / (1024.0 * 1024.0),
                    dp.gpu_simultaneous_bytes as f64 / (1024.0 * 1024.0),
                    dp.gpu_sparse_bytes as f64 / (1024.0 * 1024.0),
                    device_budget as f64 / (1024.0 * 1024.0),
                )));
            }
            return Ok(StepSessionPlan {
                rows: target_rows,
                funded_sessions: candidate,
                backed_recurrent_sessions: rec_plan.backed_active_sessions,
                session_reserve,
                unlocked_recurrent_bytes: rec_plan.unlocked_bytes,
                per_session_fixed,
                idle_kv_bytes,
                dormant_plan: Some(dp),
                tier_plan: None,
            });
        }
        let fixed = base_fixed.checked_add(dormant_fixed).ok_or_else(|| {
            EngError::MemoryPlan(format!(
                "{}: reserved memory budget overflow ({keep_free} + {dormant_fixed} + {session_reserve} + {indexer_room})",
                spec.family
            ))
        })?;
        if fixed > device_budget {
            return Err(EngError::MemoryPlan(format!(
                "{}: fixed requirements {fixed} exceed device tier budget {device_budget}",
                spec.family
            )));
        }
        let rows = plan_context(
            spec.family,
            ContextBudget {
                free: total_budget,
                fixed,
                per_position,
                trained,
                requested,
                floor: effective_floor,
                align: 1,
            },
        )?;
        let tier_plan = plan_step_kv_tiers(
            spec.family,
            rows,
            per_position,
            device_budget,
            fixed,
            host_capacity,
            nvme_capacity,
            tiers,
        )?;
        Ok(StepSessionPlan {
            rows,
            funded_sessions: candidate,
            backed_recurrent_sessions: rec_plan.backed_active_sessions,
            session_reserve,
            unlocked_recurrent_bytes: rec_plan.unlocked_bytes,
            per_session_fixed,
            idle_kv_bytes,
            dormant_plan: None,
            tier_plan: Some(tier_plan),
        })
    };
    if exact_sessions || target <= 1 {
        return try_plan(target);
    }
    let ceiling_cap = requested.map_or(trained, |req| req.min(trained));
    let start = target.min(ceiling_cap / crate::family::cell_pool::INITIAL_CELLS);
    for candidate in (2..=start).rev() {
        match try_plan(candidate) {
            Ok(plan) => return Ok(plan),
            Err(EngError::MemoryPlan(_)) => continue,
            Err(other) => return Err(other),
        }
    }
    try_plan(1)
}

/// Resolves startup-backed active recurrent sessions for a `LoopStep`-funded multi-session host
/// using the shared `FIFI_DYNAMIC_RECURRENT_RESERVE` tri-state policy and CUDA capability query.
pub(crate) fn resolve_dynamic_recurrent_backed_sessions(funded_sessions: usize) -> Option<usize> {
    if funded_sessions <= 1 {
        return None;
    }
    let cfg = crate::family::pooled_sessions::DynamicRecurrentReserveConfig::from_env().ok()?;
    #[cfg(feature = "native-cuda")]
    let default_on = crate::kernels::cuda::device_is_integrated()
        .ok()
        .is_some_and(
            crate::family::pooled_sessions::qualified_default_dynamic_recurrent_reserve_for_cuda,
        );
    #[cfg(not(feature = "native-cuda"))]
    let default_on = crate::family::pooled_sessions::QUALIFIED_DEFAULT_DYNAMIC_RECURRENT_RESERVE;
    cfg.backed_active_sessions(funded_sessions, default_on)
        .filter(|&b| b < funded_sessions)
}

/// Planned startup capacity and policy outcome returned by CUDA step row planning.
pub(crate) struct PlannedStepRows {
    pub(crate) rows: usize,
    pub(crate) funded_sessions: usize,
    pub(crate) q8_kv: bool,
    pub(crate) dormant: Option<DormantExecConfig>,
    pub(crate) dormant_plan: Option<DormantPhysicalPlan>,
    pub(crate) tier_plan: Option<StepKvTierPlan>,
}

/// Restores the unclamped `(trained, requested, floor)` budget for single-session serial fallback
/// after progressive KV clamps the startup budget and `probe.check_sessions()` rejects pooling.
pub(crate) fn serial_fallback_budget(
    trained: usize,
    requested: Option<usize>,
    floor: usize,
    unclamped_budget: Option<(usize, Option<usize>)>,
    prefill_chunk_rows: usize,
    multi_session_supported: bool,
    exact_sessions: bool,
) -> (usize, Option<usize>, usize) {
    match unclamped_budget {
        Some((orig_trained, orig_requested)) if !multi_session_supported && !exact_sessions => (
            orig_trained,
            orig_requested,
            orig_requested
                .unwrap_or(orig_trained)
                .min(prefill_chunk_rows),
        ),
        _ => (trained, requested, floor),
    }
}

/// The ledger for a step plan whose expert store carries none.
///
/// A load a supervisor admitted holds its parent's worker grant. A process can also run with the
/// ledger on. Either way the plan answers to the headroom of the device's process-wide ledger,
/// which caps it at the grant's ceiling. Free VRAM above the grant never widens the plan. A
/// peer's reservation that has not allocated yet still reads as free, and the plan never
/// spends it. A standalone start holds no grant and keeps `None`, so it plans against live
/// free VRAM as before. A malformed grant or a failed attachment refuses the plan.
#[cfg_attr(
    any(not(feature = "native-cuda"), not(target_os = "linux")),
    allow(
        dead_code,
        reason = "host-tested; the Linux CUDA step planner is its production caller"
    )
)]
pub(crate) fn coordinated_step_ledger(
    device_key: Option<String>,
    device_bounds: (u64, u64, u64),
) -> Result<Option<Arc<crate::family::mem::ResourceLedger>>, EngError> {
    use crate::family::mem::{HostLedger, ResourceLedger};
    if HostLedger::worker_grant_from_env()?.is_none() && !HostLedger::enabled() {
        return Ok(None);
    }
    let (total, free, reserve) = device_bounds;
    let build = |device_key: Option<String>| {
        ResourceLedger::try_from_current_host_with_device_key(total, free, reserve, device_key)
            .map(Arc::new)
    };
    Ok(Some(match device_key {
        Some(key) => {
            ResourceLedger::shared_or_insert_for_device(&key, || build(Some(key.clone())))?.0
        }
        None => build(None)?,
    }))
}

/// The ledger a served step plan answers to.
///
/// A store's own VMM ledger wins. Without one, a load a supervisor admitted takes the device's
/// process-wide ledger ([`coordinated_step_ledger`]). A standalone start keeps `None`. The
/// planner cuts live free VRAM to the ledger's headroom. A granted worker's plan then stays inside
/// its grant through progressive planning, the serial retry and every later rung. A standalone
/// start keeps its live free VRAM.
#[cfg_attr(
    any(not(feature = "native-cuda"), not(target_os = "linux")),
    allow(
        dead_code,
        reason = "host-tested; the Linux CUDA step planner is its production caller"
    )
)]
pub(crate) fn select_step_plan_ledger(
    store_ledger: Option<Arc<crate::family::mem::ResourceLedger>>,
    device_key: Option<String>,
    device_bounds: (u64, u64, u64),
) -> Result<Option<Arc<crate::family::mem::ResourceLedger>>, EngError> {
    match store_ledger {
        Some(ledger) => Ok(Some(ledger)),
        None => coordinated_step_ledger(device_key, device_bounds),
    }
}

/// The plan ledger and the free device bytes from the same reading.
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
pub(crate) fn step_plan_ledger(
    ctx: &CudaContext,
    expert_store: Option<&crate::family::step::expert_store::CompactedExpertStore>,
) -> Result<(Option<Arc<crate::family::mem::ResourceLedger>>, u64), EngError> {
    let info = ctx.memory_info()?;
    let free_now = u64::try_from(info.free).unwrap_or(u64::MAX);
    let ledger = select_step_plan_ledger(
        expert_store
            .and_then(crate::family::step::expert_store::CompactedExpertStore::resource_ledger),
        Some(crate::family::mem::ResourceLedger::cuda_device_key(ctx)),
        (info.total as u64, info.free as u64, 0),
    )?;
    Ok((ledger, free_now))
}

#[cfg(all(feature = "native-cuda", target_os = "linux"))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn plan_step_rows_with_ledger<P>(
    ctx: &CudaContext,
    spec: &StepPlanSpec,
    trained: usize,
    requested: Option<usize>,
    keep_free: u64,
    floor: usize,
    prefill_chunk_rows: usize,
    sessions: usize,
    exact_sessions: bool,
    ledger: Option<&crate::family::mem::ResourceLedger>,
    unclamped_budget: Option<(usize, Option<usize>)>,
    probe_open: impl FnOnce(bool) -> Result<(P, bool), EngError>,
) -> Result<PlannedStepRows, EngError> {
    plan_step_rows_with_tiers(
        ctx,
        spec,
        trained,
        requested,
        keep_free,
        floor,
        prefill_chunk_rows,
        sessions,
        exact_sessions,
        ledger,
        false,
        false,
        unclamped_budget,
        probe_open,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn plan_step_rows_with_tiers<P>(
    ctx: &CudaContext,
    spec: &StepPlanSpec,
    trained: usize,
    requested: Option<usize>,
    keep_free: u64,
    floor: usize,
    prefill_chunk_rows: usize,
    sessions: usize,
    exact_sessions: bool,
    ledger: Option<&crate::family::mem::ResourceLedger>,
    allow_host_kv: bool,
    allow_nvme_kv: bool,
    unclamped_budget: Option<(usize, Option<usize>)>,
    probe_open: impl FnOnce(bool) -> Result<(P, bool), EngError>,
) -> Result<PlannedStepRows, EngError> {
    let per_position = step_bytes_per_position(spec)?;
    let q8 = spec.q8_kv()?;
    spec.check_kv_experimental()?;
    let dormant = DormantExecConfig::from_env()?;
    if dormant.is_some() {
        spec.check_dormant_topology_support()?;
    }
    let recurrent_policy =
        crate::family::pooled_sessions::DynamicRecurrentReserveConfig::from_env()?;
    let integrated = crate::kernels::cuda::device_is_integrated()?;
    let recurrent_default =
        crate::family::pooled_sessions::qualified_default_dynamic_recurrent_reserve_for_cuda(
            integrated,
        );
    let dormant_fixed = dormant.as_ref().map_or(0, |c| {
        if c.mode == DormantMode::Exact {
            0
        } else {
            StepDormantExecutor::fixed_bytes(spec.heads_kv, spec.head_dim, c)
        }
    });
    let dormant_allows_sessions = dormant
        .as_ref()
        .is_none_or(|c| c.mode == DormantMode::Exact);
    // Validate static bounds, arithmetic, and cell-floor constraints before touching the device.
    let _ = plan_step_rows_for_free_with_recurrent_policy_and_default(
        spec,
        q8,
        0,
        dormant_fixed,
        u64::MAX,
        keep_free,
        trained,
        requested,
        floor,
        sessions,
        exact_sessions,
        dormant_allows_sessions,
        recurrent_policy,
        recurrent_default,
    )?;
    let (probe, probe_supports_sessions) = probe_open(q8)?;
    let free = u64::try_from(ctx.memory_info()?.free).unwrap_or(u64::MAX);
    drop(probe);
    let multi_session_supported = probe_supports_sessions && dormant_allows_sessions;
    let (eff_trained, eff_requested, eff_floor) = serial_fallback_budget(
        trained,
        requested,
        floor,
        unclamped_budget,
        prefill_chunk_rows,
        multi_session_supported,
        exact_sessions,
    );
    let dormant_inputs = DormantPhysicalInputs::probe(dormant.as_ref(), prefill_chunk_rows)?;
    let tiers = ledger.map_or_else(
        || StepTierBudget::device_only(free),
        |l| StepTierBudget::from_ledger(l, free, 0, 0, allow_host_kv, allow_nvme_kv),
    );
    let plan = plan_step_rows_for_free_with_tiers(
        spec,
        q8,
        per_position,
        dormant_fixed,
        tiers,
        keep_free,
        eff_trained,
        eff_requested,
        eff_floor,
        sessions,
        exact_sessions,
        multi_session_supported,
        recurrent_policy,
        recurrent_default,
        dormant.as_ref(),
        dormant_inputs,
    )?;
    validate_step_kv_tier_against_ledger(plan.tier_plan.as_ref(), ledger)?;
    if let Some(dp) = plan.dormant_plan {
        let mode_label = match dp.backing {
            DormantGpuBackingMode::Dense => "dense".to_owned(),
            DormantGpuBackingMode::BoundedHotPool {
                hot_pool_blocks,
                hot_pool_rows,
                page_cells,
                wave_q_batch,
            } => format!(
                "bounded_hot_pool(hot_blocks={hot_pool_blocks}, hot_rows={hot_pool_rows}, page_cells={page_cells}, wave_q_batch={wave_q_batch})"
            ),
        };
        let budget_label = match dp.device_kv_budget_bytes {
            Some(budget) => format!(", plan_budget={:.1} MiB", budget as f64 / (1024.0 * 1024.0)),
            None => String::new(),
        };
        eprintln!(
            "{}: dormant physical admission -> logical={} rows ({:.1} MiB logical KV), backing={mode_label}{budget_label}, \
             gpu={:.1} MiB (kv={:.1} + staging={:.1} + simultaneous={:.1} + sparse={:.1}), \
             host_ram={:.1} MiB (park={:.1} + pinned={:.1}), cold_req={:.1} MiB \
             (ram_cap={:.1} + nvme_req={:.1}/usable={:.1} MiB), funded_sessions={}",
            spec.family,
            dp.logical_rows,
            dp.logical_kv_bytes as f64 / (1024.0 * 1024.0),
            dp.gpu_total_bytes as f64 / (1024.0 * 1024.0),
            dp.gpu_kv_bytes as f64 / (1024.0 * 1024.0),
            dp.gpu_recall_working_set_bytes as f64 / (1024.0 * 1024.0),
            dp.gpu_simultaneous_bytes as f64 / (1024.0 * 1024.0),
            dp.gpu_sparse_bytes as f64 / (1024.0 * 1024.0),
            (dp.host_park_commitment_bytes + dp.host_pinned_staging_bytes) as f64
                / (1024.0 * 1024.0),
            dp.host_park_commitment_bytes as f64 / (1024.0 * 1024.0),
            dp.host_pinned_staging_bytes as f64 / (1024.0 * 1024.0),
            dp.required_cold_bytes as f64 / (1024.0 * 1024.0),
            dp.effective_ram_cold_bytes as f64 / (1024.0 * 1024.0),
            dp.nvme_required_bytes as f64 / (1024.0 * 1024.0),
            dp.nvme_usable_bytes as f64 / (1024.0 * 1024.0),
            plan.funded_sessions,
        );
        if !bounded_pool_covers_admitted_rows(&dp)
            && let DormantGpuBackingMode::BoundedHotPool { hot_pool_rows, .. } = dp.backing
        {
            eprintln!(
                "{}: dormant hot pool covers {hot_pool_rows} of {} admitted rows, so a prompt \
                 longer than the pool recalls cold blocks on every decode step. Raise \
                 FIFI_KV_DORMANT_HOT_BLOCKS to cover the longest prompt you serve (the pool is \
                 the larger of that switch and the prefill-chunk floor, so raising it helps \
                 only above the floor), or lower the admitted context until the plan is dense \
                 and the dense KV still fits.",
                spec.family, dp.logical_rows,
            );
        }
    }
    let backed_recurrent_sessions = (plan.funded_sessions > 1
        && plan.backed_recurrent_sessions < plan.funded_sessions)
        .then_some(plan.backed_recurrent_sessions);
    if plan.funded_sessions > 1 {
        eprintln!(
            "{}: pooled session admission reserved {:.1} MiB ({} backed states x {:.1} MiB + {:.1} MiB idle KV + {:.1} MiB growth headroom, unlocked {:.1} MiB dynamic; dynamic_recurrent_reserve active={} activation={} discrete_cuda={}) from {:.1} MiB free -> {} KV positions (funded {}/{} sessions)",
            spec.family,
            plan.session_reserve as f64 / (1024.0 * 1024.0),
            plan.backed_recurrent_sessions,
            plan.per_session_fixed as f64 / (1024.0 * 1024.0),
            plan.idle_kv_bytes as f64 / (1024.0 * 1024.0),
            crate::family::card_fit::SESSION_PLAN_SLACK_BYTES as f64 / (1024.0 * 1024.0),
            plan.unlocked_recurrent_bytes as f64 / (1024.0 * 1024.0),
            backed_recurrent_sessions.is_some(),
            recurrent_policy.activation_label(),
            !integrated,
            free as f64 / (1024.0 * 1024.0),
            plan.rows,
            plan.funded_sessions,
            session_limit_label(sessions),
        );
    }
    Ok(PlannedStepRows {
        rows: plan.rows,
        funded_sessions: plan.funded_sessions,
        q8_kv: q8,
        dormant,
        dormant_plan: plan.dormant_plan,
        tier_plan: plan.tier_plan,
    })
}

/// The session limit as the admission log names it: the global target is no limit. Zero prints 1.
fn session_limit_label(sessions: usize) -> String {
    crate::family::seq_plan::format_session_target(sessions.max(1), "unbounded")
}

fn uses_pinned_recurrent_geometry(spec: &StepPlanSpec) -> bool {
    spec.delta_slots > 0
        && !matches!(
            spec.recurrent_kind,
            RecurrentKind::Mamba | RecurrentKind::DeltaProduct
        )
}

fn check_step_state_geometry(spec: &StepPlanSpec, state_dims: [usize; 6]) -> Result<(), EngError> {
    let [
        delta_key_dim,
        delta_value_dim,
        conv_kernel,
        hidden,
        feed_forward,
        row_splits,
    ] = state_dims;
    if uses_pinned_recurrent_geometry(spec) {
        if spec.single_plane_kv || spec.indexer.is_some() {
            attend::check_delta_mlp_geometry(
                delta_key_dim,
                delta_value_dim,
                conv_kernel,
                hidden,
                feed_forward,
            )?;
        } else {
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
        }
    }
    Ok(())
}

pub(crate) fn open_step_state_and_dormant_with_plan(
    ctx: &CudaContext,
    spec: &StepPlanSpec,
    state_dims: [usize; 6],
    cache_rows: usize,
    q8_kv: bool,
    dormant_cfg: Option<DormantExecConfig>,
    dormant_plan: Option<DormantPhysicalPlan>,
) -> Result<(State, Option<StepDormantExecutor>), EngError> {
    if dormant_cfg.is_some() {
        spec.check_dormant_topology_support()?;
    }
    check_step_state_geometry(spec, state_dims)?;
    let layout = spec.state_layout(cache_rows, q8_kv)?;
    let bounded_rows = match dormant_plan.map(|p| p.backing) {
        Some(DormantGpuBackingMode::BoundedHotPool { hot_pool_rows, .. })
            if dormant_cfg.is_some() =>
        {
            Some(hot_pool_rows)
        }
        _ => None,
    };
    let state = match bounded_rows {
        Some(phys_rows) => {
            State::from_layout_bounded_kv(&Zeroed(OnDevice(ctx)), &layout, phys_rows)?
        }
        None => State::from_layout(&Zeroed(OnDevice(ctx)), &layout)?,
    };
    let Some(cfg) = dormant_cfg else {
        return Ok((state, None));
    };
    if !q8_kv || !attend::q8_kv_geometry_ok(spec.heads_q, spec.heads_kv, spec.head_dim) {
        return Err(EngError::BadRequest(
            "FIFI_KV_DORMANT_RECALL=1 requires q8 KV format and supported GQA geometry (G in {4, 8} at head_dim=256 or G in {8, 16} at head_dim=128)".into(),
        ));
    }
    let namespace = spec.causal_namespace(cfg.block_tokens);
    let exec = StepDormantExecutor::new_with_peer_pool_and_plan(
        ctx,
        spec.attend_slots,
        spec.heads_q,
        spec.heads_kv,
        spec.head_dim,
        cache_rows,
        spec.delta_slots,
        cfg,
        namespace,
        None,
        dormant_plan,
    )?;
    Ok((state, Some(exec)))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn step_native_head_row(
    io: &StepIo<'_, Cuda>,
    output_norm: &DeviceBuffer,
    eps: f32,
    head_weight: &crate::kernels::cuda::NativeWeight,
    softcap: Option<f32>,
    core: &Core,
    row: usize,
    hidden: usize,
) -> Result<(), EngError> {
    let head = super::head::Head {
        norm: Some(StepIo::whole(output_norm)?),
        eps,
        weight: super::head::HeadWeight::Native(head_weight),
        softcap,
        normed: core.normed_rows(),
        logits: &core.logits,
    };
    let last = floats(&core.resid[core.cur.get()], row * hidden, hidden)?;
    head.logits(io, last)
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

#[cfg(test)]
impl DormantExecConfig {
    /// Deterministic test configuration with bounded compaction off until enabled by caller.
    pub(crate) fn for_test() -> Self {
        Self {
            mode: DormantMode::Exact,
            block_tokens: 128,
            sink_blocks: 1,
            recent_blocks: 1,
            low_watermark_blocks: 4,
            high_watermark_blocks: 6,
            top_k: 256,
            adaptive_every: 8,
            min_top_k: 128,
            max_top_k: 256,
            target_mass: 0.90,
            rank: 16,
            sink: 128,
            recent: 128,
            ema_decay: 0.75,
            stall_threshold: 0.1,
            zero_evicted: false,
            compact_vram: false,
            host_attn: false,
            sparse_prefill: false,
            block_sketch: false,
            block_only: false,
            block_sketch_sub_tokens: 0,
            prefill_cold_blocks: PREFILL_COLD_BLOCKS_DEFAULT,
            park_budget_bytes: 16 * 1024 * 1024,
            nvme_dir: None,
            nvme_max_bytes: None,
            peer: None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn session_limit_label_names_the_unbounded_sentinel() {
        assert_eq!(session_limit_label(usize::MAX), "unbounded");
        assert_eq!(session_limit_label(16), "16");
        assert_eq!(session_limit_label(0), "1");
    }

    #[test]
    fn evicted_recall_visits_still_reach_the_total() {
        let mut tel = DormantTelemetry::default();
        // Visit i costs i microseconds, so every visit has a distinct latency.
        for i in 0..=MAX_RECALL_SAMPLES {
            tel.record_visit(1, 0, 2, i as f64);
        }
        let visits = MAX_RECALL_SAMPLES as u64 + 1;
        assert_eq!(tel.recall_us_samples, visits);
        assert_eq!(tel.recall_us.len(), MAX_RECALL_SAMPLES);
        // The window keeps the most recent visits, so the first visit is gone from it.
        assert_eq!(tel.recall_us.front(), Some(&1.0));
        // The total still covers every visit, including the evicted one.
        let expected = (visits * (visits - 1) / 2) as f64;
        assert_eq!(tel.recall_us_total, expected);
    }

    fn test_dormant_config(peer: Option<PeerTierConfig>) -> DormantExecConfig {
        DormantExecConfig {
            peer,
            ..DormantExecConfig::for_test()
        }
    }

    #[test]
    fn step_dormant_executor_isolates_namespaces_recurrent_basis_raw_embeds_and_shared_peer_pool() {
        if !crate::kernels::cuda::device_present(
            "dormant_exec::step_dormant_executor_isolates_namespaces_recurrent_basis_raw_embeds_and_shared_peer_pool",
        ) {
            return;
        }
        let ctx = CudaContext::new().expect("primary context");
        let stream = ctx.stream().expect("stream");
        let mut spec_a = StepPlanSpec::with_geometry(
            "qwen",
            2,
            256,
            256,
            2,
            16,
            2,
            256,
            true,
            (64, [11, 11, 10, 0], 1_000_000.0, 1.0, 32768),
        );
        spec_a.tokenizer_digest = [0xAA; 32];
        spec_a.tenant_scope = [0x01; 32];
        let mut spec_b = spec_a.clone();
        spec_b.tenant_scope = [0x02; 32];

        let peer_ctx =
            Rc::new(CudaContext::peer_storage_on(ctx.device()).expect("loopback peer ctx"));
        let peer_cfg = PeerTierConfig {
            device: peer_ctx.device(),
            budget_mib: 64,
        };
        let shared_pool = SharedPeerPool::from_existing_ctx(Rc::clone(&peer_ctx), &peer_cfg)
            .expect("shared peer pool");
        let budget_bytes = peer_cfg.budget_bytes().unwrap();

        let (mut state_a, _) = open_step_state_and_dormant_with_plan(
            &ctx,
            &spec_a,
            [128, 128, 4, 256, 512, 1],
            1024,
            true,
            None,
            None,
        )
        .unwrap();
        let session_peer_cfg = Some(PeerTierConfig {
            device: peer_ctx.device(),
            budget_mib: 32,
        });
        let exec_a = StepDormantExecutor::new_with_peer_pool(
            &ctx,
            spec_a.attend_slots,
            spec_a.heads_q,
            spec_a.heads_kv,
            spec_a.head_dim,
            1024,
            spec_a.delta_slots,
            test_dormant_config(session_peer_cfg),
            spec_a.causal_namespace(128),
            Some(Rc::clone(&shared_pool)),
        )
        .expect("session A executor");
        let exec_b = StepDormantExecutor::new_with_peer_pool(
            &ctx,
            spec_b.attend_slots,
            spec_b.heads_q,
            spec_b.heads_kv,
            spec_b.head_dim,
            1024,
            spec_b.delta_slots,
            test_dormant_config(session_peer_cfg),
            spec_b.causal_namespace(128),
            Some(Rc::clone(&shared_pool)),
        )
        .expect("session B executor");
        let exec_c = StepDormantExecutor::new_with_peer_pool(
            &ctx,
            spec_b.attend_slots,
            spec_b.heads_q,
            spec_b.heads_kv,
            spec_b.head_dim,
            1024,
            spec_b.delta_slots,
            test_dormant_config(session_peer_cfg),
            spec_b.causal_namespace(128),
            Some(Rc::clone(&shared_pool)),
        );
        assert!(
            matches!(exec_c, Err(EngError::MemoryPlan(_))),
            "third 32 MiB session must be rejected by 64 MiB aggregate SharedPeerBudget"
        );

        assert!(Rc::ptr_eq(
            exec_a.peer_pool().unwrap(),
            exec_b.peer_pool().unwrap()
        ));
        assert!(shared_pool.budget().allocated_bytes() > 0);
        assert!(shared_pool.budget().allocated_bytes() <= budget_bytes);

        // Same tokens across tenant A vs tenant B yield distinct ChunkIds; distinct imported
        // recurrent_basis yields distinct ChunkIds; raw embedding rows never collide with token ids.
        let toks: Vec<u32> = (0..128).collect();
        exec_a
            .note_tokens(&ctx, &stream, &mut state_a, 0, &toks)
            .unwrap();
        exec_b
            .note_tokens(&ctx, &stream, &mut state_a, 0, &toks)
            .unwrap();
        let id_a = exec_a.chain_block_id(0, 0).unwrap().0;
        let id_b = exec_b.chain_block_id(0, 0).unwrap().0;
        assert_ne!(id_a, id_b);

        exec_a.reset(&ctx, &stream, &mut state_a).unwrap();
        exec_a.set_recurrent_basis([0x55; 32]);
        exec_a
            .note_tokens(&ctx, &stream, &mut state_a, 0, &toks)
            .unwrap();
        let id_alt_basis = exec_a.chain_block_id(0, 0).unwrap().0;
        assert_ne!(id_a, id_alt_basis);

        // Raw embedding feed never collides with token id of its first digest word.
        exec_a.reset(&ctx, &stream, &mut state_a).unwrap();
        let raw_row = vec![0.125f32; 8];
        exec_a
            .record_decode_token(&ctx, &stream, &mut state_a, 0, None, &raw_row)
            .unwrap();
        let id_raw = exec_a.chain_block_id(0, 0).unwrap().0;
        let d0 = raw_embed_digest(&raw_row);
        let word0 = u32::from_le_bytes(d0[..4].try_into().unwrap());
        exec_a.reset(&ctx, &stream, &mut state_a).unwrap();
        exec_a
            .record_decode_token(&ctx, &stream, &mut state_a, 0, Some(word0), &[])
            .unwrap();
        let id_tok = exec_a.chain_block_id(0, 0).unwrap().0;
        assert_ne!(id_raw, id_tok);

        drop(exec_a);
        drop(exec_b);
        assert_eq!(shared_pool.budget().allocated_bytes(), 0);
    }

    fn qwen36_plan_spec() -> StepPlanSpec {
        // Canonical Qwen3.6-35B-A3B geometry: 30 DeltaNet slots (conv_dim=8192, conv_kernel=4 ->
        // 24576 ring floats; 32 * 128 * 128 = 524288 record floats) + 10 full-attention slots
        // (16 Q heads, 2 KV heads, head_dim=256).
        StepPlanSpec::with_geometry(
            "qwen3.6",
            30,
            8192 * 3,
            32 * 128 * 128,
            10,
            16,
            2,
            256,
            true,
            (64, [11, 11, 10, 0], 10_000_000.0, 1.0, 262_144),
        )
    }

    /// A plan spec that declares an indexer-scored visit carries its indexer into every attention
    /// visit of the step's state, so a step-built state allocates the pooled key plane the sparse
    /// read needs — not only the rig's hand-built layout.
    #[test]
    fn a_plan_spec_with_an_indexer_gives_its_attention_visits_pooled_keys() {
        let indexer = QsaIndexerSpec::new(4, 128).expect("indexer geometry");
        let without = qwen36_plan_spec().state_layout(8, false).expect("layout");
        assert_eq!(without.attention().len(), 10);
        assert!(without.attention().iter().all(|v| v.indexer.is_none()));

        let with = qwen36_plan_spec()
            .with_indexer(indexer)
            .state_layout(8, false)
            .expect("layout");
        assert_eq!(with.attention().len(), 10);
        for visit in with.attention() {
            let got = visit
                .indexer
                .expect("every attention visit carries the indexer");
            assert_eq!((got.ratio, got.idx_dim), (4, 128));
        }

        // d3: the row exists for the indexed plan and not for the dense one, and it names the
        // same pooled key the layout allocates.
        assert!(
            qwen36_plan_spec().sparse_decision().is_none(),
            "a plan without an indexer records no sparse decision"
        );
        let row = qwen36_plan_spec()
            .with_indexer(indexer)
            .sparse_decision()
            .expect("an indexed plan records its decision");
        assert_eq!(row.name, "attention scoring");
        assert_eq!(
            row.vram_bytes,
            Some(
                qwen36_plan_spec().attend_slots as u64 * u64::from(indexer.idx_dim) * 4
                    / u64::from(indexer.ratio)
            ),
            "the row prices the same pooled key the layout allocates"
        );

        let plain = Count::default();
        State::from_layout(&plain, &without).expect("state without an indexer");
        let pooled = Count::default();
        State::from_layout(&pooled, &with).expect("state with the indexer planes");
        assert!(
            pooled.total() > plain.total(),
            "the pooled indexer keys must cost bytes: {} vs {}",
            pooled.total(),
            plain.total()
        );

        // The per-position rate the plan is admitted against must charge the pooled keys too:
        // one block of `idx_dim` f32 per `ratio` positions, per attention visit. Compare two f16
        // plans: an indexer-scored plan is f16 whatever the dense qualification says, so a plan
        // that leaves the indexer off would otherwise also charge the 8-bit cache's smaller rows.
        let per_visit = u64::from(indexer.idx_dim) * 4 / u64::from(indexer.ratio);
        let mut unindexed = qwen36_plan_spec();
        unindexed.q8_default_on = false;
        let indexed = unindexed.clone().with_indexer(indexer);
        assert_eq!(
            unindexed.attend_slots as u64 * per_visit,
            step_bytes_per_position(&indexed).expect("indexed rate")
                - step_bytes_per_position(&unindexed).expect("plain rate"),
            "the indexer's pooled keys must be charged at {per_visit} bytes per position per visit"
        );
        // An indexer-scored plan is f16 KV whatever the dense qualification says, and the layout
        // refuses the 8-bit cache it cannot run.
        assert!(
            !indexed.q8_kv().expect("indexed q8"),
            "an indexed plan never takes the 8-bit cache"
        );
        assert!(
            indexed.state_layout(8, true).is_err(),
            "an indexed layout must refuse the 8-bit KV cache"
        );
    }

    /// An indexer-scored plan keeps no resolved pair, so admission sizes the f16 state the
    /// executor builds. A packed pair on such a plan is refused.
    #[test]
    fn an_indexer_scored_plan_keeps_no_resolved_pair() {
        use crate::family::kv_format::policy::{
            KvCapabilityTriad, KvFallbackReason, KvPrecisionResolution, KvQualificationScope,
        };
        let resolution = |pair| KvPrecisionResolution {
            effective: pair,
            requested_summary: "test".to_owned(),
            qualification: KvQualificationScope::QualifiedOptIn,
            caps: KvCapabilityTriad::default(),
            adaptive_enabled: false,
            conversion_eligible: false,
            fallback_reason: KvFallbackReason::None,
            fallback_detail: None,
            estimated_kv_bytes: 0,
        };
        let q8 = crate::family::kv_format::KvPlanePair::uniform(
            crate::family::kv_format::KvFormat::INT8_G32,
            crate::family::kv_format::KvTransformMeta::NONE,
        );
        let dense = qwen36_plan_spec()
            .with_resolved_pair(&resolution(q8))
            .expect("a dense plan carries the pair");
        assert_eq!(dense.resolved_kv_pair().expect("dense pair"), q8);

        let indexer = QsaIndexerSpec::new(4, 128).expect("indexer geometry");
        let indexed = qwen36_plan_spec()
            .with_indexer(indexer)
            .with_resolved_pair(&resolution(q8))
            .expect("an indexer-scored plan is admitted");
        assert!(indexed.kv_pair.is_none(), "it keeps no pair");
        assert!(
            indexed
                .resolved_kv_pair()
                .expect("indexed pair")
                .k
                .is_float(),
            "so it resolves to the reference form"
        );

        let packed =
            crate::family::kv_format::KvPlanePair::parse_spec("k8v4_sym").expect("packed pair");
        let err = qwen36_plan_spec()
            .with_indexer(indexer)
            .with_resolved_pair(&resolution(packed))
            .expect_err("a packed pair does not serve an indexer-scored plan");
        assert!(
            err.describe().contains("indexer-scored"),
            "{}",
            err.describe()
        );
    }

    #[test]
    fn with_layers_of_preserves_explicit_indexer_format_and_validates_geometry() {
        use crate::family::spec::IndexerGeometry;
        use crate::family::step::indexer::{Indexer, IndexerNames};
        use crate::family::step::layout::QsaIndexFormat;
        use crate::family::step::recipe::{Forward, Layer, Mixer, Scoring, Site};

        let layers = vec![Layer {
            norms: [None, None],
            site: Site::Plain,
            mixer: Mixer::Attend {
                scoring: Scoring::Sparse {
                    attend: Box::new(Scoring::rotary("blk.0".to_owned(), None, true)),
                    indexer: Box::new(Indexer {
                        names: IndexerNames {
                            query: "blk.0.indexer.q_proj.weight".to_owned(),
                            key: "blk.0.indexer.k_proj.weight".to_owned(),
                            q_norm: "blk.0.indexer.q_norm.weight".to_owned(),
                            k_norm: "blk.0.indexer.k_norm.weight".to_owned(),
                        },
                        geometry: IndexerGeometry {
                            heads: 2,
                            key_heads: 1,
                            head_dim: 32,
                            ratio: 4,
                            budget: 4,
                        },
                    }),
                },
                slot: 0,
            },
            forward: Forward::None,
        }];

        for fmt in [QsaIndexFormat::Int8G32, QsaIndexFormat::F32] {
            let explicit = QsaIndexerSpec::with_format(4, 32, fmt).expect("explicit indexer");
            let spec = qwen36_plan_spec()
                .with_indexer(explicit)
                .with_layers_of(&layers)
                .expect("matching explicit indexer preserved");
            assert_eq!(spec.indexer, Some(explicit));
        }

        for mismatch in [
            QsaIndexerSpec::with_format(8, 32, QsaIndexFormat::F32).expect("ratio mismatch"),
            QsaIndexerSpec::with_format(4, 64, QsaIndexFormat::F32).expect("idx_dim mismatch"),
        ] {
            let err = qwen36_plan_spec()
                .with_indexer(mismatch)
                .with_layers_of(&layers)
                .expect_err("geometry mismatch must be rejected");
            assert!(matches!(err, EngError::BadRequest(_)));
        }

        let inferred = qwen36_plan_spec()
            .with_layers_of(&layers)
            .expect("layers populate indexer when unset");
        let got = inferred.indexer.expect("indexer populated from layers");
        assert_eq!((got.ratio, got.idx_dim), (4, 32));
    }

    /// Capacity planning prices the indexer the way the state allocates it: the per-position rate
    /// carries the amortized pooled key, the fixed reservation carries each indexed visit's raw
    /// ring and one open key block, and the predicted footprint at any row count is at least the
    /// layout's own count — the block rounding's overhang bounded by one block per visit.
    #[test]
    fn an_indexed_plan_is_priced_against_the_layout_it_allocates() {
        let indexer = QsaIndexerSpec::new(4, 128).expect("indexer geometry");
        let plan = qwen36_plan_spec().with_indexer(indexer);
        let q8 = plan.q8_kv().expect("indexed q8");
        let rate = step_bytes_per_position(&plan).expect("indexed rate");
        let fixed = step_session_fixed_bytes(&plan, q8).expect("indexed fixed bytes");

        let block = u64::from(indexer.idx_dim) * 4;
        let ring = u64::from(indexer.ratio) * block;
        assert_eq!(
            step_indexer_fixed_bytes(&plan, q8).expect("indexer fixed bytes"),
            10 * (ring + block),
            "ten indexed visits, each a raw ring and its open key block"
        );
        assert_eq!(
            step_indexer_fixed_bytes(&qwen36_plan_spec(), false).expect("dense fixed bytes"),
            0,
            "a plan without a sparse visit reserves nothing for an indexer"
        );

        for rows in [1usize, 2, 3, 4, 5, 4_097] {
            let actual = count_state_bytes(&plan, rows, q8).expect("layout bytes");
            let predicted = fixed + rate * rows as u64;
            assert!(
                predicted >= actual,
                "rows {rows}: predicted {predicted} B does not cover the state's {actual} B"
            );
            assert!(
                predicted - actual <= 10 * block,
                "rows {rows}: predicted {predicted} B over the state's {actual} B by more than one \
                 key block per visit"
            );
        }
    }

    /// The indexer's accounting holds at every context length and on both sides of every block
    /// boundary: each indexed visit's pooled keys are a whole number of blocks sized for `rows`,
    /// sit on the state slab's alignment grid, and the state's own byte count is the slab plus the
    /// raw rings that live outside it — nothing is dropped between the layout and the allocator.
    #[test]
    fn an_indexed_plan_is_accounted_at_every_context_length_and_block_boundary() {
        let indexer = QsaIndexerSpec::new(4, 128).expect("indexer geometry");
        let plan = qwen36_plan_spec().with_indexer(indexer);
        let q8 = plan.q8_kv().expect("indexed q8");
        let block = u64::from(indexer.idx_dim) * 4;
        let ratio = u64::from(indexer.ratio);
        let visits = plan.attend_slots as u64;

        let mut checked = 0;
        for rows in [
            1usize, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 255, 256, 257, 4_095, 4_096, 4_097, 32_768,
            131_072,
        ] {
            let layout = plan.state_layout(rows, q8).expect("layout");
            let mut pooled = 0u64;
            for visit in layout.attention() {
                let keys = (rows as u64).div_ceil(ratio) * block;
                assert_eq!(
                    visit.index_key_bytes as u64, keys,
                    "rows {rows}: a visit's pooled keys are its blocks for this context"
                );
                assert_eq!(
                    visit.index_keys.offset % 256,
                    0,
                    "rows {rows}: the pooled keys start on the slab's alignment grid"
                );
                assert_eq!(
                    visit.index_keys.aligned_bytes, visit.index_keys.bytes,
                    "rows {rows}: a whole-block span needs no alignment padding"
                );
                assert!(
                    visit.raw_ring_bytes as u64 == ratio * block,
                    "rows {rows}: the open-block ring is one whole block of rows"
                );
                pooled += keys;
            }
            // The state's count is what the slab carries plus the rings it keeps outside it.
            let count = count_state_bytes(&plan, rows, q8).expect("state bytes");
            assert_eq!(
                count,
                layout.total_slab_bytes() as u64 + layout.qsa_raw_rings_bytes() as u64,
                "rows {rows}: the state's bytes are its slab plus its raw rings"
            );
            assert_eq!(
                layout.qsa_raw_rings_bytes() as u64,
                visits * ratio * block,
                "rows {rows}: every indexed visit owns one raw ring"
            );
            assert!(layout.has_recurrent(), "the raw rings are recurrent state");
            assert!(
                pooled == visits * (rows as u64).div_ceil(ratio) * block,
                "rows {rows}: pooled keys are counted once per visit"
            );
            checked += 1;
        }
        assert_eq!(checked, 19, "every listed context length was checked");
    }

    /// Admission prices the rings and the open block, refuses a floor it cannot fund by name, and
    /// leaves nothing behind: the same budget admits the same rows again after a refusal.
    #[test]
    fn an_indexed_plan_is_admitted_only_when_its_rings_and_pooled_keys_fit() {
        let indexer = QsaIndexerSpec::new(4, 128).expect("indexer geometry");
        let plan = qwen36_plan_spec().with_indexer(indexer);
        let q8 = plan.q8_kv().expect("indexed q8");
        let rate = step_bytes_per_position(&plan).expect("indexed rate");
        let rows = 4_096usize;
        let need = count_state_bytes(&plan, rows, q8).expect("state bytes");
        let keep = 8 * 1024 * 1024;

        let generous = need + keep;
        let admitted = plan_step_rows_for_free(
            &plan,
            q8,
            rate,
            0,
            generous,
            keep,
            65_536,
            Some(rows),
            rows,
            1,
            true,
            false,
        )
        .expect("a budget that covers the state admits it");
        assert_eq!(
            admitted.rows, rows,
            "the admitted rows are the requested rows"
        );
        // The boundary, not a tautology (the closure review's finding O5), and priced from the
        // charge the planner actually makes. `plan_step_rows_for_free` funds a row against
        // `free - (keep_free + dormant_fixed + session_reserve + indexer_room)`, so the budget that
        // exactly funds `rows` rows is `keep + step_indexer_fixed_bytes + rate * rows`: one byte
        // under it leaves room for `rows - 1` positions and `plan_context` refuses the requested
        // context by name. Two earlier drafts priced this from `need` instead. `need` counts the
        // whole state, including the recurrent slab the planner never charges -- it sits inside
        // the caller's `keep_free` surplus (corrective record, 3.2) -- so `need - 1 + keep` still
        // funds every row and the device arm admitted all 4 096.
        let indexer_room = step_indexer_fixed_bytes(&plan, q8).expect("indexer fixed bytes");
        let planner_need = keep + indexer_room + rate * rows as u64;
        let at_threshold = plan_step_rows_for_free(
            &plan,
            q8,
            rate,
            0,
            planner_need,
            keep,
            65_536,
            Some(rows),
            rows,
            1,
            true,
            false,
        )
        .expect("the budget that exactly funds every row admits the request");
        assert_eq!(
            at_threshold.rows, rows,
            "the exact threshold funds exactly the requested rows"
        );
        let tight = plan_step_rows_for_free(
            &plan,
            q8,
            rate,
            0,
            planner_need - 1,
            keep,
            65_536,
            Some(rows),
            rows,
            1,
            true,
            false,
        );
        let tight_rows = match tight {
            Ok(plan) => plan.rows,
            Err(EngError::MemoryPlan(_)) => 0,
            Err(other) => panic!("one byte short must refuse by name, not by {other:?}"),
        };
        assert!(
            tight_rows < rows,
            "one byte short of funding {} rows must refuse a row: admitted {}",
            rows,
            tight_rows
        );
        // The boundary has teeth only because the indexer's rings and open block are charged into
        // `fixed`: drop `step_indexer_fixed_bytes` and the tight budget funds a row again. The
        // measured state is larger than that charge by the recurrent slab the planner leaves in
        // the surplus -- a documented property of `plan_step_rows_for_free`, pinned here so a
        // change to the charge is a deliberate edit rather than a silent drift.
        assert!(
            need > planner_need,
            "the measured state ({need}) exceeds the planner's charge ({planner_need}) by the \
             recurrent slab it leaves inside keep_free"
        );

        // Item 2: the boundary is only non-vacuous if the plan's fixed costs are real. The state
        // costs strictly more than its positions' rate, which is why a budget of `rate * rows`
        // cannot fund `rows` rows at all.
        assert!(
            need > rate * rows as u64,
            "the plan's fixed and block-rounded costs ({need}) must exceed the linear rate for \
             {rows} rows ({})",
            rate * rows as u64
        );
        // And the requested rows cap admission even when the budget would fund more.
        let doubled = plan_step_rows_for_free(
            &plan,
            q8,
            rate,
            0,
            2 * need + keep,
            keep,
            65_536,
            Some(rows),
            rows,
            1,
            true,
            false,
        )
        .expect("a budget for twice the state admits the request");
        assert_eq!(
            doubled.rows, rows,
            "the requested rows cap admission: a budget for twice the state admits the request, \
             not more"
        );

        // Exhaustion: half the state's bytes cannot fund the floor, and the refusal names the
        // family instead of shrinking the plan below what the caller asked for.
        let refused = plan_step_rows_for_free(
            &plan,
            q8,
            rate,
            0,
            need / 2,
            0,
            65_536,
            Some(rows),
            rows,
            1,
            true,
            false,
        );
        match refused {
            Err(EngError::MemoryPlan(msg)) => {
                assert!(
                    msg.contains(plan.family),
                    "the refusal names the family: {msg}"
                )
            }
            other => panic!("an unfunded floor must be refused, got {other:?}"),
        }

        // Rollback: the refusal left no reservation behind — the same generous budget admits the
        // same rows again.
        let again = plan_step_rows_for_free(
            &plan,
            q8,
            rate,
            0,
            generous,
            keep,
            65_536,
            Some(rows),
            rows,
            1,
            true,
            false,
        )
        .expect("the budget still admits after a refusal");
        assert_eq!(again.rows, admitted.rows);
        assert_eq!(again.session_reserve, admitted.session_reserve);
    }

    #[test]
    fn step_session_fixed_bytes_matches_canonical_recurrent_layout_across_cells_and_kv_formats() {
        let spec = qwen36_plan_spec();
        let expected_recurrent = (30u64) * ((8192 * 3 + 32 * 128 * 128) as u64) * 4;
        assert_eq!(expected_recurrent, 65_863_680);

        for q8_kv in [false, true] {
            let fixed = step_session_fixed_bytes(&spec, q8_kv).expect("fixed bytes");
            assert_eq!(fixed, expected_recurrent);

            // Verify idle and active State footprints share the exact same canonical recurrent
            // layout regardless of KV cell count.
            let per_pos = {
                let c1 = Count::default();
                State::from_layout(&c1, &spec.state_layout(1, q8_kv).unwrap()).unwrap();
                let c2 = Count::default();
                State::from_layout(&c2, &spec.state_layout(2, q8_kv).unwrap()).unwrap();
                c2.total() - c1.total()
            };
            for cells in [1usize, 2, crate::family::cell_pool::INITIAL_CELLS, 32_768] {
                let layout = spec.state_layout(cells, q8_kv).expect("state layout");
                let rec = layout.recurrent();
                assert_eq!(
                    (rec.rings.bytes + rec.records.bytes) as u64,
                    fixed,
                    "recurrent layout bytes must match fixed bytes at cells={cells} q8_kv={q8_kv}"
                );
                let count = Count::default();
                State::from_layout(&count, &layout).expect("count state");
                assert_eq!(
                    count.total(),
                    fixed + (cells as u64) * per_pos,
                    "total state bytes must decompose cleanly at cells={cells} q8_kv={q8_kv}"
                );
            }
        }

        // Pure-attention StepPlanSpec (zero recurrent slots) has zero fixed recurrent bytes.
        let attn_only = StepPlanSpec::with_geometry(
            "attn-only",
            0,
            0,
            0,
            10,
            16,
            2,
            256,
            true,
            (64, [11, 11, 10, 0], 1_000_000.0, 1.0, 32_768),
        );
        assert_eq!(step_session_fixed_bytes(&attn_only, false).unwrap(), 0);
        assert_eq!(step_session_fixed_bytes(&attn_only, true).unwrap(), 0);
    }

    #[test]
    fn step_pooled_session_reserve_preserves_single_session_and_scales_multi_session() {
        let spec = qwen36_plan_spec();
        let per_session = step_session_fixed_bytes(&spec, true).unwrap();
        let slack = crate::family::card_fit::SESSION_PLAN_SLACK_BYTES;

        for q8_kv in [false, true] {
            // Single-session serving reserves 0 additional bytes (no PooledSessions, no idle part).
            assert_eq!(step_pooled_session_reserve(&spec, q8_kv, 0).unwrap(), 0);
            assert_eq!(step_pooled_session_reserve(&spec, q8_kv, 1).unwrap(), 0);

            let per_pos = count_state_bytes(&spec, 2, q8_kv).unwrap()
                - count_state_bytes(&spec, 1, q8_kv).unwrap();
            let idle_kv = (crate::family::cell_pool::INITIAL_CELLS as u64) * per_pos;

            // Multi-session serving reserves (sessions - 1) extra states + 1 idle state
            // (including its unleased INITIAL_CELLS KV planes) + shared growth slack.
            for sessions in [2usize, 4, 8] {
                let expected = per_session * (sessions as u64) + slack + idle_kv;
                assert_eq!(
                    step_pooled_session_reserve(&spec, q8_kv, sessions).unwrap(),
                    expected
                );
            }

            let free = 3_000u64 << 20;
            let keep_free = 512u64 << 20;
            let trained = 262_144;
            let floor = 512;

            let p1 = plan_step_rows_for_free(
                &spec, q8_kv, per_pos, 0, free, keep_free, trained, None, floor, 1, true, true,
            )
            .unwrap();
            let p2 = plan_step_rows_for_free(
                &spec, q8_kv, per_pos, 0, free, keep_free, trained, None, floor, 2, true, true,
            )
            .unwrap();
            let p4 = plan_step_rows_for_free(
                &spec, q8_kv, per_pos, 0, free, keep_free, trained, None, floor, 4, true, true,
            )
            .unwrap();
            let p8 = plan_step_rows_for_free(
                &spec, q8_kv, per_pos, 0, free, keep_free, trained, None, floor, 8, true, true,
            )
            .unwrap();

            assert_eq!(p1.session_reserve, 0);
            assert_eq!(p1.funded_sessions, 1);
            assert_eq!(
                p1.rows,
                ((free - keep_free) / per_pos) as usize,
                "single-session context capacity must be unchanged"
            );
            assert_eq!(
                (p2.funded_sessions, p4.funded_sessions, p8.funded_sessions),
                (2, 4, 8)
            );
            assert!(
                p1.session_reserve < p2.session_reserve
                    && p2.session_reserve < p4.session_reserve
                    && p4.session_reserve < p8.session_reserve
            );
            assert!(
                p1.rows > p2.rows && p2.rows > p4.rows && p4.rows > p8.rows,
                "planned KV positions must decrease monotonically with session count"
            );
        }

        // Deep pure-attention family (zero recurrent slots) still budgets its idle INITIAL_CELLS
        // KV planes separately from SESSION_PLAN_SLACK_BYTES.
        let deep_attn = StepPlanSpec::with_geometry(
            "deep-attn",
            0,
            0,
            0,
            64,
            32,
            8,
            128,
            false,
            (128, [0; 4], 1_000_000.0, 1.0, 32_768),
        );
        let idle_kv_deep =
            (crate::family::cell_pool::INITIAL_CELLS as u64) * (64 * 2 * 8 * 128 * 2);
        assert_eq!(
            step_pooled_session_reserve(&deep_attn, false, 4).unwrap(),
            slack + idle_kv_deep
        );
    }

    #[test]
    fn plan_step_rows_for_free_refuses_pre_stream_on_insufficient_vram_and_overflow() {
        let spec = qwen36_plan_spec();
        let q8_kv = true;
        let per_pos = 10_880u64;
        let keep_free = 256u64 << 20;
        let trained = 262_144;
        let floor = 512;
        let res_8 = step_pooled_session_reserve(&spec, q8_kv, 8).unwrap();

        // 1. Free VRAM below keep_free + session_reserve (exact) -> explicit MemoryPlan refusal.
        let err = plan_step_rows_for_free(
            &spec,
            q8_kv,
            per_pos,
            0,
            keep_free + res_8 - 1,
            keep_free,
            trained,
            None,
            floor,
            8,
            true,
            true,
        )
        .unwrap_err();
        assert!(matches!(err, EngError::MemoryPlan(_)), "got {err:?}");

        // 2. Free VRAM leaves room for < 8 * INITIAL_CELLS (exact) -> explicit MemoryPlan refusal.
        let too_few_cells = 8 * crate::family::cell_pool::INITIAL_CELLS - 1;
        let err = plan_step_rows_for_free(
            &spec,
            q8_kv,
            per_pos,
            0,
            keep_free + res_8 + (too_few_cells as u64) * per_pos,
            keep_free,
            trained,
            None,
            floor,
            8,
            true,
            true,
        )
        .unwrap_err();
        assert!(matches!(err, EngError::MemoryPlan(_)), "got {err:?}");

        // 3. Explicit requested context exceeding post-reserve room -> MemoryPlan refusal.
        let err = plan_step_rows_for_free(
            &spec,
            q8_kv,
            per_pos,
            0,
            keep_free + res_8 + 4096 * per_pos,
            keep_free,
            trained,
            Some(8192),
            floor,
            8,
            true,
            true,
        )
        .unwrap_err();
        assert!(matches!(err, EngError::MemoryPlan(_)), "got {err:?}");

        // 4. Explicit max_seqs=8 with requested=Some(4096) < 8*INITIAL_CELLS -> MemoryPlan refusal.
        let err = plan_step_rows_for_free(
            &spec,
            q8_kv,
            per_pos,
            0,
            4_000u64 << 20,
            keep_free,
            trained,
            Some(4096),
            floor,
            8,
            true,
            true,
        )
        .unwrap_err();
        assert!(matches!(err, EngError::MemoryPlan(_)), "got {err:?}");

        // 5. Requested sessions * INITIAL_CELLS exceeds model trained context (exact) -> MemoryPlan.
        let err = plan_step_rows_for_free(
            &spec,
            q8_kv,
            per_pos,
            0,
            u64::MAX / 2,
            keep_free,
            4096,
            None,
            floor,
            8,
            true,
            true,
        )
        .unwrap_err();
        assert!(matches!(err, EngError::MemoryPlan(_)), "got {err:?}");

        // 6. Checked-arithmetic overflow on keep_free + session_reserve -> MemoryPlan.
        let err = plan_step_rows_for_free(
            &spec,
            q8_kv,
            per_pos,
            0,
            u64::MAX,
            u64::MAX,
            trained,
            None,
            floor,
            8,
            true,
            true,
        )
        .unwrap_err();
        assert!(matches!(err, EngError::MemoryPlan(_)), "got {err:?}");

        // 7. Checked-arithmetic overflow on huge session count -> MemoryPlan.
        let err = step_pooled_session_reserve(&spec, q8_kv, usize::MAX).unwrap_err();
        assert!(matches!(err, EngError::MemoryPlan(_)), "got {err:?}");
    }

    #[test]
    fn plan_step_rows_for_free_steps_down_under_allow_single_and_sparse_dormant() {
        let spec = qwen36_plan_spec();
        let q8_kv = true;
        let per_pos = 10_880u64;
        let keep_free = 256u64 << 20;
        let trained = 262_144;
        let floor = 512;

        // 1. allow_single (exact_sessions=false) with requested=Some(4096) steps down from 8 -> 4
        //    and reserves only for 4 sessions (not 8).
        let plan_req4k = plan_step_rows_for_free(
            &spec,
            q8_kv,
            per_pos,
            0,
            4_000u64 << 20,
            keep_free,
            trained,
            Some(4096),
            floor,
            8,
            false,
            true,
        )
        .unwrap();
        assert_eq!(plan_req4k.funded_sessions, 4);
        assert_eq!(plan_req4k.rows, 4096);
        assert_eq!(
            plan_req4k.session_reserve,
            step_pooled_session_reserve(&spec, q8_kv, 4).unwrap()
        );

        // 2. allow_single with tight VRAM steps down from 8 -> 4 -> 1 (single-session reserve = 0).
        let res_4 = step_pooled_session_reserve(&spec, q8_kv, 4).unwrap();
        let free_for_4 =
            keep_free + res_4 + (4 * crate::family::cell_pool::INITIAL_CELLS as u64) * per_pos;
        let plan_vram4 = plan_step_rows_for_free(
            &spec, q8_kv, per_pos, 0, free_for_4, keep_free, trained, None, floor, 8, false, true,
        )
        .unwrap();
        assert_eq!(plan_vram4.funded_sessions, 4);
        assert_eq!(plan_vram4.session_reserve, res_4);

        let free_for_1_only = keep_free + (2048u64) * per_pos;
        let plan_vram1 = plan_step_rows_for_free(
            &spec,
            q8_kv,
            per_pos,
            0,
            free_for_1_only,
            keep_free,
            trained,
            None,
            floor,
            8,
            false,
            true,
        )
        .unwrap();
        assert_eq!(plan_vram1.funded_sessions, 1);
        assert_eq!(plan_vram1.session_reserve, 0);
        assert_eq!(plan_vram1.rows, 2048);

        // 3. DormantMode::Sparse (multi_session_supported=false) + allow_single plans 1 session
        //    with 0 reserve instead of holding back multi-session VRAM.
        let free_unclamped = 2_000u64 << 20;
        let plan_sparse = plan_step_rows_for_free(
            &spec,
            q8_kv,
            per_pos,
            0,
            free_unclamped,
            keep_free,
            trained,
            None,
            floor,
            8,
            false,
            false,
        )
        .unwrap();
        assert_eq!(plan_sparse.funded_sessions, 1);
        assert_eq!(plan_sparse.session_reserve, 0);
        assert_eq!(
            plan_sparse.rows,
            ((free_unclamped - keep_free) / per_pos) as usize
        );

        // 4. Huge session target under allow_single clamps the step-down loop to
        //    ceiling_cap / INITIAL_CELLS and resolves in bounded steps.
        let plan_huge = plan_step_rows_for_free(
            &spec,
            q8_kv,
            per_pos,
            0,
            free_for_4,
            keep_free,
            trained,
            None,
            floor,
            usize::MAX,
            false,
            true,
        )
        .unwrap();
        assert_eq!(plan_huge.funded_sessions, 4);

        // 5. Static BadRequest (requested > trained) is never masked by allow_single step-down.
        let err = plan_step_rows_for_free(
            &spec,
            q8_kv,
            per_pos,
            0,
            4_000u64 << 20,
            keep_free,
            trained,
            Some(trained + 1),
            floor,
            8,
            false,
            true,
        )
        .unwrap_err();
        assert!(matches!(err, EngError::BadRequest(_)), "got {err:?}");
    }

    #[test]
    fn step_plan_spec_progressive_kv_matches_short_context_expert_budget_at_token_zero() {
        use crate::family::mem::phase_residency::{PhaseResidencyConfig, ResidencyGeometry};

        let spec = qwen36_plan_spec();
        let geom = ResidencyGeometry::uniform(40, 256, 120 * 1024 * 1024, 2_800 * 1024 * 1024)
            .expect("uniform geometry");
        let env = StepProgressiveKvEnv {
            override_enabled: Some(true),
            phase_override_enabled: Some(true),
            initial_physical_tokens: 16_384,
            phase_residency: PhaseResidencyConfig {
                enabled: true,
                ..PhaseResidencyConfig::default()
            },
            ..StepProgressiveKvEnv::default()
        };
        let arbitrable = 6_000u64 << 20;

        let c64 =
            build_step_progressive_kv(&spec, true, 65_536, arbitrable, geom.clone(), &env, None)
                .unwrap()
                .expect("enabled");
        let c262 = build_step_progressive_kv(&spec, true, 262_144, arbitrable, geom, &env, None)
            .unwrap()
            .expect("enabled");

        assert_eq!(c64.physical_tokens(), 16_384);
        assert_eq!(c262.physical_tokens(), 16_384);
        assert_eq!(
            c64.current_expert_budget_bytes(),
            c262.current_expert_budget_bytes()
        );
        assert_eq!(c64.current_allocation(), c262.current_allocation());
        assert!(c262.saved_vs_fixed_bytes() > c64.saved_vs_fixed_bytes());
    }

    #[test]
    fn step_plan_spec_dynamic_recurrent_reserve_unlocks_qwen36_single_session_rows() {
        use crate::family::pooled_sessions::DynamicRecurrentReserveConfig;

        let spec = qwen36_plan_spec();
        let q8_kv = true;
        let per_pos = step_layout_kv_bytes_per_token(&spec, q8_kv).unwrap();
        let per_fixed = step_session_fixed_bytes(&spec, q8_kv).unwrap();
        assert_eq!(per_fixed, 65_863_680);
        let free = 2_000u64 << 20;
        let keep_free = 256u64 << 20;
        let trained = 262_144;
        let floor = 512;

        let static_plan = plan_step_rows_for_free(
            &spec, q8_kv, per_pos, 0, free, keep_free, trained, None, floor, 8, true, true,
        )
        .unwrap();
        assert_eq!(static_plan.funded_sessions, 8);
        assert_eq!(static_plan.backed_recurrent_sessions, 8);
        assert_eq!(static_plan.unlocked_recurrent_bytes, 0);

        let dyn_policy = DynamicRecurrentReserveConfig {
            override_enabled: Some(true),
            min_active_sessions: 1,
        };
        let dyn_plan = plan_step_rows_for_free_with_recurrent_policy(
            &spec, q8_kv, per_pos, 0, free, keep_free, trained, None, floor, 8, true, true,
            dyn_policy,
        )
        .unwrap();
        assert_eq!(dyn_plan.funded_sessions, 8);
        assert_eq!(dyn_plan.backed_recurrent_sessions, 1);
        assert_eq!(dyn_plan.unlocked_recurrent_bytes, 7 * 65_863_680);
        assert_eq!(
            static_plan.session_reserve - dyn_plan.session_reserve,
            7 * 65_863_680
        );
        assert_eq!(
            step_pooled_session_reserve_with_policy(&spec, q8_kv, 8, dyn_policy).unwrap(),
            dyn_plan.session_reserve
        );
        assert!(
            dyn_plan.rows >= static_plan.rows + 42_000,
            "expected >=42K extra KV rows unlocked on Qwen3.6 max_seqs=8, got {} vs {}",
            dyn_plan.rows,
            static_plan.rows
        );

        // Verify capability-driven discrete-CUDA automatic enablement with env unset vs integrated
        // default-off and explicit =0 rollback.
        let unset = DynamicRecurrentReserveConfig::default();
        assert_eq!(unset.activation_label(), "qualified-default");
        let discrete_auto = plan_step_rows_for_free_with_recurrent_policy_and_default(
            &spec,
            q8_kv,
            per_pos,
            0,
            free,
            keep_free,
            trained,
            None,
            floor,
            8,
            true,
            true,
            unset,
            crate::family::pooled_sessions::qualified_default_dynamic_recurrent_reserve_for_cuda(
                false,
            ),
        )
        .unwrap();
        assert_eq!(discrete_auto.backed_recurrent_sessions, 1);
        assert_eq!(discrete_auto.unlocked_recurrent_bytes, 7 * 65_863_680);
        assert_eq!(discrete_auto.session_reserve, dyn_plan.session_reserve);

        let integrated_unset = plan_step_rows_for_free_with_recurrent_policy_and_default(
            &spec,
            q8_kv,
            per_pos,
            0,
            free,
            keep_free,
            trained,
            None,
            floor,
            8,
            true,
            true,
            unset,
            crate::family::pooled_sessions::qualified_default_dynamic_recurrent_reserve_for_cuda(
                true,
            ),
        )
        .unwrap();
        assert_eq!(integrated_unset.backed_recurrent_sessions, 8);
        assert_eq!(integrated_unset.unlocked_recurrent_bytes, 0);

        let rollback = DynamicRecurrentReserveConfig::from_pairs(Some("0"), None).unwrap();
        assert_eq!(rollback.activation_label(), "explicit-env");
        let discrete_rollback = plan_step_rows_for_free_with_recurrent_policy_and_default(
            &spec,
            q8_kv,
            per_pos,
            0,
            free,
            keep_free,
            trained,
            None,
            floor,
            8,
            true,
            true,
            rollback,
            crate::family::pooled_sessions::qualified_default_dynamic_recurrent_reserve_for_cuda(
                false,
            ),
        )
        .unwrap();
        assert_eq!(discrete_rollback.backed_recurrent_sessions, 8);
        assert_eq!(discrete_rollback.unlocked_recurrent_bytes, 0);
        assert_eq!(
            discrete_rollback.session_reserve,
            static_plan.session_reserve
        );
    }

    #[test]
    fn flint_heterogeneous_per_visit_kv_layout_repr_and_snapshot_shape() {
        use crate::family::kv_format::{
            DEFAULT_PLANE_ALIGN, KvFormat, KvPlanePair, KvPrecisionOverride, KvPrecisionPolicy,
            KvTransformMeta,
        };
        use crate::family::step::layout::SlidingWindow;
        use crate::family::step::scratch::Count;

        // 49-layer Flint-like topology: 35 SWA (window=513, slack=16 -> ring=529) + 14 global
        // linear visits, heads_q=32, heads_kv=4, head_dim=128 (G=8).
        let mut sliding = Vec::with_capacity(49);
        for i in 0..49 {
            if i % 7 == 6 || i % 7 == 3 {
                sliding.push(None); // 14 global visits
            } else {
                sliding.push(Some(SlidingWindow::new(513, 16, 529).expect("sw")));
            }
        }
        assert_eq!(sliding.iter().filter(|s| s.is_none()).count(), 14);
        assert_eq!(sliding.iter().filter(|s| s.is_some()).count(), 35);

        let base_spec = StepPlanSpec::from_parts(
            "flint",
            [0, 0, 0, 49],
            [32, 4, 128],
            false,
            (128, [0; 4], 10_000.0, 1.0, 262_144),
        )
        .with_sliding_per_slot(sliding.clone())
        .expect("sliding_per_slot");

        // 1. Uniform F16 baseline: all 49 visits are F16 with KvTransformMeta::NONE.
        let f16_layout = base_spec.state_layout(4096, false).expect("f16 layout");
        assert_eq!(f16_layout.attention().len(), 49);
        for (slot, v) in f16_layout.attention().iter().enumerate() {
            assert_eq!(v.k_format, KvFormat::F16, "f16 slot {slot} k");
            assert_eq!(v.v_format, Some(KvFormat::F16), "f16 slot {slot} v");
            assert_eq!(v.transform, KvTransformMeta::NONE, "f16 slot {slot} tx");
            assert_eq!(v.sliding, sliding[slot]);
        }

        // 2. Hybrid packed global (Int4G32 + DH128 + sink4) with automatic F16 SWA rings.
        let q4_pair =
            KvPlanePair::uniform(KvFormat::INT4_G32, KvTransformMeta::FWHT_Q8_D128_SINK4_F16);
        let q4_spec = base_spec
            .clone()
            .with_kv_pair(q4_pair)
            .with_kv_transform(KvTransformMeta::FWHT_Q8_D128_SINK4_F16);
        let q4_layout = q4_spec.state_layout(4096, true).expect("q4 hybrid layout");
        let q4_state = State::from_layout(&Count::default(), &q4_layout).expect("count state");
        assert!(q4_state.has_quantized_visit());
        for (slot, v) in q4_layout.attention().iter().enumerate() {
            let vspec = q4_state.visit_spec(slot).expect("visit_spec");
            let repr = vspec
                .block_repr_desc(16, DEFAULT_PLANE_ALIGN)
                .expect("Contract B repr");
            if sliding[slot].is_some() {
                assert_eq!(v.k_format, KvFormat::F16, "SWA slot {slot} stays F16");
                assert_eq!(v.v_format, Some(KvFormat::F16));
                assert_eq!(v.transform, KvTransformMeta::NONE);
                assert!(!vspec.is_quantized());
                assert_eq!(repr.k_format, KvFormat::F16);
                assert_eq!(repr.v_format, Some(KvFormat::F16));
                assert_eq!(repr.transform, KvTransformMeta::NONE);
                assert_eq!(v.physical_rows, 529);
            } else {
                assert_eq!(v.k_format, KvFormat::INT4_G32, "global slot {slot} packed");
                assert_eq!(v.v_format, Some(KvFormat::INT4_G32));
                assert_eq!(v.transform, KvTransformMeta::FWHT_Q8_D128_SINK4_F16);
                assert!(vspec.is_quantized());
                assert_eq!(repr.k_format, q4_pair.k);
                assert_eq!(repr.v_format, Some(q4_pair.v));
                assert_eq!(repr.transform, q4_pair.transform);
                assert_eq!(v.physical_rows, 4096);
            }
        }

        // Marginal per-position growth reflects ONLY the 14 packed global visits (fixed SWA rings
        // cancel out) and saves >70% vs F16 global KV!
        let f16_per_pos = step_bytes_per_position(&base_spec).expect("f16 per_pos");
        let q4_per_pos = step_bytes_per_position(&q4_spec).expect("q4 per_pos");
        assert_eq!(f16_per_pos, 14 * 2 * 4 * 128 * 2); // 28,672 B/pos
        // Int4G32: per plane/head/pos = 64B codes + 8B scales = 72B -> 14 * 2 * 4 * 72 = 8,064 B/pos.
        assert_eq!(q4_per_pos, 14 * 2 * 4 * (64 + 8));
        assert!(q4_per_pos * 3 < f16_per_pos);

        // 3. Explicit per-layer KvPrecisionPolicy override: pin global slot 3 to F16 while other
        //    global visits use Int6G32+DH128 and SWA visits stay F16.
        let mut policy = KvPrecisionPolicy::default();
        policy.overrides.push(KvPrecisionOverride {
            layer: Some(3),
            head: None,
            pair: KvPlanePair::F16,
        });
        let q6_pair = KvPlanePair::uniform(KvFormat::INT6_G32, KvTransformMeta::FWHT_Q8_D128);
        let visit_pairs: Vec<KvPlanePair> = sliding
            .iter()
            .enumerate()
            .map(|(slot, sw)| policy.pair_for_visit(slot, sw.is_some(), q6_pair, KvPlanePair::F16))
            .collect();
        let hetero_spec = base_spec
            .with_kv_pair(q6_pair)
            .with_kv_transform(KvTransformMeta::FWHT_Q8_D128)
            .with_visit_kv_pairs(visit_pairs)
            .expect("visit_kv_pairs");
        let hetero_layout = hetero_spec.state_layout(2048, true).expect("hetero layout");
        assert_eq!(hetero_layout.attention()[3].k_format, KvFormat::F16);
        assert_eq!(
            hetero_layout.attention()[3].transform,
            KvTransformMeta::NONE
        );
        assert_eq!(hetero_layout.attention()[6].k_format, KvFormat::INT6_G32);
        assert_eq!(
            hetero_layout.attention()[6].transform,
            KvTransformMeta::FWHT_Q8_D128
        );
        assert_eq!(hetero_layout.attention()[0].k_format, KvFormat::F16);

        // SnapshotShape preserves exact per-visit heterogeneous formats, transforms, and windows.
        #[cfg(feature = "native-cuda")]
        {
            let snap = crate::family::step::snapshot::SnapshotShape::from_layout(&hetero_layout, 0)
                .expect("snapshot shape");
            assert_eq!(snap.visits.len(), 49);
            assert_eq!(snap.visits[3].k_format, KvFormat::F16);
            assert_eq!(snap.visits[6].k_format, KvFormat::INT6_G32);
            assert_eq!(snap.effective_visit_transform(3), KvTransformMeta::NONE);
            assert_eq!(
                snap.effective_visit_transform(6),
                KvTransformMeta::FWHT_Q8_D128
            );
            assert!(snap.visits[0].window.is_some());
            assert!(snap.visits[6].window.is_none());
        }
    }

    fn exact_dormant_cfg(
        hot_blocks: usize,
        park_mib: u64,
        nvme_max_mib: Option<u64>,
        compact_vram: bool,
    ) -> DormantExecConfig {
        let mut cfg = test_dormant_config(None);
        cfg.mode = DormantMode::Exact;
        cfg.high_watermark_blocks = hot_blocks;
        cfg.low_watermark_blocks = (hot_blocks * 3 / 4).max(4);
        cfg.sink_blocks = 2.min(cfg.low_watermark_blocks / 2).max(1);
        cfg.recent_blocks = 17
            .min(cfg.low_watermark_blocks.saturating_sub(cfg.sink_blocks + 1))
            .max(1);
        cfg.compact_vram = compact_vram;
        cfg.park_budget_bytes = park_mib << 20;
        cfg.nvme_dir = nvme_max_mib.map(|_| PathBuf::from("/tmp"));
        cfg.nvme_max_bytes = nvme_max_mib.map(|m| m << 20);
        cfg
    }

    #[test]
    fn dormant_physical_admission_admits_256k_and_512k_bounded_within_rtx3090_vram() {
        let spec = qwen36_plan_spec();
        let per_pos = 10_880u64;
        // Post-weight RTX 3090 VRAM with zero routed-expert offloading (~3,050 MiB free).
        let free_rtx3090 = 3_050u64 << 20;
        let keep_free = 384u64 << 20;
        let policy = crate::family::pooled_sessions::DynamicRecurrentReserveConfig::default();

        // Without dormant recall, 512K dense (5.31 GiB) fails closed.
        let dense_err = plan_step_rows_for_free(
            &spec,
            true,
            per_pos,
            0,
            free_rtx3090,
            keep_free,
            524_288,
            Some(524_288),
            512,
            1,
            true,
            true,
        )
        .unwrap_err();
        assert!(matches!(dense_err, EngError::MemoryPlan(_)));

        let cfg = exact_dormant_cfg(1024, 2048, Some(8192), true);
        let inputs = DormantPhysicalInputs {
            host_avail_bytes: Some(32u64 << 30),
            nvme_fs_free_bytes: Some(128u64 << 30),
            prefill_chunk_rows: 256,
            device_kv_budget_bytes: None,
        };

        // Both 256K and 512K admit bounded within 3,050 MiB free VRAM (0 expert offload).
        for &(trained, req, expected_cold_blocks) in &[
            (262_144usize, 262_144usize, 1280u64),
            (524_288, 524_288, 3328),
        ] {
            let plan = plan_step_rows_for_free_with_dormant(
                &spec,
                true,
                per_pos,
                0,
                free_rtx3090,
                keep_free,
                trained,
                Some(req),
                512,
                4,
                false,
                true,
                policy,
                false,
                Some(&cfg),
                inputs,
            )
            .expect("bounded dormant physical admission");
            assert_eq!(plan.rows, req);
            assert_eq!(plan.funded_sessions, 1);
            let dp = plan.dormant_plan.expect("dormant physical plan");
            assert_eq!(
                dp.backing,
                DormantGpuBackingMode::BoundedHotPool {
                    hot_pool_blocks: 1026,
                    hot_pool_rows: 131_328,
                    page_cells: 4096,
                    wave_q_batch: 1,
                }
            );
            assert_eq!(dp.gpu_kv_bytes, 1_428_848_640);
            assert_eq!(dp.gpu_recall_working_set_bytes, 11_026_432);
            assert_eq!(dp.gpu_simultaneous_bytes, 0);
            assert_eq!(dp.gpu_total_bytes, 1_428_848_640 + 11_026_432);
            assert_eq!(dp.host_pinned_staging_bytes, 53_477_376);
            assert_eq!(dp.required_cold_bytes, expected_cold_blocks * 1_392_640);
            assert!(keep_free + dp.gpu_total_bytes <= free_rtx3090);
        }
    }

    #[test]
    fn dormant_physical_admission_fails_closed_on_gpu_host_nvme_and_rollback() {
        let spec = qwen36_plan_spec();
        let per_pos = 10_880u64;
        let keep_free = 384u64 << 20;
        let policy = crate::family::pooled_sessions::DynamicRecurrentReserveConfig::default();
        let cfg = exact_dormant_cfg(1024, 2048, Some(8192), true);
        let healthy = DormantPhysicalInputs {
            host_avail_bytes: Some(32u64 << 30),
            nvme_fs_free_bytes: Some(128u64 << 30),
            prefill_chunk_rows: 256,
            device_kv_budget_bytes: None,
        };

        // 1. GPU VRAM too small for hot pool + recall working set -> MemoryPlan.
        let err = plan_step_rows_for_free_with_dormant(
            &spec,
            true,
            per_pos,
            0,
            1_500u64 << 20,
            keep_free,
            524_288,
            Some(524_288),
            512,
            1,
            true,
            true,
            policy,
            false,
            Some(&cfg),
            healthy,
        )
        .unwrap_err();
        assert!(matches!(err, EngError::MemoryPlan(_)), "got {err:?}");

        // 2. Host RAM spare below park + pinned staging commitment -> MemoryPlan.
        let low_ram = DormantPhysicalInputs {
            host_avail_bytes: Some(1024u64 << 20),
            ..healthy
        };
        let err =
            plan_dormant_physical_backing(&spec, &cfg, true, 524_288, 1, low_ram).unwrap_err();
        assert!(matches!(err, EngError::MemoryPlan(_)), "got {err:?}");

        // 3. Cold KV exceeds RAM park and FIFI_KV_DORMANT_NVME_DIR is unset -> MemoryPlan.
        let no_nvme_cfg = exact_dormant_cfg(1024, 1024, None, true);
        let err = plan_dormant_physical_backing(&spec, &no_nvme_cfg, true, 524_288, 1, healthy)
            .unwrap_err();
        assert!(matches!(err, EngError::MemoryPlan(_)), "got {err:?}");

        // 4. NVMe quota too small to cover cold overflow -> MemoryPlan.
        let tiny_nvme_cfg = exact_dormant_cfg(1024, 512, Some(256), true);
        let err = plan_dormant_physical_backing(&spec, &tiny_nvme_cfg, true, 524_288, 1, healthy)
            .unwrap_err();
        assert!(matches!(err, EngError::MemoryPlan(_)), "got {err:?}");

        // 5. Logical context exceeding bounded paged 1M ceiling -> MemoryPlan.
        let big_nvme_cfg = exact_dormant_cfg(1024, 4096, Some(32_768), true);
        let err = plan_dormant_physical_backing(&spec, &big_nvme_cfg, true, 1_048_577, 1, healthy)
            .unwrap_err();
        assert!(matches!(err, EngError::MemoryPlan(_)), "got {err:?}");

        // 6. Explicit rollback FIFI_KV_DORMANT_COMPACT_VRAM=0 forces Dense and refuses 512K on 3 GiB.
        let dense_cfg = exact_dormant_cfg(1024, 2048, Some(8192), false);
        let err = plan_step_rows_for_free_with_dormant(
            &spec,
            true,
            per_pos,
            0,
            3_050u64 << 20,
            keep_free,
            524_288,
            Some(524_288),
            512,
            1,
            true,
            true,
            policy,
            false,
            Some(&dense_cfg),
            healthy,
        )
        .unwrap_err();
        assert!(matches!(err, EngError::MemoryPlan(_)), "got {err:?}");

        // 7. Explicit exact_sessions=true, sessions=2 refuses 512K rather than silently degrading concurrency.
        let err = plan_step_rows_for_free_with_dormant(
            &spec,
            true,
            per_pos,
            0,
            3_050u64 << 20,
            keep_free,
            524_288,
            Some(524_288),
            512,
            2,
            true,
            true,
            policy,
            false,
            Some(&cfg),
            healthy,
        )
        .unwrap_err();
        assert!(matches!(err, EngError::MemoryPlan(_)), "got {err:?}");
    }

    #[test]
    fn bounded_pool_covers_admitted_rows_reports_the_thrash_condition() {
        let spec = qwen36_plan_spec();
        let cfg = exact_dormant_cfg(1024, 2048, Some(8192), true);
        let inputs = DormantPhysicalInputs {
            host_avail_bytes: Some(32u64 << 30),
            nvme_fs_free_bytes: Some(128u64 << 30),
            prefill_chunk_rows: 256,
            device_kv_budget_bytes: Some(3_050u64 << 20),
        };

        // 1,026 hot blocks at 128 tokens cover 131,328 rows; 262,144 admitted rows recall cold
        // blocks on every decode step.
        let thrash = plan_dormant_physical_backing(&spec, &cfg, true, 262_144, 1, inputs)
            .expect("bounded physical plan");
        assert!(matches!(
            thrash.backing,
            DormantGpuBackingMode::BoundedHotPool { .. }
        ));
        assert!(!bounded_pool_covers_admitted_rows(&thrash));
        // Receipt-only: the planner prices against this value and never reads it back.
        assert_eq!(thrash.device_kv_budget_bytes, Some(3_050u64 << 20));

        // A context the pool covers plans dense, so no cold block is needed for it.
        let covered = plan_dormant_physical_backing(&spec, &cfg, true, 65_536, 1, inputs)
            .expect("dense physical plan");
        assert!(matches!(covered.backing, DormantGpuBackingMode::Dense));
        assert!(bounded_pool_covers_admitted_rows(&covered));
    }

    #[test]
    fn hot_pool_auto_switch_is_tri_state() {
        assert!(!hot_pool_auto_qualified_default());
        assert!(!hot_pool_auto_from(None).expect("unset"));
        assert!(!hot_pool_auto_from(Some("")).expect("empty is unset"));
        assert!(hot_pool_auto_from(Some("1")).expect("on"));
        assert!(hot_pool_auto_from(Some("on")).expect("on"));
        assert!(!hot_pool_auto_from(Some("0")).expect("off"));
        assert!(!hot_pool_auto_from(Some("false")).expect("off"));
        assert!(!hot_pool_auto_from(Some("no")).expect("off"));
        assert!(hot_pool_auto_from(Some("maybe")).is_err());
    }

    #[test]
    fn automatic_hot_pool_follows_the_device_budget() {
        let spec = qwen36_plan_spec();
        let cfg = exact_dormant_cfg(1024, 2048, Some(8192), true);
        let inputs = |budget_mib: u64| DormantPhysicalInputs {
            host_avail_bytes: Some(32u64 << 30),
            nvme_fs_free_bytes: Some(128u64 << 30),
            prefill_chunk_rows: 256,
            device_kv_budget_bytes: Some(budget_mib << 20),
        };
        let logical_blocks = 262_144 / cfg.block_tokens;
        let floor = bounded_hot_pool_blocks(&cfg, 256);
        assert_eq!(floor, 1026);
        let plan = |budget_mib: u64, auto: bool| {
            plan_dormant_physical_backing_with_auto(
                &spec,
                &cfg,
                true,
                262_144,
                1,
                inputs(budget_mib),
                auto,
            )
            .expect("physical plan")
        };
        let pool_blocks = |plan: &DormantPhysicalPlan| match plan.backing {
            DormantGpuBackingMode::BoundedHotPool {
                hot_pool_blocks, ..
            } => hot_pool_blocks,
            DormantGpuBackingMode::Dense => usize::MAX,
        };

        // Off: the fixed pool, whatever the budget.
        assert_eq!(pool_blocks(&plan(3_050, false)), floor);

        // On, and the budget cannot cover the rows: the pool grows past the floor and the whole
        // plan stays inside the budget.
        let sized = plan(2_000, true);
        assert!(pool_blocks(&sized) > floor);
        assert!(pool_blocks(&sized) < logical_blocks);
        assert!(sized.gpu_total_bytes <= 2_000 << 20);

        // On, and the budget covers the rows: the plan goes dense and needs no cold block.
        let dense = plan(3_050, true);
        assert!(matches!(dense.backing, DormantGpuBackingMode::Dense));
        assert!(bounded_pool_covers_admitted_rows(&dense));
        assert!(dense.gpu_total_bytes <= 3_050 << 20);

        // On, and the budget cannot hold the floor: the floor stays for the caller to refuse.
        let tiny = plan(64, true);
        assert_eq!(pool_blocks(&tiny), floor);
        assert!(tiny.gpu_total_bytes > 64 << 20);

        // Without a measured budget the switch changes nothing.
        let mut unmeasured = inputs(3_050);
        unmeasured.device_kv_budget_bytes = None;
        let unmeasured = plan_dormant_physical_backing_with_auto(
            &spec, &cfg, true, 262_144, 1, unmeasured, true,
        )
        .expect("unmeasured plan");
        assert_eq!(pool_blocks(&unmeasured), floor);
    }

    #[test]
    fn dormant_physical_admission_accounts_sparse_simultaneous_and_flexible_cold_scaling() {
        let spec = qwen36_plan_spec();
        let keep_free = 256u64 << 20;
        let policy = crate::family::pooled_sessions::DynamicRecurrentReserveConfig::default();

        // 1a. Sparse mode with compact_vram=true on Q8 KV uses BoundedHotPool and accounts for
        //     `gpu_sparse_bytes` (sketch + score planes) without full-context GPU KV allocation.
        let mut sparse_cfg = exact_dormant_cfg(1024, 2048, Some(8192), true);
        sparse_cfg.mode = DormantMode::Sparse;
        let inputs = DormantPhysicalInputs {
            host_avail_bytes: Some(32u64 << 30),
            nvme_fs_free_bytes: Some(128u64 << 30),
            prefill_chunk_rows: 256,
            device_kv_budget_bytes: None,
        };
        let dp_bounded =
            plan_dormant_physical_backing(&spec, &sparse_cfg, true, 524_288, 1, inputs)
                .expect("sparse bounded physical plan");
        assert!(matches!(
            dp_bounded.backing,
            DormantGpuBackingMode::BoundedHotPool {
                hot_pool_blocks: 1026,
                ..
            }
        ));
        assert_eq!(dp_bounded.gpu_simultaneous_bytes, 0);
        assert!(dp_bounded.gpu_sparse_bytes > 0);
        let mut bs_cfg = sparse_cfg.clone();
        bs_cfg.sparse_prefill = true;
        bs_cfg.block_sketch = true;
        let dp_bs = plan_dormant_physical_backing(&spec, &bs_cfg, true, 524_288, 1, inputs)
            .expect("block_sketch bounded plan");
        let mut bo_cfg = bs_cfg.clone();
        bo_cfg.block_only = true;
        let dp_bo = plan_dormant_physical_backing(&spec, &bo_cfg, true, 524_288, 1, inputs)
            .expect("block_only bounded plan");
        let omitted_token_planes = 524_288u64
            * StepDormantExecutor::per_position_bytes(
                spec.global_attend_slots(),
                spec.heads_kv,
                bo_cfg.rank,
            );
        assert_eq!(
            dp_bs.gpu_sparse_bytes - dp_bo.gpu_sparse_bytes,
            omitted_token_planes
        );
        // Free VRAM covering hot KV + recall staging WITHOUT sparse sketch plane must fail closed.
        let no_sparse_free =
            keep_free + dp_bounded.gpu_kv_bytes + dp_bounded.gpu_recall_working_set_bytes;
        let sparse_per_pos = 10_880u64
            + StepDormantExecutor::per_position_bytes(
                spec.attend_slots,
                spec.heads_kv,
                sparse_cfg.rank,
            );
        let sparse_fixed =
            StepDormantExecutor::fixed_bytes(spec.heads_kv, spec.head_dim, &sparse_cfg);
        let err = plan_step_rows_for_free_with_dormant(
            &spec,
            true,
            sparse_per_pos,
            sparse_fixed,
            no_sparse_free,
            keep_free,
            524_288,
            Some(524_288),
            512,
            1,
            true,
            false,
            policy,
            false,
            Some(&sparse_cfg),
            inputs,
        )
        .unwrap_err();
        assert!(matches!(err, EngError::MemoryPlan(_)), "got {err:?}");
        // Adding sparse plane bytes admits 512K cleanly on ~2.1 GiB free VRAM.
        let with_sparse = plan_step_rows_for_free_with_dormant(
            &spec,
            true,
            sparse_per_pos,
            sparse_fixed,
            no_sparse_free + dp_bounded.gpu_sparse_bytes,
            keep_free,
            524_288,
            Some(524_288),
            512,
            1,
            true,
            false,
            policy,
            false,
            Some(&sparse_cfg),
            inputs,
        )
        .expect("sparse bounded 512K plan with sparse headroom");
        assert_eq!(with_sparse.rows, 524_288);

        // 1b. Sparse mode on non-bounded Q8 geometry (16:1 GQA at D=256) falls back to Dense
        //     and accounts for temporary simultaneous full+hot backing.
        let mut non_bounded_spec = spec.clone();
        non_bounded_spec.heads_q = 32;
        let mut dense_sparse_cfg = exact_dormant_cfg(64, 1024, Some(4096), true);
        dense_sparse_cfg.mode = DormantMode::Sparse;
        let dp = plan_dormant_physical_backing(
            &non_bounded_spec,
            &dense_sparse_cfg,
            true,
            32_768,
            1,
            inputs,
        )
        .expect("sparse dense physical plan");
        assert_eq!(dp.backing, DormantGpuBackingMode::Dense);
        assert!(dp.gpu_simultaneous_bytes > 0);
        assert!(dp.gpu_sparse_bytes > 0);
        let dense_sparse_fixed = StepDormantExecutor::fixed_bytes(
            non_bounded_spec.heads_kv,
            non_bounded_spec.head_dim,
            &dense_sparse_cfg,
        );
        // Free VRAM covering dense + sparse WITHOUT simultaneous compact pool must fail closed.
        let no_sim_free = keep_free + dp.gpu_kv_bytes + dp.gpu_sparse_bytes;
        let err = plan_step_rows_for_free_with_dormant(
            &non_bounded_spec,
            true,
            sparse_per_pos,
            dense_sparse_fixed,
            no_sim_free,
            keep_free,
            32_768,
            Some(32_768),
            512,
            1,
            true,
            false,
            policy,
            false,
            Some(&dense_sparse_cfg),
            inputs,
        )
        .unwrap_err();
        assert!(matches!(err, EngError::MemoryPlan(_)), "got {err:?}");
        // Adding simultaneous bytes admits cleanly.
        let with_sim = plan_step_rows_for_free_with_dormant(
            &non_bounded_spec,
            true,
            sparse_per_pos,
            dense_sparse_fixed,
            no_sim_free + dp.gpu_simultaneous_bytes,
            keep_free,
            32_768,
            Some(32_768),
            512,
            1,
            true,
            false,
            policy,
            false,
            Some(&dense_sparse_cfg),
            inputs,
        )
        .expect("sparse plan with simultaneous headroom");
        assert_eq!(with_sim.rows, 32_768);

        // 2. Flexible requested=None scales bounded logical rows to cold-tier (RAM-only) ceiling.
        let ram_only_cfg = exact_dormant_cfg(128, 256, None, true);
        let flex = plan_step_rows_for_free_with_dormant(
            &spec,
            true,
            10_880,
            0,
            3_050u64 << 20,
            keep_free,
            524_288,
            None,
            512,
            1,
            true,
            true,
            policy,
            false,
            Some(&ram_only_cfg),
            inputs,
        )
        .expect("flexible bounded admission");
        let flex_dp = flex.dormant_plan.expect("dormant plan");
        assert!(flex.rows < 524_288);
        assert!(flex.rows > 128 * 128);
        assert_eq!(flex_dp.nvme_required_bytes, 0);
        assert!(flex_dp.required_cold_bytes <= flex_dp.effective_ram_cold_bytes);

        // 3. PeerKvTier armed falls back to Dense (never selects BoundedHotPool).
        let mut peer_cfg = exact_dormant_cfg(1024, 2048, Some(16_384), true);
        peer_cfg.peer = Some(crate::family::step::peer_tier::PeerTierConfig {
            device: 1,
            budget_mib: 4096,
        });
        let peer_dp = plan_dormant_physical_backing(&spec, &peer_cfg, true, 262_144, 1, inputs)
            .expect("peer tier dense physical plan");
        assert_eq!(peer_dp.backing, DormantGpuBackingMode::Dense);

        // 4. ParkStore per-block key/digest overhead (137 B/block) is respected at exact boundary:
        //    2048 MiB / 10 layers = 214,748,364 B -> 214,748,364 / (139,264 + 137) = 1,540 blocks
        //    (NOT 1,542 blocks without overhead). With hot=1024 (low_watermark=768), 1,540 cold
        //    blocks allows 2,308 total blocks (295,424 rows) and rejects 2,310 blocks (295,680).
        let boundary_cfg = exact_dormant_cfg(1024, 2048, None, true);
        let ok_boundary =
            plan_dormant_physical_backing(&spec, &boundary_cfg, true, 2308 * 128, 1, inputs)
                .expect("1540 cold blocks/layer must admit cleanly");
        assert_eq!(ok_boundary.nvme_required_bytes, 0);
        let err_boundary =
            plan_dormant_physical_backing(&spec, &boundary_cfg, true, 2310 * 128, 1, inputs)
                .unwrap_err();
        assert!(
            matches!(err_boundary, EngError::MemoryPlan(_)),
            "1542 cold blocks/layer must fail closed once 137 B ParkStore metadata is charged, got {err_boundary:?}"
        );
    }

    #[test]
    fn tier_aware_admission_conserves_positions_across_device_host_and_nvme() {
        let spec = qwen36_plan_spec();
        let q8 = spec.q8_kv().expect("q8_kv");
        let per_position = step_layout_kv_bytes_per_token(&spec, q8).expect("layout rate");
        assert!(per_position > 0);
        let keep = 8 * 1024 * 1024;
        let rows = 4_096usize;
        let device_rows = 1_024usize;
        let host_rows = 2_048usize;
        let nvme_rows = rows - device_rows - host_rows;

        let staging = 4 * 1024 * 1024;
        let transient = 2 * 1024 * 1024;
        let outstanding = 3 * 1024 * 1024;
        let device_budget = keep + per_position * device_rows as u64;
        let host_outstanding = 1024u64;
        let nvme_outstanding = 2048u64;
        // Deliberate unusable tails on both spill tiers: only whole positions can be committed.
        let host_available = per_position * host_rows as u64 + 7 + host_outstanding;
        let nvme_available = per_position * nvme_rows as u64 + 3 + nvme_outstanding;
        let tiers = StepTierBudget {
            free_device_bytes: device_budget + outstanding + staging + transient,
            outstanding_device_bytes: outstanding,
            staging_device_bytes: staging,
            transient_device_bytes: transient,
            host_available_bytes: Some(host_available),
            host_outstanding_bytes: host_outstanding,
            host_kv_authorized: true,
            local_nvme_available_bytes: Some(nvme_available),
            local_nvme_outstanding_bytes: nvme_outstanding,
            local_nvme_kv_authorized: true,
        };
        let policy = crate::family::pooled_sessions::DynamicRecurrentReserveConfig::default();
        let plan = plan_step_rows_for_free_with_tiers(
            &spec,
            q8,
            per_position,
            0,
            tiers,
            keep,
            65_536,
            Some(rows),
            rows,
            1,
            true,
            false,
            policy,
            false,
            None,
            DormantPhysicalInputs::default(),
        )
        .expect("all three tiers together admit the requested rows");
        assert_eq!(plan.rows, rows);
        let tier = plan.tier_plan.expect("non-dormant tier plan receipt");
        assert_eq!(tier.rows, rows);
        assert_eq!(tier.device_positions, device_rows as u64);
        assert_eq!(tier.host_positions, host_rows as u64);
        assert_eq!(tier.local_nvme_positions, nvme_rows as u64);
        assert_eq!(
            tier.device_positions + tier.host_positions + tier.local_nvme_positions,
            rows as u64
        );
        assert_eq!(tier.device_kv_bytes, per_position * device_rows as u64);
        assert_eq!(tier.host_kv_bytes, per_position * host_rows as u64);
        assert_eq!(tier.local_nvme_kv_bytes, per_position * nvme_rows as u64);
        assert_eq!(
            tier.device_kv_bytes + tier.host_kv_bytes + tier.local_nvme_kv_bytes,
            per_position * rows as u64
        );
        assert_eq!(tier.device_budget_bytes, device_budget);
        assert_eq!(tier.outstanding_device_bytes, outstanding);
        assert_eq!(tier.device_staging_bytes, staging);
        assert_eq!(tier.device_transient_bytes, transient);
        assert_eq!(
            tier.host_capacity_bytes,
            per_position * host_rows as u64 + 7
        );
        assert_eq!(
            tier.local_nvme_capacity_bytes,
            per_position * nvme_rows as u64 + 3
        );

        // One more requested row exceeds the whole-position capacity of every tier together and
        // is refused explicitly rather than borrowing an unusable spill tail.
        let refused = plan_step_rows_for_free_with_tiers(
            &spec,
            q8,
            per_position,
            0,
            tiers,
            keep,
            65_536,
            Some(rows + 1),
            rows + 1,
            1,
            true,
            false,
            policy,
            false,
            None,
            DormantPhysicalInputs::default(),
        )
        .unwrap_err();
        assert!(
            matches!(refused, EngError::MemoryPlan(_)),
            "got {refused:?}"
        );
    }

    #[test]
    fn tier_aware_admission_treats_unknown_or_unauthorized_spill_as_zero_and_refuses_overcommit() {
        let spec = qwen36_plan_spec();
        let q8 = spec.q8_kv().expect("q8_kv");
        let per_position = step_layout_kv_bytes_per_token(&spec, q8).expect("layout rate");
        let keep = 2 * 1024 * 1024;
        let device_rows = 512usize;
        let free = keep + per_position * device_rows as u64;
        let policy = crate::family::pooled_sessions::DynamicRecurrentReserveConfig::default();
        let huge = 1u64 << 50;

        // Even a huge host/NVMe figure is not capacity when the caller has not authorized a
        // physically-backed spill tier.
        let unauthorized = StepTierBudget {
            free_device_bytes: free,
            outstanding_device_bytes: 0,
            staging_device_bytes: 0,
            transient_device_bytes: 0,
            host_available_bytes: Some(huge),
            host_outstanding_bytes: 0,
            host_kv_authorized: false,
            local_nvme_available_bytes: Some(huge),
            local_nvme_outstanding_bytes: 0,
            local_nvme_kv_authorized: false,
        };
        let refused = plan_step_rows_for_free_with_tiers(
            &spec,
            q8,
            per_position,
            0,
            unauthorized,
            keep,
            65_536,
            Some(device_rows + 1),
            device_rows + 1,
            1,
            true,
            false,
            policy,
            false,
            None,
            DormantPhysicalInputs::default(),
        )
        .unwrap_err();
        assert!(
            matches!(refused, EngError::MemoryPlan(_)),
            "unauthorized spill must contribute zero, got {refused:?}"
        );

        // Authorized but absent capacity is also zero.
        let unknown = StepTierBudget {
            host_available_bytes: None,
            host_kv_authorized: true,
            local_nvme_available_bytes: None,
            local_nvme_kv_authorized: true,
            ..unauthorized
        };
        assert_eq!(unknown.host_kv_capacity_bytes("qwen3.6").unwrap(), 0);
        assert_eq!(unknown.local_nvme_kv_capacity_bytes("qwen3.6").unwrap(), 0);

        // Existing commitments above the available tier, and device commitments above free
        // bytes, fail closed with a named MemoryPlan error.
        let over_host = StepTierBudget {
            host_available_bytes: Some(100),
            host_outstanding_bytes: 101,
            host_kv_authorized: true,
            ..unauthorized
        };
        assert!(matches!(
            over_host.host_kv_capacity_bytes("qwen3.6"),
            Err(EngError::MemoryPlan(_))
        ));
        let over_device = StepTierBudget {
            outstanding_device_bytes: free + 1,
            ..unauthorized
        };
        assert!(matches!(
            over_device.device_budget_bytes("qwen3.6"),
            Err(EngError::MemoryPlan(_))
        ));

        // The legacy scalar entrypoint still yields a device-only receipt with every position on
        // the device and zero spill.
        let legacy = plan_step_rows_for_free(
            &spec,
            q8,
            per_position,
            0,
            free,
            keep,
            65_536,
            None,
            1,
            1,
            true,
            false,
        )
        .expect("legacy device-only plan");
        let receipt = legacy.tier_plan.expect("device-only receipt");
        assert_eq!(receipt.rows, legacy.rows);
        assert_eq!(receipt.device_positions, legacy.rows as u64);
        assert_eq!(receipt.host_positions, 0);
        assert_eq!(receipt.local_nvme_positions, 0);
        assert_eq!(receipt.host_kv_bytes, 0);
        assert_eq!(receipt.local_nvme_kv_bytes, 0);
    }

    #[test]
    fn planned_category_bytes_match_the_admitted_layout_categories() {
        let spec = qwen36_plan_spec();
        let rows = 4_096usize;
        let (global, sliding, recurrent) =
            step_planned_category_bytes(&spec, rows, true).expect("planned categories");
        let layout = spec.state_layout(rows, true).expect("layout");
        assert_eq!(sliding, 0, "qwen3.6 has only full-attention visits");
        let expected_global: u64 = layout
            .attention()
            .iter()
            .map(|visit| {
                visit.k_plane_bytes as u64
                    + visit.v_plane_bytes as u64
                    + visit.index_key_bytes as u64
            })
            .sum();
        assert_eq!(global, expected_global);
        let expected_recurrent = layout.recurrent_slab_bytes() as u64
            + layout.extra_fixed().aligned_bytes as u64
            + layout.qsa_raw_rings_bytes() as u64;
        assert_eq!(recurrent, expected_recurrent);
        assert!(global > 0 && recurrent > 0);
        assert_eq!(
            global + sliding + recurrent,
            layout.kv_slab_bytes() as u64 + expected_recurrent,
            "the planned requirement accounts the layout's KV slab plus recurrent backing"
        );
    }

    #[cfg(unix)]
    #[test]
    fn dormant_and_session_park_share_one_disk_budget_and_sync_resource_ledger() {
        use crate::family::kv_disk::{Resolved, SharedDiskBudget, SharedDiskTier};
        use crate::family::mem::resource_ledger::{
            PhysicalMemoryDomain, ResourceCategory, ResourceLedger,
        };
        use crate::family::session_park::{SessionParkConfig, SessionParkStore};

        if !crate::kernels::cuda::device_present(
            "dormant_exec::dormant_and_session_park_share_one_disk_budget_and_sync_resource_ledger",
        ) {
            return;
        }
        use std::os::unix::fs::PermissionsExt;

        let ctx = CudaContext::new().expect("CUDA context");
        let spec = qwen36_plan_spec();
        let dormant_dir = tempfile::tempdir().expect("dormant tempdir");
        let park_dir = tempfile::tempdir().expect("park tempdir");
        std::fs::set_permissions(dormant_dir.path(), std::fs::Permissions::from_mode(0o700))
            .expect("chmod 0700 dormant");
        std::fs::set_permissions(park_dir.path(), std::fs::Permissions::from_mode(0o700))
            .expect("chmod 0700 park");

        let mut dormant_cfg = test_dormant_config(None);
        dormant_cfg.park_budget_bytes = 512 * 1024;
        dormant_cfg.nvme_dir = Some(dormant_dir.path().to_path_buf());
        dormant_cfg.nvme_max_bytes = Some(16 << 20);
        let exec = StepDormantExecutor::new_with_peer_pool(
            &ctx,
            spec.attend_slots,
            spec.heads_q,
            spec.heads_kv,
            spec.head_dim,
            512,
            spec.delta_slots,
            dormant_cfg,
            spec.causal_namespace(128),
            None,
        )
        .expect("dormant executor");
        let initial_budget = exec
            .shared_disk_budget()
            .expect("dormant opens a SharedDiskBudget");

        let ledger = Arc::new(ResourceLedger::discrete(24 << 30, 32 << 30));
        let (dormant_rc, _guard) =
            StepDormantExecutor::bind_dormant_init(Some(exec), Some(&ledger));
        let exec_ref = dormant_rc.as_deref().expect("rc executor");

        let park_cfg = SessionParkConfig {
            session_park: true,
            semantic_anchors: false,
            max_entries: 4,
            gdn_budget_bytes: 16 << 20,
            park_budget_bytes: 512 * 1024,
            nvme_dir: Some(park_dir.path().to_path_buf()),
            nvme_max_bytes: Some(16 << 20),
            ..SessionParkConfig::default()
        };
        let park = SessionParkStore::from_loop_step_config(
            &ctx,
            &spec,
            crate::family::session_park::ParkKvFormat::Int8G32,
            park_cfg,
        )
        .expect("session park");

        // 1. When no external SharedDiskBudget was created by kv_disk, SessionParkStore adopts
        //    dormant's existing Arc<SharedDiskBudget>.
        let mut opened_inherit = (Some(park), None);
        StepDormantExecutor::reconcile_opened_session_park(
            Some(exec_ref),
            &mut opened_inherit,
            Some(&ledger),
        );
        let adopted_budget = opened_inherit
            .0
            .as_ref()
            .expect("live session park")
            .telemetry_arc()
            .shared_disk_budget()
            .expect("inherited dormant SharedDiskBudget");
        assert!(Arc::ptr_eq(&initial_budget, &adopted_budget));
        assert!(opened_inherit.1.is_none());

        // 2. When kv_disk yields a new authoritative SharedDiskBudget, dormant rebinds onto it
        //    and ResourceLedger aggregates both without double counting.
        let kv_budget = SharedDiskBudget::partition(32 << 20, None, true);
        let resolved = Resolved {
            dir: park_dir.path().to_path_buf(),
            quota_bytes: 32 << 20,
            host_bytes: None,
        };
        let mut opened_override = (
            opened_inherit.0.take(),
            Some((resolved, Arc::clone(&kv_budget))),
        );
        StepDormantExecutor::reconcile_opened_session_park(
            Some(exec_ref),
            &mut opened_override,
            Some(&ledger),
        );
        let rebound_budget = exec_ref
            .shared_disk_budget()
            .expect("rebound SharedDiskBudget");
        assert!(Arc::ptr_eq(&rebound_budget, &kv_budget));

        kv_budget.reconcile_tier(SharedDiskTier::Honeycomb, 0, 4096, 0, 0);
        exec_ref.sync_nvme_resource_ledger();
        let snap = ledger.snapshot();
        let hc = snap.category(
            PhysicalMemoryDomain::LocalNvme,
            ResourceCategory::SessionState,
        );
        assert_eq!(hc.backed_bytes, 4096);
        assert!(
            exec_ref.nvme_physical_accounting().is_some(),
            "active dormant NvmeSpillFile slabs expose physical accounting"
        );
        kv_budget.release_committed(SharedDiskTier::Honeycomb, 4096);
        exec_ref.sync_nvme_resource_ledger();
        let cleared = ledger.snapshot();
        let hc_cleared = cleared.category(
            PhysicalMemoryDomain::LocalNvme,
            ResourceCategory::SessionState,
        );
        assert_eq!(hc_cleared.backed_bytes, 0);
    }

    #[cfg(unix)]
    #[test]
    fn standalone_nvme_source_id_avoids_key_zero_rebinds_and_clears_on_drop() {
        use crate::family::mem::resource_ledger::{
            LocalNvmeBudgetInput, PhysicalMemoryDomain, ResourceCategory, ResourceLedger,
        };
        use std::os::unix::fs::PermissionsExt;
        use std::sync::atomic::Ordering;

        if !crate::kernels::cuda::device_present(
            "dormant_exec::standalone_nvme_source_id_avoids_key_zero_rebinds_and_clears_on_drop",
        ) {
            return;
        }
        let ctx = CudaContext::new().expect("CUDA context");
        let spec = qwen36_plan_spec();
        let dormant_dir = tempfile::tempdir().expect("dormant tempdir");
        std::fs::set_permissions(dormant_dir.path(), std::fs::Permissions::from_mode(0o700))
            .expect("chmod 0700 dormant");

        let mut dormant_cfg = test_dormant_config(None);
        dormant_cfg.park_budget_bytes = 512 * 1024;
        dormant_cfg.nvme_dir = Some(dormant_dir.path().to_path_buf());
        dormant_cfg.nvme_max_bytes = Some(16 << 20);
        let exec = StepDormantExecutor::new_with_peer_pool(
            &ctx,
            spec.attend_slots,
            spec.heads_q,
            spec.heads_kv,
            spec.head_dim,
            512,
            spec.delta_slots,
            dormant_cfg,
            spec.causal_namespace(129),
            None,
        )
        .expect("dormant executor");
        // Exercise the standalone path (shared_disk_budget == None) before attaching any ledger.
        *exec.shared_disk_budget.borrow_mut() = None;
        let expected_bytes = {
            let mut stages = exec.stages.borrow_mut();
            let block_bytes = stages[0]
                .layout()
                .block_payload_bytes(128)
                .expect("block len");
            let payload = vec![0x5Au8; block_bytes];
            stages[0]
                .nvme_spill_mut()
                .expect("nvme spill")
                .write_block(0, [7u8; 32], 128, &payload, &[0x11u8; 32])
                .expect("write standalone block");
            drop(stages);
            exec.nvme_physical_accounting()
                .expect("physical accounting")
                .physical_allocated_bytes
        };
        assert!(expected_bytes > 0);

        let ledger1 = Arc::new(ResourceLedger::discrete(24 << 30, 32 << 30));
        // Direct source_id=0 publish must remain isolated and un-clobbered across syncs and drop.
        ledger1.record_local_nvme_budget(LocalNvmeBudgetInput {
            total_quota_bytes: 8 << 20,
            kv_disk_quota_bytes: 8 << 20,
            kv_disk_used_bytes: 4096,
            kv_disk_committed_bytes: 4096,
            ..LocalNvmeBudgetInput::default()
        });

        exec.attach_resource_ledger(&ledger1);
        let source_id = exec.standalone_nvme_source_id.load(Ordering::Acquire);
        assert_ne!(
            source_id, 0,
            "standalone CAS must never resolve to source_id=0"
        );
        let snap1 = ledger1.snapshot();
        assert_eq!(
            snap1
                .category(
                    PhysicalMemoryDomain::LocalNvme,
                    ResourceCategory::SessionState
                )
                .backed_bytes,
            expected_bytes
        );

        // Second sync must update the same non-zero source_id without leaving an orphaned key-0 row.
        exec.sync_nvme_resource_ledger();
        let snap2 = ledger1.snapshot();
        assert_eq!(
            snap2
                .category(
                    PhysicalMemoryDomain::LocalNvme,
                    ResourceCategory::SessionState
                )
                .backed_bytes,
            expected_bytes
        );
        assert_eq!(
            snap2
                .category(PhysicalMemoryDomain::LocalNvme, ResourceCategory::GlobalKv)
                .backed_bytes,
            4096
        );

        // Rebinding onto a second ledger clears the prior ledger's standalone SessionState entry.
        let ledger2 = Arc::new(ResourceLedger::discrete(24 << 30, 32 << 30));
        exec.attach_resource_ledger(&ledger2);
        assert_eq!(
            ledger1
                .snapshot()
                .category(
                    PhysicalMemoryDomain::LocalNvme,
                    ResourceCategory::SessionState
                )
                .backed_bytes,
            0
        );
        assert_eq!(
            ledger2
                .snapshot()
                .category(
                    PhysicalMemoryDomain::LocalNvme,
                    ResourceCategory::SessionState
                )
                .backed_bytes,
            expected_bytes
        );

        drop(exec);
        assert_eq!(
            ledger2
                .snapshot()
                .category(
                    PhysicalMemoryDomain::LocalNvme,
                    ResourceCategory::SessionState
                )
                .backed_bytes,
            0
        );
    }

    #[test]
    fn step_tier_budget_and_plan_validate_discrete_and_unified_resource_ledgers() {
        use crate::family::mem::{
            PhysicalMemoryDomain, ResourceCategory, ResourceLedger, ResourceOwnerKind,
        };

        const GIB: u64 = 1 << 30;
        let spec = qwen36_plan_spec();
        let q8 = spec.q8_kv().expect("q8_kv");
        let per_position = step_layout_kv_bytes_per_token(&spec, q8).expect("layout rate");
        let keep = 256 * 1024 * 1024;
        let device_rows = 256usize;
        let host_rows = 512usize;
        let nvme_rows = 256usize;
        let rows = device_rows + host_rows + nvme_rows;

        let dev_free = keep + per_position * device_rows as u64;
        let discrete = std::sync::Arc::new(ResourceLedger::discrete(
            dev_free,
            per_position * host_rows as u64,
        ));
        discrete.set_local_nvme_capacity(Some(per_position * nvme_rows as u64));

        let tiers = StepTierBudget::from_ledger(&discrete, dev_free * 2, 0, 0, true, true);
        let policy = crate::family::pooled_sessions::DynamicRecurrentReserveConfig::default();
        let planned = plan_step_rows_for_free_with_tiers(
            &spec,
            q8,
            per_position,
            0,
            tiers,
            keep,
            65_536,
            Some(rows),
            rows,
            1,
            true,
            false,
            policy,
            false,
            None,
            DormantPhysicalInputs::default(),
        )
        .expect("discrete ResourceLedger admits 3-tier step KV plan");
        let tp = planned.tier_plan.expect("tier receipt");
        assert_eq!(tp.rows, rows);
        assert_eq!(tp.device_positions, device_rows as u64);
        assert_eq!(tp.host_positions, host_rows as u64);
        assert_eq!(tp.local_nvme_positions, nvme_rows as u64);
        tp.validate_against_resource_ledger(&discrete)
            .expect("discrete ledger validates settled split");

        // Concurrent LocalNvme peer reservation shrinks headroom and refuses cleanly.
        let owner = discrete.register_owner(ResourceOwnerKind::SessionPark, "nvme_peer");
        let lease = discrete
            .try_reserve(
                owner,
                PhysicalMemoryDomain::LocalNvme,
                ResourceCategory::GlobalKv,
                per_position,
            )
            .expect("peer nvme reserve");
        assert!(matches!(
            tp.validate_against_resource_ledger(&discrete),
            Err(EngError::MemoryPlan(_))
        ));
        drop(lease);

        // Unified memory: working-set ceiling = dev_free, total pool = dev_free + host_rows*pos.
        // `from_ledger` must NOT double-count unified memory as both device and host headroom.
        let uma_cap = dev_free + per_position * host_rows as u64;
        let uma = ResourceLedger::unified(uma_cap, Some(dev_free));
        let uma_tiers = StepTierBudget::from_ledger(&uma, dev_free, 0, 0, true, false);
        assert_eq!(uma_tiers.free_device_bytes, dev_free);
        assert_eq!(
            uma_tiers.host_available_bytes,
            Some(per_position * host_rows as u64)
        );
        let uma_rows = device_rows + host_rows;
        let uma_plan = plan_step_rows_for_free_with_tiers(
            &spec,
            q8,
            per_position,
            0,
            uma_tiers,
            keep,
            65_536,
            Some(uma_rows),
            uma_rows,
            1,
            true,
            false,
            policy,
            false,
            None,
            DormantPhysicalInputs::default(),
        )
        .expect("unified ResourceLedger admits up to combined pool without double-counting");
        let uma_tp = uma_plan.tier_plan.expect("uma tier receipt");
        uma_tp
            .validate_against_resource_ledger(&uma)
            .expect("validates against unified pool");
        assert!(
            plan_step_rows_for_free_with_tiers(
                &spec,
                q8,
                per_position,
                0,
                uma_tiers,
                keep,
                65_536,
                Some(uma_rows + 1),
                uma_rows + 1,
                1,
                true,
                false,
                policy,
                false,
                None,
                DormantPhysicalInputs::default(),
            )
            .is_err(),
            "UMA ledger must refuse 1 row above combined pool"
        );

        // Device-only helper respects existing discrete expert/peer commitments.
        let strict_dev = std::sync::Arc::new(ResourceLedger::discrete(4 * GIB, 8 * GIB));
        let exp_owner = strict_dev.register_owner(ResourceOwnerKind::ExpertPool, "experts");
        let _exp_lease = strict_dev
            .try_reserve(
                exp_owner,
                PhysicalMemoryDomain::DiscreteDevice,
                ResourceCategory::ExpertWeights,
                3 * GIB,
            )
            .expect("expert lease");
        assert!(
            plan_device_kv_tier_against_ledger(
                "raon1",
                ((2 * GIB) / per_position) as usize,
                per_position,
                8 * GIB,
                0,
                Some(&strict_dev),
            )
            .is_err(),
            "must refuse 2 GiB KV when only 1 GiB remains above 3 GiB expert lease"
        );
        plan_device_kv_tier_against_ledger(
            "raon1",
            128,
            per_position,
            8 * GIB,
            0,
            Some(&strict_dev),
        )
        .expect("128 rows easily fit within 1 GiB remaining headroom");
    }

    #[test]
    fn bounded_dormant_plans_cross_family_gqa4_and_gqa16_accurately() {
        let cfg = exact_dormant_cfg(1024, 2048, Some(8192), true);
        let inputs = DormantPhysicalInputs {
            host_avail_bytes: Some(32u64 << 30),
            nvme_fs_free_bytes: Some(128u64 << 30),
            prefill_chunk_rows: 256,
            device_kv_budget_bytes: None,
        };

        // MiniCPM5 geometry: G=16 (H=32, KV=2, D=128), verifying 2,129,920 B G=16 paged scratch
        // (1 * 32 * 128 * 130 * 4 B at PAGED_SPLITS=128) + 4 * 1,114,112 B wave stage =
        // 6,586,368 B working set (not under-counted via 8 * KV_HEADS).
        let minicpm = StepPlanSpec::from_parts(
            "minicpm5_moe",
            [0, 0, 0, 40],
            [32, 2, 128],
            true,
            (128, [0; 4], 10_000.0, 1.0, 262_144),
        );
        let plan16 = plan_dormant_physical_backing(&minicpm, &cfg, true, 262_144, 1, inputs)
            .expect("G=16 D=128 plan");
        assert!(matches!(
            plan16.backing,
            DormantGpuBackingMode::BoundedHotPool {
                page_cells: 4096,
                ..
            }
        ));
        let expected_g16_paged = attn_q8_part_bytes_for(1, 32, 128, PAGED_SPLITS).unwrap() as u64;
        assert_eq!(expected_g16_paged, 2_129_920);
        assert_eq!(plan16.gpu_recall_working_set_bytes, 6_586_368);
        assert_eq!(
            StepDormantExecutor::cow_dormant_working_set_bytes(262_144, 1026, 32, 2, 128, 128)
                .unwrap(),
            6_586_368
        );

        // SenseNova / Qwen3.5 G=4 geometry: H=16, KV=4, D=256 (2,113,536 B paged scratch at
        // PAGED_SPLITS=128 + 4 * 4,456,448 B wave stage = 19,939,328 B working set).
        let sensenova = StepPlanSpec::from_parts(
            "sensenova_loop",
            [24, 8192 * 3, 32 * 128 * 128, 14],
            [16, 4, 256],
            true,
            (64, [11, 11, 10, 0], 10_000_000.0, 1.0, 262_144),
        );
        let plan4 = plan_dormant_physical_backing(&sensenova, &cfg, true, 262_144, 1, inputs)
            .expect("G=4 D=256 plan");
        assert!(matches!(
            plan4.backing,
            DormantGpuBackingMode::BoundedHotPool {
                page_cells: 4096,
                ..
            }
        ));
        let expected_g4_paged = attn_q8_part_bytes_for(1, 16, 256, PAGED_SPLITS).unwrap() as u64;
        assert_eq!(expected_g4_paged, 2_113_536);
        assert_eq!(plan4.gpu_recall_working_set_bytes, 19_939_328);

        // Unsupported geometry G=16 with head_dim=256 must never select BoundedHotPool.
        let bad_g16_d256 = StepPlanSpec::from_parts(
            "unsupported",
            [0, 0, 0, 8],
            [32, 2, 256],
            true,
            (128, [0; 4], 10_000.0, 1.0, 262_144),
        );
        assert!(!bounded_hot_geometry_ok(&bad_g16_d256, true, 128));
    }

    #[test]
    fn startup_gpu_reserve_uses_full_context_for_dormant_and_caps_dense_fallback() {
        let minicpm = StepPlanSpec::from_parts(
            "minicpm5_moe",
            [0, 0, 0, 40],
            [32, 2, 128],
            true,
            (128, [0; 4], 10_000.0, 1.0, 131_072),
        );
        let kv_per_cell =
            attend::kv_pair_bytes_per_cell(40, 2, 128, minicpm.resolved_kv_pair().unwrap())
                .unwrap();
        let keep_free = 256u64 << 20;
        let full_ctx = 131_072usize;
        let dense_cap = 32_768usize;

        let mut sparse_cfg = DormantExecConfig::for_test();
        sparse_cfg.mode = DormantMode::Sparse;
        sparse_cfg.compact_vram = true;
        sparse_cfg.sink_blocks = 2;
        sparse_cfg.recent_blocks = 4;
        sparse_cfg.low_watermark_blocks = 192;
        sparse_cfg.high_watermark_blocks = 256;
        sparse_cfg.park_budget_bytes = 4u64 << 30;

        let full_plan = dormant_startup_gpu_reserve_plan_with_cfg(
            &minicpm,
            &sparse_cfg,
            full_ctx,
            1,
            false,
            512,
        )
        .expect("full context plan")
        .expect("256-block hot pool < 131K/128 stays bounded");
        let capped_plan = dormant_startup_gpu_reserve_plan_with_cfg(
            &minicpm,
            &sparse_cfg,
            dense_cap,
            1,
            false,
            512,
        )
        .expect("32K plan");
        assert!(
            capped_plan.is_none(),
            "32K (256 blocks) <= hot_pool_blocks would drop out of bounded dormant"
        );

        let sparse_reserve = dormant_startup_gpu_reserve_bytes_with_cfg(
            &minicpm,
            &sparse_cfg,
            keep_free,
            kv_per_cell,
            full_ctx,
            dense_cap,
            1,
            false,
            512,
        )
        .expect("sparse full-context reserve");
        assert_eq!(sparse_reserve, keep_free + full_plan.gpu_total_bytes);

        let mut dense_cfg = sparse_cfg;
        dense_cfg.compact_vram = false;
        let dense_reserve = dormant_startup_gpu_reserve_bytes_with_cfg(
            &minicpm,
            &dense_cfg,
            keep_free,
            kv_per_cell,
            full_ctx,
            dense_cap,
            1,
            false,
            512,
        )
        .expect("dense capped fallback");
        let expected_dense = crate::family::step::expert_placement::kv_device_reserve(
            "minicpm5_moe",
            keep_free,
            kv_per_cell,
            dense_cap as u64,
        )
        .expect("dense fallback bytes");
        assert_eq!(dense_reserve, expected_dense);
    }

    #[test]
    fn dormant_startup_reserve_rejects_packed_kv_pairs_and_keeps_dense_fallback() {
        use crate::family::kv_format::KvPlanePair;

        let base = StepPlanSpec::from_parts(
            "minicpm5_moe",
            [0, 0, 0, 40],
            [32, 2, 128],
            true,
            (128, [0; 4], 10_000.0, 1.0, 131_072),
        );
        let mut sparse_cfg = DormantExecConfig::for_test();
        sparse_cfg.mode = DormantMode::Sparse;
        sparse_cfg.compact_vram = true;
        sparse_cfg.sink_blocks = 2;
        sparse_cfg.recent_blocks = 4;
        sparse_cfg.low_watermark_blocks = 192;
        sparse_cfg.high_watermark_blocks = 256;
        sparse_cfg.park_budget_bytes = 4u64 << 30;
        let keep_free = 256u64 << 20;
        let full_ctx = 131_072usize;
        let dense_cap = 32_768usize;

        let int8_spec = base.clone().with_kv_pair(KvPlanePair::INT8_G32);
        assert!(int8_spec.is_int8_g32_kv().expect("int8 check"));
        assert!(int8_spec.q8_kv().expect("int8 q8_kv"));
        assert!(
            dormant_startup_gpu_reserve_plan_with_cfg(
                &int8_spec,
                &sparse_cfg,
                full_ctx,
                1,
                false,
                512,
            )
            .expect("int8 reserve plan")
            .is_some()
        );

        for pair in [
            KvPlanePair::INT4_SYM_G32,
            KvPlanePair::K8V4_SYM_G32,
            KvPlanePair::INT6_SYM_G32,
            KvPlanePair::INT5_SYM_G32,
        ] {
            let spec = base.clone().with_kv_pair(pair);
            assert!(
                spec.q8_kv().expect("packed q8_kv"),
                "row scratch keeps quantized flag for {pair:?}"
            );
            assert!(
                !spec.is_int8_g32_kv().expect("packed int8 check"),
                "packed pair {pair:?} must not qualify for Int8G32 dormant recall"
            );
            assert!(
                dormant_startup_gpu_reserve_plan_with_cfg(
                    &spec,
                    &sparse_cfg,
                    full_ctx,
                    1,
                    false,
                    512,
                )
                .expect("packed reserve plan")
                .is_none()
            );
            let kv_per_cell = attend::kv_pair_bytes_per_cell(40, 2, 128, pair).unwrap();
            let reserve = dormant_startup_gpu_reserve_bytes_with_cfg(
                &spec,
                &sparse_cfg,
                keep_free,
                kv_per_cell,
                full_ctx,
                dense_cap,
                1,
                false,
                512,
            )
            .expect("packed reserve bytes");
            let expected = crate::family::step::expert_placement::kv_device_reserve(
                "minicpm5_moe",
                keep_free,
                kv_per_cell,
                dense_cap as u64,
            )
            .expect("packed dense fallback");
            assert_eq!(reserve, expected, "dense fallback for {pair:?}");
        }

        let f16_spec = base.clone().with_kv_pair(KvPlanePair::F16);
        assert!(!f16_spec.q8_kv().expect("f16 q8_kv"));
        assert!(!f16_spec.is_int8_g32_kv().expect("f16 int8 check"));
        assert!(
            dormant_startup_gpu_reserve_plan_with_cfg(
                &f16_spec,
                &sparse_cfg,
                full_ctx,
                1,
                false,
                512,
            )
            .expect("f16 reserve plan")
            .is_none()
        );

        let indexer = QsaIndexerSpec::new(4, 128).expect("indexer geometry");
        let indexed_int8 = int8_spec.with_indexer(indexer);
        assert!(!indexed_int8.is_int8_g32_kv().expect("indexed int8 check"));
    }

    #[cfg(feature = "native-cuda")]
    #[test]
    fn step_dormant_executor_sparse_g16_d128_and_ungated_rotary_row_parity() {
        use crate::family::project::cuda::CudaWeights;

        if !crate::kernels::cuda::device_present(
            "dormant_exec::step_dormant_executor_sparse_g16_d128_and_ungated_rotary_row_parity",
        ) {
            return;
        }
        const HQ: usize = 32;
        const HKV: usize = 2;
        const HD: usize = 128;
        const CAP: usize = 512;
        let ctx = CudaContext::new().expect("cuda ctx");
        let stream = ctx.stream().expect("cuda stream");
        let empty_weights = CudaWeights::from_weights(Vec::new()).expect("empty weights");
        let dummy = ctx.allocate(4096).expect("dummy scratch");
        let io: StepIo<'_, Cuda> = StepIo {
            family: "minicpm5_moe",
            ctx: &ctx,
            stream: &stream,
            weights: &empty_weights,
            derived: None,
            product_q8: &dummy,
            fixup: &dummy,
            exact: false,
        };
        let dims = Dims {
            heads: HQ,
            kv_heads: HKV,
            head_dim: HD,
            scale: (HD as f32).sqrt().recip(),
            eps: 1e-6,
            rot_dims: 0,
            freq_base: 10_000.0,
            row_splits: 1,
        };
        let ns = CausalChunkNamespace::from_spec(&CausalNamespaceSpec {
            model_digest: [0x11; 32],
            tokenizer_digest: [0x22; 32],
            adapter_digest: [0x33; 32],
            rope_and_layout_digest: [0x44; 32],
            tenant_scope: [0; 32],
        });

        let to_bytes =
            |xs: &[f32]| -> Vec<u8> { xs.iter().flat_map(|v| v.to_le_bytes()).collect() };
        let read_f32 = |buf: &DeviceBuffer, len: usize| -> Vec<f32> {
            let mut raw = vec![0u8; len * 4];
            buf.read_at(&stream, 0, &mut raw).expect("read f32");
            raw.as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect()
        };

        let make_proj_rows = |start_pos: usize, count: usize, has_gate: bool| -> Vec<f32> {
            let q_cols = if has_gate { 2 * HQ * HD } else { HQ * HD };
            let ld = q_cols + 2 * HKV * HD;
            let mut proj = vec![0.0f32; count * ld];
            for t in 0..count {
                let pos = start_pos + t;
                let base = t * ld;
                for h in 0..HQ {
                    let h_stride = if has_gate { 2 * HD } else { HD };
                    let q_off = base + h * h_stride;
                    for d in 0..HD {
                        let sign = if (d % 2) == 0 { 1.0 } else { -1.0 };
                        proj[q_off + d] = sign * (0.25 + 0.01 * ((h % 8) as f32));
                    }
                    // Gate=0.0 => sigmoid(0.0) = 0.5 exactly against ungated has_gate=false.
                }
                let is_needle = pos == 23 || pos == 57 || pos == 96 || pos == 256;
                for kvh in 0..HKV {
                    let k_off = base + q_cols + kvh * HD;
                    let v_off = base + q_cols + HKV * HD + kvh * HD;
                    for d in 0..HD {
                        let base_sign = if (d % 2) == 0 { 1.0 } else { -1.0 };
                        proj[k_off + d] = if is_needle {
                            base_sign * 2.0
                        } else {
                            -base_sign * 2.0
                        };
                        proj[v_off + d] = ((kvh + 1) as f32) * 0.2 * ((d % 7 + 1) as f32)
                            + if pos == 23 {
                                0.5
                            } else if pos == 57 {
                                -0.35
                            } else {
                                0.05 * ((pos % 5) as f32)
                            };
                    }
                }
            }
            proj
        };

        let make_sparse_cfg =
            |top_k: usize, min_top_k: usize, max_top_k: usize| DormantExecConfig {
                mode: DormantMode::Sparse,
                sink: 4,
                recent: 16,
                top_k,
                min_top_k,
                max_top_k,
                adaptive_every: 1,
                compact_vram: false,
                ..DormantExecConfig::for_test()
            };

        let run_case = |prefill_rows: usize,
                        top_k: usize,
                        min_top_k: usize,
                        max_top_k: usize,
                        part_splits: usize,
                        has_gate: bool|
         -> Vec<f32> {
            let cfg = make_sparse_cfg(top_k, min_top_k, max_top_k);
            let exec = StepDormantExecutor::new_with_peer_pool(
                &ctx, 1, HQ, HKV, HD, CAP, 0, cfg, ns, None,
            )
            .expect("sparse G=16 D=128 executor");
            let pb = plane_bytes(CAP, HKV, HD, true);
            let k_plane = ctx.allocate(pb).expect("k_plane");
            let v_plane = ctx.allocate(pb).expect("v_plane");
            k_plane.zero_at(&stream, 0, pb).expect("zero k_plane");
            v_plane.zero_at(&stream, 0, pb).expect("zero v_plane");

            let max_chunk = 16usize;
            let k_rows = ctx.allocate(max_chunk * HKV * HD * 4).expect("k_rows");
            let v_rows = ctx.allocate(max_chunk * HKV * HD * 4).expect("v_rows");
            let query = ctx.allocate(max_chunk * HQ * HD * 4).expect("query");
            let attended = ctx.allocate(max_chunk * HQ * HD * 4).expect("attended");
            let part_bytes = sparse_decode_part_bytes(HQ, HD, part_splits)
                .expect("part_bytes")
                .max(attn_q8_part_bytes_for(max_chunk, HQ, HD, PAGED_SPLITS).expect("dense part"));
            let part = ctx.allocate(part_bytes).expect("part");
            let decode_part = ctx
                .allocate(sparse_decode_part_bytes(HQ, HD, part_splits).expect("decode_part_bytes"))
                .expect("decode_part");
            let pos_buf = ctx.allocate(4).expect("pos");
            let kv_len_buf = ctx.allocate(4).expect("kv_len");
            let status_buf = ctx.upload(&0i32.to_le_bytes()).expect("status");

            let ld = (if has_gate { 2 * HQ } else { HQ } + 2 * HKV) * HD;
            let cache = Cache {
                slot: 0,
                k: &k_plane,
                v: &v_plane,
                rows: CAP,
                window: None,
                ring: 0,
            };
            let q8_cfg = Q8Attend {
                k_rows: &k_rows,
                v_rows: &v_rows,
                k_format: KvFormat::INT8_G32,
                v_format: KvFormat::INT8_G32,
                k_hi_offset: 0,
                scales_offset: plane_scales_offset(CAP, HKV, HD),
                k_sink_offset: 0,
                v_hi_offset: 0,
                v_scales_offset: plane_scales_offset(CAP, HKV, HD),
                v_sink_offset: 0,
                kv_transform: KvTransformMeta::NONE,
                dormant: Some((&exec, 0)),
                cow: None,
            };

            let mut p = 0usize;
            while p < prefill_rows {
                let n = (prefill_rows - p).min(max_chunk);
                let proj_host = make_proj_rows(p, n, has_gate);
                let proj = ctx.upload(&to_bytes(&proj_host)).expect("proj chunk");
                pos_buf
                    .write_at_enqueue(&stream, 0, &(p as i32).to_le_bytes())
                    .expect("pos write");
                kv_len_buf
                    .write_at_enqueue(&stream, 0, &((p + n) as i32).to_le_bytes())
                    .expect("kv_len write");
                exec.rotary_row(
                    &io,
                    dims,
                    cache,
                    q8_cfg,
                    ld,
                    n,
                    p,
                    has_gate,
                    proj.range(0, n * ld * 4).expect("proj range"),
                    None,
                    None,
                    query.range(0, n * HQ * HD * 4).expect("q range"),
                    &part,
                    attended.range(0, n * HQ * HD * 4).expect("out range"),
                    pos_buf.range(0, 4).expect("pos range"),
                    kv_len_buf.range(0, 4).expect("kv_len range"),
                    status_buf.range(0, 4).expect("status range"),
                )
                .expect("prefill rotary_row");
                p += n;
            }
            exec.note_prefill_chunk(0, prefill_rows)
                .expect("note_prefill_chunk");

            // Decode one step past `sink + recent + top_k` -> enters `launch_sparse_decode`.
            let decode_pos = prefill_rows;
            let proj_dec = ctx
                .upload(&to_bytes(&make_proj_rows(decode_pos, 1, has_gate)))
                .expect("proj decode");
            pos_buf
                .write_at_enqueue(&stream, 0, &(decode_pos as i32).to_le_bytes())
                .expect("pos decode");
            kv_len_buf
                .write_at_enqueue(&stream, 0, &((decode_pos + 1) as i32).to_le_bytes())
                .expect("kv_len decode");
            exec.rotary_row(
                &io,
                dims,
                cache,
                q8_cfg,
                ld,
                1,
                decode_pos,
                has_gate,
                proj_dec.range(0, ld * 4).expect("proj dec range"),
                None,
                None,
                query.range(0, HQ * HD * 4).expect("q dec range"),
                &decode_part,
                attended.range(0, HQ * HD * 4).expect("out dec range"),
                pos_buf.range(0, 4).expect("pos dec range"),
                kv_len_buf.range(0, 4).expect("kv_len dec range"),
                status_buf.range(0, 4).expect("status dec range"),
            )
            .expect("sparse decode rotary_row");
            stream.synchronize().expect("sync");
            let status_bytes = read_f32(&status_buf, 1);
            assert_eq!(
                status_bytes[0].to_bits(),
                0,
                "device status must remain zero"
            );
            read_f32(&attended, HQ * HD)
        };

        // 1. Non-split `sparse_decode_k<16>` (visible_keys=97 > 4+16+32=52) with `has_gate=false`
        // vs `has_gate=true` (`gate=0.0 => 0.5x`), plus independent f64 attention oracle.
        let out_nogate = run_case(96, 32, 16, 64, 1, false);
        let out_gated = run_case(96, 32, 16, 64, 1, true);
        assert!(out_nogate.iter().all(|v| v.is_finite()));
        assert!(out_nogate.iter().any(|v| v.abs() > 1e-2));
        for (i, (&u, &g)) in out_nogate.iter().zip(out_gated.iter()).enumerate() {
            let diff = (g - 0.5 * u).abs();
            assert!(
                diff <= 1e-3,
                "gated vs 0.5 * ungated mismatch at {i}: ungated={u}, gated={g}, diff={diff}"
            );
        }

        let decode_row = make_proj_rows(96, 1, false);
        let all_rows = make_proj_rows(0, 97, false);
        let ld_nogate = (HQ + 2 * HKV) * HD;
        for h in 0..HQ {
            let kvh = h / (HQ / HKV);
            let q = &decode_row[h * HD..(h + 1) * HD];
            let mut logits = Vec::with_capacity(97);
            let mut max_l = f64::NEG_INFINITY;
            for pos in 0..97 {
                let k = &all_rows[pos * ld_nogate + HQ * HD + kvh * HD
                    ..pos * ld_nogate + HQ * HD + (kvh + 1) * HD];
                let dot: f64 = q
                    .iter()
                    .zip(k)
                    .map(|(&a, &b)| f64::from(a) * f64::from(b))
                    .sum();
                let s = dot * f64::from(dims.scale);
                max_l = max_l.max(s);
                logits.push(s);
            }
            let exps: Vec<f64> = logits.iter().map(|&s| (s - max_l).exp()).collect();
            let denom: f64 = exps.iter().sum();
            for d in 0..HD {
                let mut acc = 0.0f64;
                for (pos, &w) in exps.iter().enumerate() {
                    let v = all_rows[pos * ld_nogate + HQ * HD + HKV * HD + kvh * HD + d];
                    acc += (w / denom) * f64::from(v);
                }
                let got = f64::from(out_nogate[h * HD + d]);
                assert!(
                    (got - acc).abs() <= 2e-2,
                    "sparse G=16 D=128 ungated oracle mismatch head={h} d={d}: got={got}, ref={acc}"
                );
            }
        }

        // 2. Split-K `sparse_decode_part_k<16>` (`selected = 4 + 16 + 192 = 212 => 4 tiles => splits=2`)
        // vs single-split (`part_splits = 1`) on identical G=16 D=128 has_gate=false state.
        let out_split1 = run_case(256, 192, 128, 256, 1, false);
        let out_split2 = run_case(256, 192, 128, 256, 4, false);
        for (i, (&s1, &s2)) in out_split1.iter().zip(out_split2.iter()).enumerate() {
            let diff = (s1 - s2).abs();
            assert!(
                diff <= 1e-4,
                "split-K vs single-block G=16 D=128 mismatch at {i}: split1={s1}, split2={s2}, diff={diff}"
            );
        }
    }

    #[test]
    fn normalize_block_sums_handles_finite_positive_and_zero_head_overlap_fallback() {
        // 2 KV heads, stride 4 blocks, 3 active blocks (192 visible, bt=64, sink=32, recent=32).
        // Candidate interval is [32, 160), len=128: overlaps b0:[32,64)=32, b1:[64,128)=64, b2:[128,160)=32.
        let bt = 64;
        let stride = 4;
        let num_blocks = 3;
        let hkv = 2;
        let mut raw = vec![0u8; hkv * stride * 4];
        let write_f32 = |buf: &mut [u8], kvh: usize, b: usize, v: f32| {
            let off = (kvh * stride + b) * 4;
            buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
        };
        // Head 0 has finite positive weights 1.0, 3.0, 0.0 + non-finite ignored in pad; sums to 4.0.
        write_f32(&mut raw, 0, 0, 1.0);
        write_f32(&mut raw, 0, 1, 3.0);
        write_f32(&mut raw, 0, 2, -2.0);
        write_f32(&mut raw, 0, 3, f32::NAN);
        // Head 1 has all zeros -> falls back to [sink, cand_end) overlap [32/128, 64/128, 32/128].
        let mass = normalize_block_sums_to_mass(&raw, hkv, stride, num_blocks, bt, 32, 192, 32);
        assert_eq!(mass.len(), 3);
        let want = [
            0.5 * (1.0 / 4.0 + 32.0 / 128.0),
            0.5 * (3.0 / 4.0 + 64.0 / 128.0),
            0.5 * (0.0 + 32.0 / 128.0),
        ];
        for (b, (&g, &w)) in mass.iter().zip(want.iter()).enumerate() {
            assert!((g - w).abs() < 1e-6, "block {b}: got={g} want={w}");
        }
    }

    #[test]
    fn bounded_prefill_waves_cross_geometry_and_over_64_splits_parity() {
        use crate::family::project::cuda::CudaWeights;

        if !crate::kernels::cuda::device_present(
            "dormant_exec::bounded_prefill_waves_cross_geometry_and_over_64_splits_parity",
        ) {
            return;
        }
        let ctx = CudaContext::new().expect("cuda ctx");
        let stream = ctx.stream().expect("cuda stream");
        let empty_weights = CudaWeights::from_weights(Vec::new()).expect("empty weights");
        let dummy = ctx.allocate(4096).expect("dummy scratch");
        let io: StepIo<'_, Cuda> = StepIo {
            family: "cross_family_bounded_test",
            ctx: &ctx,
            stream: &stream,
            weights: &empty_weights,
            derived: None,
            product_q8: &dummy,
            fixup: &dummy,
            exact: false,
        };
        let ns = CausalChunkNamespace::from_spec(&CausalNamespaceSpec {
            model_digest: [0x21; 32],
            tokenizer_digest: [0x22; 32],
            adapter_digest: [0x23; 32],
            rope_and_layout_digest: [0x24; 32],
            tenant_scope: [0; 32],
        });
        let to_bytes =
            |xs: &[f32]| -> Vec<u8> { xs.iter().flat_map(|v| v.to_le_bytes()).collect() };
        let read_f32 = |buf: &DeviceBuffer, len: usize| -> Vec<f32> {
            let mut raw = vec![0u8; len * 4];
            buf.read_at(&stream, 0, &mut raw).expect("read f32");
            raw.as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect()
        };

        let bt = 64usize;
        let hot_blocks = 8usize;
        let hot_rows = hot_blocks * bt;
        let make_proj =
            |hq: usize, hkv: usize, hd: usize, has_gate: bool, p0: usize, count: usize| {
                let q_cols = if has_gate { 2 * hq * hd } else { hq * hd };
                let ld = q_cols + 2 * hkv * hd;
                let mut proj = vec![0.0f32; count * ld];
                for t in 0..count {
                    let pos = p0 + t;
                    let base = t * ld;
                    for h in 0..hq {
                        let h_stride = if has_gate { 2 * hd } else { hd };
                        let q_off = base + h * h_stride;
                        for d in 0..hd {
                            let s = if (d + pos + h).is_multiple_of(3) {
                                1.0
                            } else {
                                -1.0
                            };
                            proj[q_off + d] = s * (0.18 + 0.01 * ((d % 7) as f32));
                        }
                        if has_gate {
                            for d in 0..hd {
                                proj[q_off + hd + d] = 0.25 * (((pos + d) % 5) as f32 - 2.0);
                            }
                        }
                    }
                    for kvh in 0..hkv {
                        let k_off = base + q_cols + kvh * hd;
                        let v_off = base + q_cols + hkv * hd + kvh * hd;
                        for d in 0..hd {
                            let angle = ((pos * 7 + kvh * 13 + d * 3) % 29) as f32 * 0.11;
                            proj[k_off + d] = 0.8 * angle.cos();
                            proj[v_off + d] =
                                0.6 * angle.sin() + if pos == 91 { 0.35 } else { 0.0 };
                        }
                    }
                }
                proj
            };

        let verify_case = |hq: usize,
                           hkv: usize,
                           hd: usize,
                           has_gate: bool,
                           total_tokens: usize| {
            let cap = total_tokens.div_ceil(bt) * bt;
            let dims = Dims {
                heads: hq,
                kv_heads: hkv,
                head_dim: hd,
                scale: (hd as f32).sqrt().recip(),
                eps: 1e-6,
                rot_dims: 0,
                freq_base: 10_000.0,
                row_splits: 1,
            };
            let cfg_bounded = DormantExecConfig {
                mode: DormantMode::Exact,
                block_tokens: bt,
                sink_blocks: 1,
                recent_blocks: 1,
                low_watermark_blocks: 4,
                high_watermark_blocks: 6,
                compact_vram: true,
                park_budget_bytes: 64 * 1024 * 1024,
                ..DormantExecConfig::for_test()
            };
            let cfg_dense = DormantExecConfig {
                compact_vram: false,
                ..cfg_bounded.clone()
            };
            let dp = DormantPhysicalPlan {
                logical_rows: cap,
                logical_blocks: cap.div_ceil(bt),
                logical_kv_bytes: 0,
                backing: DormantGpuBackingMode::BoundedHotPool {
                    hot_pool_blocks: hot_blocks,
                    hot_pool_rows: hot_rows,
                    page_cells: bt,
                    wave_q_batch: 1,
                },
                gpu_kv_bytes: 0,
                gpu_recall_working_set_bytes: 0,
                gpu_simultaneous_bytes: 0,
                gpu_sparse_bytes: 0,
                gpu_total_bytes: 0,
                host_pinned_staging_bytes: 0,
                host_park_commitment_bytes: 0,
                required_cold_bytes: 0,
                effective_ram_cold_bytes: 0,
                nvme_required_bytes: 0,
                nvme_usable_bytes: 0,
                device_kv_budget_bytes: None,
                sessions: 1,
            };
            let exec_b = StepDormantExecutor::new_with_peer_pool_and_plan(
                &ctx,
                1,
                hq,
                hkv,
                hd,
                cap,
                0,
                cfg_bounded,
                ns,
                None,
                Some(dp),
            )
            .expect("bounded exec");
            let exec_d = StepDormantExecutor::new_with_peer_pool(
                &ctx, 1, hq, hkv, hd, cap, 0, cfg_dense, ns, None,
            )
            .expect("dense exec");
            let atoms: Vec<SequenceAtom> = (0..total_tokens as u32)
                .map(|t| SequenceAtom::TokenId(5000 + t))
                .collect();
            exec_b.write_chain_atoms(0, &atoms).expect("atoms");

            let pb_b = plane_bytes(hot_rows, hkv, hd, true);
            let k_b = ctx.allocate(pb_b).expect("kb");
            let v_b = ctx.allocate(pb_b).expect("vb");
            k_b.zero_at(&stream, 0, pb_b).expect("zkb");
            v_b.zero_at(&stream, 0, pb_b).expect("zvb");

            let pb_d = plane_bytes(cap, hkv, hd, true);
            let k_d = ctx.allocate(pb_d).expect("kd");
            let v_d = ctx.allocate(pb_d).expect("vd");
            k_d.zero_at(&stream, 0, pb_d).expect("zkd");
            v_d.zero_at(&stream, 0, pb_d).expect("zvd");

            let max_chunk = 256usize;
            let ld = (if has_gate { 2 * hq } else { hq } + 2 * hkv) * hd;
            let k_rows = ctx.allocate(max_chunk * hkv * hd * 4).expect("k_rows");
            let v_rows = ctx.allocate(max_chunk * hkv * hd * 4).expect("v_rows");
            let query = ctx.allocate(max_chunk * hq * hd * 4).expect("query");
            let out_b = ctx.allocate(max_chunk * hq * hd * 4).expect("out_b");
            let out_d = ctx.allocate(max_chunk * hq * hd * 4).expect("out_d");
            let part_bytes = attn_q8_part_bytes_for(max_chunk, hq, hd, PAGED_SPLITS)
                .expect("q8 part")
                .max(CPF_ATTN_PART_CAP);
            let part = ctx.allocate(part_bytes).expect("part");

            let cache_b = Cache {
                slot: 0,
                k: &k_b,
                v: &v_b,
                rows: hot_rows,
                window: None,
                ring: 0,
            };
            let cache_d = Cache {
                slot: 0,
                k: &k_d,
                v: &v_d,
                rows: cap,
                window: None,
                ring: 0,
            };
            let q8_b = Q8Attend {
                k_rows: &k_rows,
                v_rows: &v_rows,
                k_format: KvFormat::INT8_G32,
                v_format: KvFormat::INT8_G32,
                k_hi_offset: 0,
                scales_offset: plane_scales_offset(hot_rows, hkv, hd),
                k_sink_offset: 0,
                v_hi_offset: 0,
                v_scales_offset: plane_scales_offset(hot_rows, hkv, hd),
                v_sink_offset: 0,
                kv_transform: KvTransformMeta::NONE,
                dormant: Some((&exec_b, 0)),
                cow: None,
            };
            let q8_d = Q8Attend {
                k_rows: &k_rows,
                v_rows: &v_rows,
                k_format: KvFormat::INT8_G32,
                v_format: KvFormat::INT8_G32,
                k_hi_offset: 0,
                scales_offset: plane_scales_offset(cap, hkv, hd),
                k_sink_offset: 0,
                v_hi_offset: 0,
                v_scales_offset: plane_scales_offset(cap, hkv, hd),
                v_sink_offset: 0,
                kv_transform: KvTransformMeta::NONE,
                dormant: Some((&exec_d, 0)),
                cow: None,
            };

            let mut p0 = 0usize;
            let mut last_b = Vec::new();
            let mut last_d = Vec::new();
            while p0 < total_tokens {
                let n = (total_tokens - p0).min(max_chunk);
                let proj_host = make_proj(hq, hkv, hd, has_gate, p0, n);
                let proj = ctx.upload(&to_bytes(&proj_host)).expect("proj");
                exec_b
                    .rotary_chunk_bounded(
                        &io,
                        dims,
                        cache_b,
                        q8_b,
                        ld,
                        n,
                        p0,
                        has_gate,
                        proj.range(0, n * ld * 4).expect("pr"),
                        None,
                        None,
                        query.range(0, n * hq * hd * 4).expect("qr"),
                        &part,
                        out_b.range(0, n * hq * hd * 4).expect("ob"),
                        82,
                    )
                    .expect("bounded chunk");
                exec_b.note_prefill_chunk(0, n).expect("note_prefill_chunk");

                // Reference runs identically through dense Cuda::rotary_attend At::Chunk across all chunks.
                {
                    use crate::family::step::rows::Device as _;
                    Cuda::rotary_attend(
                        &io,
                        dims,
                        cache_d,
                        Some(q8_d),
                        ld,
                        n,
                        attend::At::Chunk { p0, sm_count: 82 },
                        has_gate,
                        proj.range(0, n * ld * 4).expect("prd"),
                        None,
                        None,
                        None,
                        query.range(0, n * hq * hd * 4).expect("qrd"),
                        &part,
                        out_d.range(0, n * hq * hd * 4).expect("od"),
                    )
                    .expect("dense chunk");
                }
                exec_d.note_prefill_chunk(0, n).expect("note_prefill_chunk");

                if p0 + n == total_tokens {
                    stream.synchronize().expect("sync tail");
                    last_b = read_f32(&out_b, n * hq * hd);
                    last_d = read_f32(&out_d, n * hq * hd);
                }
                p0 += n;
            }
            for (i, (&gb, &gd)) in last_b.iter().zip(last_d.iter()).enumerate() {
                assert!(gb.is_finite(), "non-finite bounded out at {i}");
                let diff = (gb - gd).abs();
                assert!(
                    diff <= 3e-3,
                    "hq={hq} hkv={hkv} hd={hd} gate={has_gate} total={total_tokens} mismatch at {i}: bounded={gb} dense={gd} diff={diff}"
                );
            }
        };

        // G=8, D=256, gated across 67 waves (4261 tokens > CPF_ATTN_MAX_SPLITS=64, partial tail 37).
        verify_case(16, 2, 256, true, 66 * bt + 37);
        // G=4, D=256, ungated (SenseNova geometry) multi-wave with partial tail.
        verify_case(8, 2, 256, false, 9 * bt + 29);
        // G=16, D=128, gated (MiniCPM5 geometry) multi-wave with partial tail.
        verify_case(32, 2, 128, true, 9 * bt + 29);
    }

    #[test]
    fn sparse_block_mass_adaptive_d2h_matches_score_oracle_and_zero_fallback() {
        use crate::family::project::cuda::CudaWeights;

        if !crate::kernels::cuda::device_present(
            "dormant_exec::sparse_block_mass_adaptive_d2h_matches_score_oracle_and_zero_fallback",
        ) {
            return;
        }
        const HQ: usize = 8;
        const HKV: usize = 2;
        const HD: usize = 256;
        const BT: usize = 64;
        const SINK: usize = 32;
        const RECENT: usize = 32;
        const CAP: usize = 512;
        let ctx = CudaContext::new().expect("cuda ctx");
        let stream = ctx.stream().expect("cuda stream");
        let empty_weights = CudaWeights::from_weights(Vec::new()).expect("empty weights");
        let dummy = ctx.allocate(4096).expect("dummy");
        let io: StepIo<'_, Cuda> = StepIo {
            family: "sensenova",
            ctx: &ctx,
            stream: &stream,
            weights: &empty_weights,
            derived: None,
            product_q8: &dummy,
            fixup: &dummy,
            exact: false,
        };
        let dims = Dims {
            heads: HQ,
            kv_heads: HKV,
            head_dim: HD,
            scale: (HD as f32).sqrt().recip(),
            eps: 1e-6,
            rot_dims: 0,
            freq_base: 10_000.0,
            row_splits: 1,
        };
        let ns = CausalChunkNamespace::from_spec(&CausalNamespaceSpec {
            model_digest: [0x51; 32],
            tokenizer_digest: [0x52; 32],
            adapter_digest: [0x53; 32],
            rope_and_layout_digest: [0x54; 32],
            tenant_scope: [0; 32],
        });
        let cfg = DormantExecConfig {
            mode: DormantMode::Sparse,
            block_tokens: BT,
            sink_blocks: 1,
            recent_blocks: 1,
            low_watermark_blocks: 4,
            high_watermark_blocks: 6,
            top_k: 64,
            min_top_k: 64,
            max_top_k: 128,
            adaptive_every: 1,
            sink: SINK,
            recent: RECENT,
            compact_vram: false,
            ..DormantExecConfig::for_test()
        };
        let exec =
            StepDormantExecutor::new_with_peer_pool(&ctx, 1, HQ, HKV, HD, CAP, 0, cfg, ns, None)
                .expect("sparse exec");
        let pb = plane_bytes(CAP, HKV, HD, true);
        let k_plane = ctx.allocate(pb).expect("k_plane");
        let v_plane = ctx.allocate(pb).expect("v_plane");
        k_plane.zero_at(&stream, 0, pb).expect("zk");
        v_plane.zero_at(&stream, 0, pb).expect("zv");

        let ld = (HQ + 2 * HKV) * HD;
        let prefill_rows = 320usize; // 5 blocks: b0 straddles sink, b1..3 full candidate, b4 straddles recent.
        let mut all_proj = vec![0.0f32; (prefill_rows + 1) * ld];
        for pos in 0..=prefill_rows {
            let base = pos * ld;
            for h in 0..HQ {
                for d in 0..HD {
                    let s = if d.is_multiple_of(2) { 1.0 } else { -1.0 };
                    all_proj[base + h * HD + d] = s * 0.35;
                }
            }
            for kvh in 0..HKV {
                let k_off = base + HQ * HD + kvh * HD;
                let v_off = base + HQ * HD + HKV * HD + kvh * HD;
                let amp = if (128..192).contains(&pos) {
                    2.5
                } else if (64..128).contains(&pos) {
                    1.2
                } else {
                    0.4
                };
                for d in 0..HD {
                    let s = if d.is_multiple_of(2) { 1.0 } else { -1.0 };
                    all_proj[k_off + d] = s * amp;
                    all_proj[v_off + d] = 0.1 * ((kvh + 1) as f32);
                }
            }
        }
        let to_bytes =
            |xs: &[f32]| -> Vec<u8> { xs.iter().flat_map(|v| v.to_le_bytes()).collect() };
        let k_rows = ctx.allocate(64 * HKV * HD * 4).expect("k_rows");
        let v_rows = ctx.allocate(64 * HKV * HD * 4).expect("v_rows");
        let query = ctx.allocate(64 * HQ * HD * 4).expect("query");
        let attended = ctx.allocate(64 * HQ * HD * 4).expect("attended");
        let part_bytes = sparse_decode_part_bytes(HQ, HD, 4)
            .expect("dec part")
            .max(CPF_ATTN_PART_CAP);
        let part = ctx.allocate(part_bytes).expect("part");
        let pos_buf = ctx.allocate(4).expect("pos");
        let kv_len_buf = ctx.allocate(4).expect("kv_len");
        let status_buf = ctx.upload(&0i32.to_le_bytes()).expect("status");

        let cache = Cache {
            slot: 0,
            k: &k_plane,
            v: &v_plane,
            rows: CAP,
            window: None,
            ring: 0,
        };
        let q8_cfg = Q8Attend {
            k_rows: &k_rows,
            v_rows: &v_rows,
            k_format: KvFormat::INT8_G32,
            v_format: KvFormat::INT8_G32,
            k_hi_offset: 0,
            scales_offset: plane_scales_offset(CAP, HKV, HD),
            k_sink_offset: 0,
            v_hi_offset: 0,
            v_scales_offset: plane_scales_offset(CAP, HKV, HD),
            v_sink_offset: 0,
            kv_transform: KvTransformMeta::NONE,
            dormant: Some((&exec, 0)),
            cow: None,
        };

        let mut p = 0;
        while p < prefill_rows {
            let n = (prefill_rows - p).min(64);
            let proj = ctx
                .upload(&to_bytes(&all_proj[p * ld..(p + n) * ld]))
                .expect("proj");
            {
                use crate::family::step::rows::Device as _;
                Cuda::rotary_attend(
                    &io,
                    dims,
                    cache,
                    Some(q8_cfg),
                    ld,
                    n,
                    attend::At::Chunk {
                        p0: p,
                        sm_count: 82,
                    },
                    false,
                    proj.range(0, n * ld * 4).expect("pr"),
                    None,
                    None,
                    None,
                    query.range(0, n * HQ * HD * 4).expect("qr"),
                    &part,
                    attended.range(0, n * HQ * HD * 4).expect("or"),
                )
                .expect("prefill");
            }
            p += n;
        }
        exec.note_prefill_chunk(0, prefill_rows)
            .expect("note_prefill_chunk");

        // Decode triggers sparse_topk + sparse_block_mass (adaptive_every = 1).
        let proj_dec = ctx
            .upload(&to_bytes(
                &all_proj[prefill_rows * ld..(prefill_rows + 1) * ld],
            ))
            .expect("proj_dec");
        pos_buf
            .write_at_enqueue(&stream, 0, &(prefill_rows as i32).to_le_bytes())
            .expect("pdec");
        kv_len_buf
            .write_at_enqueue(&stream, 0, &((prefill_rows + 1) as i32).to_le_bytes())
            .expect("kdec");
        exec.rotary_row(
            &io,
            dims,
            cache,
            q8_cfg,
            ld,
            1,
            prefill_rows,
            false,
            proj_dec.range(0, ld * 4).expect("pdr"),
            None,
            None,
            query.range(0, HQ * HD * 4).expect("qdr"),
            &part,
            attended.range(0, HQ * HD * 4).expect("odr"),
            pos_buf.range(0, 4).expect("posd"),
            kv_len_buf.range(0, 4).expect("kvd"),
            status_buf.range(0, 4).expect("std"),
        )
        .expect("decode");
        stream.synchronize().expect("sync");

        let sparse = exec.sparse.as_ref().expect("sparse");
        let num_blocks = (prefill_rows + 1).div_ceil(BT);
        let stride_blocks = sparse.blocks();
        let cand_end = prefill_rows + 1 - RECENT;
        let cand_len = cand_end - SINK;
        let mut cand_scores = vec![0u8; HKV * cand_len * 4];
        for kvh in 0..HKV {
            let dst_off = kvh * cand_len * 4;
            let src_off = (kvh * CAP + SINK) * 4;
            sparse
                .scores_buffer()
                .expect("scores buffer")
                .read_at(
                    &stream,
                    src_off,
                    &mut cand_scores[dst_off..dst_off + cand_len * 4],
                )
                .expect("read cand scores");
        }
        let mut raw_sums = vec![0u8; ((HKV - 1) * stride_blocks + num_blocks) * 4];
        sparse
            .block_sums_buffer()
            .expect("block_sums")
            .read_at(&stream, 0, &mut raw_sums)
            .expect("read block_sums");
        let got_mass = normalize_block_sums_to_mass(
            &raw_sums,
            HKV,
            stride_blocks,
            num_blocks,
            BT,
            SINK,
            prefill_rows + 1,
            RECENT,
        );

        let mut oracle_f64 = vec![0.0_f64; num_blocks];
        for kvh in 0..HKV {
            let mut head_sum = 0.0_f64;
            let mut b_sums = vec![0.0_f64; num_blocks];
            for (idx, t) in (SINK..cand_end).enumerate() {
                let off = (kvh * cand_len + idx) * 4;
                let s = f32::from_le_bytes(cand_scores[off..off + 4].try_into().unwrap());
                if s.is_finite() && s > 0.0 {
                    head_sum += f64::from(s);
                    b_sums[t / BT] += f64::from(s);
                }
            }
            assert!(head_sum > 0.0);
            for b in 0..num_blocks {
                oracle_f64[b] += b_sums[b] / (head_sum * (HKV as f64));
            }
        }
        for (b, (&g, &w)) in got_mass.iter().zip(oracle_f64.iter()).enumerate() {
            assert!(
                (f64::from(g) - w).abs() <= 1e-5,
                "block {b} D2H mass mismatch: got={g} oracle={w}"
            );
        }
        assert!(
            got_mass[2] > got_mass[1],
            "expected spiked block 2 mass {} > block 1 mass {}",
            got_mass[2],
            got_mass[1]
        );
    }

    #[test]
    fn flint_swa_and_sinks_dormant_refusal_and_global_slot_accounting() {
        use crate::family::step::layout::SlidingWindow;

        // 49-layer Flint topology: 14 global visits + 35 SWA (513, slack=16).
        let mut sliding = Vec::with_capacity(49);
        for i in 0..49 {
            if i % 7 == 6 || i % 7 == 3 {
                sliding.push(None);
            } else {
                sliding.push(Some(SlidingWindow::new(513, 16, 529).expect("sw")));
            }
        }
        let flint_spec = StepPlanSpec::from_parts(
            "flint",
            [0, 0, 0, 49],
            [32, 4, 128],
            false,
            (128, [0; 4], 10_000.0, 1.0, 262_144),
        )
        .with_sliding_per_slot(sliding)
        .expect("sliding_per_slot")
        .with_has_sinks(true);

        assert_eq!(flint_spec.attend_slots, 49);
        assert_eq!(flint_spec.global_attend_slots(), 14);
        assert!(flint_spec.has_sliding_windows());
        assert!(flint_spec.has_sinks);
        assert!(matches!(
            flint_spec.check_dormant_topology_support(),
            Err(EngError::BadRequest(_))
        ));

        let mut cfg = test_dormant_config(None);
        cfg.compact_vram = true;
        cfg.park_budget_bytes = 512u64 << 20;
        let inputs = DormantPhysicalInputs {
            host_avail_bytes: Some(16u64 << 30),
            nvme_fs_free_bytes: Some(64u64 << 30),
            prefill_chunk_rows: 1024,
            device_kv_budget_bytes: None,
        };

        // Topologies with SWA rings or learned sinks fail closed with BadRequest in dormant
        // planners rather than mispricing 49 slots into a post-load MemoryPlan failure.
        assert!(matches!(
            plan_dormant_physical_backing(&flint_spec, &cfg, true, 16_384, 1, inputs),
            Err(EngError::BadRequest(_))
        ));
        assert!(matches!(
            plan_step_rows_for_free_with_dormant(
                &flint_spec,
                true,
                15_232,
                0,
                4u64 << 30,
                512u64 << 20,
                262_144,
                Some(16_384),
                512,
                1,
                false,
                false,
                crate::family::pooled_sessions::DynamicRecurrentReserveConfig::default(),
                false,
                Some(&cfg),
                inputs,
            ),
            Err(EngError::BadRequest(_))
        ));

        // Linear-only global slots without sinks admit cleanly at exact 14-layer KV bytes:
        // 14 * 2 * 4 * 16384 * (128 + 8) = 249,561,088 B = 238 MiB (`math-ledger` verified).
        let uniform_global = StepPlanSpec::from_parts(
            "flint_global",
            [0, 0, 0, 14],
            [32, 4, 128],
            false,
            (128, [0; 4], 10_000.0, 1.0, 262_144),
        );
        assert_eq!(uniform_global.global_attend_slots(), 14);
        assert!(!uniform_global.has_sliding_windows());
        assert!(!uniform_global.has_sinks);
        uniform_global
            .check_dormant_topology_support()
            .expect("linear global without sinks supported");
        let global_dp =
            plan_dormant_physical_backing(&uniform_global, &cfg, true, 16_384, 1, inputs)
                .expect("14 global slots dense/bounded plan");
        assert_eq!(global_dp.logical_kv_bytes, 238u64 << 20);
        // Explicitly all-None sliding_per_slot preserves all 14 global slots without triggering SWA.
        let explicit_none = uniform_global
            .clone()
            .with_sliding_per_slot(vec![None; 14])
            .expect("all None sliding");
        assert_eq!(explicit_none.global_attend_slots(), 14);
        assert!(!explicit_none.has_sliding_windows());

        // Sinks-only (even without sliding windows) also refuses cleanly up front.
        let sinks_only = uniform_global.with_has_sinks(true);
        assert!(matches!(
            sinks_only.check_dormant_topology_support(),
            Err(EngError::BadRequest(_))
        ));
        assert!(!bounded_hot_geometry_ok(&sinks_only, true, 128));
    }

    #[test]
    fn bounded_hot_exact_host_attn_parity_and_hybrid_nvme() {
        use crate::family::project::cuda::CudaWeights;

        if !crate::kernels::cuda::device_present(
            "dormant_exec::bounded_hot_exact_host_attn_parity_and_hybrid_nvme",
        ) {
            return;
        }
        let ctx = CudaContext::new().expect("cuda ctx");
        let stream = ctx.stream().expect("cuda stream");
        let empty_weights = CudaWeights::from_weights(Vec::new()).expect("empty weights");
        let dummy = ctx.allocate(4096).expect("dummy");
        let io: StepIo<'_, Cuda> = StepIo {
            family: "qwen",
            ctx: &ctx,
            stream: &stream,
            weights: &empty_weights,
            derived: None,
            product_q8: &dummy,
            fixup: &dummy,
            exact: false,
        };
        let to_bytes =
            |xs: &[f32]| -> Vec<u8> { xs.iter().flat_map(|v| v.to_le_bytes()).collect() };
        let read_f32 = |buf: &DeviceBuffer, count: usize| -> Vec<f32> {
            let mut raw = vec![0u8; count * 4];
            buf.read_at(&stream, 0, &mut raw).expect("read_at");
            raw.as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect()
        };
        let make_proj =
            |hq: usize, hkv: usize, hd: usize, has_gate: bool, p0: usize, count: usize| {
                let q_cols = if has_gate { 2 * hq * hd } else { hq * hd };
                let ld = q_cols + 2 * hkv * hd;
                let mut proj = vec![0.0f32; count * ld];
                for t in 0..count {
                    let pos = p0 + t;
                    let base = t * ld;
                    for h in 0..hq {
                        let h_stride = if has_gate { 2 * hd } else { hd };
                        let q_off = base + h * h_stride;
                        for d in 0..hd {
                            let s = if (d + pos + h).is_multiple_of(3) {
                                1.0
                            } else {
                                -1.0
                            };
                            proj[q_off + d] = s * (0.16 + 0.01 * ((d % 7) as f32));
                        }
                        if has_gate {
                            for d in 0..hd {
                                proj[q_off + hd + d] = 0.20 * (((pos + d) % 5) as f32 - 2.0);
                            }
                        }
                    }
                    for kvh in 0..hkv {
                        let k_off = base + q_cols + kvh * hd;
                        let v_off = base + q_cols + hkv * hd + kvh * hd;
                        for d in 0..hd {
                            let angle = ((pos * 7 + kvh * 13 + d * 3) % 29) as f32 * 0.11;
                            proj[k_off + d] = 0.75 * angle.cos();
                            proj[v_off + d] =
                                0.55 * angle.sin() + if pos == 211 { 0.40 } else { 0.0 };
                        }
                    }
                }
                proj
            };

        let bt = 128usize;
        let hot_blocks = 7usize;
        let hot_rows = hot_blocks * bt;
        let prefill_tokens = 13 * bt + 37; // 14 blocks -> 10 cold, 4 hot.
        let decode_steps = 4usize;
        let cap = (prefill_tokens + decode_steps).div_ceil(bt) * bt;

        let run_arm = |hq: usize,
                       hkv: usize,
                       hd: usize,
                       has_gate: bool,
                       host_attn: bool,
                       hybrid_nvme: bool,
                       tag: u8|
         -> (Vec<Vec<f32>>, u64, u64, u64, u64, u64, u64, u64) {
            let block_bytes = bt * 2 * hkv * (hd + (hd / 32) * 2);
            let nvme_tmp = hybrid_nvme.then(|| {
                let d = tempfile::tempdir().expect("tempdir");
                #[cfg(unix)]
                {
                    use std::os::unix::fs::PermissionsExt;
                    std::fs::set_permissions(d.path(), std::fs::Permissions::from_mode(0o700))
                        .expect("chmod 0700");
                }
                d
            });
            let cfg = DormantExecConfig {
                mode: DormantMode::Exact,
                block_tokens: bt,
                sink_blocks: 1,
                recent_blocks: 1,
                low_watermark_blocks: 4,
                high_watermark_blocks: 6,
                compact_vram: true,
                host_attn,
                park_budget_bytes: if hybrid_nvme {
                    3 * block_bytes as u64
                } else {
                    64 * 1024 * 1024
                },
                nvme_dir: nvme_tmp.as_ref().map(|d| d.path().to_path_buf()),
                nvme_max_bytes: hybrid_nvme.then_some(16 << 20),
                ..DormantExecConfig::for_test()
            };
            let ns = CausalChunkNamespace::from_spec(&CausalNamespaceSpec {
                model_digest: [tag; 32],
                tokenizer_digest: [0x22; 32],
                adapter_digest: [0x33; 32],
                rope_and_layout_digest: [0x44; 32],
                tenant_scope: [0; 32],
            });
            let dp = DormantPhysicalPlan {
                logical_rows: cap,
                logical_blocks: cap.div_ceil(bt),
                logical_kv_bytes: 0,
                backing: DormantGpuBackingMode::BoundedHotPool {
                    hot_pool_blocks: hot_blocks,
                    hot_pool_rows: hot_rows,
                    page_cells: bt,
                    wave_q_batch: 1,
                },
                gpu_kv_bytes: 0,
                gpu_recall_working_set_bytes: 0,
                gpu_simultaneous_bytes: 0,
                gpu_sparse_bytes: 0,
                gpu_total_bytes: 0,
                host_pinned_staging_bytes: 0,
                host_park_commitment_bytes: 0,
                required_cold_bytes: 0,
                effective_ram_cold_bytes: 0,
                nvme_required_bytes: 0,
                nvme_usable_bytes: 0,
                device_kv_budget_bytes: None,
                sessions: 1,
            };
            let exec = StepDormantExecutor::new_with_peer_pool_and_plan(
                &ctx,
                1,
                hq,
                hkv,
                hd,
                cap,
                0,
                cfg,
                ns,
                None,
                Some(dp),
            )
            .expect("bounded exec");
            let atoms: Vec<SequenceAtom> = (0..(prefill_tokens + decode_steps) as u32)
                .map(|t| SequenceAtom::TokenId(9000 + t))
                .collect();
            exec.write_chain_atoms(0, &atoms).expect("atoms");

            let pb = plane_bytes(hot_rows, hkv, hd, true);
            let k_buf = ctx.allocate(pb).expect("k");
            let v_buf = ctx.allocate(pb).expect("v");
            k_buf.zero_at(&stream, 0, pb).expect("zk");
            v_buf.zero_at(&stream, 0, pb).expect("zv");

            let max_chunk = 256usize;
            let ld = (if has_gate { 2 * hq } else { hq } + 2 * hkv) * hd;
            let k_rows = ctx.allocate(max_chunk * hkv * hd * 4).expect("k_rows");
            let v_rows = ctx.allocate(max_chunk * hkv * hd * 4).expect("v_rows");
            let query = ctx.allocate(max_chunk * hq * hd * 4).expect("query");
            let out = ctx.allocate(max_chunk * hq * hd * 4).expect("out");
            let part_bytes = attn_q8_part_bytes_for(max_chunk, hq, hd, PAGED_SPLITS)
                .expect("q8 part")
                .max(CPF_ATTN_PART_CAP);
            let part = ctx.allocate(part_bytes).expect("part");
            let dims = Dims {
                heads: hq,
                kv_heads: hkv,
                head_dim: hd,
                scale: (hd as f32).sqrt().recip(),
                eps: 1e-6,
                rot_dims: 0,
                freq_base: 10_000.0,
                row_splits: 1,
            };
            let cache = Cache {
                slot: 0,
                k: &k_buf,
                v: &v_buf,
                rows: hot_rows,
                window: None,
                ring: 0,
            };
            let q8 = Q8Attend {
                k_rows: &k_rows,
                v_rows: &v_rows,
                k_format: KvFormat::INT8_G32,
                v_format: KvFormat::INT8_G32,
                k_hi_offset: 0,
                scales_offset: plane_scales_offset(hot_rows, hkv, hd),
                k_sink_offset: 0,
                v_hi_offset: 0,
                v_scales_offset: plane_scales_offset(hot_rows, hkv, hd),
                v_sink_offset: 0,
                kv_transform: KvTransformMeta::NONE,
                dormant: Some((&exec, 0)),
                cow: None,
            };

            let mut p0 = 0usize;
            while p0 < prefill_tokens {
                let n = (prefill_tokens - p0).min(max_chunk);
                let proj = ctx
                    .upload(&to_bytes(&make_proj(hq, hkv, hd, has_gate, p0, n)))
                    .expect("prefill proj");
                exec.rotary_chunk_bounded(
                    &io,
                    dims,
                    cache,
                    q8,
                    ld,
                    n,
                    p0,
                    has_gate,
                    proj.range(0, n * ld * 4).expect("pr"),
                    None,
                    None,
                    query.range(0, n * hq * hd * 4).expect("qr"),
                    &part,
                    out.range(0, n * hq * hd * 4).expect("ob"),
                    82,
                )
                .expect("prefill chunk");
                exec.note_prefill_chunk(0, n).expect("note_prefill_chunk");
                p0 += n;
            }

            let status_buf = ctx.upload(&0i32.to_le_bytes()).expect("status");
            let mut dec_outs = Vec::with_capacity(decode_steps);
            for step in 0..decode_steps {
                let pos = prefill_tokens + step;
                let pos_buf = ctx.upload(&(pos as i32).to_le_bytes()).expect("pos");
                let kv_len_buf = ctx
                    .upload(&((pos + 1) as i32).to_le_bytes())
                    .expect("kv_len");
                let proj = ctx
                    .upload(&to_bytes(&make_proj(hq, hkv, hd, has_gate, pos, 1)))
                    .expect("decode proj");
                exec.rotary_row(
                    &io,
                    dims,
                    cache,
                    q8,
                    ld,
                    1,
                    pos,
                    has_gate,
                    proj.range(0, ld * 4).expect("pr"),
                    None,
                    None,
                    query.range(0, hq * hd * 4).expect("qr"),
                    &part,
                    out.range(0, hq * hd * 4).expect("ob"),
                    pos_buf.range(0, 4).expect("pos_w"),
                    kv_len_buf.range(0, 4).expect("kv_w"),
                    status_buf.range(0, 4).expect("st_w"),
                )
                .expect("decode step");
                exec.note_prefill_chunk(0, 1).expect("note_prefill_chunk");
                stream.synchronize().expect("sync decode");
                dec_outs.push(read_f32(&out, hq * hd));
            }
            let stages = exec.stages.borrow();
            let peak_park = stages[0].peak_park_bytes();
            let nvme_w = stages[0].nvme_write_bytes();
            let nvme_r = stages[0].nvme_read_bytes();
            let (fault_visits, cold_waves, cold_waves_overlapped) = {
                let tel = exec.telemetry.borrow();
                (tel.fault_visits, tel.cold_waves, tel.cold_waves_overlapped)
            };
            drop(stages);
            let host_attn_visits = exec
                .bounded
                .as_ref()
                .and_then(|b| b.host_attn.as_ref())
                .map_or(0, |ha| ha.borrow().visits);
            (
                dec_outs,
                peak_park,
                nvme_w,
                nvme_r,
                fault_visits,
                host_attn_visits,
                cold_waves,
                cold_waves_overlapped,
            )
        };

        for (tag, hq, hkv, hd, has_gate, hybrid_nvme) in [
            (0xA1, 16, 2, 256, true, false), // Qwen3.6 pure-RAM host_attn
            (0xA2, 16, 2, 256, true, true),  // Qwen3.6 hybrid RAM+NVMe
            (0xA3, 16, 4, 256, false, true), // SenseNova ungated hybrid RAM+NVMe
            (0xA4, 32, 2, 128, true, true),  // MiniCPM5 G=16 D=128 hybrid RAM+NVMe
        ] {
            let (base_outs, _, _, base_nvme_r, _, base_ha_visits, base_waves, base_overlapped) =
                run_arm(hq, hkv, hd, has_gate, false, hybrid_nvme, tag);
            let (
                ha_outs,
                peak_park,
                nvme_w,
                ha_nvme_r,
                fault_visits,
                ha_visits,
                ha_waves,
                ha_overlapped,
            ) = run_arm(hq, hkv, hd, has_gate, true, hybrid_nvme, tag);
            assert_eq!(base_ha_visits, 0, "base arm must not run host_attn");
            assert!(
                ha_visits >= decode_steps as u64,
                "expected host_attn partial upload on every decode step tag={tag:#x}: ha_visits={ha_visits}"
            );
            assert!(peak_park > 0, "expected RAM cold blocks for tag={tag:#x}");
            assert!(
                fault_visits > 0,
                "expected host/cold visit telemetry for tag={tag:#x}"
            );
            assert!(
                base_waves > 0 && base_overlapped == base_waves,
                "cold waves must stage while GPU work is in flight tag={tag:#x}: waves={base_waves} overlapped={base_overlapped}"
            );
            assert_eq!(
                ha_overlapped, ha_waves,
                "cold waves must stage while GPU work is in flight tag={tag:#x}: waves={ha_waves} overlapped={ha_overlapped}"
            );
            if hybrid_nvme {
                assert!(
                    nvme_w > 0 && ha_nvme_r > 0 && ha_nvme_r == base_nvme_r,
                    "hybrid NVMe check failed tag={tag:#x}: nvme_w={nvme_w} ha_r={ha_nvme_r} base_r={base_nvme_r}"
                );
            } else {
                assert_eq!(ha_nvme_r, 0, "pure-RAM arm must avoid NVMe reads");
                assert_eq!(base_nvme_r, 0);
            }
            for (step, (b, h)) in base_outs.iter().zip(&ha_outs).enumerate() {
                for (i, (&vb, &vh)) in b.iter().zip(h).enumerate() {
                    assert!(
                        vh.is_finite(),
                        "non-finite host_attn out tag={tag:#x} s={step} i={i}"
                    );
                    let diff = (vb - vh).abs();
                    assert!(
                        diff <= 1e-4,
                        "host_attn mismatch tag={tag:#x} hq={hq} hkv={hkv} hd={hd} gate={has_gate} hybrid={hybrid_nvme} s={step} i={i}: base={vb} host={vh} diff={diff}"
                    );
                }
            }
        }
    }

    #[test]
    fn sparse_prefill_config_validation_rules() {
        let mut cfg = DormantExecConfig::for_test();
        cfg.mode = DormantMode::Exact;
        cfg.sparse_prefill = true;
        let err = cfg
            .validate()
            .expect_err("sparse_prefill must reject exact mode");
        assert!(
            format!("{err:?}").contains("FIFI_KV_DORMANT_MODE=sparse"),
            "unexpected error: {err:?}"
        );

        cfg.mode = DormantMode::Sparse;
        cfg.prefill_cold_blocks = 0;
        let err = cfg
            .validate()
            .expect_err("zero prefill_cold_blocks must fail closed");
        assert!(
            format!("{err:?}").contains("FIFI_KV_DORMANT_PREFILL_COLD_BLOCKS"),
            "unexpected error: {err:?}"
        );

        cfg.prefill_cold_blocks = 64;
        cfg.validate()
            .expect("sparse_prefill with sparse mode and positive cold blocks must validate");
        cfg.block_sketch = true;
        cfg.validate()
            .expect("block_sketch with sparse_prefill and even rank must validate");
        cfg.block_only = true;
        cfg.validate()
            .expect("block_only with block_sketch must validate");
        cfg.block_sketch_sub_tokens = 16;
        cfg.validate()
            .expect("sub-block 16 dividing block_tokens=128 must validate");
        cfg.block_sketch_sub_tokens = 24;
        cfg.validate()
            .expect_err("sub-block not dividing block_tokens must reject");
        cfg.block_sketch_sub_tokens = 256;
        cfg.validate()
            .expect_err("sub-block exceeding block_tokens must reject");
        cfg.block_sketch_sub_tokens = 16;
        cfg.block_sketch = false;
        cfg.validate()
            .expect_err("block_only must reject disabled block_sketch");
        cfg.block_only = false;
        cfg.validate()
            .expect_err("block_sketch_sub_tokens must reject disabled block_sketch");
        cfg.block_sketch_sub_tokens = 0;
        cfg.block_sketch = true;
        cfg.rank = 15;
        cfg.validate()
            .expect_err("block_sketch must reject odd rank");
        cfg.rank = 16;
        cfg.sparse_prefill = false;
        cfg.validate()
            .expect_err("block_sketch must reject disabled sparse_prefill");
    }

    #[test]
    fn pool_block_sketch_max_preserves_needle_and_rejects_invalid() {
        // 2 heads, 16 sub-blocks stride (2 logical blocks * 8 sub-blocks), partial last block (10 total).
        let mut vals = [0.01_f32; 2 * 16];
        vals[3] = 0.75; // head 0 block 0 sub-block 3 holds needle
        vals[16 + 9] = 0.40; // head 1 partial block 1 sub-block 9
        let raw: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let b0 = pool_block_sketch_max(&raw, 2, 16, 8, 10, 0, "t").expect("b0");
        assert!(
            (b0 - 0.76).abs() < 1e-6,
            "expected 0.75+0.01=0.76, got {b0}"
        );
        let b1 = pool_block_sketch_max(&raw, 2, 16, 8, 10, 1, "t").expect("b1");
        assert!(
            (b1 - 0.41).abs() < 1e-6,
            "expected 0.01+0.40=0.41, got {b1}"
        );
        vals[1] = f32::NAN;
        let bad_raw: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        assert!(pool_block_sketch_max(&bad_raw, 2, 16, 8, 10, 0, "t").is_err());
    }

    #[test]
    fn sparse_prefill_selects_planted_cold_blocks_and_cuts_nvme_reads() {
        if !crate::kernels::cuda::device_present(
            "dormant_exec::sparse_prefill_selects_planted_cold_blocks_and_cuts_nvme_reads",
        ) {
            return;
        }
        use crate::family::project::cuda::CudaWeights;
        use std::os::unix::fs::PermissionsExt;

        let ctx = CudaContext::new().expect("primary context");
        let stream = ctx.stream().expect("stream");
        let empty_weights = CudaWeights::from_weights(Vec::new()).expect("empty weights");
        let dummy = ctx.allocate(4096).expect("dummy");
        let io: StepIo<'_, Cuda> = StepIo {
            family: "qwen",
            ctx: &ctx,
            stream: &stream,
            weights: &empty_weights,
            derived: None,
            product_q8: &dummy,
            fixup: &dummy,
            exact: false,
        };
        let sm_count = 82usize;
        let bt = 128usize;
        let hot_blocks = 6usize;
        let hot_rows = hot_blocks * bt;
        let total_blocks = 14usize;
        let cap = total_blocks * bt;
        let prefill_chunk = 128usize;
        let cold_budget = 2usize;
        let planted_block = 3usize;
        // Exact mid-chunk row sampled by `(s * 127) / 7` at `s = 3` (`PREFILL_SPARSE_SAMPLES = 8`).
        let query_row_in_final_chunk = 54usize;

        let run_arm = |hq: usize,
                       hkv: usize,
                       hd: usize,
                       has_gate: bool,
                       sparse_prefill: bool,
                       block_sketch: bool,
                       hybrid_nvme: bool,
                       tag: u8|
         -> (Vec<f32>, Vec<usize>, u64, u64, u64, u64, u64, u64) {
            let block_bytes = bt * 2 * hkv * (hd + (hd / 32) * 2);
            let nvme_tmp = hybrid_nvme.then(|| {
                let d = tempfile::tempdir().expect("tempdir");
                std::fs::set_permissions(d.path(), std::fs::Permissions::from_mode(0o700))
                    .expect("chmod 0700");
                d
            });
            let cfg = DormantExecConfig {
                mode: DormantMode::Sparse,
                block_tokens: bt,
                sink_blocks: 1,
                recent_blocks: 1,
                low_watermark_blocks: 4,
                high_watermark_blocks: 6,
                top_k: 64,
                min_top_k: 64,
                max_top_k: 128,
                adaptive_every: 1,
                sink: bt,
                recent: bt,
                compact_vram: true,
                sparse_prefill,
                block_sketch,
                prefill_cold_blocks: cold_budget,
                park_budget_bytes: if hybrid_nvme {
                    2 * block_bytes as u64
                } else {
                    64 * 1024 * 1024
                },
                nvme_dir: nvme_tmp.as_ref().map(|d| d.path().to_path_buf()),
                nvme_max_bytes: hybrid_nvme.then_some(32 << 20),
                ..DormantExecConfig::for_test()
            };
            let ns = CausalChunkNamespace::from_spec(&CausalNamespaceSpec {
                model_digest: [tag; 32],
                tokenizer_digest: [0x62; 32],
                adapter_digest: [0x63; 32],
                rope_and_layout_digest: [0x64; 32],
                tenant_scope: [0; 32],
            });
            let dp = DormantPhysicalPlan {
                logical_rows: cap,
                logical_blocks: total_blocks,
                logical_kv_bytes: 0,
                backing: DormantGpuBackingMode::BoundedHotPool {
                    hot_pool_blocks: hot_blocks,
                    hot_pool_rows: hot_rows,
                    page_cells: bt,
                    wave_q_batch: 1,
                },
                gpu_kv_bytes: 0,
                gpu_recall_working_set_bytes: 0,
                gpu_simultaneous_bytes: 0,
                gpu_sparse_bytes: 0,
                gpu_total_bytes: 0,
                host_pinned_staging_bytes: 0,
                host_park_commitment_bytes: 0,
                required_cold_bytes: 0,
                effective_ram_cold_bytes: 0,
                nvme_required_bytes: 0,
                nvme_usable_bytes: 0,
                device_kv_budget_bytes: None,
                sessions: 1,
            };
            let exec = StepDormantExecutor::new_with_peer_pool_and_plan(
                &ctx,
                1,
                hq,
                hkv,
                hd,
                cap,
                0,
                cfg,
                ns,
                None,
                Some(dp),
            )
            .expect("sparse prefill executor");
            let pb = plane_bytes(hot_rows, hkv, hd, true);
            let k_plane = ctx.allocate(pb).expect("k_plane");
            let v_plane = ctx.allocate(pb).expect("v_plane");
            k_plane.zero_at(&stream, 0, pb).expect("zk");
            v_plane.zero_at(&stream, 0, pb).expect("zv");

            let q_cols = (if has_gate { 2 * hq } else { hq }) * hd;
            let h_stride = if has_gate { 2 * hd } else { hd };
            let ld = q_cols + 2 * hkv * hd;
            let k_off_base = q_cols;
            let v_off_base = q_cols + hkv * hd;
            let mut all_proj = vec![0.0f32; cap * ld];
            // Distinct unit-scaled orthogonal-ish directions per block so planted_block matches
            // the mid-chunk needle query row strongly while distractors remain weakly aligned.
            for pos in 0..cap {
                let b = pos / bt;
                let base = pos * ld;
                for h in 0..hkv {
                    let sign = if b == planted_block {
                        1.0_f32
                    } else {
                        -1.0_f32
                    };
                    let k_off = base + k_off_base + h * hd;
                    let v_off = base + v_off_base + h * hd;
                    for d in 0..hd {
                        let pat = ((d + b * 7 + h * 13) % 16) as f32 / 16.0 - 0.5;
                        all_proj[k_off + d] = if d < 8 { sign * 3.0 } else { pat * 0.1 };
                        all_proj[v_off + d] = if b == planted_block { 1.0 } else { -0.25 };
                    }
                }
                let is_needle_q = b == total_blocks - 1 && (pos % bt) == query_row_in_final_chunk;
                for h in 0..hq {
                    let q_off = base + h * h_stride;
                    for d in 0..hd {
                        all_proj[q_off + d] = if is_needle_q {
                            if d < 8 { 4.0 } else { 0.0 }
                        } else if d < 8 {
                            -0.25
                        } else {
                            0.05 * ((pos + h + d) % 7) as f32
                        };
                        if has_gate {
                            all_proj[q_off + hd + d] = 1.0;
                        }
                    }
                }
            }
            let atoms: Vec<SequenceAtom> = (0..cap as u32)
                .map(|i| SequenceAtom::TokenId(i + 7))
                .collect();
            exec.write_chain_atoms(0, &atoms).expect("atoms");

            let proj_buf = ctx.allocate(prefill_chunk * ld * 4).expect("proj_buf");
            let k_rows = ctx.allocate(prefill_chunk * hkv * hd * 4).expect("k_rows");
            let v_rows = ctx.allocate(prefill_chunk * hkv * hd * 4).expect("v_rows");
            let q_buf = ctx.allocate(prefill_chunk * hq * hd * 4).expect("q_buf");
            let out_buf = ctx.allocate(prefill_chunk * hq * hd * 4).expect("out_buf");
            let part_buf = ctx.allocate(CPF_ATTN_PART_CAP).expect("part_buf");
            let dims = Dims {
                heads: hq,
                kv_heads: hkv,
                head_dim: hd,
                scale: 1.0 / (hd as f32).sqrt(),
                eps: 1e-6,
                rot_dims: 0,
                freq_base: 10_000.0,
                row_splits: 1,
            };
            let cache = Cache {
                slot: 0,
                k: &k_plane,
                v: &v_plane,
                rows: hot_rows,
                ring: 0,
                window: None,
            };
            let q8 = Q8Attend {
                k_rows: &k_rows,
                v_rows: &v_rows,
                k_format: KvFormat::INT8_G32,
                v_format: KvFormat::INT8_G32,
                k_hi_offset: 0,
                scales_offset: plane_scales_offset(hot_rows, hkv, hd),
                k_sink_offset: 0,
                v_hi_offset: 0,
                v_scales_offset: plane_scales_offset(hot_rows, hkv, hd),
                v_sink_offset: 0,
                kv_transform: KvTransformMeta::NONE,
                dormant: Some((&exec, 0)),
                cow: None,
            };
            let mut last_out = vec![0u8; prefill_chunk * hq * hd * 4];
            exec.arm_prefill_gpu_timing(&ctx, 1024)
                .expect("arm prefill gpu timing");
            for p0 in (0..cap).step_by(prefill_chunk) {
                let mut bytes = Vec::with_capacity(prefill_chunk * ld * 4);
                for &v in &all_proj[p0 * ld..(p0 + prefill_chunk) * ld] {
                    bytes.extend_from_slice(&v.to_le_bytes());
                }
                proj_buf.write_at(&stream, 0, &bytes).expect("write proj");
                exec.rotary_chunk_bounded(
                    &io,
                    dims,
                    cache,
                    q8,
                    ld,
                    prefill_chunk,
                    p0,
                    has_gate,
                    proj_buf.range(0, prefill_chunk * ld * 4).expect("pr"),
                    None,
                    None,
                    q_buf.range(0, prefill_chunk * hq * hd * 4).expect("qr"),
                    &part_buf,
                    out_buf.range(0, prefill_chunk * hq * hd * 4).expect("or"),
                    sm_count,
                )
                .expect("rotary_chunk_bounded");
                exec.note_prefill_chunk(p0, prefill_chunk)
                    .expect("note_prefill_chunk");
            }
            let gpu_timing = exec
                .drain_prefill_gpu_timings(&stream)
                .expect("drain prefill gpu timing");
            assert_eq!(
                gpu_timing.dropped_spans, 0,
                "prefill gpu timing dropped spans tag={tag:#x}"
            );
            assert!(
                gpu_timing.kv8_launches > 0
                    && gpu_timing.wave_launches > 0
                    && gpu_timing.prep_us >= 0.0
                    && gpu_timing.kv8_us >= 0.0
                    && gpu_timing.wave_total_gpu_us() > 0.0,
                "expected non-zero GPU timing breakdown tag={tag:#x} sp={sparse_prefill} bs={block_sketch}: {gpu_timing:?}"
            );
            eprintln!(
                "PREFILL_GPU_TIMING tag={tag:#x} sp={sparse_prefill} bs={block_sketch} nvme={hybrid_nvme} prep_us={:.2} kv8_us={:.2} sketch_us={:.2} linear_us={:.2} select_gpu_us={:.2} wait_us={:.2} part_us={:.2} merge_us={:.2} combine_us={:.2} total_gpu_us={:.2} kv8_n={} wave_n={}",
                gpu_timing.prep_us,
                gpu_timing.kv8_us,
                gpu_timing.sketch_us,
                gpu_timing.linear_attn_us,
                gpu_timing.select_gpu_us,
                gpu_timing.wave_wait_us,
                gpu_timing.wave_part_us,
                gpu_timing.wave_merge_us,
                gpu_timing.wave_combine_us,
                gpu_timing.total_gpu_us(),
                gpu_timing.kv8_launches,
                gpu_timing.wave_launches,
            );
            if !sparse_prefill && tag == 0xb1 {
                exec.arm_prefill_gpu_timing(&ctx, 1)
                    .expect("arm cap=1 prefill gpu timing");
                let first = exec
                    .mark_prefill_start(&stream, PrefillGpuSpanKind::Prep)
                    .expect("mark first span");
                assert!(first.is_some());
                exec.mark_prefill_end(&stream, first)
                    .expect("end first span");
                let second = exec
                    .mark_prefill_start(&stream, PrefillGpuSpanKind::Kv8)
                    .expect("mark overflow span");
                assert!(second.is_none());
                let capped = exec
                    .drain_prefill_gpu_timings(&stream)
                    .expect("drain capped");
                assert_eq!(capped.dropped_spans, 1);
                exec.arm_prefill_gpu_timing(&ctx, 0)
                    .expect("disarm prefill gpu timing");
                let disarmed = exec
                    .drain_prefill_gpu_timings(&stream)
                    .expect("drain disarmed");
                assert_eq!(disarmed, PrefillGpuBreakdown::default());
            }
            out_buf
                .read_at(&stream, 0, &mut last_out)
                .expect("read last out");
            let floats: Vec<f32> = last_out
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect();
            let sel = exec.last_sparse_prefill_selected.borrow().clone();
            let tel = exec.telemetry.borrow();
            let stages = exec.stages.borrow();
            let nvme_r = stages[0].nvme_read_bytes();
            let nvme_w = stages[0].nvme_write_bytes();
            (
                floats,
                sel,
                tel.blocks_promoted,
                tel.fault_visits,
                nvme_w,
                nvme_r,
                tel.prefill_select_ns,
                tel.prefill_waves_ns,
            )
        };

        let cases = [
            // (hq, hkv, hd, has_gate, hybrid_nvme, tag)
            (16usize, 2usize, 256usize, true, true, 0xb1u8),
            (32, 2, 128, false, false, 0xb2),
        ];
        for (hq, hkv, hd, has_gate, hybrid_nvme, tag) in cases {
            let (dense_out, _dense_sel, dense_prom, dense_visits, _dw, dense_nr, _ds, dense_wv) =
                run_arm(hq, hkv, hd, has_gate, false, false, hybrid_nvme, tag);
            assert!(dense_wv > 0, "expected prefill_waves_ns > 0 tag={tag:#x}");
            for use_block_sketch in [false, true] {
                let (
                    sparse_out,
                    sparse_sel,
                    sparse_prom,
                    sparse_visits,
                    sw,
                    sparse_nr,
                    sparse_sel_ns,
                    sparse_wv_ns,
                ) = run_arm(
                    hq,
                    hkv,
                    hd,
                    has_gate,
                    true,
                    use_block_sketch,
                    hybrid_nvme,
                    tag,
                );
                assert!(
                    sparse_sel_ns > 0 && sparse_wv_ns > 0,
                    "expected non-zero prefill timers tag={tag:#x} bs={use_block_sketch}: sel={sparse_sel_ns} wv={sparse_wv_ns}"
                );
                assert!(
                    sparse_sel.contains(&planted_block),
                    "mid-chunk needle block {planted_block} missing from selected past {sparse_sel:?} (tag={tag:#x} bs={use_block_sketch})"
                );
                assert!(
                    sparse_sel.len() <= 1 + 1 + hot_blocks + cold_budget,
                    "selected past exceeded O(1) bound: {:?} (tag={tag:#x} bs={use_block_sketch})",
                    sparse_sel
                );
                assert!(
                    sparse_prom < dense_prom && sparse_visits < dense_visits,
                    "expected sparse prefill cold reduction tag={tag:#x} bs={use_block_sketch}: prom {sparse_prom} vs {dense_prom}, visits {sparse_visits} vs {dense_visits}"
                );
                if hybrid_nvme {
                    assert!(
                        sw > 0 && sparse_nr < dense_nr,
                        "expected NVMe read reduction tag={tag:#x} bs={use_block_sketch}: sparse_r={sparse_nr} dense_r={dense_nr} w={sw}"
                    );
                }
                for &v in sparse_out.iter().chain(&dense_out) {
                    assert!(
                        v.is_finite(),
                        "non-finite output tag={tag:#x} bs={use_block_sketch}"
                    );
                }
                let row_off = query_row_in_final_chunk * hq * hd;
                let mut max_diff = 0.0_f32;
                for i in 0..hq * hd {
                    max_diff =
                        max_diff.max((dense_out[row_off + i] - sparse_out[row_off + i]).abs());
                }
                assert!(
                    max_diff < 0.25,
                    "needle query row drifted too far tag={tag:#x} bs={use_block_sketch}: max_diff={max_diff}"
                );
            }
        }
    }

    #[test]
    fn fill_block_only_phys_rows_disjoint_and_bounded() {
        let hkv = 2usize;
        let bt = 4usize;
        let sink = 4usize;
        let recent = 4usize;
        let visible_keys = 24usize;
        let cand_hi = visible_keys - recent;
        let cand_tokens_budget = 8usize;
        let exp_row_stride = cand_tokens_budget + sink + recent + 2;
        let mut buf = vec![u32::MAX; hkv * exp_row_stride];
        // Block 3 is cold (returns None) so only blocks 1 and 4 are emitted (8 cells total).
        let (mid_len, cnt) = fill_block_only_phys_rows(
            &mut buf,
            hkv,
            exp_row_stride,
            &[1, 3, 4, 2],
            sink,
            cand_hi,
            visible_keys,
            bt,
            cand_tokens_budget,
            |t| (t / bt != 3).then_some(100 + t as u32),
        );
        assert_eq!(mid_len, 12);
        assert_eq!(cnt, 16);
        let row0 = &buf[..cnt as usize];
        let row1 = &buf[exp_row_stride..exp_row_stride + cnt as usize];
        assert_eq!(row0, row1);
        let unique: BTreeSet<u32> = row0.iter().copied().collect();
        assert_eq!(unique.len(), cnt as usize);
        assert_eq!(&row0[8..12], &[100, 101, 102, 103]);
        assert_eq!(&row0[12..16], &[120, 121, 122, 123]);

        // Empty block_counts (block_only mode) with zero and tied mass must never panic.
        let mut rcfg = DormantExecConfig::for_test();
        rcfg.block_tokens = 4;
        rcfg.sink_blocks = 1;
        rcfg.recent_blocks = 1;
        rcfg.sink = 4;
        rcfg.recent = 4;
        let ranked = rank_sparse_candidates(6, 24, &rcfg, &[0.5, 0.0, 0.25, 0.25, 0.0, 0.9], &[]);
        assert_eq!(ranked, vec![2, 3]);
    }

    #[test]
    fn sparse_block_only_prefill_and_decode_zero_sketch_vram() {
        if !crate::kernels::cuda::device_present(
            "dormant_exec::sparse_block_only_prefill_and_decode_zero_sketch_vram",
        ) {
            return;
        }
        use crate::family::project::cuda::CudaWeights;
        use std::os::unix::fs::PermissionsExt;

        let ctx = CudaContext::new().expect("primary context");
        let stream = ctx.stream().expect("stream");
        let empty_weights = CudaWeights::from_weights(Vec::new()).expect("empty weights");
        let dummy = ctx.allocate(4096).expect("dummy");
        let io: StepIo<'_, Cuda> = StepIo {
            family: "sensenova",
            ctx: &ctx,
            stream: &stream,
            weights: &empty_weights,
            derived: None,
            product_q8: &dummy,
            fixup: &dummy,
            exact: false,
        };
        let (hq, hkv, hd, bt, hot_blocks, total_blocks, prefill_chunk) = (
            16usize, 2usize, 256usize, 128usize, 6usize, 14usize, 128usize,
        );
        let hot_rows = hot_blocks * bt;
        let cap = total_blocks * bt;
        let ld = hq * hd * 2 + 2 * hkv * hd;
        let planted_block = 3usize;
        let planted_pos = planted_block * bt + 37;
        let q_row_in_final_chunk = 127usize;
        let final_q_pos = (total_blocks - 1) * bt + q_row_in_final_chunk;
        let run_arm =
            |block_only: bool, sub_tokens: usize| -> (u64, u64, u64, Vec<usize>, Vec<f32>) {
                let block_bytes = bt * 2 * hkv * (hd + (hd / 32) * 2);
                let nvme_tmp = tempfile::tempdir().expect("tempdir");
                std::fs::set_permissions(nvme_tmp.path(), std::fs::Permissions::from_mode(0o700))
                    .expect("chmod 0700");
                let cfg = DormantExecConfig {
                    mode: DormantMode::Sparse,
                    block_tokens: bt,
                    sink_blocks: 1,
                    recent_blocks: 1,
                    low_watermark_blocks: 4,
                    high_watermark_blocks: 6,
                    top_k: 64,
                    min_top_k: 64,
                    max_top_k: 128,
                    adaptive_every: 1,
                    sink: bt,
                    recent: bt,
                    compact_vram: true,
                    sparse_prefill: true,
                    block_sketch: true,
                    block_only,
                    block_sketch_sub_tokens: sub_tokens,
                    prefill_cold_blocks: 2,
                    park_budget_bytes: 2 * block_bytes as u64,
                    nvme_dir: Some(nvme_tmp.path().to_path_buf()),
                    nvme_max_bytes: Some(32 << 20),
                    ..DormantExecConfig::for_test()
                };
                cfg.validate().expect("validate cfg");
                let ns = CausalChunkNamespace::from_spec(&CausalNamespaceSpec {
                    model_digest: [0xc1; 32],
                    tokenizer_digest: [0x22; 32],
                    adapter_digest: [0x33; 32],
                    rope_and_layout_digest: [0x44; 32],
                    tenant_scope: [0; 32],
                });
                let dp = DormantPhysicalPlan {
                    logical_rows: cap + 8,
                    logical_blocks: total_blocks + 1,
                    logical_kv_bytes: 0,
                    backing: DormantGpuBackingMode::BoundedHotPool {
                        hot_pool_blocks: hot_blocks,
                        hot_pool_rows: hot_rows,
                        page_cells: bt,
                        wave_q_batch: 1,
                    },
                    gpu_kv_bytes: 0,
                    gpu_recall_working_set_bytes: 0,
                    gpu_simultaneous_bytes: 0,
                    gpu_sparse_bytes: 0,
                    gpu_total_bytes: 0,
                    host_pinned_staging_bytes: 0,
                    host_park_commitment_bytes: 0,
                    required_cold_bytes: 0,
                    effective_ram_cold_bytes: 0,
                    nvme_required_bytes: 0,
                    nvme_usable_bytes: 0,
                    device_kv_budget_bytes: None,
                    sessions: 1,
                };
                let exec = StepDormantExecutor::new_with_peer_pool_and_plan(
                    &ctx,
                    1,
                    hq,
                    hkv,
                    hd,
                    cap + 8,
                    0,
                    cfg,
                    ns,
                    None,
                    Some(dp),
                )
                .expect("open exec");
                let sp = exec.sparse.as_ref().expect("sparse");
                let (sk_b, sc_b, adm_b) = (sp.sketch_bytes(), sp.scores_bytes(), sp.admitted_bytes);
                let plane_sz = plane_bytes(hot_rows, hkv, hd, true);
                let k_plane = ctx.allocate(plane_sz).expect("k_plane");
                let v_plane = ctx.allocate(plane_sz).expect("v_plane");
                k_plane.zero_at(&stream, 0, plane_sz).expect("zk");
                v_plane.zero_at(&stream, 0, plane_sz).expect("zv");
                let mut all_proj = vec![0.0_f32; (cap + 2) * ld];
                for pos in 0..(cap + 2) {
                    let is_planted = pos == planted_pos;
                    let base = pos * ld;
                    let q_cols = hq * hd * 2;
                    for kvh in 0..hkv {
                        let k_off = base + q_cols + kvh * hd;
                        let v_off = k_off + hkv * hd;
                        for d in 0..hd {
                            all_proj[k_off + d] = if is_planted {
                                if d < 16 { 6.0 } else { 0.0 }
                            } else {
                                let s = if (pos * 17 + d * 7 + kvh) % 2 == 0 {
                                    1.0
                                } else {
                                    -1.0
                                };
                                s * (0.05 + 0.01 * ((d % 5) as f32))
                            };
                            all_proj[v_off + d] = if is_planted {
                                if d % 4 == 0 { 3.5 } else { -0.5 }
                            } else {
                                0.01 * (((pos + d) % 7) as f32 - 3.0)
                            };
                        }
                    }
                    for h in 0..hq {
                        let q_off = base + h * hd * 2;
                        for d in 0..hd {
                            all_proj[q_off + d] = if pos == final_q_pos || pos >= cap {
                                if d < 16 { 4.0 } else { 0.0 }
                            } else {
                                0.05 * (((pos + h + d) % 11) as f32 - 5.0)
                            };
                            all_proj[q_off + hd + d] = 1.0;
                        }
                    }
                }
                let atoms: Vec<SequenceAtom> = (0..(cap + 2) as u32)
                    .map(|i| SequenceAtom::TokenId(i + 13))
                    .collect();
                exec.write_chain_atoms(0, &atoms).expect("atoms");
                let proj_buf = ctx.allocate(prefill_chunk * ld * 4).expect("proj_buf");
                let k_rows = ctx.allocate(prefill_chunk * hkv * hd * 4).expect("k_rows");
                let v_rows = ctx.allocate(prefill_chunk * hkv * hd * 4).expect("v_rows");
                let q_buf = ctx.allocate(prefill_chunk * hq * hd * 4).expect("q_buf");
                let out_buf = ctx.allocate(prefill_chunk * hq * hd * 4).expect("out_buf");
                let part_buf = ctx.allocate(CPF_ATTN_PART_CAP).expect("part_buf");
                let dims = Dims {
                    heads: hq,
                    kv_heads: hkv,
                    head_dim: hd,
                    scale: 1.0 / (hd as f32).sqrt(),
                    eps: 1e-6,
                    rot_dims: 0,
                    freq_base: 10_000.0,
                    row_splits: 1,
                };
                let cache = Cache {
                    slot: 0,
                    k: &k_plane,
                    v: &v_plane,
                    rows: hot_rows,
                    ring: 0,
                    window: None,
                };
                let q8 = Q8Attend {
                    k_rows: &k_rows,
                    v_rows: &v_rows,
                    k_format: KvFormat::INT8_G32,
                    v_format: KvFormat::INT8_G32,
                    k_hi_offset: 0,
                    scales_offset: plane_scales_offset(hot_rows, hkv, hd),
                    k_sink_offset: 0,
                    v_hi_offset: 0,
                    v_scales_offset: plane_scales_offset(hot_rows, hkv, hd),
                    v_sink_offset: 0,
                    kv_transform: KvTransformMeta::NONE,
                    dormant: Some((&exec, 0)),
                    cow: None,
                };
                for p0 in (0..cap).step_by(prefill_chunk) {
                    let mut bytes = Vec::with_capacity(prefill_chunk * ld * 4);
                    for &v in &all_proj[p0 * ld..(p0 + prefill_chunk) * ld] {
                        bytes.extend_from_slice(&v.to_le_bytes());
                    }
                    proj_buf.write_at(&stream, 0, &bytes).expect("write proj");
                    exec.rotary_chunk_bounded(
                        &io,
                        dims,
                        cache,
                        q8,
                        ld,
                        prefill_chunk,
                        p0,
                        true,
                        proj_buf.range(0, prefill_chunk * ld * 4).expect("pr"),
                        None,
                        None,
                        q_buf.range(0, prefill_chunk * hq * hd * 4).expect("qr"),
                        &part_buf,
                        out_buf.range(0, prefill_chunk * hq * hd * 4).expect("or"),
                        82,
                    )
                    .expect("rotary_chunk_bounded");
                    exec.note_prefill_chunk(p0, prefill_chunk)
                        .expect("note_prefill_chunk");
                }
                let sel = exec.last_sparse_prefill_selected.borrow().clone();
                // Exercise two sparse decode steps (fresh block_only score + reuse).
                let pos_dev = ctx.allocate(4).expect("pos_dev");
                let kv_len_dev = ctx.allocate(4).expect("kv_len_dev");
                let status_dev = ctx.allocate(4).expect("status_dev");
                let mut dec_out = vec![0u8; hq * hd * 4];
                for p0 in cap..(cap + 2) {
                    let mut bytes = Vec::with_capacity(ld * 4);
                    for &v in &all_proj[p0 * ld..(p0 + 1) * ld] {
                        bytes.extend_from_slice(&v.to_le_bytes());
                    }
                    proj_buf
                        .write_at(&stream, 0, &bytes)
                        .expect("write dec proj");
                    pos_dev
                        .write_at(&stream, 0, &(p0 as i32).to_le_bytes())
                        .expect("write pos");
                    kv_len_dev
                        .write_at(&stream, 0, &((p0 + 1) as i32).to_le_bytes())
                        .expect("write kv_len");
                    status_dev
                        .write_at(&stream, 0, &[0u8; 4])
                        .expect("clear st");
                    exec.rotary_row(
                        &io,
                        dims,
                        cache,
                        q8,
                        ld,
                        1,
                        p0,
                        true,
                        proj_buf.range(0, ld * 4).expect("dpr"),
                        None,
                        None,
                        q_buf.range(0, hq * hd * 4).expect("dqr"),
                        &part_buf,
                        out_buf.range(0, hq * hd * 4).expect("dor"),
                        pos_dev.range(0, 4).expect("posr"),
                        kv_len_dev.range(0, 4).expect("kvlr"),
                        status_dev.range(0, 4).expect("str"),
                    )
                    .expect("decode");
                    exec.note_prefill_chunk(p0, 1).expect("note_prefill_chunk");
                    stream.synchronize().expect("sync dec");
                }
                out_buf.read_at(&stream, 0, &mut dec_out).expect("read dec");
                let floats: Vec<f32> = dec_out
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| f32::from_le_bytes(*c))
                    .collect();
                (sk_b, sc_b, adm_b, sel, floats)
            };
        let (sk0, sc0, adm0, sel0, out0) = run_arm(false, 0);
        let (sk1, sc1, adm1, sel1, out1) = run_arm(true, 0);
        let (sk16, sc16, _adm16, sel16, out16) = run_arm(true, 16);
        assert!(sk0 > 0 && sc0 > 0);
        assert_eq!(sk1, 0, "block_only must allocate zero sketch bytes");
        assert_eq!(sc1, 0, "block_only must allocate zero scores bytes");
        assert_eq!(sk16, 0, "sub-block 16 block_only must allocate zero sketch");
        assert_eq!(sc16, 0, "sub-block 16 block_only must allocate zero scores");
        assert_eq!(adm1, adm0 - sk0 - sc0);
        assert!(sel0.contains(&planted_block));
        assert!(sel1.contains(&planted_block));
        assert!(sel16.contains(&planted_block));
        assert!(
            out0.iter()
                .chain(&out1)
                .chain(&out16)
                .all(|v| v.is_finite())
        );
        for (label, got) in [("block_only", &out1), ("sub16_block_only", &out16)] {
            let max_diff = out0
                .iter()
                .zip(got)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(max_diff < 0.25, "{label} decode drifted: {max_diff}");
        }
    }

    #[test]
    fn kv8_run_coalescing_merges_contiguous_respects_gaps_and_row_cap() {
        let mut runs = Vec::new();
        StepDormantExecutor::push_kv8_run(&mut runs, 0, 0, 0, 300);
        StepDormantExecutor::push_kv8_run(&mut runs, 0, 128, 256, 300);
        StepDormantExecutor::push_kv8_run(&mut runs, 128, 128, 384, 300);
        // Exceeds max_rows (256 + 64 > 300): starts new run.
        StepDormantExecutor::push_kv8_run(&mut runs, 256, 64, 512, 300);
        // Physical gap (512 + 64 != 0): starts new run.
        StepDormantExecutor::push_kv8_run(&mut runs, 320, 128, 0, 300);
        // Source offset gap (320 + 128 != 449): starts new run.
        StepDormantExecutor::push_kv8_run(&mut runs, 449, 16, 128, 300);
        assert_eq!(
            runs,
            vec![(0, 256, 256), (256, 64, 512), (320, 128, 0), (449, 16, 128)]
        );
    }

    #[test]
    fn select_eviction_victim_preserves_tier_precedence_and_tie_breaking() {
        let slots = [None, Some(0), Some(1), Some(5), Some(3), Some(7)];
        let util = |b: usize| match b {
            0 => -5.0,
            1 => 0.1,
            3 => 0.5,
            5 => 0.5,
            7 => 0.2,
            _ => 9.0,
        };
        // Tier 0 beats lower-utility sink/protected blocks; ties break on smallest logical block id.
        let v0 = select_eviction_victim(&slots, 2, |b| b == 7, |b| b < 2, util);
        assert_eq!(v0, Some(3));
        // When all tier-0 blocks are excluded, tier 1 (protected non-sink) beats tier 2 (sink).
        let v1 =
            select_eviction_victim(&slots, 2, |b| matches!(b, 3 | 5), |b| b < 2 || b == 7, util);
        assert_eq!(v1, Some(7));
        // When only sink blocks remain, pick lowest utility (total_cmp handles negative values).
        let v2 = select_eviction_victim(&slots, 2, |b| matches!(b, 3 | 5 | 7), |b| b < 2, util);
        assert_eq!(v2, Some(0));
        // Returns None when every resident block is in_protected.
        assert_eq!(
            select_eviction_victim(&slots, 2, |_| true, |_| false, util),
            None
        );
    }

    #[test]
    fn compact_slot_linear_hot_prefix_matches_full_scan() {
        let check = |cs: &CompactSlot, full_blocks: usize| {
            for k in 0..=full_blocks {
                let expected = (0..k).all(|b| cs.phys_of(b) == Some(b));
                assert_eq!(
                    cs.has_linear_prefix(k),
                    expected,
                    "k={k}, watermark={}",
                    cs.linear_hot_prefix_blocks
                );
            }
        };
        let full_blocks = 8;
        let mut cs = CompactSlot::new(full_blocks, 5, 16, 1, 64);
        check(&cs, full_blocks);

        // Claim out of order: watermark stays 0 until block 0 is mapped, then jumps past 1 and 2.
        assert!(cs.claim_linear_phys(1));
        assert!(cs.claim_linear_phys(2));
        check(&cs, full_blocks);
        assert_eq!(cs.linear_hot_prefix_blocks, 0);

        assert_eq!(cs.alloc_phys(0), Some(0));
        check(&cs, full_blocks);
        assert_eq!(cs.linear_hot_prefix_blocks, 3);

        // Mapping block 4 to slot 3 breaks linearity at 3 (block 3 unmapped).
        assert_eq!(cs.alloc_phys(4), Some(3));
        check(&cs, full_blocks);
        assert_eq!(cs.linear_hot_prefix_blocks, 3);

        // Freeing a block beyond the watermark keeps it; freeing block 1 shrinks it to 1.
        assert_eq!(cs.free_logical(4), Some(3));
        check(&cs, full_blocks);
        assert_eq!(cs.linear_hot_prefix_blocks, 3);

        assert_eq!(cs.free_logical(1), Some(1));
        check(&cs, full_blocks);
        assert_eq!(cs.linear_hot_prefix_blocks, 1);

        // Reclaiming block 1 skips past already-linear block 2; claiming 3 and 4 fills the pool.
        assert!(cs.claim_linear_phys(1));
        check(&cs, full_blocks);
        assert_eq!(cs.linear_hot_prefix_blocks, 3);

        assert!(cs.claim_linear_phys(3));
        assert!(cs.claim_linear_phys(4));
        check(&cs, full_blocks);
        assert_eq!(cs.linear_hot_prefix_blocks, 5);
        assert!(!cs.can_claim_linear_phys(5));

        // Rollback preserves the exact watermark when re-applying saved fields.
        let saved_l2p = cs.logical_to_phys.clone();
        let saved_p2l = cs.phys_to_logical.clone();
        let saved_free = cs.free_phys.clone();
        let saved_linear_prefix = cs.linear_hot_prefix_blocks;
        assert_eq!(cs.free_logical(0), Some(0));
        assert_eq!(cs.linear_hot_prefix_blocks, 0);
        cs.logical_to_phys = saved_l2p;
        cs.phys_to_logical = saved_p2l;
        cs.free_phys = saved_free;
        cs.linear_hot_prefix_blocks = saved_linear_prefix;
        check(&cs, full_blocks);
    }

    #[test]
    fn serial_fallback_budget_restores_unclamped_context_only_when_pooling_rejected() {
        let clamped_trained = 16_384;
        let clamped_requested = None;
        let clamped_floor = 512;
        let orig = Some((131_072, Some(65_536)));

        assert_eq!(
            serial_fallback_budget(
                clamped_trained,
                clamped_requested,
                clamped_floor,
                orig,
                512,
                false,
                false,
            ),
            (131_072, Some(65_536), 512)
        );
        assert_eq!(
            serial_fallback_budget(
                clamped_trained,
                clamped_requested,
                clamped_floor,
                Some((131_072, None)),
                512,
                false,
                false,
            ),
            (131_072, None, 512)
        );
        assert_eq!(
            serial_fallback_budget(
                clamped_trained,
                clamped_requested,
                clamped_floor,
                Some((256, None)),
                512,
                false,
                false,
            ),
            (256, None, 256)
        );
        assert_eq!(
            serial_fallback_budget(
                clamped_trained,
                clamped_requested,
                clamped_floor,
                orig,
                512,
                true,
                false,
            ),
            (clamped_trained, clamped_requested, clamped_floor)
        );
        assert_eq!(
            serial_fallback_budget(
                clamped_trained,
                clamped_requested,
                clamped_floor,
                orig,
                512,
                false,
                true,
            ),
            (clamped_trained, clamped_requested, clamped_floor)
        );
        assert_eq!(
            serial_fallback_budget(
                clamped_trained,
                clamped_requested,
                clamped_floor,
                None,
                512,
                false,
                false,
            ),
            (clamped_trained, clamped_requested, clamped_floor)
        );
    }

    /// A step a supervisor admitted plans against its grant, not against the free VRAM a peer has
    /// reserved but not yet allocated. The parent issues this worker a strict grant. It issues a
    /// peer a second grant it never spawns, so those bytes stay reserved and unallocated. The
    /// child process holds the first grant; a standalone process holds none.
    #[test]
    fn a_granted_step_plan_answers_to_its_grant_not_to_a_peers_reserved_vram() {
        use crate::family::mem::resource_ledger::{
            PhysicalMemoryDomain, ResourceCategory, ResourceLedger, ResourceOwnerKind,
        };
        use crate::family::mem::{HOST_LEDGER_VAR, HOST_LEDGER_WORKER_GRANT_ENV, HostLedger};

        const GIB: u64 = 1 << 30;
        const DEVICE: &str = "cuda:pci:0000:01:00.0";
        const NAME: &str = "family::step::dormant_exec::tests::a_granted_step_plan_answers_to_its_grant_not_to_a_peers_reserved_vram";
        // The fixture needs a separate GPU pool; a unified host shares one pool with its RAM.
        if crate::family::mem::unified::is_integrated_uma_host() {
            eprintln!("{NAME}: skipped on unified memory");
            return;
        }
        let device = PhysicalMemoryDomain::DiscreteDevice;
        // A 24 GiB card with this worker's weights loaded: 20 GiB live and free.
        let bounds = (24 * GIB, 20 * GIB, 0);
        let budget_of = |ledger: &ResourceLedger, free: u64| {
            StepTierBudget::from_ledger(ledger, free, 0, 0, false, false).free_device_bytes
        };

        if HostLedger::worker_grant_from_env().unwrap().is_some() {
            // The granted worker, its store carrying no VMM ledger: live free VRAM says 20 GiB,
            // and 6 GiB of it is owed to a peer the parent never spawned. The strict grant of
            // 8 GiB caps the plan below both.
            let ledger = select_step_plan_ledger(None, Some(DEVICE.to_owned()), bounds)
                .unwrap()
                .expect("a granted load answers to its device ledger");
            assert_eq!(
                StepTierBudget::device_only(bounds.1).free_device_bytes,
                20 * GIB
            );
            assert_eq!(budget_of(&ledger, bounds.1), 8 * GIB);
            // Less live VRAM than the grant still vetoes the rest of the plan.
            assert_eq!(budget_of(&ledger, 5 * GIB), 5 * GIB);
            // A store that carries its own VMM ledger keeps answering to it.
            let store_ledger = Arc::new(ResourceLedger::discrete(24 * GIB, 32 * GIB));
            let selected = select_step_plan_ledger(
                Some(store_ledger.clone()),
                Some(DEVICE.to_owned()),
                bounds,
            )
            .unwrap()
            .unwrap();
            assert!(Arc::ptr_eq(&selected, &store_ledger));
            return;
        }

        // Standalone: no grant and the ledger off, so the plan keeps live free VRAM alone.
        if !HostLedger::enabled() {
            assert!(
                select_step_plan_ledger(None, Some(DEVICE.to_owned()), bounds)
                    .unwrap()
                    .is_none()
            );
        }

        // Isolate the grant environment from other libtest threads.
        let dir = tempfile::tempdir().unwrap();
        let parent = Arc::new(ResourceLedger::discrete(24 * GIB, 32 * GIB));
        // A store's own VMM ledger passes through unchanged, standalone or not.
        let selected =
            select_step_plan_ledger(Some(parent.clone()), Some(DEVICE.to_owned()), bounds)
                .unwrap()
                .unwrap();
        assert!(Arc::ptr_eq(&selected, &parent));
        parent
            .attach_host_ledger(dir.path().into(), Some(DEVICE.into()), None)
            .unwrap();
        let worker_owner = parent.register_owner(ResourceOwnerKind::Engine, "worker");
        let grant = parent
            .try_reserve_and_issue_worker_grant(
                worker_owner,
                &[(device, ResourceCategory::DenseWeights, 8 * GIB)],
                Some(DEVICE.into()),
                true,
                1,
            )
            .unwrap();
        // The peer: admitted beside this worker, never started, so its bytes stay reserved.
        let peer_owner = parent.register_owner(ResourceOwnerKind::Engine, "peer");
        let peer_grant = parent
            .try_reserve_and_issue_worker_grant(
                peer_owner,
                &[(device, ResourceCategory::DenseWeights, 6 * GIB)],
                Some(DEVICE.into()),
                true,
                1,
            )
            .unwrap();
        assert_eq!(parent.domain_headroom(device), 10 * GIB);

        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", NAME, "--test-threads=1", "--nocapture"])
            .env_remove(HOST_LEDGER_VAR)
            .env(HOST_LEDGER_WORKER_GRANT_ENV, grant.encoded_env().unwrap())
            .output()
            .unwrap();
        assert!(
            output.status.success()
                && String::from_utf8_lossy(&output.stdout).contains("1 passed;"),
            "child: {} {}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        // The child's plan left both reservations as it found them.
        drop(peer_grant);
        drop(grant);
        assert_eq!(parent.domain_headroom(device), 24 * GIB);
    }

    #[test]
    fn parse_block_tokens_value_accepts_default_and_bounded_pow2() {
        assert_eq!(parse_block_tokens_value(None).unwrap(), 128);
        assert_eq!(parse_block_tokens_value(Some("0")).unwrap(), 128);
        for valid in ["16", "32", "64", "128", "256"] {
            assert_eq!(
                parse_block_tokens_value(Some(valid)).unwrap(),
                valid.parse::<usize>().unwrap()
            );
        }
        for invalid in ["8", "96", "512", "bad", "-1", ""] {
            assert!(
                matches!(
                    parse_block_tokens_value(Some(invalid)),
                    Err(EngError::BadRequest(_))
                ),
                "expected BadRequest for {invalid:?}"
            );
        }
    }

    #[test]
    fn dormant_exec_config_validates_block_sketch_sub_tokens_against_block_tokens() {
        let base = |block_tokens: usize, sub_tokens: usize| DormantExecConfig {
            mode: DormantMode::Sparse,
            block_tokens,
            sink_blocks: 2,
            recent_blocks: 4,
            low_watermark_blocks: 8,
            high_watermark_blocks: 12,
            top_k: 128,
            adaptive_every: 8,
            min_top_k: 128,
            max_top_k: 512,
            target_mass: 0.97,
            sink: 16,
            recent: 16,
            sparse_prefill: true,
            block_sketch: true,
            block_sketch_sub_tokens: sub_tokens,
            prefill_cold_blocks: 8,
            ..DormantExecConfig::for_test()
        };
        assert!(matches!(
            base(16, 32).validate(),
            Err(EngError::BadRequest(_))
        ));
        assert!(base(64, 32).validate().is_ok());
        assert!(base(64, 0).validate().is_ok());
    }

    #[test]
    fn default_block_counts_preserve_token_budgets_across_block_tokens() {
        let base_128 = resolve_default_block_counts(128);
        assert_eq!(base_128.hot_blocks, HOT_BLOCKS_DEFAULT);
        assert_eq!(base_128.sink_blocks, SINK_BLOCKS_DEFAULT);
        assert_eq!(base_128.recent_blocks, 17);
        assert_eq!(base_128.prefill_cold_blocks, PREFILL_COLD_BLOCKS_DEFAULT);

        for bt in [16usize, 32, 64, 128, 256] {
            let d = resolve_default_block_counts(bt);
            assert_eq!(d.hot_blocks * bt, 16_384, "bt={bt} hot tokens");
            assert_eq!(d.sink_blocks * bt, 256, "bt={bt} sink tokens");
            assert_eq!((d.recent_blocks - 1) * bt, 2_048, "bt={bt} recent tokens");
            assert_eq!(d.prefill_cold_blocks * bt, 8_192, "bt={bt} prefill cold");
            assert_eq!(
                scale_blocks_for_block_tokens(EXPAND_HOT_BLOCKS_DEFAULT, bt) * bt,
                8_192,
                "bt={bt} expand tokens"
            );
            assert_eq!(
                scale_blocks_for_block_tokens(BOUNDED_MAX_PAGE_BLOCKS, bt) * bt,
                8_192,
                "bt={bt} max page tokens"
            );
            let low = (d.hot_blocks * 3 / 4)
                .max(d.sink_blocks + d.recent_blocks + 1)
                .min(d.hot_blocks);
            assert!(d.sink_blocks + d.recent_blocks < low);
            assert!(low <= d.hot_blocks);
            let page_cells = bounded_page_cells_for(4_096, d.hot_blocks, bt).unwrap();
            assert!(page_cells >= 64);
            assert!(page_cells.is_multiple_of(64));
            assert!(page_cells.is_multiple_of(bt));
            assert!(page_cells >= 4_096 / PAGED_SPLITS);
            assert_eq!(
                scale_blocks_for_block_tokens(BOUNDED_DEFAULT_PAGE_BLOCKS, bt) * bt,
                4_096,
                "bt={bt} default page tokens"
            );
            for hot_pool_blocks in [1usize, 10, d.hot_blocks] {
                let pc = bounded_page_cells_for(4_096, hot_pool_blocks, bt).unwrap();
                assert!(pc >= 64, "bt={bt} hot={hot_pool_blocks} pc={pc}");
                assert!(
                    pc.is_multiple_of(64),
                    "bt={bt} hot={hot_pool_blocks} pc={pc}"
                );
                assert!(
                    pc.is_multiple_of(bt),
                    "bt={bt} hot={hot_pool_blocks} pc={pc}"
                );
                assert!(pc >= 4_096 / PAGED_SPLITS);
            }
        }
        assert!(bounded_page_cells_for(4_096, 8, 0).is_err());
        assert!(bounded_page_cells_for(4_096, 8, 48).is_err());

        // high_watermark_blocks = 6 clamping check (max_prot = 2, sink = 1, recent = 1, low = 4).
        let high_min = 6usize;
        let max_prot = (high_min * 3 / 4).saturating_sub(2).max(2);
        let d128 = resolve_default_block_counts(128);
        let sink_c = d128.sink_blocks.min(max_prot / 2).max(1);
        let recent_c = d128.recent_blocks.min(max_prot - sink_c).max(1);
        let low_c = (high_min * 3 / 4).max(sink_c + recent_c + 1).min(high_min);
        assert_eq!((max_prot, sink_c, recent_c, low_c), (2, 1, 1, 4));

        let spec = StepPlanSpec::from_parts(
            "minicpm5_moe",
            [0, 0, 0, 4],
            [32, 2, 128],
            true,
            (128, [0; 4], 10_000.0, 1.0, 4_096),
        )
        .with_kv_pair(crate::family::kv_format::KvPlanePair::INT8_G32);
        for bt in [16usize, 32, 64, 128, 256] {
            assert!(bounded_hot_geometry_ok(&spec, true, bt), "bt={bt}");
        }
        for bt in [0usize, 24, 48] {
            assert!(!bounded_hot_geometry_ok(&spec, true, bt), "bt={bt}");
        }
        for bt in [16usize, 32, 64, 128, 256] {
            assert!(cow_backed_block_tokens_ok(true, bt), "bt={bt}");
            assert!(!cow_backed_block_tokens_ok(false, bt), "bt={bt}");
        }
        for bad in [0usize, 8, 24, 48, 512] {
            assert!(!cow_backed_block_tokens_ok(true, bad), "bad={bad}");
        }
    }

    fn make_sub64_test_proj(hq: usize, hkv: usize, hd: usize, p0: usize, n: usize) -> Vec<f32> {
        let ld = (hq + 2 * hkv) * hd;
        let mut proj = vec![0.0f32; n * ld];
        for row in 0..n {
            let pos = p0 + row;
            let base = row * ld;
            for h in 0..hq {
                for d in 0..hd {
                    let s = if (d + pos + h).is_multiple_of(3) {
                        1.0
                    } else {
                        -1.0
                    };
                    proj[base + h * hd + d] = s * (0.16 + 0.01 * ((d % 7) as f32));
                }
            }
            for kvh in 0..hkv {
                let k_off = base + hq * hd + kvh * hd;
                let v_off = k_off + hkv * hd;
                for d in 0..hd {
                    let angle = ((pos * 7 + kvh * 13 + d * 3) % 29) as f32 * 0.11;
                    proj[k_off + d] = 0.75 * angle.cos();
                    proj[v_off + d] = 0.55 * angle.sin() + if pos == 91 { 0.35 } else { 0.0 };
                }
            }
        }
        proj
    }

    fn read_sub64_f32(stream: &DeviceStream, buf: &DeviceBuffer, len: usize) -> Vec<f32> {
        let mut raw = vec![0u8; len * 4];
        buf.read_at(stream, 0, &mut raw).expect("read f32");
        raw.as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect()
    }

    fn sub64_q8_cfg<'a>(
        k_rows: &'a DeviceBuffer,
        v_rows: &'a DeviceBuffer,
        rows: usize,
        hkv: usize,
        hd: usize,
        exec: &'a StepDormantExecutor,
    ) -> Q8Attend<'a, Cuda> {
        let sc = plane_scales_offset(rows, hkv, hd);
        Q8Attend {
            k_rows,
            v_rows,
            k_format: KvFormat::INT8_G32,
            v_format: KvFormat::INT8_G32,
            k_hi_offset: 0,
            scales_offset: sc,
            k_sink_offset: 0,
            v_hi_offset: 0,
            v_scales_offset: sc,
            v_sink_offset: 0,
            kv_transform: KvTransformMeta::NONE,
            dormant: Some((exec, 0)),
            cow: None,
        }
    }

    #[test]
    fn dormant_bounded_plan_charges_one_hot_pool_per_session() {
        let spec = qwen36_plan_spec();
        let cfg = exact_dormant_cfg(1024, 2048, Some(8192), true);
        let inputs = DormantPhysicalInputs {
            host_avail_bytes: Some(32u64 << 30),
            nvme_fs_free_bytes: Some(128u64 << 30),
            prefill_chunk_rows: 256,
            device_kv_budget_bytes: None,
        };
        let one = plan_dormant_physical_backing(&spec, &cfg, true, 524_288, 1, inputs)
            .expect("one-session plan");
        let two = plan_dormant_physical_backing(&spec, &cfg, true, 524_288, 2, inputs)
            .expect("two-session plan");
        assert!(matches!(
            one.backing,
            DormantGpuBackingMode::BoundedHotPool { .. }
        ));
        assert!(matches!(
            two.backing,
            DormantGpuBackingMode::BoundedHotPool { .. }
        ));
        assert_eq!(one.sessions, 1);
        assert_eq!(two.sessions, 2);
        // Two funded pools plus the one transient pool pooled construction allocates.
        assert_eq!(two.gpu_kv_bytes, one.gpu_kv_bytes * 3);
        assert_eq!(
            two.gpu_total_bytes,
            one.gpu_total_bytes + one.gpu_kv_bytes * 2
        );
        // Sparse mode plans no pool for two sessions and keeps its dense charge.
        let mut sparse = cfg.clone();
        sparse.mode = DormantMode::Sparse;
        let sparse_two = plan_dormant_physical_backing(&spec, &sparse, true, 524_288, 2, inputs)
            .expect("sparse two-session plan");
        assert!(matches!(sparse_two.backing, DormantGpuBackingMode::Dense));
        assert_eq!(sparse_two.sessions, 2);
        assert_eq!(sparse_two.gpu_kv_bytes, sparse_two.logical_kv_bytes);

        // Every planned session is charged for the cold blocks its own part parks. A park budget
        // that holds the cold working set keeps the NVMe tier out of the comparison, so the
        // charge is pinned by the formula and not by the host's free tiers.
        let park_cfg = exact_dormant_cfg(1024, 65_536, None, true);
        let park_one = plan_dormant_physical_backing(&spec, &park_cfg, true, 524_288, 1, inputs)
            .expect("park one-session plan");
        assert!(park_one.required_cold_bytes > 0);
        let avail = inputs.host_avail_bytes;
        let charged_one = charge_cold_bytes_for_sessions(&spec, &park_cfg, park_one, 1, avail)
            .expect("one-session charge");
        assert_eq!(
            charged_one.required_cold_bytes,
            park_one.required_cold_bytes
        );
        let charged_two = charge_cold_bytes_for_sessions(&spec, &park_cfg, park_one, 2, avail)
            .expect("two-session charge");
        assert_eq!(
            charged_two.required_cold_bytes,
            park_one.required_cold_bytes * 2
        );
        assert_eq!(
            charged_two.host_park_commitment_bytes,
            (park_one.required_cold_bytes * 2).min(park_cfg.park_budget_bytes)
        );
        assert_eq!(
            charged_two.nvme_required_bytes,
            charged_two
                .required_cold_bytes
                .saturating_sub(park_one.effective_ram_cold_bytes)
        );
        // A park budget that admits one session refuses the scaled charge for two.
        let tight_cfg = exact_dormant_cfg(1024, 8192, None, true);
        let tight_one = plan_dormant_physical_backing(&spec, &tight_cfg, true, 524_288, 1, inputs)
            .expect("tight one-session plan");
        let refused = charge_cold_bytes_for_sessions(&spec, &tight_cfg, tight_one, 2, avail)
            .expect_err("scaled cold charge refusal");
        assert!(matches!(refused, EngError::MemoryPlan(_)));
    }

    #[test]
    fn dormant_startup_reserve_plans_a_pool_for_named_sessions() {
        let spec = qwen36_plan_spec();
        // A small cold working set that the RAM park holds keeps the measured NVMe tier out of
        // the comparison, so the pinned numbers are the charge and not the host's free tiers.
        let cfg = exact_dormant_cfg(256, 4096, None, true);
        let rows = 40_960;
        let one = dormant_startup_gpu_reserve_plan_with_cfg(&spec, &cfg, rows, 1, true, 256)
            .expect("one-session reserve plan")
            .expect("bounded reserve plan");
        let two = dormant_startup_gpu_reserve_plan_with_cfg(&spec, &cfg, rows, 2, true, 256)
            .expect("two-session reserve plan")
            .expect("bounded reserve plan");
        assert_eq!(one.sessions, 1);
        assert_eq!(two.sessions, 2);
        // Two funded pools plus the one transient pool pooled construction allocates.
        assert_eq!(two.gpu_kv_bytes, one.gpu_kv_bytes * 3);
        // Cold bytes, the host park commitment and the NVMe requirement follow the session count.
        assert!(one.required_cold_bytes > 0);
        assert_eq!(two.required_cold_bytes, one.required_cold_bytes * 2);
        assert_eq!(
            two.host_park_commitment_bytes,
            (one.required_cold_bytes * 2).min(cfg.park_budget_bytes)
        );
        assert_eq!(
            two.nvme_required_bytes,
            two.required_cold_bytes
                .saturating_sub(two.effective_ram_cold_bytes)
        );
        // An unnamed session count still reserves one pool, and charges every named session.
        let unnamed = dormant_startup_gpu_reserve_plan_with_cfg(&spec, &cfg, rows, 4, false, 256)
            .expect("unnamed reserve plan")
            .expect("bounded reserve plan");
        assert_eq!(unnamed.sessions, 1);
        assert_eq!(unnamed.required_cold_bytes, one.required_cold_bytes * 4);
    }

    fn plan_sub64_bounded(
        hq: usize,
        hkv: usize,
        hd: usize,
        cap: usize,
        max_chunk: usize,
        cfg: &DormantExecConfig,
    ) -> (DormantPhysicalPlan, usize) {
        use crate::family::kv_format::KvPlanePair;
        let bt = cfg.block_tokens;
        let spec = StepPlanSpec::from_parts(
            "sensenova",
            [0, 0, 0, 1],
            [hq, hkv, hd],
            false,
            (hd, [0; 4], 10_000.0, 1.0, cap),
        )
        .with_kv_pair(KvPlanePair::INT8_G32);
        let dp = plan_dormant_physical_backing(
            &spec,
            cfg,
            true,
            cap,
            1,
            DormantPhysicalInputs {
                host_avail_bytes: Some(256 * 1024 * 1024),
                nvme_fs_free_bytes: None,
                prefill_chunk_rows: max_chunk,
                device_kv_budget_bytes: None,
            },
        )
        .expect("physical plan");
        let hot_rows = match dp.backing {
            DormantGpuBackingMode::BoundedHotPool {
                hot_pool_rows,
                page_cells,
                ..
            } => {
                assert!(page_cells >= 64, "bt={bt} page_cells={page_cells}");
                assert!(
                    page_cells.is_multiple_of(64),
                    "bt={bt} page_cells={page_cells}"
                );
                assert!(
                    page_cells.is_multiple_of(bt),
                    "bt={bt} page_cells={page_cells}"
                );
                hot_pool_rows
            }
            other => panic!("bt={bt} expected BoundedHotPool, got {other:?}"),
        };
        (dp, hot_rows)
    }

    #[allow(clippy::too_many_arguments)]
    fn verify_sub64_exact_case(
        io: &StepIo<'_, Cuda>,
        dims: Dims,
        status_buf: &DeviceBuffer,
        bt: usize,
        cap: usize,
        total_tokens: usize,
        high: usize,
        low: usize,
        tag: u8,
    ) {
        let (ctx, stream) = (io.ctx, io.stream);
        let (hq, hkv, hd) = (dims.heads, dims.kv_heads, dims.head_dim);
        let ld = (hq + 2 * hkv) * hd;
        let (max_chunk, decode_steps) = (64usize, 4usize);
        let to_bytes =
            |xs: &[f32]| -> Vec<u8> { xs.iter().flat_map(|v| v.to_le_bytes()).collect() };
        let cfg_b = DormantExecConfig {
            mode: DormantMode::Exact,
            block_tokens: bt,
            sink_blocks: 1,
            recent_blocks: 2,
            low_watermark_blocks: low,
            high_watermark_blocks: high,
            compact_vram: true,
            park_budget_bytes: 64 * 1024 * 1024,
            ..DormantExecConfig::for_test()
        };
        let (dp, hot_rows) = plan_sub64_bounded(hq, hkv, hd, cap, max_chunk, &cfg_b);
        let cfg_d = DormantExecConfig {
            compact_vram: false,
            ..cfg_b.clone()
        };
        let ns = CausalChunkNamespace::from_spec(&CausalNamespaceSpec {
            model_digest: [tag; 32],
            tokenizer_digest: [0x22; 32],
            adapter_digest: [0x33; 32],
            rope_and_layout_digest: [0x44; 32],
            tenant_scope: [0; 32],
        });
        let exec_b = StepDormantExecutor::new_with_peer_pool_and_plan(
            ctx,
            1,
            hq,
            hkv,
            hd,
            cap,
            0,
            cfg_b,
            ns,
            None,
            Some(dp),
        )
        .expect("bounded exact exec");
        let exec_d =
            StepDormantExecutor::new_with_peer_pool(ctx, 1, hq, hkv, hd, cap, 0, cfg_d, ns, None)
                .expect("dense exact exec");
        let atoms: Vec<SequenceAtom> = (0..(total_tokens + decode_steps) as u32)
            .map(|t| SequenceAtom::TokenId(7000 + t))
            .collect();
        exec_b.write_chain_atoms(0, &atoms).expect("atoms");

        let (pb_b, pb_d) = (
            plane_bytes(hot_rows, hkv, hd, true),
            plane_bytes(cap, hkv, hd, true),
        );
        let k_b = ctx.allocate(pb_b).expect("kb");
        let v_b = ctx.allocate(pb_b).expect("vb");
        let k_d = ctx.allocate(pb_d).expect("kd");
        let v_d = ctx.allocate(pb_d).expect("vd");
        k_b.zero_at(stream, 0, pb_b).expect("zkb");
        v_b.zero_at(stream, 0, pb_b).expect("zvb");
        k_d.zero_at(stream, 0, pb_d).expect("zkd");
        v_d.zero_at(stream, 0, pb_d).expect("zvd");

        let k_rows = ctx.allocate(max_chunk * hkv * hd * 4).expect("k_rows");
        let v_rows = ctx.allocate(max_chunk * hkv * hd * 4).expect("v_rows");
        let query = ctx.allocate(max_chunk * hq * hd * 4).expect("query");
        let out_b = ctx.allocate(max_chunk * hq * hd * 4).expect("out_b");
        let out_d = ctx.allocate(max_chunk * hq * hd * 4).expect("out_d");
        let part_bytes = attn_q8_part_bytes_for(max_chunk, hq, hd, PAGED_SPLITS)
            .expect("q8 part")
            .max(CPF_ATTN_PART_CAP);
        let part = ctx.allocate(part_bytes).expect("part");
        let cache_b = Cache {
            slot: 0,
            k: &k_b,
            v: &v_b,
            rows: hot_rows,
            window: None,
            ring: 0,
        };
        let cache_d = Cache {
            slot: 0,
            k: &k_d,
            v: &v_d,
            rows: cap,
            window: None,
            ring: 0,
        };
        let q8_b = sub64_q8_cfg(&k_rows, &v_rows, hot_rows, hkv, hd, &exec_b);
        let q8_d = sub64_q8_cfg(&k_rows, &v_rows, cap, hkv, hd, &exec_d);

        let mut p0 = 0usize;
        while p0 < total_tokens {
            let n = (total_tokens - p0).min(max_chunk);
            let proj = ctx
                .upload(&to_bytes(&make_sub64_test_proj(hq, hkv, hd, p0, n)))
                .expect("proj");
            exec_b
                .rotary_chunk_bounded(
                    io,
                    dims,
                    cache_b,
                    q8_b,
                    ld,
                    n,
                    p0,
                    false,
                    proj.range(0, n * ld * 4).expect("pr"),
                    None,
                    None,
                    query.range(0, n * hq * hd * 4).expect("qr"),
                    &part,
                    out_b.range(0, n * hq * hd * 4).expect("ob"),
                    82,
                )
                .expect("bounded prefill");
            exec_b
                .note_prefill_chunk(p0, n)
                .expect("note_prefill_chunk");
            {
                use crate::family::step::rows::Device as _;
                Cuda::rotary_attend(
                    io,
                    dims,
                    cache_d,
                    Some(q8_d),
                    ld,
                    n,
                    attend::At::Chunk { p0, sm_count: 82 },
                    false,
                    proj.range(0, n * ld * 4).expect("prd"),
                    None,
                    None,
                    None,
                    query.range(0, n * hq * hd * 4).expect("qrd"),
                    &part,
                    out_d.range(0, n * hq * hd * 4).expect("od"),
                )
                .expect("dense prefill");
            }
            exec_d
                .note_prefill_chunk(p0, n)
                .expect("note_prefill_chunk");
            if p0 + n == total_tokens {
                stream.synchronize().expect("sync tail");
                let gb = read_sub64_f32(stream, &out_b, n * hq * hd);
                let gd = read_sub64_f32(stream, &out_d, n * hq * hd);
                for (i, (&vb, &vd)) in gb.iter().zip(gd.iter()).enumerate() {
                    assert!(vb.is_finite(), "bt={bt} non-finite tail at {i}");
                    let diff = (vb - vd).abs();
                    assert!(diff <= 3e-3, "bt={bt} tail diff={diff} at {i}");
                }
            }
            p0 += n;
        }
        for step in 0..decode_steps {
            let pos = total_tokens + step;
            let pos_buf = ctx.upload(&(pos as i32).to_le_bytes()).expect("pos");
            let kv_len_buf = ctx
                .upload(&((pos + 1) as i32).to_le_bytes())
                .expect("kv_len");
            let proj = ctx
                .upload(&to_bytes(&make_sub64_test_proj(hq, hkv, hd, pos, 1)))
                .expect("dec proj");
            for (exec, cache, q8, out) in [
                (&exec_b, cache_b, q8_b, &out_b),
                (&exec_d, cache_d, q8_d, &out_d),
            ] {
                exec.rotary_row(
                    io,
                    dims,
                    cache,
                    q8,
                    ld,
                    1,
                    pos,
                    false,
                    proj.range(0, ld * 4).expect("pr"),
                    None,
                    None,
                    query.range(0, hq * hd * 4).expect("qr"),
                    &part,
                    out.range(0, hq * hd * 4).expect("out"),
                    pos_buf.range(0, 4).expect("pos_r"),
                    kv_len_buf.range(0, 4).expect("kv_r"),
                    status_buf.range(0, 4).expect("st_r"),
                )
                .expect("decode row");
                exec.note_prefill_chunk(pos, 1).expect("note_prefill_chunk");
            }
            stream.synchronize().expect("sync dec");
            let gb = read_sub64_f32(stream, &out_b, hq * hd);
            let gd = read_sub64_f32(stream, &out_d, hq * hd);
            for (i, (&vb, &vd)) in gb.iter().zip(gd.iter()).enumerate() {
                assert!(vb.is_finite(), "bt={bt} non-finite dec step={step} at {i}");
                let diff = (vb - vd).abs();
                assert!(diff <= 3e-3, "bt={bt} dec step={step} diff={diff} at {i}");
            }
        }
        assert!(
            exec_b.telemetry.borrow().blocks_demoted > 0,
            "bt={bt} exact mode must demote cold blocks"
        );
    }

    fn verify_sub64_sparse_case(
        io: &StepIo<'_, Cuda>,
        dims: Dims,
        status_buf: &DeviceBuffer,
        bt: usize,
        high: usize,
        low: usize,
        tag: u8,
    ) {
        let (ctx, stream) = (io.ctx, io.stream);
        let (hq, hkv, hd) = (dims.heads, dims.kv_heads, dims.head_dim);
        let ld = (hq + 2 * hkv) * hd;
        let (cap, total_tokens, max_chunk, decode_steps) = (512usize, 320usize, 64usize, 4usize);
        let to_bytes =
            |xs: &[f32]| -> Vec<u8> { xs.iter().flat_map(|v| v.to_le_bytes()).collect() };
        let cfg_s = DormantExecConfig {
            mode: DormantMode::Sparse,
            block_tokens: bt,
            sink_blocks: 1,
            recent_blocks: 2,
            low_watermark_blocks: low,
            high_watermark_blocks: high,
            top_k: 64,
            min_top_k: 32,
            max_top_k: 128,
            sink: 16,
            recent: 32,
            adaptive_every: 2,
            compact_vram: true,
            park_budget_bytes: 64 * 1024 * 1024,
            ..DormantExecConfig::for_test()
        };
        let (dp, hot_rows) = plan_sub64_bounded(hq, hkv, hd, cap, max_chunk, &cfg_s);
        let ns = CausalChunkNamespace::from_spec(&CausalNamespaceSpec {
            model_digest: [tag; 32],
            tokenizer_digest: [0x22; 32],
            adapter_digest: [0x33; 32],
            rope_and_layout_digest: [0x44; 32],
            tenant_scope: [0; 32],
        });
        let exec_s = StepDormantExecutor::new_with_peer_pool_and_plan(
            ctx,
            1,
            hq,
            hkv,
            hd,
            cap,
            0,
            cfg_s,
            ns,
            None,
            Some(dp),
        )
        .expect("bounded sparse exec");
        let atoms: Vec<SequenceAtom> = (0..(total_tokens + decode_steps) as u32)
            .map(|t| SequenceAtom::TokenId(9000 + t))
            .collect();
        exec_s.write_chain_atoms(0, &atoms).expect("sparse atoms");
        let pb = plane_bytes(hot_rows, hkv, hd, true);
        let k_s = ctx.allocate(pb).expect("ks");
        let v_s = ctx.allocate(pb).expect("vs");
        k_s.zero_at(stream, 0, pb).expect("zks");
        v_s.zero_at(stream, 0, pb).expect("zvs");
        let k_rows = ctx.allocate(max_chunk * hkv * hd * 4).expect("k_rows");
        let v_rows = ctx.allocate(max_chunk * hkv * hd * 4).expect("v_rows");
        let query = ctx.allocate(max_chunk * hq * hd * 4).expect("query");
        let out_s = ctx.allocate(max_chunk * hq * hd * 4).expect("out_s");
        let part_bytes = attn_q8_part_bytes_for(max_chunk, hq, hd, PAGED_SPLITS)
            .expect("q8 part")
            .max(CPF_ATTN_PART_CAP);
        let part = ctx.allocate(part_bytes).expect("part");
        let cache_s = Cache {
            slot: 0,
            k: &k_s,
            v: &v_s,
            rows: hot_rows,
            window: None,
            ring: 0,
        };
        let q8_s = sub64_q8_cfg(&k_rows, &v_rows, hot_rows, hkv, hd, &exec_s);
        let mut p0 = 0usize;
        while p0 < total_tokens {
            let n = (total_tokens - p0).min(max_chunk);
            let proj = ctx
                .upload(&to_bytes(&make_sub64_test_proj(hq, hkv, hd, p0, n)))
                .expect("proj");
            exec_s
                .rotary_chunk_bounded(
                    io,
                    dims,
                    cache_s,
                    q8_s,
                    ld,
                    n,
                    p0,
                    false,
                    proj.range(0, n * ld * 4).expect("pr"),
                    None,
                    None,
                    query.range(0, n * hq * hd * 4).expect("qr"),
                    &part,
                    out_s.range(0, n * hq * hd * 4).expect("os"),
                    82,
                )
                .expect("sparse prefill");
            exec_s
                .note_prefill_chunk(p0, n)
                .expect("note_prefill_chunk");
            p0 += n;
        }
        for step in 0..decode_steps {
            let pos = total_tokens + step;
            let pos_buf = ctx.upload(&(pos as i32).to_le_bytes()).expect("pos");
            let kv_len_buf = ctx
                .upload(&((pos + 1) as i32).to_le_bytes())
                .expect("kv_len");
            let proj = ctx
                .upload(&to_bytes(&make_sub64_test_proj(hq, hkv, hd, pos, 1)))
                .expect("dec proj");
            exec_s
                .rotary_row(
                    io,
                    dims,
                    cache_s,
                    q8_s,
                    ld,
                    1,
                    pos,
                    false,
                    proj.range(0, ld * 4).expect("pr"),
                    None,
                    None,
                    query.range(0, hq * hd * 4).expect("qr"),
                    &part,
                    out_s.range(0, hq * hd * 4).expect("os"),
                    pos_buf.range(0, 4).expect("pos_r"),
                    kv_len_buf.range(0, 4).expect("kv_r"),
                    status_buf.range(0, 4).expect("st_r"),
                )
                .expect("sparse decode");
            exec_s
                .note_prefill_chunk(pos, 1)
                .expect("note_prefill_chunk");
            stream.synchronize().expect("sync sparse dec");
            let out = read_sub64_f32(stream, &out_s, hq * hd);
            assert!(
                out.iter().all(|v| v.is_finite()),
                "sparse bt={bt} non-finite dec step={step}"
            );
        }
        assert!(
            exec_s.telemetry.borrow().blocks_demoted > 0,
            "sparse bt={bt} must demote cold blocks"
        );
    }

    #[test]
    fn bounded_sub64_block_tokens_exact_and_sparse_parity() {
        use crate::family::project::cuda::CudaWeights;

        if !crate::kernels::cuda::device_present(
            "dormant_exec::bounded_sub64_block_tokens_exact_and_sparse_parity",
        ) {
            return;
        }
        let ctx = CudaContext::new().expect("cuda ctx");
        let stream = ctx.stream().expect("cuda stream");
        let empty_weights = CudaWeights::from_weights(Vec::new()).expect("empty weights");
        let dummy = ctx.allocate(4096).expect("dummy scratch");
        let io: StepIo<'_, Cuda> = StepIo {
            family: "sub64_bounded_test",
            ctx: &ctx,
            stream: &stream,
            weights: &empty_weights,
            derived: None,
            product_q8: &dummy,
            fixup: &dummy,
            exact: false,
        };
        let dims = Dims {
            heads: 8,
            kv_heads: 2,
            head_dim: 256,
            scale: (256.0f32).sqrt().recip(),
            eps: 1e-6,
            rot_dims: 0,
            freq_base: 10_000.0,
            row_splits: 1,
        };
        let status_buf = ctx.upload(&0i32.to_le_bytes()).expect("status");

        for (bt, cap, total_tokens, high, low, tag) in [
            (16usize, 512usize, 320usize, 8usize, 6usize, 0x31u8),
            (32usize, 512usize, 320usize, 6usize, 5usize, 0x32u8),
            (64usize, 1024usize, 576usize, 6usize, 5usize, 0x33u8),
        ] {
            verify_sub64_exact_case(
                &io,
                dims,
                &status_buf,
                bt,
                cap,
                total_tokens,
                high,
                low,
                tag,
            );
        }
        for (bt, high, low, tag) in [
            (16usize, 8usize, 6usize, 0x41u8),
            (32usize, 6usize, 5usize, 0x42u8),
        ] {
            verify_sub64_sparse_case(&io, dims, &status_buf, bt, high, low, tag);
        }
    }

    #[test]
    fn single_plane_latent_kv_layout_and_fail_closed_checks() {
        use crate::family::kv_format::{KvFormat, KvPlanePair};
        let base = StepPlanSpec::from_parts(
            "latent_test",
            [18, 15_360, 16 * 128 * 128, 7],
            [40, 1, 576],
            true,
            (64, [0; 4], 10_000.0, 1.0, 262_144),
        )
        .with_single_plane_kv();
        assert!(!base.q8_kv().unwrap());
        assert!(!base.is_int8_g32_kv().expect("single-plane int8 check"));
        assert_eq!(base.resolved_kv_pair().unwrap(), KvPlanePair::F16);
        let layout = base.state_layout(32, false).expect("single-plane layout");
        assert_eq!(layout.attention().len(), 7);
        for v in layout.attention() {
            assert!(v.is_single_plane());
            assert_eq!(v.k_format, KvFormat::F16);
        }
        assert_eq!(layout.kv_bytes_per_position().unwrap(), 7 * 576 * 2);
        assert!(matches!(
            base.state_layout(32, true),
            Err(EngError::BadRequest(_))
        ));
        assert!(matches!(
            base.clone()
                .with_kv_pair(KvPlanePair::INT8_G32)
                .state_layout(32, false),
            Err(EngError::BadRequest(_))
        ));
        assert!(matches!(
            base.check_dormant_topology_support(),
            Err(EngError::BadRequest(_))
        ));
        let idx = QsaIndexerSpec::with_format(
            64,
            128,
            crate::family::step::layout::QsaIndexFormat::Int8G32,
        )
        .unwrap();
        assert!(matches!(
            base.clone().with_indexer(idx).state_layout(32, false),
            Err(EngError::BadRequest(_))
        ));
        assert!(matches!(
            base.clone()
                .with_sliding_per_slot(vec![None; 7])
                .unwrap()
                .state_layout(32, false),
            Err(EngError::BadRequest(_))
        ));
        assert!(matches!(
            base.clone()
                .with_visit_kv_pairs(vec![KvPlanePair::F16; 7])
                .unwrap()
                .state_layout(32, false),
            Err(EngError::BadRequest(_))
        ));
    }

    #[test]
    fn sparse_indexed_step_geometry_accepts_non_rotary_gqa_ratio() {
        let base = StepPlanSpec::from_parts(
            "sparse_test",
            [36, 10_240, 48 * 128 * 128, 12],
            [24, 2, 256],
            false,
            (64, [0; 4], 10_000_000.0, 1.0, 262_144),
        );
        let dims = [128, 128, 4, 2560, 512, 16];
        let err = check_step_state_geometry(&base, dims)
            .expect_err("dense rotary G=12 must still be rejected");
        assert!(matches!(err, EngError::BadRequest(msg) if msg.contains("4 or 8")));

        let idx = QsaIndexerSpec::with_format(
            64,
            128,
            crate::family::step::layout::QsaIndexFormat::Int8G32,
        )
        .unwrap();
        let sparse = base.with_indexer(idx);
        check_step_state_geometry(&sparse, dims)
            .expect("sparse indexed G=12 must pass delta/MLP geometry check");

        let bad_delta = [64, 128, 4, 2560, 512, 16];
        assert!(matches!(
            check_step_state_geometry(&sparse, bad_delta),
            Err(EngError::BadRequest(_))
        ));
    }

    #[test]
    fn delta_product_and_mamba_skip_pinned_recurrent_geometry() {
        let base = StepPlanSpec::from_parts(
            "test_geom_gate",
            [1, 1, 1, 1],
            [16, 2, 256],
            false,
            (64, [0; 4], 10_000.0, 1.0, 4_096),
        );
        assert!(uses_pinned_recurrent_geometry(&base));
        assert!(!uses_pinned_recurrent_geometry(
            &base.clone().with_recurrent_kind(RecurrentKind::Mamba)
        ));
        assert!(!uses_pinned_recurrent_geometry(
            &base
                .clone()
                .with_recurrent_kind(RecurrentKind::DeltaProduct)
        ));
        let no_delta = StepPlanSpec::from_parts(
            "test_geom_gate",
            [0, 0, 0, 1],
            [16, 2, 256],
            false,
            (64, [0; 4], 10_000.0, 1.0, 4_096),
        );
        assert!(!uses_pinned_recurrent_geometry(&no_delta));
    }

    #[test]
    fn kv_format_label_distinguishes_f32_f16_int8_and_packed() {
        use crate::family::kv_format::{KvFormat, KvPlanePair, KvTransformMeta};
        let base = StepPlanSpec::from_parts(
            "test_kv_label",
            [0, 0, 0, 1],
            [16, 1, 128],
            false,
            (0, [0; 4], 10_000.0, 1.0, 4_096),
        );
        let f32_pair = KvPlanePair::uniform(KvFormat::F32, KvTransformMeta::NONE);
        assert_eq!(
            base.clone().with_kv_pair(f32_pair).kv_format_label(false),
            "f32"
        );
        assert_eq!(
            base.clone()
                .with_kv_pair(KvPlanePair::F16)
                .kv_format_label(false),
            "f16"
        );
        assert_eq!(
            base.clone()
                .with_kv_pair(KvPlanePair::INT8_G32)
                .kv_format_label(true),
            "int8-g32"
        );
        let packed = KvPlanePair {
            k: KvFormat::INT8_G32,
            v: KvFormat::F16,
            transform: KvTransformMeta::NONE,
        };
        assert_eq!(
            base.with_kv_pair(packed).kv_format_label(true),
            packed.spec_tag()
        );
    }

    #[test]
    fn check_kv_experimental_with_covers_explicit_default_f16_q8_and_indexer() {
        use crate::family::kv_format::KvPlanePair;

        let make = |q8_default_on: bool| {
            StepPlanSpec::from_parts(
                "kv_exp_test",
                [0, 0, 0, 4],
                [32, 2, 128],
                q8_default_on,
                (0, [0; 4], 10_000.0, 1.0, 4096),
            )
        };
        let f16 = KvPlanePair::F16;
        let q8 = KvPlanePair::INT8_G32;
        let explicit_q8 = make(false).with_kv_pair(q8);
        assert!(explicit_q8.check_kv_experimental_with(false).is_ok());

        let qualified_q8 = make(true);
        assert!(qualified_q8.check_kv_experimental_with(false).is_ok());

        let f16_spec = make(false).with_kv_pair(f16);
        assert!(f16_spec.check_kv_experimental_with(false).is_ok());

        // Direct env-free check mirrors the unqualified Q8 branch inside check_kv_experimental_with.
        let unqualified = make(false);
        assert!(
            crate::family::step::check_spec_kv_experimental(
                unqualified.kv_pair,
                unqualified.q8_default_on,
                q8,
                false
            )
            .is_err()
        );
        assert!(
            crate::family::step::check_spec_kv_experimental(
                unqualified.kv_pair,
                unqualified.q8_default_on,
                q8,
                true
            )
            .is_ok()
        );

        let idx = QsaIndexerSpec::with_format(
            64,
            128,
            crate::family::step::layout::QsaIndexFormat::Int8G32,
        )
        .unwrap();
        let indexed = make(false).with_indexer(idx);
        assert!(indexed.check_kv_experimental_with(false).is_ok());
    }

    fn mapping_spec(capacity_rows: usize, hot_pool_blocks: Option<usize>) -> SessionTableSpec {
        SessionTableSpec {
            capacity_rows,
            block_tokens: 16,
            hot_pool_blocks,
            heads_kv: 2,
            head_dim: 128,
            n_slots: 2,
        }
    }

    fn mapping_phys(mapping: &SessionMapping, block: usize) -> Option<usize> {
        mapping
            .compact
            .as_ref()
            .and_then(|slots| slots[0].phys_of(block))
    }

    #[test]
    fn two_sessions_keep_disjoint_compact_tables() {
        let spec = mapping_spec(4096, Some(8));
        let mut active = SessionMapping {
            compact: session_compact_tables(&spec),
            reuse: Vec::new(),
            logical_rows: spec.capacity_rows,
        };
        let mut incoming = SessionMapping {
            compact: session_compact_tables(&spec),
            reuse: Vec::new(),
            logical_rows: spec.capacity_rows,
        };
        // The two sessions claim their first logical blocks in different orders, so the same
        // logical block lands on a different physical block in each table.
        let active_first = active.compact.as_mut().expect("active table")[0]
            .alloc_phys(0)
            .expect("active phys");
        let active_second = active.compact.as_mut().expect("active table")[0]
            .alloc_phys(1)
            .expect("active phys");
        let incoming_first = incoming.compact.as_mut().expect("incoming table")[0]
            .alloc_phys(1)
            .expect("incoming phys");
        assert_eq!(active_first, incoming_first);
        assert_ne!(active_second, incoming_first);
        let active_block1 = mapping_phys(&active, 1);

        let parked = active.swap_with(incoming);
        // The installed table is the incoming session's, and allocating through it cannot reach the
        // parked table.
        assert_eq!(mapping_phys(&active, 1), Some(incoming_first));
        assert_eq!(mapping_phys(&parked, 1), active_block1);
        let installed = active.compact.as_mut().expect("installed table");
        let _ = installed[0].alloc_phys(5);
        assert_eq!(mapping_phys(&parked, 1), active_block1);
        assert_eq!(mapping_phys(&parked, 5), None);

        // Switching back restores the outgoing session's table with its own mapping.
        let _ = active.swap_with(parked);
        assert_eq!(mapping_phys(&active, 1), active_block1);
        assert_eq!(mapping_phys(&active, 5), None);
    }

    #[test]
    fn session_switch_settles_behind_the_fence_and_latches_a_failed_settle() {
        if !crate::kernels::cuda::device_present(
            "dormant_exec::session_switch_settles_behind_the_fence_and_latches_a_failed_settle",
        ) {
            return;
        }
        const BT: usize = 64;
        const HOT_BLOCKS: usize = 8;
        const HOT_ROWS: usize = HOT_BLOCKS * BT;
        const CAP: usize = 1024;
        // GQA 16 at head dim 128: a geometry the q8 paged decode accepts. The bounded executor
        // checks it at construction, and this test is about the session switch, not attention.
        const HQ: usize = 32;
        const HKV: usize = 2;
        const HD: usize = 128;
        let ctx = CudaContext::new().expect("cuda ctx");
        let stream = ctx.stream().expect("cuda stream");
        let ns = CausalChunkNamespace::from_spec(&CausalNamespaceSpec {
            model_digest: [0x31; 32],
            tokenizer_digest: [0x32; 32],
            adapter_digest: [0x33; 32],
            rope_and_layout_digest: [0x34; 32],
            tenant_scope: [0; 32],
        });
        let cfg = DormantExecConfig {
            mode: DormantMode::Exact,
            block_tokens: BT,
            sink_blocks: 1,
            recent_blocks: 1,
            low_watermark_blocks: 4,
            high_watermark_blocks: 6,
            compact_vram: true,
            park_budget_bytes: 64 * 1024 * 1024,
            ..DormantExecConfig::for_test()
        };
        let dp = DormantPhysicalPlan {
            logical_rows: CAP,
            logical_blocks: CAP.div_ceil(BT),
            logical_kv_bytes: 0,
            backing: DormantGpuBackingMode::BoundedHotPool {
                hot_pool_blocks: HOT_BLOCKS,
                hot_pool_rows: HOT_ROWS,
                page_cells: BT,
                wave_q_batch: 1,
            },
            gpu_kv_bytes: 0,
            gpu_recall_working_set_bytes: 0,
            gpu_simultaneous_bytes: 0,
            gpu_sparse_bytes: 0,
            gpu_total_bytes: 0,
            host_pinned_staging_bytes: 0,
            host_park_commitment_bytes: 0,
            required_cold_bytes: 0,
            effective_ram_cold_bytes: 0,
            nvme_required_bytes: 0,
            nvme_usable_bytes: 0,
            device_kv_budget_bytes: None,
            sessions: 2,
        };
        let exec = Rc::new(
            StepDormantExecutor::new_with_peer_pool_and_plan(
                &ctx,
                1,
                HQ,
                HKV,
                HD,
                CAP,
                0,
                cfg,
                ns,
                None,
                Some(dp),
            )
            .expect("bounded exec"),
        );
        let guard_a = exec.new_session_guard().expect("session a");
        let guard_b = exec.new_session_guard().expect("session b");
        let (a_id, b_id) = (guard_a.session_id(), guard_b.session_id());
        assert_ne!(a_id, b_id, "the two guards name two sessions");

        // Install session a, then give the two sessions different tables by claiming their first
        // logical blocks in different orders, exactly as the host mapping test does.
        exec.select_session(a_id, &stream)
            .expect("install session a");
        let (a0, a1) = {
            let mut active = exec.compact.borrow_mut();
            let slots = active.as_mut().expect("bounded compact table");
            let a0 = slots[0].alloc_phys(0).expect("session a block 0");
            let a1 = slots[0].alloc_phys(1).expect("session a block 1");
            (a0, a1)
        };
        let b1 = {
            let mut sessions = exec.exec_sessions.borrow_mut();
            let parked = sessions.get_mut(&b_id).expect("parked session b");
            parked.compact.as_mut().expect("parked table b")[0]
                .alloc_phys(1)
                .expect("session b block 1")
        };
        assert_ne!(
            a1, b1,
            "the two sessions must map logical block 1 to different physical blocks"
        );

        // Arm 1: a switch with the staging marked in use settles behind the switch fence.
        let bounded = exec.bounded.as_ref().expect("bounded staging");
        bounded.stage_in_use.set([true, false]);
        let waits_before = exec.test_switch_fence_waits();
        exec.select_session(b_id, &stream)
            .expect("switch to session b");
        assert_eq!(
            exec.active_session_id(),
            b_id,
            "the incoming session is active"
        );
        assert_eq!(
            exec.test_switch_fence_waits(),
            waits_before + 1,
            "the staging copy stream waits on the session-switch fence before it is released"
        );
        assert_eq!(
            bounded.stage_in_use.get(),
            [false, false],
            "the settle clears the staging slots only after the fence"
        );
        {
            let active = exec.compact.borrow();
            let slots = active.as_ref().expect("installed table b");
            assert_eq!(
                slots[0].phys_of(1),
                Some(b1),
                "the active table is session b's"
            );
            assert_eq!(slots[0].phys_of(0), None, "session b never claimed block 0");
        }
        {
            let sessions = exec.exec_sessions.borrow();
            let parked = sessions.get(&a_id).expect("parked session a");
            let slots = parked.compact.as_ref().expect("parked table a");
            assert_eq!(
                slots[0].phys_of(0),
                Some(a0),
                "the outgoing table is parked unchanged"
            );
            assert_eq!(
                slots[0].phys_of(1),
                Some(a1),
                "the outgoing table is parked unchanged"
            );
        }

        // Arm 2: a failed settle fails the switch, latches, and leaves session b installed.
        exec.test_arm_fail_next_drain("first");
        let first = exec
            .select_session(a_id, &stream)
            .expect_err("a failed settle must fail the switch");
        assert_eq!(
            exec.active_session_id(),
            b_id,
            "a failed settle leaves the previous session installed"
        );
        {
            let active = exec.compact.borrow();
            assert_eq!(
                active.as_ref().expect("installed table b")[0].phys_of(1),
                Some(b1),
                "a failed settle leaves the previous session's table installed"
            );
        }
        let latched = exec.check_latched().expect_err("the latch holds the fault");
        assert_eq!(latched, first, "the latch holds the settle's error");
        let later = exec
            .select_session(a_id, &stream)
            .expect_err("a latched executor refuses a later switch");
        assert_eq!(
            later, first,
            "a later entry point reports the latched fault"
        );

        // A second failure must not replace the first error in the latch.
        exec.test_arm_fail_next_drain("second");
        let second = exec
            .settle_for_session_switch(&stream)
            .expect_err("the armed drain fails again");
        assert_ne!(second, first, "the second failure is a distinct error");
        assert_eq!(
            exec.check_latched().expect_err("latch kept"),
            first,
            "the latch keeps the first fault"
        );

        drop(guard_a);
        drop(guard_b);
    }

    #[test]
    fn parked_table_size_follows_executor_capacity() {
        let small = session_compact_tables(&mapping_spec(4096, Some(8))).expect("bounded table");
        let large = session_compact_tables(&mapping_spec(8192, Some(8))).expect("bounded table");
        let no_pool = session_compact_tables(&mapping_spec(4096, None));
        assert_eq!(small.len(), 2);
        assert_eq!(large.len(), 2);
        for slot in &small {
            assert_eq!(slot.logical_to_phys.len(), 4096usize.div_ceil(16));
        }
        for slot in &large {
            assert_eq!(slot.logical_to_phys.len(), 8192usize.div_ceil(16));
        }
        assert!(no_pool.is_none());
    }

    /// The spec of the namespace isolation test, under `tenant`.
    fn namespace_test_spec(tenant: u8) -> StepPlanSpec {
        let mut spec = StepPlanSpec::with_geometry(
            "qwen",
            2,
            256,
            256,
            2,
            16,
            2,
            256,
            true,
            (64, [11, 11, 10, 0], 1_000_000.0, 1.0, 32768),
        );
        spec.tokenizer_digest = [0xAA; 32];
        spec.tenant_scope = [tenant; 32];
        spec
    }

    /// An executor on `ctx` under the namespace of `spec`, with no peer pool.
    fn namespace_test_executor(
        ctx: &CudaContext,
        spec: &StepPlanSpec,
        config: DormantExecConfig,
    ) -> StepDormantExecutor {
        StepDormantExecutor::new_with_peer_pool(
            ctx,
            spec.attend_slots,
            spec.heads_q,
            spec.heads_kv,
            spec.head_dim,
            1024,
            spec.delta_slots,
            config,
            spec.causal_namespace(128),
            None,
        )
        .expect("executor under the namespace")
    }

    #[test]
    fn set_namespace_asks_the_latch_after_its_no_op_return() {
        if !crate::kernels::cuda::device_present(
            "dormant_exec::set_namespace_asks_the_latch_after_its_no_op_return",
        ) {
            return;
        }
        let ctx = CudaContext::new().expect("primary context");
        let spec_a = namespace_test_spec(0x01);
        let ns_a = spec_a.causal_namespace(128);
        let ns_b = namespace_test_spec(0x02).causal_namespace(128);
        assert_ne!(ns_a, ns_b);
        let exec = namespace_test_executor(&ctx, &spec_a, test_dormant_config(None));
        exec.set_namespace(ns_b)
            .expect("an executor that latched nothing takes a new namespace");
        assert_eq!(exec.prefix_chain.borrow().namespace(), ns_b);
        exec.set_namespace(ns_a).expect("switching back");
        exec.test_latch("namespace switch");
        let err = exec
            .set_namespace(ns_b)
            .expect_err("a latched executor takes no new namespace");
        assert!(format!("{err:?}").contains("namespace switch"), "{err:?}");
        assert_eq!(exec.prefix_chain.borrow().namespace(), ns_a);
        exec.set_namespace(ns_a)
            .expect("a call that changes nothing stays permitted");
    }

    #[test]
    fn note_prefill_chunk_asks_the_latch() {
        if !crate::kernels::cuda::device_present("dormant_exec::note_prefill_chunk_asks_the_latch")
        {
            return;
        }
        let ctx = CudaContext::new().expect("primary context");
        let spec = namespace_test_spec(0x01);
        let sparse = DormantExecConfig {
            mode: DormantMode::Sparse,
            ..test_dormant_config(None)
        };
        let exec = namespace_test_executor(&ctx, &spec, sparse);
        let covers = |keys: usize| exec.sparse.as_ref().is_some_and(|s| s.sketch_covers(keys));
        assert!(!covers(8));
        exec.note_prefill_chunk(0, 8)
            .expect("an executor that latched nothing records the chunk");
        assert!(covers(8), "the recorded chunk advanced the sketch prefix");
        exec.test_latch("prefill chunk");
        // A chunk that starts at the prefix would advance it to 16 if it were recorded.
        let err = exec
            .note_prefill_chunk(8, 8)
            .expect_err("a latched executor records no chunk counter");
        assert!(format!("{err:?}").contains("prefill chunk"), "{err:?}");
        assert!(!covers(16), "the refused chunk advanced nothing");
    }

    #[test]
    fn reset_running_asks_the_latch() {
        if !crate::kernels::cuda::device_present("dormant_exec::reset_running_asks_the_latch") {
            return;
        }
        let ctx = CudaContext::new().expect("primary context");
        let spec = namespace_test_spec(0x01);
        let config = test_dormant_config(None);
        let control = namespace_test_executor(&ctx, &spec, config.clone());
        assert!(!control.pending_running_reset.get());
        control
            .reset_running()
            .expect("an executor that latched nothing starts a new sequence");
        assert!(
            control.pending_running_reset.get(),
            "the call set the pending-reset marker"
        );
        let exec = namespace_test_executor(&ctx, &spec, config);
        exec.test_latch("reset running");
        let err = exec
            .reset_running()
            .expect_err("a latched executor starts no new sequence");
        assert!(format!("{err:?}").contains("reset running"), "{err:?}");
        assert!(
            !exec.pending_running_reset.get(),
            "the refused call set no pending-reset marker"
        );
    }
}
