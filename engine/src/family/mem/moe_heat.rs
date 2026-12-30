//! Model-agnostic routed-MoE working-set heat tracker, epoch-level controller, and causal
//! demand-reloading shadow cache.
//!
//! Opt-in via `FIFI_MOE_HEAT_TELEMETRY` (default off):
//! - `1` / `exact`: exact per-step shadow simulator. This diagnostic mode disables decode
//!   CUDA Graphs.
//! - `gpu` / `epoch`: low-overhead GPU-resident monotonic-`u32` counters with stream-ordered
//!   double-buffered async epoch handoff. This mode keeps decode CUDA Graphs active with zero
//!   per-layer syncs.
//! - `compare` / `dual`: runs the exact per-step shadow simulator side-by-side with the epoch
//!   controller at the same epoch cadence. It measures cold-set overlap, false-cold rate,
//!   and extra PCIe traffic from epoch-level disagreements.

use crate::EngError;
use crate::family::cell_pool::CELL_GRANULE;

/// Shadow eviction fractions evaluated simultaneously (in percent of routed experts per layer).
pub(crate) const SHADOW_EVICT_PCTS: [u8; 4] = [5, 10, 15, 20];

/// Default effective pinned H2D PCIe transfer rate (GB/s) for projected reload latency.
pub(crate) const DEFAULT_PCIE_GB_S: f64 = 16.0;

/// Default staging buffer + eviction metadata reserve (MiB) deducted from gross evicted bytes.
pub(crate) const DEFAULT_STAGING_RESERVE_MIB: u64 = 64;

/// Default decode steps between GPU counter epoch snapshots (and compare-mode epoch flushes).
pub(crate) const DEFAULT_EPOCH_STEPS: usize = 16;

/// Default per-epoch recency decay factor for [`MoeHeatEpochTracker`] (~100-token half-life at
/// 16 steps/epoch, matching per-step `0.95`–`0.99` decay).
pub(crate) const DEFAULT_EPOCH_EMA_DECAY: f32 = 0.85;

const DEFAULT_EMA_DECAY: f32 = 0.95;
const MAX_EPOCH_STEPS: usize = 4096;

fn bad_request(detail: impl Into<String>) -> EngError {
    EngError::BadRequest(format!("moe_heat: {}", detail.into()))
}

/// Operating mode selected by `FIFI_MOE_HEAT_TELEMETRY`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum MoeHeatMode {
    /// Exact per-step causal demand-reloading shadow simulator (diagnostic).
    #[default]
    Exact,
    /// Production GPU-resident monotonic `u32` counters with async double-buffered epoch handoff.
    Gpu,
    /// Diagnostic dual mode comparing exact per-step shadow vs. epoch controller decisions.
    Compare,
}

fn parse_mode_str(name: &str, raw: Option<&str>) -> Result<Option<MoeHeatMode>, EngError> {
    let Some(v) = raw.map(str::trim) else {
        return Ok(None);
    };
    if v.is_empty()
        || v == "0"
        || v.eq_ignore_ascii_case("false")
        || v.eq_ignore_ascii_case("off")
        || v.eq_ignore_ascii_case("no")
    {
        return Ok(None);
    }
    if v == "1"
        || v.eq_ignore_ascii_case("true")
        || v.eq_ignore_ascii_case("on")
        || v.eq_ignore_ascii_case("yes")
        || v.eq_ignore_ascii_case("exact")
    {
        return Ok(Some(MoeHeatMode::Exact));
    }
    if v.eq_ignore_ascii_case("gpu")
        || v.eq_ignore_ascii_case("epoch")
        || v.eq_ignore_ascii_case("counters")
    {
        return Ok(Some(MoeHeatMode::Gpu));
    }
    if v.eq_ignore_ascii_case("compare") || v.eq_ignore_ascii_case("dual") {
        return Ok(Some(MoeHeatMode::Compare));
    }
    Err(bad_request(format!("invalid {name}={v:?}")))
}

fn parse_mode_env(name: &str) -> Result<Option<MoeHeatMode>, EngError> {
    match std::env::var(name) {
        Err(std::env::VarError::NotPresent) => Ok(None),
        Err(e) => Err(bad_request(format!("{name}: {e}"))),
        Ok(v) => parse_mode_str(name, Some(&v)),
    }
}

/// Validated configuration for routed-MoE heat tracking.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct MoeHeatConfig {
    pub(crate) mode: MoeHeatMode,
    pub(crate) ema_decay: f32,
    pub(crate) epoch_ema_decay: f32,
    pub(crate) epoch_steps: usize,
    pub(crate) pcie_gb_s: f64,
    pub(crate) staging_reserve_bytes: u64,
}

impl Default for MoeHeatConfig {
    fn default() -> Self {
        Self {
            mode: MoeHeatMode::Exact,
            ema_decay: DEFAULT_EMA_DECAY,
            epoch_ema_decay: DEFAULT_EPOCH_EMA_DECAY,
            epoch_steps: DEFAULT_EPOCH_STEPS,
            pcie_gb_s: DEFAULT_PCIE_GB_S,
            staging_reserve_bytes: DEFAULT_STAGING_RESERVE_MIB * 1024 * 1024,
        }
    }
}

impl MoeHeatConfig {
    /// Reads opt-in telemetry settings from process environment variables. Returns `Ok(None)` for
    /// an unset or off `FIFI_MOE_HEAT_TELEMETRY`.
    pub(crate) fn from_env() -> Result<Option<Self>, EngError> {
        let Some(mode) = parse_mode_env("FIFI_MOE_HEAT_TELEMETRY")? else {
            return Ok(None);
        };
        let pcie_gb_s = match std::env::var("FIFI_MOE_HEAT_PCIE_GB_S") {
            Err(std::env::VarError::NotPresent) => DEFAULT_PCIE_GB_S,
            Err(e) => return Err(bad_request(format!("FIFI_MOE_HEAT_PCIE_GB_S: {e}"))),
            Ok(v) => v
                .trim()
                .parse::<f64>()
                .map_err(|e| bad_request(format!("invalid FIFI_MOE_HEAT_PCIE_GB_S={v:?}: {e}")))?,
        };
        let staging_mib = match std::env::var("FIFI_MOE_HEAT_STAGING_MIB") {
            Err(std::env::VarError::NotPresent) => DEFAULT_STAGING_RESERVE_MIB,
            Err(e) => return Err(bad_request(format!("FIFI_MOE_HEAT_STAGING_MIB: {e}"))),
            Ok(v) => v.trim().parse::<u64>().map_err(|e| {
                bad_request(format!("invalid FIFI_MOE_HEAT_STAGING_MIB={v:?}: {e}"))
            })?,
        };
        let epoch_steps = match std::env::var("FIFI_MOE_HEAT_EPOCH_STEPS") {
            Err(std::env::VarError::NotPresent) => DEFAULT_EPOCH_STEPS,
            Err(e) => return Err(bad_request(format!("FIFI_MOE_HEAT_EPOCH_STEPS: {e}"))),
            Ok(v) => v.trim().parse::<usize>().map_err(|e| {
                bad_request(format!("invalid FIFI_MOE_HEAT_EPOCH_STEPS={v:?}: {e}"))
            })?,
        };
        let epoch_ema_decay = match std::env::var("FIFI_MOE_HEAT_EPOCH_EMA_DECAY") {
            Err(std::env::VarError::NotPresent) => DEFAULT_EPOCH_EMA_DECAY,
            Err(e) => return Err(bad_request(format!("FIFI_MOE_HEAT_EPOCH_EMA_DECAY: {e}"))),
            Ok(v) => v.trim().parse::<f32>().map_err(|e| {
                bad_request(format!("invalid FIFI_MOE_HEAT_EPOCH_EMA_DECAY={v:?}: {e}"))
            })?,
        };
        let staging_reserve_bytes = staging_mib
            .checked_mul(1024 * 1024)
            .ok_or_else(|| bad_request("FIFI_MOE_HEAT_STAGING_MIB overflows u64"))?;
        let cfg = Self {
            mode,
            epoch_steps,
            epoch_ema_decay,
            pcie_gb_s,
            staging_reserve_bytes,
            ..Self::default()
        };
        cfg.validate()?;
        Ok(Some(cfg))
    }

    pub(crate) fn validate(&self) -> Result<(), EngError> {
        if !self.ema_decay.is_finite() || !(0.0..1.0).contains(&self.ema_decay) {
            return Err(bad_request(format!(
                "ema_decay ({}) must be finite and in [0.0, 1.0)",
                self.ema_decay
            )));
        }
        if !self.epoch_ema_decay.is_finite() || !(0.0..1.0).contains(&self.epoch_ema_decay) {
            return Err(bad_request(format!(
                "epoch_ema_decay ({}) must be finite and in [0.0, 1.0)",
                self.epoch_ema_decay
            )));
        }
        if !(1..=MAX_EPOCH_STEPS).contains(&self.epoch_steps) {
            return Err(bad_request(format!(
                "epoch_steps ({}) must be in [1, {MAX_EPOCH_STEPS}]",
                self.epoch_steps
            )));
        }
        if !self.pcie_gb_s.is_finite() || self.pcie_gb_s <= 0.0 {
            return Err(bad_request(format!(
                "pcie_gb_s ({}) must be finite and > 0",
                self.pcie_gb_s
            )));
        }
        Ok(())
    }
}

/// Model-agnostic routed-MoE geometry supplied by the resident step at startup.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct MoeHeatGeometry {
    pub(crate) layers: usize,
    /// Number of routed visits per token across `layers` physical layers. This equals `layers` for
    /// standard architectures. It exceeds `layers` for looped architectures like Inkling2,
    /// which visit core layers multiple times per token.
    pub(crate) routed_visits_per_token: usize,
    pub(crate) experts_per_layer: usize,
    pub(crate) top_k: usize,
    pub(crate) expert_bytes: u64,
    pub(crate) kv_bytes_per_cell: u64,
    pub(crate) cell_granule: u64,
}

impl MoeHeatGeometry {
    pub(crate) fn validate(&self) -> Result<(), EngError> {
        if self.layers == 0 || self.experts_per_layer == 0 || self.top_k == 0 {
            return Err(bad_request(
                "layers, experts_per_layer, and top_k must all be nonzero",
            ));
        }
        if self.routed_visits_per_token < self.layers {
            return Err(bad_request(format!(
                "routed_visits_per_token ({}) must be >= layers ({})",
                self.routed_visits_per_token, self.layers
            )));
        }
        if self.top_k > self.experts_per_layer {
            return Err(bad_request(format!(
                "top_k ({}) exceeds experts_per_layer ({})",
                self.top_k, self.experts_per_layer
            )));
        }
        if self.expert_bytes == 0 || self.kv_bytes_per_cell == 0 || self.cell_granule == 0 {
            return Err(bad_request(
                "expert_bytes, kv_bytes_per_cell, and cell_granule must all be nonzero",
            ));
        }
        Ok(())
    }

    pub(crate) fn with_default_granule(
        layers: usize,
        experts_per_layer: usize,
        top_k: usize,
        expert_bytes: u64,
        kv_bytes_per_cell: u64,
    ) -> Self {
        Self {
            layers,
            routed_visits_per_token: layers,
            experts_per_layer,
            top_k,
            expert_bytes,
            kv_bytes_per_cell,
            cell_granule: CELL_GRANULE as u64,
        }
    }

    pub(crate) fn with_routed_visits_per_token(mut self, routed_visits_per_token: usize) -> Self {
        self.routed_visits_per_token = routed_visits_per_token;
        self
    }

    fn normalized_tokens(&self, lookups: u64, layer_tokens: &[u64]) -> u64 {
        if self.routed_visits_per_token > self.layers {
            let denom = (self.routed_visits_per_token as u64)
                .saturating_mul(self.top_k as u64)
                .max(1);
            lookups / denom
        } else {
            layer_tokens.iter().copied().max().unwrap_or(0)
        }
    }

    pub(crate) fn total_experts(&self) -> Result<usize, EngError> {
        self.layers
            .checked_mul(self.experts_per_layer)
            .ok_or_else(|| bad_request("layers * experts_per_layer overflows usize"))
    }
}

/// Per-eviction-fraction causal demand-reloading shadow cache summary emitted on `/metrics`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct MoeShadowFractionReport {
    pub(crate) evict_pct: u8,
    pub(crate) gross_evicted_bytes: u64,
    pub(crate) net_reclaimable_bytes: u64,
    pub(crate) net_extra_kv_cells: u64,
    /// Unique cold-expert PCIe reloads required during decode (batch-deduplicated + demand-reloaded).
    pub(crate) decode_misses: u64,
    /// Unique cold-expert PCIe reloads required during prefill (batch-deduplicated + demand-reloaded).
    pub(crate) prefill_misses: u64,
    pub(crate) decode_miss_bytes: u64,
    /// Decode-hot expert hit rate in basis points (`10_000` = `100.00%` decode lookups hit VRAM).
    pub(crate) decode_hit_rate_bps: u64,
    /// Demand-reloaded cold-expert decode misses per 1,000 generated tokens.
    pub(crate) decode_misses_per_k_tokens: u64,
    /// Projected decode PCIe expert-reload latency per generated token in microseconds.
    pub(crate) est_decode_reload_us_per_token: u64,
}

/// Operational statistics of the GPU-resident double-buffered async counter observer (`gpu` mode).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct MoeHeatGpuStats {
    pub(crate) device_bytes: u64,
    pub(crate) pinned_bytes: u64,
    pub(crate) epochs_enqueued: u64,
    pub(crate) epochs_completed: u64,
    pub(crate) epochs_skipped_busy: u64,
    pub(crate) handoff_us_avg: u64,
    pub(crate) handoff_us_max: u64,
    pub(crate) graph_captures: u64,
    pub(crate) graph_replays: u64,
}

/// Decision-level parity metrics comparing epoch-aggregated controller vs. exact per-step observer
/// (`compare` mode).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct MoeEpochComparisonTier {
    pub(crate) evict_pct: u8,
    /// Fraction of exact cold experts also evicted by the epoch controller, in basis points.
    pub(crate) cold_overlap_bps: u64,
    /// Decode lookups hitting an expert evicted by the epoch controller while exact kept it resident.
    pub(crate) false_cold_decode_lookups: u64,
    /// False-cold decode lookups as basis points of all decode lookups (`10_000` = `100.00%`).
    pub(crate) false_cold_rate_bps: u64,
    pub(crate) epoch_decode_misses: u64,
    pub(crate) epoch_prefill_misses: u64,
    pub(crate) epoch_decode_hit_rate_bps: u64,
    pub(crate) epoch_est_decode_reload_us_per_token: u64,
    /// Signed extra decode PCIe bytes caused by epoch vs. exact disagreements.
    pub(crate) extra_decode_pcie_bytes: i64,
    /// Signed extra prefill PCIe bytes caused by epoch vs. exact disagreements.
    pub(crate) extra_prefill_pcie_bytes: i64,
}

/// Per-`(layer, expert)` cumulative hit histogram snapshot for operator JSON export.
///
/// `layer_map[routed_idx]` maps dense routed-layer indices onto physical GGUF block indices.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub(crate) struct MoeHeatCountsSnapshot {
    pub(crate) layers: usize,
    pub(crate) experts_per_layer: usize,
    pub(crate) layer_map: Vec<usize>,
    pub(crate) decode_counts: Vec<u64>,
    pub(crate) prefill_counts: Vec<u64>,
}

impl MoeHeatCountsSnapshot {
    /// Builds a validated snapshot from flattened `[layer * experts_per_layer + expert]` slices.
    #[cfg_attr(
        not(any(
            feature = "server",
            feature = "native-cuda",
            all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"),
            test
        )),
        allow(dead_code)
    )]
    pub(crate) fn from_slices(
        layer_map: Vec<usize>,
        experts_per_layer: usize,
        decode_counts: &[u64],
        prefill_counts: &[u64],
    ) -> Result<Self, EngError> {
        let layers = layer_map.len();
        let expected = layers
            .checked_mul(experts_per_layer)
            .ok_or_else(|| EngError::BadRequest("moe_heat: histogram size overflow".into()))?;
        if decode_counts.len() != expected || prefill_counts.len() != expected {
            return Err(EngError::BadRequest(format!(
                "moe_heat: expected {expected} counts ({layers}x{experts_per_layer}), got decode={} prefill={}",
                decode_counts.len(),
                prefill_counts.len()
            )));
        }
        Ok(Self {
            layers,
            experts_per_layer,
            layer_map,
            decode_counts: decode_counts.to_vec(),
            prefill_counts: prefill_counts.to_vec(),
        })
    }
}

/// Portable telemetry snapshot of routed-MoE working-set utilization and shadow eviction curves.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct MoeHeatReport {
    pub(crate) expert_bytes: u64,
    pub(crate) kv_bytes_per_cell: u64,
    pub(crate) staging_reserve_bytes: u64,
    pub(crate) decode_tokens: u64,
    pub(crate) prefill_tokens: u64,
    pub(crate) decode_lookups: u64,
    pub(crate) prefill_lookups: u64,
    /// Percentage of total experts touched during decode, in basis points (`10_000` = `100.00%`).
    pub(crate) unique_decode_experts_bps: u64,
    /// Percentage of total experts touched during prefill, in basis points.
    pub(crate) unique_prefill_experts_bps: u64,
    /// Percentage of total experts touched across decode or prefill, in basis points.
    pub(crate) unique_total_experts_bps: u64,
    /// True after simulation of exact per-step shadow miss metrics (`exact` or `compare` mode).
    pub(crate) has_shadow: bool,
    pub(crate) fractions: [MoeShadowFractionReport; 4],
    /// Populated while running the GPU-resident counter observer (`gpu` mode).
    pub(crate) gpu_stats: Option<MoeHeatGpuStats>,
    /// Populated while running decision-level parity comparison (`compare` mode).
    pub(crate) epoch_comparison: Option<[MoeEpochComparisonTier; 4]>,
}

fn is_colder_slices(
    decode_ema: &[f32],
    decode_counts: &[u64],
    prefill_ema: &[f32],
    prefill_counts: &[u64],
    base: usize,
    a: usize,
    b: usize,
) -> bool {
    let fa = base + a;
    let fb = base + b;
    decode_ema[fa]
        .total_cmp(&decode_ema[fb])
        .then_with(|| decode_counts[fa].cmp(&decode_counts[fb]))
        .then_with(|| prefill_ema[fa].total_cmp(&prefill_ema[fb]))
        .then_with(|| prefill_counts[fa].cmp(&prefill_counts[fb]))
        .then_with(|| b.cmp(&a))
        .is_lt()
}

fn compute_fraction_capacity(
    geom: &MoeHeatGeometry,
    cfg: &MoeHeatConfig,
    evict_pct: u8,
) -> (u64, u64, u64) {
    let evicted_per_layer = (geom.experts_per_layer * usize::from(evict_pct)) / 100;
    let evicted_experts = (evicted_per_layer * geom.layers) as u64;
    let gross_evicted_bytes = evicted_experts.saturating_mul(geom.expert_bytes);
    let net_reclaimable_bytes = gross_evicted_bytes.saturating_sub(cfg.staging_reserve_bytes);
    let raw_cells = net_reclaimable_bytes / geom.kv_bytes_per_cell;
    let net_extra_kv_cells = (raw_cells / geom.cell_granule) * geom.cell_granule;
    (
        gross_evicted_bytes,
        net_reclaimable_bytes,
        net_extra_kv_cells,
    )
}

fn compute_unique_bps(
    decode_counts: &[u64],
    prefill_counts: &[u64],
    total_experts: usize,
) -> (u64, u64, u64) {
    let mut unique_decode = 0u64;
    let mut unique_prefill = 0u64;
    let mut unique_total = 0u64;
    for i in 0..total_experts {
        let d = decode_counts[i] > 0;
        let p = prefill_counts[i] > 0;
        if d {
            unique_decode += 1;
        }
        if p {
            unique_prefill += 1;
        }
        if d || p {
            unique_total += 1;
        }
    }
    let denom = (total_experts as u64).max(1) as f64;
    (
        ((unique_decode as f64 * 10_000.0) / denom).round() as u64,
        ((unique_prefill as f64 * 10_000.0) / denom).round() as u64,
        ((unique_total as f64 * 10_000.0) / denom).round() as u64,
    )
}

/// Pure-host wrapping `u32` monotonic snapshot differ.
///
/// Enforces strict monotonic diffing (`cur.wrapping_sub(prev)`) across double-buffered async
/// snapshots harvested in FIFO submission order. Thus counters never need device-side zeroing,
/// and CUDA Graphs keep fixed counter addresses permanently. Wrapping subtraction is exact provided
/// no individual counter increments by `2^32` or more between successfully harvested snapshots.
#[derive(Clone, Debug)]
pub(crate) struct MonotonicCounterDiffer {
    prev_decode: Vec<u32>,
    prev_prefill: Vec<u32>,
    delta_decode: Vec<u32>,
    delta_prefill: Vec<u32>,
}

impl MonotonicCounterDiffer {
    pub(crate) fn new(total_experts: usize) -> Self {
        Self {
            prev_decode: vec![0; total_experts],
            prev_prefill: vec![0; total_experts],
            delta_decode: vec![0; total_experts],
            delta_prefill: vec![0; total_experts],
        }
    }

    /// Computes wrapping deltas from a consistent snapshot `[decode_words | prefill_words]` and
    /// advances `prev_*`. Returns `(&delta_decode, &delta_prefill)`.
    pub(crate) fn diff_snapshot(
        &mut self,
        cur_decode: &[u32],
        cur_prefill: &[u32],
    ) -> (&[u32], &[u32]) {
        debug_assert_eq!(cur_decode.len(), self.prev_decode.len());
        debug_assert_eq!(cur_prefill.len(), self.prev_prefill.len());
        for ((dst, prev), &cur) in self
            .delta_decode
            .iter_mut()
            .zip(self.prev_decode.iter_mut())
            .zip(cur_decode)
        {
            *dst = cur.wrapping_sub(*prev);
            *prev = cur;
        }
        for ((dst, prev), &cur) in self
            .delta_prefill
            .iter_mut()
            .zip(self.prev_prefill.iter_mut())
            .zip(cur_prefill)
        {
            *dst = cur.wrapping_sub(*prev);
            *prev = cur;
        }
        (&self.delta_decode, &self.delta_prefill)
    }
}

/// Epoch-aggregated routed-MoE heat tracker fed by unordered monotonic counter deltas (either from
/// the GPU-resident counter buffer in `gpu` mode or from per-epoch host tallies in `compare` mode).
///
/// Maintains separate decode and prefill recency EMAs. It decays a phase only on epochs with
/// nonzero activity in that phase, so long prefills never erase active decode recency.
#[derive(Clone, Debug)]
pub(crate) struct MoeHeatEpochTracker {
    cfg: MoeHeatConfig,
    geom: MoeHeatGeometry,
    decode_counts: Vec<u64>,
    prefill_counts: Vec<u64>,
    decode_ema: Vec<f32>,
    prefill_ema: Vec<f32>,
    /// Binary per-prefill-epoch presence EMA (`1.0` for an expert hit at least once in that prefill
    /// epoch). Only active prefill epochs decay this EMA by `epoch_ema_decay`. Captures correlated
    /// empirical chunk-hit probability rather than only independent-token estimates.
    prefill_chunk_ema: Vec<f32>,
    /// 1-based `epochs_ingested` index of the last decode epoch that selected each expert
    /// (`0` = never).
    decode_last_epoch: Vec<u64>,
    /// 1-based `epochs_ingested` index of the last prefill epoch that selected each expert
    /// (`0` = never).
    prefill_last_epoch: Vec<u64>,
    layer_decode_tokens: Vec<u64>,
    layer_prefill_tokens: Vec<u64>,
    decode_lookups: u64,
    prefill_lookups: u64,
    epochs_ingested: u64,
}

impl MoeHeatEpochTracker {
    pub(crate) fn new(geom: MoeHeatGeometry, cfg: MoeHeatConfig) -> Result<Self, EngError> {
        geom.validate()?;
        cfg.validate()?;
        let total = geom.total_experts()?;
        Ok(Self {
            cfg,
            geom,
            decode_counts: vec![0; total],
            prefill_counts: vec![0; total],
            decode_ema: vec![0.0; total],
            prefill_ema: vec![0.0; total],
            prefill_chunk_ema: vec![0.0; total],
            decode_last_epoch: vec![0; total],
            prefill_last_epoch: vec![0; total],
            layer_decode_tokens: vec![0; geom.layers],
            layer_prefill_tokens: vec![0; geom.layers],
            decode_lookups: 0,
            prefill_lookups: 0,
            epochs_ingested: 0,
        })
    }

    pub(crate) fn geometry(&self) -> MoeHeatGeometry {
        self.geom
    }

    pub(crate) fn config(&self) -> MoeHeatConfig {
        self.cfg
    }

    pub(crate) fn epochs_ingested(&self) -> u64 {
        self.epochs_ingested
    }

    pub(crate) fn decode_tokens(&self) -> u64 {
        self.geom
            .normalized_tokens(self.decode_lookups, &self.layer_decode_tokens)
    }

    pub(crate) fn prefill_tokens(&self) -> u64 {
        self.geom
            .normalized_tokens(self.prefill_lookups, &self.layer_prefill_tokens)
    }

    pub(crate) fn decode_counts(&self) -> &[u64] {
        &self.decode_counts
    }

    pub(crate) fn prefill_counts(&self) -> &[u64] {
        &self.prefill_counts
    }

    pub(crate) fn decode_ema(&self) -> &[f32] {
        &self.decode_ema
    }

    pub(crate) fn prefill_ema(&self) -> &[f32] {
        &self.prefill_ema
    }

    pub(crate) fn prefill_chunk_ema(&self) -> &[f32] {
        &self.prefill_chunk_ema
    }

    /// Empirical probability (`[0.0, 1.0]`) that expert `flat` is needed at least once during a
    /// recent prefill chunk, derived from its binary chunk-presence EMA.
    pub(crate) fn empirical_prefill_chunk_prob(&self, flat: usize) -> f64 {
        let ema = f64::from(self.prefill_chunk_ema[flat]);
        (ema * f64::from(1.0 - self.cfg.epoch_ema_decay)).clamp(0.0, 1.0)
    }

    pub(crate) fn decode_last_epoch(&self) -> &[u64] {
        &self.decode_last_epoch
    }

    pub(crate) fn prefill_last_epoch(&self) -> &[u64] {
        &self.prefill_last_epoch
    }

    /// Most recent epoch (`1..=epochs_ingested`, or `0` with no hits) in which decode or prefill
    /// selected expert `flat`.
    pub(crate) fn last_seen_epoch(&self, flat: usize) -> u64 {
        self.decode_last_epoch[flat].max(self.prefill_last_epoch[flat])
    }

    pub(crate) fn layer_decode_tokens(&self) -> &[u64] {
        &self.layer_decode_tokens
    }

    pub(crate) fn layer_prefill_tokens(&self) -> &[u64] {
        &self.layer_prefill_tokens
    }

    /// Strict decode-dominant coldness ordering over epoch-level recency EMA and counts.
    pub(crate) fn is_colder(&self, base: usize, a: usize, b: usize) -> bool {
        is_colder_slices(
            &self.decode_ema,
            &self.decode_counts,
            &self.prefill_ema,
            &self.prefill_counts,
            base,
            a,
            b,
        )
    }

    /// Ingests one consistent epoch's unordered per-expert deltas (`[layers * experts_per_layer]`).
    pub(crate) fn ingest_epoch_deltas(&mut self, decode_deltas: &[u32], prefill_deltas: &[u32]) {
        let layers = self.geom.layers;
        let experts = self.geom.experts_per_layer;
        let total = layers * experts;
        if decode_deltas.len() != total || prefill_deltas.len() != total {
            return;
        }
        let decay = self.cfg.epoch_ema_decay;
        let top_k = self.geom.top_k as u64;
        let next_epoch = self.epochs_ingested.saturating_add(1);
        let mut any_activity = false;

        for layer in 0..layers {
            let base = layer * experts;
            let dec_sum: u64 = decode_deltas[base..base + experts]
                .iter()
                .map(|&v| u64::from(v))
                .sum();
            if dec_sum > 0 {
                any_activity = true;
                self.decode_lookups += dec_sum;
                let toks = (dec_sum / top_k).max(1);
                self.layer_decode_tokens[layer] += toks;
                let inv = 1.0 / (toks as f32);
                for v in &mut self.decode_ema[base..base + experts] {
                    *v *= decay;
                }
                for e in 0..experts {
                    let d = u64::from(decode_deltas[base + e]);
                    if d > 0 {
                        let flat = base + e;
                        self.decode_counts[flat] += d;
                        self.decode_ema[flat] += (d as f32) * inv;
                        self.decode_last_epoch[flat] = next_epoch;
                    }
                }
            }

            let pre_sum: u64 = prefill_deltas[base..base + experts]
                .iter()
                .map(|&v| u64::from(v))
                .sum();
            if pre_sum > 0 {
                any_activity = true;
                self.prefill_lookups += pre_sum;
                let toks = (pre_sum / top_k).max(1);
                self.layer_prefill_tokens[layer] += toks;
                let inv = 1.0 / (toks as f32);
                for v in &mut self.prefill_ema[base..base + experts] {
                    *v *= decay;
                }
                for v in &mut self.prefill_chunk_ema[base..base + experts] {
                    *v *= decay;
                }
                for e in 0..experts {
                    let d = u64::from(prefill_deltas[base + e]);
                    if d > 0 {
                        let flat = base + e;
                        self.prefill_counts[flat] += d;
                        self.prefill_ema[flat] += (d as f32) * inv;
                        self.prefill_chunk_ema[flat] += 1.0;
                        self.prefill_last_epoch[flat] = next_epoch;
                    }
                }
            }
        }

        if any_activity {
            self.epochs_ingested = next_epoch;
        }
    }

    /// Returns a flattened `[layers * experts_per_layer]` mask marking the coldest `evict_pct`%
    /// experts per layer according to the epoch controller's recency-weighted decode-dominant rank.
    #[cfg(test)]
    pub(crate) fn cold_mask_for_pct(&self, evict_pct: u8) -> Vec<bool> {
        let layers = self.geom.layers;
        let experts = self.geom.experts_per_layer;
        let evicted_per_layer = (experts * usize::from(evict_pct)) / 100;
        let mut mask = vec![false; layers * experts];
        if evicted_per_layer == 0 {
            return mask;
        }
        let mut order: Vec<usize> = (0..experts).collect();
        for layer in 0..layers {
            let base = layer * experts;
            order.sort_by(|&a, &b| {
                if self.is_colder(base, a, b) {
                    std::cmp::Ordering::Less
                } else if self.is_colder(base, b, a) {
                    std::cmp::Ordering::Greater
                } else {
                    std::cmp::Ordering::Equal
                }
            });
            for &e in order.iter().take(evicted_per_layer) {
                mask[base + e] = true;
            }
        }
        mask
    }

    pub(crate) fn report(&self, gpu_stats: Option<MoeHeatGpuStats>) -> MoeHeatReport {
        let total = self.geom.layers * self.geom.experts_per_layer;
        let decode_tokens = self
            .geom
            .normalized_tokens(self.decode_lookups, &self.layer_decode_tokens);
        let prefill_tokens = self
            .geom
            .normalized_tokens(self.prefill_lookups, &self.layer_prefill_tokens);
        let (unique_decode_experts_bps, unique_prefill_experts_bps, unique_total_experts_bps) =
            compute_unique_bps(&self.decode_counts, &self.prefill_counts, total);
        let fractions = std::array::from_fn(|i| {
            let evict_pct = SHADOW_EVICT_PCTS[i];
            let (gross_evicted_bytes, net_reclaimable_bytes, net_extra_kv_cells) =
                compute_fraction_capacity(&self.geom, &self.cfg, evict_pct);
            MoeShadowFractionReport {
                evict_pct,
                gross_evicted_bytes,
                net_reclaimable_bytes,
                net_extra_kv_cells,
                ..MoeShadowFractionReport::default()
            }
        });
        MoeHeatReport {
            expert_bytes: self.geom.expert_bytes,
            kv_bytes_per_cell: self.geom.kv_bytes_per_cell,
            staging_reserve_bytes: self.cfg.staging_reserve_bytes,
            decode_tokens,
            prefill_tokens,
            decode_lookups: self.decode_lookups,
            prefill_lookups: self.prefill_lookups,
            unique_decode_experts_bps,
            unique_prefill_experts_bps,
            unique_total_experts_bps,
            has_shadow: false,
            fractions,
            gpu_stats,
            epoch_comparison: None,
        }
    }
}

#[derive(Clone, Debug)]
struct ShadowTierState {
    evict_pct: u8,
    evicted_per_layer: usize,
    /// Flattened `[layer * experts_per_layer + expert]`: true for experts shadow-evicted to host.
    cold: Vec<bool>,
    /// Batch-deduplicated demand-reload misses (PCIe transfers).
    decode_misses: u64,
    prefill_misses: u64,
    /// Per-lookup decode hits (for exact decode-hot retention rate).
    decode_lookup_hits: u64,
}

impl ShadowTierState {
    fn new(evict_pct: u8, layers: usize, experts_per_layer: usize) -> Self {
        let evicted_per_layer = (experts_per_layer * usize::from(evict_pct)) / 100;
        let mut cold = vec![false; layers * experts_per_layer];
        let keep = experts_per_layer.saturating_sub(evicted_per_layer);
        for layer in 0..layers {
            let base = layer * experts_per_layer;
            for e in keep..experts_per_layer {
                cold[base + e] = true;
            }
        }
        Self {
            evict_pct,
            evicted_per_layer,
            cold,
            decode_misses: 0,
            prefill_misses: 0,
            decode_lookup_hits: 0,
        }
    }
}

struct CompareState {
    epoch_tracker: MoeHeatEpochTracker,
    epoch_shadow: [ShadowTierState; 4],
    false_cold_decode_lookups: [u64; 4],
    pending_epoch_decode: Vec<u32>,
    pending_epoch_prefill: Vec<u32>,
    pending_decode_steps: usize,
}

/// Online routed-MoE heat collector and causal demand-reloading shadow cache evaluator (`exact`
/// and `compare` modes).
pub(crate) struct MoeHeatTracker {
    cfg: MoeHeatConfig,
    geom: MoeHeatGeometry,
    /// Flattened `[layer * experts_per_layer + expert]`.
    decode_counts: Vec<u64>,
    prefill_counts: Vec<u64>,
    decode_ema: Vec<f32>,
    prefill_ema: Vec<f32>,
    layer_decode_tokens: Vec<u64>,
    layer_prefill_tokens: Vec<u64>,
    decode_lookups: u64,
    prefill_lookups: u64,
    shadow: [ShadowTierState; 4],
    seen_in_batch: Vec<bool>,
    unique_in_batch: Vec<usize>,
    compare: Option<CompareState>,
}

#[derive(Clone, Copy)]
struct ReloadTarget {
    base: usize,
    experts: usize,
    is_prefill: bool,
}

fn collect_shadow_misses(
    tiers: &mut [ShadowTierState; 4],
    unique_in_batch: &[usize],
    base: usize,
    is_prefill: bool,
) -> [Vec<usize>; 4] {
    let mut misses: [Vec<usize>; 4] = std::array::from_fn(|_| Vec::new());
    for (ti, tier) in tiers.iter_mut().enumerate() {
        if tier.evicted_per_layer == 0 {
            continue;
        }
        for &e in unique_in_batch {
            if tier.cold[base + e] {
                if is_prefill {
                    tier.prefill_misses += 1;
                } else {
                    tier.decode_misses += 1;
                }
                misses[ti].push(e);
            }
        }
    }
    misses
}

fn demand_reload_tiers(
    tiers: &mut [ShadowTierState; 4],
    missed_by_tier: &[Vec<usize>; 4],
    seen_in_batch: &[bool],
    target: ReloadTarget,
    is_colder: impl Fn(usize, usize, usize) -> bool,
) {
    let ReloadTarget {
        base,
        experts,
        is_prefill,
    } = target;
    for (ti, missed) in missed_by_tier.iter().enumerate() {
        for &e in missed {
            let mut victim_non_batch: Option<usize> = None;
            let mut victim_any: Option<usize> = None;
            for (cand, &seen) in seen_in_batch.iter().enumerate().take(experts) {
                if tiers[ti].cold[base + cand] || cand == e {
                    continue;
                }
                if !seen && victim_non_batch.is_none_or(|cur| is_colder(base, cand, cur)) {
                    victim_non_batch = Some(cand);
                }
                if victim_any.is_none_or(|cur| is_colder(base, cand, cur)) {
                    victim_any = Some(cand);
                }
            }
            if let Some(victim) = victim_non_batch.or(victim_any) {
                if is_prefill && is_colder(base, e, victim) {
                    continue;
                }
                tiers[ti].cold[base + victim] = true;
                tiers[ti].cold[base + e] = false;
            }
        }
    }
}

impl MoeHeatTracker {
    pub(crate) fn new(geom: MoeHeatGeometry, cfg: MoeHeatConfig) -> Result<Self, EngError> {
        geom.validate()?;
        cfg.validate()?;
        let total = geom.total_experts()?;
        let shadow = SHADOW_EVICT_PCTS
            .map(|pct| ShadowTierState::new(pct, geom.layers, geom.experts_per_layer));
        let compare = if cfg.mode == MoeHeatMode::Compare {
            Some(CompareState {
                epoch_tracker: MoeHeatEpochTracker::new(geom, cfg)?,
                epoch_shadow: SHADOW_EVICT_PCTS
                    .map(|pct| ShadowTierState::new(pct, geom.layers, geom.experts_per_layer)),
                false_cold_decode_lookups: [0; 4],
                pending_epoch_decode: vec![0; total],
                pending_epoch_prefill: vec![0; total],
                pending_decode_steps: 0,
            })
        } else {
            None
        };
        Ok(Self {
            cfg,
            geom,
            decode_counts: vec![0; total],
            prefill_counts: vec![0; total],
            decode_ema: vec![0.0; total],
            prefill_ema: vec![0.0; total],
            layer_decode_tokens: vec![0; geom.layers],
            layer_prefill_tokens: vec![0; geom.layers],
            decode_lookups: 0,
            prefill_lookups: 0,
            shadow,
            seen_in_batch: vec![false; geom.experts_per_layer],
            unique_in_batch: Vec::with_capacity(geom.experts_per_layer),
            compare,
        })
    }

    #[cfg_attr(
        not(any(
            feature = "native-cuda",
            all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"),
            test
        )),
        allow(dead_code)
    )]
    pub(crate) fn experts_per_layer(&self) -> usize {
        self.geom.experts_per_layer
    }

    #[cfg_attr(
        not(any(
            feature = "native-cuda",
            all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"),
            test
        )),
        allow(dead_code)
    )]
    pub(crate) fn decode_counts(&self) -> &[u64] {
        &self.decode_counts
    }

    #[cfg_attr(
        not(any(
            feature = "native-cuda",
            all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"),
            test
        )),
        allow(dead_code)
    )]
    pub(crate) fn prefill_counts(&self) -> &[u64] {
        &self.prefill_counts
    }

    /// Signals completion of one forward step (decode or prefill) so `compare` mode flushes
    /// epoch-aggregated counts into its epoch controller at the exact same cadence as `gpu` mode.
    pub(crate) fn on_step_end(&mut self, is_prefill: bool) {
        let Some(cmp) = self.compare.as_mut() else {
            return;
        };
        let flush = if is_prefill {
            true
        } else {
            cmp.pending_decode_steps += 1;
            cmp.pending_decode_steps >= self.cfg.epoch_steps
        };
        if flush {
            cmp.epoch_tracker
                .ingest_epoch_deltas(&cmp.pending_epoch_decode, &cmp.pending_epoch_prefill);
            cmp.pending_epoch_decode.fill(0);
            cmp.pending_epoch_prefill.fill(0);
            if !is_prefill {
                cmp.pending_decode_steps = 0;
            }
        }
    }

    fn collect_batch_experts_and_hits(
        &mut self,
        base: usize,
        is_prefill: bool,
        expert_ids: &[i32],
    ) -> u64 {
        let experts = self.geom.experts_per_layer;
        self.unique_in_batch.clear();
        let mut valid_lookups = 0u64;
        for &raw in expert_ids {
            if raw < 0 {
                continue;
            }
            let e = raw as usize;
            if e >= experts {
                continue;
            }
            valid_lookups += 1;
            if !self.seen_in_batch[e] {
                self.seen_in_batch[e] = true;
                self.unique_in_batch.push(e);
            }
            if !is_prefill {
                self.record_decode_hit(base + e);
            }
        }
        valid_lookups
    }

    fn record_decode_hit(&mut self, flat: usize) {
        for tier in &mut self.shadow {
            if !tier.cold[flat] {
                tier.decode_lookup_hits += 1;
            }
        }
        if let Some(cmp) = self.compare.as_mut() {
            for ti in 0..4 {
                if !cmp.epoch_shadow[ti].cold[flat] {
                    cmp.epoch_shadow[ti].decode_lookup_hits += 1;
                } else if !self.shadow[ti].cold[flat] {
                    cmp.false_cold_decode_lookups[ti] += 1;
                }
            }
        }
    }

    fn update_heat_counters(
        &mut self,
        layer_idx: usize,
        is_prefill: bool,
        n_tokens: usize,
        valid_lookups: u64,
        expert_ids: &[i32],
    ) {
        let experts = self.geom.experts_per_layer;
        let base = layer_idx * experts;
        let decay = self.cfg.ema_decay;
        let inc = 1.0 / (n_tokens as f32);
        let (layer_tokens, total_lookups, ema, counts, pending) = if is_prefill {
            (
                &mut self.layer_prefill_tokens[layer_idx],
                &mut self.prefill_lookups,
                &mut self.prefill_ema[base..base + experts],
                &mut self.prefill_counts[base..base + experts],
                self.compare
                    .as_mut()
                    .map(|c| &mut c.pending_epoch_prefill[base..base + experts]),
            )
        } else {
            (
                &mut self.layer_decode_tokens[layer_idx],
                &mut self.decode_lookups,
                &mut self.decode_ema[base..base + experts],
                &mut self.decode_counts[base..base + experts],
                self.compare
                    .as_mut()
                    .map(|c| &mut c.pending_epoch_decode[base..base + experts]),
            )
        };
        *layer_tokens += n_tokens as u64;
        *total_lookups += valid_lookups;
        for v in ema.iter_mut() {
            *v *= decay;
        }
        let mut pending = pending;
        for &raw in expert_ids {
            if raw < 0 || (raw as usize) >= experts {
                continue;
            }
            let e = raw as usize;
            counts[e] += 1;
            ema[e] += inc;
            if let Some(buf) = pending.as_deref_mut() {
                buf[e] = buf[e].wrapping_add(1);
            }
        }
    }

    /// Observes routed expert IDs (`[n_tokens * top_k]`) for one routed layer pass.
    pub(crate) fn observe_layer(
        &mut self,
        layer_idx: usize,
        is_prefill: bool,
        n_tokens: usize,
        expert_ids: &[i32],
    ) {
        if layer_idx >= self.geom.layers || n_tokens == 0 || expert_ids.is_empty() {
            return;
        }
        let experts = self.geom.experts_per_layer;
        let base = layer_idx * experts;
        let valid_lookups = self.collect_batch_experts_and_hits(base, is_prefill, expert_ids);
        if valid_lookups == 0 {
            return;
        }

        // 1. Causal batch-deduplicated miss counting (before updating heat or shadow residency).
        let exact_misses =
            collect_shadow_misses(&mut self.shadow, &self.unique_in_batch, base, is_prefill);
        let epoch_misses = self.compare.as_mut().map(|cmp| {
            collect_shadow_misses(
                &mut cmp.epoch_shadow,
                &self.unique_in_batch,
                base,
                is_prefill,
            )
        });

        // 2. Update separate decode vs. prefill heat profiles (exact per-step + pending epoch).
        self.update_heat_counters(layer_idx, is_prefill, n_tokens, valid_lookups, expert_ids);

        // 3. Demand-reload missed experts into exact and (in compare mode) epoch shadow tiers.
        let target = ReloadTarget {
            base,
            experts,
            is_prefill,
        };
        demand_reload_tiers(
            &mut self.shadow,
            &exact_misses,
            &self.seen_in_batch,
            target,
            |b, a, c| {
                is_colder_slices(
                    &self.decode_ema,
                    &self.decode_counts,
                    &self.prefill_ema,
                    &self.prefill_counts,
                    b,
                    a,
                    c,
                )
            },
        );
        if let (Some(cmp), Some(misses)) = (self.compare.as_mut(), epoch_misses.as_ref()) {
            let tracker = &cmp.epoch_tracker;
            demand_reload_tiers(
                &mut cmp.epoch_shadow,
                misses,
                &self.seen_in_batch,
                target,
                |b, a, c| tracker.is_colder(b, a, c),
            );
        }

        for &e in &self.unique_in_batch {
            self.seen_in_batch[e] = false;
        }
    }

    /// Produces a portable snapshot suitable for Prometheus `/metrics`.
    pub(crate) fn report(&self) -> MoeHeatReport {
        let layers = self.geom.layers;
        let experts = self.geom.experts_per_layer;
        let total = layers * experts;
        let decode_tokens = self
            .geom
            .normalized_tokens(self.decode_lookups, &self.layer_decode_tokens);
        let prefill_tokens = self
            .geom
            .normalized_tokens(self.prefill_lookups, &self.layer_prefill_tokens);
        let (unique_decode_experts_bps, unique_prefill_experts_bps, unique_total_experts_bps) =
            compute_unique_bps(&self.decode_counts, &self.prefill_counts, total);
        let pcie_bytes_per_us = self.cfg.pcie_gb_s * 1_000.0;

        let fractions = std::array::from_fn(|i| {
            let tier = &self.shadow[i];
            let (gross_evicted_bytes, net_reclaimable_bytes, net_extra_kv_cells) =
                compute_fraction_capacity(&self.geom, &self.cfg, tier.evict_pct);
            let decode_miss_bytes = tier.decode_misses.saturating_mul(self.geom.expert_bytes);
            let decode_hit_rate_bps = if self.decode_lookups > 0 {
                ((tier.decode_lookup_hits as f64 * 10_000.0) / self.decode_lookups as f64).round()
                    as u64
            } else {
                10_000
            };
            let decode_misses_per_token = if decode_tokens > 0 {
                tier.decode_misses as f64 / decode_tokens as f64
            } else {
                0.0
            };
            let decode_misses_per_k_tokens = (decode_misses_per_token * 1_000.0).round() as u64;
            let est_decode_reload_us_per_token =
                ((decode_misses_per_token * self.geom.expert_bytes as f64) / pcie_bytes_per_us)
                    .round() as u64;
            MoeShadowFractionReport {
                evict_pct: tier.evict_pct,
                gross_evicted_bytes,
                net_reclaimable_bytes,
                net_extra_kv_cells,
                decode_misses: tier.decode_misses,
                prefill_misses: tier.prefill_misses,
                decode_miss_bytes,
                decode_hit_rate_bps,
                decode_misses_per_k_tokens,
                est_decode_reload_us_per_token,
            }
        });

        let epoch_comparison = self.compare.as_ref().map(|cmp| {
            std::array::from_fn(|i| {
                let exact_t = &self.shadow[i];
                let epoch_t = &cmp.epoch_shadow[i];
                let mut exact_cold = 0u64;
                let mut both_cold = 0u64;
                for idx in 0..total {
                    if exact_t.cold[idx] {
                        exact_cold += 1;
                        if epoch_t.cold[idx] {
                            both_cold += 1;
                        }
                    }
                }
                let cold_overlap_bps = if exact_cold > 0 {
                    ((both_cold as f64 * 10_000.0) / exact_cold as f64).round() as u64
                } else {
                    10_000
                };
                let false_cold_decode_lookups = cmp.false_cold_decode_lookups[i];
                let false_cold_rate_bps = if self.decode_lookups > 0 {
                    ((false_cold_decode_lookups as f64 * 10_000.0) / self.decode_lookups as f64)
                        .round() as u64
                } else {
                    0
                };
                let epoch_decode_hit_rate_bps = if self.decode_lookups > 0 {
                    ((epoch_t.decode_lookup_hits as f64 * 10_000.0) / self.decode_lookups as f64)
                        .round() as u64
                } else {
                    10_000
                };
                let epoch_mpt = if decode_tokens > 0 {
                    epoch_t.decode_misses as f64 / decode_tokens as f64
                } else {
                    0.0
                };
                let epoch_est_decode_reload_us_per_token =
                    ((epoch_mpt * self.geom.expert_bytes as f64) / pcie_bytes_per_us).round()
                        as u64;
                let expert_b = i64::try_from(self.geom.expert_bytes).unwrap_or(i64::MAX);
                let extra_dec = (epoch_t.decode_misses as i128 - exact_t.decode_misses as i128)
                    .saturating_mul(i128::from(expert_b))
                    .clamp(i128::from(i64::MIN), i128::from(i64::MAX))
                    as i64;
                let extra_pre = (epoch_t.prefill_misses as i128 - exact_t.prefill_misses as i128)
                    .saturating_mul(i128::from(expert_b))
                    .clamp(i128::from(i64::MIN), i128::from(i64::MAX))
                    as i64;
                MoeEpochComparisonTier {
                    evict_pct: exact_t.evict_pct,
                    cold_overlap_bps,
                    false_cold_decode_lookups,
                    false_cold_rate_bps,
                    epoch_decode_misses: epoch_t.decode_misses,
                    epoch_prefill_misses: epoch_t.prefill_misses,
                    epoch_decode_hit_rate_bps,
                    epoch_est_decode_reload_us_per_token,
                    extra_decode_pcie_bytes: extra_dec,
                    extra_prefill_pcie_bytes: extra_pre,
                }
            })
        });

        MoeHeatReport {
            expert_bytes: self.geom.expert_bytes,
            kv_bytes_per_cell: self.geom.kv_bytes_per_cell,
            staging_reserve_bytes: self.cfg.staging_reserve_bytes,
            decode_tokens,
            prefill_tokens,
            decode_lookups: self.decode_lookups,
            prefill_lookups: self.prefill_lookups,
            unique_decode_experts_bps,
            unique_prefill_experts_bps,
            unique_total_experts_bps,
            has_shadow: true,
            fractions,
            gpu_stats: None,
            epoch_comparison,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_config_mode_parsing_and_validation_fail_closed() {
        let cfg = MoeHeatConfig::default();
        assert!(cfg.validate().is_ok());

        assert_eq!(parse_mode_str("X", None).unwrap(), None);
        assert_eq!(parse_mode_str("X", Some("0")).unwrap(), None);
        assert_eq!(parse_mode_str("X", Some("off")).unwrap(), None);
        assert_eq!(
            parse_mode_str("X", Some("1")).unwrap(),
            Some(MoeHeatMode::Exact)
        );
        assert_eq!(
            parse_mode_str("X", Some("exact")).unwrap(),
            Some(MoeHeatMode::Exact)
        );
        assert_eq!(
            parse_mode_str("X", Some("gpu")).unwrap(),
            Some(MoeHeatMode::Gpu)
        );
        assert_eq!(
            parse_mode_str("X", Some("epoch")).unwrap(),
            Some(MoeHeatMode::Gpu)
        );
        assert_eq!(
            parse_mode_str("X", Some("compare")).unwrap(),
            Some(MoeHeatMode::Compare)
        );
        assert!(parse_mode_str("X", Some("maybe")).is_err());

        assert!(
            MoeHeatConfig {
                pcie_gb_s: 0.0,
                ..cfg
            }
            .validate()
            .is_err()
        );
        assert!(
            MoeHeatConfig {
                ema_decay: 1.0,
                ..cfg
            }
            .validate()
            .is_err()
        );
        assert!(
            MoeHeatConfig {
                epoch_ema_decay: 1.0,
                ..cfg
            }
            .validate()
            .is_err()
        );
        assert!(
            MoeHeatConfig {
                epoch_steps: 0,
                ..cfg
            }
            .validate()
            .is_err()
        );
        assert!(
            MoeHeatGeometry::with_default_granule(40, 8, 16, 1_769_472, 10_880)
                .validate()
                .is_err()
        );
    }

    #[test]
    fn net_reclaimable_bytes_and_granule_aligned_kv_cells_deduct_staging_reserve() {
        let geom = MoeHeatGeometry::with_default_granule(40, 256, 8, 1_769_472, 10_880);
        let cfg = MoeHeatConfig {
            staging_reserve_bytes: 64 * 1024 * 1024,
            pcie_gb_s: 16.0,
            ..MoeHeatConfig::default()
        };
        let tracker = MoeHeatTracker::new(geom, cfg).expect("valid tracker");
        let rep = tracker.report();

        let f10 = rep.fractions[1];
        assert_eq!(f10.evict_pct, 10);
        assert_eq!(f10.gross_evicted_bytes, 1_769_472_000);
        assert_eq!(f10.net_reclaimable_bytes, 1_769_472_000 - 64 * 1024 * 1024);
        let expected_cells =
            ((f10.net_reclaimable_bytes / 10_880) / CELL_GRANULE as u64) * CELL_GRANULE as u64;
        assert_eq!(f10.net_extra_kv_cells, expected_cells);
        assert_eq!(f10.net_extra_kv_cells % CELL_GRANULE as u64, 0);
        assert!(rep.has_shadow);
        assert!(rep.gpu_stats.is_none());
        assert!(rep.epoch_comparison.is_none());
    }

    #[test]
    fn demand_reload_batch_dedup_and_strict_decode_protection_over_saturated_prefill() {
        // 2 layers, 20 experts/layer -> 20% = 4 cold experts per layer (initial tail 16..20).
        let geom = MoeHeatGeometry {
            layers: 2,
            routed_visits_per_token: 2,
            experts_per_layer: 20,
            top_k: 2,
            expert_bytes: 1_000_000,
            kv_bytes_per_cell: 10_000,
            cell_granule: 16,
        };
        let cfg = MoeHeatConfig {
            pcie_gb_s: 20.0,
            staging_reserve_bytes: 0,
            ..MoeHeatConfig::default()
        };
        let mut tracker = MoeHeatTracker::new(geom, cfg).expect("tracker");

        // Edge cases: empty / invalid IDs are safely ignored.
        tracker.observe_layer(0, false, 0, &[0, 1]);
        tracker.observe_layer(99, false, 1, &[0, 1]);
        tracker.observe_layer(0, false, 1, &[-1, 999]);
        assert_eq!(tracker.report().decode_lookups, 0);

        // Saturate prefill heat on experts 0..16 over 64 multi-chunk prefill passes.
        let prefill_ids: Vec<i32> = (0..16).collect();
        for _ in 0..64 {
            for layer in 0..2 {
                tracker.observe_layer(layer, true, 8, &prefill_ids);
            }
        }

        // Batched WindowWalk (m=16): all 16 sequences route to cold experts [18, 19].
        // Batch deduplication must count 2 unique PCIe reloads per layer (4 total), NOT 32!
        let batch_ids: Vec<i32> = std::iter::repeat_n([18, 19], 16).flatten().collect();
        for layer in 0..2 {
            tracker.observe_layer(layer, false, 16, &batch_ids);
        }
        let after_first_batch = tracker.report();
        assert_eq!(after_first_batch.fractions[3].decode_misses, 4);

        // Demand reload promoted [18, 19] into VRAM; even after another saturated prefill burst
        // on 0..16, strict decode dominance must prevent prefill from evicting decode-hot [18, 19],
        // so 10 more batched decode windows on [18, 19] incur ZERO additional misses!
        for _ in 0..16 {
            for layer in 0..2 {
                tracker.observe_layer(layer, true, 8, &prefill_ids);
            }
        }
        for _ in 0..10 {
            for layer in 0..2 {
                tracker.observe_layer(layer, false, 16, &batch_ids);
            }
        }
        let final_rep = tracker.report();
        assert_eq!(final_rep.decode_tokens, 176);
        assert_eq!(final_rep.fractions[3].decode_misses, 4);
        assert_eq!(final_rep.unique_decode_experts_bps, 1_000);
        assert_eq!(final_rep.unique_prefill_experts_bps, 8_000);
        assert_eq!(final_rep.unique_total_experts_bps, 9_000);
        // 10/11 batches hit VRAM -> hit rate = 10/11 = 90.91% (9091 bps).
        assert_eq!(final_rep.fractions[3].decode_hit_rate_bps, 9_091);
    }

    #[test]
    fn monotonic_counter_differ_handles_u32_wraparound_and_independent_phase_decay() {
        let geom = MoeHeatGeometry::with_default_granule(1, 20, 2, 1_000_000, 1_000);
        let cfg = MoeHeatConfig {
            mode: MoeHeatMode::Gpu,
            staging_reserve_bytes: 0,
            ..MoeHeatConfig::default()
        };
        let mut differ = MonotonicCounterDiffer::new(20);
        let mut epoch = MoeHeatEpochTracker::new(geom, cfg).expect("valid epoch tracker");

        // Epoch 1: decode hits experts 0 & 1 near u32::MAX boundary.
        let mut cur_dec = vec![0u32; 20];
        let mut cur_pre = vec![0u32; 20];
        cur_dec[0] = u32::MAX - 1;
        cur_dec[1] = u32::MAX - 1;
        let (dd, dp) = differ.diff_snapshot(&cur_dec, &cur_pre);
        epoch.ingest_epoch_deltas(dd, dp);

        // Epoch 2: wraparound past u32::MAX on experts 0 & 1 (+3 hits each).
        cur_dec[0] = cur_dec[0].wrapping_add(3);
        cur_dec[1] = cur_dec[1].wrapping_add(3);
        let (dd, dp) = differ.diff_snapshot(&cur_dec, &cur_pre);
        assert_eq!(dd[0], 3);
        assert_eq!(dd[1], 3);
        epoch.ingest_epoch_deltas(dd, dp);

        // Epoch 3..20: heavy prefill-only epochs on experts 16..20 must NOT decay decode_ema or
        // put decode-hot experts 0 & 1 into the 20% cold mask.
        for _ in 0..18 {
            for slot in &mut cur_pre[16..20] {
                *slot = slot.wrapping_add(10);
            }
            let (dd, dp) = differ.diff_snapshot(&cur_dec, &cur_pre);
            epoch.ingest_epoch_deltas(dd, dp);
        }

        let cold20 = epoch.cold_mask_for_pct(20);
        assert!(!cold20[0] && !cold20[1], "decode-hot experts stay resident");
        let rep = epoch.report(Some(MoeHeatGpuStats {
            device_bytes: 160,
            pinned_bytes: 320,
            epochs_enqueued: 20,
            epochs_completed: 20,
            graph_replays: 50,
            ..MoeHeatGpuStats::default()
        }));
        assert!(!rep.has_shadow);
        assert_eq!(rep.gpu_stats.unwrap().graph_replays, 50);
    }

    #[test]
    fn compare_mode_tracks_cold_overlap_false_cold_and_extra_pcie_bytes() {
        let geom = MoeHeatGeometry::with_default_granule(1, 20, 2, 1_000_000, 1_000);
        let cfg = MoeHeatConfig {
            mode: MoeHeatMode::Compare,
            epoch_steps: 4,
            staging_reserve_bytes: 0,
            ..MoeHeatConfig::default()
        };
        let mut tracker = MoeHeatTracker::new(geom, cfg).expect("valid compare tracker");

        // Run a steady skewed workload across several epochs.
        for step in 0..32i32 {
            let hot_a = step % 4;
            let hot_b = (step + 1) % 4;
            tracker.observe_layer(0, false, 1, &[hot_a, hot_b]);
            tracker.on_step_end(false);
        }
        // Introduce a working-set shift hitting formerly cold experts 18 & 19 mid-epoch.
        for _ in 0..4 {
            tracker.observe_layer(0, false, 1, &[18, 19]);
            tracker.on_step_end(false);
        }

        let rep = tracker.report();
        assert!(rep.has_shadow);
        let cmp = rep.epoch_comparison.expect("compare report present");
        let t20 = cmp[3];
        assert_eq!(t20.evict_pct, 20);
        assert!(t20.cold_overlap_bps <= 10_000);
        assert!(t20.false_cold_rate_bps <= 10_000);
        assert_eq!(
            t20.extra_decode_pcie_bytes,
            (t20.epoch_decode_misses as i64 - rep.fractions[3].decode_misses as i64) * 1_000_000
        );
    }

    #[test]
    fn looped_routed_visits_normalize_tokens_without_underreporting_reload_cost() {
        // 4 physical layers: layers 0 and 3 visited 1x/token, core layers 1 and 2 visited 3x/token
        // -> 8 routed visits per token (mirrors Inkling2's looped core structure).
        let geom = MoeHeatGeometry::with_default_granule(4, 20, 2, 1_000_000, 10_000)
            .with_routed_visits_per_token(8);
        let cfg = MoeHeatConfig {
            mode: MoeHeatMode::Exact,
            staging_reserve_bytes: 0,
            pcie_gb_s: 20.0,
            ..MoeHeatConfig::default()
        };
        let mut tracker = MoeHeatTracker::new(geom, cfg).expect("tracker");
        let mut epoch = MoeHeatEpochTracker::new(geom, cfg).expect("epoch");

        let mut decode_deltas = vec![0u32; 4 * 20];
        let mut prefill_deltas = vec![0u32; 4 * 20];
        // 10 decode tokens across all 8 visits/token.
        for _ in 0..10 {
            for &phys in &[0usize, 1, 2, 1, 2, 1, 2, 3] {
                tracker.observe_layer(phys, false, 1, &[0, 1]);
                decode_deltas[phys * 20] += 1;
                decode_deltas[phys * 20 + 1] += 1;
            }
            tracker.on_step_end(false);
        }
        // 1 prefill chunk of 4 tokens across all 8 visits/token.
        for &phys in &[0usize, 1, 2, 1, 2, 1, 2, 3] {
            tracker.observe_layer(phys, true, 4, &[2, 3, 2, 3, 2, 3, 2, 3]);
            prefill_deltas[phys * 20 + 2] += 4;
            prefill_deltas[phys * 20 + 3] += 4;
        }
        tracker.on_step_end(true);
        epoch.ingest_epoch_deltas(&decode_deltas, &prefill_deltas);

        let exact_rep = tracker.report();
        let epoch_rep = epoch.report(None);
        // True token count is 10 decode / 4 prefill, NOT 30 decode / 12 prefill from core layers.
        assert_eq!(exact_rep.decode_tokens, 10);
        assert_eq!(exact_rep.prefill_tokens, 4);
        assert_eq!(exact_rep.decode_lookups, 10 * 8 * 2);
        assert_eq!(exact_rep.prefill_lookups, 4 * 8 * 2);
        assert_eq!(epoch_rep.decode_tokens, 10);
        assert_eq!(epoch_rep.prefill_tokens, 4);
        assert_eq!(epoch_rep.decode_lookups, 10 * 8 * 2);
        assert_eq!(epoch_rep.prefill_lookups, 4 * 8 * 2);
    }

    #[test]
    fn empirical_chunk_ema_and_last_seen_epochs_track_phases_independently() {
        let geom = MoeHeatGeometry::with_default_granule(1, 8, 2, 1 << 20, 10_880);
        let cfg = MoeHeatConfig {
            mode: MoeHeatMode::Gpu,
            epoch_ema_decay: 0.5,
            staging_reserve_bytes: 0,
            ..MoeHeatConfig::default()
        };
        let mut heat = MoeHeatEpochTracker::new(geom, cfg).expect("heat");
        let zeros = vec![0u32; 8];

        // Zero-activity epoch must not advance epochs_ingested or timestamps.
        heat.ingest_epoch_deltas(&zeros, &zeros);
        assert_eq!(heat.epochs_ingested(), 0);
        assert_eq!(heat.last_seen_epoch(0), 0);

        // Epoch 1: prefill hits expert 0 & 1.
        let mut pre = vec![0u32; 8];
        pre[0] = 10;
        pre[1] = 10;
        heat.ingest_epoch_deltas(&zeros, &pre);
        assert_eq!(heat.epochs_ingested(), 1);
        assert_eq!(heat.prefill_last_epoch()[0], 1);
        assert_eq!(heat.decode_last_epoch()[0], 0);
        let chunk_ema_after_1 = heat.prefill_chunk_ema()[0];
        assert!((chunk_ema_after_1 - 1.0).abs() < 1e-6);

        // Epoch 2: decode-only hits expert 2 -> must NOT decay prefill_chunk_ema!
        let mut dec = vec![0u32; 8];
        dec[2] = 4;
        dec[3] = 4;
        heat.ingest_epoch_deltas(&dec, &zeros);
        assert_eq!(heat.epochs_ingested(), 2);
        assert_eq!(heat.prefill_chunk_ema()[0], chunk_ema_after_1);
        assert_eq!(heat.decode_last_epoch()[2], 2);
        assert_eq!(heat.last_seen_epoch(2), 2);
        assert_eq!(heat.last_seen_epoch(0), 1);

        // Epoch 3: prefill hits expert 0 again (not 1) -> expert 0 rises, expert 1 decays by 0.5.
        let mut pre2 = vec![0u32; 8];
        pre2[0] = 10;
        pre2[4] = 10;
        heat.ingest_epoch_deltas(&zeros, &pre2);
        assert_eq!(heat.epochs_ingested(), 3);
        assert!((heat.prefill_chunk_ema()[0] - 1.5).abs() < 1e-6);
        assert!((heat.prefill_chunk_ema()[1] - 0.5).abs() < 1e-6);
        assert!((0.0..=1.0).contains(&heat.empirical_prefill_chunk_prob(0)));
        assert_eq!(heat.prefill_last_epoch()[0], 3);
        assert_eq!(heat.prefill_last_epoch()[1], 1);
    }

    #[test]
    fn tracker_getters_and_counts_snapshot_validate_geometry() {
        let geom = MoeHeatGeometry::with_default_granule(2, 4, 2, 1 << 20, 1024);
        let cfg = MoeHeatConfig::default();
        let mut tracker = MoeHeatTracker::new(geom, cfg).expect("tracker");
        tracker.observe_layer(0, false, 1, &[1, 3]);
        tracker.observe_layer(1, true, 1, &[0, 2]);
        assert_eq!(tracker.experts_per_layer(), 4);
        assert_eq!(tracker.decode_counts(), &[0, 1, 0, 1, 0, 0, 0, 0]);
        assert_eq!(tracker.prefill_counts(), &[0, 0, 0, 0, 1, 0, 1, 0]);

        let snap = MoeHeatCountsSnapshot::from_slices(
            vec![1, 3],
            4,
            tracker.decode_counts(),
            tracker.prefill_counts(),
        )
        .expect("valid snapshot");
        assert_eq!(snap.layers, 2);
        assert_eq!(snap.experts_per_layer, 4);
        assert_eq!(snap.layer_map, vec![1, 3]);
        assert_eq!(snap.decode_counts[1], 1);
        assert_eq!(snap.prefill_counts[6], 1);

        let err = MoeHeatCountsSnapshot::from_slices(vec![1], 4, &[0; 8], &[0; 8]);
        assert!(err.is_err());
    }
}
