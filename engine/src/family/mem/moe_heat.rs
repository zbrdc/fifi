//! Model-agnostic routed-MoE working-set heat tracker and causal demand-reloading shadow cache.
//!
//! Opt-in via `FIFI_MOE_HEAT_TELEMETRY=1` (default off). Observes live router expert selections
//! per layer across decode and prefill passes without evicting weights or altering outputs,
//! maintaining separate decode and prefill heat profiles (with strict decode dominance so
//! prefill-only experts never displace active decode experts) and causal demand-reloading shadow
//! caches at 5%, 10%, 15%, and 20% eviction fractions with within-batch deduplication.

use crate::EngError;
use crate::family::cell_pool::CELL_GRANULE;

/// Shadow eviction fractions evaluated simultaneously (in percent of routed experts per layer).
pub(crate) const SHADOW_EVICT_PCTS: [u8; 4] = [5, 10, 15, 20];

/// Default effective pinned H2D PCIe transfer rate (GB/s) for projected reload latency.
pub(crate) const DEFAULT_PCIE_GB_S: f64 = 16.0;

/// Default staging buffer + eviction metadata reserve (MiB) deducted from gross evicted bytes.
pub(crate) const DEFAULT_STAGING_RESERVE_MIB: u64 = 64;

const DEFAULT_EMA_DECAY: f32 = 0.95;

fn bad_request(detail: impl Into<String>) -> EngError {
    EngError::BadRequest(format!("moe_heat: {}", detail.into()))
}

fn parse_bool_str(name: &str, raw: Option<&str>) -> Result<bool, EngError> {
    match raw {
        None => Ok(false),
        Some(v) if v == "1" || v.eq_ignore_ascii_case("true") || v.eq_ignore_ascii_case("on") => {
            Ok(true)
        }
        Some(v) if v == "0" || v.eq_ignore_ascii_case("false") || v.eq_ignore_ascii_case("off") => {
            Ok(false)
        }
        Some(v) => Err(bad_request(format!("invalid {name}={v:?}"))),
    }
}

fn parse_bool_env(name: &str) -> Result<bool, EngError> {
    match std::env::var(name) {
        Err(std::env::VarError::NotPresent) => Ok(false),
        Err(e) => Err(bad_request(format!("{name}: {e}"))),
        Ok(v) => parse_bool_str(name, Some(&v)),
    }
}

/// Validated configuration for [`MoeHeatTracker`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct MoeHeatConfig {
    pub(crate) ema_decay: f32,
    pub(crate) pcie_gb_s: f64,
    pub(crate) staging_reserve_bytes: u64,
}

impl Default for MoeHeatConfig {
    fn default() -> Self {
        Self {
            ema_decay: DEFAULT_EMA_DECAY,
            pcie_gb_s: DEFAULT_PCIE_GB_S,
            staging_reserve_bytes: DEFAULT_STAGING_RESERVE_MIB * 1024 * 1024,
        }
    }
}

impl MoeHeatConfig {
    /// Reads opt-in telemetry settings from process environment variables.
    /// Returns `Ok(None)` when `FIFI_MOE_HEAT_TELEMETRY` is unset or off.
    pub(crate) fn from_env() -> Result<Option<Self>, EngError> {
        if !parse_bool_env("FIFI_MOE_HEAT_TELEMETRY")? {
            return Ok(None);
        }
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
        let staging_reserve_bytes = staging_mib
            .checked_mul(1024 * 1024)
            .ok_or_else(|| bad_request("FIFI_MOE_HEAT_STAGING_MIB overflows u64"))?;
        let cfg = Self {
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
            experts_per_layer,
            top_k,
            expert_bytes,
            kv_bytes_per_cell,
            cell_granule: CELL_GRANULE as u64,
        }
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
    pub(crate) fractions: [MoeShadowFractionReport; 4],
}

#[derive(Clone, Debug)]
struct ShadowTierState {
    evict_pct: u8,
    evicted_per_layer: usize,
    /// Flattened `[layer * experts_per_layer + expert]`: true when shadow-evicted to host.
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

/// Online routed-MoE heat collector and causal demand-reloading shadow cache evaluator.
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
}

impl MoeHeatTracker {
    pub(crate) fn new(geom: MoeHeatGeometry, cfg: MoeHeatConfig) -> Result<Self, EngError> {
        geom.validate()?;
        cfg.validate()?;
        let total = geom
            .layers
            .checked_mul(geom.experts_per_layer)
            .ok_or_else(|| bad_request("layers * experts_per_layer overflows usize"))?;
        let shadow = SHADOW_EVICT_PCTS
            .map(|pct| ShadowTierState::new(pct, geom.layers, geom.experts_per_layer));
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
        })
    }

    /// Strict decode-dominant coldness ordering: smaller tuple = colder (evicted first).
    /// Any expert with active decode heat (`decode_ema > 0` or `decode_counts > 0`) strictly
    /// outranks prefill-only experts so prefill traffic never evicts active decode experts.
    fn is_colder(&self, base: usize, a: usize, b: usize) -> bool {
        let fa = base + a;
        let fb = base + b;
        self.decode_ema[fa]
            .total_cmp(&self.decode_ema[fb])
            .then_with(|| self.decode_counts[fa].cmp(&self.decode_counts[fb]))
            .then_with(|| self.prefill_ema[fa].total_cmp(&self.prefill_ema[fb]))
            .then_with(|| self.prefill_counts[fa].cmp(&self.prefill_counts[fb]))
            .then_with(|| b.cmp(&a))
            .is_lt()
    }

    /// Observes routed expert IDs (`[n_tokens * top_k]`) for one routed layer pass.
    ///
    /// Evaluation is strictly causal:
    /// 1. Every lookup in the batch is checked against the shadow resident set *before* any
    ///    heat update or promotion.
    /// 2. Multiple tokens in the same layer-batch routing to the same cold expert count as
    ///    one unique PCIe reload transfer (batch deduplication).
    /// 3. Heat is updated separately for decode vs. prefill, and each missed expert is
    ///    demand-reloaded into the shadow resident set by evicting the coldest resident expert
    ///    not active in the current batch (so subsequent tokens do not double-count reloads).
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

        // Collect valid lookups and batch-deduplicated unique experts for this layer pass.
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
                let flat = base + e;
                for tier in &mut self.shadow {
                    if !tier.cold[flat] {
                        tier.decode_lookup_hits += 1;
                    }
                }
            }
        }
        if valid_lookups == 0 {
            return;
        }

        // 1. Causal batch-deduplicated miss counting (before updating heat or shadow residency).
        let mut batch_misses: [Vec<usize>; 4] = std::array::from_fn(|_| Vec::new());
        for (ti, tier) in self.shadow.iter_mut().enumerate() {
            if tier.evicted_per_layer == 0 {
                continue;
            }
            for &e in &self.unique_in_batch {
                if tier.cold[base + e] {
                    if is_prefill {
                        tier.prefill_misses += 1;
                    } else {
                        tier.decode_misses += 1;
                    }
                    batch_misses[ti].push(e);
                }
            }
        }

        // 2. Update separate decode vs. prefill heat profiles.
        let decay = self.cfg.ema_decay;
        let inc = 1.0 / (n_tokens as f32);
        if is_prefill {
            self.layer_prefill_tokens[layer_idx] += n_tokens as u64;
            self.prefill_lookups += valid_lookups;
            for v in &mut self.prefill_ema[base..base + experts] {
                *v *= decay;
            }
            for &raw in expert_ids {
                if raw >= 0 && (raw as usize) < experts {
                    let flat = base + raw as usize;
                    self.prefill_counts[flat] += 1;
                    self.prefill_ema[flat] += inc;
                }
            }
        } else {
            self.layer_decode_tokens[layer_idx] += n_tokens as u64;
            self.decode_lookups += valid_lookups;
            for v in &mut self.decode_ema[base..base + experts] {
                *v *= decay;
            }
            for &raw in expert_ids {
                if raw >= 0 && (raw as usize) < experts {
                    let flat = base + raw as usize;
                    self.decode_counts[flat] += 1;
                    self.decode_ema[flat] += inc;
                }
            }
        }

        // 3. Demand-reload missed experts into each shadow resident set, evicting the coldest
        //    resident expert (preferring experts not active in this batch, and protecting decode
        //    heat over prefill-only experts via `is_colder`).
        for (ti, missed) in batch_misses.iter().enumerate() {
            if missed.is_empty() {
                continue;
            }
            for &e in missed {
                let mut victim_non_batch: Option<usize> = None;
                let mut victim_any: Option<usize> = None;
                for cand in 0..experts {
                    if self.shadow[ti].cold[base + cand] || cand == e {
                        continue;
                    }
                    if !self.seen_in_batch[cand]
                        && victim_non_batch
                            .is_none_or(|cur| self.is_colder(base, cand, cur))
                    {
                        victim_non_batch = Some(cand);
                    }
                    if victim_any.is_none_or(|cur| self.is_colder(base, cand, cur)) {
                        victim_any = Some(cand);
                    }
                }
                if let Some(victim) = victim_non_batch.or(victim_any) {
                    // Protect decode-hot resident experts from being evicted by a prefill-only pass.
                    if is_prefill && self.is_colder(base, e, victim) {
                        continue;
                    }
                    self.shadow[ti].cold[base + victim] = true;
                    self.shadow[ti].cold[base + e] = false;
                }
            }
        }

        for &e in &self.unique_in_batch {
            self.seen_in_batch[e] = false;
        }
    }

    /// Produces a portable snapshot suitable for Prometheus `/metrics`.
    pub(crate) fn report(&self) -> MoeHeatReport {
        let layers = self.geom.layers;
        let experts = self.geom.experts_per_layer;
        let total_experts = (layers * experts) as u64;
        let decode_tokens = self.layer_decode_tokens.iter().copied().max().unwrap_or(0);
        let prefill_tokens = self.layer_prefill_tokens.iter().copied().max().unwrap_or(0);

        let mut unique_decode = 0u64;
        let mut unique_prefill = 0u64;
        let mut unique_total = 0u64;
        for i in 0..(layers * experts) {
            let d = self.decode_counts[i] > 0;
            let p = self.prefill_counts[i] > 0;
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
        let denom = total_experts.max(1) as f64;
        let pcie_bytes_per_us = self.cfg.pcie_gb_s * 1_000.0;

        let fractions = std::array::from_fn(|i| {
            let tier = &self.shadow[i];
            let evicted_experts = (tier.evicted_per_layer * layers) as u64;
            let gross_evicted_bytes = evicted_experts.saturating_mul(self.geom.expert_bytes);
            let net_reclaimable_bytes =
                gross_evicted_bytes.saturating_sub(self.cfg.staging_reserve_bytes);
            let raw_cells = net_reclaimable_bytes / self.geom.kv_bytes_per_cell;
            let net_extra_kv_cells = (raw_cells / self.geom.cell_granule) * self.geom.cell_granule;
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

        MoeHeatReport {
            expert_bytes: self.geom.expert_bytes,
            kv_bytes_per_cell: self.geom.kv_bytes_per_cell,
            staging_reserve_bytes: self.cfg.staging_reserve_bytes,
            decode_tokens,
            prefill_tokens,
            decode_lookups: self.decode_lookups,
            prefill_lookups: self.prefill_lookups,
            unique_decode_experts_bps: ((unique_decode as f64 * 10_000.0) / denom).round() as u64,
            unique_prefill_experts_bps: ((unique_prefill as f64 * 10_000.0) / denom).round() as u64,
            unique_total_experts_bps: ((unique_total as f64 * 10_000.0) / denom).round() as u64,
            fractions,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_config_bool_parsing_and_validation_fail_closed() {
        let cfg = MoeHeatConfig::default();
        assert!(cfg.validate().is_ok());

        assert!(!parse_bool_str("X", None).unwrap());
        assert!(parse_bool_str("X", Some("1")).unwrap());
        assert!(!parse_bool_str("X", Some("0")).unwrap());
        assert!(parse_bool_str("X", Some("maybe")).is_err());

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

        // 10% of 256 = 25 experts/layer -> 1,000 experts gross = 1,769,472,000 B.
        let f10 = rep.fractions[1];
        assert_eq!(f10.evict_pct, 10);
        assert_eq!(f10.gross_evicted_bytes, 1_769_472_000);
        assert_eq!(f10.net_reclaimable_bytes, 1_769_472_000 - 64 * 1024 * 1024);
        let expected_cells =
            ((f10.net_reclaimable_bytes / 10_880) / CELL_GRANULE as u64) * CELL_GRANULE as u64;
        assert_eq!(f10.net_extra_kv_cells, expected_cells);
        assert_eq!(f10.net_extra_kv_cells % CELL_GRANULE as u64, 0);

        // Oversized staging reserve saturates cleanly to zero without underflow.
        let tiny_geom = MoeHeatGeometry::with_default_granule(1, 10, 2, 1_024, 1_024);
        let huge_reserve = MoeHeatConfig {
            staging_reserve_bytes: 1_000_000,
            ..cfg
        };
        let tiny_rep = MoeHeatTracker::new(tiny_geom, huge_reserve)
            .expect("tiny")
            .report();
        assert_eq!(tiny_rep.fractions[0].gross_evicted_bytes, 0);
        assert_eq!(tiny_rep.fractions[3].net_reclaimable_bytes, 0);
        assert_eq!(tiny_rep.fractions[3].net_extra_kv_cells, 0);
    }

    #[test]
    fn demand_reload_batch_dedup_and_strict_decode_protection_over_saturated_prefill() {
        // 2 layers, 20 experts/layer -> 20% = 4 cold experts per layer (initial tail 16..20).
        let geom = MoeHeatGeometry {
            layers: 2,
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
}
