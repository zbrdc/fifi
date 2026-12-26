//! Shared variable-stride raw-byte cold-staging layout planner and absent-expert request
//! coalescing composed directly over [`super::LayerBlockTable`].
//!
//! Residency tracking, slot mapping, generation fences, reader pins, and poison handling stay
//! exclusively in [`super::LayerBlockTable`]. This module provides ONLY the orthogonal staging
//! layout and routing deduplication helpers:
//! - [`RawStagePoolPlan`] and [`RawStageBankLayout`] carve 256-byte-aligned `[gate, up, down]`
//!   projection sub-ranges dynamically inside a shared `[RawStageBank; 2]` arena (`32 MiB` per
//!   ping-pong bank for a `64 MiB` reserve) across heterogeneous quant triples. Neither type splits
//!   the reserve across distinct triples.
//! - [`RouteCoalescer`] reuses [`ExpertGroupPlan`] over [`super::LayerBlockTable`] (or a direct
//!   `expert_to_slot` slice) to deduplicate absent-expert picks across multi-row batches
//!   and multi-session windows. Thus each unique absent `(layer, expert)` crosses PCIe once per
//!   batch while sharing the staged slice across all matching token rows.

use crate::EngError;
use crate::env_switch::parse_tri_state_bool;
use crate::expert_tier::{BlockBacking, LayerBlockTable};
use crate::family::expert_group_plan::{
    ExpertGroupPlan, ExpertGroupScratch, GroupPlanConfig, ResidencyTier,
};

/// CUDA allocation alignment preserved for every dynamically carved `[gate, up, down]` sub-range.
pub const RAW_STAGE_ALIGNMENT: usize = 256;

/// Environment variable controlling the shared variable-stride raw-byte cold-staging pool.
pub const ENV_EXPERT_RAW_STAGE_POOL: &str = "FIFI_EXPERT_RAW_STAGE_POOL";

/// Qualification default for [`ENV_EXPERT_RAW_STAGE_POOL`] (`false` until hardware-qualified).
pub const QUALIFIED_DEFAULT_EXPERT_RAW_STAGE_POOL: bool = false;

/// Parses [`ENV_EXPERT_RAW_STAGE_POOL`] into a tri-state `Option<bool>` override.
pub fn parse_raw_stage_pool_override(raw: Option<&str>) -> Result<Option<bool>, EngError> {
    parse_tri_state_bool(ENV_EXPERT_RAW_STAGE_POOL, raw, true).map_err(EngError::BadRequest)
}

/// Resolves [`ENV_EXPERT_RAW_STAGE_POOL`] against [`QUALIFIED_DEFAULT_EXPERT_RAW_STAGE_POOL`].
pub fn parse_raw_stage_pool(raw: Option<&str>) -> Result<bool, EngError> {
    Ok(parse_raw_stage_pool_override(raw)?.unwrap_or(QUALIFIED_DEFAULT_EXPERT_RAW_STAGE_POOL))
}

/// Reads [`ENV_EXPERT_RAW_STAGE_POOL`] from the process environment using its tri-state override.
pub fn raw_stage_pool_from_env() -> Result<bool, EngError> {
    let raw = match std::env::var(ENV_EXPERT_RAW_STAGE_POOL) {
        Ok(val) => Some(val),
        Err(std::env::VarError::NotPresent) => None,
        Err(std::env::VarError::NotUnicode(_)) => {
            return Err(EngError::BadRequest(format!(
                "invalid non-UTF-8 value for {ENV_EXPERT_RAW_STAGE_POOL}"
            )));
        }
    };
    parse_raw_stage_pool(raw.as_deref())
}

/// Lightweight telemetry counters for shared raw-byte cold staging and route coalescing.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StagePoolTelemetry {
    pub raw_stage_batches: u64,
    pub coalesced_fetches: u64,
    pub coalesced_transfers_saved: u64,
}

impl StagePoolTelemetry {
    pub fn record_raw_stage_batch(&mut self) {
        self.raw_stage_batches = self.raw_stage_batches.saturating_add(1);
    }

    pub fn record_coalesced_window(&mut self, unique_absent: usize, transfers_saved: usize) {
        self.coalesced_fetches = self.coalesced_fetches.saturating_add(unique_absent as u64);
        self.coalesced_transfers_saved = self
            .coalesced_transfers_saved
            .saturating_add(transfers_saved as u64);
    }
}

/// 256-byte-aligned `[gate, up, down]` sub-range layout carved dynamically inside one raw bank.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RawStageBankLayout {
    pub bank_bytes: usize,
    pub slots: usize,
    pub slice_bytes: [usize; 3],
    pub offsets: [usize; 3],
    pub lengths: [usize; 3],
    pub used_bytes: usize,
}

impl RawStageBankLayout {
    /// Exact byte span required to place `slots` experts with 256-byte aligned `[gate, up, down]`
    /// sub-ranges and format-exact contiguous strides `slice_bytes[0..3]`.
    pub fn required_bytes_for_slots(
        slice_bytes: [usize; 3],
        slots: usize,
    ) -> Result<([usize; 3], [usize; 3], usize), EngError> {
        if slots == 0 || slice_bytes.contains(&0) {
            return Err(EngError::BadRequest(
                "raw stage layout: slots and slice_bytes must be non-zero".into(),
            ));
        }
        let err = || EngError::BadRequest("raw stage layout byte arithmetic overflows".into());
        let len0 = slots.checked_mul(slice_bytes[0]).ok_or_else(err)?;
        let len1 = slots.checked_mul(slice_bytes[1]).ok_or_else(err)?;
        let len2 = slots.checked_mul(slice_bytes[2]).ok_or_else(err)?;
        let off0 = 0usize;
        let off1 = len0
            .checked_next_multiple_of(RAW_STAGE_ALIGNMENT)
            .ok_or_else(err)?;
        let off2 = off1
            .checked_add(len1)
            .and_then(|v| v.checked_next_multiple_of(RAW_STAGE_ALIGNMENT))
            .ok_or_else(err)?;
        let used = off2.checked_add(len2).ok_or_else(err)?;
        Ok(([off0, off1, off2], [len0, len1, len2], used))
    }

    /// Computes the maximum `slots` in `top_k..=max_slots` whose 256-byte-aligned projections fit
    /// inside `bank_bytes`.
    pub fn plan(
        bank_bytes: usize,
        top_k: usize,
        max_slots: usize,
        slice_bytes: [usize; 3],
    ) -> Result<Self, EngError> {
        if top_k == 0 || max_slots < top_k {
            return Err(EngError::BadRequest(format!(
                "raw stage layout: invalid slot bounds top_k={top_k}, max_slots={max_slots}"
            )));
        }
        let expert_sum = slice_bytes[0]
            .checked_add(slice_bytes[1])
            .and_then(|v| v.checked_add(slice_bytes[2]))
            .ok_or_else(|| EngError::BadRequest("raw stage layout: slice sum overflows".into()))?;
        if expert_sum == 0 {
            return Err(EngError::BadRequest(
                "raw stage layout: expert_sum must be positive".into(),
            ));
        }
        let (_, _, min_need) = Self::required_bytes_for_slots(slice_bytes, top_k)?;
        if bank_bytes < min_need {
            return Err(EngError::MemoryPlan(format!(
                "raw stage bank ({bank_bytes} B) below minimum {min_need} B for top_k={top_k}"
            )));
        }
        let upper = (bank_bytes / expert_sum).clamp(top_k, max_slots);
        for candidate in (top_k..=upper).rev() {
            let (offsets, lengths, used_bytes) =
                Self::required_bytes_for_slots(slice_bytes, candidate)?;
            if used_bytes <= bank_bytes {
                return Ok(Self {
                    bank_bytes,
                    slots: candidate,
                    slice_bytes,
                    offsets,
                    lengths,
                    used_bytes,
                });
            }
        }
        Err(EngError::MemoryPlan(
            "raw stage layout: failed to fit candidate slot count".into(),
        ))
    }
}

/// Sizing plan for the shared double-buffered `[RawStageBank; 2]` arena and shared pinned DMA ring.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RawStagePoolPlan {
    pub bank_bytes: usize,
    pub total_device_bytes: u64,
    pub max_expert_bytes: usize,
    pub max_slice_bytes: usize,
    pub pinned_ring_slot_bytes: usize,
    pub pinned_ring_total_bytes: u64,
}

impl RawStagePoolPlan {
    /// Plans `[RawStageBank; 2]` (`staging_reserve_bytes / 2` per bank, floored at `top_k` capacity
    /// across all layer `slice_triples`) plus one shared pinned host ring across all triples.
    pub fn new(
        staging_reserve_bytes: u64,
        top_k: usize,
        ring_batch: usize,
        ring_depth: usize,
        slice_triples: &[[usize; 3]],
    ) -> Result<Self, EngError> {
        if slice_triples.is_empty() || top_k == 0 || ring_batch == 0 || ring_depth == 0 {
            return Err(EngError::BadRequest(
                "raw stage pool plan requires non-empty triples and positive top_k/ring bounds"
                    .into(),
            ));
        }
        let err = || EngError::BadRequest("raw stage pool byte calculation overflows".into());
        let mut min_bank = 0usize;
        let mut max_expert_bytes = 0usize;
        let mut max_slice_bytes = 0usize;
        for &triple in slice_triples {
            let (_, _, need_top_k) = RawStageBankLayout::required_bytes_for_slots(triple, top_k)?;
            min_bank = min_bank.max(need_top_k);
            let exp = triple[0]
                .checked_add(triple[1])
                .and_then(|v| v.checked_add(triple[2]))
                .ok_or_else(err)?;
            max_expert_bytes = max_expert_bytes.max(exp);
            max_slice_bytes = max_slice_bytes.max(triple[0].max(triple[1]).max(triple[2]));
        }
        let half_reserve = usize::try_from(staging_reserve_bytes / 2).map_err(|_| err())?;
        let aligned_half = (half_reserve / RAW_STAGE_ALIGNMENT) * RAW_STAGE_ALIGNMENT;
        let bank_bytes = aligned_half
            .max(min_bank)
            .checked_next_multiple_of(RAW_STAGE_ALIGNMENT)
            .ok_or_else(err)?;
        let batch_slice_bytes = max_slice_bytes.checked_mul(ring_batch).ok_or_else(err)?;
        let pinned_ring_slot_bytes = batch_slice_bytes.max(max_expert_bytes);
        let pinned_ring_total_bytes = (pinned_ring_slot_bytes as u64)
            .checked_mul(ring_depth as u64)
            .ok_or_else(err)?;
        Ok(Self {
            bank_bytes,
            total_device_bytes: (bank_bytes as u64) * 2,
            max_expert_bytes,
            max_slice_bytes,
            pinned_ring_slot_bytes,
            pinned_ring_total_bytes,
        })
    }

    /// For a checkpoint with `n_distinct_triples` triples, compares
    /// `(legacy_split_slots_per_bank, shared_raw_slots_per_bank)` for a layer triple
    /// under `staging_reserve_bytes`.
    pub fn split_vs_shared_slots(
        staging_reserve_bytes: u64,
        n_distinct_triples: usize,
        top_k: usize,
        max_slots: usize,
        slice_bytes: [usize; 3],
        widest_expert_bytes: u64,
    ) -> Result<(usize, usize), EngError> {
        let split_per_bank = staging_reserve_bytes / (n_distinct_triples.max(1) as u64 * 2);
        let split_raw = (split_per_bank / widest_expert_bytes.max(1)) as usize;
        let split_slots = split_raw.clamp(top_k, max_slots);
        let pool = Self::new(staging_reserve_bytes, top_k, 4, 4, &[slice_bytes])?;
        let shared = RawStageBankLayout::plan(pool.bank_bytes, top_k, max_slots, slice_bytes)?;
        Ok((split_slots, shared.slots))
    }
}

/// Summary of one batch/window route coalescing pass.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CoalescedBatchStats {
    pub total_picks: usize,
    pub resident_hits: usize,
    pub absent_pick_refs: usize,
    pub unique_absent_experts: usize,
    pub coalesced_transfers_saved: usize,
    pub fault_picks: usize,
}

/// Prices effective per-row PCIe transfer cost before and after absent-expert request coalescing.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CoalescedTransferCost {
    pub uncoalesced_bytes: u64,
    pub coalesced_bytes: u64,
    pub saved_bytes: u64,
    pub bytes_per_token: f64,
    pub ms_per_token: f64,
}

/// Prices a coalesced cold-staging batch across `active_rows` tokens at `pcie_bw_gb_s` GB/s.
/// Effective per-token transfer cost across concurrent sequences and verification windows.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(not(test), allow(dead_code))]
struct AmortizedPassCost {
    streamed_bytes: u64,
    bw_gb_s: f64,
    active_rows: usize,
    verify_rows: usize,
    effective_rows: usize,
    pass_ms: f64,
    bytes_per_token: f64,
    ms_per_token: f64,
    tokens_per_second: f64,
}

fn amortized_pass_cost(
    streamed_bytes: u64,
    bw_gb_s: f64,
    active_rows: usize,
    verify_rows: usize,
) -> Result<AmortizedPassCost, EngError> {
    if !bw_gb_s.is_finite() || bw_gb_s <= 0.0 {
        return Err(EngError::BadRequest(format!(
            "dense layer stream: bandwidth {bw_gb_s} GB/s must be finite and positive"
        )));
    }
    if active_rows == 0 || verify_rows == 0 {
        return Err(EngError::BadRequest(format!(
            "dense layer stream: active_rows ({active_rows}) and verify_rows ({verify_rows}) must be positive"
        )));
    }
    let effective_rows = active_rows.checked_mul(verify_rows).ok_or_else(|| {
        EngError::BadRequest("dense layer stream: active_rows * verify_rows overflows usize".into())
    })?;
    let pass_seconds = streamed_bytes as f64 / (bw_gb_s * 1e9);
    let pass_ms = pass_seconds * 1e3;
    let denom = effective_rows as f64;
    let bytes_per_token = streamed_bytes as f64 / denom;
    let ms_per_token = pass_ms / denom;
    let tokens_per_second = if pass_seconds > 0.0 {
        denom / pass_seconds
    } else {
        f64::INFINITY
    };
    Ok(AmortizedPassCost {
        streamed_bytes,
        bw_gb_s,
        active_rows,
        verify_rows,
        effective_rows,
        pass_ms,
        bytes_per_token,
        ms_per_token,
        tokens_per_second,
    })
}

pub fn estimate_coalesced_transfer_cost(
    stats: CoalescedBatchStats,
    expert_bytes: u64,
    pcie_bw_gb_s: f64,
    active_rows: usize,
) -> Result<CoalescedTransferCost, EngError> {
    let uncoalesced_bytes = (stats.absent_pick_refs as u64).saturating_mul(expert_bytes);
    let coalesced_bytes = (stats.unique_absent_experts as u64).saturating_mul(expert_bytes);
    let saved_bytes = uncoalesced_bytes.saturating_sub(coalesced_bytes);
    let per_row = amortized_pass_cost(coalesced_bytes, pcie_bw_gb_s, active_rows.max(1), 1)?;
    Ok(CoalescedTransferCost {
        uncoalesced_bytes,
        coalesced_bytes,
        saved_bytes,
        bytes_per_token: per_row.bytes_per_token,
        ms_per_token: per_row.ms_per_token,
    })
}

/// Zero-allocation-after-warmup absent-expert deduplicator and grouped table builder backed by
/// [`ExpertGroupPlan`] and composed over [`LayerBlockTable`].
#[derive(Debug, Default)]
pub struct RouteCoalescer {
    group_scratch: ExpertGroupScratch,
    group_plan: ExpertGroupPlan,
    active_entries: Vec<(u32, u32, u32)>,
    bank_counts: Vec<u32>,
    bank_cursors: Vec<u32>,
    pub slot_ids: Vec<i32>,
    pub cold_idx_of_pick: Vec<i32>,
    pub cold_unique: Vec<u16>,
    pub ids_dst: Vec<i32>,
    pub expert_bounds: Vec<i32>,
}

impl RouteCoalescer {
    fn scan_host_picks(
        &mut self,
        top_k: usize,
        n_experts: usize,
        host_ids: &[i32],
        expert_to_slot: Option<&[i32]>,
    ) -> (usize, usize) {
        let total_picks = host_ids.len();
        self.slot_ids.clear();
        self.slot_ids.resize(total_picks, -1);
        self.cold_idx_of_pick.clear();
        self.cold_idx_of_pick.resize(total_picks, -1);
        self.cold_unique.clear();
        self.active_entries.clear();

        let mut resident_hits = 0usize;
        let mut fault_picks = 0usize;
        for (flat, &eid) in host_ids.iter().enumerate() {
            if eid < 0 || eid as usize >= n_experts {
                fault_picks += 1;
                continue;
            }
            let e = eid as usize;
            self.active_entries
                .push(((flat / top_k) as u32, (flat % top_k) as u32, eid as u32));
            let mapped = match expert_to_slot {
                Some(map) => map[e],
                None => eid,
            };
            if mapped >= 0 {
                self.slot_ids[flat] = mapped;
                resident_hits += 1;
            }
        }
        (resident_hits, fault_picks)
    }

    fn collect_absent_tiles(&mut self) -> usize {
        let mut absent_pick_refs = 0usize;
        for tier in [ResidencyTier::Pinned, ResidencyTier::Disk] {
            for tile in self.group_plan.tier_slice(tier).tiles {
                let cidx = self.cold_unique.len();
                self.cold_unique.push(tile.expert_id as u16);
                let start = tile.col_base as usize;
                let end = start + tile.count as usize;
                absent_pick_refs += tile.count as usize;
                for &pair in &self.group_plan.pair_of_col[start..end] {
                    self.cold_idx_of_pick[pair as usize] = cidx as i32;
                }
            }
        }
        absent_pick_refs
    }

    /// Classifies `host_ids` (`len == n_tokens * top_k`) directly against a [`LayerBlockTable`]
    /// using [`ExpertGroupPlan`], preserving single residency ownership in `LayerBlockTable` while
    /// deduplicating absent-expert picks into `cold_unique`.
    pub fn coalesce_from_table(
        &mut self,
        n_tokens: usize,
        top_k: usize,
        table: &LayerBlockTable,
        host_ids: &[i32],
        host_mapped_fallback: bool,
    ) -> Result<CoalescedBatchStats, EngError> {
        let n_experts = table.total_blocks();
        let total_picks = n_tokens
            .checked_mul(top_k)
            .ok_or_else(|| EngError::BadRequest("route coalescer: pick count overflows".into()))?;
        if host_ids.len() != total_picks {
            return Err(EngError::BadRequest(
                "route coalescer: host_ids length mismatch".into(),
            ));
        }
        let slot_map = table.block_to_slot();
        if let Some(map) = slot_map
            && map.len() != n_experts
        {
            return Err(EngError::BadRequest(
                "route coalescer: table block_to_slot length mismatch".into(),
            ));
        }
        let (resident_hits, fault_picks) =
            self.scan_host_picks(top_k, n_experts, host_ids, slot_map);
        if slot_map.is_none() {
            return Ok(CoalescedBatchStats {
                total_picks,
                resident_hits,
                absent_pick_refs: 0,
                unique_absent_experts: 0,
                coalesced_transfers_saved: 0,
                fault_picks,
            });
        }
        let fallback_absent_tier = if host_mapped_fallback {
            ResidencyTier::Pinned
        } else {
            ResidencyTier::Disk
        };
        self.group_plan.build_filtered(
            &mut self.group_scratch,
            n_tokens,
            top_k,
            n_experts,
            &self.active_entries,
            GroupPlanConfig::default(),
            |eid| {
                if slot_map.is_none_or(|m| m[eid as usize] >= 0) {
                    ResidencyTier::Card
                } else {
                    match table.descriptor(eid).map(|d| d.backing) {
                        Some(BlockBacking::HostPinned | BlockBacking::HostMapped) => {
                            ResidencyTier::Pinned
                        }
                        Some(BlockBacking::LocalNvme) => ResidencyTier::Disk,
                        _ => fallback_absent_tier,
                    }
                }
            },
        )?;
        let absent_pick_refs = self.collect_absent_tiles();
        let unique_absent_experts = self.cold_unique.len();
        Ok(CoalescedBatchStats {
            total_picks,
            resident_hits,
            absent_pick_refs,
            unique_absent_experts,
            coalesced_transfers_saved: absent_pick_refs.saturating_sub(unique_absent_experts),
            fault_picks,
        })
    }

    /// Classifies `host_ids` (`len == n_tokens * top_k`) against `expert_to_slot` (`len == n_experts`)
    /// using [`ExpertGroupPlan`], coalescing all duplicate absent-expert picks across rows into a
    /// single `cold_unique` H2D fetch list and populating `slot_ids` and `cold_idx_of_pick`.
    pub fn coalesce(
        &mut self,
        n_tokens: usize,
        top_k: usize,
        n_experts: usize,
        host_ids: &[i32],
        expert_to_slot: &[i32],
        host_mapped: bool,
    ) -> Result<CoalescedBatchStats, EngError> {
        let total_picks = n_tokens
            .checked_mul(top_k)
            .ok_or_else(|| EngError::BadRequest("route coalescer: pick count overflows".into()))?;
        if host_ids.len() != total_picks || expert_to_slot.len() != n_experts {
            return Err(EngError::BadRequest(
                "route coalescer: host_ids or expert_to_slot length mismatch".into(),
            ));
        }
        let (resident_hits, fault_picks) =
            self.scan_host_picks(top_k, n_experts, host_ids, Some(expert_to_slot));
        let absent_tier = if host_mapped {
            ResidencyTier::Pinned
        } else {
            ResidencyTier::Disk
        };
        self.group_plan.build_filtered(
            &mut self.group_scratch,
            n_tokens,
            top_k,
            n_experts,
            &self.active_entries,
            GroupPlanConfig::default(),
            |eid| {
                if expert_to_slot[eid as usize] >= 0 {
                    ResidencyTier::Card
                } else {
                    absent_tier
                }
            },
        )?;

        let absent_pick_refs = self.collect_absent_tiles();
        let unique_absent_experts = self.cold_unique.len();
        Ok(CoalescedBatchStats {
            total_picks,
            resident_hits,
            absent_pick_refs,
            unique_absent_experts,
            coalesced_transfers_saved: absent_pick_refs.saturating_sub(unique_absent_experts),
            fault_picks,
        })
    }

    fn append_absent_grouped_tiles(&mut self, bank_total: usize, top_k: usize, stage_cap: usize) {
        let mut cursor = bank_total;
        for tier in [ResidencyTier::Pinned, ResidencyTier::Disk] {
            for tile in self.group_plan.tier_slice(tier).tiles {
                let start = tile.col_base as usize;
                let end = start + tile.count as usize;
                for &pair in &self.group_plan.pair_of_col[start..end] {
                    self.ids_dst[cursor] = pair as i32;
                    cursor += 1;
                }
                self.expert_bounds.push(cursor as i32);
            }
        }
        let pad_tail = top_k.saturating_sub(self.cold_unique.len() % stage_cap.max(1));
        for _ in 0..pad_tail {
            self.expert_bounds.push(cursor as i32);
        }
    }

    /// Builds compact grouped `ids_dst` + `expert_bounds` covering `[bank_slots | cold_unique | pad]`
    /// in two linear passes with zero per-expert `Vec` allocations, returning `bank_col_end`.
    pub fn build_grouped_tables(
        &mut self,
        bank_slots: usize,
        top_k: usize,
        stage_cap: usize,
    ) -> usize {
        let total_cols = self.slot_ids.len();
        self.bank_counts.clear();
        self.bank_counts.resize(bank_slots, 0);
        let mut bank_total = 0usize;
        for flat in 0..total_cols {
            if self.cold_idx_of_pick[flat] >= 0 {
                continue;
            }
            let b = if self.slot_ids[flat] >= 0 {
                self.slot_ids[flat] as usize
            } else {
                flat % top_k
            };
            if b < bank_slots {
                self.bank_counts[b] += 1;
                bank_total += 1;
            }
        }

        self.expert_bounds.clear();
        self.expert_bounds
            .reserve(bank_slots + self.cold_unique.len() + top_k + 1);
        self.bank_cursors.clear();
        self.bank_cursors.reserve(bank_slots);
        let mut acc = 0u32;
        for &c in &self.bank_counts {
            self.expert_bounds.push(acc as i32);
            self.bank_cursors.push(acc);
            acc += c;
        }
        self.expert_bounds.push(acc as i32);
        debug_assert_eq!(acc as usize, bank_total);

        self.ids_dst.clear();
        self.ids_dst.resize(total_cols, 0);
        for flat in 0..total_cols {
            if self.cold_idx_of_pick[flat] >= 0 {
                continue;
            }
            let b = if self.slot_ids[flat] >= 0 {
                self.slot_ids[flat] as usize
            } else {
                flat % top_k
            };
            if b < bank_slots {
                let pos = self.bank_cursors[b] as usize;
                self.bank_cursors[b] += 1;
                self.ids_dst[pos] = flat as i32;
            }
        }
        self.append_absent_grouped_tiles(bank_total, top_k, stage_cap);
        bank_total
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expert_tier::{BlockGranularity, LogicalBlockKind};

    #[test]
    fn raw_stage_pool_preserves_256b_alignment_strides_and_doubles_mixed_triple_capacity() {
        let triple_a = [589_824usize, 589_824, 860_160];
        let triple_b = [589_824usize, 720_896, 860_160];
        let unaligned = [589_840usize, 720_912, 860_176];
        let reserve_64m = 64u64 << 20;

        let plan = RawStagePoolPlan::new(reserve_64m, 8, 4, 8, &[triple_a, triple_b, unaligned])
            .expect("pool plan");
        assert_eq!(plan.bank_bytes, 32 << 20);
        assert_eq!(plan.total_device_bytes, 64 << 20);
        assert!(plan.pinned_ring_slot_bytes >= plan.max_expert_bytes);
        assert_eq!(plan.pinned_ring_slot_bytes, 860_176 * 4);
        assert_eq!(plan.pinned_ring_total_bytes, (860_176 * 4 * 8) as u64);

        for triple in [triple_a, triple_b, unaligned] {
            let layout = RawStageBankLayout::plan(plan.bank_bytes, 8, 64, triple).expect("layout");
            for (which, &stride) in triple.iter().enumerate() {
                assert_eq!(layout.offsets[which] % RAW_STAGE_ALIGNMENT, 0);
                assert_eq!(layout.lengths[which], layout.slots * stride);
            }
            assert!(layout.offsets[1] >= layout.offsets[0] + layout.lengths[0]);
            assert!(layout.offsets[2] >= layout.offsets[1] + layout.lengths[1]);
            assert!(layout.used_bytes <= plan.bank_bytes);
        }

        let widest = (triple_b[0] + triple_b[1] + triple_b[2]) as u64;
        let (split_a, shared_a) =
            RawStagePoolPlan::split_vs_shared_slots(reserve_64m, 2, 8, 64, triple_a, widest)
                .expect("split vs shared A");
        assert_eq!(split_a, 8);
        assert_eq!(shared_a, 16);
        assert_eq!(shared_a, 2 * split_a);

        let layout_b =
            RawStageBankLayout::plan(plan.bank_bytes, 8, 64, triple_b).expect("layout B");
        assert_eq!(layout_b.slots, 15);
    }

    #[test]
    fn route_coalescer_composes_directly_over_layer_block_table_and_prices_savings() {
        let mut coalescer = RouteCoalescer::default();
        let table = LayerBlockTable::new_indexed_from_slots(
            [1; 8],
            LogicalBlockKind::RoutedExpert,
            0,
            16,
            &[0, 2, 5, 7],
            2_000_000,
            0,
            Some(BlockGranularity::uniform(2_000_000).expect("granularity")),
        )
        .expect("indexed table");

        let host_ids = [9, 0, 4, 9, 2, 12, 4, 9, 5, 12, 9, 7];
        let stats = coalescer
            .coalesce_from_table(4, 3, &table, &host_ids, true)
            .expect("coalesce from table");

        assert_eq!(stats.total_picks, 12);
        assert_eq!(stats.resident_hits, 4);
        assert_eq!(stats.absent_pick_refs, 8);
        assert_eq!(stats.unique_absent_experts, 3);
        assert_eq!(stats.coalesced_transfers_saved, 5);
        assert_eq!(coalescer.cold_unique, vec![4, 9, 12]);
        for flat in [0usize, 3, 7, 10] {
            assert_eq!(coalescer.cold_idx_of_pick[flat], 1);
            assert_eq!(coalescer.slot_ids[flat], -1);
        }

        let bank_col_end = coalescer.build_grouped_tables(4, 3, 8);
        assert_eq!(bank_col_end, 4);
        let mut sorted_dst = coalescer.ids_dst.clone();
        sorted_dst.sort_unstable();
        assert_eq!(sorted_dst, (0..12).collect::<Vec<i32>>());

        let cost = estimate_coalesced_transfer_cost(stats, 2_000_000, 20.0, 4).expect("cost");
        assert_eq!(cost.uncoalesced_bytes, 16_000_000);
        assert_eq!(cost.coalesced_bytes, 6_000_000);
        assert_eq!(cost.saved_bytes, 10_000_000);
        assert_eq!(cost.bytes_per_token, 1_500_000.0);

        // FullDirect table resolves every valid pick directly with zero cold misses.
        let mut full =
            LayerBlockTable::new_full_direct([1; 8], LogicalBlockKind::RoutedExpert, 0, 16, 0);
        full.set_full_direct_bytes(16 * 2_000_000);
        let full_stats = coalescer
            .coalesce_from_table(4, 3, &full, &host_ids, true)
            .expect("full direct");
        assert_eq!(full_stats.resident_hits, 12);
        assert_eq!(full_stats.unique_absent_experts, 0);
        assert!(coalescer.cold_unique.is_empty());
    }

    #[test]
    fn raw_stage_pool_switch_uses_tri_state_override() {
        assert_eq!(parse_raw_stage_pool_override(None).unwrap(), None);
        assert_eq!(
            parse_raw_stage_pool_override(Some("1")).unwrap(),
            Some(true)
        );
        assert_eq!(
            parse_raw_stage_pool_override(Some("0")).unwrap(),
            Some(false)
        );
        assert!(!parse_raw_stage_pool(None).unwrap());
        assert!(parse_raw_stage_pool(Some("true")).unwrap());
        assert!(parse_raw_stage_pool_override(Some("bogus")).is_err());
    }

    #[test]
    fn amortized_pass_cost_scales_with_active_sequences_and_verify_windows() {
        let solo = amortized_pass_cost(30_000_000_000, 30.0, 1, 1).unwrap();
        assert_eq!(solo.effective_rows, 1);
        assert!((solo.pass_ms - 1_000.0).abs() < 1e-6);
        assert!((solo.ms_per_token - 1_000.0).abs() < 1e-6);
        assert!((solo.tokens_per_second - 1.0).abs() < 1e-6);

        let batched = amortized_pass_cost(30_000_000_000, 30.0, 4, 4).unwrap();
        assert_eq!(batched.effective_rows, 16);
        assert!((batched.bytes_per_token - 30_000_000_000.0 / 16.0).abs() < 1e-3);
        assert!((batched.ms_per_token - 62.5).abs() < 1e-6);
        assert!((batched.tokens_per_second - 16.0).abs() < 1e-6);

        assert!(amortized_pass_cost(1_000, 0.0, 1, 1).is_err());
        assert!(amortized_pass_cost(1_000, f64::NAN, 1, 1).is_err());
        assert!(amortized_pass_cost(1_000, 10.0, 0, 1).is_err());
        assert!(amortized_pass_cost(1_000, 10.0, 1, 0).is_err());
    }
}
