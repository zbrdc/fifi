//! Shared elastic VRAM arena partitioned between KV-cache pages and routed expert slots.
//!
//! One contiguous device allocation of `arena_bytes` is shared without relocation of hot weights:
//!
//! ```text
//! 0                                 kv_capacity_bytes          expert_boundary_bytes    arena_bytes
//! +---------------------------------+--------------------------+------------------------+
//! | KV pages (grow upward from 0)   | sub-page/free headroom   | coldest ... hottest    |
//! | page 0, page 1, ..., page (N-1) |                          | resident expert slots  |
//! +---------------------------------+--------------------------+------------------------+
//! ```
//!
//! [`ExpertHeatProfile`] orders experts coldest-first. The hottest resident expert sits at the
//! very top of the arena (`arena_bytes - expert_slot_bytes`). The coldest resident expert sits
//! right above `expert_boundary_bytes`. Lending cold experts to the host tier advances
//! `expert_boundary_bytes` upward without moving hotter experts. Reclaiming them returns slots
//! hottest-first back to their original offsets after top KV pages are free and the quiet
//! window elapses.
//!
//! Pure deterministic host state machine: callers inject timestamps (`Instant`) and enforce the
//! resulting placement transitions on their device allocator and graph cache.

use std::collections::{BTreeMap, BTreeSet};
use std::time::{Duration, Instant};

use crate::EngError;

/// Default minimum KV-page quantum lent on a lend transition to prevent thrashing.
pub(crate) const DEFAULT_MIN_LEND_PAGES: u64 = 64;

/// Default quiet window (seconds) after the latest lend before lent slots may be reclaimed.
pub(crate) const DEFAULT_RECLAIM_QUIET_SECS: u64 = 30;

/// Default idle duration (seconds) before an idle lane should park while expert slots are lent.
pub(crate) const DEFAULT_IDLE_PARK_SECS: u64 = 120;

/// Stable identifier of one routed expert slot across layers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct ExpertId {
    pub(crate) layer: u32,
    pub(crate) expert: u32,
}

impl ExpertId {
    pub(crate) const fn new(layer: u32, expert: u32) -> Self {
        Self { layer, expert }
    }

    /// Builds a deterministic grid of `(layer, expert)` ids in layer-major order.
    pub(crate) fn grid(layers: u32, experts_per_layer: u32) -> Vec<Self> {
        let mut out =
            Vec::with_capacity((layers as usize).saturating_mul(experts_per_layer as usize));
        for layer in 0..layers {
            for expert in 0..experts_per_layer {
                out.push(Self::new(layer, expert));
            }
        }
        out
    }
}

/// Current memory tier of an expert slot managed by [`ElasticArena`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Placement {
    /// Resident in the upper partition of the VRAM arena.
    Device,
    /// Placed on or lent to the host tier.
    Host,
}

/// Per-expert heat tally separating decode and prefill routed traffic.
///
/// Decode and prefill traffic receive equal per-byte weighting: total heat is the saturated sum of
/// both byte/weight tallies.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ExpertHeatEntry {
    pub(crate) decode_weight: u64,
    pub(crate) prefill_weight: u64,
}

impl ExpertHeatEntry {
    /// Combined heat score with equal per-byte weighting for decode and prefill.
    pub(crate) const fn total_weight(self) -> u64 {
        self.decode_weight.saturating_add(self.prefill_weight)
    }
}

/// Routing heat profile across `(layer, expert)` pairs.
///
/// Missing experts default to zero heat. Ordering is strictly coldest-first with deterministic
/// tie-breaking by `(total_weight, layer, expert)` ascending.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct ExpertHeatProfile {
    entries: BTreeMap<ExpertId, ExpertHeatEntry>,
}

impl ExpertHeatProfile {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Adds decode routed weight (for example, routed bytes) for `id`.
    pub(crate) fn record_decode(&mut self, id: ExpertId, weight: u64) {
        let entry = self.entries.entry(id).or_default();
        entry.decode_weight = entry.decode_weight.saturating_add(weight);
    }

    /// Adds prefill routed weight (for example, routed bytes) for `id`.
    pub(crate) fn record_prefill(&mut self, id: ExpertId, weight: u64) {
        let entry = self.entries.entry(id).or_default();
        entry.prefill_weight = entry.prefill_weight.saturating_add(weight);
    }

    /// Returns the raw tally for `id`, or zeroed defaults for an unseen id.
    pub(crate) fn entry(&self, id: ExpertId) -> ExpertHeatEntry {
        self.entries.get(&id).copied().unwrap_or_default()
    }

    /// Returns the combined equal-weighted score for `id`.
    pub(crate) fn heat_of(&self, id: ExpertId) -> u64 {
        self.entry(id).total_weight()
    }

    /// Returns a copy of `experts` sorted coldest-first with deterministic tie-breaking.
    pub(crate) fn sort_coldest_first(&self, experts: &[ExpertId]) -> Vec<ExpertId> {
        let mut ordered = experts.to_vec();
        ordered.sort_by_key(|&id| (self.heat_of(id), id.layer, id.expert));
        ordered
    }
}

/// Policy and geometry parameters of an [`ElasticArena`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ElasticArenaConfig {
    /// Size of one KV-cache page in bytes.
    pub(crate) page_bytes: u64,
    /// Minimum number of own KV pages that must fit in the arena at startup.
    pub(crate) min_own_kv_pages: u64,
    /// Size of one routed expert slot in bytes.
    pub(crate) expert_slot_bytes: u64,
    /// Minimum KV-page quantum lent per lend transition (hysteresis floor).
    pub(crate) min_lend_pages: u64,
    /// Quiet window in seconds after the latest lend before reclaiming lent slots.
    pub(crate) reclaim_quiet_secs: u64,
    /// Idle duration in seconds before an idle lane should park while any slot is lent.
    pub(crate) idle_park_secs: u64,
}

impl ElasticArenaConfig {
    /// Builds a configuration with the default hysteresis and park windows (64 pages, 30 s, 120 s).
    pub(crate) const fn new(
        page_bytes: u64,
        min_own_kv_pages: u64,
        expert_slot_bytes: u64,
    ) -> Self {
        Self {
            page_bytes,
            min_own_kv_pages,
            expert_slot_bytes,
            min_lend_pages: DEFAULT_MIN_LEND_PAGES,
            reclaim_quiet_secs: DEFAULT_RECLAIM_QUIET_SECS,
            idle_park_secs: DEFAULT_IDLE_PARK_SECS,
        }
    }

    fn validate(&self) -> Result<u64, EngError> {
        if self.page_bytes == 0 {
            return Err(arena_plan_error("page_bytes must be non-zero".into()));
        }
        if self.expert_slot_bytes == 0 {
            return Err(arena_plan_error(
                "expert_slot_bytes must be non-zero".into(),
            ));
        }
        self.min_own_kv_pages
            .checked_mul(self.page_bytes)
            .ok_or_else(|| {
                arena_plan_error(format!(
                    "min_own_kv_pages ({}) * page_bytes ({}) overflows u64",
                    self.min_own_kv_pages, self.page_bytes
                ))
            })
    }
}

/// Startup placement computed for one arena size and expert set.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct StartupPlacement {
    /// Experts placed on the device at startup, ordered coldest-first from the KV boundary upward.
    pub(crate) gpu_experts: Vec<ExpertId>,
    /// Coldest experts placed on the host tier at startup due to VRAM shortfall.
    pub(crate) host_experts: Vec<ExpertId>,
    /// Whole KV pages available below the expert boundary at startup (always >= `min_own_kv_pages`).
    pub(crate) own_kv_pages: u64,
    /// Expert bytes placed on the host tier at startup (`host_experts.len() * expert_slot_bytes`).
    pub(crate) moved_bytes: u64,
}

/// Result of a [`ElasticArena::lend_for_kv`] transition.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct LendReport {
    /// Experts moved from device to host, in coldest-first order.
    pub(crate) moved_experts: Vec<ExpertId>,
    /// Additional whole KV pages exposed by this lend.
    pub(crate) gained_kv_pages: u64,
    /// Total KV pages available after this lend.
    pub(crate) new_kv_capacity_pages: u64,
    /// Expert bytes freed for KV growth.
    pub(crate) freed_bytes: u64,
    /// Arena generation after the lend (unchanged for an empty `moved_experts`).
    pub(crate) lent_generation: u64,
}

/// Result of a [`ElasticArena::try_reclaim`] attempt.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ReclaimReport {
    /// Experts returned from host to device, in hottest-first order.
    pub(crate) returned_experts: Vec<ExpertId>,
    /// Total KV pages available after reclaim.
    pub(crate) new_kv_capacity_pages: u64,
    /// Expert bytes restored to device residency.
    pub(crate) restored_bytes: u64,
    /// Arena generation after the attempt (unchanged for an empty `returned_experts`).
    pub(crate) lent_generation: u64,
}

/// Graph-capture invalidation key derived from the arena's lend state.
///
/// Every lend or return transition increments `lent_generation`, ensuring no captured CUDA graph
/// can retain a stale device pointer across an arena boundary change.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct GraphCacheKey {
    pub(crate) any_lent: bool,
    pub(crate) lent_generation: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ArenaSlot {
    id: ExpertId,
    placement: Placement,
}

/// Plans startup placement of `total_experts` inside an arena of `arena_bytes`.
///
/// For `arena_bytes` too small for both `min_own_kv_pages` and all experts, places the exact
/// shortfall of coldest experts (ordered by `profile`) on the host tier. Fails closed with
/// [`EngError::MemoryPlan`] naming every term for `min_own_kv_pages` that cannot fit or duplicate
/// ids in `total_experts`.
pub(crate) fn plan_startup(
    arena_bytes: u64,
    total_experts: &[ExpertId],
    profile: &ExpertHeatProfile,
    config: ElasticArenaConfig,
) -> Result<StartupPlacement, EngError> {
    let min_kv_bytes = config.validate()?;
    check_unique_experts(total_experts)?;
    if arena_bytes < min_kv_bytes {
        let shortfall = min_kv_bytes - arena_bytes;
        return Err(arena_plan_error(format!(
            "arena_bytes={arena_bytes} cannot hold min_own_kv_pages={} * page_bytes={} \
             (min_kv_bytes={min_kv_bytes}, shortfall={shortfall}, total_experts={}, \
             expert_slot_bytes={})",
            config.min_own_kv_pages,
            config.page_bytes,
            total_experts.len(),
            config.expert_slot_bytes,
        )));
    }
    let ordered = profile.sort_coldest_first(total_experts);
    let expert_room_bytes = arena_bytes - min_kv_bytes;
    let max_gpu = usize::try_from(expert_room_bytes / config.expert_slot_bytes)
        .unwrap_or(usize::MAX)
        .min(ordered.len());
    let host_count = ordered.len() - max_gpu;
    let host_experts = ordered[..host_count].to_vec();
    let gpu_experts = ordered[host_count..].to_vec();
    let gpu_bytes = (gpu_experts.len() as u64)
        .checked_mul(config.expert_slot_bytes)
        .ok_or_else(|| arena_plan_error("resident expert bytes overflow u64".into()))?;
    let moved_bytes = (host_experts.len() as u64)
        .checked_mul(config.expert_slot_bytes)
        .ok_or_else(|| arena_plan_error("host expert bytes overflow u64".into()))?;
    let kv_region_bytes = arena_bytes - gpu_bytes;
    let own_kv_pages = kv_region_bytes / config.page_bytes;
    Ok(StartupPlacement {
        gpu_experts,
        host_experts,
        own_kv_pages,
        moved_bytes,
    })
}

/// Deterministic state machine managing the shared KV-cache and cold-expert VRAM arena.
#[derive(Clone, Debug)]
pub(crate) struct ElasticArena {
    arena_bytes: u64,
    config: ElasticArenaConfig,
    /// All managed experts ordered coldest-first (`0..host_count` are on `Placement::Host`,
    /// `host_count..slots.len()` are on `Placement::Device`).
    slots: Vec<ArenaSlot>,
    /// Fast lookup from expert id to index in `slots`.
    index_of: BTreeMap<ExpertId, usize>,
    /// Prefix of `slots` placed on host at startup (never reclaimed below `min_own_kv_pages`).
    startup_host_count: usize,
    /// Total prefix of `slots` currently on `Placement::Host` (`>= startup_host_count`).
    host_count: usize,
    /// Monotonic generation bumped on every lend or reclaim transition that moves at least one slot.
    lent_generation: u64,
    /// Timestamp of the most recent lend transition, used to enforce `reclaim_quiet_secs`.
    last_lend_at: Option<Instant>,
}

impl ElasticArena {
    /// Plans startup placement and constructs the live arena state machine.
    pub(crate) fn from_startup(
        arena_bytes: u64,
        total_experts: &[ExpertId],
        profile: &ExpertHeatProfile,
        config: ElasticArenaConfig,
    ) -> Result<(Self, StartupPlacement), EngError> {
        let placement = plan_startup(arena_bytes, total_experts, profile, config)?;
        let startup_host_count = placement.host_experts.len();
        let mut slots = Vec::with_capacity(total_experts.len());
        let mut index_of = BTreeMap::new();
        for &id in &placement.host_experts {
            let idx = slots.len();
            slots.push(ArenaSlot {
                id,
                placement: Placement::Host,
            });
            index_of.insert(id, idx);
        }
        for &id in &placement.gpu_experts {
            let idx = slots.len();
            slots.push(ArenaSlot {
                id,
                placement: Placement::Device,
            });
            index_of.insert(id, idx);
        }
        let arena = Self {
            arena_bytes,
            config,
            slots,
            index_of,
            startup_host_count,
            host_count: startup_host_count,
            lent_generation: 0,
            last_lend_at: None,
        };
        Ok((arena, placement))
    }

    pub(crate) const fn arena_bytes(&self) -> u64 {
        self.arena_bytes
    }

    pub(crate) const fn config(&self) -> ElasticArenaConfig {
        self.config
    }

    /// Number of expert slots currently resident in VRAM.
    pub(crate) fn gpu_expert_count(&self) -> usize {
        self.slots.len() - self.host_count
    }

    /// Total number of expert slots currently on the host tier (startup-host + dynamically lent).
    pub(crate) const fn host_expert_count(&self) -> usize {
        self.host_count
    }

    /// Number of expert slots placed on the host tier at startup due to short VRAM.
    pub(crate) const fn startup_host_expert_count(&self) -> usize {
        self.startup_host_count
    }

    /// Number of expert slots dynamically lent from device to host for KV growth.
    pub(crate) const fn lent_expert_count(&self) -> usize {
        self.host_count - self.startup_host_count
    }

    /// Whether any expert slot is currently dynamically lent to the KV partition.
    pub(crate) const fn any_lent(&self) -> bool {
        self.lent_expert_count() > 0
    }

    /// Whether any managed expert currently resides on the host tier (startup-host or lent).
    pub(crate) const fn any_host_resident(&self) -> bool {
        self.host_count > 0
    }

    /// Monotonic transition generation counter.
    pub(crate) const fn lent_generation(&self) -> u64 {
        self.lent_generation
    }

    /// Byte boundary separating the bottom KV region from the top resident expert slots.
    pub(crate) fn expert_boundary_bytes(&self) -> u64 {
        let gpu_bytes = (self.gpu_expert_count() as u64) * self.config.expert_slot_bytes;
        self.arena_bytes - gpu_bytes
    }

    /// Whole KV pages currently available below [`Self::expert_boundary_bytes`].
    pub(crate) fn kv_capacity_pages(&self) -> u64 {
        self.expert_boundary_bytes() / self.config.page_bytes
    }

    /// Current placement of `id`, or `None` for an `id` not managed by this arena.
    pub(crate) fn placement_of(&self, id: ExpertId) -> Option<Placement> {
        let &idx = self.index_of.get(&id)?;
        Some(self.slots[idx].placement)
    }

    /// Byte offset of a resident `id` inside the single VRAM allocation, or `None` on host.
    ///
    /// Hotter experts occupy higher offsets near `arena_bytes`, so lending colder experts never
    /// changes the offset of any remaining device-resident expert.
    pub(crate) fn slot_offset(&self, id: ExpertId) -> Option<u64> {
        let &idx = self.index_of.get(&id)?;
        if self.slots[idx].placement != Placement::Device {
            return None;
        }
        let distance_from_top = (self.slots.len() - idx) as u64;
        Some(self.arena_bytes - distance_from_top * self.config.expert_slot_bytes)
    }

    /// Graph-capture cache key reflecting the current lend state and transition generation.
    pub(crate) const fn graph_cache_key(&self) -> GraphCacheKey {
        GraphCacheKey {
            any_lent: self.any_lent(),
            lent_generation: self.lent_generation,
        }
    }

    /// Returns `true` for an idle lane that should park. Both conditions must hold: at least one
    /// expert slot is currently lent, and the lane is idle for at least `idle_park_secs`.
    pub(crate) const fn should_park_idle(&self, idle_secs: u64) -> bool {
        self.any_lent() && idle_secs >= self.config.idle_park_secs
    }

    /// Lends coldest remaining device-resident expert slots to host to expose at least
    /// `needed_pages` additional KV pages. With enough device slots left, enforces the
    /// `min_lend_pages` hysteresis floor.
    ///
    /// Atomic on error. For a request whose `needed_pages` additional KV pages exceed
    /// what lending every remaining resident expert exposes, returns [`EngError::MemoryPlan`]
    /// without mutating state.
    pub(crate) fn lend_for_kv(
        &mut self,
        needed_pages: u64,
        now: Instant,
    ) -> Result<LendReport, EngError> {
        let current_pages = self.kv_capacity_pages();
        if needed_pages == 0 {
            return Ok(LendReport {
                moved_experts: Vec::new(),
                gained_kv_pages: 0,
                new_kv_capacity_pages: current_pages,
                freed_bytes: 0,
                lent_generation: self.lent_generation,
            });
        }

        let remaining_gpu = self.gpu_expert_count();
        let max_pages = self.arena_bytes / self.config.page_bytes;
        let max_additional = max_pages.saturating_sub(current_pages);
        if max_additional < needed_pages {
            return Err(arena_plan_error(format!(
                "cannot lend {needed_pages} KV pages: lending all {remaining_gpu} remaining \
                 resident experts only exposes {max_additional} additional pages \
                 (arena_bytes={}, current_kv_pages={current_pages}, max_kv_pages={max_pages}, \
                 page_bytes={}, expert_slot_bytes={})",
                self.arena_bytes, self.config.page_bytes, self.config.expert_slot_bytes
            )));
        }

        let target_additional = needed_pages.max(self.config.min_lend_pages);
        let current_boundary = self.expert_boundary_bytes();
        let mut slots_to_lend = remaining_gpu;
        for candidate in 1..=remaining_gpu {
            let new_boundary =
                current_boundary + (candidate as u64) * self.config.expert_slot_bytes;
            let new_pages = new_boundary / self.config.page_bytes;
            if new_pages.saturating_sub(current_pages) >= target_additional {
                slots_to_lend = candidate;
                break;
            }
        }

        let start = self.host_count;
        let end = start + slots_to_lend;
        let mut moved_experts = Vec::with_capacity(slots_to_lend);
        for slot in &mut self.slots[start..end] {
            slot.placement = Placement::Host;
            moved_experts.push(slot.id);
        }
        self.host_count = end;
        self.lent_generation += 1;
        self.last_lend_at = Some(now);

        let new_kv_capacity_pages = self.kv_capacity_pages();
        let gained_kv_pages = new_kv_capacity_pages - current_pages;
        let freed_bytes = (slots_to_lend as u64) * self.config.expert_slot_bytes;

        Ok(LendReport {
            moved_experts,
            gained_kv_pages,
            new_kv_capacity_pages,
            freed_bytes,
            lent_generation: self.lent_generation,
        })
    }

    /// Ensures the arena exposes at least `required_kv_pages` total KV pages. Lends cold experts
    /// only for a current KV capacity shortfall.
    pub(crate) fn ensure_kv_pages(
        &mut self,
        required_kv_pages: u64,
        now: Instant,
    ) -> Result<LendReport, EngError> {
        let deficit = required_kv_pages.saturating_sub(self.kv_capacity_pages());
        self.lend_for_kv(deficit, now)
    }

    /// Returns lent expert slots hottest-first back to device residency under both conditions:
    ///
    /// 1. At least `reclaim_quiet_secs` have elapsed since the latest lend transition.
    /// 2. The top KV pages above each reclaimed slot's boundary are free
    ///    (`used_kv_pages * page_bytes <= new_expert_boundary_bytes`).
    ///
    /// Startup-host slots are never reclaimed because reclaiming them would drop the arena below
    /// `min_own_kv_pages`.
    pub(crate) fn try_reclaim(&mut self, used_kv_pages: u64, now: Instant) -> ReclaimReport {
        let empty = ReclaimReport {
            returned_experts: Vec::new(),
            new_kv_capacity_pages: self.kv_capacity_pages(),
            restored_bytes: 0,
            lent_generation: self.lent_generation,
        };
        if !self.any_lent() {
            return empty;
        }
        let Some(last_lend_at) = self.last_lend_at else {
            return empty;
        };
        if now.saturating_duration_since(last_lend_at)
            < Duration::from_secs(self.config.reclaim_quiet_secs)
        {
            return empty;
        }

        let used_kv_bytes = used_kv_pages.saturating_mul(self.config.page_bytes);
        let mut returned_experts = Vec::new();
        while self.host_count > self.startup_host_count {
            let next_gpu_count = self.gpu_expert_count() + 1;
            let next_expert_bytes = (next_gpu_count as u64) * self.config.expert_slot_bytes;
            let Some(next_boundary) = self.arena_bytes.checked_sub(next_expert_bytes) else {
                break;
            };
            if used_kv_bytes > next_boundary {
                break;
            }
            self.host_count -= 1;
            let slot = &mut self.slots[self.host_count];
            slot.placement = Placement::Device;
            returned_experts.push(slot.id);
        }

        if !returned_experts.is_empty() {
            self.lent_generation += 1;
        }
        let restored_bytes = (returned_experts.len() as u64) * self.config.expert_slot_bytes;
        ReclaimReport {
            returned_experts,
            new_kv_capacity_pages: self.kv_capacity_pages(),
            restored_bytes,
            lent_generation: self.lent_generation,
        }
    }
}

fn check_unique_experts(experts: &[ExpertId]) -> Result<(), EngError> {
    let mut seen = BTreeSet::new();
    for &id in experts {
        if !seen.insert(id) {
            return Err(arena_plan_error(format!(
                "duplicate expert id (layer={}, expert={}) in arena plan",
                id.layer, id.expert
            )));
        }
    }
    Ok(())
}

fn arena_plan_error(detail: String) -> EngError {
    EngError::MemoryPlan(format!("elastic VRAM arena: {detail}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIB: u64 = 1 << 20;

    fn sample_profile(experts: &[ExpertId]) -> ExpertHeatProfile {
        let mut profile = ExpertHeatProfile::new();
        // Give each expert a distinct combined score using both decode and prefill weights.
        for (idx, &id) in experts.iter().enumerate() {
            let weight = (idx as u64 + 1) * 100;
            if idx % 2 == 0 {
                profile.record_decode(id, weight);
            } else {
                profile.record_prefill(id, weight);
            }
        }
        profile
    }

    #[test]
    fn heat_profile_weights_decode_and_prefill_equally_with_deterministic_ties() {
        let a = ExpertId::new(0, 1);
        let b = ExpertId::new(0, 0);
        let c = ExpertId::new(1, 0);
        let d = ExpertId::new(0, 2);

        let mut profile = ExpertHeatProfile::new();
        // b and a tie at 500 via different splits of decode/prefill bytes.
        profile.record_decode(a, 500);
        profile.record_prefill(b, 500);
        // c has 200 decode + 300 prefill = 500 (same total).
        profile.record_decode(c, 200);
        profile.record_prefill(c, 300);
        // d is hottest at 501.
        profile.record_decode(d, 250);
        profile.record_prefill(d, 251);

        assert_eq!(profile.heat_of(a), 500);
        assert_eq!(profile.heat_of(b), 500);
        assert_eq!(profile.heat_of(c), 500);
        assert_eq!(profile.heat_of(d), 501);

        // Coldest-first tie-breaking: (weight, layer, expert) ascending.
        let ordered = profile.sort_coldest_first(&[d, c, a, b]);
        assert_eq!(ordered, vec![b, a, c, d]);
    }

    #[test]
    fn graceful_short_vram_startup_places_exact_coldest_shortfall_on_host() {
        let experts = ExpertId::grid(2, 4); // 8 experts total
        let mut profile = ExpertHeatProfile::new();
        // Make layer 1 experts colder than layer 0 experts.
        for expert in 0..4 {
            profile.record_decode(ExpertId::new(0, expert), 1_000 + u64::from(expert) * 100);
            profile.record_prefill(ExpertId::new(1, expert), 100 + u64::from(expert) * 10);
        }

        // Page = 1 MiB, min_own_kv_pages = 64 (64 MiB), expert_slot = 16 MiB.
        // Arena = 64 MiB + 5 * 16 MiB = 144 MiB -> holds min KV + exactly 5 of 8 experts.
        let config = ElasticArenaConfig::new(MIB, 64, 16 * MIB);
        let placement = plan_startup(144 * MIB, &experts, &profile, config).expect("fits 5");

        assert_eq!(placement.gpu_experts.len(), 5);
        assert_eq!(placement.host_experts.len(), 3);
        assert_eq!(placement.own_kv_pages, 64);
        assert_eq!(placement.moved_bytes, 3 * 16 * MIB);

        // The 3 coldest experts are (1,0), (1,1), (1,2).
        assert_eq!(
            placement.host_experts,
            vec![
                ExpertId::new(1, 0),
                ExpertId::new(1, 1),
                ExpertId::new(1, 2),
            ]
        );
        // The 5 hottest stay on GPU, coldest-first from the boundary upward.
        assert_eq!(placement.gpu_experts[0], ExpertId::new(1, 3));
        assert_eq!(placement.gpu_experts[4], ExpertId::new(0, 3));
    }

    #[test]
    fn startup_refuses_with_named_terms_when_min_own_kv_cannot_fit() {
        let experts = ExpertId::grid(1, 4);
        let profile = ExpertHeatProfile::new();
        let config = ElasticArenaConfig::new(2 * MIB, 64, 16 * MIB); // needs 128 MiB minimum

        let err = plan_startup(100 * MIB, &experts, &profile, config).unwrap_err();
        assert!(matches!(err, EngError::MemoryPlan(_)), "{err:?}");
        let msg = err.describe();
        assert!(msg.contains("arena_bytes="), "{msg}");
        assert!(msg.contains("min_own_kv_pages=64"), "{msg}");
        assert!(msg.contains("page_bytes="), "{msg}");
        assert!(msg.contains("min_kv_bytes="), "{msg}");
        assert!(msg.contains("shortfall="), "{msg}");
        assert!(msg.contains("total_experts=4"), "{msg}");
        assert!(msg.contains("expert_slot_bytes="), "{msg}");
    }

    #[test]
    fn lend_enforces_coldest_first_order_hysteresis_floor_and_preserves_hot_offsets() {
        let experts = ExpertId::grid(1, 8);
        let profile = sample_profile(&experts);
        // 1 MiB pages, 128 own KV pages, 16 MiB expert slots (= 16 pages per expert).
        // Arena = 128 MiB + 8 * 16 MiB = 256 MiB: all 8 experts fit at startup.
        let config = ElasticArenaConfig::new(MIB, 128, 16 * MIB);
        assert_eq!(config.min_lend_pages, 64);

        let (mut arena, startup) =
            ElasticArena::from_startup(256 * MIB, &experts, &profile, config).unwrap();
        assert_eq!(startup.host_experts.len(), 0);
        assert_eq!(arena.kv_capacity_pages(), 128);
        assert_eq!(
            arena.graph_cache_key(),
            GraphCacheKey {
                any_lent: false,
                lent_generation: 0,
            }
        );

        // Record hot expert offsets before lending to prove zero relocation of hotter experts.
        let hottest = ExpertId::new(0, 7);
        let hottest_offset_before = arena.slot_offset(hottest).expect("resident");
        assert_eq!(hottest_offset_before, 256 * MIB - 16 * MIB);

        let t0 = Instant::now();
        // Ask for only 1 KV page: hysteresis floor (64 pages) must lend 4 experts (4 * 16 = 64).
        let report = arena.lend_for_kv(1, t0).expect("lend succeeds");
        assert_eq!(
            report.moved_experts,
            vec![
                ExpertId::new(0, 0),
                ExpertId::new(0, 1),
                ExpertId::new(0, 2),
                ExpertId::new(0, 3),
            ]
        );
        assert_eq!(report.gained_kv_pages, 64);
        assert_eq!(report.new_kv_capacity_pages, 192);
        assert_eq!(report.freed_bytes, 64 * MIB);
        assert_eq!(report.lent_generation, 1);

        for &id in &report.moved_experts {
            assert_eq!(arena.placement_of(id), Some(Placement::Host));
            assert_eq!(arena.slot_offset(id), None);
        }
        assert_eq!(arena.placement_of(hottest), Some(Placement::Device));
        assert_eq!(arena.slot_offset(hottest), Some(hottest_offset_before));
        assert_eq!(
            arena.graph_cache_key(),
            GraphCacheKey {
                any_lent: true,
                lent_generation: 1,
            }
        );

        // Asking for more pages than all remaining experts can provide fails closed atomically.
        let before_key = arena.graph_cache_key();
        let before_gpu = arena.gpu_expert_count();
        let err = arena
            .lend_for_kv(65, t0 + Duration::from_secs(1))
            .unwrap_err();
        assert!(matches!(err, EngError::MemoryPlan(_)), "{err:?}");
        assert_eq!(arena.graph_cache_key(), before_key);
        assert_eq!(arena.gpu_expert_count(), before_gpu);
    }

    #[test]
    fn reclaim_enforces_quiet_window_and_returns_hottest_first_only_when_top_kv_free() {
        let experts = ExpertId::grid(1, 8);
        let profile = sample_profile(&experts);
        let config = ElasticArenaConfig::new(MIB, 128, 16 * MIB);
        assert_eq!(config.reclaim_quiet_secs, 30);

        let (mut arena, _) =
            ElasticArena::from_startup(256 * MIB, &experts, &profile, config).unwrap();
        let t0 = Instant::now();
        // Lend 4 coldest experts: (0,0), (0,1), (0,2), (0,3). KV capacity is now 192 pages.
        let lend = arena.lend_for_kv(10, t0).unwrap();
        assert_eq!(lend.moved_experts.len(), 4);
        assert_eq!(arena.lent_generation(), 1);

        // Quiet window not yet elapsed (29 s < 30 s): reclaim must do nothing even if KV is empty.
        let too_early = arena.try_reclaim(64, t0 + Duration::from_secs(29));
        assert!(too_early.returned_experts.is_empty());
        assert_eq!(arena.lent_generation(), 1);
        assert!(arena.any_lent());

        // Quiet window elapsed (30 s), but KV uses 160 pages -> boundary can only move down from
        // 192 MiB to 160 MiB (32 MiB free = 2 expert slots), returning hottest lent first: (0,3), (0,2).
        let partial = arena.try_reclaim(160, t0 + Duration::from_secs(30));
        assert_eq!(
            partial.returned_experts,
            vec![ExpertId::new(0, 3), ExpertId::new(0, 2)]
        );
        assert_eq!(partial.new_kv_capacity_pages, 160);
        assert_eq!(partial.restored_bytes, 32 * MIB);
        assert_eq!(partial.lent_generation, 2);
        assert_eq!(
            arena.graph_cache_key(),
            GraphCacheKey {
                any_lent: true,
                lent_generation: 2,
            }
        );

        // KV drops to 128 pages -> remaining 2 lent slots return hottest-first: (0,1), (0,0).
        let full = arena.try_reclaim(128, t0 + Duration::from_secs(31));
        assert_eq!(
            full.returned_experts,
            vec![ExpertId::new(0, 1), ExpertId::new(0, 0)]
        );
        assert_eq!(full.new_kv_capacity_pages, 128);
        assert_eq!(full.lent_generation, 3);
        assert!(!arena.any_lent());
        assert_eq!(
            arena.graph_cache_key(),
            GraphCacheKey {
                any_lent: false,
                lent_generation: 3,
            }
        );
    }

    #[test]
    fn reclaim_never_reclaims_startup_host_slots_below_min_own_kv() {
        let experts = ExpertId::grid(1, 6);
        let profile = sample_profile(&experts);
        // Min KV = 64 MiB, 6 experts * 16 MiB = 96 MiB. Arena = 128 MiB -> 4 GPU, 2 startup-host.
        let config = ElasticArenaConfig::new(MIB, 64, 16 * MIB);
        let (mut arena, startup) =
            ElasticArena::from_startup(128 * MIB, &experts, &profile, config).unwrap();
        assert_eq!(startup.host_experts.len(), 2);
        assert!(!arena.any_lent());
        assert!(arena.any_host_resident());

        let t0 = Instant::now();
        // Lend 2 more experts (32 MiB <= 64 MiB hysteresis -> lends all 4 remaining? Wait:
        // 4 remaining * 16 = 64 MiB == min_lend_pages, so all 4 are lent).
        let lend = arena.lend_for_kv(1, t0).unwrap();
        assert_eq!(lend.moved_experts.len(), 4);
        assert_eq!(arena.lent_expert_count(), 4);

        // Even with 0 used KV pages after the quiet window, only the 4 dynamically lent slots
        // return; the 2 startup-host slots remain on host to protect min_own_kv_pages.
        let reclaim = arena.try_reclaim(0, t0 + Duration::from_secs(60));
        assert_eq!(reclaim.returned_experts.len(), 4);
        assert_eq!(arena.host_expert_count(), 2);
        assert_eq!(arena.startup_host_expert_count(), 2);
        assert_eq!(arena.lent_expert_count(), 0);
        assert_eq!(arena.kv_capacity_pages(), 64);
    }

    #[test]
    fn idle_park_triggers_only_while_lent_and_past_threshold() {
        let experts = ExpertId::grid(1, 6);
        let profile = sample_profile(&experts);
        let config = ElasticArenaConfig::new(MIB, 64, 16 * MIB);
        assert_eq!(config.idle_park_secs, 120);

        // Short-VRAM startup (2 startup-host, 0 dynamically lent): idle park stays false.
        let (mut arena, _) =
            ElasticArena::from_startup(128 * MIB, &experts, &profile, config).unwrap();
        assert!(!arena.any_lent());
        assert!(!arena.should_park_idle(0));
        assert!(!arena.should_park_idle(120));
        assert!(!arena.should_park_idle(500));

        // After lending, idle park triggers only once idle_secs >= idle_park_secs.
        let t0 = Instant::now();
        arena.lend_for_kv(16, t0).unwrap();
        assert!(arena.any_lent());
        assert!(!arena.should_park_idle(119));
        assert!(arena.should_park_idle(120));
        assert!(arena.should_park_idle(300));

        // After full reclaim, idle park returns to false.
        arena.try_reclaim(64, t0 + Duration::from_secs(30));
        assert!(!arena.any_lent());
        assert!(!arena.should_park_idle(300));
    }

    #[test]
    fn graph_cache_key_changes_on_every_lend_and_reclaim_transition() {
        let experts = ExpertId::grid(1, 10);
        let profile = sample_profile(&experts);
        let config = ElasticArenaConfig {
            min_lend_pages: 32,
            reclaim_quiet_secs: 10,
            ..ElasticArenaConfig::new(MIB, 64, 16 * MIB)
        };
        let (mut arena, _) =
            ElasticArena::from_startup(224 * MIB, &experts, &profile, config).unwrap();

        let t0 = Instant::now();
        let mut keys = vec![arena.graph_cache_key()];

        arena.lend_for_kv(1, t0).unwrap(); // lends 2 experts (+32 pages)
        keys.push(arena.graph_cache_key());

        arena.lend_for_kv(1, t0 + Duration::from_secs(1)).unwrap(); // lends 2 more (+32 pages)
        keys.push(arena.graph_cache_key());

        // Partial reclaim (free 16 pages at top -> 1 expert returns).
        arena.try_reclaim(112, t0 + Duration::from_secs(15));
        keys.push(arena.graph_cache_key());

        // Full reclaim (all remaining lent experts return).
        arena.try_reclaim(64, t0 + Duration::from_secs(20));
        keys.push(arena.graph_cache_key());

        // Every transition must produce a distinct GraphCacheKey.
        let unique: BTreeSet<(bool, u64)> = keys
            .iter()
            .map(|k| (k.any_lent, k.lent_generation))
            .collect();
        assert_eq!(unique.len(), keys.len(), "keys={keys:?}");
        assert!(!keys.first().unwrap().any_lent);
        assert!(!keys.last().unwrap().any_lent);
        assert_ne!(keys.first().unwrap(), keys.last().unwrap());
    }

    #[test]
    fn ensure_kv_pages_is_noop_when_capacity_already_suffices() {
        let experts = ExpertId::grid(1, 4);
        let profile = sample_profile(&experts);
        let config = ElasticArenaConfig::new(MIB, 64, 16 * MIB);
        let (mut arena, _) =
            ElasticArena::from_startup(128 * MIB, &experts, &profile, config).unwrap();

        let t0 = Instant::now();
        let report = arena.ensure_kv_pages(64, t0).unwrap();
        assert!(report.moved_experts.is_empty());
        assert_eq!(report.gained_kv_pages, 0);
        assert_eq!(arena.lent_generation(), 0);
        assert!(!arena.any_lent());
    }

    #[test]
    fn lend_clamps_hysteresis_when_remaining_experts_still_satisfy_needed_pages() {
        let experts = ExpertId::grid(1, 2);
        let profile = sample_profile(&experts);
        // 2 experts * 16 MiB = 32 MiB (< 64 MiB hysteresis), but satisfies needed_pages = 20.
        let config = ElasticArenaConfig::new(MIB, 64, 16 * MIB);
        let (mut arena, _) =
            ElasticArena::from_startup(96 * MIB, &experts, &profile, config).unwrap();

        let t0 = Instant::now();
        let report = arena.lend_for_kv(20, t0).expect("lends both remaining");
        assert_eq!(report.moved_experts.len(), 2);
        assert_eq!(report.gained_kv_pages, 32);
        assert_eq!(arena.gpu_expert_count(), 0);
        assert_eq!(arena.kv_capacity_pages(), 96);
    }

    #[test]
    fn non_divisible_slot_and_page_sizes_keep_partitions_disjoint_and_reject_bad_inputs() {
        let experts = ExpertId::grid(1, 4);
        let profile = sample_profile(&experts);
        // 3 MiB slots, 2 MiB pages, min 5 pages (10 MiB). Arena = 25 MiB -> 5 slots max -> all 4 fit (12 MiB).
        let config = ElasticArenaConfig {
            min_lend_pages: 2,
            reclaim_quiet_secs: 5,
            ..ElasticArenaConfig::new(2 * MIB, 5, 3 * MIB)
        };
        let (mut arena, startup) =
            ElasticArena::from_startup(25 * MIB, &experts, &profile, config).unwrap();
        assert_eq!(startup.host_experts.len(), 0);
        // 25 - 12 = 13 MiB -> 6 whole 2 MiB pages (12 MiB <= 13 MiB boundary).
        assert_eq!(arena.kv_capacity_pages(), 6);
        assert!(arena.kv_capacity_pages() * config.page_bytes <= arena.expert_boundary_bytes());

        let t0 = Instant::now();
        let lend = arena.lend_for_kv(2, t0).unwrap();
        // Lending 1 slot adds 3 MiB -> boundary 16 MiB -> 8 pages (gain 2 >= min_lend_pages).
        assert_eq!(lend.moved_experts.len(), 1);
        assert_eq!(lend.gained_kv_pages, 2);
        assert!(arena.kv_capacity_pages() * config.page_bytes <= arena.expert_boundary_bytes());

        // Duplicate experts and zero-sized configs fail closed.
        let dup = vec![ExpertId::new(0, 0), ExpertId::new(0, 0)];
        assert!(matches!(
            plan_startup(25 * MIB, &dup, &profile, config),
            Err(EngError::MemoryPlan(_))
        ));
        assert!(matches!(
            plan_startup(
                25 * MIB,
                &experts,
                &profile,
                ElasticArenaConfig::new(0, 5, 3 * MIB)
            ),
            Err(EngError::MemoryPlan(_))
        ));
        assert!(matches!(
            plan_startup(
                25 * MIB,
                &experts,
                &profile,
                ElasticArenaConfig::new(2 * MIB, 5, 0)
            ),
            Err(EngError::MemoryPlan(_))
        ));
    }
}
