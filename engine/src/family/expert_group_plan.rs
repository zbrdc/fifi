//! Shared backend-neutral host MoE expert-grouping, tile-packing, and inverse-slot-map planner.
//!
//! Consolidates the host routing -> expert-contiguous compact column layout -> optional `tile_m`
//! chunking -> optional LPT/residency-tier ordering -> inverse `(token, slot) -> compact_col`
//! mapping shared by Metal, CUDA, and MLX grouped MoE executors.
//!
//! Uses a two-pass `O(P + E)` counting sort backed by reusable [`ExpertGroupScratch`] buffers so
//! hot per-layer MoE prefill loops perform zero heap allocations after warmup.

use std::ops::Range;

use crate::EngError;
use crate::family::expert_bank::layer_stream::Home;

/// Sentinel placed in [`ExpertGroupPlan::col_of_pair`] for filtered/inactive `(token, slot)` pairs.
pub(crate) const INACTIVE_COL: u32 = u32::MAX;

/// Backend-neutral residency tier matching [`Home`] and hot-bank/staged/overflow execution.
#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum ResidencyTier {
    /// Resident on device / hot bank.
    #[default]
    Card = 0,
    /// Pinned host memory / staged cold transfer ring.
    Pinned = 1,
    /// On-disk / CPU overflow path.
    Disk = 2,
}

impl ResidencyTier {
    pub(crate) const COUNT: usize = 3;

    #[inline]
    pub(crate) const fn index(self) -> usize {
        self as usize
    }
}

impl From<Home> for ResidencyTier {
    #[inline]
    fn from(home: Home) -> Self {
        match home {
            Home::Card => Self::Card,
            Home::Pinned => Self::Pinned,
            Home::Disk => Self::Disk,
        }
    }
}

/// Ordering applied to emitted [`ExpertTile`] descriptors.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum TileOrder {
    /// Ascending tier (for tiered plans), then ascending `expert_id`, then chunk order.
    #[default]
    ExpertAsc,
    /// Longest Processing Time first: descending `count`, tie-breaking by ascending `expert_id`
    /// and then `col_base`. Does not permute `tok_of_col`, `pair_of_col`, or `col_of_pair`.
    LptDesc,
}

/// Configuration for building an [`ExpertGroupPlan`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct GroupPlanConfig {
    /// Maximum columns per emitted [`ExpertTile`]. `None` emits one tile per non-empty expert.
    pub(crate) tile_m: Option<u32>,
    pub(crate) order: TileOrder,
    /// For `true` with `order == TileOrder::LptDesc`, LPT sorting runs independently within each
    /// [`ResidencyTier`] partition so tiers remain contiguous in `tiles`.
    pub(crate) keep_tiers_contiguous: bool,
}

/// One scheduled work tile over `col_base..col_base + count` in the compact arrays.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ExpertTile {
    pub(crate) expert_id: u32,
    pub(crate) col_base: u32,
    pub(crate) count: u32,
    pub(crate) tier: ResidencyTier,
}

/// Zero-copy view over a contiguous slice of buckets, compact columns, and tiles.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct TierSlice<'a> {
    pub(crate) bucket_range: Range<usize>,
    pub(crate) col_range: Range<usize>,
    /// Length `bucket_range.len() + 1`, holding absolute offsets in `col_range`.
    pub(crate) bounds: &'a [u32],
    pub(crate) tiles: &'a [ExpertTile],
}

/// Reusable host scratch buffers that eliminate per-layer heap allocations across MoE layers.
#[derive(Debug, Default)]
pub(crate) struct ExpertGroupScratch {
    counts: Vec<u32>,
    bucket_of_expert: Vec<u32>,
    expert_of_bucket: Vec<u32>,
    tier_of_bucket: Vec<ResidencyTier>,
    cursors: Vec<u32>,
}

/// Backend-neutral grouped MoE plan built by `O(P + E)` two-pass counting sort.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub(crate) struct ExpertGroupPlan {
    pub(crate) n_tokens: usize,
    pub(crate) top_k: usize,
    pub(crate) n_experts: usize,
    /// Total active pairs placed into compact column order (`<= n_tokens * top_k`).
    pub(crate) total_active: usize,
    /// Number of distinct experts with at least one active pair.
    pub(crate) unique_experts: usize,
    /// Prefix sums (length `n_experts + 1`): bucket `b` owns
    /// `expert_bounds[b]..expert_bounds[b+1]`. For untiered plans, bucket `b == expert_id`.
    pub(crate) expert_bounds: Vec<u32>,
    /// Compact col `c` -> original flat pair `token * top_k + slot`.
    pub(crate) pair_of_col: Vec<u32>,
    /// Compact col `c` -> token index `token`.
    pub(crate) tok_of_col: Vec<u32>,
    /// Inverse map (length `n_tokens * top_k`): original flat pair -> compact col `c`, or [`INACTIVE_COL`].
    pub(crate) col_of_pair: Vec<u32>,
    /// Scheduled work tiles over non-empty experts, ordered per [`GroupPlanConfig::order`].
    pub(crate) tiles: Vec<ExpertTile>,
    /// Per-tier bucket ranges into `0..n_experts`.
    pub(crate) tier_buckets: [Range<usize>; ResidencyTier::COUNT],
    /// Per-tier compact column ranges into `0..total_active`.
    pub(crate) tier_cols: [Range<usize>; ResidencyTier::COUNT],
    /// Per-tier tile ranges into `0..tiles.len()` (contiguous for `ExpertAsc`
    /// or `keep_tiers_contiguous`).
    pub(crate) tier_tiles: [Range<usize>; ResidencyTier::COUNT],
}

impl ExpertGroupPlan {
    /// Builds a dense untiered plan from flat `i32` expert picks (`len == n_tokens * top_k`).
    /// Returns `Err(EngError::ModelOutput)` for any pick outside `0..n_experts`.
    pub(crate) fn build_dense(
        &mut self,
        scratch: &mut ExpertGroupScratch,
        n_tokens: usize,
        top_k: usize,
        n_experts: usize,
        picks: &[i32],
        cfg: GroupPlanConfig,
    ) -> Result<(), EngError> {
        self.build_dense_tiered(scratch, n_tokens, top_k, n_experts, picks, cfg, |_| {
            ResidencyTier::Card
        })
    }

    /// Builds a dense plan partitioned stably by [`ResidencyTier`] (`[Card | Pinned | Disk]`,
    /// ascending `expert_id` within each tier, ascending pair order within each expert).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn build_dense_tiered<F>(
        &mut self,
        scratch: &mut ExpertGroupScratch,
        n_tokens: usize,
        top_k: usize,
        n_experts: usize,
        picks: &[i32],
        cfg: GroupPlanConfig,
        tier_of: F,
    ) -> Result<(), EngError>
    where
        F: Fn(u32) -> ResidencyTier,
    {
        let total_pairs = n_tokens
            .checked_mul(top_k)
            .ok_or_else(|| EngError::BadRequest("expert group plan: pair count overflow".into()))?;
        if picks.len() != total_pairs {
            return Err(EngError::BadRequest(format!(
                "expert group plan: picks len {} != n_tokens({n_tokens}) * top_k({top_k})",
                picks.len()
            )));
        }
        if total_pairs > u32::MAX as usize || n_experts > u32::MAX as usize {
            return Err(EngError::BadRequest(
                "expert group plan: dimensions exceed u32".into(),
            ));
        }

        // Pass 1: validate and count picks per expert.
        scratch.counts.clear();
        scratch.counts.resize(n_experts, 0);
        for &pick in picks {
            let Some(e) = usize::try_from(pick).ok().filter(|&e| e < n_experts) else {
                return Err(EngError::ModelOutput(format!(
                    "expert group plan: invalid expert pick {pick} (n_experts={n_experts})"
                )));
            };
            scratch.counts[e] += 1;
        }

        self.prepare_buckets(scratch, n_tokens, top_k, n_experts, total_pairs, &tier_of);

        // Pass 2: counting scatter in token-major order.
        for (pair, &pick) in picks.iter().enumerate() {
            let bucket = scratch.bucket_of_expert[pick as usize] as usize;
            let col = scratch.cursors[bucket];
            scratch.cursors[bucket] = col + 1;
            let c = col as usize;
            self.pair_of_col[c] = pair as u32;
            self.tok_of_col[c] = (pair / top_k) as u32;
            self.col_of_pair[pair] = col;
        }

        self.emit_tiles(scratch, cfg);
        Ok(())
    }

    /// Builds a filtered plan from active `(token, slot, expert_id)` entries (e.g. skipping
    /// zero-weight or non-fused picks). Entries must be supplied in token-major order to preserve
    /// within-expert chunk stability.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn build_filtered<F>(
        &mut self,
        scratch: &mut ExpertGroupScratch,
        n_tokens: usize,
        top_k: usize,
        n_experts: usize,
        active: &[(u32, u32, u32)],
        cfg: GroupPlanConfig,
        tier_of: F,
    ) -> Result<(), EngError>
    where
        F: Fn(u32) -> ResidencyTier,
    {
        let total_pairs = n_tokens
            .checked_mul(top_k)
            .ok_or_else(|| EngError::BadRequest("expert group plan: pair count overflow".into()))?;
        if total_pairs > u32::MAX as usize || n_experts > u32::MAX as usize {
            return Err(EngError::BadRequest(
                "expert group plan: dimensions exceed u32".into(),
            ));
        }
        if active.len() > total_pairs {
            return Err(EngError::BadRequest(format!(
                "expert group plan: active len {} exceeds n_tokens * top_k ({total_pairs})",
                active.len()
            )));
        }

        scratch.counts.clear();
        scratch.counts.resize(n_experts, 0);
        for &(tok, slot, eid) in active {
            if tok as usize >= n_tokens || slot as usize >= top_k || eid as usize >= n_experts {
                return Err(EngError::BadRequest(format!(
                    "expert group plan: out-of-range active entry (tok={tok}/{n_tokens}, slot={slot}/{top_k}, eid={eid}/{n_experts})"
                )));
            }
            scratch.counts[eid as usize] += 1;
        }

        self.prepare_buckets(scratch, n_tokens, top_k, n_experts, active.len(), &tier_of);

        for &(tok, slot, eid) in active {
            let bucket = scratch.bucket_of_expert[eid as usize] as usize;
            let col = scratch.cursors[bucket];
            scratch.cursors[bucket] = col + 1;
            let pair = tok as usize * top_k + slot as usize;
            let c = col as usize;
            self.pair_of_col[c] = pair as u32;
            self.tok_of_col[c] = tok;
            self.col_of_pair[pair] = col;
        }

        self.emit_tiles(scratch, cfg);
        Ok(())
    }

    fn prepare_buckets<F>(
        &mut self,
        scratch: &mut ExpertGroupScratch,
        n_tokens: usize,
        top_k: usize,
        n_experts: usize,
        total_active: usize,
        tier_of: &F,
    ) where
        F: Fn(u32) -> ResidencyTier,
    {
        self.n_tokens = n_tokens;
        self.top_k = top_k;
        self.n_experts = n_experts;
        self.total_active = total_active;

        let mut tier_counts = [0usize; ResidencyTier::COUNT];
        for e in 0..n_experts {
            tier_counts[tier_of(e as u32).index()] += 1;
        }
        let mut tier_starts = [0usize; ResidencyTier::COUNT];
        tier_starts[1] = tier_counts[0];
        tier_starts[2] = tier_counts[0] + tier_counts[1];
        self.tier_buckets = [
            0..tier_starts[1],
            tier_starts[1]..tier_starts[2],
            tier_starts[2]..n_experts,
        ];

        scratch.bucket_of_expert.clear();
        scratch.bucket_of_expert.resize(n_experts, 0);
        scratch.expert_of_bucket.clear();
        scratch.expert_of_bucket.resize(n_experts, 0);
        scratch.tier_of_bucket.clear();
        scratch
            .tier_of_bucket
            .resize(n_experts, ResidencyTier::Card);

        let mut next_bucket = tier_starts;
        for e in 0..n_experts {
            let tier = tier_of(e as u32);
            let b = next_bucket[tier.index()];
            next_bucket[tier.index()] = b + 1;
            scratch.bucket_of_expert[e] = b as u32;
            scratch.expert_of_bucket[b] = e as u32;
            scratch.tier_of_bucket[b] = tier;
        }

        self.expert_bounds.clear();
        self.expert_bounds.reserve(n_experts + 1);
        scratch.cursors.clear();
        scratch.cursors.reserve(n_experts);
        let mut acc = 0u32;
        let mut unique = 0usize;
        for b in 0..n_experts {
            self.expert_bounds.push(acc);
            scratch.cursors.push(acc);
            let c = scratch.counts[scratch.expert_of_bucket[b] as usize];
            if c > 0 {
                unique += 1;
            }
            acc += c;
        }
        self.expert_bounds.push(acc);
        debug_assert_eq!(acc as usize, total_active);
        self.unique_experts = unique;

        for t in 0..ResidencyTier::COUNT {
            let br = &self.tier_buckets[t];
            let c0 = self.expert_bounds[br.start] as usize;
            let c1 = self.expert_bounds[br.end] as usize;
            self.tier_cols[t] = c0..c1;
        }

        let total_pairs = n_tokens * top_k;
        self.pair_of_col.resize(total_active, 0);
        self.tok_of_col.resize(total_active, 0);
        self.col_of_pair.clear();
        self.col_of_pair.resize(total_pairs, INACTIVE_COL);
    }

    fn emit_tiles(&mut self, scratch: &ExpertGroupScratch, cfg: GroupPlanConfig) {
        self.tiles.clear();
        let tile_cap = cfg.tile_m.unwrap_or(u32::MAX).max(1);
        let mut tier_tile_starts = [0usize; ResidencyTier::COUNT];
        let mut tier_tile_ends = [0usize; ResidencyTier::COUNT];
        for t in 0..ResidencyTier::COUNT {
            tier_tile_starts[t] = self.tiles.len();
            let br = self.tier_buckets[t].clone();
            for b in br {
                let start = self.expert_bounds[b];
                let end = self.expert_bounds[b + 1];
                let mut pos = start;
                let eid = scratch.expert_of_bucket[b];
                let tier = scratch.tier_of_bucket[b];
                while pos < end {
                    let count = (end - pos).min(tile_cap);
                    self.tiles.push(ExpertTile {
                        expert_id: eid,
                        col_base: pos,
                        count,
                        tier,
                    });
                    pos += count;
                }
            }
            tier_tile_ends[t] = self.tiles.len();
        }
        for t in 0..ResidencyTier::COUNT {
            self.tier_tiles[t] = tier_tile_starts[t]..tier_tile_ends[t];
        }

        if cfg.order == TileOrder::LptDesc {
            let cmp = |a: &ExpertTile, b: &ExpertTile| {
                b.count
                    .cmp(&a.count)
                    .then(a.expert_id.cmp(&b.expert_id))
                    .then(a.col_base.cmp(&b.col_base))
            };
            if cfg.keep_tiers_contiguous {
                for t in 0..ResidencyTier::COUNT {
                    let tr = self.tier_tiles[t].clone();
                    self.tiles[tr].sort_by(cmp);
                }
            } else {
                self.tiles.sort_by(cmp);
            }
        }
    }

    /// Zero-copy view over a single [`ResidencyTier`] partition.
    pub(crate) fn tier_slice(&self, tier: ResidencyTier) -> TierSlice<'_> {
        let t = tier.index();
        let br = self.tier_buckets[t].clone();
        let cr = self.tier_cols[t].clone();
        let tr = self.tier_tiles[t].clone();
        TierSlice {
            bucket_range: br.clone(),
            col_range: cr,
            bounds: &self.expert_bounds[br.start..=br.end],
            tiles: &self.tiles[tr],
        }
    }

    /// Zero-copy view over an arbitrary contiguous bucket range (e.g. `[0..bank_slots]`).
    pub(crate) fn bucket_range_slice(
        &self,
        range: Range<usize>,
    ) -> Result<TierSlice<'_>, EngError> {
        if range.start > range.end || range.end > self.n_experts {
            return Err(EngError::BadRequest(format!(
                "expert group plan: bucket range {range:?} out of bounds for n_experts={}",
                self.n_experts
            )));
        }
        let c0 = self.expert_bounds[range.start] as usize;
        let c1 = self.expert_bounds[range.end] as usize;
        Ok(TierSlice {
            bucket_range: range.clone(),
            col_range: c0..c1,
            bounds: &self.expert_bounds[range.start..=range.end],
            tiles: &[],
        })
    }

    /// Appends all distinct active expert IDs (sorted ascending) into `out` (e.g. for
    /// [`crate::family::expert_bank::layer_stream::Picks`]).
    pub(crate) fn active_experts_sorted(&self, out: &mut Vec<u32>) {
        out.clear();
        for tile in &self.tiles {
            out.push(tile.expert_id);
        }
        out.sort_unstable();
        out.dedup();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn filtered_tiled_lpt_plan_preserves_inverse_map_and_reuses_scratch() {
        let mut scratch = ExpertGroupScratch::default();
        let mut plan = ExpertGroupPlan::default();
        // 40 tokens, top_k=2, 8 experts: expert 3 gets 35 picks (-> tiles of 32 + 3),
        // expert 1 gets 10 picks, expert 5 gets 5 picks; remaining pairs inactive.
        let mut active: Vec<(u32, u32, u32)> = Vec::new();
        for t in 0..35u32 {
            active.push((t, 0, 3));
        }
        for t in 0..10u32 {
            active.push((t, 1, 1));
        }
        for t in 10..15u32 {
            active.push((t, 1, 5));
        }
        let cfg = GroupPlanConfig {
            tile_m: Some(32),
            order: TileOrder::LptDesc,
            keep_tiers_contiguous: false,
        };
        plan.build_filtered(&mut scratch, 40, 2, 8, &active, cfg, |_| {
            ResidencyTier::Card
        })
        .expect("build_filtered");
        assert_eq!(plan.total_active, 50);
        assert_eq!(plan.unique_experts, 3);
        // LPT order: 32 (eid 3), 10 (eid 1), 5 (eid 5), 3 (eid 3 tail).
        let summary: Vec<(u32, u32)> = plan.tiles.iter().map(|t| (t.expert_id, t.count)).collect();
        assert_eq!(summary, vec![(3, 32), (1, 10), (5, 5), (3, 3)]);

        // Verify bijection between active pairs and compact columns despite LPT tile sort.
        for &(tok, slot, _eid) in &active {
            let pair = tok as usize * 2 + slot as usize;
            let col = plan.col_of_pair[pair];
            assert_ne!(col, INACTIVE_COL);
            assert_eq!(plan.pair_of_col[col as usize], pair as u32);
            assert_eq!(plan.tok_of_col[col as usize], tok);
        }
        // Inactive pairs remain marked INACTIVE_COL.
        assert_eq!(plan.col_of_pair[39 * 2 + 1], INACTIVE_COL);

        // Reuse same scratch + plan on a smaller layer (no stale data).
        let active2 = vec![(0u32, 0u32, 2u32), (1, 0, 2)];
        plan.build_filtered(&mut scratch, 2, 2, 4, &active2, cfg, |_| {
            ResidencyTier::Card
        })
        .expect("reuse build_filtered");
        assert_eq!(plan.total_active, 2);
        assert_eq!(plan.unique_experts, 1);
        assert_eq!(plan.tiles.len(), 1);
        assert_eq!(plan.tiles[0].expert_id, 2);
        assert_eq!(plan.tiles[0].count, 2);
    }

    #[test]
    fn dense_tiered_plan_partitions_card_pinned_disk_stably() {
        let mut scratch = ExpertGroupScratch::default();
        let mut plan = ExpertGroupPlan::default();
        // 3 tokens, top_k=2, 6 experts:
        // Card: {2, 5}, Pinned: {1, 4}, Disk: {0, 3}.
        let picks = [0i32, 5, 4, 2, 3, 2];
        let tier_of = |e: u32| match e {
            2 | 5 => ResidencyTier::Card,
            1 | 4 => ResidencyTier::Pinned,
            _ => ResidencyTier::Disk,
        };
        plan.build_dense_tiered(
            &mut scratch,
            3,
            2,
            6,
            &picks,
            GroupPlanConfig::default(),
            tier_of,
        )
        .expect("tiered dense plan");

        // Compact order must be: Card (eid 2: pairs 3,5; eid 5: pair 1),
        // Pinned (eid 4: pair 2), Disk (eid 0: pair 0; eid 3: pair 4).
        assert_eq!(plan.pair_of_col, vec![3, 5, 1, 2, 0, 4]);
        assert_eq!(plan.tok_of_col, vec![1, 2, 0, 1, 0, 2]);
        for (col, &pair) in plan.pair_of_col.iter().enumerate() {
            assert_eq!(plan.col_of_pair[pair as usize], col as u32);
        }

        let card = plan.tier_slice(ResidencyTier::Card);
        assert_eq!(card.col_range, 0..3);
        assert_eq!(card.tiles.len(), 2);
        assert_eq!(card.tiles[0].expert_id, 2);
        assert_eq!(card.tiles[1].expert_id, 5);

        let pinned = plan.tier_slice(ResidencyTier::Pinned);
        assert_eq!(pinned.col_range, 3..4);
        assert_eq!(pinned.tiles.len(), 1);
        assert_eq!(pinned.tiles[0].expert_id, 4);

        let disk = plan.tier_slice(ResidencyTier::Disk);
        assert_eq!(disk.col_range, 4..6);
        assert_eq!(disk.tiles.len(), 2);
        assert_eq!(disk.tiles[0].expert_id, 0);
        assert_eq!(disk.tiles[1].expert_id, 3);

        let mut active_eids = Vec::new();
        plan.active_experts_sorted(&mut active_eids);
        assert_eq!(active_eids, vec![0, 2, 3, 4, 5]);
        assert_eq!(ResidencyTier::from(Home::Card), ResidencyTier::Card);
        assert_eq!(ResidencyTier::from(Home::Pinned), ResidencyTier::Pinned);
        assert_eq!(ResidencyTier::from(Home::Disk), ResidencyTier::Disk);
    }

    #[test]
    fn dense_plan_rejects_invalid_pick() {
        let mut scratch = ExpertGroupScratch::default();
        let mut plan = ExpertGroupPlan::default();
        let err = plan
            .build_dense(
                &mut scratch,
                2,
                2,
                4,
                &[0, 1, -1, 2],
                GroupPlanConfig::default(),
            )
            .expect_err("negative pick must be rejected");
        assert!(matches!(err, EngError::ModelOutput(_)));
    }
}
