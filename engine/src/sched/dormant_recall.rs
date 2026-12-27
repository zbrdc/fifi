//! Shared dormant-block residency controller for sparse KV recall.
//!
//! Tracks per-block EMA attention utility across committed token blocks (`0..num_blocks`). The
//! controller protects the prefix sink and the trailing recent blocks. It demotes cold blocks under
//! watermark hysteresis into `CappedStub { chunk_id }` entries. It schedules promotion back to
//! `Hot` for a sparse top-K selection that touches capped blocks.

use std::collections::BTreeSet;

use crate::EngError;

/// Configuration for the dormant-block residency and recall policy.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct DormantBlockConfig {
    /// Tokens per KV block (positive power of two).
    pub(crate) block_tokens: usize,
    /// Number of leading blocks `[0, sink_blocks)` pinned in hot residency.
    pub(crate) sink_blocks: usize,
    /// Number of trailing blocks `[num_blocks - recent_blocks, num_blocks)` pinned in hot residency.
    pub(crate) recent_blocks: usize,
    /// Target hot-block count after watermark demotion completes.
    pub(crate) low_watermark_blocks: usize,
    /// Hot-block count threshold above which demotion triggers.
    pub(crate) high_watermark_blocks: usize,
    /// Exponential moving average decay factor in `[0.0, 1.0)`.
    pub(crate) ema_decay: f32,
    /// Minimum dormant mass share in `(0.0, 1.0]` that stalls decode for synchronous recall.
    pub(crate) dormant_mass_stall_threshold: f32,
}

impl DormantBlockConfig {
    /// Validates every parameter and fails closed with `BadRequest` on out-of-range or NaN inputs.
    pub(crate) fn validate(&self) -> Result<(), EngError> {
        if self.block_tokens == 0 || !self.block_tokens.is_power_of_two() {
            return Err(EngError::BadRequest(format!(
                "dormant_recall: block_tokens ({}) must be a positive power of two",
                self.block_tokens
            )));
        }
        let protected = self
            .sink_blocks
            .checked_add(self.recent_blocks)
            .ok_or_else(|| {
                EngError::BadRequest("dormant_recall: protected blocks overflow".into())
            })?;
        if protected > self.low_watermark_blocks {
            return Err(EngError::BadRequest(format!(
                "dormant_recall: sink_blocks + recent_blocks ({protected}) exceeds low_watermark_blocks ({})",
                self.low_watermark_blocks
            )));
        }
        if self.low_watermark_blocks > self.high_watermark_blocks {
            return Err(EngError::BadRequest(format!(
                "dormant_recall: low_watermark_blocks ({}) exceeds high_watermark_blocks ({})",
                self.low_watermark_blocks, self.high_watermark_blocks
            )));
        }
        if !self.ema_decay.is_finite() || !(0.0..1.0).contains(&self.ema_decay) {
            return Err(EngError::BadRequest(format!(
                "dormant_recall: ema_decay ({}) must be finite and in [0.0, 1.0)",
                self.ema_decay
            )));
        }
        if !self.dormant_mass_stall_threshold.is_finite()
            || self.dormant_mass_stall_threshold <= 0.0
            || self.dormant_mass_stall_threshold > 1.0
        {
            return Err(EngError::BadRequest(format!(
                "dormant_recall: dormant_mass_stall_threshold ({}) must be finite and in (0.0, 1.0]",
                self.dormant_mass_stall_threshold
            )));
        }
        Ok(())
    }
}

/// Residency state of a single committed KV block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BlockResidency {
    /// Block bytes are resident in hot device memory.
    Hot,
    /// Block bytes were evicted from hot device memory and retained under a content chunk id.
    CappedStub { chunk_id: [u8; 32] },
}

/// Residency transitions planned on one decode observation step.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct RecallPlan {
    /// Capped blocks recalled to `Hot`, deduplicated and sorted by ascending block index.
    pub(crate) promotions: Vec<(usize, [u8; 32])>,
    /// Hot blocks demoted to `CappedStub` in lowest-EMA-utility order (ties by lowest index).
    pub(crate) demotions: Vec<(usize, [u8; 32])>,
    /// True for a step with at least one promoted dormant block and a dormant mass that met the
    /// stall threshold.
    pub(crate) stall_for_recall: bool,
    /// Fraction of observed attention mass landing on blocks that were `CappedStub` prior to recall.
    pub(crate) dormant_mass_share: f32,
    /// Hot block count after applying promotions and demotions.
    pub(crate) hot_blocks: usize,
    /// Capped block count after applying promotions and demotions.
    pub(crate) capped_blocks: usize,
}

/// Deterministic controller for dormant KV block capping, EMA utility tracking, and recall.
#[derive(Clone, Debug)]
pub(crate) struct DormantBlockTracker {
    config: DormantBlockConfig,
    committed_tokens: usize,
    residencies: Vec<BlockResidency>,
    utilities: Vec<f32>,
}

/// Snapshot of [`DormantBlockTracker`] mutable state for transactional rollback.
#[derive(Clone, Debug)]
#[cfg_attr(not(any(test, feature = "native-cuda")), allow(dead_code))]
pub(crate) struct TrackerSnapshot {
    committed_tokens: usize,
    residencies: Vec<BlockResidency>,
    utilities: Vec<f32>,
}

impl DormantBlockTracker {
    /// Captures a rollback snapshot of residencies, utilities, and committed token count.
    #[cfg_attr(not(any(test, feature = "native-cuda")), allow(dead_code))]
    pub(crate) fn snapshot(&self) -> TrackerSnapshot {
        TrackerSnapshot {
            committed_tokens: self.committed_tokens,
            residencies: self.residencies.clone(),
            utilities: self.utilities.clone(),
        }
    }

    /// Restores a previously captured [`TrackerSnapshot`].
    #[cfg_attr(not(any(test, feature = "native-cuda")), allow(dead_code))]
    pub(crate) fn restore_snapshot(&mut self, snap: TrackerSnapshot) {
        self.committed_tokens = snap.committed_tokens;
        self.residencies = snap.residencies;
        self.utilities = snap.utilities;
    }

    /// Creates a new tracker after validating `config`.
    pub(crate) fn new(config: DormantBlockConfig) -> Result<Self, EngError> {
        config.validate()?;
        Ok(Self {
            config,
            committed_tokens: 0,
            residencies: Vec::new(),
            utilities: Vec::new(),
        })
    }

    /// Returns the tracker configuration.
    pub(crate) fn config(&self) -> &DormantBlockConfig {
        &self.config
    }

    /// Returns the number of committed blocks currently tracked.
    pub(crate) fn num_blocks(&self) -> usize {
        self.residencies.len()
    }

    /// For a tracked `block`, returns its residency state.
    pub(crate) fn residency(&self, block: usize) -> Option<BlockResidency> {
        self.residencies.get(block).copied()
    }

    /// For a tracked `block`, returns its EMA attention utility.
    pub(crate) fn utility(&self, block: usize) -> Option<f32> {
        self.utilities.get(block).copied()
    }

    /// Returns the current number of hot blocks.
    pub(crate) fn hot_blocks(&self) -> usize {
        self.residencies
            .iter()
            .filter(|res| matches!(res, BlockResidency::Hot))
            .count()
    }

    /// Returns the current number of capped blocks.
    pub(crate) fn capped_blocks(&self) -> usize {
        self.residencies.len() - self.hot_blocks()
    }

    /// Clears all tracked tokens, residencies, and utilities for a fresh session.
    pub(crate) fn reset(&mut self) {
        self.committed_tokens = 0;
        self.residencies.clear();
        self.utilities.clear();
    }

    /// Rewinds tracked state to `committed_tokens` after a prefix restore. On request, it also
    /// marks the remaining blocks `Hot`.
    pub(crate) fn rewind_to(&mut self, committed_tokens: usize, all_hot_before: bool) {
        let num_blocks = committed_tokens.div_ceil(self.config.block_tokens);
        self.committed_tokens = committed_tokens;
        self.residencies.truncate(num_blocks);
        self.utilities.truncate(num_blocks);
        if all_hot_before {
            self.residencies.fill(BlockResidency::Hot);
        }
    }

    /// Seeds tracker state for `committed_tokens` all-hot blocks (used after importing a
    /// resident prefix snapshot directly onto device buffers).
    #[cfg(any(test, feature = "native-cuda"))]
    pub(crate) fn seed_hot(&mut self, committed_tokens: usize) {
        let num_blocks = committed_tokens.div_ceil(self.config.block_tokens);
        self.committed_tokens = committed_tokens;
        self.residencies.clear();
        self.residencies.resize(num_blocks, BlockResidency::Hot);
        self.utilities.clear();
        self.utilities.resize(num_blocks, 0.0);
    }

    /// Marks `block` as `CappedStub { chunk_id }` after an external pool victim eviction.
    #[cfg(any(test, feature = "native-cuda"))]
    pub(crate) fn mark_capped(&mut self, block: usize, chunk_id: [u8; 32]) {
        if let Some(res) = self.residencies.get_mut(block) {
            *res = BlockResidency::CappedStub { chunk_id };
        }
    }

    /// Marks `block` as `Hot` after an external restoration.
    #[cfg(feature = "native-cuda")]
    pub(crate) fn mark_hot(&mut self, block: usize) {
        if let Some(res) = self.residencies.get_mut(block) {
            *res = BlockResidency::Hot;
        }
    }

    /// Ensures the tracker covers `block` (growing with `Hot` entries as needed) and marks it `Hot`.
    #[cfg(feature = "native-cuda")]
    pub(crate) fn ensure_hot_block(&mut self, block: usize, committed_tokens: usize) {
        let need = block + 1;
        if self.residencies.len() < need {
            self.residencies.resize(need, BlockResidency::Hot);
            self.utilities.resize(need, 0.0);
        }
        self.residencies[block] = BlockResidency::Hot;
        self.committed_tokens = self.committed_tokens.max(committed_tokens);
    }

    /// Validates step observations, updates EMA utilities, and promotes recalled or protected
    /// stubs. The tracker also demotes lowest-utility eligible blocks for a hot count above the
    /// high watermark.
    pub(crate) fn observe_and_plan(
        &mut self,
        committed_tokens: usize,
        block_masses: &[f32],
        top_blocks: &[usize],
        chunk_id_of: impl Fn(usize) -> [u8; 32],
    ) -> Result<RecallPlan, EngError> {
        self.observe_and_plan_bounded(
            committed_tokens,
            block_masses,
            top_blocks,
            chunk_id_of,
            true,
            |_, cands| cands.len(),
        )
    }

    /// Like [`Self::observe_and_plan`], with explicit `update_ema` control (preventing synthetic
    /// priors from diluting real attention EMA utilities). The function also takes a pre-mutation
    /// `admissible_limit` callback. The callback bounds demotions to what the cold storage tiers
    /// can safely hold.
    pub(crate) fn observe_and_plan_bounded(
        &mut self,
        committed_tokens: usize,
        block_masses: &[f32],
        top_blocks: &[usize],
        chunk_id_of: impl Fn(usize) -> [u8; 32],
        update_ema: bool,
        admissible_limit: impl FnOnce(&[(usize, [u8; 32])], &[(usize, [u8; 32])]) -> usize,
    ) -> Result<RecallPlan, EngError> {
        if committed_tokens < self.committed_tokens {
            return Err(EngError::BadRequest(format!(
                "dormant_recall: committed_tokens ({committed_tokens}) regressed below {}",
                self.committed_tokens
            )));
        }
        let num_blocks = committed_tokens.div_ceil(self.config.block_tokens);
        if block_masses.len() != num_blocks {
            return Err(EngError::BadRequest(format!(
                "dormant_recall: block_masses length ({}) does not match expected num_blocks ({num_blocks})",
                block_masses.len()
            )));
        }
        for (idx, &mass) in block_masses.iter().enumerate() {
            if !mass.is_finite() || mass < 0.0 {
                return Err(EngError::BadRequest(format!(
                    "dormant_recall: block_masses[{idx}] ({mass}) must be finite and non-negative"
                )));
            }
        }
        for &block in top_blocks {
            if block >= num_blocks {
                return Err(EngError::BadRequest(format!(
                    "dormant_recall: top_blocks index ({block}) out of bounds for {num_blocks} blocks"
                )));
            }
        }

        if num_blocks > self.residencies.len() {
            self.residencies.resize(num_blocks, BlockResidency::Hot);
            self.utilities.resize(num_blocks, 0.0);
        }
        self.committed_tokens = committed_tokens;

        if num_blocks == 0 {
            return Ok(RecallPlan {
                promotions: Vec::new(),
                demotions: Vec::new(),
                stall_for_recall: false,
                dormant_mass_share: 0.0,
                hot_blocks: 0,
                capped_blocks: 0,
            });
        }

        let decay = self.config.ema_decay;
        let one_minus_decay = 1.0 - decay;
        let mut total_mass = 0.0_f64;
        let mut dormant_mass = 0.0_f64;
        for (b, &mass) in block_masses.iter().enumerate() {
            if update_ema {
                self.utilities[b] = decay * self.utilities[b] + one_minus_decay * mass;
            }
            let mass_f64 = f64::from(mass);
            total_mass += mass_f64;
            if matches!(self.residencies[b], BlockResidency::CappedStub { .. }) {
                dormant_mass += mass_f64;
            }
        }
        let dormant_mass_share = (dormant_mass / total_mass.max(1e-12)) as f32;

        let top_set: BTreeSet<usize> = top_blocks.iter().copied().collect();
        let mut promoted_this_step = vec![false; num_blocks];
        let mut promotions = Vec::new();
        for (b, residency) in self.residencies.iter_mut().enumerate() {
            let needs_hot = top_set.contains(&b) || is_protected(b, num_blocks, &self.config);
            if needs_hot && let BlockResidency::CappedStub { chunk_id } = *residency {
                *residency = BlockResidency::Hot;
                promoted_this_step[b] = true;
                promotions.push((b, chunk_id));
            }
        }

        let stall_for_recall = !promotions.is_empty()
            && dormant_mass_share >= self.config.dormant_mass_stall_threshold;

        let mut hot_count = self.hot_blocks();
        let mut demotions = Vec::new();
        if hot_count > self.config.high_watermark_blocks {
            let target_demote = hot_count - self.config.low_watermark_blocks;
            let mut eligible: Vec<usize> = (0..num_blocks)
                .filter(|&b| {
                    matches!(self.residencies[b], BlockResidency::Hot)
                        && !is_protected(b, num_blocks, &self.config)
                        && !promoted_this_step[b]
                })
                .collect();
            eligible.sort_by(|&a, &b| {
                self.utilities[a]
                    .total_cmp(&self.utilities[b])
                    .then_with(|| {
                        if self.utilities[a] == 0.0 && self.utilities[b] == 0.0 {
                            block_masses[a].total_cmp(&block_masses[b])
                        } else {
                            std::cmp::Ordering::Equal
                        }
                    })
                    .then_with(|| a.cmp(&b))
            });
            eligible.truncate(target_demote);
            let candidate_pairs: Vec<(usize, [u8; 32])> =
                eligible.iter().map(|&b| (b, chunk_id_of(b))).collect();
            let allowed =
                admissible_limit(&promotions, &candidate_pairs).min(candidate_pairs.len());
            for (b, chunk_id) in candidate_pairs.into_iter().take(allowed) {
                self.residencies[b] = BlockResidency::CappedStub { chunk_id };
                demotions.push((b, chunk_id));
                hot_count -= 1;
            }
        }

        Ok(RecallPlan {
            promotions,
            demotions,
            stall_for_recall,
            dormant_mass_share,
            hot_blocks: hot_count,
            capped_blocks: num_blocks - hot_count,
        })
    }
}

fn is_protected(block_idx: usize, num_blocks: usize, config: &DormantBlockConfig) -> bool {
    let recent_start = num_blocks.saturating_sub(config.recent_blocks);
    block_idx < config.sink_blocks || block_idx >= recent_start
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_config() -> DormantBlockConfig {
        DormantBlockConfig {
            block_tokens: 128,
            sink_blocks: 1,
            recent_blocks: 1,
            low_watermark_blocks: 4,
            high_watermark_blocks: 6,
            ema_decay: 0.5,
            dormant_mass_stall_threshold: 0.2,
        }
    }

    fn chunk_id(block: usize) -> [u8; 32] {
        let mut id = [0u8; 32];
        id[..8].copy_from_slice(&(block as u64).to_le_bytes());
        id[8] = 0xA5;
        id
    }

    #[test]
    fn config_and_input_validation_refuse_invalid_parameters_fail_closed() {
        let base = test_config();

        let bad_configs = [
            DormantBlockConfig {
                block_tokens: 0,
                ..base
            },
            DormantBlockConfig {
                block_tokens: 96,
                ..base
            },
            DormantBlockConfig {
                sink_blocks: 3,
                recent_blocks: 2,
                low_watermark_blocks: 4,
                ..base
            },
            DormantBlockConfig {
                low_watermark_blocks: 7,
                high_watermark_blocks: 6,
                ..base
            },
            DormantBlockConfig {
                ema_decay: -0.01,
                ..base
            },
            DormantBlockConfig {
                ema_decay: 1.0,
                ..base
            },
            DormantBlockConfig {
                ema_decay: f32::NAN,
                ..base
            },
            DormantBlockConfig {
                dormant_mass_stall_threshold: 0.0,
                ..base
            },
            DormantBlockConfig {
                dormant_mass_stall_threshold: 1.01,
                ..base
            },
            DormantBlockConfig {
                dormant_mass_stall_threshold: f32::NAN,
                ..base
            },
        ];
        for cfg in bad_configs {
            assert!(
                matches!(DormantBlockTracker::new(cfg), Err(EngError::BadRequest(_))),
                "expected BadRequest for {cfg:?}"
            );
        }

        let mut tracker = DormantBlockTracker::new(base).unwrap();
        let initial = tracker
            .observe_and_plan(512, &[0.25; 4], &[0, 3], chunk_id)
            .unwrap();
        assert_eq!(initial.hot_blocks, 4);

        assert!(matches!(
            tracker.observe_and_plan(256, &[0.5; 2], &[], chunk_id),
            Err(EngError::BadRequest(_))
        ));
        assert!(matches!(
            tracker.observe_and_plan(512, &[0.5; 3], &[], chunk_id),
            Err(EngError::BadRequest(_))
        ));
        assert!(matches!(
            tracker.observe_and_plan(512, &[0.25, f32::NAN, 0.25, 0.25], &[], chunk_id),
            Err(EngError::BadRequest(_))
        ));
        assert!(matches!(
            tracker.observe_and_plan(512, &[0.25, -0.01, 0.25, 0.25], &[], chunk_id),
            Err(EngError::BadRequest(_))
        ));
        assert!(matches!(
            tracker.observe_and_plan(512, &[0.25; 4], &[4], chunk_id),
            Err(EngError::BadRequest(_))
        ));
        // Failed calls must leave tracked block count and utilities unchanged.
        assert_eq!(tracker.num_blocks(), 4);
        assert!((tracker.utility(1).unwrap() - 0.125).abs() < 1e-6);
    }

    #[test]
    fn sink_and_recent_blocks_are_immune_to_demotion_even_with_zero_mass() {
        let cfg = DormantBlockConfig {
            block_tokens: 128,
            sink_blocks: 2,
            recent_blocks: 3,
            low_watermark_blocks: 6,
            high_watermark_blocks: 8,
            ema_decay: 0.5,
            dormant_mass_stall_threshold: 0.2,
        };
        let mut tracker = DormantBlockTracker::new(cfg).unwrap();
        // 12 blocks: sink 0..2 and recent 9..12 have 0 mass; middle 2..9 have positive mass.
        let mut masses = vec![0.0_f32; 12];
        for (i, slot) in masses.iter_mut().enumerate().take(9).skip(2) {
            *slot = (i as f32) * 0.1;
        }
        let plan = tracker
            .observe_and_plan(12 * 128, &masses, &[7, 8], chunk_id)
            .unwrap();
        assert_eq!(plan.hot_blocks, 6);
        assert_eq!(plan.capped_blocks, 6);
        let demoted: Vec<usize> = plan.demotions.iter().map(|&(b, _)| b).collect();
        assert_eq!(demoted, vec![2, 3, 4, 5, 6, 7]);
        for b in [0, 1, 8, 9, 10, 11] {
            assert_eq!(tracker.residency(b), Some(BlockResidency::Hot));
        }
    }

    #[test]
    fn hysteresis_watermarks_demote_lowest_ema_with_oldest_tie_break() {
        let mut tracker = DormantBlockTracker::new(test_config()).unwrap();
        // 10 blocks: blocks 1..=4 tie at mass 0.1, blocks 5..=8 have higher mass.
        let masses = [0.0, 0.1, 0.1, 0.1, 0.1, 0.2, 0.3, 0.4, 0.5, 0.0];
        let plan = tracker
            .observe_and_plan(10 * 128, &masses, &[], chunk_id)
            .unwrap();
        assert_eq!(plan.hot_blocks, 4);
        assert_eq!(plan.capped_blocks, 6);
        let demoted: Vec<usize> = plan.demotions.iter().map(|&(b, _)| b).collect();
        assert_eq!(demoted, vec![1, 2, 3, 4, 5, 6]);

        // Growing to 11 blocks yields 5 hot blocks <= high_watermark (6): no demotion.
        let masses_11 = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.4, 0.5, 0.3, 0.1];
        let plan_11 = tracker
            .observe_and_plan(11 * 128, &masses_11, &[], chunk_id)
            .unwrap();
        assert!(plan_11.demotions.is_empty());
        assert_eq!(plan_11.hot_blocks, 5);

        // Growing to 13 blocks yields 7 hot blocks > high_watermark (6): demote down to 4.
        let masses_13 = [
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.4, 0.5, 0.3, 0.2, 0.05, 0.0,
        ];
        let plan_13 = tracker
            .observe_and_plan(13 * 128, &masses_13, &[], chunk_id)
            .unwrap();
        assert_eq!(plan_13.hot_blocks, 4);
        assert_eq!(plan_13.demotions.len(), 3);
    }

    #[test]
    fn cold_span_capping_needle_promotion_and_stall_for_recall() {
        let cfg = DormantBlockConfig {
            block_tokens: 128,
            sink_blocks: 1,
            recent_blocks: 1,
            low_watermark_blocks: 6,
            high_watermark_blocks: 8,
            ema_decay: 0.5,
            dormant_mass_stall_threshold: 0.20,
        };
        let mut tracker = DormantBlockTracker::new(cfg).unwrap();

        // 16 blocks; blocks 1..10 have low mass and are capped down to 6 hot blocks.
        let mut lull_masses = vec![0.0_f32; 16];
        for (b, slot) in lull_masses.iter_mut().enumerate().take(15).skip(11) {
            *slot = 0.25 + (b as f32) * 0.01;
        }
        let lull = tracker
            .observe_and_plan(16 * 128, &lull_masses, &[11, 12, 13, 14], chunk_id)
            .unwrap();
        assert_eq!(lull.hot_blocks, 6);
        assert_eq!(lull.capped_blocks, 10);
        assert_eq!(
            tracker.residency(5),
            Some(BlockResidency::CappedStub {
                chunk_id: chunk_id(5)
            })
        );

        // Low-mass recall of capped blocks 7 and 5 (duplicates in top_blocks): below stall threshold.
        let mut low_recall = vec![0.0_f32; 16];
        low_recall[5] = 0.03;
        low_recall[7] = 0.02;
        low_recall[11] = 0.95;
        let low_plan = tracker
            .observe_and_plan(16 * 128, &low_recall, &[7, 5, 7], chunk_id)
            .unwrap();
        assert_eq!(
            low_plan.promotions,
            vec![(5, chunk_id(5)), (7, chunk_id(7))]
        );
        assert!(!low_plan.stall_for_recall);
        assert!((low_plan.dormant_mass_share - 0.05).abs() < 1e-5);
        assert_eq!(low_plan.hot_blocks, 8);
        assert!(low_plan.demotions.is_empty());

        // Add one more block to cross high_watermark (9 > 8), keeping block 4 capped.
        let mut grow_masses = vec![0.0_f32; 17];
        grow_masses[5] = 0.4;
        grow_masses[7] = 0.4;
        grow_masses[11] = 0.4;
        let grow_plan = tracker
            .observe_and_plan(17 * 128, &grow_masses, &[5, 7, 11], chunk_id)
            .unwrap();
        assert_eq!(grow_plan.hot_blocks, 6);
        assert_eq!(
            tracker.residency(4),
            Some(BlockResidency::CappedStub {
                chunk_id: chunk_id(4)
            })
        );

        // High-mass needle query on capped block 4 triggers stall_for_recall and protects block 4.
        let mut spike = vec![0.0_f32; 17];
        spike[4] = 0.45;
        spike[11] = 0.55;
        let spike_plan = tracker
            .observe_and_plan(17 * 128, &spike, &[4, 11], chunk_id)
            .unwrap();
        assert_eq!(spike_plan.promotions, vec![(4, chunk_id(4))]);
        assert!(spike_plan.stall_for_recall);
        assert!((spike_plan.dormant_mass_share - 0.45).abs() < 1e-5);
        assert_eq!(tracker.residency(4), Some(BlockResidency::Hot));
    }

    #[test]
    fn zero_churn_steady_state_emits_no_promotions_or_demotions() {
        let mut tracker = DormantBlockTracker::new(test_config()).unwrap();
        let masses = [0.1, 0.2, 0.3, 0.25, 0.15];
        for _ in 0..10 {
            let plan = tracker
                .observe_and_plan(5 * 128, &masses, &[1, 2, 3], chunk_id)
                .unwrap();
            assert!(plan.promotions.is_empty());
            assert!(plan.demotions.is_empty());
            assert!(!plan.stall_for_recall);
            assert_eq!(plan.hot_blocks, 5);
            assert_eq!(plan.capped_blocks, 0);
        }
    }

    #[test]
    fn bounded_plan_without_ema_preserves_utilities_and_caps_demotions() {
        let mut tracker = DormantBlockTracker::new(test_config()).unwrap();
        // Real observation sets non-zero utility on block 2.
        let real_masses = [0.1, 0.0, 0.8, 0.0, 0.1, 0.0];
        let _ = tracker
            .observe_and_plan(6 * 128, &real_masses, &[2], chunk_id)
            .unwrap();
        let u2_before = tracker.utility(2).unwrap();
        assert!(u2_before > 0.3);

        // Unobserved synthetic tie-break pass (`update_ema = false`) must not touch `utilities[2]`,
        // must use `masses` only for `utilities == 0.0` blocks, and must respect `admissible_limit = 2`.
        let snap = tracker.snapshot();
        let synth_priors = [0.9, 0.05, 0.01, 0.2, 0.3, 0.4, 0.5, 0.9];
        let plan = tracker
            .observe_and_plan_bounded(8 * 128, &synth_priors, &[], chunk_id, false, |_, cands| {
                assert!(cands.len() >= 3);
                2
            })
            .unwrap();
        assert_eq!(tracker.utility(2).unwrap(), u2_before);
        assert_eq!(tracker.utility(6).unwrap(), 0.0);
        // Only 2 blocks demoted (1 and 3, both utility 0.0 ordered by synth_priors[1]=0.05 < synth_priors[3]=0.2).
        assert_eq!(plan.demotions, vec![(1, chunk_id(1)), (3, chunk_id(3))]);
        assert_eq!(plan.hot_blocks, 6);
        assert_eq!(tracker.residency(2), Some(BlockResidency::Hot));
        assert_eq!(tracker.residency(4), Some(BlockResidency::Hot));

        tracker.restore_snapshot(snap);
        assert_eq!(tracker.num_blocks(), 6);
        assert_eq!(tracker.residency(1), Some(BlockResidency::Hot));
    }
}

#[cfg(all(test, feature = "native-cuda"))]
mod cuda_tests {
    use std::time::Instant;

    use super::*;
    use crate::kernels::cuda::resident::attn_decode::{AttnSpan, AttnSplit};
    use crate::kernels::cuda::resident::attn_decode_q8::{
        AttnDecodeQ8Call, AttnQ8Shape, attn_q8_part_bytes,
    };
    use crate::kernels::cuda::resident::kv8_append::{Kv8CodeScale, Kv8Data, Kv8Shape};
    use crate::kernels::cuda::resident::quantize_q8_1::{QuantizeCall, q8_1_bytes};
    use crate::kernels::cuda::resident::sparse_decode::{
        SparseDecodeData, SparseDecodeShape, status_refused,
    };
    use crate::kernels::cuda::resident::sparse_score::{SparseScoreData, SparseScoreShape};
    use crate::kernels::cuda::resident::sparse_sketch::{SparseSketchData, SparseSketchShape};
    use crate::kernels::cuda::resident::sparse_topk::{SparseTopkData, SparseTopkShape};
    use crate::kernels::cuda::resident::step_params::{
        OFFSET_KV_LEN, OFFSET_POS, OFFSET_STATUS, StepParams,
    };
    use crate::kernels::cuda::{CudaContext, NativeWeight, QuantTensor, device_present};
    use crate::weights::GgufType;

    struct SplitRng(u64);

    impl SplitRng {
        fn new(seed: u64) -> Self {
            Self(seed)
        }

        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        }

        fn signed(&mut self) -> f32 {
            let unit = (self.next_u64() >> 40) as f32 / ((1u64 << 24) as f32);
            unit * 2.0 - 1.0
        }
    }

    fn le_f32(values: &[f32]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    fn from_le_f32(bytes: &[u8]) -> Vec<f32> {
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect()
    }

    fn from_le_u32(bytes: &[u8]) -> Vec<u32> {
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect()
    }

    fn normalize(v: &mut [f32]) {
        let norm = v
            .iter()
            .map(|&x| f64::from(x) * f64::from(x))
            .sum::<f64>()
            .sqrt();
        if norm > 0.0 {
            let inv = (1.0 / norm) as f32;
            for x in v.iter_mut() {
                *x *= inv;
            }
        }
    }

    fn orthonormal_basis(heads_kv: usize, rank: usize, head_dim: usize) -> Vec<f32> {
        let mut rng = SplitRng::new(0x5eed_ba51_5001);
        let mut basis = vec![0.0_f32; heads_kv * rank * head_dim];
        for h in 0..heads_kv {
            let head_off = h * rank * head_dim;
            for r in 0..rank {
                let mut row: Vec<f64> = (0..head_dim).map(|_| f64::from(rng.signed())).collect();
                for prev in 0..r {
                    let prev_slice =
                        &basis[head_off + prev * head_dim..head_off + (prev + 1) * head_dim];
                    let dot: f64 = row
                        .iter()
                        .zip(prev_slice)
                        .map(|(&a, &b)| a * f64::from(b))
                        .sum();
                    for (a, &b) in row.iter_mut().zip(prev_slice) {
                        *a -= dot * f64::from(b);
                    }
                }
                let norm = row.iter().map(|&a| a * a).sum::<f64>().sqrt();
                let dst = &mut basis[head_off + r * head_dim..head_off + (r + 1) * head_dim];
                for (d, &a) in dst.iter_mut().zip(&row) {
                    *d = (a / norm) as f32;
                }
            }
        }
        basis
    }

    fn topic_vector(
        basis: &[f32],
        kvh: usize,
        rank: usize,
        head_dim: usize,
        r0: usize,
        r1: usize,
    ) -> Vec<f32> {
        let head_off = kvh * rank * head_dim;
        let mut out = vec![0.0_f32; head_dim];
        for d in 0..head_dim {
            out[d] = 0.8 * basis[head_off + r0 * head_dim + d]
                + 0.6 * basis[head_off + r1 * head_dim + d];
        }
        normalize(&mut out);
        out
    }

    fn parity_metrics(dense: &[f32], sparse: &[f32]) -> (f64, f64) {
        let mut dot = 0.0_f64;
        let mut nd = 0.0_f64;
        let mut ns = 0.0_f64;
        let mut err2 = 0.0_f64;
        for (&d, &s) in dense.iter().zip(sparse) {
            assert!(
                d.is_finite() && s.is_finite(),
                "non-finite attention output"
            );
            let (df, sf) = (f64::from(d), f64::from(s));
            dot += df * sf;
            nd += df * df;
            ns += sf * sf;
            err2 += (df - sf) * (df - sf);
        }
        let cos = dot / (nd.sqrt() * ns.sqrt());
        let rel_l2 = err2.sqrt() / nd.sqrt();
        (cos, rel_l2)
    }

    fn dequant_kv8_k_plane(
        codes: &[u8],
        scales_bytes: &[u8],
        heads_kv: usize,
        cells: usize,
        head_dim: usize,
    ) -> Vec<f32> {
        let groups = head_dim / 32;
        let scales: Vec<f32> = scales_bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| half::f16::from_le_bytes(*b).to_f32())
            .collect();
        let mut out = vec![0.0_f32; heads_kv * cells * head_dim];
        for kvh in 0..heads_kv {
            for cell in 0..cells {
                let row_off = (kvh * cells + cell) * head_dim;
                let sc_off = (kvh * cells + cell) * groups;
                for d in 0..head_dim {
                    let c = codes[row_off + d] as i8;
                    let s = scales[sc_off + d / 32];
                    out[row_off + d] = s * f32::from(c);
                }
            }
        }
        out
    }

    fn exact_captured_softmax_mass(
        q: &[f32],
        k_dequant: &[f32],
        indices: &[u32],
        counts: &[u32],
        shape: &SparseDecodeShape,
    ) -> f64 {
        let group = shape.n_head / shape.n_kv_head;
        let mut mass_sum = 0.0_f64;
        for h in 0..shape.n_head {
            let kvh = h / group;
            let q_row = &q[h * shape.head_dim..(h + 1) * shape.head_dim];
            let k_plane = &k_dequant
                [kvh * shape.cells * shape.head_dim..(kvh + 1) * shape.cells * shape.head_dim];
            let mut logits = vec![0.0_f64; shape.cells];
            let mut max_logit = f64::NEG_INFINITY;
            for (t, slot) in logits.iter_mut().enumerate() {
                let k_row = &k_plane[t * shape.head_dim..(t + 1) * shape.head_dim];
                let dot: f64 = q_row
                    .iter()
                    .zip(k_row)
                    .map(|(&qv, &kv)| f64::from(qv) * f64::from(kv))
                    .sum();
                let val = dot * f64::from(shape.scale);
                *slot = val;
                max_logit = max_logit.max(val);
            }
            let denom: f64 = logits.iter().map(|&l| (l - max_logit).exp()).sum();
            let count = counts[kvh] as usize;
            let picked = &indices[kvh * shape.row..kvh * shape.row + count];
            let captured: f64 = picked
                .iter()
                .map(|&idx| (logits[idx as usize] - max_logit).exp() / denom)
                .sum();
            mass_sum += captured;
        }
        mass_sum / shape.n_head as f64
    }

    fn synth_q8_0_weight(
        ctx: &CudaContext,
        name: &'static str,
        rows: usize,
        k: usize,
        seed: u64,
        scale: f32,
    ) -> Result<NativeWeight, EngError> {
        let blocks_per_row = k / 32;
        let row_bytes = blocks_per_row * 34;
        let source_len = rows * row_bytes;
        let mut data = vec![0u8; source_len];
        let mut rng = SplitRng::new(seed);
        let scale_bits = half::f16::from_f32(scale).to_le_bytes();
        for row in 0..rows {
            for blk in 0..blocks_per_row {
                let off = row * row_bytes + blk * 34;
                data[off..off + 2].copy_from_slice(&scale_bits);
                for j in 0..32 {
                    let q = (rng.signed() * 48.0).round().clamp(-64.0, 63.0) as i8;
                    data[off + 2 + j] = q as u8;
                }
            }
        }
        let mut read = |at: usize, dst: &mut [u8]| -> Result<(), EngError> {
            dst.copy_from_slice(&data[at..at + dst.len()]);
            Ok(())
        };
        ctx.upload_native(
            QuantTensor {
                name,
                ty: GgufType::Q80,
                n_rows: rows,
                k,
                source_len,
            },
            1 << 20,
            &mut read,
        )
    }

    #[test]
    fn sketch_recall_mass_and_multi_turn_churn_probe() {
        if !device_present("dormant_recall::sketch_recall_mass_and_multi_turn_churn_probe") {
            return;
        }
        const N: usize = 8_192;
        const HEADS_Q: usize = 16;
        const HEADS_KV: usize = 2;
        const HEAD_DIM: usize = 256;
        const RANK: usize = 16;
        const SINK: usize = 4;
        const RECENT: usize = 64;
        const BLOCK_TOKENS: usize = 128;
        const NUM_BLOCKS: usize = N / BLOCK_TOKENS;
        const NEEDLE_BLOCK: usize = 12;
        const MAX_TOP_K: usize = 2_048;
        const CHUNK_ROWS: usize = 2_048;
        let scale = 1.0_f32 / (HEAD_DIM as f32).sqrt();

        let basis = orthonormal_basis(HEADS_KV, RANK, HEAD_DIM);
        let mut rng = SplitRng::new(0x1357_2468_abcd_ef01);

        // Build 7 earlier topic subspaces (basis 0..12) + recent topic 7 + needle (basis 12..16).
        let mut k_host = vec![0.0_f32; N * HEADS_KV * HEAD_DIM];
        let mut v_host = vec![0.0_f32; N * HEADS_KV * HEAD_DIM];
        let mut needle_dirs = Vec::with_capacity(HEADS_KV);
        let mut recent_topic_dirs = Vec::with_capacity(HEADS_KV);
        for kvh in 0..HEADS_KV {
            needle_dirs.push(topic_vector(&basis, kvh, RANK, HEAD_DIM, 12, 13));
            recent_topic_dirs.push(topic_vector(&basis, kvh, RANK, HEAD_DIM, 10, 11));
        }

        for pos in 0..N {
            let block = pos / BLOCK_TOKENS;
            for kvh in 0..HEADS_KV {
                let (signal, sig_weight, v_tag) = if block == NEEDLE_BLOCK {
                    (&needle_dirs[kvh], 0.94_f32, 1.5_f32)
                } else if block >= 56 {
                    let w = if block >= 60 { 0.94_f32 } else { 0.78_f32 };
                    (&recent_topic_dirs[kvh], w, -1.2_f32)
                } else {
                    let topic = block % 7;
                    let r0 = (topic * 2) % 10;
                    let r1 = (r0 + 1) % 10;
                    let tmp = topic_vector(&basis, kvh, RANK, HEAD_DIM, r0, r1);
                    let row = &mut k_host[(pos * HEADS_KV + kvh) * HEAD_DIM..][..HEAD_DIM];
                    let noise_weight = (1.0 - 0.84_f32 * 0.84_f32).sqrt();
                    let mut noise = vec![0.0_f32; HEAD_DIM];
                    for n in &mut noise {
                        *n = rng.signed();
                    }
                    normalize(&mut noise);
                    for d in 0..HEAD_DIM {
                        row[d] = 0.84 * tmp[d] + noise_weight * noise[d];
                    }
                    normalize(row);
                    let vrow = &mut v_host[(pos * HEADS_KV + kvh) * HEAD_DIM..][..HEAD_DIM];
                    for (d, slot) in vrow.iter_mut().enumerate() {
                        let phase = ((topic + 1) as f32) * 0.15 + (d as f32) * 0.03;
                        *slot = 0.3 * phase.sin() + 0.05 * rng.signed();
                    }
                    continue;
                };

                let noise_weight = (1.0 - sig_weight * sig_weight).sqrt();
                let mut noise = vec![0.0_f32; HEAD_DIM];
                for n in &mut noise {
                    *n = rng.signed();
                }
                normalize(&mut noise);
                let row = &mut k_host[(pos * HEADS_KV + kvh) * HEAD_DIM..][..HEAD_DIM];
                for d in 0..HEAD_DIM {
                    row[d] = sig_weight * signal[d] + noise_weight * noise[d];
                }
                normalize(row);
                let vrow = &mut v_host[(pos * HEADS_KV + kvh) * HEAD_DIM..][..HEAD_DIM];
                for (d, slot) in vrow.iter_mut().enumerate() {
                    let sign = if d % 2 == 0 { 1.0 } else { -1.0 };
                    *slot = v_tag * sign * (0.25 + ((d % 16) as f32) * 0.02) + 0.04 * rng.signed();
                }
            }
        }

        let make_query = |dirs: &[Vec<f32>], q_norm: f32, seed: u64| -> Vec<f32> {
            let mut qrng = SplitRng::new(seed);
            let group = HEADS_Q / HEADS_KV;
            let mut q = vec![0.0_f32; HEADS_Q * HEAD_DIM];
            for h in 0..HEADS_Q {
                let kvh = h / group;
                let dst = &mut q[h * HEAD_DIM..(h + 1) * HEAD_DIM];
                for d in 0..HEAD_DIM {
                    dst[d] = dirs[kvh][d] + 0.04 * qrng.signed();
                }
                normalize(dst);
                for slot in dst.iter_mut() {
                    *slot *= q_norm;
                }
            }
            q
        };

        let needle_q = make_query(&needle_dirs, 192.0, 0xaaaa_0001);
        let topic_q = make_query(&recent_topic_dirs, 192.0, 0xbbbb_0002);

        let ctx = CudaContext::new().expect("cuda context");
        let stream = ctx.stream().expect("cuda stream");

        let code_bytes = HEADS_KV * N * HEAD_DIM;
        let scale_bytes = HEADS_KV * N * (HEAD_DIM / 32) * 2;
        let sketch_bytes = HEADS_KV * N * RANK * 2;
        let score_bytes = HEADS_KV * N * 4;
        let chunk_f32_bytes = CHUNK_ROWS * HEADS_KV * HEAD_DIM * 4;

        let k_codes = ctx.allocate(code_bytes).expect("k_codes");
        let k_scales = ctx.allocate(scale_bytes).expect("k_scales");
        let v_codes = ctx.allocate(code_bytes).expect("v_codes");
        let v_scales = ctx.allocate(scale_bytes).expect("v_scales");
        let sketch = ctx.allocate(sketch_bytes).expect("sketch");
        let scores = ctx.allocate(score_bytes).expect("scores");
        let k_stage = ctx.allocate(chunk_f32_bytes).expect("k_stage");
        let v_stage = ctx.allocate(chunk_f32_bytes).expect("v_stage");
        let basis_buf = ctx.allocate(basis.len() * 4).expect("basis");
        basis_buf.write_at(&stream, 0, &le_f32(&basis)).unwrap();

        for pos0 in (0..N).step_by(CHUNK_ROWS) {
            let elem_off = pos0 * HEADS_KV * HEAD_DIM;
            let elem_len = CHUNK_ROWS * HEADS_KV * HEAD_DIM;
            k_stage
                .write_at(&stream, 0, &le_f32(&k_host[elem_off..elem_off + elem_len]))
                .unwrap();
            v_stage
                .write_at(&stream, 0, &le_f32(&v_host[elem_off..elem_off + elem_len]))
                .unwrap();
            ctx.kv8_chunk(
                &stream,
                Kv8Shape::linear(CHUNK_ROWS, HEADS_KV, HEAD_DIM, N, Kv8CodeScale::StoredHalf),
                Kv8Data {
                    k: k_stage.range(0, chunk_f32_bytes).unwrap(),
                    v: v_stage.range(0, chunk_f32_bytes).unwrap(),
                    k_codes: k_codes.range(0, code_bytes).unwrap(),
                    k_scales: k_scales.range(0, scale_bytes).unwrap(),
                    v_codes: v_codes.range(0, code_bytes).unwrap(),
                    v_scales: v_scales.range(0, scale_bytes).unwrap(),
                },
                pos0,
            )
            .unwrap();
            ctx.sparse_sketch_chunk(
                &stream,
                SparseSketchShape {
                    rows: CHUNK_ROWS,
                    n_kv_head: HEADS_KV,
                    head_dim: HEAD_DIM,
                    rank: RANK,
                    cells: N,
                },
                SparseSketchData {
                    k: k_stage.range(0, chunk_f32_bytes).unwrap(),
                    basis: basis_buf.range(0, basis.len() * 4).unwrap(),
                    sketch: sketch.range(0, sketch_bytes).unwrap(),
                },
                pos0,
            )
            .unwrap();
        }
        stream.synchronize().unwrap();

        let mut k_codes_host = vec![0u8; code_bytes];
        let mut k_scales_host = vec![0u8; scale_bytes];
        k_codes.read_at(&stream, 0, &mut k_codes_host).unwrap();
        k_scales.read_at(&stream, 0, &mut k_scales_host).unwrap();
        let k_dequant = dequant_kv8_k_plane(&k_codes_host, &k_scales_host, HEADS_KV, N, HEAD_DIM);

        let q_bytes = HEADS_Q * HEAD_DIM * 4;
        let q_buf = ctx.allocate(q_bytes).unwrap();
        let out_dense_buf = ctx.allocate(q_bytes).unwrap();
        let out_sparse_buf = ctx.allocate(q_bytes).unwrap();
        let max_row = MAX_TOP_K + SINK + RECENT;
        let indices_buf = ctx.allocate(HEADS_KV * max_row * 4).unwrap();
        let counts_buf = ctx.allocate(HEADS_KV * 4).unwrap();
        let part_bytes =
            attn_q8_part_bytes(1, HEADS_KV, HEAD_DIM, AttnSplit::Q8.max_splits).unwrap();
        let part_buf = ctx.allocate(part_bytes).unwrap();
        let params_buf = ctx
            .allocate(crate::kernels::cuda::resident::step_params::STEP_PARAMS_BYTES)
            .unwrap();
        let step_params = StepParams::new(0, (N - 1) as i32).unwrap();

        for &(label, query) in &[("needle", &needle_q), ("topic", &topic_q)] {
            q_buf.write_at(&stream, 0, &le_f32(query)).unwrap();
            params_buf
                .write_at(&stream, 0, &step_params.to_bytes())
                .unwrap();
            ctx.attn_decode_q8(
                &stream,
                AttnDecodeQ8Call {
                    shape: AttnQ8Shape {
                        m: 1,
                        n_head: HEADS_Q,
                        n_kv_head: HEADS_KV,
                        head_dim: HEAD_DIM,
                        cells: N,
                        ld: 0,
                    },
                    span: AttnSpan::FULL,
                    split: AttnSplit::Q8,
                    scale,
                    q: q_buf.range(0, q_bytes).unwrap(),
                    proj: None,
                    k_codes: k_codes.range(0, code_bytes).unwrap(),
                    k_scales: k_scales.range(0, scale_bytes).unwrap(),
                    v_codes: v_codes.range(0, code_bytes).unwrap(),
                    v_scales: v_scales.range(0, scale_bytes).unwrap(),
                    kv_len: params_buf.range(OFFSET_KV_LEN, 4).unwrap(),
                    part: part_buf.range(0, part_bytes).unwrap(),
                    out: out_dense_buf.range(0, q_bytes).unwrap(),
                },
            )
            .unwrap();
            stream.synchronize().unwrap();
            let mut dense_bytes = vec![0u8; q_bytes];
            out_dense_buf.read_at(&stream, 0, &mut dense_bytes).unwrap();
            let out_dense = from_le_f32(&dense_bytes);

            for &top_k in &[128usize, 256, 512, 1024, 2048] {
                params_buf
                    .write_at(&stream, 0, &step_params.to_bytes())
                    .unwrap();
                scores.zero_at(&stream, 0, score_bytes).unwrap();
                ctx.sparse_score(
                    &stream,
                    SparseScoreShape {
                        n_q_head: HEADS_Q,
                        n_kv_head: HEADS_KV,
                        head_dim: HEAD_DIM,
                        rank: RANK,
                        cells: N,
                        sink: SINK,
                        recent: RECENT,
                        scale,
                    },
                    SparseScoreData {
                        q: q_buf.range(0, q_bytes).unwrap(),
                        basis: basis_buf.range(0, basis.len() * 4).unwrap(),
                        sketch: sketch.range(0, sketch_bytes).unwrap(),
                        scores: scores.range(0, score_bytes).unwrap(),
                    },
                    params_buf.range(OFFSET_POS, 4).unwrap(),
                    params_buf.range(OFFSET_STATUS, 4).unwrap(),
                )
                .unwrap();

                let row = top_k + SINK + RECENT;
                let topk_shape = SparseTopkShape {
                    n_kv_head: HEADS_KV,
                    cells: N,
                    top_k,
                    sink: SINK,
                    recent: RECENT,
                };
                ctx.sparse_topk(
                    &stream,
                    topk_shape,
                    SparseTopkData {
                        scores: scores.range(0, score_bytes).unwrap(),
                        indices: indices_buf.range(0, topk_shape.index_bytes()).unwrap(),
                        counts: counts_buf.range(0, topk_shape.count_bytes()).unwrap(),
                    },
                    params_buf.range(OFFSET_POS, 4).unwrap(),
                    params_buf.range(OFFSET_STATUS, 4).unwrap(),
                )
                .unwrap();

                let decode_shape = SparseDecodeShape {
                    n_kv_head: HEADS_KV,
                    n_head: HEADS_Q,
                    head_dim: HEAD_DIM,
                    cells: N,
                    row,
                    scale,
                };
                ctx.sparse_decode(
                    &stream,
                    decode_shape,
                    SparseDecodeData {
                        q: q_buf.range(0, q_bytes).unwrap(),
                        k_codes: k_codes.range(0, code_bytes).unwrap(),
                        k_scales: k_scales.range(0, scale_bytes).unwrap(),
                        v_codes: v_codes.range(0, code_bytes).unwrap(),
                        v_scales: v_scales.range(0, scale_bytes).unwrap(),
                        indices: indices_buf.range(0, topk_shape.index_bytes()).unwrap(),
                        counts: counts_buf.range(0, topk_shape.count_bytes()).unwrap(),
                        out: out_sparse_buf.range(0, q_bytes).unwrap(),
                        proj: None,
                        status: params_buf.range(OFFSET_STATUS, 4).unwrap(),
                    },
                )
                .unwrap();
                stream.synchronize().unwrap();

                let mut status_bytes = [0u8; 4];
                params_buf
                    .read_at(&stream, OFFSET_STATUS, &mut status_bytes)
                    .unwrap();
                let status_word = u32::from_le_bytes(status_bytes);
                assert!(
                    !status_refused(status_word),
                    "status refused: {status_word}"
                );

                let mut idx_bytes = vec![0u8; topk_shape.index_bytes()];
                let mut cnt_bytes = vec![0u8; topk_shape.count_bytes()];
                let mut sparse_bytes = vec![0u8; q_bytes];
                indices_buf.read_at(&stream, 0, &mut idx_bytes).unwrap();
                counts_buf.read_at(&stream, 0, &mut cnt_bytes).unwrap();
                out_sparse_buf
                    .read_at(&stream, 0, &mut sparse_bytes)
                    .unwrap();

                let indices = from_le_u32(&idx_bytes);
                let counts = from_le_u32(&cnt_bytes);
                let out_sparse = from_le_f32(&sparse_bytes);

                let captured_mass_pct = exact_captured_softmax_mass(
                    query,
                    &k_dequant,
                    &indices,
                    &counts,
                    &decode_shape,
                ) * 100.0;
                let (cos, rel_l2) = parity_metrics(&out_dense, &out_sparse);
                let needle_hits = (0..HEADS_KV)
                    .map(|kvh| {
                        let cnt = counts[kvh] as usize;
                        indices[kvh * row..kvh * row + cnt]
                            .iter()
                            .filter(|&&pos| (pos as usize) / BLOCK_TOKENS == NEEDLE_BLOCK)
                            .count()
                    })
                    .sum::<usize>();

                println!(
                    "SKETCH_SWEEP query={label} top_k={top_k} mass_pct={captured_mass_pct:.3} cos={cos:.6} rel_l2={rel_l2:.6} needle_hits={needle_hits}"
                );
                if label == "needle" {
                    assert!(
                        needle_hits > 0,
                        "needle block 12 must be recalled at top_k={top_k}"
                    );
                }
                if top_k >= 512 {
                    assert!(
                        cos > 0.99,
                        "expected cos > 0.99 for query={label} top_k={top_k}, got {cos}"
                    );
                }
            }
        }

        // 32-step multi-turn query trajectory: 24 topic steps -> 4 needle steps -> 4 topic steps.
        let mut tracker = DormantBlockTracker::new(DormantBlockConfig {
            block_tokens: BLOCK_TOKENS,
            sink_blocks: 1,
            recent_blocks: 1,
            low_watermark_blocks: 12,
            high_watermark_blocks: 16,
            ema_decay: 0.75,
            dormant_mass_stall_threshold: 0.10,
        })
        .unwrap();
        let traj_top_k = 512usize;
        let traj_row = traj_top_k + SINK + RECENT;
        let topk_shape = SparseTopkShape {
            n_kv_head: HEADS_KV,
            cells: N,
            top_k: traj_top_k,
            sink: SINK,
            recent: RECENT,
        };
        let chunk_id_of = |block: usize| -> [u8; 32] {
            let mut id = [0u8; 32];
            id[..8].copy_from_slice(&(block as u64).to_le_bytes());
            id
        };

        let mut total_promotions = 0usize;
        let mut zero_fault_steps = 0usize;
        for step in 0..32usize {
            let is_needle_step = (24..28).contains(&step);
            let q_step = if is_needle_step {
                make_query(&needle_dirs, 192.0, 0xfeed_0000 + step as u64)
            } else {
                make_query(&recent_topic_dirs, 192.0, 0xcafe_0000 + step as u64)
            };
            q_buf.write_at(&stream, 0, &le_f32(&q_step)).unwrap();
            params_buf
                .write_at(&stream, 0, &step_params.to_bytes())
                .unwrap();
            scores.zero_at(&stream, 0, score_bytes).unwrap();
            ctx.sparse_score(
                &stream,
                SparseScoreShape {
                    n_q_head: HEADS_Q,
                    n_kv_head: HEADS_KV,
                    head_dim: HEAD_DIM,
                    rank: RANK,
                    cells: N,
                    sink: SINK,
                    recent: RECENT,
                    scale,
                },
                SparseScoreData {
                    q: q_buf.range(0, q_bytes).unwrap(),
                    basis: basis_buf.range(0, basis.len() * 4).unwrap(),
                    sketch: sketch.range(0, sketch_bytes).unwrap(),
                    scores: scores.range(0, score_bytes).unwrap(),
                },
                params_buf.range(OFFSET_POS, 4).unwrap(),
                params_buf.range(OFFSET_STATUS, 4).unwrap(),
            )
            .unwrap();
            ctx.sparse_topk(
                &stream,
                topk_shape,
                SparseTopkData {
                    scores: scores.range(0, score_bytes).unwrap(),
                    indices: indices_buf.range(0, topk_shape.index_bytes()).unwrap(),
                    counts: counts_buf.range(0, topk_shape.count_bytes()).unwrap(),
                },
                params_buf.range(OFFSET_POS, 4).unwrap(),
                params_buf.range(OFFSET_STATUS, 4).unwrap(),
            )
            .unwrap();
            stream.synchronize().unwrap();

            let mut score_bytes_host = vec![0u8; score_bytes];
            let mut idx_bytes = vec![0u8; topk_shape.index_bytes()];
            let mut cnt_bytes = vec![0u8; topk_shape.count_bytes()];
            scores.read_at(&stream, 0, &mut score_bytes_host).unwrap();
            indices_buf.read_at(&stream, 0, &mut idx_bytes).unwrap();
            counts_buf.read_at(&stream, 0, &mut cnt_bytes).unwrap();
            let scores_f32 = from_le_f32(&score_bytes_host);
            let indices = from_le_u32(&idx_bytes);
            let counts = from_le_u32(&cnt_bytes);

            let mut block_masses = vec![0.0_f32; NUM_BLOCKS];
            for kvh in 0..HEADS_KV {
                for (pos, slot) in scores_f32[kvh * N..(kvh + 1) * N]
                    .iter()
                    .enumerate()
                    .take(N - RECENT)
                    .skip(SINK)
                {
                    block_masses[pos / BLOCK_TOKENS] += *slot;
                }
            }
            let mut top_block_set = BTreeSet::new();
            for kvh in 0..HEADS_KV {
                let cnt = counts[kvh] as usize;
                for &pos in &indices[kvh * traj_row..kvh * traj_row + cnt] {
                    top_block_set.insert((pos as usize) / BLOCK_TOKENS);
                }
            }
            let top_blocks: Vec<usize> = top_block_set.into_iter().collect();

            let plan = tracker
                .observe_and_plan(N, &block_masses, &top_blocks, chunk_id_of)
                .unwrap();
            total_promotions += plan.promotions.len();
            if plan.promotions.is_empty() {
                zero_fault_steps += 1;
            }
            if step == 23 {
                assert_eq!(
                    tracker.residency(NEEDLE_BLOCK),
                    Some(BlockResidency::CappedStub {
                        chunk_id: chunk_id_of(NEEDLE_BLOCK)
                    }),
                    "needle block 12 must be capped during the 24-step lull"
                );
            }
            if step == 24 {
                assert!(
                    plan.promotions.iter().any(|&(b, _)| b == NEEDLE_BLOCK),
                    "needle block 12 must be promoted on step 24"
                );
                assert!(plan.stall_for_recall);
                assert_eq!(tracker.residency(NEEDLE_BLOCK), Some(BlockResidency::Hot));
            }
        }

        let promotions_per_step = total_promotions as f64 / 32.0;
        let zero_fault_pct = (zero_fault_steps as f64 / 32.0) * 100.0;
        println!(
            "CHURN_PROBE steps=32 total_promotions={total_promotions} promotions_per_step={promotions_per_step:.5} zero_fault_steps={zero_fault_steps} zero_fault_pct={zero_fault_pct:.2}"
        );
    }

    #[test]
    fn pinned_h2d_recall_latency_and_overlap_probe() {
        if !device_present("dormant_recall::pinned_h2d_recall_latency_and_overlap_probe") {
            return;
        }
        const MAX_PAYLOAD: usize = 4_194_304;
        const DIM: usize = 4_096;
        const WARMUP: usize = 10;
        const ITERS: usize = 50;
        const MATVEC_CALLS: usize = 4;

        let ctx = CudaContext::new().expect("cuda context");
        let compute_stream = ctx.stream().expect("compute stream");
        let copy_stream = ctx.stream().expect("copy stream");
        let event = ctx.event().expect("handoff event");

        let pattern: Vec<u8> = (0..MAX_PAYLOAD)
            .map(|i| ((i.wrapping_mul(131) ^ (i >> 7)) & 0xff) as u8)
            .collect();
        let mut pinned = ctx.pinned_buf(MAX_PAYLOAD).expect("pinned buf");
        pinned.write(0, &pattern).unwrap();
        let dst = ctx.allocate(MAX_PAYLOAD).expect("device dst");

        let weight = synth_q8_0_weight(&ctx, "overlap_probe_w", DIM, DIM, 0x9988_7766, 0.01)
            .expect("q8_0 weight");
        let mut rng = SplitRng::new(0x4433_2211);
        let x_host: Vec<f32> = (0..DIM).map(|_| rng.signed()).collect();
        let x_f32 = ctx.allocate(DIM * 4).unwrap();
        x_f32
            .write_at(&compute_stream, 0, &le_f32(&x_host))
            .unwrap();
        let q8_bytes = q8_1_bytes(DIM, 1).unwrap();
        let x_q8 = ctx.allocate(q8_bytes).unwrap();
        let y_buf = ctx.allocate(DIM * 4).unwrap();
        ctx.quantize_q8_1(
            &compute_stream,
            QuantizeCall {
                x: x_f32.range(0, DIM * 4).unwrap(),
                y: x_q8.range(0, q8_bytes).unwrap(),
                k: DIM,
                ncols: 1,
            },
        )
        .unwrap();
        compute_stream.synchronize().unwrap();

        let run_compute = || -> Result<(), EngError> {
            for _ in 0..MATVEC_CALLS {
                ctx.matvec_native(
                    &compute_stream,
                    &weight,
                    x_q8.range(0, q8_bytes)?,
                    y_buf.range(0, DIM * 4)?,
                    1,
                )?;
            }
            Ok(())
        };

        for &size in &[139_264usize, 1_392_640, 4_194_304] {
            for _ in 0..WARMUP {
                ctx.copy_from_pinned(&copy_stream, &mut pinned, 0, dst.range(0, size).unwrap())
                    .unwrap();
                copy_stream.record(&event).unwrap();
                compute_stream.wait(&event).unwrap();
                compute_stream.synchronize().unwrap();
                pinned.wait(&event).unwrap();
            }
            let t_h2d = Instant::now();
            for _ in 0..ITERS {
                ctx.copy_from_pinned(&copy_stream, &mut pinned, 0, dst.range(0, size).unwrap())
                    .unwrap();
                copy_stream.record(&event).unwrap();
                compute_stream.wait(&event).unwrap();
                compute_stream.synchronize().unwrap();
                pinned.wait(&event).unwrap();
            }
            let standalone_us = t_h2d.elapsed().as_secs_f64() * 1e6 / ITERS as f64;
            let gb_s = (size as f64) / (standalone_us * 1e3);

            for _ in 0..WARMUP {
                run_compute().unwrap();
                compute_stream.synchronize().unwrap();
            }
            let t_comp = Instant::now();
            for _ in 0..ITERS {
                run_compute().unwrap();
                compute_stream.synchronize().unwrap();
            }
            let compute_us = t_comp.elapsed().as_secs_f64() * 1e6 / ITERS as f64;

            for _ in 0..WARMUP {
                run_compute().unwrap();
                ctx.copy_from_pinned(&copy_stream, &mut pinned, 0, dst.range(0, size).unwrap())
                    .unwrap();
                copy_stream.record(&event).unwrap();
                compute_stream.wait(&event).unwrap();
                compute_stream.synchronize().unwrap();
                pinned.wait(&event).unwrap();
            }
            dst.zero_at(&compute_stream, 0, size).unwrap();
            compute_stream.synchronize().unwrap();
            let t_ovl = Instant::now();
            for _ in 0..ITERS {
                run_compute().unwrap();
                ctx.copy_from_pinned(&copy_stream, &mut pinned, 0, dst.range(0, size).unwrap())
                    .unwrap();
                copy_stream.record(&event).unwrap();
                compute_stream.wait(&event).unwrap();
                compute_stream.synchronize().unwrap();
                pinned.wait(&event).unwrap();
            }
            let overlapped_us = t_ovl.elapsed().as_secs_f64() * 1e6 / ITERS as f64;

            let mut got = vec![0u8; size];
            dst.read_at(&compute_stream, 0, &mut got).unwrap();
            assert_eq!(
                got,
                pattern[..size],
                "transferred device bytes must match PinnedBuf bit-for-bit for size={size}"
            );

            let unhidden_us = (overlapped_us - compute_us).max(0.0);
            let hidden_pct = if standalone_us > 0.0 {
                ((standalone_us - unhidden_us) / standalone_us).clamp(0.0, 1.0) * 100.0
            } else {
                0.0
            };
            println!(
                "H2D_OVERLAP_PROBE bytes={size} standalone_us={standalone_us:.2} gb_s={gb_s:.2} compute_us={compute_us:.2} overlapped_us={overlapped_us:.2} unhidden_us={unhidden_us:.2} hidden_pct={hidden_pct:.2}"
            );
        }
    }
}
