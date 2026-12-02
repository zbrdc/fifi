//! Shared multi-session [`PartHost`] and [`ExecutorOps`] adapter over any [`PooledDeviceStep`].
//!
//! Pairs [`DeviceStepper`] with [`PrefixStore`], optional [`HostStoreDisk`] (`step-state-v2`),
//! and incremental copy-stream H2D restoration so any resident CUDA family on `family::step`
//! plugs into [`PooledSessions`] without introducing a family-specific scheduler or `ExecutorOps`
//! implementation.

use std::{
    path::Path,
    sync::{Arc, atomic::AtomicBool},
};

use super::{
    layout::PositionEncoding,
    snapshot::{SnapshotShape, StateSnapshot},
    state::AsyncSnapshotImport,
    state_disk::{StateFamily, open_gguf_host_store_disk},
    stepper::{DeviceStep, DeviceStepper},
};
use crate::{
    EngError,
    family::{
        decode_step::run_report::prefix_lookup,
        executor::{AsyncDiskPromoteStart, ExecutorOps, GenerationState},
        kv_disk::{
            AsyncDiskOwner, DiskOwner, DiskParts, HostStoreDisk, KvCacheSettings, PUMP_EMIT_BYTES,
        },
        pooled_sessions::{PartHost, PooledSession, PooledSessions},
        sampler::Sampler,
        session::{
            DecodeSession, Kept, Limits, PrefixStore, SaveKind, StoreLimits, TokenStepper,
            check_prompt, shadow_block_lcp_enabled,
        },
        session_park::{AnchorKind, SessionParkStore, SessionParkTelemetry, merge_park_catalog},
    },
    sched::{
        job::{DormantReport, PrefixReport, PrefixTier},
        slo::PrefixCatalogEntry,
    },
    tokenizer::{DecodeBatch, TokenizerIdentity},
    weights::GgufHeader,
};

/// Default prefix-store limits for pooled step hosts: one pinned root plus three LRU entries
/// (four slots total, matching `HostStoreDisk` spill accounting).
pub(crate) const POOLED_PREFIX_LIMITS: StoreLimits = StoreLimits {
    roots: 1,
    entries: 3,
};

/// Device-side contract a resident [`DeviceStep`] implements to host multiple pooled sessions
/// through [`PooledStepHost`] and [`PooledSessions`].
pub(crate) trait PooledDeviceStep: DeviceStep + 'static {
    /// One sequence's carried device state (KV/MLA planes, recurrent/conv state, step params,
    /// captured single-row graphs, and cursor fields).
    type Part;
    /// Numerical path identity bound to every host prefix snapshot captured from this device.
    type PrefixPath: Eq + Clone + Send + Sync + 'static;
    /// Short family label printed in pooled-session log lines.
    const LABEL: &'static str;

    /// Returns the numerical path identity for prefix-store lookup and disk namespace binding.
    fn prefix_path(&self) -> Self::PrefixPath;
    /// Whether this loaded device can host more than one session.
    fn check_sessions(&self) -> Result<(), EngError> {
        Ok(())
    }
    /// Session count funded by the startup planner beside other allocations (`None` leaves it to
    /// the caller).
    fn funded_sessions(&self) -> Option<usize> {
        None
    }
    /// Allocated cells of the part currently resident in the device.
    fn context_cells(&self) -> usize;
    /// Maximum cells a single session may grow to (also the total `CellPool` budget).
    fn ceiling_cells(&self) -> usize;
    /// Upper bound on single-session ceiling when elastic MoE eviction grows the KV pool.
    fn trained_ceiling_cells(&self) -> usize {
        self.ceiling_cells()
    }
    /// Drops any recorded single-token CUDA graphs owned by an inactive `part`.
    fn invalidate_part_graphs(_part: &mut Self::Part) {}
    /// Potential additional `(kv_cells, vram_bytes)` reclaimable by physical MoE eviction.
    fn moe_evict_reclaimable(&self) -> (usize, u64) {
        (0, 0)
    }
    /// True when at least one routed MoE expert is currently physically evicted from VRAM.
    fn has_evicted_experts(&self) -> bool {
        false
    }
    /// Physical VRAM currently occupied by cold-staging banks (`0` when all layers are full).
    fn moe_evict_staging_bytes(&self) -> u64 {
        0
    }
    /// Pure pre-check returning `true` when demand-driven expert eviction has a non-empty plan.
    fn would_reclaim_for_demand(&self, _deficit_bytes: u64, _prefill_active: bool) -> bool {
        false
    }
    /// Pure pre-check returning `true` when slack restoration has a non-empty plan.
    fn would_restore_on_slack(&self, _slack_bytes: u64, _prefill_active: bool) -> bool {
        false
    }
    /// Runs cost-bounded physical expert eviction and returns
    /// `((unlocked_kv_cells, net_bytes), partial_err)`.
    fn reclaim_experts_for_demand(
        &mut self,
        _deficit_bytes: u64,
        _pool_free_cells: usize,
        _prefill_active: bool,
    ) -> Result<((usize, u64), Option<EngError>), EngError> {
        Ok(((0, 0), None))
    }
    /// Runs hysteresis-guarded expert restoration on idle slack and returns
    /// `((shrink_cells, restored_bytes), partial_err)`.
    fn restore_experts_on_slack(
        &mut self,
        _slack_bytes: u64,
        _prefill_active: bool,
    ) -> Result<((usize, u64), Option<EngError>), EngError> {
        Ok(((0, 0), None))
    }
    /// Embedding vocabulary size for prompt token bounds checks.
    fn vocab_rows(&self) -> usize;
    /// Allocates a freshly zeroed sequence part holding `cells` positions.
    fn new_part(&mut self, cells: usize) -> Result<Self::Part, EngError>;
    /// Exchanges the currently active sequence part with `part` (host handle swap only).
    fn swap_part(&mut self, part: &mut Self::Part);
    /// Reallocates an inactive `part` to `cells` positions, preserving all `fed` positions and
    /// destroying any recorded graphs before freeing old buffers.
    fn grow_part(&mut self, part: &mut Self::Part, cells: usize) -> Result<(), EngError>;
    /// Allocated cells of `part`.
    fn part_cells(part: &Self::Part) -> usize;
    /// Consumed positions of `part`.
    fn part_fed(part: &Self::Part) -> usize;
    /// Mutable references to `part`'s `(fed, failed)` cursor for [`DeviceStepper::swap_part_cursor`].
    fn part_cursor_mut(part: &mut Self::Part) -> (&mut usize, &mut bool);
    /// Exact device bytes required for a part holding `cells` positions.
    fn part_bytes_at(&self, cells: usize) -> u64;
    /// Free device VRAM bytes now, when queryable.
    fn free_device_bytes(&self) -> Option<u64>;
    /// Synchronizes the compute stream before dropping an inactive part's device buffers.
    fn sync_for_reclaim(&mut self) -> Result<(), EngError>;
    /// Canonical snapshot layout shape of this device's state.
    fn snapshot_shape(&self) -> SnapshotShape;
    /// Exact host snapshot byte size at `fed` positions.
    fn snapshot_bytes(&self, fed: usize) -> Result<usize, EngError>;

    /// Prepares copy-stream staging for an incremental H2D restore into an inactive part.
    /// Returning `Ok(false)` falls back cleanly to synchronous [`DeviceStep::import_snapshot`].
    fn ensure_async_h2d_ready(&self) -> Result<bool, EngError> {
        Ok(false)
    }
    /// Starts an incremental copy-stream H2D restore directly into an inactive `part`.
    fn begin_part_h2d_restore(
        &self,
        _part: &Self::Part,
        _snap: &StateSnapshot,
    ) -> Result<AsyncSnapshotImport, EngError> {
        Err(EngError::BadRequest(
            "async copy-stream H2D restore is not supported by this device".into(),
        ))
    }
    /// Advances an active copy-stream H2D restore on `part` by at most `max_chunks` chunks.
    fn step_part_h2d_restore(
        &self,
        _part: &mut Self::Part,
        _imp: &mut AsyncSnapshotImport,
        _max_chunks: usize,
        _blocking: bool,
    ) -> Result<bool, EngError> {
        Ok(true)
    }
    /// Cancels an active copy-stream H2D restore on `part` and resets its state.
    fn abort_part_h2d_restore(&self, _part: &mut Self::Part, _imp: &mut AsyncSnapshotImport) {}
    /// Whether this step can execute several inactive parts together in one batched trunk pass.
    fn batched(&self) -> bool {
        false
    }
    /// Steps two or more inactive parts together and draws each sequence's next token from its own
    /// sampler.
    fn step_parts_drawn(
        &mut self,
        _parts: &mut [&mut Self::Part],
        _tokens: &[u32],
        _samplers: &[&Sampler],
        _sampler_vocab: usize,
    ) -> Result<Vec<u32>, EngError> {
        Err(EngError::Backend {
            operation: "pooled sessions",
            message: "this host has no batched step".to_owned(),
        })
    }
}

/// Shared [`PartHost`] + [`ExecutorOps`] + [`DiskOwner`] adapter over any [`PooledDeviceStep`].
pub(crate) struct PooledStepHost<D: PooledDeviceStep> {
    stepper: DeviceStepper<D>,
    eos: Arc<[u32]>,
    sampler_vocab: usize,
    prefill_piece: usize,
    prefix: PrefixStore<StateSnapshot, D::PrefixPath>,
    prefix_lookup: PrefixReport,
    shape: SnapshotShape,
    disk: Option<HostStoreDisk>,
    park: Option<SessionParkStore>,
    prefix_tier: PrefixTier,
    active_h2d: Option<AsyncSnapshotImport>,
}

impl<D: PooledDeviceStep> PooledStepHost<D> {
    fn has_prefix(&self) -> bool {
        let l = self.prefix.limits();
        l.entries > 0 || l.roots > 0
    }

    fn require_healthy(&self, operation: &'static str, detail: &str) -> Result<(), EngError> {
        if self.stepper.is_failed() {
            return Err(EngError::Backend {
                operation,
                message: detail.into(),
            });
        }
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn device_ref(&self) -> &D {
        self.stepper.device()
    }

    #[cfg(test)]
    pub(crate) fn clear_park_anchors_for_test(&mut self) {
        if let Some(park) = self.park.as_mut() {
            park.clear_all_anchors_for_test();
        }
    }

    #[cfg(test)]
    pub(crate) fn corrupt_park_nvme_block_for_test(
        &mut self,
        key: &[u32],
        min_block_idx: usize,
    ) -> bool {
        self.park
            .as_mut()
            .is_some_and(|p| p.corrupt_nvme_block_of_anchor_for_test(key, min_block_idx))
    }
}

impl<D: PooledDeviceStep> DiskOwner for PooledStepHost<D> {
    type Snapshot = StateSnapshot;
    type Path = D::PrefixPath;
    type Family<'a>
        = StateFamily<'a, D::PrefixPath>
    where
        Self: 'a;
    type Restore = ();

    fn disk_ref(&self) -> Option<&HostStoreDisk> {
        self.disk.as_ref()
    }

    fn disk_mut(&mut self) -> Option<&mut HostStoreDisk> {
        self.disk.as_mut()
    }

    fn disk_parts(
        &mut self,
        _restore: Option<()>,
    ) -> Option<DiskParts<'_, StateFamily<'_, D::PrefixPath>>> {
        let longest = self.stepper.device().ceiling_cells();
        let disk = self.disk.as_mut()?;
        Some(DiskParts {
            disk,
            family: StateFamily::new(&self.shape, longest),
            store: &mut self.prefix,
        })
    }

    fn restore_path(&self) -> D::PrefixPath {
        self.stepper.device().prefix_path()
    }
}

impl<D: PooledDeviceStep> TokenStepper for PooledStepHost<D> {
    const OPERATION: &'static str = D::OPERATION;

    fn feed(&mut self, token: u32) -> Result<(), EngError> {
        self.stepper.feed(token)
    }

    fn feed_rows(&mut self, tokens: &[u32]) -> Result<(), EngError> {
        self.stepper.feed_rows(tokens)
    }

    fn logits(&mut self, token: u32) -> Result<Vec<f32>, EngError> {
        self.stepper.logits(token)
    }

    fn next_token(
        &mut self,
        token: u32,
        sampler: &mut Sampler,
        sampler_vocab: usize,
    ) -> Result<u32, EngError> {
        self.stepper.next_token(token, sampler, sampler_vocab)
    }

    fn fed(&self) -> usize {
        self.stepper.fed()
    }

    fn reset(&mut self) -> Result<(), EngError> {
        self.stepper.reset()
    }

    fn keep(&mut self) -> Result<Kept, EngError> {
        self.stepper.keep()
    }

    fn put_back(&mut self, kept: &Kept) -> Result<(), EngError> {
        self.stepper.put_back(kept)
    }

    fn kept_bytes(&self) -> Option<u64> {
        self.stepper.kept_bytes()
    }

    fn kept_generation(&self) -> u64 {
        self.stepper.kept_generation()
    }
}

impl<D: PooledDeviceStep> ExecutorOps for PooledStepHost<D> {
    type Session = DecodeSession;

    fn check_prompt(&self, prompt_tokens: usize) -> Result<(), EngError> {
        check_prompt(prompt_tokens, self.stepper.device().ceiling_cells())
    }

    fn history<'s>(&self, st: &'s DecodeSession) -> &'s [u32] {
        st.history()
    }

    fn reset(&mut self, st: &mut DecodeSession) -> Result<(), EngError> {
        st.reset(self)
    }

    fn prefill(&mut self, st: &mut DecodeSession, toks: &[u32]) -> Result<(), EngError> {
        let context = self.stepper.device().context_cells();
        st.prefill(self, toks, context)
    }

    fn prefill_piece(&self) -> Option<usize> {
        Some(self.prefill_piece)
    }

    fn decode(
        &mut self,
        st: &mut DecodeSession,
        generation: &mut GenerationState,
    ) -> Result<DecodeBatch, EngError> {
        let eos = Arc::clone(&self.eos);
        let limits = Limits {
            eos: &eos,
            sampler_vocab: self.sampler_vocab,
            context_limit: self.stepper.device().context_cells(),
        };
        st.decode(self, generation, &limits)
    }

    fn boundary(&mut self, _st: &mut DecodeSession) {}

    fn prefix_limits(&self) -> StoreLimits {
        self.prefix.limits()
    }

    fn prefix_report(&self) -> Option<PrefixReport> {
        self.has_prefix().then(|| PrefixReport {
            entries: u32::try_from(self.prefix.entries_len() + self.prefix.roots_len())
                .unwrap_or(u32::MAX),
            bytes: self
                .prefix
                .snapshots()
                .map(StateSnapshot::payload_bytes)
                .sum(),
            tier: self.prefix_tier,
            ..self.prefix_lookup
        })
    }

    fn prefix_catalog(&self) -> Vec<PrefixCatalogEntry> {
        let mut entries = if self.has_prefix() {
            let path = self.stepper.device().prefix_path();
            let mut out = self
                .prefix
                .catalog_for_path_with_bytes(&path, |snap| (None, snap.payload_bytes()));
            if let Some(disk) = &self.disk {
                let max_positions = self.stepper.device().ceiling_cells();
                for (key, bytes) in disk.verified_catalog_entries(max_positions) {
                    if out.iter().any(|ram| ram.key.as_ref() == key.as_ref()) {
                        continue;
                    }
                    let nvme_ms = disk.estimate_read_ms(bytes);
                    out.push(PrefixCatalogEntry {
                        key,
                        pinned: false,
                        restore_ms_hint: Some(nvme_ms),
                        restore_bytes: bytes,
                    });
                }
            }
            out
        } else {
            Vec::new()
        };
        merge_park_catalog(&mut entries, self.park.as_ref());
        entries
    }

    fn has_disk_tier(&self) -> bool {
        self.disk.is_some()
    }

    fn save_prefix(
        &mut self,
        st: &DecodeSession,
        key: &[u32],
        kind: SaveKind,
    ) -> Result<bool, EngError> {
        if !self.has_prefix() {
            return Ok(false);
        }
        self.require_healthy(
            D::OPERATION,
            "cannot save prefix from a failed pooled session",
        )?;
        let fed = self.stepper.fed();
        let path = self.stepper.device().prefix_path();
        let bytes = self.stepper.device().snapshot_bytes(fed)?;
        let mut slot = std::mem::take(&mut self.prefix);
        let held_bytes: u64 = slot.snapshots().map(StateSnapshot::payload_bytes).sum();
        let (live_budget, live_spare) =
            crate::family::host_store::live_snapshot_budget("a kept step state", held_bytes);
        let budget = crate::family::session::SnapshotBudget {
            limit: live_budget,
            incoming: bytes as u64,
            size: &StateSnapshot::payload_bytes,
        };
        let mut logged_refusal = false;
        let saved = st.save_prefix_budgeted(&mut slot, key, path, fed, kind, budget, || {
            if let Err(err) = crate::family::step::keep::admit(bytes) {
                logged_refusal = true;
                eprintln!(
                    "{}: prefix save skipped ({fed} positions, {bytes} B): {}",
                    D::LABEL,
                    err.describe()
                );
                return Err(err);
            }
            self.stepper.device().export_snapshot(fed)?.ok_or_else(|| {
                EngError::BadRequest(format!(
                    "{}: device returned no snapshot for prefix save",
                    D::OPERATION
                ))
            })
        });
        if matches!(saved, Ok(false))
            && !logged_refusal
            && let Some(spare) = live_spare
        {
            let why = if (bytes as u64) > live_budget {
                ""
            } else {
                "; the entries it may retire cannot make room"
            };
            eprintln!(
                "{}: prefix save skipped ({fed} positions, {bytes} B): live budget {live_budget} B ({held_bytes} B held + {spare} B spare){why}",
                D::LABEL
            );
        }
        self.prefix = slot;
        if matches!(saved, Ok(true)) {
            self.spill_after_save();
        }
        saved
    }

    fn restore_prefix(
        &mut self,
        st: &mut DecodeSession,
        prompt: &[u32],
    ) -> Result<usize, EngError> {
        if !self.has_prefix() {
            return Ok(0);
        }
        self.prefix.set_shadow_enabled(shadow_block_lcp_enabled());
        self.promote_from_disk((), prompt);
        let path = self.stepper.device().prefix_path();
        let mut slot = std::mem::take(&mut self.prefix);
        let covered = st.restore_prefix(&mut slot, prompt, path, |saved| {
            let fed = saved.fed();
            self.stepper
                .device_mut()
                .import_snapshot_with_tokens(saved, prompt.get(..fed))?;
            self.stepper.set_restored_pos(fed);
            Ok(())
        });
        self.prefix = slot;
        let covered = covered?;
        self.prefix_lookup = prefix_lookup(&self.prefix, prompt, covered);
        if self.disk.is_some() {
            self.prefix_tier = self.restore_tier_of(covered, None);
        }
        Ok(covered)
    }

    fn background_pending(&self) -> bool {
        DiskOwner::disk_pending(self)
    }

    fn background_step(&mut self) {
        self.pump_disk(PUMP_EMIT_BYTES);
    }

    fn background_drain(&mut self) {
        if let Some(disk) = self.disk.as_mut() {
            disk.cancel_async_promote();
        }
        self.drain_disk();
    }

    fn start_async_disk_promote(
        &mut self,
        prompt: &[u32],
        _tip: Option<usize>,
        cancel: Arc<AtomicBool>,
    ) -> AsyncDiskPromoteStart {
        if !self.has_prefix() {
            return AsyncDiskPromoteStart::NotNeeded;
        }
        self.start_async_disk_promote_owner((), prompt, cancel)
    }

    fn poll_async_disk_promotes(&mut self) -> Vec<(u64, bool)> {
        self.poll_async_disk_promotes_owner(())
    }

    fn cancel_async_disk_promote_id(&mut self, id: u64) {
        self.cancel_async_disk_promote_owner(Some(id));
    }

    fn cancel_async_disk_promote(&mut self) {
        self.cancel_async_disk_promote_owner(None);
    }

    fn dormant_report(&self) -> Option<DormantReport> {
        self.stepper.device().dormant_report()
    }

    fn moe_heat_report(&self) -> Option<crate::family::mem::moe_heat::MoeHeatReport> {
        self.stepper.device().moe_heat_report()
    }

    fn moe_evict_report(&self) -> Option<crate::family::mem::moe_evict::MoeEvictReport> {
        self.stepper.device().moe_evict_report()
    }
}

impl<D: PooledDeviceStep> PartHost for PooledStepHost<D> {
    type Part = D::Part;
    const LABEL: &'static str = D::LABEL;

    fn check_sessions(&self) -> Result<(), EngError> {
        self.stepper.device().check_sessions()
    }

    fn funded_sessions(&self) -> Option<usize> {
        self.stepper.device().funded_sessions()
    }

    fn context_cells(&self) -> usize {
        self.stepper.device().context_cells()
    }

    fn ceiling_cells(&self) -> usize {
        self.stepper.device().ceiling_cells()
    }

    fn trained_ceiling_cells(&self) -> usize {
        self.stepper.device().trained_ceiling_cells()
    }

    fn invalidate_part_graphs(part: &mut Self::Part) {
        D::invalidate_part_graphs(part);
    }

    fn moe_evict_reclaimable(&self) -> (usize, u64) {
        self.stepper.device().moe_evict_reclaimable()
    }

    fn has_evicted_experts(&self) -> bool {
        self.stepper.device().has_evicted_experts()
    }

    fn moe_evict_staging_bytes(&self) -> u64 {
        self.stepper.device().moe_evict_staging_bytes()
    }

    fn would_reclaim_for_demand(&self, deficit_bytes: u64, prefill_active: bool) -> bool {
        self.stepper
            .device()
            .would_reclaim_for_demand(deficit_bytes, prefill_active)
    }

    fn would_restore_on_slack(&self, slack_bytes: u64, prefill_active: bool) -> bool {
        self.stepper
            .device()
            .would_restore_on_slack(slack_bytes, prefill_active)
    }

    fn reclaim_experts_for_demand(
        &mut self,
        deficit_bytes: u64,
        pool_free_cells: usize,
        prefill_active: bool,
    ) -> Result<((usize, u64), Option<EngError>), EngError> {
        self.stepper.device_mut().reclaim_experts_for_demand(
            deficit_bytes,
            pool_free_cells,
            prefill_active,
        )
    }

    fn restore_experts_on_slack(
        &mut self,
        slack_bytes: u64,
        prefill_active: bool,
    ) -> Result<((usize, u64), Option<EngError>), EngError> {
        self.stepper
            .device_mut()
            .restore_experts_on_slack(slack_bytes, prefill_active)
    }

    fn new_part(&mut self, cells: usize) -> Result<Self::Part, EngError> {
        self.stepper.device_mut().new_part(cells)
    }

    fn swap_part(&mut self, part: &mut Self::Part) {
        let (fed, failed) = D::part_cursor_mut(part);
        self.stepper.swap_part_cursor(fed, failed);
        self.stepper.device_mut().swap_part(part);
    }

    fn grow_part(&mut self, part: &mut Self::Part, cells: usize) -> Result<(), EngError> {
        self.stepper.device_mut().grow_part(part, cells)
    }

    fn part_cells(part: &Self::Part) -> usize {
        D::part_cells(part)
    }

    fn part_fed(part: &Self::Part) -> usize {
        D::part_fed(part)
    }

    fn part_bytes_at(&self, cells: usize) -> u64 {
        self.stepper.device().part_bytes_at(cells)
    }

    fn free_device_bytes(&self) -> Option<u64> {
        self.stepper.device().free_device_bytes()
    }

    fn sync_for_reclaim(&mut self) -> Result<(), EngError> {
        self.stepper.device_mut().sync_for_reclaim()
    }

    fn eos_ids(&self) -> Arc<[u32]> {
        Arc::clone(&self.eos)
    }

    fn sampler_vocab(&self) -> usize {
        self.sampler_vocab
    }

    fn embedding_rows(&self) -> usize {
        self.stepper.device().vocab_rows()
    }

    fn batched(&self) -> bool {
        self.stepper.device().batched()
    }

    fn step_parts_drawn(
        &mut self,
        parts: &mut [&mut Self::Part],
        tokens: &[u32],
        samplers: &[&Sampler],
    ) -> Result<Vec<u32>, EngError> {
        let vocab = self.sampler_vocab;
        self.stepper
            .device_mut()
            .step_parts_drawn(parts, tokens, samplers, vocab)
    }

    fn prefix_store_match_len(&self, prompt: &[u32]) -> usize {
        let path = self.stepper.device().prefix_path();
        self.prefix
            .longest_candidate_len(prompt, &path)
            .unwrap_or(0)
    }

    fn disk_match_len(&self, prompt: &[u32]) -> usize {
        self.disk
            .as_ref()
            .map_or(0, |d| d.longest_disk_candidate_len(prompt))
    }

    fn session_parking_armed(&self) -> bool {
        self.park
            .as_ref()
            .is_some_and(SessionParkStore::session_parking_armed)
    }

    fn semantic_anchors_armed(&self) -> bool {
        self.park
            .as_ref()
            .is_some_and(SessionParkStore::semantic_anchors_armed)
    }

    fn peek_semantic_anchor_len(&self, prompt: &[u32], limit: usize) -> usize {
        self.park
            .as_ref()
            .map_or(0, |p| p.longest_match_len(prompt, limit))
    }

    fn save_semantic_anchor(
        &mut self,
        _st: &DecodeSession,
        key: &[u32],
        kind: AnchorKind,
        cancel: &AtomicBool,
    ) -> Result<bool, EngError> {
        self.require_healthy(
            D::OPERATION,
            "cannot save semantic anchor on failed pooled session",
        )?;
        let Some(park) = self.park.as_mut() else {
            return Ok(false);
        };
        if self.stepper.fed() + 1 != key.len() {
            let _ = park.telemetry_arc().take_save_hint();
            return Ok(false);
        }
        let dev = self.stepper.device();
        let (Some((state, stream)), Some(io)) = (dev.step_state(), dev.shortlist_io()) else {
            let _ = park.telemetry_arc().take_save_hint();
            return Ok(false);
        };
        park.save_loop_step_anchor(io.ctx, stream, state, key, kind, cancel)
    }

    fn restore_semantic_anchor(
        &mut self,
        st: &mut DecodeSession,
        prompt: &[u32],
        limit: usize,
    ) -> Result<usize, EngError> {
        let Some(park) = self.park.as_mut() else {
            return Ok(0);
        };
        let restore_res = {
            let dev = self.stepper.device();
            match (dev.step_state(), dev.shortlist_io()) {
                (Some((state, stream)), Some(io)) => {
                    park.restore_loop_step_anchor(io.ctx, stream, state, prompt, limit)
                }
                _ => {
                    let _ = park.telemetry_arc().take_restore_skip_blocks();
                    Ok(0)
                }
            }
        };
        let n = restore_res.inspect_err(|_| {
            let _ = self.stepper.reset();
        })?;
        if n > 0 {
            self.stepper.device_mut().after_state_import();
            self.stepper.set_restored_pos(n - 1);
            st.apply_restored_prefix(&prompt[..n]);
        }
        Ok(n)
    }

    fn session_park_telemetry(&self) -> Option<&Arc<SessionParkTelemetry>> {
        self.park.as_ref().map(SessionParkStore::telemetry_arc)
    }

    fn begin_part_h2d_restore(
        &mut self,
        part: &mut Self::Part,
        st: &mut DecodeSession,
        prompt: &[u32],
    ) -> Result<Option<usize>, EngError> {
        if !crate::family::executor::async_disk_promote_enabled()
            || !self.has_prefix()
            || self.active_h2d.is_some()
        {
            return Ok(None);
        }
        if !self.stepper.device().ensure_async_h2d_ready()? {
            return Ok(None);
        }
        self.prefix.set_shadow_enabled(shadow_block_lcp_enabled());
        let path = self.stepper.device().prefix_path();
        let mut slot = std::mem::take(&mut self.prefix);
        let mut started: Option<AsyncSnapshotImport> = None;
        let covered = st.restore_prefix(&mut slot, prompt, path, |saved| {
            let imp = self.stepper.device().begin_part_h2d_restore(part, saved)?;
            started = Some(imp);
            Ok(())
        });
        self.prefix = slot;
        let covered = covered?;
        self.prefix_lookup = prefix_lookup(&self.prefix, prompt, covered);
        if self.disk.is_some() {
            self.prefix_tier = self.restore_tier_of(covered, None);
        }
        if covered > 0
            && let Some(imp) = started
        {
            self.active_h2d = Some(imp);
            Ok(Some(covered))
        } else {
            Ok(None)
        }
    }

    fn step_part_h2d_restore(
        &mut self,
        part: &mut Self::Part,
        max_chunks: usize,
        blocking: bool,
    ) -> Result<bool, EngError> {
        let Some(mut imp) = self.active_h2d.take() else {
            return Ok(true);
        };
        let done = self
            .stepper
            .device()
            .step_part_h2d_restore(part, &mut imp, max_chunks, blocking)?;
        if !done {
            self.active_h2d = Some(imp);
        }
        Ok(done)
    }

    fn abort_part_h2d_restore(&mut self, part: &mut Self::Part, st: &mut DecodeSession) {
        if let Some(mut imp) = self.active_h2d.take() {
            self.stepper.device().abort_part_h2d_restore(part, &mut imp);
        }
        *st = DecodeSession::default();
    }
}

pub(crate) type BuiltPooledStep<D> = (
    PooledSessions<PooledStepHost<D>>,
    PooledSession<<D as PooledDeviceStep>::Part>,
);

/// Builds a shared [`PooledSessions`] executor over a GGUF-backed [`PooledDeviceStep`],
/// optionally attaching the shared `step-state-v2` NVMe disk tier (`HostStoreDisk`) with the exact
/// same load identity as [`super::stepper::serial_reuse_gguf_disk`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn pooled_reuse_gguf_disk<D: PooledDeviceStep>(
    device: D,
    eos: Vec<u32>,
    vocab: usize,
    chunk: usize,
    max_seqs: usize,
    allow_single: bool,
    family_dir: &'static str,
    adapter: &'static str,
    kv_cache: Option<&KvCacheSettings>,
    prefix_reuse: bool,
    gguf_path: &Path,
    header: &GgufHeader,
    text_identity: &TokenizerIdentity,
    position_encoding: &PositionEncoding,
    numeric_path: String,
) -> Result<BuiltPooledStep<D>, EngError> {
    let shape = device.snapshot_shape();
    let prefix_limits = if prefix_reuse {
        POOLED_PREFIX_LIMITS
    } else {
        StoreLimits {
            roots: 0,
            entries: 0,
        }
    };
    let slots = prefix_limits.roots + prefix_limits.entries;
    let disk = if prefix_reuse {
        open_gguf_host_store_disk(
            D::OPERATION,
            family_dir,
            adapter,
            kv_cache,
            prefix_reuse,
            gguf_path,
            header,
            text_identity,
            &shape,
            position_encoding,
            numeric_path,
            slots,
        )?
    } else {
        None
    };
    let park = match (device.step_state(), device.shortlist_io()) {
        (Some((state, _)), Some(io)) => SessionParkStore::from_step_state_env(
            io.ctx,
            state,
            header,
            text_identity,
            position_encoding,
        )?,
        _ => None,
    };
    finish_pooled_step_host(
        device,
        eos,
        vocab,
        chunk,
        max_seqs,
        allow_single,
        shape,
        prefix_limits,
        disk,
        park,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn finish_pooled_step_host<D: PooledDeviceStep>(
    device: D,
    eos: Vec<u32>,
    vocab: usize,
    chunk: usize,
    max_seqs: usize,
    allow_single: bool,
    shape: SnapshotShape,
    prefix_limits: StoreLimits,
    disk: Option<HostStoreDisk>,
    park: Option<SessionParkStore>,
) -> Result<BuiltPooledStep<D>, EngError> {
    let mut host = PooledStepHost {
        stepper: DeviceStepper::over(device),
        eos: Arc::from(eos),
        sampler_vocab: vocab,
        prefill_piece: chunk,
        prefix: PrefixStore::with_limits(prefix_limits).with_recent_longer_protection(),
        prefix_lookup: PrefixReport::default(),
        shape,
        disk,
        park,
        prefix_tier: PrefixTier::default(),
        active_h2d: None,
    };
    if host.disk.is_some() {
        host.log_host_budget();
    }
    PooledSessions::new(host, DecodeSession::default(), max_seqs, allow_single)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        family::{
            raon::raon1::cuda::{CHUNK, Raon1Device},
            session_park::{ParkReason, SessionParkConfig, SessionParkMode},
        },
        kernels::cuda::device_present,
        tokenizer::{IncrementalDecoder, TokenizerBundle},
    };
    use std::path::PathBuf;

    fn temp_spill_dir(tag: &str) -> PathBuf {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir =
            std::env::temp_dir().join(format!("fifi-raon-r4-{tag}-{}-{nanos}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("create temp spill dir");
        dir
    }

    fn greedy_gen(bundle: &TokenizerBundle, max_tokens: u32) -> GenerationState {
        GenerationState::new(IncrementalDecoder::new(bundle.tokenizer()))
            .with_max_tokens(max_tokens)
    }

    fn make_prompt(seed: u32, len: usize) -> Vec<u32> {
        // Keep token IDs strictly in regular text token range [256..4096), far away from EOS/control IDs.
        (0..len)
            .map(|i| 256 + ((seed.wrapping_mul(131).wrapping_add(i as u32 * 17)) % 3500))
            .collect()
    }

    #[test]
    #[ignore = "needs RAON_Q4_KM and an RTX 3090-class CUDA device; run with --ignored"]
    fn cuda_raon1_r4_physical_reclaim_graph_recapture_isolation_and_cancel() {
        let path = PathBuf::from(
            std::env::var("RAON_Q4_KM").expect("RAON_Q4_KM names the Raon-1 Q4_K_M GGUF file"),
        );
        assert!(
            device_present("cuda_raon1_r4_physical_reclaim_graph_recapture_isolation_and_cancel"),
            "needs a CUDA device"
        );
        let bundle =
            crate::tokenizer::gguf::bundle_from_gguf_for(&path, crate::family::RAON1_PROTOCOL)
                .expect("load Raon-1 tokenizer from GGUF");
        let eos = bundle.eos_token_ids().to_vec();
        let vocab = usize::try_from(bundle.vocab_size()).expect("vocab fits usize");
        let text_identity = *bundle.identity();

        let ceiling = 5_120usize; // 5 x 1024-cell granules
        let model = Raon1Device::load_pooled(&path, Some(ceiling), &mut |_| {})
            .expect("load_pooled Raon-1");
        assert_eq!(model.ceiling_cells(), ceiling);
        let header = model.weights_header().clone();
        let pos_enc = model.position_encoding();
        let shape = model.snapshot_shape();

        let spill_dir = temp_spill_dir("gate");
        let park_cfg = SessionParkConfig {
            session_park: true,
            park_mode: Some(SessionParkMode::Auto),
            semantic_anchors: false,
            max_entries: 8,
            gdn_budget_bytes: 256 * 1024 * 1024,
            // Cap HostRAM block tier to 4 single-plane blocks (~576 KiB) so parked 1408/1536-token
            // sessions spill most of their 7-layer single-plane MLA blocks to Samsung 990 PRO NVMe.
            park_budget_bytes: 4 * 147_456,
            nvme_dir: Some(spill_dir.clone()),
            nvme_max_bytes: Some(256 * 1024 * 1024),
            ..SessionParkConfig::default()
        };
        let park = {
            let io = model.shortlist_io();
            let (state, _) = model.step_state();
            Some(
                SessionParkStore::from_step_state_config(
                    io.ctx,
                    state,
                    &header,
                    &text_identity,
                    &pos_enc,
                    park_cfg,
                )
                .expect("open R4 SessionParkStore"),
            )
        };
        let (mut engine, mut s_a) = finish_pooled_step_host(
            model,
            eos,
            vocab,
            CHUNK,
            4,
            false,
            shape,
            StoreLimits {
                roots: 0,
                entries: 0,
            },
            None,
            park,
        )
        .expect("build pooled Raon-1 engine");

        assert!(ExecutorOps::session_parking_armed(&engine));
        assert!(
            !ExecutorOps::semantic_anchors_armed(&engine),
            "R4 physical parking must keep R5 mid-prompt semantic anchors unarmed"
        );
        // Under Auto mode, SeedIdle keeps the seed session's initial 1024-cell lease warm.
        assert_eq!(engine.pool_free_cells(), ceiling - 1_024);

        let prompt_a1 = make_prompt(11, 1_408);
        let followup_a = make_prompt(101, 96);
        let prompt_b1 = make_prompt(29, 1_536);
        let followup_b = make_prompt(202, 96);
        let prompt_c = make_prompt(53, 2_560);
        let prompt_d = make_prompt(71, 640);
        let decode_steps = 8u32;

        // 0. Compute sequential solo multi-turn greedy goldens before multi-session stress.
        let (ref_a1, hist_a1, ref_a2) = {
            engine
                .reset_for_request(&mut s_a, prompt_a1.len(), Some(decode_steps), false)
                .unwrap();
            ExecutorOps::prefill(&mut engine, &mut s_a, &prompt_a1).unwrap();
            let mut g1 = greedy_gen(&bundle, decode_steps);
            let mut out1 = Vec::new();
            while out1.len() < decode_steps as usize {
                let b = ExecutorOps::decode(&mut engine, &mut s_a, &mut g1).unwrap();
                out1.extend_from_slice(&b.tokens);
                if b.finish.is_some() {
                    break;
                }
            }
            assert_eq!(out1.len(), decode_steps as usize);
            let h1 = ExecutorOps::history(&engine, &s_a).to_vec();
            assert_eq!(h1.len(), prompt_a1.len() + decode_steps as usize);
            let mut full_a2 = h1.clone();
            full_a2.extend_from_slice(&followup_a);
            engine
                .reset_for_request(&mut s_a, full_a2.len(), Some(decode_steps), false)
                .unwrap();
            ExecutorOps::prefill(&mut engine, &mut s_a, &full_a2).unwrap();
            let mut g2 = greedy_gen(&bundle, decode_steps);
            let mut out2 = Vec::new();
            while out2.len() < decode_steps as usize {
                let b = ExecutorOps::decode(&mut engine, &mut s_a, &mut g2).unwrap();
                out2.extend_from_slice(&b.tokens);
                if b.finish.is_some() {
                    break;
                }
            }
            assert_eq!(out2.len(), decode_steps as usize);
            engine
                .park_idle_session(&mut s_a, ParkReason::Cancelled, &AtomicBool::new(true))
                .unwrap();
            (out1, h1, out2)
        };

        let (ref_b1, hist_b1, ref_b2) = {
            engine
                .reset_for_request(&mut s_a, prompt_b1.len(), Some(decode_steps), false)
                .unwrap();
            ExecutorOps::prefill(&mut engine, &mut s_a, &prompt_b1).unwrap();
            let mut g1 = greedy_gen(&bundle, decode_steps);
            let mut out1 = Vec::new();
            while out1.len() < decode_steps as usize {
                let b = ExecutorOps::decode(&mut engine, &mut s_a, &mut g1).unwrap();
                out1.extend_from_slice(&b.tokens);
                if b.finish.is_some() {
                    break;
                }
            }
            assert_eq!(out1.len(), decode_steps as usize);
            let h1 = ExecutorOps::history(&engine, &s_a).to_vec();
            let mut full_b2 = h1.clone();
            full_b2.extend_from_slice(&followup_b);
            engine
                .reset_for_request(&mut s_a, full_b2.len(), Some(decode_steps), false)
                .unwrap();
            ExecutorOps::prefill(&mut engine, &mut s_a, &full_b2).unwrap();
            let mut g2 = greedy_gen(&bundle, decode_steps);
            let mut out2 = Vec::new();
            while out2.len() < decode_steps as usize {
                let b = ExecutorOps::decode(&mut engine, &mut s_a, &mut g2).unwrap();
                out2.extend_from_slice(&b.tokens);
                if b.finish.is_some() {
                    break;
                }
            }
            assert_eq!(out2.len(), decode_steps as usize);
            engine
                .park_idle_session(&mut s_a, ParkReason::Cancelled, &AtomicBool::new(true))
                .unwrap();
            (out1, h1, out2)
        };

        let ref_c = {
            engine
                .reset_for_request(&mut s_a, prompt_c.len(), Some(decode_steps), false)
                .unwrap();
            ExecutorOps::prefill(&mut engine, &mut s_a, &prompt_c).unwrap();
            let mut g = greedy_gen(&bundle, decode_steps);
            let mut out = Vec::new();
            while out.len() < decode_steps as usize {
                let b = ExecutorOps::decode(&mut engine, &mut s_a, &mut g).unwrap();
                out.extend_from_slice(&b.tokens);
                if b.finish.is_some() {
                    break;
                }
            }
            assert_eq!(out.len(), decode_steps as usize);
            engine
                .park_idle_session(&mut s_a, ParkReason::Cancelled, &AtomicBool::new(true))
                .unwrap();
            out
        };

        engine.step_mut().clear_park_anchors_for_test();
        assert_eq!(engine.pool_free_cells(), ceiling);
        let cancel_false = AtomicBool::new(false);

        // 1. Multi-session Turn 1 interleaved decode_window + CUDA Graph capture.
        let mut s_b = engine.new_session().expect("session B");
        engine
            .reset_for_request(&mut s_a, prompt_a1.len(), Some(decode_steps), false)
            .unwrap();
        engine
            .reset_for_request(&mut s_b, prompt_b1.len(), Some(decode_steps), false)
            .unwrap();
        assert_eq!(engine.pool_free_cells(), ceiling - 4_096); // 1024 free cells (80% allocated)

        ExecutorOps::prefill(&mut engine, &mut s_a, &prompt_a1).unwrap();
        ExecutorOps::prefill(&mut engine, &mut s_b, &prompt_b1).unwrap();
        let (mut ga1, mut gb1) = (
            greedy_gen(&bundle, decode_steps),
            greedy_gen(&bundle, decode_steps),
        );
        let (mut got_a1, mut got_b1) = (Vec::new(), Vec::new());
        while got_a1.len() < decode_steps as usize || got_b1.len() < decode_steps as usize {
            let batches = ExecutorOps::decode_window(
                &mut engine,
                &mut [&mut s_a, &mut s_b],
                &mut [&mut ga1, &mut gb1],
            )
            .expect("Turn 1 decode_window");
            got_a1.extend_from_slice(&batches[0].as_ref().expect("row A1").tokens);
            got_b1.extend_from_slice(&batches[1].as_ref().expect("row B1").tokens);
        }
        assert_eq!(got_a1, ref_a1, "Turn 1 interleaved session A parity");
        assert_eq!(got_b1, ref_b1, "Turn 1 interleaved session B parity");
        assert!(
            engine.step_ref().device_ref().token_step_replayed(),
            "Turn 1 decode must capture and replay single-token CUDA Graphs"
        );

        engine
            .park_idle_session(&mut s_a, ParkReason::IdleTurnEnd, &cancel_false)
            .unwrap();
        engine
            .park_idle_session(&mut s_b, ParkReason::IdleTurnEnd, &cancel_false)
            .unwrap();
        // 4096 / 5120 = 80% <= 85% high watermark -> A and B remain warm in VRAM under Auto!
        assert_eq!(engine.warm_idle_len(), 2);
        assert_eq!(engine.pool_free_cells(), 1_024);
        let vram_with_two_warm = engine
            .step_ref()
            .device_ref()
            .free_device_bytes()
            .expect("cuMemGetInfo with 2 warm parts");

        // 2. Mid-decode cancellation on Session D + physical cuMemGetInfo & CellPool verification.
        // Admitting D (1024 cells) pushes 4096 + 1024 = 5120 / 5120 (100% >= 85% high watermark),
        // so PressureGate evicts one 2048-cell warm session (leaving 1 warm + D = 3072 allocated, 2048 free).
        let mut s_d = engine.new_session().expect("session D");
        engine
            .reset_for_request(&mut s_d, prompt_d.len(), Some(decode_steps), false)
            .unwrap();
        assert_eq!(engine.warm_idle_len(), 1);
        assert_eq!(engine.pool_free_cells(), 2_048);
        ExecutorOps::prefill(&mut engine, &mut s_d, &prompt_d).unwrap();
        let mut gd = greedy_gen(&bundle, 2);
        let _ = ExecutorOps::decode(&mut engine, &mut s_d, &mut gd).unwrap();
        let vram_before_cancel = engine
            .step_ref()
            .device_ref()
            .free_device_bytes()
            .expect("cuMemGetInfo before cancel");
        engine
            .park_idle_session(&mut s_d, ParkReason::Cancelled, &AtomicBool::new(true))
            .unwrap();
        let vram_after_cancel = engine
            .step_ref()
            .device_ref()
            .free_device_bytes()
            .expect("cuMemGetInfo after cancel");
        let cancel_reclaimed_bytes = vram_after_cancel.saturating_sub(vram_before_cancel);
        assert_eq!(engine.pool_free_cells(), 3_072);
        assert!(
            cancel_reclaimed_bytes >= 48 * 1024 * 1024,
            "cancelling 1024-cell Raon1Part (~58.8 MiB) must physically return >= 48 MiB VRAM via cuMemGetInfo; got {cancel_reclaimed_bytes} B"
        );

        // 3. Pressure admission of Session C (2560 tokens -> 3072 cells) pushes 2048 + 3072 = 5120
        // (100% >= 85% high watermark), forcing physical eviction of the second warm session too!
        let mut s_c = engine.new_session().expect("session C");
        engine
            .reset_for_request(&mut s_c, prompt_c.len(), Some(decode_steps), false)
            .expect("Session C must succeed via automatic physical eviction of A & B");
        assert_eq!(engine.warm_idle_len(), 0);
        assert_eq!(engine.pool_free_cells(), ceiling - 3_072);
        let vram_during_c = engine
            .step_ref()
            .device_ref()
            .free_device_bytes()
            .expect("cuMemGetInfo during C");
        assert!(
            vram_during_c > vram_with_two_warm + 40 * 1024 * 1024,
            "evicting two 2048-cell Raon1Parts (~133.3 MiB) to fit one 3072-cell part (~74.7 MiB) must yield >40 MiB net higher free VRAM; warm={vram_with_two_warm} during_c={vram_during_c}"
        );
        let tel_after_evict = ExecutorOps::session_park_telemetry_arc(&engine)
            .expect("park telemetry")
            .snapshot();
        assert!(tel_after_evict.park_memory_pressure >= 2);
        assert!(tel_after_evict.reclaim_count_total >= 3);
        assert!(
            tel_after_evict.parked_blocks_nvme > 0,
            "evicted single-plane MLA blocks must spill to NVMe: {tel_after_evict:?}"
        );

        ExecutorOps::prefill(&mut engine, &mut s_c, &prompt_c).unwrap();
        let mut gc = greedy_gen(&bundle, decode_steps);
        let mut got_c = Vec::new();
        while got_c.len() < decode_steps as usize {
            let b = ExecutorOps::decode(&mut engine, &mut s_c, &mut gc).unwrap();
            got_c.extend_from_slice(&b.tokens);
            if b.finish.is_some() {
                break;
            }
        }
        assert_eq!(
            got_c, ref_c,
            "Session C exact parity after reclaiming A & B"
        );
        engine
            .park_idle_session(&mut s_c, ParkReason::Cancelled, &AtomicBool::new(true))
            .unwrap();
        assert_eq!(engine.pool_free_cells(), ceiling);
        let vram_all_reclaimed = engine
            .step_ref()
            .device_ref()
            .free_device_bytes()
            .expect("cuMemGetInfo all reclaimed");
        let two_part_reclaimed_bytes = vram_all_reclaimed.saturating_sub(vram_with_two_warm);
        assert!(
            two_part_reclaimed_bytes >= 110 * 1024 * 1024,
            "evicting two 2048-cell Raon1Parts (~133.3 MiB) must return >= 110 MiB physical VRAM via cuMemGetInfo; got {two_part_reclaimed_bytes} B"
        );

        // 4. Cold NVMe restore of BOTH Session A & Session B into fresh Raon1Parts + safe CUDA
        // Graph recapture + interleaved Turn 2 exact parity!
        let mut prompt_a2 = hist_a1.clone();
        prompt_a2.extend_from_slice(&followup_a);
        let mut prompt_b2 = hist_b1.clone();
        prompt_b2.extend_from_slice(&followup_b);

        engine
            .reset_for_request(&mut s_a, prompt_a2.len(), Some(decode_steps), true)
            .unwrap();
        let restored_a =
            ExecutorOps::restore_prefix_under(&mut engine, &mut s_a, &prompt_a2, hist_a1.len())
                .expect("cold NVMe restore Session A");
        assert_eq!(restored_a, hist_a1.len());

        engine
            .reset_for_request(&mut s_b, prompt_b2.len(), Some(decode_steps), true)
            .unwrap();
        let restored_b =
            ExecutorOps::restore_prefix_under(&mut engine, &mut s_b, &prompt_b2, hist_b1.len())
                .expect("cold NVMe restore Session B");
        assert_eq!(restored_b, hist_b1.len());

        let tel_after_restore = ExecutorOps::session_park_telemetry_arc(&engine)
            .expect("park telemetry")
            .snapshot();
        assert!(
            tel_after_restore.restore_count_nvme > 0,
            "Turn 2 restores must promote single-plane MLA blocks from NVMe: {tel_after_restore:?}"
        );

        ExecutorOps::prefill(&mut engine, &mut s_a, &prompt_a2[restored_a..]).unwrap();
        ExecutorOps::prefill(&mut engine, &mut s_b, &prompt_b2[restored_b..]).unwrap();
        let (mut ga2, mut gb2) = (
            greedy_gen(&bundle, decode_steps),
            greedy_gen(&bundle, decode_steps),
        );
        let (mut got_a2, mut got_b2) = (Vec::new(), Vec::new());
        while got_a2.len() < decode_steps as usize || got_b2.len() < decode_steps as usize {
            let batches = ExecutorOps::decode_window(
                &mut engine,
                &mut [&mut s_a, &mut s_b],
                &mut [&mut ga2, &mut gb2],
            )
            .expect("Turn 2 decode_window");
            got_a2.extend_from_slice(&batches[0].as_ref().expect("row A2").tokens);
            got_b2.extend_from_slice(&batches[1].as_ref().expect("row B2").tokens);
        }
        assert!(
            engine.step_ref().device_ref().token_step_replayed(),
            "Turn 2 decode on freshly restored Raon1Parts must safely recapture and replay CUDA Graphs"
        );
        assert_eq!(
            got_a2, ref_a2,
            "Session A Turn 2 output after cold NVMe restore + graph recapture must match solo golden"
        );
        assert_eq!(
            got_b2, ref_b2,
            "Session B Turn 2 output after cold NVMe restore + graph recapture must match solo golden"
        );

        eprintln!(
            "raon1 r4 gate PASS: cancel_reclaimed_mib={:.2} two_part_reclaimed_mib={:.2} reclaim_count_total={} park_memory_pressure={} reclaimed_cells_total={} nvme_blocks_parked={} nvme_blocks_restored={} post_decode_hits={} graph_replayed={}",
            cancel_reclaimed_bytes as f64 / (1024.0 * 1024.0),
            two_part_reclaimed_bytes as f64 / (1024.0 * 1024.0),
            tel_after_restore.reclaim_count_total,
            tel_after_restore.park_memory_pressure,
            tel_after_restore.reclaimed_cells_total,
            tel_after_evict.parked_blocks_nvme,
            tel_after_restore.restore_count_nvme,
            tel_after_restore.anchor_hits_post_decode,
            engine.step_ref().device_ref().token_step_replayed(),
        );

        engine.step_mut().clear_park_anchors_for_test();
        let _ = std::fs::remove_dir_all(&spill_dir);
    }

    fn run_solo_greedy(
        engine: &mut PooledSessions<PooledStepHost<Raon1Device>>,
        s: &mut PooledSession<crate::family::raon::raon1::cuda::Raon1Part>,
        bundle: &TokenizerBundle,
        chunks: &[&[u32]],
        decode_steps: u32,
    ) -> Vec<u32> {
        let total_len: usize = chunks.iter().map(|c| c.len()).sum();
        engine
            .reset_for_request(s, total_len, Some(decode_steps), false)
            .expect("solo reset");
        for chunk in chunks {
            if !chunk.is_empty() {
                ExecutorOps::prefill(engine, s, chunk).expect("solo prefill");
            }
        }
        let mut g = greedy_gen(bundle, decode_steps);
        let mut out = Vec::new();
        while out.len() < decode_steps as usize {
            let b = ExecutorOps::decode(engine, s, &mut g).expect("solo decode");
            out.extend_from_slice(&b.tokens);
            if b.finish.is_some() {
                break;
            }
        }
        assert!(!out.is_empty(), "solo decode must produce >= 1 token");
        engine
            .park_idle_session(s, ParkReason::Cancelled, &AtomicBool::new(true))
            .expect("solo reclaim");
        out
    }

    fn decode_exact_steps(
        engine: &mut PooledSessions<PooledStepHost<Raon1Device>>,
        s: &mut PooledSession<crate::family::raon::raon1::cuda::Raon1Part>,
        bundle: &TokenizerBundle,
        decode_steps: u32,
    ) -> Vec<u32> {
        let mut g = greedy_gen(bundle, decode_steps);
        let mut out = Vec::new();
        while out.len() < decode_steps as usize {
            let b = ExecutorOps::decode(engine, s, &mut g).expect("decode");
            out.extend_from_slice(&b.tokens);
            if b.finish.is_some() {
                break;
            }
        }
        out
    }

    fn percentile_ms(samples: &[f64], pct: f64) -> f64 {
        if samples.is_empty() {
            return 0.0;
        }
        let mut sorted = samples.to_vec();
        sorted.sort_by(f64::total_cmp);
        let idx = (((sorted.len() - 1) as f64) * pct / 100.0).round() as usize;
        sorted[idx.min(sorted.len() - 1)]
    }

    #[test]
    #[ignore = "needs RAON_Q4_KM and an RTX 3090-class CUDA device; run with --ignored"]
    fn cuda_raon1_r5_semantic_anchors_think_strip_defer_materialize_branch_and_corrupt_fallback() {
        use crate::sched::job::PrefixSource;

        let path = PathBuf::from(
            std::env::var("RAON_Q4_KM").expect("RAON_Q4_KM names the Raon-1 Q4_K_M GGUF file"),
        );
        assert!(
            device_present(
                "cuda_raon1_r5_semantic_anchors_think_strip_defer_materialize_branch_and_corrupt_fallback"
            ),
            "needs a CUDA device"
        );
        let bundle =
            crate::tokenizer::gguf::bundle_from_gguf_for(&path, crate::family::RAON1_PROTOCOL)
                .expect("load Raon-1 tokenizer from GGUF");
        let eos = bundle.eos_token_ids().to_vec();
        let vocab = usize::try_from(bundle.vocab_size()).expect("vocab fits usize");
        let text_identity = *bundle.identity();

        let ceiling = 5_120usize;
        let decode_steps = 8u32;
        let cancel_false = AtomicBool::new(false);

        // Prompts with exact block-aligned Root (257 => 256 fed = 2 full blocks + 0 tail),
        // non-block-aligned TurnPreThink (537 => 536 fed = 4 full blocks + 24 tail rows),
        // non-block-aligned Fork (449 => 448 fed = 3 full blocks + 64 tail rows),
        // <think>-stripped Turn 2, warm-grown Turn 2B, and divergent Root/Fork branches.
        let root = make_prompt(13, 257);
        let mut prompt_t1 = root.clone();
        prompt_t1.extend_from_slice(&make_prompt(29, 280)); // len 537
        let mut prompt_t2_strip = prompt_t1.clone();
        prompt_t2_strip.extend_from_slice(&make_prompt(41, 96)); // len 633
        let mut prompt_t2_grow = prompt_t1.clone();
        prompt_t2_grow.extend_from_slice(&make_prompt(59, 640)); // len 1,177 (>1024 -> grow_part)
        let mut fork_prefix = root.clone();
        fork_prefix.extend_from_slice(&make_prompt(73, 192)); // len 449
        let mut fork_child_0 = fork_prefix.clone();
        fork_child_0.extend_from_slice(&make_prompt(89, 80));
        let mut fork_child_1 = fork_prefix.clone();
        fork_child_1.extend_from_slice(&make_prompt(97, 80));
        let root_branches: Vec<Vec<u32>> = (0..3u32)
            .map(|k| {
                let mut p = root.clone();
                p.extend_from_slice(&make_prompt(113 + k * 19, 160));
                p
            })
            .collect();

        let spill_dir = std::env::var("FIFI_RAON_R5_NVME_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|_| temp_spill_dir("r5-gate"));
        std::fs::create_dir_all(&spill_dir).expect("create r5 spill dir");

        let (ref_t1, ref_t2_strip, ref_t2_grow, ref_fork_0, ref_fork_1, ref_branches);
        {
            let model = Raon1Device::load_pooled(&path, Some(ceiling), &mut |_| {})
                .expect("load_pooled Raon-1 R5");
            assert_eq!(model.ceiling_cells(), ceiling);
            let header = model.weights_header().clone();
            let pos_enc = model.position_encoding();
            let shape = model.snapshot_shape();

            let park_cfg = SessionParkConfig {
                session_park: true,
                park_mode: Some(SessionParkMode::Auto),
                semantic_anchors: true,
                max_entries: 8,
                gdn_budget_bytes: 512 * 1024 * 1024,
                // Keep <= 4 single-plane blocks in HostRAM so older blocks spill to NVMe.
                park_budget_bytes: 4 * 147_456,
                nvme_dir: Some(spill_dir.clone()),
                nvme_max_bytes: Some(256 * 1024 * 1024),
                ..SessionParkConfig::default()
            };
            let park = {
                let io = model.shortlist_io();
                let (state, _) = model.step_state();
                Some(
                    SessionParkStore::from_step_state_config(
                        io.ctx,
                        state,
                        &header,
                        &text_identity,
                        &pos_enc,
                        park_cfg,
                    )
                    .expect("open R5 SessionParkStore"),
                )
            };
            let (mut engine, mut s_a) = finish_pooled_step_host(
                model,
                eos.clone(),
                vocab,
                CHUNK,
                4,
                false,
                shape,
                StoreLimits {
                    roots: 0,
                    entries: 0,
                },
                None,
                park,
            )
            .expect("build pooled Raon-1 R5 engine");

            assert!(ExecutorOps::session_parking_armed(&engine));
            assert!(ExecutorOps::semantic_anchors_armed(&engine));
            let tel = ExecutorOps::session_park_telemetry_arc(&engine).expect("r5 telemetry");

            // Phase 0: Cold solo goldens using matched save-point chunk boundaries so grouped MoE
            // chunk tiling matches the save/restore path bit-for-bit without touching the store.
            ref_t1 = run_solo_greedy(
                &mut engine,
                &mut s_a,
                &bundle,
                &[&root, &prompt_t1[root.len()..]],
                decode_steps,
            );
            ref_t2_strip = run_solo_greedy(
                &mut engine,
                &mut s_a,
                &bundle,
                &[
                    &root,
                    &prompt_t1[root.len()..],
                    &prompt_t2_strip[prompt_t1.len()..],
                ],
                decode_steps,
            );
            ref_t2_grow = run_solo_greedy(
                &mut engine,
                &mut s_a,
                &bundle,
                &[
                    &root,
                    &prompt_t1[root.len()..],
                    &prompt_t2_grow[prompt_t1.len()..],
                ],
                decode_steps,
            );
            ref_fork_0 = run_solo_greedy(
                &mut engine,
                &mut s_a,
                &bundle,
                &[
                    &root,
                    &fork_prefix[root.len()..],
                    &fork_child_0[fork_prefix.len()..],
                ],
                decode_steps,
            );
            ref_fork_1 = run_solo_greedy(
                &mut engine,
                &mut s_a,
                &bundle,
                &[
                    &root,
                    &fork_prefix[root.len()..],
                    &fork_child_1[fork_prefix.len()..],
                ],
                decode_steps,
            );
            ref_branches = root_branches
                .iter()
                .map(|p| {
                    run_solo_greedy(
                        &mut engine,
                        &mut s_a,
                        &bundle,
                        &[&root, &p[root.len()..]],
                        decode_steps,
                    )
                })
                .collect::<Vec<_>>();
            // Also compute matched golden for corrupt-TurnPreThink fallback -> Root + tail.
            let ref_t2_strip_from_root = run_solo_greedy(
                &mut engine,
                &mut s_a,
                &bundle,
                &[&root, &prompt_t2_strip[root.len()..]],
                decode_steps,
            );
            engine.step_mut().clear_park_anchors_for_test();
            assert_eq!(engine.pool_free_cells(), ceiling);

            // Phase 1: Root (Full -> 14 blocks) + TurnPreThink (Auto DeferBlocks -> 0 new blocks,
            // 18 DeltaNet buffers + 24 tail rows only) + CUDA Graph capture + warm idle park.
            engine
                .reset_for_request(&mut s_a, prompt_t1.len(), Some(decode_steps), true)
                .unwrap();
            ExecutorOps::prefill(&mut engine, &mut s_a, &root).unwrap();
            assert!(
                engine
                    .save_semantic_anchor(&s_a, &root, AnchorKind::Root, &cancel_false)
                    .unwrap()
            );
            let writes_after_root = tel.snapshot().block_writes_total;
            assert_eq!(writes_after_root, 14, "Root must export all 2x7 MLA blocks");

            ExecutorOps::prefill(&mut engine, &mut s_a, &prompt_t1[root.len()..]).unwrap();
            assert!(
                engine
                    .save_semantic_anchor(&s_a, &prompt_t1, AnchorKind::TurnPreThink, &cancel_false)
                    .unwrap()
            );
            let snap_after_defer = tel.snapshot();
            assert_eq!(
                snap_after_defer.block_writes_total, writes_after_root,
                "Auto TurnPreThink without pressure must defer blocks 2..4 (0 new block writes)"
            );
            assert!(
                snap_after_defer.block_dedup_reused_total >= 14,
                "TurnPreThink must dedup-reuse Root blocks 0..2: {snap_after_defer:?}"
            );
            let got_t1 = decode_exact_steps(&mut engine, &mut s_a, &bundle, decode_steps);
            assert_eq!(got_t1, ref_t1, "Turn 1 greedy parity");
            assert!(
                engine.step_ref().device_ref().token_step_replayed(),
                "Turn 1 must capture and replay single-token CUDA graphs"
            );
            engine
                .park_idle_session(&mut s_a, ParkReason::IdleTurnEnd, &cancel_false)
                .unwrap();
            assert_eq!(engine.warm_idle_len(), 1);

            // Phase 2: Warm-VRAM <think>-stripped Turn 2 restores TurnPreThink with skip_blocks=4
            // (PrefixSource::Device, zero MLA block H2D) and replays CUDA graphs in-place.
            engine
                .reset_for_request(&mut s_a, prompt_t2_strip.len(), Some(decode_steps), true)
                .unwrap();
            let restored_strip =
                ExecutorOps::restore_prefix(&mut engine, &mut s_a, &prompt_t2_strip)
                    .expect("warm skip TurnPreThink restore");
            assert_eq!(restored_strip, prompt_t1.len());
            let rep_strip = ExecutorOps::prefix_report(&engine).expect("prefix report warm strip");
            assert_eq!(
                rep_strip.tier.source,
                PrefixSource::Device,
                "warm-VRAM skip_blocks TurnPreThink restore must report PrefixSource::Device: {rep_strip:?}"
            );
            assert!(tel.snapshot().anchor_hits_turn_pre_think >= 1);
            ExecutorOps::prefill(&mut engine, &mut s_a, &prompt_t2_strip[restored_strip..])
                .unwrap();
            let got_t2_strip = decode_exact_steps(&mut engine, &mut s_a, &bundle, decode_steps);
            assert_eq!(
                got_t2_strip, ref_t2_strip,
                "<think>-stripped Turn 2 after warm-VRAM skip_blocks restore must match cold golden"
            );
            assert!(
                engine.step_ref().device_ref().token_step_replayed(),
                "Turn 2 must replay single-token CUDA graphs in-place after warm skip restore"
            );

            // Phase 3: Live-owner deferred-block materialization + sibling grow_part + Fork & Root
            // multi-subagent fan-out. Session A still owns deferred blocks 2..4 of TurnPreThink!
            let mut s_b = engine.new_session().expect("session B");
            engine
                .reset_for_request(&mut s_b, prompt_t2_grow.len(), Some(decode_steps), true)
                .unwrap();
            let restored_grow = ExecutorOps::restore_prefix(&mut engine, &mut s_b, &prompt_t2_grow)
                .expect("live-owner materialize + restore TurnPreThink into B");
            assert_eq!(restored_grow, prompt_t1.len());
            assert!(
                tel.snapshot().block_writes_total >= writes_after_root + 14,
                "restoring deferred TurnPreThink into sibling B must materialize blocks 2..4 from live A"
            );
            ExecutorOps::prefill(&mut engine, &mut s_b, &prompt_t2_grow[restored_grow..]).unwrap();
            let got_t2_grow = decode_exact_steps(&mut engine, &mut s_b, &bundle, decode_steps);
            assert_eq!(
                got_t2_grow, ref_t2_grow,
                "sibling B after live-owner materialization + 2048-cell growth must match cold golden"
            );

            // Park A and B cleanly, then save AnchorKind::Fork (449 tokens -> Full) and verify
            // 2 Fork children + 3 concurrent Root subagents match cold goldens bit-identically.
            engine
                .park_idle_session(&mut s_a, ParkReason::Cancelled, &AtomicBool::new(true))
                .unwrap();
            engine
                .park_idle_session(&mut s_b, ParkReason::Cancelled, &AtomicBool::new(true))
                .unwrap();

            engine
                .reset_for_request(&mut s_a, fork_prefix.len(), Some(decode_steps), true)
                .unwrap();
            let r_fork_base = ExecutorOps::restore_prefix(&mut engine, &mut s_a, &fork_prefix)
                .expect("restore Root before Fork");
            assert_eq!(r_fork_base, root.len());
            ExecutorOps::prefill(&mut engine, &mut s_a, &fork_prefix[r_fork_base..]).unwrap();
            assert!(
                engine
                    .save_semantic_anchor(&s_a, &fork_prefix, AnchorKind::Fork, &cancel_false)
                    .unwrap()
            );
            engine
                .park_idle_session(&mut s_a, ParkReason::Cancelled, &AtomicBool::new(true))
                .unwrap();

            for (idx, (child_prompt, want)) in
                [(&fork_child_0, &ref_fork_0), (&fork_child_1, &ref_fork_1)]
                    .into_iter()
                    .enumerate()
            {
                engine
                    .reset_for_request(&mut s_a, child_prompt.len(), Some(decode_steps), true)
                    .unwrap();
                let r = ExecutorOps::restore_prefix(&mut engine, &mut s_a, child_prompt)
                    .expect("restore Fork");
                assert_eq!(
                    r,
                    fork_prefix.len(),
                    "Fork child {idx} must hit Fork anchor"
                );
                ExecutorOps::prefill(&mut engine, &mut s_a, &child_prompt[r..]).unwrap();
                let got = decode_exact_steps(&mut engine, &mut s_a, &bundle, decode_steps);
                assert_eq!(&got, want, "Fork child {idx} exact greedy parity");
                engine
                    .park_idle_session(&mut s_a, ParkReason::Cancelled, &AtomicBool::new(true))
                    .unwrap();
            }
            assert!(tel.snapshot().anchor_hits_fork >= 2);

            let mut s_c = engine.new_session().expect("session C");
            let mut branch_sessions = [&mut s_a, &mut s_b, &mut s_c];
            for (k, sess) in branch_sessions.iter_mut().enumerate() {
                let bp = &root_branches[k];
                engine
                    .reset_for_request(sess, bp.len(), Some(decode_steps), true)
                    .unwrap();
                let r = ExecutorOps::restore_prefix(&mut engine, sess, bp).expect("restore Root");
                assert_eq!(r, root.len(), "Root subagent {k} must hit Root anchor");
                ExecutorOps::prefill(&mut engine, sess, &bp[r..]).unwrap();
            }
            let (mut g0, mut g1, mut g2) = (
                greedy_gen(&bundle, decode_steps),
                greedy_gen(&bundle, decode_steps),
                greedy_gen(&bundle, decode_steps),
            );
            let mut branch_outs = [Vec::new(), Vec::new(), Vec::new()];
            while branch_outs.iter().any(|o| o.len() < decode_steps as usize) {
                let batches = ExecutorOps::decode_window(
                    &mut engine,
                    &mut branch_sessions,
                    &mut [&mut g0, &mut g1, &mut g2],
                )
                .expect("3-subagent decode_window");
                for (k, batch) in batches.into_iter().enumerate() {
                    let b = batch.expect("subagent decode batch");
                    branch_outs[k].extend_from_slice(&b.tokens);
                }
            }
            for (k, got) in branch_outs.iter().enumerate() {
                assert_eq!(
                    got, &ref_branches[k],
                    "Root subagent {k} exact greedy parity"
                );
            }
            for sess in branch_sessions {
                engine
                    .park_idle_session(sess, ParkReason::Cancelled, &AtomicBool::new(true))
                    .unwrap();
            }
            assert!(tel.snapshot().anchor_hits_root >= 3);
            assert_eq!(engine.pool_free_cells(), ceiling);

            // Phase 4: Cold NVMe restore of TurnPreThink + targeted NVMe corruption on TurnPreThink
            // non-Root block (min_block_idx=2) -> automatic eviction & exact fallback to Root!
            let nvme_before_cold = tel.snapshot().restore_count_nvme;
            engine
                .reset_for_request(&mut s_a, prompt_t2_strip.len(), Some(decode_steps), true)
                .unwrap();
            let restored_nvme =
                ExecutorOps::restore_prefix(&mut engine, &mut s_a, &prompt_t2_strip)
                    .expect("cold NVMe TurnPreThink restore");
            assert_eq!(restored_nvme, prompt_t1.len());
            assert!(
                tel.snapshot().restore_count_nvme > nvme_before_cold,
                "cold restore must promote single-plane MLA blocks from NVMe"
            );
            let rep_nvme = ExecutorOps::prefix_report(&engine).expect("nvme prefix report");
            assert_eq!(rep_nvme.tier.source, PrefixSource::Disk);
            ExecutorOps::prefill(&mut engine, &mut s_a, &prompt_t2_strip[restored_nvme..]).unwrap();
            let got_nvme = decode_exact_steps(&mut engine, &mut s_a, &bundle, decode_steps);
            assert_eq!(got_nvme, ref_t2_strip, "cold NVMe TurnPreThink parity");
            engine
                .park_idle_session(&mut s_a, ParkReason::Cancelled, &AtomicBool::new(true))
                .unwrap();

            assert!(
                engine
                    .step_mut()
                    .corrupt_park_nvme_block_for_test(&prompt_t1, 2),
                "expected TurnPreThink non-Root block on NVMe to corrupt"
            );
            engine
                .reset_for_request(&mut s_a, prompt_t2_strip.len(), Some(decode_steps), true)
                .unwrap();
            let restored_fb = ExecutorOps::restore_prefix(&mut engine, &mut s_a, &prompt_t2_strip)
                .expect("corrupt TurnPreThink must fall back cleanly to Root");
            assert_eq!(
                restored_fb,
                root.len(),
                "corrupted TurnPreThink must evict and fall back to intact Root"
            );
            ExecutorOps::prefill(&mut engine, &mut s_a, &prompt_t2_strip[restored_fb..]).unwrap();
            let got_fb = decode_exact_steps(&mut engine, &mut s_a, &bundle, decode_steps);
            assert_eq!(
                got_fb, ref_t2_strip_from_root,
                "fallback continuation after corrupt NVMe block rejection must match matched-chunk Root golden"
            );

            let snap_end = tel.snapshot();
            eprintln!(
                "raon1 r5 gate phases 1-4 PASS: root_hits={} tpt_hits={} fork_hits={} dedup_reused={} nvme_parked={} nvme_restored={} graph_replayed={}",
                snap_end.anchor_hits_root,
                snap_end.anchor_hits_turn_pre_think,
                snap_end.anchor_hits_fork,
                snap_end.block_dedup_reused_total,
                snap_end.parked_blocks_nvme,
                snap_end.restore_count_nvme,
                engine.step_ref().device_ref().token_step_replayed(),
            );
            engine.step_mut().clear_park_anchors_for_test();
        }

        // Phase 5: R5 + step-state-v2 NVMe kv_cache composition + cross-restart durability.
        // Do not pre-create `kv_disk_dir` so `open_gguf_host_store_disk` creates it owner-only (0700).
        let kv_disk_dir = std::env::temp_dir().join(format!(
            "fifi-raon-r5-kv-disk-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let park_comp_dir = temp_spill_dir("r5-park-comp");
        let kv_settings = KvCacheSettings {
            enabled: Some(true),
            dir: Some(kv_disk_dir.clone()),
            quota_bytes: Some(2 * 1024 * 1024 * 1024),
        };
        let open_composed = |park_dir: &Path| {
            let model = Raon1Device::load_pooled(&path, Some(ceiling), &mut |_| {})
                .expect("load_pooled Raon-1 R5+kv_cache");
            let header = model.weights_header().clone();
            let pos_enc = model.position_encoding();
            let shape = model.snapshot_shape();
            let slots = POOLED_PREFIX_LIMITS.roots + POOLED_PREFIX_LIMITS.entries;
            let disk = open_gguf_host_store_disk(
                "raon1",
                "raon1",
                "step.raon1",
                Some(&kv_settings),
                true,
                &path,
                &header,
                &text_identity,
                &shape,
                &pos_enc,
                format!(
                    "raon1-cuda-f16-mla; {}",
                    crate::kernels::cuda::numeric_switches()
                ),
                slots,
            )
            .expect("open step-state-v2 disk tier");
            assert!(disk.is_some(), "step-state-v2 disk tier must open");
            let park_cfg = SessionParkConfig {
                session_park: true,
                park_mode: Some(SessionParkMode::Auto),
                semantic_anchors: true,
                max_entries: 8,
                gdn_budget_bytes: 512 * 1024 * 1024,
                park_budget_bytes: 64 * 1024 * 1024,
                nvme_dir: Some(park_dir.to_path_buf()),
                nvme_max_bytes: Some(256 * 1024 * 1024),
                ..SessionParkConfig::default()
            };
            let park = {
                let io = model.shortlist_io();
                let (state, _) = model.step_state();
                Some(
                    SessionParkStore::from_step_state_config(
                        io.ctx,
                        state,
                        &header,
                        &text_identity,
                        &pos_enc,
                        park_cfg,
                    )
                    .expect("open composed R5 SessionParkStore"),
                )
            };
            finish_pooled_step_host(
                model,
                eos.clone(),
                vocab,
                CHUNK,
                2,
                false,
                shape,
                POOLED_PREFIX_LIMITS,
                disk,
                park,
            )
            .expect("build composed R5+kv_cache pooled engine")
        };

        // Run 1: save R5 Root + TurnPreThink AND durable step-state-v2 Tip (>= MIN_POSITIONS=1024),
        // decode 4 <think> tokens, drain to NVMe, and verify in-process <think>-strip hits R5
        // TurnPreThink while durable step-state-v2 checkpoint persists for restart recovery.
        let mut phase5_t1 = root.clone();
        phase5_t1.extend_from_slice(&make_prompt(151, 896)); // len 1,153 (1,152 fed >= 1024)
        let mut phase5_t2_strip = phase5_t1.clone();
        phase5_t2_strip.extend_from_slice(&make_prompt(163, 96));
        let ref_phase5_t2;
        {
            let (mut engine, mut s1) = open_composed(&park_comp_dir);
            assert!(ExecutorOps::has_disk_tier(&engine));
            assert!(ExecutorOps::session_parking_armed(&engine));
            assert!(ExecutorOps::semantic_anchors_armed(&engine));
            let tel = ExecutorOps::session_park_telemetry_arc(&engine).expect("tel");

            ref_phase5_t2 = run_solo_greedy(
                &mut engine,
                &mut s1,
                &bundle,
                &[
                    &root,
                    &phase5_t1[root.len()..],
                    &phase5_t2_strip[phase5_t1.len()..],
                ],
                decode_steps,
            );
            engine.step_mut().clear_park_anchors_for_test();

            engine
                .reset_for_request(&mut s1, phase5_t1.len(), Some(decode_steps), true)
                .unwrap();
            ExecutorOps::prefill(&mut engine, &mut s1, &root).unwrap();
            assert!(
                engine
                    .save_semantic_anchor(&s1, &root, AnchorKind::Root, &cancel_false)
                    .unwrap()
            );
            ExecutorOps::prefill(&mut engine, &mut s1, &phase5_t1[root.len()..]).unwrap();
            assert!(
                engine
                    .save_semantic_anchor(&s1, &phase5_t1, AnchorKind::TurnPreThink, &cancel_false)
                    .unwrap()
            );
            assert!(ExecutorOps::save_prefix(&mut engine, &s1, &phase5_t1, SaveKind::Tip).unwrap());
            // Decode 4 <think> tokens so Turn 1 exact_history diverges after TurnPreThink.
            let _ = decode_exact_steps(&mut engine, &mut s1, &bundle, 4);
            ExecutorOps::background_drain(&mut engine);

            // In-process <think>-stripped turn hits R5 TurnPreThink cleanly.
            engine
                .park_idle_session(&mut s1, ParkReason::IdleTurnEnd, &cancel_false)
                .unwrap();
            engine
                .reset_for_request(&mut s1, phase5_t2_strip.len(), Some(decode_steps), true)
                .unwrap();
            let r_inproc =
                ExecutorOps::restore_prefix(&mut engine, &mut s1, &phase5_t2_strip).unwrap();
            assert_eq!(r_inproc, phase5_t1.len());
            assert!(tel.snapshot().anchor_hits_turn_pre_think >= 1);
            ExecutorOps::prefill(&mut engine, &mut s1, &phase5_t2_strip[r_inproc..]).unwrap();
            let got_inproc = decode_exact_steps(&mut engine, &mut s1, &bundle, decode_steps);
            assert_eq!(got_inproc, ref_phase5_t2);
            engine.step_mut().clear_park_anchors_for_test();
        }

        // Run 2 (simulated server restart): empty R5 park store, same kv_cache dir -> falls back
        // to durable step-state-v2 NVMe checkpoint with exact greedy parity.
        {
            let restart_park_dir = temp_spill_dir("r5-park-restart");
            let (mut engine, mut s1) = open_composed(&restart_park_dir);
            engine
                .reset_for_request(&mut s1, phase5_t2_strip.len(), Some(decode_steps), true)
                .unwrap();
            let r_restart =
                ExecutorOps::restore_prefix(&mut engine, &mut s1, &phase5_t2_strip).unwrap();
            assert_eq!(
                r_restart,
                phase5_t1.len(),
                "after restart with empty R5 RAM, Auto+R5+kv_cache must restore from step-state-v2 NVMe"
            );
            let rep_restart = ExecutorOps::prefix_report(&engine).expect("restart prefix report");
            assert_eq!(rep_restart.tier.source, PrefixSource::Disk);
            ExecutorOps::prefill(&mut engine, &mut s1, &phase5_t2_strip[r_restart..]).unwrap();
            let got_restart = decode_exact_steps(&mut engine, &mut s1, &bundle, decode_steps);
            assert_eq!(
                got_restart, ref_phase5_t2,
                "cross-restart step-state-v2 NVMe fallback under R5+Auto must match cold golden"
            );
            engine.step_mut().clear_park_anchors_for_test();
            let _ = std::fs::remove_dir_all(&restart_park_dir);
        }

        eprintln!(
            "raon1 r5 gate PASS (all 5 phases including R5+step-state-v2 restart composition)"
        );
        let _ = std::fs::remove_dir_all(&spill_dir);
        let _ = std::fs::remove_dir_all(&kv_disk_dir);
        let _ = std::fs::remove_dir_all(&park_comp_dir);
    }

    #[test]
    #[ignore = "needs RAON_Q4_KM and an RTX 3090-class CUDA device; run with --ignored"]
    fn cuda_raon1_r5_long_context_multi_turn_nvme_and_concurrent_itl_qual() {
        use crate::sched::job::PrefixSource;
        use std::time::Instant;

        let path = PathBuf::from(
            std::env::var("RAON_Q4_KM").expect("RAON_Q4_KM names the Raon-1 Q4_K_M GGUF file"),
        );
        assert!(
            device_present("cuda_raon1_r5_long_context_multi_turn_nvme_and_concurrent_itl_qual"),
            "needs a CUDA device"
        );
        let ctx_tokens: usize = std::env::var("FIFI_RAON_R5_CTX_TOKENS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(8_192);
        let root_tokens: usize = std::env::var("FIFI_RAON_R5_ROOT_TOKENS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or_else(|| 4_096.min(ctx_tokens / 2));
        assert!(
            ctx_tokens >= 2_048 && root_tokens >= 256 && root_tokens < ctx_tokens,
            "invalid ctx_tokens={ctx_tokens} root_tokens={root_tokens}"
        );

        let bundle =
            crate::tokenizer::gguf::bundle_from_gguf_for(&path, crate::family::RAON1_PROTOCOL)
                .expect("load Raon-1 tokenizer from GGUF");
        let eos = bundle.eos_token_ids().to_vec();
        let vocab = usize::try_from(bundle.vocab_size()).expect("vocab fits usize");
        let text_identity = *bundle.identity();

        let decode_steps = 16u32;
        let sibling_decode_steps = 64u32;
        let cancel_false = AtomicBool::new(false);
        // Size the pool ceiling so `ctx_tokens` stays below Auto mode's 85% high watermark during
        // the warm-VRAM skip_blocks phase (~75% utilization), leaving headroom for sibling A too.
        let ceiling = (ctx_tokens.saturating_mul(100) / 75)
            .max(ctx_tokens + 3_072)
            .div_ceil(1_024)
            * 1_024;

        let spill_dir = std::env::var("FIFI_RAON_R5_NVME_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|_| temp_spill_dir("r5-long"));
        std::fs::create_dir_all(&spill_dir).expect("create r5 long spill dir");

        let model = Raon1Device::load_pooled(&path, Some(ceiling), &mut |_| {})
            .expect("load_pooled Raon-1 R5 long");
        let header = model.weights_header().clone();
        let pos_enc = model.position_encoding();
        let shape = model.snapshot_shape();

        // Keep HostRAM block budget small (~2 MiB = 14 single-plane blocks) so long-context
        // single-plane MLA blocks spill cleanly to Samsung 990 PRO NVMe on materialization/eviction.
        let park_cfg = SessionParkConfig {
            session_park: true,
            park_mode: Some(SessionParkMode::Auto),
            semantic_anchors: true,
            max_entries: 8,
            gdn_budget_bytes: 512 * 1024 * 1024,
            park_budget_bytes: 16 * 147_456,
            nvme_dir: Some(spill_dir.clone()),
            nvme_max_bytes: Some(4 * 1024 * 1024 * 1024),
            ..SessionParkConfig::default()
        };
        let park = {
            let io = model.shortlist_io();
            let (state, _) = model.step_state();
            Some(
                SessionParkStore::from_step_state_config(
                    io.ctx,
                    state,
                    &header,
                    &text_identity,
                    &pos_enc,
                    park_cfg,
                )
                .expect("open R5 long SessionParkStore"),
            )
        };
        let (mut engine, mut s_b) = finish_pooled_step_host(
            model,
            eos,
            vocab,
            CHUNK,
            3,
            false,
            shape,
            StoreLimits {
                roots: 0,
                entries: 0,
            },
            None,
            park,
        )
        .expect("build Raon-1 R5 long engine");
        let tel = ExecutorOps::session_park_telemetry_arc(&engine).expect("r5 long tel");

        let root = make_prompt(17, root_tokens + 1);
        let mut prompt_t1 = root.clone();
        prompt_t1.extend_from_slice(&make_prompt(31, ctx_tokens - root_tokens));
        let mut prompt_t2_strip = prompt_t1.clone();
        prompt_t2_strip.extend_from_slice(&make_prompt(47, 64));
        let mut prompt_root_sib = root.clone();
        prompt_root_sib.extend_from_slice(&make_prompt(61, 64));
        let prompt_a = make_prompt(83, 512);

        // 1. Cold baseline TTFT + exact goldens for Turn 2 <think>-strip and Root sibling.
        let cold_t0 = Instant::now();
        engine
            .reset_for_request(&mut s_b, prompt_t2_strip.len(), Some(decode_steps), false)
            .unwrap();
        ExecutorOps::prefill(&mut engine, &mut s_b, &prompt_t2_strip).unwrap();
        let mut g_cold = greedy_gen(&bundle, decode_steps);
        let first_cold = ExecutorOps::decode(&mut engine, &mut s_b, &mut g_cold).unwrap();
        let cold_ttft_ms = cold_t0.elapsed().as_secs_f64() * 1_000.0;
        let mut ref_t2_strip = first_cold.tokens;
        while ref_t2_strip.len() < decode_steps as usize {
            let b = ExecutorOps::decode(&mut engine, &mut s_b, &mut g_cold).unwrap();
            ref_t2_strip.extend_from_slice(&b.tokens);
            if b.finish.is_some() {
                break;
            }
        }
        engine
            .park_idle_session(&mut s_b, ParkReason::Cancelled, &AtomicBool::new(true))
            .unwrap();

        let ref_root_sib = run_solo_greedy(
            &mut engine,
            &mut s_b,
            &bundle,
            &[&root, &prompt_root_sib[root.len()..]],
            decode_steps,
        );
        let ref_a = run_solo_greedy(
            &mut engine,
            &mut s_b,
            &bundle,
            &[&prompt_a],
            sibling_decode_steps,
        );
        engine.step_mut().clear_park_anchors_for_test();
        let baseline_vram_free = engine
            .step_ref()
            .device_ref()
            .free_device_bytes()
            .expect("baseline free VRAM");

        // 2. Baseline Session A decode ITL (solo, warm CUDA graphs).
        let mut s_a = engine.new_session().expect("session A");
        engine
            .reset_for_request(&mut s_a, prompt_a.len(), Some(sibling_decode_steps), false)
            .unwrap();
        ExecutorOps::prefill(&mut engine, &mut s_a, &prompt_a).unwrap();
        let mut g_a_base = greedy_gen(&bundle, sibling_decode_steps);
        let mut itl_baseline_ms = Vec::new();
        let mut got_a_base = Vec::new();
        while got_a_base.len() < sibling_decode_steps as usize {
            let t0 = Instant::now();
            let b = ExecutorOps::decode(&mut engine, &mut s_a, &mut g_a_base).unwrap();
            let dt = t0.elapsed().as_secs_f64() * 1_000.0;
            if !got_a_base.is_empty() {
                itl_baseline_ms.push(dt);
            }
            got_a_base.extend_from_slice(&b.tokens);
            if b.finish.is_some() {
                break;
            }
        }
        assert_eq!(got_a_base, ref_a);
        engine
            .park_idle_session(&mut s_a, ParkReason::Cancelled, &AtomicBool::new(true))
            .unwrap();

        // 3. Save Root (Full) + TurnPreThink (Auto DeferBlocks) on Session B, park warm, then
        //    measure Warm-VRAM skip_blocks <think>-strip TTFT (zero MLA block H2D!).
        engine
            .reset_for_request(&mut s_b, prompt_t1.len(), Some(decode_steps), true)
            .unwrap();
        ExecutorOps::prefill(&mut engine, &mut s_b, &root).unwrap();
        let root_save_t0 = Instant::now();
        assert!(
            engine
                .save_semantic_anchor(&s_b, &root, AnchorKind::Root, &cancel_false)
                .unwrap()
        );
        let root_save_ms = root_save_t0.elapsed().as_secs_f64() * 1_000.0;

        ExecutorOps::prefill(&mut engine, &mut s_b, &prompt_t1[root.len()..]).unwrap();
        let defer_save_t0 = Instant::now();
        assert!(
            engine
                .save_semantic_anchor(&s_b, &prompt_t1, AnchorKind::TurnPreThink, &cancel_false)
                .unwrap()
        );
        let tpt_defer_save_ms = defer_save_t0.elapsed().as_secs_f64() * 1_000.0;
        let _ = decode_exact_steps(&mut engine, &mut s_b, &bundle, 4);
        engine
            .park_idle_session(&mut s_b, ParkReason::IdleTurnEnd, &cancel_false)
            .unwrap();
        assert_eq!(engine.warm_idle_len(), 1);

        let warm_t0 = Instant::now();
        engine
            .reset_for_request(&mut s_b, prompt_t2_strip.len(), Some(decode_steps), true)
            .unwrap();
        let r_warm = ExecutorOps::restore_prefix(&mut engine, &mut s_b, &prompt_t2_strip).unwrap();
        assert_eq!(r_warm, prompt_t1.len());
        let rep_warm = ExecutorOps::prefix_report(&engine).expect("warm report");
        assert_eq!(rep_warm.tier.source, PrefixSource::Device);
        ExecutorOps::prefill(&mut engine, &mut s_b, &prompt_t2_strip[r_warm..]).unwrap();
        let mut g_warm = greedy_gen(&bundle, decode_steps);
        let first_warm = ExecutorOps::decode(&mut engine, &mut s_b, &mut g_warm).unwrap();
        let warm_skip_ttft_ms = warm_t0.elapsed().as_secs_f64() * 1_000.0;
        let mut got_warm = first_warm.tokens;
        while got_warm.len() < decode_steps as usize {
            let b = ExecutorOps::decode(&mut engine, &mut s_b, &mut g_warm).unwrap();
            got_warm.extend_from_slice(&b.tokens);
            if b.finish.is_some() {
                break;
            }
        }
        assert_eq!(
            got_warm, ref_t2_strip,
            "warm skip_blocks <think>-strip parity"
        );

        // 4. Force physical VRAM eviction of Session B so TurnPreThink blocks materialize & spill
        //    to Samsung 990 PRO NVMe, then measure cold NVMe TurnPreThink restore TTFT + Root
        //    sibling restore TTFT while Session A is active & decoding!
        let mat_evict_t0 = Instant::now();
        engine
            .park_idle_session(&mut s_b, ParkReason::MemoryPressure, &cancel_false)
            .unwrap();
        let mat_evict_ms = mat_evict_t0.elapsed().as_secs_f64() * 1_000.0;
        assert_eq!(engine.pool_free_cells(), ceiling);
        let snap_spilled = tel.snapshot();
        assert!(
            snap_spilled.parked_blocks_nvme > 0,
            "long-context TurnPreThink blocks must spill to NVMe: {snap_spilled:?}"
        );

        // Start Session A decoding, interleave Session B cold NVMe TurnPreThink restore + decode.
        engine
            .reset_for_request(&mut s_a, prompt_a.len(), Some(sibling_decode_steps), false)
            .unwrap();
        ExecutorOps::prefill(&mut engine, &mut s_a, &prompt_a).unwrap();
        let mut g_a_conc = greedy_gen(&bundle, sibling_decode_steps);
        let mut got_a_conc = Vec::new();
        for _ in 0..8 {
            let b = ExecutorOps::decode(&mut engine, &mut s_a, &mut g_a_conc).unwrap();
            got_a_conc.extend_from_slice(&b.tokens);
        }

        let nvme_t0 = Instant::now();
        engine
            .reset_for_request(&mut s_b, prompt_t2_strip.len(), Some(decode_steps), true)
            .unwrap();
        let r_nvme = ExecutorOps::restore_prefix(&mut engine, &mut s_b, &prompt_t2_strip).unwrap();
        let nvme_restore_only_ms = nvme_t0.elapsed().as_secs_f64() * 1_000.0;
        assert_eq!(r_nvme, prompt_t1.len());
        let rep_nvme = ExecutorOps::prefix_report(&engine).expect("nvme report");
        assert_eq!(rep_nvme.tier.source, PrefixSource::Disk);
        ExecutorOps::prefill(&mut engine, &mut s_b, &prompt_t2_strip[r_nvme..]).unwrap();
        let mut g_nvme = greedy_gen(&bundle, decode_steps);
        let mut got_nvme = Vec::new();
        let mut itl_post_restore_ms = Vec::new();
        let mut nvme_tpt_ttft_ms = 0.0f64;
        while got_nvme.len() < decode_steps as usize {
            let step_t0 = Instant::now();
            let batches = ExecutorOps::decode_window(
                &mut engine,
                &mut [&mut s_a, &mut s_b],
                &mut [&mut g_a_conc, &mut g_nvme],
            )
            .expect("concurrent decode_window after R5 NVMe restore");
            let step_ms = step_t0.elapsed().as_secs_f64() * 1_000.0;
            if got_nvme.is_empty() {
                nvme_tpt_ttft_ms = nvme_t0.elapsed().as_secs_f64() * 1_000.0;
            } else {
                itl_post_restore_ms.push(step_ms);
            }
            got_a_conc.extend_from_slice(&batches[0].as_ref().expect("row A").tokens);
            got_nvme.extend_from_slice(&batches[1].as_ref().expect("row B").tokens);
        }
        while got_a_conc.len() < sibling_decode_steps as usize {
            let b = ExecutorOps::decode(&mut engine, &mut s_a, &mut g_a_conc).unwrap();
            got_a_conc.extend_from_slice(&b.tokens);
            if b.finish.is_some() {
                break;
            }
        }
        assert_eq!(got_nvme, ref_t2_strip, "cold NVMe TurnPreThink parity");
        assert_eq!(got_a_conc, ref_a, "concurrent Session A exact parity");

        engine
            .park_idle_session(&mut s_b, ParkReason::Cancelled, &AtomicBool::new(true))
            .unwrap();
        engine
            .park_idle_session(&mut s_a, ParkReason::Cancelled, &AtomicBool::new(true))
            .unwrap();

        // 5. Root sibling cold NVMe restore TTFT + exact parity.
        let root_t0 = Instant::now();
        engine
            .reset_for_request(&mut s_b, prompt_root_sib.len(), Some(decode_steps), true)
            .unwrap();
        let r_root = ExecutorOps::restore_prefix(&mut engine, &mut s_b, &prompt_root_sib).unwrap();
        assert_eq!(r_root, root.len());
        ExecutorOps::prefill(&mut engine, &mut s_b, &prompt_root_sib[r_root..]).unwrap();
        let mut g_root = greedy_gen(&bundle, decode_steps);
        let first_root = ExecutorOps::decode(&mut engine, &mut s_b, &mut g_root).unwrap();
        let root_nvme_ttft_ms = root_t0.elapsed().as_secs_f64() * 1_000.0;
        let mut got_root = first_root.tokens;
        while got_root.len() < decode_steps as usize {
            let b = ExecutorOps::decode(&mut engine, &mut s_b, &mut g_root).unwrap();
            got_root.extend_from_slice(&b.tokens);
            if b.finish.is_some() {
                break;
            }
        }
        assert_eq!(got_root, ref_root_sib, "Root sibling exact parity");
        engine
            .park_idle_session(&mut s_b, ParkReason::Cancelled, &AtomicBool::new(true))
            .unwrap();
        assert_eq!(engine.pool_free_cells(), ceiling);

        let final_vram_free = engine
            .step_ref()
            .device_ref()
            .free_device_bytes()
            .expect("final free VRAM");
        let vram_drift_mib =
            baseline_vram_free.abs_diff(final_vram_free) as f64 / (1024.0 * 1024.0);
        assert!(
            vram_drift_mib <= 16.0,
            "VRAM free drift {vram_drift_mib:.2} MiB exceeds 16 MiB bound"
        );

        let snap = tel.snapshot();
        let report = serde_json::json!({
            "ctx_tokens": ctx_tokens,
            "root_tokens": root_tokens,
            "ceiling_cells": ceiling,
            "cold_ttft_ms": cold_ttft_ms,
            "warm_skip_ttft_ms": warm_skip_ttft_ms,
            "warm_skip_speedup": cold_ttft_ms / warm_skip_ttft_ms.max(0.001),
            "nvme_restore_only_ms": nvme_restore_only_ms,
            "nvme_tpt_ttft_ms": nvme_tpt_ttft_ms,
            "nvme_tpt_speedup": cold_ttft_ms / nvme_tpt_ttft_ms.max(0.001),
            "root_nvme_ttft_ms": root_nvme_ttft_ms,
            "root_save_ms": root_save_ms,
            "tpt_defer_save_ms": tpt_defer_save_ms,
            "mat_evict_ms": mat_evict_ms,
            "itl_baseline_p50_ms": percentile_ms(&itl_baseline_ms, 50.0),
            "itl_baseline_p99_ms": percentile_ms(&itl_baseline_ms, 99.0),
            "itl_dual_window_p50_ms": percentile_ms(&itl_post_restore_ms, 50.0),
            "itl_dual_window_p99_ms": percentile_ms(&itl_post_restore_ms, 99.0),
            "parked_blocks_nvme": snap.parked_blocks_nvme,
            "restore_count_nvme": snap.restore_count_nvme,
            "block_dedup_reused_total": snap.block_dedup_reused_total,
            "anchor_hits_root": snap.anchor_hits_root,
            "anchor_hits_turn_pre_think": snap.anchor_hits_turn_pre_think,
            "vram_drift_mib": vram_drift_mib,
        });
        if let Ok(out_path) = std::env::var("FIFI_RAON_R5_REPORT_JSON") {
            std::fs::write(&out_path, serde_json::to_string_pretty(&report).unwrap())
                .expect("write R5 JSON report");
        }
        eprintln!(
            "=== Raon-1 R5 Long-Context PASS (ctx={ctx_tokens}, root={root_tokens}) ===\n{}",
            serde_json::to_string_pretty(&report).unwrap()
        );

        engine.step_mut().clear_park_anchors_for_test();
        let _ = std::fs::remove_dir_all(&spill_dir);
    }

    #[test]
    #[ignore = "needs RAON_Q4_KM and an RTX 3090-class CUDA device; run with --ignored"]
    fn cuda_raon1_r5_above_watermark_auto_eviction_pressure_qual() {
        use crate::sched::job::PrefixSource;
        use std::time::Instant;

        let path = PathBuf::from(
            std::env::var("RAON_Q4_KM").expect("RAON_Q4_KM names the Raon-1 Q4_K_M GGUF file"),
        );
        assert!(
            device_present("cuda_raon1_r5_above_watermark_auto_eviction_pressure_qual"),
            "needs a CUDA device"
        );
        let ctx_tokens: usize = std::env::var("FIFI_RAON_R5_PRESSURE_CTX_TOKENS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(8_192);
        let root_tokens = 2_048usize.min(ctx_tokens / 2);
        // Tight ceiling so `ctx_tokens` occupies ~90-98.5% of the pool (>= 85% Auto high watermark),
        // exercising automatic IdleTurnEnd reclamation rather than warm_idle retention.
        let ceiling = (ctx_tokens + 1_024 + 256).div_ceil(1_024) * 1_024;
        let decode_steps = 8u32;
        let cancel_false = AtomicBool::new(false);

        let bundle =
            crate::tokenizer::gguf::bundle_from_gguf_for(&path, crate::family::RAON1_PROTOCOL)
                .expect("load Raon-1 tokenizer from GGUF");
        let eos = bundle.eos_token_ids().to_vec();
        let vocab = usize::try_from(bundle.vocab_size()).expect("vocab fits usize");
        let text_identity = *bundle.identity();

        let spill_dir = std::env::var("FIFI_RAON_R5_PRESSURE_NVME_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|_| temp_spill_dir("r5-pressure"));
        std::fs::create_dir_all(&spill_dir).expect("create r5 pressure spill dir");

        let model = Raon1Device::load_pooled(&path, Some(ceiling), &mut |_| {})
            .expect("load_pooled Raon-1 R5 pressure");
        let header = model.weights_header().clone();
        let pos_enc = model.position_encoding();
        let shape = model.snapshot_shape();

        let park_cfg = SessionParkConfig {
            session_park: true,
            park_mode: Some(SessionParkMode::Auto),
            semantic_anchors: true,
            max_entries: 8,
            gdn_budget_bytes: 512 * 1024 * 1024,
            park_budget_bytes: 16 * 147_456,
            nvme_dir: Some(spill_dir.clone()),
            nvme_max_bytes: Some(4 * 1024 * 1024 * 1024),
            ..SessionParkConfig::default()
        };
        let park = {
            let io = model.shortlist_io();
            let (state, _) = model.step_state();
            Some(
                SessionParkStore::from_step_state_config(
                    io.ctx,
                    state,
                    &header,
                    &text_identity,
                    &pos_enc,
                    park_cfg,
                )
                .expect("open R5 pressure SessionParkStore"),
            )
        };
        let (mut engine, mut s1) = finish_pooled_step_host(
            model,
            eos,
            vocab,
            CHUNK,
            2,
            false,
            shape,
            StoreLimits {
                roots: 0,
                entries: 0,
            },
            None,
            park,
        )
        .expect("build Raon-1 R5 pressure engine");
        let tel = ExecutorOps::session_park_telemetry_arc(&engine).expect("r5 pressure tel");

        let root = make_prompt(19, root_tokens + 1);
        let mut prompt_t1 = root.clone();
        prompt_t1.extend_from_slice(&make_prompt(37, ctx_tokens - root_tokens));
        let mut prompt_t2_strip = prompt_t1.clone();
        prompt_t2_strip.extend_from_slice(&make_prompt(53, 64));

        // Matched-chunk cold golden before R5 pressure cycles.
        let ref_t2_strip = run_solo_greedy(
            &mut engine,
            &mut s1,
            &bundle,
            &[
                &root,
                &prompt_t1[root.len()..],
                &prompt_t2_strip[prompt_t1.len()..],
            ],
            decode_steps,
        );
        engine.step_mut().clear_park_anchors_for_test();
        assert_eq!(engine.pool_free_cells(), ceiling);
        let baseline_free_vram = engine
            .step_ref()
            .device_ref()
            .free_device_bytes()
            .expect("baseline free VRAM");

        // Cycle 1: above-watermark (>= 85%) prefill + Root + TurnPreThink + decode + IdleTurnEnd.
        // Auto must automatically reclaim VRAM on IdleTurnEnd (warm_idle_len() == 0,
        // pool_free_cells() == ceiling) while preserving durable Root + TurnPreThink on NVMe.
        engine
            .reset_for_request(&mut s1, prompt_t1.len(), Some(decode_steps), true)
            .unwrap();
        let alloc_pct = (ceiling - engine.pool_free_cells()) * 100 / ceiling;
        assert!(
            alloc_pct >= 85,
            "pressure test must operate above 85% watermark; got {alloc_pct}%"
        );
        ExecutorOps::prefill(&mut engine, &mut s1, &root).unwrap();
        assert!(
            engine
                .save_semantic_anchor(&s1, &root, AnchorKind::Root, &cancel_false)
                .unwrap()
        );
        ExecutorOps::prefill(&mut engine, &mut s1, &prompt_t1[root.len()..]).unwrap();
        assert!(
            engine
                .save_semantic_anchor(&s1, &prompt_t1, AnchorKind::TurnPreThink, &cancel_false)
                .unwrap()
        );
        let _ = decode_exact_steps(&mut engine, &mut s1, &bundle, 4);
        let vram_live = engine
            .step_ref()
            .device_ref()
            .free_device_bytes()
            .expect("live free VRAM");
        let evict_t0 = Instant::now();
        engine
            .park_idle_session(&mut s1, ParkReason::IdleTurnEnd, &cancel_false)
            .unwrap();
        let auto_evict_ms = evict_t0.elapsed().as_secs_f64() * 1_000.0;

        assert_eq!(
            engine.warm_idle_len(),
            0,
            "above-watermark IdleTurnEnd under Auto must physically evict instead of stashing warm"
        );
        assert_eq!(engine.pool_free_cells(), ceiling);
        let vram_after_evict = engine
            .step_ref()
            .device_ref()
            .free_device_bytes()
            .expect("post-evict free VRAM");
        let reclaimed_mib = vram_after_evict.saturating_sub(vram_live) as f64 / (1024.0 * 1024.0);
        assert!(
            reclaimed_mib >= 48.0,
            "above-watermark IdleTurnEnd must physically return >= 48 MiB VRAM; got {reclaimed_mib:.2} MiB"
        );
        let snap_evict = tel.snapshot();
        assert!(snap_evict.parked_blocks_nvme > 0);

        // Repeat 2 cold NVMe <think>-strip restore + above-watermark auto-evict cycles and verify
        // exact greedy parity, CUDA Graph recapture, and zero VRAM drift across cycles.
        let mut restore_ttfts_ms = Vec::new();
        for cycle in 1..=2usize {
            let t0 = Instant::now();
            engine
                .reset_for_request(&mut s1, prompt_t2_strip.len(), Some(decode_steps), true)
                .unwrap();
            let restored =
                ExecutorOps::restore_prefix(&mut engine, &mut s1, &prompt_t2_strip).unwrap();
            assert_eq!(
                restored,
                prompt_t1.len(),
                "cycle {cycle}: above-watermark evicted TurnPreThink must restore from NVMe"
            );
            let rep = ExecutorOps::prefix_report(&engine).expect("pressure prefix report");
            assert_eq!(rep.tier.source, PrefixSource::Disk);
            ExecutorOps::prefill(&mut engine, &mut s1, &prompt_t2_strip[restored..]).unwrap();
            let mut g = greedy_gen(&bundle, decode_steps);
            let first = ExecutorOps::decode(&mut engine, &mut s1, &mut g).unwrap();
            restore_ttfts_ms.push(t0.elapsed().as_secs_f64() * 1_000.0);
            let mut got = first.tokens;
            while got.len() < decode_steps as usize {
                let b = ExecutorOps::decode(&mut engine, &mut s1, &mut g).unwrap();
                got.extend_from_slice(&b.tokens);
                if b.finish.is_some() {
                    break;
                }
            }
            assert_eq!(
                got, ref_t2_strip,
                "cycle {cycle}: cold NVMe restore after above-watermark eviction must match golden"
            );
            assert!(
                engine.step_ref().device_ref().token_step_replayed(),
                "cycle {cycle}: freshly restored part must recapture and replay CUDA graphs"
            );
            engine
                .park_idle_session(&mut s1, ParkReason::IdleTurnEnd, &cancel_false)
                .unwrap();
            assert_eq!(engine.warm_idle_len(), 0);
            assert_eq!(engine.pool_free_cells(), ceiling);
        }

        let final_free_vram = engine
            .step_ref()
            .device_ref()
            .free_device_bytes()
            .expect("final free VRAM");
        let vram_drift_mib =
            baseline_free_vram.abs_diff(final_free_vram) as f64 / (1024.0 * 1024.0);
        assert!(
            vram_drift_mib <= 16.0,
            "above-watermark cycle VRAM drift {vram_drift_mib:.2} MiB exceeds 16 MiB"
        );

        let snap_final = tel.snapshot();
        eprintln!(
            "raon1 r5 above-watermark pressure PASS (ctx={ctx_tokens}, alloc={alloc_pct}%): reclaimed_mib={reclaimed_mib:.2} auto_evict_ms={auto_evict_ms:.1} cycle1_ttft_ms={:.1} cycle2_ttft_ms={:.1} nvme_parked={} nvme_restored={} vram_drift_mib={vram_drift_mib:.2}",
            restore_ttfts_ms[0],
            restore_ttfts_ms[1],
            snap_final.parked_blocks_nvme,
            snap_final.restore_count_nvme,
        );

        engine.step_mut().clear_park_anchors_for_test();
        let _ = std::fs::remove_dir_all(&spill_dir);
    }

    #[test]
    #[ignore = "needs RAON_Q4_KM and an RTX 3090-class CUDA device; run with --ignored"]
    fn cuda_raon1_r5_semantic_anchors_think_strip_fork_exact_logits_and_pressure() {
        use crate::tokenizer::{PromptMessage, Role, Thinking};

        let path = PathBuf::from(
            std::env::var("RAON_Q4_KM").expect("RAON_Q4_KM names the Raon-1 Q4_K_M GGUF file"),
        );
        assert!(
            device_present(
                "cuda_raon1_r5_semantic_anchors_think_strip_fork_exact_logits_and_pressure"
            ),
            "needs a CUDA device"
        );
        let bundle =
            crate::tokenizer::gguf::bundle_from_gguf_for(&path, crate::family::RAON1_PROTOCOL)
                .expect("load Raon-1 tokenizer from GGUF");
        let eos = bundle.eos_token_ids().to_vec();
        let vocab = usize::try_from(bundle.vocab_size()).expect("vocab fits usize");
        let text_identity = *bundle.identity();

        let msg = |role: Role, content: &str| PromptMessage {
            role,
            content: Some(content.to_owned()),
            reasoning_content: None,
            name: None,
            tool_call_id: None,
            tool_calls: Vec::new(),
        };

        // Build real RAON1_PROTOCOL thinking prompts (>512-token system prompt so Root and
        // TurnPreThink both span multiple 128-token single-plane MLA blocks).
        let sys_text = (0..42)
            .map(|i| {
                format!(
                    "Subsystem invariant #{i}: verify DeltaNet recurrent matrices, single-plane MLA cache rows, and exact greedy token parity across reasoning boundaries. "
                )
            })
            .collect::<String>();
        let u1_text = "Summarize the exact storage layout for 128-token single-plane MLA blocks and 18-layer DeltaNet anchors in two sentences.";
        let u2_text = "Now list the three eviction priorities under memory pressure.";
        let u3_fork_a =
            "Branch A: explain how warm-skip rewind zeroes rows from full_blocks*128 onward.";
        let u3_fork_b = "Branch B: explain how cold NVMe promotion restores CRC32C-verified single-plane blocks.";
        let u3_fork_c =
            "Branch C: explain how bounded anchor eviction keeps Root and Fork milestones alive.";
        let u_pressure = (0..18)
            .map(|i| {
                format!("Cold pressure probe #{i}: check CellPool reclamation without leaks. ")
            })
            .collect::<String>();

        let msgs_t1 = vec![msg(Role::System, &sys_text), msg(Role::User, u1_text)];
        let (prompt_t1, b_t1) = bundle
            .encode_prompt_with_boundary(&msgs_t1, &[], Thinking::On)
            .expect("encode Turn 1 thinking prompt");
        let root_t1 = b_t1.root.expect("Turn 1 must have Root boundary");
        let tip_t1 = b_t1.tip.expect("Turn 1 must have TurnPreThink boundary");
        assert!(root_t1 >= 256, "Root must span >=2 blocks: {root_t1}");
        assert!(
            tip_t1 > root_t1,
            "Tip must follow Root: {tip_t1} > {root_t1}"
        );

        // Ceiling = 6144 cells (6 x 1024-cell granules); 2048-cell turns fit 2 concurrent forks
        // while a 3072-cell cold request forces physical eviction to Samsung 990 PRO NVMe.
        let ceiling = 6_144usize;
        let model = Raon1Device::load_pooled(&path, Some(ceiling), &mut |_| {})
            .expect("load_pooled Raon-1");
        let header = model.weights_header().clone();
        let pos_enc = model.position_encoding();
        let shape = model.snapshot_shape();

        // Confirm default-off contract on Raon when env vars are unset.
        {
            let io = model.shortlist_io();
            let (state, _) = model.step_state();
            assert!(
                SessionParkStore::from_step_state_env(
                    io.ctx,
                    state,
                    &header,
                    &text_identity,
                    &pos_enc,
                )
                .unwrap()
                .is_none(),
                "Raon SessionParkStore must remain default-off when env is unset"
            );
        }

        let spill_dir = temp_spill_dir("r5-gate");
        // Budget fits 4 Raon anchors (~197 MiB <= 220 MiB) so committing a 5th anchor exercises
        // bounded gdn_budget_bytes eviction while protecting Root & promoted Fork milestones.
        let park_cfg = SessionParkConfig {
            session_park: true,
            park_mode: Some(SessionParkMode::Auto),
            semantic_anchors: true,
            max_entries: 4,
            max_anchors_per_lineage: 2,
            gdn_budget_bytes: 220 * 1024 * 1024,
            // Force most 147,456-byte single-plane MLA blocks to spill to Samsung 990 PRO NVMe.
            park_budget_bytes: 4 * 147_456,
            nvme_dir: Some(spill_dir.clone()),
            nvme_max_bytes: Some(256 * 1024 * 1024),
            ..SessionParkConfig::default()
        };
        let park = {
            let io = model.shortlist_io();
            let (state, _) = model.step_state();
            Some(
                SessionParkStore::from_step_state_config(
                    io.ctx,
                    state,
                    &header,
                    &text_identity,
                    &pos_enc,
                    park_cfg,
                )
                .expect("open R5 SessionParkStore"),
            )
        };
        let (mut engine, mut s_main) = finish_pooled_step_host(
            model,
            eos,
            vocab,
            CHUNK,
            4,
            false,
            shape,
            StoreLimits {
                roots: 0,
                entries: 0,
            },
            None,
            park,
        )
        .expect("build pooled R5 Raon-1 engine");

        assert!(ExecutorOps::session_parking_armed(&engine));
        assert!(ExecutorOps::semantic_anchors_armed(&engine));
        let decode_steps = 8u32;
        let cancel_false = AtomicBool::new(false);

        let run_solo_golden =
            |eng: &mut PooledSessions<PooledStepHost<Raon1Device>>,
             sess: &mut PooledSession<<Raon1Device as PooledDeviceStep>::Part>,
             prompt: &[u32],
             boundaries: &[usize]|
             -> (Vec<u32>, Vec<f32>) {
                eng.reset_for_request(sess, prompt.len(), Some(decode_steps), false)
                    .unwrap();
                let mut cursor = 0usize;
                for &b in boundaries {
                    if b > cursor && b < prompt.len() {
                        ExecutorOps::prefill(eng, sess, &prompt[cursor..b]).unwrap();
                        cursor = b;
                    }
                }
                ExecutorOps::prefill(eng, sess, &prompt[cursor..]).unwrap();
                let mut g = greedy_gen(&bundle, decode_steps);
                let mut out = Vec::new();
                while out.len() < decode_steps as usize {
                    let b = ExecutorOps::decode(eng, sess, &mut g).unwrap();
                    out.extend_from_slice(&b.tokens);
                    if b.finish.is_some() {
                        break;
                    }
                }
                assert_eq!(out.len(), decode_steps as usize);
                let logits = eng
                    .final_pending_logits_for_test(sess)
                    .expect("solo golden continuation logits");
                eng.park_idle_session(sess, ParkReason::Cancelled, &AtomicBool::new(true))
                    .unwrap();
                (out, logits)
            };

        let assert_bit_identical_logits = |got: &[f32], want: &[f32], label: &str| {
            assert_eq!(got.len(), want.len(), "{label}: vocab length mismatch");
            let first_diff = got
                .iter()
                .zip(want.iter())
                .enumerate()
                .find(|(_, (a, b))| a.to_bits() != b.to_bits());
            assert!(
                first_diff.is_none(),
                "{label}: continuation logits not bit-identical; first diff={first_diff:?}"
            );
        };

        // Construct Turn 2 (<think>-stripped Turn 1 assistant answer) and two diverging Turn 3
        // forks (Fork A & Fork B) sharing Turn 2's TurnPreThink milestone.
        let a1_clean = "Single-plane MLA stores 128-token blocks per layer alongside 18-layer DeltaNet snapshots.";
        let a2_clean =
            "Eviction retires PostDecode first, then leaf TurnPreThink, protecting Fork and Root.";

        let msgs_t2 = vec![
            msg(Role::System, &sys_text),
            msg(Role::User, u1_text),
            msg(Role::Assistant, a1_clean),
            msg(Role::User, u2_text),
        ];
        let (prompt_t2, b_t2) = bundle
            .encode_prompt_with_boundary(&msgs_t2, &[], Thinking::On)
            .expect("encode Turn 2 prompt");
        let tip_t2 = b_t2.tip.expect("Turn 2 must have TurnPreThink boundary");
        assert!(
            prompt_t2.starts_with(&prompt_t1[..tip_t1]),
            "RAON1_PROTOCOL Turn 2 must preserve Turn 1 pre-think prefix up to tip_t1={tip_t1}"
        );
        assert_ne!(
            &prompt_t2[..prompt_t1.len()],
            prompt_t1.as_slice(),
            "Turn 2 must diverge after tip_t1 due to <think>-stripped assistant message"
        );

        let msgs_fork_a = vec![
            msg(Role::System, &sys_text),
            msg(Role::User, u1_text),
            msg(Role::Assistant, a1_clean),
            msg(Role::User, u2_text),
            msg(Role::Assistant, a2_clean),
            msg(Role::User, u3_fork_a),
        ];
        let (prompt_fork_a, b_fa) = bundle
            .encode_prompt_with_boundary(&msgs_fork_a, &[], Thinking::On)
            .expect("encode Fork A prompt");
        let tip_fa = b_fa.tip.expect("Fork A tip");

        let msgs_fork_b = vec![
            msg(Role::System, &sys_text),
            msg(Role::User, u1_text),
            msg(Role::Assistant, a1_clean),
            msg(Role::User, u2_text),
            msg(Role::Assistant, a2_clean),
            msg(Role::User, u3_fork_b),
        ];
        let (prompt_fork_b, b_fb) = bundle
            .encode_prompt_with_boundary(&msgs_fork_b, &[], Thinking::On)
            .expect("encode Fork B prompt");
        let tip_fb = b_fb.tip.expect("Fork B tip");

        let msgs_fork_c = vec![
            msg(Role::System, &sys_text),
            msg(Role::User, u1_text),
            msg(Role::Assistant, a1_clean),
            msg(Role::User, u2_text),
            msg(Role::Assistant, a2_clean),
            msg(Role::User, u3_fork_c),
        ];
        let (prompt_fork_c, b_fc) = bundle
            .encode_prompt_with_boundary(&msgs_fork_c, &[], Thinking::On)
            .expect("encode Fork C prompt");
        let tip_fc = b_fc.tip.expect("Fork C tip");

        assert!(prompt_fork_a.starts_with(&prompt_t2[..tip_t2]));
        assert!(prompt_fork_b.starts_with(&prompt_t2[..tip_t2]));
        assert!(prompt_fork_c.starts_with(&prompt_t2[..tip_t2]));

        let msgs_pressure = vec![msg(Role::System, &sys_text), msg(Role::User, &u_pressure)];
        let (prompt_pressure, b_p) = bundle
            .encode_prompt_with_boundary(&msgs_pressure, &[], Thinking::On)
            .expect("encode pressure prompt");
        let tip_p = b_p.tip.expect("pressure tip");
        assert!(prompt_pressure.starts_with(&prompt_t1[..root_t1]));

        // 0. Compute fresh-from-token-0 unparked solo goldens (tokens + exact f32::to_bits logits)
        // using identical prefill piece boundaries so GEMM tiling matches the anchored execution
        // path, plus verify monolithic-prefill greedy token parity on Turn 2.
        let (mono_t2_toks, _) = run_solo_golden(&mut engine, &mut s_main, &prompt_t2, &[]);
        let (ref_t2_toks, ref_t2_logits) = run_solo_golden(
            &mut engine,
            &mut s_main,
            &prompt_t2,
            &[root_t1, tip_t1, tip_t2],
        );
        assert_eq!(
            ref_t2_toks, mono_t2_toks,
            "Turn 2 piece-split golden must match monolithic greedy tokens"
        );
        let (ref_fa_toks, ref_fa_logits) = run_solo_golden(
            &mut engine,
            &mut s_main,
            &prompt_fork_a,
            &[root_t1, tip_t1, tip_t2, tip_fa],
        );
        let (ref_fb_toks, ref_fb_logits) = run_solo_golden(
            &mut engine,
            &mut s_main,
            &prompt_fork_b,
            &[root_t1, tip_t1, tip_t2, tip_fb],
        );
        let (ref_fc_toks, ref_fc_logits) = run_solo_golden(
            &mut engine,
            &mut s_main,
            &prompt_fork_c,
            &[root_t1, tip_t1, tip_t2],
        );
        let (ref_p_toks, ref_p_logits) = run_solo_golden(
            &mut engine,
            &mut s_main,
            &prompt_pressure,
            &[root_t1, tip_p],
        );

        engine.step_mut().clear_park_anchors_for_test();
        assert_eq!(engine.pool_free_cells(), ceiling);

        // 1. Turn 1: prefill to Root -> save AnchorKind::Root; prefill to tip_t1 -> save
        // AnchorKind::TurnPreThink (DeferBlocks under Auto); prefill <think>\n suffix & decode
        // (capturing CUDA Graphs), then park warm in VRAM.
        engine
            .reset_for_request(&mut s_main, prompt_t1.len(), Some(decode_steps), true)
            .unwrap();
        ExecutorOps::prefill(&mut engine, &mut s_main, &prompt_t1[..root_t1]).unwrap();
        assert!(
            ExecutorOps::save_semantic_anchor(
                &mut engine,
                &s_main,
                &prompt_t1[..root_t1],
                AnchorKind::Root,
                &cancel_false,
            )
            .unwrap()
        );
        ExecutorOps::prefill(&mut engine, &mut s_main, &prompt_t1[root_t1..tip_t1]).unwrap();
        assert!(
            ExecutorOps::save_semantic_anchor(
                &mut engine,
                &s_main,
                &prompt_t1[..tip_t1],
                AnchorKind::TurnPreThink,
                &cancel_false,
            )
            .unwrap()
        );
        ExecutorOps::prefill(&mut engine, &mut s_main, &prompt_t1[tip_t1..]).unwrap();
        let mut g_t1 = greedy_gen(&bundle, decode_steps);
        for _ in 0..decode_steps {
            let _ = ExecutorOps::decode(&mut engine, &mut s_main, &mut g_t1).unwrap();
        }
        assert!(
            engine.step_ref().device_ref().token_step_replayed(),
            "Turn 1 decode must capture and replay CUDA Graphs"
        );
        engine
            .park_idle_session(&mut s_main, ParkReason::IdleTurnEnd, &cancel_false)
            .unwrap();
        assert_eq!(engine.warm_idle_len(), 1);

        // 2. Turn 2 (<think>-stripped continuation): adopts warm VRAM entry and rewinds to
        // tip_t1 via TurnPreThink warm-skip! Verifies bit-identical logits + 8/8 greedy tokens +
        // CUDA Graph replay, then saves Turn 2's TurnPreThink anchor (DeferBlocks) at tip_t2.
        engine
            .reset_for_request(&mut s_main, prompt_t2.len(), Some(decode_steps), true)
            .unwrap();
        let restored_t2 =
            ExecutorOps::restore_prefix_under(&mut engine, &mut s_main, &prompt_t2, tip_t2)
                .expect("Turn 2 TurnPreThink warm-skip restore");
        assert_eq!(
            restored_t2, tip_t1,
            "Turn 2 must hit Turn 1 TurnPreThink at tip_t1={tip_t1}"
        );
        let tel_t2 = ExecutorOps::session_park_telemetry_arc(&engine)
            .unwrap()
            .snapshot();
        assert!(
            tel_t2.anchor_hits_turn_pre_think >= 1,
            "Turn 2 must increment turn_pre_think hits: {tel_t2:?}"
        );
        ExecutorOps::prefill(&mut engine, &mut s_main, &prompt_t2[restored_t2..tip_t2]).unwrap();
        assert!(
            ExecutorOps::save_semantic_anchor(
                &mut engine,
                &s_main,
                &prompt_t2[..tip_t2],
                AnchorKind::TurnPreThink,
                &cancel_false,
            )
            .unwrap()
        );
        ExecutorOps::prefill(&mut engine, &mut s_main, &prompt_t2[tip_t2..]).unwrap();
        let mut g_t2 = greedy_gen(&bundle, decode_steps);
        let mut got_t2 = Vec::new();
        while got_t2.len() < decode_steps as usize {
            let b = ExecutorOps::decode(&mut engine, &mut s_main, &mut g_t2).unwrap();
            got_t2.extend_from_slice(&b.tokens);
            if b.finish.is_some() {
                break;
            }
        }
        assert_eq!(got_t2, ref_t2_toks, "Turn 2 <think>-stripped greedy tokens");
        assert!(
            engine.step_ref().device_ref().token_step_replayed(),
            "Turn 2 warm-skip rewind must preserve CUDA Graph replay"
        );
        let got_t2_logits = engine
            .final_pending_logits_for_test(&mut s_main)
            .expect("Turn 2 continuation logits");
        assert_bit_identical_logits(&got_t2_logits, &ref_t2_logits, "Turn 2 <think>-stripped");
        engine
            .park_idle_session(&mut s_main, ParkReason::IdleTurnEnd, &cancel_false)
            .unwrap();

        // 3. Concurrent session forks (Fork A & Fork B) branching from Turn 2's tip_t2 milestone!
        // Fork A adopts the warm VRAM slot and saves its TurnPreThink leaf at tip_fa.
        // Fork B triggers materialize_owner_anywhere on Fork A's slot, promotes tip_t2 to
        // AnchorKind::Fork, restores into a separate session slot, and decodes concurrently with
        // Fork A via interleaved decode_window!
        let mut s_fork_b = engine.new_session().expect("Fork B session");
        engine
            .reset_for_request(&mut s_main, prompt_fork_a.len(), Some(decode_steps), true)
            .unwrap();
        let restored_fa =
            ExecutorOps::restore_prefix_under(&mut engine, &mut s_main, &prompt_fork_a, tip_fa)
                .expect("Fork A restore from tip_t2");
        assert_eq!(restored_fa, tip_t2);
        ExecutorOps::prefill(
            &mut engine,
            &mut s_main,
            &prompt_fork_a[restored_fa..tip_fa],
        )
        .unwrap();
        assert!(
            ExecutorOps::save_semantic_anchor(
                &mut engine,
                &s_main,
                &prompt_fork_a[..tip_fa],
                AnchorKind::TurnPreThink,
                &cancel_false,
            )
            .unwrap()
        );
        ExecutorOps::prefill(&mut engine, &mut s_main, &prompt_fork_a[tip_fa..]).unwrap();

        engine
            .reset_for_request(&mut s_fork_b, prompt_fork_b.len(), Some(decode_steps), true)
            .unwrap();
        let restored_fb =
            ExecutorOps::restore_prefix_under(&mut engine, &mut s_fork_b, &prompt_fork_b, tip_fb)
                .expect("Fork B restore from promoted Fork tip_t2");
        assert_eq!(restored_fb, tip_t2);
        let tel_fork = ExecutorOps::session_park_telemetry_arc(&engine)
            .unwrap()
            .snapshot();
        assert!(
            tel_fork.anchor_hits_fork >= 1,
            "Fork B must promote tip_t2 to AnchorKind::Fork and increment anchor_hits_fork: {tel_fork:?}"
        );
        ExecutorOps::prefill(
            &mut engine,
            &mut s_fork_b,
            &prompt_fork_b[restored_fb..tip_fb],
        )
        .unwrap();
        assert!(
            ExecutorOps::save_semantic_anchor(
                &mut engine,
                &s_fork_b,
                &prompt_fork_b[..tip_fb],
                AnchorKind::TurnPreThink,
                &cancel_false,
            )
            .unwrap()
        );
        ExecutorOps::prefill(&mut engine, &mut s_fork_b, &prompt_fork_b[tip_fb..]).unwrap();

        let (mut g_fa, mut g_fb) = (
            greedy_gen(&bundle, decode_steps),
            greedy_gen(&bundle, decode_steps),
        );
        let (mut got_fa, mut got_fb) = (Vec::new(), Vec::new());
        while got_fa.len() < decode_steps as usize || got_fb.len() < decode_steps as usize {
            let batches = ExecutorOps::decode_window(
                &mut engine,
                &mut [&mut s_main, &mut s_fork_b],
                &mut [&mut g_fa, &mut g_fb],
            )
            .expect("Fork A+B concurrent decode_window");
            got_fa.extend_from_slice(&batches[0].as_ref().expect("Fork A row").tokens);
            got_fb.extend_from_slice(&batches[1].as_ref().expect("Fork B row").tokens);
        }
        assert_eq!(got_fa, ref_fa_toks, "Fork A concurrent greedy tokens");
        assert_eq!(got_fb, ref_fb_toks, "Fork B concurrent greedy tokens");
        let got_fa_logits = engine
            .final_pending_logits_for_test(&mut s_main)
            .expect("Fork A logits");
        let got_fb_logits = engine
            .final_pending_logits_for_test(&mut s_fork_b)
            .expect("Fork B logits");
        assert_bit_identical_logits(&got_fa_logits, &ref_fa_logits, "Fork A concurrent");
        assert_bit_identical_logits(&got_fb_logits, &ref_fb_logits, "Fork B concurrent");

        // 4. Pressure, cancellation, reset, bounded anchor eviction, and cold Samsung 990 PRO NVMe
        // restore of BOTH Root (via prompt_pressure) and promoted Fork milestone (via Fork B)!
        engine
            .park_idle_session(&mut s_main, ParkReason::Cancelled, &AtomicBool::new(true))
            .unwrap();
        engine
            .park_idle_session(&mut s_fork_b, ParkReason::IdleTurnEnd, &cancel_false)
            .unwrap();
        // Force physical eviction of warm Fork B by admitting a cold 4096-cell probe, then reset &
        // cancel it so VRAM is completely empty before cold NVMe restores.
        let mut s_evict = engine.new_session().expect("evict session");
        let dummy_big = make_prompt(99, 3_584);
        engine
            .reset_for_request(&mut s_evict, dummy_big.len(), Some(decode_steps), false)
            .unwrap();
        assert_eq!(engine.warm_idle_len(), 0);
        ExecutorOps::reset(&mut engine, &mut s_evict).unwrap();
        engine
            .park_idle_session(&mut s_evict, ParkReason::Cancelled, &AtomicBool::new(true))
            .unwrap();
        assert_eq!(engine.pool_free_cells(), ceiling);

        // Cold NVMe Root restore on prompt_pressure + saving its TurnPreThink exceeds max_entries=4
        // so bounded eviction MUST fire while preserving Root & promoted Fork!
        engine
            .reset_for_request(&mut s_main, prompt_pressure.len(), Some(decode_steps), true)
            .unwrap();
        let restored_p =
            ExecutorOps::restore_prefix_under(&mut engine, &mut s_main, &prompt_pressure, tip_p)
                .expect("cold NVMe Root restore");
        assert_eq!(restored_p, root_t1);
        ExecutorOps::prefill(
            &mut engine,
            &mut s_main,
            &prompt_pressure[restored_p..tip_p],
        )
        .unwrap();
        assert!(
            ExecutorOps::save_semantic_anchor(
                &mut engine,
                &s_main,
                &prompt_pressure[..tip_p],
                AnchorKind::TurnPreThink,
                &cancel_false,
            )
            .unwrap()
        );
        ExecutorOps::prefill(&mut engine, &mut s_main, &prompt_pressure[tip_p..]).unwrap();
        let mut g_p = greedy_gen(&bundle, decode_steps);
        let mut got_p = Vec::new();
        while got_p.len() < decode_steps as usize {
            let b = ExecutorOps::decode(&mut engine, &mut s_main, &mut g_p).unwrap();
            got_p.extend_from_slice(&b.tokens);
            if b.finish.is_some() {
                break;
            }
        }
        assert_eq!(got_p, ref_p_toks, "Cold NVMe Root restore greedy tokens");
        let got_p_logits = engine
            .final_pending_logits_for_test(&mut s_main)
            .expect("Cold NVMe Root logits");
        assert_bit_identical_logits(&got_p_logits, &ref_p_logits, "Cold NVMe Root restore");
        engine
            .park_idle_session(&mut s_main, ParkReason::Cancelled, &AtomicBool::new(true))
            .unwrap();

        // Cold NVMe restore of promoted Fork milestone (tip_t2) for a 3rd subagent branch
        // (Fork C) into a fresh Raon1Part -> must survive bounded eviction, promote from
        // Samsung 990 PRO NVMe, recapture CUDA Graphs, and produce bit-identical Fork C logits!
        let mut s_cold = engine.new_session().expect("cold Fork C session");
        engine
            .reset_for_request(&mut s_cold, prompt_fork_c.len(), Some(decode_steps), true)
            .unwrap();
        let restored_cold_fc =
            ExecutorOps::restore_prefix_under(&mut engine, &mut s_cold, &prompt_fork_c, tip_fc)
                .expect("cold NVMe Fork restore");
        assert_eq!(
            restored_cold_fc, tip_t2,
            "Promoted Fork milestone tip_t2 must survive eviction and restore cold from NVMe"
        );
        ExecutorOps::prefill(&mut engine, &mut s_cold, &prompt_fork_c[restored_cold_fc..]).unwrap();
        let mut g_cold = greedy_gen(&bundle, decode_steps);
        let mut got_cold_fc = Vec::new();
        while got_cold_fc.len() < decode_steps as usize {
            let b = ExecutorOps::decode(&mut engine, &mut s_cold, &mut g_cold).unwrap();
            got_cold_fc.extend_from_slice(&b.tokens);
            if b.finish.is_some() {
                break;
            }
        }
        assert_eq!(
            got_cold_fc, ref_fc_toks,
            "Cold NVMe Fork C restore greedy tokens"
        );
        assert!(
            engine.step_ref().device_ref().token_step_replayed(),
            "Cold NVMe Fork restore must recapture and replay CUDA Graphs"
        );
        let got_cold_logits = engine
            .final_pending_logits_for_test(&mut s_cold)
            .expect("Cold NVMe Fork C logits");
        assert_bit_identical_logits(&got_cold_logits, &ref_fc_logits, "Cold NVMe Fork C restore");

        let tel_final = ExecutorOps::session_park_telemetry_arc(&engine)
            .unwrap()
            .snapshot();
        assert!(tel_final.anchor_hits_root >= 1, "Root hits: {tel_final:?}");
        assert!(
            tel_final.anchor_hits_turn_pre_think >= 1,
            "TurnPreThink hits: {tel_final:?}"
        );
        assert!(tel_final.anchor_hits_fork >= 2, "Fork hits: {tel_final:?}");
        assert!(
            tel_final.restore_count_nvme > 0,
            "Cold NVMe restores: {tel_final:?}"
        );
        assert!(
            tel_final.gdn_anchors_evicted_total > 0,
            "Bounded anchor eviction must fire: {tel_final:?}"
        );
        assert!(
            tel_final.gdn_anchors_bytes <= 220 * 1024 * 1024,
            "GDN anchor memory must stay within 220 MiB cap: {tel_final:?}"
        );

        engine
            .park_idle_session(&mut s_cold, ParkReason::Cancelled, &AtomicBool::new(true))
            .unwrap();
        assert_eq!(engine.pool_free_cells(), ceiling);

        eprintln!(
            "raon1 r5 gate PASS: root_toks={} tip_t1={} tip_t2={} hits_root={} hits_pre_think={} hits_fork={} nvme_restores={} gdn_bytes_mib={:.2} gdn_evicted={} graph_replayed={} free_cells={}/{}",
            root_t1,
            tip_t1,
            tip_t2,
            tel_final.anchor_hits_root,
            tel_final.anchor_hits_turn_pre_think,
            tel_final.anchor_hits_fork,
            tel_final.restore_count_nvme,
            tel_final.gdn_anchors_bytes as f64 / (1024.0 * 1024.0),
            tel_final.gdn_anchors_evicted_total,
            engine.step_ref().device_ref().token_step_replayed(),
            engine.pool_free_cells(),
            ceiling,
        );

        engine.step_mut().clear_park_anchors_for_test();
        let _ = std::fs::remove_dir_all(&spill_dir);
    }
}
