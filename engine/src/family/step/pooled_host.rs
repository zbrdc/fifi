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
    /// Short family label printed in pooled-session log lines.
    const LABEL: &'static str;

    /// Whether this loaded device can host more than one session.
    fn check_sessions(&self) -> Result<(), EngError> {
        Ok(())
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
}

/// Shared [`PartHost`] + [`ExecutorOps`] + [`DiskOwner`] adapter over any [`PooledDeviceStep`].
pub(crate) struct PooledStepHost<D: PooledDeviceStep> {
    stepper: DeviceStepper<D>,
    eos: Arc<[u32]>,
    sampler_vocab: usize,
    prefill_piece: usize,
    prefix: PrefixStore<StateSnapshot, ()>,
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
}

impl<D: PooledDeviceStep> DiskOwner for PooledStepHost<D> {
    type Snapshot = StateSnapshot;
    type Path = ();
    type Family<'a>
        = StateFamily<'a, ()>
    where
        Self: 'a;
    type Restore = ();

    fn disk_ref(&self) -> Option<&HostStoreDisk> {
        self.disk.as_ref()
    }

    fn disk_mut(&mut self) -> Option<&mut HostStoreDisk> {
        self.disk.as_mut()
    }

    fn disk_parts(&mut self, _restore: Option<()>) -> Option<DiskParts<'_, StateFamily<'_, ()>>> {
        let longest = self.stepper.device().ceiling_cells();
        let disk = self.disk.as_mut()?;
        Some(DiskParts {
            disk,
            family: StateFamily::new(&self.shape, longest),
            store: &mut self.prefix,
        })
    }

    fn restore_path(&self) {}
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
            let mut out = self
                .prefix
                .catalog_for_path_with_bytes(&(), |snap| (None, snap.payload_bytes()));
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
        let saved = st.save_prefix_budgeted(&mut slot, key, (), fed, kind, budget, || {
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
        let mut slot = std::mem::take(&mut self.prefix);
        let covered = st.restore_prefix(&mut slot, prompt, (), |saved| {
            let fed = saved.fed();
            self.stepper.device_mut().import_snapshot(saved)?;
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

    fn prefix_store_match_len(&self, prompt: &[u32]) -> usize {
        self.prefix.longest_candidate_len(prompt, &()).unwrap_or(0)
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
            return Ok(false);
        }
        let dev = self.stepper.device();
        let (Some((state, stream)), Some(io)) = (dev.step_state(), dev.shortlist_io()) else {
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
                _ => Ok(0),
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
        let mut slot = std::mem::take(&mut self.prefix);
        let mut started: Option<AsyncSnapshotImport> = None;
        let covered = st.restore_prefix(&mut slot, prompt, (), |saved| {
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
fn finish_pooled_step_host<D: PooledDeviceStep>(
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
}
