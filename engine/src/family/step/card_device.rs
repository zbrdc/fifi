//! Shared resident CUDA card device adapter (`CardDevice`, `CardStep`) and recipe-driven GGUF
//! `LoopStep` serving helpers (`PooledSessions` + `SerialDecode` + `SessionPark` +
//! `HostStoreDisk`).
//!
//! Previously lived inside `family::step::loop_step::serve` and `family::step::loop_step::step`.
//! Placing the shared `CardDevice` and `LoopStep` helpers under `family::step` provides one
//! authoritative card-serving seam for any model targeting `LoopStep` in its layer recipe.
//! Model-specific startup and precision policy stay in each family module.

use std::sync::Arc;

use crate::EngError;
use crate::family::{
    mem::resource_ledger::{PooledKvBackingSummary, ResourceLedger, ResourceOwnerId, VmmAdmission},
    project::Projector,
    sampler::Sampler,
    session::{Kept, StoreLimits},
    step::dense_blocks::DenseWeightRegistry,
    step::expert_store::CompactedExpertStore,
    step::loop_shape::RopePlan,
    step::loop_step::step::{LoopPart, LoopPrefixPath, LoopStep},
    step::pooled_host::PooledDeviceStep,
    step::progressive_kv::StepProgressiveKvCoordinator,
    step::state::{SnapshotShape, StateSnapshot},
    step::state_disk::DiskPlan,
    step::stepper::{DeviceStep, DeviceStepper, ShortlistIo, WholeStackExpertResidency},
};
use crate::weights::GgufWeights;

pub(crate) fn embed_table_keep_free(gguf: &GgufWeights, include_table: bool) -> (u64, u64) {
    let dev = crate::family::mem::DEVICE;
    let table = include_table
        .then(|| gguf.header().tensor("token_embd.weight"))
        .flatten()
        .filter(|t| crate::kernels::cuda::resident::embed::EmbedTable::gathers(t.ggml_type()))
        .map_or(0, |t| t.byte_len());
    (
        dev.runtime_overhead_floor
            .max(dev.embedding_table_reserve)
            .saturating_add(table),
        table,
    )
}

pub(crate) fn open_card_disk(
    step: &LoopStep<'static>,
    prefix_limits: StoreLimits,
    plan: &DiskPlan,
    shared: Option<&(
        crate::family::kv_disk::Resolved,
        std::sync::Arc<crate::family::kv_disk::SharedDiskBudget>,
    )>,
    rope: &RopePlan,
    shape: &SnapshotShape,
) -> Option<crate::family::kv_disk::HostStoreDisk> {
    crate::family::session_park::open_card_disk(
        prefix_limits,
        &plan.identity,
        step.dormant_recall(),
        shape,
        &plan.resolved,
        shared,
        plan.origin,
        &step.numeric_path(),
        step.can_batch_window(),
        &crate::family::step::layout::PositionEncoding::rotary(
            rope.dims,
            rope.freq_base,
            rope.factor,
            rope.original_context,
            [
                rope.sections[0] as u32,
                rope.sections[1] as u32,
                rope.sections[2] as u32,
            ],
            None,
        ),
    )
}

macro_rules! fwd_field {
    ($field:ident => $(fn $name:ident(&mut self $(, $arg:ident : $ty:ty)*) -> $ret:ty;)*) => {
        $(fn $name(&mut self $(, $arg: $ty)*) -> $ret { self.$field.$name($($arg),*) })*
    };
    (ref $field:ident => $(fn $name:ident(&self $(, $arg:ident : $ty:ty)*) -> $ret:ty;)*) => {
        $(fn $name(&self $(, $arg: $ty)*) -> $ret { self.$field.$name($($arg),*) })*
    };
}

/// The model side of one session: the card step over the leaked load and the file's embedding
/// table. With no device table resident, it feeds the rows from the host.
pub(crate) struct CardDevice {
    pub(crate) step: LoopStep<'static>,
    gguf: Arc<GgufWeights>,
    embd: crate::family::project::gguf::GgufMatrix,
    projector: crate::family::project::gguf::GgufProjector,
    _dense_blocks: Option<DenseWeightRegistry>,
}

impl CardDevice {
    pub(crate) fn new_for_shape(
        mut step: LoopStep<'static>,
        file: &Arc<GgufWeights>,
        vocab: usize,
        hidden: usize,
        extra_reserve: u64,
    ) -> Result<Self, EngError> {
        // With the table on the device a greedy step picks its token there and the host reads
        // eight bytes; without it the host gathers the row and reads the logits. A model whose
        // lookup carries a parameter-free RMSNorm (`NormedEmbedding`) keeps the host-gather
        // path so the norm runs on every lookup; the device table would bypass it.
        if step.supports_device_embedding()
            && let Some(table) = crate::family::step::tail::device_table_with_reserve(
                step.context(),
                file,
                "token_embd.weight",
                (vocab, hidden),
                extra_reserve,
            )?
        {
            step.set_embedding(table)?;
        }
        Ok(Self {
            step,
            gguf: Arc::clone(file),
            embd: crate::family::project::gguf::GgufMatrix::new(
                file.header(),
                "token_embd.weight",
                vocab,
                hidden,
            )?,
            projector: crate::family::project::gguf::GgufProjector::new(Arc::clone(file)),
            _dense_blocks: None,
        })
    }

    pub(crate) fn with_dense_blocks(mut self, dense_blocks: Option<DenseWeightRegistry>) -> Self {
        self._dense_blocks = dense_blocks;
        self
    }

    /// Gathers the embedding rows of `tokens` on the host. This method also applies the model's
    /// parameter-free embedding RMSNorm for a step that has one.
    fn embed_rows(&mut self, tokens: &[u32]) -> Result<Vec<f32>, EngError> {
        let mut rows = self.projector.rows(&self.embd, tokens)?;
        if let Some(eps) = self.step.embed_norm_eps() {
            let hidden = rows.len() / tokens.len().max(1);
            super::embed_norm::norm_embed_rows(&mut rows, hidden, eps);
        }
        let (streams, has_gated, _) = self.step.stream_shape();
        super::embed_norm::expand_embed_streams(
            rows,
            tokens.len(),
            if has_gated { streams } else { 1 },
        )
    }

    /// The rows of a window. Every token passes through one multi-row trunk pass (`prefill`, the
    /// production pooled trunk). Each row's head is read through the decode head (`head_of_row`),
    /// not the batched heads a production pooled window draws
    /// ([`PooledDeviceStep::step_parts_drawn`]). One token takes the served decode. The
    /// window-parity sweep feeds this.
    #[cfg(all(test, feature = "native-cuda"))]
    pub(crate) fn window_rows(
        &mut self,
        tokens: &[u32],
        pos: usize,
    ) -> Result<Vec<Vec<f32>>, EngError> {
        if tokens.len() < 2 {
            return Ok(vec![self.logits(tokens[0], pos)?]);
        }
        self.after_decode_sync()?;
        let rows = self.embed_rows(tokens)?;
        self.step.note_dormant_tokens(pos, tokens)?;
        if self.step.stream_shape().2 {
            self.step.prefill_with_ngram_tokens(&rows, tokens, pos)?;
        } else {
            self.step.prefill(&rows, pos)?;
        }
        let io = self.step.shortlist_io();
        let mut out = Vec::with_capacity(tokens.len());
        for row in 0..tokens.len() {
            self.step.head_of_row(row)?;
            out.push(crate::family::step::tail::read_logits_range(
                io.stream, io.logits, io.vocab,
            )?);
        }
        self.after_decode_sync()?;
        Ok(out)
    }

    /// The logits rows the last pooled window pass left, one per part in order. The pooled
    /// window-parity arm reads them after [`PooledDeviceStep::step_parts_drawn`].
    #[cfg(all(test, feature = "native-cuda"))]
    pub(crate) fn window_logits_rows(&self, rows: usize) -> Result<Vec<Vec<f32>>, EngError> {
        self.step.window_logits_rows(rows)
    }
}

/// The served stepper over [`CardDevice`]: shared position/generation/failure tracking.
pub(crate) type CardStep = DeviceStepper<CardDevice>;

impl CardStep {
    /// The logits row the last step left on the device.
    #[cfg(test)]
    pub(crate) fn last_logits(&self) -> Result<Vec<u8>, EngError> {
        let logits = self.device().step.logits_row();
        let mut bytes = vec![0u8; logits.bytes()];
        logits.read_at(self.device().step.stream(), 0, &mut bytes)?;
        Ok(bytes)
    }

    /// Whether a greedy token of this stepper is picked on the device.
    #[cfg(test)]
    pub(crate) fn picks_on_device(&self) -> bool {
        self.device().step.takes_tokens()
    }

    /// Whether the on-device greedy token step replayed its CUDA graph.
    #[cfg(test)]
    pub(crate) fn token_step_replayed(&self) -> bool {
        self.device().step.token_step_replayed()
    }

    /// Underlying [`LoopStep`] for CUDA device tests exercising snapshot/part APIs directly.
    #[cfg(test)]
    pub(crate) fn loop_step(&self) -> &LoopStep<'static> {
        &self.device().step
    }

    /// Mutable underlying [`LoopStep`] for CUDA device tests exercising snapshot/part APIs directly.
    #[cfg(test)]
    pub(crate) fn loop_step_mut(&mut self) -> &mut LoopStep<'static> {
        &mut self.device_mut().step
    }
}

impl PooledDeviceStep for CardDevice {
    type Part = LoopPart;
    type PrefixPath = LoopPrefixPath;
    const LABEL: &'static str = "card cuda";

    fn prefix_path(&self) -> LoopPrefixPath {
        self.step.prefix_path()
    }

    fn check_sessions(&self) -> Result<(), EngError> {
        self.step.check_sessions()
    }

    fn funded_sessions(&self) -> Option<usize> {
        self.step.funded_sessions()
    }

    fn context_cells(&self) -> usize {
        self.step.cache_rows()
    }

    fn ceiling_cells(&self) -> usize {
        self.step.ceiling_cells()
    }

    fn trained_ceiling_cells(&self) -> usize {
        self.step.trained_ceiling_cells()
    }

    fn invalidate_part_graphs(part: &mut LoopPart) {
        part.invalidate_graphs();
    }

    fn assess_reclaim_for_demand(
        &self,
        deficit_bytes: u64,
        protected_commitments: u64,
        prefill_active: bool,
    ) -> crate::family::mem::moe_evict::ReclaimDisposition {
        self.step
            .assess_reclaim_for_demand(deficit_bytes, protected_commitments, prefill_active)
    }

    fn would_restore_on_slack(&self, slack_bytes: u64, prefill_active: bool) -> bool {
        self.step
            .would_restore_on_slack(slack_bytes, prefill_active)
    }

    fn open_progressive_kv_from_env(
        &self,
    ) -> Result<Option<StepProgressiveKvCoordinator>, EngError> {
        self.step.open_progressive_kv_from_env(self.gguf.header())
    }

    fn set_progressive_kv_ceiling(&mut self, target_tokens: usize) -> Result<(), EngError> {
        self.step.set_progressive_kv_ceiling(target_tokens)
    }

    fn vocab_rows(&self) -> usize {
        self.step.vocab()
    }

    fn new_part(&mut self, cells: usize) -> Result<LoopPart, EngError> {
        self.step.new_part(cells)
    }

    fn swap_part(&mut self, part: &mut LoopPart) {
        self.step.swap_part(part);
    }

    fn check_dormant_latch(&self) -> Result<(), EngError> {
        self.step.check_dormant_latch()
    }

    fn swap_part_checked(&mut self, part: &mut LoopPart) -> Result<(), EngError> {
        self.step.swap_part_checked(part)
    }

    fn grow_part(&mut self, part: &mut LoopPart, cells: usize) -> Result<(), EngError> {
        self.step.grow_part(part, cells)
    }

    fn shrink_part(&mut self, part: &mut LoopPart, cells: usize) -> Result<u64, EngError> {
        self.step.shrink_linear_part(part, cells)
    }

    fn shrink_resident_kv(&mut self, cells: usize, populated: usize) -> Result<u64, EngError> {
        self.step.shrink_linear_resident(cells, populated)
    }

    fn part_cells(part: &LoopPart) -> usize {
        part.cells()
    }

    fn part_fed(part: &LoopPart) -> usize {
        part.fed()
    }

    fn part_cursor_mut(part: &mut LoopPart) -> (&mut usize, &mut bool) {
        (&mut part.fed, &mut part.failed)
    }

    fn part_bytes_at(&self, cells: usize) -> u64 {
        self.step.part_bytes_at(cells)
    }

    fn part_category_backed_bytes(part: &LoopPart) -> Option<(u64, u64, u64)> {
        part.category_backed_bytes()
    }

    fn part_category_occupied_bytes(
        part: &LoopPart,
        materialized_rows: usize,
    ) -> Option<(u64, u64)> {
        part.category_occupied_bytes(materialized_rows)
    }

    fn resident_category_backed_bytes(&self) -> Option<(u64, u64, u64)> {
        self.step.resident_category_backed_bytes()
    }

    fn resident_category_occupied_bytes(&self, materialized_rows: usize) -> Option<(u64, u64)> {
        self.step
            .resident_category_occupied_bytes(materialized_rows)
    }

    fn free_device_bytes(&self) -> Option<u64> {
        self.step.free_device_bytes()
    }

    fn total_device_bytes(&self) -> Option<u64> {
        self.step.total_device_bytes()
    }

    fn kv_backing_summary(&self) -> Option<PooledKvBackingSummary> {
        Some(self.step.kv_backing_summary())
    }

    fn for_each_resident_cow_block(&self, f: &mut dyn FnMut(u32)) {
        self.step.for_each_active_cow_block(f);
    }

    fn for_each_part_cow_block(&self, part: &LoopPart, f: &mut dyn FnMut(u32)) {
        crate::family::step::loop_step::step::LoopStep::for_each_part_cow_block(part, f);
    }

    fn owned_kv_backing_summary(
        &self,
        active_blocks: &[u32],
        dormant_blocks: &[u32],
    ) -> Option<PooledKvBackingSummary> {
        Some(
            self.step
                .owned_kv_backing_summary(active_blocks, dormant_blocks),
        )
    }

    fn cow_pool_block_headroom(&self) -> Option<(usize, usize, usize)> {
        self.step.cow_pool_block_headroom()
    }

    fn vmm_kv_telemetry_input(
        &self,
        total_parts: usize,
        reclaimable_parts: usize,
        logical_parts_ceiling: usize,
    ) -> Option<crate::family::mem::resource_ledger::PooledKvVmmTelemetryInput> {
        self.step
            .vmm_kv_telemetry_input(total_parts, reclaimable_parts, logical_parts_ceiling)
    }

    fn contract_vmm_backing(
        &mut self,
        target_tokens: usize,
        live_parts: &mut [&mut Self::Part],
    ) -> Result<u64, EngError> {
        self.step.contract_vmm_backing(target_tokens, live_parts)
    }

    fn expert_residency_vram(&self) -> (u64, u64, usize) {
        self.step.expert_residency_vram()
    }

    fn run_expert_residency_op(
        &mut self,
        op: crate::family::step::progressive_kv::ExpertResidencyOp<'_>,
    ) -> Result<crate::family::step::progressive_kv::ExpertResidencyOpResult, (Vec<u32>, EngError)>
    {
        self.step.run_expert_residency_op(op)
    }

    fn sync_for_reclaim(&mut self) -> Result<(), EngError> {
        self.step.sync_for_reclaim()
    }

    fn snapshot_shape(&self) -> SnapshotShape {
        self.step.snapshot_shape()
    }

    fn snapshot_bytes(&self, fed: usize) -> Result<usize, EngError> {
        self.step.snapshot_bytes(fed)
    }

    fn ensure_async_h2d_ready(&self) -> Result<bool, EngError> {
        self.step.ensure_async_h2d_ready()
    }

    fn begin_part_h2d_restore(
        &self,
        part: &LoopPart,
        snap: &StateSnapshot,
    ) -> Result<crate::family::step::state::AsyncSnapshotImport, EngError> {
        self.step.begin_part_h2d_restore(part, snap)
    }

    fn step_part_h2d_restore(
        &self,
        part: &mut LoopPart,
        imp: &mut crate::family::step::state::AsyncSnapshotImport,
        max_chunks: usize,
        blocking: bool,
    ) -> Result<bool, EngError> {
        self.step
            .step_part_h2d_restore(part, imp, max_chunks, blocking)
    }

    fn abort_part_h2d_restore(
        &self,
        part: &mut LoopPart,
        imp: &mut crate::family::step::state::AsyncSnapshotImport,
    ) {
        self.step.abort_part_h2d_restore(part, imp);
    }

    fn batched(&self) -> bool {
        self.step.can_batch_window()
    }

    fn parts_can_batch_together(&self, parts: &[&LoopPart], includes_active: bool) -> bool {
        self.step.parts_share_forward_steer(parts, includes_active)
    }

    fn direct_window_rows(&self) -> usize {
        self.step.direct_window_rows()
    }

    fn has_hot_resident_state(&self) -> bool {
        self.step.has_hot_resident_state()
    }

    fn publish_prefix_tokens(&mut self, tokens: &[u32]) {
        self.step.publish_cow_prefix(tokens);
    }

    fn set_cow_tenant_scope(&mut self, scope: Option<&str>) {
        self.step.set_cow_tenant_scope(scope);
    }

    fn default_session_park_mode(&self) -> crate::family::session_park::SessionParkMode {
        self.step.default_session_park_mode()
    }

    fn open_session_park(
        &self,
        kv_cache: Option<&crate::family::kv_disk::Resolved>,
        header: &crate::weights::GgufHeader,
        text_identity: &crate::tokenizer::TokenizerIdentity,
        position_encoding: &crate::family::step::layout::PositionEncoding,
    ) -> Result<crate::family::session_park::OpenedSessionPark, EngError> {
        if self.step.is_single_plane_kv() {
            return match (self.step_state(), self.shortlist_io()) {
                (Some((state, _)), Some(io)) => {
                    crate::family::session_park::SessionParkStore::from_step_state_env_with_kv_cache(
                        io.ctx,
                        state,
                        header,
                        text_identity,
                        position_encoding,
                        self.default_session_park_mode(),
                        kv_cache,
                    )
                }
                _ => Ok((None, None)),
            };
        }
        self.step.open_session_park(kv_cache)
    }

    fn save_mixed_semantic_anchor(
        &mut self,
        park: &mut crate::family::session_park::SessionParkStore,
        key: &[u32],
        kind: crate::family::session_park::AnchorKind,
        cancel: &std::sync::atomic::AtomicBool,
    ) -> Result<bool, EngError> {
        self.step.save_cow_park_anchor(park, key, kind, cancel)
    }

    fn restore_mixed_semantic_anchor(
        &mut self,
        park: &mut crate::family::session_park::SessionParkStore,
        prompt: &[u32],
        limit: usize,
    ) -> Result<usize, EngError> {
        self.step.restore_cow_park_anchor(park, prompt, limit)
    }

    fn step_parts_drawn(
        &mut self,
        parts: &mut [&mut LoopPart],
        tokens: &[u32],
        samplers: &[&Sampler],
        sampler_vocab: usize,
    ) -> Result<Vec<u32>, EngError> {
        let embed_norm_eps = self.step.embed_norm_eps();
        let (embd, proj) = (&self.embd, &mut self.projector);
        self.step
            .step_parts_drawn(parts, tokens, samplers, sampler_vocab, |toks| {
                let mut rows = proj.rows(embd, toks)?;
                if let Some(eps) = embed_norm_eps {
                    let hidden = rows.len() / toks.len().max(1);
                    super::embed_norm::norm_embed_rows(&mut rows, hidden, eps);
                }
                Ok(rows)
            })
    }
}

impl DeviceStep for CardDevice {
    fn accounting_slot(&self) -> Option<crate::family::mem::accounting_report::AccountingSlot> {
        Some(self.step.accounting_slot())
    }

    fn publish_accounting(&self) -> bool {
        self.step.publish_accounting_if_dirty()
    }

    fn apply_cassette_op(
        &mut self,
        op: &crate::family::step::cassette::CassetteSelectOp,
    ) -> crate::family::step::cassette::CassetteApplyOutcome {
        self.step.apply_cassette_op(op)
    }

    const OPERATION: &'static str = "lineage_logits";

    fn prefill_rows(&self) -> Option<usize> {
        Some(self.step.prefill_rows().max(1))
    }

    fn resolve_forward_steer_effort(
        &self,
        effort: Option<crate::tokenizer::ReasoningEffort>,
    ) -> Result<Option<(f32, bool)>, EngError> {
        self.step.resolve_forward_steer_effort(effort)
    }

    fn set_forward_steer_effort(
        &mut self,
        effort: Option<crate::tokenizer::ReasoningEffort>,
    ) -> Result<(), EngError> {
        self.step.set_forward_steer_effort(effort)
    }

    fn feed_rows(&mut self, tokens: &[u32], pos: usize) -> Result<(), EngError> {
        let mut cursor = pos;
        let use_device_embed = self.step.takes_token_chunks();
        for chunk in tokens.chunks(self.step.prefill_rows().max(1)) {
            if use_device_embed {
                self.step.prefill_tokens(chunk, cursor)?;
            } else {
                let rows = self.embed_rows(chunk)?;
                self.step.note_dormant_tokens(cursor, chunk)?;
                if self.step.stream_shape().2 {
                    self.step.prefill_with_ngram_tokens(&rows, chunk, cursor)?;
                } else {
                    self.step.prefill(&rows, cursor)?;
                }
            }
            cursor = cursor.saturating_add(chunk.len());
        }
        Ok(())
    }

    fn supports_embed_rows(&self) -> bool {
        !self.step.stream_shape().2 && !self.step.dormant_recall()
    }

    /// Feeds precomputed, already-normalized `[n_rows, hidden]` embedding rows starting at `pos`
    /// without running the output head or applying `embed_norm_eps`.
    fn feed_embed_rows(
        &mut self,
        rows: &[f32],
        row_width: usize,
        pos: usize,
    ) -> Result<(), EngError> {
        let total = validate_card_embed_rows(
            Self::OPERATION,
            self.supports_embed_rows(),
            self.step.hidden(),
            self.step.cache_rows(),
            rows,
            row_width,
            pos,
        )?;
        if total == 0 {
            return Ok(());
        }
        let chunk_elems = self
            .step
            .prefill_rows()
            .max(1)
            .checked_mul(row_width)
            .ok_or_else(|| {
                EngError::BadRequest(format!(
                    "{}: chunk size overflow in feed_embed_rows",
                    Self::OPERATION
                ))
            })?;
        let (streams, has_gated, _) = self.step.stream_shape();
        let expand = has_gated && streams > 1;
        let mut cursor = pos;
        for chunk in rows.chunks(chunk_elems) {
            let n = chunk.len() / row_width;
            if expand {
                let expanded = super::embed_norm::expand_embed_streams(chunk.to_vec(), n, streams)?;
                self.step.prefill_no_head(&expanded, cursor)?;
            } else {
                self.step.prefill_no_head(chunk, cursor)?;
            }
            cursor = cursor.saturating_add(n);
        }
        Ok(())
    }

    fn decode_to_logits(&mut self, token: u32, pos: usize) -> Result<(), EngError> {
        let row = self.embed_rows(&[token])?;
        self.step.note_dormant_tokens(pos, &[token])?;
        if self.step.stream_shape().2 {
            self.step.decode_with_ngram_token(&row, pos, token)
        } else {
            self.step.decode(&row, pos)
        }
    }

    fn layer_visit_report(&self) -> Option<crate::sched::job::LayerVisitReport> {
        self.step.layer_visit_report()
    }

    fn compact_batch_size(&self) -> usize {
        if self.step.is_exact_or_traced() {
            1
        } else {
            self.step.prefill_piece_rows().unwrap_or(1).max(1)
        }
    }

    fn compact_rows_batch(
        &mut self,
        inputs: &[u32],
        selected: &[u32],
        pos: usize,
        sampler_vocab: usize,
    ) -> Result<Option<Vec<crate::family::scoring::CompactRow>>, EngError> {
        let piece = self.compact_batch_size();
        let (_, has_gated, has_ngram) = self.step.stream_shape();
        if piece <= 1 || inputs.len() < 2 || has_gated || has_ngram {
            return Ok(None);
        }
        let mut cursor = pos;
        let mut out = Vec::with_capacity(inputs.len());
        for (in_chunk, sel_chunk) in inputs.chunks(piece).zip(selected.chunks(piece)) {
            if in_chunk.len() == 1 {
                self.decode_to_logits(in_chunk[0], cursor)?;
                let io = self.step.shortlist_io();
                out.push(crate::family::step::stepper::compact_row_from_device_range(
                    io.ctx,
                    io.stream,
                    io.logits,
                    io.vocab,
                    sampler_vocab,
                    sel_chunk[0],
                )?);
            } else {
                let rows = self.embed_rows(in_chunk)?;
                self.step.note_dormant_tokens(cursor, in_chunk)?;
                out.extend(self.step.prefill_compact_rows(
                    &rows,
                    cursor,
                    sel_chunk,
                    sampler_vocab,
                )?);
            }
            cursor = cursor.saturating_add(in_chunk.len());
        }
        Ok(Some(out))
    }

    fn shortlist_io(&self) -> Option<ShortlistIo<'_>> {
        Some(self.step.shortlist_io())
    }
    fn step_state(
        &self,
    ) -> Option<(
        &crate::family::step::state::State,
        &crate::kernels::cuda::DeviceStream,
    )> {
        self.step.step_state_if_hot()
    }
    fn after_state_import(&mut self) {
        self.step.after_state_import();
    }
    fn supports_full_snapshot(&self) -> bool {
        self.step.supports_full_snapshot()
    }
    fn full_snapshot_shape(&self) -> Option<SnapshotShape> {
        self.supports_full_snapshot()
            .then(|| self.step.snapshot_shape())
    }
    fn warm_kept_from_snapshot(&self, snap: &StateSnapshot) -> Result<Kept, EngError> {
        self.step.warm_kept_from_snapshot(snap)
    }
    fn export_snapshot(&self, rows: usize) -> Result<Option<StateSnapshot>, EngError> {
        self.step.export_snapshot(rows).map(Some)
    }
    fn import_snapshot(&mut self, snap: &StateSnapshot) -> Result<(), EngError> {
        self.step.import_snapshot(snap, None)
    }
    fn import_snapshot_with_tokens(
        &mut self,
        snap: &StateSnapshot,
        tokens: Option<&[u32]>,
    ) -> Result<(), EngError> {
        self.step.import_snapshot(snap, tokens)
    }
    fn dormant_report(&self) -> Option<crate::sched::job::DormantReport> {
        self.step.dormant_production_report()
    }
    fn moe_heat_report(&self) -> Option<crate::family::mem::moe_heat::MoeHeatReport> {
        self.step.moe_heat_report()
    }
    fn moe_heat_counts(&self) -> Option<crate::family::mem::moe_heat::MoeHeatCountsSnapshot> {
        self.step.moe_heat_counts()
    }
    fn moe_evict_report(&self) -> Option<crate::family::mem::moe_evict::MoeEvictReport> {
        self.step.moe_evict_report()
    }
    fn numerical_terms(&self) -> Option<crate::family::execution_identity::NumericalTerms> {
        use crate::family::execution_identity::{
            push_cuda_delta_switches, push_cuda_gemm_switches,
        };
        let weights = self.gguf.sampled_identity()?;
        let spec = self.step.resolved_spec();
        let mut switches = Vec::with_capacity(6);
        push_cuda_gemm_switches(&mut switches, self.step.context());
        if self.step.is_single_plane_kv() {
            switches.push(format!(
                "mla_unabsorbed_fast={}",
                crate::kernels::cuda::resident::block_ops::mla_unabsorbed_fast_enabled()
            ));
        }
        let mut unproven = Vec::new();
        if spec.delta_slots > 0
            && spec.recurrent_kind == crate::family::step::layout::RecurrentKind::DeltaNet
        {
            push_cuda_delta_switches(&mut switches, &mut unproven);
        }
        let mut terms = self.step.snapshot_shape().numerical_terms(
            weights,
            self.step.numeric_path(),
            crate::family::step::snapshot::StepEncoding::Cuda {
                rope_digest: spec.rope_digest,
            },
            switches,
        );
        terms.unproven = unproven;
        Some(terms)
    }

    fn kv_dtype_label(&self) -> Option<String> {
        Some(self.step.kv_format_label().to_owned())
    }
    fn kv_transform(&self) -> crate::family::kv_format::KvTransformMeta {
        self.step.kv_transform()
    }
    fn after_decode_sync(&self) -> Result<(), EngError> {
        self.step.finish_moe_evict_mailbox_if_armed()
    }
    fwd_field!(step =>
        fn decode_token(&mut self, token: u32, pos: usize, sampler_vocab: usize) -> Result<u32, EngError>;
        fn reset(&mut self) -> Result<(), EngError>;
        fn reset_running(&mut self) -> Result<(), EngError>;
        fn put_back(&mut self, kept: &Kept) -> Result<(), EngError>;
    );
    fwd_field!(ref step =>
        fn takes_tokens(&self) -> bool;
        fn kept_bytes(&self) -> u64;
        fn keep(&self, rows: usize) -> Result<Kept, EngError>;
        fn existing_resource_ledger(&self) -> Option<VmmAdmission>;
        fn adopt_prebound_state(&self, ledger: &Arc<ResourceLedger>, owner: ResourceOwnerId) -> ();
        fn adopt_initial_ledger(&self, ledger: &Arc<ResourceLedger>) -> ();
        fn bind_accounting_ledger(&self, ledger: &Arc<ResourceLedger>) -> ();
        fn compacted_expert_store(&self) -> Option<&CompactedExpertStore>;
        fn whole_stack_host_mapped_experts(&self) -> Option<WholeStackExpertResidency>;
    );
    fn dormant_executor(&self) -> Option<&crate::family::step::dormant_exec::StepDormantExecutor> {
        self.step.dormant_executor()
    }
}

/// Time a fixed-length autoregressive continuation, not teacher-forced rows.
/// Run each policy in a fresh process and compare receipts. Exclude load, prefill,
/// capture, the first host pick, hashing and the final logits download.
#[cfg(test)]
pub(crate) fn check_greedy_replay(
    name: &str,
    path: &std::path::Path,
    open: impl FnOnce(usize) -> Result<CardStep, EngError>,
) -> Result<(), EngError> {
    use crate::family::session::TokenStepper;
    use crate::kernels::cuda::{device_present, record_device_test_passed};
    use sha2::{Digest, Sha256};

    const WARM: usize = 8;
    const STEPS: usize = 64;
    assert!(device_present(name));
    let n: usize = std::env::var("LINEAGE_STEP_PROMPT").map_or(512, |v| v.parse().unwrap());
    // Stay in one decode bucket from warm-up through the final pick.
    assert!(matches!(n, 512 | 2048 | 8192));
    let bundle = crate::tokenizer::gguf::bundle_from_lone_gguf(path)?;
    let vocab = bundle.vocab_size() as usize;
    let ids = bundle
        .tokenizer()
        .encode("A cache holds recent reads. Explain how reusing a row saves memory traffic. ")?;
    let prompt: Vec<_> = ids.iter().copied().cycle().take(n).collect();
    let (&pending, prefix) = prompt.split_last().unwrap();
    let mut card = open(n + WARM + STEPS)?;
    assert!(card.picks_on_device());
    let fingerprint = |card: &CardStep| -> Result<_, EngError> {
        let logits = card.last_logits()?;
        let row = &logits[..vocab * 4];
        assert!(
            row.as_chunks::<4>()
                .0
                .iter()
                .all(|&b| f32::from_le_bytes(b).is_finite())
        );
        Ok(Sha256::digest(row))
    };
    let mut generate = || -> Result<_, EngError> {
        let mut sampler = Sampler::greedy();
        let mut token = pending;
        let mut drawn = [0u32; WARM + STEPS];
        card.feed_rows(prefix)?;
        // Compare the same input on both cards before a different pick can feed back.
        let prefill = fingerprint(&card)?;
        eprintln!("PREFILL_REPLAY rows={} logits={prefill:x}", prefix.len());
        for id in &mut drawn[..WARM] {
            token = card.next_token(token, &mut sampler, vocab)?;
            *id = token;
        }
        assert!(card.token_step_replayed());
        let start = std::time::Instant::now();
        for id in &mut drawn[WARM..] {
            token = card.next_token(token, &mut sampler, vocab)?;
            *id = token;
        }
        let ns = start.elapsed().as_nanos();
        assert!(card.token_step_replayed());
        assert!(drawn.iter().all(|&id| (id as usize) < vocab));
        let tokens = Sha256::digest(drawn.map(u32::to_le_bytes).as_flattened());
        let scores = fingerprint(&card)?;
        eprintln!(
            "GREEDY_REPLAY prompt={n} warm={WARM} steps={STEPS} ns={ns} tokens={tokens:x} logits={scores:x}"
        );
        card.reset()?;
        Ok((prefill, drawn, scores))
    };
    let before_reset = generate()?;
    assert!(
        before_reset == generate()?,
        "reset changed prefill or the continuation"
    );
    record_device_test_passed(name);
    Ok(())
}

fn validate_card_embed_rows(
    operation: &str,
    supports: bool,
    hidden: usize,
    cache_rows: usize,
    rows: &[f32],
    row_width: usize,
    pos: usize,
) -> Result<usize, EngError> {
    if !supports {
        return Err(EngError::BadRequest(format!(
            "{operation}: precomputed embedding row feeds are not supported"
        )));
    }
    if row_width == 0 || row_width != hidden {
        return Err(EngError::BadRequest(format!(
            "{operation}: embed row width {row_width} does not match hidden {hidden}"
        )));
    }
    if !rows.len().is_multiple_of(row_width) {
        return Err(EngError::BadRequest(format!(
            "{operation}: embed_rows length {} is not a multiple of hidden {hidden}",
            rows.len()
        )));
    }
    if rows.is_empty() {
        return Ok(0);
    }
    if let Some((idx, &val)) = rows.iter().enumerate().find(|(_, v)| !v.is_finite()) {
        return Err(EngError::BadRequest(format!(
            "{operation}: embed_rows contains non-finite value {val} at element {idx}"
        )));
    }
    let total = rows.len() / row_width;
    let end = pos.checked_add(total).ok_or_else(|| {
        EngError::BadRequest(format!("{operation}: position overflow in feed_embed_rows"))
    })?;
    if end > cache_rows {
        return Err(EngError::BadRequest(format!(
            "{operation}: feed range {pos}..{end} exceeds cache_rows {cache_rows}"
        )));
    }
    Ok(total)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validate_card_embed_rows_checks_capability_geometry_finiteness_and_bounds() {
        let op = CardDevice::OPERATION;
        assert!(matches!(
            validate_card_embed_rows(op, false, 4, 8, &[0.0; 4], 4, 0),
            Err(EngError::BadRequest(msg)) if msg.contains("not supported")
        ));
        assert!(matches!(
            validate_card_embed_rows(op, true, 4, 8, &[0.0; 4], 0, 0),
            Err(EngError::BadRequest(msg)) if msg.contains("does not match hidden")
        ));
        assert!(matches!(
            validate_card_embed_rows(op, true, 4, 8, &[0.0; 3], 3, 0),
            Err(EngError::BadRequest(msg)) if msg.contains("does not match hidden")
        ));
        assert!(matches!(
            validate_card_embed_rows(op, true, 4, 8, &[0.0; 6], 4, 0),
            Err(EngError::BadRequest(msg)) if msg.contains("not a multiple of hidden")
        ));
        assert_eq!(
            validate_card_embed_rows(op, true, 4, 8, &[], 4, 8).expect("empty allowed"),
            0
        );
        assert!(matches!(
            validate_card_embed_rows(op, true, 4, 8, &[0.0, 1.0, f32::NAN, 0.0], 4, 0),
            Err(EngError::BadRequest(msg)) if msg.contains("non-finite") && msg.contains("element 2")
        ));
        assert!(matches!(
            validate_card_embed_rows(op, true, 4, 8, &[0.0, f32::INFINITY, 0.0, 0.0], 4, 0),
            Err(EngError::BadRequest(msg)) if msg.contains("non-finite") && msg.contains("element 1")
        ));
        assert!(matches!(
            validate_card_embed_rows(op, true, 4, 8, &[0.0; 4], 4, usize::MAX),
            Err(EngError::BadRequest(msg)) if msg.contains("overflow")
        ));
        assert!(matches!(
            validate_card_embed_rows(op, true, 4, 8, &[0.0; 8], 4, 7),
            Err(EngError::BadRequest(msg)) if msg.contains("exceeds cache_rows")
        ));
        assert_eq!(
            validate_card_embed_rows(op, true, 4, 8, &[1.0; 8], 4, 6).expect("exact fit"),
            2
        );
    }
}
