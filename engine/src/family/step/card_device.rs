//! Shared resident CUDA card device adapter (`CardDevice`, `CardStep`), single-engine guard,
//! and recipe-driven GGUF `LoopStep` serving helpers (`PooledSessions` + `SerialDecode` +
//! `SessionPark` + `HostStoreDisk`).
//!
//! Previously lived inside `family::qwen::cuda::serve` and `family::qwen::cuda::step`; placing the
//! shared `CardDevice` and `LoopStep` GGUF serving entry points under `family::step` keeps
//! non-Qwen families (e.g. MiniCPM5) from counting against `qwen_cuda` code budgets and provides
//! one authoritative card-serving seam for any model whose layer recipe targets `LoopStep`.

use std::{
    path::{Path, PathBuf},
    rc::Rc,
    sync::{Arc, atomic::AtomicBool},
    time::Instant,
};

use crate::EngError;
use crate::family::{
    engine_announce::{bounded_context, spawn_planned_engine},
    executor::KEPT_LIMITS,
    hardware_capability::record_refusal,
    kv_format::{
        KvCandidateCapability, KvCapabilityTriad, KvFallbackReason, KvFormat, KvPlanePair,
        KvPrecisionPolicy, KvPrecisionPreset, KvPrecisionResolution, KvQualificationScope,
        KvTransformMeta,
    },
    mem::resource_ledger::{PooledKvBackingSummary, ResourceLedger},
    minicpm::minicpm5::{ARCHITECTURE as MINICPM5_ARCH, MiniCPM5Spec, open_minicpm5_15b_a2b5},
    project::Projector,
    project::cuda::{CudaWeights, served_admission},
    qwen::cuda::step::{
        LoopPart, LoopPrefixPath, LoopStep, MAX_SPLITS, Routing, StepSpec,
        step_pooled_sessions_from_env,
    },
    qwen::sensenova::RopePlan,
    qwen::sensenova::weights::LoopShape,
    sampler::Sampler,
    session::{Kept, StoreLimits},
    session_park::SingleEngineGuard,
    step::dense_blocks::DenseWeightRegistry,
    step::dormant_exec::StepPlanSpec,
    step::expert_store::CompactedExpertStore,
    step::pooled_host::{PooledDeviceStep, finish_pooled_step_host},
    step::prefill_geometry::PrefillGeometry,
    step::progressive_kv::StepProgressiveKvCoordinator,
    step::recipe::{dense_tensors, gate_fuses},
    step::state::{SnapshotShape, StateSnapshot},
    step::state_disk::DiskPlan,
    step::stepper::{DeviceStep, DeviceStepper, ShortlistIo, WholeStackExpertResidency},
    step::{attend, delta},
    yarn_policy::YarnPolicy,
};
use crate::kernels::cuda::CudaContext;
use crate::sched::worker::{Engine, ReadyNote};
use crate::weights::{GgufLimits, GgufWeights};

const MINICPM5_FAMILY: &str = "minicpm5";
/// Measured discrete RTX 3090 (`sm_86`) `Int8G32` context ceiling (`128K` + `512` headroom =
/// `131,584` tokens, where all three needle depths passed parity; `256K` recovered 2/3 while
/// `F16` recovered 3/3 and therefore requires explicit opt-in via `FIFI_STEP_KV_FORMAT=q8`).
const MINICPM5_Q8_QUALIFIED_MAX_CONTEXT: usize = 131_584;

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
/// table (it feeds the rows from the host when no device table is resident).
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
        if step.embed_norm_eps().is_none()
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

    /// Gathers the embedding rows of `tokens` on the host, applying the model's parameter-free
    /// embedding RMSNorm when the step has one.
    fn embed_rows(&mut self, tokens: &[u32]) -> Result<Vec<f32>, EngError> {
        let mut rows = self.projector.rows(&self.embd, tokens)?;
        if let Some(eps) = self.step.embed_norm_eps() {
            let hidden = rows.len() / tokens.len().max(1);
            super::embed_norm::norm_embed_rows(&mut rows, hidden, eps);
        }
        Ok(rows)
    }

    /// The rows of a window: every token through one multi-row trunk pass (`prefill`, the
    /// production pooled trunk), each row's head read through the decode head
    /// (`head_of_row`), not the batched heads a production pooled window draws
    /// ([`PooledDeviceStep::step_parts_drawn`]); one token takes the served decode. The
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
        self.step.prefill(&rows, pos)?;
        let io = self.step.shortlist_io();
        let mut out = Vec::with_capacity(tokens.len());
        for row in 0..tokens.len() {
            self.step.head_of_row(row)?;
            out.push(crate::family::step::tail::read_logits_row(
                io.stream, io.logits, io.vocab,
            )?);
        }
        self.after_decode_sync()?;
        Ok(out)
    }

    /// The logits rows the last pooled window pass left, one per part in order; the pooled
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
        crate::family::qwen::cuda::step::LoopStep::for_each_part_cow_block(part, f);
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

    const OPERATION: &'static str = "lineage_logits";

    fn prefill_rows(&self) -> Option<usize> {
        Some(self.step.prefill_rows().max(1))
    }

    fn feed_rows(&mut self, tokens: &[u32], pos: usize) -> Result<(), EngError> {
        let mut cursor = pos;
        for chunk in tokens.chunks(self.step.prefill_rows().max(1)) {
            let rows = self.embed_rows(chunk)?;
            self.step.note_dormant_tokens(cursor, chunk)?;
            self.step.prefill(&rows, cursor)?;
            cursor = cursor.saturating_add(chunk.len());
        }
        Ok(())
    }

    fn decode_to_logits(&mut self, token: u32, pos: usize) -> Result<(), EngError> {
        let row = self.embed_rows(&[token])?;
        self.step.note_dormant_tokens(pos, &[token])?;
        self.step.decode(&row, pos)
    }

    fn compact_batch_size(&self) -> usize {
        self.step.prefill_piece_rows().unwrap_or(1).max(1)
    }

    fn compact_rows_batch(
        &mut self,
        inputs: &[u32],
        selected: &[u32],
        pos: usize,
        sampler_vocab: usize,
    ) -> Result<Option<Vec<crate::family::scoring::CompactRow>>, EngError> {
        let piece = self.compact_batch_size();
        if piece <= 1 || inputs.len() < 2 {
            return Ok(None);
        }
        let mut cursor = pos;
        let mut out = Vec::with_capacity(inputs.len());
        for (in_chunk, sel_chunk) in inputs.chunks(piece).zip(selected.chunks(piece)) {
            if in_chunk.len() == 1 {
                self.decode_to_logits(in_chunk[0], cursor)?;
                let io = self.step.shortlist_io();
                out.push(crate::family::step::stepper::compact_row_from_device(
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
        self.step.clear_cursor();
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
    fn moe_evict_report(&self) -> Option<crate::family::mem::moe_evict::MoeEvictReport> {
        self.step.moe_evict_report()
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
        fn existing_resource_ledger(&self) -> Option<Arc<ResourceLedger>>;
        fn adopt_initial_ledger(&self, ledger: &Arc<ResourceLedger>) -> ();
        fn bind_accounting_ledger(&self, ledger: &Arc<ResourceLedger>) -> ();
        fn compacted_expert_store(&self) -> Option<&CompactedExpertStore>;
        fn whole_stack_host_mapped_experts(&self) -> Option<WholeStackExpertResidency>;
    );
    fn dormant_executor(&self) -> Option<&crate::family::step::dormant_exec::StepDormantExecutor> {
        self.step.dormant_executor()
    }
}

static CARD_ENGINE_BUILT: AtomicBool = AtomicBool::new(false);

pub(crate) fn acquire_card_guard() -> Result<SingleEngineGuard, EngError> {
    SingleEngineGuard::acquire(
        &CARD_ENGINE_BUILT,
        "engine config: the card step of this lineage builds one engine per process: its weights are leaked for the process lifetime; configure a single entry served by it and restart the process to reload",
    )
}

fn minicpm5_q8_policy_with(
    spec: MiniCPM5Spec,
    cc: Option<(u32, u32)>,
    integrated: bool,
    context_tokens: usize,
    explicit_override: Option<bool>,
) -> Result<(bool, KvPrecisionResolution), EngError> {
    let heads_q = spec.heads as usize;
    let heads_kv = spec.kv_heads as usize;
    let head_dim = spec.head_dim as usize;
    let routed_experts = spec.leading_dense < spec.layers && spec.experts > 0;
    let structural_match = MINICPM5_FAMILY == "minicpm5"
        && MINICPM5_ARCH == "minicpm5_moe"
        && heads_q == 32
        && heads_kv == 2
        && head_dim == 128
        && routed_experts;
    let runnable = crate::family::step::q8_kv_geometry_ok(heads_q, heads_kv, head_dim);
    let discrete_sm86 = !integrated && cc == Some((8, 6));
    let context_ok = context_tokens <= MINICPM5_Q8_QUALIFIED_MAX_CONTEXT;

    let (q8_scope, q8_reason) = if !runnable || !structural_match {
        (
            if runnable {
                KvQualificationScope::QualifiedOptIn
            } else {
                KvQualificationScope::Unsupported
            },
            if runnable {
                KvFallbackReason::MissingQualification
            } else {
                KvFallbackReason::UnsupportedGeometry
            },
        )
    } else if discrete_sm86 && context_ok {
        (
            KvQualificationScope::QualifiedAutomatic,
            KvFallbackReason::None,
        )
    } else {
        (
            KvQualificationScope::QualifiedOptIn,
            KvFallbackReason::MissingQualification,
        )
    };

    let f16_pair = KvPlanePair::uniform(KvFormat::F16, KvTransformMeta::NONE);
    let q8_pair = KvPlanePair::uniform(KvFormat::INT8_G32, KvTransformMeta::NONE);
    let f16_bytes = attend::kv_pair_bytes_per_cell(spec.layers, heads_kv, head_dim, f16_pair)?;
    let q8_bytes = attend::kv_pair_bytes_per_cell(spec.layers, heads_kv, head_dim, q8_pair)?;
    let candidates = [
        KvCandidateCapability {
            pair: f16_pair,
            caps: KvCapabilityTriad {
                can_store: true,
                can_convert_and_consume: true,
                has_native_arithmetic: true,
            },
            qualification: KvQualificationScope::Reference,
            bytes_per_position: f16_bytes,
            perf_rank: 1,
            quality_rank: 0,
            unavailable_reason: KvFallbackReason::None,
        },
        KvCandidateCapability {
            pair: q8_pair,
            caps: KvCapabilityTriad {
                can_store: true,
                can_convert_and_consume: runnable,
                has_native_arithmetic: false,
            },
            qualification: q8_scope,
            bytes_per_position: q8_bytes,
            perf_rank: 0,
            quality_rank: 1,
            unavailable_reason: q8_reason,
        },
    ];
    let resolution = KvPrecisionPolicy::from_preset(KvPrecisionPreset::Balanced).resolve(
        &candidates,
        context_tokens as u64,
        None,
        false,
    )?;
    let q8_default_on = resolution.effective == q8_pair;
    if !q8_default_on && explicit_override.is_none() {
        let refusal = if !runnable {
            format!(
                "{MINICPM5_ARCH}: geometry ({heads_q}/{heads_kv}/{head_dim}) is not supported by Int8G32 step kernels"
            )
        } else if !structural_match {
            format!(
                "{MINICPM5_ARCH}: no Int8G32 KV receipt covers ({heads_q}/{heads_kv}/{head_dim}, routed_experts={routed_experts})"
            )
        } else if !discrete_sm86 {
            let cc_label = cc.map_or_else(
                || "unknown".to_owned(),
                |(maj, min)| format!("sm_{maj}{min}"),
            );
            format!(
                "{MINICPM5_ARCH}: Int8G32 auto-enablement requires measured discrete sm_86 hardware (got {cc_label}, integrated={integrated}); set FIFI_STEP_KV_FORMAT=q8 to opt in"
            )
        } else {
            format!(
                "{MINICPM5_ARCH}: context {context_tokens} exceeds measured sm_86 Int8G32 qualification ceiling {MINICPM5_Q8_QUALIFIED_MAX_CONTEXT}; using F16 Reference (set FIFI_STEP_KV_FORMAT=q8 to opt in)"
            )
        };
        record_refusal("kv.int8_g32", &refusal);
    }
    Ok((q8_default_on, resolution))
}

/// Resolves the explicit `FIFI_STEP_KV_FORMAT` override to the policy boolean.
/// MiniCPM5 step KV serves only uniform f16 (Reference) and int8_g32; any other
/// packed pair is refused rather than silently folded to F16 (U-03, matches the
/// Qwen LoopStep precision policy). `None` (unset) leaves the qualified default.
fn minicpm5_step_kv_override(pair: Option<KvPlanePair>) -> Result<Option<bool>, EngError> {
    let Some(pair) = pair else {
        return Ok(None);
    };
    if pair.k == crate::family::step::layout::KV_INT8_G32
        && pair.v == crate::family::step::layout::KV_INT8_G32
    {
        return Ok(Some(true));
    }
    if pair.k == KvFormat::F16 && pair.v == KvFormat::F16 {
        return Ok(Some(false));
    }
    Err(EngError::BadRequest(format!(
        "FIFI_STEP_KV_FORMAT={} is not supported by the {MINICPM5_ARCH} LoopStep precision policy (supported: f16, q8)",
        pair.canonical_label()
    )))
}

fn minicpm5_q8_policy(
    ctx: &CudaContext,
    spec: MiniCPM5Spec,
    context_tokens: usize,
) -> Result<(bool, KvPrecisionResolution), EngError> {
    let cc = ctx
        .device_attributes_cached()
        .ok()
        .map(|a| a.compute_capability);
    let integrated = crate::kernels::cuda::device_is_integrated_on(ctx.device()).unwrap_or(true);
    // One typed reader. An unrecognized non-empty word is refused here instead of
    // being treated as an unset override; the policy only needs the resolved boolean.
    let raw = crate::env_switch::read_env_opt(
        "FIFI_STEP_KV_FORMAT",
        std::env::var("FIFI_STEP_KV_FORMAT"),
    )
    .map_err(EngError::BadRequest)?;
    let explicit_override = minicpm5_step_kv_override(
        crate::family::step::parse_step_kv_plane_pair(raw.as_deref())?,
    )?;
    minicpm5_q8_policy_with(spec, cc, integrated, context_tokens, explicit_override)
}

fn minicpm5_q8_default_on(
    ctx: &CudaContext,
    spec: MiniCPM5Spec,
    context_tokens: usize,
) -> Result<bool, EngError> {
    let (q8_default_on, _resolution) = minicpm5_q8_policy(ctx, spec, context_tokens)?;
    Ok(q8_default_on)
}

fn minicpm5_step_spec(
    spec: MiniCPM5Spec,
    q8_kv: bool,
    q8_default_on: bool,
) -> Result<StepSpec, EngError> {
    let h = spec.hidden as usize;
    let hq = spec.heads as usize;
    let hkv = spec.kv_heads as usize;
    let hd = spec.head_dim as usize;
    let shape = LoopShape {
        hidden: h,
        feed_forward: spec.moe_inter as usize,
        heads_q: hq,
        heads_kv: hkv,
        head_dim: hd,
        delta_key_heads: 0,
        delta_key_dim: 0,
        delta_value_heads: 0,
        delta_value_dim: 0,
        conv_kernel: 1,
        vocab: spec.vocab as usize,
        context: spec.context as usize,
        eps: spec.rms_eps,
    };
    let layers = crate::family::minicpm::minicpm5::recipe::layers(spec);
    let row_splits = if q8_kv {
        crate::kernels::cuda::resident::attn_decode::AttnSplit::Q8.max_splits
    } else {
        MAX_SPLITS
    };
    let attn_dims = attend::Dims {
        heads: hq,
        kv_heads: hkv,
        head_dim: hd,
        scale: 1.0 / (hd as f32).sqrt(),
        eps: spec.rms_eps,
        rot_dims: hd,
        freq_base: spec.rope_theta,
        row_splits,
    };
    let delta_dims = delta::Dims {
        key_heads: 0,
        key_dim: 0,
        value_heads: 0,
        value_dim: 0,
        conv_kernel: 1,
        conv_dim: 0,
    };
    let rope_policy = YarnPolicy::unscaled(
        MINICPM5_FAMILY,
        hd,
        f64::from(spec.rope_theta),
        spec.context as usize,
    )?;
    let plan_spec = StepPlanSpec::from_parts(
        MINICPM5_FAMILY,
        [0, 0, 0, spec.layers],
        [hq, hkv, hd],
        q8_default_on,
        (
            hd,
            [0, 0, 0, 0],
            spec.rope_theta,
            1.0,
            spec.context as usize,
        ),
    )
    .with_layers_of(&layers)?;
    Ok(StepSpec {
        family: MINICPM5_FAMILY,
        shape,
        routing: Routing {
            pre_scale: 1.0,
            iterations: 1,
            fixed_identity: true,
        },
        layers,
        experts: (spec.leading_dense < spec.layers)
            .then_some((spec.experts as usize, spec.experts_used as usize)),
        gated_shared: false,
        dense_ff: spec.dense_inter as usize,
        shared_ff: spec.shared_inter() as usize,
        has_gate: true,
        delta_dims,
        attn_dims,
        attn_slot_dims: Vec::new(),
        attn_slot_window: Vec::new(),
        inv_freq: rope_policy.inv_freqs_f32(),
        softcap: None,
        embed_norm_eps: None,
        plan_spec,
    })
}

fn minicpm5_kv_plan(
    ctx: &CudaContext,
    spec: MiniCPM5Spec,
    context_tokens: usize,
) -> Result<(u64, StepPlanSpec), EngError> {
    let q8_default_on = minicpm5_q8_default_on(ctx, spec, context_tokens)?;
    let plan = minicpm5_step_spec(spec, false, q8_default_on)?.plan_spec;
    let pair = plan.resolved_kv_pair()?;
    let bytes =
        attend::kv_pair_bytes_per_cell(plan.attend_slots, plan.heads_kv, plan.head_dim, pair)?;
    Ok((bytes, plan))
}

#[cfg(test)]
pub(crate) fn minicpm5_kv_bytes_per_cell_for(
    ctx: &CudaContext,
    spec: MiniCPM5Spec,
    context_tokens: usize,
) -> Result<u64, EngError> {
    Ok(minicpm5_kv_plan(ctx, spec, context_tokens)?.0)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn open_minicpm5_planned_with_experts<'a>(
    ctx: Rc<CudaContext>,
    weights: &'a CudaWeights,
    spec: MiniCPM5Spec,
    trained: usize,
    requested: Option<usize>,
    keep_free: u64,
    sessions: usize,
    exact_sessions: bool,
    expert_store: &mut Option<CompactedExpertStore>,
    prefill_rows: usize,
) -> Result<LoopStep<'a>, EngError> {
    let (q8_default_on, resolution) = minicpm5_q8_policy(&ctx, spec, requested.unwrap_or(trained))?;
    let init = minicpm5_step_spec(spec, false, q8_default_on)?;
    let plan_spec = init.plan_spec.with_precision_resolution(&resolution);
    LoopStep::open_spec_planned(
        ctx,
        weights,
        plan_spec,
        trained,
        requested,
        keep_free,
        sessions,
        exact_sessions,
        expert_store,
        prefill_rows,
        |q8| minicpm5_step_spec(spec, q8, q8_default_on),
    )
}

#[cfg(test)]
pub(crate) fn open_minicpm5_model<'a>(
    ctx: Rc<CudaContext>,
    weights: &'a CudaWeights,
    spec: MiniCPM5Spec,
    cache_rows: usize,
    q8_kv: bool,
    prefill_rows: usize,
) -> Result<LoopStep<'a>, EngError> {
    let desc = minicpm5_step_spec(spec, q8_kv, q8_kv)?;
    let mut none_store = None;
    LoopStep::open_spec_with(
        ctx,
        weights,
        desc,
        cache_rows,
        q8_kv,
        None,
        &mut none_store,
        false,
        cache_rows,
        prefill_rows,
        Some(crate::family::kv_format::KvTransformMeta::NONE),
        (1, 0),
    )
}

/// Opens a shared [`LoopStep`]-backed [`CardStep`] for a loaded MiniCPM5 GGUF checkpoint
/// in unit/parity device tests.
#[cfg(test)]
pub(crate) fn open_minicpm5_device_step(
    ctx: Rc<CudaContext>,
    path: &Path,
    file: &GgufWeights,
    spec: MiniCPM5Spec,
    cells: usize,
) -> Result<CardStep, EngError> {
    let model_layers = crate::family::minicpm::minicpm5::recipe::layers(spec);
    let mut names: Vec<String> = model_layers
        .iter()
        .flat_map(crate::family::step::recipe::Layer::tensors)
        .collect();
    names.extend(["output_norm.weight".to_owned(), "output.weight".to_owned()]);
    let dense = dense_tensors(&model_layers, Some("output.weight"));
    let fuses = gate_fuses(&model_layers, spec.head_dim as usize);
    let kv_per_cell = minicpm5_kv_bytes_per_cell_for(&ctx, spec, cells)?;
    let (loaded, _plan) = crate::family::step::expert_store::load_planned_native_dense(
        MINICPM5_FAMILY,
        &ctx,
        file,
        &model_layers,
        &names,
        &dense,
        &fuses,
        kv_per_cell.saturating_mul(u64::try_from(cells).unwrap_or(1)),
        &["FIFI_HOST_EXPERT_BYTES"],
    )?;
    let loaded: &'static CudaWeights = Box::leak(Box::new(loaded));
    let piece = PrefillGeometry::default().piece_rows;
    let step = open_minicpm5_planned_with_experts(
        ctx,
        loaded,
        spec,
        cells,
        Some(cells),
        crate::family::mem::DEVICE.runtime_overhead_floor,
        1,
        true,
        &mut None,
        piece,
    )?;
    let gguf = Arc::new(GgufWeights::open_any_type(
        path,
        GgufLimits {
            max_header_bytes: 100_000_000,
            max_tensor_bytes: 1 << 30,
        },
        None,
    )?);
    DeviceStepper::over(CardDevice::new_for_shape(
        step,
        &gguf,
        spec.vocab as usize,
        spec.hidden as usize,
        0,
    )?)
}

fn load_minicpm5_step(
    path: &Path,
    spec: MiniCPM5Spec,
    requested: Option<usize>,
    piece: usize,
    sessions_target: usize,
    evict_cfg: crate::family::mem::moe_evict::MoeEvictConfig,
    guard: &mut SingleEngineGuard,
) -> Result<(Rc<CudaContext>, Arc<GgufWeights>, LoopStep<'static>), EngError> {
    let ctx = Rc::new(CudaContext::with_admission(&served_admission())?);
    let limits = GgufLimits {
        max_header_bytes: 100_000_000,
        max_tensor_bytes: 1 << 30,
    };
    let gguf = Arc::new(GgufWeights::open_any_type(path, limits, None)?);
    let model_layers = crate::family::minicpm::minicpm5::recipe::layers(spec);
    let mut all_names: Vec<String> = model_layers
        .iter()
        .flat_map(crate::family::step::recipe::Layer::tensors)
        .collect();
    all_names.extend(["output_norm.weight".to_owned(), "output.weight".to_owned()]);
    let (keep_free, _) = embed_table_keep_free(&gguf, true);
    let full_target_kv = requested.unwrap_or(spec.context as usize);
    let target_kv = requested.unwrap_or_else(|| full_target_kv.min(32_768));
    let (kv_per_cell, plan_spec) = minicpm5_kv_plan(&ctx, spec, full_target_kv)?;
    let (loaded, mut expert_store) = if spec.leading_dense < spec.layers && evict_cfg.enabled {
        let moe_dims = crate::family::step::moe::Dims {
            hidden: spec.hidden as usize,
            inner: spec.moe_inter as usize,
            experts: spec.experts as usize,
            used: spec.experts_used as usize,
            gated_shared: false,
        };
        let (loaded, store) = crate::family::step::expert_store::open_evict_store_without_routed(
            &ctx,
            &gguf,
            Some(path),
            &model_layers,
            spec.head_dim as usize,
            moe_dims,
            piece,
            kv_per_cell,
            evict_cfg,
        )?;
        (loaded, Some(store))
    } else {
        let dense = dense_tensors(&model_layers, Some("output.weight"));
        let fuses = gate_fuses(&model_layers, spec.head_dim as usize);
        let reserve_bytes = crate::family::step::dormant_exec::dormant_startup_gpu_reserve_bytes(
            &plan_spec,
            keep_free,
            kv_per_cell,
            full_target_kv,
            target_kv,
            sessions_target,
            false,
            piece,
        )?;
        let (loaded, _plan) = crate::family::step::expert_store::load_planned_native_dense(
            MINICPM5_FAMILY,
            &ctx,
            &gguf,
            &model_layers,
            &all_names,
            &dense,
            &fuses,
            reserve_bytes,
            &["FIFI_HOST_EXPERT_BYTES"],
        )?;
        (loaded, None)
    };
    guard.commit();
    let loaded: &'static CudaWeights = Box::leak(Box::new(loaded));
    let mut step = open_minicpm5_planned_with_experts(
        Rc::clone(&ctx),
        loaded,
        spec,
        spec.context as usize,
        requested,
        keep_free,
        sessions_target,
        sessions_target == 1,
        &mut expert_store,
        piece,
    )?;
    step.configure_dormant_identity(gguf.header(), true)?;
    Ok((ctx, gguf, step))
}

fn minicpm5_fallback_list(step: &LoopStep<'_>) -> Vec<String> {
    step.fallback_reasons()
        .into_iter()
        .map(|(op, reason, sw)| format!("{op}={reason}({sw})"))
        .collect()
}

/// Starts a MiniCPM5 GGUF engine on CUDA through the shared [`LoopStep`], [`CardDevice`],
/// [`PooledSessions`] (`PooledStepHost` + Honeycomb prefix reuse + `SessionParkStore` + NVMe
/// `HostStoreDisk` + `ProgressiveKv` + `TierPlan`/`ResourceLedger`), or `serial_reuse_gguf_disk`
/// when `FIFI_STEP_POOLED_SESSIONS=0`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn start_minicpm5(
    path: PathBuf,
    ready_note: ReadyNote,
    eos: Vec<u32>,
    vocab: usize,
    text_identity: crate::tokenizer::TokenizerIdentity,
    kv_cache: Option<crate::family::kv_disk::KvCacheSettings>,
    context_limit: Option<u32>,
    prefix_reuse: bool,
) -> Result<(Engine, u32), EngError> {
    let chunk_raw = std::env::var_os("Q36_CUDA_CHUNK_ROWS");
    let piece_rows = crate::family::step::prefill_geometry::rows_flag(
        "Q36_CUDA_CHUNK_ROWS",
        chunk_raw.as_deref(),
    )? as usize;
    let geometry = PrefillGeometry {
        piece_rows,
        flag: "Q36_CUDA_CHUNK_ROWS",
    };
    let preview = open_minicpm5_15b_a2b5(&path, None)?;
    let spec = preview.spec();
    drop(preview);
    let trained = u32::try_from(spec.context).unwrap_or(u32::MAX);
    bounded_context("card", context_limit, trained)?;
    geometry.check_capacity(spec.hidden as usize)?;
    let mut guard = acquire_card_guard()?;
    let evict_cfg = crate::family::mem::moe_evict::MoeEvictConfig::from_env()?;
    let requested = context_limit.map(|v| v as usize);
    let piece = geometry.piece_rows;
    let pooled_sessions = step_pooled_sessions_from_env();
    let pos_enc = crate::family::step::layout::PositionEncoding::rotary(
        spec.head_dim as usize,
        spec.rope_theta,
        1.0,
        spec.context as usize,
        [0, 0, 0],
        None,
    );
    let gqa_group = spec.heads / spec.kv_heads.max(1);
    let head_dim = spec.head_dim;

    if pooled_sessions {
        return spawn_planned_engine(piece, ready_note, "the card", move |_, announce| {
            let began = Instant::now();
            let (_ctx, gguf, step) = load_minicpm5_step(
                &path,
                spec,
                requested,
                piece,
                crate::family::seq_plan::GLOBAL_SESSION_TARGET,
                evict_cfg,
                &mut guard,
            )?;
            let rows = step.cache_rows();
            let (kv_fmt, kv_tx) = (step.kv_format_label(), step.kv_transform_label());
            let numeric_path = step.numeric_path();
            let fallbacks = minicpm5_fallback_list(&step);
            let funded = step
                .funded_sessions()
                .unwrap_or(crate::family::seq_plan::GLOBAL_SESSION_TARGET);
            let planned_kv = if prefix_reuse {
                crate::family::kv_disk::plan_tier_explicit(
                    kv_cache.as_ref(),
                    MINICPM5_FAMILY,
                    "step.minicpm5",
                )?
            } else {
                None
            };
            let (park, shared_disk) =
                step.open_session_park(planned_kv.as_ref().map(|(r, _)| r))?;
            let session_reserve = step.pooled_session_reserve(funded)?;
            let card = CardDevice::new_for_shape(
                step,
                &gguf,
                vocab,
                spec.hidden as usize,
                session_reserve,
            )?;
            let shape = card.snapshot_shape();
            let mut disk = if let Some((ref resolved, origin)) = planned_kv {
                let effective_resolved = shared_disk.as_ref().map_or(resolved, |(adj, _)| adj);
                crate::family::step::state_disk::open_gguf_host_store_disk_resolved(
                    MINICPM5_FAMILY,
                    "step.minicpm5",
                    effective_resolved,
                    origin,
                    &path,
                    gguf.header(),
                    &text_identity,
                    &shape,
                    &pos_enc,
                    numeric_path,
                    4,
                )?
            } else {
                None
            };
            if let (Some(disk_tier), Some((_, budget))) = (disk.as_mut(), shared_disk) {
                disk_tier.attach_shared_budget(budget);
            }
            let prefix_limits = if prefix_reuse {
                KEPT_LIMITS
            } else {
                StoreLimits {
                    roots: 0,
                    entries: 0,
                }
            };
            let (pooled, session) = finish_pooled_step_host(
                card,
                eos,
                vocab,
                piece,
                funded,
                true,
                shape,
                prefix_limits,
                disk,
                park,
            )?;
            let admitted_seqs = crate::family::executor::ExecutorOps::max_seqs(&pooled);
            let advertised = pooled.advertised_cells().max(rows);
            announce(u32::try_from(advertised).unwrap_or(u32::MAX));
            eprintln!(
                "{MINICPM5_ARCH} cuda: ready in {:.1} s; kv={kv_fmt} tx={kv_tx} gqa_group={gqa_group} head_dim={head_dim} piece_rows={piece} (up to {admitted_seqs} sessions, prefix_reuse={prefix_reuse}) fallbacks=[{}] serves {rows} positions",
                began.elapsed().as_secs_f64(),
                fallbacks.join(", "),
            );
            Ok((pooled, session))
        });
    }

    spawn_planned_engine(piece, ready_note, "the card", move |_, announce| {
        let began = Instant::now();
        let (_ctx, gguf, step) =
            load_minicpm5_step(&path, spec, requested, piece, 1, evict_cfg, &mut guard)?;
        let rows = step.cache_rows();
        let (kv_fmt, kv_tx) = (step.kv_format_label(), step.kv_transform_label());
        let numeric_path = step.numeric_path();
        let fallbacks = minicpm5_fallback_list(&step);
        let card = CardDevice::new_for_shape(step, &gguf, vocab, spec.hidden as usize, 0)?;
        announce(u32::try_from(rows).unwrap_or(u32::MAX));
        let (plain, session) = crate::family::step::stepper::serial_reuse_gguf_disk(
            card,
            eos,
            vocab,
            rows,
            piece,
            MINICPM5_FAMILY,
            "step.minicpm5",
            kv_cache.as_ref(),
            prefix_reuse,
            &path,
            gguf.header(),
            &text_identity,
            &pos_enc,
            numeric_path,
        )?;
        eprintln!(
            "{MINICPM5_ARCH} cuda: ready in {:.1} s; kv={kv_fmt} tx={kv_tx} gqa_group={gqa_group} head_dim={head_dim} piece_rows={piece} (serial, prefix_reuse={prefix_reuse}) fallbacks=[{}] serves {rows} positions",
            began.elapsed().as_secs_f64(),
            fallbacks.join(", "),
        );
        Ok((plain, session))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_committed_guard_keeps_the_flag_and_an_uncommitted_one_releases_it() {
        use std::sync::atomic::Ordering;
        assert!(!CARD_ENGINE_BUILT.load(Ordering::Acquire));
        let uncommitted = acquire_card_guard().expect("the first build takes the flag");
        let refused = acquire_card_guard().expect_err("a second build in one process");
        assert!(
            refused.describe().contains("one engine per process"),
            "{refused:?}"
        );
        drop(uncommitted);
        assert!(!CARD_ENGINE_BUILT.load(Ordering::Acquire));

        let mut committed = acquire_card_guard().expect("the flag was released");
        committed.commit();
        drop(committed);
        assert!(CARD_ENGINE_BUILT.load(Ordering::Acquire));
        CARD_ENGINE_BUILT.store(false, Ordering::Release);
    }

    #[test]
    fn kv_precision_policy_bounds_minicpm5_auto_q8_to_measured_sm86_128k_scope() {
        let spec = crate::family::minicpm::minicpm5::MINICPM5_15B_A2B5;
        let (ok, res) =
            minicpm5_q8_policy_with(spec, Some((8, 6)), false, 131_584, None).expect("sm_86 128K");
        assert!(ok);
        assert_eq!(res.effective.k, KvFormat::INT8_G32);
        assert_eq!(res.qualification, KvQualificationScope::QualifiedAutomatic);

        let (over_ctx, res_256k) =
            minicpm5_q8_policy_with(spec, Some((8, 6)), false, 262_400, None)
                .expect("sm_86 256K falls back to f16");
        assert!(!over_ctx);
        assert_eq!(res_256k.effective.k, KvFormat::F16);
        assert_eq!(res_256k.qualification, KvQualificationScope::Reference);

        let (other_sm, res_sm89) = minicpm5_q8_policy_with(spec, Some((8, 9)), false, 8_192, None)
            .expect("non-sm86 falls back to f16");
        assert!(!other_sm);
        assert_eq!(res_sm89.effective.k, KvFormat::F16);

        let (uma, res_uma) = minicpm5_q8_policy_with(spec, Some((8, 6)), true, 8_192, None)
            .expect("integrated gpu falls back to f16");
        assert!(!uma);
        assert_eq!(res_uma.effective.k, KvFormat::F16);
    }

    #[test]
    fn minicpm5_refuses_unsupported_packed_kv_but_keeps_f16_and_q8() {
        use crate::family::step::parse_step_kv_plane_pair;
        // f16 and q8 are honored; an unsupported packed format is refused, not
        // silently folded to F16 (U-03). Unset leaves the qualified default.
        let f16 = parse_step_kv_plane_pair(Some("f16")).expect("f16 parses");
        assert_eq!(minicpm5_step_kv_override(f16).unwrap(), Some(false));
        let q8 = parse_step_kv_plane_pair(Some("q8")).expect("q8 parses");
        assert_eq!(minicpm5_step_kv_override(q8).unwrap(), Some(true));
        assert_eq!(minicpm5_step_kv_override(None).unwrap(), None);
        let needle = format!("is not supported by the {MINICPM5_ARCH} LoopStep precision policy");
        let int4 = parse_step_kv_plane_pair(Some("int4_g32")).expect("int4_g32 parses");
        let refused = minicpm5_step_kv_override(int4).expect_err("unsupported packed format");
        assert!(refused.describe().contains(&needle), "{refused:?}");
        // An asymmetric mixed-k/v pair is refused too, not folded (U-03).
        let mixed = parse_step_kv_plane_pair(Some("k8v4_sym")).expect("k8v4_sym parses");
        let refused = minicpm5_step_kv_override(mixed).expect_err("asymmetric packed format");
        assert!(refused.describe().contains(&needle), "{refused:?}");
    }
}
