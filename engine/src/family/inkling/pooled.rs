//! Shared [`PooledDeviceStep`] adapter migrating Inkling-2 CUDA onto [`PooledStepHost`] and
//! [`PooledSessions`] without introducing a family-specific scheduler or batching/cache layer.
//!
//! Pure VRAM funding admission, switch resolution (`FIFI_STEP_POOLED_SESSIONS`),
//! and [`PlanDecision`] provenance compile and test on all targets. CUDA execution activates under
//! `native-cuda` on Linux with resident attention and pooled execution armed.

use crate::EngError;
use crate::env_switch::parse_auto_or_bool_env as read_env;
#[cfg(any(test, all(feature = "native-cuda", target_os = "linux")))]
use crate::family::plan_decision::{
    PlanAlternative, PlanDecision, PlanFixity, PlanNumerics, PlanScope, PlanSource,
};

/// Default pooled session target for Inkling-2 CUDA: the global memory-funded target.
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
pub(crate) const DEFAULT_INKLING_POOLED_MAX_SEQS: usize =
    crate::family::seq_plan::GLOBAL_SESSION_TARGET;

/// Resolves the shared `FIFI_STEP_POOLED_SESSIONS` preference for Inkling-2 CUDA:
/// - unset, blank, or `"auto"` uses the global memory-funded pooled path (falls back to one session
///   on a card that funds only one).
/// - explicit `1|true|on|yes` forces pooled serving.
/// - explicit `0|false|off|no` rolls back to `SerialDecode`.
pub(crate) fn inkling_pooled_preference() -> Result<Option<bool>, EngError> {
    read_env("FIFI_STEP_POOLED_SESSIONS")
        .map(|preference| preference.or(Some(true)))
        .map_err(EngError::BadRequest)
}

/// Computes the maximum number of concurrent Inkling-2 CUDA sessions that post-weight free VRAM
/// safely funds. This calculation keeps the full single-session `CellPool(ceiling)` growth budget,
/// one idle placeholder part at `INITIAL_CELLS`, and `headroom_bytes`.
///
/// Assumes part 0 (`local_kv_bytes + global_at_init`) is already allocated on the device at the
/// time of `free_after_part0` sampling.
#[cfg(any(test, all(feature = "native-cuda", target_os = "linux")))]
pub(crate) fn compute_inkling_funded_sessions(
    free_after_part0: u64,
    local_kv_bytes: u64,
    global_at_init: u64,
    global_at_ceiling: u64,
    headroom_bytes: u64,
    max_seqs: usize,
) -> usize {
    if max_seqs <= 1 {
        return 1;
    }
    let ceiling_growth = global_at_ceiling.saturating_sub(global_at_init);
    let per_extra_session = local_kv_bytes.saturating_add(global_at_init);
    // Reserve: full CellPool ceiling growth + 1 idle placeholder part + VRAM headroom.
    let base_reserve = ceiling_growth
        .saturating_add(per_extra_session)
        .saturating_add(headroom_bytes);
    if free_after_part0 < base_reserve {
        return 1;
    }
    let spare_for_sessions = free_after_part0.saturating_sub(base_reserve);
    let extra = spare_for_sessions
        .checked_div(per_extra_session)
        .map_or_else(
            || max_seqs.saturating_sub(1),
            |q| usize::try_from(q).unwrap_or(max_seqs),
        );
    1usize.saturating_add(extra).min(max_seqs)
}

/// Computes how many concurrent Inkling-2 Mini Metal sessions fit inside `working_set_bytes`.
///
/// Assumes session part 0 is already counted inside `live_bytes`. Reserves one idle placeholder
/// part (`per_session_bytes`) plus `headroom_bytes` before dividing the remaining budget.
#[cfg(any(
    test,
    all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
))]
pub(crate) fn compute_inkling_metal_funded_sessions(
    working_set_bytes: u64,
    live_bytes: u64,
    per_session_bytes: u64,
    headroom_bytes: u64,
    max_seqs: usize,
) -> usize {
    if max_seqs <= 1 || per_session_bytes == 0 || working_set_bytes == 0 {
        return 1;
    }
    let reserved = live_bytes
        .saturating_add(per_session_bytes)
        .saturating_add(headroom_bytes);
    if working_set_bytes < reserved {
        return 1;
    }
    let spare = working_set_bytes.saturating_sub(reserved);
    let extra = usize::try_from(spare / per_session_bytes).unwrap_or(max_seqs);
    1usize.saturating_add(extra).min(max_seqs)
}

/// Emits a shared [`PlanDecision`] row documenting Inkling-2 pooled execution resolution.
#[cfg(any(test, all(feature = "native-cuda", target_os = "linux")))]
pub(crate) fn inkling_pooled_plan_decision(
    env_override: Option<bool>,
    qualified_default: bool,
    funded_sessions: usize,
    per_session_bytes: u64,
) -> PlanDecision {
    let effective = env_override.unwrap_or(qualified_default) && funded_sessions > 1;
    let mut alternatives = Vec::new();
    if let Some(explicit) = env_override
        && explicit != qualified_default
    {
        alternatives.push(PlanAlternative {
            option: if qualified_default {
                "pooled"
            } else {
                "serial"
            }
            .to_owned(),
            verdict: "fits".to_owned(),
            reason: "overridden by FIFI_STEP_POOLED_SESSIONS".to_owned(),
        });
    } else if !effective {
        alternatives.push(PlanAlternative {
            option: "pooled (PooledStepHost + PooledSessions)".to_owned(),
            verdict: if funded_sessions <= 1 {
                "does not fit"
            } else {
                "refused"
            }
            .to_owned(),
            reason: if funded_sessions <= 1 {
                "post-weight VRAM headroom funds 1 session beside full ceiling growth".to_owned()
            } else {
                "requires independent RTX 3090 multi-session qualification before default-on"
                    .to_owned()
            },
        });
    }
    PlanDecision {
        name: "inkling2.pooled_sessions".to_owned(),
        chosen: if effective {
            format!(
                "pooled (funded_sessions={}, per_session={} MiB)",
                crate::family::seq_plan::format_session_target(funded_sessions, "unbounded"),
                per_session_bytes / (1024 * 1024)
            )
        } else {
            "serial".to_owned()
        },
        alternatives,
        fixed_at: PlanFixity::Load,
        scope: PlanScope::Device,
        source: if env_override.is_some() {
            PlanSource::Env
        } else {
            PlanSource::Default
        },
        env: env_override.map(|_| "FIFI_STEP_POOLED_SESSIONS".to_owned()),
        numerics: PlanNumerics::TokenIdentical,
        vram_bytes: effective.then(|| per_session_bytes.saturating_mul(funded_sessions as u64)),
        tuning_ms: None,
    }
}

#[cfg(all(feature = "native-cuda", target_os = "linux"))]
mod cuda {
    use std::sync::Arc;
    use std::sync::atomic::AtomicBool;

    use super::{
        DEFAULT_INKLING_POOLED_MAX_SEQS, compute_inkling_funded_sessions,
        inkling_pooled_plan_decision, read_env,
    };
    use crate::EngError;
    use crate::family::cell_pool::INITIAL_CELLS;
    use crate::family::inkling::inkling2::{
        AttentionKvPart, CpuForward, TokenGraphState, VisitState,
    };
    use crate::family::kv_disk::HostStoreDisk;
    use crate::family::mem::DEVICE;
    use crate::family::session::{Kept, TokenStepper};
    use crate::family::session_park::{AnchorKind, SessionParkStore};
    use crate::family::step::pooled_host::{
        BuiltPooledStep, POOLED_PREFIX_LIMITS, PooledDeviceStep, finish_pooled_step_host,
    };
    use crate::family::step::snapshot::{SnapshotShape, StateSnapshot};
    use crate::family::step::stepper::DeviceStep;

    /// Per-session device KV rings, captured CUDA graphs, and host conv history for pooled
    /// multi-session Inkling-2 execution.
    pub(crate) struct InklingCudaPart {
        // Captured CUDA graphs drop first, before the KV device buffers they reference.
        graphs: TokenGraphState,
        kv: AttentionKvPart,
        state: Vec<VisitState>,
        fed: usize,
        failed: bool,
    }

    /// [`PooledDeviceStep`] adapter wrapping an Inkling-2 CUDA [`CpuForward`] loaded in pooled
    /// KV mode (`pooled_initial_cells = Some(INITIAL_CELLS)`).
    pub(crate) struct InklingPooledStep {
        forward: CpuForward,
        shape: SnapshotShape,
        prefix_path: String,
        funded_sessions: usize,
        vocab: usize,
        accounting: crate::family::mem::accounting_report::AccountingSlot,
    }

    impl InklingPooledStep {
        pub(crate) fn new(
            forward: CpuForward,
            shape: SnapshotShape,
            prefix_path: String,
            max_seqs: usize,
        ) -> Result<Self, EngError> {
            let Some((ctx, attn)) = forward.cuda_attention() else {
                return Err(EngError::BadRequest(
                    "InklingPooledStep requires CUDA ResidentAttention loaded in pooled mode"
                        .into(),
                ));
            };
            if !attn.is_pooled_kv() {
                return Err(EngError::BadRequest(
                    "InklingPooledStep requires CUDA ResidentAttention loaded in pooled mode"
                        .into(),
                ));
            }
            let ceiling = attn.pooled_ceiling_cells();
            let local_bytes = attn.kv_part_bytes_at(0);
            let part_init = attn.kv_part_bytes_at(INITIAL_CELLS.min(ceiling));
            let part_ceil = attn.kv_part_bytes_at(ceiling);
            let global_init = part_init.saturating_sub(local_bytes);
            let global_ceil = part_ceil.saturating_sub(local_bytes);
            let free = ctx.memory_info().map_or(0, |m| m.free as u64);
            let funded = compute_inkling_funded_sessions(
                free,
                local_bytes,
                global_init,
                global_ceil,
                DEVICE.load_headroom,
                max_seqs,
            );
            let env = read_env("FIFI_STEP_POOLED_SESSIONS").map_err(EngError::BadRequest)?;
            let decision = inkling_pooled_plan_decision(env, true, funded, part_init);
            eprintln!(
                "inkling2 cuda: {} (free={:.1} MiB, local={:.1} MiB, init={:.1} MiB, ceil={:.1} MiB)",
                decision.chosen,
                free as f64 / (1024.0 * 1024.0),
                local_bytes as f64 / (1024.0 * 1024.0),
                part_init as f64 / (1024.0 * 1024.0),
                part_ceil as f64 / (1024.0 * 1024.0),
            );
            Ok(Self {
                vocab: forward.vocab_size() as usize,
                forward,
                shape,
                prefix_path,
                funded_sessions: funded,
                accounting: crate::family::mem::accounting_report::AccountingSlot::new(),
            })
        }
    }

    impl DeviceStep for InklingPooledStep {
        const OPERATION: &'static str = "inkling2_pooled";

        fn accounting_slot(&self) -> Option<crate::family::mem::accounting_report::AccountingSlot> {
            Some(self.accounting.clone())
        }

        /// Publishes only the physical category backing of the active pooled part. Materialized
        /// occupancy and liveness are not tracked per category by relative rings, so they stay
        /// absent and the parent keeps its conservative commitment.
        fn publish_accounting(&self) -> bool {
            use crate::family::mem::resource_ledger::ResourceCategory;
            let Some((global, sliding, recurrent)) = self
                .forward
                .cuda_attention()
                .and_then(|(_, a)| a.active_kv_category_backed_bytes())
            else {
                return false;
            };
            let generation = global
                .rotate_left(17)
                .wrapping_add(sliding.rotate_left(31))
                .wrapping_add(recurrent.rotate_left(7));
            self.accounting.publish_backing_rows(
                generation,
                &[
                    (ResourceCategory::GlobalKv, global),
                    (ResourceCategory::SlidingWindowKv, sliding),
                    (ResourceCategory::RecurrentState, recurrent),
                ],
            )
        }

        fn feed_rows(&mut self, tokens: &[u32], _pos: usize) -> Result<(), EngError> {
            <CpuForward as TokenStepper>::feed_rows(&mut self.forward, tokens)
        }

        fn prefill_rows(&self) -> Option<usize> {
            <CpuForward as TokenStepper>::stepper_prefill_piece(&self.forward)
        }

        fn logits(&mut self, token: u32, _pos: usize) -> Result<Vec<f32>, EngError> {
            <CpuForward as TokenStepper>::logits(&mut self.forward, token)
        }

        fn compact_row(
            &mut self,
            token: u32,
            selected: u32,
            _pos: usize,
            sampler_vocab: usize,
        ) -> Result<Option<crate::family::scoring::CompactRow>, EngError> {
            <CpuForward as TokenStepper>::compact_row(
                &mut self.forward,
                token,
                selected,
                sampler_vocab,
            )
        }

        fn compact_batch_size(&self) -> usize {
            <CpuForward as TokenStepper>::compact_batch_size(&self.forward)
        }

        fn compact_rows_batch(
            &mut self,
            inputs: &[u32],
            selected: &[u32],
            _pos: usize,
            sampler_vocab: usize,
        ) -> Result<Option<Vec<crate::family::scoring::CompactRow>>, EngError> {
            <CpuForward as TokenStepper>::compact_rows_batch(
                &mut self.forward,
                inputs,
                selected,
                sampler_vocab,
            )
        }

        fn takes_tokens(&self) -> bool {
            true
        }

        fn decode_token(
            &mut self,
            token: u32,
            _pos: usize,
            sampler_vocab: usize,
        ) -> Result<u32, EngError> {
            if let Some(next) = self.forward.pooled_greedy_token(token, sampler_vocab)? {
                return Ok(next);
            }
            let logits = <CpuForward as TokenStepper>::logits(&mut self.forward, token)?;
            crate::family::session::sample_logits(
                Self::OPERATION,
                &logits,
                &mut crate::family::sampler::Sampler::greedy(),
                sampler_vocab,
            )
        }

        fn custom_next_token(
            &mut self,
            token: u32,
            _pos: usize,
            sampler: &mut crate::family::sampler::Sampler,
            sampler_vocab: usize,
        ) -> Result<Option<u32>, EngError> {
            self.forward
                .pooled_custom_token(token, sampler_vocab, sampler)
        }

        fn reset(&mut self) -> Result<(), EngError> {
            <CpuForward as TokenStepper>::reset(&mut self.forward)
        }

        fn forward_failed(&self) -> bool {
            self.forward.is_failed()
        }

        fn reset_running(&mut self) -> Result<(), EngError> {
            <CpuForward as TokenStepper>::reset(&mut self.forward)
        }

        fn kept_bytes(&self) -> u64 {
            self.shape.bytes(self.forward.fed()).map_or(0, |b| b as u64)
        }

        fn keep(&self, _rows: usize) -> Result<Kept, EngError> {
            Err(EngError::BadRequest(
                "inkling2 pooled uses full StateSnapshot export".into(),
            ))
        }

        fn put_back(&mut self, _kept: &Kept) -> Result<(), EngError> {
            Err(EngError::BadRequest(
                "inkling2 pooled uses full StateSnapshot import".into(),
            ))
        }

        fn supports_full_snapshot(&self) -> bool {
            true
        }

        fn export_snapshot_mut(&mut self, _rows: usize) -> Result<Option<StateSnapshot>, EngError> {
            self.forward.pack_device_native(&self.shape).map(Some)
        }

        fn import_snapshot(&mut self, snap: &StateSnapshot) -> Result<(), EngError> {
            self.forward
                .restore_device_native(&self.shape, snap.fed(), &snap.data)
        }

        fn device_memory_bounds(&self) -> Option<(u64, u64, u64)> {
            let total = self.total_device_bytes()?;
            let free = self.free_device_bytes()?;
            Some((total, free, 0))
        }

        fn device_ledger_key(&self) -> Option<String> {
            self.forward
                .cuda_attention()
                .map(|(ctx, _)| ctx.physical_device_key())
        }

        fn adopt_initial_ledger(
            &self,
            ledger: &Arc<crate::family::mem::resource_ledger::ResourceLedger>,
        ) {
            let init = self.context_cells();
            let fixed = self.part_bytes_at(0);
            let total = self.part_bytes_at(init);
            ledger.adopt_preallocated_categories(
                ledger.canonical_device_domain(),
                total.saturating_sub(fixed),
                0,
                fixed,
            );
            self.forward.bind_resource_ledger(ledger, true);
        }

        fn adopt_initial_ledger_for_owner(
            &self,
            ledger: &Arc<crate::family::mem::resource_ledger::ResourceLedger>,
            owner: crate::family::mem::resource_ledger::ResourceOwnerId,
            is_new_shared: bool,
        ) {
            let init = self.context_cells();
            let fixed = self.part_bytes_at(0);
            let total = self.part_bytes_at(init);
            ledger.adopt_preallocated_categories_for_owner(
                Some(owner),
                ledger.canonical_device_domain(),
                total.saturating_sub(fixed),
                0,
                fixed,
                is_new_shared,
            );
            self.forward.bind_resource_ledger(ledger, is_new_shared);
        }

        fn kv_dtype_label(&self) -> Option<String> {
            <CpuForward as TokenStepper>::kv_dtype_label(&self.forward)
        }

        fn kv_transform(&self) -> crate::family::kv_format::KvTransformMeta {
            <CpuForward as TokenStepper>::kv_transform(&self.forward)
        }

        fn numerical_terms(&self) -> Option<crate::family::execution_identity::NumericalTerms> {
            <CpuForward as TokenStepper>::numerical_terms(&self.forward)
        }

        fn bind_resource_ledger(
            &self,
            ledger: &Arc<crate::family::mem::resource_ledger::ResourceLedger>,
        ) {
            self.forward.bind_resource_ledger(ledger, true);
        }

        fn moe_heat_counts(&self) -> Option<crate::family::mem::moe_heat::MoeHeatCountsSnapshot> {
            <CpuForward as TokenStepper>::moe_heat_counts(&self.forward)
        }

        fn apply_cassette_op(
            &mut self,
            op: &crate::family::step::cassette::CassetteSelectOp,
        ) -> crate::family::step::cassette::CassetteApplyOutcome {
            <CpuForward as TokenStepper>::apply_cassette_op(&mut self.forward, op)
        }
    }

    impl PooledDeviceStep for InklingPooledStep {
        type Part = InklingCudaPart;
        type PrefixPath = String;
        const LABEL: &'static str = "inkling2";

        fn prefix_path(&self) -> String {
            self.prefix_path.clone()
        }

        fn funded_sessions(&self) -> Option<usize> {
            Some(self.funded_sessions)
        }

        fn context_cells(&self) -> usize {
            self.forward
                .cuda_attention()
                .map_or(0, |(_, a)| a.pooled_context_cells())
        }

        fn ceiling_cells(&self) -> usize {
            self.forward
                .cuda_attention()
                .map_or(0, |(_, a)| a.pooled_ceiling_cells())
        }

        fn invalidate_part_graphs(part: &mut InklingCudaPart) {
            part.graphs.invalidate();
        }

        fn save_mixed_semantic_anchor(
            &mut self,
            park: &mut SessionParkStore,
            key: &[u32],
            kind: AnchorKind,
            cancel: &AtomicBool,
        ) -> Result<bool, EngError> {
            save_mixed_anchor(&mut self.forward, park, key, kind, cancel)
        }

        fn restore_mixed_semantic_anchor(
            &mut self,
            park: &mut SessionParkStore,
            prompt: &[u32],
            limit: usize,
        ) -> Result<usize, EngError> {
            Ok(restore_mixed_anchor(&mut self.forward, park, prompt, limit)?.unwrap_or(0))
        }

        fn vocab_rows(&self) -> usize {
            self.vocab
        }

        fn new_part(&mut self, cells: usize) -> Result<InklingCudaPart, EngError> {
            let Some((ctx, attn)) = self.forward.cuda_attention() else {
                return Err(EngError::BadRequest(
                    "Inkling pooled part requires active CUDA ResidentAttention".into(),
                ));
            };
            let kv = attn.new_kv_part(ctx, cells)?;
            Ok(InklingCudaPart {
                graphs: TokenGraphState::default(),
                kv,
                state: vec![VisitState::default(); self.forward.visits.len()],
                fed: 0,
                failed: false,
            })
        }

        fn swap_part(&mut self, part: &mut InklingCudaPart) {
            swap_pooled_state(&mut self.forward, part);
        }

        fn part_category_backed_bytes(part: &InklingCudaPart) -> Option<(u64, u64, u64)> {
            Some(part.kv.category_backed_bytes())
        }

        fn resident_category_backed_bytes(&self) -> Option<(u64, u64, u64)> {
            self.forward
                .cuda_attention()
                .and_then(|(_, a)| a.active_kv_category_backed_bytes())
        }

        fn contract_vmm_backing(
            &mut self,
            target_tokens: usize,
            live_parts: &mut [&mut InklingCudaPart],
        ) -> Result<u64, EngError> {
            let Some((ctx, attn)) = self.forward.cuda_attention() else {
                return Ok(0);
            };
            let mut reclaimed = 0u64;
            for part in live_parts.iter_mut() {
                let target = target_tokens.max(part.fed.max(1));
                let bytes = attn.contract_kv_part_to(ctx, &mut part.kv, target, part.fed)?;
                if bytes > 0 {
                    part.graphs.invalidate();
                }
                reclaimed = reclaimed.saturating_add(bytes);
            }
            Ok(reclaimed)
        }

        fn grow_part(&mut self, part: &mut InklingCudaPart, cells: usize) -> Result<(), EngError> {
            let Some((ctx, attn)) = self.forward.cuda_attention() else {
                return Err(EngError::BadRequest(
                    "Inkling pooled grow requires active CUDA ResidentAttention".into(),
                ));
            };
            attn.grow_kv_part(ctx, &mut part.kv, cells, part.fed)?;
            part.graphs.invalidate();
            Ok(())
        }

        fn part_cells(part: &InklingCudaPart) -> usize {
            part.kv.cells()
        }

        fn part_fed(part: &InklingCudaPart) -> usize {
            part.fed
        }

        fn part_cursor_mut(part: &mut InklingCudaPart) -> (&mut usize, &mut bool) {
            (&mut part.fed, &mut part.failed)
        }

        fn part_bytes_at(&self, cells: usize) -> u64 {
            self.forward
                .cuda_attention()
                .map_or(0, |(_, a)| a.kv_part_bytes_at(cells))
        }

        fn free_device_bytes(&self) -> Option<u64> {
            let (ctx, _) = self.forward.cuda_attention()?;
            ctx.memory_info().ok().map(|m| m.free as u64)
        }

        fn total_device_bytes(&self) -> Option<u64> {
            let (ctx, _) = self.forward.cuda_attention()?;
            ctx.memory_info().ok().map(|m| m.total as u64)
        }

        fn sync_for_reclaim(&mut self) -> Result<(), EngError> {
            if let Some((_, attn)) = self.forward.cuda_attention() {
                attn.stream().synchronize()?;
            }
            Ok(())
        }

        fn snapshot_shape(&self) -> SnapshotShape {
            self.shape.clone()
        }

        fn snapshot_bytes(&self, fed: usize) -> Result<usize, EngError> {
            self.shape.bytes(fed)
        }
    }

    pub(crate) fn arm_honeycomb_park(
        forward: &mut CpuForward,
        weights_hex: &str,
        text_identity: &crate::tokenizer::TokenizerIdentity,
        numeric_path: &str,
        default_mode: crate::family::session_park::SessionParkMode,
        kv_cache_opts: Option<&crate::family::kv_disk::KvCacheSettings>,
        override_cfg: Option<crate::family::session_park::SessionParkConfig>,
    ) -> Result<bool, EngError> {
        use crate::family::session_park::RecurrentKind;
        let opened = {
            let Some((ctx, attention)) = forward.cuda_attention() else {
                return Ok(false);
            };
            let (_, kv_tx) = attention.snapshot_kv_format();
            let effective_numeric_path = if kv_tx.uses_hadamard() {
                format!("{numeric_path}:{}", kv_tx.tag())
            } else {
                numeric_path.to_owned()
            };
            attention.with_device_ring_visits(&forward.visits, |rings, fmt_tag| {
                SessionParkStore::open_mixed_for_rings(
                    ctx,
                    "inkling2",
                    "inkling2 cuda",
                    weights_hex,
                    text_identity,
                    &effective_numeric_path,
                    rings,
                    RecurrentKind::ConvOnly,
                    fmt_tag,
                    default_mode,
                    kv_cache_opts,
                    false,
                    override_cfg,
                )
            })?
        };
        forward.park = opened;
        Ok(forward.park.is_some())
    }

    pub(crate) fn save_mixed_anchor(
        forward: &mut CpuForward,
        park: &mut SessionParkStore,
        key: &[u32],
        kind: AnchorKind,
        cancel: &AtomicBool,
    ) -> Result<bool, EngError> {
        if forward.position == 0 || key.len() != forward.position + 1 {
            return Ok(false);
        }
        if forward.state.iter().any(VisitState::is_resident) {
            let past = forward.conv_past_len();
            let ws = forward
                .resident_token
                .as_mut()
                .ok_or_else(|| EngError::BadRequest("resident rows without token arenas".into()))?;
            ws.materialize_convs_only(&mut forward.state, forward.position, past)?;
        }
        let Some((ctx, attention)) = forward.cuda_attention() else {
            return Ok(false);
        };
        if !attention.all_cursors_at(forward.position) {
            return Ok(false);
        }
        let conv_refs: Vec<_> = forward
            .state
            .iter()
            .map(VisitState::conv_histories_raw)
            .collect();
        attention.with_device_ring_visits(&forward.visits, |rings, _| {
            park.save_mixed_conv_anchor(
                ctx,
                attention.stream(),
                rings,
                key,
                kind,
                &conv_refs,
                cancel,
            )
        })
    }

    pub(crate) fn restore_mixed_anchor(
        forward: &mut CpuForward,
        park: &mut SessionParkStore,
        prompt: &[u32],
        tip: usize,
    ) -> Result<Option<usize>, EngError> {
        let Some(cand_len) = park.mixed_restore_preflight(prompt, tip) else {
            return Ok(None);
        };
        let Some(grew) = forward.ensure_cuda_progressive_kv(0, cand_len - 1)? else {
            return Ok(None);
        };
        if grew && let Some(token) = forward.resident_token.as_mut() {
            token.invalidate_graphs();
        }
        let Some((restored_len, fed, convs)) = ({
            let Some((ctx, attention)) = forward.cuda_attention() else {
                return Ok(None);
            };
            attention.with_device_ring_visits(&forward.visits, |rings, _| {
                park.restore_mixed_conv_step(
                    ctx,
                    attention.stream(),
                    rings,
                    prompt,
                    tip,
                    forward.state.len(),
                )
            })?
        }) else {
            return Ok(None);
        };
        let past = forward.conv_past_len();
        let n_slots = forward.state.len().min(convs.len());
        for (st, slot_convs) in forward.state.iter_mut().zip(convs) {
            st.restore_ring_only(fed, slot_convs, past);
        }
        if let Some((_, attention)) = forward.cuda_attention() {
            for slot in 0..n_slots {
                attention.set_resident_cursor(slot, None);
                attention.set_resident_cursor(slot, Some(fed));
            }
        }
        if let Some(token) = forward.resident_token.as_mut() {
            token.clear_warm();
        }
        forward.clear_transient_decode();
        forward.position = fed;
        forward.failed = false;
        Ok(Some(restored_len))
    }

    fn swap_pooled_state(forward: &mut CpuForward, part: &mut InklingCudaPart) {
        let past = forward.conv_past_len();
        if let Some(ws) = forward.resident_token.as_mut() {
            if forward.state.iter().any(VisitState::is_resident)
                && ws
                    .materialize_convs_only(&mut forward.state, forward.position, past)
                    .is_err()
            {
                forward.failed = true;
            }
            ws.swap_graph_state(&mut part.graphs);
        }
        if let Some((_, a)) = forward.cuda_attention() {
            a.swap_kv_part(&mut part.kv);
        }
        std::mem::swap(&mut forward.state, &mut part.state);
        std::mem::swap(&mut forward.position, &mut part.fed);
        std::mem::swap(&mut forward.failed, &mut part.failed);
        forward.clear_transient_decode();
    }

    /// Builds the shared [`PooledSessions`] executor over an Inkling-2 CUDA [`CpuForward`] loaded
    /// in pooled mode, reusing [`PooledStepHost`], [`HostStoreDisk`], and mixed-state
    /// [`SessionParkStore`].
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn open_inkling_pooled_executor(
        mut forward: CpuForward,
        eos: Vec<u32>,
        vocab: usize,
        prefill_rows: usize,
        prefix_reuse: bool,
        prefix_path: String,
        disk: Option<HostStoreDisk>,
    ) -> Result<BuiltPooledStep<InklingPooledStep>, EngError> {
        let shape = forward.pooled_snapshot_shape()?;
        let park = forward.park.take();
        let max_seqs = DEFAULT_INKLING_POOLED_MAX_SEQS;
        let device = InklingPooledStep::new(forward, shape.clone(), prefix_path, max_seqs)?;
        let prefix_limits = if prefix_reuse && park.is_none() {
            POOLED_PREFIX_LIMITS
        } else {
            crate::family::session::StoreLimits {
                roots: 0,
                entries: 0,
            }
        };
        finish_pooled_step_host(
            device,
            eos,
            vocab,
            prefill_rows.max(1),
            max_seqs,
            true,
            shape,
            prefix_limits,
            disk,
            park,
        )
    }
}

#[cfg(all(feature = "native-cuda", target_os = "linux"))]
pub(crate) use cuda::{
    InklingPooledStep, arm_honeycomb_park, open_inkling_pooled_executor, restore_mixed_anchor,
    save_mixed_anchor,
};

#[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
mod metal {
    use crate::EngError;
    use crate::family::inkling::inkling2::{CpuForward, VisitState};
    use crate::family::inkling::metal::MetalRelativePart;
    use crate::family::step::metal_pooled::SerialPartStepper;

    /// Per-session Metal KV rings, conv histories, and host visit state for pooled Inkling serving.
    pub(crate) struct InklingMetalPart {
        metal: MetalRelativePart,
        state: Vec<VisitState>,
        ceiling_cells: usize,
        fed: usize,
        failed: bool,
    }

    impl InklingMetalPart {
        fn try_swap(&mut self, fwd: &mut CpuForward) -> Result<(), EngError> {
            if fwd.swap_metal_relative_part(&mut self.metal).is_err() {
                fwd.failed = true;
                self.failed = true;
                return Err(EngError::Backend {
                    operation: "inkling_metal_batched_decode",
                    message: "failed to swap Inkling Metal part".to_owned(),
                });
            }
            std::mem::swap(&mut fwd.state, &mut self.state);
            std::mem::swap(&mut fwd.position, &mut self.fed);
            std::mem::swap(&mut fwd.failed, &mut self.failed);
            fwd.clear_device_streaming_restore();
            fwd.clear_transient_decode();
            Ok(())
        }
    }

    impl SerialPartStepper for CpuForward {
        type Part = InklingMetalPart;
        const LABEL: &'static str = "inkling2_mini_metal";

        fn context_cells(&self) -> usize {
            self.context
        }

        fn new_part(&mut self, cells: usize) -> Result<Self::Part, EngError> {
            if cells > self.context {
                return Err(EngError::BadRequest(format!(
                    "Inkling Metal pooled part cells {cells} > context {}",
                    self.context
                )));
            }
            let metal = self.allocate_metal_relative_part()?;
            Ok(InklingMetalPart {
                metal,
                state: vec![VisitState::default(); self.visits.len()],
                ceiling_cells: self.context,
                fed: 0,
                failed: false,
            })
        }

        fn swap_part(&mut self, part: &mut Self::Part) {
            let _ = part.try_swap(self);
        }

        fn grow_part(&mut self, part: &mut Self::Part, cells: usize) -> Result<(), EngError> {
            if cells <= part.ceiling_cells {
                Ok(())
            } else {
                Err(EngError::BadRequest(format!(
                    "Inkling Metal pooled part grow {cells} > fixed ceiling {}",
                    part.ceiling_cells
                )))
            }
        }

        fn part_cells(part: &Self::Part) -> usize {
            part.ceiling_cells
        }

        fn part_fed(part: &Self::Part) -> usize {
            part.fed
        }

        fn part_bytes_at(&self, _cells: usize) -> u64 {
            self.metal_relative_part_bytes().unwrap_or(0)
        }

        fn live_device_bytes(&self) -> u64 {
            self.metal_stats().0 as u64
        }

        fn vocab_rows(&self) -> usize {
            self.vocab_size() as usize
        }

        fn forward_failed(&self) -> bool {
            self.is_failed()
        }

        fn batched(&self) -> bool {
            self.metal_batched_decode_ready()
        }

        fn direct_window_rows(&self) -> usize {
            crate::family::inkling::metal_prefill::MAX_BATCHED_DECODE_M
        }

        fn step_parts_logits(
            &mut self,
            parts: &mut [&mut Self::Part],
            tokens: &[u32],
        ) -> Result<Vec<Vec<f32>>, EngError> {
            use crate::family::inkling::metal_prefill::MAX_BATCHED_DECODE_M;
            use crate::family::session::TokenStepper;

            let m = parts.len();
            if m != tokens.len() || !(2..=MAX_BATCHED_DECODE_M).contains(&m) {
                return Err(EngError::BadRequest(format!(
                    "Inkling Metal batched decode needs 2..={MAX_BATCHED_DECODE_M} matching parts and tokens"
                )));
            }
            for (i, part) in parts.iter().enumerate() {
                if part.failed {
                    return Err(EngError::BadRequest(format!(
                        "Inkling Metal pooled part {i} is marked failed"
                    )));
                }
                if part.fed >= part.ceiling_cells {
                    return Err(EngError::BadRequest(format!(
                        "Inkling Metal pooled part {i} reached context ceiling {}",
                        part.ceiling_cells
                    )));
                }
                if part.state.len() != self.visits.len() {
                    return Err(EngError::BadRequest(format!(
                        "Inkling Metal pooled part {i} visit count mismatch"
                    )));
                }
            }
            let positions: Vec<usize> = parts.iter().map(|p| p.fed).collect();
            let metal_result = {
                let mut metal_parts: Vec<&mut crate::family::inkling::metal::MetalRelativePart> =
                    Vec::with_capacity(m);
                let mut states: Vec<&[VisitState]> = Vec::with_capacity(m);
                for part in parts.iter_mut() {
                    metal_parts.push(&mut part.metal);
                    states.push(&part.state);
                }
                self.decode_metal_parts_resident(&mut metal_parts, &states, &positions, tokens)
            };
            match metal_result {
                Ok(Some(rows)) => {
                    if rows.len() != m {
                        for part in parts.iter_mut() {
                            part.failed = true;
                        }
                        return Err(EngError::Backend {
                            operation: "inkling_metal_batched_decode",
                            message: "batched decode row count mismatch".to_owned(),
                        });
                    }
                    for part in parts.iter_mut() {
                        CpuForward::advance_metal_states(&mut part.state);
                        part.fed += 1;
                    }
                    Ok(rows)
                }
                Ok(None) => {
                    let mut rows = Vec::with_capacity(m);
                    for (part, &token) in parts.iter_mut().zip(tokens) {
                        part.try_swap(self)?;
                        let step_res = TokenStepper::logits(self, token);
                        self.swap_part(part);
                        match step_res {
                            Ok(row) => rows.push(row),
                            Err(err) => {
                                if !matches!(err, EngError::BadRequest(_)) {
                                    part.failed = true;
                                }
                                return Err(err);
                            }
                        }
                    }
                    Ok(rows)
                }
                Err(err) => {
                    if !matches!(err, EngError::BadRequest(_)) {
                        for part in parts.iter_mut() {
                            part.failed = true;
                        }
                    }
                    Err(err)
                }
            }
        }
    }
}

/// Formats Inkling prefix save/restore I/O timing records with identical JSON telemetry across
/// host, CUDA, and Metal paths.
pub(crate) fn emit_prefix_io_log(
    native: bool,
    op: &str,
    (rows, packed_bytes): (usize, u64),
    io: (&str, Option<std::time::Instant>),
    extra: Option<(&str, u64)>,
    t_all: Option<std::time::Instant>,
) {
    let Some(t0) = t_all else {
        return;
    };
    let io_us = io.1.map_or(0, |t| t.elapsed().as_micros() as u64);
    let tag = if native
        && !cfg!(all(
            feature = "native-metal",
            target_os = "macos",
            target_arch = "aarch64"
        )) {
        "inkling_native_prefix_io"
    } else {
        "inkling_metal_prefix_io"
    };
    let mut rec = serde_json::json!({
        "op": op,
        "rows": rows,
        "packed_bytes": packed_bytes,
        io.0: io_us,
        "total_us": t0.elapsed().as_micros() as u64,
    });
    if let (Some((k, v)), Some(obj)) = (extra, rec.as_object_mut()) {
        obj.insert(k.to_owned(), serde_json::json!(v));
    }
    eprintln!("{tag} {rec}");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inkling_funded_sessions_reserves_full_ceiling_growth_idle_part_and_headroom() {
        const MIB: u64 = 1024 * 1024;
        let local = 85 * MIB;
        let global_init = 9 * MIB;
        let global_ceil = 544 * MIB;
        let headroom = 512 * MIB;

        // Ceiling growth (535 MiB) + idle placeholder (94 MiB) + headroom (512 MiB) = 1141 MiB.
        assert_eq!(
            compute_inkling_funded_sessions(
                1140 * MIB,
                local,
                global_init,
                global_ceil,
                headroom,
                4
            ),
            1
        );
        assert_eq!(
            compute_inkling_funded_sessions(
                1141 * MIB,
                local,
                global_init,
                global_ceil,
                headroom,
                4
            ),
            1
        );
        // Adding 94 MiB funds session #2; adding 3 * 94 = 282 MiB funds all 4 sessions.
        assert_eq!(
            compute_inkling_funded_sessions(
                1235 * MIB,
                local,
                global_init,
                global_ceil,
                headroom,
                4
            ),
            2
        );
        assert_eq!(
            compute_inkling_funded_sessions(
                1500 * MIB,
                local,
                global_init,
                global_ceil,
                headroom,
                4
            ),
            4
        );
        // Never exceeds requested max_seqs even with abundant VRAM.
        assert_eq!(
            compute_inkling_funded_sessions(
                10 * 1024 * MIB,
                local,
                global_init,
                global_ceil,
                headroom,
                4
            ),
            4
        );
        // Measured RTX 3090 Inkling-2 geometry after resident weight, workspace, and part 0 load:
        // free=5260 MiB, local=320 MiB, global_init=64 MiB, global_ceil=2048 MiB, DEVICE.load_headroom=1024 MiB.
        // Base reserve = 1984 + 384 + 1024 = 3392 MiB -> 1868 MiB spare -> funds all 4 sessions.
        assert_eq!(
            compute_inkling_funded_sessions(
                5260 * MIB,
                320 * MIB,
                64 * MIB,
                2048 * MIB,
                crate::family::mem::DEVICE.load_headroom,
                4
            ),
            4
        );
    }

    #[test]
    fn inkling_pooled_plan_decision_names_an_unbounded_session_count() {
        let d = inkling_pooled_plan_decision(
            None,
            true,
            crate::family::seq_plan::GLOBAL_SESSION_TARGET,
            94 * 1024 * 1024,
        );
        assert!(
            d.chosen.starts_with("pooled (funded_sessions=unbounded"),
            "{}",
            d.chosen
        );
    }

    #[test]
    fn inkling_pooled_plan_decision_records_env_vs_default_provenance() {
        let d_default_on = inkling_pooled_plan_decision(None, true, 4, 94 * 1024 * 1024);
        assert_eq!(d_default_on.name, "inkling2.pooled_sessions");
        assert!(d_default_on.chosen.starts_with("pooled (funded_sessions=4"));
        assert_eq!(d_default_on.source, PlanSource::Default);
        assert_eq!(d_default_on.env, None);
        assert_eq!(d_default_on.vram_bytes, Some(4 * 94 * 1024 * 1024));

        let d_env_on = inkling_pooled_plan_decision(Some(true), true, 4, 94 * 1024 * 1024);
        assert_eq!(d_env_on.source, PlanSource::Env);
        assert_eq!(d_env_on.env.as_deref(), Some("FIFI_STEP_POOLED_SESSIONS"));
        assert!(d_env_on.chosen.starts_with("pooled (funded_sessions=4"));

        let d_rollback = inkling_pooled_plan_decision(Some(false), true, 4, 94 * 1024 * 1024);
        assert_eq!(d_rollback.source, PlanSource::Env);
        assert_eq!(d_rollback.env.as_deref(), Some("FIFI_STEP_POOLED_SESSIONS"));
        assert_eq!(d_rollback.chosen, "serial");
        assert_eq!(d_rollback.vram_bytes, None);

        // Default-on or explicit opt-in with tight VRAM still stays serial (funded_sessions = 1).
        let d_tight = inkling_pooled_plan_decision(None, true, 1, 94 * 1024 * 1024);
        assert_eq!(d_tight.source, PlanSource::Default);
        assert_eq!(d_tight.chosen, "serial");
    }

    #[test]
    fn inkling_metal_funded_sessions_reserves_idle_part_and_headroom() {
        const MIB: u64 = 1024 * 1024;
        let ws = 28 * 1024 * MIB;
        let live = 20 * 1024 * MIB;
        let per_part = 512 * MIB;
        let headroom = 1024 * MIB;

        assert_eq!(
            compute_inkling_metal_funded_sessions(0, live, per_part, headroom, 4),
            1
        );
        assert_eq!(
            compute_inkling_metal_funded_sessions(ws, live, 0, headroom, 4),
            1
        );
        assert_eq!(
            compute_inkling_metal_funded_sessions(ws, live, per_part, headroom, 1),
            1
        );
        assert_eq!(
            compute_inkling_metal_funded_sessions(ws, live, per_part, headroom, 0),
            1
        );

        let base = live + per_part + headroom;
        assert_eq!(
            compute_inkling_metal_funded_sessions(base - 1, live, per_part, headroom, 4),
            1
        );
        assert_eq!(
            compute_inkling_metal_funded_sessions(base, live, per_part, headroom, 4),
            1
        );
        assert_eq!(
            compute_inkling_metal_funded_sessions(base + per_part, live, per_part, headroom, 4),
            2
        );
        assert_eq!(
            compute_inkling_metal_funded_sessions(base + 5 * per_part, live, per_part, headroom, 4),
            4
        );
        assert_eq!(
            compute_inkling_metal_funded_sessions(u64::MAX, live, u64::MAX / 2, headroom, 4),
            1
        );
        assert_eq!(
            compute_inkling_metal_funded_sessions(u64::MAX, 0, 1, 0, 4),
            4
        );
    }
}
