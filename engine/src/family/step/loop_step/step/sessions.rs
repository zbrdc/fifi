//! Pooled multi-sequence state and batched decode windows for [`LoopStep`].
//!
//! Mirrors the specialist [`QwenResidentStep`] pooled-sessions design directly on the shared
//! `family::step` trunk:
//! - [`LoopPart`] owns one sequence's per-visit KV/DeltaNet [`State`], 32-byte `StepParams` buffer,
//!   recorded single-token CUDA graphs (`replays`), and logical fed token count. Swapping a part
//!   in/out is a pure handle exchange with zero device work.
//! - [`LoopStep::grow_part`] reallocates a part's KV planes on demand while preserving every
//!   already-written position (head-major codes+scales for `Int8G32`, cell-major for `F16`) and all
//!   recurrent/conv state.
//! - [`LoopStep::step_parts_drawn`] steps concurrent sequences through all trunk visits in exact
//!   windows of at most eight rows. It shares norms, dense projections, routed MoE
//!   (`moe::forward_on`), shared FFN, final norm, and LM head. It dispatches per-sequence DeltaNet
//!   and Attention via the existing `multi_row` CUDA kernels and draws each sequence's next token
//!   on device via [`WindowScratch`].

use std::ops::Range;
use std::sync::Arc;

use super::*;
use crate::family::decode_step::window::{
    WindowScratch, batched_window_enabled, window_chunk_ranges,
};
use crate::family::kv_format::KvTransformMeta;
use crate::family::mem::resource_ledger::{
    PooledKvBackingSummary, ResourceLedger, ResourceOwnerId,
};
use crate::family::sampler::Sampler;
use crate::family::step::cow_kv::{
    StepWindowTables, StepWindowVmmLeases, adopt_step_initial_ledger, alloc_step_part_state,
    build_step_window_tables, dormant_window_after_step, dormant_window_before_step,
    export_step_snapshot, finish_window_draw_and_status, import_step_snapshot,
    multi_row_attend_dispatch, prepare_window_cow, prepare_window_step_params,
    restore_cow_park_anchor_opt, save_cow_park_anchor_opt, step_can_batch_window_caps,
    step_cow_block_headroom, step_kv_backing_summary,
};
use crate::family::step::delta::{DeltaNames, Rule as DeltaRule, RuleNames as DeltaRuleNames};
use crate::family::step::layout::StepStateLayout;
use crate::family::step::recipe::{Layer, Mixer, Site, Walk};
use crate::family::step::rows::{Cuda as CudaDev, Device, Out as StepOut, Rows as StepRows};
use crate::family::step::scratch::{Alloc, OnDevice};
use crate::family::step::state::{SnapshotShape, StateSnapshot};
use crate::family::step::walk::{self, Half, Visits};
use crate::kernels::cuda::resident::attn_prep::RopeParams;
use crate::kernels::cuda::resident::gdn_conv::ConvShape;
use crate::kernels::cuda::resident::gdn_delta::{DeltaShape, DeltaWeights};
use crate::kernels::cuda::resident::multi_row::{ConvMultiCall, DeltaMultiCall, PrepMultiCall};

/// Opt-out switch for batched multi-sequence decode windows in shared [`LoopStep`]. Enabled by
/// default. Set `FIFI_STEP_BATCHED_WINDOW=0`/`false`/`off`/`no` to time-slice.
pub(crate) const STEP_BATCHED_WINDOW_VAR: &str = "FIFI_STEP_BATCHED_WINDOW";

/// Opt-out switch for pooled multi-session serving in shared [`LoopStep`]. Enabled by default. Set
/// `FIFI_STEP_POOLED_SESSIONS=0`/`false`/`off`/`no` for `serial_reuse`.
pub(crate) const STEP_POOLED_SESSIONS_VAR: &str = "FIFI_STEP_POOLED_SESSIONS";

pub(super) fn step_batched_window_from_env() -> bool {
    batched_window_enabled(std::env::var(STEP_BATCHED_WINDOW_VAR).ok().as_deref())
}

pub(crate) fn step_pooled_sessions_from_env() -> bool {
    batched_window_enabled(std::env::var(STEP_POOLED_SESSIONS_VAR).ok().as_deref())
}

/// Numerical path identity for host prefix snapshots captured from a [`LoopStep`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct LoopPrefixPath {
    q8_kv: bool,
    kv_pair: Option<crate::family::kv_format::KvPlanePair>,
    kv_transform: KvTransformMeta,
    indexer: Option<crate::family::step::layout::QsaIndexerSpec>,
    delta_slots: usize,
    attend_slots: usize,
    heads_kv: usize,
    head_dim: usize,
}

/// One sequence's carried device state and recorded single-row graphs, hosted
/// by [`crate::family::pooled_sessions::PooledSessions`].
pub(crate) struct LoopPart {
    // Declaration order is drop order: recorded graphs drop before the state and params buffers
    // whose device addresses they bake in.
    graphs: crate::family::step::replay::StepGraphCache<
        crate::family::step::replay::DecodeReplayBuckets,
    >,
    state: State,
    params: DeviceBuffer,
    dormant_session: Option<DormantSessionGuard>,
    derived: super::drv_rt::StepDerived,
    cow: Option<StepCowPart>,
    expert_generation: u64,
    cow_backing_generation: u64,
    state_backing_generation: u64,
    forward_steer_scale: Option<f32>,
    cache_rows: usize,
    pub(crate) fed: usize,
    pub(crate) failed: bool,
}

impl LoopPart {
    /// KV cells this sequence's planes hold.
    pub(crate) fn cells(&self) -> usize {
        self.cache_rows
    }

    /// Logical positions already fed into this sequence.
    pub(crate) fn fed(&self) -> usize {
        self.fed
    }

    /// Physical device bytes of this part's private KV/state planes by
    /// `(GlobalKv, SlidingWindowKv, RecurrentState)`. Returns `None` for a part that shares
    /// blocks with a CoW pool or delegates its KV to an external block pool, whose pool summary
    /// is authoritative.
    pub(crate) fn category_backed_bytes(&self) -> Option<(u64, u64, u64)> {
        if self.cow.is_some() || self.state.is_external_kv() {
            return None;
        }
        Some(self.state.category_backed_bytes())
    }

    /// Materialized `(GlobalKv, SlidingWindowKv)` bytes for the rows this part has fed.
    pub(crate) fn category_occupied_bytes(&self, materialized_rows: usize) -> Option<(u64, u64)> {
        if self.cow.is_some() || self.state.is_external_kv() {
            return None;
        }
        Some((
            self.state.global_kv_occupied_bytes(materialized_rows)?,
            self.state.sliding_kv_occupied_bytes(materialized_rows)?,
        ))
    }

    /// Visits every physical GPU CoW block pinned by this part's sequence handle.
    pub(crate) fn for_each_cow_block(&self, f: &mut dyn FnMut(u32)) {
        if let Some(cow) = self.cow.as_ref() {
            cow.for_each_pinned_block(f);
        }
    }

    /// Drops any recorded single-token CUDA graphs held by this sequence part.
    pub(crate) fn invalidate_graphs(&mut self) {
        self.graphs.invalidate();
    }

    #[cfg(test)]
    pub(crate) fn state_backing_generation_for_test(&self) -> u64 {
        self.state.backing_generation()
    }
}

struct WindowWalk<'m, 'a, 'b>(
    &'m LoopStep<'a>,
    &'m StepWindowTables<'b>,
    &'m [(&'b State, &'b DeviceBuffer, Option<&'b StepCowPart>)],
);

impl<'m, 'a, 'b> WindowWalk<'m, 'a, 'b> {
    fn layer(&self, visit: usize) -> Result<&'m Layer, EngError> {
        self.0.layers.get(visit).ok_or_else(|| {
            EngError::BadRequest(format!("{}: no layer for visit {visit}", self.0.family))
        })
    }

    fn mix_delta_multi(&self, names: &DeltaNames, slot: usize, n: usize) -> Result<(), EngError> {
        let step = self.0;
        let io = step.io(false);
        let resolved = names.resolve(&io.map(), step.delta_dims)?;
        let DeltaRule::Heads { inputs } = resolved.rule else {
            return Err(EngError::BadRequest(format!(
                "{}: batched window decode supports per-head DeltaNet only",
                step.family
            )));
        };
        let core = &step.rows.core;
        let (conv_dim, vh, vd) = (resolved.conv_dim, resolved.value_heads, resolved.value_dim);
        let read_floats = vh * vd;
        let ld = conv_dim + vh * (vd + 2);
        let proj = bytes_range(&core.proj, n * ld * F32)?;
        let roles = ["attn_qkv", "attn_gate", "ssm_beta", "ssm_alpha"];
        let mut col_off = 0;
        for (role, weight) in roles
            .into_iter()
            .zip(inputs)
            .filter_map(|(r, w)| w.map(|w| (r, w)))
        {
            let out = StepOut {
                dst: proj,
                ld,
                col_off,
            };
            io.project_role_into(role, weight, core.normed_rows(), n, out)?;
            col_off += CudaDev::weight_rows(weight);
        }
        let conv_out = bytes_range(&core.conv_out, n * conv_dim * F32)?;
        let conv_w = resolved
            .conv
            .slice(0, conv_dim * resolved.conv_kernel * F32)?;
        let conv_states = self.1.conv.get(slot).ok_or_else(|| {
            EngError::BadRequest(format!(
                "{}: missing conv table for slot {slot}",
                step.family
            ))
        })?;
        step.ctx.gdn_conv_multi(
            &step.stream,
            ConvMultiCall {
                shape: ConvShape {
                    m: n,
                    channels: conv_dim,
                    ld,
                },
                proj,
                weights: conv_w,
                states: conv_states,
                out: conv_out,
            },
        )?;
        let read_f32 = bytes_range(&core.read, n * read_floats * F32)?;
        let rec_states = self.1.rec.get(slot).ok_or_else(|| {
            EngError::BadRequest(format!(
                "{}: missing rec table for slot {slot}",
                step.family
            ))
        })?;
        let fused = conv_dim + read_floats;
        step.ctx.gdn_delta_multi(
            &step.stream,
            DeltaMultiCall {
                shape: DeltaShape {
                    m: n,
                    n_k_heads: resolved.key_heads,
                    n_v_heads: vh,
                    conv_ld: conv_dim,
                    ld,
                    z_off: conv_dim,
                    beta_off: fused,
                    alpha_off: fused + vh,
                },
                eps: step.shape.eps,
                conv: conv_out,
                proj,
                weights: DeltaWeights {
                    a: resolved.a.slice(0, vh * F32)?,
                    dt_bias: resolved.dt_bias.slice(0, vh * F32)?,
                    norm_w: resolved.norm.slice(0, vd * F32)?,
                },
                states: rec_states,
                out: read_f32,
            },
        )?;
        let read_rows = StepRows::both(&core.read_q8, &core.read);
        if io.reads_q8(resolved.out, read_rows, n) {
            CudaDev::quantize_q8_1_rows(&io, read_f32, read_rows.q8, read_floats, n)?;
        }
        io.project_role_into(
            "ssm_out",
            resolved.out,
            read_rows,
            n,
            StepOut::packed(&core.mix_out, n, step.shape.hidden)?,
        )
    }

    fn mix_attend_multi(
        &self,
        stem: &str,
        gated: bool,
        norms: bool,
        sinks: Option<&str>,
        slot: usize,
        n: usize,
    ) -> Result<(), EngError> {
        let step = self.0;
        if !gated || (!norms && !step.batched_window_unnormed) || sinks.is_some() {
            return Err(EngError::BadRequest(format!(
                "{}: batched multi-sequence decode requires rotary gated attention without sinks (unnormed needs FIFI_STEP_BATCHED_WINDOW_UNNORMED=1)",
                step.family
            )));
        }
        let cache = step.state.cache(slot)?;
        let (window, ring) = (cache.window.unwrap_or(0), cache.ring);
        let io = step.io(false);
        let dims = step
            .attn_slot_dims
            .get(slot)
            .copied()
            .unwrap_or(step.attn_dims);
        let resolved = attend::resolve(&io.map(), stem, dims, gated, norms, sinks)?;
        let core = &step.rows.core;
        let (hq, hkv, hd) = (resolved.heads, resolved.kv_heads, resolved.head_dim);
        let (q_rows, kv_rows) = (
            CudaDev::weight_rows(resolved.q),
            CudaDev::weight_rows(resolved.k),
        );
        let (ld, width) = (q_rows + 2 * kv_rows, hq * hd);
        let proj = bytes_range(&core.proj, n * ld * F32)?;
        for (role, weight, col_off) in [
            ("attn_q", resolved.q, 0),
            ("attn_k", resolved.k, q_rows),
            ("attn_v", resolved.v, q_rows + kv_rows),
        ] {
            let out = StepOut {
                dst: proj,
                ld,
                col_off,
            };
            io.project_role_into(role, weight, core.normed_rows(), n, out)?;
        }
        let kv_table = self.1.kv.get(slot).ok_or_else(|| {
            EngError::BadRequest(format!("{}: missing kv table for slot {slot}", step.family))
        })?;
        let query = bytes_range(&step.rows.q_out, n * width * F32)?;
        let inv_freq = if resolved.rot_dims == 0 {
            None
        } else {
            Some(bytes_range(&step.inv_freq, (resolved.rot_dims / 2) * F32)?)
        };
        let norms = match resolved.norms {
            Some((q_norm, k_norm)) => {
                Some((q_norm.slice(0, hd * F32)?, k_norm.slice(0, hd * F32)?))
            }
            None => None,
        };
        step.ctx
            .attn_prep_multi(
                &step.stream,
                PrepMultiCall {
                    n_head: hq,
                    n_kv_head: hkv,
                    head_dim: hd,
                    n_rot: resolved.rot_dims,
                    ld,
                    rope: RopeParams {
                        eps: resolved.eps,
                        rope_base: resolved.freq_base,
                    },
                    proj,
                    norms,
                    k_rows: self.1.k_rows,
                    v_rows: self.1.v_rows,
                    q: query,
                    ring,
                    rows: kv_table,
                    inv_freq,
                },
            )
            .map_err(|error| EngError::Backend {
                operation: "batched window",
                message: format!("attn_prep_multi: {}", error.describe()),
            })?;
        let attended_buf = step.rows.attn_out();
        let attended_f32 = bytes_range(attended_buf, n * width * F32)?;
        let attended_rows = StepRows::both(&step.rows.q8a, attended_buf);
        // The short kernel of the single-row decode (`rotary_row_q8`): eligible, a packed q8
        // output the o-projection reads, a width that takes one, and a plain linear layer (that
        // row path refuses a window or a ring, and the short kernel has no window mask). Each row
        // then runs what its own single-row launch runs, and the window keeps one graph.
        let short_rows = step.short_direct_q8_eligible()
            && width.is_multiple_of(512)
            && io.reads_q8(resolved.o, attended_rows, n)
            && window == 0
            && ring == 0;
        multi_row_attend_dispatch(
            &step.ctx,
            &step.stream,
            step.state.visit_spec(slot).ok(),
            step.q8_kv,
            step.spec.kv_pair,
            self.1.packed_slots.as_deref(),
            step.cow_pool.as_ref(),
            self.1.cow_bt.as_ref(),
            self.1.cascade_shared_prefix,
            self.1.cascade_prefix_bt,
            step.kv_transform,
            slot,
            window,
            ring,
            n,
            resolved.row_splits,
            short_rows,
            resolved.scale,
            [hq, hkv, hd, ld],
            [query, self.1.k_rows, self.1.v_rows, proj, attended_f32],
            &step.rows.part,
            kv_table,
        )?;
        if io.reads_q8(resolved.o, attended_rows, n) {
            CudaDev::quantize_q8_1_rows(&io, attended_f32, attended_rows.q8, width, n)?;
        }
        io.project_role_into(
            "attn_output",
            resolved.o,
            attended_rows,
            n,
            StepOut::packed(&core.mix_out, n, step.shape.hidden)?,
        )
    }

    fn mix_attend_sparse_multi(
        &self,
        visit: usize,
        attend_scoring: &attend::Scoring,
        indexer: &crate::family::step::indexer::Indexer,
        slot: usize,
        n: usize,
    ) -> Result<(), EngError> {
        let step = self.0;
        let attend::Scoring::Rotary {
            stem,
            gate,
            norms,
            sinks,
        } = attend_scoring
        else {
            return Err(EngError::BadRequest(format!(
                "{}: visit {visit} scores by an indexer over a read the step does not run",
                step.family
            )));
        };
        if step.q8_kv || self.2.len() != n {
            return Err(EngError::BadRequest(format!(
                "{}: sparse batched window requires f16 KV and {n} matching parts (got q8_kv={}, parts={})",
                step.family,
                step.q8_kv,
                self.2.len()
            )));
        }
        let io = step.io(false);
        let mut dims = step
            .attn_slot_dims
            .get(slot)
            .copied()
            .unwrap_or(step.attn_dims);
        dims.row_splits =
            step.decode_row_splits(dims.row_splits, slot, step.state.visit_spec(slot).ok());
        let resolved = attend::resolve(
            &io.map(),
            stem,
            dims,
            step.has_gate || gate.is_some(),
            *norms,
            sinks.as_deref(),
        )?;
        let indexer_dims = crate::family::step::indexer::IndexerDims::of(&indexer.geometry, dims)?;
        let resolved_indexer = attend::resolve_indexer_on(&io.map(), indexer, indexer_dims)?;
        let rows = &step.rows;
        let attend_rows = attend::AttendRows {
            input: rows.core.normed_rows(),
            proj: &rows.core.proj,
            query: &rows.q_out,
            attended: StepRows::both(&rows.q8a, rows.attn_out()),
            part: &rows.part,
            inv_freq: &step.inv_freq,
            indexer: rows.indexer.as_ref().map(|i| attend::IndexerRows {
                queries: &i.queries,
                scores: &i.scores,
                chosen: &i.chosen,
            }),
            out: &rows.core.mix_out,
            q8: None,
        };
        let mut parts = Vec::with_capacity(n);
        for &(part_state, part_params, _) in self.2 {
            parts.push((
                part_state.cache(slot)?,
                part_state.indexer_cache(slot)?,
                attend::At::Row {
                    pos: part_params.range(OFFSET_POS, 4)?,
                    kv_len: part_params.range(OFFSET_KV_LEN, 4)?,
                    status: part_params.range(OFFSET_STATUS, 4)?,
                },
            ));
        }
        attend::mix_sparse_parts(
            &io,
            &resolved,
            &resolved_indexer,
            indexer_dims,
            &attend_rows,
            parts,
        )
    }
}

impl Visits for WindowWalk<'_, '_, '_> {
    fn range(&self) -> Range<usize> {
        0..self.0.layers.len()
    }

    fn read(&mut self, visit: usize, half: Half, n: usize) -> Result<(), EngError> {
        Walk(self.0).read(visit, half, n)
    }

    fn branch(&mut self, visit: usize, half: Half, n: usize, p0: usize) -> Result<(), EngError> {
        match half {
            Half::Forward => Walk(self.0).branch(visit, half, n, p0),
            Half::Mixer => match &self.layer(visit)?.mixer {
                Mixer::Delta { names, slot } => self.mix_delta_multi(names, *slot, n),
                Mixer::Mamba { .. } => Err(EngError::BadRequest(format!(
                    "{}: batched window decode does not yet support Mamba-2 mixers",
                    self.0.family
                ))),
                Mixer::None => Ok(()),
                Mixer::Attend {
                    scoring:
                        attend::Scoring::Rotary {
                            stem,
                            gate,
                            norms,
                            sinks,
                        },
                    slot,
                } => self.mix_attend_multi(
                    stem,
                    self.0.has_gate || gate.is_some(),
                    *norms,
                    sinks.as_deref(),
                    *slot,
                    n,
                ),
                Mixer::Attend {
                    scoring: attend::Scoring::Sparse { attend, indexer },
                    slot,
                } => self.mix_attend_sparse_multi(visit, attend, indexer, *slot, n),
                Mixer::Attend { .. } => Err(EngError::BadRequest(format!(
                    "{}: batched window decode supports rotary gated attention only",
                    self.0.family
                ))),
            },
        }
    }

    fn apply(&mut self, visit: usize, half: Half, n: usize) -> Result<(), EngError> {
        Walk(self.0).apply(visit, half, n)
    }
}

impl LoopStep<'_> {
    pub(crate) fn state_layout_for(&self, cells: usize) -> Result<StepStateLayout, EngError> {
        self.spec.state_layout(cells, self.q8_kv)
    }

    /// Dormant-recall conditions for hosting more than one session.
    fn check_dormant_pooled_sessions(&self, d: &StepDormantExecutor) -> Result<(), EngError> {
        if d.mode() != DormantMode::Exact {
            return Err(EngError::BadRequest(
                "engine config: max_seqs above 1 with dormant KV recall requires FIFI_KV_DORMANT_MODE=exact"
                    .into(),
            ));
        }
        // A bounded hot pool allocates one plane pair per session part, so pooled decode is only
        // reachable when the physical plan already funded those parts. The planner's predicate
        // decides the pool and its session count together, so a single-session plan still refuses.
        if d.is_bounded_hot_pool() && d.planned_sessions() <= 1 {
            return Err(EngError::BadRequest(
                "engine config: max_seqs above 1 is not supported with bounded hot-pool dormant KV recall"
                    .into(),
            ));
        }
        Ok(())
    }

    /// Whether this step can host multiple sessions through [`crate::family::pooled_sessions::PooledSessions`].
    pub(crate) fn check_sessions(&self) -> Result<(), EngError> {
        self.reject_gated_or_ngram("max_seqs above 1")?;
        if let Some(d) = &self.dormant {
            self.check_dormant_pooled_sessions(d)?;
        }
        // The window routes a DeltaNet layer to the multi-row rule, which takes neither the head
        // form nor p0, so an eager window on the add-epsilon sigmoid form would run a rule that
        // cannot be the form's scan. No production site reaches this today (the one site with the
        // form has a gated site and an indexer, and both refuse the window); the refusal names the
        // form so a future site cannot reach it silently (#624).
        self.gdn_form.refuse_window()?;
        for layer in &self.layers {
            match layer.site {
                Site::Plain | Site::PostNorm { .. } | Site::Routed { .. } => {}
                Site::Mixed { .. }
                    if self.mixed_site.is_some() && self.rows.mixed_site.is_some() => {}
                _ => {
                    return Err(EngError::BadRequest(
                        "engine config: max_seqs above 1 requires plain, post-norm, routed, or initialized mixed residual sites"
                            .into(),
                    ));
                }
            }
            match &layer.mixer {
                Mixer::Delta { names, .. }
                    if matches!(names.rule, DeltaRuleNames::Heads { .. }) => {}
                Mixer::Delta { names, .. }
                    if matches!(names.rule, DeltaRuleNames::Channels { .. })
                        && self.rows.channel_delta.is_some() => {}
                Mixer::Mamba { .. } if self.mamba_dims.is_some() && self.mamba_scan.is_some() => {}
                Mixer::None => {}
                Mixer::Attend {
                    scoring: attend::Scoring::Rotary { sinks: None, .. },
                    ..
                } => {}
                Mixer::Attend {
                    scoring: attend::Scoring::Sparse { attend, .. },
                    ..
                } if !self.q8_kv
                    && !self.state.has_quantized_visit()
                    && self.spec.indexer.is_some()
                    && self.kv_transform.is_none()
                    && self.dormant.is_none()
                    && self.cow_pool.is_none()
                    && matches!(attend.as_ref(), attend::Scoring::Rotary { sinks: None, .. }) => {}
                Mixer::Attend {
                    scoring: attend::Scoring::Latent(_),
                    ..
                } if self.latent.is_some() && self.rows.latent.is_some() => {}
                _ => {
                    return Err(EngError::BadRequest(
                        "engine config: max_seqs above 1 requires rotary/NoPE/initialized-latent attention, initialized DeltaNet, or initialized Mamba-2"
                            .into(),
                    ));
                }
            }
        }
        Ok(())
    }

    /// The maximum KV cell pool ceiling planned for this step.
    pub(crate) fn ceiling_cells(&self) -> usize {
        self.ceiling_cells
    }

    /// Allocates a fresh zeroed sequence part holding `cells` KV positions.
    pub(crate) fn new_part(&self, cells: usize) -> Result<LoopPart, EngError> {
        self.check_sessions()?;
        // A bounded hot pool fixes its plane geometry at construction, so every part holds exactly
        // the pool's physical rows whatever its logical cells are. The layout is built for the
        // larger of the two, so a part with fewer cells than the pool's rows keeps the pool's
        // planes over a dense prefix, and a part with more cells stays cold above them.
        let bounded_rows = self.dormant.as_ref().and_then(|d| d.bounded_part_kv_rows());
        let layout = self.state_layout_for(bounded_rows.map_or(cells, |rows| cells.max(rows)))?;
        let params = self.ctx.upload(&[0u8; STEP_PARAMS_BYTES])?;
        let vmm_f16 = (!self.q8_kv && self.dormant.is_none())
            .then(|| {
                self.vmm_ledger.as_ref().map(|admission| {
                    (
                        &admission.ledger,
                        self.family,
                        self.trained_ceiling_cells.max(cells),
                        self.vmm_switch_cfg,
                    )
                })
            })
            .flatten();
        let (state, cow) = if self.state.is_derived_ring()
            && let Some(ring_rows) = self.derived.ring_rows()
            && cells > ring_rows
        {
            (
                State::from_layout_derived_ring_kv(
                    &crate::family::step::scratch::Zeroed(crate::family::step::scratch::OnDevice(
                        &self.ctx,
                    )),
                    &layout,
                    ring_rows,
                )?,
                None,
            )
        } else {
            alloc_step_part_state(
                self.cow_pool.as_ref(),
                &self.ctx,
                &self.stream,
                &layout,
                &params,
                vmm_f16,
                bounded_rows,
            )?
        };
        let dormant_session = self
            .dormant
            .as_ref()
            .map(StepDormantExecutor::new_session_guard)
            .transpose()?;
        let cow_backing_generation = self
            .cow_pool
            .as_ref()
            .map_or(0, StepCowPool::backing_generation);
        let state_backing_generation = state.backing_generation();
        Ok(LoopPart {
            graphs: crate::family::step::replay::StepGraphCache::with_trunk_armed(
                self.graphs.trunk.borrow().armed(),
            ),
            state,
            params,
            dormant_session,
            derived: if let Some(ring_rows) = self.derived.ring_rows() {
                self.derived.fork_empty_with_ring(cells > ring_rows)
            } else {
                self.derived.fork_empty()
            },
            cow,
            expert_generation: self.expert_generation,
            cow_backing_generation,
            state_backing_generation,
            forward_steer_scale: self.forward_steer.as_ref().map(|fs| fs.default_scale),
            cache_rows: cells,
            fed: 0,
            failed: false,
        })
    }

    /// Resolves an optional reasoning effort to `(scale, is_default)`. Returns `None` for unsteered steps.
    pub(crate) fn resolve_forward_steer_effort(
        &self,
        effort: Option<crate::tokenizer::ReasoningEffort>,
    ) -> Result<Option<(f32, bool)>, EngError> {
        let Some(fs) = self.forward_steer.as_ref() else {
            return Ok(None);
        };
        let scale = fs.resolve_effort(effort)?;
        Ok(Some((scale, fs.is_default_scale(scale))))
    }

    /// Binds an optional reasoning effort onto the active part and drops stale CUDA graphs on change.
    pub(crate) fn set_forward_steer_effort(
        &mut self,
        effort: Option<crate::tokenizer::ReasoningEffort>,
    ) -> Result<(), EngError> {
        use crate::family::step::recipe::ForwardSteerConfig;
        let Some(fs) = self.forward_steer.as_mut() else {
            return Ok(());
        };
        let next_scale = fs.resolve_effort(effort)?;
        if ForwardSteerConfig::normalized_scale_bits(next_scale)
            != ForwardSteerConfig::normalized_scale_bits(fs.scale)
        {
            fs.scale = next_scale;
            self.graphs.invalidate();
            if let Some(spec) = self.verify_spec.as_mut() {
                spec.clear_graphs();
            }
        }
        Ok(())
    }

    /// Checks whether `parts` share one normalized steering scale (true without steering).
    pub(crate) fn parts_share_forward_steer(
        &self,
        parts: &[&LoopPart],
        includes_active: bool,
    ) -> bool {
        use crate::family::step::recipe::ForwardSteerConfig;
        let Some(fs) = self.forward_steer.as_ref() else {
            return true;
        };
        let target_bits = if includes_active {
            ForwardSteerConfig::normalized_scale_bits(fs.scale)
        } else {
            let Some(first) = parts.first() else {
                return true;
            };
            ForwardSteerConfig::normalized_scale_bits(
                first.forward_steer_scale.unwrap_or(fs.default_scale),
            )
        };
        parts.iter().all(|part| {
            ForwardSteerConfig::normalized_scale_bits(
                part.forward_steer_scale.unwrap_or(fs.default_scale),
            ) == target_bits
        })
    }

    /// Switches the dormant executor to `part`'s session and settles its executor-wide staging.
    ///
    /// The switch runs while the outgoing state is still installed. A latched fault, an unknown
    /// session id or a failed stage switch therefore leaves the previous session installed, and
    /// the caller sees it by value. A step without a dormant executor returns `Ok(())`.
    pub(crate) fn switch_dormant_session(&self, part: &LoopPart) -> Result<(), EngError> {
        if let Some(d) = &self.dormant {
            let sid = part
                .dormant_session
                .as_ref()
                .map_or(0, DormantSessionGuard::session_id);
            d.select_session(sid, &self.stream)?;
        }
        Ok(())
    }

    /// Exchanges the step's active sequence state and recorded graphs with `part`.
    ///
    /// The swaps themselves are zero device work. A dormant executor's staging is settled first.
    /// That staging is executor-wide, and the outgoing session's transfers and kernels still read
    /// the outgoing state. A refused switch is not reported here: use [`Self::swap_part_checked`].
    pub(crate) fn swap_part(&mut self, part: &mut LoopPart) {
        // The switch settles once, inside `select_session`, while the outgoing state is still
        // installed. It runs ahead of every swap below, so a latched fault or a failed settle
        // leaves the previous part and session installed rather than swapped onto unsettled work.
        if self.check_dormant_latch().is_err() {
            return;
        }
        let res = self.switch_dormant_session(part);
        debug_assert!(res.is_ok(), "swap_part session switch failed: {res:?}");
        if res.is_err() {
            return;
        }
        self.exchange_part_state(part);
    }

    /// Exchanges the step's active sequence state and recorded graphs with `part`, reporting a
    /// refused exchange by value.
    ///
    /// On `Err` nothing was exchanged. The previous part and session stay installed, and `part`
    /// is as it was. The caller puts it back where it came from.
    pub(crate) fn swap_part_checked(&mut self, part: &mut LoopPart) -> Result<(), EngError> {
        self.check_dormant_latch()?;
        self.switch_dormant_session(part)?;
        self.exchange_part_state(part);
        Ok(())
    }

    /// Exchanges the step's active sequence state and recorded graphs with `part`, with the
    /// dormant switch already settled.
    fn exchange_part_state(&mut self, part: &mut LoopPart) {
        if let Some(fs) = self.forward_steer.as_mut() {
            use crate::family::step::recipe::ForwardSteerConfig;
            let part_scale = part.forward_steer_scale.get_or_insert(fs.default_scale);
            let prev_bits = ForwardSteerConfig::normalized_scale_bits(fs.scale);
            std::mem::swap(&mut fs.scale, part_scale);
            if prev_bits != ForwardSteerConfig::normalized_scale_bits(fs.scale)
                && let Some(spec) = self.verify_spec.as_mut()
            {
                spec.clear_graphs();
            }
        }
        let cur_cow_gen = self
            .cow_pool
            .as_ref()
            .map_or(0, StepCowPool::backing_generation);
        if part.expert_generation != self.expert_generation
            || part.cow_backing_generation != cur_cow_gen
            || part.state_backing_generation != part.state.backing_generation()
        {
            part.invalidate_graphs();
            part.expert_generation = self.expert_generation;
            part.cow_backing_generation = cur_cow_gen;
            part.state_backing_generation = part.state.backing_generation();
        }
        self.reset_section_marks();
        self.graphs.swap(&mut part.graphs);
        std::mem::swap(&mut self.state, &mut part.state);
        std::mem::swap(&mut self.params, &mut part.params);
        std::mem::swap(&mut self.active_dormant_session, &mut part.dormant_session);
        std::mem::swap(&mut self.derived, &mut part.derived);
        std::mem::swap(&mut self.active_cow, &mut part.cow);
        std::mem::swap(&mut self.cache_rows, &mut part.cache_rows);
        std::mem::swap(
            &mut self.cow_backing_generation,
            &mut part.cow_backing_generation,
        );
        std::mem::swap(
            &mut self.state_backing_generation,
            &mut part.state_backing_generation,
        );
    }

    /// Returns the dormant executor's latched fault. A step without a dormant executor returns
    /// `Ok(())`. The request entry calls it before a step, so a switch whose settle failed never
    /// produces device work.
    pub(crate) fn check_dormant_latch(&self) -> Result<(), EngError> {
        match &self.dormant {
            Some(d) => d.check_latched(),
            None => Ok(()),
        }
    }

    /// Grows an inactive sequence `part` to `cells` KV positions, preserving its delta-rule state
    /// and first `part.fed` KV positions. Drops any recorded graphs that baked the old addresses.
    pub(crate) fn grow_part(&mut self, part: &mut LoopPart, cells: usize) -> Result<(), EngError> {
        self.check_sessions()?;
        if part.cow.is_some() {
            if let Some(pool) = &self.cow_pool
                && pool.is_vmm()
            {
                let target_blocks = cells.div_ceil(pool.block_tokens()).saturating_add(1);
                if pool.ensure_mapped_for_blocks(target_blocks)? {
                    part.invalidate_graphs();
                    self.window_replays.clear_mut();
                    part.cow_backing_generation = pool.backing_generation();
                }
            }
            part.state.set_external_kv_rows(cells);
            part.cache_rows = cells;
            return Ok(());
        }
        if part.state.is_derived_ring() {
            part.state.set_logical_rows(cells);
            part.cache_rows = cells;
            return Ok(());
        }
        if part.state.is_vmm_f16() {
            self.stream.synchronize()?;
            let _ = part.state.resize_vmm_f16(cells, part.fed, 1, &|| false)?;
            part.invalidate_graphs();
            part.state_backing_generation = part.state.backing_generation();
            part.cache_rows = cells;
            return Ok(());
        }
        if let Some(d) = &self.dormant
            && part.fed > 0
        {
            let prev_sid = d.active_session_id();
            let part_sid = part
                .dormant_session
                .as_ref()
                .map_or(0, DormantSessionGuard::session_id);
            d.select_session(part_sid, &self.stream)?;
            let res = d.ensure_hot_through_state(&self.ctx, &self.stream, &part.state, part.fed);
            let restore_res = d.select_session(prev_sid, &self.stream);
            res?;
            restore_res?;
        }
        self.stream.synchronize()?;
        // A bounded part keeps the pool's plane geometry across growth, so the grown state is
        // bounded too. A dense copy here would move the part off the executor's geometry. The
        // grown layout is built for the larger of the target cells and the pool's rows, so
        // `grow_cuda_bounded_kv` gets a target whose logical rows hold the pool's physical rows,
        // and its source physical rows are the pool's because every part is allocated through
        // `new_part` with them.
        let bounded_rows = self.dormant.as_ref().and_then(|d| d.bounded_part_kv_rows());
        let layout = self.state_layout_for(bounded_rows.map_or(cells, |rows| cells.max(rows)))?;
        let grown = match bounded_rows {
            Some(rows) => {
                part.state
                    .grow_cuda_bounded_kv(&self.ctx, &self.stream, &layout, part.fed, rows)?
            }
            None => part
                .state
                .grow_cuda(&self.ctx, &self.stream, &layout, part.fed)?,
        };
        part.graphs.invalidate();
        part.state = grown;
        part.state_backing_generation = part.state.backing_generation();
        part.cache_rows = cells;
        Ok(())
    }

    /// Contracts an inactive private linear `part` toward `cells` (`>= part.fed`), reallocating the
    /// state through the same layout-preserving copy used for growth. Returns the device bytes
    /// reclaimed. Shared CoW, VMM-backed and unshrinkable states are the pool/VMM path's job.
    pub(crate) fn shrink_linear_part(
        &mut self,
        part: &mut LoopPart,
        cells: usize,
    ) -> Result<u64, EngError> {
        self.check_sessions()?;
        if part.cow.is_some()
            || part.state.is_vmm_f16()
            || part.state.is_external_kv()
            || part.state.is_derived_ring()
        {
            return Ok(0);
        }
        // A bounded part holds the pool's rows whatever its logical capacity is, so contraction
        // would reallocate dense planes and move the part off the executor's geometry.
        if self
            .dormant
            .as_ref()
            .and_then(|d| d.bounded_part_kv_rows())
            .is_some()
        {
            return Ok(0);
        }
        let target = cells.max(part.fed.max(1));
        if target >= part.cache_rows {
            return Ok(0);
        }
        if let Some(d) = &self.dormant
            && part.fed > 0
        {
            let prev_sid = d.active_session_id();
            let part_sid = part
                .dormant_session
                .as_ref()
                .map_or(0, DormantSessionGuard::session_id);
            d.select_session(part_sid, &self.stream)?;
            let res = d.ensure_hot_through_state(&self.ctx, &self.stream, &part.state, part.fed);
            let restore_res = d.select_session(prev_sid, &self.stream);
            res?;
            restore_res?;
        }
        self.stream.synchronize()?;
        let layout = self.state_layout_for(target)?;
        let before: u64 = part
            .state
            .category_backed_bytes()
            .0
            .saturating_add(part.state.category_backed_bytes().1)
            .saturating_add(part.state.category_backed_bytes().2);
        let shrunk = part
            .state
            .grow_cuda(&self.ctx, &self.stream, &layout, part.fed)?;
        part.graphs.invalidate();
        part.state = shrunk;
        part.state_backing_generation = part.state.backing_generation();
        part.cache_rows = target;
        let after: u64 = part
            .state
            .category_backed_bytes()
            .0
            .saturating_add(part.state.category_backed_bytes().1)
            .saturating_add(part.state.category_backed_bytes().2);
        Ok(before.saturating_sub(after))
    }

    /// Contracts the resident private linear state toward `cells` (`>= populated`). Shared CoW,
    /// dormant ownership, VMM and external states are deferred to their own contraction owners.
    pub(crate) fn shrink_linear_resident(
        &mut self,
        cells: usize,
        populated: usize,
    ) -> Result<u64, EngError> {
        self.check_sessions()?;
        if self.active_cow.is_some()
            || self.cow_pool.is_some()
            || self.active_dormant_session.is_some()
            || self.dormant.is_some()
            || self.state.is_vmm_f16()
            || self.state.is_external_kv()
            || self.state.is_derived_ring()
        {
            return Ok(0);
        }
        let target = cells.max(populated.max(1));
        if target >= self.cache_rows {
            return Ok(0);
        }
        self.stream.synchronize()?;
        let layout = self.state_layout_for(target)?;
        let before: u64 = self
            .state
            .category_backed_bytes()
            .0
            .saturating_add(self.state.category_backed_bytes().1)
            .saturating_add(self.state.category_backed_bytes().2);
        let shrunk = self
            .state
            .grow_cuda(&self.ctx, &self.stream, &layout, populated)?;
        self.graphs.invalidate();
        self.derived.reset();
        self.state = shrunk;
        self.state_backing_generation = self.state.backing_generation();
        self.cache_rows = target;
        let after: u64 = self
            .state
            .category_backed_bytes()
            .0
            .saturating_add(self.state.category_backed_bytes().1)
            .saturating_add(self.state.category_backed_bytes().2);
        Ok(before.saturating_sub(after))
    }

    /// Contracts an inactive VMM-backed F16 `part` down to `cells` (`>= part.fed.max(1)`),
    /// unmapping and releasing physical tail chunks and strictly invalidating recorded graphs.
    pub(crate) fn shrink_part(
        &mut self,
        part: &mut LoopPart,
        cells: usize,
    ) -> Result<crate::family::step::state::VmmF16ResizeReport, EngError> {
        self.check_sessions()?;
        self.stream.synchronize()?;
        let report = part.state.resize_vmm_f16(cells, part.fed, 1, &|| false)?;
        part.invalidate_graphs();
        part.state_backing_generation = part.state.backing_generation();
        part.cache_rows = cells;
        Ok(report)
    }

    /// Contracts the shared VMM-backed GPU CoW KV8 block pool down to the chunk-aligned boundary
    /// covering `target_blocks`. It evacuates any live tail blocks across `self.active_cow`
    /// and `parts`, preserving shared prefixes and strictly invalidating stale CUDA Graphs.
    pub(crate) fn shrink_cow_pool(
        &mut self,
        target_blocks: usize,
        parts: &mut [&mut LoopPart],
    ) -> Result<crate::kernels::cuda::resident::gpu_kv_pool::GpuKvShrinkReport, EngError> {
        let Some(pool) = &self.cow_pool else {
            return Err(EngError::BadRequest(
                "shrink_cow_pool requires an active StepCowPool".into(),
            ));
        };
        let mut live_cows: Vec<&mut StepCowPart> = Vec::with_capacity(parts.len() + 1);
        if let Some(active) = self.active_cow.as_mut() {
            live_cows.push(active);
        }
        for part in parts.iter_mut() {
            if let Some(cow) = part.cow.as_mut() {
                live_cows.push(cow);
            }
        }
        let report =
            pool.shrink_vmm_blocks(&self.ctx, &self.stream, target_blocks, &mut live_cows)?;
        if report.new_blocks < report.old_blocks {
            self.forget_records();
            self.cow_backing_generation = report.backing_generation;
            for part in parts.iter_mut() {
                part.invalidate_graphs();
                part.cow_backing_generation = report.backing_generation;
            }
        }
        Ok(report)
    }

    /// Contracts elastic VMM physical KV backing across either the shared CoW KV8 pool
    /// or idle oversized F16 `LoopPart`s during progressive KV contraction. Returns reclaimed
    /// physical bytes.
    pub(crate) fn contract_vmm_backing(
        &mut self,
        target_tokens: usize,
        parts: &mut [&mut LoopPart],
    ) -> Result<u64, EngError> {
        if let Some(pool) = self.cow_pool.as_ref().filter(|p| p.is_vmm()) {
            let target_blocks = target_tokens
                .div_ceil(pool.block_tokens())
                .saturating_add(1);
            let report = self.shrink_cow_pool(target_blocks, parts)?;
            return Ok(report.reclaimed_physical_bytes);
        }
        let mut reclaimed = 0u64;
        if self.state.is_vmm_f16() {
            let target = target_tokens.max(1);
            if self.cache_rows > target {
                self.stream.synchronize()?;
                let report = self.state.resize_vmm_f16(target, 0, 1, &|| false)?;
                self.derived.reset();
                self.forget_records();
                self.state_backing_generation = self.state.backing_generation();
                self.cache_rows = target;
                reclaimed = reclaimed.saturating_add(
                    report
                        .old_physical_bytes
                        .saturating_sub(report.new_physical_bytes),
                );
            }
        }
        for part in parts.iter_mut() {
            if part.state.is_vmm_f16() {
                let target = target_tokens.max(part.fed.max(1));
                if part.cache_rows > target {
                    let report = self.shrink_part(part, target)?;
                    reclaimed = reclaimed.saturating_add(
                        report
                            .old_physical_bytes
                            .saturating_sub(report.new_physical_bytes),
                    );
                }
            }
        }
        Ok(reclaimed)
    }

    /// Device bytes occupied by one sequence part holding `cells` KV positions.
    pub(crate) fn part_bytes_at(&self, cells: usize) -> u64 {
        if let Some(pool) = &self.cow_pool {
            return pool
                .delta_bytes(&self.state)
                .saturating_add(pool.per_part_overhead_bytes())
                .saturating_add(STEP_PARAMS_BYTES as u64);
        }
        self.state_layout_for(cells)
            .and_then(|layout| layout.standalone_bytes())
            .map_or(u64::MAX, |bytes| {
                bytes.saturating_add(STEP_PARAMS_BYTES as u64)
            })
    }

    /// Authoritative pooled KV backing summary for `ResourceLedger` accounting.
    pub(crate) fn kv_backing_summary(&self) -> PooledKvBackingSummary {
        step_kv_backing_summary(&self.state, self.cow_pool.as_ref())
    }

    /// Reclassifies startup `LoopStep` state/slab allocations onto `ledger`.
    pub(crate) fn adopt_initial_ledger(&self, ledger: &Arc<ResourceLedger>) {
        adopt_step_initial_ledger(&self.state, self.cow_pool.as_ref(), ledger, None);
    }

    pub(crate) fn adopt_prebound_state(
        &self,
        ledger: &Arc<ResourceLedger>,
        owner: ResourceOwnerId,
    ) {
        adopt_step_initial_ledger(&self.state, self.cow_pool.as_ref(), ledger, Some(owner));
    }

    pub(crate) fn cow_pool_block_headroom(&self) -> Option<(usize, usize, usize)> {
        step_cow_block_headroom(self.cow_pool.as_ref(), self.dormant.as_deref())
    }

    /// Free device memory now, or `None` on a card that cannot be queried.
    pub(crate) fn free_device_bytes(&self) -> Option<u64> {
        self.ctx.memory_info().ok().map(|info| info.free as u64)
    }

    /// Vocabulary row count of the model's embedding/head tables.
    pub(crate) fn vocab(&self) -> usize {
        self.shape.vocab
    }

    /// Numerical path identity bound to every prefix snapshot saved from this step.
    pub(crate) fn prefix_path(&self) -> LoopPrefixPath {
        LoopPrefixPath {
            q8_kv: self.q8_kv,
            kv_pair: self.spec.kv_pair,
            kv_transform: self.kv_transform,
            indexer: self.spec.indexer,
            delta_slots: self.spec.delta_slots,
            attend_slots: self.spec.attend_slots,
            heads_kv: self.spec.heads_kv,
            head_dim: self.spec.head_dim,
        }
    }

    /// Host byte size of one full prefix snapshot at `fed` committed positions.
    pub(crate) fn snapshot_bytes(&self, fed: usize) -> Result<usize, EngError> {
        self.state.snapshot_bytes(fed)
    }

    /// The parts of a prefix snapshot of this step and their sizes.
    pub(crate) fn snapshot_shape(&self) -> SnapshotShape {
        let rec = self.recurrence.as_ref().map(|(r, _)| r);
        input_rows::snapshot_shape_with_ext(self.state.snapshot_shape(), rec, self.ngram.as_ref())
    }

    /// The choices this step resolved at open that change the numbers it computes, in words. These
    /// are the cache form and the projection routes of a decode row and of a prefill chunk. They
    /// also cover the rows of a chunk and the routing of a two-stream range. A prefix kept outside
    /// the process is named by them, so a load that computes otherwise never reads one.
    pub(crate) fn numeric_path(&self) -> String {
        attend::format_step_numeric_path_label(
            self.kv_format_label(),
            self.dq,
            self.exact_chunks,
            self.rows.piece_rows,
            &self.routing,
            self.kv_transform,
        )
    }

    /// Whether dormant KV recall runs: it keeps part of the cache in places a prefix snapshot
    /// does not copy.
    pub(crate) fn dormant_recall(&self) -> bool {
        self.dormant.is_some()
    }

    /// Lazily ensures the bounded 16 MiB pinned stage, dedicated copy stream, and handoff event are
    /// ready for an incremental copy-stream H2D restore on an inactive [`LoopPart`]. Returns
    /// `Ok(false)` for disabled, busy, or unavailable pinned staging, or active dormant KV recall
    /// (caller falls back cleanly to synchronous `import_snapshot`).
    pub(crate) fn ensure_async_h2d_ready(&self) -> Result<bool, EngError> {
        let ok = self.dormant.is_none() && self.cow_pool.is_none() && self.ngram.is_none();
        self.stage_owner.ensure_ready(&self.ctx, ok)
    }

    /// Starts an incremental copy-stream H2D restore of `snap` directly into an inactive
    /// [`LoopPart`]'s device state while active sequences continue decoding on `self.stream`.
    /// Callers must call [`Self::ensure_async_h2d_ready`] first.
    pub(crate) fn begin_part_h2d_restore(
        &self,
        part: &LoopPart,
        snap: &StateSnapshot,
    ) -> Result<crate::family::step::state::AsyncSnapshotImport, EngError> {
        self.stage_owner
            .begin_part_h2d_restore(&part.state, &self.stream, snap)
    }

    /// Advances an active copy-stream H2D restore on an inactive [`LoopPart`] by at most
    /// `max_chunks` pinned chunks. On completion (`Ok(true)`), records a handoff event on
    /// `copy_stream`, fences `self.stream` behind it (GPU-side, zero host stall), publishes
    /// `part.fed`, and releases the shared staging buffer.
    pub(crate) fn step_part_h2d_restore(
        &self,
        part: &mut LoopPart,
        imp: &mut crate::family::step::state::AsyncSnapshotImport,
        max_chunks: usize,
        blocking: bool,
    ) -> Result<bool, EngError> {
        let done = self.stage_owner.step_part_h2d_restore(
            (&part.state, &mut part.fed, &mut part.failed),
            &self.ctx,
            &self.stream,
            imp,
            max_chunks,
            blocking,
        )?;
        if done && part.derived.reset() {
            part.invalidate_graphs();
        }
        Ok(done)
    }

    /// Cancels an active copy-stream H2D restore on an inactive [`LoopPart`], draining pending
    /// pinned transfers, fencing `self.stream`, resetting `part.state`, and releasing the stage.
    pub(crate) fn abort_part_h2d_restore(
        &self,
        part: &mut LoopPart,
        imp: &mut crate::family::step::state::AsyncSnapshotImport,
    ) {
        self.stage_owner.abort_part_h2d_restore(
            (&part.state, &mut part.fed, &mut part.failed),
            &self.stream,
            imp,
        );
        if part.derived.reset() {
            part.invalidate_graphs();
        }
    }

    /// Exports the active sequence's delta-rule buffers and first `fed` KV positions into a
    /// self-contained host [`StateSnapshot`]. It uses bounded pinned async staging
    /// where available.
    pub(crate) fn export_snapshot(&self, fed: usize) -> Result<StateSnapshot, EngError> {
        let base = export_step_snapshot(
            &self.ctx,
            &self.stream,
            &self.state,
            self.dormant.as_deref(),
            self.active_cow.as_ref(),
            &self.stage_owner,
            fed,
        )?;
        input_rows::splice_ngram_export(base, &self.stream, self.ngram.as_ref())
    }

    /// Restores a host [`StateSnapshot`] into the active sequence's device buffers with bounded
    /// pinned async staging where available. It optionally records the restored prefix `tokens`
    /// into the active dormant causal chain so future demotions keep content-addressed
    /// chunk identity.
    pub(crate) fn import_snapshot(
        &mut self,
        snap: &StateSnapshot,
        tokens: Option<&[u32]>,
    ) -> Result<(), EngError> {
        let split = input_rows::split_ngram_opt(snap, self.ngram.as_ref())?;
        if self.derived.reset() {
            self.forget_records();
        }
        let (c, s, st, o) = (&self.ctx, &self.stream, &mut self.state, &self.stage_owner);
        let d = self.dormant.as_deref();
        let (p, a) = (self.cow_pool.as_ref(), self.active_cow.as_mut());
        let base = split.as_ref().map_or(snap, |(b, _, _)| b);
        if import_step_snapshot(c, s, st, d, p, a, o, base, tokens)? {
            self.forget_records();
        }
        let res = input_rows::finish_ngram(self.ngram.as_ref(), &self.state, &self.stream, split);
        self.rows.core.cur.set(0);
        res
    }

    pub(crate) fn warm_kept_from_snapshot(&self, snap: &StateSnapshot) -> Result<Kept, EngError> {
        input_rows::warm_kept_with_ngram(snap, self.ngram.as_ref())
    }

    pub(crate) fn open_session_park(
        &self,
        kv_cache: Option<&crate::family::kv_disk::Resolved>,
    ) -> Result<crate::family::session_park::OpenedSessionPark, EngError> {
        let o = (self.q8_kv, self.funded_sessions, kv_cache);
        StepDormantExecutor::open_park(
            &self.ctx,
            &self.spec,
            o,
            &self.dormant,
            self.vmm_ledger.as_ref().map(|a| &a.ledger),
        )
    }

    pub(crate) fn sync_for_reclaim(&self) -> Result<(), EngError> {
        self.stage_owner.synchronize_for_reclaim(&self.stream)
    }

    /// Reports whether full [`StateSnapshot`] export/import covers all active sequence state.
    pub(crate) fn supports_full_snapshot(&self) -> bool {
        self.has_hot_resident_state() && self.cow_pool.is_none()
    }

    /// Exposes `(state, stream)` for shared `PooledStepHost` parking/anchors, except while dormant
    /// KV recall splits state outside the resident planes.
    pub(crate) fn step_state_if_hot(&self) -> Option<(&State, &DeviceStream)> {
        (self.supports_full_snapshot() && self.ngram.is_none())
            .then_some((&self.state, &self.stream))
    }

    pub(crate) fn has_hot_resident_state(&self) -> bool {
        self.dormant.is_none() && !self.state.is_derived_ring()
    }

    pub(crate) fn save_cow_park_anchor(
        &self,
        park: &mut crate::family::session_park::SessionParkStore,
        key: &[u32],
        kind: crate::family::session_park::AnchorKind,
        cancel: &std::sync::atomic::AtomicBool,
    ) -> Result<bool, EngError> {
        let (a, st, d) = (
            self.active_cow.as_ref(),
            &self.state,
            self.dormant.as_deref(),
        );
        save_cow_park_anchor_opt(a, park, &self.ctx, &self.stream, st, d, key, kind, cancel)
    }

    pub(crate) fn restore_cow_park_anchor(
        &mut self,
        park: &mut crate::family::session_park::SessionParkStore,
        prompt: &[u32],
        limit: usize,
    ) -> Result<usize, EngError> {
        let (p, a, d) = (
            self.cow_pool.as_ref(),
            self.active_cow.as_mut(),
            self.dormant.as_deref(),
        );
        let n = restore_cow_park_anchor_opt(
            p,
            a,
            park,
            &self.ctx,
            &self.stream,
            &self.state,
            d,
            prompt,
            limit,
        )?;
        if n > 0 {
            self.forget_records();
        }
        Ok(n)
    }

    /// Resets derived pages, invalidates recorded graphs, and clears the step residual cursor
    /// after a snapshot or anchor state restore into the active device planes.
    pub(crate) fn after_state_import(&mut self) {
        if self.derived.reset() {
            self.forget_records();
        }
        self.rows.core.cur.set(0);
    }

    #[cfg(test)]
    pub(crate) fn park_save_anchor(
        &self,
        park: &mut crate::family::session_park::SessionParkStore,
        key: &[u32],
        kind: crate::family::session_park::AnchorKind,
        cancel: &std::sync::atomic::AtomicBool,
    ) -> Result<bool, EngError> {
        if self.dormant.is_some() {
            return Ok(false);
        }
        park.save_loop_step_anchor(&self.ctx, &self.stream, &self.state, key, kind, cancel)
    }

    #[cfg(test)]
    pub(crate) fn park_restore_anchor(
        &mut self,
        park: &mut crate::family::session_park::SessionParkStore,
        prompt: &[u32],
        limit: usize,
    ) -> Result<usize, EngError> {
        self.park_restore_anchor_inner(park, prompt, limit, false)
    }

    #[cfg(test)]
    pub(crate) fn park_restore_anchor_exact(
        &mut self,
        park: &mut crate::family::session_park::SessionParkStore,
        prompt: &[u32],
        limit: usize,
    ) -> Result<usize, EngError> {
        self.park_restore_anchor_inner(park, prompt, limit, true)
    }

    #[cfg(test)]
    fn park_restore_anchor_inner(
        &mut self,
        park: &mut crate::family::session_park::SessionParkStore,
        prompt: &[u32],
        limit: usize,
        allow_exact: bool,
    ) -> Result<usize, EngError> {
        if self.dormant.is_some() {
            return Ok(0);
        }
        let n = if allow_exact {
            park.restore_loop_step_anchor_exact(
                &self.ctx,
                &self.stream,
                &self.state,
                prompt,
                limit,
            )?
        } else {
            park.restore_loop_step_anchor(&self.ctx, &self.stream, &self.state, prompt, limit)?
        };
        if n > 0 {
            if self.derived.reset() {
                self.forget_records();
            }
            self.rows.core.cur.set(0);
        }
        Ok(n)
    }

    /// The direct trunk width qualified for this step. Planned opens derive it from the
    /// memory-funded session count. Direct opens retain the currently qualified composed width. The
    /// pooled host chunks larger caller windows exactly at this value.
    pub(crate) fn direct_window_rows(&self) -> usize {
        crate::family::step::qualified_direct_rows(
            self.funded_sessions
                .unwrap_or(crate::family::step::EXACT_BATCH_ROWS),
        )
    }

    /// Overrides multi-sequence batched decode window enablement for tests.
    #[cfg(test)]
    pub(crate) fn set_batched_window(&mut self, enabled: bool) {
        self.batched_window = enabled;
    }

    /// Overrides unnormed dense rotary batched-window enablement for tests.
    #[cfg(test)]
    pub(crate) fn set_batched_window_unnormed(&mut self, enabled: bool) {
        self.batched_window_unnormed = enabled;
    }

    /// Whether this step can run batched multi-sequence decode windows. Opt out with
    /// `FIFI_STEP_BATCHED_WINDOW=0`.
    pub(crate) fn can_batch_window(&self) -> bool {
        let (ad, dd) = (self.attn_dims, self.delta_dims);
        let dims = [ad.heads, ad.kv_heads, ad.head_dim, dd.key_dim, dd.value_dim];
        let flags = [
            self.q8_kv,
            self.batched_window,
            self.dq,
            self.exact_chunks,
            self.has_gate,
            self.batched_window_unnormed,
        ];
        self.direct_window_rows() >= 2
            && self.check_sessions().is_ok()
            && step_can_batch_window_caps(
                &self.spec,
                &self.layers,
                dims,
                flags,
                self.kv_transform,
                self.cow_pool.as_ref(),
                self.dormant.as_deref(),
            )
    }

    /// Steps two or more inactive sequence parts together in exact chunks at the runtime direct
    /// width. It draws each sequence's next token on the device from its own sampler.
    pub(crate) fn step_parts_drawn<F>(
        &mut self,
        parts: &mut [&mut LoopPart],
        tokens: &[u32],
        samplers: &[&Sampler],
        sampler_vocab: usize,
        mut gather_embeds: F,
    ) -> Result<Vec<u32>, EngError>
    where
        F: FnMut(&[u32]) -> Result<Vec<f32>, EngError>,
    {
        self.finish_moe_evict_mailbox_if_armed()?;
        let total = parts.len();
        let meta: Vec<_> = parts.iter().map(|p| (p.fed, p.cache_rows)).collect();
        let (positions, step_params) = prepare_window_step_params(
            self.family,
            self.shape.vocab,
            &meta,
            tokens,
            samplers.len(),
        )?;
        let direct = self.direct_window_rows();
        if direct < 2 {
            return Err(EngError::BadRequest(
                "a batched window needs a direct width of at least two rows".into(),
            ));
        }
        let prev_window_cap = self.window.as_ref().map(|w| w.cap);
        let head_rows = self.head_weight().n_rows();
        let window_cap = match WindowScratch::ensure(
            &mut self.window,
            &self.ctx,
            total.min(direct),
            sampler_vocab,
            head_rows,
            self.spec.delta_slots,
            self.spec.attend_slots,
        ) {
            Ok(w) => w.cap,
            Err(err) => {
                self.window_replays.clear_mut();
                return Err(err);
            }
        };
        if prev_window_cap != Some(window_cap) {
            self.window_replays.clear_mut();
        }
        if !self.q8_kv && self.window_kv_scratch.is_none() {
            let kv_bytes = direct * self.spec.heads_kv * self.spec.head_dim * F32;
            let a = OnDevice(&self.ctx);
            self.window_kv_scratch = Some((a.zeroed(kv_bytes)?, a.zeroed(kv_bytes)?));
        }

        let prev_steer_scale = if let Some(fs) = self.forward_steer.as_mut() {
            use crate::family::step::recipe::ForwardSteerConfig;
            let common = parts
                .first()
                .and_then(|p| p.forward_steer_scale)
                .unwrap_or(fs.default_scale);
            let common_bits = ForwardSteerConfig::normalized_scale_bits(common);
            if parts.iter().skip(1).any(|p| {
                ForwardSteerConfig::normalized_scale_bits(
                    p.forward_steer_scale.unwrap_or(fs.default_scale),
                ) != common_bits
            }) {
                return Err(EngError::BadRequest(format!(
                    "{}: batched window decode requires matching forward_steer scales across parts",
                    self.family
                )));
            }
            let prev = fs.scale;
            if ForwardSteerConfig::normalized_scale_bits(prev) != common_bits {
                fs.scale = common;
                if let Some(spec) = self.verify_spec.as_mut() {
                    spec.clear_graphs();
                }
            }
            Some(prev)
        } else {
            None
        };
        let drawn_res = (|| -> Result<Vec<u32>, EngError> {
            let mut drawn = Vec::with_capacity(total);
            for (start, len) in window_chunk_ranges(total, direct) {
                let chunk_embeds = gather_embeds(&tokens[start..start + len])?;
                let chunk = self.step_window_sub(
                    &mut parts[start..start + len],
                    &tokens[start..start + len],
                    &chunk_embeds,
                    &positions[start..start + len],
                    &step_params[start..start + len],
                    &samplers[start..start + len],
                    sampler_vocab,
                )?;
                drawn.extend(chunk);
            }
            Ok(drawn)
        })();
        if let (Some(fs), Some(prev)) = (self.forward_steer.as_mut(), prev_steer_scale) {
            fs.scale = prev;
        }
        drawn_res
    }

    #[allow(clippy::too_many_arguments)]
    fn step_window_sub(
        &mut self,
        parts: &mut [&mut LoopPart],
        tokens: &[u32],
        embeds: &[f32],
        positions: &[usize],
        step_params: &[StepParams],
        samplers: &[&Sampler],
        sampler_vocab: usize,
    ) -> Result<Vec<u32>, EngError> {
        let m = parts.len();
        let h = self.shape.hidden;
        if embeds.len() != m * h {
            return Err(EngError::BadRequest(format!(
                "{}: window decode expected {} embed floats, got {}",
                self.family,
                m * h,
                embeds.len()
            )));
        }
        for (part, params) in parts.iter_mut().zip(step_params) {
            part.params
                .write_at_enqueue(&self.stream, 0, &params.to_bytes())?;
        }
        prepare_window_cow(
            self.cow_pool.as_ref(),
            &self.ctx,
            &self.stream,
            parts
                .iter_mut()
                .zip(positions)
                .map(|(p, &pos)| (p.cow.as_mut(), pos)),
            m,
        )?;
        // `prepare_window_cow` can grow a VMM CoW pool automatically (`total_blocks` + backing
        // generation advance); sync graph generations before reading `window_replays`.
        self.sync_vmm_graph_generations();
        dormant_window_before_step(
            self.dormant.as_deref(),
            &self.ctx,
            &self.stream,
            parts
                .iter_mut()
                .zip(tokens.iter().zip(positions))
                .map(|(p, (&tok, &pos))| (&mut p.state, p.dormant_session.as_ref(), tok, pos)),
        )?;

        let window = self.window.as_ref().expect("ensured in caller");
        if self
            .spec
            .kv_pair
            .is_some_and(crate::family::step::is_packed_kv_pair)
        {
            window.ensure_packed_kv_tables(&self.ctx, self.spec.attend_slots)?;
        }
        let packed_kv_guard = window.packed_kv_tables.borrow();
        let (k_buf, v_buf) = self
            .rows
            .kv_q8
            .as_ref()
            .or(self.window_kv_scratch.as_ref())
            .expect("allocated in caller");
        let cow_buf_guard = self.cow_pool.as_ref().map(|p| p.window_rows_buf().borrow());
        let part_refs: Vec<_> = parts
            .iter()
            .map(|p| (&p.state, &p.params, p.cow.as_ref()))
            .collect();
        let window_leases = StepWindowVmmLeases::acquire(&self.spec, self.q8_kv, &part_refs)?;
        let walk_res = (|| -> Result<(), EngError> {
            let tables = build_step_window_tables(
                &self.ctx,
                &self.stream,
                window,
                packed_kv_guard.as_ref(),
                &self.spec,
                self.q8_kv,
                &part_refs,
                &window_leases,
                positions,
                self.cow_pool.as_ref(),
                cow_buf_guard.as_ref().and_then(|g| g.as_ref()),
                k_buf,
                v_buf,
            )?;

            self.rows.core.cur.set(0);
            self.rows.core.pending_forward_delta.set(false);
            self.rows.core.resid[0].write_at_enqueue(&self.stream, 0, &le_f32(embeds))?;
            let _guard = self.decode_heat_guard();
            let graph_eligible = self.window_graph_enabled
                && !self.trace_active.get()
                && !self.verify_window_active.get()
                && self.expert_store.is_none()
                && self.moe_heat.is_none()
                && self.spec.indexer.is_none()
                && tables.packed_slots.is_none()
                && self.gdn_form.allows_graph_capture()
                && parts.iter().all(|p| !p.state.is_vmm_f16());
            let c_pfx = tables.cascade_shared_prefix;
            let graph_key = graph_eligible
                .then(|| {
                    self.cow_pool
                        .as_ref()
                        .map_or(Some(0), |p| p.window_graph_cascade_key(m, c_pfx))
                })
                .flatten();
            if let Some(cascade_key) = graph_key {
                use crate::family::decode_step::window::{WindowGraphKey, run_window_graph};
                let cow_bytes = cow_buf_guard
                    .as_ref()
                    .and_then(|g| g.as_ref())
                    .map_or(0, DeviceBuffer::bytes);
                let cascade_on = cascade_key > 0;
                let steer_scale_bits = self.forward_steer.as_ref().map_or(0, |fs| {
                    crate::family::step::recipe::ForwardSteerConfig::normalized_scale_bits(fs.scale)
                });
                let key = WindowGraphKey::new(
                    m,
                    window.cap,
                    cow_bytes,
                    cascade_key,
                    self.q8_kv,
                    steer_scale_bits,
                );
                let end_cur = run_window_graph(
                    &self.window_replays,
                    &self.window_cow_buf_bytes,
                    &self.ctx,
                    &self.stream,
                    key,
                    || {
                        walk::visits(&mut WindowWalk(self, &tables, &part_refs), m, 0, |_, _| {
                            Ok(())
                        })?;
                        Ok(self.rows.core.cur.get())
                    },
                    || self.record_vmm_graph_fences(),
                    || {
                        if cascade_on && let Some(pool) = self.cow_pool.as_ref() {
                            for l in &self.layers {
                                if let Mixer::Attend { slot, .. } = &l.mixer
                                    && self
                                        .attn_slot_dims
                                        .get(*slot)
                                        .copied()
                                        .unwrap_or(self.attn_dims)
                                        .row_splits
                                        >= 2
                                {
                                    pool.record_cascade_dispatch(m, c_pfx);
                                }
                            }
                        }
                    },
                )?;
                self.rows.core.cur.set(end_cur);
                Ok(())
            } else {
                walk::visits(&mut WindowWalk(self, &tables, &part_refs), m, 0, |_, _| {
                    Ok(())
                })
            }
        })();
        let fence_res = window_leases.finish_on(&self.ctx, &self.stream);
        walk_res?;
        fence_res?;
        if let Some(store) = &self.expert_store {
            store.note_window_sessions(m);
        }
        self.finish_moe_heat_step(false)?;

        let final_resid = &self.rows.core.resid[self.rows.core.cur.get()];
        let output_norm = self.output_norm_buf().ok_or_else(|| {
            EngError::BadRequest(format!(
                "{}: batched window decode requires output_norm.weight",
                self.family
            ))
        })?;
        let drawn = finish_window_draw_and_status(
            &self.ctx,
            &self.stream,
            window,
            self.head_weight(),
            output_norm,
            final_resid,
            &self.rows.core.normed,
            &self.rows.core.normed_q8,
            h,
            self.shape.eps,
            self.softcap,
            positions,
            samplers,
            sampler_vocab,
            parts.iter().map(|p| &p.params),
        )?;
        for part in parts.iter_mut() {
            part.fed += 1;
        }
        dormant_window_after_step(
            self.dormant.as_deref(),
            &self.ctx,
            &self.stream,
            parts
                .iter_mut()
                .zip(positions)
                .map(|(p, &pos)| (&mut p.state, p.dormant_session.as_ref(), pos)),
        )?;
        Ok(drawn)
    }
}

#[cfg(all(test, feature = "native-cuda"))]
mod sparse_window_tests;
