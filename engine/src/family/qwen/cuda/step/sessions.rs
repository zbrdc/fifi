//! Pooled multi-sequence state and batched decode windows for [`LoopStep`].
//!
//! Mirrors the specialist [`QwenResidentStep`] pooled-sessions design directly on the shared
//! `family::step` trunk:
//! - [`LoopPart`] owns one sequence's per-visit KV/DeltaNet [`State`], 32-byte `StepParams`
//!   buffer, recorded single-token CUDA graphs (`replay` and `tail_replay`), and logical fed
//!   token count. Swapping a part in/out is a pure handle exchange with zero device work.
//! - [`LoopStep::grow_part`] reallocates a part's KV planes on demand while preserving every
//!   already-written position (head-major codes+scales for `Int8G32`, cell-major for `F16`) and
//!   all recurrent/conv state.
//! - [`LoopStep::step_parts_drawn`] steps 2..=16 concurrent sequences through all trunk visits in
//!   one batched pass, sharing norms, dense projections, routed MoE (`moe::forward_on`), shared
//!   FFN, final norm, and LM head while dispatching per-sequence DeltaNet and Attention via the
//!   existing `multi_row` CUDA kernels and drawing each sequence's next token on device via
//!   [`WindowScratch`].

use std::ops::Range;

use super::*;
use crate::family::decode_step::draw::route;
use crate::family::decode_step::window::{
    WINDOW_MAX_ROWS, WindowScratch, batched_window_enabled, window_chunk_ranges,
};
use crate::family::kv_format::{KvFormat, KvRowShape};
use crate::family::sampler::Sampler;
use crate::family::step::delta::{DeltaNames, Rule as DeltaRule, RuleNames as DeltaRuleNames};
use crate::family::step::layout::{AttentionSpec, KV_INT8_G32, RecurrentKind, StepStateLayout};
use crate::family::step::recipe::{Layer, Mixer, Site, Walk};
use crate::family::step::rows::{Cuda as CudaDev, Device, Out as StepOut, Rows as StepRows};
use crate::family::step::scratch::{Alloc, OnDevice, Zeroed};
use crate::family::step::state::{SnapshotShape, StateSnapshot};
use crate::family::step::walk::{self, Half, Visits};
use crate::kernels::cuda::resident::add_rmsnorm_q8::AddNormQ8Call;
use crate::kernels::cuda::resident::attn_decode::{AttnSpan, AttnSplit};
use crate::kernels::cuda::resident::attn_decode_q8::{
    AttnQ8Shape, GROUP, attn_q8_part_bytes, attn_q8_part_bytes_for,
};
use crate::kernels::cuda::resident::attn_prep::{HEAD_DIM, RopeParams};
use crate::kernels::cuda::resident::gdn_conv::ConvShape;
use crate::kernels::cuda::resident::gdn_delta::{DeltaShape, DeltaWeights};
use crate::kernels::cuda::resident::kv8_append::{Kv8CodeScale, Kv8Shape};
use crate::kernels::cuda::resident::multi_row::{
    Append16MultiCall, AppendMultiCall, ConvMultiCall, DecodeMultiCall, DeltaMultiCall, KvRow,
    KvRows, PrepMultiCall, StateRows,
};
use crate::kernels::cuda::resident::shortlist;

/// Opt-out switch for batched multi-sequence decode windows in shared [`LoopStep`]
/// (enabled by default; set `FIFI_STEP_BATCHED_WINDOW=0`/`false`/`off`/`no` to time-slice).
pub(crate) const STEP_BATCHED_WINDOW_VAR: &str = "FIFI_STEP_BATCHED_WINDOW";

/// Opt-out switch for pooled multi-session serving in shared [`LoopStep`]
/// (enabled by default; set `FIFI_STEP_POOLED_SESSIONS=0`/`false`/`off`/`no` for `serial_reuse`).
pub(crate) const STEP_POOLED_SESSIONS_VAR: &str = "FIFI_STEP_POOLED_SESSIONS";

/// Opt-out switch for bounded double-buffered pinned host staging on [`LoopStep`] prefix
/// snapshot export/import (enabled by default; set `FIFI_STEP_PINNED_STAGE=0` for pageable A/B).
pub(crate) const STEP_PINNED_STAGE_VAR: &str = "FIFI_STEP_PINNED_STAGE";

pub(super) fn step_batched_window_from_env() -> bool {
    batched_window_enabled(std::env::var(STEP_BATCHED_WINDOW_VAR).ok().as_deref())
}

pub(crate) fn step_pooled_sessions_from_env() -> bool {
    batched_window_enabled(std::env::var(STEP_POOLED_SESSIONS_VAR).ok().as_deref())
}

pub(super) fn step_pinned_stage_from_env() -> bool {
    batched_window_enabled(std::env::var(STEP_PINNED_STAGE_VAR).ok().as_deref())
}

/// Numerical path identity for host prefix snapshots captured from a [`LoopStep`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct LoopPrefixPath {
    q8_kv: bool,
    delta_slots: usize,
    attend_slots: usize,
    heads_kv: usize,
    head_dim: usize,
}

/// One sequence's carried device state and recorded single-row graphs when hosted by
/// [`crate::family::pooled_sessions::PooledSessions`].
pub(crate) struct LoopPart {
    // Declaration order is drop order: recorded graphs drop before the state and params buffers
    // whose device addresses they bake in.
    replay: Replay<usize>,
    tail_replay: Replay<usize>,
    state: State,
    params: DeviceBuffer,
    dormant_session: Option<DormantSessionGuard>,
    expert_generation: u64,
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

    /// Drops any recorded single-token CUDA graphs held by this sequence part.
    pub(crate) fn invalidate_graphs(&mut self) {
        self.replay = Replay::default();
        self.tail_replay = Replay::default();
    }
}

struct LoopWindowTables<'b> {
    conv: Vec<StateRows<'b>>,
    rec: Vec<StateRows<'b>>,
    kv: Vec<KvRows<'b>>,
    k_rows: DeviceRange<'b>,
    v_rows: DeviceRange<'b>,
}

struct WindowWalk<'m, 'a, 'b>(&'m LoopStep<'a>, &'m LoopWindowTables<'b>);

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

    fn mix_attend_multi(&self, stem: &str, slot: usize, n: usize) -> Result<(), EngError> {
        let step = self.0;
        let io = step.io(false);
        let resolved = attend::resolve(&io.map(), stem, step.attn_dims)?;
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
        let inv_freq = bytes_range(&step.inv_freq, (resolved.rot_dims / 2) * F32)?;
        step.ctx.attn_prep_multi(
            &step.stream,
            PrepMultiCall {
                n_head: hq,
                n_kv_head: hkv,
                n_rot: resolved.rot_dims,
                ld,
                rope: RopeParams {
                    eps: resolved.eps,
                    rope_base: resolved.freq_base,
                },
                proj,
                q_norm: resolved.q_norm.slice(0, hd * F32)?,
                k_norm: resolved.k_norm.slice(0, hd * F32)?,
                k_rows: self.1.k_rows,
                v_rows: self.1.v_rows,
                q: query,
                rows: kv_table,
                inv_freq: Some(inv_freq),
            },
        )?;
        if step.q8_kv {
            step.ctx.kv8_append_multi(
                &step.stream,
                AppendMultiCall {
                    shape: Kv8Shape::linear(1, hkv, hd, 1, Kv8CodeScale::StoredHalf),
                    k: self.1.k_rows,
                    v: self.1.v_rows,
                    rows: kv_table,
                },
            )?;
        } else {
            step.ctx.kv16_append_multi(
                &step.stream,
                Append16MultiCall {
                    n_kv_head: hkv,
                    head_dim: hd,
                    k: self.1.k_rows,
                    v: self.1.v_rows,
                    rows: kv_table,
                },
            )?;
        }
        let split = AttnSplit {
            max_splits: resolved.row_splits,
            min_keys: AttnSplit::Q8.min_keys,
        };
        let part_bytes = if step.q8_kv {
            attn_q8_part_bytes_for(n, hq, hd, split.max_splits)?
        } else {
            attn_q8_part_bytes(n, hkv, hd, split.max_splits)?
        };
        let attended_buf = step.rows.attn_out();
        let attended_f32 = bytes_range(attended_buf, n * width * F32)?;
        let call = DecodeMultiCall {
            shape: AttnQ8Shape {
                m: n,
                n_head: hq,
                n_kv_head: hkv,
                head_dim: hd,
                cells: 1,
                ld,
            },
            span: AttnSpan::FULL,
            split,
            scale: resolved.scale,
            q: query,
            proj: Some(proj),
            rows: kv_table,
            part: bytes_range(&step.rows.part, part_bytes)?,
            out: attended_f32,
        };
        if step.q8_kv {
            step.ctx.attn_decode_q8_multi(&step.stream, call)?;
        } else {
            step.ctx.attn_decode_multi(&step.stream, call)?;
        }
        let attended_rows = StepRows::both(&step.rows.q8a, attended_buf);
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
                Mixer::Attend {
                    scoring: attend::Scoring::Rotary { stem },
                    slot,
                } => self.mix_attend_multi(stem, *slot, n),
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
    fn state_layout_for(&self, cells: usize) -> Result<StepStateLayout, EngError> {
        let recurrent = (self.spec.delta_slots > 0).then_some((
            RecurrentKind::DeltaNet,
            self.spec.ring_floats,
            self.spec.record_floats,
        ));
        let fmt = if self.q8_kv {
            KV_INT8_G32
        } else {
            KvFormat::F16
        };
        let row_shape = KvRowShape {
            heads_kv: self.spec.heads_kv as u64,
            head_dim: self.spec.head_dim as u64,
        };
        StepStateLayout::from_step_layers(cells, &self.layers, recurrent, |_, _| {
            Ok(AttentionSpec::uniform(fmt, row_shape, None))
        })
    }

    /// Whether this step can host multiple sessions through [`crate::family::pooled_sessions::PooledSessions`].
    pub(crate) fn check_sessions(&self) -> Result<(), EngError> {
        if let Some(d) = &self.dormant
            && d.mode() != DormantMode::Exact
        {
            return Err(EngError::BadRequest(
                "engine config: max_seqs above 1 with dormant KV recall requires FIFI_KV_DORMANT_MODE=exact"
                    .into(),
            ));
        }
        for layer in &self.layers {
            if !matches!(layer.site, Site::Plain | Site::Routed { .. }) {
                return Err(EngError::BadRequest(
                    "engine config: max_seqs above 1 requires plain or routed residual sites".into(),
                ));
            }
            match &layer.mixer {
                Mixer::Delta { names, .. }
                    if matches!(names.rule, DeltaRuleNames::Heads { .. }) => {}
                Mixer::Attend {
                    scoring: attend::Scoring::Rotary { .. },
                    ..
                } => {}
                _ => {
                    return Err(EngError::BadRequest(
                        "engine config: max_seqs above 1 requires rotary attention and per-head DeltaNet"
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
        let layout = self.state_layout_for(cells)?;
        let state = State::from_layout(&Zeroed(OnDevice(&self.ctx)), &layout)?;
        let params = self.ctx.upload(&[0u8; STEP_PARAMS_BYTES])?;
        let dormant_session = self
            .dormant
            .as_ref()
            .map(StepDormantExecutor::new_session_guard)
            .transpose()?;
        Ok(LoopPart {
            replay: Replay::default(),
            tail_replay: Replay::default(),
            state,
            params,
            dormant_session,
            expert_generation: self.expert_generation,
            cache_rows: cells,
            fed: 0,
            failed: false,
        })
    }

    /// Exchanges the step's active sequence state and recorded graphs with `part` (zero device work).
    pub(crate) fn swap_part(&mut self, part: &mut LoopPart) {
        if part.expert_generation != self.expert_generation {
            part.invalidate_graphs();
            part.expert_generation = self.expert_generation;
        }
        std::mem::swap(&mut self.replay, &mut part.replay);
        std::mem::swap(&mut self.tail_replay, &mut part.tail_replay);
        std::mem::swap(&mut self.state, &mut part.state);
        std::mem::swap(&mut self.params, &mut part.params);
        std::mem::swap(&mut self.active_dormant_session, &mut part.dormant_session);
        std::mem::swap(&mut self.cache_rows, &mut part.cache_rows);
        if let Some(d) = &self.dormant {
            let sid = self
                .active_dormant_session
                .as_ref()
                .map_or(0, DormantSessionGuard::session_id);
            let res = d.select_session(sid);
            debug_assert!(
                res.is_ok(),
                "swap_part select_session({sid}) failed: {res:?}"
            );
        }
    }

    /// Grows an inactive sequence `part` to `cells` KV positions, preserving its delta-rule state
    /// and first `part.fed` KV positions. Drops any recorded graphs that baked the old addresses.
    pub(crate) fn grow_part(&mut self, part: &mut LoopPart, cells: usize) -> Result<(), EngError> {
        self.check_sessions()?;
        if let Some(d) = &self.dormant
            && part.fed > 0
        {
            let prev_sid = d.active_session_id();
            let part_sid = part
                .dormant_session
                .as_ref()
                .map_or(0, DormantSessionGuard::session_id);
            d.select_session(part_sid)?;
            let res = d.ensure_hot_through_state(&self.ctx, &self.stream, &part.state, part.fed);
            let restore_res = d.select_session(prev_sid);
            res?;
            restore_res?;
        }
        self.stream.synchronize()?;
        let layout = self.state_layout_for(cells)?;
        let grown = part
            .state
            .grow_cuda(&self.ctx, &self.stream, &layout, part.fed)?;
        part.replay = Replay::default();
        part.tail_replay = Replay::default();
        part.state = grown;
        part.cache_rows = cells;
        Ok(())
    }

    /// Device bytes occupied by one sequence part holding `cells` KV positions.
    pub(crate) fn part_bytes_at(&self, cells: usize) -> u64 {
        self.state_layout_for(cells)
            .and_then(|layout| layout.standalone_bytes())
            .map_or(u64::MAX, |bytes| {
                bytes.saturating_add(STEP_PARAMS_BYTES as u64)
            })
    }

    /// Free device memory now, or `None` when the card cannot be queried.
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
        self.state.snapshot_shape()
    }

    /// The choices this step resolved at open that change the numbers it computes, in words:
    /// the cache form, the projection routes of a decode row and of a prefill chunk, the rows of
    /// a chunk and the routing of a two-stream range. A prefix kept outside the process is named
    /// by them, so a load that computes otherwise never reads one.
    pub(crate) fn numeric_path(&self) -> String {
        format!(
            "kv {}; decode projections {}; chunk projections {}; prefill rows {PREFILL_ROWS}; routing {:?}",
            if self.q8_kv { "int8-g32" } else { "f16" },
            if self.dq {
                "f32 decode matvec"
            } else {
                "q8_1 matvec"
            },
            if self.exact_chunks {
                "dequantizing gemm"
            } else {
                "mmq"
            },
            self.routing,
        )
    }

    /// Whether dormant KV recall runs: it keeps part of the cache in places a prefix snapshot
    /// does not copy.
    pub(crate) fn dormant_recall(&self) -> bool {
        self.dormant.is_some()
    }

    /// Lazily initializes the bounded 16 MiB pinned staging buffer when enabled; falls back to
    /// pageable transfers if pinned host allocation fails under tight host memory or if an
    /// incremental copy-stream H2D restore currently owns the stage.
    fn with_snapshot_stage<T>(
        &self,
        f: impl FnOnce(&mut crate::family::step::state::SnapshotStage) -> Result<T, EngError>,
    ) -> Option<Result<T, EngError>> {
        if !self.pinned_stage_enabled || self.snapshot_stage_busy.get() {
            return None;
        }
        let mut slot = self.snapshot_stage.borrow_mut();
        if slot.is_none() {
            match crate::family::step::state::SnapshotStage::new(&self.ctx) {
                Ok(stage) => *slot = Some(stage),
                Err(_) => return None,
            }
        }
        slot.as_mut().map(f)
    }

    /// Lazily ensures the bounded 16 MiB pinned stage, dedicated copy stream, and handoff event
    /// are ready for an incremental copy-stream H2D restore on an inactive [`LoopPart`].
    /// Returns `Ok(false)` when pinned staging is disabled, busy, unavailable, or dormant KV
    /// recall is active (caller falls back cleanly to synchronous `import_snapshot`).
    pub(crate) fn ensure_async_h2d_ready(&self) -> Result<bool, EngError> {
        if !self.pinned_stage_enabled
            || self.snapshot_stage_busy.get()
            || self.dormant.is_some()
        {
            return Ok(false);
        }
        {
            let mut stage_slot = self.snapshot_stage.borrow_mut();
            if stage_slot.is_none() {
                match crate::family::step::state::SnapshotStage::new(&self.ctx) {
                    Ok(stage) => *stage_slot = Some(stage),
                    Err(_) => return Ok(false),
                }
            }
        }
        {
            let mut cs = self.copy_stream.borrow_mut();
            if cs.is_none() {
                *cs = Some(self.ctx.stream()?);
            }
        }
        {
            let mut ev = self.copy_handoff.borrow_mut();
            if ev.is_none() {
                *ev = Some(self.ctx.event()?);
            }
        }
        Ok(true)
    }

    /// Starts an incremental copy-stream H2D restore of `snap` directly into an inactive
    /// [`LoopPart`]'s device state while active sequences continue decoding on `self.stream`.
    /// Callers must call [`Self::ensure_async_h2d_ready`] first.
    pub(crate) fn begin_part_h2d_restore(
        &self,
        part: &LoopPart,
        snap: &StateSnapshot,
    ) -> Result<crate::family::step::state::AsyncSnapshotImport, EngError> {
        let imp = part.state.begin_cuda_snapshot_import_async(snap)?;
        // Order copy_stream after any queued resize/reset (cuMemsetD8Async) on self.stream
        // targeting `part.state` (GPU-side wait, zero host stall) to prevent a WAW hazard
        // where a delayed compute-stream reset overwrites copy-stream H2D writes.
        if let (Some(copy_stream), Some(handoff)) = (
            self.copy_stream.borrow().as_ref(),
            self.copy_handoff.borrow().as_ref(),
        ) {
            self.stream.record(handoff)?;
            copy_stream.wait(handoff)?;
        }
        self.snapshot_stage_busy.set(true);
        Ok(imp)
    }

    /// Advances an active copy-stream H2D restore on an inactive [`LoopPart`] by at most
    /// `max_chunks` pinned chunks. On completion (`Ok(true)`), records a [`DeviceEvent`] on
    /// `copy_stream`, fences `self.stream` behind it (GPU-side, zero host stall), publishes
    /// `part.fed`, and releases the shared staging buffer.
    pub(crate) fn step_part_h2d_restore(
        &self,
        part: &mut LoopPart,
        imp: &mut crate::family::step::state::AsyncSnapshotImport,
        max_chunks: usize,
        blocking: bool,
    ) -> Result<bool, EngError> {
        let cs_ref = self.copy_stream.borrow();
        let ev_ref = self.copy_handoff.borrow();
        let mut stage_ref = self.snapshot_stage.borrow_mut();
        let (Some(copy_stream), Some(handoff), Some(stage)) =
            (cs_ref.as_ref(), ev_ref.as_ref(), stage_ref.as_mut())
        else {
            self.snapshot_stage_busy.set(false);
            return Err(EngError::BadRequest(
                "async H2D restore stepped without initialized copy stream or stage".into(),
            ));
        };
        let done = match imp.step(&part.state, &self.ctx, copy_stream, stage, max_chunks, blocking)
        {
            Ok(done) => done,
            Err(err) => {
                imp.abort(&part.state, copy_stream, &self.stream, handoff, stage);
                part.fed = 0;
                part.failed = false;
                self.snapshot_stage_busy.set(false);
                return Err(err);
            }
        };
        if done {
            copy_stream.record(handoff)?;
            self.stream.wait(handoff)?;
            part.fed = imp.fed();
            part.failed = false;
            self.snapshot_stage_busy.set(false);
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
        let cs_ref = self.copy_stream.borrow();
        let ev_ref = self.copy_handoff.borrow();
        let mut stage_ref = self.snapshot_stage.borrow_mut();
        if let (Some(copy_stream), Some(handoff), Some(stage)) =
            (cs_ref.as_ref(), ev_ref.as_ref(), stage_ref.as_mut())
        {
            imp.abort(&part.state, copy_stream, &self.stream, handoff, stage);
        }
        part.fed = 0;
        part.failed = false;
        self.snapshot_stage_busy.set(false);
    }

    /// Exports the active sequence's delta-rule buffers and first `fed` KV positions into a
    /// self-contained host [`StateSnapshot`], using bounded pinned async staging when available.
    pub(crate) fn export_snapshot(&self, fed: usize) -> Result<StateSnapshot, EngError> {
        if let Some(d) = &self.dormant {
            if d.is_compacted() {
                return Err(EngError::BadRequest(
                    "prefix snapshot export is not supported while dormant KV pool is compacted"
                        .into(),
                ));
            }
            if fed > 0 {
                d.ensure_hot_through_state(&self.ctx, &self.stream, &self.state, fed)?;
            }
        }
        if let Some(res) = self.with_snapshot_stage(|stage| {
            self.state
                .export_cuda_snapshot_staged(&self.ctx, &self.stream, stage, fed)
        }) {
            return res;
        }
        self.state.export_cuda_snapshot(&self.stream, fed)
    }

    /// Restores a host [`StateSnapshot`] into the active sequence's device buffers using bounded
    /// pinned async staging when available, optionally recording the restored prefix `tokens` into
    /// the active dormant causal chain so future demotions keep content-addressed chunk identity.
    pub(crate) fn import_snapshot(
        &mut self,
        snap: &StateSnapshot,
        tokens: Option<&[u32]>,
    ) -> Result<(), EngError> {
        if let Some(d) = &self.dormant
            && d.is_compacted()
        {
            d.reset(&self.ctx, &self.stream, &mut self.state)?;
        }
        if let Some(res) = self.with_snapshot_stage(|stage| {
            self.state
                .import_cuda_snapshot_staged(&self.ctx, &self.stream, stage, snap)
        }) {
            res?;
        } else {
            self.state.import_cuda_snapshot(&self.stream, snap)?;
        }
        if let Some(d) = &self.dormant {
            d.note_imported_snapshot(&self.ctx, &self.stream, &mut self.state, tokens, snap.fed())?;
            self.forget_records();
        }
        self.rows.core.cur.set(0);
        Ok(())
    }

    pub(crate) fn open_session_park(
        &self,
    ) -> Result<Option<crate::family::session_park::SessionParkStore>, EngError> {
        crate::family::session_park::SessionParkStore::from_loop_step_env(
            &self.ctx, &self.spec, self.q8_kv,
        )
    }

    pub(crate) fn sync_for_reclaim(&self) -> Result<(), EngError> {
        self.stream.synchronize()
    }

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

    pub(crate) fn park_restore_anchor(
        &mut self,
        park: &mut crate::family::session_park::SessionParkStore,
        prompt: &[u32],
        limit: usize,
    ) -> Result<usize, EngError> {
        if self.dormant.is_some() {
            return Ok(0);
        }
        let n =
            park.restore_loop_step_anchor(&self.ctx, &self.stream, &self.state, prompt, limit)?;
        if n > 0 {
            self.rows.core.cur.set(0);
        }
        Ok(n)
    }

    /// Whether this step can run batched multi-sequence decode windows (up to 16 rows in one trunk
    /// pass). Opt out with `FIFI_STEP_BATCHED_WINDOW=0`.
    pub(crate) fn can_batch_window(&self) -> bool {
        let gqa_ok = self.attn_dims.heads == self.attn_dims.kv_heads * GROUP
            || (self.q8_kv && self.attn_dims.heads == self.attn_dims.kv_heads * 4);
        self.batched_window
            && self.check_sessions().is_ok()
            && self.layers.iter().all(|l| matches!(l.site, Site::Plain))
            && !self.dq
            && !self.exact_chunks
            && self.attn_dims.head_dim == HEAD_DIM
            && gqa_ok
            && (self.spec.delta_slots == 0
                || (self.delta_dims.key_dim == 128 && self.delta_dims.value_dim == 128))
    }

    /// Steps two or more inactive sequence parts together in batched windows of up to 16 rows and
    /// draws each sequence's next token on the device from its own sampler.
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
        if total < 2 || total != tokens.len() || total != samplers.len() {
            return Err(EngError::BadRequest(
                "window decode requires at least 2 parts with matching tokens and samplers"
                    .to_owned(),
            ));
        }
        let mut positions = Vec::with_capacity(total);
        let mut step_params = Vec::with_capacity(total);
        for (part, &tok) in parts.iter().zip(tokens) {
            if tok as usize >= self.shape.vocab {
                return Err(EngError::BadRequest(format!(
                    "{}: window decode token {tok} is outside vocabulary {}",
                    self.family, self.shape.vocab
                )));
            }
            let pos = part.fed;
            if pos >= part.cache_rows {
                return Err(EngError::ContextLimit(format!(
                    "{}: window decode position {pos} reaches {} cells",
                    self.family, part.cache_rows
                )));
            }
            let tok_i = i32::try_from(tok).map_err(|_| {
                EngError::BadRequest(format!("window decode: token {tok} overflows i32"))
            })?;
            let pos_i = i32::try_from(pos).map_err(|_| {
                EngError::BadRequest(format!("window decode: position {pos} overflows i32"))
            })?;
            step_params.push(StepParams::new(tok_i, pos_i)?);
            positions.push(pos);
        }
        WindowScratch::ensure(
            &mut self.window,
            &self.ctx,
            total.min(WINDOW_MAX_ROWS),
            sampler_vocab,
            self.head.n_rows(),
            self.spec.delta_slots,
            self.spec.attend_slots,
        )?;
        if !self.q8_kv && self.window_kv_scratch.is_none() {
            let kv_bytes = WINDOW_MAX_ROWS * self.spec.heads_kv * self.spec.head_dim * F32;
            let a = OnDevice(&self.ctx);
            self.window_kv_scratch = Some((a.zeroed(kv_bytes)?, a.zeroed(kv_bytes)?));
        }

        let mut drawn = Vec::with_capacity(total);
        for (start, len) in window_chunk_ranges(total) {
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
        let delta_slots = self.spec.delta_slots;
        let attend_slots = self.spec.attend_slots;
        let ring_bytes = self.spec.ring_floats * F32;
        let record_bytes = self.spec.record_floats * F32;
        let (hkv, hd) = (self.spec.heads_kv, self.spec.head_dim);

        for (part, params) in parts.iter_mut().zip(step_params) {
            part.params
                .write_at_enqueue(&self.stream, 0, &params.to_bytes())?;
        }

        if let Some(d) = &self.dormant {
            let prev_sid = d.active_session_id();
            let mut recall_err = None;
            for (part, (&tok, &pos)) in parts.iter_mut().zip(tokens.iter().zip(positions)) {
                let part_sid = part
                    .dormant_session
                    .as_ref()
                    .map_or(0, DormantSessionGuard::session_id);
                if let Err(err) = d
                    .select_session(part_sid)
                    .and_then(|()| {
                        d.note_tokens(&self.ctx, &self.stream, &mut part.state, pos, &[tok])
                    })
                    .and_then(|()| {
                        d.ensure_hot_through_state(&self.ctx, &self.stream, &part.state, pos + 1)
                    })
                {
                    recall_err = Some(err);
                    break;
                }
            }
            let restore_res = d.select_session(prev_sid);
            if let Some(err) = recall_err {
                return Err(err);
            }
            restore_res?;
        }

        let window = self.window.as_ref().expect("ensured in caller");
        let mut state_layers = Vec::with_capacity(delta_slots * 2);
        for slot in 0..delta_slots {
            let mut row_ranges = Vec::with_capacity(m);
            for part in parts.iter() {
                let (rings, _) = part.state.delta_buffers_opt().ok_or_else(|| {
                    EngError::BadRequest(format!("{}: missing delta ring buffers", self.family))
                })?;
                row_ranges.push(rings.range(slot * ring_bytes, ring_bytes)?);
            }
            state_layers.push(row_ranges);
        }
        for slot in 0..delta_slots {
            let mut row_ranges = Vec::with_capacity(m);
            for part in parts.iter() {
                let (_, records) = part.state.delta_buffers_opt().ok_or_else(|| {
                    EngError::BadRequest(format!("{}: missing delta record buffers", self.family))
                })?;
                row_ranges.push(records.range(slot * record_bytes, record_bytes)?);
            }
            state_layers.push(row_ranges);
        }
        let mut state_built =
            self.ctx
                .state_rows_layers(&self.stream, &window.state_tables, &state_layers)?;
        let rec = state_built.split_off(delta_slots);
        let conv = state_built;

        let mut kv_layers = Vec::with_capacity(attend_slots);
        for slot in 0..attend_slots {
            let mut rows = Vec::with_capacity(m);
            for part in parts.iter() {
                let cache = part.state.cache(slot)?;
                let spec = part.state.visit_spec(slot)?;
                let (k_codes, k_scales, v_codes, v_scales) = if self.q8_kv {
                    let k_so = spec.k_scales_offset;
                    let v_so = spec.v_scales_offset;
                    (
                        cache.k.range(0, k_so)?,
                        cache.k.range(k_so, cache.k.bytes() - k_so)?,
                        cache.v.range(0, v_so)?,
                        cache.v.range(v_so, cache.v.bytes() - v_so)?,
                    )
                } else {
                    let k = cache.k.range(0, cache.k.bytes())?;
                    let v = cache.v.range(0, cache.v.bytes())?;
                    (k, k, v, v)
                };
                rows.push(KvRow {
                    k_codes,
                    k_scales,
                    v_codes,
                    v_scales,
                    step: part.params.range(0, STEP_PARAMS_BYTES)?,
                    cells: spec.physical_rows,
                });
            }
            kv_layers.push(rows);
        }
        let kv = self
            .ctx
            .kv_rows_layers(&self.stream, &window.kv_tables, &kv_layers)?;

        let kv_row_bytes = m * hkv * hd * F32;
        let (k_buf, v_buf) = if let Some((k, v)) = &self.rows.kv_q8 {
            (k, v)
        } else {
            let (k, v) = self
                .window_kv_scratch
                .as_ref()
                .expect("allocated in caller");
            (k, v)
        };
        let tables = LoopWindowTables {
            conv,
            rec,
            kv,
            k_rows: k_buf.range(0, kv_row_bytes)?,
            v_rows: v_buf.range(0, kv_row_bytes)?,
        };

        self.rows.core.cur.set(0);
        self.rows.core.resid[0].write_at_enqueue(&self.stream, 0, &le_f32(embeds))?;
        {
            let _guard = self.decode_heat_guard();
            walk::visits(&mut WindowWalk(self, &tables), m, 0, |_, _| Ok(()))?;
        }
        self.finish_moe_heat_step(false)?;

        let final_resid = &self.rows.core.resid[self.rows.core.cur.get()];
        let norm_w = self.output_norm.range(0, h * F32)?;
        let q8_bytes = q8_1_bytes(h, m)
            .ok_or_else(|| EngError::BadRequest("window decode: q8 norm bytes overflow".into()))?;
        self.ctx.add_rmsnorm_q8(
            &self.stream,
            AddNormQ8Call {
                rows: m,
                n: h,
                eps: self.shape.eps,
                h: final_resid.range(0, m * h * F32)?,
                delta: None,
                weight: norm_w,
                norm_out: self.rows.core.normed.range(0, m * h * F32)?,
                q8: self.rows.core.normed_q8.range(0, q8_bytes)?,
            },
        )?;
        let logits_range = window.logits.range(0, m * window.head_rows * F32)?;
        self.ctx.matvec_native_invariant(
            &self.stream,
            self.head,
            self.rows.core.normed_q8.range(0, q8_bytes)?,
            logits_range,
            m,
        )?;
        let routes: Vec<_> = positions
            .iter()
            .zip(samplers)
            .map(|(&pos, sampler)| route(sampler, pos as u64, shortlist::WIDE_K, sampler_vocab))
            .collect();
        let drawn = window
            .draw
            .draw(&self.ctx, &self.stream, &window.logits, &routes)?;

        let mut fault = 0i32;
        for part in parts.iter() {
            let mut word = [0u8; 4];
            part.params
                .read_at(&self.stream, OFFSET_STATUS, &mut word)?;
            let status = i32::from_le_bytes(word);
            if status != 0 && fault == 0 {
                fault = status;
            }
        }
        if fault != 0 {
            return Err(crate::family::graph_state::book::status_error(fault));
        }
        for part in parts.iter_mut() {
            part.fed += 1;
        }
        if let Some(d) = &self.dormant {
            let prev_sid = d.active_session_id();
            let mut step_err = None;
            for (part, &pos) in parts.iter_mut().zip(positions) {
                let part_sid = part
                    .dormant_session
                    .as_ref()
                    .map_or(0, DormantSessionGuard::session_id);
                if let Err(err) = d.select_session(part_sid).and_then(|()| {
                    d.after_decode_step(&self.ctx, &self.stream, &mut part.state, pos)
                }) {
                    step_err = Some(err);
                    break;
                }
            }
            let restore_res = d.select_session(prev_sid);
            if let Some(err) = step_err {
                return Err(err);
            }
            restore_res?;
        }
        Ok(drawn)
    }
}
