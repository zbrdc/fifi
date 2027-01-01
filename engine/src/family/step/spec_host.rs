//! Shared CUDA DFlash2 speculative serving host over any [`TappedStep`] backend.
//!
//! Connects a device step's tapped forward walk and on-device recurrent rollback checkpoints to
//! [`StepWindowModel`], [`CudaHeadOutput`], [`crate::family::speculate::dflash2::Dflash2Drafter`], and [`SpeculativeDecode`].
//! Opt-in via `FIFI_DFLASH2_GGUF` (legacy alias `FIFI_SENSENOVA_DFLASH2_GGUF`, default-off).

use std::cell::Cell;
use std::rc::Rc;
use std::sync::Arc;

use crate::EngError;
use crate::family::speculate::cuda_output::CudaHeadOutput;
use crate::family::speculate::exact_sample::{ChainVerdict, assemble_onehot_chain};
use crate::family::speculate::planner::VerifyStepKind;
use crate::family::speculate::taps::{FINAL_NORM_TAP_SENTINEL, FeatureTapBuffer};
use crate::family::step::dormant_exec::{DormantParts, StepDormantExecutor};
use crate::family::step::replay::ReplaySlot;
use crate::family::step::rows::{Norm, StepIo, q8};
use crate::family::step::state::{RunningCheckpoints, State};
pub(crate) use crate::family::step::tapped_spec::{
    Dflash2ServeOptions, TappedStep, dflash2_requested, open_tapped_dflash2_executor,
};
#[cfg(test)]
pub(crate) use crate::family::step::tapped_spec::{Dflash2TapMode, TappedSpecBackend};
use crate::kernels::cuda::resident::argmax_rows::{
    ArgmaxRowsCall, MAX_ARGMAX_ROWS, VerifyOneHotCall, argmax_rows_part_bytes, window_result_bytes,
};
use crate::kernels::cuda::{CudaContext, DeviceBuffer, DeviceStream, NativeWeight};
use crate::weights::GgufWeights;

const F32: usize = size_of::<f32>();

/// Default VRAM node budget for multi-layout verify CUDA graphs (10 KiB/node × ~25k nodes).
const VERIFY_GRAPH_BUDGET_BYTES: usize = 256 << 20;

#[cfg(test)]
static VERIFY_GRAPH_REPLAYS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);
#[cfg(test)]
static VERIFY_GRAPH_CAPTURES: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

#[cfg(test)]
pub(crate) fn take_verify_graph_counts() -> (usize, usize) {
    use std::sync::atomic::Ordering;
    (
        VERIFY_GRAPH_CAPTURES.swap(0, Ordering::Relaxed),
        VERIFY_GRAPH_REPLAYS.swap(0, Ordering::Relaxed),
    )
}

/// Reusable per-step GPU state for CUDA-graph-captured speculative verification (`m = 1..=max_rows`):
///
/// - Multi-layout CUDA graph cache (`ReplaySlot<(usize, usize), usize>`) keyed by
///   `(m, greedy_vocab)` where `greedy_vocab == 0` denotes full-logits output. Placed first
///   so `GraphExec` handles drop before any device buffers they reference.
/// - On-device per-row recurrent checkpoints ([`RunningCheckpoints`]).
/// - Contiguous device tap-staging buffer (`num_taps * max_rows * hidden * 4`) so tapped visits
///   enqueue async D2D copies with zero mid-walk host synchronization.
/// - Multi-row logits buffer and `argmax_rows` scratch/result buffers so greedy verification
///   downloads only `8 * m` bytes instead of `m * vocab * 4` bytes of pageable logits.
pub(crate) struct VerifySpecState {
    replay: ReplaySlot<(usize, usize), usize>,
    tap_visits: Vec<usize>,
    max_rows: usize,
    hidden: usize,
    vocab: usize,
    graphs_enabled: bool,
    last_step_kind: Cell<VerifyStepKind>,
    ckpts: Option<RunningCheckpoints>,
    logits: DeviceBuffer,
    argmax_part: DeviceBuffer,
    argmax_res: DeviceBuffer,
    taps_dev: Option<DeviceBuffer>,
    taps_ready: Option<crate::kernels::cuda::DeviceEvent>,
    taps_consumed: Option<crate::kernels::cuda::DeviceEvent>,
    taps_consumed_pending: Cell<bool>,
    taps_staged_window: Cell<Option<(usize, usize)>>,
}

impl VerifySpecState {
    pub(crate) fn allocate(
        ctx: &CudaContext,
        state: &State,
        max_drafts: usize,
        hidden: usize,
        vocab: usize,
    ) -> Result<Self, EngError> {
        let max_rows = max_drafts.saturating_add(1).clamp(2, MAX_ARGMAX_ROWS);
        let ckpts = RunningCheckpoints::allocate(ctx, state, max_rows - 1)?;
        let logits = ctx.allocate(max_rows * vocab * F32)?;
        let argmax_part = ctx.allocate(argmax_rows_part_bytes(max_rows))?;
        let argmax_res = ctx.allocate(window_result_bytes(max_rows))?;
        Ok(Self {
            replay: ReplaySlot::new(VERIFY_GRAPH_BUDGET_BYTES),
            tap_visits: Vec::new(),
            max_rows,
            hidden,
            vocab,
            graphs_enabled: true,
            last_step_kind: Cell::new(VerifyStepKind::EagerWarm),
            ckpts,
            logits,
            argmax_part,
            argmax_res,
            taps_dev: None,
            taps_ready: None,
            taps_consumed: None,
            taps_consumed_pending: Cell::new(false),
            taps_staged_window: Cell::new(None),
        })
    }

    pub(crate) fn max_rows(&self) -> usize {
        self.max_rows
    }

    pub(crate) fn vocab(&self) -> usize {
        self.vocab
    }

    pub(crate) fn graphs_enabled(&self) -> bool {
        self.graphs_enabled
    }

    pub(crate) fn set_graphs_enabled(&mut self, enabled: bool) {
        if self.graphs_enabled != enabled {
            self.graphs_enabled = enabled;
            if !enabled {
                self.replay.clear_mut();
            }
        }
    }

    pub(crate) fn last_step_kind(&self) -> VerifyStepKind {
        self.last_step_kind.get()
    }

    pub(crate) fn set_last_step_kind(&self, kind: VerifyStepKind) {
        self.last_step_kind.set(kind);
    }

    pub(crate) fn checkpoints(&self) -> Option<&RunningCheckpoints> {
        self.ckpts.as_ref()
    }

    pub(crate) fn clear_graphs(&mut self) {
        self.replay.clear_mut();
    }

    pub(crate) fn taps_need_alloc(&self, visits: &[usize]) -> bool {
        self.taps_dev.is_none() || self.tap_visits != visits
    }

    /// Fences `stream` behind any cross-stream drafter copy currently reading `taps_dev`.
    /// Set `sync_for_realloc` to also drain `stream` before dropping `taps_dev`.
    pub(crate) fn wait_taps_consumed(
        &self,
        stream: &DeviceStream,
        sync_for_realloc: bool,
    ) -> Result<(), EngError> {
        self.taps_staged_window.set(None);
        if self.taps_consumed_pending.replace(false)
            && let Some(consumed) = &self.taps_consumed
        {
            stream.wait(consumed)?;
            if sync_for_realloc {
                stream.synchronize()?;
            }
        }
        Ok(())
    }

    /// Ensures the contiguous device tap-staging buffer matches `visits`. Invalidates cached verify
    /// graphs only for a changed tap schedule or a newly allocated buffer.
    pub(crate) fn ensure_taps(
        &mut self,
        ctx: &CudaContext,
        visits: &[usize],
    ) -> Result<(), EngError> {
        if !self.taps_need_alloc(visits) {
            return Ok(());
        }
        self.replay.clear_mut();
        let bytes = visits.len().max(1) * self.max_rows * self.hidden * F32;
        self.taps_dev = Some(ctx.allocate(bytes)?);
        if self.taps_ready.is_none() {
            self.taps_ready = Some(ctx.event()?);
        }
        if self.taps_consumed.is_none() {
            self.taps_consumed = Some(ctx.event()?);
        }
        self.taps_consumed_pending.set(false);
        self.taps_staged_window.set(None);
        self.tap_visits = visits.to_vec();
        Ok(())
    }

    /// Borrows the last verified window's accepted rows inside `taps_dev` for zero-H2D transfer.
    pub(crate) fn device_taps(
        &self,
        start_pos: usize,
        valid_rows: usize,
        expected_visits: &[usize],
        per_tap_width: usize,
    ) -> Option<crate::family::speculate::driver::DeviceTaps<'_>> {
        let (staged_pos, window_rows) = self.taps_staged_window.get()?;
        if staged_pos != start_pos
            || valid_rows == 0
            || valid_rows > window_rows
            || self.tap_visits.is_empty()
            || self.tap_visits != expected_visits
            || self.hidden != per_tap_width
        {
            return None;
        }
        Some(crate::family::speculate::driver::DeviceTaps {
            buf: self.taps_dev.as_ref()?,
            ready: self.taps_ready.as_ref()?,
            consumed: self.taps_consumed.as_ref()?,
            consumed_pending: &self.taps_consumed_pending,
            start_pos,
            window_rows,
            valid_rows,
            visits: &self.tap_visits,
            per_tap_width,
        })
    }

    /// Async D2D copy of `m` hidden rows from `src` into every slot requesting `visit`.
    /// Safe inside CUDA graph capture (no host synchronization).
    pub(crate) fn stage_tap_device(
        &self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        src: &DeviceBuffer,
        visit: usize,
        m: usize,
    ) -> Result<(), EngError> {
        let Some(taps_dev) = &self.taps_dev else {
            return Ok(());
        };
        let chunk_bytes = m * self.hidden * F32;
        for (slot, &wanted) in self.tap_visits.iter().enumerate() {
            if wanted == visit {
                let src_range = src.range(0, chunk_bytes)?;
                let dst_range = taps_dev.range(slot * chunk_bytes, chunk_bytes)?;
                ctx.copy_device_pinned(stream, src_range, dst_range)?;
            }
        }
        Ok(())
    }

    /// Enqueues `output_norm`, optional async D2D staging of [`FINAL_NORM_TAP_SENTINEL`], batched
    /// `matvec_native_invariant` head projection, and GPU `argmax_rows` for `greedy_vocab > 0`.
    /// Safe inside CUDA graph capture (zero host syncs).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn finish_norm_and_head_device(
        &self,
        io: &StepIo<'_>,
        resid: &DeviceBuffer,
        output_norm: &DeviceBuffer,
        normed: &DeviceBuffer,
        normed_q8: &DeviceBuffer,
        eps: f32,
        head: &NativeWeight,
        m: usize,
        greedy_vocab: usize,
        softcap: Option<f32>,
    ) -> Result<(), EngError> {
        let norm = Norm {
            d: self.hidden,
            eps,
            x: resid.range(0, m * self.hidden * F32)?,
            delta: None,
            weight: StepIo::whole(output_norm)?.slice(0, self.hidden * F32)?,
        };
        io.norm(
            m,
            norm,
            normed.range(0, m * self.hidden * F32)?,
            normed_q8.range(0, q8(self.hidden, m))?,
        )?;
        self.stage_tap_device(io.ctx, io.stream, normed, FINAL_NORM_TAP_SENTINEL, m)?;
        let q8_range = normed_q8.range(0, q8(self.hidden, m))?;
        let y_range = self.logits.range(0, m * self.vocab * F32)?;
        io.ctx
            .matvec_native_invariant(io.stream, head, q8_range, y_range, m)?;
        if let Some(cap) = softcap {
            crate::family::step::stepper::apply_softcap_batched(
                io.ctx,
                io.stream,
                y_range,
                m * self.vocab,
                cap,
            )?;
        }
        if greedy_vocab > 0 {
            io.ctx.argmax_rows(
                io.stream,
                ArgmaxRowsCall {
                    m,
                    n: greedy_vocab,
                    ld: self.vocab,
                    logits: y_range,
                    part: self.argmax_part.range(0, argmax_rows_part_bytes(m))?,
                    result: self.argmax_res.range(0, m * 8)?,
                },
            )?;
        }
        Ok(())
    }

    /// Downloads the `8 * m` bytes of GPU `argmax_rows` results and verifies finite logits and
    /// in-range token IDs.
    pub(crate) fn read_greedy_tokens(
        &self,
        stream: &DeviceStream,
        m: usize,
        greedy_vocab: usize,
    ) -> Result<Vec<u32>, EngError> {
        let mut raw = vec![0u8; m * 8];
        self.argmax_res.read_at(stream, 0, &mut raw)?;
        let mut tokens = Vec::with_capacity(m);
        for (row, pair) in raw.as_chunks::<8>().0.iter().enumerate() {
            let tok = i32::from_le_bytes(pair[0..4].try_into().expect("4 bytes"));
            let bits = i32::from_le_bytes(pair[4..8].try_into().expect("4 bytes"));
            if bits != 0 || tok < 0 || (tok as usize) >= greedy_vocab {
                return Err(EngError::Backend {
                    operation: "verify_argmax_rows",
                    message: format!(
                        "row {row} invalid greedy argmax (token={tok}, bits={bits:#x}, vocab={greedy_vocab})"
                    ),
                });
            }
            tokens.push(tok as u32);
        }
        Ok(tokens)
    }

    /// Runs the opt-in device-side OneHot verification over the `m` logits rows already in
    /// `self.logits` and returns `(token, accepted)` per row. Stages drafts through the existing
    /// `argmax_part` scratch and results through `argmax_res` with no new buffer.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn verify_onehot_rows(
        &self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        drafts: &[u32],
        m: usize,
        sampler_vocab: usize,
        inv_temp: f64,
        seed: u64,
        base_pos: u64,
    ) -> Result<Vec<(u32, i32)>, EngError> {
        if m == 0 || m > self.max_rows {
            return Err(EngError::BadRequest(format!(
                "verify_onehot rows {m} outside 1..={}",
                self.max_rows
            )));
        }
        if drafts.len() != m - 1 {
            return Err(EngError::BadRequest(format!(
                "verify_onehot expected {} drafts for {m} rows, got {}",
                m - 1,
                drafts.len()
            )));
        }
        if sampler_vocab == 0 || sampler_vocab > self.vocab {
            return Err(EngError::BadRequest(format!(
                "verify_onehot sampler vocabulary {sampler_vocab} outside 1..={}",
                self.vocab
            )));
        }
        let logits_floats = (m - 1)
            .checked_mul(self.vocab)
            .and_then(|v| v.checked_add(sampler_vocab))
            .ok_or_else(|| EngError::BadRequest("verify_onehot logits size overflow".to_owned()))?;
        let logits_range = self.logits.range(0, logits_floats * F32)?;
        let drafts_bytes: Vec<u8> = drafts.iter().flat_map(|t| t.to_le_bytes()).collect();
        let drafts_range = if drafts_bytes.is_empty() {
            None
        } else {
            ctx.upload_at(&self.argmax_part, 0, &drafts_bytes)?;
            Some(self.argmax_part.range(0, drafts_bytes.len())?)
        };
        let result_range = self.argmax_res.range(0, m * 8)?;
        ctx.verify_onehot_rows(
            stream,
            VerifyOneHotCall {
                m,
                n: sampler_vocab,
                ld: self.vocab,
                logits: logits_range,
                drafts: drafts_range,
                result: result_range,
                inv_temp,
                seed,
                base_pos,
            },
        )?;
        let mut raw = vec![0u8; m * 8];
        self.argmax_res.read_at(stream, 0, &mut raw)?;
        let mut rows = Vec::with_capacity(m);
        for (row, pair) in raw.as_chunks::<8>().0.iter().enumerate() {
            let token = i32::from_le_bytes(pair[0..4].try_into().expect("4 bytes"));
            let accepted = i32::from_le_bytes(pair[4..8].try_into().expect("4 bytes"));
            if !(0..=1).contains(&accepted) || token < 0 || (token as usize) >= sampler_vocab {
                return Err(EngError::Backend {
                    operation: "verify_onehot",
                    message: format!(
                        "row {row} invalid OneHot verdict (token={token}, accepted={accepted}, vocab={sampler_vocab})"
                    ),
                });
            }
            rows.push((token as u32, accepted));
        }
        Ok(rows)
    }

    /// Downloads full `[m][vocab]` logits rows for non-greedy verification.
    pub(crate) fn read_logits_rows(
        &self,
        stream: &DeviceStream,
        m: usize,
    ) -> Result<Vec<Vec<f32>>, EngError> {
        let flat = read_f32_rows(stream, &self.logits, m * self.vocab)?;
        Ok(flat.chunks_exact(self.vocab).map(<[f32]>::to_vec).collect())
    }

    /// Downloads all device-staged taps in one contiguous D2H transfer and populates `taps`.
    pub(crate) fn read_taps_into(
        &self,
        stream: &DeviceStream,
        start_pos: usize,
        m: usize,
        taps: &mut FeatureTapBuffer,
    ) -> Result<(), EngError> {
        let Some(taps_dev) = &self.taps_dev else {
            return Ok(());
        };
        taps.begin_chunk(m);
        if self.tap_visits.is_empty() {
            return Ok(());
        }
        let per_tap = m * self.hidden;
        let flat = read_f32_rows(stream, taps_dev, self.tap_visits.len() * per_tap)?;
        for (slot, &visit) in self.tap_visits.iter().enumerate() {
            let start = slot * per_tap;
            taps.record_tap(visit, &flat[start..start + per_tap])?;
        }
        if let Some(ready) = &self.taps_ready {
            stream.record(ready)?;
            self.taps_staged_window.set(Some((start_pos, m)));
        }
        Ok(())
    }

    /// Reads greedy argmax token IDs (`8 * m` bytes) and staged taps after a verify graph run.
    pub(crate) fn collect_greedy(
        &self,
        stream: &DeviceStream,
        start_pos: usize,
        m: usize,
        greedy_vocab: usize,
        taps: &mut FeatureTapBuffer,
    ) -> Result<Vec<u32>, EngError> {
        let tokens = self.read_greedy_tokens(stream, m, greedy_vocab)?;
        self.read_taps_into(stream, start_pos, m, taps)?;
        Ok(tokens)
    }

    /// Reads full logits rows and staged taps after a verify graph run.
    pub(crate) fn collect_logits(
        &self,
        stream: &DeviceStream,
        start_pos: usize,
        m: usize,
        taps: &mut FeatureTapBuffer,
    ) -> Result<Vec<Vec<f32>>, EngError> {
        let logits = self.read_logits_rows(stream, m)?;
        self.read_taps_into(stream, start_pos, m, taps)?;
        Ok(logits)
    }
}

/// Shared host-side driver for any CUDA [`crate::family::step::recipe::Model`] that implements
/// [`TappedStep`], avoiding per-family duplication of tapped prefill, graphed greedy/logits
/// verification, and fallback row heads.
pub(crate) trait StepModelHost: crate::family::step::recipe::Model {
    fn host_ctx(&self) -> std::rc::Rc<CudaContext>;
    fn host_stream(&self) -> &DeviceStream;
    fn host_output_norm(&self) -> &DeviceBuffer;
    fn host_head(&self) -> &NativeWeight;
    fn host_vocab(&self) -> usize;
    fn host_dq(&self) -> bool;
    fn host_prefill_piece(&self) -> Result<usize, EngError>;
    fn host_can_graph(&self, pos: usize) -> bool;
    /// Makes the KV cells of `m` rows at `pos` writable, and refuses rows that do not fit.
    fn host_ensure_rows(&mut self, pos: usize, m: usize) -> Result<(), EngError>;
    fn host_prepare_walk(&mut self);
    fn host_feed(&self, embed_rows: &[f32], m: usize, pos: usize) -> Result<(), EngError>;
    fn host_row_head(&self, row: usize) -> Result<(), EngError>;
    fn host_softcap(&self) -> Option<f32> {
        None
    }
    fn host_verify_spec(&self) -> Option<&VerifySpecState>;
    fn host_verify_spec_mut(&mut self) -> Option<&mut VerifySpecState>;
    fn host_set_verify_active(&self, active: bool);
    fn host_last_step_kind(&self) -> VerifyStepKind {
        self.host_verify_spec()
            .map_or(VerifyStepKind::EagerWarm, VerifySpecState::last_step_kind)
    }
    fn host_set_verify_graphs_enabled(&mut self, enabled: bool) {
        if let Some(spec) = self.host_verify_spec_mut() {
            spec.set_graphs_enabled(enabled);
        }
    }
    /// Hook run after a verify-window CUDA graph captures or replays so VMM-backed KV slabs
    /// register reusable per-stream completion fences before any subsequent unmap/shrink.
    fn host_record_vmm_graph_fences(&self) -> Result<(), EngError> {
        Ok(())
    }
    fn host_dormant_parts(&mut self) -> Option<DormantParts<'_>> {
        let _ = StepDormantExecutor::per_position_bytes;
        None
    }
}

fn prepare_dormant_verify_window<M: StepModelHost>(
    model: &mut M,
    embed_rows: &[f32],
    m: usize,
    pos: usize,
) -> Result<(), EngError> {
    let h = model.hidden();
    let Some((ctx, stream, state, d)) = model.host_dormant_parts() else {
        return Ok(());
    };
    if m == 1 {
        d.record_decode_token(ctx, stream, state, pos, None, embed_rows)
    } else {
        d.expand_for_prefill(ctx, stream, state, pos, embed_rows, h)
    }
}

fn check_embed_rows(embed_rows: &[f32], h: usize) -> Result<usize, EngError> {
    if embed_rows.is_empty() || !embed_rows.len().is_multiple_of(h) {
        return Err(EngError::BadRequest(
            "embed rows are empty or not whole hidden-wide rows".to_owned(),
        ));
    }
    Ok(embed_rows.len() / h)
}

/// Test-only: the scratch of the step at one point of a walk, whole buffers by name.
#[cfg(all(test, feature = "native-cuda", target_os = "linux"))]
pub(crate) struct TestStage {
    pub(crate) point: String,
    /// The plane of the residual pair that holds the residual.
    pub(crate) cur: usize,
    pub(crate) buffers: Vec<(&'static str, Vec<u8>)>,
    /// Ranges a mixer's calls received: by name, the width of one of their rows in bytes (0 for
    /// a whole range), and the bytes.
    #[cfg(all(test, feature = "native-cuda", target_os = "linux"))]
    pub(crate) ranges: Vec<(&'static str, usize, Vec<u8>)>,
}

/// Test-only: the stages of the walks on this thread, recorded while armed.
#[cfg(all(test, feature = "native-cuda", target_os = "linux"))]
pub(crate) mod test_stages {
    use super::{CudaContext, DeviceBuffer, DeviceStream, EngError, TestStage};
    use crate::family::step::scratch::Core;
    use crate::kernels::cuda::DeviceRange;
    use std::cell::{Cell, RefCell};

    thread_local! {
        static ARMED: Cell<bool> = const { Cell::new(false) };
        static STAGES: RefCell<Vec<TestStage>> = const { RefCell::new(Vec::new()) };
        /// Ranges that changed between two reads around a second synchronize.
        static UNSTABLE: Cell<usize> = const { Cell::new(0) };
    }

    /// Arms recording on this thread. A caller that records keeps the verify graphs off.
    pub(crate) fn arm() {
        ARMED.with(|armed| armed.set(true));
    }

    /// Records the step's scratch behind everything queued so far, when armed.
    pub(crate) fn record(
        ctx: &CudaContext,
        stream: &DeviceStream,
        core: &Core,
        window_logits: Option<&DeviceBuffer>,
        point: String,
    ) -> Result<(), EngError> {
        if !ARMED.with(|armed| armed.get()) {
            return Ok(());
        }
        stream.synchronize()?;
        let mut buffers = Vec::new();
        let mut keep = |name: &'static str, buffer: &DeviceBuffer| -> Result<(), EngError> {
            let mut bytes = vec![0u8; buffer.bytes()];
            ctx.download(buffer, &mut bytes)?;
            buffers.push((name, bytes));
            Ok(())
        };
        for (name, buffer) in [
            ("resid0", &core.resid[0]),
            ("resid1", &core.resid[1]),
            ("normed", &core.normed),
            ("normed_q8", &core.normed_q8),
            ("mix_out", &core.mix_out),
            ("forward_out", &core.forward_out),
            ("proj", &core.proj),
            ("conv_out", &core.conv_out),
            ("read", &core.read),
            ("read_q8", &core.read_q8),
            ("product_q8", &core.product_q8),
            ("logits", &core.logits),
        ] {
            keep(name, buffer)?;
        }
        if let Some(logits) = window_logits {
            keep("window_logits", logits)?;
        }
        STAGES.with_borrow_mut(|stages| {
            stages.push(TestStage {
                point,
                cur: core.cur.get(),
                buffers,
                ranges: Vec::new(),
            })
        });
        Ok(())
    }

    /// Records ranges of the step behind everything queued so far, when armed: each as its bytes
    /// and the width of one of its rows.
    pub(crate) fn record_ranges(
        ctx: &CudaContext,
        stream: &DeviceStream,
        point: String,
        ranges: &[(&'static str, usize, DeviceRange<'_>)],
    ) -> Result<(), EngError> {
        if !ARMED.with(|armed| armed.get()) {
            return Ok(());
        }
        stream.synchronize()?;
        let mut recorded = Vec::new();
        for (name, row_bytes, range) in ranges {
            let mut all = vec![0u8; range.offset() + range.bytes()];
            ctx.download(range.buffer(), &mut all)?;
            let mut again = vec![0u8; range.offset() + range.bytes()];
            stream.synchronize()?;
            ctx.download(range.buffer(), &mut again)?;
            // A range that changes under a second read had work still landing.
            if all != again {
                UNSTABLE.with(|count| count.set(count.get() + 1));
            }
            recorded.push((*name, *row_bytes, all[range.offset()..].to_vec()));
        }
        STAGES.with_borrow_mut(|stages| {
            stages.push(TestStage {
                point,
                cur: usize::MAX,
                buffers: Vec::new(),
                ranges: recorded,
            })
        });
        Ok(())
    }

    /// Drains the recorded stages, oldest first.
    pub(crate) fn take() -> Vec<TestStage> {
        STAGES.with_borrow_mut(std::mem::take)
    }

    /// How many recorded ranges changed between their two reads.
    pub(crate) fn unstable() -> usize {
        UNSTABLE.with(|count| count.get())
    }
}

fn walk_tapped_host<M: StepModelHost>(
    model: &mut M,
    embed_rows: &[f32],
    m: usize,
    pos: usize,
    taps: &mut FeatureTapBuffer,
    checkpoint: bool,
) -> Result<(), EngError> {
    let h = model.hidden();
    model.host_ensure_rows(pos, m)?;
    model.host_prepare_walk();
    model.host_set_verify_active(checkpoint && m > 1);
    let walked = (|| -> Result<(), EngError> {
        model.host_feed(embed_rows, m, pos)?;
        taps.begin_chunk(m);
        #[cfg(all(test, feature = "native-cuda", target_os = "linux"))]
        test_stages::record(
            &model.host_ctx(),
            model.host_stream(),
            model.core(),
            None,
            "feed".to_owned(),
        )?;
        #[cfg(all(test, feature = "native-cuda", target_os = "linux"))]
        let model_ref: &M = &*model;
        crate::family::step::walk::visits(
            &mut crate::family::step::recipe::Walk(model),
            m,
            pos,
            |visit, half| {
                #[cfg(all(test, feature = "native-cuda", target_os = "linux"))]
                test_stages::record(
                    &model_ref.host_ctx(),
                    model_ref.host_stream(),
                    model_ref.core(),
                    None,
                    format!(
                        "{visit}.{}",
                        if half == crate::family::step::walk::Half::Mixer {
                            "mixer"
                        } else {
                            "forward"
                        }
                    ),
                )?;
                if half == crate::family::step::walk::Half::Forward
                    && taps.spec().wants_visit(visit)
                {
                    let core = model.core();
                    let resid = &core.resid[core.cur.get()];
                    let flat = read_f32_rows(model.host_stream(), resid, m * h)?;
                    taps.record_tap(visit, &flat)?;
                }
                Ok(())
            },
        )
    })();
    model.host_set_verify_active(false);
    walked
}

fn run_verify_spec_host<M: StepModelHost>(
    model: &mut M,
    embed_rows: &[f32],
    pos: usize,
    taps: &mut FeatureTapBuffer,
    greedy_vocab: usize,
) -> Result<Option<usize>, EngError> {
    let m = check_embed_rows(embed_rows, model.hidden())?;
    if !can_run_verify_spec_host(model, m, pos) {
        return Ok(None);
    }
    model.host_ensure_rows(pos, m)?;
    let ctx = model.host_ctx();
    if let Some(spec) = model.host_verify_spec() {
        let need_alloc = spec.taps_need_alloc(&taps.spec().visits);
        spec.wait_taps_consumed(model.host_stream(), need_alloc)?;
    }
    let Some(spec) = model.host_verify_spec_mut() else {
        return Ok(None);
    };
    spec.ensure_taps(&ctx, &taps.spec().visits)?;
    // Several rows over the paged CoW pool take their first position from the host. A graph would
    // keep the one it was captured at, so such a window runs without one.
    let graphs_enabled = spec.graphs_enabled() && (m == 1 || !model.state().is_external_kv());
    model.host_set_verify_active(true);
    let run_res = (|| -> Result<(usize, VerifyStepKind), EngError> {
        let model_ref: &M = &*model;
        let stream = model_ref.host_stream();
        model_ref.host_feed(embed_rows, m, pos)?;
        #[cfg(all(test, feature = "native-cuda", target_os = "linux"))]
        test_stages::record(
            &ctx,
            stream,
            model_ref.core(),
            model_ref.host_verify_spec().map(|s| &s.logits),
            "feed".to_owned(),
        )?;
        let body = || -> Result<usize, EngError> {
            crate::family::step::walk::visits(
                &mut crate::family::step::recipe::Walk(model_ref),
                m,
                pos,
                |visit, half| {
                    #[cfg(all(test, feature = "native-cuda", target_os = "linux"))]
                    test_stages::record(
                        &ctx,
                        stream,
                        model_ref.core(),
                        model_ref.host_verify_spec().map(|s| &s.logits),
                        format!(
                            "{visit}.{}",
                            if half == crate::family::step::walk::Half::Mixer {
                                "mixer"
                            } else {
                                "forward"
                            }
                        ),
                    )?;
                    if half == crate::family::step::walk::Half::Forward {
                        let core = model_ref.core();
                        let resid = &core.resid[core.cur.get()];
                        model_ref
                            .host_verify_spec()
                            .expect("verify_spec present")
                            .stage_tap_device(&ctx, stream, resid, visit, m)?;
                    }
                    Ok(())
                },
            )?;
            let core = model_ref.core();
            let cur = core.cur.get();
            model_ref
                .host_verify_spec()
                .expect("verify_spec present")
                .finish_norm_and_head_device(
                    &model_ref.io(false),
                    &core.resid[cur],
                    model_ref.host_output_norm(),
                    &core.normed,
                    &core.normed_q8,
                    model_ref.eps(),
                    model_ref.host_head(),
                    m,
                    greedy_vocab,
                    model_ref.host_softcap(),
                )?;
            #[cfg(all(test, feature = "native-cuda", target_os = "linux"))]
            test_stages::record(
                &ctx,
                stream,
                model_ref.core(),
                model_ref.host_verify_spec().map(|s| &s.logits),
                "final".to_owned(),
            )?;
            Ok(cur)
        };
        if graphs_enabled {
            model_ref
                .host_verify_spec()
                .expect("verify_spec present")
                .replay
                .run_with_kind((m, greedy_vocab), &ctx, stream, body)
        } else {
            Ok((body()?, VerifyStepKind::EagerWarm))
        }
    })();
    model.host_set_verify_active(false);
    let spec_mut = model.host_verify_spec_mut().expect("verify_spec present");
    let (cur, kind) = run_res?;
    spec_mut.set_last_step_kind(kind);
    if matches!(kind, VerifyStepKind::Capture | VerifyStepKind::Replay) {
        model.host_record_vmm_graph_fences()?;
    }
    #[cfg(test)]
    {
        use std::sync::atomic::Ordering;
        match kind {
            VerifyStepKind::Capture => {
                VERIFY_GRAPH_CAPTURES.fetch_add(1, Ordering::Relaxed);
            }
            VerifyStepKind::Replay => {
                VERIFY_GRAPH_REPLAYS.fetch_add(1, Ordering::Relaxed);
            }
            VerifyStepKind::EagerWarm => {}
        }
    }
    model.core().cur.set(cur);
    Ok(Some(m))
}

fn walk_untapped_host<M: StepModelHost>(
    model: &mut M,
    embed_rows: &[f32],
    m: usize,
    pos: usize,
) -> Result<(), EngError> {
    model.host_ensure_rows(pos, m)?;
    model.host_prepare_walk();
    model.host_set_verify_active(false);
    model.host_feed(embed_rows, m, pos)?;
    crate::family::step::walk::visits(
        &mut crate::family::step::recipe::Walk(model),
        m,
        pos,
        |_, _| Ok(()),
    )
}

pub(crate) fn feed_tapped_model<M: StepModelHost>(
    model: &mut M,
    embed_rows: &[f32],
    pos: usize,
    taps: &mut FeatureTapBuffer,
) -> Result<(), EngError> {
    let h = model.hidden();
    let total_rows = check_embed_rows(embed_rows, h)?;
    if let Some((ctx, stream, state, d)) = model.host_dormant_parts() {
        d.expand_for_prefill(ctx, stream, state, pos, embed_rows, h)?;
    }
    let piece = model.host_prefill_piece()?;
    for (chunk, rows) in embed_rows.chunks(piece * h).enumerate() {
        let m = rows.len() / h;
        let chunk_pos = pos + chunk * piece;
        if chunk_pos.saturating_add(m) <= taps.prefill_skip_until() {
            walk_untapped_host(model, rows, m, chunk_pos)?;
            if let Some((_, _, _, d)) = model.host_dormant_parts() {
                d.note_prefill_chunk(chunk_pos, m)?;
            }
            taps.push_skipped(m);
            continue;
        }
        walk_tapped_host(model, rows, m, chunk_pos, taps, false)?;
        if taps.spec().wants_final_norm() {
            let core = model.core();
            let resid = &core.resid[core.cur.get()];
            norm_verify_rows(
                &model.io(model.host_dq()),
                resid,
                model.host_output_norm(),
                &core.normed,
                &core.normed_q8,
                m,
                h,
                model.eps(),
                Some(taps),
            )?;
        }
        if let Some((_, _, _, d)) = model.host_dormant_parts() {
            d.note_prefill_chunk(chunk_pos, m)?;
        }
        taps.finish_chunk(m)?;
    }
    if let Some((ctx, stream, state, d)) = model.host_dormant_parts() {
        d.seal_prefill(ctx, stream, state, pos, total_rows)?;
    }
    Ok(())
}

pub(crate) fn decode_tapped_model<M: StepModelHost>(
    model: &mut M,
    embed_row: &[f32],
    pos: usize,
    taps: &mut FeatureTapBuffer,
) -> Result<Vec<f32>, EngError> {
    let mut rows = verify_rows_tapped_model(model, embed_row, pos, taps)?;
    taps.finish_chunk(1)?;
    if let Some((ctx, stream, state, d)) = model.host_dormant_parts() {
        d.after_decode_step(ctx, stream, state, pos)?;
    }
    Ok(rows.pop().expect("one decode row"))
}

pub(crate) fn decode_greedy_tapped_model<M: StepModelHost>(
    model: &mut M,
    embed_row: &[f32],
    pos: usize,
    taps: &mut FeatureTapBuffer,
    vocab: usize,
) -> Result<Option<u32>, EngError> {
    let Some(mut picked) = verify_rows_greedy_tapped_model(model, embed_row, pos, taps, vocab)?
    else {
        return Ok(None);
    };
    taps.finish_chunk(1)?;
    if let Some((ctx, stream, state, d)) = model.host_dormant_parts() {
        d.after_decode_step(ctx, stream, state, pos)?;
    }
    Ok(picked.pop())
}

pub(crate) fn verify_rows_greedy_tapped_model<M: StepModelHost>(
    model: &mut M,
    embed_rows: &[f32],
    pos: usize,
    taps: &mut FeatureTapBuffer,
    vocab: usize,
) -> Result<Option<Vec<u32>>, EngError> {
    let m = check_embed_rows(embed_rows, model.hidden())?;
    prepare_dormant_verify_window(model, embed_rows, m, pos)?;
    let Some(m) = run_verify_spec_host(model, embed_rows, pos, taps, vocab)? else {
        return Ok(None);
    };
    let spec = model.host_verify_spec().expect("verify_spec present");
    Ok(Some(spec.collect_greedy(
        model.host_stream(),
        pos,
        m,
        vocab,
        taps,
    )?))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn verify_onehot_chain_from_spec(
    spec: &VerifySpecState,
    ctx: &CudaContext,
    stream: &DeviceStream,
    drafts: &[u32],
    m: usize,
    sampler_vocab: usize,
    inv_temp: f64,
    seed: u64,
    base_pos: u64,
    eos: &[u32],
    limit: usize,
) -> Result<ChainVerdict, EngError> {
    if m == 0 || m - 1 != drafts.len() {
        return Err(EngError::BadRequest(format!(
            "device OneHot verify expected {} drafts for {m} rows, got {}",
            m.saturating_sub(1),
            drafts.len()
        )));
    }
    let rows = spec.verify_onehot_rows(
        ctx,
        stream,
        drafts,
        m,
        sampler_vocab,
        inv_temp,
        seed,
        base_pos,
    )?;
    Ok(assemble_onehot_chain(&rows, drafts, eos, limit))
}

pub(crate) fn can_run_verify_spec_host<M: StepModelHost>(model: &M, m: usize, pos: usize) -> bool {
    !model.host_dq()
        && model.host_can_graph(pos)
        && model
            .host_verify_spec()
            .is_some_and(|spec| m > 0 && m <= 8 && m <= spec.max_rows())
}

pub(crate) fn verify_rows_device_only_model<M: StepModelHost>(
    model: &mut M,
    embed_rows: &[f32],
    pos: usize,
    taps: &mut FeatureTapBuffer,
) -> Result<bool, EngError> {
    let m = check_embed_rows(embed_rows, model.hidden())?;
    if !can_run_verify_spec_host(model, m, pos) {
        return Ok(false);
    }
    prepare_dormant_verify_window(model, embed_rows, m, pos)?;
    Ok(run_verify_spec_host(model, embed_rows, pos, taps, 0)?.is_some())
}

pub(crate) fn verify_rows_tapped_model<M: StepModelHost>(
    model: &mut M,
    embed_rows: &[f32],
    pos: usize,
    taps: &mut FeatureTapBuffer,
) -> Result<Vec<Vec<f32>>, EngError> {
    let h = model.hidden();
    let m = check_embed_rows(embed_rows, h)?;
    prepare_dormant_verify_window(model, embed_rows, m, pos)?;
    if let Some(m) = run_verify_spec_host(model, embed_rows, pos, taps, 0)? {
        let spec = model.host_verify_spec().expect("verify_spec present");
        return spec.collect_logits(model.host_stream(), pos, m, taps);
    }
    walk_tapped_host(model, embed_rows, m, pos, taps, m > 1)?;
    let core = model.core();
    let resid = &core.resid[core.cur.get()];
    norm_verify_rows(
        &model.io(model.host_dq()),
        resid,
        model.host_output_norm(),
        &core.normed,
        &core.normed_q8,
        m,
        h,
        model.eps(),
        Some(taps),
    )?;
    #[cfg(all(test, feature = "native-cuda", target_os = "linux"))]
    test_stages::record(
        &model.host_ctx(),
        model.host_stream(),
        model.core(),
        None,
        "final".to_owned(),
    )?;
    let vocab = model.host_vocab();
    (0..m)
        .map(|r| {
            model.host_row_head(r)?;
            #[cfg(all(test, feature = "native-cuda", target_os = "linux"))]
            test_stages::record(
                &model.host_ctx(),
                model.host_stream(),
                model.core(),
                None,
                format!("head{r}"),
            )?;
            read_f32_rows(model.host_stream(), &model.core().logits, vocab)
        })
        .collect()
}

/// Reads `count` f32 values from offset 0 of `buffer` on `stream`.
pub(crate) fn read_f32_rows(
    stream: &DeviceStream,
    buffer: &DeviceBuffer,
    count: usize,
) -> Result<Vec<f32>, EngError> {
    let mut bytes = vec![0u8; count * F32];
    buffer.read_at(stream, 0, &mut bytes)?;
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(f32::from_le_bytes)
        .collect())
}

/// Runs `output_norm` across `m` residual rows into `normed` (f32) and `normed_q8`, optionally
/// capturing [`FINAL_NORM_TAP_SENTINEL`] into `taps`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn norm_verify_rows(
    io: &StepIo<'_>,
    resid: &DeviceBuffer,
    output_norm: &DeviceBuffer,
    normed: &DeviceBuffer,
    normed_q8: &DeviceBuffer,
    m: usize,
    hidden: usize,
    eps: f32,
    taps: Option<&mut FeatureTapBuffer>,
) -> Result<(), EngError> {
    let norm = Norm {
        d: hidden,
        eps,
        x: resid.range(0, m * hidden * F32)?,
        delta: None,
        weight: StepIo::whole(output_norm)?.slice(0, hidden * F32)?,
    };
    io.norm(
        m,
        norm,
        normed.range(0, m * hidden * F32)?,
        normed_q8.range(0, q8(hidden, m))?,
    )?;
    if let Some(taps) = taps
        && taps.spec().wants_final_norm()
    {
        let flat = read_f32_rows(io.stream, normed, m * hidden)?;
        taps.record_tap(FINAL_NORM_TAP_SENTINEL, &flat)?;
    }
    Ok(())
}

/// Complete CUDA speculative executor type served over any [`TappedStep`].
pub(crate) type TappedDflash2Executor<S> =
    crate::family::step::tapped_spec::TappedDflash2Executor<S, CudaHeadOutput>;

/// Opens the DFlash2 drafter on CUDA, wires shared `CudaHeadOutput` and `FeatureTapBuffer`, and
/// returns a ready [`TappedDflash2Executor`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn open_dflash2_executor<S: TappedStep>(
    step: S,
    ctx: Rc<CudaContext>,
    head: impl Into<crate::family::speculate::cuda_output::CudaHeadRef>,
    file: &Arc<GgufWeights>,
    vocab: usize,
    hidden: usize,
    trunk_visits: usize,
    eos: Vec<u32>,
    sampler_vocab: usize,
    context_limit: usize,
    options: &Dflash2ServeOptions,
) -> Result<(TappedDflash2Executor<S>, usize), EngError> {
    let drafter_ctx = Rc::clone(&ctx);
    open_tapped_dflash2_executor(
        step,
        Some(file),
        trunk_visits,
        eos,
        sampler_vocab,
        context_limit,
        options,
        |drafter| {
            drafter.enable_cuda(&drafter_ctx, |_| {
                crate::family::mem::DEVICE.runtime_overhead_floor
            })
        },
        |step, drafter, max_drafts| {
            let output = CudaHeadOutput::new(
                ctx,
                head,
                file,
                vocab,
                hidden,
                max_drafts,
                step.target_embed_norm_eps(),
            )?;
            output.pin_embedding(drafter.config().mask_token_id)?;
            Ok(output)
        },
    )
}
