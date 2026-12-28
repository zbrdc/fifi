//! Shared CUDA DFlash2 speculative serving host over any [`TappedStep`] backend.
//!
//! Connects a device step's tapped forward walk and on-device recurrent rollback checkpoints to
//! [`StepWindowModel`], [`CudaHeadOutput`], [`Dflash2Drafter`], and [`SpeculativeDecode`].
//! Opt-in via `FIFI_DFLASH2_GGUF` (legacy alias `FIFI_SENSENOVA_DFLASH2_GGUF`, default-off).

use std::cell::Cell;
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::Arc;

use crate::EngError;
use crate::family::executor::SpeculativeDecode;
use crate::family::sampler::SamplingParams;
use crate::family::session::Kept;
use crate::family::speculate::cuda_output::{CudaHeadOutput, TargetEmbedding};
use crate::family::speculate::dflash2::Dflash2Drafter;
use crate::family::speculate::driver::{Speculator, TargetConditioning};
use crate::family::speculate::exact_sample::{ChainVerdict, assemble_onehot_chain};
use crate::family::speculate::planner::{VerifyCostModel, VerifyStepKind};
use crate::family::speculate::taps::{FINAL_NORM_TAP_SENTINEL, FeatureTapBuffer, TargetTapSpec};
use crate::family::step::dormant_exec::{DormantParts, StepDormantExecutor};
use crate::family::step::replay::ReplaySlot;
use crate::family::step::rows::{Norm, StepIo, q8};
use crate::family::step::state::{RunningCheckpoints, State};
use crate::family::step::verify::{StepVerifyBackend, StepWindowModel};
use crate::kernels::cuda::resident::argmax_rows::{
    ArgmaxRowsCall, MAX_ARGMAX_ROWS, VerifyOneHotCall, argmax_rows_part_bytes, window_result_bytes,
};
use crate::kernels::cuda::{CudaContext, DeviceBuffer, DeviceStream, NativeWeight};
use crate::weights::{GgufHeader, GgufWeights};

const F32: usize = size_of::<f32>();

/// Whether the opt-in device-side exact OneHot verifier is enabled
/// (`FIFI_DEVICE_EXACT_VERIFY=1|true|on`; default off until independently qualified).
fn device_exact_verification_enabled_from(value: Result<String, std::env::VarError>) -> bool {
    match value {
        Ok(value) => crate::env_switch::parse_bool_word(&value, false).unwrap_or(false),
        Err(_) => false,
    }
}

fn device_exact_verification_enabled() -> bool {
    device_exact_verification_enabled_from(std::env::var("FIFI_DEVICE_EXACT_VERIFY"))
}

#[cfg(test)]
mod device_exact_switch_tests {
    use super::device_exact_verification_enabled_from;

    #[test]
    fn absent_unrecognized_and_non_utf8_values_stay_off() {
        for value in [
            Err(std::env::VarError::NotPresent),
            Err(std::env::VarError::NotUnicode("\u{1}".into())),
            Ok(String::new()),
            Ok(" ".to_owned()),
            Ok("yes".to_owned()),
            Ok("2".to_owned()),
            Ok("maybe".to_owned()),
            Ok("truee".to_owned()),
        ] {
            let label = format!("{value:?}");
            assert!(!device_exact_verification_enabled_from(value), "{label}");
        }
    }

    #[test]
    fn recognized_words_parse_and_disable_words_stay_off() {
        for raw in ["1", "true", "on", " TRUE ", "\tOn\n"] {
            assert!(
                device_exact_verification_enabled_from(Ok(raw.to_owned())),
                "{raw:?}"
            );
        }
        for raw in ["0", "false", "off", " no ", "NO"] {
            assert!(
                !device_exact_verification_enabled_from(Ok(raw.to_owned())),
                "{raw:?}"
            );
        }
    }
}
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
/// - Multi-layout CUDA graph cache (`ReplaySlot<(usize, usize), usize>`) keyed by `(m, greedy_vocab)`
///   where `greedy_vocab == 0` denotes full-logits output; placed first so `GraphExec` handles drop
///   before any device buffers they reference.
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

    /// Ensures the contiguous device tap-staging buffer matches `visits`, invalidating cached
    /// verify graphs only if the tap schedule changed or the buffer was newly allocated.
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
    /// `matvec_native_invariant` head projection, and (when `greedy_vocab > 0`) GPU `argmax_rows`.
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
    /// `self.logits` and returns `(token, accepted)` per row. Drafts are staged through the
    /// existing `argmax_part` scratch and results through `argmax_res`; no new buffer.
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
    fn host_ensure_rows(&self, pos: usize, m: usize) -> Result<(), EngError>;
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
    let graphs_enabled = spec.graphs_enabled();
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
                d.note_prefill_chunk(chunk_pos, m);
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
            d.note_prefill_chunk(chunk_pos, m);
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

fn exact_verify_params_supported(params: SamplingParams) -> bool {
    !params.is_greedy()
        && params.top_k() == 0
        && params.top_p() >= 1.0
        && !params.has_distribution_truncation()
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

/// Whether DFlash2 target layer ids tap the residual entering (`Pre`) or leaving (`Post`) each
/// listed visit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Dflash2TapMode {
    Pre,
    Post,
}

/// Opt-in environment configuration for serving a step model with a DFlash2 drafter.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Dflash2ServeOptions {
    pub(crate) drafter_path: PathBuf,
    pub(crate) max_drafts: Option<usize>,
    pub(crate) adaptive: bool,
    pub(crate) tap_mode: Dflash2TapMode,
    /// Enables multi-layout CUDA Graph capture/replay for verify windows (`FIFI_VERIFY_GRAPH!=0`).
    pub(crate) verify_graphs: bool,
}

fn first_non_empty_os(
    primary: Option<std::ffi::OsString>,
    legacy: Option<std::ffi::OsString>,
) -> Option<std::ffi::OsString> {
    primary
        .filter(|value| !value.is_empty())
        .or_else(|| legacy.filter(|value| !value.is_empty()))
}

fn first_non_empty_env(
    primary: Result<String, std::env::VarError>,
    legacy: Result<String, std::env::VarError>,
) -> Option<String> {
    primary
        .ok()
        .filter(|value| !value.trim().is_empty())
        .or_else(|| legacy.ok().filter(|value| !value.trim().is_empty()))
}

fn parse_dflash2_options(
    gguf: Option<std::ffi::OsString>,
    max_drafts: Option<String>,
    adaptive: Option<String>,
    tap_mode: Option<String>,
    verify_graph: Option<String>,
) -> Result<Option<Dflash2ServeOptions>, EngError> {
    let Some(raw_path) = gguf.filter(|path| !path.is_empty()) else {
        return Ok(None);
    };
    let max_drafts = match max_drafts {
        Some(v) if !v.trim().is_empty() => {
            let parsed = v.trim().parse::<usize>().map_err(|_| {
                EngError::BadRequest(format!(
                    "FIFI_DFLASH2_MAX_DRAFTS must be a positive integer, got {v:?}"
                ))
            })?;
            if parsed == 0 {
                return Err(EngError::BadRequest(
                    "FIFI_DFLASH2_MAX_DRAFTS must be >= 1".into(),
                ));
            }
            Some(parsed)
        }
        _ => None,
    };
    let adaptive = adaptive
        .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "on"));
    let tap_mode = match tap_mode {
        Some(v) => match v.trim().to_ascii_lowercase().as_str() {
            "" | "pre" => Dflash2TapMode::Pre,
            "post" => Dflash2TapMode::Post,
            other => {
                return Err(EngError::BadRequest(format!(
                    "FIFI_DFLASH2_TAP_MODE must be 'pre' or 'post', got {other:?}"
                )));
            }
        },
        None => Dflash2TapMode::Pre,
    };
    let verify_graphs = verify_graph.is_none_or(|v| {
        !matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "off"
        )
    });
    Ok(Some(Dflash2ServeOptions {
        drafter_path: PathBuf::from(raw_path),
        max_drafts,
        adaptive,
        tap_mode,
        verify_graphs,
    }))
}

/// Whether the environment asks for DFlash2 speculation: `FIFI_DFLASH2_GGUF` (or legacy
/// `FIFI_SENSENOVA_DFLASH2_GGUF`) names a draft file. Read without parsing the other settings or
/// opening the file.
pub(crate) fn dflash2_requested() -> bool {
    first_non_empty_os(
        std::env::var_os("FIFI_DFLASH2_GGUF"),
        std::env::var_os("FIFI_SENSENOVA_DFLASH2_GGUF"),
    )
    .is_some()
}

impl Dflash2ServeOptions {
    /// Reads opt-in DFlash2 serving variables, preferring `FIFI_DFLASH2_*` with fallback to
    /// legacy `FIFI_SENSENOVA_DFLASH2_*`. Returns `Ok(None)` when the draft path is unset or empty.
    pub(crate) fn from_env() -> Result<Option<Self>, EngError> {
        let gguf = first_non_empty_os(
            std::env::var_os("FIFI_DFLASH2_GGUF"),
            std::env::var_os("FIFI_SENSENOVA_DFLASH2_GGUF"),
        );
        if gguf.is_none() {
            return Ok(None);
        }
        let max_drafts = first_non_empty_env(
            std::env::var("FIFI_DFLASH2_MAX_DRAFTS"),
            std::env::var("FIFI_SENSENOVA_DFLASH2_MAX_DRAFTS"),
        );
        let adaptive = first_non_empty_env(
            std::env::var("FIFI_DFLASH2_ADAPTIVE"),
            std::env::var("FIFI_SENSENOVA_DFLASH2_ADAPTIVE"),
        );
        let tap_mode = first_non_empty_env(
            std::env::var("FIFI_DFLASH2_TAP_MODE"),
            std::env::var("FIFI_SENSENOVA_DFLASH2_TAP_MODE"),
        );
        let verify_graph = std::env::var("FIFI_VERIFY_GRAPH").ok();
        parse_dflash2_options(gguf, max_drafts, adaptive, tap_mode, verify_graph)
    }
}

#[cfg(test)]
mod dflash2_options_tests {
    use std::env::VarError;
    use std::ffi::OsString;
    use std::path::PathBuf;

    use super::{Dflash2TapMode, first_non_empty_env, first_non_empty_os, parse_dflash2_options};

    #[test]
    fn unset_and_empty_paths_disable_dflash2() {
        assert!(
            parse_dflash2_options(None, None, None, None, None)
                .unwrap()
                .is_none()
        );
        assert!(
            parse_dflash2_options(Some(OsString::new()), None, None, None, None)
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn primary_overrides_legacy_and_empty_primary_falls_back() {
        assert_eq!(
            first_non_empty_os(
                Some(OsString::from("/primary.gguf")),
                Some(OsString::from("/legacy.gguf"))
            ),
            Some(OsString::from("/primary.gguf"))
        );
        assert_eq!(
            first_non_empty_os(Some(OsString::new()), Some(OsString::from("/legacy.gguf"))),
            Some(OsString::from("/legacy.gguf"))
        );
        assert_eq!(
            first_non_empty_env(Ok("5".to_owned()), Ok("3".to_owned())),
            Some("5".to_owned())
        );
        assert_eq!(
            first_non_empty_env(Ok("   ".to_owned()), Ok("post".to_owned())),
            Some("post".to_owned())
        );
        assert_eq!(
            first_non_empty_env(Err(VarError::NotPresent), Ok("1".to_owned())),
            Some("1".to_owned())
        );
    }

    #[test]
    fn parses_valid_options_and_rejects_invalid_values() {
        let opts = parse_dflash2_options(
            Some(OsString::from("/draft.gguf")),
            Some("6".to_owned()),
            Some("true".to_owned()),
            Some("post".to_owned()),
            Some("0".to_owned()),
        )
        .unwrap()
        .unwrap();
        assert_eq!(opts.drafter_path, PathBuf::from("/draft.gguf"));
        assert_eq!(opts.max_drafts, Some(6));
        assert!(opts.adaptive);
        assert_eq!(opts.tap_mode, Dflash2TapMode::Post);
        assert!(!opts.verify_graphs);

        for bad in ["0", "abc"] {
            assert!(
                parse_dflash2_options(
                    Some(OsString::from("/draft.gguf")),
                    Some(bad.to_owned()),
                    None,
                    None,
                    None,
                )
                .is_err(),
                "{bad:?}"
            );
        }
        assert!(
            parse_dflash2_options(
                Some(OsString::from("/draft.gguf")),
                None,
                None,
                Some("mid".to_owned()),
                None,
            )
            .is_err()
        );
    }
}

/// Maps a DFlash2 checkpoint's `target_layer_ids` to physical visit indices using `tap_mode`.
pub(crate) fn resolve_tap_spec(
    target_layer_ids: &[usize],
    per_tap_width: usize,
    trunk_visits: usize,
    tap_mode: Dflash2TapMode,
) -> Result<TargetTapSpec, EngError> {
    let mut visits = Vec::with_capacity(target_layer_ids.len());
    for &id in target_layer_ids {
        if id == FINAL_NORM_TAP_SENTINEL {
            visits.push(FINAL_NORM_TAP_SENTINEL);
        } else {
            let v = match tap_mode {
                Dflash2TapMode::Pre => id.checked_sub(1).ok_or_else(|| {
                    EngError::BadRequest(format!(
                        "DFlash2 pre-visit tap id {id} cannot precede visit 0"
                    ))
                })?,
                Dflash2TapMode::Post => id,
            };
            visits.push(v);
        }
    }
    TargetTapSpec::new(visits, per_tap_width, trunk_visits)
}

/// Minimal device-step contract required by [`TappedSpecBackend`].
pub(crate) trait TappedStep {
    const OPERATION: &'static str;

    /// Parameter-free embedding RMSNorm epsilon for target inputs (`NormedEmbedding`); the
    /// drafter's own token lookup stays raw.
    fn target_embed_norm_eps(&self) -> Option<f32> {
        None
    }

    /// Feeds prompt/replay embedding rows starting at `pos`, recording and committing all feature
    /// taps into `taps`.
    fn feed_tapped(
        &mut self,
        embed_rows: &[f32],
        pos: usize,
        taps: &mut FeatureTapBuffer,
    ) -> Result<(), EngError>;

    /// Evaluates one solo decode token at `pos`, committing its feature tap into `taps` and
    /// returning host logits.
    fn decode_tapped(
        &mut self,
        embed_row: &[f32],
        pos: usize,
        taps: &mut FeatureTapBuffer,
    ) -> Result<Vec<f32>, EngError>;

    /// Evaluates a multi-row verify window (`m` rows starting at `pos`), staging all `m` feature
    /// tap rows in `taps` (without committing them yet) and returning `m` host logit rows.
    /// When on-device recurrent checkpoints are enabled, snapshots each intermediate row `0..m-1`.
    fn verify_rows_tapped(
        &mut self,
        embed_rows: &[f32],
        pos: usize,
        taps: &mut FeatureTapBuffer,
    ) -> Result<Vec<Vec<f32>>, EngError>;

    /// Evaluates one solo decode token at `pos` with on-device greedy argmax over `sampler_vocab`,
    /// committing its feature tap into `taps` and avoiding full-vocabulary logits D2H.
    fn decode_greedy_tapped(
        &mut self,
        _embed_row: &[f32],
        _pos: usize,
        _taps: &mut FeatureTapBuffer,
        _sampler_vocab: usize,
    ) -> Result<Option<u32>, EngError> {
        Ok(None)
    }

    /// Evaluates a multi-row verify window (`m` rows starting at `pos`) with on-device greedy
    /// argmax over `sampler_vocab`, staging all `m` feature tap rows without downloading logits.
    fn verify_rows_greedy_tapped(
        &mut self,
        _embed_rows: &[f32],
        _pos: usize,
        _taps: &mut FeatureTapBuffer,
        _sampler_vocab: usize,
    ) -> Result<Option<Vec<u32>>, EngError> {
        Ok(None)
    }

    /// Whether a verify window of `rows` inputs starting at `pos` over `sampler_vocab` can run
    /// device-only via [`Self::verify_rows_device_only_tapped`] for exact OneHot verification.
    fn can_verify_rows_exact(&self, _rows: usize, _pos: usize, _sampler_vocab: usize) -> bool {
        false
    }

    /// Evaluates a multi-row verify window (`m` rows starting at `pos`) on device without
    /// downloading `[m][vocab]` logits or staging taps to host yet. Returning `Ok(false)` leaves
    /// state untouched for fallback to [`Self::verify_rows_tapped`].
    fn verify_rows_device_only_tapped(
        &mut self,
        _embed_rows: &[f32],
        _pos: usize,
        _taps: &mut FeatureTapBuffer,
    ) -> Result<bool, EngError> {
        Ok(false)
    }

    /// Evaluates a multi-row verify window with the opt-in device-side OneHot verifier and
    /// returns the exact chain verdict. Returning `Ok(None)` keeps the host FP64 reference path.
    #[allow(clippy::too_many_arguments)]
    fn verify_rows_exact_tapped(
        &mut self,
        _pos: usize,
        _taps: &mut FeatureTapBuffer,
        _drafts: &[u32],
        _sampler_vocab: usize,
        _seed: u64,
        _params: SamplingParams,
        _eos: &[u32],
        _limit: usize,
    ) -> Result<Option<ChainVerdict>, EngError> {
        Ok(None)
    }

    /// Optional device-resident view of the most recently verified window's accepted taps.
    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    fn device_taps(
        &self,
        _start_pos: usize,
        _valid_rows: usize,
        _expected_visits: &[usize],
        _per_tap_width: usize,
    ) -> Option<crate::family::speculate::driver::DeviceTaps<'_>> {
        None
    }

    /// Whether on-device per-row recurrent checkpoints are active for verify rollback.
    fn has_verify_checkpoints(&self) -> bool;

    /// Execution mode of the most recent decode or verify step.
    fn last_verify_step_kind(&self) -> VerifyStepKind {
        VerifyStepKind::Replay
    }

    /// Active native KV representation label on the target model step (`None` when unreported).
    fn kv_dtype_label(&self) -> Option<String> {
        None
    }

    /// Active native KV transform on the target model step ([`KvTransformMeta::NONE`] when plain).
    fn kv_transform(&self) -> crate::family::kv_format::KvTransformMeta {
        crate::family::kv_format::KvTransformMeta::NONE
    }

    /// Enables or disables CUDA Graph capture/replay for verify windows (default enabled).
    fn set_verify_graphs_enabled(&mut self, _enabled: bool) {}

    /// Restores the on-device recurrent checkpoint after `kept_rows` (`1 <= kept_rows < m`).
    fn restore_verify_checkpoint(&mut self, kept_rows: usize) -> Result<(), EngError>;

    /// Binds dormant chunk identity to the opened GGUF checkpoint/tokenizer metadata.
    fn configure_dormant_identity(&mut self, _header: &GgufHeader) -> Result<(), EngError> {
        Ok(())
    }

    /// Borrows dormant execution handles when active.
    fn dormant_parts_mut(&mut self) -> Option<DormantParts<'_>> {
        None
    }

    fn reset(&mut self) -> Result<(), EngError>;
    fn reset_running(&mut self) -> Result<(), EngError>;
    fn kept_bytes(&self) -> u64;
    fn keep(&self, rows: usize) -> Result<Kept, EngError>;
    fn put_back(&mut self, kept: &Kept) -> Result<(), EngError>;
}

/// Shared [`StepVerifyBackend`] adapter pairing any [`TappedStep`] with [`FeatureTapBuffer`] and
/// [`CudaHeadOutput`].
pub(crate) struct TappedSpecBackend<S, E = CudaHeadOutput> {
    step: S,
    taps: FeatureTapBuffer,
    output: E,
    pending_window: Option<(usize, usize)>,
    /// Committed `(start_pos, valid_rows)` range still resident in the step's device tap buffer.
    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    committed_device_taps: Option<(usize, usize)>,
    /// Test-only override of the default-off `FIFI_DEVICE_EXACT_VERIFY` switch.
    device_exact_verify_override: Option<bool>,
}

impl<S: TappedStep, E: TargetEmbedding> TappedSpecBackend<S, E> {
    pub(crate) fn new(
        mut step: S,
        file: &Arc<GgufWeights>,
        taps: FeatureTapBuffer,
        output: E,
    ) -> Result<Self, EngError> {
        step.configure_dormant_identity(file.header())?;
        Ok(Self::over(step, taps, output))
    }

    /// The tapped features per position, read by the device tests beside the logits.
    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "tapped features are inspected by the device tests"
        )
    )]
    pub(crate) fn tapped_features(&self) -> &[std::sync::Arc<[f32]>] {
        self.taps.features()
    }
    /// The tapped rows of the chunk in flight, per window row.
    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "staged tap rows are inspected by the device tests"
        )
    )]
    pub(crate) fn tapped_staging(&self) -> &[Vec<f32>] {
        self.taps.staged()
    }
    /// The backend over a step whose GGUF identity is already bound, or that has none to bind.
    pub(crate) fn over(step: S, taps: FeatureTapBuffer, output: E) -> Self {
        Self {
            step,
            taps,
            output,
            pending_window: None,
            #[cfg(all(feature = "native-cuda", target_os = "linux"))]
            committed_device_taps: None,
            device_exact_verify_override: None,
        }
    }

    /// Test-only: forces the device-side exact verifier on or off without touching the process
    /// environment. Production always leaves this `None` and reads the default-off switch.
    #[cfg(test)]
    pub(crate) fn set_device_exact_verify_for_tests(&mut self, enabled: bool) {
        self.device_exact_verify_override = Some(enabled);
    }
}

#[cfg(all(test, feature = "native-cuda", target_os = "linux"))]
impl<S: TappedStep + StepModelHost, E> TappedSpecBackend<S, E> {
    /// Test-only: the step the backend drives.
    pub(crate) fn test_step(&self) -> &S {
        &self.step
    }

    /// Test-only: the stages of the walks recorded on this thread since the last drain, oldest
    /// first.
    pub(crate) fn take_test_stages(&self) -> Vec<TestStage> {
        test_stages::take()
    }

    /// Test-only: how many recorded ranges changed between their two reads.
    pub(crate) fn unstable_test_ranges(&self) -> usize {
        test_stages::unstable()
    }

    /// Test-only: records the stages of the coming walks. The device spec path then runs eagerly,
    /// since a recording synchronizes.
    pub(crate) fn record_stages(&mut self) {
        test_stages::arm();
        if let Some(spec) = self.step.host_verify_spec_mut() {
            spec.set_graphs_enabled(false);
        }
    }
}

impl<S: TappedStep> TappedSpecBackend<S, CudaHeadOutput> {
    #[cfg_attr(
        not(test),
        allow(dead_code, reason = "host embed cache telemetry inspected in tests")
    )]
    pub(crate) fn embed_cache_stats(&self) -> (u64, u64) {
        self.output.embed_cache_stats()
    }
}

impl<S: TappedStep, E: TargetEmbedding> StepVerifyBackend for TappedSpecBackend<S, E> {
    const OPERATION: &'static str = S::OPERATION;

    fn feed_rows(&mut self, tokens: &[u32], pos: usize) -> Result<(), EngError> {
        const TAPPED_PREFILL_CHUNK: usize = 1024;
        self.pending_window = None;
        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
        {
            self.committed_device_taps = None;
        }
        if pos < self.taps.len() {
            self.taps.truncate(pos);
        }
        let total_end = pos.saturating_add(tokens.len());
        let skip_until = self
            .taps
            .retain_tail()
            .map_or(0, |keep| total_end.saturating_sub(keep));
        self.taps.set_prefill_skip_until(skip_until);
        let mut cursor = pos;
        let res = (|| -> Result<(), EngError> {
            for chunk in tokens.chunks(TAPPED_PREFILL_CHUNK) {
                let rows = self.output.embed_rows(chunk)?;
                if let Some((ctx, stream, state, d)) = self.step.dormant_parts_mut() {
                    d.note_tokens(ctx, stream, state, cursor, chunk)?;
                }
                self.step.feed_tapped(&rows, cursor, &mut self.taps)?;
                cursor = cursor.saturating_add(chunk.len());
            }
            Ok(())
        })();
        self.taps.set_prefill_skip_until(0);
        res
    }

    fn decode_row_logits(&mut self, token: u32, pos: usize) -> Result<Vec<f32>, EngError> {
        self.pending_window = None;
        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
        {
            self.committed_device_taps = None;
        }
        if pos < self.taps.len() {
            self.taps.truncate(pos);
        }
        let row = self.output.embed_rows(&[token])?;
        if let Some((ctx, stream, state, d)) = self.step.dormant_parts_mut() {
            d.note_tokens(ctx, stream, state, pos, &[token])?;
        }
        self.step.decode_tapped(&row, pos, &mut self.taps)
    }

    fn decode_row_greedy(
        &mut self,
        token: u32,
        pos: usize,
        sampler_vocab: usize,
    ) -> Result<Option<u32>, EngError> {
        self.pending_window = None;
        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
        {
            self.committed_device_taps = None;
        }
        if pos < self.taps.len() {
            self.taps.truncate(pos);
        }
        let row = self.output.embed_rows(&[token])?;
        if let Some((ctx, stream, state, d)) = self.step.dormant_parts_mut() {
            d.note_tokens(ctx, stream, state, pos, &[token])?;
        }
        self.step
            .decode_greedy_tapped(&row, pos, &mut self.taps, sampler_vocab)
    }

    fn verify_rows_logits(
        &mut self,
        tokens: &[u32],
        pos: usize,
    ) -> Result<Vec<Vec<f32>>, EngError> {
        self.pending_window = None;
        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
        {
            self.committed_device_taps = None;
        }
        if pos < self.taps.len() {
            self.taps.truncate(pos);
        }
        let rows = self.output.embed_rows(tokens)?;
        if let Some((ctx, stream, state, d)) = self.step.dormant_parts_mut() {
            d.note_tokens(ctx, stream, state, pos, tokens)?;
        }
        let logits = self.step.verify_rows_tapped(&rows, pos, &mut self.taps)?;
        self.pending_window = Some((pos, tokens.len()));
        Ok(logits)
    }

    fn verify_rows_greedy(
        &mut self,
        tokens: &[u32],
        pos: usize,
        sampler_vocab: usize,
    ) -> Result<Option<Vec<u32>>, EngError> {
        self.pending_window = None;
        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
        {
            self.committed_device_taps = None;
        }
        if pos < self.taps.len() {
            self.taps.truncate(pos);
        }
        let rows = self.output.embed_rows(tokens)?;
        if let Some((ctx, stream, state, d)) = self.step.dormant_parts_mut() {
            d.note_tokens(ctx, stream, state, pos, tokens)?;
        }
        let Some(picked) =
            self.step
                .verify_rows_greedy_tapped(&rows, pos, &mut self.taps, sampler_vocab)?
        else {
            return Ok(None);
        };
        self.pending_window = Some((pos, tokens.len()));
        Ok(Some(picked))
    }

    fn can_verify_rows_exact(
        &self,
        rows: usize,
        pos: usize,
        sampler_vocab: usize,
        params: SamplingParams,
    ) -> bool {
        let enabled = self
            .device_exact_verify_override
            .unwrap_or_else(device_exact_verification_enabled);
        rows >= 2
            && enabled
            && exact_verify_params_supported(params)
            && self.step.can_verify_rows_exact(rows, pos, sampler_vocab)
    }

    fn verify_rows_device_only(
        &mut self,
        tokens: &[u32],
        pos: usize,
        sampler_vocab: usize,
        params: SamplingParams,
    ) -> Result<bool, EngError> {
        self.pending_window = None;
        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
        {
            self.committed_device_taps = None;
        }
        if !self.can_verify_rows_exact(tokens.len(), pos, sampler_vocab, params) {
            return Ok(false);
        }
        if pos < self.taps.len() {
            self.taps.truncate(pos);
        }
        let rows = self.output.embed_rows(tokens)?;
        if let Some((ctx, stream, state, d)) = self.step.dormant_parts_mut() {
            d.note_tokens(ctx, stream, state, pos, tokens)?;
        }
        if !self
            .step
            .verify_rows_device_only_tapped(&rows, pos, &mut self.taps)?
        {
            return Ok(false);
        }
        self.pending_window = Some((pos, tokens.len()));
        Ok(true)
    }

    fn verify_rows_exact(
        &mut self,
        tokens: &[u32],
        pos: usize,
        sampler_vocab: usize,
        seed: u64,
        params: SamplingParams,
        eos: &[u32],
        limit: usize,
    ) -> Result<Option<ChainVerdict>, EngError> {
        let enabled = self
            .device_exact_verify_override
            .unwrap_or_else(device_exact_verification_enabled);
        if tokens.len() < 2 || !enabled || !exact_verify_params_supported(params) {
            return Ok(None);
        }
        // The verifier consumes the device logits left by the immediately preceding
        // `verify_rows_device_only` or `verify_rows_logits` window; without that exact window
        // it keeps the host FP64 path.
        if self.pending_window != Some((pos, tokens.len())) {
            return Ok(None);
        }
        let verdict = self.step.verify_rows_exact_tapped(
            pos,
            &mut self.taps,
            &tokens[1..],
            sampler_vocab,
            seed,
            params,
            eos,
            limit,
        );
        if verdict.is_err() {
            // Do not leave a stale window eligible for a later device-only retry.
            self.pending_window = None;
            #[cfg(all(feature = "native-cuda", target_os = "linux"))]
            {
                self.committed_device_taps = None;
            }
        }
        verdict
    }

    fn commit_rows(&mut self, committed_rows: usize) -> Result<(), EngError> {
        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
        {
            self.committed_device_taps = None;
        }
        if let Some((base_pos, window_len)) = self.pending_window.take() {
            let kept_rows = committed_rows.saturating_sub(base_pos);
            if self.step.has_verify_checkpoints() && kept_rows > 0 && kept_rows < window_len {
                self.step.restore_verify_checkpoint(kept_rows)?;
            }
            if let Some((ctx, stream, state, d)) = self.step.dormant_parts_mut() {
                d.commit_verify_window(ctx, stream, state, base_pos, kept_rows, window_len)?;
            }
            if self.step.has_verify_checkpoints()
                || kept_rows == window_len
                || self.step.kept_bytes() == 0
            {
                // A stateless step (no recurrent buffers to snapshot or replay) still stages
                // its accepted tap rows here; commit only the accepted prefix.
                self.taps.finish_chunk(kept_rows)?;
                #[cfg(all(feature = "native-cuda", target_os = "linux"))]
                {
                    self.committed_device_taps =
                        (kept_rows > 0 && kept_rows <= window_len).then_some((base_pos, kept_rows));
                }
            } else {
                // Non-checkpointed fallback already replayed accepted rows via `feed_rows`.
                self.taps.truncate(committed_rows);
            }
        } else {
            if let Some((ctx, stream, state, d)) = self.step.dormant_parts_mut() {
                d.commit_verify_window(ctx, stream, state, committed_rows, 0, 1)?;
            }
            self.taps.truncate(committed_rows);
        }
        Ok(())
    }

    fn handles_window_rollback(&self) -> bool {
        self.step.has_verify_checkpoints()
    }

    fn last_verify_step_kind(&self) -> VerifyStepKind {
        self.step.last_verify_step_kind()
    }

    fn kv_dtype_label(&self) -> Option<String> {
        self.step.kv_dtype_label()
    }

    fn kv_transform(&self) -> crate::family::kv_format::KvTransformMeta {
        self.step.kv_transform()
    }

    fn draft_conditioning(&self) -> Option<TargetConditioning<'_>> {
        self.output.draft_output().map(|output| {
            #[allow(unused_mut)]
            let mut cond = self.taps.as_conditioning(output);
            #[cfg(all(feature = "native-cuda", target_os = "linux"))]
            {
                cond.device_taps =
                    self.committed_device_taps
                        .and_then(|(start_pos, valid_rows)| {
                            self.step.device_taps(
                                start_pos,
                                valid_rows,
                                &self.taps.spec().visits,
                                self.taps.spec().per_tap_width,
                            )
                        });
            }
            cond
        })
    }

    fn tap_snapshot_bytes(&self) -> u64 {
        self.taps.snapshot_bytes()
    }

    fn snapshot_taps(&self) -> Option<crate::family::speculate::taps::TapSnapshot> {
        Some(self.taps.snapshot())
    }

    fn restore_taps(
        &mut self,
        snapshot: &crate::family::speculate::taps::TapSnapshot,
    ) -> Result<(), EngError> {
        self.pending_window = None;
        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
        {
            self.committed_device_taps = None;
        }
        self.taps.restore_snapshot(snapshot)
    }

    fn reset(&mut self) -> Result<(), EngError> {
        self.pending_window = None;
        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
        {
            self.committed_device_taps = None;
        }
        self.taps.reset();
        self.step.reset()
    }

    fn reset_running(&mut self) -> Result<(), EngError> {
        self.pending_window = None;
        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
        {
            self.committed_device_taps = None;
        }
        self.taps.reset();
        self.step.reset_running()
    }

    fn kept_bytes(&self) -> u64 {
        self.step.kept_bytes()
    }

    fn keep(&self, rows: usize) -> Result<Kept, EngError> {
        self.step.keep(rows)
    }

    fn put_back(&mut self, kept: &Kept) -> Result<(), EngError> {
        self.pending_window = None;
        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
        {
            self.committed_device_taps = None;
        }
        self.taps.truncate(kept.rows);
        self.step.put_back(kept)
    }
}

/// Complete speculative executor type served over any [`TappedStep`].
pub(crate) type TappedDflash2Executor<S> =
    SpeculativeDecode<StepWindowModel<TappedSpecBackend<S>>, Dflash2Drafter>;

/// Opens the DFlash2 drafter on CUDA, wires shared `CudaHeadOutput` and `FeatureTapBuffer`, and
/// returns a ready [`TappedDflash2Executor`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn open_dflash2_executor<S: TappedStep>(
    mut step: S,
    ctx: Rc<CudaContext>,
    head: &'static NativeWeight,
    file: &Arc<GgufWeights>,
    vocab: usize,
    hidden: usize,
    trunk_visits: usize,
    eos: Vec<u32>,
    sampler_vocab: usize,
    context_limit: usize,
    options: &Dflash2ServeOptions,
) -> Result<(TappedDflash2Executor<S>, usize), EngError> {
    step.set_verify_graphs_enabled(options.verify_graphs);
    let mut drafter = Dflash2Drafter::open(&options.drafter_path)?;
    drafter.enable_cuda(&ctx, |_| crate::family::mem::DEVICE.runtime_overhead_floor)?;
    let cfg = drafter.config().clone();
    let max_drafts = options
        .max_drafts
        .unwrap_or_else(|| cfg.draft_count())
        .min(cfg.draft_count())
        .max(1);
    let tap_spec = resolve_tap_spec(
        &cfg.target_visits,
        cfg.target_hidden_size,
        trunk_visits,
        options.tap_mode,
    )?;
    let retain_tail = cfg.sliding_window.saturating_add(64);
    let taps = FeatureTapBuffer::with_retain_tail(tap_spec, retain_tail);
    let embed_norm_eps = step.target_embed_norm_eps();
    let output = CudaHeadOutput::new(ctx, head, file, vocab, hidden, max_drafts, embed_norm_eps)?;
    output.pin_embedding(cfg.mask_token_id)?;
    let backend = TappedSpecBackend::new(step, file, taps, output)?;
    let model = StepWindowModel::over(backend);
    let mut speculator = Speculator::new(drafter, max_drafts);
    if options.adaptive {
        // Initial dense-model prior (T_1=10ms, mild slope=0.35ms/row); online observations
        // replace buckets automatically during serving.
        speculator = speculator.with_cost_model(VerifyCostModel::new(10.0, 0.35, 0.0));
    }
    let exec = SpeculativeDecode::new(model, speculator, eos, sampler_vocab, context_limit);
    Ok((exec, max_drafts))
}
