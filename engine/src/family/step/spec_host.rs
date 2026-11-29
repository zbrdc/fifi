//! Shared CUDA DFlash2 speculative serving host over any [`TappedStep`] backend.
//!
//! Connects a device step's tapped forward walk and on-device recurrent rollback checkpoints to
//! [`StepWindowModel`], [`CudaHeadOutput`], [`Dflash2Drafter`], and [`SpeculativeDecode`].
//! Opt-in via `FIFI_SENSENOVA_DFLASH2_GGUF` (default-off).

use std::path::PathBuf;
use std::rc::Rc;
use std::sync::Arc;

use crate::EngError;
use crate::family::executor::SpeculativeDecode;
use crate::family::project::Projector;
use crate::family::project::gguf::{GgufMatrix, GgufProjector};
use crate::family::session::Kept;
use crate::family::speculate::cuda_output::CudaHeadOutput;
use crate::family::speculate::dflash2::Dflash2Drafter;
use crate::family::speculate::driver::{Speculator, TargetConditioning};
use crate::family::speculate::planner::VerifyCostModel;
use crate::family::speculate::taps::{FINAL_NORM_TAP_SENTINEL, FeatureTapBuffer, TargetTapSpec};
use crate::family::step::rows::{Norm, StepIo, q8};
use crate::family::step::verify::{StepVerifyBackend, StepWindowModel};
use crate::kernels::cuda::{CudaContext, DeviceBuffer, DeviceStream, NativeWeight};
use crate::weights::GgufWeights;

const F32: usize = size_of::<f32>();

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

/// Projects `m` already-quantized `normed_q8` rows through `head` in one column-invariant launch
/// into `logits_buf` and reads back `m` host logit rows.
#[allow(clippy::too_many_arguments)]
pub(crate) fn project_verify_logits(
    ctx: &CudaContext,
    stream: &DeviceStream,
    head: &NativeWeight,
    normed_q8: &DeviceBuffer,
    logits_buf: &DeviceBuffer,
    m: usize,
    hidden: usize,
    vocab: usize,
) -> Result<Vec<Vec<f32>>, EngError> {
    let q8_range = normed_q8.range(0, q8(hidden, m))?;
    let y_range = logits_buf.range(0, m * vocab * F32)?;
    ctx.matvec_native_invariant(stream, head, q8_range, y_range, m)?;
    let flat = read_f32_rows(stream, logits_buf, m * vocab)?;
    Ok(flat.chunks_exact(vocab).map(<[f32]>::to_vec).collect())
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
}

impl Dflash2ServeOptions {
    /// Reads opt-in DFlash2 serving variables. Returns `Ok(None)` when
    /// `FIFI_SENSENOVA_DFLASH2_GGUF` is unset or empty (default-off).
    pub(crate) fn from_env() -> Result<Option<Self>, EngError> {
        let Some(raw_path) = std::env::var_os("FIFI_SENSENOVA_DFLASH2_GGUF") else {
            return Ok(None);
        };
        if raw_path.is_empty() {
            return Ok(None);
        }
        let max_drafts = match std::env::var("FIFI_SENSENOVA_DFLASH2_MAX_DRAFTS") {
            Ok(v) if !v.trim().is_empty() => {
                let parsed = v.trim().parse::<usize>().map_err(|_| {
                    EngError::BadRequest(format!(
                        "FIFI_SENSENOVA_DFLASH2_MAX_DRAFTS must be a positive integer, got {v:?}"
                    ))
                })?;
                if parsed == 0 {
                    return Err(EngError::BadRequest(
                        "FIFI_SENSENOVA_DFLASH2_MAX_DRAFTS must be >= 1".into(),
                    ));
                }
                Some(parsed)
            }
            _ => None,
        };
        let adaptive = std::env::var("FIFI_SENSENOVA_DFLASH2_ADAPTIVE")
            .ok()
            .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "on"));
        let tap_mode = match std::env::var("FIFI_SENSENOVA_DFLASH2_TAP_MODE") {
            Ok(v) => match v.trim().to_ascii_lowercase().as_str() {
                "" | "pre" => Dflash2TapMode::Pre,
                "post" => Dflash2TapMode::Post,
                other => {
                    return Err(EngError::BadRequest(format!(
                        "FIFI_SENSENOVA_DFLASH2_TAP_MODE must be 'pre' or 'post', got {other:?}"
                    )));
                }
            },
            Err(_) => Dflash2TapMode::Pre,
        };
        Ok(Some(Self {
            drafter_path: PathBuf::from(raw_path),
            max_drafts,
            adaptive,
            tap_mode,
        }))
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

    /// Whether on-device per-row recurrent checkpoints are active for verify rollback.
    fn has_verify_checkpoints(&self) -> bool;

    /// Restores the on-device recurrent checkpoint after `kept_rows` (`1 <= kept_rows < m`).
    fn restore_verify_checkpoint(&mut self, kept_rows: usize) -> Result<(), EngError>;

    fn reset(&mut self) -> Result<(), EngError>;
    fn reset_running(&mut self) -> Result<(), EngError>;
    fn kept_bytes(&self) -> u64;
    fn keep(&self, rows: usize) -> Result<Kept, EngError>;
    fn put_back(&mut self, kept: &Kept) -> Result<(), EngError>;
}

/// Shared [`StepVerifyBackend`] adapter pairing any [`TappedStep`] with [`FeatureTapBuffer`] and
/// [`CudaHeadOutput`].
pub(crate) struct TappedSpecBackend<S> {
    step: S,
    embd: GgufMatrix,
    projector: GgufProjector,
    taps: FeatureTapBuffer,
    output: CudaHeadOutput,
    pending_window: Option<(usize, usize)>,
}

impl<S: TappedStep> TappedSpecBackend<S> {
    pub(crate) fn new(
        step: S,
        file: &Arc<GgufWeights>,
        vocab: usize,
        hidden: usize,
        taps: FeatureTapBuffer,
        output: CudaHeadOutput,
    ) -> Result<Self, EngError> {
        Ok(Self {
            step,
            embd: GgufMatrix::new(file.header(), "token_embd.weight", vocab, hidden)?,
            projector: GgufProjector::new(Arc::clone(file)),
            taps,
            output,
            pending_window: None,
        })
    }
}

impl<S: TappedStep> StepVerifyBackend for TappedSpecBackend<S> {
    const OPERATION: &'static str = S::OPERATION;

    fn feed_rows(&mut self, tokens: &[u32], pos: usize) -> Result<(), EngError> {
        self.pending_window = None;
        if pos < self.taps.len() {
            self.taps.truncate(pos);
        }
        let rows = self.projector.rows(&self.embd, tokens)?;
        self.step.feed_tapped(&rows, pos, &mut self.taps)
    }

    fn decode_row_logits(&mut self, token: u32, pos: usize) -> Result<Vec<f32>, EngError> {
        self.pending_window = None;
        if pos < self.taps.len() {
            self.taps.truncate(pos);
        }
        let row = self.projector.rows(&self.embd, &[token])?;
        self.step.decode_tapped(&row, pos, &mut self.taps)
    }

    fn verify_rows_logits(
        &mut self,
        tokens: &[u32],
        pos: usize,
    ) -> Result<Vec<Vec<f32>>, EngError> {
        self.pending_window = None;
        if pos < self.taps.len() {
            self.taps.truncate(pos);
        }
        let rows = self.projector.rows(&self.embd, tokens)?;
        let logits = self.step.verify_rows_tapped(&rows, pos, &mut self.taps)?;
        self.pending_window = Some((pos, tokens.len()));
        Ok(logits)
    }

    fn commit_rows(&mut self, committed_rows: usize) -> Result<(), EngError> {
        if let Some((base_pos, window_len)) = self.pending_window.take() {
            let kept_rows = committed_rows.saturating_sub(base_pos);
            if self.step.has_verify_checkpoints() && kept_rows > 0 && kept_rows < window_len {
                self.step.restore_verify_checkpoint(kept_rows)?;
            }
            if self.step.has_verify_checkpoints() || kept_rows == window_len {
                self.taps.finish_chunk(kept_rows)?;
            } else {
                // Non-checkpointed fallback already replayed accepted rows via `feed_rows`.
                self.taps.truncate(committed_rows);
            }
        } else {
            self.taps.truncate(committed_rows);
        }
        Ok(())
    }

    fn handles_window_rollback(&self) -> bool {
        self.step.has_verify_checkpoints()
    }

    fn draft_conditioning(&self) -> Option<TargetConditioning<'_>> {
        Some(self.taps.as_conditioning(&self.output))
    }

    fn reset(&mut self) -> Result<(), EngError> {
        self.pending_window = None;
        self.taps.reset();
        self.step.reset()
    }

    fn reset_running(&mut self) -> Result<(), EngError> {
        self.pending_window = None;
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
    step: S,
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
    let taps = FeatureTapBuffer::new(tap_spec);
    let output = CudaHeadOutput::new(ctx, head, file, vocab, hidden, max_drafts)?;
    let backend = TappedSpecBackend::new(step, file, vocab, hidden, taps, output)?;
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
