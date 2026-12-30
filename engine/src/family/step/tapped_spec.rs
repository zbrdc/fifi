//! Shared backend-agnostic DFlash2 speculative serving contract over any [`TappedStep`].
//!
//! Connects a step backend's tapped forward walk and rollback contract to [`StepWindowModel`],
//! [`TargetEmbedding`], [`Dflash2Drafter`], and [`SpeculativeDecode`].
//! Opt-in via `FIFI_DFLASH2_GGUF` (legacy alias `FIFI_SENSENOVA_DFLASH2_GGUF`, default-off).

use std::path::PathBuf;
use std::sync::Arc;

use crate::EngError;
use crate::family::executor::SpeculativeDecode;
use crate::family::sampler::SamplingParams;
use crate::family::session::Kept;
use crate::family::speculate::dflash2::Dflash2Drafter;
use crate::family::speculate::driver::{Speculator, TargetConditioning};
use crate::family::speculate::exact_sample::ChainVerdict;
use crate::family::speculate::planner::{VerifyCostModel, VerifyStepKind};
use crate::family::speculate::rollback::SwaRingSpec;
use crate::family::speculate::taps::{
    FINAL_NORM_TAP_SENTINEL, FeatureTapBuffer, TapSnapshot, TargetEmbedding, TargetTapSpec,
};
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
use crate::family::step::dormant_exec::DormantParts;
use crate::family::step::verify::{StepVerifyBackend, StepWindowModel};
use crate::weights::{GgufHeader, GgufWeights};

/// Reports whether `FIFI_DEVICE_EXACT_VERIFY=1|true|on` enables the device-side exact verifier.
/// Defaults to off.
fn device_exact_verification_enabled_from(value: Result<String, std::env::VarError>) -> bool {
    match value {
        Ok(value) => crate::env_switch::parse_bool_word(&value, false).unwrap_or(false),
        Err(_) => false,
    }
}

fn device_exact_verification_enabled() -> bool {
    device_exact_verification_enabled_from(std::env::var("FIFI_DEVICE_EXACT_VERIFY"))
}

fn exact_verify_params_supported(params: SamplingParams) -> bool {
    !params.is_greedy()
        && params.top_k() == 0
        && params.top_p() >= 1.0
        && !params.has_distribution_truncation()
}

/// Whether DFlash2 target layer ids tap the residual entering (`Pre`) or leaving (`Post`) each
/// listed visit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Dflash2TapMode {
    Pre,
    Post,
}

/// Opt-in environment settings for serving a step model with a DFlash2 drafter.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Dflash2ServeOptions {
    pub(crate) drafter_path: PathBuf,
    pub(crate) max_drafts: Option<usize>,
    pub(crate) adaptive: bool,
    pub(crate) tap_mode: Dflash2TapMode,
    /// Enables multi-layout CUDA Graph capture and replay for verify windows (`FIFI_VERIFY_GRAPH`: `0`, `false` and `off` disable it).
    /// A value that is not UTF-8 is refused.
    pub(crate) verify_graphs: bool,
}

/// The switch of `verify_graphs`: unset or any other value enables the graphs. `0`, `false` and `off` disable them.
const VERIFY_GRAPH_ENV: &str = "FIFI_VERIFY_GRAPH";

fn first_non_empty_os(
    primary: Option<std::ffi::OsString>,
    legacy: Option<std::ffi::OsString>,
) -> Option<std::ffi::OsString> {
    primary
        .filter(|value| !value.is_empty())
        .or_else(|| legacy.filter(|value| !value.is_empty()))
}

/// A setting of the DFlash2 serve options. A value that is not UTF-8 is refused
/// through [`crate::env_switch::read_env_opt`].
fn draft_setting(
    name: &str,
    value: Result<String, std::env::VarError>,
) -> Result<Option<String>, EngError> {
    crate::env_switch::read_env_opt(name, value).map_err(EngError::BadRequest)
}

fn first_non_empty_env(primary: Option<String>, legacy: Option<String>) -> Option<String> {
    primary
        .filter(|value| !value.trim().is_empty())
        .or_else(|| legacy.filter(|value| !value.trim().is_empty()))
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

/// Whether the environment requests DFlash2 speculation via `FIFI_DFLASH2_GGUF` or legacy
/// `FIFI_SENSENOVA_DFLASH2_GGUF`. Does not parse other settings or open the file.
pub(crate) fn dflash2_requested() -> bool {
    first_non_empty_os(
        std::env::var_os("FIFI_DFLASH2_GGUF"),
        std::env::var_os("FIFI_SENSENOVA_DFLASH2_GGUF"),
    )
    .is_some()
}

impl Dflash2ServeOptions {
    /// Reads opt-in DFlash2 serving variables, preferring `FIFI_DFLASH2_*` with fallback to
    /// legacy `FIFI_SENSENOVA_DFLASH2_*`. Returns `Ok(None)` without a non-empty draft path.
    pub(crate) fn from_env() -> Result<Option<Self>, EngError> {
        let gguf = first_non_empty_os(
            std::env::var_os("FIFI_DFLASH2_GGUF"),
            std::env::var_os("FIFI_SENSENOVA_DFLASH2_GGUF"),
        );
        if gguf.is_none() {
            return Ok(None);
        }
        let max_drafts = first_non_empty_env(
            draft_setting(
                "FIFI_DFLASH2_MAX_DRAFTS",
                std::env::var("FIFI_DFLASH2_MAX_DRAFTS"),
            )?,
            draft_setting(
                "FIFI_SENSENOVA_DFLASH2_MAX_DRAFTS",
                std::env::var("FIFI_SENSENOVA_DFLASH2_MAX_DRAFTS"),
            )?,
        );
        let adaptive = first_non_empty_env(
            draft_setting(
                "FIFI_DFLASH2_ADAPTIVE",
                std::env::var("FIFI_DFLASH2_ADAPTIVE"),
            )?,
            draft_setting(
                "FIFI_SENSENOVA_DFLASH2_ADAPTIVE",
                std::env::var("FIFI_SENSENOVA_DFLASH2_ADAPTIVE"),
            )?,
        );
        let tap_mode = first_non_empty_env(
            draft_setting(
                "FIFI_DFLASH2_TAP_MODE",
                std::env::var("FIFI_DFLASH2_TAP_MODE"),
            )?,
            draft_setting(
                "FIFI_SENSENOVA_DFLASH2_TAP_MODE",
                std::env::var("FIFI_SENSENOVA_DFLASH2_TAP_MODE"),
            )?,
        );
        let verify_graph = draft_setting(VERIFY_GRAPH_ENV, std::env::var(VERIFY_GRAPH_ENV))?;
        parse_dflash2_options(gguf, max_drafts, adaptive, tap_mode, verify_graph)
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

/// Minimal step backend contract required by [`TappedSpecBackend`].
pub(crate) trait TappedStep {
    const OPERATION: &'static str;

    /// Parameter-free embedding RMSNorm epsilon for target inputs (`NormedEmbedding`).
    /// The drafter's own token lookup stays raw.
    fn target_embed_norm_eps(&self) -> Option<f32> {
        None
    }

    /// Returns sliding-window attention ring bounds for steps with a sliding ring cache.
    fn swa_ring(&self) -> Option<SwaRingSpec> {
        None
    }

    /// Feeds prompt or replay embedding rows starting at `pos` and commits feature taps.
    fn feed_tapped(
        &mut self,
        embed_rows: &[f32],
        pos: usize,
        taps: &mut FeatureTapBuffer,
    ) -> Result<(), EngError>;

    /// Runs one solo decode token at `pos`, commits its feature tap, and returns host logits.
    fn decode_tapped(
        &mut self,
        embed_row: &[f32],
        pos: usize,
        taps: &mut FeatureTapBuffer,
    ) -> Result<Vec<f32>, EngError>;

    /// Runs a multi-row verify window starting at `pos`, stages all tap rows in `taps`, and
    /// returns one host logit row per input.
    /// Backends with on-device checkpoints also snapshot intermediate rows `0..m-1`.
    fn verify_rows_tapped(
        &mut self,
        embed_rows: &[f32],
        pos: usize,
        taps: &mut FeatureTapBuffer,
    ) -> Result<Vec<Vec<f32>>, EngError>;

    /// Runs one solo decode token at `pos` with device greedy argmax over `sampler_vocab`.
    fn decode_greedy_tapped(
        &mut self,
        _embed_row: &[f32],
        _pos: usize,
        _taps: &mut FeatureTapBuffer,
        _sampler_vocab: usize,
    ) -> Result<Option<u32>, EngError> {
        Ok(None)
    }

    /// Runs a multi-row verify window with device greedy argmax over `sampler_vocab` and stages
    /// all tap rows without downloading logits.
    fn verify_rows_greedy_tapped(
        &mut self,
        _embed_rows: &[f32],
        _pos: usize,
        _taps: &mut FeatureTapBuffer,
        _sampler_vocab: usize,
    ) -> Result<Option<Vec<u32>>, EngError> {
        Ok(None)
    }

    /// Whether a verify window can run device-only via [`Self::verify_rows_device_only_tapped`].
    fn can_verify_rows_exact(&self, _rows: usize, _pos: usize, _sampler_vocab: usize) -> bool {
        false
    }

    /// Runs a multi-row verify window on device without downloading `[m][vocab]` logits yet.
    /// Returning `Ok(false)` leaves state untouched for fallback to [`Self::verify_rows_tapped`].
    fn verify_rows_device_only_tapped(
        &mut self,
        _embed_rows: &[f32],
        _pos: usize,
        _taps: &mut FeatureTapBuffer,
    ) -> Result<bool, EngError> {
        Ok(false)
    }

    /// Runs the opt-in device-side OneHot verifier and returns the exact chain verdict.
    /// Returning `Ok(None)` keeps the host FP64 reference path.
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

    /// Reports whether the backend keeps on-device per-row recurrent checkpoints for rollback.
    fn has_verify_checkpoints(&self) -> bool;

    /// Execution mode of the most recent decode or verify step.
    fn last_verify_step_kind(&self) -> VerifyStepKind {
        VerifyStepKind::Replay
    }

    /// Active native KV representation label on the target model step.
    fn kv_dtype_label(&self) -> Option<String> {
        None
    }

    /// Active native KV transform on the target model step.
    fn kv_transform(&self) -> crate::family::kv_format::KvTransformMeta {
        crate::family::kv_format::KvTransformMeta::NONE
    }

    /// Enables or disables backend verify graphs.
    fn set_verify_graphs_enabled(&mut self, _enabled: bool) {}

    /// Restores the on-device recurrent checkpoint after `kept_rows` (`1 <= kept_rows < m`).
    fn restore_verify_checkpoint(&mut self, kept_rows: usize) -> Result<(), EngError>;

    /// Binds dormant chunk identity to the opened GGUF checkpoint and tokenizer metadata.
    fn configure_dormant_identity(&mut self, _header: &GgufHeader) -> Result<(), EngError> {
        Ok(())
    }

    /// Borrows active dormant execution handles, or `None`.
    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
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
/// a [`TargetEmbedding`] provider.
pub(crate) struct TappedSpecBackend<S, E> {
    step: S,
    taps: FeatureTapBuffer,
    output: E,
    pending_window: Option<(usize, usize)>,
    /// Committed `(start_pos, valid_rows)` range still resident in the step's device tap storage.
    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    committed_device_taps: Option<(usize, usize)>,
    /// Test-only override of the default-off `FIFI_DEVICE_EXACT_VERIFY` switch.
    device_exact_verify_override: Option<bool>,
}

impl<S: TappedStep, E: TargetEmbedding> TappedSpecBackend<S, E> {
    /// Creates a backend and binds dormant identity from `file`.
    pub(crate) fn new(
        mut step: S,
        file: &Arc<GgufWeights>,
        taps: FeatureTapBuffer,
        output: E,
    ) -> Result<Self, EngError> {
        step.configure_dormant_identity(file.header())?;
        Ok(Self::over(step, taps, output))
    }

    /// Returns the tapped features per position.
    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "tapped features are inspected by the device tests"
        )
    )]
    pub(crate) fn tapped_features(&self) -> &[Arc<[f32]>] {
        self.taps.features()
    }

    /// Returns the tapped rows of the chunk in flight per window row.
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

    /// Creates a backend over a step without binding GGUF identity.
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

    /// Forces the device-side exact verifier on or off in tests without editing env vars.
    #[cfg(test)]
    #[allow(dead_code, reason = "used by CUDA exact-verify device tests")]
    pub(crate) fn set_device_exact_verify_for_tests(&mut self, enabled: bool) {
        self.device_exact_verify_override = Some(enabled);
    }

    fn clear_pending_window(&mut self) {
        self.pending_window = None;
        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
        {
            self.committed_device_taps = None;
        }
    }
}

#[cfg(all(test, feature = "native-cuda", target_os = "linux"))]
impl<S: TappedStep + super::spec_host::StepModelHost, E> TappedSpecBackend<S, E> {
    /// Returns the step owned by this backend in CUDA tests.
    pub(crate) fn test_step(&self) -> &S {
        &self.step
    }

    /// Drains the walk stages recorded on this thread, oldest first.
    pub(crate) fn take_test_stages(&self) -> Vec<super::spec_host::TestStage> {
        super::spec_host::test_stages::take()
    }

    /// Returns how many recorded ranges changed between their two reads.
    pub(crate) fn unstable_test_ranges(&self) -> usize {
        super::spec_host::test_stages::unstable()
    }

    /// Records walk stages for coming walks and disables device verify graphs.
    pub(crate) fn record_stages(&mut self) {
        super::spec_host::test_stages::arm();
        if let Some(spec) = self.step.host_verify_spec_mut() {
            spec.set_graphs_enabled(false);
        }
    }
}

#[cfg(all(feature = "native-cuda", target_os = "linux"))]
impl<S: TappedStep> TappedSpecBackend<S, crate::family::speculate::cuda_output::CudaHeadOutput> {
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
        self.clear_pending_window();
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
                #[cfg(all(feature = "native-cuda", target_os = "linux"))]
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
        self.clear_pending_window();
        if pos < self.taps.len() {
            self.taps.truncate(pos);
        }
        let row = self.output.embed_rows(&[token])?;
        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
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
        self.clear_pending_window();
        if pos < self.taps.len() {
            self.taps.truncate(pos);
        }
        let row = self.output.embed_rows(&[token])?;
        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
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
        self.clear_pending_window();
        if pos < self.taps.len() {
            self.taps.truncate(pos);
        }
        let rows = self.output.embed_rows(tokens)?;
        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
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
        self.clear_pending_window();
        if pos < self.taps.len() {
            self.taps.truncate(pos);
        }
        let rows = self.output.embed_rows(tokens)?;
        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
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
        self.clear_pending_window();
        if !self.can_verify_rows_exact(tokens.len(), pos, sampler_vocab, params) {
            return Ok(false);
        }
        if pos < self.taps.len() {
            self.taps.truncate(pos);
        }
        let rows = self.output.embed_rows(tokens)?;
        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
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
            self.clear_pending_window();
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
            #[cfg(all(feature = "native-cuda", target_os = "linux"))]
            if let Some((ctx, stream, state, d)) = self.step.dormant_parts_mut() {
                d.commit_verify_window(ctx, stream, state, base_pos, kept_rows, window_len)?;
            }
            if self.step.has_verify_checkpoints()
                || kept_rows == window_len
                || self.step.kept_bytes() == 0
            {
                self.taps.finish_chunk(kept_rows)?;
                #[cfg(all(feature = "native-cuda", target_os = "linux"))]
                {
                    self.committed_device_taps =
                        (kept_rows > 0 && kept_rows <= window_len).then_some((base_pos, kept_rows));
                }
            } else {
                self.taps.truncate(committed_rows);
            }
        } else {
            #[cfg(all(feature = "native-cuda", target_os = "linux"))]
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

    fn swa_ring(&self) -> Option<SwaRingSpec> {
        self.step.swa_ring()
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

    fn snapshot_taps(&self) -> Option<TapSnapshot> {
        Some(self.taps.snapshot())
    }

    fn restore_taps(&mut self, snapshot: &TapSnapshot) -> Result<(), EngError> {
        self.clear_pending_window();
        self.taps.restore_snapshot(snapshot)
    }

    fn reset(&mut self) -> Result<(), EngError> {
        self.clear_pending_window();
        self.taps.reset();
        self.step.reset()
    }

    fn reset_running(&mut self) -> Result<(), EngError> {
        self.clear_pending_window();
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
        self.clear_pending_window();
        self.taps.truncate(kept.rows);
        self.step.put_back(kept)
    }
}

/// Complete speculative executor type served over any [`TappedStep`] and [`TargetEmbedding`].
pub(crate) type TappedDflash2Executor<S, E> =
    SpeculativeDecode<StepWindowModel<TappedSpecBackend<S, E>>, Dflash2Drafter>;

/// Opens a [`Dflash2Drafter`], runs backend initialization, builds the [`TargetEmbedding`], and
/// returns a ready [`TappedDflash2Executor`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn open_tapped_dflash2_executor<S, E, FInit, FOut>(
    mut step: S,
    file: Option<&Arc<GgufWeights>>,
    trunk_visits: usize,
    eos: Vec<u32>,
    sampler_vocab: usize,
    context_limit: usize,
    options: &Dflash2ServeOptions,
    init_drafter: FInit,
    build_output: FOut,
) -> Result<(TappedDflash2Executor<S, E>, usize), EngError>
where
    S: TappedStep,
    E: TargetEmbedding,
    FInit: FnOnce(&mut Dflash2Drafter) -> Result<(), EngError>,
    FOut: FnOnce(&S, &Dflash2Drafter, usize) -> Result<E, EngError>,
{
    step.set_verify_graphs_enabled(options.verify_graphs);
    let mut drafter = Dflash2Drafter::open(&options.drafter_path)?;
    init_drafter(&mut drafter)?;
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
    let output = build_output(&step, &drafter, max_drafts)?;
    let backend = match file {
        Some(file) => TappedSpecBackend::new(step, file, taps, output)?,
        None => TappedSpecBackend::over(step, taps, output),
    };
    let model = StepWindowModel::over(backend);
    let mut speculator = Speculator::new(drafter, max_drafts);
    if options.adaptive {
        speculator = speculator.with_cost_model(VerifyCostModel::new(10.0, 0.35, 0.0));
    }
    let exec = SpeculativeDecode::new(model, speculator, eos, sampler_vocab, context_limit);
    Ok((exec, max_drafts))
}

#[cfg(test)]
mod tests {
    use std::env::VarError;
    use std::ffi::OsString;
    use std::path::PathBuf;

    use super::{
        Dflash2TapMode, SwaRingSpec, TappedSpecBackend, TappedStep,
        device_exact_verification_enabled_from, draft_setting, first_non_empty_env,
        first_non_empty_os, parse_dflash2_options, resolve_tap_spec,
    };
    use crate::EngError;
    use crate::family::session::Kept;
    use crate::family::speculate::taps::{FeatureTapBuffer, TargetEmbedding};
    use crate::family::step::verify::StepVerifyBackend;

    #[test]
    fn absent_unrecognized_and_non_utf8_values_stay_off() {
        for value in [
            Err(VarError::NotPresent),
            Err(VarError::NotUnicode("\u{1}".into())),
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
            first_non_empty_env(Some("5".to_owned()), Some("3".to_owned())),
            Some("5".to_owned())
        );
        assert_eq!(
            first_non_empty_env(Some("   ".to_owned()), Some("post".to_owned())),
            Some("post".to_owned())
        );
        assert_eq!(
            first_non_empty_env(None, Some("1".to_owned())),
            Some("1".to_owned())
        );
    }

    #[test]
    fn a_draft_setting_that_is_not_utf8_is_refused_by_name() {
        assert_eq!(
            draft_setting("FIFI_DFLASH2_MAX_DRAFTS", Ok("5".to_owned())).unwrap(),
            Some("5".to_owned())
        );
        assert_eq!(
            draft_setting("FIFI_DFLASH2_MAX_DRAFTS", Err(VarError::NotPresent)).unwrap(),
            None
        );
        let error = draft_setting(
            "FIFI_DFLASH2_MAX_DRAFTS",
            Err(VarError::NotUnicode("\u{1}".into())),
        )
        .unwrap_err();
        assert!(matches!(error, EngError::BadRequest(_)), "got {error:?}");
        assert!(
            format!("{error:?}").contains("FIFI_DFLASH2_MAX_DRAFTS"),
            "got {error:?}"
        );
    }

    #[test]
    fn a_verify_graph_setting_that_is_not_utf8_is_refused_by_name() {
        let error = draft_setting(
            super::VERIFY_GRAPH_ENV,
            Err(VarError::NotUnicode("\u{1}".into())),
        )
        .unwrap_err();
        assert!(matches!(error, EngError::BadRequest(_)), "got {error:?}");
        assert!(
            format!("{error:?}").contains("FIFI_VERIFY_GRAPH"),
            "got {error:?}"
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
        assert!(
            parse_dflash2_options(Some(OsString::from("/draft.gguf")), None, None, None, None,)
                .unwrap()
                .unwrap()
                .verify_graphs,
            "an unset switch enables the graphs"
        );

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

    struct StubStep(Option<SwaRingSpec>);
    struct StubEmbed;

    impl TargetEmbedding for StubEmbed {
        fn embed_rows(&self, tokens: &[u32]) -> Result<Vec<f32>, EngError> {
            Ok(vec![0.0; tokens.len()])
        }
    }

    impl TappedStep for StubStep {
        const OPERATION: &'static str = "stub";

        fn swa_ring(&self) -> Option<SwaRingSpec> {
            self.0
        }

        fn feed_tapped(
            &mut self,
            _embed_rows: &[f32],
            _pos: usize,
            _taps: &mut FeatureTapBuffer,
        ) -> Result<(), EngError> {
            Ok(())
        }

        fn decode_tapped(
            &mut self,
            _embed_row: &[f32],
            _pos: usize,
            _taps: &mut FeatureTapBuffer,
        ) -> Result<Vec<f32>, EngError> {
            Ok(vec![0.0])
        }

        fn verify_rows_tapped(
            &mut self,
            _embed_rows: &[f32],
            _pos: usize,
            _taps: &mut FeatureTapBuffer,
        ) -> Result<Vec<Vec<f32>>, EngError> {
            Ok(vec![vec![0.0]])
        }

        fn has_verify_checkpoints(&self) -> bool {
            false
        }

        fn restore_verify_checkpoint(&mut self, _kept_rows: usize) -> Result<(), EngError> {
            Ok(())
        }

        fn reset(&mut self) -> Result<(), EngError> {
            Ok(())
        }

        fn reset_running(&mut self) -> Result<(), EngError> {
            Ok(())
        }

        fn kept_bytes(&self) -> u64 {
            0
        }

        fn keep(&self, rows: usize) -> Result<Kept, EngError> {
            Ok(Kept {
                rows,
                parts: Vec::new(),
            })
        }

        fn put_back(&mut self, _kept: &Kept) -> Result<(), EngError> {
            Ok(())
        }
    }

    #[test]
    fn tapped_spec_backend_forwards_swa_ring_spec() {
        let ring = SwaRingSpec {
            window: 8,
            slack: 8,
        };
        let spec = resolve_tap_spec(&[1], 1, 2, Dflash2TapMode::Pre).expect("tap spec");
        let backend =
            TappedSpecBackend::over(StubStep(Some(ring)), FeatureTapBuffer::new(spec), StubEmbed);
        assert_eq!(backend.swa_ring(), Some(ring));
        let spec_none = resolve_tap_spec(&[0], 1, 2, Dflash2TapMode::Post).expect("tap spec");
        let backend_none =
            TappedSpecBackend::over(StubStep(None), FeatureTapBuffer::new(spec_none), StubEmbed);
        assert_eq!(backend_none.swa_ring(), None);
    }
}
