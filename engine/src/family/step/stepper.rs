//! Shared [`TokenStepper`] adapter over a resident device step.
//!
//! Tracks the consumed sequence position, the cache generation, and whether a step failed since the
//! last full clear. The cache generation bumps on a new sequence writing at position 0 or after a
//! full failure reset. For a model with a resident embedding table and a sampler not needing host
//! logits, greedy single-token steps pick on the device. Non-greedy requests with `top_k <= 20`
//! or open vocabulary draw via the host-equal device shortlist and softmax-mass certificate. Other
//! steps read logits back to the host sampler. Host-memory denials (`EngError::MemoryPlan`) during
//! `keep` or `put_back` leave device state intact and do not latch failure.

use crate::EngError;
use crate::family::executor::SerialDecode;
use crate::family::mem::resource_ledger::{
    ExpertResidencyLedgerInput, ResourceLedger, ResourceOwnerId, ResourceOwnerKind, VmmAdmission,
};
use crate::family::sampler::Sampler;
use crate::family::scoring::{CompactRow, TopLogprob};
use crate::family::session::{DecodeSession, Kept, StoreLimits, TokenStepper, sample_logits};
use crate::family::step::tail::{
    can_shortlist_sample, read_logits_range, sample_shortlist_masked_range, sample_shortlist_range,
};
use crate::kernels::cuda::{CudaContext, DeviceBuffer, DeviceRange, DeviceStream};
use std::sync::Arc;

/// Builds the shared [`SerialDecode`] executor with prompt reuse and its initial [`DecodeSession`]
/// over a [`DeviceStepper`].
pub(crate) fn serial_reuse<D: DeviceStep>(
    stepper: DeviceStepper<D>,
    eos: Vec<u32>,
    vocab: usize,
    context: usize,
    chunk: usize,
) -> (SerialDecode<DeviceStepper<D>>, DecodeSession) {
    serial_reuse_limits(
        stepper,
        eos,
        vocab,
        context,
        chunk,
        crate::family::executor::KEPT_LIMITS,
    )
}

/// Like [`serial_reuse`], additionally attaching a shared versioned GGUF [`StepDiskTier`] with
/// `prefix_reuse` and the disk plan enabled and [`DeviceStep::full_snapshot_shape`] returning
/// a shape.
#[allow(clippy::too_many_arguments)]
pub(crate) fn serial_reuse_gguf_disk<D: DeviceStep>(
    device: D,
    eos: Vec<u32>,
    vocab: usize,
    context: usize,
    chunk: usize,
    family_dir: &'static str,
    adapter: &'static str,
    kv_cache: Option<&crate::family::kv_disk::KvCacheSettings>,
    prefix_reuse: bool,
    gguf_path: &std::path::Path,
    header: &crate::weights::GgufHeader,
    text_identity: &crate::tokenizer::TokenizerIdentity,
    position_encoding: &crate::family::step::layout::PositionEncoding,
    numeric_path: String,
) -> Result<(SerialDecode<DeviceStepper<D>>, DecodeSession), EngError> {
    serial_reuse_gguf_disk_with_lattice(
        device,
        eos,
        vocab,
        context,
        chunk,
        chunk,
        family_dir,
        adapter,
        kv_cache,
        prefix_reuse,
        gguf_path,
        header,
        text_identity,
        position_encoding,
        numeric_path,
    )
}

/// Like [`serial_reuse_gguf_disk`], with an explicit in-memory reuse lattice (token granularity)
/// separate from the prefill/disk chunk rows. `1` saves and restores short prompt boundaries that
/// do not land on the prefill chunk lattice.
#[allow(clippy::too_many_arguments)]
pub(crate) fn serial_reuse_gguf_disk_with_lattice<D: DeviceStep>(
    device: D,
    eos: Vec<u32>,
    vocab: usize,
    context: usize,
    chunk: usize,
    reuse_lattice: usize,
    family_dir: &'static str,
    adapter: &'static str,
    kv_cache: Option<&crate::family::kv_disk::KvCacheSettings>,
    prefix_reuse: bool,
    gguf_path: &std::path::Path,
    header: &crate::weights::GgufHeader,
    text_identity: &crate::tokenizer::TokenizerIdentity,
    position_encoding: &crate::family::step::layout::PositionEncoding,
    numeric_path: String,
) -> Result<(SerialDecode<DeviceStepper<D>>, DecodeSession), EngError> {
    let tier = if let Some(shape) = device.full_snapshot_shape() {
        crate::family::step::state_disk::open_serial_gguf_disk_tier(
            D::OPERATION,
            family_dir,
            adapter,
            kv_cache,
            prefix_reuse,
            gguf_path,
            header,
            text_identity,
            &shape,
            context,
            position_encoding,
            chunk,
            numeric_path,
        )?
    } else {
        None
    };
    if !prefix_reuse {
        return Ok((
            SerialDecode::new(DeviceStepper::over(device)?, eos, vocab, context),
            DecodeSession::default(),
        ));
    }
    let (mut exec, session) = serial_reuse(
        DeviceStepper::over(device)?,
        eos,
        vocab,
        context,
        reuse_lattice,
    );
    if let Some(tier) = tier {
        exec = exec.with_disk_tier(tier);
    }
    Ok((exec, session))
}

/// Like [`serial_reuse`], with the kept-state store bounded by `limits`.
pub(crate) fn serial_reuse_limits<D: DeviceStep>(
    stepper: DeviceStepper<D>,
    eos: Vec<u32>,
    vocab: usize,
    context: usize,
    chunk: usize,
    limits: StoreLimits,
) -> (SerialDecode<DeviceStepper<D>>, DecodeSession) {
    let budget =
        crate::family::mem::host_store_budget(crate::family::mem::process_resident_bytes());
    let executor = SerialDecode::new(stepper, eos, vocab, context).with_reuse_limits(
        chunk,
        budget,
        crate::family::step::keep::admit,
        limits,
    );
    (executor, DecodeSession::default())
}

/// Device ranges of a single-token step for logits readback and host-equal shortlist sampling.
///
/// Using [`DeviceRange`] lets both dedicated buffers and sub-ranges of shared arenas inherit
/// [`DeviceStepper::next_token`] greedy, shortlist, and GPU-bitmask decoding.
pub(crate) struct ShortlistIo<'a> {
    pub(crate) ctx: &'a CudaContext,
    pub(crate) stream: &'a DeviceStream,
    pub(crate) logits: DeviceRange<'a>,
    pub(crate) scratch: DeviceRange<'a>,
    /// Optional packed `u32` grammar bitmask staging range (`ceil(vocab/32) * 4` bytes) for
    /// bitmask-fused on-device constrained decoding.
    pub(crate) logit_mask: Option<DeviceRange<'a>>,
    pub(crate) vocab: usize,
}

/// Scores the resident `logits` row on the device for `selected` and returns the compact report.
/// Each call does one 60-byte host readback and one stream synchronization. The vocabulary row
/// stays on the card. [`CudaContext::row_score`] skips `-inf` masks and refuses NaN, `+inf`, a
/// masked selected token, and fewer than two unmasked ids.
#[cfg(feature = "native-cuda")]
pub(crate) fn compact_row_from_device(
    ctx: &CudaContext,
    stream: &DeviceStream,
    logits: &DeviceBuffer,
    vocab: usize,
    sampler_vocab: usize,
    selected: u32,
) -> Result<CompactRow, EngError> {
    let bytes = sampler_vocab
        .checked_mul(4)
        .ok_or_else(|| EngError::BadRequest("score: vocabulary overflows bytes".into()))?;
    compact_row_from_device_range(
        ctx,
        stream,
        logits.range(0, bytes)?,
        vocab,
        sampler_vocab,
        selected,
    )
}

#[cfg(all(test, feature = "native-cuda"))]
use crate::family::scoring::check_compact_batch_tokens;
#[cfg(feature = "native-cuda")]
pub(crate) use crate::family::scoring::check_compact_vocab;

/// Validates a multi-row compact scoring batch (`inputs == selected`, `sampler_vocab` in bounds)
/// and reports whether `inputs` falls in the batched window `2..=limit`.
#[cfg(feature = "native-cuda")]
pub(crate) fn check_compact_batch(
    inputs: usize,
    selected: usize,
    vocab: usize,
    sampler_vocab: usize,
    limit: usize,
) -> Result<bool, EngError> {
    if inputs != selected {
        return Err(EngError::BadRequest(
            "score: compact batch input/selected length mismatch".into(),
        ));
    }
    if !(2..=limit).contains(&inputs) {
        return Ok(false);
    }
    check_compact_vocab(vocab, sampler_vocab)?;
    Ok(true)
}

#[cfg(feature = "native-cuda")]
pub(crate) fn compact_row_from_score(
    score: crate::kernels::cuda::resident::top_logits::RowScore,
) -> CompactRow {
    let top = score.top[..score.top_len]
        .iter()
        .map(|&(token, logprob)| TopLogprob {
            token,
            logprob: f64::from(logprob),
        })
        .collect();
    CompactRow {
        selected_logprob: f64::from(score.selected_logprob),
        entropy: f64::from(score.entropy),
        argmax: score.argmax,
        runner_up: score.runner_up,
        margin: f64::from(score.margin),
        top,
    }
}

/// Selects the index of the largest candidate scratch buffer, breaking ties in favor of the
/// earliest entry. Thus callers with small FFN scratch (e.g. Qwen3.6 `gu` = 4 MiB) reuse wider
/// idle post-walk buffers (e.g. `part` = 64 MiB). This supports batched LM-head scoring without
/// extra VRAM.
#[cfg_attr(not(feature = "native-cuda"), allow(dead_code))]
pub(crate) fn select_largest_scratch_index(sizes: &[usize]) -> Option<usize> {
    sizes
        .iter()
        .enumerate()
        .fold(
            None,
            |best: Option<(usize, usize)>, (idx, &bytes)| match best {
                Some((_, best_bytes)) if best_bytes >= bytes => best,
                _ => Some((idx, bytes)),
            },
        )
        .map(|(idx, _)| idx)
}

/// Binary-searches the exact maximum tile width in `0..=max_b` accepted by `fits`, avoiding
/// power-of-two halving cliffs. For example, a 16 MiB buffer at `vocab = 262_144` fits `b = 15 > 8`
/// rather than dropping to `b = 8`.
#[cfg_attr(not(feature = "native-cuda"), allow(dead_code))]
pub(crate) fn fit_max_tile_rows(max_b: usize, fits: impl Fn(usize) -> bool) -> usize {
    if max_b == 0 {
        return 0;
    }
    if fits(max_b) {
        return max_b;
    }
    let (mut lo, mut hi) = (0usize, max_b);
    while lo + 1 < hi {
        let mid = lo + (hi - lo) / 2;
        if fits(mid) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    lo
}

/// Inputs to [`plan_vocab_tiled_score_batch`].
#[cfg_attr(not(feature = "native-cuda"), allow(dead_code))]
#[derive(Clone, Copy, Debug)]
pub(crate) struct VocabTiledScoreInputs {
    pub(crate) m: usize,
    pub(crate) max_b: usize,
    pub(crate) b_untiled: usize,
    pub(crate) sampler_vocab: usize,
    pub(crate) row_bytes: usize,
    pub(crate) compact_span: usize,
    pub(crate) fixup_span: usize,
    pub(crate) avail: usize,
}

/// Chosen batch width and vocabulary tile width for scratch-bounded Tensor Core scoring.
#[cfg_attr(not(feature = "native-cuda"), allow(dead_code))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct VocabTiledScorePlan {
    pub(crate) batch_rows: usize,
    pub(crate) vocab_tile: usize,
}

/// Plans a vocab-tiled `(batch_rows, vocab_tile)` schedule with zero extra VRAM. It upgrades a
/// scratch-constrained batched LM-head projection from narrow untiled execution
/// (`b_untiled < min(m, 32)`, e.g. `b_untiled <= 8` matvec). The upgraded schedule runs wide Tensor
/// Core batches (`batch_rows > max(b_untiled, 8)`).
#[cfg_attr(not(feature = "native-cuda"), allow(dead_code))]
pub(crate) fn plan_vocab_tiled_score_batch(
    inp: VocabTiledScoreInputs,
    q8_cap_for: impl Fn(usize) -> Option<usize>,
) -> Option<VocabTiledScorePlan> {
    const ALIGN: usize = 256;
    const ACCUM_BYTES: usize = 80;
    const MATVEC_ROWS: usize = 8;
    const VOCAB_TILE_ALIGN: usize = 256;
    const MIN_VOCAB_TILE: usize = 4096;
    const TIGHT_MIN_VOCAB_TILE: usize = 2048;

    let align_up = |n: usize| n.checked_next_multiple_of(ALIGN);
    let min_b = inp.b_untiled.max(MATVEC_ROWS).saturating_add(1);
    if inp.m <= MATVEC_ROWS || inp.max_b < min_b || inp.sampler_vocab < 2 {
        return None;
    }
    let min_tile = if inp.b_untiled <= MATVEC_ROWS {
        TIGHT_MIN_VOCAB_TILE.min(inp.sampler_vocab)
    } else {
        MIN_VOCAB_TILE.min(inp.sampler_vocab)
    };
    let try_cand = |cand: usize, tile_floor: usize| -> Option<VocabTiledScorePlan> {
        let accum_span = align_up(cand.checked_mul(ACCUM_BYTES)?)?;
        let norm_span = align_up(cand.checked_mul(inp.row_bytes)?)?;
        let q8_span = align_up(q8_cap_for(cand)?)?;
        let overhead = inp
            .compact_span
            .checked_add(inp.fixup_span)?
            .checked_add(accum_span)?
            .checked_add(norm_span)?
            .checked_add(q8_span)?;
        if overhead >= inp.avail {
            return None;
        }
        let rem = inp.avail - overhead;
        let per_col = cand.checked_mul(4)?;
        let raw_cols = rem / per_col;
        let vocab_tile = if raw_cols >= inp.sampler_vocab {
            inp.sampler_vocab
        } else {
            (raw_cols / VOCAB_TILE_ALIGN) * VOCAB_TILE_ALIGN
        };
        (vocab_tile >= tile_floor && vocab_tile > 0).then_some(VocabTiledScorePlan {
            batch_rows: cand,
            vocab_tile,
        })
    };
    // Prefer the widest Tensor Core batch that sustains >= MIN_VOCAB_TILE (4096) columns per
    // launch (high SM wave occupancy and maximum weight reuse across rows); if the untiled path
    // was trapped on matvec (<= 8 rows), allow down to TIGHT_MIN_VOCAB_TILE (2048).
    let preferred_floor = MIN_VOCAB_TILE.min(inp.sampler_vocab);
    for cand in (min_b..=inp.max_b).rev() {
        if let Some(plan) = try_cand(cand, preferred_floor) {
            return Some(plan);
        }
    }
    if min_tile < preferred_floor {
        for cand in (min_b..=inp.max_b).rev() {
            if let Some(plan) = try_cand(cand, min_tile) {
                return Some(plan);
            }
        }
    }
    None
}

pub(crate) use crate::family::scoring::{check_compact_batch_bounds, score_compact_chunks};

/// Environment switch selecting the batched LM-head projection precision for `POST /v1/score`.
pub(crate) const SCORE_HEAD_PRECISION_ENV: &str = "FIFI_SCORE_HEAD_PRECISION";

/// Resolved batched LM-head projection mode for `score_native_head_rows_batched`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ScoreHeadPrecision {
    /// Ampere INT8 Tensor Core `gemm_q_dense_native` (32-element FP32-scale `Q8_1`) on
    /// `gemm_q`-served encodings, FP16-activation `gemm_dq` on remaining GGUF encodings
    /// (`Q2_K`), and `matvec_native_invariant` on small/scratch-tight tiles.
    GemmQ,
    /// FP16-activation dequantizing Tensor Core `gemm_dq` (no `Q8_1` activation quantization) on
    /// all supported GGUF encodings for `rows > MATVEC_ROWS`, with `matvec_native_invariant`
    /// fallback on small or unsupported tiles.
    GemmDq,
    /// Rollback path: column-invariant `matvec_native_invariant` for every tile.
    Matvec,
}

impl ScoreHeadPrecision {
    pub(crate) const fn label(self) -> &'static str {
        match self {
            Self::GemmQ => "gemm_q",
            Self::GemmDq => "gemm_dq",
            Self::Matvec => "matvec",
        }
    }
}

/// Authoritative resolution of [`SCORE_HEAD_PRECISION_ENV`] consumed identically by
/// `GET /v1/system` (`numerical_policy`) and [`score_native_head_rows_batched`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ResolvedScoreHeadPolicy {
    pub(crate) mode: ScoreHeadPrecision,
    pub(crate) origin: crate::capability::effective::Origin,
}

/// Resolves [`SCORE_HEAD_PRECISION_ENV`] against device compute capability `cc`.
///
/// - Unset: selects [`ScoreHeadPrecision::GemmQ`] automatically on independently qualified
///   `sm_86` hardware and [`ScoreHeadPrecision::Matvec`] on other architectures until qualified.
/// - Explicit `gemm_q` / `q8` / `1`: requires `sm_80+` (explicitly refused on `< sm_80`).
/// - Explicit `gemm_dq` / `fp16` / `dq`: selects FP16-activation `gemm_dq`.
/// - Explicit `matvec` / `0` / `off`: rolls back to `matvec_native_invariant` everywhere.
/// - Any other value is malformed and explicitly refused (`BadRequest`).
pub(crate) fn resolve_score_head_policy(
    env: Option<&str>,
    cc: Option<(u32, u32)>,
) -> Result<ResolvedScoreHeadPolicy, EngError> {
    use crate::capability::effective::Origin;
    match env {
        None => {
            let mode = if cc == Some((8, 6)) {
                ScoreHeadPrecision::GemmQ
            } else {
                ScoreHeadPrecision::Matvec
            };
            Ok(ResolvedScoreHeadPolicy {
                mode,
                origin: Origin::Default,
            })
        }
        Some(raw) => {
            let norm = raw.trim().to_ascii_lowercase();
            let mode = match norm.as_str() {
                "gemm_q" | "q8" | "1" => {
                    if let Some(cap) = cc
                        && cap < (8, 0)
                    {
                        return Err(EngError::BadRequest(format!(
                            "{SCORE_HEAD_PRECISION_ENV}={raw} requires Ampere sm_80+, got sm_{}{}",
                            cap.0, cap.1
                        )));
                    }
                    ScoreHeadPrecision::GemmQ
                }
                "gemm_dq" | "fp16" | "dq" => ScoreHeadPrecision::GemmDq,
                "matvec" | "0" | "off" => ScoreHeadPrecision::Matvec,
                _ => {
                    return Err(EngError::BadRequest(format!(
                        "{SCORE_HEAD_PRECISION_ENV}: invalid value {raw:?}; expected one of \
                         gemm_q, q8, 1, gemm_dq, fp16, dq, matvec, 0, off"
                    )));
                }
            };
            Ok(ResolvedScoreHeadPolicy {
                mode,
                origin: Origin::Environment,
            })
        }
    }
}

/// Reads [`SCORE_HEAD_PRECISION_ENV`] through the shared reader. The value is a parameter, so a
/// value that is not Unicode has a test.
fn read_score_head_env(
    value: Result<String, std::env::VarError>,
) -> Result<Option<String>, EngError> {
    crate::env_switch::read_env_opt(SCORE_HEAD_PRECISION_ENV, value).map_err(EngError::BadRequest)
}

/// Returns the `GET /v1/system` [`EffectiveSetting`] row (`score_head_precision`) for the shared
/// numerical-policy contract, refusing malformed values of [`SCORE_HEAD_PRECISION_ENV`].
#[cfg_attr(not(feature = "native-cuda"), allow(dead_code))]
pub(crate) fn effective_score_head_setting(
    has_cuda_backend: bool,
) -> Result<crate::capability::effective::EffectiveSetting, EngError> {
    use crate::capability::effective::{EffectiveSetting, Origin};
    let env = read_score_head_env(std::env::var(SCORE_HEAD_PRECISION_ENV))?;
    if !has_cuda_backend {
        if let Some(raw) = env.as_deref() {
            let _ = resolve_score_head_policy(Some(raw), None)?;
        }
        return Ok(EffectiveSetting {
            key: "score_head_precision",
            value: ScoreHeadPrecision::Matvec.label().to_owned(),
            origin: Origin::IgnoredOnThisBackend,
        });
    }
    #[cfg(feature = "native-cuda")]
    let cc = crate::kernels::cuda::first_device_compute_capability();
    #[cfg(not(feature = "native-cuda"))]
    let cc: Option<(u32, u32)> = None;
    let resolved = resolve_score_head_policy(env.as_deref(), cc)?;
    Ok(EffectiveSetting {
        key: "score_head_precision",
        value: resolved.mode.label().to_owned(),
        origin: resolved.origin,
    })
}

#[cfg(feature = "native-cuda")]
pub(crate) struct BatchedNativeHead<
    'a,
    W: crate::kernels::cuda::NativeBlocks + ?Sized = crate::kernels::cuda::NativeWeight,
> {
    pub(crate) ctx: &'a CudaContext,
    pub(crate) stream: &'a DeviceStream,
    pub(crate) hidden: DeviceRange<'a>,
    pub(crate) d: usize,
    pub(crate) eps: f32,
    pub(crate) output_norm: DeviceRange<'a>,
    pub(crate) head: &'a W,
    pub(crate) scratch: DeviceRange<'a>,
    /// Optional caller-owned stream-K fixup buffer (e.g. `LoopStep`'s idle `core.fixup`).
    /// For `None`, `score_native_head_rows_batched` slices fixup space out of `scratch`, provided
    /// it fits without starving batched tile width.
    pub(crate) fixup: Option<DeviceRange<'a>>,
    /// Optional final logit softcap (`tanh(x / cap) * cap`) applied in place before reduction.
    pub(crate) softcap: Option<f32>,
    pub(crate) selected: &'a [u32],
    pub(crate) sampler_vocab: usize,
}

#[cfg(feature = "native-cuda")]
pub(crate) struct BatchedDenseHead<'a> {
    pub(crate) ctx: &'a CudaContext,
    pub(crate) stream: &'a DeviceStream,
    pub(crate) hidden: DeviceRange<'a>,
    pub(crate) d: usize,
    pub(crate) eps: f32,
    pub(crate) output_norm: DeviceRange<'a>,
    pub(crate) head_codes: DeviceRange<'a>,
    pub(crate) head_dtype: crate::kernels::cuda::resident::dense_gemv::DenseDtype,
    pub(crate) vocab: usize,
    pub(crate) softcap: Option<f32>,
    pub(crate) selected: &'a [u32],
    pub(crate) sampler_vocab: usize,
}

#[cfg(feature = "native-cuda")]
pub(crate) fn disjoint_arena_scratch<'a>(
    arena: &'a crate::kernels::cuda::DeviceArena,
    keep: DeviceRange<'a>,
) -> Result<Option<DeviceRange<'a>>, EngError> {
    const ALIGN: usize = 256;
    let keep_start = keep.offset();
    let keep_end = keep
        .offset()
        .checked_add(keep.bytes())
        .and_then(|end| end.checked_next_multiple_of(ALIGN))
        .unwrap_or(arena.bytes());
    let prefix_len = keep_start & !(ALIGN - 1);
    let suffix_len = arena.bytes().saturating_sub(keep_end);
    if prefix_len >= suffix_len {
        if prefix_len == 0 {
            Ok(None)
        } else {
            Ok(Some(arena.view(0, prefix_len)?))
        }
    } else if suffix_len == 0 {
        Ok(None)
    } else {
        Ok(Some(arena.view(keep_end, suffix_len)?))
    }
}

#[cfg(feature = "native-cuda")]
pub(crate) fn score_arena_native_head_rows(
    (ctx, stream, arena): (
        &CudaContext,
        &DeviceStream,
        &crate::kernels::cuda::DeviceArena,
    ),
    hidden: DeviceRange<'_>,
    (d, eps): (usize, f32),
    (output_norm, head): (&DeviceBuffer, &crate::kernels::cuda::NativeWeight),
    (selected, sampler_vocab): (&[u32], usize),
) -> Result<Option<Vec<CompactRow>>, EngError> {
    let Some(scratch) = disjoint_arena_scratch(arena, hidden)? else {
        return Ok(None);
    };
    let stride = d
        .checked_mul(4)
        .ok_or_else(|| EngError::BadRequest("score: hidden stride overflows".into()))?;
    score_native_head_rows_batched(BatchedNativeHead {
        ctx,
        stream,
        hidden: hidden.slice(0, selected.len() * stride)?,
        d,
        eps,
        output_norm: output_norm.range(0, stride)?,
        head,
        scratch,
        fixup: None,
        softcap: None,
        selected,
        sampler_vocab,
    })
}

#[cfg(feature = "native-cuda")]
pub(crate) fn apply_softcap_batched(
    ctx: &CudaContext,
    stream: &DeviceStream,
    logits: DeviceRange<'_>,
    total_elems: usize,
    cap: f32,
) -> Result<(), EngError> {
    const MAX_SOFTCAP_ELEMS: usize = 4_194_304;
    let mut off = 0usize;
    while off < total_elems {
        let take = (total_elems - off).min(MAX_SOFTCAP_ELEMS);
        ctx.softcap_in_place(stream, logits.slice(off * 4, take * 4)?, take, cap)?;
        off += take;
    }
    Ok(())
}

/// Scores `m` contiguous hidden rows through a native block-quantized LM head entirely inside
/// caller-owned `scratch` (zero per-chunk `cudaMalloc`). It uses multi-row RMSNorm
/// (`add_rmsnorm_maybe_q8`) and a capability- and policy-selected batched projection
/// (`gemm_q_dense_native`, `gemm_dq`, or column-invariant `matvec_native_invariant`). It also
/// applies optional chunked `softcap_in_place` and parallel multi-CTA `row_score_batch_launch`. A
/// `scratch` buffer too small for one batched tile makes this return `Ok(None)` without touching
/// device state.
#[cfg(feature = "native-cuda")]
pub(crate) fn score_native_head_rows_batched<W: crate::kernels::cuda::NativeBlocks + ?Sized>(
    args: BatchedNativeHead<'_, W>,
) -> Result<Option<Vec<CompactRow>>, EngError> {
    let env = read_score_head_env(std::env::var(SCORE_HEAD_PRECISION_ENV))?;
    let cc = args
        .ctx
        .device_attributes_cached()
        .ok()
        .map(|a| a.compute_capability);
    let resolved = resolve_score_head_policy(env.as_deref(), cc)?;
    score_native_head_rows_batched_mode(args, resolved.mode)
}

#[cfg(feature = "native-cuda")]
const SCORE_HEAD_ALIGN: usize = 256;

#[cfg(feature = "native-cuda")]
fn align_score_head(n: usize) -> Option<usize> {
    n.checked_next_multiple_of(SCORE_HEAD_ALIGN)
}

#[cfg(feature = "native-cuda")]
#[derive(Clone, Copy)]
struct NativeHeadPrecision {
    use_gemm_q: bool,
    use_gemm_dq: bool,
}

#[cfg(feature = "native-cuda")]
#[derive(Clone, Copy)]
struct ScoreHeadLayout {
    m: usize,
    vocab: usize,
    row_bytes: usize,
    logits_row_bytes: usize,
    compact_span: usize,
}

#[cfg(feature = "native-cuda")]
#[derive(Clone, Copy)]
struct VocabTiledHeadSetup {
    plan: VocabTiledScorePlan,
    fixup_span: usize,
    w_row_bytes: usize,
}

#[cfg(feature = "native-cuda")]
fn resolve_native_head_precision<W: crate::kernels::cuda::NativeBlocks + ?Sized>(
    ctx: &CudaContext,
    head: &W,
    mode: ScoreHeadPrecision,
) -> NativeHeadPrecision {
    use crate::kernels::cuda::prefill::gemm_q::{self, GemmQType};
    let gemm_q_serves = ctx.is_ampere().unwrap_or(false)
        && GemmQType::of_prefill(head.quant()).is_some_and(|ty| {
            ty.prefill_k_valid(ctx, head.k())
                && ty
                    .weight_bytes(head.n_rows(), head.k())
                    .is_some_and(|need| {
                        head.offset()
                            .checked_add(need)
                            .is_some_and(|end| head.buffer().bytes() >= end)
                    })
        });
    let gemm_dq_serves = gemm_q::dense_serves(ctx, head);
    let (use_gemm_q, use_gemm_dq) = match mode {
        ScoreHeadPrecision::GemmQ => (gemm_q_serves, !gemm_q_serves && gemm_dq_serves),
        ScoreHeadPrecision::GemmDq => (false, gemm_dq_serves),
        ScoreHeadPrecision::Matvec => (false, false),
    };
    NativeHeadPrecision {
        use_gemm_q,
        use_gemm_dq,
    }
}

#[cfg(feature = "native-cuda")]
fn q8_act_cap_bytes(d: usize, rows: usize, use_gemm_q: bool) -> Option<usize> {
    use crate::kernels::cuda::prefill::gemm_q::gemm_q_act_bytes;
    use crate::kernels::cuda::resident::quantize_q8_1::q8_1_bytes;
    let base = q8_1_bytes(d, rows)?;
    if use_gemm_q {
        let mmq = gemm_q_act_bytes(d, rows).ok()?;
        Some(base.max(mmq))
    } else {
        Some(base)
    }
}

#[cfg(feature = "native-cuda")]
fn resolve_fixup_range<'a>(
    use_gemm_q: bool,
    ext_fixup: Option<DeviceRange<'a>>,
    scratch: DeviceRange<'a>,
    fixup_off: usize,
    internal_fixup_span: usize,
) -> Result<Option<DeviceRange<'a>>, EngError> {
    if !use_gemm_q {
        Ok(None)
    } else if let Some(ext) = ext_fixup {
        Ok(Some(ext))
    } else if internal_fixup_span > 0 {
        Ok(Some(scratch.slice(fixup_off, internal_fixup_span)?))
    } else {
        Ok(None)
    }
}

#[cfg(feature = "native-cuda")]
fn readback_compact_rows(
    ctx: &CudaContext,
    stream: &DeviceStream,
    compact_out: DeviceRange<'_>,
    m: usize,
    sampler_vocab: usize,
) -> Result<Vec<CompactRow>, EngError> {
    Ok(ctx
        .row_score_batch_readback_range(stream, compact_out, m, sampler_vocab)?
        .into_iter()
        .map(compact_row_from_score)
        .collect())
}

#[cfg(feature = "native-cuda")]
fn run_vocab_tiled_native_head_batch<W: crate::kernels::cuda::NativeBlocks + ?Sized>(
    args: &BatchedNativeHead<'_, W>,
    use_gemm_q: bool,
    layout: ScoreHeadLayout,
    tiled: VocabTiledHeadSetup,
) -> Result<Vec<CompactRow>, EngError> {
    use crate::kernels::cuda::prefill::gemm_dq::GemmDqTypedCall;
    use crate::kernels::cuda::prefill::gemm_q::{
        GemmQDenseNativeCall, GemmQQuantizeCall, gemm_q_act_bytes,
    };
    use crate::kernels::cuda::resident::{
        add_rmsnorm_q8::AddNormQ8Call, quantize_q8_1::q8_1_bytes,
    };
    let compact_out = args.scratch.slice(0, layout.m * 60)?;
    let fixup_off = layout.compact_span;
    let fixup_range = resolve_fixup_range(
        use_gemm_q,
        args.fixup,
        args.scratch,
        fixup_off,
        tiled.fixup_span,
    )?;
    let accum_off = fixup_off + tiled.fixup_span;
    let accum_span = align_score_head(tiled.plan.batch_rows * CudaContext::ROW_SCORE_ACCUM_BYTES)
        .expect("checked accum span");
    let norm_off = accum_off + accum_span;
    let norm_span =
        align_score_head(tiled.plan.batch_rows * layout.row_bytes).expect("checked norm span");
    let q8_off = norm_off + norm_span;
    let q8_span = align_score_head(
        q8_act_cap_bytes(args.d, tiled.plan.batch_rows, use_gemm_q).expect("checked q8"),
    )
    .expect("checked");
    let logits_off = q8_off + q8_span;
    let will_gemm_q = use_gemm_q && fixup_range.is_some();

    for off in (0..layout.m).step_by(tiled.plan.batch_rows) {
        let take = tiled.plan.batch_rows.min(layout.m - off);
        let h_slice = args
            .hidden
            .slice(off * layout.row_bytes, take * layout.row_bytes)?;
        let norm_slice = args.scratch.slice(norm_off, take * layout.row_bytes)?;
        let q8_bytes = q8_1_bytes(args.d, take)
            .ok_or_else(|| EngError::BadRequest("score: q8 batch overflows bytes".into()))?;
        let q8_slice = args.scratch.slice(q8_off, q8_bytes)?;
        let accum_slice = args
            .scratch
            .slice(accum_off, take * CudaContext::ROW_SCORE_ACCUM_BYTES)?;
        let compact_slice = compact_out.slice(off * 60, take * 60)?;
        args.ctx.add_rmsnorm_maybe_q8(
            args.stream,
            AddNormQ8Call {
                n: args.d,
                eps: args.eps,
                h: h_slice,
                delta: None,
                weight: args.output_norm,
                norm_out: norm_slice,
                q8: q8_slice,
                rows: take,
            },
            true,
        )?;
        let mmq_q8 = if will_gemm_q {
            let mmq = args
                .scratch
                .slice(q8_off, gemm_q_act_bytes(args.d, take)?)?;
            args.ctx.gemm_q_quantize(
                args.stream,
                GemmQQuantizeCall {
                    k: args.d,
                    row_stride: args.d,
                    m: take,
                    x: norm_slice,
                    y: mmq,
                },
            )?;
            Some(mmq)
        } else {
            None
        };
        let mut v0 = 0usize;
        while v0 < args.sampler_vocab {
            let v_take = tiled.plan.vocab_tile.min(args.sampler_vocab - v0);
            let tile_logits = args.scratch.slice(logits_off, take * v_take * 4)?;
            if let (Some(mmq), Some(fixup)) = (mmq_q8, fixup_range) {
                args.ctx.gemm_q_dense_native(
                    args.stream,
                    GemmQDenseNativeCall {
                        weight: args.head,
                        w_seg: Some((v0, v_take)),
                        m: take,
                        q8_1: mmq,
                        dst: tile_logits,
                        ld: v_take,
                        col_off: 0,
                        fixup,
                    },
                )?;
            } else {
                let w_off = args
                    .head
                    .offset()
                    .checked_add(v0.checked_mul(tiled.w_row_bytes).ok_or_else(|| {
                        EngError::BadRequest("score: vocab tile weight offset overflows".into())
                    })?)
                    .ok_or_else(|| {
                        EngError::BadRequest("score: vocab tile weight offset overflows".into())
                    })?;
                args.ctx.gemm_dq(
                    args.stream,
                    args.head.quant(),
                    GemmDqTypedCall {
                        w: args
                            .head
                            .buffer()
                            .range(w_off, v_take * tiled.w_row_bytes)?,
                        x: norm_slice,
                        y: tile_logits,
                        k: args.d,
                        rows: v_take,
                        ncols: take,
                        x_col_stride: args.d,
                        y_col_stride: v_take,
                        x_f32: true,
                    },
                )?;
            }
            if let Some(cap) = args.softcap {
                apply_softcap_batched(args.ctx, args.stream, tile_logits, take * v_take, cap)?;
            }
            args.ctx.row_score_batch_tile_launch(
                args.stream,
                tile_logits,
                v_take,
                v_take,
                v0,
                args.sampler_vocab,
                v0 == 0,
                v0 + v_take == args.sampler_vocab,
                &args.selected[off..off + take],
                accum_slice,
                compact_slice,
            )?;
            v0 += v_take;
        }
    }
    readback_compact_rows(
        args.ctx,
        args.stream,
        compact_out,
        layout.m,
        args.sampler_vocab,
    )
}

#[cfg(feature = "native-cuda")]
fn run_untiled_native_head_batch<W: crate::kernels::cuda::NativeBlocks + ?Sized>(
    args: &BatchedNativeHead<'_, W>,
    precision: NativeHeadPrecision,
    layout: ScoreHeadLayout,
    b: usize,
    internal_fixup_span: usize,
) -> Result<Vec<CompactRow>, EngError> {
    use crate::family::step::rows::MATVEC_ROWS;
    use crate::kernels::cuda::prefill::gemm_dq::GemmDqTypedCall;
    use crate::kernels::cuda::prefill::gemm_q::{
        GemmQDenseNativeCall, GemmQQuantizeCall, gemm_q_act_bytes,
    };
    use crate::kernels::cuda::resident::{
        add_rmsnorm_q8::AddNormQ8Call, quantize_q8_1::q8_1_bytes,
    };
    let compact_out = args.scratch.slice(0, layout.m * 60)?;
    let fixup_off = layout.compact_span;
    let fixup_range = resolve_fixup_range(
        precision.use_gemm_q,
        args.fixup,
        args.scratch,
        fixup_off,
        internal_fixup_span,
    )?;
    let norm_off = fixup_off + internal_fixup_span;
    let norm_span = align_score_head(b * layout.row_bytes).expect("checked");
    let q8_off = norm_off + norm_span;
    let q8_span =
        align_score_head(q8_act_cap_bytes(args.d, b, precision.use_gemm_q).expect("checked"))
            .expect("checked");
    let logits_off = q8_off + q8_span;

    for off in (0..layout.m).step_by(b) {
        let take = b.min(layout.m - off);
        let h_slice = args
            .hidden
            .slice(off * layout.row_bytes, take * layout.row_bytes)?;
        let norm_slice = args.scratch.slice(norm_off, take * layout.row_bytes)?;
        let q8_bytes = q8_1_bytes(args.d, take)
            .ok_or_else(|| EngError::BadRequest("score: q8 batch overflows bytes".into()))?;
        let q8_slice = args.scratch.slice(q8_off, q8_bytes)?;
        let logits_slice = args
            .scratch
            .slice(logits_off, take * layout.logits_row_bytes)?;
        let will_gemm_q = take > MATVEC_ROWS && fixup_range.is_some();
        let will_gemm_dq = !will_gemm_q && take > MATVEC_ROWS && precision.use_gemm_dq;
        args.ctx.add_rmsnorm_maybe_q8(
            args.stream,
            AddNormQ8Call {
                n: args.d,
                eps: args.eps,
                h: h_slice,
                delta: None,
                weight: args.output_norm,
                norm_out: norm_slice,
                q8: q8_slice,
                rows: take,
            },
            will_gemm_q || will_gemm_dq,
        )?;
        if will_gemm_q && let Some(fixup) = fixup_range {
            let mmq_q8 = args
                .scratch
                .slice(q8_off, gemm_q_act_bytes(args.d, take)?)?;
            args.ctx.gemm_q_quantize(
                args.stream,
                GemmQQuantizeCall {
                    k: args.d,
                    row_stride: args.d,
                    m: take,
                    x: norm_slice,
                    y: mmq_q8,
                },
            )?;
            args.ctx.gemm_q_dense_native(
                args.stream,
                GemmQDenseNativeCall {
                    weight: args.head,
                    w_seg: None,
                    m: take,
                    q8_1: mmq_q8,
                    dst: logits_slice,
                    ld: layout.vocab,
                    col_off: 0,
                    fixup,
                },
            )?;
        } else if will_gemm_dq {
            let w_row_bytes = args.head.quant().weight_bytes(1, args.d).ok_or_else(|| {
                EngError::BadRequest("score: batched head weight size overflows".into())
            })?;
            args.ctx.gemm_dq(
                args.stream,
                args.head.quant(),
                GemmDqTypedCall {
                    w: args
                        .head
                        .buffer()
                        .range(args.head.offset(), layout.vocab * w_row_bytes)?,
                    x: norm_slice,
                    y: logits_slice,
                    k: args.d,
                    rows: layout.vocab,
                    ncols: take,
                    x_col_stride: args.d,
                    y_col_stride: layout.vocab,
                    x_f32: true,
                },
            )?;
        } else {
            args.head
                .matvec_invariant(args.ctx, args.stream, q8_slice, logits_slice, take)?;
        }
        if let Some(cap) = args.softcap {
            apply_softcap_batched(
                args.ctx,
                args.stream,
                logits_slice,
                take * layout.vocab,
                cap,
            )?;
        }
        args.ctx.row_score_batch_launch(
            args.stream,
            logits_slice,
            layout.vocab,
            args.sampler_vocab,
            &args.selected[off..off + take],
            compact_out.slice(off * 60, take * 60)?,
        )?;
    }
    readback_compact_rows(
        args.ctx,
        args.stream,
        compact_out,
        layout.m,
        args.sampler_vocab,
    )
}

#[cfg(feature = "native-cuda")]
pub(crate) fn score_native_head_rows_batched_mode<
    W: crate::kernels::cuda::NativeBlocks + ?Sized,
>(
    args: BatchedNativeHead<'_, W>,
    mode: ScoreHeadPrecision,
) -> Result<Option<Vec<CompactRow>>, EngError> {
    use crate::family::step::rows::MATVEC_ROWS;
    let m = args.selected.len();
    if m == 0 {
        return Ok(Some(Vec::new()));
    }
    let vocab = args.head.n_rows();
    check_compact_vocab(vocab, args.sampler_vocab)?;
    let row_bytes = args
        .d
        .checked_mul(4)
        .ok_or_else(|| EngError::BadRequest("score: hidden row overflows bytes".into()))?;
    let logits_row_bytes = vocab
        .checked_mul(4)
        .ok_or_else(|| EngError::BadRequest("score: vocabulary overflows bytes".into()))?;
    let Some(compact_span) = m.checked_mul(60).and_then(align_score_head) else {
        return Ok(None);
    };
    let avail = args.scratch.bytes();
    if compact_span >= avail {
        return Ok(None);
    }
    let precision = resolve_native_head_precision(args.ctx, args.head, mode);
    let q8_cap_for = |rows: usize| q8_act_cap_bytes(args.d, rows, precision.use_gemm_q);
    let max_b = m.min(CudaContext::ROW_SCORE_BATCH_MAX);
    let fit_batch = |extra_bytes: usize| -> usize {
        let fits = |cand: usize| -> bool {
            let fit = (|| -> Option<usize> {
                let norm_span = align_score_head(cand.checked_mul(row_bytes)?)?;
                let q8_span = align_score_head(q8_cap_for(cand)?)?;
                let logits_span = cand.checked_mul(logits_row_bytes)?;
                compact_span
                    .checked_add(extra_bytes)?
                    .checked_add(norm_span)?
                    .checked_add(q8_span)?
                    .checked_add(logits_span)
            })();
            fit.is_some_and(|need| need <= avail)
        };
        fit_max_tile_rows(max_b, fits)
    };
    let b_plain = fit_batch(0);
    let (b, internal_fixup_span) =
        if precision.use_gemm_q && args.fixup.is_none() && b_plain > MATVEC_ROWS {
            if let Some(need) = args
                .ctx
                .gemm_q_fixup_bytes()
                .ok()
                .and_then(align_score_head)
            {
                let b_with = fit_batch(need);
                if b_with > MATVEC_ROWS && (b_with == b_plain || b_with >= 32) {
                    (b_with, need)
                } else {
                    (b_plain, 0)
                }
            } else {
                (b_plain, 0)
            }
        } else {
            (b_plain, 0)
        };

    // When tight scratch traps untiled execution below Tensor Core width (`b < min(m, 32)`),
    // tile across vocabulary columns using exact FP64 online log-sum-exp/top-5 accumulation so
    // scratch-constrained callers (e.g. Bolt's 2.6 MiB `ple_all` at 262K vocab) still execute
    // wide `GemmQ` / `GemmDq` batches with zero extra VRAM.
    let fixup_for_tiled = if precision.use_gemm_q && args.fixup.is_none() {
        args.ctx
            .gemm_q_fixup_bytes()
            .ok()
            .and_then(align_score_head)
    } else {
        Some(0)
    };
    let tiled_plan =
        if (precision.use_gemm_q || precision.use_gemm_dq) && m > MATVEC_ROWS && b < m.min(32) {
            fixup_for_tiled.and_then(|fixup_need| {
                let w_row_bytes = args.head.quant().weight_bytes(1, args.d)?;
                if !(args.head.offset().is_multiple_of(16) && w_row_bytes > 0) {
                    return None;
                }
                plan_vocab_tiled_score_batch(
                    VocabTiledScoreInputs {
                        m,
                        max_b,
                        b_untiled: b,
                        sampler_vocab: args.sampler_vocab,
                        row_bytes,
                        compact_span,
                        fixup_span: fixup_need,
                        avail,
                    },
                    q8_cap_for,
                )
                .map(|plan| VocabTiledHeadSetup {
                    plan,
                    fixup_span: fixup_need,
                    w_row_bytes,
                })
            })
        } else {
            None
        };

    let layout = ScoreHeadLayout {
        m,
        vocab,
        row_bytes,
        logits_row_bytes,
        compact_span,
    };
    if let Some(tiled) = tiled_plan {
        return Ok(Some(run_vocab_tiled_native_head_batch(
            &args,
            precision.use_gemm_q,
            layout,
            tiled,
        )?));
    }
    if b == 0 {
        return Ok(None);
    }
    Ok(Some(run_untiled_native_head_batch(
        &args,
        precision,
        layout,
        b,
        internal_fixup_span,
    )?))
}

/// Pre-admitted transient scratch for scoring `m` contiguous hidden rows through a resident
/// [`DenseDtype`] LM head. Admitted before a trunk walk mutates sequence state and dropped on
/// completion so persistent VRAM never grows.
#[cfg(feature = "native-cuda")]
pub(crate) struct DenseHeadScratch {
    buf: crate::kernels::cuda::DeviceBuffer,
    tile_rows: usize,
    compact_span: usize,
    native_quant: Option<crate::kernels::cuda::resident::matvec_q::QuantType>,
}

#[cfg(feature = "native-cuda")]
impl DenseHeadScratch {
    const ALIGN: usize = 256;
    const MAX_TRANSIENT_TILE: usize = 64;

    pub(crate) fn admit(
        ctx: &CudaContext,
        headroom_bytes: u64,
        m: usize,
        d: usize,
        vocab: usize,
        head_dtype: crate::kernels::cuda::resident::dense_gemv::DenseDtype,
    ) -> Result<Option<Self>, EngError> {
        use crate::family::step::rows::MATVEC_ROWS;
        use crate::kernels::cuda::prefill::gemm_q::gemm_q_act_bytes;
        use crate::kernels::cuda::resident::{
            dense_gemv::{DenseDtype, DenseGemvShape},
            matvec_q::QuantType,
            quantize_q8_1::q8_1_bytes,
        };
        if !d.is_multiple_of(32) || !(32..=32_768).contains(&d) {
            return Ok(None);
        }
        let align_up = |n: usize| n.checked_next_multiple_of(Self::ALIGN);
        let row_bytes = d
            .checked_mul(4)
            .ok_or_else(|| EngError::BadRequest("score: hidden row overflows bytes".into()))?;
        let logits_row_bytes = vocab
            .checked_mul(4)
            .ok_or_else(|| EngError::BadRequest("score: vocabulary overflows bytes".into()))?;
        let Some(compact_span) = m.max(1).checked_mul(60).and_then(align_up) else {
            return Ok(None);
        };
        let free = ctx.memory_info()?.free as u64;
        let budget = usize::try_from(free.saturating_sub(headroom_bytes) / 2).unwrap_or(0);
        if budget <= compact_span {
            return Ok(None);
        }
        let native_quant = match head_dtype {
            DenseDtype::PackedGguf(gguf_ty) => QuantType::from_gguf(gguf_ty),
            _ => None,
        };
        let fixup_span = if native_quant.is_some() {
            ctx.gemm_q_fixup_bytes()
                .ok()
                .and_then(align_up)
                .unwrap_or(0)
        } else {
            0
        };
        let max_tile = if native_quant.is_some() {
            Self::MAX_TRANSIENT_TILE.min(CudaContext::ROW_SCORE_BATCH_MAX)
        } else {
            Self::MAX_TRANSIENT_TILE
                .min(CudaContext::ROW_SCORE_BATCH_MAX)
                .min(DenseGemvShape::MAX_ACTIVATION_ROWS)
        };
        let max_b = m.clamp(1, max_tile);
        let mut b = max_b;
        let mut scratch_bytes = 0usize;
        while b >= 1 {
            let need = (|| -> Option<usize> {
                let norm_span = align_up(b.checked_mul(row_bytes)?)?;
                let q8_base = q8_1_bytes(d, b)?;
                let q8_mmq = if native_quant.is_some() {
                    gemm_q_act_bytes(d, b).unwrap_or(0)
                } else {
                    0
                };
                let q8_span = align_up(q8_base.max(q8_mmq))?;
                let logits_span = b.checked_mul(logits_row_bytes)?;
                compact_span
                    .checked_add(if b > MATVEC_ROWS { fixup_span } else { 0 })?
                    .checked_add(norm_span)?
                    .checked_add(q8_span)?
                    .checked_add(logits_span)
            })();
            if let Some(need) = need
                && need <= budget
            {
                scratch_bytes = need;
                break;
            }
            b /= 2;
        }
        if scratch_bytes == 0 {
            return Ok(None);
        }
        let buf = match ctx.allocate(scratch_bytes) {
            Ok(buf) => buf,
            Err(EngError::MemoryPlan(_)) => return Ok(None),
            Err(err) => return Err(err),
        };
        Ok(Some(Self {
            buf,
            tile_rows: b,
            compact_span,
            native_quant,
        }))
    }

    pub(crate) fn score(self, args: BatchedDenseHead<'_>) -> Result<Vec<CompactRow>, EngError> {
        use crate::kernels::cuda::BorrowedNativeWeight;
        use crate::kernels::cuda::resident::{
            add_rmsnorm_q8::AddNormQ8Call,
            dense_gemv::{DenseGemvCall, DenseGemvShape},
            quantize_q8_1::q8_1_bytes,
        };
        let m = args.selected.len();
        if m == 0 {
            return Ok(Vec::new());
        }
        check_compact_vocab(args.vocab, args.sampler_vocab)?;
        if let Some(quant) = self.native_quant {
            let weight = BorrowedNativeWeight::new(args.head_codes, quant, args.d, args.vocab)?;
            let out = score_native_head_rows_batched(BatchedNativeHead {
                ctx: args.ctx,
                stream: args.stream,
                hidden: args.hidden,
                d: args.d,
                eps: args.eps,
                output_norm: args.output_norm,
                head: &weight,
                scratch: self.buf.range(0, self.buf.bytes())?,
                fixup: None,
                softcap: args.softcap,
                selected: args.selected,
                sampler_vocab: args.sampler_vocab,
            });
            if !matches!(out, Ok(Some(_))) {
                let _ = args.stream.synchronize();
            }
            return out?.ok_or_else(|| {
                EngError::MemoryPlan("pre-admitted dense head scratch rejected by scorer".into())
            });
        }
        let align_up = |n: usize| n.checked_next_multiple_of(Self::ALIGN);
        let row_bytes = args.d * 4;
        let logits_row_bytes = args.vocab * 4;
        let b = self.tile_rows;
        let run = (|| -> Result<Vec<CompactRow>, EngError> {
            let compact_out = self.buf.range(0, m * 60)?;
            let norm_off = self.compact_span;
            let norm_span = align_up(b * row_bytes).expect("checked");
            let q8_off = norm_off + norm_span;
            let q8_span = align_up(q8_1_bytes(args.d, b).expect("checked")).expect("checked");
            let logits_off = q8_off + q8_span;
            for off in (0..m).step_by(b) {
                let take = b.min(m - off);
                let h_slice = args.hidden.slice(off * row_bytes, take * row_bytes)?;
                let norm_slice = self.buf.range(norm_off, take * row_bytes)?;
                let q8_bytes = q8_1_bytes(args.d, take).ok_or_else(|| {
                    EngError::BadRequest("score: q8 batch overflows bytes".into())
                })?;
                let q8_slice = self.buf.range(q8_off, q8_bytes)?;
                let logits_slice = self.buf.range(logits_off, take * logits_row_bytes)?;
                args.ctx.add_rmsnorm_f32(
                    args.stream,
                    AddNormQ8Call {
                        n: args.d,
                        eps: args.eps,
                        h: h_slice,
                        delta: None,
                        weight: args.output_norm,
                        norm_out: norm_slice,
                        q8: q8_slice,
                        rows: take,
                    },
                )?;
                args.ctx.dense_gemv(
                    args.stream,
                    DenseGemvCall {
                        shape: DenseGemvShape::packed(take, args.vocab, args.d),
                        dtype: args.head_dtype,
                        w: args.head_codes,
                        x: norm_slice,
                        y: logits_slice,
                    },
                )?;
                if let Some(cap) = args.softcap {
                    apply_softcap_batched(
                        args.ctx,
                        args.stream,
                        logits_slice,
                        take * args.vocab,
                        cap,
                    )?;
                }
                args.ctx.row_score_batch_launch(
                    args.stream,
                    logits_slice,
                    args.vocab,
                    args.sampler_vocab,
                    &args.selected[off..off + take],
                    compact_out.slice(off * 60, take * 60)?,
                )?;
            }
            Ok(args
                .ctx
                .row_score_batch_readback_range(args.stream, compact_out, m, args.sampler_vocab)?
                .into_iter()
                .map(compact_row_from_score)
                .collect())
        })();
        if run.is_err() {
            let _ = args.stream.synchronize();
        }
        run
    }
}

/// Reduces a host logits slice into a [`CompactRow`] using the shared f64 reference reducer. This
/// ensures steppers supporting batched compact scoring always satisfy the single-row
/// `compact_row` contract. Callers use this for 1-token continuations, 1-token batch tails,
/// or VRAM-constrained fallbacks.
#[cfg(feature = "native-cuda")]
pub(crate) fn compact_row_from_logits(
    logits: &[f32],
    vocab: usize,
    sampler_vocab: usize,
    selected: u32,
) -> Result<CompactRow, EngError> {
    check_compact_vocab(vocab, sampler_vocab)?;
    let scored = crate::family::scoring::score_row(0, logits, sampler_vocab, selected, 5)?;
    Ok(CompactRow {
        selected_logprob: scored.logprob,
        entropy: scored.entropy,
        argmax: scored.argmax,
        runner_up: scored.runner_up,
        margin: scored.margin,
        top: scored.top_logprobs,
    })
}

/// Shared native-head scoring over candidate idle scratch buffers. It chooses the widest buffer via
/// [`select_largest_scratch_index`] with zero extra VRAM. With no candidate buffer able to fit even
/// a single batched tile, it falls back in place using `fallback_norm`, `fallback_q8`,
/// and `fallback_logits`. Those are the caller's existing single-row buffers. Thus state already
/// advanced by prefill is always scored cleanly with matching `softcap`.
#[cfg(feature = "native-cuda")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn score_native_head_from_candidates(
    ctx: &CudaContext,
    stream: &DeviceStream,
    hidden: DeviceRange<'_>,
    (d, eps): (usize, f32),
    (output_norm, head): (&DeviceBuffer, &crate::kernels::cuda::NativeWeight),
    scratch_candidates: &[&DeviceBuffer],
    fixup: Option<&DeviceBuffer>,
    softcap: Option<f32>,
    (selected, sampler_vocab): (&[u32], usize),
    (fallback_norm, fallback_q8, fallback_logits): (&DeviceBuffer, &DeviceBuffer, &DeviceBuffer),
) -> Result<Vec<CompactRow>, EngError> {
    use crate::kernels::cuda::resident::{
        add_rmsnorm_q8::AddNormQ8Call, quantize_q8_1::q8_1_bytes,
    };
    let sizes: Vec<usize> = scratch_candidates.iter().map(|b| b.bytes()).collect();
    if let Some(idx) = select_largest_scratch_index(&sizes) {
        let scratch = scratch_candidates[idx];
        let fixup_range = match fixup {
            Some(buf) => Some(buf.range(0, buf.bytes())?),
            None => None,
        };
        if let Some(batched) = score_native_head_rows_batched(BatchedNativeHead {
            ctx,
            stream,
            hidden,
            d,
            eps,
            output_norm: output_norm.range(0, d * 4)?,
            head,
            scratch: scratch.range(0, scratch.bytes())?,
            fixup: fixup_range,
            softcap,
            selected,
            sampler_vocab,
        })? {
            return Ok(batched);
        }
    }
    let vocab = head.n_rows();
    check_compact_vocab(vocab, sampler_vocab)?;
    let row_bytes = d * 4;
    let q8_bytes = q8_1_bytes(d, 1)
        .ok_or_else(|| EngError::BadRequest("score: q8 row overflows bytes".into()))?;
    score_chunk_rows(ctx, stream, selected, sampler_vocab, |row| {
        let norm_out = fallback_norm.range(0, row_bytes)?;
        let q8_out = fallback_q8.range(0, q8_bytes)?;
        let logits_out = fallback_logits.range(0, vocab * 4)?;
        ctx.add_rmsnorm_q8(
            stream,
            AddNormQ8Call {
                n: d,
                eps,
                h: hidden.slice(row * row_bytes, row_bytes)?,
                delta: None,
                weight: output_norm.range(0, row_bytes)?,
                norm_out,
                q8: q8_out,
                rows: 1,
            },
        )?;
        ctx.matvec_native_invariant(stream, head, q8_out, logits_out, 1)?;
        if let Some(cap) = softcap {
            apply_softcap_batched(ctx, stream, logits_out, vocab, cap)?;
        }
        fallback_logits.range(0, sampler_vocab * 4)
    })
}

#[cfg(feature = "native-cuda")]
pub(crate) fn score_chunk_rows<'a>(
    ctx: &CudaContext,
    stream: &DeviceStream,
    selected: &[u32],
    sampler_vocab: usize,
    mut head_logits: impl FnMut(usize) -> Result<DeviceRange<'a>, EngError>,
) -> Result<Vec<CompactRow>, EngError> {
    let m = selected.len();
    let out = ctx.allocate(m * 60)?;
    let bytes = sampler_vocab
        .checked_mul(4)
        .ok_or_else(|| EngError::BadRequest("score: vocabulary overflows bytes".into()))?;
    for (row, &sel) in selected.iter().enumerate() {
        let logits = head_logits(row)?;
        ctx.row_score_launch(
            stream,
            logits.slice(0, bytes)?,
            sampler_vocab,
            sel,
            out.range(row * 60, 60)?,
        )?;
    }
    Ok(ctx
        .row_score_batch_readback(stream, &out, m, sampler_vocab)?
        .into_iter()
        .map(compact_row_from_score)
        .collect())
}

#[cfg(feature = "native-cuda")]
pub(crate) fn compact_row_from_device_range(
    ctx: &CudaContext,
    stream: &DeviceStream,
    logits: DeviceRange<'_>,
    vocab: usize,
    sampler_vocab: usize,
    selected: u32,
) -> Result<CompactRow, EngError> {
    check_compact_vocab(vocab, sampler_vocab)?;
    let bytes = sampler_vocab
        .checked_mul(4)
        .ok_or_else(|| EngError::BadRequest("score: vocabulary overflows bytes".into()))?;
    let score = ctx.row_score(stream, logits.slice(0, bytes)?, sampler_vocab, selected)?;
    Ok(compact_row_from_score(score))
}

#[cfg(all(test, feature = "native-cuda"))]
pub(crate) fn compact_rows_from_device_range(
    ctx: &CudaContext,
    stream: &DeviceStream,
    logits: DeviceRange<'_>,
    vocab: usize,
    sampler_vocab: usize,
    selected: &[u32],
) -> Result<Vec<CompactRow>, EngError> {
    check_compact_vocab(vocab, sampler_vocab)?;
    let m = selected.len();
    if m == 0 {
        return Ok(Vec::new());
    }
    if let Some(&bad) = selected.iter().find(|&&id| id as usize >= sampler_vocab) {
        return Err(EngError::BadRequest(format!(
            "score: selected token {bad} is outside sampler_vocab {sampler_vocab}"
        )));
    }
    let row_bytes = vocab
        .checked_mul(4)
        .ok_or_else(|| EngError::BadRequest("score: vocabulary overflows bytes".into()))?;
    let compact_bytes = m
        .checked_mul(60)
        .ok_or_else(|| EngError::BadRequest("score: compact batch overflows bytes".into()))?;
    let out = ctx.allocate(compact_bytes)?;
    let step = CudaContext::ROW_SCORE_BATCH_MAX;
    for off in (0..m).step_by(step) {
        let take = step.min(m - off);
        ctx.row_score_batch_launch(
            stream,
            logits.slice(off * row_bytes, take * row_bytes)?,
            vocab,
            sampler_vocab,
            &selected[off..off + take],
            out.range(off * 60, take * 60)?,
        )?;
    }
    Ok(ctx
        .row_score_batch_readback(stream, &out, m, sampler_vocab)?
        .into_iter()
        .map(compact_row_from_score)
        .collect())
}

/// Physical residency of whole-stack routed expert tensors loaded into [`CudaWeights`] without
/// a [`CompactedExpertStore`] tier. `host_mapped_bytes > 0` identifies a production spillover
/// load whose pinned host backing must be stated on [`ResourceLedger`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct WholeStackExpertResidency {
    pub(crate) logical_bytes: u64,
    pub(crate) resident_device_bytes: u64,
    pub(crate) host_mapped_bytes: u64,
}

/// Sums routed expert stack residency over each unique `Forward::Routed` or
/// `Forward::RoutedUngated` stack slice once (repeated loop visits share one entry).
pub(crate) fn whole_stack_routed_expert_residency(
    layers: &[crate::family::step::recipe::Layer],
    mut stack_bytes: impl FnMut(&str) -> Result<(u64, u64, u64), EngError>,
) -> Result<WholeStackExpertResidency, EngError> {
    let (_, entries) = crate::family::step::expert_store::routed_stack_entries(layers);
    let mut out = WholeStackExpertResidency::default();
    for stack in entries.iter().flatten() {
        let (logical, device, host) = stack_bytes(stack)?;
        out.logical_bytes = out.logical_bytes.saturating_add(logical);
        out.resident_device_bytes = out.resident_device_bytes.saturating_add(device);
        out.host_mapped_bytes = out.host_mapped_bytes.saturating_add(host);
    }
    Ok(out)
}

/// Refuses a load that would let the tiered `CompactedExpertStore` and whole-stack host-mapped
/// routed experts both state the same bytes.
pub(crate) fn ensure_whole_stack_experts_exclusive(
    label: &str,
    tiered_experts: bool,
    host_mapped_bytes: u64,
) -> Result<(), EngError> {
    if tiered_experts && host_mapped_bytes > 0 {
        return Err(EngError::MemoryPlan(format!(
            "{label}: tiered expert store cannot share a load with {host_mapped_bytes} bytes of host-mapped whole-stack routed experts"
        )));
    }
    Ok(())
}

/// Refuses a whole-stack load whose loaded host-mapped bytes do not exactly match the routed
/// expert stacks that will be recorded, preventing an understated accounting row.
pub(crate) fn validate_whole_stack_host_mapped_bytes(
    label: &str,
    loaded_host_mapped_bytes: u64,
    routed_host_mapped_bytes: u64,
) -> Result<(), EngError> {
    if loaded_host_mapped_bytes != routed_host_mapped_bytes {
        return Err(EngError::MemoryPlan(format!(
            "{label}: loaded host-mapped expert bytes ({loaded_host_mapped_bytes}) diverged from routed stack sum ({routed_host_mapped_bytes})"
        )));
    }
    Ok(())
}

/// Model-specific device operations driven by [`DeviceStepper`].
pub(crate) trait DeviceStep {
    /// This device's accounting publication point, for devices that own one. The owner thread
    /// publishes immutable snapshots into it at lifecycle boundaries. A reader never traverses
    /// mutable execution state.
    fn accounting_slot(&self) -> Option<crate::family::mem::accounting_report::AccountingSlot> {
        None
    }
    /// Publish a snapshot at an owner-thread lifecycle boundary. The default publishes nothing.
    fn publish_accounting(&self) -> bool {
        false
    }

    /// Operation label attached to backend and sampling errors.
    const OPERATION: &'static str;

    /// The layer visits of this device's visit list for a device walking a core range more
    /// than once (`None` for a stock list).
    fn layer_visit_report(&self) -> Option<crate::sched::job::LayerVisitReport> {
        None
    }

    /// Feeds `tokens` starting at `pos` without running the output head.
    fn feed_rows(&mut self, tokens: &[u32], pos: usize) -> Result<(), EngError>;

    /// Whether [`Self::feed_embed_rows`] accepts precomputed embedding rows directly.
    fn supports_embed_rows(&self) -> bool {
        false
    }

    /// Feeds precomputed `[n_rows, row_width]` embedding rows starting at `pos` without running
    /// the output head. Default refuses with `BadRequest`.
    fn feed_embed_rows(
        &mut self,
        _rows: &[f32],
        _row_width: usize,
        _pos: usize,
    ) -> Result<(), EngError> {
        Err(EngError::BadRequest(format!(
            "{}: precomputed embedding row feeds are not supported",
            Self::OPERATION
        )))
    }

    /// Native prompt prefill chunk width in tokens (`Some(piece.max(1))` as reported by a fixed
    /// device stepper, or `None` for unchunked or host-planned execution).
    fn prefill_rows(&self) -> Option<usize> {
        None
    }

    /// Resolves an optional reasoning effort to `(scale, is_default)` for forward steering.
    /// Returns `Ok(None)` for devices with no forward steering.
    fn resolve_forward_steer_effort(
        &self,
        _effort: Option<crate::tokenizer::ReasoningEffort>,
    ) -> Result<Option<(f32, bool)>, EngError> {
        Ok(None)
    }

    /// Applies an optional per-request reasoning effort onto the active sequence.
    fn set_forward_steer_effort(
        &mut self,
        _effort: Option<crate::tokenizer::ReasoningEffort>,
    ) -> Result<(), EngError> {
        Ok(())
    }

    /// Runs one decode step at `pos`, leaving the logits row on the device.
    fn decode_to_logits(&mut self, _token: u32, _pos: usize) -> Result<(), EngError> {
        Err(EngError::BadRequest(
            "this device step does not implement decode_to_logits".into(),
        ))
    }

    /// Single-row compact scoring override for devices without `shortlist_io()` that support
    /// batched compact scoring. Returning `Ok(None)` leaves state unchanged.
    #[cfg(feature = "native-cuda")]
    fn compact_row(
        &mut self,
        _token: u32,
        _selected: u32,
        _pos: usize,
        _sampler_vocab: usize,
    ) -> Result<Option<CompactRow>, EngError> {
        Ok(None)
    }

    /// Whether [`DeviceStepper`] should advertise and execute single-row compact scoring.
    fn supports_compact_scoring(&self) -> bool {
        #[cfg(feature = "native-cuda")]
        if self.compact_batch_size() > 1 {
            return true;
        }
        self.shortlist_io().is_some()
    }

    /// Output vocabulary size used by [`DeviceStepper::compact_row`] to validate inputs before
    /// advancing `generation` or poisoning device state.
    #[cfg(feature = "native-cuda")]
    fn compact_vocab(&self) -> Option<usize> {
        self.shortlist_io().map(|io| io.vocab)
    }

    /// Maximum batch size supported by [`Self::compact_rows_batch`].
    #[cfg(feature = "native-cuda")]
    fn compact_batch_size(&self) -> usize {
        1
    }

    /// Feeds `inputs` starting at `pos` and scores each resulting row for `selected` without
    /// reading vocabulary rows back to the host. Returning `Ok(None)` leaves state unchanged.
    #[cfg(feature = "native-cuda")]
    fn compact_rows_batch(
        &mut self,
        _inputs: &[u32],
        _selected: &[u32],
        _pos: usize,
        _sampler_vocab: usize,
    ) -> Result<Option<Vec<CompactRow>>, EngError> {
        Ok(None)
    }

    /// Device context, stream, logits row, and shortlist scratch of this step, for resident steps.
    fn shortlist_io(&self) -> Option<ShortlistIo<'_>> {
        None
    }

    /// Dormant KV recall telemetry snapshot for an armed step (`None` for inactive steps).
    fn dormant_report(&self) -> Option<crate::sched::job::DormantReport> {
        None
    }

    /// Opt-in routed-MoE working-set heat and shadow eviction snapshot (`None` while inactive).
    fn moe_heat_report(&self) -> Option<crate::family::mem::moe_heat::MoeHeatReport> {
        None
    }

    /// Returns per-`(layer, expert)` cumulative hit counts (`None` for inactive telemetry).
    fn moe_heat_counts(&self) -> Option<crate::family::mem::moe_heat::MoeHeatCountsSnapshot> {
        None
    }

    /// Opt-in physical routed-MoE expert eviction controller snapshot (`None` while inactive).
    fn moe_evict_report(&self) -> Option<crate::family::mem::moe_evict::MoeEvictReport> {
        None
    }

    /// Returns `None` for devices that cannot identify their weights and arithmetic.
    fn numerical_terms(&self) -> Option<crate::family::execution_identity::NumericalTerms> {
        None
    }

    /// Active native KV representation label on this step (`None` for unreported labels).
    fn kv_dtype_label(&self) -> Option<String> {
        None
    }

    /// Active native KV transform on this step ([`KvTransformMeta::NONE`] for untransformed KV).
    fn kv_transform(&self) -> crate::family::kv_format::KvTransformMeta {
        crate::family::kv_format::KvTransformMeta::NONE
    }

    /// Post-sync hook called after a single-token decode step completes on the device (or fails
    /// before sampling). It allows opt-in physical expert eviction to disarm its mailbox server
    /// and inspect device-side tiered faults.
    fn after_decode_sync(&self) -> Result<(), EngError> {
        Ok(())
    }

    /// Feeds one `token` at `pos` and returns the host logits row.
    fn logits(&mut self, token: u32, pos: usize) -> Result<Vec<f32>, EngError> {
        let decoded = self.decode_to_logits(token, pos);
        if decoded.is_err() {
            let _ = self.after_decode_sync();
        }
        decoded?;
        let Some(io) = self.shortlist_io() else {
            let _ = self.after_decode_sync();
            return Err(EngError::BadRequest(
                "this device step has no logits buffer".into(),
            ));
        };
        let res = read_logits_range(io.stream, io.logits, io.vocab);
        let post = self.after_decode_sync();
        let row = res?;
        post?;
        Ok(row)
    }

    /// Whether this device step validated constraint-respecting sampling/readback on its backend.
    fn enforces_output_constraints(&self) -> bool {
        true
    }

    /// Whether [`Self::decode_token`] is available for on-device greedy picks.
    fn takes_tokens(&self) -> bool;

    /// Runs one greedy decode step on the device at `pos` over `sampler_vocab` ids.
    fn decode_token(
        &mut self,
        token: u32,
        pos: usize,
        sampler_vocab: usize,
    ) -> Result<u32, EngError>;

    /// Whether [`Self::sample_from_logits`] can draw non-greedy requests on the device via the
    /// host-equal shortlist and softmax-mass certificate.
    fn takes_shortlist(&self) -> bool {
        self.shortlist_io().is_some()
    }

    /// Draws one token from the logits row left on the device by [`Self::decode_to_logits`] via
    /// `sampler`'s host-equal shortlist or open-vocabulary certificate path.
    fn sample_from_logits(
        &self,
        sampler: &mut Sampler,
        sampler_vocab: usize,
    ) -> Result<u32, EngError> {
        let Some(io) = self.shortlist_io() else {
            let _ = self.after_decode_sync();
            return Err(EngError::BadRequest(
                "this device step has no shortlist scratch".into(),
            ));
        };
        if sampler_vocab == 0 || sampler_vocab > io.vocab {
            let _ = self.after_decode_sync();
            return Err(EngError::Backend {
                operation: Self::OPERATION,
                message: format!(
                    "logits row has {} entries, need at least {sampler_vocab}",
                    io.vocab
                ),
            });
        }
        let res = sample_shortlist_range(
            io.ctx,
            io.stream,
            io.logits,
            io.scratch,
            sampler,
            sampler_vocab,
        );
        let post = self.after_decode_sync();
        let picked = res?;
        post?;
        Ok(picked)
    }

    /// Whether [`Self::sample_from_logits_masked`] can draw grammar-constrained requests on the
    /// device without reading back the full logits row.
    fn takes_masked_shortlist(&self) -> bool {
        self.shortlist_io()
            .is_some_and(|io| io.logit_mask.is_some())
    }

    /// Draws one token from the logits row left on the device by [`Self::decode_to_logits`] under
    /// an active grammar `bitmask`. Uploads only the packed bitmask and reads back 176–240 B.
    fn sample_from_logits_masked(
        &self,
        sampler: &mut Sampler,
        bitmask: &crate::tokenizer::lazy_grammar::LogitBitmask,
        sampler_vocab: usize,
    ) -> Result<u32, EngError> {
        let Some(io) = self.shortlist_io() else {
            let _ = self.after_decode_sync();
            return Err(EngError::BadRequest(
                "this device step has no shortlist scratch".into(),
            ));
        };
        let Some(mask_buf) = io.logit_mask else {
            let _ = self.after_decode_sync();
            return Err(EngError::BadRequest(
                "this device step has no logit bitmask staging buffer".into(),
            ));
        };
        if sampler_vocab == 0 || sampler_vocab > io.vocab {
            let _ = self.after_decode_sync();
            return Err(EngError::Backend {
                operation: Self::OPERATION,
                message: format!(
                    "logits row has {} entries, need at least {sampler_vocab}",
                    io.vocab
                ),
            });
        }
        let res = sample_shortlist_masked_range(
            io.ctx,
            io.stream,
            io.logits,
            io.scratch,
            mask_buf,
            bitmask,
            sampler,
            sampler_vocab,
        );
        let post = self.after_decode_sync();
        let picked = res?;
        post?;
        Ok(picked)
    }

    /// Optional family hook for non-greedy or grammar-masked device draws backed by an internal
    /// workspace rather than [`Self::shortlist_io`]. On `Ok(Some(token))`, advance device state by
    /// one token. On `Ok(None)`, leave device state and grammar unchanged.
    fn custom_next_token(
        &mut self,
        _token: u32,
        _pos: usize,
        _sampler: &mut Sampler,
        _sampler_vocab: usize,
    ) -> Result<Option<u32>, EngError> {
        Ok(None)
    }

    /// Whether the step's last forward failed and left its sequence state invalid. A pooled
    /// executor asks before it keeps the step warm for a turn: a failed step holds nothing to keep.
    fn forward_failed(&self) -> bool {
        false
    }

    /// Full clear after a failed step: zeroes both running state and position-addressed cache.
    fn reset(&mut self) -> Result<(), EngError>;

    /// Applies a step-boundary MoE cassette selection to this device.
    fn apply_cassette_op(
        &mut self,
        _op: &crate::family::step::cassette::CassetteSelectOp,
    ) -> crate::family::step::cassette::CassetteApplyOutcome {
        crate::family::step::cassette::unsupported_outcome()
    }

    /// Clears only the running state so position-addressed cache rows stay for prefix reuse.
    fn reset_running(&mut self) -> Result<(), EngError>;

    /// Byte size of one kept running-state snapshot.
    fn kept_bytes(&self) -> u64;

    /// Snapshots the running state after `rows` positions.
    fn keep(&self, rows: usize) -> Result<Kept, EngError>;

    /// Restores a previously kept running-state snapshot.
    fn put_back(&mut self, kept: &Kept) -> Result<(), EngError>;

    /// Shared device [`State`] and execution [`DeviceStream`] for devices supporting full
    /// self-contained snapshot export/import for restart-safe disk persistence.
    fn step_state(&self) -> Option<(&crate::family::step::state::State, &DeviceStream)> {
        None
    }

    /// Post-import hook (e.g. resetting a residual cursor) run right after importing a snapshot.
    fn after_state_import(&mut self) {}

    /// Whether this device supports self-contained full [`StateSnapshot`] export/import.
    fn supports_full_snapshot(&self) -> bool {
        self.step_state().is_some()
    }

    /// Canonical [`SnapshotShape`] of full snapshots for disk-tier identity. Returns `None` for
    /// devices without full snapshots.
    fn full_snapshot_shape(&self) -> Option<crate::family::step::snapshot::SnapshotShape> {
        self.step_state().map(|(s, _)| s.snapshot_shape())
    }

    /// Builds a RAM [`Kept`] matching [`Self::keep`] part order from a full [`StateSnapshot`].
    fn warm_kept_from_snapshot(
        &self,
        snap: &crate::family::step::snapshot::StateSnapshot,
    ) -> Result<Kept, EngError> {
        Ok(snap.recurrent_kept())
    }

    /// Exports a full device [`StateSnapshot`] at `rows` committed positions.
    fn export_snapshot(
        &self,
        rows: usize,
    ) -> Result<Option<crate::family::step::snapshot::StateSnapshot>, EngError> {
        match self.step_state() {
            Some((state, stream)) => state.export_cuda_snapshot(stream, rows).map(Some),
            None => Ok(None),
        }
    }

    /// Mutable variant of [`Self::export_snapshot`] for devices that must materialize small
    /// resident conv/recurrent tails into host state before packing a snapshot.
    fn export_snapshot_mut(
        &mut self,
        rows: usize,
    ) -> Result<Option<crate::family::step::snapshot::StateSnapshot>, EngError> {
        self.export_snapshot(rows)
    }

    /// Imports a full device [`StateSnapshot`] (including recurrent and attention planes).
    fn import_snapshot(
        &mut self,
        snap: &crate::family::step::snapshot::StateSnapshot,
    ) -> Result<(), EngError> {
        let Some((state, stream)) = self.step_state() else {
            return Err(EngError::BadRequest(
                "this device step does not support full state snapshots".into(),
            ));
        };
        state.import_cuda_snapshot(stream, snap)?;
        self.after_state_import();
        Ok(())
    }

    /// Variant of [`Self::import_snapshot`] that also passes any available restored prefix `tokens`
    /// (used by `LoopStep` dormant recall to preserve causal chunk identity).
    fn import_snapshot_with_tokens(
        &mut self,
        snap: &crate::family::step::snapshot::StateSnapshot,
        _tokens: Option<&[u32]>,
    ) -> Result<(), EngError> {
        self.import_snapshot(snap)
    }

    /// Physical `(device_total_bytes, device_free_bytes, static_reserve_bytes)` bounds for
    /// [`ResourceLedger`] construction on devices owning an accelerator context.
    fn device_memory_bounds(&self) -> Option<(u64, u64, u64)> {
        let io = self.shortlist_io()?;
        let info = io.ctx.memory_info().ok()?;
        Some((info.total as u64, info.free as u64, 0))
    }

    /// Canonical shared physical-device ledger key for devices backed by a concrete
    /// accelerator context. Allows independent steppers on the same device to share one
    /// authoritative [`ResourceLedger`].
    fn device_ledger_key(&self) -> Option<String> {
        self.shortlist_io().map(|io| io.ctx.physical_device_key())
    }

    /// Returns any shared [`CompactedExpertStore`] owned by this device. Allows [`DeviceStepper`]
    /// to bind and adopt its `LayerBlockTable` occupancy onto `ResourceLedger`.
    #[cfg(feature = "native-cuda")]
    fn compacted_expert_store(
        &self,
    ) -> Option<&crate::family::step::expert_store::CompactedExpertStore> {
        None
    }

    /// Returns any shared [`StepDormantExecutor`] owned by this device. Allows [`DeviceStepper`] to
    /// attach the authoritative [`ResourceLedger`] for NVMe spill tracking.
    #[cfg(feature = "native-cuda")]
    fn dormant_executor(&self) -> Option<&crate::family::step::dormant_exec::StepDormantExecutor> {
        None
    }

    /// Whole-stack routed expert residency for a device with host-mapped experts loaded without a
    /// tiered [`CompactedExpertStore`]. [`DeviceStepper`] records this once under a dedicated
    /// `ExpertPool` owner. That states the pinned host backing and matching device occupancy on the
    /// shared [`ResourceLedger`], releasing them on stepper drop.
    fn whole_stack_host_mapped_experts(&self) -> Option<WholeStackExpertResidency> {
        None
    }

    /// Returns an existing authoritative [`ResourceLedger`] already bound by this device (e.g. from
    /// VMM backing allocated during open). Thus [`DeviceStepper::over`] reuses this ledger instead
    /// of constructing a second ledger.
    fn existing_resource_ledger(&self) -> Option<VmmAdmission> {
        #[cfg(feature = "native-cuda")]
        if let Some(ledger) = self
            .compacted_expert_store()
            .filter(|s| s.is_vmm_backed())
            .and_then(crate::family::step::expert_store::CompactedExpertStore::resource_ledger)
        {
            return Some(VmmAdmission {
                ledger,
                snapshot_covers_experts: false,
            });
        }
        None
    }

    /// VMM hooks already own their physical bytes. Conventional state allocated after opening
    /// the expert ledger belongs to this stepper, not the ledger's startup snapshot.
    fn adopt_prebound_state(&self, ledger: &Arc<ResourceLedger>, owner: ResourceOwnerId) {
        self.adopt_initial_ledger_for_owner(ledger, owner, false);
    }

    /// Reclassifies initial pre-allocated device KV, recurrent, and expert-store buffers onto
    /// `ledger` after the startup snapshot so [`DeviceStepper`] and [`PooledSessions`] conserve
    /// physical memory.
    fn adopt_initial_ledger(&self, ledger: &Arc<ResourceLedger>) {
        #[cfg(feature = "native-cuda")]
        if let Some((state, _)) = self.step_state() {
            let (global_kv, swa_kv, recurrent) = state.category_backed_bytes();
            ledger.adopt_preallocated_categories(
                ledger.canonical_device_domain(),
                global_kv,
                swa_kv,
                recurrent,
            );
        }
        #[cfg(feature = "native-cuda")]
        if let Some(store) = self.compacted_expert_store() {
            store.bind_resource_ledger(ledger, true);
        }
        #[cfg(not(feature = "native-cuda"))]
        let _ = ledger;
    }

    /// Owner-scoped variant of [`Self::adopt_initial_ledger`] that isolates per-stepper overlays.
    /// Deducts unattributed startup baseline only for true `is_new_shared`.
    fn adopt_initial_ledger_for_owner(
        &self,
        ledger: &Arc<ResourceLedger>,
        owner: ResourceOwnerId,
        is_new_shared: bool,
    ) {
        #[cfg(feature = "native-cuda")]
        if let Some(dormant) = self.dormant_executor() {
            dormant.attach_resource_ledger(ledger);
        }
        if self.step_state().is_some() || self.compacted_expert_store().is_some() {
            if let Some((state, _)) = self.step_state() {
                let (global_kv, swa_kv, recurrent) = state.category_backed_bytes();
                ledger.adopt_preallocated_categories_for_owner(
                    Some(owner),
                    ledger.canonical_device_domain(),
                    global_kv,
                    swa_kv,
                    recurrent,
                    is_new_shared,
                );
            }
            if let Some(store) = self.compacted_expert_store() {
                store.bind_resource_ledger(ledger, is_new_shared);
            }
        } else if is_new_shared {
            self.adopt_initial_ledger(ledger);
        }
    }

    /// Lets the device's accounting emitter read owner-stated non-device rows recorded on the
    /// shared [`ResourceLedger`] (for example whole-stack host-mapped expert backing).
    fn bind_accounting_ledger(&self, _ledger: &Arc<ResourceLedger>) {}

    /// Rebinds any device-resident resource tables onto a shared [`ResourceLedger`].
    fn bind_resource_ledger(&self, ledger: &Arc<ResourceLedger>) {
        #[cfg(feature = "native-cuda")]
        {
            if let Some(store) = self.compacted_expert_store() {
                let adopt = store
                    .resource_ledger()
                    .is_none_or(|cur| !Arc::ptr_eq(&cur, ledger));
                store.bind_resource_ledger(ledger, adopt);
            }
            if let Some(dormant) = self.dormant_executor() {
                dormant.attach_resource_ledger(ledger);
            }
        }
        self.bind_accounting_ledger(ledger);
    }
}

struct StepperOwnerDropGuard {
    ledger: Arc<ResourceLedger>,
    owner: ResourceOwnerId,
}

impl Drop for StepperOwnerDropGuard {
    fn drop(&mut self) {
        self.ledger.remove_owner_overlay(self.owner);
    }
}

fn record_whole_stack_experts<D: DeviceStep>(
    device: &D,
    ledger: &Arc<ResourceLedger>,
    adopt_preallocated: bool,
) -> Option<StepperOwnerDropGuard> {
    let residency = device.whole_stack_host_mapped_experts()?;
    let expert_owner = ledger.register_owner(
        ResourceOwnerKind::ExpertPool,
        "whole-stack host-mapped experts",
    );
    ledger.record_expert_residency_for_owner(
        Some(expert_owner),
        ExpertResidencyLedgerInput {
            logical_expert_bytes: residency.logical_bytes,
            occupancy: crate::expert_tier::LayerOccupancySnapshot {
                resident_bytes: residency.resident_device_bytes,
                ..Default::default()
            },
            device_staging_bytes: 0,
            device_staging_reclaimable_bytes: 0,
            host_pinned_expert_bytes: residency.host_mapped_bytes,
            host_pinned_staging_bytes: 0,
            host_pageable_staging_bytes: 0,
            transient_migration_bytes: 0,
            adopt_preallocated,
        },
    );
    if let Some(slot) = device.accounting_slot() {
        // The overlay can be added after the device's first report, even at the same generation.
        slot.mark_dirty();
    }
    Some(StepperOwnerDropGuard {
        ledger: Arc::clone(ledger),
        owner: expert_owner,
    })
}

/// Shared [`TokenStepper`] over any [`DeviceStep`].
pub(crate) struct DeviceStepper<D> {
    device: D,
    pos: usize,
    /// Counts sequences that started at position 0 and full clears after a failure.
    generation: u64,
    /// A step failed since the last full clear: what the cache planes hold is unknown.
    failed: bool,
    ledger: Arc<ResourceLedger>,
    owner_id: ResourceOwnerId,
    owner_guard: StepperOwnerDropGuard,
    expert_owner_guard: Option<StepperOwnerDropGuard>,
}

impl<D: DeviceStep> DeviceStepper<D> {
    pub(crate) fn over(device: D) -> Result<Self, EngError> {
        Self::over_with_ledger_opt(device, None)
    }

    pub(super) fn over_with_ledger_opt(
        device: D,
        ledger_override: Option<Arc<ResourceLedger>>,
    ) -> Result<Self, EngError> {
        let dev_key = device.device_ledger_key();
        let (ledger, covers_experts, from_existing) =
            match (device.existing_resource_ledger(), ledger_override) {
                (Some(existing), requested) => {
                    if requested.is_some_and(|l| !Arc::ptr_eq(&l, &existing.ledger)) {
                        return Err(EngError::MemoryPlan(
                            "stepper cannot replace the ledger owning VMM backing".into(),
                        ));
                    }
                    (existing.ledger, existing.snapshot_covers_experts, true)
                }
                (None, Some(explicit)) => (explicit, false, false),
                (None, None) => {
                    let bounds = device.device_memory_bounds();
                    let build = || {
                        let (total, free, reserve) = bounds.unwrap_or((0, 0, 0));
                        ResourceLedger::try_from_current_host_with_device_key(
                            total,
                            free,
                            reserve,
                            dev_key.clone(),
                        )
                        .map(Arc::new)
                    };
                    if let Some(ref key) = dev_key {
                        let (l, is_new) = ResourceLedger::shared_or_insert_for_device(key, build)?;
                        (l, is_new, false)
                    } else {
                        (build()?, true, false)
                    }
                }
            };
        if let Some(key) = dev_key.as_deref() {
            ledger.check_stepper_worker_grant(key)?;
        }
        let owner_id = ledger.register_owner(ResourceOwnerKind::Engine, D::OPERATION);
        if from_existing {
            device.adopt_prebound_state(&ledger, owner_id);
            if let Some(store) = device.compacted_expert_store() {
                store.bind_resource_ledger(&ledger, covers_experts);
            }
        } else {
            device.adopt_initial_ledger_for_owner(&ledger, owner_id, covers_experts);
        }
        device.bind_resource_ledger(&ledger);
        let expert_owner_guard = record_whole_stack_experts(&device, &ledger, covers_experts);
        Ok(Self {
            device,
            pos: 0,
            generation: 0,
            failed: false,
            owner_guard: StepperOwnerDropGuard {
                ledger: Arc::clone(&ledger),
                owner: owner_id,
            },
            expert_owner_guard,
            owner_id,
            ledger,
        })
    }
}

impl<D> DeviceStepper<D> {
    /// Returns the distinct [`ResourceOwnerId`] registered for this stepper on its [`ResourceLedger`].
    pub(crate) const fn ledger_owner_id(&self) -> ResourceOwnerId {
        self.owner_id
    }
    pub(crate) fn device(&self) -> &D {
        &self.device
    }

    pub(crate) fn device_mut(&mut self) -> &mut D {
        &mut self.device
    }

    /// Swaps the stepper's logical position and failure latch with an inactive sequence part.
    pub(crate) fn swap_part_cursor(&mut self, fed: &mut usize, failed: &mut bool) {
        std::mem::swap(&mut self.pos, fed);
        std::mem::swap(&mut self.failed, failed);
    }

    /// Whether a device step failed since the last full clear.
    pub(crate) fn is_failed(&self) -> bool {
        self.failed
    }

    /// Updates the stepper's logical position after restoring a full device state snapshot.
    pub(crate) fn set_restored_pos(&mut self, pos: usize) {
        self.pos = pos;
        self.failed = false;
    }

    /// Before a step at the stepper's position: a step at position 0 starts a sequence that
    /// writes over the rows of the one before.
    fn begin(&mut self) {
        if self.pos == 0 {
            self.generation += 1;
        }
    }

    /// Notes a failed step, so the next reset clears everything the device carries.
    fn checked<T>(&mut self, result: Result<T, EngError>) -> Result<T, EngError> {
        self.failed |= result.is_err();
        result
    }
}

impl<D: DeviceStep> TokenStepper for DeviceStepper<D> {
    fn accounting_slot(&self) -> Option<crate::family::mem::accounting_report::AccountingSlot> {
        self.device.accounting_slot()
    }

    /// The turn boundary is the owner's committed transition: publish what changed.
    fn on_turn_end(&mut self, _aborted: bool) {
        self.device.publish_accounting();
    }

    const OPERATION: &'static str = D::OPERATION;

    fn stepper_layer_visit_report(&self) -> Option<crate::sched::job::LayerVisitReport> {
        self.device.layer_visit_report()
    }

    fn stepper_prefill_piece(&self) -> Option<usize> {
        self.device.prefill_rows()
    }

    fn resolve_forward_steer_effort(
        &self,
        effort: Option<crate::tokenizer::ReasoningEffort>,
    ) -> Result<Option<(f32, bool)>, EngError> {
        self.device.resolve_forward_steer_effort(effort)
    }

    fn set_forward_steer_effort(
        &mut self,
        effort: Option<crate::tokenizer::ReasoningEffort>,
    ) -> Result<(), EngError> {
        self.device.set_forward_steer_effort(effort)
    }

    fn feed(&mut self, token: u32) -> Result<(), EngError> {
        self.feed_rows(&[token])
    }

    fn feed_rows(&mut self, tokens: &[u32]) -> Result<(), EngError> {
        self.begin();
        let fed = self.device.feed_rows(tokens, self.pos);
        self.checked(fed)?;
        self.pos += tokens.len();
        Ok(())
    }

    fn supports_embed_rows(&self) -> bool {
        self.device.supports_embed_rows()
    }

    fn feed_embed_rows(&mut self, rows: &[f32], row_width: usize) -> Result<(), EngError> {
        if !self.device.supports_embed_rows() {
            return Err(EngError::BadRequest(format!(
                "{}: precomputed embedding row feeds are not supported",
                D::OPERATION
            )));
        }
        if row_width == 0 || !rows.len().is_multiple_of(row_width) {
            return Err(EngError::BadRequest(format!(
                "{}: embed_rows length {} is not a multiple of positive row_width {row_width}",
                D::OPERATION,
                rows.len()
            )));
        }
        if rows.is_empty() {
            return Ok(());
        }
        let n_rows = rows.len() / row_width;
        self.begin();
        let fed = self.device.feed_embed_rows(rows, row_width, self.pos);
        self.checked(fed)?;
        self.pos += n_rows;
        Ok(())
    }

    fn logits(&mut self, token: u32) -> Result<Vec<f32>, EngError> {
        self.begin();
        let row = self.device.logits(token, self.pos);
        let row = self.checked(row)?;
        self.pos += 1;
        Ok(row)
    }
    fn supports_compact_scoring(&self) -> bool {
        self.device.supports_compact_scoring()
    }

    #[cfg(feature = "native-cuda")]
    fn compact_row(
        &mut self,
        token: u32,
        selected: u32,
        sampler_vocab: usize,
    ) -> Result<Option<CompactRow>, EngError> {
        if sampler_vocab < 2 {
            return Err(EngError::BadRequest(format!(
                "score: sampler vocabulary {sampler_vocab} must be at least 2"
            )));
        }
        if usize::try_from(selected)
            .ok()
            .is_none_or(|token_idx| token_idx >= sampler_vocab)
        {
            return Err(EngError::BadRequest(format!(
                "score: selected token {selected} is outside sampler_vocab {sampler_vocab}"
            )));
        }
        if let Some(vocab) = self.device.compact_vocab() {
            crate::family::scoring::check_compact_row_token(vocab, sampler_vocab, selected)?;
            if usize::try_from(token)
                .ok()
                .is_none_or(|token_idx| token_idx >= vocab)
            {
                return Err(EngError::BadRequest(format!(
                    "score: input token {token} is outside the {vocab}-id vocabulary"
                )));
            }
        }
        self.begin();
        let Some(_) = self.device.shortlist_io() else {
            let row = self
                .device
                .compact_row(token, selected, self.pos, sampler_vocab);
            if row.is_err() {
                let _ = self.device.after_decode_sync();
            }
            let Some(score) = self.checked(row)? else {
                return Ok(None);
            };
            self.pos += 1;
            let post = self.device.after_decode_sync();
            self.checked(post)?;
            return Ok(Some(score));
        };
        let decoded = self.device.decode_to_logits(token, self.pos);
        if decoded.is_err() {
            let _ = self.device.after_decode_sync();
        }
        self.checked(decoded)?;
        self.pos += 1;
        let result = {
            let io = self
                .device
                .shortlist_io()
                .expect("shortlist io was checked before the step");
            compact_row_from_device_range(
                io.ctx,
                io.stream,
                io.logits,
                io.vocab,
                sampler_vocab,
                selected,
            )
        };
        let score = self.checked(result)?;
        let post = self.device.after_decode_sync();
        self.checked(post)?;
        Ok(Some(score))
    }

    #[cfg(feature = "native-cuda")]
    fn compact_batch_size(&self) -> usize {
        self.device.compact_batch_size()
    }

    #[cfg(feature = "native-cuda")]
    fn compact_rows_batch(
        &mut self,
        inputs: &[u32],
        selected: &[u32],
        sampler_vocab: usize,
    ) -> Result<Option<Vec<CompactRow>>, EngError> {
        if inputs.len() != selected.len() {
            return Err(EngError::BadRequest(
                "score: batch inputs and selected tokens have different lengths".into(),
            ));
        }
        if inputs.is_empty() {
            return Ok(Some(Vec::new()));
        }
        self.begin();
        if let Some(vocab) = self.device.shortlist_io().map(|io| io.vocab) {
            check_compact_vocab(vocab, sampler_vocab)?;
            if inputs.len() == 1 {
                return self
                    .compact_row(inputs[0], selected[0], sampler_vocab)
                    .map(|row| row.map(|entry| vec![entry]));
            }
        } else if inputs.len() == 1 || self.device.compact_batch_size() <= 1 {
            return Ok(None);
        }
        let batch = self
            .device
            .compact_rows_batch(inputs, selected, self.pos, sampler_vocab);
        if batch.is_err() {
            let _ = self.device.after_decode_sync();
        }
        let Some(rows) = self.checked(batch)? else {
            return Ok(None);
        };
        self.pos += inputs.len();
        let post = self.device.after_decode_sync();
        self.checked(post)?;
        Ok(Some(rows))
    }

    /// With no active grammar bitmask, greedy picks happen on the device for a step holding the
    /// embedding table. This applies after the first token records its top-2 margin. With no active
    /// grammar bitmask, non-greedy requests with `top_k` in `1..=20` or open-vocabulary
    /// `top_k == 0` draw via the host-equal device shortlist (+ softmax-mass certificate). Those
    /// draws read only 176–240 bytes, except for uncertified open draws. Pre-trigger device picks
    /// advance the lazy grammar trigger detector. Requests with capture armed, an active grammar
    /// mask, or `top_k > 20` take the full logits row to the host sampler.
    fn next_token(
        &mut self,
        token: u32,
        sampler: &mut Sampler,
        sampler_vocab: usize,
    ) -> Result<u32, EngError> {
        let greedy_on_device =
            self.device.takes_tokens() && sampler.can_take_device_greedy(true, false);
        if greedy_on_device {
            self.begin();
            let picked = self.device.decode_token(token, self.pos, sampler_vocab);
            let picked = self.checked(picked)?;
            self.pos += 1;
            let accepted = sampler.accept_device_greedy(picked);
            self.checked(accepted)?;
            return Ok(picked);
        }
        if self.device.takes_shortlist()
            && !sampler.is_grammar_mask_active()
            && !sampler.has_logits_modifiers()
            && !sampler.wants_logprobs()
            && can_shortlist_sample(sampler)
        {
            self.begin();
            let decoded = self.device.decode_to_logits(token, self.pos);
            if decoded.is_err() {
                let _ = self.device.after_decode_sync();
            }
            self.checked(decoded)?;
            self.pos += 1;
            let picked = self.device.sample_from_logits(sampler, sampler_vocab);
            let picked = self.checked(picked)?;
            if sampler.is_constrained() {
                let observed = sampler.observe_external_token(picked);
                self.checked(observed)?;
            }
            return Ok(picked);
        }
        if self.device.takes_masked_shortlist() && sampler.can_shortlist_sample_masked(true) {
            let bitmask = sampler.next_grammar_bitmask();
            let bitmask = self.checked(bitmask)?;
            if let Some(mask) = bitmask
                && mask.vocab >= sampler_vocab
                && mask.has_any_allowed_in(sampler_vocab)
            {
                self.begin();
                let decoded = self.device.decode_to_logits(token, self.pos);
                if decoded.is_err() {
                    let _ = self.device.after_decode_sync();
                }
                self.checked(decoded)?;
                self.pos += 1;
                let picked = self
                    .device
                    .sample_from_logits_masked(sampler, &mask, sampler_vocab);
                let picked = self.checked(picked)?;
                let observed = sampler.observe_external_token(picked);
                self.checked(observed)?;
                return Ok(picked);
            }
        }
        let custom = self
            .device
            .custom_next_token(token, self.pos, sampler, sampler_vocab);
        if let Some(picked) = self.checked(custom)? {
            self.begin();
            self.pos += 1;
            return Ok(picked);
        }
        let logits = self.logits(token)?;
        let drawn = sample_logits(Self::OPERATION, &logits, sampler, sampler_vocab);
        self.checked(drawn)
    }

    fn fed(&self) -> usize {
        self.pos
    }

    fn enforces_output_constraints(&self) -> bool {
        self.device.enforces_output_constraints()
    }

    /// A new sequence: the running state returns to zeros and the cache rows stay, for a later
    /// request that returns to a kept state. After a failed step everything is cleared and no kept
    /// state matches any more.
    fn reset(&mut self) -> Result<(), EngError> {
        if self.failed {
            self.device.reset()?;
            self.generation += 1;
            self.failed = false;
        } else {
            let cleared = self.device.reset_running();
            self.checked(cleared)?;
        }
        self.pos = 0;
        Ok(())
    }

    fn apply_cassette_op(
        &mut self,
        op: &crate::family::step::cassette::CassetteSelectOp,
    ) -> crate::family::step::cassette::CassetteApplyOutcome {
        let outcome = self.device.apply_cassette_op(op);
        if outcome.invalidated {
            self.generation = self.generation.wrapping_add(1);
            self.pos = 0;
        }
        outcome
    }

    fn kept_bytes(&self) -> Option<u64> {
        Some(self.device.kept_bytes())
    }

    fn keep(&mut self) -> Result<Kept, EngError> {
        let kept = self.device.keep(self.pos);
        // Host-memory denial during a D2H snapshot leaves device state untouched.
        if !matches!(kept, Err(EngError::MemoryPlan(_))) {
            return self.checked(kept);
        }
        kept
    }

    fn put_back(&mut self, kept: &Kept) -> Result<(), EngError> {
        let put = self.device.put_back(kept);
        if !matches!(put, Err(EngError::MemoryPlan(_))) {
            self.checked(put)?;
        } else {
            put?;
        }
        self.pos = kept.rows;
        Ok(())
    }

    fn kept_generation(&self) -> u64 {
        self.generation
    }

    fn supports_full_snapshot(&self) -> bool {
        self.device.supports_full_snapshot()
    }

    fn warm_kept_from_snapshot(
        &mut self,
        snap: crate::family::step::snapshot::StateSnapshot,
    ) -> Result<Kept, EngError> {
        if self.keeps_full_state_in_ram() {
            Ok(snap.into_single_kept())
        } else {
            self.device.warm_kept_from_snapshot(&snap)
        }
    }

    fn export_snapshot(
        &mut self,
    ) -> Result<Option<crate::family::step::snapshot::StateSnapshot>, EngError> {
        self.device.export_snapshot(self.pos)
    }

    fn import_snapshot(
        &mut self,
        snap: &crate::family::step::snapshot::StateSnapshot,
    ) -> Result<(), EngError> {
        let res = self.device.import_snapshot(snap);
        if !matches!(res, Err(EngError::MemoryPlan(_))) {
            self.checked(res)?;
        } else {
            res?;
        }
        self.generation += 1;
        self.pos = snap.fed();
        self.failed = false;
        Ok(())
    }

    fn dormant_report(&self) -> Option<crate::sched::job::DormantReport> {
        self.device.dormant_report()
    }

    fn moe_heat_report(&self) -> Option<crate::family::mem::moe_heat::MoeHeatReport> {
        self.device.moe_heat_report()
    }

    fn moe_heat_counts(&self) -> Option<crate::family::mem::moe_heat::MoeHeatCountsSnapshot> {
        self.device.moe_heat_counts()
    }

    fn moe_evict_report(&self) -> Option<crate::family::mem::moe_evict::MoeEvictReport> {
        self.device.moe_evict_report()
    }

    fn numerical_terms(&self) -> Option<crate::family::execution_identity::NumericalTerms> {
        self.device.numerical_terms()
    }

    fn kv_dtype_label(&self) -> Option<String> {
        self.device.kv_dtype_label()
    }

    fn kv_transform(&self) -> crate::family::kv_format::KvTransformMeta {
        self.device.kv_transform()
    }

    fn resource_ledger_arc(&self) -> Option<Arc<ResourceLedger>> {
        Some(Arc::clone(&self.ledger))
    }

    fn bind_resource_ledger(&mut self, ledger: &Arc<ResourceLedger>) {
        if !Arc::ptr_eq(&self.ledger, ledger) {
            self.ledger.remove_owner_overlay(self.owner_id);
            let _ = self.expert_owner_guard.take();
            let new_owner = ledger.register_owner(ResourceOwnerKind::Engine, D::OPERATION);
            self.ledger = Arc::clone(ledger);
            self.owner_id = new_owner;
            self.owner_guard = StepperOwnerDropGuard {
                ledger: Arc::clone(ledger),
                owner: new_owner,
            };
            self.device
                .adopt_initial_ledger_for_owner(ledger, new_owner, false);
            self.expert_owner_guard = record_whole_stack_experts(&self.device, ledger, false);
        }
        self.device.bind_resource_ledger(ledger);
    }
}

#[cfg(test)]
mod tests {
    use std::cell::{Cell, RefCell};

    use super::*;
    use crate::family::mem::resource_ledger::ResourceCategory;
    use crate::family::sampler::{Sampler, SamplingParams};

    #[test]
    fn score_head_env_refuses_a_value_that_is_not_unicode() {
        use std::env::VarError;
        let error = read_score_head_env(Err(VarError::NotUnicode("invalid".into())))
            .expect_err("a value that is not Unicode is refused");
        let EngError::BadRequest(message) = error else {
            panic!("expected BadRequest, got {error:?}");
        };
        assert!(message.contains(SCORE_HEAD_PRECISION_ENV), "{message}");
        assert_eq!(
            read_score_head_env(Ok("f16".into())),
            Ok(Some("f16".into()))
        );
        assert_eq!(read_score_head_env(Err(VarError::NotPresent)), Ok(None));
    }

    #[derive(Default)]
    struct FakeDevice {
        takes_tokens: bool,
        takes_shortlist: bool,
        takes_masked_shortlist: bool,
        disable_output_constraints: bool,
        full_resets: usize,
        running_resets: usize,
        device_picks: usize,
        host_logits: usize,
        fail_keep: Cell<Option<EngError>>,
        fail_put_back: Option<EngError>,
        fail_feed: bool,
        fail_decode: bool,
        fail_reset_running: bool,
        fail_sample_token: bool,
        shortlist_decodes: usize,
        whole_stack_host_mapped_experts: Option<WholeStackExpertResidency>,
        accounting: crate::family::mem::accounting_report::AccountingSlot,
        bound_ledger: RefCell<Option<Arc<ResourceLedger>>>,
        admission: Option<VmmAdmission>,
        /// The rows this owner states for its device, and the backing generation it states them at.
        device_rows: Vec<(ResourceCategory, u64)>,
        backing_generation: u64,
    }

    impl DeviceStep for FakeDevice {
        const OPERATION: &'static str = "fake_device";

        fn enforces_output_constraints(&self) -> bool {
            !self.disable_output_constraints
        }

        fn feed_rows(&mut self, _tokens: &[u32], _pos: usize) -> Result<(), EngError> {
            if self.fail_feed {
                return Err(EngError::Backend {
                    operation: Self::OPERATION,
                    message: "injected feed error".into(),
                });
            }
            Ok(())
        }

        fn decode_to_logits(&mut self, _token: u32, _pos: usize) -> Result<(), EngError> {
            if self.fail_decode {
                return Err(EngError::Backend {
                    operation: Self::OPERATION,
                    message: "injected decode error".into(),
                });
            }
            self.shortlist_decodes += 1;
            Ok(())
        }

        fn logits(&mut self, _token: u32, _pos: usize) -> Result<Vec<f32>, EngError> {
            self.host_logits += 1;
            Ok(vec![0.0, 2.0, 1.0])
        }

        fn takes_tokens(&self) -> bool {
            self.takes_tokens
        }

        fn whole_stack_host_mapped_experts(&self) -> Option<WholeStackExpertResidency> {
            self.whole_stack_host_mapped_experts
        }

        fn accounting_slot(&self) -> Option<crate::family::mem::accounting_report::AccountingSlot> {
            Some(self.accounting.clone())
        }

        fn existing_resource_ledger(&self) -> Option<VmmAdmission> {
            self.admission.clone()
        }

        fn bind_accounting_ledger(&self, ledger: &Arc<ResourceLedger>) {
            *self.bound_ledger.borrow_mut() = Some(Arc::clone(ledger));
        }

        /// Publishes the way a production owner does: this device's rows plus the owner-stated
        /// non-device rows of the ledger the stepper bound.
        fn publish_accounting(&self) -> bool {
            let Some(ledger) = self.bound_ledger.borrow().clone() else {
                return false;
            };
            self.accounting.publish_backing_rows_with_ledger(
                self.backing_generation,
                &self.device_rows,
                Some(&ledger),
            )
        }

        fn decode_token(
            &mut self,
            _token: u32,
            _pos: usize,
            _sampler_vocab: usize,
        ) -> Result<u32, EngError> {
            self.device_picks += 1;
            Ok(1)
        }

        fn takes_shortlist(&self) -> bool {
            self.takes_shortlist
        }

        fn takes_masked_shortlist(&self) -> bool {
            self.takes_masked_shortlist
        }

        fn sample_from_logits_masked(
            &self,
            sampler: &mut Sampler,
            bitmask: &crate::tokenizer::lazy_grammar::LogitBitmask,
            sampler_vocab: usize,
        ) -> Result<u32, EngError> {
            let logits = [0.0_f32, 2.0, 1.0];
            let mut ranked: Vec<(u32, f32)> = logits
                .iter()
                .enumerate()
                .filter(|&(i, _)| bitmask.is_allowed(i as u32))
                .map(|(i, &v)| (i as u32, v))
                .collect();
            ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            if !sampler.is_greedy() && sampler.params().top_k() == 0 {
                let top = ranked.first().map(|&(_, v)| f64::from(v)).unwrap_or(0.0);
                let t = sampler.params().temperature();
                let mass: f64 = ranked
                    .iter()
                    .map(|&(_, l)| ((f64::from(l) - top) / t).exp())
                    .sum();
                sampler.sample_open_shortlist_masked(&ranked, sampler_vocab, mass, bitmask, || {
                    Ok(logits.to_vec())
                })
            } else {
                sampler.sample_shortlist_masked(&ranked, sampler_vocab)
            }
        }

        fn sample_from_logits(
            &self,
            sampler: &mut Sampler,
            sampler_vocab: usize,
        ) -> Result<u32, EngError> {
            if self.fail_sample_token {
                return Err(EngError::Backend {
                    operation: Self::OPERATION,
                    message: "injected sample_from_logits error".into(),
                });
            }
            let ranked = [(1u32, 2.0f32), (2, 1.0), (0, 0.0)];
            if sampler.open_draw_on_device() {
                let top = 2.0_f64;
                let t = sampler.params().temperature();
                let mass: f64 = ranked
                    .iter()
                    .map(|&(_, l)| ((f64::from(l) - top) / t).exp())
                    .sum();
                sampler
                    .sample_open_shortlist(&ranked, sampler_vocab, mass, || Ok(vec![0.0, 2.0, 1.0]))
            } else {
                sampler.sample_shortlist(&ranked, sampler_vocab)
            }
        }

        fn reset(&mut self) -> Result<(), EngError> {
            self.full_resets += 1;
            Ok(())
        }

        fn reset_running(&mut self) -> Result<(), EngError> {
            if self.fail_reset_running {
                self.fail_reset_running = false;
                return Err(EngError::Backend {
                    operation: Self::OPERATION,
                    message: "injected reset_running error".into(),
                });
            }
            self.running_resets += 1;
            Ok(())
        }

        fn kept_bytes(&self) -> u64 {
            16
        }

        fn keep(&self, rows: usize) -> Result<Kept, EngError> {
            if let Some(err) = self.fail_keep.take() {
                return Err(err);
            }
            Ok(Kept {
                rows,
                parts: vec![vec![0u8; 16]],
            })
        }

        fn put_back(&mut self, _kept: &Kept) -> Result<(), EngError> {
            if let Some(err) = self.fail_put_back.take() {
                return Err(err);
            }
            Ok(())
        }
    }

    #[test]
    fn memory_plan_on_keep_or_put_back_does_not_latch_failure() {
        let mut step = DeviceStepper::over(FakeDevice::default()).unwrap();
        step.feed_rows(&[1, 2, 3]).unwrap();
        assert_eq!(step.kept_generation(), 1);
        assert_eq!(step.fed(), 3);

        step.device
            .fail_keep
            .set(Some(EngError::MemoryPlan("oom".into())));
        assert!(matches!(step.keep(), Err(EngError::MemoryPlan(_))));
        step.reset().unwrap();
        assert_eq!(step.device().full_resets, 0);
        assert_eq!(step.device().running_resets, 1);
        assert_eq!(step.kept_generation(), 1);

        let kept = Kept {
            rows: 2,
            parts: vec![vec![0u8; 16]],
        };
        step.device.fail_put_back = Some(EngError::MemoryPlan("oom".into()));
        assert!(matches!(step.put_back(&kept), Err(EngError::MemoryPlan(_))));
        assert_eq!(step.fed(), 0);
        step.reset().unwrap();
        assert_eq!(step.device().full_resets, 0);
        assert_eq!(step.device().running_resets, 2);

        step.put_back(&kept).unwrap();
        assert_eq!(step.fed(), 2);
    }

    #[test]
    fn backend_errors_on_keep_put_back_and_reset_running_latch_full_reset() {
        let mut step = DeviceStepper::over(FakeDevice::default()).unwrap();
        step.feed_rows(&[1, 2]).unwrap();
        let gen0 = step.kept_generation();

        step.device.fail_keep.set(Some(EngError::Backend {
            operation: "fake_device",
            message: "d2h failed".into(),
        }));
        assert!(step.keep().is_err());
        step.reset().unwrap();
        assert_eq!(step.device().full_resets, 1);
        assert_eq!(step.kept_generation(), gen0 + 1);

        let kept = Kept {
            rows: 2,
            parts: vec![vec![0u8; 16]],
        };
        step.device.fail_put_back = Some(EngError::Backend {
            operation: "fake_device",
            message: "h2d failed".into(),
        });
        assert!(step.put_back(&kept).is_err());
        assert_eq!(step.fed(), 0);
        step.reset().unwrap();
        assert_eq!(step.device().full_resets, 2);
        assert_eq!(step.kept_generation(), gen0 + 2);

        step.device.fail_reset_running = true;
        assert!(step.reset().is_err());
        step.reset().unwrap();
        assert_eq!(step.device().full_resets, 3);
        assert_eq!(step.kept_generation(), gen0 + 3);
    }

    #[test]
    fn backend_failure_latches_full_reset_and_bumps_generation() {
        let mut step = DeviceStepper::over(FakeDevice {
            fail_feed: true,
            ..FakeDevice::default()
        })
        .unwrap();
        assert!(step.feed_rows(&[1]).is_err());
        let gen_before = step.kept_generation();
        step.reset().unwrap();
        assert_eq!(step.device().full_resets, 1);
        assert_eq!(step.kept_generation(), gen_before + 1);
        step.reset().unwrap();
        assert_eq!(step.device().full_resets, 1);
        assert_eq!(step.device().running_resets, 1);
    }

    #[test]
    fn next_token_uses_device_pick_only_after_first_margin_on_greedy_without_capture() {
        let mut step = DeviceStepper::over(FakeDevice {
            takes_tokens: true,
            ..FakeDevice::default()
        })
        .unwrap();
        let mut greedy = Sampler::greedy();
        assert_eq!(step.next_token(0, &mut greedy, 3).unwrap(), 1);
        assert_eq!(step.device().host_logits, 1);
        assert_eq!(step.device().device_picks, 0);

        assert_eq!(step.next_token(1, &mut greedy, 3).unwrap(), 1);
        assert_eq!(step.device().host_logits, 1);
        assert_eq!(step.device().device_picks, 1);

        let _cap = greedy.arm_capture(4);
        assert_eq!(step.next_token(1, &mut greedy, 3).unwrap(), 1);
        assert_eq!(step.device().host_logits, 2);
        assert_eq!(step.device().device_picks, 1);

        let mut sampled = Sampler::new(SamplingParams::new(0.8, 1.0, 0).unwrap(), 7);
        step.next_token(1, &mut sampled, 3).unwrap();
        step.next_token(1, &mut sampled, 3).unwrap();
        assert_eq!(step.device().device_picks, 1);
        assert_eq!(step.device().host_logits, 4);
    }

    #[test]
    fn shortlist_routes_bounded_and_open_sampling_and_falls_back_otherwise() {
        let mut step = DeviceStepper::over(FakeDevice {
            takes_shortlist: true,
            ..FakeDevice::default()
        })
        .unwrap();
        // Bounded top_k in 1..=20 takes shortlist even on token 0 (and latches margin).
        let mut bounded = Sampler::new(SamplingParams::new(0.8, 0.9, 20).unwrap(), 42);
        let mut bounded_ref = Sampler::new(SamplingParams::new(0.8, 0.9, 20).unwrap(), 42);
        let got = step.next_token(0, &mut bounded, 3).unwrap();
        let want = bounded_ref.sample(&[0.0, 2.0, 1.0]).unwrap();
        assert_eq!(got, want);
        assert_eq!(bounded.rng_state(), bounded_ref.rng_state());
        assert_eq!(bounded.first_top2_margin(), bounded_ref.first_top2_margin());
        assert_eq!(step.device().shortlist_decodes, 1);
        assert_eq!(step.device().host_logits, 0);

        // Open-vocabulary top_k == 0 takes shortlist + mass certificate even on token 0.
        let mut open = Sampler::new(SamplingParams::new(0.8, 0.95, 0).unwrap(), 7);
        let mut open_ref = Sampler::new(SamplingParams::new(0.8, 0.95, 0).unwrap(), 7);
        let got = step.next_token(1, &mut open, 3).unwrap();
        let want = open_ref.sample(&[0.0, 2.0, 1.0]).unwrap();
        assert_eq!(got, want);
        assert_eq!(open.rng_state(), open_ref.rng_state());
        assert_eq!(open.first_top2_margin(), open_ref.first_top2_margin());
        assert_eq!(step.device().shortlist_decodes, 2);
        assert_eq!(step.device().host_logits, 0);

        // top_k > 20 falls back to host logits.
        let mut wide = Sampler::new(SamplingParams::new(0.8, 0.95, 21).unwrap(), 7);
        step.next_token(1, &mut wide, 3).unwrap();
        assert_eq!(step.device().shortlist_decodes, 2);
        assert_eq!(step.device().host_logits, 1);

        // Armed capture falls back to host logits even when top_k <= 20.
        let mut captured = Sampler::new(SamplingParams::new(0.8, 0.9, 10).unwrap(), 7);
        let _cap = captured.arm_capture(4);
        step.next_token(1, &mut captured, 3).unwrap();
        assert_eq!(step.device().shortlist_decodes, 2);
        assert_eq!(step.device().host_logits, 2);

        // Error in decode_to_logits leaves fed unchanged and latches full reset.
        let pos_before = step.fed();
        step.device.fail_decode = true;
        assert!(step.next_token(1, &mut bounded, 3).is_err());
        assert_eq!(step.fed(), pos_before);
        step.device.fail_decode = false;
        let gen0 = step.kept_generation();
        step.reset().unwrap();
        assert_eq!(step.device().full_resets, 1);
        assert_eq!(step.kept_generation(), gen0 + 1);

        // Error in sample_from_logits advances fed (token was consumed) and latches full reset.
        step.device.fail_sample_token = true;
        assert!(step.next_token(1, &mut bounded, 3).is_err());
        assert_eq!(step.fed(), 1);
        let gen1 = step.kept_generation();
        step.reset().unwrap();
        assert_eq!(step.device().full_resets, 2);
        assert_eq!(step.kept_generation(), gen1 + 1);
    }

    #[test]
    fn device_stepper_routes_active_grammar_to_host_masking_and_tracks_pre_trigger_device_picks() {
        use crate::tokenizer::{
            AllowedTokenSet, GrammarPhase, LazyGrammarConfig, LazyGrammarController,
        };

        // FakeDevice returns logits [0.0, 2.0, 1.0] (argmax = 1) and decode_token() = 1.
        // Trigger = [1, 1]; once triggered, only token 0 is allowed (disallowing argmax token 1).
        let mut step = DeviceStepper::over(FakeDevice {
            takes_tokens: true,
            takes_shortlist: true,
            ..FakeDevice::default()
        })
        .unwrap();
        let cfg = LazyGrammarConfig::new(3, 2, vec![1, 1]);
        let ctrl =
            LazyGrammarController::new(cfg, AllowedTokenSet::new(vec![0], vec![])).into_boxed();
        let mut greedy = Sampler::greedy().with_lazy_grammar(ctrl);

        assert!(greedy.is_constrained());
        assert!(!greedy.is_grammar_mask_active());

        // Token 0: first_top2_margin is None -> host logits picks 1, advancing trigger KMP 0 -> 1.
        assert_eq!(step.next_token(0, &mut greedy, 3).unwrap(), 1);
        assert_eq!(step.device().host_logits, 1);
        assert_eq!(step.device().device_picks, 0);
        assert!(!greedy.is_grammar_mask_active());

        // Token 1: still pre-trigger -> runs greedy on device, picks 1, observe_external_token
        // completes trigger [1, 1] and activates grammar masking!
        assert_eq!(step.next_token(1, &mut greedy, 3).unwrap(), 1);
        assert_eq!(step.device().host_logits, 1);
        assert_eq!(step.device().device_picks, 1);
        assert!(greedy.is_grammar_mask_active());
        assert_eq!(greedy.grammar_phase(), Some(&GrammarPhase::Constrained));

        // Token 2: grammar mask is active -> must bypass device greedy and route to host logits,
        // masking disallowed tokens 1 and 2 so token 0 is picked despite having the lowest logit!
        assert_eq!(step.next_token(1, &mut greedy, 3).unwrap(), 0);
        assert_eq!(step.device().host_logits, 2);
        assert_eq!(step.device().device_picks, 1);

        // Non-greedy shortlist path: pre-trigger uses device shortlist and tracks emitted token;
        // once active, bypasses shortlist and routes to host masking.
        let shortlist_cfg = LazyGrammarConfig::new(3, 2, vec![1]);
        let shortlist_ctrl =
            LazyGrammarController::new(shortlist_cfg, AllowedTokenSet::new(vec![0], vec![]))
                .into_boxed();
        let mut bounded = Sampler::new(SamplingParams::new(0.8, 0.9, 1).unwrap(), 7)
            .with_lazy_grammar(shortlist_ctrl);
        // top_k = 1 always picks top token 1 on the shortlist, firing trigger [1]!
        assert_eq!(step.next_token(0, &mut bounded, 3).unwrap(), 1);
        assert_eq!(step.device().shortlist_decodes, 1);
        assert_eq!(step.device().host_logits, 2);
        assert!(bounded.is_grammar_mask_active());

        // Next step bypasses shortlist and routes to host logits where only token 0 is allowed.
        assert_eq!(step.next_token(1, &mut bounded, 3).unwrap(), 0);
        assert_eq!(step.device().shortlist_decodes, 1);
        assert_eq!(step.device().host_logits, 3);
    }

    #[test]
    fn next_token_routes_active_grammar_through_masked_device_shortlist_after_first_margin() {
        use crate::tokenizer::{
            AllowedTokenSet, GrammarPhase, LazyGrammarConfig, LazyGrammarController,
        };

        let mut step = DeviceStepper::over(FakeDevice {
            takes_tokens: true,
            takes_shortlist: true,
            takes_masked_shortlist: true,
            ..FakeDevice::default()
        })
        .unwrap();

        // Always-constrained greedy: token 0 runs on host to latch unmasked first_top2_margin,
        // token 1+ routes through masked device shortlist (zero extra host_logits) and advances
        // grammar state via observe_external_token (emitting close token 0 -> Finished -> EOS 2).
        let cfg = LazyGrammarConfig::new(3, 2, vec![]);
        let ctrl =
            LazyGrammarController::new(cfg, AllowedTokenSet::new(vec![0], vec![0])).into_boxed();
        let mut greedy = Sampler::greedy().with_lazy_grammar(ctrl);

        // Token 0: margin unlatched -> host logits picks 0 (only allowed), latches margin, transitions to Finished.
        assert_eq!(step.next_token(0, &mut greedy, 3).unwrap(), 0);
        assert_eq!(step.device().host_logits, 1);
        assert_eq!(step.device().shortlist_decodes, 0);
        assert_eq!(greedy.grammar_phase(), Some(&GrammarPhase::Finished));

        // Token 1: margin latched & grammar active (Finished forces EOS=2) -> masked device shortlist!
        assert_eq!(step.next_token(0, &mut greedy, 3).unwrap(), 2);
        assert_eq!(step.device().host_logits, 1);
        assert_eq!(step.device().shortlist_decodes, 1);

        // Pre-trigger -> active transition with non-greedy top_k = 0 (open draw):
        let open_cfg = LazyGrammarConfig::new(3, 2, vec![1]);
        let open_ctrl = LazyGrammarController::new(open_cfg, AllowedTokenSet::new(vec![0], vec![]))
            .into_boxed();
        let mut open = Sampler::new(SamplingParams::new(0.8, 0.95, 0).unwrap(), 9)
            .with_lazy_grammar(open_ctrl);
        // Trigger fires on host/shortlist token 0; force margin latch first by stepping once.
        let tok0 = step.next_token(0, &mut open, 3).unwrap();
        let host_before = step.device().host_logits;
        let short_before = step.device().shortlist_decodes;
        if tok0 == 1 {
            assert!(open.is_grammar_mask_active());
            assert_eq!(step.next_token(1, &mut open, 3).unwrap(), 0);
            assert_eq!(step.device().host_logits, host_before);
            assert_eq!(step.device().shortlist_decodes, short_before + 1);
        }

        // Narrower grammar bitmask (mask.vocab = 2 < sampler_vocab = 3) must fall back cleanly to host.
        let narrow_cfg = LazyGrammarConfig::new(2, 1, vec![]);
        let narrow_ctrl =
            LazyGrammarController::new(narrow_cfg, AllowedTokenSet::new(vec![0], vec![]))
                .into_boxed();
        let mut narrow = Sampler::greedy().with_lazy_grammar(narrow_ctrl);
        // Latch margin on token 0 via host.
        assert_eq!(step.next_token(0, &mut narrow, 3).unwrap(), 0);
        let host_after_0 = step.device().host_logits;
        let short_after_0 = step.device().shortlist_decodes;
        // Token 1 has mask.vocab = 2 < sampler_vocab = 3 -> must fall back to host, never error.
        assert_eq!(step.next_token(0, &mut narrow, 3).unwrap(), 0);
        assert_eq!(step.device().host_logits, host_after_0 + 1);
        assert_eq!(step.device().shortlist_decodes, short_after_0);
    }

    struct KeyedFakeDevice {
        key: String,
        bounds: Option<(u64, u64, u64)>,
    }
    impl DeviceStep for KeyedFakeDevice {
        const OPERATION: &'static str = "keyed_fake";
        fn feed_rows(&mut self, _tokens: &[u32], _pos: usize) -> Result<(), EngError> {
            Ok(())
        }
        fn takes_tokens(&self) -> bool {
            false
        }
        fn decode_token(
            &mut self,
            _token: u32,
            _pos: usize,
            _sampler_vocab: usize,
        ) -> Result<u32, EngError> {
            Ok(0)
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
        fn device_memory_bounds(&self) -> Option<(u64, u64, u64)> {
            self.bounds
        }
        fn device_ledger_key(&self) -> Option<String> {
            Some(self.key.clone())
        }
    }

    #[test]
    fn wrong_worker_grant_fails_stepper_construction() {
        use crate::family::mem::resource_ledger::{PhysicalMemoryDomain, ResourceCategory};
        use crate::family::mem::{HOST_LEDGER_VAR, HOST_LEDGER_WORKER_GRANT_ENV, HostLedger};
        // The subprocess detects the real host topology; this fixture requires separate GPU pools.
        if crate::family::mem::unified::is_integrated_uma_host() {
            eprintln!("wrong_worker_grant_fails_stepper_construction: skipped on unified memory");
            return;
        }
        let a = "cuda:pci:0000:01:00.0";
        let b = "cuda:pci:0000:02:00.0";
        let device = PhysicalMemoryDomain::DiscreteDevice;
        let capacity = 4 << 30;
        if let Some(spec) = HostLedger::worker_grant_from_env().unwrap() {
            assert_eq!(spec.device_key.as_deref(), Some(a));
            let make = |key: &str| {
                DeviceStepper::over(KeyedFakeDevice {
                    key: key.to_owned(),
                    bounds: Some((capacity, capacity, 0)),
                })
            };
            let host = ResourceLedger::host_arc();
            assert!(host.has_cross_process_ledger());
            assert!(
                matches!(make(b), Err(EngError::MemoryPlan(message)) if message.contains("worker grant device"))
            );
            // A caller-supplied ledger must not convert the same rejection into success.
            for key in [a, b] {
                let wrong = KeyedFakeDevice {
                    key: key.into(),
                    bounds: Some((capacity, capacity, 0)),
                };
                assert!(
                    DeviceStepper::over_with_ledger_opt(wrong, Some(Arc::clone(&host))).is_err()
                );
            }
            let step = make(a).unwrap();
            assert!(step.ledger.has_cross_process_ledger());
            assert_eq!(step.ledger.domain_capacity(device), capacity);
            return;
        }

        // Isolate the grant environment from other libtest threads.
        let dir = tempfile::tempdir().unwrap();
        let parent = Arc::new(ResourceLedger::discrete(capacity, capacity));
        parent
            .attach_host_ledger(dir.path().into(), Some(a.into()), None)
            .unwrap();
        let peer = ResourceLedger::discrete(capacity, capacity);
        peer.attach_host_ledger(dir.path().into(), Some(b.into()), None)
            .unwrap();
        let owner = parent.register_owner(ResourceOwnerKind::Engine, "parent");
        let grant = parent
            .try_reserve_and_issue_worker_grant(
                owner,
                &[(device, ResourceCategory::DenseWeights, 1 << 30)],
                Some(a.into()),
                false,
                1,
            )
            .unwrap();
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "family::step::stepper::tests::wrong_worker_grant_fails_stepper_construction",
                "--test-threads=1",
                "--nocapture",
            ])
            .env_remove(HOST_LEDGER_VAR)
            .env(HOST_LEDGER_WORKER_GRANT_ENV, grant.encoded_env().unwrap())
            .output()
            .unwrap();
        assert!(
            output.status.success()
                && String::from_utf8_lossy(&output.stdout).contains("1 passed;"),
            "child: {} {}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        assert_eq!(peer.domain_headroom(device), capacity);
    }

    #[test]
    fn shared_device_steppers_share_ledger_serialize_concurrent_reserves_and_clean_on_drop() {
        use crate::family::mem::resource_ledger::{PhysicalMemoryDomain, ResourceCategory};
        // Unprobed device_memory_bounds == None stays fail-closed (0 device capacity).
        let unprobed = DeviceStepper::over(FakeDevice::default()).unwrap();
        let unprobed_ledger = unprobed.resource_ledger_arc().unwrap();
        assert_eq!(
            unprobed_ledger.domain_capacity(PhysicalMemoryDomain::DiscreteDevice),
            0
        );
        assert_eq!(
            unprobed_ledger.domain_headroom(PhysicalMemoryDomain::DiscreteDevice),
            0
        );
        drop(unprobed);

        const GIB: u64 = 1 << 30;
        let shared_key = format!("cuda:pci:0000:fc:{:02x}.0", std::process::id() & 0xff);
        let shared_backing = Arc::new(ResourceLedger::discrete(10 * GIB, 16 * GIB));
        let (s1, new1) = ResourceLedger::shared_or_insert_for_device(&shared_key, || {
            Ok(Arc::clone(&shared_backing))
        })
        .unwrap();
        assert!(new1);
        let step1 = DeviceStepper::over(KeyedFakeDevice {
            key: shared_key.clone(),
            bounds: Some((10 * GIB, 10 * GIB, 0)),
        })
        .unwrap();
        let step2 = DeviceStepper::over(KeyedFakeDevice {
            key: shared_key.clone(),
            bounds: Some((10 * GIB, 10 * GIB, 0)),
        })
        .unwrap();
        let l1 = step1.resource_ledger_arc().unwrap();
        let l2 = step2.resource_ledger_arc().unwrap();
        assert!(Arc::ptr_eq(&s1, &l1));
        assert!(Arc::ptr_eq(&l1, &l2));
        assert_ne!(step1.ledger_owner_id(), step2.ledger_owner_id());

        let ow1 = step1.ledger_owner_id();
        let ow2 = step2.ledger_owner_id();
        let winners = std::thread::scope(|scope| {
            let la = Arc::clone(&l1);
            let lb = Arc::clone(&l2);
            let t1 = scope.spawn(move || {
                la.try_reserve(
                    ow1,
                    PhysicalMemoryDomain::DiscreteDevice,
                    ResourceCategory::DenseWeights,
                    6 * GIB,
                )
            });
            let t2 = scope.spawn(move || {
                lb.try_reserve(
                    ow2,
                    PhysicalMemoryDomain::DiscreteDevice,
                    ResourceCategory::DenseWeights,
                    6 * GIB,
                )
            });
            let mut wins = Vec::new();
            for r in [t1.join().unwrap(), t2.join().unwrap()]
                .into_iter()
                .flatten()
            {
                wins.push(r);
            }
            wins
        });
        assert_eq!(winners.len(), 1);
        assert_eq!(
            l1.domain_headroom(PhysicalMemoryDomain::DiscreteDevice),
            4 * GIB
        );
        drop(winners);
        assert_eq!(
            l1.domain_headroom(PhysicalMemoryDomain::DiscreteDevice),
            10 * GIB
        );
        drop(step1);
        drop(step2);
    }

    #[test]
    fn device_stepper_delegates_enforces_output_constraints_and_honors_modifiers() {
        let mut step = DeviceStepper::over(FakeDevice {
            takes_tokens: true,
            disable_output_constraints: true,
            ..FakeDevice::default()
        })
        .unwrap();
        assert!(!step.enforces_output_constraints());
        step.device_mut().disable_output_constraints = false;
        assert!(step.enforces_output_constraints());

        // Latch margin on a greedy host step, then confirm modifiers and logprobs stand down
        // from device greedy picks so FakeDevice::logits runs instead of decode_token.
        let mut biased = Sampler::greedy().with_logit_bias(vec![(0, 10.0)]).unwrap();
        biased.sample(&[0.0, 2.0, 1.0]).unwrap();
        assert_eq!(step.next_token(0, &mut biased, 3).unwrap(), 0);
        assert_eq!(step.device().host_logits, 1);
        assert_eq!(step.device().device_picks, 0);

        let mut with_lp = Sampler::greedy().with_logprobs(Some(1)).unwrap();
        with_lp.sample(&[0.0, 2.0, 1.0]).unwrap();
        assert_eq!(with_lp.take_logprobs().len(), 1);
        assert_eq!(step.next_token(0, &mut with_lp, 3).unwrap(), 1);
        assert_eq!(step.device().host_logits, 2);
        assert_eq!(step.device().device_picks, 0);
        assert_eq!(with_lp.take_logprobs().len(), 1);
    }

    #[test]
    fn select_largest_scratch_index_picks_widest_idle_buffer() {
        assert_eq!(select_largest_scratch_index(&[]), None);
        // Qwen3.6 LoopStep: part=64 MiB, gu=4 MiB, proj=48 MiB -> selects part (0).
        assert_eq!(
            select_largest_scratch_index(&[64 << 20, 4 << 20, 48 << 20]),
            Some(0)
        );
        // Wide dense FFN LoopStep: part=64 MiB, gu=96 MiB, proj=48 MiB -> selects gu (1).
        assert_eq!(
            select_largest_scratch_index(&[64 << 20, 96 << 20, 48 << 20]),
            Some(1)
        );
        // Ties prefer the earliest candidate deterministically.
        assert_eq!(
            select_largest_scratch_index(&[64 << 20, 64 << 20, 32 << 20]),
            Some(0)
        );
    }

    #[test]
    fn score_head_policy_resolves_capability_defaults_explicit_overrides_and_refuses_malformed() {
        use crate::capability::effective::Origin;

        // Unset auto-enables GemmQ only on independently qualified sm_86; other CCs stay Matvec.
        let sm86 = resolve_score_head_policy(None, Some((8, 6))).expect("sm86 auto");
        assert_eq!(
            sm86,
            ResolvedScoreHeadPolicy {
                mode: ScoreHeadPrecision::GemmQ,
                origin: Origin::Default,
            }
        );
        for cc in [Some((8, 9)), Some((8, 0)), Some((7, 5)), None] {
            let got = resolve_score_head_policy(None, cc).expect("non-sm86 auto");
            assert_eq!(
                got,
                ResolvedScoreHeadPolicy {
                    mode: ScoreHeadPrecision::Matvec,
                    origin: Origin::Default,
                },
                "cc={cc:?} must stay on Matvec until independently qualified"
            );
        }

        // Explicit opt-in and rollback tokens.
        for raw in ["gemm_q", "Q8", " 1 "] {
            let got = resolve_score_head_policy(Some(raw), Some((8, 9))).expect("opt-in sm89");
            assert_eq!(got.mode, ScoreHeadPrecision::GemmQ);
            assert_eq!(got.origin, Origin::Environment);
        }
        for raw in ["gemm_dq", "FP16", "dq"] {
            let got = resolve_score_head_policy(Some(raw), Some((7, 5))).expect("gemm_dq");
            assert_eq!(got.mode, ScoreHeadPrecision::GemmDq);
            assert_eq!(got.origin, Origin::Environment);
        }
        for raw in ["matvec", "0", "OFF"] {
            let got = resolve_score_head_policy(Some(raw), Some((8, 6))).expect("rollback");
            assert_eq!(got.mode, ScoreHeadPrecision::Matvec);
            assert_eq!(got.origin, Origin::Environment);
        }

        // Explicit gemm_q on pre-Ampere hardware is refused rather than silently downgraded.
        assert!(resolve_score_head_policy(Some("gemm_q"), Some((7, 5))).is_err());

        // Malformed values are explicitly refused.
        for bad in ["", "   ", "fp8", "auto", "true"] {
            assert!(
                resolve_score_head_policy(Some(bad), Some((8, 6))).is_err(),
                "malformed {bad:?} must be refused"
            );
        }

        // EffectiveSetting surfaces into shared numerical_policy_from_system_engine automatically.
        let engine_json = serde_json::json!({
            "settings": [{
                "key": "score_head_precision",
                "value": ScoreHeadPrecision::GemmDq.label(),
                "origin": "environment"
            }]
        });
        let policy = crate::eval::provenance::numerical_policy_from_system_engine(&engine_json);
        assert_eq!(policy["score_head_precision"], "gemm_dq");
    }

    #[test]
    fn fit_max_tile_rows_avoids_power_of_two_cliff() {
        // 16 MiB scratch at vocab=262_144 (1 MiB/row), d=2560 -> b=15 > 8 (and 8 MiB -> b=7 > 4).
        let row_bytes = 2560 * 4;
        let q8_row = (2560 / 32) * 36;
        let logits_row = 262_144 * 4;
        let compact = 64 * 60;
        let b16 = fit_max_tile_rows(64, |cand| {
            compact + cand * (row_bytes + q8_row + logits_row) <= (16usize << 20)
        });
        assert_eq!(b16, 15);
        let b8 = fit_max_tile_rows(64, |cand| {
            compact + cand * (row_bytes + q8_row + logits_row) <= (8usize << 20)
        });
        assert_eq!(b8, 7);
        assert_eq!(fit_max_tile_rows(0, |_| true), 0);
        assert_eq!(fit_max_tile_rows(16, |_| false), 0);
        assert_eq!(fit_max_tile_rows(16, |_| true), 16);
    }

    #[test]
    fn score_compact_chunks_validates_before_mutating_and_dispatches_tails() {
        let mut touched = 0usize;
        // Out-of-range selected token in a later chunk must fail BEFORE mutating chunk 0.
        let err = score_compact_chunks(
            &mut touched,
            &[1, 2, 3, 4],
            &[0, 1, 2, 99],
            16,
            2,
            |t, _, _| {
                *t += 1;
                unreachable!("must not run single_row on invalid selected")
            },
            |t, _, _| {
                *t += 1;
                unreachable!("must not run batch_chunk on invalid selected")
            },
        )
        .expect_err("out-of-range selected token must be rejected upfront");
        assert_eq!(touched, 0);
        assert!(err.describe().contains("outside the sampler vocabulary"));

        // Length mismatch rejected upfront even when piece <= 1 or inputs.len() < 2.
        assert!(
            score_compact_chunks(
                &mut touched,
                &[1],
                &[0, 1],
                16,
                2,
                |_, _, _| unreachable!(),
                |_, _, _| unreachable!()
            )
            .is_err()
        );
        assert!(
            score_compact_chunks(
                &mut touched,
                &[1, 2],
                &[0],
                16,
                1,
                |_, _, _| unreachable!(),
                |_, _, _| unreachable!()
            )
            .is_err()
        );

        // Piece <= 1 or len < 2 with equal lengths returns Ok(None) so caller falls back serially.
        assert!(
            score_compact_chunks(
                &mut touched,
                &[1],
                &[0],
                16,
                4,
                |_, _, _| unreachable!(),
                |_, _, _| unreachable!()
            )
            .unwrap()
            .is_none()
        );

        // Multi-chunk with 1-row tail routes chunk [0..2), [2..4) to batch and [4] to single_row.
        let mut events = Vec::new();
        let make_row = |t: u32| CompactRow {
            selected_logprob: -(t as f64),
            entropy: 0.5,
            argmax: t,
            runner_up: t + 1,
            margin: 0.1,
            top: Vec::new(),
        };
        let rows = score_compact_chunks(
            &mut events,
            &[10, 11, 12, 13, 14],
            &[0, 1, 2, 3, 4],
            16,
            2,
            |ev, t, s| {
                ev.push(format!("single:{t}:{s}"));
                Ok(make_row(t))
            },
            |ev, ic, sc| {
                ev.push(format!("batch:{ic:?}:{sc:?}"));
                Ok(ic.iter().copied().map(make_row).collect())
            },
        )
        .expect("chunks ok")
        .expect("batched result");
        assert_eq!(rows.len(), 5);
        assert_eq!(
            events,
            vec![
                "batch:[10, 11]:[0, 1]",
                "batch:[12, 13]:[2, 3]",
                "single:14:4"
            ]
        );
    }

    #[test]
    fn check_compact_batch_bounds_rejects_empty_span_and_oob_token() {
        assert!(check_compact_batch_bounds("bolt", 0, 16, 100, &[]).is_err());
        assert!(check_compact_batch_bounds("bolt", 15, 16, 100, &[1, 2]).is_err());
        assert!(check_compact_batch_bounds("bolt", 0, 16, 100, &[1, 100]).is_err());
        check_compact_batch_bounds("bolt", 14, 16, 100, &[0, 99]).expect("in bounds");
    }

    #[test]
    fn prebound_steppers_only_adopt_experts_covered_by_their_snapshot() {
        let ledger = Arc::new(ResourceLedger::discrete_with_device_snapshot(12, 8, 0, 0));
        let device = |snapshot_covers_experts| FakeDevice {
            admission: Some(VmmAdmission {
                ledger: Arc::clone(&ledger),
                snapshot_covers_experts,
            }),
            whole_stack_host_mapped_experts: Some(WholeStackExpertResidency {
                logical_bytes: 2,
                resident_device_bytes: 2,
                host_mapped_bytes: 0,
            }),
            ..Default::default()
        };
        let free = || ledger.domain_headroom(ledger.canonical_device_domain());
        let wrong = Arc::new(ResourceLedger::discrete(12, 0));
        assert!(DeviceStepper::over_with_ledger_opt(device(true), Some(wrong)).is_err());
        let first = DeviceStepper::over(device(true)).unwrap();
        assert_eq!(free(), 8);
        let second =
            DeviceStepper::over_with_ledger_opt(device(false), Some(Arc::clone(&ledger))).unwrap();
        assert_eq!(free(), 6);
        drop(first);
        assert_eq!(free(), 8);
        drop(second);
        assert_eq!(free(), 10);
    }

    #[test]
    fn whole_stack_host_mapped_experts_record_owner_scoped_device_and_host_rows() {
        use crate::family::mem::resource_ledger::{PhysicalMemoryDomain, ResourceCategory};
        const GIB: u64 = 1 << 30;
        let ledger = Arc::new(ResourceLedger::discrete(10 * GIB, 16 * GIB));
        let residency = WholeStackExpertResidency {
            logical_bytes: 3 * GIB,
            resident_device_bytes: GIB,
            host_mapped_bytes: 2 * GIB,
        };
        let mut step = DeviceStepper::over_with_ledger_opt(
            FakeDevice {
                whole_stack_host_mapped_experts: Some(residency),
                ..Default::default()
            },
            Some(Arc::clone(&ledger)),
        )
        .unwrap();
        let snap = ledger.snapshot();
        let dev = snap.category(
            PhysicalMemoryDomain::DiscreteDevice,
            ResourceCategory::ExpertWeights,
        );
        assert_eq!(dev.backed_bytes, GIB);
        assert_eq!(dev.occupied_bytes, GIB);
        assert_eq!(dev.live_bytes, GIB);
        let host = snap.category(
            PhysicalMemoryDomain::HostRam,
            ResourceCategory::ExpertWeights,
        );
        assert_eq!(host.backed_bytes, 2 * GIB);
        assert_eq!(host.occupied_bytes, 2 * GIB);
        assert_eq!(host.live_bytes, 2 * GIB);
        assert_eq!(host.pinned_bytes, 2 * GIB);
        let accounting = step.device().accounting.clone();
        assert!(
            accounting.take_dirty(),
            "initial overlay recording must invalidate an earlier report"
        );
        accounting.set_worker_instance("whole-stack-test");
        assert!(accounting.take_dirty());
        let rebound = Arc::new(ResourceLedger::discrete(10 * GIB, 16 * GIB));
        TokenStepper::bind_resource_ledger(&mut step, &rebound);
        assert!(
            accounting.take_dirty(),
            "a ledger change must republish even at the same device generation"
        );
        let old = ledger.snapshot();
        assert_eq!(
            old.category(
                PhysicalMemoryDomain::HostRam,
                ResourceCategory::ExpertWeights
            )
            .backed_bytes,
            0
        );
        let new = rebound.snapshot();
        assert_eq!(
            new.category(
                PhysicalMemoryDomain::DiscreteDevice,
                ResourceCategory::ExpertWeights
            )
            .backed_bytes,
            GIB
        );
        assert_eq!(
            new.category(
                PhysicalMemoryDomain::HostRam,
                ResourceCategory::ExpertWeights
            )
            .backed_bytes,
            2 * GIB
        );
        drop(step);
        let after = rebound.snapshot();
        assert_eq!(
            after
                .category(
                    PhysicalMemoryDomain::DiscreteDevice,
                    ResourceCategory::ExpertWeights
                )
                .backed_bytes,
            0
        );
        assert_eq!(
            after
                .category(
                    PhysicalMemoryDomain::HostRam,
                    ResourceCategory::ExpertWeights
                )
                .backed_bytes,
            0
        );
    }

    #[test]
    fn on_turn_end_publishes_the_host_ram_expert_row_across_rebind_and_drop() {
        use crate::family::mem::resource_ledger::PhysicalMemoryDomain;
        const GIB: u64 = 1 << 30;
        let experts = ResourceCategory::ExpertWeights;
        let (device_domain, host_domain) = (
            PhysicalMemoryDomain::DiscreteDevice,
            PhysicalMemoryDomain::HostRam,
        );
        let ledger = Arc::new(ResourceLedger::discrete(10 * GIB, 16 * GIB));
        let device = FakeDevice {
            whole_stack_host_mapped_experts: Some(WholeStackExpertResidency {
                logical_bytes: 3 * GIB,
                resident_device_bytes: GIB,
                host_mapped_bytes: 2 * GIB,
            }),
            device_rows: vec![(ResourceCategory::ExpertWeights, GIB)],
            backing_generation: 7,
            ..Default::default()
        };
        let slot = device.accounting.clone();
        let mut step =
            DeviceStepper::over_with_ledger_opt(device, Some(Arc::clone(&ledger))).unwrap();
        TokenStepper::on_turn_end(&mut step, false);
        assert!(
            slot.latest().is_none(),
            "an unnamed worker publishes nothing"
        );
        slot.set_worker_instance("whole-stack-test");
        TokenStepper::on_turn_end(&mut step, false);
        let first = slot
            .latest()
            .expect("the turn boundary publishes the owner path");
        let device_row = first
            .row(device_domain, experts)
            .expect("the device occupancy row");
        let host_row = first
            .row(host_domain, experts)
            .expect("the same-generation HostRam row");
        assert_eq!(
            device_row.backed_bytes,
            ledger
                .snapshot()
                .category(device_domain, experts)
                .occupied_bytes,
            "the fixture's device row agrees with the ledger's device occupancy"
        );
        assert_eq!(
            (
                host_row.backed_bytes,
                host_row.occupied_bytes,
                host_row.live_bytes
            ),
            (2 * GIB, Some(2 * GIB), Some(2 * GIB))
        );
        assert_eq!(
            first
                .categories
                .iter()
                .filter(|row| row.category == experts)
                .count(),
            2,
            "one device row and one host row"
        );
        assert_eq!(slot.published_generation(), Some(7));
        TokenStepper::on_turn_end(&mut step, false);
        assert_eq!(
            slot.latest().expect("published").snapshot_sequence,
            first.snapshot_sequence,
            "an unchanged owner does not republish"
        );
        let rebound = Arc::new(ResourceLedger::discrete(10 * GIB, 16 * GIB));
        TokenStepper::bind_resource_ledger(&mut step, &rebound);
        assert_eq!(
            ledger
                .snapshot()
                .category(host_domain, experts)
                .backed_bytes,
            0,
            "the ledger bound before the rebind no longer carries the overlay"
        );
        TokenStepper::on_turn_end(&mut step, false);
        let republished = slot.latest().expect("a rebind republishes");
        assert_eq!(
            republished.snapshot_sequence,
            first.snapshot_sequence + 1,
            "a rebind republishes once"
        );
        assert_eq!(
            republished.allocation_generation, first.allocation_generation,
            "at the same device generation"
        );
        assert_eq!(slot.published_generation(), Some(7));
        assert_eq!(
            republished
                .row(host_domain, experts)
                .expect("the host row follows the ledger now bound")
                .backed_bytes,
            2 * GIB
        );
        assert_eq!(
            republished
                .row(device_domain, experts)
                .expect("the device row")
                .backed_bytes,
            GIB
        );
        // No owner states this boundary: the stepper is gone, and production withdraws its slot
        // at lifecycle end. The boundary is stated by hand to show that a publisher reading the
        // ledger alone finds no overlay to restate.
        drop(step);
        slot.mark_dirty();
        assert!(slot.publish_backing_rows_with_ledger(
            7,
            &[(ResourceCategory::ExpertWeights, GIB)],
            Some(&rebound)
        ));
        assert!(
            slot.latest()
                .expect("published")
                .row(host_domain, experts)
                .is_none(),
            "a boundary stated without the owner carries no host row"
        );
    }

    #[test]
    fn whole_stack_routed_expert_residency_sums_each_unique_stack_once() {
        use crate::family::step::moe;
        use crate::family::step::recipe::{Forward, Layer, Mixer, Site};
        let routed = |block: usize| {
            let name = |suffix: &str| format!("blk.{block}.{suffix}");
            Layer {
                norms: [None, None],
                site: Site::Plain,
                mixer: Mixer::Attend {
                    scoring: crate::family::step::attend::Scoring::Rotary {
                        norms: true,
                        stem: name(""),
                        gate: None,
                        sinks: None,
                    },
                    slot: 0,
                },
                forward: Forward::Routed(moe::Names {
                    router: name("ffn_gate_inp.weight"),
                    rule: moe::Router::SoftmaxOnly,
                    stacks: [
                        name("ffn_gate_exps.weight"),
                        name("ffn_up_exps.weight"),
                        name("ffn_down_exps.weight"),
                    ],
                    shared: [
                        name("ffn_gate_shexp.weight"),
                        name("ffn_up_shexp.weight"),
                        name("ffn_down_shexp.weight"),
                    ],
                }),
            }
        };
        let vec = |name: &str| -> (u64, u64, u64) {
            match name {
                "blk.0.ffn_gate_exps.weight" => (10, 4, 6),
                "blk.0.ffn_up_exps.weight" => (11, 5, 6),
                "blk.0.ffn_down_exps.weight" => (12, 6, 6),
                "blk.1.ffn_gate_exps.weight" => (20, 20, 0),
                "blk.1.ffn_up_exps.weight" => (21, 21, 0),
                "blk.1.ffn_down_exps.weight" => (22, 22, 0),
                other => panic!("unexpected stack {other}"),
            }
        };
        let total =
            whole_stack_routed_expert_residency(&[routed(0), routed(1), routed(0)], |name| {
                Ok(vec(name))
            })
            .unwrap();
        assert_eq!(
            total,
            WholeStackExpertResidency {
                logical_bytes: 10 + 11 + 12 + 20 + 21 + 22,
                resident_device_bytes: 4 + 5 + 6 + 20 + 21 + 22,
                host_mapped_bytes: 6 + 6 + 6,
            }
        );
    }

    #[test]
    fn whole_stack_routed_expert_residency_covers_routed_ungated() {
        use crate::family::step::recipe::{Forward, Layer, Mixer, Site};
        let ungated = |blk: usize| Layer {
            norms: [None, Some(format!("blk.{blk}.attn_norm.weight"))],
            site: Site::Plain,
            mixer: Mixer::None,
            forward: Forward::RoutedUngated {
                router: format!("blk.{blk}.ffn_gate_inp.weight"),
                bias: Some(format!("blk.{blk}.exp_probs_b.bias")),
                stacks: [
                    format!("blk.{blk}.ffn_up_exps.weight"),
                    format!("blk.{blk}.ffn_down_exps.weight"),
                ],
                shared: None,
            },
        };
        let total =
            whole_stack_routed_expert_residency(&[ungated(2), ungated(5), ungated(2)], |name| {
                Ok(match name {
                    "blk.2.ffn_up_exps.weight" => (30, 10, 20),
                    "blk.2.ffn_down_exps.weight" => (40, 15, 25),
                    "blk.5.ffn_up_exps.weight" => (50, 50, 0),
                    "blk.5.ffn_down_exps.weight" => (60, 60, 0),
                    other => panic!("unexpected stack {other}"),
                })
            })
            .unwrap();
        assert_eq!(
            total,
            WholeStackExpertResidency {
                logical_bytes: 30 + 40 + 50 + 60,
                resident_device_bytes: 10 + 15 + 50 + 60,
                host_mapped_bytes: 20 + 25,
            }
        );
    }

    #[test]
    fn whole_stack_experts_guard_refuses_mixed_tiered_and_host_mapped_paths() {
        assert!(ensure_whole_stack_experts_exclusive("test", false, 0).is_ok());
        assert!(ensure_whole_stack_experts_exclusive("test", true, 0).is_ok());
        assert!(ensure_whole_stack_experts_exclusive("test", false, 4096).is_ok());
        let Err(EngError::MemoryPlan(message)) =
            ensure_whole_stack_experts_exclusive("test", true, 4096)
        else {
            panic!("tiered + host-mapped must be refused");
        };
        assert!(message.contains("tiered expert store"), "{message}");
        assert!(message.contains("4096"), "{message}");
        assert!(validate_whole_stack_host_mapped_bytes("test", 4096, 4096).is_ok());
        let Err(EngError::MemoryPlan(message)) =
            validate_whole_stack_host_mapped_bytes("test", 8192, 4096)
        else {
            panic!("host-mapped divergence must be refused");
        };
        assert!(message.contains("8192"), "{message}");
        assert!(message.contains("4096"), "{message}");
    }

    #[test]
    fn device_stepper_forwards_native_prefill_rows_through_serial_decode() {
        use crate::family::executor::{ExecutorOps, SerialDecode};

        struct ChunkedFake(FakeDevice, Option<usize>);
        impl DeviceStep for ChunkedFake {
            const OPERATION: &'static str = "chunked_fake";
            fn feed_rows(&mut self, tokens: &[u32], pos: usize) -> Result<(), EngError> {
                self.0.feed_rows(tokens, pos)
            }
            fn prefill_rows(&self) -> Option<usize> {
                self.1
            }
            fn logits(&mut self, token: u32, pos: usize) -> Result<Vec<f32>, EngError> {
                self.0.logits(token, pos)
            }
            fn shortlist_io(&self) -> Option<ShortlistIo<'_>> {
                None
            }
            fn takes_tokens(&self) -> bool {
                false
            }
            fn decode_token(
                &mut self,
                token: u32,
                pos: usize,
                vocab: usize,
            ) -> Result<u32, EngError> {
                self.0.decode_token(token, pos, vocab)
            }
            fn reset(&mut self) -> Result<(), EngError> {
                self.0.reset()
            }
            fn reset_running(&mut self) -> Result<(), EngError> {
                self.0.reset_running()
            }
            fn kept_bytes(&self) -> u64 {
                0
            }
            fn keep(&self, rows: usize) -> Result<Kept, EngError> {
                self.0.keep(rows)
            }
            fn put_back(&mut self, kept: &Kept) -> Result<(), EngError> {
                self.0.put_back(kept)
            }
        }

        let default_stepper = DeviceStepper::over(FakeDevice::default()).unwrap();
        assert_eq!(default_stepper.stepper_prefill_piece(), None);

        let chunked = SerialDecode::new(
            DeviceStepper::over(ChunkedFake(FakeDevice::default(), Some(1024))).unwrap(),
            vec![0],
            8,
            4096,
        );
        assert_eq!(chunked.prefill_piece(), Some(1024));
    }

    #[test]
    fn device_stepper_forwards_device_compact_scoring_capability() {
        struct OverrideCompactFake(FakeDevice, bool);
        impl DeviceStep for OverrideCompactFake {
            const OPERATION: &'static str = "override_compact_fake";
            fn feed_rows(&mut self, tokens: &[u32], pos: usize) -> Result<(), EngError> {
                self.0.feed_rows(tokens, pos)
            }
            fn supports_compact_scoring(&self) -> bool {
                self.1
            }
            fn logits(&mut self, token: u32, pos: usize) -> Result<Vec<f32>, EngError> {
                self.0.logits(token, pos)
            }
            fn shortlist_io(&self) -> Option<ShortlistIo<'_>> {
                None
            }
            fn takes_tokens(&self) -> bool {
                false
            }
            fn decode_token(
                &mut self,
                token: u32,
                pos: usize,
                vocab: usize,
            ) -> Result<u32, EngError> {
                self.0.decode_token(token, pos, vocab)
            }
            fn reset(&mut self) -> Result<(), EngError> {
                self.0.reset()
            }
            fn reset_running(&mut self) -> Result<(), EngError> {
                self.0.reset_running()
            }
            fn kept_bytes(&self) -> u64 {
                0
            }
            fn keep(&self, rows: usize) -> Result<Kept, EngError> {
                self.0.keep(rows)
            }
            fn put_back(&mut self, kept: &Kept) -> Result<(), EngError> {
                self.0.put_back(kept)
            }
        }

        assert!(
            !DeviceStepper::over(OverrideCompactFake(FakeDevice::default(), false))
                .unwrap()
                .supports_compact_scoring()
        );
        assert!(
            DeviceStepper::over(OverrideCompactFake(FakeDevice::default(), true))
                .unwrap()
                .supports_compact_scoring()
        );
    }

    #[cfg(feature = "native-cuda")]
    #[test]
    fn device_stepper_compact_row_validates_inputs_without_poisoning_or_advancing_gen() {
        struct CompactVocabFake(FakeDevice);
        impl DeviceStep for CompactVocabFake {
            const OPERATION: &'static str = "compact_vocab_fake";
            fn feed_rows(&mut self, tokens: &[u32], pos: usize) -> Result<(), EngError> {
                self.0.feed_rows(tokens, pos)
            }
            fn supports_compact_scoring(&self) -> bool {
                true
            }
            fn compact_vocab(&self) -> Option<usize> {
                Some(8)
            }
            fn compact_row(
                &mut self,
                token: u32,
                selected: u32,
                pos: usize,
                sampler_vocab: usize,
            ) -> Result<Option<CompactRow>, EngError> {
                let mut logits = self.0.logits(token, pos)?;
                logits.extend_from_slice(&[-0.5, -1.0, -1.5, -2.0, -2.5]);
                Ok(Some(compact_row_from_logits(
                    &logits,
                    8,
                    sampler_vocab,
                    selected,
                )?))
            }
            fn logits(&mut self, token: u32, pos: usize) -> Result<Vec<f32>, EngError> {
                self.0.logits(token, pos)
            }
            fn shortlist_io(&self) -> Option<ShortlistIo<'_>> {
                None
            }
            fn takes_tokens(&self) -> bool {
                false
            }
            fn decode_token(
                &mut self,
                token: u32,
                pos: usize,
                vocab: usize,
            ) -> Result<u32, EngError> {
                self.0.decode_token(token, pos, vocab)
            }
            fn reset(&mut self) -> Result<(), EngError> {
                self.0.reset()
            }
            fn reset_running(&mut self) -> Result<(), EngError> {
                self.0.reset_running()
            }
            fn kept_bytes(&self) -> u64 {
                0
            }
            fn keep(&self, rows: usize) -> Result<Kept, EngError> {
                self.0.keep(rows)
            }
            fn put_back(&mut self, kept: &Kept) -> Result<(), EngError> {
                self.0.put_back(kept)
            }
        }

        let mut stepper = DeviceStepper::over(CompactVocabFake(FakeDevice::default())).unwrap();
        assert!(stepper.supports_compact_scoring());
        assert_eq!(stepper.kept_generation(), 0);
        assert!(stepper.compact_row(0, 1, 1).is_err());
        assert!(stepper.compact_row(0, 8, 8).is_err());
        assert!(stepper.compact_row(0, 0, 9).is_err());
        assert!(stepper.compact_row(8, 0, 8).is_err());
        assert_eq!(stepper.kept_generation(), 0);
        assert!(!stepper.failed);
        assert_eq!(stepper.fed(), 0);
        let row = stepper.compact_row(0, 2, 8).unwrap().expect("compact row");
        assert_eq!(stepper.kept_generation(), 1);
        assert_eq!(stepper.fed(), 1);
        assert!(row.selected_logprob.is_finite());
    }

    #[test]
    fn custom_next_token_advances_on_some_falls_through_on_none_and_poisons_on_err() {
        struct CustomDevice {
            reply: Result<Option<u32>, &'static str>,
            logits_calls: usize,
        }
        impl DeviceStep for CustomDevice {
            const OPERATION: &'static str = "custom_fake";
            fn feed_rows(&mut self, _tokens: &[u32], _pos: usize) -> Result<(), EngError> {
                Ok(())
            }
            fn logits(&mut self, _token: u32, _pos: usize) -> Result<Vec<f32>, EngError> {
                self.logits_calls += 1;
                Ok(vec![0.0, 5.0, 1.0])
            }
            fn takes_tokens(&self) -> bool {
                false
            }
            fn decode_token(
                &mut self,
                _token: u32,
                _pos: usize,
                _vocab: usize,
            ) -> Result<u32, EngError> {
                unreachable!("takes_tokens is false")
            }
            fn custom_next_token(
                &mut self,
                _token: u32,
                _pos: usize,
                _sampler: &mut Sampler,
                _sampler_vocab: usize,
            ) -> Result<Option<u32>, EngError> {
                self.reply.map_err(|m| EngError::BadRequest(m.into()))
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

        let mut s = Sampler::new(SamplingParams::new(0.8, 1.0, 4).unwrap(), 7);
        let mut hit = DeviceStepper::over(CustomDevice {
            reply: Ok(Some(2)),
            logits_calls: 0,
        })
        .unwrap();
        assert_eq!(hit.next_token(0, &mut s, 3).unwrap(), 2);
        assert_eq!(hit.fed(), 1);
        assert_eq!(hit.generation, 1);
        assert_eq!(hit.device.logits_calls, 0);

        let mut miss = DeviceStepper::over(CustomDevice {
            reply: Ok(None),
            logits_calls: 0,
        })
        .unwrap();
        let _ = miss.next_token(0, &mut s, 3).unwrap();
        assert_eq!(miss.fed(), 1);
        assert_eq!(miss.generation, 1);
        assert_eq!(miss.device.logits_calls, 1);

        let mut fail = DeviceStepper::over(CustomDevice {
            reply: Err("boom"),
            logits_calls: 0,
        })
        .unwrap();
        assert!(fail.next_token(0, &mut s, 3).is_err());
        assert!(fail.failed);
        assert_eq!(fail.fed(), 0);
    }

    #[test]
    fn device_stepper_embed_rows_delegates_and_guards_invalid_inputs_without_poisoning() {
        struct EmbedDevice {
            supports: bool,
            fail_feed: bool,
            calls: Vec<(usize, usize, Vec<f32>)>,
        }
        impl DeviceStep for EmbedDevice {
            const OPERATION: &'static str = "embed_fake";
            fn feed_rows(&mut self, _tokens: &[u32], _pos: usize) -> Result<(), EngError> {
                Ok(())
            }
            fn supports_embed_rows(&self) -> bool {
                self.supports
            }
            fn feed_embed_rows(
                &mut self,
                rows: &[f32],
                row_width: usize,
                pos: usize,
            ) -> Result<(), EngError> {
                if !self.supports || self.fail_feed {
                    return Err(EngError::BadRequest("unsupported_or_boom".into()));
                }
                self.calls.push((pos, row_width, rows.to_vec()));
                Ok(())
            }
            fn takes_tokens(&self) -> bool {
                false
            }
            fn decode_token(
                &mut self,
                _token: u32,
                _pos: usize,
                _vocab: usize,
            ) -> Result<u32, EngError> {
                unreachable!("takes_tokens is false")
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

        let mut unsupported = DeviceStepper::over(EmbedDevice {
            supports: false,
            fail_feed: false,
            calls: Vec::new(),
        })
        .unwrap();
        assert!(!unsupported.supports_embed_rows());
        assert!(unsupported.feed_embed_rows(&[1.0], 2).is_err());
        assert!(unsupported.feed_embed_rows(&[1.0, 2.0], 0).is_err());
        assert!(unsupported.feed_embed_rows(&[1.0, 2.0], 2).is_err());
        assert_eq!(unsupported.fed(), 0);
        assert_eq!(unsupported.kept_generation(), 0);
        assert!(!unsupported.failed);

        let mut failing = DeviceStepper::over(EmbedDevice {
            supports: true,
            fail_feed: true,
            calls: Vec::new(),
        })
        .unwrap();
        assert!(failing.feed_embed_rows(&[1.0, 2.0], 2).is_err());
        assert!(failing.failed);
        assert_eq!(failing.fed(), 0);

        let mut ok_step = DeviceStepper::over(EmbedDevice {
            supports: true,
            fail_feed: false,
            calls: Vec::new(),
        })
        .unwrap();
        assert!(ok_step.supports_embed_rows());
        assert!(ok_step.feed_embed_rows(&[1.0], 2).is_err());
        assert_eq!(ok_step.kept_generation(), 0);
        assert!(!ok_step.failed);
        ok_step.feed_embed_rows(&[], 2).unwrap();
        assert_eq!(ok_step.fed(), 0);
        ok_step.feed_embed_rows(&[1.0, 2.0, 3.0, 4.0], 2).unwrap();
        assert_eq!(ok_step.fed(), 2);
        assert_eq!(ok_step.kept_generation(), 1);
        assert!(!ok_step.failed);
        assert_eq!(ok_step.device.calls, vec![(0, 2, vec![1.0, 2.0, 3.0, 4.0])]);
    }
}

#[cfg(all(test, feature = "native-cuda"))]
mod compact_device_tests {
    use super::*;
    use crate::family::scoring::score_row;

    struct RowDevice {
        ctx: CudaContext,
        stream: DeviceStream,
        logits: DeviceBuffer,
        scratch: DeviceBuffer,
        vocab: usize,
    }

    impl DeviceStep for RowDevice {
        const OPERATION: &'static str = "fake_compact_row";

        fn feed_rows(&mut self, _tokens: &[u32], _pos: usize) -> Result<(), EngError> {
            Ok(())
        }

        fn takes_tokens(&self) -> bool {
            false
        }

        fn decode_token(
            &mut self,
            _token: u32,
            _pos: usize,
            _sampler_vocab: usize,
        ) -> Result<u32, EngError> {
            Err(EngError::BadRequest("fake: no greedy decode".into()))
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

        fn keep(&self, _rows: usize) -> Result<Kept, EngError> {
            Err(EngError::BadRequest("fake: no kept state".into()))
        }

        fn put_back(&mut self, _kept: &Kept) -> Result<(), EngError> {
            Err(EngError::BadRequest("fake: no kept state".into()))
        }

        fn decode_to_logits(&mut self, _token: u32, _pos: usize) -> Result<(), EngError> {
            Ok(())
        }

        fn shortlist_io(&self) -> Option<ShortlistIo<'_>> {
            Some(ShortlistIo {
                ctx: &self.ctx,
                stream: &self.stream,
                logits: self
                    .logits
                    .range(0, self.logits.bytes())
                    .expect("test logits range is valid"),
                scratch: self
                    .scratch
                    .range(0, self.scratch.bytes())
                    .expect("test scratch range is valid"),
                logit_mask: None,
                vocab: self.vocab,
            })
        }
    }

    #[test]
    fn compact_row_reads_a_nonzero_offset_range() {
        if !crate::kernels::cuda::device_present("compact range adapter") {
            return;
        }
        let values: Vec<f32> = (0..32)
            .map(|i| ((i as f32) * 0.37 - 4.0).sin() * 2.0 + i as f32 * 0.03)
            .collect();
        let sampler_vocab = 24usize;
        let selected = 7u32;
        let prefix = 64usize;
        let ctx = CudaContext::new().expect("cuda context");
        let stream = ctx.stream().expect("cuda stream");
        let mut bytes = vec![0u8; prefix];
        for value in &values {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        let arena = ctx.upload(&bytes).expect("arena");
        let row = arena.range(prefix, sampler_vocab * 4).expect("row range");
        let got = compact_row_from_device_range(
            &ctx,
            &stream,
            row,
            values.len(),
            sampler_vocab,
            selected,
        )
        .expect("compact row");
        let want = score_row(0, &values, sampler_vocab, selected, 5).expect("host score");
        assert_eq!((got.argmax, got.runner_up), (want.argmax, want.runner_up));
        assert_eq!(got.top.len(), want.top_logprobs.len());
        assert!((got.selected_logprob - want.logprob).abs() < 1e-6);
    }

    #[test]
    fn device_stepper_compact_row_matches_the_host_reduction() {
        if !crate::kernels::cuda::device_present("compact stepper adapter") {
            return;
        }
        let mut values: Vec<f32> = (0..32)
            .map(|i| ((i as f32) * 0.37 - 4.0).sin() * 2.0 + i as f32 * 0.03)
            .collect();
        // The padded tail must not enter the normalizer or the reported ids.
        for (index, value) in values.iter_mut().enumerate().skip(24) {
            *value = 1_000.0 + index as f32;
        }
        let sampler_vocab = 24usize;
        let ctx = CudaContext::new().expect("cuda context");
        let stream = ctx.stream().expect("cuda stream");
        let mut bytes = Vec::with_capacity(values.len() * 4);
        for value in &values {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        let logits = ctx.upload(&bytes).expect("logits");
        let scratch = ctx.upload(&[0u8; 64]).expect("scratch");
        let device = RowDevice {
            ctx,
            stream,
            logits,
            scratch,
            vocab: values.len(),
        };
        let mut step = DeviceStepper::over(device).unwrap();
        assert!(step.supports_compact_scoring());
        let selected = 7u32;
        let got = step
            .compact_row(selected, selected, sampler_vocab)
            .expect("compact row")
            .expect("compact row present");
        let want = score_row(0, &values, sampler_vocab, selected, 5).expect("host score");
        assert!((got.argmax as usize) < sampler_vocab);
        assert!((got.runner_up as usize) < sampler_vocab);
        assert!(
            got.top
                .iter()
                .all(|entry| (entry.token as usize) < sampler_vocab),
            "padded ids must not be reported: {got:?}"
        );
        assert!(
            step.compact_row(selected, 30, sampler_vocab).is_err(),
            "a selected id in the padded tail must be refused"
        );
        let within = |a: f64, b: f64| (a - b).abs() <= 1e-6 * a.abs().max(b.abs()).max(1.0);
        assert!(
            within(got.selected_logprob, want.logprob),
            "{got:?} {want:?}"
        );
        assert!(within(got.entropy, want.entropy), "{got:?} {want:?}");
        assert_eq!((got.argmax, got.runner_up), (want.argmax, want.runner_up));
        assert!(within(got.margin, want.margin), "{got:?} {want:?}");
        assert_eq!(got.top.len(), want.top_logprobs.len());
        for (device, host) in got.top.iter().zip(&want.top_logprobs) {
            assert_eq!(device.token, host.token);
            assert!(within(device.logprob, host.logprob), "{device:?} {host:?}");
        }
        assert!(step.fed() > 0, "the compact step consumed its prompt token");
        let began = std::time::Instant::now();
        for _ in 0..100 {
            let _ = step
                .compact_row(selected, selected, sampler_vocab)
                .expect("compact row");
        }
        let per_row = began.elapsed().as_secs_f64() * 1e3 / 100.0;
        eprintln!("compact row reduction + 60 B readback + sync: {per_row:.4} ms/row");
    }

    fn synth_native_weights(
        quant: crate::kernels::cuda::resident::matvec_q::QuantType,
        vocab: usize,
        d: usize,
        seed: u64,
    ) -> (Vec<u8>, crate::weights::GgufType) {
        use crate::kernels::cuda::resident::matvec_q::QuantType;
        use crate::weights::GgufType;
        let gguf = match quant {
            QuantType::Q6K => GgufType::Q6K,
            QuantType::Q5K => GgufType::Q5K,
            QuantType::Q4K => GgufType::Q4K,
            QuantType::Q80 => GgufType::Q80,
            QuantType::Q50 => GgufType::Q50,
            QuantType::Q40 => GgufType::Q40,
            QuantType::Q3K => GgufType::Q3K,
            QuantType::Iq4Xs => GgufType::Iq4Xs,
            QuantType::Iq4Nl => GgufType::Iq4Nl,
            QuantType::Iq3Xxs => GgufType::Iq3Xxs,
            QuantType::Iq2S => GgufType::Iq2S,
            other => panic!("unsupported test quant {other:?}"),
        };
        let mut s = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut next = || -> u64 {
            s = s.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = s;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        };
        let bvals = quant.block_size();
        let bbytes = quant.block_bytes();
        let blocks = vocab * (d / bvals);
        let mut out = vec![0u8; blocks * bbytes];
        for blk in 0..blocks {
            let slice = &mut out[blk * bbytes..(blk + 1) * bbytes];
            for byte in slice.iter_mut() {
                *byte = (next() & 0xff) as u8;
            }
            let d_bits: u16 = 0x1000 + ((next() % 0x0801) as u16);
            let dmin_bits: u16 = 0x0e00 + ((next() % 0x0601) as u16);
            match quant {
                QuantType::Q6K => {
                    for sc in &mut slice[192..208] {
                        let v = ((next() % 31) as i8) - 15;
                        *sc = v as u8;
                    }
                    slice[208..210].copy_from_slice(&d_bits.to_le_bytes());
                }
                QuantType::Q3K => {
                    slice[108..110].copy_from_slice(&d_bits.to_le_bytes());
                }
                QuantType::Q4K | QuantType::Q5K => {
                    slice[0..2].copy_from_slice(&d_bits.to_le_bytes());
                    slice[2..4].copy_from_slice(&dmin_bits.to_le_bytes());
                }
                _ => {
                    slice[0..2].copy_from_slice(&d_bits.to_le_bytes());
                }
            }
        }
        (out, gguf)
    }

    #[allow(clippy::too_many_arguments)]
    fn reference_fp64_scores(
        hidden: &[f32],
        norm_weight: &[f32],
        eps: f32,
        w_deq: &[f32],
        d: usize,
        sampler_vocab: usize,
        selected: &[u32],
        softcap: Option<f32>,
    ) -> Vec<CompactRow> {
        let mut rows = Vec::with_capacity(selected.len());
        for (r, &sel) in selected.iter().enumerate() {
            let h = &hidden[r * d..(r + 1) * d];
            let sum_sq: f64 = h.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
            let rstd = (sum_sq / (d as f64) + f64::from(eps)).sqrt().recip();
            let norm: Vec<f64> = h
                .iter()
                .zip(norm_weight)
                .map(|(&hv, &wv)| f64::from(hv) * rstd * f64::from(wv))
                .collect();
            let mut logits_f64 = vec![0.0f64; sampler_vocab];
            for (v, slot) in logits_f64.iter_mut().enumerate() {
                let wrow = &w_deq[v * d..(v + 1) * d];
                let mut dot: f64 = wrow
                    .iter()
                    .zip(&norm)
                    .map(|(&wv, &xv)| f64::from(wv) * xv)
                    .sum();
                if let Some(cap) = softcap {
                    let c = f64::from(cap);
                    dot = (dot / c).tanh() * c;
                }
                *slot = dot;
            }
            let max_l = logits_f64.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let mut sum_exp = 0.0f64;
            let mut sum_l_exp = 0.0f64;
            for &l in &logits_f64 {
                let e = (l - max_l).exp();
                sum_exp += e;
                sum_l_exp += (l - max_l) * e;
            }
            let lse = max_l + sum_exp.ln();
            let entropy = sum_exp.ln() - sum_l_exp / sum_exp;
            let selected_logprob = logits_f64[sel as usize] - lse;
            let mut top: Vec<(u32, f64)> = logits_f64
                .iter()
                .enumerate()
                .map(|(i, &l)| (i as u32, l - lse))
                .collect();
            top.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            rows.push(CompactRow {
                selected_logprob,
                entropy,
                argmax: top[0].0,
                runner_up: top[1].0,
                margin: top[0].1 - top[1].1,
                top: top
                    .into_iter()
                    .take(5)
                    .map(|(token, logprob)| crate::family::scoring::TopLogprob { token, logprob })
                    .collect(),
            });
        }
        rows
    }

    fn compare_rows(a: &[CompactRow], b: &[CompactRow]) -> (f64, f64, usize) {
        assert_eq!(a.len(), b.len());
        let mut max_lp = 0.0f64;
        let mut max_ent = 0.0f64;
        let mut argmax_eq = 0usize;
        for (ra, rb) in a.iter().zip(b) {
            max_lp = max_lp.max((ra.selected_logprob - rb.selected_logprob).abs());
            max_ent = max_ent.max((ra.entropy - rb.entropy).abs());
            if ra.argmax == rb.argmax {
                argmax_eq += 1;
            }
        }
        (max_lp, max_ent, argmax_eq)
    }

    #[test]
    fn batched_head_accuracy_vs_fp64_reference_across_encodings() {
        use crate::kernels::cuda::NativeWeight;
        use crate::kernels::cuda::prefill::gemm_q::GemmQType;
        use crate::kernels::cuda::resident::matvec_q::QuantType;
        if !crate::kernels::cuda::device_present("batched_head_accuracy_vs_fp64") {
            return;
        }
        let ctx = CudaContext::new().expect("cuda context");
        if !ctx.is_ampere().unwrap_or(false) {
            return;
        }
        let stream = ctx.stream().expect("cuda stream");
        let d = 2048usize;
        let vocab = 1024usize;
        let sampler_vocab = 1000usize;
        let m = 25usize;
        let eps = 1e-6f32;

        let mut s = 0xfeed_face_cafe_beefu64;
        let mut next_f = || -> f32 {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((s >> 40) as f32) / ((1u32 << 24) as f32);
            (u - 0.5) * 4.0
        };
        let mut hidden_f32 = vec![0.0f32; m * d];
        for (i, v) in hidden_f32.iter_mut().enumerate() {
            let base = next_f();
            *v = if i % 97 == 0 { base * 6.0 } else { base };
        }
        let norm_w_f32: Vec<f32> = (0..d)
            .map(|i| 1.0 + 0.25 * ((i as f32) * 0.017).sin())
            .collect();
        let selected: Vec<u32> = (0..m)
            .map(|r| ((r * 37 + 13) % sampler_vocab) as u32)
            .collect();
        let to_bytes = |vals: &[f32]| -> Vec<u8> {
            let mut b = Vec::with_capacity(vals.len() * 4);
            for &v in vals {
                b.extend_from_slice(&v.to_le_bytes());
            }
            b
        };
        let hidden_buf = ctx.upload(&to_bytes(&hidden_f32)).expect("hidden");
        let norm_w_buf = ctx.upload(&to_bytes(&norm_w_f32)).expect("norm_w");
        let scratch_buf = ctx.allocate(16 * 1024 * 1024).expect("scratch");
        let fixup_bytes = ctx.gemm_q_fixup_bytes().expect("fixup bytes");
        let fixup_buf = ctx.allocate(fixup_bytes).expect("fixup");

        for (idx, &quant) in [
            QuantType::Q6K,
            QuantType::Q5K,
            QuantType::Q4K,
            QuantType::Q80,
            QuantType::Q50,
            QuantType::Q40,
            QuantType::Q3K,
            QuantType::Iq4Xs,
            QuantType::Iq4Nl,
            QuantType::Iq3Xxs,
            QuantType::Iq2S,
        ]
        .iter()
        .enumerate()
        {
            let (w_bytes, gguf) = synth_native_weights(quant, vocab, d, 0x100 + idx as u64);
            let w_deq = crate::weights::dequantize(gguf, &w_bytes).expect("dequantize");
            let fp64 = reference_fp64_scores(
                &hidden_f32,
                &norm_w_f32,
                eps,
                &w_deq,
                d,
                sampler_vocab,
                &selected,
                None,
            );
            let w_buf = ctx.upload(&w_bytes).expect("weight upload");
            let head = NativeWeight::from_buffer(w_buf, quant, d, vocab, None).expect("head");
            let run_mode = |mode: ScoreHeadPrecision| -> Vec<CompactRow> {
                score_native_head_rows_batched_mode(
                    BatchedNativeHead {
                        ctx: &ctx,
                        stream: &stream,
                        hidden: hidden_buf.range(0, hidden_buf.bytes()).expect("h"),
                        d,
                        eps,
                        output_norm: norm_w_buf.range(0, norm_w_buf.bytes()).expect("nw"),
                        head: &head,
                        scratch: scratch_buf.range(0, scratch_buf.bytes()).expect("sc"),
                        fixup: Some(fixup_buf.range(0, fixup_bytes).expect("fx")),
                        softcap: None,
                        selected: &selected,
                        sampler_vocab,
                    },
                    mode,
                )
                .expect("batched score")
                .expect("scratch fits")
            };

            let mv = run_mode(ScoreHeadPrecision::Matvec);
            let (mv_lp, _, _) = compare_rows(&mv, &fp64);
            let dq = run_mode(ScoreHeadPrecision::GemmDq);
            let (dq_lp, _, dq_am) = compare_rows(&dq, &fp64);
            assert!(
                dq_lp <= mv_lp.max(0.02),
                "{quant:?}: GemmDq vs FP64 ({dq_lp}) exceeded Matvec vs FP64 ({mv_lp})"
            );
            assert_eq!(dq_am, m, "{quant:?}: GemmDq argmax matched {dq_am}/{m}");
            if GemmQType::of_prefill(quant).is_some() {
                let gq = run_mode(ScoreHeadPrecision::GemmQ);
                let (gq_lp, _, _) = compare_rows(&gq, &fp64);
                assert!(
                    gq_lp <= mv_lp.max(0.02) * 1.5,
                    "{quant:?}: GemmQ vs FP64 ({gq_lp}) > 1.5x Matvec vs FP64 ({mv_lp})"
                );
            }
        }
    }

    #[test]
    fn batched_head_geometries_softcap_scratch_limits_and_fixup_modes() {
        use crate::kernels::cuda::NativeWeight;
        use crate::kernels::cuda::resident::matvec_q::QuantType;
        if !crate::kernels::cuda::device_present("batched_head_geometries") {
            return;
        }
        let ctx = CudaContext::new().expect("cuda context");
        if !ctx.is_ampere().unwrap_or(false) {
            return;
        }
        let stream = ctx.stream().expect("cuda stream");
        let d = 512usize;
        let vocab = 1024usize;
        let sampler_vocab = 990usize;
        let max_m = 128usize;
        let eps = 1e-6f32;

        let hidden_f32: Vec<f32> = (0..max_m * d)
            .map(|i| ((i as f32) * 0.13).sin() * 1.5)
            .collect();
        let norm_w_f32: Vec<f32> = (0..d)
            .map(|i| 0.8 + 0.3 * ((i as f32) * 0.05).cos())
            .collect();
        let selected_all: Vec<u32> = (0..max_m)
            .map(|r| ((r * 29 + 5) % sampler_vocab) as u32)
            .collect();

        let (w_bytes, gguf) = synth_native_weights(QuantType::Q6K, vocab, d, 0x777);
        let w_deq = crate::weights::dequantize(gguf, &w_bytes).expect("dequantize");
        let to_bytes = |vals: &[f32]| -> Vec<u8> {
            let mut b = Vec::with_capacity(vals.len() * 4);
            for &v in vals {
                b.extend_from_slice(&v.to_le_bytes());
            }
            b
        };
        let hidden_buf = ctx.upload(&to_bytes(&hidden_f32)).expect("hidden");
        let norm_w_buf = ctx.upload(&to_bytes(&norm_w_f32)).expect("norm_w");
        let w_buf = ctx.upload(&w_bytes).expect("weights");
        let head = NativeWeight::from_buffer(w_buf, QuantType::Q6K, d, vocab, None).expect("head");
        let big_scratch = ctx.allocate(16 * 1024 * 1024).expect("big scratch");
        let fixup_bytes = ctx.gemm_q_fixup_bytes().expect("fixup bytes");
        let fixup_buf = ctx.allocate(fixup_bytes).expect("fixup");

        for &m in &[1usize, 4, 8, 9, 13, 16, 32, 64, 70, 76, 128] {
            let sel = &selected_all[..m];
            let fp64 = reference_fp64_scores(
                &hidden_f32[..m * d],
                &norm_w_f32,
                eps,
                &w_deq,
                d,
                sampler_vocab,
                sel,
                None,
            );
            let run = |mode: ScoreHeadPrecision,
                       scratch: DeviceRange<'_>,
                       fixup: Option<DeviceRange<'_>>,
                       softcap: Option<f32>| {
                score_native_head_rows_batched_mode(
                    BatchedNativeHead {
                        ctx: &ctx,
                        stream: &stream,
                        hidden: hidden_buf.range(0, m * d * 4).expect("h"),
                        d,
                        eps,
                        output_norm: norm_w_buf.range(0, d * 4).expect("nw"),
                        head: &head,
                        scratch,
                        fixup,
                        softcap,
                        selected: sel,
                        sampler_vocab,
                    },
                    mode,
                )
            };
            let mv = run(
                ScoreHeadPrecision::Matvec,
                big_scratch.range(0, big_scratch.bytes()).unwrap(),
                None,
                None,
            )
            .unwrap()
            .unwrap();
            let ext = run(
                ScoreHeadPrecision::GemmQ,
                big_scratch.range(0, big_scratch.bytes()).unwrap(),
                Some(fixup_buf.range(0, fixup_bytes).unwrap()),
                None,
            )
            .unwrap()
            .unwrap();
            let int = run(
                ScoreHeadPrecision::GemmQ,
                big_scratch.range(0, big_scratch.bytes()).unwrap(),
                None,
                None,
            )
            .unwrap()
            .unwrap();
            for (r, (a, b)) in ext.iter().zip(&int).enumerate() {
                assert_eq!(
                    a.selected_logprob.to_bits(),
                    b.selected_logprob.to_bits(),
                    "m={m} row={r}: ext vs int fixup logprob mismatch"
                );
                assert_eq!(
                    a.entropy.to_bits(),
                    b.entropy.to_bits(),
                    "m={m} row={r}: ext vs int fixup entropy mismatch"
                );
            }
            if m <= crate::family::step::rows::MATVEC_ROWS {
                for (r, (a, b)) in ext.iter().zip(&mv).enumerate() {
                    assert_eq!(
                        a.selected_logprob.to_bits(),
                        b.selected_logprob.to_bits(),
                        "m={m} row={r}: small batch diverged from Matvec"
                    );
                }
            } else {
                let (lp_f64, ent_f64, am_f64) = compare_rows(&ext, &fp64);
                let (mv_f64, mv_ent_f64, _) = compare_rows(&mv, &fp64);
                assert!(lp_f64 <= mv_f64.max(0.02) * 1.5);
                assert!(ent_f64 <= mv_ent_f64.max(0.02) * 1.5);
                assert_eq!(am_f64, m);
            }
        }

        // Verify softcap parity against exact FP64 softcap reference on GemmDq and GemmQ.
        let m_cap = 16usize;
        let sel_cap = &selected_all[..m_cap];
        let fp64_cap = reference_fp64_scores(
            &hidden_f32[..m_cap * d],
            &norm_w_f32,
            eps,
            &w_deq,
            d,
            sampler_vocab,
            sel_cap,
            Some(30.0),
        );
        let dq_cap = score_native_head_rows_batched_mode(
            BatchedNativeHead {
                ctx: &ctx,
                stream: &stream,
                hidden: hidden_buf.range(0, m_cap * d * 4).unwrap(),
                d,
                eps,
                output_norm: norm_w_buf.range(0, d * 4).unwrap(),
                head: &head,
                scratch: big_scratch.range(0, big_scratch.bytes()).unwrap(),
                fixup: None,
                softcap: Some(30.0),
                selected: sel_cap,
                sampler_vocab,
            },
            ScoreHeadPrecision::GemmDq,
        )
        .unwrap()
        .unwrap();
        let (cap_lp, cap_ent, cap_am) = compare_rows(&dq_cap, &fp64_cap);
        assert!(cap_lp < 5e-3, "softcap GemmDq lp delta {cap_lp}");
        assert!(cap_ent < 5e-3, "softcap GemmDq ent delta {cap_ent}");
        assert_eq!(cap_am, m_cap);
        if ctx.is_ampere().unwrap_or(false) {
            let gq_cap = score_native_head_rows_batched_mode(
                BatchedNativeHead {
                    ctx: &ctx,
                    stream: &stream,
                    hidden: hidden_buf.range(0, m_cap * d * 4).unwrap(),
                    d,
                    eps,
                    output_norm: norm_w_buf.range(0, d * 4).unwrap(),
                    head: &head,
                    scratch: big_scratch.range(0, big_scratch.bytes()).unwrap(),
                    fixup: None,
                    softcap: Some(30.0),
                    selected: sel_cap,
                    sampler_vocab,
                },
                ScoreHeadPrecision::GemmQ,
            )
            .unwrap()
            .unwrap();
            let mv_cap = score_native_head_rows_batched_mode(
                BatchedNativeHead {
                    ctx: &ctx,
                    stream: &stream,
                    hidden: hidden_buf.range(0, m_cap * d * 4).unwrap(),
                    d,
                    eps,
                    output_norm: norm_w_buf.range(0, d * 4).unwrap(),
                    head: &head,
                    scratch: big_scratch.range(0, big_scratch.bytes()).unwrap(),
                    fixup: None,
                    softcap: Some(30.0),
                    selected: sel_cap,
                    sampler_vocab,
                },
                ScoreHeadPrecision::Matvec,
            )
            .unwrap()
            .unwrap();
            let (mv_lp, _, _) = compare_rows(&mv_cap, &fp64_cap);
            let (gq_mv_lp, gq_mv_ent, gq_mv_am) = compare_rows(&gq_cap, &mv_cap);
            let (gq_lp, gq_ent, gq_am) = compare_rows(&gq_cap, &fp64_cap);
            assert!(
                gq_mv_lp < 2e-2,
                "softcap GemmQ vs Matvec lp delta {gq_mv_lp}"
            );
            assert!(
                gq_mv_ent < 2e-2,
                "softcap GemmQ vs Matvec ent delta {gq_mv_ent}"
            );
            assert_eq!(gq_mv_am, m_cap);
            assert!(
                gq_lp < 1e-1 && gq_lp <= mv_lp + 2e-2,
                "softcap GemmQ lp delta {gq_lp} vs Matvec {mv_lp}"
            );
            assert!(gq_ent < 5e-2, "softcap GemmQ ent delta {gq_ent}");
            assert_eq!(gq_am, m_cap);
        }

        // Tight scratch fallback: tiny scratch returns Ok(None); 1-row scratch falls back to Matvec.
        let tiny_scratch = ctx.allocate(2048).expect("tiny");
        let none_res = score_native_head_rows_batched_mode(
            BatchedNativeHead {
                ctx: &ctx,
                stream: &stream,
                hidden: hidden_buf.range(0, m_cap * d * 4).unwrap(),
                d,
                eps,
                output_norm: norm_w_buf.range(0, d * 4).unwrap(),
                head: &head,
                scratch: tiny_scratch.range(0, tiny_scratch.bytes()).unwrap(),
                fixup: None,
                softcap: None,
                selected: sel_cap,
                sampler_vocab,
            },
            ScoreHeadPrecision::GemmQ,
        )
        .expect("tiny scratch Ok(None)");
        assert!(none_res.is_none());

        let small_scratch = ctx.allocate(16 * 1024).expect("small");
        let small_res = score_native_head_rows_batched_mode(
            BatchedNativeHead {
                ctx: &ctx,
                stream: &stream,
                hidden: hidden_buf.range(0, m_cap * d * 4).unwrap(),
                d,
                eps,
                output_norm: norm_w_buf.range(0, d * 4).unwrap(),
                head: &head,
                scratch: small_scratch.range(0, small_scratch.bytes()).unwrap(),
                fixup: None,
                softcap: None,
                selected: sel_cap,
                sampler_vocab,
            },
            ScoreHeadPrecision::GemmQ,
        )
        .unwrap()
        .unwrap();
        let mv_ref = score_native_head_rows_batched_mode(
            BatchedNativeHead {
                ctx: &ctx,
                stream: &stream,
                hidden: hidden_buf.range(0, m_cap * d * 4).unwrap(),
                d,
                eps,
                output_norm: norm_w_buf.range(0, d * 4).unwrap(),
                head: &head,
                scratch: big_scratch.range(0, big_scratch.bytes()).unwrap(),
                fixup: None,
                softcap: None,
                selected: sel_cap,
                sampler_vocab,
            },
            ScoreHeadPrecision::Matvec,
        )
        .unwrap()
        .unwrap();
        for (r, (a, b)) in small_res.iter().zip(&mv_ref).enumerate() {
            assert_eq!(
                a.selected_logprob.to_bits(),
                b.selected_logprob.to_bits(),
                "tight scratch row={r} must match Matvec bit-identically"
            );
        }
    }

    #[test]
    fn check_compact_batch_tokens_validates_bounds_and_eligibility() {
        assert!(
            check_compact_batch_tokens("raon1", (&[1, 2, 3], &[4, 5, 6]), (0, 16), (100, 100, 8))
                .unwrap()
        );
        assert!(
            !check_compact_batch_tokens("raon1", (&[1], &[2]), (0, 16), (100, 100, 8)).unwrap()
        );
        assert!(
            !check_compact_batch_tokens("raon1", (&[1, 2, 3], &[4, 5, 6]), (0, 16), (100, 100, 2))
                .unwrap()
        );
        assert!(
            check_compact_batch_tokens("raon1", (&[1, 2], &[3]), (0, 16), (100, 100, 8)).is_err()
        );
        assert!(matches!(
            check_compact_batch_tokens("raon1", (&[1, 2], &[3, 4]), (15, 16), (100, 100, 8)),
            Err(EngError::ContextLimit(_))
        ));
        assert!(
            check_compact_batch_tokens("raon1", (&[100, 2], &[3, 4]), (0, 16), (100, 100, 8))
                .is_err()
        );
        assert!(
            check_compact_batch_tokens("raon1", (&[1, 2], &[3, 99]), (0, 16), (100, 90, 8))
                .is_err()
        );
        assert!(
            check_compact_batch_tokens("raon1", (&[1, 2], &[3, 4]), (0, 16), (100, 101, 8))
                .is_err()
        );
    }

    #[test]
    fn check_compact_row_token_validates_bounds() {
        use crate::family::scoring::check_compact_row_token;
        check_compact_row_token(100, 90, 0).unwrap();
        check_compact_row_token(100, 90, 89).unwrap();
        assert!(check_compact_row_token(100, 90, 90).is_err());
        assert!(check_compact_row_token(100, 101, 0).is_err());
        assert!(check_compact_row_token(100, 1, 0).is_err());
    }

    #[cfg(feature = "native-cuda")]
    #[test]
    fn compact_rows_from_device_range_matches_single_row_bit_identically() {
        if !crate::kernels::cuda::device_present("compact_rows_from_device_range") {
            return;
        }
        let ctx = CudaContext::new().expect("cuda context");
        let stream = ctx.stream().expect("cuda stream");
        let (vocab, sampler_vocab, m) = (128usize, 113usize, 7usize);
        let selected: [u32; 7] = [0, 7, 19, 42, 77, 99, 112];
        let logits: Vec<f32> = (0..m * vocab)
            .map(|i| ((i as f32) * 0.21).sin() * 4.5 + ((i % 13) as f32) * 0.3)
            .collect();
        let bytes: Vec<u8> = logits.iter().flat_map(|v| v.to_le_bytes()).collect();
        let buf = ctx.upload(&bytes).expect("upload logits");
        let range = buf.range(0, buf.bytes()).expect("range");
        assert!(
            compact_rows_from_device_range(&ctx, &stream, range, vocab, sampler_vocab, &[113])
                .is_err()
        );
        let batch =
            compact_rows_from_device_range(&ctx, &stream, range, vocab, sampler_vocab, &selected)
                .expect("batched compact rows");
        assert_eq!(batch.len(), m);
        for (row, &sel) in selected.iter().enumerate() {
            let single = compact_row_from_device_range(
                &ctx,
                &stream,
                range.slice(row * vocab * 4, vocab * 4).expect("row slice"),
                vocab,
                sampler_vocab,
                sel,
            )
            .expect("single compact row");
            assert_eq!(
                batch[row].selected_logprob.to_bits(),
                single.selected_logprob.to_bits()
            );
            assert_eq!(batch[row].entropy.to_bits(), single.entropy.to_bits());
            assert_eq!(batch[row].argmax, single.argmax);
            assert_eq!(batch[row].runner_up, single.runner_up);
            assert_eq!(batch[row].margin.to_bits(), single.margin.to_bits());
            assert_eq!(batch[row].top, single.top);
        }
    }

    #[test]
    fn plan_vocab_tiled_score_batch_upgrades_bolt_scratch_to_64_rows() {
        // Exact Bolt E4B single-session scratch geometry: ple_all = 64 * 42 * 256 * 4 = 2_752_512 B,
        // vocab = 262_144, d = 2560, external fixup (fixup_span = 0). Untiled fits only b = 2.
        let plan = plan_vocab_tiled_score_batch(
            VocabTiledScoreInputs {
                m: 64,
                max_b: 64,
                b_untiled: 2,
                sampler_vocab: 262_144,
                row_bytes: 2560 * 4,
                compact_span: 4096,
                fixup_span: 0,
                avail: 2_752_512,
            },
            |rows| Some(rows * (2560 / 32) * 36),
        )
        .expect("Bolt 2.625 MiB scratch must upgrade to vocab-tiled Tensor Core batch");
        assert_eq!(plan.batch_rows, 64);
        assert_eq!(plan.vocab_tile, 7424);
        assert!(plan.vocab_tile.is_multiple_of(256));

        // Bolt with 8 MiB window.logits (8 * 262_144 * 4 = 8_388_608 B): untiled fits b = 7.
        let plan_win = plan_vocab_tiled_score_batch(
            VocabTiledScoreInputs {
                m: 64,
                max_b: 64,
                b_untiled: 7,
                sampler_vocab: 262_144,
                row_bytes: 2560 * 4,
                compact_span: 4096,
                fixup_span: 0,
                avail: 8_388_608,
            },
            |rows| Some(rows * (2560 / 32) * 36),
        )
        .expect("Bolt 8 MiB window scratch must upgrade to vocab-tiled Tensor Core batch");
        assert_eq!(plan_win.batch_rows, 64);
        assert!(plan_win.vocab_tile >= 28_672);
        assert!(plan_win.vocab_tile.is_multiple_of(256));

        // Tiny scratch below even 9 rows x 2048 cols refuses cleanly.
        assert!(
            plan_vocab_tiled_score_batch(
                VocabTiledScoreInputs {
                    m: 64,
                    max_b: 64,
                    b_untiled: 0,
                    sampler_vocab: 262_144,
                    row_bytes: 2560 * 4,
                    compact_span: 4096,
                    fixup_span: 0,
                    avail: 64 * 1024,
                },
                |rows| Some(rows * (2560 / 32) * 36),
            )
            .is_none()
        );
    }

    #[cfg(feature = "native-cuda")]
    #[test]
    fn score_native_head_vocab_tiled_matches_untiled_for_gemm_q_and_gemm_dq() {
        use crate::kernels::cuda::resident::matvec_q::QuantType;
        if !crate::kernels::cuda::device_present("vocab-tiled score_native_head parity") {
            return;
        }
        let ctx = CudaContext::new().expect("cuda context");
        let stream = ctx.stream().expect("cuda stream");
        let (d, vocab, sampler_vocab, m) = (256usize, 4096usize, 3917usize, 24usize);
        // Synthetic Q8_0 head (4096 rows x 256 cols = 4096 * 8 * 34 B) with non-trivial weights.
        let blocks_per_row = d / 32;
        let mut w_bytes = Vec::with_capacity(vocab * blocks_per_row * 34);
        for row in 0..vocab {
            for blk in 0..blocks_per_row {
                let scale = half::f16::from_f32(0.02 + ((row + blk) % 7) as f32 * 0.005);
                w_bytes.extend_from_slice(&scale.to_le_bytes());
                for q in 0..32 {
                    let v = ((((row * 13 + blk * 7 + q * 3) % 19) as i32) - 9) as i8;
                    w_bytes.push(v as u8);
                }
            }
        }
        let head_buf = ctx.upload(&w_bytes).expect("upload Q8_0 head");
        struct SyntheticQ8Head {
            buf: DeviceBuffer,
            rows: usize,
            k: usize,
        }
        impl crate::kernels::cuda::NativeBlocks for SyntheticQ8Head {
            fn quant(&self) -> QuantType {
                QuantType::Q80
            }
            fn k(&self) -> usize {
                self.k
            }
            fn n_rows(&self) -> usize {
                self.rows
            }
            fn buffer(&self) -> &DeviceBuffer {
                &self.buf
            }
        }
        let head = SyntheticQ8Head {
            buf: head_buf,
            rows: vocab,
            k: d,
        };
        let norm_w: Vec<f32> = (0..d)
            .map(|i| 0.8 + ((i as f32) * 0.11).sin() * 0.25)
            .collect();
        let norm_buf = ctx
            .upload(
                &norm_w
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<u8>>(),
            )
            .expect("upload norm");
        let hidden_f32: Vec<f32> = (0..m * d)
            .map(|i| ((i as f32) * 0.19).cos() * 1.4 + ((i % 11) as f32 - 5.0) * 0.1)
            .collect();
        let hidden_buf = ctx
            .upload(
                &hidden_f32
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<u8>>(),
            )
            .expect("upload hidden");
        let selected: Vec<u32> = (0..m)
            .map(|r| match r {
                0 => 0,
                1 => (sampler_vocab - 1) as u32,
                _ => ((r * 173 + 29) % sampler_vocab) as u32,
            })
            .collect();
        let fixup_bytes = ctx.gemm_q_fixup_bytes().expect("fixup bytes");
        let fixup_buf = ctx.upload(&vec![0u8; fixup_bytes]).expect("fixup");
        // Wide scratch fits all m=24 untiled rows (24 * 4096 * 4 = 384 KiB + overhead -> 2 MiB).
        let wide_scratch = ctx.upload(&vec![0u8; 2 * 1024 * 1024]).expect("wide");
        // Tight scratch fits b_untiled <= 8 (e.g. 24 * 2048 * 4 = 192 KiB + 40 KiB overhead -> 260 KiB)
        // so untiled sees b_untiled <= 8 and vocab-tiling activates at b=24, v_tile=2048!
        let tight_scratch = ctx.upload(&vec![0u8; 260 * 1024]).expect("tight");

        for mode in [ScoreHeadPrecision::GemmQ, ScoreHeadPrecision::GemmDq] {
            for softcap in [None, Some(30.0f32)] {
                let want = score_native_head_rows_batched_mode(
                    BatchedNativeHead {
                        ctx: &ctx,
                        stream: &stream,
                        hidden: hidden_buf.range(0, hidden_buf.bytes()).unwrap(),
                        d,
                        eps: 1e-6,
                        output_norm: norm_buf.range(0, norm_buf.bytes()).unwrap(),
                        head: &head,
                        scratch: wide_scratch.range(0, wide_scratch.bytes()).unwrap(),
                        fixup: Some(fixup_buf.range(0, fixup_buf.bytes()).unwrap()),
                        softcap,
                        selected: &selected,
                        sampler_vocab,
                    },
                    mode,
                )
                .expect("untiled")
                .expect("untiled Some");

                let got = score_native_head_rows_batched_mode(
                    BatchedNativeHead {
                        ctx: &ctx,
                        stream: &stream,
                        hidden: hidden_buf.range(0, hidden_buf.bytes()).unwrap(),
                        d,
                        eps: 1e-6,
                        output_norm: norm_buf.range(0, norm_buf.bytes()).unwrap(),
                        head: &head,
                        scratch: tight_scratch.range(0, tight_scratch.bytes()).unwrap(),
                        fixup: Some(fixup_buf.range(0, fixup_buf.bytes()).unwrap()),
                        softcap,
                        selected: &selected,
                        sampler_vocab,
                    },
                    mode,
                )
                .expect("tiled")
                .expect("tiled Some");

                assert_eq!(got.len(), want.len());
                for r in 0..m {
                    assert_eq!(
                        got[r].argmax, want[r].argmax,
                        "{mode:?} cap={softcap:?} row={r}"
                    );
                    assert_eq!(got[r].runner_up, want[r].runner_up);
                    assert_eq!(got[r].top.len(), want[r].top.len());
                    for k in 0..want[r].top.len() {
                        assert_eq!(got[r].top[k].token, want[r].top[k].token);
                        assert!((got[r].top[k].logprob - want[r].top[k].logprob).abs() < 1e-5);
                    }
                    assert!(
                        (got[r].selected_logprob - want[r].selected_logprob).abs() < 1e-5,
                        "{mode:?} cap={softcap:?} row={r}: lp {} vs {}",
                        got[r].selected_logprob,
                        want[r].selected_logprob
                    );
                    assert!(
                        (got[r].entropy - want[r].entropy).abs() < 1e-5,
                        "{mode:?} cap={softcap:?} row={r}: ent {} vs {}",
                        got[r].entropy,
                        want[r].entropy
                    );
                }
            }
        }
    }
}
