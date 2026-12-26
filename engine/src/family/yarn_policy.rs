//! Shared YaRN rotary position embedding (RoPE) metadata validation and scaling policy.
//!
//! Reads rotary and scaling metadata from any [`GgufHeader`] in an architecture-agnostic way
//! (`<arch>.rope.*`, `<arch>.context_length`) and rejects unsupported scaling schemes, unexpected
//! frequency-override tensors, or out-of-range parameters loudly at load time.
//!
//! All wavelength, correction-boundary, ramp, inverse-frequency, and attention-temperature
//! calculations execute in `f64` so host verification and device table generation agree to
//! machine precision.

use std::f64::consts::TAU;

use crate::{
    EngError,
    weights::{GgufHeader, MetaValue},
};

/// Standard RoPE base frequency used when a GGUF header omits `<arch>.rope.freq_base`.
pub(crate) const DEFAULT_ROPE_FREQ_BASE: f64 = 10_000.0;

/// Default YaRN fast-rotation wavelength threshold (`beta_fast`).
pub(crate) const DEFAULT_YARN_BETA_FAST: f64 = 32.0;

/// Default YaRN slow-rotation wavelength threshold (`beta_slow`).
pub(crate) const DEFAULT_YARN_BETA_SLOW: f64 = 1.0;

/// Default YaRN multiplicative attention temperature scale factor (`attn_factor`).
pub(crate) const DEFAULT_YARN_ATTN_FACTOR: f64 = 1.0;

/// Minimum denominator clamp applied to `(high - low)` in the YaRN linear ramp to avoid
/// division by zero when correction boundaries coincide.
const MIN_RAMP_SPAN: f64 = 0.001;

/// Supported RoPE scaling modes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum RopeScalingKind {
    /// Standard unscaled RoPE (`base^(-2i/d)`, `mscale = 1.0`).
    None,
    /// YaRN NTK-by-parts frequency ramp with attention temperature scaling.
    Yarn,
}

/// Optional caller-supplied YaRN scaling override extending context beyond the checkpoint's
/// trained window.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct RopeScaleOverride {
    /// Context extension scale factor (must be finite and `>= 1.0`).
    pub(crate) factor: f64,
    /// Optional trained context length override (must be `>= 1` when set; falls back to header).
    pub(crate) orig_context_len: Option<usize>,
    /// Optional fast-rotation threshold (`beta_fast`; defaults to header value or `32.0`).
    pub(crate) beta_fast: Option<f64>,
    /// Optional slow-rotation threshold (`beta_slow`; defaults to header value or `1.0`).
    pub(crate) beta_slow: Option<f64>,
    /// Optional multiplicative attention-temperature factor (defaults to header value or `1.0`).
    pub(crate) attn_factor: Option<f64>,
}

impl RopeScaleOverride {
    /// Builds a YaRN override with an explicit scale factor and standard defaults for the
    /// remaining parameters.
    pub(crate) const fn with_factor(factor: f64) -> Self {
        Self {
            factor,
            orig_context_len: None,
            beta_fast: None,
            beta_slow: None,
            attn_factor: None,
        }
    }
}

/// Maximum opt-in YaRN factor admitted via `FIFI_STEP_YARN_FACTOR`.
const MAX_ENV_YARN_FACTOR: f64 = 4.0;

/// Parses a `FIFI_STEP_YARN_FACTOR` value into an optional [`RopeScaleOverride`].
/// Returns `Ok(None)` for `1.0` (unscaled) and refuses non-finite or out-of-range (`< 1.0` or
/// `> 4.0`) values loudly.
pub(crate) fn parse_scale_override(raw: &str) -> Result<Option<RopeScaleOverride>, EngError> {
    let trimmed = raw.trim();
    let factor = trimmed.parse::<f64>().map_err(|_| {
        EngError::BadRequest(format!(
            "FIFI_STEP_YARN_FACTOR={raw:?} is not a valid floating-point factor"
        ))
    })?;
    if !factor.is_finite() || !(1.0..=MAX_ENV_YARN_FACTOR).contains(&factor) {
        return Err(EngError::BadRequest(format!(
            "FIFI_STEP_YARN_FACTOR={factor} must be finite and in 1.0..={MAX_ENV_YARN_FACTOR}"
        )));
    }
    if (factor - 1.0).abs() <= f64::EPSILON {
        return Ok(None);
    }
    Ok(Some(RopeScaleOverride::with_factor(factor)))
}

/// Reads optional `FIFI_STEP_YARN_FACTOR` (default unset / off) for opt-in YaRN context
/// extension across unified `family/step` models.
#[cfg_attr(
    not(any(feature = "native-cuda", feature = "native-metal")),
    allow(
        dead_code,
        reason = "read by CUDA/Metal recipe and serve paths; parser is unit-tested on all targets"
    )
)]
pub(crate) fn env_scale_override() -> Result<Option<RopeScaleOverride>, EngError> {
    let Some(raw) = std::env::var_os("FIFI_STEP_YARN_FACTOR") else {
        return Ok(None);
    };
    let text = raw
        .to_str()
        .ok_or_else(|| EngError::BadRequest("FIFI_STEP_YARN_FACTOR must be UTF-8".into()))?;
    parse_scale_override(text)
}

/// Scales a checkpoint's trained context ceiling by an optional [`RopeScaleOverride`], capped at
/// `1_048_576` tokens (`1M`). Returns `trained` unchanged when `override_opt` is `None`.
pub(crate) fn scaled_context_ceiling(trained: u32, override_opt: Option<RopeScaleOverride>) -> u32 {
    const HARD_CAP: u32 = 1_048_576;
    let Some(ov) = override_opt else {
        return trained;
    };
    let scaled = (f64::from(trained) * ov.factor).floor();
    if !scaled.is_finite() || scaled <= f64::from(trained) {
        return trained;
    }
    (scaled as u64).min(u64::from(HARD_CAP)) as u32
}

#[cfg_attr(
    not(all(feature = "native-cuda", target_os = "linux")),
    allow(dead_code, reason = "called by CUDA card serving")
)]
pub(crate) fn validate_routed_yarn_override(
    file: &std::path::Path,
    max_header_bytes: u64,
    arch: &str,
    has_override: bool,
) -> Result<(), EngError> {
    if !has_override {
        return Ok(());
    }
    let header = crate::weights::shared_header(file, max_header_bytes)?;
    let is_routed =
        header.meta("general.architecture") == Some(&MetaValue::String(arch.to_owned()));
    let has_yarn = matches!(
        header.meta(&format!("{arch}.rope.scaling.type")),
        Some(MetaValue::String(kind)) if kind == "yarn"
    );
    if !is_routed || has_yarn {
        return Err(EngError::BadRequest(format!(
            "FIFI_STEP_YARN_FACTOR applies only to unscaled {arch} checkpoints"
        )));
    }
    Ok(())
}

/// Builds and validates a [`YarnPolicy`] from an explicit optional [`RopeScaleOverride`].
/// Returns `Ok(None)` when `override_opt` is `None` (default unscaled path).
pub(crate) fn policy_for_override(
    arch: &str,
    rotary_dim: usize,
    head_dim: usize,
    freq_base: f64,
    trained_ctx: usize,
    override_opt: Option<RopeScaleOverride>,
) -> Result<Option<YarnPolicy>, EngError> {
    let Some(ov) = override_opt else {
        return Ok(None);
    };
    let policy = YarnPolicy::yarn(
        arch,
        rotary_dim,
        freq_base,
        ov.factor,
        ov.orig_context_len.unwrap_or(trained_ctx),
        ov.beta_fast.unwrap_or(DEFAULT_YARN_BETA_FAST),
        ov.beta_slow.unwrap_or(DEFAULT_YARN_BETA_SLOW),
        ov.attn_factor.unwrap_or(DEFAULT_YARN_ATTN_FACTOR),
    )?;
    policy.checked_for_head_dim(head_dim, arch)?;
    Ok(Some(policy))
}

/// Builds a validated [`YarnPolicy`] when `FIFI_STEP_YARN_FACTOR` is set, or `Ok(None)` when
/// unset.
#[cfg_attr(
    not(feature = "native-cuda"),
    allow(
        dead_code,
        reason = "read by CUDA mixer/step constructors; pure helper is unit-tested on all targets"
    )
)]
pub(crate) fn env_policy_for(
    arch: &str,
    rotary_dim: usize,
    head_dim: usize,
    freq_base: f64,
    trained_ctx: usize,
) -> Result<Option<YarnPolicy>, EngError> {
    policy_for_override(
        arch,
        rotary_dim,
        head_dim,
        freq_base,
        trained_ctx,
        env_scale_override()?,
    )
}

/// Uploads the YaRN `inv_freq` f32 table to the CUDA device when `policy` is `Some`.
#[cfg(feature = "native-cuda")]
pub(crate) fn upload_opt_inv_freq(
    ctx: &crate::kernels::cuda::CudaContext,
    policy: Option<&YarnPolicy>,
) -> Result<Option<crate::kernels::cuda::DeviceBuffer>, EngError> {
    let Some(policy) = policy else {
        return Ok(None);
    };
    if crate::family::mem::ResourceLedger::cuda_worker_set_arc(std::slice::from_ref(ctx))?.is_some()
    {
        return Err(EngError::MemoryPlan(
            "worker rotary tables require a complete CUDA group".into(),
        ));
    }
    let table = policy.inv_freqs_f32();
    let mut bytes = Vec::with_capacity(table.len() * 4);
    for v in table {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    Ok(Some(ctx.upload(&bytes)?))
}

/// Returns the full device range of an optional uploaded `inv_freq` table.
#[cfg(feature = "native-cuda")]
pub(crate) fn inv_freq_range(
    buf: Option<&crate::kernels::cuda::DeviceBuffer>,
) -> Result<Option<crate::kernels::cuda::DeviceRange<'_>>, EngError> {
    buf.map(|b| b.range(0, b.bytes())).transpose()
}

fn is_builtin_scaling_kind(kind: &str) -> bool {
    !kind.is_empty() && !kind.eq_ignore_ascii_case("none") && !kind.eq_ignore_ascii_case("default")
}

fn gguf_override_allowed(
    header: &GgufHeader,
    arch: &str,
    override_active: bool,
) -> Result<(), EngError> {
    if !override_active {
        return Ok(());
    }
    if let Some(MetaValue::String(kind)) = header.meta(&format!("{arch}.rope.scaling.type"))
        && is_builtin_scaling_kind(kind)
    {
        return Err(EngError::BadRequest(format!(
            "FIFI_STEP_YARN_FACTOR cannot override {arch} checkpoints with built-in {kind:?} RoPE scaling"
        )));
    }
    Ok(())
}

/// Fails closed when `FIFI_STEP_YARN_FACTOR` is set on a GGUF checkpoint that already declares
/// built-in RoPE scaling (`<arch>.rope.scaling.type` other than `"none"` / `"default"`).
pub(crate) fn check_gguf_override_allowed(header: &GgufHeader, arch: &str) -> Result<(), EngError> {
    gguf_override_allowed(header, arch, env_scale_override()?.is_some())
}

fn hf_scaling_kind(v: &serde_json::Value) -> Option<&str> {
    v.get("rope_parameters")
        .and_then(|r| r.get("rope_type").or_else(|| r.get("type")))
        .and_then(|s| s.as_str())
        .filter(|k| is_builtin_scaling_kind(k))
        .or_else(|| {
            v.get("rope_scaling")
                .and_then(|r| r.get("rope_type").or_else(|| r.get("type")))
                .and_then(|s| s.as_str())
                .filter(|k| is_builtin_scaling_kind(k))
        })
}

fn hf_config_override_allowed(
    config: &[u8],
    arch: &str,
    override_active: bool,
) -> Result<(), EngError> {
    if !override_active {
        return Ok(());
    }
    let parsed: serde_json::Value = serde_json::from_slice(config)
        .map_err(|e| checkpoint_err(format!("invalid {arch} config.json: {e}")))?;
    let text = parsed.get("text_config").unwrap_or(&parsed);
    if let Some(kind) = hf_scaling_kind(&parsed).or_else(|| hf_scaling_kind(text)) {
        return Err(EngError::BadRequest(format!(
            "FIFI_STEP_YARN_FACTOR cannot override {arch} checkpoints with built-in {kind:?} RoPE scaling"
        )));
    }
    Ok(())
}

/// Fails closed when `FIFI_STEP_YARN_FACTOR` is set on a HuggingFace `config.json` checkpoint
/// that already declares built-in RoPE scaling (`rope_parameters` or `rope_scaling` with a type
/// other than `"none"` / `"default"`).
#[cfg_attr(not(feature = "native-cuda"), allow(dead_code))]
pub(crate) fn check_hf_config_override_allowed(config: &[u8], arch: &str) -> Result<(), EngError> {
    hf_config_override_allowed(config, arch, env_scale_override()?.is_some())
}

/// Explicit summary of active RoPE scaling parameters for run reports and scorecards.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct YarnReport {
    /// Whether YaRN frequency scaling is actively extending context (`factor > 1.0`).
    pub(crate) scaled: bool,
    /// Active RoPE scale factor (`1.0` when unscaled).
    pub(crate) factor: f64,
    /// Original trained context length in tokens.
    pub(crate) orig_context_len: usize,
    /// Effective context length in tokens under this policy.
    pub(crate) effective_context_len: usize,
    /// Attention temperature multiplier (`1.0` when unscaled with default `attn_factor`).
    pub(crate) mscale: f64,
}

/// Validated RoPE scaling policy derived from a GGUF checkpoint header and optional caller
/// override.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct YarnPolicy {
    arch: String,
    kind: RopeScalingKind,
    rotary_dim: usize,
    freq_base: f64,
    factor: f64,
    orig_context_len: usize,
    effective_context_len: usize,
    beta_fast: f64,
    beta_slow: f64,
    attn_factor: f64,
    mscale: f64,
}

impl YarnPolicy {
    /// Reads and validates RoPE metadata from `header` using `general.architecture` as the
    /// metadata prefix, optionally applying a caller [`RopeScaleOverride`].
    pub(crate) fn from_header(
        header: &GgufHeader,
        scale_override: Option<RopeScaleOverride>,
    ) -> Result<Self, EngError> {
        let arch = match header.meta("general.architecture") {
            Some(MetaValue::String(name)) if !name.is_empty() => name.as_str(),
            Some(MetaValue::String(_)) => {
                return Err(checkpoint_err("metadata key general.architecture is empty"));
            }
            Some(_) => {
                return Err(checkpoint_err(
                    "metadata key general.architecture is not a string",
                ));
            }
            None => {
                return Err(checkpoint_err(
                    "metadata key general.architecture is missing",
                ));
            }
        };
        Self::from_header_for_arch(header, arch, scale_override)
    }

    /// Reads and validates RoPE metadata from `header` under the explicit architecture prefix
    /// `arch`, optionally applying a caller [`RopeScaleOverride`].
    pub(crate) fn from_header_for_arch(
        header: &GgufHeader,
        arch: &str,
        scale_override: Option<RopeScaleOverride>,
    ) -> Result<Self, EngError> {
        if arch.is_empty() {
            return Err(bad_request("architecture prefix must be non-empty"));
        }
        reject_rope_freq_override_tensors(header)?;

        let (rotary_dim, freq_base, header_context_len) = read_header_core_params(header, arch)?;
        let scaling = read_header_scaling_params(header, arch)?;
        let base_orig_ctx = scaling.orig_ctx.or(header_context_len);
        let ctx_keys = (
            format!("{arch}.rope.scaling.original_context_length"),
            format!("{arch}.context_length"),
        );
        let resolved = match scale_override {
            Some(ov) => {
                resolve_rope_override(ov, &scaling, base_orig_ctx, (&ctx_keys.0, &ctx_keys.1))?
            }
            None => resolve_header_rope(&scaling, base_orig_ctx, (&ctx_keys.0, &ctx_keys.1))?,
        };
        let effective_context_len = compute_effective_context_len(
            resolved.kind,
            resolved.orig_context_len,
            resolved.factor,
        )?;
        let mscale = compute_mscale(resolved.kind, resolved.factor, resolved.attn_factor);

        Ok(Self {
            arch: arch.to_owned(),
            kind: resolved.kind,
            rotary_dim,
            freq_base,
            factor: resolved.factor,
            orig_context_len: resolved.orig_context_len,
            effective_context_len,
            beta_fast: resolved.beta_fast,
            beta_slow: resolved.beta_slow,
            attn_factor: resolved.attn_factor,
            mscale,
        })
    }

    /// Directly constructs a validated unscaled RoPE policy.
    pub(crate) fn unscaled(
        arch: impl Into<String>,
        rotary_dim: usize,
        freq_base: f64,
        context_len: usize,
    ) -> Result<Self, EngError> {
        validate_direct_params(
            rotary_dim,
            freq_base,
            1.0,
            context_len,
            DEFAULT_YARN_BETA_FAST,
            DEFAULT_YARN_BETA_SLOW,
            DEFAULT_YARN_ATTN_FACTOR,
        )?;
        Ok(Self {
            arch: arch.into(),
            kind: RopeScalingKind::None,
            rotary_dim,
            freq_base,
            factor: 1.0,
            orig_context_len: context_len,
            effective_context_len: context_len,
            beta_fast: DEFAULT_YARN_BETA_FAST,
            beta_slow: DEFAULT_YARN_BETA_SLOW,
            attn_factor: DEFAULT_YARN_ATTN_FACTOR,
            mscale: 1.0,
        })
    }

    /// Directly constructs a validated YaRN scaling policy.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn yarn(
        arch: impl Into<String>,
        rotary_dim: usize,
        freq_base: f64,
        factor: f64,
        orig_context_len: usize,
        beta_fast: f64,
        beta_slow: f64,
        attn_factor: f64,
    ) -> Result<Self, EngError> {
        validate_direct_params(
            rotary_dim,
            freq_base,
            factor,
            orig_context_len,
            beta_fast,
            beta_slow,
            attn_factor,
        )?;
        let kind = if factor > 1.0 {
            RopeScalingKind::Yarn
        } else {
            RopeScalingKind::None
        };
        let effective_context_len = if factor > 1.0 {
            let scaled = ((orig_context_len as f64) * factor).floor();
            if !scaled.is_finite() || scaled > usize::MAX as f64 {
                return Err(bad_request("scaled context length overflows usize"));
            }
            scaled as usize
        } else {
            orig_context_len
        };
        let mscale = compute_mscale(kind, factor, attn_factor);
        Ok(Self {
            arch: arch.into(),
            kind,
            rotary_dim,
            freq_base,
            factor,
            orig_context_len,
            effective_context_len,
            beta_fast,
            beta_slow,
            attn_factor,
            mscale,
        })
    }

    pub(crate) fn arch(&self) -> &str {
        &self.arch
    }

    pub(crate) const fn kind(&self) -> RopeScalingKind {
        self.kind
    }

    pub(crate) const fn rotary_dim(&self) -> usize {
        self.rotary_dim
    }

    /// Number of rotary dimension pairs (`rotary_dim / 2`).
    pub(crate) const fn pair_count(&self) -> usize {
        self.rotary_dim / 2
    }

    pub(crate) const fn freq_base(&self) -> f64 {
        self.freq_base
    }

    pub(crate) const fn factor(&self) -> f64 {
        self.factor
    }

    pub(crate) const fn orig_context_len(&self) -> usize {
        self.orig_context_len
    }

    pub(crate) const fn effective_context_len(&self) -> usize {
        self.effective_context_len
    }

    pub(crate) const fn beta_fast(&self) -> f64 {
        self.beta_fast
    }

    pub(crate) const fn beta_slow(&self) -> f64 {
        self.beta_slow
    }

    pub(crate) const fn attn_factor(&self) -> f64 {
        self.attn_factor
    }

    /// Attention temperature multiplier (`mscale`).
    pub(crate) const fn mscale(&self) -> f64 {
        self.mscale
    }

    /// Scaled attention logit multiplier `(mscale^2) / sqrt(head_dim)` for scoring kernels when
    /// `attn_prep` does not pre-scale Q and K by `mscale`. Equals `1 / sqrt(head_dim)` when
    /// unscaled.
    pub(crate) fn attn_scale(&self, head_dim: usize) -> f32 {
        ((self.mscale * self.mscale) / (head_dim as f64).sqrt()) as f32
    }

    /// Whether YaRN scaling is actively extending context (`factor > 1.0`).
    pub(crate) const fn is_scaled(&self) -> bool {
        matches!(self.kind, RopeScalingKind::Yarn) && self.factor > 1.0
    }

    /// Computes the `(low, high)` YaRN correction-band pair indices:
    /// `low = floor(corr_dim(beta_fast, ...)).max(0.0)` and
    /// `high = ceil(corr_dim(beta_slow, ...)).min(rotary_dim - 1)`.
    pub(crate) fn corr_range(&self) -> (f64, f64) {
        let low = corr_dim(
            self.beta_fast,
            self.rotary_dim,
            self.freq_base,
            self.orig_context_len,
        )
        .floor()
        .max(0.0);
        let high = corr_dim(
            self.beta_slow,
            self.rotary_dim,
            self.freq_base,
            self.orig_context_len,
        )
        .ceil()
        .min((self.rotary_dim - 1) as f64);
        (low, high)
    }

    /// Computes the YaRN linear blend ramp `gamma(i)` in `[0.0, 1.0]` for rotary pair `i`.
    ///
    /// - `gamma = 0.0` (high-frequency pairs `i <= low`): pure extrapolation (`base^(-2i/d)`).
    /// - `gamma = 1.0` (low-frequency pairs `i >= high`): full interpolation (`base^(-2i/d) / factor`).
    /// - Unscaled policies always return `0.0`.
    pub(crate) fn ramp_gamma(&self, pair_index: usize) -> f64 {
        if !self.is_scaled() {
            return 0.0;
        }
        let (low, high) = self.corr_range();
        let span = (high - low).max(MIN_RAMP_SPAN);
        ((pair_index as f64 - low) / span).clamp(0.0, 1.0)
    }

    /// Computes the exact per-pair inverse frequency table in `f64` of length `rotary_dim / 2`.
    ///
    /// For pair `i`:
    /// - `extra = base^(-2*i / rotary_dim)`
    /// - `inter = extra / factor`
    /// - `inv_freq[i] = extra * (1.0 - gamma(i)) + inter * gamma(i)`
    pub(crate) fn inv_freqs(&self) -> Vec<f64> {
        self.inv_freq_iter().collect()
    }

    pub(crate) fn inv_freq_iter(&self) -> impl Iterator<Item = f64> + '_ {
        let pairs = self.pair_count();
        let dim_f = self.rotary_dim as f64;
        let scaled = self.is_scaled();
        let (low, high) = if scaled {
            self.corr_range()
        } else {
            (0.0, 0.0)
        };
        let span = (high - low).max(MIN_RAMP_SPAN);

        (0..pairs).map(move |i| {
            let extra = self.freq_base.powf(-2.0 * (i as f64) / dim_f);
            if scaled {
                let gamma = ((i as f64 - low) / span).clamp(0.0, 1.0);
                let inter = extra / self.factor;
                extra * (1.0 - gamma) + inter * gamma
            } else {
                extra
            }
        })
    }

    /// Computes the per-pair inverse frequency table narrowed to `f32` for device upload.
    pub(crate) fn inv_freqs_f32(&self) -> Vec<f32> {
        self.inv_freqs().into_iter().map(|v| v as f32).collect()
    }

    /// Verifies that a candidate inverse-frequency table matches [`Self::inv_freqs`] within
    /// `abs_tol` on every pair. Detects inverted, shifted, or mis-scaled ramps loudly.
    pub(crate) fn verify_inv_freqs(&self, candidate: &[f64], abs_tol: f64) -> Result<(), EngError> {
        if !abs_tol.is_finite() || abs_tol < 0.0 {
            return Err(bad_request(format!(
                "verify_inv_freqs tolerance {abs_tol} must be finite and >= 0.0"
            )));
        }
        let expected = self.inv_freqs();
        if candidate.len() != expected.len() {
            return Err(bad_request(format!(
                "yarn inv_freq table length mismatch: got {}, expected {}",
                candidate.len(),
                expected.len()
            )));
        }
        for (idx, (&got, &want)) in candidate.iter().zip(expected.iter()).enumerate() {
            if !got.is_finite() {
                return Err(bad_request(format!(
                    "yarn inv_freq[{idx}] is non-finite ({got})"
                )));
            }
            let diff = (got - want).abs();
            if diff > abs_tol {
                return Err(bad_request(format!(
                    "yarn inv_freq[{idx}] mismatch: got {got:.12e}, expected {want:.12e} \
                     (abs diff {diff:.12e} > tol {abs_tol:.12e})"
                )));
            }
        }
        Ok(())
    }

    /// Produces a [`YarnReport`] tagging whether this run uses YaRN scaling and its exact
    /// effective context and attention temperature.
    pub(crate) const fn report(&self) -> YarnReport {
        YarnReport {
            scaled: self.is_scaled(),
            factor: self.factor,
            orig_context_len: self.orig_context_len,
            effective_context_len: self.effective_context_len,
            mscale: self.mscale,
        }
    }

    /// Validates that `rotary_dim` fits within a head of width `head_dim` and that narrowed `f32`
    /// rotary parameters remain finite and in range for device table construction.
    pub(crate) fn checked_for_head_dim(&self, head_dim: usize, arch: &str) -> Result<(), EngError> {
        if head_dim == 0 || self.rotary_dim > head_dim {
            return Err(EngError::Checkpoint(format!(
                "{arch}: rope.dimension_count ({}) exceeds head_dim ({head_dim})",
                self.rotary_dim
            )));
        }
        let freq_base = self.freq_base as f32;
        let factor = self.factor as f32;
        if !freq_base.is_finite() || freq_base <= 1.0 || !factor.is_finite() || factor < 1.0 {
            return Err(EngError::Checkpoint(format!(
                "{arch}: rotary parameters are out of f32 range"
            )));
        }
        Ok(())
    }
}

/// Exact YaRN correction dimension index for `num_rotations` cycles over `max_pos` positions:
///
/// `corr_dim(r, d, b, L) = (d * ln(L / (r * 2*pi))) / (2 * ln(b))`.
pub(crate) fn corr_dim(num_rotations: f64, dim: usize, base: f64, max_pos: usize) -> f64 {
    ((dim as f64) * ((max_pos as f64) / (num_rotations * TAU)).ln()) / (2.0 * base.ln())
}

/// Computes YaRN attention temperature multiplier `mscale`:
/// `attn_factor * (0.1 * ln(factor) + 1.0)` when scaled, or `attn_factor` (default `1.0`) when
/// unscaled.
fn compute_mscale(kind: RopeScalingKind, factor: f64, attn_factor: f64) -> f64 {
    match kind {
        RopeScalingKind::None => attn_factor,
        RopeScalingKind::Yarn if factor > 1.0 => attn_factor * (0.1 * factor.ln() + 1.0),
        RopeScalingKind::Yarn => attn_factor,
    }
}

struct HeaderScalingParams {
    kind: RopeScalingKind,
    factor: Option<f64>,
    orig_ctx: Option<usize>,
    beta_fast: f64,
    beta_slow: f64,
    attn_factor: Option<f64>,
}

struct ResolvedRopeParams {
    kind: RopeScalingKind,
    factor: f64,
    orig_context_len: usize,
    beta_fast: f64,
    beta_slow: f64,
    attn_factor: f64,
}

fn reject_rope_freq_override_tensors(header: &GgufHeader) -> Result<(), EngError> {
    // Refuse unexpected per-dimension frequency override tensors loudly: YaRN scaling
    // computes inverse frequencies analytically and must not silently ignore stored tables.
    for tensor in header.tensors() {
        let name = tensor.name();
        if name == "rope_freqs.weight" || name.ends_with(".rope_freqs.weight") {
            return Err(checkpoint_err(format!(
                "unsupported frequency-override tensor {name:?} is present in checkpoint"
            )));
        }
    }
    Ok(())
}

fn read_header_core_params(
    header: &GgufHeader,
    arch: &str,
) -> Result<(usize, f64, Option<usize>), EngError> {
    let dim_key = format!("{arch}.rope.dimension_count");
    let rotary_dim = require_positive_usize(header, &dim_key)?;
    if !rotary_dim.is_multiple_of(2) {
        return Err(checkpoint_err(format!(
            "metadata key {dim_key} is {rotary_dim}, which must be an even positive integer"
        )));
    }
    let base_key = format!("{arch}.rope.freq_base");
    let freq_base = optional_float(header, &base_key)?.unwrap_or(DEFAULT_ROPE_FREQ_BASE);
    if !freq_base.is_finite() || freq_base <= 1.0 {
        return Err(checkpoint_err(format!(
            "metadata key {base_key} is {freq_base}, expected a finite value > 1.0"
        )));
    }
    let ctx_key = format!("{arch}.context_length");
    let header_context_len = optional_usize(header, &ctx_key)?;
    if header_context_len == Some(0) {
        return Err(checkpoint_err(format!(
            "metadata key {ctx_key} is 0, expected a positive integer"
        )));
    }
    Ok((rotary_dim, freq_base, header_context_len))
}

fn read_header_rope_kind(header: &GgufHeader, type_key: &str) -> Result<RopeScalingKind, EngError> {
    match header.meta(type_key) {
        None => Ok(RopeScalingKind::None),
        Some(MetaValue::String(kind)) if kind == "none" => Ok(RopeScalingKind::None),
        Some(MetaValue::String(kind)) if kind == "yarn" => Ok(RopeScalingKind::Yarn),
        Some(MetaValue::String(other)) => Err(checkpoint_err(format!(
            "unsupported metadata key {type_key} = {other:?}; only \"none\" and \"yarn\" are supported"
        ))),
        Some(_) => Err(checkpoint_err(format!(
            "metadata key {type_key} must be a string"
        ))),
    }
}

fn read_header_scaling_params(
    header: &GgufHeader,
    arch: &str,
) -> Result<HeaderScalingParams, EngError> {
    let type_key = format!("{arch}.rope.scaling.type");
    let kind = read_header_rope_kind(header, &type_key)?;

    let factor_key = format!("{arch}.rope.scaling.factor");
    let factor = optional_float(header, &factor_key)?;
    if let Some(f) = factor
        && (!f.is_finite() || f < 1.0)
    {
        return Err(checkpoint_err(format!(
            "metadata key {factor_key} is {f}, expected a finite value >= 1.0"
        )));
    }

    let orig_ctx_key = format!("{arch}.rope.scaling.original_context_length");
    let orig_ctx = optional_usize(header, &orig_ctx_key)?;
    if orig_ctx == Some(0) {
        return Err(checkpoint_err(format!(
            "metadata key {orig_ctx_key} is 0, expected a positive integer"
        )));
    }

    let beta_fast_key = format!("{arch}.rope.scaling.yarn_beta_fast");
    let beta_fast_alt = format!("{arch}.rope.scaling.beta_fast");
    let header_beta_fast = optional_float_pair(header, &beta_fast_key, &beta_fast_alt)?;
    let beta_slow_key = format!("{arch}.rope.scaling.yarn_beta_slow");
    let beta_slow_alt = format!("{arch}.rope.scaling.beta_slow");
    let header_beta_slow = optional_float_pair(header, &beta_slow_key, &beta_slow_alt)?;

    let attn_key = format!("{arch}.rope.scaling.attn_factor");
    let attn_factor = optional_float(header, &attn_key)?;
    if let Some(a) = attn_factor
        && (!a.is_finite() || a <= 0.0)
    {
        return Err(checkpoint_err(format!(
            "metadata key {attn_key} is {a}, expected a finite positive value"
        )));
    }

    validate_header_scaling_consistency(kind, factor, &type_key, &factor_key)?;
    let beta_fast = header_beta_fast.unwrap_or(DEFAULT_YARN_BETA_FAST);
    let beta_slow = header_beta_slow.unwrap_or(DEFAULT_YARN_BETA_SLOW);
    if !beta_fast.is_finite() || beta_fast <= 0.0 {
        return Err(checkpoint_err(format!(
            "metadata key {beta_fast_key} is {beta_fast}, expected a finite positive value"
        )));
    }
    if !beta_slow.is_finite() || beta_slow <= 0.0 {
        return Err(checkpoint_err(format!(
            "metadata key {beta_slow_key} is {beta_slow}, expected a finite positive value"
        )));
    }
    if beta_fast <= beta_slow {
        return Err(checkpoint_err(format!(
            "metadata keys {beta_fast_key} ({beta_fast}) must exceed {beta_slow_key} ({beta_slow})"
        )));
    }

    Ok(HeaderScalingParams {
        kind,
        factor,
        orig_ctx,
        beta_fast,
        beta_slow,
        attn_factor,
    })
}

fn validate_header_scaling_consistency(
    kind: RopeScalingKind,
    factor: Option<f64>,
    type_key: &str,
    factor_key: &str,
) -> Result<(), EngError> {
    match kind {
        RopeScalingKind::None => {
            if let Some(f) = factor
                && (f - 1.0).abs() > f64::EPSILON
            {
                return Err(checkpoint_err(format!(
                    "metadata key {factor_key} is {f} without {type_key} = \"yarn\""
                )));
            }
        }
        RopeScalingKind::Yarn => {
            if factor.is_none() {
                return Err(checkpoint_err(format!(
                    "metadata key {factor_key} is required when {type_key} = \"yarn\""
                )));
            }
        }
    }
    Ok(())
}

fn require_base_orig_ctx(
    base_orig_ctx: Option<usize>,
    ctx_keys: (&str, &str),
) -> Result<usize, EngError> {
    let (orig_ctx_key, ctx_key) = ctx_keys;
    base_orig_ctx.ok_or_else(|| {
        checkpoint_err(format!(
            "neither {orig_ctx_key} nor {ctx_key} is present to determine original context length"
        ))
    })
}

fn resolve_rope_override(
    ov: RopeScaleOverride,
    header: &HeaderScalingParams,
    base_orig_ctx: Option<usize>,
    ctx_keys: (&str, &str),
) -> Result<ResolvedRopeParams, EngError> {
    if !ov.factor.is_finite() || ov.factor < 1.0 {
        return Err(bad_request(format!(
            "rope scale override factor {} must be finite and >= 1.0",
            ov.factor
        )));
    }
    let orig_context_len = match ov.orig_context_len {
        Some(0) => {
            return Err(bad_request(
                "rope scale override orig_context_len must be >= 1",
            ));
        }
        Some(n) => n,
        None => require_base_orig_ctx(base_orig_ctx, ctx_keys)?,
    };
    let beta_fast = ov.beta_fast.unwrap_or(header.beta_fast);
    let beta_slow = ov.beta_slow.unwrap_or(header.beta_slow);
    if !beta_fast.is_finite() || beta_fast <= 0.0 {
        return Err(bad_request(format!(
            "rope scale override beta_fast {beta_fast} must be finite and > 0.0"
        )));
    }
    if !beta_slow.is_finite() || beta_slow <= 0.0 {
        return Err(bad_request(format!(
            "rope scale override beta_slow {beta_slow} must be finite and > 0.0"
        )));
    }
    if beta_fast <= beta_slow {
        return Err(bad_request(format!(
            "rope scale override beta_fast ({beta_fast}) must exceed beta_slow ({beta_slow})"
        )));
    }
    let attn_factor = ov
        .attn_factor
        .or(header.attn_factor)
        .unwrap_or(DEFAULT_YARN_ATTN_FACTOR);
    if !attn_factor.is_finite() || attn_factor <= 0.0 {
        return Err(bad_request(format!(
            "rope scale override attn_factor {attn_factor} must be finite and > 0.0"
        )));
    }
    let kind = if ov.factor > 1.0 {
        RopeScalingKind::Yarn
    } else {
        RopeScalingKind::None
    };
    Ok(ResolvedRopeParams {
        kind,
        factor: ov.factor,
        orig_context_len,
        beta_fast,
        beta_slow,
        attn_factor,
    })
}

fn resolve_header_rope(
    header: &HeaderScalingParams,
    base_orig_ctx: Option<usize>,
    ctx_keys: (&str, &str),
) -> Result<ResolvedRopeParams, EngError> {
    let orig_context_len = require_base_orig_ctx(base_orig_ctx, ctx_keys)?;
    let attn_factor = header.attn_factor.unwrap_or(DEFAULT_YARN_ATTN_FACTOR);
    let factor = match header.kind {
        RopeScalingKind::None => 1.0,
        RopeScalingKind::Yarn => header.factor.expect("validated above"),
    };
    Ok(ResolvedRopeParams {
        kind: header.kind,
        factor,
        orig_context_len,
        beta_fast: header.beta_fast,
        beta_slow: header.beta_slow,
        attn_factor,
    })
}

fn compute_effective_context_len(
    kind: RopeScalingKind,
    orig_context_len: usize,
    factor: f64,
) -> Result<usize, EngError> {
    match kind {
        RopeScalingKind::None => Ok(orig_context_len),
        RopeScalingKind::Yarn => {
            let scaled = ((orig_context_len as f64) * factor).floor();
            if !scaled.is_finite() || scaled < orig_context_len as f64 {
                return Err(bad_request(format!(
                    "scaled context length ({orig_context_len} * {factor}) is invalid"
                )));
            }
            if scaled > usize::MAX as f64 {
                return Err(bad_request("scaled context length overflows usize"));
            }
            Ok(scaled as usize)
        }
    }
}

fn validate_direct_params(
    rotary_dim: usize,
    freq_base: f64,
    factor: f64,
    orig_context_len: usize,
    beta_fast: f64,
    beta_slow: f64,
    attn_factor: f64,
) -> Result<(), EngError> {
    if rotary_dim == 0 || !rotary_dim.is_multiple_of(2) {
        return Err(bad_request(format!(
            "rotary_dim {rotary_dim} must be an even positive integer"
        )));
    }
    if !freq_base.is_finite() || freq_base <= 1.0 {
        return Err(bad_request(format!(
            "freq_base {freq_base} must be finite and > 1.0"
        )));
    }
    if !factor.is_finite() || factor < 1.0 {
        return Err(bad_request(format!(
            "scale factor {factor} must be finite and >= 1.0"
        )));
    }
    if orig_context_len == 0 {
        return Err(bad_request("orig_context_len must be >= 1"));
    }
    if !beta_fast.is_finite() || beta_fast <= 0.0 {
        return Err(bad_request(format!(
            "beta_fast {beta_fast} must be finite and > 0.0"
        )));
    }
    if !beta_slow.is_finite() || beta_slow <= 0.0 {
        return Err(bad_request(format!(
            "beta_slow {beta_slow} must be finite and > 0.0"
        )));
    }
    if beta_fast <= beta_slow {
        return Err(bad_request(format!(
            "beta_fast ({beta_fast}) must exceed beta_slow ({beta_slow})"
        )));
    }
    if !attn_factor.is_finite() || attn_factor <= 0.0 {
        return Err(bad_request(format!(
            "attn_factor {attn_factor} must be finite and > 0.0"
        )));
    }
    Ok(())
}

fn checkpoint_err(msg: impl Into<String>) -> EngError {
    EngError::Checkpoint(format!("yarn policy: {}", msg.into()))
}

fn bad_request(msg: impl Into<String>) -> EngError {
    EngError::BadRequest(format!("yarn policy: {}", msg.into()))
}

fn optional_usize(header: &GgufHeader, key: &str) -> Result<Option<usize>, EngError> {
    let Some(value) = header.meta(key) else {
        return Ok(None);
    };
    let raw: u64 = match *value {
        MetaValue::U8(v) => u64::from(v),
        MetaValue::U16(v) => u64::from(v),
        MetaValue::U32(v) => u64::from(v),
        MetaValue::U64(v) => v,
        MetaValue::I8(v) => u64::try_from(v)
            .map_err(|_| checkpoint_err(format!("metadata key {key} is negative ({v})")))?,
        MetaValue::I16(v) => u64::try_from(v)
            .map_err(|_| checkpoint_err(format!("metadata key {key} is negative ({v})")))?,
        MetaValue::I32(v) => u64::try_from(v)
            .map_err(|_| checkpoint_err(format!("metadata key {key} is negative ({v})")))?,
        MetaValue::I64(v) => u64::try_from(v)
            .map_err(|_| checkpoint_err(format!("metadata key {key} is negative ({v})")))?,
        _ => {
            return Err(checkpoint_err(format!(
                "metadata key {key} must be an integer"
            )));
        }
    };
    let parsed = usize::try_from(raw)
        .map_err(|_| checkpoint_err(format!("metadata key {key} ({raw}) overflows usize")))?;
    Ok(Some(parsed))
}

fn require_positive_usize(header: &GgufHeader, key: &str) -> Result<usize, EngError> {
    match optional_usize(header, key)? {
        None => Err(checkpoint_err(format!("metadata key {key} is missing"))),
        Some(0) => Err(checkpoint_err(format!(
            "metadata key {key} is 0, expected a positive integer"
        ))),
        Some(n) => Ok(n),
    }
}

fn optional_float(header: &GgufHeader, key: &str) -> Result<Option<f64>, EngError> {
    let Some(value) = header.meta(key) else {
        return Ok(None);
    };
    match *value {
        MetaValue::F32(v) => Ok(Some(f64::from(v))),
        MetaValue::F64(v) => Ok(Some(v)),
        _ => Err(checkpoint_err(format!(
            "metadata key {key} must be a floating-point number"
        ))),
    }
}

fn optional_float_pair(
    header: &GgufHeader,
    primary: &str,
    fallback: &str,
) -> Result<Option<f64>, EngError> {
    let a = optional_float(header, primary)?;
    let b = optional_float(header, fallback)?;
    match (a, b) {
        (Some(va), Some(vb)) => {
            if (va - vb).abs() > 1e-6 {
                return Err(checkpoint_err(format!(
                    "metadata keys {primary} ({va}) and {fallback} ({vb}) disagree"
                )));
            }
            Ok(Some(va))
        }
        (Some(v), None) | (None, Some(v)) => Ok(Some(v)),
        (None, None) => Ok(None),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::weights::GgufType;

    struct Kv {
        bytes: Vec<u8>,
    }

    fn sized(s: &str) -> Vec<u8> {
        let mut out = (s.len() as u64).to_le_bytes().to_vec();
        out.extend_from_slice(s.as_bytes());
        out
    }

    fn kv_str(key: &str, val: &str) -> Kv {
        let mut bytes = sized(key);
        bytes.extend_from_slice(&8u32.to_le_bytes());
        bytes.extend_from_slice(&sized(val));
        Kv { bytes }
    }

    fn kv_u32(key: &str, val: u32) -> Kv {
        let mut bytes = sized(key);
        bytes.extend_from_slice(&4u32.to_le_bytes());
        bytes.extend_from_slice(&val.to_le_bytes());
        Kv { bytes }
    }

    fn kv_f32(key: &str, val: f32) -> Kv {
        let mut bytes = sized(key);
        bytes.extend_from_slice(&6u32.to_le_bytes());
        bytes.extend_from_slice(&val.to_le_bytes());
        Kv { bytes }
    }

    fn kv_f64(key: &str, val: f64) -> Kv {
        let mut bytes = sized(key);
        bytes.extend_from_slice(&12u32.to_le_bytes());
        bytes.extend_from_slice(&val.to_le_bytes());
        Kv { bytes }
    }

    fn build_header(kvs: &[Kv], tensors: &[(&str, GgufType, &[u64])]) -> GgufHeader {
        let mut out = b"GGUF".to_vec();
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
        for kv in kvs {
            out.extend_from_slice(&kv.bytes);
        }
        let mut offset = 0usize;
        for (name, ty, dims) in tensors {
            out.extend_from_slice(&sized(name));
            out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for dim in *dims {
                out.extend_from_slice(&dim.to_le_bytes());
            }
            out.extend_from_slice(&ty.id().to_le_bytes());
            out.extend_from_slice(&(offset as u64).to_le_bytes());
            let elems: u64 = dims.iter().product();
            let payload = ((elems / ty.block_elems()) * ty.block_bytes()) as usize;
            offset = (offset + payload).div_ceil(32) * 32;
        }
        if !tensors.is_empty() {
            out.resize(out.len().div_ceil(32) * 32, 0);
            out.resize(out.len() + offset, 0);
        }
        GgufHeader::from_bytes(&out, out.len() as u64, 1 << 20).expect("valid synthetic GGUF")
    }

    #[test]
    fn unscaled_header_produces_exact_base_frequencies_and_unit_mscale() {
        let header = build_header(
            &[
                kv_str("general.architecture", "qwen35moe"),
                kv_u32("qwen35moe.rope.dimension_count", 64),
                kv_f32("qwen35moe.rope.freq_base", 1_000_000.0),
                kv_u32("qwen35moe.context_length", 32_768),
            ],
            &[],
        );

        let policy = YarnPolicy::from_header(&header, None).expect("unscaled header passes");
        assert_eq!(policy.arch(), "qwen35moe");
        assert_eq!(policy.kind(), RopeScalingKind::None);
        assert!(!policy.is_scaled());
        assert_eq!(policy.rotary_dim(), 64);
        assert_eq!(policy.pair_count(), 32);
        assert_eq!(policy.mscale(), 1.0);
        assert_eq!(
            policy.report(),
            YarnReport {
                scaled: false,
                factor: 1.0,
                orig_context_len: 32_768,
                effective_context_len: 32_768,
                mscale: 1.0,
            }
        );

        let freqs = policy.inv_freqs();
        assert_eq!(freqs.len(), 32);
        for (i, &freq) in freqs.iter().enumerate() {
            let expected = 1_000_000.0_f64.powf(-2.0 * (i as f64) / 64.0);
            assert!(
                (freq - expected).abs() < 1e-15,
                "pair {i}: got {freq}, expected {expected}"
            );
            assert_eq!(policy.ramp_gamma(i), 0.0);
        }
        policy.verify_inv_freqs(&freqs, 1e-15).expect("self-verify");
    }

    #[test]
    fn yarn_band_math_matches_closed_form_reference_for_factor_2_and_4_and_rejects_wrong_ramps() {
        let dim = 128usize;
        let base = 10_000.0_f64;
        let orig_ctx = 4_096usize;

        for factor in [2.0_f64, 4.0_f64] {
            let header = build_header(
                &[
                    kv_str("general.architecture", "dense_step"),
                    kv_u32("dense_step.rope.dimension_count", dim as u32),
                    kv_f64("dense_step.rope.freq_base", base),
                    kv_u32(
                        "dense_step.context_length",
                        (orig_ctx as f64 * factor) as u32,
                    ),
                    kv_str("dense_step.rope.scaling.type", "yarn"),
                    kv_f64("dense_step.rope.scaling.factor", factor),
                    kv_u32(
                        "dense_step.rope.scaling.original_context_length",
                        orig_ctx as u32,
                    ),
                ],
                &[],
            );

            let policy = YarnPolicy::from_header(&header, None).expect("valid yarn header");
            assert_eq!(policy.kind(), RopeScalingKind::Yarn);
            assert!(policy.is_scaled());

            // Closed-form reference calculation.
            let expected_low = ((dim as f64) * ((orig_ctx as f64) / (32.0 * TAU)).ln()
                / (2.0 * base.ln()))
            .floor()
            .max(0.0);
            let expected_high = ((dim as f64) * ((orig_ctx as f64) / (1.0 * TAU)).ln()
                / (2.0 * base.ln()))
            .ceil()
            .min((dim - 1) as f64);
            assert_eq!(policy.corr_range(), (expected_low, expected_high));
            assert!(expected_low > 0.0 && expected_high > expected_low);
            assert!((expected_high as usize) < dim / 2);

            let expected_mscale = 0.1 * factor.ln() + 1.0;
            assert!((policy.mscale() - expected_mscale).abs() < 1e-15);
            assert_eq!(
                policy.report(),
                YarnReport {
                    scaled: true,
                    factor,
                    orig_context_len: orig_ctx,
                    effective_context_len: (orig_ctx as f64 * factor) as usize,
                    mscale: expected_mscale,
                }
            );

            let freqs = policy.inv_freqs();
            let mut ref_freqs = Vec::with_capacity(dim / 2);
            let mut inverted_ramp_freqs = Vec::with_capacity(dim / 2);
            let mut shifted_ramp_freqs = Vec::with_capacity(dim / 2);

            for (i, &freq) in freqs.iter().enumerate() {
                let extra = base.powf(-2.0 * (i as f64) / (dim as f64));
                let inter = extra / factor;
                let gamma =
                    (((i as f64) - expected_low) / (expected_high - expected_low)).clamp(0.0, 1.0);
                let ref_val = extra * (1.0 - gamma) + inter * gamma;
                ref_freqs.push(ref_val);
                assert!(
                    (freq - ref_val).abs() < 1e-15,
                    "factor={factor} pair={i}: got {freq}, want {ref_val}"
                );

                // Wrong-ramp counter-cases: inverted ramp (1 - gamma) and +1 shifted ramp.
                let inv_gamma = 1.0 - gamma;
                inverted_ramp_freqs.push(extra * (1.0 - inv_gamma) + inter * inv_gamma);

                let shifted_gamma = (((i as f64) + 1.0 - expected_low)
                    / (expected_high - expected_low))
                    .clamp(0.0, 1.0);
                shifted_ramp_freqs.push(extra * (1.0 - shifted_gamma) + inter * shifted_gamma);
            }

            // High-frequency pair (i = 0) stays extrapolated; low-frequency pair (last) is
            // fully interpolated.
            assert!((freqs[0] - 1.0).abs() < 1e-15);
            let last_extra = base.powf(-2.0 * ((dim / 2 - 1) as f64) / (dim as f64));
            assert!((freqs[dim / 2 - 1] - last_extra / factor).abs() < 1e-15);

            // Reference matches; wrong ramps are loudly detected and rejected.
            policy
                .verify_inv_freqs(&ref_freqs, 1e-14)
                .expect("reference table matches");

            let inv_err = policy
                .verify_inv_freqs(&inverted_ramp_freqs, 1e-9)
                .expect_err("inverted ramp must be rejected");
            assert!(matches!(inv_err, EngError::BadRequest(_)), "{inv_err:?}");
            assert!(inv_err.describe().contains("inv_freq[0]"));

            let shift_err = policy
                .verify_inv_freqs(&shifted_ramp_freqs, 1e-9)
                .expect_err("shifted ramp must be rejected");
            assert!(
                matches!(shift_err, EngError::BadRequest(_)),
                "{shift_err:?}"
            );
            assert!(shift_err.describe().contains("mismatch"));
        }
    }

    #[test]
    fn caller_override_extends_unscaled_checkpoint_and_tags_report() {
        let header = build_header(
            &[
                kv_str("general.architecture", "hybrid_model"),
                kv_u32("hybrid_model.rope.dimension_count", 64),
                kv_f32("hybrid_model.rope.freq_base", 500_000.0),
                kv_u32("hybrid_model.context_length", 32_768),
            ],
            &[],
        );

        let ov = RopeScaleOverride {
            factor: 4.0,
            orig_context_len: None,
            beta_fast: Some(32.0),
            beta_slow: Some(1.0),
            attn_factor: Some(1.05),
        };
        let policy = YarnPolicy::from_header(&header, Some(ov)).expect("override passes");
        let report = policy.report();
        assert!(report.scaled);
        assert_eq!(report.factor, 4.0);
        assert_eq!(report.orig_context_len, 32_768);
        assert_eq!(report.effective_context_len, 131_072);
        let expected_mscale = 1.05 * (0.1 * 4.0_f64.ln() + 1.0);
        assert!((report.mscale - expected_mscale).abs() < 1e-15);
        assert_eq!(policy.inv_freqs_f32().len(), 32);
    }

    #[test]
    fn refuses_unsupported_scaling_types_rope_freqs_tensor_and_invalid_parameters() {
        // 1. Unsupported scaling type "linear" names key and value.
        let linear = build_header(
            &[
                kv_str("general.architecture", "llama"),
                kv_u32("llama.rope.dimension_count", 64),
                kv_u32("llama.context_length", 8192),
                kv_str("llama.rope.scaling.type", "linear"),
                kv_f32("llama.rope.scaling.factor", 2.0),
            ],
            &[],
        );
        let err = YarnPolicy::from_header(&linear, None).expect_err("linear must fail");
        assert!(matches!(err, EngError::Checkpoint(_)), "{err:?}");
        assert!(err.describe().contains("llama.rope.scaling.type"));
        assert!(err.describe().contains("linear"));

        // 2. Unsupported scaling type "ntk" and unknown string.
        let ntk = build_header(
            &[
                kv_str("general.architecture", "llama"),
                kv_u32("llama.rope.dimension_count", 64),
                kv_u32("llama.context_length", 8192),
                kv_str("llama.rope.scaling.type", "ntk"),
            ],
            &[],
        );
        let err = YarnPolicy::from_header(&ntk, None).expect_err("ntk must fail");
        assert!(matches!(err, EngError::Checkpoint(_)));
        assert!(err.describe().contains("ntk"));

        // 3. Unexpected rope_freqs.weight tensor presence.
        let with_freqs = build_header(
            &[
                kv_str("general.architecture", "custom"),
                kv_u32("custom.rope.dimension_count", 64),
                kv_u32("custom.context_length", 4096),
            ],
            &[("rope_freqs.weight", GgufType::F32, &[32])],
        );
        let err = YarnPolicy::from_header(&with_freqs, None).expect_err("rope_freqs must fail");
        assert!(matches!(err, EngError::Checkpoint(_)));
        assert!(err.describe().contains("rope_freqs.weight"));

        // 4. Scale factor < 1.0 and NaN.
        let bad_factor = build_header(
            &[
                kv_str("general.architecture", "qwen"),
                kv_u32("qwen.rope.dimension_count", 64),
                kv_u32("qwen.context_length", 4096),
                kv_str("qwen.rope.scaling.type", "yarn"),
                kv_f32("qwen.rope.scaling.factor", 0.5),
            ],
            &[],
        );
        let err = YarnPolicy::from_header(&bad_factor, None).expect_err("factor < 1 must fail");
        assert!(matches!(err, EngError::Checkpoint(_)));
        assert!(err.describe().contains("qwen.rope.scaling.factor"));

        let nan_override = build_header(
            &[
                kv_str("general.architecture", "qwen"),
                kv_u32("qwen.rope.dimension_count", 64),
                kv_u32("qwen.context_length", 4096),
            ],
            &[],
        );
        let err = YarnPolicy::from_header(
            &nan_override,
            Some(RopeScaleOverride::with_factor(f64::NAN)),
        )
        .expect_err("NaN factor must fail");
        assert!(matches!(err, EngError::BadRequest(_)));
        assert!(err.describe().contains("factor"));

        // 5. beta_fast <= beta_slow.
        let bad_beta = build_header(
            &[
                kv_str("general.architecture", "qwen"),
                kv_u32("qwen.rope.dimension_count", 64),
                kv_u32("qwen.context_length", 4096),
                kv_str("qwen.rope.scaling.type", "yarn"),
                kv_f32("qwen.rope.scaling.factor", 2.0),
                kv_f32("qwen.rope.scaling.yarn_beta_fast", 4.0),
                kv_f32("qwen.rope.scaling.yarn_beta_slow", 4.0),
            ],
            &[],
        );
        let err = YarnPolicy::from_header(&bad_beta, None).expect_err("beta_fast <= beta_slow");
        assert!(matches!(err, EngError::Checkpoint(_)));
        assert!(err.describe().contains("beta_fast"));

        // 6. Odd rotary dim and zero rotary dim.
        let odd_dim = build_header(
            &[
                kv_str("general.architecture", "qwen"),
                kv_u32("qwen.rope.dimension_count", 63),
                kv_u32("qwen.context_length", 4096),
            ],
            &[],
        );
        let err = YarnPolicy::from_header(&odd_dim, None).expect_err("odd rotary dim");
        assert!(matches!(err, EngError::Checkpoint(_)));
        assert!(err.describe().contains("qwen.rope.dimension_count"));

        let zero_dim = build_header(
            &[
                kv_str("general.architecture", "qwen"),
                kv_u32("qwen.rope.dimension_count", 0),
                kv_u32("qwen.context_length", 4096),
            ],
            &[],
        );
        let err = YarnPolicy::from_header(&zero_dim, None).expect_err("zero rotary dim");
        assert!(matches!(err, EngError::Checkpoint(_)));
        assert!(err.describe().contains("qwen.rope.dimension_count"));

        // 7. Zero original context length.
        let zero_orig = build_header(
            &[
                kv_str("general.architecture", "qwen"),
                kv_u32("qwen.rope.dimension_count", 64),
                kv_u32("qwen.context_length", 4096),
                kv_str("qwen.rope.scaling.type", "yarn"),
                kv_f32("qwen.rope.scaling.factor", 2.0),
                kv_u32("qwen.rope.scaling.original_context_length", 0),
            ],
            &[],
        );
        let err = YarnPolicy::from_header(&zero_orig, None).expect_err("zero orig ctx");
        assert!(matches!(err, EngError::Checkpoint(_)));
        assert!(
            err.describe()
                .contains("qwen.rope.scaling.original_context_length")
        );
    }

    #[test]
    fn checked_for_head_dim_enforces_head_width_and_f32_range() {
        let policy = YarnPolicy::unscaled("qwen35moe", 64, 1_000_000.0, 32_768).expect("unscaled");
        policy
            .checked_for_head_dim(64, "qwen35moe")
            .expect("exact head dim fits");
        policy
            .checked_for_head_dim(128, "qwen35moe")
            .expect("partial rotary fits wider head");

        let too_wide = policy
            .checked_for_head_dim(32, "qwen35moe")
            .expect_err("rotary_dim > head_dim must fail");
        assert!(matches!(too_wide, EngError::Checkpoint(_)), "{too_wide:?}");
        assert!(too_wide.describe().contains("qwen35moe"));

        let zero_head = policy
            .checked_for_head_dim(0, "qwen35moe")
            .expect_err("zero head dim must fail");
        assert!(matches!(zero_head, EngError::Checkpoint(_)));

        let huge_base = YarnPolicy::unscaled("qwen35moe", 64, 1e300, 32_768).expect("huge f64");
        let overflow = huge_base
            .checked_for_head_dim(64, "qwen35moe")
            .expect_err("f32 overflow must fail");
        assert!(matches!(overflow, EngError::Checkpoint(_)));
    }

    #[cfg(feature = "native-cuda")]
    fn kv_str_array(key: &str, items: &[&str]) -> Kv {
        let mut bytes = sized(key);
        bytes.extend_from_slice(&9u32.to_le_bytes()); // GGUF_TYPE_ARRAY
        bytes.extend_from_slice(&8u32.to_le_bytes()); // GGUF_TYPE_STRING
        bytes.extend_from_slice(&(items.len() as u64).to_le_bytes());
        for item in items {
            bytes.extend_from_slice(&sized(item));
        }
        Kv { bytes }
    }

    #[cfg(feature = "native-cuda")]
    fn qwen35moe_base_kvs() -> Vec<Kv> {
        vec![
            kv_str("general.architecture", "qwen35moe"),
            kv_u32("general.file_type", 15),
            kv_u32("qwen35moe.ssm.time_step_rank", 8),
            kv_u32("qwen35moe.ssm.inner_size", 64),
            kv_u32("qwen35moe.expert_feed_forward_length", 128),
            kv_u32("qwen35moe.expert_shared_feed_forward_length", 128),
            kv_u32("qwen35moe.attention.key_length", 64),
            kv_u32("qwen35moe.attention.value_length", 64),
            kv_str_array("tokenizer.ggml.tokens", &["a", "b", "c", "d"]),
            kv_u32("qwen35moe.context_length", 32_768),
            kv_u32("qwen35moe.embedding_length", 256),
            kv_u32("qwen35moe.attention.head_count", 4),
            kv_u32("qwen35moe.attention.head_count_kv", 2),
            kv_u32("qwen35moe.ssm.group_count", 2),
            kv_u32("qwen35moe.ssm.state_size", 16),
            kv_u32("qwen35moe.ssm.conv_kernel", 4),
            kv_f32("qwen35moe.attention.layer_norm_rms_epsilon", 1e-6),
            kv_u32("qwen35moe.block_count", 8),
            kv_u32("qwen35moe.full_attention_interval", 4),
            kv_u32("qwen35moe.expert_count", 8),
            kv_u32("qwen35moe.expert_used_count", 2),
            kv_u32("qwen35moe.rope.dimension_count", 64),
            kv_f32("qwen35moe.rope.freq_base", 1_000_000.0),
        ]
    }

    #[cfg(feature = "native-cuda")]
    #[test]
    fn qwen_routed_experts_accepts_unscaled_and_yarn_and_rejects_unsupported_rope() {
        use crate::family::qwen::recipe::routed_experts;

        // 1. Unscaled qwen35moe header produces identical RopePlan defaults.
        let unscaled = build_header(&qwen35moe_base_kvs(), &[]);
        let model = routed_experts(&unscaled).expect("unscaled qwen35moe loads");
        assert_eq!(model.rope.dims, 64);
        assert_eq!(model.rope.sections, [32, 0, 0, 0]);
        assert_eq!(model.rope.freq_base, 1_000_000.0);
        assert_eq!(model.rope.factor, 1.0);
        assert_eq!(model.rope.original_context, 32_768);

        // 2. YaRN-scaled qwen35moe header propagates exact factor and original_context.
        let mut yarn_kvs = qwen35moe_base_kvs();
        yarn_kvs.push(kv_str("qwen35moe.rope.scaling.type", "yarn"));
        yarn_kvs.push(kv_f32("qwen35moe.rope.scaling.factor", 4.0));
        yarn_kvs.push(kv_u32(
            "qwen35moe.rope.scaling.original_context_length",
            8_192,
        ));
        let yarn_header = build_header(&yarn_kvs, &[]);
        let yarn_model = routed_experts(&yarn_header).expect("yarn qwen35moe loads");
        assert_eq!(yarn_model.rope.dims, 64);
        assert_eq!(yarn_model.rope.sections, [32, 0, 0, 0]);
        assert_eq!(yarn_model.rope.freq_base, 1_000_000.0);
        assert_eq!(yarn_model.rope.factor, 4.0);
        assert_eq!(yarn_model.rope.original_context, 8_192);

        // 3. Unsupported scaling type "linear" fails loud with EngError::Checkpoint.
        let mut linear_kvs = qwen35moe_base_kvs();
        linear_kvs.push(kv_str("qwen35moe.rope.scaling.type", "linear"));
        linear_kvs.push(kv_f32("qwen35moe.rope.scaling.factor", 2.0));
        let linear_header = build_header(&linear_kvs, &[]);
        let err = routed_experts(&linear_header)
            .err()
            .expect("linear scaling must fail");
        assert!(matches!(err, EngError::Checkpoint(_)), "{err:?}");
        assert!(err.describe().contains("linear"));

        // 4. Unexpected rope_freqs.weight tensor fails loud with EngError::Checkpoint.
        let freqs_header = build_header(
            &qwen35moe_base_kvs(),
            &[("rope_freqs.weight", GgufType::F32, &[32])],
        );
        let err = routed_experts(&freqs_header)
            .err()
            .expect("rope_freqs.weight must fail");
        assert!(matches!(err, EngError::Checkpoint(_)), "{err:?}");
        assert!(err.describe().contains("rope_freqs.weight"));

        // 5. Opt-in override extends unscaled qwen35moe and refuses built-in YaRN.
        use crate::family::qwen::recipe::routed_experts_with_override;
        let ext =
            routed_experts_with_override(&unscaled, Some(RopeScaleOverride::with_factor(2.0)))
                .expect("unscaled qwen35moe accepts 2x YaRN override");
        assert_eq!(ext.rope.factor, 2.0);
        assert_eq!(ext.shape.context, 65_536);
        let err =
            routed_experts_with_override(&yarn_header, Some(RopeScaleOverride::with_factor(2.0)))
                .err()
                .expect("override on built-in YaRN must fail closed");
        assert!(matches!(err, EngError::BadRequest(_)), "{err:?}");
    }

    #[test]
    fn parse_scale_override_and_context_ceiling_pin_bounds() {
        assert_eq!(parse_scale_override("1.0").unwrap(), None);
        assert_eq!(
            parse_scale_override("2.0").unwrap(),
            Some(RopeScaleOverride::with_factor(2.0))
        );
        assert_eq!(
            parse_scale_override(" 4 ").unwrap(),
            Some(RopeScaleOverride::with_factor(4.0))
        );
        for bad in ["0.5", "0", "-2", "4.1", "NaN", "inf", "abc", ""] {
            assert!(
                matches!(parse_scale_override(bad), Err(EngError::BadRequest(_))),
                "expected BadRequest for {bad:?}"
            );
        }
        assert_eq!(scaled_context_ceiling(262_144, None), 262_144);
        assert_eq!(
            scaled_context_ceiling(262_144, Some(RopeScaleOverride::with_factor(2.0))),
            524_288
        );
        assert_eq!(
            scaled_context_ceiling(524_288, Some(RopeScaleOverride::with_factor(4.0))),
            1_048_576
        );
    }

    #[test]
    fn attn_scale_and_policy_for_override_cover_qwen36_and_flash_next_512k() {
        let unscaled = YarnPolicy::unscaled("qwen35moe", 64, 10_000_000.0, 262_144).unwrap();
        assert!((unscaled.attn_scale(256) - 0.0625_f32).abs() <= 1e-7);

        assert!(
            policy_for_override("qwen35moe", 64, 256, 10_000_000.0, 262_144, None)
                .unwrap()
                .is_none()
        );
        for arch in ["qwen35moe", "qwen4exp"] {
            let policy = policy_for_override(
                arch,
                64,
                256,
                10_000_000.0,
                262_144,
                Some(RopeScaleOverride::with_factor(2.0)),
            )
            .unwrap()
            .expect("2x YaRN policy");
            assert_eq!(policy.effective_context_len(), 524_288);
            assert_eq!(policy.inv_freqs_f32().len(), 32);
            let expected_scale = ((0.1 * 2.0_f64.ln() + 1.0).powi(2) / 16.0) as f32;
            assert!((policy.attn_scale(256) - expected_scale).abs() <= 1e-7);
        }
    }

    #[test]
    fn builtin_scaling_override_guards_fail_closed_for_gguf_and_hf() {
        let unscaled = build_header(&[kv_str("general.architecture", "qwen35moe")], &[]);
        gguf_override_allowed(&unscaled, "qwen35moe", false).unwrap();
        gguf_override_allowed(&unscaled, "qwen35moe", true).unwrap();

        let explicit_none = build_header(
            &[
                kv_str("general.architecture", "qwen35moe"),
                kv_str("qwen35moe.rope.scaling.type", "none"),
            ],
            &[],
        );
        gguf_override_allowed(&explicit_none, "qwen35moe", true).unwrap();

        for kind in ["yarn", "linear", "longrope"] {
            let h = build_header(
                &[
                    kv_str("general.architecture", "qwen35moe"),
                    kv_str("qwen35moe.rope.scaling.type", kind),
                ],
                &[],
            );
            gguf_override_allowed(&h, "qwen35moe", false).unwrap();
            let err = gguf_override_allowed(&h, "qwen35moe", true)
                .expect_err("built-in GGUF scaling must fail closed under override");
            assert!(matches!(err, EngError::BadRequest(_)), "{err:?}");
        }

        let plain_hf = br#"{"text_config": {"rope_parameters": {"rope_type": "default"}}}"#;
        hf_config_override_allowed(plain_hf, "qwen4exp", false).unwrap();
        hf_config_override_allowed(plain_hf, "qwen4exp", true).unwrap();

        for cfg in [
            br#"{"rope_parameters": {"rope_type": "yarn"}}"#.as_slice(),
            br#"{"text_config": {"rope_scaling": {"type": "linear"}}}"#.as_slice(),
            br#"{"text_config": {"rope_parameters": {"type": "longrope"}}}"#.as_slice(),
        ] {
            hf_config_override_allowed(cfg, "qwen4exp", false).unwrap();
            let err = hf_config_override_allowed(cfg, "qwen4exp", true)
                .expect_err("built-in HF scaling must fail closed under override");
            assert!(matches!(err, EngError::BadRequest(_)), "{err:?}");
        }

        hf_config_override_allowed(b"{not-json", "qwen4exp", false).unwrap();
        let bad_json = hf_config_override_allowed(b"{not-json", "qwen4exp", true)
            .expect_err("invalid config.json must fail when override active");
        assert!(matches!(bad_json, EngError::Checkpoint(_)), "{bad_json:?}");
    }
}
