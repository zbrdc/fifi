//! Unified first-class KV precision policy, capability triad, and deterministic resolver
//! extending `family::kv_format` (never a separate parallel precision controller).
//!
//! Enforces:
//! - Objective-based presets (`MaxQuality`, `Quality`, `Balanced`, `Performance`, `Capacity`)
//!   that resolve dynamically via backend/hardware capability descriptors rather than hardcoding
//!   a single mandatory bit width.
//! - Strict user pinning precedence: an explicitly pinned format or `allow_lossy_conversion=false`
//!   request is never silently downgraded when physical VRAM is tight; admission fails with an
//!   actionable explanation instead.
//! - Qualification boundaries: automatic preset selection chooses only `Reference` or
//!   `QualifiedAutomatic` candidates; `QualifiedOptIn` and `Experimental` require explicit user
//!   opt-in.
//! - Machine-readable fallback reasons for capability reporting and bounded tracing (`FIFI_TRACE`).

use super::{KvFormat, KvPlanePair};
use crate::EngError;

/// Objective-oriented user precision preset. Presets express intent rather than permanently
/// binding to one bit width across all hardware and model families.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum KvPrecisionPreset {
    /// Strict high-precision path (`F16`/`BF16`/`F32`), prohibiting lossy conversion.
    MaxQuality,
    /// Highest-accuracy qualified quantized representation (e.g. `Int8G32` or `Int6G32+DH`).
    Quality,
    /// Capability-driven automatic balance between numerical quality, throughput, and memory.
    Balanced,
    /// Fastest qualified execution path for the active hardware and attention geometry.
    Performance,
    /// Highest-compression qualified representation meeting quality gates (e.g. `Int4G32+DH`).
    Capacity,
}

impl KvPrecisionPreset {
    pub(crate) const fn label(self) -> &'static str {
        match self {
            Self::MaxQuality => "max_quality",
            Self::Quality => "quality",
            Self::Balanced => "balanced",
            Self::Performance => "performance",
            Self::Capacity => "capacity",
        }
    }

    pub(crate) fn parse(raw: &str) -> Result<Self, EngError> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "max_quality" | "max-quality" | "lossless" => Ok(Self::MaxQuality),
            "quality" | "high_quality" | "high-quality" => Ok(Self::Quality),
            "balanced" | "auto" => Ok(Self::Balanced),
            "performance" | "perf" | "speed" => Ok(Self::Performance),
            "capacity" | "compact" | "memory" => Ok(Self::Capacity),
            other => Err(EngError::BadRequest(format!(
                "kv precision: unknown preset {other:?}; expected max_quality, quality, balanced, performance, or capacity"
            ))),
        }
    }
}

/// Three distinct backend capability levels per `(backend, device_arch, geometry, KvPlanePair)`.
/// Software storage and efficient fused consumption are tracked independently from native hardware
/// tensor/MMA arithmetic acceleration (e.g. `NVFP4` or `FP8` on `sm_86` vs `sm_120`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub(crate) struct KvCapabilityTriad {
    /// Backend can represent, persist, and validate physical storage for this format.
    pub(crate) can_store: bool,
    /// Backend has an efficient fused pack/unpack/attention execution path for this format.
    pub(crate) can_convert_and_consume: bool,
    /// Hardware provides native arithmetic instructions (e.g. FP8/FP4 Tensor Cores) for this format.
    pub(crate) has_native_arithmetic: bool,
}

/// Qualification status controlling whether automatic selection or explicit opt-in may pick a format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum KvQualificationScope {
    /// Uncompressed high-precision reference (`F16`, `BF16`, `F32`).
    Reference,
    /// Independently and combined-stack qualified for automatic selection on this target.
    QualifiedAutomatic,
    /// Qualified for explicit operator/user selection; not selected automatically by presets.
    QualifiedOptIn,
    /// Experimental packed/research path; requires explicit opt-in flag and direct selection.
    Experimental,
    /// Not supported on this hardware/geometry/backend combination.
    Unsupported,
}

impl KvQualificationScope {
    pub(crate) const fn label(self) -> &'static str {
        match self {
            Self::Reference => "reference",
            Self::QualifiedAutomatic => "qualified-automatic",
            Self::QualifiedOptIn => "qualified-opt-in",
            Self::Experimental => "experimental",
            Self::Unsupported => "unsupported",
        }
    }

    pub(crate) const fn is_auto_eligible(self) -> bool {
        matches!(self, Self::Reference | Self::QualifiedAutomatic)
    }
}

/// Discoverable, machine-readable reason whenever execution selects a fallback format or rejects
/// a higher-preference candidate.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub(crate) enum KvFallbackReason {
    #[default]
    None,
    UnsupportedGeometry,
    MissingBackendOp,
    MissingQualification,
    ResourceConstraint,
    OperatorOverride,
    MeasuredCostDecision,
}

impl KvFallbackReason {
    pub(crate) const fn label(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::UnsupportedGeometry => "unsupported_geometry",
            Self::MissingBackendOp => "missing_backend_op",
            Self::MissingQualification => "missing_qualification",
            Self::ResourceConstraint => "resource_constraint",
            Self::OperatorOverride => "operator_override",
            Self::MeasuredCostDecision => "measured_cost_decision",
        }
    }
}

/// Backend-supplied structural candidate entry evaluated by [`KvPrecisionPolicy::resolve`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct KvCandidateCapability {
    pub(crate) pair: KvPlanePair,
    pub(crate) caps: KvCapabilityTriad,
    pub(crate) qualification: KvQualificationScope,
    /// Bytes per context position across all attention visits (used for admission checks).
    pub(crate) bytes_per_position: u64,
    /// Relative decode speed rank (`0` = fastest measured on this hardware/geometry).
    pub(crate) perf_rank: u8,
    /// Relative quality rank (`0` = highest fidelity, e.g. F16/BF16 reference).
    pub(crate) quality_rank: u8,
    /// Optional reason why this candidate is unavailable or degraded on the active target.
    pub(crate) unavailable_reason: KvFallbackReason,
}

/// Optional per-layer or per-head precision override (Phase D heterogeneous execution contract).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct KvPrecisionOverride {
    /// Target attention visit ordinal (`None` = applies to all visits).
    pub(crate) layer: Option<usize>,
    /// Target KV head ordinal (`None` = applies to all KV heads in the layer).
    pub(crate) head: Option<usize>,
    pub(crate) pair: KvPlanePair,
}

/// First-class user/operator KV precision configuration policy.
/// Strictly orthogonal to model-weight quantization, activation precision, and accumulator precision.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct KvPrecisionPolicy {
    pub(crate) preset: Option<KvPrecisionPreset>,
    pub(crate) explicit: Option<KvPlanePair>,
    /// Optional allowlist of permitted plane pairs (empty = all backend candidates permitted).
    pub(crate) allowed_formats: Vec<KvPlanePair>,
    /// When `true`, explicit format cannot be downgraded under memory pressure.
    pub(crate) pinned: bool,
    /// User authorization for live adaptive precision conversion (Phase E; default `false`).
    pub(crate) allow_adaptive: bool,
    /// When `false`, refuses any lossy KV quantization or lossy tier conversion.
    pub(crate) allow_lossy_conversion: bool,
    /// Optional layer/head precision overrides (Phase D).
    pub(crate) overrides: Vec<KvPrecisionOverride>,
}

impl Default for KvPrecisionPolicy {
    fn default() -> Self {
        Self::from_preset(KvPrecisionPreset::Balanced)
    }
}

impl KvPrecisionPolicy {
    pub(crate) fn from_preset(preset: KvPrecisionPreset) -> Self {
        Self {
            preset: Some(preset),
            explicit: None,
            allowed_formats: Vec::new(),
            pinned: matches!(preset, KvPrecisionPreset::MaxQuality),
            allow_adaptive: false,
            allow_lossy_conversion: !matches!(preset, KvPrecisionPreset::MaxQuality),
            overrides: Vec::new(),
        }
    }

    pub(crate) fn explicit_pinned(pair: KvPlanePair) -> Self {
        let is_lossy = pair.is_lossy();
        Self {
            preset: None,
            explicit: Some(pair),
            allowed_formats: Vec::new(),
            pinned: true,
            allow_adaptive: false,
            allow_lossy_conversion: is_lossy,
            overrides: Vec::new(),
        }
    }

    /// Parses a concise user precision string (`preset:balanced`, `max_quality`, `f16`, `q8`,
    /// `int4_g32`, `int6_g32`, `k8v4`, `pin:f16`, `noloss:f16`, etc.).
    pub(crate) fn parse(raw: &str) -> Result<Self, EngError> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Ok(Self::default());
        }
        let lower = trimmed.to_ascii_lowercase();
        if let Some(rest) = lower.strip_prefix("preset:") {
            return Ok(Self::from_preset(KvPrecisionPreset::parse(rest)?));
        }
        if let Some(rest) = lower.strip_prefix("pin:") {
            let pair = KvPlanePair::parse_spec(rest)?;
            return Ok(Self::explicit_pinned(pair));
        }
        if let Some(rest) = lower.strip_prefix("noloss:") {
            let pair = KvPlanePair::parse_spec(rest)?;
            if pair.is_lossy() {
                return Err(EngError::BadRequest(format!(
                    "kv precision: noloss requested with lossy format {raw:?}"
                )));
            }
            return Ok(Self::explicit_pinned(pair));
        }
        if let Ok(preset) = KvPrecisionPreset::parse(&lower) {
            return Ok(Self::from_preset(preset));
        }
        let pair = KvPlanePair::parse_spec(&lower)?;
        Ok(Self::explicit_pinned(pair))
    }

    /// Resolves this policy deterministically against backend-advertised structural candidates.
    pub(crate) fn resolve(
        &self,
        candidates: &[KvCandidateCapability],
        context_tokens: u64,
        vram_budget_bytes: Option<u64>,
        allow_experimental_opt_in: bool,
    ) -> Result<KvPrecisionResolution, EngError> {
        if candidates.is_empty() {
            return Err(EngError::BadRequest(
                "kv precision: backend advertised zero KV format candidates".into(),
            ));
        }
        if let Some(explicit) = self.explicit {
            return self.resolve_explicit(
                explicit,
                candidates,
                context_tokens,
                vram_budget_bytes,
                allow_experimental_opt_in,
            );
        }
        let preset = self.preset.unwrap_or(KvPrecisionPreset::Balanced);
        self.resolve_preset(preset, candidates, context_tokens, vram_budget_bytes)
    }

    fn is_allowed(&self, pair: KvPlanePair) -> bool {
        if !self.allow_lossy_conversion && pair.is_lossy() {
            return false;
        }
        self.allowed_formats.is_empty() || self.allowed_formats.contains(&pair)
    }

    fn resolve_explicit(
        &self,
        explicit: KvPlanePair,
        candidates: &[KvCandidateCapability],
        context_tokens: u64,
        vram_budget_bytes: Option<u64>,
        allow_experimental_opt_in: bool,
    ) -> Result<KvPrecisionResolution, EngError> {
        if !self.allow_lossy_conversion && explicit.is_lossy() {
            return Err(EngError::BadRequest(format!(
                "kv precision: explicit format {} is lossy while allow_lossy_conversion=false",
                explicit.canonical_label()
            )));
        }
        if !self.allowed_formats.is_empty() && !self.allowed_formats.contains(&explicit) {
            return Err(EngError::BadRequest(format!(
                "kv precision: explicit format {} is excluded by allowed_formats",
                explicit.canonical_label()
            )));
        }
        let Some(cand) = candidates.iter().find(|c| c.pair == explicit) else {
            return Err(EngError::BadRequest(format!(
                "kv precision: requested format {} is unsupported on this backend/geometry",
                explicit.canonical_label()
            )));
        };
        if !cand.caps.can_convert_and_consume
            || cand.qualification == KvQualificationScope::Unsupported
        {
            return Err(EngError::BadRequest(format!(
                "kv precision: requested format {} cannot execute on this target (reason: {})",
                explicit.canonical_label(),
                cand.unavailable_reason.label()
            )));
        }
        if cand.qualification == KvQualificationScope::Experimental && !allow_experimental_opt_in {
            return Err(EngError::BadRequest(format!(
                "kv precision: requested format {} is experimental and requires explicit opt-in",
                explicit.canonical_label()
            )));
        }
        let need_bytes = cand.bytes_per_position.saturating_mul(context_tokens);
        if let Some(budget) = vram_budget_bytes
            && need_bytes > budget
        {
            if self.pinned {
                return Err(EngError::MemoryPlan(format!(
                    "kv precision: pinned format {} requires {need_bytes} B for {context_tokens} tokens, exceeding available VRAM budget {budget} B (refusing silent downgrade; reduce context_limit, enable host/NVMe backing tiers, or unpin precision)",
                    explicit.canonical_label()
                )));
            }
            return self.resolve_preset(
                KvPrecisionPreset::Capacity,
                candidates,
                context_tokens,
                vram_budget_bytes,
            );
        }
        Ok(KvPrecisionResolution {
            effective: cand.pair,
            requested_summary: format!("explicit:{}", explicit.canonical_label()),
            qualification: cand.qualification,
            caps: cand.caps,
            adaptive_enabled: self.allow_adaptive && !self.pinned,
            conversion_eligible: self.allow_adaptive && !self.pinned && self.allow_lossy_conversion,
            fallback_reason: KvFallbackReason::OperatorOverride,
            fallback_detail: None,
            estimated_kv_bytes: need_bytes,
        })
    }

    fn resolve_preset(
        &self,
        preset: KvPrecisionPreset,
        candidates: &[KvCandidateCapability],
        context_tokens: u64,
        vram_budget_bytes: Option<u64>,
    ) -> Result<KvPrecisionResolution, EngError> {
        let mut eligible: Vec<&KvCandidateCapability> = candidates
            .iter()
            .filter(|c| {
                c.caps.can_convert_and_consume
                    && c.qualification.is_auto_eligible()
                    && self.is_allowed(c.pair)
            })
            .collect();
        if eligible.is_empty() {
            return Err(EngError::BadRequest(format!(
                "kv precision: no qualified candidate satisfies preset {}",
                preset.label()
            )));
        }
        eligible.sort_by_key(|c| match preset {
            KvPrecisionPreset::MaxQuality | KvPrecisionPreset::Quality => {
                (c.quality_rank, c.perf_rank, c.bytes_per_position)
            }
            KvPrecisionPreset::Performance => (c.perf_rank, c.quality_rank, c.bytes_per_position),
            KvPrecisionPreset::Capacity => (
                u8::from(c.bytes_per_position > 0),
                c.bytes_per_position.min(u64::from(u8::MAX)) as u8,
                c.bytes_per_position,
            ),
            KvPrecisionPreset::Balanced => (c.perf_rank, c.quality_rank, c.bytes_per_position),
        });
        if matches!(preset, KvPrecisionPreset::Capacity) {
            eligible.sort_by_key(|c| (c.bytes_per_position, c.quality_rank, c.perf_rank));
        }

        let top = eligible[0];
        let mut fallback_reason = KvFallbackReason::None;
        let mut fallback_detail = None;

        let chosen = if let Some(budget) = vram_budget_bytes {
            match eligible
                .iter()
                .copied()
                .find(|c| c.bytes_per_position.saturating_mul(context_tokens) <= budget)
            {
                Some(fit) => {
                    if fit.pair != top.pair {
                        fallback_reason = KvFallbackReason::ResourceConstraint;
                        fallback_detail = Some(format!(
                            "preferred {} needs {} B > budget {} B; selected {}",
                            top.pair.canonical_label(),
                            top.bytes_per_position.saturating_mul(context_tokens),
                            budget,
                            fit.pair.canonical_label()
                        ));
                    }
                    fit
                }
                None => {
                    let min_need = eligible
                        .iter()
                        .map(|c| c.bytes_per_position.saturating_mul(context_tokens))
                        .min()
                        .unwrap_or(0);
                    return Err(EngError::MemoryPlan(format!(
                        "kv precision: preset {} cannot admit {context_tokens} tokens within VRAM budget {budget} B (minimum permitted format needs {min_need} B; allow_lossy_conversion={})",
                        preset.label(),
                        self.allow_lossy_conversion
                    )));
                }
            }
        } else {
            top
        };

        Ok(KvPrecisionResolution {
            effective: chosen.pair,
            requested_summary: format!("preset:{}", preset.label()),
            qualification: chosen.qualification,
            caps: chosen.caps,
            adaptive_enabled: self.allow_adaptive && !self.pinned,
            conversion_eligible: self.allow_adaptive && !self.pinned && self.allow_lossy_conversion,
            fallback_reason,
            fallback_detail,
            estimated_kv_bytes: chosen.bytes_per_position.saturating_mul(context_tokens),
        })
    }

    /// Resolves the active [`KvPlanePair`] for attention visit `layer` in a potentially
    /// heterogeneous model topology (e.g. mixed sliding-window rings + global linear attention,
    /// or per-layer precision overrides).
    ///
    /// Precedence:
    /// 1. Explicit per-layer override in `self.overrides` (`layer == Some(idx) && head.is_none()`).
    /// 2. When `is_sliding_window` is `true` and `default_global` is quantized/non-float, selects
    ///    `ring_fallback` (keeping small fixed sliding-window rings on their qualified ring path
    ///    while global linear visits use compressed storage).
    /// 3. Otherwise returns `default_global`.
    pub(crate) fn pair_for_visit(
        &self,
        layer: usize,
        is_sliding_window: bool,
        default_global: KvPlanePair,
        ring_fallback: KvPlanePair,
    ) -> KvPlanePair {
        if let Some(ov) = self
            .overrides
            .iter()
            .rev()
            .find(|o| o.layer == Some(layer) && o.head.is_none())
        {
            return ov.pair;
        }
        if is_sliding_window && (!default_global.k.is_float() || !default_global.v.is_float()) {
            return ring_fallback;
        }
        default_global
    }
}

/// Observable execution receipt emitted by [`KvPrecisionPolicy::resolve`] across startup,
/// session admission, persistence/restore, and bounded tracing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct KvPrecisionResolution {
    pub(crate) effective: KvPlanePair,
    pub(crate) requested_summary: String,
    pub(crate) qualification: KvQualificationScope,
    pub(crate) caps: KvCapabilityTriad,
    pub(crate) adaptive_enabled: bool,
    pub(crate) conversion_eligible: bool,
    pub(crate) fallback_reason: KvFallbackReason,
    pub(crate) fallback_detail: Option<String>,
    pub(crate) estimated_kv_bytes: u64,
}

/// Helper verifying whether a single [`KvFormat`] is an uncompressed floating-point reference.
pub(crate) const fn is_reference_float(fmt: KvFormat) -> bool {
    matches!(fmt, KvFormat::F16 | KvFormat::Bf16 | KvFormat::F32)
}
