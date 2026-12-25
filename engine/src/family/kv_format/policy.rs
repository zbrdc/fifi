//! Unified first-class KV precision policy, capability triad, and deterministic resolver
//! extending `family::kv_format` (never a separate parallel precision controller).
//!
//! Enforces:
//! - Objective-based presets (`MaxQuality`, `Quality`, `Balanced`, `Performance`,
//!   `Capacity`) that resolve dynamically via backend/hardware capability
//!   descriptors rather than hardcoding a single mandatory bit width.
//! - Strict user pinning precedence: an explicitly pinned format
//!   or `allow_lossy_conversion=false` request is never silently downgraded under
//!   tight physical VRAM. Admission fails with an actionable explanation instead.
//! - Qualification boundaries: automatic preset selection chooses only `Reference`
//!   or `QualifiedAutomatic` candidates. `QualifiedOptIn` and `Experimental`
//!   require explicit user opt-in.
//! - Machine-readable fallback reasons for capability reporting and bounded
//!   tracing (`FIFI_TRACE`).

use std::borrow::Cow;

use super::structural_key::{KV_STRUCTURAL_KEY_SCHEMA, KvFeedForward, KvStructuralKey};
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
    /// Qualified for explicit operator/user selection. Presets do not select this
    /// scope automatically.
    QualifiedOptIn,
    /// Experimental packed/research path. Requires explicit opt-in flag and direct selection.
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

/// Discoverable, machine-readable reason for each case in which execution selects a fallback format
/// or rejects a higher-preference candidate.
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
    /// The feed-forward topology differs from every receipt of this architecture and geometry.
    TopologyMismatch,
    /// The structural descriptor is missing, malformed, or of another schema.
    UnknownStructuralDescriptor,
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
            Self::TopologyMismatch => "topology_mismatch",
            Self::UnknownStructuralDescriptor => "unknown_structural_descriptor",
        }
    }
}

/// Backend-supplied structural candidate entry evaluated by [`KvPrecisionPolicy::resolve`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct KvCandidateCapability {
    pub(crate) pair: KvPlanePair,
    pub(crate) caps: KvCapabilityTriad,
    pub(crate) qualification: KvQualificationScope,
    /// Bytes per context position across all attention visits (used for admission validation).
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
    /// With `true`, explicit format cannot be downgraded under memory pressure.
    pub(crate) pinned: bool,
    /// User authorization for live adaptive precision conversion (Phase E, default `false`).
    pub(crate) allow_adaptive: bool,
    /// With `false`, refuses any lossy KV quantization or lossy tier conversion.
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
    /// 2. For `is_sliding_window` = `true` and a quantized/non-float `default_global`, selects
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

/// Helper testing whether a single [`KvFormat`] is an uncompressed floating-point reference.
pub(crate) const fn is_reference_float(fmt: KvFormat) -> bool {
    matches!(fmt, KvFormat::F16 | KvFormat::Bf16 | KvFormat::F32)
}

/// One numerical qualification receipt: the structural identity it was taken under, the plane pair
/// it covers, and the scope it grants. A receipt is evidence, not a capability: the backend still
/// advertises what it can store and consume. A receipt only says what has been measured. The
/// backend class a receipt's evidence was taken on. A receipt does not transfer across backends:
/// the same numbers on another backend are another claim.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum KvBackendClass {
    /// Discrete CUDA on Ampere or newer. Measured on `sm_86` / `sm_89`.
    CudaDiscreteAmperePlus,
    /// A device outside every class a receipt names. No receipt matches it.
    Other,
}

impl KvBackendClass {
    /// The class of the device `device` describes, from the authoritative compute capability the
    /// existing device record carries. A device that reports none, or that predates Ampere, is
    /// `Other`, so it reaches no receipt.
    pub(crate) fn of_device_ref(device: &crate::family::execution_identity::DeviceRef) -> Self {
        let major = device
            .compute_capability
            .as_deref()
            .and_then(|cc| cc.split('.').next())
            .and_then(|major| major.parse::<u32>().ok());
        match (major, device.integrated) {
            (Some(major), Some(false)) if major >= 8 => Self::CudaDiscreteAmperePlus,
            _ => Self::Other,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct KvQualificationConstraints {
    pub(crate) backend: KvBackendClass,
    /// The checkpoint's GGUF `general.file_type`, which names its weight quantization (`15` is
    /// `Q4_K_M`). The declared number is the identity. A label would be a second mapping to
    /// keep true.
    pub(crate) weight_file_type: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct KvQualificationReceipt {
    pub(crate) key: KvStructuralKey,
    pub(crate) pair: KvPlanePair,
    pub(crate) scope: KvQualificationScope,
    /// What the evidence was taken under, beyond the structural identity. Structural equality is
    /// not qualification equivalence. The reason is that a receipt taken on one checkpoint's weight
    /// quantization does not transfer to another checkpoint of the same architecture, geometry
    /// and topology.
    pub(crate) constraints: KvQualificationConstraints,
}

/// The KV numerical qualification receipts of this tree. An entry is a receipt taken on the model
/// and hardware it names. Adding one needs its own parity evidence, never a geometry alone.
pub(crate) const KV_QUALIFICATION_RECEIPTS: &[KvQualificationReceipt] = &[
    // Qwen3.6-35B-A3B `Q4_K_M` on discrete Ampere+ CUDA. Authorized by the KVQ owner's scope
    // ruling of 2026-12-10T04:55Z, which binds it strictly to this architecture, geometry,
    // topology, backend and weight quantization. Kernel evidence:
    // `prefill_device_tests/kv8_numerical.rs`, `kernels/cuda/resident/krow_attention_tests.rs`
    // and the hadamard KV tests; served evidence in
    // `doc/reference/optimization-switch-lifecycle.md` section 5. Do not generalize it.
    KvQualificationReceipt {
        key: KvStructuralKey {
            schema: KV_STRUCTURAL_KEY_SCHEMA,
            architecture: Cow::Borrowed("qwen35moe"),
            heads_q: 16,
            heads_kv: 2,
            head_dim: 256,
            feed_forward: KvFeedForward::RoutedLoop {
                experts: 256,
                top_k: 8,
                expert_width: 512,
            },
        },
        pair: KvPlanePair::INT8_G32,
        scope: KvQualificationScope::QualifiedAutomatic,
        constraints: KvQualificationConstraints {
            backend: KvBackendClass::CudaDiscreteAmperePlus,
            weight_file_type: 15,
        },
    },
];

/// The scope a receipt grants `pair` for a loaded model of structural identity `key`, or the
/// reason no receipt applies. An equal key is a precondition for reusing a receipt, never a proof:
/// the scope it returns still bounds what automatic selection may choose.
pub(crate) fn receipt_scope(
    key: &KvStructuralKey,
    pair: KvPlanePair,
    constraints: KvQualificationConstraints,
) -> Result<KvQualificationScope, KvFallbackReason> {
    receipt_scope_in(KV_QUALIFICATION_RECEIPTS, key, pair, constraints)
}

/// [`receipt_scope`] against an explicit receipt set, so a caller that holds evidence of its own
/// can bind it without this owner asserting one on the tree.
pub(crate) fn receipt_scope_in(
    receipts: &[KvQualificationReceipt],
    key: &KvStructuralKey,
    pair: KvPlanePair,
    constraints: KvQualificationConstraints,
) -> Result<KvQualificationScope, KvFallbackReason> {
    if key.schema != KV_STRUCTURAL_KEY_SCHEMA {
        return Err(KvFallbackReason::UnknownStructuralDescriptor);
    }
    let mut pair_seen = false;
    let mut architecture_seen = false;
    for receipt in receipts {
        if receipt.pair != pair {
            continue;
        }
        pair_seen = true;
        if receipt.key.architecture != key.architecture {
            continue;
        }
        architecture_seen = true;
        let same_geometry = receipt.key.heads_q == key.heads_q
            && receipt.key.heads_kv == key.heads_kv
            && receipt.key.head_dim == key.head_dim;

        if !same_geometry {
            continue;
        }
        if receipt.key.feed_forward != key.feed_forward {
            return Err(KvFallbackReason::TopologyMismatch);
        }
        if receipt.constraints != constraints {
            return Err(KvFallbackReason::MissingQualification);
        }
        return Ok(receipt.scope);
    }
    if !pair_seen {
        Err(KvFallbackReason::MissingQualification)
    } else if architecture_seen {
        Err(KvFallbackReason::UnsupportedGeometry)
    } else {
        // No receipt was taken under this checkpoint's architecture, so there is no qualification
        // to name: the reason a caller reports is the absence of one.
        Err(KvFallbackReason::MissingQualification)
    }
}

/// A checkpoint's own identity for qualification: the architecture it declares and the GGUF
/// `general.file_type` that names its weight quantization.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct CheckpointIdentity {
    pub(crate) architecture: String,
    pub(crate) weight_file_type: u32,
}

impl CheckpointIdentity {
    /// An identity no receipt names, for a fixture that stands for no checkpoint.
    #[cfg(test)]
    pub(crate) fn fixture() -> Self {
        Self {
            architecture: "test_fixture".to_owned(),
            weight_file_type: 0,
        }
    }
}

/// A device record of the class the authorized receipt was measured on.
#[cfg(test)]
pub(crate) fn ampere_device_ref() -> crate::family::execution_identity::DeviceRef {
    crate::family::execution_identity::DeviceRef {
        name: None,
        uuid: None,
        compute_capability: Some("8.6".to_owned()),
        sm_count: None,
        vram_total_bytes: None,
        driver: None,
        cuda_runtime: None,
        unified_addressing: None,
        managed_memory: None,
        integrated: Some(false),
        pcie_link: None,
    }
}

/// The identity of the checkpoint `header` describes. A header that declares neither field
/// refuses, so nothing is qualified against an identity that was never stated.
pub(crate) fn checkpoint_identity(
    header: &crate::weights::GgufHeader,
) -> Result<CheckpointIdentity, EngError> {
    let architecture = match header.meta("general.architecture") {
        Some(crate::weights::MetaValue::String(name)) => name.clone(),
        _ => {
            return Err(EngError::Checkpoint(
                "general.architecture is missing or not a string".to_owned(),
            ));
        }
    };
    let weight_file_type = header.meta_u32("general.file_type").ok_or_else(|| {
        EngError::Checkpoint("general.file_type is missing or not a u32".to_owned())
    })?;
    Ok(CheckpointIdentity {
        architecture,
        weight_file_type,
    })
}

/// Whether a receipt makes `Int8G32` automatically eligible for the checkpoint `key` describes on
/// `device`, recording under `gate` why it does not. Without authoritative device facts nothing is
/// eligible.
pub(crate) fn automatic_int8_kv(
    gate: &str,
    key: &KvStructuralKey,
    device: Option<&crate::family::execution_identity::DeviceRef>,
    weight_file_type: u32,
) -> bool {
    use crate::family::hardware_capability::record_refusal;
    // No device yet is the conservative pre-placement path, not a refusal: nothing is recorded
    // and the caller plans the F16 form.
    let Some(device) = device else {
        return false;
    };
    let constraints = KvQualificationConstraints {
        backend: KvBackendClass::of_device_ref(device),
        weight_file_type,
    };
    match receipt_scope(key, KvPlanePair::INT8_G32, constraints) {
        Ok(scope) if scope.is_auto_eligible() => true,
        Ok(scope) => {
            record_refusal(gate, &format!("the receipt's scope is {}", scope.label()));
            false
        }
        Err(reason) => {
            record_refusal(gate, reason.label());
            false
        }
    }
}

/// [`automatic_int8_kv`] for a checkpoint its loop shape and expert counts describe.
pub(crate) fn automatic_int8_kv_for_loop(
    gate: &str,
    shape: &crate::family::step::loop_shape::LoopShape,
    architecture: &str,
    experts: Option<(usize, usize)>,
    device: Option<&crate::family::execution_identity::DeviceRef>,
    weight_file_type: u32,
) -> bool {
    match KvStructuralKey::from_loop_shape(shape, architecture, experts) {
        Ok(key) => automatic_int8_kv(gate, &key, device, weight_file_type),
        Err(error) => {
            crate::family::hardware_capability::record_refusal(gate, &format!("{error:?}"));
            false
        }
    }
}

/// [`automatic_int8_kv`] for a checkpoint its family spec describes.
pub(crate) fn automatic_int8_kv_for_spec(
    gate: &str,
    spec: &crate::family::spec::FamilySpec,
    architecture: &str,
    device: Option<&crate::family::execution_identity::DeviceRef>,
    weight_file_type: u32,
) -> bool {
    match KvStructuralKey::from_family_spec(spec, architecture) {
        Ok(key) => automatic_int8_kv(gate, &key, device, weight_file_type),
        Err(error) => {
            crate::family::hardware_capability::record_refusal(gate, &format!("{error:?}"));
            false
        }
    }
}

/// The bytes a physical allocation of `bytes` occupies once the device's allocation granularity
/// is applied: the smallest whole number of granules that holds them. A zero allocation stays
/// zero, so a caller can tell "nothing was backed" from "a granule was backed for nothing".
pub(crate) fn round_up_to_granularity(bytes: u64, granularity: u64) -> u64 {
    if bytes == 0 || granularity <= 1 {
        return bytes;
    }
    let remainder = bytes % granularity;
    if remainder == 0 {
        return bytes;
    }
    // An allocation that cannot be rounded up saturates rather than wrapping, so a caller never
    // reads a rounded figure smaller than what it asked for.
    bytes.saturating_add(granularity - remainder)
}

/// What the step's caller asks of the precision policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum KvStepRequest {
    /// No explicit form: the automatic answer.
    Automatic,
    /// An explicit reference form.
    ExplicitReference,
    /// An explicit `Int8G32` form.
    ExplicitInt8G32,
    /// An explicit compiled packed `(K, V)` pair. No receipt exists for any packed pair, so it
    /// always resolves as `Experimental` and needs the research opt-in.
    ExplicitPacked(KvPlanePair),
}

impl KvStepRequest {
    /// The request an operator override names.
    pub(crate) const fn of_override(raw: Option<bool>) -> Self {
        match raw {
            None => Self::Automatic,
            Some(false) => Self::ExplicitReference,
            Some(true) => Self::ExplicitInt8G32,
        }
    }

    /// The request for an explicit packed pair, or `None` for a pair that is not packed. Refuses a
    /// packed pair that no packed LoopStep attention kernel implements.
    pub(crate) fn explicit_packed(pair: KvPlanePair) -> Result<Option<Self>, EngError> {
        if !crate::family::step::is_packed_kv_pair(pair) {
            return Ok(None);
        }
        if !crate::family::step::is_compiled_packed_kv_pair(pair) {
            return Err(EngError::BadRequest(format!(
                "FIFI_STEP_KV_FORMAT={} is not implemented by the packed LoopStep attention kernels",
                pair.canonical_label()
            )));
        }
        Ok(Some(Self::ExplicitPacked(pair)))
    }
}

/// The step's plane pair for a checkpoint its loop shape describes, resolved through the shared
/// precision policy against the candidates this target advertises.
///
/// Technical support and numerical qualification stay separate here, as the policy models them: the
/// step kernels and an authoritative device record decide what can run. A receipt decides what has
/// been measured. An explicit compact form the target cannot run is refused with a diagnostic
/// rather than downgraded. One that runs but carries no qualification is the experimental path
/// and needs `research_opt_in`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn step_kv_resolution(
    gate: &str,
    shape: &crate::family::step::loop_shape::LoopShape,
    identity: &CheckpointIdentity,
    experts: Option<(usize, usize)>,
    device: Option<&crate::family::execution_identity::DeviceRef>,
    attend_slots: usize,
    context_tokens: u64,
    request: KvStepRequest,
    research_opt_in: bool,
) -> Result<KvPrecisionResolution, EngError> {
    use crate::family::hardware_capability::record_refusal;

    let runnable =
        crate::family::step::q8_kv_geometry_ok(shape.heads_q, shape.heads_kv, shape.head_dim);
    let f16_pair = KvPlanePair::uniform(
        KvFormat::F16,
        crate::family::kv_format::KvTransformMeta::NONE,
    );
    let q8_pair = KvPlanePair::INT8_G32;
    let row = crate::family::kv_format::KvRowShape {
        heads_kv: shape.heads_kv as u64,
        head_dim: shape.head_dim as u64,
    };
    let bytes_per_position = |pair: KvPlanePair| -> Result<u64, EngError> {
        Ok((attend_slots as u64)
            .saturating_mul(pair.layer_position_bytes(row)?)
            .max(1))
    };
    let f16_bytes = bytes_per_position(f16_pair)?;
    let q8_bytes = bytes_per_position(q8_pair)?;

    let (q8_scope, q8_reason) = if !runnable {
        (
            KvQualificationScope::Unsupported,
            KvFallbackReason::UnsupportedGeometry,
        )
    } else {
        match KvStructuralKey::from_loop_shape(shape, &identity.architecture, experts) {
            Ok(key) => {
                let constraints = KvQualificationConstraints {
                    backend: device.map_or(KvBackendClass::Other, KvBackendClass::of_device_ref),
                    weight_file_type: identity.weight_file_type,
                };
                match receipt_scope(&key, q8_pair, constraints) {
                    Ok(scope) => (scope, KvFallbackReason::None),
                    // It runs here, but nothing was measured for this checkpoint on this target:
                    // the experimental path, which only an explicit research opt-in may take.
                    Err(reason) => (KvQualificationScope::Experimental, reason),
                }
            }
            Err(_) => (
                KvQualificationScope::Unsupported,
                KvFallbackReason::UnknownStructuralDescriptor,
            ),
        }
    };

    let mut candidates = vec![
        KvCandidateCapability {
            pair: f16_pair,
            caps: KvCapabilityTriad {
                can_store: true,
                can_convert_and_consume: true,
                has_native_arithmetic: true,
            },
            qualification: KvQualificationScope::Reference,
            bytes_per_position: f16_bytes,
            perf_rank: 1,
            quality_rank: 0,
            unavailable_reason: KvFallbackReason::None,
        },
        KvCandidateCapability {
            pair: q8_pair,
            caps: KvCapabilityTriad {
                can_store: true,
                // Without an authoritative device record nothing can be said to run here.
                can_convert_and_consume: runnable && device.is_some(),
                has_native_arithmetic: false,
            },
            qualification: q8_scope,
            bytes_per_position: q8_bytes,
            perf_rank: 0,
            quality_rank: 1,
            unavailable_reason: q8_reason,
        },
    ];

    let policy = match request {
        KvStepRequest::Automatic => KvPrecisionPolicy::from_preset(KvPrecisionPreset::Balanced),
        KvStepRequest::ExplicitReference => KvPrecisionPolicy::explicit_pinned(f16_pair),
        KvStepRequest::ExplicitInt8G32 => KvPrecisionPolicy::explicit_pinned(q8_pair),
        KvStepRequest::ExplicitPacked(pair) => {
            candidates.push(packed_kv_candidate(
                pair,
                shape,
                device,
                bytes_per_position,
            )?);
            KvPrecisionPolicy::explicit_pinned(pair)
        }
    };
    let resolution = policy.resolve(&candidates, context_tokens, None, research_opt_in)?;
    if resolution.effective != q8_pair && request == KvStepRequest::Automatic {
        record_refusal(gate, q8_reason.label());
    }
    Ok(resolution)
}

/// The capability a compiled packed pair has on this target. No receipt names a packed pair, so
/// the scope is `Experimental`. A pair without a compiled kernel or an admissible geometry is
/// `Unsupported`.
fn packed_kv_candidate(
    pair: KvPlanePair,
    shape: &crate::family::step::loop_shape::LoopShape,
    device: Option<&crate::family::execution_identity::DeviceRef>,
    bytes_per_position: impl Fn(KvPlanePair) -> Result<u64, EngError>,
) -> Result<KvCandidateCapability, EngError> {
    let runnable = crate::family::step::is_compiled_packed_kv_pair(pair)
        && crate::family::step::packed_kv_geometry_ok(
            shape.heads_q,
            shape.heads_kv,
            shape.head_dim,
        );
    Ok(KvCandidateCapability {
        pair,
        caps: KvCapabilityTriad {
            can_store: runnable,
            can_convert_and_consume: runnable && device.is_some(),
            has_native_arithmetic: runnable,
        },
        qualification: if runnable {
            KvQualificationScope::Experimental
        } else {
            KvQualificationScope::Unsupported
        },
        bytes_per_position: bytes_per_position(pair)?,
        // Only an explicit pin reaches this candidate, so the ranks never decide a selection.
        perf_rank: 0,
        quality_rank: 2,
        unavailable_reason: if runnable {
            KvFallbackReason::None
        } else {
            KvFallbackReason::UnsupportedGeometry
        },
    })
}

/// The step's `Int8G32` answer for a checkpoint described by its loop shape: the automatic answer
/// comes from the receipts. An explicit `FIFI_STEP_KV_FORMAT` keeps its precedence over the
/// automatic answer.
#[allow(clippy::too_many_arguments)]
pub(crate) fn step_int8_kv(
    gate: &str,
    shape: &crate::family::step::loop_shape::LoopShape,
    identity: &CheckpointIdentity,
    experts: Option<(usize, usize)>,
    device: Option<&crate::family::execution_identity::DeviceRef>,
    attend_slots: usize,
    request: KvStepRequest,
    research_opt_in: bool,
) -> Result<bool, EngError> {
    // Capacity is the ledger's decision, not this resolver's, so no context length is claimed.
    let resolution = step_kv_resolution(
        gate,
        shape,
        identity,
        experts,
        device,
        attend_slots,
        0,
        request,
        research_opt_in,
    )?;
    Ok(resolution.effective == KvPlanePair::INT8_G32)
}

#[cfg(test)]
mod receipt_tests {
    use super::*;
    use crate::family::kv_format::structural_key::KvStructuralKey;
    use crate::family::spec::{DenseMlp, FamilySpec, QWEN3_6_35B_A3B, QWEN4_35B_A3B};

    fn qwen36() -> KvStructuralKey {
        KvStructuralKey::from_family_spec(&QWEN3_6_35B_A3B, "qwen35moe").unwrap()
    }

    fn taken() -> KvQualificationConstraints {
        KvQualificationConstraints {
            backend: KvBackendClass::CudaDiscreteAmperePlus,
            weight_file_type: 15,
        }
    }

    /// The key the production step path builds for the receipted checkpoint: a loop shape with
    /// its expert counts, under the checkpoint's own architecture.
    fn receipted_qwen36() -> KvStructuralKey {
        KvStructuralKey {
            schema: KV_STRUCTURAL_KEY_SCHEMA,
            architecture: std::borrow::Cow::Borrowed("qwen35moe"),
            heads_q: 16,
            heads_kv: 2,
            head_dim: 256,
            feed_forward: KvFeedForward::RoutedLoop {
                experts: 256,
                top_k: 8,
                expert_width: 512,
            },
        }
    }

    /// A receipt of the shape an evidence owner would supply. It is a test fixture, never a
    /// claim about this tree.
    fn synthetic(scope: KvQualificationScope) -> KvQualificationReceipt {
        KvQualificationReceipt {
            key: qwen36(),
            pair: KvPlanePair::INT8_G32,
            scope,
            constraints: taken(),
        }
    }

    #[test]
    fn the_authorized_receipt_covers_the_receipted_checkpoint_only() {
        assert_eq!(
            receipt_scope(&receipted_qwen36(), KvPlanePair::INT8_G32, taken()),
            Ok(KvQualificationScope::QualifiedAutomatic)
        );
    }

    #[test]
    fn an_unqualified_checkpoint_is_refused_for_the_absence_of_a_qualification() {
        let sensenova = KvStructuralKey {
            schema: KV_STRUCTURAL_KEY_SCHEMA,
            architecture: std::borrow::Cow::Borrowed("sensenova_loop"),
            heads_q: 16,
            heads_kv: 4,
            head_dim: 256,
            feed_forward: KvFeedForward::Dense { intermediate: 8192 },
        };
        assert_eq!(
            receipt_scope(&sensenova, KvPlanePair::INT8_G32, taken()),
            Err(KvFallbackReason::MissingQualification)
        );
    }

    #[test]
    fn a_device_outside_every_receipted_class_reaches_no_receipt() {
        let other = KvQualificationConstraints {
            backend: KvBackendClass::Other,
            weight_file_type: 15,
        };
        assert_eq!(
            receipt_scope(&receipted_qwen36(), KvPlanePair::INT8_G32, other),
            Err(KvFallbackReason::MissingQualification)
        );
    }

    #[test]
    fn the_backend_class_needs_both_the_capability_and_a_discrete_device() {
        use crate::family::execution_identity::DeviceRef;
        let device = |cc: Option<&str>, integrated: Option<bool>| DeviceRef {
            name: None,
            uuid: None,
            compute_capability: cc.map(str::to_owned),
            sm_count: None,
            vram_total_bytes: None,
            driver: None,
            cuda_runtime: None,
            unified_addressing: None,
            managed_memory: None,
            integrated,
            pcie_link: None,
        };
        // The authorized class: Ampere-or-newer, and a device that does not share host memory.
        assert_eq!(
            KvBackendClass::of_device_ref(&device(Some("8.6"), Some(false))),
            KvBackendClass::CudaDiscreteAmperePlus
        );
        // An integrated Ampere-or-newer part is not the class the receipt was measured on.
        assert_eq!(
            KvBackendClass::of_device_ref(&device(Some("8.6"), Some(true))),
            KvBackendClass::Other
        );
        // A record nobody reported the fact for never grants the class.
        assert_eq!(
            KvBackendClass::of_device_ref(&device(Some("8.6"), None)),
            KvBackendClass::Other
        );
        assert_eq!(
            KvBackendClass::of_device_ref(&device(Some("7.5"), Some(false))),
            KvBackendClass::Other
        );
        assert_eq!(
            KvBackendClass::of_device_ref(&device(None, Some(false))),
            KvBackendClass::Other
        );
    }

    #[test]
    fn a_family_spec_and_a_loop_shape_of_one_checkpoint_normalize_to_one_statement() {
        // The two constructors describe the same execution, so they must reach the same receipt.
        assert_eq!(qwen36(), receipted_qwen36());
        assert_eq!(
            receipt_scope(&qwen36(), KvPlanePair::INT8_G32, taken()),
            Ok(KvQualificationScope::QualifiedAutomatic)
        );
    }

    #[test]
    fn a_supplied_receipt_covers_the_model_it_was_taken_on() {
        let receipts = [synthetic(KvQualificationScope::QualifiedAutomatic)];
        assert_eq!(
            receipt_scope_in(&receipts, &qwen36(), KvPlanePair::INT8_G32, taken()),
            Ok(KvQualificationScope::QualifiedAutomatic)
        );
    }

    #[test]
    fn a_structurally_identical_configuration_of_an_incompatible_scope_is_not_automatic() {
        let receipts = [synthetic(KvQualificationScope::QualifiedOptIn)];
        let scope = receipt_scope_in(&receipts, &qwen36(), KvPlanePair::INT8_G32, taken()).unwrap();
        assert_eq!(scope, KvQualificationScope::QualifiedOptIn);
        assert!(!scope.is_auto_eligible());
    }

    #[test]
    fn another_architecture_of_one_geometry_and_topology_is_refused() {
        let receipts = [synthetic(KvQualificationScope::QualifiedAutomatic)];
        let qwen4 = KvStructuralKey::from_family_spec(&QWEN4_35B_A3B, "qwen4_moe").unwrap();
        assert_eq!(
            receipt_scope_in(&receipts, &qwen4, KvPlanePair::INT8_G32, taken()),
            Err(KvFallbackReason::MissingQualification)
        );
    }

    #[test]
    fn another_topology_of_one_architecture_and_geometry_is_refused() {
        let receipts = [synthetic(KvQualificationScope::QualifiedAutomatic)];
        let dense = FamilySpec {
            feed_forward: Some(DenseMlp {
                intermediate: 4096,
                context_limit: 0,
            }),
            experts: 0,
            top_k: 0,
            moe_inter: 0,
            shared_inter: 0,
            leading_dense: 0,
            leading_dense_inter: 0,
            ..QWEN3_6_35B_A3B
        };
        let key = KvStructuralKey::from_family_spec(&dense, "qwen35moe").unwrap();
        assert_eq!(
            receipt_scope_in(&receipts, &key, KvPlanePair::INT8_G32, taken()),
            Err(KvFallbackReason::TopologyMismatch)
        );
    }

    #[test]
    fn another_geometry_of_one_architecture_is_refused() {
        let receipts = [synthetic(KvQualificationScope::QualifiedAutomatic)];
        let narrow = FamilySpec {
            head_dim: 128,
            global_head_dim: 128,
            ..QWEN3_6_35B_A3B
        };
        let key = KvStructuralKey::from_family_spec(&narrow, "qwen35moe").unwrap();
        assert_eq!(
            receipt_scope_in(&receipts, &key, KvPlanePair::INT8_G32, taken()),
            Err(KvFallbackReason::UnsupportedGeometry)
        );
    }

    #[test]
    fn an_equal_key_of_another_weight_quantization_is_not_qualified() {
        let receipts = [synthetic(KvQualificationScope::QualifiedAutomatic)];
        let other = KvQualificationConstraints {
            backend: KvBackendClass::CudaDiscreteAmperePlus,
            weight_file_type: 2,
        };
        assert_eq!(
            receipt_scope_in(&receipts, &qwen36(), KvPlanePair::INT8_G32, other),
            Err(KvFallbackReason::MissingQualification)
        );
    }

    #[test]
    fn a_key_of_another_schema_is_refused() {
        let receipts = [synthetic(KvQualificationScope::QualifiedAutomatic)];
        let mut key = qwen36();
        key.schema = KV_STRUCTURAL_KEY_SCHEMA + 1;
        assert_eq!(
            receipt_scope_in(&receipts, &key, KvPlanePair::INT8_G32, taken()),
            Err(KvFallbackReason::UnknownStructuralDescriptor)
        );
    }

    #[test]
    fn a_pair_no_receipt_covers_names_a_missing_qualification() {
        let receipts = [synthetic(KvQualificationScope::QualifiedAutomatic)];
        assert_eq!(
            receipt_scope_in(&receipts, &qwen36(), KvPlanePair::INT4_SYM_G32, taken()),
            Err(KvFallbackReason::MissingQualification)
        );
    }
}

#[cfg(test)]
mod step_resolution_tests {
    use super::*;
    use crate::family::step::loop_shape::LoopShape;

    fn qwen36_shape() -> LoopShape {
        LoopShape {
            hidden: 2048,
            feed_forward: 512,
            heads_q: 16,
            heads_kv: 2,
            head_dim: 256,
            delta_key_heads: 0,
            delta_key_dim: 0,
            delta_value_heads: 0,
            delta_value_dim: 0,
            conv_kernel: 1,
            vocab: 151_936,
            context: 32_768,
            eps: 1e-6,
        }
    }

    fn identity(architecture: &str) -> CheckpointIdentity {
        CheckpointIdentity {
            architecture: architecture.to_owned(),
            weight_file_type: 15,
        }
    }

    fn resolve(
        architecture: &str,
        device: Option<&crate::family::execution_identity::DeviceRef>,
        request: KvStepRequest,
        research: bool,
    ) -> Result<bool, EngError> {
        step_int8_kv(
            "step.kv_precision",
            &qwen36_shape(),
            &identity(architecture),
            Some((256, 8)),
            device,
            40,
            request,
            research,
        )
    }

    fn resolve_pair(
        device: Option<&crate::family::execution_identity::DeviceRef>,
        request: KvStepRequest,
        research: bool,
    ) -> Result<KvPrecisionResolution, EngError> {
        step_kv_resolution(
            "step.kv_precision",
            &qwen36_shape(),
            &identity("qwen35moe"),
            Some((256, 8)),
            device,
            40,
            4096,
            request,
            research,
        )
    }

    #[test]
    fn a_packed_pair_needs_the_research_opt_in() {
        let device = ampere_device_ref();
        let pair = KvPlanePair::parse_spec("k8v4_sym").unwrap();
        let err = resolve_pair(Some(&device), KvStepRequest::ExplicitPacked(pair), false)
            .expect_err("no receipt names a packed pair");
        assert!(
            err.describe().contains("experimental"),
            "{}",
            err.describe()
        );
        let resolution = resolve_pair(Some(&device), KvStepRequest::ExplicitPacked(pair), true)
            .expect("the opt-in takes the experimental path");
        assert_eq!(resolution.effective, pair);
    }

    #[test]
    fn a_packed_pair_the_target_cannot_run_is_refused_even_with_the_opt_in() {
        let pair = KvPlanePair::parse_spec("k8v4_sym").unwrap();
        assert!(
            resolve_pair(None, KvStepRequest::ExplicitPacked(pair), true).is_err(),
            "no authoritative device record: nothing can be said to run here"
        );
        let uncompiled = KvPlanePair::asymmetric(
            KvFormat::INT6_G32,
            KvFormat::INT5_G32,
            crate::family::kv_format::KvTransformMeta::NONE,
        );
        assert!(
            resolve_pair(
                Some(&ampere_device_ref()),
                KvStepRequest::ExplicitPacked(uncompiled),
                true
            )
            .is_err(),
            "no compiled kernel implements this pair"
        );
    }

    #[test]
    fn a_packed_pair_on_a_geometry_the_kernels_do_not_serve_is_refused() {
        // Group 4 at head_dim 128 is outside the geometry both the q8 and the packed kernels
        // serve, so the pin cannot execute.
        let shape = LoopShape {
            heads_q: 8,
            heads_kv: 2,
            head_dim: 128,
            ..qwen36_shape()
        };
        let pair = KvPlanePair::parse_spec("k8v4_sym").unwrap();
        let err = step_kv_resolution(
            "step.kv_precision",
            &shape,
            &identity("qwen35moe"),
            Some((256, 8)),
            Some(&ampere_device_ref()),
            40,
            4096,
            KvStepRequest::ExplicitPacked(pair),
            true,
        )
        .expect_err("no packed kernel serves group 4 at head_dim 128");
        assert!(
            err.describe().contains("cannot execute"),
            "{}",
            err.describe()
        );

        // The candidate says the same thing as a capability, and says the opposite on the
        // geometry the kernels serve.
        let device = ampere_device_ref();
        let candidate = |shape: &LoopShape| {
            packed_kv_candidate(pair, shape, Some(&device), |_| Ok(1)).expect("candidate")
        };
        let unsupported = candidate(&shape);
        assert_eq!(
            unsupported.unavailable_reason,
            KvFallbackReason::UnsupportedGeometry
        );
        assert!(!unsupported.caps.can_store && !unsupported.caps.has_native_arithmetic);
        let runnable = candidate(&qwen36_shape());
        assert!(runnable.caps.can_store && runnable.caps.can_convert_and_consume);
        assert_eq!(runnable.unavailable_reason, KvFallbackReason::None);
    }

    #[test]
    fn automatic_needs_both_a_receipt_and_an_authoritative_device() {
        assert!(
            !resolve("qwen35moe", None, KvStepRequest::Automatic, false).unwrap(),
            "no device record yet: the conservative reference form"
        );
        let device = ampere_device_ref();
        assert!(
            resolve("qwen35moe", Some(&device), KvStepRequest::Automatic, false).unwrap(),
            "the receipted checkpoint on the receipted class"
        );
        assert!(
            !resolve("qwen4moe", Some(&device), KvStepRequest::Automatic, false).unwrap(),
            "a checkpoint no receipt names is never automatic"
        );
    }

    #[test]
    fn an_explicit_reference_form_is_always_available() {
        let device = ampere_device_ref();
        assert!(
            !resolve(
                "qwen35moe",
                Some(&device),
                KvStepRequest::ExplicitReference,
                false
            )
            .unwrap()
        );
        assert!(!resolve("qwen4moe", None, KvStepRequest::ExplicitReference, false).unwrap());
    }

    #[test]
    fn an_explicit_compact_form_the_target_cannot_run_is_refused() {
        // No authoritative device record: nothing can be said to run here.
        assert!(resolve("qwen35moe", None, KvStepRequest::ExplicitInt8G32, false).is_err());
    }

    #[test]
    fn an_explicit_qualified_compact_form_is_allowed() {
        let device = ampere_device_ref();
        assert!(
            resolve(
                "qwen35moe",
                Some(&device),
                KvStepRequest::ExplicitInt8G32,
                false
            )
            .unwrap()
        );
    }

    #[test]
    fn an_explicit_unqualified_compact_form_needs_the_research_opt_in() {
        let device = ampere_device_ref();
        assert!(
            resolve(
                "qwen4moe",
                Some(&device),
                KvStepRequest::ExplicitInt8G32,
                false
            )
            .is_err(),
            "it runs here, but nothing was measured for it"
        );
        assert!(
            resolve(
                "qwen4moe",
                Some(&device),
                KvStepRequest::ExplicitInt8G32,
                true
            )
            .unwrap(),
            "the research path is the only way through"
        );
    }
}

#[cfg(test)]
mod granularity_tests {
    use super::round_up_to_granularity;

    #[test]
    fn a_whole_number_of_granules_is_left_alone() {
        assert_eq!(round_up_to_granularity(4 << 20, 2 << 20), 4 << 20);
        assert_eq!(round_up_to_granularity(1, 1), 1);
    }

    #[test]
    fn a_partial_granule_is_paid_for_in_full() {
        assert_eq!(round_up_to_granularity((4 << 20) + 1, 2 << 20), 6 << 20);
        assert_eq!(round_up_to_granularity(1, 2 << 20), 2 << 20);
    }

    #[test]
    fn nothing_backed_stays_nothing() {
        assert_eq!(round_up_to_granularity(0, 2 << 20), 0);
    }

    #[test]
    fn rounding_never_reduces_and_never_overflows_silently() {
        for bytes in [1u64, 3, 1024, (2 << 20) - 1, 2 << 20, (2 << 20) + 1] {
            let rounded = round_up_to_granularity(bytes, 2 << 20);
            assert!(rounded >= bytes, "{bytes} -> {rounded}");
            assert_eq!(rounded % (2 << 20), 0, "{bytes} -> {rounded}");
        }
        assert_eq!(round_up_to_granularity(u64::MAX, 2 << 20), u64::MAX);
    }
}

/// Whether a numerical qualification receipt covers this checkpoint's Int8G32 KV cache. A card may
/// hold the compact form. Only a receipt says the numbers were measured for it. Thus an automatic
/// choice waits for one and names why it did not through a recorded refusal. An explicit operator
/// form is not this function's decision: it keeps its precedence.
pub(crate) fn int8_cache_qualified(
    spec: &crate::family::spec::FamilySpec,
    identity: Option<&crate::family::kv_format::policy::CheckpointIdentity>,
    device: Option<&crate::family::execution_identity::DeviceRef>,
) -> bool {
    const GATE: &str = "kv.int8_g32";
    let Some(identity) = identity else {
        crate::family::hardware_capability::record_refusal(
            GATE,
            "the checkpoint declares no general.architecture or general.file_type",
        );
        return false;
    };
    crate::family::kv_format::policy::automatic_int8_kv_for_spec(
        GATE,
        spec,
        &identity.architecture,
        device,
        identity.weight_file_type,
    )
}

#[cfg(test)]
mod tests {
    use super::int8_cache_qualified;
    use crate::family::spec::{QWEN3_6_35B_A3B, QWEN4_35B_A3B};

    /// The loader-to-policy path: the checkpoint's own architecture and the spec the recipe
    /// selected decide whether an automatic Int8G32 choice may stand. This tree records no
    /// numerical receipt, so every automatic choice is refused with a recorded reason; an
    /// explicit operator form keeps its precedence and is not this gate's decision.
    #[test]
    fn no_checkpoint_is_automatically_qualified_without_authoritative_device_facts() {
        let identity = crate::family::kv_format::policy::CheckpointIdentity {
            architecture: "qwen35moe".to_owned(),
            weight_file_type: 15,
        };
        assert!(!int8_cache_qualified(
            &QWEN3_6_35B_A3B,
            Some(&identity),
            None
        ));
        assert!(!int8_cache_qualified(&QWEN4_35B_A3B, Some(&identity), None));
    }

    #[test]
    fn a_checkpoint_that_states_no_identity_is_not_qualified() {
        assert!(!int8_cache_qualified(&QWEN3_6_35B_A3B, None, None));
    }
}
