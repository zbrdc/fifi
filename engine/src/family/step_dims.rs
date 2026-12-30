//! The checked dimensions of one resident step and the options fixed for a session.
//!
//! Pure host arithmetic. Geometry comes from the layout record ([`HostShape`]). The widths of the
//! fused projection outputs come from the output rows of the tensor roles in the inventory, checked
//! against the geometry. No model number is written here.

use crate::family::{host_shape::HostShape, slot_request::SlotRequest};
use crate::{
    EngError,
    family::{
        AttentionKind,
        gguf_model::{Inventory, Role},
        project::cuda::WeightLayout,
    },
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum KvMode {
    Fp16,
    Int8G32,
}

impl KvMode {
    /// The name the activation execution fingerprint embeds. Stated explicitly so the fingerprint
    /// no longer rides the `Debug` derive. The kv-bytes golden's dtype arm pins the two strings
    /// byte-identical to the previous `Debug` text.
    #[cfg_attr(not(test), expect(dead_code, reason = "reached by tests only"))]
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Fp16 => "Fp16",
            Self::Int8G32 => "Int8G32",
        }
    }

    /// Canonical lowercase KV format label matching [`crate::family::kv_format::KvFormat::canonical_name`].
    #[cfg_attr(
        not(all(feature = "native-cuda", target_os = "linux")),
        allow(dead_code, reason = "used by Linux CUDA executors")
    )]
    pub(crate) const fn canonical_label(self) -> &'static str {
        match self {
            Self::Fp16 => "f16",
            Self::Int8G32 => "int8-g32",
        }
    }

    /// The storage format in the shared byte arithmetic (`family::kv_format`):
    /// Int8G32 keeps its one f16 scale per 32-element group (KV8_GROUP, HALF in
    /// `state_layout`).
    pub(crate) fn format(self) -> crate::family::kv_format::KvFormat {
        match self {
            Self::Fp16 => crate::family::kv_format::KvFormat::F16,
            Self::Int8G32 => crate::family::kv_format::KvFormat::INT8_G32,
        }
    }

    /// Projects an authoritative [`crate::family::kv_format::KvFormat`] onto the legacy two-mode
    /// decode-step ABI adapter, failing closed on formats that require the Phase C packed path.
    #[allow(
        dead_code,
        reason = "Phase C adapter projecting authoritative KvFormat onto legacy KvMode"
    )]
    pub(crate) fn from_format(fmt: crate::family::kv_format::KvFormat) -> Result<Self, EngError> {
        match fmt {
            crate::family::kv_format::KvFormat::F16 => Ok(Self::Fp16),
            crate::family::kv_format::KvFormat::Int8 {
                group: 32,
                scale_bytes: 2,
            } => Ok(Self::Int8G32),
            other => Err(EngError::BadRequest(format!(
                "step_dims: KvMode adapter does not represent {other:?}"
            ))),
        }
    }
}

/// What the server asks for. Session admission resolves `Auto` once.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(not(test), expect(dead_code, reason = "reached by tests only"))]
pub(crate) enum KvRequest {
    Fp16,
    Int8,
    Auto,
}

#[cfg_attr(not(test), expect(dead_code, reason = "reached by tests only"))]
impl KvRequest {
    /// Projects this legacy request onto the authoritative shared [`KvPrecisionPolicy`].
    pub(crate) fn to_precision_policy(self) -> crate::family::kv_format::KvPrecisionPolicy {
        use crate::family::kv_format::{
            KvFormat, KvPlanePair, KvPrecisionPolicy, KvPrecisionPreset, KvTransformMeta,
        };
        match self {
            Self::Fp16 => KvPrecisionPolicy::explicit_pinned(KvPlanePair::uniform(
                KvFormat::F16,
                KvTransformMeta::NONE,
            )),
            Self::Int8 => KvPrecisionPolicy::explicit_pinned(KvPlanePair::uniform(
                KvFormat::INT8_G32,
                KvTransformMeta::NONE,
            )),
            Self::Auto => KvPrecisionPolicy::from_preset(KvPrecisionPreset::Quality),
        }
    }

    /// `budget` is the frozen headroom of the host, passed by the admission caller. There is no
    /// default number here, and `Auto` without a frozen budget is an error, not a guess. Delegates
    /// to the shared [`crate::family::kv_format::KvPrecisionPolicy`] resolver so admission uses one
    /// authoritative precision policy contract.
    pub(crate) fn resolve(
        self,
        fp16_bytes: usize,
        budget: Option<usize>,
    ) -> Result<KvMode, EngError> {
        use crate::family::kv_format::{
            KvCandidateCapability, KvCapabilityTriad, KvFallbackReason, KvFormat, KvPlanePair,
            KvQualificationScope, KvTransformMeta,
        };
        if matches!(self, Self::Auto) && budget.is_none() {
            return Err(EngError::BadRequest(
                "KV mode auto needs the frozen headroom budget of this host".to_owned(),
            ));
        }
        let policy = self.to_precision_policy();
        let candidates = [
            KvCandidateCapability {
                pair: KvPlanePair::uniform(KvFormat::F16, KvTransformMeta::NONE),
                caps: KvCapabilityTriad {
                    can_store: true,
                    can_convert_and_consume: true,
                    has_native_arithmetic: true,
                },
                qualification: KvQualificationScope::Reference,
                bytes_per_position: fp16_bytes as u64,
                perf_rank: 1,
                quality_rank: 0,
                unavailable_reason: KvFallbackReason::None,
            },
            KvCandidateCapability {
                pair: KvPlanePair::uniform(KvFormat::INT8_G32, KvTransformMeta::NONE),
                caps: KvCapabilityTriad {
                    can_store: true,
                    can_convert_and_consume: true,
                    has_native_arithmetic: false,
                },
                qualification: KvQualificationScope::QualifiedAutomatic,
                bytes_per_position: 0,
                perf_rank: 0,
                quality_rank: 1,
                unavailable_reason: KvFallbackReason::None,
            },
        ];
        let budget_u64 = match self {
            Self::Auto => budget.map(|b| b as u64),
            Self::Fp16 | Self::Int8 => None,
        };
        let resolved = policy.resolve(&candidates, 1, budget_u64, false)?;
        KvMode::from_format(resolved.effective.k)
    }
}

/// Options fixed for one session (the KV mode cannot change inside it: KV addresses are baked
/// into captured graphs).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct StepOptions {
    pub(crate) kv_mode: KvMode,
    /// Positions the KV cache holds. Allocated once and never grown.
    pub(crate) context_tokens: usize,
    /// DeltaNet state slots. Slot 0 is the committed state (stage 1 uses one). A
    /// speculative-decoding window of M rows may need one more slot per row for rollback. The
    /// per-row snapshot design sets that count. Every slot costs one `DeltaPool` slot (62.8125 MiB
    /// on the 35B-A3B model).
    pub(crate) delta_slots: usize,
    /// Stage 1b: one `xf` buffer per routed expert, so the experts can run on branch streams.
    pub(crate) forked_experts: bool,
    /// The device layout the step runs: the q8_1 producers and MMVQ matvecs of `Native`, or today's
    /// fp16 packs and tiled matmuls of `Tiled`. DERIVED from `CudaWeights::layout()` of the loaded
    /// model by every production caller (the gate). The step refuses a mismatch of the two, and the
    /// default keeps every caller on the tiled path.
    pub(crate) layout: WeightLayout,
    /// The tiered expert mode: `None` is the plain native step. Set only by an explicit config key.
    /// The step then runs eager with a host decision in every layer.
    pub(crate) tiered: Option<TieredPlan>,
}

/// The numbers of the tiered expert mode, plain so `StepOptions` stays `Copy` and `Eq`
/// (fractions are milli-units).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct TieredPlan {
    /// Resolved against the model and the remaining VRAM at bank allocation.
    pub(crate) slots: SlotRequest,
    /// CPU worker threads, 1 to [`TieredPlan::MAX_THREADS`].
    pub(crate) threads: usize,
    /// The longest the host waits for one layer's CPU experts.
    pub(crate) timeout_ms: u32,
    /// Bank swaps per token in thousandths (250 is 0.25).
    pub(crate) swaps_milli: u32,
    /// Popularity decay per token in thousandths (999 is 0.999).
    pub(crate) decay_milli: u32,
    /// Fill the banks with the lowest-numbered experts of every layer before the first token. With
    /// a bank as deep as the layer it makes every pick resident, which the bitwise gate against the
    /// plain step needs.
    pub(crate) preload: bool,
}

impl TieredPlan {
    /// The thread cap: the machine already runs at its thermal limit.
    pub(crate) const MAX_THREADS: usize = 8;

    /// The default stall window of the host pool ([`crate::family::tier_budget::TIERED_STALL_WINDOW_MS`]).
    pub(crate) const DEFAULT_TIMEOUT_MS: u32 = crate::family::tier_budget::TIERED_STALL_WINDOW_MS;

    /// The defaults of the measurements. The caller chooses the slots and the thread count (6 in
    /// the measurements). Stall window is 60 s, 0.25 swaps per token, decay 0.999, and banks are
    /// filled before the first token.
    pub(crate) fn new(slots_per_layer: usize, threads: usize) -> Self {
        Self::from_slots(SlotRequest::Exactly(slots_per_layer), threads)
    }

    pub(crate) fn from_slots(slots: SlotRequest, threads: usize) -> Self {
        Self {
            slots,
            threads,
            timeout_ms: Self::DEFAULT_TIMEOUT_MS,
            swaps_milli: 250,
            decay_milli: 999,
            preload: true,
        }
    }

    pub(crate) fn check(&self) -> Result<(), EngError> {
        let bad = |what: String| Err(EngError::BadRequest(format!("tiered plan: {what}")));
        if self.slots == SlotRequest::Exactly(0) {
            return bad(String::from("slots_per_layer must be above zero"));
        }
        if !(1..=Self::MAX_THREADS).contains(&self.threads) {
            return bad(format!(
                "threads {} is outside 1..={}",
                self.threads,
                Self::MAX_THREADS
            ));
        }
        if !(1..=600_000).contains(&self.timeout_ms) {
            return bad(format!(
                "timeout_ms {} is outside 1..=600000",
                self.timeout_ms
            ));
        }
        if self.swaps_milli > 8_000 {
            return bad(format!("swaps_milli {} is above 8000", self.swaps_milli));
        }
        if !(1..=1_000).contains(&self.decay_milli) {
            return bad(format!(
                "decay_milli {} is outside 1..=1000",
                self.decay_milli
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct StepDims {
    pub(crate) shape: HostShape,
    /// Rows of `AttnQkv`, `AttnGate`, `SsmBeta` and `SsmAlpha` together.
    pub(crate) delta_proj: usize,
    /// Rows of `AttnQ` (query and output gate), `AttnK` and `AttnV` together.
    pub(crate) attn_proj: usize,
}

impl StepDims {
    pub(crate) fn new(shape: &HostShape, inventory: &Inventory) -> Result<Self, EngError> {
        shape.check()?;
        let d = &shape.delta;
        let a = &shape.attn;
        let m = &shape.moe;
        let q_width = a.heads_q * a.head_dim;
        let kv_width = a.heads_kv * a.head_dim;
        let checks = [
            (Role::AttnQkv, d.conv_dim()),
            (Role::AttnGate, d.value_heads * d.value_dim),
            (Role::SsmBeta, d.value_heads),
            (Role::SsmAlpha, d.value_heads),
            (Role::SsmOut, shape.hidden),
            (Role::AttnQ, 2 * q_width),
            (Role::AttnK, kv_width),
            (Role::AttnV, kv_width),
            (Role::AttnOutput, shape.hidden),
            (Role::FfnGateInp, m.experts),
            (Role::FfnGateInpShexp, 1),
            (Role::FfnGateExps, m.inter),
            (Role::FfnUpExps, m.inter),
            (Role::FfnDownExps, shape.hidden),
            (Role::FfnGateShexp, m.shared_inter),
            (Role::FfnUpShexp, m.shared_inter),
            (Role::FfnDownShexp, shape.hidden),
            (Role::Output, shape.vocab),
        ];
        for (role, expected) in checks {
            let rows = role_rows(inventory, role)?;
            if rows != expected {
                return Err(EngError::Checkpoint(format!(
                    "step plan: role {role:?} has {rows} output rows, the layout record needs {expected}"
                )));
            }
        }
        let rows = |role| role_rows(inventory, role);
        Ok(Self {
            shape: shape.clone(),
            delta_proj: rows(Role::AttnQkv)? + rows(Role::AttnGate)? + 2 * rows(Role::SsmBeta)?,
            attn_proj: rows(Role::AttnQ)? + rows(Role::AttnK)? + rows(Role::AttnV)?,
        })
    }

    pub(crate) fn layers_of(&self, kind: AttentionKind) -> usize {
        self.shape.kinds.iter().filter(|&&k| k == kind).count()
    }
}

fn role_rows(inventory: &Inventory, role: Role) -> Result<usize, EngError> {
    let mut found: Option<u64> = None;
    for tensor in inventory.tensors().iter().filter(|t| t.role == role) {
        let rows = tensor.dims.get(1).copied().unwrap_or(1);
        if found.is_some_and(|earlier| earlier != rows) {
            return Err(EngError::Checkpoint(format!(
                "step plan: tensor {} gives role {role:?} another row count",
                tensor.name
            )));
        }
        found = Some(rows);
    }
    found
        .and_then(|rows| usize::try_from(rows).ok())
        .ok_or_else(|| EngError::Checkpoint(format!("step plan: the inventory has no {role:?}")))
}
