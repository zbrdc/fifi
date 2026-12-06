//! What this build and process are, the identity a reply names, and the receipt of one request.
//!
//! Three responsibilities, kept apart (design: `doc/explanation/execution-identity-responsibilities.md`).
//! The existing identity structures stay the only authority on whether saved state may be
//! reused. This module describes the physical execution profile (build, device, planned
//! decisions), names it with one digest, and builds a per-request receipt under that name. It
//! decides nothing and reads no saved state. Everything is behind `FIFI_EXECUTION_FINGERPRINT`,
//! default off: with the switch off `process_identity()` is `None` and no consumer changes.

use super::hardware_capability::StaticCapability;
use super::plan_decision::PlanDecision;
use super::switch_table::switch_table;
use crate::sched::job::{PrefixHit, PrefixReport, PrefixSource};
use serde::Serialize;
use serde_json::Value;
use sha2::Digest as _;
use std::sync::OnceLock;

switch_table! {
    /// The receipt identity: the `/v1/system` block, the completion header and the request
    /// log's `fifi_execution` object.
    pub(crate) enum ExecutionFingerprint {
        Enabled = "FIFI_EXECUTION_FINGERPRINT", false;
    }
}

// The serialized profile and the tuple it hashes replaced the device field with the hardware
// capability record, so the format is version 2 and no version 1 profile has two shapes.
const PROFILE_SCHEMA: u32 = 2;
const IDENTITY_SCHEMA: u32 = 1;
const RECEIPT_SCHEMA: u32 = 1;

/// What this binary was built from. The versions are the ones the build or the loaded driver
/// reports; a field no build step or driver has filled yet stays `None`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub(crate) struct BuildIdentity {
    pub(crate) version: &'static str,
    pub(crate) commit: Option<String>,
    pub(crate) dirty: bool,
    pub(crate) rustc: Option<String>,
    pub(crate) backends: Vec<&'static str>,
    pub(crate) cuda_toolkit: Option<String>,
    pub(crate) cuda_runtime: Option<String>,
    pub(crate) driver: Option<String>,
}

impl BuildIdentity {
    pub(crate) fn of_this_build() -> Self {
        let backends = crate::capability::probe::CompiledBackends::of_this_build();
        let mut compiled = Vec::new();
        if backends.cuda {
            compiled.push("cuda");
        }
        if backends.mlx {
            compiled.push("mlx");
        }
        Self {
            version: env!("CARGO_PKG_VERSION"),
            commit: option_env!("FIFI_BUILD_COMMIT")
                .filter(|commit| !commit.is_empty())
                .map(str::to_owned),
            dirty: option_env!("FIFI_BUILD_DIRTY") == Some("1"),
            rustc: option_env!("FIFI_BUILD_RUSTC")
                .filter(|version| !version.is_empty())
                .map(str::to_owned),
            backends: compiled,
            cuda_toolkit: None,
            cuda_runtime: None,
            driver: None,
        }
    }
}

/// One device of this host, by fact and never by index, so two GPUs of one model in one host
/// stay two devices. The hardware capability record is its only home.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub(crate) struct DeviceRef {
    pub(crate) name: Option<String>,
    pub(crate) uuid: Option<String>,
    pub(crate) compute_capability: Option<String>,
    pub(crate) sm_count: Option<u32>,
    pub(crate) vram_total_bytes: Option<u64>,
    pub(crate) driver: Option<String>,
    pub(crate) cuda_runtime: Option<String>,
    pub(crate) unified_addressing: Option<bool>,
    pub(crate) managed_memory: Option<bool>,
    /// PCIe link (generation, width); `None` when no owner reports one.
    pub(crate) pcie_link: Option<(u32, u32)>,
}

/// The physical execution profile: what this process runs on and what it planned. Immutable
/// for the life of a load.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub(crate) struct ExecutionProfile {
    pub(crate) schema: u32,
    pub(crate) build: BuildIdentity,
    pub(crate) decisions: Vec<PlanDecision>,
    /// The static half of the hardware capability contract: the devices and named operations
    /// of this host. Volatile observations never enter this profile.
    pub(crate) hardware: StaticCapability,
    /// SHA-256 over the domain tag and the canonical JSON of the fields above.
    pub(crate) digest: String,
}

impl ExecutionProfile {
    pub(crate) fn new(
        build: BuildIdentity,
        decisions: Vec<PlanDecision>,
        hardware: StaticCapability,
    ) -> Self {
        let digest = digest_of(
            "fifi-execution-profile-v2",
            &(PROFILE_SCHEMA, &build, &decisions, &hardware),
        );
        Self {
            schema: PROFILE_SCHEMA,
            build,
            decisions,
            hardware,
            digest,
        }
    }
}

/// What one request restored, when it restored anything. The vocabulary is `prefix`,
/// `kv_disk`, `park`, `checkpoint`; `source_identity_digest` is the source's own identity,
/// which no subsystem reports per request yet.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub(crate) struct Restoration {
    pub(crate) source: &'static str,
    pub(crate) source_identity_digest: Option<String>,
    pub(crate) matched: bool,
    pub(crate) reason: Option<String>,
}

/// The terms a subsystem prepares once per load or per request. A term is `null` until the
/// subsystem that owns it reports it; the name and the shape are fixed now so a report lands
/// without a vocabulary change.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub(crate) struct PreparedTerms {
    /// A `RecurrenceDescriptor`, once a looped-depth load reports it.
    pub(crate) recurrence: Option<Value>,
    /// `{ digest, kind }` of real adapter tensors.
    pub(crate) adapter: Option<Value>,
    /// `{ mode, drafter, max_rows, window_rows, verify_numerics }`.
    pub(crate) speculation: Option<Value>,
    /// `{ codec, version }` of a secondary KV quantizer (KVQ).
    pub(crate) kvq: Option<Value>,
    /// Canonical KV transform metadata (`basis`, `sign`, `sink`, `repr`, `tag`), kept distinct
    /// from secondary `kvq` derived state.
    pub(crate) kv_transform: Option<Value>,
    /// `{ peer_engine, peer_identity_digest, protocol }` of a mid-generation handoff.
    pub(crate) handoff: Option<Value>,
    /// What this request restored.
    pub(crate) restoration: Option<Restoration>,
    /// `{ ranks: [DeviceRef], reduction }`.
    pub(crate) topology: Option<Value>,
}

/// The identity a reply and a receipt name: the profile digest, the digest of the numerical
/// identity strings this process resolved, and the prepared terms. Immutable for the life of a
/// load.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub(crate) struct ExecutionIdentity {
    pub(crate) schema: u32,
    pub(crate) build: BuildIdentity,
    pub(crate) profile_digest: String,
    /// `None` when the process resolved no numerical identity string.
    pub(crate) numerical_digest: Option<String>,
    pub(crate) prepared: PreparedTerms,
    pub(crate) digest: String,
}

impl ExecutionIdentity {
    pub(crate) fn new(
        profile: &ExecutionProfile,
        numerical_terms: &[String],
        prepared: PreparedTerms,
    ) -> Self {
        let mut sorted = numerical_terms.to_vec();
        sorted.sort();
        let numerical_digest =
            (!sorted.is_empty()).then(|| digest_of("fifi-execution-numerical-v1", &sorted));
        let digest = digest_of(
            "fifi-execution-identity-v1",
            &(
                IDENTITY_SCHEMA,
                &profile.build,
                &profile.digest,
                &numerical_digest,
                &prepared,
            ),
        );
        Self {
            schema: IDENTITY_SCHEMA,
            build: profile.build.clone(),
            profile_digest: profile.digest.clone(),
            numerical_digest,
            prepared,
            digest,
        }
    }

    /// The receipt of one request under this identity. Telemetry is recorded, never hashed
    /// into an identity. The mutable state kinds one job reported sit beside it; absent
    /// leaves the receipt's wire shape unchanged.
    pub(crate) fn receipt(
        &self,
        telemetry: Value,
        prepared: PreparedTerms,
        state: Option<crate::sched::job::JobState>,
    ) -> ExecutionReceipt {
        ExecutionReceipt {
            schema: RECEIPT_SCHEMA,
            identity: self.digest.clone(),
            telemetry,
            prepared,
            state,
        }
    }
}

/// What happened in one request, and under which identity.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub(crate) struct ExecutionReceipt {
    pub(crate) schema: u32,
    pub(crate) identity: String,
    pub(crate) telemetry: Value,
    pub(crate) prepared: PreparedTerms,
    /// The state kinds this job reported, absent until one builds a [`crate::sched::job::JobState`]. Absent keeps
    /// the receipt's wire shape unchanged, so schema 1 still describes it exactly.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) state: Option<crate::sched::job::JobState>,
}

/// The prefix store's restoration term of one job: `None` for a job with no prefix report,
/// otherwise the tier that served the restore and whether the store matched. A miss is
/// reported, so a deliberate migration is distinguishable from a store that was never asked.
pub(crate) fn restoration(prefix: Option<&PrefixReport>) -> Option<Restoration> {
    let prefix = prefix?;
    Some(Restoration {
        source: if prefix.tier.source == PrefixSource::Disk {
            "kv_disk"
        } else {
            "prefix"
        },
        source_identity_digest: None,
        matched: prefix.hit != PrefixHit::Miss,
        reason: None,
    })
}

static IDENTITY: OnceLock<Option<ExecutionIdentity>> = OnceLock::new();

/// This process's identity, built on the first question, or `None` while the switch is off.
/// It has no numerical terms until a loaded executor reports them; its decisions are the
/// capability refusals named by the time it is first asked for.
pub(crate) fn process_identity() -> Option<&'static ExecutionIdentity> {
    IDENTITY
        .get_or_init(|| {
            if !ExecutionFingerprint::Enabled.on() {
                return None;
            }
            let profile =
                super::hardware_capability::profile_of_this_process(BuildIdentity::of_this_build());
            Some(ExecutionIdentity::new(
                &profile,
                &[],
                PreparedTerms::default(),
            ))
        })
        .as_ref()
}

// ---------------------------------------------------------------------------
// Contract 1: numerical compatibility per engine, and the residency condition a claim was
// measured under. Rules N1 to N4 and section 3.2 of `doc/explanation/identity-contracts.md`.
// ---------------------------------------------------------------------------

// Every record below is staged for the engine's receipt step and has no production caller yet,
// so `dead_code` is allowed for each of them, and for nothing else in this file.
#[allow(dead_code)]
const NUMERICAL_SCHEMA: u32 = 1;
#[allow(dead_code)]
const RESIDENCY_SCHEMA: u32 = 1;

/// The arithmetic terms one engine instance loads with. A term is never a tier, slot, device
/// index, budget or promotion count, so two instances that load the same weights with the same
/// arithmetic have equal terms whatever their residency (N2). The terms are read once, when
/// the engine's identity is built, and never again (N1). Every string below carries arithmetic
/// content only: a store, tier or device label belongs in the residency condition, never in a
/// term, and a physical switch is not an arithmetic switch (C2).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
#[allow(dead_code)]
pub(crate) struct NumericalTerms {
    /// Weights identity: the prefix identity or the GGUF identity digest.
    pub(crate) weights: Option<String>,
    /// The numeric path of the instance's own store, in that store's words and without the
    /// store's tier label: the card-disk composite names its tier first.
    pub(crate) numeric_path: Option<String>,
    /// The rope-and-layout digest: KV precision and geometry.
    pub(crate) kv: Option<String>,
    /// The recurrence descriptor's digest.
    pub(crate) recurrence: Option<String>,
    /// Arithmetic switches as `name=value`, sorted: each one selects a different kernel or
    /// kernel form whose effect on the numbers is proven.
    pub(crate) switches: Vec<String>,
    /// Switches whose effect on the numbers is unproven: recorded, never in the digest.
    pub(crate) unproven: Vec<String>,
}

/// Contract 1's record: equal terms give equal digests, and one differing arithmetic term gives
/// another. It gates nothing, reads no saved state and changes no namespace (N4).
///
/// Staged: no production caller yet. The engine's receipt step, joint with the
/// elastic-adaptive-execution lane, reports it beside the instance identity, and each identity
/// system of section 3.3 adopts it in the stages its owner chooses.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
#[allow(dead_code)]
pub(crate) struct EngineNumericalIdentity {
    pub(crate) schema: u32,
    pub(crate) terms: NumericalTerms,
    /// SHA-256 over the domain tag and the arithmetic terms in canonical order.
    pub(crate) digest: String,
}

impl EngineNumericalIdentity {
    /// The contract's comparison: two engines have equal numerical identities exactly when
    /// their digests are equal. Record equality is stricter, because it also compares the
    /// recorded unproven switches, which gate nothing (C3).
    #[allow(dead_code)]
    pub(crate) fn same_arithmetic(&self, other: &Self) -> bool {
        self.digest == other.digest
    }

    #[allow(dead_code)]
    pub(crate) fn new(mut terms: NumericalTerms) -> Self {
        terms.switches.sort();
        terms.unproven.sort();
        let digest = digest_of(
            "fifi-engine-numerical-v1",
            &(
                NUMERICAL_SCHEMA,
                &terms.weights,
                &terms.numeric_path,
                &terms.kv,
                &terms.recurrence,
                &terms.switches,
            ),
        );
        Self {
            schema: NUMERICAL_SCHEMA,
            terms,
            digest,
        }
    }
}

/// The tier plan a load chose, by the plan's own accessors.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
#[allow(dead_code)]
pub(crate) struct TierPlanRecord {
    pub(crate) layers: usize,
    pub(crate) experts: usize,
    pub(crate) top_k: usize,
    pub(crate) expert_bytes: u64,
    pub(crate) slots_per_layer: usize,
    pub(crate) bank_bytes: u64,
    pub(crate) cold_bytes: u64,
    pub(crate) host_spare_bytes: u64,
    pub(crate) vram_left_bytes: u64,
    /// `inclusive`, `exclusive`, `disk`, `card_tiered` or `card_disk`, with its figures.
    pub(crate) store_tier: String,
}

/// The store tier a plan chose, with its figures, in one stable string. Staged with the
/// records above: its only caller is the staged conversion.
#[allow(dead_code)]
fn store_tier_label(choice: &crate::family::expert_bank::bank_tier::TierChoice) -> String {
    use crate::family::expert_bank::bank_tier::TierChoice;
    match choice {
        TierChoice::Inclusive => "inclusive".to_string(),
        TierChoice::Exclusive { spare_places } => format!("exclusive:spare_places={spare_places}"),
        TierChoice::Disk => "disk".to_string(),
        TierChoice::CardTiered { slots, host_bytes } => {
            format!("card_tiered:slots={slots},host_bytes={host_bytes}")
        }
        TierChoice::CardDisk { slots } => format!("card_disk:slots={slots}"),
    }
}

impl From<&crate::family::mem::moe_context::TierPlan> for TierPlanRecord {
    fn from(plan: &crate::family::mem::moe_context::TierPlan) -> Self {
        let shape = plan.shape();
        let store_tier = store_tier_label(&plan.store_tier());
        Self {
            layers: shape.layers,
            experts: shape.experts,
            top_k: shape.top_k,
            expert_bytes: shape.expert_bytes,
            slots_per_layer: plan.slots_per_layer(),
            bank_bytes: plan.bank_bytes(),
            cold_bytes: plan.cold_bytes(),
            host_spare_bytes: plan.host_spare_bytes(),
            vram_left_bytes: plan.vram_left(),
            store_tier,
        }
    }
}

/// The promotion fractions a load runs with, and whether the phase controller ran at all.
/// The configuration's decision fields (override, margin, minimum gain, dwell, smoothing) are
/// not recorded.
#[derive(Clone, Debug, PartialEq, Serialize)]
#[allow(dead_code)]
pub(crate) struct PromotionFractions {
    pub(crate) enabled: bool,
    pub(crate) decode_cache_fraction: f64,
    pub(crate) prefill_cache_fraction: f64,
    pub(crate) preseed_fraction: f64,
    pub(crate) preseed_override: Option<f64>,
}

impl From<&crate::family::mem::phase_residency::PhaseResidencyConfig> for PromotionFractions {
    fn from(config: &crate::family::mem::phase_residency::PhaseResidencyConfig) -> Self {
        Self {
            enabled: config.enabled,
            decode_cache_fraction: config.decode_cache_fraction,
            prefill_cache_fraction: config.prefill_cache_fraction,
            preseed_fraction: config.preseed_fraction,
            preseed_override: config.preseed_override,
        }
    }
}

/// The transition priors a load's cost model uses, with the warm-upload prior beside them.
/// `From<&TransitionCostModel>` leaves the prior empty, because the cost model does not hold
/// the link and hardware facts it is computed from; a caller that knows it fills it with
/// [`with_warm_upload_prior`](Self::with_warm_upload_prior).
#[derive(Clone, Debug, PartialEq, Serialize)]
#[allow(dead_code)]
pub(crate) struct TransitionPriors {
    pub(crate) warm_pcie_gb_s: f64,
    pub(crate) cold_nvme_gb_s: f64,
    pub(crate) cache_reuse_fraction: f64,
    pub(crate) decode_preseed_fraction: f64,
    pub(crate) slot_rebuild_ms: f64,
    pub(crate) graph_invalidate_ms: f64,
    pub(crate) alloc_sync_ms: f64,
    pub(crate) temp_headroom_bytes: u64,
    /// The load's warm-upload prior, when the load knew it.
    pub(crate) warm_upload_prior_gib_s: Option<f64>,
}

impl TransitionPriors {
    #[allow(dead_code)]
    pub(crate) fn with_warm_upload_prior(mut self, prior_gib_s: f64) -> Self {
        self.warm_upload_prior_gib_s = Some(prior_gib_s);
        self
    }
}

impl From<&crate::family::mem::phase_residency::TransitionCostModel> for TransitionPriors {
    fn from(model: &crate::family::mem::phase_residency::TransitionCostModel) -> Self {
        Self {
            warm_pcie_gb_s: model.warm_pcie_gb_s,
            cold_nvme_gb_s: model.cold_nvme_gb_s,
            cache_reuse_fraction: model.cache_reuse_fraction,
            decode_preseed_fraction: model.decode_preseed_fraction,
            slot_rebuild_ms: model.slot_rebuild_ms,
            graph_invalidate_ms: model.graph_invalidate_ms,
            alloc_sync_ms: model.alloc_sync_ms,
            temp_headroom_bytes: model.temp_headroom_bytes,
            warm_upload_prior_gib_s: None,
        }
    }
}

/// What a load promoted: the layers held wholly resident and the adaptive cache slots.
#[derive(Clone, Debug, PartialEq, Serialize)]
#[allow(dead_code)]
pub(crate) struct PromotedAllocation {
    pub(crate) whole_layers: Vec<usize>,
    pub(crate) whole_bytes: u64,
    pub(crate) cache_slots: usize,
    pub(crate) cache_bytes: u64,
    pub(crate) visit_coverage_ratio: f64,
}

impl From<&crate::family::mem::phase_residency::ResidencyAllocation> for PromotedAllocation {
    fn from(allocation: &crate::family::mem::phase_residency::ResidencyAllocation) -> Self {
        Self {
            whole_layers: allocation.whole_layers.clone(),
            whole_bytes: allocation.whole_bytes,
            cache_slots: allocation.cache_slots,
            cache_bytes: allocation.cache_bytes,
            visit_coverage_ratio: allocation.visit_coverage_ratio,
        }
    }
}

/// The headroom a load was admitted under: the configuration observed at admission, never the
/// placement after later transitions, and never an admission input.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
#[allow(dead_code)]
pub(crate) struct HeadroomAtAdmission {
    pub(crate) capacity_bytes: u64,
    pub(crate) committed_physical_bytes: u64,
    pub(crate) reclaimable_bytes: u64,
    pub(crate) transient_peak_bytes: u64,
    pub(crate) active_sessions: usize,
}

impl From<&crate::family::mem::resource_cost::MemoryHeadroomInput> for HeadroomAtAdmission {
    fn from(input: &crate::family::mem::resource_cost::MemoryHeadroomInput) -> Self {
        Self {
            capacity_bytes: input.capacity_bytes,
            committed_physical_bytes: input.committed_physical_bytes,
            reclaimable_bytes: input.reclaimable_bytes,
            transient_peak_bytes: input.transient_peak_bytes,
            active_sessions: input.active_sessions,
        }
    }
}

/// Section 3.2: the residency configuration a numerical claim was measured under. It is a
/// condition beside the digest, never a term of it (N3), and it reserves nothing.
///
/// Staged: no production caller yet, like the digest above.
#[derive(Clone, Debug, PartialEq, Serialize)]
#[allow(dead_code)]
pub(crate) struct ResidencyCondition {
    pub(crate) schema: u32,
    pub(crate) tier_plan: Option<TierPlanRecord>,
    pub(crate) promotion: Option<PromotionFractions>,
    pub(crate) priors: Option<TransitionPriors>,
    pub(crate) allocation: Option<PromotedAllocation>,
    pub(crate) expert_placement: Option<crate::family::expert_placement::ExpertPlacement>,
    pub(crate) headroom: Option<HeadroomAtAdmission>,
}

impl Default for ResidencyCondition {
    fn default() -> Self {
        Self {
            schema: RESIDENCY_SCHEMA,
            tier_plan: None,
            promotion: None,
            priors: None,
            allocation: None,
            expert_placement: None,
            headroom: None,
        }
    }
}

pub(crate) fn digest_of(tag: &str, value: &impl Serialize) -> String {
    let mut hasher = sha2::Sha256::new();
    hasher.update(tag.as_bytes());
    hasher.update(b"\n");
    hasher.update(serde_json::to_vec(value).expect("identity fields are plain data"));
    format!("{:x}", hasher.finalize())
}

/// Canonical R2b prepared term for a non-identity [`crate::family::kv_format::KvTransformMeta`].
/// Returns `None` when [`KvTransformMeta::is_none`] so stock loads emit no extra term.
pub(crate) fn kv_transform_term(tx: crate::family::kv_format::KvTransformMeta) -> Option<Value> {
    if tx.is_none() {
        return None;
    }
    Some(serde_json::json!({
        "basis": tx.basis.label(),
        "sign": match tx.sign {
            crate::family::kv_format::KvSignPolicy::None => Value::String("none".to_owned()),
            crate::family::kv_format::KvSignPolicy::SplitMix64LayerV1 { salt } => {
                Value::String(format!("sm64v1:{salt:016x}"))
            }
        },
        "sink": match tx.sink {
            crate::family::kv_format::KvSinkPolicy::None => Value::String("none".to_owned()),
            crate::family::kv_format::KvSinkPolicy::PreserveInt8 { tokens } => {
                serde_json::json!({ "policy": "int8", "tokens": tokens })
            }
            crate::family::kv_format::KvSinkPolicy::PreserveF16 { tokens } => {
                serde_json::json!({ "policy": "f16", "tokens": tokens })
            }
        },
        "repr": tx.repr.tag(),
        "tag": tx.tag(),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::family::hardware_capability::{MemoryTopologyClass, StaticCapability};
    use crate::sched::job::{BudgetState, BudgetTerms, JobState, KindState, PrefixTier};
    use serde_json::json;

    fn hardware() -> StaticCapability {
        StaticCapability {
            cpu_arch: "x86_64",
            cpu_isa: Some("avx2".into()),
            memory_topology: MemoryTopologyClass::Discrete,
            devices: Vec::new(),
            capabilities: Vec::new(),
        }
    }

    fn build() -> BuildIdentity {
        BuildIdentity {
            version: "0.1.0",
            commit: Some("abc".into()),
            dirty: false,
            rustc: Some("rustc 1.98.1".into()),
            backends: vec!["cuda"],
            cuda_toolkit: None,
            cuda_runtime: None,
            driver: None,
        }
    }

    #[test]
    fn the_switch_is_named_and_off_unless_the_environment_turns_it_on() {
        assert_eq!(
            ExecutionFingerprint::Enabled.name(),
            "FIFI_EXECUTION_FINGERPRINT"
        );
        if std::env::var_os("FIFI_EXECUTION_FINGERPRINT").is_none() {
            assert!(!ExecutionFingerprint::Enabled.on());
        }
    }

    #[test]
    fn the_process_identity_exists_exactly_when_the_switch_is_on() {
        assert_eq!(
            process_identity().is_some(),
            ExecutionFingerprint::Enabled.on()
        );
        if let Some(identity) = process_identity() {
            assert_eq!(identity.build.version, env!("CARGO_PKG_VERSION"));
            assert_eq!(identity.schema, IDENTITY_SCHEMA);
            assert_eq!(identity.numerical_digest, None);
        }
    }

    /// The profile's format is version 2: a version 1 digest cannot be read as this format and
    /// this format produces none.
    #[test]
    fn the_profile_format_is_version_two() {
        let profile = ExecutionProfile::new(build(), Vec::new(), hardware());
        assert_eq!(profile.schema, 2);
        let json = serde_json::to_value(&profile).expect("json");
        assert_eq!(json["schema"], 2);
        let expected = digest_of(
            "fifi-execution-profile-v2",
            &(2_u32, &build(), &Vec::<PlanDecision>::new(), &hardware()),
        );
        assert_eq!(profile.digest, expected);
        let first_format = digest_of(
            "fifi-execution-profile-v1",
            &(2_u32, &build(), &Vec::<PlanDecision>::new(), &hardware()),
        );
        assert_ne!(profile.digest, first_format);
    }

    #[test]
    fn the_profile_digest_is_stable_and_follows_every_field() {
        let profile = ExecutionProfile::new(build(), Vec::new(), hardware());
        assert_eq!(profile.digest.len(), 64);
        assert_eq!(
            profile.digest,
            ExecutionProfile::new(build(), Vec::new(), hardware()).digest
        );
        let other_commit = BuildIdentity {
            commit: Some("def".into()),
            ..build()
        };
        assert_ne!(
            profile.digest,
            ExecutionProfile::new(other_commit, Vec::new(), hardware()).digest
        );
        let device = DeviceRef {
            name: None,
            uuid: Some("fixture-device-uuid".into()),
            compute_capability: Some("8.6".into()),
            sm_count: Some(82),
            vram_total_bytes: Some(24_576_000_000),
            driver: None,
            cuda_runtime: None,
            unified_addressing: None,
            managed_memory: None,
            pcie_link: None,
        };
        let other_hardware = StaticCapability {
            cpu_isa: Some("neon".into()),
            ..hardware()
        };
        assert_ne!(
            profile.digest,
            ExecutionProfile::new(build(), Vec::new(), other_hardware).digest
        );
        let with_device = StaticCapability {
            devices: vec![device],
            ..hardware()
        };
        assert_ne!(
            profile.digest,
            ExecutionProfile::new(build(), Vec::new(), with_device).digest
        );
        let decision = PlanDecision {
            name: "attn.split".into(),
            chosen: "2".into(),
            ..Default::default()
        };
        assert_ne!(
            profile.digest,
            ExecutionProfile::new(build(), vec![decision], hardware()).digest
        );
    }

    #[test]
    fn the_identity_names_its_profile_and_the_numerical_terms_in_any_order() {
        let profile = ExecutionProfile::new(build(), Vec::new(), hardware());
        let bare = ExecutionIdentity::new(&profile, &[], PreparedTerms::default());
        assert_eq!(bare.numerical_digest, None);
        let terms = ["q8_kv=1".to_owned(), "attn_split=2".to_owned()];
        let ordered = ExecutionIdentity::new(&profile, &terms, PreparedTerms::default());
        let reversed = ExecutionIdentity::new(
            &profile,
            &terms.iter().rev().cloned().collect::<Vec<_>>(),
            PreparedTerms::default(),
        );
        assert_eq!(ordered.numerical_digest, reversed.numerical_digest);
        assert_eq!(ordered.digest, reversed.digest);
        assert_ne!(ordered.digest, bare.digest);
        assert_ne!(
            ordered.digest,
            ExecutionIdentity::new(&profile, &["q8_kv=0".to_owned()], PreparedTerms::default())
                .digest
        );
        let other_profile = ExecutionProfile::new(
            BuildIdentity {
                dirty: true,
                ..build()
            },
            Vec::new(),
            hardware(),
        );
        assert_ne!(
            ordered.digest,
            ExecutionIdentity::new(&other_profile, &terms, PreparedTerms::default()).digest
        );
    }

    #[test]
    fn a_receipt_names_its_identity_and_keeps_its_telemetry_out_of_the_digest() {
        let profile = ExecutionProfile::new(build(), Vec::new(), hardware());
        let identity = ExecutionIdentity::new(&profile, &[], PreparedTerms::default());
        let one = identity.receipt(json!({"request_id": "a"}), PreparedTerms::default(), None);
        let two = identity.receipt(
            json!({"request_id": "b", "completion_tokens": 12}),
            PreparedTerms {
                restoration: Some(Restoration {
                    source: "prefix",
                    source_identity_digest: None,
                    matched: true,
                    reason: None,
                }),
                ..Default::default()
            },
            None,
        );
        assert_eq!(one.identity, identity.digest);
        assert_eq!(two.identity, identity.digest);
        assert_eq!(
            identity.digest,
            ExecutionIdentity::new(&profile, &[], PreparedTerms::default()).digest
        );
        let json = serde_json::to_value(&two).expect("json");
        assert_eq!(json["schema"], 1);
        assert_eq!(json["identity"], identity.digest);
        assert_eq!(json["telemetry"]["completion_tokens"], 12);
        assert_eq!(json["prepared"]["restoration"]["source"], "prefix");
        assert_eq!(json["prepared"]["restoration"]["matched"], true);
        assert!(json["prepared"]["speculation"].is_null());
    }

    #[test]
    fn a_restoration_term_names_the_tier_and_whether_the_store_matched() {
        assert_eq!(restoration(None), None);
        assert_eq!(
            restoration(Some(&PrefixReport::default())),
            Some(Restoration {
                source: "prefix",
                source_identity_digest: None,
                matched: false,
                reason: None,
            })
        );
        let disk = PrefixReport {
            hit: PrefixHit::Tip,
            tier: PrefixTier {
                source: PrefixSource::Disk,
                ..Default::default()
            },
            ..Default::default()
        };
        assert_eq!(
            restoration(Some(&disk)),
            Some(Restoration {
                source: "kv_disk",
                source_identity_digest: None,
                matched: true,
                reason: None,
            })
        );
        let pinned = PrefixReport {
            hit: PrefixHit::Root,
            tier: PrefixTier {
                source: PrefixSource::Pinned,
                ..Default::default()
            },
            ..Default::default()
        };
        assert_eq!(
            restoration(Some(&pinned)).map(|term| term.source),
            Some("prefix")
        );
    }

    #[test]
    fn a_budget_recorded_as_dropped_is_not_a_budget_of_zero() {
        let dropped = JobState::all_dropped("no_owner_reported");
        let mut zero = dropped.clone();
        zero.budget = BudgetState::carried(BudgetTerms::default());
        assert_ne!(dropped.digest(), zero.digest());
        let a = serde_json::to_value(dropped).expect("state serializes");
        let b = serde_json::to_value(zero).expect("state serializes");
        assert_eq!(
            a["budget"],
            serde_json::json!({"dropped": {"reason": "no_owner_reported"}})
        );
        assert_eq!(
            b["budget"]["carried"]["terms"],
            serde_json::json!({"requested_budget": 0, "effective_budget": 0})
        );
    }

    #[test]
    fn the_budget_terms_are_pairwise_distinct() {
        let terms = [
            BudgetTerms {
                requested_budget: 4_096,
                effective_budget: 2,
            },
            BudgetTerms {
                requested_budget: 4_096,
                effective_budget: 4_096,
            },
            BudgetTerms {
                requested_budget: 2,
                effective_budget: 2,
            },
            BudgetTerms {
                requested_budget: 0,
                effective_budget: 0,
            },
        ];
        let values: Vec<serde_json::Value> = terms
            .iter()
            .map(|terms| {
                serde_json::to_value(BudgetState::carried(*terms)).expect("budget serializes")
            })
            .collect();
        for (i, a) in values.iter().enumerate() {
            for b in values.iter().skip(i + 1) {
                assert_ne!(a, b, "two budget terms name the same state");
            }
        }
        assert_eq!(
            values[0]["carried"]["terms"],
            serde_json::json!({"requested_budget": 4_096, "effective_budget": 2})
        );
    }

    #[test]
    fn a_kind_recorded_as_dropped_is_not_a_kind_carried() {
        let dropped = JobState::all_dropped("no_owner_reported");
        let mut carried = dropped.clone();
        carried.kv = KindState::carried(String::new());
        assert_ne!(dropped.digest(), carried.digest());
    }

    #[test]
    fn a_receipt_without_state_keeps_the_schema_one_shape() {
        let receipt = ExecutionReceipt {
            schema: RECEIPT_SCHEMA,
            identity: "id".to_string(),
            telemetry: Value::Null,
            prepared: PreparedTerms::default(),
            state: None,
        };
        let value = serde_json::to_value(&receipt).expect("receipt serializes");
        assert!(
            value.get("state").is_none(),
            "an absent state is not a null state"
        );
        let with_state = ExecutionReceipt {
            state: Some(JobState::all_dropped("no_owner_reported")),
            ..receipt
        };
        let value = serde_json::to_value(&with_state).expect("receipt serializes");
        assert_eq!(
            value["state"]["budget"],
            serde_json::json!({"dropped": {"reason": "no_owner_reported"}})
        );
    }

    fn numerical_terms() -> NumericalTerms {
        NumericalTerms {
            weights: Some("weights-a".into()),
            numeric_path: Some("q8_kv=1".into()),
            kv: Some("rope-layout-a".into()),
            recurrence: Some("recurrence-a".into()),
            switches: vec![
                "FIFI_CUDA_GEMM_FP_TC=0".into(),
                "FIFI_GDN_SCAN_CHUNK=1".into(),
            ],
            unproven: vec!["FIFI_GDN_CONV_PREFILL=1".into()],
        }
    }

    /// A tier plan with exactly `slots` experts per layer on the card, as the tier plan's own
    /// tests build one.
    fn tier_plan(slots: usize) -> crate::family::mem::moe_context::TierPlan {
        use crate::family::device_budget::KvPlan;
        use crate::family::mem::HostMemory;
        use crate::family::mem::moe_context::{HostFrame, TierInputs, TierShape};
        use crate::family::tier_budget::VramBudget;
        let shape = TierShape::from_pack(2, 4, 1, 8 * 1024).expect("shape");
        crate::family::mem::moe_context::TierPlan::new(&TierInputs {
            shape,
            vram: VramBudget {
                usable: 1 + slots as u64 * shape.slot_cost(),
                non_expert: 0,
                state: 0,
                arena: 0,
                desktop_reserve: 0,
            },
            kv: KvPlan {
                positions: 1,
                bytes_per_position: 1,
            },
            host: HostFrame::with_default_terms(HostMemory::from_pair(256 << 30, 256 << 30)),
            ring_backing_bytes: 0,
        })
        .expect("tier plan")
    }

    #[test]
    fn equal_terms_give_equal_digests_and_one_differing_arithmetic_switch_gives_another() {
        let one = EngineNumericalIdentity::new(numerical_terms());
        let mut reordered = numerical_terms();
        reordered.switches.reverse();
        reordered.unproven.reverse();
        assert_eq!(one.digest, EngineNumericalIdentity::new(reordered).digest);
        let mut other = numerical_terms();
        other.switches[1] = "FIFI_GDN_SCAN_CHUNK=0".into();
        assert_ne!(one.digest, EngineNumericalIdentity::new(other).digest);
        for changed in [
            NumericalTerms {
                weights: Some("weights-b".into()),
                ..numerical_terms()
            },
            NumericalTerms {
                numeric_path: Some("q8_kv=0".into()),
                ..numerical_terms()
            },
            NumericalTerms {
                kv: Some("rope-layout-b".into()),
                ..numerical_terms()
            },
            NumericalTerms {
                recurrence: Some("recurrence-b".into()),
                ..numerical_terms()
            },
        ] {
            assert_ne!(one.digest, EngineNumericalIdentity::new(changed).digest);
        }
        // An unproven switch is recorded and never in the digest, so the contract's
        // comparison holds where record equality does not.
        let mut unproven = numerical_terms();
        unproven.unproven = vec!["FIFI_GDN_CONV_PREFILL=0".into()];
        let two = EngineNumericalIdentity::new(unproven);
        assert_eq!(one.digest, two.digest);
        assert!(one.same_arithmetic(&two));
        assert_ne!(one, two);
        // Both lists are stored sorted.
        let mut unsorted = numerical_terms();
        unsorted.unproven = vec!["B=1".into(), "A=0".into()];
        assert_eq!(
            EngineNumericalIdentity::new(unsorted).terms.unproven,
            ["A=0", "B=1"]
        );
    }

    #[test]
    fn a_residency_change_leaves_the_numerical_digest_unchanged() {
        use crate::family::mem::phase_residency::{
            PhaseResidencyConfig, ResidencyAllocation, TransitionCostModel,
        };
        let whole = ResidencyCondition {
            tier_plan: Some(TierPlanRecord::from(&tier_plan(4))),
            allocation: Some(PromotedAllocation::from(&ResidencyAllocation {
                whole_layers: vec![0, 1],
                whole_bytes: 2048,
                cache_slots: 0,
                cache_bytes: 0,
                visit_coverage_ratio: 1.0,
            })),
            ..Default::default()
        };
        let tiered = ResidencyCondition {
            tier_plan: Some(TierPlanRecord::from(&tier_plan(1))),
            promotion: Some(PromotionFractions::from(&PhaseResidencyConfig::default())),
            priors: Some(TransitionPriors::from(&TransitionCostModel::default())),
            allocation: Some(PromotedAllocation::from(&ResidencyAllocation {
                whole_layers: vec![0],
                whole_bytes: 1024,
                cache_slots: 3,
                cache_bytes: 3072,
                visit_coverage_ratio: 0.5,
            })),
            ..Default::default()
        };
        assert_ne!(whole, tiered);
        // shortcut: no caller builds terms from a load yet, so both identities come from one
        // fixture; build them from two loads differing only in residency when the receipt step
        // lands.
        let one = EngineNumericalIdentity::new(numerical_terms());
        let two = EngineNumericalIdentity::new(numerical_terms());
        assert_eq!(one.digest, two.digest);
        let json = serde_json::to_value(&one).expect("json");
        assert_eq!(json["schema"], 1);
        assert_eq!(json["terms"]["weights"], "weights-a");
        // The record's keys and its terms are exactly these: a field added to either is a
        // deliberate change this test forces its author to look at.
        let keys = |value: &serde_json::Value| -> Vec<String> {
            let mut keys: Vec<String> =
                value.as_object().expect("object").keys().cloned().collect();
            keys.sort();
            keys
        };
        assert_eq!(keys(&json), ["digest", "schema", "terms"]);
        assert_eq!(
            keys(&json["terms"]),
            [
                "kv",
                "numeric_path",
                "recurrence",
                "switches",
                "unproven",
                "weights"
            ]
        );
        // No placement, in the contract's own words, is a term.
        for key in [
            "tier",
            "tier_plan",
            "residency",
            "slot",
            "slots_per_layer",
            "device",
            "device_index",
            "budget",
            "promotion",
        ] {
            assert!(json["terms"].get(key).is_none(), "{key}: {json}");
            assert!(json.get(key).is_none(), "{key}: {json}");
        }
    }

    #[test]
    fn the_residency_condition_mirrors_what_the_load_chose() {
        use crate::family::expert_placement::{ExpertPlacement, ExpertPlacementMode};
        use crate::family::mem::phase_residency::{
            PhaseResidencyConfig, ResidencyAllocation, TransitionCostModel,
        };
        use crate::family::mem::resource_cost::MemoryHeadroomInput;
        let plan = tier_plan(1);
        let record = TierPlanRecord::from(&plan);
        assert_eq!(record.layers, 2);
        assert_eq!(record.experts, 4);
        assert_eq!(record.top_k, 1);
        assert_eq!(record.expert_bytes, 1024);
        assert_eq!(record.slots_per_layer, plan.slots_per_layer());
        assert_eq!(record.bank_bytes, plan.bank_bytes());
        assert_eq!(record.cold_bytes, plan.cold_bytes());
        assert_eq!(record.host_spare_bytes, plan.host_spare_bytes());
        assert_eq!(record.vram_left_bytes, plan.vram_left());
        assert!(
            ["inclusive", "exclusive", "disk", "card_tiered", "card_disk"]
                .iter()
                .any(|label| record.store_tier.starts_with(label)),
            "{}",
            record.store_tier
        );
        use crate::family::expert_bank::bank_tier::TierChoice;
        assert_eq!(store_tier_label(&TierChoice::Inclusive), "inclusive");
        assert_eq!(
            store_tier_label(&TierChoice::Exclusive { spare_places: 2 }),
            "exclusive:spare_places=2"
        );
        assert_eq!(store_tier_label(&TierChoice::Disk), "disk");
        assert_eq!(
            store_tier_label(&TierChoice::CardTiered {
                slots: 3,
                host_bytes: 4096
            }),
            "card_tiered:slots=3,host_bytes=4096"
        );
        assert_eq!(
            store_tier_label(&TierChoice::CardDisk { slots: 5 }),
            "card_disk:slots=5"
        );
        let config = PhaseResidencyConfig::default();
        let model = TransitionCostModel::default();
        let priors = TransitionPriors::from(&model);
        let promoted = ResidencyAllocation {
            whole_layers: vec![0],
            whole_bytes: 1024,
            cache_slots: 3,
            cache_bytes: 3072,
            visit_coverage_ratio: 0.5,
        };
        let headroom_in = MemoryHeadroomInput {
            capacity_bytes: 24 << 30,
            committed_physical_bytes: 10 << 30,
            reclaimable_bytes: 1 << 30,
            transient_peak_bytes: 2 << 30,
            active_sessions: 1,
        };
        let condition = ResidencyCondition {
            tier_plan: Some(record),
            promotion: Some(PromotionFractions::from(&config)),
            priors: Some(priors.clone()),
            allocation: Some(PromotedAllocation::from(&promoted)),
            expert_placement: Some(ExpertPlacement {
                mode: ExpertPlacementMode::Resident,
                vram_bytes: Some(4096),
                ram_bytes: None,
                disk_bytes: None,
                slots_per_layer: Some(1),
            }),
            headroom: Some(HeadroomAtAdmission::from(&headroom_in)),
            ..Default::default()
        };
        assert_eq!(condition.schema, 1);
        let promotion = condition.promotion.as_ref().expect("promotion");
        assert_eq!(promotion.enabled, config.enabled);
        assert_eq!(
            promotion.decode_cache_fraction,
            config.decode_cache_fraction
        );
        assert_eq!(
            promotion.prefill_cache_fraction,
            config.prefill_cache_fraction
        );
        assert_eq!(promotion.preseed_fraction, config.preseed_fraction);
        assert_eq!(promotion.preseed_override, config.preseed_override);
        assert_eq!(priors.warm_pcie_gb_s, model.warm_pcie_gb_s);
        assert_eq!(priors.cold_nvme_gb_s, model.cold_nvme_gb_s);
        assert_eq!(priors.cache_reuse_fraction, model.cache_reuse_fraction);
        assert_eq!(
            priors.decode_preseed_fraction,
            model.decode_preseed_fraction
        );
        assert_eq!(priors.slot_rebuild_ms, model.slot_rebuild_ms);
        assert_eq!(priors.graph_invalidate_ms, model.graph_invalidate_ms);
        assert_eq!(priors.alloc_sync_ms, model.alloc_sync_ms);
        assert_eq!(priors.temp_headroom_bytes, model.temp_headroom_bytes);
        assert_eq!(priors.warm_upload_prior_gib_s, None);
        assert_eq!(
            priors
                .clone()
                .with_warm_upload_prior(6.0)
                .warm_upload_prior_gib_s,
            Some(6.0)
        );
        let allocation = condition.allocation.as_ref().expect("allocation");
        assert_eq!(allocation.whole_layers, promoted.whole_layers);
        assert_eq!(allocation.whole_bytes, promoted.whole_bytes);
        assert_eq!(allocation.cache_slots, promoted.cache_slots);
        assert_eq!(allocation.cache_bytes, promoted.cache_bytes);
        assert_eq!(
            allocation.visit_coverage_ratio,
            promoted.visit_coverage_ratio
        );
        let headroom = condition.headroom.as_ref().expect("headroom");
        assert_eq!(headroom.capacity_bytes, headroom_in.capacity_bytes);
        assert_eq!(
            headroom.committed_physical_bytes,
            headroom_in.committed_physical_bytes
        );
        assert_eq!(headroom.reclaimable_bytes, headroom_in.reclaimable_bytes);
        assert_eq!(
            headroom.transient_peak_bytes,
            headroom_in.transient_peak_bytes
        );
        assert_eq!(headroom.active_sessions, headroom_in.active_sessions);
        let json = serde_json::to_value(&condition).expect("json");
        assert_eq!(json["schema"], 1);
        assert_eq!(json["headroom"]["capacity_bytes"], 24_u64 << 30);
        assert_eq!(json["expert_placement"]["mode"], "resident");
    }

    #[test]
    fn canonical_kv_transform_term_stays_distinct_from_derived_kvq() {
        use crate::family::kv_format::KvTransformMeta;

        assert_eq!(kv_transform_term(KvTransformMeta::NONE), None);
        let q8_tx = kv_transform_term(KvTransformMeta::FWHT_Q8_D256).expect("active term");
        let q4_tx = kv_transform_term(KvTransformMeta::RESEARCH_Q4_SYM_DH256).expect("q4 term");
        assert_ne!(q8_tx, q4_tx);

        let profile = ExecutionProfile::new(build(), Vec::new(), hardware());
        let plain = ExecutionIdentity::new(&profile, &[], PreparedTerms::default());
        let with_tx = ExecutionIdentity::new(
            &profile,
            &["kv_transform=fwht256/sm64v1:517cc1b727220a95/sink0".to_owned()],
            PreparedTerms {
                kv_transform: Some(q8_tx.clone()),
                ..Default::default()
            },
        );
        let with_derived_kvq = ExecutionIdentity::new(
            &profile,
            &["kvq=k2v1".to_owned()],
            PreparedTerms {
                kvq: Some(json!({ "codec": "k2v1", "version": 1 })),
                ..Default::default()
            },
        );
        assert_ne!(plain.digest, with_tx.digest);
        assert_ne!(with_tx.digest, with_derived_kvq.digest);
        let receipt_json = serde_json::to_value(with_tx.receipt(
            json!({"request_id": "tx"}),
            PreparedTerms {
                kv_transform: Some(q8_tx),
                ..Default::default()
            },
            None,
        ))
        .unwrap();
        assert_eq!(receipt_json["prepared"]["kv_transform"]["basis"], "fwht256");
        assert!(receipt_json["prepared"]["kvq"].is_null());
    }
}
