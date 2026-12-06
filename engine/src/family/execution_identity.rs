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

pub(crate) fn digest_of(tag: &str, value: &impl Serialize) -> String {
    let mut hasher = sha2::Sha256::new();
    hasher.update(tag.as_bytes());
    hasher.update(b"\n");
    hasher.update(serde_json::to_vec(value).expect("identity fields are plain data"));
    format!("{:x}", hasher.finalize())
}

/// Canonical R2b prepared term for a non-identity [`crate::family::kv_format::KvTransformMeta`].
/// Returns `None` when [`KvTransformMeta::is_none`] so stock loads emit no extra term.
#[allow(
    dead_code,
    reason = "used by CUDA and Inkling execution receipts when KV transform is active"
)]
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

    #[test]
    fn canonical_kv_transform_term_stays_distinct_from_derived_kvq() {
        use crate::family::kv_format::KvTransformMeta;

        assert_eq!(kv_transform_term(KvTransformMeta::NONE), None);
        let q8_tx = kv_transform_term(KvTransformMeta::QWEN36_Q8_DH256).expect("active term");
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
