//! The hardware capability contract: one record per engine start, its static part and its
//! volatile part kept apart.
//!
//! The static part (CPU, topology, devices) is the authoritative capability contract and is the
//! only part that enters `ExecutionProfile.digest`. The volatile part (memory, commitments,
//! storage) is read fresh from the owners that report it and never enters a digest. An unknown
//! figure is `None` with the reason, never zero.
//!
//! Driver, runtime and compiled-kernel compatibility stay `BuildIdentity`'s fields, which the
//! profile already hashes.

use super::execution_identity::{BuildIdentity, DeviceRef, ExecutionProfile};
use super::mem::{HostFacts, HostLedger};
use super::plan_decision::{
    PlanAlternative, PlanDecision, PlanFixity, PlanNumerics, PlanScope, PlanSource,
};
use crate::capability::tuning;
use serde::Serialize;
use std::sync::{Mutex, OnceLock, PoisonError};
use std::time::{SystemTime, UNIX_EPOCH};

const RECORD_SCHEMA: u32 = 1;
const HOST: &str = "HostFacts::read";
const LEDGER: &str = "HostLedger::others_promised_bytes";
const LABEL: &str = "the hardware capability record";
const ROOT_LABEL: &str = "capability";

/// One volatile figure with its owner and sampling instant. `value` is `None` when no owner
/// reported it, and `unknown_because` says why.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub(crate) struct Observation<T> {
    pub(crate) value: Option<T>,
    pub(crate) source: &'static str,
    pub(crate) sampled_at_unix_s: Option<u64>,
    pub(crate) unknown_because: Option<String>,
}

impl<T> Observation<T> {
    fn known(value: T, source: &'static str, at: u64) -> Self {
        Self {
            value: Some(value),
            source,
            sampled_at_unix_s: Some(at),
            unknown_because: None,
        }
    }

    fn unknown(source: &'static str, reason: &str) -> Self {
        Self {
            value: None,
            source,
            sampled_at_unix_s: None,
            unknown_because: Some(reason.to_owned()),
        }
    }
}

/// How the host's memory is physically arranged. `Unknown` is what an engine start reports:
/// no owner states the topology before a device is probed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum MemoryTopologyClass {
    #[default]
    Unknown,
    CpuOnly,
    Discrete,
    Unified,
}

/// The part of the contract that does not change while the process runs.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub(crate) struct StaticCapability {
    pub(crate) cpu_arch: &'static str,
    pub(crate) cpu_isa: Option<String>,
    pub(crate) cpu_threads: Option<u32>,
    pub(crate) memory_topology: MemoryTopologyClass,
    pub(crate) devices: Vec<DeviceRef>,
}

impl StaticCapability {
    /// What this process knows about its host without probing a device.
    pub(crate) fn of_this_process() -> Self {
        let (threads, isa) = tuning::HardwareFacts::host_side();
        Self {
            cpu_arch: std::env::consts::ARCH,
            cpu_isa: Some(isa),
            cpu_threads: Some(threads),
            memory_topology: MemoryTopologyClass::Unknown,
            devices: Vec::new(),
        }
    }

    /// The static part of a load's probed hardware facts. A PCIe link sysfs does not report
    /// arrives as `(0, 0)`; here that is unknown.
    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "HX-7's adapters report a loaded executor's facts through this constructor"
        )
    )]
    pub(crate) fn from_hardware_facts(facts: &tuning::HardwareFacts) -> Self {
        let (memory_topology, devices) = match &facts.topology {
            tuning::MemoryTopology::CpuOnly { .. } => (MemoryTopologyClass::CpuOnly, Vec::new()),
            tuning::MemoryTopology::Discrete { devices, .. } => (
                MemoryTopologyClass::Discrete,
                devices.iter().map(device_ref_of).collect(),
            ),
            tuning::MemoryTopology::Unified { .. } => (MemoryTopologyClass::Unified, Vec::new()),
        };
        Self {
            cpu_arch: std::env::consts::ARCH,
            cpu_isa: Some(facts.cpu_isa.clone()),
            cpu_threads: Some(facts.cpu_threads),
            memory_topology,
            devices,
        }
    }
}

#[cfg_attr(
    not(test),
    allow(
        dead_code,
        reason = "the constructor HX-7's adapters call is the one that reaches this"
    )
)]
fn device_ref_of(device: &tuning::DeviceFacts) -> DeviceRef {
    DeviceRef {
        name: None,
        uuid: None,
        compute_capability: Some(format!(
            "{}.{}",
            device.compute_capability.0, device.compute_capability.1
        )),
        sm_count: Some(device.sm_count),
        vram_total_bytes: Some(device.vram_total_bytes),
        driver: None,
        cuda_runtime: None,
        unified_addressing: None,
        managed_memory: None,
        pcie_link: (device.pcie_link != (0, 0)).then_some(device.pcie_link),
    }
}

/// One storage root with the free bytes of its filesystem. HX-4 names the roots.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub(crate) struct StorageObservation {
    pub(crate) root: String,
    pub(crate) free_bytes: Observation<u64>,
}

/// The volatile part: every figure read at engine start, each with its owner and instant.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub(crate) struct Observations {
    pub(crate) host_memory_total: Observation<u64>,
    pub(crate) host_memory_available: Observation<u64>,
    pub(crate) host_memory_reserved: Observation<u64>,
    pub(crate) host_memory_reclaimable: Observation<u64>,
    pub(crate) host_commitments: Observation<u64>,
    pub(crate) host_pressure: Observation<u64>,
    pub(crate) device_memory_available: Observation<u64>,
    pub(crate) residency: Observation<u64>,
    pub(crate) storage: Vec<StorageObservation>,
}

impl Observations {
    /// What the owners reachable at engine start report now.
    pub(crate) fn read() -> Self {
        let at = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|since| since.as_secs())
            .unwrap_or(0);
        let host = HostFacts::read(LABEL, ROOT_LABEL);
        let figure = |get: fn(&HostFacts) -> u64| match &host {
            Ok(facts) => Observation::known(get(facts), HOST, at),
            Err(refusal) => Observation::unknown(HOST, &format!("{refusal:?}")),
        };
        Self {
            host_memory_total: figure(HostFacts::total),
            host_memory_available: figure(HostFacts::budget),
            host_memory_reserved: figure(HostFacts::kept_back),
            host_memory_reclaimable: Observation::unknown(
                HOST,
                "no owner reports the reclaimable bytes alone at engine start",
            ),
            host_commitments: Observation::known(HostLedger::others_promised_bytes(), LEDGER, at),
            host_pressure: Observation::unknown(HOST, "no owner reports memory pressure at start"),
            device_memory_available: Observation::unknown(
                "the device facts",
                "a serving process probes no device",
            ),
            residency: Observation::unknown(
                "ResidencyManager",
                "no residency manager exists before a server is configured",
            ),
            storage: Vec::new(),
        }
    }
}

/// The record: static contract, volatile observations and the refusals named so far.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub(crate) struct CapabilityRecord {
    pub(crate) schema: u32,
    pub(crate) statics: StaticCapability,
    pub(crate) observations: Observations,
    pub(crate) refusals: Vec<PlanDecision>,
}

impl CapabilityRecord {
    pub(crate) fn new(
        statics: StaticCapability,
        observations: Observations,
        refusals: Vec<PlanDecision>,
    ) -> Self {
        Self {
            schema: RECORD_SCHEMA,
            statics,
            observations,
            refusals,
        }
    }

    /// This process's record: the host's static facts, the observations read now, and the
    /// refusals named so far.
    pub(crate) fn observe() -> Self {
        Self::new(
            StaticCapability::of_this_process(),
            Observations::read(),
            recorded_refusals(),
        )
    }

    /// The execution profile this record implies: the static part and the refusals, never an
    /// observation.
    pub(crate) fn profile(&self, build: BuildIdentity) -> ExecutionProfile {
        ExecutionProfile::new(build, None, self.refusals.clone(), self.statics.clone())
    }

    /// The whole record on one line, for a start log.
    pub(crate) fn line(&self) -> String {
        serde_json::to_string(self).expect("the record is plain data")
    }
}

static RECORD: OnceLock<CapabilityRecord> = OnceLock::new();

/// This process's record, read on the first question.
pub(crate) fn record() -> &'static CapabilityRecord {
    RECORD.get_or_init(CapabilityRecord::observe)
}

static REFUSALS: Mutex<Vec<PlanDecision>> = Mutex::new(Vec::new());

/// One planned decision for a capability gate that refused. It is informational: it changes the
/// execution fingerprint and never a numerical term.
fn refusal(gate: &str, reason: &str) -> PlanDecision {
    PlanDecision {
        name: gate.to_owned(),
        chosen: "refused".to_owned(),
        alternatives: vec![PlanAlternative {
            option: "run".to_owned(),
            verdict: "refused".to_owned(),
            reason: reason.to_owned(),
        }],
        fixed_at: PlanFixity::Load,
        scope: PlanScope::Device,
        source: PlanSource::Verdict,
        env: None,
        numerics: PlanNumerics::Informational,
        vram_bytes: None,
        tuning_ms: None,
    }
}

/// Appends a refusal unless the same gate already refused for the same reason.
fn push_refusal(refusals: &Mutex<Vec<PlanDecision>>, gate: &str, reason: &str) {
    let mut refusals = refusals.lock().unwrap_or_else(PoisonError::into_inner);
    if refusals
        .iter()
        .any(|row| row.name == gate && row.alternatives[0].reason == reason)
    {
        return;
    }
    refusals.push(refusal(gate, reason));
}

/// Names a capability gate's refusal. Called by the gate that refuses, before it returns.
/// shortcut: a refusal named after the first identity question is in the record's live list
/// and not in a digest already built, upgrade when HX-6 makes an identity rebuildable.
pub(crate) fn record_refusal(gate: &str, reason: &str) {
    push_refusal(&REFUSALS, gate, reason);
}

/// Every refusal this process has named.
pub(crate) fn recorded_refusals() -> Vec<PlanDecision> {
    REFUSALS
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .clone()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::family::execution_identity::{ExecutionIdentity, PreparedTerms};

    fn statics() -> StaticCapability {
        StaticCapability::of_this_process()
    }

    #[test]
    fn an_unknown_figure_is_null_and_never_zero() {
        let unknown = Observation::<u64>::unknown(HOST, "no owner reports it");
        assert_eq!(unknown.value, None);
        let json = serde_json::to_value(&unknown).expect("json");
        assert!(json["value"].is_null());
        assert!(json["sampled_at_unix_s"].is_null());
        assert_eq!(json["unknown_because"], "no owner reports it");

        let known = Observation::known(7_u64, HOST, 1_700_000_000);
        let json = serde_json::to_value(&known).expect("json");
        assert_eq!(json["value"], 7);
        assert_eq!(json["sampled_at_unix_s"], 1_700_000_000);
        assert!(json["unknown_because"].is_null());
    }

    fn observations(total: u64, available: u64) -> Observations {
        let mut observations = Observations::read();
        observations.host_memory_total = Observation::known(total, HOST, 1);
        observations.host_memory_available = Observation::known(available, HOST, 1);
        observations
    }

    #[test]
    fn volatile_observations_leave_the_fingerprints_unchanged() {
        let build = BuildIdentity::of_this_build();
        let quiet = CapabilityRecord::new(statics(), observations(1 << 40, 30 << 30), Vec::new());
        let busy = CapabilityRecord::new(statics(), observations(1 << 40, 2 << 30), Vec::new());
        let one =
            ExecutionIdentity::new(&quiet.profile(build.clone()), &[], PreparedTerms::default());
        let two =
            ExecutionIdentity::new(&busy.profile(build.clone()), &[], PreparedTerms::default());
        assert_eq!(one.profile_digest, two.profile_digest);
        assert_eq!(one.digest, two.digest);
        assert_ne!(quiet.observations, busy.observations);

        let mut other = quiet.clone();
        other.statics.cpu_threads = Some(1);
        let three = ExecutionIdentity::new(&other.profile(build), &[], PreparedTerms::default());
        assert_ne!(one.profile_digest, three.profile_digest);
        assert_ne!(one.digest, three.digest);
    }

    #[test]
    fn a_refusal_names_its_gate_once_and_never_a_numerical_term() {
        let refusals = Mutex::new(Vec::new());
        let reason = "compute capability 7.2 is below Ampere (8.0)";
        push_refusal(&refusals, "prefill.gemm_q_dense", reason);
        push_refusal(&refusals, "prefill.gemm_q_dense", reason);
        push_refusal(&refusals, "prefill.dense_chunk_gemm", "requires Ampere");
        let rows = refusals.lock().unwrap();
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].name, "prefill.gemm_q_dense");
        assert_eq!(rows[0].chosen, "refused");
        assert_eq!(rows[0].numerics, PlanNumerics::Informational);
        assert_eq!(rows[0].source, PlanSource::Verdict);
        assert_eq!(rows[0].alternatives[0].reason, reason);

        let build = BuildIdentity::of_this_build();
        let without = CapabilityRecord::new(statics(), observations(1, 1), Vec::new());
        let with = CapabilityRecord::new(statics(), observations(1, 1), rows.clone());
        assert_ne!(
            without.profile(build.clone()).digest,
            with.profile(build.clone()).digest
        );
        assert_eq!(
            ExecutionIdentity::new(
                &without.profile(build.clone()),
                &[],
                PreparedTerms::default()
            )
            .numerical_digest,
            ExecutionIdentity::new(&with.profile(build), &[], PreparedTerms::default())
                .numerical_digest
        );
    }

    #[test]
    fn probed_facts_become_the_static_part_and_an_absent_link_stays_unknown() {
        let facts = tuning::HardwareFacts {
            topology: tuning::MemoryTopology::Discrete {
                host_budget_bytes: 1 << 40,
                devices: vec![tuning::DeviceFacts {
                    vram_free_bytes: 20 << 30,
                    vram_total_bytes: 24 << 30,
                    sm_count: 82,
                    compute_capability: (8, 6),
                    pcie_link: (0, 0),
                }],
            },
            cpu_threads: 16,
            cpu_isa: "avx2".into(),
            drive: None,
        };
        let statics = StaticCapability::from_hardware_facts(&facts);
        assert_eq!(statics.memory_topology, MemoryTopologyClass::Discrete);
        assert_eq!(statics.cpu_threads, Some(16));
        assert_eq!(statics.devices.len(), 1);
        assert_eq!(
            statics.devices[0].compute_capability.as_deref(),
            Some("8.6")
        );
        assert_eq!(statics.devices[0].pcie_link, None);
        assert_eq!(statics.devices[0].uuid, None);
    }

    #[test]
    fn this_process_has_a_record_and_it_names_what_it_does_not_know() {
        let record = CapabilityRecord::observe();
        assert_eq!(record.statics.cpu_arch, std::env::consts::ARCH);
        #[cfg(target_os = "linux")]
        assert!(record.observations.host_memory_total.value.is_some());
        assert_eq!(record.observations.device_memory_available.value, None);
        assert!(
            record
                .observations
                .device_memory_available
                .unknown_because
                .is_some()
        );
        assert!(record.observations.storage.is_empty());
        assert!(!record.line().contains('\n'));
    }
}
