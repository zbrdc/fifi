//! The hardware capability contract: one record per engine start, its static part and its
//! volatile part kept apart.
//!
//! The static part (CPU architecture, topology, devices, named operations) is the authoritative
//! capability contract and is the only part that enters `ExecutionProfile.digest`. The volatile
//! part (threads, memory, commitments, storage) is read fresh at engine start from the owners
//! that report it and never enters a digest. An unknown figure is `None` with the reason, never
//! zero.
//!
//! Provenance is each figure's `source` with its sampling instant. Uncertainty is
//! `unknown_because` for a figure no owner reports and the capability state for an operation; a
//! measured tolerance arrives with the measurements that calibrate the operation.
//!
//! A named operation carries one of the five capability states. The list starts with the
//! operations whose gates exist on main; a device's arithmetic, quantization and execution names
//! follow its facts (the device adapter), and the transfer characteristics of a link or a mount are
//! measured by the calibration pass, the only writer of `Calibrated`.
//!
//! Driver, runtime and compiled-kernel compatibility stay `BuildIdentity`'s fields, which the
//! profile already hashes.

use super::execution_identity::{BuildIdentity, DeviceRef, ExecutionProfile};
use super::mem::{HostFacts, HostLedger};
use super::plan_decision::{
    PlanAlternative, PlanDecision, PlanFixity, PlanNumerics, PlanScope, PlanSource,
};
use crate::EngError;
use serde::Serialize;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock, PoisonError};
use std::time::{SystemTime, UNIX_EPOCH};

// The probed facts live in the module the CUDA start compiles; a build without it keeps the
// record and leaves the constructor out.
#[cfg(any(test, all(feature = "native-cuda", target_os = "linux")))]
use crate::capability::tuning;

const RECORD_SCHEMA: u32 = 1;
const HOST: &str = "HostFacts::read";
const LEDGER: &str = "HostLedger::others_promised";
const STAT: &str = "stat(2) st_dev";
const STATVFS: &str = "kv_disk::free_bytes";
const THREADS: &str = "std::thread::available_parallelism";
const LABEL: &str = "the hardware capability record";
const ROOT_LABEL: &str = "hardware capability record";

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

/// What is known about one named operation on this build and host. This record owns the
/// vocabulary; only the calibration pass writes [`CapabilityState::Calibrated`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum CapabilityState {
    /// No owner says whether it exists here.
    Unknown,
    /// It exists in principle and cannot be had right now: no device, a switch off. Reserved:
    /// nothing at this tip states it. The device adapters write it once a probed device can
    /// establish it.
    #[allow(
        dead_code,
        reason = "reserved for a probed device and for the device adapters; nothing constructs it yet"
    )]
    Unavailable,
    /// It exists and nobody has measured what it costs.
    Unmeasured,
    /// This build or this hardware does not have it.
    Unsupported,
    /// Measured. Only the calibration pass writes this state.
    #[allow(dead_code, reason = "only the calibration pass writes it")]
    Calibrated,
}

/// One named operation and what is known about it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub(crate) struct Capability {
    pub(crate) name: &'static str,
    pub(crate) state: CapabilityState,
    pub(crate) because: Option<String>,
}

impl Capability {
    fn new(name: &'static str, state: CapabilityState, because: &str) -> Self {
        Self {
            name,
            state,
            because: (!because.is_empty()).then(|| because.to_owned()),
        }
    }
}

/// How the host's memory is physically arranged. `Unknown` is what an engine start reports:
/// no owner states the topology before a device is probed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
#[allow(
    dead_code,
    reason = "a class no build constructs today is still part of the vocabulary"
)]
pub(crate) enum MemoryTopologyClass {
    #[default]
    Unknown,
    CpuOnly,
    Discrete,
    Unified,
}

impl MemoryTopologyClass {
    /// Resolves CUDA integrated vs. discrete memory topology through the authoritative capability
    /// contract. Fails closed to [`Self::Unified`] when the query is unavailable so unknown
    /// devices keep conservative non-discrete transfer priors.
    #[cfg_attr(
        not(any(test, all(feature = "native-cuda", target_os = "linux"))),
        allow(dead_code)
    )]
    pub(crate) const fn from_cuda_integrated(integrated: Option<bool>) -> Self {
        match integrated {
            Some(false) => Self::Discrete,
            Some(true) | None => Self::Unified,
        }
    }

    /// Resolves the serving CUDA context's topology through its cached `cudaDevAttrIntegrated`
    /// attribute without creating duplicate sysfs or driver queries.
    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    pub(crate) fn from_cuda_context(ctx: &crate::kernels::cuda::CudaContext) -> Self {
        Self::from_cuda_integrated(ctx.is_integrated().ok())
    }
}

/// The part of the contract that does not change while the process runs.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub(crate) struct StaticCapability {
    pub(crate) cpu_arch: &'static str,
    pub(crate) cpu_isa: Option<String>,
    pub(crate) memory_topology: MemoryTopologyClass,
    pub(crate) devices: Vec<DeviceRef>,
    /// The named operations of this build and host, each with its state.
    pub(crate) capabilities: Vec<Capability>,
}

impl StaticCapability {
    /// What this process knows about its host without probing a device.
    pub(crate) fn of_this_process() -> Self {
        Self {
            cpu_arch: std::env::consts::ARCH,
            cpu_isa: Some(crate::capability::cpu_isa()),
            memory_topology: MemoryTopologyClass::Unknown,
            devices: Vec::new(),
            capabilities: capabilities_of_this_build(),
        }
    }

    /// The static part of a load's probed hardware facts. A figure the driver's query refused
    /// arrives as zero; here that is unknown.
    #[cfg(any(test, all(feature = "native-cuda", target_os = "linux")))]
    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "the device adapters report a loaded executor's facts through this constructor"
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
            memory_topology,
            devices,
            capabilities: capabilities_of_this_build(),
        }
    }
}

/// The operations this build names at engine start, before any device is probed.
fn capabilities_of_this_build() -> Vec<Capability> {
    let cuda = cfg!(feature = "native-cuda");
    vec![
        Capability::new(
            "cuda:ampere_int8_gemm",
            if cuda {
                CapabilityState::Unknown
            } else {
                CapabilityState::Unsupported
            },
            if cuda {
                "no device is probed at engine start; a gate that refuses names the reason"
            } else {
                "this build does not compile the CUDA backend"
            },
        ),
        Capability::new(
            "interconnect:host_device_transfer",
            CapabilityState::Unknown,
            "no device is probed at engine start; the link comes with the device and the \
             calibration pass measures its transfer",
        ),
        Capability::new(
            "step:batched_window_max_rows_8",
            CapabilityState::Unmeasured,
            "the shared decode window chunks totals above 8 rows into <=8-row windows; \
             each backend's row identity at <=8 rows must be covered by conformance tests, \
             and wider batches require a qualified contract and explicit policy decision",
        ),
    ]
}

#[cfg(any(test, all(feature = "native-cuda", target_os = "linux")))]
#[cfg_attr(
    not(test),
    allow(
        dead_code,
        reason = "the constructor the device adapters call is the one that reaches this"
    )
)]
fn device_ref_of(device: &tuning::DeviceFacts) -> DeviceRef {
    let (major, minor) = device.compute_capability;
    let reported = (major, minor) != (0, 0);
    DeviceRef {
        name: None,
        uuid: None,
        compute_capability: reported.then(|| format!("{major}.{minor}")),
        sm_count: (device.sm_count != 0).then_some(device.sm_count),
        vram_total_bytes: (device.vram_total_bytes != 0).then_some(device.vram_total_bytes),
        driver: None,
        cuda_runtime: None,
        unified_addressing: None,
        managed_memory: None,
        integrated: None,
        pcie_link: (device.pcie_link != (0, 0)).then_some(device.pcie_link),
    }
}

/// One storage root: which filesystem holds it, the free bytes of that filesystem, and what is
/// known about its I/O. The filesystem id is the identity the storage budgets group directories by.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub(crate) struct StorageMount {
    pub(crate) root: String,
    pub(crate) filesystem_id: Observation<u64>,
    pub(crate) free_bytes: Observation<u64>,
    pub(crate) io: Capability,
}

impl StorageMount {
    /// The facts of the filesystem that holds `root`, probed through its nearest existing
    /// ancestor, so a root that does not exist yet is judged on the filesystem that will hold it.
    pub(crate) fn of(root: &Path, at: u64) -> Self {
        let probe = nearest_existing(root);
        let filesystem_id = match filesystem_id_of(probe) {
            Some(id) => Observation::known(id, STAT, at),
            None => Observation::unknown(STAT, "no filesystem id is readable for the path"),
        };
        let free_bytes = match super::kv_disk::free_bytes(probe) {
            Some(bytes) => Observation::known(bytes, STATVFS, at),
            None => Observation::unknown(STATVFS, "statvfs does not answer for the path"),
        };
        Self {
            root: root.display().to_string(),
            filesystem_id,
            free_bytes,
            io: Capability::new(
                "io:random_read",
                CapabilityState::Unmeasured,
                "no transfer is measured at engine start; the calibration pass measures it",
            ),
        }
    }
}

/// The roots an engine start knows without configuration; the storage discovery adds the configured
/// artifact, cache and scratch roots through the same constructor.
fn storage_roots() -> Vec<PathBuf> {
    let mut roots = Vec::new();
    if let Ok(directory) = std::env::current_dir() {
        roots.push(directory);
    }
    roots.push(std::env::temp_dir());
    roots
}

fn nearest_existing(path: &Path) -> &Path {
    let mut probe = path;
    while !probe.exists() {
        match probe.parent() {
            Some(parent) => probe = parent,
            None => break,
        }
    }
    probe
}

#[cfg(unix)]
fn filesystem_id_of(path: &Path) -> Option<u64> {
    use std::os::unix::fs::MetadataExt as _;
    std::fs::metadata(path).ok().map(|meta| meta.dev())
}

#[cfg(not(unix))]
fn filesystem_id_of(_path: &Path) -> Option<u64> {
    None
}

/// The volatile part: every figure read at engine start, each with its owner and instant.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub(crate) struct Observations {
    /// The threads this process may use now; a CPU quota is a figure of the moment, so it stays
    /// out of the static part.
    pub(crate) cpu_threads: Observation<u32>,
    pub(crate) host_memory_total: Observation<u64>,
    /// The available host memory. On Linux this is [`HostFacts::budget`]: `MemAvailable` clamped
    /// by every enclosing cgroup's remaining bytes when the cgroup tree is verified, and bare
    /// `MemAvailable` when it is not, in both cases before a plan's own reserve (which
    /// `host_memory_reserved` reports). Off Linux no owner measures available memory;
    /// [`HostFacts::from_unified`] fills that figure with the physical total, so there the
    /// observation is unknown.
    pub(crate) host_memory_available: Observation<u64>,
    /// The bytes of the host budget a plan keeps back: the OS floor, or the cgroup's clamp.
    pub(crate) host_memory_reserved: Observation<u64>,
    pub(crate) host_memory_reclaimable: Observation<u64>,
    pub(crate) host_commitments: Observation<u64>,
    pub(crate) host_pressure: Observation<u64>,
    pub(crate) device_memory_available: Observation<u64>,
    pub(crate) residency: Observation<u64>,
    pub(crate) storage: Vec<StorageMount>,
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
        // Only the Linux host facts read the ledger, so only there can its figure be reported.
        let ledger_on = cfg!(target_os = "linux") && HostLedger::enabled();
        Self {
            cpu_threads: match std::thread::available_parallelism() {
                Ok(threads) => Observation::known(threads.get() as u32, THREADS, at),
                Err(refusal) => Observation::unknown(THREADS, &refusal.to_string()),
            },
            host_memory_total: figure(HostFacts::total),
            host_memory_available: if cfg!(target_os = "linux") {
                figure(HostFacts::budget)
            } else {
                Observation::unknown(
                    HOST,
                    "no owner reports available host memory off Linux; the budget is the physical total",
                )
            },
            host_memory_reserved: figure(HostFacts::kept_back),
            host_memory_reclaimable: Observation::unknown(
                HOST,
                "no owner reports the reclaimable bytes alone at engine start",
            ),
            host_commitments: commitments(&host, ledger_on, at),
            host_pressure: Observation::unknown(HOST, "no owner reports memory pressure at start"),
            device_memory_available: Observation::unknown(
                "the device facts",
                "a serving process probes no device",
            ),
            residency: Observation::unknown(
                "ResidencyManager",
                "no residency manager exists before a server is configured",
            ),
            storage: storage_roots()
                .iter()
                .map(|root| StorageMount::of(root, at))
                .collect(),
        }
    }
}

/// The bytes the other live fifisrv processes promised. No ledger figure is read for this
/// process when the switch is off or the platform's host facts do not read the ledger, and that
/// is not a known zero.
fn commitments(host: &Result<HostFacts, EngError>, ledger_on: bool, at: u64) -> Observation<u64> {
    match (ledger_on, host) {
        (true, Ok(facts)) => Observation::known(facts.others_promised(), LEDGER, at),
        (true, Err(refusal)) => Observation::unknown(HOST, &format!("{refusal:?}")),
        (false, _) => Observation::unknown(
            LEDGER,
            "no ledger figure is read for this process: the switch is off, or this platform's \
             host facts do not read the ledger",
        ),
    }
}

/// The record: the static contract and the volatile observations read with it.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub(crate) struct CapabilityRecord {
    pub(crate) schema: u32,
    pub(crate) statics: StaticCapability,
    pub(crate) observations: Observations,
}

impl CapabilityRecord {
    pub(crate) fn new(statics: StaticCapability, observations: Observations) -> Self {
        Self {
            schema: RECORD_SCHEMA,
            statics,
            observations,
        }
    }

    /// This process's record: the host's static facts and the observations read now.
    pub(crate) fn observe() -> Self {
        Self::new(StaticCapability::of_this_process(), Observations::read())
    }

    /// The whole record on one line, for a start log.
    pub(crate) fn line(&self) -> String {
        serde_json::to_string(self).expect("the record is plain data")
    }
}

static RECORD: OnceLock<CapabilityRecord> = OnceLock::new();

/// This process's record: read once at engine start, on every host. It is computed silently;
/// `print_record` writes the line an operator asked for.
pub(crate) fn record() -> &'static CapabilityRecord {
    RECORD.get_or_init(CapabilityRecord::observe)
}

/// Whether the record was explicitly asked for. One implementation for every entry point, so
/// `fifisrv serve` and `fifisrv doctor` agree on what turns it on.
pub(crate) fn record_requested(value: Option<&str>) -> bool {
    value.is_some_and(|raw| {
        let value = raw.trim();
        value.eq_ignore_ascii_case("1")
            || value.eq_ignore_ascii_case("true")
            || value.eq_ignore_ascii_case("on")
    })
}

/// Print the record when `FIFI_CAPABILITY_RECORD` asks for it. Ordinary output stays quiet.
pub(crate) fn print_record_if_requested() {
    if record_requested(std::env::var("FIFI_CAPABILITY_RECORD").ok().as_deref()) {
        print_record();
    }
}

/// Writes this process's capability record as one line on standard error. The server calls it
/// only when `FIFI_CAPABILITY_RECORD` asks for it: the record is a diagnostic, and ordinary
/// startup output stays the banner.
pub(crate) fn print_record() {
    eprintln!("hardware capability: {}", record().line());
}

/// This process's execution profile as of now: the static part of the record and every refusal
/// named so far, never an observation. The identity takes it when it is first asked for.
/// shortcut: an identity already built keeps its digest, so a refusal named after that question
/// is in the live list and in no emitted digest, upgrade when the calibration pass makes an
/// identity rebuildable.
pub(crate) fn profile_of_this_process(build: BuildIdentity) -> ExecutionProfile {
    profile_of_record(build, record(), &recorded_refusals())
}

/// The one assembly of a profile from a capability record and the refusals named so far.
/// Production calls it with this process's record; the volatility test calls it with records
/// whose observations differ and compares the assembled profiles.
fn profile_of_record(
    build: BuildIdentity,
    record: &CapabilityRecord,
    refusals: &[PlanDecision],
) -> ExecutionProfile {
    ExecutionProfile::new(build, refusals.to_vec(), record.statics.clone())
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

/// The reason a refusal row carries; a row this module writes has exactly one alternative.
fn refusal_reason(row: &PlanDecision) -> &str {
    row.alternatives
        .first()
        .map_or("", |alternative| alternative.reason.as_str())
}

/// Appends a refusal unless the same gate already refused for the same reason.
fn push_refusal(refusals: &Mutex<Vec<PlanDecision>>, gate: &str, reason: &str) {
    let mut refusals = refusals.lock().unwrap_or_else(PoisonError::into_inner);
    if refusals
        .iter()
        .any(|row| row.name == gate && refusal_reason(row) == reason)
    {
        return;
    }
    refusals.push(refusal(gate, reason));
}

/// Names a capability gate's refusal. Called by the gate that refuses, before it returns, so the
/// next profile of this process carries it.
#[cfg_attr(
    not(any(test, all(feature = "native-cuda", target_os = "linux"))),
    allow(
        dead_code,
        reason = "the gates that refuse are compiled with the CUDA backend"
    )
)]
pub(crate) fn record_refusal(gate: &str, reason: &str) {
    push_refusal(&REFUSALS, gate, reason);
}

/// Every refusal this process has named, ordered by gate and reason so two starts that hit the
/// gates in a different order carry the same profile digest.
pub(crate) fn recorded_refusals() -> Vec<PlanDecision> {
    let mut rows = REFUSALS
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .clone();
    rows.sort_by(|a, b| {
        (a.name.as_str(), refusal_reason(a)).cmp(&(b.name.as_str(), refusal_reason(b)))
    });
    rows
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::family::execution_identity::{ExecutionIdentity, PreparedTerms};

    fn statics() -> StaticCapability {
        StaticCapability::of_this_process()
    }

    /// One change to a copy of the baseline observations.
    type ObservationChange = fn(&mut Observations);

    /// One storage mount of a record's observations.
    fn mount_of(
        root: &str,
        id: Observation<u64>,
        free: Observation<u64>,
        io: Capability,
    ) -> StorageMount {
        StorageMount {
            root: root.to_owned(),
            filesystem_id: id,
            free_bytes: free,
            io,
        }
    }

    /// The baseline's filesystem id, free bytes and I/O record.
    fn baseline_id() -> Observation<u64> {
        Observation::known(11, STAT, 1)
    }

    fn baseline_free() -> Observation<u64> {
        Observation::known(1 << 40, STAT, 1)
    }

    fn baseline_io() -> Capability {
        Capability::new("storage.io", CapabilityState::Unknown, "")
    }

    /// A deterministic generator for sampled observations: a 64-bit linear generator whose
    /// `next` returns the high 31 bits of its state reduced modulo `bound`.
    struct Draw(u64);

    impl Draw {
        fn next(&mut self, bound: u64) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (self.0 >> 33) % bound
        }

        /// One figure, with an owner from `SAMPLED_OWNERS`: unknown when `next(3) == 0`, with a
        /// reason from `SAMPLED_REASONS` and no instant; otherwise a known value below 2^31 (the
        /// bound passed is 2^40 and `next` takes the top 31 bits of its state) and an instant
        /// below 1,000.
        fn figure(&mut self) -> Observation<u64> {
            let owner = SAMPLED_OWNERS[self.next(SAMPLED_OWNERS.len() as u64) as usize];
            if self.next(3) == 0 {
                let reason = SAMPLED_REASONS[self.next(SAMPLED_REASONS.len() as u64) as usize];
                Observation::unknown(owner, reason)
            } else {
                Observation::known(self.next(1 << 40), owner, self.next(1_000))
            }
        }
    }

    const SAMPLED_OWNERS: [&str; 3] = [HOST, THREADS, "another owner"];
    const SAMPLED_REASONS: [&str; 2] = ["no owner", "another reason"];

    /// One sampled set of observations. Every scalar figure is drawn with an owner from
    /// `SAMPLED_OWNERS`: unknown when `next(3) == 0`, with one of `SAMPLED_REASONS` and no
    /// instant; otherwise a known value below 2^31 (the bound passed is 2^40 and `next` takes
    /// the top 31 bits of its state) and an instant below 1,000. The CPU thread count is drawn
    /// the same way with the `THREADS` owner alone and a known value below 64. The storage holds
    /// zero, one or two mounts whose two figures are drawn and whose I/O record is the fixed
    /// baseline one.
    fn sampled_observations(seed: u64) -> Observations {
        let mut draw = Draw(seed);
        let cpu_threads = if draw.next(3) == 0 {
            let reason = SAMPLED_REASONS[draw.next(SAMPLED_REASONS.len() as u64) as usize];
            Observation::unknown(THREADS, reason)
        } else {
            Observation::known(draw.next(64) as u32, THREADS, draw.next(1_000))
        };
        let mounts = draw.next(3);
        let storage = (0..mounts)
            .map(|index| {
                mount_of(
                    &format!("/sampled-{seed}-{index}"),
                    draw.figure(),
                    draw.figure(),
                    Capability::new("storage.io", CapabilityState::Unknown, ""),
                )
            })
            .collect();
        Observations {
            cpu_threads,
            host_memory_total: draw.figure(),
            host_memory_available: draw.figure(),
            host_memory_reserved: draw.figure(),
            host_memory_reclaimable: draw.figure(),
            host_commitments: draw.figure(),
            host_pressure: draw.figure(),
            device_memory_available: draw.figure(),
            residency: draw.figure(),
            storage,
        }
    }

    /// The sorted keys of a serialized object.
    fn object_keys(value: &serde_json::Value) -> Vec<&str> {
        let mut keys: Vec<&str> = value
            .as_object()
            .expect("an object")
            .keys()
            .map(String::as_str)
            .collect();
        keys.sort_unstable();
        keys
    }

    /// Every observation-shaped key in a serialized value, at any depth.
    fn observation_keys(value: &serde_json::Value, found: &mut Vec<String>) {
        match value {
            serde_json::Value::Object(map) => {
                for (key, child) in map {
                    if matches!(key.as_str(), "sampled_at_unix_s" | "unknown_because") {
                        found.push(key.clone());
                    }
                    observation_keys(child, found);
                }
            }
            serde_json::Value::Array(items) => {
                for item in items {
                    observation_keys(item, found);
                }
            }
            _ => {}
        }
    }

    /// The keys a device descriptor carries, in the order `object_keys` returns them.
    const DEVICE_REF_KEYS: [&str; 11] = [
        "compute_capability",
        "cuda_runtime",
        "driver",
        "integrated",
        "managed_memory",
        "name",
        "pcie_link",
        "sm_count",
        "unified_addressing",
        "uuid",
        "vram_total_bytes",
    ];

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

    fn observations(
        threads: u32,
        total: u64,
        available: u64,
        pressure: u64,
        promised: u64,
    ) -> Observations {
        let mut observations = Observations::read();
        observations.cpu_threads = Observation::known(threads, THREADS, 1);
        observations.host_memory_total = Observation::known(total, HOST, 1);
        observations.host_memory_available = Observation::known(available, HOST, 1);
        observations.host_pressure = Observation::known(pressure, HOST, 1);
        observations.host_commitments = Observation::known(promised, LEDGER, 1);
        observations
    }

    #[test]
    fn volatile_observations_leave_the_fingerprints_unchanged() {
        // What this test asserts, and nothing wider: each listed variant and the combined
        // fixture are compared with the baseline, and each sampled pair is compared within
        // itself; in those comparisons the assembled profiles are equal and the identities
        // carry the same digests.
        //
        // - the baseline profile's fields equal its inputs, and its serialized form has exactly
        //   the five keys of `ExecutionProfile`;
        // - each listed variant changes one observation of the baseline as its name says, and
        //   the assembled profile and both digests stay equal;
        // - an explicit set in which every observation differs from the baseline's;
        // - 64 pairs of observation sets drawn by a fixed generator, each pair compared within
        //   itself.
        //
        // Why the profile cannot depend on an observation in cases this test does not build:
        // `profile_of_record` hands the profile constructor only the build, the refusals and a
        // clone of the record's static part, and the constructor's digest is a function of those
        // three values alone (`the_profile_format_is_version_two` recomputes it independently).
        // That is a statement about the source; these assertions check that the assembly gives
        // the same outputs for the cases constructed here, and do not rule out a read whose
        // result does not reach those outputs.
        let build = BuildIdentity::of_this_build();
        // The baseline knows every figure, so each field can be varied on its own and no variant
        // is equal to it by accident.
        let mut baseline = observations(8, 1 << 40, 30 << 30, 0, 0);
        baseline.host_memory_reserved = Observation::known(1 << 30, HOST, 1);
        baseline.host_memory_reclaimable = Observation::known(2 << 30, HOST, 1);
        baseline.device_memory_available = Observation::known(20 << 30, "the device facts", 1);
        baseline.residency = Observation::known(5 << 30, "ResidencyManager", 1);
        baseline.storage = vec![mount_of(
            "/baseline",
            baseline_id(),
            baseline_free(),
            baseline_io(),
        )];
        let quiet = CapabilityRecord::new(statics(), baseline.clone());
        let one_profile = profile_of_record(build.clone(), &quiet, &[]);
        let one = ExecutionIdentity::new(&one_profile, &[], PreparedTerms::default());

        // Check 1: the baseline profile's fields are its inputs and its serialized form has no
        // key beyond the five fields of `ExecutionProfile` (build, decisions, digest, hardware,
        // schema). This shows that the baseline profile holds nothing sampled; it does not by
        // itself show that no observation can enter a profile. The static part is inspected
        // just below.
        assert_eq!(one_profile.schema, 2);
        assert_eq!(one_profile.build, build);
        assert!(one_profile.decisions.is_empty());
        assert_eq!(one_profile.hardware, quiet.statics);
        assert_eq!(
            object_keys(&serde_json::to_value(&one_profile).expect("json")),
            ["build", "decisions", "digest", "hardware", "schema"]
        );

        // What the checks below establish: the static part has the listed keys, and no
        // observation-shaped key appears at any depth, with and without a device descriptor. An
        // observation-derived value placed inside a key that already exists is not detected.
        let statics_json = serde_json::to_value(&quiet.statics).expect("json");
        assert_eq!(
            object_keys(&statics_json),
            [
                "capabilities",
                "cpu_arch",
                "cpu_isa",
                "devices",
                "memory_topology"
            ]
        );
        for capability in statics_json["capabilities"].as_array().expect("an array") {
            assert_eq!(object_keys(capability), ["because", "name", "state"]);
        }
        let mut observation_shaped = Vec::new();
        observation_keys(&statics_json, &mut observation_shaped);
        assert!(
            observation_shaped.is_empty(),
            "an observation is inside the static part: {observation_shaped:?}"
        );
        // The same guard on a static part that names a device.
        let mut with_device = statics();
        with_device.devices.push(DeviceRef {
            name: None,
            uuid: None,
            compute_capability: Some("8.6".into()),
            sm_count: Some(82),
            vram_total_bytes: Some(24 << 30),
            driver: None,
            cuda_runtime: None,
            unified_addressing: None,
            managed_memory: None,
            integrated: None,
            pcie_link: None,
        });
        let device_json = serde_json::to_value(&with_device).expect("json");
        assert_eq!(object_keys(&device_json["devices"][0]), DEVICE_REF_KEYS);
        let mut observation_shaped = Vec::new();
        observation_keys(&device_json, &mut observation_shaped);
        assert!(
            observation_shaped.is_empty(),
            "an observation is inside a device descriptor: {observation_shaped:?}"
        );

        // Check 2: production's assembly, varied through its own inputs. For each scalar figure
        // the two variants together change its value, its owner, its sampling instant and, in
        // the unknown variant, its reason. The storage variants change one mount component or
        // the mount count: the root, the filesystem id (a different value, and unknown), the
        // free bytes (a different value, and unknown), the I/O record, and the number of mounts.
        let changes: [(&str, ObservationChange); 25] = [
            ("cpu_threads", |o| {
                o.cpu_threads = Observation::known(2, "another owner", 2)
            }),
            ("cpu_threads unknown", |o| {
                o.cpu_threads = Observation::unknown("another owner", "another reason")
            }),
            ("host_memory_total", |o| {
                o.host_memory_total = Observation::known(1 << 41, "another owner", 2)
            }),
            ("host_memory_total unknown", |o| {
                o.host_memory_total = Observation::unknown("another owner", "another reason")
            }),
            ("host_memory_available", |o| {
                o.host_memory_available = Observation::known(2 << 30, "another owner", 2)
            }),
            ("host_memory_available unknown", |o| {
                o.host_memory_available = Observation::unknown("another owner", "another reason")
            }),
            ("host_memory_reserved", |o| {
                o.host_memory_reserved = Observation::known(2 << 30, "another owner", 2)
            }),
            ("host_memory_reserved unknown", |o| {
                o.host_memory_reserved = Observation::unknown("another owner", "another reason")
            }),
            ("host_memory_reclaimable", |o| {
                o.host_memory_reclaimable = Observation::known(3 << 30, "another owner", 2)
            }),
            ("host_memory_reclaimable unknown", |o| {
                o.host_memory_reclaimable = Observation::unknown("another owner", "another reason")
            }),
            ("host_commitments", |o| {
                o.host_commitments = Observation::known(4 << 30, "another owner", 2)
            }),
            ("host_commitments unknown", |o| {
                o.host_commitments = Observation::unknown("another owner", "another reason")
            }),
            ("host_pressure", |o| {
                o.host_pressure = Observation::known(6 << 30, "another owner", 2)
            }),
            ("host_pressure unknown", |o| {
                o.host_pressure = Observation::unknown("another owner", "another reason")
            }),
            ("device_memory_available", |o| {
                o.device_memory_available = Observation::known(21 << 30, "another owner", 2)
            }),
            ("device_memory_available unknown", |o| {
                o.device_memory_available = Observation::unknown("another owner", "another reason")
            }),
            ("residency", |o| {
                o.residency = Observation::known(6 << 30, "another owner", 2)
            }),
            ("residency unknown", |o| {
                o.residency = Observation::unknown("another owner", "another reason")
            }),
            ("storage root", |o| {
                o.storage = vec![mount_of(
                    "/variant",
                    baseline_id(),
                    baseline_free(),
                    baseline_io(),
                )]
            }),
            ("storage filesystem id", |o| {
                o.storage = vec![mount_of(
                    "/baseline",
                    Observation::known(22, "another owner", 2),
                    baseline_free(),
                    baseline_io(),
                )]
            }),
            ("storage filesystem id unknown", |o| {
                o.storage = vec![mount_of(
                    "/baseline",
                    Observation::unknown("another owner", "another reason"),
                    baseline_free(),
                    baseline_io(),
                )]
            }),
            ("storage free bytes", |o| {
                o.storage = vec![mount_of(
                    "/baseline",
                    baseline_id(),
                    Observation::known(2 << 40, "another owner", 2),
                    baseline_io(),
                )]
            }),
            ("storage free bytes unknown", |o| {
                o.storage = vec![mount_of(
                    "/baseline",
                    baseline_id(),
                    Observation::unknown("another owner", "another reason"),
                    baseline_io(),
                )]
            }),
            ("storage io", |o| {
                o.storage = vec![mount_of(
                    "/baseline",
                    baseline_id(),
                    baseline_free(),
                    Capability::new(
                        "storage.other_io",
                        CapabilityState::Unmeasured,
                        "another reason",
                    ),
                )]
            }),
            ("storage mount count", |o| {
                o.storage.push(o.storage[0].clone())
            }),
        ];
        for (name, change) in changes {
            let mut next = baseline.clone();
            change(&mut next);
            assert_ne!(next, baseline, "{name} did not change the observations");
            let record = CapabilityRecord::new(statics(), next);
            let two_profile = profile_of_record(build.clone(), &record, &[]);
            assert_eq!(one_profile, two_profile, "{name} changed the profile");
            let two = ExecutionIdentity::new(&two_profile, &[], PreparedTerms::default());
            assert_eq!(
                one.profile_digest, two.profile_digest,
                "{name} reached the profile digest"
            );
            assert_eq!(one.digest, two.digest, "{name} reached the identity digest");
        }

        // An explicit set in which every observation differs from the baseline's: one assertion
        // per scalar observation, and for the storage the mount count and the first mount's
        // root, filesystem id, free bytes and I/O record.
        let busy = Observations {
            cpu_threads: Observation::known(2, "another owner", 2),
            host_memory_total: Observation::known(1 << 41, "another owner", 2),
            host_memory_available: Observation::unknown("another owner", "another reason"),
            host_memory_reserved: Observation::known(2 << 30, "another owner", 2),
            host_memory_reclaimable: Observation::unknown("another owner", "another reason"),
            host_commitments: Observation::known(4 << 30, "another owner", 2),
            host_pressure: Observation::unknown("another owner", "another reason"),
            device_memory_available: Observation::known(21 << 30, "another owner", 2),
            residency: Observation::unknown("another owner", "another reason"),
            storage: vec![
                mount_of(
                    "/busy-a",
                    Observation::known(22, "another owner", 2),
                    Observation::known(2 << 40, "another owner", 2),
                    Capability::new(
                        "storage.other_io",
                        CapabilityState::Unmeasured,
                        "another reason",
                    ),
                ),
                mount_of(
                    "/busy-b",
                    Observation::unknown("another owner", "another reason"),
                    Observation::unknown("another owner", "another reason"),
                    Capability::new("storage.io", CapabilityState::Unsupported, "no io here"),
                ),
            ],
        };
        assert_ne!(busy.cpu_threads, baseline.cpu_threads);
        assert_ne!(busy.host_memory_total, baseline.host_memory_total);
        assert_ne!(busy.host_memory_available, baseline.host_memory_available);
        assert_ne!(busy.host_memory_reserved, baseline.host_memory_reserved);
        assert_ne!(
            busy.host_memory_reclaimable,
            baseline.host_memory_reclaimable
        );
        assert_ne!(busy.host_commitments, baseline.host_commitments);
        assert_ne!(busy.host_pressure, baseline.host_pressure);
        assert_ne!(
            busy.device_memory_available,
            baseline.device_memory_available
        );
        assert_ne!(busy.residency, baseline.residency);
        assert_eq!(busy.storage.len(), 2);
        assert_ne!(busy.storage[0].root, baseline.storage[0].root);
        assert_ne!(
            busy.storage[0].filesystem_id,
            baseline.storage[0].filesystem_id
        );
        assert_ne!(busy.storage[0].free_bytes, baseline.storage[0].free_bytes);
        assert_ne!(busy.storage[0].io, baseline.storage[0].io);
        let every_profile =
            profile_of_record(build.clone(), &CapabilityRecord::new(statics(), busy), &[]);
        assert_eq!(one_profile, every_profile);
        let every = ExecutionIdentity::new(&every_profile, &[], PreparedTerms::default());
        assert_eq!(one.profile_digest, every.profile_digest);
        assert_eq!(one.digest, every.digest);

        // Check 3: 64 pairs of observation sets. The right member of each pair is drawn from
        // the seed of the left plus 1,000, within the bounds `sampled_observations` states.
        for round in 0..64_u64 {
            let left = CapabilityRecord::new(statics(), sampled_observations(round));
            let right = CapabilityRecord::new(statics(), sampled_observations(round + 1_000));
            assert_ne!(left.observations, right.observations, "round {round}");
            let left_profile = profile_of_record(build.clone(), &left, &[]);
            let right_profile = profile_of_record(build.clone(), &right, &[]);
            assert_eq!(left_profile, right_profile, "round {round}");
            let left_identity =
                ExecutionIdentity::new(&left_profile, &[], PreparedTerms::default());
            let right_identity =
                ExecutionIdentity::new(&right_profile, &[], PreparedTerms::default());
            assert_eq!(
                left_identity.profile_digest, right_identity.profile_digest,
                "round {round}"
            );
            assert_eq!(left_identity.digest, right_identity.digest, "round {round}");
        }

        // A different static part changes both, which is the other half of the contract.
        let mut other = quiet.statics.clone();
        other.memory_topology = MemoryTopologyClass::Unified;
        let three_profile = profile_of_record(build, &CapabilityRecord::new(other, baseline), &[]);
        assert_ne!(one_profile, three_profile);
        let three = ExecutionIdentity::new(&three_profile, &[], PreparedTerms::default());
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
        assert_eq!(refusal_reason(&rows[0]), reason);

        let build = BuildIdentity::of_this_build();
        let without = ExecutionProfile::new(build.clone(), Vec::new(), statics());
        let with = ExecutionProfile::new(build.clone(), rows.clone(), statics());
        assert_ne!(without.digest, with.digest);
        // The process resolved a numerical term, so the two numerical digests are real values
        // and a refusal leaves them equal.
        let terms = ["kvq=q8_0".to_owned()];
        let without_identity = ExecutionIdentity::new(&without, &terms, PreparedTerms::default());
        let with_identity = ExecutionIdentity::new(&with, &terms, PreparedTerms::default());
        assert!(without_identity.numerical_digest.is_some());
        assert_eq!(
            without_identity.numerical_digest,
            with_identity.numerical_digest
        );
        assert_ne!(without_identity.digest, with_identity.digest);
    }

    #[test]
    fn the_global_list_takes_one_row_per_gate_and_reason_in_a_fixed_order() {
        let mine = |rows: &[PlanDecision]| -> Vec<PlanDecision> {
            rows.iter()
                .filter(|row| row.name == "test.gate")
                .cloned()
                .collect()
        };
        let before = mine(&recorded_refusals()).len();
        record_refusal("test.gate", "a reason");
        record_refusal("test.gate", "a reason");
        record_refusal("test.gate", "another reason");
        let rows = recorded_refusals();
        let mine = mine(&rows);
        assert_eq!(mine.len(), before + 2);
        assert_eq!(refusal_reason(&mine[0]), "a reason");
        assert_eq!(refusal_reason(&mine[1]), "another reason");
    }

    #[test]
    fn a_refusal_named_before_the_profile_changes_this_process_profile() {
        let build = BuildIdentity::of_this_build();
        let before = profile_of_this_process(build.clone());
        record_refusal("test.profile", "a reason");
        let after = profile_of_this_process(build);
        assert_ne!(before.digest, after.digest);
        assert!(
            after
                .decisions
                .iter()
                .any(|row| row.name == "test.profile" && refusal_reason(row) == "a reason")
        );
    }

    #[test]
    fn a_ledger_that_is_off_is_not_a_known_zero() {
        let facts = HostFacts::from_unified(1 << 30);
        let off = commitments(&Ok(facts.clone()), false, 1);
        assert_eq!(off.value, None);
        assert!(
            off.unknown_because
                .as_deref()
                .is_some_and(|reason| reason.contains("ledger"))
        );
        let on = commitments(&Ok(facts), true, 1);
        assert_eq!(on.value, Some(0));
    }

    #[test]
    fn probed_facts_become_the_static_part_and_a_refused_query_stays_unknown() {
        let device =
            |compute_capability, sm_count, vram_total_bytes, pcie_link| tuning::DeviceFacts {
                vram_free_bytes: 20 << 30,
                vram_total_bytes,
                sm_count,
                compute_capability,
                pcie_link,
            };
        let facts = |devices| tuning::HardwareFacts {
            topology: tuning::MemoryTopology::Discrete {
                host_budget_bytes: 1 << 40,
                devices,
            },
            cpu_threads: 16,
            cpu_isa: "avx2".into(),
            drive: None,
        };
        let reported = StaticCapability::from_hardware_facts(&facts(vec![device(
            (8, 6),
            82,
            24 << 30,
            (0, 0),
        )]));
        assert_eq!(reported.memory_topology, MemoryTopologyClass::Discrete);
        assert_eq!(reported.devices.len(), 1);
        assert_eq!(
            reported.devices[0].compute_capability.as_deref(),
            Some("8.6")
        );
        assert_eq!(reported.devices[0].sm_count, Some(82));
        assert_eq!(reported.devices[0].vram_total_bytes, Some(24 << 30));
        assert_eq!(reported.devices[0].pcie_link, None);
        assert_eq!(reported.devices[0].uuid, None);

        // The projector answers with zeros when the driver's query is refused (project/cuda.rs).
        let refused =
            StaticCapability::from_hardware_facts(&facts(vec![device((0, 0), 0, 0, (4, 16))]));
        assert_eq!(refused.devices[0].compute_capability, None);
        assert_eq!(refused.devices[0].sm_count, None);
        assert_eq!(refused.devices[0].vram_total_bytes, None);
        assert_eq!(refused.devices[0].pcie_link, Some((4, 16)));
    }

    #[test]
    fn this_process_has_a_record_and_it_names_what_it_does_not_know() {
        let record = CapabilityRecord::observe();
        assert_eq!(record.statics.cpu_arch, std::env::consts::ARCH);
        assert!(record.observations.cpu_threads.value.is_some());
        assert_eq!(record.statics.capabilities.len(), 3);
        assert_eq!(record.statics.capabilities[0].name, "cuda:ampere_int8_gemm");
        let expected = if cfg!(feature = "native-cuda") {
            CapabilityState::Unknown
        } else {
            CapabilityState::Unsupported
        };
        assert_eq!(record.statics.capabilities[0].state, expected);
        assert_eq!(
            record.statics.capabilities[1].state,
            CapabilityState::Unknown
        );
        assert_eq!(
            record.statics.capabilities[2].name,
            "step:batched_window_max_rows_8"
        );
        assert_eq!(
            record.statics.capabilities[2].state,
            CapabilityState::Unmeasured
        );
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
        let temp = std::env::temp_dir().display().to_string();
        assert!(
            record
                .observations
                .storage
                .iter()
                .any(|mount| mount.root == temp)
        );
        for mount in &record.observations.storage {
            #[cfg(unix)]
            assert!(mount.filesystem_id.value.is_some());
            assert_eq!(mount.io.state, CapabilityState::Unmeasured);
        }
        assert!(!record.line().contains('\n'));
    }

    #[test]
    fn cuda_topology_class_fails_closed_to_unified_when_unknown() {
        assert_eq!(
            MemoryTopologyClass::from_cuda_integrated(Some(false)),
            MemoryTopologyClass::Discrete
        );
        assert_eq!(
            MemoryTopologyClass::from_cuda_integrated(Some(true)),
            MemoryTopologyClass::Unified
        );
        assert_eq!(
            MemoryTopologyClass::from_cuda_integrated(None),
            MemoryTopologyClass::Unified
        );
    }
}
