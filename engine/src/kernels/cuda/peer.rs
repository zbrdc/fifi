//! The safe device-set probe: which visible devices exist, what they are, and
//! whether each ordered pair may directly access the other's memory.
//!
//! The raw entries live in `native::peer_probe`. Every call here runs under the process dispatch
//! guard. Probing changes no persistent device state. The free-memory figure of the profile query
//! selects the device briefly and restores the thread's previous device. Thus the selection cache
//! stays true. `enable_peer_access` is the one stateful call. It enables peer mappings for the
//! process. It then restores device 0 of the set as the thread's current device through
//! `context::select_device`. Thus the selection cache there stays true.

use std::ffi::c_int;

use super::context::select_device;
use super::peer_ring::LinkTransport;
use super::{INITIALIZE_OPERATION, TERMINAL, count_operation, ensure_usable, guard, native_error};
use crate::EngError;
use crate::family::hardware_capability::MemoryTopologyClass;
use crate::family::mem::resource_cost::{HardwareClass, PcieLinkState, active_pcie_link_for};

/// The most devices one engine may span. The config surface enforces the same bound. This constant
/// is the backend's own statement of that bound.
pub(crate) const MAX_DEVICES: usize = 4;

/// `cudaErrorPeerAccessAlreadyEnabled` from `cuda_runtime_api.h`.
const PEER_ACCESS_ALREADY_ENABLED: c_int = 704;

/// What one probed device is and which set members it may access directly. The memory figures
/// and the name are the placement facts of the same probe. One loop answers both. Thus the caller
/// never mixes snapshots of the same device taken at different times.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct DeviceFacts {
    /// The CUDA device ordinal.
    pub(crate) device: usize,
    pub(crate) cc_major: c_int,
    pub(crate) cc_minor: c_int,
    /// One entry per probed set member, in set order. An entry is `true` for a member whose memory
    /// this device may directly access. The diagonal is `true` by definition and is not queried.
    pub(crate) can_access: Vec<bool>,
    /// The device name, as the runtime reports it.
    pub(crate) name: String,
    /// Total global memory of the device.
    pub(crate) total_bytes: u64,
    /// Free global memory at probe time, BEFORE any context of this process
    /// exists: the figure the placement planner budgets against.
    pub(crate) free_bytes: u64,
    /// The SM count, a hardware fact of the share model.
    pub(crate) multiprocessors: u32,
    /// Memory bus width in bits and memory clock in Hz. These two facts derive the bandwidth figure
    /// of the placement profile (bus/8 x 2 x clock, the double-data-rate peak). This peak is a
    /// device property, not a benchmark.
    pub(crate) bus_width_bits: u32,
    pub(crate) memory_clock_hz: u64,
}

/// Checks a requested device list against the visible count and returns the
/// ordinals as `c_int`. Pure: the caller supplies the count.
///
/// An empty list, more than [`MAX_DEVICES`] entries, a duplicate, or a list
/// that is not strictly ascending is a `BadRequest`. An ordinal at or above
/// the visible count is a `Backend` failure naming both numbers.
pub(crate) fn check_device_list(devices: &[usize], visible: usize) -> Result<Vec<c_int>, EngError> {
    let bad = |message: String| EngError::BadRequest(format!("cuda devices: {message}"));
    if devices.is_empty() {
        return Err(bad("the list is empty".to_owned()));
    }
    if devices.len() > MAX_DEVICES {
        return Err(bad(format!(
            "{} devices exceed the maximum of {MAX_DEVICES}",
            devices.len()
        )));
    }
    if devices.windows(2).any(|pair| pair[0] >= pair[1]) {
        return Err(bad(format!(
            "the list {devices:?} is not strictly ascending without duplicates"
        )));
    }
    devices
        .iter()
        .map(|&device| {
            if device >= visible {
                return Err(EngError::Backend {
                    operation: INITIALIZE_OPERATION,
                    message: format!("CUDA device {device} is not visible ({visible} devices)"),
                });
            }
            c_int::try_from(device).map_err(|_| EngError::Backend {
                operation: INITIALIZE_OPERATION,
                message: format!("CUDA device {device} does not fit a device ordinal"),
            })
        })
        .collect()
}

/// CUDA compute capability version tuple `(major, minor)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct ComputeCapability {
    pub(crate) major: c_int,
    pub(crate) minor: c_int,
}

impl ComputeCapability {
    pub(crate) const fn new(major: c_int, minor: c_int) -> Self {
        Self { major, minor }
    }

    pub(crate) const fn supports_system_atomics(self) -> bool {
        self.major >= 7
    }

    pub(crate) const fn supports_turing_plus(self) -> bool {
        self.major > 7 || (self.major == 7 && self.minor >= 5)
    }

    pub(crate) const fn supports_ampere_mma(self) -> bool {
        self.major >= 8
    }
}

/// Per-device execution capabilities decoupled from peer transport topology.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct DeviceExecutionCapability {
    pub(crate) device: usize,
    pub(crate) cc: ComputeCapability,
    pub(crate) multiprocessors: u32,
    pub(crate) supports_system_atomics: bool,
    pub(crate) supports_turing_plus: bool,
    pub(crate) supports_ampere_mma: bool,
}

impl DeviceExecutionCapability {
    pub(crate) fn from_facts(fact: &DeviceFacts) -> Self {
        let cc = ComputeCapability::new(fact.cc_major, fact.cc_minor);
        Self {
            device: fact.device,
            cc,
            multiprocessors: fact.multiprocessors,
            supports_system_atomics: cc.supports_system_atomics(),
            supports_turing_plus: cc.supports_turing_plus(),
            supports_ampere_mma: cc.supports_ampere_mma(),
        }
    }
}

/// Machine-readable reason for peer execution that diverges from unqualified homogeneous
/// direct P2P.
#[allow(
    dead_code,
    reason = "shared fallback taxonomy for topology, operator overrides, and cost/resource gates"
)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PeerFallbackReason {
    /// Homogeneous native direct P2P across all peer pairs.
    None,
    /// Topology or model shape geometry cannot run direct symmetric peer routes.
    UnsupportedGeometry,
    /// Backend peer P2P access (`can_access_peer`) is unavailable or asymmetric across pairs.
    MissingBackendOperation,
    /// Heterogeneous mixed-CC or opt-in transport mode lacks standalone multi-GPU qualification.
    MissingQualification,
    /// Authoritative physical memory or pinned host staging admission constrained the route.
    ResourceConstraint,
    /// Operator configuration (`INFERENCE_CUDA_*` / `Q36_P2P_SYNC_BROADCAST`) selected an override.
    OperatorOverride,
    /// Cost model (`staged_link_effective_gb_s` / transfer estimator) selected host-staged execution.
    CostBasedDecision,
}

impl PeerFallbackReason {
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::UnsupportedGeometry => "unsupported_geometry",
            Self::MissingBackendOperation => "missing_backend_operation",
            Self::MissingQualification => "missing_qualification",
            Self::ResourceConstraint => "resource_constraint",
            Self::OperatorOverride => "operator_override",
            Self::CostBasedDecision => "cost_based_decision",
        }
    }
}

/// Summary transport classification across all peer routes in a multi-GPU set.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PeerTransportKind {
    DirectP2P,
    HostStaged,
    Mixed,
}

impl PeerTransportKind {
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::DirectP2P => "direct_p2p",
            Self::HostStaged => "host_staged",
            Self::Mixed => "mixed",
        }
    }
}

/// Opt-in policy gating heterogeneous compute-capability sets and host-staged P2P fallback.
///
/// Both switches default to `false` via canonical tri-state resolution (`=0` preserves rollback).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PeerTopologyPolicy {
    pub(crate) allow_mixed_compute_capability: bool,
    pub(crate) allow_host_staged_fallback: bool,
    pub(crate) min_cc: ComputeCapability,
}

impl PeerTopologyPolicy {
    /// Default strict production policy: identical compute capabilities and bidirectional direct P2P.
    pub(crate) const fn strict() -> Self {
        Self {
            allow_mixed_compute_capability: false,
            allow_host_staged_fallback: false,
            min_cc: ComputeCapability::new(7, 0),
        }
    }

    /// Reads opt-in overrides (`INFERENCE_CUDA_PEER_MIXED_CC`, `INFERENCE_CUDA_PEER_HOST_STAGED`)
    /// through canonical tri-state resolution while keeping `strict()` as the default.
    pub(crate) fn from_env() -> Self {
        let parse_opt_in = |name: &str| {
            std::env::var(name)
                .ok()
                .and_then(|v| crate::env_switch::parse_bool_word_yes_no(&v))
                .unwrap_or(false)
        };
        Self {
            allow_mixed_compute_capability: parse_opt_in("INFERENCE_CUDA_PEER_MIXED_CC"),
            allow_host_staged_fallback: parse_opt_in("INFERENCE_CUDA_PEER_HOST_STAGED"),
            ..Self::strict()
        }
    }
}

/// Per-device topology and negotiated PCIe link metadata imported from
/// [`MemoryTopologyClass`] and [`PcieLinkState`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PeerLinkProfile {
    pub(crate) topology: MemoryTopologyClass,
    pub(crate) pcie_link: Option<PcieLinkState>,
}

impl PeerLinkProfile {
    pub(crate) const fn unknown() -> Self {
        Self {
            topology: MemoryTopologyClass::Unknown,
            pcie_link: None,
        }
    }
}

/// Qualified capability and directional mixed-transport verdict for a multi-GPU set.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PeerExecutionPlan {
    pub(crate) devices: Vec<DeviceExecutionCapability>,
    pub(crate) link_profiles: Vec<PeerLinkProfile>,
    pub(crate) transport: PeerTransportKind,
    pub(crate) fallback_reason: PeerFallbackReason,
    pub(crate) routes: Vec<Vec<LinkTransport>>,
    pub(crate) homogeneous_cc: bool,
}

impl PeerExecutionPlan {
    pub(crate) fn route(&self, source: usize, owner: usize) -> Option<LinkTransport> {
        self.routes
            .get(source)
            .and_then(|row| row.get(owner).copied())
    }

    pub(crate) fn has_direct_p2p(&self) -> bool {
        self.routes
            .iter()
            .flatten()
            .any(|&link| link == LinkTransport::DirectP2P)
    }

    pub(crate) fn ring_routes(&self) -> Vec<Vec<LinkTransport>> {
        self.routes.clone()
    }

    /// Conservative effective host-staged DMA throughput (`GB/s`) along `source -> owner`. The
    /// value derives from the endpoints' upstream [`PcieLinkState`]s. The method returns `None` for
    /// any route other than `HostStaged`, or for either endpoint lacking a resolved PCIe link
    /// (for example, unified memory).
    pub(crate) fn staged_link_effective_gb_s(&self, source: usize, owner: usize) -> Option<f64> {
        if self.route(source, owner) != Some(LinkTransport::HostStaged) {
            return None;
        }
        let src_link = self.link_profiles.get(source)?.pcie_link?;
        let dst_link = self.link_profiles.get(owner)?.pcie_link?;
        Some(
            src_link
                .estimated_effective_gb_s()
                .min(dst_link.estimated_effective_gb_s()),
        )
    }

    /// Bottleneck effective PCIe throughput (`GB/s`) across all active `HostStaged` edges.
    pub(crate) fn min_staged_link_effective_gb_s(&self) -> Option<f64> {
        let mut bottleneck: Option<f64> = None;
        for (src, row) in self.routes.iter().enumerate() {
            for (dst, _) in row.iter().enumerate() {
                if let Some(gb_s) = self.staged_link_effective_gb_s(src, dst) {
                    bottleneck = Some(bottleneck.map_or(gb_s, |prev| prev.min(gb_s)));
                }
            }
        }
        bottleneck
    }
}

/// Probes [`PeerLinkProfile`] (memory topology class + negotiated sysfs PCIe link) for each
/// device in `facts` without opening an adapter lease.
pub(crate) fn probe_peer_link_profiles(facts: &[DeviceFacts]) -> Vec<PeerLinkProfile> {
    let Some(first) = facts.first() else {
        return Vec::new();
    };
    let devices: Vec<usize> = facts.iter().map(|fact| fact.device).collect();
    let Ok(visible) = super::device_count() else {
        return vec![PeerLinkProfile::unknown(); facts.len()];
    };
    let Ok(ordinals) = check_device_list(&devices, visible) else {
        return vec![PeerLinkProfile::unknown(); facts.len()];
    };
    let _dispatch = guard::DispatchGuard::enter(&TERMINAL);
    if ensure_usable(&TERMINAL).is_err() {
        return vec![PeerLinkProfile::unknown(); facts.len()];
    }
    let mut profiles = Vec::with_capacity(ordinals.len());
    for &ordinal in &ordinals {
        if select_device(ordinal).is_err() {
            profiles.push(PeerLinkProfile::unknown());
            continue;
        }
        let integrated = super::native::device_info::device_integrated().ok();
        let topology = MemoryTopologyClass::from_cuda_integrated(integrated);
        let hw_class = HardwareClass::from_cuda_topology(topology);
        let bus_id = if topology == MemoryTopologyClass::Discrete {
            super::native::device_info::device_attributes()
                .ok()
                .map(|attrs| attrs.bus_id)
                .filter(|id| !id.is_empty())
        } else {
            None
        };
        let pcie_link = active_pcie_link_for(hw_class, bus_id.as_deref());
        profiles.push(PeerLinkProfile {
            topology,
            pcie_link,
        });
    }
    if let Ok(lead) = c_int::try_from(first.device) {
        let _ = select_device(lead);
    }
    profiles
}

/// Checks device execution capabilities and directional peer transport without link priors.
#[cfg(test)]
pub(crate) fn plan_peer_execution(
    facts: &[DeviceFacts],
    policy: PeerTopologyPolicy,
) -> Result<PeerExecutionPlan, String> {
    plan_peer_execution_with_links(facts, policy, &[])
}

/// Checks device execution capabilities and directional peer transport while consuming upstream
/// [`PeerLinkProfile`] metadata (`MemoryTopologyClass` + `PcieLinkState`).
pub(crate) fn plan_peer_execution_with_links(
    facts: &[DeviceFacts],
    policy: PeerTopologyPolicy,
    profiles: &[PeerLinkProfile],
) -> Result<PeerExecutionPlan, String> {
    let Some(first) = facts.first() else {
        return Err("the device set is empty".to_owned());
    };
    let mut devices = Vec::with_capacity(facts.len());
    let mut homogeneous_cc = true;
    for fact in facts {
        let cap = DeviceExecutionCapability::from_facts(fact);
        if (fact.cc_major, fact.cc_minor) != (first.cc_major, first.cc_minor) {
            homogeneous_cc = false;
            if !policy.allow_mixed_compute_capability {
                return Err(format!(
                    "device {} is compute capability {}.{} but device {} is {}.{}; \
                     a device set needs one compute capability",
                    fact.device,
                    fact.cc_major,
                    fact.cc_minor,
                    first.device,
                    first.cc_major,
                    first.cc_minor
                ));
            }
        }
        if cap.cc < policy.min_cc || !cap.supports_system_atomics {
            return Err(format!(
                "device {} is compute capability {}.{}; peer ring requires >= {}.{}",
                fact.device, cap.cc.major, cap.cc.minor, policy.min_cc.major, policy.min_cc.minor
            ));
        }
        devices.push(cap);
    }
    let mut routes = Vec::with_capacity(facts.len());
    let mut any_p2p = false;
    let mut any_host_staged = false;
    for (i, fact) in facts.iter().enumerate() {
        let mut row = Vec::with_capacity(facts.len());
        for (j, peer) in facts.iter().enumerate() {
            if i == j {
                row.push(LinkTransport::LocalSelf);
            } else if fact.can_access.get(j).copied().unwrap_or(false) {
                any_p2p = true;
                row.push(LinkTransport::DirectP2P);
            } else if policy.allow_host_staged_fallback {
                any_host_staged = true;
                row.push(LinkTransport::HostStaged);
            } else {
                return Err(format!(
                    "device {} cannot directly access device {} \
                     (peer access off, IOMMU not in pass-through, or BAR1 too small)",
                    fact.device, peer.device
                ));
            }
        }
        routes.push(row);
    }
    let transport = match (any_p2p, any_host_staged) {
        (true, true) => PeerTransportKind::Mixed,
        (false, true) => PeerTransportKind::HostStaged,
        (_, false) => PeerTransportKind::DirectP2P,
    };
    let fallback_reason = if any_host_staged {
        PeerFallbackReason::MissingBackendOperation
    } else if !homogeneous_cc {
        PeerFallbackReason::MissingQualification
    } else {
        PeerFallbackReason::None
    };
    let link_profiles: Vec<PeerLinkProfile> = (0..facts.len())
        .map(|i| {
            profiles
                .get(i)
                .copied()
                .unwrap_or_else(PeerLinkProfile::unknown)
        })
        .collect();
    tracing::info!(
        operation = "peer_topology_plan",
        mode = transport.as_str(),
        reason = fallback_reason.as_str(),
        count = facts.len(),
        state = if homogeneous_cc {
            "homogeneous"
        } else {
            "mixed_cc"
        },
        "planned CUDA peer topology"
    );
    Ok(PeerExecutionPlan {
        devices,
        link_profiles,
        transport,
        fallback_reason,
        routes,
        homogeneous_cc,
    })
}

/// Test-only shorthand for strict homogeneous direct-P2P validation.
#[cfg(test)]
pub(crate) fn check_peer_facts(facts: &[DeviceFacts]) -> Result<(), String> {
    plan_peer_execution(facts, PeerTopologyPolicy::strict()).map(|_| ())
}

fn probe_error(status: c_int) -> EngError {
    native_error(&TERMINAL, count_operation(status), status)
}

/// Probes every device of `devices`: compute capability and the full ordered
/// peer-access matrix of the set. Makes no state change.
pub(crate) fn probe_device_set(devices: &[usize]) -> Result<Vec<DeviceFacts>, EngError> {
    let ordinals = check_device_list(devices, super::device_count()?)?;
    let _dispatch = guard::DispatchGuard::enter(&TERMINAL);
    ensure_usable(&TERMINAL)?;
    let mut facts = Vec::with_capacity(ordinals.len());
    for &device in &ordinals {
        let (cc_major, cc_minor) =
            super::native::peer_probe::device_cc(device).map_err(probe_error)?;
        let profile = super::native::peer_probe::device_profile(device).map_err(probe_error)?;
        let mut can_access = Vec::with_capacity(ordinals.len());
        for &peer in &ordinals {
            can_access.push(if peer == device {
                true
            } else {
                super::native::peer_probe::peer_can_access(device, peer).map_err(probe_error)?
            });
        }
        facts.push(DeviceFacts {
            device: usize::try_from(device).unwrap_or(0),
            cc_major,
            cc_minor,
            can_access,
            name: profile.name,
            total_bytes: profile.total_bytes,
            free_bytes: profile.free_bytes,
            multiprocessors: profile.multiprocessors,
            bus_width_bits: profile.bus_width_bits,
            memory_clock_hz: profile.memory_clock_hz,
        });
    }
    Ok(facts)
}

fn enable_peer_pair(device: c_int, peer: c_int) -> Result<(), EngError> {
    match super::native::peer_probe::peer_enable(device, peer) {
        Ok(()) | Err(PEER_ACCESS_ALREADY_ENABLED) => {}
        Err(status) => return Err(probe_error(status)),
    }
    // The native enable left `device` current; record exactly that in
    // the selection cache before anything else selects a device.
    select_device(device)
}

/// Enables direct peer access only on the qualified [`LinkTransport::DirectP2P`]
/// directional edges of `plan`, allowing `DirectP2P` and `HostStaged` edges to
/// coexist cleanly without failing mixed-topology sets.
pub(crate) fn enable_qualified_peer_links(
    facts: &[DeviceFacts],
    plan: &PeerExecutionPlan,
) -> Result<(), EngError> {
    let devices: Vec<usize> = facts.iter().map(|fact| fact.device).collect();
    let ordinals = check_device_list(&devices, super::device_count()?)?;
    if plan.routes.len() != ordinals.len() {
        return Err(EngError::BadRequest(format!(
            "peer execution plan has {} route rows for {} devices",
            plan.routes.len(),
            ordinals.len()
        )));
    }
    let _dispatch = guard::DispatchGuard::enter(&TERMINAL);
    ensure_usable(&TERMINAL)?;
    for (i, &device) in ordinals.iter().enumerate() {
        for (j, &peer) in ordinals.iter().enumerate() {
            if i != j && plan.route(i, j) == Some(LinkTransport::DirectP2P) {
                enable_peer_pair(device, peer)?;
            }
        }
    }
    select_device(ordinals[0])
}

/// Test-only helper enabling all-pairs direct peer access cleanly.
#[cfg(test)]
pub(crate) fn enable_peer_access(devices: &[usize]) -> Result<(), EngError> {
    let ordinals = check_device_list(devices, super::device_count()?)?;
    let _dispatch = guard::DispatchGuard::enter(&TERMINAL);
    ensure_usable(&TERMINAL)?;
    for &device in &ordinals {
        for &peer in &ordinals {
            if peer != device {
                enable_peer_pair(device, peer)?;
            }
        }
    }
    select_device(ordinals[0])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::cuda::testkit::device_present;

    #[test]
    fn the_device_list_rules_refuse_each_bad_shape() {
        let cases: [&[usize]; 5] = [&[], &[0, 0], &[1, 0], &[0, 2, 1], &[0, 1, 2, 3, 4]];
        for devices in cases {
            let error = check_device_list(devices, 8).expect_err("bad list must refuse");
            assert!(
                matches!(error, EngError::BadRequest(_)),
                "{devices:?}: {error:?}"
            );
        }
        assert_eq!(
            check_device_list(&[0, 2], 3).expect("ascending pair"),
            vec![0, 2]
        );
    }

    #[test]
    fn an_invisible_ordinal_names_both_numbers() {
        let error = check_device_list(&[0, 3], 2).expect_err("invisible device must refuse");
        match error {
            EngError::Backend { message, .. } => {
                assert!(message.contains("device 3"), "{message}");
                assert!(message.contains("(2 devices)"), "{message}");
            }
            other => panic!("want Backend, got {other:?}"),
        }
    }

    fn facts(device: usize, cc: (c_int, c_int), can_access: &[bool]) -> DeviceFacts {
        DeviceFacts {
            device,
            cc_major: cc.0,
            cc_minor: cc.1,
            can_access: can_access.to_vec(),
            name: format!("device {device}"),
            total_bytes: 24 * 1024 * 1024 * 1024,
            free_bytes: 20 * 1024 * 1024 * 1024,
            multiprocessors: 82,
            bus_width_bits: 384,
            memory_clock_hz: 9_500_000_000,
        }
    }

    #[test]
    fn peer_facts_refuse_a_mixed_capability_and_a_blocked_pair() {
        let mixed = [
            facts(0, (8, 6), &[true, true]),
            facts(1, (7, 0), &[true, true]),
        ];
        assert!(
            check_peer_facts(&mixed)
                .expect_err("mixed cc")
                .contains("compute capability")
        );
        let blocked = [
            facts(0, (8, 6), &[true, false]),
            facts(1, (8, 6), &[true, true]),
        ];
        let refusal = check_peer_facts(&blocked).expect_err("blocked pair");
        assert!(
            refusal.contains("device 0 cannot directly access device 1"),
            "{refusal}"
        );
        let full = [
            facts(0, (8, 6), &[true, true]),
            facts(2, (8, 6), &[true, true]),
        ];
        assert_eq!(check_peer_facts(&full), Ok(()));
        assert!(check_peer_facts(&[]).is_err());
    }

    #[test]
    fn probing_device_zero_reports_its_compute_capability() {
        if !device_present("probing_device_zero_reports_its_compute_capability") {
            return;
        }
        let facts = probe_device_set(&[0]).expect("probe of device 0");
        assert_eq!(facts.len(), 1);
        assert_eq!(facts[0].device, 0);
        assert!(
            facts[0].cc_major > 0,
            "cc {}.{}",
            facts[0].cc_major,
            facts[0].cc_minor
        );
        assert_eq!(facts[0].can_access, vec![true]);
        enable_peer_access(&[0]).expect("single-device enable is a no-op");
    }

    #[test]
    fn capability_and_transport_plan_separates_heterogeneous_execution_from_fallback() {
        let turing_ampere_p2p = [
            facts(0, (7, 5), &[true, true]),
            facts(1, (8, 6), &[true, true]),
        ];
        assert!(plan_peer_execution(&turing_ampere_p2p, PeerTopologyPolicy::strict()).is_err());

        let mixed_policy = PeerTopologyPolicy {
            allow_mixed_compute_capability: true,
            allow_host_staged_fallback: false,
            min_cc: ComputeCapability::new(7, 5),
        };
        let plan = plan_peer_execution(&turing_ampere_p2p, mixed_policy).expect("mixed direct");
        assert!(!plan.homogeneous_cc);
        assert_eq!(plan.transport, PeerTransportKind::DirectP2P);
        assert_eq!(
            plan.fallback_reason,
            PeerFallbackReason::MissingQualification
        );
        assert!(plan.devices[0].supports_turing_plus && !plan.devices[0].supports_ampere_mma);
        assert!(plan.devices[1].supports_turing_plus && plan.devices[1].supports_ampere_mma);

        let same_cc_direct = [
            facts(0, (8, 6), &[true, true]),
            facts(1, (8, 6), &[true, true]),
        ];
        let direct_plan =
            plan_peer_execution(&same_cc_direct, PeerTopologyPolicy::strict()).expect("direct");
        assert_eq!(direct_plan.fallback_reason, PeerFallbackReason::None);

        let turing_ampere_asymmetric = [
            facts(0, (7, 5), &[true, false]),
            facts(1, (8, 6), &[true, true]),
        ];
        let refusal = plan_peer_execution(&turing_ampere_asymmetric, mixed_policy)
            .expect_err("strict directional refusal");
        assert!(refusal.contains("device 0 cannot directly access device 1"));
        let staged_policy = PeerTopologyPolicy {
            allow_host_staged_fallback: true,
            ..mixed_policy
        };
        let asymmetric_plan =
            plan_peer_execution(&turing_ampere_asymmetric, staged_policy).expect("asymmetric");
        assert_eq!(asymmetric_plan.transport, PeerTransportKind::Mixed);
        assert_eq!(
            asymmetric_plan.fallback_reason,
            PeerFallbackReason::MissingBackendOperation
        );
        assert_eq!(asymmetric_plan.route(0, 0), Some(LinkTransport::LocalSelf));
        assert_eq!(asymmetric_plan.route(0, 1), Some(LinkTransport::HostStaged));
        assert_eq!(asymmetric_plan.route(1, 0), Some(LinkTransport::DirectP2P));
        assert!(asymmetric_plan.has_direct_p2p());

        let fully_blocked = [
            facts(0, (7, 5), &[true, false]),
            facts(1, (8, 6), &[false, true]),
        ];
        let full_staged =
            plan_peer_execution(&fully_blocked, staged_policy).expect("full host staged");
        assert_eq!(full_staged.transport, PeerTransportKind::HostStaged);
        assert!(!full_staged.has_direct_p2p());

        // Three GPUs: card 1 <-> card 2 have DirectP2P while card 0 uses HostStaged.
        let three_card_partial = [
            facts(0, (7, 5), &[true, false, false]),
            facts(1, (8, 6), &[false, true, true]),
            facts(2, (8, 6), &[false, true, true]),
        ];
        let partial =
            plan_peer_execution(&three_card_partial, staged_policy).expect("partial mixed");
        assert_eq!(partial.transport, PeerTransportKind::Mixed);
        assert_eq!(partial.route(1, 2), Some(LinkTransport::DirectP2P));
        assert_eq!(partial.route(2, 1), Some(LinkTransport::DirectP2P));
        assert_eq!(partial.route(0, 1), Some(LinkTransport::HostStaged));
        assert_eq!(partial.route(1, 0), Some(LinkTransport::HostStaged));
        assert!(partial.has_direct_p2p());

        let link_profiles = [
            PeerLinkProfile {
                topology: MemoryTopologyClass::Discrete,
                pcie_link: Some(PcieLinkState {
                    generation: 3,
                    width: 8,
                }),
            },
            PeerLinkProfile {
                topology: MemoryTopologyClass::Discrete,
                pcie_link: Some(PcieLinkState {
                    generation: 4,
                    width: 16,
                }),
            },
            PeerLinkProfile {
                topology: MemoryTopologyClass::Discrete,
                pcie_link: Some(PcieLinkState {
                    generation: 4,
                    width: 16,
                }),
            },
        ];
        let profiled =
            plan_peer_execution_with_links(&three_card_partial, staged_policy, &link_profiles)
                .expect("profiled mixed plan");
        assert_eq!(profiled.staged_link_effective_gb_s(1, 2), None);
        let staged_gb_s = profiled
            .staged_link_effective_gb_s(0, 1)
            .expect("host-staged edge carries PCIe bottleneck prior");
        let expected_gb_s = link_profiles[0]
            .pcie_link
            .unwrap()
            .estimated_effective_gb_s();
        assert!((staged_gb_s - expected_gb_s).abs() < 1e-9);
        assert_eq!(profiled.min_staged_link_effective_gb_s(), Some(staged_gb_s));

        let pre_volta = [
            facts(0, (6, 1), &[true, true]),
            facts(1, (8, 6), &[true, true]),
        ];
        assert!(
            plan_peer_execution(&pre_volta, staged_policy)
                .expect_err("pre-volta")
                .contains("peer ring requires >= 7.5")
        );
    }
}
