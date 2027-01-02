//! Portable resource-planning for routed-MoE host expert spillover across discrete,
//! unified-memory, and heterogeneous multi-GPU backends.
//!
//! Computes exact whole-stack host spillover plans beneath Part C's logical resource-access
//! contract. Each plan accounts for physical memory topology (`Discrete` vs `Unified`),
//! runtime reserves, and outstanding cross-process and intra-process reservations. It also
//! accounts for temporary staging allocations (`UploadRing` / workspace scratch)
//! and heterogeneous GPU capacities.

use std::ffi::OsStr;

use crate::EngError;

/// Suffixes of 3D routed-expert GGUF tensor stacks eligible for host-mapped spillover.
pub(crate) const ROUTED_EXPERT_STACK_SUFFIXES: [&str; 3] = [
    "ffn_gate_exps.weight",
    "ffn_up_exps.weight",
    "ffn_down_exps.weight",
];

/// Returns whether `name` matches one of the canonical routed-expert 3D stack suffixes.
pub(crate) fn is_routed_expert_stack_name(name: &str) -> bool {
    ROUTED_EXPERT_STACK_SUFFIXES
        .iter()
        .any(|suffix| name.ends_with(suffix))
}

/// Strictly parses a non-empty byte-count string as `u64`.
pub(crate) fn parse_strict_host_expert_bytes_override(
    var_name: &str,
    value: &OsStr,
) -> Result<u64, EngError> {
    let text = value
        .to_str()
        .ok_or_else(|| EngError::BadRequest(format!("{var_name} must be UTF-8")))?
        .trim();
    if text.is_empty() {
        return Err(EngError::BadRequest(format!(
            "{var_name} must be a nonnegative byte count"
        )));
    }
    text.parse::<u64>().map_err(|err| {
        EngError::BadRequest(format!(
            "{var_name}={text:?} is not a valid u64 byte count: {err}"
        ))
    })
}

/// Strictly parses an optional byte-count override environment value.
///
/// Unset or whitespace-only values return `Ok(None)`. Non-UTF-8 or non-integer values
/// fail closed with `EngError::BadRequest` naming `var_name`.
pub(crate) fn parse_host_expert_bytes_override(
    var_name: &str,
    value: Option<&OsStr>,
) -> Result<Option<u64>, EngError> {
    let Some(raw) = value else {
        return Ok(None);
    };
    let text = raw
        .to_str()
        .ok_or_else(|| EngError::BadRequest(format!("{var_name} must be UTF-8")))?
        .trim();
    if text.is_empty() {
        return Ok(None);
    }
    text.parse::<u64>().map(Some).map_err(|err| {
        EngError::BadRequest(format!(
            "{var_name}={text:?} is not a valid u64 byte count: {err}"
        ))
    })
}

/// Resolves an authoritative host-expert byte override (`override_env_vars[0]`, e.g.
/// `FIFI_HOST_EXPERT_BYTES`) with bounded backwards-compatibility fallback for deprecated aliases
/// (`override_env_vars[1..]`).
///
/// Precedence and diagnostics:
/// - A set `override_env_vars[0]` always wins. With a deprecated alias also set, returns a
///   deprecation notice stating the alias was ignored.
/// - With only a deprecated alias set, honors its parsed byte count. Returns a deprecation warning
///   naming `override_env_vars[0]` and the retirement condition (removable after zero
///   callers/scripts reference the alias).
/// - Invalid values on the selected variable fail closed with `EngError::BadRequest`.
#[cfg_attr(
    not(all(feature = "native-cuda", target_os = "linux")),
    allow(dead_code)
)]
pub(crate) fn resolve_host_expert_bytes_override<F>(
    override_env_vars: &[&str],
    mut get_var: F,
) -> Result<(Option<u64>, Option<String>), EngError>
where
    F: FnMut(&str) -> Option<std::ffi::OsString>,
{
    let Some((&primary, aliases)) = override_env_vars.split_first() else {
        return Ok((None, None));
    };
    let primary_raw = get_var(primary);
    if let Some(val) = parse_host_expert_bytes_override(primary, primary_raw.as_deref())? {
        for &alias in aliases {
            let alias_raw = get_var(alias);
            if alias_raw
                .as_deref()
                .and_then(|s| s.to_str())
                .is_some_and(|s| !s.trim().is_empty())
                || alias_raw.as_deref().is_some_and(|s| s.to_str().is_none())
            {
                return Ok((
                    Some(val),
                    Some(format!(
                        "{alias} is deprecated and ignored because authoritative {primary} is set; unset {alias} (retired once zero callers reference it)"
                    )),
                ));
            }
        }
        return Ok((Some(val), None));
    }
    for &alias in aliases {
        let alias_raw = get_var(alias);
        if let Some(val) = parse_host_expert_bytes_override(alias, alias_raw.as_deref())? {
            return Ok((
                Some(val),
                Some(format!(
                    "{alias} is deprecated; migrate to authoritative {primary} (retired once zero callers reference {alias})"
                )),
            ));
        }
    }
    Ok((None, None))
}

/// Host bytes a start may count on. The eviction store uploads every stack before it can evict,
/// and admission also covers workers that may select a full-weight loader without a store.
pub(crate) fn startup_host_expert_target(
    label: &str,
    eviction: Option<bool>,
    explicit_override: Option<u64>,
) -> Result<Option<u64>, EngError> {
    match (eviction, explicit_override) {
        (Some(true), Some(bytes @ 1..)) => Err(EngError::MemoryPlan(format!(
            "{label}: FIFI_MOE_EVICT=1 requires all weights on device at startup and conflicts with FIFI_HOST_EXPERT_BYTES={bytes}"
        ))),
        (Some(true), _) => Ok(Some(0)),
        _ => Ok(explicit_override),
    }
}

/// Selects whole eligible stacks from the end of `candidates` until `minimum` is met.
///
/// The only possible overshoot above `minimum` is one complete eligible stack. Returns an error on
/// arithmetic overflow or for eligible stack bytes that cannot cover `minimum`.
pub(crate) fn select_whole_stack_spill(
    candidates: &[(bool, u64)],
    minimum: u64,
) -> Result<(Vec<bool>, u64), EngError> {
    let mut selected = vec![false; candidates.len()];
    let mut bytes = 0u64;
    for (index, &(eligible, size)) in candidates.iter().enumerate().rev() {
        if bytes >= minimum {
            break;
        }
        if eligible && size != 0 {
            bytes = bytes.checked_add(size).ok_or_else(|| {
                EngError::MemoryPlan("cuda mapped experts: selected bytes overflow".into())
            })?;
            selected[index] = true;
        }
    }
    if bytes < minimum {
        return Err(EngError::MemoryPlan(format!(
            "cuda mapped experts: requested {minimum} bytes, but only {bytes} eligible bytes exist"
        )));
    }
    Ok((selected, bytes))
}

/// Physical memory topology connecting the target accelerator and host backing pool.
///
/// Aligned with Part C's `MemoryTopology`: on [`Self::Unified`], host RAM and device memory share
/// one physical DRAM pool and never sum independently.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PlacementTopology {
    #[default]
    Discrete,
    Unified {
        /// Optional accelerator working-set ceiling inside the shared physical pool.
        working_set_ceiling_bytes: Option<u64>,
    },
}

impl PlacementTopology {
    pub(crate) const fn is_unified(self) -> bool {
        matches!(self, Self::Unified { .. })
    }
}

/// Physical residency tier assigned to each logical weight tensor or slice.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ResidencyTier {
    DeviceResident,
    HostMapped,
}

/// Placement role of a planned weight tensor or device slice.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RoutedWeightRole {
    NonRouted,
    RoutedNonSpillable,
    RoutedSpillable,
}

/// Summary of logical device-weight byte demands across routed and non-routed tensors/slices.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct RoutedWeightSummary {
    /// `(spillable_to_host, device_bytes)` per planned tensor/slice in load order.
    pub(crate) candidates: Vec<(bool, u64)>,
    pub(crate) spillable_routed_bytes: u64,
    pub(crate) non_spillable_routed_bytes: u64,
    pub(crate) non_routed_bytes: u64,
    /// Largest single tensor/slice byte size, used to bound upload DMA ring staging.
    pub(crate) max_tensor_bytes: u64,
}

impl RoutedWeightSummary {
    /// Summarizes weight roles and byte sizes using checked arithmetic.
    pub(crate) fn from_entries(
        entries: impl IntoIterator<Item = (RoutedWeightRole, u64)>,
    ) -> Result<Self, EngError> {
        let mut summary = Self::default();
        for (role, bytes) in entries {
            let overflow = || {
                EngError::MemoryPlan(
                    "routed expert planner: total weight bytes overflow u64".to_owned(),
                )
            };
            summary.max_tensor_bytes = summary.max_tensor_bytes.max(bytes);
            match role {
                RoutedWeightRole::NonRouted => {
                    summary.non_routed_bytes = summary
                        .non_routed_bytes
                        .checked_add(bytes)
                        .ok_or_else(overflow)?;
                    summary.candidates.push((false, bytes));
                }
                RoutedWeightRole::RoutedNonSpillable => {
                    summary.non_spillable_routed_bytes = summary
                        .non_spillable_routed_bytes
                        .checked_add(bytes)
                        .ok_or_else(overflow)?;
                    summary.candidates.push((false, bytes));
                }
                RoutedWeightRole::RoutedSpillable => {
                    summary.spillable_routed_bytes = summary
                        .spillable_routed_bytes
                        .checked_add(bytes)
                        .ok_or_else(overflow)?;
                    summary.candidates.push((true, bytes));
                }
            }
        }
        Ok(summary)
    }

    /// Bytes of all weights that must reside on device (`non_routed + non_spillable_routed`).
    pub(crate) fn resident_non_spillable_bytes(&self) -> Result<u64, EngError> {
        self.non_routed_bytes
            .checked_add(self.non_spillable_routed_bytes)
            .ok_or_else(|| {
                EngError::MemoryPlan(
                    "routed expert planner: resident non-spillable weights overflow u64".to_owned(),
                )
            })
    }

    /// Total routed expert bytes (`spillable + non_spillable`).
    pub(crate) fn routed_bytes(&self) -> Result<u64, EngError> {
        self.spillable_routed_bytes
            .checked_add(self.non_spillable_routed_bytes)
            .ok_or_else(|| {
                EngError::MemoryPlan(
                    "routed expert planner: routed weight bytes overflow u64".to_owned(),
                )
            })
    }

    /// Total weights before any host spillover.
    pub(crate) fn total_device_bytes(&self) -> Result<u64, EngError> {
        self.resident_non_spillable_bytes()?
            .checked_add(self.spillable_routed_bytes)
            .ok_or_else(|| {
                EngError::MemoryPlan(
                    "routed expert planner: total device weight bytes overflow u64".to_owned(),
                )
            })
    }
}

/// Target device capacity, topology, reservations, and transient staging constraints.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DevicePlacementBudget {
    pub(crate) free_device_bytes: u64,
    pub(crate) device_reserve_bytes: u64,
    /// Pre-existing / concurrent reservation credits committed on the device pool.
    pub(crate) outstanding_reservations_bytes: u64,
    /// Temporary device-side staging or workspace memory active during load/transition.
    pub(crate) temporary_staging_bytes: u64,
    pub(crate) topology: PlacementTopology,
}

/// Host memory capacity, headroom, prior commitments, and upload staging constraints.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct HostPlacementBudget {
    pub(crate) unreserved_host_bytes: u64,
    pub(crate) host_headroom_bytes: u64,
    pub(crate) prior_host_commitments_bytes: u64,
    /// Temporary pinned/pageable host staging memory active during upload/transfer.
    pub(crate) temporary_staging_bytes: u64,
}

impl HostPlacementBudget {
    /// Builds a host budget with explicit headroom and zero prior commitments or staging.
    pub(crate) const fn with_headroom(
        unreserved_host_bytes: u64,
        host_headroom_bytes: u64,
    ) -> Self {
        Self {
            unreserved_host_bytes,
            host_headroom_bytes,
            prior_host_commitments_bytes: 0,
            temporary_staging_bytes: 0,
        }
    }

    /// Reads [`HostFacts`](crate::family::mem::HostFacts) on Linux, honoring
    /// `HostLedger::others_promised_bytes()` and recording prior intra-process commitments
    /// and upload staging bytes.
    #[cfg(any(test, target_os = "linux"))]
    #[cfg_attr(
        not(feature = "native-cuda"),
        allow(
            dead_code,
            reason = "Linux CUDA loaders read live host facts when planning spillover"
        )
    )]
    pub(crate) fn from_host_facts(
        label: &'static str,
        prior_host_commitments_bytes: u64,
        temporary_staging_bytes: u64,
    ) -> Result<Self, EngError> {
        let facts = crate::family::mem::HostFacts::read(label, label)?;
        Ok(Self {
            unreserved_host_bytes: facts.unreserved_budget(),
            host_headroom_bytes: crate::family::mem::HOST_HEADROOM_BYTES,
            prior_host_commitments_bytes,
            temporary_staging_bytes,
        })
    }

    /// Admits `additional_host_bytes` plus prior commitments, temporary host staging, and
    /// headroom against `unreserved_host_bytes`, returning remaining host slack.
    pub(crate) fn admit(&self, additional_host_bytes: u64) -> Result<u64, EngError> {
        let committed = self
            .prior_host_commitments_bytes
            .checked_add(additional_host_bytes)
            .ok_or_else(|| {
                EngError::MemoryPlan("cuda mapped experts: host memory demand overflows".into())
            })?;
        let peak_with_staging = committed
            .checked_add(self.temporary_staging_bytes)
            .ok_or_else(|| {
                EngError::MemoryPlan("cuda mapped experts: host staging demand overflows".into())
            })?;
        let needed = peak_with_staging
            .checked_add(self.host_headroom_bytes)
            .ok_or_else(|| {
                EngError::MemoryPlan("cuda mapped experts: host memory demand overflows".into())
            })?;
        if needed > self.unreserved_host_bytes {
            return Err(EngError::MemoryPlan(format!(
                "cuda mapped experts: need {needed} host bytes including {} headroom, {} staging, and {} prior commitments, have {}",
                self.host_headroom_bytes,
                self.temporary_staging_bytes,
                self.prior_host_commitments_bytes,
                self.unreserved_host_bytes,
            )));
        }
        Ok(self.unreserved_host_bytes - needed)
    }
}

/// Physical capacity and transition-peak breakdown matching Part C `ResourceLedger` accounting.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct PhysicalPlacementMetrics {
    pub(crate) device_backed_bytes: u64,
    pub(crate) host_mapped_bytes: u64,
    pub(crate) peak_device_bytes: u64,
    pub(crate) peak_host_bytes: u64,
    pub(crate) peak_unified_physical_bytes: Option<u64>,
}

impl PhysicalPlacementMetrics {
    /// Total logical GPU-accessible bytes across both device-resident and host-mapped tiers.
    pub(crate) const fn logical_bytes(&self) -> u64 {
        self.device_backed_bytes
            .saturating_add(self.host_mapped_bytes)
    }

    /// Classifies loaded GPU-accessible weight bytes by physical backing and memory topology.
    /// Integrated (`Unified`) systems refuse separate host-mapped spillover and record one
    /// combined physical DRAM figure without double-counting host and device views.
    pub(crate) fn for_loaded_weights(
        label: &'static str,
        device_backed_bytes: u64,
        host_mapped_bytes: u64,
        integrated: bool,
    ) -> Result<Self, EngError> {
        if integrated && host_mapped_bytes > 0 {
            return Err(EngError::MemoryPlan(format!(
                "{label}: integrated unified-memory device shares physical DRAM and cannot place {host_mapped_bytes} bytes in separate host-mapped memory"
            )));
        }
        let logical = device_backed_bytes
            .checked_add(host_mapped_bytes)
            .ok_or_else(|| {
                EngError::MemoryPlan(format!("{label}: loaded weight bytes overflow u64"))
            })?;
        if integrated {
            Ok(Self {
                device_backed_bytes,
                host_mapped_bytes: 0,
                peak_device_bytes: logical,
                peak_host_bytes: 0,
                peak_unified_physical_bytes: Some(logical),
            })
        } else {
            Ok(Self {
                device_backed_bytes,
                host_mapped_bytes,
                peak_device_bytes: device_backed_bytes,
                peak_host_bytes: host_mapped_bytes,
                peak_unified_physical_bytes: None,
            })
        }
    }
}

/// Planned host spillover and physical tier assignment for one logical model load.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct HostExpertSpillPlan {
    pub(crate) device_shortfall_bytes: u64,
    pub(crate) minimum_spill_bytes: u64,
    pub(crate) planned_host_bytes: u64,
    pub(crate) resident_device_bytes: u64,
    pub(crate) remaining_device_slack_bytes: u64,
    pub(crate) remaining_host_bytes: Option<u64>,
    pub(crate) spillable_routed_bytes: u64,
    pub(crate) routed_bytes: u64,
    pub(crate) non_routed_bytes: u64,
    pub(crate) mapped_candidates: Vec<bool>,
    pub(crate) metrics: PhysicalPlacementMetrics,
}

impl HostExpertSpillPlan {
    /// Physical residency tier assigned to candidate `index`.
    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "consumable by Part C virtualized placement callers inspecting per-candidate tier"
        )
    )]
    pub(crate) fn tier_of(&self, index: usize) -> Option<ResidencyTier> {
        self.mapped_candidates.get(index).map(|&mapped| {
            if mapped {
                ResidencyTier::HostMapped
            } else {
                ResidencyTier::DeviceResident
            }
        })
    }
}

/// Shared logical-to-physical resource placement contract beneath hierarchical virtualization.
pub(crate) trait LogicalResourcePlacer {
    fn plan_placement(
        &self,
        label: &str,
        summary: &RoutedWeightSummary,
        device: DevicePlacementBudget,
        host: HostPlacementBudget,
        explicit_override: Option<u64>,
    ) -> Result<HostExpertSpillPlan, EngError>;
}

/// Default whole-stack spillover placement policy implementing [`LogicalResourcePlacer`].
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct WholeStackSpillPlacer;

impl LogicalResourcePlacer for WholeStackSpillPlacer {
    fn plan_placement(
        &self,
        label: &str,
        summary: &RoutedWeightSummary,
        device: DevicePlacementBudget,
        host: HostPlacementBudget,
        explicit_override: Option<u64>,
    ) -> Result<HostExpertSpillPlan, EngError> {
        plan_routed_host_spill(label, summary, device, host, explicit_override)
    }
}

/// Plans host spillover for one routed-MoE device without touching any GPU APIs.
///
/// Honors physical topology (`Discrete` vs `Unified`), runtime reserves, outstanding
/// reservations, temporary staging allocations, whole-stack granularity via
/// [`select_whole_stack_spill`], and cumulative host headroom.
pub(crate) fn plan_routed_host_spill(
    label: &str,
    summary: &RoutedWeightSummary,
    device: DevicePlacementBudget,
    host: HostPlacementBudget,
    explicit_override: Option<u64>,
) -> Result<HostExpertSpillPlan, EngError> {
    let overflow = || {
        EngError::MemoryPlan(format!(
            "{label}: routed expert spillover byte budget overflows u64"
        ))
    };
    let resident_non_spillable = summary.resident_non_spillable_bytes()?;
    let routed_bytes = summary.routed_bytes()?;
    let total_device_weights = summary.total_device_bytes()?;

    if let PlacementTopology::Unified {
        working_set_ceiling_bytes,
    } = device.topology
    {
        if matches!(explicit_override, Some(v) if v > 0) {
            return Err(EngError::MemoryPlan(format!(
                "{label}: unified-memory device shares physical DRAM with host and cannot relieve VRAM by spilling {} routed bytes to host",
                explicit_override.unwrap_or(0),
            )));
        }
        let combined_staging = device
            .temporary_staging_bytes
            .checked_add(host.temporary_staging_bytes)
            .ok_or_else(overflow)?;
        let combined_reservations = device
            .outstanding_reservations_bytes
            .checked_add(host.prior_host_commitments_bytes)
            .ok_or_else(overflow)?;
        let unified_peak = total_device_weights
            .checked_add(device.device_reserve_bytes)
            .and_then(|v| v.checked_add(combined_reservations))
            .and_then(|v| v.checked_add(combined_staging))
            .ok_or_else(overflow)?;
        let accel_cap = device
            .free_device_bytes
            .min(working_set_ceiling_bytes.unwrap_or(u64::MAX));
        let host_effective_cap = host
            .unreserved_host_bytes
            .checked_sub(host.host_headroom_bytes)
            .ok_or_else(|| {
                EngError::MemoryPlan(format!(
                    "{label}: unified-memory host available ({} B) is below headroom ({} B)",
                    host.unreserved_host_bytes, host.host_headroom_bytes,
                ))
            })?;
        let unified_cap = accel_cap.min(host_effective_cap);
        if unified_peak > unified_cap {
            return Err(EngError::MemoryPlan(format!(
                "{label}: unified-memory physical DRAM peak {unified_peak} B (weights {total_device_weights} + reserve {} + reservations {combined_reservations} + staging {combined_staging}) exceeds shared capacity {unified_cap} B (accel {accel_cap}, host_net {host_effective_cap}); spilling to host shares the same physical DRAM",
                device.device_reserve_bytes,
            )));
        }
        return Ok(HostExpertSpillPlan {
            device_shortfall_bytes: 0,
            minimum_spill_bytes: 0,
            planned_host_bytes: 0,
            resident_device_bytes: total_device_weights,
            remaining_device_slack_bytes: unified_cap - unified_peak,
            remaining_host_bytes: Some(host_effective_cap - unified_peak),
            spillable_routed_bytes: summary.spillable_routed_bytes,
            routed_bytes,
            non_routed_bytes: summary.non_routed_bytes,
            mapped_candidates: vec![false; summary.candidates.len()],
            metrics: PhysicalPlacementMetrics {
                device_backed_bytes: total_device_weights,
                host_mapped_bytes: 0,
                peak_device_bytes: unified_peak,
                peak_host_bytes: 0,
                peak_unified_physical_bytes: Some(unified_peak),
            },
        });
    }

    let device_overhead = device
        .device_reserve_bytes
        .checked_add(device.outstanding_reservations_bytes)
        .and_then(|v| v.checked_add(device.temporary_staging_bytes))
        .ok_or_else(overflow)?;
    let total_demand = total_device_weights
        .checked_add(device_overhead)
        .ok_or_else(overflow)?;
    let min_device_demand = resident_non_spillable
        .checked_add(device_overhead)
        .ok_or_else(overflow)?;
    let device_shortfall_bytes = total_demand.saturating_sub(device.free_device_bytes);

    let minimum_spill_bytes = match explicit_override {
        Some(0) => {
            if device_shortfall_bytes > 0 {
                return Err(EngError::MemoryPlan(format!(
                    "{label}: insufficient device capacity (free {} B < weights {total_device_weights} B + overhead {device_overhead} B, short {device_shortfall_bytes} B) and explicit override disabled host spillover",
                    device.free_device_bytes,
                )));
            }
            0
        }
        Some(explicit) => {
            if min_device_demand > device.free_device_bytes {
                return Err(EngError::MemoryPlan(format!(
                    "{label}: non-spillable weights ({resident_non_spillable} B) + overhead ({device_overhead} B) exceed free device memory ({} B)",
                    device.free_device_bytes,
                )));
            }
            device_shortfall_bytes.max(explicit)
        }
        None => {
            if device_shortfall_bytes == 0 {
                0
            } else {
                if min_device_demand > device.free_device_bytes {
                    return Err(EngError::MemoryPlan(format!(
                        "{label}: insufficient device capacity even after spilling all {} B routed experts (non-spillable {resident_non_spillable} B + overhead {device_overhead} B > free {} B)",
                        summary.spillable_routed_bytes, device.free_device_bytes,
                    )));
                }
                device_shortfall_bytes
            }
        }
    };

    if minimum_spill_bytes == 0 {
        let remaining_host_bytes = if host.temporary_staging_bytes > 0 {
            Some(host.admit(0)?)
        } else {
            None
        };
        let peak_host = host
            .prior_host_commitments_bytes
            .checked_add(host.temporary_staging_bytes)
            .ok_or_else(overflow)?;
        return Ok(HostExpertSpillPlan {
            device_shortfall_bytes,
            minimum_spill_bytes: 0,
            planned_host_bytes: 0,
            resident_device_bytes: total_device_weights,
            remaining_device_slack_bytes: device.free_device_bytes - total_demand,
            remaining_host_bytes,
            spillable_routed_bytes: summary.spillable_routed_bytes,
            routed_bytes,
            non_routed_bytes: summary.non_routed_bytes,
            mapped_candidates: vec![false; summary.candidates.len()],
            metrics: PhysicalPlacementMetrics {
                device_backed_bytes: total_device_weights,
                host_mapped_bytes: 0,
                peak_device_bytes: total_demand,
                peak_host_bytes: peak_host,
                peak_unified_physical_bytes: None,
            },
        });
    }

    let (mapped_candidates, planned_host_bytes) =
        select_whole_stack_spill(&summary.candidates, minimum_spill_bytes)?;
    let resident_device_bytes = total_device_weights
        .checked_sub(planned_host_bytes)
        .ok_or_else(overflow)?;
    let resident_demand = resident_device_bytes
        .checked_add(device_overhead)
        .ok_or_else(overflow)?;
    if resident_demand > device.free_device_bytes {
        return Err(EngError::MemoryPlan(format!(
            "{label}: resident demand after spilling ({resident_demand} B) exceeds free device memory ({} B)",
            device.free_device_bytes,
        )));
    }
    let remaining_host = host.admit(planned_host_bytes)?;
    let peak_host = host
        .prior_host_commitments_bytes
        .checked_add(planned_host_bytes)
        .and_then(|v| v.checked_add(host.temporary_staging_bytes))
        .ok_or_else(overflow)?;

    Ok(HostExpertSpillPlan {
        device_shortfall_bytes,
        minimum_spill_bytes,
        planned_host_bytes,
        resident_device_bytes,
        remaining_device_slack_bytes: device.free_device_bytes - resident_demand,
        remaining_host_bytes: Some(remaining_host),
        spillable_routed_bytes: summary.spillable_routed_bytes,
        routed_bytes,
        non_routed_bytes: summary.non_routed_bytes,
        mapped_candidates,
        metrics: PhysicalPlacementMetrics {
            device_backed_bytes: resident_device_bytes,
            host_mapped_bytes: planned_host_bytes,
            peak_device_bytes: resident_demand,
            peak_host_bytes: peak_host,
            peak_unified_physical_bytes: None,
        },
    })
}

/// One card's spillover request inside a heterogeneous multi-device placement.
#[derive(Clone, Debug)]
pub(crate) struct CardSpillRequest<'a> {
    pub(crate) label: String,
    pub(crate) summary: &'a RoutedWeightSummary,
    pub(crate) device: DevicePlacementBudget,
    pub(crate) explicit_override: Option<u64>,
}

/// Cumulative spillover plan across multiple (potentially heterogeneous) devices.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct HeterogeneousSpillPlan {
    pub(crate) cards: Vec<HostExpertSpillPlan>,
    pub(crate) total_host_expert_bytes: u64,
    pub(crate) remaining_host_bytes: Option<u64>,
}

/// Plans cumulative host spillover across multiple cards sharing one host budget.
pub(crate) fn plan_heterogeneous_routed_host_spill(
    requests: &[CardSpillRequest<'_>],
    host: HostPlacementBudget,
) -> Result<HeterogeneousSpillPlan, EngError> {
    let placer = WholeStackSpillPlacer;
    let mut running_host = host;
    let mut cards = Vec::with_capacity(requests.len());
    let mut total_host_expert_bytes = 0u64;
    let mut remaining_host_bytes = None;

    for req in requests {
        let plan = placer.plan_placement(
            &req.label,
            req.summary,
            req.device,
            running_host,
            req.explicit_override,
        )?;
        let physical_host_delta = match req.device.topology {
            PlacementTopology::Discrete => plan.planned_host_bytes,
            // Unified card weights sit directly in shared physical host/device DRAM.
            PlacementTopology::Unified { .. } => plan.resident_device_bytes,
        };
        if plan.planned_host_bytes > 0 {
            total_host_expert_bytes = total_host_expert_bytes
                .checked_add(plan.planned_host_bytes)
                .ok_or_else(|| {
                    EngError::MemoryPlan(format!(
                        "{}: cumulative multi-device host spillover overflows u64",
                        req.label
                    ))
                })?;
        }
        if physical_host_delta > 0 {
            running_host.prior_host_commitments_bytes = running_host
                .prior_host_commitments_bytes
                .checked_add(physical_host_delta)
                .ok_or_else(|| {
                    EngError::MemoryPlan(format!(
                        "{}: prior host commitments overflow u64",
                        req.label
                    ))
                })?;
        }
        if plan.remaining_host_bytes.is_some() {
            remaining_host_bytes = plan.remaining_host_bytes;
        }
        cards.push(plan);
    }

    Ok(HeterogeneousSpillPlan {
        cards,
        total_host_expert_bytes,
        remaining_host_bytes,
    })
}

/// Computes an overflow-checked device reserve budget: `base_bytes + kv_per_cell * target_cells`.
pub(crate) fn kv_device_reserve(
    label: &str,
    base_bytes: u64,
    kv_per_cell: u64,
    target_cells: u64,
) -> Result<u64, EngError> {
    let kv_bytes = kv_per_cell
        .checked_mul(target_cells)
        .ok_or_else(|| EngError::MemoryPlan(format!("{label}: kv reserve budget overflows u64")))?;
    base_bytes.checked_add(kv_bytes).ok_or_else(|| {
        EngError::MemoryPlan(format!(
            "{label}: total device reserve budget overflows u64"
        ))
    })
}

/// Base non-full-KV startup reserve (keep_free + device headroom + sliding-window rings).
#[cfg_attr(
    not(any(
        test,
        all(feature = "native-cuda", target_os = "linux"),
        all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
    )),
    allow(
        dead_code,
        reason = "SWA+full KV base reserve shared by CUDA/Metal loaders and host admission tests"
    )
)]
pub(crate) fn swa_kv_base_reserve(
    keep_free: u64,
    swa_layers: usize,
    sliding_window: usize,
    slack: usize,
    heads_kv: usize,
    head_dim: usize,
) -> u64 {
    let dev = crate::family::mem::DEVICE;
    let swa_bytes = (swa_layers as u64)
        .saturating_mul(sliding_window.saturating_add(slack) as u64)
        .saturating_mul((2 * heads_kv * head_dim * 2) as u64);
    keep_free + dev.load_headroom + dev.load_unplanned + dev.uncertainty_band + swa_bytes
}

/// Full startup device KV reserve for sliding-window + global-attention models (e.g. Muse Glimmer).
#[cfg_attr(
    not(any(
        test,
        all(feature = "native-cuda", target_os = "linux"),
        all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
    )),
    allow(
        dead_code,
        reason = "SWA+full KV reserve shared by CUDA/Metal loaders and host tests"
    )
)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn swa_kv_device_reserve(
    label: &str,
    keep_free: u64,
    swa_layers: usize,
    sliding_window: usize,
    slack: usize,
    heads_kv: usize,
    head_dim: usize,
    kv_per_cell: u64,
    target_cells: u64,
) -> Result<u64, EngError> {
    let base = swa_kv_base_reserve(
        keep_free,
        swa_layers,
        sliding_window,
        slack,
        heads_kv,
        head_dim,
    );
    kv_device_reserve(label, base, kv_per_cell, target_cells)
}

/// Returns whether CUDA routed loading should switch to direct-to-compacted startup.
///
/// Full-fit checkpoints and models without routed layers stay on the dense loader. On overflow,
/// non-spillable routed formats or an explicit eviction override select direct compaction.
#[cfg_attr(
    not(any(test, all(feature = "native-cuda", target_os = "linux"))),
    allow(
        dead_code,
        reason = "called by CUDA direct-compacted opener in expert_store"
    )
)]
pub(crate) fn should_use_direct_compacted_store(
    free_bytes: u64,
    reserve_bytes: u64,
    non_routed_bytes: u64,
    routed_total_bytes: u64,
    has_non_spillable_routed: bool,
    force_evict: bool,
) -> bool {
    if routed_total_bytes == 0 {
        return false;
    }
    let full_need = non_routed_bytes
        .saturating_add(routed_total_bytes)
        .saturating_add(reserve_bytes);
    if full_need <= free_bytes {
        return false;
    }
    has_non_spillable_routed || force_evict
}

/// Computes `(non_routed_reserve, dense_routing_reserve)` for routed startup.
///
/// The dense host-spill fallback enforces the same routing reserve as `plan_device_routed_spill`
/// and never drops below `keep_free + override_bytes`.
#[cfg_attr(
    not(any(test, all(feature = "native-cuda", target_os = "linux"))),
    allow(
        dead_code,
        reason = "called by CUDA direct-compacted opener in expert_store"
    )
)]
pub(crate) fn direct_compacted_routing_reserves(
    keep_free: u64,
    override_bytes: u64,
    step_floor_reserve_bytes: u64,
    staging_reserve_bytes: u64,
) -> (u64, u64) {
    let reserve = keep_free.saturating_add(override_bytes);
    let routing_reserve = step_floor_reserve_bytes
        .saturating_add(override_bytes)
        .saturating_add(staging_reserve_bytes)
        .max(reserve);
    (reserve, routing_reserve)
}

/// Computes the minimum VRAM reserve kept free during direct-to-compacted expert startup.
#[cfg_attr(
    not(any(test, all(feature = "native-cuda", target_os = "linux"))),
    allow(
        dead_code,
        reason = "called by CUDA direct-compacted opener in expert_store"
    )
)]
pub(crate) fn direct_compacted_step_reserve_bytes(
    keep_free: u64,
    staging_reserve_bytes: u64,
    fixed_state_bytes: u64,
    kv_bytes_per_position: u64,
    floor_rows: usize,
    workspace_floor_bytes: u64,
) -> u64 {
    let kv_floor = kv_bytes_per_position.saturating_mul(floor_rows as u64);
    keep_free
        .saturating_add(staging_reserve_bytes)
        .saturating_add(fixed_state_bytes)
        .saturating_add(kv_floor)
        .saturating_add(workspace_floor_bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1 << 30;
    const MIB: u64 = 1 << 20;

    fn discrete(free_device_bytes: u64, device_reserve_bytes: u64) -> DevicePlacementBudget {
        DevicePlacementBudget {
            free_device_bytes,
            device_reserve_bytes,
            outstanding_reservations_bytes: 0,
            temporary_staging_bytes: 0,
            topology: PlacementTopology::Discrete,
        }
    }

    fn summary_from_stacks(non_routed: u64, stack_sizes: &[u64]) -> RoutedWeightSummary {
        let mut entries = vec![(RoutedWeightRole::NonRouted, non_routed)];
        for &sz in stack_sizes {
            entries.push((RoutedWeightRole::RoutedSpillable, sz));
        }
        RoutedWeightSummary::from_entries(entries).expect("valid summary")
    }

    #[test]
    fn whole_stack_selection_matches_discrete_overshoot_and_refuses_overflow() {
        let choices = [
            (false, 100),
            (true, 40),
            (false, 50),
            (true, 30),
            (true, 20),
        ];
        assert_eq!(
            select_whole_stack_spill(&choices, 0).unwrap(),
            (vec![false; 5], 0)
        );
        assert_eq!(
            select_whole_stack_spill(&choices, 45).unwrap(),
            (vec![false, false, false, true, true], 50)
        );
        assert_eq!(
            select_whole_stack_spill(&choices, 90).unwrap(),
            (vec![false, true, false, true, true], 90)
        );
        assert!(select_whole_stack_spill(&choices, 91).is_err());
        assert!(select_whole_stack_spill(&[(true, u64::MAX), (true, 1)], u64::MAX).is_err());
    }

    #[test]
    fn fits_on_device_leaves_zero_host_spill_even_with_zero_host_budget() {
        let summary = summary_from_stacks(4 * GIB, &[4 * GIB, 4 * GIB]);
        let plan = WholeStackSpillPlacer
            .plan_placement(
                "flint",
                &summary,
                discrete(14 * GIB, 2 * GIB),
                HostPlacementBudget::with_headroom(0, GIB),
                None,
            )
            .unwrap();
        assert_eq!(plan.device_shortfall_bytes, 0);
        assert_eq!(plan.planned_host_bytes, 0);
        assert_eq!(plan.resident_device_bytes, 12 * GIB);
        assert_eq!(plan.remaining_device_slack_bytes, 0);
        assert_eq!(plan.remaining_host_bytes, None);
        assert!(plan.mapped_candidates.iter().all(|&m| !m));
        assert_eq!(plan.tier_of(0), Some(ResidencyTier::DeviceResident));
    }

    #[test]
    fn constrained_device_spills_minimum_discrete_stacks_and_charges_staging_and_reservations() {
        let summary = summary_from_stacks(5 * GIB, &[3 * GIB, 3 * GIB, 3 * GIB, 3 * GIB]);
        // 17 GiB weights + 1 GiB reserve + 1 GiB outstanding reservation + 1 GiB dev staging = 20 GiB demand.
        // Against 15 GiB free => shortfall 5 GiB => spills 2x3 GiB = 6 GiB to host.
        let plan = plan_routed_host_spill(
            "flint",
            &summary,
            DevicePlacementBudget {
                free_device_bytes: 15 * GIB,
                device_reserve_bytes: GIB,
                outstanding_reservations_bytes: GIB,
                temporary_staging_bytes: GIB,
                topology: PlacementTopology::Discrete,
            },
            HostPlacementBudget {
                unreserved_host_bytes: 16 * GIB,
                host_headroom_bytes: GIB,
                prior_host_commitments_bytes: 2 * GIB,
                temporary_staging_bytes: 512 * MIB,
            },
            None,
        )
        .unwrap();
        assert_eq!(plan.device_shortfall_bytes, 5 * GIB);
        assert_eq!(plan.minimum_spill_bytes, 5 * GIB);
        assert_eq!(plan.planned_host_bytes, 6 * GIB);
        assert_eq!(plan.resident_device_bytes, 11 * GIB);
        assert_eq!(plan.remaining_device_slack_bytes, GIB);
        // Host available = 16 GiB - (2 GiB prior + 6 GiB spill + 512 MiB staging + 1 GiB headroom) = 6.5 GiB.
        assert_eq!(plan.remaining_host_bytes, Some(6 * GIB + 512 * MIB));
        assert_eq!(
            plan.mapped_candidates,
            vec![false, false, false, true, true]
        );
        assert_eq!(plan.tier_of(3), Some(ResidencyTier::HostMapped));
        assert_eq!(plan.metrics.peak_host_bytes, 8 * GIB + 512 * MIB);
        assert_eq!(plan.metrics.peak_device_bytes, 14 * GIB);
    }

    #[test]
    fn temporary_host_staging_even_without_spill_is_enforced_when_nonzero() {
        let summary = summary_from_stacks(4 * GIB, &[4 * GIB]);
        let refused = plan_routed_host_spill(
            "staging-tight",
            &summary,
            discrete(12 * GIB, 2 * GIB),
            HostPlacementBudget {
                unreserved_host_bytes: GIB + 64 * MIB,
                host_headroom_bytes: GIB,
                prior_host_commitments_bytes: 0,
                temporary_staging_bytes: 128 * MIB,
            },
            None,
        )
        .unwrap_err();
        assert!(matches!(refused, EngError::MemoryPlan(_)), "{refused:?}");
    }

    #[test]
    fn insufficient_device_and_host_capacity_fail_closed() {
        let summary = summary_from_stacks(10 * GIB, &[4 * GIB, 4 * GIB]);
        let err = plan_routed_host_spill(
            "raon1",
            &summary,
            discrete(11 * GIB, 2 * GIB),
            HostPlacementBudget::with_headroom(64 * GIB, GIB),
            None,
        )
        .unwrap_err();
        assert!(matches!(err, EngError::MemoryPlan(_)), "{err:?}");

        let non_spillable = RoutedWeightSummary::from_entries([
            (RoutedWeightRole::NonRouted, 4 * GIB),
            (RoutedWeightRole::RoutedNonSpillable, 12 * GIB),
        ])
        .unwrap();
        let err = plan_routed_host_spill(
            "minicpm5",
            &non_spillable,
            discrete(10 * GIB, 2 * GIB),
            HostPlacementBudget::with_headroom(64 * GIB, GIB),
            None,
        )
        .unwrap_err();
        assert!(matches!(err, EngError::MemoryPlan(_)), "{err:?}");

        let summary = summary_from_stacks(4 * GIB, &[6 * GIB, 6 * GIB]);
        let err = plan_routed_host_spill(
            "flint",
            &summary,
            discrete(12 * GIB, 2 * GIB),
            HostPlacementBudget {
                unreserved_host_bytes: 10 * GIB,
                host_headroom_bytes: GIB,
                prior_host_commitments_bytes: 4 * GIB,
                temporary_staging_bytes: 0,
            },
            None,
        )
        .unwrap_err();
        assert!(matches!(err, EngError::MemoryPlan(_)), "{err:?}");

        let err = plan_routed_host_spill(
            "qwen",
            &summary,
            discrete(12 * GIB, 2 * GIB),
            HostPlacementBudget::with_headroom(64 * GIB, GIB),
            Some(0),
        )
        .unwrap_err();
        assert!(matches!(err, EngError::MemoryPlan(_)), "{err:?}");
    }

    #[test]
    fn arithmetic_overflow_rejects_cleanly() {
        assert!(matches!(
            RoutedWeightSummary::from_entries([
                (RoutedWeightRole::NonRouted, u64::MAX),
                (RoutedWeightRole::NonRouted, 1),
            ]),
            Err(EngError::MemoryPlan(_))
        ));

        let summary = summary_from_stacks(4 * GIB, &[4 * GIB]);
        let overflow_reserve = plan_routed_host_spill(
            "flint",
            &summary,
            discrete(u64::MAX, u64::MAX - 2 * GIB),
            HostPlacementBudget::with_headroom(u64::MAX, GIB),
            None,
        )
        .unwrap_err();
        assert!(matches!(overflow_reserve, EngError::MemoryPlan(_)));

        let overflow_host = plan_routed_host_spill(
            "flint",
            &summary,
            discrete(6 * GIB, 2 * GIB),
            HostPlacementBudget {
                unreserved_host_bytes: u64::MAX,
                host_headroom_bytes: GIB,
                prior_host_commitments_bytes: u64::MAX - MIB,
                temporary_staging_bytes: 0,
            },
            None,
        )
        .unwrap_err();
        assert!(matches!(overflow_host, EngError::MemoryPlan(_)));
    }

    #[test]
    fn unified_memory_treats_host_and_device_as_one_physical_pool() {
        let summary = summary_from_stacks(4 * GIB, &[4 * GIB, 4 * GIB]);
        // 12 GiB weights + 1 GiB reserve + 512 MiB outstanding + 128 MiB host staging = 13.625 GiB.
        // Unified pool: min(16 GiB accel, 16 GiB - 1 GiB headroom = 15 GiB) -> fits.
        let uma_fit = plan_routed_host_spill(
            "xavier",
            &summary,
            DevicePlacementBudget {
                free_device_bytes: 16 * GIB,
                device_reserve_bytes: GIB,
                outstanding_reservations_bytes: 512 * MIB,
                temporary_staging_bytes: 0,
                topology: PlacementTopology::Unified {
                    working_set_ceiling_bytes: None,
                },
            },
            HostPlacementBudget {
                unreserved_host_bytes: 16 * GIB,
                host_headroom_bytes: GIB,
                prior_host_commitments_bytes: 0,
                temporary_staging_bytes: 128 * MIB,
            },
            None,
        )
        .unwrap();
        assert_eq!(uma_fit.planned_host_bytes, 0);
        assert_eq!(
            uma_fit.metrics.peak_unified_physical_bytes,
            Some(13 * GIB + 640 * MIB)
        );

        // Even though cuda free shows 16 GiB, if unreserved host is only 12 GiB due to OS/ledger
        // pressure, unified topology refuses because host RAM is NOT an independent pool!
        let uma_host_tight = plan_routed_host_spill(
            "xavier",
            &summary,
            DevicePlacementBudget {
                free_device_bytes: 16 * GIB,
                device_reserve_bytes: 2 * GIB,
                outstanding_reservations_bytes: 0,
                temporary_staging_bytes: 0,
                topology: PlacementTopology::Unified {
                    working_set_ceiling_bytes: None,
                },
            },
            HostPlacementBudget::with_headroom(12 * GIB, GIB),
            None,
        )
        .unwrap_err();
        assert!(
            matches!(uma_host_tight, EngError::MemoryPlan(_)),
            "{uma_host_tight:?}"
        );

        // Short device capacity on unified memory cannot spill to host RAM.
        let uma_short = plan_routed_host_spill(
            "xavier",
            &summary,
            DevicePlacementBudget {
                free_device_bytes: 10 * GIB,
                device_reserve_bytes: 2 * GIB,
                outstanding_reservations_bytes: 0,
                temporary_staging_bytes: 0,
                topology: PlacementTopology::Unified {
                    working_set_ceiling_bytes: None,
                },
            },
            HostPlacementBudget::with_headroom(16 * GIB, GIB),
            None,
        )
        .unwrap_err();
        assert!(
            matches!(uma_short, EngError::MemoryPlan(_)),
            "{uma_short:?}"
        );

        let uma_explicit = plan_routed_host_spill(
            "xavier",
            &summary,
            DevicePlacementBudget {
                free_device_bytes: 16 * GIB,
                device_reserve_bytes: 2 * GIB,
                outstanding_reservations_bytes: 0,
                temporary_staging_bytes: 0,
                topology: PlacementTopology::Unified {
                    working_set_ceiling_bytes: Some(15 * GIB),
                },
            },
            HostPlacementBudget::with_headroom(16 * GIB, GIB),
            Some(GIB),
        )
        .unwrap_err();
        assert!(
            matches!(uma_explicit, EngError::MemoryPlan(_)),
            "{uma_explicit:?}"
        );
    }

    #[test]
    fn heterogeneous_multi_device_placement_tracks_cumulative_host_and_device_limits() {
        let card0 = summary_from_stacks(6 * GIB, &[5 * GIB, 5 * GIB]);
        let card1 = summary_from_stacks(3 * GIB, &[4 * GIB, 4 * GIB]);

        let plan = plan_heterogeneous_routed_host_spill(
            &[
                CardSpillRequest {
                    label: "card0".into(),
                    summary: &card0,
                    device: discrete(20 * GIB, 2 * GIB),
                    explicit_override: None,
                },
                CardSpillRequest {
                    label: "card1".into(),
                    summary: &card1,
                    device: DevicePlacementBudget {
                        free_device_bytes: 10 * GIB,
                        device_reserve_bytes: 2 * GIB,
                        outstanding_reservations_bytes: GIB,
                        temporary_staging_bytes: 0,
                        topology: PlacementTopology::Discrete,
                    },
                    explicit_override: None,
                },
            ],
            HostPlacementBudget {
                unreserved_host_bytes: 12 * GIB,
                host_headroom_bytes: GIB,
                prior_host_commitments_bytes: 2 * GIB,
                temporary_staging_bytes: 128 * MIB,
            },
        )
        .unwrap();
        assert_eq!(plan.cards[0].planned_host_bytes, 0);
        assert_eq!(plan.cards[1].planned_host_bytes, 4 * GIB);
        assert_eq!(plan.total_host_expert_bytes, 4 * GIB);
        assert_eq!(plan.remaining_host_bytes, Some(5 * GIB - 128 * MIB));

        // Both cards spilling cumulatively exhaust a 9 GiB host budget once headroom is added.
        let exhausted = plan_heterogeneous_routed_host_spill(
            &[
                CardSpillRequest {
                    label: "card0".into(),
                    summary: &card0,
                    device: discrete(14 * GIB, 2 * GIB),
                    explicit_override: None,
                },
                CardSpillRequest {
                    label: "card1".into(),
                    summary: &card1,
                    device: discrete(9 * GIB, 2 * GIB),
                    explicit_override: None,
                },
            ],
            HostPlacementBudget::with_headroom(9 * GIB, GIB),
        )
        .unwrap_err();
        assert!(
            matches!(exhausted, EngError::MemoryPlan(_)),
            "{exhausted:?}"
        );
    }

    #[test]
    fn parse_host_expert_bytes_override_is_strict() {
        assert_eq!(parse_host_expert_bytes_override("V", None).unwrap(), None);
        assert_eq!(
            parse_host_expert_bytes_override("V", Some(OsStr::new("  "))).unwrap(),
            None
        );
        assert_eq!(
            parse_host_expert_bytes_override("V", Some(OsStr::new(" 4096 "))).unwrap(),
            Some(4096)
        );
        assert_eq!(
            parse_host_expert_bytes_override("V", Some(OsStr::new("0"))).unwrap(),
            Some(0)
        );
        assert!(parse_host_expert_bytes_override("V", Some(OsStr::new("-1"))).is_err());
        assert!(parse_host_expert_bytes_override("V", Some(OsStr::new("4GiB"))).is_err());
        assert!(parse_strict_host_expert_bytes_override("V", OsStr::new("")).is_err());
        assert_eq!(
            parse_strict_host_expert_bytes_override("V", OsStr::new("2048")).unwrap(),
            2048
        );
    }

    #[test]
    fn resolve_host_expert_bytes_override_enforces_precedence_and_deprecation() {
        let vars = ["FIFI_HOST_EXPERT_BYTES", "FIFI_OLD_HOST_EXPERT_BYTES"];
        let lookup = |entries: &[(&str, &str)]| {
            let map: std::collections::HashMap<String, std::ffi::OsString> = entries
                .iter()
                .map(|(k, v)| ((*k).to_string(), std::ffi::OsString::from(v)))
                .collect();
            move |name: &str| map.get(name).cloned()
        };
        assert_eq!(
            resolve_host_expert_bytes_override(&vars, lookup(&[])).unwrap(),
            (None, None)
        );
        assert_eq!(
            resolve_host_expert_bytes_override(&vars, lookup(&[("FIFI_HOST_EXPERT_BYTES", "0")]))
                .unwrap(),
            (Some(0), None)
        );
        let (val, warn) = resolve_host_expert_bytes_override(
            &vars,
            lookup(&[
                ("FIFI_HOST_EXPERT_BYTES", "1024"),
                ("FIFI_OLD_HOST_EXPERT_BYTES", "2048"),
            ]),
        )
        .unwrap();
        assert_eq!(val, Some(1024));
        let warn = warn.expect("deprecation warning when both are set");
        assert!(warn.contains("FIFI_OLD_HOST_EXPERT_BYTES") && warn.contains("ignored"));
        let (val, warn) = resolve_host_expert_bytes_override(
            &vars,
            lookup(&[("FIFI_OLD_HOST_EXPERT_BYTES", "4096")]),
        )
        .unwrap();
        assert_eq!(val, Some(4096));
        let warn = warn.expect("deprecation warning for alias fallback");
        assert!(
            warn.contains("FIFI_OLD_HOST_EXPERT_BYTES")
                && warn.contains("FIFI_HOST_EXPERT_BYTES")
                && warn.contains("deprecated")
        );
        assert!(
            resolve_host_expert_bytes_override(
                &vars,
                lookup(&[("FIFI_OLD_HOST_EXPERT_BYTES", "bad")])
            )
            .is_err()
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn from_host_facts_honors_headroom_and_prior_commitments() {
        let host = HostPlacementBudget::from_host_facts("test-host", 2 * GIB, 128 * MIB).unwrap();
        assert_eq!(host.prior_host_commitments_bytes, 2 * GIB);
        assert_eq!(host.temporary_staging_bytes, 128 * MIB);
        assert_eq!(
            host.host_headroom_bytes,
            crate::family::mem::HOST_HEADROOM_BYTES
        );
        assert!(host.unreserved_host_bytes > 0);
        // Any spill >= unreserved_host_bytes must fail closed once headroom/prior/staging are added.
        assert!(matches!(
            host.admit(host.unreserved_host_bytes),
            Err(EngError::MemoryPlan(_))
        ));
    }

    #[test]
    fn loaded_weight_physical_metrics_separate_backing_and_unified_pool() {
        let discrete =
            PhysicalPlacementMetrics::for_loaded_weights("test-discrete", 14 * GIB, 6 * GIB, false)
                .expect("discrete breakdown");
        assert_eq!(discrete.logical_bytes(), 20 * GIB);
        assert_eq!(discrete.device_backed_bytes, 14 * GIB);
        assert_eq!(discrete.host_mapped_bytes, 6 * GIB);
        assert_eq!(discrete.peak_device_bytes, 14 * GIB);
        assert_eq!(discrete.peak_host_bytes, 6 * GIB);
        assert_eq!(discrete.peak_unified_physical_bytes, None);

        let unified =
            PhysicalPlacementMetrics::for_loaded_weights("test-unified", 14 * GIB, 0, true)
                .expect("unified breakdown");
        assert_eq!(unified.logical_bytes(), 14 * GIB);
        assert_eq!(unified.device_backed_bytes, 14 * GIB);
        assert_eq!(unified.host_mapped_bytes, 0);
        assert_eq!(unified.peak_host_bytes, 0);
        assert_eq!(unified.peak_unified_physical_bytes, Some(14 * GIB));

        let unified_spill =
            PhysicalPlacementMetrics::for_loaded_weights("test-unified", 14 * GIB, 1, true);
        assert!(matches!(unified_spill, Err(EngError::MemoryPlan(_))));
    }

    #[test]
    fn direct_compacted_store_routing_and_reserve_cover_overflow_and_fit() {
        assert!(!should_use_direct_compacted_store(
            24 * GIB,
            2 * GIB,
            4 * GIB,
            10 * GIB,
            true,
            true,
        ));
        assert!(!should_use_direct_compacted_store(
            24 * GIB,
            2 * GIB,
            4 * GIB,
            0,
            true,
            true,
        ));
        assert!(should_use_direct_compacted_store(
            22 * GIB,
            2 * GIB,
            4 * GIB,
            47 * GIB,
            true,
            false,
        ));
        assert!(!should_use_direct_compacted_store(
            22 * GIB,
            2 * GIB,
            4 * GIB,
            47 * GIB,
            false,
            false,
        ));
        assert!(should_use_direct_compacted_store(
            22 * GIB,
            2 * GIB,
            4 * GIB,
            47 * GIB,
            false,
            true,
        ));
        let reserve = direct_compacted_step_reserve_bytes(
            1_610_612_736,
            64 * MIB,
            64 * MIB,
            12_288,
            512,
            336_537_600,
        );
        assert_eq!(reserve, 2_087_659_520);
        let sat = direct_compacted_step_reserve_bytes(u64::MAX, 1, 1, u64::MAX, 4, 1);
        assert_eq!(sat, u64::MAX);
    }

    #[test]
    fn direct_compacted_routing_reserves_keep_step_floor_and_keep_free() {
        let (reserve, routing) =
            direct_compacted_routing_reserves(1024 * MIB, 256 * MIB, 2048 * MIB, 512 * MIB);
        assert_eq!(reserve, 1280 * MIB);
        assert_eq!(routing, 2816 * MIB);

        let (reserve_hi, routing_hi) =
            direct_compacted_routing_reserves(4096 * MIB, 128 * MIB, 1024 * MIB, 256 * MIB);
        assert_eq!(reserve_hi, 4224 * MIB);
        assert_eq!(routing_hi, 4224 * MIB);

        let (sat_res, sat_routing) = direct_compacted_routing_reserves(u64::MAX, 1, u64::MAX, 1);
        assert_eq!(sat_res, u64::MAX);
        assert_eq!(sat_routing, u64::MAX);
    }
}
