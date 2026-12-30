//! Startup working-set budget for an opted-in Apple Silicon model.

use std::fmt;

use crate::{
    EngError,
    family::{device_budget::DeviceReserve, mem::MacMemory},
};
#[cfg(all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64"))]
const AUTO_BUDGET: &str = "FIFI_MLX_AUTO_BUDGET";

/// Family reserves leave this much room for memory outside their tensor estimates.
#[cfg(any(
    test,
    all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64")
))]
pub(crate) const PRESSURE_MARGIN: u64 = crate::family::mem::DEVICE.unified_pressure_margin;

/// Downward-only limit for disposable host cache entries. Staging, KV and
/// other startup reservations are already deducted from `admitted_bytes`.
#[cfg(all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64"))]
pub(crate) struct PressureRetention {
    admitted_bytes: usize,
}

#[cfg(all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64"))]
impl PressureRetention {
    pub(crate) fn start_if_enabled(admitted_bytes: usize) -> Option<Self> {
        if admitted_bytes == 0
            || !std::env::var_os("FIFI_MLX_ADAPT_EXPERT_CACHE").is_some_and(|value| value == "1")
        {
            return None;
        }
        if !crate::kernels::mlx::native::start_memory_pressure() {
            eprintln!("Metal memory pressure observer unavailable; retaining startup cache limit");
            return None;
        }
        Some(Self { admitted_bytes })
    }

    pub(crate) fn poll(&self) -> (u32, usize) {
        let severity = crate::kernels::mlx::native::memory_pressure();
        (severity, pressure_limit(self.admitted_bytes, severity))
    }
}

#[cfg(any(
    test,
    all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64")
))]
fn pressure_limit(admitted_bytes: usize, severity: u32) -> usize {
    match severity {
        0 => admitted_bytes,
        1 => admitted_bytes / 2,
        _ => 0,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DeviceBudget {
    recommended: u64,
    ceiling: Option<u64>,
}

impl DeviceBudget {
    pub(crate) fn new(bytes: u64) -> Result<Self, EngError> {
        if bytes == 0 {
            return Err(EngError::MemoryPlan(
                "Metal did not report a recommended working set".into(),
            ));
        }
        Ok(Self {
            recommended: bytes,
            ceiling: None,
        })
    }

    #[cfg(any(
        test,
        all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64")
    ))]
    /// The budget of `memory`, the one value the plan and the load both read. Metal reports the
    /// working set and the ceiling field holds the rest of the rule (`MacMemory::budget`).
    pub(crate) fn from_memory(memory: MacMemory) -> Result<Self, EngError> {
        let device = Self::new(memory.metal_bytes.unwrap_or(0))?;
        Ok(Self {
            ceiling: Some(memory.budget()),
            ..device
        })
    }

    /// The budget of a start that opted in (`FIFI_MLX_AUTO_BUDGET=1` or a ceiling variable).
    #[cfg(all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64"))]
    pub(crate) fn detect() -> Result<Option<Self>, EngError> {
        Self::detect_with_default(false)
    }

    /// Same budget, with a family-supplied default for the opt-in flag. Inkling text serving turns
    /// automatic sizing on, except with `FIFI_MLX_AUTO_BUDGET=0` set by the operator.
    #[cfg(all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64"))]
    pub(crate) fn detect_with_default(auto_default: bool) -> Result<Option<Self>, EngError> {
        if !enabled_with_default(auto_default) {
            return Ok(None);
        }
        crate::family::mem::ceiling_from_env()?;
        let memory = crate::family::mem::mac_memory().ok_or_else(|| {
            EngError::MemoryPlan("the unified memory of this host is unknown".into())
        })?;
        Self::from_memory(memory).map(Some)
    }

    /// The budget of a start that sets none and whose resident model does not fit the host memory.
    /// Returns the host budget, which makes the family choose by fit (streaming its routed experts)
    /// instead of importing everything. Returns `None` for a fitting model or unknown memory, so a
    /// start that fits behaves as it always did.
    #[cfg(all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64"))]
    pub(crate) fn detect_or_implied(model_dir: &std::path::Path) -> Result<Option<Self>, EngError> {
        if let Some(device) = Self::detect()? {
            return Ok(Some(device));
        }
        let (Some(memory), Some(model)) = (
            crate::family::mem::mac_memory(),
            crate::family::mem::shard_bytes(model_dir),
        ) else {
            return Ok(None);
        };
        let Some(budget) = memory.implied_budget(model) else {
            return Ok(None);
        };
        eprintln!(
            "mlx: the resident model needs {model} bytes and the budget is {budget}; sizing from the budget"
        );
        Self::from_memory(memory).map(Some)
    }

    pub(crate) fn bytes(self) -> u64 {
        self.recommended.min(self.ceiling.unwrap_or(u64::MAX))
    }

    #[cfg(all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64"))]
    pub(crate) fn ceiling_report(self) -> super::mlx_report::MlxDeviceCeiling {
        super::mlx_report::MlxDeviceCeiling {
            metal_working_set_bytes: self.recommended,
            effective_device_budget_bytes: self.bytes(),
            configured_device_ceiling_bytes: self.ceiling,
        }
    }

    /// A family may supply a smaller default while keeping explicit ceilings.
    #[cfg(any(
        test,
        all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64")
    ))]
    pub(crate) fn with_default_ceiling(self, bytes: u64) -> Self {
        Self {
            ceiling: self.ceiling.or(Some(bytes)),
            ..self
        }
    }

    /// A configured upper bound can make the working set smaller.
    pub(crate) fn prefill(self, configured: Option<u64>) -> u64 {
        self.bytes().min(configured.unwrap_or(u64::MAX))
    }

    /// Refuse a model whose mandatory packed payloads alone exceed the budget left for weights. The
    /// loader still charges the full resident tensors and staging pages after import.
    #[cfg(all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64"))]
    pub(super) fn check_packed_payload_floor(
        self,
        family: &str,
        ckpt: &crate::weights::StreamedCheckpoint,
        reserve: u64,
        is_resident: impl Fn(&str) -> bool,
    ) -> Result<(), EngError> {
        let weights = packed_payload_floor(ckpt, is_resident).ok_or_else(|| {
            EngError::MemoryPlan(format!("{family} packed payload bytes overflow"))
        })?;
        self.remaining(
            family,
            &[
                ("packed_weight_payload_floor_bytes", weights),
                ("session_reserve_bytes", reserve),
            ],
        )?;
        Ok(())
    }

    /// The space left after the resident charges and the family's reserve.
    pub(crate) fn remaining(
        self,
        family: &str,
        charges: &[(&'static str, u64)],
    ) -> Result<u64, EngError> {
        let reserve = charges
            .iter()
            .fold(DeviceReserve::new(0), |plan, &(label, bytes)| {
                plan.push(label, bytes)
            });
        let total = reserve.checked_total().ok_or_else(|| {
            EngError::MemoryPlan(format!("{family} MLX startup charges overflow u64"))
        })?;
        self.bytes().checked_sub(total).ok_or_else(|| {
            let terms = reserve.charges().iter().map(|(name, bytes)| format!("{name}={bytes}"))
                .collect::<Vec<_>>().join(" ");
            EngError::MemoryPlan(format!(
                "{family} requires {total} bytes for the resident model and session reserve. Metal recommends {} bytes, with {} bytes admitted ({terms})",
                self.recommended,
                self.bytes(),
            ))
        })
    }
}

impl fmt::Display for DeviceBudget {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "metal_working_set_bytes={} effective_device_budget_bytes={}",
            self.recommended,
            self.bytes()
        )?;
        if let Some(ceiling) = self.ceiling {
            write!(f, " configured_device_ceiling_bytes={ceiling}")?;
        }
        Ok(())
    }
}

#[cfg(all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64"))]
pub(crate) fn enabled() -> bool {
    enabled_with_default(false)
}

#[cfg(all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64"))]
pub(crate) fn enabled_with_default(auto_default: bool) -> bool {
    std::env::var_os(AUTO_BUDGET).map_or(auto_default, |value| value == "1")
        || std::env::var_os(crate::family::mem::CEILING_MIB).is_some()
}

#[cfg(all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64"))]
pub(crate) fn configured_ceiling() -> Result<Option<u64>, EngError> {
    crate::family::mem::ceiling_from_env()
}

/// The packed `.weight` payload bytes that `is_resident` keeps in memory, read from the checkpoint
/// headers alone. `None` on overflow.
#[cfg(all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64"))]
pub(super) fn packed_payload_floor(
    ckpt: &crate::weights::StreamedCheckpoint,
    is_resident: impl Fn(&str) -> bool,
) -> Option<u64> {
    ckpt.names()
        .filter(|key| key.ends_with(".weight") && is_resident(key))
        .try_fold(0u64, |total, key| {
            total.checked_add(ckpt.stored_byte_len(key)?)
        })
}

#[cfg(all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64"))]
pub(crate) fn auto_budget_is_explicit() -> bool {
    std::env::var_os(AUTO_BUDGET).is_some()
}

/// Derived prefix-retention cap: `MacMemory::budget` minus loaded weights (`None` for unknown host
/// memory — callers must fail closed).
#[cfg(any(
    test,
    all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64")
))]
pub(crate) fn derived_retention_cap(memory: Option<MacMemory>, weights: u64) -> Option<u64> {
    memory.map(|memory| memory.budget().saturating_sub(weights))
}

/// Prefix-save retention admission: `2 * new_charge + retained <= cap` (entry + COW + live overlap).
#[cfg(any(
    test,
    all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64")
))]
pub(crate) fn retention_admitted(new_charge: u64, retained: u64, cap: u64) -> bool {
    new_charge.saturating_mul(2).saturating_add(retained) <= cap
}

/// Admission for a single-snapshot disk restore into a freshly reset session. The restored planes
/// occupy `need` bytes alongside `retained` snapshots without a duplicate live COW buffer during
/// loading (`need + retained <= cap`).
#[cfg(any(
    test,
    all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64")
))]
pub(crate) fn disk_restore_admitted(need: u64, retained: u64, cap: u64) -> bool {
    need.saturating_add(retained) <= cap
}

/// Computes the session prefix-reserve charge in bytes, crediting zero RAM duplicate headroom
/// for an active NVMe disk tier allowing single-copy zero-COW retention.
#[cfg(any(
    test,
    all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64")
))]
pub(crate) fn retained_charge_for(state: u64, retention_cap: u64, disk_backed: bool) -> u64 {
    let zero_cow = disk_backed && !retention_admitted(state, 0, retention_cap);
    if retention_cap == 0 || zero_cow {
        0
    } else {
        retention_cap.min(state)
    }
}

/// Shared unified-memory prefix retention outcome under `cap` after any displaced slot is accounted
/// for (`retained_after_evict`).
#[cfg(any(
    test,
    all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64")
))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RetentionAdmission {
    /// Full 2x COW headroom (`2 * charge + retained_after_evict <= cap`): keep the RAM `Rc`
    /// clone across restores.
    KeepInRam,
    /// Single-copy headroom (`charge + retained_after_evict <= cap`) with an active NVMe disk tier.
    /// Persist incrementally to NVMe immediately and release the duplicate RAM `Rc` on restore.
    /// Thus MLX mutates in-place without 2x COW memory blowup.
    DiskBackedZeroCow,
    /// Neither full COW nor single-copy disk-backed retention fits under `cap`.
    Refuse,
}

/// Evaluates whether an MLX prefix save of `new_charge` bytes fits `cap` with
/// `retained_after_evict` surviving bytes, distinguishing full-COW RAM retention from
/// disk-backed zero-COW retention for long-context unified-memory workloads.
#[cfg(any(
    test,
    all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64")
))]
pub(crate) fn prefix_save_admission(
    new_charge: u64,
    retained_after_evict: u64,
    cap: u64,
    disk_backed: bool,
) -> RetentionAdmission {
    if retention_admitted(new_charge, retained_after_evict, cap) {
        RetentionAdmission::KeepInRam
    } else if disk_backed && disk_restore_admitted(new_charge, retained_after_evict, cap) {
        RetentionAdmission::DiskBackedZeroCow
    } else {
        RetentionAdmission::Refuse
    }
}

/// Evaluates prefix save admission for `store` under `cap`. In zero-root single-tip mode, it
/// verifies durability, single-session exclusivity, and reader/reference safety through
/// `ensure_durable_and_unshared` before evicting an existing disk-backed tip from host RAM.
/// Returns `(admission, retained_bytes_before_evict)`.
#[cfg(any(
    test,
    all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64")
))]
pub(crate) fn admit_prefix_save_in_store<S, P: PartialEq>(
    store: &mut crate::family::session::PrefixStore<S, P>,
    new_charge: u64,
    charge_of: impl Fn(&S) -> u64,
    cap: u64,
    disk_backed: bool,
    single_session_exclusive: bool,
    mut ensure_durable_and_unshared: impl FnMut(
        &[u32],
        crate::family::session::SaveKind,
        &S,
        Option<&str>,
    ) -> bool,
) -> (RetentionAdmission, u64) {
    let retained: u64 = store.snapshots().map(charge_of).sum();
    let zero_cow = disk_backed && single_session_exclusive;
    let admission = prefix_save_admission(new_charge, retained, cap, zero_cow);
    if admission != RetentionAdmission::Refuse {
        return (admission, retained);
    }
    let limits = store.limits();
    if retained > 0
        && limits.roots == 0
        && limits.entries == 1
        && let Some((key, kind, snapshot, tenant_scope)) = store.only_lru_entry()
    {
        let key_vec = key.to_vec();
        let after_evict = prefix_save_admission(new_charge, 0, cap, zero_cow);
        let safe_to_release = if disk_backed {
            single_session_exclusive
                && ensure_durable_and_unshared(&key_vec, kind, snapshot, tenant_scope)
        } else {
            after_evict == RetentionAdmission::KeepInRam
        };
        if after_evict != RetentionAdmission::Refuse && safe_to_release {
            store.remove_lru_key(&key_vec);
            return (after_evict, retained);
        }
    }
    (RetentionAdmission::Refuse, retained)
}

/// Evaluates RAM-only prefix save admission with no active disk backing tier.
#[cfg(any(
    test,
    all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64")
))]
pub(crate) fn admit_ram_save<S, P: PartialEq>(
    store: &mut crate::family::session::PrefixStore<S, P>,
    new_charge: u64,
    charge_of: impl Fn(&S) -> u64,
    cap: u64,
) -> (RetentionAdmission, u64) {
    admit_prefix_save_in_store(
        store,
        new_charge,
        charge_of,
        cap,
        false,
        false,
        |_, _, _, _| false,
    )
}

/// Releases the restored LRU entry from `store` only with `disk_backed && single_session_exclusive`
/// and 2x COW exceeding `cap`. Also requires `store` to be zero-root single-tip. Additionally,
/// `ensure_durable_and_unshared` must prove the entry is durably committed on disk with no active
/// readers or extra live references.
#[cfg(any(
    test,
    all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64")
))]
pub(crate) fn release_ram_if_disk_backed_zero_cow<S, P: PartialEq>(
    store: &mut crate::family::session::PrefixStore<S, P>,
    restored_charge: u64,
    cap: u64,
    disk_backed: bool,
    single_session_exclusive: bool,
    mut ensure_durable_and_unshared: impl FnMut(
        &[u32],
        crate::family::session::SaveKind,
        &S,
        Option<&str>,
    ) -> bool,
) -> bool {
    let limits = store.limits();
    if restored_charge == 0
        || !disk_backed
        || !single_session_exclusive
        || retention_admitted(restored_charge, 0, cap)
        || limits.roots > 0
        || limits.entries > 1
    {
        return false;
    }
    let Some((key, kind, snapshot, tenant_scope)) = store.restored_lru_entry() else {
        return false;
    };
    let key_vec = key.to_vec();
    if ensure_durable_and_unshared(&key_vec, kind, snapshot, tenant_scope) {
        store.remove_lru_key(&key_vec)
    } else {
        false
    }
}

/// Shared context-limit resolver across continuous model range `min_context..=model_ceiling`.
/// Unset returns `default.clamp(min_context, model_ceiling)`. Malformed or out-of-range strings
/// return `fail_safe`.
#[cfg(any(
    test,
    all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64")
))]
pub(crate) fn resolve_context_limit(
    setting: Option<&str>,
    default: u32,
    fail_safe: u32,
    min_context: u32,
    model_ceiling: u32,
) -> u32 {
    let default = default.clamp(min_context, model_ceiling);
    let Some(raw) = setting else {
        return default;
    };
    let Ok(value) = raw.trim().parse::<u32>() else {
        return fail_safe;
    };
    if value >= min_context && value <= model_ceiling {
        value
    } else {
        fail_safe
    }
}

/// Parses an explicit context-limit environment setting strictly within `min_context..=model_ceiling`
/// without silently downgrading malformed or out-of-ceiling requests.
#[cfg(any(
    test,
    all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64")
))]
pub(crate) fn parse_context_limit_strict(
    var_name: &str,
    setting: Option<&std::ffi::OsStr>,
    min_context: u32,
    model_ceiling: u32,
) -> Result<Option<u32>, EngError> {
    let Some(raw_os) = setting else {
        return Ok(None);
    };
    let raw = raw_os.to_str().ok_or_else(|| {
        EngError::BadRequest(format!("{var_name} is set but not valid UTF-8 text"))
    })?;
    let trimmed = raw.trim();
    let value = trimmed.parse::<u32>().map_err(|_| {
        EngError::BadRequest(format!(
            "{var_name}={trimmed:?} must be a whole number in {min_context}..={model_ceiling}"
        ))
    })?;
    if value < min_context || value > model_ceiling {
        return Err(EngError::BadRequest(format!(
            "{var_name}={value} is outside the qualified model range {min_context}..={model_ceiling}"
        )));
    }
    Ok(Some(value))
}

/// Capability-aware unified-memory context-limit admission built directly on shared
/// [`crate::family::mem::MacHostFacts`], [`crate::family::mem::largest_context`], and
/// [`crate::family::mem::shortfall_text`].
///
/// Returns `Ok((admitted_context_limit, requires_staged_device_budget))` or an explicit refusal
/// for requested capacity exceeding `min_context..=model_ceiling` or physical unified memory.
#[cfg(any(
    test,
    all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64")
))]
pub(crate) fn admit_unified_context_limit(
    var_name: &str,
    setting: Option<&std::ffi::OsStr>,
    default: u32,
    (min_context, model_ceiling): (u32, u32),
    host: Option<(
        crate::family::mem::MacHostFacts,
        Option<crate::family::mem::ExpertFacts>,
    )>,
    reserve_for: impl Fn(u32) -> Result<u64, EngError>,
) -> Result<(u32, bool), EngError> {
    let explicit = parse_context_limit_strict(var_name, setting, min_context, model_ceiling)?;
    if let Some(req) = explicit {
        let reserve = reserve_for(req)?;
        let Some((facts, experts)) = host else {
            return Ok((req, false));
        };
        let budget = facts.memory().budget();
        if crate::family::mem::shortfall_text(facts, budget, reserve, req).is_none() {
            return Ok((req, false));
        }
        if let Some(exp) = experts {
            let staged = facts.staged(exp);
            if crate::family::mem::shortfall_text(staged, budget, reserve, req).is_none() {
                return Ok((req, true));
            }
        }
        let reason = crate::family::mem::shortfall_text(facts, budget, reserve, req)
            .unwrap_or_else(|| {
                format!("context_limit={req} exceeds unified memory budget {budget}")
            });
        return Err(EngError::MemoryPlan(reason));
    }

    let target = default.clamp(min_context, model_ceiling);
    let reserve = reserve_for(target)?;
    let Some((facts, experts)) = host else {
        return Ok((target, false));
    };
    let budget = facts.memory().budget();
    if crate::family::mem::shortfall_text(facts, budget, reserve, target).is_none() {
        return Ok((target, false));
    }
    if let Some(exp) = experts {
        let staged = facts.staged(exp);
        if crate::family::mem::shortfall_text(staged, budget, reserve, target).is_none() {
            return Ok((target, true));
        }
        let fixed = reserve_for(0)?;
        let per_pos = reserve_for(1)?.saturating_sub(fixed);
        if let Some(derived) = crate::family::mem::largest_context(staged, budget, per_pos, fixed) {
            let derived = derived.clamp(min_context, target);
            return Ok((derived, true));
        }
    }
    let fixed = reserve_for(0)?;
    let per_pos = reserve_for(1)?.saturating_sub(fixed);
    if let Some(derived) = crate::family::mem::largest_context(facts, budget, per_pos, fixed) {
        let derived = derived.clamp(min_context, target);
        return Ok((derived, false));
    }
    let reason =
        crate::family::mem::shortfall_text(facts, budget, reserve, target).unwrap_or_else(|| {
            format!("default context_limit={target} exceeds unified memory budget {budget}")
        });
    Err(EngError::MemoryPlan(reason))
}

/// Computes the retained prefix-snapshot byte charge, returning `0` while single-session zero-COW
/// disk mode owns the single tip slot.
#[cfg(all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64"))]
pub(crate) fn zero_cow_retained_bytes<S, P>(
    prefix: &crate::family::session::PrefixStore<S, P>,
    disk: &crate::family::kv_disk::HostStoreDisk,
    single_limits: crate::family::session::StoreLimits,
    charged: impl Fn(&S) -> u64,
) -> u64 {
    if disk.is_single_session_mode() && prefix.limits() == single_limits {
        0
    } else {
        prefix.snapshots().map(charged).sum()
    }
}

/// Host/unified memory available for a disk-tier snapshot after applying an optional device cap.
#[cfg(all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64"))]
pub(crate) fn mlx_disk_available_bytes(
    label: &'static str,
    cap: Option<u64>,
    kernels: &std::cell::RefCell<&mut crate::kernels::MlxKernels>,
) -> Option<u64> {
    let system = crate::family::mem::entry_room_bytes(label);
    let Some(cap) = cap else {
        return system;
    };
    let active = kernels.borrow().memory_stats().ok()?.active;
    crate::family::kv_disk::bounded_by_cap(system, cap, active)
}

/// Active MLX device bytes charged against the disk tier's resident footprint.
#[cfg(all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64"))]
pub(crate) fn mlx_disk_resident_bytes(
    kernels: &std::cell::RefCell<&mut crate::kernels::MlxKernels>,
) -> u64 {
    kernels
        .borrow()
        .memory_stats()
        .map_or(0, |stats| stats.active)
}

/// Enables single-session disk mode only for a `disk` not coordinated through a shared budget.
#[cfg(all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64"))]
pub(crate) fn init_single_session_disk_mode(disk: &mut crate::family::kv_disk::HostStoreDisk) {
    if !disk.has_shared_budget() {
        disk.set_single_session_mode(true);
    }
}

/// Snapshot format descriptor logged for an MLX `HostStoreDisk` tier.
#[cfg(all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64"))]
#[derive(Clone, Copy, Debug)]
pub(crate) enum MlxDiskFormat<'a> {
    Canonical {
        frame_rows: Option<usize>,
        migrates: Option<&'a str>,
    },
    Legacy(&'a str),
}

#[cfg(all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64"))]
impl MlxDiskFormat<'_> {
    pub(crate) const WHOLE_LAYER: Self = Self::Canonical {
        frame_rows: None,
        migrates: None,
    };
}

/// Applies `single_session` before `ledger` attachment, then logs the MLX snapshot format.
/// With `single_session = true`, enables single-session mode without a pre-attached shared budget.
/// With `single_session = false`, clears single-session mode.
#[cfg(all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64"))]
pub(crate) fn attach_disk_tier(
    tier_label: &str,
    disk: &mut crate::family::kv_disk::HostStoreDisk,
    ledger: &std::sync::Arc<crate::family::mem::resource_ledger::ResourceLedger>,
    single_session: bool,
    format: MlxDiskFormat<'_>,
) {
    if single_session {
        init_single_session_disk_mode(disk);
    } else {
        disk.set_single_session_mode(false);
    }
    disk.attach_resource_ledger(ledger);
    match format {
        MlxDiskFormat::Legacy(legacy) => {
            eprintln!("{tier_label}: kv disk snapshot format: {legacy} (legacy)");
        }
        MlxDiskFormat::Canonical {
            frame_rows,
            migrates,
        } => {
            let suffix = migrates
                .map(|note| format!("; auto-migrates {note} entries"))
                .unwrap_or_default();
            match frame_rows {
                Some(rows) => eprintln!(
                    "{tier_label}: kv disk snapshot format: step-state-v2 (canonical, incremental PageChunk frame_rows={rows}{suffix})"
                ),
                None => eprintln!(
                    "{tier_label}: kv disk snapshot format: step-state-v2 (canonical, whole-layer{suffix})"
                ),
            }
        }
    }
}

/// Calls [`attach_disk_tier`] for a single-session whole-layer canonical MLX disk tier.
#[cfg(all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64"))]
pub(crate) fn attach_whole_disk(
    tier_label: &str,
    disk: &mut crate::family::kv_disk::HostStoreDisk,
    ledger: &std::sync::Arc<crate::family::mem::resource_ledger::ResourceLedger>,
) {
    attach_disk_tier(tier_label, disk, ledger, true, MlxDiskFormat::WHOLE_LAYER);
}

/// Builds a standardized [`crate::family::mlx_report::MlxPrefillMemory`] receipt entry.
#[cfg(all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64"))]
pub(crate) fn build_prefill_memory(
    device: &DeviceBudget,
    charges: Vec<(&'static str, u64)>,
    remaining: u64,
    staging_bytes: u64,
) -> crate::family::mlx_report::MlxPrefillMemory {
    crate::family::mlx_report::MlxPrefillMemory {
        prefill_budget_bytes: device.bytes(),
        remaining_bytes: remaining,
        device: Some(device.ceiling_report()),
        base_charges: charges.into_iter().collect(),
        workspace: [("expert_staging_bytes", staging_bytes)].into(),
    }
}

/// Builds a standardized [`crate::family::mlx_report::MlxExecutionPlan`] for MLX executors.
#[cfg(all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64"))]
pub(crate) fn build_resident_execution_plan(
    streamed_expert_bytes: u64,
    max_rows: usize,
    prefill_piece: usize,
    memory: Option<crate::family::mlx_report::MlxPrefillMemory>,
) -> crate::family::mlx_report::MlxExecutionPlan {
    use crate::family::mlx_report::{MlxExecutionPlan, PrefillReason};
    let (placement, placement_reason) = if streamed_expert_bytes != 0 {
        ("disk_experts", "full expert banks exceed the device budget")
    } else {
        ("resident", "routed expert banks are imported at startup")
    };
    let reason = if max_rows == 1 {
        PrefillReason::RowCeiling
    } else if memory.is_none() {
        PrefillReason::Configured
    } else if prefill_piece == 1 {
        PrefillReason::Workspace
    } else {
        PrefillReason::Admitted
    };
    MlxExecutionPlan::new(
        placement,
        placement_reason,
        max_rows,
        prefill_piece,
        reason,
        memory,
    )
}

/// Resolves an MLX family's unified-memory context limit and device/expert-streaming budget as one
/// physical capacity domain. Fails explicitly for requested capacity exceeding bounds or memory.
#[cfg(all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64"))]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub(crate) fn admit_unified_for_session(
    family_label: &'static str,
    var_name: &str,
    setting: Option<&std::ffi::OsStr>,
    default: u32,
    bounds: (u32, u32),
    root: &std::path::Path,
    headroom: u64,
    session_charges: impl Fn(u32) -> Result<Vec<(&'static str, u64)>, EngError>,
) -> Result<(u32, Option<(DeviceBudget, Vec<(&'static str, u64)>, u64)>), EngError> {
    let host_facts = crate::family::mem::MacHostFacts::probe(root)
        .map(|facts| (facts, crate::family::mem::expert_facts(root)));
    let (admitted_limit, needs_staged_budget) =
        admit_unified_context_limit(var_name, setting, default, bounds, host_facts, |ctx| {
            Ok(session_charges(ctx)?
                .iter()
                .map(|&(_, bytes)| bytes)
                .sum::<u64>()
                .saturating_add(headroom))
        })?;
    let device = match DeviceBudget::detect()? {
        Some(budget) => Some(budget),
        None if needs_staged_budget => crate::family::mem::mac_memory()
            .map(DeviceBudget::from_memory)
            .transpose()?,
        None => DeviceBudget::detect_or_implied(root)?,
    };
    let reserve = device
        .map(|dev| {
            let charges = session_charges(admitted_limit)?;
            let weights = dev.remaining(family_label, &charges)?;
            Ok::<_, EngError>((dev, charges, weights))
        })
        .transpose()?;
    Ok((admitted_limit, reserve))
}

/// Strict plain-byte-count parser for `var_name`: absent -> `Ok(None)`, malformed/non-UTF-8 -> `Err`.
#[cfg(any(
    test,
    all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64")
))]
pub(crate) fn retention_cap_from_env(
    var_name: &str,
    raw: Option<&std::ffi::OsStr>,
) -> Result<Option<u64>, String> {
    match raw {
        None => Ok(None),
        Some(text) => {
            let text = text
                .to_str()
                .ok_or_else(|| format!("{var_name} is set but not UTF-8 text"))?;
            text.parse::<u64>()
                .map(Some)
                .map_err(|_| format!("{var_name} is set but not a plain byte count: {text:?}"))
        }
    }
}

/// Startup prefix-retention cap resolver gated on `opt_in` (lazy probes so `opt_in == false`
/// executes neither `memory` nor `weights`).
#[cfg(any(
    test,
    all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64")
))]
pub(crate) fn retention_cap_for(
    var_name: &str,
    opt_in: bool,
    env_raw: Option<&std::ffi::OsStr>,
    memory: impl FnOnce() -> Option<MacMemory>,
    weights: impl FnOnce() -> Result<u64, String>,
) -> Result<u64, String> {
    if !opt_in {
        return Ok(0);
    }
    match retention_cap_from_env(var_name, env_raw)? {
        Some(0) => Err(format!(
            "{var_name}=0 would refuse every save while prefill still splits; unset it to derive a cap or set a positive byte count"
        )),
        Some(cap) => Ok(cap),
        None => {
            let memory = memory()
                .ok_or_else(|| "physical memory unknown (sysctl hw.memsize failed)".to_string())?;
            let weights = weights()?;
            derived_retention_cap(Some(memory), weights)
                .filter(|cap| *cap > 0)
                .ok_or_else(|| {
                    "derived retention cap is zero (the memory budget <= the weights)".to_string()
                })
        }
    }
}

/// MLX session reserve `(reserve_bytes, prefix_bytes)` summing session state, retained prefix
/// store slots (capped by `prefix_budget`), replacement state overlap, MLX allocator cache limit,
/// and [`PRESSURE_MARGIN`].
#[cfg(any(
    test,
    all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64")
))]
pub(crate) fn mlx_session_reserve(
    label: &str,
    state: u64,
    cache_limit: u64,
    prefix_limits: Option<crate::family::session::StoreLimits>,
    prefix_budget: Option<u64>,
    state_overlap: u64,
) -> Result<(u64, u64), EngError> {
    let overflow = || EngError::MemoryPlan(format!("{label} prefill session reserve overflows"));
    let prefix = if let Some(limits) = prefix_limits {
        let slots = limits
            .roots
            .checked_add(limits.entries)
            .and_then(|slots| u64::try_from(slots).ok())
            .ok_or_else(overflow)?;
        let full = state.checked_mul(slots).ok_or_else(overflow)?;
        prefix_budget.map_or(full, |budget| budget.min(full))
    } else {
        0
    };
    let reserve = state
        .checked_add(prefix)
        .and_then(|n| n.checked_add(state_overlap))
        .and_then(|n| n.checked_add(cache_limit))
        .and_then(|n| n.checked_add(PRESSURE_MARGIN))
        .ok_or_else(overflow)?;
    Ok((reserve, prefix))
}

/// Parses an optional positive byte-count environment variable (`BadRequest` on zero, non-UTF-8, or overflow).
#[cfg(any(
    test,
    all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64")
))]
pub(crate) fn parse_positive_byte_budget(
    var_name: &str,
    value: Option<&std::ffi::OsStr>,
) -> Result<Option<u64>, EngError> {
    value
        .map(|value| {
            value
                .to_str()
                .and_then(|text| text.parse::<u64>().ok())
                .filter(|&bytes| bytes > 0)
                .ok_or_else(|| {
                    EngError::BadRequest(format!("{var_name} must be a positive byte count"))
                })
        })
        .transpose()
}

/// Default maximum concurrent batch sessions for opted-in MLX multi-session executors.
#[cfg_attr(
    not(all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64")),
    allow(
        dead_code,
        reason = "consumed by macOS native-mlx multi-session executors"
    )
)]
pub(crate) const MLX_MAX_BATCH_SEQS: usize = 8;

/// Parses an opt-in MLX batch session ceiling (`None`, `""`, `"0"`, or `"1"` returns `1`,
/// integers `>= 2` clamp to `ceiling.max(1)`, invalid or non-UTF-8 strings return `BadRequest`).
#[cfg_attr(
    not(all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64")),
    allow(
        dead_code,
        reason = "consumed by macOS native-mlx multi-session executors"
    )
)]
pub(crate) fn parse_mlx_max_seqs(
    env_name: &str,
    raw: Option<&std::ffi::OsStr>,
    ceiling: usize,
) -> Result<usize, EngError> {
    let Some(raw_os) = raw else {
        return Ok(1);
    };
    let text = raw_os.to_str().ok_or_else(|| {
        EngError::BadRequest(format!("{env_name} is set but not valid UTF-8 text"))
    })?;
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Ok(1);
    }
    let parsed = trimmed.parse::<usize>().map_err(|_| {
        EngError::BadRequest(format!(
            "{env_name}={trimmed:?} must be a whole number (0 or 1 disables batching)"
        ))
    })?;
    Ok(if parsed <= 1 {
        1
    } else {
        parsed.min(ceiling.max(1))
    })
}

/// Clamps extra concurrent MLX sessions to `remaining_bytes` while keeping `min_prefill_headroom`
/// bytes available for prefill workspace. Returns `(admitted_max_seqs, extra_sessions_bytes)`.
#[cfg_attr(
    not(all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64")),
    allow(
        dead_code,
        reason = "consumed by macOS native-mlx multi-session executors"
    )
)]
pub(crate) fn clamp_mlx_extra_sessions(
    requested_max_seqs: usize,
    session_state_bytes: u64,
    remaining_bytes: u64,
    min_prefill_headroom: u64,
) -> (usize, u64) {
    if requested_max_seqs <= 1 || session_state_bytes == 0 {
        return (1, 0);
    }
    let usable = remaining_bytes.saturating_sub(min_prefill_headroom);
    let fit_extra = usize::try_from(usable / session_state_bytes).unwrap_or(usize::MAX);
    let extra = (requested_max_seqs - 1).min(fit_extra);
    (1 + extra, session_state_bytes.saturating_mul(extra as u64))
}

/// Parses an opt-in MLX batch session ceiling directly from the named environment variable.
#[cfg_attr(
    not(all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64")),
    allow(
        dead_code,
        reason = "consumed by macOS native-mlx multi-session executors"
    )
)]
pub(crate) fn env_mlx_max_seqs(env_name: &str) -> Result<usize, EngError> {
    parse_mlx_max_seqs(
        env_name,
        std::env::var_os(env_name).as_deref(),
        MLX_MAX_BATCH_SEQS,
    )
}

/// Charges clamped extra concurrent MLX sessions using `"session_state_bytes"` from `charges`
/// and returns `(admitted_max_seqs, remaining_bytes)`.
#[cfg_attr(
    not(all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64")),
    allow(
        dead_code,
        reason = "consumed by macOS native-mlx multi-session executors"
    )
)]
pub(crate) fn admit_extra_sessions(
    device: DeviceBudget,
    charges: &mut Vec<(&'static str, u64)>,
    family: &str,
    requested_max_seqs: usize,
    min_prefill_headroom: u64,
) -> Result<(usize, u64), EngError> {
    let mut remaining = device.remaining(family, charges)?;
    let session_state_bytes = charges
        .iter()
        .find(|&&(name, _)| name == "session_state_bytes")
        .map_or(0, |&(_, bytes)| bytes);
    let (admitted, extra_bytes) = clamp_mlx_extra_sessions(
        requested_max_seqs,
        session_state_bytes,
        remaining,
        min_prefill_headroom,
    );
    if extra_bytes > 0 {
        charges.push(("extra_sessions_state_bytes", extra_bytes));
        remaining = device.remaining(family, charges)?;
    }
    Ok((admitted, remaining))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::family::mem::parse_ceiling;
    use std::ffi::OsStr;

    #[test]
    fn pressure_only_reduces_the_admitted_disposable_cache() {
        for bytes in [0, 1, 100, usize::MAX] {
            assert_eq!(pressure_limit(bytes, 0), bytes);
            assert_eq!(pressure_limit(bytes, 1), bytes / 2);
            assert_eq!(pressure_limit(bytes, 2), 0);
        }
    }

    #[test]
    fn metal_working_set_caps_explicit_budget_and_checks_base_charges() {
        let small = DeviceBudget::new(12 << 30).unwrap();
        let large = DeviceBudget::new(24 << 30).unwrap();
        assert_eq!(small.prefill(None), small.bytes());
        assert_eq!(small.prefill(Some(16 << 30)), 12 << 30);
        assert_eq!(large.prefill(Some(16 << 30)), 16 << 30);
        let charges = [("weights", 11 << 30), ("session", 2 << 30)];
        assert!(matches!(
            small.remaining("fixture", &charges),
            Err(EngError::MemoryPlan(_))
        ));
        assert_eq!(large.remaining("fixture", &charges).unwrap(), 11 << 30);
        assert!(
            large
                .remaining("fixture", &[("one", u64::MAX), ("two", 1)])
                .is_err()
        );
        assert!(DeviceBudget::new(0).is_err());
    }
    #[test]
    fn explicit_ceiling_bounds_every_family_without_overriding_metal() {
        let ceiling = |mib| Some(parse_ceiling(OsStr::new(mib)).unwrap());
        let device = DeviceBudget::new(12 << 30).unwrap();
        let constrained = DeviceBudget {
            ceiling: ceiling("4096"),
            ..device
        };
        assert_eq!(constrained.bytes(), 4 << 30);
        assert_eq!(constrained.prefill(Some(2 << 30)), 2 << 30);
        assert_eq!(constrained.prefill(Some(8 << 30)), 4 << 30);
        assert!(
            constrained
                .remaining("fixture", &[("weights", 5 << 30)])
                .is_err()
        );
        let larger = DeviceBudget {
            ceiling: ceiling("16384"),
            ..device
        };
        assert_eq!(larger.bytes(), device.bytes());
        for invalid in ["", "0", "-1", "4.5", "17592186044416"] {
            assert!(parse_ceiling(OsStr::new(invalid)).is_err(), "{invalid}");
        }
    }

    #[test]
    fn mlx_session_reserve_and_positive_byte_budget_handle_limits_and_invalid_inputs() {
        let limits = crate::family::session::StoreLimits {
            roots: 1,
            entries: 2,
        };
        let (reserve, prefix) =
            mlx_session_reserve("Fixture", 100, 50, Some(limits), None, 25).unwrap();
        assert_eq!(prefix, 300);
        assert_eq!(reserve, 100 + 300 + 25 + 50 + PRESSURE_MARGIN);
        let (capped, capped_prefix) =
            mlx_session_reserve("Fixture", 100, 50, Some(limits), Some(120), 0).unwrap();
        assert_eq!(capped_prefix, 120);
        assert_eq!(capped, 100 + 120 + 50 + PRESSURE_MARGIN);

        assert_eq!(
            parse_positive_byte_budget("FIFI_TEST_BUDGET", None).unwrap(),
            None
        );
        assert_eq!(
            parse_positive_byte_budget("FIFI_TEST_BUDGET", Some(OsStr::new("4096"))).unwrap(),
            Some(4096)
        );
        for invalid in ["", "0", "-1", "1G"] {
            assert!(
                parse_positive_byte_budget("FIFI_TEST_BUDGET", Some(OsStr::new(invalid))).is_err()
            );
        }
    }

    #[test]
    fn shared_context_limit_and_disk_backed_zero_cow_admission() {
        let ceiling = 262_144;
        let min_ctx = 513;
        // Continuous range admitted without discrete power-of-two whitelist.
        assert_eq!(
            resolve_context_limit(None, 32768, 8192, min_ctx, ceiling),
            32768
        );
        for valid in [" 16384 ", "49152", " 65536 ", "131072", "200000", "262144"] {
            let expected: u32 = valid.trim().parse().unwrap();
            assert_eq!(
                resolve_context_limit(Some(valid), 32768, 8192, min_ctx, ceiling),
                expected
            );
        }
        assert_eq!(
            resolve_context_limit(Some("524288"), 32768, 8192, min_ctx, ceiling),
            8192
        );
        assert_eq!(
            resolve_context_limit(Some("512"), 32768, 8192, min_ctx, ceiling),
            8192
        );
        assert_eq!(
            resolve_context_limit(Some("invalid"), 32768, 8192, min_ctx, ceiling),
            8192
        );
        assert_eq!(
            resolve_context_limit(Some("262144"), 32768, 8192, min_ctx, 131072),
            8192
        );

        // Capability-aware unified-memory context admission + explicit refusal.
        let host_36 = crate::family::mem::MacHostFacts {
            memory_bytes: 36 << 30,
            metal_bytes: Some(31_744 << 20),
            ceiling_bytes: None,
            model_bytes: 22_568_912_600,
        };
        let exp = crate::family::mem::ExpertFacts {
            total_bytes: 21_290_287_104,
            stage_bytes: 452_984_832,
        };
        let reserve_fn = |ctx: u32| Ok(u64::from(ctx) * 28_672 + (3 << 30));
        assert_eq!(
            admit_unified_context_limit(
                "FIFI_TEST_CTX",
                Some(OsStr::new("49152")),
                32768,
                (min_ctx, ceiling),
                Some((host_36, Some(exp))),
                reserve_fn,
            )
            .unwrap(),
            (49152, false)
        );
        assert_eq!(
            admit_unified_context_limit(
                "FIFI_TEST_CTX",
                Some(OsStr::new("262144")),
                32768,
                (min_ctx, ceiling),
                Some((host_36, Some(exp))),
                reserve_fn,
            )
            .unwrap(),
            (262144, true)
        );
        assert!(matches!(
            admit_unified_context_limit(
                "FIFI_TEST_CTX",
                Some(OsStr::new("524288")),
                32768,
                (min_ctx, ceiling),
                Some((host_36, Some(exp))),
                reserve_fn,
            ),
            Err(EngError::BadRequest(_))
        ));
        assert!(matches!(
            admit_unified_context_limit(
                "FIFI_TEST_CTX",
                Some(OsStr::new("invalid")),
                32768,
                (min_ctx, ceiling),
                Some((host_36, Some(exp))),
                reserve_fn,
            ),
            Err(EngError::BadRequest(_))
        ));
        // Tight host without sufficient staged room must refuse explicitly.
        let host_16 = crate::family::mem::MacHostFacts {
            memory_bytes: 16 << 30,
            metal_bytes: Some(11 << 30),
            ceiling_bytes: None,
            model_bytes: 22_568_912_600,
        };
        assert!(matches!(
            admit_unified_context_limit(
                "FIFI_TEST_CTX",
                Some(OsStr::new("262144")),
                32768,
                (min_ctx, ceiling),
                Some((host_16, None)),
                reserve_fn,
            ),
            Err(EngError::MemoryPlan(_))
        ));

        let cap = 9u64 << 30;
        let kv_128k = 3600u64 << 20;
        let kv_256k = 7200u64 << 20;
        assert_eq!(
            prefix_save_admission(kv_128k, 0, cap, false),
            RetentionAdmission::KeepInRam
        );
        assert_eq!(
            prefix_save_admission(kv_256k, 0, cap, false),
            RetentionAdmission::Refuse
        );
        assert_eq!(
            prefix_save_admission(kv_256k, 0, cap, true),
            RetentionAdmission::DiskBackedZeroCow
        );
        assert_eq!(
            prefix_save_admission(cap + 1, 0, cap, true),
            RetentionAdmission::Refuse
        );
        assert!(disk_restore_admitted(kv_256k, 0, cap));
        assert!(!disk_restore_admitted(cap + 1, 0, cap));

        // Single-tip store replacement + durable/reader-guarded zero-COW RAM release.
        let mut store: crate::family::session::PrefixStore<u64, u8> =
            crate::family::session::PrefixStore::with_limits(crate::family::session::StoreLimits {
                roots: 0,
                entries: 1,
            });
        let mut sess = crate::family::session::DecodeSession::default();
        let mut fake = FakeChargeStepper(0);
        sess.prefill(&mut fake, &[1, 2, 3, 4], 32).unwrap();
        assert!(
            sess.save_prefix(
                &mut store,
                &[1, 2, 3, 4],
                0u8,
                3,
                crate::family::session::SaveKind::Tip,
                || Ok(kv_128k),
            )
            .unwrap()
        );
        // Unpublished displaced tip refuses zero-COW save displacement; published succeeds.
        let (refused_unpub, _) = admit_prefix_save_in_store(
            &mut store,
            kv_256k,
            |&b| b,
            cap,
            true,
            true,
            |_, _, _, _| false,
        );
        assert_eq!(refused_unpub, RetentionAdmission::Refuse);
        assert_eq!(store.entries_len(), 1);
        // Concurrent/multi-session mode also refuses zero-COW displacement.
        let (refused_conc, _) = admit_prefix_save_in_store(
            &mut store,
            kv_256k,
            |&b| b,
            cap,
            true,
            false,
            |_, _, _, _| true,
        );
        assert_eq!(refused_conc, RetentionAdmission::Refuse);
        assert_eq!(store.entries_len(), 1);

        assert_eq!(retained_charge_for(kv_256k, cap, false), kv_256k);
        assert_eq!(retained_charge_for(kv_256k, cap, true), 0);
        assert_eq!(retained_charge_for(kv_128k, cap, true), kv_128k);

        // Empty-store multi-session disk-backed save must refuse zero-COW when 2x COW exceeds cap,
        // and keep RAM retention when 2x COW fits cap.
        let mut empty_store: crate::family::session::PrefixStore<u64, u8> =
            crate::family::session::PrefixStore::with_limits(crate::family::session::StoreLimits {
                roots: 0,
                entries: 1,
            });
        let (empty_refused, empty_retained) = admit_prefix_save_in_store(
            &mut empty_store,
            kv_256k,
            |&b| b,
            cap,
            true,
            false,
            |_, _, _, _| true,
        );
        assert_eq!(
            (empty_refused, empty_retained),
            (RetentionAdmission::Refuse, 0)
        );
        let (empty_kept, empty_kept_retained) = admit_prefix_save_in_store(
            &mut empty_store,
            kv_128k,
            |&b| b,
            cap,
            true,
            false,
            |_, _, _, _| true,
        );
        assert_eq!(
            (empty_kept, empty_kept_retained),
            (RetentionAdmission::KeepInRam, 0)
        );

        let (adm_128k, retained) = admit_ram_save(&mut store, kv_128k, |&b| b, cap);
        assert_eq!(retained, kv_128k);
        assert_eq!(adm_128k, RetentionAdmission::KeepInRam);
        assert_eq!(store.entries_len(), 0);

        // Save 256K entry and simulate restore so `restored_lru_entry` points to it.
        assert!(
            sess.save_prefix(
                &mut store,
                &[1, 2, 3, 4],
                0u8,
                3,
                crate::family::session::SaveKind::Tip,
                || Ok(kv_256k),
            )
            .unwrap()
        );
        let mut sess2 = crate::family::session::DecodeSession::default();
        assert_eq!(
            sess2
                .restore_prefix(&mut store, &[1, 2, 3, 4, 5], 0u8, |_| Ok(()))
                .unwrap(),
            4
        );
        // Concurrent sessions or unpublished state MUST keep RAM intact.
        assert!(!release_ram_if_disk_backed_zero_cow(
            &mut store,
            kv_256k,
            cap,
            false,
            true,
            |_, _, _, _| true,
        ));
        assert!(!release_ram_if_disk_backed_zero_cow(
            &mut store,
            kv_256k,
            cap,
            true,
            false,
            |_, _, _, _| true,
        ));
        assert!(!release_ram_if_disk_backed_zero_cow(
            &mut store,
            kv_256k,
            cap,
            true,
            true,
            |_, _, _, _| false,
        ));
        assert_eq!(store.entries_len(), 1);
        // Once durable & unshared & single-session, zero-COW releases only the restored key.
        assert!(release_ram_if_disk_backed_zero_cow(
            &mut store,
            kv_256k,
            cap,
            true,
            true,
            |_, _, _, _| true,
        ));
        assert_eq!(store.entries_len(), 0);
    }

    struct FakeChargeStepper(usize);
    impl crate::family::session::TokenStepper for FakeChargeStepper {
        const OPERATION: &'static str = "fake";
        fn feed(&mut self, _t: u32) -> Result<(), EngError> {
            self.0 += 1;
            Ok(())
        }
        fn logits(&mut self, _t: u32) -> Result<Vec<f32>, EngError> {
            self.0 += 1;
            Ok(vec![0.0])
        }
        fn fed(&self) -> usize {
            self.0
        }
        fn reset(&mut self) -> Result<(), EngError> {
            self.0 = 0;
            Ok(())
        }
    }

    #[cfg(all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64"))]
    #[test]
    fn attach_disk_tier_sets_single_session_before_resource_ledger_budget() {
        use crate::family::kv_disk::{FamilyContract, HostStoreDisk, LoadIdentity, Resolved};
        use crate::family::mem::resource_ledger::ResourceLedger;
        let open_disk = |tag: &str| {
            let dir = tempfile::tempdir().unwrap();
            let resolved = Resolved {
                dir: dir.path().join("kv"),
                quota_bytes: 64 << 20,
                host_bytes: None,
            };
            let load = LoadIdentity::unscoped(
                tag,
                "tok",
                "tpl",
                "mlx",
                "layout",
                FamilyContract {
                    adapter: "test",
                    backend: "mlx.apple-silicon",
                    snapshot_schema: "test.v1",
                    payload_abi: "test.v1",
                    position_policy: "none",
                    render_mode: "chat",
                },
            );
            let disk = HostStoreDisk::open("test", &resolved, "test", &load, 2).unwrap();
            (dir, disk)
        };
        let ledger = std::sync::Arc::new(ResourceLedger::unified(36 << 30, Some(28 << 30)));

        let (_dir_a, mut disk_a) = open_disk("a");
        attach_disk_tier(
            "test",
            &mut disk_a,
            &ledger,
            true,
            MlxDiskFormat::WHOLE_LAYER,
        );
        assert!(disk_a.is_single_session_mode());

        let (_dir_b, mut disk_b) = open_disk("b");
        attach_disk_tier(
            "test",
            &mut disk_b,
            &ledger,
            false,
            MlxDiskFormat::Legacy("legacy.v1"),
        );
        assert!(!disk_b.is_single_session_mode());

        let (_dir_c, mut disk_c) = open_disk("c");
        let shared =
            crate::family::kv_disk::SharedDiskBudget::partition(64 << 20, Some(8 << 20), true);
        disk_c.attach_shared_budget(shared);
        attach_disk_tier(
            "test",
            &mut disk_c,
            &ledger,
            true,
            MlxDiskFormat::WHOLE_LAYER,
        );
        assert!(!disk_c.is_single_session_mode());
    }

    #[test]
    fn parse_mlx_max_seqs_handles_defaults_clamping_and_invalid_inputs() {
        assert_eq!(
            parse_mlx_max_seqs("FIFI_TEST_MAX_SEQS", None, 8).unwrap(),
            1
        );
        for off in ["", "  ", "0", "00", "1", " 1 "] {
            assert_eq!(
                parse_mlx_max_seqs("FIFI_TEST_MAX_SEQS", Some(OsStr::new(off)), 8).unwrap(),
                1,
                "{off:?}"
            );
        }
        assert_eq!(
            parse_mlx_max_seqs("FIFI_TEST_MAX_SEQS", Some(OsStr::new("4")), 8).unwrap(),
            4
        );
        assert_eq!(
            parse_mlx_max_seqs("FIFI_TEST_MAX_SEQS", Some(OsStr::new("100")), 8).unwrap(),
            8
        );
        assert_eq!(
            parse_mlx_max_seqs("FIFI_TEST_MAX_SEQS", Some(OsStr::new("3")), 0).unwrap(),
            1
        );
        for invalid in ["bogus", "-1", "2.5", "999999999999999999999999"] {
            assert!(
                matches!(
                    parse_mlx_max_seqs("FIFI_TEST_MAX_SEQS", Some(OsStr::new(invalid)), 8),
                    Err(EngError::BadRequest(_))
                ),
                "{invalid:?}"
            );
        }
        #[cfg(unix)]
        {
            use std::os::unix::ffi::OsStrExt;
            let bad = OsStr::from_bytes(b"\xff\xfe");
            assert!(matches!(
                parse_mlx_max_seqs("FIFI_TEST_MAX_SEQS", Some(bad), 8),
                Err(EngError::BadRequest(_))
            ));
        }
    }

    #[test]
    fn clamp_mlx_extra_sessions_reserves_prefill_headroom_and_handles_zero_state() {
        let state = 256 << 20;
        let headroom = 64 << 20;
        assert_eq!(
            clamp_mlx_extra_sessions(1, state, 4 << 30, headroom),
            (1, 0)
        );
        assert_eq!(
            clamp_mlx_extra_sessions(0, state, 4 << 30, headroom),
            (1, 0)
        );
        assert_eq!(clamp_mlx_extra_sessions(4, 0, 4 << 30, headroom), (1, 0));
        assert_eq!(
            clamp_mlx_extra_sessions(4, state, 4 << 30, headroom),
            (4, 3 * state)
        );
        // Exact boundary for 2 extra sessions plus headroom.
        assert_eq!(
            clamp_mlx_extra_sessions(4, state, 2 * state + headroom, headroom),
            (3, 2 * state)
        );
        assert_eq!(
            clamp_mlx_extra_sessions(4, state, 2 * state + headroom - 1, headroom),
            (2, state)
        );
        assert_eq!(
            clamp_mlx_extra_sessions(4, state, headroom, headroom),
            (1, 0)
        );
        assert_eq!(
            clamp_mlx_extra_sessions(4, state, headroom - 1, headroom),
            (1, 0)
        );
    }

    #[test]
    fn admit_extra_sessions_and_env_helper_validate_charges_and_default() {
        let unset = ["UNSET_TEST_MLX", "MAX_SEQS_999"].join("_");
        assert_eq!(env_mlx_max_seqs(&unset).unwrap(), 1);
        let device = DeviceBudget::new(4 << 30).unwrap();
        let state = 256 << 20;
        let headroom = 384 << 20;
        let base_charges = vec![("weights", 2 << 30), ("session_state_bytes", state)];

        let mut single = base_charges.clone();
        let (admitted_1, rem_1) =
            admit_extra_sessions(device, &mut single, "fixture", 1, headroom).unwrap();
        assert_eq!((admitted_1, rem_1), (1, (2 << 30) - state));
        assert_eq!(single.len(), base_charges.len());

        let mut multi = base_charges.clone();
        let (admitted_4, rem_4) =
            admit_extra_sessions(device, &mut multi, "fixture", 4, headroom).unwrap();
        assert_eq!(admitted_4, 4);
        assert_eq!(rem_4, (2 << 30) - 4 * state);
        assert_eq!(
            multi.last().copied(),
            Some(("extra_sessions_state_bytes", 3 * state))
        );

        let tight = DeviceBudget::new((2 << 30) + 2 * state + headroom).unwrap();
        let mut clamped = base_charges.clone();
        let (admitted_c, rem_c) =
            admit_extra_sessions(tight, &mut clamped, "fixture", 4, headroom).unwrap();
        assert_eq!((admitted_c, rem_c), (2, headroom));
        assert_eq!(
            clamped.last().copied(),
            Some(("extra_sessions_state_bytes", state))
        );

        let mut missing = vec![("weights", 2 << 30)];
        let (admitted_m, rem_m) =
            admit_extra_sessions(device, &mut missing, "fixture", 4, headroom).unwrap();
        assert_eq!((admitted_m, rem_m), (1, 2 << 30));
        assert_eq!(missing.len(), 1);
    }
}
