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
    /// The budget of `memory`, the one value the plan and the load both read: Metal reports the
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

    /// Same budget, with a family-supplied default for the opt-in flag: Inkling text
    /// serving turns automatic sizing on unless the operator sets `FIFI_MLX_AUTO_BUDGET=0`.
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

    /// The budget of a start that sets none and whose resident model does not fit the host
    /// memory: the host budget, which makes the family choose by fit (streaming its routed
    /// experts) instead of importing everything. `None` when the model fits or the memory is
    /// unknown, so a start that fits behaves as it always did.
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

    /// Refuse a model when its mandatory packed payloads alone exceed the
    /// budget left for weights. The loader still charges the full resident
    /// tensors and staging pages after import.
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

/// The packed `.weight` payload bytes that `is_resident` keeps in memory, read from the
/// checkpoint headers alone; `None` on overflow.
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

/// Derived prefix-retention cap: `MacMemory::budget` minus loaded weights (`None` when host memory
/// is unknown — callers must fail closed).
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
            periodic_every: None,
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
}
