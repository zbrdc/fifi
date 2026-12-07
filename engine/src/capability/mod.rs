//! Hardware capability reporting and model preflight: what this build can
//! serve, on this machine, before any model is loaded.
//!
//! This module only composes facts the engine already measures or checks
//! elsewhere (device queries in `kernels::cuda`, the family settings
//! validators, the tokenizer pins, the KV sizing authority, the shared
//! `MemoryPolicy`). It introduces no second memory planner and no second
//! compatibility rule: where a load-time check exists, preflight calls the
//! same function the loader calls, so the two cannot drift apart.
//!
//! Evidence classes, the rule of `family::qwen::qwen36::cuda::placement` applied
//! here too: every reported number is labeled. `Measured` was read from the
//! machine just now (free VRAM, available RAM, file sizes). `Property`
//! comes from a device or checkpoint descriptor. `CompiledIn` is a fact
//! about this binary. `Derived` is arithmetic over the above (an estimate),
//! and the report says what the arithmetic leaves out. Nothing here is a
//! benchmark result, and nothing is presented as one.
//!
//! Probing is for short-lived diagnostic invocations (`enginesrv doctor`,
//! `enginesrv check`). The CUDA queries latch the backend terminal on a
//! native failure for the rest of the process (`kernels::cuda`), so a
//! serving process must not call `probe`; it already reads the same facts
//! through its own context at load time.

pub mod bundle;
pub mod cli;
pub mod effective;
pub mod inspect;
pub mod preflight;
pub mod probe;
// Gates with its caller: the one load-time tuner is read on the CUDA
// start path; without it the module is tests-only, like the carve rule
// in `flash_next::settings`.
#[cfg(any(test, all(feature = "native-cuda", target_os = "linux")))]
pub mod tuning;

use serde::Serialize;

/// One probed value, or why it could not be probed. Unavailable is a
/// first-class answer: a report states it instead of guessing.
///
/// The JSON shape is written by hand (`evidence` plus `value` or `reason`).
/// A derived internally tagged enum cannot serialize either variant here:
/// serde refuses a tagged newtype variant whose payload is a scalar, so
/// `doctor --json` panicked on every build, and on a build with no backend
/// every CUDA fact is `Unavailable`. The hand-written form is uniform for
/// every `T`.
#[derive(Clone, Debug, PartialEq)]
pub enum Probe<T> {
    /// Read from the machine during this probe.
    Measured(T),
    /// The probe could not produce a value; the string says why.
    Unavailable(String),
}

impl<T: Serialize> Serialize for Probe<T> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct as _;
        match self {
            Probe::Measured(value) => {
                let mut state = serializer.serialize_struct("Probe", 2)?;
                state.serialize_field("evidence", "measured")?;
                state.serialize_field("value", value)?;
                state.end()
            }
            Probe::Unavailable(reason) => {
                let mut state = serializer.serialize_struct("Probe", 2)?;
                state.serialize_field("evidence", "unavailable")?;
                state.serialize_field("reason", reason)?;
                state.end()
            }
        }
    }
}

impl<T> Probe<T> {
    pub fn as_ref(&self) -> Option<&T> {
        match self {
            Probe::Measured(value) => Some(value),
            Probe::Unavailable(_) => None,
        }
    }

    pub fn reason(&self) -> Option<&str> {
        match self {
            Probe::Measured(_) => None,
            Probe::Unavailable(reason) => Some(reason),
        }
    }
}

/// The one-line rendering of an engine error. `EngError` has no
/// `Display` by design (each surface renders it its own way, e.g.
/// `server::run::describe`); diagnostics use the message itself, with the
/// backend operation kept because it names the failing subsystem.
pub(crate) fn describe_error(error: &crate::EngError) -> String {
    error.describe()
}

/// GiB with two decimals, the unit every rendered report uses for memory.
pub fn gib(bytes: u64) -> String {
    format!("{:.2} GiB", bytes as f64 / (1u64 << 30) as f64)
}

/// MiB with no decimals, for smaller quantities such as fixed state.
pub fn mib(bytes: u64) -> String {
    format!("{:.0} MiB", bytes as f64 / (1u64 << 20) as f64)
}

/// Threads and best SIMD ISA of this host: the CUDA start's tuner line reads both figures.
#[cfg_attr(
    not(all(feature = "native-cuda", target_os = "linux")),
    allow(dead_code, reason = "its caller is compiled with the CUDA backend")
)]
pub(crate) fn host_side() -> (u32, String) {
    (
        std::thread::available_parallelism()
            .map(|n| n.get() as u32)
            .unwrap_or(1),
        cpu_isa(),
    )
}

/// The best SIMD ISA of this host, a detection result on every architecture.
pub(crate) fn cpu_isa() -> String {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f") {
            return "avx512".into();
        }
        if std::arch::is_x86_feature_detected!("avx2") {
            return "avx2".into();
        }
        "sse2".into()
    }
    #[cfg(target_arch = "aarch64")]
    {
        "neon".into()
    }
    #[cfg(all(not(target_arch = "x86_64"), not(target_arch = "aarch64")))]
    {
        "scalar".into()
    }
}

#[cfg(test)]
mod tests {
    use super::{Probe, gib, mib};

    #[test]
    fn probe_reports_value_or_reason_never_both() {
        let measured: Probe<u64> = Probe::Measured(7);
        assert_eq!(measured.as_ref(), Some(&7));
        assert_eq!(measured.reason(), None);
        let missing: Probe<u64> = Probe::Unavailable("no device".into());
        assert_eq!(missing.as_ref(), None);
        assert_eq!(missing.reason(), Some("no device"));
    }

    #[test]
    fn probe_serializes_both_variants_for_scalar_and_struct_payloads() {
        // The shape every diagnostic surface prints: `evidence` names the class, and exactly
        // one of `value` and `reason` follows it.
        let measured =
            serde_json::to_value(Probe::<u64>::Measured(7)).expect("measured serializes");
        assert_eq!(
            measured,
            serde_json::json!({"evidence": "measured", "value": 7})
        );
        let missing = serde_json::to_value(Probe::<u64>::Unavailable("no device".to_string()))
            .expect("unavailable serializes");
        assert_eq!(
            missing,
            serde_json::json!({"evidence": "unavailable", "reason": "no device"})
        );
        // A payload that is itself a map keeps its own fields beside `evidence`.
        let nested = serde_json::to_value(Probe::<serde_json::Value>::Measured(
            serde_json::json!({"rows": 2}),
        ))
        .expect("a map payload serializes");
        assert_eq!(
            nested,
            serde_json::json!({"evidence": "measured", "value": {"rows": 2}})
        );
        // A bool payload: the scalar case a tagged enum also refused.
        let flag = serde_json::to_value(Probe::<bool>::Measured(false)).expect("a bool serializes");
        assert_eq!(
            flag,
            serde_json::json!({"evidence": "measured", "value": false})
        );
    }

    #[test]
    fn byte_rendering_uses_binary_units() {
        assert_eq!(gib(1 << 30), "1.00 GiB");
        assert_eq!(gib(24_576 * 1024 * 1024), "24.00 GiB");
        assert_eq!(mib(65_863_680), "63 MiB");
    }
}
