//! Mellum 2.1 (`mellum2_1` / GGUF `general.architecture == "mellum"`) identity and Metal
//! serving policy.
//!
//! Extracted from `family::step::metal_serve` so Mellum constants, hardware qualification
//! envelopes, and explicit rollback semantics live in a declared family module rather than inside
//! shared step infrastructure.

#[cfg(test)]
mod metal_selection_tests;
pub(crate) mod serve;

use crate::EngError;
use crate::family::step::metal_profile::{
    MetalSelection, MetalSelectionPolicy, probe_metal_backend,
};
#[cfg(test)]
use crate::family::step::metal_profile::{check_metal_selection, resolve_metal_selection};

/// Registered family name for Mellum 2.1 native Metal serving.
pub(crate) const FAMILY: &str = "mellum2_1";

/// GGUF `general.architecture` identifier for Mellum 2.1 checkpoints.
#[cfg_attr(
    not(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")),
    allow(dead_code)
)]
pub(crate) const ARCH: &str = "mellum";

/// Default context limit for serving Mellum 2.1 via native Metal without an explicit config value.
pub(crate) const DEFAULT_CONTEXT_LIMIT: u32 = 32_768;

/// Maximum context limit qualified for default-on Mellum 2.1 native Metal serving on M4 Max.
/// Contexts above 32,768 up to [`MAX_CONTEXT_LIMIT`] remain explicit opt-in via
/// `FIFI_MELLUM_METAL=1`.
pub(crate) const QUALIFIED_DEFAULT_CONTEXT_LIMIT: u32 = 32_768;

/// Maximum native context limit admitted by the Mellum 2.1 native Metal serving launcher.
#[cfg_attr(
    not(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")),
    allow(dead_code)
)]
pub(crate) const MAX_CONTEXT_LIMIT: u32 = 131_072;

pub(crate) const METAL_ENV: &str = "FIFI_MELLUM_METAL";

const METAL_POLICY: MetalSelectionPolicy = MetalSelectionPolicy {
    env_var: METAL_ENV,
    qualified_default_context: QUALIFIED_DEFAULT_CONTEXT_LIMIT,
    require_native_for_opt_in: false,
    non_metal: "mellum2_1 serving requires --features native-metal on Apple Silicon (default-on on qualified M4 Max through 32,768 context, or set FIFI_MELLUM_METAL=1)",
    over_context: "mellum2_1 native Metal serving above 32,768 context requires FIFI_MELLUM_METAL=1",
    no_device: "mellum2_1 native Metal serving requires FIFI_MELLUM_METAL=1 (Metal device unavailable)",
    outside_profile: "mellum2_1 native Metal serving requires FIFI_MELLUM_METAL=1 outside the qualified M4 Max >= 28 GiB profile",
    rollback: "mellum2_1 native Metal serving disabled by FIFI_MELLUM_METAL=0; unset FIFI_MELLUM_METAL on qualified M4 Max or set FIFI_MELLUM_METAL=1 to enable",
};

/// Pure backend selection policy for Mellum 2.1 (`mellum2_1`) native Metal serving:
/// - Non-Metal builds are always refused regardless of `FIFI_MELLUM_METAL`.
/// - `FIFI_MELLUM_METAL=1`: explicit opt-in on any Apple Silicon `native-metal` build/context.
/// - `FIFI_MELLUM_METAL=0`: explicit rollback/disable on all hardware and contexts.
/// - Unset/empty: promote to native Metal automatically for `effective_context_limit <= 32_768`
///   and a host that matches the qualified Apple M4 Max profile (`>= 28 GiB` working set).
#[cfg(test)]
pub(crate) fn resolve_mellum_metal_selection(
    native_metal: bool,
    env_flag: Option<&str>,
    effective_context_limit: u32,
    device_profile: Option<(&str, usize)>,
) -> Result<MetalSelection, EngError> {
    resolve_metal_selection(
        &METAL_POLICY,
        native_metal,
        env_flag,
        effective_context_limit,
        None,
        device_profile,
    )
}

#[cfg(test)]
pub(crate) fn check_mellum_selection(
    selection: MetalSelection,
) -> Result<MetalSelection, EngError> {
    check_metal_selection(selection, METAL_POLICY.rollback)
}

/// Validates that Mellum 2.1 native Metal serving is available on this build. The function also
/// validates an opt-in via `FIFI_MELLUM_METAL=1` or an automatic promotion on the qualified M4 Max
/// profile (`<= 32K`).
pub(crate) fn check_mellum_backend(context_limit: Option<u32>) -> Result<MetalSelection, EngError> {
    let raw = std::env::var(METAL_ENV).ok();
    probe_metal_backend(
        &METAL_POLICY,
        raw.as_deref(),
        context_limit,
        DEFAULT_CONTEXT_LIMIT,
    )
}
