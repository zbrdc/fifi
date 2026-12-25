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
use crate::family::step::metal_profile::{is_qualified_m4_max_profile, probe_metal_device_profile};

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

/// Backend selection outcome for Mellum 2.1 (`mellum2_1`) native Metal serving.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MellumMetalSelection {
    /// Explicit `FIFI_MELLUM_METAL=1` opt-in.
    ExplicitOptIn,
    /// Automatic default-on for qualified M4 Max configurations through 32K context.
    QualifiedM4MaxDefault,
    /// Explicit `FIFI_MELLUM_METAL=0` rollback/disable.
    ExplicitRollback,
    /// Native Metal unavailable or outside the qualified M4 Max `<= 32,768` profile.
    RequiresOptIn(&'static str),
}

impl MellumMetalSelection {
    #[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::ExplicitOptIn => "explicit FIFI_MELLUM_METAL=1",
            Self::QualifiedM4MaxDefault => {
                "default-on [qualified M4 Max; set FIFI_MELLUM_METAL=0 to disable]"
            }
            Self::ExplicitRollback => "disabled FIFI_MELLUM_METAL=0",
            Self::RequiresOptIn(why) => why,
        }
    }
}

/// Pure backend selection policy for Mellum 2.1 (`mellum2_1`) native Metal serving:
/// - Non-Metal builds are always refused regardless of `FIFI_MELLUM_METAL`.
/// - `FIFI_MELLUM_METAL=1`: explicit opt-in on any Apple Silicon `native-metal` build/context.
/// - `FIFI_MELLUM_METAL=0`: explicit rollback/disable on all hardware and contexts.
/// - Unset/empty: promote to native Metal automatically for `effective_context_limit <= 32_768`
///   and a host that matches the qualified Apple M4 Max profile (`>= 28 GiB` working set).
pub(crate) fn resolve_mellum_metal_selection(
    native_metal: bool,
    env_flag: Option<&str>,
    effective_context_limit: u32,
    device_profile: Option<(&str, usize)>,
) -> Result<MellumMetalSelection, EngError> {
    if !native_metal {
        return Ok(MellumMetalSelection::RequiresOptIn(
            "mellum2_1 serving requires --features native-metal on Apple Silicon (default-on on qualified M4 Max through 32,768 context, or set FIFI_MELLUM_METAL=1)",
        ));
    }
    match env_flag.map(str::trim) {
        Some("1") => Ok(MellumMetalSelection::ExplicitOptIn),
        Some("0") => Ok(MellumMetalSelection::ExplicitRollback),
        None | Some("") => {
            if effective_context_limit > QUALIFIED_DEFAULT_CONTEXT_LIMIT {
                return Ok(MellumMetalSelection::RequiresOptIn(
                    "mellum2_1 native Metal serving above 32,768 context requires FIFI_MELLUM_METAL=1",
                ));
            }
            let Some((device_name, working_set_bytes)) = device_profile else {
                return Ok(MellumMetalSelection::RequiresOptIn(
                    "mellum2_1 native Metal serving requires FIFI_MELLUM_METAL=1 (Metal device unavailable)",
                ));
            };
            if is_qualified_m4_max_profile(device_name, working_set_bytes) {
                Ok(MellumMetalSelection::QualifiedM4MaxDefault)
            } else {
                Ok(MellumMetalSelection::RequiresOptIn(
                    "mellum2_1 native Metal serving requires FIFI_MELLUM_METAL=1 outside the qualified M4 Max >= 28 GiB profile",
                ))
            }
        }
        Some(other) => Err(EngError::BadRequest(format!(
            "engine config: FIFI_MELLUM_METAL must be 0 or 1, got {other:?}"
        ))),
    }
}

pub(crate) fn check_mellum_selection(
    selection: MellumMetalSelection,
) -> Result<MellumMetalSelection, EngError> {
    match selection {
        MellumMetalSelection::ExplicitOptIn | MellumMetalSelection::QualifiedM4MaxDefault => {
            Ok(selection)
        }
        MellumMetalSelection::ExplicitRollback => Err(EngError::BadRequest(
            "mellum2_1 native Metal serving disabled by FIFI_MELLUM_METAL=0; unset FIFI_MELLUM_METAL on qualified M4 Max or set FIFI_MELLUM_METAL=1 to enable".to_owned(),
        )),
        MellumMetalSelection::RequiresOptIn(msg) => Err(EngError::BadRequest(msg.to_owned())),
    }
}

/// Validates that Mellum 2.1 native Metal serving is available on this build. The function also
/// validates an opt-in via `FIFI_MELLUM_METAL=1` or an automatic promotion on the qualified M4 Max
/// profile (`<= 32K`).
pub(crate) fn check_mellum_backend(
    context_limit: Option<u32>,
) -> Result<MellumMetalSelection, EngError> {
    let native_metal = cfg!(all(
        feature = "native-metal",
        target_os = "macos",
        target_arch = "aarch64"
    ));
    let raw = std::env::var("FIFI_MELLUM_METAL").ok();
    let effective_context = context_limit.unwrap_or(DEFAULT_CONTEXT_LIMIT);
    let trimmed = raw.as_deref().map(str::trim).filter(|s| !s.is_empty());
    // Fast-path non-Metal builds, explicit env overrides, and contexts above 32K without probing Metal.
    if !native_metal || trimmed.is_some() || effective_context > QUALIFIED_DEFAULT_CONTEXT_LIMIT {
        return check_mellum_selection(resolve_mellum_metal_selection(
            native_metal,
            trimmed,
            effective_context,
            None,
        )?);
    }
    let profile = probe_metal_device_profile();
    let selection = resolve_mellum_metal_selection(
        native_metal,
        None,
        effective_context,
        profile.as_ref().map(|(n, w)| (n.as_str(), *w)),
    )?;
    check_mellum_selection(selection)
}
