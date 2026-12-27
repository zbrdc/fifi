//! Shared Apple Silicon Metal device-profile probe, qualified M4 Max threshold, and tri-state
//! native Metal backend selection policy.
//!
//! Leaf module under `family::step` so family policy modules (such as `family::mellum`) and
//! `family::step::metal_serve` can share the hardware profile check and selection logic without a
//! mutual dependency.

use crate::EngError;

/// Minimum Metal `recommendedMaxWorkingSetSize` (28 GiB) for the qualified 36 GiB+ M4 Max
/// default-on native Metal profile across Qwen3.6, Mellum 2.1, Flint, and Inkling 2 Mini
/// (M4 Max 36 GiB reports 31.0 GiB).
pub(crate) const METAL_QUALIFIED_M4_MAX_MIN_WORKING_SET_BYTES: usize = 28usize << 30;

/// Data-driven qualified default-on Metal hardware profile entry.
///
/// Only physically qualified configurations belong in [`QUALIFIED_METAL_PROFILES`]. Untested
/// Apple Silicon SKUs remain explicit opt-in until real-device qualification completes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct QualifiedMetalProfile {
    pub(crate) label: &'static str,
    pub(crate) device_name_substring: &'static str,
    pub(crate) min_working_set_bytes: usize,
}

/// Qualified default-on native Metal hardware profiles shared across Qwen3.6, Mellum 2.1, Flint,
/// and Inkling 2 Mini.
pub(crate) const QUALIFIED_METAL_PROFILES: &[QualifiedMetalProfile] = &[QualifiedMetalProfile {
    label: "M4 Max",
    device_name_substring: "M4 Max",
    min_working_set_bytes: METAL_QUALIFIED_M4_MAX_MIN_WORKING_SET_BYTES,
}];

/// Shared tri-state native Metal backend selection outcome across model families.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MetalSelection {
    /// Explicit `<env_var>=1` opt-in.
    ExplicitOptIn,
    /// Automatic default-on for a matching entry in [`QUALIFIED_METAL_PROFILES`].
    QualifiedProfileDefault(&'static str),
    /// Explicit `<env_var>=0` rollback or disable.
    ExplicitRollback,
    /// Native Metal unavailable or outside the qualified automatic envelope.
    Unavailable(&'static str),
}

impl MetalSelection {
    /// Returns `true` for selections that run the native Metal backend.
    #[allow(dead_code)]
    pub(crate) fn use_metal(self) -> bool {
        matches!(self, Self::ExplicitOptIn | Self::QualifiedProfileDefault(_))
    }

    /// Formats a startup log label for this selection. `rollback_target` names the fallback
    /// backend (such as `Some("MLX")`) or `None` for Metal-only loaders.
    #[cfg_attr(
        not(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")),
        allow(dead_code)
    )]
    pub(crate) fn label(self, env_var: &str, rollback_target: Option<&str>) -> String {
        match self {
            Self::ExplicitOptIn => format!("explicit {env_var}=1"),
            Self::QualifiedProfileDefault(profile) => match rollback_target {
                Some(target) => {
                    format!(
                        "default-on [qualified {profile}; set {env_var}=0 to roll back to {target}]"
                    )
                }
                None => format!("default-on [qualified {profile}; set {env_var}=0 to disable]"),
            },
            Self::ExplicitRollback => match rollback_target {
                Some(_) => format!("rollback {env_var}=0"),
                None => format!("disabled {env_var}=0"),
            },
            Self::Unavailable(why) => why.to_owned(),
        }
    }
}

/// Family-supplied policy parameters and messages for [`resolve_metal_selection`] and
/// [`probe_metal_backend`]. Set `qualified_default_context` to `0` for always-opt-in backends.
#[derive(Clone, Copy)]
pub(crate) struct MetalSelectionPolicy {
    pub(crate) env_var: &'static str,
    pub(crate) qualified_default_context: u32,
    pub(crate) require_native_for_opt_in: bool,
    pub(crate) non_metal: &'static str,
    pub(crate) over_context: &'static str,
    pub(crate) no_device: &'static str,
    pub(crate) outside_profile: &'static str,
    pub(crate) rollback: &'static str,
}

impl MetalSelectionPolicy {
    /// Builds a policy that stays opt-in across all hardware and context limits.
    pub(crate) const fn opt_in_only(
        env_var: &'static str,
        non_metal: &'static str,
        opt_in_required: &'static str,
        rollback: &'static str,
    ) -> Self {
        Self {
            env_var,
            qualified_default_context: 0,
            require_native_for_opt_in: false,
            non_metal,
            over_context: opt_in_required,
            no_device: opt_in_required,
            outside_profile: opt_in_required,
            rollback,
        }
    }
}

/// Evaluates the tri-state native Metal selection policy (`1`, `0`, or unset/empty default).
/// `extra_default_blocker` carries any family-specific precondition that keeps the default off.
pub(crate) fn resolve_metal_selection(
    policy: &MetalSelectionPolicy,
    native_metal: bool,
    env_flag: Option<&str>,
    effective_context_limit: u32,
    extra_default_blocker: Option<&'static str>,
    device_profile: Option<(&str, usize)>,
) -> Result<MetalSelection, EngError> {
    if !native_metal && !policy.require_native_for_opt_in {
        return Ok(MetalSelection::Unavailable(policy.non_metal));
    }
    match env_flag.map(str::trim) {
        Some("1") => {
            if !native_metal {
                return Err(EngError::BadRequest(policy.non_metal.to_owned()));
            }
            Ok(MetalSelection::ExplicitOptIn)
        }
        Some("0") => Ok(MetalSelection::ExplicitRollback),
        None | Some("") => {
            if !native_metal {
                return Ok(MetalSelection::Unavailable(policy.non_metal));
            }
            if policy.qualified_default_context == 0
                || effective_context_limit > policy.qualified_default_context
            {
                return Ok(MetalSelection::Unavailable(policy.over_context));
            }
            if let Some(reason) = extra_default_blocker {
                return Ok(MetalSelection::Unavailable(reason));
            }
            let Some((device_name, working_set_bytes)) = device_profile else {
                return Ok(MetalSelection::Unavailable(policy.no_device));
            };
            if let Some(profile) = match_qualified_metal_profile(device_name, working_set_bytes) {
                Ok(MetalSelection::QualifiedProfileDefault(profile.label))
            } else {
                Ok(MetalSelection::Unavailable(policy.outside_profile))
            }
        }
        Some(other) => Err(EngError::BadRequest(format!(
            "engine config: {} must be 0 or 1, got {other:?}",
            policy.env_var
        ))),
    }
}

/// Converts [`MetalSelection::ExplicitRollback`] and [`MetalSelection::Unavailable`] into
/// [`EngError::BadRequest`] for Metal-only loaders.
pub(crate) fn check_metal_selection(
    selection: MetalSelection,
    rollback_msg: &str,
) -> Result<MetalSelection, EngError> {
    match selection {
        MetalSelection::ExplicitOptIn | MetalSelection::QualifiedProfileDefault(_) => Ok(selection),
        MetalSelection::ExplicitRollback => Err(EngError::BadRequest(rollback_msg.to_owned())),
        MetalSelection::Unavailable(msg) => Err(EngError::BadRequest(msg.to_owned())),
    }
}

/// Evaluates `policy` against the live build flags, `raw_env` (read directly at the call site so
/// config inventory tracks each env literal), and the Metal device profile. Skips device probing
/// on non-Metal builds, explicit overrides, and contexts above the ceiling.
pub(crate) fn probe_metal_backend(
    policy: &MetalSelectionPolicy,
    raw_env: Option<&str>,
    context_limit: Option<u32>,
    default_context_limit: u32,
) -> Result<MetalSelection, EngError> {
    let native_metal = cfg!(all(
        feature = "native-metal",
        target_os = "macos",
        target_arch = "aarch64"
    ));
    let trimmed = raw_env.map(str::trim).filter(|s| !s.is_empty());
    let effective_context = context_limit.unwrap_or(default_context_limit);
    let need_probe = native_metal
        && trimmed.is_none()
        && policy.qualified_default_context > 0
        && effective_context <= policy.qualified_default_context;
    let profile = need_probe.then(probe_metal_device_profile).flatten();
    let selection = resolve_metal_selection(
        policy,
        native_metal,
        trimmed,
        effective_context,
        None,
        profile.as_ref().map(|(n, w)| (n.as_str(), *w)),
    )?;
    check_metal_selection(selection, policy.rollback)
}

/// Matches `(device_name, working_set_bytes)` against `profiles`, returning the first entry
/// whose device-name substring matches and whose minimum working set is satisfied.
pub(crate) fn match_qualified_metal_profile_in<'a>(
    profiles: &'a [QualifiedMetalProfile],
    device_name: &str,
    working_set_bytes: usize,
) -> Option<&'a QualifiedMetalProfile> {
    profiles.iter().find(|profile| {
        device_name.contains(profile.device_name_substring)
            && working_set_bytes >= profile.min_working_set_bytes
    })
}

/// Returns the matching entry from [`QUALIFIED_METAL_PROFILES`] when `(device_name,
/// working_set_bytes)` satisfies a physically qualified default-on Metal profile.
pub(crate) fn match_qualified_metal_profile(
    device_name: &str,
    working_set_bytes: usize,
) -> Option<&'static QualifiedMetalProfile> {
    match_qualified_metal_profile_in(QUALIFIED_METAL_PROFILES, device_name, working_set_bytes)
}

/// Probes the active Metal device name and `recommendedMaxWorkingSetSize` on Apple Silicon
/// `native-metal` builds, returning `None` on non-Metal builds or if Metal is unavailable.
pub(crate) fn probe_metal_device_profile() -> Option<(String, usize)> {
    #[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
    {
        crate::kernels::metal::MetalContext::new()
            .ok()
            .and_then(|ctx| {
                let name = ctx.device_name().ok()?;
                let working_set = ctx.recommended_max_working_set_size().ok()?;
                Some((name, working_set))
            })
    }
    #[cfg(not(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")))]
    {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const OPT_IN_ONLY: MetalSelectionPolicy = MetalSelectionPolicy {
        env_var: "FIFI_TEST_METAL",
        qualified_default_context: 0,
        require_native_for_opt_in: true,
        non_metal: "non-metal",
        over_context: "opt-in required",
        no_device: "no device",
        outside_profile: "outside profile",
        rollback: "disabled by FIFI_TEST_METAL=0",
    };

    #[test]
    fn shared_metal_selection_handles_opt_in_only_and_labels() {
        let m4_max = Some(("Apple M4 Max", 31usize << 30));
        assert_eq!(
            resolve_metal_selection(&OPT_IN_ONLY, true, None, 1_024, None, m4_max).unwrap(),
            MetalSelection::Unavailable("opt-in required")
        );
        assert_eq!(
            resolve_metal_selection(&OPT_IN_ONLY, false, Some("0"), 1_024, None, None).unwrap(),
            MetalSelection::ExplicitRollback
        );
        assert!(
            resolve_metal_selection(&OPT_IN_ONLY, false, Some("1"), 1_024, None, None).is_err()
        );
        assert_eq!(
            resolve_metal_selection(&OPT_IN_ONLY, false, None, 1_024, None, m4_max).unwrap(),
            MetalSelection::Unavailable("non-metal")
        );
        assert!(MetalSelection::ExplicitOptIn.use_metal());
        assert!(MetalSelection::QualifiedProfileDefault("M4 Max").use_metal());
        assert!(!MetalSelection::ExplicitRollback.use_metal());
        assert!(!MetalSelection::Unavailable("x").use_metal());
        assert_eq!(
            MetalSelection::ExplicitOptIn.label("FIFI_TEST_METAL", None),
            "explicit FIFI_TEST_METAL=1"
        );
        assert_eq!(
            MetalSelection::QualifiedProfileDefault("M4 Max").label("FIFI_TEST_METAL", Some("MLX")),
            "default-on [qualified M4 Max; set FIFI_TEST_METAL=0 to roll back to MLX]"
        );
        assert_eq!(
            MetalSelection::QualifiedProfileDefault("M4 Max").label("FIFI_TEST_METAL", None),
            "default-on [qualified M4 Max; set FIFI_TEST_METAL=0 to disable]"
        );
        // Untested SKUs stay opt-in on the live table even with larger working sets.
        let policy = MetalSelectionPolicy {
            qualified_default_context: 32_768,
            ..OPT_IN_ONLY
        };
        for (name, ws) in [
            ("Apple M3 Max", 16usize << 30),
            ("Apple M3 Max", 96usize << 30),
            ("Apple M4 Pro", 36usize << 30),
            ("Apple M5 Max", 128usize << 30),
        ] {
            assert_eq!(
                resolve_metal_selection(&policy, true, None, 1_024, None, Some((name, ws)))
                    .unwrap(),
                MetalSelection::Unavailable("outside profile"),
                "{name} {ws}"
            );
        }
        // Synthetic profile table matches non-M4-Max entries purely by data.
        const SYNTH_PROFILES: &[QualifiedMetalProfile] = &[QualifiedMetalProfile {
            label: "Synth Gen2",
            device_name_substring: "Synth Gen2",
            min_working_set_bytes: 48usize << 30,
        }];
        assert_eq!(
            match_qualified_metal_profile_in(SYNTH_PROFILES, "Vendor Synth Gen2", 48usize << 30)
                .map(|p| p.label),
            Some("Synth Gen2")
        );
        assert_eq!(
            match_qualified_metal_profile_in(
                SYNTH_PROFILES,
                "Vendor Synth Gen2",
                (48usize << 30) - 1
            ),
            None
        );
        assert_eq!(
            MetalSelection::QualifiedProfileDefault("Synth Gen2")
                .label("FIFI_TEST_METAL", Some("MLX")),
            "default-on [qualified Synth Gen2; set FIFI_TEST_METAL=0 to roll back to MLX]"
        );
        assert_eq!(
            MetalSelection::ExplicitRollback.label("FIFI_TEST_METAL", Some("MLX")),
            "rollback FIFI_TEST_METAL=0"
        );
        assert_eq!(
            MetalSelection::ExplicitRollback.label("FIFI_TEST_METAL", None),
            "disabled FIFI_TEST_METAL=0"
        );
    }
}
