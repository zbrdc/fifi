//! How a start chooses between the shared step and its family's specialist executor. This module
//! covers the switch that forces either one and the reasons the shared step cannot serve a start.
//! It also covers the one startup line that names the path, the reason, and whether saved prefixes
//! persist to disk.

use crate::{EngError, family::kv_disk::Plan};

/// The effective on-disk prefix persistence of one start, as `kv_disk::plan` resolves it: the
/// config member, then the environment override, then the build default. Routing reads this,
/// never the mere presence of a `kv_cache` key.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Persistence {
    /// No prefix reaches the disk, and why.
    Off(String),
    /// Prefixes persist to disk. The value names what asked for it (`config`, `environment`,
    /// or `default`).
    On(&'static str),
}

impl Persistence {
    /// The persistence of a start whose disk tier `plan` resolved.
    pub(crate) fn of(plan: &Plan) -> Self {
        match plan {
            Plan::Off(reason) => Self::Off(reason.clone()),
            Plan::On { origin, .. } => Self::On(origin),
        }
    }

    /// The words a startup line uses for this state.
    pub(crate) fn describe(&self) -> String {
        match self {
            Self::Off(reason) => format!("off ({reason})"),
            Self::On(origin) => format!("on (from {origin})"),
        }
    }
}

/// The two backends a family's starts choose between. The fields hold the switch that forces either
/// one, the label its startup line starts with, and the specialist's name in that line.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Backends {
    /// The environment switch: unset chooses, `1` forces the shared step, `0` the specialist.
    pub(crate) var: &'static str,
    /// The first words of the startup line.
    pub(crate) label: &'static str,
    /// The specialist executor, as the startup line names it.
    pub(crate) specialist: &'static str,
}

/// The backend one start routes to, and why (the startup line says both).
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Route {
    pub(crate) shared: bool,
    pub(crate) reason: String,
    backends: &'static Backends,
}

impl Route {
    /// The startup diagnostic: the path, its reason, and whether disk persistence is active.
    pub(crate) fn line(&self, disk: &Persistence) -> String {
        let path = if self.shared {
            "shared LoopStep"
        } else {
            self.backends.specialist
        };
        format!(
            "{}: execution path {path} ({}); kv disk persistence {}",
            self.backends.label,
            self.reason,
            disk.describe()
        )
    }
}

/// Parses the switch of `backends`: unset is `None`, `"1"` forces the shared step, `"0"` the
/// specialist, and any other value is refused.
pub(crate) fn wanted(backends: &Backends, value: Option<&str>) -> Result<Option<bool>, EngError> {
    match value {
        None => Ok(None),
        Some("0") => Ok(Some(false)),
        Some("1") => Ok(Some(true)),
        Some(other) => Err(EngError::BadRequest(format!(
            "engine config: {} must be 0 or 1, got {other:?}",
            backends.var
        ))),
    }
}

/// Resolves the [`Route`] of one start whose switch reads `value`. `reasons` lists what the shared
/// step does not support in it:
/// - unset: the shared step for empty `reasons`, otherwise the specialist with the reasons.
/// - `"0"`: the specialist.
/// - `"1"`: the shared step for empty `reasons`, otherwise `BadRequest` naming every reason rather
///   than silently dropping requested behavior.
pub(crate) fn choose(
    backends: &'static Backends,
    value: Option<&str>,
    reasons: &[&str],
    disk: &Persistence,
) -> Result<Route, EngError> {
    let var = backends.var;
    let route = |shared: bool, reason: String| Route {
        shared,
        reason,
        backends,
    };
    match wanted(backends, value)? {
        Some(false) => Ok(route(false, format!("{var}=0"))),
        Some(true) if reasons.is_empty() => Ok(route(true, format!("{var}=1"))),
        Some(true) => {
            let disk_hint = if matches!(disk, Persistence::On(_)) {
                "; FIFI_KV_CACHE=0 or kv_cache.enabled=false turns the disk tier off"
            } else {
                ""
            };
            Err(EngError::BadRequest(format!(
                "engine config: {var}=1 requested shared LoopStep, which does not support {}; unset {var} to auto-select the specialist backend or set {var}=0{disk_hint}",
                reasons.join(", ")
            )))
        }
        None if reasons.is_empty() => Ok(route(true, "default for this configuration".into())),
        None => Ok(route(
            false,
            format!("shared LoopStep does not support: {}", reasons.join(", ")),
        )),
    }
}

/// Chooses the backend of one start as [`choose`] does, writes its startup line, and returns
/// whether the shared step serves it.
pub(crate) fn select(
    backends: &'static Backends,
    value: Option<&str>,
    reasons: &[&str],
    disk: &Persistence,
) -> Result<bool, EngError> {
    let route = choose(backends, value, reasons, disk)?;
    eprintln!("{}", route.line(disk));
    Ok(route.shared)
}

/// Why a shared start whose disk persistence is `disk` would keep no disk tier, or nothing for a
/// start that keeps one. Only the pooled card step (`pools`) has a disk tier. Dormant KV recall
/// (`dormant`) keeps part of the cache where a prefix snapshot does not reach.
pub(crate) fn disk_refusal(disk: &Persistence, pools: bool, dormant: bool) -> Option<&'static str> {
    if !matches!(disk, Persistence::On(_)) {
        None
    } else if !pools {
        Some("on-disk prefix cache with a single session")
    } else if dormant {
        Some("on-disk prefix cache with dormant KV recall")
    } else {
        None
    }
}

/// Whether the environment arms dormant KV recall in a mode that blocks on-disk prefix persistence
/// on shared `LoopStep`. Linear dormant recall without GPU CoW keeps cold blocks outside linear
/// snapshots. Unified `FIFI_HONEYCOMB_GPU_COW=1` with exact 128-token local dormant recall persists
/// hot and cold blocks through Honeycomb `SessionParkStore`.
pub(crate) fn dormant_recall_requested() -> bool {
    let Ok(Some(config)) = crate::family::step::dormant_exec::DormantExecConfig::from_env() else {
        return false;
    };
    let unified_cow_exact = config.mode == crate::family::step::dormant_exec::DormantMode::Exact
        && config.block_tokens == 128
        && config.peer.is_none()
        && crate::family::session_park::gpu_cow_wanted_with_default(false).unwrap_or(false);
    !unified_cow_exact
}

#[cfg(test)]
mod tests {
    use super::*;

    static TEST: Backends = Backends {
        var: "FIFI_TEST_SHARED_STEP",
        label: "test cuda",
        specialist: "specialist TestStep",
    };

    #[test]
    fn the_switch_is_unset_zero_or_one() {
        assert_eq!(wanted(&TEST, None).expect("unset"), None);
        assert_eq!(wanted(&TEST, Some("0")).expect("zero"), Some(false));
        assert_eq!(wanted(&TEST, Some("1")).expect("one"), Some(true));
        assert_eq!(
            wanted(&TEST, Some("yes")),
            Err(EngError::BadRequest(
                "engine config: FIFI_TEST_SHARED_STEP must be 0 or 1, got \"yes\"".into()
            ))
        );
    }

    #[test]
    fn the_three_outcomes_name_their_reason_and_the_disk_state() {
        let on = Persistence::On("default");
        let off = Persistence::Off("prefix reuse is off".into());
        let auto = choose(&TEST, None, &[], &on).expect("supported");
        assert!(auto.shared);
        assert_eq!(
            auto.line(&on),
            "test cuda: execution path shared LoopStep (default for this configuration); kv disk persistence on (from default)"
        );
        let fallback = choose(&TEST, None, &["tiered experts"], &off).expect("falls back");
        assert!(!fallback.shared);
        assert_eq!(
            fallback.line(&off),
            "test cuda: execution path specialist TestStep (shared LoopStep does not support: tiered experts); kv disk persistence off (prefix reuse is off)"
        );
        let opted_out = choose(&TEST, Some("0"), &[], &on).expect("opt out");
        assert!(!opted_out.shared);
        assert_eq!(opted_out.reason, "FIFI_TEST_SHARED_STEP=0");
        let forced = choose(&TEST, Some("1"), &[], &on).expect("forced");
        assert!(forced.shared);
        assert_eq!(forced.reason, "FIFI_TEST_SHARED_STEP=1");
        // A forced start the shared step cannot serve names every reason; with the disk on, the
        // refusal also says how to turn the disk tier off.
        let refused = choose(
            &TEST,
            Some("1"),
            &["tiered experts", "host KV offload"],
            &on,
        );
        assert_eq!(
            refused,
            Err(EngError::BadRequest(
                "engine config: FIFI_TEST_SHARED_STEP=1 requested shared LoopStep, which does not support tiered experts, host KV offload; unset FIFI_TEST_SHARED_STEP to auto-select the specialist backend or set FIFI_TEST_SHARED_STEP=0; FIFI_KV_CACHE=0 or kv_cache.enabled=false turns the disk tier off".into()
            ))
        );
        assert_eq!(
            choose(&TEST, Some("1"), &["tiered experts"], &off),
            Err(EngError::BadRequest(
                "engine config: FIFI_TEST_SHARED_STEP=1 requested shared LoopStep, which does not support tiered experts; unset FIFI_TEST_SHARED_STEP to auto-select the specialist backend or set FIFI_TEST_SHARED_STEP=0".into()
            ))
        );
    }

    #[test]
    fn only_a_pooled_start_without_dormant_recall_keeps_a_disk_tier() {
        let on = Persistence::On("config");
        assert_eq!(
            disk_refusal(&on, false, false),
            Some("on-disk prefix cache with a single session")
        );
        assert_eq!(
            disk_refusal(&on, true, true),
            Some("on-disk prefix cache with dormant KV recall")
        );
        assert_eq!(disk_refusal(&on, true, false), None);
        let off = Persistence::Off("FIFI_KV_CACHE is off".into());
        assert_eq!(disk_refusal(&off, false, true), None);
    }
}
