//! In-flight cold-prefix coalescing for the shared batching scheduler.
//!
//! Multiple cold requests can arrive concurrently with a compatible shared prefix that is not yet
//! present in `PrefixStore`. For that case, coalescing elects one active prefilling slot as the
//! leader and holds the compatible followers until the leader checkpoints the shared prefix. This
//! eliminates redundant cold prefill computation (`N × L` -> `1 × L`) without requiring a separate
//! GPU copy-on-write path.
//!
//! Coalescing uses tri-state activation (`env_override.unwrap_or(qualified_default)`). Qualified
//! executors and hardware enable coalescing automatically for an unset `FIFI_HONEYCOMB_COALESCE`.
//! The activation retains `FIFI_HONEYCOMB_COALESCE=0|off|false` as an unconditional fail-safe
//! rollback override. It also retains `FIFI_HONEYCOMB_COALESCE=1|on|true` as an explicit opt-in on
//! unqualified paths.

use std::collections::VecDeque;
#[cfg(test)]
use std::ffi::OsStr;

use crate::family::session::SaveKind;
use crate::sched::slo::PrefixCatalogEntry;

/// Environment switch for in-flight cold-prefix coalescing (`1/true/on` or `0/false/off/no`).
pub(crate) const COALESCE_VAR: &str = "FIFI_HONEYCOMB_COALESCE";

/// Default minimum uncached shared prefix length (tokens) required to coalesce a follower behind
/// an in-flight cold leader. Avoids delaying requests that share only short chat-template headers.
pub(crate) const DEFAULT_MIN_COALESCE_TOKENS: usize = 256;

/// Lower clamp for explicit `FIFI_HONEYCOMB_COALESCE_MIN_TOKENS` overrides.
const MIN_ALLOWED_COALESCE_TOKENS: usize = 16;

/// Runtime configuration for in-flight cold-prefix coalescing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CoalesceConfig {
    pub(crate) enabled: bool,
    pub(crate) min_tokens: usize,
}

impl Default for CoalesceConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            min_tokens: DEFAULT_MIN_COALESCE_TOKENS,
        }
    }
}

impl CoalesceConfig {
    /// Parses `FIFI_HONEYCOMB_COALESCE` with default-off polarity (for unqualified executors) and
    /// optional `FIFI_HONEYCOMB_COALESCE_MIN_TOKENS`.
    pub(crate) fn from_env() -> Self {
        Self::from_env_with_default(false)
    }

    /// Parses `FIFI_HONEYCOMB_COALESCE` with tri-state polarity
    /// (`env_override.unwrap_or(qualified_default)`). The parse fails closed to `false` with
    /// a diagnostic warning for a `true` `qualified_default` and an unrecognized
    /// or non-UTF-8 override.
    pub(crate) fn from_env_with_default(qualified_default: bool) -> Self {
        Self::from_env_with_default_and_source(qualified_default).0
    }

    /// Parses `FIFI_HONEYCOMB_COALESCE` once and returns `(config, "env" | "default")`.
    pub(crate) fn from_env_with_default_and_source(
        qualified_default: bool,
    ) -> (Self, &'static str) {
        let override_val = crate::env_switch::read_rollback_override(COALESCE_VAR, false);
        let min_tokens_raw = std::env::var("FIFI_HONEYCOMB_COALESCE_MIN_TOKENS").ok();
        let (cfg, warning, from_env) =
            Self::from_override(override_val, min_tokens_raw.as_deref(), qualified_default);
        if let Some(msg) = warning {
            eprintln!("{msg}");
        }
        (cfg, if from_env { "env" } else { "default" })
    }

    #[cfg(test)]
    pub(crate) fn from_raw(enabled_raw: Option<&str>, min_tokens_raw: Option<&str>) -> Self {
        Self::from_raw_with_default(enabled_raw, min_tokens_raw, false)
    }

    #[cfg(test)]
    pub(crate) fn from_raw_with_default(
        enabled_raw: Option<&str>,
        min_tokens_raw: Option<&str>,
        qualified_default: bool,
    ) -> Self {
        Self::from_os_with_default(
            enabled_raw.map(OsStr::new),
            min_tokens_raw,
            qualified_default,
        )
        .0
    }

    #[cfg(test)]
    pub(crate) fn from_os_with_default(
        enabled_raw: Option<&OsStr>,
        min_tokens_raw: Option<&str>,
        qualified_default: bool,
    ) -> (Self, Option<String>) {
        let (cfg, warning, _) = Self::from_override(
            crate::env_switch::eval_rollback_override_os(COALESCE_VAR, enabled_raw, false),
            min_tokens_raw,
            qualified_default,
        );
        (cfg, warning)
    }

    fn from_override(
        override_val: crate::env_switch::RollbackOverride,
        min_tokens_raw: Option<&str>,
        qualified_default: bool,
    ) -> (Self, Option<String>, bool) {
        let from_env = !matches!(override_val, crate::env_switch::RollbackOverride::Unset);
        let (enabled, warning) = match override_val {
            crate::env_switch::RollbackOverride::Unset => (qualified_default, None),
            crate::env_switch::RollbackOverride::Explicit(flag) => (flag, None),
            crate::env_switch::RollbackOverride::InvalidFailClosed { warning } => (
                false,
                if qualified_default {
                    Some(warning)
                } else {
                    None
                },
            ),
        };
        let min_tokens = min_tokens_raw
            .and_then(|raw| raw.trim().parse::<usize>().ok())
            .map_or(DEFAULT_MIN_COALESCE_TOKENS, |v| {
                v.max(MIN_ALLOWED_COALESCE_TOKENS)
            });
        (
            Self {
                enabled,
                min_tokens,
            },
            warning,
            from_env,
        )
    }
}

/// Read-only view of an active prefilling slot considered as a coalescing leader.
#[derive(Clone, Copy, Debug)]
pub(crate) struct LeaderView<'a> {
    pub(crate) slot_id: u64,
    pub(crate) prompt: &'a [u32],
    pub(crate) prefix_boundary: Option<usize>,
    pub(crate) cursor: usize,
    pub(crate) pending_save_at: Option<usize>,
    pub(crate) retried: bool,
    pub(crate) cancelled: bool,
    pub(crate) tenant_scope: Option<&'a str>,
}

/// Selected leader and exact checkpoint token length for a coalesced follower.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CoalesceMatch {
    pub(crate) leader_id: u64,
    pub(crate) shared_len: usize,
}

/// Exact longest common token prefix length of `a` and `b`.
pub(crate) fn common_prefix_len(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

/// Longest warm prefix already held in the executor's `PrefixStore` catalog that strictly covers
/// a prefix of `prompt` within `tip` (`0 < len <= tip` and `len < prompt.len()`).
pub(crate) fn best_warm_prefix_len(
    catalog: &[PrefixCatalogEntry],
    prompt: &[u32],
    tip: usize,
) -> usize {
    let limit = tip.min(prompt.len().saturating_sub(1));
    if limit == 0 {
        return 0;
    }
    catalog
        .iter()
        .filter(|entry| {
            let len = entry.key.len();
            len > 0 && len <= limit && prompt.starts_with(&entry.key)
        })
        .map(|entry| entry.key.len())
        .max()
        .unwrap_or(0)
}

/// Picks the best in-flight prefilling leader for an incoming cold job.
///
/// Guarantees:
/// - Returns `None` for disabled coalescing, for prefix storage with `0` entries, or for a follower
///   without a reusable `prefix_boundary`.
/// - Never coalesces in the presence of an existing warm entry in `PrefixStore` that already covers
///   within `min_tokens` of the leader's shared prefix.
/// - Never coalesces behind a retried, cancelled, or already-past-checkpoint leader.
/// - Guarantees `shared_len` lies strictly inside both prompts and both `prefix_boundary` limits
///   so the leader's save and the follower's restore both satisfy the `q < prompt.len()` contract.
pub(crate) fn pick_leader(
    leaders: &[LeaderView<'_>],
    follower_prompt: &[u32],
    follower_boundary: Option<usize>,
    follower_tenant_scope: Option<&str>,
    warm_covered: usize,
    prefix_store_entries: usize,
    cfg: CoalesceConfig,
) -> Option<CoalesceMatch> {
    if !cfg.enabled || prefix_store_entries == 0 {
        return None;
    }
    let follower_tip = follower_boundary?;
    let follower_max = follower_tip.min(follower_prompt.len().saturating_sub(1));
    if follower_max < cfg.min_tokens {
        return None;
    }
    let min_needed = warm_covered.saturating_add(cfg.min_tokens);
    let mut best: Option<(CoalesceMatch, usize)> = None;
    for leader in leaders {
        if leader.retried || leader.cancelled || leader.tenant_scope != follower_tenant_scope {
            continue;
        }
        let Some(leader_tip) = leader.prefix_boundary else {
            continue;
        };
        let leader_max = leader_tip.min(leader.prompt.len().saturating_sub(1));
        let bound = follower_max.min(leader_max);
        if bound < min_needed {
            continue;
        }
        let shared_len = common_prefix_len(&leader.prompt[..bound], &follower_prompt[..bound]);
        if shared_len < min_needed {
            continue;
        }
        // Leader must not have already moved past `shared_len` without a pending save at it.
        if leader.cursor >= shared_len && leader.pending_save_at != Some(shared_len) {
            continue;
        }
        let remaining = shared_len.saturating_sub(leader.cursor);
        let candidate = CoalesceMatch {
            leader_id: leader.slot_id,
            shared_len,
        };
        let better = match best {
            None => true,
            Some((prev, prev_rem)) => {
                candidate.shared_len > prev.shared_len
                    || (candidate.shared_len == prev.shared_len && remaining < prev_rem)
            }
        };
        if better {
            best = Some((candidate, remaining));
        }
    }
    best.map(|(matched, _)| matched)
}

/// For a leader's sorted `points` queue without a save point at `at`, inserts a
/// `SaveKind::Block` checkpoint at `at`. The insert preserves the existing `Root`/`Tip` kinds
/// and the ascending order.
pub(crate) fn inject_save_point(points: &mut VecDeque<(usize, SaveKind)>, at: usize) {
    if at == 0 {
        return;
    }
    if points.iter().any(|&(pos, _)| pos == at) {
        return;
    }
    let insert_at = points
        .iter()
        .position(|&(pos, _)| pos > at)
        .unwrap_or(points.len());
    points.insert(insert_at, (at, SaveKind::Block));
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg_on(min_tokens: usize) -> CoalesceConfig {
        CoalesceConfig {
            enabled: true,
            min_tokens,
        }
    }

    fn leader(slot_id: u64, prompt: &[u32], tip: usize, cursor: usize) -> LeaderView<'_> {
        LeaderView {
            slot_id,
            prompt,
            prefix_boundary: Some(tip),
            cursor,
            pending_save_at: None,
            retried: false,
            cancelled: false,
            tenant_scope: None,
        }
    }

    #[test]
    fn config_is_default_off_and_parses_explicit_enable_words() {
        assert!(!CoalesceConfig::from_raw(None, None).enabled);
        assert_eq!(
            CoalesceConfig::from_raw(None, None).min_tokens,
            DEFAULT_MIN_COALESCE_TOKENS
        );
        for off in ["0", "false", "off", "", "no", "maybe"] {
            assert!(!CoalesceConfig::from_raw(Some(off), None).enabled, "{off}");
        }
        for on in ["1", "true", "on", " ON ", "True"] {
            assert!(CoalesceConfig::from_raw(Some(on), None).enabled, "{on}");
        }
        assert_eq!(
            CoalesceConfig::from_raw(Some("1"), Some("4")).min_tokens,
            16
        );
        assert_eq!(
            CoalesceConfig::from_raw(Some("1"), Some("512")).min_tokens,
            512
        );
    }

    #[test]
    fn config_tristate_supports_qualified_default_and_fails_closed_on_rollback() {
        // Qualified path: unset defaults ON.
        let (cfg, warn) = CoalesceConfig::from_os_with_default(None, None, true);
        assert!(cfg.enabled);
        assert!(warn.is_none());

        // Explicit rollback words disarm cleanly without warning.
        for off in ["0", "false", "off", "no", " OFF ", "False"] {
            let (cfg, warn) =
                CoalesceConfig::from_os_with_default(Some(OsStr::new(off)), None, true);
            assert!(!cfg.enabled, "rollback word {off:?} must disable");
            assert!(
                warn.is_none(),
                "valid rollback word {off:?} needs no warning"
            );
        }

        // Explicit enable words keep it ON without warning.
        for on in ["1", "true", "on", " ON ", "True"] {
            let (cfg, warn) =
                CoalesceConfig::from_os_with_default(Some(OsStr::new(on)), None, true);
            assert!(cfg.enabled, "enable word {on:?} must keep ON");
            assert!(warn.is_none());
        }

        // Unrecognized or empty values fail closed to OFF with a diagnostic warning.
        for bad in ["", "maybe", "yes", "2"] {
            let (cfg, warn) =
                CoalesceConfig::from_os_with_default(Some(OsStr::new(bad)), None, true);
            assert!(!cfg.enabled, "bad value {bad:?} must fail closed");
            assert!(
                warn.as_deref().is_some_and(|w| w.contains(COALESCE_VAR)),
                "bad value {bad:?} must emit warning naming {COALESCE_VAR}"
            );
        }

        // Unqualified path: unset stays OFF, explicit enable opts in.
        assert!(!CoalesceConfig::from_raw_with_default(None, None, false).enabled);
        assert!(CoalesceConfig::from_raw_with_default(Some("1"), None, false).enabled);
        assert!(!CoalesceConfig::from_raw_with_default(Some("0"), None, false).enabled);
    }

    #[test]
    fn picks_leader_for_partial_and_exact_prefixes_and_skips_warm_hits() {
        let mut p1: Vec<u32> = (0..100).collect();
        p1.extend(1000..1040);
        let mut p2: Vec<u32> = (0..100).collect();
        p2.extend(2000..2040);

        let leaders = [leader(7, &p1, 130, 32)];
        // Partial match: LCP is 100, strictly inside both prompts and both prefix_boundaries.
        assert_eq!(
            pick_leader(&leaders, &p2, Some(130), None, 0, 4, cfg_on(32)),
            Some(CoalesceMatch {
                leader_id: 7,
                shared_len: 100,
            })
        );
        // Warm prefix already covers 80 tokens -> delta is 20 < min_tokens(32) -> admit directly.
        assert_eq!(
            pick_leader(&leaders, &p2, Some(130), None, 80, 4, cfg_on(32)),
            None
        );
        // Disabled config or zero store capacity never coalesces.
        assert_eq!(
            pick_leader(
                &leaders,
                &p2,
                Some(130),
                None,
                0,
                4,
                CoalesceConfig::default()
            ),
            None
        );
        assert_eq!(
            pick_leader(&leaders, &p2, Some(130), None, 0, 0, cfg_on(32)),
            None
        );
        // No prefix_boundary on follower disables coalescing.
        assert_eq!(
            pick_leader(&leaders, &p2, None, None, 0, 4, cfg_on(32)),
            None
        );
    }

    #[test]
    fn skips_retried_cancelled_and_past_cursor_leaders_unless_pending_save_matches() {
        let p1: Vec<u32> = (0..120).collect();
        let mut p2: Vec<u32> = (0..100).collect();
        p2.extend(500..520);

        let mut retried = leader(1, &p1, 110, 20);
        retried.retried = true;
        let mut cancelled = leader(2, &p1, 110, 20);
        cancelled.cancelled = true;
        let past = leader(3, &p1, 110, 100);
        assert_eq!(
            pick_leader(
                &[retried, cancelled, past],
                &p2,
                Some(110),
                None,
                0,
                4,
                cfg_on(32)
            ),
            None
        );

        let mut pending_exact = leader(4, &p1, 110, 100);
        pending_exact.pending_save_at = Some(100);
        assert_eq!(
            pick_leader(&[pending_exact], &p2, Some(110), None, 0, 4, cfg_on(32)),
            Some(CoalesceMatch {
                leader_id: 4,
                shared_len: 100,
            })
        );
    }

    #[test]
    fn skips_leaders_from_different_tenant_scope() {
        let p1: Vec<u32> = (0..100).collect();
        let mut alpha = leader(1, &p1, 90, 10);
        alpha.tenant_scope = Some("tenant:alpha");
        let mut shared = leader(2, &p1, 90, 20);
        shared.tenant_scope = Some("shared:team");

        assert_eq!(
            pick_leader(&[alpha, shared], &p1, Some(90), None, 0, 4, cfg_on(32)),
            None
        );
        assert_eq!(
            pick_leader(
                &[alpha, shared],
                &p1,
                Some(90),
                Some("tenant:beta"),
                0,
                4,
                cfg_on(32)
            ),
            None
        );
        assert_eq!(
            pick_leader(
                &[alpha, shared],
                &p1,
                Some(90),
                Some("shared:team"),
                0,
                4,
                cfg_on(32)
            ),
            Some(CoalesceMatch {
                leader_id: 2,
                shared_len: 90,
            })
        );
    }

    #[test]
    fn tie_breaks_by_longest_shared_prefix_then_closest_leader() {
        let p_short: Vec<u32> = (0..64).chain(900..960).collect();
        let p_long: Vec<u32> = (0..100).chain(800..860).collect();
        let follower: Vec<u32> = (0..100).chain(700..760).collect();

        let leaders = [
            leader(1, &p_short, 110, 60),
            leader(2, &p_long, 110, 10),
            leader(3, &p_long, 110, 70),
        ];
        // Leader 3 has both longest shared_len (100) and smallest remaining (30 < 90).
        assert_eq!(
            pick_leader(&leaders, &follower, Some(110), None, 0, 4, cfg_on(32)),
            Some(CoalesceMatch {
                leader_id: 3,
                shared_len: 100,
            })
        );
    }

    #[test]
    fn inject_save_point_keeps_sorted_order_and_preserves_existing_kinds() {
        let mut pts = VecDeque::from([(64, SaveKind::Root), (256, SaveKind::Tip)]);
        inject_save_point(&mut pts, 128);
        inject_save_point(&mut pts, 64); // existing Root preserved
        inject_save_point(&mut pts, 256); // existing Tip preserved
        inject_save_point(&mut pts, 32);
        assert_eq!(
            pts.into_iter().collect::<Vec<_>>(),
            vec![
                (32, SaveKind::Block),
                (64, SaveKind::Root),
                (128, SaveKind::Block),
                (256, SaveKind::Tip),
            ]
        );
    }
}
