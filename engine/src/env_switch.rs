//! Every default-on flag (tokenizer replay flags, the Flint family switches,
//! the CPU Q8g kernel switches) shares the fail-safe default-on environment
//! switch. An absent variable keeps the new default (on). Once set, only the
//! explicit enable words ("1"/"true"/"on", trimmed, case-folded) keep the
//! feature on. Any other set value — disable words, case games, whitespace,
//! CRLF, typos, a value that is not UTF-8 — rolls back. A rollback can never
//! silently fail.

/// The tokenizer replay flags and the Flint family switches
/// (`FIFI_FLINT_MLX_ASYNC_CHAIN`, `FIFI_FLINT_MLX_COALESCE_RESIDUAL`,
/// `FIFI_FLINT_MLX_DECODE_ATTN`, `FIFI_FLINT_MLX_RING_VIEW`,
/// `FIFI_FLINT_CUDA_ALLOC_CACHE`) share the fail-safe default-on env switch. An
/// absent variable keeps the new default (on). Once set, only the explicit
/// enable words ("1"/"true"/"on", trimmed, case-folded) keep the feature on.
/// Any other set value — disable words, case games, whitespace, CRLF, typos, a
/// value that is not UTF-8 — rolls back. A rollback can never silently fail.
pub fn env_allows_default_on(name: &str) -> bool {
    env_result_allows_default_on(std::env::var(name))
}

/// Reads `std::env::var(name)` once and returns `(enabled, raw)` via
/// [`env_result_allows_default_on`].
pub fn env_allows_default_on_with_raw(name: &str) -> (bool, Result<String, std::env::VarError>) {
    let raw = std::env::var(name);
    let enabled = env_result_allows_default_on(raw.clone());
    (enabled, raw)
}

/// The pure `Result`-shaped core of [`env_allows_default_on`] keeps the default
/// on for an absent variable. Non-UTF-8 and any set value resolve through
/// [`env_allows_value`]. Switch helpers that receive an already-read env result
/// (e.g. the ring-view flag) share it. The polarity match therefore exists in
/// exactly one place.
pub fn env_result_allows_default_on(value: Result<String, std::env::VarError>) -> bool {
    match value {
        // Only a genuinely absent variable keeps the new default; a set
        // value that is not UTF-8 is a mis-set rollback and disables.
        Err(std::env::VarError::NotPresent) => true,
        Err(std::env::VarError::NotUnicode(_)) => false,
        Ok(value) => env_allows_value(Some(&value)),
    }
}

/// The pure polarity half of [`env_allows_default_on`], testable without
/// touching process-global environment.
pub fn env_allows_value(value: Option<&str>) -> bool {
    match value {
        None => true,
        Some(text) => matches!(
            text.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "on"
        ),
    }
}

/// Parses a recognized boolean configuration token (trimmed, ASCII case-insensitive).
///
/// Accepts `"1"`, `"true"`, `"on"` -> `Some(true)`, and `"0"`, `"false"`, `"off"` (plus `"no"`
/// for a true `accept_no`) -> `Some(false)`. Rejects `"yes"` and all other spellings (`None`).
pub fn parse_bool_word(raw: &str, accept_no: bool) -> Option<bool> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "on" => Some(true),
        "0" | "false" | "off" => Some(false),
        "no" if accept_no => Some(false),
        _ => None,
    }
}

/// Resolves a tri-state boolean optimization switch through the capability hierarchy:
/// 1. Non-empty environment override (`var_name`, parsed via [`parse_bool_word`]). An
///    unrecognized explicit value gives a validation error that names `var_name`.
/// 2. Optional config override (`config_override`).
/// 3. Qualified automatic capability default (`qualified_default`).
pub(crate) fn resolve_tri_state_override(
    var_name: &str,
    config_override: Option<bool>,
    env_raw: Option<&str>,
    qualified_default: bool,
) -> Result<bool, String> {
    match env_raw.map(str::trim).filter(|s| !s.is_empty()) {
        Some(value) => parse_bool_word(value, true).ok_or_else(|| {
            format!("{var_name} must be 0/false/off/no or 1/true/on, got {value:?}")
        }),
        None => Ok(config_override.unwrap_or(qualified_default)),
    }
}

/// Parses a recognized boolean configuration token including both `"yes"` and `"no"` (trimmed,
/// ASCII case-insensitive).
///
/// Use only for parsers whose documented compatibility contract accepts `"yes"`/`"no"` (such as
/// `FIFI_HOST_LEDGER`, `FIFI_DYNAMIC_RECURRENT_RESERVE`, `FIFI_RESIDENCY_PREDICTIVE_STAGE`, and
/// `PoolPreference`). Fail-safe default-on rollback switches continue to use [`parse_bool_word`] /
/// [`eval_rollback_default_on`].
pub fn parse_bool_word_yes_no(raw: &str) -> Option<bool> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "on" | "yes" => Some(true),
        "0" | "false" | "off" | "no" => Some(false),
        _ => None,
    }
}

/// Converts a `std::env::var(name)` result into `Ok(None)` for an absent variable, `Ok(Some(v))`
/// for valid UTF-8, or a structured error naming `name` for non-UTF-8.
pub fn read_env_opt(
    name: &str,
    value: Result<String, std::env::VarError>,
) -> Result<Option<String>, String> {
    match value {
        Ok(v) => Ok(Some(v)),
        Err(std::env::VarError::NotPresent) => Ok(None),
        Err(e) => Err(format!("{name}: {e}")),
    }
}

/// Validates an optional `OsStr` environment value as UTF-8, preserving `Ok(None)` for an
/// absent value.
pub fn parse_opt_utf8<'a>(
    name: &str,
    value: Option<&'a std::ffi::OsStr>,
) -> Result<Option<&'a str>, String> {
    match value {
        None => Ok(None),
        Some(raw) => raw
            .to_str()
            .map(Some)
            .ok_or_else(|| format!("{name} must be valid UTF-8")),
    }
}

/// Parses an optional boolean environment string with explicit fallback `default`, returning a
/// structured error on invalid values.
pub fn parse_bool_with_default(
    name: &str,
    raw: Option<&str>,
    default: bool,
    accept_yes_no: bool,
) -> Result<bool, String> {
    let Some(v) = raw else {
        return Ok(default);
    };
    let parsed = if accept_yes_no {
        parse_bool_word_yes_no(v)
    } else {
        parse_bool_word(v, false)
    };
    parsed.ok_or_else(|| format!("invalid {name}={v:?}"))
}

/// Reads an optional boolean environment variable via [`read_env_opt`] and
/// [`parse_bool_with_default`] (`accept_yes_no = false`).
pub fn parse_bool_env(name: &str, default: bool) -> Result<bool, String> {
    let raw = read_env_opt(name, std::env::var(name))?;
    parse_bool_with_default(name, raw.as_deref(), default, false)
}

/// Parses a tri-state boolean environment string (`None` for unset or blank, `Some(bool)` on an
/// explicit override, or an error on unrecognized spellings).
pub fn parse_tri_state_bool(
    name: &str,
    raw: Option<&str>,
    accept_yes_no: bool,
) -> Result<Option<bool>, String> {
    let Some(trimmed) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(None);
    };
    let parsed = if accept_yes_no {
        parse_bool_word_yes_no(trimmed)
    } else {
        parse_bool_word(trimmed, false)
    };
    parsed.map(Some).ok_or_else(|| {
        format!("invalid boolean value '{trimmed}' for {name} (expected 1/0/true/false)")
    })
}

/// Parses a three-way `auto`/boolean environment switch. The result is `None` for unset,
/// blank, or `"auto"`, `Some(true)` for `1|true|on|yes`, and `Some(false)` for
/// `0|false|off|no`. Otherwise the result is an error.
pub fn parse_auto_or_bool(name: &str, raw: Option<&str>) -> Result<Option<bool>, String> {
    let Some(trimmed) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(None);
    };
    if trimmed.eq_ignore_ascii_case("auto") {
        return Ok(None);
    }
    parse_bool_word_yes_no(trimmed)
        .map(Some)
        .ok_or_else(|| format!("{name}={trimmed:?} must be auto, 0|false|off|no, or 1|true|on|yes"))
}

/// Reads an optional `auto`/boolean environment variable, failing closed on non-UTF-8 values.
pub fn parse_auto_or_bool_env(name: &str) -> Result<Option<bool>, String> {
    let raw = std::env::var_os(name);
    let text = parse_opt_utf8(name, raw.as_deref())?;
    parse_auto_or_bool(name, text)
}

/// Parsed tri-state override from a fail-closed rollback switch.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RollbackOverride {
    Unset,
    Explicit(bool),
    InvalidFailClosed { warning: String },
}

/// Evaluates an optional `OsStr` rollback switch without reading the process environment.
///
/// - `None` returns [`RollbackOverride::Unset`].
/// - Valid boolean words return [`RollbackOverride::Explicit`]. `accept_yes` enables `"yes"`
///   via [`parse_bool_word_yes_no`], otherwise [`parse_bool_word`] (`accept_no = true`).
/// - Unrecognized or non-UTF-8 values return [`RollbackOverride::InvalidFailClosed`] with a
///   diagnostic warning naming `name`.
pub fn eval_rollback_override_os(
    name: &str,
    value: Option<&std::ffi::OsStr>,
    accept_yes: bool,
) -> RollbackOverride {
    let Some(raw) = value else {
        return RollbackOverride::Unset;
    };
    let Some(text) = raw.to_str() else {
        return RollbackOverride::InvalidFailClosed {
            warning: format!("{name}: invalid non-UTF-8 switch value; disabling for safe rollback"),
        };
    };
    let parsed = if accept_yes {
        parse_bool_word_yes_no(text)
    } else {
        parse_bool_word(text, true)
    };
    match parsed {
        Some(flag) => RollbackOverride::Explicit(flag),
        None => {
            let expected = if accept_yes {
                "1/true/on/yes or 0/false/off/no"
            } else {
                "1/true/on or 0/false/off/no"
            };
            RollbackOverride::InvalidFailClosed {
                warning: format!(
                    "{name}: unrecognized switch value {text:?} (expected {expected}); disabling for safe rollback"
                ),
            }
        }
    }
}

/// Reads a tri-state rollback override from `std::env::var_os(name)`.
pub fn read_rollback_override(name: &str, accept_yes: bool) -> RollbackOverride {
    let raw = std::env::var_os(name);
    eval_rollback_override_os(name, raw.as_deref(), accept_yes)
}

/// Evaluates a non-fallible default-on rollback switch from an optional `OsStr`:
/// - Unset (`None`) preserves the default (`true`).
/// - Recognized enable words (`1`, `true`, `on`, trimmed & case-folded) keep it enabled (`true`).
/// - Recognized disable words (`0`, `false`, `off`, `no`, trimmed & case-folded) disable (`false`).
/// - Empty strings, `"yes"`, typos, or non-UTF-8 values fail closed to `false` and produce a
///   diagnostic warning naming `name` so invalid rollback attempts never remain stuck enabled.
pub fn eval_rollback_default_on(
    name: &str,
    value: Option<&std::ffi::OsStr>,
) -> (bool, Option<String>) {
    match eval_rollback_override_os(name, value, false) {
        RollbackOverride::Unset => (true, None),
        RollbackOverride::Explicit(flag) => (flag, None),
        RollbackOverride::InvalidFailClosed { warning } => (false, Some(warning)),
    }
}

fn warn_once_for_switch(name: &'static str, warning: &str) {
    static WARNED: std::sync::OnceLock<std::sync::Mutex<std::collections::HashSet<&'static str>>> =
        std::sync::OnceLock::new();
    let set = WARNED.get_or_init(|| std::sync::Mutex::new(std::collections::HashSet::new()));
    let Ok(mut guard) = set.lock() else {
        return;
    };
    if guard.insert(name) {
        eprintln!("{warning}");
    }
}

/// Reads a non-fallible default-on rollback switch from `std::env::var_os(name)`, failing closed
/// to `false` with a one-time stderr warning on unrecognized or non-UTF-8 values.
pub fn rollback_default_on(name: &'static str) -> bool {
    let raw = std::env::var_os(name);
    let (enabled, warning) = eval_rollback_default_on(name, raw.as_deref());
    if let Some(msg) = warning {
        warn_once_for_switch(name, &msg);
    }
    enabled
}

/// Evaluates a capability-scoped boolean switch from an optional `OsStr`:
/// - `default_on = true` delegates to [`eval_rollback_default_on`] (fail-closed rollback).
/// - `default_on = false` uses pure opt-in polarity. The values `1`/`true`/`on` give
///   `true`. An absent value, a non-UTF-8 value, or any other value gives `false`.
pub fn eval_scoped_switch(
    name: &'static str,
    value: Option<&std::ffi::OsStr>,
    default_on: bool,
) -> bool {
    if default_on {
        let (enabled, warning) = eval_rollback_default_on(name, value);
        if let Some(msg) = warning {
            warn_once_for_switch(name, &msg);
        }
        enabled
    } else {
        value
            .and_then(|v| v.to_str())
            .is_some_and(|s| env_allows_value(Some(s)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The fail-safe polarity of the default-on switches: unset keeps the new
    /// default; once set, only the explicit enable words keep the feature on
    /// and everything else — disable words, case games, whitespace, CRLF,
    /// unrecognized values, typos — rolls back.
    #[test]
    fn default_on_flags_fail_safe_on_any_set_value() {
        let allows = env_allows_value;
        assert!(allows(None), "absent keeps the new default");
        assert!(allows(Some("1")), "the enable words keep it on");
        assert!(allows(Some("true")), "the enable words keep it on");
        assert!(allows(Some("on")), "the enable words keep it on");
        assert!(
            allows(Some(" ON ")),
            "trimmed and case-folded enable words keep it on"
        );
        assert!(!allows(Some("0")), "the documented rollback disables");
        assert!(!allows(Some("false")), "false disables");
        assert!(!allows(Some("off")), "off disables");
        assert!(!allows(Some("no")), "no disables");
        assert!(!allows(Some("FALSE")), "case-folded disable words disable");
        assert!(
            !allows(Some("0 ")),
            "trailing whitespace cannot rescue a rollback"
        );
        assert!(!allows(Some("0\r")), "a CRLF rollback still disables");
        assert!(!allows(Some("")), "an empty export disables");
        assert!(
            !allows(Some("yes")),
            "unrecognized values roll back, fail safe"
        );
        assert!(!allows(Some("flase")), "typos roll back, fail safe");
    }

    /// The default-on environment reader is pinned by REAL environment rows in
    /// child processes (the parent re-execs the test binary per case):
    /// absent keeps the default; `0`/`off`/padded/empty/non-UTF-8 roll
    /// back; the enable words keep it on. This is the rollback authority
    /// for every default-on switch, so the fail-open mutants
    /// (`Ok(_) => true`, `Ok(_) => env_allows_value(None)`,
    /// `NotUnicode(_) => true`) all die here.
    #[test]
    fn the_default_on_environment_parses_in_child_processes() {
        const NAME: &str = "FIFI_ENGINE_TEST_DEFAULT_ON";
        const CHILD: &str =
            "env_switch::tests::the_default_on_environment_parses_in_child_processes";
        if std::env::var_os("DEFAULT_ON_CHILD").is_none() {
            for (value, expected) in [
                ("0", false),
                ("off", false),
                (" 0 ", false),
                ("", false),
                ("maybe", false),
                (" ON ", true),
                ("1", true),
                ("true", true),
            ] {
                let mut command =
                    std::process::Command::new(std::env::current_exe().expect("test binary"));
                command
                    .args(["--exact", CHILD, "--test-threads", "1", "--nocapture"])
                    .env("DEFAULT_ON_CHILD", "1")
                    .env_remove(NAME)
                    .env(NAME, value);
                let output = command.output().expect("spawn the default-on child");
                let stdout = String::from_utf8_lossy(&output.stdout);
                assert!(
                    output.status.success(),
                    "default-on child for {value:?} exited with {}\nstdout:\n{stdout}\nstderr:\n{}",
                    output.status,
                    String::from_utf8_lossy(&output.stderr)
                );
                assert!(
                    stdout.contains(&format!("default on child: {expected}")),
                    "child for {value:?} missing 'default on child: {expected}':\n{stdout}"
                );
            }
            // A non-UTF-8 value cannot ride the &str case table; spawn it
            // directly: a mis-set rollback value disables (the fail-safe rule).
            {
                use std::os::unix::ffi::OsStrExt;
                let mut command =
                    std::process::Command::new(std::env::current_exe().expect("test binary"));
                command
                    .args(["--exact", CHILD, "--test-threads", "1", "--nocapture"])
                    .env("DEFAULT_ON_CHILD", "1")
                    .env_remove(NAME)
                    .env(NAME, std::ffi::OsStr::from_bytes(b"\xff"));
                let output = command
                    .output()
                    .expect("spawn the non-UTF-8 default-on child");
                let stdout = String::from_utf8_lossy(&output.stdout);
                assert!(
                    output.status.success() && stdout.contains("default on child: false"),
                    "non-UTF-8 value must roll back:\n{stdout}"
                );
            }
            // The absent arm in the same table shape: no variable at all.
            {
                let mut command =
                    std::process::Command::new(std::env::current_exe().expect("test binary"));
                command
                    .args(["--exact", CHILD, "--test-threads", "1", "--nocapture"])
                    .env("DEFAULT_ON_CHILD", "1")
                    .env_remove(NAME);
                let output = command.output().expect("spawn the absent default-on child");
                let stdout = String::from_utf8_lossy(&output.stdout);
                assert!(
                    output.status.success() && stdout.contains("default on child: true"),
                    "an absent variable must keep the default:\n{stdout}"
                );
            }
            return;
        }
        let (with_raw_on, _) = env_allows_default_on_with_raw(NAME);
        let direct_on = env_allows_default_on(NAME);
        assert_eq!(with_raw_on, direct_on);
        println!("default on child: {direct_on}");
    }

    #[test]
    fn env_allows_default_on_with_raw_returns_flag_and_raw_result() {
        const NAME: &str = "FIFI_ENGINE_TEST_DEFAULT_ON";
        let (enabled, raw) = env_allows_default_on_with_raw(NAME);
        assert!(enabled);
        assert_eq!(raw, Err(std::env::VarError::NotPresent));
    }

    #[test]
    fn rollback_default_on_disables_and_warns_on_invalid_or_non_utf8_values() {
        use std::ffi::OsStr;

        // Unset keeps default ON without warning.
        assert_eq!(eval_rollback_default_on("TEST_SW", None), (true, None));
        for on in ["1", "true", "on", " ON ", "True"] {
            assert_eq!(
                eval_rollback_default_on("TEST_SW", Some(OsStr::new(on))),
                (true, None),
                "{on:?} should keep enabled without warning"
            );
        }
        for off in ["0", " 0 ", "false", "FALSE", "off", "Off", "no", "NO"] {
            assert_eq!(
                eval_rollback_default_on("TEST_SW", Some(OsStr::new(off))),
                (false, None),
                "{off:?} should disable without warning"
            );
        }
        // Invalid values (including "yes", empty string, typos, whitespace) fail safe to false + warn.
        for bad in ["", "   ", "yes", "YES", "y", "0 1", "flase", "enabled"] {
            let (enabled, warn) = eval_rollback_default_on("TEST_SW", Some(OsStr::new(bad)));
            assert!(!enabled, "{bad:?} must disable");
            let msg = warn.unwrap_or_else(|| panic!("expected warning for {bad:?}"));
            assert!(msg.contains("TEST_SW"), "{msg}");
        }
        #[cfg(unix)]
        {
            use std::os::unix::ffi::OsStrExt;
            let (enabled, warn) =
                eval_rollback_default_on("TEST_SW", Some(OsStr::from_bytes(b"\xff")));
            assert!(!enabled, "non-UTF-8 must disable");
            let msg = warn.expect("non-UTF-8 must emit warning");
            assert!(
                msg.contains("non-UTF-8") && msg.contains("TEST_SW"),
                "{msg}"
            );
        }

        // Strict parse_bool_word keeps "yes" rejected and honors accept_no flag.
        assert_eq!(parse_bool_word("yes", true), None);
        assert_eq!(parse_bool_word("yes", false), None);
        assert_eq!(parse_bool_word("no", false), None);
        assert_eq!(parse_bool_word(" NO ", true), Some(false));
        assert_eq!(parse_bool_word(" On ", false), Some(true));
        assert_eq!(parse_bool_word(" False ", false), Some(false));
    }

    #[test]
    fn rollback_default_on_process_smoke_warning_and_env() {
        const NAME: &str = "FIFI_ENGINE_TEST_ROLLBACK_SW";
        const CHILD: &str = "env_switch::tests::rollback_default_on_process_smoke_warning_and_env";
        if std::env::var_os("ROLLBACK_SW_CHILD").is_none() {
            for (val, want_on, want_warn) in [
                ("false", false, false),
                ("off", false, false),
                ("true", true, false),
                ("bogus", false, true),
                ("yes", false, true),
            ] {
                let output = std::process::Command::new(std::env::current_exe().expect("exe"))
                    .args(["--exact", CHILD, "--test-threads", "1", "--nocapture"])
                    .env("ROLLBACK_SW_CHILD", "1")
                    .env(NAME, val)
                    .output()
                    .expect("spawn child");
                assert!(output.status.success(), "{output:?}");
                let stdout = String::from_utf8_lossy(&output.stdout);
                let stderr = String::from_utf8_lossy(&output.stderr);
                assert!(
                    stdout.contains(&format!("rollback_sw={want_on}")),
                    "{stdout}"
                );
                assert_eq!(
                    stderr.matches(NAME).count(),
                    usize::from(want_warn),
                    "expected warning={want_warn} once for {val:?}, got stderr:\n{stderr}"
                );
            }
            return;
        }
        // Calling twice in one child emits the warning at most once.
        let first = rollback_default_on(NAME);
        let second = rollback_default_on(NAME);
        assert_eq!(first, second);
        println!("rollback_sw={first}");
    }

    #[test]
    fn shared_tri_state_auto_and_utf8_parsers_enforce_consistent_semantics() {
        use std::ffi::OsStr;

        // parse_bool_word_yes_no accepts yes/no in addition to 1/0/true/false/on/off.
        for on in ["1", "true", "ON", " yes "] {
            assert_eq!(parse_bool_word_yes_no(on), Some(true));
        }
        for off in ["0", "false", "OFF", " no "] {
            assert_eq!(parse_bool_word_yes_no(off), Some(false));
        }
        assert_eq!(parse_bool_word_yes_no("maybe"), None);

        // read_env_opt and parse_opt_utf8 normalize absent vs valid vs non-UTF-8.
        assert_eq!(
            read_env_opt("SW", Err(std::env::VarError::NotPresent)),
            Ok(None)
        );
        assert_eq!(read_env_opt("SW", Ok("1".into())), Ok(Some("1".into())));
        assert!(read_env_opt("SW", Err(std::env::VarError::NotUnicode("x".into()))).is_err());
        assert_eq!(parse_opt_utf8("SW", None), Ok(None));
        assert_eq!(
            parse_opt_utf8("SW", Some(OsStr::new("4096"))),
            Ok(Some("4096"))
        );
        #[cfg(unix)]
        {
            use std::os::unix::ffi::OsStrExt;
            let err = parse_opt_utf8("SW", Some(OsStr::from_bytes(b"\xff"))).unwrap_err();
            assert!(err.contains("SW") && err.contains("UTF-8"), "{err}");
        }

        // parse_bool_with_default honors default on None and rejects invalid values.
        assert_eq!(parse_bool_with_default("SW", None, true, false), Ok(true));
        assert_eq!(parse_bool_with_default("SW", None, false, false), Ok(false));
        assert_eq!(
            parse_bool_with_default("SW", Some(" on "), false, false),
            Ok(true)
        );
        assert_eq!(
            parse_bool_with_default("SW", Some("OFF"), true, false),
            Ok(false)
        );
        assert!(parse_bool_with_default("SW", Some("yes"), false, false).is_err());
        assert_eq!(
            parse_bool_with_default("SW", Some("yes"), false, true),
            Ok(true)
        );

        // parse_tri_state_bool treats None/blank as unset and errors on typos.
        assert_eq!(parse_tri_state_bool("SW", None, true), Ok(None));
        assert_eq!(parse_tri_state_bool("SW", Some("   "), true), Ok(None));
        assert_eq!(
            parse_tri_state_bool("SW", Some("yes"), true),
            Ok(Some(true))
        );
        assert_eq!(
            parse_tri_state_bool("SW", Some("no"), true),
            Ok(Some(false))
        );
        let err = parse_tri_state_bool("SW", Some("bogus"), true).unwrap_err();
        assert!(err.contains("SW") && err.contains("bogus"), "{err}");

        assert_eq!(
            resolve_tri_state_override("FIFI_X", None, None, true),
            Ok(true)
        );
        assert_eq!(
            resolve_tri_state_override("FIFI_X", None, Some("  "), false),
            Ok(false)
        );
        assert_eq!(
            resolve_tri_state_override("FIFI_X", Some(true), None, false),
            Ok(true)
        );
        assert_eq!(
            resolve_tri_state_override("FIFI_X", Some(false), None, true),
            Ok(false)
        );
        assert_eq!(
            resolve_tri_state_override("FIFI_X", Some(false), Some("1"), false),
            Ok(true)
        );
        assert_eq!(
            resolve_tri_state_override("FIFI_X", Some(true), Some("No"), true),
            Ok(false)
        );
        let err = resolve_tri_state_override("FIFI_X", None, Some("yes"), true).unwrap_err();
        assert!(err.contains("FIFI_X"), "{err}");

        // parse_auto_or_bool normalizes unset/blank/auto -> None, bool words -> Some(bool).
        assert_eq!(parse_auto_or_bool("SW", None), Ok(None));
        assert_eq!(parse_auto_or_bool("SW", Some("")), Ok(None));
        assert_eq!(parse_auto_or_bool("SW", Some(" AUTO ")), Ok(None));
        assert_eq!(parse_auto_or_bool("SW", Some("1")), Ok(Some(true)));
        assert_eq!(parse_auto_or_bool("SW", Some("yes")), Ok(Some(true)));
        assert_eq!(parse_auto_or_bool("SW", Some("0")), Ok(Some(false)));
        assert_eq!(parse_auto_or_bool("SW", Some("no")), Ok(Some(false)));
        let err = parse_auto_or_bool("SW", Some("force")).unwrap_err();
        assert!(err.contains("SW") && err.contains("auto"), "{err}");
    }

    #[test]
    fn eval_rollback_override_os_respects_accept_yes_and_fails_closed() {
        use std::ffi::OsStr;

        assert_eq!(
            eval_rollback_override_os("TEST_RB", None, false),
            RollbackOverride::Unset
        );
        assert_eq!(
            eval_rollback_override_os("TEST_RB", None, true),
            RollbackOverride::Unset
        );
        for on in ["1", "true", "ON", " True "] {
            assert_eq!(
                eval_rollback_override_os("TEST_RB", Some(OsStr::new(on)), false),
                RollbackOverride::Explicit(true)
            );
            assert_eq!(
                eval_rollback_override_os("TEST_RB", Some(OsStr::new(on)), true),
                RollbackOverride::Explicit(true)
            );
        }
        for off in ["0", "false", "OFF", " no "] {
            assert_eq!(
                eval_rollback_override_os("TEST_RB", Some(OsStr::new(off)), false),
                RollbackOverride::Explicit(false)
            );
            assert_eq!(
                eval_rollback_override_os("TEST_RB", Some(OsStr::new(off)), true),
                RollbackOverride::Explicit(false)
            );
        }
        // "yes" diverges cleanly based on accept_yes.
        assert_eq!(
            eval_rollback_override_os("TEST_RB", Some(OsStr::new("yes")), true),
            RollbackOverride::Explicit(true)
        );
        match eval_rollback_override_os("TEST_RB", Some(OsStr::new("yes")), false) {
            RollbackOverride::InvalidFailClosed { warning } => {
                assert!(warning.contains("TEST_RB"), "{warning}");
                assert!(warning.contains("1/true/on or 0/false/off/no"), "{warning}");
            }
            other => {
                panic!("expected InvalidFailClosed for yes with accept_yes=false, got {other:?}")
            }
        }
        for bad in ["", "maybe", "2"] {
            match eval_rollback_override_os("TEST_RB", Some(OsStr::new(bad)), true) {
                RollbackOverride::InvalidFailClosed { warning } => {
                    assert!(warning.contains("TEST_RB"), "{warning}");
                    assert!(
                        warning.contains("1/true/on/yes or 0/false/off/no"),
                        "{warning}"
                    );
                }
                other => panic!("expected InvalidFailClosed for {bad:?}, got {other:?}"),
            }
        }
        #[cfg(unix)]
        {
            use std::os::unix::ffi::OsStrExt;
            for accept_yes in [false, true] {
                match eval_rollback_override_os(
                    "TEST_RB",
                    Some(OsStr::from_bytes(b"\xff")),
                    accept_yes,
                ) {
                    RollbackOverride::InvalidFailClosed { warning } => {
                        assert!(
                            warning.contains("TEST_RB") && warning.contains("non-UTF-8"),
                            "{warning}"
                        );
                    }
                    other => panic!("expected InvalidFailClosed for non-UTF-8, got {other:?}"),
                }
            }
        }
    }

    #[test]
    fn shared_rollback_corpus_matches_cuda_native_env_switch_vectors() {
        let corpus: serde_json::Value = serde_json::from_str(include_str!(
            "kernels/cuda/native/resident/env_switch_vectors.json"
        ))
        .expect("valid shared env_switch_vectors.json");
        let cases = corpus["cases"].as_array().expect("cases array");
        assert!(cases.len() >= 16);
        for case in cases {
            let id = case["id"].as_str().expect("id");
            let raw = case["raw"].as_str();
            let expected = case["expected_enabled"]
                .as_bool()
                .expect("expected_enabled");
            let actual = env_allows_value(raw);
            assert_eq!(
                actual, expected,
                "shared corpus mismatch on case `{id}` ({raw:?})"
            );
        }
    }
}
