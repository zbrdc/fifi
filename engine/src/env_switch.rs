//! The fail-safe default-on environment switch shared by every default-on
//! flag (tokenizer replay flags, the Flint family switches, the CPU Q8g
//! kernel switches): an absent variable keeps the new default (on); once
//! set, only the explicit enable words ("1"/"true"/"on", trimmed,
//! case-folded) keep the feature on, and anything else — disable words,
//! case games, whitespace, CRLF, typos, a value that is not UTF-8 — rolls
//! back. A rollback can never silently fail.

/// The fail-safe default-on env switch shared by the tokenizer replay flags
/// and the Flint family switches (`FIFI_FLINT_MLX_ASYNC_CHAIN`,
/// `FIFI_FLINT_MLX_COALESCE_RESIDUAL`, `FIFI_FLINT_MLX_DECODE_ATTN`,
/// `FIFI_FLINT_MLX_RING_VIEW`, `FIFI_FLINT_CUDA_ALLOC_CACHE`): an absent
/// variable keeps the new default (on); once set, only the explicit enable
/// words ("1"/"true"/"on", trimmed, case-folded) keep the feature on, and
/// anything else — disable words, case games, whitespace, CRLF, typos, a
/// value that is not UTF-8 — rolls back. A rollback can never silently
/// fail.
pub fn env_allows_default_on(name: &str) -> bool {
    env_result_allows_default_on(std::env::var(name))
}

/// The pure `Result`-shaped core of [`env_allows_default_on`]: absent keeps
/// the default on; non-UTF-8 and any set value resolve through
/// [`env_allows_value`]. Shared with switch helpers that receive an
/// already-read env result (e.g. the ring-view flag) so the polarity match
/// exists in exactly one place.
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
/// when `accept_no` is true) -> `Some(false)`. Rejects `"yes"` and all other spellings (`None`).
pub fn parse_bool_word(raw: &str, accept_no: bool) -> Option<bool> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "on" => Some(true),
        "0" | "false" | "off" => Some(false),
        "no" if accept_no => Some(false),
        _ => None,
    }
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
    let Some(raw) = value else {
        return (true, None);
    };
    let Some(text) = raw.to_str() else {
        return (
            false,
            Some(format!(
                "{name}: invalid non-UTF-8 switch value; disabling for safe rollback"
            )),
        );
    };
    match parse_bool_word(text, true) {
        Some(flag) => (flag, None),
        None => (
            false,
            Some(format!(
                "{name}: unrecognized switch value {text:?} (expected 1/true/on or 0/false/off/no); disabling for safe rollback"
            )),
        ),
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
        println!("default on child: {}", env_allows_default_on(NAME));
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
}
