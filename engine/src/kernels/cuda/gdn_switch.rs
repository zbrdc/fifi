//! The one log line of the conv prefill, chunk scan, and narrow-block scan switches.

use std::ffi::OsStr;

fn format_note(name: &str, raw: Option<&OsStr>, parsed: Option<usize>) -> Option<String> {
    let raw = raw?;
    let line = match parsed {
        Some(value) => {
            format!("gdn switch {name}={value}: set; it applies to launches of 64 rows or more")
        }
        None => {
            if raw
                .to_str()
                .is_some_and(|s| matches!(s.trim(), "0" | "off" | "false"))
            {
                format!("gdn switch {name}={raw:?}: disabled; the original kernel runs")
            } else {
                format!(
                    "gdn switch {name}={raw:?}: not a value it accepts; the original kernel runs"
                )
            }
        }
    };
    Some(line)
}

/// Reports, at the first read of a switch, what its variable held and what the process will run, so a
/// misspelt or out-of-range value is visible in the server log. Nothing is printed when the variable is
/// unset (the default).
pub(crate) fn note(name: &str, raw: Option<&OsStr>, parsed: Option<usize>) {
    if let Some(line) = format_note(name, raw, parsed) {
        eprintln!("{line}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unset_switch_emits_no_log_line() {
        assert_eq!(format_note("FIFI_GDN_SCAN_CHUNK", None, Some(1)), None);
        assert_eq!(format_note("FIFI_GDN_CONV_PREFILL", None, Some(32)), None);
        assert_eq!(format_note("FIFI_GDN_SCAN_COLS", None, None), None);
    }

    #[test]
    fn explicit_switch_values_format_distinct_messages() {
        let on = format_note("FIFI_GDN_CONV_PREFILL", Some(OsStr::new("32")), Some(32))
            .expect("set line");
        assert!(on.contains("FIFI_GDN_CONV_PREFILL=32: set"), "{on}");

        for off in ["0", " 0 ", "off", "false"] {
            let line = format_note("FIFI_GDN_SCAN_CHUNK", Some(OsStr::new(off)), None)
                .expect("disabled line");
            assert!(
                line.contains("disabled; the original kernel runs"),
                "{off:?}: {line}"
            );
        }

        let bad = format_note("FIFI_GDN_SCAN_CHUNK", Some(OsStr::new("bogus")), None)
            .expect("invalid line");
        assert!(
            bad.contains("not a value it accepts; the original kernel runs"),
            "{bad}"
        );
    }
}
