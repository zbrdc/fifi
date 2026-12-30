//! A table of optional paths that an engine reads from the environment, each with its name and
//! default.
//!
//! The shared boolean words turn a path on (`1`/`true`/`on`) or off (`0`/`false`/`off`/`no`),
//! trimmed and case-folded. An unset name takes the default. `auto` is the default on every row
//! and produces no report. Any other value keeps the default and produces one report. A row may
//! state `auto` for its default, so the boolean words stay explicit. An unset name, `auto`, or any
//! other value then leaves the decision to the code that runs the path. That code asks `value()`
//! for `None`. Such a row is on under an explicit enable word alone. The process reads the whole
//! table once, on the first question.

/// A row's default as the table states it: `true`, `false`, or `auto` (no fixed value).
macro_rules! default_value {
    (true) => {
        Some(true)
    };
    (false) => {
        Some(false)
    };
    (auto) => {
        None
    };
}
pub(crate) use default_value;

/// Declares a fieldless enum with one variant per row and the `TABLE` of its names and defaults. It
/// also declares `name()`, `on()`, and `value()`. Those give the row's environment name and the
/// answers from the environment as the module header describes.
macro_rules! switch_table {
    ($(#[$meta:meta])* $vis:vis enum $switch:ident {
        $($variant:ident = $name:literal, $default:tt;)*
    }) => {
        $(#[$meta])*
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        $vis enum $switch {
            $($variant,)*
        }

        const TABLE: &[($switch, &str, Option<bool>)] = &[$((
            $switch::$variant,
            $name,
            $crate::family::switch_table::default_value!($default)
        ),)*];

        impl $switch {
            /// The environment name of the path.
            #[allow(dead_code, reason = "a table may use its names in tests alone")]
            $vis fn name(self) -> &'static str {
                TABLE[self as usize].1
            }

            /// Whether the path is on: the environment value for a recognized boolean word, else
            /// the default. A row that defaults to `auto` is on only under an explicit enable word.
            #[allow(dead_code, reason = "a table may be queried by server or tests alone")]
            $vis fn on(self) -> bool {
                self.value() == Some(true)
            }

            /// The row's value, read once per process. It is `Some` under a recognized boolean
            /// word. It is `None` for a default of `auto` with an unset name, `auto`, or another
            /// value. The code that runs the path then decides.
            #[allow(dead_code, reason = "a table may be queried by server or tests alone")]
            $vis fn value(self) -> Option<bool> {
                static VALUES: std::sync::OnceLock<Vec<Option<bool>>> = std::sync::OnceLock::new();
                VALUES.get_or_init(|| {
                    TABLE
                        .iter()
                        .map(|&(_, name, default)| {
                            $crate::family::switch_table::read(
                                name,
                                std::env::var_os(name),
                                default,
                            )
                        })
                        .collect()
                })[self as usize]
            }
        }
    };
}
pub(crate) use switch_table;

/// One row's value from the environment. The shared boolean words (`1`/`true`/`on`,
/// `0`/`false`/`off`/`no`, trimmed and case-folded) return as given. An unset name or `auto`
/// returns the default (`None` for a default of `auto`). Anything else (not UTF-8, or empty)
/// returns the default with a warning.
pub(crate) fn read(
    name: &str,
    value: Option<std::ffi::OsString>,
    default: Option<bool>,
) -> Option<bool> {
    let Some(raw) = value else {
        return default;
    };
    if let Some(text) = raw.to_str() {
        if text.trim().eq_ignore_ascii_case("auto") {
            return default;
        }
        if let Some(flag) = crate::env_switch::parse_bool_word(text, true) {
            return Some(flag);
        }
    }
    eprintln!(
        "{name} takes 0/false/off/no, 1/true/on or auto; keeping the default ({})",
        default.map_or("auto".to_owned(), |on| u8::from(on).to_string())
    );
    default
}

#[cfg(test)]
mod tests {
    use super::read;
    use std::os::unix::ffi::OsStringExt;

    #[test]
    fn an_unrecognized_value_keeps_the_default() {
        let name = "FIFI_SWITCH_TABLE_TEST";
        assert_eq!(read(name, None, Some(true)), Some(true));
        assert_eq!(read(name, None, Some(false)), Some(false));
        assert_eq!(read(name, Some("1".into()), Some(false)), Some(true));
        assert_eq!(read(name, Some("0".into()), Some(true)), Some(false));
        assert_eq!(read(name, Some("auto".into()), Some(true)), Some(true));
        assert_eq!(read(name, Some("auto".into()), Some(false)), Some(false));
        assert_eq!(read(name, Some("yes".into()), Some(true)), Some(true));
        assert_eq!(read(name, Some("".into()), Some(false)), Some(false));
        // A value that is not UTF-8 is another value: the default, reported.
        assert_eq!(
            read(
                name,
                Some(std::ffi::OsString::from_vec(vec![0xff])),
                Some(false)
            ),
            Some(false)
        );
    }

    #[test]
    fn the_shared_boolean_words_are_explicit_and_case_folded() {
        let name = "FIFI_SWITCH_TABLE_TEST";
        for on in ["1", "true", "on", "TRUE", "On", " on "] {
            assert_eq!(
                read(name, Some(on.into()), Some(false)),
                Some(true),
                "{on:?}"
            );
        }
        for off in ["0", "false", "off", "no", "FALSE", "Off", " NO "] {
            assert_eq!(
                read(name, Some(off.into()), Some(true)),
                Some(false),
                "{off:?}"
            );
        }
    }

    #[test]
    fn a_row_that_defaults_to_auto_keeps_only_boolean_words_explicit() {
        let name = "FIFI_SWITCH_TABLE_TEST";
        assert_eq!(read(name, None, None), None);
        assert_eq!(read(name, Some("auto".into()), None), None);
        assert_eq!(read(name, Some("AUTO".into()), None), None);
        assert_eq!(read(name, Some("yes".into()), None), None);
        assert_eq!(read(name, Some("".into()), None), None);
        assert_eq!(
            read(name, Some(std::ffi::OsString::from_vec(vec![0xff])), None),
            None
        );
        assert_eq!(read(name, Some("0".into()), None), Some(false));
        assert_eq!(read(name, Some("1".into()), None), Some(true));
        assert_eq!(read(name, Some("off".into()), None), Some(false));
        assert_eq!(read(name, Some("no".into()), None), Some(false));
        assert_eq!(read(name, Some("true".into()), None), Some(true));
        assert_eq!(read(name, Some("on".into()), None), Some(true));
    }
}
