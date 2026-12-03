//! A table of optional paths that an engine reads from the environment, each with its name and
//! default.
//!
//! `1` turns a path on and `0` turns it off; an unset name takes the default, `auto` is the
//! default on every row and is never reported, and any other value keeps the default and is
//! reported once. A row may state `auto` for its default: `0` and `1` then stay explicit, and an
//! unset name, `auto` or any other value leaves the path's value to the code that runs it, which
//! asks `value()` for `None` (such a row is on under `1` alone). The whole table is read once
//! per process, on the first question.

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

/// Declares a fieldless enum with one variant per row, the `TABLE` of its names and defaults,
/// and `on()` and `value()`, which answer from the environment as the module header describes.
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
            #[cfg(test)]
            fn name(self) -> &'static str {
                TABLE[self as usize].1
            }

            /// Whether the path is on: the environment value when it is `0` or `1`, else the
            /// default. A row that defaults to `auto` is on only under `1`.
            $vis fn on(self) -> bool {
                self.value() == Some(true)
            }

            /// The row's value, read once per process: `Some` under `0` and `1`; `None` when the
            /// default is `auto` and the name is unset, holds `auto` or another value: the code
            /// that runs the path then decides.
            #[cfg_attr(
                not(all(feature = "native-cuda", target_os = "linux")),
                allow(dead_code, reason = "the one path that asks is built only in CUDA builds")
            )]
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

/// One row's value: `1` and `0` as given, an unset name or `auto` the default (`None` when the
/// default is `auto`), anything else (a value that is not UTF-8, or empty) the default with a
/// warning.
pub(crate) fn read(
    name: &str,
    value: Option<std::ffi::OsString>,
    default: Option<bool>,
) -> Option<bool> {
    match value.as_deref().and_then(std::ffi::OsStr::to_str) {
        None if value.is_none() => default,
        Some("1") => Some(true),
        Some("0") => Some(false),
        Some("auto") => default,
        _ => {
            eprintln!(
                "{name} takes 0, 1 or auto; keeping the default ({})",
                default.map_or("auto".to_owned(), |on| u8::from(on).to_string())
            );
            default
        }
    }
}

#[cfg(test)]
mod tests {
    use super::read;
    use std::os::unix::ffi::OsStringExt;

    #[test]
    fn a_value_other_than_zero_or_one_keeps_the_default() {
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
    fn a_row_that_defaults_to_auto_keeps_only_zero_and_one_explicit() {
        let name = "FIFI_SWITCH_TABLE_TEST";
        assert_eq!(read(name, None, None), None);
        assert_eq!(read(name, Some("auto".into()), None), None);
        assert_eq!(read(name, Some("yes".into()), None), None);
        assert_eq!(read(name, Some("".into()), None), None);
        assert_eq!(
            read(name, Some(std::ffi::OsString::from_vec(vec![0xff])), None),
            None
        );
        assert_eq!(read(name, Some("0".into()), None), Some(false));
        assert_eq!(read(name, Some("1".into()), None), Some(true));
    }
}
