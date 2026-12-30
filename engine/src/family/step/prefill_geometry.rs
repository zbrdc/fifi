//! This module holds the strict value parsers every route of a family shares. It also holds the
//! read of what the environment asks into the geometry a route admits, and the row-projector
//! capacity that geometry must fit. One rule for the allowed values lives here. A
//! family passes its flag names. Before anything loads, a route refuses an explicit option it
//! cannot honour. An option therefore never appears to work while the route ignores it. A piece the
//! projector cannot take is refused by its flag, never silently reduced.

use std::ffi::OsStr;

use crate::EngError;

/// The piece sizes a chunk-rows flag accepts, in rows.
pub(crate) const CHUNK_ROWS: [u32; 5] = [16, 128, 512, 1024, 2048];

/// The piece size an absent chunk-rows flag selects.
pub(crate) const DEFAULT_CHUNK_ROWS: u32 = 1024;

/// `row_add`'s float limit per launch: a prefill piece of `piece_rows` rows adds
/// `piece_rows * hidden` values in one launch.
pub(crate) const ROW_ADD_MAX: usize = 4_194_304;

/// An absent `name` is `default`. `0` and `1` are false and true. Every other value is refused.
pub(crate) fn bool_flag(
    name: &str,
    default: bool,
    value: Option<&OsStr>,
) -> Result<bool, EngError> {
    match value {
        None => Ok(default),
        Some(value) if value == "0" => Ok(false),
        Some(value) if value == "1" => Ok(true),
        Some(_) => Err(EngError::BadRequest(format!("{name} must be 0 or 1"))),
    }
}

/// An absent `name` is [`DEFAULT_CHUNK_ROWS`]. A value outside [`CHUNK_ROWS`] is refused.
pub(crate) fn rows_flag(name: &str, value: Option<&OsStr>) -> Result<u32, EngError> {
    let Some(value) = value else {
        return Ok(DEFAULT_CHUNK_ROWS);
    };
    let rows = CHUNK_ROWS
        .into_iter()
        .find(|rows| value == OsStr::new(&rows.to_string()));
    rows.ok_or_else(|| EngError::BadRequest(format!("{name} must be {}", allowed_rows())))
}

fn allowed_rows() -> String {
    let mut spelled: Vec<String> = CHUNK_ROWS.iter().map(u32::to_string).collect();
    let last = spelled.pop().unwrap_or_default();
    format!("{} or {last}", spelled.join(", "))
}

/// What the environment asks of the prefill geometry, one entry per option the specialist route of
/// the family takes. `None` is an absent flag.
#[derive(Debug, Default)]
pub(crate) struct PrefillRequest<'a> {
    pub chunk_prefill: Option<&'a OsStr>,
    pub chunk_rows: Option<&'a OsStr>,
    pub context_staging: Option<&'a OsStr>,
    pub wide_stage: Option<&'a OsStr>,
    pub fixed_admission: Option<&'a OsStr>,
}

/// The names a family gives the five options.
#[derive(Debug)]
pub(crate) struct PrefillFlagNames {
    pub chunk_prefill: &'static str,
    pub chunk_rows: &'static str,
    pub context_staging: &'static str,
    pub wide_stage: &'static str,
    pub fixed_admission: &'static str,
}

/// The prefill geometry a shared loop route admits: every prefill is chunked into pieces of
/// `piece_rows` rows. The family's chunk-rows flag selects that size (or [`DEFAULT_CHUNK_ROWS`]
/// for an absent flag). The route has no KV8 context staging and no staged split, and admission
/// keeps one fixed reserve.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct PrefillGeometry {
    pub piece_rows: usize,
    /// The family's chunk-rows flag, named in a capacity refusal as the way to a smaller piece. The
    /// default piece of a wide model needs it as much as an explicit one. It is empty only where no
    /// family named one, as for [`PrefillGeometry::default`].
    pub flag: &'static str,
}

impl Default for PrefillGeometry {
    fn default() -> Self {
        Self {
            piece_rows: DEFAULT_CHUNK_ROWS as usize,
            flag: "",
        }
    }
}

impl PrefillGeometry {
    /// Reads an explicit request. The chunk-rows flag selects the piece size. An explicit fixed
    /// admission is honoured by construction and makes the second element `true`. Every other
    /// explicit option is refused with `route` and `specialist`, the way back to the route
    /// that honours it. A misspelled value gets the parser's refusal, as on the specialist route.
    pub(crate) fn from_request(
        request: &PrefillRequest<'_>,
        names: &PrefillFlagNames,
        route: &str,
        specialist: &str,
    ) -> Result<(Self, bool), EngError> {
        let refuse = |flag: &str, value: &OsStr, why: &str| {
            EngError::BadRequest(format!(
                "engine config: {flag}={} is not supported on the {route} ({why}); {specialist}, or unset {flag}",
                value.to_string_lossy()
            ))
        };
        if !bool_flag(names.chunk_prefill, true, request.chunk_prefill)? {
            return Err(refuse(
                names.chunk_prefill,
                request.chunk_prefill.unwrap_or_default(),
                "it chunks every prefill",
            ));
        }
        let piece_rows = rows_flag(names.chunk_rows, request.chunk_rows)? as usize;
        for (flag, value, why) in [
            (
                names.context_staging,
                request.context_staging,
                "it has no KV8 context staging; the flag is deprecated on it",
            ),
            (
                names.wide_stage,
                request.wide_stage,
                "it has no staged split; the flag is deprecated on it",
            ),
        ] {
            if let Some(value) = value {
                bool_flag(flag, true, Some(value))?;
                return Err(refuse(flag, value, why));
            }
        }
        let fixed = bool_flag(names.fixed_admission, true, request.fixed_admission)?;
        if request.fixed_admission.is_some() && !fixed {
            return Err(refuse(
                names.fixed_admission,
                request.fixed_admission.unwrap_or_default(),
                "it admits against one fixed reserve and has no legacy-headroom mode",
            ));
        }
        Ok((
            Self {
                piece_rows,
                flag: names.chunk_rows,
            },
            request.fixed_admission.is_some(),
        ))
    }

    /// The row-projector capacity, checked against the model's hidden size before any weight loads.
    /// `row_add` takes a whole piece's residual add in one launch. Thus a piece the projector
    /// cannot take is refused here, never reduced, with the flag as the way back.
    pub(crate) fn check_capacity(&self, hidden: usize) -> Result<(), EngError> {
        if self
            .piece_rows
            .checked_mul(hidden)
            .is_none_or(|values| values > ROW_ADD_MAX)
        {
            let way_back = if self.flag.is_empty() {
                String::new()
            } else {
                format!("; set {} to a smaller size", self.flag)
            };
            return Err(EngError::BadRequest(format!(
                "engine config: prefill pieces of {} rows at hidden {hidden} exceed the row projector's one-launch limit of {ROW_ADD_MAX} values{way_back}",
                self.piece_rows
            )));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const NAMES: PrefillFlagNames = PrefillFlagNames {
        chunk_prefill: "FAM_CHUNK_PREFILL",
        chunk_rows: "FAM_CHUNK_ROWS",
        context_staging: "FAM_KV8_STAGE_CONTEXT",
        wide_stage: "FAM_CPF_STAGE_128K",
        fixed_admission: "FAM_KV8_FIXED_ADMISSION",
    };

    /// A request with one flag set, by field name.
    fn one(field: &str, value: &'static str) -> PrefillRequest<'static> {
        let value = OsStr::new(value);
        PrefillRequest {
            chunk_prefill: (field == "chunk_prefill").then_some(value),
            chunk_rows: (field == "chunk_rows").then_some(value),
            context_staging: (field == "context_staging").then_some(value),
            wide_stage: (field == "wide_stage").then_some(value),
            fixed_admission: (field == "fixed_admission").then_some(value),
        }
    }

    fn read(field: &str, value: &'static str) -> Result<(PrefillGeometry, bool), EngError> {
        PrefillGeometry::from_request(
            &one(field, value),
            &NAMES,
            "test shared route",
            "set FAM_SHARED=0 for the specialist route",
        )
    }

    fn text(error: EngError) -> String {
        format!("{error:?}")
    }

    #[test]
    fn nothing_explicit_is_the_default_geometry_without_fixed_admission() {
        let read = PrefillGeometry::from_request(&PrefillRequest::default(), &NAMES, "r", "s");
        let default_rows = DEFAULT_CHUNK_ROWS as usize;
        assert_eq!(
            read,
            Ok((
                PrefillGeometry {
                    piece_rows: default_rows,
                    flag: NAMES.chunk_rows,
                },
                false,
            ))
        );
        assert_eq!(
            PrefillGeometry::default(),
            PrefillGeometry {
                piece_rows: default_rows,
                flag: "",
            }
        );
    }

    #[test]
    fn refuses_each_option_it_cannot_honour_and_names_the_way_back() {
        for (field, flag, value, why) in [
            (
                "chunk_prefill",
                "FAM_CHUNK_PREFILL",
                "0",
                "it chunks every prefill",
            ),
            (
                "context_staging",
                "FAM_KV8_STAGE_CONTEXT",
                "1",
                "it has no KV8 context staging; the flag is deprecated on it",
            ),
            (
                "context_staging",
                "FAM_KV8_STAGE_CONTEXT",
                "0",
                "it has no KV8 context staging; the flag is deprecated on it",
            ),
            (
                "wide_stage",
                "FAM_CPF_STAGE_128K",
                "1",
                "it has no staged split; the flag is deprecated on it",
            ),
            (
                "wide_stage",
                "FAM_CPF_STAGE_128K",
                "0",
                "it has no staged split; the flag is deprecated on it",
            ),
            (
                "fixed_admission",
                "FAM_KV8_FIXED_ADMISSION",
                "0",
                "it admits against one fixed reserve and has no legacy-headroom mode",
            ),
        ] {
            let text = text(read(field, value).unwrap_err());
            assert!(
                text.contains(&format!(
                    "engine config: {flag}={value} is not supported on the test shared route ({why}); \
                     set FAM_SHARED=0 for the specialist route, or unset {flag}",
                )),
                "{text}"
            );
        }
    }

    #[test]
    fn the_chunk_rows_flag_selects_the_piece_size() {
        for (value, rows) in [("16", 16), ("512", 512), ("1024", 1024), ("2048", 2048)] {
            let geometry = PrefillGeometry {
                piece_rows: rows,
                flag: NAMES.chunk_rows,
            };
            assert_eq!(read("chunk_rows", value), Ok((geometry, false)), "{value}");
        }
        let by_default = PrefillGeometry {
            piece_rows: 1024,
            flag: NAMES.chunk_rows,
        };
        assert_eq!(read("chunk_prefill", "1"), Ok((by_default, false)));
        assert_eq!(read("fixed_admission", "1"), Ok((by_default, true)));
    }

    #[test]
    fn a_piece_above_the_row_projector_capacity_is_refused_by_its_flag() {
        let (geometry, _) = read("chunk_rows", "2048").unwrap();
        assert_eq!(geometry.check_capacity(2048), Ok(()));
        let message = text(geometry.check_capacity(4096).unwrap_err());
        assert!(
            message.contains(
                "engine config: prefill pieces of 2048 rows at hidden 4096 exceed the row projector's \
                 one-launch limit of 4194304 values; set FAM_CHUNK_ROWS to a smaller size"
            ),
            "{message}"
        );
        // The default piece fits a hidden of 4096 exactly. Above it a family that named its
        // flag gets the way back; the bare default, which names none, does not.
        let (family_default, _) = read("fixed_admission", "1").unwrap();
        assert_eq!(family_default.check_capacity(4096), Ok(()));
        let message = text(family_default.check_capacity(4097).unwrap_err());
        assert!(
            message.contains(
                "of 1024 rows at hidden 4097 exceed the row projector's one-launch limit of \
                 4194304 values; set FAM_CHUNK_ROWS to a smaller size"
            ),
            "{message}"
        );
        let bare = PrefillGeometry::default();
        let message = text(bare.check_capacity(4097).unwrap_err());
        assert!(message.contains("of 4194304 values"), "{message}");
        assert!(!message.contains("set "), "{message}");
    }

    #[test]
    fn a_misspelled_value_gets_the_parser_refusal() {
        for (field, value) in [
            ("chunk_prefill", "true"),
            ("chunk_rows", "3"),
            ("context_staging", "2"),
            ("wide_stage", "wide"),
            ("fixed_admission", "-1"),
        ] {
            let text = text(read(field, value).unwrap_err());
            assert!(text.contains("must be"), "{field}={value}: {text}");
            assert!(!text.contains("FAM_SHARED"), "{field}={value}: {text}");
        }
    }

    #[test]
    fn bool_flag_takes_zero_one_or_the_default() {
        assert!(!bool_flag("FAM_X", false, None).unwrap());
        assert!(bool_flag("FAM_X", true, None).unwrap());
        assert!(!bool_flag("FAM_X", true, Some(OsStr::new("0"))).unwrap());
        assert!(bool_flag("FAM_X", false, Some(OsStr::new("1"))).unwrap());
        let text = text(bool_flag("FAM_X", true, Some(OsStr::new("true"))).unwrap_err());
        assert!(text.contains("FAM_X must be 0 or 1"), "{text}");
    }

    #[test]
    fn rows_flag_takes_the_listed_sizes_or_the_default() {
        assert_eq!(rows_flag("FAM_ROWS", None), Ok(1024));
        for rows in CHUNK_ROWS {
            assert_eq!(
                rows_flag("FAM_ROWS", Some(OsStr::new(&rows.to_string()))),
                Ok(rows)
            );
        }
        for value in ["016", "4096", "", "1024 "] {
            let text = text(rows_flag("FAM_ROWS", Some(OsStr::new(value))).unwrap_err());
            assert!(
                text.contains("FAM_ROWS must be 16, 128, 512, 1024 or 2048"),
                "{value:?}: {text}"
            );
        }
    }
}
