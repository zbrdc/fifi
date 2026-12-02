//! Prefill geometry flags: the strict value parsers every route of a family shares, and the
//! check that a route with a fixed geometry honours what the environment asks for. One rule for
//! the allowed values lives here; a family passes its flag names, and a route refuses an explicit
//! option it cannot honour before anything loads, so an option never appears to work while the
//! route ignores it.

use std::ffi::OsStr;

use crate::EngError;

/// The piece sizes a chunk-rows flag accepts, in rows.
pub(crate) const CHUNK_ROWS: [u32; 5] = [16, 128, 512, 1024, 2048];

/// The piece size an absent chunk-rows flag selects.
pub(crate) const DEFAULT_CHUNK_ROWS: u32 = 1024;

/// An absent `name` is `default`; `0` and `1` are false and true; every other value is refused.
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

/// An absent `name` is [`DEFAULT_CHUNK_ROWS`]; a value outside [`CHUNK_ROWS`] is refused.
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

/// What the environment asks of the prefill geometry, one entry per option the specialist
/// route of the family takes; `None` is an absent flag.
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

/// The geometry of a loop route that takes none of the options: every prefill is chunked into
/// pieces of `piece_rows` rows, there is no KV8 context staging and no staged split, and
/// admission keeps one fixed reserve.
#[derive(Debug)]
pub(crate) struct FixedGeometry {
    pub piece_rows: u32,
}

impl FixedGeometry {
    /// Checks an explicit request against this geometry. An explicit fixed admission is honoured
    /// by construction and makes the result `true`; every other explicit option is refused with
    /// `route` and `specialist`, the way back to the route that honours it. A misspelled value
    /// gets the parser's refusal, as on the specialist route.
    pub(crate) fn admit(
        &self,
        request: &PrefillRequest<'_>,
        names: &PrefillFlagNames,
        route: &str,
        specialist: &str,
    ) -> Result<bool, EngError> {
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
        let rows = rows_flag(names.chunk_rows, request.chunk_rows)?;
        if rows != self.piece_rows {
            return Err(refuse(
                names.chunk_rows,
                request.chunk_rows.unwrap_or_default(),
                &format!("its prefill pieces are {} rows", self.piece_rows),
            ));
        }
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
        Ok(request.fixed_admission.is_some())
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

    fn admit(piece_rows: u32, request: &PrefillRequest<'_>) -> Result<bool, EngError> {
        FixedGeometry { piece_rows }.admit(
            request,
            &NAMES,
            "test shared route",
            "set FAM_SHARED=0 for the specialist route",
        )
    }

    fn text(error: EngError) -> String {
        format!("{error:?}")
    }

    #[test]
    fn nothing_explicit_is_admitted_without_fixed_admission() {
        assert_eq!(admit(1024, &PrefillRequest::default()), Ok(false));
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
                "chunk_rows",
                "FAM_CHUNK_ROWS",
                "512",
                "its prefill pieces are 1024 rows",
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
            let text = text(admit(1024, &one(field, value)).unwrap_err());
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
    fn honours_what_matches_its_geometry() {
        for (field, value, said) in [
            ("chunk_prefill", "1", false),
            ("chunk_rows", "1024", false),
            ("fixed_admission", "1", true),
        ] {
            assert_eq!(admit(1024, &one(field, value)), Ok(said), "{field}={value}");
        }
        // The geometry decides which piece size is honoured.
        assert_eq!(admit(512, &one("chunk_rows", "512")), Ok(false));
        assert!(text(admit(512, &one("chunk_rows", "1024")).unwrap_err()).contains("512 rows"));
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
            let text = text(admit(1024, &one(field, value)).unwrap_err());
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
