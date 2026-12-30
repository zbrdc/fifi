//! The speculation settings of one engine entry.
//!
//! The member names follow the TabbyAPI / exllamav3 draft keys: `draft_mode`, `num_draft_tokens`,
//! `dynamic_draft_tokens`, `draft_confidence`, `draft_max_rows`, `hybrid_draft_tokens`
//! and `ngram_match_min`. `mtp_model_dir` names the directory that holds the MTP head. Everything
//! stays off except for a `draft_mode` setting that says otherwise.

use crate::EngError;
use std::path::PathBuf;

/// Most drafts a window may carry.
pub(crate) const MAX_DRAFT_TOKENS: u32 = 16;
/// Fewest and most rows a window may have, the pending token included.
pub(crate) const MIN_DRAFT_ROWS: u32 = 2;
pub(crate) const MAX_DRAFT_ROWS: u32 = 64;
/// Longest verbatim passage a hybrid draft may copy.
pub(crate) const MAX_HYBRID_TOKENS: u32 = 256;

const DEFAULT_DRAFT_TOKENS: u32 = 2;
const DEFAULT_MAX_ROWS: u32 = 8;
const DEFAULT_CONFIDENCE: f64 = 0.4;
const DEFAULT_NGRAM_MATCH_MIN: u32 = 2;

/// Where the drafts come from.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum DraftMode {
    /// No speculation: one row per step.
    #[default]
    Disabled,
    /// The tokens that followed the latest earlier occurrence of the context's tail.
    Ngram,
    /// The model's own MTP head, fed with the hidden state of the last verified row.
    Mtp,
    /// A DFlash GGUF sidecar drafter (auto-detects DSpark v1 vs DFlash2 from header metadata).
    Dflash,
    /// Floodgates shallow-loop self-speculative drafting for looped models.
    Floodgates,
}

/// The config text of `draft_mode`.
pub(crate) fn draft_mode_name(mode: DraftMode) -> &'static str {
    match mode {
        DraftMode::Disabled => "disabled",
        DraftMode::Ngram => "ngram",
        DraftMode::Mtp => "mtp",
        DraftMode::Dflash => "dflash",
        DraftMode::Floodgates => "floodgates",
    }
}

/// The `spec.price` decision: whether an arm prices its draft depth against ordinary decoding with
/// the shared [`super::planner::VerifyCostModel`] instead of always spending the whole window room.
///
/// Technical reason: drafting can cost more than it saves, and an arm that never prices `k = 0`
/// cannot stand down in that case. `Speculator::decode` already prices `k = 0` as a first-class
/// candidate and falls back to the plain one-row step on that candidate's win. Thus this decision
/// only says whether the pricer runs.
/// Qualification scope: none. No arm carries a measured profitability receipt, so the qualified
/// default is `false` and every arm keeps its current behaviour.
/// Expansion criteria: per model x hardware profile, after that profile passes the R3 gates. Those
/// gates are token identity with speculation on and off, net decode gain on the code-edit set, no
/// chat regression, and verify-window state byte-equal.
pub(crate) const SPEC_PRICE_VAR: &str = "FIFI_SPEC_PRICE";

/// Tri-state override of [`SPEC_PRICE_VAR`]: `Some(true)` opts in, `Some(false)` is the explicit
/// rollback, and `None` follows the qualified default. An unset or blank value is `None`. A
/// malformed value is refused, so a typo never reads as consent.
pub(crate) fn spec_price_override(raw: Option<&str>) -> Result<Option<bool>, EngError> {
    match raw {
        Some(value) if !value.trim().is_empty() => {
            crate::family::mem::resource_cost::parse_bool_flag(SPEC_PRICE_VAR, value).map(Some)
        }
        _ => Ok(None),
    }
}

/// The capability-qualified default of `spec.price`: `false` until an arm is qualified.
pub(crate) const fn spec_price_qualified_default() -> bool {
    false
}

/// Resolves `spec.price` as `env_override.unwrap_or(qualified_default)`.
pub(crate) fn spec_price_resolved(raw: Option<&str>) -> Result<bool, EngError> {
    Ok(spec_price_override(raw)?.unwrap_or_else(spec_price_qualified_default))
}

/// Reads `spec.price` from the environment. A value the environment cannot render as UTF-8 reads
/// as unset, so it takes the qualified default instead of failing a start.
pub(crate) fn spec_price_from_env() -> Result<bool, EngError> {
    let raw = std::env::var(SPEC_PRICE_VAR).ok();
    spec_price_resolved(raw.as_deref())
}

/// The members of an engine's speculation block, as the config parser holds them.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct SpecOptions {
    pub(crate) draft_mode: Option<String>,
    pub(crate) num_draft_tokens: Option<u32>,
    pub(crate) dynamic_draft_tokens: Option<bool>,
    pub(crate) draft_confidence: Option<f64>,
    pub(crate) draft_max_rows: Option<u32>,
    pub(crate) hybrid_draft_tokens: Option<u32>,
    pub(crate) ngram_match_min: Option<u32>,
    pub(crate) mtp_model_dir: Option<PathBuf>,
    pub(crate) draft_model_path: Option<PathBuf>,
    pub(crate) floodgates_passes: Option<u32>,
    pub(crate) floodgates_lora_path: Option<PathBuf>,
}

impl SpecOptions {
    /// True with no member set.
    pub(crate) fn is_empty(&self) -> bool {
        *self == Self::default()
    }
}

/// The settings after validation.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct SpecConfig {
    pub(crate) mode: DraftMode,
    /// The most drafts of one window.
    pub(crate) num_draft_tokens: usize,
    /// Shorten the window from the calibrated chance that each draft is accepted.
    pub(crate) dynamic: bool,
    /// The running product of acceptance chances below which a draft is not verified.
    pub(crate) confidence: f32,
    /// The most rows of one window, the pending token included.
    pub(crate) max_rows: usize,
    /// A verbatim match of at least this many tokens drafts that many tokens at once. 0 is off.
    pub(crate) hybrid_tokens: usize,
    /// The shortest tail that an n-gram draft needs to find earlier in the context.
    pub(crate) ngram_match_min: usize,
    pub(crate) mtp_model_dir: Option<PathBuf>,
    pub(crate) draft_model_path: Option<PathBuf>,
    pub(crate) floodgates_passes: Option<usize>,
    pub(crate) floodgates_lora_path: Option<PathBuf>,
}

impl Default for SpecConfig {
    /// Speculation off, every other member at its default.
    fn default() -> Self {
        Self {
            mode: DraftMode::Disabled,
            num_draft_tokens: DEFAULT_DRAFT_TOKENS as usize,
            dynamic: false,
            confidence: DEFAULT_CONFIDENCE as f32,
            max_rows: DEFAULT_MAX_ROWS as usize,
            hybrid_tokens: 0,
            ngram_match_min: DEFAULT_NGRAM_MATCH_MIN as usize,
            mtp_model_dir: None,
            draft_model_path: None,
            floodgates_passes: None,
            floodgates_lora_path: None,
        }
    }
}

fn bad(message: String) -> EngError {
    EngError::BadRequest(format!("engine config: {message}"))
}

fn ranged(
    key: &str,
    value: Option<u32>,
    default: u32,
    low: u32,
    high: u32,
) -> Result<usize, EngError> {
    let value = value.unwrap_or(default);
    if !(low..=high).contains(&value) {
        return Err(bad(format!(
            "{key} must be between {low} and {high}, found {value}"
        )));
    }
    Ok(value as usize)
}

/// Parses `draft_mode` by exact match. An absent value parses as `disabled`.
pub(crate) fn draft_mode_of(text: Option<&str>) -> Result<DraftMode, EngError> {
    match text {
        None | Some("disabled") => Ok(DraftMode::Disabled),
        Some("ngram") => Ok(DraftMode::Ngram),
        Some("mtp") => Ok(DraftMode::Mtp),
        Some("dflash") => Ok(DraftMode::Dflash),
        Some("floodgates") => Ok(DraftMode::Floodgates),
        Some(other) => Err(bad(format!(
            "draft_mode must be disabled, ngram, mtp, dflash or floodgates, got {other:?}"
        ))),
    }
}

fn confidence_of(value: Option<f64>) -> Result<f32, EngError> {
    let value = value.unwrap_or(DEFAULT_CONFIDENCE);
    if !(value > 0.0 && value < 1.0) {
        return Err(bad(format!(
            "draft_confidence must be above 0 and below 1, found {value}"
        )));
    }
    Ok(value as f32)
}

impl SpecConfig {
    /// Runs validation on the members. For a disabled entry, this constructor still enforces member
    /// ranges, so a typo shows before the mode turns on. `mtp` needs `mtp_model_dir`, and the other
    /// modes refuse it.
    pub(crate) fn new(options: &SpecOptions) -> Result<Self, EngError> {
        let mode = draft_mode_of(options.draft_mode.as_deref())?;
        let ngram_match_min = ranged(
            "ngram_match_min",
            options.ngram_match_min,
            DEFAULT_NGRAM_MATCH_MIN,
            1,
            64,
        )?;
        let hybrid_tokens = match options.hybrid_draft_tokens {
            None | Some(0) => 0,
            Some(_) => ranged(
                "hybrid_draft_tokens",
                options.hybrid_draft_tokens,
                0,
                ngram_match_min as u32,
                MAX_HYBRID_TOKENS,
            )?,
        };
        let floodgates_passes = match options.floodgates_passes {
            None => None,
            Some(0) => {
                return Err(bad("floodgates_passes must be at least 1, found 0".into()));
            }
            Some(v) => Some(v as usize),
        };
        let config = Self {
            mode,
            num_draft_tokens: ranged(
                "num_draft_tokens",
                options.num_draft_tokens,
                DEFAULT_DRAFT_TOKENS,
                1,
                MAX_DRAFT_TOKENS,
            )?,
            dynamic: options.dynamic_draft_tokens.unwrap_or(false),
            confidence: confidence_of(options.draft_confidence)?,
            max_rows: ranged(
                "draft_max_rows",
                options.draft_max_rows,
                DEFAULT_MAX_ROWS,
                MIN_DRAFT_ROWS,
                MAX_DRAFT_ROWS,
            )?,
            hybrid_tokens,
            ngram_match_min,
            mtp_model_dir: options.mtp_model_dir.clone(),
            draft_model_path: options.draft_model_path.clone(),
            floodgates_passes,
            floodgates_lora_path: options.floodgates_lora_path.clone(),
        };
        match (mode, &config.mtp_model_dir) {
            (DraftMode::Mtp, None) => return Err(bad("draft_mode mtp needs mtp_model_dir".into())),
            (mode, Some(_)) if mode != DraftMode::Mtp => {
                return Err(bad("mtp_model_dir needs draft_mode mtp".into()));
            }
            _ => {}
        }
        match (mode, &config.draft_model_path) {
            (DraftMode::Dflash, None) => {
                return Err(bad("draft_mode dflash needs draft_model_path".into()));
            }
            (mode, Some(_)) if mode != DraftMode::Dflash => {
                return Err(bad("draft_model_path needs draft_mode dflash".into()));
            }
            _ => {}
        }
        if mode != DraftMode::Floodgates && config.floodgates_passes.is_some() {
            return Err(bad("floodgates_passes needs draft_mode floodgates".into()));
        }
        if mode != DraftMode::Floodgates && config.floodgates_lora_path.is_some() {
            return Err(bad(
                "floodgates_lora_path needs draft_mode floodgates".into()
            ));
        }
        Ok(config)
    }

    /// Reports whether a step may run a window.
    pub(crate) fn enabled(&self) -> bool {
        self.mode != DraftMode::Disabled
    }

    /// The most drafts one window carries: the draft ceiling, held to the row cap.
    pub(crate) fn window_drafts(&self) -> usize {
        self.num_draft_tokens.min(self.max_rows - 1)
    }

    /// The most drafts a hybrid window carries: the passage length, held to the row cap.
    pub(crate) fn hybrid_drafts(&self) -> usize {
        self.hybrid_tokens.min(self.max_rows - 1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn options() -> SpecOptions {
        SpecOptions::default()
    }

    #[test]
    fn spec_price_follows_the_qualified_default_until_an_override_says_otherwise() {
        assert!(!spec_price_qualified_default());
        assert!(!spec_price_resolved(None).expect("unset"));
        assert!(!spec_price_resolved(Some("  ")).expect("blank"));
        assert!(spec_price_resolved(Some("1")).expect("opt in"));
        assert!(spec_price_resolved(Some("true")).expect("opt in"));
        assert!(!spec_price_resolved(Some("0")).expect("rollback"));
        assert!(!spec_price_resolved(Some("off")).expect("rollback"));
        assert!(spec_price_resolved(Some("maybe")).is_err());
    }

    #[test]
    fn an_empty_entry_is_disabled_with_the_defaults() {
        let config = SpecConfig::new(&options()).expect("defaults");
        assert_eq!(config, SpecConfig::default());
        assert!(!config.enabled());
        assert_eq!(config.window_drafts(), 2);
        assert_eq!(config.hybrid_drafts(), 0);
    }

    #[test]
    fn the_mode_parses_by_exact_match() {
        for (text, mode) in [
            ("disabled", DraftMode::Disabled),
            ("ngram", DraftMode::Ngram),
            ("mtp", DraftMode::Mtp),
            ("dflash", DraftMode::Dflash),
            ("floodgates", DraftMode::Floodgates),
        ] {
            assert_eq!(draft_mode_of(Some(text)).expect(text), mode);
            assert_eq!(draft_mode_name(mode), text);
        }
        for text in ["", "NGRAM", " mtp", "model", "off"] {
            let message = format!("{:?}", draft_mode_of(Some(text)).expect_err(text));
            assert!(
                message.contains("draft_mode must be disabled, ngram, mtp, dflash or floodgates"),
                "{message}"
            );
        }
    }

    #[test]
    fn floodgates_options_require_floodgates_mode() {
        let mut o = options();
        o.draft_mode = Some("floodgates".into());
        assert!(SpecConfig::new(&o).expect("floodgates").enabled());
        o.floodgates_passes = Some(0);
        assert!(SpecConfig::new(&o).is_err());
        o.floodgates_passes = Some(1);
        o.floodgates_lora_path = Some(PathBuf::from("/fg-lora.gguf"));
        let cfg = SpecConfig::new(&o).expect("floodgates with lora");
        assert_eq!(cfg.floodgates_passes, Some(1));
        o.draft_mode = Some("ngram".into());
        assert!(SpecConfig::new(&o).is_err());
    }

    #[test]
    fn dflash_needs_its_model_path_and_other_modes_refuse_one() {
        let mut o = options();
        o.draft_mode = Some("dflash".into());
        assert!(SpecConfig::new(&o).is_err());
        o.draft_model_path = Some(PathBuf::from("/dflash.gguf"));
        assert!(SpecConfig::new(&o).expect("dflash").enabled());
        o.draft_mode = Some("ngram".into());
        assert!(SpecConfig::new(&o).is_err());
        o.draft_mode = None;
        assert!(SpecConfig::new(&o).is_err());
    }

    #[test]
    fn mtp_needs_its_directory_and_the_others_refuse_one() {
        let mut o = options();
        o.draft_mode = Some("mtp".into());
        assert!(SpecConfig::new(&o).is_err());
        o.mtp_model_dir = Some(PathBuf::from("/m"));
        assert!(SpecConfig::new(&o).expect("mtp").enabled());
        o.draft_mode = Some("ngram".into());
        assert!(SpecConfig::new(&o).is_err());
        o.draft_mode = None;
        assert!(SpecConfig::new(&o).is_err());
    }

    #[test]
    fn each_range_is_enforced_at_both_ends() {
        type Setter = fn(&mut SpecOptions, u32);
        let cases: [(&str, Setter, u32, u32); 4] = [
            (
                "num_draft_tokens",
                |o, v| o.num_draft_tokens = Some(v),
                1,
                MAX_DRAFT_TOKENS,
            ),
            (
                "draft_max_rows",
                |o, v| o.draft_max_rows = Some(v),
                MIN_DRAFT_ROWS,
                MAX_DRAFT_ROWS,
            ),
            ("ngram_match_min", |o, v| o.ngram_match_min = Some(v), 1, 64),
            (
                "hybrid_draft_tokens",
                |o, v| o.hybrid_draft_tokens = Some(v),
                2,
                MAX_HYBRID_TOKENS,
            ),
        ];
        for (key, set, low, high) in cases {
            for ok in [low, high] {
                let mut o = options();
                set(&mut o, ok);
                SpecConfig::new(&o).unwrap_or_else(|e| panic!("{key}={ok}: {e:?}"));
            }
            for refused in [low - 1, high + 1] {
                let mut o = options();
                set(&mut o, refused);
                let message = format!("{:?}", SpecConfig::new(&o).expect_err(key));
                assert!(message.contains(key), "{key}={refused}: {message}");
            }
        }
    }

    #[test]
    fn the_confidence_is_open_at_both_ends() {
        for value in [0.0, 1.0, -0.1, 1.5, f64::NAN] {
            let mut o = options();
            o.draft_confidence = Some(value);
            assert!(SpecConfig::new(&o).is_err(), "{value}");
        }
        let mut o = options();
        o.draft_confidence = Some(0.25);
        assert_eq!(SpecConfig::new(&o).expect("0.25").confidence, 0.25);
    }

    #[test]
    fn a_hybrid_passage_is_never_shorter_than_the_ngram_tail() {
        let mut o = options();
        o.ngram_match_min = Some(6);
        o.hybrid_draft_tokens = Some(5);
        assert!(SpecConfig::new(&o).is_err());
        o.hybrid_draft_tokens = Some(0);
        assert_eq!(SpecConfig::new(&o).expect("off").hybrid_tokens, 0);
    }

    #[test]
    fn windows_are_held_to_the_row_cap() {
        let mut o = options();
        o.num_draft_tokens = Some(8);
        o.draft_max_rows = Some(4);
        o.hybrid_draft_tokens = Some(32);
        let config = SpecConfig::new(&o).expect("config");
        assert_eq!(config.window_drafts(), 3);
        assert_eq!(config.hybrid_drafts(), 3);
        o.draft_max_rows = Some(64);
        let config = SpecConfig::new(&o).expect("config");
        assert_eq!((config.window_drafts(), config.hybrid_drafts()), (8, 32));
    }
}
