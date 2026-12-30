//! Host-side token sampling behind the executor seam.
//!
//! A `Sampler` lives in the per-job `GenerationState`. The executor draws the next token from it
//! inside `decode`, after it has read back the next-token logits. The sampler is pure host code:
//! it never calls a kernel and it needs no random-number crate.
//!
//! Contract mapping (`api/openapi.yaml`, `ChatCompletionRequest`):
//!
//! | Request field | Sampler behavior |
//! | --- | --- |
//! | `temperature` absent | the engine default from `generation_config.json`, else 0.7 (`DEFAULT_TEMPERATURE`) |
//! | `temperature` 0 | greedy: the lowest index among the largest logits, no random draw |
//! | `temperature` above 0 | softmax of `logit / temperature` |
//! | `top_k` absent or 0 | off |
//! | `top_k` above 0 | only the `top_k` largest logits stay (ties go to the lower index) |
//! | `top_p` absent | the engine default from `generation_config.json`, else 1.0 (`DEFAULT_TOP_P`), which keeps everything |
//! | `top_p` below 1 | the smallest set of tokens whose probability mass reaches `top_p` stays |
//!
//! The order is `top_k`, then temperature, then `top_p`. Each sampled token consumes exactly one
//! random draw. The contract has no seed, so production seeds come from `entropy_seed`.
//!
//! The defaults of an absent field belong to the engine, not to this module. Every engine entry
//! resolves them at start (`SamplingDefaults`). The sources are `generation_config.json` in the
//! model directory, a GGUF header, or the contract values for a lone weights file. Two policies
//! read that file, and the switch `FIFI_SAMPLING_FILE_EXTENSIONS` picks one for the process:
//!
//! | Member of `generation_config.json` | Switch off (the default) | Switch on |
//! | --- | --- | --- |
//! | `temperature`, `top_p`, `top_k` | Read. An absent key or JSON `null` keeps the contract value | The same |
//! | `do_sample` | Ignored, whatever its value or type | `false` makes the engine default greedy (`temperature` 0). `true`, an absent key, or `null` change nothing. Any other type is an error |
//! | `repetition_penalty` | Ignored, whatever its value or type | A finite number in `(0.0, 4.0]` is the default of a request that omits the field. An absent key or `null` keeps the neutral 1.0. Any other type, or a value outside the bounds, is an error |
//! | every other member (`min_p`, `typical_p`, `presence_penalty`, ...) | ignored | ignored |
//!
//! A request's field always wins. A `temperature` above 0 samples over a greedy default, and a set
//! `repetition_penalty` replaces the file's. The off policy is the compatibility decision to treat
//! the file as a source of three numbers, not a Hugging Face `GenerationConfig`. The on policy adds
//! the two members above and nothing more. A GGUF header carries neither member under either
//! policy. A wrong type or an out-of-bounds value is an error only under the policy that reads the
//! member. Thus a file whose `do_sample` is `"maybe"` still starts with the switch off.

use crate::EngError;
use crate::checkpoint_json::UniqueValue;
use crate::tokenizer::{ConstraintError, GrammarPhase, LazyGrammarController, LogitBitmask};
use std::cmp::Ordering;
use std::collections::{BTreeMap, BinaryHeap};
use std::fs;
use std::hash::{BuildHasher, Hasher};
use std::io::{ErrorKind, Read};
use std::path::Path;
use std::sync::OnceLock;

pub(crate) const DEFAULT_TEMPERATURE: f64 = 0.7;

pub(crate) const DEFAULT_TOP_P: f64 = 1.0;

/// The neutral multiplicative `repetition_penalty`: a token's logit is left as it is.
pub(crate) const DEFAULT_REPETITION_PENALTY: f64 = 1.0;

/// The contract maximum for `temperature`. The canonical request encoding of `kernels/sample_canon`
/// names the same bound. A unit test pins the two together until they share one definition.
pub(crate) const MAX_TEMPERATURE: f64 = 2.0;

/// Contract bounds for `presence_penalty` and `frequency_penalty`.
pub(crate) const MIN_PENALTY: f64 = -2.0;
pub(crate) const MAX_PENALTY: f64 = 2.0;

/// Contract bounds for `logit_bias` values.
pub(crate) const MIN_LOGIT_BIAS: f64 = -100.0;
pub(crate) const MAX_LOGIT_BIAS: f64 = 100.0;

/// Contract bounds for the multiplicative `repetition_penalty`.
pub(crate) const MIN_REPETITION_PENALTY: f64 = 0.0;
pub(crate) const MAX_REPETITION_PENALTY: f64 = 4.0;

/// Maximum top-k alternatives returned for per-token `logprobs`.
pub(crate) const MAX_CHAT_TOP_LOGPROBS: u8 = 20;
pub(crate) const MAX_COMPLETION_LOGPROBS: u8 = 5;

const MAX_FILE_BYTES: usize = 1024 * 1024;

const FILE_EXTENSIONS_VAR: &str = "FIFI_SAMPLING_FILE_EXTENSIONS";

/// Off until device-qualified. A seeded device run must still show that a request using file
/// defaults draws the tokens of an explicit request with the same values.
pub(crate) fn file_extensions_qualified_default() -> bool {
    false
}

/// The policy for a raw switch word, through the shared scoped-switch rule. While the default is
/// off, only `1`/`true`/`on` opts in. Every other word (unset, the disable words, `no`, a typo) is
/// off. Should the default turn on, the same call applies the fail-closed rollback rule. Under
/// that rule, an unrecognized word disables with a one-time warning instead of keeping the path
/// armed. The raw word is a parameter, never the process environment, so the rule has a portable
/// test. Edition 2024 makes `std::env::set_var` unsafe and the crate denies `unsafe`.
pub(crate) fn file_extensions_enabled_from(raw: Option<&str>) -> bool {
    crate::env_switch::eval_scoped_switch(
        FILE_EXTENSIONS_VAR,
        raw.map(std::ffi::OsStr::new),
        file_extensions_qualified_default(),
    )
}

/// Whether this process reads `do_sample` and `repetition_penalty` from
/// `generation_config.json` (`FIFI_SAMPLING_FILE_EXTENSIONS`).
pub(crate) fn file_extensions_enabled() -> bool {
    file_extensions_enabled_from(std::env::var(FILE_EXTENSIONS_VAR).ok().as_deref())
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct SamplingDefaults {
    pub(crate) temperature: f64,
    pub(crate) top_p: f64,
    pub(crate) top_k: u32,
    /// The `repetition_penalty` of a request that omits the field. The contract value 1.0 is the
    /// neutral penalty. A file's value reaches it only under the extensions policy.
    pub(crate) repetition_penalty: f64,
}

impl SamplingDefaults {
    pub(crate) const CONTRACT: Self = Self {
        temperature: DEFAULT_TEMPERATURE,
        top_p: DEFAULT_TOP_P,
        top_k: 0,
        repetition_penalty: DEFAULT_REPETITION_PENALTY,
    };

    /// The defaults of a model path that names one weights file: the contract values, with no
    /// `generation_config.json` read. A file in a directory with other models has no side file of
    /// its own. Pass the directory to use its `generation_config.json`. The record carries the
    /// policy of the process, which the start line quotes for every engine alike.
    pub(crate) fn of_lone_file() -> LoadedDefaults {
        LoadedDefaults {
            values: Self::CONTRACT,
            from_file: false,
            file_extensions: file_extensions_enabled(),
        }
    }

    /// Reads the defaults from `generation_config.json` in `model_dir` under the policy of this
    /// process (`FIFI_SAMPLING_FILE_EXTENSIONS`).
    pub(crate) fn from_model_dir(model_dir: &Path) -> Result<LoadedDefaults, EngError> {
        Self::from_model_dir_with(
            model_dir,
            std::env::var(FILE_EXTENSIONS_VAR).ok().as_deref(),
        )
    }

    /// Reads the defaults from `generation_config.json` in `model_dir` under the policy selected
    /// by the raw `FIFI_SAMPLING_FILE_EXTENSIONS` word `switch`. Reports whether the file
    /// supplied the defaults and which policy applied. An absent file, an absent key, or an
    /// explicit JSON `null` for a key keeps that key's contract default. A Hugging Face config
    /// carries `null` for an unset field. A file that cannot be read, is not a regular file,
    /// exceeds 1 MiB, or is not JSON is an error. A value outside the contract bounds is also an
    /// error. Thus a broken checkpoint stops the engine start instead of sampling at silently
    /// different settings. The reader reads, validates, and reports `do_sample`
    /// and `repetition_penalty` only under the on policy.
    pub(crate) fn from_model_dir_with(
        model_dir: &Path,
        switch: Option<&str>,
    ) -> Result<LoadedDefaults, EngError> {
        let file_extensions = file_extensions_enabled_from(switch);
        let path = model_dir.join("generation_config.json");
        let metadata = match fs::metadata(&path) {
            Ok(metadata) => metadata,
            Err(error) if error.kind() == ErrorKind::NotFound => {
                return Ok(LoadedDefaults {
                    values: Self::CONTRACT,
                    from_file: false,
                    file_extensions,
                });
            }
            Err(error) => {
                return Err(EngError::Checkpoint(format!(
                    "generation_config.json could not be read: {error}"
                )));
            }
        };
        // Only a regular file may feed the defaults: a FIFO, a directory, or a device is an
        // error that names the path, never a silent fallback.
        if !metadata.is_file() {
            return Err(EngError::Checkpoint(format!(
                "generation_config.json must be a regular file: {}",
                path.display()
            )));
        }
        let bytes = read_capped(&path)?;
        let root = serde_json::from_slice::<UniqueValue>(&bytes)
            .map_err(|error| {
                EngError::Checkpoint(format!("generation_config.json parse failed: {error}"))
            })?
            .0;
        if !root.is_object() {
            return Err(EngError::Checkpoint(
                "generation_config.json must hold a JSON object".to_string(),
            ));
        }
        let three_numbers = Self {
            temperature: file_number(
                &root,
                "temperature",
                DEFAULT_TEMPERATURE,
                0.0,
                MAX_TEMPERATURE,
            )?,
            top_p: file_number(&root, "top_p", DEFAULT_TOP_P, 0.0, 1.0)?,
            top_k: file_top_k(&root)?,
            repetition_penalty: DEFAULT_REPETITION_PENALTY,
        };
        let values = if file_extensions {
            with_file_extensions(&root, three_numbers)?
        } else {
            three_numbers
        };
        Ok(LoadedDefaults {
            values,
            from_file: true,
            file_extensions,
        })
    }
}

impl SamplingDefaults {
    /// Reads the defaults a GGUF file carries in its own header: `general.sampling.temp`,
    /// `general.sampling.top_k` and `general.sampling.top_p`. An absent key keeps the contract
    /// default of that key. A value outside the contract bounds is an error that names the key. A
    /// header carries no `do_sample` or `repetition_penalty` key under either policy, so the
    /// penalty stays neutral.
    pub(crate) fn from_gguf(path: &Path) -> Result<Self, EngError> {
        use crate::weights::{MetaValue, shared_header};
        let bad = |message: String| EngError::Checkpoint(format!("{}: {message}", path.display()));
        let header = shared_header(path, 256 << 20)?;
        let number = |key: &str, fallback: f64, low: f64, high: f64| -> Result<f64, EngError> {
            let value = match header.meta(key) {
                None => return Ok(fallback),
                Some(MetaValue::F32(value)) => f64::from(*value),
                Some(MetaValue::F64(value)) => *value,
                Some(_) => return Err(bad(format!("{key} must be a number"))),
            };
            if (low..=high).contains(&value) {
                Ok(value)
            } else {
                Err(bad(format!(
                    "{key} must be between {low} and {high}, found {value}"
                )))
            }
        };
        let top_k = match header.meta("general.sampling.top_k") {
            None => 0,
            Some(MetaValue::U32(value)) => *value,
            Some(MetaValue::I32(value)) => u32::try_from(*value)
                .map_err(|_| bad("general.sampling.top_k must not be negative".to_string()))?,
            Some(_) => return Err(bad("general.sampling.top_k must be an integer".to_string())),
        };
        Ok(Self {
            temperature: number(
                "general.sampling.temp",
                DEFAULT_TEMPERATURE,
                0.0,
                MAX_TEMPERATURE,
            )?,
            top_p: number("general.sampling.top_p", DEFAULT_TOP_P, 0.0, 1.0)?,
            top_k,
            repetition_penalty: DEFAULT_REPETITION_PENALTY,
        })
    }
}

/// Reads at most `MAX_FILE_BYTES + 1` bytes of the file, so a longer file cannot inflate memory
/// or reach the parser. A file over the cap is an error that names the path and the cap.
fn read_capped(path: &Path) -> Result<Vec<u8>, EngError> {
    let could_not_read = |error: std::io::Error| {
        EngError::Checkpoint(format!("generation_config.json could not be read: {error}"))
    };
    let mut bytes = Vec::new();
    fs::File::open(path)
        .map_err(could_not_read)?
        .take(MAX_FILE_BYTES as u64 + 1)
        .read_to_end(&mut bytes)
        .map_err(could_not_read)?;
    if bytes.len() > MAX_FILE_BYTES {
        return Err(EngError::Checkpoint(format!(
            "generation_config.json is larger than 1 MiB ({} bytes): {}",
            MAX_FILE_BYTES,
            path.display()
        )));
    }
    Ok(bytes)
}

/// Reads one number member of `generation_config.json` and validates the contract bounds
/// `[low, high]`. An absent key keeps `fallback`. So does an explicit JSON `null`. A wrong type
/// names the JSON type.
fn file_number(
    root: &serde_json::Value,
    key: &str,
    fallback: f64,
    low: f64,
    high: f64,
) -> Result<f64, EngError> {
    let Some(value) = root.get(key) else {
        return Ok(fallback);
    };
    if value.is_null() {
        return Ok(fallback);
    }
    let found = value.as_f64().ok_or_else(|| {
        EngError::Checkpoint(format!(
            "generation_config.json {key} must be a number, found {}",
            json_type(value)
        ))
    })?;
    if !(low..=high).contains(&found) {
        return Err(EngError::Checkpoint(format!(
            "generation_config.json {key} must be between {low} and {high}, found {found}"
        )));
    }
    Ok(found)
}

/// The JSON type name of `value` for an error message: `string`, `number`, `boolean`, `array`,
/// `object`, or `null`. The loader echoes only the type of a wrong-typed value, never the value.
fn json_type(value: &serde_json::Value) -> &'static str {
    match value {
        serde_json::Value::Null => "null",
        serde_json::Value::Bool(_) => "boolean",
        serde_json::Value::Number(_) => "number",
        serde_json::Value::String(_) => "string",
        serde_json::Value::Array(_) => "array",
        serde_json::Value::Object(_) => "object",
    }
}

/// Reads the `top_k` member of `generation_config.json`: a non-negative integer that fits a `u32`.
/// An absent key is off. So is an explicit JSON `null`. A wrong type names the JSON type.
fn file_top_k(root: &serde_json::Value) -> Result<u32, EngError> {
    let Some(value) = root.get("top_k") else {
        return Ok(0);
    };
    if value.is_null() {
        return Ok(0);
    }
    let found = value.as_u64().ok_or_else(|| {
        EngError::Checkpoint(format!(
            "generation_config.json top_k must be a non-negative integer, found {}",
            json_type(value)
        ))
    })?;
    u32::try_from(found).map_err(|_| {
        EngError::Checkpoint(format!(
            "generation_config.json top_k must be at most 4294967295, found {found}"
        ))
    })
}

/// The two members of the extensions policy over the three-number defaults of one
/// `generation_config.json`. `do_sample: false` makes the engine default greedy. A finite
/// `repetition_penalty` in the contract bounds `(0.0, 4.0]` is the default of a request that omits
/// the field. An absent key or an explicit JSON `null` changes nothing. A wrong type names the JSON
/// type, never the value. A value outside the bounds names the bounds.
fn with_file_extensions(
    root: &serde_json::Value,
    mut values: SamplingDefaults,
) -> Result<SamplingDefaults, EngError> {
    // `do_sample: false` selects greedy decoding through the one rule the sampler has for it: a
    // default temperature of 0, which a request that sets a temperature above 0 overrides.
    if file_sampling_off(root)? {
        values.temperature = 0.0;
    }
    values.repetition_penalty = file_repetition_penalty(root)?;
    Ok(values)
}

/// Reads the `do_sample` member: `true` for a file that switches sampling off. `do_sample: true`,
/// an absent key, or an explicit JSON `null` keeps the default. Any other type is an error
/// that names the JSON type.
fn file_sampling_off(root: &serde_json::Value) -> Result<bool, EngError> {
    match root.get("do_sample") {
        None | Some(serde_json::Value::Null) => Ok(false),
        Some(serde_json::Value::Bool(do_sample)) => Ok(!*do_sample),
        Some(other) => Err(EngError::Checkpoint(format!(
            "generation_config.json do_sample must be a boolean, found {}",
            json_type(other)
        ))),
    }
}

/// Reads the `repetition_penalty` member: a finite number in the contract bounds `(0.0, 4.0]`, the
/// bounds `SamplingParams::with_repetition_penalty` holds a request to. An absent key or an
/// explicit JSON `null` keeps the neutral 1.0. A wrong type names the JSON type. A value outside
/// the bounds is an error, as a file `temperature` outside its bounds is.
fn file_repetition_penalty(root: &serde_json::Value) -> Result<f64, EngError> {
    let found = match root.get("repetition_penalty") {
        None | Some(serde_json::Value::Null) => return Ok(DEFAULT_REPETITION_PENALTY),
        Some(value) => value.as_f64().ok_or_else(|| {
            EngError::Checkpoint(format!(
                "generation_config.json repetition_penalty must be a number, found {}",
                json_type(value)
            ))
        })?,
    };
    if !found.is_finite() || found <= MIN_REPETITION_PENALTY || found > MAX_REPETITION_PENALTY {
        return Err(EngError::Checkpoint(format!(
            "generation_config.json repetition_penalty must be greater than 0 and at most \
             {MAX_REPETITION_PENALTY}, found {found}"
        )));
    }
    Ok(found)
}

/// The sampling defaults of one engine entry and their origin: whether a `generation_config.json`
/// supplied them, and whether the extensions policy (`FIFI_SAMPLING_FILE_EXTENSIONS`) governed the
/// read. The start log line takes its "from file" label from the first flag. Thus the label cannot
/// disagree with the read (no second `exists` call, no race). `GET /v1/system` and the start line
/// take the policy from the second, so a receipt shows which policy applied.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct LoadedDefaults {
    pub(crate) values: SamplingDefaults,
    pub(crate) from_file: bool,
    pub(crate) file_extensions: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct SamplingParams {
    temperature: f64,
    top_p: f64,
    top_k: u32,
    min_p: f64,
    typical_p: f64,
    presence_penalty: f64,
    frequency_penalty: f64,
    repetition_penalty: f64,
}

impl SamplingParams {
    pub(crate) fn new(temperature: f64, top_p: f64, top_k: u32) -> Result<Self, EngError> {
        if !(0.0..=MAX_TEMPERATURE).contains(&temperature) {
            return Err(EngError::BadRequest(format!(
                "temperature must be between 0 and 2, got {temperature}"
            )));
        }
        if !(0.0..=1.0).contains(&top_p) {
            return Err(EngError::BadRequest(format!(
                "top_p must be between 0 and 1, got {top_p}"
            )));
        }
        Ok(Self {
            temperature,
            top_p,
            top_k,
            min_p: 0.0,
            typical_p: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            repetition_penalty: 1.0,
        })
    }

    pub(crate) fn greedy() -> Self {
        Self {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.0,
            typical_p: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            repetition_penalty: 1.0,
        }
    }

    /// Attaches `presence_penalty` and `frequency_penalty` (each finite in `[-2.0, 2.0]`).
    pub(crate) fn with_penalties(
        mut self,
        presence_penalty: f64,
        frequency_penalty: f64,
    ) -> Result<Self, EngError> {
        if !presence_penalty.is_finite() || !(MIN_PENALTY..=MAX_PENALTY).contains(&presence_penalty)
        {
            return Err(EngError::BadRequest(format!(
                "presence_penalty must be between -2 and 2, got {presence_penalty}"
            )));
        }
        if !frequency_penalty.is_finite()
            || !(MIN_PENALTY..=MAX_PENALTY).contains(&frequency_penalty)
        {
            return Err(EngError::BadRequest(format!(
                "frequency_penalty must be between -2 and 2, got {frequency_penalty}"
            )));
        }
        self.presence_penalty = presence_penalty;
        self.frequency_penalty = frequency_penalty;
        Ok(self)
    }

    pub(crate) fn presence_penalty(&self) -> f64 {
        self.presence_penalty
    }

    pub(crate) fn frequency_penalty(&self) -> f64 {
        self.frequency_penalty
    }

    /// Attaches `min_p` and `typical_p` (each finite in `[0.0, 1.0]`) and `repetition_penalty`
    /// (finite in `(0.0, 4.0]`). All three are request-local sampling extensions. Absent fields
    /// take the neutral values (0, 1, 1).
    pub(crate) fn with_extensions(
        self,
        min_p: f64,
        typical_p: f64,
        repetition_penalty: f64,
    ) -> Result<Self, EngError> {
        self.with_min_p(min_p)?
            .with_typical_p(typical_p)?
            .with_repetition_penalty(repetition_penalty)
    }

    pub(crate) fn with_min_p(mut self, min_p: f64) -> Result<Self, EngError> {
        if !min_p.is_finite() || !(0.0..=1.0).contains(&min_p) {
            return Err(EngError::BadRequest(format!(
                "min_p must be between 0 and 1, got {min_p}"
            )));
        }
        self.min_p = min_p;
        Ok(self)
    }

    pub(crate) fn with_typical_p(mut self, typical_p: f64) -> Result<Self, EngError> {
        if !typical_p.is_finite() || !(0.0..=1.0).contains(&typical_p) {
            return Err(EngError::BadRequest(format!(
                "typical_p must be between 0 and 1, got {typical_p}"
            )));
        }
        self.typical_p = typical_p;
        Ok(self)
    }

    pub(crate) fn with_repetition_penalty(
        mut self,
        repetition_penalty: f64,
    ) -> Result<Self, EngError> {
        if !repetition_penalty.is_finite()
            || !(MIN_REPETITION_PENALTY..=MAX_REPETITION_PENALTY).contains(&repetition_penalty)
            || repetition_penalty == MIN_REPETITION_PENALTY
        {
            return Err(EngError::BadRequest(format!(
                "repetition_penalty must be greater than 0 and at most {MAX_REPETITION_PENALTY}, got {repetition_penalty}"
            )));
        }
        self.repetition_penalty = repetition_penalty;
        Ok(self)
    }

    pub(crate) fn min_p(&self) -> f64 {
        self.min_p
    }

    pub(crate) fn typical_p(&self) -> f64 {
        self.typical_p
    }

    pub(crate) fn repetition_penalty(&self) -> f64 {
        self.repetition_penalty
    }

    pub(crate) fn has_penalties(&self) -> bool {
        self.presence_penalty != 0.0
            || self.frequency_penalty != 0.0
            || self.repetition_penalty != 1.0
    }

    /// Whether a draw must truncate the distribution beyond `top_p`.
    pub(crate) fn has_distribution_truncation(&self) -> bool {
        self.min_p > 0.0 || self.typical_p < 1.0
    }

    /// Whether the shared draw must filter the ranked weights before it draws.
    pub(crate) fn needs_truncation(&self) -> bool {
        self.top_p < 1.0 || self.has_distribution_truncation()
    }

    /// Builds the settings of a request. An absent field takes its default from `defaults`:
    /// the values that the engine entry loaded from the `generation_config.json` of its model
    /// directory. A `top_k` above `u32::MAX` keeps every token, so it saturates.
    pub(crate) fn from_request(
        temperature: Option<f64>,
        top_p: Option<f64>,
        top_k: Option<u64>,
        defaults: &SamplingDefaults,
    ) -> Result<Self, EngError> {
        Self::new(
            temperature.unwrap_or(defaults.temperature),
            top_p.unwrap_or(defaults.top_p),
            u32::try_from(top_k.unwrap_or(u64::from(defaults.top_k))).unwrap_or(u32::MAX),
        )
    }

    /// The softmax temperature. 0 selects greedy decoding. Submit reads it for the trace
    /// packet's metadata.
    pub(crate) fn temperature(&self) -> f64 {
        self.temperature
    }

    /// The cumulative mass kept by nucleus sampling. Submit reads it for
    /// the trace packet's metadata.
    pub(crate) fn top_p(&self) -> f64 {
        self.top_p
    }

    /// The number of best candidates kept. 0 keeps every token. Submit reads it for the trace
    /// packet's metadata.
    pub(crate) fn top_k(&self) -> u32 {
        self.top_k
    }

    pub(crate) fn is_greedy(&self) -> bool {
        self.temperature == 0.0
    }
}

pub(crate) fn entropy_seed() -> u64 {
    let mut hasher = std::collections::hash_map::RandomState::new().build_hasher();
    if let Ok(elapsed) = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH) {
        hasher.write_u128(elapsed.as_nanos());
    }
    hasher.finish()
}

/// SplitMix64 (Steele, Lea, and Flood, 2014): a 64-bit generator with one word of state.
#[derive(Clone, Debug, PartialEq, Eq)]
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// A value in [0, 1) from the top 53 bits of the next output.
    fn next_unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / 9_007_199_254_740_992.0
    }
}

/** What the sampler actually considered to choose one token. This holds the leading
 * kept candidates' probabilities over the post-filter (temperature, top_k, top_p)
 * kept mass in ranked order, plus the selected entry's rank. The selected entry is
 * always present and appended for ranks outside the shown prefix. Greedy rows
 * carry no probabilities. Capture is a write-only observation of values
 * `draw_kept` already computed, so it cannot change any decision or draw. */
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct SampleObservation {
    pub(crate) selected: u32,
    /// The selected entry's rank in the ranked order, 0-based.
    pub(crate) selected_rank: u32,
    /// The size of the post-top_p kept set the draw walked.
    pub(crate) kept: u32,
    pub(crate) greedy: bool,
    /// At most `CANDIDATES_SHOWN` kept candidates, plus the selected entry for a rank outside them.
    /// The probabilities sum to at most 1: they are the kept distribution, never a renormalised
    /// presentation set.
    pub(crate) candidates: Vec<(u32, f64)>,
}

/// How many leading kept candidates an observation carries.
const CANDIDATES_SHOWN: usize = 5;

impl SampleObservation {
    /// Fill from the values the walk already computed. Write-only: called after the
    /// decision, and only from `draw_kept`, so every sampling path observes the same
    /// numbers it walked.
    fn fill_sampled(
        &mut self,
        ranked: &[(u32, f32)],
        weights: &[f64],
        mass: f64,
        keep: usize,
        rank: usize,
    ) {
        self.selected = ranked[rank].0;
        self.selected_rank = rank as u32;
        self.kept = keep as u32;
        self.greedy = false;
        let shown = keep.min(CANDIDATES_SHOWN);
        self.candidates.clear();
        self.candidates.extend(
            ranked
                .iter()
                .zip(weights)
                .take(shown)
                .map(|(entry, &w)| (entry.0, w / mass)),
        );
        if rank >= shown {
            self.candidates.push((self.selected, weights[rank] / mass));
        }
    }

    /// A greedy row has no distribution to observe: the argmax token, one kept
    /// candidate, no probabilities.
    fn fill_greedy(&mut self, token: u32) {
        self.selected = token;
        self.selected_rank = 0;
        self.kept = 1;
        self.greedy = true;
        self.candidates.clear();
    }
}

/// One recorded sampling decision: what the sampler considered for choosing `token`. The selected
/// entry's probability is absent on greedy rows. The `offset`/`piece` pair arrives later from the
/// server's replay of the decode batches. The offset is the byte offset of this token's piece in
/// the raw generated text. The pair is absent on positions the replay never reached.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct RecordedSample {
    pub(crate) token: u32,
    pub(crate) rank: u32,
    pub(crate) kept: u32,
    pub(crate) greedy: bool,
    pub(crate) selected_prob: Option<f64>,
    pub(crate) candidates: Vec<(u32, f64)>,
    pub(crate) offset: Option<u32>,
    pub(crate) piece: Option<String>,
}

/// The buffer an armed sampler appends to: one request's positions under an
/// absolute limit, with the truncation flag the trace packet reports. Data
/// only — no invariant lives here, so a poisoned lock recovers with the data.
/// The alignment fields grow only from the server's replay, never from the
/// sampling path.
#[derive(Debug, Default)]
pub(crate) struct CaptureBuffer {
    pub(crate) positions: Vec<RecordedSample>,
    pub(crate) truncated: bool,
    limit: usize,
    /// How many replay tokens the buffer has consumed. The replay and the
    /// sampler see the same stream, so this walks `positions` in order.
    fed: usize,
    /// The bytes of raw generated text the aligned pieces cover.
    pub(crate) raw_len: usize,
    /// True after the replay's token stream disagreed with the recorded positions (or a decode
    /// failed). Alignment stopped, and the offsets before the break stay trustworthy. Latched,
    /// never cleared.
    pub(crate) alignment_error: bool,
    /// Text the decoder flushed at the end that belongs to no single
    /// position — a partial sequence the output limit cut mid-character.
    pub(crate) trailer: String,
}

impl CaptureBuffer {
    /// Attaches the replayed piece and its raw byte offset to the next unfed position. Returns
    /// false and latches `alignment_error` for a replayed token that differs from the token the
    /// sampler recorded for that position. The caller then stops feeding, and offsets before the
    /// break stay valid.
    pub(crate) fn annotate(&mut self, token: u32, piece: &str) -> bool {
        let Some(recorded) = self.positions.get_mut(self.fed) else {
            // The replay ran past the recorded positions. When the buffer
            // truncated, the sampler kept drawing past its budget and those
            // pieces simply have no home — a clean stop, not a disagreement.
            // Without truncation the streams disagree, which is the error.
            if !self.truncated {
                self.alignment_error = true;
            }
            return false;
        };
        if recorded.token != token {
            self.alignment_error = true;
            return false;
        }
        recorded.offset = Some(u32::try_from(self.raw_len).unwrap_or(u32::MAX));
        recorded.piece = Some(piece.to_owned());
        self.fed += 1;
        self.raw_len += piece.len();
        true
    }

    /// Records the decoder's end-of-stream flush as the packet's trailer.
    pub(crate) fn push_trailer(&mut self, text: &str) {
        self.raw_len += text.len();
        self.trailer.push_str(text);
    }
}

pub(crate) type CaptureHandle = std::sync::Arc<std::sync::Mutex<CaptureBuffer>>;

/// Per-token log probability record emitted for a request with `logprobs` requested.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct TokenLogprob {
    pub(crate) token_id: u32,
    pub(crate) logprob: f32,
    pub(crate) top_logprobs: Vec<(u32, f32)>,
}

#[derive(Clone, Debug)]
struct SamplerSnapshot {
    token_counts: BTreeMap<u32, u32>,
    pending_logprobs_len: usize,
    first_top2_margin: Option<f32>,
    rng_state: u64,
}

pub(crate) struct Sampler {
    params: SamplingParams,
    capture: Option<CaptureHandle>,
    /// Optional per-request lazy grammar controller (`None` for unconstrained requests, keeping
    /// zero allocation and zero overhead on the default path).
    grammar: Option<LazyGrammarController>,
    /// Sorted deduplicated `(token_id, bias)` pairs clamped to `[-100.0, 100.0]`.
    logit_bias: Vec<(u32, f32)>,
    /// Ids masked to `-inf` for the next draw only. The session uses this to suppress EOS
    /// until reaching the request's minimum generation length. An empty list is the default path.
    banned_tokens: Vec<u32>,
    /// Per-request generated token counts (excluding prompt/cached prefix tokens).
    token_counts: BTreeMap<u32, u32>,
    /// `Some(top_k)` (`0..=20`) for requests requiring per-token logprobs.
    logprobs_top_k: Option<u8>,
    /// Logprobs captured for drawn tokens since the last batch flush. The sampler rolls them back
    /// on rejection.
    pending_logprobs: Vec<TokenLogprob>,
    /// Checkpoints pushed during speculative verification rounds.
    checkpoints: Vec<SamplerSnapshot>,
    /// The top-two logit margin of this sampler's first draw (log-only): the raw row gap
    /// before temperature, top-k and top-p. `None` until the first `sample` succeeds,
    /// `Some(top1 - top2)` from that draw alone afterwards. One sampler belongs to one
    /// request's generation state, so the latch reads as the margin at the request's first
    /// decode position.
    first_top2_margin: Option<f32>,
    seed: u64,
    rng: SplitMix64,
}

impl Sampler {
    /// Tests and deterministic replays use the explicit seed.
    pub(crate) fn new(params: SamplingParams, seed: u64) -> Self {
        Self {
            params,
            capture: None,
            grammar: None,
            logit_bias: Vec::new(),
            banned_tokens: Vec::new(),
            token_counts: BTreeMap::new(),
            logprobs_top_k: None,
            pending_logprobs: Vec::new(),
            checkpoints: Vec::new(),
            first_top2_margin: None,
            seed,
            rng: SplitMix64::new(seed),
        }
    }

    /// Attaches a sorted/validated `logit_bias` table (`token_id -> [-100.0, 100.0]`).
    pub(crate) fn with_logit_bias(mut self, entries: Vec<(u32, f32)>) -> Result<Self, EngError> {
        let mut map = BTreeMap::new();
        for (id, bias) in entries {
            if !bias.is_finite() || !(MIN_LOGIT_BIAS as f32..=MAX_LOGIT_BIAS as f32).contains(&bias)
            {
                return Err(EngError::BadRequest(format!(
                    "logit_bias for token {id} must be between -100 and 100, got {bias}"
                )));
            }
            map.insert(id, bias);
        }
        self.logit_bias = map.into_iter().collect();
        Ok(self)
    }

    /// Configures per-token `logprobs` capture (`Some(top_k)` in `0..=20`).
    pub(crate) fn with_logprobs(mut self, top_k: Option<u8>) -> Result<Self, EngError> {
        if let Some(k) = top_k
            && k > MAX_CHAT_TOP_LOGPROBS
        {
            return Err(EngError::BadRequest(format!(
                "top_logprobs must be between 0 and {MAX_CHAT_TOP_LOGPROBS}, got {k}"
            )));
        }
        self.logprobs_top_k = top_k;
        Ok(self)
    }

    /// Masks `tokens` to `-inf` for the next draw, replacing any previous mask. The session
    /// clears the mask immediately after the draw. An active mask blocks every device shortcut so
    /// no executor can ignore it.
    pub(crate) fn set_banned_tokens(&mut self, tokens: &[u32]) {
        self.banned_tokens.clear();
        self.banned_tokens.extend_from_slice(tokens);
        self.banned_tokens.sort_unstable();
        self.banned_tokens.dedup();
    }

    /// Attaches an opt-in lazy grammar controller to this sampler.
    pub(crate) fn with_lazy_grammar(mut self, controller: LazyGrammarController) -> Self {
        self.grammar = Some(controller);
        self
    }

    /// Replaces or clears the attached lazy grammar controller.
    pub(crate) fn set_lazy_grammar(&mut self, controller: Option<LazyGrammarController>) {
        self.grammar = controller;
    }

    /// Whether this request carries logit modifiers (penalties, `logit_bias`, or temporary bans).
    pub(crate) fn has_logits_modifiers(&self) -> bool {
        self.params.has_penalties() || !self.logit_bias.is_empty() || !self.banned_tokens.is_empty()
    }

    /// Whether a temporary token ban list (such as `min_tokens` EOS masking) is armed.
    #[cfg(test)]
    pub(crate) fn has_banned_tokens(&self) -> bool {
        !self.banned_tokens.is_empty()
    }

    /// Whether this request captures per-token `logprobs`.
    pub(crate) fn wants_logprobs(&self) -> bool {
        self.logprobs_top_k.is_some()
    }

    /// Whether device-only draw paths must stand down and hand logits to host `Sampler::sample`.
    pub(crate) fn blocks_device_draw(&self) -> bool {
        self.capture.is_some()
            || self.is_constrained()
            || self.has_logits_modifiers()
            || !self.banned_tokens.is_empty()
            || self.wants_logprobs()
            || self.params.has_distribution_truncation()
    }

    /// Like [`Self::blocks_device_draw`], except lazy grammars still in
    /// `GrammarPhase::Unconstrained` may draw on device. The caller must commit the picked token
    /// through [`Self::accept_device_draw`] (or [`Self::accept_device_greedy`]).
    pub(crate) fn blocks_unmasked_device_draw(&self) -> bool {
        self.capture.is_some()
            || self.is_grammar_mask_active()
            || self.has_logits_modifiers()
            || !self.banned_tokens.is_empty()
            || self.wants_logprobs()
            || self.params.has_distribution_truncation()
    }

    /// Whether greedy device shortcuts without host readback are sound for this sampler.
    pub(crate) fn allows_device_greedy(&self) -> bool {
        self.params.is_greedy() && !self.blocks_device_draw()
    }

    /// Drains pending captured logprobs for committed tokens in emission order.
    pub(crate) fn take_logprobs(&mut self) -> Vec<TokenLogprob> {
        std::mem::take(&mut self.pending_logprobs)
    }

    /// Whether this request carries a grammar constraint. This includes waiting for a lazy trigger
    /// prefix, so preemption protects the request and committed tokens feed the trigger.
    pub(crate) fn is_constrained(&self) -> bool {
        self.grammar.is_some()
    }

    /// Whether the next decode step must apply a grammar bitmask. Returns `false` for
    /// unconstrained requests and while a lazy controller is still in `GrammarPhase::Unconstrained`.
    pub(crate) fn is_grammar_mask_active(&self) -> bool {
        self.grammar
            .as_ref()
            .is_some_and(LazyGrammarController::is_constraining)
    }

    /// Optional current phase of the attached lazy grammar controller.
    pub(crate) fn grammar_phase(&self) -> Option<&GrammarPhase> {
        self.grammar.as_ref().map(LazyGrammarController::phase)
    }

    /// Pushes a speculative verification rollback checkpoint for both grammar and sampler state
    /// (generated token frequencies, pending logprobs, margin, RNG state).
    pub(crate) fn checkpoint_state(&mut self) -> Result<usize, EngError> {
        if let Some(ctrl) = self.grammar.as_mut() {
            ctrl.checkpoint().map_err(grammar_err)?;
        }
        self.checkpoints.push(SamplerSnapshot {
            token_counts: self.token_counts.clone(),
            pending_logprobs_len: self.pending_logprobs.len(),
            first_top2_margin: self.first_top2_margin,
            rng_state: self.rng.state,
        });
        Ok(self.checkpoints.len())
    }

    /// Rolls back `depth` speculative checkpoints pushed via [`Self::checkpoint_state`].
    pub(crate) fn rollback_state(&mut self, depth: usize) -> Result<(), EngError> {
        if depth == 0 {
            return Ok(());
        }
        if depth > self.checkpoints.len() {
            return Err(EngError::BadRequest(format!(
                "sampler rollback depth {depth} exceeds checkpoint depth {}",
                self.checkpoints.len()
            )));
        }
        if let Some(ctrl) = self.grammar.as_mut() {
            ctrl.rollback(depth).map_err(grammar_err)?;
        }
        let target = self.checkpoints.len() - depth;
        let snap = self.checkpoints[target].clone();
        self.checkpoints.truncate(target);
        self.token_counts = snap.token_counts;
        self.pending_logprobs.truncate(snap.pending_logprobs_len);
        self.first_top2_margin = snap.first_top2_margin;
        self.rng.state = snap.rng_state;
        Ok(())
    }

    /// Pushes a speculative verification rollback checkpoint onto the grammar controller. Returns
    /// the new checkpoint stack depth (`0` for unconstrained).
    pub(crate) fn checkpoint_grammar(&mut self) -> Result<usize, EngError> {
        let Some(ctrl) = self.grammar.as_mut() else {
            return Ok(0);
        };
        ctrl.checkpoint().map_err(grammar_err)?;
        self.checkpoints.push(SamplerSnapshot {
            token_counts: self.token_counts.clone(),
            pending_logprobs_len: self.pending_logprobs.len(),
            first_top2_margin: self.first_top2_margin,
            rng_state: self.rng.state,
        });
        Ok(ctrl.checkpoint_depth())
    }

    /// Rolls back `depth` speculative checkpoints on the grammar controller.
    pub(crate) fn rollback_grammar(&mut self, depth: usize) -> Result<(), EngError> {
        let Some(ctrl) = self.grammar.as_mut() else {
            if depth == 0 {
                return Ok(());
            }
            return Err(EngError::BadRequest(
                "cannot roll back grammar checkpoints on an unconstrained sampler".to_owned(),
            ));
        };
        ctrl.rollback(depth).map_err(grammar_err)?;
        if depth > 0 && depth <= self.checkpoints.len() {
            let target = self.checkpoints.len() - depth;
            let snap = self.checkpoints[target].clone();
            self.checkpoints.truncate(target);
            self.token_counts = snap.token_counts;
            self.pending_logprobs.truncate(snap.pending_logprobs_len);
            self.first_top2_margin = snap.first_top2_margin;
            self.rng.state = snap.rng_state;
        }
        Ok(())
    }

    /// Clears saved speculative checkpoints after a verification round commits.
    pub(crate) fn clear_grammar_checkpoints(&mut self) {
        self.checkpoints.clear();
        if let Some(ctrl) = self.grammar.as_mut() {
            ctrl.clear_checkpoints();
        }
    }

    /// Advances the attached lazy grammar controller with a token emitted outside `Sampler::sample`
    /// (such as a pre-trigger device greedy or shortlist pick).
    pub(crate) fn observe_external_token(&mut self, token: u32) -> Result<(), EngError> {
        if self.params.has_penalties() {
            *self.token_counts.entry(token).or_insert(0) += 1;
        }
        let Some(ctrl) = self.grammar.as_mut() else {
            return Ok(());
        };
        ctrl.accept_token(token).map_err(grammar_err)
    }

    /// A sampler seeded once from system randomness. The server uses this for each job.
    pub(crate) fn from_entropy(params: SamplingParams) -> Self {
        Self::new(params, entropy_seed())
    }

    pub(crate) fn is_greedy(&self) -> bool {
        self.params.is_greedy()
    }

    /// A greedy sampler. It never draws from its generator.
    pub(crate) fn greedy() -> Self {
        Self::new(SamplingParams::greedy(), 0)
    }

    /// The generator state: one word, so two samplers drawing the same number of times from the
    /// same seed report the same value. Tests of the verification window compare it with the state
    /// a one-row run leaves. A window that draws a row too many or too few moves it. The state
    /// contract names it outside `cfg(test)` through [`Self::state_digest`].
    pub(crate) fn rng_state(&self) -> u64 {
        self.rng.state
    }

    /// The digest that names this request's sampler and RNG state. It covers the sampling
    /// parameters, seed, generator state, generated-token counts read by the penalties, and logit
    /// bias. The grammar controller is a `Sampler` field too. The state contract names it as its
    /// own kind through [`Self::grammar_state_digest`]. This is an identity for comparing two
    /// samplers, not a serialized form. A continuation restores the sampler through its own
    /// snapshot, never through this digest.
    pub(crate) fn state_digest(&self) -> String {
        let bias: Vec<(u32, u32)> = self
            .logit_bias
            .iter()
            .map(|&(token, bias)| (token, bias.to_bits()))
            .collect();
        let base = (
            self.params.temperature.to_bits(),
            self.params.top_p.to_bits(),
            self.params.top_k,
            self.params.presence_penalty.to_bits(),
            self.params.frequency_penalty.to_bits(),
            self.seed,
            self.rng_state(),
            &self.token_counts,
            &bias,
        );
        if self.params.has_distribution_truncation() || self.params.repetition_penalty != 1.0 {
            crate::family::execution_identity::digest_of(
                "fifi-sampler-v2",
                &(
                    base,
                    self.params.min_p.to_bits(),
                    self.params.typical_p.to_bits(),
                    self.params.repetition_penalty.to_bits(),
                ),
            )
        } else {
            crate::family::execution_identity::digest_of("fifi-sampler-v1", &base)
        }
    }

    /// The digest that names the active grammar, its phase, and its position, or `None` for
    /// requests without a lazy grammar.
    pub(crate) fn grammar_state_digest(&self) -> Option<String> {
        self.grammar.as_ref().map(|grammar| grammar.state_digest())
    }

    /// The settings in force. The server's end-to-end probe records them for its tests.
    pub(crate) fn params(&self) -> SamplingParams {
        self.params
    }

    /// The seed that the generator started from. The generator state is not exposed.
    pub(crate) fn seed(&self) -> u64 {
        self.seed
    }

    /// The top-two logit margin at the first decode position of this request (log-only).
    /// `None` until the first draw. The host full-row `sample` and the non-greedy device
    /// shortlist (`sample_shortlist`) both latch it from that draw's top two logits. The
    /// greedy device argmax (`record_device_greedy`) returns only the selected token, no
    /// runner-up logit, so that path leaves it `None`.
    pub(crate) fn first_top2_margin(&self) -> Option<f32> {
        self.first_top2_margin
    }

    /// Returns the next token id. `logits` holds one finite value per vocabulary entry.
    /// Empty, oversized, or non-finite logits fail with `Backend`, because they mean that the
    /// forward pass produced invalid numbers.
    ///
    /// An armed sampler also records the decision (see [`Sampler::arm_capture`]). Arming changes no
    /// decision and no draw. With an opt-in lazy grammar controller attached, unconstrained phases
    /// sample directly from `logits` with zero bitmask allocation. Active phases mask disallowed
    /// logits to `-inf` before sampling and advance the controller with the picked token.
    pub(crate) fn sample(&mut self, logits: &[f32]) -> Result<u32, EngError> {
        check_logits(logits)?;
        let has_modifiers = self.has_logits_modifiers();
        let has_bans = !self.banned_tokens.is_empty();
        let bitmask = match self.grammar.as_mut() {
            Some(ctrl) => ctrl.next_bitmask().map_err(grammar_err)?,
            None => None,
        };

        let token = if !has_modifiers && bitmask.is_none() {
            let tok = self.sample_unmasked(logits)?;
            if let Some(top_k) = self.logprobs_top_k {
                self.pending_logprobs
                    .push(compute_token_logprob(logits, tok, top_k));
            }
            tok
        } else {
            let mut working = logits.to_vec();
            if has_modifiers {
                self.apply_modifiers(&mut working);
            }
            let tok = match bitmask {
                Some(mask)
                    if !mask.has_any_allowed_in(working.len())
                        && matches!(self.grammar_phase(), Some(GrammarPhase::Constrained)) =>
                {
                    let eos = self.empty_grammar_mask_eos(working.len())?;
                    let eos_logit = working[eos as usize];
                    working.fill(f32::NEG_INFINITY);
                    working[eos as usize] = eos_logit;
                    eos
                }
                Some(mask) => {
                    mask.apply_to_logits(&mut working);
                    if working.len() > mask.vocab {
                        working[mask.vocab..].fill(f32::NEG_INFINITY);
                    }
                    self.sample_masked(&working)?
                }
                None if has_bans => self.sample_masked(&working)?,
                None => self.sample_unmasked(&working)?,
            };
            if let Some(top_k) = self.logprobs_top_k {
                self.pending_logprobs
                    .push(compute_token_logprob(&working, tok, top_k));
            }
            tok
        };

        // Latch the request's first-decode margin after the row proved valid (empty or
        // non-finite rows fail above and leave the latch untouched).
        if self.first_top2_margin.is_none() {
            self.first_top2_margin = top2_margin(logits);
        }
        if let Some(ctrl) = self.grammar.as_mut()
            && let Err(err) = ctrl.accept_token(token)
        {
            if self.logprobs_top_k.is_some() {
                self.pending_logprobs.pop();
            }
            return Err(grammar_err(err));
        }
        if self.params.has_penalties() {
            *self.token_counts.entry(token).or_insert(0) += 1;
        }
        Ok(token)
    }

    fn apply_modifiers(&self, logits: &mut [f32]) {
        for &(tok, bias) in &self.logit_bias {
            if let Some(slot) = logits.get_mut(tok as usize) {
                *slot = (*slot + bias).clamp(-f32::MAX, f32::MAX);
            }
        }
        if self.params.repetition_penalty != 1.0 {
            let penalty = self.params.repetition_penalty as f32;
            for (&tok, &count) in &self.token_counts {
                if count == 0 {
                    continue;
                }
                if let Some(slot) = logits.get_mut(tok as usize) {
                    *slot = if *slot > 0.0 {
                        *slot / penalty
                    } else {
                        *slot * penalty
                    }
                    .clamp(-f32::MAX, f32::MAX);
                }
            }
        }
        if self.params.has_penalties() {
            for (&tok, &count) in &self.token_counts {
                if count == 0 {
                    continue;
                }
                if let Some(slot) = logits.get_mut(tok as usize) {
                    let penalty = (self.params.frequency_penalty * f64::from(count)
                        + self.params.presence_penalty) as f32;
                    *slot = (*slot - penalty).clamp(-f32::MAX, f32::MAX);
                }
            }
        }
        for &tok in &self.banned_tokens {
            if let Some(slot) = logits.get_mut(tok as usize) {
                *slot = f32::NEG_INFINITY;
            }
        }
    }

    fn sample_unmasked(&mut self, logits: &[f32]) -> Result<u32, EngError> {
        if self.capture.is_some() {
            let (token, obs) = self.sample_observed(logits)?;
            self.record(&obs);
            Ok(token)
        } else {
            Ok(self.sample_with_keep(logits)?.0)
        }
    }

    fn empty_grammar_mask_eos(&mut self, vocab: usize) -> Result<u32, EngError> {
        let Some(eos) = self
            .grammar
            .as_ref()
            .map(LazyGrammarController::eos_token_id)
        else {
            return Err(EngError::BadRequest(
                "the active mask removed every vocabulary token".to_owned(),
            ));
        };
        if (eos as usize) >= vocab || self.banned_tokens.contains(&eos) {
            return Err(EngError::BadRequest(
                "the active mask removed every vocabulary token".to_owned(),
            ));
        }
        if self.capture.is_some() {
            // Forced deterministic single-token fallback consumes zero RNG state even on stochastic samplers.
            let mut obs = SampleObservation::default();
            obs.fill_greedy(eos);
            self.record(&obs);
        }
        Ok(eos)
    }

    fn sample_masked(&mut self, masked_logits: &[f32]) -> Result<u32, EngError> {
        if self.capture.is_some() {
            let mut obs = SampleObservation::default();
            let rng = &mut self.rng;
            let (token, _) = pick_row_masked(
                self.params,
                masked_logits,
                || rng.next_unit(),
                Some(&mut obs),
            )?;
            self.record(&obs);
            Ok(token)
        } else {
            let rng = &mut self.rng;
            Ok(pick_row_masked(self.params, masked_logits, || rng.next_unit(), None)?.0)
        }
    }

    /// The next token id and the number of kept candidates. `sample` keeps only the token. The
    /// equivalence tests compare both against the reference implementation. A wrong kept count can
    /// hide behind the same token for a whole row.
    fn sample_with_keep(&mut self, logits: &[f32]) -> Result<(u32, usize), EngError> {
        let rng = &mut self.rng;
        pick_row(self.params, logits, || rng.next_unit(), None)
    }

    /// The next token id with the observation of the decision that chose it. The walk
    /// and the generator behave exactly as `sample`. The observation is write-only,
    /// so capture cannot change the token stream. The equivalence tests assert this with the
    /// generator state included.
    pub(crate) fn sample_observed(
        &mut self,
        logits: &[f32],
    ) -> Result<(u32, SampleObservation), EngError> {
        let mut obs = SampleObservation::default();
        let rng = &mut self.rng;
        let (token, _) = pick_row(self.params, logits, || rng.next_unit(), Some(&mut obs))?;
        Ok((token, obs))
    }

    /// Draws from the complete stable top-20 of a device-validated finite vocabulary.
    /// The original f64 weight and SplitMix64 walk keep the full-row sampler's token stream.
    #[cfg_attr(
        not(any(
            test,
            all(feature = "native-cuda", target_os = "linux"),
            all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
        )),
        expect(dead_code, reason = "used by the CUDA and Metal device shortlist")
    )]
    pub(crate) fn sample_shortlist(
        &mut self,
        ranked: &[(u32, f32)],
        vocab: usize,
    ) -> Result<u32, EngError> {
        if self.capture.is_some() {
            let (token, obs) = self.sample_shortlist_observed(ranked, vocab)?;
            self.record(&obs);
            return Ok(token);
        }
        // Telemetry off must cost nothing on the qualified decode path:
        // no observation is built, so the walk allocates exactly as before.
        Ok(self.sample_shortlist_inner(ranked, vocab, None)?.0)
    }

    /// Arms capture for this request and returns the buffer the sampler appends to. `limit` is the
    /// absolute per-request position budget. The buffer stops growing and reports `truncated`
    /// beyond it. Arming must happen before generation starts because nothing is recorded
    /// retroactively. Arming changes no decision and no draw. The equivalence tests assert the
    /// token stream and generator state stay identical, armed or not.
    pub(crate) fn arm_capture(&mut self, limit: usize) -> CaptureHandle {
        let handle: CaptureHandle = std::sync::Arc::new(std::sync::Mutex::new(CaptureBuffer {
            positions: Vec::new(),
            truncated: false,
            limit,
            fed: 0,
            raw_len: 0,
            alignment_error: false,
            trailer: String::new(),
        }));
        self.capture = Some(std::sync::Arc::clone(&handle));
        handle
    }

    /// Whether an accelerator shortlist path may draw directly from the top-`max_k` logits on
    /// device. For open-vocabulary `top_k == 0` with a finite positive `f32` inverse temperature,
    /// this uses top-`max_k` plus softmax-mass certificate.
    pub(crate) fn can_take_device_shortlist(&self, max_k: u32) -> bool {
        if self.capture_armed()
            || self.is_greedy()
            || self.has_logits_modifiers()
            || self.wants_logprobs()
        {
            return false;
        }
        let params = self.params();
        if (1..=max_k).contains(&params.top_k()) {
            return true;
        }
        if self.open_draw_on_device() {
            let inv_temp = (1.0 / params.temperature()) as f32;
            return inv_temp.is_finite() && inv_temp > 0.0;
        }
        false
    }

    /// Whether an accelerator greedy path may select the next token directly on the device. The
    /// gate keeps active grammar bitmasks, logit modifiers (`min_tokens`, penalties, `logit_bias`),
    /// per-token `logprobs`, first-token margin latching, and sample-trace capture intact.
    pub(crate) fn can_take_device_greedy(
        &self,
        require_latched_margin: bool,
        allow_capture: bool,
    ) -> bool {
        self.is_greedy()
            && !self.is_grammar_mask_active()
            && !self.has_logits_modifiers()
            && !self.wants_logprobs()
            && (!require_latched_margin || self.first_top2_margin().is_some())
            && (allow_capture || !self.capture_armed())
    }

    /// Post-margin, uncaptured device-greedy validation bounded to a non-empty `u32` tokenizer
    /// vocabulary within `1..=session_vocab`.
    #[cfg_attr(
        not(any(
            test,
            all(feature = "native-cuda", target_os = "linux"),
            all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64")
        )),
        allow(dead_code, reason = "called by CUDA and MLX next_token paths")
    )]
    pub(crate) fn can_take_device_greedy_vocab(&self, vocab: usize, session_vocab: usize) -> bool {
        self.can_take_device_greedy(true, false)
            && (1..=session_vocab).contains(&vocab)
            && u32::try_from(vocab).is_ok()
    }

    /// Records a token chosen by an accelerator greedy path and advances any attached
    /// pre-trigger lazy grammar controller.
    pub(crate) fn accept_device_greedy(&mut self, token: u32) -> Result<(), EngError> {
        self.record_device_greedy(token);
        if self.is_constrained() {
            self.observe_external_token(token)?;
        }
        Ok(())
    }

    /// Records a token chosen by an accelerator draw path and advances any attached pre-trigger
    /// lazy grammar controller.
    pub(crate) fn accept_device_draw(&mut self, token: u32) -> Result<(), EngError> {
        self.record_device_draw(token);
        if self.is_constrained() {
            self.observe_external_token(token)?;
        }
        Ok(())
    }

    /// Records an already-selected device argmax without changing the token or RNG state. Like host
    /// greedy sampling, this records one kept token and no probabilities. The device argmax returns
    /// only the selected token, not the runner-up logit. Thus the first-decode top-two margin stays
    /// `None` on this path (the shortlist path latches it).
    pub(crate) fn record_device_greedy(&self, token: u32) {
        debug_assert!(self.is_greedy());
        if self.capture.is_some() {
            let mut observation = SampleObservation::default();
            observation.fill_greedy(token);
            self.record(&observation);
        }
    }

    /// Records a token the device drew from its ranked shortlist. The decision is the selected id
    /// alone, as for the device greedy path. The candidates stayed on the card.
    pub(crate) fn record_device_draw(&self, token: u32) {
        if self.capture.is_some() {
            let mut observation = SampleObservation::default();
            observation.fill_greedy(token);
            self.record(&observation);
        }
    }

    /// Appends one recorded decision. The selected entry's probability comes from
    /// the observation's own candidates — the selected entry is always present
    /// there — so no walk is repeated.
    pub(crate) fn record(&self, obs: &SampleObservation) {
        let Some(handle) = &self.capture else { return };
        let mut buffer = handle
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if buffer.positions.len() >= buffer.limit {
            buffer.truncated = true;
            return;
        }
        let selected_prob = obs
            .candidates
            .iter()
            .find(|&&(id, _)| id == obs.selected)
            .map(|&(_, prob)| prob);
        buffer.positions.push(RecordedSample {
            token: obs.selected,
            rank: obs.selected_rank,
            kept: obs.kept,
            greedy: obs.greedy,
            selected_prob,
            candidates: obs.candidates.clone(),
            offset: None,
            piece: None,
        });
    }

    /// `sample_shortlist` with the decision's observation, filled by the same walk.
    /// The validation, weights, and generator use are identical, so the compact token
    /// stream is unchanged.
    #[cfg_attr(
        not(any(
            test,
            all(feature = "native-cuda", target_os = "linux"),
            all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
        )),
        expect(dead_code, reason = "used by the CUDA and Metal device shortlist")
    )]
    pub(crate) fn sample_shortlist_observed(
        &mut self,
        ranked: &[(u32, f32)],
        vocab: usize,
    ) -> Result<(u32, SampleObservation), EngError> {
        let mut obs = SampleObservation::default();
        let (token, _) = self.sample_shortlist_inner(ranked, vocab, Some(&mut obs))?;
        Ok((token, obs))
    }

    /// The shortlist validation and keep walk both entries share. Passing `obs` fills it, so the
    /// unarmed path allocates nothing.
    fn sample_shortlist_inner(
        &mut self,
        ranked: &[(u32, f32)],
        vocab: usize,
        obs: Option<&mut SampleObservation>,
    ) -> Result<(u32, usize), EngError> {
        if self.is_grammar_mask_active() {
            return Err(EngError::BadRequest(
                "device shortlist cannot run while grammar mask is active".to_owned(),
            ));
        }
        if self.params.is_greedy() || !(1..=20).contains(&self.params.top_k) {
            return Err(EngError::BadRequest(
                "device shortlist requires non-greedy top_k 1 through 20".to_owned(),
            ));
        }
        check_shortlist(ranked, vocab)?;
        // The served CUDA decode draws here (non-greedy device shortlist). The device
        // returns the row's actual top-K logits ranked descending (check_shortlist
        // enforces it), so the first two are the full row's top two: latch the same
        // first-decode margin the host `sample` path latches. Latch before the top_k
        // truncation: a sampled request with top_k=1 still has a top-two gap on the row.
        if self.first_top2_margin.is_none() && ranked.len() >= 2 {
            self.first_top2_margin = Some(ranked[0].1 - ranked[1].1);
        }
        let ranked = &ranked[..vocab.min(self.params.top_k as usize)];
        let (weights, total) = ranked_weights(ranked, self.params.temperature);
        let rng = &mut self.rng;
        draw_kept(
            self.params,
            ranked,
            &weights,
            total,
            || rng.next_unit(),
            obs,
        )
    }

    /// Whether the request armed a capture of its sampling decisions. Only the host walk records
    /// the candidates, so an armed sampler draws on the host.
    #[cfg_attr(
        not(any(test, all(feature = "native-cuda", target_os = "linux"))),
        allow(
            dead_code,
            reason = "used by the CUDA and Metal device samplers and shared step verify adapter"
        )
    )]
    pub(crate) fn capture_armed(&self) -> bool {
        self.capture.is_some()
    }

    /// Produces the active grammar bitmask for the next decode step (`Ok(None)` for unconstrained).
    #[cfg_attr(
        not(any(
            test,
            all(feature = "native-cuda", target_os = "linux"),
            all(feature = "native-metal", target_os = "macos")
        )),
        allow(
            dead_code,
            reason = "used by the CUDA/Metal constrained shortlist path"
        )
    )]
    pub(crate) fn next_grammar_bitmask(&mut self) -> Result<Option<LogitBitmask>, EngError> {
        match self.grammar.as_mut() {
            Some(ctrl) => ctrl.next_bitmask().map_err(grammar_err),
            None => Ok(None),
        }
    }

    /// Whether a CUDA step may answer this constrained sampler's draw on the device via the
    /// bitmask-fused shortlist (+ softmax-mass certificate for open-vocabulary `top_k == 0`).
    /// Requires an active grammar mask and no capture/modifiers/logprobs. With the latched-margin
    /// flag true, it also requires a latched first-token unmasked margin. First-decode margin
    /// telemetry then matches host `sample`.
    #[cfg_attr(
        not(any(
            test,
            all(feature = "native-cuda", target_os = "linux"),
            all(feature = "native-metal", target_os = "macos")
        )),
        allow(
            dead_code,
            reason = "used by the CUDA/Metal constrained shortlist path"
        )
    )]
    pub(crate) fn can_shortlist_sample_masked(&self, require_latched_margin: bool) -> bool {
        if !self.is_grammar_mask_active()
            || self.capture_armed()
            || self.has_logits_modifiers()
            || self.wants_logprobs()
            || (require_latched_margin && self.first_top2_margin().is_none())
        {
            return false;
        }
        if self.params.is_greedy() || (1..=20).contains(&self.params.top_k) {
            return true;
        }
        if self.params.top_k == 0 && !self.params.has_distribution_truncation() {
            let inv_temp = (1.0 / self.params.temperature) as f32;
            return inv_temp.is_finite() && inv_temp > 0.0;
        }
        false
    }

    /// Draws one token from a device-ranked bitmask-filtered shortlist (`0..=20` finite allowed
    /// candidates) for constrained greedy or constrained `top_k` in `1..=20` sampling.
    #[cfg_attr(
        not(any(
            test,
            all(feature = "native-cuda", target_os = "linux"),
            all(feature = "native-metal", target_os = "macos")
        )),
        allow(
            dead_code,
            reason = "used by the CUDA/Metal constrained shortlist path"
        )
    )]
    pub(crate) fn sample_shortlist_masked(
        &mut self,
        ranked: &[(u32, f32)],
        vocab: usize,
    ) -> Result<u32, EngError> {
        if !self.is_grammar_mask_active()
            || self.capture_armed()
            || self.has_logits_modifiers()
            || self.wants_logprobs()
        {
            return Err(EngError::BadRequest(
                "masked device shortlist requires an active grammar mask without capture, modifiers, or logprobs"
                    .to_owned(),
            ));
        }
        if !self.params.is_greedy() && !(1..=20).contains(&self.params.top_k) {
            return Err(EngError::BadRequest(
                "masked device shortlist requires greedy or top_k 1 through 20".to_owned(),
            ));
        }
        check_shortlist_masked(ranked, vocab)?;
        if ranked.is_empty() {
            return Err(EngError::BadRequest(
                "the active mask removed every vocabulary token".to_owned(),
            ));
        }
        if self.params.is_greedy() {
            return Ok(ranked[0].0);
        }
        let ranked = &ranked[..ranked.len().min(self.params.top_k as usize)];
        let (weights, total) = ranked_weights(ranked, self.params.temperature);
        let rng = &mut self.rng;
        Ok(draw_kept(
            self.params,
            ranked,
            &weights,
            total,
            || rng.next_unit(),
            None,
        )?
        .0)
    }

    /// Draws one token of a constrained open-vocabulary (`top_k == 0`) row from its bitmask-fused
    /// device top-20 and masked softmax mass. For fewer than 20 allowed tokens, `ranked` already
    /// contains the complete allowed set and answers directly with zero host fallback. Otherwise
    /// `open_pick` certifies the draw. Without a certificate, this method reads the logits row
    /// and masks it on host using the exact same random unit.
    #[cfg_attr(
        not(any(
            test,
            all(feature = "native-cuda", target_os = "linux"),
            all(feature = "native-metal", target_os = "macos")
        )),
        allow(
            dead_code,
            reason = "used by the CUDA/Metal constrained shortlist path"
        )
    )]
    pub(crate) fn sample_open_shortlist_masked(
        &mut self,
        ranked: &[(u32, f32)],
        vocab: usize,
        mass: f64,
        mask: &LogitBitmask,
        row: impl FnOnce() -> Result<Vec<f32>, EngError>,
    ) -> Result<u32, EngError> {
        if !self.is_grammar_mask_active()
            || self.capture_armed()
            || self.has_logits_modifiers()
            || self.wants_logprobs()
            || self.params.is_greedy()
            || self.params.top_k != 0
            || self.params.has_distribution_truncation()
        {
            return Err(EngError::BadRequest(
                "masked device open draw requires active grammar, non-greedy top_k 0, and no capture"
                    .to_owned(),
            ));
        }
        check_shortlist_masked(ranked, vocab)?;
        if ranked.is_empty() {
            return Err(EngError::BadRequest(
                "the active mask removed every vocabulary token".to_owned(),
            ));
        }
        if ranked.len() < 20 {
            open_draws::note(false);
            let (weights, total) = ranked_weights(ranked, self.params.temperature);
            let rng = &mut self.rng;
            return Ok(draw_kept(
                self.params,
                ranked,
                &weights,
                total,
                || rng.next_unit(),
                None,
            )?
            .0);
        }
        if !mass.is_finite() || mass <= 0.0 {
            return Err(invalid_logits(
                "device masked softmax mass is not a positive finite sum",
            ));
        }
        let unit = self.rng.next_unit();
        if let Some(token) = open_pick(self.params, ranked, mass, unit) {
            open_draws::note(false);
            return Ok(token);
        }
        open_draws::note(true);
        let mut logits = row()?;
        if logits.len() != vocab {
            return Err(invalid_logits(
                "device masked open draw fallback row has the wrong width",
            ));
        }
        check_logits(&logits)?;
        mask.apply_to_logits(&mut logits);
        if logits.len() > mask.vocab {
            logits[mask.vocab..].fill(f32::NEG_INFINITY);
        }
        pick_row_masked(self.params, &logits, || unit, None).map(|(token, _)| token)
    }

    /// Whether a device step may answer this sampler's draw from the device shortlist and the row's
    /// softmax mass ([`Sampler::sample_open_shortlist`]). This applies to an open-vocabulary draw
    /// (`top_k` 0) at a positive temperature with no capture armed. An armed sampler records the
    /// full candidate list, which only the host walk has.
    pub(crate) fn open_draw_on_device(&self) -> bool {
        self.capture.is_none()
            && !self.is_grammar_mask_active()
            && !self.has_logits_modifiers()
            && !self.wants_logprobs()
            && !self.params.is_greedy()
            && self.params.top_k == 0
            && !self.params.has_distribution_truncation()
    }

    /// Like [`Self::open_draw_on_device`], also refusing constrained samplers for callers that
    /// return the sampled token without calling [`Self::observe_external_token`].
    pub(crate) fn open_unconstrained_draw_on_device(&self) -> bool {
        self.open_draw_on_device() && !self.is_constrained()
    }

    /// Draws one token of an open-vocabulary row from its device top-20 and the row's softmax mass.
    /// It matches the host walk's token for every row whose certificate holds. The sampler takes
    /// the one random unit first, exactly as the host walk takes it. For a unit landing where the
    /// mass estimate could change the token (see [`open_pick`]), `row` supplies the full logits
    /// row. The host walk then answers with the same unit, so the token stream equals the host
    /// sampler's for every seed. `mass` is the device sum of `exp((logit - top) / temperature)`.
    #[cfg_attr(
        not(any(
            test,
            all(feature = "native-cuda", target_os = "linux"),
            all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
        )),
        expect(dead_code, reason = "used by the CUDA and Metal device sampler")
    )]
    pub(crate) fn sample_open_shortlist(
        &mut self,
        ranked: &[(u32, f32)],
        vocab: usize,
        mass: f64,
        row: impl FnOnce() -> Result<Vec<f32>, EngError>,
    ) -> Result<u32, EngError> {
        if !self.open_draw_on_device() {
            return Err(EngError::BadRequest(
                "device open draw requires non-greedy top_k 0 and no capture".to_owned(),
            ));
        }
        check_shortlist(ranked, vocab)?;
        if !mass.is_finite() || mass <= 0.0 {
            return Err(invalid_logits(
                "device softmax mass is not a positive finite sum",
            ));
        }
        if self.first_top2_margin.is_none() && ranked.len() >= 2 {
            self.first_top2_margin = Some(ranked[0].1 - ranked[1].1);
        }
        let unit = self.rng.next_unit();
        if let Some(token) = open_pick(self.params, ranked, mass, unit) {
            open_draws::note(false);
            return Ok(token);
        }
        open_draws::note(true);
        let logits = row()?;
        if logits.len() != vocab {
            return Err(invalid_logits(
                "device open draw fallback row has the wrong width",
            ));
        }
        pick_row(self.params, &logits, || unit, None).map(|(token, _)| token)
    }

    /// The token and the number of kept candidates that `sample_with_keep` returns for the
    /// generator's next draw `unit`. The generator does not move, so the call is repeatable. `unit`
    /// must lie in [0, 1). Any other value, NaN included, fails with `BadRequest` before the row is
    /// read. A greedy row ignores a valid `unit`, and invalid logits fail as in `sample_with_keep`.
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "staged for the CUDA device sampler")
    )]
    pub(crate) fn pick_with_unit(
        &self,
        logits: &[f32],
        unit: f64,
    ) -> Result<(u32, usize), EngError> {
        if !(0.0..1.0).contains(&unit) {
            return Err(EngError::BadRequest(format!(
                "the sampling unit must be in [0, 1), got {unit}"
            )));
        }
        pick_row(self.params, logits, || unit, None)
    }
}

/// The largest relative error the device softmax mass can carry against the host's f64 total. The
/// device adds f32 terms (`expf` of an f32 argument, relative error under 2.4e-6 at the weights
/// that matter). It adds at most n / 2048 terms per thread in f32 (under 1e-5 even with every
/// addition rounding the same way). It then reduces them in f64. The bound is three times the sum
/// of the worst cases.
pub(crate) const DEVICE_MASS_RELATIVE_BOUND: f64 = 3.0e-5;

/// The token the host walk draws from a row whose ranked top-20 is `ranked`, for a device mass
/// that certifies the draw, else `None`. `unit` is the walk's one random unit.
///
/// The host walk adds the ranked weights in order, so the prefix sums of the twenty are the host's
/// own bits. The device adds the total over the whole row, known to a relative error of at most
/// [`DEVICE_MASS_RELATIVE_BOUND`]. For `top_p` 1, the target is `unit * total`. The token is the
/// first prefix sum above it. The certificate holds for a target below the twentieth prefix sum
/// and farther than the error bound from every prefix sum. For `top_p` below 1, the kept count is
/// the first prefix sum at or above `top_p * total`. The certificate holds with no prefix sum
/// within the bound of that threshold and one reaching it inside the twenty. The target
/// `unit * kept mass` then uses only host-exact prefix sums.
fn open_pick(params: SamplingParams, ranked: &[(u32, f32)], mass: f64, unit: f64) -> Option<u32> {
    let top = f64::from(ranked.first()?.1);
    let mut cumulative = Vec::with_capacity(ranked.len());
    let mut running = 0.0_f64;
    for &(_, logit) in ranked {
        running += weight(logit, top, params.temperature);
        cumulative.push(running);
    }
    let bound = DEVICE_MASS_RELATIVE_BOUND * mass;
    let (kept, target) = if params.top_p >= 1.0 {
        let target = unit * mass;
        if cumulative.iter().any(|&sum| (sum - target).abs() <= bound) {
            return None;
        }
        (cumulative.len(), target)
    } else {
        let threshold = params.top_p * mass;
        let band = params.top_p * bound;
        if cumulative
            .iter()
            .any(|&sum| (sum - threshold).abs() <= band)
        {
            return None;
        }
        let kept = cumulative.iter().position(|&sum| sum >= threshold)? + 1;
        (kept, unit * cumulative[kept - 1])
    };
    // At top_p 1 the target may lie beyond the twenty: the full row decides.
    let index = cumulative[..kept].iter().position(|&sum| sum > target);
    match index {
        Some(index) => Some(ranked[index].0),
        None if params.top_p >= 1.0 => None,
        None => Some(ranked[kept - 1].0),
    }
}

/// Process-wide counts of open-vocabulary draws answered from the device shortlist and of those
/// that read the full row, logged once per 4,096 draws.
#[cfg_attr(
    not(any(
        test,
        all(feature = "native-cuda", target_os = "linux"),
        all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
    )),
    expect(dead_code, reason = "used by the CUDA and Metal device samplers")
)]
pub(crate) mod open_draws {
    use std::sync::atomic::{AtomicU64, Ordering};

    static DRAWS: AtomicU64 = AtomicU64::new(0);
    static FALLBACKS: AtomicU64 = AtomicU64::new(0);

    /// Records one draw. `fallback` is true for a draw answered by the full row.
    pub(crate) fn note(fallback: bool) {
        let fallbacks =
            FALLBACKS.fetch_add(u64::from(fallback), Ordering::Relaxed) + u64::from(fallback);
        let draws = DRAWS.fetch_add(1, Ordering::Relaxed) + 1;
        if draws.is_multiple_of(4096) {
            eprintln!(
                "sampler: {draws} open-vocabulary draws on the device shortlist, {fallbacks} \
                 read the full row"
            );
        }
    }

    /// The draws and fallbacks counted so far.
    #[cfg(test)]
    pub(crate) fn counts() -> (u64, u64) {
        (
            DRAWS.load(Ordering::Relaxed),
            FALLBACKS.load(Ordering::Relaxed),
        )
    }
}

/// The token and kept count of one row under `params`. The path is the sampler's whole decision:
/// `check_logits`, the greedy argmax, the prefix path, and the ranked paths. `draw` supplies the
/// call's one random unit and runs exactly once, inside `draw_kept` after the path is decided. A
/// greedy row and an error path never call it. Any given `obs` is filled by the walk after the
/// decision — a write-only observation that cannot change the outcome.
fn pick_row(
    params: SamplingParams,
    logits: &[f32],
    draw: impl FnOnce() -> f64,
    mut obs: Option<&mut SampleObservation>,
) -> Result<(u32, usize), EngError> {
    if params.is_greedy() {
        let token = greedy_token(logits, host_greedy_blocks_enabled())?;
        if let Some(obs) = &mut obs {
            obs.fill_greedy(token);
        }
        return Ok((token, 1));
    }
    check_logits(logits)?;
    let temperature = params.temperature;
    let top_k = usize::try_from(params.top_k).unwrap_or(usize::MAX);
    // The open-vocabulary prefix path: with `top_k` off on a row longer than `PREFIX_ROWS`,
    // rank only the prefix first; when its weights provably vanish inside it (`closed`), the
    // full row's weight walk would stop at the same weight and total, so the prefix answers
    // without the full-row sort. Otherwise the full path below runs exactly as before. The
    // random draw is taken only inside `draw_kept`, after the path is decided, so a fallback
    // never spends a second draw.
    if top_k == 0 && logits.len() > PREFIX_ROWS {
        let prefix = ranked_prefix(logits, PREFIX_ROWS);
        let (weights, total, closed) = ranked_weights_prefix(&prefix, temperature);
        if closed {
            #[cfg(test)]
            sample_path::note_prefix();
            return draw_kept(params, &prefix, &weights, total, draw, obs);
        }
        #[cfg(test)]
        sample_path::note_fallback();
    }
    // The ranked candidates. With `top_k` only the best `limit` entries are needed and a
    // bounded heap pulls them in one pass over the row without the full candidate allocation;
    // the open vocabulary takes the whole ranked order so that the normaliser can add the
    // weights exactly like the reference's `weights.iter().sum()`.
    let ranked = if top_k == 0 {
        ranked_row(logits)
    } else if top_k <= HEAP_TOP_K {
        top_ranked(logits, top_k.min(logits.len()))
    } else {
        let mut ranked = ranked_row(logits);
        ranked.truncate(top_k);
        ranked
    };
    let (weights, total) = ranked_weights(&ranked, temperature);
    draw_kept(params, &ranked, &weights, total, draw, obs)
}

/// Samples from a pre-validated logits row with grammar-disallowed entries set to
/// `f32::NEG_INFINITY`. Fails cleanly for a row with every vocabulary position masked out.
fn pick_row_masked(
    params: SamplingParams,
    masked_logits: &[f32],
    draw: impl FnOnce() -> f64,
    mut obs: Option<&mut SampleObservation>,
) -> Result<(u32, usize), EngError> {
    if masked_logits
        .iter()
        .any(|&logit| logit.is_nan() || logit == f32::INFINITY)
    {
        return Err(invalid_logits("masked logits hold a NaN or +inf value"));
    }
    if params.is_greedy() {
        let mut best: Option<(usize, f32)> = None;
        for (index, &logit) in masked_logits.iter().enumerate() {
            if logit.is_finite() && best.is_none_or(|(_, best_val)| logit > best_val) {
                best = Some((index, logit));
            }
        }
        let Some((best_index, _)) = best else {
            return Err(EngError::BadRequest(
                "the active mask removed every vocabulary token".to_owned(),
            ));
        };
        let token = best_index as u32;
        if let Some(obs) = &mut obs {
            obs.fill_greedy(token);
        }
        return Ok((token, 1));
    }

    let mut ranked: Vec<(u32, f32)> = masked_logits
        .iter()
        .enumerate()
        .filter(|&(_, &logit)| logit.is_finite())
        .map(|(index, &logit)| (index as u32, logit))
        .collect();
    if ranked.is_empty() {
        return Err(EngError::BadRequest(
            "the active mask removed every vocabulary token".to_owned(),
        ));
    }
    ranked.sort_unstable_by_key(ranked_key);
    ranked.reverse();
    let top_k = usize::try_from(params.top_k).unwrap_or(usize::MAX);
    if top_k > 0 && ranked.len() > top_k {
        ranked.truncate(top_k);
    }
    let (weights, total) = ranked_weights(&ranked, params.temperature);
    draw_kept(params, &ranked, &weights, total, draw, obs)
}

fn grammar_err(err: ConstraintError) -> EngError {
    EngError::BadRequest(format!("grammar constraint: {err}"))
}

fn compute_token_logprob(logits: &[f32], chosen: u32, top_k: u8) -> TokenLogprob {
    let mut max_val = f64::NEG_INFINITY;
    for &v in logits {
        if v.is_finite() {
            let fv = f64::from(v);
            if fv > max_val {
                max_val = fv;
            }
        }
    }
    if !max_val.is_finite() {
        return TokenLogprob {
            token_id: chosen,
            logprob: 0.0,
            top_logprobs: Vec::new(),
        };
    }
    let mut sum_exp = 0.0_f64;
    for &v in logits {
        if v.is_finite() {
            sum_exp += (f64::from(v) - max_val).exp();
        }
    }
    let log_z = max_val + sum_exp.ln();
    let chosen_val = logits
        .get(chosen as usize)
        .copied()
        .unwrap_or(f32::NEG_INFINITY);
    let chosen_lp = if chosen_val.is_finite() {
        (f64::from(chosen_val) - log_z) as f32
    } else {
        f32::NEG_INFINITY
    };

    let k = (top_k as usize).min(logits.len());
    let mut top_logprobs = Vec::new();
    if k > 0 {
        let mut heap: BinaryHeap<Entry> = BinaryHeap::with_capacity(k);
        for (idx, &v) in logits.iter().enumerate() {
            if !v.is_finite() {
                continue;
            }
            let cand = Entry {
                index: idx as u32,
                logit: v,
            };
            if heap.len() < k {
                heap.push(cand);
            } else if heap
                .peek()
                .copied()
                .is_some_and(|worst| compare_ranked(&cand.pair(), &worst.pair()) == Ordering::Less)
            {
                heap.pop();
                heap.push(cand);
            }
        }
        let mut ranked: Vec<(u32, f32)> = heap.into_iter().map(Entry::pair).collect();
        ranked.sort_unstable_by(compare_ranked);
        top_logprobs.reserve(ranked.len());
        for (id, logit) in ranked {
            top_logprobs.push((id, (f64::from(logit) - log_z) as f32));
        }
    }

    TokenLogprob {
        token_id: chosen,
        logprob: chosen_lp,
        top_logprobs,
    }
}

/// The one keep and cumulative walk every path draws through. `weights` are the weights of `ranked`
/// in ranked order and `total` their sum. The walk matches the reference's. The keep loop walks the
/// ranked weights left to right and keeps the smallest prefix whose mass reaches `top_p` times the
/// total. The call's single `draw()` scales the kept mass. The cumulative walk returns the first
/// kept token whose cumulative weight is above the target. Every path consumes exactly one draw.
/// Returns the token and the number of kept candidates.
fn draw_kept(
    params: SamplingParams,
    ranked: &[(u32, f32)],
    weights: &[f64],
    total: f64,
    draw: impl FnOnce() -> f64,
    mut obs: Option<&mut SampleObservation>,
) -> Result<(u32, usize), EngError> {
    if !params.needs_truncation() {
        return draw_kept_indexed(params, ranked, weights, total, draw, obs);
    }
    let keep = truncation_keep(params, weights);
    if keep.iter().all(|&kept| kept) {
        return draw_kept_indexed(params, ranked, weights, total, draw, obs);
    }
    let mut kept_ranked = Vec::with_capacity(keep.iter().filter(|&&kept| kept).count());
    let mut kept_weights = Vec::with_capacity(kept_ranked.capacity());
    for (index, (&entry, &weight)) in ranked.iter().zip(weights).enumerate() {
        if keep[index] {
            kept_ranked.push(entry);
            kept_weights.push(weight);
        }
    }
    let mass: f64 = kept_weights.iter().sum();
    if kept_ranked.is_empty() || mass.partial_cmp(&0.0) != Some(Ordering::Greater) {
        return Err(invalid_logits("no candidate token"));
    }
    let target = draw() * mass;
    let mut cumulative = 0.0_f64;
    for (rank, (entry, &weight)) in kept_ranked.iter().zip(&kept_weights).enumerate() {
        cumulative += weight;
        if cumulative > target {
            if let Some(obs) = &mut obs {
                obs.fill_sampled(&kept_ranked, &kept_weights, mass, kept_ranked.len(), rank);
            }
            return Ok((entry.0, kept_ranked.len()));
        }
    }
    let last = kept_ranked.len() - 1;
    if let Some(obs) = &mut obs {
        obs.fill_sampled(&kept_ranked, &kept_weights, mass, kept_ranked.len(), last);
    }
    Ok((kept_ranked[last].0, kept_ranked.len()))
}

/// The existing nucleus-only walk, used with no `min_p` or `typical_p` truncation active.
fn draw_kept_indexed(
    params: SamplingParams,
    ranked: &[(u32, f32)],
    weights: &[f64],
    total: f64,
    draw: impl FnOnce() -> f64,
    mut obs: Option<&mut SampleObservation>,
) -> Result<(u32, usize), EngError> {
    let threshold = params.top_p * total;
    let mut keep = 0_usize;
    let mut mass = 0.0_f64;
    for &w in weights {
        mass += w;
        keep += 1;
        if mass >= threshold {
            break;
        }
    }
    let target = draw() * mass;
    let mut cumulative = 0.0_f64;
    for (rank, (entry, &w)) in ranked.iter().zip(weights).enumerate().take(keep) {
        cumulative += w;
        if cumulative > target {
            if let Some(obs) = &mut obs {
                obs.fill_sampled(ranked, weights, mass, keep, rank);
            }
            return Ok((entry.0, keep));
        }
    }
    // Rounding can leave `target` at the total. The last kept token is the answer then.
    let last = keep.saturating_sub(1);
    if let Some(obs) = &mut obs {
        obs.fill_sampled(ranked, weights, mass, keep, last);
    }
    ranked
        .get(last)
        .map(|entry| (entry.0, keep))
        .ok_or_else(|| invalid_logits("no candidate token"))
}

/// The keep mask of the ranked weights after `typical_p`, `top_p` and `min_p`, in that order.
/// Shared with the exact speculative verifier so the target distribution it tests against is the
/// distribution the sampler draws from.
pub(crate) fn truncation_keep(params: SamplingParams, weights: &[f64]) -> Vec<bool> {
    let mut keep = vec![true; weights.len()];
    if weights.is_empty() {
        return keep;
    }
    let total: f64 = weights.iter().sum();
    if total.partial_cmp(&0.0) != Some(Ordering::Greater) {
        return keep;
    }
    if params.typical_p < 1.0 {
        keep_typical(&mut keep, weights, total, params.typical_p);
    }
    if params.top_p < 1.0 {
        keep_nucleus(&mut keep, weights, params.top_p);
    }
    if params.min_p > 0.0 {
        keep_min_p(&mut keep, weights, params.min_p);
    }
    keep
}

/// Typical sampling: keep the tokens whose surprisal is closest to the distribution's entropy,
/// accumulating probability until `typical_p` of the mass is kept. Original rank order is kept
/// for the draw, so the token distribution is unchanged and the RNG walk stays deterministic.
fn keep_typical(keep: &mut [bool], weights: &[f64], total: f64, typical_p: f64) {
    let mut probabilities = Vec::new();
    let mut entropy = 0.0_f64;
    for (index, &weight) in weights.iter().enumerate() {
        if !keep[index] || weight <= 0.0 {
            continue;
        }
        let probability = weight / total;
        entropy -= probability * probability.ln();
        probabilities.push((index, probability));
    }
    if probabilities.len() <= 1 {
        return;
    }
    let mut scored: Vec<(f64, usize, f64)> = probabilities
        .into_iter()
        .map(|(index, probability)| ((-probability.ln() - entropy).abs(), index, probability))
        .collect();
    scored.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    let mut selected = vec![false; weights.len()];
    let mut mass = 0.0_f64;
    for &(_, index, probability) in &scored {
        selected[index] = true;
        mass += probability;
        if mass >= typical_p {
            break;
        }
    }
    for (keep, selected) in keep.iter_mut().zip(selected) {
        *keep &= selected;
    }
}

/// Nucleus sampling over the currently kept weights.
fn keep_nucleus(keep: &mut [bool], weights: &[f64], top_p: f64) {
    let mass: f64 = weights
        .iter()
        .zip(keep.iter())
        .filter(|&(_, &kept)| kept)
        .map(|(&weight, _)| weight)
        .sum();
    if mass.partial_cmp(&0.0) != Some(Ordering::Greater) {
        return;
    }
    let threshold = top_p * mass;
    let mut cumulative = 0.0_f64;
    for index in 0..weights.len() {
        if !keep[index] {
            continue;
        }
        cumulative += weights[index];
        if cumulative >= threshold {
            for later in keep.iter_mut().skip(index + 1) {
                *later = false;
            }
            return;
        }
    }
}

/// `min_p` sampling: keep tokens whose probability is at least `min_p` times the largest kept
/// probability. The weights are unnormalised with the largest equal to one, so the threshold is
/// `min_p` itself.
fn keep_min_p(keep: &mut [bool], weights: &[f64], min_p: f64) {
    let maximum = weights
        .iter()
        .zip(keep.iter())
        .filter(|&(_, &kept)| kept)
        .map(|(&weight, _)| weight)
        .fold(0.0_f64, f64::max);
    if maximum.partial_cmp(&0.0) != Some(Ordering::Greater) {
        return;
    }
    let threshold = min_p * maximum;
    for (index, &weight) in weights.iter().enumerate() {
        if keep[index] && weight < threshold {
            keep[index] = false;
        }
    }
    if !keep.iter().any(|&kept| kept)
        && let Some((index, _)) = weights.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1))
    {
        keep[index] = true;
    }
}

/// Whether `ranked` is a whole, valid top-`min(vocab, 20)` list of a vocabulary of `vocab` values.
/// It must have the right length, every id inside the vocabulary and used once, and every value
/// finite. The entries must be strictly ranked (larger value first, then the lower id).
/// [`Sampler::sample_shortlist`] applies this predicate before drawing. The K-row window can
/// thus apply it while reading the report instead of on meeting a corrupt entry during a draw.
#[cfg_attr(
    not(any(
        test,
        all(feature = "native-cuda", target_os = "linux"),
        all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
    )),
    expect(dead_code, reason = "used by the CUDA and Metal device shortlist")
)]
pub(crate) fn check_shortlist(ranked: &[(u32, f32)], vocab: usize) -> Result<(), EngError> {
    if vocab == 0 || u32::try_from(vocab).is_err() || ranked.len() != vocab.min(20) {
        return Err(invalid_logits("device shortlist has the wrong length"));
    }
    check_shortlist_entries(ranked, vocab)
}

#[cfg_attr(
    not(any(test, all(feature = "native-cuda", target_os = "linux"))),
    allow(dead_code, reason = "used by the CUDA constrained shortlist path")
)]
pub(crate) fn check_shortlist_masked(ranked: &[(u32, f32)], vocab: usize) -> Result<(), EngError> {
    if vocab == 0 || u32::try_from(vocab).is_err() || ranked.len() > vocab.min(20) {
        return Err(invalid_logits(
            "masked device shortlist has the wrong length",
        ));
    }
    check_shortlist_entries(ranked, vocab)
}

fn check_shortlist_entries(ranked: &[(u32, f32)], vocab: usize) -> Result<(), EngError> {
    for (index, &(id, value)) in ranked.iter().enumerate() {
        if id as usize >= vocab
            || !value.is_finite()
            || ranked[..index].iter().any(|entry| entry.0 == id)
            || (index > 0 && compare_ranked(&ranked[index - 1], &ranked[index]) != Ordering::Less)
        {
            return Err(invalid_logits("device shortlist is invalid or not ranked"));
        }
    }
    Ok(())
}

fn invalid_logits(message: &str) -> EngError {
    EngError::Backend {
        operation: "sample",
        message: message.to_string(),
    }
}

fn check_logits_width(logits: &[f32]) -> Result<(), EngError> {
    if logits.is_empty() {
        return Err(invalid_logits("logits are empty"));
    }
    if u32::try_from(logits.len()).is_err() {
        return Err(invalid_logits("logits are longer than u32::MAX"));
    }
    Ok(())
}

pub(crate) fn check_logits(logits: &[f32]) -> Result<(), EngError> {
    check_logits_width(logits)?;
    if logits.iter().any(|logit| !logit.is_finite()) {
        return Err(invalid_logits("logits hold a non-finite value"));
    }
    Ok(())
}

/// The gap between the two largest logits of a row, log-only. `None` for a row without
/// two entries. Ties read as a zero margin, which is exactly the flip risk the number
/// exists to flag.
pub(crate) fn top2_margin(logits: &[f32]) -> Option<f32> {
    let mut top = f32::NEG_INFINITY;
    let mut second = f32::NEG_INFINITY;
    for &logit in logits {
        if logit > top {
            second = top;
            top = logit;
        } else if logit > second {
            second = logit;
        }
    }
    (second > f32::NEG_INFINITY).then_some(top - second)
}

/// The index of the largest logit. A tie goes to the lower index.
fn argmax(logits: &[f32]) -> u32 {
    let mut best_index = 0_usize;
    let mut best_value = f32::NEG_INFINITY;
    for (index, &value) in logits.iter().enumerate() {
        if value > best_value {
            best_index = index;
            best_value = value;
        }
    }
    best_index as u32
}

const GREEDY_BLOCK_SIZE: usize = 256;

/// The greedy token for one row. `blocks` is the cached env decision passed in so a test can pin
/// the gated route. The `OnceLock` it comes from cannot be set from a test.
fn greedy_token(logits: &[f32], blocks: bool) -> Result<u32, EngError> {
    if logits.len() >= GREEDY_BLOCK_SIZE && blocks {
        checked_block_argmax(logits)
    } else {
        check_logits(logits)?;
        Ok(argmax(logits))
    }
}

/// `FIFI_CPU_GREEDY_BLOCKS` rolls the 256-value blocked argmax scan back to scalar scan through the
/// shared fail-safe switch (`env_switch::rollback_default_on`). Absent uses
/// [`checked_block_argmax`] for vocabularies >= 256. That matches `check_logits` + `argmax` bitwise
/// on finite, tied, signed-zero, and non-finite rows. Explicit `0`/`false`/`off`/`no` (or any
/// unrecognized value, with a one-time warning) rolls back to the scalar scan.
fn host_greedy_blocks_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| crate::env_switch::rollback_default_on("FIFI_CPU_GREEDY_BLOCKS"))
}

/// Independent lanes let the compiler vectorize each block. Tracking the first block
/// with the largest value bounds the final scan and preserves the lowest-index tie rule.
fn checked_block_argmax(logits: &[f32]) -> Result<u32, EngError> {
    check_logits_width(logits)?;
    // Accumulate all flags so validation can also process multiple values per iteration.
    if logits.iter().fold(false, |bad, x| bad | !x.is_finite()) {
        return Err(invalid_logits("logits hold a non-finite value"));
    }

    let mut maximum = f32::NEG_INFINITY;
    let mut winning_block = 0;
    for (index, block) in logits.chunks(GREEDY_BLOCK_SIZE).enumerate() {
        let (groups, tail) = block.as_chunks::<8>();
        let mut maxima = [f32::NEG_INFINITY; 8];
        for group in groups {
            for (best, &value) in maxima.iter_mut().zip(group) {
                if value > *best {
                    *best = value;
                }
            }
        }
        let block_max = maxima
            .iter()
            .chain(tail)
            .copied()
            .fold(f32::NEG_INFINITY, f32::max);
        if block_max > maximum {
            maximum = block_max;
            winning_block = index;
        }
    }
    let start = winning_block * GREEDY_BLOCK_SIZE;
    let winner = &logits[start..];
    let offset = winner[..winner.len().min(GREEDY_BLOCK_SIZE)]
        .iter()
        .position(|&value| value == maximum)
        .expect("winning finite block contains its maximum");
    Ok((start + offset) as u32)
}

/// The largest `top_k` the bounded heap takes. Above it the heap's `O(n log top_k)` churn costs
/// more than building the whole ranked order once.
const HEAP_TOP_K: usize = 4096;

/// The number of ranked entries the prefix path ranks before falling back to the full ranked row.
/// With `top_k` off on a longer row, the prefix answers only for weights that provably vanish
/// inside it. The observed nuclei do this by a wide margin at every sampling temperature in use.
const PREFIX_ROWS: usize = 1_024;

/// Independent reference for the maximum used to shift ranked weights.
#[cfg(test)]
fn top_logit(logits: &[f32]) -> f64 {
    let mut top = f32::NEG_INFINITY;
    for &logit in logits {
        if logit > top {
            top = logit;
        }
    }
    f64::from(top)
}

fn weight(logit: f32, top: f64, temperature: f64) -> f64 {
    ((f64::from(logit) - top) / temperature).exp()
}

fn candidate_pairs(logits: &[f32]) -> Vec<(u32, f32)> {
    logits
        .iter()
        .enumerate()
        .map(|(index, &logit)| (index as u32, logit))
        .collect()
}

fn compare_ranked(a: &(u32, f32), b: &(u32, f32)) -> Ordering {
    crate::family::route::compare_desc_with_index(a.0 as usize, a.1, b.0 as usize, b.1)
}

/// A heap entry. Its `Ord` is the ranked order, so the heap's maximum is the ranked worst entry. A
/// bounded heap thus pops away exactly the entries the ranked order would truncate.
#[derive(Clone, Copy, Debug)]
struct Entry {
    index: u32,
    logit: f32,
}

impl Entry {
    fn pair(self) -> (u32, f32) {
        (self.index, self.logit)
    }
}

impl PartialEq for Entry {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for Entry {}

impl PartialOrd for Entry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Entry {
    fn cmp(&self, other: &Self) -> Ordering {
        compare_ranked(&self.pair(), &other.pair())
    }
}

/// The ranked `limit` entries of `logits` from one pass with a bounded heap. It uses `limit`
/// entries of memory, no full candidate allocation, and the reference's tie-break (a tie goes to
/// the lower index). The result is the same set and order as the reference's sort-then-truncate.
fn top_ranked(logits: &[f32], limit: usize) -> Vec<(u32, f32)> {
    let mut heap: BinaryHeap<Entry> = BinaryHeap::with_capacity(limit);
    for (index, &logit) in logits.iter().enumerate() {
        let entry = Entry {
            index: index as u32,
            logit,
        };
        if heap.len() < limit {
            heap.push(entry);
        } else if heap
            .peek()
            .copied()
            .is_some_and(|worst| compare_ranked(&entry.pair(), &worst.pair()) == Ordering::Less)
        {
            heap.pop();
            heap.push(entry);
        }
    }
    let mut ranked: Vec<(u32, f32)> = heap.into_iter().map(Entry::pair).collect();
    ranked.sort_unstable_by(compare_ranked);
    ranked
}

/// A 32-bit key that orders like the logit values: `order_key(a) < order_key(b)` exactly for
/// `a < b` as reals. -0.0 and 0.0 are equal, matching `compare_ranked`.
fn order_key(logit: f32) -> u32 {
    let canonical = if logit == 0.0 { 0.0 } else { logit };
    if canonical.is_sign_negative() {
        !canonical.to_bits()
    } else {
        canonical.to_bits() | 0x8000_0000
    }
}

/// The present sort's composite rank key of an entry: `(order_key(logit) << 32) | !index`. Larger
/// keys rank first and the reversed index breaks ties toward the lower index, exactly
/// as `compare_ranked` orders them. Distinct indices give distinct keys. Thus the key is a total
/// order and a key sort reproduces the comparator sort.
fn ranked_key(entry: &(u32, f32)) -> u64 {
    (u64::from(order_key(entry.1)) << 32) | u64::from(!entry.0)
}

/// The whole row in ranked order: larger logit first, a tie to the lower index, matching the
/// reference sort's order. The composite key (logit key, reversed index) is a total order. Thus a
/// key sort reproduces the reference's comparator sort at a fraction of its cost.
fn ranked_row(logits: &[f32]) -> Vec<(u32, f32)> {
    let mut pairs = candidate_pairs(logits);
    pairs.sort_unstable_by_key(ranked_key);
    // Ascending keys give (logit up, index down); reversed they give the ranked order.
    pairs.reverse();
    pairs
}

/// The first `rows` entries of the ranked order, in ranked order, found in O(n). A partial
/// selection moves the `rows` largest composite keys to the back of the row without the full sort.
/// The same key then sorts the selected entries afterwards, because the order of the elements
/// around the selection point is unspecified. The entries, keys, and tie-breaks are exactly
/// `ranked_row`'s, so the result is the head of the full ranked row. `rows >= logits.len()` returns
/// the whole ranked row.
fn ranked_prefix(logits: &[f32], rows: usize) -> Vec<(u32, f32)> {
    let rows = rows.min(logits.len());
    let mut pairs = candidate_pairs(logits);
    if rows < pairs.len() {
        if rows == 0 {
            pairs.clear();
            return pairs;
        }
        // Ascending keys put the `rows` largest entries in the suffix past index `len - rows`;
        // the selection leaves the order on both sides unspecified, so the suffix is sorted by
        // the same key afterwards.
        let at = pairs.len() - rows;
        pairs.select_nth_unstable_by_key(at, ranked_key);
        pairs.drain(..at);
    }
    pairs.sort_unstable_by_key(ranked_key);
    pairs.reverse();
    pairs
}

/// The unnormalised weights of `ranked` in ranked order and their softmax normaliser `total`,
/// added left to right exactly like the reference's `weights.iter().sum()`.
///
/// The ranked order is required for an exact total because f64 addition is order-dependent. No
/// shortcut can produce the reference's sum without the reference's order. A row of 248,076 weights
/// of about 1e-17 before the top weight totals 1.0000000000025 in row order and exactly 1.0 in
/// ranked order. The one bit-exact saving is a tail that provably vanishes. After an addition
/// leaves the total unchanged and the next ranked weight is no larger, every later weight vanishes
/// too. The loop drops the rest of the row without computing its weights.
///
/// Ulp-level boundary, the one case this early exit can miss: exp's rounding may make neighbouring
/// weights non-monotone in the logit order by one ulp. A vanishing weight followed by a weight
/// just large enough can still change the total again. That occurs only within one ulp of exactly
/// half an ulp of the total. There, the reference's total can come out one ulp larger. Every cutoff
/// comparison keeps the reference's direction for exactly-representable cases
/// (`mass >= threshold` to keep, `cumulative > target` to return). Thus no other observable
/// sampling behaviour changes.
fn ranked_weights(ranked: &[(u32, f32)], temperature: f64) -> (Vec<f64>, f64) {
    let (weights, total, _) = ranked_weights_prefix(ranked, temperature);
    (weights, total)
}

/// The weights, the normaliser, and whether the tail provably vanished. `closed` is true for a loop
/// that stopped at a weight no larger than a stalled previous one. The same walk over a longer
/// ranked row stops at the same weight with the same total. It is false after consuming every entry
/// of `ranked`. A longer row may then still change the total, and only the full row can answer.
/// This is the one loop `ranked_weights` runs.
fn ranked_weights_prefix(ranked: &[(u32, f32)], temperature: f64) -> (Vec<f64>, f64, bool) {
    // Every validated row, prefix and shortlist is nonempty and ranks the maximum first.
    let top = f64::from(ranked[0].1);
    let mut weights = Vec::with_capacity(ranked.len());
    let mut total = 0.0_f64;
    let mut stalled: Option<f64> = None;
    let mut closed = false;
    for &(_, logit) in ranked {
        let w = weight(logit, top, temperature);
        if stalled.is_some_and(|previous| w <= previous) {
            closed = true;
            break;
        }
        let before = total;
        total += w;
        weights.push(w);
        stalled = (total == before).then_some(w);
    }
    (weights, total, closed)
}

/// Test-only bookkeeping of which sampling path answered. A test can assert that the ranked prefix
/// answered a peaked row and that the full ranked row answered a flat one. The counters are per
/// thread and the harness runs each test on its own thread, so parallel tests cannot pollute each
/// other's counts.
#[cfg(test)]
mod sample_path {
    use std::cell::Cell;

    thread_local! {
        static PREFIX: Cell<u64> = const { Cell::new(0) };
        static FALLBACK: Cell<u64> = const { Cell::new(0) };
    }

    pub(super) fn note_prefix() {
        PREFIX.with(|count| count.set(count.get() + 1));
    }

    pub(super) fn note_fallback() {
        FALLBACK.with(|count| count.set(count.get() + 1));
    }

    /// Takes both counters and resets them: (prefix answers, fallback answers).
    pub(super) fn take() -> (u64, u64) {
        let prefix = PREFIX.with(|count| count.replace(0));
        let fallback = FALLBACK.with(|count| count.replace(0));
        (prefix, fallback)
    }
}

#[cfg(test)]
mod tests {
    use super::{
        CANDIDATES_SHOWN, DEFAULT_REPETITION_PENALTY, DEFAULT_TEMPERATURE, DEFAULT_TOP_P,
        LoadedDefaults, PREFIX_ROWS, Sampler, SamplingDefaults, SamplingParams, SplitMix64, argmax,
        check_logits, entropy_seed, file_extensions_enabled_from,
        file_extensions_qualified_default, invalid_logits, pick_row_masked, ranked_prefix,
        ranked_row, ranked_weights, ranked_weights_prefix, sample_path, top_logit, top_ranked,
    };
    use crate::EngError;
    use crate::tokenizer::{AllowedTokenSet, LazyGrammarConfig, LazyGrammarController};
    use std::cmp::Ordering;

    fn compare_f64_desc_with_index(a_idx: usize, a_val: f64, b_idx: usize, b_val: f64) -> Ordering {
        let canon = |value: f64| if value == 0.0 { 0.0 } else { value };
        match (a_val.is_nan(), b_val.is_nan()) {
            (false, true) => Ordering::Less,
            (true, false) => Ordering::Greater,
            (true, true) => a_idx.cmp(&b_idx),
            (false, false) => canon(b_val)
                .total_cmp(&canon(a_val))
                .then_with(|| a_idx.cmp(&b_idx)),
        }
    }

    #[test]
    fn a_gguf_header_supplies_the_sampling_defaults_and_an_absent_key_keeps_the_contract() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("m.gguf");
        std::fs::write(
            &path,
            crate::tokenizer::gguf::tests::tiny_gguf("raon1", "gpt2", "raon"),
        )
        .expect("write");
        let values = SamplingDefaults::from_gguf(&path).expect("defaults");
        assert_eq!(values.top_k, 20);
        assert!((values.temperature - 0.8).abs() < 1e-6, "{values:?}");
        assert!((values.top_p - 0.95).abs() < 1e-6, "{values:?}");
        let bare = dir.path().join("bare.gguf");
        let mut file = b"GGUF".to_vec();
        file.extend_from_slice(&3u32.to_le_bytes());
        file.extend_from_slice(&0u64.to_le_bytes());
        file.extend_from_slice(&0u64.to_le_bytes());
        file.resize(32, 0);
        std::fs::write(&bare, file).expect("write");
        assert_eq!(
            SamplingDefaults::from_gguf(&bare).expect("defaults"),
            SamplingDefaults::CONTRACT
        );
    }

    fn params(temperature: f64, top_p: f64, top_k: u32) -> SamplingParams {
        SamplingParams::new(temperature, top_p, top_k).expect("valid params")
    }

    /// The first-decode margin latch: `None` before any draw, the first row's top-two gap
    /// after it, unchanged by later rows, and a tie reads as zero.
    #[test]
    fn the_first_sample_margin_latches_the_first_row_and_survives_later_draws() {
        let mut sampler = Sampler::new(params(1.0, 1.0, 0), 7);
        assert_eq!(sampler.first_top2_margin(), None, "before any draw");
        sampler.sample(&[0.0, 2.0, 1.0]).expect("draw");
        assert_eq!(sampler.first_top2_margin(), Some(1.0));
        sampler.sample(&[-5.0, 0.0, 4.9]).expect("draw");
        assert_eq!(
            sampler.first_top2_margin(),
            Some(1.0),
            "later draws do not move it"
        );
    }

    /// A one-entry row has no second logit, so the latch reads `None` even after it drew.
    #[test]
    fn a_one_entry_row_leaves_the_first_sample_margin_absent() {
        let mut sampler = Sampler::greedy();
        sampler.sample(&[3.0]).expect("draw");
        assert_eq!(sampler.first_top2_margin(), None);
    }

    /// A tied first row reports the flip risk as a zero margin.
    #[test]
    fn a_tied_first_row_reports_a_zero_margin() {
        let mut sampler = Sampler::greedy();
        sampler.sample(&[1.5, 1.5, 0.0]).expect("draw");
        assert_eq!(sampler.first_top2_margin(), Some(0.0));
    }

    /// The served non-greedy CUDA decode draws through the device shortlist; its first
    /// two ranked logits are the row's top two, so the shortlist latches the same margin
    /// the host full-row `sample` latches.
    #[test]
    fn the_device_shortlist_latches_the_first_row_margin() {
        let mut sampler = Sampler::new(params(1.0, 1.0, 2), 7);
        assert_eq!(sampler.first_top2_margin(), None, "before any draw");
        sampler
            .sample_shortlist(&[(0, 3.0), (1, 1.0), (2, 0.5)], 3)
            .expect("draw");
        assert_eq!(sampler.first_top2_margin(), Some(2.0));
    }

    #[test]
    fn the_device_shortlist_latches_the_margin_even_with_top_k_one() {
        // top_k=1 truncates the draw to one candidate, but the row's top-two gap still
        // exists: the latch reads the pre-truncation shortlist, like the host `sample` path.
        let mut sampler = Sampler::new(params(1.0, 1.0, 1), 7);
        assert_eq!(sampler.first_top2_margin(), None, "before any draw");
        sampler
            .sample_shortlist(&[(0, 3.0), (1, 1.0), (2, 0.5)], 3)
            .expect("draw");
        assert_eq!(sampler.first_top2_margin(), Some(2.0));
    }

    fn draws(sampler: &mut Sampler, logits: &[f32], count: usize) -> Vec<u32> {
        draws_with_keep(sampler, logits, count)
            .into_iter()
            .map(|(token, _)| token)
            .collect()
    }

    fn draws_with_keep(sampler: &mut Sampler, logits: &[f32], count: usize) -> Vec<(u32, usize)> {
        (0..count)
            .map(|_| sampler.sample_with_keep(logits).expect("sample"))
            .collect()
    }

    fn assert_compact_tokens(row: &[f32], settings: SamplingParams, seed: u64) {
        let mut ranked = ranked_row(row);
        ranked.truncate(20);
        let mut full = Sampler::new(settings, seed);
        let mut compact = Sampler::new(settings, seed);
        for _ in 0..64 {
            assert_eq!(
                compact
                    .sample_shortlist(&ranked, row.len())
                    .expect("compact draw"),
                full.sample(row).expect("full-row draw"),
                "seed {seed}, settings {settings:?}"
            );
        }
    }

    #[test]
    fn compact_shortlist_matches_full_row_tokens_across_settings_and_seeds() {
        let rows = [
            random_row(&mut SplitMix64::new(31), 1_031),
            vec![0.0; 37],
            vec![-0.0, 0.0, -0.0],
            one_spike_first(41),
            spread_magnitude_row(257),
        ];
        for row in rows {
            for (temperature, top_p) in [
                (0.05, 0.95),
                (0.7, 0.95),
                (1.0, 0.95),
                (2.0, 0.95),
                (1.0, 0.0),
                (1.0, 1.0),
            ] {
                for top_k in 1..=20 {
                    for seed in [0, 7, u64::MAX] {
                        assert_compact_tokens(&row, params(temperature, top_p, top_k), seed);
                    }
                }
            }
        }
    }

    #[test]
    fn compact_shortlist_rejects_bad_candidates_without_spending_randomness() {
        let row = random_row(&mut SplitMix64::new(41), 127);
        let mut good = ranked_row(&row);
        good.truncate(20);
        let mut wrong_id = good.clone();
        wrong_id[19].0 = row.len() as u32;
        let mut duplicate = good.clone();
        duplicate[19].0 = duplicate[0].0;
        let mut non_finite = good.clone();
        non_finite[19].1 = f32::NAN;
        let mut unsorted = good.clone();
        unsorted.swap(0, 1);
        for bad in [
            good[..19].to_vec(),
            wrong_id,
            duplicate,
            non_finite,
            unsorted,
        ] {
            let settings = params(1.0, 0.95, 20);
            let mut full = Sampler::new(settings, 73);
            let mut compact = Sampler::new(settings, 73);
            assert!(compact.sample_shortlist(&bad, row.len()).is_err());
            assert!(compact.sample_shortlist(&good, 0).is_err());
            for _ in 0..32 {
                assert_eq!(
                    compact.sample_shortlist(&good, row.len()).unwrap(),
                    full.sample(&row).unwrap(),
                );
            }
        }
    }

    #[test]
    fn compact_shortlist_refuses_unsupported_settings_without_spending_randomness() {
        let row = random_row(&mut SplitMix64::new(51), 127);
        let mut ranked = ranked_row(&row);
        ranked.truncate(20);
        for settings in [
            SamplingParams::greedy(),
            params(1.0, 0.95, 0),
            params(1.0, 0.95, 21),
            params(1.0, 0.95, u32::MAX),
        ] {
            let mut full = Sampler::new(settings, 83);
            let mut compact = Sampler::new(settings, 83);
            assert!(compact.sample_shortlist(&ranked, row.len()).is_err());
            for _ in 0..32 {
                assert_eq!(compact.sample(&row).unwrap(), full.sample(&row).unwrap());
            }
        }
    }

    fn message(result: Result<SamplingParams, EngError>) -> String {
        match result {
            Err(EngError::BadRequest(text)) => text,
            other => panic!("expected BadRequest, got {other:?}"),
        }
    }

    // The implementation before the partial-selection change, copied verbatim from `sample` with
    // `self` renamed to `sampler`. Every equivalence test compares against this reference. It
    // returns the token and the number of kept candidates, so a diverging kept count is visible
    // even when the token happens to match.
    fn reference_sample(sampler: &mut Sampler, logits: &[f32]) -> Result<(u32, usize), EngError> {
        check_logits(logits)?;
        if sampler.params.is_greedy() {
            return Ok((argmax(logits), 1));
        }
        let mut ranked: Vec<(u32, f64)> = logits
            .iter()
            .enumerate()
            .map(|(index, &logit)| (index as u32, f64::from(logit)))
            .collect();
        ranked.sort_by(|a, b| compare_f64_desc_with_index(a.0 as usize, a.1, b.0 as usize, b.1));
        if sampler.params.top_k > 0 {
            ranked.truncate(usize::try_from(sampler.params.top_k).unwrap_or(usize::MAX));
        }
        let top = ranked.first().map_or(0.0, |entry| entry.1);
        let weights: Vec<f64> = ranked
            .iter()
            .map(|entry| ((entry.1 - top) / sampler.params.temperature).exp())
            .collect();
        let total: f64 = weights.iter().sum();
        let mut keep = 0_usize;
        let mut mass = 0.0_f64;
        for weight in &weights {
            mass += weight;
            keep += 1;
            if mass >= sampler.params.top_p * total {
                break;
            }
        }
        let target = sampler.rng.next_unit() * mass;
        let mut cumulative = 0.0_f64;
        for (entry, weight) in ranked.iter().zip(&weights).take(keep) {
            cumulative += weight;
            if cumulative > target {
                return Ok((entry.0, keep));
            }
        }
        // Rounding can leave `target` at the total. The last kept token is the answer then.
        ranked
            .get(keep.saturating_sub(1))
            .map(|entry| (entry.0, keep))
            .ok_or_else(|| invalid_logits("no candidate token"))
    }

    fn reference_draws(sampler: &mut Sampler, logits: &[f32], count: usize) -> Vec<u32> {
        reference_draws_with_keep(sampler, logits, count)
            .into_iter()
            .map(|(token, _)| token)
            .collect()
    }

    fn reference_draws_with_keep(
        sampler: &mut Sampler,
        logits: &[f32],
        count: usize,
    ) -> Vec<(u32, usize)> {
        (0..count)
            .map(|_| reference_sample(sampler, logits).expect("reference sample"))
            .collect()
    }

    fn random_row(rng: &mut SplitMix64, size: usize) -> Vec<f32> {
        (0..size)
            .map(|_| ((rng.next_unit() * 16.0) - 8.0) as f32)
            .collect()
    }

    // The (temperature, top_p, top_k) grid: very small and large temperatures, top_p 1.0 and 0.0,
    // and top_k 0 (off), 1, 3, and far above any vocabulary in use.
    fn grid() -> Vec<(f64, f64, u32)> {
        let mut combos = Vec::new();
        for temperature in [0.05, 0.7, 2.0] {
            for top_p in [0.0, 0.5, 0.95, 1.0] {
                for top_k in [0, 1, 3, 1_000_000] {
                    combos.push((temperature, top_p, top_k));
                }
            }
        }
        combos
    }

    // Draws `count` tokens twice from one seed: partial selection against the reference. The token
    // ids must be identical draw for draw, which also proves the random draws are consumed alike.
    fn assert_same_token_ids(
        logits: &[f32],
        temperature: f64,
        top_p: f64,
        top_k: u32,
        seed: u64,
        count: usize,
    ) {
        let settings = params(temperature, top_p, top_k);
        let mut partial = Sampler::new(settings, seed);
        let mut reference = Sampler::new(settings, seed);
        let got = draws(&mut partial, logits, count);
        let want = reference_draws(&mut reference, logits, count);
        assert_eq!(
            got,
            want,
            "vocab {}, temperature {temperature}, top_p {top_p}, top_k {top_k}, seed {seed}",
            logits.len()
        );
    }

    // Draws `count` (token, kept count) pairs twice from one seed: the sampler against the
    // reference. Both must be identical draw for draw: the kept count catches a wrong normaliser
    // even on rows where every draw still lands on the same token.
    fn assert_same_draws(
        label: &str,
        logits: &[f32],
        temperature: f64,
        top_p: f64,
        top_k: u32,
        seed: u64,
        count: usize,
    ) {
        let settings = params(temperature, top_p, top_k);
        let mut sampler = Sampler::new(settings, seed);
        let mut reference = Sampler::new(settings, seed);
        let got = draws_with_keep(&mut sampler, logits, count);
        let want = reference_draws_with_keep(&mut reference, logits, count);
        assert_eq!(
            got,
            want,
            "{label}, vocab {}, temperature {temperature}, top_p {top_p}, top_k {top_k}, seed {seed}",
            logits.len()
        );
    }

    // The review's concrete adversarial input: `size - 1` tail weights of about 1e-17 in row order
    // before the top logit 1.0. Each tail weight vanishes when added to 1.0 in ranked order, so
    // the ranked total is exactly 1.0; summed in row order the tail adds up first and the total
    // becomes about 1.0000000000025.
    fn tiny_tail_row(size: usize) -> Vec<f32> {
        let mut row = vec![-26.4_f32; size - 1];
        row.push(1.0);
        row
    }

    // A row whose weights span hundreds of magnitudes: the weight of index i is about 10^-(i % 321)
    // at temperature 0.7 (the top logit 1.0 is at index 0). Repeated exponents give ties as well.
    fn spread_magnitude_row(size: usize) -> Vec<f32> {
        (0..size)
            .map(|index| {
                let decades = (index % 321) as f64;
                (1.0_f64 - 0.7 * std::f64::consts::LN_10 * decades) as f32
            })
            .collect()
    }

    // The same row with its entries in a shuffled order. The order is seeded, so every run sees
    // the same row; the ranked order is untouched, but the row-order sums differ.
    fn shuffled(row: &[f32], seed: u64) -> Vec<f32> {
        let mut rng = SplitMix64::new(seed);
        let mut out = row.to_vec();
        for index in (1..out.len()).rev() {
            let swap = (rng.next_unit() * (index + 1) as f64) as usize;
            out.swap(index, swap);
        }
        out
    }

    fn tie_pairs(size: usize) -> Vec<f32> {
        (0..size)
            .map(|index| ((size - 1 - index / 2) as f32) * 0.5)
            .collect()
    }

    fn one_spike_first(size: usize) -> Vec<f32> {
        let mut row = vec![0.0; size];
        row[0] = 8.0;
        row
    }

    fn one_spike_last(size: usize) -> Vec<f32> {
        let mut row = vec![0.0; size];
        row[size - 1] = 8.0;
        row
    }

    fn two_equal_spikes(size: usize) -> Vec<f32> {
        let mut row = vec![0.0; size];
        row[0] = 8.0;
        row[size - 1] = 8.0;
        row
    }

    // Reference values: the published SplitMix64 test vectors, and the same recurrence evaluated
    // with 64-bit shell arithmetic (`<scratch>/ee264a3/server-packets/splitmix.sh`).
    #[test]
    fn splitmix64_matches_the_reference_vectors_for_two_seeds() {
        let mut zero = SplitMix64::new(0);
        let first: Vec<u64> = (0..3).map(|_| zero.next_u64()).collect();
        assert_eq!(
            first,
            [
                16_294_208_416_658_607_535,
                7_960_286_522_194_355_700,
                487_617_019_471_545_679
            ]
        );
        let mut seeded = SplitMix64::new(1_234_567);
        let second: Vec<u64> = (0..5).map(|_| seeded.next_u64()).collect();
        assert_eq!(
            second,
            [
                6_457_827_717_110_365_317,
                3_203_168_211_198_807_973,
                9_817_491_932_198_370_423,
                4_593_380_528_125_082_431,
                16_408_922_859_458_223_821
            ]
        );
    }

    #[test]
    fn next_unit_is_the_top_53_bits_over_2_pow_53() {
        let mut rng = SplitMix64::new(0);
        let units: Vec<f64> = (0..3).map(|_| rng.next_unit()).collect();
        let expected = [
            0.883_310_808_213_642_6,
            0.431_527_997_048_509_97,
            0.026_433_771_592_597_743,
        ];
        for (got, want) in units.iter().zip(expected) {
            assert!((got - want).abs() < 1e-15, "unit {got} differs from {want}");
        }
    }

    #[test]
    fn params_accept_the_contract_bounds_and_reject_values_outside_them() {
        assert!(SamplingParams::new(0.0, 0.0, 0).is_ok());
        assert!(SamplingParams::new(2.0, 1.0, u32::MAX).is_ok());
        for bad in [2.000_1, -0.1, f64::NAN] {
            let text = message(SamplingParams::new(bad, 1.0, 0));
            assert!(text.contains("temperature"), "message was {text}");
        }
        for bad in [1.000_1, -0.1, f64::NAN] {
            let text = message(SamplingParams::new(1.0, bad, 0));
            assert!(text.contains("top_p"), "message was {text}");
        }
    }

    #[test]
    fn absent_request_fields_take_the_contract_defaults() {
        assert_eq!(
            SamplingParams::from_request(None, None, None, &SamplingDefaults::CONTRACT),
            Ok(params(0.7, 1.0, 0))
        );
        assert_eq!(DEFAULT_TEMPERATURE, 0.7);
    }

    #[test]
    fn a_top_k_above_u32_max_saturates() {
        assert_eq!(
            SamplingParams::from_request(
                Some(1.0),
                Some(1.0),
                Some(u64::MAX),
                &SamplingDefaults::CONTRACT
            ),
            Ok(params(1.0, 1.0, u32::MAX))
        );
    }

    /// The `generation_config.json` of the pinned checkpoint, quoted from a copy of
    /// `<model_dir>/generation_config.json`.
    const EDGE0_GENERATION_CONFIG: &str = r#"{
    "bos_token_id": 248044,
    "do_sample": true,
    "eos_token_id": [
        248046,
        248044
    ],
    "pad_token_id": 248044,
    "temperature": 1.0,
    "top_k": 20,
    "top_p": 0.95
}"#;

    fn dir_with_generation_config(text: &str) -> tempfile::TempDir {
        let dir = tempfile::tempdir().expect("temp dir");
        std::fs::write(dir.path().join("generation_config.json"), text)
            .expect("write generation_config.json");
        dir
    }

    fn checkpoint_message(result: Result<LoadedDefaults, EngError>) -> String {
        match result {
            Err(EngError::Checkpoint(text)) => text,
            other => panic!("expected Checkpoint, got {other:?}"),
        }
    }

    #[test]
    fn omitted_request_fields_resolve_to_the_generation_config_values() {
        let dir = dir_with_generation_config(EDGE0_GENERATION_CONFIG);
        let loaded = SamplingDefaults::from_model_dir_with(dir.path(), None).expect("defaults");
        assert_eq!(
            loaded,
            LoadedDefaults {
                values: SamplingDefaults {
                    temperature: 1.0,
                    top_p: 0.95,
                    top_k: 20,
                    repetition_penalty: DEFAULT_REPETITION_PENALTY
                },
                from_file: true,
                file_extensions: false
            }
        );
        assert_eq!(
            SamplingParams::from_request(None, None, None, &loaded.values),
            Ok(params(1.0, 0.95, 20))
        );
    }

    /// A base checkpoint's `generation_config.json` as Hugging Face publishes it: sampling
    /// switched off, a repetition penalty, and `null` for the three members this reader takes.
    const HF_BASE_GENERATION_CONFIG: &str = r#"{
    "bos_token_id": 248044,
    "do_sample": false,
    "eos_token_id": 248046,
    "repetition_penalty": 1.05,
    "temperature": null,
    "top_k": null,
    "top_p": null
}"#;

    /// Pins the compatibility decision of the module contract under the default policy: with the
    /// switch off, members other than the three read fields change nothing. Reading `do_sample` or
    /// applying a file's penalty happens only under `FIFI_SAMPLING_FILE_EXTENSIONS=1`
    /// (`the_switch_on_policy_makes_do_sample_false_greedy_and_takes_the_file_penalty`), a
    /// separate decision, not a refactor. The raw word is passed here, never the process
    /// environment, so a developer's shell cannot turn this pin into a different one.
    #[test]
    fn members_other_than_the_three_fields_do_not_change_the_defaults() {
        let dir = dir_with_generation_config(HF_BASE_GENERATION_CONFIG);
        // Unset and the explicit rollback word are the same policy.
        let unset = SamplingDefaults::from_model_dir_with(dir.path(), None).expect("defaults");
        let rollback =
            SamplingDefaults::from_model_dir_with(dir.path(), Some("0")).expect("defaults");
        assert_eq!(unset, rollback);
        assert_eq!(
            unset,
            LoadedDefaults {
                values: SamplingDefaults::CONTRACT,
                from_file: true,
                file_extensions: false
            }
        );
        let resolved =
            SamplingParams::from_request(None, None, None, &unset.values).expect("params");
        assert_eq!(resolved, params(DEFAULT_TEMPERATURE, DEFAULT_TOP_P, 0));
        assert!(
            !resolved.is_greedy(),
            "do_sample false is not read: {resolved:?}"
        );
        assert!(
            !resolved.has_penalties(),
            "the file's repetition_penalty is not read: {resolved:?}"
        );
        assert_eq!(resolved.repetition_penalty(), DEFAULT_REPETITION_PENALTY);
        assert_eq!((resolved.min_p(), resolved.typical_p()), (0.0, 1.0));
    }

    /// The raw switch word under the shared scoped-switch rule: the enable words opt in, and
    /// everything else (unset, the disable words, `no`, `yes`, a typo, an empty word) is off.
    #[test]
    fn the_file_extensions_switch_parses_the_operator_word_and_defaults_off() {
        for on in ["1", " true ", "ON"] {
            assert!(file_extensions_enabled_from(Some(on)), "{on:?}");
        }
        for off in [
            None,
            Some(""),
            Some("0"),
            Some("off"),
            Some("False"),
            Some("no"),
            Some("yes"),
            Some("2"),
            Some("enable"),
        ] {
            assert!(!file_extensions_enabled_from(off), "{off:?} is off");
        }
        assert!(!file_extensions_qualified_default());
    }

    /// The rollback half of the same rule, for the day the qualified default turns on: unset
    /// keeps the default, the disable words and `no` turn the path off, and an unrecognized
    /// word (a typo, `yes`, `disable`) turns it off as well instead of keeping it armed. The
    /// default is an argument of the shared rule, so the case is covered without flipping the
    /// constant.
    #[test]
    fn the_switch_rule_rolls_an_unrecognized_word_back_once_the_default_is_on() {
        use std::ffi::OsStr;
        let rule = |raw: Option<&str>, default_on: bool| {
            crate::env_switch::eval_scoped_switch(
                super::FILE_EXTENSIONS_VAR,
                raw.map(OsStr::new),
                default_on,
            )
        };
        assert!(rule(None, true), "unset keeps the default");
        for on in ["1", " true ", "ON"] {
            assert!(rule(Some(on), true), "{on:?}");
        }
        for off in ["0", "false", "off", "no", "", "yes", "disable"] {
            assert!(!rule(Some(off), true), "{off:?} rolls back");
        }
        assert!(!file_extensions_qualified_default());
    }

    /// With the switch off, the two extension members are not even validated: a file whose
    /// `do_sample` and `repetition_penalty` have the wrong type still starts, as it does today,
    /// and the record says the policy was off.
    #[test]
    fn the_switch_off_policy_does_not_read_or_validate_the_extension_members() {
        let dir = dir_with_generation_config(
            r#"{"do_sample": "maybe", "repetition_penalty": "x", "temperature": 0.9}"#,
        );
        for switch in [None, Some("0"), Some("yes")] {
            assert_eq!(
                SamplingDefaults::from_model_dir_with(dir.path(), switch),
                Ok(LoadedDefaults {
                    values: SamplingDefaults {
                        temperature: 0.9,
                        top_p: DEFAULT_TOP_P,
                        top_k: 0,
                        repetition_penalty: DEFAULT_REPETITION_PENALTY
                    },
                    from_file: true,
                    file_extensions: false
                }),
                "switch {switch:?}"
            );
        }
    }

    /// The extensions policy over the Hugging Face base checkpoint's file: `do_sample: false`
    /// makes the engine default greedy, and the file's penalty is the default of a request that
    /// omits the field. The three `null` members keep their contract values, and the record says
    /// the policy was on.
    #[test]
    fn the_switch_on_policy_makes_do_sample_false_greedy_and_takes_the_file_penalty() {
        let dir = dir_with_generation_config(HF_BASE_GENERATION_CONFIG);
        let expected = LoadedDefaults {
            values: SamplingDefaults {
                temperature: 0.0,
                top_p: DEFAULT_TOP_P,
                top_k: 0,
                repetition_penalty: 1.05,
            },
            from_file: true,
            file_extensions: true,
        };
        for switch in [Some("1"), Some("true"), Some("on")] {
            assert_eq!(
                SamplingDefaults::from_model_dir_with(dir.path(), switch),
                Ok(expected),
                "switch {switch:?}"
            );
        }
        // The server resolver (`RequestedSampling::resolve`): the three fields over the defaults,
        // then the extensions with the file's penalty as the default of an omitted field.
        let resolve = |temperature: Option<f64>, penalty: Option<f64>| {
            SamplingParams::from_request(temperature, None, None, &expected.values)
                .expect("params")
                .with_repetition_penalty(penalty.unwrap_or(expected.values.repetition_penalty))
                .expect("in bounds")
        };
        let resolved = resolve(None, None);
        assert!(resolved.is_greedy(), "{resolved:?}");
        assert!(resolved.has_penalties(), "{resolved:?}");
        assert_eq!(resolved.repetition_penalty(), 1.05);
        // A request's field wins over each default on its own: a set temperature samples and
        // keeps the file's penalty, and a set penalty replaces the file's under a greedy default.
        let sampled = resolve(Some(0.5), None);
        assert!(!sampled.is_greedy(), "{sampled:?}");
        assert_eq!(sampled.temperature(), 0.5);
        assert_eq!(sampled.repetition_penalty(), 1.05);
        let neutral = resolve(None, Some(1.0));
        assert!(neutral.is_greedy(), "{neutral:?}");
        assert!(!neutral.has_penalties(), "{neutral:?}");
    }

    /// Under the extensions policy, `do_sample: true`, an absent `do_sample` and a `null` one
    /// change nothing, and a `null` penalty keeps the neutral value.
    #[test]
    fn under_the_switch_on_policy_true_absent_and_null_extension_members_change_nothing() {
        for text in [
            r#"{"do_sample": true, "temperature": 0.8}"#,
            r#"{"temperature": 0.8}"#,
            r#"{"do_sample": null, "repetition_penalty": null, "temperature": 0.8}"#,
        ] {
            let dir = dir_with_generation_config(text);
            assert_eq!(
                SamplingDefaults::from_model_dir_with(dir.path(), Some("1")),
                Ok(LoadedDefaults {
                    values: SamplingDefaults {
                        temperature: 0.8,
                        top_p: DEFAULT_TOP_P,
                        top_k: 0,
                        repetition_penalty: DEFAULT_REPETITION_PENALTY
                    },
                    from_file: true,
                    file_extensions: true
                }),
                "{text}"
            );
        }
    }

    /// Under the extensions policy, a penalty outside `(0.0, 4.0]` or of the wrong type, and a
    /// `do_sample` that is not a boolean, stop the engine start. The message names the member and
    /// the JSON type of a wrong-typed value, never the value; `4` is inside the bounds.
    #[test]
    fn the_switch_on_policy_refuses_a_penalty_outside_the_bounds_or_a_non_boolean_do_sample() {
        for (text, expected) in [
            (
                r#"{"repetition_penalty": 0}"#,
                "repetition_penalty must be greater than 0 and at most 4, found 0",
            ),
            (
                r#"{"repetition_penalty": -1.5}"#,
                "repetition_penalty must be greater than 0 and at most 4, found -1.5",
            ),
            (
                r#"{"repetition_penalty": 4.5}"#,
                "repetition_penalty must be greater than 0 and at most 4, found 4.5",
            ),
            (
                r#"{"repetition_penalty": "x"}"#,
                "repetition_penalty must be a number, found string",
            ),
            (
                r#"{"do_sample": "yes"}"#,
                "do_sample must be a boolean, found string",
            ),
            (
                r#"{"do_sample": 1}"#,
                "do_sample must be a boolean, found number",
            ),
        ] {
            let dir = dir_with_generation_config(text);
            let message =
                checkpoint_message(SamplingDefaults::from_model_dir_with(dir.path(), Some("1")));
            assert!(message.contains(expected), "{text}: {message}");
            assert!(
                !message.contains("\"x\"") && !message.contains("\"yes\""),
                "{text}: a wrong-typed value is echoed: {message}"
            );
        }
        let edge = dir_with_generation_config(r#"{"repetition_penalty": 4}"#);
        assert_eq!(
            SamplingDefaults::from_model_dir_with(edge.path(), Some("1"))
                .expect("defaults")
                .values
                .repetition_penalty,
            4.0
        );
    }

    #[test]
    fn from_model_dir_reports_whether_the_file_supplied_the_values() {
        // The start log line takes its "from file" label from this flag, so an absent file and
        // a file that happens to hold the contract defaults must stay distinguishable.
        let absent = tempfile::tempdir().expect("temp dir");
        assert_eq!(
            SamplingDefaults::from_model_dir_with(absent.path(), None),
            Ok(LoadedDefaults {
                values: SamplingDefaults::CONTRACT,
                from_file: false,
                file_extensions: false
            })
        );
        let dir = dir_with_generation_config(EDGE0_GENERATION_CONFIG);
        assert!(
            SamplingDefaults::from_model_dir_with(dir.path(), None)
                .expect("defaults")
                .from_file
        );
    }

    #[test]
    fn a_request_temperature_of_zero_stays_greedy_over_the_generation_config_default() {
        let dir = dir_with_generation_config(EDGE0_GENERATION_CONFIG);
        let defaults = SamplingDefaults::from_model_dir_with(dir.path(), None)
            .expect("defaults")
            .values;
        let set = SamplingParams::from_request(Some(0.0), None, None, &defaults).expect("set");
        assert_eq!(set, params(0.0, 0.95, 20));
        assert!(set.is_greedy(), "temperature 0 must stay greedy: {set:?}");
    }

    #[test]
    fn a_set_top_p_keeps_its_value_while_temperature_takes_the_generation_config_default() {
        let dir = dir_with_generation_config(EDGE0_GENERATION_CONFIG);
        let defaults = SamplingDefaults::from_model_dir_with(dir.path(), None)
            .expect("defaults")
            .values;
        assert_eq!(
            SamplingParams::from_request(None, Some(0.5), None, &defaults),
            Ok(params(1.0, 0.5, 20))
        );
    }

    #[test]
    fn an_explicit_top_k_zero_overrides_the_file_default() {
        let dir = dir_with_generation_config(EDGE0_GENERATION_CONFIG);
        let defaults = SamplingDefaults::from_model_dir_with(dir.path(), None)
            .expect("defaults")
            .values;
        // The file sets top_k 20; the request turns the filter off, and the request must win.
        assert_eq!(
            SamplingParams::from_request(None, None, Some(0), &defaults),
            Ok(params(1.0, 0.95, 0))
        );
    }

    #[test]
    fn an_explicit_top_p_one_overrides_the_file_default() {
        let dir = dir_with_generation_config(EDGE0_GENERATION_CONFIG);
        let defaults = SamplingDefaults::from_model_dir_with(dir.path(), None)
            .expect("defaults")
            .values;
        // The file sets top_p 0.95; the request keeps every token, and the request must win.
        assert_eq!(
            SamplingParams::from_request(None, Some(1.0), None, &defaults),
            Ok(params(1.0, 1.0, 20))
        );
    }

    #[test]
    fn a_model_dir_without_generation_config_keeps_the_contract_defaults() {
        let dir = tempfile::tempdir().expect("temp dir");
        assert_eq!(
            SamplingDefaults::from_model_dir_with(dir.path(), None),
            Ok(LoadedDefaults {
                values: SamplingDefaults::CONTRACT,
                from_file: false,
                file_extensions: false
            })
        );
        let partial = dir_with_generation_config("{\"top_k\": 7}");
        assert_eq!(
            SamplingDefaults::from_model_dir_with(partial.path(), None),
            Ok(LoadedDefaults {
                values: SamplingDefaults {
                    temperature: 0.7,
                    top_p: 1.0,
                    top_k: 7,
                    repetition_penalty: DEFAULT_REPETITION_PENALTY
                },
                from_file: true,
                file_extensions: false
            })
        );
    }

    #[test]
    fn a_malformed_generation_config_is_an_error() {
        let broken = dir_with_generation_config("{");
        let text = checkpoint_message(SamplingDefaults::from_model_dir_with(broken.path(), None));
        assert!(text.contains("generation_config.json"), "{text}");
        assert!(text.contains("parse failed"), "{text}");
        let array = dir_with_generation_config("[1]");
        let text = checkpoint_message(SamplingDefaults::from_model_dir_with(array.path(), None));
        assert!(text.contains("must hold a JSON object"), "{text}");
        let typed = dir_with_generation_config("{\"temperature\": \"hot\"}");
        let text = checkpoint_message(SamplingDefaults::from_model_dir_with(typed.path(), None));
        assert!(text.contains("temperature must be a number"), "{text}");
    }

    #[test]
    fn an_out_of_range_generation_config_value_is_an_error() {
        let hot = dir_with_generation_config("{\"temperature\": 2.5}");
        let text = checkpoint_message(SamplingDefaults::from_model_dir_with(hot.path(), None));
        assert!(
            text.contains("temperature must be between 0 and 2"),
            "{text}"
        );
        let open = dir_with_generation_config("{\"top_p\": 1.5}");
        let text = checkpoint_message(SamplingDefaults::from_model_dir_with(open.path(), None));
        assert!(text.contains("top_p must be between 0 and 1"), "{text}");
        let negative = dir_with_generation_config("{\"top_k\": -3}");
        let text = checkpoint_message(SamplingDefaults::from_model_dir_with(negative.path(), None));
        assert!(
            text.contains("top_k must be a non-negative integer"),
            "{text}"
        );
        let huge = dir_with_generation_config("{\"top_k\": 4294967296}");
        let text = checkpoint_message(SamplingDefaults::from_model_dir_with(huge.path(), None));
        assert!(text.contains("top_k must be at most 4294967295"), "{text}");
    }

    #[test]
    fn a_wrong_typed_generation_config_value_names_the_json_type_only() {
        for (text, expected, leaked) in [
            (
                r#"{"temperature": "hot"}"#,
                "temperature must be a number, found string",
                "hot",
            ),
            (
                r#"{"temperature": [1]}"#,
                "temperature must be a number, found array",
                "[1]",
            ),
            (
                r#"{"top_p": {"a": 1}}"#,
                "top_p must be a number, found object",
                "\"a\"",
            ),
            (
                r#"{"top_p": true}"#,
                "top_p must be a number, found boolean",
                "true",
            ),
            (
                r#"{"top_k": "20"}"#,
                "top_k must be a non-negative integer, found string",
                "20",
            ),
            (
                r#"{"top_k": 1.5}"#,
                "top_k must be a non-negative integer, found number",
                "1.5",
            ),
        ] {
            let typed = dir_with_generation_config(text);
            let message =
                checkpoint_message(SamplingDefaults::from_model_dir_with(typed.path(), None));
            assert!(message.contains(expected), "{text}: {message}");
            assert!(
                !message.contains(leaked),
                "{text} leaked {leaked}: {message}"
            );
        }
    }

    #[test]
    fn a_json_null_in_generation_config_means_an_absent_key() {
        // Hugging Face configs carry an explicit null for an unset field, so null must not be a
        // type error: every one of the three keys falls back to its contract default.
        let dir =
            dir_with_generation_config("{\"temperature\": null, \"top_p\": null, \"top_k\": null}");
        assert_eq!(
            SamplingDefaults::from_model_dir_with(dir.path(), None),
            Ok(LoadedDefaults {
                values: SamplingDefaults::CONTRACT,
                from_file: true,
                file_extensions: false
            })
        );
    }

    #[test]
    fn a_directory_named_generation_config_is_an_error_that_names_the_path() {
        let dir = tempfile::tempdir().expect("temp dir");
        let path = dir.path().join("generation_config.json");
        std::fs::create_dir(&path).expect("mkdir");
        let text = checkpoint_message(SamplingDefaults::from_model_dir_with(dir.path(), None));
        assert!(text.contains("must be a regular file"), "{text}");
        assert!(text.contains(path.to_str().expect("utf-8 path")), "{text}");
    }

    #[test]
    fn an_oversized_generation_config_is_an_error_that_names_the_path() {
        let dir = tempfile::tempdir().expect("temp dir");
        let path = dir.path().join("generation_config.json");
        std::fs::write(&path, vec![b'{'; (1 << 20) + 1]).expect("write generation_config.json");
        let text = checkpoint_message(SamplingDefaults::from_model_dir_with(dir.path(), None));
        assert!(text.contains("larger than 1 MiB"), "{text}");
        assert!(text.contains(path.to_str().expect("utf-8 path")), "{text}");
    }

    #[test]
    fn a_generation_config_of_exactly_one_mebibyte_still_loads() {
        // A valid object padded with spaces to exactly the 1 MiB cap: the cap rejects only a
        // file larger than the cap, so this one loads and its temperature wins.
        let dir = tempfile::tempdir().expect("temp dir");
        let prefix = r#"{"temperature":0.5,"pad":""#;
        let suffix = "\"}";
        let text = format!(
            "{prefix}{}{suffix}",
            " ".repeat((1 << 20) - prefix.len() - suffix.len())
        );
        assert_eq!(
            text.len(),
            1 << 20,
            "the padded file must hit the cap exactly"
        );
        std::fs::write(dir.path().join("generation_config.json"), text)
            .expect("write generation_config.json");
        assert_eq!(
            SamplingDefaults::from_model_dir_with(dir.path(), None),
            Ok(LoadedDefaults {
                values: SamplingDefaults {
                    temperature: 0.5,
                    top_p: 1.0,
                    top_k: 0,
                    repetition_penalty: DEFAULT_REPETITION_PENALTY
                },
                from_file: true,
                file_extensions: false
            })
        );
    }

    #[test]
    fn temperature_zero_picks_the_lowest_index_maximum_and_draws_nothing() {
        let mut sampler = Sampler::new(params(0.0, 0.1, 1), 7);
        let picked = draws(&mut sampler, &[1.0, 3.0, 3.0, 2.0], 3);
        assert_eq!(picked, [1, 1, 1]);
        assert_eq!(sampler.rng, SplitMix64::new(7), "greedy sampling drew");
    }

    #[test]
    fn a_greedy_sampler_picks_the_largest_logit() {
        let mut sampler = Sampler::greedy();
        assert_eq!(draws(&mut sampler, &[-5.0, -1.0, -3.0], 1), [1]);
        assert_eq!(draws(&mut sampler, &[0.5], 1), [0]);
    }

    #[test]
    fn block_greedy_matches_scalar_at_lane_and_block_boundaries() {
        for len in [1, 7, 8, 9, 255, 256, 257, 511, 512, 513, 248_320] {
            let mut row: Vec<_> = (0..len).map(|i| -((i % 17 + 1) as f32)).collect();
            for first in [0, 7, 8, 254, 255, 256, len - 1] {
                if first >= len {
                    continue;
                }
                let last = len - 1;
                let (old_first, old_last) = (row[first], row[last]);
                row[first] = -0.0;
                row[last] = 0.0;
                assert_eq!(super::checked_block_argmax(&row).unwrap(), first as u32);
                assert_eq!(Sampler::greedy().sample(&row).unwrap(), first as u32);
                row[first] = old_first;
                row[last] = old_last;
            }
            assert_eq!(super::checked_block_argmax(&row).unwrap(), argmax(&row));
        }
    }

    #[test]
    fn greedy_token_pins_the_gated_route_and_tie_orders() {
        // Both routes agree on the maximum of a long row: with blocks on, the row takes
        // the block scan the env gate cannot be made to select from a test.
        let mut row = vec![-1.5; 600];
        row[431] = 3.0;
        assert_eq!(super::greedy_token(&row, true).unwrap(), 431);
        assert_eq!(super::greedy_token(&row, false).unwrap(), 431);
        // An all-equal row selects the first index on both routes.
        let even = vec![2.5; 513];
        assert_eq!(super::greedy_token(&even, true).unwrap(), 0);
        assert_eq!(super::greedy_token(&even, false).unwrap(), 0);
        // 0.0 before -0.0 keeps the first index: the two compare equal.
        let mut signed = vec![0.0; 300];
        signed[299] = -0.0;
        assert_eq!(super::greedy_token(&signed, true).unwrap(), 0);
        assert_eq!(super::greedy_token(&signed, false).unwrap(), 0);
        // Positive ties across blocks and at the block boundary keep the lowest index.
        let mut ties = vec![-2.0; 520];
        for index in [10, 255, 300] {
            ties[index] = 7.0;
        }
        assert_eq!(super::greedy_token(&ties, true).unwrap(), 10);
        assert_eq!(super::greedy_token(&ties, false).unwrap(), 10);
        // Both routes reject the same non-finite row with the same error.
        let mut bad = vec![0.0; 257];
        bad[256] = f32::NAN;
        assert_eq!(
            super::greedy_token(&bad, true).unwrap_err(),
            super::greedy_token(&bad, false).unwrap_err()
        );
    }

    #[test]
    fn block_greedy_rejects_invalid_rows_even_after_the_winner() {
        for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut row = [0.0; 513];
            row[0] = f32::MAX;
            row[512] = value;
            assert_eq!(
                super::checked_block_argmax(&row).unwrap_err(),
                check_logits(&row).unwrap_err()
            );
            assert_eq!(
                Sampler::greedy().sample(&row).unwrap_err(),
                check_logits(&row).unwrap_err()
            );
        }
        assert_eq!(
            super::checked_block_argmax(&[]).unwrap_err(),
            check_logits(&[]).unwrap_err()
        );
    }

    #[test]
    fn greedy_blocks_default_on_and_fail_safe_rollback() {
        const CHILD_ENV: &str = "FIFI_GREEDY_BLOCKS_CHILD_OUT";
        const CASE: &str =
            "family::sampler::tests::greedy_blocks_default_on_and_fail_safe_rollback";

        if let Some(out_path) = std::env::var_os(CHILD_ENV) {
            let enabled = super::host_greedy_blocks_enabled();
            let mut row = vec![-2.0_f32; 520];
            row[10] = 7.0;
            row[255] = 7.0;
            row[300] = 7.0;
            let picked = Sampler::greedy().sample(&row).unwrap();
            let mut bad = vec![0.0_f32; 257];
            bad[256] = f32::NAN;
            let rejected = Sampler::greedy().sample(&bad).is_err();
            std::fs::write(out_path, format!("{enabled}:{picked}:{rejected}")).unwrap();
            return;
        }

        let run_child = |setting: Option<&str>| -> (String, String) {
            let out_path = std::env::temp_dir().join(format!(
                "fifi-greedy-blocks-{}-{}.txt",
                std::process::id(),
                setting.unwrap_or("unset")
            ));
            let _ = std::fs::remove_file(&out_path);
            let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
            cmd.args(["--exact", CASE, "--test-threads", "1", "--nocapture"])
                .env(CHILD_ENV, &out_path)
                .env_remove("FIFI_CPU_GREEDY_BLOCKS");
            if let Some(v) = setting {
                cmd.env("FIFI_CPU_GREEDY_BLOCKS", v);
            }
            let output = cmd.output().unwrap();
            let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
            assert!(
                output.status.success(),
                "greedy-blocks child {setting:?} failed: {}\nstderr:\n{stderr}",
                String::from_utf8_lossy(&output.stdout)
            );
            let body = std::fs::read_to_string(&out_path).unwrap_or_default();
            let _ = std::fs::remove_file(&out_path);
            (body.trim().to_owned(), stderr)
        };

        for setting in [None, Some("1"), Some("true"), Some("on")] {
            let (body, stderr) = run_child(setting);
            assert_eq!(body, "true:10:true", "setting {setting:?}");
            assert!(
                stderr.is_empty(),
                "unexpected stderr for {setting:?}: {stderr:?}"
            );
        }
        for setting in [Some("0"), Some("off"), Some("false"), Some("no")] {
            let (body, stderr) = run_child(setting);
            assert_eq!(body, "false:10:true", "rollback setting {setting:?}");
            assert!(
                stderr.is_empty(),
                "unexpected stderr for {setting:?}: {stderr:?}"
            );
        }
        let (body, stderr) = run_child(Some("bogus"));
        assert_eq!(
            body, "false:10:true",
            "fail-safe rollback for invalid value"
        );
        assert!(
            stderr.contains("FIFI_CPU_GREEDY_BLOCKS"),
            "expected rollback warning on invalid value, got: {stderr:?}"
        );
    }

    // Seed 0 gives the units 0.8833, 0.4315, and 0.0264. Four equal logits split [0, 1) into four
    // quarters, so the units fall in quarters 3, 1, and 0.
    #[test]
    fn equal_logits_follow_the_seed_0_draws() {
        let mut sampler = Sampler::new(params(1.0, 1.0, 0), 0);
        assert_eq!(draws(&mut sampler, &[0.0; 4], 3), [3, 1, 0]);
    }

    #[test]
    fn a_top_k_above_the_vocabulary_size_keeps_every_token() {
        let mut sampler = Sampler::new(params(1.0, 1.0, 100), 0);
        assert_eq!(draws(&mut sampler, &[0.0; 4], 3), [3, 1, 0]);
    }

    // The logits are 2 ln 3 and 0. The weights are 1 and 1/9 at temperature 1. The first unit
    // 0.8833 times the total 1.111 is 0.981, which is below the first weight: token 0.
    #[test]
    fn temperature_one_favors_the_large_logit() {
        let mut sampler = Sampler::new(params(1.0, 1.0, 0), 0);
        assert_eq!(draws(&mut sampler, &[2.197_224_6, 0.0], 1), [0]);
    }

    // At temperature 2 the weights are 1 and 1/3. The first unit times the total 1.333 is 1.178,
    // which is above the first weight: token 1.
    #[test]
    fn temperature_two_flattens_the_distribution() {
        let mut sampler = Sampler::new(params(2.0, 1.0, 0), 0);
        assert_eq!(draws(&mut sampler, &[2.197_224_6, 0.0], 1), [1]);
    }

    #[test]
    fn top_k_one_always_picks_the_largest_logit() {
        let mut sampler = Sampler::new(params(1.0, 1.0, 1), 0);
        assert_eq!(draws(&mut sampler, &[0.0, 0.1, 0.2, 0.3], 20), [3; 20]);
    }

    #[test]
    fn top_k_two_draws_only_the_two_largest_logits() {
        let mut sampler = Sampler::new(params(1.0, 1.0, 2), 0);
        let picked = draws(&mut sampler, &[0.0, 0.1, 0.2, 0.3], 60);
        assert!(
            picked.iter().all(|&id| id == 2 || id == 3),
            "got {picked:?}"
        );
        assert!(picked.contains(&2) && picked.contains(&3), "got {picked:?}");
    }

    // Probabilities 0.4, 0.3, 0.2, and 0.1 as logits. The weights relative to the top are 1,
    // 0.75, 0.5, and 0.25 (total 2.5). A top_p of 0.6 needs mass 1.5, so tokens 0 and 1 stay
    // (mass 1.75). The units 0.8833, 0.4315, and 0.0264 times 1.75 are 1.546, 0.755, and 0.046:
    // tokens 1, 0, and 0. Without top_p the same units times 2.5 give tokens 2, 1, and 0.
    #[test]
    fn top_p_keeps_the_smallest_set_that_reaches_the_mass() {
        let logits = [0.4_f32.ln(), 0.3_f32.ln(), 0.2_f32.ln(), 0.1_f32.ln()];
        let mut sampler = Sampler::new(params(1.0, 0.6, 0), 0);
        assert_eq!(draws(&mut sampler, &logits, 3), [1, 0, 0]);
    }

    // A top_p of 0.85 needs mass 2.125, so tokens 0, 1, and 2 stay (mass 2.25). The units times
    // 2.25 are 1.987, 0.971, and 0.059: tokens 2, 0, and 0. Without top_p the second token is 1.
    #[test]
    fn a_larger_top_p_keeps_a_larger_set() {
        let logits = [0.4_f32.ln(), 0.3_f32.ln(), 0.2_f32.ln(), 0.1_f32.ln()];
        let mut sampler = Sampler::new(params(1.0, 0.85, 0), 0);
        assert_eq!(draws(&mut sampler, &logits, 3), [2, 0, 0]);
    }

    #[test]
    fn a_top_p_of_zero_keeps_only_the_largest_token() {
        let mut sampler = Sampler::new(params(1.0, 0.0, 0), 0);
        assert_eq!(draws(&mut sampler, &[0.1, 0.5, 0.2], 20), [1; 20]);
    }

    // The grid over rows on both ranked paths (a one-entry row, small rows, a flat 1,025-entry row
    // that falls back, a peaked 2,000-entry row that the prefix answers, and tie pairs): a second
    // sampler of the same seed draws with `sample_with_keep`, `reference_sample` draws the same
    // unit from a third sampler, and a separate `SplitMix64` hands the unit to `pick_with_unit`.
    // All three give the same (token, keep) for four consecutive draws.
    //
    // Mutation check: in `pick_with_unit`, replace `|| unit` by `|| 0.5`. The unit then differs
    // from the generator's draws, so the rows of 64 and more entries give other tokens and the
    // test fails.
    #[test]
    fn pick_with_unit_equals_sample_with_keep_and_the_reference_over_the_grid() {
        let mut row_rng = SplitMix64::new(0xD5_0001);
        let rows = [
            random_row(&mut row_rng, 1),
            random_row(&mut row_rng, 5),
            random_row(&mut row_rng, 64),
            random_row(&mut row_rng, 1_025),
            one_spike_first(2_000),
            tie_pairs(64),
        ];
        for (row_index, logits) in rows.iter().enumerate() {
            for (step, &(temperature, top_p, top_k)) in grid().iter().enumerate() {
                let settings = params(temperature, top_p, top_k);
                let seed = ((row_index as u64) << 8) | step as u64;
                let mut sampled = Sampler::new(settings, seed);
                let mut reference = Sampler::new(settings, seed);
                let picker = Sampler::new(settings, seed);
                let mut units = SplitMix64::new(seed);
                for draw in 0..4 {
                    let want = sampled.sample_with_keep(logits).expect("sample_with_keep");
                    let reference_want =
                        reference_sample(&mut reference, logits).expect("reference");
                    let got = picker
                        .pick_with_unit(logits, units.next_unit())
                        .expect("pick_with_unit");
                    let label = format!(
                        "row {row_index} ({}), temperature {temperature}, top_p {top_p}, \
                         top_k {top_k}, seed {seed}, draw {draw}",
                        logits.len()
                    );
                    assert_eq!(got, want, "against sample_with_keep: {label}");
                    assert_eq!(got, reference_want, "against the reference: {label}");
                }
            }
        }
        // The grid must keep covering both ranked paths, or the equality above proves less.
        let (prefix_answers, fallback_answers) = sample_path::take();
        assert!(
            prefix_answers > 0,
            "no draw of the grid took the prefix path"
        );
        assert!(
            fallback_answers > 0,
            "no draw of the grid took the fallback path"
        );
    }

    // Four equal logits at temperature 1 weigh 1, 1, 1, 1 in the ranked order 0, 1, 2, 3 (a tie
    // goes to the lower index). With top_p 1 all four stay (mass 4) and the unit u picks the token
    // whose cumulative weight first exceeds 4u: 0.1, 0.3, 0.6, and 0.9 give 0.4, 1.2, 2.4, and
    // 3.6, so the tokens 0, 1, 2, and 3 with keep 4. With top_p 0.5 the threshold is 2, so two
    // tokens stay (mass 2) and the units 0.4 and 0.9 give 0.8 and 1.8: tokens 0 and 1, keep 2.
    //
    // Mutation check: in `draw_kept`, replace `draw() * mass` by `draw() * total`. At top_p 0.5
    // the unit 0.4 then gives 1.6 instead of 0.8 and returns token 1 instead of 0, so the test
    // fails.
    #[test]
    fn a_given_unit_picks_the_token_whose_cumulative_weight_passes_its_target() {
        let sampler = Sampler::new(params(1.0, 1.0, 0), 0);
        for (unit, token) in [(0.1, 0), (0.3, 1), (0.6, 2), (0.9, 3)] {
            assert_eq!(
                sampler.pick_with_unit(&[0.0; 4], unit),
                Ok((token, 4)),
                "unit {unit}"
            );
        }
        let half = Sampler::new(params(1.0, 0.5, 0), 0);
        assert_eq!(half.pick_with_unit(&[0.0; 4], 0.4), Ok((0, 2)));
        assert_eq!(half.pick_with_unit(&[0.0; 4], 0.9), Ok((1, 2)));
    }

    // The constructor values come back through the accessors. The three settings differ from
    // each other, so a swapped accessor shows. A greedy sampler has seed 0.
    //
    // Mutation check: in `SamplingParams::top_p`, return `f64::from(self.top_k)`. The test then
    // reads 20.0 where it expects 0.95 and fails.
    #[test]
    fn the_seed_and_the_settings_come_back_through_their_accessors() {
        let settings = params(0.7, 0.95, 20);
        assert_eq!(settings.temperature(), 0.7);
        assert_eq!(settings.top_p(), 0.95);
        assert_eq!(settings.top_k(), 20);
        let sampler = Sampler::new(settings, 1_234_567);
        assert_eq!(sampler.seed(), 1_234_567);
        assert_eq!(sampler.params(), settings);
        assert_eq!(Sampler::greedy().seed(), 0);
    }

    #[test]
    fn banned_tokens_are_masked_for_one_draw_and_block_device_shortcuts() {
        let mut sampler = Sampler::new(params(0.0, 1.0, 0), 0);
        let row = [0.0_f32, 10.0, 0.0];
        sampler.set_banned_tokens(&[1]);
        assert!(sampler.blocks_device_draw());
        assert_eq!(sampler.sample(&row).unwrap(), 0);
        sampler.set_banned_tokens(&[]);
        assert!(!sampler.blocks_device_draw());
        assert_eq!(sampler.sample(&row).unwrap(), 1);
    }

    #[test]
    fn neutral_extensions_keep_the_v1_digest_and_active_ones_version_it() {
        let base = params(0.7, 0.95, 20);
        let plain = Sampler::new(base, 99);
        let neutral = Sampler::new(base.with_extensions(0.0, 1.0, 1.0).unwrap(), 99);
        assert_eq!(plain.state_digest(), neutral.state_digest());
        for active in [
            base.with_min_p(0.1).unwrap(),
            base.with_typical_p(0.5).unwrap(),
            base.with_repetition_penalty(1.1).unwrap(),
        ] {
            assert_ne!(
                plain.state_digest(),
                Sampler::new(active, 99).state_digest()
            );
        }
    }

    // Four equal logits and top_p 1: the unit 0.0 gives target 0 and the unit -0.0 gives target
    // -0.0; both are below the first cumulative weight 1, so token 0. The unit 0.999999 gives
    // 3.999996, below the last cumulative weight 4: token 3. The units 1.0, 1.5, -0.5, and NaN
    // fail with `BadRequest` that prints the value. A valid call gives the unit 0.6 the target 2.4:
    // token 2.
    //
    // Mutation check: in `pick_with_unit`, replace the range `0.0..1.0` by `0.0..=1.0`. The
    // unit 1.0 is then accepted and the test fails on it.
    #[test]
    fn pick_with_unit_accepts_units_below_one_and_refuses_the_others() {
        let sampler = Sampler::new(params(1.0, 1.0, 0), 0);
        let row = [0.0_f32; 4];
        for (unit, token) in [(0.0, 0), (-0.0, 0), (0.999_999, 3)] {
            assert_eq!(
                sampler.pick_with_unit(&row, unit),
                Ok((token, 4)),
                "unit {unit}"
            );
        }
        assert_eq!(sampler.pick_with_unit(&row, 0.6), Ok((2, 4)));
        for bad in [1.0, 1.5, -0.5, f64::NAN] {
            match sampler.pick_with_unit(&row, bad) {
                Err(EngError::BadRequest(text)) => {
                    assert!(text.contains(&format!("{bad}")), "message was {text}");
                }
                other => panic!("expected BadRequest for {bad}, got {other:?}"),
            }
        }
    }

    // A greedy sampler picks the largest logit, the lowest index on a tie, and keeps one entry,
    // whatever valid unit it receives. Here the logits 1, 3, 3, 2 give token 1.
    //
    // Mutation check: in `pick_row`, replace `argmax(logits)` by `0`. The token is then 0 and the
    // test fails.
    #[test]
    fn a_greedy_sampler_ignores_the_unit() {
        let sampler = Sampler::greedy();
        for unit in [0.0, 0.25, 0.5, 0.999_999] {
            assert_eq!(
                sampler.pick_with_unit(&[1.0, 3.0, 3.0, 2.0], unit),
                Ok((1, 1)),
                "unit {unit}"
            );
        }
    }

    // `pick_with_unit` reads no draw from the generator. Two samplers start from seed 5. One
    // takes five calls of `pick_with_unit` (the same unit twice, then four others): the repeated
    // call returns the same answer, its generator equals the untouched one, and its next
    // `sample_with_keep` equals the untouched one's.
    //
    // Mutation check: give `pick_with_unit` a `&mut self` receiver and add
    // `let _ = self.rng.next_unit();` before its `pick_row` call (the bindings of the tests then
    // need `mut`). The generator then moves five draws and the test fails on the generator
    // equality.
    #[test]
    fn pick_with_unit_does_not_consume_a_generator_draw() {
        let settings = params(1.0, 1.0, 0);
        let row = [0.0_f32; 16];
        let mut touched = Sampler::new(settings, 5);
        let mut untouched = Sampler::new(settings, 5);
        let first = touched.pick_with_unit(&row, 0.3);
        assert_eq!(
            touched.pick_with_unit(&row, 0.3),
            first,
            "same unit, same answer"
        );
        for unit in [0.0, 0.1, 0.5, 0.9] {
            touched.pick_with_unit(&row, unit).expect("pick_with_unit");
        }
        assert_eq!(
            touched.rng, untouched.rng,
            "pick_with_unit moved the generator"
        );
        assert_eq!(
            touched.sample_with_keep(&row),
            untouched.sample_with_keep(&row)
        );
    }

    #[test]
    fn the_same_seed_repeats_and_another_seed_differs() {
        let logits = [0.0; 8];
        let sample = |seed: u64| draws(&mut Sampler::new(params(1.0, 1.0, 0), seed), &logits, 16);
        assert_eq!(sample(0), sample(0));
        assert_ne!(sample(0), sample(1));
    }

    #[test]
    fn invalid_logits_fail_with_a_backend_error() {
        for top_k in [0_u32, 2] {
            let mut sampler = Sampler::new(params(1.0, 1.0, top_k), 0);
            for logits in [
                &[][..],
                &[0.0, f32::NAN][..],
                &[2.0, f32::NAN, 1.0][..],
                &[f32::NAN, f32::NAN][..],
                &[f32::INFINITY, 0.0][..],
                &[2.0, f32::NEG_INFINITY, 1.0][..],
                &[f32::NEG_INFINITY, f32::NEG_INFINITY][..],
            ] {
                match sampler.sample(logits) {
                    Err(EngError::Backend { operation, .. }) => assert_eq!(operation, "sample"),
                    other => {
                        panic!("expected Backend (top_k={top_k}) for {logits:?}, got {other:?}")
                    }
                }
                match sampler.sample_observed(logits) {
                    Err(EngError::Backend { operation, .. }) => assert_eq!(operation, "sample"),
                    other => panic!(
                        "expected Backend from sample_observed (top_k={top_k}) for {logits:?}, got {other:?}"
                    ),
                }
                match sampler.pick_with_unit(logits, 0.25) {
                    Err(EngError::Backend { operation, .. }) => assert_eq!(operation, "sample"),
                    other => panic!(
                        "expected Backend from pick_with_unit (top_k={top_k}) for {logits:?}, got {other:?}"
                    ),
                }
            }
        }
        let mut greedy = Sampler::greedy();
        for bad in [
            &[][..],
            &[f32::NAN][..],
            &[2.0, f32::NAN, 1.0][..],
            &[f32::INFINITY, 1.0][..],
            &[f32::NEG_INFINITY, 1.0][..],
            &[f32::NEG_INFINITY, f32::NEG_INFINITY][..],
        ] {
            assert!(
                matches!(
                    greedy.sample(bad),
                    Err(EngError::Backend {
                        operation: "sample",
                        ..
                    })
                ),
                "greedy must reject {bad:?}"
            );
        }
        let mut topk_sampler = Sampler::new(params(1.0, 1.0, 2), 0);
        for bad in [
            &[(1_u32, 2.0_f32), (0, f32::NAN)][..],
            &[(0_u32, f32::NAN), (1, 1.0)][..],
            &[(1_u32, 2.0_f32), (0, f32::INFINITY)][..],
            &[(1_u32, 2.0_f32), (0, f32::NEG_INFINITY)][..],
        ] {
            let err = topk_sampler
                .sample_shortlist(bad, 2)
                .expect_err("shortlist must reject non-finite entry");
            assert!(
                matches!(
                    &err,
                    EngError::Backend { operation: "sample", message }
                        if message.contains("invalid or not ranked")
                ),
                "wrong error for non-finite shortlist {bad:?}: {err:?}"
            );
        }
        let mut open_sampler = Sampler::new(params(1.0, 1.0, 0), 0);
        let err = open_sampler
            .sample_open_shortlist(&[(0_u32, f32::NAN), (1, 1.0)], 2, 2.0, || {
                Ok(vec![0.0, 1.0])
            })
            .expect_err("open shortlist must reject NaN");
        assert!(matches!(
            err,
            EngError::Backend {
                operation: "sample",
                ..
            }
        ));
    }

    #[test]
    fn grammar_masked_neg_inf_logits_succeed_while_invalid_and_all_masked_fail() {
        // Legitimate -Inf grammar masks keep finite candidates sampleable across greedy/top_k/top_p.
        for settings in [
            SamplingParams::greedy(),
            params(0.8, 0.9, 2),
            params(1.0, 1.0, 0),
        ] {
            let (tok, kept) = pick_row_masked(
                settings,
                &[f32::NEG_INFINITY, -0.0, 0.0, f32::NEG_INFINITY],
                || 0.0,
                None,
            )
            .expect("-Inf masked entries with finite candidates must succeed");
            assert_eq!(
                tok, 1,
                "signed -0.0 and 0.0 ties must select lower allowed token 1"
            );
            assert!(kept >= 1);

            let err_all_masked = pick_row_masked(
                settings,
                &[f32::NEG_INFINITY, f32::NEG_INFINITY],
                || 0.0,
                None,
            )
            .expect_err("all -Inf masked logits must fail explicitly");
            assert!(matches!(err_all_masked, EngError::BadRequest(_)));

            for bad in [
                &[f32::NEG_INFINITY, f32::NAN, 1.0][..],
                &[f32::NEG_INFINITY, f32::INFINITY, 1.0][..],
            ] {
                let err = pick_row_masked(settings, bad, || 0.0, None)
                    .expect_err("NaN or +Inf must never be silently masked out");
                assert!(matches!(
                    err,
                    EngError::Backend {
                        operation: "sample",
                        ..
                    }
                ));
            }
        }

        // End-to-end active LazyGrammarController with top_k=2, top_p=0.95, logprobs=2:
        // disallowed tokens become -Inf while allowed finite tokens sample cleanly, and raw NaN
        // at a disallowed index still fails explicitly.
        let ctrl = LazyGrammarController::new(
            LazyGrammarConfig::new(5, 4, vec![]),
            AllowedTokenSet::new(vec![1, 3], vec![]),
        )
        .into_boxed();
        let mut sampler = Sampler::new(params(0.8, 0.95, 2), 11)
            .with_logprobs(Some(2))
            .unwrap()
            .with_lazy_grammar(ctrl);
        let picked = sampler
            .sample(&[50.0, -0.0, 40.0, 0.0, 30.0])
            .expect("active grammar mask must accept finite logits");
        assert!(matches!(picked, 1 | 3), "picked disallowed token {picked}");
        let logprobs = sampler.take_logprobs();
        assert_eq!(logprobs.len(), 1);
        assert_eq!(logprobs[0].top_logprobs[0].0, 1);
        assert_eq!(logprobs[0].top_logprobs[1].0, 3);

        let raw_nan_masked_pos = sampler
            .sample(&[f32::NAN, 1.0, 2.0, 3.0, 4.0])
            .expect_err("NaN at a masked-out index must still fail explicitly");
        assert!(matches!(
            raw_nan_masked_pos,
            EngError::Backend {
                operation: "sample",
                ..
            }
        ));
    }

    #[test]
    fn entropy_seeds_differ_between_calls() {
        assert_ne!(entropy_seed(), entropy_seed());
    }

    // Two samplers from `from_entropy` take different seeds, so their draws differ. Equal draws by
    // chance have probability 16^-32: each of the 32 draws matches with probability 1/16.
    #[test]
    fn from_entropy_samplers_draw_different_sequences() {
        let logits = [0.0_f32; 16];
        let sample = || draws(&mut Sampler::from_entropy(params(1.0, 1.0, 0)), &logits, 32);
        assert_ne!(sample(), sample());
    }

    // The order is top_k, renormalise, then top_p. Probabilities 0.4, 0.3, 0.2, and 0.1 give the
    // weights 1, 0.75, 0.5, and 0.25 against the largest. A top_k of 3 keeps the first three
    // (truncated total 2.25). A top_p of 0.75 needs mass 0.75 times 2.25, which is 1.6875, so
    // tokens 0 and 1 stay (mass 1.75). The seed-0 unit 0.8833 times 1.75 is 1.546: token 1.
    // If top_p used the full-vocabulary total 2.5 (needed mass 1.875), tokens 0 to 2 would stay
    // (mass 2.25), and the draw 0.8833 times 2.25 is 1.987: token 2.
    #[test]
    fn top_p_applies_to_the_mass_that_top_k_leaves() {
        let logits = [0.4_f32.ln(), 0.3_f32.ln(), 0.2_f32.ln(), 0.1_f32.ln()];
        let mut sampler = Sampler::new(params(1.0, 0.75, 3), 0);
        assert_eq!(draws(&mut sampler, &logits, 1), [1]);
    }

    // The ranked order is the row order here, and the weights are 1 and, three times,
    // w = exp(-37.352...) ≈ 6e-17: each w vanishes when added to 1.0 on its own (w < 2^-53), so
    // the left-to-right sum is exactly 1.0 in every row order. Adding the other way would give
    // 1.0 + 3w = 1.0000000000000002 and must not happen here; the review's adversarial rows below
    // pin the same property at 248,077 entries.
    #[test]
    fn the_normalizer_adds_the_ranked_weights_left_to_right() {
        let v = -37.352_19_f32;
        for logits in [[0.0, v, v, v], [v, v, v, 0.0], [v, 0.0, v, v]] {
            let (_, got) = ranked_weights(&ranked_row(&logits), 1.0);
            assert_eq!(
                got.to_bits(),
                1.0_f64.to_bits(),
                "normalizer for {logits:?} was {got}, want exactly 1.0"
            );
        }
    }

    // Four equal logits give the weights 1, 1, 1, 1 (total 4). A top_p of 0.5 needs the mass 2,
    // and the loop stops when the mass REACHES 2, so exactly two tokens stay (mass 2). The seed-0
    // units 0.8833, 0.4315, and 0.0264 times the mass 2 are 1.767, 0.863, and 0.053: the draws are
    // the tokens 1, 0, and 0. Comparing only the mass would keep three tokens and draw 2, 1, 0.
    #[test]
    fn top_p_keeps_the_token_whose_weight_reaches_the_mass() {
        let logits = [0.0; 4];
        let mut sampler = Sampler::new(params(1.0, 0.5, 0), 0);
        let picked = draws(&mut sampler, &logits, 3);
        assert_eq!(picked, [1, 0, 0], "boundary draws were {picked:?}");
        let mut reference = Sampler::new(params(1.0, 0.5, 0), 0);
        let want = reference_draws(&mut reference, &logits, 3);
        assert_eq!(picked, want, "reference drew {want:?}");
    }

    // A flat 5,000-entry row at top_p 0.95 keeps the 4,750 tokens whose mass reaches 0.95 * 5,000,
    // far past the first window of 64, so the nucleus may not be capped. The seed-0 units 0.8833,
    // 0.4315, and 0.0264 times the kept mass 4,750 are 4,195.73, 2,049.76, and 125.56: the draws
    // are the tokens 4,195, 2,049, and 125. A cap at 64 would draw 56, 27, and 1.
    #[test]
    fn a_flat_distribution_keeps_the_whole_nucleus_without_a_cap() {
        let logits = vec![0.0; 5_000];
        let mut sampler = Sampler::new(params(1.0, 0.95, 0), 0);
        let picked = draws(&mut sampler, &logits, 3);
        assert_eq!(picked, [4_195, 2_049, 125], "flat draws were {picked:?}");
        let mut reference = Sampler::new(params(1.0, 0.95, 0), 0);
        let want = reference_draws(&mut reference, &logits, 3);
        assert_eq!(picked, want, "reference drew {want:?}");
    }

    // Adversarial rows over the whole grid: all-equal values, ties in pairs, one spike first and
    // last, and two equal spikes (a tie at the largest logit). Every draw must match the reference.
    // The -inf, NaN, and empty rows fail with the exact same error in both, as they do today.
    #[test]
    fn partial_selection_matches_the_reference_on_adversarial_rows() {
        let combos = grid();
        let rows: [(&str, Vec<f32>); 5] = [
            ("all equal", vec![0.0; 128]),
            ("tie pairs", tie_pairs(64)),
            ("one spike first", one_spike_first(128)),
            ("one spike last", one_spike_last(128)),
            ("two equal spikes", two_equal_spikes(128)),
        ];
        for (name, logits) in &rows {
            for (step, &(temperature, top_p, top_k)) in combos.iter().enumerate() {
                let settings = params(temperature, top_p, top_k);
                let seed = step as u64;
                let mut partial = Sampler::new(settings, seed);
                let mut reference = Sampler::new(settings, seed);
                let got = draws(&mut partial, logits, 8);
                let want = reference_draws(&mut reference, logits, 8);
                assert_eq!(
                    got, want,
                    "{name}, temperature {temperature}, top_p {top_p}, top_k {top_k}, seed {seed}"
                );
            }
        }
        let settings = params(0.7, 0.95, 0);
        for logits in [
            &[][..],
            &[0.0, f32::NEG_INFINITY][..],
            &[f32::NAN, 1.0][..],
            &[f32::INFINITY][..],
        ] {
            let mut partial = Sampler::new(settings, 1);
            let mut reference = Sampler::new(settings, 1);
            assert_eq!(
                partial.sample_with_keep(logits),
                reference_sample(&mut reference, logits),
                "logits {logits:?}"
            );
        }
    }

    // Seeded random rows over vocabulary sizes 1 to 248,077, a few thousand of them, each over six
    // grid points and several draws: the token ids must match the reference for the same seed.
    #[test]
    fn partial_selection_matches_the_reference_on_random_rows_over_the_grid() {
        let mut rng = SplitMix64::new(0x5EED_F1F1);
        let combos = grid();
        let mut rows: Vec<Vec<f32>> = Vec::new();
        for &vocab in &[1, 2, 3, 5, 9, 17, 33, 65, 129, 257, 1024] {
            for _ in 0..240 {
                rows.push(random_row(&mut rng, vocab));
            }
        }
        for _ in 0..24 {
            rows.push(random_row(&mut rng, 4096));
        }
        for _ in 0..3 {
            rows.push(random_row(&mut rng, 248_077));
        }
        for (row_index, logits) in rows.iter().enumerate() {
            let count = if logits.len() > 10_000 { 2 } else { 3 };
            for step in 0..6 {
                let (temperature, top_p, top_k) = combos[(row_index + step * 17) % combos.len()];
                let seed = ((row_index as u64) << 8) | step as u64;
                assert_same_token_ids(logits, temperature, top_p, top_k, seed, count);
            }
        }
    }

    // The review's concrete input at full scale: 248,076 tail weights of about 1e-17 in row order
    // before the top logit 1.0, and the same row shuffled. In ranked order each tail weight
    // vanishes when added to 1.0, so the total is exactly 1.0, `mass >= top_p * total` is reached
    // at the first candidate, and the reference keeps one candidate and returns the top token for
    // every draw. Summing the weights in row order totals about 1.0000000000025 and keeps all
    // 248,077 candidates instead.
    #[test]
    fn the_adversarial_mass_row_keeps_only_the_top_token() {
        for (name, logits) in [
            ("row order", tiny_tail_row(248_077)),
            ("shuffled", shuffled(&tiny_tail_row(248_077), 0x0051_1F17)),
        ] {
            let top = argmax(&logits);
            for temperature in [0.05, 0.5, 0.7] {
                let mut sampler = Sampler::new(params(temperature, 1.0, 0), 0);
                let picked = draws_with_keep(&mut sampler, &logits, 3);
                assert_eq!(
                    picked,
                    vec![(top, 1); 3],
                    "{name}, temperature {temperature} drew {picked:?}"
                );
            }
        }
    }

    // The same rows against the reference at the points where this bug class lives: the token AND
    // the kept count must match draw for draw, in the review's row order and shuffled.
    #[test]
    fn adversarial_mass_rows_match_the_reference_at_full_scale() {
        let combos = [
            (0.7, 1.0, 0),
            (0.7, 0.95, 0),
            (0.7, 0.5, 0),
            (1.0, 1.0, 0),
            (0.05, 1.0, 0),
            (2.0, 0.95, 0),
            (0.7, 1.0, 20),
            (0.7, 0.95, 20),
        ];
        for (name, logits) in [
            ("row order", tiny_tail_row(248_077)),
            ("shuffled", shuffled(&tiny_tail_row(248_077), 0x0051_1F17)),
        ] {
            for (step, &(temperature, top_p, top_k)) in combos.iter().enumerate() {
                assert_same_draws(name, &logits, temperature, top_p, top_k, step as u64, 2);
            }
        }
    }

    // A row whose weights span hundreds of magnitudes, in its own order and shuffled: the total is
    // the ranked-order sum, and the early exit may only stop once the tail provably vanishes.
    #[test]
    fn spread_magnitude_rows_match_the_reference_at_full_scale() {
        let combos = [
            (0.7, 1.0, 0),
            (0.7, 0.95, 0),
            (0.7, 0.5, 0),
            (1.0, 1.0, 0),
            (0.05, 1.0, 0),
            (2.0, 0.95, 0),
            (0.7, 1.0, 20),
            (0.7, 0.95, 20),
        ];
        for (name, logits) in [
            ("row order", spread_magnitude_row(248_077)),
            (
                "shuffled",
                shuffled(&spread_magnitude_row(248_077), 0x0051_1F17),
            ),
        ] {
            for (step, &(temperature, top_p, top_k)) in combos.iter().enumerate() {
                assert_same_draws(name, &logits, temperature, top_p, top_k, step as u64, 2);
            }
        }
    }

    // The prefix round against the reference: sizes below, just above, and far above
    // PREFIX_ROWS (1,000 takes the full path only; 1,025 and up try the prefix first), every
    // temperature around and beyond the default, all three top_p modes, several seeds, and
    // consecutive draws from one sampler so the draw sequence stays in step. The kept count is
    // compared too, so a prefix that answers with a different nucleus than the reference fails
    // even when the token happens to match.
    #[test]
    fn the_prefix_path_matches_the_reference_over_sizes_parameters_and_seeds() {
        let mut rng = SplitMix64::new(0x5EED_C0FF);
        for &size in &[1_000_usize, 1_025, 4_096, 248_077] {
            let logits = random_row(&mut rng, size);
            // The 248,077-entry vocabulary costs the reference a full sort per draw, so it takes
            // fewer seeds and draws than the small rows.
            let (seeds, count) = if size > 100_000 {
                (4_u64, 4_usize)
            } else {
                (8, 8)
            };
            for &temperature in &[0.2, 0.7, 1.0, 2.0] {
                for &top_p in &[0.5, 0.95, 1.0] {
                    for seed in 0..seeds {
                        assert_same_draws(
                            "prefix grid",
                            &logits,
                            temperature,
                            top_p,
                            0,
                            seed,
                            count,
                        );
                    }
                }
            }
        }
    }

    // The named adversarial rows at the full vocabulary size through the prefix path: ties in
    // pairs, one spike first and last, two equal spikes, the tiny-tail row, and the
    // spread-magnitude row. Seed 0's first unit is 0.8833 (pinned above), so with the two equal
    // spikes at a closing temperature the draw lands past the first spike's weight and a
    // reversed tie-break in the prefix would return the other spike; seed 42 spreads the draws
    // over the other rows.
    #[test]
    fn the_prefix_path_matches_the_reference_on_the_named_adversarial_rows() {
        let rows: [(&str, Vec<f32>); 6] = [
            ("tie pairs", tie_pairs(248_077)),
            ("one spike first", one_spike_first(248_077)),
            ("one spike last", one_spike_last(248_077)),
            ("two equal spikes", two_equal_spikes(248_077)),
            ("tiny tail", tiny_tail_row(248_077)),
            ("spread magnitude", spread_magnitude_row(248_077)),
        ];
        for (name, logits) in &rows {
            for &temperature in &[0.2, 0.7, 1.0, 2.0] {
                for &top_p in &[0.5, 0.95, 1.0] {
                    for seed in [0_u64, 42] {
                        assert_same_draws(name, logits, temperature, top_p, 0, seed, 4);
                    }
                }
            }
        }
    }

    // A flat 248,077-entry row at temperature 1.0: every weight is exactly 1.0, so the running
    // total grows by 1 on each of the 1,024 prefix entries and never stalls — `closed` stays
    // false and the full ranked row must answer, because the mass keeps growing past the prefix.
    // The path counter proves the fallback answered, and the draws still match the reference
    // draw for draw.
    #[test]
    fn a_flat_row_at_the_vocabulary_size_takes_the_fallback_and_matches_the_reference() {
        let logits = vec![0.0_f32; 248_077];
        let settings = params(1.0, 1.0, 0);
        let mut sampler = Sampler::new(settings, 0);
        let got = draws_with_keep(&mut sampler, &logits, 3);
        assert_eq!(
            sample_path::take(),
            (0, 3),
            "a flat row must fall back to the full ranked row"
        );
        let mut reference = Sampler::new(settings, 0);
        let want = reference_draws_with_keep(&mut reference, &logits, 3);
        assert_eq!(got, want, "flat row diverged from the reference");
    }

    // A peaked row: logit 0.0 at index 0 and -40.0 everywhere else. At temperature 1.0 every
    // tail weight is exp(-40) ≈ 4.2e-18, far below half an ulp of the running total 1.0, so the
    // second weight stalls the total and the third breaks the loop inside the prefix: `closed`
    // is true and the prefix must answer. The counter proves the prefix path ran (a fallback
    // here would leave the fast path dead); the draws match the reference as everywhere else.
    #[test]
    fn a_peaked_row_at_the_vocabulary_size_takes_the_prefix_and_matches_the_reference() {
        let mut logits = vec![-40.0_f32; 248_077];
        logits[0] = 0.0;
        let settings = params(1.0, 1.0, 0);
        let mut sampler = Sampler::new(settings, 0);
        let got = draws_with_keep(&mut sampler, &logits, 3);
        assert_eq!(
            sample_path::take(),
            (3, 0),
            "a peaked row must answer from the ranked prefix"
        );
        let mut reference = Sampler::new(settings, 0);
        let want = reference_draws_with_keep(&mut reference, &logits, 3);
        assert_eq!(got, want, "peaked row diverged from the reference");
    }

    // A row whose prefix weights stall exactly at a chosen entry of the ranked prefix, derived
    // by hand. Index 0 holds the top logit 0.0, whose weight is exactly 1. `dense` entries hold
    // ln(1e-10) ≈ -23.025851, whose weight is about 1e-10 — far above half an ulp (1.1e-16) of a
    // running total near 1, so no addition among them can leave the total unchanged. `boundary`
    // entries hold ln(1e-20) ≈ -46.051702, whose weight is about 1e-20 — far below that half
    // ulp, so the first of them stalls the total and a second, no larger, breaks the loop. Every
    // other entry holds ln(1e-30), which ranks below all of them. With PREFIX_ROWS 1,024 the
    // ranked prefix is the top entry, then the `dense` entries, then the `boundary` entries:
    // `dense` 1,021 with `boundary` 2 puts the stall at entry 1,023 and the break at entry 1,024
    // (closed, 1,023 weights), and `dense` 1,022 with `boundary` 1 puts the only stall at entry
    // 1,024, where the prefix runs out before any break (not closed, so the fallback answers).
    fn boundary_stall_row(dense: usize, boundary: usize, size: usize) -> Vec<f32> {
        let tail = (-30.0 * std::f64::consts::LN_10) as f32;
        let dense_logit = (-10.0 * std::f64::consts::LN_10) as f32;
        let boundary_logit = (-20.0 * std::f64::consts::LN_10) as f32;
        let mut row = vec![tail; size];
        for slot in &mut row[1..1 + dense] {
            *slot = dense_logit;
        }
        for slot in &mut row[1 + dense..1 + dense + boundary] {
            *slot = boundary_logit;
        }
        row[0] = 0.0;
        row
    }

    // The stall at entry 1,023 with the break at entry 1,024: the prefix closes with exactly
    // 1,023 weights, its total is bit-for-bit the total the full ranked row produces (the full
    // row breaks at the same weight), and the prefix answers the draw. This is the last position
    // at which the prefix can still prove that the tail vanished.
    #[test]
    fn a_stall_at_entry_1023_breaks_at_entry_1024_and_the_prefix_answers() {
        let logits = boundary_stall_row(1_021, 2, 248_077);
        let prefix = ranked_prefix(&logits, PREFIX_ROWS);
        assert_eq!(prefix.len(), PREFIX_ROWS, "the prefix must be full size");
        let (prefix_weights, prefix_total, closed) = ranked_weights_prefix(&prefix, 1.0);
        assert!(closed, "a stall at 1,023 plus a break at 1,024 must close");
        assert_eq!(
            prefix_weights.len(),
            1_023,
            "weights must stop at the stall"
        );
        let (full_weights, full_total) = ranked_weights(&ranked_row(&logits), 1.0);
        assert_eq!(
            full_weights.len(),
            1_023,
            "the full row must break at the same weight"
        );
        assert_eq!(
            prefix_total.to_bits(),
            full_total.to_bits(),
            "prefix total {prefix_total} differs from full total {full_total}"
        );
        let settings = params(1.0, 1.0, 0);
        let mut sampler = Sampler::new(settings, 0);
        let got = draws_with_keep(&mut sampler, &logits, 3);
        assert_eq!(sample_path::take(), (3, 0), "the prefix must answer");
        let mut reference = Sampler::new(settings, 0);
        let want = reference_draws_with_keep(&mut reference, &logits, 3);
        assert_eq!(got, want, "boundary row diverged from the reference");
    }

    // The stall at entry 1,024 itself: the prefix runs out of entries before any weight can
    // break the loop, so `closed` is false even though the very next entry of the full row would
    // break it, and the fallback must answer. The prefix cannot know what the 1,025th weight is,
    // so falling back here is the contract, not a missed optimisation; the totals still agree
    // bit for bit, which documents that only the proof, not the arithmetic, was missing.
    #[test]
    fn a_stall_at_entry_1024_exhausts_the_prefix_and_the_fallback_answers() {
        let logits = boundary_stall_row(1_022, 1, 248_077);
        let prefix = ranked_prefix(&logits, PREFIX_ROWS);
        let (prefix_weights, prefix_total, closed) = ranked_weights_prefix(&prefix, 1.0);
        assert!(!closed, "a stall at the last entry cannot break the loop");
        assert_eq!(
            prefix_weights.len(),
            PREFIX_ROWS,
            "every entry was consumed"
        );
        let (full_weights, full_total) = ranked_weights(&ranked_row(&logits), 1.0);
        assert_eq!(
            full_weights.len(),
            PREFIX_ROWS,
            "the full row breaks one later"
        );
        assert_eq!(
            prefix_total.to_bits(),
            full_total.to_bits(),
            "prefix total {prefix_total} differs from full total {full_total}"
        );
        let settings = params(1.0, 1.0, 0);
        let mut sampler = Sampler::new(settings, 0);
        let got = draws_with_keep(&mut sampler, &logits, 3);
        assert_eq!(sample_path::take(), (0, 3), "the fallback must answer");
        let mut reference = Sampler::new(settings, 0);
        let want = reference_draws_with_keep(&mut reference, &logits, 3);
        assert_eq!(got, want, "boundary row diverged from the reference");
    }

    // The server default (top_k 20, top_p 0.95, temperature 1.0 and 0.7) and its neighbours: the
    // bounded heap must return the same ranked top-k as the reference's sort, including the
    // tie-break that sends a tie to the lower index.
    #[test]
    fn the_top_k_twenty_default_matches_the_reference() {
        let mut rng = SplitMix64::new(0x007E_5720);
        let rows: [(&str, Vec<f32>); 5] = [
            ("random 248k", random_row(&mut rng, 248_077)),
            ("all equal 4096", vec![0.0; 4_096]),
            ("tie pairs", tie_pairs(64)),
            ("one spike first", one_spike_first(512)),
            ("one spike last", one_spike_last(512)),
        ];
        let combos = [
            (0.7, 0.95, 20),
            (1.0, 0.95, 20),
            (0.7, 1.0, 20),
            (0.7, 0.5, 20),
        ];
        for (name, logits) in &rows {
            for (step, &(temperature, top_p, top_k)) in combos.iter().enumerate() {
                assert_same_draws(name, logits, temperature, top_p, top_k, step as u64, 4);
            }
        }
    }

    // Timing harness, not part of the normal suite. Run:
    //   cargo test --release --offline timing_248077_row -- --ignored --nocapture
    // It prints microseconds per sample for a 248,077-entry row, the reference against the sampler,
    // at four points: (T0.7, P0.95, K0), (T1.0, P0.95, K20), (T0.7, P1.0, K0), and
    // (T0.7, P0.95, K20). The server defaults verified in server/validate.rs:46-50 and
    // family/sampler.rs are temperature 0.7 and top_p 1.0. The top_k 20 rows must stay under
    // 1.5 ms per sample on this host.
    #[test]
    #[ignore = "timing harness; run with --ignored --nocapture"]
    fn timing_248077_row_reference_against_partial_selection() {
        let mut rng = SplitMix64::new(7);
        let logits = random_row(&mut rng, 248_077);
        let count = 64_usize;
        for &(temperature, top_p, top_k) in &[
            (0.7, 0.95, 0),
            (1.0, 0.95, 20),
            (0.7, 1.0, 0),
            (0.7, 0.95, 20),
        ] {
            let settings = params(temperature, top_p, top_k);
            let start = std::time::Instant::now();
            let mut reference = Sampler::new(settings, 1);
            let want = reference_draws_with_keep(&mut reference, &logits, count);
            let reference_seconds = start.elapsed().as_secs_f64();
            let start = std::time::Instant::now();
            let mut sampler = Sampler::new(settings, 1);
            let got = draws_with_keep(&mut sampler, &logits, count);
            let sampler_seconds = start.elapsed().as_secs_f64();
            assert_eq!(got, want, "timing run diverged from the reference");
            let per_sample = sampler_seconds / count as f64;
            println!(
                "vocab 248077, temperature {temperature}, top_p {top_p}, top_k {top_k}, \
                 {count} draws each: reference {:.1} µs/sample, sampler {:.1} µs/sample",
                reference_seconds * 1e6 / count as f64,
                per_sample * 1e6
            );
            if top_k == 20 {
                assert!(
                    per_sample < 1.5e-3,
                    "top_k 20 took {:.1} µs/sample, want under 1500",
                    per_sample * 1e6
                );
            }
        }
    }

    // Timing harness for the ranked-prefix round. Run:
    //   cargo test --release --offline --lib -- --ignored --nocapture sample_timing_at_the_vocabulary_size
    // Three warm-up draws, then thirty timed draws, on a seeded row of 248,077 logits uniform in
    // [-10, 10), at the five measured points: greedy, the top_k 20 nucleus, and the open-
    // vocabulary top_k 0 points at temperature 0.2 (top_p 0.95 and 1.0) and 1.0. It prints the
    // milliseconds per draw and asserts nothing: the numbers are read by a human, before and
    // after the change under measurement.
    #[test]
    #[ignore = "timing harness; run with --ignored --nocapture"]
    fn sample_timing_at_the_vocabulary_size() {
        let mut rng = SplitMix64::new(0x0710_2026);
        let logits: Vec<f32> = (0..248_077)
            .map(|_| ((rng.next_unit() * 20.0) - 10.0) as f32)
            .collect();
        for &(temperature, top_p, top_k) in &[
            (0.0, 1.0, 0_u32),
            (0.2, 0.95, 20),
            (0.2, 0.95, 0),
            (0.2, 1.0, 0),
            (1.0, 0.95, 0),
        ] {
            let settings = params(temperature, top_p, top_k);
            let mut sampler = Sampler::new(settings, 1);
            for _ in 0..3 {
                sampler.sample(&logits).expect("warm-up sample");
            }
            let start = std::time::Instant::now();
            for _ in 0..30 {
                sampler.sample(&logits).expect("timed sample");
            }
            let per_draw_ms = start.elapsed().as_secs_f64() / 30.0 * 1e3;
            println!(
                "vocab 248077, temperature {temperature}, top_p {top_p}, top_k {top_k}: \
                 {per_draw_ms:.2} ms per draw"
            );
        }
    }

    // ---- Statistical audit of the host sampler: 200,000 draws per configuration ----

    const AUDIT_DRAWS: usize = 200_000;

    /// The draws of an audit whose outcome is deterministic (one kept token): no statistic is
    /// computed, so a thousand draws are enough to see a leak.
    const DETERMINISTIC_DRAWS: usize = 1_000;

    /// A peaked row of `len` tokens: token 0 holds probability `head` and the other tokens share
    /// `tail` with a 0.9 tilt.
    fn peaked_row(len: usize, head: f64, tail: f64) -> Vec<f32> {
        let len = i32::try_from(len).expect("a short row");
        let tilt: Vec<f64> = (0..len - 1).map(|i| 0.9_f64.powi(i)).collect();
        let sum: f64 = tilt.iter().sum();
        let mut logits = vec![head.ln()];
        logits.extend(tilt.iter().map(|share| (tail * share / sum).ln()));
        logits.iter().map(|&logit| logit as f32).collect()
    }

    /// A peaked row: token 0 holds probability 0.99 and the other 49 tokens share 0.01 with a
    /// 0.9 tilt, so every weight stays far above one ulp of the total.
    fn peaked_logits() -> Vec<f32> {
        peaked_row(50, 0.99, 0.01)
    }

    fn flat_logits() -> Vec<f32> {
        let mut logits = vec![0.0_f32; 20];
        logits.resize(50, -3.0);
        logits
    }

    fn tail_logits() -> Vec<f32> {
        (0..100).map(|i| -0.1 * i as f32).collect()
    }

    /// The exact truncated and renormalized distribution that the audit tests against: rank by
    /// logit descending with ties to the lower index, keep the `top_k` largest, weight
    /// `exp((logit - max) / temperature)` in f64, keep the smallest descending prefix whose mass
    /// reaches `top_p` of the truncated total, and normalize over that prefix. That is the
    /// Hugging Face order and semantics (`top_k` first, then `top_p` on the renormalized top-k
    /// softmax), evaluated in f64 on the same f32 logits. Returns the probabilities and the kept
    /// count.
    fn reference_distribution(logits: &[f32], settings: SamplingParams) -> (Vec<f64>, usize) {
        let mut ranked: Vec<(usize, f64)> = logits
            .iter()
            .enumerate()
            .map(|(index, &logit)| (index, f64::from(logit)))
            .collect();
        ranked.sort_by(|a, b| compare_f64_desc_with_index(a.0, a.1, b.0, b.1));
        if settings.top_k() > 0 {
            ranked.truncate(settings.top_k() as usize);
        }
        let top = ranked[0].1;
        let weights: Vec<f64> = ranked
            .iter()
            .map(|entry| ((entry.1 - top) / settings.temperature()).exp())
            .collect();
        let total: f64 = weights.iter().sum();
        let mut keep = 0_usize;
        let mut mass = 0.0_f64;
        for weight in &weights {
            mass += weight;
            keep += 1;
            if mass >= settings.top_p() * total {
                break;
            }
        }
        let kept_mass: f64 = weights.iter().take(keep).sum();
        let mut probs = vec![0.0_f64; logits.len()];
        for (entry, weight) in ranked.iter().zip(&weights).take(keep) {
            probs[entry.0] = weight / kept_mass;
        }
        (probs, keep)
    }

    /// The Pearson chi-square statistic of observed id counts against the expected counts, with
    /// categories of expected count below 5 pooled into one tail bucket (the Cochran rule).
    /// Returns the statistic and its degrees of freedom (buckets minus one).
    fn chi_square(observed: &[u64], expected: &[f64], draws: usize) -> (f64, usize) {
        let mut statistic = 0.0_f64;
        let mut buckets = 0_usize;
        let mut tail_observed = 0_u64;
        let mut tail_expected = 0.0_f64;
        for (&observed, &probability) in observed.iter().zip(expected) {
            if probability <= 0.0 {
                continue;
            }
            let expected_count = draws as f64 * probability;
            if expected_count >= 5.0 {
                let difference = observed as f64 - expected_count;
                statistic += difference * difference / expected_count;
                buckets += 1;
            } else {
                tail_observed += observed;
                tail_expected += expected_count;
            }
        }
        if tail_expected > 0.0 {
            let difference = tail_observed as f64 - tail_expected;
            statistic += difference * difference / tail_expected;
            buckets += 1;
        }
        (statistic, buckets.saturating_sub(1))
    }

    /// What an audit expects of its chi-square test.
    /// It records the pooled categories' degrees of freedom, the upper 0.1% critical value at
    /// those degrees, and the number of draws.
    /// The audit validates the statistic's degrees against the stated ones.
    /// Thus a change moving the category count cannot leave a critical value for the wrong
    /// distribution in place.
    struct Expect {
        freedom: usize,
        critical: f64,
        draws: usize,
    }

    impl Expect {
        fn new(freedom: usize, critical: f64) -> Self {
            Self {
                freedom,
                critical,
                draws: AUDIT_DRAWS,
            }
        }

        fn with_draws(self, draws: usize) -> Self {
            Self { draws, ..self }
        }
    }

    /// Runs one audit configuration: the exact reference distribution, `expect.draws` draws from
    /// the real sampler at a fixed seed, no draw outside the truncated set, the degrees of
    /// freedom that the caller states, and a chi-square statistic below the stated critical
    /// value. The level is 0.1%: the critical values are the exact upper 0.1% points of the
    /// chi-square distribution (regularized incomplete gamma function).
    fn audit(settings: SamplingParams, seed: u64, logits: &[f32], expect: Expect) {
        let (expected, keep) = reference_distribution(logits, settings);
        assert!(
            (expected.iter().sum::<f64>() - 1.0).abs() <= 1e-9,
            "the reference probabilities must sum to 1"
        );
        let picked = draws_with_keep(&mut Sampler::new(settings, seed), logits, expect.draws);
        let mut observed = vec![0_u64; expected.len()];
        for &(token, kept) in &picked {
            assert_eq!(
                kept, keep,
                "a draw kept {kept} candidates, the reference keeps {keep}"
            );
            let probability = expected[token as usize];
            assert!(
                probability > 0.0,
                "token {token} is outside the truncated set of {keep} candidates"
            );
            observed[token as usize] += 1;
        }
        let (statistic, freedom) = chi_square(&observed, &expected, expect.draws);
        assert_eq!(
            freedom, expect.freedom,
            "the pooled categories give {freedom} degrees of freedom, the audit states {}",
            expect.freedom
        );
        assert!(
            statistic <= expect.critical,
            "chi-square {statistic} exceeds the critical value {} at {freedom} degrees of freedom",
            expect.critical
        );
    }

    // A flat top of 20 equal logits. `top_k` 20 keeps exactly the equal block, and `top_p` 0.95 of
    // the truncated total 20 needs 19 entries (0.95 * 20 is exactly 19.0 in f64), so the sampled
    // distribution is uniform over ids 0 to 18: 19 categories, 18 degrees of freedom, and the
    // upper 0.1% critical value 42.312.
    #[test]
    fn audit_flat_top_k_20_top_p_0_95_is_uniform_over_19_tokens() {
        let logits = flat_logits();
        let (expected, keep) = reference_distribution(&logits, params(1.0, 0.95, 20));
        assert_eq!(keep, 19, "the truncation keeps 19 of the 20 equal tokens");
        assert!(
            (expected[18] - 1.0 / 19.0).abs() <= 1e-12,
            "kept: {expected:?}"
        );
        assert_eq!(expected[19], 0.0, "the top-k tail is unsampleable");
        audit(
            params(1.0, 0.95, 20),
            0xA11CE,
            &logits,
            Expect::new(18, 42.312),
        );
    }

    // A long geometric tail. `top_k` 20 keeps 20 of 100 tokens, and `top_p` 0.95 of the truncated
    // total keeps 18 of them: 18 categories, 17 degrees of freedom, upper 0.1% critical value
    // 40.790.
    #[test]
    fn audit_long_tail_top_k_20_top_p_0_95_matches_the_renormalized_distribution() {
        let logits = tail_logits();
        let (expected, keep) = reference_distribution(&logits, params(1.0, 0.95, 20));
        assert_eq!(keep, 18, "top_k 20 and top_p 0.95 keep 18 tokens");
        assert_eq!(
            expected.iter().filter(|&&p| p > 0.0).count(),
            18,
            "exactly 18 tokens are sampleable"
        );
        audit(
            params(1.0, 0.95, 20),
            0xB0B,
            &logits,
            Expect::new(17, 40.790),
        );
    }

    // The same tail without `top_k`: `top_p` 0.9 of the full total keeps the smallest prefix that
    // reaches the mass, 24 tokens: 23 degrees of freedom, upper 0.1% critical value 49.728.
    #[test]
    fn audit_long_tail_top_p_0_9_without_top_k_matches_the_truncated_distribution() {
        let logits = tail_logits();
        let (_, keep) = reference_distribution(&logits, params(1.0, 0.9, 0));
        assert_eq!(keep, 24, "top_p 0.9 alone keeps 24 tokens");
        audit(
            params(1.0, 0.9, 0),
            0xC0FFEE,
            &logits,
            Expect::new(23, 49.728),
        );
    }

    // A peaked row at temperature 0.7 without truncation: `top_p` 1.0 keeps every token. The 44
    // smallest categories have an expected count below 5 and pool into one tail bucket, so at
    // most 7 buckets remain: at most 6 degrees of freedom, and the upper 0.1% critical value at
    // 6 degrees of freedom is 22.458 (a lower bucket count only lowers the true critical value).
    #[test]
    fn audit_peaked_temperature_0_7_without_truncation_matches_the_softmax() {
        let logits = peaked_logits();
        let (_, keep) = reference_distribution(&logits, params(0.7, 1.0, 0));
        assert_eq!(keep, 50, "no truncation keeps every token");
        audit(params(0.7, 1.0, 0), 0xD1CE, &logits, Expect::new(6, 22.458));
    }

    // The geometric tail at temperature 2 with `top_k` 20 and no `top_p`: the kept weights are
    // exp(-0.05 * i) over ids 0 to 19, so the probability falls from id 0 to id 19 by a factor of
    // exp(-0.95); at temperature 1 the same row would fall by exp(-1.9). Unequal logits make the
    // temperature scaling visible, which an equal block would not: 19 degrees of freedom, upper
    // 0.1% critical value 43.820.
    #[test]
    fn audit_long_tail_temperature_2_top_k_20_matches_the_tempered_softmax() {
        let logits = tail_logits();
        let (expected, keep) = reference_distribution(&logits, params(2.0, 1.0, 20));
        assert_eq!(keep, 20, "top_k 20 without top_p keeps 20 tokens");
        assert_eq!(expected[20], 0.0, "the top-k tail is unsampleable");
        let fall = expected[19] / expected[0];
        assert!(
            (fall - (-0.95_f64).exp()).abs() <= 1e-6,
            "the tempered probabilities fall by exp(-0.95), not {fall}"
        );
        audit(
            params(2.0, 1.0, 20),
            0xE77,
            &logits,
            Expect::new(19, 43.820),
        );
    }

    // A peaked row longer than `PREFIX_ROWS` with `top_k` off: this is the open-vocabulary prefix
    // path, which ranks only the first 1,024 entries and answers when their weights vanish inside
    // them. Token 0 holds 0.6 and the other 1,024 tokens share 0.4 with a 0.9 tilt. `top_p` 0.95
    // keeps 21 tokens (the cumulative mass is 0.9460 at 20 and 0.9514 at 21): 21 categories, 20
    // degrees of freedom, upper 0.1% critical value 45.315. Each draw ranks the prefix, so the
    // audit takes 10,000 draws; the smallest expected count is 56. The path counters must show
    // that the prefix answered every draw and the full row none.
    #[test]
    fn audit_long_peaked_row_without_top_k_is_answered_by_the_prefix_path() {
        let logits = peaked_row(PREFIX_ROWS + 1, 0.6, 0.4);
        assert!(
            logits.len() > PREFIX_ROWS,
            "the row must reach the prefix path"
        );
        let (_, keep) = reference_distribution(&logits, params(1.0, 0.95, 0));
        assert_eq!(
            keep, 21,
            "top_p 0.95 of the open-vocabulary row keeps 21 tokens"
        );
        let draws = 10_000;
        audit(
            params(1.0, 0.95, 0),
            0x5EED,
            &logits,
            Expect::new(20, 45.315).with_draws(draws),
        );
        assert_eq!(
            sample_path::take(),
            (draws as u64, 0),
            "the ranked prefix must answer every draw"
        );
    }

    // A peaked row at temperature 1, `top_p` 0.95 and `top_k` 20: `top_k` 20 keeps the top 20 and
    // `top_p` 0.95 of the truncated mass stops at the first token, because 0.99 alone reaches
    // 0.95, so the kept set is the single top token and every draw must be token 0. The outcome
    // is deterministic, so it needs no chi-square sample: a sampler that leaked even 1% of the
    // mass would leave the token in 1,000 draws with probability 0.99^1000, below 5e-5.
    #[test]
    fn audit_peaked_top_k_20_top_p_0_95_never_leaves_the_single_kept_token() {
        let logits = peaked_logits();
        let (expected, keep) = reference_distribution(&logits, params(1.0, 0.95, 20));
        assert_eq!(keep, 1, "0.99 of the mass reaches top_p alone");
        assert!((expected[0] - 1.0).abs() <= 1e-12, "kept: {expected:?}");
        let picked = draws_with_keep(
            &mut Sampler::new(params(1.0, 0.95, 20), 0xF00D),
            &logits,
            DETERMINISTIC_DRAWS,
        );
        assert!(
            picked.iter().all(|&draw| draw == (0, 1)),
            "a draw left the single kept token or kept more than one candidate"
        );
    }

    // ---- Capture observation --------------------------------------------

    /// The top `limit` kept token ids in ranked order, per the reference: descending
    /// probability, ties by token id.
    fn reference_top_ids(probs: &[f64], limit: usize) -> Vec<u32> {
        let mut order: Vec<usize> = (0..probs.len()).filter(|&id| probs[id] > 0.0).collect();
        order.sort_by(|&a, &b| compare_f64_desc_with_index(a, probs[a], b, probs[b]));
        order.truncate(limit);
        order.iter().map(|&id| id as u32).collect()
    }

    #[test]
    fn observed_sampling_preserves_tokens_and_generator_state() {
        let rows = [
            peaked_logits(),
            flat_logits(),
            tail_logits(),
            random_row(&mut SplitMix64::new(97), 64),
            random_row(&mut SplitMix64::new(98), PREFIX_ROWS + 64),
        ];
        let mut settings = grid();
        settings.push((0.0, 1.0, 0)); // greedy: never draws
        for (temperature, top_p, top_k) in settings {
            let setting = params(temperature, top_p, top_k);
            for seed in [0u64, 7, 42] {
                let mut plain = Sampler::new(setting, seed);
                let mut observed = Sampler::new(setting, seed);
                for row in &rows {
                    for _ in 0..16 {
                        let expected = plain.sample(row).expect("plain sample");
                        let (token, _) = observed.sample_observed(row).expect("observed sample");
                        assert_eq!(token, expected, "settings {setting:?} seed {seed}");
                    }
                }
                assert_eq!(
                    plain.rng_state(),
                    observed.rng_state(),
                    "capture must not move the generator: {setting:?} seed {seed}"
                );
            }
        }
    }

    #[test]
    fn observation_matches_the_reference_distribution() {
        for (temperature, top_p, top_k) in grid() {
            let setting = params(temperature, top_p, top_k);
            for row in [peaked_logits(), flat_logits(), tail_logits()] {
                let (probs, keep) = reference_distribution(&row, setting);
                let mut sampler = Sampler::new(setting, 0x5EED);
                let (token, obs) = sampler.sample_observed(&row).expect("observed sample");
                assert_eq!(token, obs.selected);
                assert_eq!(obs.kept as usize, keep, "settings {setting:?}");
                assert!(!obs.greedy);
                let shown = keep.min(CANDIDATES_SHOWN);
                let expected_len = shown + usize::from(obs.selected_rank as usize >= shown);
                assert_eq!(obs.candidates.len(), expected_len, "settings {setting:?}");
                let top_ids = reference_top_ids(&probs, shown);
                for (slot, &(id, prob)) in obs.candidates.iter().enumerate() {
                    let expected_id = if slot < shown {
                        top_ids[slot]
                    } else {
                        obs.selected
                    };
                    assert_eq!(id, expected_id, "settings {setting:?} slot {slot}");
                    assert!(
                        (prob - probs[id as usize]).abs() < 1e-9,
                        "settings {setting:?} id {id}: {prob} vs {}",
                        probs[id as usize]
                    );
                }
                assert!(
                    obs.candidates.iter().map(|&(_, prob)| prob).sum::<f64>() <= 1.0 + 1e-12,
                    "the shown set is a subset of the kept distribution, never renormalised"
                );
            }
        }
    }

    #[test]
    fn greedy_observation_has_no_probabilities() {
        let row = random_row(&mut SplitMix64::new(77), 64);
        let mut sampler = Sampler::greedy();
        let before = sampler.rng_state();
        let (token, obs) = sampler.sample_observed(&row).expect("observed sample");
        assert_eq!(token, argmax(&row));
        assert!(obs.greedy);
        assert!(obs.candidates.is_empty());
        assert_eq!(obs.kept, 1);
        assert_eq!(
            sampler.rng_state(),
            before,
            "greedy never draws, captured or not"
        );
    }

    #[test]
    fn selected_outside_the_shown_prefix_is_appended_with_its_probability() {
        // A flat head draws broadly, so some seed selects rank >= CANDIDATES_SHOWN.
        let row = flat_logits();
        let setting = params(1.0, 1.0, 0);
        let (probs, _) = reference_distribution(&row, setting);
        for seed in 0..64_u64 {
            let mut sampler = Sampler::new(setting, seed);
            let (token, obs) = sampler.sample_observed(&row).expect("observed sample");
            assert_eq!(token, obs.selected);
            if obs.selected_rank as usize >= CANDIDATES_SHOWN {
                assert_eq!(obs.candidates.len(), CANDIDATES_SHOWN + 1);
                let appended = obs.candidates.last().expect("appended selected entry");
                assert_eq!(appended.0, obs.selected);
                assert!((appended.1 - probs[obs.selected as usize]).abs() < 1e-9);
                return;
            }
        }
        panic!("no seed selected outside the shown prefix; widen the loop");
    }

    #[test]
    fn observed_shortlist_matches_plain_and_reports_the_kept_distribution() {
        let row = random_row(&mut SplitMix64::new(21), 1_031);
        let mut ranked = ranked_row(&row);
        ranked.truncate(20);
        let setting = params(0.9, 1.0, 8);
        let (probs, keep) = reference_distribution(&row, setting);
        assert_eq!(keep, 8, "top_p 1.0 keeps the truncated top-k set");
        let mut plain = Sampler::new(setting, 3);
        let mut observed = Sampler::new(setting, 3);
        for _ in 0..32 {
            let expected = plain.sample_shortlist(&ranked, row.len()).expect("plain");
            let (token, obs) = observed
                .sample_shortlist_observed(&ranked, row.len())
                .expect("observed");
            assert_eq!(token, expected);
            assert_eq!(obs.kept as usize, keep);
            for &(id, prob) in &obs.candidates {
                assert!((prob - probs[id as usize]).abs() < 1e-9, "id {id}");
            }
        }
        assert_eq!(plain.rng_state(), observed.rng_state());
    }

    #[test]
    fn prefix_path_observation_matches_the_full_row_reference() {
        // A row longer than PREFIX_ROWS with a dominant head answers on the prefix path;
        // the observation must still match the reference walk over the full row.
        let mut row = random_row(&mut SplitMix64::new(303), PREFIX_ROWS + 64);
        row[0] = 30.0;
        row[1] = 20.0;
        let setting = params(0.7, 1.0, 0);
        let (probs, _) = reference_distribution(&row, setting);
        let mut sampler = Sampler::new(setting, 0xD1CE);
        let _ = sample_path::take(); // reset the counters
        let (token, obs) = sampler.sample_observed(&row).expect("observed sample");
        assert_eq!(sample_path::take().0, 1, "the prefix path answered");
        assert_eq!(token, obs.selected);
        for &(id, prob) in &obs.candidates {
            assert!(
                (prob - probs[id as usize]).abs() < 1e-9,
                "id {id}: {prob} vs {}",
                probs[id as usize]
            );
        }
    }

    // ---- Armed capture ---------------------------------------------------

    #[test]
    fn armed_capture_preserves_the_token_stream_and_generator_state() {
        let rows = [peaked_logits(), flat_logits(), tail_logits()];
        for (temperature, top_p, top_k) in grid() {
            let setting = params(temperature, top_p, top_k);
            for seed in [0u64, 9] {
                let mut plain = Sampler::new(setting, seed);
                let mut armed = Sampler::new(setting, seed);
                let buffer = armed.arm_capture(1_024);
                for row in &rows {
                    for _ in 0..16 {
                        let expected = plain.sample(row).expect("plain");
                        let token = armed.sample(row).expect("armed");
                        assert_eq!(token, expected, "settings {setting:?} seed {seed}");
                    }
                }
                assert_eq!(
                    plain.rng_state(),
                    armed.rng_state(),
                    "arming must not move the generator: {setting:?} seed {seed}"
                );
                let buffer = buffer.lock().expect("buffer lock");
                assert_eq!(buffer.positions.len(), rows.len() * 16);
                assert!(!buffer.truncated);
            }
        }
    }

    #[test]
    fn armed_capture_records_the_observation_of_each_decision() {
        let row = peaked_logits();
        let setting = params(0.7, 1.0, 0);
        let mut sampler = Sampler::new(setting, 5);
        let buffer = sampler.arm_capture(64);
        for _ in 0..8 {
            let (token, obs) = sampler.sample_observed(&row).expect("observed");
            sampler.record(&obs);
            let buffer = buffer.lock().expect("buffer lock");
            let recorded = buffer.positions.last().expect("recorded");
            assert_eq!(recorded.token, token);
            assert_eq!(recorded.rank, obs.selected_rank);
            assert_eq!(recorded.kept, obs.kept);
            assert_eq!(recorded.greedy, obs.greedy);
            assert_eq!(recorded.candidates, obs.candidates);
            let expected_prob = obs
                .candidates
                .iter()
                .find(|&&(id, _)| id == token)
                .map(|&(_, prob)| prob);
            assert_eq!(recorded.selected_prob, expected_prob);
        }
    }

    #[test]
    fn capture_stops_at_the_absolute_limit_and_marks_truncation() {
        let row = flat_logits();
        let setting = params(1.0, 1.0, 0);
        let mut sampler = Sampler::new(setting, 4);
        let buffer = sampler.arm_capture(4);
        for _ in 0..10 {
            sampler.sample(&row).expect("sample");
        }
        let buffer = buffer.lock().expect("buffer lock");
        assert_eq!(buffer.positions.len(), 4, "the absolute position budget");
        assert!(buffer.truncated);
    }

    #[test]
    fn armed_greedy_capture_records_without_probabilities() {
        let row = random_row(&mut SplitMix64::new(88), 32);
        let mut sampler = Sampler::greedy();
        let buffer = sampler.arm_capture(8);
        let before = sampler.rng_state();
        for _ in 0..3 {
            let token = sampler.sample(&row).expect("greedy sample");
            let buffer = buffer.lock().expect("buffer lock");
            let recorded = buffer.positions.last().expect("recorded");
            assert_eq!(recorded.token, token);
            assert!(recorded.greedy);
            assert_eq!(recorded.selected_prob, None);
            assert!(recorded.candidates.is_empty());
        }
        assert_eq!(sampler.rng_state(), before);
    }

    #[test]
    fn device_greedy_capture_matches_host_observations_and_limits() {
        let rows = [
            vec![0.0, 4.0, 1.0],
            vec![3.0, 2.0, 1.0],
            vec![0.0, 1.0, 5.0],
        ];
        let mut host = Sampler::greedy();
        let mut device = Sampler::greedy();
        let host_trace = host.arm_capture(2);
        let device_trace = device.arm_capture(2);
        let rng_before = device.rng_state();
        for row in rows {
            let selected = host.sample(&row).expect("host greedy token");
            device.record_device_greedy(selected);
        }
        let host_trace = host_trace.lock().expect("host trace");
        let device_trace = device_trace.lock().expect("device trace");
        assert_eq!(device_trace.positions, host_trace.positions);
        assert!(device_trace.truncated);
        assert_eq!(device.rng_state(), rng_before);

        let unarmed = Sampler::greedy();
        let unarmed_rng = unarmed.rng_state();
        unarmed.record_device_greedy(7);
        assert!(unarmed.capture.is_none());
        assert_eq!(unarmed.rng_state(), unarmed_rng);
    }

    #[test]
    fn shared_device_greedy_contract_checks_margin_capture_grammar_and_vocabulary() {
        use crate::tokenizer::{AllowedTokenSet, LazyGrammarConfig, LazyGrammarController};

        let mut sampler = Sampler::greedy();
        assert!(sampler.can_take_device_greedy(false, false));
        assert!(!sampler.can_take_device_greedy(true, false));
        sampler.sample(&[0.0, 3.0, 1.0]).expect("latch margin");
        assert!(sampler.can_take_device_greedy(true, false));
        assert!(sampler.can_take_device_greedy_vocab(3, 3));
        assert!(!sampler.can_take_device_greedy_vocab(4, 3));
        assert!(!sampler.can_take_device_greedy_vocab(0, 3));

        let mut captured = Sampler::greedy();
        captured.arm_capture(1);
        assert!(!captured.can_take_device_greedy(false, false));
        assert!(captured.can_take_device_greedy(false, true));

        let controller = LazyGrammarController::new(
            LazyGrammarConfig::new(32, 31, vec![10]).with_bound_token(10),
            AllowedTokenSet::new(vec![20], vec![22]),
        )
        .into_boxed();
        let mut constrained = Sampler::greedy().with_lazy_grammar(controller);
        assert!(!constrained.is_grammar_mask_active());
        assert!(constrained.can_take_device_greedy(false, true));
        constrained
            .accept_device_greedy(10)
            .expect("advance trigger");
        assert!(constrained.is_grammar_mask_active());
        assert!(!constrained.can_take_device_greedy(false, true));

        // Logit modifiers (logit_bias, penalties, min_tokens EOS ban) and logprobs capture must
        // force host sampling even when greedy and pre-trigger with a latched margin.
        let mut biased = Sampler::greedy()
            .with_logit_bias(vec![(1, 5.0)])
            .expect("logit bias");
        biased.sample(&[0.0, 3.0, 1.0]).expect("latch margin");
        assert!(!biased.can_take_device_greedy(false, true));
        assert!(!biased.can_take_device_greedy_vocab(3, 3));

        let mut penalized = Sampler::new(
            SamplingParams::greedy()
                .with_penalties(0.5, 0.0)
                .expect("penalties"),
            0,
        );
        penalized.sample(&[0.0, 3.0, 1.0]).expect("latch margin");
        assert!(!penalized.can_take_device_greedy(false, true));
        assert!(!penalized.can_take_device_greedy_vocab(3, 3));

        let mut rep_penalized = Sampler::new(
            SamplingParams::greedy()
                .with_repetition_penalty(1.2)
                .expect("rep penalty"),
            0,
        );
        rep_penalized
            .sample(&[0.0, 3.0, 1.0])
            .expect("latch margin");
        assert!(!rep_penalized.can_take_device_greedy(false, true));

        let mut min_tok = Sampler::greedy();
        min_tok.sample(&[0.0, 3.0, 1.0]).expect("latch margin");
        min_tok.set_banned_tokens(&[2]);
        assert!(!min_tok.can_take_device_greedy(true, true));
        assert!(!min_tok.can_take_device_greedy_vocab(3, 3));
        min_tok.set_banned_tokens(&[]);
        assert!(min_tok.can_take_device_greedy(true, true));

        let mut with_lp = Sampler::greedy().with_logprobs(Some(1)).expect("logprobs");
        with_lp.sample(&[0.0, 3.0, 1.0]).expect("latch margin");
        assert!(!with_lp.can_take_device_greedy(false, true));
        assert!(!with_lp.can_take_device_greedy_vocab(3, 3));
    }

    #[test]
    fn compare_ranked_maintains_strict_total_order_across_nan_and_signed_zero() {
        use super::compare_ranked;
        let items = [
            (0u32, 5.0f32),
            (1, f32::NAN),
            (2, 10.0),
            (3, -0.0),
            (4, 0.0),
            (5, f32::INFINITY),
            (6, f32::NEG_INFINITY),
            (7, -f32::NAN),
        ];
        for &a in &items {
            assert_eq!(compare_ranked(&a, &a), Ordering::Equal);
            for &b in &items {
                let ab = compare_ranked(&a, &b);
                let ba = compare_ranked(&b, &a);
                assert_eq!(ab, ba.reverse(), "antisymmetry broken for {a:?} vs {b:?}");
                for &c in &items {
                    let bc = compare_ranked(&b, &c);
                    let ac = compare_ranked(&a, &c);
                    if ab == Ordering::Less && bc == Ordering::Less {
                        assert_eq!(ac, Ordering::Less, "transitivity broken: {a:?} {b:?} {c:?}");
                    }
                }
            }
        }
        // Signed zeros share score equality and tie-break by lower token index.
        assert_eq!(compare_ranked(&(3, -0.0), &(4, 0.0)), Ordering::Less);
        assert_eq!(compare_ranked(&(4, -0.0), &(3, 0.0)), Ordering::Greater);
        assert_eq!(
            ranked_row(&[-0.0, 0.0, -0.0])
                .into_iter()
                .map(|(id, _)| id)
                .collect::<Vec<_>>(),
            vec![0, 1, 2]
        );
        assert_eq!(
            top_ranked(&[-0.0, 0.0, -0.0], 2)
                .into_iter()
                .map(|(id, _)| id)
                .collect::<Vec<_>>(),
            vec![0, 1]
        );
        assert_eq!(Sampler::greedy().sample(&[-0.0, 0.0]).unwrap(), 0);
        // Even when both maxima lie beyond the prefix width, keep the first one's bits.
        for first in [-0.0_f32, 0.0] {
            let mut logits = vec![-1.0; PREFIX_ROWS];
            logits.extend([first, -first]);
            for ranked in [
                ranked_row(&logits),
                ranked_prefix(&logits, PREFIX_ROWS),
                top_ranked(&logits, 1),
            ] {
                assert_eq!(
                    f64::from(ranked[0].1).to_bits(),
                    top_logit(&logits).to_bits()
                );
            }
        }
        // NaN ranks below finite and infinite values without panicking.
        assert_eq!(
            compare_ranked(&(1, f32::NAN), &(2, 10.0)),
            Ordering::Greater
        );
        assert_eq!(
            compare_ranked(&(1, f32::NAN), &(6, f32::NEG_INFINITY)),
            Ordering::Greater
        );
    }
}

#[cfg(test)]
mod open_draw_tests {
    use super::{
        DEVICE_MASS_RELATIVE_BOUND, Sampler, SamplingParams, SplitMix64, open_draws, open_pick,
        pick_row, ranked_row, top_logit, weight,
    };
    use crate::tokenizer::{AllowedTokenSet, LazyGrammarConfig, LazyGrammarController};

    const VOCAB: usize = 4096;

    fn params(temperature: f64, top_p: f64) -> SamplingParams {
        SamplingParams::new(temperature, top_p, 0).expect("valid params")
    }

    /// A row shaped like a language-model row: a few strong candidates over a long flat tail.
    fn model_row(seed: u64, sharpness: f64) -> Vec<f32> {
        let mut rng = SplitMix64::new(seed);
        (0..VOCAB)
            .map(|index| {
                let noise = rng.next_unit() * 4.0;
                let bump = if index < 12 {
                    sharpness - index as f64
                } else {
                    0.0
                };
                (noise + bump) as f32
            })
            .collect()
    }

    /// The host's total: the ranked weights added in order, as the host walk adds them.
    fn host_total(row: &[f32], temperature: f64) -> f64 {
        let top = top_logit(row);
        ranked_row(row).iter().fold(0.0, |sum, &(_, logit)| {
            sum + weight(logit, top, temperature)
        })
    }

    /// Every certified token equals the host walk's token for the same unit, whatever mass the
    /// device reports within the error bound. Rows whose top twenty hold nearly all the mass
    /// (a sharp head at a temperature of 0.7 or less) are certified for nearly every unit; flat
    /// rows are left to the full row more often and never answered wrongly.
    #[test]
    fn a_certified_open_draw_is_the_host_token_for_the_same_unit() {
        let (mut sharp_checked, mut sharp_agreed) = (0_u64, 0_u64);
        let (mut flat_checked, mut flat_agreed) = (0_u64, 0_u64);
        for (seed, sharpness) in [(1, 12.0), (2, 9.0), (3, 7.0), (4, 5.0)] {
            let row = model_row(seed, sharpness);
            let ranked: Vec<(u32, f32)> = ranked_row(&row).into_iter().take(20).collect();
            for temperature in [0.3, 0.7, 1.0, 1.5] {
                let total = host_total(&row, temperature);
                for top_p in [1.0, 0.99, 0.95, 0.8, 0.5] {
                    let settings = params(temperature, top_p);
                    let bound = DEVICE_MASS_RELATIVE_BOUND;
                    for scale in [1.0, 1.0 + 0.9 * bound, 1.0 - 0.9 * bound] {
                        for step in 0..400 {
                            let unit = (f64::from(step) + 0.5) / 400.0;
                            let host = pick_row(settings, &row, || unit, None).expect("host").0;
                            let sharp = sharpness >= 9.0 && temperature <= 0.7;
                            let (checked, certified) = if sharp {
                                (&mut sharp_checked, &mut sharp_agreed)
                            } else {
                                (&mut flat_checked, &mut flat_agreed)
                            };
                            *checked += 1;
                            if let Some(token) = open_pick(settings, &ranked, total * scale, unit) {
                                *certified += 1;
                                assert_eq!(
                                    token, host,
                                    "seed {seed} T {temperature} p {top_p} scale {scale} unit {unit}"
                                );
                            }
                        }
                    }
                }
            }
        }
        assert!(
            sharp_agreed * 100 > sharp_checked * 80,
            "{sharp_agreed} of {sharp_checked} sharp draws certified"
        );
        assert!(
            flat_agreed > 0,
            "{flat_agreed} of {flat_checked} flat draws certified"
        );
    }

    /// A unit that lands inside the error band of a prefix sum, or past the twenty at top_p 1,
    /// is never answered from the shortlist.
    #[test]
    fn a_unit_on_a_boundary_or_in_the_tail_is_left_to_the_full_row() {
        let row = model_row(9, 8.0);
        let ranked: Vec<(u32, f32)> = ranked_row(&row).into_iter().take(20).collect();
        let settings = params(0.7, 1.0);
        let total = host_total(&row, 0.7);
        let top = f64::from(ranked[0].1);
        let first = weight(ranked[0].1, top, 0.7);
        // The first prefix sum is the weight of the best entry.
        assert_eq!(open_pick(settings, &ranked, total, first / total), None);
        assert_eq!(
            open_pick(settings, &ranked, total, 0.999_999_9),
            None,
            "tail"
        );
        assert!(open_pick(settings, &ranked, total, first / total / 2.0).is_some());
    }

    /// The sampler takes its one unit before it knows whether the shortlist answers, so the
    /// stream of tokens and the generator state equal the host sampler's for every seed.
    #[test]
    fn the_open_draw_matches_the_host_sampler_token_for_token_and_in_generator_state() {
        let row = model_row(5, 6.0);
        let ranked: Vec<(u32, f32)> = ranked_row(&row).into_iter().take(20).collect();
        let before = open_draws::counts();
        for seed in [0, 7, 99, u64::MAX] {
            for (temperature, top_p) in [(0.7, 1.0), (1.0, 0.95), (0.7, 0.5)] {
                let settings = params(temperature, top_p);
                let mass = host_total(&row, temperature) * (1.0 + 1e-7);
                let mut host = Sampler::new(settings, seed);
                let mut device = Sampler::new(settings, seed);
                for _ in 0..512 {
                    let drawn = device
                        .sample_open_shortlist(&ranked, VOCAB, mass, || Ok(row.clone()))
                        .expect("open draw");
                    assert_eq!(drawn, host.sample(&row).expect("host draw"));
                }
                assert_eq!(device.rng_state(), host.rng_state());
            }
        }
        let after = open_draws::counts();
        assert!(after.0 >= before.0 + 4 * 3 * 512, "draws are counted");
    }

    #[test]
    fn the_open_draw_refuses_greedy_bounded_and_armed_samplers() {
        let row = model_row(6, 6.0);
        let ranked: Vec<(u32, f32)> = ranked_row(&row).into_iter().take(20).collect();
        let draw = |sampler: &mut Sampler| {
            sampler.sample_open_shortlist(&ranked, VOCAB, 10.0, || Ok(row.clone()))
        };
        assert!(!Sampler::greedy().open_draw_on_device());
        assert!(draw(&mut Sampler::greedy()).is_err());
        let bounded = SamplingParams::new(0.7, 1.0, 20).unwrap();
        assert!(!Sampler::new(bounded, 1).open_draw_on_device());
        let mut armed = Sampler::new(params(0.7, 1.0), 1);
        assert!(armed.open_draw_on_device());
        let _handle = armed.arm_capture(8);
        assert!(!armed.open_draw_on_device());
        assert!(draw(&mut armed).is_err());
        let mut sampler = Sampler::new(params(0.7, 1.0), 1);
        assert!(
            sampler
                .sample_open_shortlist(&ranked, VOCAB, f64::NAN, || Ok(row.clone()))
                .is_err()
        );
        assert!(
            sampler
                .sample_open_shortlist(&ranked, VOCAB, 0.0, || Ok(row.clone()))
                .is_err()
        );
    }

    #[test]
    fn sampler_without_grammar_matches_unconstrained_fast_path_and_reports_unconstrained() {
        let mut greedy = Sampler::greedy();
        assert!(!greedy.is_constrained());
        assert!(!greedy.is_grammar_mask_active());
        assert_eq!(greedy.grammar_phase(), None);
        assert_eq!(greedy.checkpoint_grammar().unwrap(), 0);
        greedy.rollback_grammar(0).unwrap();
        assert!(greedy.rollback_grammar(1).is_err());
        greedy.observe_external_token(2).unwrap();
        assert_eq!(greedy.sample(&[0.2, 1.5, 0.8]).unwrap(), 1);

        let settings = SamplingParams::new(0.8, 0.9, 0).unwrap();
        let mut a = Sampler::new(settings, 12345);
        let mut b = Sampler::new(settings, 12345);
        b.set_lazy_grammar(None);
        let row = [0.1_f32, 2.4, 1.9, -0.5, 1.1];
        for _ in 0..32 {
            assert_eq!(a.sample(&row).unwrap(), b.sample(&row).unwrap());
        }
        assert_eq!(a.rng_state(), b.rng_state());
        assert_eq!(a.first_top2_margin(), b.first_top2_margin());
    }

    #[test]
    fn sampler_lazy_grammar_waits_for_trigger_masks_disallowed_tokens_and_supports_speculative_rollback()
     {
        use crate::EngError;
        use crate::tokenizer::{
            AllowedTokenSet, GrammarPhase, LazyGrammarConfig, LazyGrammarController,
        };

        let vocab = 32usize;
        let eos = 31u32;

        // 1. Greedy sampler with bound-locked multi-token trigger [10, 11, 12] -> allowed {20, 21}
        //    and close token 22.
        let cfg = LazyGrammarConfig::new(vocab, eos, vec![10, 11, 12])
            .with_bound_token(10)
            .with_max_drafts(4);
        let ctrl = LazyGrammarController::new(cfg, AllowedTokenSet::new(vec![20, 21], vec![22]))
            .into_boxed();
        let mut greedy = Sampler::greedy().with_lazy_grammar(ctrl);

        assert!(greedy.is_constrained());
        assert!(!greedy.is_grammar_mask_active());
        assert_eq!(greedy.grammar_phase(), Some(&GrammarPhase::Unconstrained));

        // Pre-trigger prose runs unmasked.
        let mut logits = vec![-10.0_f32; vocab];
        logits[3] = 5.0;
        assert_eq!(greedy.sample(&logits).unwrap(), 3);
        assert!(!greedy.is_grammar_mask_active());

        // External pick can also advance the trigger (bound token 10 locks forcing trigger [11, 12]).
        greedy.observe_external_token(10).unwrap();
        assert!(greedy.is_grammar_mask_active());
        assert_eq!(
            greedy.grammar_phase(),
            Some(&GrammarPhase::ForcingTrigger { next_idx: 1 })
        );

        // Even though token 0 has a huge logit (+100), forcing trigger masks it out and forces 11, then 12.
        logits.fill(-10.0);
        logits[0] = 100.0;
        logits[11] = -2.0;
        assert_eq!(greedy.sample(&logits).unwrap(), 11);
        assert_eq!(
            greedy.grammar_phase(),
            Some(&GrammarPhase::ForcingTrigger { next_idx: 2 })
        );
        logits[12] = -3.0;
        assert_eq!(greedy.sample(&logits).unwrap(), 12);
        assert_eq!(greedy.grammar_phase(), Some(&GrammarPhase::Constrained));
        assert!(greedy.is_grammar_mask_active());

        // Checkpoint before speculative draft tokens inside Constrained phase.
        assert_eq!(greedy.checkpoint_grammar().unwrap(), 1);
        logits.fill(-10.0);
        logits[1] = 99.0; // disallowed high logit
        logits[20] = 1.5; // allowed
        logits[21] = 3.0; // allowed highest
        assert_eq!(greedy.sample(&logits).unwrap(), 21);

        // Speculatively emit close token 22 (transitions back to Unconstrained).
        assert_eq!(greedy.checkpoint_grammar().unwrap(), 2);
        logits.fill(-10.0);
        logits[22] = 4.0;
        assert_eq!(greedy.sample(&logits).unwrap(), 22);
        assert_eq!(greedy.grammar_phase(), Some(&GrammarPhase::Unconstrained));
        assert!(!greedy.is_grammar_mask_active());

        // Reject both draft tokens -> rollback depth 2 restores exact Constrained state!
        greedy.rollback_grammar(2).unwrap();
        assert_eq!(greedy.grammar_phase(), Some(&GrammarPhase::Constrained));
        assert!(greedy.is_grammar_mask_active());

        // Disallowed token 1 (+99.0) is still masked out after rollback; allowed token 20 wins.
        logits.fill(-10.0);
        logits[1] = 99.0;
        logits[20] = 2.5;
        assert_eq!(greedy.sample(&logits).unwrap(), 20);

        // Emitting EOS transitions to Finished and forces EOS-only even when another token has +100.
        greedy.observe_external_token(eos).unwrap();
        assert_eq!(greedy.grammar_phase(), Some(&GrammarPhase::Finished));
        assert!(greedy.is_grammar_mask_active());
        logits.fill(-10.0);
        logits[0] = 100.0;
        logits[eos as usize] = -5.0;
        assert_eq!(greedy.sample(&logits).unwrap(), eos);

        // 2. Non-greedy stochastic sampler respects active bitmask across every draw and fails cleanly
        //    if the mask allows zero tokens.
        let stoch_cfg = LazyGrammarConfig::new(vocab, eos, vec![]);
        let stoch_ctrl =
            LazyGrammarController::new(stoch_cfg, AllowedTokenSet::new(vec![4, 5], vec![6]))
                .into_boxed();
        let mut stoch = Sampler::new(SamplingParams::new(1.0, 1.0, 0).unwrap(), 77)
            .with_lazy_grammar(stoch_ctrl);
        assert!(stoch.is_grammar_mask_active());
        assert!(!stoch.open_draw_on_device());
        logits.fill(50.0); // every disallowed token has giant logit 50.0
        logits[4] = 0.0;
        logits[5] = 0.5;
        logits[6] = -100.0; // keep close token negligible so we stay Constrained
        for _ in 0..16 {
            let tok = stoch.sample(&logits).unwrap();
            assert!(matches!(tok, 4..=6), "disallowed token {tok} drawn");
            if tok == 6 {
                break;
            }
        }

        // Empty allowed set falls back to EOS when unbanned and in-vocab, and fails with
        // BadRequest when EOS is banned.
        let empty_ctrl = LazyGrammarController::new(
            LazyGrammarConfig::new(vocab, eos, vec![]),
            AllowedTokenSet::new(vec![], vec![]),
        )
        .into_boxed();
        let mut empty_sampler = Sampler::greedy().with_lazy_grammar(empty_ctrl);
        assert_eq!(empty_sampler.sample(&logits).unwrap(), eos);
        assert_eq!(empty_sampler.grammar_phase(), Some(&GrammarPhase::Finished));

        let banned_ctrl = LazyGrammarController::new(
            LazyGrammarConfig::new(vocab, eos, vec![]),
            AllowedTokenSet::new(vec![], vec![]),
        )
        .into_boxed();
        let mut banned_sampler = Sampler::greedy().with_lazy_grammar(banned_ctrl);
        banned_sampler.set_banned_tokens(&[eos]);
        let err = banned_sampler
            .sample(&logits)
            .expect_err("all-masked logits with banned EOS must fail");
        assert!(matches!(err, EngError::BadRequest(_)), "{err:?}");
    }

    #[test]
    fn empty_grammar_mask_falls_back_to_eos_and_respects_bans_and_non_finite_logits() {
        use crate::EngError;
        use crate::tokenizer::GrammarPhase;

        let vocab = 8usize;
        let eos = 7u32;
        let logits = [0.2f32, 1.5, 0.4, 3.0, -0.5, 0.0, 2.0, -1.0];

        // Greedy and stochastic samplers both fall back to EOS, latch margin, record logprob 0.0
        // and greedy capture observation, and advance grammar phase to Finished.
        for params in [
            SamplingParams::greedy(),
            SamplingParams::new(0.8, 0.9, 2).unwrap(),
        ] {
            let ctrl = LazyGrammarController::new(
                LazyGrammarConfig::new(vocab, eos, vec![]),
                AllowedTokenSet::new(vec![], vec![]),
            )
            .into_boxed();
            let mut s = Sampler::new(params, 17)
                .with_logprobs(Some(2))
                .unwrap()
                .with_lazy_grammar(ctrl);
            let cap = s.arm_capture(4);
            let tok = s.sample(&logits).unwrap();
            assert_eq!(tok, eos);
            assert_eq!(s.grammar_phase(), Some(&GrammarPhase::Finished));
            assert_eq!(s.first_top2_margin(), Some(3.0 - 2.0));
            let lps = s.take_logprobs();
            assert_eq!(lps.len(), 1);
            assert_eq!(lps[0].token_id, eos);
            assert_eq!(lps[0].logprob, 0.0);
            assert_eq!(lps[0].top_logprobs, vec![(eos, 0.0)]);
            let buf = cap.lock().unwrap();
            assert_eq!(buf.positions.len(), 1);
            assert_eq!(buf.positions[0].token, eos);
            assert_eq!(buf.positions[0].kept, 1);
            assert!(buf.positions[0].greedy);
        }

        // An allowed bit solely above logits.len() still triggers EOS fallback.
        let high_ctrl = LazyGrammarController::new(
            LazyGrammarConfig::new(vocab + 8, eos, vec![]),
            AllowedTokenSet::new(vec![(vocab + 1) as u32], vec![]),
        )
        .into_boxed();
        let mut high_sampler = Sampler::greedy().with_lazy_grammar(high_ctrl);
        assert_eq!(high_sampler.sample(&logits).unwrap(), eos);
        assert_eq!(high_sampler.grammar_phase(), Some(&GrammarPhase::Finished));

        // Banned EOS and out-of-vocab EOS both return BadRequest without corrupting grammar.
        let ban_ctrl = LazyGrammarController::new(
            LazyGrammarConfig::new(vocab, eos, vec![]),
            AllowedTokenSet::new(vec![], vec![]),
        )
        .into_boxed();
        let mut ban_sampler = Sampler::greedy().with_lazy_grammar(ban_ctrl);
        ban_sampler.set_banned_tokens(&[eos]);
        let ban_err = ban_sampler.sample(&logits).unwrap_err();
        assert!(matches!(ban_err, EngError::BadRequest(_)), "{ban_err:?}");
        assert_eq!(
            ban_sampler.grammar_phase(),
            Some(&GrammarPhase::Constrained)
        );

        let oov_ctrl = LazyGrammarController::new(
            LazyGrammarConfig::new(vocab, vocab as u32, vec![]),
            AllowedTokenSet::new(vec![], vec![]),
        )
        .into_boxed();
        let mut oov_sampler = Sampler::greedy().with_lazy_grammar(oov_ctrl);
        let oov_err = oov_sampler.sample(&logits).unwrap_err();
        assert!(matches!(oov_err, EngError::BadRequest(_)), "{oov_err:?}");

        // Out-of-vocab forced trigger token must still return BadRequest rather than emitting EOS.
        let bad_trig_ctrl = LazyGrammarController::new(
            LazyGrammarConfig::new(vocab, eos, vec![0, vocab as u32]).with_bound_token(0),
            AllowedTokenSet::new(vec![], vec![]),
        )
        .into_boxed();
        let mut bad_trig_sampler = Sampler::greedy().with_lazy_grammar(bad_trig_ctrl);
        assert_eq!(
            bad_trig_sampler
                .sample(&[5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
                .unwrap(),
            0
        );
        assert!(matches!(
            bad_trig_sampler.grammar_phase(),
            Some(GrammarPhase::ForcingTrigger { next_idx: 1 })
        ));
        let trig_err = bad_trig_sampler.sample(&logits).unwrap_err();
        assert!(matches!(trig_err, EngError::BadRequest(_)), "{trig_err:?}");
        assert!(matches!(
            bad_trig_sampler.grammar_phase(),
            Some(GrammarPhase::ForcingTrigger { next_idx: 1 })
        ));

        // Non-finite logits still fail with Backend even when the active mask is empty.
        for bad in [
            [f32::NAN, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [f32::INFINITY, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ] {
            let nf_ctrl = LazyGrammarController::new(
                LazyGrammarConfig::new(vocab, eos, vec![]),
                AllowedTokenSet::new(vec![], vec![]),
            )
            .into_boxed();
            let mut nf_sampler = Sampler::greedy().with_lazy_grammar(nf_ctrl);
            let nf_err = nf_sampler.sample(&bad).unwrap_err();
            assert!(
                matches!(
                    nf_err,
                    EngError::Backend {
                        operation: "sample",
                        ..
                    }
                ),
                "{nf_err:?}"
            );
        }
    }

    #[test]
    fn presence_and_frequency_penalties_and_logit_bias_shape_draws_and_roll_back() {
        let params = SamplingParams::new(0.0, 1.0, 0)
            .unwrap()
            .with_penalties(1.0, 1.5)
            .unwrap();
        assert!(SamplingParams::greedy().with_penalties(2.1, 0.0).is_err());
        assert!(SamplingParams::greedy().with_penalties(0.0, -2.1).is_err());

        // Token 0 leads initially (4.0 vs 3.0), but after generating token 0 once,
        // penalty = 1.5*1 + 1.0 = 2.5 drops token 0 to 1.5 < token 1 (3.0)!
        let mut s = Sampler::new(params, 7)
            .with_logit_bias(vec![(2, 0.5)])
            .unwrap()
            .with_logprobs(Some(2))
            .unwrap();
        assert!(s.blocks_device_draw());
        assert!(!s.allows_device_greedy());

        let logits = [4.0f32, 3.0, 1.0, 0.0];
        let t0 = s.sample(&logits).unwrap();
        assert_eq!(t0, 0);

        s.checkpoint_state().unwrap();
        let t1 = s.sample(&logits).unwrap();
        assert_eq!(t1, 1);
        assert_eq!(s.pending_logprobs.len(), 2);

        // Speculative rollback restores token_counts and pending_logprobs cleanly.
        s.rollback_state(1).unwrap();
        assert_eq!(s.pending_logprobs.len(), 1);
        assert_eq!(s.token_counts.get(&1), None);
        assert_eq!(s.sample(&logits).unwrap(), 1);

        // Grammar bitmask still overrides logit_bias +100.0 on disallowed token 3.
        let vocab = 4;
        let ctrl = LazyGrammarController::new(
            LazyGrammarConfig::new(vocab, 3, vec![]),
            AllowedTokenSet::new(vec![1, 2], vec![]),
        )
        .into_boxed();
        let mut constrained = Sampler::greedy()
            .with_logit_bias(vec![(3, 100.0)])
            .unwrap()
            .with_lazy_grammar(ctrl);
        assert_eq!(constrained.sample(&logits).unwrap(), 1);
    }

    #[test]
    fn logprobs_capture_normalized_probabilities_without_perturbing_rng() {
        let params = SamplingParams::new(0.8, 0.9, 3).unwrap();
        let mut base = Sampler::new(params, 123);
        let mut observed = Sampler::new(params, 123).with_logprobs(Some(3)).unwrap();
        let logits = [1.5f32, 2.0, 0.5, 2.0];
        for _ in 0..5 {
            assert_eq!(
                base.sample(&logits).unwrap(),
                observed.sample(&logits).unwrap()
            );
        }
        let lps = observed.take_logprobs();
        assert_eq!(lps.len(), 5);
        for lp in &lps {
            assert!(lp.logprob <= 0.0);
            assert_eq!(lp.top_logprobs.len(), 3);
            // Ties between index 1 and index 3 (both logit 2.0) go to lower index 1 first.
            assert_eq!(lp.top_logprobs[0].0, 1);
            assert_eq!(lp.top_logprobs[1].0, 3);
            assert_eq!(lp.top_logprobs[2].0, 0);
            let sum_all: f64 = logits.iter().map(|&v| f64::from(v).exp()).sum();
            let expected_top0 = (2.0_f64 - sum_all.ln()) as f32;
            assert!((lp.top_logprobs[0].1 - expected_top0).abs() < 1e-5);
        }
        assert!(Sampler::greedy().with_logprobs(Some(21)).is_err());
    }

    #[test]
    fn min_p_keeps_only_the_relative_mass() {
        let logits = [2.0f32, 1.0, 0.0];
        let loose = SamplingParams::new(1.0, 1.0, 0)
            .unwrap()
            .with_min_p(0.3)
            .unwrap();
        assert_eq!(
            Sampler::new(loose, 0).pick_with_unit(&logits, 0.0).unwrap(),
            (0, 2)
        );
        let strict = SamplingParams::new(1.0, 1.0, 0)
            .unwrap()
            .with_min_p(0.9)
            .unwrap();
        assert_eq!(
            Sampler::new(strict, 0)
                .pick_with_unit(&logits, 0.0)
                .unwrap(),
            (0, 1)
        );
        let off = SamplingParams::new(1.0, 1.0, 0)
            .unwrap()
            .with_min_p(0.0)
            .unwrap();
        assert_eq!(
            Sampler::new(off, 0).pick_with_unit(&logits, 0.0).unwrap(),
            (0, 3)
        );
    }

    #[test]
    fn typical_p_keeps_tokens_near_the_distribution_entropy() {
        let logits = [2.0f32, 1.0, 0.0];
        let broad = SamplingParams::new(1.0, 1.0, 0)
            .unwrap()
            .with_typical_p(0.8)
            .unwrap();
        assert_eq!(
            Sampler::new(broad, 0).pick_with_unit(&logits, 0.0).unwrap(),
            (0, 2)
        );
        let narrow = SamplingParams::new(1.0, 1.0, 0)
            .unwrap()
            .with_typical_p(0.5)
            .unwrap();
        assert_eq!(
            Sampler::new(narrow, 0)
                .pick_with_unit(&logits, 0.0)
                .unwrap(),
            (0, 1)
        );
        let off = SamplingParams::new(1.0, 1.0, 0)
            .unwrap()
            .with_typical_p(1.0)
            .unwrap();
        assert_eq!(
            Sampler::new(off, 0).pick_with_unit(&logits, 0.0).unwrap(),
            (0, 3)
        );
    }

    #[test]
    fn repetition_penalty_shapes_the_next_draw_and_rolls_back() {
        let params = SamplingParams::new(0.0, 1.0, 0)
            .unwrap()
            .with_repetition_penalty(2.0)
            .unwrap();
        let mut sampler = Sampler::new(params, 0);
        assert!(sampler.has_logits_modifiers());
        assert!(sampler.blocks_device_draw());
        assert_eq!(sampler.sample(&[2.0, 1.5]).unwrap(), 0);
        assert_eq!(sampler.sample(&[2.0, 1.5]).unwrap(), 1);
        // Rolling back the second draw restores the frequency count and the generator.
        sampler.checkpoint_state().unwrap();
        assert_eq!(sampler.sample(&[2.0, 1.5]).unwrap(), 0);
        sampler.rollback_state(1).unwrap();
        assert_eq!(sampler.sample(&[2.0, 1.5]).unwrap(), 0);
    }

    #[test]
    fn neutral_extensions_match_the_legacy_draw() {
        let legacy = SamplingParams::new(0.9, 0.9, 5).unwrap();
        let neutral = SamplingParams::new(0.9, 0.9, 5)
            .unwrap()
            .with_extensions(0.0, 1.0, 1.0)
            .unwrap();
        assert_eq!(legacy, neutral);
        let mut a = Sampler::new(legacy, 99);
        let mut b = Sampler::new(neutral, 99);
        for row in [
            [1.0f32, 2.0, 3.0, 4.0, 0.5],
            [0.0, 0.0, 0.0, 0.0, 0.0],
            [-2.0, -1.0, 0.5, 1.0, 1.0],
        ] {
            for _ in 0..8 {
                assert_eq!(a.sample(&row).unwrap(), b.sample(&row).unwrap());
            }
        }
        assert_eq!(a.rng_state(), b.rng_state());
    }

    #[test]
    fn extension_bounds_are_checked() {
        let params = SamplingParams::new(1.0, 1.0, 0).unwrap();
        assert!(params.with_min_p(-0.1).is_err());
        assert!(params.with_min_p(1.1).is_err());
        assert!(params.with_typical_p(-0.1).is_err());
        assert!(params.with_typical_p(1.1).is_err());
        assert!(params.with_repetition_penalty(0.0).is_err());
        assert!(params.with_repetition_penalty(-1.0).is_err());
        assert!(params.with_repetition_penalty(4.1).is_err());
        assert!(params.with_repetition_penalty(f64::NAN).is_err());
        assert!(params.with_extensions(0.0, 1.0, 1.0).is_ok());
    }

    #[test]
    fn truncation_keep_composes_typical_nucleus_and_min_p() {
        let weights = [1.0, 0.5, 0.2, 0.05];
        let params = SamplingParams::new(1.0, 0.7, 0)
            .unwrap()
            .with_min_p(0.3)
            .unwrap();
        assert_eq!(
            super::truncation_keep(params, &weights),
            vec![true, true, false, false]
        );
        let typical = SamplingParams::new(1.0, 1.0, 0)
            .unwrap()
            .with_typical_p(0.9)
            .unwrap();
        assert_eq!(
            super::truncation_keep(typical, &weights),
            vec![true, true, true, false]
        );
    }

    #[test]
    fn masked_shortlist_and_open_draw_match_host_sample() {
        let vocab = 64usize;
        let logits: Vec<f32> = (0..vocab)
            .map(|i| ((i * 29 + 7) % 53) as f32 * 0.1 - 2.0)
            .collect();
        let allowed_sets = [
            vec![5u32, 17, 42],
            (0..vocab as u32).filter(|id| id % 2 == 0).collect(),
        ];
        for allowed in allowed_sets {
            let mut mask = crate::tokenizer::LogitBitmask::empty(vocab);
            for &id in &allowed {
                mask.set(id, true);
            }
            let mut ranked: Vec<(u32, f32)> = allowed
                .iter()
                .map(|&id| (id, logits[id as usize]))
                .collect();
            ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let top = f64::from(ranked[0].1);
            let ranked20: Vec<(u32, f32)> = ranked.iter().copied().take(20).collect();

            for &params in &[
                SamplingParams::greedy(),
                SamplingParams::new(0.8, 0.9, 10).unwrap(),
                SamplingParams::new(0.9, 0.95, 0).unwrap(),
            ] {
                let mk = || {
                    let cfg = LazyGrammarConfig::new(vocab, (vocab - 1) as u32, vec![]);
                    let ctrl = LazyGrammarController::new(
                        cfg,
                        AllowedTokenSet::new(allowed.clone(), vec![]),
                    )
                    .into_boxed();
                    Sampler::new(params, 123).with_lazy_grammar(ctrl)
                };
                let mut host = mk();
                let mut dev = mk();
                assert!(!dev.can_shortlist_sample_masked(true));
                assert!(dev.can_shortlist_sample_masked(false));
                let want = host.sample(&logits).expect("host");
                let got = if !params.is_greedy() && params.top_k() == 0 {
                    let inv_t = (1.0 / params.temperature()) as f32;
                    let mass: f64 = ranked
                        .iter()
                        .map(|&(_, v)| f64::from(((v - top as f32) * inv_t).exp()))
                        .sum();
                    dev.sample_open_shortlist_masked(&ranked20, vocab, mass, &mask, || {
                        Ok(logits.clone())
                    })
                    .expect("open masked")
                } else {
                    dev.sample_shortlist_masked(&ranked20, vocab)
                        .expect("masked")
                };
                dev.observe_external_token(got).expect("observe");
                assert_eq!(got, want, "params={params:?}");
                assert_eq!(dev.rng_state(), host.rng_state());
            }
        }
    }

    #[test]
    fn blocks_unmasked_device_draw_allows_pre_trigger_lazy_grammar_and_advances_trigger() {
        let cfg = LazyGrammarConfig::new(32, 31, vec![10, 11]);
        let ctrl =
            LazyGrammarController::new(cfg, AllowedTokenSet::new(vec![20], vec![22])).into_boxed();
        let draw_params = SamplingParams::new(0.8, 0.95, 8).expect("valid params");
        let mut sampler = Sampler::new(draw_params, 7).with_lazy_grammar(ctrl);

        assert!(sampler.blocks_device_draw());
        assert!(!sampler.blocks_unmasked_device_draw());

        // Pre-trigger tokens stay eligible for device draws and advance the trigger on commit.
        sampler.accept_device_draw(3).expect("prose token");
        assert!(!sampler.blocks_unmasked_device_draw());
        sampler.accept_device_draw(10).expect("trigger byte 0");
        assert!(!sampler.blocks_unmasked_device_draw());
        sampler.accept_device_draw(11).expect("trigger byte 1");
        assert!(sampler.is_grammar_mask_active());
        assert!(sampler.blocks_unmasked_device_draw());

        // Other host-only blockers still refuse unmasked device draw.
        let mut banned = Sampler::new(draw_params, 7);
        banned.set_banned_tokens(&[1]);
        assert!(banned.blocks_unmasked_device_draw());
    }
}
