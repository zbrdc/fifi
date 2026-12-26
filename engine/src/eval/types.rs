//! Shared error and schema-version types for model-quality evaluation.

/// An evaluation error. The message is the complete, actionable statement.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EvalError(pub String);

impl std::fmt::Display for EvalError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for EvalError {}

impl From<std::io::Error> for EvalError {
    fn from(error: std::io::Error) -> Self {
        Self(format!("i/o error: {error}"))
    }
}

pub type EvalResult<T> = Result<T, EvalError>;

/// The schema version of every record this module writes.
pub const SCHEMA_VERSION: u32 = 1;
