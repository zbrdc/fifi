#[cfg(feature = "native-cuda")]
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "Bolt E4B GemmaStep opener staged prior to serve cutover"
    )
)]
pub(crate) mod bolt_step;
mod config;
mod gguf;
#[cfg(feature = "native-cuda")]
mod kv_tier;
mod prompt;
#[cfg(feature = "native-cuda")]
pub(crate) mod resident;
pub(crate) mod serve;
#[cfg(feature = "native-cuda")]
pub(crate) mod step;
#[cfg(all(test, feature = "native-cuda"))]
mod step_tests;
#[cfg(test)]
pub(crate) mod tests;

/// The server-family key a config names to select this family. The starter serves the Nemotron Bolt
/// E4B on the native-cuda build and refuses any other model in the family. See `start_gemma4` in
/// the server factory.
pub(crate) const FAMILY: &str = "gemma4";

pub use config::{Gemma4Options, MaxSeqs, PromptRows};
pub use config::{check_bolt_config, check_google_31b_config, check_humanizer_config};
pub(crate) use gguf::open_bolt_weights;
#[cfg(feature = "native-cuda")]
pub(crate) use gguf::{HumanizerFile, open_humanizer_weights};
pub use gguf::{open_bolt_q8, open_google_31b_gguf, open_humanizer_q8};
