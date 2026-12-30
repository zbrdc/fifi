//! Speculative decoding: the settings, the draft sources, shared target
//! conditioning, the acceptance rule and the bookkeeping of a verify window.
//!
//! Mostly host-side, with gated device helpers (`cuda_output`, `dspark_gguf` `DeviceDraft`
//! and `DeviceDraftOptions`). A draft is a guess for the tokens that follow the pending token. The
//! target model runs one window of `1 + drafts` rows and draws a token at every row with the job's
//! own sampler. The rule accepts a draft on equality with that draw and rejects every other draft.
//! Thus the committed tokens are the draws a one-row run would make, for greedy and for sampled
//! requests alike (see `accept`). The settings default to `draft_mode = disabled`.

pub(crate) mod accept;
pub(crate) mod budget;
pub(crate) mod calibrator;
pub(crate) mod config;
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
pub(crate) mod cuda_output;
#[cfg(test)]
pub(crate) mod d1_oracle;
#[cfg(test)]
mod d1_oracle_tests;
pub(crate) mod dflash2;
pub(crate) mod driver;
#[cfg(target_pointer_width = "64")]
pub(crate) mod dspark;
pub(crate) mod dspark_gguf;
pub(crate) mod exact_sample;
#[cfg(test)]
pub(crate) mod factory;
pub(crate) mod floodgates;
pub(crate) mod mtp;
pub(crate) mod mtp_gguf;
pub(crate) mod planner;
pub(crate) mod repeat;
pub(crate) mod rollback;
pub(crate) mod stats;
#[cfg(test)]
mod study;
pub(crate) mod taps;
pub(crate) mod window;
