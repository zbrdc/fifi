//! Contract: `api/openapi.yaml`.
//! The server keeps a fixed dependency set, hand-written wire types, and one error wrapper.

pub(crate) mod anthropic;
mod auth;
mod budget;
#[cfg(test)]
mod cancel_tests;
mod cassettes;
mod chat;
mod chat_cache;
mod cli;
mod completions;
pub(crate) mod config;
#[cfg(test)]
mod contract;
mod decision;
mod engines;
mod error;
mod fake;
#[cfg(test)]
mod family_registry_tests;
mod fetch_name;
#[cfg(test)]
mod flint_tests;
#[cfg(all(test, feature = "native-cuda", target_os = "linux"))]
mod gguf_smoke_tests;
mod hf;
#[cfg(test)]
mod hf_tests;
mod local_models;
mod loopback_key;
mod messages;
mod metrics;
mod model_serve;
mod moe_heat;
#[cfg(all(test, feature = "native-cuda", target_os = "linux"))]
mod physical_worker_set;
mod pieces;
mod reply;
mod reqlog;
pub(crate) mod residency;
mod residency_staging;
mod responses;
mod route_trace;
mod router;
pub(crate) mod run;
mod sampler_trace;
#[cfg(test)]
mod sampling_route_tests;
mod score;
mod score_wire;
mod self_correct;
mod slo_api;
mod sse;
mod state;
pub(crate) mod supervisor;
#[cfg(test)]
mod testkit;
mod tokenize;
mod validate;
mod web_session;
mod wire;

/// Default API key environment variable for simplified startups and supervised workers.
const DEFAULT_API_KEY_ENV: &str = "ENGINESRV_API_KEY";

pub use config::{
    PreflightEngineSummary, PreflightSummary, StartupError, parse_check_config_args,
    preflight_config, preflight_config_errors,
};
pub use run::run_cli;
