//! Flint metadata, pinned startup, and the initial MLX execution path.

#[allow(unused_imports)]
pub(crate) use crate::family::prefill::mlx as chunk_plan;
mod config;
// Staged CUDA pieces of the GGUF path (the FFN frame, the K/V layout): tests run them; no
// serving start calls them yet.
#[cfg(test)]
#[allow(dead_code)]
pub(crate) mod cuda_ffn;
#[cfg(test)]
#[allow(dead_code)]
pub(crate) mod cuda_kv;
#[cfg(test)]
mod cuda_kv_tests;
pub(crate) mod factory;
/// Park-identity construction (pack fingerprint, cache-config hash)
/// for the host park store; pure CPU code, built wherever an executor is.
#[cfg(any(
    test,
    all(feature = "native-cuda", target_os = "linux"),
    all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64")
))]
// Assembled at the park hooks once they exist, like gguf_weights above.
#[cfg_attr(not(test), allow(dead_code))]
mod park_identity;
// Staged CUDA source views; the mixed-residency entry has no serving caller yet.
#[cfg(any(test, all(feature = "native-cuda", target_os = "linux")))]
#[cfg_attr(not(test), allow(dead_code))]
mod gguf_weights;
#[cfg(test)]
mod kv_bytes_golden_tests;
#[cfg(test)]
mod kv_plan_tests;
#[cfg(test)]
mod mlx_qualification;
#[cfg(any(
    test,
    all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64")
))]
pub(crate) mod mlx_state;
#[cfg(any(
    test,
    all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64")
))]
mod precision;
#[cfg(any(
    all(feature = "native-cuda", target_os = "linux"),
    all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
))]
pub(crate) mod recipe;
#[cfg(test)]
mod tests;
#[cfg(any(
    test,
    all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64")
))]
pub(super) mod weights;

pub use config::check_config;

pub(crate) const FAMILY: &str = "flint";

/// Pure opt-in polarity for [`prefix_reuse_opt_in`]: ONLY the explicit
/// enable words turn the knob on; an absent variable, non-UTF-8, and every
/// other value stay off. Opt-in (not default-on): the server keeps Flint
/// prefix reuse excluded from the config flag until qualification lifts it.
/// Compiled only where a consumer exists (test binaries, MLX, Metal, and CUDA
/// store targets) so portable lib builds stay warning-clean under -D warnings.
#[cfg(any(
    test,
    all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64"),
    all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"),
    all(feature = "native-cuda", target_os = "linux")
))]
pub(crate) fn prefix_reuse_env(value: std::result::Result<String, std::env::VarError>) -> bool {
    match value {
        Err(_) => false,
        Ok(value) => crate::env_switch::env_allows_value(Some(&value)),
    }
}

/// The server's entry flag: the environment opt-in alone arms the store.
pub(crate) fn prefix_reuse_entry_enabled() -> bool {
    prefix_reuse_opt_in()
}

/// FIFI_FLINT_PREFIX_REUSE, read once per process. The mirror of the
/// default-on family switches but inverted: absence stays OFF. True only
/// on backends whose Flint executor carries a prefix store: MLX, Metal, and
/// CUDA. Other builds compile to false so env+flag can never arm no-op
/// save/restore entries that would only split every turn's prefill.
#[cfg(any(
    all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64"),
    all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"),
    all(feature = "native-cuda", target_os = "linux")
))]
pub(crate) fn prefix_reuse_opt_in() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| prefix_reuse_env(std::env::var("FIFI_FLINT_PREFIX_REUSE")))
}

#[cfg(not(any(
    all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64"),
    all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"),
    all(feature = "native-cuda", target_os = "linux")
)))]
pub(crate) fn prefix_reuse_opt_in() -> bool {
    false
}

pub mod kv_plan;
pub mod math;
pub mod reference;

#[cfg(all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64"))]
mod mlx_executor;
#[cfg(all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64"))]
mod mlx_expert_cache;
#[cfg(all(
    feature = "native-fault-qualification",
    target_os = "macos",
    target_arch = "aarch64"
))]
mod mlx_expert_timing;
#[cfg(all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64"))]
mod mlx_forward;
#[cfg(all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64"))]
mod mlx_kv_tier;
#[cfg(all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64"))]
pub mod mlx_math;
#[cfg(all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64"))]
mod mlx_model;
#[cfg(all(
    test,
    feature = "native-mlx",
    target_os = "macos",
    target_arch = "aarch64"
))]
mod mlx_prefix_tests;
#[cfg(all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64"))]
mod mlx_route;
#[cfg(all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64"))]
mod precision_native;

#[cfg(all(
    test,
    feature = "native-mlx",
    target_os = "macos",
    target_arch = "aarch64"
))]
mod mlx_packed_tests;
