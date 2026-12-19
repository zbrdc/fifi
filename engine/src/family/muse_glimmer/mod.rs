//! Muse Glimmer 1.5 metadata and the shared execution recipe builder for CUDA and Metal.
//!
//! One authoritative GGUF-header parser feeds both `LoopStep` (CUDA) and the Metal runner, so
//! the geometry, attention topology (mixed Full-NoPE and SWA RoPE), sliding-window rings, gated
//! attention, sandwich post-norms and logit softcap/scale are parsed once with zero duplication.
//!
//! Staged: the descriptor and its geometry helpers are exercised by host tests; the serving
//! start that consumes them (selection, factory, and step execution) lands in the execution
//! slice.

#[cfg(any(
    test,
    all(feature = "native-cuda", target_os = "linux"),
    all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
))]
mod recipe;

/// The server's family name for Muse Glimmer 1.5 checkpoints.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) const FAMILY: &str = "muse_glimmer";
