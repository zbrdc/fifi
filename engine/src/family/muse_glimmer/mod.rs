//! Muse Glimmer 1.5 metadata and the shared execution recipe builder for CUDA and Metal.
//!
//! One authoritative GGUF-header parser feeds both `LoopStep` (CUDA) and future Metal serving.
//! Thus it parses the geometry, attention topology (mixed Full-NoPE and SWA RoPE), sliding-window
//! rings, gated attention, sandwich post-norms and logit softcap/scale once with zero duplication.

#[cfg_attr(
    not(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")),
    allow(
        dead_code,
        reason = "Muse Glimmer native Metal launcher is only called on Apple Silicon native-metal builds"
    )
)]
pub(crate) mod metal_serve;

#[cfg(any(
    test,
    all(feature = "native-cuda", target_os = "linux"),
    all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
))]
pub(crate) mod recipe;

#[cfg(any(
    all(feature = "native-cuda", target_os = "linux"),
    all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
))]
pub(crate) use recipe::MuseGlimmerGgufSpec;

/// GGUF `general.architecture` identifier for Muse Glimmer 1.5 checkpoints.
pub(crate) const ARCH: &str = "muse-glimmer";

/// The server's family name for Muse Glimmer 1.5 checkpoints.
pub(crate) const FAMILY: &str = "muse_glimmer";
