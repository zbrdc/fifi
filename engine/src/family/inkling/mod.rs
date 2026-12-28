//! Shared Inkling family layout, Metal projection helpers, and pooled runtime.

pub(crate) mod gguf_layout;
pub(crate) mod inkling2;
pub mod inkling2_mini;
#[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
#[allow(
    dead_code,
    reason = "staged Metal projection accelerator for safetensors families"
)]
pub(crate) mod metal;
#[cfg_attr(
    not(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")),
    allow(
        dead_code,
        reason = "checked Metal safetensors bounds helpers shared with macOS Metal builds and tested across host targets"
    )
)]
pub(crate) mod metal_bounds;
#[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
pub(crate) mod metal_decode;
#[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
pub(crate) mod metal_prefill;
#[cfg(all(
    test,
    feature = "native-metal",
    target_os = "macos",
    target_arch = "aarch64"
))]
mod metal_qual;
pub(crate) mod pooled;
