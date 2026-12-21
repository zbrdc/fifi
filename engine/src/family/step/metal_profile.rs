//! Shared Apple Silicon Metal device-profile probe and qualified M4 Max threshold.
//!
//! Leaf module under `family::step` so family policy modules (such as `family::mellum`) and
//! `family::step::metal_serve` can share the hardware profile check without a mutual dependency.

/// Minimum Metal `recommendedMaxWorkingSetSize` (28 GiB) for the qualified 36 GiB+ M4 Max
/// default-on native Metal profile across Qwen3.6, Mellum 2.1, and Inkling 2 Mini
/// (M4 Max 36 GiB reports 31.0 GiB).
pub(crate) const METAL_QUALIFIED_M4_MAX_MIN_WORKING_SET_BYTES: usize = 28usize << 30;

/// Returns `true` when `(device_name, working_set_bytes)` matches the qualified Apple M4 Max
/// (`>= 28 GiB` working set) default-on Metal profile shared across Qwen3.6, Mellum 2.1, and
/// Inkling 2 Mini.
pub(crate) fn is_qualified_m4_max_profile(device_name: &str, working_set_bytes: usize) -> bool {
    device_name.contains("M4 Max")
        && working_set_bytes >= METAL_QUALIFIED_M4_MAX_MIN_WORKING_SET_BYTES
}

/// Probes the active Metal device name and `recommendedMaxWorkingSetSize` on Apple Silicon
/// `native-metal` builds, returning `None` on non-Metal builds or if Metal is unavailable.
pub(crate) fn probe_metal_device_profile() -> Option<(String, usize)> {
    #[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
    {
        crate::kernels::metal::MetalContext::new()
            .ok()
            .and_then(|ctx| {
                let name = ctx.device_name().ok()?;
                let working_set = ctx.recommended_max_working_set_size().ok()?;
                Some((name, working_set))
            })
    }
    #[cfg(not(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")))]
    {
        None
    }
}
