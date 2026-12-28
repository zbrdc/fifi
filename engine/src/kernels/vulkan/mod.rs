//! The Vulkan device tree.
//!
//! Stage 0 serves the first device operations through the shared device contract
//! (`family::step::rows::Device`) on a Vulkan 1.3 device. The device tests select a target with
//! `FIFI_VULKAN_DEVICE` and default to the Mesa software rasterizer (`llvmpipe`).

// The tree calls the Vulkan driver directly. This is the one scoped `allow(unsafe_code)` of the
// tree, and every unsafe block states its safety argument.
#![allow(unsafe_code)]

pub mod buffer;
pub mod command;
pub mod context;
#[cfg(test)]
mod contract_tests;
pub mod device;
pub mod elementwise;
pub mod frame;
pub mod matvec;
pub mod ops;
#[cfg(test)]
mod ops_tests;
pub mod pipeline;
pub mod shader;
pub mod weights;

pub use buffer::VulkanBuffer;
pub use context::{VulkanCapabilities, VulkanContext};
pub use device::{VulkanRange, VulkanUnsupported};
pub use frame::VulkanFrame;
pub use matvec::VulkanDenseDtype;
pub use pipeline::{ComputePipeline, DescriptorPool, PipelineId};
pub use shader::Shader;
pub use weights::{VulkanWeight, VulkanWeightEncoding, VulkanWeights};

/// Alias keeping Stage 0's `VulkanStream` name bound to the batched [`VulkanFrame`].
pub type VulkanStream = VulkanFrame;

/// Opens the test device selected by `FIFI_VULKAN_DEVICE`.
///
/// The value `auto` opens the first compute device that supports Vulkan 1.3 or newer. An unset
/// or empty value opens `llvmpipe`. Any other value matches a substring of the device name.
#[cfg(test)]
pub(crate) fn test_context() -> VulkanContext {
    match VulkanContext::selector_from_env().expect("valid FIFI_VULKAN_DEVICE") {
        context::VulkanDeviceSelector::Unset => {
            VulkanContext::new(Some("llvmpipe")).expect("llvmpipe context")
        }
        context::VulkanDeviceSelector::Auto => {
            VulkanContext::new(None).expect("auto vulkan context")
        }
        context::VulkanDeviceSelector::Substring(selector) => VulkanContext::new(Some(&selector))
            .unwrap_or_else(|error| panic!("vulkan context for {selector:?}: {error:?}")),
    }
}

// TODO(vulkan-lcg-helper-order): a shared test-data helper for the kernels replaces this one.
/// `count` f32 values in `[-1.0, 1.0)` from a linear congruential generator that starts at
/// `seed`. The two inputs of one operation use two seeds, so a kernel that reads one input twice
/// differs from a host reference. Their sums and products round, so a kernel that loses precision
/// differs as well.
#[cfg(test)]
pub(crate) fn lcg_values(count: usize, seed: u64) -> Vec<f32> {
    let mut state = 0x2545_f491_4f6c_dd1du64 ^ seed.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    (0..count)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((state >> 33) as f32) / ((1u64 << 31) as f32) - 1.0
        })
        .collect()
}
