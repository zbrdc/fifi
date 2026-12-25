//! The Vulkan device tree.
//!
//! Stage 0 serves the first device operations through the shared device contract
//! (`family::step::rows::Device`) on a Vulkan 1.3 device. The tree is verified on the Mesa
//! software rasterizer (lavapipe). No GPU run exists yet.

// The tree calls the Vulkan driver directly. This is the one scoped `allow(unsafe_code)` of the
// tree, and every unsafe block states its safety argument.
#![allow(unsafe_code)]

pub mod buffer;
pub mod command;
pub mod context;
#[cfg(all(test, feature = "native-cuda"))]
mod contract_tests;
pub mod device;
pub mod elementwise;
pub mod matvec;
pub mod pipeline;
pub mod shader;

pub use buffer::VulkanBuffer;
pub use context::{VulkanCapabilities, VulkanContext};
pub use device::{VulkanRange, VulkanStream, VulkanUnsupported};
pub use matvec::VulkanDenseDtype;
pub use pipeline::{ComputePipeline, DescriptorPool, PipelineId};
pub use shader::Shader;

/// `count` f32 values in `[-1.0, 1.0)` from a linear congruential generator. Their sums and
/// products round, so a kernel that loses precision differs from a host reference.
#[cfg(test)]
pub(crate) fn lcg_values(count: usize) -> Vec<f32> {
    let mut state = 0x2545_f491_4f6c_dd1du64;
    (0..count)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((state >> 33) as f32) / ((1u64 << 31) as f32) - 1.0
        })
        .collect()
}
