//! The Vulkan device tree.
//!
//! Stage 0 serves the first device operations through the shared device contract
//! (`family::step::rows::Device`) on any Vulkan device, a software rasterizer included.

// The tree calls the Vulkan driver directly. This is the one scoped `allow(unsafe_code)` of the
// tree, and every unsafe block states its safety argument.
#![allow(unsafe_code)]

pub mod buffer;
pub mod command;
pub mod context;
pub mod elementwise;
pub mod matvec;
pub mod pipeline;
pub mod shader;

pub use buffer::VulkanBuffer;
pub use context::{VulkanCapabilities, VulkanContext};
pub use pipeline::{ComputePipeline, DescriptorPool, PipelineId};
pub use shader::Shader;
