//! The handle types of the shared device contract.

use std::marker::PhantomData;

use ash::vk;

use super::buffer::VulkanBuffer;
use super::context::VulkanContext;
use crate::EngError;

/// The queue of a Vulkan device. Stage 0 submits every operation to it and waits for it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VulkanStream {
    queue: vk::Queue,
    queue_family: u32,
}

impl VulkanStream {
    /// The queue of `context`.
    pub fn new(context: &VulkanContext) -> Self {
        Self {
            queue: context.queue(),
            queue_family: context.queue_family(),
        }
    }

    /// The queue handle.
    pub fn queue(&self) -> vk::Queue {
        self.queue
    }

    /// The index of the queue family.
    pub fn queue_family(&self) -> u32 {
        self.queue_family
    }
}

/// A byte range of a buffer.
///
/// The range copies the buffer handle and stays tied to the buffer through its lifetime.
#[derive(Clone, Copy, Debug)]
pub struct VulkanRange<'b> {
    buffer: vk::Buffer,
    offset: u64,
    bytes: u64,
    _buffer: PhantomData<&'b VulkanBuffer>,
}

impl<'b> VulkanRange<'b> {
    /// The range of the whole `buffer`.
    pub fn whole(buffer: &'b VulkanBuffer) -> Self {
        Self {
            buffer: buffer.handle(),
            offset: 0,
            bytes: buffer.size(),
            _buffer: PhantomData,
        }
    }

    /// The handle of the buffer that holds the range.
    pub fn buffer(&self) -> vk::Buffer {
        self.buffer
    }

    /// The offset of the range in its buffer.
    pub fn offset(&self) -> u64 {
        self.offset
    }

    /// The size of the range in bytes.
    pub fn bytes(&self) -> usize {
        self.bytes as usize
    }

    /// The range of `bytes` bytes at `offset` inside this range, or `None` outside of it.
    pub fn slice(&self, offset: usize, bytes: usize) -> Option<Self> {
        let end = offset.checked_add(bytes)?;
        (end <= self.bytes()).then(|| Self {
            buffer: self.buffer,
            offset: self.offset + offset as u64,
            bytes: bytes as u64,
            _buffer: PhantomData,
        })
    }

    /// Whether this range and `other` share bytes of one buffer.
    pub fn overlaps(&self, other: &Self) -> bool {
        self.buffer == other.buffer
            && self.offset < other.offset + other.bytes
            && other.offset < self.offset + self.bytes
    }
}

/// The type of a value that Stage 0 does not serve. No value of it exists in production code.
// TODO(vulkan-unsupported-inhabited): the weight queries answer zero until a family runner
// attaches weights.
#[derive(Clone, Copy, Debug)]
pub struct VulkanUnsupported<'a>(pub(crate) PhantomData<&'a ()>);

/// Checks that every named range binds its part as a storage buffer descriptor of `context`.
///
/// # Errors
///
/// Returns [`EngError::BadRequest`] for a short or empty range, a range above the device limit
/// or an offset off the device grid.
pub fn check_bindings(
    context: &VulkanContext,
    parts: [(&str, VulkanRange<'_>, u64); 3],
) -> Result<(), EngError> {
    let capabilities = context.capabilities();
    let fits = |range: &VulkanRange<'_>, bytes: u64| {
        let size = range.bytes() as u64;
        range
            .offset()
            .is_multiple_of(capabilities.min_storage_buffer_offset_alignment)
            && size >= bytes
            && size > 0
            && size <= capabilities.max_storage_buffer_range
    };
    parts
        .iter()
        .find(|(_, range, bytes)| !fits(range, *bytes))
        .map_or(Ok(()), |(name, range, bytes)| {
            Err(EngError::BadRequest(format!(
                "the {name} range of {} bytes at offset {} does not bind {bytes} bytes on a {}-byte grid",
                range.bytes(),
                range.offset(),
                capabilities.min_storage_buffer_offset_alignment
            )))
        })
}
