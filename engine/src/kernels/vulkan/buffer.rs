//! Buffers and their staging copies.
//!
//! A [`VulkanBuffer`] owns one `VkBuffer` and its memory. Stage 0 gives every buffer its own
//! allocation. A device-local buffer moves bytes through a host-visible staging buffer and one
//! command submission. The submission waits for the queue before the staging buffer drops.
//!
//! A buffer must not outlive its context: the drop of the context destroys the logical device.
//! Stage 0 maps only host-coherent memory, so a mapped copy needs no flush or invalidate.

use ash::vk;

use super::command::{
    record_compute_to_transfer, record_fill_zero, record_transfer_to_compute, submit_once,
    submit_once_on,
};
use super::context::VulkanContext;
use super::device::{VulkanRange, VulkanStream};
use crate::EngError;

/// The operation name of every failure of this module, so a `Backend` error names its stage.
const OPERATION: &str = "vulkan buffer";

/// The memory properties of a staging buffer.
fn staging_properties() -> vk::MemoryPropertyFlags {
    vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT
}

/// Builds the `Backend` failure of this module.
fn fail(message: impl Into<String>) -> EngError {
    EngError::Backend {
        operation: OPERATION,
        message: message.into(),
    }
}

/// One `VkBuffer` with the memory that backs it.
pub struct VulkanBuffer {
    device: ash::Device,
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    size: u64,
}

impl VulkanBuffer {
    /// Creates a buffer of `size` bytes with `usage` in the first memory type that `properties`
    /// allows.
    ///
    /// # Errors
    ///
    /// Returns [`EngError::Backend`] for a missing memory type or for a failed Vulkan call.
    pub fn new(
        context: &VulkanContext,
        size: u64,
        usage: vk::BufferUsageFlags,
        properties: vk::MemoryPropertyFlags,
    ) -> Result<Self, EngError> {
        let mut buffer = Self {
            device: context.device().clone(),
            buffer: vk::Buffer::null(),
            memory: vk::DeviceMemory::null(),
            size,
        };
        let info = vk::BufferCreateInfo::default()
            .size(size)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        // SAFETY: the device is valid, and the create info outlives the call.
        buffer.buffer = unsafe { buffer.device.create_buffer(&info, None) }
            .map_err(|error| fail(format!("create a buffer of {size} bytes: {error}")))?;
        // SAFETY: the buffer is valid and has no memory yet.
        let requirements = unsafe { buffer.device.get_buffer_memory_requirements(buffer.buffer) };
        let memory_type = context
            .memory_type(requirements, properties)
            .ok_or_else(|| fail(format!("no memory type carries {properties:?}")))?;
        let allocation = vk::MemoryAllocateInfo::default()
            .allocation_size(requirements.size)
            .memory_type_index(memory_type);
        // SAFETY: the size and the type index come from the requirements of the buffer.
        buffer.memory = unsafe { buffer.device.allocate_memory(&allocation, None) }
            .map_err(|error| fail(format!("allocate {size} bytes of device memory: {error}")))?;
        // SAFETY: both handles are valid, and the memory is not bound to another buffer.
        unsafe {
            buffer
                .device
                .bind_buffer_memory(buffer.buffer, buffer.memory, 0)
        }
        .map_err(|error| fail(format!("bind the buffer to its memory: {error}")))?;
        Ok(buffer)
    }

    /// The buffer handle.
    pub fn handle(&self) -> vk::Buffer {
        self.buffer
    }

    /// The size of the buffer in bytes.
    pub fn size(&self) -> u64 {
        self.size
    }

    /// Copies `bytes` into this host-visible buffer at `offset`.
    ///
    /// # Errors
    ///
    /// Returns [`EngError::Backend`] for a failed map call.
    pub fn write(&self, offset: u64, bytes: &[u8]) -> Result<(), EngError> {
        debug_assert!(offset as usize + bytes.len() <= self.size as usize);
        let pointer = self.map()?;
        // SAFETY: the mapped range covers `bytes`, and `bytes` does not overlap device memory.
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), pointer.add(offset as usize), bytes.len())
        };
        // SAFETY: the memory is mapped.
        unsafe { self.device.unmap_memory(self.memory) };
        Ok(())
    }

    /// Copies `out.len()` bytes from this host-visible buffer at `offset` into `out`.
    ///
    /// # Errors
    ///
    /// Returns [`EngError::Backend`] for a failed map call.
    pub fn read(&self, offset: u64, out: &mut [u8]) -> Result<(), EngError> {
        debug_assert!(offset as usize + out.len() <= self.size as usize);
        let pointer = self.map()?;
        // SAFETY: the mapped range covers `out`, and `out` does not overlap device memory.
        unsafe {
            std::ptr::copy_nonoverlapping(pointer.add(offset as usize), out.as_mut_ptr(), out.len())
        };
        // SAFETY: the memory is mapped.
        unsafe { self.device.unmap_memory(self.memory) };
        Ok(())
    }

    /// Copies `bytes` into the device-local buffer `target` at `offset` through a staging
    /// buffer.
    ///
    /// # Errors
    ///
    /// Returns [`EngError::Backend`] for a failed Vulkan call.
    pub fn upload(
        context: &VulkanContext,
        target: &Self,
        offset: u64,
        bytes: &[u8],
    ) -> Result<(), EngError> {
        let staging = Self::new(
            context,
            bytes.len() as u64,
            vk::BufferUsageFlags::TRANSFER_SRC,
            staging_properties(),
        )?;
        staging.write(0, bytes)?;
        let size = bytes.len() as u64;
        submit_once(context, |command| {
            let region = [vk::BufferCopy::default()
                .src_offset(0)
                .dst_offset(offset)
                .size(size)];
            // SAFETY: the command buffer is recording, and both buffers are valid.
            unsafe {
                context
                    .device()
                    .cmd_copy_buffer(command, staging.buffer, target.buffer, &region)
            };
            record_transfer_to_compute(context.device(), command, target.buffer);
            Ok(())
        })
    }

    /// Copies `out.len()` bytes from the device-local buffer `source` at `offset` into `out`
    /// through a staging buffer.
    ///
    /// # Errors
    ///
    /// Returns [`EngError::Backend`] for a failed Vulkan call.
    pub fn download(
        context: &VulkanContext,
        source: &Self,
        offset: u64,
        out: &mut [u8],
    ) -> Result<(), EngError> {
        let staging = Self::new(
            context,
            out.len() as u64,
            vk::BufferUsageFlags::TRANSFER_DST,
            staging_properties(),
        )?;
        let size = out.len() as u64;
        submit_once(context, |command| {
            record_compute_to_transfer(context.device(), command, source.buffer);
            let region = [vk::BufferCopy::default()
                .src_offset(offset)
                .dst_offset(0)
                .size(size)];
            // SAFETY: the command buffer is recording, and both buffers are valid.
            unsafe {
                context
                    .device()
                    .cmd_copy_buffer(command, source.buffer, staging.buffer, &region)
            };
            Ok(())
        })?;
        staging.read(0, out)
    }

    /// Fills the whole device-local buffer with zeros on the queue of `stream`.
    ///
    /// # Errors
    ///
    /// Returns [`EngError::Backend`] for a failed Vulkan call.
    pub fn zero(&self, stream: &VulkanStream) -> Result<(), EngError> {
        let device = &self.device;
        submit_once_on(device, stream.queue_family(), stream.queue(), |command| {
            record_fill_zero(device, command, self.buffer);
            record_transfer_to_compute(device, command, self.buffer);
            Ok(())
        })
    }

    /// Copies the `source` range into the `destination` range on the device.
    ///
    /// # Errors
    ///
    /// Returns [`EngError::BadRequest`] for ranges of different sizes or of one buffer with
    /// shared bytes, and [`EngError::Backend`] for a failed Vulkan call.
    pub fn copy(
        context: &VulkanContext,
        source: VulkanRange<'_>,
        destination: VulkanRange<'_>,
    ) -> Result<(), EngError> {
        (source.bytes() == destination.bytes() && !source.overlaps(&destination))
            .then_some(())
            .ok_or_else(|| {
                EngError::BadRequest(
                    "device copies need equal and non-overlapping byte ranges".to_owned(),
                )
            })?;
        let region = [vk::BufferCopy::default()
            .src_offset(source.offset())
            .dst_offset(destination.offset())
            .size(source.bytes() as u64)];
        submit_once(context, |command| {
            record_compute_to_transfer(context.device(), command, source.buffer());
            record_compute_to_transfer(context.device(), command, destination.buffer());
            // SAFETY: the command buffer is recording, both buffers are valid, and the ranges
            // do not overlap.
            unsafe {
                context.device().cmd_copy_buffer(
                    command,
                    source.buffer(),
                    destination.buffer(),
                    &region,
                )
            };
            record_transfer_to_compute(context.device(), command, source.buffer());
            record_transfer_to_compute(context.device(), command, destination.buffer());
            Ok(())
        })
    }

    /// Maps the whole buffer for the host.
    fn map(&self) -> Result<*mut u8, EngError> {
        // SAFETY: the memory is host-visible and not mapped.
        unsafe {
            self.device
                .map_memory(self.memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())
        }
        .map(|pointer| pointer as *mut u8)
        .map_err(|error| fail(format!("map the buffer memory: {error}")))
    }
}

impl Drop for VulkanBuffer {
    fn drop(&mut self) {
        // SAFETY: no submission uses the buffer, and a null handle is a no-op.
        unsafe {
            self.device.destroy_buffer(self.buffer, None);
            self.device.free_memory(self.memory, None);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The name that the Mesa software rasterizer reports.
    const LAVAPIPE: &str = "llvmpipe";

    fn context() -> VulkanContext {
        VulkanContext::new(Some(LAVAPIPE)).expect("lavapipe context")
    }

    #[test]
    #[ignore = "requires a Vulkan device (lavapipe or a GPU)"]
    fn a_host_visible_buffer_reads_back_what_was_written() {
        let context = context();
        let buffer = VulkanBuffer::new(
            &context,
            256,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            staging_properties(),
        )
        .expect("host buffer");
        let bytes: Vec<u8> = (0..256).map(|index| index as u8).collect();
        buffer.write(0, &bytes).expect("write");
        let mut read = vec![0u8; 256];
        buffer.read(0, &mut read).expect("read");
        assert_eq!(read, bytes);
    }

    #[test]
    #[ignore = "requires a Vulkan device (lavapipe or a GPU)"]
    fn a_device_local_buffer_round_trips_through_staging() {
        let context = context();
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST;
        let buffer =
            VulkanBuffer::new(&context, 4096, usage, vk::MemoryPropertyFlags::DEVICE_LOCAL)
                .expect("device buffer");
        let bytes: Vec<u8> = (0..1024).map(|index| (index % 251) as u8).collect();
        VulkanBuffer::upload(&context, &buffer, 1024, &bytes).expect("upload");
        let mut read = vec![0u8; 1024];
        VulkanBuffer::download(&context, &buffer, 1024, &mut read).expect("download");
        assert_eq!(read, bytes);
    }
}
