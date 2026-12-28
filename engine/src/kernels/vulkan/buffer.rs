//! Buffers and their staging copies.
//!
//! A [`VulkanBuffer`] owns one `VkBuffer` and its memory. Stage 0 gives every buffer its own
//! allocation. A device-local buffer moves bytes through a host-visible staging buffer and one
//! command submission. The submission waits for the queue before the staging buffer drops.
//!
//! A buffer must not outlive its context: the drop of the context destroys the logical device.
//! Stage 0 maps only host-coherent memory, so a mapped copy needs no flush or invalidate.

use ash::vk;

use super::command::{record_compute_to_transfer, record_transfer_to_compute, submit_once};
use super::context::VulkanContext;
use super::device::VulkanRange;
use super::frame::VulkanFrame;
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
    /// Returns [`EngError::BadRequest`] for a size of zero, and [`EngError::Backend`] for a
    /// missing memory type or for a failed Vulkan call.
    pub fn new(
        context: &VulkanContext,
        size: u64,
        usage: vk::BufferUsageFlags,
        properties: vk::MemoryPropertyFlags,
    ) -> Result<Self, EngError> {
        if size == 0 {
            return Err(EngError::BadRequest(
                "a Vulkan buffer needs a size above zero".to_owned(),
            ));
        }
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
    /// Returns [`EngError::BadRequest`] for a range outside the buffer, and
    /// [`EngError::Backend`] for a failed map call.
    pub fn write(&self, offset: u64, bytes: &[u8]) -> Result<(), EngError> {
        self.check_range(offset, bytes.len(), "a write")?;
        let pointer = self.map()?;
        // SAFETY: `check_range` proved that the mapped range covers `bytes` at `offset`, and
        // `bytes` does not overlap device memory.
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
    /// Returns [`EngError::BadRequest`] for a range outside the buffer, and
    /// [`EngError::Backend`] for a failed map call.
    pub fn read(&self, offset: u64, out: &mut [u8]) -> Result<(), EngError> {
        self.check_range(offset, out.len(), "a read")?;
        let pointer = self.map()?;
        // SAFETY: `check_range` proved that the mapped range covers `out` at `offset`, and `out`
        // does not overlap device memory.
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
    /// Returns [`EngError::BadRequest`] for an empty slice or a range outside `target`, and
    /// [`EngError::Backend`] for a failed Vulkan call.
    pub fn upload(
        context: &VulkanContext,
        target: &Self,
        offset: u64,
        bytes: &[u8],
    ) -> Result<(), EngError> {
        if bytes.is_empty() {
            return Err(EngError::BadRequest(
                "an upload needs at least one byte".to_owned(),
            ));
        }
        target.check_range(offset, bytes.len(), "an upload")?;
        let staging = Self::new(
            context,
            bytes.len() as u64,
            vk::BufferUsageFlags::TRANSFER_SRC,
            staging_properties(),
        )?;
        let size = bytes.len() as u64;
        staging.write(0, bytes)?;
        submit_once(context, |command| {
            let region = [vk::BufferCopy::default()
                .src_offset(0)
                .dst_offset(offset)
                .size(size)];
            // SAFETY: the command buffer is recording, both buffers are valid, and the region
            // lies inside both.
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
    /// Returns [`EngError::BadRequest`] for an empty slice or a range outside `source`, and
    /// [`EngError::Backend`] for a failed Vulkan call.
    pub fn download(
        context: &VulkanContext,
        source: &Self,
        offset: u64,
        out: &mut [u8],
    ) -> Result<(), EngError> {
        if out.is_empty() {
            return Err(EngError::BadRequest(
                "a download needs at least one byte".to_owned(),
            ));
        }
        source.check_range(offset, out.len(), "a download")?;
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
            // SAFETY: the command buffer is recording, both buffers are valid, and the region
            // lies inside both.
            unsafe {
                context
                    .device()
                    .cmd_copy_buffer(command, source.buffer, staging.buffer, &region)
            };
            Ok(())
        })?;
        staging.read(0, out)
    }

    /// Creates a device-local buffer for storage and transfers.
    ///
    /// # Errors
    ///
    /// Returns [`EngError::BadRequest`] for a size of zero, and [`EngError::Backend`] for a
    /// missing memory type or failed Vulkan call.
    pub fn device_local(context: &VulkanContext, size: u64) -> Result<Self, EngError> {
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST;
        Self::new(context, size, usage, vk::MemoryPropertyFlags::DEVICE_LOCAL)
    }

    /// Creates a host-visible coherent staging buffer for uploads.
    ///
    /// # Errors
    ///
    /// Returns [`EngError::BadRequest`] for a size of zero, and [`EngError::Backend`] for a
    /// missing memory type or failed Vulkan call.
    pub fn staging(context: &VulkanContext, size: u64) -> Result<Self, EngError> {
        Self::new(
            context,
            size,
            vk::BufferUsageFlags::TRANSFER_SRC,
            staging_properties(),
        )
    }

    /// Creates a host-visible coherent staging buffer for downloads.
    ///
    /// # Errors
    ///
    /// Returns [`EngError::BadRequest`] for a size of zero, and [`EngError::Backend`] for a
    /// missing memory type or failed Vulkan call.
    pub fn staging_dst(context: &VulkanContext, size: u64) -> Result<Self, EngError> {
        Self::new(
            context,
            size,
            vk::BufferUsageFlags::TRANSFER_DST,
            staging_properties(),
        )
    }

    /// Copies `bytes` into `target` at `offset` reusing host-visible `staging` in chunks.
    ///
    /// # Errors
    ///
    /// Returns [`EngError::BadRequest`] for an empty slice or out-of-bounds range, and
    /// [`EngError::Backend`] for a failed Vulkan call.
    pub fn upload_with_staging(
        context: &VulkanContext,
        staging: &Self,
        target: &Self,
        offset: u64,
        bytes: &[u8],
    ) -> Result<(), EngError> {
        if bytes.is_empty() {
            return Err(EngError::BadRequest(
                "an upload needs at least one byte".to_owned(),
            ));
        }
        target.check_range(offset, bytes.len(), "an upload")?;
        let chunk = usize::try_from(staging.size).unwrap_or(usize::MAX).max(1);
        let device = context.device();
        let pool_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(context.queue_family())
            .flags(
                vk::CommandPoolCreateFlags::TRANSIENT
                    | vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER,
            );
        // SAFETY: the device is valid, and `pool_info` outlives the call.
        let pool = unsafe { device.create_command_pool(&pool_info, None) }
            .map_err(|error| fail(format!("create staging upload pool: {error}")))?;
        let result =
            Self::upload_chunks_on_pool(context, pool, staging, target, offset, bytes, chunk);
        // SAFETY: `upload_chunks_on_pool` waits for any in-flight submission before returning.
        unsafe { device.destroy_command_pool(pool, None) };
        result
    }

    fn upload_chunks_on_pool(
        context: &VulkanContext,
        pool: vk::CommandPool,
        staging: &Self,
        target: &Self,
        offset: u64,
        bytes: &[u8],
        chunk: usize,
    ) -> Result<(), EngError> {
        let device = context.device();
        let alloc = vk::CommandBufferAllocateInfo::default()
            .command_pool(pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        // SAFETY: `pool` is valid.
        let command = unsafe { device.allocate_command_buffers(&alloc) }
            .map_err(|error| fail(format!("allocate staging upload command: {error}")))?
            .into_iter()
            .next()
            .ok_or_else(|| fail("device allocated no staging upload command buffer"))?;
        // SAFETY: the device is valid.
        let fence = unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None) }
            .map_err(|error| fail(format!("create staging upload fence: {error}")))?;
        let mut in_flight = false;
        let loop_res = Self::submit_staging_chunks(
            context,
            command,
            fence,
            staging,
            target,
            offset,
            bytes,
            chunk,
            &mut in_flight,
        );
        if in_flight {
            // SAFETY: drain queue before destroying fence and command pool after failed wait.
            unsafe {
                let _ = device.queue_wait_idle(context.queue());
            }
        }
        // SAFETY: no pending submission uses `fence`.
        unsafe { device.destroy_fence(fence, None) };
        loop_res
    }

    #[allow(clippy::too_many_arguments)]
    fn submit_staging_chunks(
        context: &VulkanContext,
        command: vk::CommandBuffer,
        fence: vk::Fence,
        staging: &Self,
        target: &Self,
        offset: u64,
        bytes: &[u8],
        chunk: usize,
        in_flight: &mut bool,
    ) -> Result<(), EngError> {
        let device = context.device();
        let mut at = 0usize;
        while at < bytes.len() {
            let take = (bytes.len() - at).min(chunk);
            staging.write(0, &bytes[at..at + take])?;
            let dst_off = offset + at as u64;
            // SAFETY: previous chunk waited for `fence` before looping.
            unsafe { device.reset_command_buffer(command, vk::CommandBufferResetFlags::empty()) }
                .map_err(|error| fail(format!("reset staging upload command: {error}")))?;
            let begin = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            // SAFETY: `command` is freshly reset and idle.
            unsafe { device.begin_command_buffer(command, &begin) }
                .map_err(|error| fail(format!("begin staging upload command: {error}")))?;
            let region = [vk::BufferCopy::default()
                .src_offset(0)
                .dst_offset(dst_off)
                .size(take as u64)];
            // SAFETY: command buffer is recording, buffers are valid, and region fits both.
            unsafe { device.cmd_copy_buffer(command, staging.buffer, target.buffer, &region) };
            record_transfer_to_compute(device, command, target.buffer);
            // SAFETY: `command` is recording.
            unsafe { device.end_command_buffer(command) }
                .map_err(|error| fail(format!("end staging upload command: {error}")))?;
            // SAFETY: `fence` is idle.
            unsafe { device.reset_fences(&[fence]) }
                .map_err(|error| fail(format!("reset staging upload fence: {error}")))?;
            let commands = [command];
            let submit = vk::SubmitInfo::default().command_buffers(&commands);
            // SAFETY: `command` is executable and `fence` is unsignaled.
            unsafe { device.queue_submit(context.queue(), &[submit], fence) }
                .map_err(|error| fail(format!("submit staging upload command: {error}")))?;
            *in_flight = true;
            // SAFETY: `fence` belongs to the submission above.
            unsafe { device.wait_for_fences(&[fence], true, u64::MAX) }
                .map_err(|error| fail(format!("wait for staging upload: {error}")))?;
            *in_flight = false;
            at += take;
        }
        Ok(())
    }

    /// Fills the whole device-local buffer with zeros on `stream`.
    ///
    /// # Errors
    ///
    /// Returns [`EngError::Backend`] for a failed Vulkan call.
    pub fn zero(&self, stream: &VulkanFrame) -> Result<(), EngError> {
        stream.fill_zero(self)
    }

    /// Copies the `source` range into the `destination` range on `stream`.
    ///
    /// # Errors
    ///
    /// Returns [`EngError::BadRequest`] for invalid or overlapping ranges, and
    /// [`EngError::Backend`] for a failed Vulkan call.
    pub fn copy_on(
        stream: &VulkanFrame,
        source: VulkanRange<'_>,
        destination: VulkanRange<'_>,
    ) -> Result<(), EngError> {
        stream.copy_range(source, destination)
    }

    /// Copies the `source` range into the `destination` range on the device.
    ///
    /// # Errors
    ///
    /// Returns [`EngError::BadRequest`] for empty ranges, for ranges of different sizes or of
    /// one buffer with shared bytes, and [`EngError::Backend`] for a failed Vulkan call.
    pub fn copy(
        context: &VulkanContext,
        source: VulkanRange<'_>,
        destination: VulkanRange<'_>,
    ) -> Result<(), EngError> {
        (source.bytes() > 0
            && source.bytes() == destination.bytes()
            && !source.overlaps(&destination))
        .then_some(())
        .ok_or_else(|| {
            EngError::BadRequest(
                "device copies need non-empty, equal and non-overlapping byte ranges".to_owned(),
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

    /// Checks that `bytes` bytes at `offset` lie inside the buffer.
    fn check_range(&self, offset: u64, bytes: usize, operation: &str) -> Result<(), EngError> {
        match offset.checked_add(bytes as u64) {
            Some(end) if end <= self.size => Ok(()),
            _ => Err(EngError::BadRequest(format!(
                "{operation} of {bytes} bytes at offset {offset} is outside the buffer of {} bytes",
                self.size
            ))),
        }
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

    fn context() -> VulkanContext {
        super::super::test_context()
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
        // The bounds are checked in a release build too.
        let outside = buffer.write(200, &[0u8; 100]);
        assert!(
            matches!(outside, Err(EngError::BadRequest(_))),
            "{outside:?}"
        );
        let outside = buffer.read(256, &mut [0u8; 1]);
        assert!(
            matches!(outside, Err(EngError::BadRequest(_))),
            "{outside:?}"
        );
        let empty = VulkanBuffer::new(
            &context,
            0,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            staging_properties(),
        );
        assert!(matches!(empty, Err(EngError::BadRequest(_))));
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
