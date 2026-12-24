//! One-shot command submission and the buffer barriers that order copies against compute work.
//!
//! Stage 0 gives every submission its own transient command pool, records one primary command
//! buffer, submits it, and waits for its fence. The pool and the fence go away after the wait.

use ash::vk;

use super::context::VulkanContext;
use crate::EngError;

/// The operation name of every failure of this module, so a `Backend` error names its stage.
const OPERATION: &str = "vulkan command";

/// Builds the `Backend` failure of this module.
fn fail(message: impl Into<String>) -> EngError {
    EngError::Backend {
        operation: OPERATION,
        message: message.into(),
    }
}

/// Records `record` into a one-shot primary command buffer, submits it, and waits for the queue.
///
/// # Errors
///
/// Returns [`EngError::Backend`] for a failed Vulkan call. The submission of a command buffer
/// that `record` did not finish stays undone.
pub fn submit_once(
    context: &VulkanContext,
    record: impl FnOnce(vk::CommandBuffer) -> Result<(), EngError>,
) -> Result<(), EngError> {
    submit_once_on(
        context.device(),
        context.queue_family(),
        context.queue(),
        record,
    )
}

/// Records `record` into a one-shot primary command buffer of `queue_family`, submits it to
/// `queue`, and waits for its fence.
///
/// # Errors
///
/// Returns [`EngError::Backend`] for a failed Vulkan call. The submission of a command buffer
/// that `record` did not finish stays undone.
pub fn submit_once_on(
    device: &ash::Device,
    queue_family: u32,
    queue: vk::Queue,
    record: impl FnOnce(vk::CommandBuffer) -> Result<(), EngError>,
) -> Result<(), EngError> {
    let pool_info = vk::CommandPoolCreateInfo::default()
        .queue_family_index(queue_family)
        .flags(vk::CommandPoolCreateFlags::TRANSIENT);
    // SAFETY: the device is valid, and the create info outlives the call.
    let pool = unsafe { device.create_command_pool(&pool_info, None) }
        .map_err(|error| fail(format!("create the command pool: {error}")))?;
    let result = record_and_wait(device, queue, pool, record);
    // SAFETY: the submission has completed, and no command buffer of the pool is in use.
    unsafe { device.destroy_command_pool(pool, None) };
    result
}

/// Records, submits, and waits for one command buffer of `pool`.
fn record_and_wait(
    device: &ash::Device,
    queue: vk::Queue,
    pool: vk::CommandPool,
    record: impl FnOnce(vk::CommandBuffer) -> Result<(), EngError>,
) -> Result<(), EngError> {
    let allocate = vk::CommandBufferAllocateInfo::default()
        .command_pool(pool)
        .level(vk::CommandBufferLevel::PRIMARY)
        .command_buffer_count(1);
    // SAFETY: the pool is valid.
    let command = unsafe { device.allocate_command_buffers(&allocate) }
        .map_err(|error| fail(format!("allocate the command buffer: {error}")))?
        .into_iter()
        .next()
        .ok_or_else(|| fail("the device allocated no command buffer"))?;
    let begin =
        vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
    // SAFETY: the command buffer is not in use.
    unsafe { device.begin_command_buffer(command, &begin) }
        .map_err(|error| fail(format!("begin the command buffer: {error}")))?;
    record(command)?;
    // SAFETY: the command buffer is recording.
    unsafe { device.end_command_buffer(command) }
        .map_err(|error| fail(format!("end the command buffer: {error}")))?;
    // SAFETY: the fence is new and unsignaled.
    let fence = unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None) }
        .map_err(|error| fail(format!("create the fence: {error}")))?;
    let commands = [command];
    let submit = vk::SubmitInfo::default().command_buffers(&commands);
    // SAFETY: the command buffer is executable, and the fence is valid.
    let submitted = unsafe { device.queue_submit(queue, &[submit], fence) }
        .map_err(|error| fail(format!("submit the command buffer: {error}")));
    let waited = submitted.and_then(|()| {
        // SAFETY: the fence belongs to the submission above.
        unsafe { device.wait_for_fences(&[fence], true, u64::MAX) }
            .map_err(|error| fail(format!("wait for the submission: {error}")))
    });
    // SAFETY: the queue has finished the submission.
    unsafe { device.destroy_fence(fence, None) };
    waited
}

/// Records the barrier that makes the transfer writes of `buffer` visible to compute work.
pub fn record_transfer_to_compute(
    device: &ash::Device,
    command: vk::CommandBuffer,
    buffer: vk::Buffer,
) {
    let barrier = vk::BufferMemoryBarrier::default()
        .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
        .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .buffer(buffer)
        .offset(0)
        .size(vk::WHOLE_SIZE);
    // SAFETY: the command buffer is recording, and the buffer is valid.
    unsafe {
        device.cmd_pipeline_barrier(
            command,
            vk::PipelineStageFlags::TRANSFER,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::DependencyFlags::empty(),
            &[],
            &[barrier],
            &[],
        );
    }
}

/// Records the barrier that makes the compute writes of `buffer` visible to a transfer read.
pub fn record_compute_to_transfer(
    device: &ash::Device,
    command: vk::CommandBuffer,
    buffer: vk::Buffer,
) {
    let barrier = vk::BufferMemoryBarrier::default()
        .src_access_mask(vk::AccessFlags::SHADER_WRITE)
        .dst_access_mask(vk::AccessFlags::TRANSFER_READ)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .buffer(buffer)
        .offset(0)
        .size(vk::WHOLE_SIZE);
    // SAFETY: the command buffer is recording, and the buffer is valid.
    unsafe {
        device.cmd_pipeline_barrier(
            command,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::PipelineStageFlags::TRANSFER,
            vk::DependencyFlags::empty(),
            &[],
            &[barrier],
            &[],
        );
    }
}

/// Records the fill of the whole `buffer` with zeros. The buffer needs transfer destination
/// usage.
pub fn record_fill_zero(device: &ash::Device, command: vk::CommandBuffer, buffer: vk::Buffer) {
    // SAFETY: the command buffer is recording, and the buffer is valid.
    unsafe { device.cmd_fill_buffer(command, buffer, 0, vk::WHOLE_SIZE, 0) };
}
