//! Reusable command buffer and descriptor pool for batched Vulkan compute dispatches.
//!
//! A [`VulkanFrame`] keeps one command pool, one primary command buffer, one fence, and one
//! descriptor pool. Between [`VulkanFrame::begin`] and [`VulkanFrame::finish`], calls append
//! work and global memory barriers without waiting. Outside a recording window, each call runs
//! as a one-shot submission and waits for completion.
//!
//! A frame must not outlive its [`VulkanContext`].

use std::cell::RefCell;

use ash::vk;

use super::buffer::VulkanBuffer;
use super::command::{record_fill_zero, record_transfer_to_compute};
use super::context::VulkanContext;
use super::device::VulkanRange;
use super::pipeline::{PipelineId, record_dispatch};
use crate::EngError;

/// Operation name attached to [`EngError::Backend`] failures in this module.
const OPERATION: &str = "vulkan frame";

/// Maximum descriptor sets allocated before the frame flushes and resets its pool.
const MAX_DESCRIPTOR_SETS: u32 = 2048;

/// Maximum storage buffer descriptors allocated before the frame flushes and resets its pool.
const MAX_DESCRIPTORS: u32 = 16_384;

/// Maximum dispatches batched into one submission before flushing to stay below driver watchdog
/// timeouts.
const MAX_DISPATCHES_PER_SUBMIT: u32 = 16;

/// Builds the backend error for this module.
fn fail(message: impl Into<String>) -> EngError {
    EngError::Backend {
        operation: OPERATION,
        message: message.into(),
    }
}

struct FrameState {
    pool: vk::CommandPool,
    command: vk::CommandBuffer,
    fence: vk::Fence,
    desc_pool: vk::DescriptorPool,
    sets_used: u32,
    descriptors_used: u32,
    recording: bool,
    needs_barrier: bool,
}

/// Reusable queue submission handle carrying a command buffer, fence, and descriptor pool.
pub struct VulkanFrame {
    device: ash::Device,
    queue: vk::Queue,
    queue_family: u32,
    dummy: VulkanBuffer,
    state: RefCell<FrameState>,
}

impl VulkanFrame {
    /// Allocates a reusable command buffer, fence, descriptor pool, and zeroed dummy buffer.
    ///
    /// # Errors
    ///
    /// Returns [`EngError::Backend`] for a failed Vulkan call.
    pub fn new(context: &VulkanContext) -> Result<Self, EngError> {
        let device = context.device().clone();
        let queue = context.queue();
        let queue_family = context.queue_family();
        let dummy = VulkanBuffer::device_local(context, 64)?;

        let pool_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(queue_family)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        // SAFETY: the device is valid, and the create info outlives the call.
        let pool = unsafe { device.create_command_pool(&pool_info, None) }
            .map_err(|error| fail(format!("create command pool: {error}")))?;

        let alloc_info = vk::CommandBufferAllocateInfo::default()
            .command_pool(pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        // SAFETY: the pool is valid.
        let command = match unsafe { device.allocate_command_buffers(&alloc_info) } {
            Ok(list) => match list.into_iter().next() {
                Some(cmd) => cmd,
                None => {
                    // SAFETY: pool is valid and no command buffer is executing.
                    unsafe { device.destroy_command_pool(pool, None) };
                    return Err(fail("device allocated no command buffer"));
                }
            },
            Err(error) => {
                // SAFETY: pool is valid and no command buffer is executing.
                unsafe { device.destroy_command_pool(pool, None) };
                return Err(fail(format!("allocate command buffer: {error}")));
            }
        };

        // SAFETY: the device is valid.
        let fence = match unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None) } {
            Ok(fence) => fence,
            Err(error) => {
                // SAFETY: pool is valid and no command buffer is executing.
                unsafe { device.destroy_command_pool(pool, None) };
                return Err(fail(format!("create fence: {error}")));
            }
        };

        let sizes = [vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(MAX_DESCRIPTORS)];
        let desc_info = vk::DescriptorPoolCreateInfo::default()
            .max_sets(MAX_DESCRIPTOR_SETS)
            .pool_sizes(&sizes);
        // SAFETY: the device is valid, and `sizes` outlives the call.
        let desc_pool = match unsafe { device.create_descriptor_pool(&desc_info, None) } {
            Ok(dp) => dp,
            Err(error) => {
                // SAFETY: handles are valid and unused.
                unsafe {
                    device.destroy_fence(fence, None);
                    device.destroy_command_pool(pool, None);
                }
                return Err(fail(format!("create descriptor pool: {error}")));
            }
        };

        let frame = Self {
            device,
            queue,
            queue_family,
            dummy,
            state: RefCell::new(FrameState {
                pool,
                command,
                fence,
                desc_pool,
                sets_used: 0,
                descriptors_used: 0,
                recording: false,
                needs_barrier: false,
            }),
        };
        frame.fill_zero(&frame.dummy)?;
        Ok(frame)
    }

    /// Returns the queue handle.
    pub fn queue(&self) -> vk::Queue {
        self.queue
    }

    /// Returns the queue family index.
    pub fn queue_family(&self) -> u32 {
        self.queue_family
    }

    /// Returns a zeroed device-local range bound in place of unused optional SSBO slots.
    pub fn dummy_range(&self) -> VulkanRange<'_> {
        VulkanRange::whole(&self.dummy)
    }

    /// Opens a batched recording window on the frame command buffer.
    ///
    /// # Errors
    ///
    /// Returns [`EngError::BadRequest`] for an already-open window, or [`EngError::Backend`] on
    /// driver failure.
    pub fn begin(&self) -> Result<(), EngError> {
        let mut state = self.state.borrow_mut();
        if state.recording {
            return Err(EngError::BadRequest(
                "VulkanFrame::begin called while recording".to_owned(),
            ));
        }
        self.begin_locked(&mut state)
    }

    /// Ends the recording window, submits accumulated work, and waits on the frame fence.
    ///
    /// # Errors
    ///
    /// Returns [`EngError::Backend`] for a failed Vulkan call.
    pub fn finish(&self) -> Result<(), EngError> {
        let mut state = self.state.borrow_mut();
        if !state.recording {
            return Ok(());
        }
        self.finish_locked(&mut state)
    }

    /// Records a compute dispatch into the frame. Submits immediately outside `begin`/`finish`.
    ///
    /// # Errors
    ///
    /// Returns [`EngError::BadRequest`] for invalid binding counts, or [`EngError::Backend`] on
    /// driver errors.
    pub fn dispatch(
        &self,
        context: &VulkanContext,
        id: PipelineId,
        bindings: &[VulkanRange<'_>],
        push: &[u8],
        groups: [u32; 3],
    ) -> Result<(), EngError> {
        let desc_count = u32::try_from(bindings.len())
            .map_err(|_| EngError::BadRequest("descriptor count overflows u32".to_owned()))?;
        if desc_count > MAX_DESCRIPTORS {
            return Err(EngError::BadRequest(format!(
                "dispatch needs {desc_count} descriptors above pool limit {MAX_DESCRIPTORS}"
            )));
        }
        let pipeline = context.pipeline(id)?;
        let mut state = self.state.borrow_mut();
        let one_shot = !state.recording;
        if one_shot {
            self.begin_locked(&mut state)?;
        } else if state.sets_used >= MAX_DISPATCHES_PER_SUBMIT
            || state.sets_used >= MAX_DESCRIPTOR_SETS
            || state.descriptors_used.saturating_add(desc_count) > MAX_DESCRIPTORS
        {
            self.finish_locked(&mut state)?;
            self.begin_locked(&mut state)?;
        }

        let result = (|| {
            let layouts = [pipeline.set_layout()];
            let alloc = vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(state.desc_pool)
                .set_layouts(&layouts);
            // SAFETY: descriptor pool is valid and capacity was checked above.
            let set = unsafe { self.device.allocate_descriptor_sets(&alloc) }
                .map_err(|error| fail(format!("allocate descriptor set: {error}")))?
                .into_iter()
                .next()
                .ok_or_else(|| fail("device allocated no descriptor set"))?;
            state.sets_used += 1;
            state.descriptors_used += desc_count;

            let infos: Vec<[vk::DescriptorBufferInfo; 1]> = bindings
                .iter()
                .map(|range| {
                    [vk::DescriptorBufferInfo::default()
                        .buffer(range.buffer())
                        .offset(range.offset())
                        .range(range.bytes() as u64)]
                })
                .collect();
            let writes: Vec<vk::WriteDescriptorSet<'_>> = infos
                .iter()
                .enumerate()
                .map(|(binding, info)| {
                    vk::WriteDescriptorSet::default()
                        .dst_set(set)
                        .dst_binding(binding as u32)
                        .descriptor_count(1)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .buffer_info(info)
                })
                .collect();
            // SAFETY: writes and infos outlive the call, and `set` belongs to `desc_pool`.
            unsafe { self.device.update_descriptor_sets(&writes, &[]) };

            if state.needs_barrier {
                self.record_full_barrier(state.command);
            }
            record_dispatch(state.command, pipeline, set, push, groups);
            state.needs_barrier = true;
            Ok(())
        })();

        if one_shot {
            let finish = self.finish_locked(&mut state);
            result?;
            finish
        } else {
            result
        }
    }

    /// Records a whole-buffer zero fill. Submits immediately outside `begin`/`finish`.
    ///
    /// # Errors
    ///
    /// Returns [`EngError::Backend`] for a failed Vulkan call.
    pub fn fill_zero(&self, buffer: &VulkanBuffer) -> Result<(), EngError> {
        let mut state = self.state.borrow_mut();
        let one_shot = !state.recording;
        if one_shot {
            self.begin_locked(&mut state)?;
        }
        if state.needs_barrier {
            self.record_full_barrier(state.command);
        }
        record_fill_zero(&self.device, state.command, buffer.handle());
        record_transfer_to_compute(&self.device, state.command, buffer.handle());
        state.needs_barrier = true;
        if one_shot {
            self.finish_locked(&mut state)
        } else {
            Ok(())
        }
    }

    /// Records a device-to-device copy between disjoint ranges. Submits immediately outside
    /// `begin`/`finish`.
    ///
    /// # Errors
    ///
    /// Returns [`EngError::BadRequest`] for invalid ranges, or [`EngError::Backend`] on failure.
    pub fn copy_range(
        &self,
        source: VulkanRange<'_>,
        destination: VulkanRange<'_>,
    ) -> Result<(), EngError> {
        if source.bytes() == 0
            || source.bytes() != destination.bytes()
            || source.overlaps(&destination)
        {
            return Err(EngError::BadRequest(
                "device copies need non-empty, equal and non-overlapping byte ranges".to_owned(),
            ));
        }
        let region = [vk::BufferCopy::default()
            .src_offset(source.offset())
            .dst_offset(destination.offset())
            .size(source.bytes() as u64)];
        let mut state = self.state.borrow_mut();
        let one_shot = !state.recording;
        if one_shot {
            self.begin_locked(&mut state)?;
        }
        if state.needs_barrier {
            self.record_full_barrier(state.command);
        }
        // SAFETY: command buffer is recording, buffers are valid, and ranges are disjoint.
        unsafe {
            self.device.cmd_copy_buffer(
                state.command,
                source.buffer(),
                destination.buffer(),
                &region,
            )
        };
        state.needs_barrier = true;
        if one_shot {
            self.finish_locked(&mut state)
        } else {
            Ok(())
        }
    }

    fn begin_locked(&self, state: &mut FrameState) -> Result<(), EngError> {
        // SAFETY: the previous submission finished before returning from `finish_locked`.
        unsafe {
            self.device
                .reset_command_buffer(state.command, vk::CommandBufferResetFlags::empty())
        }
        .map_err(|error| fail(format!("reset command buffer: {error}")))?;
        let begin = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        // SAFETY: command buffer is idle and freshly reset.
        unsafe { self.device.begin_command_buffer(state.command, &begin) }
            .map_err(|error| fail(format!("begin command buffer: {error}")))?;
        state.recording = true;
        state.needs_barrier = false;
        Ok(())
    }

    fn finish_locked(&self, state: &mut FrameState) -> Result<(), EngError> {
        state.recording = false;
        state.needs_barrier = false;
        let reset_pool = |state: &mut FrameState| {
            // SAFETY: callers run this only after fence completion or before GPU submission.
            unsafe {
                let _ = self
                    .device
                    .reset_descriptor_pool(state.desc_pool, vk::DescriptorPoolResetFlags::empty());
            }
            state.sets_used = 0;
            state.descriptors_used = 0;
        };
        // SAFETY: command buffer is recording.
        if let Err(error) = unsafe { self.device.end_command_buffer(state.command) } {
            reset_pool(state);
            return Err(fail(format!("end command buffer: {error}")));
        }
        // SAFETY: fence is idle.
        if let Err(error) = unsafe { self.device.reset_fences(&[state.fence]) } {
            reset_pool(state);
            return Err(fail(format!("reset fence: {error}")));
        }
        let commands = [state.command];
        let submit = vk::SubmitInfo::default().command_buffers(&commands);
        // SAFETY: command buffer is executable and fence is unsignaled.
        let submitted = unsafe { self.device.queue_submit(self.queue, &[submit], state.fence) }
            .map_err(|error| fail(format!("submit command buffer: {error}")));
        let waited = submitted.and_then(|()| {
            // SAFETY: fence belongs to the submission above.
            unsafe { self.device.wait_for_fences(&[state.fence], true, u64::MAX) }
                .map_err(|error| fail(format!("wait for submission: {error}")))
        });
        if waited.is_ok() {
            reset_pool(state);
        }
        waited
    }

    fn record_full_barrier(&self, command: vk::CommandBuffer) {
        let barrier = vk::MemoryBarrier::default()
            .src_access_mask(
                vk::AccessFlags::SHADER_WRITE
                    | vk::AccessFlags::TRANSFER_WRITE
                    | vk::AccessFlags::MEMORY_WRITE,
            )
            .dst_access_mask(
                vk::AccessFlags::SHADER_READ
                    | vk::AccessFlags::SHADER_WRITE
                    | vk::AccessFlags::TRANSFER_READ
                    | vk::AccessFlags::TRANSFER_WRITE,
            );
        // SAFETY: command buffer is recording.
        unsafe {
            self.device.cmd_pipeline_barrier(
                command,
                vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[barrier],
                &[],
                &[],
            );
        }
    }
}

impl Drop for VulkanFrame {
    fn drop(&mut self) {
        let state = self.state.get_mut();
        if state.recording {
            // SAFETY: drain queue on panic unwind before destroying pool objects.
            unsafe {
                let _ = self.device.queue_wait_idle(self.queue);
            }
        }
        // SAFETY: no submission uses these handles.
        unsafe {
            self.device.destroy_fence(state.fence, None);
            self.device.destroy_descriptor_pool(state.desc_pool, None);
            self.device.destroy_command_pool(state.pool, None);
        }
    }
}
