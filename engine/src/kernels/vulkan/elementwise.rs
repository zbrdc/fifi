//! The first device operation of the Vulkan tree: `out = x + y` over f32 rows.

use super::command::submit_once;
use super::context::VulkanContext;
use super::device::{VulkanRange, check_bindings};
use super::pipeline::{DescriptorPool, PipelineId, record_dispatch, workgroups};
use super::shader::ROW_ADD_F32;
use crate::EngError;

/// The operation name of every failure of this module, so a `Backend` error names its stage.
const OPERATION: &str = "vulkan row_add";

/// Builds the `Backend` failure of this module.
fn fail(message: impl Into<String>) -> EngError {
    EngError::Backend {
        operation: OPERATION,
        message: message.into(),
    }
}

/// Adds the first `len` f32 values of the ranges `x` and `y` into the range `out` on the device.
///
/// The ranges are device-local. The dispatch waits for the queue, so `out` holds the sum on
/// return. A `len` of zero touches no buffer.
///
/// # Errors
///
/// Returns [`EngError::BadRequest`] for a range that does not bind `len` values, and
/// [`EngError::Backend`] for a failed Vulkan call or for a `len` above the dispatch range.
pub fn row_add_f32(
    context: &VulkanContext,
    x: VulkanRange<'_>,
    y: VulkanRange<'_>,
    out: VulkanRange<'_>,
    len: usize,
) -> Result<(), EngError> {
    let count =
        u32::try_from(len).map_err(|_| fail(format!("{len} values exceed the dispatch range")))?;
    match count {
        0 => Ok(()),
        _ => {
            let bytes = len
                .checked_mul(4)
                .map(|bytes| bytes as u64)
                .ok_or_else(|| {
                    EngError::BadRequest("the byte count of the row overflows".to_owned())
                })?;
            check_bindings(
                context,
                [("x", x, bytes), ("y", y, bytes), ("out", out, bytes)],
            )?;
            dispatch_row_add(context, x, y, out, count)
        }
    }
}

/// Dispatches the addition of `count` values.
fn dispatch_row_add(
    context: &VulkanContext,
    x: VulkanRange<'_>,
    y: VulkanRange<'_>,
    out: VulkanRange<'_>,
    count: u32,
) -> Result<(), EngError> {
    let pipeline = context.pipeline(PipelineId::RowAddF32)?;
    let pool = DescriptorPool::new(context, 1, ROW_ADD_F32.bindings)?;
    let set = pool.allocate(pipeline.set_layout(), &[x, y, out])?;
    let push = count.to_le_bytes();
    let groups = workgroups(count, ROW_ADD_F32.workgroup_size);
    submit_once(context, |command| {
        record_dispatch(command, pipeline, set, &push, groups);
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use ash::vk;

    use super::super::buffer::VulkanBuffer;
    use super::*;

    /// The name that the Mesa software rasterizer reports.
    const LAVAPIPE: &str = "llvmpipe";

    fn context() -> VulkanContext {
        VulkanContext::new(Some(LAVAPIPE)).expect("lavapipe context")
    }

    /// A device-local buffer of `bytes` bytes for storage and transfers.
    fn device_buffer(context: &VulkanContext, bytes: usize) -> VulkanBuffer {
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST;
        VulkanBuffer::new(
            context,
            bytes as u64,
            usage,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        )
        .expect("device buffer")
    }

    /// The little-endian bytes of `values`.
    fn f32_bytes(values: &[f32]) -> Vec<u8> {
        values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect()
    }

    /// The f32 values of `bytes`.
    fn f32_values(bytes: &[u8]) -> Vec<f32> {
        let (chunks, _) = bytes.as_chunks::<4>();
        chunks
            .iter()
            .map(|chunk| f32::from_le_bytes(*chunk))
            .collect()
    }

    #[test]
    #[ignore = "requires a Vulkan device (lavapipe or a GPU)"]
    fn row_add_matches_the_host_sum() {
        let context = context();
        // The length is not a multiple of the workgroup size, so the tail runs too.
        let len = 1000;
        let x: Vec<f32> = (0..len).map(|index| index as f32 * 0.25 - 100.0).collect();
        let y: Vec<f32> = (0..len).map(|index| 3.5 - index as f32 * 0.125).collect();
        let x_buffer = device_buffer(&context, len * 4);
        let y_buffer = device_buffer(&context, len * 4);
        let out_buffer = device_buffer(&context, len * 4);
        VulkanBuffer::upload(&context, &x_buffer, 0, &f32_bytes(&x)).expect("upload x");
        VulkanBuffer::upload(&context, &y_buffer, 0, &f32_bytes(&y)).expect("upload y");
        row_add_f32(
            &context,
            VulkanRange::whole(&x_buffer),
            VulkanRange::whole(&y_buffer),
            VulkanRange::whole(&out_buffer),
            len,
        )
        .expect("row add");
        let mut bytes = vec![0u8; len * 4];
        VulkanBuffer::download(&context, &out_buffer, 0, &mut bytes).expect("download");
        let expected: Vec<f32> = x.iter().zip(&y).map(|(left, right)| left + right).collect();
        assert_eq!(f32_values(&bytes), expected);
    }

    #[test]
    #[ignore = "requires a Vulkan device (lavapipe or a GPU)"]
    fn row_add_of_zero_values_touches_no_buffer() {
        let context = context();
        let buffer = device_buffer(&context, 4);
        let range = VulkanRange::whole(&buffer);
        row_add_f32(&context, range, range, range, 0).expect("row add");
    }
}
