//! The dense f32 matrix-vector product of the Vulkan tree.
//!
//! One invocation sums one row of the matrix, so the product is `rows` work items. Stage 0 keeps
//! this shape. A reduction across columns belongs to a later stage with a measured cost model.

use super::buffer::VulkanBuffer;
use super::command::submit_once;
use super::context::VulkanContext;
use super::pipeline::{DescriptorPool, PipelineId, record_dispatch, workgroups};
use super::shader::DENSE_MATVEC_F32;
use crate::EngError;

/// The operation name of every failure of this module, so a `Backend` error names its stage.
const OPERATION: &str = "vulkan dense_matvec";

/// The weight formats of the dense mat-vec.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VulkanDenseDtype {
    /// Row-major f32 weights.
    F32,
}

/// Builds the `Backend` failure of this module.
fn fail(message: impl Into<String>) -> EngError {
    EngError::Backend {
        operation: OPERATION,
        message: message.into(),
    }
}

/// The bytes of `count` f32 values, or `None` on overflow.
fn f32_bytes(count: usize) -> Option<u64> {
    count.checked_mul(4).map(|bytes| bytes as u64)
}

/// `y = w * x` for a row-major f32 matrix of `rows` by `cols` values.
///
/// The three buffers are device-local. The dispatch waits for the queue, so `y` holds the
/// product on return. Zero rows touch no buffer.
///
/// # Errors
///
/// Returns [`EngError::BadRequest`] for a size overflow or a buffer smaller than its part, and
/// [`EngError::Backend`] for a failed Vulkan call.
pub fn dense_matvec_f32(
    context: &VulkanContext,
    w: &VulkanBuffer,
    x: &VulkanBuffer,
    y: &VulkanBuffer,
    rows: usize,
    cols: usize,
) -> Result<(), EngError> {
    let w_bytes = rows
        .checked_mul(cols)
        .and_then(f32_bytes)
        .ok_or_else(|| EngError::BadRequest("the matrix size overflows".to_owned()))?;
    let x_bytes = f32_bytes(cols)
        .ok_or_else(|| EngError::BadRequest("the vector size overflows".to_owned()))?;
    let y_bytes = f32_bytes(rows)
        .ok_or_else(|| EngError::BadRequest("the output size overflows".to_owned()))?;
    check_sizes([
        ("w", w.size(), w_bytes),
        ("x", x.size(), x_bytes),
        ("y", y.size(), y_bytes),
    ])?;
    let row_count =
        u32::try_from(rows).map_err(|_| fail(format!("{rows} rows exceed the dispatch range")))?;
    let col_count = u32::try_from(cols)
        .map_err(|_| fail(format!("{cols} columns exceed the dispatch range")))?;
    match row_count {
        0 => Ok(()),
        _ => dispatch_matvec(context, w, x, y, row_count, col_count),
    }
}

/// Checks that every buffer holds at least the bytes of its part.
fn check_sizes(sizes: [(&str, u64, u64); 3]) -> Result<(), EngError> {
    sizes
        .iter()
        .find(|(_, have, need)| have < need)
        .map_or(Ok(()), |(name, have, need)| {
            Err(EngError::BadRequest(format!(
                "the {name} buffer holds {have} bytes, and the mat-vec needs {need}"
            )))
        })
}

/// Dispatches the product of `rows` by `cols` values.
fn dispatch_matvec(
    context: &VulkanContext,
    w: &VulkanBuffer,
    x: &VulkanBuffer,
    y: &VulkanBuffer,
    rows: u32,
    cols: u32,
) -> Result<(), EngError> {
    let pipeline = context.pipeline(PipelineId::DenseMatvecF32)?;
    let pool = DescriptorPool::new(context, 1, DENSE_MATVEC_F32.bindings)?;
    let set = pool.allocate(pipeline.set_layout(), &[w.handle(), x.handle(), y.handle()])?;
    let mut push = [0u8; 8];
    push[..4].copy_from_slice(&rows.to_le_bytes());
    push[4..].copy_from_slice(&cols.to_le_bytes());
    let groups = workgroups(rows, DENSE_MATVEC_F32.workgroup_size);
    submit_once(context, |command| {
        record_dispatch(command, pipeline, set, &push, groups);
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use ash::vk;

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
    fn dense_matvec_matches_the_host_product() {
        let context = context();
        // Neither dimension is a multiple of the workgroup size.
        let rows = 37;
        let cols = 129;
        let mut state = 0x2545_f491_4f6c_dd1du64;
        let mut next = move || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((state >> 33) as f32) / ((1u64 << 31) as f32) - 1.0
        };
        let w: Vec<f32> = (0..rows * cols).map(|_| next()).collect();
        let x: Vec<f32> = (0..cols).map(|_| next()).collect();
        let w_buffer = device_buffer(&context, rows * cols * 4);
        let x_buffer = device_buffer(&context, cols * 4);
        let y_buffer = device_buffer(&context, rows * 4);
        VulkanBuffer::upload(&context, &w_buffer, 0, &f32_bytes(&w)).expect("upload w");
        VulkanBuffer::upload(&context, &x_buffer, 0, &f32_bytes(&x)).expect("upload x");
        dense_matvec_f32(&context, &w_buffer, &x_buffer, &y_buffer, rows, cols).expect("mat-vec");
        let mut bytes = vec![0u8; rows * 4];
        VulkanBuffer::download(&context, &y_buffer, 0, &mut bytes).expect("download");
        let got = f32_values(&bytes);
        for (row, value) in got.iter().enumerate() {
            let want: f32 = w[row * cols..(row + 1) * cols]
                .iter()
                .zip(&x)
                .map(|(weight, input)| weight * input)
                .sum();
            assert!(
                (value - want).abs() <= 1e-4 * (1.0 + want.abs()),
                "row {row}: got {value}, want {want}"
            );
        }
    }

    #[test]
    #[ignore = "requires a Vulkan device (lavapipe or a GPU)"]
    fn dense_matvec_refuses_a_buffer_smaller_than_its_part() {
        let context = context();
        let w = device_buffer(&context, 16);
        let x = device_buffer(&context, 16);
        let y = device_buffer(&context, 16);
        let error = dense_matvec_f32(&context, &w, &x, &y, 2, 4).expect_err("w is too small");
        assert!(matches!(error, EngError::BadRequest(_)), "{error:?}");
    }
}
