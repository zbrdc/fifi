//! Tests of the Vulkan tree through the shared device contract.

// TODO(vulkan-latency-measures): no test measures the latency of a dispatch.
// TODO(vulkan-validation-layer-run): no run under the Khronos validation layer exists.

use std::marker::PhantomData;
use std::sync::Mutex;

use ash::vk;

use super::{
    VulkanBuffer, VulkanContext, VulkanDenseDtype, VulkanStream, VulkanUnsupported, lcg_values,
};
use crate::EngError;
use crate::family::step::rows::{Device, StepIo, Vulkan};
use crate::kernels::cpu_pool::CpuPool;
use crate::kernels::nvfp4_cpu::WaitPolicy;

fn context() -> VulkanContext {
    super::test_context()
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

/// The `count` values of `compute`, computed on the engine's CPU pool.
fn cpu_reference(count: usize, compute: impl Fn(usize) -> f32 + Sync) -> Vec<f32> {
    const CHUNK: usize = 64;
    let chunks: Vec<Mutex<Vec<f32>>> = (0..count.div_ceil(CHUNK))
        .map(|_| Mutex::new(Vec::new()))
        .collect();
    let pool = CpuPool::new(2, WaitPolicy::Park).expect("cpu pool");
    pool.run(chunks.len(), |index| {
        let start = index * CHUNK;
        let end = (start + CHUNK).min(count);
        *chunks[index].lock().expect("chunk") = (start..end).map(&compute).collect();
    });
    chunks
        .into_iter()
        .flat_map(|chunk| chunk.into_inner().expect("chunk"))
        .collect()
}

/// The step input of the contract tests. The weights of Stage 0 hold no tensor.
fn step_io<'a>(
    context: &'a VulkanContext,
    stream: &'a VulkanStream,
    weights: &'a VulkanUnsupported<'static>,
    scratch: &'a VulkanBuffer,
) -> StepIo<'a, Vulkan> {
    StepIo {
        family: "test",
        ctx: context,
        stream,
        weights,
        derived: None,
        product_q8: scratch,
        fixup: scratch,
        exact: false,
    }
}

fn assert_row_add_parity(context: &VulkanContext) {
    let stream = VulkanStream::new(context);
    let weights = VulkanUnsupported(PhantomData);
    let len = 1000;
    let x = lcg_values(len, 1);
    let y = lcg_values(len, 2);
    let x_buffer = device_buffer(context, len * 4);
    let y_buffer = device_buffer(context, len * 4);
    // The output buffer is larger than the row, so the row is one range of it.
    let out_buffer = device_buffer(context, len * 4 + 64);
    let scratch = device_buffer(context, 4);
    VulkanBuffer::upload(context, &x_buffer, 0, &f32_bytes(&x)).expect("upload x");
    VulkanBuffer::upload(context, &y_buffer, 0, &f32_bytes(&y)).expect("upload y");
    Vulkan::zero_buffer(&out_buffer, &stream).expect("zero");
    let io = step_io(context, &stream, &weights, &scratch);
    let out = Vulkan::buffer_range(&out_buffer, 0, len * 4).expect("out range");
    let x_range = Vulkan::buffer_range(&x_buffer, 0, len * 4).expect("x range");
    let y_range = Vulkan::buffer_range(&y_buffer, 0, len * 4).expect("y range");
    Vulkan::row_add(&io, out, x_range, y_range, len).expect("row add");
    let mut bytes = vec![0u8; len * 4 + 64];
    VulkanBuffer::download(context, &out_buffer, 0, &mut bytes).expect("download");
    let expected = cpu_reference(len, |index| x[index] + y[index]);
    assert_eq!(f32_values(&bytes[..len * 4]), expected);
    assert!(
        f32_values(&bytes[len * 4..])
            .iter()
            .all(|value| *value == 0.0)
    );
}

fn assert_copy_sub_range_parity(context: &VulkanContext) {
    let stream = VulkanStream::new(context);
    let values: Vec<f32> = (0..8).map(|index| index as f32 + 0.5).collect();
    let source = device_buffer(context, 32);
    let destination = device_buffer(context, 64);
    VulkanBuffer::upload(context, &source, 0, &f32_bytes(&values)).expect("upload");
    Vulkan::zero_buffer(&destination, &stream).expect("zero");
    let whole = Vulkan::buffer_range(&source, 0, 32).expect("source range");
    let part = Vulkan::range_slice(whole, 8, 16).expect("sub range");
    let target = Vulkan::buffer_range(&destination, 32, 16).expect("target range");
    assert_eq!(Vulkan::range_bytes(part), 16);
    Vulkan::copy_device(context, &stream, part, target).expect("copy");
    let mut bytes = vec![0u8; 64];
    VulkanBuffer::download(context, &destination, 0, &mut bytes).expect("download");
    let got = f32_values(&bytes);
    assert_eq!(&got[8..12], &values[2..6]);
    assert!(got[..8].iter().chain(&got[12..]).all(|value| *value == 0.0));
    let other = Vulkan::buffer_range(&destination, 40, 16).expect("target range");
    let overlapping = Vulkan::copy_device(context, &stream, target, other);
    assert!(matches!(overlapping, Err(EngError::BadRequest(_))));
    assert!(Vulkan::buffer_range(&source, 24, 16).is_err());
}

fn assert_dense_matvec_parity(context: &VulkanContext) {
    let stream = VulkanStream::new(context);
    let rows = 37;
    let cols = 129;
    let w = lcg_values(rows * cols, 3);
    let x = lcg_values(cols, 4);
    let w_buffer = device_buffer(context, rows * cols * 4);
    let x_buffer = device_buffer(context, cols * 4);
    let y_buffer = device_buffer(context, rows * 4);
    VulkanBuffer::upload(context, &w_buffer, 0, &f32_bytes(&w)).expect("upload w");
    VulkanBuffer::upload(context, &x_buffer, 0, &f32_bytes(&x)).expect("upload x");
    Vulkan::dense_matvec_row(
        context,
        &stream,
        VulkanDenseDtype::F32,
        rows,
        cols,
        Vulkan::buffer_range(&w_buffer, 0, rows * cols * 4).expect("w range"),
        Vulkan::buffer_range(&x_buffer, 0, cols * 4).expect("x range"),
        Vulkan::buffer_range(&y_buffer, 0, rows * 4).expect("y range"),
    )
    .expect("mat-vec");
    let mut bytes = vec![0u8; rows * 4];
    VulkanBuffer::download(context, &y_buffer, 0, &mut bytes).expect("download");
    let expected = cpu_reference(rows, |row| {
        w[row * cols..(row + 1) * cols]
            .iter()
            .zip(&x)
            .map(|(weight, input)| weight * input)
            .sum()
    });
    for (row, (got, want)) in f32_values(&bytes).iter().zip(&expected).enumerate() {
        assert!(
            (got - want).abs() <= 1e-4 * (1.0 + want.abs()),
            "row {row}: got {got}, want {want}"
        );
    }
}

#[test]
#[ignore = "requires a Vulkan device (lavapipe or a GPU)"]
fn row_add_through_the_contract_matches_the_cpu_pool() {
    assert_row_add_parity(&context());
}

#[test]
#[ignore = "requires a Vulkan device (lavapipe or a GPU)"]
fn a_copy_of_a_sub_range_through_the_contract_matches_the_host() {
    assert_copy_sub_range_parity(&context());
}

#[test]
#[ignore = "requires a Vulkan device (lavapipe or a GPU)"]
fn dense_matvec_through_the_contract_matches_the_cpu_pool() {
    assert_dense_matvec_parity(&context());
}

#[test]
#[ignore = "requires a Vulkan device (lavapipe or a GPU)"]
fn all_available_vulkan_devices_pass_stage0_parity() {
    let devices = VulkanContext::enumerate_devices().expect("enumerate vulkan devices");
    assert!(
        !devices.is_empty(),
        "expected at least one Vulkan 1.3 device"
    );
    for (index, name) in devices {
        let ctx = VulkanContext::open_index(index)
            .unwrap_or_else(|error| panic!("open [{index}] {name:?}: {error:?}"));
        eprintln!("[vulkan] [{index}] {}", ctx.capabilities().summary());
        assert!(
            ctx.capabilities().device_local_heap_bytes > 0,
            "{name}: expected non-zero device_local_heap_bytes"
        );
        assert!(
            ctx.capabilities().host_visible_heap_bytes > 0,
            "{name}: expected non-zero host_visible_heap_bytes"
        );
        assert_copy_sub_range_parity(&ctx);
        assert_row_add_parity(&ctx);
        assert_dense_matvec_parity(&ctx);
    }
}

#[test]
fn an_operation_of_a_later_stage_is_refused_by_name() {
    let weights = VulkanUnsupported(PhantomData);
    let error = Vulkan::native(&weights, "test", "attn_q").expect_err("refused");
    match error {
        EngError::Backend { operation, .. } => assert_eq!(operation, "native"),
        other => panic!("unexpected error: {other:?}"),
    }
}
