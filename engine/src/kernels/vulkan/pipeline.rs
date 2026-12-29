//! Compute pipelines and their descriptor sets.
//!
//! A [`ComputePipeline`] owns the shader module, the descriptor set layout, the pipeline layout,
//! the pipeline, and the pipeline cache that created it. A pipeline must not outlive its context.

use std::io::Cursor;

use ash::vk;

use super::context::VulkanContext;
use super::device::VulkanRange;
use super::shader::{
    ATTN_DECODE_GQA, ATTN_DECODE_GQA_MERGE_W32, ATTN_DECODE_GQA_SPLIT_W32, ATTN_DECODE_GQA_W32,
    ATTN_PREFILL_GQA_W32, ATTN_PREP_ROPE, DENSE_MATVEC_F32, MATVEC_Q4_K, MATVEC_Q4_K_1,
    MATVEC_Q4_K_MM_W32, MATVEC_Q4_K_W32, MATVEC_Q6_K, MATVEC_Q6_K_1, MATVEC_Q6_K_MM_W32,
    MATVEC_Q6_K_W32, MATVEC_Q8_0, MATVEC_Q8_0_1, MATVEC_Q8_0_MM_W32, MATVEC_Q8_0_W32, RMS_NORM_F32,
    ROW_ADD_F32, SWIGLU_F32, Shader,
};
use crate::EngError;

/// The operation name of every failure of this module, so a `Backend` error names its stage.
const OPERATION: &str = "vulkan pipeline";

/// Builds the `Backend` failure of this module.
fn fail(message: impl Into<String>) -> EngError {
    EngError::Backend {
        operation: OPERATION,
        message: message.into(),
    }
}

/// One compute pipeline with the layout and the cache that created it.
pub struct ComputePipeline {
    device: ash::Device,
    module: vk::ShaderModule,
    set_layout: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    cache: vk::PipelineCache,
    // The number of storage buffer bindings of `set_layout`.
    bindings: u32,
}

impl ComputePipeline {
    /// Builds the pipeline of `shader`. An empty `cache_data` starts an empty pipeline cache.
    /// Vulkan accepts non-empty data only for a device and driver that produced it.
    ///
    /// # Errors
    ///
    /// Returns [`EngError::Backend`] for a malformed shader module or for a failed Vulkan call.
    pub fn new(
        context: &VulkanContext,
        shader: &Shader,
        cache_data: &[u8],
    ) -> Result<Self, EngError> {
        let mut pipeline = Self {
            device: context.device().clone(),
            module: vk::ShaderModule::null(),
            set_layout: vk::DescriptorSetLayout::null(),
            layout: vk::PipelineLayout::null(),
            pipeline: vk::Pipeline::null(),
            cache: vk::PipelineCache::null(),
            bindings: shader.bindings,
        };
        let words = ash::util::read_spv(&mut Cursor::new(shader.spirv))
            .map_err(|error| fail(format!("read the shader module: {error}")))?;
        // SAFETY: the device is valid, and the words outlive the call.
        pipeline.module = unsafe {
            pipeline
                .device
                .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)
        }
        .map_err(|error| fail(format!("create the shader module: {error}")))?;
        let bindings: Vec<vk::DescriptorSetLayoutBinding> = (0..shader.bindings)
            .map(|binding| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(binding)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
            })
            .collect();
        // SAFETY: the bindings outlive the call.
        pipeline.set_layout = unsafe {
            pipeline.device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                None,
            )
        }
        .map_err(|error| fail(format!("create the descriptor set layout: {error}")))?;
        let ranges = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .offset(0)
            .size(shader.push_constant_bytes)];
        // SAFETY: the ranges outlive the call.
        pipeline.layout = unsafe {
            pipeline.device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&[pipeline.set_layout])
                    .push_constant_ranges(&ranges),
                None,
            )
        }
        .map_err(|error| fail(format!("create the pipeline layout: {error}")))?;
        // SAFETY: `cache_data` outlives the call.
        pipeline.cache = unsafe {
            pipeline.device.create_pipeline_cache(
                &vk::PipelineCacheCreateInfo::default().initial_data(cache_data),
                None,
            )
        }
        .map_err(|error| fail(format!("create the pipeline cache: {error}")))?;
        let mut req_sub = shader.required_subgroup_size.map(|size| {
            vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default()
                .required_subgroup_size(size)
        });
        let mut stage = vk::PipelineShaderStageCreateInfo::default()
            .module(pipeline.module)
            .name(c"main")
            .stage(vk::ShaderStageFlags::COMPUTE);
        if context.capabilities().subgroup_size_32_control
            && let Some(ref mut req) = req_sub
            && req.required_subgroup_size == 32
        {
            stage = stage
                .flags(vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS)
                .push_next(req);
        }
        let info = vk::ComputePipelineCreateInfo::default()
            .stage(stage)
            .layout(pipeline.layout);
        // SAFETY: the create info outlives the call.
        pipeline.pipeline = unsafe {
            pipeline
                .device
                .create_compute_pipelines(pipeline.cache, &[info], None)
        }
        .map_err(|(pipelines, result)| {
            fail(format!(
                "create the compute pipeline: {result:?} with {} built",
                pipelines.len()
            ))
        })?
        .into_iter()
        .next()
        .ok_or_else(|| fail("the device created no compute pipeline"))?;
        Ok(pipeline)
    }

    /// The descriptor set layout of the pipeline.
    pub(crate) fn set_layout(&self) -> vk::DescriptorSetLayout {
        self.set_layout
    }

    /// The number of storage buffer bindings of the descriptor set layout.
    fn bindings(&self) -> u32 {
        self.bindings
    }

    /// The pipeline layout.
    pub fn layout(&self) -> vk::PipelineLayout {
        self.layout
    }

    /// The pipeline handle.
    pub fn handle(&self) -> vk::Pipeline {
        self.pipeline
    }

    /// The data of the pipeline cache.
    ///
    /// Vulkan accepts this data in [`ComputePipeline::new`] only for a device and driver that
    /// produced it. This tree does not carry that identity yet, so the data is for inspection
    /// and for tests on one device. The open items of `doc/reference/vulkan-conventions.md` name
    /// the work that gates it.
    ///
    /// # Errors
    ///
    /// Returns [`EngError::Backend`] for a failed Vulkan call.
    // TODO(vulkan-pipeline-cache-identity): gate the blob on vendorID, deviceID and
    // pipelineCacheUUID before a later process persists it.
    pub fn cache_data(&self) -> Result<Vec<u8>, EngError> {
        // SAFETY: the cache is valid.
        unsafe { self.device.get_pipeline_cache_data(self.cache) }
            .map_err(|error| fail(format!("read the pipeline cache: {error}")))
    }
}

impl Drop for ComputePipeline {
    fn drop(&mut self) {
        // SAFETY: no submission uses the pipeline, and a null handle is a no-op.
        unsafe {
            self.device.destroy_pipeline(self.pipeline, None);
            self.device.destroy_pipeline_layout(self.layout, None);
            self.device
                .destroy_descriptor_set_layout(self.set_layout, None);
            self.device.destroy_shader_module(self.module, None);
            self.device.destroy_pipeline_cache(self.cache, None);
        }
    }
}

/// A descriptor pool for storage buffer sets.
pub struct DescriptorPool {
    device: ash::Device,
    pool: vk::DescriptorPool,
}

impl DescriptorPool {
    /// Creates a pool of `max_sets` sets with `max_descriptors` storage buffer descriptors.
    ///
    /// # Errors
    ///
    /// Returns [`EngError::Backend`] for a failed Vulkan call.
    pub fn new(
        context: &VulkanContext,
        max_sets: u32,
        max_descriptors: u32,
    ) -> Result<Self, EngError> {
        let device = context.device().clone();
        let sizes = [vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(max_descriptors)];
        let info = vk::DescriptorPoolCreateInfo::default()
            .max_sets(max_sets)
            .pool_sizes(&sizes);
        // SAFETY: the device is valid, and the create info outlives the call.
        let pool = unsafe { device.create_descriptor_pool(&info, None) }
            .map_err(|error| fail(format!("create the descriptor pool: {error}")))?;
        Ok(Self { device, pool })
    }

    /// Allocates one set of the layout of `pipeline` and binds `ranges` to its storage buffer
    /// bindings in order.
    ///
    /// # Errors
    ///
    /// Returns [`EngError::BadRequest`] for a number of ranges that differs from the number of
    /// bindings of `pipeline`, and [`EngError::Backend`] for a failed Vulkan call.
    pub fn allocate(
        &self,
        pipeline: &ComputePipeline,
        ranges: &[VulkanRange<'_>],
    ) -> Result<vk::DescriptorSet, EngError> {
        if ranges.len() != pipeline.bindings() as usize {
            return Err(EngError::BadRequest(format!(
                "the set of {} bindings does not take {} ranges",
                pipeline.bindings(),
                ranges.len()
            )));
        }
        let layouts = [pipeline.set_layout];
        let allocate = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(self.pool)
            .set_layouts(&layouts);
        // SAFETY: the pool is valid, and the layouts outlive the call.
        let set = unsafe { self.device.allocate_descriptor_sets(&allocate) }
            .map_err(|error| fail(format!("allocate the descriptor set: {error}")))?
            .into_iter()
            .next()
            .ok_or_else(|| fail("the pool allocated no descriptor set"))?;
        let infos: Vec<[vk::DescriptorBufferInfo; 1]> = ranges
            .iter()
            .map(|range| {
                [vk::DescriptorBufferInfo::default()
                    .buffer(range.buffer())
                    .offset(range.offset())
                    .range(range.bytes() as u64)]
            })
            .collect();
        let writes: Vec<vk::WriteDescriptorSet> = ranges
            .iter()
            .zip(&infos)
            .enumerate()
            .map(|(binding, (_, info))| {
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(binding as u32)
                    .descriptor_count(1)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(info)
            })
            .collect();
        // SAFETY: the writes and the infos outlive the call, and the set belongs to this pool.
        unsafe { self.device.update_descriptor_sets(&writes, &[]) };
        Ok(set)
    }
}

impl Drop for DescriptorPool {
    fn drop(&mut self) {
        // SAFETY: no submission uses a set of the pool.
        unsafe { self.device.destroy_descriptor_pool(self.pool, None) };
    }
}

/// The pipelines that a context keeps, each with the shader that builds it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum PipelineId {
    /// `out = x + y` over f32 values.
    RowAddF32,
    /// `y = w * x` for a row-major f32 matrix.
    DenseMatvecF32,
    /// RMSNorm with optional residual add and optional `(1 + w)` scale.
    RmsNormF32,
    /// SwiGLU activation `out = silu(gate) * up`.
    SwigluF32,
    /// GGUF `Q8_0` matrix-vector and multi-row product.
    MatvecQ8_0,
    /// GGUF `Q4_K` matrix-vector and multi-row product.
    MatvecQ4K,
    /// GGUF `Q6_K` matrix-vector and multi-row product.
    MatvecQ6K,
    /// GGUF `Q8_0` single-token decode matrix-vector product using subgroup reductions.
    MatvecQ8_0Decode,
    /// GGUF `Q4_K` single-token decode matrix-vector product using subgroup reductions.
    MatvecQ4KDecode,
    /// GGUF `Q6_K` single-token decode matrix-vector product using subgroup reductions.
    MatvecQ6KDecode,
    /// GGUF `Q8_0` single-token decode matrix-vector product using Wave32 subgroups.
    MatvecQ8_0Wave32,
    /// GGUF `Q4_K` single-token decode matrix-vector product using Wave32 subgroups.
    MatvecQ4KWave32,
    /// GGUF `Q6_K` single-token decode matrix-vector product using Wave32 subgroups.
    MatvecQ6KWave32,
    /// GGUF `Q8_0` 16-token matrix product using Wave32 subgroups.
    MatvecQ8_0MmWave32,
    /// GGUF `Q4_K` 16-token matrix product using Wave32 subgroups.
    MatvecQ4KMmWave32,
    /// GGUF `Q6_K` 16-token matrix product using Wave32 subgroups.
    MatvecQ6KMmWave32,
    /// Per-head Q/K RMSNorm, NeoX half-split RoPE, and packed fp16 KV write.
    AttnPrepRope,
    /// Causal GQA attention over packed fp16 KV cache.
    AttnDecodeGqa,
    /// 8-warp Split-KV Wave32 causal GQA attention over packed fp16 KV cache.
    AttnDecodeGqaWave32,
    /// Shared-KV tiled Wave32 causal GQA prefill attention over packed fp16 KV cache.
    AttnPrefillGqaWave32,
    /// Pass 1 of 2-pass multi-workgroup Flash-Decoding Split-KV Wave32 GQA attention.
    AttnDecodeGqaSplitWave32,
    /// Pass 2 of 2-pass multi-workgroup Flash-Decoding Split-KV Wave32 GQA attention.
    AttnDecodeGqaMergeWave32,
}

impl PipelineId {
    /// Every pipeline of a context, in slot order.
    pub const ALL: [Self; 22] = [
        Self::RowAddF32,
        Self::DenseMatvecF32,
        Self::RmsNormF32,
        Self::SwigluF32,
        Self::MatvecQ8_0,
        Self::MatvecQ4K,
        Self::MatvecQ6K,
        Self::MatvecQ8_0Decode,
        Self::MatvecQ4KDecode,
        Self::MatvecQ6KDecode,
        Self::MatvecQ8_0Wave32,
        Self::MatvecQ4KWave32,
        Self::MatvecQ6KWave32,
        Self::MatvecQ8_0MmWave32,
        Self::MatvecQ4KMmWave32,
        Self::MatvecQ6KMmWave32,
        Self::AttnPrepRope,
        Self::AttnDecodeGqa,
        Self::AttnDecodeGqaWave32,
        Self::AttnPrefillGqaWave32,
        Self::AttnDecodeGqaSplitWave32,
        Self::AttnDecodeGqaMergeWave32,
    ];

    /// The shader that builds the pipeline.
    pub fn shader(self) -> &'static Shader {
        match self {
            Self::RowAddF32 => &ROW_ADD_F32,
            Self::DenseMatvecF32 => &DENSE_MATVEC_F32,
            Self::RmsNormF32 => &RMS_NORM_F32,
            Self::SwigluF32 => &SWIGLU_F32,
            Self::MatvecQ8_0 => &MATVEC_Q8_0,
            Self::MatvecQ4K => &MATVEC_Q4_K,
            Self::MatvecQ6K => &MATVEC_Q6_K,
            Self::MatvecQ8_0Decode => &MATVEC_Q8_0_1,
            Self::MatvecQ4KDecode => &MATVEC_Q4_K_1,
            Self::MatvecQ6KDecode => &MATVEC_Q6_K_1,
            Self::MatvecQ8_0Wave32 => &MATVEC_Q8_0_W32,
            Self::MatvecQ4KWave32 => &MATVEC_Q4_K_W32,
            Self::MatvecQ6KWave32 => &MATVEC_Q6_K_W32,
            Self::MatvecQ8_0MmWave32 => &MATVEC_Q8_0_MM_W32,
            Self::MatvecQ4KMmWave32 => &MATVEC_Q4_K_MM_W32,
            Self::MatvecQ6KMmWave32 => &MATVEC_Q6_K_MM_W32,
            Self::AttnPrepRope => &ATTN_PREP_ROPE,
            Self::AttnDecodeGqa => &ATTN_DECODE_GQA,
            Self::AttnDecodeGqaWave32 => &ATTN_DECODE_GQA_W32,
            Self::AttnPrefillGqaWave32 => &ATTN_PREFILL_GQA_W32,
            Self::AttnDecodeGqaSplitWave32 => &ATTN_DECODE_GQA_SPLIT_W32,
            Self::AttnDecodeGqaMergeWave32 => &ATTN_DECODE_GQA_MERGE_W32,
        }
    }

    /// The slot of the pipeline in a context: its position in [`Self::ALL`].
    pub(crate) fn index(self) -> usize {
        self as usize
    }
}

/// The workgroup count that covers `count` invocations with workgroups of `workgroup_size`.
/// Call [`checked_workgroups`] to check the count against `max_compute_workgroup_count[0]`.
pub fn workgroups(count: u32, workgroup_size: u32) -> [u32; 3] {
    [count.div_ceil(workgroup_size), 1, 1]
}

/// Checks and computes the workgroup count against `max_x`.
///
/// # Errors
///
/// Returns [`EngError::BadRequest`] for a zero `workgroup_size` or a count above `max_x`.
pub fn checked_workgroups(
    count: u32,
    workgroup_size: u32,
    max_x: u32,
) -> Result<[u32; 3], EngError> {
    if workgroup_size == 0 {
        return Err(EngError::BadRequest(
            "workgroup size must be above zero".to_owned(),
        ));
    }
    let groups = workgroups(count, workgroup_size);
    if groups[0] > max_x {
        return Err(EngError::BadRequest(format!(
            "dispatch of {} workgroups exceeds max_compute_workgroup_count[0] ({max_x})",
            groups[0]
        )));
    }
    Ok(groups)
}

/// Records the bind of `pipeline` and `set`, the push constants `push`, and a dispatch of
/// `groups` workgroups into `command`.
pub fn record_dispatch(
    command: vk::CommandBuffer,
    pipeline: &ComputePipeline,
    set: vk::DescriptorSet,
    push: &[u8],
    groups: [u32; 3],
) {
    let sets = [set];
    // SAFETY: the command buffer is recording, and the pipeline and the set are valid.
    unsafe {
        pipeline.device.cmd_bind_pipeline(
            command,
            vk::PipelineBindPoint::COMPUTE,
            pipeline.pipeline,
        );
        pipeline.device.cmd_bind_descriptor_sets(
            command,
            vk::PipelineBindPoint::COMPUTE,
            pipeline.layout,
            0,
            &sets,
            &[],
        );
        pipeline.device.cmd_push_constants(
            command,
            pipeline.layout,
            vk::ShaderStageFlags::COMPUTE,
            0,
            push,
        );
        pipeline
            .device
            .cmd_dispatch(command, groups[0], groups[1], groups[2]);
    }
}

#[cfg(test)]
mod tests {
    use super::super::shader::ROW_ADD_F32;
    use super::*;

    #[test]
    fn every_pipeline_id_names_its_slot() {
        for (slot, id) in PipelineId::ALL.into_iter().enumerate() {
            assert_eq!(id.index(), slot);
        }
    }

    #[test]
    fn checked_workgroups_enforces_limit_and_nonzero_size() {
        assert_eq!(checked_workgroups(256, 64, 4).expect("exact"), [4, 1, 1]);
        let over = checked_workgroups(257, 64, 4).expect_err("over limit");
        assert!(matches!(over, EngError::BadRequest(_)), "{over:?}");
        let zero = checked_workgroups(1, 0, 4).expect_err("zero workgroup");
        assert!(matches!(zero, EngError::BadRequest(_)), "{zero:?}");
    }

    #[test]
    #[ignore = "requires a Vulkan device (lavapipe or a GPU)"]
    fn a_pipeline_cache_round_trips_its_data() {
        let context = super::super::test_context();
        let first = ComputePipeline::new(&context, &ROW_ADD_F32, &[]).expect("first pipeline");
        let data = first.cache_data().expect("cache data");
        assert!(!data.is_empty());
        let second = ComputePipeline::new(&context, &ROW_ADD_F32, &data).expect("second pipeline");
        assert!(!second.cache_data().expect("cache data").is_empty());
    }
}
