//! The compute shaders of the Vulkan tree.
//!
//! The build script compiles every `.comp` file of the `shaders` directory to a bytecode
//! module under `vulkan-spirv` of Cargo's output directory. Each constant here embeds one
//! compiled module. The fields of [`Shader`] describe the layout that the pipeline builds
//! for the module.

/// One compiled compute shader with the layout of its resources.
pub struct Shader {
    /// The compiled module that the build script produced.
    pub spirv: &'static [u8],
    /// The number of storage buffer bindings of the module.
    pub bindings: u32,
    /// The size of the push constant block in bytes.
    pub push_constant_bytes: u32,
    /// The number of invocations in one workgroup along the x axis.
    pub workgroup_size: u32,
    /// Optional fixed subgroup size requested via Vulkan 1.3 subgroup size control.
    pub required_subgroup_size: Option<u32>,
}

/// `out = x + y` over `count` f32 values.
pub const ROW_ADD_F32: Shader = Shader {
    spirv: include_bytes!(concat!(env!("OUT_DIR"), "/vulkan-spirv/row_add_f32.spv")),
    bindings: 3,
    push_constant_bytes: 4,
    workgroup_size: 64,
    required_subgroup_size: None,
};

/// `y = w * x` for a row-major f32 matrix of `rows` by `cols` values.
pub const DENSE_MATVEC_F32: Shader = Shader {
    spirv: include_bytes!(concat!(
        env!("OUT_DIR"),
        "/vulkan-spirv/dense_matvec_f32.spv"
    )),
    bindings: 3,
    push_constant_bytes: 8,
    workgroup_size: 64,
    required_subgroup_size: None,
};

/// RMSNorm with optional residual add and optional `(1 + w)` scale.
pub const RMS_NORM_F32: Shader = Shader {
    spirv: include_bytes!(concat!(env!("OUT_DIR"), "/vulkan-spirv/rms_norm_f32.spv")),
    bindings: 4,
    push_constant_bytes: 16,
    workgroup_size: 256,
    required_subgroup_size: None,
};

/// SwiGLU activation `out = silu(gate) * up`.
pub const SWIGLU_F32: Shader = Shader {
    spirv: include_bytes!(concat!(env!("OUT_DIR"), "/vulkan-spirv/swiglu_f32.spv")),
    bindings: 3,
    push_constant_bytes: 28,
    workgroup_size: 256,
    required_subgroup_size: None,
};

/// GGUF `Q8_0` matrix-vector and multi-row product.
pub const MATVEC_Q8_0: Shader = Shader {
    spirv: include_bytes!(concat!(env!("OUT_DIR"), "/vulkan-spirv/matvec_q8_0.spv")),
    bindings: 3,
    push_constant_bytes: 20,
    workgroup_size: 64,
    required_subgroup_size: None,
};

/// GGUF `Q4_K` matrix-vector and multi-row product.
pub const MATVEC_Q4_K: Shader = Shader {
    spirv: include_bytes!(concat!(env!("OUT_DIR"), "/vulkan-spirv/matvec_q4_k.spv")),
    bindings: 3,
    push_constant_bytes: 20,
    workgroup_size: 64,
    required_subgroup_size: None,
};

/// GGUF `Q6_K` matrix-vector and multi-row product.
pub const MATVEC_Q6_K: Shader = Shader {
    spirv: include_bytes!(concat!(env!("OUT_DIR"), "/vulkan-spirv/matvec_q6_k.spv")),
    bindings: 3,
    push_constant_bytes: 20,
    workgroup_size: 64,
    required_subgroup_size: None,
};

/// GGUF `Q8_0` single-token decode matrix-vector product using subgroup reductions.
pub const MATVEC_Q8_0_1: Shader = Shader {
    spirv: include_bytes!(concat!(env!("OUT_DIR"), "/vulkan-spirv/matvec_q8_0_1.spv")),
    bindings: 3,
    push_constant_bytes: 20,
    workgroup_size: 128,
    required_subgroup_size: None,
};

/// GGUF `Q4_K` single-token decode matrix-vector product using subgroup reductions.
pub const MATVEC_Q4_K_1: Shader = Shader {
    spirv: include_bytes!(concat!(env!("OUT_DIR"), "/vulkan-spirv/matvec_q4_k_1.spv")),
    bindings: 3,
    push_constant_bytes: 20,
    workgroup_size: 128,
    required_subgroup_size: None,
};

/// GGUF `Q6_K` single-token decode matrix-vector product using subgroup reductions.
pub const MATVEC_Q6_K_1: Shader = Shader {
    spirv: include_bytes!(concat!(env!("OUT_DIR"), "/vulkan-spirv/matvec_q6_k_1.spv")),
    bindings: 3,
    push_constant_bytes: 20,
    workgroup_size: 128,
    required_subgroup_size: None,
};

/// GGUF `Q8_0` single-token decode matrix-vector product using Wave32 subgroups.
pub const MATVEC_Q8_0_W32: Shader = Shader {
    spirv: include_bytes!(concat!(
        env!("OUT_DIR"),
        "/vulkan-spirv/matvec_q8_0_w32.spv"
    )),
    bindings: 3,
    push_constant_bytes: 20,
    workgroup_size: 128,
    required_subgroup_size: Some(32),
};

/// GGUF `Q4_K` single-token decode matrix-vector product using Wave32 subgroups.
pub const MATVEC_Q4_K_W32: Shader = Shader {
    spirv: include_bytes!(concat!(
        env!("OUT_DIR"),
        "/vulkan-spirv/matvec_q4_k_w32.spv"
    )),
    bindings: 3,
    push_constant_bytes: 20,
    workgroup_size: 128,
    required_subgroup_size: Some(32),
};

/// GGUF `Q6_K` single-token decode matrix-vector product using Wave32 subgroups.
pub const MATVEC_Q6_K_W32: Shader = Shader {
    spirv: include_bytes!(concat!(
        env!("OUT_DIR"),
        "/vulkan-spirv/matvec_q6_k_w32.spv"
    )),
    bindings: 3,
    push_constant_bytes: 20,
    workgroup_size: 128,
    required_subgroup_size: Some(32),
};

/// GGUF `Q8_0` 16-token matrix product using Wave32 subgroups.
pub const MATVEC_Q8_0_MM_W32: Shader = Shader {
    spirv: include_bytes!(concat!(
        env!("OUT_DIR"),
        "/vulkan-spirv/matvec_q8_0_mm_w32.spv"
    )),
    bindings: 3,
    push_constant_bytes: 20,
    workgroup_size: 128,
    required_subgroup_size: Some(32),
};

/// GGUF `Q4_K` 16-token matrix product using Wave32 subgroups.
pub const MATVEC_Q4_K_MM_W32: Shader = Shader {
    spirv: include_bytes!(concat!(
        env!("OUT_DIR"),
        "/vulkan-spirv/matvec_q4_k_mm_w32.spv"
    )),
    bindings: 3,
    push_constant_bytes: 20,
    workgroup_size: 128,
    required_subgroup_size: Some(32),
};

/// GGUF `Q6_K` 16-token matrix product using Wave32 subgroups.
pub const MATVEC_Q6_K_MM_W32: Shader = Shader {
    spirv: include_bytes!(concat!(
        env!("OUT_DIR"),
        "/vulkan-spirv/matvec_q6_k_mm_w32.spv"
    )),
    bindings: 3,
    push_constant_bytes: 20,
    workgroup_size: 128,
    required_subgroup_size: Some(32),
};

/// Per-head Q/K RMSNorm, NeoX half-split RoPE, and packed fp16 KV write.
pub const ATTN_PREP_ROPE: Shader = Shader {
    spirv: include_bytes!(concat!(env!("OUT_DIR"), "/vulkan-spirv/attn_prep_rope.spv")),
    bindings: 9,
    push_constant_bytes: 48,
    workgroup_size: 128,
    required_subgroup_size: None,
};

/// Causal GQA attention over packed fp16 KV cache.
pub const ATTN_DECODE_GQA: Shader = Shader {
    spirv: include_bytes!(concat!(
        env!("OUT_DIR"),
        "/vulkan-spirv/attn_decode_gqa.spv"
    )),
    bindings: 7,
    push_constant_bytes: 44,
    workgroup_size: 128,
    required_subgroup_size: None,
};

/// 8-warp Split-KV Wave32 causal GQA attention over packed fp16 KV cache.
pub const ATTN_DECODE_GQA_W32: Shader = Shader {
    spirv: include_bytes!(concat!(
        env!("OUT_DIR"),
        "/vulkan-spirv/attn_decode_gqa_w32.spv"
    )),
    bindings: 7,
    push_constant_bytes: 44,
    workgroup_size: 256,
    required_subgroup_size: Some(32),
};

/// Shared-KV tiled Wave32 causal GQA prefill attention over packed fp16 KV cache.
pub const ATTN_PREFILL_GQA_W32: Shader = Shader {
    spirv: include_bytes!(concat!(
        env!("OUT_DIR"),
        "/vulkan-spirv/attn_prefill_gqa_w32.spv"
    )),
    bindings: 7,
    push_constant_bytes: 44,
    workgroup_size: 256,
    required_subgroup_size: Some(32),
};

/// Pass 1 of 2-pass multi-workgroup Flash-Decoding Split-KV Wave32 GQA attention.
pub const ATTN_DECODE_GQA_SPLIT_W32: Shader = Shader {
    spirv: include_bytes!(concat!(
        env!("OUT_DIR"),
        "/vulkan-spirv/attn_decode_gqa_split_w32.spv"
    )),
    bindings: 6,
    push_constant_bytes: 48,
    workgroup_size: 256,
    required_subgroup_size: Some(32),
};

/// Pass 2 of 2-pass multi-workgroup Flash-Decoding Split-KV Wave32 GQA attention.
pub const ATTN_DECODE_GQA_MERGE_W32: Shader = Shader {
    spirv: include_bytes!(concat!(
        env!("OUT_DIR"),
        "/vulkan-spirv/attn_decode_gqa_merge_w32.spv"
    )),
    bindings: 4,
    push_constant_bytes: 48,
    workgroup_size: 32,
    required_subgroup_size: Some(32),
};
