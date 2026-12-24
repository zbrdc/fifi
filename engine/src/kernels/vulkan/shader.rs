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
}

/// `out = x + y` over `count` f32 values.
pub const ROW_ADD_F32: Shader = Shader {
    spirv: include_bytes!(concat!(env!("OUT_DIR"), "/vulkan-spirv/row_add_f32.spv")),
    bindings: 3,
    push_constant_bytes: 4,
    workgroup_size: 64,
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
};
