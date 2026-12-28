//! Host-orchestrated forward pass for `qwen3_8_flash_next`.
//!
//! Activations stay in host `f32` vectors. Quantized projections go through the
//! [`crate::family::project::Projector`] seam.

mod artifact;
mod cuda;
pub(crate) mod cuda_loop_step;
mod deltanet;
pub(crate) mod factory;
pub(crate) mod metal_serve;
#[allow(unused_imports)]
pub(in crate::family::qwen::flash_next) use crate::family::mem::moe_context as host_plan;
mod hyper;
pub(crate) mod load;
pub(crate) use load::model_shape;

/// The preflight rows entry of this build is the family's own function where the CUDA load path is
/// compiled in. The entry is `None` everywhere else. Those builds keep the shallow report,
/// because a family that exists on one backend must not cost the capability a build split.
pub(crate) fn preflight_rows_entry() -> Option<crate::family::plan_rows::RowsSource> {
    #[cfg(any(test, all(feature = "native-cuda", target_os = "linux")))]
    {
        Some(load::preflight_rows)
    }
    #[cfg(not(any(test, all(feature = "native-cuda", target_os = "linux"))))]
    {
        None
    }
}
#[cfg(all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64"))]
mod mlx;
pub(crate) mod moe;
mod ple;
#[allow(unused_imports)]
pub(in crate::family::qwen::flash_next) use crate::family::prefill::mlx_waves as prefill_plan;
mod qsa;
#[cfg(any(
    test,
    all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64")
))]
mod resident;
pub mod settings;
#[cfg(all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64"))]
mod start;
mod step;
