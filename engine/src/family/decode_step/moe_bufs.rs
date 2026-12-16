//! MoE step scratch buffer views passed from decode steps into MoE block implementations.

use super::launch::RouteBufs;
use crate::kernels::cuda::DeviceRange;

/// Intermediate arena slices for one MoE block execution.
pub(in crate::family) struct MoeBufs<'b> {
    pub(in crate::family) route: RouteBufs<'b>,
    /// f32 `[top_k][gate | up]`.
    pub(in crate::family) expert_gu: DeviceRange<'b>,
    /// f32 `[top_k][inter]`: routed SwiGLU activations.
    pub(in crate::family) expert_act: DeviceRange<'b>,
    /// f32 `[top_k][hidden]`: per-pick down outputs.
    pub(in crate::family) expert_down: DeviceRange<'b>,
    /// f32 `[gate | up]` of the shared expert.
    pub(in crate::family) shared_gu: DeviceRange<'b>,
    /// f32 `[shared_inter]`: shared SwiGLU activations.
    pub(in crate::family) shared_act: DeviceRange<'b>,
    pub(in crate::family) shared_out: DeviceRange<'b>,
}
