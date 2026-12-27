//! Shared MoE launch scaffolding: dimensions, routing buffer views, and context/stream pair.

use crate::kernels::cuda::{CudaContext, DeviceRange, DeviceStream, NativeWeight, TiledWeight};

/// Dense projection weight for a layer: tiles for the Tiled load or native blocks for `matvec_q`.
#[derive(Clone, Copy)]
pub(in crate::family) enum DenseWeight<'w> {
    Tiled(&'w TiledWeight),
    Native(&'w NativeWeight),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::family) struct MoeDims {
    /// This field counts the token rows. Decode runs at one row, and verify windows
    /// size appropriately.
    pub(in crate::family) rows: usize,
    /// Hidden size: router, shared-projection, and residual width.
    pub(in crate::family) hidden: usize,
    pub(in crate::family) n_expert: usize,
    /// Experts picked per row.
    pub(in crate::family) top_k: usize,
    /// Rows of one routed expert's gate and up projections.
    pub(in crate::family) inter: usize,
    /// Rows of the shared expert's gate and up projections.
    pub(in crate::family) shared_inter: usize,
}

/// Routing and residual ranges for one MoE block step: arena views plus fault status word.
pub(in crate::family) struct RouteBufs<'b> {
    /// f32 `[hidden]`: residual after mixer add, block input.
    pub(in crate::family) resid_in: DeviceRange<'b>,
    /// f32 `[hidden]`: residual output buffer.
    pub(in crate::family) resid_out: DeviceRange<'b>,
    /// f32 `[hidden]`: normalized row, router input.
    pub(in crate::family) norm_row: DeviceRange<'b>,
    /// Router logits scratch (`RouterLogits`).
    pub(in crate::family) logits: DeviceRange<'b>,
    /// i32 `[top_k]`: chosen expert ids on device.
    pub(in crate::family) ids: DeviceRange<'b>,
    /// f32 `[top_k]`: renormalized pick weights.
    pub(in crate::family) weights: DeviceRange<'b>,
    /// f32: shared expert gate output after sigmoid.
    pub(in crate::family) shared_gate: DeviceRange<'b>,
    /// Fault status word written by device kernels.
    pub(in crate::family) status: DeviceRange<'b>,
}

/// Device context and stream owned by the caller for queued block launches.
pub(in crate::family) struct Launch<'a> {
    pub(in crate::family) ctx: &'a CudaContext,
    pub(in crate::family) stream: &'a DeviceStream,
}
