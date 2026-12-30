//! Opt-in measurement-gated Metal+ANE co-execution for MoE shared experts (`FIFI_METAL_ANE=1`).
//!
//! Default OFF. With this feature enabled on Apple Silicon (`native-metal` + `native-ane`),
//! this module compiles each layer's shared SwiGLU MLP into an ANE MIL program. The MLP uses
//! `ffn_gate_shexp`, `ffn_up_shexp`, and `ffn_down_shexp`. This module overlaps that execution
//! with Metal GPU's routed MoE during prefill chunks of `32..=64` rows via zero-copy
//! `IOSurface` buffers.

use std::collections::HashMap;
use std::sync::Arc;

use crate::EngError;
use crate::kernels::ane::{
    AneProgram, AneSurface, AneTicket, AneWorker, MIN_ANE_SPATIAL, ane_available,
};
use crate::kernels::metal::{
    AneIoShape, DeviceBuffer as MetalBuffer, DeviceRange as MetalRange, MetalContext, MetalFrame,
    MetalWeights,
};

use super::recipe::{Forward, Layer};

/// Minimum token chunk size routed to ANE (`S >= 32`, Apple Neural Engine MIL spatial lower bound).
pub(crate) const ANE_SHARED_MIN_ROWS: usize = MIN_ANE_SPATIAL;

/// Maximum token chunk size routed to ANE, measurement-gated from M4 Max crossover sweeps
/// (`M=32` 1.08x overlap speedup, `M=64` 1.465x overlap speedup, `M=128` 0.957x).
pub(crate) const ANE_SHARED_MAX_ROWS: usize = 64;

/// Opt-in environment gate (`FIFI_METAL_ANE=1`). Strictly default OFF until qualified.
pub(crate) fn metal_ane_enabled() -> bool {
    std::env::var("FIFI_METAL_ANE").as_deref() == Ok("1")
}

/// Handle for an in-flight asynchronous ANE shared-expert evaluation overlapping Metal routed MoE.
pub(crate) struct AneSharedPending {
    ticket: AneTicket,
    rows: usize,
}

/// Per-runner ANE sidecar compiling and executing MoE shared experts concurrently with Metal GPU.
pub(crate) struct MetalAneShared {
    worker: AneWorker,
    hidden: usize,
    spatial: usize,
    in_surf: Arc<AneSurface>,
    out_surf: Arc<AneSurface>,
    in_mtl: MetalBuffer,
    out_mtl: MetalBuffer,
    programs: HashMap<String, Arc<AneProgram>>,
}

impl MetalAneShared {
    /// Builds the ANE shared-expert sidecar under four conditions. Those conditions are
    /// `FIFI_METAL_ANE=1`, ANE available on the host, `max_chunk >= ANE_SHARED_MIN_ROWS`,
    /// and `layers` containing routed MoE blocks with shared experts. Returns `Ok(None)` cleanly
    /// for disabled or ineligible cases.
    pub(crate) fn try_build(
        ctx: &MetalContext,
        weights: &MetalWeights,
        family: &str,
        layers: &[Layer],
        hidden: usize,
        inter: usize,
        max_chunk: usize,
    ) -> Result<Option<Self>, EngError> {
        if !metal_ane_enabled() || !ane_available() || max_chunk < ANE_SHARED_MIN_ROWS {
            return Ok(None);
        }
        let spatial = max_chunk.min(ANE_SHARED_MAX_ROWS);
        let shared_triples: Vec<&[String; 3]> = layers
            .iter()
            .filter_map(|layer| match &layer.forward {
                Forward::Routed(names) if names.rule.has_shared() => Some(&names.shared),
                _ => None,
            })
            .collect();
        if shared_triples.is_empty() {
            return Ok(None);
        }

        let in_surf = Arc::new(AneSurface::new(hidden, spatial)?);
        let out_surf = Arc::new(AneSurface::new(hidden, spatial)?);
        let in_mtl = ctx.wrap_iosurface(in_surf.iosurface_ptr())?;
        let out_mtl = ctx.wrap_iosurface(out_surf.iosurface_ptr())?;

        let mut programs = HashMap::with_capacity(shared_triples.len());
        for [gate_name, up_name, down_name] in shared_triples {
            let (gr, gc, wg) = weights.dequantize_matrix(family, gate_name)?;
            let (ur, uc, wu) = weights.dequantize_matrix(family, up_name)?;
            let (dr, dc, wd) = weights.dequantize_matrix(family, down_name)?;
            if gr != inter
                || gc != hidden
                || ur != inter
                || uc != hidden
                || dr != hidden
                || dc != inter
            {
                return Err(EngError::Checkpoint(format!(
                    "{family}: ANE shared expert shape mismatch for {gate_name}: gate=({gr}x{gc}) up=({ur}x{uc}) down=({dr}x{dc}), expected hidden={hidden} inter={inter}"
                )));
            }
            // Compile without scalar gate so Metal's router_softmax + moe_combine apply the exact
            // f32 shared_gate scalar with zero change to routing numerics.
            let prog = AneProgram::swiglu_mlp_f32(hidden, inter, spatial, &wg, &wu, &wd, None)?;
            programs.insert(gate_name.clone(), Arc::new(prog));
        }

        let worker = AneWorker::spawn()?;
        Ok(Some(Self {
            worker,
            hidden,
            spatial,
            in_surf,
            out_surf,
            in_mtl,
            out_mtl,
            programs,
        }))
    }

    /// Packs `x_f32` into the shared `IOSurface`, drains Metal so `in_surf` is visible, and
    /// launches the layer's shared expert asynchronously on the ANE worker thread.
    pub(crate) fn begin(
        &self,
        frame: &MetalFrame,
        shared_gate_name: &str,
        x_f32: MetalRange<'_>,
        rows: usize,
    ) -> Result<Option<AneSharedPending>, EngError> {
        if rows < ANE_SHARED_MIN_ROWS || rows > self.spatial {
            return Ok(None);
        }
        let Some(prog) = self.programs.get(shared_gate_name) else {
            return Ok(None);
        };
        let f16_bytes = self.hidden * self.spatial * 2;
        frame.borrow_mut().ane_pack_f32_to_f16(
            x_f32,
            self.in_mtl.range(0, f16_bytes)?,
            AneIoShape {
                rows,
                channels: self.hidden,
                spatial: self.spatial,
                ld_row: self.hidden,
            },
        )?;
        frame.drain()?;
        let ticket = self.worker.submit(
            Arc::clone(prog),
            Arc::clone(&self.in_surf),
            Arc::clone(&self.out_surf),
        )?;
        Ok(Some(AneSharedPending { ticket, rows }))
    }

    /// Flushes Metal's encoded routed MoE command buffer asynchronously so the GPU runs it in
    /// parallel. Joins the in-flight ANE ticket. Encodes zero-copy FP16->f32 unpack into
    /// `out_shared` ahead of `moe_combine`.
    pub(crate) fn finish(
        &self,
        frame: &MetalFrame,
        pending: AneSharedPending,
        out_shared: MetalRange<'_>,
    ) -> Result<(), EngError> {
        frame.commit_async()?;
        let _ane_ns = pending.ticket.wait()?;
        let f16_bytes = self.hidden * self.spatial * 2;
        frame.borrow_mut().ane_unpack_f16_to_f32(
            self.out_mtl.range(0, f16_bytes)?,
            out_shared,
            AneIoShape {
                rows: pending.rows,
                channels: self.hidden,
                spatial: self.spatial,
                ld_row: self.hidden,
            },
            false,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metal_ane_shared_bounds_and_default_off() {
        assert_eq!(ANE_SHARED_MIN_ROWS, 32);
        assert_eq!(ANE_SHARED_MAX_ROWS, 64);
        if std::env::var_os("FIFI_METAL_ANE").is_none() {
            assert!(!metal_ane_enabled());
        }
    }
}
