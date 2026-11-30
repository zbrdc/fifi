//! Keep a banked prefill MLP's normalized rows on device until expert dispatch. The rows route
//! on the device when it routes prompt rows, else on the host from their logits.
//! `Visit::execute` mixes the messages on the host and uploads the pairs;
//! `Visit::execute_device` reads pairs the device prompt streams wrote.

use crate::family::inkling2::switches::Switch;
use std::{borrow::Cow, sync::Once};

use super::{CpuForward, DeviceRange, GgufTextWeights, PromptRow, Role, bad, control_names};
use crate::{
    EngError,
    family::inkling2::{
        cpu_forward::MIX_EPS,
        cuda_projection::gguf::{
            DeferredRoute, DeviceRoute, ExpertPrefillRows, ResidentController,
            ResidentMlpController,
        },
        phase_profile::Work,
    },
    kernels::cuda::{DeviceEvent, DeviceStream},
};

pub(super) fn enabled() -> bool {
    Switch::ResidentPrefillMlp.on()
}

#[allow(clippy::large_enum_variant)]
#[derive(Default)]
pub(super) enum Workspace {
    #[default]
    Unallocated,
    Ready(ResidentController),
    Declined,
}

pub(super) struct Visit<'a> {
    physical: u32,
    weights: &'a GgufTextWeights,
    controller: ResidentMlpController<'a>,
    scratch: &'a mut ResidentController,
    query: Cow<'a, [f32]>,
    gamma: Cow<'a, [f32]>,
    router: String,
    bias: Cow<'a, [f32]>,
    experts: [String; 2],
    caps: [f32; 2],
}

impl Workspace {
    pub(super) fn from_pooled(controller: Option<ResidentController>) -> Self {
        match controller {
            Some(controller) => Self::Ready(controller),
            None => Self::Unallocated,
        }
    }

    pub(super) fn into_pooled(self) -> Option<ResidentController> {
        match self {
            Self::Ready(controller) => Some(controller),
            Self::Unallocated | Self::Declined => None,
        }
    }

    /// Verifies the pinned controller health receipt queued on `stream` by
    /// [`Visit::execute_device_on`], skipping synchronization when `stream` has already drained.
    pub(super) fn verify_health_on(
        &mut self,
        stream: &DeviceStream,
        rows: usize,
    ) -> Result<(), EngError> {
        if let Self::Ready(controller) = self {
            controller.verify_health_on(stream, rows)?;
        }
        Ok(())
    }

    /// Clears any pending controller health transfer on `stream` after an error (skipping an
    /// extra sync when `stream` has already been synchronized).
    pub(super) fn complete_on(&mut self, stream: &DeviceStream) {
        if let Self::Ready(controller) = self {
            let _ = controller.complete_on(stream);
        }
    }

    pub(super) fn fits(&self, shape: [usize; 3]) -> bool {
        matches!(self, Self::Ready(controller) if controller.fits(shape))
    }

    /// Fast-path admission for a unified-walk banked visit whose layer experts and workspace
    /// were already pre-validated at chunk admission: skips repeated expert/constant host reads
    /// (`query`/`gamma` live in device `UnifiedConstants`, `bias` is borrowed from host cache).
    pub(super) fn admit_prevalidated_device<'a>(
        &'a mut self,
        forward: &'a CpuForward,
        weights: &'a GgufTextWeights,
        (physical, layer, prefix): (usize, &str, &str),
        rows: usize,
        bias: &'a [f32],
    ) -> Result<Option<Visit<'a>>, EngError> {
        let Self::Ready(scratch) = self else {
            return Ok(None);
        };
        let Some(cuda) = weights.cuda() else {
            return Ok(None);
        };
        let width = forward.hidden();
        let rank = forward.spec.core.gate_rank as usize;
        let shape = [rows, width, rank];
        if !scratch.fits(shape) {
            return Ok(None);
        }
        let control = control_names(layer, Role::Mlp);
        let Some(controller) =
            cuda.resident_mlp_controller(control.each_ref().map(String::as_str), shape)?
        else {
            return Ok(None);
        };
        Ok(Some(Visit {
            physical: physical as u32,
            weights,
            controller,
            scratch,
            query: Cow::Borrowed(&[]),
            gamma: Cow::Borrowed(&[]),
            router: format!("{prefix}.gate.weight"),
            bias: Cow::Borrowed(bias),
            experts: [
                format!("{prefix}.experts.w13_weight"),
                format!("{prefix}.experts.w2_weight"),
            ],
            caps: [forward.math.mlp_gate_softcap, forward.math.mlp_up_softcap],
        }))
    }

    pub(super) fn admit<'a>(
        &'a mut self,
        forward: &'a CpuForward,
        weights: &'a GgufTextWeights,
        (physical, layer, prefix): (usize, &str, &str),
        rows: usize,
    ) -> Result<Option<Visit<'a>>, EngError> {
        if matches!(self, Self::Declined) {
            return Ok(None);
        }
        let Some(cuda) = weights.cuda() else {
            return Ok(None);
        };
        let width = forward.hidden();
        let rank = forward.spec.core.gate_rank as usize;
        let n_experts = forward.spec.n_routed_experts as usize;
        let top_k = forward.spec.num_experts_per_tok as usize;
        let shape = [rows, width, rank];
        let router = format!("{prefix}.gate.weight");
        if !forward.math.rms_norm_eps.is_finite()
            || forward.math.rms_norm_eps <= 0.0
            || weights.resident_prefill_router_shape(physical as u32, &router, rows)
                != Some([n_experts, width])
        {
            return Ok(None);
        }
        let control = control_names(layer, Role::Mlp);
        let Some(controller) =
            cuda.resident_mlp_controller(control.each_ref().map(String::as_str), shape)?
        else {
            return Ok(None);
        };
        let experts = [
            format!("{prefix}.experts.w13_weight"),
            format!("{prefix}.experts.w2_weight"),
        ];
        let caps = [forward.math.mlp_gate_softcap, forward.math.mlp_up_softcap];
        if !weights.admit_resident_prefill_experts(
            experts.each_ref().map(String::as_str),
            physical as u32,
            [rows, top_k, width, n_experts],
            caps,
        )? {
            return Ok(None);
        }
        if matches!(self, Self::Ready(scratch) if !scratch.fits(shape)) {
            // Drop the undersized pooled controller before allocating a larger one so old and
            // new buffers never coexist in VRAM.
            *self = Self::Unallocated;
        }
        if matches!(self, Self::Unallocated) {
            *self = match ResidentController::allocate(cuda.context(), shape)? {
                Some(workspace) => Self::Ready(workspace),
                None => Self::Declined,
            };
        }
        let Self::Ready(scratch) = self else {
            return Ok(None);
        };
        if !scratch.fits(shape) {
            return Ok(None);
        }
        Ok(Some(Visit {
            physical: physical as u32,
            weights,
            controller,
            scratch,
            query: forward.control_query(physical, Role::Mlp)?,
            gamma: forward
                .weights
                .vec(&format!("{layer}.mlp_norm.weight"), width)?,
            router,
            bias: forward
                .weights
                .vec(&format!("{prefix}.gate.bias"), n_experts)?,
            experts,
            caps,
        }))
    }
}

impl Visit<'_> {
    pub(super) fn execute(
        self,
        forward: &CpuForward,
        rows: &[PromptRow<'_>],
        inputs: &[Vec<f32>],
        destination: Option<DeviceRange<'_>>,
    ) -> Result<Vec<Vec<f32>>, EngError> {
        let Visit {
            physical,
            weights,
            controller,
            scratch,
            query,
            gamma,
            router,
            bias,
            experts,
            caps,
        } = self;
        let control = forward.phase_span(Work::Controller);
        let messages = {
            let _span = forward.phase_span(Work::MlpControlPrepare);
            rows.iter()
                .map(|row| {
                    let bank = row
                        .bank
                        .as_ref()
                        .ok_or_else(|| bad("Inkling resident MLP lost its message bank"))?;
                    Ok(bank.stream.mix(bank.first_block, &query))
                })
                .collect::<Result<Vec<_>, EngError>>()?
        };
        let tile = scratch.tile_rows();
        let activations = {
            let _span = forward.phase_span(Work::MlpControlProject);
            controller.run(
                scratch,
                (inputs, &messages, &gamma),
                (MIX_EPS, forward.math.rms_norm_eps),
            )?
        };
        drop(control);
        let route = Route {
            physical,
            weights,
            router: &router,
            bias: &bias,
            experts: &experts,
            caps,
        };
        let outputs = route.dispatch(forward, rows.len(), activations, destination)?;
        static USED: Once = Once::new();
        USED.call_once(|| eprintln!("Inkling CUDA used resident prefill MLP"));
        if forward.phase_profile.is_some() {
            eprintln!(
                "Inkling CUDA resident prefill MLP {}",
                serde_json::json!({
                    "layer": physical, "rows": rows.len(), "tile_rows": tile,
                    "tiles": rows.len().div_ceil(tile),
                    "coefficient_d2h_bytes_avoided": 2 * activations.bytes(),
                    "router_input_h2d_bytes_avoided": activations.bytes(),
                    "input_h2d_bytes": 2 * activations.bytes() + gamma.len() * size_of::<f32>(),
                    "activation_d2d_bytes": activations.bytes(),
                    "health_d2h_bytes": 3 * rows.len() * size_of::<f32>(),
                })
            );
        }
        Ok(outputs)
    }

    /// [`Self::execute`] of `rows` rows whose [input, message] pairs and gamma row `fill`
    /// writes on the device into the ranges it is given. When `wait_event` is `Some(event)`,
    /// `fill` records `event` behind the producer writes instead of host-synchronizing, and this
    /// method chains the controller and expert streams via GPU events and verifies the controller
    /// health receipt before returning. The expert output goes to `destination`.
    pub(super) fn execute_device(
        self,
        forward: &CpuForward,
        rows: usize,
        wait_event: Option<&DeviceEvent>,
        fill: impl FnOnce([DeviceRange<'_>; 2]) -> Result<(), EngError>,
        destination: DeviceRange<'_>,
    ) -> Result<(), EngError> {
        let Visit {
            physical,
            weights,
            controller,
            scratch,
            router,
            bias,
            experts,
            caps,
            ..
        } = self;
        let control = forward.phase_span(Work::Controller);
        fill(scratch.inputs(rows)?)?;
        if let Some(input_ready) = wait_event {
            scratch.wait_event(input_ready)?;
            let dispatched = {
                let (activations, ready) = {
                    let _span = forward.phase_span(Work::MlpControlProject);
                    controller.run_written_async(
                        scratch,
                        rows,
                        (MIX_EPS, forward.math.rms_norm_eps),
                    )?
                };
                drop(control);
                let route = Route {
                    physical,
                    weights,
                    router: &router,
                    bias: &bias,
                    experts: &experts,
                    caps,
                };
                route.dispatch_after(forward, rows, activations, Some(destination), Some(ready))
            };
            match dispatched {
                Ok(_) => scratch.verify_health(rows)?,
                Err(err) => {
                    let _ = scratch.synchronize();
                    return Err(err);
                }
            }
            return Ok(());
        }
        let activations = {
            let _span = forward.phase_span(Work::MlpControlProject);
            controller.run_written(scratch, rows, (MIX_EPS, forward.math.rms_norm_eps))?
        };
        drop(control);
        let route = Route {
            physical,
            weights,
            router: &router,
            bias: &bias,
            experts: &experts,
            caps,
        };
        route.dispatch(forward, rows, activations, Some(destination))?;
        Ok(())
    }

    /// Single-stream twin of [`Self::execute_device`]: runs `fill`, the MLP controller, and
    /// deferred device-only routing/experts directly on `deferred.stream` with zero cross-stream
    /// events or mid-visit stream synchronizations. Caller must call
    /// [`Workspace::verify_health_on`] (or [`Workspace::synchronize_on`] on error) before reusing
    /// the workspace.
    pub(super) fn execute_device_on(
        self,
        forward: &CpuForward,
        rows: usize,
        deferred: DeferredRoute<'_>,
        fill: impl FnOnce([DeviceRange<'_>; 2]) -> Result<(), EngError>,
        destination: DeviceRange<'_>,
    ) -> Result<(), EngError> {
        let Visit {
            physical,
            weights,
            controller,
            scratch,
            router,
            bias,
            experts,
            caps,
            ..
        } = self;
        let control = forward.phase_span(Work::Controller);
        fill(scratch.inputs(rows)?)?;
        let activations = {
            let _span = forward.phase_span(Work::MlpControlProject);
            controller.run_written_on(
                scratch,
                deferred.stream,
                rows,
                (MIX_EPS, forward.math.rms_norm_eps),
            )?
        };
        drop(control);
        let route = Route {
            physical,
            weights,
            router: &router,
            bias: &bias,
            experts: &experts,
            caps,
        };
        let dispatched = route.dispatch_deferred(forward, rows, activations, destination, deferred);
        if let Err(err) = dispatched {
            let _ = scratch.synchronize_on(deferred.stream);
            return Err(err);
        }
        Ok(())
    }

    /// Deferred single-stream variant of [`Self::execute_device_on`]: copies the `3 * rows`
    /// controller health words D2D into `health_dst` instead of queueing a per-visit pinned copy
    /// and host verification.
    pub(super) fn execute_device_deferred_on(
        self,
        forward: &CpuForward,
        rows: usize,
        deferred: DeferredRoute<'_>,
        fill: impl FnOnce([DeviceRange<'_>; 2]) -> Result<(), EngError>,
        destination: DeviceRange<'_>,
        health_dst: DeviceRange<'_>,
    ) -> Result<(), EngError> {
        let Visit {
            physical,
            weights,
            controller,
            scratch,
            router,
            bias,
            experts,
            caps,
            ..
        } = self;
        let control = forward.phase_span(Work::Controller);
        fill(scratch.inputs(rows)?)?;
        let activations = {
            let _span = forward.phase_span(Work::MlpControlProject);
            controller.run_written_deferred_on(
                scratch,
                deferred.stream,
                rows,
                (MIX_EPS, forward.math.rms_norm_eps),
                health_dst,
            )?
        };
        drop(control);
        let route = Route {
            physical,
            weights,
            router: &router,
            bias: &bias,
            experts: &experts,
            caps,
        };
        if let Err(err) = route.dispatch_deferred(forward, rows, activations, destination, deferred)
        {
            let _ = deferred.stream.synchronize();
            return Err(err);
        }
        Ok(())
    }
}

/// What routing and expert dispatch read of an admitted visit.
pub(super) struct Route<'a> {
    pub(super) physical: u32,
    pub(super) weights: &'a GgufTextWeights,
    pub(super) router: &'a str,
    pub(super) bias: &'a [f32],
    pub(super) experts: &'a [String; 2],
    pub(super) caps: [f32; 2],
}

impl Route<'_> {
    /// Routes the normalized `activations` and runs their experts; the outputs come back unless
    /// they go to `destination`.
    pub(super) fn dispatch(
        &self,
        forward: &CpuForward,
        rows: usize,
        activations: DeviceRange<'_>,
        destination: Option<DeviceRange<'_>>,
    ) -> Result<Vec<Vec<f32>>, EngError> {
        self.dispatch_after(forward, rows, activations, destination, None)
    }

    /// [`Self::dispatch`] ordered behind `wait_event` on the device expert stream (or host-fenced
    /// before falling back to host routing).
    pub(super) fn dispatch_after(
        &self,
        forward: &CpuForward,
        rows: usize,
        activations: DeviceRange<'_>,
        destination: Option<DeviceRange<'_>>,
        wait_event: Option<&DeviceEvent>,
    ) -> Result<Vec<Vec<f32>>, EngError> {
        let rank = forward.spec.num_experts_per_tok as usize;
        let record_routes = self.weights.observes_experts()
            || std::env::var("FIFI_INKLING_DEBUG_PREFILL_ROUTES").as_deref() == Ok("1");
        let routed = {
            let _span = forward.phase_span(Work::Experts);
            self.weights.route_device_experts(
                self.experts.each_ref().map(String::as_str),
                self.physical,
                (
                    DeviceRoute {
                        router: self.router,
                        bias: self.bias,
                        scale: forward.math.route_scale,
                        rank,
                        hidden: forward.hidden(),
                        activations,
                        wait_event,
                        deferred: None,
                        record_routes,
                    },
                    destination,
                ),
                self.caps,
            )?
        };
        let outputs = match routed {
            Some(routed) => {
                if record_routes {
                    forward.record_prefill_routes(
                        self.physical as usize,
                        routed.picks.chunks_exact(rank),
                    );
                }
                routed.outputs
            }
            None => {
                if let Some(event) = wait_event {
                    event.synchronize()?;
                }
                self.dispatch_host_routes(forward, rows, activations, destination)?
            }
        };
        if outputs.len() != if destination.is_some() { 0 } else { rows } {
            return Err(bad("incorrect Inkling resident MLP output rows"));
        }
        Ok(outputs)
    }

    /// Single-stream deferred-status dispatch on `deferred.stream` into `destination`.
    pub(super) fn dispatch_deferred(
        &self,
        forward: &CpuForward,
        rows: usize,
        activations: DeviceRange<'_>,
        destination: DeviceRange<'_>,
        deferred: DeferredRoute<'_>,
    ) -> Result<(), EngError> {
        let rank = forward.spec.num_experts_per_tok as usize;
        let record_routes = self.weights.observes_experts()
            || std::env::var("FIFI_INKLING_DEBUG_PREFILL_ROUTES").as_deref() == Ok("1");
        let routed = {
            let _span = forward.phase_span(Work::Experts);
            self.weights.route_device_experts(
                self.experts.each_ref().map(String::as_str),
                self.physical,
                (
                    DeviceRoute {
                        router: self.router,
                        bias: self.bias,
                        scale: forward.math.route_scale,
                        rank,
                        hidden: forward.hidden(),
                        activations,
                        wait_event: None,
                        deferred: Some(deferred),
                        record_routes,
                    },
                    Some(destination),
                ),
                self.caps,
            )?
        };
        match routed {
            Some(routed) => {
                if record_routes {
                    forward.record_prefill_routes(
                        self.physical as usize,
                        routed.picks.chunks_exact(rank),
                    );
                }
                if !routed.outputs.is_empty() {
                    return Err(bad("incorrect Inkling resident MLP output rows"));
                }
                Ok(())
            }
            None => {
                deferred.stream.synchronize()?;
                let outputs =
                    self.dispatch_host_routes(forward, rows, activations, Some(destination))?;
                if !outputs.is_empty() {
                    return Err(bad("incorrect Inkling resident MLP output rows"));
                }
                Ok(())
            }
        }
    }

    /// Routes the rows on the host from their logits, then runs their experts on the device.
    fn dispatch_host_routes(
        &self,
        forward: &CpuForward,
        rows: usize,
        activations: DeviceRange<'_>,
        destination: Option<DeviceRange<'_>>,
    ) -> Result<Vec<Vec<f32>>, EngError> {
        let routes = {
            let _span = forward.phase_span(Work::Router);
            let logits = self
                .weights
                .resident_prefill_router_logits(self.router, activations)?;
            forward.route_prefill_logits(self.physical as usize, &logits, self.bias, rows)?
        };
        let ids: Vec<_> = routes
            .iter()
            .map(|route| route.selected.as_slice())
            .collect();
        let outputs = {
            let _span = forward.phase_span(Work::Experts);
            self.weights
                .prefill_device_experts(
                    self.experts.each_ref().map(String::as_str),
                    self.physical,
                    (
                        ExpertPrefillRows::Resident {
                            ids: &ids,
                            hidden: forward.hidden(),
                            activations,
                        },
                        destination,
                    ),
                    self.caps,
                    |row, id| routes[row].weight(id, forward.math.route_scale),
                )?
                .ok_or_else(|| bad("previously admitted Inkling resident MLP experts declined"))?
        };
        Ok(outputs)
    }
}
