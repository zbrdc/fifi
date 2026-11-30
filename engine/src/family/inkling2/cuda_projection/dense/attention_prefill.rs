//! Tile independent attention projections over the idle logits workspace.

use super::{
    DenseGemvCall, DenseGemvShape, DenseStep, ResidentProjection, Slot, bad, dense_gemv_bytes,
    float_bytes,
};
use crate::{
    EngError,
    family::inkling2::cuda_projection::q8_row_reuse,
    kernels::cuda::{CudaContext, DeviceBuffer, DeviceEvent, DeviceRange, DeviceStream},
};

fn finish_borrowed<T>(
    stream: &DeviceStream,
    work: impl FnOnce() -> Result<T, EngError>,
) -> Result<T, EngError> {
    match work() {
        Ok(value) => Ok(value),
        Err(error) => {
            // A launch can fail after earlier kernels were queued against borrowed staging.
            // A failed fence is more important than the original error: reuse is unsafe.
            stream.synchronize()?;
            Err(error)
        }
    }
}

#[derive(Clone, Copy)]
enum DeviceHandoff<'a> {
    Sync,
    Event(&'a DeviceEvent),
    SameStream,
}

/// Runs `project` and reads its host outputs back; without host outputs, follows `handoff`
/// (same-stream no-op, GPU event record, or host stream fence).
fn project_and_read(
    stream: &DeviceStream,
    project: impl FnOnce() -> Result<(), EngError>,
    output: Option<DeviceRange<'_>>,
    handoff: DeviceHandoff<'_>,
) -> Result<Vec<f32>, EngError> {
    let mut bytes = vec![[0; 4]; output.map_or(0, |o| o.bytes()) / 4];
    finish_borrowed(stream, || {
        project()?;
        match output {
            Some(o) => o
                .buffer()
                .read_at(stream, o.offset(), bytes.as_flattened_mut()),
            // Attention reads the sidecar on its own stream or the same unified stream.
            None => match handoff {
                DeviceHandoff::SameStream => Ok(()),
                DeviceHandoff::Event(event) => stream.record(event),
                DeviceHandoff::Sync => stream.synchronize(),
            },
        }
    })?;
    let values: Vec<_> = bytes.into_iter().map(f32::from_ne_bytes).collect();
    if !values.iter().all(|v| v.is_finite()) {
        return Err(bad("CUDA projection produced a nonfinite output"));
    }
    Ok(values)
}

pub(in crate::family::inkling2) struct PrefillProjection<'a> {
    pub(in crate::family::inkling2::cuda_projection) context: &'a CudaContext,
    pub(in crate::family::inkling2::cuda_projection) step: &'a DenseStep,
    pub(in crate::family::inkling2::cuda_projection) weights: [Option<ResidentProjection<'a>>; 8],
    pub(in crate::family::inkling2::cuda_projection) scratch: Option<&'a DeviceBuffer>,
}

impl PrefillProjection<'_> {
    pub(in crate::family::inkling2) fn capacity(
        &self,
        input: [&[f32]; 3],
        keep: &[usize],
    ) -> Result<usize, EngError> {
        self.step.projection_tile_capacity(
            &Layout::new(input, self.weights, keep),
            self.scratch,
            false,
        )
    }

    /// [`Self::capacity`] for device-resident inputs of these widths.
    pub(in crate::family::inkling2) fn capacity_for(
        &self,
        widths: [usize; 3],
        keep: &[usize],
    ) -> Result<usize, EngError> {
        self.step.projection_tile_capacity(
            &Layout::with_widths(widths, self.weights, keep),
            self.scratch,
            true,
        )
    }

    pub(in crate::family::inkling2) fn wait_event(
        &self,
        event: &DeviceEvent,
    ) -> Result<(), EngError> {
        self.step.wait_event(event)
    }

    pub(in crate::family::inkling2) fn stream(&self) -> &DeviceStream {
        self.step.stream()
    }

    #[allow(clippy::type_complexity)]
    pub(in crate::family::inkling2) fn tile(
        &self,
        inputs: &[[&[f32]; 3]],
        keep: &[usize],
    ) -> Result<(Vec<[Vec<f32>; 8]>, DeviceRange<'_>), EngError> {
        let first = inputs
            .first()
            .ok_or_else(|| bad("empty Inkling prefill projection tile"))?;
        let (host, side, _) =
            self.tile_from(Source::Host(inputs), first.map(<[f32]>::len), keep, None, false)?;
        Ok((host, side))
    }

    /// [`Self::tile`] of `rows` rows whose three inputs the device already holds, packed per row
    /// (`widths` summed apart) in `x`. The caller must have finished writing `x`.
    #[allow(clippy::type_complexity)]
    pub(in crate::family::inkling2) fn tile_device(
        &self,
        x: DeviceRange<'_>,
        (rows, widths): (usize, [usize; 3]),
        keep: &[usize],
    ) -> Result<(Vec<[Vec<f32>; 8]>, DeviceRange<'_>), EngError> {
        let (host, side, _) = self.tile_from(Source::Device(x, rows), widths, keep, None, false)?;
        Ok((host, side))
    }

    /// [`Self::tile_device`] with GPU-side event handoff: when no host outputs are read back,
    /// returns `Some(&DeviceEvent)` recorded on the projection stream instead of host-fencing.
    #[allow(clippy::type_complexity)]
    pub(in crate::family::inkling2) fn tile_device_event(
        &self,
        x: DeviceRange<'_>,
        (rows, widths): (usize, [usize; 3]),
        keep: &[usize],
    ) -> Result<(Vec<[Vec<f32>; 8]>, DeviceRange<'_>, Option<&DeviceEvent>), EngError> {
        self.tile_from(Source::Device(x, rows), widths, keep, None, true)
    }

    /// Single-stream [`Self::tile_device`] executing directly on `stream`: when no host outputs
    /// are read back, leaves work queued on `stream` with zero event record and zero host fence.
    #[allow(clippy::type_complexity)]
    pub(in crate::family::inkling2) fn tile_device_on(
        &self,
        stream: &DeviceStream,
        x: DeviceRange<'_>,
        (rows, widths): (usize, [usize; 3]),
        keep: &[usize],
    ) -> Result<(Vec<[Vec<f32>; 8]>, DeviceRange<'_>), EngError> {
        let (host, side, _) =
            self.tile_from(Source::Device(x, rows), widths, keep, Some(stream), false)?;
        Ok((host, side))
    }

    /// Single-stream device-only projection tile: keeps BOTH non-`keep` outputs (e.g. Global
    /// dynamic K/V short-conv tap projections) and `keep` sidecar rows on the device on `stream`
    /// with zero D2H copy and zero host synchronization. Returns `(non_keep_range, side_range)`.
    #[allow(clippy::type_complexity)]
    pub(in crate::family::inkling2) fn tile_device_all_on(
        &self,
        stream: &DeviceStream,
        x: DeviceRange<'_>,
        (rows, widths): (usize, [usize; 3]),
        keep: &[usize],
    ) -> Result<(Option<DeviceRange<'_>>, DeviceRange<'_>), EngError> {
        let layout = Layout::with_widths(widths, self.weights, keep);
        let (host_out, side) = self.step.project_group_tile_device_only(
            self.context,
            stream,
            x,
            rows,
            self.weights,
            &layout,
            self.scratch,
        )?;
        Ok((
            host_out,
            side.ok_or_else(|| bad("missing Inkling attention sidecar"))?,
        ))
    }

    #[allow(clippy::type_complexity)]
    fn tile_from(
        &self,
        source: Source<'_>,
        widths: [usize; 3],
        keep: &[usize],
        caller_stream: Option<&DeviceStream>,
        event_sync: bool,
    ) -> Result<(Vec<[Vec<f32>; 8]>, DeviceRange<'_>, Option<&DeviceEvent>), EngError> {
        let layout = Layout::with_widths(widths, self.weights, keep);
        let rows = source.rows();
        let (values, side, ready) = self.step.project_group_tile(
            self.context,
            source,
            self.weights,
            &layout,
            self.scratch,
            (true, caller_stream, event_sync),
        )?;
        Ok((
            layout.host_rows(&values, rows).collect(),
            side.ok_or_else(|| bad("missing Inkling attention sidecar"))?,
            ready,
        ))
    }
}

/// Where a projection tile's inputs are: host rows, or `rows` rows already on the device.
#[derive(Clone, Copy)]
enum Source<'a> {
    Host(&'a [[&'a [f32]; 3]]),
    Device(DeviceRange<'a>, usize),
}

impl Source<'_> {
    fn rows(self) -> usize {
        match self {
            Self::Host(inputs) => inputs.len(),
            Self::Device(_, rows) => rows,
        }
    }
}

struct Layout<const N: usize> {
    input: [usize; 3],
    host: [usize; N],
    side: [usize; N],
}

impl<const N: usize> Layout<N> {
    fn new(
        inputs: [&[f32]; 3],
        weights: [Option<ResidentProjection<'_>>; N],
        keep: &[usize],
    ) -> Self {
        Self::with_widths(inputs.map(<[f32]>::len), weights, keep)
    }

    fn with_widths(
        input: [usize; 3],
        weights: [Option<ResidentProjection<'_>>; N],
        keep: &[usize],
    ) -> Self {
        let mut host = weights.map(|projection| projection.map_or(0, |p| p.weight.shape[0]));
        let mut side = [0; N];
        for &i in keep {
            side[i] = std::mem::take(&mut host[i]);
        }
        Self { input, host, side }
    }

    /// The `m` host rows of `values`, which are empty when every output stays on the device.
    fn host_rows<'a>(
        &'a self,
        values: &'a [f32],
        m: usize,
    ) -> impl Iterator<Item = [Vec<f32>; N]> + 'a {
        let width: usize = self.host.iter().sum();
        (0..m).map(move |r| {
            let row = &values[r * width..][..width];
            let mut offset = 0;
            self.host.map(|width| {
                let result = row[offset..offset + width].to_vec();
                offset += width;
                result
            })
        })
    }
}

impl DenseStep {
    pub(in crate::family::inkling2::cuda_projection) fn project_group_rows<const N: usize>(
        &self,
        context: &CudaContext,
        inputs: &[[&[f32]; 3]],
        weights: [Option<ResidentProjection<'_>>; N],
        allow_q8_row_reuse: bool,
    ) -> Result<Option<Vec<[Vec<f32>; N]>>, EngError> {
        let Some(first) = inputs.first().filter(|_| inputs.len() > 1) else {
            return Ok(None);
        };
        let layout = Layout::new(*first, weights, &[]);
        let tile = self.projection_tile_capacity(&layout, None, false)?;
        if tile < 2 || layout.host.iter().all(|&n| n == 0) {
            return Ok(None);
        }
        let mut rows = Vec::with_capacity(inputs.len());
        for chunk in inputs.chunks(tile) {
            let (values, _, _) = self.project_group_tile(
                context,
                Source::Host(chunk),
                weights,
                &layout,
                None,
                (allow_q8_row_reuse, None, false),
            )?;
            rows.extend(layout.host_rows(&values, chunk.len()));
        }
        Ok(Some(rows))
    }

    /// Queues a group of prompt projections through [`q8_row_reuse::project_prompt`], the
    /// exact calls with the Q8 row reuse of `stage` when one is named.
    pub(super) fn project_prompt_group(
        &self,
        context: &CudaContext,
        calls: &[DenseGemvCall<'_>],
        stage: Option<&str>,
    ) -> Result<(), EngError> {
        self.project_prompt_group_on(context, &self.stream, calls, stage)
    }

    pub(super) fn project_prompt_group_on(
        &self,
        context: &CudaContext,
        stream: &DeviceStream,
        calls: &[DenseGemvCall<'_>],
        stage: Option<&str>,
    ) -> Result<(), EngError> {
        let exact = stage.map_or(q8_row_reuse::Exact::Plain, q8_row_reuse::Exact::Reuse);
        q8_row_reuse::project_prompt(context, stream, &self.tensor_core, calls, exact)
    }

    pub(in crate::family::inkling2::cuda_projection) fn output_bytes(&self) -> usize {
        self.arena
            .tensor(Slot::Output as usize)
            .map_or(0, |t| t.bytes())
    }

    fn projection_tile_capacity<const N: usize>(
        &self,
        layout: &Layout<N>,
        scratch: Option<&DeviceBuffer>,
        device_input: bool,
    ) -> Result<usize, EngError> {
        let capacity = match scratch {
            Some(buffer) => buffer.bytes(),
            None => self.arena.tensor(Slot::Output as usize)?.bytes(),
        } / size_of::<f32>();
        let inputs = if device_input {
            &[][..]
        } else {
            &layout.input[..]
        };
        let per_row = inputs.iter().chain(&layout.host).chain(&layout.side).sum();
        Ok(capacity
            .checked_div(per_row)
            .unwrap_or(0)
            .min(DenseGemvShape::MAX_ACTIVATION_ROWS))
    }

    #[allow(clippy::type_complexity)]
    fn project_group_tile<'a, const N: usize>(
        &'a self,
        context: &CudaContext,
        source: Source<'_>,
        weights: [Option<ResidentProjection<'_>>; N],
        layout: &Layout<N>,
        scratch: Option<&'a DeviceBuffer>,
        (allow_q8_row_reuse, caller_stream, event_sync): (bool, Option<&DeviceStream>, bool),
    ) -> Result<(Vec<f32>, Option<DeviceRange<'a>>, Option<&'a DeviceEvent>), EngError> {
        let m = source.rows();
        let ld_x: usize = layout.input.iter().sum();
        let shape_differs = match source {
            Source::Host(inputs) => inputs
                .iter()
                .any(|row| row.map(<[f32]>::len) != layout.input),
            Source::Device(x, _) => m == 0 || Some(x.bytes()) != m.checked_mul(ld_x * 4),
        };
        if shape_differs
            || weights
                .iter()
                .flatten()
                .any(|p| layout.input.get(p.input) != Some(&p.weight.shape[1]))
        {
            return Err(bad("batched CUDA attention projection input shape differs"));
        }
        let ld_host: usize = layout.host.iter().sum();
        let ld_side: usize = layout.side.iter().sum();
        let input_words = if matches!(source, Source::Host(_)) {
            m * ld_x
        } else {
            0
        };
        let side_at = input_words + m * ld_host;
        let range = |offset, len| match scratch {
            Some(buffer) => buffer.range(float_bytes(offset)?, float_bytes(len)?),
            None => self.range(Slot::Output, offset, len),
        };
        let input = (input_words > 0)
            .then(|| range(0, input_words))
            .transpose()?;
        // Local visits with Q, K and V on the device leave no host output.
        let output = (ld_host > 0)
            .then(|| range(input_words, m * ld_host))
            .transpose()?;
        let side = (ld_side > 0)
            .then(|| range(side_at, m * ld_side))
            .transpose()?;
        let mut calls = Vec::with_capacity(N);
        for (i, p) in weights
            .into_iter()
            .enumerate()
            .filter_map(|(i, p)| p.map(|p| (i, p)))
        {
            let [rows, cols] = p.weight.shape;
            let (base, widths, ld_y) = if layout.side[i] > 0 {
                (side_at, &layout.side, ld_side)
            } else {
                (input_words, &layout.host, ld_host)
            };
            let output_offset = base + widths[..i].iter().sum::<usize>();
            let shape = DenseGemvShape {
                m,
                rows,
                cols,
                ld_x,
                ld_y,
            };
            let need = dense_gemv_bytes(shape, p.dtype)?;
            let input_offset: usize = layout.input[..p.input].iter().sum();
            let x = match source {
                Source::Host(_) => range(input_offset, need.x / size_of::<f32>())?,
                Source::Device(x, _) => x.slice(float_bytes(input_offset)?, need.x)?,
            };
            calls.push(DenseGemvCall {
                shape,
                dtype: p.dtype,
                w: p.weight.codes.range(0, need.w)?,
                x,
                y: range(output_offset, need.y / size_of::<f32>())?,
            });
        }
        let stream = caller_stream.unwrap_or(&self.stream);
        let project = || {
            let stage = allow_q8_row_reuse.then(|| {
                if layout.side.iter().any(|&n| n > 0) {
                    "qkv_sidecar"
                } else {
                    "qkv"
                }
            });
            self.project_prompt_group_on(context, stream, &calls, stage)
        };
        let (handoff, ready_event) = if caller_stream.is_some()
            && output.is_none()
            && matches!(source, Source::Device(..))
        {
            (DeviceHandoff::SameStream, None)
        } else if event_sync && output.is_none() && matches!(source, Source::Device(..)) {
            (
                DeviceHandoff::Event(&self.sidecar_ready),
                Some(&self.sidecar_ready),
            )
        } else {
            (DeviceHandoff::Sync, None)
        };
        let values = match (source, scratch, input) {
            (Source::Device(..), _, _) => project_and_read(stream, project, output, handoff)?,
            (Source::Host(inputs), Some(buffer), Some(input)) => {
                let mut encoded = Vec::with_capacity(input.bytes());
                for row in inputs.iter().flatten() {
                    if !row.iter().all(|v| v.is_finite()) {
                        return Err(bad("CUDA projection requires finite input"));
                    }
                    encoded.extend(row.iter().flat_map(|v| v.to_ne_bytes()));
                }
                buffer.write_at(stream, input.offset(), &encoded)?;
                project_and_read(stream, project, output, DeviceHandoff::Sync)?
            }
            (Source::Host(inputs), None, Some(input)) => {
                let input_rows: Vec<_> = inputs.iter().flatten().copied().collect();
                self.run_rows_into(context, stream, &input_rows, (input, output), project)?
            }
            (Source::Host(_), _, None) => return Err(bad("missing CUDA projection input")),
        };
        // Either the stream was fenced on the host, left queued on the caller's unified stream,
        // or `sidecar_ready` was recorded behind the projection for cross-stream wait.
        Ok((values, side, ready_event))
    }

    /// Single-stream device-only twin of [`Self::project_group_tile`]: enqueues all projections
    /// on `stream` with zero D2H readback and zero host synchronization, returning `(host_out, side)`.
    #[allow(clippy::type_complexity, clippy::too_many_arguments)]
    fn project_group_tile_device_only<'a, const N: usize>(
        &'a self,
        context: &CudaContext,
        stream: &DeviceStream,
        x: DeviceRange<'_>,
        m: usize,
        weights: [Option<ResidentProjection<'_>>; N],
        layout: &Layout<N>,
        scratch: Option<&'a DeviceBuffer>,
    ) -> Result<(Option<DeviceRange<'a>>, Option<DeviceRange<'a>>), EngError> {
        let ld_x: usize = layout.input.iter().sum();
        if m == 0
            || Some(x.bytes()) != m.checked_mul(ld_x * 4)
            || weights
                .iter()
                .flatten()
                .any(|p| layout.input.get(p.input) != Some(&p.weight.shape[1]))
        {
            return Err(bad("batched CUDA attention projection input shape differs"));
        }
        let ld_host: usize = layout.host.iter().sum();
        let ld_side: usize = layout.side.iter().sum();
        let side_at = m * ld_host;
        let range = |offset, len| match scratch {
            Some(buffer) => buffer.range(float_bytes(offset)?, float_bytes(len)?),
            None => self.range(Slot::Output, offset, len),
        };
        let output = (ld_host > 0)
            .then(|| range(0, m * ld_host))
            .transpose()?;
        let side = (ld_side > 0)
            .then(|| range(side_at, m * ld_side))
            .transpose()?;
        let mut calls = Vec::with_capacity(N);
        for (i, p) in weights
            .into_iter()
            .enumerate()
            .filter_map(|(i, p)| p.map(|p| (i, p)))
        {
            let [rows, cols] = p.weight.shape;
            let (base, widths, ld_y) = if layout.side[i] > 0 {
                (side_at, &layout.side, ld_side)
            } else {
                (0, &layout.host, ld_host)
            };
            let output_offset = base + widths[..i].iter().sum::<usize>();
            let shape = DenseGemvShape {
                m,
                rows,
                cols,
                ld_x,
                ld_y,
            };
            let need = dense_gemv_bytes(shape, p.dtype)?;
            let input_offset: usize = layout.input[..p.input].iter().sum();
            calls.push(DenseGemvCall {
                shape,
                dtype: p.dtype,
                w: p.weight.codes.range(0, need.w)?,
                x: x.slice(float_bytes(input_offset)?, need.x)?,
                y: range(output_offset, need.y / size_of::<f32>())?,
            });
        }
        let stage = Some(if layout.side.iter().any(|&n| n > 0) {
            "qkv_sidecar"
        } else {
            "qkv"
        });
        finish_borrowed(stream, || {
            self.project_prompt_group_on(context, stream, &calls, stage)
        })?;
        Ok((output, side))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        family::inkling2::cuda_projection::{Resident, dense::DensePlan, upload_tensor},
        kernels::cuda::{device_present, resident::dense_gemv::DenseDtype},
        weights::GgufType,
    };

    #[test]
    fn borrowed_stage_fences_work_on_error_before_cold_reuse() {
        if !device_present("Inkling borrowed staging fence") {
            return;
        }
        let context = CudaContext::new().unwrap();
        let stream = context.stream().unwrap();
        let event = context.event().unwrap();
        let stage = context.allocate(4096).unwrap();
        let failed: Result<(), EngError> = finish_borrowed(&stream, || {
            stage.write_at_enqueue(&stream, 0, &[7; 4096])?;
            stream.record(&event)?;
            Err(bad("injected after accepted work"))
        });
        assert!(
            matches!(failed, Err(EngError::Checkpoint(ref s)) if s.contains("injected after accepted work"))
        );
        assert!(
            event.query().unwrap(),
            "failure returned before accepted work completed"
        );
        let cold = context.stream().unwrap();
        stage.write_at(&cold, 0, &[9; 4096]).unwrap();
        let mut output = vec![0; 4096];
        stage.read_at(&cold, 0, &mut output).unwrap();
        assert!(output.iter().all(|&b| b == 9));
    }

    #[test]
    fn attention_projection_tiles_match_scalar_groups() {
        if !device_present("Inkling attention projection tiles") {
            return;
        }
        let context = CudaContext::new().unwrap();
        // Allow exactly three packed token rows in the logits slot.
        let plan = DensePlan::new([3 * (3 * 32 + 17), 32], 32, 4).unwrap();
        let step = DenseStep::new(&context, &plan).unwrap();
        let make = |data: Vec<u8>, rows| Resident {
            codes: upload_tensor(&context, &data).unwrap(),
            shape: [rows, 32],
        };
        let f32 = make(
            (0..7 * 32)
                .flat_map(|i| (((i % 13) as f32 - 7.0) * 0.125).to_ne_bytes())
                .collect(),
            7,
        );
        let bf16 = make(
            (0..5 * 32)
                .flat_map(|i| {
                    half::bf16::from_f32((i % 19) as f32 * -0.03125)
                        .to_bits()
                        .to_ne_bytes()
                })
                .collect(),
            5,
        );
        let q8 = make(
            (0..5)
                .flat_map(|row| {
                    [0, 0x30]
                        .into_iter()
                        .chain((0..32).map(move |i| (i + row) * 3))
                })
                .collect(),
            5,
        );
        let weights = [
            Some(ResidentProjection {
                weight: &f32,
                dtype: DenseDtype::F32,
                input: 2,
            }),
            None,
            Some(ResidentProjection {
                weight: &bf16,
                dtype: DenseDtype::Bf16,
                input: 0,
            }),
            Some(ResidentProjection {
                weight: &q8,
                dtype: DenseDtype::PackedGguf(GgufType::Q80),
                input: 0,
            }),
        ];
        let values: Vec<_> = (0..7)
            .map(|r| {
                std::array::from_fn(|p| {
                    std::array::from_fn::<_, 32, _>(|c| {
                        ((r * 17 + p * 23 + c * 7) % 53) as f32 * 0.125
                    })
                })
            })
            .collect();
        let input: Vec<_> = values
            .iter()
            .map(|row| row.each_ref().map(|v| v.as_slice()))
            .collect();
        let scalar: Vec<_> = input
            .iter()
            .map(|&row| step.project_group(&context, row, weights).unwrap())
            .collect();
        let tiled = step
            .project_group_rows(&context, &input, weights, true)
            .unwrap()
            .unwrap();
        assert_eq!(tiled, scalar);
        let scratch = context.allocate(7 * (3 * 32 + 17) * 4).unwrap();
        let layout = Layout::new(input[0], weights, &[]);
        assert_eq!(
            step.projection_tile_capacity(&layout, Some(&scratch), false)
                .unwrap(),
            7
        );
        let (values, side, _) = step
            .project_group_tile(
                &context,
                Source::Host(&input),
                weights,
                &layout,
                Some(&scratch),
                (true, None, false),
            )
            .unwrap();
        assert!(side.is_none());
        assert_eq!(
            layout.host_rows(&values, scalar.len()).collect::<Vec<_>>(),
            scalar
        );
        // The cold expert path overwrites the stage with new weights after attention.
        let cold: Vec<_> = (0..7 * 32)
            .flat_map(|i| (((i % 17) as f32 - 8.0) * 0.25).to_ne_bytes())
            .collect();
        context.upload_at(&scratch, 0, &cold).unwrap();
        let cold_resident = make(cold, 7);
        assert_eq!(
            step.project_buffer(&context, &scratch, [7, 32], input[0][0])
                .unwrap(),
            step.project(&context, &cold_resident, input[0][0]).unwrap()
        );
        assert!(
            step.project_group_rows(&context, &input[..1], weights, true)
                .unwrap()
                .is_none()
        );
    }
}
