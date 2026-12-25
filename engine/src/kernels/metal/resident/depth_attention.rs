//! The resident attention-residual depth stream on Metal: mix, seal, add, norm and state copy.
//!
//! Matches the contract of the CUDA adapter's `resident/depth_attention.rs`: a stream state packs
//! the current row and then `blocks` sealed rows, `width` floats each. `health` is one float per
//! dispatch. The kernel leaves the health float alone for finite inputs and outputs. For a
//! non-finite input or output, the kernel sets the health float to quiet NaN (`0x7fc0_0000`). Every
//! refusal happens before any native dispatch and leaves every buffer intact.

#[cfg(test)]
mod tests;

use std::mem::size_of;

use crate::EngError;

use super::super::context::{Grid, Shared};
use super::super::frame::Frame;
use super::super::native::Binding;
use super::super::{DeviceRange, MetalContext};
use super::{RANGE_ALIGN, overlaps, require_range};

const SOURCE: &str = include_str!("../native/depth_attention.metal");
const MIX_KERNEL: &str = "depth_attention_mix";
const SEAL_KERNEL: &str = "depth_attention_seal";
const ADD_KERNEL: &str = "depth_attention_add";
const NORM_KERNEL: &str = "depth_attention_norm";
const NORM_CAT_KERNEL: &str = "depth_attention_norm_cat";
const COPY_KERNEL: &str = "depth_attention_copy";
const CONTROL_NORM_KERNEL: &str = "depth_attention_control_norm";

const THREADS: usize = 256;
const F32: usize = size_of::<f32>();

/// Largest `blocks` of a stream state: the mix reads this many sealed rows and the current row.
pub(crate) const MAX_BLOCKS: usize = 63;
/// Largest number of jobs of one [`Frame::depth_attention_mix_jobs`] call.
pub(crate) const MAX_MIX_JOBS: usize = 8;
/// Largest number of rows of one [`Frame::depth_attention_norm_rows`] call.
pub(crate) const MAX_NORM_ROWS: usize = 8;
/// Largest number of states one dispatch takes (one threadgroup per state).
pub(crate) const MAX_STATES: usize = 65_535;
const MAX_WIDTH: usize = 8_192;

const FLAG_HAS_QUERY: u32 = 1;
const FLAG_HAS_GAMMA: u32 = 2;

/// `rows` stream states, each starting `stride` rows of the width after the previous one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct States {
    pub(crate) rows: usize,
    pub(crate) stride: usize,
}

impl States {
    /// One state of `used` rows.
    pub(crate) fn one(used: usize) -> Self {
        Self {
            rows: 1,
            stride: used,
        }
    }

    /// Bytes from the first state's start to the end of the last state's `used` rows.
    pub(crate) fn bytes(self, used: usize, width: usize) -> Option<usize> {
        if !(1..=MAX_STATES).contains(&self.rows)
            || self.stride < used
            || u32::try_from(self.stride).is_err()
        {
            return None;
        }
        ((self.rows - 1) * self.stride)
            .checked_add(used)?
            .checked_mul(width)?
            .checked_mul(F32)
    }
}

/// The ranges of a single-state mix dispatch.
pub(crate) struct MixCall<'a> {
    pub(crate) state: DeviceRange<'a>,
    pub(crate) query: DeviceRange<'a>,
    pub(crate) out: DeviceRange<'a>,
    pub(crate) health: DeviceRange<'a>,
}

/// One mix job of [`Frame::depth_attention_mix_jobs`].
pub(crate) struct MixJob<'a> {
    pub(crate) state: DeviceRange<'a>,
    pub(crate) query: DeviceRange<'a>,
    pub(crate) out: DeviceRange<'a>,
    pub(crate) first_block: usize,
    pub(crate) blocks: usize,
}

/// The shape of a single-state mix dispatch.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct MixShape {
    pub(crate) first_block: usize,
    pub(crate) blocks: usize,
    pub(crate) width: usize,
    pub(crate) eps: f32,
}

/// The shape of a seal dispatch.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct StreamShape {
    pub(crate) blocks: usize,
    pub(crate) width: usize,
    pub(crate) eps: f32,
}

/// The ranges of a seal dispatch. `state` must hold `blocks + 2` rows per state.
pub(crate) struct SealCall<'a> {
    pub(crate) state: DeviceRange<'a>,
    pub(crate) next: DeviceRange<'a>,
    pub(crate) health: DeviceRange<'a>,
}

/// The ranges of an add dispatch.
pub(crate) struct AddCall<'a> {
    pub(crate) state: DeviceRange<'a>,
    pub(crate) row: DeviceRange<'a>,
    pub(crate) health: DeviceRange<'a>,
}

/// The ranges of a multi-state mix dispatch.
pub(crate) struct MixStatesCall<'a> {
    pub(crate) state: DeviceRange<'a>,
    pub(crate) query: Option<DeviceRange<'a>>,
    pub(crate) gamma: Option<DeviceRange<'a>>,
    pub(crate) out: DeviceRange<'a>,
    pub(crate) health: DeviceRange<'a>,
}

/// The shape of a multi-state mix dispatch. Output rows are `out_stride` floats apart.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct MixStatesShape {
    pub(crate) first_block: usize,
    pub(crate) blocks: usize,
    pub(crate) width: usize,
    pub(crate) out_stride: usize,
    pub(crate) mix_eps: f32,
    pub(crate) norm_eps: f32,
}

/// The ranges of one row norm dispatch: `dst = src * rms_scale(src)`.
pub(crate) struct NormCall<'a> {
    pub(crate) src: DeviceRange<'a>,
    pub(crate) dst: DeviceRange<'a>,
    pub(crate) health: DeviceRange<'a>,
}

/// Multi-row RMS norm + 2-way concatenation into `[rows, 2 * width]` for controller gates.
pub(crate) struct NormCatCall<'a> {
    pub(crate) src_a: DeviceRange<'a>,
    pub(crate) src_b: DeviceRange<'a>,
    pub(crate) dst: DeviceRange<'a>,
    pub(crate) health: DeviceRange<'a>,
}

/// Fused cross-pass controller apply + RMS norm with `gamma`:
/// `v = (x - tanh(forget) * x) + tanh(gain) * msg`, `out = rms_norm(v, eps) * gamma`.
pub(crate) struct ControlNormCall<'a> {
    pub(crate) x: DeviceRange<'a>,
    pub(crate) msg: DeviceRange<'a>,
    pub(crate) gain: DeviceRange<'a>,
    pub(crate) forget: DeviceRange<'a>,
    pub(crate) gamma: DeviceRange<'a>,
    pub(crate) out: DeviceRange<'a>,
    pub(crate) health: DeviceRange<'a>,
}

fn check_shape(
    what: &str,
    first_block: usize,
    blocks: usize,
    width: usize,
    eps: f32,
) -> Result<(), EngError> {
    if first_block <= blocks
        && blocks <= MAX_BLOCKS
        && (1..=MAX_WIDTH).contains(&width)
        && eps.is_finite()
        && eps > 0.0
    {
        return Ok(());
    }
    Err(EngError::BadRequest(format!(
        "the Metal depth stream {what} takes first_block <= blocks <= {MAX_BLOCKS}, 1 to \
         {MAX_WIDTH} columns and a finite positive eps, got first_block {first_block}, blocks \
         {blocks}, width {width}, eps {eps}"
    )))
}

fn state_bytes(states: States, used: usize, width: usize) -> Result<usize, EngError> {
    states.bytes(used, width).ok_or_else(|| {
        EngError::BadRequest(format!(
            "the Metal depth stream takes 1 to {MAX_STATES} states at least {used} rows apart, \
             got {} states {} rows apart",
            states.rows, states.stride
        ))
    })
}

fn check_exact(
    shared: &Shared,
    name: &'static str,
    range: &DeviceRange<'_>,
    bytes: usize,
) -> Result<(), EngError> {
    require_range(shared, name, range, bytes, RANGE_ALIGN)?;
    if range.bytes() == bytes {
        return Ok(());
    }
    Err(EngError::BadRequest(format!(
        "the Metal {name} range holds {} bytes but the call needs exactly {bytes}",
        range.bytes()
    )))
}

fn check_apart(
    a_name: &str,
    a: &DeviceRange<'_>,
    b_name: &str,
    b: &DeviceRange<'_>,
) -> Result<(), EngError> {
    if overlaps(a, b) {
        return Err(EngError::BadRequest(format!(
            "the Metal {a_name} range overlaps the {b_name} range"
        )));
    }
    Ok(())
}

fn mix_param_bytes(shape: MixStatesShape, states: States, flags: u32) -> [u8; 32] {
    let mut bytes = [0u8; 32];
    bytes[0..4].copy_from_slice(&(shape.first_block as u32).to_le_bytes());
    bytes[4..8].copy_from_slice(&(shape.blocks as u32).to_le_bytes());
    bytes[8..12].copy_from_slice(&(shape.width as u32).to_le_bytes());
    bytes[12..16].copy_from_slice(&(states.stride as u32).to_le_bytes());
    bytes[16..20].copy_from_slice(&(shape.out_stride as u32).to_le_bytes());
    bytes[20..24].copy_from_slice(&flags.to_le_bytes());
    bytes[24..28].copy_from_slice(&shape.mix_eps.to_le_bytes());
    bytes[28..32].copy_from_slice(&shape.norm_eps.to_le_bytes());
    bytes
}

impl MetalContext {
    pub(crate) fn depth_attention_mix(
        &self,
        call: MixCall<'_>,
        shape: MixShape,
    ) -> Result<(), EngError> {
        let mut frame = self.frame();
        frame.depth_attention_mix(call, shape)?;
        frame.drain().map(|_| ())
    }

    pub(crate) fn depth_attention_mix_states(
        &self,
        call: MixStatesCall<'_>,
        shape: MixStatesShape,
        states: States,
    ) -> Result<(), EngError> {
        let mut frame = self.frame();
        frame.depth_attention_mix_states(call, shape, states)?;
        frame.drain().map(|_| ())
    }

    pub(crate) fn depth_attention_mix_jobs(
        &self,
        jobs: &[MixJob<'_>],
        health: &DeviceRange<'_>,
        shape: (usize, f32),
    ) -> Result<(), EngError> {
        let mut frame = self.frame();
        frame.depth_attention_mix_jobs(jobs, health, shape)?;
        frame.drain().map(|_| ())
    }

    pub(crate) fn depth_attention_seal(
        &self,
        call: SealCall<'_>,
        shape: StreamShape,
    ) -> Result<(), EngError> {
        let mut frame = self.frame();
        frame.depth_attention_seal(call, shape)?;
        frame.drain().map(|_| ())
    }

    pub(crate) fn depth_attention_seal_states(
        &self,
        call: SealCall<'_>,
        shape: StreamShape,
        states: States,
    ) -> Result<(), EngError> {
        let mut frame = self.frame();
        frame.depth_attention_seal_states(call, shape, states)?;
        frame.drain().map(|_| ())
    }

    pub(crate) fn depth_attention_add(
        &self,
        call: AddCall<'_>,
        width: usize,
    ) -> Result<(), EngError> {
        let mut frame = self.frame();
        frame.depth_attention_add(call, width)?;
        frame.drain().map(|_| ())
    }

    pub(crate) fn depth_attention_add_states(
        &self,
        call: AddCall<'_>,
        width: usize,
        states: States,
    ) -> Result<(), EngError> {
        let mut frame = self.frame();
        frame.depth_attention_add_states(call, width, states)?;
        frame.drain().map(|_| ())
    }

    pub(crate) fn depth_attention_norm_rows(
        &self,
        rows: &[NormCall<'_>],
        shape: (usize, f32),
    ) -> Result<(), EngError> {
        let mut frame = self.frame();
        frame.depth_attention_norm_rows(rows, shape)?;
        frame.drain().map(|_| ())
    }

    pub(crate) fn copy_device(
        &self,
        src: DeviceRange<'_>,
        dst: DeviceRange<'_>,
    ) -> Result<(), EngError> {
        let mut frame = self.frame();
        frame.copy_device(src, dst)?;
        frame.drain().map(|_| ())
    }
}

impl Frame {
    pub(crate) fn depth_attention_mix(
        &mut self,
        call: MixCall<'_>,
        shape: MixShape,
    ) -> Result<(), EngError> {
        self.depth_attention_mix_states(
            MixStatesCall {
                state: call.state,
                query: Some(call.query),
                gamma: None,
                out: call.out,
                health: call.health,
            },
            MixStatesShape {
                first_block: shape.first_block,
                blocks: shape.blocks,
                width: shape.width,
                out_stride: shape.width,
                mix_eps: shape.eps,
                norm_eps: 1.0,
            },
            States::one(shape.blocks + 1),
        )
    }

    pub(crate) fn depth_attention_mix_states(
        &mut self,
        call: MixStatesCall<'_>,
        shape: MixStatesShape,
        states: States,
    ) -> Result<(), EngError> {
        let shared = self.shared();
        let mix_eps = if call.query.is_some() {
            shape.mix_eps
        } else {
            1.0
        };
        let norm_eps = if call.gamma.is_some() {
            shape.norm_eps
        } else {
            1.0
        };
        check_shape("mix", shape.first_block, shape.blocks, shape.width, mix_eps)?;
        check_shape("mix norm", 0, 0, shape.width, norm_eps)?;
        if shape.out_stride < shape.width || u32::try_from(shape.out_stride).is_err() {
            return Err(EngError::BadRequest(format!(
                "the Metal depth stream mix takes an output stride of at least the width, got {} \
                 for {} columns",
                shape.out_stride, shape.width
            )));
        }
        let row = shape.width * F32;
        let state_len = state_bytes(states, shape.blocks + 1, shape.width)?;
        let out_len = ((states.rows - 1) * shape.out_stride + shape.width) * F32;
        check_exact(shared, "depth stream state", &call.state, state_len)?;
        if let Some(q) = &call.query {
            check_exact(shared, "query", q, row)?;
        }
        if let Some(g) = &call.gamma {
            check_exact(shared, "gamma", g, row)?;
        }
        check_exact(shared, "depth stream mix output", &call.out, out_len)?;
        check_exact(shared, "depth stream health", &call.health, F32)?;
        check_apart(
            "depth stream mix output",
            &call.out,
            "depth stream health",
            &call.health,
        )?;
        for (name, read) in [
            ("depth stream state", Some(&call.state)),
            ("query", call.query.as_ref()),
            ("gamma", call.gamma.as_ref()),
        ] {
            if let Some(read) = read {
                check_apart("depth stream mix output", &call.out, name, read)?;
                check_apart("depth stream health", &call.health, name, read)?;
            }
        }

        let flags = (if call.query.is_some() {
            FLAG_HAS_QUERY
        } else {
            0
        }) | (if call.gamma.is_some() {
            FLAG_HAS_GAMMA
        } else {
            0
        });
        let bound: [Binding; 5] = [
            call.state.binding(),
            call.query.unwrap_or(call.state).binding(),
            call.gamma.unwrap_or(call.state).binding(),
            call.out.binding(),
            call.health.binding(),
        ];
        let params = mix_param_bytes(shape, states, flags);
        let kernel = shared.kernel(MIX_KERNEL, SOURCE)?;
        let grid: Grid = [THREADS, states.rows, 1];
        self.encode(&kernel, &bound, &params, grid, [THREADS, 1, 1], 1)
    }

    pub(crate) fn depth_attention_mix_jobs(
        &mut self,
        jobs: &[MixJob<'_>],
        health: &DeviceRange<'_>,
        (width, eps): (usize, f32),
    ) -> Result<(), EngError> {
        if !(1..=MAX_MIX_JOBS).contains(&jobs.len()) {
            return Err(EngError::BadRequest(format!(
                "the Metal depth stream mix takes 1 to {MAX_MIX_JOBS} jobs per launch, got {}",
                jobs.len()
            )));
        }
        let shared = self.shared();
        let row = width * F32;
        check_exact(shared, "depth stream health", health, F32)?;
        for job in jobs {
            check_shape("mix", job.first_block, job.blocks, width, eps)?;
            let state_len = (job.blocks + 1) * row;
            check_exact(shared, "depth stream state", &job.state, state_len)?;
            check_exact(shared, "depth stream query", &job.query, row)?;
            check_exact(shared, "depth stream mix output", &job.out, row)?;
            check_apart(
                "depth stream state",
                &job.state,
                "depth stream query",
                &job.query,
            )?;
        }
        for (at, job) in jobs.iter().enumerate() {
            check_apart(
                "depth stream health",
                health,
                "depth stream state",
                &job.state,
            )?;
            check_apart(
                "depth stream health",
                health,
                "depth stream query",
                &job.query,
            )?;
            check_apart(
                "depth stream health",
                health,
                "depth stream mix output",
                &job.out,
            )?;
            for (other_at, other) in jobs.iter().enumerate() {
                check_apart(
                    "depth stream mix output",
                    &job.out,
                    "depth stream state",
                    &other.state,
                )?;
                check_apart(
                    "depth stream mix output",
                    &job.out,
                    "depth stream query",
                    &other.query,
                )?;
                if at != other_at {
                    check_apart(
                        "depth stream mix output",
                        &job.out,
                        "depth stream mix output",
                        &other.out,
                    )?;
                }
            }
        }
        let kernel = shared.kernel(MIX_KERNEL, SOURCE)?;
        for job in jobs {
            let shape = MixStatesShape {
                first_block: job.first_block,
                blocks: job.blocks,
                width,
                out_stride: width,
                mix_eps: eps,
                norm_eps: 1.0,
            };
            let states = States::one(job.blocks + 1);
            let bound: [Binding; 5] = [
                job.state.binding(),
                job.query.binding(),
                job.state.binding(),
                job.out.binding(),
                health.binding(),
            ];
            let params = mix_param_bytes(shape, states, FLAG_HAS_QUERY);
            self.encode(
                &kernel,
                &bound,
                &params,
                [THREADS, 1, 1],
                [THREADS, 1, 1],
                1,
            )?;
        }
        Ok(())
    }

    pub(crate) fn depth_attention_seal(
        &mut self,
        call: SealCall<'_>,
        shape: StreamShape,
    ) -> Result<(), EngError> {
        self.depth_attention_seal_states(call, shape, States::one(shape.blocks + 2))
    }

    pub(crate) fn depth_attention_seal_states(
        &mut self,
        call: SealCall<'_>,
        shape: StreamShape,
        states: States,
    ) -> Result<(), EngError> {
        if shape.blocks >= MAX_BLOCKS {
            return Err(EngError::BadRequest(format!(
                "the Metal depth stream seal takes blocks < {MAX_BLOCKS}, got {}",
                shape.blocks
            )));
        }
        check_shape("seal", 0, shape.blocks, shape.width, shape.eps)?;
        let shared = self.shared();
        let row = shape.width * F32;
        let state_len = state_bytes(states, shape.blocks + 2, shape.width)?;
        let next_len = states.rows * row;
        check_exact(shared, "depth stream state", &call.state, state_len)?;
        check_exact(shared, "depth stream next row", &call.next, next_len)?;
        check_exact(shared, "depth stream health", &call.health, F32)?;
        check_apart(
            "depth stream state",
            &call.state,
            "depth stream next row",
            &call.next,
        )?;
        check_apart(
            "depth stream state",
            &call.state,
            "depth stream health",
            &call.health,
        )?;
        check_apart(
            "depth stream health",
            &call.health,
            "depth stream next row",
            &call.next,
        )?;

        let mut params = [0u8; 16];
        params[0..4].copy_from_slice(&(shape.blocks as u32).to_le_bytes());
        params[4..8].copy_from_slice(&(shape.width as u32).to_le_bytes());
        params[8..12].copy_from_slice(&(states.stride as u32).to_le_bytes());
        params[12..16].copy_from_slice(&shape.eps.to_le_bytes());
        let bound = [
            call.state.binding(),
            call.next.binding(),
            call.health.binding(),
        ];
        let kernel = shared.kernel(SEAL_KERNEL, SOURCE)?;
        self.encode(
            &kernel,
            &bound,
            &params,
            [THREADS, states.rows, 1],
            [THREADS, 1, 1],
            1,
        )
    }

    pub(crate) fn depth_attention_add(
        &mut self,
        call: AddCall<'_>,
        width: usize,
    ) -> Result<(), EngError> {
        self.depth_attention_add_states(call, width, States::one(1))
    }

    pub(crate) fn depth_attention_add_states(
        &mut self,
        call: AddCall<'_>,
        width: usize,
        states: States,
    ) -> Result<(), EngError> {
        check_shape("add", 0, 0, width, 1.0)?;
        let shared = self.shared();
        let state_len = state_bytes(states, 1, width)?;
        let row_len = states.rows * width * F32;
        check_exact(shared, "depth stream state", &call.state, state_len)?;
        check_exact(shared, "depth stream addend row", &call.row, row_len)?;
        check_exact(shared, "depth stream health", &call.health, F32)?;
        check_apart(
            "depth stream state",
            &call.state,
            "depth stream addend row",
            &call.row,
        )?;
        check_apart(
            "depth stream state",
            &call.state,
            "depth stream health",
            &call.health,
        )?;
        check_apart(
            "depth stream health",
            &call.health,
            "depth stream addend row",
            &call.row,
        )?;

        let mut params = [0u8; 8];
        params[0..4].copy_from_slice(&(width as u32).to_le_bytes());
        params[4..8].copy_from_slice(&(states.stride as u32).to_le_bytes());
        let bound = [
            call.state.binding(),
            call.row.binding(),
            call.health.binding(),
        ];
        let kernel = shared.kernel(ADD_KERNEL, SOURCE)?;
        self.encode(
            &kernel,
            &bound,
            &params,
            [THREADS, states.rows, 1],
            [THREADS, 1, 1],
            1,
        )
    }

    pub(crate) fn depth_attention_norm_rows(
        &mut self,
        rows: &[NormCall<'_>],
        (width, eps): (usize, f32),
    ) -> Result<(), EngError> {
        if !(1..=MAX_NORM_ROWS).contains(&rows.len()) {
            return Err(EngError::BadRequest(format!(
                "the Metal depth stream norm takes 1 to {MAX_NORM_ROWS} rows per launch, got {}",
                rows.len()
            )));
        }
        check_shape("norm", 0, 0, width, eps)?;
        let shared = self.shared();
        let row = width * F32;
        for call in rows {
            check_exact(shared, "depth stream norm source", &call.src, row)?;
            check_exact(shared, "depth stream norm output", &call.dst, row)?;
            check_exact(shared, "depth stream health", &call.health, F32)?;
        }
        for (at, call) in rows.iter().enumerate() {
            for (other_at, other) in rows.iter().enumerate() {
                check_apart(
                    "depth stream norm output",
                    &call.dst,
                    "depth stream norm source",
                    &other.src,
                )?;
                check_apart(
                    "depth stream health",
                    &call.health,
                    "depth stream norm source",
                    &other.src,
                )?;
                check_apart(
                    "depth stream health",
                    &call.health,
                    "depth stream norm output",
                    &other.dst,
                )?;
                if at != other_at {
                    check_apart(
                        "depth stream norm output",
                        &call.dst,
                        "depth stream norm output",
                        &other.dst,
                    )?;
                }
            }
        }
        let mut params = [0u8; 8];
        params[0..4].copy_from_slice(&(width as u32).to_le_bytes());
        params[4..8].copy_from_slice(&eps.to_le_bytes());
        let kernel = shared.kernel(NORM_KERNEL, SOURCE)?;
        for call in rows {
            let bound = [
                call.src.binding(),
                call.dst.binding(),
                call.health.binding(),
            ];
            self.encode(
                &kernel,
                &bound,
                &params,
                [THREADS, 1, 1],
                [THREADS, 1, 1],
                1,
            )?;
        }
        Ok(())
    }

    /// Bitwise 32-bit word copy between two non-overlapping device ranges of equal byte length.
    pub(crate) fn copy_device(
        &mut self,
        src: DeviceRange<'_>,
        dst: DeviceRange<'_>,
    ) -> Result<(), EngError> {
        let bytes = src.bytes();
        if bytes == 0 || bytes != dst.bytes() || !bytes.is_multiple_of(RANGE_ALIGN) {
            return Err(EngError::BadRequest(format!(
                "the Metal device copy needs matching non-zero 4-byte-aligned ranges, got src \
                 {bytes} bytes and dst {} bytes",
                dst.bytes()
            )));
        }
        let words = bytes / F32;
        if u32::try_from(words).is_err() {
            return Err(EngError::BadRequest(format!(
                "the Metal device copy exceeds u32 word count: {words}"
            )));
        }
        let shared = self.shared();
        require_range(shared, "copy src", &src, bytes, RANGE_ALIGN)?;
        require_range(shared, "copy dst", &dst, bytes, RANGE_ALIGN)?;
        check_apart("copy src", &src, "copy dst", &dst)?;
        let params = (words as u32).to_le_bytes();
        let bound = [src.binding(), dst.binding()];
        let kernel = shared.kernel(COPY_KERNEL, SOURCE)?;
        let grid_x = words.div_ceil(THREADS) * THREADS;
        self.encode(&kernel, &bound, &params, [grid_x, 1, 1], [THREADS, 1, 1], 1)
    }

    /// Encodes multi-row RMS norm + 2-way concatenation into `[rows, 2 * width]`.
    pub(crate) fn depth_attention_norm_cat(
        &mut self,
        call: NormCatCall<'_>,
        width: usize,
        eps: f32,
        rows: usize,
    ) -> Result<(), EngError> {
        check_shape("norm_cat", 0, 0, width, eps)?;
        if !(1..=MAX_STATES).contains(&rows) {
            return Err(EngError::BadRequest(format!(
                "the Metal depth stream norm_cat takes 1 to {MAX_STATES} rows, got {rows}"
            )));
        }
        let shared = self.shared();
        let src_bytes = rows
            .checked_mul(width)
            .and_then(|v| v.checked_mul(F32))
            .ok_or_else(|| {
                EngError::BadRequest("depth stream norm_cat size overflow".to_owned())
            })?;
        let dst_bytes = src_bytes
            .checked_mul(2)
            .ok_or_else(|| EngError::BadRequest("depth stream norm_cat dst overflow".to_owned()))?;
        check_exact(shared, "norm_cat src_a", &call.src_a, src_bytes)?;
        check_exact(shared, "norm_cat src_b", &call.src_b, src_bytes)?;
        check_exact(shared, "norm_cat dst", &call.dst, dst_bytes)?;
        check_exact(shared, "norm_cat health", &call.health, F32)?;
        check_apart("norm_cat dst", &call.dst, "norm_cat src_a", &call.src_a)?;
        check_apart("norm_cat dst", &call.dst, "norm_cat src_b", &call.src_b)?;
        check_apart("norm_cat dst", &call.dst, "norm_cat health", &call.health)?;
        check_apart(
            "norm_cat health",
            &call.health,
            "norm_cat src_a",
            &call.src_a,
        )?;
        check_apart(
            "norm_cat health",
            &call.health,
            "norm_cat src_b",
            &call.src_b,
        )?;
        let mut params = [0u8; 8];
        params[0..4].copy_from_slice(&(width as u32).to_le_bytes());
        params[4..8].copy_from_slice(&eps.to_le_bytes());
        let bound = [
            call.src_a.binding(),
            call.src_b.binding(),
            call.dst.binding(),
            call.health.binding(),
        ];
        let kernel = shared.kernel(NORM_CAT_KERNEL, SOURCE)?;
        self.encode(
            &kernel,
            &bound,
            &params,
            [THREADS, rows, 2],
            [THREADS, 1, 1],
            1,
        )
    }

    /// Encodes fused cross-pass controller apply + RMS norm with `gamma` for one row.
    pub(crate) fn depth_attention_control_norm(
        &mut self,
        call: ControlNormCall<'_>,
        width: usize,
        eps: f32,
    ) -> Result<(), EngError> {
        self.depth_attention_control_norm_rows(call, width, eps, 1)
    }

    /// Encodes fused cross-pass controller apply + RMS norm with `gamma` across `rows` rows.
    pub(crate) fn depth_attention_control_norm_rows(
        &mut self,
        call: ControlNormCall<'_>,
        width: usize,
        eps: f32,
        rows: usize,
    ) -> Result<(), EngError> {
        check_shape("control_norm", 0, 0, width, eps)?;
        if !(1..=MAX_STATES).contains(&rows) {
            return Err(EngError::BadRequest(format!(
                "the Metal depth stream control_norm takes 1 to {MAX_STATES} rows, got {rows}"
            )));
        }
        let shared = self.shared();
        let row = width * F32;
        let mat = rows
            .checked_mul(row)
            .ok_or_else(|| EngError::BadRequest("depth stream control_norm overflow".to_owned()))?;
        check_exact(shared, "control_norm x", &call.x, mat)?;
        check_exact(shared, "control_norm msg", &call.msg, mat)?;
        check_exact(shared, "control_norm gain", &call.gain, mat)?;
        check_exact(shared, "control_norm forget", &call.forget, mat)?;
        check_exact(shared, "control_norm gamma", &call.gamma, row)?;
        check_exact(shared, "control_norm out", &call.out, mat)?;
        check_exact(shared, "control_norm health", &call.health, F32)?;
        check_apart(
            "control_norm out",
            &call.out,
            "control_norm health",
            &call.health,
        )?;
        for (name, r) in [
            ("x", &call.x),
            ("msg", &call.msg),
            ("gain", &call.gain),
            ("forget", &call.forget),
            ("gamma", &call.gamma),
        ] {
            check_apart("control_norm out", &call.out, name, r)?;
            check_apart("control_norm health", &call.health, name, r)?;
        }
        let mut params = [0u8; 8];
        params[0..4].copy_from_slice(&(width as u32).to_le_bytes());
        params[4..8].copy_from_slice(&eps.to_le_bytes());
        let bound = [
            call.x.binding(),
            call.msg.binding(),
            call.gain.binding(),
            call.forget.binding(),
            call.gamma.binding(),
            call.out.binding(),
            call.health.binding(),
        ];
        let kernel = shared.kernel(CONTROL_NORM_KERNEL, SOURCE)?;
        self.encode(
            &kernel,
            &bound,
            &params,
            [THREADS, rows, 1],
            [THREADS, 1, 1],
            1,
        )
    }
}
