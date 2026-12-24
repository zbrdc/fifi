//! Property campaign for the Inkling NVFP4 cooperative down projection.
//!
//! Invariant: `DenseGroupPolicy::nvfp4_down_coop` is a pure performance switch. The following
//! holds for every generated expert call and every generated policy. The production
//! `gguf_moe_scheduled` path returns bits identical to the same call with the cooperative bit
//! clear. It dispatches exactly the kernel the dispatch model predicts. It stays inside a
//! first-order rounding bound of an independent f64 reference. It leaves its inputs
//! unchanged. The context reports the policy the model set.
//!
//! References, none of which shares code with the cooperative kernel:
//! - the pre-existing split path without the cooperative kernel, run once per case (bit parity).
//! - an f64 host reference of the whole call, written from the NVFP4 layout and the expert
//!   activation. The reference measures the numerical accuracy of both kernels, and not only
//!   their equality.
//! - a dispatch model of the documented launch guard, checked against a kernel-launch witness
//!   that records the registered kernel name and grid of every launch.
//!
//! The launch guard admits one geometry for the cooperative kernel (`m == 8`, `cols == 1152`,
//! `rows == 2304`, `ld_x == 1152`). The campaign therefore varies what the guard does not fix.
//! It also adds other geometries the production path serves, where the bit must change nothing
//! and neither down-projection kernel may be launched. It is a production-method device
//! campaign. It is not a served-path or a combined-stack campaign.

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::io::{Read as _, Seek as _, SeekFrom};
use std::rc::Rc;
use std::time::Duration;

use proptest::prelude::*;
use proptest::strategy::ValueTree;
use proptest::test_runner::{Config, RngSeed, TestCaseError, TestError, TestRunner};

use super::digest::SequenceDigest;
use super::model::{SequenceModel, run_sequence};
use super::report::{
    PropertyRun, ShrinkReceipt, bounded_cases, extended_cases, replay_hint, rotating_seed,
    rotating_seed_count, seed_for, started,
};
use super::shrink::{assert_one_minimal, ddmin};

use crate::kernels::cuda::device_gate::device_present;
use crate::kernels::cuda::resident::dense_gemv::{
    DenseDtype, DenseGroupPolicy, GgufMoeCall, GgufMoePicks, GgufMoeSchedule, GgufMoeShape,
    GgufMoeWeights,
};
use crate::kernels::cuda::{CudaContext, DeviceBuffer, DeviceRange, DeviceStream};
use crate::weights::GgufType;

/// The served Inkling geometry: the only one the down-projection kernels' launch guard admits.
const SERVED_HIDDEN: usize = 2304;
const SERVED_MIDDLE: usize = 1152;
const MAX_PICKS: usize = 8;
/// Sentinel bytes around every buffer, as in the dense GEMV device tests.
const PAD: usize = 1024;
const SENT: [u8; 4] = 0x7fc0_dead_u32.to_le_bytes();
/// Cases kept on the device at once: one per generated case of the default campaign. A smaller
/// cache re-uploads a stack on most runs.
const LOADED_MAX: usize = 24;
const OP_NAMES: [&str; 3] = ["set_policy", "run", "reset_optional_bits"];
/// Unit roundoff of f32.
const U: f64 = 1.0 / 16_777_216.0;
/// This is the rounding allowance of the clipped activation itself, in units of the unit
/// roundoff. It is two `tanhf` and one `expf` at two ulp, a division, an addition and
/// three products.
const ACTIVATION_ROUNDING: f64 = 24.0;

fn sentinel(bytes: usize) -> Vec<u8> {
    SENT.iter().copied().cycle().take(bytes).collect()
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// A tiny deterministic generator for case content: a case is a pure function of its seed.
struct SplitMix(u64);

impl SplitMix {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / 16_777_216.0
    }
}

/// One generated expert call: geometry, dispatch and content.
#[derive(Clone, Debug)]
struct CaseSpec {
    hidden: usize,
    middle: usize,
    experts: usize,
    count: usize,
    picks: [u32; MAX_PICKS],
    pattern: u8,
    scale_mode: u8,
    pick_weight_mode: u8,
    expert_scale_mode: u8,
    cap_mode: u8,
    x_mode: u8,
    /// Bytes the down stack is shifted by: 0 takes the cooperative kernel's 8-byte staging
    /// path, 4 its 4-byte fallback.
    down_extra: usize,
    seed: u64,
}

impl CaseSpec {
    /// The one geometry the native launch guard admits for the down-projection kernels.
    fn served(&self) -> bool {
        self.count == MAX_PICKS && self.middle == SERVED_MIDDLE && self.hidden == SERVED_HIDDEN
    }
}

/// Half the cases use the served geometry. Half use other geometries the production path
/// serves. Their dimensions are multiples of 64 (one NVFP4 block), with up to eight picks and
/// at least as many experts as picks.
fn case_strategy() -> impl Strategy<Value = CaseSpec> {
    let geometry = (
        any::<bool>(),
        prop::sample::select(vec![64usize, 128, 256, 512, 1152, 2304]),
        prop::sample::select(vec![64usize, 128, 256, 512, 1152]),
        1usize..=MAX_PICKS,
        1usize..=9,
    );
    let content = (
        prop::array::uniform8(0u32..16),
        0u8..4,
        0u8..4,
        0u8..4,
        0u8..3,
        0u8..3,
        0u8..3,
        prop::sample::select(vec![0usize, 4]),
        any::<u64>(),
    );
    (geometry, content).prop_map(|(geometry, content)| {
        let (served, hidden, middle, count, extra_experts) = geometry;
        let (
            raw_picks,
            pattern,
            scale_mode,
            pick_weight_mode,
            expert_scale_mode,
            cap_mode,
            x_mode,
            down_extra,
            seed,
        ) = content;
        let (hidden, middle, count, experts) = if served {
            (
                SERVED_HIDDEN,
                SERVED_MIDDLE,
                MAX_PICKS,
                MAX_PICKS + extra_experts - 1,
            )
        } else {
            (hidden, middle, count, count + extra_experts - 1)
        };
        CaseSpec {
            hidden,
            middle,
            experts,
            count,
            picks: raw_picks.map(|id| id % experts as u32),
            pattern,
            scale_mode,
            pick_weight_mode,
            expert_scale_mode,
            cap_mode,
            x_mode,
            down_extra,
            seed,
        }
    })
}

/// `count` NVFP4 rows of `width` weights: 36 bytes per 64 weights, four scale bytes then the
/// packed weights.
fn rows(spec: &CaseSpec, count: usize, width: usize, salt: u64) -> Vec<u8> {
    (0..count)
        .flat_map(|row| {
            let mut rng = SplitMix(spec.seed ^ salt ^ ((row as u64) << 32));
            (0..width / 64).flat_map(move |block| {
                let scale = match spec.scale_mode {
                    0 => 0x16 + ((row + block) % 4) as u8,
                    1 => rng.next() as u8,
                    2 => [0x00, 0x7f, 0x80, 0xff][(row + block) % 4],
                    _ => 0x00,
                };
                let mut bytes = vec![scale; 4];
                match spec.pattern {
                    0 => bytes.extend((0..32).map(|j| (13 * row + 23 * block + 29 * j) as u8)),
                    1 => bytes.extend((0..32).map(|_| rng.next() as u8)),
                    2 => bytes.extend((0..32).map(|_| 0xffu8)),
                    _ => bytes.extend((0..32).map(|_| 0x00u8)),
                }
                bytes
            })
        })
        .collect()
}

fn pick_weights(spec: &CaseSpec) -> Vec<f32> {
    let mut rng = SplitMix(spec.seed ^ 0x5151);
    (0..spec.count)
        .map(|index| match spec.pick_weight_mode {
            0 => [0.25f32, 0.5, 0.125, 0.375, 0.0625, 0.75, 0.5, 0.25][index],
            1 => rng.unit(),
            2 => [
                0.0f32,
                f32::from_bits(1),
                1.0,
                0.0,
                0.5,
                f32::from_bits(0x8000_0001),
                0.25,
                1.0,
            ][index],
            _ => rng.unit() * 2.0 - 1.0,
        })
        .collect()
}

fn expert_scales(spec: &CaseSpec, gate: bool) -> Vec<f32> {
    let mut rng = SplitMix(spec.seed ^ if gate { 0x6a6a } else { 0x6b6b });
    (0..spec.experts)
        .map(|expert| match spec.expert_scale_mode {
            0 if gate => 0.5 + 0.125 * expert as f32,
            0 => 1.5 - 0.125 * expert as f32,
            1 => rng.unit() * 2.0,
            _ => [0.0f32, 1.0, 0.5][expert % 3],
        })
        .collect()
}

fn caps(spec: &CaseSpec) -> [f32; 2] {
    match spec.cap_mode {
        0 => [0.75, 1.25],
        1 => [1.0e30, 1.0e30],
        _ => [1.0, 1.0],
    }
}

fn activations(spec: &CaseSpec) -> Vec<f32> {
    let mut rng = SplitMix(spec.seed ^ 0x7878);
    (0..spec.hidden)
        .map(|index| match spec.x_mode {
            0 => (index % 7) as f32 / 8.0 - 0.375,
            1 => rng.unit() * 2.0 - 1.0,
            2 => 0.0,
            _ => (rng.unit() * 2.0 - 1.0) * 1.0e6,
        })
        .collect()
}

/// The struct holds device bytes between two sentinels. `extra` shifts the first data byte
/// past the first byte of the allocation to test alignments.
struct Padded {
    buf: DeviceBuffer,
    lead: usize,
    len: usize,
}

impl Padded {
    fn new(ctx: &CudaContext, data: &[u8], extra: usize) -> Self {
        let lead = PAD + extra;
        let mut bytes = sentinel(lead);
        bytes.extend_from_slice(data);
        bytes.extend(sentinel(PAD));
        Self {
            buf: ctx.upload(&bytes).expect("upload of the case bytes"),
            lead,
            len: data.len(),
        }
    }

    fn all(&self) -> DeviceRange<'_> {
        self.buf.range(self.lead, self.len).expect("range")
    }

    fn read(&self, ctx: &CudaContext) -> Vec<u8> {
        let mut all = vec![0u8; self.lead + self.len + PAD];
        ctx.download(&self.buf, &mut all).expect("download");
        all
    }
}

/// This is a small input as uploaded. It is read back and compared after every
/// call.
struct Input {
    bytes: Vec<u8>,
    buf: Padded,
}

impl Input {
    fn new(ctx: &CudaContext, bytes: Vec<u8>, extra: usize) -> Self {
        Self {
            buf: Padded::new(ctx, &bytes, extra),
            bytes,
        }
    }
}

struct Rig {
    ctx: CudaContext,
    stream: DeviceStream,
}

impl Rig {
    fn new() -> Self {
        let ctx = CudaContext::new().expect("context");
        let stream = ctx.stream().expect("stream");
        Self { ctx, stream }
    }
}

/// One intercepted kernel launch.
#[derive(Clone, Copy, Debug)]
struct Launch {
    coop: bool,
    down: bool,
    grid: (u32, u32, u32),
    block: (u32, u32, u32),
}

/// Reads the log a preload launch witness appends to, one line per launch:
/// `<kernel> gx,gy,gz bx,by,bz shared`. Lines of any other shape are not launches.
struct Witness {
    path: Option<std::path::PathBuf>,
    offset: u64,
}

impl Witness {
    fn new() -> Self {
        let path = std::env::var_os("FIFI_WITNESS_LOG")
            .map(std::path::PathBuf::from)
            .filter(|path| !path.as_os_str().is_empty());
        let offset = path
            .as_ref()
            .and_then(|path| std::fs::metadata(path).ok())
            .map(|meta| meta.len())
            .unwrap_or(0);
        Self { path, offset }
    }

    fn enabled(&self) -> bool {
        self.path.is_some()
    }

    /// The launches recorded since the previous call.
    fn since(&mut self) -> Result<Vec<Launch>, String> {
        let Some(path) = &self.path else {
            return Ok(Vec::new());
        };
        let mut file =
            std::fs::File::open(path).map_err(|error| format!("witness log: {error}"))?;
        file.seek(SeekFrom::Start(self.offset))
            .map_err(|error| format!("witness log: {error}"))?;
        let mut text = String::new();
        file.read_to_string(&mut text)
            .map_err(|error| format!("witness log: {error}"))?;
        // A line still being written is read again with its next call.
        let complete = text.rfind('\n').map(|index| index + 1).unwrap_or(0);
        self.offset += complete as u64;
        let mut launches = Vec::new();
        for line in text[..complete].lines() {
            let fields: Vec<&str> = line.split_whitespace().collect();
            if fields.len() != 4 {
                continue;
            }
            let parse = |field: &str| -> Option<(u32, u32, u32)> {
                let mut parts = field.split(',');
                Some((
                    parts.next()?.parse().ok()?,
                    parts.next()?.parse().ok()?,
                    parts.next()?.parse().ok()?,
                ))
            };
            let (Some(grid), Some(block)) = (parse(fields[1]), parse(fields[2])) else {
                continue;
            };
            if fields[3].parse::<u32>().is_err() {
                continue;
            }
            launches.push(Launch {
                coop: fields[0].contains("decode_nv_down_coop"),
                down: fields[0].contains("decode_nv_down"),
                grid,
                block,
            });
        }
        Ok(launches)
    }
}

/// Which kernel the production dispatch is expected to run for the down projection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Dispatch {
    Coop,
    PerWarp,
    /// The generic kernels: no down-projection kernel is launched.
    Other,
}

/// The native launch guard as a model: `type == 40 && m == 8 && cols == 1152 && rows == 2304
/// && ld_x == 1152` selects the cooperative kernel for a set flag. Otherwise the guard selects the
/// per-warp kernel. Every other geometry falls through to the generic kernels.
fn dispatch_model(spec: &CaseSpec, policy: &DenseGroupPolicy) -> Dispatch {
    if policy.decode_split && spec.served() {
        if policy.nvfp4_down_coop {
            Dispatch::Coop
        } else {
            Dispatch::PerWarp
        }
    } else {
        Dispatch::Other
    }
}

fn check_dispatch(launches: &[Launch], expected: Dispatch, spec: &CaseSpec) -> Result<(), String> {
    let down: Vec<&Launch> = launches.iter().filter(|launch| launch.down).collect();
    match expected {
        Dispatch::Coop | Dispatch::PerWarp => {
            if down.len() != 1 {
                return Err(format!(
                    "dispatch: expected one down-projection launch, witnessed {}",
                    down.len()
                ));
            }
            let launch = down[0];
            if launch.coop != (expected == Dispatch::Coop) {
                return Err(format!(
                    "dispatch: witnessed the {} kernel, expected {expected:?}",
                    if launch.coop {
                        "cooperative"
                    } else {
                        "per-warp"
                    }
                ));
            }
            let grid = ((spec.hidden / 8) as u32, spec.count as u32, 1);
            if launch.grid != grid || launch.block != (256, 1, 1) {
                return Err(format!(
                    "dispatch: witnessed grid {:?} block {:?}, expected {grid:?} and 256 threads",
                    launch.grid, launch.block
                ));
            }
        }
        Dispatch::Other => {
            if let Some(launch) = down.first() {
                return Err(format!(
                    "dispatch: a down-projection kernel was launched outside the guarded geometry: {launch:?}"
                ));
            }
        }
    }
    Ok(())
}

/// The NVFP4 block scale of one 16-column group, as the format defines it.
fn fp4_scale(code: u8) -> f64 {
    if code == 0x7f {
        return 0.0;
    }
    let exp = u32::from((code >> 3) & 15);
    let frac = u32::from(code & 7);
    if exp == 0 {
        f64::from(frac) / 512.0
    } else {
        f64::from(f32::from_bits((exp + 120) << 23 | frac << 20))
    }
}

/// One E2M1 weight: the magnitude from the three low bits, the sign in bit three.
fn fp4_value(code: u8) -> f64 {
    let m = u32::from(code & 7);
    let magnitude = if m < 2 {
        f64::from(m) * 0.5
    } else {
        f64::from(f32::from_bits((126 + (m >> 1)) << 23 | (m & 1) << 22))
    };
    if code > 8 { -magnitude } else { magnitude }
}

/// `(dot, sum of |terms|)` of one NVFP4 row with `x`.
fn row_dot(row: &[u8], x: &[f64]) -> (f64, f64) {
    let mut sum = 0.0f64;
    let mut absolute = 0.0f64;
    for (block, bytes) in row.as_chunks::<36>().0.iter().enumerate() {
        for group in 0..4usize {
            let scale = fp4_scale(bytes[group]);
            for index in 0..8usize {
                let pair = bytes[4 + group * 8 + index];
                let column = block * 64 + group * 16 + index;
                let low = fp4_value(pair & 15) * scale * x[column];
                let high = fp4_value(pair >> 4) * scale * x[column + 8];
                sum += low + high;
                absolute += low.abs() + high.abs();
            }
        }
    }
    (sum, absolute)
}

/// `(dot, sum of |terms|, error propagated from the activations)` of one NVFP4 row with the
/// middle activations.
fn row_dot_bound(row: &[u8], middle: &[f64], middle_error: &[f64]) -> (f64, f64, f64) {
    let mut sum = 0.0f64;
    let mut absolute = 0.0f64;
    let mut propagated = 0.0f64;
    for (block, bytes) in row.as_chunks::<36>().0.iter().enumerate() {
        for group in 0..4usize {
            let scale = fp4_scale(bytes[group]);
            for index in 0..8usize {
                let pair = bytes[4 + group * 8 + index];
                let column = block * 64 + group * 16 + index;
                let low_weight = fp4_value(pair & 15) * scale;
                let high_weight = fp4_value(pair >> 4) * scale;
                let low = low_weight * middle[column];
                let high = high_weight * middle[column + 8];
                sum += low + high;
                absolute += low.abs() + high.abs();
                propagated += low_weight.abs() * middle_error[column]
                    + high_weight.abs() * middle_error[column + 8];
            }
        }
    }
    (sum, absolute, propagated)
}

/// `(value, |d value / d gate|, |d value / d up|)` of the clipped expert activation.
fn activation(gate: f64, up: f64, gate_cap: f64, up_cap: f64) -> (f64, f64, f64) {
    let gate_tanh = (gate / gate_cap).tanh();
    let up_tanh = (up / up_cap).tanh();
    let clipped_gate = gate_cap * gate_tanh;
    let clipped_up = up_cap * up_tanh;
    let sigmoid = 1.0 / (1.0 + (-gate).exp());
    let value = clipped_gate * sigmoid * clipped_up;
    let d_gate = (clipped_up
        * ((1.0 - gate_tanh * gate_tanh) * sigmoid + clipped_gate * sigmoid * (1.0 - sigmoid)))
        .abs();
    let d_up = (clipped_gate * sigmoid).abs();
    (value, d_gate, d_up)
}

/// This is the first-order rounding error of an f32 dot product of `cols` columns. A lane adds
/// `cols / 32` terms, each a rounded product and a fused add, then five butterfly levels, at
/// twice the unit roundoff.
fn dot_error(cols: usize, absolute: f64) -> f64 {
    2.0 * U * (cols as f64 / 32.0 + 5.0) * absolute
}

/// The whole call in f64, with the first-order bound on the f32 result of each element.
struct Reference {
    y: Vec<f64>,
    bound: Vec<f64>,
}

fn reference(data: &CaseData) -> Reference {
    let spec = &data.spec;
    let x: Vec<f64> = data
        .x_values
        .iter()
        .map(|value| f64::from(*value))
        .collect();
    let gate_row = spec.hidden / 64 * 36;
    let down_row = spec.middle / 64 * 36;
    let gate_cap = f64::from(data.caps[0]);
    let up_cap = f64::from(data.caps[1]);
    let mut y = vec![0.0f64; spec.hidden];
    let mut bound = vec![0.0f64; spec.hidden];
    let mut middle = vec![0.0f64; spec.middle];
    let mut middle_error = vec![0.0f64; spec.middle];
    for slot in 0..spec.count {
        let expert = spec.picks[slot] as usize;
        let gate_scale = f64::from(data.gate_scales[expert]);
        let down_scale = f64::from(data.down_scales[expert]);
        let weight = f64::from(data.pick_weights[slot]);
        let gate_base = expert * 2 * spec.middle;
        for column in 0..spec.middle {
            let gate_bytes = &data.gate_bytes[(gate_base + column) * gate_row..][..gate_row];
            let up_bytes =
                &data.gate_bytes[(gate_base + spec.middle + column) * gate_row..][..gate_row];
            let (gate_dot, gate_absolute) = row_dot(gate_bytes, &x);
            let (up_dot, up_absolute) = row_dot(up_bytes, &x);
            let gate = gate_dot * gate_scale;
            let up = up_dot * gate_scale;
            let (value, d_gate, d_up) = activation(gate, up, gate_cap, up_cap);
            middle[column] = value;
            middle_error[column] = ACTIVATION_ROUNDING * U * value.abs()
                + d_gate * (dot_error(spec.hidden, gate_absolute) * gate_scale + U * gate.abs())
                + d_up * (dot_error(spec.hidden, up_absolute) * gate_scale + U * up.abs());
        }
        let scale = weight * down_scale;
        for element in 0..spec.hidden {
            let row = &data.down_bytes[(expert * spec.hidden + element) * down_row..][..down_row];
            let (dot, absolute, propagated) = row_dot_bound(row, &middle, &middle_error);
            let term = dot * scale;
            y[element] += term;
            bound[element] += scale.abs() * (dot_error(spec.middle, absolute) + propagated)
                + 3.0 * U * term.abs();
        }
    }
    Reference { y, bound }
}

#[derive(Clone, Debug)]
enum CallOutcome {
    Bytes(Vec<u8>),
    Refused(String),
}

impl CallOutcome {
    fn describe(&self) -> String {
        match self {
            Self::Bytes(bytes) => format!("{} result bytes", bytes.len()),
            Self::Refused(text) => format!("refused with {text}"),
        }
    }
}

struct CaseData {
    spec: CaseSpec,
    shape: GgufMoeShape,
    dtypes: [DenseDtype; 2],
    caps: [f32; 2],
    gate: Padded,
    down: Padded,
    /// `[x, ids, pick weights, gate scales, down scales]`.
    inputs: Vec<Input>,
    /// The same ids with two picks exchanged: the dispatch-geometry negative control.
    ids_swapped: Padded,
    scratch: Padded,
    /// The uploaded bytes and values, for the arithmetic reference.
    gate_bytes: Vec<u8>,
    down_bytes: Vec<u8>,
    x_values: Vec<f32>,
    pick_weights: Vec<f32>,
    gate_scales: Vec<f32>,
    down_scales: Vec<f32>,
}

impl CaseData {
    fn new(rig: &Rig, spec: &CaseSpec) -> Self {
        let ctx = &rig.ctx;
        let shape = GgufMoeShape {
            hidden: spec.hidden,
            middle: spec.middle,
            experts: spec.experts,
        };
        let dtypes = [GgufType::Nvfp4, GgufType::Nvfp4]
            .map(|kind| DenseDtype::from_gguf(kind).expect("the NVFP4 dtype"));
        let ids: Vec<u8> = spec.picks[..spec.count]
            .iter()
            .flat_map(|id| id.to_le_bytes())
            .collect();
        let mut swapped = ids.clone();
        if swapped.len() >= 8 {
            swapped.swap(0, 4);
        }
        let gate_scales = expert_scales(spec, true);
        let down_scales = expert_scales(spec, false);
        let x_values = activations(spec);
        let pick_weights = pick_weights(spec);
        let gate_bytes = rows(spec, spec.experts * 2 * spec.middle, spec.hidden, 0x6a);
        let down_bytes = rows(spec, spec.experts * spec.hidden, spec.middle, 0x6b);
        Self {
            spec: spec.clone(),
            shape,
            dtypes,
            caps: caps(spec),
            gate: Padded::new(ctx, &gate_bytes, 0),
            down: Padded::new(ctx, &down_bytes, spec.down_extra),
            inputs: vec![
                Input::new(ctx, f32_bytes(&x_values), 0),
                Input::new(ctx, ids, 0),
                Input::new(ctx, f32_bytes(&pick_weights), 0),
                Input::new(ctx, f32_bytes(&gate_scales), 0),
                Input::new(ctx, f32_bytes(&down_scales), 0),
            ],
            ids_swapped: Padded::new(ctx, &swapped, 0),
            scratch: Padded::new(
                ctx,
                &sentinel(shape.scratch_bytes(spec.count).expect("scratch size")),
                0,
            ),
            gate_bytes,
            down_bytes,
            x_values,
            pick_weights,
            gate_scales,
            down_scales,
        }
    }

    /// The production call under the context's current policy: the outcome and the kernel
    /// launches it made.
    fn call(
        &self,
        rig: &Rig,
        defect: Defect,
        witness: &mut Witness,
    ) -> Result<(CallOutcome, Vec<Launch>), String> {
        let untouched = sentinel(self.spec.hidden * 4);
        let y = Padded::new(&rig.ctx, &untouched, 0);
        let ids = if matches!(defect, Defect::SwappedPicks) {
            &self.ids_swapped
        } else {
            &self.inputs[1].buf
        };
        let outcome = rig.ctx.gguf_moe_scheduled(
            &rig.stream,
            GgufMoeCall {
                shape: self.shape,
                dtypes: self.dtypes,
                caps: self.caps,
                picks: GgufMoePicks::Device {
                    count: self.spec.count,
                    ids: ids.all(),
                    weights: self.inputs[2].buf.all(),
                    scales: [self.inputs[3].buf.all(), self.inputs[4].buf.all()],
                },
                weights: GgufMoeWeights::Stacks([self.gate.all(), self.down.all()]),
                x: self.inputs[0].buf.all(),
                scratch: self.scratch.all(),
                y: y.all(),
            },
            GgufMoeSchedule::default(),
        );
        let launches = witness.since()?;
        rig.stream
            .synchronize()
            .map_err(|error| format!("{error:?}"))?;
        let all = y.read(&rig.ctx);
        let bytes = all[y.lead..y.lead + y.len].to_vec();
        match outcome {
            Ok(_) => Ok((CallOutcome::Bytes(bytes), launches)),
            Err(error) => {
                if bytes != untouched {
                    return Err("a refused call wrote the output".to_owned());
                }
                Ok((CallOutcome::Refused(format!("{error:?}")), launches))
            }
        }
    }

    fn inputs_unchanged(&self, rig: &Rig) -> Result<(), String> {
        for (index, input) in self.inputs.iter().enumerate() {
            let all = input.buf.read(&rig.ctx);
            let (lead, rest) = all.split_at(input.buf.lead);
            let (data, trail) = rest.split_at(input.buf.len);
            if data != input.bytes.as_slice() {
                return Err(format!("input {index} changed"));
            }
            if lead != sentinel(input.buf.lead) || trail != sentinel(PAD) {
                return Err(format!("the sentinels around input {index} changed"));
            }
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
enum Op {
    /// The split path with the two optional bits.
    SetPolicy {
        weight_visit: bool,
        nvfp4_down_coop: bool,
    },
    Run {
        case: usize,
    },
    /// The split path with both optional bits clear.
    ResetOptionalBits,
}

impl Op {
    fn index(&self) -> u8 {
        match self {
            Self::SetPolicy { .. } => 0,
            Self::Run { .. } => 1,
            Self::ResetOptionalBits => 2,
        }
    }
}

fn op_strategy(cases: usize) -> impl Strategy<Value = Op> {
    prop_oneof![
        3 => (any::<bool>(), any::<bool>()).prop_map(|(weight_visit, nvfp4_down_coop)| {
            Op::SetPolicy { weight_visit, nvfp4_down_coop }
        }),
        10 => (0usize..cases).prop_map(|case| Op::Run { case }),
        2 => Just(Op::ResetOptionalBits),
    ]
}

/// Test-only defects of the adapter around the production call. None of them changes
/// production code.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Defect {
    None,
    /// The call under test exchanges two picks: a changed dispatch geometry.
    SwappedPicks,
    /// The reference drifts by one unit in the last place in its first element.
    ReferenceUlp,
    /// The context is given a policy other than the one the model records.
    PolicyNotApplied,
    /// A new reference is replaced by the previous one: a stale reference model.
    StaleReference,
    /// The dispatch model predicts no down-projection kernel for the guarded geometry.
    WrongDispatchModel,
}

#[derive(Default)]
struct Coverage {
    ops: [u64; 3],
    transitions: HashMap<(u8, u8), u64>,
    last: Option<u8>,
    /// Generated input coverage: one count per generated case.
    input_geometry: [u64; 2],
    input_count: [u64; MAX_PICKS],
    input_scale_modes: [u64; 4],
    input_patterns: [u64; 4],
    input_alignment: [u64; 2],
    /// Witnessed production-kernel execution: cooperative 8-byte staging, cooperative 4-byte
    /// staging, per-warp, and no down-projection kernel.
    exec: [u64; 4],
    reference_checks: u64,
}

impl Coverage {
    fn record_op(&mut self, op: &Op) {
        let index = op.index();
        self.ops[index as usize] += 1;
        if let Some(last) = self.last {
            *self.transitions.entry((last, index)).or_insert(0) += 1;
        }
        self.last = Some(index);
    }

    fn record_input(&mut self, spec: &CaseSpec) {
        self.input_geometry[usize::from(!spec.served())] += 1;
        self.input_count[spec.count - 1] += 1;
        self.input_scale_modes[spec.scale_mode as usize] += 1;
        self.input_patterns[spec.pattern as usize] += 1;
        self.input_alignment[usize::from(spec.down_extra == 4)] += 1;
    }

    fn record_exec(&mut self, dispatch: Dispatch, spec: &CaseSpec) {
        let index = match dispatch {
            Dispatch::Coop if spec.down_extra == 4 => 1,
            Dispatch::Coop => 0,
            Dispatch::PerWarp => 2,
            Dispatch::Other => 3,
        };
        self.exec[index] += 1;
    }
}

struct Shared<'a> {
    rig: &'a Rig,
    cases: &'a [CaseSpec],
    loaded: RefCell<HashMap<usize, Rc<CaseData>>>,
    loaded_order: RefCell<Vec<usize>>,
    expected: RefCell<HashMap<(usize, bool), CallOutcome>>,
    last_baseline: RefCell<Option<CallOutcome>>,
    reference: RefCell<HashMap<usize, Rc<Reference>>>,
    coverage: RefCell<Coverage>,
    witness: RefCell<Witness>,
    refusals: RefCell<Vec<String>>,
    max_ratio: Cell<f64>,
}

impl<'a> Shared<'a> {
    fn new(rig: &'a Rig, cases: &'a [CaseSpec]) -> Self {
        Self {
            rig,
            cases,
            loaded: RefCell::new(HashMap::new()),
            loaded_order: RefCell::new(Vec::new()),
            expected: RefCell::new(HashMap::new()),
            last_baseline: RefCell::new(None),
            reference: RefCell::new(HashMap::new()),
            coverage: RefCell::new(Coverage::default()),
            witness: RefCell::new(Witness::new()),
            refusals: RefCell::new(Vec::new()),
            max_ratio: Cell::new(0.0),
        }
    }

    fn witnessed(&self) -> bool {
        self.witness.borrow().enabled()
    }

    fn load(&self, index: usize) -> Rc<CaseData> {
        if let Some(data) = self.loaded.borrow().get(&index) {
            return Rc::clone(data);
        }
        let data = Rc::new(CaseData::new(self.rig, &self.cases[index]));
        let mut loaded = self.loaded.borrow_mut();
        let mut order = self.loaded_order.borrow_mut();
        while loaded.len() >= LOADED_MAX {
            let oldest = order.remove(0);
            loaded.remove(&oldest);
        }
        loaded.insert(index, Rc::clone(&data));
        order.push(index);
        data
    }

    /// The reference outcome of a case: the split path with the cooperative bit clear, under
    /// the same `weight_visit` bit as the call it is compared with.
    fn baseline(
        &self,
        key: (usize, bool),
        policy: DenseGroupPolicy,
        defect: Defect,
    ) -> Result<CallOutcome, String> {
        if let Some(outcome) = self.expected.borrow().get(&key) {
            return Ok(outcome.clone());
        }
        let data = self.load(key.0);
        let spec = &self.cases[key.0];
        let reference_policy = DenseGroupPolicy {
            nvfp4_down_coop: false,
            ..policy
        };
        self.rig.ctx.set_dense_group_policy(reference_policy);
        let (outcome, launches) = {
            let mut witness = self.witness.borrow_mut();
            data.call(self.rig, Defect::None, &mut witness)?
        };
        self.rig.ctx.set_dense_group_policy(policy);
        if self.witnessed() {
            check_dispatch(&launches, dispatch_model(spec, &reference_policy), spec)?;
        }
        let mut outcome = outcome;
        if let CallOutcome::Bytes(bytes) = &mut outcome
            && matches!(defect, Defect::ReferenceUlp)
        {
            bytes[0] ^= 1;
        }
        let stored = match defect {
            Defect::StaleReference => self
                .last_baseline
                .borrow()
                .clone()
                .unwrap_or_else(|| outcome.clone()),
            _ => outcome,
        };
        *self.last_baseline.borrow_mut() = Some(stored.clone());
        self.expected.borrow_mut().insert(key, stored.clone());
        Ok(stored)
    }

    fn reference(&self, index: usize) -> Rc<Reference> {
        if let Some(reference) = self.reference.borrow().get(&index) {
            return Rc::clone(reference);
        }
        let reference = Rc::new(reference(&self.load(index)));
        self.reference
            .borrow_mut()
            .insert(index, Rc::clone(&reference));
        reference
    }
}

struct World<'a> {
    shared: &'a Shared<'a>,
    policy: DenseGroupPolicy,
    defect: Defect,
}

impl<'a> World<'a> {
    fn new(shared: &'a Shared<'a>, defect: Defect) -> Self {
        let policy = DenseGroupPolicy {
            decode_split: true,
            ..DenseGroupPolicy::default()
        };
        shared.rig.ctx.set_dense_group_policy(policy);
        Self {
            shared,
            policy,
            defect,
        }
    }

    fn run(&self, index: usize) -> Result<(), String> {
        let shared = self.shared;
        let rig = shared.rig;
        let index = index % shared.cases.len();
        let spec = &shared.cases[index];
        let data = shared.load(index);
        let expected =
            shared.baseline((index, self.policy.weight_visit), self.policy, self.defect)?;
        let (outcome, launches) = {
            let mut witness = shared.witness.borrow_mut();
            data.call(rig, self.defect, &mut witness)?
        };
        data.inputs_unchanged(rig)?;
        let refused = matches!(outcome, CallOutcome::Refused(_));
        let dispatch = if refused || matches!(self.defect, Defect::WrongDispatchModel) {
            Dispatch::Other
        } else {
            dispatch_model(spec, &self.policy)
        };
        if shared.witnessed() {
            check_dispatch(&launches, dispatch, spec)?;
        }
        match (expected, outcome) {
            (CallOutcome::Refused(reference), CallOutcome::Refused(text)) => {
                if reference != text {
                    return Err(format!(
                        "case {index}: the refusal changed from {reference} to {text}"
                    ));
                }
                shared.refusals.borrow_mut().push(text);
                Ok(())
            }
            (CallOutcome::Bytes(reference), CallOutcome::Bytes(bytes)) => {
                if bytes == sentinel(spec.hidden * 4) {
                    return Err(format!("case {index}: the call wrote nothing"));
                }
                if bytes != reference {
                    let at = bytes
                        .iter()
                        .zip(&reference)
                        .position(|(left, right)| left != right)
                        .unwrap_or(0);
                    let end = (at + 4).min(bytes.len());
                    return Err(format!(
                        "case {index} under {:?}: element {at} is {:02x?}, the reference is {:02x?}",
                        self.policy,
                        &bytes[at..end],
                        &reference[at..end.min(reference.len())]
                    ));
                }
                let check = shared.reference(index);
                for element in 0..spec.hidden {
                    let got = f32::from_le_bytes([
                        bytes[element * 4],
                        bytes[element * 4 + 1],
                        bytes[element * 4 + 2],
                        bytes[element * 4 + 3],
                    ]);
                    let error = (f64::from(got) - check.y[element]).abs();
                    let ratio = if check.bound[element] > 0.0 {
                        error / check.bound[element]
                    } else if error == 0.0 {
                        0.0
                    } else {
                        f64::INFINITY
                    };
                    if ratio > 1.0 || ratio.is_nan() {
                        return Err(format!(
                            "case {index} under {:?}: element {element} is {got:e}, the f64 reference is {:e} with bound {:e}",
                            self.policy, check.y[element], check.bound[element]
                        ));
                    }
                    if ratio > shared.max_ratio.get() {
                        shared.max_ratio.set(ratio);
                    }
                }
                if shared.witnessed() {
                    let mut coverage = shared.coverage.borrow_mut();
                    coverage.record_exec(dispatch, spec);
                    coverage.reference_checks += 1;
                }
                Ok(())
            }
            (expected, outcome) => Err(format!(
                "case {index}: the cooperative bit changed admission: the reference {}, the call {}",
                expected.describe(),
                outcome.describe()
            )),
        }
    }
}

impl SequenceModel for World<'_> {
    type Op = Op;

    fn apply(&mut self, op: &Op) -> Result<(), String> {
        self.shared.coverage.borrow_mut().record_op(op);
        match *op {
            Op::SetPolicy {
                weight_visit,
                nvfp4_down_coop,
            } => {
                self.policy = DenseGroupPolicy {
                    decode_split: true,
                    weight_visit,
                    nvfp4_down_coop,
                };
                let mut applied = self.policy;
                if matches!(self.defect, Defect::PolicyNotApplied) {
                    applied.nvfp4_down_coop = !applied.nvfp4_down_coop;
                }
                self.shared.rig.ctx.set_dense_group_policy(applied);
                Ok(())
            }
            Op::Run { case } => self.run(case),
            Op::ResetOptionalBits => {
                self.policy = DenseGroupPolicy {
                    decode_split: true,
                    ..DenseGroupPolicy::default()
                };
                self.shared.rig.ctx.set_dense_group_policy(self.policy);
                Ok(())
            }
        }
    }

    fn check(&self) -> Result<(), String> {
        let applied = self.shared.rig.ctx.dense_group_policy();
        if applied != self.policy {
            return Err(format!(
                "policy: the context holds {applied:?}, the model expects {:?}",
                self.policy
            ));
        }
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
fn property_run(
    name: &'static str,
    seed: u64,
    cases: u32,
    elapsed: Duration,
    coverage: &Coverage,
    digest: &str,
    shrink: Option<ShrinkReceipt>,
    result: &'static str,
) -> PropertyRun {
    let mut categories = vec![
        (
            "input_geometry_served".to_owned(),
            coverage.input_geometry[0],
        ),
        (
            "input_geometry_other".to_owned(),
            coverage.input_geometry[1],
        ),
        (
            "input_down_aligned_8".to_owned(),
            coverage.input_alignment[0],
        ),
        (
            "input_down_aligned_4".to_owned(),
            coverage.input_alignment[1],
        ),
        ("exec_coop_aligned_8".to_owned(), coverage.exec[0]),
        ("exec_coop_aligned_4".to_owned(), coverage.exec[1]),
        ("exec_per_warp".to_owned(), coverage.exec[2]),
        ("exec_other_geometry".to_owned(), coverage.exec[3]),
        ("reference_checks".to_owned(), coverage.reference_checks),
    ];
    for (count, hits) in coverage.input_count.iter().enumerate() {
        categories.push((format!("input_count_{}", count + 1), *hits));
    }
    for (mode, hits) in coverage.input_scale_modes.iter().enumerate() {
        categories.push((format!("input_scale_mode_{mode}"), *hits));
    }
    for (pattern, hits) in coverage.input_patterns.iter().enumerate() {
        categories.push((format!("input_pattern_{pattern}"), *hits));
    }
    PropertyRun {
        name,
        seed,
        cases,
        elapsed,
        coverage: OP_NAMES
            .iter()
            .zip(coverage.ops.iter())
            .map(|(name, count)| (*name, *count))
            .collect(),
        transitions: coverage
            .transitions
            .iter()
            .map(|((from, to), count)| {
                (
                    format!("{}>{}", OP_NAMES[*from as usize], OP_NAMES[*to as usize]),
                    *count,
                )
            })
            .collect(),
        categories,
        rejections: Vec::new(),
        sequence_digest: digest.to_owned(),
        shrink,
        result,
    }
}

/// This is the number of distinct generated cases per campaign.
/// `FIFI_PROPERTY_DEVICE_CASES` overrides it.
fn device_cases() -> u32 {
    std::env::var("FIFI_PROPERTY_DEVICE_CASES")
        .ok()
        .and_then(|raw| raw.trim().parse::<u32>().ok())
        .unwrap_or(24)
        .max(1)
}

struct CampaignOutcome {
    coverage: Coverage,
    digest: String,
}

fn run_campaign(name: &'static str, sequences: u32, seed: u64, defect: Defect) -> CampaignOutcome {
    let began = started();
    let rig = Rig::new();
    let mut generator = TestRunner::new(Config {
        cases: 1,
        rng_seed: RngSeed::Fixed(seed),
        failure_persistence: None,
        ..Config::default()
    });
    let tree = case_strategy();
    let specs: Vec<CaseSpec> = (0..device_cases())
        .map(|_| tree.new_tree(&mut generator).expect("case tree").current())
        .collect();
    let shared = Shared::new(&rig, &specs);
    for spec in &specs {
        shared.coverage.borrow_mut().record_input(spec);
    }
    let mut runner = TestRunner::new(Config {
        cases: sequences,
        rng_seed: RngSeed::Fixed(seed ^ 0x5eed),
        failure_persistence: None,
        max_shrink_iters: 4096,
        ..Config::default()
    });
    let digest = RefCell::new(SequenceDigest::new());
    let result = runner.run(
        &prop::collection::vec(op_strategy(specs.len()), 1..=24),
        |ops| {
            digest.borrow_mut().add(&ops);
            let mut world = World::new(&shared, defect);
            match run_sequence(&mut world, &ops) {
                Ok(()) => Ok(()),
                Err(reason) => Err(TestCaseError::fail(reason)),
            }
        },
    );
    let elapsed = began.elapsed();
    let digest = digest.into_inner().finish();
    let coverage = std::mem::take(&mut *shared.coverage.borrow_mut());
    match result {
        Ok(()) => {
            let refusals = shared.refusals.borrow();
            assert!(
                refusals.is_empty(),
                "cases inside the validated envelope were refused: {refusals:?}"
            );
            eprintln!(
                "reference: checks={} max_ratio={:.6}",
                coverage.reference_checks,
                shared.max_ratio.get()
            );
            property_run(
                name, seed, sequences, elapsed, &coverage, &digest, None, "ok",
            )
            .finish();
            CampaignOutcome { coverage, digest }
        }
        Err(TestError::Abort(reason)) => panic!("property {name} aborted: {reason}"),
        Err(TestError::Fail(reason, minimal)) => {
            let fails = |candidate: &[Op]| {
                let mut world = World::new(&shared, defect);
                run_sequence(&mut world, candidate).is_err()
            };
            let shrunk = ddmin(&minimal, fails);
            assert_one_minimal(&shrunk.value, fails);
            let receipt = ShrinkReceipt {
                attempts: shrunk.attempts,
                minimal_len: shrunk.value.len(),
                one_minimal: true,
            };
            property_run(
                name,
                seed,
                sequences,
                elapsed,
                &coverage,
                &digest,
                Some(receipt),
                "fail",
            )
            .finish();
            let still = {
                let mut world = World::new(&shared, defect);
                run_sequence(&mut world, &shrunk.value).err()
            };
            panic!(
                "property {name} failed: {reason}\nddmin minimal ({} attempts): {:?}\nstill fails: {still:?}\ndigest: {digest}\n{}",
                shrunk.attempts,
                shrunk.value,
                replay_hint(name, seed, &shrunk.value)
            );
        }
    }
}

/// The served geometry on both staging paths, and one smaller geometry the production path
/// serves without the down-projection kernels.
fn directed_cases() -> Vec<CaseSpec> {
    vec![
        CaseSpec {
            hidden: SERVED_HIDDEN,
            middle: SERVED_MIDDLE,
            experts: 8,
            count: MAX_PICKS,
            picks: [3, 0, 2, 7, 1, 5, 6, 4],
            pattern: 0,
            scale_mode: 0,
            pick_weight_mode: 0,
            expert_scale_mode: 0,
            cap_mode: 0,
            x_mode: 0,
            down_extra: 0,
            seed: 1,
        },
        CaseSpec {
            hidden: SERVED_HIDDEN,
            middle: SERVED_MIDDLE,
            experts: 9,
            count: MAX_PICKS,
            picks: [2, 0, 1, 2, 1, 0, 2, 8],
            pattern: 1,
            scale_mode: 1,
            pick_weight_mode: 1,
            expert_scale_mode: 1,
            cap_mode: 1,
            x_mode: 1,
            down_extra: 4,
            seed: 2,
        },
        CaseSpec {
            hidden: 256,
            middle: 128,
            experts: 5,
            count: 3,
            picks: [4, 1, 3, 0, 0, 0, 0, 0],
            pattern: 2,
            scale_mode: 2,
            pick_weight_mode: 2,
            expert_scale_mode: 2,
            cap_mode: 2,
            x_mode: 2,
            down_extra: 0,
            seed: 3,
        },
    ]
}

fn directed_ops() -> Vec<Op> {
    vec![
        Op::SetPolicy {
            weight_visit: false,
            nvfp4_down_coop: true,
        },
        Op::Run { case: 0 },
        Op::SetPolicy {
            weight_visit: false,
            nvfp4_down_coop: false,
        },
        Op::Run { case: 1 },
        Op::Run { case: 2 },
    ]
}

/// A negative control: the defect must make the property fail, the failure must reduce to a
/// one-minimal sequence, and the receipt records the reduction.
fn negative_control(name: &'static str, defect: Defect) {
    let began = started();
    let rig = Rig::new();
    let specs = directed_cases();
    let shared = Shared::new(&rig, &specs);
    let ops = directed_ops();
    let fails = |candidate: &[Op]| {
        let mut world = World::new(&shared, defect);
        run_sequence(&mut world, candidate).is_err()
    };
    assert!(
        fails(&ops),
        "the control {name} did not fail: the property cannot detect this defect"
    );
    let shrunk = ddmin(&ops, fails);
    assert_one_minimal(&shrunk.value, fails);
    let receipt = ShrinkReceipt {
        attempts: shrunk.attempts,
        minimal_len: shrunk.value.len(),
        one_minimal: true,
    };
    property_run(
        name,
        0,
        1,
        began.elapsed(),
        &Coverage::default(),
        "",
        Some(receipt),
        "negative-control-detected",
    )
    .finish();
}

fn require_witness(name: &str) {
    assert!(
        std::env::var_os("FIFI_WITNESS_LOG").is_some(),
        "{name} needs the launch witness: preload the witness library and set FIFI_WITNESS_LOG"
    );
}

#[test]
fn policy_bits_never_change_the_moe_result() {
    let name = "nvfp4_down_coop.policy_bits_never_change_the_moe_result";
    if !device_present(name) {
        return;
    }
    require_witness(name);
    let outcome = run_campaign(name, bounded_cases(), seed_for(name), Defect::None);
    let coverage = &outcome.coverage;
    for (index, op) in OP_NAMES.iter().enumerate() {
        assert!(coverage.ops[index] > 0, "{op} was never generated");
    }
    assert!(
        coverage.input_geometry[0] > 0 && coverage.input_geometry[1] > 0,
        "one of the two geometry classes was never generated"
    );
    assert!(
        coverage.input_alignment[0] > 0 && coverage.input_alignment[1] > 0,
        "one of the two down-stack alignments was never generated"
    );
    assert!(
        coverage.exec[0] > 0 && coverage.exec[1] > 0,
        "one of the two staging paths of the cooperative kernel was never witnessed"
    );
    assert!(
        coverage.exec[2] > 0 && coverage.exec[3] > 0,
        "the per-warp kernel or the generic path was never witnessed"
    );
    assert!(
        coverage.reference_checks > 0,
        "no call was checked against the f64 reference"
    );
}

#[test]
fn directed_boundaries_cover_both_staging_paths_and_every_policy() {
    let name = "nvfp4_down_coop.directed_boundaries";
    if !device_present(name) {
        return;
    }
    require_witness(name);
    let began = started();
    let rig = Rig::new();
    let specs = directed_cases();
    let shared = Shared::new(&rig, &specs);
    let mut ops = Vec::new();
    for case in 0..specs.len() {
        for weight_visit in [false, true] {
            for nvfp4_down_coop in [false, true] {
                ops.push(Op::SetPolicy {
                    weight_visit,
                    nvfp4_down_coop,
                });
                ops.push(Op::Run { case });
            }
        }
    }
    let mut world = World::new(&shared, Defect::None);
    run_sequence(&mut world, &ops).expect("the directed boundary sequence must hold");
    let coverage = std::mem::take(&mut *shared.coverage.borrow_mut());
    assert_eq!(
        coverage.exec,
        [2, 2, 4, 4],
        "cooperative 8-byte and 4-byte staging twice each, per-warp four times, generic four times"
    );
    assert_eq!(
        coverage.reference_checks, 12,
        "every directed call is checked"
    );
    property_run(name, 0, 1, began.elapsed(), &coverage, "", None, "ok").finish();
}

/// The production validation refuses a group with fewer experts than picks. The refusal must
/// not depend on the cooperative bit, and it must leave the output and the inputs untouched.
#[test]
fn a_refused_group_leaves_the_output_and_inputs_untouched() {
    let name = "nvfp4_down_coop.refused_group";
    if !device_present(name) {
        return;
    }
    let rig = Rig::new();
    let spec = CaseSpec {
        hidden: SERVED_HIDDEN,
        middle: SERVED_MIDDLE,
        experts: MAX_PICKS - 1,
        count: MAX_PICKS,
        picks: [0, 1, 2, 3, 4, 5, 6, 6],
        pattern: 0,
        scale_mode: 0,
        pick_weight_mode: 0,
        expert_scale_mode: 0,
        cap_mode: 0,
        x_mode: 0,
        down_extra: 0,
        seed: 3,
    };
    let data = CaseData::new(&rig, &spec);
    let mut witness = Witness::new();
    for nvfp4_down_coop in [false, true] {
        rig.ctx.set_dense_group_policy(DenseGroupPolicy {
            decode_split: true,
            nvfp4_down_coop,
            ..DenseGroupPolicy::default()
        });
        let y = Padded::new(&rig.ctx, &sentinel(spec.hidden * 4), 0);
        let outcome = rig.ctx.gguf_moe_scheduled(
            &rig.stream,
            GgufMoeCall {
                shape: data.shape,
                dtypes: data.dtypes,
                caps: data.caps,
                picks: GgufMoePicks::Device {
                    count: spec.count,
                    ids: data.inputs[1].buf.all(),
                    weights: data.inputs[2].buf.all(),
                    scales: [data.inputs[3].buf.all(), data.inputs[4].buf.all()],
                },
                weights: GgufMoeWeights::Stacks([data.gate.all(), data.down.all()]),
                x: data.inputs[0].buf.all(),
                scratch: data.scratch.all(),
                y: y.all(),
            },
            GgufMoeSchedule::default(),
        );
        let error = outcome.expect_err("a group with fewer experts than picks must be refused");
        assert_eq!(
            format!("{error:?}"),
            "BadRequest(\"invalid CUDA GGUF expert group\")",
            "the refusal must be the group's validation error"
        );
        rig.stream.synchronize().expect("synchronize");
        let all = y.read(&rig.ctx);
        assert_eq!(
            all[y.lead..y.lead + y.len],
            sentinel(spec.hidden * 4)[..],
            "a refused call must leave the output untouched"
        );
        data.inputs_unchanged(&rig)
            .expect("a refused call must leave the inputs untouched");
        let launches = witness.since().expect("witness log");
        assert!(
            launches.iter().all(|launch| !launch.down),
            "a refused call must launch no down-projection kernel"
        );
    }
}

#[test]
fn swapped_picks_are_detected_and_minimized() {
    if !device_present("nvfp4_down_coop.control.swapped_picks") {
        return;
    }
    negative_control(
        "nvfp4_down_coop.control.swapped_picks",
        Defect::SwappedPicks,
    );
}

#[test]
fn one_ulp_reference_drift_is_detected_and_minimized() {
    if !device_present("nvfp4_down_coop.control.reference_ulp") {
        return;
    }
    negative_control(
        "nvfp4_down_coop.control.reference_ulp",
        Defect::ReferenceUlp,
    );
}

#[test]
fn an_unapplied_policy_is_detected_and_minimized() {
    if !device_present("nvfp4_down_coop.control.policy_not_applied") {
        return;
    }
    negative_control(
        "nvfp4_down_coop.control.policy_not_applied",
        Defect::PolicyNotApplied,
    );
}

#[test]
fn a_stale_reference_is_detected_and_minimized() {
    if !device_present("nvfp4_down_coop.control.stale_reference") {
        return;
    }
    negative_control(
        "nvfp4_down_coop.control.stale_reference",
        Defect::StaleReference,
    );
}

#[test]
fn a_wrong_dispatch_model_is_detected_and_minimized() {
    let name = "nvfp4_down_coop.control.wrong_dispatch_model";
    if !device_present(name) {
        return;
    }
    require_witness(name);
    negative_control(name, Defect::WrongDispatchModel);
}

#[test]
fn extended_campaign_is_opt_in() {
    let name = "nvfp4_down_coop.extended";
    if std::env::var_os("FIFI_PROPERTY_EXTENDED").is_none() || !device_present(name) {
        return;
    }
    require_witness(name);
    run_campaign(name, extended_cases(), seed_for(name), Defect::None);
}

#[test]
fn fixed_seed_replay_reproduces_operation_digest() {
    let name = "nvfp4_down_coop.fixed_seed";
    if !device_present(name) {
        return;
    }
    require_witness(name);
    let first = run_campaign(name, 64, 0x5eed_c0de_2026_1212, Defect::None);
    let second = run_campaign(name, 64, 0x5eed_c0de_2026_1212, Defect::None);
    assert_eq!(
        first.digest, second.digest,
        "a fixed seed must reproduce the exact generated operation-sequence digest"
    );
    assert_eq!(
        first.digest, PINNED_DIGEST,
        "the qualified digest of the fixed-seed campaign changed"
    );
}

#[test]
fn rotating_seed_exploration_is_opt_in() {
    let name = "nvfp4_down_coop.rotating";
    let seeds = rotating_seed_count();
    if seeds == 0 || !device_present(name) {
        return;
    }
    require_witness(name);
    for index in 0..seeds {
        run_campaign(
            name,
            bounded_cases(),
            rotating_seed(name, u64::from(index)),
            Defect::None,
        );
    }
}

/// The digest of the fixed-seed campaign, pinned once the campaign has run on the qualified
/// binary.
const PINNED_DIGEST: &str = "c92adcdce381d096083020cfecd44453f9f4c9f197de150df6e7247c22e37574";
