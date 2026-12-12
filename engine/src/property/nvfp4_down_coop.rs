//! Property campaign for the Inkling NVFP4 cooperative down projection.
//!
//! Invariant: `DenseGroupPolicy::nvfp4_down_coop` is a pure performance switch. For every
//! generated expert call and every generated policy, the production `gguf_moe_scheduled` path
//! returns bits identical to the same call with the cooperative bit clear, leaves its inputs
//! unchanged, and the context reports the policy the model set.
//!
//! Reference model: the pre-existing split path without the cooperative kernel (the kernel the
//! candidate replaces), run once per case on the same device. It shares no code with the
//! cooperative kernel. The model's state is the policy it set; the production accessor is the
//! oracle for that state.
//!
//! Limits, stated rather than hidden: the native launch guard admits exactly one geometry for
//! the cooperative kernel (`m == 8`, `cols == 1152`, `rows == 2304`, `ld_x == 1152`), so the
//! campaign varies what the guard does not fix: the expert count, the picks, the NVFP4 scale
//! and weight bytes, the pick weights, the expert scales, the caps, the activations, the
//! alignment of the down stack (the cooperative kernel's 8-byte and 4-byte staging paths), the
//! policy and the order of the calls. It is a production-method device campaign; it is not a
//! reference-model, a served-path or a combined-stack campaign, and it has no second
//! arithmetic reference beyond the pre-existing kernel.

use std::cell::RefCell;
use std::collections::HashMap;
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

/// The served Inkling geometry: the only one the cooperative kernel's launch guard admits.
const HIDDEN: usize = 2304;
const MIDDLE: usize = 1152;
const PICKS: usize = 8;
/// Sentinel bytes around every buffer, as in the dense GEMV device tests.
const PAD: usize = 1024;
const SENT: [u8; 4] = 0x7fc0_dead_u32.to_le_bytes();
/// Cases kept on the device at once: one per generated case of the default campaign, at most
/// 24 x 48 MB of expert stacks. A smaller cache re-uploads a stack on most runs.
const LOADED_MAX: usize = 24;
const OP_NAMES: [&str; 3] = ["set_policy", "run", "reset_optional_bits"];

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

/// One generated expert call: everything the launch guard does not fix.
#[derive(Clone, Debug)]
struct CaseSpec {
    experts: usize,
    picks: [u32; PICKS],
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

fn case_strategy() -> impl Strategy<Value = CaseSpec> {
    (
        PICKS..=16,
        prop::array::uniform8(0u32..16),
        0u8..4,
        0u8..4,
        0u8..4,
        0u8..3,
        0u8..3,
        0u8..3,
        prop::sample::select(vec![0usize, 4]),
        any::<u64>(),
    )
        .prop_map(
            |(
                experts,
                raw_picks,
                pattern,
                scale_mode,
                pick_weight_mode,
                expert_scale_mode,
                cap_mode,
                x_mode,
                down_extra,
                seed,
            )| CaseSpec {
                experts,
                picks: raw_picks.map(|id| id % experts as u32),
                pattern,
                scale_mode,
                pick_weight_mode,
                expert_scale_mode,
                cap_mode,
                x_mode,
                down_extra,
                seed,
            },
        )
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
    (0..PICKS)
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
    (0..HIDDEN)
        .map(|index| match spec.x_mode {
            0 => (index % 7) as f32 / 8.0 - 0.375,
            1 => rng.unit() * 2.0 - 1.0,
            2 => 0.0,
            _ => (rng.unit() * 2.0 - 1.0) * 1.0e6,
        })
        .collect()
}

/// Device bytes between two sentinels; `extra` shifts the first data byte past the allocation
/// start to test alignments.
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

/// A small input as uploaded; read back and compared after every call.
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

struct CaseData {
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
}

impl CaseData {
    fn new(rig: &Rig, spec: &CaseSpec) -> Self {
        let ctx = &rig.ctx;
        let shape = GgufMoeShape {
            hidden: HIDDEN,
            middle: MIDDLE,
            experts: spec.experts,
        };
        let dtypes = [GgufType::Nvfp4, GgufType::Nvfp4]
            .map(|kind| DenseDtype::from_gguf(kind).expect("the NVFP4 dtype"));
        let ids = spec
            .picks
            .iter()
            .flat_map(|id| id.to_le_bytes())
            .collect::<Vec<_>>();
        let mut swapped = ids.clone();
        swapped.swap(0, 4);
        let scales = [expert_scales(spec, true), expert_scales(spec, false)];
        Self {
            shape,
            dtypes,
            caps: caps(spec),
            gate: Padded::new(ctx, &rows(spec, spec.experts * 2 * MIDDLE, HIDDEN, 0x6a), 0),
            down: Padded::new(
                ctx,
                &rows(spec, spec.experts * HIDDEN, MIDDLE, 0x6b),
                spec.down_extra,
            ),
            inputs: vec![
                Input::new(ctx, f32_bytes(&activations(spec)), 0),
                Input::new(ctx, ids, 0),
                Input::new(ctx, f32_bytes(&pick_weights(spec)), 0),
                Input::new(ctx, f32_bytes(&scales[0]), 0),
                Input::new(ctx, f32_bytes(&scales[1]), 0),
            ],
            ids_swapped: Padded::new(ctx, &swapped, 0),
            scratch: Padded::new(
                ctx,
                &sentinel(shape.scratch_bytes(PICKS).expect("scratch size")),
                0,
            ),
        }
    }

    /// The production call under the context's current policy; the result bytes of `y`.
    fn call(&self, rig: &Rig, defect: Defect) -> Result<Vec<u8>, String> {
        let y = Padded::new(&rig.ctx, &sentinel(HIDDEN * 4), 0);
        let ids = if matches!(defect, Defect::SwappedPicks) {
            &self.ids_swapped
        } else {
            &self.inputs[1].buf
        };
        rig.ctx
            .gguf_moe_scheduled(
                &rig.stream,
                GgufMoeCall {
                    shape: self.shape,
                    dtypes: self.dtypes,
                    caps: self.caps,
                    picks: GgufMoePicks::Device {
                        count: PICKS,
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
            )
            .map_err(|error| format!("{error:?}"))?;
        rig.stream
            .synchronize()
            .map_err(|error| format!("{error:?}"))?;
        let all = y.read(&rig.ctx);
        Ok(all[y.lead..y.lead + y.len].to_vec())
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
    /// The call under test exchanges two picks: an altered dispatch geometry.
    SwappedPicks,
    /// The reference drifts by one unit in the last place in its first element.
    ReferenceUlp,
    /// The context is given a policy other than the one the model records.
    PolicyNotApplied,
    /// A new reference is replaced by the previous one: a stale reference model.
    StaleReference,
}

#[derive(Default)]
struct Coverage {
    ops: [u64; 3],
    transitions: HashMap<(u8, u8), u64>,
    coop: [u64; 2],
    weight_visit: [u64; 2],
    alignment: [u64; 2],
    scale_modes: [u64; 4],
    patterns: [u64; 4],
    last: Option<u8>,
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

    fn record_run(&mut self, policy: &DenseGroupPolicy, spec: &CaseSpec) {
        self.coop[usize::from(policy.nvfp4_down_coop)] += 1;
        self.weight_visit[usize::from(policy.weight_visit)] += 1;
        self.alignment[usize::from(spec.down_extra == 4)] += 1;
        self.scale_modes[spec.scale_mode as usize] += 1;
        self.patterns[spec.pattern as usize] += 1;
    }
}

struct Shared<'a> {
    rig: &'a Rig,
    cases: &'a [CaseSpec],
    loaded: RefCell<HashMap<usize, Rc<CaseData>>>,
    loaded_order: RefCell<Vec<usize>>,
    expected: RefCell<HashMap<(usize, bool), Vec<u8>>>,
    last_baseline: RefCell<Option<Vec<u8>>>,
    coverage: RefCell<Coverage>,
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
            coverage: RefCell::new(Coverage::default()),
        }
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

    /// The reference result of a case: the split path with the cooperative bit clear, under
    /// the same `weight_visit` bit as the call it is compared with.
    fn baseline(
        &self,
        key: (usize, bool),
        policy: DenseGroupPolicy,
        defect: Defect,
    ) -> Result<Vec<u8>, String> {
        if let Some(bytes) = self.expected.borrow().get(&key) {
            return Ok(bytes.clone());
        }
        let data = self.load(key.0);
        let reference = DenseGroupPolicy {
            nvfp4_down_coop: false,
            ..policy
        };
        self.rig.ctx.set_dense_group_policy(reference);
        let bytes = data.call(self.rig, Defect::None);
        self.rig.ctx.set_dense_group_policy(policy);
        let mut bytes = bytes?;
        if matches!(defect, Defect::ReferenceUlp) {
            bytes[0] ^= 1;
        }
        let stored = match defect {
            Defect::StaleReference => self
                .last_baseline
                .borrow()
                .clone()
                .unwrap_or_else(|| bytes.clone()),
            _ => bytes,
        };
        *self.last_baseline.borrow_mut() = Some(stored.clone());
        self.expected.borrow_mut().insert(key, stored.clone());
        Ok(stored)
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
        let data = shared.load(index);
        let baseline =
            shared.baseline((index, self.policy.weight_visit), self.policy, self.defect)?;
        let bytes = data.call(rig, self.defect)?;
        data.inputs_unchanged(rig)?;
        if bytes == sentinel(HIDDEN * 4) {
            return Err(format!("case {index}: the call wrote nothing"));
        }
        if bytes != baseline {
            let at = bytes
                .iter()
                .zip(&baseline)
                .position(|(left, right)| left != right)
                .unwrap_or(0);
            let end = (at + 4).min(bytes.len());
            return Err(format!(
                "case {index} under {:?}: element {at} is {:02x?}, the reference is {:02x?}",
                self.policy,
                &bytes[at..end],
                &baseline[at..end.min(baseline.len())]
            ));
        }
        shared
            .coverage
            .borrow_mut()
            .record_run(&self.policy, &shared.cases[index]);
        Ok(())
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
        ("coop_on".to_owned(), coverage.coop[1]),
        ("coop_off".to_owned(), coverage.coop[0]),
        ("weight_visit_on".to_owned(), coverage.weight_visit[1]),
        ("weight_visit_off".to_owned(), coverage.weight_visit[0]),
        ("down_aligned_8".to_owned(), coverage.alignment[0]),
        ("down_aligned_4".to_owned(), coverage.alignment[1]),
    ];
    for (mode, count) in coverage.scale_modes.iter().enumerate() {
        categories.push((format!("scale_mode_{mode}"), *count));
    }
    for (pattern, count) in coverage.patterns.iter().enumerate() {
        categories.push((format!("pattern_{pattern}"), *count));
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

/// Distinct generated cases per campaign; `FIFI_PROPERTY_DEVICE_CASES` overrides it.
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

fn directed_cases() -> Vec<CaseSpec> {
    vec![
        CaseSpec {
            experts: 8,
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
            experts: 9,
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

#[test]
fn policy_bits_never_change_the_moe_result() {
    let name = "nvfp4_down_coop.policy_bits_never_change_the_moe_result";
    if !device_present(name) {
        return;
    }
    let outcome = run_campaign(name, bounded_cases(), seed_for(name), Defect::None);
    for (index, op) in OP_NAMES.iter().enumerate() {
        assert!(outcome.coverage.ops[index] > 0, "{op} was never generated");
    }
    assert!(
        outcome.coverage.coop[0] > 0 && outcome.coverage.coop[1] > 0,
        "one of the two cooperative-bit states was never run"
    );
    assert!(
        outcome.coverage.alignment[0] > 0 && outcome.coverage.alignment[1] > 0,
        "one of the two staging paths of the cooperative kernel was never run"
    );
}

#[test]
fn directed_boundaries_cover_both_staging_paths_and_every_policy() {
    let name = "nvfp4_down_coop.directed_boundaries";
    if !device_present(name) {
        return;
    }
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
        coverage.alignment,
        [4, 4],
        "both staging paths, four runs each"
    );
    assert_eq!(
        coverage.coop,
        [4, 4],
        "both cooperative-bit states, four runs each"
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
        experts: PICKS - 1,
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
    for nvfp4_down_coop in [false, true] {
        rig.ctx.set_dense_group_policy(DenseGroupPolicy {
            decode_split: true,
            nvfp4_down_coop,
            ..DenseGroupPolicy::default()
        });
        let y = Padded::new(&rig.ctx, &sentinel(HIDDEN * 4), 0);
        let outcome = rig.ctx.gguf_moe_scheduled(
            &rig.stream,
            GgufMoeCall {
                shape: data.shape,
                dtypes: data.dtypes,
                caps: data.caps,
                picks: GgufMoePicks::Device {
                    count: PICKS,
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
            sentinel(HIDDEN * 4)[..],
            "a refused call must leave the output untouched"
        );
        data.inputs_unchanged(&rig)
            .expect("a refused call must leave the inputs untouched");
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
fn extended_campaign_is_opt_in() {
    let name = "nvfp4_down_coop.extended";
    if std::env::var_os("FIFI_PROPERTY_EXTENDED").is_none() || !device_present(name) {
        return;
    }
    run_campaign(name, extended_cases(), seed_for(name), Defect::None);
}

#[test]
fn fixed_seed_replay_reproduces_operation_digest() {
    let name = "nvfp4_down_coop.fixed_seed";
    if !device_present(name) {
        return;
    }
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
