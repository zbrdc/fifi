use std::{
    cell::RefCell,
    collections::{HashMap, HashSet},
    rc::Rc,
};

use super::{
    ExpertIndex, ExpertProjection, NemotronExecSpec, NemotronState, WeightSource,
    hybrid::{HybridConfig, HybridReport, HybridRuntime},
    invalid, product, read,
    state::BlockState,
    sum, tensor, validate,
};
use crate::expert_tier::{Coverage, GpuLayerPlan, Residency, TokenSplit};
use crate::{
    EngError,
    family::{
        nemotron::nemotron35::{
            diagnostics::HostSpan,
            forward::{
                attention_block_step_with_projector,
                mamba::{MambaConfig, mamba_block_forward_with_projector},
                moe::{
                    ExpertWeights, MlpWeights, MoeConfig, RoutedExpert, moe_apply_selected,
                    moe_apply_selected_packed, moe_apply_selected_routed,
                    moe_apply_selected_routed_batch, route_with_projector,
                },
                rms_norm,
            },
            projection::{HostProjector, project_rows},
        },
        project::Projector,
    },
    tensor::Tensor,
};

#[cfg(all(feature = "native-cuda", target_os = "linux"))]
use super::StoredWeight;
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
use crate::family::nemotron::nemotron35::{
    admission::cuda::CudaAdmission, cuda_projection::CudaProjector,
    forward::moe::moe_apply_selected_with_projector,
};

const ROOT: &str = "language_model.backbone.";

#[cfg(any(test, all(feature = "native-cuda", target_os = "linux")))]
mod chunk;

/// Wall-time totals per phase, filled only when NEM35_PHASE_TIMING is set.
/// shortcut: diagnostic probe; remove once the per-phase target is chosen.
static PHASES: std::sync::Mutex<[u128; 4]> = std::sync::Mutex::new([0; 4]);

fn phase_record(phase: usize, elapsed: std::time::Duration) {
    if std::env::var_os("NEM35_PHASE_TIMING").is_none() {
        return;
    }
    let Ok(mut totals) = PHASES.lock() else {
        return;
    };
    totals[phase] = totals[phase].saturating_add(elapsed.as_millis());
    let names = ["mamba", "attention", "moe", "head"];
    eprintln!(
        "phase {} ms: mamba {} attention {} moe {} head {}",
        names[phase], totals[0], totals[1], totals[2], totals[3]
    );
}

/// Cumulative device-call clock, so a token's device time is a difference of two snapshots.
#[derive(Clone, Copy, Debug, Default)]
struct DeviceSnapshot {
    call: std::time::Duration,
    upload: std::time::Duration,
    upload_bytes: u64,
}

// One long-lived projector per stack; the CUDA variant is about 200 bytes larger.
#[allow(clippy::large_enum_variant)]
enum StackProjector {
    Host(HostProjector),
    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    Cuda(CudaProjector),
}

impl Projector for StackProjector {
    type Weight = Tensor;

    fn linear(&mut self, weight: &Tensor, input: &[f32]) -> Result<Vec<f32>, EngError> {
        match self {
            Self::Host(projector) => projector.linear(weight, input),
            #[cfg(all(feature = "native-cuda", target_os = "linux"))]
            Self::Cuda(projector) => projector.linear(weight, input),
        }
    }

    // Host builds take the trait defaults (None); only the CUDA
    // projector overrides these name-based paths.
    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    fn linear_by_name(&mut self, name: &str, x: &[f32]) -> Option<Result<Vec<f32>, EngError>> {
        match self {
            Self::Host(_) => None,
            Self::Cuda(projector) => projector.linear_by_name(name, x),
        }
    }

    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    fn resident_shape(&self, name: &str) -> Option<[usize; 2]> {
        match self {
            Self::Host(_) => None,
            Self::Cuda(projector) => projector.resident_shape_of(name),
        }
    }

    fn expert_linear(
        &mut self,
        weight: &Tensor,
        expert: u32,
        input: &[f32],
    ) -> Result<Vec<f32>, EngError> {
        match self {
            Self::Host(projector) => projector.expert_linear(weight, expert, input),
            #[cfg(all(feature = "native-cuda", target_os = "linux"))]
            Self::Cuda(projector) => projector.expert_linear(weight, expert, input),
        }
    }

    fn rows(&mut self, table: &Tensor, rows: &[u32]) -> Result<Vec<f32>, EngError> {
        match self {
            Self::Host(projector) => projector.rows(table, rows),
            #[cfg(all(feature = "native-cuda", target_os = "linux"))]
            Self::Cuda(projector) => projector.rows(table, rows),
        }
    }
}

/// Reports whether NEM35_DECODED_A_B=1 forces the decoded route for one
/// measurement run. Diagnostic only; the default stays the device route.
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
fn decoded_ab_override() -> bool {
    static ONCE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ONCE.get_or_init(|| std::env::var_os("NEM35_DECODED_A_B").is_some_and(|v| v == "1"))
}

impl StackProjector {
    fn device_snapshot(&self) -> DeviceSnapshot {
        match self {
            Self::Host(_) => DeviceSnapshot::default(),
            #[cfg(all(feature = "native-cuda", target_os = "linux"))]
            Self::Cuda(projector) => {
                let stats = projector.stats();
                DeviceSnapshot {
                    call: stats.call,
                    upload: stats.upload,
                    upload_bytes: stats.upload_bytes,
                }
            }
        }
    }

    /// Head projection step. In greedy mode the host arm keeps its row while the device arm returns
    /// only the winning index without a vocabulary copy; when `want_logits` is true both arms
    /// return the full logits row.
    fn head(
        &mut self,
        weight: &Tensor,
        input: &[f32],
        vocab_size: u32,
        hidden: u32,
        want_logits: bool,
    ) -> Result<(u32, Option<Vec<f32>>), EngError> {
        match self {
            Self::Host(projector) => {
                let _ = want_logits;
                let (best, logits) =
                    head_logits_with(projector, input, weight, vocab_size, hidden)?;
                Ok((best, Some(logits)))
            }
            #[cfg(all(feature = "native-cuda", target_os = "linux"))]
            Self::Cuda(projector) => {
                if want_logits {
                    let (best, logits) =
                        head_logits_with(projector, input, weight, vocab_size, hidden)?;
                    return Ok((best, Some(logits)));
                }
                let (token, _) = projector.head_argmax(weight, input)?;
                if diag_top2() {
                    // Qualification diagnostic: the head row recomputed on the host with the
                    // kernel's own summation (strict column order, no fused multiply-add), so the
                    // top-two gap of each step can be logged and the device winner cross-checked.
                    // Never on the serving path.
                    let logits = host_head_logits(weight, input)?;
                    let top = top_two(&logits).ok_or_else(|| invalid("empty logits row"))?;
                    eprintln!(
                        "nem35_top2 {} {:e} {} {:e} device={token}",
                        top.best, top.best_value, top.second, top.second_value
                    );
                }
                Ok((token, None))
            }
        }
    }
}

#[derive(Clone, Copy)]
pub(super) enum HeadMode {
    Skip,
    Defer,
    Greedy,
    Logits,
    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    Compact {
        selected: u32,
        sampler_vocab: usize,
    },
}

#[cfg(not(test))]
#[derive(Clone, Copy)]
struct GreedyHeadControl;
#[cfg(not(test))]
impl GreedyHeadControl {
    const fn new() -> Self {
        Self
    }
    const fn suppresses(&self) -> bool {
        false
    }
}

#[cfg(test)]
#[derive(Clone, Copy)]
struct GreedyHeadControl(bool);
#[cfg(test)]
impl GreedyHeadControl {
    const fn new() -> Self {
        Self(false)
    }
    const fn suppresses(&self) -> bool {
        self.0
    }
}

/// NEM35_DIAG_TOP2=1 logs the top-two logits of every step on the CUDA head (diagnostic only).
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
fn diag_top2() -> bool {
    static ONCE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ONCE.get_or_init(|| std::env::var_os("NEM35_DIAG_TOP2").is_some_and(|v| v == "1"))
}

/// The head row on the host: one strict left-to-right sum per row, the order of the device kernel.
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
fn host_head_logits(weight: &Tensor, input: &[f32]) -> Result<Vec<f32>, EngError> {
    let bytes = weight
        .host_bytes()
        .ok_or_else(|| invalid("head weight is not host-backed"))?;
    let row_bytes = input.len() * 4;
    let rows = bytes.len() / row_bytes;
    let threads = std::thread::available_parallelism().map_or(1, |count| count.get().min(12));
    let per_thread = rows.div_ceil(threads).max(1);
    let mut logits = vec![0.0_f32; rows];
    std::thread::scope(|scope| {
        for (block, out) in logits.chunks_mut(per_thread).enumerate() {
            let first = block * per_thread;
            scope.spawn(move || {
                for (offset, slot) in out.iter_mut().enumerate() {
                    let start = (first + offset) * row_bytes;
                    let mut sum = 0.0_f32;
                    for (code, x) in bytes[start..start + row_bytes]
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .zip(input)
                    {
                        sum += f32::from_le_bytes(*code) * x;
                    }
                    *slot = sum;
                }
            });
        }
    });
    Ok(logits)
}

/// The two largest logits with their ids; the lowest id wins a tie, like the greedy head.
#[derive(Debug, PartialEq)]
struct TopTwo {
    best: u32,
    best_value: f32,
    second: u32,
    second_value: f32,
}

#[cfg_attr(
    not(all(feature = "native-cuda", target_os = "linux")),
    allow(dead_code)
)]
fn top_two(logits: &[f32]) -> Option<TopTwo> {
    let mut iter = logits.iter().copied().enumerate();
    let (mut best, mut best_value) = iter.next()?;
    let (mut second, mut second_value) = (usize::MAX, f32::NEG_INFINITY);
    for (index, value) in iter {
        if value > best_value {
            (second, second_value) = (best, best_value);
            (best, best_value) = (index, value);
        } else if value > second_value || second == usize::MAX {
            (second, second_value) = (index, value);
        }
    }
    (second != usize::MAX).then_some(TopTwo {
        best: best as u32,
        best_value,
        second: second as u32,
        second_value,
    })
}

/// Token-by-token Nemotron execution. Each successful step publishes one complete session state.
/// Block math and state remain on the host; the selected projector runs matrix projections.
/// Dense weights are retained once fetched for the stack lifetime; experts are fetched through
/// the source on every use, so the source's cache alone bounds expert residency.
/// Each expert projection is validated against the execution geometry once per run, not per use:
/// the checkpoint is read-only and identity-bound at admission, so a key that validated once
/// keeps immutable bytes for the whole run. No backend activation quantization is performed.
struct BatchUndo {
    part: usize,
    visit: usize,
    offset: usize,
    keys: Vec<f32>,
    values: Vec<f32>,
}

pub(crate) struct NemotronShared<S> {
    source: RefCell<S>,
    dense: RefCell<HashMap<String, Tensor>>,
    /// Names that went FP8/BF16 device-resident: dense_weight caches a
    /// dummy (not the decoded F32) for these; linear_by_name handles compute.
    resident_loaded: RefCell<std::collections::HashSet<String>>,
    trusted_experts: RefCell<HashSet<(u32, ExpertIndex, ExpertProjection)>>,
    /// Cached expert weight tensors (shared expert etc.) — eliminates the
    /// per-token mmap re-read that cost 242.5ms/layer (cpu_routed split).
    expert_cache: RefCell<HashMap<(u32, ExpertIndex, ExpertProjection), Tensor>>,
    projector: RefCell<StackProjector>,
    hybrid: RefCell<Option<HybridRuntime>>,
    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    ledger: RefCell<
        Option<(
            std::sync::Arc<crate::family::mem::resource_ledger::ResourceLedger>,
            crate::family::mem::resource_ledger::ResourceOwnerId,
        )>,
    >,
}

/// Shared-weight fork source for creating additional sessions over one stack.
pub(crate) struct NemotronFork<S> {
    spec: NemotronExecSpec,
    capacity: u32,
    shared: Rc<NemotronShared<S>>,
    /// Direct exact-body width inherited by every session forked from this stack.
    direct_window_rows: usize,
}

impl<S: WeightSource> NemotronFork<S> {
    pub(crate) fn new_stack(&self) -> Result<NemotronStack<S>, EngError> {
        let state = NemotronState::new(&self.spec, self.capacity)?;
        let layout = self.spec.canonical_state_layout(self.capacity)?;
        let kv_state = crate::family::step::host_state::HostStepState::new(layout)
            .map_err(|e| invalid(&format!("{e:?}")))?;
        Ok(NemotronStack {
            spec: self.spec.clone(),
            shared: Rc::clone(&self.shared),
            pristine: state,
            working: None,
            kv_state,
            attn_visit_of_block: visit_slots(
                &self.spec,
                super::super::NemotronBlockKind::Attention,
            ),
            #[cfg(all(feature = "native-cuda", target_os = "linux"))]
            mamba_visit_of_block: visit_slots(&self.spec, super::super::NemotronBlockKind::Mamba),
            #[cfg(all(feature = "native-cuda", target_os = "linux"))]
            device_mamba: RefCell::new(None),
            logits: None,
            compact_row: None,
            head_hidden: None,
            next_id: None,
            greedy_head_control: GreedyHeadControl::new(),
            resident_guard_fired: false,
            direct_window_rows: self.direct_window_rows,
        })
    }

    #[cfg(test)]
    pub(crate) fn set_direct_window_rows_for_test(&mut self, rows: usize) {
        assert!((1..=crate::family::step::EXACT_BATCH_ROWS).contains(&rows));
        self.direct_window_rows = rows;
    }
}

pub struct NemotronStack<S> {
    spec: NemotronExecSpec,
    shared: Rc<NemotronShared<S>>,
    pristine: NemotronState,
    working: Option<NemotronState>,
    /// Canonical [`crate::family::step::host_state::HostStepState`] backing this session's
    /// incremental attention K/V planes and `step-state-v2` snapshot serialization.
    kv_state: crate::family::step::host_state::HostStepState,
    attn_visit_of_block: Vec<Option<usize>>,
    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    mamba_visit_of_block: Vec<Option<usize>>,
    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    device_mamba: RefCell<Option<crate::family::step::mamba::F32MambaMirror>>,
    logits: Option<Vec<f32>>,
    #[cfg_attr(
        not(all(feature = "native-cuda", target_os = "linux")),
        allow(dead_code, reason = "populated by CUDA compact scoring")
    )]
    compact_row: Option<crate::family::scoring::CompactRow>,
    /// Post-`norm_f` hidden row saved when CUDA greedy argmax runs without downloading logits,
    /// allowing exact on-demand `lm_head` projection if the job transitions to host sampling or
    /// grammar masking before the next forward pass.
    head_hidden: Option<Vec<f32>>,
    next_id: Option<u32>,
    greedy_head_control: GreedyHeadControl,
    resident_guard_fired: bool,
    /// The qualified direct exact-body width; the executor chunks larger caller windows here.
    direct_window_rows: usize,
}

fn visit_slots(
    spec: &NemotronExecSpec,
    target: super::super::NemotronBlockKind,
) -> Vec<Option<usize>> {
    let mut next_visit = 0usize;
    spec.blocks
        .iter()
        .map(|kind| {
            if *kind == target {
                let v = next_visit;
                next_visit += 1;
                Some(v)
            } else {
                None
            }
        })
        .collect()
}

#[cfg(all(feature = "native-cuda", target_os = "linux"))]
fn mamba_dims_for(spec: &NemotronExecSpec) -> crate::family::step::mamba::MambaDims {
    let m = spec.mamba;
    crate::family::step::mamba::MambaDims {
        num_heads: m.heads as usize,
        head_dim: m.head_dim as usize,
        state_size: m.state_size as usize,
        n_groups: m.groups as usize,
        conv_kernel: m.conv_kernel as usize,
        eps: spec.geometry.layer_norm_epsilon as f32,
        time_step_min: 0.001,
    }
}

impl<S: WeightSource> NemotronStack<S> {
    pub fn new(spec: NemotronExecSpec, source: S, state: NemotronState) -> Result<Self, EngError> {
        Self::check_initial_state(&spec, &state)?;
        Self::from_validated(spec, source, state, StackProjector::Host(HostProjector))
    }

    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    pub(crate) fn new_cuda(
        spec: NemotronExecSpec,
        source: S,
        state: NemotronState,
        admission: CudaAdmission,
    ) -> Result<Self, EngError> {
        Self::check_initial_state(&spec, &state)?;
        let projector = StackProjector::Cuda(CudaProjector::new(admission)?);
        Self::from_validated(spec, source, state, projector)
    }

    /// Like [`Self::new`], with the routed experts served by the CPU kernel (host projector).
    pub(crate) fn new_hybrid(
        spec: NemotronExecSpec,
        source: S,
        state: NemotronState,
        config: HybridConfig,
    ) -> Result<Self, EngError> {
        let mut stack = Self::new(spec, source, state)?;
        stack.enable_hybrid(config)?;
        Ok(stack)
    }

    /// Like [`Self::new_cuda`], with the routed experts on the CPU kernel and a few layers
    /// resident on the device (decode on the 3090 of a checkpoint that does not fit it).
    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    pub(crate) fn new_cuda_hybrid(
        spec: NemotronExecSpec,
        mut source: S,
        state: NemotronState,
        mut admission: CudaAdmission,
        config: HybridConfig,
    ) -> Result<Self, EngError> {
        Self::check_initial_state(&spec, &state)?;
        streaming::reserve_streaming(&spec, &mut source, state.capacity, &mut admission)?;
        let mut stack = Self::new_cuda(spec, source, state, admission)?;
        stack.enable_hybrid(config)?;
        Ok(stack)
    }

    fn check_initial_state(spec: &NemotronExecSpec, state: &NemotronState) -> Result<(), EngError> {
        if state.spec != *spec || state.position != 0 {
            return Err(invalid(
                "stack requires a fresh state with matching execution geometry",
            ));
        }
        Ok(())
    }

    fn from_validated(
        spec: NemotronExecSpec,
        source: S,
        state: NemotronState,
        projector: StackProjector,
    ) -> Result<Self, EngError> {
        let layout = spec.canonical_state_layout(state.capacity)?;
        let kv_state = crate::family::step::host_state::HostStepState::new(layout)
            .map_err(|e| invalid(&format!("{e:?}")))?;
        let shared = Rc::new(NemotronShared {
            source: RefCell::new(source),
            dense: RefCell::new(HashMap::new()),
            resident_loaded: RefCell::new(std::collections::HashSet::new()),
            trusted_experts: RefCell::new(HashSet::new()),
            expert_cache: RefCell::new(HashMap::new()),
            projector: RefCell::new(projector),
            hybrid: RefCell::new(None),
            #[cfg(all(feature = "native-cuda", target_os = "linux"))]
            ledger: RefCell::new(None),
        });
        Ok(Self {
            attn_visit_of_block: visit_slots(&spec, super::super::NemotronBlockKind::Attention),
            #[cfg(all(feature = "native-cuda", target_os = "linux"))]
            mamba_visit_of_block: visit_slots(&spec, super::super::NemotronBlockKind::Mamba),
            #[cfg(all(feature = "native-cuda", target_os = "linux"))]
            device_mamba: RefCell::new(None),
            spec,
            shared,
            pristine: state,
            working: None,
            kv_state,
            logits: None,
            compact_row: None,
            head_hidden: None,
            next_id: None,
            greedy_head_control: GreedyHeadControl::new(),
            resident_guard_fired: false,
            direct_window_rows: crate::family::step::EXACT_BATCH_ROWS,
        })
    }

    pub(crate) fn fork_handle(&self) -> NemotronFork<S> {
        NemotronFork {
            spec: self.spec.clone(),
            capacity: self.pristine.capacity,
            shared: Rc::clone(&self.shared),
            direct_window_rows: self.direct_window_rows,
        }
    }

    /// Creates an independent state part over the same weights, expert caches and projector.
    #[cfg(test)]
    pub(crate) fn new_part(&self) -> Result<Self, EngError> {
        let mut part = self.fork_handle().new_stack()?;
        part.greedy_head_control = self.greedy_head_control;
        Ok(part)
    }

    /// The direct exact-body width qualified for this stack. Callers chunk larger windows at
    /// this runtime value rather than at a scheduler-global row count.
    pub(crate) fn direct_window_rows(&self) -> usize {
        self.direct_window_rows
    }

    #[cfg(test)]
    pub(crate) fn set_direct_window_rows_for_test(&mut self, rows: usize) {
        assert!((1..=crate::family::step::EXACT_BATCH_ROWS).contains(&rows));
        self.direct_window_rows = rows;
    }

    /// True when this stack can step several session parts together exactly (no hybrid tier).
    pub(crate) fn supports_exact_batch(&self) -> bool {
        self.shared.hybrid.borrow().is_none()
    }

    /// Exchanges the per-session state between two stacks that share one weight handle.
    #[cfg(test)]
    pub(crate) fn swap_part(&mut self, other: &mut Self) -> Result<(), EngError> {
        if !Rc::ptr_eq(&self.shared, &other.shared) || self.spec != other.spec {
            return Err(invalid("parts must share one model geometry"));
        }
        std::mem::swap(&mut self.pristine, &mut other.pristine);
        std::mem::swap(&mut self.working, &mut other.working);
        std::mem::swap(&mut self.kv_state, &mut other.kv_state);
        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
        std::mem::swap(&mut self.device_mamba, &mut other.device_mamba);
        std::mem::swap(&mut self.logits, &mut other.logits);
        std::mem::swap(&mut self.compact_row, &mut other.compact_row);
        std::mem::swap(&mut self.head_hidden, &mut other.head_hidden);
        std::mem::swap(&mut self.next_id, &mut other.next_id);
        Ok(())
    }

    /// Returns the live host state. While the CUDA Mamba device mirror is dirty, host Mamba
    /// tensors can lag behind device state until flushed via `export_state_snapshot()` or
    /// disabling `NEM35_DEVICE_CHAIN`.
    pub fn state(&self) -> &NemotronState {
        self.working.as_ref().unwrap_or(&self.pristine)
    }

    pub(in super::super) fn resolve_resource_ledger(
        &self,
    ) -> Result<std::sync::Arc<crate::family::mem::resource_ledger::ResourceLedger>, EngError> {
        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
        if let StackProjector::Cuda(cuda) = &*self.shared.projector.borrow() {
            let ctx = cuda.context();
            let dev_key = crate::family::mem::resource_ledger::ResourceLedger::cuda_device_key(ctx);
            let (ledger, _) =
                crate::family::mem::resource_ledger::ResourceLedger::shared_or_insert_for_device(
                    &dev_key,
                    || crate::family::mem::resource_ledger::ResourceLedger::cuda_arc(ctx),
                )?;
            ledger.check_stepper_worker_grant(&dev_key)?;
            return Ok(ledger);
        }
        Ok(crate::family::mem::resource_ledger::ResourceLedger::host_arc())
    }

    pub(in super::super) fn bind_resource_ledger(
        &self,
        ledger: &std::sync::Arc<crate::family::mem::resource_ledger::ResourceLedger>,
    ) {
        self.kv_state.bind_resource_ledger(
            std::sync::Arc::clone(ledger),
            ledger.canonical_host_domain(),
        );
        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
        {
            let owner = {
                let mut slot = self.shared.ledger.borrow_mut();
                match slot.as_ref() {
                    Some((existing, owner)) => {
                        assert!(
                            std::sync::Arc::ptr_eq(existing, ledger),
                            "NemotronShared already bound to a different ResourceLedger"
                        );
                        *owner
                    }
                    None => {
                        let owner = ledger.register_owner(
                            crate::family::mem::resource_ledger::ResourceOwnerKind::Engine,
                            "nemotron35_cuda",
                        );
                        *slot = Some((std::sync::Arc::clone(ledger), owner));
                        owner
                    }
                }
            };
            if let StackProjector::Cuda(cuda) = &mut *self.shared.projector.borrow_mut() {
                cuda.bind_resource_ledger(ledger, owner);
            }
            if let Some(m) = self.device_mamba.borrow_mut().as_mut() {
                m.bind_resource_ledger(ledger, owner);
            }
        }
    }

    /// Drops live replacements without reallocating state or reloading the retained weights.
    pub fn reset(&mut self) {
        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
        if let Some(m) = self.device_mamba.borrow_mut().as_mut() {
            m.invalidate();
        }
        self.working = None;
        self.logits = None;
        self.head_hidden = None;
        self.compact_row = None;
        self.next_id = None;
    }

    /// Test seam: simulates a device-greedy head run (retaining only `head_hidden` and `next_id`)
    /// so host tests cover `ensure_logits()` and mode transitions identically to CUDA.
    #[cfg(test)]
    pub(in super::super) fn set_greedy_head_only(&mut self, enabled: bool) {
        self.greedy_head_control.0 = enabled;
    }

    #[cfg(test)]
    pub(in super::super) fn has_head_hidden(&self) -> bool {
        self.head_hidden.is_some()
    }

    /// Test seam: the expert weight cache otherwise makes a warm decode skip
    /// `WeightSource::expert` entirely, so executor tests clear it to inject
    /// decode-time failures and count per-token fetches.
    #[cfg(test)]
    pub(crate) fn clear_expert_cache(&mut self) {
        self.shared.expert_cache.borrow_mut().clear();
    }

    pub(crate) fn vocab_size(&self) -> u32 {
        self.spec.geometry.vocab_size
    }

    pub(crate) fn context_capacity(&self) -> u32 {
        self.pristine.capacity
    }

    pub fn logits(&self) -> Option<&[f32]> {
        self.logits.as_deref()
    }

    /// Materializes full vocabulary logits from the saved post-`norm_f` hidden row when the last
    /// head pass only fetched a device argmax token. Preserves `head_hidden` if projection fails.
    pub(in super::super) fn ensure_logits(&mut self) -> Result<&[f32], EngError> {
        if self.logits.is_none() {
            let hidden_row = self.head_hidden.take().ok_or_else(|| {
                invalid("logits are unavailable before prefill or a decoding step")
            })?;
            let (pick, row) = match self.run_head_projection(&hidden_row, true) {
                Ok((pick, Some(row))) => (pick, row),
                Ok((_, None)) => {
                    self.head_hidden = Some(hidden_row);
                    return Err(invalid("lm_head projection produced no logits"));
                }
                Err(err) => {
                    self.head_hidden = Some(hidden_row);
                    return Err(err);
                }
            };
            self.next_id = Some(pick);
            self.logits = Some(row);
        }
        Ok(self.logits.as_deref().expect("logits just populated"))
    }

    /// True for a CUDA projector that supports device shortlist sampling.
    pub(in super::super) fn supports_device_shortlist(&self) -> bool {
        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
        {
            matches!(&*self.shared.projector.borrow(), StackProjector::Cuda(_))
        }
        #[cfg(not(all(feature = "native-cuda", target_os = "linux")))]
        {
            false
        }
    }

    /// Draws one token via the CUDA shortlist head (`176–240 B/tok` D2H) from saved
    /// `head_hidden`. Restores `head_hidden` on `Ok(None)` or error.
    pub(in super::super) fn try_sample_shortlist(
        &mut self,
        sampler: &mut crate::family::sampler::Sampler,
        sampler_vocab: usize,
        bitmask: Option<&crate::tokenizer::lazy_grammar::LogitBitmask>,
    ) -> Result<Option<u32>, EngError> {
        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
        {
            if self.logits.is_some() || !self.supports_device_shortlist() {
                return Ok(None);
            }
            let Some(hidden_row) = self.head_hidden.take() else {
                return Ok(None);
            };
            let res = self.with_lm_head(|projector, head, _, _| match projector {
                StackProjector::Cuda(cuda) => {
                    cuda.head_shortlist_sample(head, &hidden_row, sampler, sampler_vocab, bitmask)
                }
                StackProjector::Host(_) => Ok(None),
            });
            match res {
                Ok(Some(token)) => {
                    self.next_id = None;
                    Ok(Some(token))
                }
                Ok(None) => {
                    self.head_hidden = Some(hidden_row);
                    Ok(None)
                }
                Err(err) => {
                    self.head_hidden = Some(hidden_row);
                    Err(err)
                }
            }
        }
        #[cfg(not(all(feature = "native-cuda", target_os = "linux")))]
        {
            let _ = (sampler, sampler_vocab, bitmask);
            Ok(None)
        }
    }

    fn with_lm_head<R>(
        &mut self,
        f: impl FnOnce(&mut StackProjector, &Tensor, u32, u32) -> Result<R, EngError>,
    ) -> Result<R, EngError> {
        let g = self.spec.geometry;
        let head_start = std::time::Instant::now();
        let head = self.dense_weight(
            "language_model.lm_head.weight",
            &[g.vocab_size, g.hidden_size],
        )?;
        let out = {
            let mut projector = self.shared.projector.borrow_mut();
            f(&mut projector, &head, g.vocab_size, g.hidden_size)?
        };
        phase_record(3, head_start.elapsed());
        Ok(out)
    }

    fn run_head_projection(
        &mut self,
        hidden_row: &[f32],
        want_logits: bool,
    ) -> Result<(u32, Option<Vec<f32>>), EngError> {
        self.with_lm_head(|projector, head, vocab, hidden| {
            projector.head(head, hidden_row, vocab, hidden, want_logits)
        })
    }

    /// The greedy prediction following the tokens consumed so far, without consuming it.
    pub fn last_prediction(&self) -> Option<u32> {
        self.next_id
    }

    /// Feeds every token through the trunk without computing the tail LM head projection.
    pub(crate) fn prefill_prefix(&mut self, tokens: &[u32]) -> Result<(), EngError> {
        self.prefill_with_head(tokens, false)
    }

    pub fn prefill(&mut self, tokens: &[u32]) -> Result<(), EngError> {
        self.prefill_with_head(tokens, true)
    }

    fn prefill_with_head(&mut self, tokens: &[u32], last_head: bool) -> Result<(), EngError> {
        if tokens.len() > (self.state().capacity - self.state().position) as usize {
            return Err(invalid("context capacity exceeded"));
        }
        if tokens.iter().any(|&t| t >= self.spec.geometry.vocab_size) {
            return Err(invalid("token exceeds vocabulary"));
        }
        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
        // Hybrid (CPU-expert) only: the plain CUDA stack's multi-row MoE
        // would multiply rows x top-k pairs into nvfp4_matvec_batch_keyed,
        // which the packed path documents as zeroing at production shapes.
        if matches!(&*self.shared.projector.borrow(), StackProjector::Cuda(_))
            && self.shared.hybrid.borrow().is_some()
        {
            let value = std::env::var_os("NEM35_CUDA_CHUNK_PREFILL");
            if let Some(rows) = chunk::parse_rows(value.as_deref())? {
                return self.prefill_chunked(tokens, rows);
            }
        }
        // Only the last prefill token's prediction is consumed; skipping
        // the head (a full-vocab matvec) for the rest is bit-identical.
        let Some(last) = tokens.len().checked_sub(1) else {
            return Ok(());
        };
        for (index, &token) in tokens.iter().enumerate() {
            let mode = if last_head && index == last {
                HeadMode::Greedy
            } else {
                HeadMode::Skip
            };
            self.step_inner(token, mode)?;
        }
        Ok(())
    }

    /// Steps one exact row per part through the shared weights in one layer-major pass.
    ///
    /// Mamba and attention stay per-row over each part's own recurrent and key/value state; routed MoE
    /// runs its existing batched row path. Attention key and value writes are logged so a failed pass leaves
    /// every part untouched and the caller can retry the already-sampled rows sequentially.
    #[cfg(all(test, feature = "native-cuda", target_os = "linux"))]
    pub(crate) fn step_parts(
        parts: &mut [&mut Self],
        tokens: &[u32],
        need_logits: &[bool],
    ) -> Result<(), EngError> {
        Self::step_parts_inner(parts, tokens, need_logits, None)
    }

    /// Batched step that skips LM head projection for rows where `defer_head[i]` is true.
    pub(crate) fn step_parts_deferred(
        parts: &mut [&mut Self],
        tokens: &[u32],
        need_logits: &[bool],
        defer_head: &[bool],
    ) -> Result<(), EngError> {
        Self::step_parts_inner(parts, tokens, need_logits, Some(defer_head))
    }

    fn step_parts_inner(
        parts: &mut [&mut Self],
        tokens: &[u32],
        need_logits: &[bool],
        defer_head: Option<&[bool]>,
    ) -> Result<(), EngError> {
        let n = parts.len();
        let direct = parts.first().map_or(0, |part| part.direct_window_rows);
        if n == 0
            || n > direct
            || tokens.len() != n
            || need_logits.len() != n
            || defer_head.is_some_and(|d| d.len() != n)
        {
            return Err(invalid(&format!(
                "exact batch needs 1..={direct} parts with matching tokens and head modes"
            )));
        }
        let shared = Rc::clone(&parts[0].shared);
        let spec = parts[0].spec.clone();
        if shared.hybrid.borrow().is_some()
            || parts.iter().any(|part| {
                !Rc::ptr_eq(&part.shared, &shared)
                    || part.spec != spec
                    || part.direct_window_rows != direct
            })
        {
            return Err(invalid(
                "exact batch requires non-hybrid parts of one stack",
            ));
        }
        let g = spec.geometry;
        let width = g.hidden_size as usize;
        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
        {
            let use_cuda_mamba = matches!(
                &*shared.projector.borrow(),
                StackProjector::Cuda(c) if c.mamba_device_chain_enabled()
            );
            for part in parts.iter_mut() {
                if use_cuda_mamba {
                    part.prepare_device_mamba()?;
                } else {
                    part.flush_device_mamba()?;
                }
            }
        }
        let mut next_states = Vec::with_capacity(n);
        for (index, part) in parts.iter().enumerate() {
            let state = part.state();
            if state.position >= state.capacity {
                return Err(invalid("context capacity exceeded"));
            }
            if tokens[index] >= g.vocab_size {
                return Err(invalid("token exceeds vocabulary"));
            }
            next_states.push(state.clone());
        }
        let embedding = parts[0].dense_weight(
            &format!("{ROOT}embeddings.weight"),
            &[g.vocab_size, g.hidden_size],
        )?;
        let embedding_bytes = embedding
            .host_bytes()
            .ok_or_else(|| invalid("embedding not host-backed"))?;
        let mut hidden_values = Vec::with_capacity(n * width);
        for &token in tokens {
            let start = token as usize * width;
            let row = &embedding_bytes[start * 4..(start + width) * 4];
            hidden_values.extend(
                row.as_chunks::<4>()
                    .0
                    .iter()
                    .map(|bytes| f32::from_le_bytes(*bytes)),
            );
        }
        let mut hidden = tensor(&[n as u32, g.hidden_size], &hidden_values)?;
        let mut undo: Vec<BatchUndo> = Vec::new();
        let outcome = (|| -> Result<(), EngError> {
            for block in 0..spec.blocks.len() {
                let prefix = format!("{ROOT}layers.{block}.");
                let norm =
                    parts[0].dense_weight(&format!("{prefix}norm.weight"), &[g.hidden_size])?;
                match &next_states[0].blocks[block] {
                    BlockState::Mamba { .. } => {
                        let weights = parts[0].load_mamba_weights(&prefix)?;
                        let values = read(&hidden, &[n as u32, g.hidden_size])?;
                        let mut outputs = Vec::with_capacity(values.len());
                        for (index, row) in values.chunks_exact(width).enumerate() {
                            let input_row = tensor(&[1, g.hidden_size], row)?;
                            let BlockState::Mamba { conv, ssm } =
                                &mut next_states[index].blocks[block]
                            else {
                                unreachable!();
                            };
                            let out = run_mamba_row(
                                &mut shared.projector.borrow_mut(),
                                &prefix,
                                &norm,
                                &input_row,
                                &weights,
                                conv,
                                ssm,
                                #[cfg(all(feature = "native-cuda", target_os = "linux"))]
                                Some(&parts[index].device_mamba),
                                #[cfg(all(feature = "native-cuda", target_os = "linux"))]
                                parts[index].mamba_visit_of_block[block],
                            )?;
                            outputs.extend(read(&out, &[1, g.hidden_size])?);
                        }
                        hidden = tensor(&[n as u32, g.hidden_size], &outputs)?;
                    }
                    BlockState::Attention => {
                        let kv_width = product(g.num_key_value_heads, g.head_dim)? as usize;
                        let q = parts[0].mixer_weight(
                            &prefix,
                            "q_proj.weight",
                            &[g.hidden_size, g.hidden_size],
                        )?;
                        let k = parts[0].mixer_weight(
                            &prefix,
                            "k_proj.weight",
                            &[kv_width as u32, g.hidden_size],
                        )?;
                        let v = parts[0].mixer_weight(
                            &prefix,
                            "v_proj.weight",
                            &[kv_width as u32, g.hidden_size],
                        )?;
                        let o = parts[0].mixer_weight(
                            &prefix,
                            "o_proj.weight",
                            &[g.hidden_size, g.hidden_size],
                        )?;
                        let visit = parts[0]
                            .attn_visit_of_block
                            .get(block)
                            .copied()
                            .flatten()
                            .ok_or_else(|| invalid("missing attention visit slot"))?;
                        let values = read(&hidden, &[n as u32, g.hidden_size])?;
                        let mut outputs = Vec::with_capacity(values.len());
                        for (index, row) in values.chunks_exact(width).enumerate() {
                            let position = next_states[index].position as usize;
                            let offset = position * kv_width;
                            let (keys, values_plane) =
                                match parts[index].kv_state.visit_kv_mut(visit) {
                                    Some((keys, Some(values))) => (keys, values),
                                    Some((_, None)) => {
                                        return Err(invalid(
                                            "Nemotron attention visit lacks value plane",
                                        ));
                                    }
                                    None => return Err(invalid("missing attention KV planes")),
                                };
                            if keys.len() != values_plane.len() || offset + kv_width > keys.len() {
                                return Err(invalid(
                                    "attention key/value cache cannot hold this position",
                                ));
                            }
                            undo.push(BatchUndo {
                                part: index,
                                visit,
                                offset,
                                keys: keys[offset..offset + kv_width].to_vec(),
                                values: values_plane[offset..offset + kv_width].to_vec(),
                            });
                            let out = attention_block_step_with_projector(
                                &norm,
                                row,
                                &q,
                                &k,
                                &v,
                                &o,
                                keys,
                                values_plane,
                                position,
                                g.num_attention_heads,
                                g.num_key_value_heads,
                                g.head_dim,
                                g.layer_norm_epsilon as f32,
                                &mut *shared.projector.borrow_mut(),
                                #[cfg(all(feature = "native-cuda", target_os = "linux"))]
                                Some(&format!("{prefix}mixer.q_proj.weight")),
                                #[cfg(all(feature = "native-cuda", target_os = "linux"))]
                                Some(&format!("{prefix}mixer.k_proj.weight")),
                                #[cfg(all(feature = "native-cuda", target_os = "linux"))]
                                Some(&format!("{prefix}mixer.v_proj.weight")),
                                #[cfg(all(feature = "native-cuda", target_os = "linux"))]
                                Some(&format!("{prefix}mixer.o_proj.weight")),
                                #[cfg(not(all(feature = "native-cuda", target_os = "linux")))]
                                None,
                                #[cfg(not(all(feature = "native-cuda", target_os = "linux")))]
                                None,
                                #[cfg(not(all(feature = "native-cuda", target_os = "linux")))]
                                None,
                                #[cfg(not(all(feature = "native-cuda", target_os = "linux")))]
                                None,
                            )
                            .map_err(block_error)?;
                            outputs.extend_from_slice(&out);
                        }
                        hidden = tensor(&[n as u32, g.hidden_size], &outputs)?;
                    }
                    BlockState::Moe => {
                        hidden = parts[0].moe(block as u32, &prefix, &norm, &hidden)?;
                    }
                }
            }
            for state in &mut next_states {
                state.position = state
                    .position
                    .checked_add(1)
                    .ok_or_else(|| invalid("position overflow"))?;
            }
            let final_norm =
                parts[0].dense_weight(&format!("{ROOT}norm_f.weight"), &[g.hidden_size])?;
            let normalized =
                rms_norm(&hidden, &final_norm, g.layer_norm_epsilon as f32).map_err(block_error)?;
            let rows = read(&normalized, &[n as u32, g.hidden_size])?;
            let mut picks: Vec<Option<u32>> = Vec::with_capacity(n);
            let mut logits: Vec<Option<Vec<f32>>> = Vec::with_capacity(n);
            let mut hidden_rows: Vec<Option<Vec<f32>>> = Vec::with_capacity(n);
            for (index, row) in rows.chunks_exact(width).enumerate() {
                let defer = defer_head.is_some_and(|d| d[index]);
                if defer {
                    picks.push(None);
                    logits.push(None);
                    hidden_rows.push(Some(row.to_vec()));
                    continue;
                }
                let want = need_logits[index];
                let suppress = parts[index].greedy_head_control.suppresses();
                let (pick, mut projected) = parts[0].run_head_projection(row, want)?;
                if !want && suppress {
                    projected = None;
                }
                picks.push(Some(pick));
                match projected {
                    Some(row) => {
                        logits.push(Some(row));
                        hidden_rows.push(None);
                    }
                    None => {
                        logits.push(None);
                        hidden_rows.push(Some(row.to_vec()));
                    }
                }
            }
            for (index, part) in parts.iter_mut().enumerate() {
                #[cfg(all(feature = "native-cuda", target_os = "linux"))]
                part.commit_device_mamba();
                part.working = Some(next_states[index].clone());
                part.logits = logits[index].take();
                part.head_hidden = hidden_rows[index].take();
                part.next_id = picks[index];
            }
            Ok(())
        })();
        if outcome.is_err() {
            #[cfg(all(feature = "native-cuda", target_os = "linux"))]
            for part in parts.iter() {
                part.abort_device_mamba();
            }
            for entry in undo.into_iter().rev() {
                if let Some((keys, Some(values))) =
                    parts[entry.part].kv_state.visit_kv_mut(entry.visit)
                {
                    let end = entry.offset + entry.keys.len();
                    if end <= keys.len() && end <= values.len() {
                        keys[entry.offset..end].copy_from_slice(&entry.keys);
                        values[entry.offset..end].copy_from_slice(&entry.values);
                    }
                }
            }
        }
        outcome
    }

    /// Consume the previous prediction and return the new greedy prediction.
    /// Stop-token handling belongs to the caller; prefill or step must run first.
    pub fn next_token(&mut self) -> Result<u32, EngError> {
        let token = self
            .next_id
            .ok_or_else(|| invalid("no previous token prediction"))?;
        self.step(token)
    }

    /// Consume one input token and return the next prediction, breaking ties by lowest id.
    pub fn step(&mut self, token: u32) -> Result<u32, EngError> {
        self.step_for_decode(token, false)
    }

    /// True when this stack can score tokens on CUDA without transferring full logits rows.
    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    pub(crate) fn supports_compact_scoring(&self) -> bool {
        matches!(&*self.shared.projector.borrow(), StackProjector::Cuda(_))
    }

    /// Consume one token and score `selected` on CUDA without transferring full vocabulary logits.
    /// Returns `Ok(None)` without mutating state when compact CUDA scoring is unsupported.
    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    pub(crate) fn step_for_compact(
        &mut self,
        token: u32,
        selected: u32,
        sampler_vocab: usize,
    ) -> Result<Option<crate::family::scoring::CompactRow>, EngError> {
        if !self.supports_compact_scoring() {
            return Ok(None);
        }
        crate::family::scoring::check_compact_row_token(
            self.spec.geometry.vocab_size as usize,
            sampler_vocab,
            selected,
        )?;
        let _ = self.step_inner(
            token,
            HeadMode::Compact {
                selected,
                sampler_vocab,
            },
        )?;
        Ok(self.compact_row.take())
    }

    /// Consume one input token for serving decode, selecting device argmax (`need_logits = false`)
    /// or full host logits (`need_logits = true`) for the subsequent step.
    pub(crate) fn step_for_decode(
        &mut self,
        token: u32,
        need_logits: bool,
    ) -> Result<u32, EngError> {
        let mode = if need_logits {
            HeadMode::Logits
        } else {
            HeadMode::Greedy
        };
        self.step_inner(token, mode)?
            .ok_or_else(|| invalid("head was skipped for a decoding step"))
    }

    /// Consume one token and save post-`norm_f` `head_hidden` without running the LM head.
    pub(crate) fn step_for_decode_deferred(&mut self, token: u32) -> Result<(), EngError> {
        let _ = self.step_inner(token, HeadMode::Defer)?;
        Ok(())
    }

    fn step_inner(&mut self, token: u32, head_mode: HeadMode) -> Result<Option<u32>, EngError> {
        let io_before = tracing::enabled!(tracing::Level::TRACE)
            .then(crate::family::kv_disk::read_proc_self_io_bytes)
            .flatten()
            .map(|(read, _)| read);
        let mamba_before = if self.resident_guard_fired {
            0
        } else {
            self.device_mamba_count_raw()
        };
        if self.shared.hybrid.borrow().is_none() {
            let result = self.step_one(token, head_mode);
            self.resident_guard(mamba_before);
            self.report_io(io_before);
            return result;
        }
        let started = std::time::Instant::now();
        let device_before = self.shared.projector.borrow().device_snapshot();
        let result = self.step_one(token, head_mode);
        self.resident_guard(mamba_before);
        self.finish_token_split(started.elapsed(), device_before);
        self.report_io(io_before);
        result
    }

    fn device_mamba_count_raw(&self) -> u64 {
        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
        {
            match &*self.shared.projector.borrow() {
                StackProjector::Cuda(cuda) => cuda.device_mamba_count(),
                StackProjector::Host(_) => 0,
            }
        }
        #[cfg(not(all(feature = "native-cuda", target_os = "linux")))]
        {
            0
        }
    }

    /// Emits the per-token block read delta only when `FIFI_TRACE` enables `TRACE` level.
    fn report_io(&self, before: Option<u64>) {
        let Some(before) = before else {
            return;
        };
        if let Some((after, _)) = crate::family::kv_disk::read_proc_self_io_bytes() {
            tracing::trace!(
                operation = "nemotron35_io",
                bytes = after.saturating_sub(before),
                "nemotron35 step block I/O delta"
            );
        }
    }

    /// Startup guard: with NEM35_RESIDENT_DENSE=1,
    /// logs the resident dense count/bytes after the first forward and
    /// warns if any F32 dense cache remains (weights that failed to go
    /// resident and still upload as F32 every call).
    fn resident_guard(&mut self, mamba_before: u64) {
        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
        {
            if self.resident_guard_fired {
                return;
            }
            self.resident_guard_fired = true;
            if std::env::var_os("NEM35_RESIDENT_DENSE").is_some_and(|v| v == "1")
                && let StackProjector::Cuda(cuda) = &*self.shared.projector.borrow()
            {
                let f8_count = cuda.resident_f8_count();
                let f8_bytes = cuda.resident_f8_bytes();
                let shared_count = cuda.resident_shared_count();
                let cache_count = cuda.f32_cache_count();
                let cache_bytes = cuda.f32_cache_bytes();
                let grouped = cuda.grouped_launch_count();
                let mamba_steps = cuda.device_mamba_count();
                let mamba_delta = mamba_steps.saturating_sub(mamba_before);
                let mamba_expected = self
                    .spec
                    .block_order()
                    .iter()
                    .filter(|k| matches!(k, super::super::NemotronBlockKind::Mamba))
                    .count() as u64;
                eprintln!(
                    "resident guard: {f8_count} FP8 weights ({f8_bytes} bytes), \
                     {shared_count} shared experts, \
                     F32 cache: {cache_count} entries ({cache_bytes} bytes), \
                     grouped_launches: {grouped}, device_mamba_steps: {mamba_delta} \
                     (expected {mamba_expected}, cumulative {mamba_steps})",
                );
                if resident_guard_mamba_mismatch(
                    cuda.mamba_device_chain_enabled(),
                    mamba_delta,
                    mamba_expected,
                ) {
                    eprintln!(
                        "resident guard WARNING: device_mamba_steps {mamba_delta} \
                         != expected {mamba_expected} (cumulative {mamba_steps}; \
                         some mamba blocks on host path!)"
                    );
                }
                if f8_count == 0 {
                    eprintln!(
                        "resident guard WARNING: zero FP8 weights resident \
                         despite NEM35_RESIDENT_DENSE=1"
                    );
                }
                if cache_bytes > 1 << 30 {
                    eprintln!(
                        "resident guard WARNING: {cache_bytes} bytes still in the \
                         F32 dense cache; these weights upload every call"
                    );
                }
                // Host-heap breakdown.
                if let Ok(rollup) = std::fs::read_to_string("/proc/self/smaps_rollup") {
                    let mut anon = 0u64;
                    let mut file = 0u64;
                    let mut shmem = 0u64;
                    let mut rss = 0u64;
                    for line in rollup.lines() {
                        let parts: Vec<&str> = line.split_whitespace().collect();
                        if parts.len() == 3 && parts[2] == "kB" {
                            let val = parts[1].parse::<u64>().unwrap_or(0);
                            match parts[0] {
                                "Rss:" => rss = val,
                                "Anonymous:" => anon = val,
                                "Private_File:" | "Shared_File:" => file += val,
                                "Private_Shmem:" | "Shared_Shmem:" => shmem += val,
                                _ => {}
                            }
                        }
                    }
                    eprintln!(
                        "heap_breakdown: rss={rss}kB anon={anon}kB file={file}kB shmem={shmem}kB \
                         (anon={:.1}GiB file={:.1}GiB shmem={:.1}GiB)",
                        anon as f64 / 1048576.0,
                        file as f64 / 1048576.0,
                        shmem as f64 / 1048576.0,
                    );
                }
            }
        }
        #[cfg(not(all(feature = "native-cuda", target_os = "linux")))]
        let _ = (&mut self.resident_guard_fired, mamba_before);
    }

    fn step_one(&mut self, token: u32, head_mode: HeadMode) -> Result<Option<u32>, EngError> {
        let g = self.spec.geometry;
        if self.state().position >= self.state().capacity {
            return Err(invalid("context capacity exceeded"));
        }
        if token >= g.vocab_size {
            return Err(invalid("token exceeds vocabulary"));
        }
        let embedding = self.dense_weight(
            &format!("{ROOT}embeddings.weight"),
            &[g.vocab_size, g.hidden_size],
        )?;
        let width = g.hidden_size as usize;
        let start = (token as usize)
            .checked_mul(width)
            .ok_or_else(|| invalid("embedding offset overflow"))?;
        // Extract only the needed row from the embedding: the full read()
        // converted the entire [131072, 4096] tensor (~2 GiB) + finiteness
        // scan on EVERY token, just to use 4096 values (16 KB).
        let embedding_row: Vec<f32> = {
            let _host_span = HostSpan::new("embedding_read");
            embedding
                .host_bytes()
                .ok_or_else(|| invalid("embedding not host-backed"))?
                [start * 4..(start + width) * 4]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect()
        };
        let hidden = tensor(&[1, g.hidden_size], &embedding_row)?;
        self.prepare_or_flush_device_mamba()?;
        // Tensor clones share immutable storage; replacement publishes only after the whole step succeeds.
        let mut next_state = self.state().clone();
        let outcome = (|| -> Result<Option<u32>, EngError> {
            let hidden = self.run_blocks(hidden, &mut next_state)?;
            self.publish_last_row(hidden, next_state, 1, head_mode)
        })();
        self.finish_device_mamba(outcome.is_ok());
        outcome
    }

    fn run_blocks(
        &mut self,
        mut hidden: Tensor,
        next_state: &mut NemotronState,
    ) -> Result<Tensor, EngError> {
        let g = self.spec.geometry;
        let rows = hidden.shape()[0];
        for block in 0..self.spec.blocks.len() {
            let layer_started = HostSpan::begin_layer(block, rows);
            // The existing Mamba primitive is one-token only. Keep its recurrence
            // in token order while the surrounding traversal stays layer-major.
            if rows > 1 && matches!(next_state.blocks[block], BlockState::Mamba { .. }) {
                let values = read(&hidden, &[rows, g.hidden_size])?;
                let mut output = Vec::with_capacity(values.len());
                for row in values.chunks_exact(g.hidden_size as usize) {
                    let input = tensor(&[1, g.hidden_size], row)?;
                    let result = self.run_block(
                        block,
                        &mut next_state.blocks[block],
                        &input,
                        next_state.position,
                    )?;
                    output.extend(read(&result, &[1, g.hidden_size])?);
                }
                hidden = tensor(&[rows, g.hidden_size], &output)?;
            } else {
                hidden = self.run_block(
                    block,
                    &mut next_state.blocks[block],
                    &hidden,
                    next_state.position,
                )?;
            }
            HostSpan::end_layer(block, rows, layer_started);
        }
        Ok(hidden)
    }

    fn run_block(
        &mut self,
        block: usize,
        state: &mut BlockState,
        hidden: &Tensor,
        position: u32,
    ) -> Result<Tensor, EngError> {
        let g = self.spec.geometry;
        let rows = hidden.shape()[0];
        let prefix = format!("{ROOT}layers.{block}.");
        let norm = self.dense_weight(&format!("{prefix}norm.weight"), &[g.hidden_size])?;
        let phase_start = std::time::Instant::now();
        let phase = match state {
            BlockState::Mamba { .. } => 0usize,
            BlockState::Attention => 1,
            BlockState::Moe => 2,
        };
        let output = match state {
            BlockState::Mamba { conv, ssm } => {
                let weights = self.load_mamba_weights(&prefix)?;
                run_mamba_row(
                    &mut self.shared.projector.borrow_mut(),
                    &prefix,
                    &norm,
                    hidden,
                    &weights,
                    conv,
                    ssm,
                    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
                    Some(&self.device_mamba),
                    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
                    self.mamba_visit_of_block[block],
                )?
            }
            BlockState::Attention => {
                let kv_width = product(g.num_key_value_heads, g.head_dim)?;
                let q =
                    self.mixer_weight(&prefix, "q_proj.weight", &[g.hidden_size, g.hidden_size])?;
                let k = self.mixer_weight(&prefix, "k_proj.weight", &[kv_width, g.hidden_size])?;
                let v = self.mixer_weight(&prefix, "v_proj.weight", &[kv_width, g.hidden_size])?;
                let o =
                    self.mixer_weight(&prefix, "o_proj.weight", &[g.hidden_size, g.hidden_size])?;
                // Incremental K/V, one query row at a time: each row projects
                // through the same per-row linear calls the sequential path
                // uses, appends its key/value pair, and attends over the
                // cached prefix — bit-identical to the per-token path.
                let values = read(hidden, &[rows, g.hidden_size])?;
                let mut outputs = Vec::with_capacity(values.len());
                let visit = self
                    .attn_visit_of_block
                    .get(block)
                    .copied()
                    .flatten()
                    .ok_or_else(|| invalid("missing attention visit slot"))?;
                for (row_offset, row) in values.chunks_exact(g.hidden_size as usize).enumerate() {
                    let (cache_keys, Some(cache_values)) = self
                        .kv_state
                        .visit_kv_mut(visit)
                        .ok_or_else(|| invalid("missing attention KV planes"))?
                    else {
                        return Err(invalid("Nemotron attention visit lacks value plane"));
                    };
                    let output = attention_block_step_with_projector(
                        &norm,
                        row,
                        &q,
                        &k,
                        &v,
                        &o,
                        cache_keys,
                        cache_values,
                        position as usize + row_offset,
                        g.num_attention_heads,
                        g.num_key_value_heads,
                        g.head_dim,
                        g.layer_norm_epsilon as f32,
                        &mut *self.shared.projector.borrow_mut(),
                        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
                        Some(&format!("{prefix}mixer.q_proj.weight")),
                        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
                        Some(&format!("{prefix}mixer.k_proj.weight")),
                        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
                        Some(&format!("{prefix}mixer.v_proj.weight")),
                        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
                        Some(&format!("{prefix}mixer.o_proj.weight")),
                        #[cfg(not(all(feature = "native-cuda", target_os = "linux")))]
                        None,
                        #[cfg(not(all(feature = "native-cuda", target_os = "linux")))]
                        None,
                        #[cfg(not(all(feature = "native-cuda", target_os = "linux")))]
                        None,
                        #[cfg(not(all(feature = "native-cuda", target_os = "linux")))]
                        None,
                    )
                    .map_err(block_error)?;
                    outputs.extend_from_slice(&output);
                }
                tensor(&[rows, g.hidden_size], &outputs)?
            }
            BlockState::Moe => self.moe(block as u32, &prefix, &norm, hidden)?,
        };
        phase_record(phase, phase_start.elapsed());
        Ok(output)
    }

    fn publish_last_row(
        &mut self,
        hidden: Tensor,
        mut next_state: NemotronState,
        consumed: u32,
        head_mode: HeadMode,
    ) -> Result<Option<u32>, EngError> {
        let g = self.spec.geometry;
        let (mut best, mut logits, mut head_hidden) = (None, None, None);
        self.compact_row = None;
        let compact = if !matches!(head_mode, HeadMode::Skip) {
            let final_norm =
                self.dense_weight(&format!("{ROOT}norm_f.weight"), &[g.hidden_size])?;
            let hidden =
                rms_norm(&hidden, &final_norm, g.layer_norm_epsilon as f32).map_err(block_error)?;
            // shortcut: dequantized F32 lm_head without e4m3 activation quantization; upgrade when backend quantized projection parity is available.
            let hidden_row = read(&hidden, &[1, g.hidden_size])?;
            match head_mode {
                HeadMode::Skip => unreachable!(),
                HeadMode::Defer => {
                    head_hidden = Some(hidden_row);
                    None
                }
                HeadMode::Greedy | HeadMode::Logits => {
                    let want_logits = matches!(head_mode, HeadMode::Logits);
                    let (pick, mut row) = self.run_head_projection(&hidden_row, want_logits)?;
                    if !want_logits && self.greedy_head_control.suppresses() {
                        row = None;
                    }
                    best = Some(pick);
                    if row.is_none() {
                        head_hidden = Some(hidden_row);
                    }
                    logits = row;
                    None
                }
                #[cfg(all(feature = "native-cuda", target_os = "linux"))]
                HeadMode::Compact {
                    selected,
                    sampler_vocab,
                } => {
                    let score = self.with_lm_head(|projector, head, _, _| match projector {
                        StackProjector::Cuda(cuda) => {
                            cuda.head_row_score(head, &hidden_row, selected, sampler_vocab)
                        }
                        StackProjector::Host(_) => unreachable!("checked before HeadMode::Compact"),
                    })?;
                    best = Some(score.argmax);
                    head_hidden = Some(hidden_row);
                    Some(crate::family::step::stepper::compact_row_from_score(score))
                }
            }
        } else {
            None
        };
        next_state.position = next_state
            .position
            .checked_add(consumed)
            .ok_or_else(|| invalid("position overflow"))?;
        self.working = Some(next_state);
        self.logits = logits;
        self.compact_row = compact;
        self.head_hidden = head_hidden;
        self.next_id = best;
        Ok(best)
    }

    /// Diagnostics view of one attention block's key cache (row p holds
    /// the projection written when position p was consumed). Returns None
    /// for non-attention blocks (their cache is empty by construction).
    #[doc(hidden)]
    pub fn attention_keys(&self, block: usize) -> Option<&[f32]> {
        let visit = (*self.attn_visit_of_block.get(block)?)?;
        self.kv_state.visit_keys(visit)
    }

    /// Returns the canonical [`StepStateLayout`] backing this stack's host state.
    pub(crate) fn state_layout(&self) -> &crate::family::step::layout::StepStateLayout {
        self.kv_state.layout()
    }

    /// Returns the numerical execution identity bound to saved prefix entries for this stack.
    pub(crate) fn numeric_path(&self) -> String {
        match &*self.shared.projector.borrow() {
            StackProjector::Host(_) => "nemotron35-host-f32".into(),
            #[cfg(all(feature = "native-cuda", target_os = "linux"))]
            StackProjector::Cuda(_) => format!(
                "nemotron35-cuda-f32; {}",
                crate::kernels::cuda::numeric_switches()
            ),
        }
    }

    /// Exports the live Mamba recurrent tensors and attention K/V planes as a canonical
    /// `step-state-v2` [`crate::family::step::snapshot::StateSnapshot`].
    pub(crate) fn export_state_snapshot(
        &self,
    ) -> Result<crate::family::step::snapshot::StateSnapshot, EngError> {
        let active = self.working.as_ref().unwrap_or(&self.pristine);
        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
        if let Some((rings_owned, records_owned)) = self.download_dirty_mamba()? {
            let rings: Vec<&[u8]> = rings_owned.iter().map(Vec::as_slice).collect();
            let records: Vec<&[u8]> = records_owned.iter().map(Vec::as_slice).collect();
            return self.kv_state.export_snapshot_at(
                active.position as usize,
                Some(&rings),
                Some(&records),
            );
        }
        let (rings, records) = active.mamba_byte_slices()?;
        self.kv_state
            .export_snapshot_at(active.position as usize, Some(&rings), Some(&records))
    }

    /// Imports a canonical `step-state-v2` [`crate::family::step::snapshot::StateSnapshot`] into
    /// both the stack's attention K/V planes and its live [`NemotronState`].
    pub(crate) fn import_state_snapshot(
        &mut self,
        snap: &crate::family::step::snapshot::StateSnapshot,
    ) -> Result<(), EngError> {
        self.kv_state.import_snapshot(snap)?;
        let mut restored = self.pristine.clone();
        restored.load_mamba_from(&self.kv_state)?;
        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
        if let Some(m) = self.device_mamba.borrow_mut().as_mut() {
            m.invalidate();
        }
        self.working = (restored.position > 0).then_some(restored);
        self.logits = None;
        self.head_hidden = None;
        self.compact_row = None;
        self.next_id = None;
        Ok(())
    }

    fn dense_weight(&mut self, name: &str, shape: &[u32]) -> Result<Tensor, EngError> {
        if let Some(weight) = self.shared.dense.borrow().get(name).cloned() {
            return Ok(weight);
        }
        let weight = {
            let _host_span = HostSpan::new("dense_acquire");
            self.shared.source.borrow_mut().dense(name)?
        };
        {
            let _host_span = HostSpan::new("dense_validation");
            validate(&weight, shape)?;
        }
        // NEM35_RESIDENT_DENSE=1: upload FP8 codes once so `linear` can
        // route to `f8_matvec` instead of re-uploading F32 every call.
        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
        if std::env::var_os("NEM35_RESIDENT_DENSE").is_some_and(|v| v == "1") {
            let stored = self.shared.source.borrow_mut().dense_stored(name);
            let ptr = weight.host_bytes().map(|b| b.as_ptr() as usize);
            if let (StackProjector::Cuda(cuda), Some(ptr)) =
                (&mut *self.shared.projector.borrow_mut(), ptr)
            {
                match stored {
                    Ok(StoredWeight::F8 {
                        codes,
                        weight_scale,
                        shape: stored_shape,
                    }) => {
                        let rows = usize::try_from(stored_shape[0]).unwrap_or(0);
                        let cols = usize::try_from(stored_shape[1]).unwrap_or(0);
                        if rows > 0
                            && cols > 0
                            && cuda
                                .ensure_f8_resident(name, &codes, weight_scale, [rows, cols], false)
                                .is_ok()
                        {
                            cuda.link_f8_pointer(ptr, name);
                            self.shared
                                .resident_loaded
                                .borrow_mut()
                                .insert(name.to_owned());
                        }
                    }
                    Ok(StoredWeight::Bf16 {
                        codes,
                        shape: stored_shape,
                    }) if stored_shape.len() >= 2 => {
                        let rows = usize::try_from(stored_shape[0]).unwrap_or(0);
                        let cols = usize::try_from(stored_shape[1]).unwrap_or(0);
                        if rows > 0
                            && cols > 0
                            && cuda
                                .ensure_f8_resident(name, &codes, 1.0, [rows, cols], true)
                                .is_ok()
                        {
                            cuda.link_f8_pointer(ptr, name);
                        }
                    }
                    _ => {}
                }
            }
        }
        // Host-heap fix (stage c): mamba and attention weights that went
        // FP8/BF16 resident cache a 4-byte dummy (linear_by_name handles
        // compute). Latent/shared keep the real cache (their shapes are
        // needed for intermediate tensors in the moe forward).
        let dummy_ok = self.shared.resident_loaded.borrow().contains(name)
            && (name.contains("mixer.in_proj")
                || name.contains("mixer.out_proj")
                || name.contains("mixer.q_proj")
                || name.contains("mixer.k_proj")
                || name.contains("mixer.v_proj")
                || name.contains("mixer.o_proj")
                || name.contains("fc1_latent_proj")
                || name.contains("fc2_latent_proj")
                || name.contains("gate.weight"));
        if dummy_ok {
            let dummy = tensor(&[1], &[0.0])?;
            // Link the dummy's pointer so the pointer-based fallback in
            // linear() routes to f8_linear even if linear_by_name misses.
            #[cfg(all(feature = "native-cuda", target_os = "linux"))]
            if let (StackProjector::Cuda(cuda), Some(ptr)) = (
                &mut *self.shared.projector.borrow_mut(),
                dummy.host_bytes().map(|b| b.as_ptr() as usize),
            ) {
                cuda.link_f8_pointer(ptr, name);
            }
            self.shared.dense.borrow_mut().insert(name.into(), dummy);
        } else {
            self.shared
                .dense
                .borrow_mut()
                .insert(name.into(), weight.clone());
        }
        Ok(weight)
    }

    fn mixer_weight(
        &mut self,
        prefix: &str,
        name: &str,
        shape: &[u32],
    ) -> Result<Tensor, EngError> {
        self.dense_weight(&format!("{prefix}mixer.{name}"), shape)
    }

    fn load_mamba_weights(&mut self, prefix: &str) -> Result<MambaLayerWeights, EngError> {
        let g = self.spec.geometry;
        let m = self.spec.mamba;
        let conv_dim = self.spec.conv_dim()?;
        let projected = sum(sum(m.inner_size, conv_dim)?, m.heads)?;
        Ok(MambaLayerWeights {
            mixer_norm: self.mixer_weight(prefix, "norm.weight", &[m.inner_size])?,
            input: self.mixer_weight(prefix, "in_proj.weight", &[projected, g.hidden_size])?,
            output: self.mixer_weight(prefix, "out_proj.weight", &[g.hidden_size, m.inner_size])?,
            conv_weight: self.mixer_weight(
                prefix,
                "conv1d.weight",
                &[conv_dim, 1, m.conv_kernel],
            )?,
            conv_bias: self.mixer_weight(prefix, "conv1d.bias", &[conv_dim])?,
            dt_bias: self.mixer_weight(prefix, "dt_bias", &[m.heads])?,
            a_log: self.mixer_weight(prefix, "A_log", &[m.heads])?,
            d: self.mixer_weight(prefix, "D", &[m.heads])?,
            config: MambaConfig {
                num_heads: m.heads,
                head_dim: m.head_dim,
                state_size: m.state_size,
                n_groups: m.groups,
                conv_kernel: m.conv_kernel,
                eps: g.layer_norm_epsilon as f32,
                time_step_min: 0.001,
            },
        })
    }

    fn prepare_or_flush_device_mamba(&mut self) -> Result<(), EngError> {
        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
        {
            let use_cuda_mamba = matches!(
                &*self.shared.projector.borrow(),
                StackProjector::Cuda(c) if c.mamba_device_chain_enabled()
            );
            if use_cuda_mamba {
                self.prepare_device_mamba()?;
            } else {
                self.flush_device_mamba()?;
            }
        }
        Ok(())
    }

    fn finish_device_mamba(&self, ok: bool) {
        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
        if ok {
            self.commit_device_mamba();
        } else {
            self.abort_device_mamba();
        }
        #[cfg(not(all(feature = "native-cuda", target_os = "linux")))]
        let _ = ok;
    }

    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    fn prepare_device_mamba(&self) -> Result<(), EngError> {
        let count = self.mamba_visit_of_block.iter().flatten().count();
        if count == 0 {
            return Ok(());
        }
        let dims = vec![mamba_dims_for(&self.spec); count];
        if self
            .device_mamba
            .borrow()
            .as_ref()
            .is_some_and(|m| m.is_valid() && m.matches_dims(&dims))
        {
            return Ok(());
        }
        let active = self.working.as_ref().unwrap_or(&self.pristine);
        let (rings, records) = active.mamba_byte_slices()?;
        let ledger = self.shared.ledger.borrow();
        if let StackProjector::Cuda(cuda) = &mut *self.shared.projector.borrow_mut() {
            cuda.ensure_mamba_mirror(
                &mut self.device_mamba.borrow_mut(),
                &dims,
                &rings,
                &records,
                ledger.as_ref().map(|(l, o)| (l, *o)),
            )?;
        }
        Ok(())
    }

    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    fn download_dirty_mamba(
        &self,
    ) -> Result<Option<crate::family::step::mamba::F32MambaHostPair>, EngError> {
        let guard = self.device_mamba.borrow();
        let Some(m) = guard.as_ref().filter(|m| m.is_dirty()) else {
            return Ok(None);
        };
        let StackProjector::Cuda(cuda) = &*self.shared.projector.borrow() else {
            return Err(invalid("dirty mamba device mirror without CUDA projector"));
        };
        cuda.download_mamba_mirror(m).map(Some)
    }

    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    fn flush_device_mamba(&mut self) -> Result<(), EngError> {
        let Some((rings, records)) = self.download_dirty_mamba()? else {
            return Ok(());
        };
        let state = self
            .working
            .as_mut()
            .ok_or_else(|| invalid("dirty mamba device mirror without working state"))?;
        let m = self.spec.mamba;
        let conv_dim = self.spec.conv_dim()?;
        let mut slot = 0usize;
        for block in &mut state.blocks {
            if let BlockState::Mamba { conv, ssm } = block {
                *conv = tensor(&[conv_dim, m.conv_kernel], &f32_from_le(&rings[slot]))?;
                *ssm = tensor(
                    &[m.heads, m.head_dim, m.state_size],
                    &f32_from_le(&records[slot]),
                )?;
                slot += 1;
            }
        }
        // Invalidate because a subsequent CPU step can advance host state before GPU re-enables.
        if let Some(mirror) = self.device_mamba.borrow_mut().as_mut() {
            mirror.invalidate();
        }
        Ok(())
    }

    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    fn commit_device_mamba(&self) {
        if let Some(m) = self.device_mamba.borrow_mut().as_mut() {
            m.commit();
        }
    }

    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    fn abort_device_mamba(&self) {
        if let Some(m) = self.device_mamba.borrow_mut().as_mut() {
            m.abort();
        }
    }

    #[cfg(test)]
    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    pub(super) fn flush_mamba_for_test(&mut self) -> Result<(), EngError> {
        self.flush_device_mamba()
    }

    #[cfg(test)]
    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    pub(super) fn set_mamba_device_chain(&mut self, on: bool) {
        if let StackProjector::Cuda(cuda) = &mut *self.shared.projector.borrow_mut() {
            cuda.set_mamba_device_chain_enabled(on);
        }
    }

    #[cfg(test)]
    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    pub(super) fn device_mamba_count(&self) -> u64 {
        self.device_mamba_count_raw()
    }

    fn expert_weight(
        &mut self,
        layer: u32,
        index: ExpertIndex,
        projection: ExpertProjection,
    ) -> Result<Tensor, EngError> {
        let key = (layer, index, projection);
        // Only the bounded shared pair is stack-cached (layers x two
        // projections — the original 242.5ms/layer weight_load was shared
        // re-reads). Routed experts stream from the source every step: the
        // source owns their residency (mmap tiers / borrowed views), and a
        // host-side routed cache would grow without bound and fight the
        // streaming tier.
        if matches!(index, ExpertIndex::Shared)
            && let Some(cached) = self.shared.expert_cache.borrow().get(&key).cloned()
        {
            return Ok(cached);
        }
        let e = self.spec.moe;
        let (intermediate, width, acquire_region) = match index {
            ExpertIndex::Routed(id) if id < e.routed_experts => (
                e.moe_intermediate_size,
                e.latent_size,
                "routed_expert_acquire",
            ),
            ExpertIndex::Shared => (
                product(e.shared_experts, e.shared_expert_intermediate_size)?,
                self.spec.geometry.hidden_size,
                "shared_expert_acquire",
            ),
            _ => return Err(invalid("expert index exceeds routing geometry")),
        };
        let shape = match projection {
            ExpertProjection::Up => [intermediate, width],
            ExpertProjection::Down => [width, intermediate],
        };
        let weight = {
            let _host_span = HostSpan::new(acquire_region);
            self.shared
                .source
                .borrow_mut()
                .expert(layer, index, projection)?
        };
        let key = (layer, index, projection);
        if !self.shared.trusted_experts.borrow().contains(&key) {
            let _host_span = HostSpan::new("expert_validation");
            validate(&weight, &shape)?;
            self.shared.trusted_experts.borrow_mut().insert(key);
        }
        if matches!(index, ExpertIndex::Shared) {
            self.shared
                .expert_cache
                .borrow_mut()
                .insert(key, weight.clone());
        }
        Ok(weight)
    }

    fn moe(
        &mut self,
        layer: u32,
        prefix: &str,
        norm: &Tensor,
        hidden: &Tensor,
    ) -> Result<Tensor, EngError> {
        let subop = std::env::var_os("NEM35_SUBOP_TIMING").is_some_and(|v| v == "1");
        let mut t = std::time::Instant::now();
        let g = self.spec.geometry;
        let e = self.spec.moe;
        let config = MoeConfig {
            n_group: e.n_group,
            topk_group: e.topk_group,
            experts_per_token: e.experts_per_token,
            norm_topk_prob: e.norm_topk_prob,
            routed_scaling_factor: e.routed_scaling_factor as f32,
            eps: g.layer_norm_epsilon as f32,
        };
        let router =
            self.mixer_weight(prefix, "gate.weight", &[e.routed_experts, g.hidden_size])?;
        let correction =
            self.mixer_weight(prefix, "gate.e_score_correction_bias", &[e.routed_experts])?;
        let normalized = rms_norm(hidden, norm, config.eps).map_err(block_error)?;
        if subop {
            eprintln!("moe_subop norm {:?}", t.elapsed());
            t = std::time::Instant::now();
        }
        let selected = route_with_projector(
            &normalized,
            &router,
            &correction,
            config,
            &mut *self.shared.projector.borrow_mut(),
        )
        .map_err(block_error)?;
        if subop {
            eprintln!("moe_subop router {:?}", t.elapsed());
            t = std::time::Instant::now();
        }
        let picked: Vec<u32> = selected[0].iter().map(|pick| pick.index).collect();
        let coverage = self
            .shared
            .hybrid
            .borrow()
            .as_ref()
            .map(|hybrid| hybrid.residency.coverage(layer, &picked));
        match coverage {
            Some(Coverage::Host) => {
                if subop {
                    eprintln!("moe_subop coverage {:?}", t.elapsed());
                    t = std::time::Instant::now();
                }
                let result = self.moe_cpu_routed(layer, prefix, &normalized, hidden, &selected);
                if subop {
                    eprintln!("moe_subop cpu_routed {:?}", t.elapsed());
                }
                return result;
            }
            Some(Coverage::Mixed) => {
                return Err(invalid(
                    "a layer with both device-resident and cold picks needs the split path, \
                     which only a per-expert hot set can ask for",
                ));
            }
            Some(Coverage::Device) | None => {}
        }
        if subop {
            eprintln!("moe_subop coverage {:?}", t.elapsed());
            t = std::time::Instant::now();
        }
        if self.shared.source.borrow().has_packed_experts()
            && self.shared.projector.borrow().supports_packed()
        {
            // Packed experts skip the host expansion; the shared expert stays decoded.
            let shared_up = self.expert_weight(layer, ExpertIndex::Shared, ExpertProjection::Up)?;
            let shared_down =
                self.expert_weight(layer, ExpertIndex::Shared, ExpertProjection::Down)?;
            let latent_up = self.mixer_weight(
                prefix,
                "fc1_latent_proj.weight",
                &[e.latent_size, g.hidden_size],
            )?;
            let latent_down = self.mixer_weight(
                prefix,
                "fc2_latent_proj.weight",
                &[g.hidden_size, e.latent_size],
            )?;
            let shared = MlpWeights {
                up: &shared_up,
                down: &shared_down,
            };
            // Both packed closures may read experts; only one runs per call,
            // so a shared RefCell gives each unique access when it executes.
            let source = Rc::clone(&self.shared);
            let gpu_routed = std::cell::Cell::new(std::time::Duration::ZERO);
            let mut project = |projector: &mut StackProjector,
                               index: ExpertIndex,
                               which: ExpertProjection,
                               x: &[f32],
                               y: &mut [f32]| {
                let pair_started = std::time::Instant::now();
                // A device-resident expert needs no host bytes: skip the read of its packed
                // payload from the checkpoint.
                let key = packed_cache_key(layer, index, which);
                let shape = match which {
                    ExpertProjection::Up => [e.moe_intermediate_size, e.latent_size],
                    ExpertProjection::Down => [e.latent_size, e.moe_intermediate_size],
                };
                if let Some(values) = projector.resident_matvec(key, shape, x) {
                    let values = values?;
                    if values.len() != y.len() {
                        return Err(invalid("packed projection length mismatch"));
                    }
                    y.copy_from_slice(&values);
                    gpu_routed.set(gpu_routed.get() + pair_started.elapsed());
                    return Ok(());
                }
                let packed = {
                    let _host_span = HostSpan::new("expert_packed_acquire");
                    source
                        .source
                        .borrow_mut()
                        .expert_packed(layer, index, which)?
                };
                let values = projector.nvfp4_matvec_keyed(
                    key,
                    &packed.packed,
                    &packed.scale,
                    packed.weight_scale_2,
                    packed.shape,
                    x,
                )?;
                if values.len() != y.len() {
                    return Err(invalid("packed projection length mismatch"));
                }
                y.copy_from_slice(&values);
                gpu_routed.set(gpu_routed.get() + pair_started.elapsed());
                Ok(())
            };
            // Phase-batched: two device batches (all ups, all downs) replace
            // the per-pair synchronous loop; identical pair order keeps the
            // result bit for bit the sequential path. Reuses the `source`
            // binding above so both closures share one mutable borrow.
            let layer_for_batch = layer;
            let mut project_batch = |projector: &mut StackProjector,
                                     requests: &[(ExpertIndex, ExpertProjection)],
                                     inputs: &[f32],
                                     outputs: &mut [f32]|
             -> Result<(), EngError> {
                let up_shape = [e.moe_intermediate_size, e.latent_size];
                let shape = match requests.first().map(|&(_, which)| which) {
                    Some(ExpertProjection::Up) => up_shape,
                    _ => [up_shape[1], up_shape[0]],
                };
                match projector {
                    StackProjector::Host(host) => {
                        let rows = shape[0] as usize;
                        let columns = shape[1] as usize;
                        for (pair, &(index, which)) in requests.iter().enumerate() {
                            let packed = {
                                let _host_span = HostSpan::new("expert_packed_acquire");
                                source.source.borrow_mut().expert_packed(
                                    layer_for_batch,
                                    index,
                                    which,
                                )?
                            };
                            let x = &inputs[pair * columns..(pair + 1) * columns];
                            let y = &mut outputs[pair * rows..(pair + 1) * rows];
                            let values = host.nvfp4_matvec(
                                &packed.packed,
                                &packed.scale,
                                packed.weight_scale_2,
                                packed.shape,
                                x,
                            )?;
                            y.copy_from_slice(&values);
                        }
                        Ok(())
                    }
                    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
                    StackProjector::Cuda(cuda) => {
                        let batch_started = std::time::Instant::now();
                        let mut seen: Vec<(ExpertIndex, ExpertProjection)> = Vec::new();
                        for request in requests {
                            if !seen.contains(request) {
                                seen.push(*request);
                            }
                        }
                        for &(index, which) in &seen {
                            if cuda.is_resident(packed_cache_key(layer_for_batch, index, which)) {
                                continue;
                            }
                            let packed = {
                                let _host_span = HostSpan::new("expert_packed_acquire");
                                source.source.borrow_mut().expert_packed(
                                    layer_for_batch,
                                    index,
                                    which,
                                )?
                            };
                            cuda.ensure_packed_resident(
                                packed_cache_key(layer_for_batch, index, which),
                                &packed.packed,
                                &packed.scale,
                                packed.weight_scale_2,
                                packed.shape,
                            )?;
                        }
                        let keys: Vec<u64> = requests
                            .iter()
                            .map(|&(index, which)| packed_cache_key(layer_for_batch, index, which))
                            .collect();
                        let values = if std::env::var_os("NEM35_CUDA_GROUPED_EXPERTS")
                            .is_some_and(|v| v == "1")
                        {
                            let weights = streaming::resident_ranges(cuda, &keys, shape)?;
                            let stream = cuda.context().stream()?;
                            streaming::project_grouped(cuda, &stream, &weights, inputs)?
                        } else {
                            cuda.nvfp4_matvec_batch_keyed(&keys, shape, inputs)?
                        };
                        outputs.copy_from_slice(&values);
                        gpu_routed.set(gpu_routed.get() + batch_started.elapsed());
                        Ok(())
                    }
                }
            };
            // The debug kill switch wins; grouped opt-in must bypass only the hybrid's
            // restriction on the legacy batch kernel, or its grouped closure is unreachable.
            let per_pair = routed_per_pair(
                std::env::var_os("NEM35_NO_BATCH").is_some_and(|v| v == "1"),
                self.shared
                    .hybrid
                    .borrow()
                    .as_ref()
                    .map(|hybrid| hybrid.gpu_batch),
                std::env::var_os("NEM35_CUDA_GROUPED_EXPERTS").is_some_and(|v| v == "1"),
            );
            if per_pair {
                let output = moe_apply_selected_packed(
                    hidden,
                    &normalized,
                    &selected,
                    &latent_up,
                    &latent_down,
                    shared,
                    e.moe_intermediate_size as usize,
                    &mut *self.shared.projector.borrow_mut(),
                    &mut project,
                    None,
                    None,
                    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
                    Some(&format!("{prefix}mixer.fc1_latent_proj.weight")),
                    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
                    Some(&format!("{prefix}mixer.fc2_latent_proj.weight")),
                    #[cfg(not(all(feature = "native-cuda", target_os = "linux")))]
                    None,
                    #[cfg(not(all(feature = "native-cuda", target_os = "linux")))]
                    None,
                    None,
                    None,
                )
                .map_err(block_error);
                if let Some(hybrid) = self.shared.hybrid.borrow_mut().as_mut() {
                    hybrid.current.gpu_routed += gpu_routed.get();
                }
                return output;
            }
            let output = moe_apply_selected_packed(
                hidden,
                &normalized,
                &selected,
                &latent_up,
                &latent_down,
                shared,
                e.moe_intermediate_size as usize,
                &mut *self.shared.projector.borrow_mut(),
                &mut project,
                Some(&mut project_batch),
                None,
                #[cfg(all(feature = "native-cuda", target_os = "linux"))]
                Some(&format!("{prefix}mixer.fc1_latent_proj.weight")),
                #[cfg(all(feature = "native-cuda", target_os = "linux"))]
                Some(&format!("{prefix}mixer.fc2_latent_proj.weight")),
                #[cfg(not(all(feature = "native-cuda", target_os = "linux")))]
                None,
                #[cfg(not(all(feature = "native-cuda", target_os = "linux")))]
                None,
                None,
                None,
            )
            .map_err(block_error);
            if let Some(hybrid) = self.shared.hybrid.borrow_mut().as_mut() {
                hybrid.current.gpu_routed += gpu_routed.get();
            }
            if subop {
                eprintln!("moe_subop packed_total {:?}", t.elapsed());
            }
            return output;
        }

        let mut loaded = Vec::new();
        let mut indices: Vec<_> = selected
            .iter()
            .flatten()
            .map(|expert| expert.index)
            .collect();
        if selected.len() > 1 {
            indices.sort_unstable();
            indices.dedup();
        }
        for index in indices {
            loaded.push((
                index,
                self.expert_weight(layer, ExpertIndex::Routed(index), ExpertProjection::Up)?,
                self.expert_weight(layer, ExpertIndex::Routed(index), ExpertProjection::Down)?,
            ));
        }
        let experts: Vec<_> = loaded
            .iter()
            .map(|(index, up, down)| ExpertWeights {
                index: *index,
                weights: MlpWeights { up, down },
            })
            .collect();
        let shared_up = self.expert_weight(layer, ExpertIndex::Shared, ExpertProjection::Up)?;
        let shared_down = self.expert_weight(layer, ExpertIndex::Shared, ExpertProjection::Down)?;
        let latent_up = self.mixer_weight(
            prefix,
            "fc1_latent_proj.weight",
            &[e.latent_size, g.hidden_size],
        )?;
        let latent_down = self.mixer_weight(
            prefix,
            "fc2_latent_proj.weight",
            &[g.hidden_size, e.latent_size],
        )?;
        let shared = MlpWeights {
            up: &shared_up,
            down: &shared_down,
        };
        // Keep the host wrapper exercised; CUDA must reuse the stack's selected context.
        let mut projector = self.shared.projector.borrow_mut();
        match &mut *projector {
            StackProjector::Host(_) => moe_apply_selected(
                hidden,
                &normalized,
                &selected,
                &latent_up,
                &latent_down,
                &experts,
                shared,
            ),
            #[cfg(all(feature = "native-cuda", target_os = "linux"))]
            StackProjector::Cuda(projector) => moe_apply_selected_with_projector(
                hidden,
                &normalized,
                &selected,
                &latent_up,
                &latent_down,
                &experts,
                shared,
                projector,
            ),
        }
        .map_err(block_error)
    }
}

fn routed_per_pair(no_batch: bool, hybrid_batch: Option<bool>, grouped: bool) -> bool {
    no_batch || (hybrid_batch == Some(false) && !grouped)
}

/// Stable identity of one packed expert projection in an immutable checkpoint.
/// Layer and routed ids stay far below their field widths, so the packing is
/// injective; the bit layout is private to this module.
fn packed_cache_key(layer: u32, index: ExpertIndex, which: ExpertProjection) -> u64 {
    let expert = match index {
        ExpertIndex::Routed(id) => 1u64 << 32 | u64::from(id),
        ExpertIndex::Shared => 0,
    };
    (u64::from(layer) << 40) | (expert << 1) | u64::from(which == ExpertProjection::Down)
}

fn head_logits_with<P: Projector<Weight = Tensor>>(
    projector: &mut P,
    input: &[f32],
    weight: &Tensor,
    rows: u32,
    width: u32,
) -> Result<(u32, Vec<f32>), EngError> {
    let logits = lm_head_logits(projector, input, weight, rows, width)?;
    let best = argmax_lowest(&logits)?;
    Ok((best, logits))
}

fn argmax_lowest(logits: &[f32]) -> Result<u32, EngError> {
    let mut iter = logits.iter().copied().enumerate();
    let (mut best, mut best_value) = iter.next().ok_or_else(|| invalid("empty logits row"))?;
    for (id, value) in iter {
        if value > best_value {
            best = id;
            best_value = value;
        }
    }
    Ok(best as u32)
}

fn lm_head_logits<P: Projector<Weight = Tensor>>(
    projector: &mut P,
    input: &[f32],
    weight: &Tensor,
    rows: u32,
    width: u32,
) -> Result<Vec<f32>, EngError> {
    validate(weight, &[rows, width])?;
    project_rows(
        projector,
        weight,
        input,
        width as usize,
        rows as usize,
        "nemotron35_lm_head",
        "lm_head",
        None,
    )
    .map_err(block_error)
}

fn block_error(error: EngError) -> EngError {
    match error {
        EngError::BadRequest(message) => invalid(&message),
        other => other,
    }
}

impl StackProjector {
    fn supports_packed(&self) -> bool {
        match self {
            StackProjector::Host(_) => true,
            #[cfg(all(feature = "native-cuda", target_os = "linux"))]
            StackProjector::Cuda(_) => !decoded_ab_override(),
        }
    }

    /// One projection of a device-resident expert, or `None` when the key is not resident (and
    /// always on the host projector).
    fn resident_matvec(
        &mut self,
        key: u64,
        shape: [u32; 2],
        input: &[f32],
    ) -> Option<Result<Vec<f32>, EngError>> {
        match self {
            StackProjector::Host(_) => {
                let _ = (key, shape, input);
                None
            }
            #[cfg(all(feature = "native-cuda", target_os = "linux"))]
            StackProjector::Cuda(projector) => projector.resident_nvfp4_matvec(key, shape, input),
        }
    }

    fn nvfp4_matvec_keyed(
        &mut self,
        key: u64,
        packed: &[u8],
        scale: &[u8],
        weight_scale_2: f32,
        shape: [u32; 2],
        input: &[f32],
    ) -> Result<Vec<f32>, EngError> {
        match self {
            StackProjector::Host(projector) => {
                let _ = key;
                projector.nvfp4_matvec(packed, scale, weight_scale_2, shape, input)
            }
            #[cfg(all(feature = "native-cuda", target_os = "linux"))]
            StackProjector::Cuda(projector) => {
                projector.nvfp4_matvec_keyed(key, packed, scale, weight_scale_2, shape, input)
            }
        }
    }
}

#[cfg(any(test, all(feature = "native-cuda", target_os = "linux")))]
fn resident_guard_mamba_mismatch(
    chain_enabled: bool,
    mamba_delta: u64,
    mamba_expected: u64,
) -> bool {
    chain_enabled && mamba_delta != mamba_expected
}

#[cfg(test)]
mod resident_guard_tests {
    use super::resident_guard_mamba_mismatch;

    #[test]
    fn resident_guard_mamba_mismatch_uses_single_step_delta() {
        assert!(!resident_guard_mamba_mismatch(false, 0, 23));
        assert!(!resident_guard_mamba_mismatch(false, 5, 23));
        let cumulative_before = 207u64;
        let cumulative_after = 230u64;
        let delta = cumulative_after.saturating_sub(cumulative_before);
        assert_eq!(delta, 23);
        assert!(!resident_guard_mamba_mismatch(true, delta, 23));
        assert!(resident_guard_mamba_mismatch(true, 22, 23));
        assert!(resident_guard_mamba_mismatch(true, 0, 23));
        assert!(resident_guard_mamba_mismatch(true, 24, 23));
    }
}

#[cfg(test)]
mod top_two_tests {
    use super::{TopTwo, top_two};

    #[test]
    fn the_two_largest_win_with_the_lowest_id_on_ties() {
        let row = [0.5, 3.0, 1.0, 3.0, 2.5];
        assert_eq!(
            top_two(&row),
            Some(TopTwo {
                best: 1,
                best_value: 3.0,
                second: 3,
                second_value: 3.0
            })
        );
        let descending = [4.0, 3.0, 2.0];
        let top = top_two(&descending).unwrap();
        assert_eq!((top.best, top.second), (0, 1));
        let ascending = [1.0, 2.0, 3.0];
        let top = top_two(&ascending).unwrap();
        assert_eq!((top.best, top.second, top.second_value), (2, 1, 2.0));
        assert_eq!(top_two(&[1.0]), None);
        assert_eq!(top_two(&[]), None);
    }
}

#[cfg(test)]
mod expert_trust_tests {
    use super::*;
    use crate::family::nemotron::nemotron35::{
        NemotronBlockKind, NemotronGeometry, NemotronMambaGeometry, NemotronMoeGeometry,
    };
    use crate::tensor::{Dtype, Tensor};

    /// Returns a valid [1, 2] tensor on the first call and a wrong-shape
    /// tensor afterwards, proving validation runs once per expert key.
    struct FlipSource {
        calls: usize,
    }

    fn f32_tensor(shape: &[u32], values: &[f32]) -> Tensor {
        Tensor::try_from_host(
            Dtype::F32,
            shape.to_vec(),
            values.iter().flat_map(|v| v.to_le_bytes()).collect(),
        )
        .unwrap()
    }

    impl WeightSource for FlipSource {
        fn dense(&mut self, _name: &str) -> Result<Tensor, EngError> {
            Ok(f32_tensor(&[1], &[1.0]))
        }

        fn expert(
            &mut self,
            _layer: u32,
            _index: ExpertIndex,
            _projection: ExpertProjection,
        ) -> Result<Tensor, EngError> {
            self.calls += 1;
            if self.calls == 1 {
                Ok(f32_tensor(&[1, 2], &[1.0; 2]))
            } else {
                Ok(f32_tensor(&[1, 1], &[1.0]))
            }
        }
    }

    fn tiny_spec() -> NemotronExecSpec {
        NemotronExecSpec::new(
            NemotronGeometry {
                hidden_size: 8,
                vocab_size: 3,
                num_attention_heads: 2,
                num_key_value_heads: 1,
                head_dim: 4,
                max_position_embeddings: 16,
                layer_norm_epsilon: 2.0,
            },
            NemotronMambaGeometry {
                groups: 1,
                state_size: 1,
                conv_kernel: 2,
                heads: 2,
                head_dim: 4,
                expand: 1,
                inner_size: 8,
                chunk_size: 1,
            },
            NemotronMoeGeometry {
                intermediate_size: 1,
                moe_intermediate_size: 1,
                latent_size: 2,
                shared_expert_intermediate_size: 1,
                routed_experts: 4,
                shared_experts: 1,
                experts_per_token: 1,
                n_group: 1,
                n_groups: 1,
                topk_group: 1,
                norm_topk_prob: true,
                routed_scaling_factor: 1.0,
            },
            vec![NemotronBlockKind::Moe],
        )
        .unwrap()
    }

    fn trusted_stack() -> NemotronStack<FlipSource> {
        let spec = tiny_spec();
        let state = NemotronState::new(&spec, 12).unwrap();
        NemotronStack::new(spec, FlipSource { calls: 0 }, state).unwrap()
    }

    #[test]
    fn an_expert_key_validates_once_and_is_then_trusted() {
        let mut stack = trusted_stack();
        stack
            .expert_weight(0, ExpertIndex::Routed(1), ExpertProjection::Up)
            .expect("first acquire validates and accepts");
        // The immutable-checkpoint contract trusts the key afterwards, even if
        // this adversarial source returns different bytes for the same key.
        let second = stack.expert_weight(0, ExpertIndex::Routed(1), ExpertProjection::Up);
        assert!(second.is_ok(), "trusted key must skip revalidation");
    }

    #[test]
    fn a_new_key_is_still_validated() {
        let mut stack = trusted_stack();
        stack
            .expert_weight(0, ExpertIndex::Routed(1), ExpertProjection::Up)
            .expect("first acquire validates and accepts");
        // Routed(2) is a new key: its wrong-shape tensor must still be rejected.
        let error = stack
            .expert_weight(0, ExpertIndex::Routed(2), ExpertProjection::Up)
            .expect_err("a new key must be validated");
        assert!(matches!(error, EngError::Checkpoint(_)), "{error:?}");
    }

    #[test]
    fn hybrid_mamba_attention_snapshot_roundtrip_matches_continuous_execution() {
        struct HybridSource;
        impl WeightSource for HybridSource {
            fn dense(&mut self, name: &str) -> Result<Tensor, EngError> {
                match name {
                    "language_model.backbone.embeddings.weight" => {
                        let mut v = vec![0.0; 24];
                        v[0] = 3.0;
                        v[9] = 4.0;
                        v[18] = -2.0;
                        Ok(f32_tensor(&[3, 8], &v))
                    }
                    "language_model.backbone.norm_f.weight"
                    | "language_model.backbone.layers.0.norm.weight"
                    | "language_model.backbone.layers.1.norm.weight"
                    | "language_model.backbone.layers.0.mixer.norm.weight" => {
                        Ok(f32_tensor(&[8], &[1.0; 8]))
                    }
                    "language_model.lm_head.weight" => {
                        let mut h = vec![0.0; 24];
                        h[0] = 1.0;
                        h[9] = 1.5;
                        h[18] = -0.5;
                        Ok(f32_tensor(&[3, 8], &h))
                    }
                    "language_model.backbone.layers.0.mixer.in_proj.weight" => {
                        let mut m = vec![0.0; 20 * 8];
                        for r in 0..20 {
                            m[r * 8 + (r % 8)] = 0.25;
                        }
                        Ok(f32_tensor(&[20, 8], &m))
                    }
                    "language_model.backbone.layers.0.mixer.out_proj.weight"
                    | "language_model.backbone.layers.1.mixer.q_proj.weight"
                    | "language_model.backbone.layers.1.mixer.o_proj.weight" => {
                        let mut m = vec![0.0; 64];
                        for i in 0..8 {
                            m[i * 8 + i] = 0.5;
                        }
                        Ok(f32_tensor(&[8, 8], &m))
                    }
                    "language_model.backbone.layers.0.mixer.conv1d.weight" => {
                        Ok(f32_tensor(&[10, 1, 2], &[0.5, 0.75].repeat(10)))
                    }
                    "language_model.backbone.layers.0.mixer.conv1d.bias" => {
                        Ok(f32_tensor(&[10], &[0.0; 10]))
                    }
                    "language_model.backbone.layers.0.mixer.dt_bias"
                    | "language_model.backbone.layers.0.mixer.A_log"
                    | "language_model.backbone.layers.0.mixer.D" => {
                        Ok(f32_tensor(&[2], &[0.1, -0.2]))
                    }
                    "language_model.backbone.layers.1.mixer.k_proj.weight"
                    | "language_model.backbone.layers.1.mixer.v_proj.weight" => {
                        let mut m = vec![0.0; 32];
                        for i in 0..4 {
                            m[i * 8 + i] = 0.75;
                        }
                        Ok(f32_tensor(&[4, 8], &m))
                    }
                    other => Err(EngError::Checkpoint(format!("unexpected weight {other}"))),
                }
            }
            fn expert(
                &mut self,
                _layer: u32,
                _index: ExpertIndex,
                _projection: ExpertProjection,
            ) -> Result<Tensor, EngError> {
                Err(EngError::Checkpoint("no MoE block".into()))
            }
        }

        let spec = NemotronExecSpec::new(
            NemotronGeometry {
                hidden_size: 8,
                vocab_size: 3,
                num_attention_heads: 2,
                num_key_value_heads: 1,
                head_dim: 4,
                max_position_embeddings: 16,
                layer_norm_epsilon: 1e-5,
            },
            NemotronMambaGeometry {
                groups: 1,
                state_size: 1,
                conv_kernel: 2,
                heads: 2,
                head_dim: 4,
                expand: 1,
                inner_size: 8,
                chunk_size: 1,
            },
            NemotronMoeGeometry {
                intermediate_size: 1,
                moe_intermediate_size: 1,
                latent_size: 2,
                shared_expert_intermediate_size: 1,
                routed_experts: 4,
                shared_experts: 1,
                experts_per_token: 1,
                n_group: 1,
                n_groups: 1,
                topk_group: 1,
                norm_topk_prob: true,
                routed_scaling_factor: 1.0,
            },
            vec![NemotronBlockKind::Mamba, NemotronBlockKind::Attention],
        )
        .unwrap();

        let mut continuous = NemotronStack::new(
            spec.clone(),
            HybridSource,
            NemotronState::new(&spec, 8).unwrap(),
        )
        .unwrap();
        continuous.prefill(&[0, 1]).unwrap();
        let snap = continuous.export_state_snapshot().expect("export snapshot");
        assert_eq!(snap.fed(), 2);
        assert_eq!(snap.shape().record_role_kind(), "mamba");
        let cont_pick = continuous.step(2).unwrap();
        let cont_logits = continuous.logits().unwrap().to_vec();

        let mut resumed = NemotronStack::new(
            spec.clone(),
            HybridSource,
            NemotronState::new(&spec, 8).unwrap(),
        )
        .unwrap();
        resumed
            .import_state_snapshot(&snap)
            .expect("import snapshot");
        assert_eq!(resumed.state().position(), 2);
        let res_pick = resumed.step(2).unwrap();
        assert_eq!(res_pick, cont_pick);
        assert_eq!(resumed.logits().unwrap(), cont_logits.as_slice());
        assert_eq!(resumed.attention_keys(1), continuous.attention_keys(1));
        assert_eq!(
            resumed.state().mamba_state(0).unwrap().0.host_bytes(),
            continuous.state().mamba_state(0).unwrap().0.host_bytes()
        );
        assert_eq!(
            resumed.state().mamba_state(0).unwrap().1.host_bytes(),
            continuous.state().mamba_state(0).unwrap().1.host_bytes()
        );

        // Independent parts over the same shared weights keep separate attention K/V.
        let base_spec = spec.clone();
        let source = || HybridSource;
        let fresh = || {
            NemotronStack::new(
                base_spec.clone(),
                source(),
                NemotronState::new(&base_spec, 8).unwrap(),
            )
            .unwrap()
        };
        let base = fresh();
        let mut part_a = base.new_part().expect("first part");
        let mut part_b = base.new_part().expect("second part");
        let mut solo_a = fresh();
        let mut solo_b = fresh();
        part_a.prefill(&[0]).unwrap();
        solo_a.prefill(&[0]).unwrap();
        part_b.prefill(&[1]).unwrap();
        solo_b.prefill(&[1]).unwrap();
        let mut next_a = 1;
        let mut next_b = 2;
        for _ in 0..2 {
            let got_a = part_a.step(next_a).unwrap();
            let want_a = solo_a.step(next_a).unwrap();
            assert_eq!(got_a, want_a);
            let got_b = part_b.step(next_b).unwrap();
            let want_b = solo_b.step(next_b).unwrap();
            assert_eq!(got_b, want_b);
            next_a = (next_a + 1) % 3;
            next_b = (next_b + 1) % 3;
        }
        assert_eq!(part_a.attention_keys(1), solo_a.attention_keys(1));
        assert_eq!(part_b.attention_keys(1), solo_b.attention_keys(1));
        let keys_a = part_a.attention_keys(1).unwrap().to_vec();
        let keys_b = part_b.attention_keys(1).unwrap().to_vec();
        assert_ne!(keys_a, keys_b, "sessions must not share attention K/V");
        let snap_a = part_a.export_state_snapshot().unwrap();
        let mut restored = base.new_part().expect("restored part");
        restored.import_state_snapshot(&snap_a).unwrap();
        assert_eq!(restored.attention_keys(1), part_a.attention_keys(1));
        part_a.swap_part(&mut part_b).unwrap();
        assert_eq!(part_a.attention_keys(1).unwrap(), keys_b);
        assert_eq!(part_b.attention_keys(1).unwrap(), keys_a);
        part_a.swap_part(&mut part_b).unwrap();
    }
}

struct MambaLayerWeights {
    mixer_norm: Tensor,
    input: Tensor,
    output: Tensor,
    conv_weight: Tensor,
    conv_bias: Tensor,
    dt_bias: Tensor,
    a_log: Tensor,
    d: Tensor,
    config: MambaConfig,
}

#[cfg(all(feature = "native-cuda", target_os = "linux"))]
fn f32_from_le(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect()
}

#[allow(
    clippy::too_many_arguments,
    reason = "forwards Mamba-2 weights and optional device mirror"
)]
fn run_mamba_row(
    projector: &mut StackProjector,
    prefix: &str,
    norm: &Tensor,
    hidden: &Tensor,
    w: &MambaLayerWeights,
    conv: &mut Tensor,
    ssm: &mut Tensor,
    #[cfg(all(feature = "native-cuda", target_os = "linux"))] device_mamba: Option<
        &RefCell<Option<crate::family::step::mamba::F32MambaMirror>>,
    >,
    #[cfg(all(feature = "native-cuda", target_os = "linux"))] mamba_slot: Option<usize>,
) -> Result<Tensor, EngError> {
    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    let in_name = format!("{prefix}mixer.in_proj.weight");
    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    let out_name = format!("{prefix}mixer.out_proj.weight");
    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    let use_cuda = matches!(projector, StackProjector::Cuda(c) if c.mamba_device_chain_enabled());
    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    if use_cuda {
        use crate::family::step::mamba::{F32MambaWeights, MambaDims};
        let &[1, width] = hidden.shape() else {
            return Err(invalid("hidden must have shape [1, hidden_size]"));
        };
        let c = w.config;
        let dims = MambaDims {
            num_heads: c.num_heads as usize,
            head_dim: c.head_dim as usize,
            state_size: c.state_size as usize,
            n_groups: c.n_groups as usize,
            conv_kernel: c.conv_kernel as usize,
            eps: c.eps,
            time_step_min: c.time_step_min,
        };
        let hidden_vec = read(hidden, &[1, width])?;
        let norm_vec = read(&rms_norm(hidden, norm, c.eps)?, &[1, width])?;
        fn host(t: &Tensor) -> Result<&[u8], EngError> {
            t.host_bytes()
                .ok_or_else(|| invalid("mamba tensor not host-backed"))
        }
        let fw = F32MambaWeights {
            conv_weight: host(&w.conv_weight)?,
            conv_bias: host(&w.conv_bias)?,
            dt_bias: host(&w.dt_bias)?,
            a_log: host(&w.a_log)?,
            d: host(&w.d)?,
            norm: host(&w.mixer_norm)?,
        };
        let mirror_cell =
            device_mamba.ok_or_else(|| invalid("missing mamba device mirror cell"))?;
        let slot = mamba_slot.ok_or_else(|| invalid("missing mamba visit slot"))?;
        let mut mirror_guard = mirror_cell.borrow_mut();
        let mirror = mirror_guard
            .as_mut()
            .ok_or_else(|| invalid("mamba device mirror not prepared"))?;
        let mut out = if let StackProjector::Cuda(cuda) = projector
            && cuda.has_resident_mamba_projs(&in_name, &out_name)
        {
            cuda.mamba_step_mirror_chained(
                mirror, slot, prefix, dims, fw, &in_name, &out_name, &norm_vec,
            )?
        } else {
            let projected = projector
                .linear_by_name(&in_name, &norm_vec)
                .unwrap_or_else(|| projector.linear(&w.input, &norm_vec))?;
            let normed = match projector {
                StackProjector::Cuda(cuda) => {
                    cuda.mamba_step_mirror(mirror, slot, prefix, dims, fw, &projected)?
                }
                StackProjector::Host(_) => unreachable!(),
            };
            projector
                .linear_by_name(&out_name, &normed)
                .unwrap_or_else(|| projector.linear(&w.output, &normed))?
        };
        if out.len() != width as usize {
            return Err(invalid("mamba output projection length mismatch"));
        }
        for (y, r) in out.iter_mut().zip(&hidden_vec) {
            *y += r;
        }
        return tensor(&[1, width], &out);
    }
    #[cfg(not(all(feature = "native-cuda", target_os = "linux")))]
    let _ = prefix;
    let (output, new_conv, new_ssm) = mamba_block_forward_with_projector(
        norm,
        &w.mixer_norm,
        hidden,
        &w.input,
        &w.output,
        &w.conv_weight,
        &w.conv_bias,
        &w.dt_bias,
        &w.a_log,
        &w.d,
        conv,
        ssm,
        w.config,
        projector,
        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
        Some(&in_name),
        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
        Some(&out_name),
        #[cfg(not(all(feature = "native-cuda", target_os = "linux")))]
        None,
        #[cfg(not(all(feature = "native-cuda", target_os = "linux")))]
        None,
    )
    .map_err(block_error)?;
    *conv = new_conv;
    *ssm = new_ssm;
    Ok(output)
}

mod hybrid_load;
mod streaming;

/// Serializes this family's participating CUDA fixtures, not unrelated suites.
#[cfg(all(test, feature = "native-cuda", target_os = "linux"))]
pub(crate) fn gpu_test_lock() -> std::sync::MutexGuard<'static, ()> {
    use std::sync::{Mutex, OnceLock};
    static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    LOCK.get_or_init(|| Mutex::new(()))
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

#[cfg(test)]
mod hybrid_tests;

#[cfg(all(test, feature = "native-cuda", target_os = "linux"))]
mod cuda_tests;
