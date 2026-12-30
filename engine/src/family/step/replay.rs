//! Captured graph replay for single-layout and budgeted multi-layout decode steps.
//!
//! A decode step is a few thousand small launches. The host cost of queueing those launches leaves
//! the device idle between kernels. A step with position-independent launches runs the same
//! sequence every token, because every kernel reads the position from device words. Thus the replay
//! records it once and replays it with one call.
//!
//! [`Replay::run`] handles one fixed layout. The first step runs the body eagerly, which loads the
//! kernels that a capture may not load. The second step records the body and replays the record.
//! Every later step replays the record. A device that refuses the capture runs the body as it is
//! from then on.
//!
//! [`GraphBudgetPolicy`] (host-testable on all targets) and [`ReplayTable`] (CUDA) extend replay to
//! multiple keyed layouts under a fixed session VRAM budget. The policy prices each captured graph
//! at `node_count * bytes_per_node` (default 10 KiB/node). It evicts least-recently-used graphs
//! before the total exceeds the budget. Graphs larger than the total budget fall back to eager
//! execution. Changing the memory-residency generation drops every captured graph so no baked
//! device pointer can outlive its arena.
//!
//! The body queues launches only. Uploads of the step's inputs come before the call. The graph
//! holds the addresses of the buffers that the body used. Thus the owner keeps those buffers
//! for as long as the replay owner and drops the replay owner first.

#[cfg(feature = "native-cuda")]
use std::collections::HashMap;
#[cfg(feature = "native-cuda")]
use std::hash::Hash;

use crate::EngError;
#[cfg(feature = "native-cuda")]
use crate::family::speculate::planner::VerifyStepKind;
#[cfg(feature = "native-cuda")]
use crate::kernels::cuda::{
    ArenaHold, CapturePlan, CudaContext, DeviceStream, GraphExec, is_capture_refusal,
};

/// Executes `body` inside a shared no-sync scope. Any accidental blocking host synchronization
/// during graph capture then fails closed immediately. The scope unwinds cleanly on normal return,
/// error, or panic.
pub(crate) fn run_capture_guarded<T>(
    body: impl FnOnce() -> Result<T, EngError>,
) -> Result<T, EngError> {
    crate::kernels::sync_guard::run_no_sync(body)
}

/// Default VRAM price assigned to each captured graph node (10 KiB per node).
pub(crate) const DEFAULT_BYTES_PER_NODE: usize = 10 * 1024;

/// Decision returned by [`GraphBudgetPolicy::admit`] while pricing a newly captured graph.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum AdmitDecision<K> {
    /// Graph fits within the session budget after evicting `evicted` in LRU order.
    Admitted {
        charged_bytes: usize,
        evicted: Vec<K>,
    },
    /// Graph exceeds the total session budget. Callers should drop it and run eagerly.
    RunEager {
        required_bytes: usize,
        budget_bytes: usize,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct BudgetEntry<K> {
    key: K,
    nodes: usize,
    bytes: usize,
}

/// Pure host LRU VRAM budget and generation-invalidation policy for multi-layout graph replay.
///
/// Entries are ordered from least-recently-used (front) to most-recently-used (back).
#[derive(Debug, Clone)]
pub(crate) struct GraphBudgetPolicy<K> {
    budget_bytes: usize,
    bytes_per_node: usize,
    generation: u64,
    used_bytes: usize,
    entries: Vec<BudgetEntry<K>>,
}

impl<K: Eq + Copy> GraphBudgetPolicy<K> {
    /// Creates a policy with `budget_bytes` VRAM limit and [`DEFAULT_BYTES_PER_NODE`] pricing.
    pub(crate) fn new(budget_bytes: usize) -> Self {
        Self {
            budget_bytes,
            bytes_per_node: DEFAULT_BYTES_PER_NODE,
            generation: 0,
            used_bytes: 0,
            entries: Vec::new(),
        }
    }

    /// Creates a policy with an explicit non-zero per-node byte price.
    pub(crate) fn with_bytes_per_node(
        budget_bytes: usize,
        bytes_per_node: usize,
    ) -> Result<Self, EngError> {
        if bytes_per_node == 0 {
            return Err(EngError::BadRequest(
                "graph budget policy: bytes_per_node must be positive".to_owned(),
            ));
        }
        Ok(Self {
            budget_bytes,
            bytes_per_node,
            generation: 0,
            used_bytes: 0,
            entries: Vec::new(),
        })
    }

    /// Byte cost charged for a graph with `node_count` nodes.
    pub(crate) fn price_nodes(&self, node_count: usize) -> usize {
        node_count.saturating_mul(self.bytes_per_node)
    }

    pub(crate) fn budget_bytes(&self) -> usize {
        self.budget_bytes
    }

    pub(crate) fn bytes_per_node(&self) -> usize {
        self.bytes_per_node
    }

    pub(crate) fn used_bytes(&self) -> usize {
        self.used_bytes
    }

    pub(crate) fn used_nodes(&self) -> usize {
        self.entries.iter().map(|entry| entry.nodes).sum()
    }

    pub(crate) fn generation(&self) -> u64 {
        self.generation
    }

    pub(crate) fn len(&self) -> usize {
        self.entries.len()
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub(crate) fn contains(&self, key: &K) -> bool {
        self.entries.iter().any(|entry| entry.key == *key)
    }

    /// Resident keys ordered from least-recently-used to most-recently-used.
    pub(crate) fn lru_order(&self) -> Vec<K> {
        self.entries.iter().map(|entry| entry.key).collect()
    }

    /// Marks `key` as most-recently-used for a resident entry, and returns whether it was found.
    pub(crate) fn touch(&mut self, key: &K) -> bool {
        let Some(idx) = self.entries.iter().position(|entry| entry.key == *key) else {
            return false;
        };
        let entry = self.entries.remove(idx);
        self.entries.push(entry);
        true
    }

    /// Removes `key` from budget accounting and returns the reclaimed bytes for a resident entry.
    pub(crate) fn remove(&mut self, key: &K) -> Option<usize> {
        let idx = self.entries.iter().position(|entry| entry.key == *key)?;
        let entry = self.entries.remove(idx);
        self.used_bytes = self.used_bytes.saturating_sub(entry.bytes);
        Some(entry.bytes)
    }

    /// Prices `key` with `node_count` nodes against the budget, evicting LRU entries as needed.
    ///
    /// For `price_nodes(node_count) > budget_bytes`, leaves other resident graphs untouched
    /// and returns [`AdmitDecision::RunEager`].
    pub(crate) fn admit(&mut self, key: K, node_count: usize) -> AdmitDecision<K> {
        let _ = self.remove(&key);
        let cost = self.price_nodes(node_count);
        if cost > self.budget_bytes {
            return AdmitDecision::RunEager {
                required_bytes: cost,
                budget_bytes: self.budget_bytes,
            };
        }

        let mut evicted = Vec::new();
        while self.used_bytes.saturating_add(cost) > self.budget_bytes {
            if self.entries.is_empty() {
                break;
            }
            let oldest = self.entries.remove(0);
            self.used_bytes = self.used_bytes.saturating_sub(oldest.bytes);
            evicted.push(oldest.key);
        }

        self.entries.push(BudgetEntry {
            key,
            nodes: node_count,
            bytes: cost,
        });
        self.used_bytes = self.used_bytes.saturating_add(cost);
        AdmitDecision::Admitted {
            charged_bytes: cost,
            evicted,
        }
    }

    /// Drops all tracked graphs on a residency/arena `generation` change. Returns every evicted key
    /// so the caller can drop the corresponding executable graphs immediately.
    pub(crate) fn invalidate_if_key_changed(&mut self, generation: u64) -> Vec<K> {
        if generation == self.generation {
            return Vec::new();
        }
        self.generation = generation;
        self.clear()
    }

    /// Drops all tracked graphs without changing the stored generation.
    pub(crate) fn clear(&mut self) -> Vec<K> {
        self.used_bytes = 0;
        self.entries.drain(..).map(|entry| entry.key).collect()
    }
}

/// Paired trunk and token-tail replay caches coupled to the recorded tail vocabulary size.
///
/// Grouping `trunk`, `tail`, and `tail_vocab` ensures pooled session swaps and graph invalidations
/// always move or clear `tail_vocab` together with `tail`.
#[derive(Default)]
pub(crate) struct PairedReplay<R> {
    pub(crate) trunk: R,
    pub(crate) tail: R,
    tail_vocab: usize,
}

impl<R> PairedReplay<R> {
    /// Drops both captured graphs and clears `tail_vocab`.
    pub(crate) fn invalidate(&mut self)
    where
        R: Default,
    {
        self.trunk = R::default();
        self.tail = R::default();
        self.tail_vocab = 0;
    }

    /// Drops the captured token-tail graph and clears `tail_vocab`.
    pub(crate) fn invalidate_tail(&mut self)
    where
        R: Default,
    {
        self.tail = R::default();
        self.tail_vocab = 0;
    }

    /// Drops the captured token-tail graph for a `vocab` that differs from the recorded vocabulary.
    pub(crate) fn ensure_tail_vocab(&mut self, vocab: usize)
    where
        R: Default,
    {
        if self.tail_vocab != vocab {
            self.tail = R::default();
            self.tail_vocab = vocab;
        }
    }

    /// Exchanges trunk graph, tail graph, and `tail_vocab` atomically with `other`.
    pub(crate) fn swap_with(&mut self, other: &mut Self) {
        std::mem::swap(self, other);
    }

    /// Recorded vocabulary size for `tail` (`0` for unset or invalidated state).
    #[cfg(test)]
    pub(crate) fn tail_vocab(&self) -> usize {
        self.tail_vocab
    }
}

/// Where a step stands: not run yet, run once and ready to record, recorded, or refused.
#[cfg(feature = "native-cuda")]
#[derive(Default)]
enum State {
    #[default]
    Cold,
    Warm,
    Recorded(GraphExec<'static>),
    Refused,
}

/// The record of one step and what the body left behind during recording.
#[cfg(feature = "native-cuda")]
pub(crate) struct Replay<T> {
    state: State,
    left: Option<T>,
}

#[cfg(feature = "native-cuda")]
impl<T> Default for Replay<T> {
    fn default() -> Self {
        Self {
            state: State::Cold,
            left: None,
        }
    }
}

#[cfg(feature = "native-cuda")]
impl<T: Copy> Replay<T> {
    /// Runs one step on `stream` and returns what `body` returns: the host state the step
    /// leaves, which a replay hands back without running the body.
    pub(crate) fn run(
        &mut self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        body: impl FnMut() -> Result<T, EngError>,
    ) -> Result<T, EngError> {
        self.run_with_holds(ctx, stream, Vec::new(), body)
    }

    /// Runs one step on `stream`, invoking `before_launch` right before replaying an already
    /// captured graph (not during initial capture or eager execution).
    pub(crate) fn run_before_launch(
        &mut self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        before_launch: impl FnMut(&GraphExec<'static>) -> Result<(), EngError>,
        mut body: impl FnMut() -> Result<T, EngError>,
    ) -> Result<T, EngError> {
        let mut unit = ();
        self.run_with_hooks_impl(
            ctx,
            stream,
            Vec::new(),
            &mut unit,
            |_| {},
            before_launch,
            |_| body(),
        )
        .map(|(left, _)| left)
    }

    /// Runs one step on `stream`, pinning caller-owned `holds` alongside the context workspace so
    /// all device addresses stay valid and un-reallocated while recorded.
    pub(crate) fn run_with_holds(
        &mut self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        holds: Vec<ArenaHold>,
        body: impl FnMut() -> Result<T, EngError>,
    ) -> Result<T, EngError> {
        self.run_with_holds_hooked(ctx, stream, holds, || {}, body)
            .map(|(left, _)| left)
    }

    /// Runs one step on `stream` with `holds`. Calls `on_retry` after a capture refusal.
    /// Returns `(left, replayed)` (`true` skips `body`).
    pub(crate) fn run_with_holds_hooked(
        &mut self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        holds: Vec<ArenaHold>,
        mut on_retry: impl FnMut(),
        mut body: impl FnMut() -> Result<T, EngError>,
    ) -> Result<(T, bool), EngError> {
        let mut unit = ();
        self.run_with_holds_hooked_with(ctx, stream, holds, &mut unit, |_| on_retry(), |_| body())
    }

    pub(crate) fn run_with_holds_hooked_with<C: ?Sized>(
        &mut self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        holds: Vec<ArenaHold>,
        state: &mut C,
        on_retry: impl FnMut(&mut C),
        body: impl FnMut(&mut C) -> Result<T, EngError>,
    ) -> Result<(T, bool), EngError> {
        self.run_with_hooks_impl(ctx, stream, holds, state, on_retry, |_| Ok(()), body)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_with_hooks_impl<C: ?Sized>(
        &mut self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        mut holds: Vec<ArenaHold>,
        state: &mut C,
        mut on_retry: impl FnMut(&mut C),
        mut before_launch: impl FnMut(&GraphExec<'static>) -> Result<(), EngError>,
        mut body: impl FnMut(&mut C) -> Result<T, EngError>,
    ) -> Result<(T, bool), EngError> {
        match std::mem::take(&mut self.state) {
            State::Cold => {
                let left = body(state)?;
                self.state = State::Warm;
                Ok((left, false))
            }
            State::Warm => {
                ctx.ensure_iq_expert_tables()?;
                holds.push(ctx.workspace_hold()?);
                let plan = CapturePlan { pins: &[], holds };
                match ctx.capture(stream, plan, || run_capture_guarded(|| body(state))) {
                    Ok((graph, left)) => {
                        graph.launch(stream)?;
                        self.state = State::Recorded(graph);
                        self.left = Some(left);
                        Ok((left, false))
                    }
                    Err(refusal) if is_capture_refusal(&refusal) => {
                        self.state = State::Refused;
                        on_retry(state);
                        Ok((body(state)?, false))
                    }
                    Err(failure) => Err(failure),
                }
            }
            State::Recorded(graph) => {
                let prepared = before_launch(&graph);
                let launched = prepared.and_then(|()| graph.launch(stream));
                self.state = State::Recorded(graph);
                launched?;
                let left = self.left.ok_or_else(|| {
                    EngError::BadRequest("a recorded step lost its host state".to_owned())
                })?;
                Ok((left, true))
            }
            State::Refused => {
                self.state = State::Refused;
                Ok((body(state)?, false))
            }
        }
    }

    /// Whether the last step was a replay of the record.
    pub(crate) fn recorded(&self) -> bool {
        matches!(self.state, State::Recorded(_))
    }

    /// Whether graph capture was refused and this replay fell back to eager execution.
    pub(crate) fn is_refused(&self) -> bool {
        matches!(self.state, State::Refused)
    }
}

/// Per-layer CUDA Graph replay cache for multi-layer decode trunks.
///
/// Clears captured graphs on a decode arithmetic or precision change. Disarms all layers after a
/// refused capture, so unsupported hardware falls back eagerly without retrying per token.
#[cfg(feature = "native-cuda")]
#[derive(Default)]
pub(crate) struct LayerReplays {
    armed: bool,
    layers: Vec<Replay<()>>,
}

#[cfg(feature = "native-cuda")]
impl LayerReplays {
    /// Creates a per-layer replay table. Allocates no layer slots for a false `armed` value.
    pub(crate) fn new(armed: bool) -> Self {
        Self {
            armed,
            layers: Vec::new(),
        }
    }

    /// Creates a per-layer replay table governed by tri-state switch `var` (default off).
    pub(crate) fn from_env(var: &'static str, allow: bool) -> Self {
        let raw = std::env::var_os(var);
        let armed = allow && crate::env_switch::eval_scoped_switch(var, raw.as_deref(), false);
        Self::new(armed)
    }

    /// Whether graph capture/replay is currently armed.
    pub(crate) fn armed(&self) -> bool {
        self.armed
    }

    /// Whether `layer` currently holds a captured graph.
    #[cfg(test)]
    pub(crate) fn is_recorded(&self, layer: usize) -> bool {
        self.layers.get(layer).is_some_and(Replay::recorded)
    }

    /// Drops captured graphs while preserving `armed` so future tokens can recapture cleanly.
    pub(crate) fn clear(&mut self) {
        self.layers.clear();
    }

    /// Disables replay across every layer and frees any already-captured graphs.
    pub(crate) fn disarm(&mut self) {
        self.armed = false;
        self.layers.clear();
    }

    /// Runs `body` for `layer`, recording or replaying on `stream` with `holds` while armed.
    pub(crate) fn run(
        &mut self,
        layer: usize,
        ctx: &CudaContext,
        stream: &DeviceStream,
        holds: Vec<ArenaHold>,
        mut body: impl FnMut() -> Result<(), EngError>,
    ) -> Result<(), EngError> {
        if !self.armed {
            return body();
        }
        if layer >= self.layers.len() {
            self.layers.resize_with(layer + 1, Replay::default);
        }
        let result = self.layers[layer].run_with_holds(ctx, stream, holds, body);
        if self.layers[layer].is_refused() {
            self.disarm();
        }
        result
    }
}

/// Per-layer CUDA Graph replay cache for single-token walks (`LoopStep`, `Inkling2`).
/// Captures dense visits whole and MoE visits in static pre/post phases. Keeps routed-MoE dispatch eager.
/// Keys entries by caller state and disarms every layer on capture refusal.
#[cfg(feature = "native-cuda")]
#[derive(Default)]
pub(crate) struct TrunkGraphSet {
    armed: bool,
    key: Option<u64>,
    pre: Vec<Replay<super::walk::WalkGraphState>>,
    post: Vec<Replay<super::walk::WalkGraphState>>,
}

#[cfg(feature = "native-cuda")]
impl TrunkGraphSet {
    pub(crate) const ENV_SWITCH: &'static str = "FIFI_STEP_TRUNK_GRAPH";

    /// Creates a trunk-graph set. Allocates no layer slots for `armed == false`.
    pub(crate) fn new(armed: bool) -> Self {
        Self {
            armed,
            key: None,
            pre: Vec::new(),
            post: Vec::new(),
        }
    }

    /// Creates a trunk-graph set governed by tri-state switch `var` (default off).
    pub(crate) fn from_env(var: &'static str, allow: bool) -> Self {
        let raw = std::env::var_os(var);
        let armed = allow && crate::env_switch::eval_scoped_switch(var, raw.as_deref(), false);
        Self::new(armed)
    }

    /// Creates a trunk-graph set governed by [`Self::ENV_SWITCH`] (`FIFI_STEP_TRUNK_GRAPH`).
    pub(crate) fn from_step_env(allow: bool) -> Self {
        Self::from_env(Self::ENV_SWITCH, allow)
    }

    /// Whether per-layer trunk graph capture/replay is currently armed.
    pub(crate) fn armed(&self) -> bool {
        self.armed
    }

    /// Drops captured graphs while preserving `armed` so subsequent tokens can recapture cleanly.
    pub(crate) fn clear(&mut self) {
        self.key = None;
        self.pre.clear();
        self.post.clear();
    }

    /// Swaps captured `(key, pre, post)` records with `other` and keeps each owner's `armed` flag.
    /// Clears transferred records for a disarmed receiver.
    pub(crate) fn swap_records(&mut self, other: &mut Self) {
        std::mem::swap(&mut self.key, &mut other.key);
        std::mem::swap(&mut self.pre, &mut other.pre);
        std::mem::swap(&mut self.post, &mut other.post);
        if !self.armed {
            self.clear();
        }
        if !other.armed {
            other.clear();
        }
    }

    /// Disables trunk replay across every layer and frees any already-captured graphs.
    pub(crate) fn disarm(&mut self) {
        self.armed = false;
        self.clear();
    }

    #[cfg(test)]
    pub(crate) fn set_armed(&mut self, armed: bool) {
        self.armed = armed;
        if !armed {
            self.clear();
        }
    }

    #[cfg(test)]
    pub(crate) fn key(&self) -> Option<u64> {
        self.key
    }

    /// Whether layer `layer` holds a recorded pre-forward/whole graph (or post-forward graph).
    #[cfg(test)]
    pub(crate) fn is_recorded(&self, layer: usize) -> bool {
        self.pre.get(layer).is_some_and(Replay::recorded)
            || self.post.get(layer).is_some_and(Replay::recorded)
    }

    fn run_phase<V: super::walk::Visits + ?Sized>(
        &mut self,
        (visit, is_post): (usize, bool),
        model: &mut V,
        ctx: &CudaContext,
        stream: &DeviceStream,
        holds: Vec<ArenaHold>,
        body: &mut dyn FnMut(&mut V) -> Result<super::walk::WalkGraphState, EngError>,
    ) -> Result<(super::walk::WalkGraphState, bool), EngError> {
        if !self.armed {
            return Ok((body(model)?, false));
        }
        let table = if is_post {
            &mut self.post
        } else {
            &mut self.pre
        };
        if visit >= table.len() {
            table.resize_with(visit + 1, Replay::default);
        }
        let entry_state = model.graph_state();
        let (out, replayed) = table[visit].run_with_holds_hooked_with(
            ctx,
            stream,
            holds,
            model,
            |m| {
                m.set_graph_state(entry_state);
                m.on_graph_phase(
                    visit,
                    is_post,
                    super::walk::GraphPhaseEvent::BeforeCaptureRetry,
                );
            },
            body,
        )?;
        let recorded = table[visit].recorded();
        let refused = table[visit].is_refused();
        if replayed {
            model.on_graph_phase(visit, is_post, super::walk::GraphPhaseEvent::AfterReplayed);
        }
        if refused {
            self.disarm();
        }
        Ok((out, recorded))
    }

    /// Runs `model.begin(n)` followed by [`Self::run_walk`] over `model.range()`, matching
    /// [`super::walk::visits`] while preserving per-layer trunk graph capture/replay.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_full_walk<V: super::walk::Visits + ?Sized>(
        &mut self,
        model: &mut V,
        n: usize,
        p0: usize,
        key: u64,
        ctx: &CudaContext,
        stream: &DeviceStream,
        holds: impl FnMut() -> Result<Vec<ArenaHold>, EngError>,
    ) -> Result<bool, EngError> {
        model.begin(n)?;
        let range = model.range();
        self.run_walk(model, range, n, p0, key, ctx, stream, holds)
    }

    /// Runs `range` on `model` via [`super::walk::visits_in_trunk_graphed`] for `n == 1 && self.armed`.
    /// Falls back to eager `visits_in` otherwise. Returns `Ok(true)` for a walk with a launched graph.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_walk<V: super::walk::Visits + ?Sized>(
        &mut self,
        model: &mut V,
        range: std::ops::Range<usize>,
        n: usize,
        p0: usize,
        key: u64,
        ctx: &CudaContext,
        stream: &DeviceStream,
        mut holds: impl FnMut() -> Result<Vec<ArenaHold>, EngError>,
    ) -> Result<bool, EngError> {
        if n != 1 || !self.armed {
            super::walk::visits_in(model, range, n, p0, |_, _| Ok(()))?;
            return Ok(false);
        }
        if self.key != Some(key) {
            self.clear();
            self.key = Some(key);
        }
        let mut any_recorded = false;
        super::walk::visits_in_trunk_graphed(model, range, n, p0, |visit, is_post, m, body| {
            let phase_holds = holds()?;
            let (out, recorded) =
                self.run_phase((visit, is_post), m, ctx, stream, phase_holds, body)?;
            any_recorded |= recorded;
            Ok(out)
        })?;
        Ok(any_recorded)
    }

    /// Runs `model` with per-layer trunk graphs for `enabled && n == 1 && set.borrow().armed()`.
    /// Falls back to eager [`super::walk::visits`] otherwise.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_or_eager<V: super::walk::Visits + ?Sized>(
        enabled: bool,
        set: &std::cell::RefCell<Self>,
        model: &mut V,
        n: usize,
        p0: usize,
        key: u64,
        ctx: &CudaContext,
        stream: &DeviceStream,
    ) -> Result<bool, EngError> {
        if enabled && n == 1 && set.borrow().armed() {
            return set
                .borrow_mut()
                .run_full_walk(model, n, p0, key, ctx, stream, || Ok(Vec::new()));
        }
        super::walk::visits(model, n, p0, |_, _| Ok(()))?;
        Ok(false)
    }
}

/// Shared whole-step (`PairedReplay`) plus per-layer trunk CUDA graph replay cache used by
/// serial and pooled model steps.
#[cfg(feature = "native-cuda")]
#[derive(Default)]
pub(crate) struct StepGraphCache<R> {
    pub(crate) paired: PairedReplay<R>,
    pub(crate) trunk: std::cell::RefCell<TrunkGraphSet>,
}

#[cfg(feature = "native-cuda")]
impl<R: Default> StepGraphCache<R> {
    pub(crate) fn from_step_env(allow_trunk: bool) -> Self {
        Self {
            paired: PairedReplay::default(),
            trunk: std::cell::RefCell::new(TrunkGraphSet::from_step_env(allow_trunk)),
        }
    }

    pub(crate) fn with_trunk_armed(armed: bool) -> Self {
        Self {
            paired: PairedReplay::default(),
            trunk: std::cell::RefCell::new(TrunkGraphSet::new(armed)),
        }
    }

    pub(crate) fn invalidate_whole(&mut self) {
        self.paired.invalidate();
    }

    pub(crate) fn invalidate(&mut self) {
        self.paired.invalidate();
        self.trunk.borrow_mut().clear();
    }

    pub(crate) fn sync_tail_vocab(&mut self, vocab: usize) {
        self.paired.ensure_tail_vocab(vocab);
    }

    pub(crate) fn take_replay(&mut self, is_tail: bool) -> R {
        if is_tail {
            std::mem::take(&mut self.paired.tail)
        } else {
            std::mem::take(&mut self.paired.trunk)
        }
    }

    pub(crate) fn put_replay(&mut self, is_tail: bool, replay: R) {
        if is_tail {
            self.paired.tail = replay;
        } else {
            self.paired.trunk = replay;
        }
    }

    pub(crate) fn swap(&mut self, other: &mut Self) {
        self.paired.swap_with(&mut other.paired);
        self.trunk
            .borrow_mut()
            .swap_records(&mut other.trunk.borrow_mut());
    }
}

/// Per-context-bucket CUDA graph replay cache for decode grids (`max_splits`: 1, 16, 32, 82).
/// Allocates each bucket lazily on first use.
#[cfg(feature = "native-cuda")]
#[derive(Default)]
pub(crate) struct DecodeReplayBuckets {
    buckets: [Replay<usize>; 4],
    last_bucket: usize,
}

#[cfg(feature = "native-cuda")]
impl DecodeReplayBuckets {
    pub(crate) fn bucket_mut(&mut self, bucket: usize) -> &mut Replay<usize> {
        self.last_bucket = bucket;
        &mut self.buckets[bucket]
    }

    #[cfg(test)]
    pub(crate) fn recorded(&self) -> bool {
        self.buckets[self.last_bucket].recorded()
    }
}

#[cfg(feature = "native-cuda")]
enum TableSlot<T> {
    Warm,
    Recorded { graph: GraphExec<'static>, left: T },
    OverBudget,
    Refused,
}

/// Multi-layout CUDA graph replay table bounded by a [`GraphBudgetPolicy`].
///
/// Keys `K` identify distinct graph shapes (for example `(row_bucket, generation_key)`). Each key
/// warms eagerly once and captures on its second use. The table prices each captured graph's node
/// count against the session budget with LRU eviction. A single graph larger than the total budget
/// falls back to eager execution. [`Self::invalidate_if_key_changed`] drops all captured graphs on
/// every new residency generation.
#[cfg(feature = "native-cuda")]
#[allow(
    dead_code,
    reason = "shared multi-layout graph replay table adopted incrementally by CUDA families"
)]
pub(crate) struct ReplayTable<K, T> {
    policy: GraphBudgetPolicy<K>,
    slots: HashMap<K, TableSlot<T>>,
}

#[cfg(feature = "native-cuda")]
#[allow(
    dead_code,
    reason = "shared multi-layout graph replay table adopted incrementally by CUDA families"
)]
impl<K: Eq + Hash + Copy, T: Copy> ReplayTable<K, T> {
    /// Creates a replay table with `budget_bytes` session graph VRAM budget at 10 KiB/node.
    pub(crate) fn new(budget_bytes: usize) -> Self {
        Self {
            policy: GraphBudgetPolicy::new(budget_bytes),
            slots: HashMap::new(),
        }
    }

    /// Creates a replay table with a custom per-node byte cost.
    pub(crate) fn with_bytes_per_node(
        budget_bytes: usize,
        bytes_per_node: usize,
    ) -> Result<Self, EngError> {
        Ok(Self {
            policy: GraphBudgetPolicy::with_bytes_per_node(budget_bytes, bytes_per_node)?,
            slots: HashMap::new(),
        })
    }

    pub(crate) fn policy(&self) -> &GraphBudgetPolicy<K> {
        &self.policy
    }

    /// Number of captured graphs currently resident in the table.
    pub(crate) fn recorded_count(&self) -> usize {
        self.policy.len()
    }

    /// Drops every captured graph for a `generation` that differs from the table's current
    /// generation. Returns the count of dropped graphs.
    pub(crate) fn invalidate_if_key_changed(&mut self, generation: u64) -> usize {
        if generation == self.policy.generation() {
            return 0;
        }
        let evicted = self.policy.invalidate_if_key_changed(generation);
        self.slots.clear();
        evicted.len()
    }

    /// Drops all captured graphs and resets slot states without changing the generation.
    pub(crate) fn clear(&mut self) {
        let _ = self.policy.clear();
        self.slots.clear();
    }

    /// Runs `body` under layout `key`, replaying a cached captured graph within budget.
    pub(crate) fn run(
        &mut self,
        key: K,
        ctx: &CudaContext,
        stream: &DeviceStream,
        body: impl FnMut() -> Result<T, EngError>,
    ) -> Result<T, EngError> {
        self.run_with_kind(key, ctx, stream, body).map(|(v, _)| v)
    }

    /// Runs `body` under layout `key` and reports whether the step ran eagerly (`EagerWarm`),
    /// captured a new CUDA Graph (`Capture`), or replayed an existing graph (`Replay`).
    pub(crate) fn run_with_kind(
        &mut self,
        key: K,
        ctx: &CudaContext,
        stream: &DeviceStream,
        mut body: impl FnMut() -> Result<T, EngError>,
    ) -> Result<(T, VerifyStepKind), EngError> {
        match self.slots.get(&key) {
            None => {
                let left = body()?;
                self.slots.insert(key, TableSlot::Warm);
                Ok((left, VerifyStepKind::EagerWarm))
            }
            Some(TableSlot::Recorded { graph, left }) => {
                let left = *left;
                graph.launch(stream)?;
                let _ = self.policy.touch(&key);
                Ok((left, VerifyStepKind::Replay))
            }
            Some(TableSlot::OverBudget | TableSlot::Refused) => {
                Ok((body()?, VerifyStepKind::EagerWarm))
            }
            Some(TableSlot::Warm) => {
                ctx.ensure_iq_expert_tables()?;
                let plan = CapturePlan {
                    pins: &[],
                    holds: vec![ctx.workspace_hold()?],
                };
                match ctx.capture(stream, plan, || run_capture_guarded(&mut body)) {
                    Ok((graph, left)) => {
                        let nodes = graph.nodes();
                        match self.policy.admit(key, nodes) {
                            AdmitDecision::Admitted { evicted, .. } => {
                                for evicted_key in evicted {
                                    self.slots.remove(&evicted_key);
                                }
                                if let Err(err) = graph.launch(stream) {
                                    let _ = self.policy.remove(&key);
                                    return Err(err);
                                }
                                self.slots.insert(key, TableSlot::Recorded { graph, left });
                                Ok((left, VerifyStepKind::Capture))
                            }
                            AdmitDecision::RunEager { .. } => {
                                drop(graph);
                                self.slots.insert(key, TableSlot::OverBudget);
                                Ok((body()?, VerifyStepKind::EagerWarm))
                            }
                        }
                    }
                    Err(refusal) if is_capture_refusal(&refusal) => {
                        self.slots.insert(key, TableSlot::Refused);
                        Ok((body()?, VerifyStepKind::EagerWarm))
                    }
                    Err(failure) => Err(failure),
                }
            }
        }
    }
}

/// Interior-mutable owner of a [`ReplayTable`] for `&self` step walkers.
///
/// Always holds a table outside [`Self::with_mut`]. `RestoreSlot` restores the table on normal
/// return, error, or panic. Re-entrant borrows fail closed instead of dropping or overwriting
/// cached graphs.
#[cfg(feature = "native-cuda")]
pub(crate) struct ReplaySlot<K, T> {
    table: std::cell::Cell<Option<ReplayTable<K, T>>>,
}

#[cfg(feature = "native-cuda")]
struct RestoreSlot<'a, K, T> {
    slot: &'a std::cell::Cell<Option<ReplayTable<K, T>>>,
    table: Option<ReplayTable<K, T>>,
}

#[cfg(feature = "native-cuda")]
impl<K, T> Drop for RestoreSlot<'_, K, T> {
    fn drop(&mut self) {
        if let Some(table) = self.table.take() {
            self.slot.set(Some(table));
        }
    }
}

#[cfg(feature = "native-cuda")]
impl<K: Eq + Hash + Copy, T: Copy> ReplaySlot<K, T> {
    /// Creates a slot holding a replay table bounded by `budget_bytes`.
    pub(crate) fn new(budget_bytes: usize) -> Self {
        Self {
            table: std::cell::Cell::new(Some(ReplayTable::new(budget_bytes))),
        }
    }

    /// Runs `f` with exclusive access to the resident table, restoring the table even on a panic
    /// in `f`.
    pub(crate) fn with_mut<R>(
        &self,
        f: impl FnOnce(&mut ReplayTable<K, T>) -> R,
    ) -> Result<R, EngError> {
        let mut guard = RestoreSlot {
            slot: &self.table,
            table: self.table.take(),
        };
        let table = guard
            .table
            .as_mut()
            .ok_or_else(|| EngError::BadRequest("replay slot is already borrowed".to_owned()))?;
        Ok(f(table))
    }

    /// Number of captured graphs currently resident in the slot (fails closed for a borrowed slot).
    #[allow(
        dead_code,
        reason = "queried by GemmaStep and upcoming shared-step replay migrations"
    )]
    pub(crate) fn recorded_count(&self) -> Result<usize, EngError> {
        self.with_mut(|table| table.recorded_count())
    }

    /// Drops all captured graphs under exclusive `&mut self` ownership (infallible because no
    /// `&self` borrow can be active).
    pub(crate) fn clear_mut(&mut self) {
        if let Some(table) = self.table.get_mut() {
            table.clear();
        }
    }

    /// Drops all captured graphs and resets slot states without changing the generation. Fails
    /// closed for a currently borrowed slot.
    #[allow(
        dead_code,
        reason = "used by &self replay owners adopting ReplaySlot in subsequent slices"
    )]
    pub(crate) fn clear(&self) -> Result<(), EngError> {
        self.with_mut(ReplayTable::clear)
    }

    /// Drops every captured graph on a `generation` change and returns the count evicted. Fails
    /// closed for a currently borrowed slot.
    #[allow(
        dead_code,
        reason = "used by &self replay owners adopting ReplaySlot in subsequent slices"
    )]
    pub(crate) fn invalidate_if_key_changed(&self, generation: u64) -> Result<usize, EngError> {
        self.with_mut(|table| table.invalidate_if_key_changed(generation))
    }

    /// Runs `body` under layout `key` via [`ReplayTable::run_with_kind`], restoring the table on
    /// exit, error, or panic.
    pub(crate) fn run_with_kind(
        &self,
        key: K,
        ctx: &CudaContext,
        stream: &DeviceStream,
        body: impl FnMut() -> Result<T, EngError>,
    ) -> Result<(T, VerifyStepKind), EngError> {
        self.with_mut(|table| table.run_with_kind(key, ctx, stream, body))?
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn budget_policy_evicts_least_recently_used_under_tight_budget() {
        // Budget holds exactly 20 nodes at 10 KiB/node = 200 KiB.
        let mut policy: GraphBudgetPolicy<(usize, u64)> =
            GraphBudgetPolicy::new(20 * DEFAULT_BYTES_PER_NODE);
        assert_eq!(policy.bytes_per_node(), DEFAULT_BYTES_PER_NODE);
        assert!(policy.is_empty());

        let k1 = (1usize, 0u64);
        let k2 = (2usize, 0u64);
        let k4 = (4usize, 0u64);
        let k8 = (8usize, 0u64);

        assert_eq!(
            policy.admit(k1, 8),
            AdmitDecision::Admitted {
                charged_bytes: 8 * DEFAULT_BYTES_PER_NODE,
                evicted: vec![],
            }
        );
        assert_eq!(
            policy.admit(k2, 7),
            AdmitDecision::Admitted {
                charged_bytes: 7 * DEFAULT_BYTES_PER_NODE,
                evicted: vec![],
            }
        );
        assert_eq!(policy.used_bytes(), 15 * DEFAULT_BYTES_PER_NODE);
        assert_eq!(policy.lru_order(), vec![k1, k2]);

        // Touch k1 so k2 becomes the least-recently-used entry.
        assert!(policy.touch(&k1));
        assert!(!policy.touch(&k4));
        assert_eq!(policy.lru_order(), vec![k2, k1]);

        // Admitting k4 (10 nodes) needs 15 + 10 = 25 > 20 -> evicts k2 first, leaving 8 + 10 = 18.
        assert_eq!(
            policy.admit(k4, 10),
            AdmitDecision::Admitted {
                charged_bytes: 10 * DEFAULT_BYTES_PER_NODE,
                evicted: vec![k2],
            }
        );
        assert_eq!(policy.used_bytes(), 18 * DEFAULT_BYTES_PER_NODE);
        assert_eq!(policy.lru_order(), vec![k1, k4]);
        assert!(!policy.contains(&k2));

        // Admitting k8 (15 nodes) needs 18 + 15 = 33 > 20 -> evicts k1 (leaving 10 + 15 = 25 > 20)
        // and then evicts k4 (leaving 0 + 15 <= 20), in strict LRU order.
        assert_eq!(
            policy.admit(k8, 15),
            AdmitDecision::Admitted {
                charged_bytes: 15 * DEFAULT_BYTES_PER_NODE,
                evicted: vec![k1, k4],
            }
        );
        assert_eq!(policy.used_bytes(), 15 * DEFAULT_BYTES_PER_NODE);
        assert_eq!(policy.lru_order(), vec![k8]);
    }

    #[test]
    fn budget_policy_oversized_graph_runs_eagerly_without_evicting_resident_graphs() {
        let budget = 16 * DEFAULT_BYTES_PER_NODE;
        let mut policy: GraphBudgetPolicy<usize> = GraphBudgetPolicy::new(budget);

        assert_eq!(
            policy.admit(1, 10),
            AdmitDecision::Admitted {
                charged_bytes: 10 * DEFAULT_BYTES_PER_NODE,
                evicted: vec![],
            }
        );

        // Single graph of 20 nodes exceeds the 16-node total budget -> RunEager, resident key 1 kept.
        assert_eq!(
            policy.admit(2, 20),
            AdmitDecision::RunEager {
                required_bytes: 20 * DEFAULT_BYTES_PER_NODE,
                budget_bytes: budget,
            }
        );
        assert_eq!(policy.len(), 1);
        assert!(policy.contains(&1));
        assert!(!policy.contains(&2));
        assert_eq!(policy.used_bytes(), 10 * DEFAULT_BYTES_PER_NODE);

        // Zero budget runs any non-empty graph eagerly.
        let mut zero_policy: GraphBudgetPolicy<usize> = GraphBudgetPolicy::new(0);
        assert_eq!(
            zero_policy.admit(1, 1),
            AdmitDecision::RunEager {
                required_bytes: DEFAULT_BYTES_PER_NODE,
                budget_bytes: 0,
            }
        );
        assert!(GraphBudgetPolicy::<usize>::with_bytes_per_node(1024, 0).is_err());
    }

    #[test]
    fn budget_policy_generation_change_invalidates_every_resident_graph() {
        let mut policy: GraphBudgetPolicy<(usize, u64)> =
            GraphBudgetPolicy::with_bytes_per_node(100 * 1024, 4096).unwrap();
        assert_eq!(policy.generation(), 0);

        let a = (1, 0);
        let b = (2, 0);
        let c = (4, 0);
        let _ = policy.admit(a, 5);
        let _ = policy.admit(b, 6);
        let _ = policy.admit(c, 7);
        assert_eq!(policy.len(), 3);
        assert_eq!(policy.used_bytes(), 18 * 4096);

        // Same generation is a no-op.
        assert!(policy.invalidate_if_key_changed(0).is_empty());
        assert_eq!(policy.len(), 3);

        // New residency / arena generation drops every captured graph and resets used bytes.
        let dropped = policy.invalidate_if_key_changed(1);
        assert_eq!(dropped, vec![a, b, c]);
        assert_eq!(policy.generation(), 1);
        assert!(policy.is_empty());
        assert_eq!(policy.used_bytes(), 0);

        // Subsequent graphs under generation 1 admit cleanly into the reclaimed budget.
        assert_eq!(
            policy.admit((1, 1), 10),
            AdmitDecision::Admitted {
                charged_bytes: 10 * 4096,
                evicted: vec![],
            }
        );
        assert_eq!(policy.len(), 1);
    }

    #[test]
    fn capture_guard_blocks_host_sync_and_unwinds_cleanly_on_error_and_panic() {
        use crate::kernels::sync_guard::{
            check_host_sync, forbid_depth, is_forbidden, run_allow_sync,
        };

        assert!(!is_forbidden());
        assert_eq!(forbid_depth(), 0);
        assert!(check_host_sync("cuda.stream.before").is_ok());

        // Inside the capture guard, blocking host sync fails closed and nesting unwinds cleanly.
        let value = run_capture_guarded(|| {
            assert!(is_forbidden());
            assert_eq!(forbid_depth(), 1);
            let denied = check_host_sync("cuda.stream.sync").unwrap_err();
            assert!(matches!(
                denied,
                EngError::Backend {
                    operation: "cuda.stream.sync",
                    ..
                }
            ));
            let inner = run_allow_sync(|| {
                assert!(!is_forbidden());
                check_host_sync("cuda.stream.allow_inner")?;
                Ok(3usize)
            })?;
            assert!(is_forbidden());
            let nested = run_capture_guarded(|| {
                assert_eq!(forbid_depth(), 2);
                assert!(check_host_sync("cuda.stream.nested_sync").is_err());
                Ok(7usize)
            })?;
            assert_eq!(forbid_depth(), 1);
            Ok(inner + nested + 1)
        })
        .unwrap();
        assert_eq!(value, 11);
        assert!(!is_forbidden());
        assert_eq!(forbid_depth(), 0);
        assert!(check_host_sync("cuda.stream.after_ok").is_ok());

        // Returning Err unwinds the guard cleanly.
        let err = run_capture_guarded::<()>(|| {
            assert_eq!(forbid_depth(), 1);
            check_host_sync("cuda.stream.err_sync")?;
            Ok(())
        })
        .unwrap_err();
        assert!(matches!(
            err,
            EngError::Backend {
                operation: "cuda.stream.err_sync",
                ..
            }
        ));
        assert!(!is_forbidden());
        assert_eq!(forbid_depth(), 0);
        assert!(check_host_sync("cuda.stream.after_err").is_ok());

        // Panicking inside the guarded closure still drops the RAII guard and restores depth to 0.
        let panicked = std::panic::catch_unwind(|| {
            let _ = run_capture_guarded::<()>(|| {
                assert_eq!(forbid_depth(), 1);
                panic!("simulated capture body panic");
            });
        });
        assert!(panicked.is_err());
        assert!(!is_forbidden());
        assert_eq!(forbid_depth(), 0);
        assert!(check_host_sync("cuda.stream.after_panic").is_ok());
    }

    #[cfg(feature = "native-cuda")]
    #[test]
    fn replay_slot_restores_on_panic_and_rejects_reentrant_borrow() {
        let budget = DEFAULT_BYTES_PER_NODE * 4;
        let slot: ReplaySlot<(bool, bool), usize> = ReplaySlot::new(budget);
        assert_eq!(slot.recorded_count().unwrap(), 0);
        slot.with_mut(|table| {
            assert_eq!(table.policy().budget_bytes(), budget);
            // Re-entrant operations while the table is taken fail closed instead of silently skipping.
            for err in [
                slot.with_mut(|_| ()).unwrap_err(),
                slot.recorded_count().unwrap_err(),
                slot.clear().unwrap_err(),
                slot.invalidate_if_key_changed(1).unwrap_err(),
            ] {
                assert!(err.describe().contains("already borrowed"));
            }
        })
        .unwrap();

        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = slot.with_mut(|_| -> () {
                panic!("simulated borrow panic");
            });
        }));
        assert!(panicked.is_err());
        // Original table was restored by RestoreSlot::drop and remains usable.
        assert_eq!(
            slot.with_mut(|table| table.policy().budget_bytes())
                .unwrap(),
            budget
        );
        assert_eq!(slot.invalidate_if_key_changed(1).unwrap(), 0);
        slot.clear().unwrap();
        assert_eq!(slot.recorded_count().unwrap(), 0);
    }

    #[test]
    fn paired_replay_swaps_and_invalidates_tail_vocab_atomically() {
        #[derive(Debug, Default, PartialEq, Eq)]
        struct FakeReplay(Option<usize>);

        let mut active = PairedReplay {
            trunk: FakeReplay(Some(1)),
            tail: FakeReplay(Some(100)),
            tail_vocab: 100,
        };
        let mut session_b = PairedReplay::<FakeReplay>::default();

        // Session A recorded vocab 100; swapping to Session B must carry vocab 100 onto B's slot
        // and leave active with vocab 0 so B records its own vocab 200 without corrupting A.
        active.swap_with(&mut session_b);
        assert_eq!(active.trunk, FakeReplay(None));
        assert_eq!(active.tail, FakeReplay(None));
        assert_eq!(active.tail_vocab(), 0);
        assert_eq!(session_b.tail, FakeReplay(Some(100)));
        assert_eq!(session_b.tail_vocab(), 100);

        active.ensure_tail_vocab(200);
        active.tail = FakeReplay(Some(200));
        active.swap_with(&mut session_b);

        // Restoring Session A restores trunk, tail=100, and tail_vocab=100 together.
        assert_eq!(active.trunk, FakeReplay(Some(1)));
        assert_eq!(active.tail, FakeReplay(Some(100)));
        assert_eq!(active.tail_vocab(), 100);
        // Matching vocab preserves the recorded tail graph; mismatching vocab resets it.
        active.ensure_tail_vocab(100);
        assert_eq!(active.tail, FakeReplay(Some(100)));
        assert_eq!(active.tail_vocab(), 100);
        active.ensure_tail_vocab(200);
        assert_eq!(active.tail, FakeReplay(None));
        assert_eq!(active.tail_vocab(), 200);

        // Invalidating tail clears tail_vocab; invalidating all clears trunk, tail, and tail_vocab.
        active.tail = FakeReplay(Some(200));
        active.invalidate_tail();
        assert_eq!(active.trunk, FakeReplay(Some(1)));
        assert_eq!(active.tail, FakeReplay(None));
        assert_eq!(active.tail_vocab(), 0);

        active.ensure_tail_vocab(64);
        active.tail = FakeReplay(Some(64));
        active.invalidate();
        assert_eq!(active.trunk, FakeReplay(None));
        assert_eq!(active.tail, FakeReplay(None));
        assert_eq!(active.tail_vocab(), 0);
    }

    #[cfg(feature = "native-cuda")]
    #[test]
    fn layer_replays_clear_preserves_armed_and_disarm_clears_state() {
        let mut off = LayerReplays::new(false);
        assert!(!off.armed());
        off.clear();
        assert!(!off.armed());

        let mut on = LayerReplays::new(true);
        assert!(on.armed());
        on.clear();
        assert!(on.armed());
        on.disarm();
        assert!(!on.armed());
    }

    #[test]
    fn flash_next_trunk_graph_switch_defaults_off_enables_and_rolls_back() {
        use std::ffi::OsStr;
        assert!(!crate::env_switch::eval_scoped_switch(
            "FIFI_FLASH_NEXT_TRUNK_GRAPH",
            None,
            false
        ));
        for on in ["1", "true", "on"] {
            assert!(
                crate::env_switch::eval_scoped_switch(
                    "FIFI_FLASH_NEXT_TRUNK_GRAPH",
                    Some(OsStr::new(on)),
                    false
                ),
                "{on} should enable"
            );
        }
        for off in ["0", "false", "off", "no", "yes", "invalid"] {
            assert!(
                !crate::env_switch::eval_scoped_switch(
                    "FIFI_FLASH_NEXT_TRUNK_GRAPH",
                    Some(OsStr::new(off)),
                    false
                ),
                "{off} should stay off / roll back"
            );
        }
    }

    #[cfg(feature = "native-cuda")]
    #[test]
    fn trunk_graph_set_switch_clear_and_disarm_preserve_invariants() {
        use std::ffi::OsStr;
        assert!(!crate::env_switch::eval_scoped_switch(
            TrunkGraphSet::ENV_SWITCH,
            None,
            false
        ));
        for on in ["1", "true", "on"] {
            assert!(crate::env_switch::eval_scoped_switch(
                TrunkGraphSet::ENV_SWITCH,
                Some(OsStr::new(on)),
                false
            ));
        }
        for off in ["0", "false", "off", "no", "yes", "invalid"] {
            assert!(!crate::env_switch::eval_scoped_switch(
                TrunkGraphSet::ENV_SWITCH,
                Some(OsStr::new(off)),
                false
            ));
        }

        let mut set = TrunkGraphSet::new(true);
        assert!(set.armed());
        assert!(!set.is_recorded(0));
        set.clear();
        assert!(set.armed());
        set.disarm();
        assert!(!set.armed());
    }

    #[cfg(feature = "native-cuda")]
    #[test]
    fn step_replay_warms_iq_expert_tables_before_first_capture() {
        use crate::kernels::cuda::device_present;
        use crate::kernels::cuda::resident::matvec_expert::{ExpertKernel, ExpertMatvecCall};
        use crate::kernels::cuda::resident::matvec_q::QuantType;
        use crate::kernels::cuda::resident::quantize_q8_1::q8_1_bytes;
        use crate::kernels::cuda::testkit;

        if !device_present("step_replay_warms_iq_expert_tables_before_first_capture") {
            return;
        }
        let ctx = CudaContext::new().expect("cuda context");
        let stream = ctx.stream().expect("cuda stream");
        let (k, rows, n_expert, n_used) = (256_usize, 16_usize, 4_usize, 2_usize);
        let ty = QuantType::Iq3Xxs;
        let w_bytes = ty.weight_bytes(rows * n_expert, k).expect("w_bytes");
        let expert_bytes = ty.weight_bytes(rows, k).expect("expert_bytes");
        let x_bytes = q8_1_bytes(k, 1).expect("x_bytes");
        let y_bytes = n_used * rows * 4;
        // Distinct per-expert fill bytes (finite positive f16 scales 0x3838..0x3B3B) so rewriting
        // `ids` before graph replay catches any baked expert pointer.
        let mut w_host = Vec::with_capacity(w_bytes);
        for e in 0..n_expert {
            w_host.extend(std::iter::repeat_n(0x38_u8 + e as u8, expert_bytes));
        }
        let w = ctx.upload(&w_host).expect("upload w");
        let x = testkit::upload_filled(&ctx, 0x11, x_bytes);
        let ids_init: Vec<u8> = [0_i32, 1_i32]
            .iter()
            .flat_map(|id| id.to_le_bytes())
            .collect();
        let ids = ctx.upload(&ids_init).expect("upload ids");
        let cap_y = testkit::upload_filled(&ctx, 0xAA, y_bytes);
        let eager_y = testkit::upload_filled(&ctx, 0x55, y_bytes);

        let mut replay: Replay<()> = Replay::default();
        // Cold pass skips matvec_expert (simulates a cold expert bank miss). Relies on default
        // `CUDA_MODULE_LOADING=EAGER` (set by `smoke.cu` before `main`, overwrite=0) so module
        // load does not trigger during capture; under `LAZY`, callers must warm kernels first.
        let ((), replayed_cold) = replay
            .run_with_holds_hooked(&ctx, &stream, Vec::new(), || {}, || Ok(()))
            .expect("cold pass");
        assert!(!replayed_cold);

        // Warm pass captures IQ3_XXS InHouse on a fresh context without prior matvec_expert call.
        let ((), replayed_warm) = replay
            .run_with_holds_hooked(
                &ctx,
                &stream,
                Vec::new(),
                || panic!("capture should not be refused after IQ table warmup"),
                || {
                    ctx.matvec_expert_on(
                        &stream,
                        ExpertMatvecCall {
                            ty,
                            w_stack: w.range(0, w_bytes).expect("w"),
                            ids: ids.range(0, n_used * 4).expect("ids"),
                            x_q8: x.range(0, x_bytes).expect("x"),
                            x_per_slot: false,
                            y: cap_y.range(0, y_bytes).expect("y"),
                            y_slot_stride: rows,
                            k,
                            rows,
                            n_expert,
                            n_used,
                            glu_gate: None,
                        },
                        ExpertKernel::InHouse,
                    )
                },
            )
            .expect("warm capture");
        assert!(!replayed_warm);
        assert!(replay.recorded());
        assert!(!replay.is_refused());

        let ids_rot: Vec<u8> = [3_i32, 2_i32]
            .iter()
            .flat_map(|id| id.to_le_bytes())
            .collect();
        ids.write_at(&stream, 0, &ids_rot).expect("rewrite ids");
        let ((), replayed_hit) = replay
            .run_with_holds_hooked(
                &ctx,
                &stream,
                Vec::new(),
                || panic!("replay should not trigger on_retry"),
                || panic!("recorded replay must skip body"),
            )
            .expect("replay launch");
        assert!(replayed_hit);
        stream.synchronize().expect("drain replay");

        ctx.matvec_expert_on(
            &stream,
            ExpertMatvecCall {
                ty,
                w_stack: w.range(0, w_bytes).expect("w"),
                ids: ids.range(0, n_used * 4).expect("ids"),
                x_q8: x.range(0, x_bytes).expect("x"),
                x_per_slot: false,
                y: eager_y.range(0, y_bytes).expect("y"),
                y_slot_stride: rows,
                k,
                rows,
                n_expert,
                n_used,
                glu_gate: None,
            },
            ExpertKernel::InHouse,
        )
        .expect("eager ref");
        stream.synchronize().expect("drain eager");
        assert_eq!(
            testkit::read_bytes(&ctx, &cap_y, y_bytes),
            testkit::read_bytes(&ctx, &eager_y, y_bytes),
            "recorded IQ3_XXS replay output differed from eager launch"
        );
    }
}
