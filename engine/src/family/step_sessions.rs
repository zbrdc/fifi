//! Model-agnostic multi-sequence session manager for `family::step` executors.
//!
//! Composes four host-side building blocks into one deterministic state machine with zero device
//! locks:
//!
//! - [`StepStateLayout`] and [`CheckpointPlan`] (state geometry and recurrent snapshot cadence)
//! - [`AdmissionPolicy`], [`StepMixPolicy`], and [`select_preemption_victim`] (whole-context
//!   admission, bounded-latency prefill mixing, and grammar-safe preemption)
//! - [`PagedBlockPool`] and [`StateSlotPool`] (reference-counted KV blocks, copy-on-write prefix
//!   forking with [`DeferredUnpin`] fences, and contiguous per-sequence state slots)
//! - Optional [`ElasticArena`] (cold-expert lending on KV pressure, quiet-window reclaim, and
//!   [`GraphCacheKey`] invalidation)

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Instant;

use crate::EngError;
use crate::family::mem::elastic_arena::{ElasticArena, GraphCacheKey, LendReport, ReclaimReport};
use crate::family::sampler::Sampler;
use crate::family::step::layout::{CheckpointPlan, StepStateLayout};
use crate::sched::admission::{
    AdmissionConfig, AdmissionCounters, AdmissionPolicy, AdmissionSnapshot, AdmitVerdict,
    PreemptCandidate, PreemptDecision, StepMixPolicy, select_preemption_victim,
};
use crate::sched::paged_pool::{
    DeferredUnpin, PagedBlockPool, RecurrentCheckpointCost, StateHandle, StateSlotPool,
    StateWriteAction, TailCopy, expand_block_indices,
};

/// Physical KV block identifier inside [`PagedBlockPool`] (nonzero; block `0` is reserved).
pub(crate) type BlockId = u32;

/// Contiguous non-pageable per-sequence state slot identifier inside [`StateSlotPool`].
pub(crate) type StateSlotId = u32;

/// Handle returned when a sequence is admitted or forked into [`StepSessionPool`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct SessionHandle {
    pub(crate) seq_id: u64,
    pub(crate) state_handle: StateHandle,
    pub(crate) state_slot: StateSlotId,
    pub(crate) blocks: Vec<BlockId>,
    pub(crate) prompt_len: usize,
    pub(crate) token_len: usize,
    pub(crate) max_output: usize,
    pub(crate) constrained_output: bool,
    pub(crate) graph_cache_key: GraphCacheKey,
}

/// Outcome of [`StepSessionPool::admit_sequence`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum AdmitOutcome {
    /// The sequence was admitted and its state slot and initial prompt blocks are allocated.
    Admitted {
        handle: SessionHandle,
        lent: Option<LendReport>,
        preempted: Vec<PreemptDecision>,
    },
    /// The request fits engine limits, but capacity could not be freed without violating
    /// constrained-output protection or preemption policy.
    Deferred {
        needed_blocks: usize,
        free_blocks: usize,
        lent: Option<LendReport>,
        preempted: Vec<PreemptDecision>,
        graph_cache_key: GraphCacheKey,
    },
    /// The request can never fit on this engine regardless of current load.
    Rejected { reason: String },
}

/// Output of [`StepSessionPool::fork_prefix`].
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct ForkHandle {
    pub(crate) handle: SessionHandle,
    /// Number of full parent blocks shared via reference-count pinning.
    pub(crate) shared_full_blocks: usize,
    /// Present only when the parent length does not land on a block boundary.
    pub(crate) tail_copy: Option<TailCopy>,
    /// Fence pinning the parent's partial tail block until [`StepSessionPool::complete_fork_copy`]
    /// runs after the async device copy finishes.
    pub(crate) deferred_unpin: Option<DeferredUnpin>,
}

/// Output of [`StepSessionPool::append_decoded_token`] / [`StepSessionPool::append_decoded_token_at`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct AppendStep {
    pub(crate) seq_id: u64,
    pub(crate) state_slot: StateSlotId,
    /// Recurrent state write action (`InPlace` or first-mutation `CopyOnWrite`).
    pub(crate) state_write: StateWriteAction,
    /// Logical token position just written (`token_len - 1`).
    pub(crate) new_pos: usize,
    /// Total sequence length after appending this token.
    pub(crate) token_len: usize,
    /// Newly allocated physical KV block when `new_pos` crossed a block boundary.
    pub(crate) allocated_block: Option<BlockId>,
    /// Expanded physical KV slot indices covering positions `0..token_len`.
    pub(crate) slot_indices: Vec<i32>,
    /// Elastic arena lend performed to satisfy the new block, if any.
    pub(crate) lent: Option<LendReport>,
    /// Unconstrained sessions preempted to satisfy the new block, if any.
    pub(crate) preempted: Vec<PreemptDecision>,
    pub(crate) graph_cache_key: GraphCacheKey,
}

/// Output of [`StepSessionPool::release_sequence`] or [`StepSessionPool::cancel_sequence`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ReleaseReport {
    pub(crate) seq_id: u64,
    pub(crate) state_slot: StateSlotId,
    /// Number of block references released by this sequence.
    pub(crate) released_block_refs: usize,
    /// Whether this release resulted from explicit cancellation.
    pub(crate) cancelled: bool,
    /// Elastic arena reclaim attempt executed after freeing blocks, if an arena is attached.
    pub(crate) reclaimed: Option<ReclaimReport>,
    pub(crate) graph_cache_key: GraphCacheKey,
}

/// Active decode slot descriptor included in [`TickPlan`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct DecodeSlot {
    pub(crate) seq_id: u64,
    pub(crate) state_slot: StateSlotId,
    pub(crate) token_len: usize,
    pub(crate) blocks: Vec<BlockId>,
}

/// Per-tick batch schedule produced by [`StepSessionPool::plan_tick`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct TickPlan {
    /// Prefill rows budgeted for waiting cold prompts this tick (`0` when `cold_seqs` is empty).
    pub(crate) prefill_row_budget: usize,
    /// Live decode sequences mapped to their state slots and block tables.
    pub(crate) active_decode_slots: Vec<DecodeSlot>,
    /// Cold prompt sequence identifiers eligible to consume `prefill_row_budget`.
    pub(crate) cold_seqs: Vec<u64>,
    /// Active graph-capture invalidation key for this tick.
    pub(crate) graph_cache_key: GraphCacheKey,
}

/// Read-only view of one live sequence tracked by [`StepSessionPool`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct SessionSnapshot {
    pub(crate) seq_id: u64,
    pub(crate) state_slot: StateSlotId,
    pub(crate) blocks: Vec<BlockId>,
    pub(crate) prompt_len: usize,
    pub(crate) token_len: usize,
    pub(crate) generated_tokens: usize,
    pub(crate) max_output: usize,
    pub(crate) constrained_output: bool,
}

#[derive(Clone, Debug)]
struct LiveSession {
    seq_id: u64,
    state_handle: StateHandle,
    state_slot: StateSlotId,
    blocks: Vec<BlockId>,
    prompt_len: usize,
    token_len: usize,
    generated_tokens: usize,
    max_output: usize,
    constrained_output: bool,
    swappable: bool,
}

impl LiveSession {
    fn handle(&self, graph_cache_key: GraphCacheKey) -> SessionHandle {
        SessionHandle {
            seq_id: self.seq_id,
            state_handle: self.state_handle,
            state_slot: self.state_slot,
            blocks: self.blocks.clone(),
            prompt_len: self.prompt_len,
            token_len: self.token_len,
            max_output: self.max_output,
            constrained_output: self.constrained_output,
            graph_cache_key,
        }
    }

    fn snapshot(&self) -> SessionSnapshot {
        SessionSnapshot {
            seq_id: self.seq_id,
            state_slot: self.state_slot,
            blocks: self.blocks.clone(),
            prompt_len: self.prompt_len,
            token_len: self.token_len,
            generated_tokens: self.generated_tokens,
            max_output: self.max_output,
            constrained_output: self.constrained_output,
        }
    }
}

/// Unified host-side multi-sequence session manager for all `family::step` models.
pub(crate) struct StepSessionPool {
    layout: StepStateLayout,
    checkpoint_plan: CheckpointPlan,
    admission: AdmissionPolicy,
    counters: Arc<AdmissionCounters>,
    block_size: usize,
    max_seqs: usize,
    allow_preempt: bool,
    allow_swap: bool,
    pool: PagedBlockPool,
    state_slots: StateSlotPool,
    elastic_arena: Option<ElasticArena>,
    sessions: BTreeMap<u64, LiveSession>,
}

impl StepSessionPool {
    /// Validates `layout` and startup admission capacity, then allocates the paged KV block pool
    /// and non-pageable per-sequence state-slot pool.
    pub(crate) fn new(
        layout: StepStateLayout,
        admission_cfg: AdmissionConfig,
        block_size: usize,
        total_blocks: usize,
        max_seqs: usize,
        elastic_arena: Option<ElasticArena>,
    ) -> Result<Self, EngError> {
        layout.verify_layout()?;
        if block_size == 0 {
            return Err(EngError::BadRequest(
                "step session pool: block_size must be at least 1".to_owned(),
            ));
        }
        if admission_cfg.block_size != block_size {
            return Err(EngError::BadRequest(format!(
                "step session pool: block_size ({block_size}) disagrees with admission config ({})",
                admission_cfg.block_size
            )));
        }
        if max_seqs == 0 {
            return Err(EngError::BadRequest(
                "step session pool: max_seqs must be at least 1".to_owned(),
            ));
        }

        // Validate whole-context startup capacity (graph-pool headroom and max-context fraction).
        let admission = AdmissionPolicy::from_config(admission_cfg)?;
        let pool = PagedBlockPool::new(total_blocks)?;
        if pool.usable_blocks() == 0 {
            return Err(EngError::MemoryPlan(
                "step session pool: total_blocks must leave at least 1 usable KV block".to_owned(),
            ));
        }
        if pool.usable_blocks() < admission.max_single_request_blocks() {
            return Err(EngError::MemoryPlan(format!(
                "step session pool: usable blocks ({}) are below admission single-request cap ({})",
                pool.usable_blocks(),
                admission.max_single_request_blocks()
            )));
        }

        let state_slots = StateSlotPool::for_max_seqs(max_seqs)?;
        let default_state_interval = usize::from(layout.has_recurrent());
        let checkpoint_plan =
            CheckpointPlan::for_layout(&layout, block_size, default_state_interval, None)?;

        let allow_swap = !layout.has_recurrent();

        Ok(Self {
            layout,
            checkpoint_plan,
            admission,
            counters: Arc::new(AdmissionCounters::default()),
            block_size,
            max_seqs,
            allow_preempt: true,
            allow_swap,
            pool,
            state_slots,
            elastic_arena,
            sessions: BTreeMap::new(),
        })
    }

    /// Attaches a shared [`AdmissionCounters`] instance so admission verdicts and preemptions
    /// increment the engine's live `/metrics` counters directly.
    pub(crate) fn with_counters(mut self, counters: Arc<AdmissionCounters>) -> Self {
        self.counters = counters;
        self
    }

    /// Borrows the shared [`AdmissionCounters`] backing this session pool.
    pub(crate) fn shared_counters(&self) -> &Arc<AdmissionCounters> {
        &self.counters
    }

    /// Replaces the default [`CheckpointPlan`] after validating that its `kv_block_tokens` matches
    /// this pool's `block_size` and its recurrence flag matches the layout.
    pub(crate) fn set_checkpoint_plan(&mut self, plan: CheckpointPlan) -> Result<(), EngError> {
        if plan.kv_block_tokens != self.block_size {
            return Err(EngError::BadRequest(format!(
                "step session pool: checkpoint kv_block_tokens ({}) != pool block_size ({})",
                plan.kv_block_tokens, self.block_size
            )));
        }
        if plan.has_recurrent != self.layout.has_recurrent() {
            return Err(EngError::BadRequest(
                "step session pool: checkpoint plan recurrence flag disagrees with layout"
                    .to_owned(),
            ));
        }
        self.checkpoint_plan = plan;
        Ok(())
    }

    /// Configures whether memory pressure may preempt unconstrained sessions and whether
    /// swappable sessions choose [`crate::sched::admission::PreemptAction::Swap`].
    pub(crate) fn set_preemption_policy(&mut self, allow_preempt: bool, allow_swap: bool) {
        self.allow_preempt = allow_preempt;
        self.allow_swap = allow_swap;
    }

    pub(crate) fn layout(&self) -> &StepStateLayout {
        &self.layout
    }

    pub(crate) const fn checkpoint_plan(&self) -> CheckpointPlan {
        self.checkpoint_plan
    }

    pub(crate) const fn admission_policy(&self) -> &AdmissionPolicy {
        &self.admission
    }

    pub(crate) fn counters(&self) -> AdmissionSnapshot {
        self.counters.snapshot()
    }

    pub(crate) const fn block_size(&self) -> usize {
        self.block_size
    }

    pub(crate) const fn max_seqs(&self) -> usize {
        self.max_seqs
    }

    pub(crate) fn block_pool(&self) -> &PagedBlockPool {
        &self.pool
    }

    pub(crate) fn state_slot_pool(&self) -> &StateSlotPool {
        &self.state_slots
    }

    pub(crate) fn elastic_arena(&self) -> Option<&ElasticArena> {
        self.elastic_arena.as_ref()
    }

    pub(crate) fn active_session_count(&self) -> usize {
        self.sessions.len()
    }

    pub(crate) fn session(&self, seq_id: u64) -> Option<SessionSnapshot> {
        self.sessions.get(&seq_id).map(LiveSession::snapshot)
    }

    /// Current graph-capture invalidation key derived from the attached [`ElasticArena`], or
    /// generation `0` when no arena is attached.
    pub(crate) fn graph_cache_key(&self) -> GraphCacheKey {
        self.elastic_arena.as_ref().map_or(
            GraphCacheKey {
                any_lent: false,
                lent_generation: 0,
            },
            ElasticArena::graph_cache_key,
        )
    }

    /// Maximum usable KV blocks currently exposed below the elastic arena boundary (or the full
    /// usable block pool when no arena is attached).
    pub(crate) fn active_kv_limit(&self) -> usize {
        match &self.elastic_arena {
            Some(arena) => {
                let arena_pages = usize::try_from(arena.kv_capacity_pages()).unwrap_or(usize::MAX);
                self.pool.usable_blocks().min(arena_pages)
            }
            None => self.pool.usable_blocks(),
        }
    }

    /// Currently free KV blocks inside [`Self::active_kv_limit`].
    pub(crate) fn effective_free_blocks(&self) -> usize {
        self.active_kv_limit()
            .saturating_sub(self.pool.in_use_blocks())
            .min(self.pool.available_blocks())
    }

    /// Evaluates whole-context admission for `seq_id`.
    ///
    /// On `AdmitVerdict::Later`:
    /// 1. If an [`ElasticArena`] is attached, attempts [`ElasticArena::lend_for_kv`] to expose the
    ///    block shortfall and retries admission.
    /// 2. If still short (or at `max_seqs` / state-slot exhaustion) and preemption is enabled,
    ///    preempts unconstrained victims via [`select_preemption_victim`] — strictly excluding any
    ///    session with `constrained_output == true`.
    ///
    /// On `AdmitVerdict::Ok`, acquires a [`StateSlotId`] and allocates the initial prompt blocks.
    pub(crate) fn admit_sequence(
        &mut self,
        seq_id: u64,
        prompt_len: usize,
        max_output: usize,
        constrained_output: bool,
        now: Instant,
    ) -> Result<AdmitOutcome, EngError> {
        if self.sessions.contains_key(&seq_id) {
            return Err(EngError::BadRequest(format!(
                "step session pool: sequence {seq_id} is already active"
            )));
        }

        let mut lent: Option<LendReport> = None;
        let mut preempted: Vec<PreemptDecision> = Vec::new();

        // Step 1: evaluate whole-context admission against currently exposed free blocks.
        let mut verdict =
            self.admission
                .evaluate(prompt_len, max_output, self.effective_free_blocks());

        if let AdmitVerdict::Never { reason } = verdict {
            self.counters.record_rejected();
            return Ok(AdmitOutcome::Rejected { reason });
        }

        // Step 2: if short on KV blocks, try lending cold experts from the elastic arena first.
        if let AdmitVerdict::Later {
            needed_blocks,
            free_blocks,
        } = verdict
        {
            let deficit = needed_blocks.saturating_sub(free_blocks);
            if let Some(report) = self.try_elastic_lend(deficit, now) {
                lent = Some(report);
                verdict =
                    self.admission
                        .evaluate(prompt_len, max_output, self.effective_free_blocks());
            }
        }

        // Step 3: if still short on KV blocks, try preempting unconstrained victims.
        if let AdmitVerdict::Later { needed_blocks, .. } = verdict
            && self.allow_preempt
            && self.can_satisfy_blocks_via_preemption(needed_blocks, None)
        {
            let victims = self.preempt_for_room(needed_blocks, None)?;
            preempted.extend(victims);
            verdict = self
                .admission
                .evaluate(prompt_len, max_output, self.effective_free_blocks());
        }

        if let AdmitVerdict::Later {
            needed_blocks,
            free_blocks,
        } = verdict
        {
            self.counters.record_deferred();
            return Ok(AdmitOutcome::Deferred {
                needed_blocks,
                free_blocks,
                lent,
                preempted,
                graph_cache_key: self.graph_cache_key(),
            });
        }

        // Step 4: ensure a sequence slot and state slot are available (preempting an unconstrained
        // victim if at concurrency limit).
        if (self.sessions.len() >= self.max_seqs || self.state_slots.available() == 0)
            && self.allow_preempt
            && let Some(victim) = self.preempt_one_victim(None)?
        {
            preempted.push(victim);
        }

        if self.sessions.len() >= self.max_seqs || self.state_slots.available() == 0 {
            self.counters.record_deferred();
            return Ok(AdmitOutcome::Deferred {
                needed_blocks: self.admission.blocks_for_tokens(prompt_len + max_output),
                free_blocks: self.effective_free_blocks(),
                lent,
                preempted,
                graph_cache_key: self.graph_cache_key(),
            });
        }

        // Step 5: atomically acquire state handle + initial prompt blocks.
        let prompt_blocks = self.admission.blocks_for_tokens(prompt_len);
        let state_handle = self.state_slots.acquire_handle()?;
        let state_slot = self.state_slots.physical_slot(state_handle)?;
        let blocks = match self.pool.allocate(prompt_blocks) {
            Ok(blocks) => blocks,
            Err(err) => {
                let _ = self.state_slots.release_handle(state_handle);
                return Err(err);
            }
        };

        let session = LiveSession {
            seq_id,
            state_handle,
            state_slot,
            blocks,
            prompt_len,
            token_len: prompt_len,
            generated_tokens: 0,
            max_output,
            constrained_output,
            swappable: self.allow_swap,
        };
        let handle = session.handle(self.graph_cache_key());
        self.sessions.insert(seq_id, session);
        self.counters.record_admitted();

        Ok(AdmitOutcome::Admitted {
            handle,
            lent,
            preempted,
        })
    }

    /// Copy-on-write forks `parent_seq_id`'s KV prefix into a fresh sequence `child_seq_id`.
    ///
    /// Full parent blocks are shared via reference-count pinning; any partial tail block receives
    /// a newly allocated block plus a [`DeferredUnpin`] fence pinning the parent tail until
    /// [`Self::complete_fork_copy`] runs. A fresh [`StateSlotId`] is acquired for the child.
    pub(crate) fn fork_prefix(
        &mut self,
        parent_seq_id: u64,
        child_seq_id: u64,
        max_output: usize,
        constrained_output: bool,
    ) -> Result<ForkHandle, EngError> {
        self.fork_prefix_impl(
            parent_seq_id,
            child_seq_id,
            max_output,
            constrained_output,
            false,
        )
    }

    /// Zero-copy $O(1)$ Copy-on-Write fork of both `parent_seq_id`'s KV prefix and its recurrent
    /// [`StateHandle`]. The child aliases the parent's physical recurrent slot (`ref_count += 1`)
    /// until the first mutating token step allocates a private physical slot via `CopyOnWrite`.
    pub(crate) fn fork_prefix_cow(
        &mut self,
        parent_seq_id: u64,
        child_seq_id: u64,
        max_output: usize,
        constrained_output: bool,
    ) -> Result<ForkHandle, EngError> {
        self.fork_prefix_impl(
            parent_seq_id,
            child_seq_id,
            max_output,
            constrained_output,
            true,
        )
    }

    fn fork_prefix_impl(
        &mut self,
        parent_seq_id: u64,
        child_seq_id: u64,
        max_output: usize,
        constrained_output: bool,
        cow_recurrent: bool,
    ) -> Result<ForkHandle, EngError> {
        if self.sessions.contains_key(&child_seq_id) {
            return Err(EngError::BadRequest(format!(
                "step session pool: child sequence {child_seq_id} is already active"
            )));
        }
        let Some(parent) = self.sessions.get(&parent_seq_id) else {
            return Err(EngError::BadRequest(format!(
                "step session pool: parent sequence {parent_seq_id} is not active"
            )));
        };
        let parent_len = parent.token_len;
        let parent_blocks = parent.blocks.clone();
        let parent_state_handle = parent.state_handle;

        // Check static context limits against AdmissionPolicy (allowing shared blocks).
        match self
            .admission
            .evaluate(parent_len, max_output, self.admission.usable_blocks())
        {
            AdmitVerdict::Never { reason } => {
                return Err(EngError::ContextLimit(format!(
                    "step session pool: forked sequence {child_seq_id} refused: {reason}"
                )));
            }
            AdmitVerdict::Ok | AdmitVerdict::Later { .. } => {}
        }

        if self.sessions.len() >= self.max_seqs {
            return Err(EngError::MemoryPlan(format!(
                "step session pool: max_seqs ({}) reached; cannot fork {child_seq_id}",
                self.max_seqs
            )));
        }

        let needs_tail_block = !parent_len.is_multiple_of(self.block_size);
        if needs_tail_block && self.effective_free_blocks() == 0 {
            return Err(EngError::MemoryPlan(
                "step session pool: no free KV block available for forked partial tail".to_owned(),
            ));
        }

        let state_handle = if cow_recurrent {
            self.state_slots.fork_handle(parent_state_handle)?
        } else {
            self.state_slots.acquire_handle()?
        };
        let state_slot = self.state_slots.physical_slot(state_handle)?;
        let fork = match self
            .pool
            .fork_sequence(&parent_blocks, parent_len, self.block_size)
        {
            Ok(fork) => fork,
            Err(err) => {
                let _ = self.state_slots.release_handle(state_handle);
                return Err(err);
            }
        };

        let session = LiveSession {
            seq_id: child_seq_id,
            state_handle,
            state_slot,
            blocks: fork.child_blocks,
            prompt_len: parent_len,
            token_len: parent_len,
            generated_tokens: 0,
            max_output,
            constrained_output,
            swappable: self.allow_swap,
        };
        let handle = session.handle(self.graph_cache_key());
        self.sessions.insert(child_seq_id, session);
        self.counters.record_admitted();

        Ok(ForkHandle {
            handle,
            shared_full_blocks: fork.shared_full_blocks,
            tail_copy: fork.tail_copy,
            deferred_unpin: fork.deferred_unpin,
        })
    }

    /// Pins an immutable recurrent checkpoint over `seq_id`'s current state slot in $O(1)$.
    pub(crate) fn pin_session_checkpoint(
        &mut self,
        seq_id: u64,
        cost: RecurrentCheckpointCost,
        pinned: bool,
    ) -> Result<StateHandle, EngError> {
        let Some(session) = self.sessions.get(&seq_id) else {
            return Err(EngError::BadRequest(format!(
                "step session pool: sequence {seq_id} is not active"
            )));
        };
        self.state_slots
            .pin_checkpoint(session.state_handle, cost, pinned)
    }

    /// Rolls `seq_id`'s recurrent state slot back to `checkpoint` in $O(1)$, releasing any dirty
    /// diverged state slot.
    pub(crate) fn rollback_session_to_checkpoint(
        &mut self,
        seq_id: u64,
        checkpoint: StateHandle,
    ) -> Result<StateSlotId, EngError> {
        let state_handle = self
            .sessions
            .get(&seq_id)
            .ok_or_else(|| {
                EngError::BadRequest(format!(
                    "step session pool: sequence {seq_id} is not active"
                ))
            })?
            .state_handle;
        let slot = self.state_slots.rollback_to(state_handle, checkpoint)?;
        if let Some(session) = self.sessions.get_mut(&seq_id) {
            session.state_slot = slot;
        }
        Ok(slot)
    }

    /// Commits `seq_id`'s speculative recurrent branch past `checkpoint`, releasing `checkpoint`.
    pub(crate) fn commit_session_checkpoint(
        &mut self,
        seq_id: u64,
        checkpoint: StateHandle,
    ) -> Result<StateSlotId, EngError> {
        let state_handle = self
            .sessions
            .get(&seq_id)
            .ok_or_else(|| {
                EngError::BadRequest(format!(
                    "step session pool: sequence {seq_id} is not active"
                ))
            })?
            .state_handle;
        let slot = self.state_slots.commit_branch(state_handle, checkpoint)?;
        if let Some(session) = self.sessions.get_mut(&seq_id) {
            session.state_slot = slot;
        }
        Ok(slot)
    }

    /// Completes a [`DeferredUnpin`] fence after the async partial-tail copy finishes, releasing
    /// the pinned parent tail block so it may be recycled once no sequence references it.
    pub(crate) fn complete_fork_copy(
        &mut self,
        unpin_token: DeferredUnpin,
    ) -> Result<usize, EngError> {
        self.pool.complete_deferred_unpin(unpin_token)
    }

    /// Advances `seq_id` by one decoded token using the current wall clock for elastic lending.
    pub(crate) fn append_decoded_token(&mut self, seq_id: u64) -> Result<AppendStep, EngError> {
        self.append_decoded_token_at(seq_id, Instant::now())
    }

    /// Advances `seq_id` by one decoded token with an injected timestamp `now` for deterministic
    /// elastic arena transitions.
    ///
    /// Allocates a new KV block on demand at block boundaries (requesting an elastic arena lend
    /// and/or unconstrained victim preemption if the active KV region is full) and returns the
    /// expanded physical KV slot indices for the sequence.
    pub(crate) fn append_decoded_token_at(
        &mut self,
        seq_id: u64,
        now: Instant,
    ) -> Result<AppendStep, EngError> {
        let (new_pos, current_blocks, max_allowed, state_handle) = {
            let Some(session) = self.sessions.get(&seq_id) else {
                return Err(EngError::BadRequest(format!(
                    "step session pool: sequence {seq_id} is not active"
                )));
            };
            let max_allowed = session.prompt_len.saturating_add(session.max_output);
            (
                session.token_len,
                session.blocks.len(),
                max_allowed,
                session.state_handle,
            )
        };

        if new_pos >= max_allowed {
            return Err(EngError::ContextLimit(format!(
                "step session pool: sequence {seq_id} reached its output ceiling ({max_allowed} tokens)"
            )));
        }

        let needed_logical_block = new_pos / self.block_size;
        let mut allocated_block: Option<BlockId> = None;
        let mut lent: Option<LendReport> = None;
        let mut preempted: Vec<PreemptDecision> = Vec::new();

        // Ensure a private recurrent state slot via Copy-on-Write BEFORE mutating KV blocks.
        let state_write = match self.state_slots.prepare_write(state_handle) {
            Ok(action) => action,
            Err(EngError::MemoryPlan(_)) if self.allow_preempt => {
                if let Some(victim) = self.preempt_one_victim(Some(seq_id))? {
                    preempted.push(victim);
                }
                self.state_slots.prepare_write(state_handle)?
            }
            Err(err) => return Err(err),
        };
        let next_state_slot = match state_write {
            StateWriteAction::InPlace { slot_id }
            | StateWriteAction::CopyOnWrite {
                dst_slot: slot_id, ..
            } => slot_id,
        };

        if needed_logical_block >= current_blocks {
            // Need one additional KV block for this boundary crossing.
            if self.effective_free_blocks() == 0
                && let Some(report) = self.try_elastic_lend(1, now)
            {
                lent = Some(report);
            }
            if self.effective_free_blocks() == 0 && self.allow_preempt {
                let victims = self.preempt_for_room(1, Some(seq_id))?;
                preempted.extend(victims);
            }
            if self.effective_free_blocks() == 0 {
                return Err(EngError::MemoryPlan(format!(
                    "step session pool: no free KV block for sequence {seq_id} at position {new_pos}"
                )));
            }
            let block = self.pool.allocate(1)?[0];
            allocated_block = Some(block);
        }

        let session = self
            .sessions
            .get_mut(&seq_id)
            .expect("session verified active above and excluded from preemption");
        session.state_slot = next_state_slot;
        if let Some(block) = allocated_block {
            session.blocks.push(block);
        }
        session.token_len += 1;
        session.generated_tokens += 1;

        let token_len = session.token_len;
        let state_slot = session.state_slot;
        let slot_indices = expand_block_indices(&session.blocks, 0, token_len, self.block_size)?;

        Ok(AppendStep {
            seq_id,
            state_slot,
            state_write,
            new_pos,
            token_len,
            allocated_block,
            slot_indices,
            lent,
            preempted,
            graph_cache_key: self.graph_cache_key(),
        })
    }

    /// Releases a finished sequence using the current wall clock for elastic reclaim checks.
    pub(crate) fn release_sequence(&mut self, seq_id: u64) -> Result<ReleaseReport, EngError> {
        self.release_sequence_at(seq_id, Instant::now())
    }

    /// Releases a finished sequence with an injected timestamp `now`, triggering
    /// [`ElasticArena::try_reclaim`] when the quiet window has elapsed.
    pub(crate) fn release_sequence_at(
        &mut self,
        seq_id: u64,
        now: Instant,
    ) -> Result<ReleaseReport, EngError> {
        self.teardown_sequence(seq_id, false, now)
    }

    /// Cancels an active sequence using the current wall clock, releasing all blocks and its state
    /// slot cleanly with zero leaks.
    pub(crate) fn cancel_sequence(&mut self, seq_id: u64) -> Result<ReleaseReport, EngError> {
        self.cancel_sequence_at(seq_id, Instant::now())
    }

    /// Cancels an active sequence with an injected timestamp `now`, releasing all blocks and its
    /// state slot cleanly and attempting elastic reclaim.
    pub(crate) fn cancel_sequence_at(
        &mut self,
        seq_id: u64,
        now: Instant,
    ) -> Result<ReleaseReport, EngError> {
        self.teardown_sequence(seq_id, true, now)
    }

    /// Attempts to reclaim dynamically lent expert slots from an attached [`ElasticArena`] using
    /// the highest live physical KV block index as the active KV high-water mark.
    pub(crate) fn try_reclaim_elastic(&mut self, now: Instant) -> Option<ReclaimReport> {
        let used_pages = self.highest_live_block() as u64;
        self.elastic_arena
            .as_mut()
            .map(|arena| arena.try_reclaim(used_pages, now))
    }

    /// Plans one scheduler tick given the active decode sequences, waiting cold prompt sequences,
    /// and [`StepMixPolicy`].
    pub(crate) fn plan_tick(
        &self,
        active_decode_seqs: &[u64],
        cold_seqs: &[u64],
        step_mix: StepMixPolicy,
    ) -> Result<TickPlan, EngError> {
        let mut active_decode_slots = Vec::with_capacity(active_decode_seqs.len());
        for &seq_id in active_decode_seqs {
            let Some(session) = self.sessions.get(&seq_id) else {
                return Err(EngError::BadRequest(format!(
                    "step session pool: plan_tick decode sequence {seq_id} is not active"
                )));
            };
            active_decode_slots.push(DecodeSlot {
                seq_id: session.seq_id,
                state_slot: session.state_slot,
                token_len: session.token_len,
                blocks: session.blocks.clone(),
            });
        }
        let prefill_row_budget = if cold_seqs.is_empty() {
            0
        } else {
            step_mix.prefill_row_budget(active_decode_slots.len())
        };
        Ok(TickPlan {
            prefill_row_budget,
            active_decode_slots,
            cold_seqs: cold_seqs.to_vec(),
            graph_cache_key: self.graph_cache_key(),
        })
    }

    /// Expands `[start_pos, start_pos + len)` of a live sequence into physical KV slot indices.
    pub(crate) fn expand_sequence_indices(
        &self,
        seq_id: u64,
        start_pos: usize,
        len: usize,
    ) -> Result<Vec<i32>, EngError> {
        let Some(session) = self.sessions.get(&seq_id) else {
            return Err(EngError::BadRequest(format!(
                "step session pool: sequence {seq_id} is not active"
            )));
        };
        expand_block_indices(&session.blocks, start_pos, len, self.block_size)
    }

    /// Verifies that no active sessions, block references, pending unpin fences, or state slots
    /// remain leaked.
    pub(crate) fn assert_clean_idle(&self) -> Result<(), EngError> {
        if !self.sessions.is_empty() {
            return Err(EngError::MemoryPlan(format!(
                "step session pool: {} active sessions still held",
                self.sessions.len()
            )));
        }
        if self.pool.pending_unpins() != 0 {
            return Err(EngError::MemoryPlan(format!(
                "step session pool: {} pending deferred unpins remain",
                self.pool.pending_unpins()
            )));
        }
        if self.pool.available_blocks() != self.pool.usable_blocks() {
            return Err(EngError::MemoryPlan(format!(
                "step session pool: block leak detected ({} available of {} usable)",
                self.pool.available_blocks(),
                self.pool.usable_blocks()
            )));
        }
        self.state_slots.assert_no_leaks()
    }

    fn teardown_sequence(
        &mut self,
        seq_id: u64,
        cancelled: bool,
        now: Instant,
    ) -> Result<ReleaseReport, EngError> {
        let Some(session) = self.sessions.remove(&seq_id) else {
            return Err(EngError::BadRequest(format!(
                "step session pool: sequence {seq_id} is not active"
            )));
        };
        let released_block_refs = session.blocks.len();
        self.pool.release_all(&session.blocks)?;
        let _ = self.state_slots.release_handle(session.state_handle)?;
        let reclaimed = self.try_reclaim_elastic(now);
        Ok(ReleaseReport {
            seq_id,
            state_slot: session.state_slot,
            released_block_refs,
            cancelled,
            reclaimed,
            graph_cache_key: self.graph_cache_key(),
        })
    }

    fn try_elastic_lend(&mut self, deficit: usize, now: Instant) -> Option<LendReport> {
        let max_pool_headroom = self
            .pool
            .usable_blocks()
            .saturating_sub(self.active_kv_limit());
        if deficit == 0 || max_pool_headroom == 0 {
            return None;
        }
        let arena = self.elastic_arena.as_mut()?;
        let max_arena_pages = arena.arena_bytes() / arena.config().page_bytes;
        let max_arena_additional = max_arena_pages.saturating_sub(arena.kv_capacity_pages());
        // Lend up to whatever remaining elastic headroom exists so partial elastic relief still
        // combines with preemption when total shortfall exceeds remaining GPU experts.
        let request_pages = (deficit as u64)
            .min(max_pool_headroom as u64)
            .min(max_arena_additional);
        if request_pages == 0 {
            return None;
        }
        let report = arena.lend_for_kv(request_pages, now).ok()?;
        if report.moved_experts.is_empty() {
            None
        } else {
            Some(report)
        }
    }

    fn preempt_candidates(&self, exclude_seq_id: Option<u64>) -> Vec<PreemptCandidate> {
        self.sessions
            .values()
            .filter(|s| Some(s.seq_id) != exclude_seq_id)
            .map(|s| {
                // Count blocks whose refcount is 1 (immediately freed by releasing this session).
                let unique_blocks = s
                    .blocks
                    .iter()
                    .filter(|&&b| self.pool.refcount(b) == Some(1))
                    .count();
                PreemptCandidate {
                    seq_id: s.seq_id,
                    generated_tokens: s.generated_tokens,
                    held_blocks: unique_blocks,
                    constrained_output: s.constrained_output,
                    swappable: s.swappable,
                }
            })
            .collect()
    }

    /// Checks whether evicting unconstrained sessions can free at least `needed_blocks` without
    /// touching any `constrained_output` session or `exclude_seq_id`.
    fn can_satisfy_blocks_via_preemption(
        &self,
        needed_blocks: usize,
        exclude_seq_id: Option<u64>,
    ) -> bool {
        if self.effective_free_blocks() >= needed_blocks {
            return true;
        }
        // Compute blocks locked by constrained sessions, excluded session, or pending unpins.
        let mut freed_if_all_unconstrained_evicted = 0usize;
        let mut unconstrained_counts: BTreeMap<BlockId, u32> = BTreeMap::new();
        for session in self.sessions.values() {
            if session.constrained_output || Some(session.seq_id) == exclude_seq_id {
                continue;
            }
            for &b in &session.blocks {
                *unconstrained_counts.entry(b).or_insert(0) += 1;
            }
        }
        for (block, dropped_refs) in unconstrained_counts {
            if self.pool.refcount(block) == Some(dropped_refs) {
                freed_if_all_unconstrained_evicted += 1;
            }
        }
        self.effective_free_blocks()
            .saturating_add(freed_if_all_unconstrained_evicted)
            >= needed_blocks
    }

    /// Preempts unconstrained victims in [`select_preemption_victim`] order until at least
    /// `needed_blocks` are free or no eligible victim remains.
    fn preempt_for_room(
        &mut self,
        needed_blocks: usize,
        exclude_seq_id: Option<u64>,
    ) -> Result<Vec<PreemptDecision>, EngError> {
        let mut evicted = Vec::new();
        while self.effective_free_blocks() < needed_blocks {
            let Some(decision) = self.preempt_one_victim(exclude_seq_id)? else {
                break;
            };
            evicted.push(decision);
        }
        Ok(evicted)
    }

    fn preempt_one_victim(
        &mut self,
        exclude_seq_id: Option<u64>,
    ) -> Result<Option<PreemptDecision>, EngError> {
        let candidates = self.preempt_candidates(exclude_seq_id);
        let Some(decision) = select_preemption_victim(&candidates, self.allow_swap) else {
            return Ok(None);
        };
        let victim = self
            .sessions
            .remove(&decision.seq_id)
            .expect("selected victim must be active");
        self.pool.release_all(&victim.blocks)?;
        let _ = self.state_slots.release_handle(victim.state_handle)?;
        self.counters.record_preempted(decision.action);
        Ok(Some(decision))
    }

    fn highest_live_block(&self) -> usize {
        if self.pool.in_use_blocks() == 0 {
            return 0;
        }
        for block in (1..self.pool.total_blocks()).rev() {
            if self.pool.refcount(block as u32).unwrap_or(0) > 0 {
                return block;
            }
        }
        0
    }
}

/// Shared serving coordinator wrapping [`StepSessionPool`] and an [`Arc<AdmissionCounters>`]
/// so admission verdicts, grammar-protected deferrals, and preemptions flow directly into
/// Prometheus `/metrics` with consistent counter accounting and clean idle reclamation.
pub(crate) struct StepBatchCoordinator {
    pool: StepSessionPool,
    counters: Arc<AdmissionCounters>,
    step_mix: StepMixPolicy,
}

impl StepBatchCoordinator {
    /// Creates a coordinator over `pool` that records every admission verdict and preemption
    /// into `counters`, using `step_mix` to budget mixed decode/prefill ticks.
    pub(crate) fn new(
        pool: StepSessionPool,
        counters: Arc<AdmissionCounters>,
        step_mix: StepMixPolicy,
    ) -> Self {
        let pool = pool.with_counters(Arc::clone(&counters));
        Self {
            pool,
            counters,
            step_mix,
        }
    }

    pub(crate) fn counters(&self) -> &Arc<AdmissionCounters> {
        &self.counters
    }

    pub(crate) fn counters_snapshot(&self) -> AdmissionSnapshot {
        self.counters.snapshot()
    }

    pub(crate) fn pool(&self) -> &StepSessionPool {
        &self.pool
    }

    pub(crate) fn pool_mut(&mut self) -> &mut StepSessionPool {
        &mut self.pool
    }

    pub(crate) const fn step_mix(&self) -> StepMixPolicy {
        self.step_mix
    }

    pub(crate) fn set_step_mix(&mut self, step_mix: StepMixPolicy) {
        self.step_mix = step_mix;
    }

    /// Evaluates whole-context admission for `seq_id`, protecting grammar-constrained sessions
    /// (`constrained_output == true`) from preemption and updating [`AdmissionCounters`].
    pub(crate) fn admit_sequence(
        &mut self,
        seq_id: u64,
        prompt_len: usize,
        max_output: usize,
        constrained_output: bool,
        now: Instant,
    ) -> Result<AdmitOutcome, EngError> {
        self.pool
            .admit_sequence(seq_id, prompt_len, max_output, constrained_output, now)
    }

    /// Evaluates whole-context admission using `sampler.is_constrained()` to automatically
    /// protect grammar-constrained requests from preemption.
    pub(crate) fn admit_for_sampler(
        &mut self,
        seq_id: u64,
        prompt_len: usize,
        max_output: usize,
        sampler: &Sampler,
        now: Instant,
    ) -> Result<AdmitOutcome, EngError> {
        self.admit_sequence(
            seq_id,
            prompt_len,
            max_output,
            sampler.is_constrained(),
            now,
        )
    }

    pub(crate) fn fork_prefix(
        &mut self,
        parent_seq_id: u64,
        child_seq_id: u64,
        max_output: usize,
        constrained_output: bool,
    ) -> Result<ForkHandle, EngError> {
        self.pool
            .fork_prefix(parent_seq_id, child_seq_id, max_output, constrained_output)
    }

    pub(crate) fn complete_fork_copy(
        &mut self,
        unpin_token: DeferredUnpin,
    ) -> Result<usize, EngError> {
        self.pool.complete_fork_copy(unpin_token)
    }

    pub(crate) fn append_decoded_token(&mut self, seq_id: u64) -> Result<AppendStep, EngError> {
        self.pool.append_decoded_token(seq_id)
    }

    pub(crate) fn append_decoded_token_at(
        &mut self,
        seq_id: u64,
        now: Instant,
    ) -> Result<AppendStep, EngError> {
        self.pool.append_decoded_token_at(seq_id, now)
    }

    /// Plans one mixed decode/prefill scheduler tick using the configured [`StepMixPolicy`].
    pub(crate) fn plan_step_tick(
        &self,
        active_decode_seqs: &[u64],
        cold_seqs: &[u64],
    ) -> Result<TickPlan, EngError> {
        self.pool
            .plan_tick(active_decode_seqs, cold_seqs, self.step_mix)
    }

    /// Releases a completed sequence and triggers idle elastic reclamation when eligible.
    pub(crate) fn finish_sequence(&mut self, seq_id: u64) -> Result<ReleaseReport, EngError> {
        self.pool.release_sequence(seq_id)
    }

    /// Releases a completed sequence at an injected timestamp `now`.
    pub(crate) fn finish_sequence_at(
        &mut self,
        seq_id: u64,
        now: Instant,
    ) -> Result<ReleaseReport, EngError> {
        self.pool.release_sequence_at(seq_id, now)
    }

    /// Cancels an active sequence, freeing all blocks and its state slot cleanly.
    pub(crate) fn cancel_sequence(&mut self, seq_id: u64) -> Result<ReleaseReport, EngError> {
        self.pool.cancel_sequence(seq_id)
    }

    /// Cancels an active sequence at an injected timestamp `now`.
    pub(crate) fn cancel_sequence_at(
        &mut self,
        seq_id: u64,
        now: Instant,
    ) -> Result<ReleaseReport, EngError> {
        self.pool.cancel_sequence_at(seq_id, now)
    }

    /// Verifies that no active sessions, block references, unpin fences, or state slots leaked.
    pub(crate) fn assert_clean_idle(&self) -> Result<(), EngError> {
        self.pool.assert_clean_idle()
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;
    use crate::family::kv_format::{KvFormat, KvRowShape};
    use crate::family::mem::elastic_arena::{ElasticArenaConfig, ExpertHeatProfile, ExpertId};
    use crate::sched::admission::PreemptAction;

    const MIB: u64 = 1 << 20;

    fn sample_layout(rows: usize, recurrent: bool) -> StepStateLayout {
        let mut builder = StepStateLayout::builder(rows).attention_uniform(
            2,
            KvFormat::F16,
            KvRowShape {
                heads_kv: 4,
                head_dim: 64,
            },
            None,
        );
        if recurrent {
            builder = builder.recurrent(4, 128, 512);
        }
        builder.finalize().expect("valid sample layout")
    }

    fn sample_elastic_arena(
        startup_kv_pages: u64,
        num_experts: u32,
        expert_pages: u64,
        min_lend_pages: u64,
    ) -> ElasticArena {
        let experts = ExpertId::grid(1, num_experts);
        let mut profile = ExpertHeatProfile::new();
        for (idx, &id) in experts.iter().enumerate() {
            profile.record_decode(id, (idx as u64 + 1) * 100);
        }
        let mut cfg = ElasticArenaConfig::new(MIB, startup_kv_pages, expert_pages * MIB);
        cfg.min_lend_pages = min_lend_pages;
        cfg.reclaim_quiet_secs = 30;
        let arena_bytes = (startup_kv_pages + (num_experts as u64) * expert_pages) * MIB;
        let (arena, placement) =
            ElasticArena::from_startup(arena_bytes, &experts, &profile, cfg).expect("arena");
        assert_eq!(placement.own_kv_pages, startup_kv_pages);
        assert_eq!(placement.host_experts.len(), 0);
        arena
    }

    #[test]
    fn startup_validates_admission_capacity_and_layout() {
        let layout = sample_layout(1024, false);
        // 100 usable blocks (120 MiB - 20 MiB graph pool) / 1 MiB. 80% cap = 80 blocks = 1280 tok.
        let bad_cfg = AdmissionConfig::with_default_fraction(
            16,
            120 * MIB,
            20 * MIB,
            MIB,
            81 * 16, // exceeds 80% cap -> MemoryPlan
        );
        let err = StepSessionPool::new(layout.clone(), bad_cfg, 16, 101, 4, None)
            .err()
            .expect("must refuse over-fraction max_context");
        assert!(matches!(err, EngError::MemoryPlan(_)), "{err:?}");

        // Block size mismatch between pool arg and admission config -> BadRequest.
        let ok_cfg = AdmissionConfig::with_default_fraction(16, 120 * MIB, 20 * MIB, MIB, 1024);
        let err = StepSessionPool::new(layout.clone(), ok_cfg, 32, 101, 4, None)
            .err()
            .expect("must refuse block_size mismatch");
        assert!(matches!(err, EngError::BadRequest(_)), "{err:?}");

        // Valid startup succeeds and starts clean.
        let pool = StepSessionPool::new(layout, ok_cfg, 16, 101, 4, None).expect("pool");
        assert_eq!(pool.active_kv_limit(), 100);
        assert_eq!(pool.effective_free_blocks(), 100);
        assert_eq!(pool.state_slot_pool().capacity(), 6);
        pool.assert_clean_idle().expect("clean idle");
    }

    #[test]
    fn full_lifecycle_cow_fork_deferred_unpin_elastic_lend_preemption_and_zero_leak_reclaim() {
        // Geometry:
        // - block_size = 16 tokens
        // - ElasticArena starts with 12 own KV pages + 2 experts * 4 pages = 20 max KV pages
        // - PagedBlockPool has total_blocks = 21 (20 usable blocks, block 0 reserved null)
        // - AdmissionConfig covers all 20 usable blocks (+ 4 MiB graph pool = 24 MiB budget),
        //   max_context_tokens = 256 (16 blocks == 80% of 20 usable blocks).
        let layout = sample_layout(256, true);
        let arena = sample_elastic_arena(12, 2, 4, 4);
        let admission_cfg = AdmissionConfig::with_default_fraction(16, 24 * MIB, 4 * MIB, MIB, 256);

        let mut mgr = StepSessionPool::new(layout, admission_cfg, 16, 21, 8, Some(arena))
            .expect("session pool");
        let t0 = Instant::now();
        let initial_key = mgr.graph_cache_key();
        assert_eq!(
            initial_key,
            GraphCacheKey {
                any_lent: false,
                lent_generation: 0,
            }
        );
        assert_eq!(mgr.active_kv_limit(), 12);
        assert_eq!(mgr.effective_free_blocks(), 12);

        // 1. Admit seq 1 (parent with 37-token shared system prompt: 2 full blocks + 5 tail tokens).
        //    Whole-context reservation = 37 + 27 = 64 tokens = 4 blocks <= 12 free.
        let parent_handle = match mgr
            .admit_sequence(1, 37, 27, false, t0)
            .expect("admit seq 1")
        {
            AdmitOutcome::Admitted {
                handle,
                lent,
                preempted,
            } => {
                assert!(lent.is_none());
                assert!(preempted.is_empty());
                handle
            }
            other => panic!("expected Admitted, got {other:?}"),
        };
        assert_eq!(parent_handle.blocks.len(), 3);
        assert_eq!(mgr.effective_free_blocks(), 9);

        // 2. Fork shared system prompt into seq 2 (child, constrained-output = true).
        //    Full blocks (0 and 1) must have refcount == 2; partial tail allocates a fresh block
        //    with a DeferredUnpin fence preventing premature reuse of parent's tail block.
        let fork = mgr
            .fork_prefix(1, 2, 40, true)
            .expect("fork shared system prompt");
        assert_eq!(fork.shared_full_blocks, 2);
        assert_eq!(fork.handle.blocks.len(), 3);
        assert_eq!(fork.handle.blocks[0], parent_handle.blocks[0]);
        assert_eq!(fork.handle.blocks[1], parent_handle.blocks[1]);
        assert_ne!(fork.handle.blocks[2], parent_handle.blocks[2]);
        assert_ne!(fork.handle.state_slot, parent_handle.state_slot);
        assert_eq!(mgr.block_pool().refcount(parent_handle.blocks[0]), Some(2));
        assert_eq!(mgr.block_pool().refcount(parent_handle.blocks[1]), Some(2));
        // Parent partial tail has rc == 2 (parent + DeferredUnpin).
        assert_eq!(mgr.block_pool().refcount(parent_handle.blocks[2]), Some(2));
        let tail_copy = fork.tail_copy.expect("partial tail copy descriptor");
        assert_eq!(tail_copy.src_block, parent_handle.blocks[2]);
        assert_eq!(tail_copy.dst_block, fork.handle.blocks[2]);
        assert_eq!(tail_copy.tokens, 5);
        let unpin_token = fork.deferred_unpin.expect("deferred unpin fence");
        assert_eq!(mgr.block_pool().pending_unpins(), 1);
        // Pool now uses 4 blocks (2 shared + parent tail + child tail) -> 8 free of 12.
        assert_eq!(mgr.effective_free_blocks(), 8);

        // Release parent BEFORE completing the fork copy: parent's partial tail block must stay
        // pinned (rc == 1) and NOT return to the free list until complete_fork_copy runs!
        let parent_tail = parent_handle.blocks[2];
        let _ = mgr
            .release_sequence_at(1, t0 + Duration::from_secs(1))
            .expect("release parent");
        assert_eq!(mgr.block_pool().refcount(parent_tail), Some(1));
        assert_eq!(mgr.effective_free_blocks(), 8);

        // Complete the async fork copy -> parent tail block is freed (9 free of 12).
        let unpinned = mgr
            .complete_fork_copy(unpin_token)
            .expect("complete deferred unpin");
        assert_eq!(unpinned, 1);
        assert_eq!(mgr.block_pool().refcount(parent_tail), Some(0));
        assert_eq!(mgr.effective_free_blocks(), 9);

        // 3. Advance seq 2 (constrained output) across a block boundary: 37 -> 49 tokens.
        //    Positions 37..47 stay in block 2; position 48 allocates logical block 3.
        let mut saw_boundary_alloc = false;
        for step_idx in 0..12 {
            let step = mgr
                .append_decoded_token_at(2, t0 + Duration::from_secs(2))
                .expect("decode seq 2");
            assert_eq!(step.token_len, 38 + step_idx);
            assert_eq!(step.slot_indices.len(), step.token_len);
            if step.new_pos == 48 {
                assert!(step.allocated_block.is_some());
                saw_boundary_alloc = true;
            } else {
                assert!(step.allocated_block.is_none());
            }
        }
        assert!(saw_boundary_alloc, "must allocate new block at pos 48");
        // seq 2 now holds 4 blocks (49 tokens) -> 8 free of 12.
        assert_eq!(mgr.effective_free_blocks(), 8);

        // 4. Admit unconstrained seq 3 (prompt 64 = 4 blocks, max_output 64 -> 8 blocks needed).
        //    8 blocks needed <= 8 free -> admitted without lend.
        let s3 = mgr
            .admit_sequence(3, 64, 64, false, t0 + Duration::from_secs(3))
            .expect("admit seq 3");
        assert!(matches!(s3, AdmitOutcome::Admitted { lent: None, .. }));
        // Advance seq 3 by 16 tokens (crosses one block boundary -> 5 physical blocks held, 16 generated).
        for _ in 0..16 {
            mgr.append_decoded_token_at(3, t0 + Duration::from_secs(3))
                .expect("decode seq 3");
        }
        // In use: seq 2 (4) + seq 3 (5) = 9 blocks; 3 free of 12.
        assert_eq!(mgr.effective_free_blocks(), 3);

        // 5. Hit memory pressure -> admit seq 4 (prompt 80 = 5 blocks, max_output 32 -> 7 blocks
        //    needed > 3 free). ElasticArena must lend cold experts, changing GraphCacheKey!
        let t_lend = t0 + Duration::from_secs(4);
        let s4 = mgr
            .admit_sequence(4, 80, 32, false, t_lend)
            .expect("admit seq 4 triggers lend");
        match s4 {
            AdmitOutcome::Admitted {
                handle,
                lent,
                preempted,
            } => {
                let lend_report = lent.expect("elastic arena must lend on KV pressure");
                assert!(lend_report.gained_kv_pages >= 4);
                assert!(preempted.is_empty());
                assert_ne!(handle.graph_cache_key, initial_key);
                assert!(handle.graph_cache_key.any_lent);
                assert_eq!(handle.graph_cache_key.lent_generation, 1);
            }
            other => panic!("expected Admitted with elastic lend, got {other:?}"),
        }
        // Advance seq 4 by 5 tokens (total 85 tokens -> 6 blocks, 5 generated < seq 3's 16).
        for _ in 0..5 {
            mgr.append_decoded_token_at(4, t_lend)
                .expect("decode seq 4");
        }

        // Verify plan_tick mixes active decode slots + cold prompt budget + live GraphCacheKey.
        let mix = StepMixPolicy {
            max_tick_rows: 512,
            min_prefill_rows: 16,
            max_prefill_rows_with_decode: 256,
            decode_row_weight: 32,
        };
        let tick = mgr
            .plan_tick(&[2, 3, 4], &[99], mix)
            .expect("plan mixed tick");
        assert_eq!(tick.active_decode_slots.len(), 3);
        assert_eq!(tick.prefill_row_budget, mix.prefill_row_budget(3));
        assert_eq!(tick.graph_cache_key, mgr.graph_cache_key());

        // 6. Hit harder pressure: exhaust remaining elastic experts AND force preemption!
        //    Currently in use: seq 2 (4, constrained, gen=12), seq 3 (5, unconstrained, gen=16),
        //    seq 4 (6, unconstrained, gen=5) => 15 blocks in use out of 20 max.
        //    Admit seq 5 needing 8 blocks (prompt 96 = 6 blocks, max_output 32 -> 8 blocks).
        //    Even after lending all remaining experts (capacity 20, free = 5), we are short 3
        //    blocks -> must preempt the longest-output unconstrained victim: seq 3 (gen=16, 5
        //    blocks), NEVER touching constrained seq 2!
        let t_preempt = t0 + Duration::from_secs(5);
        let s5 = mgr
            .admit_sequence(5, 96, 32, true, t_preempt)
            .expect("admit seq 5 triggers preemption");
        match s5 {
            AdmitOutcome::Admitted {
                handle,
                lent,
                preempted,
            } => {
                assert!(lent.is_some(), "second expert must be lent first");
                assert_eq!(preempted.len(), 1);
                assert_eq!(preempted[0].seq_id, 3);
                // Layout has recurrent state, so preemption action is Recompute.
                assert_eq!(preempted[0].action, PreemptAction::Recompute);
                assert_eq!(preempted[0].reclaimed_blocks, 5);
                assert_eq!(handle.graph_cache_key.lent_generation, 2);
            }
            other => panic!("expected Admitted after lend+preempt, got {other:?}"),
        }
        assert!(mgr.session(3).is_none(), "victim seq 3 was evicted");
        assert!(
            mgr.session(2).is_some(),
            "constrained seq 2 must never be preempted"
        );
        assert!(mgr.session(4).is_some(), "shorter seq 4 stayed live");

        // 7. Cancel seq 4 and release seq 2 + seq 5 after the 30 s quiet window.
        let t_reclaim = t_preempt + Duration::from_secs(31);
        let cancel_rep = mgr.cancel_sequence_at(4, t_reclaim).expect("cancel seq 4");
        assert!(cancel_rep.cancelled);
        let _ = mgr
            .release_sequence_at(2, t_reclaim)
            .expect("release seq 2");
        let last_rep = mgr
            .release_sequence_at(5, t_reclaim)
            .expect("release seq 5");

        // All experts must be reclaimed once pool is empty after the quiet window.
        let reclaimed = last_rep.reclaimed.expect("arena attached");
        assert!(!reclaimed.returned_experts.is_empty());
        assert!(!mgr.graph_cache_key().any_lent);
        assert_eq!(mgr.active_kv_limit(), 12);

        // Zero leaks: all usable physical blocks free and all state slots returned!
        assert_eq!(
            mgr.block_pool().available_blocks(),
            mgr.block_pool().usable_blocks()
        );
        mgr.state_slot_pool().assert_no_leaks().expect("no leaks");
        mgr.assert_clean_idle().expect("clean idle");

        let snap = mgr.counters();
        assert_eq!(snap.admitted, 5);
        assert_eq!(snap.preempted_recompute, 1);
        assert_eq!(snap.deferred, 0);
        assert_eq!(snap.rejected, 0);
    }

    #[test]
    fn constrained_only_sessions_are_strictly_protected_and_overflow_defers_cleanly() {
        // Pure-attention layout (allow_swap = true), no elastic arena, 10 usable blocks.
        let layout = sample_layout(128, false);
        let cfg = AdmissionConfig::with_default_fraction(16, 12 * MIB, 2 * MIB, MIB, 128);
        let mut mgr = StepSessionPool::new(layout, cfg, 16, 11, 4, None).expect("pool");
        let t0 = Instant::now();

        // Admit two constrained sessions holding 4 + 4 = 8 blocks.
        assert!(matches!(
            mgr.admit_sequence(10, 64, 0, true, t0).expect("seq 10"),
            AdmitOutcome::Admitted { .. }
        ));
        assert!(matches!(
            mgr.admit_sequence(11, 64, 0, true, t0).expect("seq 11"),
            AdmitOutcome::Admitted { .. }
        ));
        assert_eq!(mgr.effective_free_blocks(), 2);

        // Request needing 4 blocks cannot preempt constrained seq 10 or 11 -> must Defer cleanly.
        let outcome = mgr
            .admit_sequence(12, 64, 0, false, t0)
            .expect("defer seq 12");
        assert!(
            matches!(
                outcome,
                AdmitOutcome::Deferred {
                    needed_blocks: 4,
                    free_blocks: 2,
                    ..
                }
            ),
            "got {outcome:?}"
        );
        assert!(mgr.session(10).is_some());
        assert!(mgr.session(11).is_some());
        assert_eq!(mgr.counters().deferred, 1);

        // Request exceeding max_context_tokens (128) is permanently Rejected.
        let rejected = mgr
            .admit_sequence(13, 100, 50, false, t0)
            .expect("reject seq 13");
        assert!(matches!(rejected, AdmitOutcome::Rejected { .. }));
        assert_eq!(mgr.counters().rejected, 1);

        // Release both constrained sessions -> zero leaks.
        mgr.release_sequence(10).expect("rel 10");
        mgr.release_sequence(11).expect("rel 11");
        mgr.assert_clean_idle().expect("clean idle");
    }

    #[test]
    fn append_decoded_token_triggers_elastic_lend_and_swap_preemption_on_block_boundary() {
        // Pure-attention layout (swappable = true), elastic arena 4 startup + 1 expert * 2 pages = 6 max.
        let layout = sample_layout(128, false);
        let arena = sample_elastic_arena(4, 1, 2, 2);
        let cfg = AdmissionConfig::with_default_fraction(16, 8 * MIB, 2 * MIB, MIB, 64);
        let mut mgr = StepSessionPool::new(layout, cfg, 16, 7, 4, Some(arena)).expect("pool");
        let t0 = Instant::now();

        // Admit seq 1 (prompt 32 = 2 blocks, max_output 32) and seq 2 (prompt 32 = 2 blocks, max_output 32).
        // Seq 1 takes 2 blocks (2 free left); seq 2 needs 4 whole-context blocks -> triggers lend (cap -> 6)!
        let _ = mgr.admit_sequence(1, 32, 32, true, t0).expect("seq 1");
        let s2 = mgr.admit_sequence(2, 32, 32, false, t0).expect("seq 2");
        assert!(matches!(s2, AdmitOutcome::Admitted { lent: Some(_), .. }));
        // 4 blocks allocated, 2 free of 6.
        // Grow seq 2 by 17 tokens -> allocates 2 more blocks (total 6 of 6 in use, 0 free).
        for _ in 0..17 {
            mgr.append_decoded_token_at(2, t0).expect("grow seq 2");
        }
        assert_eq!(mgr.effective_free_blocks(), 0);

        // Now constrained seq 1 crosses a block boundary at token 32 -> pool is full with no more
        // experts to lend -> must preempt unconstrained seq 2 via PreemptAction::Swap!
        let step = mgr
            .append_decoded_token_at(1, t0)
            .expect("seq 1 preempts seq 2 on boundary");
        assert!(step.allocated_block.is_some());
        assert_eq!(step.preempted.len(), 1);
        assert_eq!(step.preempted[0].seq_id, 2);
        assert_eq!(step.preempted[0].action, PreemptAction::Swap);
        assert!(mgr.session(2).is_none());

        mgr.release_sequence_at(1, t0 + Duration::from_secs(31))
            .expect("release seq 1");
        mgr.assert_clean_idle().expect("clean idle");
        assert_eq!(mgr.counters().preempted_swap, 1);
    }

    #[test]
    fn batch_coordinator_updates_admission_counters_and_protects_constrained_sessions() {
        use crate::tokenizer::{AllowedTokenSet, LazyGrammarConfig, LazyGrammarController};

        // 10 usable blocks (12 MiB - 2 MiB graph pool = 10 MiB, 1 MiB/block), block_size = 16,
        // max_context_tokens = 128 (8 blocks == 80% of 10 usable blocks).
        // Hybrid layout (recurrent = true) -> preemption action is Recompute.
        let layout = sample_layout(128, true);
        let cfg = AdmissionConfig::with_default_fraction(16, 12 * MIB, 2 * MIB, MIB, 128);
        let pool = StepSessionPool::new(layout, cfg, 16, 11, 4, None).expect("pool");
        let shared_counters = Arc::new(AdmissionCounters::default());
        let mix = StepMixPolicy {
            max_tick_rows: 256,
            min_prefill_rows: 8,
            max_prefill_rows_with_decode: 128,
            decode_row_weight: 16,
        };
        let mut coord = StepBatchCoordinator::new(pool, Arc::clone(&shared_counters), mix);
        let t0 = Instant::now();

        // Constrained sampler (even while lazy trigger has not fired yet -> is_constrained == true).
        let grammar_ctrl = LazyGrammarController::new(
            LazyGrammarConfig::new(32, 31, vec![10, 11]),
            AllowedTokenSet::new(vec![1, 2], vec![3]),
        )
        .into_boxed();
        let constrained_sampler = Sampler::greedy().with_lazy_grammar(grammar_ctrl);
        let unconstrained_sampler = Sampler::greedy();

        // 1. Admit constrained seq 1 (64 prompt = 4 blocks, max_output 32 -> 6 blocks whole-ctx).
        assert!(matches!(
            coord
                .admit_for_sampler(1, 64, 32, &constrained_sampler, t0)
                .expect("admit seq 1"),
            AdmitOutcome::Admitted { .. }
        ));
        // Advance seq 1 by 10 tokens so it has longer generated output than seq 2 below.
        for _ in 0..10 {
            coord.append_decoded_token_at(1, t0).expect("decode seq 1");
        }
        // seq 1 now holds 5 blocks (74 tokens), 5 blocks free.

        // 2. Admit unconstrained seq 2 (64 prompt = 4 blocks, max_output 16 -> 5 blocks whole-ctx).
        assert!(matches!(
            coord
                .admit_for_sampler(2, 64, 16, &unconstrained_sampler, t0)
                .expect("admit seq 2"),
            AdmitOutcome::Admitted { .. }
        ));
        for _ in 0..2 {
            coord.append_decoded_token_at(2, t0).expect("decode seq 2");
        }
        // seq 1 holds 5 blocks (gen=10, constrained), seq 2 holds 5 blocks (gen=2, unconstrained) -> 0 free.

        // Plan a mixed tick while both sequences are live.
        let tick = coord.plan_step_tick(&[1, 2], &[99]).expect("plan tick");
        assert_eq!(tick.active_decode_slots.len(), 2);
        assert_eq!(tick.prefill_row_budget, mix.prefill_row_budget(2));

        // 3. Admit constrained seq 3 needing 5 blocks (64 prompt + 16 output = 5 blocks).
        //    Pool has 0 free blocks -> must preempt unconstrained seq 2 (reclaiming 5 blocks),
        //    STRICTLY protecting constrained seq 1 despite seq 1 having longer output (10 > 2)!
        let s3 = coord
            .admit_sequence(3, 64, 16, true, t0)
            .expect("admit seq 3 via preemption");
        match s3 {
            AdmitOutcome::Admitted { preempted, .. } => {
                assert_eq!(preempted.len(), 1);
                assert_eq!(preempted[0].seq_id, 2);
                assert_eq!(preempted[0].action, PreemptAction::Recompute);
            }
            other => panic!("expected Admitted after preempting seq 2, got {other:?}"),
        }
        assert!(coord.pool().session(1).is_some());
        assert!(coord.pool().session(2).is_none());
        assert!(coord.pool().session(3).is_some());

        // 4. Admit seq 4 needing 4 blocks while ONLY constrained sessions (1 and 3) hold blocks:
        //    neither can be preempted -> must Defer cleanly (`Later`)!
        let s4 = coord
            .admit_sequence(4, 64, 0, false, t0)
            .expect("defer seq 4");
        assert!(matches!(s4, AdmitOutcome::Deferred { .. }), "got {s4:?}");

        // 5. Admit seq 5 exceeding max_context_tokens (128) -> permanently Rejected (`Never`)!
        let s5 = coord
            .admit_sequence(5, 100, 50, false, t0)
            .expect("reject seq 5");
        assert!(matches!(s5, AdmitOutcome::Rejected { .. }), "got {s5:?}");

        // Verify shared Arc<AdmissionCounters> matches coordinator and pool snapshots identically.
        let expected = AdmissionSnapshot {
            admitted: 3,
            deferred: 1,
            rejected: 1,
            preempted_recompute: 1,
            preempted_swap: 0,
        };
        assert_eq!(shared_counters.snapshot(), expected);
        assert_eq!(coord.counters_snapshot(), expected);
        assert_eq!(coord.pool().counters(), expected);

        // 6. Finish seq 1 and cancel seq 3 -> clean idle with zero leaks!
        let fin = coord.finish_sequence_at(1, t0).expect("finish seq 1");
        assert!(!fin.cancelled);
        let canc = coord.cancel_sequence_at(3, t0).expect("cancel seq 3");
        assert!(canc.cancelled);
        coord.assert_clean_idle().expect("clean idle");
    }

    #[test]
    fn step_session_pool_cow_recurrent_fork_and_checkpoint_rollback_preserve_zero_copy_until_write()
    {
        let layout = sample_layout(128, true);
        let cfg = AdmissionConfig::with_default_fraction(16, 16 * MIB, 2 * MIB, MIB, 128);
        let mut mgr = StepSessionPool::new(layout, cfg, 16, 15, 4, None).expect("pool");
        let t0 = Instant::now();
        let cap_slots = mgr.state_slot_pool().capacity();

        // Admit parent sequence on exact 2-block boundary (32 tokens).
        let parent = match mgr.admit_sequence(1, 32, 32, false, t0).unwrap() {
            AdmitOutcome::Admitted { handle, .. } => handle,
            other => panic!("expected Admitted, got {other:?}"),
        };
        assert_eq!(mgr.state_slot_pool().available(), cap_slots - 1);

        // CoW fork two agent branches (seq 2 and seq 3): zero physical recurrent slots consumed!
        let f2 = mgr.fork_prefix_cow(1, 2, 32, false).expect("cow fork 2");
        let f3 = mgr.fork_prefix_cow(1, 3, 32, false).expect("cow fork 3");
        assert_eq!(f2.handle.state_slot, parent.state_slot);
        assert_eq!(f3.handle.state_slot, parent.state_slot);
        assert_eq!(
            mgr.state_slot_pool().available(),
            cap_slots - 1,
            "CoW recurrent fork must share parent physical slot in O(1)"
        );
        assert_eq!(
            mgr.state_slot_pool().slot_refcount(parent.state_slot),
            Some(3)
        );

        // Cancel seq 3 before mutating -> releases only its handle reference!
        mgr.cancel_sequence(3).expect("cancel unmutated branch 3");
        assert_eq!(
            mgr.state_slot_pool().slot_refcount(parent.state_slot),
            Some(2)
        );

        // First mutating decode step on seq 2 triggers CopyOnWrite; second step runs InPlace!
        let s2_step1 = mgr.append_decoded_token_at(2, t0).expect("seq 2 step 1");
        let diverged_slot = match s2_step1.state_write {
            StateWriteAction::CopyOnWrite { src_slot, dst_slot } => {
                assert_eq!(src_slot, parent.state_slot);
                assert_ne!(dst_slot, parent.state_slot);
                dst_slot
            }
            other => panic!("expected CopyOnWrite on first step, got {other:?}"),
        };
        assert_eq!(s2_step1.state_slot, diverged_slot);
        let s2_step2 = mgr.append_decoded_token_at(2, t0).expect("seq 2 step 2");
        assert_eq!(
            s2_step2.state_write,
            StateWriteAction::InPlace {
                slot_id: diverged_slot
            }
        );

        // Speculative checkpoint + rollback on parent (seq 1):
        let ckpt = mgr
            .pin_session_checkpoint(
                1,
                RecurrentCheckpointCost::from_flops(5.0e11, 65_863_680),
                true,
            )
            .expect("pin checkpoint");
        let p_spec = mgr
            .append_decoded_token_at(1, t0)
            .expect("speculative step");
        assert!(matches!(
            p_spec.state_write,
            StateWriteAction::CopyOnWrite { .. }
        ));
        let rolled = mgr
            .rollback_session_to_checkpoint(1, ckpt)
            .expect("rollback speculative branch");
        assert_eq!(rolled, parent.state_slot);
        // Commit checkpoint after accepting branch.
        let committed = mgr
            .commit_session_checkpoint(1, ckpt)
            .expect("commit checkpoint");
        assert_eq!(committed, parent.state_slot);

        mgr.release_sequence(2).unwrap();
        mgr.release_sequence(1).unwrap();
        mgr.assert_clean_idle().expect("clean idle");
    }
}
