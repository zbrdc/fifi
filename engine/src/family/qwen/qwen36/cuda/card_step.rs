//! The per-card execution owner of the multi-device step (v1 eager).
//!
//! [`CardStack`] owns the whole distributed step. It owns one [`CardShard`] per card (its arena,
//! its full-size state, and its ring status word). It also owns the contexts, the ONE stream per
//! card (the coordinator invariant of `multi.rs`), and the [`PeerRing`] spanning them. Contexts
//! and streams sit at the STACK, not inside the shards. The reason is that the ring operations take
//! the participating contexts and streams as whole slices. The shard's buffers hold their own
//! device leases, so they stay valid wherever the handles live.
//!
//! What each shard holds:
//!
//! * the arena built from `StepPlan::for_card`'s tensor list through the same planner. Thus arena
//!   tensor `i` IS plan slot `i` at the plan's offset.
//! * a FULL-SIZE `ResidentState` on the card's own context. The card touches its head slice at the
//!   same offsets as a single-device state, so no `StateLayout` surgery is owed. The waste is the
//!   unused tail of the delta buffer, accepted for v1.
//! * the card's ring status word, zeroed at construction, ORed by every ring wait of the session,
//!   and folded at read-back (`fold_ring_status`).
//!
//! Weights are not owned here yet: they arrive with the shard's weight
//! views (the next slice), loaded through `shard_loads` + `load_sliced`.

#![cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "staged for the multi-device executor, the first production caller"
    )
)]

use crate::EngError;
use crate::family::decode_step::shard::ShardTable;
use crate::family::decode_step::state::ResidentState;
use crate::family::mem::resource_ledger::ResourceLedger;
use crate::family::project::cuda::startup::RotaryTables;
use crate::family::qwen::qwen36::cuda::dims::{StepDims, StepOptions};
use crate::family::qwen::qwen36::cuda::step_plan::{KernelScratch, StepPlan};
use crate::kernels::cuda::peer_ring::{
    LinkTransport, PeerRing, PeerTransportGroup, RingMode, RingTransport, combine_moe_sum_from_env,
    uniform_routes,
};
use std::sync::Arc;

use crate::kernels::cuda::{Admission, CardShard, CudaContext, DeviceRange, DeviceStream};

/// Drop the transport before the shard and rotary buffers. Each allocation
/// holds its own adapter lease.
pub(crate) struct CardStack {
    transport: PeerTransportGroup,
    shards: Vec<CardShard>,
    pub(super) rotary: RotaryTables,
    table: ShardTable,
    plans: Vec<StepPlan>,
}

fn eager_ring_payload(dims: &StepDims, combine_moe_sum: bool) -> usize {
    let expert_down = dims.shape.hidden * dims.shape.moe.top_k.max(1);
    if combine_moe_sum {
        PeerRing::pair_payload_values(expert_down, dims.shape.hidden)
            .unwrap_or(expert_down + dims.shape.hidden)
    } else {
        expert_down
    }
}

fn card_yarn(dims: &StepDims) -> Result<Option<crate::family::yarn_policy::YarnPolicy>, EngError> {
    let a = &dims.shape.attn;
    crate::family::yarn_policy::env_policy_for(
        "qwen35moe",
        a.rotary_dim,
        a.head_dim,
        f64::from(a.theta),
        super::super::settings::MODEL_MAX_CONTEXT as usize,
    )
}

impl CardStack {
    /// Eager unchunked placement only. Preserve both loader and post-load floors. Include rotary
    /// tables and optionally one bounded resident replacement.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn startup_demand(
        dims: &StepDims,
        options: &StepOptions,
        table: &ShardTable,
        keys: &[String],
        routes: &[Vec<LinkTransport>],
        weights: &crate::weights::GgufWeights,
        uploads: &[crate::family::project::cuda::CardUploadPlan],
        grow_to: Option<usize>,
    ) -> Result<crate::family::project::cuda::startup::StartupDemand, EngError> {
        use crate::family::decode_step::state_layout::StateLayout;
        use crate::family::project::cuda::{
            served_admission,
            startup::{StartupCard, StartupDemand},
        };
        if keys.len() != table.cards()
            || uploads.len() != keys.len()
            || options.layout != crate::family::project::cuda::WeightLayout::Native
            || options.tiered.is_some()
            || options.forked_experts
        {
            return Err(EngError::BadRequest(
                "expected a complete eager card manifest".into(),
            ));
        }
        let (chunk, prefix) = super::start::card_session_options(dims.shape.hidden)?;
        if chunk.is_some() || prefix {
            return Err(EngError::MemoryPlan(
                "CUDA worker startup cannot fund chunked prefill or prefix retention".into(),
            ));
        }
        let free_floor =
            super::pinned::min_free_after_load()?.max(super::start::prefill_headroom(false)) as u64;
        let plans = Self::shard_plans(dims, options, table)?;
        let cards = plans
            .iter()
            .enumerate()
            .map(|(i, plan)| {
                let heads = table.kv_rows(i)?.len() / dims.shape.attn.head_dim;
                Ok(StartupCard {
                    key: &keys[i],
                    arena: plan.plan(),
                    state: StateLayout::new_with_kv_heads(dims, options, heads)?,
                    next_state: grow_to
                        .map(|context_tokens| {
                            StateLayout::new_with_kv_heads(
                                dims,
                                &StepOptions {
                                    context_tokens,
                                    ..*options
                                },
                                heads,
                            )
                        })
                        .transpose()?,
                    workspace_call: None,
                    free_floor,
                    upload: &uploads[i],
                })
            })
            .collect::<Result<Vec<_>, EngError>>()?;
        StartupDemand::plan(
            &served_admission(),
            eager_ring_payload(dims, combine_moe_sum_from_env()),
            routes,
            weights,
            &cards,
            card_yarn(dims)?.as_ref(),
        )
    }

    fn shard_plans(
        dims: &StepDims,
        options: &StepOptions,
        table: &ShardTable,
    ) -> Result<Vec<StepPlan>, EngError> {
        let scratch = KernelScratch::for_dims(dims, 1, options.kv_mode)?;
        (0..table.cards())
            .map(|card| StepPlan::for_card(dims, table, card, options, &scratch))
            .collect()
    }

    /// The least free VRAM over the cards now, or `None` with an unreadable card.
    pub(crate) fn least_free_vram(&self) -> Option<u64> {
        self.transport.least_free_vram()
    }

    pub(crate) fn new(
        dims: &StepDims,
        options: &StepOptions,
        devices: &[usize],
        admission: &Admission,
    ) -> Result<(Self, Vec<ResidentState>), EngError> {
        let table = ShardTable::new(&dims.shape, devices.len(), 32)?;
        Self::with_payload(dims, options, devices, admission, &table, None)
    }

    /// Builds the stack over `table` with an optional chunk-prefill payload floor and
    /// uniform [`RingTransport::DirectP2P`].
    pub(crate) fn with_payload(
        dims: &StepDims,
        options: &StepOptions,
        devices: &[usize],
        admission: &Admission,
        table: &ShardTable,
        payload: Option<usize>,
    ) -> Result<(Self, Vec<ResidentState>), EngError> {
        let routes = uniform_routes(devices.len(), RingTransport::DirectP2P);
        Self::with_payload_and_routes(dims, options, devices, admission, table, payload, routes)
    }

    /// Builds the stack over `table` with directional per-pair `routes` and an optional
    /// chunk-prefill payload floor, sharing one [`ResourceLedger`] across staging and state.
    pub(crate) fn with_payload_and_routes(
        dims: &StepDims,
        options: &StepOptions,
        devices: &[usize],
        admission: &Admission,
        table: &ShardTable,
        payload: Option<usize>,
        routes: Vec<Vec<LinkTransport>>,
    ) -> Result<(Self, Vec<ResidentState>), EngError> {
        if crate::family::mem::HostLedger::worker_grant_raw()?
            .is_some_and(|raw| raw.trim_start().starts_with('['))
        {
            return Err(EngError::MemoryPlan(
                "worker sets require complete card session accounting".into(),
            ));
        }
        Self::build(dims, options, devices, admission, table, payload, routes, 1)
    }

    // No normal caller can opt into set grants. The paired fixture feeds the
    // same eager plan to both the supervisor and this constructor.
    #[cfg(all(test, feature = "native-cuda", target_os = "linux"))]
    pub(super) fn paired_fixture(
        dims: &StepDims,
        options: &StepOptions,
        table: &ShardTable,
    ) -> Result<(Self, Vec<ResidentState>), EngError> {
        Self::build(
            dims,
            options,
            &[0, 1],
            &crate::family::project::cuda::served_admission(),
            table,
            None,
            uniform_routes(2, RingTransport::HostStaged),
            2,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn build(
        dims: &StepDims,
        options: &StepOptions,
        devices: &[usize],
        admission: &Admission,
        table: &ShardTable,
        payload: Option<usize>,
        routes: Vec<Vec<LinkTransport>>,
        expected_books: usize,
    ) -> Result<(Self, Vec<ResidentState>), EngError> {
        let yarn = card_yarn(dims)?;
        let combine_moe_sum = combine_moe_sum_from_env();
        let ring_payload = payload
            .unwrap_or(0)
            .max(eager_ring_payload(dims, combine_moe_sum));
        let plans = Self::shard_plans(dims, options, table)?;
        let async_broadcasts =
            std::env::var_os("Q36_P2P_ASYNC_BROADCAST").is_some_and(|value| value == "1");
        let sync_broadcasts =
            std::env::var_os("Q36_P2P_SYNC_BROADCAST").is_some_and(|value| value == "1");
        let transport = PeerTransportGroup::open(
            devices,
            admission,
            ring_payload,
            routes,
            async_broadcasts,
            sync_broadcasts,
            combine_moe_sum,
        )?;
        if transport.ledgers.len() != expected_books {
            return Err(EngError::MemoryPlan(
                "worker sets require complete card session accounting".into(),
            ));
        }
        let shards = CardShard::group(
            &transport.contexts,
            &transport.streams,
            plans.iter().map(StepPlan::arena_tensors).collect(),
        )?;
        let mut states = Vec::with_capacity(devices.len());
        for (card, context) in transport.contexts.iter().enumerate() {
            let kv_heads = table.kv_rows(card)?.len() / dims.shape.attn.head_dim;
            states.push(ResidentState::allocate_with_kv_heads(
                context,
                &transport.streams[card],
                dims,
                options,
                kv_heads,
            )?);
            crate::family::mem::alloc_sampler::sample("q36_resident_state");
        }
        Ok((
            Self {
                rotary: RotaryTables::upload(&transport.contexts, yarn)?,
                transport,
                shards,
                table: table.clone(),
                plans,
            },
            states,
        ))
    }

    pub(crate) fn ring(&self) -> &PeerRing {
        &self.transport.ring
    }

    pub(crate) fn shards(&self) -> &[CardShard] {
        &self.shards
    }

    pub(crate) fn table(&self) -> &ShardTable {
        &self.table
    }

    pub(crate) fn plans(&self) -> &[StepPlan] {
        &self.plans
    }

    /// The participating contexts, one per card, in card order.
    pub(crate) fn contexts(&self) -> &[CudaContext] {
        &self.transport.contexts
    }

    /// The turn reset: every card's state cleared and the ring re-zeroed.
    pub(crate) fn reset_states_and_ring(
        &self,
        states: &mut [ResidentState],
    ) -> Result<(), EngError> {
        for ((card, state), shard) in states.iter_mut().enumerate().zip(self.shards.iter()) {
            self.transport.streams[card].synchronize()?;
            state.reset(&self.transport.streams[card])?;
            shard
                .ring_word()
                .write_at(&self.transport.streams[card], 0, &0u32.to_le_bytes())?;
        }
        self.transport.reset_ring()
    }

    pub(crate) fn streams(&self) -> &[DeviceStream] {
        &self.transport.streams
    }

    #[cfg(test)]
    pub(super) fn enable_broadcast_sync_for_test(&mut self) {
        self.transport.sync_broadcasts = true;
    }

    #[cfg(test)]
    pub(super) fn prepare_async_broadcasts_for_test(&mut self) -> Result<(), EngError> {
        self.transport.prepare_async_broadcasts_for_test()
    }

    #[cfg(test)]
    pub(super) fn new_for_async_broadcast_test(
        dims: &StepDims,
        options: &StepOptions,
        devices: &[usize],
        admission: &Admission,
    ) -> Result<(Self, Vec<ResidentState>), EngError> {
        let (mut stack, states) = Self::new(dims, options, devices, admission)?;
        stack.prepare_async_broadcasts_for_test()?;
        Ok((stack, states))
    }

    #[cfg(test)]
    pub(super) fn set_async_broadcasts_for_test(&self, enabled: bool) {
        assert!(!enabled || self.transport.broadcast_events.len() == self.transport.contexts.len());
        self.transport.async_broadcasts.set(enabled);
    }

    pub(crate) fn transport(&self) -> &PeerTransportGroup {
        &self.transport
    }

    pub(crate) fn resource_ledger(&self) -> &Arc<ResourceLedger> {
        &self.transport.ledgers[0]
    }

    pub(super) fn state_ledger(&self, card: usize) -> &Arc<ResourceLedger> {
        match self.transport.ledgers.as_slice() {
            [shared] => shared,
            per_card => &per_card[card],
        }
    }

    pub(crate) fn combine_moe_sum(&self) -> bool {
        self.transport.combine_moe_sum
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn exchange_sum_pair(
        &self,
        partials_a: &[DeviceRange<'_>],
        partials_b: &[DeviceRange<'_>],
        outs_a: &[DeviceRange<'_>],
        outs_b: &[DeviceRange<'_>],
        statuses: &[DeviceRange<'_>],
        count_a: usize,
        count_b: usize,
        mode: RingMode,
    ) -> Result<(), EngError> {
        self.transport.exchange_sum_pair(
            partials_a, partials_b, outs_a, outs_b, statuses, count_a, count_b, mode,
        )
    }

    /// One ring sum over every card: `partials[card]` in, `outs[card]`
    /// out, `statuses[card]` ORed.
    pub(crate) fn exchange_sum(
        &self,
        partials: &[DeviceRange<'_>],
        outs: &[DeviceRange<'_>],
        statuses: &[DeviceRange<'_>],
        count: usize,
        mode: RingMode,
    ) -> Result<(), EngError> {
        self.transport
            .exchange_sum(partials, outs, statuses, count, mode)
    }

    /// One ring broadcast from `source_card`.
    pub(crate) fn broadcast(
        &self,
        source_card: usize,
        src: DeviceRange<'_>,
        outs: &[DeviceRange<'_>],
        statuses: &[DeviceRange<'_>],
        count: usize,
    ) -> Result<(), EngError> {
        self.transport
            .broadcast(source_card, src, outs, statuses, count)
    }

    /// A broadcast followed by a consumer barrier.
    pub(crate) fn broadcast_synchronized(
        &self,
        source_card: usize,
        src: DeviceRange<'_>,
        outs: &[DeviceRange<'_>],
        statuses: &[DeviceRange<'_>],
        count: usize,
    ) -> Result<(), EngError> {
        self.transport
            .broadcast_synchronized(source_card, src, outs, statuses, count)
    }

    /// One all-gather of a row dealt across the cards.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn all_gather_row(
        &self,
        parts: &[DeviceRange<'_>],
        outs: &[DeviceRange<'_>],
        statuses: &[DeviceRange<'_>],
        ranges: &[std::ops::Range<usize>],
        total: usize,
    ) -> Result<(), EngError> {
        self.transport
            .all_gather_row(parts, outs, statuses, ranges, total)
    }
}

#[cfg(test)]
mod device_tests {
    use super::*;
    use crate::family::project::cuda::served_admission;
    use crate::family::qwen::qwen36::cuda::common_tests::dims;
    use crate::family::qwen::qwen36::cuda::dims::KvMode;
    use crate::kernels::cuda::device_present;

    fn options() -> StepOptions {
        StepOptions {
            kv_mode: KvMode::Int8G32,
            context_tokens: 1024,
            delta_slots: 1,
            forked_experts: false,
            tiered: None,
            layout: crate::family::project::cuda::WeightLayout::Native,
        }
    }

    #[test]
    #[ignore = "requires two peer-enabled CUDA devices; run under the GPU lease"]
    fn synchronized_broadcasts_keep_three_messages_intact_on_two_gpus() {
        assert!(device_present(
            "synchronized_broadcasts_keep_three_messages_intact_on_two_gpus"
        ));
        let devices = [0, 1];
        let facts = crate::kernels::cuda::peer::probe_device_set(&devices).expect("probe devices");
        crate::kernels::cuda::peer::check_peer_facts(&facts).expect("peer-capable devices");
        crate::kernels::cuda::peer::enable_peer_access(&devices).expect("enable peers");
        let (mut stack, _states) =
            CardStack::new(&dims(), &options(), &devices, &served_admission()).expect("stack");
        stack.prepare_async_broadcasts_for_test().expect("events");
        let mut inputs = Vec::new();
        let mut outputs = [Vec::new(), Vec::new()];
        let mut expected = Vec::new();
        for message in 0..3 {
            let bytes: Vec<u8> = (0..4)
                .flat_map(|i| ((message * 10 + i) as f32).to_le_bytes())
                .collect();
            let input = stack.contexts()[0].allocate(bytes.len()).expect("input");
            input
                .write_at(&stack.streams()[0], 0, &bytes)
                .expect("seed");
            inputs.push(input);
            for (card, card_outputs) in outputs.iter_mut().enumerate() {
                card_outputs.push(
                    stack.contexts()[card]
                        .allocate(bytes.len())
                        .expect("output"),
                );
            }
            expected.push(bytes);
        }
        for (sync_broadcasts, async_broadcasts) in
            [(false, false), (true, false), (false, true), (true, true)]
        {
            stack.transport.sync_broadcasts = sync_broadcasts;
            stack.set_async_broadcasts_for_test(async_broadcasts);
            for _ in 0..32 {
                for message in 0..3 {
                    let outs = [
                        outputs[0][message].range(0, 16).unwrap(),
                        outputs[1][message].range(0, 16).unwrap(),
                    ];
                    let statuses = [
                        stack.shards()[0].ring_status().unwrap(),
                        stack.shards()[1].ring_status().unwrap(),
                    ];
                    stack
                        .broadcast_synchronized(
                            0,
                            inputs[message].range(0, 16).unwrap(),
                            &outs,
                            &statuses,
                            4,
                        )
                        .expect("broadcast");
                }
                for (card, card_outputs) in outputs.iter().enumerate() {
                    let mut status = [0; 4];
                    stack.shards()[card]
                        .ring_word()
                        .read_at(&stack.streams()[card], 0, &mut status)
                        .unwrap();
                    assert_eq!(u32::from_le_bytes(status), 0, "card {card} ring status");
                    for message in 0..3 {
                        let mut actual = [0; 16];
                        card_outputs[message]
                            .read_at(&stack.streams()[card], 0, &mut actual)
                            .unwrap();
                        assert_eq!(
                            actual.as_slice(),
                            expected[message],
                            "card {card}, message {message}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    #[ignore = "requires two peer-enabled CUDA devices; run under the GPU lease"]
    fn asynchronous_broadcasts_preserve_reused_slots_on_two_gpus() {
        const NAME: &str = "asynchronous_broadcasts_preserve_reused_slots_on_two_gpus";
        assert!(device_present(NAME));
        let devices = [0, 1];
        let facts = crate::kernels::cuda::peer::probe_device_set(&devices).expect("probe devices");
        crate::kernels::cuda::peer::check_peer_facts(&facts).expect("peer-capable devices");
        crate::kernels::cuda::peer::enable_peer_access(&devices).expect("enable peers");
        let (stack, _states) = CardStack::new_for_async_broadcast_test(
            &dims(),
            &options(),
            &devices,
            &served_admission(),
        )
        .expect("stack");
        let unrecorded = stack.contexts()[1].event().expect("unrecorded event");
        assert!(matches!(
            stack.streams()[0].wait_peer_event(&unrecorded),
            Err(EngError::BadRequest(message)) if message.contains("never recorded")
        ));
        stack.set_async_broadcasts_for_test(true);

        // The first half repeatedly uses one publisher; the second alternates
        // publishers. Queue every message before reading anything back, so
        // both mailbox slots and the reusable events are stressed in flight.
        const MESSAGES: usize = 128;
        let mut inputs = Vec::with_capacity(MESSAGES);
        let mut outputs = [Vec::new(), Vec::new()];
        let mut expected = Vec::with_capacity(MESSAGES);
        for message in 0..MESSAGES {
            let source = if message < MESSAGES / 2 {
                0
            } else {
                message % 2
            };
            let bytes: Vec<u8> = (0..4)
                .flat_map(|i| ((message * 10 + i) as f32).to_le_bytes())
                .collect();
            let input = stack.contexts()[source]
                .allocate(bytes.len())
                .expect("input");
            input
                .write_at(&stack.streams()[source], 0, &bytes)
                .expect("seed");
            inputs.push(input);
            for (card, card_outputs) in outputs.iter_mut().enumerate() {
                card_outputs.push(stack.contexts()[card].allocate(16).expect("output"));
            }
            expected.push(bytes);
        }
        let statuses = [
            stack.shards()[0].ring_status().unwrap(),
            stack.shards()[1].ring_status().unwrap(),
        ];
        for (message, input) in inputs.iter().enumerate() {
            let source = if message < MESSAGES / 2 {
                0
            } else {
                message % 2
            };
            let outs = [
                outputs[0][message].range(0, 16).unwrap(),
                outputs[1][message].range(0, 16).unwrap(),
            ];
            stack
                .broadcast(source, input.range(0, 16).unwrap(), &outs, &statuses, 4)
                .expect("async broadcast");
        }
        for (card, card_outputs) in outputs.iter().enumerate() {
            stack.streams()[card].synchronize().expect("drain stream");
            let mut status = [0; 4];
            stack.shards()[card]
                .ring_word()
                .read_at(&stack.streams()[card], 0, &mut status)
                .unwrap();
            assert_eq!(u32::from_le_bytes(status), 0, "card {card} ring status");
            for (message, output) in card_outputs.iter().enumerate() {
                let mut actual = [0; 16];
                output
                    .read_at(&stack.streams()[card], 0, &mut actual)
                    .unwrap();
                assert_eq!(
                    actual.as_slice(),
                    expected[message],
                    "card {card} message {message}"
                );
            }
        }
    }

    /// Two logical shards on the one physical device: every plan slot lands
    /// in its own arena at the plan's offset and size, both states are
    /// full-size and identical in shape, the ring spans both cards, and
    /// both status words start at zero - the ownership facts the
    /// distributed block tests build on.
    #[test]
    fn two_logical_shards_own_their_plan_arenas_and_states() {
        const NAME: &str = "two_logical_shards_own_their_plan_arenas_and_states";
        if !device_present(NAME) {
            return;
        }
        let d = dims();
        let admission = served_admission();
        let (stack, states) = CardStack::new(&d, &options(), &[0, 0], &admission).expect("shards");
        assert_eq!(stack.shards().len(), 2);
        assert_eq!(stack.plans().len(), 2);
        assert_eq!(stack.ring().cards(), 2);
        assert_eq!(stack.table().cards(), 2);
        assert_eq!(states.len(), 2);
        for (card, shard) in stack.shards().iter().enumerate() {
            let plan = &stack.plans()[card];
            let tensors = plan.tensors();
            for (index, slot) in tensors.iter().enumerate() {
                let range = shard.tensor(index).expect("arena tensor");
                assert_eq!(
                    range.offset(),
                    plan.plan().offsets[index],
                    "card {card} slot {:?}: offset",
                    slot.slot
                );
                assert_eq!(
                    range.bytes(),
                    slot.bytes,
                    "card {card} slot {:?}: bytes",
                    slot.slot
                );
            }
            // The delta state replicates; the KV pool is SLICED to the
            // card's own heads, and the cards' pools together hold exactly
            // one full replica's worth of cache.
            assert!(states[card].kv_bytes() > 0);
            assert_eq!(
                states[card].layout().delta.total,
                states[1 - card].layout().delta.total,
                "card {card}: delta state size"
            );
            assert_eq!(
                states[card].kv_bytes(),
                states[1 - card].kv_bytes(),
                "card {card}: kv state size"
            );
            assert_eq!(
                states[card].kv_bytes() + states[1 - card].kv_bytes(),
                crate::family::decode_step::state_layout::StateLayout::new(&d, &options())
                    .expect("full layout")
                    .kv
                    .total,
                "the sliced pools hold exactly one replica of KV"
            );
        }
        for (card, shard) in stack.shards().iter().enumerate() {
            let mut word = [0u8; 4];
            shard
                .ring_word()
                .read_at(&stack.streams()[card], 0, &mut word)
                .expect("read the status word");
            assert_eq!(u32::from_le_bytes(word), 0);
        }
    }

    /// The destruction path under load: queue eight dependent chained
    /// exchanges on a fresh stack, sync NOTHING, and drop the stack
    /// through its ordinary field order (auxiliary buffers first, ring,
    /// then the shards and handles). A healthy device afterwards - a
    /// fresh stack exchanges exactly - proves the drop left no pending
    /// reference or CUDA error behind; the test adds no synchronization
    /// production itself does not perform.
    #[test]
    fn a_stack_with_queued_exchanges_drops_clean_without_syncs() {
        const NAME: &str = "a_stack_with_queued_exchanges_drops_clean_without_syncs";
        if !device_present(NAME) {
            return;
        }
        let d = dims();
        let admission = served_admission();
        {
            let (stack, _states) =
                CardStack::new(&d, &options(), &[0, 0], &admission).expect("stack");
            let n = 64usize;
            let rounds = 8usize;
            // Auxiliary buffers after the stack, so they drop first.
            let mut partials = Vec::with_capacity(2);
            let mut outs = Vec::with_capacity(2 * rounds);
            for card in 0..2 {
                let seed: Vec<u8> = (0..n)
                    .map(|i| ((card * 17 + i) as f32).to_le_bytes())
                    .collect::<Vec<_>>()
                    .concat();
                let partial = stack.contexts()[card].allocate(n * 4).expect("partial");
                partial
                    .write_at(&stack.streams()[card], 0, &seed)
                    .expect("seed partial");
                partials.push(partial);
                for _ in 0..rounds {
                    outs.push(stack.contexts()[card].allocate(n * 4).expect("out"));
                }
            }
            // Round 0 from the seeded partials; every later round chains the
            // previous round's out on the same card stream.
            let mut previous = [
                partials[0].range(0, n * 4).expect("range"),
                partials[1].range(0, n * 4).expect("range"),
            ];
            for round in 0..rounds {
                let current = [
                    outs[round].range(0, n * 4).expect("range"),
                    outs[rounds + round].range(0, n * 4).expect("range"),
                ];
                let statuses = [
                    stack.shards()[0].ring_status().expect("status"),
                    stack.shards()[1].ring_status().expect("status"),
                ];
                stack
                    .exchange_sum(&previous, &current, &statuses, n, RingMode::F32)
                    .expect("queue the chained exchange");
                previous = current;
            }
            // No synchronize: the buffers and the stack drop as-is.
        }
        // The device must be healthy: a fresh stack exchanges exactly.
        let (stack, _states) =
            CardStack::new(&d, &options(), &[0, 0], &admission).expect("fresh stack");
        let n = 64usize;
        let a: Vec<f32> = (0..n).map(|i| i as f32 * 0.5).collect();
        let b: Vec<f32> = (0..n).map(|i| 100.0 - i as f32).collect();
        let mut partials = Vec::with_capacity(2);
        let mut outs = Vec::with_capacity(2);
        for (card, values) in [a.clone(), b.clone()].iter().enumerate() {
            let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
            let partial = stack.contexts()[card].allocate(n * 4).expect("partial");
            partial
                .write_at(&stack.streams()[card], 0, &bytes)
                .expect("seed");
            partials.push(partial);
            outs.push(stack.contexts()[card].allocate(n * 4).expect("out"));
        }
        stack
            .exchange_sum(
                &[
                    partials[0].range(0, n * 4).expect("range"),
                    partials[1].range(0, n * 4).expect("range"),
                ],
                &[
                    outs[0].range(0, n * 4).expect("range"),
                    outs[1].range(0, n * 4).expect("range"),
                ],
                &[
                    stack.shards()[0].ring_status().expect("status"),
                    stack.shards()[1].ring_status().expect("status"),
                ],
                n,
                RingMode::F32,
            )
            .expect("the fresh exchange");
        for (card, (stream, out)) in stack.streams().iter().zip(outs.iter()).enumerate().take(2) {
            stream.synchronize().expect("sync");
            let mut bytes = vec![0u8; n * 4];
            out.read_at(stream, 0, &mut bytes).expect("read");
            let got: Vec<f32> = bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect();
            for (i, (&g, (&x, &y))) in got.iter().zip(a.iter().zip(&b)).enumerate() {
                assert_eq!(g, x + y, "card {card} value {i}");
            }
        }
    }

    #[test]
    fn eager_ring_payload_only_adds_moe_headroom_when_combine_enabled() {
        let d = dims();
        assert_eq!(
            eager_ring_payload(&d, true),
            eager_ring_payload(&d, false) + d.shape.hidden
        );
    }
}
