//! The card block driver: one mixer block of one layer across every card.
//!
//! This is the first executing piece of the distributed step. It walks ONE
//! card op list ([`block_ops_card`]; every card holds the identical
//! marker sequence) and routes each op:
//!
//! * [`CardOp::Local`] queues on the card's own ONE stream through the
//!   production `Mixers::run_local_op` - the same launches the
//!   single-device step uses, over the card's geometry, weight table and
//!   arena views;
//! * [`CardOp::GatherK`] / [`CardOp::GatherV`] run [`CardStack::
//!   all_gather_row`]: each card publishes the slice of the row its
//!   `kv_run` names, and every card's `KRows`/`VRows` slot ends with the
//!   full gathered row;
//! * [`CardOp::MixerSum`] runs [`CardStack::exchange_sum`] over the
//!   full-width `MixOut` partials in place - each card's out projection
//!   wrote its q-heads' contribution, and the summed row is the epilogue's
//!   mixer output.
//!
//! The v1 failure model of `multi.rs` is enforced here: after the gather
//! pair, the driver gates on both cards' ring status words BEFORE the
//! append queues (a dead gather must not corrupt the replicated cache);
//! every other exchange's status folds at the token's end.
//!
//! The ops run in list order, every card's work on its own stream, so the
//! one-stream-per-card invariant supplies the execution dependencies: a
//! card's publish sits after its producers in its stream, and a wait
//! cannot sum a slot before the peer's publish lands (the mailbox
//! sequence handshake).

use super::super::cuda::card_router_trace::RouterTrace;
use super::super::cuda::card_step::CardStack;
use super::super::cuda::mixer::{BlockIo, Mixers};
use super::super::cuda::mixer_ops::CardOp;
use super::super::cuda::moe::{CardMoeOp, MoeBuffers, MoeLayerWeights, MoeOp, launch_op};
use super::super::cuda::multi::fold_ring_status;
use super::super::cuda::state::ResidentState;
use super::super::cuda::step_plan::Slot;
use crate::EngError;
use crate::family::decode_step::launch::Launch;
use crate::kernels::cuda::DeviceRange;
use crate::kernels::cuda::peer_ring::RingMode;

const F32: usize = size_of::<f32>();

/// The marker of a card op: the ring markers by kind, every `Local` op as
/// `Local`. The per-card op lists must share one marker sequence - the
/// coordinator interleaves by position - while their `Local` payloads stay
/// per-card (the prep's absolute K/V row range above all).
fn marker(op: &CardOp) -> &'static str {
    match op {
        CardOp::Local(_) => "Local",
        CardOp::GatherK => "GatherK",
        CardOp::GatherV => "GatherV",
        CardOp::MixerSum => "MixerSum",
    }
}

/// Runs the block of `layer` on every card of `stack`. `ops[card]` is that
/// card's own op list (`CardKindOps`), one per card and all sharing the
/// same marker sequence; `mixers[card]` holds that card's parts, `ordinal`
/// the layer's state ordinal (the layer table's; the full-size per-card
/// states address their KV and delta rows at the single-device offsets),
/// `resid[card]` the view of the card's residual row (the op lists never
/// name the resid slots: the residual enters through `BlockIo`),
/// `admit_pos` the token position, and `kv_runs[card]` the card's absolute
/// K/V row range within the full row.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_card_block(
    stack: &CardStack,
    states: &[ResidentState],
    mixers: &[Mixers<'_>],
    layer: usize,
    ordinal: usize,
    ops: &[&[CardOp]],
    resid: &[DeviceRange<'_>],
    admit_pos: usize,
    kv_runs: &[std::ops::Range<usize>],
) -> Result<(), EngError> {
    let cards = stack.shards().len();
    if mixers.len() != cards || kv_runs.len() != cards || resid.len() != cards || ops.len() != cards
    {
        return Err(EngError::BadRequest(format!(
            "card block: {cards} cards, {} mixers, {} resid views, {} kv runs, {} op lists",
            mixers.len(),
            resid.len(),
            kv_runs.len(),
            ops.len()
        )));
    }
    for (card, list) in ops.iter().enumerate() {
        if list.len() != ops[0].len() {
            return Err(EngError::BadRequest(format!(
                "card block: card {card} has {} ops, card 0 has {}",
                list.len(),
                ops[0].len()
            )));
        }
        for (i, op) in list.iter().enumerate() {
            if marker(op) != marker(&ops[0][i]) {
                return Err(EngError::BadRequest(format!(
                    "card block: card {card} op {i} is {}, card 0 has {}",
                    marker(op),
                    marker(&ops[0][i])
                )));
            }
        }
    }
    for (i, op) in ops[0].iter().enumerate() {
        match op {
            CardOp::Local(_) => {
                for (card, mixer) in mixers.iter().enumerate() {
                    let CardOp::Local(block) = &ops[card][i] else {
                        unreachable!("the parity check pins Local markers by position");
                    };
                    mixer.run_local_op(
                        &stack.streams()[card],
                        &states[card],
                        layer,
                        ordinal,
                        BlockIo {
                            resid: resid[card],
                            admit_pos,
                        },
                        block,
                    )?;
                }
            }
            CardOp::GatherK | CardOp::GatherV => {
                let slot = match op {
                    CardOp::GatherK => Slot::KRows,
                    _ => Slot::VRows,
                };
                let total = kv_runs.iter().map(|run| run.len()).sum::<usize>();
                let mut parts = Vec::with_capacity(cards);
                let mut outs = Vec::with_capacity(cards);
                let mut statuses = Vec::with_capacity(cards);
                for (card, mixer) in mixers.iter().enumerate() {
                    let row = mixer.slot_view(slot)?;
                    parts.push(row.buffer().range(
                        row.offset() + kv_runs[card].start * F32,
                        kv_runs[card].len() * F32,
                    )?);
                    outs.push(row.buffer().range(row.offset(), total * F32)?);
                    statuses.push(stack.shards()[card].ring_status()?);
                }
                stack.all_gather_row(&parts, &outs, &statuses, kv_runs, total)?;
                if matches!(op, CardOp::GatherV) {
                    // The gather gate of the v1 failure model: both halves
                    // published before the append may touch the cache.
                    gate_the_gathers(stack)?;
                }
            }
            CardOp::MixerSum => {
                let hidden = mixers[0].slot_view(Slot::MixOut)?.bytes() / F32;
                let mut partials = Vec::with_capacity(cards);
                let mut outs = Vec::with_capacity(cards);
                let mut statuses = Vec::with_capacity(cards);
                for (card, mixer) in mixers.iter().enumerate() {
                    let row = mixer.slot_view(Slot::MixOut)?;
                    partials.push(row.buffer().range(row.offset(), row.bytes())?);
                    outs.push(row.buffer().range(row.offset(), row.bytes())?);
                    statuses.push(stack.shards()[card].ring_status()?);
                }
                stack.exchange_sum(
                    &partials,
                    &outs,
                    &statuses,
                    hidden,
                    crate::kernels::cuda::peer_ring::RingMode::F32,
                )?;
            }
        }
    }
    Ok(())
}

/// Runs the MoE block on every card of `stack`. `ops[card]` is that card's
/// [`CardMoeOp`] list; the lists share one marker sequence - `RouteBroadcast`,
/// `MoeSum` - while their `Local` payloads may differ (card 0 alone runs the
/// router). The driver walks each card with its own cursor: it queues every
/// `Local` op the cursor reaches before a marker on that card's stream
/// (the production `launch_op` over the card's own weights and buffers), and
/// when every cursor sits at the same ring marker it executes the exchange,
/// so a card's local launches always queue between the exchanges that fence
/// them on the one stream it owns.
///
/// * `RouteBroadcast`: ids, pick weights and the shared gate - the router's
///   whole output - ride three word broadcasts from card 0, so every card
///   then computes the same experts;
/// * `MoeSum`: the whole `expert_down` pick block and the `shared_out` row
///   are full-width partials (the card's down projection covers its
///   intermediate slice), summed in place - the picks ride one exchange
///   sized `top_k` hidden rows, the shared row another.
pub(super) fn run_card_moe_block(
    stack: &CardStack,
    weights: &[MoeLayerWeights<'_>],
    bufs: &[MoeBuffers<'_>],
    ops: &[&[CardMoeOp]],
    mut trace: Option<(&mut RouterTrace, usize)>,
) -> Result<(), EngError> {
    let cards = stack.shards().len();
    if weights.len() != cards || bufs.len() != cards || ops.len() != cards {
        return Err(EngError::BadRequest(format!(
            "card moe: {cards} cards, {} weight sets, {} buffer sets, {} op lists",
            weights.len(),
            bufs.len(),
            ops.len()
        )));
    }
    let markers = |ops: &[CardMoeOp]| -> Vec<CardMoeOp> {
        ops.iter()
            .copied()
            .filter(|op| !matches!(op, CardMoeOp::Local(_)))
            .collect()
    };
    for (card, list) in ops.iter().enumerate() {
        if markers(list) != markers(ops[0]) {
            return Err(EngError::BadRequest(format!(
                "card moe: card {card}'s marker sequence differs from card 0's"
            )));
        }
    }
    let mut statuses = Vec::with_capacity(cards);
    for card in 0..cards {
        statuses.push(stack.shards()[card].ring_status()?);
    }
    let mut at = vec![0usize; cards];
    loop {
        for card in 0..cards {
            while let Some(CardMoeOp::Local(local)) = ops[card].get(at[card]) {
                launch_op(
                    &Launch {
                        ctx: &stack.contexts()[card],
                        stream: &stack.streams()[card],
                    },
                    &weights[card],
                    &bufs[card],
                    *local,
                )?;
                if card == 0
                    && matches!(local, MoeOp::Router)
                    && let Some((trace, layer)) = trace.as_mut()
                {
                    trace.observe(*layer, &stack.streams()[card], &weights[card], &bufs[card]);
                }
                at[card] += 1;
            }
        }
        if at[0] == ops[0].len() {
            for (card, cursor) in at.iter().enumerate() {
                if *cursor != ops[card].len() {
                    return Err(EngError::BadRequest(format!(
                        "card moe: card {card} still has ops when card 0 is done"
                    )));
                }
            }
            return Ok(());
        }
        let exchange = ops[0][at[0]];
        for card in 1..cards {
            if ops[card].get(at[card]) != Some(&exchange) {
                return Err(EngError::BadRequest(format!(
                    "card moe: card {card} sits at {:?}, card 0 at {exchange:?}",
                    ops[card].get(at[card])
                )));
            }
        }
        match exchange {
            CardMoeOp::RouteBroadcast => {
                let word = |card: usize, which: usize| match which {
                    0 => bufs[card].route.ids,
                    1 => bufs[card].route.weights,
                    _ => bufs[card].route.shared_gate,
                };
                for which in 0..3 {
                    let count = word(0, which).bytes() / 4;
                    let outs: Vec<DeviceRange<'_>> =
                        (0..cards).map(|card| word(card, which)).collect();
                    stack.broadcast(0, word(0, which), &outs, &statuses, count)?;
                }
            }
            CardMoeOp::MoeSum => {
                let rows = bufs[0].expert.expert_down.bytes() / 4;
                let partials: Vec<DeviceRange<'_>> = (0..cards)
                    .map(|card| bufs[card].expert.expert_down)
                    .collect();
                let shared: Vec<DeviceRange<'_>> = (0..cards)
                    .map(|card| bufs[card].expert.shared_out)
                    .collect();
                let hidden = bufs[0].route.resid_in.bytes() / 4;
                if stack.combine_moe_sum() {
                    // Combine expert_down + shared_out under ONE mailbox sequence
                    // while preserving exact elementwise addition order.
                    stack.exchange_sum_pair(
                        &partials,
                        &shared,
                        &partials,
                        &shared,
                        &statuses,
                        rows,
                        hidden,
                        RingMode::F32,
                    )?;
                } else {
                    stack.exchange_sum(&partials, &partials, &statuses, rows, RingMode::F32)?;
                    stack.exchange_sum(&shared, &shared, &statuses, hidden, RingMode::F32)?;
                }
            }
            CardMoeOp::Local(_) => unreachable!("the local loop advanced every cursor"),
        }
        for cursor in at.iter_mut() {
            *cursor += 1;
        }
    }
}

/// Reads every card's ring status word and refuses - session-fatal, the
/// rig's rule - when any gather timed out or overflowed. The refusal
/// happens BEFORE the append queues, so a dead gather cannot write a
/// stale row into the replicated cache.
fn gate_the_gathers(stack: &CardStack) -> Result<(), EngError> {
    let mut words = Vec::with_capacity(stack.shards().len());
    for (card, shard) in stack.shards().iter().enumerate() {
        stack.streams()[card].synchronize()?;
        let mut bytes = [0u8; 4];
        shard
            .ring_word()
            .read_at(&stack.streams()[card], 0, &mut bytes)?;
        words.push(u32::from_le_bytes(bytes));
    }
    let folded = fold_ring_status(&words);
    if folded != 0 {
        return Err(EngError::BadRequest(format!(
            "card block: the K/V gather failed on the ring (status {folded}); \
             the session is dead and the cache was not appended"
        )));
    }
    Ok(())
}
