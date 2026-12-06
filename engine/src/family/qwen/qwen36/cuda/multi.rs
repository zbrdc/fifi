//! The multi-device decode driver's pure groundwork: the ring operations
//! one token performs, in order, and how ring status words fold into the
//! step's poison rule. The executor that runs this plan against per-device
//! step shards is the remaining Slice 3 work; this module is its contract,
//! stated where it can be tested without a device.
//!
//! Where each operation sits in the existing step, by the slots it moves:
//! - `EmbedBroadcast`: card 0 embeds the token; the embedded row (the
//!   `Embed` op's output in the residual slot) is broadcast before layer 0.
//! - `KvGatherK`/`KvGatherV` (full-attention layers only): inside the
//!   mixer, after the K/V projections and before attention reads the
//!   cache — each card's new K and V slices are replicated into every
//!   card's full cache row for this position, as two `all_gather_row`
//!   sequences over the separate row slots. Only the new row moves;
//!   history never does.
//! - `MixerSum`: at the mixer/MoE boundary, the exchange sums
//!   `Slot::MixOut` — the out-projection partial the next norm consumes as
//!   its fused `delta` — so every card's norm adds the full mixer output.
//! - `RouteBroadcast`: after the MoE router on card 0, its picks ride one
//!   broadcast; every card then computes the same experts.
//! - `MoeSum`: inside the MoE block before `Combine`, over the expert and
//!   shared down-projection partials, so `Combine` folds full values into
//!   the replicated residual on every card.
//!
//! Every operation consumes exactly one ring sequence (the parity chain
//! of `kernels::cuda::peer_ring` covers mixed operation kinds), and all of
//! them queue on the one per-device step stream, which is what the slot
//! reuse argument requires.
//!
//! # The coordinator invariant (one stream per card)
//!
//! Every card queues ALL of its work - its local kernels and its ring
//! participation (the publish of its partial and its wait for the peers')
//! - on ONE stream, in the global exchange order. The four properties the
//!   executor must preserve for each exchange:
//!
//! 1. The producer kernels precede the card's publish in that stream's order (the publish is queued on the PRODUCER's stream, inside the ring operation).
//! 2. No consumer reads an exchange's result before every participant
//!    published: the mailbox sequence handshake enforces this on the
//!    device - the wait spins until the peer's slot carries the current
//!    sequence - so host submission order needs no cross-stream events.
//! 3. A partial range is never rewritten between its producer and its
//!    publish: both sit in the one stream.
//! 4. Every card advances through the SAME exchange sequence, failures
//!    included (the marker-alignment tests of the card op lists pin the
//!    sequence; a timed-out wait still consumes its sequence slot).
//!
//! The chained-exchange device test of `peer_ring` pins the ordering half
//! of this invariant (producer -> publish and wait -> consumer, without
//! host synchronization); the GatherV timeout rig pins the failure half
//! (a dead exchange folds to a session-fatal status).
//!
//! # The v1 failure model (session-fatal, documented)
//!
//! Two DIFFERENT guarantees, deliberately split:
//!
//! * NO CORRUPTED TOKEN IS RETURNED. Every card's ring status words fold
//!   into the token's fatal status at read-back, BEFORE sampling hands a
//!   token out; any nonzero fold poisons the session irrevocably (no
//!   rollback, no state reuse).
//! * NO INVALID EXCHANGE RESULT IS CONSUMED - only at the persistent-state
//!   boundary. The gather pair (GatherK/GatherV) is gated HOST-side before
//!   the KV append queues, because the append writes the replicated cache
//!   that later tokens read: the rig's `gathers_clean` check. Every OTHER
//!   exchange (sums, broadcasts, expert sums) feeds arena slots that live
//!   for the token, so v1 lets its wait's consumers run and relies on the
//!   end-of-token fold: downstream kernels MAY consume the stale row of a
//!   failed exchange. This is memory-safe by construction - the stale row
//!   is a previously-valid f32 row of the same slot shape, every wait is
//!   bounded by TIMEOUT_CYCLES (no unbounded spin), and the poisoned
//!   session can emit nothing further - but intermediate results of the
//!   failed token are garbage and are never exposed.
//!
//! Do NOT read the second bullet as "stale results are harmless": they are
//! harmless only because the session dies. A future non-fatal executor
//! needs device-side status guards before each dependent kernel instead.

#![cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "staged for the two-device executor, which runs this plan per token"
    )
)]

use crate::family::AttentionKind;
use crate::kernels::cuda::peer_ring::{STATUS_OVERFLOW, STATUS_TIMEOUT};

/// One ring operation of a token, in execution order. `layer` is the
/// absolute layer index the operation belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TokenOp {
    EmbedBroadcast,
    /// The K half of a full-attention layer's new cache row: one
    /// `all_gather_row` over the card's post-RoPE K slice, one sequence.
    KvGatherK {
        layer: usize,
    },
    /// The V half of the same row: its own `all_gather_row` and its own
    /// sequence. K and V live in separate slots (`KRows` and `VRows`), so
    /// one packed publication would need a per-card repack buffer and a
    /// multi-extent gather; two sequences keep the existing transport
    /// unchanged. The append that consumes the row waits for BOTH, so a
    /// timeout on either poisons the token through the status fold.
    KvGatherV {
        layer: usize,
    },
    MixerSum {
        layer: usize,
    },
    RouteBroadcast {
        layer: usize,
    },
    MoeSum {
        layer: usize,
    },
}

/// The full ring sequence of one decoded token over `layers` (the step
/// table's attention kinds, in layer order): one embedding broadcast,
/// then per layer the mixer sum and the MoE sum with a route broadcast
/// between them, and inside each full-attention layer a K and a V gather
/// (two sequences; see [`TokenOp::KvGatherV`]) queued before that layer's
/// mixer sum.
/// Runtime `PeerRing` barrier sequences executed per decoded token:
/// when `combine_moe_sum` is false, `MoeSum` executes two separate
/// `exchange_sum` calls (`expert_down` and `shared_out`) per layer (`181` vs
/// `141` on Qwen3.6-35B-A3B); when true, both share one sequence (`-40`
/// barriers, matching `exchange_plan` 1:1 at `141` sequences). Note that
/// `RouteBroadcast` internally runs 3 sequential broadcasts and is counted here
/// as one logical op per layer, identical across both modes.
pub(crate) fn runtime_moe_and_ring_sequences(
    layers: &[AttentionKind],
    combine_moe_sum: bool,
) -> (usize, usize) {
    let ops = exchange_plan(layers);
    let moe_ops = ops
        .iter()
        .filter(|op| matches!(op, TokenOp::MoeSum { .. }))
        .count();
    let moe_sequences = if combine_moe_sum {
        moe_ops
    } else {
        moe_ops * 2
    };
    let total_sequences = ops.len() + (moe_sequences - moe_ops);
    (moe_sequences, total_sequences)
}

pub(crate) fn exchange_plan(layers: &[AttentionKind]) -> Vec<TokenOp> {
    let mut ops = Vec::with_capacity(1 + layers.len() * 3 + 20);
    ops.push(TokenOp::EmbedBroadcast);
    for (layer, &kind) in layers.iter().enumerate() {
        if kind == AttentionKind::Full {
            ops.push(TokenOp::KvGatherK { layer });
            ops.push(TokenOp::KvGatherV { layer });
        }
        ops.push(TokenOp::MixerSum { layer });
        ops.push(TokenOp::RouteBroadcast { layer });
        ops.push(TokenOp::MoeSum { layer });
    }
    ops
}

/// The step-status bit a ring timeout folds to. Ring bits 1 and 2 already
/// mean other faults in the step status word, so ring outcomes fold to
/// fresh bits; the step's rule that any nonzero status poisons the state
/// (`state.rs`) makes every fold result a poisoned token, which is the
/// enforcement: a timed-out or overflowed exchange can never leave a
/// usable row behind it.
pub(crate) const STEP_RING_TIMEOUT: u32 = 16;
/// The step-status bit a ring overflow folds to.
pub(crate) const STEP_RING_OVERFLOW: u32 = 32;
/// The step-status bit any other (future) ring status bit folds to.
pub(crate) const STEP_RING_UNKNOWN: u32 = 64;

/// Folds every device's ring status word of one token into one step
/// status word. Zero in, zero out; any timeout, overflow, or unknown ring
/// bit on any device sets its step bit, so the existing readback poisons
/// the state before the token's row can be used.
pub(crate) fn fold_ring_status(words: &[u32]) -> u32 {
    let mut folded = 0u32;
    for &word in words {
        if word & STATUS_TIMEOUT != 0 {
            folded |= STEP_RING_TIMEOUT;
        }
        if word & STATUS_OVERFLOW != 0 {
            folded |= STEP_RING_OVERFLOW;
        }
        if word & !(STATUS_TIMEOUT | STATUS_OVERFLOW) != 0 {
            folded |= STEP_RING_UNKNOWN;
        }
    }
    folded
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::family::spec::QWEN3_6_35B_A3B;

    #[test]
    fn the_exchange_plan_counts_one_sequence_per_operation() {
        let layers: Vec<AttentionKind> = QWEN3_6_35B_A3B.layers_attention.to_vec();
        let ops = exchange_plan(&layers);
        // 1 embed + 40 layers * (mixer + route + moe) + 10 full layers' K and
        // V gathers (two sequences each).
        assert_eq!(ops.len(), 141);
        assert_eq!(ops[0], TokenOp::EmbedBroadcast);
        // Layer order is absolute and each layer's operations stay in order:
        // a full layer's gathers precede its mixer sum, K before V.
        let mut last_layer = 0usize;
        for op in &ops[1..] {
            let layer = match *op {
                TokenOp::KvGatherK { layer }
                | TokenOp::KvGatherV { layer }
                | TokenOp::MixerSum { layer }
                | TokenOp::RouteBroadcast { layer }
                | TokenOp::MoeSum { layer } => layer,
                TokenOp::EmbedBroadcast => unreachable!("one embed broadcast"),
            };
            assert!(layer >= last_layer, "ops leave layer order at {op:?}");
            last_layer = layer;
        }
        let k_gathers = ops
            .iter()
            .filter(|op| matches!(op, TokenOp::KvGatherK { .. }))
            .count();
        let v_gathers = ops
            .iter()
            .filter(|op| matches!(op, TokenOp::KvGatherV { .. }))
            .count();
        assert_eq!((k_gathers, v_gathers), (10, 10));
        // First full layer of the 3+1 pattern is absolute layer 3, K first.
        assert_eq!(
            ops.iter()
                .find(|op| matches!(op, TokenOp::KvGatherK { .. })),
            Some(&TokenOp::KvGatherK { layer: 3 })
        );
        assert_eq!(
            ops.iter()
                .find(|op| matches!(op, TokenOp::KvGatherV { .. })),
            Some(&TokenOp::KvGatherV { layer: 3 })
        );
    }

    #[test]
    fn ring_status_folds_to_poison_bits_and_clean_words_stay_clean() {
        assert_eq!(fold_ring_status(&[]), 0);
        assert_eq!(fold_ring_status(&[0, 0]), 0);
        assert_eq!(fold_ring_status(&[STATUS_TIMEOUT, 0]), STEP_RING_TIMEOUT);
        assert_eq!(fold_ring_status(&[0, STATUS_OVERFLOW]), STEP_RING_OVERFLOW);
        assert_eq!(
            fold_ring_status(&[STATUS_TIMEOUT | STATUS_OVERFLOW]),
            STEP_RING_TIMEOUT | STEP_RING_OVERFLOW
        );
        assert_eq!(fold_ring_status(&[0x8000]), STEP_RING_UNKNOWN);
        // Every nonzero fold is a poison under the step's any-nonzero rule,
        // and ring bits never alias the step's own 1/2/4/8 meanings.
        for word in [1u32, 2, 3, 0xFFFF] {
            let folded = fold_ring_status(&[word]);
            assert_ne!(folded, 0);
            assert_eq!(folded & 0b1111, 0, "ring bits must not alias step bits");
        }
    }

    #[test]
    fn combining_moe_sum_saves_forty_ring_barriers_per_token() {
        let layers: Vec<AttentionKind> = QWEN3_6_35B_A3B.layers_attention.to_vec();
        let (moe_split, seq_split) = runtime_moe_and_ring_sequences(&layers, false);
        let (moe_combined, seq_combined) = runtime_moe_and_ring_sequences(&layers, true);
        assert_eq!((moe_split, seq_split), (80, 181));
        assert_eq!((moe_combined, seq_combined), (40, 141));
        assert_eq!(seq_split - seq_combined, layers.len());
    }
}
