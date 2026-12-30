//! This module holds the pure groundwork for the multi-device decode driver. It defines the ordered
//! ring operations of one token and the fold of ring status words into the step poison rule. The
//! remaining Slice 3 work is the executor that runs this plan against per-device step shards. This
//! module states that contract where tests run without a device.
//!
//! Where each operation sits in the existing step, by the slots it moves:
//! - `EmbedBroadcast`: card 0 embeds the token. That card broadcasts the embedded row (the `Embed`
//!   op output in the residual slot) before layer 0.
//! - `KvGatherK`/`KvGatherV` (full-attention layers only): runs inside the mixer, after the K/V
//!   projections and before attention reads the cache. Two `all_gather_row` sequences replicate
//!   each card's new K and V slices into every card's full cache row for this position. The
//!   sequences use separate row slots. Only the new row moves. History never moves.
//! - `MixerSum`: runs at the mixer/MoE boundary. The exchange sums `Slot::MixOut` (the
//!   out-projection partial that the next norm consumes as its fused `delta`). Every card's norm
//!   then adds the full mixer output.
//! - `RouteBroadcast`: runs after the MoE router on card 0. The router's picks ride one broadcast.
//!   Every card then computes the same experts.
//! - `MoeSum`: runs inside the MoE block before `Combine`. It sums the expert and shared
//!   down-projection partials. Thus `Combine` folds full values into the replicated residual on
//!   every card.
//!
//! Every operation consumes exactly one ring sequence. The parity chain of
//! `kernels::cuda::peer_ring` covers mixed operation kinds. All operations queue on the one
//! per-device step stream. The slot reuse argument requires this single stream.
//!
//! # The coordinator invariant (one stream per card)
//!
//! Every card queues ALL of its work - its local kernels and its ring
//! participation (the publish of its partial and its wait for the peers')
//! - on ONE stream, in the global exchange order. The four properties the
//!   executor must preserve for each exchange:
//!
//! 1. The producer kernels precede the card's publish in that stream's order. The ring operation
//!    queues the publish on the PRODUCER's stream.
//! 2. No consumer reads an exchange result before every participant publishes. The mailbox sequence
//!    handshake enforces this on the device. The wait spins until the peer's slot carries the
//!    current sequence. Thus host submission order needs no cross-stream events.
//! 3. Nothing rewrites a partial range between its producer and its publish. Both sit in the one
//!    stream.
//! 4. Every card advances through the SAME exchange sequence, failures included. The
//!    marker-alignment tests of the card op lists pin the sequence. A timed-out wait still
//!    consumes its sequence slot.
//!
//! The chained-exchange device test of `peer_ring` pins the ordering half of this invariant
//! (producer -> publish and wait -> consumer, without host synchronization). The GatherV timeout
//! rig pins the failure half. A dead exchange folds to a session-fatal status.
//!
//! # The v1 failure model (session-fatal, documented)
//!
//! Two DIFFERENT guarantees, deliberately split:
//!
//! * NO CORRUPTED TOKEN IS RETURNED. Every card's ring status words fold into the token's fatal
//!   status at read-back, BEFORE sampling hands a token out. Any nonzero fold poisons the session
//!   irrevocably (no rollback, no state reuse).
//! * NO INVALID EXCHANGE RESULT IS CONSUMED, at the persistent-state boundary only. The host gates
//!   the gather pair (GatherK/GatherV) before the KV append queues. The append writes the
//!   replicated cache that later tokens read. The rig's `gathers_clean` check guards this boundary.
//!   Every OTHER exchange (sums, broadcasts, expert sums) feeds arena slots that live for the
//!   token. Thus v1 lets those waits' consumers run and relies on the end-of-token fold. Downstream
//!   kernels MAY consume the stale row of a failed exchange. This stays memory-safe by
//!   construction. The stale row is a previously-valid f32 row of the same slot shape.
//!   TIMEOUT_CYCLES bounds every wait (no unbounded spin). The poisoned session emits nothing
//!   further. Intermediate results of the failed token are garbage and never leave the step.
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
    /// The V half of the same row uses its own `all_gather_row` and its own sequence. K and V live
    /// in separate slots (`KRows` and `VRows`). One packed publication would need a per-card repack
    /// buffer and a multi-extent gather. Two sequences keep the existing transport unchanged. The
    /// append that consumes the row waits for BOTH sequences. A timeout on either poisons the token
    /// through the status fold.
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

/// The full ring sequence of one decoded token over `layers` (the step table's attention kinds, in
/// layer order). It has one embedding broadcast first. Then each layer has the mixer sum and the
/// MoE sum with a route broadcast between them. Each full-attention layer queues a K and a V gather
/// before its mixer sum. Those gathers take two sequences (see [`TokenOp::KvGatherV`]).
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

/// The step-status bit a ring timeout folds to. Ring bits 1 and 2 already mean other faults in the
/// step status word. Thus ring outcomes fold to fresh bits. Any nonzero status poisons the state
/// (`state.rs`). That rule makes every fold result a poisoned token. A timed-out or overflowed
/// exchange can never leave a usable row behind.
pub(crate) const STEP_RING_TIMEOUT: u32 = 16;
/// The step-status bit a ring overflow folds to.
pub(crate) const STEP_RING_OVERFLOW: u32 = 32;
/// The step-status bit any other (future) ring status bit folds to.
pub(crate) const STEP_RING_UNKNOWN: u32 = 64;

/// Folds every device's ring status word of one token into one step status word. Zero in produces
/// zero out. Any timeout, overflow, or unknown ring bit on any device sets its step bit. Thus the
/// existing readback poisons the state before any caller uses the token's row.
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
}
