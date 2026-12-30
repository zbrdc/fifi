//! Qwen3.6 MoE step-plan mapping, multi-card op sequence, and re-exports of shared
//! [`crate::family::decode_step::moe_launch`].

use super::dims::StepDims;
use super::step_plan::{Phase, Slot};
use crate::EngError;
use crate::family::decode_step::launch::{Launch, MoeDims, RouteBufs};
use crate::family::decode_step::shard::ShardTable;

#[cfg(test)]
pub(super) use crate::family::decode_step::moe_launch::{
    BufferFacts, ExpertFacts, PackFacts, PackKind, ProjFacts, RangeFacts, RouteFacts,
    check_banked_block, router_shape, run_moe_block,
};
pub(super) use crate::family::decode_step::moe_launch::{
    ExpertBufs, MoeBuffers, MoeLayerWeights, MoeOp, Packs, StackFacts, StackWeights, WeightFacts,
    check_block, launch_op, moe_sequence, op_router, refuse, run_moe_block_marked,
};

impl MoeDims {
    pub(super) fn new(dims: &StepDims, rows: usize) -> Self {
        let moe = &dims.shape.moe;
        Self {
            rows,
            hidden: dims.shape.hidden,
            n_expert: moe.experts,
            top_k: moe.top_k,
            inter: moe.inter,
            shared_inter: moe.shared_inter,
        }
    }

    /// The block dims of `card` for a `table`-sharded model at `rows` rows. The intermediate
    /// widths become the card's slices of every expert's and the shared expert's gate/up rows
    /// (and the matching `down` columns). `hidden`, `n_expert`, and `top_k` stay full. Every
    /// card holds a slice of every expert. The ring broadcast replicates routing. The residual
    /// row is replicated.
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "staged for the multi-device step, its first production caller"
        )
    )]
    pub(super) fn for_card(
        dims: &StepDims,
        table: &ShardTable,
        card: usize,
        rows: usize,
    ) -> Result<Self, EngError> {
        let moe = &dims.shape.moe;
        Ok(Self {
            rows,
            hidden: dims.shape.hidden,
            n_expert: moe.experts,
            top_k: moe.top_k,
            inter: table.expert_inter(card)?.len(),
            shared_inter: table.shared_inter(card)?.len(),
        })
    }
}

/// One step of one card's MoE block: a local [`MoeOp`] launch or one of the block's two ring
/// exchanges. The sequence is the Native `moe_sequence` with the markers of `multi.rs`'s token plan
/// inserted. The local launches differ from the single device's only in the weights they read (the
/// card's expert rows). The launcher holds those weights, not this list.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum CardMoeOp {
    Local(MoeOp),
    /// After the router on card 0 (which runs it alone), its picks ride one broadcast.
    /// That broadcast carries `TopkId`, `TopkWeight`, and the shared gate. Thus every card then
    /// computes the same experts. Cards without the router receive here.
    RouteBroadcast,
    /// Before the combine: the ring sums every card's expert and shared down
    /// partials (`ExpertDown`, `SharedOut`) into the full values the combine
    /// folds into the replicated residual.
    MoeSum,
}

/// The card MoE sequence (Native weights). `runs_router` is true on card 0, the one card
/// that computes the picks. It is false on every other card, whose `RouteBroadcast` receives. Every
/// card runs the SAME ordered sequence of markers. The slot-reuse argument of the ring requires the
/// exchanges to align. The local ops between the markers are identical in kind and order.
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "staged for the multi-device step, its first production caller"
    )
)]
pub(super) fn moe_sequence_card(runs_router: bool) -> Vec<CardMoeOp> {
    let mut ops = Vec::with_capacity(12);
    if runs_router {
        ops.push(CardMoeOp::Local(MoeOp::Router));
    }
    ops.push(CardMoeOp::RouteBroadcast);
    for op in [
        MoeOp::ExpertGateQ,
        MoeOp::ExpertUpQ,
        MoeOp::SharedGateQ,
        MoeOp::SharedUpQ,
        MoeOp::SwigluSharedQ,
        MoeOp::SwigluExperts,
        MoeOp::ExpertDownQ,
        MoeOp::SharedDownQ,
    ] {
        ops.push(CardMoeOp::Local(op));
    }
    ops.push(CardMoeOp::MoeSum);
    ops.push(CardMoeOp::Local(MoeOp::Combine));
    ops
}

/// The arena slots one op reads and writes, and the phase it runs in. The status word is not an
/// arena slot: the router alone writes it, and this block never maps it.
pub(super) struct OpSlots {
    /// Slots that the op reads. They are live in the plan from `first` on.
    pub(super) reads: &'static [Slot],
    /// Slots that the op writes. They are live in the plan through `last`.
    pub(super) writes: &'static [Slot],
    /// The phase of `step_plan` the op runs in.
    pub(super) phase: usize,
}

/// The slots and phase of `op`. The pure view fixes the residual parity as `ResidA` in and `ResidB`
/// out. Both slots share one lifetime. The launcher takes the real ranges as data.
pub(super) fn op_slots(op: MoeOp) -> OpSlots {
    match op {
        MoeOp::Router => OpSlots {
            reads: &[Slot::NormRow, Slot::RouterLogits],
            writes: &[
                Slot::RouterLogits,
                Slot::TopkId,
                Slot::TopkWeight,
                Slot::SharedGate,
            ],
            phase: Phase::Route as usize,
        },
        MoeOp::ExpertGate(_) | MoeOp::ExpertUp(_) => OpSlots {
            reads: &[Slot::XfMoe, Slot::TopkId],
            writes: &[Slot::ExpertGu],
            phase: Phase::GateUp as usize,
        },
        MoeOp::SharedGate | MoeOp::SharedUp => OpSlots {
            reads: &[Slot::XfMoe],
            writes: &[Slot::SharedGu],
            phase: Phase::GateUp as usize,
        },
        MoeOp::SwigluShared => OpSlots {
            reads: &[Slot::SharedGu],
            writes: &[Slot::XfShared],
            phase: Phase::Swiglu as usize,
        },
        MoeOp::SwigluExpert(_) => OpSlots {
            reads: &[Slot::ExpertGu],
            writes: &[Slot::XfDown(0)],
            phase: Phase::Swiglu as usize,
        },
        MoeOp::ExpertDown(_) => OpSlots {
            reads: &[Slot::XfDown(0), Slot::TopkId],
            writes: &[Slot::ExpertDown],
            phase: Phase::Down as usize,
        },
        MoeOp::SharedDown => OpSlots {
            reads: &[Slot::XfShared],
            writes: &[Slot::SharedOut],
            phase: Phase::Down as usize,
        },
        MoeOp::Combine => OpSlots {
            reads: &[
                Slot::ResidA,
                Slot::ExpertDown,
                Slot::TopkWeight,
                Slot::SharedGate,
                Slot::SharedOut,
            ],
            writes: &[Slot::ResidB],
            phase: Phase::Combine as usize,
        },
        MoeOp::ExpertGateQ | MoeOp::ExpertUpQ | MoeOp::ExpertGluQ => OpSlots {
            reads: &[Slot::Q8Moe, Slot::TopkId],
            writes: &[Slot::ExpertGu],
            phase: Phase::GateUp as usize,
        },
        MoeOp::SharedGateQ | MoeOp::SharedUpQ => OpSlots {
            reads: &[Slot::Q8Moe],
            writes: &[Slot::SharedGu],
            phase: Phase::GateUp as usize,
        },
        MoeOp::SwigluSharedQ => OpSlots {
            reads: &[Slot::SharedGu],
            writes: &[Slot::Q8Shared],
            phase: Phase::Swiglu as usize,
        },
        MoeOp::SwigluExperts | MoeOp::SwigluExpertsGlu => OpSlots {
            reads: &[Slot::ExpertGu],
            writes: &[Slot::Q8Down],
            phase: Phase::Swiglu as usize,
        },
        MoeOp::ExpertDownQ => OpSlots {
            reads: &[Slot::Q8Down, Slot::TopkId],
            writes: &[Slot::ExpertDown],
            phase: Phase::Down as usize,
        },
        MoeOp::SharedDownQ => OpSlots {
            reads: &[Slot::Q8Shared],
            writes: &[Slot::SharedOut],
            phase: Phase::Down as usize,
        },
    }
}

pub(super) mod tiered;

#[cfg(test)]
mod tests;
