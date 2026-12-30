//! The chunk layer loop of chunked prefill: stages P1 and 1-17 of one prefill chunk on the state's
//! owning stream. FP16 and staged KV8 attention are enqueue-only. Unstaged KV8 uses blocking
//! causal-length writes before each native attention tile.
//!
//! The chunked-prefill driver admits the chunk, allocates the arena from
//! [`super::prefill_plan::chunk_tensors`], and fills the attention `part` buffer. It also
//! uploads the ids and owns the protocol around [`run_chunk_body`]. This module holds the slot
//! views, the checked chunk rows, the pure call-shape builders, the stage lists, the constructor
//! checks, and the stage functions. No function here allocates device memory, reads a device
//! word, or records an event. The one exception is the serve-phase hook of
//! [`phase_timing::serve`], which records timing events only while `FIFI_Q36_SERVE_PHASE` arms
//! it. KV8 attention tiles update one device word with `write_at`, which waits for the owning
//! stream. The body also calls [`super::state::ResidentState::check_chunk`].
use crate::family::decode_step::layer_table::LayerTable;

use super::{
    card_expert_timing::RoutedTiming,
    dims::{KvMode, StepDims},
    mixer::tail_extent,
    mixer_shapes::{attn_q8_shape, delta_shape, kv8_shape},
    mixer_weights::{DenseWeight, LayerWeights, MixerWeights},
    moe::{MoeLayerWeights, StackWeights},
    prefill_driver::Kv8Staging,
    prefill_plan::{ChunkSlot, Phase},
    sparse_exec::SparseExec,
    state::ResidentState,
    tiered_step::TieredRuntime,
};
use crate::family::decode_step::hadamard as kv_hadamard;
use crate::family::decode_step::launch::{Launch, MoeDims};
use crate::family::decode_step::mixer_geometry::MixerGeometry;
use crate::family::decode_step::shapes::{chunk_combine_shape, routed_swiglu, shared_swiglu};
use crate::family::decode_step::state_layout::Plane;
use crate::family::project::cuda::WeightLayout;
use crate::family::spec::AttentionKind;
use crate::family::state_words::Word;
pub(super) use crate::kernels::cuda::prefill::grouped::Q8Cursor;
use crate::{
    EngError,
    family::{gguf_model::Role, yarn_policy::inv_freq_range},
    kernels::cuda::{
        ArenaTensor, DeviceArena, DeviceBuffer, DeviceRange, NativeWeight, plan_arena,
        prefill::{
            attn_prefill::{
                AttnKvStorage, AttnPrefillCall, AttnPrefillSegment, AttnPrefillShape,
                CPF_ATTN_MAX_SPLITS, CPF_ATTN_MIN_KEYS, CPF_ATTN_PART_CAP, CPF_ATTN_Q_TILE,
                CpfAttnGeometry, CpfAttnPlan, CpfAttnSpan, CpfAttnSplit, cpf_attn_launch_plan,
                cpf_attn_part_bytes, kv8_plane_view,
            },
            attn_prep_chunk::{AttnPrepChunkCall, AttnPrepChunkShape, PrepChunkMode},
            gdn_scan_seq::{GDN_SCAN_EPS, GdnScanSeqCall, ScanShape, ScanWeights},
            gemm_q::{
                GemmQBuildIdsCall, GemmQDenseNativeCall, GemmQIds, GemmQIdsOut, GemmQIdsShape,
                GemmQQuantizeCall, HostIds, M_MAX, dense_gemm_q_serves, gemm_q_fixup_bytes_for_sm,
            },
            grouped::{RoutedQuant, RoutedX, routed_gemm},
            kv8_dequant::{Kv8DequantCall, Kv8DequantShape},
            swiglu_rows::SwigluRowsCall,
        },
        resident::{
            add_norm_pack::AddNormCall,
            attn_decode::{AttnSpan, AttnSplit},
            attn_decode_q8::{AttnDecodeQ8Call, attn_q8_part_bytes},
            attn_prep::{RopeParams, SlotMode},
            embed::EmbedNativeCall,
            gdn_conv::{ConvCall, ConvShape},
            gdn_delta::{DeltaShape, DeltaWeights},
            matvec_q::QuantType,
            moe_combine::{CombineCall, CombineOut, SharedTerm},
            multi_row::{
                Append16MultiCall, AppendMultiCall, ConvMultiCall, DecodeMultiCall, DeltaMultiCall,
                KvRows, PrepMultiCall, StateRows,
            },
            router::{RouterCall, RouterOut, RouterShape, RouterWeights},
            sparse_sketch::{SparseSketchData, SparseSketchShape},
        },
    },
};

#[cfg(test)]
use kernel_diagnostics::{
    diagnostic_dense, diagnostic_dense_input, diagnostic_routed, diagnostic_shared,
};

/// Every slot of the chunk arena appears exactly once, in `chunk_tensors` order. The view checks
/// take the arena as the plan of this exact set. Thus a slot added to the plan without this module
/// fails [`super::prefill_tests`].
pub(super) const ALL_SLOTS: [ChunkSlot; 35] = [
    ChunkSlot::Hidden,
    ChunkSlot::IdsTok,
    ChunkSlot::X,
    ChunkSlot::XfA,
    ChunkSlot::Q8X,
    ChunkSlot::Delta,
    ChunkSlot::X2,
    ChunkSlot::XfF,
    ChunkSlot::Fixup,
    ChunkSlot::ProjD,
    ChunkSlot::ConvOut,
    ChunkSlot::OOut,
    ChunkSlot::Q8OD,
    ChunkSlot::ProjA,
    ChunkSlot::Q,
    ChunkSlot::AttnOut,
    ChunkSlot::Q8OA,
    ChunkSlot::Logits,
    ChunkSlot::TopkId,
    ChunkSlot::TopkWeight,
    ChunkSlot::SharedGate,
    ChunkSlot::Q8X2,
    ChunkSlot::GuSh,
    ChunkSlot::ActSh,
    ChunkSlot::Q8Ash,
    ChunkSlot::ShOut,
    ChunkSlot::IdsG,
    ChunkSlot::IdsSrc1,
    ChunkSlot::IdsDst,
    ChunkSlot::ExpertBounds,
    ChunkSlot::Q8S,
    ChunkSlot::Gu,
    ChunkSlot::Act,
    ChunkSlot::Q8Act,
    ChunkSlot::Down,
];

/// The rows of one chunk: `m` rows at positions `p0..p0 + m` of a session whose arena was planned
/// for `m_sess` rows. The constructor builds the chunk against the caller's `cap` and `m_sess`. The
/// body re-checks the state's own cap (a chunk built against a larger cap than the state's).
#[derive(Debug, Clone, Copy)]
pub(crate) struct ChunkRows {
    p0: usize,
    m: usize,
}

impl ChunkRows {
    /// Guards, in order. (R1) `m` in `1..=m_sess`. (R2) `p0 + m` must not overflow. (R3)
    /// `p0 + m <= cap`, else `ContextLimit`.
    pub(super) fn new(p0: usize, m: usize, cap: usize, m_sess: usize) -> Result<Self, EngError> {
        if m == 0 || m > m_sess {
            return Err(EngError::BadRequest(format!(
                "prefill chunk: rows: {m} rows of a session planned for {m_sess}"
            )));
        }
        let end = p0.checked_add(m).ok_or_else(|| {
            EngError::BadRequest("prefill chunk: rows: p0 + m overflows".to_owned())
        })?;
        if end > cap {
            return Err(EngError::ContextLimit(format!(
                "prefill chunk: rows: p0 {p0} + m {m} passes the context cap {cap}"
            )));
        }
        Ok(Self { p0, m })
    }

    pub(super) fn p0(&self) -> usize {
        self.p0
    }

    pub(super) fn m(&self) -> usize {
        self.m
    }

    pub(super) fn end(&self) -> usize {
        self.p0 + self.m
    }
}

pub(super) fn slot_position(slots: &[ChunkSlot], slot: ChunkSlot) -> Result<usize, EngError> {
    slots
        .iter()
        .position(|known| *known == slot)
        .ok_or_else(|| not_a_view(slot))
}

/// One refusal text for the list lookup and the view lookup.
fn not_a_view(slot: ChunkSlot) -> EngError {
    EngError::BadRequest(format!("prefill chunk: slots: {slot:?} is not a view"))
}

/// (V1) The arena holds exactly the list's tensors. (V2) No slot appears twice. (V3) Every slot of
/// [`ALL_SLOTS`] is present, and no slot beyond them. Only a card plan (`card: true`) may
/// additionally carry `Zero`. A single-device plan is refused even with it. The order is binding:
/// every refusal names its guard.
pub(super) fn check_view_list(
    arena_len: usize,
    slots: &[ChunkSlot],
    card: bool,
) -> Result<(), EngError> {
    if arena_len != slots.len() {
        return Err(EngError::BadRequest(format!(
            "prefill chunk: slots: the arena holds {arena_len} tensors, the list {}",
            slots.len()
        )));
    }
    for (index, slot) in slots.iter().enumerate() {
        if slots[..index].contains(slot) {
            return Err(EngError::BadRequest(format!(
                "prefill chunk: slots: {slot:?} appears twice"
            )));
        }
    }
    let required = &ALL_SLOTS;
    for slot in required {
        if !slots.contains(slot) {
            return Err(EngError::BadRequest(format!(
                "prefill chunk: slots: {slot:?} is missing"
            )));
        }
    }
    if let Some(extra) = slots
        .iter()
        .find(|slot| !required.contains(slot) && !(card && **slot == ChunkSlot::Zero))
    {
        return Err(EngError::BadRequest(format!(
            "prefill chunk: slots: {extra:?} does not belong to this arena"
        )));
    }
    Ok(())
}

/// (V4) After [`check_view_list`], each view sits exactly where `plan_arena` puts the list's
/// tensors. Thus the arena IS the plan of this list, and the lifetimes the plan honoured are
/// the list's. A bytes check alone cannot see two same-size slots in swapped order. The offset
/// half can.
pub(super) fn check_view_layout(
    list: &[(ChunkSlot, ArenaTensor)],
    actual: &[(usize, usize)],
) -> Result<(), EngError> {
    let tensors: Vec<ArenaTensor> = list.iter().map(|(_, tensor)| *tensor).collect();
    let plan = plan_arena(&tensors)?;
    for (index, (slot, tensor)) in list.iter().enumerate() {
        let (planned, bytes) = (plan.offsets[index], tensor.bytes);
        let (offset, view_bytes) = actual[index];
        if (planned, bytes) != (offset, view_bytes) {
            return Err(EngError::BadRequest(format!(
                "prefill chunk: slots: {slot:?} is planned at {planned} with {bytes} bytes, \
                 the arena view is at {offset} with {view_bytes} bytes"
            )));
        }
    }
    Ok(())
}

/// The arena views of one chunk's slots: built from the same `chunk_tensors` list the arena was
/// planned from, slots and tensors together.
#[derive(Clone)]
pub(super) struct ChunkViews<'a> {
    views: Vec<(ChunkSlot, DeviceRange<'a>)>,
}

impl<'a> ChunkViews<'a> {
    /// Runs [`check_view_list`], reads every view `arena.tensor(i)` and runs
    /// [`check_view_layout`] against the plan of the list itself.
    pub(super) fn new(
        list: &[(ChunkSlot, ArenaTensor)],
        arena: &'a DeviceArena,
    ) -> Result<Self, EngError> {
        Self::check(list, arena, false)
    }

    /// Card variant: the plan may carry [`ChunkSlot::Zero`]. Single-device plans are refused.
    pub(super) fn new_card(
        list: &[(ChunkSlot, ArenaTensor)],
        arena: &'a DeviceArena,
    ) -> Result<Self, EngError> {
        Self::check(list, arena, true)
    }

    fn check(
        list: &[(ChunkSlot, ArenaTensor)],
        arena: &'a DeviceArena,
        card: bool,
    ) -> Result<Self, EngError> {
        let slots: Vec<ChunkSlot> = list.iter().map(|(slot, _)| *slot).collect();
        check_view_list(arena.len(), &slots, card)?;
        let mut views = Vec::with_capacity(list.len());
        let mut actual = Vec::with_capacity(list.len());
        for (index, (slot, _)) in list.iter().enumerate() {
            let view = arena.tensor(index)?;
            actual.push((view.offset(), view.bytes()));
            views.push((*slot, view));
        }
        check_view_layout(list, &actual)?;
        Ok(Self { views })
    }

    /// The arena view of `slot`, with the refusal of [`slot_position`] but without a list of the
    /// slots. The stage functions call this a few thousand times per chunk.
    pub(super) fn get(&self, slot: ChunkSlot) -> Result<DeviceRange<'a>, EngError> {
        self.views
            .iter()
            .find(|(held, _)| *held == slot)
            .map(|(_, view)| *view)
            .ok_or_else(|| not_a_view(slot))
    }

    /// The rig seam (the `MixerWeights::from_layers` precedent): views without a list or
    /// layout check, so a device rig can pass only the slots it uses.
    #[cfg(test)]
    pub(super) fn from_ranges(views: Vec<(ChunkSlot, DeviceRange<'a>)>) -> Self {
        Self { views }
    }
}

/// The stages of one mixer layer of a chunk, in launch order. `NormA`, `QuantA`, `NormF`, `Route`,
/// and `Moe` are shared between the two kinds. The `Moe*` variants are timing-event labels recorded
/// inside the tiered MoE arm, never stage-loop entries. The shared prefix groups them.
#[allow(clippy::enum_variant_names)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Stage {
    NormA,
    QuantA,
    DeltaProj,
    Conv,
    Scan,
    QuantDOut,
    SsmOut,
    AttnProj,
    Prep,
    Flash,
    QuantAOut,
    AttnOut,
    NormF,
    Route,
    /// The whole MoE section in the stage loop's terms. The tiered arm records the finer Moe* marks
    /// inside it.
    Moe,
    MoeStart,
    MoeShared,
    MoeStage,
    MoeScatter,
    MoeBankUp,
    MoeColdUp,
    MoeSwiglu,
    MoeGather,
    MoeBankDown,
    MoeColdDown,
    MoeCombine,
}

/// The stages of the Resident MoE arm (10-17), in launch order. The order is binding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum MoeStage {
    SharedQuant,
    SharedGate,
    SharedUp,
    SharedSwiglu,
    SharedDownQuant,
    SharedDown,
    Ids,
    Scatter,
    Gate,
    Up,
    Swiglu,
    GatherQuant,
    Down,
    Combine,
}

/// The stage list of one layer of `kind`. Any other kind refuses `prefill chunk: kind`.
pub(super) fn layer_stages(kind: AttentionKind) -> Result<Vec<Stage>, EngError> {
    match kind {
        AttentionKind::DeltaNet => Ok(vec![
            Stage::NormA,
            Stage::QuantA,
            Stage::DeltaProj,
            Stage::Conv,
            Stage::Scan,
            Stage::QuantDOut,
            Stage::SsmOut,
            Stage::NormF,
            Stage::Route,
            Stage::Moe,
        ]),
        AttentionKind::Full => Ok(vec![
            Stage::NormA,
            Stage::QuantA,
            Stage::AttnProj,
            Stage::Prep,
            Stage::Flash,
            Stage::QuantAOut,
            Stage::AttnOut,
            Stage::NormF,
            Stage::Route,
            Stage::Moe,
        ]),
        AttentionKind::Qsa => Err(EngError::BadRequest(
            "prefill chunk: kind: the Qsa mixer has no chunk stage list".to_owned(),
        )),
        AttentionKind::Sliding => Err(EngError::BadRequest(
            "prefill chunk: kind: the Sliding mixer has no chunk stage list".to_owned(),
        )),
    }
}

/// The stage list of the Resident MoE arm (10a-f, 11-17).
pub(super) fn resident_moe_stages() -> [MoeStage; 14] {
    [
        MoeStage::SharedQuant,
        MoeStage::SharedGate,
        MoeStage::SharedUp,
        MoeStage::SharedSwiglu,
        MoeStage::SharedDownQuant,
        MoeStage::SharedDown,
        MoeStage::Ids,
        MoeStage::Scatter,
        MoeStage::Gate,
        MoeStage::Up,
        MoeStage::Swiglu,
        MoeStage::GatherQuant,
        MoeStage::Down,
        MoeStage::Combine,
    ]
}

/// The phase and slot columns of stage P1 (the embedding, before layer 0).
pub(super) const EMBED_PHASE: Phase = Phase::Embed;
pub(super) const EMBED_SLOTS: (&[ChunkSlot], &[ChunkSlot]) =
    (&[ChunkSlot::IdsTok], &[ChunkSlot::Hidden]);

/// The phase a stage runs at. `Moe` runs at the block's first phase, `Shared`.
pub(super) fn stage_phase(stage: Stage) -> Phase {
    match stage {
        Stage::NormA => Phase::NormA,
        Stage::QuantA => Phase::QuantA,
        Stage::DeltaProj => Phase::DProj,
        Stage::Conv => Phase::DConv,
        Stage::Scan => Phase::DScan,
        Stage::QuantDOut => Phase::DQuant,
        Stage::SsmOut => Phase::DOut,
        Stage::AttnProj => Phase::AProj,
        Stage::Prep => Phase::APrep,
        Stage::Flash => Phase::AFlash,
        Stage::QuantAOut => Phase::AQuant,
        Stage::AttnOut => Phase::AOut,
        Stage::NormF => Phase::NormF,
        Stage::Route => Phase::Route,
        Stage::Moe => Phase::Shared,
        // Timing-event labels only (recorded inside the tiered MoE arm); they never
        // drive a phase, they inherit the MoE section's.
        Stage::MoeStart
        | Stage::MoeShared
        | Stage::MoeStage
        | Stage::MoeScatter
        | Stage::MoeBankUp
        | Stage::MoeColdUp
        | Stage::MoeSwiglu
        | Stage::MoeGather
        | Stage::MoeBankDown
        | Stage::MoeColdDown
        | Stage::MoeCombine => Phase::Shared,
    }
}

pub(super) fn moe_stage_phase(stage: MoeStage) -> Phase {
    match stage {
        MoeStage::SharedQuant
        | MoeStage::SharedGate
        | MoeStage::SharedUp
        | MoeStage::SharedSwiglu
        | MoeStage::SharedDownQuant
        | MoeStage::SharedDown => Phase::Shared,
        MoeStage::Ids => Phase::Ids,
        MoeStage::Scatter => Phase::Scatter,
        MoeStage::Gate | MoeStage::Up => Phase::GateUp,
        MoeStage::Swiglu => Phase::Swiglu,
        MoeStage::GatherQuant => Phase::QuantAct,
        MoeStage::Down => Phase::Down,
        MoeStage::Combine => Phase::Combine,
    }
}

/// The arena slots a stage reads and writes. The persistent state, the weights, and `part` are not
/// arena slots.
pub(super) fn stage_slots(stage: Stage) -> (&'static [ChunkSlot], &'static [ChunkSlot]) {
    match stage {
        Stage::NormA => (
            &[ChunkSlot::Hidden],
            &[ChunkSlot::Hidden, ChunkSlot::XfA, ChunkSlot::X],
        ),
        Stage::QuantA => (&[ChunkSlot::X], &[ChunkSlot::Q8X]),
        // A projection on the dequantizing GEMM reads the f32 rows (`X`, `OOut`, `AttnOut`) where a
        // vendored one reads the q8_1 pack, so a slot a stage may read through either is declared:
        // the arena planner never lets another slot reuse it before the stage ran.
        Stage::DeltaProj => (
            &[ChunkSlot::Q8X, ChunkSlot::X],
            &[ChunkSlot::ProjD, ChunkSlot::Fixup],
        ),
        Stage::Conv => (&[ChunkSlot::ProjD], &[ChunkSlot::ConvOut]),
        Stage::Scan => (&[ChunkSlot::ConvOut, ChunkSlot::ProjD], &[ChunkSlot::OOut]),
        Stage::QuantDOut => (&[ChunkSlot::OOut], &[ChunkSlot::Q8OD]),
        Stage::SsmOut => (
            &[ChunkSlot::Q8OD, ChunkSlot::OOut],
            &[ChunkSlot::Delta, ChunkSlot::Fixup],
        ),
        Stage::AttnProj => (
            &[ChunkSlot::Q8X, ChunkSlot::X],
            &[ChunkSlot::ProjA, ChunkSlot::Fixup],
        ),
        Stage::Prep => (&[ChunkSlot::ProjA], &[ChunkSlot::Q]),
        Stage::Flash => (&[ChunkSlot::Q, ChunkSlot::ProjA], &[ChunkSlot::AttnOut]),
        Stage::QuantAOut => (&[ChunkSlot::AttnOut], &[ChunkSlot::Q8OA]),
        Stage::AttnOut => (
            &[ChunkSlot::Q8OA, ChunkSlot::AttnOut],
            &[ChunkSlot::Delta, ChunkSlot::Fixup],
        ),
        Stage::NormF => (
            &[ChunkSlot::Hidden, ChunkSlot::Delta],
            &[ChunkSlot::Hidden, ChunkSlot::XfF, ChunkSlot::X2],
        ),
        Stage::Route => (
            &[ChunkSlot::X2],
            &[
                ChunkSlot::Logits,
                ChunkSlot::TopkId,
                ChunkSlot::TopkWeight,
                ChunkSlot::SharedGate,
            ],
        ),
        Stage::Moe => (
            &[
                ChunkSlot::X2,
                ChunkSlot::TopkId,
                ChunkSlot::TopkWeight,
                ChunkSlot::SharedGate,
                ChunkSlot::Hidden,
            ],
            &[ChunkSlot::Hidden],
        ),
        // Timing-event labels only (recorded inside the tiered MoE arm); they never
        // own arena slots of their own.
        Stage::MoeStart
        | Stage::MoeShared
        | Stage::MoeStage
        | Stage::MoeScatter
        | Stage::MoeBankUp
        | Stage::MoeColdUp
        | Stage::MoeSwiglu
        | Stage::MoeGather
        | Stage::MoeBankDown
        | Stage::MoeColdDown
        | Stage::MoeCombine => (&[], &[]),
    }
}

pub(super) fn moe_stage_slots(stage: MoeStage) -> (&'static [ChunkSlot], &'static [ChunkSlot]) {
    match stage {
        MoeStage::SharedQuant => (&[ChunkSlot::X2], &[ChunkSlot::Q8X2]),
        MoeStage::SharedGate | MoeStage::SharedUp => (
            &[ChunkSlot::Q8X2, ChunkSlot::X2],
            &[ChunkSlot::GuSh, ChunkSlot::Fixup],
        ),
        MoeStage::SharedSwiglu => (&[ChunkSlot::GuSh], &[ChunkSlot::ActSh]),
        MoeStage::SharedDownQuant => (&[ChunkSlot::ActSh], &[ChunkSlot::Q8Ash]),
        MoeStage::SharedDown => (
            &[ChunkSlot::Q8Ash, ChunkSlot::ActSh],
            &[ChunkSlot::ShOut, ChunkSlot::Fixup],
        ),
        MoeStage::Ids => (
            &[ChunkSlot::TopkId],
            &[
                ChunkSlot::IdsG,
                ChunkSlot::IdsSrc1,
                ChunkSlot::IdsDst,
                ChunkSlot::ExpertBounds,
            ],
        ),
        MoeStage::Scatter => (&[ChunkSlot::X2, ChunkSlot::IdsSrc1], &[ChunkSlot::Q8S]),
        // A routed stack on the dequantizing GEMM reads the f32 rows (`X2`, `Act`) where a
        // vendored one reads the q8_1 pack, so the slots either may read are declared: the
        // arena planner must not let `Down` reuse `Act` before the down launch ran.
        MoeStage::Gate | MoeStage::Up => (
            &[
                ChunkSlot::Q8S,
                ChunkSlot::X2,
                ChunkSlot::IdsDst,
                ChunkSlot::ExpertBounds,
            ],
            &[ChunkSlot::Gu, ChunkSlot::Fixup],
        ),
        MoeStage::Swiglu => (&[ChunkSlot::Gu], &[ChunkSlot::Act]),
        MoeStage::GatherQuant => (&[ChunkSlot::Act, ChunkSlot::IdsDst], &[ChunkSlot::Q8Act]),
        MoeStage::Down => (
            &[
                ChunkSlot::Q8Act,
                ChunkSlot::Act,
                ChunkSlot::IdsDst,
                ChunkSlot::ExpertBounds,
            ],
            &[ChunkSlot::Down, ChunkSlot::Fixup],
        ),
        MoeStage::Combine => (
            &[
                ChunkSlot::Hidden,
                ChunkSlot::Down,
                ChunkSlot::TopkWeight,
                ChunkSlot::SharedGate,
                ChunkSlot::ShOut,
            ],
            &[ChunkSlot::Hidden],
        ),
    }
}

/// The `(offset, length)` of the up half's sub-view of a `Gu` slot of `gu_bytes` bytes (stage 13b).
/// The grouped launch has no column offset, so the up launch writes the tail from column
/// `dims.inter`. That is the same constant that sets [`routed_swiglu`]'s `up_off` and half its
/// `ld_in`, never a literal.
pub(super) fn routed_up_view(gu_bytes: usize, dims: &MoeDims) -> Result<(usize, usize), EngError> {
    tail_extent(gu_bytes, dims.inter)
}

// ---- the pure call-shape builders (the `mixer_shapes` pattern) -------------------------------

/// The four DeltaNet in-projections over one `Q8X` buffer: role, columns `n`, and the column offset
/// in the `ProjD` row (stage 3d).
pub(super) fn delta_proj_cols(g: &MixerGeometry) -> [(Role, usize, usize); 4] {
    let d = &g.delta;
    [
        (Role::AttnQkv, d.channels, 0),
        (Role::AttnGate, d.z_rows, d.z_off),
        (Role::SsmBeta, d.beta_rows, d.beta_off),
        (Role::SsmAlpha, d.alpha_rows, d.alpha_off),
    ]
}

/// The three attention projections over one `Q8X` buffer (stage 3a).
pub(super) fn attn_proj_cols(g: &MixerGeometry) -> [(Role, usize, usize); 3] {
    let a = &g.attn;
    [
        (Role::AttnQ, a.q_rows, 0),
        (Role::AttnK, a.kv_rows, a.k_off),
        (Role::AttnV, a.kv_rows, a.v_off),
    ]
}

/// The conv shape of a chunk (stage 4d).
pub(super) fn chunk_conv_shape(g: &MixerGeometry, m: usize) -> ConvShape {
    ConvShape {
        m,
        channels: g.delta.channels,
        ld: g.delta.ld,
    }
}

/// The scan shape of a chunk of `rows` in a `cap`-row context (stage 5d).
pub(super) fn chunk_scan_shape(g: &MixerGeometry, rows: &ChunkRows, cap: usize) -> ScanShape {
    let d = &g.delta;
    ScanShape {
        m: rows.m(),
        p0: rows.p0() as i64,
        ctx_tokens: cap,
        n_k_heads: d.key_heads,
        n_v_heads: d.value_heads,
        head_dim: d.value_dim,
        conv_ld: d.channels,
        ld: d.ld,
        z_off: d.z_off,
        beta_off: d.beta_off,
        alpha_off: d.alpha_off,
    }
}

/// The chunk preparation shape (stage 4a).
pub(super) fn chunk_prep_shape(
    g: &MixerGeometry,
    rows: &ChunkRows,
    cap: usize,
) -> AttnPrepChunkShape {
    let a = &g.attn;
    AttnPrepChunkShape {
        m: rows.m(),
        n_head: a.heads_q,
        n_kv_head: a.heads_kv,
        head_dim: a.head_dim,
        n_rot: a.n_rot,
        has_gate: true,
        slot: SlotMode::Position,
        rows: cap,
        ld: a.ld,
        p0: rows.p0() as i64,
    }
}

/// The prefill attention shape (stage 5a).
pub(super) fn chunk_attn_shape(
    g: &MixerGeometry,
    rows: &ChunkRows,
    cap: usize,
) -> AttnPrefillShape {
    let a = &g.attn;
    AttnPrefillShape {
        m: rows.m(),
        n_head: a.heads_q,
        n_kv_head: a.heads_kv,
        head_dim: a.head_dim,
        cache_rows: cap,
        ld: a.ld,
        p0: rows.p0() as i64,
    }
}

/// The geometry the launch plan of stage 5a takes.
pub(super) fn chunk_attn_geometry(g: &MixerGeometry, m: usize) -> CpfAttnGeometry {
    CpfAttnGeometry {
        m,
        n_head: g.attn.heads_q,
        n_kv_head: g.attn.heads_kv,
        head_dim: g.attn.head_dim,
    }
}

/// The router shape (stage 9).
pub(super) fn chunk_router_shape(dims: &MoeDims, m: usize) -> RouterShape {
    RouterShape {
        m,
        hidden: dims.hidden,
        n_expert: dims.n_expert,
        top_k: dims.top_k,
    }
}

/// The grouped-launch shape of the MoE block (stage 11).
pub(super) fn chunk_mmid_shape(dims: &MoeDims, m: usize) -> GemmQIdsShape {
    GemmQIdsShape {
        n_experts: dims.n_expert,
        m,
        top_k: dims.top_k,
    }
}

/// The shared expert's two GEMM column pairs `(ld, col_off)` (stages 10b, 10c).
pub(super) fn shared_cols(dims: &MoeDims) -> [(usize, usize); 2] {
    [
        (2 * dims.shared_inter, 0),
        (2 * dims.shared_inter, dims.shared_inter),
    ]
}

fn whole(buffer: &DeviceBuffer) -> Result<DeviceRange<'_>, EngError> {
    buffer.range(0, buffer.bytes())
}

pub(super) struct BufFacts {
    pub(super) m_sess: usize,
    pub(super) part_bytes: usize,
    pub(super) part_offset: usize,
    pub(super) nsm: usize,
    pub(super) fixup_bytes: Option<usize>,
}

/// Guards, in order. (B1) `m_sess` in `1..=4096` (the chunk cap, `M_MAX`). (B2) `part` at least the
/// flat attention cap. (B3) `part` at a 16-byte-aligned offset. (B4) `nsm >= 1`. (B5) `Fixup` at
/// least the fixup floor of `nsm` SMs.
pub(super) fn check_bufs(f: &BufFacts) -> Result<(), EngError> {
    if f.m_sess == 0 || f.m_sess > M_MAX {
        return Err(EngError::BadRequest(format!(
            "prefill chunk: m_sess {} is outside 1..={M_MAX}",
            f.m_sess
        )));
    }
    if f.part_bytes < CPF_ATTN_PART_CAP {
        return Err(EngError::BadRequest(format!(
            "prefill chunk: part: {} bytes, below the {}-byte cap",
            f.part_bytes, CPF_ATTN_PART_CAP
        )));
    }
    if !f.part_offset.is_multiple_of(16) {
        return Err(EngError::BadRequest(format!(
            "prefill chunk: part: offset {} is not 16-byte aligned",
            f.part_offset
        )));
    }
    if f.nsm == 0 {
        return Err(EngError::BadRequest(
            "prefill chunk: nsm 0 is below 1".to_owned(),
        ));
    }
    let floor = gemm_q_fixup_bytes_for_sm(f.nsm)?;
    if let Some(bytes) = f.fixup_bytes
        && bytes < floor
    {
        return Err(EngError::BadRequest(format!(
            "prefill chunk: fixup: {bytes} bytes, below the {floor}-byte floor of nsm {}",
            f.nsm
        )));
    }
    Ok(())
}

/// The `part` range is the driver's allocation, never sized from `ChunkCost.part`.
pub(super) struct ChunkBufs<'a> {
    views: ChunkViews<'a>,
    part: DeviceRange<'a>,
    kv8_staging: Option<Kv8Staging<'a>>,
    /// The multiprocessor count passed to the constructor. This is stage 5a's `sm_count`.
    nsm: usize,
    m_sess: usize,
}

impl<'a> ChunkBufs<'a> {
    pub(super) fn new(
        views: ChunkViews<'a>,
        part: DeviceRange<'a>,
        nsm: usize,
        m_sess: usize,
    ) -> Result<Self, EngError> {
        check_bufs(&BufFacts {
            m_sess,
            part_bytes: part.bytes(),
            part_offset: part.offset(),
            nsm,
            fixup_bytes: Some(views.get(ChunkSlot::Fixup)?.bytes()),
        })?;
        Ok(Self {
            views,
            part,
            kv8_staging: None,
            nsm,
            m_sess,
        })
    }

    pub(super) fn with_kv8_staging(mut self, staging: Option<Kv8Staging<'a>>) -> Self {
        self.kv8_staging = staging;
        self
    }
}

// ---- the model, its facts and its check -------------------------------------------------------

/// `None` is "not loaded Native".
#[derive(Clone)]
pub(super) struct StackFacts {
    pub(super) role: Role,
    pub(super) quant: Option<QuantType>,
    pub(super) experts: Option<usize>,
    pub(super) n_rows: usize,
    pub(super) k: usize,
}

#[derive(Clone)]
pub(super) struct LayerFacts {
    pub(super) kind: AttentionKind,
    pub(super) dense: Vec<(Role, Option<QuantType>)>,
    pub(super) stacks: [StackFacts; 3],
    pub(super) shared: [(Role, Option<QuantType>); 3],
}

/// The dims ride along for D8.
#[derive(Clone)]
pub(super) struct ModelFacts {
    pub(super) eps_bits: u32,
    pub(super) hidden: usize,
    pub(super) inter: usize,
    pub(super) experts: usize,
    pub(super) layers: Vec<LayerFacts>,
}

/// Guards, in order. (D1) The layer count. (D2) The scan epsilon bit for bit. Each layer in layer
/// order checks (D3) the kind, (D4) every dense role Native, and (D5) every stack Native. Each
/// layer also checks (D6) every shared projection Native, (D7) the stack depth, (D8) the stack
/// shapes, and (D9) the q8 layout groups.
pub(super) fn check_model(f: &ModelFacts, expected_layers: usize) -> Result<(), EngError> {
    if f.layers.len() != expected_layers {
        return Err(EngError::BadRequest(format!(
            "prefill chunk: layers: the model holds {} layers, expected {expected_layers}",
            f.layers.len()
        )));
    }
    if f.eps_bits != GDN_SCAN_EPS.to_bits() {
        return Err(EngError::BadRequest(
            "prefill chunk: eps: the geometry's epsilon is not the scan's".to_owned(),
        ));
    }
    for (layer, facts) in f.layers.iter().enumerate() {
        if !matches!(facts.kind, AttentionKind::DeltaNet | AttentionKind::Full) {
            return Err(EngError::BadRequest(format!(
                "prefill chunk: kind: layer {layer} is a {:?} mixer",
                facts.kind
            )));
        }
        for (role, quant) in &facts.dense {
            if quant.is_none() {
                return Err(EngError::BadRequest(format!(
                    "prefill chunk: layout: layer {layer} {role:?} is not loaded native"
                )));
            }
        }
        for stack in &facts.stacks {
            if stack.quant.is_none() {
                return Err(EngError::BadRequest(format!(
                    "prefill chunk: layout: layer {layer} stack {:?} is not loaded native",
                    stack.role
                )));
            }
        }
        for (role, quant) in &facts.shared {
            if quant.is_none() {
                return Err(EngError::BadRequest(format!(
                    "prefill chunk: layout: layer {layer} shared {role:?} is not loaded native"
                )));
            }
        }
        for stack in &facts.stacks {
            if stack.experts.is_some() && stack.experts != Some(f.experts) {
                return Err(EngError::BadRequest(format!(
                    "prefill chunk: experts: layer {layer} stack {:?} holds {:?}, the model has {}",
                    stack.role, stack.experts, f.experts
                )));
            }
            let (rows, k) = match stack.role {
                Role::FfnGateExps | Role::FfnUpExps => (f.inter, f.hidden),
                _ => (f.hidden, f.inter),
            };
            let experts = stack.experts.unwrap_or(0);
            if stack.n_rows != experts * rows || stack.k != k {
                return Err(EngError::BadRequest(format!(
                    "prefill chunk: stack shape: layer {layer} {:?} is {} rows of {}, the launch needs {} rows of {}",
                    stack.role,
                    stack.n_rows,
                    stack.k,
                    experts * rows,
                    k
                )));
            }
        }
    }
    Ok(())
}

/// Extracts the facts of the first `layers` layers of `weights`: a Tiled or absent weight is
/// `None`, and `check_model` is what refuses it.
fn model_facts(
    table: &LayerTable,
    geometry: &MixerGeometry,
    dims: &StepDims,
    weights: &ChunkWeights<'_, '_>,
    layers: usize,
) -> Result<ModelFacts, EngError> {
    model_facts_with(table, geometry, dims, weights, layers, None)
}

/// The card twin's seam: `moe` overrides the inter-dimensional facts (the card's inter
/// and shared-inter slices). Every other dimension and every weight check stays the
/// single-device rule.
fn model_facts_with(
    table: &LayerTable,
    geometry: &MixerGeometry,
    dims: &StepDims,
    weights: &ChunkWeights<'_, '_>,
    layers: usize,
    card_moe: Option<super::super::host::MoeDims>,
) -> Result<ModelFacts, EngError> {
    let mut facts = Vec::with_capacity(layers);
    for layer in 0..layers {
        let kind = table.slot(layer)?.kind;
        let lw = weights.mixer().layer_weights(layer)?;
        let dense = geometry
            .dense_specs(WeightLayout::Native, kind)?
            .into_iter()
            .map(|spec| {
                let quant = lw.native(spec.role).ok().map(|weight| weight.quant());
                (spec.role, quant)
            })
            .collect();
        let stack = |role, stack: &StackWeights<'_>| match stack {
            StackWeights::Native(weight) => StackFacts {
                role,
                quant: Some(weight.quant()),
                experts: weight.experts(),
                n_rows: weight.n_rows(),
                k: weight.k(),
            },
            StackWeights::Tiled(_) => StackFacts {
                role,
                quant: None,
                experts: None,
                n_rows: 0,
                k: 0,
            },
        };
        let ChunkWeights::Native { moe, shared, .. } = weights;
        // The shared expert facts: (role, quant) pairs from the DenseWeight.
        let shexp_quant = |weight: &DenseWeight<'_>| -> Option<QuantType> {
            match weight {
                DenseWeight::Native(native) => Some(native.quant()),
                _ => None,
            }
        };
        // A tiered load keeps the routed stacks AND the shared expert projections
        // in the runtime: the moe slice is empty, the chunk facts carry no MoE stack
        // entries, and the shared facts carry no quant (the weights are not here).
        let (stacks, shared_facts) = match moe.get(layer) {
            Some(mw) => (
                [
                    stack(Role::FfnGateExps, &mw.gate),
                    stack(Role::FfnUpExps, &mw.up),
                    stack(Role::FfnDownExps, &mw.down),
                ],
                [
                    (Role::FfnGateShexp, shexp_quant(&mw.shared_gate)),
                    (Role::FfnUpShexp, shexp_quant(&mw.shared_up)),
                    (Role::FfnDownShexp, shexp_quant(&mw.shared_down)),
                ],
            ),
            None => {
                // The tiered facts restate what the attach proved: the locator
                // holds exactly [hidden, inter, experts] / [inter, hidden,
                // experts] for these dims, so the shapes below are facts, not
                // guesses read off the model config.
                let (e, i, h) = (
                    dims.shape.moe.experts,
                    dims.shape.moe.inter,
                    dims.shape.hidden,
                );
                // The routed and shared types come from the loaded banks and weights, whatever
                // the file stores; a layer without them is "not loaded native" and the check
                // refuses it.
                let types = shared.get(layer).copied().unwrap_or(TieredTypes {
                    shared: [None; 3],
                    routed: [None; 3],
                });
                (
                    [
                        StackFacts {
                            role: Role::FfnGateExps,
                            quant: types.routed[0],
                            experts: Some(e),
                            n_rows: e * i,
                            k: h,
                        },
                        StackFacts {
                            role: Role::FfnUpExps,
                            quant: types.routed[1],
                            experts: Some(e),
                            n_rows: e * i,
                            k: h,
                        },
                        StackFacts {
                            role: Role::FfnDownExps,
                            quant: types.routed[2],
                            experts: Some(e),
                            n_rows: e * h,
                            k: i,
                        },
                    ],
                    [
                        (Role::FfnGateShexp, types.shared[0]),
                        (Role::FfnUpShexp, types.shared[1]),
                        (Role::FfnDownShexp, types.shared[2]),
                    ],
                )
            }
        };
        facts.push(LayerFacts {
            kind,
            dense,
            stacks,
            shared: shared_facts,
        });
    }
    let inter = match &card_moe {
        Some(card) => card.inter,
        None => dims.shape.moe.inter,
    };
    Ok(ModelFacts {
        eps_bits: geometry.eps.to_bits(),
        hidden: dims.shape.hidden,
        inter,
        experts: dims.shape.moe.experts,
        layers: facts,
    })
}

/// The types a tiered load holds for one layer, as loaded. These cover the gate, up, and down
/// projections of the shared expert and the routed banks.
#[derive(Clone, Copy)]
pub(super) struct TieredTypes {
    pub(super) shared: [Option<QuantType>; 3],
    pub(super) routed: [Option<QuantType>; 3],
}

pub(super) enum ChunkWeights<'a, 'w> {
    /// The file's own blocks: the embedding is a Q4_K table.
    Native {
        mixer: &'a MixerWeights<'w>,
        moe: &'a [MoeLayerWeights<'w>],
        embed: &'w NativeWeight,
        /// A tiered load keeps the shared expert and the expert banks in its runtime, not in
        /// `moe`: the types of its projections per layer. Empty for a load that holds `moe`.
        shared: &'a [TieredTypes],
    },
}

fn check_weights(
    table: &LayerTable,
    geometry: &MixerGeometry,
    dims: &StepDims,
    weights: &ChunkWeights<'_, '_>,
    layers: usize,
) -> Result<(), EngError> {
    match weights {
        ChunkWeights::Native { .. } => {
            let facts = model_facts(table, geometry, dims, weights, layers)?;
            check_model(&facts, layers)
        }
    }
}

pub(super) struct ChunkModel<'a, 'w> {
    table: &'a LayerTable,
    geometry: &'a MixerGeometry,
    moe_dims: MoeDims,
    weights: ChunkWeights<'a, 'w>,
    layers: usize,
    vocab: usize,
    card: bool,
    inv_freq: Option<&'a DeviceBuffer>,
}

impl<'a, 'w> ChunkModel<'a, 'w> {
    pub(super) fn new(
        table: &'a LayerTable,
        geometry: &'a MixerGeometry,
        dims: &StepDims,
        weights: ChunkWeights<'a, 'w>,
    ) -> Result<Self, EngError> {
        check_weights(table, geometry, dims, &weights, table.len())?;
        Ok(Self {
            table,
            geometry,
            moe_dims: MoeDims::new(dims, 1),
            weights,
            layers: table.len(),
            vocab: dims.shape.vocab,
            card: false,
            inv_freq: None,
        })
    }

    pub(super) fn with_inv_freq(mut self, inv_freq: Option<&'a DeviceBuffer>) -> Self {
        self.inv_freq = inv_freq;
        self
    }

    /// The card twin: the same model with the CARD's inter dimensions (the shard table's deal for
    /// this card) and the card's per-layer MoE views. Every stack rule then checks the card's
    /// slices, and `dims_at` shapes the chunk MoE stages for them.
    pub(super) fn card(
        table: &'a LayerTable,
        geometry: &'a MixerGeometry,
        dims: &StepDims,
        weights: ChunkWeights<'a, 'w>,
        inter: usize,
        shared_inter: usize,
    ) -> Result<Self, EngError> {
        let host_moe = super::super::host::MoeDims {
            inter,
            shared_inter,
            ..dims.shape.moe
        };
        let facts = model_facts_with(table, geometry, dims, &weights, table.len(), Some(host_moe))?;
        check_model(&facts, table.len())?;
        let moe_dims = crate::family::decode_step::launch::MoeDims::new(dims, 1);
        let moe_dims = crate::family::decode_step::launch::MoeDims {
            inter,
            shared_inter,
            ..moe_dims
        };
        Ok(Self {
            card: true,
            table,
            geometry,
            moe_dims,
            weights,
            layers: table.len(),
            vocab: dims.shape.vocab,
            inv_freq: None,
        })
    }

    /// The same checks over the first `n` layers (the rig seam).
    #[cfg(test)]
    pub(super) fn leading(
        table: &'a LayerTable,
        geometry: &'a MixerGeometry,
        dims: &StepDims,
        weights: ChunkWeights<'a, 'w>,
        n: usize,
    ) -> Result<Self, EngError> {
        check_weights(table, geometry, dims, &weights, n)?;
        Ok(Self {
            table,
            geometry,
            moe_dims: MoeDims::new(dims, 1),
            weights,
            layers: n,
            vocab: dims.shape.vocab,
            card: false,
            inv_freq: None,
        })
    }

    /// The MoE dims this model shapes its chunk stages for (the rig seam).
    pub(super) fn moe_dims(&self) -> MoeDims {
        self.moe_dims
    }

    /// The layer table the model walks (the card driver's loop).
    pub(super) fn table(&self) -> &'a LayerTable {
        self.table
    }

    /// The weights the model resolves layers through.
    pub(super) fn weights(&self) -> &ChunkWeights<'a, 'w> {
        &self.weights
    }

    /// `dims_at` for callers outside this module (the card driver's MoE io).
    pub(super) fn model_dims_at(&self, m: usize) -> MoeDims {
        self.dims_at(m)
    }

    fn dims_at(&self, m: usize) -> MoeDims {
        MoeDims {
            rows: m,
            ..self.moe_dims
        }
    }
}
impl<'a, 'w> ChunkWeights<'a, 'w> {
    /// The production constructor of a Native load: the driver and the rigs build the weights
    /// only through this.
    pub(super) fn new(
        mixer: &'a MixerWeights<'w>,
        moe: &'a [MoeLayerWeights<'w>],
        embed: &'w NativeWeight,
    ) -> Self {
        Self::Native {
            mixer,
            moe,
            embed,
            shared: &[],
        }
    }

    /// The same weights of a tiered load, with the types of each layer's projections.
    pub(super) fn with_shared(mut self, types: &'a [TieredTypes]) -> Self {
        let Self::Native { shared, .. } = &mut self;
        *shared = types;
        self
    }

    pub(super) fn mixer(&self) -> &'a MixerWeights<'w> {
        match self {
            Self::Native { mixer, .. } => mixer,
        }
    }
}

pub(super) struct RunFacts {
    pub(super) m: usize,
    pub(super) m_sess: usize,
    pub(super) model_layers: usize,
    pub(super) state_layers: usize,
}

/// The guards of [`ChunkRun::new`]: the chunk fits the buffers, and the model holds no more layers
/// than the state. A `leading(n)` rig model is a valid prefix. An exact layer count would refuse
/// the test rigs.
pub(super) fn check_run(f: &RunFacts) -> Result<(), EngError> {
    if f.m == 0 || f.m > f.m_sess {
        return Err(EngError::BadRequest(format!(
            "prefill chunk: rows: {} rows of buffers planned for {}",
            f.m, f.m_sess
        )));
    }
    if f.model_layers > f.state_layers {
        return Err(EngError::BadRequest(format!(
            "prefill chunk: layers: the model holds {} layers, the state {}",
            f.model_layers, f.state_layers
        )));
    }
    Ok(())
}

/// Per-run projection diagnostics only. Chunk normalization and nonlinear operations stay
/// unchanged, so neither MMVQ mode is a production per-token numerical oracle.
#[cfg(test)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum ChunkKernelClass {
    #[default]
    Production,
    DenseMmvq,
    AllMmvq,
}

pub(super) struct ChunkRun<'r, 'w> {
    state: &'r ResidentState,
    model: &'r ChunkModel<'r, 'w>,
    bufs: &'r ChunkBufs<'r>,
    rows: ChunkRows,
    sparse: Option<ChunkSparse<'r>>,
    /// The tiered runtime, present for a tiered session with the chunk flag on. The chunk MoE stage
    /// routes through the bank stacks + CPU misses.
    tiered: Option<&'r std::cell::RefCell<TieredRuntime<'w>>>,
    segmented_parts: std::cell::Cell<usize>,
    #[cfg(test)]
    kernel_class: ChunkKernelClass,
}

/// The sparse-attention handle of one chunk run: the session's `SparseExec` plus the
/// per-layer sketch planes, indexed by the full-attention-layer ordinal
/// (`LayerSlot::ordinal` counts per kind; the n-th Full layer owns plane n).
/// A run without sparse resources carries `None` and every layer runs dense.
pub(super) struct ChunkSparse<'r> {
    exec: &'r SparseExec,
    planes: Vec<Option<usize>>,
}

impl<'r> ChunkSparse<'r> {
    pub(super) fn new(exec: &'r SparseExec, kinds: &[AttentionKind]) -> Self {
        let full = kinds.iter().filter(|k| **k == AttentionKind::Full).count();
        Self {
            planes: (0..full).map(|ord| exec.plane_of(ord)).collect(),
            exec,
        }
    }

    fn plane_for(&self, ord: usize) -> Option<usize> {
        self.planes.get(ord).copied().flatten()
    }
}

impl<'r, 'w> ChunkRun<'r, 'w> {
    /// The run's scratch views (the card driver's MoE io seam).
    pub(super) fn views(&self) -> &'r ChunkViews<'r> {
        &self.bufs.views
    }

    /// The model the run resolves weights through (the card driver's seam).
    pub(super) fn model(&self) -> &'r ChunkModel<'r, 'w> {
        self.model
    }
    /// The chunk's end position (the card driver's incremental staging).
    pub(super) fn rows_end(&self) -> usize {
        self.rows.end()
    }

    pub(super) fn rows_start(&self) -> usize {
        self.rows.p0()
    }

    /// The run's attention geometry (the card driver's staging fill).
    pub(super) fn card_attn_geom(
        &self,
    ) -> &'r crate::family::decode_step::mixer_geometry::AttnGeometry {
        &self.model.geometry.attn
    }

    /// The KV capacity (the card driver's staging fill).
    pub(super) fn run_kv_capacity(&self) -> usize {
        self.state.layout().kv.capacity
    }

    /// A KV plane of the run's state (the card driver's staging fill).
    pub(super) fn run_kv_plane(
        &self,
        ordinal: usize,
        plane: crate::family::decode_step::state_layout::Plane,
    ) -> Result<crate::kernels::cuda::DeviceRange<'_>, crate::EngError> {
        self.state.kv_plane(ordinal, plane)
    }

    pub(super) fn new(
        state: &'r ResidentState,
        model: &'r ChunkModel<'r, 'w>,
        bufs: &'r ChunkBufs<'r>,
        rows: ChunkRows,
    ) -> Result<Self, EngError> {
        check_run(&RunFacts {
            m: rows.m(),
            m_sess: bufs.m_sess,
            model_layers: model.layers,
            state_layers: state.layout().delta.layers + state.layout().kv.layers,
        })?;
        Ok(Self {
            state,
            model,
            bufs,
            rows,
            sparse: None,
            tiered: None,
            segmented_parts: std::cell::Cell::new(0),
            #[cfg(test)]
            kernel_class: ChunkKernelClass::Production,
        })
    }

    pub(super) fn segmented_parts(&self) -> usize {
        self.segmented_parts.get()
    }

    /// Sets the tiered runtime: the chunk MoE stage routes through the bank stacks
    /// + CPU misses when this is present.
    pub(super) fn with_tiered(
        mut self,
        runtime: Option<&'r std::cell::RefCell<TieredRuntime<'w>>>,
    ) -> Self {
        self.tiered = runtime;
        self
    }

    /// Attaches the session's sparse resources: every committed chunk row then also
    /// sketches its k rows onto the sparse planes (see `attn_prep`).
    pub(super) fn with_sparse(mut self, sparse: Option<ChunkSparse<'r>>) -> Self {
        self.sparse = sparse;
        self
    }

    /// Selects this run's diagnostic projections without changing another caller.
    /// `DenseMmvq` includes shared-expert projections; `AllMmvq` also replaces routed GEMMs.
    #[cfg(test)]
    pub(super) fn with_kernel_class(mut self, kernel_class: ChunkKernelClass) -> Self {
        self.kernel_class = kernel_class;
        self
    }
}

// ---- the stage functions: P1 and the two mixer blocks ----------------------------------------

pub(super) struct LayerCtx<'a, 'w> {
    pub(super) launch: &'a Launch<'a>,
    pub(super) weights: &'a LayerWeights<'w>,
    pub(super) moe: LayerMoe<'a, 'w>,
    pub(super) ord: usize,
    pub(super) layer: usize,
    pub(super) kind: AttentionKind,
    pub(super) status: DeviceRange<'a>,
    /// The q8_1 layout the layer's shared `Q8X` buffer holds.
    pub(super) q8x: Q8Cursor,
}

#[derive(Clone, Copy)]
pub(super) enum LayerMoe<'a, 'w> {
    Native(&'a MoeLayerWeights<'w>),
    /// A tiered chunk: the MoE stage routes through the runtime's banks, not
    /// the loaded weights. The router stage reads these buffers (the same
    /// device buffers the loaded model's MoE would carry).
    Tiered {
        router: &'a crate::kernels::cuda::DeviceBuffer,
        router_shared: &'a crate::kernels::cuda::DeviceBuffer,
    },
}

impl<'a, 'w> LayerMoe<'a, 'w> {
    /// The two raw router buffers: the matrix and the shared gate.
    fn router(&self) -> (&'a DeviceBuffer, &'a DeviceBuffer) {
        match self {
            Self::Native(moe) => (moe.router, moe.router_shared),
            Self::Tiered {
                router,
                router_shared,
            } => (router, router_shared),
        }
    }
}

impl ChunkRun<'_, '_> {
    pub(super) fn v(&self, slot: ChunkSlot) -> Result<DeviceRange<'_>, EngError> {
        self.bufs.views.get(slot)
    }

    fn dense_input(
        &self,
        launch: &Launch<'_>,
        call: GemmQQuantizeCall<'_>,
    ) -> Result<(), EngError> {
        #[cfg(test)]
        if self.kernel_class != ChunkKernelClass::Production {
            return diagnostic_dense_input(launch, call);
        }
        launch.ctx.gemm_q_quantize(launch.stream, call)
    }

    fn dense(&self, launch: &Launch<'_>, call: GemmQDenseNativeCall<'_>) -> Result<(), EngError> {
        #[cfg(test)]
        if self.kernel_class != ChunkKernelClass::Production {
            return diagnostic_dense(launch, call);
        }
        launch.ctx.gemm_q_dense_native(launch.stream, call)
    }
}

/// True for a `weight` served by the dequantizing GEMM on `ctx`: dequantizing-only types,
/// pre-Ampere GPUs, or off-grid `k`.
fn use_gemm_dq(ctx: &crate::kernels::cuda::CudaContext, weight: &NativeWeight) -> bool {
    weight.quant().uses_dequantizing_gemm() || !dense_gemm_q_serves(ctx, weight)
}

/// The per-launch FIFI_DELTA_TRACE probe, cached: every projection launch would
/// otherwise take an env lock on the serve path.
fn delta_trace_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("FIFI_DELTA_TRACE").is_ok())
}

/// The dequantizing-GEMM arm of a dense projection: the weight rides one of the in-house dequant
/// types. Thus `gemm_dq` reads the f32 activation rows directly, and no q8_1 quantize pass feeds
/// the role. It writes the f32 output rows in place at `col_off`.
#[allow(clippy::too_many_arguments)] // one launch description: weight, activation, output
fn dense_gemm_dq(
    ctx: &crate::kernels::cuda::CudaContext,
    stream: &crate::kernels::cuda::DeviceStream,
    weight: &NativeWeight,
    w_seg: Option<(usize, usize)>,
    x: DeviceRange<'_>,
    row_stride: usize,
    dst: DeviceRange<'_>,
    ld: usize,
    col_off: usize,
    m: usize,
) -> Result<bool, EngError> {
    use crate::kernels::cuda::prefill::gemm_dq::GemmDqTypedCall;
    let quant = weight.quant();
    if !use_gemm_dq(ctx, weight) {
        return Ok(false);
    }
    // Which-kernel-ran proof: with FIFI_DELTA_TRACE set, every projection the
    // dequantizing GEMM takes names the type and the fused segment offset.
    let (w_off, n) = w_seg.unwrap_or((0, weight.n_rows()));
    if delta_trace_on() {
        eprintln!("DELTA_TRACE GEMM_DQ quant {quant:?} w_off {w_off} n {n} col_off {col_off}");
    }
    let overflow = || EngError::MemoryPlan("the dense projection size overflows".to_owned());
    let k = weight.k();
    let row_bytes = quant.weight_bytes(1, k).ok_or_else(overflow)?;
    let w = weight.buffer().range(
        w_off * row_bytes,
        n.checked_mul(row_bytes).ok_or_else(overflow)?,
    )?;
    let y_span = (m - 1)
        .checked_mul(ld)
        .and_then(|head| head.checked_add(n))
        .and_then(|elems| elems.checked_mul(4))
        .ok_or_else(overflow)?;
    let y = dst.buffer().range(dst.offset() + col_off * 4, y_span)?;
    let launched = ctx.gemm_dq(
        stream,
        quant,
        GemmDqTypedCall {
            w,
            x,
            y,
            k,
            rows: n,
            ncols: m,
            x_col_stride: row_stride,
            y_col_stride: ld,
            x_f32: true,
        },
    );
    launched.map(|()| true)
}

/// P1, the embedding.
pub(super) fn chunk_embed(
    launch: &Launch<'_>,
    run: &ChunkRun<'_, '_>,
    status: DeviceRange<'_>,
) -> Result<(), EngError> {
    let (ids, x, m) = (
        run.v(ChunkSlot::IdsTok)?,
        run.v(ChunkSlot::Hidden)?,
        run.rows.m(),
    );
    match &run.model.weights {
        ChunkWeights::Native { embed, .. } => launch.ctx.embed_native(
            launch.stream,
            EmbedNativeCall {
                weight: embed,
                ids,
                x,
                status,
                m,
            },
        ),
    }
}

/// Stage 1, `NormA`.
pub(super) fn norm_a(run: &ChunkRun<'_, '_>, ctx: &LayerCtx<'_, '_>) -> Result<(), EngError> {
    let launch = ctx.launch;
    let g = run.model.geometry;
    launch.ctx.add_norm_pack(
        launch.stream,
        AddNormCall {
            m: run.rows.m(),
            n: g.hidden,
            eps: g.eps,
            h: run.v(ChunkSlot::Hidden)?,
            delta: None,
            weight: ctx.weights.raw(Role::AttnNorm)?,
            xf: run.v(ChunkSlot::XfA)?,
            norm_out: Some(run.v(ChunkSlot::X)?),
        },
    )
}

/// Stage 2, `QuantA`: one quantize on the group representative role of the kind.
pub(super) fn quant_a(run: &ChunkRun<'_, '_>, ctx: &LayerCtx<'_, '_>) -> Result<(), EngError> {
    // The gemm_q members share one universal q8_1 buffer; the representative is the first
    // of them, so a gemm_dq member (which reads the f32 rows) never quantizes.
    let members: &[Role] = match ctx.kind {
        AttentionKind::DeltaNet if crate::family::project::cuda::gdn_fuse_inproj() => {
            &[Role::AttnQkv]
        }
        AttentionKind::DeltaNet => &[Role::AttnQkv, Role::AttnGate, Role::SsmBeta, Role::SsmAlpha],
        AttentionKind::Full => &[Role::AttnQ, Role::AttnK, Role::AttnV],
        AttentionKind::Qsa | AttentionKind::Sliding => {
            unreachable!("layer_stages refused the kind")
        }
    };
    let mut rep = None;
    for &role in members {
        if !use_gemm_dq(ctx.launch.ctx, ctx.weights.native(role)?) {
            rep = Some(role);
            break;
        }
    }
    let Some(rep) = rep else {
        // Every projection of the kind reads the f32 rows through the
        // dequantizing GEMM: the shared q8_1 buffer stays unquantized.
        return Ok(());
    };
    quantize_q8x(run, ctx, ctx.weights.native(rep)?)
}

/// Quantizes the layer's shared `Q8X` buffer into universal packed Q8_1. Skips this step for a
/// buffer already quantized for this layer.
fn quantize_q8x(
    run: &ChunkRun<'_, '_>,
    ctx: &LayerCtx<'_, '_>,
    weight: &NativeWeight,
) -> Result<(), EngError> {
    ctx.q8x.ensure(|| {
        run.dense_input(
            ctx.launch,
            GemmQQuantizeCall {
                k: weight.k(),
                row_stride: run.model.geometry.hidden,
                m: run.rows.m(),
                x: run.v(ChunkSlot::X)?,
                y: run.v(ChunkSlot::Q8X)?,
            },
        )
    })
}

/// Stage 3d, the four DeltaNet in-projections. With the fusion flag on (the same
/// `INFERENCE_CUDA_GDN_FUSE_INPROJ` the native loader fuses under), the four weights are ONE wide
/// qkv matrix. Thus every launch reads its SEGMENT of that one upload. `gemm_q` schedules its
/// stream-k blocks from (n, m, k), and one wide launch is NOT bitwise the four narrow ones.
/// Same-shape launches over the same bytes are. Thus the prefill keeps four launches and the fusion
/// keeps its one upload.
fn call_weight_k(weight: &crate::kernels::cuda::NativeWeight) -> usize {
    weight.k()
}

pub(super) fn delta_proj(run: &ChunkRun<'_, '_>, ctx: &LayerCtx<'_, '_>) -> Result<(), EngError> {
    let launch = ctx.launch;
    let (m, g) = (run.rows.m(), run.model.geometry);
    // The wide upload concatenates the siblings in DeltaProj column order, so a segment's
    // weight-row offset IS its destination column offset.
    let wide = if crate::family::project::cuda::gdn_fuse_inproj() {
        Some(ctx.weights.native(Role::AttnQkv)?)
    } else {
        None
    };
    for &(role, n, col_off) in &delta_proj_cols(g) {
        let (weight, w_seg) = match wide {
            Some(w) => (w, Some((col_off, n))),
            None => (ctx.weights.native(role)?, None),
        };
        // Test-only trace of the projection launch (env-gated, the TTFT-trace pattern):
        // the launch shape AND the hash of the weight bytes this launch actually reads.
        if delta_trace_on() {
            let row_bytes = weight
                .quant()
                .weight_bytes(1, call_weight_k(weight))
                .unwrap_or(0);
            let w_off = w_seg.map(|(off, _)| off).unwrap_or(0);
            let w_bytes = n * row_bytes;
            let mut wb = vec![0u8; w_bytes];
            let range = weight.buffer().range(w_off * row_bytes, w_bytes);
            let mut w_hash = 0u64;
            if let Ok(range) = range
                && range
                    .buffer()
                    .read_at(launch.stream, range.offset(), &mut wb)
                    .is_ok()
            {
                for byte in &wb {
                    w_hash ^= *byte as u64;
                    w_hash = w_hash.wrapping_mul(0x0000_0100_0000_01b3);
                }
            }
            eprintln!(
                "DELTA_TRACE ord {} role {:?} n {n} col_off {col_off} ld {} m {m} w_rows {} w_seg {w_seg:?} w_hash {w_hash:016x}",
                ctx.ord,
                role,
                g.delta.ld,
                weight.n_rows(),
            );
        }
        if !dense_gemm_dq(
            launch.ctx,
            launch.stream,
            weight,
            w_seg,
            run.v(ChunkSlot::X)?,
            g.hidden,
            run.v(ChunkSlot::ProjD)?,
            g.delta.ld,
            col_off,
            m,
        )? {
            quantize_q8x(run, ctx, weight)?;
            let call = GemmQDenseNativeCall {
                weight,
                w_seg,
                m,
                q8_1: run.v(ChunkSlot::Q8X)?,
                dst: run.v(ChunkSlot::ProjD)?,
                ld: g.delta.ld,
                col_off,
                fixup: run.v(ChunkSlot::Fixup)?,
            };
            run.dense(launch, call)?;
        }
        // Test-only ProjD hash after the launch, to bisect which launch first diverges.
        if delta_trace_on() {
            let dst = run.v(ChunkSlot::ProjD)?;
            let floats = (m - 1) * g.delta.ld + col_off + n;
            let mut bytes = vec![0u8; floats * 4];
            dst.buffer()
                .read_at(launch.stream, dst.offset(), &mut bytes)?;
            let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
            for byte in &bytes {
                hash ^= *byte as u64;
                hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
            }
            eprintln!(
                "DELTA_TRACE ord {} {role:?} ProjD hash {hash:016x}",
                ctx.ord
            );
        }
    }
    Ok(())
}

/// Stage 4d, the causal conv: the ring state of the layer's own ordinal.
pub(super) fn delta_conv(run: &ChunkRun<'_, '_>, ctx: &LayerCtx<'_, '_>) -> Result<(), EngError> {
    let launch = ctx.launch;
    launch.ctx.gdn_conv(
        launch.stream,
        ConvCall {
            shape: chunk_conv_shape(run.model.geometry, run.rows.m()),
            proj: run.v(ChunkSlot::ProjD)?,
            weights: ctx.weights.raw(Role::SsmConv1d)?,
            state: run.state.delta_conv(0, ctx.ord)?,
            out: run.v(ChunkSlot::ConvOut)?,
        },
    )
}

/// Stage 5d, the scan: the recurrent state of the layer's own ordinal, in place.
pub(super) fn delta_scan(run: &ChunkRun<'_, '_>, ctx: &LayerCtx<'_, '_>) -> Result<(), EngError> {
    let launch = ctx.launch;
    let status = ctx.status;
    launch.ctx.gdn_scan_seq(
        launch.stream,
        GdnScanSeqCall {
            shape: chunk_scan_shape(
                run.model.geometry,
                &run.rows,
                run.state.layout().kv.capacity,
            ),
            eps: run.model.geometry.eps,
            conv: run.v(ChunkSlot::ConvOut)?,
            proj: run.v(ChunkSlot::ProjD)?,
            weights: ScanWeights {
                a: ctx.weights.raw(Role::SsmA)?,
                dt_bias: ctx.weights.raw(Role::SsmDtBias)?,
                norm_w: ctx.weights.raw(Role::SsmNorm)?,
            },
            state: run.state.delta_rec(0, ctx.ord)?,
            o_out: run.v(ChunkSlot::OOut)?,
            status: Some(status),
        },
    )
}

/// Stage 6d, `QuantDOut`.
pub(super) fn quant_d_out(run: &ChunkRun<'_, '_>, ctx: &LayerCtx<'_, '_>) -> Result<(), EngError> {
    let launch = ctx.launch;
    let weight = ctx.weights.native(Role::SsmOut)?;
    if use_gemm_dq(launch.ctx, weight) {
        // ssm_out reads the f32 rows through the dequantizing GEMM: Q8OD stays idle.
        return Ok(());
    }
    run.dense_input(
        launch,
        GemmQQuantizeCall {
            k: weight.k(),
            row_stride: run.model.geometry.delta.value_width,
            m: run.rows.m(),
            x: run.v(ChunkSlot::OOut)?,
            y: run.v(ChunkSlot::Q8OD)?,
        },
    )
}

/// Stage 7d, `SsmOut`.
pub(super) fn ssm_out(run: &ChunkRun<'_, '_>, ctx: &LayerCtx<'_, '_>) -> Result<(), EngError> {
    let launch = ctx.launch;
    let (m, g) = (run.rows.m(), run.model.geometry);
    if !dense_gemm_dq(
        launch.ctx,
        launch.stream,
        ctx.weights.native(Role::SsmOut)?,
        None,
        run.v(ChunkSlot::OOut)?,
        g.delta.value_width,
        run.v(ChunkSlot::Delta)?,
        g.hidden,
        0,
        m,
    )? {
        run.dense(
            launch,
            GemmQDenseNativeCall {
                weight: ctx.weights.native(Role::SsmOut)?,
                w_seg: None,
                m,
                q8_1: run.v(ChunkSlot::Q8OD)?,
                dst: run.v(ChunkSlot::Delta)?,
                ld: g.hidden,
                col_off: 0,
                fixup: run.v(ChunkSlot::Fixup)?,
            },
        )
    } else {
        Ok(())
    }
}
/// Stage 3a, the three attention projections.
pub(super) fn attn_proj(run: &ChunkRun<'_, '_>, ctx: &LayerCtx<'_, '_>) -> Result<(), EngError> {
    let launch = ctx.launch;
    let (m, g) = (run.rows.m(), run.model.geometry);
    for (role, _n, col_off) in attn_proj_cols(g) {
        let weight = ctx.weights.native(role)?;
        if !dense_gemm_dq(
            launch.ctx,
            launch.stream,
            weight,
            None,
            run.v(ChunkSlot::X)?,
            g.hidden,
            run.v(ChunkSlot::ProjA)?,
            g.attn.ld,
            col_off,
            m,
        )? {
            quantize_q8x(run, ctx, weight)?;
            run.dense(
                launch,
                GemmQDenseNativeCall {
                    weight,
                    w_seg: None,
                    m,
                    q8_1: run.v(ChunkSlot::Q8X)?,
                    dst: run.v(ChunkSlot::ProjA)?,
                    ld: g.attn.ld,
                    col_off,
                    fixup: run.v(ChunkSlot::Fixup)?,
                },
            )?;
        }
    }
    Ok(())
}

// Independent of StepParams. Every KV8 attention tile sets this word on the owning stream.
const KV8_LENGTH_OFFSET: usize = CPF_ATTN_PART_CAP - size_of::<i32>();
const KV8_ATTN_TILE_ROWS: usize = 16;
/// The bulk-row domain of the unstaged KV8 attention path. The scratch layout bound
/// (`kv8_scratch_layout`: part_bytes + 2·(m·2048) B) must stay under KV8_LENGTH_OFFSET
/// (≈ 33.7 MB total including attention scratch at 4,096 rows).
const KV8_BULK_ROWS: usize = 4096;

/// A native attention tile keeps its absolute first query position, not the chunk end.
/// Returns `(tile rows, first query's key count)` after checking the complete chunk end.
pub(super) fn kv8_attention_tile(
    p0: usize,
    m: usize,
    row: usize,
) -> Result<(usize, i32), EngError> {
    if !(1..=KV8_BULK_ROWS).contains(&m) || row >= m {
        return Err(EngError::BadRequest(format!(
            "prefill chunk: KV8 tile requires 1..={KV8_BULK_ROWS} bulk rows and row < m"
        )));
    }
    let end = p0
        .checked_add(m)
        .ok_or_else(|| EngError::BadRequest("prefill chunk: KV8 position overflows".to_owned()))?;
    i32::try_from(end)
        .map_err(|_| EngError::BadRequest("prefill chunk: KV8 length exceeds i32".to_owned()))?;
    // row < m and the complete end was checked above.
    let length = i32::try_from(p0 + row + 1)
        .map_err(|_| EngError::BadRequest("prefill chunk: KV8 length exceeds i32".to_owned()))?;
    Ok(((m - row).min(KV8_ATTN_TILE_ROWS), length))
}

/// Byte extent of strided live rows, relative to their slot rather than its backing arena.
pub(super) fn kv8_row_extent(
    capacity: usize,
    row: usize,
    m: usize,
    stride: usize,
    live: usize,
) -> Result<(usize, usize), EngError> {
    let extent = || {
        let offset = row.checked_mul(stride)?;
        let bytes = m.checked_sub(1)?.checked_mul(stride)?.checked_add(live)?;
        let end = offset.checked_add(bytes)?;
        (live > 0 && live <= stride && end <= capacity).then_some((offset, bytes))
    };
    extent().ok_or_else(|| {
        EngError::MemoryPlan("prefill chunk: KV8 row extent does not fit".to_owned())
    })
}

/// `(attention bytes, K offset, V offset, one row-block's bytes)`. Attention scratch is reused
/// across tiles. All-M K/V and the independent word remain disjoint from it.
pub(super) fn kv8_scratch_layout(
    m: usize,
    capacity: usize,
) -> Result<(usize, usize, usize, usize), EngError> {
    kv8_attention_tile(0, m, 0)?;
    let part_bytes =
        attn_q8_part_bytes(m.min(KV8_ATTN_TILE_ROWS), 2, 256, AttnSplit::Q8.max_splits)?;
    let layout = || {
        let rows = m.checked_mul(2)?.checked_mul(256)?.checked_mul(4)?;
        let k = part_bytes;
        let v = k.checked_add(rows)?;
        let end = v.checked_add(rows)?;
        (end <= KV8_LENGTH_OFFSET && capacity >= CPF_ATTN_PART_CAP)
            .then_some((part_bytes, k, v, rows))
    };
    layout().ok_or_else(|| {
        EngError::MemoryPlan(
            "prefill chunk: KV8 scratch overlaps or exceeds part capacity".to_owned(),
        )
    })
}

struct Kv8Parts<'a> {
    k: DeviceRange<'a>,
    v: DeviceRange<'a>,
    part: DeviceRange<'a>,
    length: DeviceRange<'a>,
}

fn part_view<'a>(
    part: DeviceRange<'a>,
    offset: usize,
    bytes: usize,
) -> Result<DeviceRange<'a>, EngError> {
    match (offset.checked_add(bytes), part.offset().checked_add(offset)) {
        (Some(end), Some(start)) if end <= part.bytes() => part.buffer().range(start, bytes),
        _ => Err(EngError::MemoryPlan(
            "prefill chunk: KV8 part subrange does not fit".to_owned(),
        )),
    }
}

/// Q36 bulk work admits 1..=4096 rows. Unstaged KV8 attention uses tiles of at most 16 rows.
fn kv8_parts<'a>(run: &ChunkRun<'a, '_>) -> Result<Kv8Parts<'a>, EngError> {
    let g = run.model.geometry;
    let m = run.rows.m();
    // The single-device step pins the whole Q36 head geometry; only a CARD
    // geometry may halve the heads (heads_q 8, heads_kv 1) at the same
    // head_dim 256. Single-device plans keep the (16, 2) guard this file
    // always had; the card half is admitted only when the model says card.
    let heads_ok = (g.attn.heads_q, g.attn.heads_kv) == (16, 2)
        || (run.model.card && (g.attn.heads_q, g.attn.heads_kv) == (8, 1));
    if g.attn.head_dim != 256 || !heads_ok {
        return Err(EngError::BadRequest(
            "prefill chunk: kv mode: the KV8 body requires Q36 D256 heads".to_owned(),
        ));
    }
    kv8_attention_tile(run.rows.p0(), m, 0)?;
    let (bytes, k, v, rows) = kv8_scratch_layout(m, run.bufs.part.bytes())?;
    // Prove all live rows before the first launch, including strided projection gates.
    kv8_attention_rows(run, 0, m)?;
    Ok(Kv8Parts {
        k: part_view(run.bufs.part, k, rows)?,
        v: part_view(run.bufs.part, v, rows)?,
        part: part_view(run.bufs.part, 0, bytes)?,
        length: part_view(run.bufs.part, KV8_LENGTH_OFFSET, size_of::<i32>())?,
    })
}

/// Stage 4a, preparation and the mode-specific KV append of the layer's ordinal.
pub(super) fn attn_prep(run: &ChunkRun<'_, '_>, ctx: &LayerCtx<'_, '_>) -> Result<(), EngError> {
    let launch = ctx.launch;
    let (g, status) = (run.model.geometry, ctx.status);
    let kv8 = if run.state.layout().kv.mode == KvMode::Int8G32 {
        Some(kv8_parts(run)?)
    } else {
        None
    };
    let mode = if let Some(parts) = &kv8 {
        PrepChunkMode::RowsOut {
            k_rows: parts.k,
            v_rows: parts.v,
        }
    } else {
        PrepChunkMode::AppendFp16 {
            k_cache: run.state.kv_plane(ctx.ord, Plane::K)?,
            v_cache: run.state.kv_plane(ctx.ord, Plane::V)?,
        }
    };
    kv_hadamard::specialist_chunk_attn_prep(
        (launch.ctx, launch.stream),
        (run.state, ctx.ord, g),
        [run.rows.m(), run.rows.p0()],
        AttnPrepChunkCall {
            shape: chunk_prep_shape(g, &run.rows, run.state.layout().kv.capacity),
            rope: RopeParams {
                eps: g.eps,
                rope_base: g.attn.rope_base,
            },
            proj: run.v(ChunkSlot::ProjA)?,
            norms: Some((
                ctx.weights.raw(Role::AttnQNorm)?,
                ctx.weights.raw(Role::AttnKNorm)?,
            )),
            q: run.v(ChunkSlot::Q)?,
            mode,
            status: Some(status),
            inv_freq: inv_freq_range(run.model.inv_freq)?,
        },
        kv8.as_ref()
            .map(|p| (kv8_shape(g, run.state.layout().kv.capacity), p.k, p.v)),
    )?;
    if let Some(parts) = kv8
        && let Some(sp) = &run.sparse
        && let Some(plane) = sp.plane_for(ctx.ord)
    {
        // The sketch of the just-committed rows: same stream, after the quantize, so it
        // reads exactly the f32 k bytes `kv8_chunk` committed. `cell = position`, so the
        // sketch rows of this chunk are [p0, p0 + m) and match the KV cells one to one.
        // The host-side selection gate (sketch prefix) grows only when the whole chunk
        // revalidates, so these cells are never selectable early; a failed launch fails
        // the chunk (poison), never a partially initialized sketch.
        let exec = sp.exec;
        launch.ctx.sparse_sketch_chunk(
            launch.stream,
            SparseSketchShape {
                rows: run.rows.m(),
                n_kv_head: exec.n_kv_head(),
                head_dim: exec.head_dim(),
                rank: exec.rank(),
                cells: exec.cells(),
            },
            SparseSketchData {
                k: parts.k,
                basis: exec.basis_range()?,
                sketch: exec.sketch_plane(plane)?,
            },
            run.rows.p0(),
        )?;
    }
    Ok(())
}

/// One Q8 tile beats deep-prefix staging for the measured short chunks.
pub(super) fn kv8_use_segments(rows: usize) -> bool {
    rows > KV8_ATTN_TILE_ROWS
}

/// Query subtiles share the fixed part buffer without shrinking the admitted chunk.
pub(super) fn kv8_segment_query_rows(
    geometry: CpfAttnGeometry,
    segments: usize,
) -> Result<usize, EngError> {
    if geometry.m == 0 || !(1..=CPF_ATTN_MAX_SPLITS).contains(&segments) {
        return Err(EngError::BadRequest(
            "prefill chunk: invalid segmented query plan".into(),
        ));
    }
    let plan = CpfAttnPlan {
        q_tile: CPF_ATTN_Q_TILE,
        max_splits: segments,
        min_keys: CPF_ATTN_MIN_KEYS,
    };
    let mut query = geometry;
    loop {
        if cpf_attn_part_bytes(query, plan)? <= CPF_ATTN_PART_CAP {
            return Ok(query.m);
        }
        if query.m <= CPF_ATTN_Q_TILE {
            return Err(EngError::MemoryPlan(
                "prefill chunk: segmented attention partials exceed the fixed part cap".into(),
            ));
        }
        query.m = query.m.div_ceil(2);
    }
}

/// Q/output rows are packed. Projection gates retain the full fused projection stride.
fn kv8_attention_rows<'a>(
    run: &'a ChunkRun<'_, '_>,
    row: usize,
    m: usize,
) -> Result<[DeviceRange<'a>; 3], EngError> {
    let a = &run.model.geometry.attn;
    let width = a.q_width.checked_mul(4).ok_or_else(|| {
        EngError::MemoryPlan("prefill chunk: KV8 query width overflows".to_owned())
    })?;
    let ld = a.ld.checked_mul(4).ok_or_else(|| {
        EngError::MemoryPlan("prefill chunk: KV8 projection stride overflows".to_owned())
    })?;
    let gate = width.checked_mul(2).ok_or_else(|| {
        EngError::MemoryPlan("prefill chunk: KV8 gate width overflows".to_owned())
    })?;
    let view = |slot, stride, live| {
        let range = run.v(slot)?;
        let (offset, bytes) = kv8_row_extent(range.bytes(), row, m, stride, live)?;
        part_view(range, offset, bytes)
    };
    Ok([
        view(ChunkSlot::Q, width, width)?,
        view(ChunkSlot::ProjA, ld, gate)?,
        view(ChunkSlot::AttnOut, width, width)?,
    ])
}

/// Stage 5a alone is tiled. Prep/StoredHalf append have already written every chunk key. FULL span
/// and the tile-local first length preserve each query's absolute causal prefix.
fn attn_flash_kv8(run: &ChunkRun<'_, '_>, ctx: &LayerCtx<'_, '_>) -> Result<(), EngError> {
    let g = run.model.geometry;
    let parts = kv8_parts(run)?;
    for row in (0..run.rows.m()).step_by(KV8_ATTN_TILE_ROWS) {
        let (m, first_length) = kv8_attention_tile(run.rows.p0(), run.rows.m(), row)?;
        let [q, proj, out] = kv8_attention_rows(run, row, m)?;
        // The existing checked copy is stream-ordered but blocking. No fixture initialization
        // or StepParams word is required, including after reset or an FP16 attention plan.
        parts.length.buffer().write_at(
            ctx.launch.stream,
            parts.length.offset(),
            &first_length.to_le_bytes(),
        )?;
        let mut shape = attn_q8_shape(g, run.state.layout().kv.capacity);
        shape.m = m;
        ctx.launch.ctx.attn_decode_q8(
            ctx.launch.stream,
            AttnDecodeQ8Call {
                shape,
                span: AttnSpan::FULL,
                split: AttnSplit::Q8,
                scale: g.attn.scale,
                q,
                proj: (!run.state.kv_transform().uses_hadamard()).then_some(proj),
                k_codes: run.state.kv_plane(ctx.ord, Plane::K)?,
                k_scales: run.state.kv_plane(ctx.ord, Plane::KScales)?,
                v_codes: run.state.kv_plane(ctx.ord, Plane::V)?,
                v_scales: run.state.kv_plane(ctx.ord, Plane::VScales)?,
                kv_len: parts.length,
                part: parts.part,
                out,
            },
        )?;
    }
    Ok(())
}

/// Whether direct KV8 tensor-core prefill attention is active on this device.
/// Set `FIFI_Q36_KV8_PREFILL_STAGED=1` to force the legacy FP16 staging path.
pub(super) fn kv8_direct_prefill_active(
    ctx: &crate::kernels::cuda::CudaContext,
    g: &MixerGeometry,
) -> Result<bool, EngError> {
    let staged = std::env::var_os("FIFI_Q36_KV8_PREFILL_STAGED").is_some_and(|v| v == "1");
    Ok(!staged
        && g.attn.head_dim == 256
        && g.attn.heads_q == 8 * g.attn.heads_kv
        && ctx.attn_prefill_q8_d256_supported()?)
}

fn attn_flash_kv8_direct(run: &ChunkRun<'_, '_>, ctx: &LayerCtx<'_, '_>) -> Result<(), EngError> {
    let launch = ctx.launch;
    let (g, status) = (run.model.geometry, ctx.status);
    let capacity = run.state.layout().kv.capacity;
    let views = [
        kv8_plane_view(
            run.state.kv_plane(ctx.ord, Plane::K)?,
            run.state.kv_plane(ctx.ord, Plane::KScales)?,
            capacity,
            g.attn.head_dim,
        ),
        kv8_plane_view(
            run.state.kv_plane(ctx.ord, Plane::V)?,
            run.state.kv_plane(ctx.ord, Plane::VScales)?,
            capacity,
            g.attn.head_dim,
        ),
    ];
    let query_rows = kv8_segment_query_rows(chunk_attn_geometry(g, run.rows.m()), 1)?;
    for row in (0..run.rows.m()).step_by(query_rows) {
        let m = query_rows.min(run.rows.m() - row);
        let rows = ChunkRows::new(run.rows.p0() + row, m, capacity, run.bufs.m_sess)?;
        let [q, proj, out] = if row == 0 && m == run.rows.m() {
            [
                run.v(ChunkSlot::Q)?,
                run.v(ChunkSlot::ProjA)?,
                run.v(ChunkSlot::AttnOut)?,
            ]
        } else {
            kv8_attention_rows(run, row, m)?
        };
        let plan = cpf_attn_launch_plan(chunk_attn_geometry(g, m), rows.end(), 0, run.bufs.nsm)?;
        launch.ctx.attn_prefill(
            launch.stream,
            AttnPrefillCall {
                storage: views[0].layout.storage,
                kv_views: Some(views),
                shape: chunk_attn_shape(g, &rows, capacity),
                span: CpfAttnSpan::FULL,
                split: CpfAttnSplit {
                    max_splits: plan.max_splits,
                    min_keys: plan.min_keys,
                },
                q_tile: CPF_ATTN_Q_TILE,
                scale: g.attn.scale,
                q,
                proj: (!run.state.kv_transform().uses_hadamard()).then_some(proj),
                sinks: None,
                k_cache: views[0].payload,
                v_cache: views[1].payload,
                part: run.bufs.part,
                out,
                status: Some(status),
            },
        )?;
    }
    Ok(())
}

/// Stage 5a, the flash attention: the launch plan's split, the flat-capped `part`.
pub(super) fn attn_flash(run: &ChunkRun<'_, '_>, ctx: &LayerCtx<'_, '_>) -> Result<(), EngError> {
    let (g, m, end) = (run.model.geometry, run.rows.m(), run.rows.end());
    let st = run.bufs.kv8_staging;
    let pl = |p| run.state.kv_plane(ctx.ord, p);
    if run.state.layout().kv.mode != KvMode::Int8G32 {
        attn_flash_fp16(
            run,
            ctx,
            run.state.layout().kv.capacity,
            [pl(Plane::K)?, pl(Plane::V)?],
        )?;
    } else if let Some(s) =
        st.filter(|s| s.plan.covers(end) || (s.segmented && kv8_use_segments(m)))
    {
        if s.plan.covers(end) && m <= 2048 {
            attn_flash_staged(run, ctx, s)?;
        } else {
            attn_flash_segmented(run, ctx, s)?;
        }
    } else if kv8_direct_prefill_active(ctx.launch.ctx, g)? {
        attn_flash_kv8_direct(run, ctx)?;
    } else {
        attn_flash_kv8(run, ctx)?;
    }
    let rw = |s| run.v(s);
    kv_hadamard::specialist_finish_attn_out(
        (ctx.launch.ctx, ctx.launch.stream),
        (run.state, ctx.ord, g),
        m,
        [rw(ChunkSlot::AttnOut)?, rw(ChunkSlot::ProjA)?],
    )
}

fn kv8_stage_segment(
    run: &ChunkRun<'_, '_>,
    ctx: &LayerCtx<'_, '_>,
    staging: Kv8Staging<'_>,
    segment: &AttnPrefillSegment,
) -> Result<(), EngError> {
    let a = &run.model.geometry.attn;
    for (codes, scales, out) in [
        (Plane::K, Plane::KScales, staging.planes[0]),
        (Plane::V, Plane::VScales, staging.planes[1]),
    ] {
        ctx.launch.ctx.kv8_dequant_segment(
            ctx.launch.stream,
            Kv8DequantCall {
                shape: Kv8DequantShape {
                    capacity: run.state.layout().kv.capacity,
                    rows: segment.key_rows,
                    n_kv_head: a.heads_kv,
                    head_dim: a.head_dim,
                },
                codes: run.state.kv_plane(ctx.ord, codes)?,
                scales: run.state.kv_plane(ctx.ord, scales)?,
                out,
            },
            segment.key_origin,
        )?;
    }
    Ok(())
}

fn attn_flash_segmented(
    run: &ChunkRun<'_, '_>,
    ctx: &LayerCtx<'_, '_>,
    staging: Kv8Staging<'_>,
) -> Result<(), EngError> {
    let g = run.model.geometry;
    let stage_rows = staging.plan.capacity;
    let query_rows = kv8_segment_query_rows(
        chunk_attn_geometry(g, run.rows.m()),
        run.rows.end().div_ceil(stage_rows),
    )?;
    for row in (0..run.rows.m()).step_by(query_rows) {
        let m = query_rows.min(run.rows.m() - row);
        let rows = ChunkRows::new(
            run.rows.p0() + row,
            m,
            run.state.layout().kv.capacity,
            run.bufs.m_sess,
        )?;
        let [q, proj, out] = kv8_attention_rows(run, row, m)?;
        let call = || AttnPrefillCall {
            storage: AttnKvStorage::F16,
            kv_views: None,
            shape: chunk_attn_shape(g, &rows, stage_rows),
            span: CpfAttnSpan::FULL,
            split: CpfAttnSplit {
                max_splits: rows.end().div_ceil(stage_rows),
                min_keys: CPF_ATTN_MIN_KEYS,
            },
            q_tile: CPF_ATTN_Q_TILE,
            scale: g.attn.scale,
            q,
            proj: (!run.state.kv_transform().uses_hadamard()).then_some(proj),
            sinks: None,
            k_cache: staging.planes[0],
            v_cache: staging.planes[1],
            part: run.bufs.part,
            out,
            status: Some(ctx.status),
        };
        // Same-stream order protects stage/part reuse without a host wait.
        for (part_index, key_origin) in (0..rows.end()).step_by(stage_rows).enumerate() {
            let segment = AttnPrefillSegment {
                key_origin,
                key_rows: stage_rows.min(rows.end() - key_origin),
                part_index,
            };
            kv8_stage_segment(run, ctx, staging, &segment)?;
            ctx.launch
                .ctx
                .attn_prefill_part(ctx.launch.stream, call(), segment)?;
            run.segmented_parts
                .set(run.segmented_parts.get().saturating_add(1));
        }
        ctx.launch
            .ctx
            .attn_prefill_combine(ctx.launch.stream, call())?;
    }
    Ok(())
}

fn attn_flash_staged(
    run: &ChunkRun<'_, '_>,
    ctx: &LayerCtx<'_, '_>,
    staging: Kv8Staging<'_>,
) -> Result<(), EngError> {
    let a = &run.model.geometry.attn;
    // KV8 packing precedes this stage on the same stream, including the current chunk.
    for (codes, scales, out) in [
        (Plane::K, Plane::KScales, staging.planes[0]),
        (Plane::V, Plane::VScales, staging.planes[1]),
    ] {
        ctx.launch.ctx.kv8_dequant(
            ctx.launch.stream,
            Kv8DequantCall {
                shape: Kv8DequantShape {
                    capacity: run.state.layout().kv.capacity,
                    rows: run.rows.end(),
                    n_kv_head: a.heads_kv,
                    head_dim: a.head_dim,
                },
                codes: run.state.kv_plane(ctx.ord, codes)?,
                scales: run.state.kv_plane(ctx.ord, scales)?,
                out,
            },
        )?;
    }
    attn_flash_fp16(run, ctx, staging.plan.capacity, staging.planes)
}

pub(super) fn attn_flash_fp16(
    run: &ChunkRun<'_, '_>,
    ctx: &LayerCtx<'_, '_>,
    capacity: usize,
    [k_cache, v_cache]: [DeviceRange<'_>; 2],
) -> Result<(), EngError> {
    let launch = ctx.launch;
    let (g, m, status) = (run.model.geometry, run.rows.m(), ctx.status);
    let plan = cpf_attn_launch_plan(chunk_attn_geometry(g, m), run.rows.end(), 0, run.bufs.nsm)?;
    launch.ctx.attn_prefill(
        launch.stream,
        AttnPrefillCall {
            storage: AttnKvStorage::F16,
            kv_views: None,
            shape: chunk_attn_shape(g, &run.rows, capacity),
            span: CpfAttnSpan::FULL,
            split: CpfAttnSplit {
                max_splits: plan.max_splits,
                min_keys: plan.min_keys,
            },
            q_tile: CPF_ATTN_Q_TILE,
            scale: g.attn.scale,
            q: run.v(ChunkSlot::Q)?,
            proj: (!run.state.kv_transform().uses_hadamard()).then_some(run.v(ChunkSlot::ProjA)?),
            sinks: None,
            k_cache,
            v_cache,
            part: run.bufs.part,
            out: run.v(ChunkSlot::AttnOut)?,
            status: Some(status),
        },
    )
}

/// Stage 6a, `QuantAOut`.
pub(super) fn quant_a_out(run: &ChunkRun<'_, '_>, ctx: &LayerCtx<'_, '_>) -> Result<(), EngError> {
    let launch = ctx.launch;
    let weight = ctx.weights.native(Role::AttnOutput)?;
    if use_gemm_dq(launch.ctx, weight) {
        // attn_out reads the f32 rows through the dequantizing GEMM: Q8OA stays idle.
        return Ok(());
    }
    run.dense_input(
        launch,
        GemmQQuantizeCall {
            k: weight.k(),
            row_stride: run.model.geometry.attn.q_width,
            m: run.rows.m(),
            x: run.v(ChunkSlot::AttnOut)?,
            y: run.v(ChunkSlot::Q8OA)?,
        },
    )
}

/// Stage 7a, `AttnOut`.
pub(super) fn attn_out(run: &ChunkRun<'_, '_>, ctx: &LayerCtx<'_, '_>) -> Result<(), EngError> {
    let launch = ctx.launch;
    let (m, g) = (run.rows.m(), run.model.geometry);
    if !dense_gemm_dq(
        launch.ctx,
        launch.stream,
        ctx.weights.native(Role::AttnOutput)?,
        None,
        run.v(ChunkSlot::AttnOut)?,
        g.attn.q_width,
        run.v(ChunkSlot::Delta)?,
        g.hidden,
        0,
        m,
    )? {
        run.dense(
            launch,
            GemmQDenseNativeCall {
                weight: ctx.weights.native(Role::AttnOutput)?,
                w_seg: None,
                m,
                q8_1: run.v(ChunkSlot::Q8OA)?,
                dst: run.v(ChunkSlot::Delta)?,
                ld: g.hidden,
                col_off: 0,
                fixup: run.v(ChunkSlot::Fixup)?,
            },
        )
    } else {
        Ok(())
    }
}
/// Stage 8, `NormF`.
pub(super) fn norm_f(run: &ChunkRun<'_, '_>, ctx: &LayerCtx<'_, '_>) -> Result<(), EngError> {
    let launch = ctx.launch;
    let g = run.model.geometry;
    launch.ctx.add_norm_pack(
        launch.stream,
        AddNormCall {
            m: run.rows.m(),
            n: g.hidden,
            eps: g.eps,
            h: run.v(ChunkSlot::Hidden)?,
            delta: Some(run.v(ChunkSlot::Delta)?),
            weight: ctx.weights.raw(Role::PostAttentionNorm)?,
            xf: run.v(ChunkSlot::XfF)?,
            norm_out: Some(run.v(ChunkSlot::X2)?),
        },
    )
}

/// The native blocks of a MoE projection or stack. `check_model` refused every other load (D5, D6),
/// so this only fails on a model that skipped its check.
fn native_dense<'b>(weight: &'b DenseWeight<'_>) -> Result<&'b NativeWeight, EngError> {
    match weight {
        DenseWeight::Native(weight) => Ok(weight),
        DenseWeight::Tiled(_) => Err(EngError::BadRequest(
            "prefill chunk: layout: the projection is not loaded native".to_owned(),
        )),
    }
}

fn native_stack<'b>(stack: &'b StackWeights<'_>) -> Result<&'b NativeWeight, EngError> {
    match stack {
        StackWeights::Native(weight) => Ok(weight),
        StackWeights::Tiled(_) => Err(EngError::BadRequest(
            "prefill chunk: layout: the expert stack is not loaded native".to_owned(),
        )),
    }
}

/// The one in/out contract of the MoE block. Inputs: `x2` f32 `[m][hidden]` (read only), router
/// `ids` i32 `[m][top_k]` (read only), `weights` f32 `[m][top_k]`, `shared_gate` f32 `[m]`, and `h`
/// f32 `[m][hidden]`. Output: `h = h + Σ_r weights[t][r]·down_r + shared_gate[t]·shared_t` in
/// place, plus status bits into `status`.
pub(super) struct MoeChunkIo<'b> {
    pub(super) m: usize,
    pub(super) dims: MoeDims,
    pub(super) x2: DeviceRange<'b>,
    pub(super) ids: DeviceRange<'b>,
    pub(super) weights: DeviceRange<'b>,
    pub(super) shared_gate: DeviceRange<'b>,
    pub(super) h: DeviceRange<'b>,
    pub(super) status: DeviceRange<'b>,
    pub(super) scratch: &'b ChunkViews<'b>,
}

/// Maximum distinct cold channels per layer staged in `ColdStaging`, shared from `tiered`.
pub(super) use super::super::tiered::COLD_CHANNELS_MAX;

pub(super) enum ChunkMoe<'a, 'w> {
    Resident(&'a MoeLayerWeights<'w>),
    Tiered {
        runtime: &'a mut TieredRuntime<'w>,
        layer: usize,
    },
}

/// Stages 10-17, ENQUEUE ONLY.
pub(super) fn run_chunk_moe(
    launch: &Launch<'_>,
    moe: ChunkMoe<'_, '_>,
    io: &MoeChunkIo<'_>,
    marks: Option<&mut Vec<(usize, Stage, crate::kernels::cuda::TimingEvent)>>,
) -> Result<(), EngError> {
    match moe {
        ChunkMoe::Resident(mw) => {
            run_chunk_shared(launch, mw, io)?;
            run_chunk_routed(launch, mw, io)?;
            combine_chunk_moe(launch, io)
        }
        ChunkMoe::Tiered { runtime, layer } => run_chunk_tiered(launch, runtime, layer, io, marks),
    }
}

/// Per-stage chunk trace prints, on only with Q36_TIERED_TRACE=1. Production logs stay quiet. The
/// diagnostics earned their keep during bring-up.
fn tiered_trace() -> bool {
    static TRACE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *TRACE.get_or_init(|| std::env::var_os("Q36_TIERED_TRACE").is_some_and(|v| v == "1"))
}

/// The tiered chunk MoE keeps the shared expert unchanged. The routed stages run against the BANK
/// stacks and the COLD STAGING stacks with host-built grouped ids. Only the OVERFLOW misses (beyond
/// the staging cut) are served by the CPU pool.
///
/// The stages mirror `run_chunk_shared` + `run_chunk_routed` + `combine_chunk_moe` with four
/// differences. (1) The route readback is HOST-side: M rows of ids and weights come back in one
/// pinned batch. `begin_chunk_layer` classifies them three ways: bank hit, cold staging channel
/// with its REAL weight, or overflow miss. (2) The grouped ids are ONE dense upload plus two SPAN
/// wraps. The bank and cold launches read adjacent column spans of the same tables. The kernel
/// addresses each expert's columns absolutely. Thus the two launches' gate/up/down write DISJOINT
/// token-slot rows of the shared Gu/Down buffers. (3) The cold experts are staged first:
/// stack-major pinned-ring DMAs into the staging bank, enqueue-only, stream-ordered before the cold
/// launches. (4) The CPU partial joins via one extra M-row `moe_combine` (top_k 1, weights ones, in
/// place) only for overflow picks left by the staging cut.
fn run_chunk_tiered(
    launch: &Launch<'_>,
    runtime: &mut TieredRuntime<'_>,
    layer: usize,
    io: &MoeChunkIo<'_>,
    mut marks: Option<&mut Vec<(usize, Stage, crate::kernels::cuda::TimingEvent)>>,
) -> Result<(), EngError> {
    let (ctx, stream, m, dims) = (launch.ctx, launch.stream, io.m, &io.dims);
    let top_k = dims.top_k;
    let hidden = dims.hidden;
    let slots = runtime.slots();
    // One timing mark per MoE sub-stage: the stream interval between consecutive
    // marks is that family's GPU time (same convention as the mixer gpu_marks).
    let mut mark = |stage: Stage| -> Result<(), EngError> {
        if let Some(v) = marks.as_deref_mut() {
            let event = ctx.event_timing()?;
            stream.record_timing(&event)?;
            v.push((layer, stage, event));
        }
        Ok(())
    };
    mark(Stage::MoeStart)?;

    // Enqueue the batched route readback (M x top_k ids + weights + M x hidden normed
    // rows, one pinned batch into the REUSED route buffer), run the shared expert
    // while it flies, THEN wait: the shared expert's launches execute under the
    // readback's host wait.
    let t0 = std::time::Instant::now();
    let ids_bytes = m * top_k * 4;
    let weights_bytes = m * top_k * 4;
    let hidden_bytes = m * hidden * 4;
    let ids_range = io.ids.buffer().range(io.ids.offset(), ids_bytes)?;
    let weights_range = io
        .weights
        .buffer()
        .range(io.weights.offset(), weights_bytes)?;
    let x2_range = io.x2.buffer().range(io.x2.offset(), hidden_bytes)?;
    let layout = runtime.route_enqueue(
        ctx,
        stream,
        ids_range,
        weights_range,
        x2_range,
        m,
        top_k,
        hidden,
    )?;
    let weights = runtime.layer_weights(layer)?;
    run_chunk_shared(launch, &weights, io)?;
    let (route_ids, route_weights) = runtime.route_finish(layout)?;
    mark(Stage::MoeShared)?;
    let t_readback = t0.elapsed();

    // The host classification (&mut runtime): validate every row, classify every pick.
    // Only ids and weights flow per row — the CPU pool reads the hidden block
    // zero-copy out of the pinned route buffer (`pool_dispatch`).
    let rows: Vec<super::super::tiered::host::ChunkRouteRow> = (0..m)
        .map(|r| super::super::tiered::host::ChunkRouteRow {
            ids: route_ids[r * top_k..(r + 1) * top_k].to_vec(),
            weights: route_weights[r * top_k..(r + 1) * top_k].to_vec(),
        })
        .collect();
    let t1 = std::time::Instant::now();
    let (plan, misses, cold) =
        runtime
            .begin_chunk(layer, &rows)
            .map_err(|e| EngError::Backend {
                operation: "tiered_chunk_host",
                message: e.to_string(),
            })?;
    let t_classify = t1.elapsed();
    if tiered_trace() {
        eprintln!(
            "tiered-chunk: layer {layer}: {} cold staged, {} overflow experts",
            cold.len(),
            misses.len()
        );
    }

    // Start the grouped pool serving of the OVERFLOW BEFORE the GPU stages: the CPU
    // work overlaps the GPU launches (the chunk's whole reason for existing).
    let pending = runtime.pool_dispatch(layer, &misses, layout, m)?;

    // Build and upload the host ids, patch the weights — BEFORE the cold fills: the
    // table uploads are blocking writes, and queued behind the fill DMAs each would
    // stall the host a fill's worth (measured 2.9 ms/layer); on a nearly drained
    // stream they return in tens of microseconds.
    let t3 = std::time::Instant::now();
    let d = io.scratch;
    let ids = build_tiered_host_ids(stream, &plan, m, top_k, slots, d)?;
    patch_tiered_weights(stream, &plan, io)?;
    let t_ids = t3.elapsed();

    // Stage the cold experts (enqueue-only DMAs; the launches below read them in
    // stream order). The staging list is channel-ordered and consecutive channels
    // are contiguous in the staging stacks, so each ring slot carries a BATCH of
    // slices as one wide DMA (a 590 KiB copy runs the PCIe link at a third of what
    // a 2.4 MiB one reaches).
    let t2 = std::time::Instant::now();
    let region = runtime.cold_region();
    runtime.stage_cold(layer, ctx, stream, &cold, &region)?;
    mark(Stage::MoeStage)?;
    let t_stage = t2.elapsed();

    // Stages 12-16 against the bank stacks and the cold staging stacks: gather
    // quantize, grouped GEMM (gate, up, down), swiglu. The launch code mirrors
    // run_chunk_routed's stages 12-16 with the two span sets over the bank and
    // staging stacks.
    let weights = runtime.routed_chunk_weights(stream, layer)?;
    let cold_w = if ids.cold.is_some() {
        Some(runtime.cold_weights(layer)?)
    } else {
        None
    };
    let gate = native_stack(&weights.gate)?;
    let up = native_stack(&weights.up)?;
    mark(Stage::MoeScatter)?;
    let gu = d.get(ChunkSlot::Gu)?;
    let (up_off, up_len) = routed_up_view(gu.bytes(), dims)?;
    let up_dst = gu.buffer().range(gu.offset() + up_off, up_len)?;
    let launch_mmid =
        |weight: &NativeWeight,
         ids_set: &GemmQIds<'_>,
         x: &RoutedX<'_, '_>,
         ld: usize,
         dst: DeviceRange<'_>|
         -> Result<(), EngError> { routed_gemm(ctx, stream, weight, ids_set, x, ld, dst) };
    let q8s = RoutedX {
        q8: d.get(ChunkSlot::Q8S)?,
        rows: io.x2,
        row_stride: hidden,
        per_slot: false,
        quant: RoutedQuant {
            ids: &ids.combined,
            cursor: Q8Cursor::default(),
        },
    };
    launch_mmid(gate, &ids.bank, &q8s, 2 * dims.inter, gu)?;
    launch_mmid(up, &ids.bank, &q8s, 2 * dims.inter, up_dst)?;
    mark(Stage::MoeBankUp)?;
    if let (Some(cold_ids), Some((cold_gate, cold_up, _))) = (&ids.cold, &cold_w) {
        launch_mmid(cold_gate, cold_ids, &q8s, 2 * dims.inter, gu)?;
        launch_mmid(cold_up, cold_ids, &q8s, 2 * dims.inter, up_dst)?;
    }
    mark(Stage::MoeColdUp)?;
    ctx.swiglu_rows(
        stream,
        SwigluRowsCall {
            shape: routed_swiglu(m, dims),
            gu: d.get(ChunkSlot::Gu)?,
            act: d.get(ChunkSlot::Act)?,
        },
    )?;
    mark(Stage::MoeSwiglu)?;
    let down = native_stack(&weights.down)?;
    let q8act = RoutedX {
        q8: d.get(ChunkSlot::Q8Act)?,
        rows: d.get(ChunkSlot::Act)?,
        row_stride: dims.inter,
        per_slot: true,
        quant: RoutedQuant {
            ids: &ids.combined,
            cursor: Q8Cursor::default(),
        },
    };
    if tiered_trace() {
        eprintln!(
            "tiered-chunk: gather: k={} ncols={}",
            dims.inter,
            ids.combined.shape().total_cols()
        );
    }
    mark(Stage::MoeGather)?;
    launch_mmid(
        down,
        &ids.bank,
        &q8act,
        dims.hidden,
        d.get(ChunkSlot::Down)?,
    )?;
    mark(Stage::MoeBankDown)?;
    if let (Some(cold_ids), Some((_, _, cold_down))) = (&ids.cold, &cold_w) {
        launch_mmid(
            cold_down,
            cold_ids,
            &q8act,
            dims.hidden,
            d.get(ChunkSlot::Down)?,
        )?;
    }
    mark(Stage::MoeColdDown)?;
    if tiered_trace() {
        eprintln!("tiered-chunk: down grouped OK");
    }

    let t_launches = t3.elapsed();
    // Stage 17, the combine with the patched weights.
    if tiered_trace() {
        eprintln!(
            "tiered-chunk: combine: m={} hidden={} top_k={} down_bytes={} h_bytes={}",
            io.m,
            io.dims.hidden,
            io.dims.top_k,
            io.scratch.get(ChunkSlot::Down)?.bytes(),
            io.h.bytes()
        );
    }
    combine_chunk_moe(launch, io)?;
    mark(Stage::MoeCombine)?;
    if tiered_trace() {
        eprintln!("tiered-chunk: combine OK");
    }

    // Join the CPU work and add the partial: one M-row moe_combine (top_k 1,
    // weights ones, in place) adding `partial` to the block output.
    if tiered_trace() {
        eprintln!(
            "tiered-chunk: layer {layer} ms: readback {:.1} classify {:.1} stage {:.1} ids {:.1} launches {:.1} overflow {}",
            t_readback.as_secs_f64() * 1e3,
            t_classify.as_secs_f64() * 1e3,
            t_stage.as_secs_f64() * 1e3,
            t_ids.as_secs_f64() * 1e3,
            (t_launches - t_ids).as_secs_f64() * 1e3,
            misses.len()
        );
    }
    if let Some(pending) = pending {
        let tj = std::time::Instant::now();
        let partial = pending
            .finish(runtime.pool_timeout())
            .map_err(|e| EngError::Backend {
                operation: "tiered_chunk_pool_join",
                message: format!("{e:?}"),
            })?;
        if tiered_trace() {
            eprintln!(
                "tiered-chunk: layer {layer} pool join ms: {:.1}",
                tj.elapsed().as_secs_f64() * 1e3
            );
        }
        if partial.len() != m * hidden || partial.iter().any(|v| !v.is_finite()) {
            return Err(EngError::Backend {
                operation: "tiered_chunk_partial",
                message: format!(
                    "the partial holds {} values (want {} x {}) or a non-finite one",
                    partial.len(),
                    m,
                    hidden
                ),
            });
        }
        // Upload the partial and add it: 1.0 * partial through a second M-row
        // moe_combine (top_k 1, in place — the M-row twin of add_cpu_partial), via
        // the REUSED pinned staging and device buffer instead of a fresh pageable
        // upload per layer.
        if tiered_trace() {
            eprintln!(
                "tiered-chunk: uploading the CPU partial ({} bytes)",
                partial.len() * 4
            );
        }
        runtime.add_pool_partial(ctx, stream, io.h, &partial, m, hidden)?;
        if tiered_trace() {
            eprintln!("tiered-chunk: partial add OK");
        }
    }
    Ok(())
}

/// The grouped-ids layout of one chunk layer's picks spans TWO weight stacks: the bank slots
/// and the cold staging channels. `ids_dst` (the m*top_k flat pick indices) holds the bank columns
/// first (slot order), then the cold columns (channel order). It remains a permutation of the token
/// slots. `expert_bounds` (slots + cold + 1 rising bounds) spans the whole domain. Thus the bank
/// launch reads its head as its own table, and the cold launch reads its tail. In
/// gemm_q_common.cuh, the kernel treats each expert's pair as ABSOLUTE column offsets into the one
/// full-width q8_1 buffer and the one ids_dst table. Grouping takes two passes. Every pick with a
/// slot of its own claims its group and marks the row's used slots. A cold pick claims its CHANNEL,
/// which is distinct per row since a row's picks are distinct experts. Then the OVERFLOW misses
/// (weight 0.0, the picks the CPU serves beyond the staging cut) spread round-robin over the slots.
/// They skip every slot their own row already holds a column in. One column per (row, slot) keeps
/// every group at <= m entries and ids_dst a permutation. A plain round-robin broke both the moment
/// a spread miss landed on a slot its token had already hit. A hot slot holding all m rows gained
/// misses on top: "expert N holds m+k columns, above m", the check_host_ids refusal.
#[derive(Debug)]
pub(super) struct TieredChunkGroups {
    pub(super) ids_dst: Vec<i32>,
    pub(super) expert_bounds: Vec<i32>,
    /// The cold channels with columns (the cold span is `bounds[slots]..bounds[slots+cold]`).
    pub(super) cold_count: usize,
}

/// Maximum distinct cold channels per layer staged in `ColdStaging`, shared from `tiered`.
/// Ints of the bounds table of one tiered chunk layer: one bound per bank slot and per cold
/// channel, and one more for the first. The launch builds exactly this many and the arena slot is
/// planned for the most any plan can ask.
pub(super) const fn tiered_bounds_ints(slots: usize, cold_channels: usize) -> usize {
    slots + cold_channels + 1
}

pub(super) fn group_tiered_picks(
    slot_ids: &[i32],
    weights: &[f32],
    cold_ids: &[i32],
    m: usize,
    top_k: usize,
    slots: usize,
) -> Result<TieredChunkGroups, EngError> {
    if slot_ids.len() != cold_ids.len() || weights.len() != slot_ids.len() {
        return Err(EngError::BadRequest(format!(
            "tiered chunk: {} slot ids, {} weights and {} cold ids",
            slot_ids.len(),
            weights.len(),
            cold_ids.len()
        )));
    }
    let mut groups: Vec<Vec<i32>> = vec![Vec::new(); slots];
    let mut cold_groups: Vec<Vec<i32>> = Vec::new();
    let words = slots.div_ceil(64);
    let mut used = vec![0u64; m * words];
    let mut spread_set: Vec<usize> = Vec::new();
    for (flat, ((&slot_id, &weight), &cold)) in
        slot_ids.iter().zip(weights).zip(cold_ids).enumerate()
    {
        let flat_i32 = i32::try_from(flat)
            .map_err(|_| EngError::BadRequest(String::from("tiered chunk: column overflow")))?;
        if cold >= 0 {
            let channel = usize::try_from(cold).unwrap_or(usize::MAX);
            if channel >= COLD_CHANNELS_MAX {
                return Err(EngError::BadRequest(format!(
                    "tiered chunk: cold channel {channel} is past the {COLD_CHANNELS_MAX} a layer stages"
                )));
            }
            // Grow-only: `resize(channel + 1)` alone would TRUNCATE the table when a
            // lower channel follows a higher one (Vec::resize shrinks too), and
            // `len().max(channel) + 1` ratchets past every real channel.
            cold_groups.resize(cold_groups.len().max(channel + 1), Vec::new());
            cold_groups[channel].push(flat_i32);
            continue;
        }
        // shortcut: a bank hit in slot 0 whose router weight is exactly 0.0 is
        // classified as a spread miss here; numerically identical (weight 0 adds
        // nothing), costs one spare CPU column — re-encode slot ids if a plan
        // flag is ever added.
        let target = if weight == 0.0 && slot_id <= 0 {
            spread_set.push(flat);
            continue;
        } else if slot_id > 0 {
            usize::try_from(slot_id).unwrap_or(0)
        } else {
            0
        };
        groups
            .get_mut(target)
            .map(|g| g.push(flat_i32))
            .ok_or_else(|| {
                EngError::BadRequest(format!("tiered chunk: slot {target} of {slots}"))
            })?;
        used[flat / top_k * words + target / 64] |= 1u64 << (target % 64);
    }
    let mut spread = 0usize;
    for flat in spread_set {
        let flat_i32 = i32::try_from(flat)
            .map_err(|_| EngError::BadRequest(String::from("tiered chunk: column overflow")))?;
        let row_words = &mut used[flat / top_k * words..flat / top_k * words + words];
        // At most top_k slots of this row are marked, so this scan finds a free slot
        // while slots > top_k; the counter turns the misconfigured remainder (every
        // slot already used by one row) into a refusal instead of a spin.
        let mut tries = 0;
        while row_words[spread / 64] >> (spread % 64) & 1 == 1 {
            spread = (spread + 1) % slots.max(1);
            tries += 1;
            if tries > slots {
                return Err(EngError::BadRequest(format!(
                    "tiered chunk: every one of the {slots} slots already holds a column of row {} \
                     (top_k {top_k}) — no free slot for its miss",
                    flat / top_k
                )));
            }
        }
        let target = spread;
        row_words[target / 64] |= 1u64 << (target % 64);
        groups
            .get_mut(target)
            .map(|g| g.push(flat_i32))
            .ok_or_else(|| {
                EngError::BadRequest(format!("tiered chunk: slot {target} of {slots}"))
            })?;
        spread = (spread + 1) % slots.max(1);
    }
    // Compact: the bank groups, then the cold groups; the bounds span the whole domain.
    let mut ids_dst = Vec::with_capacity(m * top_k);
    let mut expert_bounds = Vec::with_capacity(tiered_bounds_ints(slots, cold_groups.len()));
    expert_bounds.push(0i32);
    for group in groups.iter().chain(&cold_groups) {
        ids_dst.extend_from_slice(group);
        expert_bounds.push(i32::try_from(ids_dst.len()).unwrap_or(i32::MAX));
    }
    Ok(TieredChunkGroups {
        ids_dst,
        expert_bounds,
        cold_count: cold_groups.len(),
    })
}

/// The three id sets of one chunk layer share one table upload: the dense set (scatter and gather),
/// the bank span, and the cold span. The bank and cold spans are the two grouped-launch families.
/// The cold set is `None` for a layer that stages no expert (a grouped launch refuses
/// `n_experts < 1`).
pub(super) struct TieredLaunchIds<'b> {
    pub(super) combined: GemmQIds<'b>,
    pub(super) bank: GemmQIds<'b>,
    pub(super) cold: Option<GemmQIds<'b>>,
}

/// Builds, uploads, and wraps the grouped ids from the chunk plan. One dense `GemmQIds::from_host`
/// writes the combined tables (the full permutation). Then the bank and cold launches WRAP the same
/// device tables over their column spans. The bank reads the bounds head, and the cold reads the
/// tail at byte offset `slots * 4`. Thus no second upload can race the launches' reads.
fn build_tiered_host_ids<'b>(
    stream: &crate::kernels::cuda::DeviceStream,
    plan: &super::super::tiered::host::ChunkLayerPlanHost,
    m: usize,
    top_k: usize,
    slots: usize,
    d: &'b ChunkViews<'b>,
) -> Result<TieredLaunchIds<'b>, EngError> {
    let groups = group_tiered_picks(
        &plan.slot_ids,
        &plan.device_weights,
        &plan.cold_ids,
        m,
        top_k,
        slots,
    )?;
    let (ne, cold_count) = (m * top_k, groups.cold_count);
    let channels = if cold_count > 0 {
        cold_count.max(top_k)
    } else {
        0
    };
    let mut dense_bounds = groups.expert_bounds.clone();
    dense_bounds.resize(slots + channels + 1, i32::try_from(ne).unwrap_or(i32::MAX));
    let bank_columns = usize::try_from(dense_bounds[slots]).unwrap_or(0);
    let table =
        |bounds: crate::kernels::cuda::DeviceRange<'b>| -> Result<GemmQIdsOut<'b>, EngError> {
            Ok(GemmQIdsOut {
                ids_src1: d.get(ChunkSlot::IdsSrc1)?,
                ids_dst: d.get(ChunkSlot::IdsDst)?,
                expert_bounds: bounds,
            })
        };
    let combined = GemmQIds::from_host(
        stream,
        GemmQIdsShape {
            n_experts: slots + channels,
            m,
            top_k,
        },
        HostIds {
            ids_dst: &groups.ids_dst,
            expert_bounds: &dense_bounds,
        },
        table(d.get(ChunkSlot::ExpertBounds)?)?,
    )?;
    let bank = GemmQIds::wrap(
        GemmQIdsShape {
            n_experts: slots,
            m,
            top_k,
        },
        HostIds {
            ids_dst: &groups.ids_dst,
            expert_bounds: &dense_bounds[..slots + 1],
        },
        (0, bank_columns),
        table(d.get(ChunkSlot::ExpertBounds)?)?,
    )?;
    let cold = if cold_count > 0 {
        let bounds = dense_bounds[slots..].to_vec();
        let whole = d.get(ChunkSlot::ExpertBounds)?;
        let tail = whole
            .buffer()
            .range(whole.offset() + slots * 4, (channels + 1) * 4)?;
        Some(GemmQIds::wrap(
            GemmQIdsShape {
                n_experts: channels,
                m,
                top_k,
            },
            HostIds {
                ids_dst: &groups.ids_dst,
                expert_bounds: &bounds,
            },
            (bank_columns, ne),
            table(tail)?,
        )?)
    } else {
        None
    };
    Ok(TieredLaunchIds {
        combined,
        bank,
        cold,
    })
}

/// Patches the device TopkWeight with the plan's weights (misses are 0.0, hits carry
/// the router's weight — the same contract the decode plan's device_weights hold).
fn patch_tiered_weights(
    stream: &crate::kernels::cuda::DeviceStream,
    plan: &super::super::tiered::host::ChunkLayerPlanHost,
    io: &MoeChunkIo<'_>,
) -> Result<(), EngError> {
    let bytes: Vec<u8> = plan
        .device_weights
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect();
    io.weights
        .buffer()
        .write_at(stream, io.weights.offset(), &bytes)
}

/// Stages 10a-f, the shared expert. Diagnostic runs replace only its projections.
pub(super) fn run_chunk_shared(
    launch: &Launch<'_>,
    mw: &MoeLayerWeights<'_>,
    io: &MoeChunkIo<'_>,
) -> Result<(), EngError> {
    let (ctx, stream, m, dims, d) = (launch.ctx, launch.stream, io.m, &io.dims, io.scratch);
    // 10a-f, the shared expert.
    let (gate_w, up_w, down_w) = (
        native_dense(&mw.shared_gate)?,
        native_dense(&mw.shared_up)?,
        native_dense(&mw.shared_down)?,
    );
    // The gemm_q halves share one universal q8_1 buffer;
    // a gemm_dq half reads the f32 rows and imposes nothing on it.
    let q8x2 = Q8Cursor::default();
    let cols = shared_cols(dims);
    for (weight, (_, col_off)) in [(gate_w, cols[0]), (up_w, cols[1])] {
        if !dense_gemm_dq(
            ctx,
            stream,
            weight,
            None,
            io.x2,
            dims.hidden,
            d.get(ChunkSlot::GuSh)?,
            2 * dims.shared_inter,
            col_off,
            m,
        )? {
            q8x2.ensure(|| {
                ctx.gemm_q_quantize(
                    stream,
                    GemmQQuantizeCall {
                        k: weight.k(),
                        row_stride: dims.hidden,
                        m,
                        x: io.x2,
                        y: d.get(ChunkSlot::Q8X2)?,
                    },
                )
            })?;
            ctx.gemm_q_dense_native(
                stream,
                GemmQDenseNativeCall {
                    weight,
                    w_seg: None,
                    m,
                    q8_1: d.get(ChunkSlot::Q8X2)?,
                    dst: d.get(ChunkSlot::GuSh)?,
                    ld: 2 * dims.shared_inter,
                    col_off,
                    fixup: d.get(ChunkSlot::Fixup)?,
                },
            )?;
        }
    }
    if tiered_trace() {
        eprintln!("tiered-chunk: launching swiglu");
    }
    ctx.swiglu_rows(
        stream,
        SwigluRowsCall {
            shape: shared_swiglu(m, dims),
            gu: d.get(ChunkSlot::GuSh)?,
            act: d.get(ChunkSlot::ActSh)?,
        },
    )?;
    if !use_gemm_dq(ctx, down_w) {
        ctx.gemm_q_quantize(
            stream,
            GemmQQuantizeCall {
                k: down_w.k(),
                row_stride: dims.shared_inter,
                m,
                x: d.get(ChunkSlot::ActSh)?,
                y: d.get(ChunkSlot::Q8Ash)?,
            },
        )?;
    }
    if !dense_gemm_dq(
        ctx,
        stream,
        down_w,
        None,
        d.get(ChunkSlot::ActSh)?,
        dims.shared_inter,
        d.get(ChunkSlot::ShOut)?,
        dims.hidden,
        0,
        m,
    )? {
        ctx.gemm_q_dense_native(
            stream,
            GemmQDenseNativeCall {
                weight: down_w,
                w_seg: None,
                m,
                q8_1: d.get(ChunkSlot::Q8Ash)?,
                dst: d.get(ChunkSlot::ShOut)?,
                ld: dims.hidden,
                col_off: 0,
                fixup: d.get(ChunkSlot::Fixup)?,
            },
        )?;
    }
    Ok(())
}

/// Stages 11-16, the grouped routed projections and their existing nonlinear operation.
pub(super) fn run_chunk_routed(
    launch: &Launch<'_>,
    mw: &MoeLayerWeights<'_>,
    io: &MoeChunkIo<'_>,
) -> Result<(), EngError> {
    run_chunk_routed_timed(launch, mw, io, None)
}

pub(super) fn run_chunk_routed_timed(
    launch: &Launch<'_>,
    mw: &MoeLayerWeights<'_>,
    io: &MoeChunkIo<'_>,
    mut timing: Option<&mut RoutedTiming>,
) -> Result<(), EngError> {
    let (ctx, stream, m, dims, d) = (launch.ctx, launch.stream, io.m, &io.dims, io.scratch);
    // 11, the ids guard and builder.
    let ids = ctx.gemm_q_build_ids(
        stream,
        GemmQBuildIdsCall {
            shape: chunk_mmid_shape(dims, m),
            ids: io.ids,
            ids_g: d.get(ChunkSlot::IdsG)?,
            ids_src1: d.get(ChunkSlot::IdsSrc1)?,
            ids_dst: d.get(ChunkSlot::IdsDst)?,
            expert_bounds: d.get(ChunkSlot::ExpertBounds)?,
            status: Some(io.status),
        },
    )?;
    // 12, the scatter quantize of the gate/up input, for the stacks that read q8_1.
    let gate = native_stack(&mw.gate)?;
    let up = native_stack(&mw.up)?;
    // 13a and 13b, the gate and up launches; the up half through the derived sub-view.
    let gu = d.get(ChunkSlot::Gu)?;
    let (up_off, up_len) = routed_up_view(gu.bytes(), dims)?;
    let up_dst = gu.buffer().range(gu.offset() + up_off, up_len)?;
    let mut launch_mmid = |index: usize,
                           weight: &NativeWeight,
                           x: &RoutedX<'_, '_>,
                           ld: usize,
                           dst: DeviceRange<'_>| {
        if let Some(timing) = timing.as_deref_mut() {
            timing.start(index, weight, stream)?;
        }
        routed_gemm(ctx, stream, weight, &ids, x, ld, dst)?;
        if let Some(timing) = timing.as_deref_mut() {
            timing.finish(index, stream)?;
        }
        Ok::<(), EngError>(())
    };
    let q8s = RoutedX {
        q8: d.get(ChunkSlot::Q8S)?,
        rows: io.x2,
        row_stride: dims.hidden,
        per_slot: false,
        quant: RoutedQuant {
            ids: &ids,
            cursor: Q8Cursor::default(),
        },
    };
    launch_mmid(0, gate, &q8s, 2 * dims.inter, gu)?;
    launch_mmid(1, up, &q8s, 2 * dims.inter, up_dst)?;
    // 14-16, the SwiGLU, the gather quantize and the down launch.
    if tiered_trace() {
        eprintln!("tiered-chunk: launching swiglu");
    }
    ctx.swiglu_rows(
        stream,
        SwigluRowsCall {
            shape: routed_swiglu(m, dims),
            gu: d.get(ChunkSlot::Gu)?,
            act: d.get(ChunkSlot::Act)?,
        },
    )?;
    let down = native_stack(&mw.down)?;
    let q8act = RoutedX {
        q8: d.get(ChunkSlot::Q8Act)?,
        rows: d.get(ChunkSlot::Act)?,
        row_stride: dims.inter,
        per_slot: true,
        quant: RoutedQuant {
            ids: &ids,
            cursor: Q8Cursor::default(),
        },
    };
    launch_mmid(2, down, &q8act, dims.hidden, d.get(ChunkSlot::Down)?)
}

/// Stage 17, unchanged for every diagnostic class.
pub(super) fn combine_chunk_moe(launch: &Launch<'_>, io: &MoeChunkIo<'_>) -> Result<(), EngError> {
    let (dims, d) = (&io.dims, io.scratch);
    launch.ctx.moe_combine(
        launch.stream,
        CombineCall {
            shape: chunk_combine_shape(dims, io.m),
            res: io.h,
            down: d.get(ChunkSlot::Down)?,
            weights: io.weights,
            shared: Some(SharedTerm {
                gate: io.shared_gate,
                row: d.get(ChunkSlot::ShOut)?,
            }),
            out: CombineOut::InPlace,
        },
    )
}
/// The router call's buffers: stage 9 binds the two raw router buffers itself, never
/// `&MoeLayerWeights`, so a tiered `ChunkModel::router(layer)` changes one line.
pub(super) struct RouteIo<'b> {
    pub(super) m: usize,
    pub(super) dims: MoeDims,
    pub(super) x2: DeviceRange<'b>,
    pub(super) logits: DeviceRange<'b>,
    pub(super) ids: DeviceRange<'b>,
    pub(super) weights: DeviceRange<'b>,
    pub(super) shared_gate: DeviceRange<'b>,
    pub(super) status: DeviceRange<'b>,
    pub(super) router: &'b DeviceBuffer,
    pub(super) router_shared: &'b DeviceBuffer,
}

/// Stage 9, the router.
pub(super) fn run_chunk_route(launch: &Launch<'_>, io: &RouteIo<'_>) -> Result<(), EngError> {
    launch.ctx.router(
        launch.stream,
        RouterCall {
            shape: chunk_router_shape(&io.dims, io.m),
            x: io.x2,
            weights: RouterWeights {
                w: whole(io.router)?,
                w_shared: Some(whole(io.router_shared)?),
            },
            logits: io.logits,
            out: RouterOut {
                ids: io.ids,
                weights: io.weights,
                shared_gate: Some(io.shared_gate),
                status: io.status,
            },
        },
    )
}

// ---- the layer walk and the body --------------------------------------------------------------

/// Stage 9 inside the layer walk.
pub(super) fn chunk_route(run: &ChunkRun<'_, '_>, ctx: &LayerCtx<'_, '_>) -> Result<(), EngError> {
    let launch = ctx.launch;
    let (router, router_shared) = ctx.moe.router();
    run_chunk_route(
        launch,
        &RouteIo {
            m: run.rows.m(),
            dims: run.model.dims_at(run.rows.m()),
            x2: run.v(ChunkSlot::X2)?,
            logits: run.v(ChunkSlot::Logits)?,
            ids: run.v(ChunkSlot::TopkId)?,
            weights: run.v(ChunkSlot::TopkWeight)?,
            shared_gate: run.v(ChunkSlot::SharedGate)?,
            status: ctx.status,
            router,
            router_shared,
        },
    )
}

/// The MoE dispatch inside the layer walk: v1 always the Resident arm (tiered sessions take
/// the per-token path, `chunk_ready`).
fn chunk_moe(
    run: &ChunkRun<'_, '_>,
    ctx: &LayerCtx<'_, '_>,
    marks: Option<&mut Vec<(usize, Stage, crate::kernels::cuda::TimingEvent)>>,
) -> Result<(), EngError> {
    let launch = ctx.launch;
    let io = MoeChunkIo {
        m: run.rows.m(),
        dims: run.model.dims_at(run.rows.m()),
        x2: run.v(ChunkSlot::X2)?,
        ids: run.v(ChunkSlot::TopkId)?,
        weights: run.v(ChunkSlot::TopkWeight)?,
        shared_gate: run.v(ChunkSlot::SharedGate)?,
        h: run.v(ChunkSlot::Hidden)?,
        status: ctx.status,
        scratch: &run.bufs.views,
    };
    // The tiered arm: the chunk MoE runs against the bank stacks + CPU misses.
    if let Some(cell) = run.tiered {
        let mut runtime = cell.borrow_mut();
        return run_chunk_moe(
            launch,
            ChunkMoe::Tiered {
                runtime: &mut runtime,
                layer: ctx.layer,
            },
            &io,
            marks,
        );
    }
    let LayerMoe::Native(moe) = ctx.moe else {
        unreachable!("the tiered arm returned above");
    };
    #[cfg(test)]
    if run.kernel_class != ChunkKernelClass::Production {
        diagnostic_shared(launch, moe, &io)?;
        if run.kernel_class == ChunkKernelClass::AllMmvq {
            diagnostic_routed(launch, moe, &io)?;
        } else {
            run_chunk_routed(launch, moe, &io)?;
        }
        return combine_chunk_moe(launch, &io);
    }
    run_chunk_moe(launch, ChunkMoe::Resident(moe), &io, None)
}

fn chunk_layer<T>(blocks: &[T], layer: usize) -> Result<&T, EngError> {
    blocks.get(layer).ok_or_else(|| {
        EngError::BadRequest(format!("prefill chunk: layer {layer} has no MoE block"))
    })
}

/// One layer of the chunk: the state ranges by the layer's `ordinal`, the weights by `layer`
/// itself, every stage in `layer_stages` order. A given `gpu_marks` receives one timing event per
/// stage launch (the piece's GPU-time profile under Q36_TIERED_TRACE).
pub(super) fn run_chunk_layer(
    launch: &Launch<'_>,
    run: &ChunkRun<'_, '_>,
    status: DeviceRange<'_>,
    layer: usize,
    trace_piece: Option<u32>,
    mut gpu_marks: Option<&mut Vec<(usize, Stage, crate::kernels::cuda::TimingEvent)>>,
) -> Result<(), EngError> {
    let slot = run.model.table.slot(layer)?;
    // A tiered chunk session routes through run.tiered: the moe slice is empty
    // (the stacks live in the banks), so the layer dispatch skips it entirely.
    let moe = if let Some(cell) = run.tiered {
        let (router, router_shared) = cell.borrow().router_of(layer)?;
        LayerMoe::Tiered {
            router,
            router_shared,
        }
    } else {
        match &run.model.weights {
            ChunkWeights::Native { moe, .. } => LayerMoe::Native(chunk_layer(moe, layer)?),
        }
    };
    let ctx = LayerCtx {
        launch,
        weights: run.model.weights.mixer().layer_weights(layer)?,
        moe,
        ord: slot.ordinal,
        layer,
        kind: slot.kind,
        status,
        q8x: Q8Cursor::default(),
    };
    for stage in layer_stages(slot.kind)? {
        let stage_t0 = std::time::Instant::now();
        match stage {
            Stage::NormA => norm_a(run, &ctx)?,
            Stage::QuantA => quant_a(run, &ctx)?,
            Stage::DeltaProj => delta_proj(run, &ctx)?,
            Stage::Conv => delta_conv(run, &ctx)?,
            Stage::Scan => delta_scan(run, &ctx)?,
            Stage::QuantDOut => quant_d_out(run, &ctx)?,
            Stage::SsmOut => ssm_out(run, &ctx)?,
            Stage::AttnProj => attn_proj(run, &ctx)?,
            Stage::Prep => attn_prep(run, &ctx)?,
            Stage::Flash => attn_flash(run, &ctx)?,
            Stage::QuantAOut => quant_a_out(run, &ctx)?,
            Stage::AttnOut => attn_out(run, &ctx)?,
            Stage::NormF => norm_f(run, &ctx)?,
            Stage::Route => chunk_route(run, &ctx)?,
            Stage::Moe => {
                // The trace dump of the pre-mixer-out residual: X2 is final here (NormF and
                // Route only read it), and the MoE block is about to consume it.
                if let Some(piece) = trace_piece {
                    // `hidden` from the model dims: the X2 slot is cap-sized, so the
                    // range's byte length is not m rows of hidden.
                    let dims = run.model.dims_at(run.rows.m());
                    let rows = super::trace::prefill_tail(
                        launch,
                        &run.v(ChunkSlot::X2)?,
                        run.rows.m(),
                        dims.hidden,
                    )?;
                    super::super::trace::write_prefill_rows(piece, layer, &rows)?;
                }
                chunk_moe(run, &ctx, gpu_marks.as_deref_mut())?
            }
            // The timing-event labels are recorded inside the tiered MoE arm; they
            // are never yielded by `layer_stages` and cannot drive a launch here.
            stage @ (Stage::MoeStart
            | Stage::MoeShared
            | Stage::MoeStage
            | Stage::MoeScatter
            | Stage::MoeBankUp
            | Stage::MoeColdUp
            | Stage::MoeSwiglu
            | Stage::MoeGather
            | Stage::MoeBankDown
            | Stage::MoeColdDown
            | Stage::MoeCombine) => {
                return Err(EngError::BadRequest(format!(
                    "prefill chunk: {stage:?} is a timing label, not a runnable stage"
                )));
            }
        }
        if tiered_trace() {
            eprintln!(
                "chunk-stage L{layer} {stage:?}: {:.2} ms",
                stage_t0.elapsed().as_secs_f64() * 1e3
            );
        }
        if let Some(marks) = gpu_marks.as_deref_mut() {
            let event = launch.ctx.event_timing()?;
            launch.stream.record_timing(&event)?;
            marks.push((layer, stage, event));
        }
        phase_timing::serve::note_stage(launch.stream, stage, slot.kind)?;
    }
    Ok(())
}

/// The chunk layer loop: every host guard runs before the first launch, then the embedding
/// and every layer run on the state's owning stream. Resolves the prefill word ONCE. Every stage
/// takes it as a range. KV8 accepts bulk M up to 4096. Unstaged attention uses tiles up to 16. Each
/// tile initializes its independent part-tail carrier with a blocking write. FP16 and staged KV8
/// attention are enqueue-only. Normal chunk publication is unchanged.
pub(super) fn run_chunk_body(launch: &Launch<'_>, run: &ChunkRun<'_, '_>) -> Result<(), EngError> {
    run.state.check_chunk(launch.stream)?;
    if run.rows.end() > run.state.layout().kv.capacity {
        return Err(EngError::ContextLimit(format!(
            "prefill chunk: rows: p0 {} + m {} passes the context cap {}",
            run.rows.p0(),
            run.rows.m(),
            run.state.layout().kv.capacity
        )));
    }
    if run.state.layout().kv.mode == KvMode::Int8G32 {
        // Prove the bounded shapes and disjoint workspace before the first launch.
        kv8_parts(run)?;
    }
    let status = run.state.word(Word::PrefillStatus)?;
    phase_timing::serve::begin(launch.ctx, run.rows.p0(), run.rows.m(), run.model.layers)?;
    phase_timing::serve::note(launch.stream, "start")?;
    chunk_embed(launch, run, status)?;
    phase_timing::serve::note(launch.stream, "embed")?;
    // One prefill-piece index for every layer of the piece (resident_trace's counter).
    let trace_piece = super::super::trace::begin_prefill();
    // The GPU-time profile of the piece (Q36_TIERED_TRACE=1): one timing event per
    // stage launch, drained and summed after the layer loop. Stream time between a
    // stage's marks includes any stream idle while the host classifies or waits, so
    // the split attributes wall to the stage that fences it on the stream.
    let gpu_profile = tiered_trace();
    let mut marks: Vec<(usize, Stage, crate::kernels::cuda::TimingEvent)> = Vec::new();
    for layer in 0..run.model.layers {
        run_chunk_layer(
            launch,
            run,
            status,
            layer,
            trace_piece,
            gpu_profile.then_some(&mut marks),
        )?;
    }
    if gpu_profile {
        launch.stream.synchronize()?;
        let mut totals: std::collections::BTreeMap<(usize, &'static str), (f32, usize)> =
            std::collections::BTreeMap::new();
        for pair in marks.windows(2) {
            let (l0, s0, e0) = (&pair[0].0, &pair[0].1, &pair[0].2);
            let (l1, _s1, e1) = (&pair[1].0, &pair[1].1, &pair[1].2);
            let ms = e0.elapsed_ms_since(e1)?;
            let name = if l0 == l1 {
                stage_name(*s0)
            } else {
                "layer-gap"
            };
            let slot = totals
                .entry((if l0 == l1 { *l0 } else { usize::MAX }, name))
                .or_default();
            slot.0 += ms;
            slot.1 += 1;
        }
        let mut by_stage: std::collections::BTreeMap<&'static str, (f32, usize)> =
            std::collections::BTreeMap::new();
        for ((_l, name), (ms, n)) in &totals {
            let slot = by_stage.entry(name).or_default();
            slot.0 += ms;
            slot.1 += n;
        }
        let mut lines: Vec<(f32, &'static str, usize)> = by_stage
            .into_iter()
            .map(|(name, (ms, n))| (ms, name, n))
            .collect();
        lines.sort_by(|a, b| b.0.total_cmp(&a.0));
        eprintln!(
            "chunk gpu-time by stage (stream ms, layers {}):",
            run.model.layers
        );
        for (ms, name, n) in &lines {
            eprintln!("  {name}: {ms:.1} ms ({n} marks)");
        }
    }
    Ok(())
}

/// Per-layer device pointer tables for a batched multi-sequence decode window.
pub(super) struct WindowTables<'a> {
    pub(super) conv: Vec<StateRows<'a>>,
    pub(super) rec: Vec<StateRows<'a>>,
    pub(super) kv: Vec<KvRows<'a>>,
    pub(super) kv_mode: KvMode,
}

fn window_kv_scratch<'a>(
    run: &ChunkRun<'a, '_>,
    kv_mode: KvMode,
) -> Result<(AttnSplit, DeviceRange<'a>, DeviceRange<'a>, DeviceRange<'a>), EngError> {
    let g = run.model.geometry;
    let m = run.rows.m();
    let split = match kv_mode {
        KvMode::Int8G32 => AttnSplit::Q8,
        KvMode::Fp16 => AttnSplit::STAGE1,
    };
    let part_bytes = attn_q8_part_bytes(m, g.attn.heads_kv, g.attn.head_dim, split.max_splits)?;
    let kv_bytes = m
        .checked_mul(g.attn.heads_kv)
        .and_then(|v| v.checked_mul(g.attn.head_dim))
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(|| EngError::MemoryPlan("window decode: kv row scratch overflows".into()))?;
    let k_off = part_bytes.next_multiple_of(16);
    let v_off = k_off
        .checked_add(kv_bytes)
        .map(|o| o.next_multiple_of(16))
        .ok_or_else(|| EngError::MemoryPlan("window decode: kv scratch offset overflows".into()))?;
    let part = part_view(run.bufs.part, 0, part_bytes)?;
    let k_rows = part_view(run.bufs.part, k_off, kv_bytes)?;
    let v_rows = part_view(run.bufs.part, v_off, kv_bytes)?;
    Ok((split, part, k_rows, v_rows))
}

/// Runs the embedding and all transformer layers of a batched multi-sequence decode window. It
/// reuses the chunk prefill arena and projections. It dispatches the four per-sequence state stages
/// through the `multi_row` kernels.
pub(super) fn run_window_body(
    launch: &Launch<'_>,
    run: &ChunkRun<'_, '_>,
    status: DeviceRange<'_>,
    tables: &WindowTables<'_>,
) -> Result<(), EngError> {
    let m = run.rows.m();
    let g = run.model.geometry;
    let (split, part, k_rows, v_rows) = window_kv_scratch(run, tables.kv_mode)?;
    chunk_embed(launch, run, status)?;
    for layer in 0..run.model.layers {
        let slot = run.model.table.slot(layer)?;
        let moe = match &run.model.weights {
            ChunkWeights::Native { moe, .. } => LayerMoe::Native(chunk_layer(moe, layer)?),
        };
        let ctx = LayerCtx {
            launch,
            weights: run.model.weights.mixer().layer_weights(layer)?,
            moe,
            ord: slot.ordinal,
            layer,
            kind: slot.kind,
            status,
            q8x: Q8Cursor::default(),
        };
        for stage in layer_stages(slot.kind)? {
            match stage {
                Stage::NormA => norm_a(run, &ctx)?,
                Stage::QuantA => quant_a(run, &ctx)?,
                Stage::DeltaProj => delta_proj(run, &ctx)?,
                Stage::Conv => launch.ctx.gdn_conv_multi(
                    launch.stream,
                    ConvMultiCall {
                        shape: ConvShape {
                            m,
                            channels: g.delta.channels,
                            ld: g.delta.ld,
                        },
                        proj: run.v(ChunkSlot::ProjD)?,
                        weights: ctx.weights.raw(Role::SsmConv1d)?,
                        states: &tables.conv[ctx.ord],
                        out: run.v(ChunkSlot::ConvOut)?,
                    },
                )?,
                Stage::Scan => launch.ctx.gdn_delta_multi(
                    launch.stream,
                    DeltaMultiCall {
                        shape: DeltaShape {
                            m,
                            ..delta_shape(g)
                        },
                        eps: g.eps,
                        conv: run.v(ChunkSlot::ConvOut)?,
                        proj: run.v(ChunkSlot::ProjD)?,
                        weights: DeltaWeights {
                            a: ctx.weights.raw(Role::SsmA)?,
                            dt_bias: ctx.weights.raw(Role::SsmDtBias)?,
                            norm_w: ctx.weights.raw(Role::SsmNorm)?,
                        },
                        states: &tables.rec[ctx.ord],
                        out: run.v(ChunkSlot::OOut)?,
                    },
                )?,
                Stage::QuantDOut => quant_d_out(run, &ctx)?,
                Stage::SsmOut => ssm_out(run, &ctx)?,
                Stage::AttnProj => attn_proj(run, &ctx)?,
                Stage::Prep => {
                    let kv_rows = &tables.kv[ctx.ord];
                    let a = &g.attn;
                    launch.ctx.attn_prep_multi(
                        launch.stream,
                        PrepMultiCall {
                            n_head: a.heads_q,
                            n_kv_head: a.heads_kv,
                            head_dim: a.head_dim,
                            n_rot: a.n_rot,
                            ld: a.ld,
                            rope: RopeParams {
                                eps: g.eps,
                                rope_base: a.rope_base,
                            },
                            proj: run.v(ChunkSlot::ProjA)?,
                            norms: Some((
                                ctx.weights.raw(Role::AttnQNorm)?,
                                ctx.weights.raw(Role::AttnKNorm)?,
                            )),
                            k_rows,
                            v_rows,
                            q: run.v(ChunkSlot::Q)?,
                            ring: 0,
                            rows: kv_rows,
                            inv_freq: inv_freq_range(run.model.inv_freq)?,
                        },
                    )?;
                    match tables.kv_mode {
                        KvMode::Int8G32 => launch.ctx.kv8_append_multi(
                            launch.stream,
                            AppendMultiCall {
                                shape: kv8_shape(g, 1),
                                k: k_rows,
                                v: v_rows,
                                rows: kv_rows,
                            },
                        )?,
                        KvMode::Fp16 => launch.ctx.kv16_append_multi(
                            launch.stream,
                            Append16MultiCall {
                                n_kv_head: a.heads_kv,
                                head_dim: a.head_dim,
                                k: k_rows,
                                v: v_rows,
                                rows: kv_rows,
                                ring: 0,
                            },
                        )?,
                    }
                }
                Stage::Flash => {
                    let mut shape = attn_q8_shape(g, 1);
                    shape.m = m;
                    let call = DecodeMultiCall {
                        shape,
                        span: AttnSpan::FULL,
                        split,
                        scale: g.attn.scale,
                        q: run.v(ChunkSlot::Q)?,
                        proj: Some(run.v(ChunkSlot::ProjA)?),
                        rows: &tables.kv[ctx.ord],
                        part,
                        out: run.v(ChunkSlot::AttnOut)?,
                    };
                    match tables.kv_mode {
                        KvMode::Int8G32 => launch.ctx.attn_decode_q8_multi(launch.stream, call)?,
                        KvMode::Fp16 => launch.ctx.attn_decode_multi(launch.stream, call)?,
                    }
                }
                Stage::QuantAOut => quant_a_out(run, &ctx)?,
                Stage::AttnOut => attn_out(run, &ctx)?,
                Stage::NormF => norm_f(run, &ctx)?,
                Stage::Route => chunk_route(run, &ctx)?,
                Stage::Moe => chunk_moe(run, &ctx, None)?,
                stage @ (Stage::MoeStart
                | Stage::MoeShared
                | Stage::MoeStage
                | Stage::MoeScatter
                | Stage::MoeBankUp
                | Stage::MoeColdUp
                | Stage::MoeSwiglu
                | Stage::MoeGather
                | Stage::MoeBankDown
                | Stage::MoeColdDown
                | Stage::MoeCombine) => {
                    return Err(EngError::BadRequest(format!(
                        "window decode: {stage:?} is a timing label, not a runnable stage"
                    )));
                }
            }
        }
    }
    Ok(())
}

/// Metadata for every [`Stage`] variant: `(stage, trace_name, phase_name, default_tag)`.
/// `NormA` and `QuantA` override their class prefix to `attn:` on [`AttentionKind::Full`].
const STAGE_META: [(Stage, &str, &str, &str); 26] = [
    (Stage::NormA, "NormA", "norma", "gdn:norma"),
    (Stage::QuantA, "QuantA", "quanta", "gdn:quanta"),
    (Stage::DeltaProj, "DeltaProj", "deltaproj", "gdn:deltaproj"),
    (Stage::Conv, "Conv", "conv", "gdn:conv"),
    (Stage::Scan, "Scan", "scan", "gdn:scan"),
    (Stage::QuantDOut, "QuantDOut", "quantdout", "gdn:quantdout"),
    (Stage::SsmOut, "SsmOut", "ssmout", "gdn:ssmout"),
    (Stage::AttnProj, "AttnProj", "attnproj", "attn:attnproj"),
    (Stage::Prep, "Prep", "prep", "attn:prep"),
    (Stage::Flash, "Flash", "flash", "attn:flash"),
    (Stage::QuantAOut, "QuantAOut", "quantaout", "attn:quantaout"),
    (Stage::AttnOut, "AttnOut", "attnout", "attn:attnout"),
    (Stage::NormF, "NormF", "normf", "moe:normf"),
    (Stage::Route, "Route", "route", "moe:route"),
    (Stage::Moe, "Moe", "moe", "moe:moe"),
    (Stage::MoeStart, "MoeStart", "moestart", "moe:moestart"),
    (Stage::MoeShared, "MoeShared", "moeshared", "moe:moeshared"),
    (Stage::MoeStage, "MoeStage", "moestage", "moe:moestage"),
    (
        Stage::MoeScatter,
        "MoeScatter",
        "moescatter",
        "moe:moescatter",
    ),
    (Stage::MoeBankUp, "MoeBankUp", "moebankup", "moe:moebankup"),
    (Stage::MoeColdUp, "MoeColdUp", "moecoldup", "moe:moecoldup"),
    (Stage::MoeSwiglu, "MoeSwiglu", "moeswiglu", "moe:moeswiglu"),
    (Stage::MoeGather, "MoeGather", "moegather", "moe:moegather"),
    (
        Stage::MoeBankDown,
        "MoeBankDown",
        "moebankdown",
        "moe:moebankdown",
    ),
    (
        Stage::MoeColdDown,
        "MoeColdDown",
        "moecolddown",
        "moe:moecolddown",
    ),
    (
        Stage::MoeCombine,
        "MoeCombine",
        "moecombine",
        "moe:moecombine",
    ),
];

fn stage_meta(stage: Stage) -> (Stage, &'static str, &'static str, &'static str) {
    for &entry in &STAGE_META {
        if entry.0 == stage {
            return entry;
        }
    }
    unreachable!("every Stage variant is in STAGE_META")
}

/// The name of a stage for the trace profile (a static label per variant).
fn stage_name(stage: Stage) -> &'static str {
    stage_meta(stage).1
}

/// Phase attribution of one chunk body: [`run_chunk_body`] with a timing event after every stage of
/// every layer. The timed body mirrors the production body arm-for-arm. The production loop is the
/// source of truth. Keep the two in sync for any stage change.
///
/// The module itself is compiled unconditionally: the production loop's `FIFI_Q36_SERVE_PHASE`
/// hook (see [`serve`]) reuses `PhaseMarks` for serve-side attribution.
pub(super) mod phase_timing {
    use super::*;
    use crate::kernels::cuda::{CudaContext, DeviceStream, TimingEvent};

    /// The recorded marks of one body run: one event per stage boundary, tagged by stage.
    pub(crate) struct PhaseMarks {
        events: Vec<TimingEvent>,
        tags: Vec<&'static str>,
        next: usize,
    }

    impl PhaseMarks {
        /// `capacity` must cover every mark of one body run (2 + layers x stages + slack).
        pub(crate) fn new(ctx: &CudaContext, capacity: usize) -> Result<Self, EngError> {
            let events = (0..capacity)
                .map(|_| ctx.event_timing())
                .collect::<Result<Vec<_>, _>>()?;
            Ok(Self {
                events,
                tags: Vec::with_capacity(capacity),
                next: 0,
            })
        }

        fn mark(&mut self, stream: &DeviceStream, tag: &'static str) -> Result<(), EngError> {
            let at = self.next;
            self.next += 1;
            self.tags.push(tag);
            stream.record_timing(&self.events[at])
        }

        /// Milliseconds between consecutive marks, tagged by the mark that ended the span.
        /// Legal only after the caller synchronized the stream.
        pub(crate) fn shares(&self) -> Result<Vec<(&'static str, f32)>, EngError> {
            let mut out = Vec::with_capacity(self.next.saturating_sub(1));
            for at in 1..self.next {
                let span = self.events[at - 1].elapsed_ms_since(&self.events[at])?;
                out.push((self.tags[at], span));
            }
            Ok(out)
        }
    }

    pub(super) fn stage_name(stage: Stage) -> &'static str {
        stage_meta(stage).2
    }

    /// [`run_chunk_layer`] with a mark after every stage.
    fn run_chunk_layer_timed(
        launch: &Launch<'_>,
        run: &ChunkRun<'_, '_>,
        status: DeviceRange<'_>,
        layer: usize,
        marks: &mut PhaseMarks,
    ) -> Result<(), EngError> {
        let slot = run.model.table.slot(layer)?;
        let moe = match &run.model.weights {
            ChunkWeights::Native { moe, .. } => LayerMoe::Native(chunk_layer(moe, layer)?),
        };
        let ctx = LayerCtx {
            launch,
            weights: run.model.weights.mixer().layer_weights(layer)?,
            moe,
            ord: slot.ordinal,
            layer,
            kind: slot.kind,
            status,
            q8x: Q8Cursor::default(),
        };
        for stage in layer_stages(slot.kind)? {
            match stage {
                Stage::NormA => norm_a(run, &ctx)?,
                Stage::QuantA => quant_a(run, &ctx)?,
                Stage::DeltaProj => delta_proj(run, &ctx)?,
                Stage::Conv => delta_conv(run, &ctx)?,
                Stage::Scan => delta_scan(run, &ctx)?,
                Stage::QuantDOut => quant_d_out(run, &ctx)?,
                Stage::SsmOut => ssm_out(run, &ctx)?,
                Stage::AttnProj => attn_proj(run, &ctx)?,
                Stage::Prep => attn_prep(run, &ctx)?,
                Stage::Flash => attn_flash(run, &ctx)?,
                Stage::QuantAOut => quant_a_out(run, &ctx)?,
                Stage::AttnOut => attn_out(run, &ctx)?,
                Stage::NormF => norm_f(run, &ctx)?,
                Stage::Route => chunk_route(run, &ctx)?,
                Stage::Moe => {
                    let LayerMoe::Native(weights) = &moe else {
                        unreachable!("phase_timing: the native arm builds a native layer")
                    };
                    run_chunk_moe_timed(launch, weights, run, &ctx, marks)?
                }
                stage @ (Stage::MoeStart
                | Stage::MoeShared
                | Stage::MoeStage
                | Stage::MoeScatter
                | Stage::MoeBankUp
                | Stage::MoeColdUp
                | Stage::MoeSwiglu
                | Stage::MoeGather
                | Stage::MoeBankDown
                | Stage::MoeColdDown
                | Stage::MoeCombine) => {
                    return Err(EngError::BadRequest(format!(
                        "phase_timing: {stage:?} is a timing label, not a runnable stage"
                    )));
                }
            }
            marks.mark(launch.stream, stage_name(stage))?;
        }
        Ok(())
    }

    /// [`chunk_moe`] with the sub-mark split: shared (10a-f), routed (11-16: prep, gate+up,
    /// swiglu, gather+down) and combine (17). The `io` construction mirrors `chunk_moe`.
    fn run_chunk_moe_timed(
        launch: &Launch<'_>,
        moe: &MoeLayerWeights<'_>,
        run: &ChunkRun<'_, '_>,
        ctx: &LayerCtx<'_, '_>,
        marks: &mut PhaseMarks,
    ) -> Result<(), EngError> {
        let io = MoeChunkIo {
            m: run.rows.m(),
            dims: run.model.dims_at(run.rows.m()),
            x2: run.v(ChunkSlot::X2)?,
            ids: run.v(ChunkSlot::TopkId)?,
            weights: run.v(ChunkSlot::TopkWeight)?,
            shared_gate: run.v(ChunkSlot::SharedGate)?,
            h: run.v(ChunkSlot::Hidden)?,
            status: ctx.status,
            scratch: &run.bufs.views,
        };
        run_chunk_shared(launch, moe, &io)?;
        marks.mark(launch.stream, "moe_shared")?;
        run_chunk_routed_timed(launch, moe, &io, marks)?;
        marks.mark(launch.stream, "moe_routed")?;
        combine_chunk_moe(launch, &io)?;
        marks.mark(launch.stream, "moe_combine")
    }

    /// [`run_chunk_routed`] with marks after the ids build + scatter quant (prep), the gate+up
    /// launches (gu), the swiglu, and the gather quant + down launch (down).
    fn run_chunk_routed_timed(
        launch: &Launch<'_>,
        mw: &MoeLayerWeights<'_>,
        io: &MoeChunkIo<'_>,
        marks: &mut PhaseMarks,
    ) -> Result<(), EngError> {
        let (ctx, stream, m, dims, d) = (launch.ctx, launch.stream, io.m, &io.dims, io.scratch);
        let ids = ctx.gemm_q_build_ids(
            stream,
            GemmQBuildIdsCall {
                shape: chunk_mmid_shape(dims, m),
                ids: io.ids,
                ids_g: d.get(ChunkSlot::IdsG)?,
                ids_src1: d.get(ChunkSlot::IdsSrc1)?,
                ids_dst: d.get(ChunkSlot::IdsDst)?,
                expert_bounds: d.get(ChunkSlot::ExpertBounds)?,
                status: Some(io.status),
            },
        )?;
        let gate = native_stack(&mw.gate)?;
        let up = native_stack(&mw.up)?;
        marks.mark(stream, "moe_prep")?;
        let gu = d.get(ChunkSlot::Gu)?;
        let (up_off, up_len) = routed_up_view(gu.bytes(), dims)?;
        let up_dst = gu.buffer().range(gu.offset() + up_off, up_len)?;
        let launch_mmid =
            |weight: &NativeWeight, x: &RoutedX<'_, '_>, ld: usize, dst: DeviceRange<'_>| {
                routed_gemm(ctx, stream, weight, &ids, x, ld, dst)
            };
        let q8s = RoutedX {
            q8: d.get(ChunkSlot::Q8S)?,
            rows: io.x2,
            row_stride: dims.hidden,
            per_slot: false,
            quant: RoutedQuant {
                ids: &ids,
                cursor: Q8Cursor::default(),
            },
        };
        launch_mmid(gate, &q8s, 2 * dims.inter, gu)?;
        launch_mmid(up, &q8s, 2 * dims.inter, up_dst)?;
        marks.mark(stream, "moe_gu")?;
        ctx.swiglu_rows(
            stream,
            SwigluRowsCall {
                shape: routed_swiglu(m, dims),
                gu: d.get(ChunkSlot::Gu)?,
                act: d.get(ChunkSlot::Act)?,
            },
        )?;
        marks.mark(stream, "moe_swiglu")?;
        let down = native_stack(&mw.down)?;
        let q8act = RoutedX {
            q8: d.get(ChunkSlot::Q8Act)?,
            rows: d.get(ChunkSlot::Act)?,
            row_stride: dims.inter,
            per_slot: true,
            quant: RoutedQuant {
                ids: &ids,
                cursor: Q8Cursor::default(),
            },
        };
        launch_mmid(down, &q8act, dims.hidden, d.get(ChunkSlot::Down)?)?;
        marks.mark(stream, "moe_down")
    }

    /// [`run_chunk_body`] with marks: `start`, `embed`, then every stage of every layer.
    pub(crate) fn run_chunk_body_timed(
        launch: &Launch<'_>,
        run: &ChunkRun<'_, '_>,
        marks: &mut PhaseMarks,
    ) -> Result<(), EngError> {
        run.state.check_chunk(launch.stream)?;
        if run.rows.end() > run.state.layout().kv.capacity {
            return Err(EngError::ContextLimit(format!(
                "phase_timing chunk: rows: p0 {} + m {} passes the context cap {}",
                run.rows.p0(),
                run.rows.m(),
                run.state.layout().kv.capacity
            )));
        }
        if run.state.layout().kv.mode == KvMode::Int8G32 {
            kv8_parts(run)?;
        }
        let status = run.state.word(Word::PrefillStatus)?;
        marks.mark(launch.stream, "start")?;
        chunk_embed(launch, run, status)?;
        marks.mark(launch.stream, "embed")?;
        for layer in 0..run.model.layers {
            run_chunk_layer_timed(launch, run, status, layer, marks)?;
        }
        marks.mark(launch.stream, "end")?;
        Ok(())
    }

    /// The serve-side attribution hook: `FIFI_Q36_SERVE_PHASE`, read once per process. Armed, the
    /// production chunk loop records one event per stage (single-threaded per engine, so a
    /// thread-local cell owns the marks). Every chunk prints its share line after the status read
    /// that completes the stream. The switch follows the strict rule of the engine switches: unset
    /// and `0` stay off, and `1` arms. Any other value (empty and non-UTF-8 included) fails the
    /// first chunk that would carry marks with `BadRequest`. The memoised refusal then fails every
    /// later chunked request until restart. Instrumentation failures of the armed path (event pool,
    /// record, readback) close the backend's process-wide terminal latch. The chunk's next device
    /// operation fails, and the engine refuses all work until restart. The marks are dropped
    /// and the failure noted on stderr, but the process does not recover.
    pub(in crate::family::qwen::qwen36::cuda) mod serve {
        use super::*;
        use std::cell::RefCell;
        use std::ffi::OsStr;
        use std::sync::OnceLock;

        /// The switch rule of `doc/reference/environment.md`: unset and `0` stay off,
        /// `1` arms, any other value is refused.
        pub(crate) fn armed_from(raw: Option<&OsStr>) -> Option<bool> {
            match raw {
                None => Some(false),
                Some(text) if text == OsStr::new("0") => Some(false),
                Some(text) if text == OsStr::new("1") => Some(true),
                Some(_) => None,
            }
        }

        fn armed() -> Result<bool, EngError> {
            static ARM: OnceLock<Option<bool>> = OnceLock::new();
            let memoized = ARM.get_or_init(|| {
                let raw = std::env::var_os("FIFI_Q36_SERVE_PHASE");
                match armed_from(raw.as_deref()) {
                    Some(on) => Some(on),
                    None => {
                        eprintln!("FIFI_Q36_SERVE_PHASE must be unset, \"0\" or \"1\"");
                        None
                    }
                }
            });
            (*memoized).ok_or_else(|| {
                EngError::BadRequest(
                    "FIFI_Q36_SERVE_PHASE must be unset, \"0\" or \"1\"; unset it and restart"
                        .into(),
                )
            })
        }

        thread_local! {
            /// The marks of the chunk in flight: `None` between chunks.
            static MARKS: RefCell<Option<(String, PhaseMarks)>> = const { RefCell::new(None) };
        }

        /// The ring capacity of one chunk: the production `layer_stages` tops at 10 stages per
        /// layer. 20 per layer leaves slack for a split stage without a panic-prone exact count.
        /// The rig's sub-marked MoE layer tops at 16.
        fn capacity(layers: usize) -> usize {
            2 + layers.saturating_mul(20)
        }

        /// The share-line class of a stage recorded on a layer of `kind`. Attention-layer stages
        /// count as attention, delta-net stages as gdn, and trailing MoE stages (normf, route, moe)
        /// as moe on both kinds. It is derived from the recorded tag so there is one mapping.
        /// every_recorded_tag_is_pinned_by_table pins each literal tag and its class for every
        /// stage of both kinds.
        pub(crate) fn stage_class(stage: Stage, kind: AttentionKind) -> &'static str {
            tag_class(stage_tag(stage, kind))
        }

        /// The recorded tag of one (stage, kind): `class:stage`, so the tag alone
        /// carries the class the share line splits on. Literals, because the marks
        /// store `&'static str` tags.
        pub(crate) fn stage_tag(stage: Stage, kind: AttentionKind) -> &'static str {
            match (stage, kind) {
                (Stage::NormA, AttentionKind::Full) => "attn:norma",
                (Stage::QuantA, AttentionKind::Full) => "attn:quanta",
                _ => super::super::stage_meta(stage).3,
            }
        }

        /// Records one stage boundary of the chunk in flight, class-prefixed by the layer kind.
        /// No-op while disarmed.
        pub(crate) fn note_stage(
            stream: &DeviceStream,
            stage: Stage,
            kind: AttentionKind,
        ) -> Result<(), EngError> {
            note(stream, stage_tag(stage, kind))
        }

        /// Sums one span list per stage tag, largest first. Pure, so the share line's
        /// aggregation is testable on any host.
        pub(crate) fn aggregate(spans: &[(&'static str, f32)]) -> Vec<(&'static str, f32)> {
            let mut stages: Vec<(&'static str, f32)> = Vec::new();
            for &(tag, ms) in spans {
                match stages.iter_mut().find(|(known, _)| *known == tag) {
                    Some(slot) => slot.1 += ms,
                    None => stages.push((tag, ms)),
                }
            }
            stages.sort_by(|a, b| b.1.total_cmp(&a.1));
            stages
        }

        /// The class a recorded tag splits on: the `class:` prefix of a layer-stage tag, or the
        /// fixed class of a bare chunk-boundary tag. Bare tags use `embed` for the embedding span
        /// and `moe` for the zero-length open/end marks.
        pub(crate) fn tag_class(tag: &str) -> &'static str {
            match tag.split_once(':') {
                Some((class, _)) => match class {
                    "attn" => "attn",
                    "gdn" => "gdn",
                    "moe" => "moe",
                    _ => "embed",
                },
                None => match tag {
                    "embed" => "embed",
                    _ => "moe",
                },
            }
        }

        /// The share line of one chunk's spans: per-class and top-stage sums, each as a percentage
        /// of the whole span time. Pure: a zero whole prints 0%, never NaN.
        pub(crate) fn share_line(spans: &[(&'static str, f32)]) -> String {
            let whole: f32 = spans.iter().map(|(_, ms)| ms).sum();
            let pct = |ms: f32| if whole > 0.0 { 100.0 * ms / whole } else { 0.0 };
            let stages = aggregate(spans);
            let mut line = format!(" whole={whole:.2}ms |");
            for class in ["gdn", "attn", "moe", "embed"] {
                let ms: f32 = stages
                    .iter()
                    .filter(|(tag, _)| tag_class(tag) == class)
                    .map(|(_, v)| v)
                    .sum();
                line.push_str(&format!(" {class}={ms:.2}ms({:.0}%)", pct(ms)));
            }
            for (tag, ms) in stages.iter().take(6) {
                line.push_str(&format!(" {tag}={ms:.2}ms({:.0}%)", pct(*ms)));
            }
            line
        }

        /// Initializes the marks of one chunk. No-op while disarmed.
        pub(crate) fn begin(
            ctx: &CudaContext,
            p0: usize,
            m: usize,
            layers: usize,
        ) -> Result<(), EngError> {
            if !armed()? {
                return Ok(());
            }
            let marks = PhaseMarks::new(ctx, capacity(layers));
            MARKS.with_borrow_mut(|cell| match (marks, cell.take()) {
                (Ok(marks), _) => *cell = Some((format!("p0 {p0} m {m}"), marks)),
                // An event-pool failure disarms this chunk (any earlier marks are
                // dropped) — but the failed create has already closed the backend's
                // terminal latch, so the chunk's next device operation fails and the
                // engine refuses work until restart.
                (Err(err), _) => eprintln!("phase-serve marks not started: {err:?}"),
            });
            Ok(())
        }

        /// Records one stage boundary of the chunk in flight. No-op while disarmed.
        pub(crate) fn note(stream: &DeviceStream, tag: &'static str) -> Result<(), EngError> {
            if !armed()? {
                return Ok(());
            }
            let recorded = MARKS.with_borrow_mut(|cell| match cell {
                Some((_, marks)) => marks.mark(stream, tag),
                None => Ok(()),
            });
            match recorded {
                Ok(()) => Ok(()),
                // A failed record poisons this chunk's marks: drop them and stay
                // quiet rather than fail the request over a diagnostic.
                Err(err) => {
                    MARKS.with_borrow_mut(Option::take);
                    eprintln!("phase-serve mark lost, chunk unattributed: {err:?}");
                    Ok(())
                }
            }
        }

        /// Drops the marks of the chunk in flight without printing: the chunk failed.
        pub(crate) fn discard() {
            MARKS.with_borrow_mut(Option::take);
        }

        /// Ends the chunk: prints the share line, legal only after the caller's status read
        /// completed the stream. Per-class and per-stage sums cover every span of the chunk, each
        /// as a share of the whole. No-op while disarmed.
        pub(crate) fn end() -> Result<(), EngError> {
            if !armed()? {
                return Ok(());
            }
            if let Some((what, marks)) = MARKS.with_borrow_mut(Option::take) {
                match marks.shares() {
                    Ok(spans) => {
                        eprintln!("phase-serve {what}{}", share_line(&spans));
                    }
                    Err(err) => {
                        eprintln!("phase-serve shares unreadable: {err:?}");
                    }
                }
            }
            Ok(())
        }
    }

    /// Host tests of the serve-phase hook's pure parts: the strict switch rule and the
    /// share-line aggregation.
    #[cfg(test)]
    mod serve_tests {
        use super::super::{AttentionKind, Stage};
        use super::serve::{aggregate, armed_from, share_line, stage_class, stage_tag, tag_class};
        use super::stage_name;
        use std::ffi::OsStr;

        #[test]
        fn switch_rule_is_unset_zero_one_nothing_else() {
            assert_eq!(armed_from(None), Some(false));
            assert_eq!(armed_from(Some(OsStr::new("0"))), Some(false));
            assert_eq!(armed_from(Some(OsStr::new("1"))), Some(true));
            for refused in ["", "on", "true", "2", " "] {
                assert_eq!(armed_from(Some(OsStr::new(refused))), None, "{refused:?}");
            }
        }

        #[cfg(unix)]
        #[test]
        fn non_utf8_value_is_refused() {
            use std::os::unix::ffi::OsStrExt;
            assert_eq!(armed_from(Some(OsStr::from_bytes(&[0xFF]))), None);
        }

        #[test]
        fn aggregate_sums_by_tag_largest_first() {
            let spans = [
                ("flash", 10.0),
                ("moe", 2.0),
                ("flash", 30.0),
                ("embed", 1.0),
            ];
            assert_eq!(
                aggregate(&spans),
                vec![("flash", 40.0), ("moe", 2.0), ("embed", 1.0)]
            );
        }

        #[test]
        fn every_stage_of_every_layer_kind_carries_its_class() {
            let stages = [
                Stage::NormA,
                Stage::QuantA,
                Stage::DeltaProj,
                Stage::Conv,
                Stage::Scan,
                Stage::QuantDOut,
                Stage::SsmOut,
                Stage::AttnProj,
                Stage::Prep,
                Stage::Flash,
                Stage::QuantAOut,
                Stage::AttnOut,
                Stage::NormF,
                Stage::Route,
                Stage::Moe,
                Stage::MoeStart,
                Stage::MoeShared,
                Stage::MoeStage,
                Stage::MoeScatter,
                Stage::MoeBankUp,
                Stage::MoeColdUp,
                Stage::MoeSwiglu,
                Stage::MoeGather,
                Stage::MoeBankDown,
                Stage::MoeColdDown,
                Stage::MoeCombine,
            ];
            for kind in [AttentionKind::Full, AttentionKind::DeltaNet] {
                for &stage in &stages {
                    let class = stage_class(stage, kind);
                    let tag = format!("{class}:{}", stage_name(stage));
                    assert_eq!(tag_class(&tag), class, "{tag}");
                }
            }
        }

        #[test]
        fn every_recorded_tag_is_pinned_by_table() {
            // The expected literals for every stage of both layer kinds: a wrong
            // name, class prefix, or stage spelling in STAGE_META or stage_tag
            // fails here. (NormA and QuantA are the only kind-dependent arms;
            // the trailing norm/route/moe stages are moe on both kinds.)
            let expected = [
                (Stage::NormA, "NormA", "norma", "gdn:norma"),
                (Stage::QuantA, "QuantA", "quanta", "gdn:quanta"),
                (Stage::DeltaProj, "DeltaProj", "deltaproj", "gdn:deltaproj"),
                (Stage::Conv, "Conv", "conv", "gdn:conv"),
                (Stage::Scan, "Scan", "scan", "gdn:scan"),
                (Stage::QuantDOut, "QuantDOut", "quantdout", "gdn:quantdout"),
                (Stage::SsmOut, "SsmOut", "ssmout", "gdn:ssmout"),
                (Stage::AttnProj, "AttnProj", "attnproj", "attn:attnproj"),
                (Stage::Prep, "Prep", "prep", "attn:prep"),
                (Stage::Flash, "Flash", "flash", "attn:flash"),
                (Stage::QuantAOut, "QuantAOut", "quantaout", "attn:quantaout"),
                (Stage::AttnOut, "AttnOut", "attnout", "attn:attnout"),
                (Stage::NormF, "NormF", "normf", "moe:normf"),
                (Stage::Route, "Route", "route", "moe:route"),
                (Stage::Moe, "Moe", "moe", "moe:moe"),
                (Stage::MoeStart, "MoeStart", "moestart", "moe:moestart"),
                (Stage::MoeShared, "MoeShared", "moeshared", "moe:moeshared"),
                (Stage::MoeStage, "MoeStage", "moestage", "moe:moestage"),
                (
                    Stage::MoeScatter,
                    "MoeScatter",
                    "moescatter",
                    "moe:moescatter",
                ),
                (Stage::MoeBankUp, "MoeBankUp", "moebankup", "moe:moebankup"),
                (Stage::MoeColdUp, "MoeColdUp", "moecoldup", "moe:moecoldup"),
                (Stage::MoeSwiglu, "MoeSwiglu", "moeswiglu", "moe:moeswiglu"),
                (Stage::MoeGather, "MoeGather", "moegather", "moe:moegather"),
                (
                    Stage::MoeBankDown,
                    "MoeBankDown",
                    "moebankdown",
                    "moe:moebankdown",
                ),
                (
                    Stage::MoeColdDown,
                    "MoeColdDown",
                    "moecolddown",
                    "moe:moecolddown",
                ),
                (
                    Stage::MoeCombine,
                    "MoeCombine",
                    "moecombine",
                    "moe:moecombine",
                ),
            ];
            let meta = super::super::STAGE_META;
            assert_eq!(meta, expected);
            for (idx, &(stage, ..)) in meta.iter().enumerate() {
                for &(other, ..) in &meta[idx + 1..] {
                    assert_ne!(stage, other, "duplicate Stage in STAGE_META: {stage:?}");
                }
            }
            for &(stage, camel, lower, default_tag) in &expected {
                assert_eq!(super::super::stage_name(stage), camel, "{stage:?}");
                assert_eq!(stage_name(stage), lower, "{stage:?}");
                let delta_tag = stage_tag(stage, AttentionKind::DeltaNet);
                assert_eq!(delta_tag, default_tag, "DeltaNet {stage:?}");
                assert_eq!(
                    tag_class(delta_tag),
                    stage_class(stage, AttentionKind::DeltaNet),
                    "{delta_tag}"
                );
                let full_want = match stage {
                    Stage::NormA => "attn:norma",
                    Stage::QuantA => "attn:quanta",
                    _ => default_tag,
                };
                let full_tag = stage_tag(stage, AttentionKind::Full);
                assert_eq!(full_tag, full_want, "Full {stage:?}");
                assert_eq!(
                    tag_class(full_tag),
                    stage_class(stage, AttentionKind::Full),
                    "{full_tag}"
                );
            }
        }

        #[test]
        fn every_stage_variant_has_its_meta_entry_in_enum_order() {
            // The match is exhaustive. A variant appended to `Stage` fails to compile
            // until it has an arm here, and the loop ties every row of STAGE_META to the
            // arm of its variant.
            // TODO(#578): an arm that names no row compiles. One list that generates the
            // enum and the table closes that.
            let index = |stage: Stage| match stage {
                Stage::NormA => 0,
                Stage::QuantA => 1,
                Stage::DeltaProj => 2,
                Stage::Conv => 3,
                Stage::Scan => 4,
                Stage::QuantDOut => 5,
                Stage::SsmOut => 6,
                Stage::AttnProj => 7,
                Stage::Prep => 8,
                Stage::Flash => 9,
                Stage::QuantAOut => 10,
                Stage::AttnOut => 11,
                Stage::NormF => 12,
                Stage::Route => 13,
                Stage::Moe => 14,
                Stage::MoeStart => 15,
                Stage::MoeShared => 16,
                Stage::MoeStage => 17,
                Stage::MoeScatter => 18,
                Stage::MoeBankUp => 19,
                Stage::MoeColdUp => 20,
                Stage::MoeSwiglu => 21,
                Stage::MoeGather => 22,
                Stage::MoeBankDown => 23,
                Stage::MoeColdDown => 24,
                Stage::MoeCombine => 25,
            };
            let meta = super::super::STAGE_META;
            assert_eq!(meta.len(), 26);
            for (i, &(stage, ..)) in meta.iter().enumerate() {
                assert_eq!(index(stage), i, "{stage:?} sits at {i} in STAGE_META");
            }
        }

        #[test]
        fn share_line_splits_classes_and_survives_zero_whole() {
            let spans = [
                ("attn:flash", 30.0),
                ("gdn:norma", 10.0),
                ("moe:moe", 10.0),
                ("embed", 0.0),
            ];
            let line = share_line(&spans);
            assert!(line.contains("whole=50.00ms"), "{line}");
            assert!(line.contains("attn=30.00ms(60%)"), "{line}");
            assert!(line.contains("gdn=10.00ms(20%)"), "{line}");
            assert!(line.contains("moe=10.00ms(20%)"), "{line}");
            let zero = share_line(&[("attn:flash", 0.0)]);
            assert!(zero.contains("(0%)"), "{zero}");
            assert!(!zero.contains("NaN"), "{zero}");
        }
    }
}
/// Test-only native MMVQ projections over the existing chunk slots. These functions never
/// interpret MMQ-packed bytes as native q8_1. They preserve chunk norms, SwiGLU and routing.
#[cfg(test)]
mod kernel_diagnostics {
    use super::*;
    use crate::kernels::cuda::resident::{
        matvec_expert::ExpertMatvecCall,
        matvec_q::MatvecCall,
        quantize_q8_1::{QuantizeCall, q8_1_bytes},
    };

    fn refusal() -> EngError {
        EngError::BadRequest("prefill chunk: MMVQ diagnostic shape or slot extent".to_owned())
    }

    fn product(a: usize, b: usize) -> Result<usize, EngError> {
        a.checked_mul(b).ok_or_else(refusal)
    }

    /// Byte offsets relative to one slot, not its allocation. The last live row must fit
    /// both its row stride and the actual planned view, even when the arena aliases slots.
    fn row_extent(
        capacity: usize,
        row: usize,
        stride: usize,
        column: usize,
        bytes: usize,
    ) -> Result<(usize, usize), EngError> {
        let reach = column.checked_add(bytes).ok_or_else(refusal)?;
        let offset = row
            .checked_mul(stride)
            .and_then(|base| base.checked_add(column))
            .ok_or_else(refusal)?;
        if reach > stride || offset.checked_add(bytes).is_none_or(|end| end > capacity) {
            return Err(refusal());
        }
        Ok((offset, bytes))
    }

    fn view<'a>(
        range: DeviceRange<'a>,
        extent: (usize, usize),
    ) -> Result<DeviceRange<'a>, EngError> {
        let (offset, bytes) = extent;
        if offset
            .checked_add(bytes)
            .is_none_or(|end| end > range.bytes())
        {
            return Err(refusal());
        }
        let start = range.offset().checked_add(offset).ok_or_else(refusal)?;
        range.buffer().range(start, bytes)
    }

    fn row<'a>(
        range: DeviceRange<'a>,
        index: usize,
        stride: usize,
        column: usize,
        bytes: usize,
    ) -> Result<DeviceRange<'a>, EngError> {
        view(
            range,
            row_extent(range.bytes(), index, stride, column, bytes)?,
        )
    }

    fn last(m: usize) -> Result<usize, EngError> {
        m.checked_sub(1).ok_or_else(refusal)
    }

    pub(super) fn diagnostic_dense_input(
        launch: &Launch<'_>,
        call: GemmQQuantizeCall<'_>,
    ) -> Result<(), EngError> {
        let k = call.k;
        let x_stride = product(call.row_stride, 4)?;
        let x_bytes = product(k, 4)?;
        let q_stride = q8_1_bytes(k, 1).ok_or_else(refusal)?;
        // Check the complete active extent before queuing any row.
        row_extent(call.x.bytes(), last(call.m)?, x_stride, 0, x_bytes)?;
        row_extent(call.y.bytes(), last(call.m)?, q_stride, 0, q_stride)?;
        for index in 0..call.m {
            launch.ctx.quantize_q8_1(
                launch.stream,
                QuantizeCall {
                    x: row(call.x, index, x_stride, 0, x_bytes)?,
                    y: row(call.y, index, q_stride, 0, q_stride)?,
                    k,
                    ncols: 1,
                },
            )?;
        }
        Ok(())
    }

    pub(super) fn diagnostic_dense(
        launch: &Launch<'_>,
        call: GemmQDenseNativeCall<'_>,
    ) -> Result<(), EngError> {
        if call.weight.experts().is_some() {
            return Err(refusal());
        }
        // A segmented call reads only its rows of the weight, mirroring the production
        // w_seg slice of gemm_q_dense_native (the GDN fusion).
        let (w_off, n) = call.w_seg.unwrap_or((0, call.weight.n_rows()));
        let k = call.weight.k();
        let q_stride = q8_1_bytes(k, 1).ok_or_else(refusal)?;
        let dst_stride = product(call.ld, 4)?;
        let column = product(call.col_off, 4)?;
        let dst_bytes = product(n, 4)?;
        let row_bytes = call.weight.quant().weight_bytes(1, k).ok_or_else(refusal)?;
        let w_start = w_off.checked_mul(row_bytes).ok_or_else(refusal)?;
        let w_bytes = n.checked_mul(row_bytes).ok_or_else(refusal)?;
        row_extent(call.q8_1.bytes(), last(call.m)?, q_stride, 0, q_stride)?;
        row_extent(
            call.dst.bytes(),
            last(call.m)?,
            dst_stride,
            column,
            dst_bytes,
        )?;
        for index in 0..call.m {
            launch.ctx.matvec_q(
                launch.stream,
                MatvecCall {
                    ty: call.weight.quant(),
                    w: call.weight.buffer().range(w_start, w_bytes)?,
                    x_q8: row(call.q8_1, index, q_stride, 0, q_stride)?,
                    y: row(call.dst, index, dst_stride, column, dst_bytes)?,
                    k,
                    rows: n,
                    ncols: 1,
                },
            )?;
        }
        Ok(())
    }

    pub(super) fn diagnostic_shared(
        launch: &Launch<'_>,
        mw: &MoeLayerWeights<'_>,
        io: &MoeChunkIo<'_>,
    ) -> Result<(), EngError> {
        let (m, dims, d) = (io.m, &io.dims, io.scratch);
        let gate = native_dense(&mw.shared_gate)?;
        let up = native_dense(&mw.shared_up)?;
        let down = native_dense(&mw.shared_down)?;
        diagnostic_dense_input(
            launch,
            GemmQQuantizeCall {
                k: gate.k(),
                row_stride: dims.hidden,
                m,
                x: io.x2,
                y: d.get(ChunkSlot::Q8X2)?,
            },
        )?;
        for (weight, (ld, col_off)) in [(gate, shared_cols(dims)[0]), (up, shared_cols(dims)[1])] {
            diagnostic_dense(
                launch,
                GemmQDenseNativeCall {
                    weight,
                    w_seg: None,
                    m,
                    q8_1: d.get(ChunkSlot::Q8X2)?,
                    dst: d.get(ChunkSlot::GuSh)?,
                    ld,
                    col_off,
                    fixup: d.get(ChunkSlot::Fixup)?,
                },
            )?;
        }
        launch.ctx.swiglu_rows(
            launch.stream,
            SwigluRowsCall {
                shape: shared_swiglu(m, dims),
                gu: d.get(ChunkSlot::GuSh)?,
                act: d.get(ChunkSlot::ActSh)?,
            },
        )?;
        diagnostic_dense_input(
            launch,
            GemmQQuantizeCall {
                k: down.k(),
                row_stride: dims.shared_inter,
                m,
                x: d.get(ChunkSlot::ActSh)?,
                y: d.get(ChunkSlot::Q8Ash)?,
            },
        )?;
        diagnostic_dense(
            launch,
            GemmQDenseNativeCall {
                weight: down,
                w_seg: None,
                m,
                q8_1: d.get(ChunkSlot::Q8Ash)?,
                dst: d.get(ChunkSlot::ShOut)?,
                ld: dims.hidden,
                col_off: 0,
                fixup: d.get(ChunkSlot::Fixup)?,
            },
        )
    }

    /// One production native MMVQ-id launch per token. Device ids remain in pick order;
    /// only the token base changes. The down launch reads one native q8_1 row per pick.
    fn expert_rows(
        launch: &Launch<'_>,
        call: ExpertMatvecCall<'_>,
        m: usize,
    ) -> Result<(), EngError> {
        let picks = call.n_used;
        let ids_stride = product(picks, 4)?;
        let q_rows = if call.x_per_slot { picks } else { 1 };
        let q_stride = q8_1_bytes(call.k, q_rows).ok_or_else(refusal)?;
        let dst_stride = product(product(picks, call.y_slot_stride)?, 4)?;
        let dst_bytes = picks
            .checked_sub(1)
            .and_then(|slots| slots.checked_mul(call.y_slot_stride))
            .and_then(|lead| lead.checked_add(call.rows))
            .and_then(|floats| floats.checked_mul(4))
            .ok_or_else(refusal)?;
        row_extent(call.ids.bytes(), last(m)?, ids_stride, 0, ids_stride)?;
        row_extent(call.x_q8.bytes(), last(m)?, q_stride, 0, q_stride)?;
        row_extent(call.y.bytes(), last(m)?, dst_stride, 0, dst_bytes)?;
        for index in 0..m {
            launch.ctx.matvec_expert(
                launch.stream,
                ExpertMatvecCall {
                    ids: row(call.ids, index, ids_stride, 0, ids_stride)?,
                    x_q8: row(call.x_q8, index, q_stride, 0, q_stride)?,
                    y: row(call.y, index, dst_stride, 0, dst_bytes)?,
                    ..call
                },
            )?;
        }
        Ok(())
    }

    pub(super) fn diagnostic_routed(
        launch: &Launch<'_>,
        mw: &MoeLayerWeights<'_>,
        io: &MoeChunkIo<'_>,
    ) -> Result<(), EngError> {
        let (m, dims, d) = (io.m, &io.dims, io.scratch);
        let gate = native_stack(&mw.gate)?;
        let up = native_stack(&mw.up)?;
        let down = native_stack(&mw.down)?;
        if !(1..=8).contains(&dims.top_k) || dims.top_k > dims.n_expert {
            return Err(refusal());
        }
        for (weight, k, n) in [
            (gate, dims.hidden, dims.inter),
            (up, dims.hidden, dims.inter),
            (down, dims.inter, dims.hidden),
        ] {
            if weight.experts() != Some(dims.n_expert)
                || weight.k() != k
                || weight.n_rows() != product(dims.n_expert, n)?
            {
                return Err(refusal());
            }
        }
        // Keep chunk status validation. The native expert kernel reads the original ids,
        // like production decode; valid router output has exactly the same pick order.
        // The guarded copy is not read beyond its arena lifetime (the Ids phase).
        launch.ctx.gemm_q_build_ids(
            launch.stream,
            GemmQBuildIdsCall {
                shape: chunk_mmid_shape(dims, m),
                ids: io.ids,
                ids_g: d.get(ChunkSlot::IdsG)?,
                ids_src1: d.get(ChunkSlot::IdsSrc1)?,
                ids_dst: d.get(ChunkSlot::IdsDst)?,
                expert_bounds: d.get(ChunkSlot::ExpertBounds)?,
                status: Some(io.status),
            },
        )?;
        diagnostic_dense_input(
            launch,
            GemmQQuantizeCall {
                k: gate.k(),
                row_stride: dims.hidden,
                m,
                x: io.x2,
                y: d.get(ChunkSlot::Q8S)?,
            },
        )?;
        let gu = d.get(ChunkSlot::Gu)?;
        for (weight, column) in [(gate, 0), (up, dims.inter)] {
            let offset = product(column, 4)?;
            expert_rows(
                launch,
                ExpertMatvecCall {
                    ty: weight.quant(),
                    w_stack: whole(weight.buffer())?,
                    ids: io.ids,
                    x_q8: d.get(ChunkSlot::Q8S)?,
                    x_per_slot: false,
                    y: view(
                        gu,
                        (offset, gu.bytes().checked_sub(offset).ok_or_else(refusal)?),
                    )?,
                    y_slot_stride: product(2, dims.inter)?,
                    k: dims.hidden,
                    rows: dims.inter,
                    n_expert: dims.n_expert,
                    n_used: dims.top_k,
                    glu_gate: None,
                },
                m,
            )?;
        }
        launch.ctx.swiglu_rows(
            launch.stream,
            SwigluRowsCall {
                shape: routed_swiglu(m, dims),
                gu,
                act: d.get(ChunkSlot::Act)?,
            },
        )?;
        diagnostic_dense_input(
            launch,
            GemmQQuantizeCall {
                k: down.k(),
                row_stride: dims.inter,
                m: product(m, dims.top_k)?,
                x: d.get(ChunkSlot::Act)?,
                y: d.get(ChunkSlot::Q8Act)?,
            },
        )?;
        expert_rows(
            launch,
            ExpertMatvecCall {
                ty: down.quant(),
                w_stack: whole(down.buffer())?,
                ids: io.ids,
                x_q8: d.get(ChunkSlot::Q8Act)?,
                x_per_slot: true,
                y: d.get(ChunkSlot::Down)?,
                y_slot_stride: dims.hidden,
                k: dims.inter,
                rows: dims.hidden,
                n_expert: dims.n_expert,
                n_used: dims.top_k,
                glu_gate: None,
            },
            m,
        )
    }

    #[test]
    fn diagnostic_rows_keep_padding_columns_and_slot_bounds() {
        // Native q8_1 pads K=768 to 1024 values, independently for each token.
        let q_stride = q8_1_bytes(768, 1).unwrap();
        assert_eq!(q_stride, 1152);
        assert_eq!(
            row_extent(16 * q_stride, 15, q_stride, 0, q_stride).unwrap(),
            (17280, 1152)
        );
        assert!(row_extent(16 * q_stride - 1, 15, q_stride, 0, q_stride).is_err());
        // A projection writes only its columns, not the adjacent projections or next row.
        assert_eq!(
            row_extent(16 * 2048, 15, 2048, 512, 1024).unwrap(),
            (31232, 1024)
        );
        assert!(row_extent(16 * 2048, 0, 2048, 1025, 1024).is_err());
        assert!(row_extent(usize::MAX, usize::MAX, 2, 0, 1).is_err());
        assert!(row_extent(usize::MAX, 0, usize::MAX, usize::MAX, 1).is_err());
        // Eight pick rows per token retain [gate|up] and the router's pick order.
        let (picks, inter, m) = (8, 512, 16);
        let stride = picks * 2 * inter * 4;
        let span = ((picks - 1) * 2 * inter + inter) * 4;
        let up = inter * 4;
        let capacity = m * stride - up;
        let (offset, bytes) = row_extent(capacity, m - 1, stride, 0, span).unwrap();
        assert_eq!(up + offset + bytes, m * stride);
        assert!(row_extent(capacity - 1, m - 1, stride, 0, span).is_err());
    }

    #[test]
    fn diagnostic_native_packs_fit_real_chunk16_slots() {
        use super::super::{common_tests, prefill_plan::chunk_tensors};
        let dims = common_tests::dims();
        let g = MixerGeometry::new(&dims).unwrap();
        let moe = MoeDims::new(&dims, 16);
        // The target diagnostic uses 16 rows in a session planned for 128 rows.
        let list = chunk_tensors(&dims, 128, 82).unwrap();
        for (slot, k, rows) in [
            (ChunkSlot::Q8X, g.hidden, 16),
            (ChunkSlot::Q8OD, g.delta.value_width, 16),
            (ChunkSlot::Q8OA, g.attn.q_width, 16),
            (ChunkSlot::Q8X2, moe.hidden, 16),
            (ChunkSlot::Q8Ash, moe.shared_inter, 16),
            (ChunkSlot::Q8S, moe.hidden, 16),
            (ChunkSlot::Q8Act, moe.inter, 16 * moe.top_k),
        ] {
            let capacity = list
                .iter()
                .find(|(known, _)| *known == slot)
                .unwrap()
                .1
                .bytes;
            let stride = q8_1_bytes(k, 1).unwrap();
            assert!(
                row_extent(capacity, rows - 1, stride, 0, stride).is_ok(),
                "{slot:?}"
            );
        }
    }
}
