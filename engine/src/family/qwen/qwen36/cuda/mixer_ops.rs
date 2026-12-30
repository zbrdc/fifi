//! The launches of one mixer block as DATA: an ordered list of [`BlockOp`] that `Mixers::run_block`
//! executes one by one. Pure host code.
//!
//! The list is the single source of what a block does. It specifies launch order, every plan slot
//! each launch reads and writes, and the weight roles it names. It also names the `StepParams`
//! words it takes and the shared projection row column each projection writes. The executor takes
//! ALL of these from the op it runs. Its wrapper arguments that are not slots come from the pure
//! shape builders of `mixer_shapes.rs`. `reads()` and `writes()` are derived from the same fields
//! by a `match`, so there is no second copy. The CPU tests check this list against the step plan
//! (lifetimes, write-before-read, phase order, column tiling), so they check what runs.

use super::{
    dims::KvMode,
    state::StepField,
    step_plan::{Phase, Slot},
};
use crate::family::decode_step::mixer_geometry::MixerGeometry;
use crate::family::decode_step::state_layout::Plane;
use crate::{
    EngError,
    family::{AttentionKind, gguf_model::Role, project::cuda::WeightLayout},
    kernels::cuda::resident::attn_decode::AttnSplit,
    kernels::cuda::resident::attn_decode_q8,
};

/// Rows of every block: the shared projection row exists only at one row (see `mixer_geometry.rs`).
pub(super) const BLOCK_ROWS: usize = 1;

const F32: usize = size_of::<f32>();

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum BlockOp {
    /// `resid += delta` (for a given delta), then `xf = pack(RMSNorm(resid) * weight)` and, on
    /// request, the f32 normalized row.
    NormPack {
        phase: Phase,
        weight: Role,
        delta: Option<Slot>,
        xf: Slot,
        norm_out: Option<Slot>,
    },
    /// The NATIVE twin of [`BlockOp::NormPack`]: the same fused add and norm through
    /// `add_rmsnorm_q8`. It writes the padded q8_1 row `q8` (the matvec input) beside the f32
    /// normalized row `norm_out`. The producer always writes both, so every `NormQ8` names
    /// `NormRow`. `NormRow` is the router's input at the epilogue and dead scratch at the prologue
    /// and final norm. Thus the NATIVE plan holds the row live across the whole layer.
    NormQ8 {
        phase: Phase,
        weight: Role,
        delta: Option<Slot>,
        q8: Slot,
        norm_out: Slot,
    },
    /// One dense projection of the row packed in `xf` into columns `col..` of `y`'s row.
    Project {
        phase: Phase,
        role: Role,
        xf: Slot,
        y: Slot,
        col: usize,
    },
    /// The NATIVE twin of [`BlockOp::Project`]: one `matvec_q` launch against the native blocks of
    /// `role`. It reads the padded q8_1 row `x_q8` and writes `rows` f32 values at column `col` of
    /// `y`'s row. This targets one row only, the matvec's `y[j * rows + r]`.
    ProjectQ {
        phase: Phase,
        role: Role,
        x_q8: Slot,
        y: Slot,
        col: usize,
    },
    /// `pack` of the f32 row `x` (`k` values) into `xf`.
    Pack {
        phase: Phase,
        x: Slot,
        xf: Slot,
        k: usize,
    },
    /// The NATIVE twin of [`BlockOp::Pack`]: the q8_1 quantize of the f32 row `x` (`k` values) into
    /// the padded row `q8`.
    QuantizeQ8 {
        phase: Phase,
        x: Slot,
        q8: Slot,
        k: usize,
    },
    /// Causal conv: the qkv columns of `proj` -> `out`, with the conv weights `weights`.
    Conv {
        proj: Slot,
        out: Slot,
        weights: Role,
    },
    /// Gated delta rule: `conv` and the z, beta, alpha columns of `proj` -> `out`.
    Delta {
        conv: Slot,
        proj: Slot,
        out: Slot,
        a: Role,
        dt_bias: Role,
        norm: Role,
    },
    /// Attention prep: `proj` -> `q`, and the K and V rows into the cache at the `pos` word. A
    /// refused position ORs mask 4 into the `status` word.
    AttnPrep {
        proj: Slot,
        q: Slot,
        q_norm: Role,
        k_norm: Role,
        pos: StepField,
        status: StepField,
    },
    /// Decode attention: `q`, the gate columns of `proj` and the cache (up to the `kv_len` word) ->
    /// `part` partials -> `out`.
    AttnDecode {
        q: Slot,
        proj: Slot,
        part: Slot,
        out: Slot,
        kv_len: StepField,
    },
    /// The Int8G32 twin of [`BlockOp::AttnPrep`]: the same per-head RMSNorm and rope through the
    /// rows entry of `attn_prep`. The post-rope k and unchanged v go to the f32 rows slots
    /// `k_rows`/`v_rows` (indexed by the token). No fp16 cache byte is written. A refused position
    /// ORs mask 4 into the `status` word.
    AttnPrepRows {
        proj: Slot,
        q: Slot,
        q_norm: Role,
        k_norm: Role,
        k_rows: Slot,
        v_rows: Slot,
        pos: StepField,
        status: StepField,
    },
    /// The KV8 append of the Int8G32 step: the f32 `k`/`v` rows of the prep op. They are quantized
    /// into the four code and scale `planes` of this layer's KV pool at cells `*pos ..`. A refused
    /// position ORs mask 4 into the `status` word. `k_at`/`v_at` is the f32-value offset of the
    /// card's K/V head slice inside the gathered full-width row (0 for a whole-row state).
    Kv8Append {
        k: Slot,
        v: Slot,
        k_at: usize,
        v_at: usize,
        k_codes: Plane,
        k_scales: Plane,
        v_codes: Plane,
        v_scales: Plane,
        pos: StepField,
        status: StepField,
    },
    /// The KV8 split-KV decode attention: `q`, the gate columns of `proj`, and the code and scale
    /// `planes` (up to the `kv_len` word). They feed `part` partials -> `out`, at the `split` the
    /// plan sized the partials with (Q8).
    AttnDecodeQ8 {
        q: Slot,
        proj: Slot,
        k_codes: Plane,
        k_scales: Plane,
        v_codes: Plane,
        v_scales: Plane,
        kv_len: StepField,
        part: Slot,
        out: Slot,
        split: AttnSplit,
    },
    /// The multi-device twin of [`BlockOp::AttnDecodeQ8`]. It runs the same q8 decode over THIS
    /// card's query heads against the card's own `kv_heads` of the replicated planes. The kernel
    /// serves exactly `GROUP` query heads per kv head. Thus a card's head run (a whole number of
    /// groups) decodes over exactly its kv-head range. The head-major kv8 planes make that range
    /// contiguous. The fp16 twin waits on the fp16 kernel's cell-major planes.
    AttnDecodeQ8Card {
        q: Slot,
        proj: Slot,
        k_codes: Plane,
        k_scales: Plane,
        v_codes: Plane,
        v_scales: Plane,
        kv_len: StepField,
        part: Slot,
        out: Slot,
        split: AttnSplit,
        /// The card's ABSOLUTE kv-head range in the full replicated plane.
        kv_heads: (usize, usize),
    },
    /// The multi-device twin of [`BlockOp::AttnPrepRows`]: the same per-head RMSNorm and rope
    /// for THIS card's query-head run and `k_range` rows of the new K row. The range is absolute
    /// in the full row. The reason is that a card's run may have its first row inside a head. A K
    /// row's RoPE phase comes from the range, never from the slice. The K row and the unchanged V
    /// slice go into the card's extents of the full replicated `k_rows` and `v_rows` slots. No
    /// cache byte is written: the append waits for the gathers.
    AttnPrepCard {
        proj: Slot,
        q: Slot,
        q_norm: Role,
        k_norm: Role,
        k_rows: Slot,
        v_rows: Slot,
        k_range: (usize, usize),
        pos: StepField,
        status: StepField,
    },
    /// The multi-device twin of the fused fp16 append inside [`BlockOp::AttnPrep`]. It writes the
    /// gathered FULL f32 `k` and `v` rows into this layer's fp16 cache `planes` at the `pos` word.
    /// A refused position ORs mask 4 into the `status` word.
    KvAppendF16 {
        k: Slot,
        v: Slot,
        k_at: usize,
        v_at: usize,
        k_plane: Plane,
        v_plane: Plane,
        pos: StepField,
        status: StepField,
    },
}

impl BlockOp {
    pub(super) fn phase(&self) -> Phase {
        match *self {
            Self::NormPack { phase, .. }
            | Self::NormQ8 { phase, .. }
            | Self::Project { phase, .. }
            | Self::ProjectQ { phase, .. }
            | Self::Pack { phase, .. }
            | Self::QuantizeQ8 { phase, .. } => phase,
            Self::Conv { .. } => Phase::DeltaConv,
            Self::Delta { .. } => Phase::DeltaRule,
            Self::AttnPrep { .. } | Self::AttnPrepRows { .. } | Self::AttnPrepCard { .. } => {
                Phase::AttnPrep
            }
            Self::Kv8Append { .. } | Self::KvAppendF16 { .. } => Phase::Kv8Append,
            Self::AttnDecode { .. } | Self::AttnDecodeQ8 { .. } | Self::AttnDecodeQ8Card { .. } => {
                Phase::AttnCore
            }
        }
    }

    /// The plan slots the launch reads (the residual stream is not a slot).
    pub(super) fn reads(&self) -> Vec<Slot> {
        match *self {
            Self::NormPack { delta, .. } | Self::NormQ8 { delta, .. } => {
                delta.into_iter().collect()
            }
            Self::Project { xf, .. } => vec![xf],
            Self::ProjectQ { x_q8, .. } => vec![x_q8],
            Self::Pack { x, .. } | Self::QuantizeQ8 { x, .. } => vec![x],
            Self::Conv { proj, .. } => vec![proj],
            Self::Delta { conv, proj, .. } => vec![conv, proj],
            Self::AttnPrep { proj, .. }
            | Self::AttnPrepRows { proj, .. }
            | Self::AttnPrepCard { proj, .. } => {
                vec![proj]
            }
            Self::Kv8Append { k, v, .. } | Self::KvAppendF16 { k, v, .. } => vec![k, v],
            Self::AttnDecode { q, proj, .. }
            | Self::AttnDecodeQ8 { q, proj, .. }
            | Self::AttnDecodeQ8Card { q, proj, .. } => {
                vec![q, proj]
            }
        }
    }

    pub(super) fn writes(&self) -> Vec<Slot> {
        match *self {
            Self::NormPack { xf, norm_out, .. } => {
                [Some(xf), norm_out].into_iter().flatten().collect()
            }
            Self::NormQ8 { q8, norm_out, .. } => vec![q8, norm_out],
            Self::Project { y, .. } | Self::ProjectQ { y, .. } => vec![y],
            Self::Pack { xf, .. } => vec![xf],
            Self::QuantizeQ8 { q8, .. } => vec![q8],
            Self::Conv { out, .. } | Self::Delta { out, .. } => vec![out],
            Self::AttnPrep { q, .. } => vec![q],
            Self::AttnPrepRows {
                q, k_rows, v_rows, ..
            } => vec![q, k_rows, v_rows],
            Self::AttnPrepCard {
                q, k_rows, v_rows, ..
            } => vec![q, k_rows, v_rows],
            // The quantized cells go to the state's KV planes, which are not plan slots.
            Self::Kv8Append { .. } | Self::KvAppendF16 { .. } => Vec::new(),
            Self::AttnDecode { part, out, .. }
            | Self::AttnDecodeQ8 { part, out, .. }
            | Self::AttnDecodeQ8Card { part, out, .. } => {
                vec![part, out]
            }
        }
    }
}

/// The byte offset of column `col` inside a fused f32 row. Block construction checks it for every
/// `ProjectQ` pair of the geometry. An invalid offset causes a typed refusal here, never a
/// launch-time wrapper error inside a token. `col * 4` must not overflow and `rows` must fit the
/// fused row's rest. There is no 4-byte alignment arm. `col * 4` is a multiple of 4 for every
/// integer `col`, so such an arm could never fire. The wrapper's own alignment check on the slot
/// remains (always 4-aligned, because 256-byte arena offsets).
pub(super) fn check_native_column(
    role: Role,
    col: usize,
    rows: usize,
    ld: usize,
) -> Result<(), EngError> {
    col.checked_mul(F32).ok_or_else(|| {
        EngError::Checkpoint(format!(
            "mixer ops: the column offset of {role:?} overflows a byte count"
        ))
    })?;
    if col.checked_add(rows).is_none_or(|end| end > ld) {
        return Err(EngError::Checkpoint(format!(
            "mixer ops: {role:?} writes {rows} columns at {col}, past the fused row of {ld}"
        )));
    }
    Ok(())
}

/// The projection twin of one fused-row launch (one role, one column): `Project` against the
/// fp16 pack `xf` or `ProjectQ` against the padded q8_1 row `x_q8`.
/// The input tuple holds the FP16, Q8 and original F32 views of the same activation.
fn project_op(
    phase: Phase,
    role: Role,
    (xf, x_q8, _): (Slot, Slot, Slot),
    y: Slot,
    col: usize,
    layout: WeightLayout,
) -> BlockOp {
    match layout {
        WeightLayout::Tiled => BlockOp::Project {
            phase,
            role,
            xf,
            y,
            col,
        },
        WeightLayout::Native => BlockOp::ProjectQ {
            phase,
            role,
            x_q8,
            y,
            col,
        },
    }
}

/// The pack twin of one core-output launch: `Pack` into the fp16 `xf` or `QuantizeQ8` into the
/// padded q8_1 row `q8`.
fn pack_op(
    phase: Phase,
    x: Slot,
    xf: Slot,
    q8: Slot,
    k: usize,
    layout: WeightLayout,
) -> Option<BlockOp> {
    match layout {
        WeightLayout::Tiled => Some(BlockOp::Pack { phase, x, xf, k }),
        WeightLayout::Native => Some(BlockOp::QuantizeQ8 { phase, x, q8, k }),
    }
}

fn prologue(layout: WeightLayout) -> BlockOp {
    match layout {
        WeightLayout::Tiled => BlockOp::NormPack {
            phase: Phase::MixPack,
            weight: Role::AttnNorm,
            delta: None,
            xf: Slot::XfMix,
            norm_out: None,
        },
        WeightLayout::Native => BlockOp::NormQ8 {
            phase: Phase::MixPack,
            weight: Role::AttnNorm,
            delta: None,
            q8: Slot::Q8Mix,
            norm_out: Slot::NormRow,
        },
    }
}

/// The residual add of the mixer output and the norm for the MoE block: ends the mixer block.
fn epilogue(layout: WeightLayout, moe_tiled: bool) -> BlockOp {
    match layout {
        WeightLayout::Tiled => BlockOp::NormPack {
            phase: Phase::AddNorm,
            weight: Role::PostAttentionNorm,
            delta: Some(Slot::MixOut),
            xf: Slot::XfMoe,
            norm_out: Some(Slot::NormRow),
        },
        // The tiled-experts hybrid: the overridden expert stacks read the fp16 pack, so the
        // epilogue produces it even beside the native session.
        WeightLayout::Native if moe_tiled => BlockOp::NormPack {
            phase: Phase::AddNorm,
            weight: Role::PostAttentionNorm,
            delta: Some(Slot::MixOut),
            xf: Slot::XfMoe,
            norm_out: Some(Slot::NormRow),
        },
        WeightLayout::Native => BlockOp::NormQ8 {
            phase: Phase::AddNorm,
            weight: Role::PostAttentionNorm,
            delta: Some(Slot::MixOut),
            q8: Slot::Q8Moe,
            norm_out: Slot::NormRow,
        },
    }
}

fn delta_ops(g: &MixerGeometry, layout: WeightLayout, fuse_inproj: bool) -> Vec<BlockOp> {
    let d = &g.delta;
    let project = |role, col| {
        project_op(
            Phase::DeltaIn,
            role,
            (Slot::XfMix, Slot::Q8Mix, Slot::NormRow),
            Slot::DeltaProj,
            col,
            layout,
        )
    };
    // The four in-projections read the same normalized row; with the fusion flag one launch
    // against the row-concatenated weight writes all their columns (bitwise per segment).
    let mut ops = if fuse_inproj {
        vec![project(Role::AttnQkv, 0)]
    } else {
        vec![
            project(Role::AttnQkv, 0),
            project(Role::AttnGate, d.z_off),
            project(Role::SsmBeta, d.beta_off),
            project(Role::SsmAlpha, d.alpha_off),
        ]
    };
    ops.extend([
        BlockOp::Conv {
            proj: Slot::DeltaProj,
            out: Slot::DeltaConv,
            weights: Role::SsmConv1d,
        },
        BlockOp::Delta {
            conv: Slot::DeltaConv,
            proj: Slot::DeltaProj,
            out: Slot::DeltaCore,
            a: Role::SsmA,
            dt_bias: Role::SsmDtBias,
            norm: Role::SsmNorm,
        },
    ]);
    ops.extend(pack_op(
        Phase::DeltaPack,
        Slot::DeltaCore,
        Slot::XfDeltaOut,
        Slot::Q8DeltaOut,
        d.value_width,
        layout,
    ));
    ops.push(project_op(
        Phase::DeltaOut,
        Role::SsmOut,
        (Slot::XfDeltaOut, Slot::Q8DeltaOut, Slot::DeltaCore),
        Slot::MixOut,
        0,
        layout,
    ));
    ops
}

fn attn_ops(g: &MixerGeometry, layout: WeightLayout, kv_mode: KvMode) -> Vec<BlockOp> {
    let a = &g.attn;
    let project = |role, col| {
        project_op(
            Phase::AttnIn,
            role,
            (Slot::XfMix, Slot::Q8Mix, Slot::NormRow),
            Slot::AttnProj,
            col,
            layout,
        )
    };
    // The KV core of the mode: the fp16 pair writes the cache rows inside prep and decodes over the
    // fp16 planes; the Int8G32 list hands f32 rows from the rows entry of `attn_prep` to
    // `kv8_append`, which quantizes them into the code and scale planes the q8 decode then reads
    // (at the Q8 split, whose min_keys is a multiple of the 64-cell tile).
    let core = match kv_mode {
        KvMode::Fp16 => vec![
            BlockOp::AttnPrep {
                proj: Slot::AttnProj,
                q: Slot::AttnQ,
                q_norm: Role::AttnQNorm,
                k_norm: Role::AttnKNorm,
                pos: StepField::Pos,
                status: StepField::Status,
            },
            BlockOp::AttnDecode {
                q: Slot::AttnQ,
                proj: Slot::AttnProj,
                part: Slot::AttnPart,
                out: Slot::AttnCore,
                kv_len: StepField::KvLen,
            },
        ],
        KvMode::Int8G32 => vec![
            BlockOp::AttnPrepRows {
                proj: Slot::AttnProj,
                q: Slot::AttnQ,
                q_norm: Role::AttnQNorm,
                k_norm: Role::AttnKNorm,
                k_rows: Slot::KRows,
                v_rows: Slot::VRows,
                pos: StepField::Pos,
                status: StepField::Status,
            },
            BlockOp::Kv8Append {
                k: Slot::KRows,
                v: Slot::VRows,
                k_at: 0,
                v_at: 0,
                k_codes: Plane::K,
                k_scales: Plane::KScales,
                v_codes: Plane::V,
                v_scales: Plane::VScales,
                pos: StepField::Pos,
                status: StepField::Status,
            },
            BlockOp::AttnDecodeQ8 {
                q: Slot::AttnQ,
                proj: Slot::AttnProj,
                k_codes: Plane::K,
                k_scales: Plane::KScales,
                v_codes: Plane::V,
                v_scales: Plane::VScales,
                kv_len: StepField::KvLen,
                part: Slot::AttnPart,
                out: Slot::AttnCore,
                split: AttnSplit::Q8,
            },
        ],
    };
    let mut ops = vec![
        project(Role::AttnQ, 0),
        project(Role::AttnK, a.k_off),
        project(Role::AttnV, a.v_off),
    ];
    ops.extend(core);
    ops.extend(pack_op(
        Phase::AttnPack,
        Slot::AttnCore,
        Slot::XfAttnOut,
        Slot::Q8AttnOut,
        a.q_width,
        layout,
    ));
    ops.push(project_op(
        Phase::AttnOut,
        Role::AttnOutput,
        (Slot::XfAttnOut, Slot::Q8AttnOut, Slot::AttnCore),
        Slot::MixOut,
        0,
        layout,
    ));
    ops
}

/// Every fused-row column the `ProjectQ` launches of `kind` write, as (role, col, rows, ld): the
/// four (three) in-projections tile `DeltaProj`/`AttnProj` and the output projection writes
/// `MixOut` from column 0.
fn native_columns(
    g: &MixerGeometry,
    kind: AttentionKind,
    fuse_inproj: bool,
) -> Vec<(Role, usize, usize, usize)> {
    let (d, a, h) = (&g.delta, &g.attn, g.hidden);
    match kind {
        AttentionKind::DeltaNet if fuse_inproj => {
            vec![(Role::AttnQkv, 0, d.ld, d.ld), (Role::SsmOut, 0, h, h)]
        }
        AttentionKind::DeltaNet => vec![
            (Role::AttnQkv, 0, d.channels, d.ld),
            (Role::AttnGate, d.z_off, d.z_rows, d.ld),
            (Role::SsmBeta, d.beta_off, d.beta_rows, d.ld),
            (Role::SsmAlpha, d.alpha_off, d.alpha_rows, d.ld),
            (Role::SsmOut, 0, h, h),
        ],
        _ => vec![
            (Role::AttnQ, 0, a.q_rows, a.ld),
            (Role::AttnK, a.k_off, a.kv_rows, a.ld),
            (Role::AttnV, a.v_off, a.kv_rows, a.ld),
            (Role::AttnOutput, 0, h, h),
        ],
    }
}

/// The launches of one block for a layer of `kind`, in queue order. With `Tiled`, the list is
/// byte-identical to the earlier Tiled lists (pinned by the literal fixture test). With `Native`,
/// the `NormPack`/`Project`/`Pack` triples become `NormQ8`/`ProjectQ`/`QuantizeQ8`. The fused-row
/// column offsets are checked first (`check_native_column`). Thus a bad offset is a typed refusal
/// here at construction, never a launch-time wrapper error inside a token. Under `Int8G32` (Native
/// only, `check_layout_rows`), the attention core becomes the KV8 path (the rows entry, the append,
/// the q8 decode).
pub(super) fn block_ops(
    kind: AttentionKind,
    g: &MixerGeometry,
    layout: WeightLayout,
    kv_mode: KvMode,
    moe_tiled: bool,
) -> Result<Vec<BlockOp>, EngError> {
    // The loader fuses only Native weights, so the op list must make the SAME decision - fusion on
    // another layout would plan a wide qkv the weights cannot satisfy.
    let fuse_inproj =
        crate::family::project::cuda::gdn_fuse_inproj() && layout == WeightLayout::Native;
    block_ops_with(fuse_inproj, kind, g, layout, kv_mode, moe_tiled)
}

/// The `block_ops` twin with an explicit fusion flag, so the CPU tests pin both arms without
/// touching the environment.
pub(super) fn block_ops_with(
    fuse_inproj: bool,
    kind: AttentionKind,
    g: &MixerGeometry,
    layout: WeightLayout,
    kv_mode: KvMode,
    moe_tiled: bool,
) -> Result<Vec<BlockOp>, EngError> {
    if layout == WeightLayout::Native {
        for (role, col, rows, ld) in native_columns(g, kind, fuse_inproj) {
            check_native_column(role, col, rows, ld)?;
        }
    }
    let mut ops = vec![prologue(layout)];
    match kind {
        AttentionKind::DeltaNet => ops.extend(delta_ops(g, layout, fuse_inproj)),
        AttentionKind::Full => {
            // The plan owns the refusal (`check_layout_rows`); the builder states it too: the
            // Int8G32 core's `KRows`/`VRows` slots exist in Native plans only, so a Tiled Int8G32
            // list could never be planned.
            if kv_mode == KvMode::Int8G32 && layout == WeightLayout::Tiled {
                return Err(EngError::BadRequest(
                    "step ops: the Int8G32 KV mode takes the native layout; Tiled is the fp16 \
                     control path"
                        .to_owned(),
                ));
            }
            ops.extend(attn_ops(g, layout, kv_mode));
        }
        other => {
            return Err(EngError::Checkpoint(format!(
                "block ops: attention kind {other:?} has no resident mixer"
            )));
        }
    }
    ops.push(epilogue(layout, moe_tiled));
    Ok(ops)
}

/// One step of one card's mixer block: a local [`BlockOp`] launch, or one of the two K/V row
/// gathers of a full-attention layer. The gathers sit between the card's prep and the cache append,
/// and each consumes one ring sequence. The token plan of `multi.rs` counts one `KvGatherK` and one
/// `KvGatherV` per full-attention layer. The gathers are markers: the driver runs them through the
/// peer ring between the neighbouring local launches.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum CardOp {
    Local(BlockOp),
    /// This card publishes its K row slice and every card's slice lands in
    /// its full `KRows` row: one `all_gather_row`, one sequence.
    GatherK,
    /// The V half, its own `all_gather_row` and sequence.
    GatherV,
    /// The sum of every card's `Slot::MixOut` partial at the mixer/MoE boundary. Thus the
    /// epilogue's fused residual add and norm see the full mixer output: one ring sum, one
    /// sequence. Sits between the block's out projection and the epilogue that consumes the row.
    MixerSum,
}

/// The attention core of one card. It includes the card's projections at its geometry's offsets
/// and the card prep (absolute `k_range` rows into the full row slots). It also includes the two
/// gathers and the full-row append of the KV mode. Finally, it includes the decode over the card's
/// query-head run against the replicated cache.
fn attn_ops_card(
    g: &MixerGeometry,
    k_range: (usize, usize),
    layout: WeightLayout,
    kv_mode: KvMode,
) -> Result<Vec<CardOp>, EngError> {
    let a = &g.attn;
    let project = |role, col| {
        CardOp::Local(project_op(
            Phase::AttnIn,
            role,
            (Slot::XfMix, Slot::Q8Mix, Slot::NormRow),
            Slot::AttnProj,
            col,
            layout,
        ))
    };
    // The append consumes the card's slice of the gathered full-width
    // row: its K/V heads start at `k_range.0` f32 values into the row.
    let (k_at, v_at) = (k_range.0, k_range.0);
    let append = match kv_mode {
        KvMode::Fp16 => CardOp::Local(BlockOp::KvAppendF16 {
            k: Slot::KRows,
            v: Slot::VRows,
            k_at,
            v_at,
            k_plane: Plane::K,
            v_plane: Plane::V,
            pos: StepField::Pos,
            status: StepField::Status,
        }),
        KvMode::Int8G32 => CardOp::Local(BlockOp::Kv8Append {
            k: Slot::KRows,
            v: Slot::VRows,
            k_at,
            v_at,
            k_codes: Plane::K,
            k_scales: Plane::KScales,
            v_codes: Plane::V,
            v_scales: Plane::VScales,
            pos: StepField::Pos,
            status: StepField::Status,
        }),
    };
    let decode = match kv_mode {
        KvMode::Fp16 => CardOp::Local(BlockOp::AttnDecode {
            q: Slot::AttnQ,
            proj: Slot::AttnProj,
            part: Slot::AttnPart,
            out: Slot::AttnCore,
            kv_len: StepField::KvLen,
        }),
        KvMode::Int8G32 => {
            // The whole-head rule of the card decode: the kernel serves
            // GROUP query heads per kv head, so the card's head run must
            // be whole groups - then its q heads attend exactly its
            // kv-head range of the replicated plane.
            let head_dim = a.head_dim;
            let groups = attn_decode_q8::GROUP;
            if !a.heads_q.is_multiple_of(groups) {
                return Err(EngError::BadRequest(format!(
                    "card attn: the card's {} query heads are not whole groups of {groups}; \
                     the q8 decode cannot split them",
                    a.heads_q
                )));
            }
            let span = a.heads_q / groups;
            // The card's cache planes hold ONLY its own heads (sliced at
            // allocation), so the decode addresses them from head 0 of the
            // card's planes, not from the absolute head index.
            let kv_heads = (0, span);
            let run_heads = (k_range.1 - k_range.0) / head_dim;
            if !k_range.0.is_multiple_of(head_dim) || run_heads != span {
                return Err(EngError::BadRequest(format!(
                    "card attn: kv rows {k_range:?} hold {run_heads} heads, not the card's {span}                      kv heads"
                )));
            }
            CardOp::Local(BlockOp::AttnDecodeQ8Card {
                q: Slot::AttnQ,
                proj: Slot::AttnProj,
                k_codes: Plane::K,
                k_scales: Plane::KScales,
                v_codes: Plane::V,
                v_scales: Plane::VScales,
                kv_len: StepField::KvLen,
                part: Slot::AttnPart,
                out: Slot::AttnCore,
                split: AttnSplit::Q8,
                kv_heads,
            })
        }
    };
    let mut ops = vec![
        project(Role::AttnQ, 0),
        project(Role::AttnK, a.k_off),
        project(Role::AttnV, a.v_off),
        CardOp::Local(BlockOp::AttnPrepCard {
            proj: Slot::AttnProj,
            q: Slot::AttnQ,
            q_norm: Role::AttnQNorm,
            k_norm: Role::AttnKNorm,
            k_rows: Slot::KRows,
            v_rows: Slot::VRows,
            k_range,
            pos: StepField::Pos,
            status: StepField::Status,
        }),
        CardOp::GatherK,
        CardOp::GatherV,
        append,
        decode,
    ];
    ops.extend(
        pack_op(
            Phase::AttnPack,
            Slot::AttnCore,
            Slot::XfAttnOut,
            Slot::Q8AttnOut,
            a.q_width,
            layout,
        )
        .into_iter()
        .map(CardOp::Local),
    );
    ops.push(CardOp::Local(project_op(
        Phase::AttnOut,
        Role::AttnOutput,
        (Slot::XfAttnOut, Slot::Q8AttnOut, Slot::AttnCore),
        Slot::MixOut,
        0,
        layout,
    )));
    Ok(ops)
}

/// The mixer block of one card of a layer of `kind`, as pure planning. It uses the same prologue,
/// epilogue and op vocabulary as [`block_ops_with`] over the CARD's geometry. That geometry covers
/// its query-head run, its K/V projection rows, and its channel segments. The full-attention core
/// splits around the two K/V gathers. A DeltaNet card block is exactly the single-device list over
/// the card geometry (every DeltaNet shape is a geometry field). A full-attention card block is the
/// only place the distributed step departs from the fused single-device prep. Card lists are
/// NATIVE-only. The card's fp16 append and the `KRows`/`VRows` gather slots exist in native plans,
/// and v1 serves multi-device on native weights. The fused input projection is refused.
/// `check_fused_inproj` stops it at initialization, and the card path states it again. Thus no
/// caller can fuse its way past the shard table's four separate projections.
pub(super) fn block_ops_card(
    kind: AttentionKind,
    g: &MixerGeometry,
    k_range: (usize, usize),
    layout: WeightLayout,
    kv_mode: KvMode,
) -> Result<Vec<CardOp>, EngError> {
    if layout != WeightLayout::Native {
        return Err(EngError::BadRequest(
            "card block ops: multi-device serving takes the native layout; the gather slots and \
             the card append exist in native plans"
                .to_owned(),
        ));
    }
    for (role, col, rows, ld) in native_columns(g, kind, false) {
        check_native_column(role, col, rows, ld)?;
    }
    let mut ops = vec![CardOp::Local(prologue(layout))];
    match kind {
        AttentionKind::DeltaNet => {
            ops.extend(delta_ops(g, layout, false).into_iter().map(CardOp::Local))
        }
        AttentionKind::Full => ops.extend(attn_ops_card(g, k_range, layout, kv_mode)?),
        other => {
            return Err(EngError::Checkpoint(format!(
                "card block ops: attention kind {other:?} has no resident mixer"
            )));
        }
    }
    // The out projection above wrote this card's PARTIAL MixOut; the epilogue folds the row
    // into the residual, so the partials must sum first (the `MixerSum` of `multi.rs`'s
    // token plan).
    ops.push(CardOp::MixerSum);
    // Cards hold native weights only: the tiled-experts hybrid has no card form.
    ops.push(CardOp::Local(epilogue(layout, false)));
    Ok(ops)
}
