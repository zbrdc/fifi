//! The shared step's unified, versioned on-disk prefix tier.
//!
//! Every model family running on `family::step` persists and restores its saved prefixes through
//! one [`HostFamily`] adapter ([`StateFamily`]) and one versioned layout contract (`step-state-v2`
//! / `step.state-snapshot.v2`). A saved prefix is a host [`StateSnapshot`]. It holds optional
//! recurrent convolution rings and state records tagged by `RecurrentKind`. Then come each
//! attention visit's canonical stored key plane and optional value plane in that visit's own
//! geometry, format, and sliding-window policy.
//!
//! [`StateFamily`] maps each non-empty snapshot part to one object. Fixed state comes first,
//! followed by one `Pages` object per full or sliding-window plane. This adapter streams stored
//! snapshot buffers in place with zero packing copies. It lands checked reads in one allocation
//! admitted by `mem::entry_room_bytes`. [`StepDiskTier`] wraps [`HostStoreDisk`] +
//! [`StateFamily`] + [`CheckpointPlan`] for single-session `SerialDecode` executors (such
//! as Raon-1). It provides both full `StateSnapshot` persistence (surviving process restarts)
//! and `Kept` evict-and-shorten promotion.

use std::{marker::PhantomData, rc::Rc, time::Instant};

use super::layout::{CheckpointPlan, PositionEncoding, StepStateLayout};
use super::snapshot::{PartKind, SnapshotShape, StateSnapshot};
use crate::{
    EngError,
    family::{
        kv_disk::{
            AsyncDiskOwner, Capture, DEFAULT_FRAME_ROWS, DiskOwner, DiskParts, DiskTier,
            FamilyContract, HostFamily, HostStoreDisk, IndexConsistencyReport, LoadIdentity,
            MIN_POSITIONS, ObjectRole, PUMP_EMIT_BYTES, Plan, PumpPhase, Reason, Resolved, Run,
            SharedDiskBudget, SlabLayout, SlotBytes, SnapshotView, drain_bound,
            effective_frame_rows, held_of, hurry_flag, place_in_vec, restore_tier, vec_landing,
        },
        kv_format::{KvFormat, KvRowShape},
        session::{
            DecodeSession, Kept, PrefixIdentity, PrefixStore, SaveKind, StoreLimits,
            shadow_block_lcp_enabled,
        },
    },
    sched::{
        job::{PrefixReport, PrefixTier},
        slo::PrefixCatalogEntry,
    },
};

/// What the shared tier calls the card step in its log lines.
pub(crate) const TIER_LABEL: &str = "card step";

/// Names the versioned layout of a step snapshot's buffer. Bump this tag on any change to
/// how [`StateSnapshot`] stores its parts, per-visit metadata, or canonical ordering. Entries
/// written under earlier tags (such as `card-step-state-v1`) hash to a different namespace and fall
/// back to cold prefill.
pub(crate) const LAYOUT_TAG: &str = "step-state-v2";

/// Versioned snapshot schema carried inside [`FamilyContract::snapshot_schema`].
pub(crate) const SNAPSHOT_SCHEMA: &str = "step.state-snapshot.v2";

/// Pure policy resolver for [`mlx_canonical_snapshot_flagged`]. By default, canonical
/// `step-state-v2` MLX disk snapshots are enabled. Explicit rollback values (`0`, `false`, `off`)
/// restore legacy v1 persistence.
#[cfg(any(
    test,
    all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64")
))]
pub(crate) fn mlx_canonical_snapshot_enabled(setting: Option<&str>) -> bool {
    !matches!(
        setting.map(|s| s.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "false" | "off" | "no")
    )
}

/// Default-on gate for canonical `step-state-v2` MLX disk persistence (Qwen3.6 and Flint MLX).
/// Rollback: `FIFI_MLX_CANONICAL_SNAPSHOT=0`. The process reads this variable once, and a change
/// needs a restart.
#[cfg(all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64"))]
pub(crate) fn mlx_canonical_snapshot_flagged() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        let raw = std::env::var_os("FIFI_MLX_CANONICAL_SNAPSHOT");
        mlx_canonical_snapshot_enabled(raw.as_deref().and_then(std::ffi::OsStr::to_str))
    })
}

/// Pure policy resolver for `FIFI_MLX_INCREMENTAL_SNAPSHOT`. Incremental `PageChunk` framed disk
/// persistence is enabled by default for canonical MLX loads. Explicit rollback values (`0`,
/// `false`, `off`, `no`) restore whole-layer `Pages` objects.
#[cfg(any(
    test,
    all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64")
))]
pub(crate) fn mlx_incremental_snapshot_enabled(setting: Option<&str>) -> bool {
    !matches!(
        setting.map(|s| s.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "false" | "off" | "no")
    )
}

/// Default-on gate for incremental `PageChunk` canonical MLX disk persistence. Rollback:
/// `FIFI_MLX_INCREMENTAL_SNAPSHOT=0`. The process reads this variable once, and a change needs
/// a restart.
#[cfg(all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64"))]
fn mlx_incremental_snapshot_flagged() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        let raw = std::env::var_os("FIFI_MLX_INCREMENTAL_SNAPSHOT");
        mlx_incremental_snapshot_enabled(raw.as_deref().and_then(std::ffi::OsStr::to_str))
    })
}

/// Computes incremental `PageChunk` frame rows for an enabled MLX load.
/// Evaluates `shape` only for `FIFI_MLX_INCREMENTAL_SNAPSHOT` enabled loads.
#[cfg(all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64"))]
pub(crate) fn mlx_framed_layout_rows(
    shape: impl FnOnce() -> Result<SnapshotShape, EngError>,
    context_limit: usize,
) -> Result<Option<usize>, EngError> {
    if mlx_incremental_snapshot_flagged() {
        Ok(Some(framed_layout_rows(&shape()?, context_limit)?))
    } else {
        Ok(None)
    }
}

/// Builds the dynamic [`FamilyContract`] for a load on the shared step, deriving `payload_abi`
/// from `shape` and `position_policy` from `position_encoding`.
pub(crate) fn family_contract(
    adapter: &'static str,
    backend: &'static str,
    shape: &SnapshotShape,
    position_encoding: &PositionEncoding,
    render_mode: &'static str,
) -> FamilyContract {
    FamilyContract {
        adapter,
        backend,
        snapshot_schema: SNAPSHOT_SCHEMA,
        payload_abi: shape.payload_abi(),
        position_policy: position_encoding.policy_name(),
        render_mode,
    }
}

/// The shared step as the host-store adapter sees it. It stores the snapshot shape and the most
/// positions a session of the load can reach. That limit is not what the part in the step holds
/// now. `P` is the path its prefix store keeps entries under.
pub(crate) struct StateFamily<'a, P> {
    shape: &'a SnapshotShape,
    longest: usize,
    /// A set value slices linear global attention visits into row-major `PageChunk` frames of this
    /// height (e.g. for Inkling Metal F16/Int8 rings).
    row_major_frame_rows: Option<usize>,
    /// The host memory one more stored entry may take, read at the start of a read and after a
    /// save. Saves admit an entry against this figure. Thus a read lands exactly the entries the
    /// store would keep. A save that would be refused sends the store to disk.
    available: fn(&'static str) -> Option<u64>,
    path: PhantomData<fn() -> P>,
}

impl<'a, P> StateFamily<'a, P> {
    pub(crate) fn new(shape: &'a SnapshotShape, longest: usize) -> Self {
        Self {
            shape,
            longest,
            row_major_frame_rows: None,
            available: crate::family::mem::entry_room_bytes,
            path: PhantomData,
        }
    }

    /// Configures row-major `PageChunk` framing for linear attention visits.
    pub(crate) fn with_row_major_frames(mut self, frame_rows: Option<usize>) -> Self {
        self.row_major_frame_rows = frame_rows;
        self
    }

    /// The family on a host whose free memory `available` reports.
    pub(crate) fn with_available(mut self, available: fn(&'static str) -> Option<u64>) -> Self {
        self.available = available;
        self
    }
}

impl<P: PartialEq + Clone> HostFamily for StateFamily<'_, P> {
    type Snapshot = StateSnapshot;
    type Path = P;
    type Landing = Vec<u8>;

    /// A stored snapshot offers its buffer. The writer copies that buffer out while the store still
    /// holds it, so a spill makes no packed copy. A snapshot laid out otherwise is not this load's.
    /// The walk the load loops under is this family's. The disk namespace is bound to this walk,
    /// and a device export stamps every snapshot with the stock descriptor.
    fn view(&self, snapshot: &StateSnapshot) -> Option<SnapshotView> {
        snapshot
            .shape()
            .same_layout(self.shape)
            .then(|| SnapshotView {
                positions: snapshot.fed(),
                bytes: snapshot.payload_bytes(),
                slot: snapshot.hold() as Rc<dyn SlotBytes>,
            })
    }

    fn host_available(&self) -> Option<u64> {
        (self.available)(TIER_LABEL)
    }

    fn layout(&self, positions: usize) -> Result<SlabLayout, EngError> {
        if positions > self.longest {
            return Err(EngError::ContextLimit(format!(
                "a kv disk entry of {positions} positions is longer than the {} this load can hold",
                self.longest
            )));
        }
        if let Some(frame_rows) = self.row_major_frame_rows {
            return entry_layout_framed_row_major(self.shape, positions, frame_rows);
        }
        entry_layout(self.shape, positions)
    }

    /// One allocation of the entry's bytes, admitted in the same way as a save of that entry.
    /// Admission runs against the host memory one more entry may take now. The store, the queued
    /// writes, and every other owner already hold their share out of that memory. The read takes
    /// nothing more than this allocation until it is stored.
    fn begin_landing(
        &mut self,
        _tier: &mut DiskTier,
        _positions: usize,
        layout: &SlabLayout,
    ) -> Result<Vec<u8>, EngError> {
        vec_landing(TIER_LABEL, layout, self.host_available())
    }

    fn place(&self, landing: &mut Vec<u8>, slab: usize, part: &[u8]) -> Result<(), EngError> {
        place_in_vec(landing, slab, part)
    }

    fn landing_bytes_mut(landing: &mut Vec<u8>) -> Option<&mut [u8]> {
        Some(landing.as_mut_slice())
    }

    /// The landing becomes the snapshot's buffer: no copy.
    fn finish_landing(
        &mut self,
        landing: Vec<u8>,
        positions: usize,
    ) -> Result<StateSnapshot, EngError> {
        StateSnapshot::from_parts(self.shape.clone(), positions, landing)
    }
}

/// Non-empty part byte lengths for a canonical [`SnapshotShape`] at `positions`.
#[cfg_attr(
    not(all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64")),
    allow(dead_code)
)]
pub(crate) fn canonical_part_bytes(
    shape: &SnapshotShape,
    positions: usize,
) -> Result<Vec<usize>, EngError> {
    Ok(shape
        .parts(positions)?
        .into_iter()
        .filter(|part| part.bytes > 0)
        .map(|part| part.bytes)
        .collect())
}

/// Framed or whole-layer [`SlabLayout`] for a canonical [`SnapshotShape`] at `positions`.
#[cfg_attr(
    not(all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64")),
    allow(dead_code)
)]
pub(crate) fn canonical_slab_layout(
    shape: &SnapshotShape,
    positions: usize,
    frame_rows: Option<usize>,
) -> Result<SlabLayout, EngError> {
    match frame_rows {
        Some(rows) => entry_layout_framed(shape, positions, rows),
        None => entry_layout(shape, positions),
    }
}

/// Load-identity layout description for a canonical [`SnapshotShape`]. For active incremental
/// `PageChunk` persistence, this description includes the frame size.
#[cfg_attr(
    not(all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64")),
    allow(dead_code)
)]
pub(crate) fn canonical_layout_tag(shape: &SnapshotShape, frame_rows: Option<usize>) -> String {
    match frame_rows {
        Some(rows) => format!(
            "{LAYOUT_TAG}; {}; frame_rows={rows}",
            shape.describe_canonical()
        ),
        None => format!("{LAYOUT_TAG}; {}", shape.describe_canonical()),
    }
}

/// The layout of an entry of `positions` holds one object per part of the snapshot's buffer, back
/// to back in its order. The recurrent ring and record are fixed state tagged by their mixer kind
/// (`convolution`, `deltanet`, `mamba`). Full and sliding-window attention planes are pages. A part
/// of no bytes has no object.
pub(crate) fn entry_layout(
    shape: &SnapshotShape,
    positions: usize,
) -> Result<SlabLayout, EngError> {
    let mut at = 0usize;
    let mut layout = SlabLayout {
        objects: Vec::new(),
        roles: Vec::new(),
    };
    for part in shape.parts(positions)? {
        let slab = at;
        at = at
            .checked_add(part.bytes)
            .ok_or_else(|| EngError::MemoryPlan("a kv disk entry's size overflows".into()))?;
        if part.bytes == 0 {
            continue;
        }
        layout.objects.push(vec![Run {
            slab,
            bytes: part.bytes,
        }]);
        layout.roles.push(match part.kind {
            PartKind::Ring => ObjectRole::FixedState {
                kind: shape.ring_role_kind(),
            },
            PartKind::Record => ObjectRole::FixedState {
                kind: shape.record_role_kind(),
            },
            PartKind::ExtraFixed => ObjectRole::FixedState { kind: "adapter" },
            PartKind::Keys
            | PartKind::Values
            | PartKind::IndexKeys
            | PartKind::WindowKeys
            | PartKind::WindowValues => ObjectRole::Pages,
        });
    }
    layout.stripe_large_objects();
    Ok(layout)
}

fn validate_grouped_plane(
    head_dim: usize,
    group: usize,
    align: usize,
    label: &str,
) -> Result<usize, EngError> {
    if group == 0 || !head_dim.is_multiple_of(align) || !head_dim.is_multiple_of(group) {
        return Err(EngError::BadRequest(format!(
            "invalid {label} plane geometry"
        )));
    }
    Ok(head_dim / group)
}

fn asym_param_row_bytes(
    head_dim: usize,
    align: usize,
    group: usize,
    param_bytes: usize,
) -> Option<usize> {
    if group == 0
        || param_bytes == 0
        || !head_dim.is_multiple_of(align)
        || !head_dim.is_multiple_of(group)
    {
        return None;
    }
    Some((head_dim / group) * param_bytes)
}

fn split_scale_plane_row_bytes(
    format: KvFormat,
    row_shape: KvRowShape,
) -> Result<Vec<usize>, EngError> {
    let single_head = KvRowShape {
        heads_kv: 1,
        head_dim: row_shape.head_dim,
    };
    let (lo, hi) = format.split_plane_bytes(single_head)?;
    let scales = format.scale_bytes(single_head)?;
    let mut parts = vec![usize::try_from(lo).map_err(|_| {
        EngError::MemoryPlan("plane subtensor primary bytes overflow usize".into())
    })?];
    if hi > 0 {
        parts.push(usize::try_from(hi).map_err(|_| {
            EngError::MemoryPlan("plane subtensor secondary bytes overflow usize".into())
        })?);
    }
    if scales > 0 {
        parts.push(usize::try_from(scales).map_err(|_| {
            EngError::MemoryPlan("plane subtensor scale bytes overflow usize".into())
        })?);
    }
    Ok(parts)
}

/// Returns the per-row byte width of each contiguous sub-tensor inside one canonical attention
/// plane (`[head 0: rows 0..fed][head 1: rows 0..fed]...`), matching `SnapshotShape` and
/// `qwen36::resident::state::snapshot_io`.
#[allow(dead_code, reason = "used by MLX PageChunk snapshot persistence")]
pub(crate) fn plane_subtensor_row_bytes(
    format: KvFormat,
    row_shape: KvRowShape,
) -> Result<Vec<usize>, EngError> {
    let head_dim = usize::try_from(row_shape.head_dim)
        .map_err(|_| EngError::MemoryPlan("head_dim overflows usize".into()))?;
    match format {
        KvFormat::F32 => Ok(vec![head_dim * 4]),
        KvFormat::F16 | KvFormat::Bf16 => Ok(vec![head_dim * 2]),
        KvFormat::Affine8 { group, param_bytes } => {
            let group = group as usize;
            let param_bytes = param_bytes as usize;
            let param_row = asym_param_row_bytes(head_dim, 4, group, param_bytes).ok_or_else(
                || {
                    EngError::BadRequest(format!(
                        "invalid Affine8 plane geometry: head_dim={head_dim} group={group} param_bytes={param_bytes}"
                    ))
                },
            )?;
            Ok(vec![head_dim, param_row, param_row])
        }
        KvFormat::Int8 { group, scale_bytes } => {
            let groups = validate_grouped_plane(head_dim, group as usize, 1, "Int8")?;
            Ok(vec![head_dim + groups * scale_bytes as usize])
        }
        KvFormat::Int4 { group, scale_bytes } => {
            let groups = validate_grouped_plane(head_dim, group as usize, 2, "Int4")?;
            Ok(vec![head_dim / 2 + groups * scale_bytes as usize])
        }
        KvFormat::Int4Asym { group, param_bytes } => {
            let param_row = asym_param_row_bytes(head_dim, 2, group as usize, param_bytes as usize)
                .ok_or_else(|| EngError::BadRequest("invalid Int4Asym plane geometry".into()))?;
            Ok(vec![head_dim / 2, param_row, param_row])
        }
        KvFormat::Int6 { group, scale_bytes } => {
            let groups = validate_grouped_plane(head_dim, group as usize, 4, "Int6")?;
            Ok(vec![
                head_dim / 2,
                head_dim / 4,
                groups * scale_bytes as usize,
            ])
        }
        KvFormat::Int5 { group, scale_bytes } => {
            let groups = validate_grouped_plane(head_dim, group as usize, 8, "Int5")?;
            Ok(vec![
                head_dim / 2,
                head_dim / 8,
                groups * scale_bytes as usize,
            ])
        }
        KvFormat::Fp8E4m3 { .. }
        | KvFormat::MxFp8 { .. }
        | KvFormat::MxFp4 { .. }
        | KvFormat::NvFp4 { .. }
        | KvFormat::Int3Qjl { .. } => split_scale_plane_row_bytes(format, row_shape),
    }
}

/// Chooses a load-constant power-of-two `frame_rows >= DEFAULT_FRAME_ROWS` so every full
/// `PageChunk` frame boundary aligns with 4096-token block checkpoints and stays within the
/// 256-dependency manifest limit up to `context_limit`.
#[allow(dead_code, reason = "used by MLX PageChunk snapshot persistence")]
pub(crate) fn framed_layout_rows(
    shape: &SnapshotShape,
    context_limit: usize,
) -> Result<usize, EngError> {
    let fixed_objects = usize::from(shape.ring.is_some_and(|n| n > 0))
        + usize::from(shape.record.is_some_and(|n| n > 0))
        + usize::from(shape.extra_fixed.is_some_and(|n| n > 0));
    let mut linear_layers = 0usize;
    let mut non_linear_objects = 0usize;
    for visit in &shape.visits {
        if visit.window.is_none() && visit.indexer.is_none() {
            linear_layers += 1;
        } else {
            non_linear_objects +=
                1 + usize::from(visit.v_format.is_some()) + usize::from(visit.indexer.is_some());
        }
    }
    let min_rows = effective_frame_rows(
        context_limit,
        fixed_objects,
        linear_layers,
        non_linear_objects,
        DEFAULT_FRAME_ROWS,
    )?;
    min_rows
        .checked_next_power_of_two()
        .ok_or_else(|| EngError::MemoryPlan("framed layout rows overflow usize".into()))
}

/// Builds fixed-state prefixes, whole-visit pages, and canonical byte checks for framed layouts.
#[allow(
    dead_code,
    reason = "shared builder for entry_layout_framed and entry_layout_framed_row_major"
)]
fn build_entry_layout_framed(
    shape: &SnapshotShape,
    positions: usize,
    label: &str,
    mut push_linear_visit: impl FnMut(
        &mut SlabLayout,
        &mut usize,
        usize,
        &super::snapshot::VisitSnapshotShape,
        usize,
        &dyn Fn() -> EngError,
    ) -> Result<(), EngError>,
) -> Result<SlabLayout, EngError> {
    let overflow = || EngError::MemoryPlan(format!("a {label} kv disk entry's size overflows"));
    let mut at = 0usize;
    let mut layout = SlabLayout {
        objects: Vec::new(),
        roles: Vec::new(),
    };
    for (bytes, role) in [
        (
            shape.ring,
            ObjectRole::FixedState {
                kind: shape.ring_role_kind(),
            },
        ),
        (
            shape.record,
            ObjectRole::FixedState {
                kind: shape.record_role_kind(),
            },
        ),
        (
            shape.extra_fixed,
            ObjectRole::FixedState { kind: "adapter" },
        ),
    ] {
        if let Some(bytes) = bytes.filter(|&n| n > 0) {
            layout.objects.push(vec![Run { slab: at, bytes }]);
            layout.roles.push(role);
            at = at.checked_add(bytes).ok_or_else(overflow)?;
        }
    }
    for (visit_idx, visit) in shape.visits.iter().enumerate() {
        let range = visit.stored_range(positions);
        let rows = range.end.saturating_sub(range.start);
        if visit.window.is_none() && visit.indexer.is_none() {
            if rows == 0 {
                continue;
            }
            push_linear_visit(&mut layout, &mut at, visit_idx, visit, rows, &overflow)?;
        } else {
            let k_bytes = rows
                .checked_mul(
                    usize::try_from(visit.k_format.plane_position_bytes(visit.row_shape)?)
                        .map_err(|_| overflow())?,
                )
                .ok_or_else(overflow)?;
            if k_bytes > 0 {
                layout.objects.push(vec![Run {
                    slab: at,
                    bytes: k_bytes,
                }]);
                layout.roles.push(ObjectRole::Pages);
                at = at.checked_add(k_bytes).ok_or_else(overflow)?;
            }
            if let Some(vf) = visit.v_format {
                let v_bytes = rows
                    .checked_mul(
                        usize::try_from(vf.plane_position_bytes(visit.row_shape)?)
                            .map_err(|_| overflow())?,
                    )
                    .ok_or_else(overflow)?;
                if v_bytes > 0 {
                    layout.objects.push(vec![Run {
                        slab: at,
                        bytes: v_bytes,
                    }]);
                    layout.roles.push(ObjectRole::Pages);
                    at = at.checked_add(v_bytes).ok_or_else(overflow)?;
                }
            }
            if let Some(idx) = visit.indexer {
                let idx_bytes = idx.index_key_bytes(positions)?;
                if idx_bytes > 0 {
                    layout.objects.push(vec![Run {
                        slab: at,
                        bytes: idx_bytes,
                    }]);
                    layout.roles.push(ObjectRole::Pages);
                    at = at.checked_add(idx_bytes).ok_or_else(overflow)?;
                }
            }
        }
    }
    let expected = shape.bytes(positions)?;
    if at != expected {
        return Err(EngError::BadRequest(format!(
            "{label} layout bytes ({at}) differ from canonical snapshot bytes ({expected})"
        )));
    }
    layout.stripe_large_objects();
    Ok(layout)
}

/// Incremental `ObjectRole::PageChunk` layout for a canonical `StateSnapshot` of `positions`.
/// Fixed-state objects come first. Each full linear attention visit is sliced into immutable
/// `frame_rows`-row `PageChunk` objects. Those objects pack K + V sub-tensors across heads
/// so full frames are content-identical across growing prefix lengths. Windowed/indexed visits
/// emit whole `Pages`.
#[allow(dead_code, reason = "used by MLX PageChunk snapshot persistence")]
pub(crate) fn entry_layout_framed(
    shape: &SnapshotShape,
    positions: usize,
    frame_rows: usize,
) -> Result<SlabLayout, EngError> {
    build_entry_layout_framed(
        shape,
        positions,
        "framed",
        |layout, at, visit_idx, visit, rows, overflow| {
            let heads = usize::try_from(visit.row_shape.heads_kv).map_err(|_| overflow())?;
            let mut tensors: Vec<(usize, usize, usize)> = Vec::new();
            for row_bytes in plane_subtensor_row_bytes(visit.k_format, visit.row_shape)? {
                let bytes = heads
                    .checked_mul(rows)
                    .and_then(|n| n.checked_mul(row_bytes))
                    .ok_or_else(overflow)?;
                tensors.push((*at, heads, row_bytes));
                *at = at.checked_add(bytes).ok_or_else(overflow)?;
            }
            if let Some(vf) = visit.v_format {
                for row_bytes in plane_subtensor_row_bytes(vf, visit.row_shape)? {
                    let bytes = heads
                        .checked_mul(rows)
                        .and_then(|n| n.checked_mul(row_bytes))
                        .ok_or_else(overflow)?;
                    tensors.push((*at, heads, row_bytes));
                    *at = at.checked_add(bytes).ok_or_else(overflow)?;
                }
            }
            let layer = u32::try_from(visit_idx)
                .map_err(|_| EngError::BadRequest("attention visit index overflows u32".into()))?;
            layout.push_framed_linear_layer(layer, rows, frame_rows, |first_pos, valid_rows| {
                let mut runs = Vec::with_capacity(tensors.len() * heads);
                for &(base, h_count, row_bytes) in &tensors {
                    let head_stride = rows.checked_mul(row_bytes).ok_or_else(overflow)?;
                    let row_off = first_pos.checked_mul(row_bytes).ok_or_else(overflow)?;
                    let span = valid_rows.checked_mul(row_bytes).ok_or_else(overflow)?;
                    for h in 0..h_count {
                        let slab = base
                            .checked_add(h * head_stride)
                            .and_then(|o| o.checked_add(row_off))
                            .ok_or_else(overflow)?;
                        runs.push(Run { slab, bytes: span });
                    }
                }
                Ok(runs)
            })
        },
    )
}

/// Incremental `ObjectRole::PageChunk` layout for a row-major canonical `StateSnapshot`. Each
/// attention plane uses `[pos 0..fed][heads_kv * head_bytes]`, as in native Metal
/// relative-attention rings. Fixed-state objects come first. Each full linear global visit is
/// sliced into immutable `frame_rows`-row `PageChunk` objects (one contiguous K frame + one
/// contiguous V frame). Windowed/indexed visits emit whole `Pages`.
#[allow(
    dead_code,
    reason = "used by Inkling Metal PageChunk snapshot persistence"
)]
pub(crate) fn entry_layout_framed_row_major(
    shape: &SnapshotShape,
    positions: usize,
    frame_rows: usize,
) -> Result<SlabLayout, EngError> {
    build_entry_layout_framed(
        shape,
        positions,
        "framed row-major",
        |layout, at, visit_idx, visit, rows, overflow| {
            let k_row_bytes =
                usize::try_from(visit.k_format.plane_position_bytes(visit.row_shape)?)
                    .map_err(|_| overflow())?;
            let k_base = *at;
            let k_total = rows.checked_mul(k_row_bytes).ok_or_else(overflow)?;
            *at = at.checked_add(k_total).ok_or_else(overflow)?;
            let v_info = if let Some(vf) = visit.v_format {
                let v_rb = usize::try_from(vf.plane_position_bytes(visit.row_shape)?)
                    .map_err(|_| overflow())?;
                let v_base = *at;
                let v_total = rows.checked_mul(v_rb).ok_or_else(overflow)?;
                *at = at.checked_add(v_total).ok_or_else(overflow)?;
                Some((v_base, v_rb))
            } else {
                None
            };
            let layer = u32::try_from(visit_idx)
                .map_err(|_| EngError::BadRequest("attention visit index overflows u32".into()))?;
            layout.push_framed_linear_layer(layer, rows, frame_rows, |first_pos, valid_rows| {
                let mut runs = Vec::with_capacity(2);
                let k_off = first_pos.checked_mul(k_row_bytes).ok_or_else(overflow)?;
                let k_span = valid_rows.checked_mul(k_row_bytes).ok_or_else(overflow)?;
                runs.push(Run {
                    slab: k_base.checked_add(k_off).ok_or_else(overflow)?,
                    bytes: k_span,
                });
                if let Some((v_base, v_rb)) = v_info {
                    let v_off = first_pos.checked_mul(v_rb).ok_or_else(overflow)?;
                    let v_span = valid_rows.checked_mul(v_rb).ok_or_else(overflow)?;
                    runs.push(Run {
                        slab: v_base.checked_add(v_off).ok_or_else(overflow)?,
                        bytes: v_span,
                    });
                }
                Ok(runs)
            })
        },
    )
}

/// Identity values that name a shared-step load to an entry kept outside the process. They include
/// the checkpoint, the tokenizer and template digests, and the dynamic [`FamilyContract`]. They
/// also include the canonical per-visit layout description under [`LAYOUT_TAG`], the numeric path,
/// and the looped-depth walk the shape realizes.
pub(crate) fn load_identity(
    identity: &PrefixIdentity,
    shape: &SnapshotShape,
    family: FamilyContract,
    numeric_path: String,
) -> LoadIdentity {
    LoadIdentity::from_prefix(
        identity,
        numeric_path,
        format!("{LAYOUT_TAG}; {}", shape.describe_canonical()),
        family,
    )
    .with_recurrence(shape.recurrence.clone())
}

/// Shared tenant/namespace binding helper for executors carrying prefix, KV-disk, and
/// session-park state across requests.
#[cfg_attr(not(feature = "native-cuda"), allow(dead_code))]
pub(crate) fn bind_step_tenant_scope<S, P>(
    prefix: &mut PrefixStore<S, P>,
    disk: Option<&mut HostStoreDisk>,
    park: Option<&mut crate::family::session_park::SessionParkStore>,
    scope: Option<&str>,
) {
    prefix.set_tenant_scope(scope);
    if let Some(disk) = disk {
        disk.set_tenant_scope(scope);
    }
    if let Some(park) = park {
        park.set_tenant_scope(scope);
    }
}

/// State that a pooled card start needs to keep its saved prefixes on disk. It holds the tier's
/// directory and bounds, why the tier is on, and the checkpoint, tokenizer, and template digests
/// naming its entries. `session_park::open_card_disk` opens the tier from this struct.
#[cfg_attr(
    all(not(feature = "native-cuda"), not(test)),
    expect(dead_code, reason = "constructed by CUDA pooled-card starts and tests")
)]
pub(crate) struct DiskPlan {
    pub(crate) resolved: Resolved,
    pub(crate) origin: &'static str,
    pub(crate) identity: PrefixIdentity,
}

impl DiskPlan {
    /// The disk plan of a start whose tier `planned` resolved. This method returns none while the
    /// tier is off. Otherwise it returns the directory and origin with the digests from `identity`
    /// that name the load's entries. It requests those digests only for an active tier.
    #[cfg_attr(
        all(not(feature = "native-cuda"), not(test)),
        expect(dead_code, reason = "called by CUDA pooled-card starts and tests")
    )]
    pub(crate) fn of(
        planned: Plan,
        identity: impl FnOnce() -> Result<PrefixIdentity, EngError>,
    ) -> Result<Option<Self>, EngError> {
        let Plan::On { resolved, origin } = planned else {
            return Ok(None);
        };
        Ok(Some(Self {
            resolved,
            origin,
            identity: identity()?,
        }))
    }
}

/// Telemetry counters tracked by [`StepDiskTier`] for executor tests and diagnostics.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct StepDiskStats {
    pub(crate) spills: u64,
    pub(crate) promotions: u64,
    pub(crate) shortened_promotions: u64,
    pub(crate) cost_skipped_promotions: u64,
    pub(crate) corrupt_rejects: u64,
}

#[allow(unused_imports)]
pub(crate) use crate::family::kv_disk::cost::{
    BULK_PREFILL_ROWS, KV_DISK_COST_GATE_VAR, MIN_PREFILL_CALIBRATION_ROWS, RestoreCostEstimate,
    RestoreCostModel, cost_gate_enabled,
};
#[cfg(test)]
#[allow(unused_imports)]
pub(crate) use crate::family::kv_disk::cost::{
    CostGateTrace, begin_cost_gate_trace_for_test, push_cost_decision_for_test,
    set_cost_gate_override_for_test, take_cost_gate_trace_for_test,
};

/// Structured durability result returned by [`StepDiskTier::drain_pending`], distinguishing
/// persisted writes, unfinished pending writes, failures/timeouts, and the deepest durable
/// checkpoint known on disk.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[allow(
    dead_code,
    reason = "structured drain contract consumed by shutdown tests and residency orchestration"
)]
pub(crate) struct DrainOutcome {
    pub(crate) persisted: bool,
    pub(crate) pending: bool,
    pub(crate) failed_or_timed_out: bool,
    pub(crate) last_durable_positions: Option<usize>,
}

/// Shared disk-tier controller for [`crate::family::executor::SerialDecode`] executors, built
/// directly on [`HostStoreDisk`], [`StateFamily`], and [`CheckpointPlan`].
pub(crate) struct StepDiskTier {
    disk: HostStoreDisk,
    shape: SnapshotShape,
    longest: usize,
    row_major_frame_rows: Option<usize>,
    plan: CheckpointPlan,
    part_lengths: Vec<usize>,
    available: fn(&'static str) -> Option<u64>,
    stats: StepDiskStats,
    last_tier: PrefixTier,
    last_durable_positions: Option<usize>,
    max_enqueued_positions: Option<usize>,
    failed_before_drain: u64,
    cost: RestoreCostModel,
    active_tenant: Option<std::sync::Arc<str>>,
}

struct EligiblePromotionCandidates {
    eligible: Vec<(usize, crate::family::kv_disk::Candidate, Option<f64>)>,
    skipped_longer: bool,
    skipped_by_cost: bool,
}

fn evict_store_until_room<P: PartialEq + Clone>(
    store: &mut PrefixStore<Kept, P>,
    bytes: usize,
    ram_budget: Option<u64>,
    admit: fn(usize) -> Result<(), EngError>,
) -> bool {
    let need_u64 = bytes as u64;
    if let Some(limit) = ram_budget {
        if need_u64 > limit {
            return false;
        }
        while store.snapshots().map(Kept::bytes).sum::<u64>() + need_u64 > limit {
            if !store.evict_lru_one(None) {
                return false;
            }
        }
    }
    // Evict cached RAM entries to free room before giving up on this candidate.
    while admit(bytes).is_err() {
        if !store.evict_lru_one(None) {
            return false;
        }
    }
    true
}

impl StepDiskTier {
    /// Builds a [`StepDiskTier`] directly from a checked [`StepStateLayout`]
    /// and its [`CheckpointPlan`].
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "layout-driven StepDiskTier constructor for host/executor tests and families"
        )
    )]
    pub(crate) fn new(
        disk: HostStoreDisk,
        layout: &StepStateLayout,
        plan: CheckpointPlan,
        part_lengths: Vec<usize>,
    ) -> Result<Self, EngError> {
        let shape = SnapshotShape::from_layout(layout, 0)?;
        Ok(Self::with_shape(
            disk,
            shape,
            layout.rows(),
            plan,
            part_lengths,
        ))
    }

    /// Builds a [`StepDiskTier`] from an explicit [`SnapshotShape`] and context ceiling.
    pub(crate) fn with_shape(
        mut disk: HostStoreDisk,
        shape: SnapshotShape,
        longest: usize,
        plan: CheckpointPlan,
        part_lengths: Vec<usize>,
    ) -> Self {
        if !disk.has_shared_budget() {
            disk.set_single_session_mode(true);
        }
        let failed_before_drain = disk.tier.counters.failed;
        Self {
            disk,
            shape,
            longest,
            row_major_frame_rows: None,
            plan,
            part_lengths,
            available: crate::family::mem::entry_room_bytes,
            stats: StepDiskStats::default(),
            last_tier: PrefixTier::default(),
            last_durable_positions: None,
            max_enqueued_positions: None,
            failed_before_drain,
            cost: RestoreCostModel::default(),
            active_tenant: None,
        }
    }

    /// Enables row-major `PageChunk` framing for linear global visits (incremental reuse &
    /// sparse readback).
    pub(crate) fn with_row_major_frames(mut self, frame_rows: usize) -> Self {
        self.row_major_frame_rows = Some(frame_rows);
        self
    }

    fn has_prefill_calibration(&self) -> bool {
        self.cost.has_prefill_calibration()
    }

    /// Records an observed prefill throughput sample (`rows` tokens fed in `ms` milliseconds) into
    /// either the bulk (`>= 512` rows) or small-delta (`16..512` rows) EWMA.
    pub(crate) fn record_prefill_sample(&mut self, rows: usize, ms: f64) {
        self.cost.record_prefill_sample(rows, ms);
    }

    /// Records an observed end-to-end disk restore sample (`bytes` payload restored + imported in
    /// `ms` milliseconds).
    pub(crate) fn record_restore_sample(&mut self, bytes: u64, ms: f64) {
        self.cost.record_restore_sample(bytes, ms);
        self.disk.record_read_sample(bytes, ms);
    }

    /// Estimates `T_restore + T_delta_prefill` vs `T_cold_prefill` after measuring restore byte
    /// throughput and the applicable prefill throughput regime.
    pub(crate) fn estimate_restore_cost(
        &self,
        total_prompt_tokens: usize,
        ram_best_len: usize,
        candidate_key_len: usize,
    ) -> Option<RestoreCostEstimate> {
        if candidate_key_len < 2 {
            return None;
        }
        let positions = candidate_key_len - 1;
        let snapshot_bytes = self.shape.bytes(positions).ok()? as u64;
        self.cost.estimate_restore_cost(
            total_prompt_tokens,
            ram_best_len,
            candidate_key_len,
            snapshot_bytes,
        )
    }

    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    pub(crate) fn into_disk(self) -> HostStoreDisk {
        self.disk
    }

    fn family(&self) -> StateFamily<'_, ()> {
        StateFamily::new(&self.shape, self.longest)
            .with_row_major_frames(self.row_major_frame_rows)
            .with_available(self.available)
    }

    /// Resolves already-persisted `PageChunk` dependencies for `key` and returns
    /// `(reused_objects, skip_prefix_rows)` so a streaming stepper only reads back dirty global
    /// rows `skip_prefix_rows..positions`.
    pub(crate) fn reusable_chunks_for(
        &self,
        key: &[u32],
    ) -> Result<
        (
            Vec<Option<crate::family::expert_bank::disk_store::Dependency>>,
            usize,
        ),
        EngError,
    > {
        if key.len() < 2 {
            return Ok((Vec::new(), 0));
        }
        let positions = key.len() - 1;
        let shape = self.family().layout(positions)?;
        if !shape
            .roles
            .iter()
            .any(|role| matches!(role, ObjectRole::PageChunk { .. }))
        {
            return Ok((Vec::new(), 0));
        }
        let reusable = self.disk.tier.cache.reusable_page_chunks(key);
        if reusable.is_empty() {
            return Ok((Vec::new(), 0));
        }
        let obj_bytes = shape.object_bytes();
        let mut reused = Vec::with_capacity(shape.roles.len());
        let mut min_dirty_pos = positions;
        let mut any_reused = false;
        for (idx, role) in shape.roles.iter().enumerate() {
            match *role {
                ObjectRole::PageChunk {
                    layer,
                    first_pos,
                    valid_rows,
                } => {
                    if let Some(dep) = reusable.get(&(layer, first_pos, valid_rows))
                        && dep.file_bytes == obj_bytes[idx]
                    {
                        reused.push(Some(dep.clone()));
                        any_reused = true;
                    } else {
                        min_dirty_pos = min_dirty_pos.min(first_pos as usize);
                        reused.push(None);
                    }
                }
                ObjectRole::FixedState { .. } | ObjectRole::Pages => {
                    reused.push(None);
                }
            }
        }
        if any_reused {
            Ok((reused, min_dirty_pos))
        } else {
            Ok((Vec::new(), 0))
        }
    }

    /// Enqueues a sparse incremental [`SlotBytes`] (with optional reused `PageChunk` dependencies)
    /// for non-blocking background persistence.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn spill_sparse_slot(
        &mut self,
        key: &[u32],
        kind: SaveKind,
        positions: usize,
        total_bytes: u64,
        slot: Rc<dyn SlotBytes>,
        reused_objects: Vec<Option<crate::family::expert_bank::disk_store::Dependency>>,
    ) -> bool {
        if self.disk.is_cassette_active() || key.len() < 2 || key.len() != positions + 1 {
            return false;
        }
        if positions < MIN_POSITIONS || positions > self.longest {
            return false;
        }
        let tenant_scope = self.active_tenant.as_deref();
        if self.disk.tier.has_scoped(key, tenant_scope) {
            return false;
        }
        let capture = match kind {
            SaveKind::Tip => Capture::Tip,
            SaveKind::Root | SaveKind::Periodic | SaveKind::Block => Capture::Periodic,
        };
        if self
            .disk
            .tier
            .would_throttle_spill(key, tenant_scope, capture, Reason::Watermark)
        {
            return false;
        }
        let offer = crate::family::kv_disk::Held {
            reason: Reason::Watermark,
            slot,
            key: key.to_vec(),
            tenant_scope: self.active_tenant.clone(),
            capture,
            positions,
            bytes: total_bytes,
            reused_objects,
        };
        if !self.disk.tier.enqueue(offer) {
            return false;
        }
        self.stats.spills += 1;
        self.max_enqueued_positions = Some(
            self.max_enqueued_positions
                .map_or(positions, |prev| prev.max(positions)),
        );
        self.pump_background(PUMP_EMIT_BYTES);
        let tenant_scope = self.active_tenant.as_deref();
        if self.disk.tier.cache.has_exact_in_scope(key, tenant_scope) {
            self.last_durable_positions = Some(
                self.last_durable_positions
                    .map_or(positions, |prev| prev.max(positions)),
            );
        }
        true
    }

    fn collect_eligible_candidates(
        &self,
        candidates: Vec<crate::family::kv_disk::Candidate>,
        below: &[u32],
        total_prompt_tokens: usize,
        ram_best_len: usize,
        piece: usize,
        tie_by_longest: bool,
    ) -> EligiblePromotionCandidates {
        let check_cost = cost_gate_enabled() && self.has_prefill_calibration();
        let mut skipped_longer = false;
        let mut skipped_by_cost = false;
        let mut eligible = Vec::new();
        for (idx, candidate) in candidates.into_iter().enumerate() {
            if candidate.key_len <= ram_best_len || candidate.key_len < 2 {
                break;
            }
            if piece > 1 && !candidate.key_len.is_multiple_of(piece) {
                skipped_longer = true;
                continue;
            }
            let positions = candidate.key_len - 1;
            if positions > self.longest {
                skipped_longer = true;
                continue;
            }
            if check_cost {
                let prompt_tokens = total_prompt_tokens.max(below.len());
                if let Some(cost) =
                    self.estimate_restore_cost(prompt_tokens, ram_best_len, candidate.key_len)
                {
                    #[cfg(test)]
                    push_cost_decision_for_test(prompt_tokens, candidate.key_len, cost);
                    if !cost.favors_restore() {
                        skipped_by_cost = true;
                        continue;
                    }
                    eligible.push((idx, candidate, Some(cost.total_restored_ms())));
                    continue;
                }
            }
            eligible.push((idx, candidate, None));
        }
        if check_cost {
            eligible.sort_by(|a, b| match (a.2, b.2) {
                (Some(ca), Some(cb)) => ca.total_cmp(&cb).then_with(|| {
                    if tie_by_longest {
                        b.1.key_len.cmp(&a.1.key_len)
                    } else {
                        a.0.cmp(&b.0)
                    }
                }),
                _ => a.0.cmp(&b.0),
            });
        }
        EligiblePromotionCandidates {
            eligible,
            skipped_longer,
            skipped_by_cost,
        }
    }

    fn record_restore_hit(
        &mut self,
        key_len: usize,
        stats: crate::family::kv_disk::ReadStats,
        elapsed_ms: f64,
        tried_longer: bool,
    ) {
        self.disk.tier.counters.restored += 1;
        self.disk.tier.hit = Some(crate::family::kv_disk::Hit {
            key_len,
            bytes: stats.bytes,
            ms: stats.ms,
        });
        self.last_tier = restore_tier(Some(&mut self.disk), key_len, None);
        self.stats.promotions += 1;
        if tried_longer {
            self.stats.shortened_promotions += 1;
        }
        self.record_restore_sample(stats.bytes, elapsed_ms);
    }

    /// Streams the best admissible `piece`-aligned checked disk checkpoint strictly longer
    /// than `ram_best_len` directly into `stepper`'s device KV rings. It avoids allocating a
    /// monolithic host `Vec<u8>` landing. It honors the shared F3d breakeven cost gate. It rolls
    /// back cleanly (`stepper.abort_streaming_restore()`) on any corrupt or unreadable object
    /// before trying shorter candidates.
    pub(crate) fn promote_streaming_for_prompt<S: crate::family::session::TokenStepper>(
        &mut self,
        stepper: &mut S,
        below: &[u32],
        total_prompt_tokens: usize,
        ram_best_len: usize,
        piece: usize,
    ) -> Option<usize> {
        self.last_tier = PrefixTier::default();
        if self.disk.is_cassette_active() {
            return None;
        }
        let candidates = self.disk.tier.cache.lookup_all(below);
        if candidates.is_empty() {
            return None;
        }
        let filtered = self.collect_eligible_candidates(
            candidates,
            below,
            total_prompt_tokens,
            ram_best_len,
            piece,
            false,
        );
        if filtered.eligible.is_empty() {
            if filtered.skipped_by_cost {
                self.stats.cost_skipped_promotions += 1;
            }
            self.last_tier = restore_tier(Some(&mut self.disk), 0, None);
            return None;
        }
        let mut tried_longer = filtered.skipped_longer;
        for (_, candidate, _) in filtered.eligible {
            let positions = candidate.key_len - 1;
            let Ok(slab_layout) = self.family().layout(positions) else {
                tried_longer = true;
                continue;
            };
            let began = Instant::now();
            let mut direct_stats = None;
            let direct_outcome = {
                let tier = &mut self.disk.tier;
                let mut reader = |targets: &mut [crate::family::kv_disk::SlabTarget<'_>]| {
                    let stats = tier.read_into_targets(&candidate, below, &slab_layout, targets)?;
                    direct_stats = Some(stats);
                    Ok(())
                };
                stepper.try_direct_streaming_restore(positions, &mut reader)
            };
            match direct_outcome {
                Ok(true) => {
                    if let Some(stats) = direct_stats {
                        let elapsed_ms = began.elapsed().as_secs_f64() * 1_000.0;
                        self.record_restore_hit(candidate.key_len, stats, elapsed_ms, tried_longer);
                        return Some(candidate.key_len);
                    }
                    stepper.abort_streaming_restore();
                    self.disk.tier.counters.missed += 1;
                    tried_longer = true;
                    continue;
                }
                Err(removed) => {
                    if removed {
                        self.stats.corrupt_rejects += 1;
                    }
                    tried_longer = true;
                    continue;
                }
                Ok(false) => {}
            }
            if stepper.begin_streaming_restore(positions).is_err() {
                stepper.abort_streaming_restore();
                tried_longer = true;
                continue;
            }
            let began = Instant::now();
            let read_res =
                self.disk
                    .tier
                    .read_into(&candidate, below, &slab_layout, &mut |slab, part| {
                        stepper.place_streaming_chunk(slab, part)
                    });
            match read_res {
                Ok(stats) => {
                    if stepper.finish_streaming_restore(positions).is_err() {
                        stepper.abort_streaming_restore();
                        self.disk.tier.counters.missed += 1;
                        tried_longer = true;
                        continue;
                    }
                    let elapsed_ms = began.elapsed().as_secs_f64() * 1_000.0;
                    self.record_restore_hit(candidate.key_len, stats, elapsed_ms, tried_longer);
                    return Some(candidate.key_len);
                }
                Err(removed) => {
                    stepper.abort_streaming_restore();
                    if removed {
                        self.stats.corrupt_rejects += 1;
                    }
                    tried_longer = true;
                }
            }
        }
        if filtered.skipped_by_cost {
            self.stats.cost_skipped_promotions += 1;
        }
        self.last_tier = restore_tier(Some(&mut self.disk), 0, None);
        None
    }

    /// Whether `key` is eligible to be spilled to disk (avoiding unnecessary GPU D2H exports
    /// for short prefixes or keys already queued/present on disk).
    pub(crate) fn would_spill(&self, key: &[u32]) -> bool {
        if self.disk.is_cassette_active() || key.len() < 2 {
            return false;
        }
        let positions = key.len() - 1;
        positions >= MIN_POSITIONS
            && positions <= self.longest
            && !self
                .disk
                .tier
                .has_scoped(key, self.active_tenant.as_deref())
    }

    /// Enqueues an eligible full [`StateSnapshot`] for zero-copy background persistence.
    pub(crate) fn spill_snapshot(
        &mut self,
        key: &[u32],
        kind: SaveKind,
        snapshot: StateSnapshot,
    ) -> bool {
        if self.disk.is_cassette_active() || key.len() < 2 {
            return false;
        }
        let positions = key.len() - 1;
        if positions < MIN_POSITIONS || positions > self.longest || snapshot.fed() != positions {
            return false;
        }
        let tenant_scope = self.active_tenant.as_deref();
        if self.disk.tier.has_scoped(key, tenant_scope) {
            return false;
        }
        let capture = match kind {
            SaveKind::Tip => Capture::Tip,
            SaveKind::Root | SaveKind::Periodic | SaveKind::Block => Capture::Periodic,
        };
        if self
            .disk
            .tier
            .would_throttle_spill(key, tenant_scope, capture, Reason::Watermark)
        {
            return false;
        }
        let offer = {
            let family = self.family();
            let Some(offer) = held_of(
                &family,
                key,
                kind,
                &snapshot,
                Reason::Watermark,
                tenant_scope,
            ) else {
                return false;
            };
            offer
        };
        if !self.disk.tier.enqueue(offer) {
            return false;
        }
        self.stats.spills += 1;
        self.max_enqueued_positions = Some(
            self.max_enqueued_positions
                .map_or(positions, |prev| prev.max(positions)),
        );
        self.pump_background(PUMP_EMIT_BYTES);
        let tenant_scope = self.active_tenant.as_deref();
        if self.disk.tier.cache.has_exact_in_scope(key, tenant_scope) {
            self.last_durable_positions = Some(
                self.last_durable_positions
                    .map_or(positions, |prev| prev.max(positions)),
            );
        }
        true
    }

    /// Packs a [`Kept`] snapshot according to this tier's [`SnapshotShape`]. Enqueues an eligible
    /// packed snapshot for background persistence.
    pub(crate) fn spill_if_eligible<P: PartialEq>(
        &mut self,
        _store: &PrefixStore<Kept, P>,
        key: &[u32],
        _path: P,
        kind: SaveKind,
        kept: &Kept,
    ) -> bool {
        if self.disk.is_cassette_active() || key.len() < 2 {
            return false;
        }
        let positions = key.len() - 1;
        if positions < MIN_POSITIONS || positions > self.longest || kept.rows != positions {
            return false;
        }
        if self.disk.tier.has(key) {
            return false;
        }
        let Ok(snapshot) = StateSnapshot::from_kept(self.shape.clone(), kept) else {
            return false;
        };
        self.spill_snapshot(key, kind, snapshot)
    }

    /// Promotes the longest checked full [`StateSnapshot`] from disk strictly longer
    /// than `ram_best_len` using [`HostStoreDisk::promote`] and [`StateFamily`].
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn promote_snapshot(
        &mut self,
        below: &[u32],
        ram_best_len: usize,
    ) -> Option<(usize, StateSnapshot)> {
        self.promote_snapshot_aligned(below, ram_best_len, 1)
    }

    /// Promotes the longest `piece`-aligned checked full [`StateSnapshot`] from disk
    /// strictly longer than `ram_best_len`. It skips off-lattice entries. Tight host RAM
    /// admission or corrupt manifests may reject a longer candidate. In that case, this
    /// method shortens cleanly.
    pub(crate) fn promote_snapshot_aligned(
        &mut self,
        below: &[u32],
        ram_best_len: usize,
        piece: usize,
    ) -> Option<(usize, StateSnapshot)> {
        self.promote_snapshot_for_prompt(below, below.len(), ram_best_len, piece)
    }

    /// Promotes the fastest admissible `piece`-aligned checked full [`StateSnapshot`] from disk
    /// strictly longer than `ram_best_len`. With calibrated prefill throughput and an enabled cost
    /// gate, it skips candidates whose `T_restore + T_delta_prefill` exceeds recomputation
    /// (`T_cold_prefill`). It leaves their valid manifests on disk.
    pub(crate) fn promote_snapshot_for_prompt(
        &mut self,
        below: &[u32],
        total_prompt_tokens: usize,
        ram_best_len: usize,
        piece: usize,
    ) -> Option<(usize, StateSnapshot)> {
        self.last_tier = PrefixTier::default();
        if self.disk.is_cassette_active() {
            return None;
        }
        self.disk.tier.hit = None;
        let candidates = self
            .disk
            .tier
            .cache
            .lookup_all_in_scope(below, self.active_tenant.as_deref());
        if candidates.is_empty() {
            return None;
        }
        // When cost estimates are available, prefer the candidate with the lowest total estimated
        // completion time (`T_restore + T_delta_prefill`), breaking ties by longest `key_len`.
        let filtered = self.collect_eligible_candidates(
            candidates,
            below,
            total_prompt_tokens,
            ram_best_len,
            piece,
            true,
        );
        if filtered.eligible.is_empty() {
            if filtered.skipped_by_cost {
                self.stats.cost_skipped_promotions += 1;
            }
            self.last_tier = restore_tier(Some(&mut self.disk), 0, None);
            return None;
        }
        let mut skipped_longer = filtered.skipped_longer;
        for (orig_idx, candidate, _) in filtered.eligible {
            if orig_idx > 0 {
                skipped_longer = true;
            }
            let mut family = StateFamily::<()>::new(&self.shape, self.longest)
                .with_row_major_frames(self.row_major_frame_rows)
                .with_available(self.available);
            let Ok(layout) = family.candidate_layout(&candidate) else {
                skipped_longer = true;
                continue;
            };
            let missed_before = self.disk.tier.counters.missed;
            let mut restored = None;
            self.disk
                .promote_candidate(&mut family, below, &candidate, layout, |snap| {
                    restored = Some(snap);
                    Ok(true)
                });
            let corrupt_delta = self.disk.tier.counters.missed.saturating_sub(missed_before);
            if corrupt_delta > 0 {
                self.stats.corrupt_rejects += corrupt_delta;
            }
            if let Some(snap) = restored {
                self.last_tier = restore_tier(Some(&mut self.disk), candidate.key_len, None);
                self.stats.promotions += 1;
                if skipped_longer {
                    self.stats.shortened_promotions += 1;
                }
                return Some((candidate.key_len, snap));
            }
            skipped_longer = true;
        }
        self.last_tier = restore_tier(Some(&mut self.disk), 0, None);
        None
    }

    /// Promotes the longest admissible [`Kept`] checkpoint from disk strictly longer
    /// than what `store` already holds. It evicts RAM entries, and after tight RAM admission
    /// declines a longer candidate, it shortens to an earlier saved checkpoint.
    pub(crate) fn promote_prefix_budgeted<P: PartialEq + Clone>(
        &mut self,
        store: &mut PrefixStore<Kept, P>,
        below: &[u32],
        total_prompt_tokens: usize,
        path: P,
        ram_budget: Option<u64>,
        admit: fn(usize) -> Result<(), EngError>,
    ) -> bool {
        self.last_tier = PrefixTier::default();
        self.disk.tier.hit = None;
        if self.disk.is_cassette_active() {
            return false;
        }
        let ram_best = store.longest_candidate_len(below, &path).unwrap_or(0);
        let candidates = self.disk.tier.cache.lookup_all(below);
        if candidates.is_empty() {
            return false;
        }
        let check_cost = cost_gate_enabled() && self.has_prefill_calibration();
        let prompt_tokens = total_prompt_tokens.max(below.len());
        let mut skipped_by_cost = false;
        let mut tried_longer = false;

        for candidate in candidates {
            if candidate.key_len <= ram_best || candidate.key_len < 2 {
                break;
            }
            if check_cost
                && let Some(cost) =
                    self.estimate_restore_cost(prompt_tokens, ram_best, candidate.key_len)
                && !cost.favors_restore()
            {
                skipped_by_cost = true;
                continue;
            }
            let positions = candidate.key_len - 1;
            let _ = self.plan;
            let Ok(bytes) = self.shape.bytes(positions) else {
                continue;
            };
            if !evict_store_until_room(store, bytes, ram_budget, admit) {
                tried_longer = true;
                continue;
            }
            let shape = self.shape.clone();
            let mut family = StateFamily::<()>::new(&shape, self.longest)
                .with_row_major_frames(self.row_major_frame_rows)
                .with_available(self.available);
            let Ok(slab_layout) = family.layout(positions) else {
                continue;
            };
            let Ok(mut landing) =
                family.begin_landing(&mut self.disk.tier, positions, &slab_layout)
            else {
                tried_longer = true;
                continue;
            };
            let began = Instant::now();
            let read_res =
                self.disk
                    .tier
                    .read_into_slice(&candidate, below, &slab_layout, &mut landing);
            let stats = match read_res {
                Ok(stats) => stats,
                Err(removed) => {
                    if removed {
                        self.stats.corrupt_rejects += 1;
                    }
                    continue;
                }
            };
            let Ok(snap) = family.finish_landing(landing, positions) else {
                self.disk.tier.counters.missed += 1;
                continue;
            };
            let Ok(kept) = snap.into_kept_with_lengths(&self.part_lengths) else {
                self.disk.tier.counters.missed += 1;
                continue;
            };
            let Some(&pending) = below[..candidate.key_len].last() else {
                continue;
            };
            let kind = match candidate.capture {
                Capture::Tip => SaveKind::Tip,
                Capture::Periodic => SaveKind::Periodic,
            };
            if matches!(
                store.save_loaded(
                    &below[..candidate.key_len],
                    pending,
                    path.clone(),
                    kind,
                    kept
                ),
                Ok(true)
            ) {
                let elapsed_ms = began.elapsed().as_secs_f64() * 1_000.0;
                self.record_restore_hit(candidate.key_len, stats, elapsed_ms, tried_longer);
                return true;
            }
        }
        if skipped_by_cost {
            self.stats.cost_skipped_promotions += 1;
        }
        self.last_tier = restore_tier(Some(&mut self.disk), 0, None);
        false
    }

    /// Pumps queued background disk writes up to `budget` bytes.
    pub(crate) fn pump_background(&mut self, budget: usize) {
        let shape = self.shape.clone();
        let family = StateFamily::<()>::new(&shape, self.longest)
            .with_row_major_frames(self.row_major_frame_rows)
            .with_available(self.available);
        self.disk.pump_with(&family, budget);
    }

    /// Completes any in-flight background spill before queuing the next sparse checkpoint so the
    /// previous slab's RAM is released and its `PageChunk` objects become immediately reusable.
    pub(crate) fn flush_pending_before_spill(&mut self, timeout: std::time::Duration) {
        if !self.pending() {
            return;
        }
        let started = Instant::now();
        while self.pending() && started.elapsed() < timeout {
            self.pump_background(crate::family::kv_disk::PUMP_IDLE_BYTES);
            if self.pending() {
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
        }
    }

    /// Advances pending background spill writes using the shared phase-aware adaptive byte budget.
    pub(crate) fn pump_background_phase(&mut self, phase: crate::family::kv_disk::PumpPhase) {
        let shape = self.shape.clone();
        let family = StateFamily::<()>::new(&shape, self.longest)
            .with_row_major_frames(self.row_major_frame_rows)
            .with_available(self.available);
        self.disk.pump_phase(&family, phase);
    }

    /// Configures single-session vs concurrent reader ring policy on the underlying disk tier.
    #[allow(dead_code, reason = "shared concurrency control for StepDiskTier")]
    pub(crate) fn set_single_session_mode(&mut self, single_session: bool) {
        self.disk.set_single_session_mode(single_session);
    }

    /// Attaches a shared physical storage budget coordinated with Honeycomb NVMe spill.
    #[allow(
        dead_code,
        reason = "shared Honeycomb disk coordination for StepDiskTier"
    )]
    pub(crate) fn attach_shared_budget(
        &mut self,
        budget: std::sync::Arc<crate::family::kv_disk::SharedDiskBudget>,
    ) {
        self.disk.attach_shared_budget(budget);
    }

    /// Ensures a shared physical storage budget is attached and binds `ledger` for automatic
    /// `LocalNvme` accounting across all engine families.
    pub(crate) fn ensure_shared_budget(
        &mut self,
    ) -> std::sync::Arc<crate::family::kv_disk::SharedDiskBudget> {
        self.disk.ensure_shared_budget()
    }

    /// Attaches `ledger` to the underlying disk store's [`SharedDiskBudget`].
    pub(crate) fn attach_resource_ledger(
        &mut self,
        ledger: &std::sync::Arc<crate::family::mem::resource_ledger::ResourceLedger>,
    ) {
        self.disk.attach_resource_ledger(ledger);
    }

    /// Whether any background disk write is still queued or running.
    pub(crate) fn pending(&self) -> bool {
        self.disk.pending()
    }

    /// Drains pending background writes on graceful shutdown and reports explicit durability.
    pub(crate) fn drain_pending(&mut self) -> DrainOutcome {
        self.drain_pending_with_bound(&|bytes, rate| {
            drain_bound(bytes, rate).max(std::time::Duration::from_secs(60))
        })
    }

    pub(crate) fn drain_pending_with_bound(
        &mut self,
        bound_of: &dyn Fn(u64, Option<f64>) -> std::time::Duration,
    ) -> DrainOutcome {
        let shape = self.shape.clone();
        let family = StateFamily::<()>::new(&shape, self.longest)
            .with_row_major_frames(self.row_major_frame_rows)
            .with_available(self.available);
        let failed_before = self.disk.tier.counters.failed;
        self.disk.tier.drain_pending_spills(
            &|positions| family.layout(positions),
            hurry_flag(),
            bound_of,
        );
        let pending = self.disk.pending();
        let failed_now = self.disk.tier.counters.failed;
        let failed_or_timed_out =
            pending || failed_now > failed_before || failed_now > self.failed_before_drain;
        self.failed_before_drain = failed_now;
        if !pending && !failed_or_timed_out && self.disk.tier.cache.entry_count() > 0 {
            if let Some(deepest) = self.max_enqueued_positions {
                self.last_durable_positions = Some(
                    self.last_durable_positions
                        .map_or(deepest, |prev| prev.max(deepest)),
                );
            } else {
                self.last_durable_positions = self.last_durable_positions.or(Some(MIN_POSITIONS));
            }
        }
        DrainOutcome {
            persisted: !pending && !failed_or_timed_out && self.disk.tier.cache.entry_count() > 0,
            pending,
            failed_or_timed_out,
            last_durable_positions: self.last_durable_positions,
        }
    }

    /// Checks that every indexed disk manifest still has its underlying content-addressed objects
    /// on disk, removing any stale manifests cleanly.
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "startup index consistency check exercised by tests and startup hooks"
        )
    )]
    pub(crate) fn verify_startup_index(&self) -> Result<IndexConsistencyReport, String> {
        self.disk.tier.cache.verify_index_consistency()
    }

    /// Whether the disk index holds an entry for `key`.
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "diagnostic query for disk tier tests")
    )]
    pub(crate) fn has_exact(&self, key: &[u32]) -> bool {
        self.disk.tier.cache.has_exact(key)
    }

    /// Number of valid manifests indexed on disk.
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "diagnostic query for disk tier tests")
    )]
    pub(crate) fn entry_count(&self) -> usize {
        self.disk.tier.cache.entry_count()
    }

    /// Snapshot of this tier's spill/promotion/corrupt-rejection counters.
    pub(crate) fn disk_stats(&self) -> StepDiskStats {
        self.stats
    }

    /// Most recent restore tier attribution (RAM vs disk hit, latency, miss/fail counts).
    pub(crate) fn last_tier(&self) -> PrefixTier {
        self.last_tier
    }

    /// Updates [`Self::last_tier`] after a RAM restore without disk use.
    pub(crate) fn note_ram_restore(&mut self, restored_len: usize) {
        self.disk.tier.hit = None;
        self.last_tier = restore_tier(Some(&mut self.disk), restored_len, None);
    }

    /// Binds active tenant/namespace scope on the backing [`HostStoreDisk`].
    pub(crate) fn set_tenant_scope(&mut self, scope: Option<&str>) {
        self.active_tenant = scope.filter(|s| !s.is_empty()).map(std::sync::Arc::from);
        self.disk.set_tenant_scope(scope);
    }

    /// Bypasses NVMe prefix lookup, catalog publication, and spills while a cassette is active.
    pub(crate) fn set_cassette_active(&mut self, active: bool) {
        self.disk.set_cassette_active(active);
    }
}

/// Plans and opens the raw [`HostStoreDisk`] for any family using the shared versioned
/// [`StateFamily`] contract (`step-state-v2`). Shared by single-session [`StepDiskTier`] and
/// multi-session [`super::pooled_host::PooledStepHost`] so persisted checkpoints carry identical
/// load identities across both execution modes.
#[allow(clippy::too_many_arguments)]
pub(crate) fn open_host_store_disk(
    label: &'static str,
    family_dir: &'static str,
    adapter: &'static str,
    backend_tag: &'static str,
    kv_cache: Option<&crate::family::kv_disk::KvCacheSettings>,
    prefix_reuse: bool,
    weights_hex: String,
    text_identity: &crate::tokenizer::TokenizerIdentity,
    shape: &SnapshotShape,
    position_encoding: &PositionEncoding,
    numeric_path: String,
    slots: usize,
    default_on: bool,
) -> Result<Option<HostStoreDisk>, EngError> {
    if !prefix_reuse {
        eprintln!("{label}: kv disk tier off: prefix reuse is off");
        return Ok(None);
    }
    let planned = if default_on {
        crate::family::kv_disk::plan_tier(kv_cache, family_dir, label)?
    } else {
        crate::family::kv_disk::plan_tier_explicit(kv_cache, family_dir, label)?
    };
    let Some((resolved, origin)) = planned else {
        return Ok(None);
    };
    Ok(open_host_store_disk_resolved(
        label,
        adapter,
        backend_tag,
        &resolved,
        origin,
        weights_hex,
        text_identity,
        shape,
        position_encoding,
        numeric_path,
        slots,
    ))
}

fn pinned_prefix_identity(
    weights_hex: String,
    text_identity: &crate::tokenizer::TokenizerIdentity,
) -> PrefixIdentity {
    PrefixIdentity::pinned(
        weights_hex,
        crate::weights::sha256_hex(&text_identity.tokenizer_json),
        crate::weights::sha256_hex(&text_identity.chat_template_jinja),
    )
}

#[cfg_attr(
    all(not(feature = "native-cuda"), not(test)),
    expect(dead_code, reason = "called by CUDA pooled-card starts and tests")
)]
pub(crate) struct CardReuseSelection {
    pub(crate) prefix_limits: StoreLimits,
    pub(crate) plain_reuse: Option<StoreLimits>,
    pub(crate) disk: Option<DiskPlan>,
}

/// Resolves pooled/single-session reuse limits and an opt-in GGUF [`DiskPlan`] for shared CUDA
/// card starts (`family/step/loop_step/serve.rs`), keeping persistent disk storage gated on both
/// `prefix_reuse` and pooled-session execution.
#[cfg_attr(
    all(not(feature = "native-cuda"), not(test)),
    expect(dead_code, reason = "called by CUDA pooled-card starts and tests")
)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn select_explicit_gguf_card_reuse(
    label: &str,
    family_dir: &'static str,
    kv_cache: Option<&crate::family::kv_disk::KvCacheSettings>,
    prefix_reuse: bool,
    pooled: bool,
    gguf_path: &std::path::Path,
    max_header_bytes: u64,
    text_identity: &crate::tokenizer::TokenizerIdentity,
) -> Result<CardReuseSelection, EngError> {
    let prefix_limits = if prefix_reuse {
        crate::family::session::POOLED_PREFIX_LIMITS
    } else {
        StoreLimits::NONE
    };
    let plain_reuse = prefix_reuse.then_some(crate::family::executor::KEPT_LIMITS);
    let disk = if !prefix_reuse {
        if kv_cache.is_some() {
            eprintln!("{label}: kv disk tier off: prefix_reuse is disabled");
        }
        None
    } else if !pooled {
        if kv_cache.is_some() {
            eprintln!(
                "{label}: kv disk tier off: the single-session card step keeps its prompt states in host memory only"
            );
        }
        None
    } else if let Some((resolved, origin)) =
        crate::family::kv_disk::plan_tier_explicit(kv_cache, family_dir, label)?
    {
        let header = crate::weights::shared_identity_header(gguf_path, max_header_bytes)?;
        let weights_hex = gguf_weights_hex(label, gguf_path, &header)?;
        Some(DiskPlan {
            resolved,
            origin,
            identity: pinned_prefix_identity(weights_hex, text_identity),
        })
    } else {
        None
    };
    Ok(CardReuseSelection {
        prefix_limits,
        plain_reuse,
        disk,
    })
}

/// The disk identity samples every tensor. Compute it only after admitting persistence.
#[cfg_attr(
    all(not(feature = "native-cuda"), not(test)),
    expect(dead_code, reason = "called by CUDA card starts and tests")
)]
fn gguf_weights_hex(
    label: &str,
    gguf_path: &std::path::Path,
    header: &crate::weights::GgufHeader,
) -> Result<String, EngError> {
    let digest = crate::weights::gguf_identity_digest(header, gguf_path, None)
        .map_err(|error| EngError::Checkpoint(format!("{label} prefix identity: {error}")))?;
    Ok(crate::weights::sha256_hex(&digest))
}

/// Opens a [`HostStoreDisk`] directly from an already-resolved [`crate::family::kv_disk::Resolved`]
/// directory and quota (for callers that share a partitioned physical storage budget with
/// Honeycomb NVMe spill).
#[allow(clippy::too_many_arguments)]
pub(crate) fn open_host_store_disk_resolved(
    label: &'static str,
    adapter: &'static str,
    backend_tag: &'static str,
    resolved: &crate::family::kv_disk::Resolved,
    origin: &str,
    weights_hex: String,
    text_identity: &crate::tokenizer::TokenizerIdentity,
    shape: &SnapshotShape,
    position_encoding: &PositionEncoding,
    numeric_path: String,
    slots: usize,
) -> Option<HostStoreDisk> {
    let identity = pinned_prefix_identity(weights_hex, text_identity);
    let contract = family_contract(adapter, backend_tag, shape, position_encoding, "chat");
    let load = load_identity(&identity, shape, contract, numeric_path);
    HostStoreDisk::open(label, resolved, origin, &load, slots.max(1))
}

/// Resolves the GGUF checkpoint identity digest once and opens [`HostStoreDisk`] against an
/// already-resolved [`crate::family::kv_disk::Resolved`] tier directory and quota.
#[cfg(any(feature = "native-cuda", test))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn open_gguf_host_store_disk_resolved(
    label: &'static str,
    adapter: &'static str,
    resolved: &crate::family::kv_disk::Resolved,
    origin: &str,
    gguf_path: &std::path::Path,
    header: &crate::weights::GgufHeader,
    text_identity: &crate::tokenizer::TokenizerIdentity,
    shape: &SnapshotShape,
    position_encoding: &PositionEncoding,
    numeric_path: String,
    slots: usize,
) -> Result<Option<HostStoreDisk>, EngError> {
    let weights_hex = gguf_weights_hex(label, gguf_path, header)?;
    Ok(open_host_store_disk_resolved(
        label,
        adapter,
        "cuda.single-card",
        resolved,
        origin,
        weights_hex,
        text_identity,
        shape,
        position_encoding,
        numeric_path,
        slots,
    ))
}

/// Plans and opens an opt-in [`HostStoreDisk`] for any GGUF-backed CUDA family using the shared
/// `step-state-v2` load identity. Requires an explicit `kv_cache` configuration or environment
/// opt-in (`FIFI_KV_CACHE=1` / `FIFI_KV_CACHE_DIR`). Enabling in-memory `prefix_reuse` alone never
/// opens a default cache directory or writes conversation-derived state to disk.
#[cfg(any(feature = "native-cuda", test))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn open_gguf_host_store_disk(
    label: &'static str,
    family_dir: &'static str,
    adapter: &'static str,
    kv_cache: Option<&crate::family::kv_disk::KvCacheSettings>,
    prefix_reuse: bool,
    gguf_path: &std::path::Path,
    header: &crate::weights::GgufHeader,
    text_identity: &crate::tokenizer::TokenizerIdentity,
    shape: &SnapshotShape,
    position_encoding: &PositionEncoding,
    numeric_path: String,
    slots: usize,
) -> Result<Option<HostStoreDisk>, EngError> {
    if !prefix_reuse {
        eprintln!("{label}: kv disk tier off: prefix reuse is off");
        return Ok(None);
    }
    let Some((resolved, origin)) =
        crate::family::kv_disk::plan_tier_explicit(kv_cache, family_dir, label)?
    else {
        return Ok(None);
    };
    open_gguf_host_store_disk_resolved(
        label,
        adapter,
        &resolved,
        origin,
        gguf_path,
        header,
        text_identity,
        shape,
        position_encoding,
        numeric_path,
        slots,
    )
}

/// Arbitrates between active Honeycomb direct session parking, explicit persistent disk flags,
/// `--kv-cache` configuration, and `device_only_kv`. Fails loudly on conflicts between explicit
/// legacy persistence (`disk_env_var=1`) and Honeycomb direct parking. Logs clearly for transient
/// Honeycomb parking that supersedes `--kv-cache` persistence.
pub(crate) fn resolve_kv_disk_policy(
    label: &str,
    disk_env_var: &str,
    direct_park_on: bool,
    kv_disk_env: bool,
    device_only_kv: bool,
    kv_cache: Option<&crate::family::kv_disk::KvCacheSettings>,
) -> Result<Option<crate::family::kv_disk::KvCacheSettings>, EngError> {
    if direct_park_on && kv_disk_env {
        return Err(EngError::Checkpoint(format!(
            "{label}: {disk_env_var}=1 conflicts with Honeycomb direct session parking (set FIFI_HONEYCOMB_SESSION_PARK=0 to force legacy kv_disk)"
        )));
    }
    if direct_park_on {
        if let Some(kv) = kv_cache {
            eprintln!(
                "{label}: transient Honeycomb direct parking supersedes persistent kv_disk tier (nvme={})",
                kv.dir
                    .as_ref()
                    .map_or_else(|| "<default>".to_owned(), |dir| dir.display().to_string())
            );
        }
        return Ok(None);
    }
    if device_only_kv {
        return Ok(None);
    }
    if let Some(kv) = kv_cache {
        Ok(Some(kv.clone()))
    } else if kv_disk_env {
        Ok(Some(crate::family::kv_disk::KvCacheSettings {
            enabled: Some(true),
            dir: None,
            quota_bytes: None,
        }))
    } else {
        Ok(None)
    }
}

/// Plans and opens a portable [`StepDiskTier`] for any single-session family using the shared
/// versioned [`StateFamily`] contract (`step-state-v2`). With `default_on` set to false, the tier
/// activates only for an explicitly configured `kv_cache` (or environment opt-in).
#[allow(clippy::too_many_arguments)]
pub(crate) fn open_serial_disk_tier(
    label: &'static str,
    family_dir: &'static str,
    adapter: &'static str,
    backend_tag: &'static str,
    kv_cache: Option<&crate::family::kv_disk::KvCacheSettings>,
    prefix_reuse: bool,
    weights_hex: String,
    text_identity: &crate::tokenizer::TokenizerIdentity,
    shape: &SnapshotShape,
    longest: usize,
    position_encoding: &PositionEncoding,
    piece: usize,
    numeric_path: String,
    default_on: bool,
) -> Result<Option<StepDiskTier>, EngError> {
    let Some(disk) = open_host_store_disk(
        label,
        family_dir,
        adapter,
        backend_tag,
        kv_cache,
        prefix_reuse,
        weights_hex,
        text_identity,
        shape,
        position_encoding,
        numeric_path,
        4,
        default_on,
    )?
    else {
        return Ok(None);
    };
    let plan = CheckpointPlan::new(piece.max(1), 2, shape.has_recurrent(), None, 1)?;
    Ok(Some(StepDiskTier::with_shape(
        disk,
        shape.clone(),
        longest,
        plan,
        Vec::new(),
    )))
}

/// Plans and opens a [`StepDiskTier`] using row-major incremental `PageChunk` framing
/// (`entry_layout_framed_row_major`). Embeds `row_major; frame_rows={frame_rows}` into the load
/// identity's `layout` so framed native snapshots never collide with unframed or F32 entries.
#[allow(
    dead_code,
    clippy::too_many_arguments,
    reason = "used by Inkling Metal framed PageChunk persistence and tests"
)]
pub(crate) fn open_serial_disk_tier_framed_row_major(
    label: &'static str,
    family_dir: &'static str,
    adapter: &'static str,
    backend_tag: &'static str,
    kv_cache: Option<&crate::family::kv_disk::KvCacheSettings>,
    prefix_reuse: bool,
    weights_hex: String,
    text_identity: &crate::tokenizer::TokenizerIdentity,
    shape: &SnapshotShape,
    longest: usize,
    position_encoding: &PositionEncoding,
    piece: usize,
    numeric_path: String,
    frame_rows: usize,
    default_on: bool,
) -> Result<Option<StepDiskTier>, EngError> {
    if !prefix_reuse {
        eprintln!("{label}: kv disk tier off: prefix reuse is off");
        return Ok(None);
    }
    let planned = if default_on {
        crate::family::kv_disk::plan_tier(kv_cache, family_dir, label)?
    } else {
        crate::family::kv_disk::plan_tier_explicit(kv_cache, family_dir, label)?
    };
    let Some((resolved, origin)) = planned else {
        return Ok(None);
    };
    let identity = PrefixIdentity::pinned(
        weights_hex,
        crate::weights::sha256_hex(&text_identity.tokenizer_json),
        crate::weights::sha256_hex(&text_identity.chat_template_jinja),
    );
    let contract = family_contract(adapter, backend_tag, shape, position_encoding, "chat");
    let mut load = load_identity(&identity, shape, contract, numeric_path);
    load.layout = format!("{}; row_major; frame_rows={frame_rows}", load.layout);
    let Some(disk) = HostStoreDisk::open(label, &resolved, origin, &load, 4) else {
        return Ok(None);
    };
    let plan = CheckpointPlan::new(piece.max(1), 2, shape.has_recurrent(), None, 1)?;
    Ok(Some(
        StepDiskTier::with_shape(disk, shape.clone(), longest, plan, Vec::new())
            .with_row_major_frames(frame_rows),
    ))
}

/// Hard default bound on simultaneously incomplete rows buffered in host memory during concurrent
/// streaming restore. With `<= 4` concurrent readers, at most 1–2 rows per reader are split across
/// chunk boundaries simultaneously. Capping pending fragments guarantees bounded host RAM even
/// under adversarial or heavily fragmented chunk schedules.
#[cfg_attr(
    not(any(
        test,
        all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
    )),
    allow(
        dead_code,
        reason = "shared streaming slab constant used by native Metal disk restore and tests"
    )
)]
pub(crate) const STREAMING_MAX_PENDING_ROWS: usize = 64;

/// Hard default bound (256 KiB) on total host bytes buffered across incomplete rows during
/// concurrent streaming restore.
#[cfg_attr(
    not(any(
        test,
        all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
    )),
    allow(
        dead_code,
        reason = "shared streaming slab constant used by native Metal disk restore and tests"
    )
)]
pub(crate) const STREAMING_MAX_PENDING_BYTES: usize = 256 << 10;

/// Contiguous byte span of one row-major KV plane inside a canonical `StateSnapshot` slab.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct RowPlaneSpan {
    pub(crate) slab_start: usize,
    pub(crate) slab_end: usize,
    pub(crate) visit_slot: usize,
    pub(crate) is_value: bool,
    pub(crate) first_logical_pos: usize,
    pub(crate) row_bytes: usize,
}

#[cfg_attr(
    not(any(
        test,
        all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
    )),
    allow(
        dead_code,
        reason = "shared streaming slab fragment buffer used by native Metal disk restore and tests"
    )
)]
struct PartialRowBuffer {
    data: Vec<u8>,
    filled: usize,
}

/// Shared, backend-agnostic streaming reassembler for row-major canonical `StateSnapshot` slabs
/// delivered by concurrent storage readers.
///
/// Guarantees:
/// - Independent fragment reconstruction per `(plane, row)` across arbitrary chunk boundaries
///   (including non-power-of-two quantized row strides such as Int8 `1088 B/row`).
/// - Arbitrary out-of-order completion (tail fragments may arrive before head fragments).
/// - Strict detection of out-of-bounds, duplicate, overlapping, or missing byte ranges across the
///   entire canonical slab `[0..total_bytes)` via merged interval tracking.
/// - Bounded pending-fragment host memory (`max_pending_rows`, `max_pending_bytes`).
/// - Zero-copy bulk emission for aligned full rows (>99.9% of payload) directly to the caller's
///   device ring sink.
#[cfg_attr(
    not(any(
        test,
        all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
    )),
    allow(
        dead_code,
        reason = "shared streaming slab reassembler used by native Metal disk restore and tests"
    )
)]
pub(crate) struct RowStreamingReassembler {
    positions: usize,
    total_bytes: usize,
    fixed_bytes: usize,
    fixed_buf: Vec<u8>,
    planes: Vec<RowPlaneSpan>,
    /// Disjoint merged `[start, end)` intervals of bytes received across `[0..total_bytes)`.
    covered: std::collections::BTreeMap<usize, usize>,
    /// In-flight split rows keyed by `(plane_idx, row_idx)`.
    pending_rows: std::collections::BTreeMap<(usize, usize), PartialRowBuffer>,
    pending_bytes: usize,
    max_pending_rows: usize,
    max_pending_bytes: usize,
}

/// Plans the canonical byte layout of a row-major [`SnapshotShape`] slab at `positions`,
/// returning `(total_bytes, fixed_bytes, plane_spans)`.
///
/// Fails closed for any visit carrying a pooled QSA indexer plane, because row-major slab streaming
/// does not cover `IndexKeys`.
pub(crate) fn plan_snapshot_slab(
    shape: &SnapshotShape,
    positions: usize,
) -> Result<(usize, usize, Vec<RowPlaneSpan>), EngError> {
    if shape.visits.iter().any(|v| v.indexer.is_some()) {
        return Err(EngError::BadRequest(
            "row-major slab persistence does not support QSA indexer planes".into(),
        ));
    }
    let total_bytes = shape.bytes(positions)?;
    let fixed_bytes = shape
        .ring
        .unwrap_or(0)
        .checked_add(shape.record.unwrap_or(0))
        .and_then(|n| n.checked_add(shape.extra_fixed.unwrap_or(0)))
        .ok_or_else(|| EngError::MemoryPlan("snapshot slab fixed size overflows".into()))?;
    let mut slab = fixed_bytes;
    let mut planes = Vec::with_capacity(shape.visits.len() * 2);
    for (slot, vshape) in shape.visits.iter().enumerate() {
        let range = vshape.stored_range(positions);
        let rows = range.end.saturating_sub(range.start);
        let k_row_bytes = usize::try_from(vshape.k_format.plane_position_bytes(vshape.row_shape)?)
            .map_err(|_| EngError::MemoryPlan("snapshot slab K row overflows".into()))?;
        let k_plane_bytes = rows
            .checked_mul(k_row_bytes)
            .ok_or_else(|| EngError::MemoryPlan("snapshot slab K plane overflows".into()))?;
        if k_plane_bytes > 0 {
            planes.push(RowPlaneSpan {
                slab_start: slab,
                slab_end: slab + k_plane_bytes,
                visit_slot: slot,
                is_value: false,
                first_logical_pos: range.start,
                row_bytes: k_row_bytes,
            });
            slab += k_plane_bytes;
        }
        if let Some(v_fmt) = vshape.v_format {
            let v_row_bytes = usize::try_from(v_fmt.plane_position_bytes(vshape.row_shape)?)
                .map_err(|_| EngError::MemoryPlan("snapshot slab V row overflows".into()))?;
            let v_plane_bytes = rows
                .checked_mul(v_row_bytes)
                .ok_or_else(|| EngError::MemoryPlan("snapshot slab V plane overflows".into()))?;
            if v_plane_bytes > 0 {
                planes.push(RowPlaneSpan {
                    slab_start: slab,
                    slab_end: slab + v_plane_bytes,
                    visit_slot: slot,
                    is_value: true,
                    first_logical_pos: range.start,
                    row_bytes: v_row_bytes,
                });
                slab += v_plane_bytes;
            }
        }
    }
    if slab != total_bytes {
        return Err(EngError::Checkpoint(format!(
            "snapshot slab plan {slab} B != shape {total_bytes} B"
        )));
    }
    Ok((total_bytes, fixed_bytes, planes))
}

/// Pushes one or two disjoint `(slab_offset, &mut [u8])` destination slices into a unified-memory
/// Metal linear buffer or modulo-`physical_rows` ring buffer. Those slices cover a canonical plane
/// of `rows` rows of `row_bytes` bytes at `slab_start`, with logical start `first_logical_pos`.
#[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn push_metal_plane_targets<'a>(
    targets: &mut Vec<crate::family::kv_disk::SlabTarget<'a>>,
    buf: &'a mut crate::kernels::metal::DeviceBuffer,
    physical_rows: usize,
    is_ring: bool,
    slab_start: usize,
    first_logical_pos: usize,
    rows: usize,
    row_bytes: usize,
) -> Result<(), EngError> {
    if rows == 0 {
        return Ok(());
    }
    let plane_len = rows
        .checked_mul(row_bytes)
        .ok_or_else(|| EngError::MemoryPlan("metal direct restore plane bytes overflow".into()))?;
    if !is_ring {
        let off = first_logical_pos
            .checked_mul(row_bytes)
            .ok_or_else(|| EngError::MemoryPlan("metal direct restore offset overflow".into()))?;
        targets.push((slab_start, buf.range_bytes_mut(off, plane_len)?));
        return Ok(());
    }
    if physical_rows == 0 || rows > physical_rows {
        return Err(EngError::BadRequest(format!(
            "metal direct restore: rows {rows} exceeds ring capacity {physical_rows}"
        )));
    }
    let start_cell = first_logical_pos % physical_rows;
    let first_run = rows.min(physical_rows - start_cell);
    let rem = rows - first_run;
    let first_bytes = first_run * row_bytes;
    if rem == 0 {
        targets.push((
            slab_start,
            buf.range_bytes_mut(start_cell * row_bytes, first_bytes)?,
        ));
    } else {
        let ring_bytes = physical_rows
            .checked_mul(row_bytes)
            .ok_or_else(|| EngError::MemoryPlan("metal direct restore ring overflow".into()))?;
        let full = buf.range_bytes_mut(0, ring_bytes)?;
        let (head, tail) = full.split_at_mut(start_cell * row_bytes);
        targets.push((slab_start, &mut tail[..first_bytes]));
        targets.push((slab_start + first_bytes, &mut head[..rem * row_bytes]));
    }
    Ok(())
}

/// Direct unified-memory Metal ring target: `(k_buf, v_buf, capacity_rows, row_bytes)`.
#[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
pub(crate) type MetalRingTarget<'a> = (
    &'a mut crate::kernels::metal::DeviceBuffer,
    &'a mut crate::kernels::metal::DeviceBuffer,
    usize,
    usize,
);

/// Reads canonical row-major K/V planes and leading fixed bytes directly into unified-memory Metal
/// ring buffers via disjoint `(slab_offset, &mut [u8])` slices. Returns `Ok(Some(fixed))` on
/// success, `Ok(None)` to fall back to chunked streaming, or `Err(removed)` on `read` failure.
#[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
pub(crate) fn direct_restore_metal_rings(
    rings: Vec<MetalRingTarget<'_>>,
    shape: &SnapshotShape,
    positions: usize,
    read: &mut dyn FnMut(
        &mut [crate::family::kv_disk::SlabTarget<'_>],
    ) -> std::result::Result<(), bool>,
) -> std::result::Result<Option<Vec<u8>>, bool> {
    if shape.extra_fixed.is_some()
        || shape.record.is_some_and(|n| n > 0)
        || shape.visits.iter().any(|v| v.indexer.is_some())
    {
        return Ok(None);
    }
    let Ok((total_bytes, fixed_bytes, planes)) = plan_snapshot_slab(shape, positions) else {
        return Ok(None);
    };
    if fixed_bytes != shape.ring.unwrap_or(0)
        || rings.is_empty()
        || rings.len() != shape.visits.len()
    {
        return Ok(None);
    }
    let mut by_slot = vec![(None, None); rings.len()];
    for span in planes {
        let Some(entry) = by_slot.get_mut(span.visit_slot) else {
            return Ok(None);
        };
        if span.is_value {
            if entry.1.replace(span).is_some() {
                return Ok(None);
            }
        } else if entry.0.replace(span).is_some() {
            return Ok(None);
        }
    }
    let Ok(mut fixed_buf) =
        crate::family::kv_disk::alloc_zeroed_bytes("direct metal ring fixed state", fixed_bytes)
    else {
        return Ok(None);
    };
    let mut targets: Vec<crate::family::kv_disk::SlabTarget<'_>> =
        Vec::with_capacity(1 + rings.len() * 4);
    if fixed_bytes > 0 {
        targets.push((0, fixed_buf.as_mut_slice()));
    }
    let mut covered = fixed_bytes;
    for ((k_buf, v_buf, capacity, row_bytes), (k_span, v_span)) in rings.into_iter().zip(by_slot) {
        for (buf, span_opt) in [(k_buf, k_span), (v_buf, v_span)] {
            let Some(span) = span_opt else {
                continue;
            };
            let plane_len = span.slab_end.saturating_sub(span.slab_start);
            if row_bytes == 0 || span.row_bytes != row_bytes || !plane_len.is_multiple_of(row_bytes)
            {
                return Ok(None);
            }
            let rows = plane_len / row_bytes;
            if push_metal_plane_targets(
                &mut targets,
                buf,
                capacity,
                true,
                span.slab_start,
                span.first_logical_pos,
                rows,
                row_bytes,
            )
            .is_err()
            {
                return Ok(None);
            }
            covered = covered.saturating_add(plane_len);
        }
    }
    if covered != total_bytes {
        return Ok(None);
    }
    read(&mut targets)?;
    Ok(Some(fixed_buf))
}

/// Packs `fixed_bytes` followed by each visit's native row-major K and optional V plane into one
/// canonical [`StateSnapshot`] without F32 expansion.
#[cfg_attr(
    not(any(
        test,
        all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"),
        all(feature = "native-cuda", target_os = "linux")
    )),
    allow(
        dead_code,
        reason = "shared canonical slab helper used by native device snapshot persistence and tests"
    )
)]
pub(crate) fn pack_snapshot_planes(
    shape: &SnapshotShape,
    positions: usize,
    fixed_bytes: Vec<u8>,
    mut read_visit: impl FnMut(
        usize,
        usize,
        usize,
        &mut [u8],
        Option<&mut [u8]>,
    ) -> Result<(), EngError>,
) -> Result<StateSnapshot, EngError> {
    let (total_bytes, expected_fixed, _planes) = plan_snapshot_slab(shape, positions)?;
    if fixed_bytes.len() != expected_fixed {
        return Err(EngError::Checkpoint(format!(
            "snapshot pack fixed prefix {} B != expected {expected_fixed} B",
            fixed_bytes.len()
        )));
    }
    if total_bytes == expected_fixed {
        return StateSnapshot::from_parts(shape.clone(), positions, fixed_bytes);
    }
    let mut buf = crate::alloc_zeroed_bytes("snapshot pack", total_bytes)?;
    buf[..expected_fixed].copy_from_slice(&fixed_bytes);
    drop(fixed_bytes);
    let mut cursor = expected_fixed;
    for (slot, vshape) in shape.visits.iter().enumerate() {
        let range = vshape.stored_range(positions);
        let rows = range.end.saturating_sub(range.start);
        if rows == 0 {
            continue;
        }
        let k_bytes = rows
            * usize::try_from(vshape.k_format.plane_position_bytes(vshape.row_shape)?)
                .map_err(|_| EngError::MemoryPlan("snapshot pack K row overflows".into()))?;
        let v_bytes = match vshape.v_format {
            Some(vf) => {
                rows * usize::try_from(vf.plane_position_bytes(vshape.row_shape)?)
                    .map_err(|_| EngError::MemoryPlan("snapshot pack V row overflows".into()))?
            }
            None => 0,
        };
        let end = cursor
            .checked_add(k_bytes)
            .and_then(|n| n.checked_add(v_bytes))
            .filter(|&end| end <= buf.len())
            .ok_or_else(|| {
                EngError::Checkpoint("snapshot pack plane overflows planned slab".into())
            })?;
        let (k_slice, v_tail) = buf[cursor..end].split_at_mut(k_bytes);
        let v_opt = (v_bytes > 0).then_some(v_tail);
        read_visit(slot, range.start, rows, k_slice, v_opt)?;
        cursor = end;
    }
    if cursor != total_bytes {
        return Err(EngError::Checkpoint(format!(
            "snapshot pack wrote {cursor} B != expected {total_bytes} B"
        )));
    }
    StateSnapshot::from_parts(shape.clone(), positions, buf)
}

/// Checks `data` against `shape` at `positions`, writes each visit's K and optional V plane in
/// place through `write_plane`, and returns the leading fixed-state slice.
#[cfg_attr(
    not(any(
        test,
        all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"),
        all(feature = "native-cuda", target_os = "linux")
    )),
    allow(
        dead_code,
        reason = "shared canonical slab helper used by native device snapshot restore and tests"
    )
)]
pub(crate) fn unpack_snapshot_planes<'a>(
    shape: &SnapshotShape,
    positions: usize,
    data: &'a [u8],
    mut write_plane: impl FnMut(usize, usize, usize, bool, &[u8]) -> Result<(), EngError>,
) -> Result<&'a [u8], EngError> {
    let (total_bytes, fixed_bytes, planes) = plan_snapshot_slab(shape, positions)?;
    if data.len() != total_bytes {
        return Err(EngError::Checkpoint(format!(
            "snapshot restore buffer {} B != expected {total_bytes} B",
            data.len()
        )));
    }
    for span in planes {
        let rows = (span.slab_end - span.slab_start) / span.row_bytes;
        write_plane(
            span.visit_slot,
            span.first_logical_pos,
            rows,
            span.is_value,
            &data[span.slab_start..span.slab_end],
        )?;
    }
    Ok(&data[..fixed_bytes])
}

/// Exported sparse slot payload: `(positions, total_canonical_bytes, sparse_slot)`.
pub(crate) type SparseSlotParts = (usize, u64, Rc<dyn SlotBytes>);

/// Builds a sparse [`crate::family::kv_disk::SparseCanonicalSlot`] carrying fixed bytes, full
/// active sliding-window planes, and only the dirty tail `skip_prefix_rows..positions` for
/// full-attention visits at their exact canonical slab offsets.
#[cfg_attr(
    not(any(
        test,
        all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"),
        all(feature = "native-cuda", target_os = "linux")
    )),
    allow(
        dead_code,
        reason = "shared sparse slab helper used by native Metal/CUDA disk spill and tests"
    )
)]
pub(crate) fn export_sparse_snapshot_slot(
    shape: &SnapshotShape,
    positions: usize,
    skip_prefix_rows: usize,
    fixed_bytes: Vec<u8>,
    mut read_visit: impl FnMut(
        usize,
        usize,
        usize,
        &mut [u8],
        Option<&mut [u8]>,
    ) -> Result<(), EngError>,
) -> Result<SparseSlotParts, EngError> {
    let (total_bytes, expected_fixed, _planes) = plan_snapshot_slab(shape, positions)?;
    if fixed_bytes.len() != expected_fixed {
        return Err(EngError::Checkpoint(format!(
            "sparse export fixed prefix {} B != expected {expected_fixed} B",
            fixed_bytes.len()
        )));
    }
    let mut segments: Vec<(usize, Vec<u8>)> = Vec::with_capacity(1 + shape.visits.len() * 2);
    if !fixed_bytes.is_empty() {
        segments.push((0, fixed_bytes));
    }
    let mut slab = expected_fixed;
    for (slot, vshape) in shape.visits.iter().enumerate() {
        let range = vshape.stored_range(positions);
        let rows = range.end.saturating_sub(range.start);
        let k_row_bytes = usize::try_from(vshape.k_format.plane_position_bytes(vshape.row_shape)?)
            .map_err(|_| EngError::MemoryPlan("sparse export K row overflows".into()))?;
        let k_plane_bytes = rows
            .checked_mul(k_row_bytes)
            .ok_or_else(|| EngError::MemoryPlan("sparse export K plane overflows".into()))?;
        let k_slab = slab;
        slab = k_slab
            .checked_add(k_plane_bytes)
            .ok_or_else(|| EngError::MemoryPlan("sparse export slab overflows".into()))?;
        let v_info = match vshape.v_format {
            Some(vf) => {
                let v_row_bytes = usize::try_from(vf.plane_position_bytes(vshape.row_shape)?)
                    .map_err(|_| EngError::MemoryPlan("sparse export V row overflows".into()))?;
                let v_plane_bytes = rows.checked_mul(v_row_bytes).ok_or_else(|| {
                    EngError::MemoryPlan("sparse export V plane overflows".into())
                })?;
                let v_slab = slab;
                slab = v_slab
                    .checked_add(v_plane_bytes)
                    .ok_or_else(|| EngError::MemoryPlan("sparse export slab overflows".into()))?;
                Some((v_slab, v_row_bytes))
            }
            None => None,
        };
        if rows == 0 {
            continue;
        }
        let (read_start, read_rows, skip_rows) = if vshape.window.is_none() {
            let clamped = skip_prefix_rows.min(rows);
            (range.start + clamped, rows - clamped, clamped)
        } else {
            (range.start, rows, 0usize)
        };
        if read_rows == 0 {
            continue;
        }
        let mut k_seg = crate::family::kv_disk::alloc_zeroed_bytes(
            "sparse export K segment",
            read_rows * k_row_bytes,
        )?;
        let mut v_seg = match v_info {
            Some((_, rb)) => Some(crate::family::kv_disk::alloc_zeroed_bytes(
                "sparse export V segment",
                read_rows * rb,
            )?),
            None => None,
        };
        read_visit(
            slot,
            read_start,
            read_rows,
            &mut k_seg,
            v_seg.as_deref_mut(),
        )?;
        segments.push((k_slab + skip_rows * k_row_bytes, k_seg));
        if let (Some((v_slab, v_row_bytes)), Some(v_bytes)) = (v_info, v_seg) {
            segments.push((v_slab + skip_rows * v_row_bytes, v_bytes));
        }
    }
    if slab != total_bytes {
        return Err(EngError::Checkpoint(format!(
            "sparse export slab {slab} B != expected {total_bytes} B"
        )));
    }
    let slot = crate::family::kv_disk::SparseCanonicalSlot::new(segments)?;
    Ok((positions, total_bytes as u64, Rc::new(slot)))
}

#[cfg_attr(
    not(any(
        test,
        all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"),
        all(feature = "native-cuda", target_os = "linux")
    )),
    allow(
        dead_code,
        reason = "shared streaming slab reassembler methods used by native Metal/CUDA disk restore and tests"
    )
)]
impl RowStreamingReassembler {
    /// Builds a streaming reassembler matching `shape` at `positions` (fixed prefix bytes first,
    /// followed by each visit's K then V row-major planes).
    pub(crate) fn from_snapshot_shape(
        shape: &SnapshotShape,
        positions: usize,
    ) -> Result<Self, EngError> {
        let (total_bytes, fixed_bytes, planes) = plan_snapshot_slab(shape, positions)?;
        let fixed_buf =
            crate::family::kv_disk::alloc_zeroed_bytes("streaming fixed state", fixed_bytes)?;
        Ok(Self {
            positions,
            total_bytes,
            fixed_bytes,
            fixed_buf,
            planes,
            covered: std::collections::BTreeMap::new(),
            pending_rows: std::collections::BTreeMap::new(),
            pending_bytes: 0,
            max_pending_rows: STREAMING_MAX_PENDING_ROWS,
            max_pending_bytes: STREAMING_MAX_PENDING_BYTES,
        })
    }

    /// Overrides the pending-fragment limits (used in bounded-memory regression tests).
    #[cfg(test)]
    pub(crate) fn with_pending_bounds(
        mut self,
        max_pending_rows: usize,
        max_pending_bytes: usize,
    ) -> Self {
        self.max_pending_rows = max_pending_rows;
        self.max_pending_bytes = max_pending_bytes;
        self
    }

    #[cfg(test)]
    pub(crate) fn pending_bytes(&self) -> usize {
        self.pending_bytes
    }

    fn record_range(&mut self, start: usize, end: usize) -> Result<(), EngError> {
        if start > end || end > self.total_bytes {
            return Err(EngError::Checkpoint(format!(
                "streaming restore chunk {start}..{end} exceeds slab size {}",
                self.total_bytes
            )));
        }
        if start == end {
            return Ok(());
        }
        let mut merged_start = start;
        let mut merged_end = end;
        let mut remove_prev = None;
        if let Some((&p_start, &p_end)) = self.covered.range(..=start).next_back() {
            if p_end > start {
                return Err(EngError::Checkpoint(format!(
                    "streaming restore duplicate or overlapping chunk {start}..{end} against {p_start}..{p_end}"
                )));
            }
            if p_end == start {
                merged_start = p_start;
                remove_prev = Some(p_start);
            }
        }
        let mut remove_next = None;
        if let Some((&n_start, &n_end)) = self.covered.range(start..).next() {
            if n_start < end {
                return Err(EngError::Checkpoint(format!(
                    "streaming restore duplicate or overlapping chunk {start}..{end} against {n_start}..{n_end}"
                )));
            }
            if n_start == end {
                merged_end = n_end;
                remove_next = Some(n_start);
            }
        }
        if let Some(k) = remove_prev {
            self.covered.remove(&k);
        }
        if let Some(k) = remove_next {
            self.covered.remove(&k);
        }
        self.covered.insert(merged_start, merged_end);
        Ok(())
    }

    /// Places one checked byte fragment at `slab_offset`, calling
    /// `write_rows(visit_slot, first_logical_pos, count, is_value, raw_bytes)` for every complete
    /// aligned row or run of full rows.
    pub(crate) fn place_chunk<F>(
        &mut self,
        mut slab_offset: usize,
        mut bytes: &[u8],
        mut write_rows: F,
    ) -> Result<(), EngError>
    where
        F: FnMut(usize, usize, usize, bool, &[u8]) -> Result<(), EngError>,
    {
        let end = slab_offset.checked_add(bytes.len()).ok_or_else(|| {
            EngError::Checkpoint("streaming restore chunk offset overflows usize".into())
        })?;
        // Record and validate non-overlap across the entire canonical slab BEFORE mutating state.
        // Because every accepted range is disjoint, per-row byte counts are exact even under
        // arbitrary out-of-order fragment delivery.
        self.record_range(slab_offset, end)?;

        while !bytes.is_empty() {
            if slab_offset < self.fixed_bytes {
                let take = (self.fixed_bytes - slab_offset).min(bytes.len());
                self.fixed_buf[slab_offset..slab_offset + take].copy_from_slice(&bytes[..take]);
                slab_offset += take;
                bytes = &bytes[take..];
                continue;
            }
            let span_idx = self
                .planes
                .partition_point(|p| p.slab_start <= slab_offset)
                .checked_sub(1)
                .ok_or_else(|| {
                    EngError::Checkpoint("streaming restore chunk outside plane spans".into())
                })?;
            let span = self.planes[span_idx].clone();
            if slab_offset >= span.slab_end {
                return Err(EngError::Checkpoint(
                    "streaming restore chunk past plane span end".into(),
                ));
            }
            let take = (span.slab_end - slab_offset).min(bytes.len());
            let mut piece = &bytes[..take];
            let mut cur_slab = slab_offset;
            let row_bytes = span.row_bytes;

            // 1. Leading partial row (when chunk starts mid-row, regardless of fragment order).
            let rel_start = cur_slab - span.slab_start;
            let lead_off = rel_start % row_bytes;
            if lead_off != 0 {
                let row_idx = rel_start / row_bytes;
                let copy = (row_bytes - lead_off).min(piece.len());
                self.merge_partial_row(
                    span_idx,
                    &span,
                    row_idx,
                    lead_off,
                    &piece[..copy],
                    &mut write_rows,
                )?;
                cur_slab += copy;
                piece = &piece[copy..];
            }

            // 2. Aligned full rows: emit zero-copy directly to the device ring sink.
            if !piece.is_empty() {
                let full_rows = piece.len() / row_bytes;
                if full_rows > 0 {
                    let full_bytes = full_rows * row_bytes;
                    let row_idx = (cur_slab - span.slab_start) / row_bytes;
                    write_rows(
                        span.visit_slot,
                        span.first_logical_pos + row_idx,
                        full_rows,
                        span.is_value,
                        &piece[..full_bytes],
                    )?;
                    cur_slab += full_bytes;
                    piece = &piece[full_bytes..];
                }
            }

            // 3. Trailing partial row (when chunk ends mid-row; may complete an earlier tail!).
            if !piece.is_empty() {
                let row_idx = (cur_slab - span.slab_start) / row_bytes;
                self.merge_partial_row(span_idx, &span, row_idx, 0, piece, &mut write_rows)?;
            }

            slab_offset += take;
            bytes = &bytes[take..];
        }
        Ok(())
    }

    fn merge_partial_row<F>(
        &mut self,
        span_idx: usize,
        span: &RowPlaneSpan,
        row_idx: usize,
        row_offset: usize,
        fragment: &[u8],
        write_rows: &mut F,
    ) -> Result<(), EngError>
    where
        F: FnMut(usize, usize, usize, bool, &[u8]) -> Result<(), EngError>,
    {
        let key = (span_idx, row_idx);
        let row_bytes = span.row_bytes;
        if !self.pending_rows.contains_key(&key) {
            if self.pending_rows.len() >= self.max_pending_rows
                || self.pending_bytes.saturating_add(row_bytes) > self.max_pending_bytes
            {
                return Err(EngError::MemoryPlan(format!(
                    "streaming restore exceeded pending-fragment bound (rows={}/{}, bytes={}/{})",
                    self.pending_rows.len() + 1,
                    self.max_pending_rows,
                    self.pending_bytes.saturating_add(row_bytes),
                    self.max_pending_bytes,
                )));
            }
            self.pending_bytes += row_bytes;
            self.pending_rows.insert(
                key,
                PartialRowBuffer {
                    data: vec![0u8; row_bytes],
                    filled: 0,
                },
            );
        }
        let complete = {
            let entry = self
                .pending_rows
                .get_mut(&key)
                .expect("pending row inserted above");
            entry.data[row_offset..row_offset + fragment.len()].copy_from_slice(fragment);
            entry.filled += fragment.len();
            entry.filled == row_bytes
        };
        if complete {
            let finished = self
                .pending_rows
                .remove(&key)
                .expect("completed pending row exists");
            self.pending_bytes = self.pending_bytes.saturating_sub(row_bytes);
            write_rows(
                span.visit_slot,
                span.first_logical_pos + row_idx,
                1,
                span.is_value,
                &finished.data,
            )?;
        }
        Ok(())
    }

    /// Checks exact complete coverage of `[0..total_bytes)` with zero missing bytes and zero
    /// unfinished partial rows, returning the reconstructed fixed-state prefix buffer.
    pub(crate) fn finish(self, expected_positions: usize) -> Result<Vec<u8>, EngError> {
        if self.positions != expected_positions {
            return Err(EngError::Checkpoint(format!(
                "streaming restore position mismatch: {} != {expected_positions}",
                self.positions
            )));
        }
        if !self.pending_rows.is_empty() {
            return Err(EngError::Checkpoint(format!(
                "streaming restore incomplete: {} unfinished partial rows ({} B)",
                self.pending_rows.len(),
                self.pending_bytes,
            )));
        }
        let complete = if self.total_bytes == 0 {
            self.covered.is_empty()
        } else {
            self.covered.len() == 1 && self.covered.get(&0) == Some(&self.total_bytes)
        };
        if !complete {
            let received: usize = self.covered.iter().map(|(&s, &e)| e - s).sum();
            return Err(EngError::Checkpoint(format!(
                "streaming restore missing fragments: received {received}/{} B across {} intervals",
                self.total_bytes,
                self.covered.len(),
            )));
        }
        Ok(self.fixed_buf)
    }
}

/// Plans and opens an opt-in [`StepDiskTier`] from a [`PrefixIdentity`]
/// and [`SnapshotShape`]. Stays off without an explicit `kv_cache` or `FIFI_KV_CACHE=1` /
/// `FIFI_KV_CACHE_DIR` configuration.
#[cfg_attr(not(feature = "native-cuda"), allow(dead_code))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn open_prefix_identity_disk_tier(
    label: &'static str,
    family_dir: &'static str,
    adapter: &'static str,
    backend_tag: &'static str,
    kv_cache: Option<&crate::family::kv_disk::KvCacheSettings>,
    prefix_reuse: bool,
    identity: &PrefixIdentity,
    shape: &SnapshotShape,
    longest: usize,
    piece: usize,
    numeric_path: String,
) -> Result<Option<StepDiskTier>, EngError> {
    use sha2::{Digest, Sha256};
    let digest32 = |s: &str| -> [u8; 32] { Sha256::digest(s.as_bytes()).into() };
    let text_id = crate::tokenizer::TokenizerIdentity {
        tokenizer_json: digest32(&identity.tokenizer),
        tokenizer_config_json: [0u8; 32],
        chat_template_jinja: digest32(&identity.template),
        generation_config_json: [0u8; 32],
    };
    let pos_enc = shape
        .position_encoding
        .clone()
        .unwrap_or(PositionEncoding::None);
    open_serial_disk_tier(
        label,
        family_dir,
        adapter,
        backend_tag,
        kv_cache,
        prefix_reuse,
        identity.weights.to_string(),
        &text_id,
        shape,
        longest,
        &pos_enc,
        piece,
        numeric_path,
        false,
    )
}

/// Plans and opens an opt-in [`StepDiskTier`] for any GGUF-backed single-session [`SerialDecode`]
/// family using the shared versioned [`StateFamily`] contract (`step-state-v2`). Requires an
/// explicit `kv_cache` configuration or environment opt-in (`FIFI_KV_CACHE=1` /
/// `FIFI_KV_CACHE_DIR`). Enabling in-memory `prefix_reuse` alone never opens a default cache
/// directory or writes conversation-derived state to disk.
#[cfg(feature = "native-cuda")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn open_serial_gguf_disk_tier(
    label: &'static str,
    family_dir: &'static str,
    adapter: &'static str,
    kv_cache: Option<&crate::family::kv_disk::KvCacheSettings>,
    prefix_reuse: bool,
    gguf_path: &std::path::Path,
    header: &crate::weights::GgufHeader,
    text_identity: &crate::tokenizer::TokenizerIdentity,
    shape: &SnapshotShape,
    longest: usize,
    position_encoding: &PositionEncoding,
    piece: usize,
    numeric_path: String,
) -> Result<Option<StepDiskTier>, EngError> {
    let Some(disk) = open_gguf_host_store_disk(
        label,
        family_dir,
        adapter,
        kv_cache,
        prefix_reuse,
        gguf_path,
        header,
        text_identity,
        shape,
        position_encoding,
        numeric_path,
        4,
    )?
    else {
        return Ok(None);
    };
    let plan = CheckpointPlan::new(piece.max(1), 2, shape.has_recurrent(), None, 1)?;
    Ok(Some(StepDiskTier::with_shape(
        disk,
        shape.clone(),
        longest,
        plan,
        Vec::new(),
    )))
}

/// Portable host-memory admission check for one snapshot entry (`need` bytes) against the shared
/// host store floor and cgroup headroom.
pub(crate) fn admit_host_entry_for(
    what: &'static str,
    family_label: &'static str,
    need: usize,
) -> Result<(), EngError> {
    let Some(room) = crate::family::mem::entry_room_bytes(family_label) else {
        return Ok(());
    };
    if u64::try_from(need).unwrap_or(u64::MAX) <= room {
        Ok(())
    } else {
        Err(EngError::MemoryPlan(format!(
            "{family_label}: {what} needs {need} B, host room is {room} B"
        )))
    }
}

/// Shared host-memory `PrefixStore<StateSnapshot, ()>` plus opt-in [`HostStoreDisk`] reuse
/// controller implementing [`DiskOwner`] (and blanket [`AsyncDiskOwner`]) for executors whose
/// per-session state exports and imports canonical `step-state-v2` [`StateSnapshot`] payloads.
pub(crate) struct HostSnapshotReuse {
    prefix: PrefixStore<StateSnapshot, ()>,
    disk: Option<HostStoreDisk>,
    shape: SnapshotShape,
    longest: usize,
    prefix_lookup: PrefixReport,
    prefix_tier: PrefixTier,
}

/// Evicts one LRU snapshot entry from `prefix` and returns the payload bytes freed, or `None`
/// with no evictable entry present. `protect` spends last: the protected entry goes only as the
/// final one left.
#[cfg_attr(
    not(any(
        feature = "native-cuda",
        all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
    )),
    allow(
        dead_code,
        reason = "shared by PooledStepHost (CUDA) and HostSnapshotReuse (Metal)"
    )
)]
pub(crate) fn evict_one_snapshot_entry<P: PartialEq>(
    prefix: &mut PrefixStore<StateSnapshot, P>,
    protect: Option<u64>,
) -> Option<u64> {
    let before: u64 = prefix.snapshots().map(StateSnapshot::payload_bytes).sum();
    if !prefix.evict_lru_one(protect) {
        return None;
    }
    let after: u64 = prefix.snapshots().map(StateSnapshot::payload_bytes).sum();
    Some(before.saturating_sub(after))
}

impl HostSnapshotReuse {
    /// Constructs a host-snapshot reuse controller from explicit limits, optional opened
    /// [`HostStoreDisk`], snapshot shape, and maximum logical context positions.
    pub(crate) fn new(
        limits: StoreLimits,
        disk: Option<HostStoreDisk>,
        shape: SnapshotShape,
        longest: usize,
    ) -> Self {
        Self {
            prefix: PrefixStore::with_limits(limits),
            disk,
            shape,
            longest,
            prefix_lookup: PrefixReport::default(),
            prefix_tier: PrefixTier::default(),
        }
    }

    /// Opens an explicit-opt-in [`HostSnapshotReuse`] for `layout` and checkpoint identity with
    /// `prefix_reuse` enabled. Opens persistent [`HostStoreDisk`] only on explicit request by
    /// `kv_cache` or `FIFI_KV_CACHE*`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn open_explicit(
        label: &'static str,
        family_dir: &'static str,
        adapter: &'static str,
        backend_tag: &'static str,
        kv_cache: Option<&crate::family::kv_disk::KvCacheSettings>,
        prefix_reuse: bool,
        weights_hex: String,
        text_identity: &crate::tokenizer::TokenizerIdentity,
        layout: &StepStateLayout,
        numeric_path: String,
        limits: StoreLimits,
    ) -> Result<Self, EngError> {
        Self::open_explicit_with_min_disk_entries(
            label,
            family_dir,
            adapter,
            backend_tag,
            kv_cache,
            prefix_reuse,
            weights_hex,
            text_identity,
            layout,
            numeric_path,
            limits,
            0,
        )
    }

    /// Opens an explicit-opt-in [`HostSnapshotReuse`]. Raises `limits.entries` to at least
    /// `min_disk_entries` for a disk tier armed by `kv_cache` config or env-only `FIFI_KV_CACHE*`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn open_explicit_with_min_disk_entries(
        label: &'static str,
        family_dir: &'static str,
        adapter: &'static str,
        backend_tag: &'static str,
        kv_cache: Option<&crate::family::kv_disk::KvCacheSettings>,
        prefix_reuse: bool,
        weights_hex: String,
        text_identity: &crate::tokenizer::TokenizerIdentity,
        layout: &StepStateLayout,
        numeric_path: String,
        limits: StoreLimits,
        min_disk_entries: usize,
    ) -> Result<Self, EngError> {
        let shape = SnapshotShape::from_layout(layout, 0)?;
        Self::open_explicit_with_shape_and_min_disk_entries(
            label,
            family_dir,
            adapter,
            backend_tag,
            kv_cache,
            prefix_reuse,
            weights_hex,
            text_identity,
            shape,
            layout.rows(),
            numeric_path,
            limits,
            min_disk_entries,
        )
    }

    /// Opens an explicit-opt-in [`HostSnapshotReuse`] for a precomputed [`SnapshotShape`] and
    /// maximum position count `longest`. Callers with extended `extra_fixed` trailers pass
    /// `runner.snapshot_shape().clone()` so RAM and disk shapes match exported snapshots.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn open_explicit_with_shape_and_min_disk_entries(
        label: &'static str,
        family_dir: &'static str,
        adapter: &'static str,
        backend_tag: &'static str,
        kv_cache: Option<&crate::family::kv_disk::KvCacheSettings>,
        prefix_reuse: bool,
        weights_hex: String,
        text_identity: &crate::tokenizer::TokenizerIdentity,
        shape: SnapshotShape,
        longest: usize,
        numeric_path: String,
        limits: StoreLimits,
        min_disk_entries: usize,
    ) -> Result<Self, EngError> {
        let env = crate::family::kv_disk::KvEnv::from_process().for_family(family_dir);
        Self::open_explicit_with_env_shape_and_min_disk_entries(
            label,
            adapter,
            backend_tag,
            kv_cache,
            prefix_reuse,
            weights_hex,
            text_identity,
            shape,
            longest,
            numeric_path,
            limits,
            min_disk_entries,
            &env,
        )
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    fn open_explicit_with_env_and_min_disk_entries(
        label: &'static str,
        adapter: &'static str,
        backend_tag: &'static str,
        kv_cache: Option<&crate::family::kv_disk::KvCacheSettings>,
        prefix_reuse: bool,
        weights_hex: String,
        text_identity: &crate::tokenizer::TokenizerIdentity,
        layout: &StepStateLayout,
        numeric_path: String,
        limits: StoreLimits,
        min_disk_entries: usize,
        env: &crate::family::kv_disk::KvEnv,
    ) -> Result<Self, EngError> {
        let shape = SnapshotShape::from_layout(layout, 0)?;
        Self::open_explicit_with_env_shape_and_min_disk_entries(
            label,
            adapter,
            backend_tag,
            kv_cache,
            prefix_reuse,
            weights_hex,
            text_identity,
            shape,
            layout.rows(),
            numeric_path,
            limits,
            min_disk_entries,
            env,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn open_explicit_with_env_shape_and_min_disk_entries(
        label: &'static str,
        adapter: &'static str,
        backend_tag: &'static str,
        kv_cache: Option<&crate::family::kv_disk::KvCacheSettings>,
        prefix_reuse: bool,
        weights_hex: String,
        text_identity: &crate::tokenizer::TokenizerIdentity,
        shape: SnapshotShape,
        longest: usize,
        numeric_path: String,
        limits: StoreLimits,
        min_disk_entries: usize,
        env: &crate::family::kv_disk::KvEnv,
    ) -> Result<Self, EngError> {
        let mut effective_limits = if prefix_reuse {
            limits
        } else {
            StoreLimits::NONE
        };
        let pos_enc = shape
            .position_encoding
            .clone()
            .unwrap_or(PositionEncoding::None);
        let disk = if !prefix_reuse {
            eprintln!("{label}: kv disk tier off: prefix reuse is off");
            None
        } else {
            match crate::family::kv_disk::start_plan_with(
                kv_cache,
                None,
                env,
                false,
                crate::family::kv_disk::free_bytes,
            )? {
                crate::family::kv_disk::Plan::Off(reason) => {
                    eprintln!("{label}: kv disk tier off: {reason}");
                    None
                }
                crate::family::kv_disk::Plan::On { resolved, origin } => {
                    effective_limits.entries = effective_limits.entries.max(min_disk_entries);
                    let slots = effective_limits.roots + effective_limits.entries;
                    let opened = open_host_store_disk_resolved(
                        label,
                        adapter,
                        backend_tag,
                        &resolved,
                        origin,
                        weights_hex,
                        text_identity,
                        &shape,
                        &pos_enc,
                        numeric_path,
                        slots,
                    );
                    if opened.is_none() {
                        effective_limits = limits;
                    }
                    opened
                }
            }
        };
        let mut reuse = Self::new(effective_limits, disk, shape, longest);
        reuse.log_host_budget();
        Ok(reuse)
    }

    pub(crate) fn has_prefix(&self) -> bool {
        let limits = self.prefix.limits();
        limits.roots > 0 || limits.entries > 0
    }

    pub(crate) fn prefix_limits(&self) -> StoreLimits {
        self.prefix.limits()
    }

    pub(crate) fn has_disk_tier(&self) -> bool {
        self.disk.is_some()
    }

    pub(crate) fn shared_disk_budget(&mut self) -> Option<std::sync::Arc<SharedDiskBudget>> {
        self.disk.as_mut().map(HostStoreDisk::ensure_shared_budget)
    }

    /// Binds `ledger` onto any attached [`HostStoreDisk`] so persistent disk allocations publish
    /// into the executor's [`crate::family::mem::resource_ledger::ResourceLedger`].
    pub(crate) fn attach_resource_ledger(
        &mut self,
        ledger: &std::sync::Arc<crate::family::mem::resource_ledger::ResourceLedger>,
    ) {
        if let Some(disk) = self.disk.as_mut() {
            disk.attach_resource_ledger(ledger);
        }
    }

    pub(crate) fn set_tenant_scope(&mut self, scope: Option<&str>) {
        bind_step_tenant_scope(&mut self.prefix, self.disk.as_mut(), None, scope);
    }

    /// Clears warm prefix snapshots and updates disk-tier cassette state after a weight swap.
    #[cfg_attr(
        not(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")),
        allow(dead_code, reason = "called by MetalPartHost::apply_cassette on macOS")
    )]
    pub(crate) fn on_cassette_swap(&mut self, active_after: bool) {
        self.prefix.clear();
        if let Some(disk) = self.disk.as_mut() {
            disk.set_cassette_active(active_after);
        }
    }

    pub(crate) fn prefix_report(&self) -> Option<PrefixReport> {
        self.has_prefix().then(|| PrefixReport {
            entries: u32::try_from(self.prefix.entries_len() + self.prefix.roots_len())
                .unwrap_or(u32::MAX),
            bytes: self
                .prefix
                .snapshots()
                .map(StateSnapshot::payload_bytes)
                .sum(),
            tier: self.prefix_tier,
            ..self.prefix_lookup
        })
    }

    #[cfg_attr(
        not(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")),
        allow(dead_code, reason = "used by pooled Metal HostSnapshotReuse")
    )]
    pub(crate) fn prefix_store_match_len(&self, prompt: &[u32]) -> usize {
        self.prefix.longest_candidate_len(prompt, &()).unwrap_or(0)
    }

    #[cfg_attr(
        not(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")),
        allow(dead_code, reason = "used by pooled Metal HostSnapshotReuse")
    )]
    pub(crate) fn disk_match_len(&self, prompt: &[u32]) -> usize {
        self.disk
            .as_ref()
            .map_or(0, |d| d.longest_disk_candidate_len(prompt))
    }

    #[cfg_attr(
        not(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")),
        allow(dead_code, reason = "used by pooled Metal HostSnapshotReuse")
    )]
    pub(crate) fn evict_one_prefix_entry(&mut self, protect: Option<u64>) -> Option<u64> {
        evict_one_snapshot_entry(&mut self.prefix, protect)
    }

    pub(crate) fn prefix_catalog(&self) -> Vec<PrefixCatalogEntry> {
        if !self.has_prefix() {
            return Vec::new();
        }
        let mut out = self
            .prefix
            .catalog_for_path_with_bytes(&(), |snap| (None, snap.payload_bytes()));
        if let Some(disk) = &self.disk {
            disk.append_catalog_entries(&mut out, self.longest);
        }
        out
    }

    /// Saves `key` into RAM [`PrefixStore`] under the live snapshot budget and spills to the
    /// opt-in disk tier past watermarks.
    pub(crate) fn save(
        &mut self,
        session: &DecodeSession,
        fed: usize,
        key: &[u32],
        kind: SaveKind,
        label: &'static str,
        export: impl FnOnce() -> Result<StateSnapshot, EngError>,
    ) -> Result<bool, EngError> {
        if !self.has_prefix() {
            return Ok(false);
        }
        let bytes = self.shape.bytes(fed)?;
        let mut slot = std::mem::take(&mut self.prefix);
        let held_bytes: u64 = slot.snapshots().map(StateSnapshot::payload_bytes).sum();
        #[cfg(any(
            test,
            all(feature = "native-cuda", target_os = "linux"),
            all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"),
            all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64")
        ))]
        let (live_budget, live_spare) =
            crate::family::host_store::live_snapshot_budget("a kept step state", held_bytes);
        #[cfg(not(any(
            test,
            all(feature = "native-cuda", target_os = "linux"),
            all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"),
            all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64")
        )))]
        let (live_budget, live_spare): (u64, Option<u64>) = (u64::MAX, None);
        let budget = crate::family::session::SnapshotBudget {
            limit: live_budget,
            incoming: u64::try_from(bytes).unwrap_or(u64::MAX),
            size: &StateSnapshot::payload_bytes,
        };
        let mut logged_refusal = false;
        let mut export = Some(export);
        let saved = session.save_prefix_budgeted(&mut slot, key, (), fed, kind, budget, || {
            if let Err(err) = admit_host_entry_for("a kept step state", label, bytes) {
                logged_refusal = true;
                eprintln!(
                    "{label}: prefix save skipped ({fed} positions, {bytes} B): {}",
                    err.describe()
                );
                return Err(err);
            }
            export.take().ok_or_else(|| {
                EngError::Checkpoint(format!(
                    "{label}: snapshot export closure invoked more than once"
                ))
            })?()
        });
        if matches!(saved, Ok(false))
            && !logged_refusal
            && let Some(spare) = live_spare
        {
            let why = if u64::try_from(bytes).unwrap_or(u64::MAX) > live_budget {
                ""
            } else {
                "; the entries it may retire cannot make room"
            };
            eprintln!(
                "{label}: prefix save skipped ({fed} positions, {bytes} B): live budget {live_budget} B ({held_bytes} B held + {spare} B spare){why}"
            );
        }
        self.prefix = slot;
        if matches!(saved, Ok(true)) {
            self.spill_after_save();
        }
        saved
    }

    /// Promotes any needed longer disk entry and restores the longest stored prefix strictly
    /// shorter than `prompt`.
    pub(crate) fn restore(
        &mut self,
        session: &mut DecodeSession,
        prompt: &[u32],
        mut import: impl FnMut(&StateSnapshot) -> Result<(), EngError>,
    ) -> Result<usize, EngError> {
        if !self.has_prefix() {
            return Ok(0);
        }
        self.prefix.set_shadow_enabled(shadow_block_lcp_enabled());
        self.promote_from_disk((), prompt);
        let mut slot = std::mem::take(&mut self.prefix);
        let covered = session.restore_prefix(&mut slot, prompt, (), &mut import);
        self.prefix = slot;
        let covered = covered?;
        self.prefix_lookup = PrefixReport {
            hit: self.prefix.restored_kind().into(),
            uncached_shared: self.prefix.uncached_shared(prompt, covered),
            shadow: self.prefix.shadow_report(),
            save_side: self.prefix.save_side_totals(),
            ..PrefixReport::default()
        };
        if self.disk.is_some() {
            self.prefix_tier = restore_tier(self.disk.as_mut(), covered, None);
        }
        Ok(covered)
    }

    /// Restores the longest stored prefix strictly shorter than `min(prompt.len(), tip + 1)`.
    #[cfg_attr(
        not(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")),
        allow(dead_code, reason = "used by pooled Metal HostSnapshotReuse")
    )]
    pub(crate) fn restore_under(
        &mut self,
        session: &mut DecodeSession,
        prompt: &[u32],
        tip: usize,
        import: impl FnMut(&StateSnapshot) -> Result<(), EngError>,
    ) -> Result<usize, EngError> {
        if tip == 0 || !self.has_prefix() {
            return Ok(0);
        }
        let end = prompt.len().min(tip.saturating_add(1));
        self.restore(session, &prompt[..end], import)
    }

    pub(crate) fn after_emit(&mut self) {
        self.pump_disk_phase(PumpPhase::Decode);
    }

    pub(crate) fn background_pending(&self) -> bool {
        DiskOwner::disk_pending(self)
    }

    pub(crate) fn background_step(&mut self) {
        self.pump_disk_phase(PumpPhase::Idle);
    }

    pub(crate) fn background_step_phase(
        &mut self,
        phase: crate::family::executor::BackgroundPhase,
    ) {
        self.background_step_disk_phase(phase);
    }

    pub(crate) fn background_drain(&mut self) {
        if let Some(disk) = self.disk.as_mut() {
            disk.cancel_async_promote();
        }
        self.drain_disk();
    }

    pub(crate) fn start_async_disk_promote(
        &mut self,
        prompt: &[u32],
        cancel: std::sync::Arc<std::sync::atomic::AtomicBool>,
    ) -> crate::family::executor::AsyncDiskPromoteStart {
        if !self.has_prefix() {
            return crate::family::executor::AsyncDiskPromoteStart::NotNeeded;
        }
        self.start_async_disk_promote_owner((), prompt, cancel)
    }

    pub(crate) fn poll_async_disk_promotes(&mut self) -> Vec<(u64, bool)> {
        self.poll_async_disk_promotes_owner(())
    }

    pub(crate) fn cancel_async_disk_promote_id(&mut self, id: u64) {
        self.cancel_async_disk_promote_owner(Some(id));
    }

    pub(crate) fn cancel_async_disk_promote(&mut self) {
        self.cancel_async_disk_promote_owner(None);
    }

    #[cfg(test)]
    pub(crate) fn spill_entry_now(&mut self, key: &[u32], kind: SaveKind) {
        self.spill_after_save_or_now(true, key, kind);
    }
}

impl DiskOwner for HostSnapshotReuse {
    type Snapshot = StateSnapshot;
    type Path = ();
    type Family<'a>
        = StateFamily<'a, ()>
    where
        Self: 'a;
    type Restore = ();

    fn disk_ref(&self) -> Option<&HostStoreDisk> {
        self.disk.as_ref()
    }

    fn disk_mut(&mut self) -> Option<&mut HostStoreDisk> {
        self.disk.as_mut()
    }

    fn disk_parts(&mut self, _restore: Option<()>) -> Option<DiskParts<'_, StateFamily<'_, ()>>> {
        let disk = self.disk.as_mut()?;
        Some(DiskParts {
            disk,
            family: StateFamily::new(&self.shape, self.longest),
            store: &mut self.prefix,
        })
    }

    fn restore_path(&self) {}
}

/// Implements the shared [`HostSnapshotReuse`] [`crate::family::executor::ExecutorOps`] prefix,
/// disk-tier, tenant-scope, background-maintenance, and async-promote delegation methods for an
/// executor storing `Option<HostSnapshotReuse>` in `$field`.
macro_rules! impl_host_snapshot_reuse_ops {
    ($field:ident) => {
        fn set_tenant_scope(&mut self, scope: Option<&str>) {
            if let Some(reuse) = self.$field.as_mut() {
                reuse.set_tenant_scope(scope);
            }
        }

        fn prefix_limits(&self) -> $crate::family::session::StoreLimits {
            self.$field.as_ref().map_or(
                $crate::family::session::StoreLimits::NONE,
                $crate::family::step::state_disk::HostSnapshotReuse::prefix_limits,
            )
        }

        fn has_disk_tier(&self) -> bool {
            self.$field
                .as_ref()
                .is_some_and($crate::family::step::state_disk::HostSnapshotReuse::has_disk_tier)
        }

        fn shared_disk_budget(
            &mut self,
        ) -> Option<std::sync::Arc<$crate::family::kv_disk::SharedDiskBudget>> {
            self.$field
                .as_mut()
                .and_then($crate::family::step::state_disk::HostSnapshotReuse::shared_disk_budget)
        }

        fn prefix_report(&self) -> Option<$crate::sched::job::PrefixReport> {
            self.$field
                .as_ref()
                .and_then($crate::family::step::state_disk::HostSnapshotReuse::prefix_report)
        }

        fn prefix_catalog(&self) -> Vec<$crate::sched::slo::PrefixCatalogEntry> {
            self.$field.as_ref().map_or_else(
                Vec::new,
                $crate::family::step::state_disk::HostSnapshotReuse::prefix_catalog,
            )
        }

        fn after_emit(&mut self) -> Result<(), $crate::EngError> {
            if let Some(reuse) = self.$field.as_mut() {
                reuse.after_emit();
            }
            Ok(())
        }

        fn background_pending(&self) -> bool {
            self.$field.as_ref().is_some_and(
                $crate::family::step::state_disk::HostSnapshotReuse::background_pending,
            )
        }

        fn background_step(&mut self) {
            if let Some(reuse) = self.$field.as_mut() {
                reuse.background_step();
            }
        }

        fn background_step_phase(&mut self, phase: $crate::family::executor::BackgroundPhase) {
            if let Some(reuse) = self.$field.as_mut() {
                reuse.background_step_phase(phase);
            }
        }

        fn background_drain(&mut self) {
            if let Some(reuse) = self.$field.as_mut() {
                reuse.background_drain();
            }
        }

        fn start_async_disk_promote(
            &mut self,
            prompt: &[u32],
            _tip: Option<usize>,
            cancel: std::sync::Arc<std::sync::atomic::AtomicBool>,
        ) -> $crate::family::executor::AsyncDiskPromoteStart {
            self.$field.as_mut().map_or(
                $crate::family::executor::AsyncDiskPromoteStart::NotNeeded,
                |reuse| reuse.start_async_disk_promote(prompt, cancel),
            )
        }

        fn poll_async_disk_promotes(&mut self) -> Vec<(u64, bool)> {
            self.$field.as_mut().map_or_else(
                Vec::new,
                $crate::family::step::state_disk::HostSnapshotReuse::poll_async_disk_promotes,
            )
        }

        fn cancel_async_disk_promote_id(&mut self, id: u64) {
            if let Some(reuse) = self.$field.as_mut() {
                reuse.cancel_async_disk_promote_id(id);
            }
        }

        fn cancel_async_disk_promote(&mut self) {
            if let Some(reuse) = self.$field.as_mut() {
                reuse.cancel_async_disk_promote();
            }
        }
    };
}

pub(crate) use impl_host_snapshot_reuse_ops;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::family::kv_format::{KvFormat, KvRowShape};
    use crate::family::session::{PrefixStore, SaveKind, StoreLimits};
    use crate::family::step::layout::{
        AttentionSpec, KV_INT8_G32, RecurrentKind, SlidingWindow, StepStateLayout,
    };
    use crate::family::step::snapshot::{VisitSnapshotShape, WindowSnapshotSpec};
    use std::{collections::HashSet, path::Path, rc::Weak, time::Duration};

    /// The path the tests' stores keep entries under.
    type Store = PrefixStore<StateSnapshot, u8>;

    /// A small hybrid model: a ring and a record, three attention visits of which the last keeps
    /// no value plane apart, two kv heads of 64 values.
    fn shape(q8_kv: bool) -> SnapshotShape {
        SnapshotShape::for_test(
            Some(4_096),
            Some(8_192),
            vec![true, true, false],
            2,
            64,
            q8_kv,
        )
    }

    /// [`shape`] with other delta-rule buffers or cache form.
    fn shape_with(ring: Option<usize>, record: Option<usize>, q8_kv: bool) -> SnapshotShape {
        SnapshotShape::for_test(ring, record, vec![true, true, false], 2, 64, q8_kv)
    }

    fn test_position() -> PositionEncoding {
        PositionEncoding::rotary(64, 1_000_000.0, 1.0, 32_768, [0, 0, 0], None)
    }

    fn test_contract(shape: &SnapshotShape) -> FamilyContract {
        family_contract(
            "step.card",
            "cuda.single-card",
            shape,
            &test_position(),
            "chat",
        )
    }

    fn snapshot(shape: &SnapshotShape, fed: usize, seed: u8) -> StateSnapshot {
        let data = (0..shape.bytes(fed).unwrap())
            .map(|at| (at as u8).wrapping_mul(31).wrapping_add(seed))
            .collect();
        StateSnapshot::from_parts(shape.clone(), fed, data).unwrap()
    }

    fn key(len: usize, seed: u32) -> Vec<u32> {
        (0..len as u32)
            .map(|at| at.wrapping_mul(7).wrapping_add(seed))
            .collect()
    }

    fn identity() -> PrefixIdentity {
        PrefixIdentity::pinned("w", "t", "p")
    }

    const NUMERIC: &str = "card-step kv int8-g32; rope test";

    fn open_with_load(dir: &Path, load: &LoadIdentity) -> Option<HostStoreDisk> {
        use crate::family::kv_disk::{HEALTHY_TEST_PROBE_RATE_BPS, with_test_probe_rate};
        let resolved = Resolved {
            dir: dir.join("cache"),
            quota_bytes: 1 << 30,
            host_bytes: None,
        };
        let mut disk = with_test_probe_rate(HEALTHY_TEST_PROBE_RATE_BPS, || {
            HostStoreDisk::open(TIER_LABEL, &resolved, "test", load, 2)
        })?;
        disk.tier.cache.set_min_free(0);
        Some(disk)
    }

    fn open(dir: &Path, shape: &SnapshotShape, numeric: &str) -> Option<HostStoreDisk> {
        let load = load_identity(&identity(), shape, test_contract(shape), numeric.to_owned());
        open_with_load(dir, &load)
    }

    fn store() -> Store {
        PrefixStore::with_limits(StoreLimits {
            roots: 0,
            entries: 2,
        })
    }

    /// Saves a snapshot of `fed` positions under a key of `fed + 1` tokens.
    fn put(store: &mut Store, shape: &SnapshotShape, fed: usize, seed: u32) -> Vec<u32> {
        let key = key(fed + 1, seed);
        let pending = *key.last().unwrap();
        let saved = store
            .save_loaded(
                &key,
                pending,
                0u8,
                SaveKind::Tip,
                snapshot(shape, fed, seed as u8),
            )
            .unwrap();
        assert!(saved);
        key
    }

    /// A stop that waits as long as the disk needs: the tests run beside others that write a lot.
    const PATIENT: fn(u64, Option<f64>) -> Duration = |_, _| Duration::from_secs(300);

    fn pump_until_idle(disk: &mut HostStoreDisk, family: &StateFamily<'_, u8>) {
        let began = std::time::Instant::now();
        while disk.pending() {
            disk.pump(family);
            assert!(began.elapsed().as_secs() < 240, "the writer stalls");
            std::thread::sleep(Duration::from_millis(2));
        }
    }

    /// The prompt of a later request that shares `prefix` and goes on.
    fn longer(prefix: &[u32]) -> Vec<u32> {
        let mut prompt = prefix.to_vec();
        prompt.extend(key(40, 99));
        prompt
    }

    /// Writes the tip of `fed` positions to a fresh cache in `dir` through a graceful stop.
    fn written(dir: &Path, shape: &SnapshotShape, fed: usize, seed: u32) -> Vec<u32> {
        let family = StateFamily::<u8>::new(shape, 1 << 20);
        let mut disk = open(dir, shape, NUMERIC).expect("the tier opens");
        let mut store = store();
        let key = put(&mut store, shape, fed, seed);
        disk.drain_within(&family, &store, &PATIENT);
        assert_eq!(disk.tier.cache.entry_count(), 1);
        key
    }

    /// The object files of the cache in `dir`, in name order.
    fn object_files(dir: &Path) -> Vec<std::path::PathBuf> {
        let mut files: Vec<_> = std::fs::read_dir(dir.join("cache").join("objects"))
            .unwrap()
            .flatten()
            .map(|item| item.path())
            .collect();
        files.sort();
        files
    }

    #[test]
    fn an_entry_is_one_object_per_part_with_the_fixed_state_first() {
        let fed = 1_500;
        for (q8_kv, plane) in [(false, fed * 2 * 64 * 2), (true, fed * 2 * (64 + 2 * 2))] {
            let plane = plane as u64;
            let shape = shape(q8_kv);
            let layout = entry_layout(&shape, fed).unwrap();
            assert_eq!(
                layout.object_bytes(),
                vec![4_096, 8_192, plane, plane, plane, plane, plane]
            );
            assert_eq!(
                layout.roles[..2],
                [
                    ObjectRole::FixedState {
                        kind: "convolution"
                    },
                    ObjectRole::FixedState { kind: "deltanet" },
                ]
            );
            assert!(
                layout.roles[2..]
                    .iter()
                    .all(|role| *role == ObjectRole::Pages)
            );
            // Back to back, covering the buffer exactly.
            let mut at = 0;
            for run in layout.flat() {
                assert_eq!(run.slab, at);
                at += run.bytes;
            }
            assert_eq!(at, shape.bytes(fed).unwrap());
        }
        // A state without recurrent buffers has only planes.
        let attention_only = SnapshotShape::for_test(None, None, vec![true], 2, 64, false);
        let layout = entry_layout(&attention_only, 2_000).unwrap();
        assert_eq!(layout.roles, vec![ObjectRole::Pages; 2]);
    }

    #[test]
    fn mamba_and_sliding_window_entries_carry_explicit_roles_and_window_object_sizes() {
        let mamba_shape = SnapshotShape::from_visits(
            Some(2_048),
            Some(16_384),
            vec![
                VisitSnapshotShape {
                    row_shape: KvRowShape {
                        heads_kv: 2,
                        head_dim: 256,
                    },
                    k_format: KV_INT8_G32,
                    v_format: Some(KV_INT8_G32),
                    window: Some(WindowSnapshotSpec {
                        window: 512,
                        rollback_slack: 0,
                    }),
                    indexer: None,
                },
                VisitSnapshotShape {
                    row_shape: KvRowShape {
                        heads_kv: 1,
                        head_dim: 512,
                    },
                    k_format: KV_INT8_G32,
                    v_format: Some(KV_INT8_G32),
                    window: None,
                    indexer: None,
                },
            ],
        )
        .with_recurrent_kind(RecurrentKind::Mamba);

        let fed = 1_200usize;
        let layout = entry_layout(&mamba_shape, fed).unwrap();
        let win_plane = (512 * 2 * (256 + 16)) as u64;
        let full_plane = (fed * (512 + 32)) as u64;
        assert_eq!(
            layout.object_bytes(),
            vec![2_048, 16_384, win_plane, win_plane, full_plane, full_plane]
        );
        assert_eq!(
            layout.roles,
            vec![
                ObjectRole::FixedState {
                    kind: "convolution"
                },
                ObjectRole::FixedState { kind: "mamba" },
                ObjectRole::Pages,
                ObjectRole::Pages,
                ObjectRole::Pages,
                ObjectRole::Pages,
            ]
        );
        assert_eq!(
            mamba_shape.payload_abi(),
            "recurrent.kv-planes-windowed-by-visit.v2"
        );
    }

    #[test]
    fn legacy_v1_entries_are_refused_and_fall_back_cold() {
        let dir = tempfile::tempdir().unwrap();
        let sh = shape(true);
        let fed = 1_500usize;

        // Write an entry using the retired v1 contract and layout tag.
        let v1_load = LoadIdentity::unscoped(
            identity().weights.to_string(),
            identity().tokenizer.to_string(),
            identity().template.to_string(),
            NUMERIC,
            format!("card-step-state-v1; {}", sh.describe()),
            FamilyContract {
                adapter: "step.card",
                backend: "cuda.single-card",
                snapshot_schema: "step.state-snapshot.v1",
                payload_abi: "delta-ring-record.kv-planes-by-visit.v1",
                position_policy: "absolute-rope-from-zero",
                render_mode: "chat",
            },
        );
        let tip = {
            let family = StateFamily::<u8>::new(&sh, 1 << 20);
            let mut disk = open_with_load(dir.path(), &v1_load).expect("open v1 cache");
            let mut st = store();
            let k = put(&mut st, &sh, fed, 11);
            disk.drain_within(&family, &st, &PATIENT);
            assert_eq!(disk.tier.cache.entry_count(), 1);
            k
        };

        // Reopening under v2 must NOT match the v1 entry: 0 restores, clean cold fallback.
        let mut family = StateFamily::<u8>::new(&sh, 1 << 20);
        let mut v2_disk = open(dir.path(), &sh, NUMERIC).expect("open v2 cache");
        let mut st = store();
        v2_disk.promote(&mut family, &mut st, &0u8, &longer(&tip));
        assert_eq!(v2_disk.tier.counters.restored, 0);
        assert!(st.snapshots().next().is_none());
    }

    #[test]
    fn foreign_window_head_dim_format_recurrent_kind_and_position_encoding_are_refused() {
        let base_pos = PositionEncoding::rotary(64, 1_000_000.0, 1.0, 32_768, [0, 0, 0], None);
        let dual_pos =
            PositionEncoding::rotary(64, 1_000_000.0, 1.0, 32_768, [0, 0, 0], Some(10_000.0));
        let rel_pos = PositionEncoding::Relative;

        let base_shape = SnapshotShape::from_visits(
            Some(4_096),
            Some(8_192),
            vec![VisitSnapshotShape {
                row_shape: KvRowShape {
                    heads_kv: 2,
                    head_dim: 64,
                },
                k_format: KV_INT8_G32,
                v_format: Some(KV_INT8_G32),
                window: Some(WindowSnapshotSpec {
                    window: 512,
                    rollback_slack: 0,
                }),
                indexer: None,
            }],
        )
        .with_recurrent_kind(RecurrentKind::DeltaNet)
        .with_position_encoding(base_pos.clone());

        let base_load = load_identity(
            &identity(),
            &base_shape,
            family_contract(
                "step.card",
                "cuda.single-card",
                &base_shape,
                &base_pos,
                "chat",
            ),
            NUMERIC.to_owned(),
        );

        let diff_window = SnapshotShape::from_visits(
            Some(4_096),
            Some(8_192),
            vec![VisitSnapshotShape {
                window: Some(WindowSnapshotSpec {
                    window: 1024,
                    rollback_slack: 0,
                }),
                ..base_shape.visits[0]
            }],
        )
        .with_recurrent_kind(RecurrentKind::DeltaNet)
        .with_position_encoding(base_pos.clone());

        let diff_head_dim = SnapshotShape::from_visits(
            Some(4_096),
            Some(8_192),
            vec![VisitSnapshotShape {
                row_shape: KvRowShape {
                    heads_kv: 2,
                    head_dim: 128,
                },
                ..base_shape.visits[0]
            }],
        )
        .with_recurrent_kind(RecurrentKind::DeltaNet)
        .with_position_encoding(base_pos.clone());

        let diff_format = SnapshotShape::from_visits(
            Some(4_096),
            Some(8_192),
            vec![VisitSnapshotShape {
                v_format: Some(KvFormat::F16),
                ..base_shape.visits[0]
            }],
        )
        .with_recurrent_kind(RecurrentKind::DeltaNet)
        .with_position_encoding(base_pos.clone());

        let diff_recurrent = base_shape.clone().with_recurrent_kind(RecurrentKind::Mamba);

        let diff_pos_dual = base_shape.clone().with_position_encoding(dual_pos.clone());
        let diff_pos_rel = base_shape.clone().with_position_encoding(rel_pos.clone());

        for (label, foreign_shape, foreign_pos) in [
            ("window", &diff_window, &base_pos),
            ("head_dim", &diff_head_dim, &base_pos),
            ("format", &diff_format, &base_pos),
            ("recurrent_kind", &diff_recurrent, &base_pos),
            ("dual_rope", &diff_pos_dual, &dual_pos),
            ("relative_pos", &diff_pos_rel, &rel_pos),
        ] {
            let foreign_load = load_identity(
                &identity(),
                foreign_shape,
                family_contract(
                    "step.card",
                    "cuda.single-card",
                    foreign_shape,
                    foreign_pos,
                    "chat",
                ),
                NUMERIC.to_owned(),
            );
            assert_ne!(
                base_load.namespace(),
                foreign_load.namespace(),
                "foreign {label} must hash to a distinct namespace"
            );
        }
    }

    #[test]
    fn step_disk_tier_snapshot_spill_drain_outcome_and_restart_restore() {
        let dir = tempfile::tempdir().unwrap();
        let layout = StepStateLayout::builder(4_096)
            .recurrent_with_kind(RecurrentKind::DeltaNet, 2, 64, 256)
            .push_attention(AttentionSpec::single_plane(
                KvFormat::F16,
                KvRowShape {
                    heads_kv: 1,
                    head_dim: 128,
                },
                None,
            ))
            .push_attention(AttentionSpec::uniform(
                KV_INT8_G32,
                KvRowShape {
                    heads_kv: 2,
                    head_dim: 64,
                },
                Some(SlidingWindow::new(512, 0, 512).unwrap()),
            ))
            .position_encoding(test_position())
            .finalize()
            .unwrap();
        let plan = CheckpointPlan::for_layout(&layout, 256, 2, None).unwrap();
        let sh = SnapshotShape::from_layout(&layout, 0).unwrap();
        let load = load_identity(&identity(), &sh, test_contract(&sh), NUMERIC.to_owned());

        let fed = 1_279usize;
        let k = key(fed + 1, 29);
        let snap = snapshot(&sh, fed, 42);
        let expected_bytes = snap.buffer().to_vec();

        {
            let disk = open_with_load(dir.path(), &load).expect("open tier");
            let mut tier = StepDiskTier::new(disk, &layout, plan, Vec::new()).unwrap();
            assert!(tier.spill_snapshot(&k, SaveKind::Tip, snap));
            let outcome = tier.drain_pending_with_bound(&PATIENT);
            assert!(outcome.persisted);
            assert!(!outcome.pending);
            assert!(!outcome.failed_or_timed_out);
            assert!(tier.has_exact(&k));
        }

        // Reopen after restart and promote the full snapshot directly.
        let disk2 = open_with_load(dir.path(), &load).expect("reopen tier");
        let mut tier2 = StepDiskTier::new(disk2, &layout, plan, Vec::new()).unwrap();
        let (restored_len, restored_snap) = tier2
            .promote_snapshot(&longer(&k), 0)
            .expect("restart must restore full snapshot");
        assert_eq!(restored_len, k.len());
        assert_eq!(restored_snap.fed(), fed);
        assert_eq!(restored_snap.buffer(), expected_bytes.as_slice());
        assert_eq!(tier2.disk_stats().promotions, 1);
    }

    #[test]
    fn a_snapshot_buffer_of_the_wrong_length_is_refused() {
        let shape = shape(true);
        let short = vec![0u8; shape.bytes(1_100).unwrap() - 1];
        assert!(StateSnapshot::from_parts(shape.clone(), 1_100, short).is_err());
        let family = StateFamily::<u8>::new(&shape, 1_200);
        assert!(family.layout(1_201).is_err(), "longer than a session holds");
        assert!(family.layout(1_200).is_ok());
    }

    #[test]
    fn a_snapshot_of_another_shape_is_never_offered_or_landed() {
        let shape = shape(true);
        let family = StateFamily::<u8>::new(&shape, 1 << 20);
        let ours = snapshot(&shape, 1_100, 1);
        let view = family.view(&ours).expect("this load's snapshot is offered");
        assert_eq!((view.positions, view.bytes), (1_100, ours.payload_bytes()));
        // The same planes with another cache form, or without the record.
        for other in [
            shape_with(Some(4_096), Some(8_192), false),
            shape_with(Some(4_096), None, true),
        ] {
            assert!(family.view(&snapshot(&other, 1_100, 1)).is_none());
        }
        // A landing of the wrong length never becomes a snapshot.
        let mut family = family;
        let short = vec![0u8; shape.bytes(1_100).unwrap() - 1];
        assert!(family.finish_landing(short, 1_100).is_err());
        let whole = vec![0u8; shape.bytes(1_100).unwrap()];
        let landed = family.finish_landing(whole, 1_100).unwrap();
        assert_eq!((landed.fed(), landed.shape()), (1_100, &shape));
    }

    #[test]
    fn a_snapshot_of_a_looped_load_is_offered_whatever_descriptor_its_export_stamped() {
        let looped = crate::family::kv_disk::RecurrenceDescriptor {
            passes: 2,
            core: (3, 20),
            adapter: "ab".to_string(),
        };
        let stock = shape(true);
        let looped_shape = stock.clone().with_recurrence(looped.clone());
        let family = StateFamily::<u8>::new(&looped_shape, 1 << 20);
        let exported = snapshot(&stock, 1_100, 1);
        let view = family
            .view(&exported)
            .expect("the stock export of this load is offered");
        assert_eq!(view.positions, 1_100);
        let landed = snapshot(&looped_shape, 1_100, 1);
        assert_eq!(family.view(&landed).map(|view| view.positions), Some(1_100));
        let other = shape_with(Some(4_096), None, true).with_recurrence(looped);
        assert!(
            family.view(&snapshot(&other, 1_100, 1)).is_none(),
            "the same walk does not make another layout this load's"
        );
    }

    #[test]
    fn an_entry_of_no_positions_holds_only_the_fixed_state() {
        let shape = shape(true);
        let layout = entry_layout(&shape, 0).unwrap();
        assert_eq!(layout.object_bytes(), vec![4_096, 8_192]);
        assert_eq!(shape.bytes(0).unwrap(), 4_096 + 8_192);
        let attention_only = SnapshotShape::for_test(None, None, vec![true, false], 2, 64, true);
        assert!(entry_layout(&attention_only, 0).unwrap().objects.is_empty());
        assert_eq!(attention_only.bytes(0).unwrap(), 0);
    }

    #[test]
    fn a_restart_restores_the_written_buffer_byte_for_byte_into_its_only_owner() {
        let dir = tempfile::tempdir().unwrap();
        let shape = shape(true);
        let tip = written(dir.path(), &shape, 1_500, 3);
        // A new process: an empty store and the same directory.
        let mut family = StateFamily::<u8>::new(&shape, 1 << 20);
        let mut disk = open(dir.path(), &shape, NUMERIC).expect("the tier opens");
        let mut store = store();
        let prompt = longer(&tip);
        disk.promote(&mut family, &mut store, &0u8, &prompt);
        assert_eq!(disk.tier.counters.restored, 1);
        let restored = store.snapshots().next().expect("the entry is in the store");
        assert_eq!(restored.fed(), 1_500);
        assert_eq!(restored.shape(), &shape);
        assert_eq!(restored.buffer(), snapshot(&shape, 1_500, 3).buffer());
        // The store holds the only copy: the landing became the snapshot's buffer.
        assert_eq!(std::rc::Rc::strong_count(&restored.hold()), 2);
        // A prompt the store already covers is not read again.
        disk.promote(&mut family, &mut store, &0u8, &prompt);
        assert_eq!(disk.tier.counters.restored, 1);
    }

    #[test]
    fn a_spill_reads_the_stored_buffer_in_place_and_lets_go_once_written() {
        let dir = tempfile::tempdir().unwrap();
        let shape = shape(false);
        let family = StateFamily::<u8>::new(&shape, 1 << 20);
        let mut disk = open(dir.path(), &shape, NUMERIC).expect("the tier opens");
        let mut store = store();
        let first = put(&mut store, &shape, 1_200, 1);
        put(&mut store, &shape, 1_300, 2);
        let oldest = store
            .snapshots()
            .find(|snapshot| snapshot.fed() == 1_200)
            .unwrap()
            .hold();
        assert_eq!(
            std::rc::Rc::strong_count(&oldest),
            2,
            "the store and the test"
        );
        // A short host pushes the oldest entry out: the queued write holds the buffer itself.
        disk.spill_over_watermark(&family, &store, true);
        assert!(disk.pending());
        assert_eq!(std::rc::Rc::strong_count(&oldest), 3, "no packed copy");
        pump_until_idle(&mut disk, &family);
        assert!(disk.tier.cache.has_exact(&first));
        assert_eq!(disk.tier.counters.watermark.entries, 1);
        assert_eq!(std::rc::Rc::strong_count(&oldest), 2, "the write let go");
    }

    #[test]
    fn an_entry_of_another_cache_form_or_numeric_path_is_never_found() {
        let s_q8 = shape(true);
        let s_f16 = shape(false);
        let q8 = load_identity(&identity(), &s_q8, test_contract(&s_q8), NUMERIC.into());
        let f16 = load_identity(&identity(), &s_f16, test_contract(&s_f16), NUMERIC.into());
        let other_rope = load_identity(
            &identity(),
            &s_q8,
            test_contract(&s_q8),
            "card-step rope other".into(),
        );
        assert!(q8.is_complete());
        assert_ne!(q8.namespace(), f16.namespace());
        assert_ne!(q8.namespace(), other_rope.namespace());
        // The same load after a restart names the same entries.
        let again = load_identity(&identity(), &s_q8, test_contract(&s_q8), NUMERIC.into());
        assert_eq!(q8.namespace(), again.namespace());

        // An int8 entry on disk is a miss for an f16 load of the same directory.
        let dir = tempfile::tempdir().unwrap();
        let tip = written(dir.path(), &s_q8, 1_500, 4);
        let mut family = StateFamily::<u8>::new(&s_f16, 1 << 20);
        let mut disk = open(dir.path(), &s_f16, NUMERIC).expect("the tier opens");
        let mut store = store();
        disk.promote(&mut family, &mut store, &0u8, &longer(&tip));
        assert_eq!(disk.tier.counters.restored, 0);
        assert!(store.snapshots().next().is_none());
    }

    #[test]
    fn a_damaged_entry_is_a_counted_miss_that_is_removed() {
        let dir = tempfile::tempdir().unwrap();
        let shape = shape(true);
        let tip = written(dir.path(), &shape, 1_500, 5);
        // A flipped byte keeps the object's size: the entry is found at open and fails the
        // verification of its read.
        let victim = object_files(dir.path()).pop().unwrap();
        let mut bytes = std::fs::read(&victim).unwrap();
        let at = bytes.len() / 2;
        bytes[at] ^= 0x40;
        std::fs::write(&victim, bytes).unwrap();
        let mut family = StateFamily::<u8>::new(&shape, 1 << 20);
        let mut disk = open(dir.path(), &shape, NUMERIC).expect("the tier opens");
        assert_eq!(disk.tier.cache.entry_count(), 1, "found at open");
        let mut store = store();
        disk.promote(&mut family, &mut store, &0u8, &longer(&tip));
        assert_eq!(disk.tier.counters.restored, 0);
        assert_eq!(disk.tier.counters.missed, 1);
        assert!(
            store.snapshots().next().is_none(),
            "the prompt is prefilled"
        );
        assert_eq!(disk.tier.cache.entry_count(), 0, "the entry is removed");
    }

    #[test]
    fn a_truncated_entry_is_removed_when_the_tier_opens() {
        let dir = tempfile::tempdir().unwrap();
        let shape = shape(true);
        let tip = written(dir.path(), &shape, 1_500, 7);
        let victim = object_files(dir.path()).pop().unwrap();
        let bytes = std::fs::read(&victim).unwrap();
        std::fs::write(&victim, &bytes[..bytes.len() / 2]).unwrap();
        let mut family = StateFamily::<u8>::new(&shape, 1 << 20);
        let mut disk = open(dir.path(), &shape, NUMERIC).expect("the tier opens");
        assert_eq!(disk.tier.cache.entry_count(), 0, "removed before any read");
        let mut store = store();
        disk.promote(&mut family, &mut store, &0u8, &longer(&tip));
        assert_eq!(disk.tier.counters.restored, 0);
        assert!(
            store.snapshots().next().is_none(),
            "the prompt is prefilled"
        );
    }

    #[test]
    fn a_directory_that_cannot_be_written_keeps_the_tier_off() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("a-file");
        std::fs::write(&file, b"not a directory").unwrap();
        assert!(open(&file, &shape(true), NUMERIC).is_none());
    }

    /// The plan of a tier in `dir` whose entries `identity` names.
    fn plan_in(dir: &Path, identity: PrefixIdentity) -> DiskPlan {
        let resolved = Resolved {
            dir: dir.join("cache"),
            quota_bytes: 1 << 30,
            host_bytes: None,
        };
        let planned = Plan::On {
            resolved,
            origin: "test",
        };
        DiskPlan::of(planned, || Ok(identity))
            .expect("the digests")
            .expect("an on tier has a plan")
    }

    #[test]
    fn a_disk_plan_asks_for_the_digests_only_while_the_tier_is_on() {
        let off = DiskPlan::of(Plan::Off("prefix reuse is off".into()), || {
            panic!("a tier that is off names no entries")
        });
        assert!(matches!(off, Ok(None)));
        let on = plan_in(Path::new("/var/cache/fifi"), identity());
        assert_eq!(on.origin, "test");
        assert_eq!(on.identity, identity());
        let refused = DiskPlan::of(
            Plan::On {
                resolved: on.resolved,
                origin: "test",
            },
            || Err(EngError::Checkpoint("no header digest".into())),
        );
        assert!(matches!(refused, Err(EngError::Checkpoint(_))));
    }

    #[test]
    fn a_host_without_room_for_the_entry_reads_nothing() {
        let dir = tempfile::tempdir().unwrap();
        let shape = shape(true);
        let tip = written(dir.path(), &shape, 1_500, 6);
        let mut family = StateFamily::<u8>::new(&shape, 1 << 20).with_available(|_| Some(4_096));
        let mut disk = open(dir.path(), &shape, NUMERIC).expect("the tier opens");
        let mut store = store();
        disk.promote(&mut family, &mut store, &0u8, &longer(&tip));
        assert_eq!(disk.tier.counters.restored, 0);
        assert_eq!(disk.tier.counters.missed, 1);
        assert!(store.snapshots().next().is_none());
        assert_eq!(
            disk.tier.cache.entry_count(),
            1,
            "the entry stays for later"
        );
    }

    /// A cgroup the model read filled with page cache leaves a few bytes unused, though most of
    /// its charge is reclaimable. A save of an entry is admitted there, so a read of the same entry
    /// lands; where the save rule refuses the entry, the read does too and the prompt is prefilled.
    #[cfg(not(target_os = "macos"))]
    #[test]
    fn a_read_is_admitted_as_a_save_is_inside_a_cgroup_full_of_file_cache() {
        use crate::family::mem::{FAKE_HOST, HOST_MARGIN_BYTES, HostFacts};
        let dir = tempfile::tempdir().unwrap();
        let shape = shape(true);
        let fed = 1_500;
        let tip = written(dir.path(), &shape, fed, 8);
        let bytes = shape.bytes(fed).unwrap() as u64;
        let unused = 4_096;
        for (cache, admitted) in [
            (HOST_MARGIN_BYTES + bytes, true),
            (HOST_MARGIN_BYTES + bytes / 2, false),
        ] {
            let host = HostFacts::from_meminfo(
                "test",
                "MemTotal: 67108864 kB\nMemAvailable: 62914560 kB\n",
                Some(unused),
            )
            .unwrap()
            .with_reclaimable_cache(cache);
            assert!(
                host.budget() < bytes,
                "the cgroup leaves less than the entry unused"
            );
            assert_eq!(host.admit_payload(bytes, "a save").is_ok(), admitted);
            FAKE_HOST.with(|fake| *fake.borrow_mut() = Some(host));
            let mut family = StateFamily::<u8>::new(&shape, 1 << 20);
            let mut disk = open(dir.path(), &shape, NUMERIC).expect("the tier opens");
            let mut store = store();
            disk.promote(&mut family, &mut store, &0u8, &longer(&tip));
            FAKE_HOST.with(|fake| *fake.borrow_mut() = None);
            assert_eq!(disk.tier.counters.restored, u64::from(admitted));
            assert_eq!(disk.tier.counters.missed, u64::from(!admitted));
            assert_eq!(store.snapshots().next().is_some(), admitted);
        }
    }

    #[test]
    fn many_restores_keep_one_copy_of_each_stored_entry_and_free_the_rest() {
        let dir = tempfile::tempdir().unwrap();
        let shape = shape(false);
        let family = StateFamily::<u8>::new(&shape, 1 << 20);
        let mut disk = open(dir.path(), &shape, NUMERIC).expect("the tier opens");
        let mut writer = store();
        let tips: Vec<_> = (0..4)
            .map(|seed| {
                let tip = put(&mut writer, &shape, 1_100 + 50 * seed as usize, seed);
                disk.drain_within(&family, &writer, &PATIENT);
                tip
            })
            .collect();
        assert_eq!(disk.tier.cache.entry_count(), 4);
        drop(writer);
        // Eight requests in turn over four prompts, into a store that keeps two entries: every
        // request reads its entry again, since the store let it go two requests before.
        let mut family = StateFamily::<u8>::new(&shape, 1 << 20);
        let mut store = store();
        let mut seen = Vec::new();
        for round in 0..8 {
            disk.promote(
                &mut family,
                &mut store,
                &0u8,
                &longer(&tips[round % tips.len()]),
            );
            assert_eq!(disk.tier.counters.restored, round as u64 + 1);
            assert!(store.entries_len() <= 2);
            seen.extend(
                store
                    .snapshots()
                    .map(|snapshot| Rc::downgrade(&snapshot.hold())),
            );
        }
        // The buffers still alive are the ones the store holds, and the store is their only
        // owner: an entry the store let go is freed.
        let held: HashSet<*const Vec<u8>> = store
            .snapshots()
            .map(|snapshot| Rc::as_ptr(&snapshot.hold()))
            .collect();
        let alive: Vec<Rc<Vec<u8>>> = seen.iter().filter_map(Weak::upgrade).collect();
        let alive_at: HashSet<*const Vec<u8>> = alive.iter().map(Rc::as_ptr).collect();
        assert_eq!(alive_at, held, "evicted entries are freed");
        // Each held buffer: the store, plus one upgrade per time this test saw it.
        for buffer in &alive {
            let upgrades = alive
                .iter()
                .filter(|other| Rc::ptr_eq(other, buffer))
                .count();
            assert_eq!(Rc::strong_count(buffer), 1 + upgrades);
        }
    }

    #[test]
    fn verified_catalog_advertises_valid_entries_excludes_corrupt_and_tracks_read_rate() {
        let dir = tempfile::tempdir().expect("tempdir");
        let shape = shape(true);
        let fed = 1_500usize;
        let tip = written(dir.path(), &shape, fed, 17);

        // Reopen on the same identity: entry persists and is advertised with exact byte size.
        let mut disk = open(dir.path(), &shape, NUMERIC).expect("reopen matching load");
        let entries = disk.verified_catalog_entries(1 << 20);
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].0.as_ref(), tip.as_slice());
        let expected_bytes = shape.bytes(fed).expect("shape bytes") as u64;
        assert_eq!(entries[0].1, expected_bytes);

        // Entries exceeding the session ceiling are never advertised.
        assert!(disk.verified_catalog_entries(fed - 1).is_empty());

        // Conservative estimate before first observed read, then updated after verified promote.
        let warmup_ms = disk.estimate_read_ms(expected_bytes);
        assert!(
            warmup_ms > 12.0,
            "warmup estimate must include base overhead"
        );
        let mut family = StateFamily::<u8>::new(&shape, 1 << 20);
        let mut st = store();
        disk.promote(&mut family, &mut st, &0u8, &longer(&tip));
        assert_eq!(disk.tier.counters.restored, 1);
        let observed_ms = disk.estimate_read_ms(expected_bytes);
        assert!(observed_ms.is_finite() && observed_ms > 12.0);
        drop(disk);

        // Different numeric path (foreign namespace) must never advertise this entry.
        let foreign = open(dir.path(), &shape, "card-step kv f16; rope other").expect("foreign");
        assert!(foreign.verified_catalog_entries(1 << 20).is_empty());
        drop(foreign);

        // Corrupting/deleting a stored object removes the entry from verified_catalog_entries.
        let disk2 = open(dir.path(), &shape, NUMERIC).expect("reopen");
        assert_eq!(disk2.verified_catalog_entries(1 << 20).len(), 1);
        let objs = object_files(dir.path());
        assert!(!objs.is_empty());
        std::fs::remove_file(&objs[0]).expect("remove object");
        assert!(
            disk2.verified_catalog_entries(1 << 20).is_empty(),
            "missing object must prevent advertising disk entry to SLO"
        );
    }

    #[test]
    fn drain_pending_flushes_in_flight_periodic_and_block_spills() {
        for kind in [SaveKind::Periodic, SaveKind::Block] {
            let dir = tempfile::tempdir().expect("tempdir");
            // Choose a payload > PUMP_EMIT_BYTES (4 MiB) so spill_snapshot leaves the write
            // mid-copy in DiskTier::copying when graceful shutdown begins.
            let shape = shape(false);
            let fed = 6_000usize;
            assert!(
                shape.bytes(fed).expect("shape bytes") > PUMP_EMIT_BYTES,
                "test snapshot must exceed PUMP_EMIT_BYTES to stay in flight"
            );
            let snap = snapshot(&shape, fed, 42);
            let expected_bytes = snap.buffer().to_vec();
            let k = key(fed + 1, 9);
            let plan = CheckpointPlan::new(1_024, 2, shape.has_recurrent(), None, 1)
                .expect("checkpoint plan");

            let disk = open(dir.path(), &shape, NUMERIC).expect("open disk");
            let mut tier =
                StepDiskTier::with_shape(disk, shape.clone(), fed + 1_024, plan, Vec::new());
            assert!(tier.spill_snapshot(&k, kind, snap));
            assert!(
                tier.pending(),
                "expected {kind:?} snapshot to remain in flight after initial PUMP_EMIT_BYTES"
            );

            let outcome = tier.drain_pending_with_bound(&PATIENT);
            assert!(
                outcome.persisted && !outcome.pending && !outcome.failed_or_timed_out,
                "drain_pending must flush in-flight {kind:?} spill, got {outcome:?}"
            );
            assert_eq!(outcome.last_durable_positions, Some(fed));
            assert!(tier.has_exact(&k));
            drop(tier);

            let reopened_disk = open(dir.path(), &shape, NUMERIC).expect("reopen disk");
            let mut reopened =
                StepDiskTier::with_shape(reopened_disk, shape, fed + 1_024, plan, Vec::new());
            let prompt = longer(&k);
            let (restored_len, restored_snap) = reopened
                .promote_snapshot(&prompt, 0)
                .expect("reopened tier must restore drained periodic/block snapshot");
            assert_eq!(restored_len, k.len());
            assert_eq!(restored_snap.fed(), fed);
            assert_eq!(restored_snap.buffer(), expected_bytes.as_slice());
        }
    }

    #[test]
    fn promote_snapshot_filters_off_lattice_candidates_and_shortens_to_chunk_multiple() {
        let dir = tempfile::tempdir().expect("tempdir");
        let shape = shape(false);
        let plan = CheckpointPlan::new(1024, 2, true, None, 1).expect("plan");
        let disk = open(dir.path(), &shape, NUMERIC).expect("open");
        let mut tier = StepDiskTier::with_shape(disk, shape.clone(), 16_384, plan, Vec::new());

        let prompt = key(3_400, 41);
        let snap_2048 = snapshot(&shape, 2_047, 7);
        let snap_2560 = snapshot(&shape, 2_559, 19);
        assert!(tier.spill_snapshot(&prompt[..2_048], SaveKind::Block, snap_2048.clone()));
        assert!(tier.spill_snapshot(&prompt[..2_560], SaveKind::Tip, snap_2560.clone()));
        let outcome = tier.drain_pending_with_bound(&PATIENT);
        assert!(outcome.persisted && !outcome.failed_or_timed_out);
        drop(tier);

        let disk2 = open(dir.path(), &shape, NUMERIC).expect("reopen");
        let mut tier2 = StepDiskTier::with_shape(disk2, shape.clone(), 16_384, plan, Vec::new());
        let (key_len, restored) = tier2
            .promote_snapshot_aligned(&prompt[..3_000], 0, 1024)
            .expect("aligned checkpoint promoted");
        assert_eq!(key_len, 2_048);
        assert_eq!(restored.buffer(), snap_2048.buffer());
        assert_eq!(tier2.disk_stats().promotions, 1);
        assert_eq!(tier2.disk_stats().shortened_promotions, 1);
        assert_eq!(
            tier2.last_tier().source,
            crate::sched::job::PrefixSource::Disk
        );

        let (exact_len, exact_snap) = tier2
            .promote_snapshot_aligned(&prompt[..3_000], 0, 1)
            .expect("exact tip promoted under piece=1");
        assert_eq!(exact_len, 2_560);
        assert_eq!(exact_snap.buffer(), snap_2560.buffer());

        // Lose only the tip after indexing. A retry must respect the original RAM floor.
        let entries = dir.path().join("cache/entries");
        let remove_tip = || {
            for entry in std::fs::read_dir(&entries).unwrap() {
                let path = entry.unwrap().path();
                let manifest: crate::family::expert_bank::disk_store::Manifest =
                    serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
                if manifest.tokens_equal(&prompt[..2_560]) {
                    std::fs::remove_file(path).unwrap();
                    return;
                }
            }
            panic!("tip manifest not found");
        };
        remove_tip();
        let before = tier2.disk.tier.counters.restored;
        assert!(
            tier2
                .promote_snapshot_aligned(&prompt[..3_000], 2_048, 1)
                .is_none()
        );
        assert_eq!(tier2.disk.tier.counters.restored, before);
        assert!(tier2.has_exact(&prompt[..2_048]));
        assert!(!tier2.has_exact(&prompt[..2_560]));

        // Without RAM coverage, the outer loop can land the shorter snapshot exactly once.
        assert!(tier2.spill_snapshot(&prompt[..2_560], SaveKind::Tip, snap_2560));
        assert!(tier2.drain_pending_with_bound(&PATIENT).persisted);
        remove_tip();
        let (len, snap) = tier2
            .promote_snapshot_aligned(&prompt[..3_000], 0, 1)
            .unwrap();
        assert_eq!(len, 2_048);
        assert_eq!(snap.buffer(), snap_2048.buffer());
        assert_eq!(tier2.disk.tier.counters.restored, before + 1);
    }

    #[test]
    fn raon1_serial_disk_tier_stays_off_without_explicit_storage_opt_in() {
        let dir = tempfile::tempdir().expect("tempdir");
        let shape = shape(false);
        let text_id = crate::tokenizer::TokenizerIdentity {
            tokenizer_json: [1u8; 32],
            tokenizer_config_json: [2u8; 32],
            chat_template_jinja: [3u8; 32],
            generation_config_json: [4u8; 32],
        };
        // With `prefix_reuse = true` and `kv_cache = None`, `default_on = false` must NOT create
        // a cache directory or open disk persistence.
        let unconfigured = open_serial_disk_tier(
            "raon1",
            "raon1",
            "step.raon1",
            "cuda.single-card",
            None,
            true,
            "weights-raon".into(),
            &text_id,
            &shape,
            16_384,
            &PositionEncoding::None,
            1024,
            "raon1-cuda-f16-mla".into(),
            false,
        )
        .expect("plan none");
        assert!(
            unconfigured.is_none(),
            "in-memory prefix_reuse alone must not enable NVMe persistence"
        );

        let kv_dir = dir.path().join("raon-kv");
        let explicit_cfg = crate::family::kv_disk::KvCacheSettings {
            enabled: Some(true),
            dir: Some(kv_dir.clone()),
            quota_bytes: Some(1 << 30),
        };
        let configured = open_serial_disk_tier(
            "raon1",
            "raon1",
            "step.raon1",
            "cuda.single-card",
            Some(&explicit_cfg),
            true,
            "weights-raon".into(),
            &text_id,
            &shape,
            16_384,
            &PositionEncoding::None,
            1024,
            "raon1-cuda-f16-mla".into(),
            false,
        )
        .expect("plan explicit");
        assert!(configured.is_some(), "explicit kv_cache must enable tier");
        assert!(kv_dir.is_dir());
    }

    #[test]
    fn latency_aware_restore_gate_skips_slow_short_restore_and_promotes_long_context() {
        let dir = tempfile::tempdir().expect("tempdir");
        // Sliding-window hybrid geometry: large fixed ring/record base + modest per-position KV,
        // mirroring families where short-context snapshot restoration exceeds cold prefill time.
        let layout = StepStateLayout::builder(32_768)
            .recurrent(16, 8_192, 65_536) // ~4.72 MiB fixed recurrent state
            .push_attention(AttentionSpec::uniform(
                KvFormat::F16,
                KvRowShape {
                    heads_kv: 2,
                    head_dim: 64,
                },
                None,
            ))
            .finalize()
            .expect("layout");
        let shape = SnapshotShape::from_layout(&layout, 0).expect("shape");
        let plan = CheckpointPlan::new(1, 2, true, None, 1).expect("plan");
        let disk = open(dir.path(), &shape, NUMERIC).expect("open");
        let mut tier = StepDiskTier::with_shape(disk, shape.clone(), 32_768, plan, Vec::new());

        let short_prompt = key(2_000, 77);
        let long_prompt = key(18_000, 88);
        let short_snap = snapshot(&shape, 1_275, 11);
        let long_snap = snapshot(&shape, 16_383, 22);
        assert!(tier.spill_snapshot(&short_prompt[..1_276], SaveKind::Tip, short_snap));
        assert!(tier.spill_snapshot(&long_prompt[..16_384], SaveKind::Tip, long_snap.clone()));
        let outcome = tier.drain_pending_with_bound(&PATIENT);
        assert!(outcome.persisted && !outcome.failed_or_timed_out);

        // Calibrate fast prefill (8.0 tok/ms) and slow restore (30,000 B/ms):
        // - Short prompt (1,372 tokens, 1,276 cached -> ~5.37 MiB):
        //   T_restore (~191 ms) + T_delta (12 ms) = 203 ms > T_cold (171.4 ms) -> skip to cold!
        // - Long prompt (17,000 tokens, 16,384 cached -> ~13.11 MiB):
        //   T_restore (~449 ms) + T_delta (77 ms) = 526 ms <= T_cold (2,125 ms) -> promote NVMe!
        let _cost_guard = crate::family::kv_disk::cost::cost_gate_test_guard();
        tier.record_prefill_sample(1_600, 200.0);
        tier.record_restore_sample(3_000_000, 100.0);

        let short_cost = tier
            .estimate_restore_cost(1_372, 0, 1_276)
            .expect("short cost");
        assert!(
            !short_cost.favors_restore(),
            "short restore must lose to cold prefill: {short_cost:?}"
        );
        assert!(
            tier.promote_snapshot_for_prompt(&short_prompt[..1_372], 1_372, 0, 1)
                .is_none(),
            "cost gate must select cold prefill on short request"
        );
        assert_eq!(tier.disk_stats().cost_skipped_promotions, 1);
        assert_eq!(tier.disk_stats().promotions, 0);
        // Valid disk checkpoints must remain intact after a cost skip.
        assert!(tier.has_exact(&short_prompt[..1_276]));
        assert!(tier.has_exact(&long_prompt[..16_384]));

        let long_cost = tier
            .estimate_restore_cost(17_000, 0, 16_384)
            .expect("long cost");
        assert!(
            long_cost.favors_restore(),
            "long restore must beat cold prefill: {long_cost:?}"
        );
        let (restored_len, restored_snap) = tier
            .promote_snapshot_for_prompt(&long_prompt[..17_000], 17_000, 0, 1)
            .expect("cost gate must promote long-context checkpoint");
        assert_eq!(restored_len, 16_384);
        assert_eq!(restored_snap.buffer(), long_snap.buffer());
        assert_eq!(tier.disk_stats().promotions, 1);

        // Two-regime check: recording a slow weight-bound MoE delta (`96` rows in `192 ms` =
        // `0.5 tok/ms`) must update `delta_prefill_ms` without contaminating `bypassed_rows / bulk_rate`!
        tier.record_prefill_sample(96, 192.0);
        let short_moe = tier
            .estimate_restore_cost(1_372, 0, 1_276)
            .expect("moe cost");
        assert!(
            !short_moe.favors_restore(),
            "slow MoE delta must not inflate bypassed cold prefill: {short_moe:?}"
        );
    }

    #[test]
    fn flash_next_prefix_identity_disk_tier_stays_off_without_opt_in_and_ple_tail_roundtrips() {
        use crate::family::step::snapshot::{
            host_ple_tail_bytes, pack_host_ple_tail, unpack_host_ple_tail,
        };
        for hist in [&[][..], &[42u32][..], &[17u32, 99u32][..]] {
            let ring = vec![0.25f32, -1.5, 3.75, 0.0];
            let packed = pack_host_ple_tail(hist, &ring).expect("pack ple tail");
            assert_eq!(packed.len(), host_ple_tail_bytes(ring.len()).unwrap());
            let (got_h, got_r) = unpack_host_ple_tail(&packed, ring.len()).expect("unpack");
            assert_eq!(got_h, hist);
            assert_eq!(got_r, ring);
        }
        assert!(pack_host_ple_tail(&[1, 2, 3], &[0.0]).is_err());
        let mut bad_nan = pack_host_ple_tail(&[1], &[0.0, 1.0]).unwrap();
        let len = bad_nan.len();
        bad_nan[len - 4..].copy_from_slice(&f32::NAN.to_le_bytes());
        assert!(unpack_host_ple_tail(&bad_nan, 2).is_err());

        let dir = tempfile::tempdir().expect("tempdir");
        let shape = shape(false)
            .with_extra_fixed_tail(host_ple_tail_bytes(8).unwrap())
            .expect("shape with tail");
        let id = PrefixIdentity::pinned("flash-weights", "flash-tok", "flash-tmpl");
        let off = open_prefix_identity_disk_tier(
            "flash-next",
            "flash_next",
            "step.flash_next",
            "cuda.single-card",
            None,
            true,
            &id,
            &shape,
            4_096,
            1,
            "flash-next-cuda-qsa".into(),
        )
        .expect("plan off");
        assert!(off.is_none());

        let kv_dir = dir.path().join("flash-kv");
        let cfg = crate::family::kv_disk::KvCacheSettings {
            enabled: Some(true),
            dir: Some(kv_dir.clone()),
            quota_bytes: Some(1 << 30),
        };
        let on = open_prefix_identity_disk_tier(
            "flash-next",
            "flash_next",
            "step.flash_next",
            "cuda.single-card",
            Some(&cfg),
            true,
            &id,
            &shape,
            4_096,
            1,
            "flash-next-cuda-qsa".into(),
        )
        .expect("plan on");
        assert!(on.is_some());
        assert!(kv_dir.is_dir());
    }

    #[test]
    fn inkling_breakeven_band_tracks_nvme_contention_and_preserves_checkpoints() {
        // Pin the exact Inkling 2 Mini 48-visit snapshot geometry (40 SWA w=1024 + 8 global F32
        // visits + 3,833,856 B causal conv fixed slab) around its empirical 1,088/1,184-token
        // breakeven boundary under varying NVMe contention.
        let mut visits = Vec::with_capacity(48);
        let row_shape = KvRowShape {
            heads_kv: 8,
            head_dim: 128,
        };
        for idx in 0..48usize {
            let window = (idx < 40).then_some(WindowSnapshotSpec {
                window: 1_024,
                rollback_slack: 0,
            });
            visits.push(VisitSnapshotShape {
                row_shape,
                k_format: KvFormat::F32,
                v_format: Some(KvFormat::F32),
                window,
                indexer: None,
            });
        }
        let inkling_shape = SnapshotShape::from_visits(Some(3_833_856), None, visits)
            .with_recurrent_kind(RecurrentKind::Conv)
            .with_position_encoding(PositionEncoding::Relative);

        assert_eq!(inkling_shape.bytes(1_087).unwrap(), 410_615_808);
        assert_eq!(inkling_shape.bytes(3_071).unwrap(), 540_639_232);
        assert_eq!(inkling_shape.bytes(6_143).unwrap(), 741_965_824);

        let dir = tempfile::tempdir().expect("tempdir");
        let plan = CheckpointPlan::new(1, 2, true, None, 1).expect("plan");
        let disk = open(dir.path(), &inkling_shape, NUMERIC).expect("open inkling");
        let mut tier =
            StepDiskTier::with_shape(disk, inkling_shape.clone(), 8_192, plan, Vec::new());

        // Calibrate two-regime MoE rates matching measured RTX 3090 Inkling 2 behavior:
        // bulk prefill (~2.69 tok/ms) + slow weight-bound 96-row delta (~0.405 tok/ms).
        tier.record_prefill_sample(1_088, 404.0);
        tier.record_prefill_sample(96, 237.3);

        // 1. Contended NVMe (~352.7 MB/s -> 1,164.3 ms restore for 410.6 MB):
        //    short (1,088/1,184) must select COLD, while long (6,144/6,240) selects RESTORE.
        tier.record_restore_sample(410_615_808, 1_164.3);
        let contended_short = tier
            .estimate_restore_cost(1_184, 0, 1_088)
            .expect("contended short");
        let contended_long = tier
            .estimate_restore_cost(6_240, 0, 6_144)
            .expect("contended long");
        assert!(
            !contended_short.favors_restore(),
            "contended NVMe short (1,088/1,184) must choose cold: {contended_short:?}"
        );
        assert!(
            (contended_short.cold_prefill_ms - 641.3).abs() < 5.0,
            "two-regime cold prefill estimate must stay near 641 ms, got {:.1}",
            contended_short.cold_prefill_ms
        );
        assert!(
            contended_long.favors_restore(),
            "contended NVMe long (6,144/6,240) must still favor restore: {contended_long:?}"
        );
        drop(tier);

        // 2. Sweep across the ~1,040 MB/s breakeven band for short (1,088/1,184):
        //    800 MB/s stays COLD while medium/long favor RESTORE; 1,500 MB/s flips short to RESTORE.
        for (rate_bytes_per_ms, expect_short_restore) in [(800_000.0, false), (1_500_000.0, true)] {
            let disk = open(dir.path(), &inkling_shape, NUMERIC).expect("reopen inkling");
            let mut sweep =
                StepDiskTier::with_shape(disk, inkling_shape.clone(), 8_192, plan, Vec::new());
            sweep.record_prefill_sample(1_088, 404.0);
            sweep.record_prefill_sample(96, 237.3);
            sweep.record_restore_sample(410_615_808, 410_615_808.0 / rate_bytes_per_ms);
            let short = sweep.estimate_restore_cost(1_184, 0, 1_088).unwrap();
            let medium = sweep.estimate_restore_cost(3_168, 0, 3_072).unwrap();
            let long = sweep.estimate_restore_cost(6_240, 0, 6_144).unwrap();
            assert_eq!(
                short.favors_restore(),
                expect_short_restore,
                "breakeven flip mismatch at {rate_bytes_per_ms} B/ms: {short:?}"
            );
            assert!(
                medium.favors_restore(),
                "medium must favor restore at {rate_bytes_per_ms} B/ms: {medium:?}"
            );
            assert!(
                long.favors_restore(),
                "long must favor restore at {rate_bytes_per_ms} B/ms: {long:?}"
            );

            // Repeated slow 96-row MoE deltas must never contaminate bypassed bulk cold prefill.
            let cold_before = short.cold_prefill_ms - short.delta_prefill_ms;
            sweep.record_prefill_sample(96, 240.0);
            let short_after = sweep.estimate_restore_cost(1_184, 0, 1_088).unwrap();
            let cold_after = short_after.cold_prefill_ms - short_after.delta_prefill_ms;
            assert!(
                (cold_after - cold_before).abs() < 1e-6,
                "small delta polluted bulk bypassed prefill: before={cold_before}, after={cold_after}"
            );
        }

        // 3. Live promote recovery: a valid on-disk 1,088-token checkpoint skipped during NVMe
        //    contention must remain intact and promote once storage bandwidth recovers.
        //    Size the live snapshot (~17.5 MiB) so a 600 ms contended restore (~29 MB/s) stays
        //    above MIN_RESTORE_BYTES_PER_MS (20 MB/s) without clamping.
        let compact_shape = SnapshotShape::from_visits(
            Some(4 << 20),
            None,
            vec![
                VisitSnapshotShape {
                    row_shape: KvRowShape {
                        heads_kv: 2,
                        head_dim: 64,
                    },
                    k_format: KvFormat::F32,
                    v_format: Some(KvFormat::F32),
                    window: None,
                    indexer: None,
                };
                12
            ],
        )
        .with_recurrent_kind(RecurrentKind::Conv)
        .with_position_encoding(PositionEncoding::Relative);
        let compact_dir = tempfile::tempdir().expect("compact tempdir");
        let compact_disk = open(compact_dir.path(), &compact_shape, NUMERIC).expect("open compact");
        let mut live =
            StepDiskTier::with_shape(compact_disk, compact_shape.clone(), 4_096, plan, Vec::new());
        let prompt = key(1_184, 51);
        let snap = snapshot(&compact_shape, 1_087, 73);
        let bytes = snap.buffer().len() as u64;
        assert!(bytes >= 16_000_000, "live snapshot too small: {bytes}");
        assert!(live.spill_snapshot(&prompt[..1_088], SaveKind::Tip, snap.clone()));
        let outcome = live.drain_pending_with_bound(&PATIENT);
        assert!(outcome.persisted && !outcome.failed_or_timed_out);

        let _cost_guard = crate::family::kv_disk::cost::cost_gate_test_guard();
        live.record_prefill_sample(1_088, 404.0);
        live.record_prefill_sample(96, 237.3);
        // Slow contended restore (600 ms > 404 ms bypassed bulk prefill): skip & preserve entry.
        live.record_restore_sample(bytes, 600.0);
        assert!(
            live.promote_snapshot_for_prompt(&prompt, 1_184, 0, 1)
                .is_none(),
            "contended NVMe must skip short restore"
        );
        assert_eq!(live.disk_stats().cost_skipped_promotions, 1);
        assert!(
            live.has_exact(&prompt[..1_088]),
            "skipped checkpoint must remain durable on disk"
        );

        // Once NVMe recovers well above breakeven, the preserved checkpoint promotes cleanly.
        for _ in 0..8 {
            live.record_restore_sample(bytes, 40.0);
        }
        let (restored_len, restored_snap) = live
            .promote_snapshot_for_prompt(&prompt, 1_184, 0, 1)
            .expect("recovered NVMe must promote preserved checkpoint");
        assert_eq!(restored_len, 1_088);
        assert_eq!(restored_snap.buffer(), snap.buffer());
        assert_eq!(live.disk_stats().promotions, 1);
    }

    #[test]
    fn mlx_canonical_snapshot_flag_defaults_on_and_honors_rollback() {
        assert!(mlx_canonical_snapshot_enabled(None));
        assert!(mlx_canonical_snapshot_enabled(Some("1")));
        assert!(mlx_canonical_snapshot_enabled(Some("true")));
        assert!(mlx_canonical_snapshot_enabled(Some("")));
        assert!(!mlx_canonical_snapshot_enabled(Some("0")));
        assert!(!mlx_canonical_snapshot_enabled(Some(" 0 ")));
        assert!(!mlx_canonical_snapshot_enabled(Some("false")));
        assert!(!mlx_canonical_snapshot_enabled(Some("OFF")));
        assert!(!mlx_canonical_snapshot_enabled(Some("no")));
    }

    #[test]
    fn mlx_incremental_snapshot_flag_defaults_on_and_honors_rollback() {
        assert!(mlx_incremental_snapshot_enabled(None));
        assert!(mlx_incremental_snapshot_enabled(Some("1")));
        assert!(mlx_incremental_snapshot_enabled(Some("true")));
        assert!(!mlx_incremental_snapshot_enabled(Some("0")));
        assert!(!mlx_incremental_snapshot_enabled(Some("false")));
        assert!(!mlx_incremental_snapshot_enabled(Some("OFF")));
        assert!(!mlx_incremental_snapshot_enabled(Some("no")));
    }

    #[test]
    fn framed_layout_rows_and_entry_layout_framed_preserve_full_frames_across_growth() {
        use super::super::snapshot::VisitSnapshotShape;

        let q36_shape = |fmt: KvFormat| {
            SnapshotShape::from_visits(
                Some(4_096),
                Some(8_192),
                vec![
                    VisitSnapshotShape {
                        row_shape: KvRowShape {
                            heads_kv: 2,
                            head_dim: 256,
                        },
                        k_format: fmt,
                        v_format: Some(fmt),
                        window: None,
                        indexer: None,
                    };
                    10
                ],
            )
        };
        let affine8_bf16 = KvFormat::Affine8 {
            group: 64,
            param_bytes: 2,
        };
        let affine8_f32 = KvFormat::Affine8 {
            group: 64,
            param_bytes: 4,
        };
        let shape_q8 = q36_shape(affine8_bf16);
        // Load-constant power-of-two frame rows align with 4096-token blocks at 32K, 256K, and 512K.
        assert_eq!(framed_layout_rows(&shape_q8, 32_768).unwrap(), 4_096);
        assert_eq!(framed_layout_rows(&shape_q8, 262_144).unwrap(), 16_384);
        assert_eq!(framed_layout_rows(&shape_q8, 524_288).unwrap(), 32_768);

        // Verify exact partition and full-frame byte invariance across growth for F32, Bf16, Affine8.
        for fmt in [KvFormat::F32, KvFormat::Bf16, affine8_bf16, affine8_f32] {
            let shape = q36_shape(fmt);
            let frame_rows = 512usize;
            let build_slab = |positions: usize, fixed_tag: u8| -> Vec<u8> {
                let mut slab = Vec::with_capacity(shape.bytes(positions).unwrap());
                slab.extend(vec![fixed_tag; shape.ring.unwrap()]);
                slab.extend(vec![fixed_tag.wrapping_add(1); shape.record.unwrap()]);
                let sub_rows = plane_subtensor_row_bytes(fmt, shape.visits[0].row_shape).unwrap();
                for (visit_idx, _) in shape.visits.iter().enumerate() {
                    for plane_idx in 0..2usize {
                        for (sub_idx, &row_bytes) in sub_rows.iter().enumerate() {
                            for head in 0..2usize {
                                for pos in 0..positions {
                                    let b = ((visit_idx * 31
                                        + plane_idx * 17
                                        + sub_idx * 7
                                        + head * 3
                                        + pos)
                                        & 0xFF) as u8;
                                    slab.extend(std::iter::repeat_n(b, row_bytes));
                                }
                            }
                        }
                    }
                }
                assert_eq!(slab.len(), shape.bytes(positions).unwrap());
                slab
            };

            let slab_short = build_slab(1_280, 0x11);
            let slab_long = build_slab(2_048, 0x22);
            let layout_short = entry_layout_framed(&shape, 1_280, frame_rows).unwrap();
            let layout_long = entry_layout_framed(&shape, 2_048, frame_rows).unwrap();

            // Every byte of the canonical slab must be covered exactly once.
            for (layout, slab) in [(&layout_short, &slab_short), (&layout_long, &slab_long)] {
                let mut covered = vec![0u8; slab.len()];
                for run in layout.flat() {
                    for slot in &mut covered[run.slab..run.slab + run.bytes] {
                        *slot += 1;
                    }
                }
                assert!(covered.iter().all(|&c| c == 1));
            }

            // Full frames [0..512) and [512..1024) must have bit-identical bytes across 1280 vs 2048.
            let extract = |layout: &SlabLayout, slab: &[u8], obj_idx: usize| -> Vec<u8> {
                let mut out = Vec::new();
                for run in &layout.objects[obj_idx] {
                    out.extend_from_slice(&slab[run.slab..run.slab + run.bytes]);
                }
                out
            };
            let mut compared = 0usize;
            for (idx_s, role_s) in layout_short.roles.iter().enumerate() {
                if let ObjectRole::PageChunk {
                    layer,
                    first_pos,
                    valid_rows,
                } = *role_s
                    && valid_rows == frame_rows as u64
                {
                    let idx_l = layout_long
                        .roles
                        .iter()
                        .position(|r| {
                            *r == ObjectRole::PageChunk {
                                layer,
                                first_pos,
                                valid_rows,
                            }
                        })
                        .expect("matching full frame in longer layout");
                    assert_eq!(
                        extract(&layout_short, &slab_short, idx_s),
                        extract(&layout_long, &slab_long, idx_l),
                        "full frame (layer={layer}, first_pos={first_pos}) must be invariant across growth"
                    );
                    compared += 1;
                }
            }
            assert_eq!(compared, 20, "10 layers x 2 full frames compared");
        }
    }

    #[test]
    fn entry_layout_framed_row_major_preserves_full_frames_for_mixed_f16_and_int8() {
        use super::super::snapshot::{VisitSnapshotShape, WindowSnapshotSpec};

        let int8_fmt = KvFormat::Int8 {
            group: 32,
            scale_bytes: 2,
        };
        let build_inkling_shape = |global_fmt: KvFormat| {
            let mut visits = Vec::with_capacity(48);
            for slot in 0..48 {
                let is_global = slot % 6 == 5;
                let fmt = if is_global { global_fmt } else { KvFormat::F16 };
                visits.push(VisitSnapshotShape {
                    row_shape: KvRowShape {
                        heads_kv: 8,
                        head_dim: 128,
                    },
                    k_format: fmt,
                    v_format: Some(fmt),
                    window: (!is_global).then_some(WindowSnapshotSpec {
                        window: 1024,
                        rollback_slack: 0,
                    }),
                    indexer: None,
                });
            }
            SnapshotShape::from_visits(Some(48 * 3 * 2560 * 4), None, visits)
        };

        let f16_shape = build_inkling_shape(KvFormat::F16);
        let int8_shape = build_inkling_shape(int8_fmt);
        let f32_shape = {
            let mut s = build_inkling_shape(KvFormat::F32);
            for v in &mut s.visits {
                v.k_format = KvFormat::F32;
                v.v_format = Some(KvFormat::F32);
            }
            s
        };

        // Frame geometry stays within Honeycomb's 256-dependency manifest bound up to 512K.
        assert_eq!(framed_layout_rows(&f16_shape, 65_536).unwrap(), 4_096);
        assert_eq!(framed_layout_rows(&f16_shape, 262_144).unwrap(), 16_384);
        assert_eq!(framed_layout_rows(&int8_shape, 524_288).unwrap(), 32_768);
        let layout_512k = entry_layout_framed_row_major(&int8_shape, 524_288, 32_768).unwrap();
        assert_eq!(layout_512k.objects.len(), 1 + 80 + 8 * 16);
        assert!(layout_512k.objects.len() <= 256);

        // Native compact format cuts snapshot footprint by ~2.0x (F16) and ~3.7x (Int8) vs F32.
        let bytes_256k_f16 = f16_shape.bytes(262_144).unwrap();
        let bytes_256k_f32 = f32_shape.bytes(262_144).unwrap();
        assert!(bytes_256k_f32 as f64 / bytes_256k_f16 as f64 > 1.99);
        let bytes_512k_int8 = int8_shape.bytes(524_288).unwrap();
        let bytes_512k_f32 = f32_shape.bytes(524_288).unwrap();
        assert!(bytes_512k_f32 as f64 / bytes_512k_int8 as f64 > 3.70);

        // Verify exact byte partition and full-frame invariance across growth for F16 and Int8.
        for global_fmt in [KvFormat::F16, int8_fmt] {
            let shape = SnapshotShape::from_visits(
                Some(256),
                None,
                vec![
                    VisitSnapshotShape {
                        row_shape: KvRowShape {
                            heads_kv: 8,
                            head_dim: 128,
                        },
                        k_format: KvFormat::F16,
                        v_format: Some(KvFormat::F16),
                        window: Some(WindowSnapshotSpec {
                            window: 64,
                            rollback_slack: 0,
                        }),
                        indexer: None,
                    },
                    VisitSnapshotShape {
                        row_shape: KvRowShape {
                            heads_kv: 8,
                            head_dim: 128,
                        },
                        k_format: global_fmt,
                        v_format: Some(global_fmt),
                        window: None,
                        indexer: None,
                    },
                ],
            );
            let frame_rows = 512usize;
            let build_row_major_slab = |positions: usize, fixed_tag: u8| -> Vec<u8> {
                let mut slab = vec![fixed_tag; shape.ring.unwrap()];
                for (visit_idx, visit) in shape.visits.iter().enumerate() {
                    let range = visit.stored_range(positions);
                    let row_bytes = visit
                        .k_format
                        .plane_position_bytes(visit.row_shape)
                        .unwrap() as usize;
                    for plane in 0..2usize {
                        for pos in range.clone() {
                            let b = ((visit_idx * 41 + plane * 19 + pos) & 0xFF) as u8;
                            slab.extend(std::iter::repeat_n(b, row_bytes));
                        }
                    }
                }
                assert_eq!(slab.len(), shape.bytes(positions).unwrap());
                slab
            };

            let slab_short = build_row_major_slab(1_280, 0x33);
            let slab_long = build_row_major_slab(2_048, 0x44);
            let layout_short = entry_layout_framed_row_major(&shape, 1_280, frame_rows).unwrap();
            let layout_long = entry_layout_framed_row_major(&shape, 2_048, frame_rows).unwrap();
            for (layout, slab) in [(&layout_short, &slab_short), (&layout_long, &slab_long)] {
                let mut covered = vec![0u8; slab.len()];
                for run in layout.flat() {
                    for slot in &mut covered[run.slab..run.slab + run.bytes] {
                        *slot += 1;
                    }
                }
                assert!(covered.iter().all(|&c| c == 1));
            }
            let extract = |layout: &SlabLayout, slab: &[u8], obj_idx: usize| -> Vec<u8> {
                let mut out = Vec::new();
                for run in &layout.objects[obj_idx] {
                    out.extend_from_slice(&slab[run.slab..run.slab + run.bytes]);
                }
                out
            };
            let mut compared = 0usize;
            for (idx_s, role_s) in layout_short.roles.iter().enumerate() {
                if let ObjectRole::PageChunk {
                    layer,
                    first_pos,
                    valid_rows,
                } = *role_s
                    && valid_rows == frame_rows as u64
                {
                    let idx_l = layout_long
                        .roles
                        .iter()
                        .position(|r| {
                            *r == ObjectRole::PageChunk {
                                layer,
                                first_pos,
                                valid_rows,
                            }
                        })
                        .expect("matching full frame in longer layout");
                    assert_eq!(
                        extract(&layout_short, &slab_short, idx_s),
                        extract(&layout_long, &slab_long, idx_l),
                        "row-major full frame (layer={layer}, first_pos={first_pos}) must be invariant"
                    );
                    compared += 1;
                }
            }
            assert_eq!(compared, 2, "1 global visit x 2 full frames compared");
        }
    }

    #[test]
    fn streaming_disk_tier_incremental_reuse_fork_and_corrupt_abort() {
        use super::super::snapshot::VisitSnapshotShape;
        use crate::family::executor::{ExecutorOps, KEPT_LIMITS, SerialDecode};
        use crate::family::kv_disk::{KvCacheSettings, SlotBytes, SparseCanonicalSlot};
        use crate::family::session::{DecodeSession, Kept, SaveKind, StoreLimits, TokenStepper};
        use std::rc::Rc;

        #[derive(Clone)]
        struct MockStreamingStepper {
            shape: SnapshotShape,
            ring_bytes: Vec<u8>,
            k_rows: Vec<Vec<u8>>,
            v_rows: Vec<Vec<u8>>,
            fed: usize,
            staging: Option<(usize, Vec<u8>)>,
            aborts: usize,
            exported_skips: Vec<usize>,
            exported_bytes: Vec<usize>,
            restored_count: usize,
        }

        impl MockStreamingStepper {
            fn new(shape: SnapshotShape) -> Self {
                Self {
                    shape,
                    ring_bytes: Vec::new(),
                    k_rows: Vec::new(),
                    v_rows: Vec::new(),
                    fed: 0,
                    staging: None,
                    aborts: 0,
                    exported_skips: Vec::new(),
                    exported_bytes: Vec::new(),
                    restored_count: 0,
                }
            }

            fn row_bytes(&self) -> usize {
                self.shape.visits[0]
                    .k_format
                    .plane_position_bytes(self.shape.visits[0].row_shape)
                    .unwrap() as usize
            }
        }

        impl TokenStepper for MockStreamingStepper {
            const OPERATION: &'static str = "mock_streaming_stepper";

            fn reset(&mut self) -> Result<(), EngError> {
                self.ring_bytes.clear();
                self.k_rows.clear();
                self.v_rows.clear();
                self.fed = 0;
                self.staging = None;
                Ok(())
            }

            fn feed(&mut self, token: u32) -> Result<(), EngError> {
                let rb = self.row_bytes();
                let pos = self.fed;
                let seed = (token
                    .wrapping_mul(31)
                    .wrapping_add((pos as u32).wrapping_mul(7))
                    .wrapping_add(((pos >> 8) as u32).wrapping_mul(13))
                    & 0xFF) as u8;
                self.ring_bytes = vec![seed.wrapping_add(3); self.shape.ring.unwrap()];
                self.k_rows.push(vec![seed; rb]);
                self.v_rows.push(vec![seed ^ 0xA5; rb]);
                self.fed += 1;
                Ok(())
            }

            fn logits(&mut self, token: u32) -> Result<Vec<f32>, EngError> {
                self.feed(token)?;
                Ok(vec![self.fed as f32; 8])
            }

            fn fed(&self) -> usize {
                self.fed
            }

            fn kept_bytes(&self) -> Option<u64> {
                Some(self.shape.bytes(self.fed).unwrap() as u64)
            }

            fn keep(&mut self) -> Result<Kept, EngError> {
                let total = self.shape.bytes(self.fed)?;
                Ok(Kept {
                    rows: self.fed,
                    parts: vec![vec![0u8; total]],
                })
            }

            fn put_back(&mut self, _kept: &Kept) -> Result<(), EngError> {
                Ok(())
            }

            fn supports_streaming_disk_io(&self) -> bool {
                true
            }

            fn export_sparse_slot(
                &mut self,
                skip_prefix_rows: usize,
            ) -> Result<Option<(usize, u64, Rc<dyn SlotBytes>)>, EngError> {
                let positions = self.fed;
                let total = self.shape.bytes(positions)?;
                let rb = self.row_bytes();
                let mut chunks: Vec<(usize, Vec<u8>)> = Vec::new();
                let mut at = 0usize;
                chunks.push((at, self.ring_bytes.clone()));
                at += self.shape.ring.unwrap();
                let skip = skip_prefix_rows.min(positions);
                let dirty = positions - skip;
                let k_base = at;
                let v_base = at + positions * rb;
                if dirty > 0 {
                    let mut k_dirty = Vec::with_capacity(dirty * rb);
                    let mut v_dirty = Vec::with_capacity(dirty * rb);
                    for row in skip..positions {
                        k_dirty.extend_from_slice(&self.k_rows[row]);
                        v_dirty.extend_from_slice(&self.v_rows[row]);
                    }
                    chunks.push((k_base + skip * rb, k_dirty));
                    chunks.push((v_base + skip * rb, v_dirty));
                }
                let dirty_bytes: usize = chunks.iter().map(|(_, b)| b.len()).sum();
                self.exported_skips.push(skip);
                self.exported_bytes.push(dirty_bytes);
                let slot = SparseCanonicalSlot::new(chunks)?;
                Ok(Some((positions, total as u64, Rc::new(slot))))
            }

            fn begin_streaming_restore(&mut self, positions: usize) -> Result<(), EngError> {
                let total = self.shape.bytes(positions)?;
                self.staging = Some((positions, vec![0u8; total]));
                Ok(())
            }

            fn place_streaming_chunk(
                &mut self,
                slab_offset: usize,
                bytes: &[u8],
            ) -> Result<(), EngError> {
                let (_, buf) = self.staging.as_mut().expect("staging active");
                buf[slab_offset..slab_offset + bytes.len()].copy_from_slice(bytes);
                Ok(())
            }

            fn finish_streaming_restore(&mut self, positions: usize) -> Result<(), EngError> {
                let (staged_pos, buf) = self.staging.take().expect("staging active");
                assert_eq!(staged_pos, positions);
                let ring_len = self.shape.ring.unwrap();
                let rb = self.row_bytes();
                self.ring_bytes = buf[..ring_len].to_vec();
                let mut at = ring_len;
                self.k_rows.clear();
                self.v_rows.clear();
                for _ in 0..positions {
                    self.k_rows.push(buf[at..at + rb].to_vec());
                    at += rb;
                }
                for _ in 0..positions {
                    self.v_rows.push(buf[at..at + rb].to_vec());
                    at += rb;
                }
                self.fed = positions;
                self.restored_count += 1;
                Ok(())
            }

            fn abort_streaming_restore(&mut self) {
                self.staging = None;
                self.aborts += 1;
            }
        }

        let dir = tempfile::tempdir().expect("tempdir");
        let kv_dir = dir.path().join("kv");
        let int8_fmt = KvFormat::Int8 {
            group: 32,
            scale_bytes: 2,
        };
        let shape = SnapshotShape::from_visits(
            Some(128),
            None,
            vec![VisitSnapshotShape {
                row_shape: KvRowShape {
                    heads_kv: 2,
                    head_dim: 64,
                },
                k_format: int8_fmt,
                v_format: Some(int8_fmt),
                window: None,
                indexer: None,
            }],
        );
        let frame_rows = 512usize;
        let text_id = crate::tokenizer::TokenizerIdentity {
            tokenizer_json: [0x11; 32],
            tokenizer_config_json: [0x33; 32],
            chat_template_jinja: [0x22; 32],
            generation_config_json: [0x44; 32],
        };
        let kv_cfg = KvCacheSettings {
            enabled: Some(true),
            dir: Some(kv_dir.clone()),
            quota_bytes: Some(256 << 20),
        };
        let open_tier = || {
            crate::family::kv_disk::with_test_probe_rate(
                crate::family::kv_disk::HEALTHY_TEST_PROBE_RATE_BPS,
                || {
                    open_serial_disk_tier_framed_row_major(
                        "mock streaming",
                        "mock_streaming",
                        "mock.metal",
                        "metal.apple-silicon",
                        Some(&kv_cfg),
                        true,
                        "a".repeat(64),
                        &text_id,
                        &shape,
                        4_096,
                        &PositionEncoding::Relative,
                        64,
                        "metal;kv=int8;prefill=64".to_owned(),
                        frame_rows,
                        false,
                    )
                },
            )
            .expect("open tier")
            .expect("tier active")
        };

        let prompt_a: Vec<u32> = (10..1_674).collect(); // 1,664 tokens (multiple of 64)
        let mut prompt_b = prompt_a[..1_152].to_vec();
        prompt_b.extend((3_000..3_512).collect::<Vec<u32>>()); // 1,664 tokens sharing [0..1_152) (2 full frames 0..1_024)

        // 1. Run with RAM budget = 1 byte so RAM refuses while streaming disk still persists!
        let mut exec =
            SerialDecode::new(MockStreamingStepper::new(shape.clone()), vec![], 8, 4_096)
                .with_reuse_limits(
                    64,
                    Some(1),
                    |_| Ok(()),
                    StoreLimits {
                        roots: 0,
                        entries: 16,
                    },
                )
                .with_disk_tier(open_tier());
        let mut st = DecodeSession::default();
        exec.reset(&mut st).unwrap();
        exec.prefill(&mut st, &prompt_a[..1_152]).unwrap(); // fed = 1,151 -> completes frames 0 and 1 (0..1,024)
        assert!(
            exec.save_prefix(&st, &prompt_a[..1_152], SaveKind::Periodic)
                .unwrap()
        );
        // Drain the 1,152 checkpoint and record its object files so we can later corrupt only
        // an object exclusive to the 1,664 tip.
        let list_objects = |root: &Path| -> std::collections::BTreeSet<std::path::PathBuf> {
            fn walk(dir: &Path, out: &mut std::collections::BTreeSet<std::path::PathBuf>) {
                if let Ok(entries) = std::fs::read_dir(dir) {
                    for e in entries.flatten() {
                        let p = e.path();
                        if p.is_dir() {
                            walk(&p, out);
                        } else {
                            out.insert(p);
                        }
                    }
                }
            }
            let mut out = std::collections::BTreeSet::new();
            walk(&root.join("objects"), &mut out);
            out
        };
        exec.background_drain();
        let objects_after_mid = list_objects(&kv_dir);
        assert!(
            !objects_after_mid.is_empty(),
            "expected mid checkpoint objects on disk"
        );
        exec.prefill(&mut st, &prompt_a[1_152..1_664]).unwrap(); // fed = 1,663 -> frames 0..1 already durable!
        assert!(
            exec.save_prefix(&st, &prompt_a[..1_664], SaveKind::Tip)
                .unwrap()
        );
        let expected_ring = exec.step().ring_bytes.clone();
        let expected_k = exec.step().k_rows.clone();
        let expected_v = exec.step().v_rows.clone();

        // Second spill must reuse frames 0..1 (skip_prefix_rows == 1,024) and export strictly fewer bytes.
        assert_eq!(exec.step().exported_skips, vec![0, 1_024]);
        let full_1663 = shape.bytes(1_663).unwrap();
        assert!(
            exec.step().exported_bytes[1] < full_1663,
            "sparse export {} must be strictly smaller than full {}",
            exec.step().exported_bytes[1],
            full_1663
        );

        // Session fork sharing first 1,152 tokens must also reuse frames 0..1 (skip_prefix_rows == 1,024).
        exec.reset(&mut st).unwrap();
        exec.prefill(&mut st, &prompt_b[..1_664]).unwrap();
        assert!(
            exec.save_prefix(&st, &prompt_b[..1_664], SaveKind::Tip)
                .unwrap()
        );
        assert_eq!(exec.step().exported_skips[2], 1_024);

        exec.background_drain();
        let objects_after_all = list_objects(&kv_dir);
        drop(exec);

        // 2. Reopen fresh executor (simulated restart) and stream-restore prompt_a from NVMe.
        let mut prompt_a_query = prompt_a.clone();
        prompt_a_query.push(99_999);
        let mut exec2 =
            SerialDecode::new(MockStreamingStepper::new(shape.clone()), vec![], 8, 4_096)
                .with_reuse_limits(64, Some(1), |_| Ok(()), KEPT_LIMITS)
                .with_disk_tier(open_tier());
        let mut st2 = DecodeSession::default();
        let restored = exec2.restore_prefix(&mut st2, &prompt_a_query).unwrap();
        assert_eq!(restored, 1_664);
        assert_eq!(exec2.step().restored_count, 1);
        assert_eq!(exec2.step().ring_bytes, expected_ring);
        assert_eq!(exec2.step().k_rows, expected_k);
        assert_eq!(exec2.step().v_rows, expected_v);
        drop(exec2);

        // 3. Corrupt all objects exclusive to the 1,664 tips (preserving all 1,152 objects) so
        // 1,664-token streaming restore aborts cleanly and falls back to the 1,152-token checkpoint!
        let exclusive_tip_objects: Vec<_> = objects_after_all
            .difference(&objects_after_mid)
            .cloned()
            .collect();
        assert!(
            !exclusive_tip_objects.is_empty(),
            "expected tip-exclusive objects on disk"
        );
        for victim in &exclusive_tip_objects {
            let mut data = std::fs::read(victim).unwrap();
            let mid = data.len() / 2;
            data[mid] ^= 0xFF;
            std::fs::write(victim, &data).unwrap();
        }
        let mut exec3 =
            SerialDecode::new(MockStreamingStepper::new(shape.clone()), vec![], 8, 4_096)
                .with_reuse_limits(64, Some(1), |_| Ok(()), KEPT_LIMITS)
                .with_disk_tier(open_tier());
        let mut st3 = DecodeSession::default();
        let fallback = exec3.restore_prefix(&mut st3, &prompt_a_query).unwrap();
        assert_eq!(
            fallback, 1_152,
            "corrupt 1,664-token tip must fall back to valid 1,152-token block"
        );
        assert_eq!(
            exec3.step().aborts,
            1,
            "failed streaming restore must call abort"
        );
    }

    #[test]
    fn row_streaming_reassembler_handles_1_2_4_interleaved_out_of_order_readers_and_nonaligned_chunks()
     {
        use super::super::snapshot::{VisitSnapshotShape, WindowSnapshotSpec};

        let int8_fmt = KvFormat::Int8 {
            group: 32,
            scale_bytes: 2,
        };
        let shape = SnapshotShape::from_visits(
            Some(384),
            None,
            vec![
                VisitSnapshotShape {
                    row_shape: KvRowShape {
                        heads_kv: 8,
                        head_dim: 128,
                    },
                    k_format: KvFormat::F16,
                    v_format: Some(KvFormat::F16),
                    window: Some(WindowSnapshotSpec {
                        window: 64,
                        rollback_slack: 0,
                    }),
                    indexer: None,
                },
                VisitSnapshotShape {
                    row_shape: KvRowShape {
                        heads_kv: 8,
                        head_dim: 128,
                    },
                    k_format: int8_fmt,
                    v_format: Some(int8_fmt),
                    window: None,
                    indexer: None,
                },
                VisitSnapshotShape {
                    row_shape: KvRowShape {
                        heads_kv: 8,
                        head_dim: 128,
                    },
                    k_format: KvFormat::F16,
                    v_format: Some(KvFormat::F16),
                    window: Some(WindowSnapshotSpec {
                        window: 64,
                        rollback_slack: 0,
                    }),
                    indexer: None,
                },
                VisitSnapshotShape {
                    row_shape: KvRowShape {
                        heads_kv: 8,
                        head_dim: 128,
                    },
                    k_format: int8_fmt,
                    v_format: Some(int8_fmt),
                    window: None,
                    indexer: None,
                },
            ],
        );
        let positions = 300usize;
        let frame_rows = 256usize;
        let total = shape.bytes(positions).unwrap();
        let layout = entry_layout_framed_row_major(&shape, positions, frame_rows).unwrap();

        // Build deterministic reference slab covering fixed state + all K/V planes.
        let slab: Vec<u8> = (0..total)
            .map(|i| ((i.wrapping_mul(29) ^ (i >> 7).wrapping_mul(13)) & 0xFF) as u8)
            .collect();

        // Test 1, 2, and 4 deterministic readers with non-aligned chunk sizes and out-of-order
        // fragment arrival (including tail-before-head split Int8 1088 B/row chunks!).
        for &(readers, chunk_size, reverse_within_object) in &[
            (1usize, 4_097usize, false),
            (2usize, 4_097usize, false),
            (4usize, 4_097usize, false),
            (4usize, 500usize, true),
            (2usize, 17_000usize, true),
        ] {
            // Partition object runs into per-reader streams of (slab_offset, bytes) fragments.
            let mut per_reader: Vec<Vec<(usize, Vec<u8>)>> = vec![Vec::new(); readers];
            for (obj_idx, runs) in layout.objects.iter().enumerate() {
                let mut obj_frags = Vec::new();
                for run in runs {
                    let mut off = 0usize;
                    while off < run.bytes {
                        let len = (run.bytes - off).min(chunk_size);
                        let start = run.slab + off;
                        obj_frags.push((start, slab[start..start + len].to_vec()));
                        off += len;
                    }
                }
                if reverse_within_object {
                    obj_frags.reverse();
                }
                let r = if reverse_within_object {
                    (layout.objects.len() - 1 - obj_idx) % readers
                } else {
                    obj_idx % readers
                };
                per_reader[r].extend(obj_frags);
            }

            // Deterministically interleave fragments round-robin across readers.
            let mut schedule = Vec::new();
            let mut cursors = vec![0usize; readers];
            loop {
                let mut progressed = false;
                for r in 0..readers {
                    if cursors[r] < per_reader[r].len() {
                        schedule.push(per_reader[r][cursors[r]].clone());
                        cursors[r] += 1;
                        progressed = true;
                    }
                }
                if !progressed {
                    break;
                }
            }

            let mut reassembler =
                RowStreamingReassembler::from_snapshot_shape(&shape, positions).unwrap();
            let mut k_planes: Vec<Vec<u8>> = shape
                .visits
                .iter()
                .map(|v| {
                    let range = v.stored_range(positions);
                    let rb = v.k_format.plane_position_bytes(v.row_shape).unwrap() as usize;
                    vec![0u8; (range.end - range.start) * rb]
                })
                .collect();
            let mut v_planes = k_planes.clone();
            let mut peak_pending = 0usize;

            for (slab_offset, frag) in schedule {
                reassembler
                    .place_chunk(
                        slab_offset,
                        &frag,
                        |visit_slot, first_pos, count, is_value, raw| {
                            let vshape = &shape.visits[visit_slot];
                            let range = vshape.stored_range(positions);
                            let rb = vshape
                                .k_format
                                .plane_position_bytes(vshape.row_shape)
                                .unwrap() as usize;
                            assert!(first_pos >= range.start && first_pos + count <= range.end);
                            let dst_off = (first_pos - range.start) * rb;
                            let target = if is_value {
                                &mut v_planes[visit_slot]
                            } else {
                                &mut k_planes[visit_slot]
                            };
                            target[dst_off..dst_off + raw.len()].copy_from_slice(raw);
                            Ok(())
                        },
                    )
                    .unwrap_or_else(|e| {
                        panic!(
                            "readers={readers} chunk={chunk_size} rev={reverse_within_object}: {e:?}"
                        )
                    });
                peak_pending = peak_pending.max(reassembler.pending_bytes());
            }

            assert!(
                peak_pending <= STREAMING_MAX_PENDING_BYTES,
                "peak pending {peak_pending} exceeded bound"
            );
            let fixed = reassembler.finish(positions).unwrap();
            let mut reconstructed = fixed;
            for slot in 0..shape.visits.len() {
                reconstructed.extend_from_slice(&k_planes[slot]);
                reconstructed.extend_from_slice(&v_planes[slot]);
            }
            assert_eq!(
                reconstructed, slab,
                "mismatch for readers={readers} chunk={chunk_size} rev={reverse_within_object}"
            );
        }
    }

    #[test]
    fn row_streaming_reassembler_rejects_duplicate_overlap_missing_and_unbounded_fragments() {
        use super::super::snapshot::VisitSnapshotShape;

        let int8_fmt = KvFormat::Int8 {
            group: 32,
            scale_bytes: 2,
        };
        let shape = SnapshotShape::from_visits(
            Some(64),
            None,
            vec![VisitSnapshotShape {
                row_shape: KvRowShape {
                    heads_kv: 8,
                    head_dim: 128,
                },
                k_format: int8_fmt,
                v_format: Some(int8_fmt),
                window: None,
                indexer: None,
            }],
        );
        let positions = 8usize;
        let total = shape.bytes(positions).unwrap(); // 64 + 8 * 1088 * 2 = 17,472 B
        let noop = |_: usize, _: usize, _: usize, _: bool, _: &[u8]| Ok(());

        // 1. Out-of-bounds fragment is rejected.
        let mut r = RowStreamingReassembler::from_snapshot_shape(&shape, positions).unwrap();
        assert!(r.place_chunk(total - 10, &[0u8; 16], noop).is_err());

        // 2. Exact duplicate fragment is rejected.
        let mut r = RowStreamingReassembler::from_snapshot_shape(&shape, positions).unwrap();
        r.place_chunk(64, &[1u8; 500], noop).unwrap();
        assert!(r.place_chunk(64, &[1u8; 500], noop).is_err());

        // 3. Partially overlapping fragment across a split Int8 row is rejected.
        let mut r = RowStreamingReassembler::from_snapshot_shape(&shape, positions).unwrap();
        r.place_chunk(64, &[1u8; 700], noop).unwrap();
        assert!(r.place_chunk(64 + 699, &[2u8; 500], noop).is_err());
        // Reverse-order overlap (tail arrives first, then overlapping head) is also rejected.
        let mut r = RowStreamingReassembler::from_snapshot_shape(&shape, positions).unwrap();
        r.place_chunk(64 + 600, &[2u8; 488], noop).unwrap();
        assert!(r.place_chunk(64, &[1u8; 601], noop).is_err());

        // 4. Missing even 1 byte is rejected at finish() without publishing.
        let mut r = RowStreamingReassembler::from_snapshot_shape(&shape, positions).unwrap();
        r.place_chunk(0, &vec![0u8; total - 1], noop).unwrap();
        assert!(r.finish(positions).is_err());

        // 5. Missing middle gap with matching total_bytes is impossible because overlaps are rejected,
        // and any gap fails finish().
        let mut r = RowStreamingReassembler::from_snapshot_shape(&shape, positions).unwrap();
        r.place_chunk(0, &vec![0u8; 64 + 1088], noop).unwrap();
        r.place_chunk(64 + 2 * 1088, &vec![0u8; total - (64 + 2 * 1088)], noop)
            .unwrap();
        assert!(r.finish(positions).is_err());

        // 6. Pending-fragment row & byte bounds are strictly enforced.
        let mut r = RowStreamingReassembler::from_snapshot_shape(&shape, positions)
            .unwrap()
            .with_pending_bounds(2, 1088 * 2);
        r.place_chunk(64, &[1u8; 100], noop).unwrap(); // row 0 pending (1088 B)
        r.place_chunk(64 + 1088, &[2u8; 100], noop).unwrap(); // row 1 pending (2176 B)
        // Row 2 would exceed max_pending_rows=2 / max_pending_bytes=2176 -> refused!
        assert!(r.place_chunk(64 + 2 * 1088, &[3u8; 100], noop).is_err());
    }

    #[test]
    fn shared_slab_pack_unpack_and_sparse_export_roundtrip_mixed_and_single_plane() {
        use super::super::snapshot::VisitSnapshotShape;
        use super::super::snapshot::WindowSnapshotSpec;

        let f16_fmt = KvFormat::F16;
        let shape = SnapshotShape::from_visits(
            Some(32),
            None,
            vec![
                // SWA dual plane (window = 4)
                VisitSnapshotShape {
                    row_shape: KvRowShape {
                        heads_kv: 2,
                        head_dim: 4,
                    },
                    k_format: f16_fmt,
                    v_format: Some(f16_fmt),
                    window: Some(WindowSnapshotSpec {
                        window: 4,
                        rollback_slack: 0,
                    }),
                    indexer: None,
                },
                // Global single K plane (v_format = None, e.g. MLA latent)
                VisitSnapshotShape {
                    row_shape: KvRowShape {
                        heads_kv: 1,
                        head_dim: 8,
                    },
                    k_format: f16_fmt,
                    v_format: None,
                    window: None,
                    indexer: None,
                },
            ],
        );
        let positions = 10usize;
        let fixed = vec![0xABu8; 32];
        let row_bytes = 16usize;
        let fill_k = |slot: usize, pos: usize| -> Vec<u8> {
            (0..row_bytes)
                .map(|b| ((slot * 41 + pos * 17 + b) & 0xFF) as u8)
                .collect()
        };
        let fill_v = |slot: usize, pos: usize| -> Vec<u8> {
            (0..row_bytes)
                .map(|b| ((slot * 73 + pos * 29 + b + 5) & 0xFF) as u8)
                .collect()
        };

        let snap = pack_snapshot_planes(
            &shape,
            positions,
            fixed.clone(),
            |slot, start, rows, k_dst, mut v_opt| {
                for i in 0..rows {
                    k_dst[i * row_bytes..(i + 1) * row_bytes]
                        .copy_from_slice(&fill_k(slot, start + i));
                    if let Some(v_dst) = v_opt.as_deref_mut() {
                        v_dst[i * row_bytes..(i + 1) * row_bytes]
                            .copy_from_slice(&fill_v(slot, start + i));
                    }
                }
                Ok(())
            },
        )
        .expect("pack shared slab");

        let mut restored_planes = Vec::new();
        let got_fixed = unpack_snapshot_planes(
            &shape,
            positions,
            snap.buffer(),
            |slot, start, rows, is_value, bytes| {
                restored_planes.push((slot, start, rows, is_value, bytes.to_vec()));
                Ok(())
            },
        )
        .expect("unpack shared slab");
        assert_eq!(got_fixed, fixed.as_slice());
        assert_eq!(restored_planes.len(), 3);

        let (exp_pos, total_bytes, slot) = export_sparse_snapshot_slot(
            &shape,
            positions,
            6,
            fixed,
            |slot, start, rows, k_dst, mut v_opt| {
                for i in 0..rows {
                    k_dst[i * row_bytes..(i + 1) * row_bytes]
                        .copy_from_slice(&fill_k(slot, start + i));
                    if let Some(v_dst) = v_opt.as_deref_mut() {
                        v_dst[i * row_bytes..(i + 1) * row_bytes]
                            .copy_from_slice(&fill_v(slot, start + i));
                    }
                }
                Ok(())
            },
        )
        .expect("sparse export");
        assert_eq!(exp_pos, positions);
        assert_eq!(total_bytes as usize, snap.buffer().len());
        // Each SparseCanonicalSlot segment reads within its contiguous span (fixed, swa_k, swa_v,
        // global_tail); reading across segments is explicitly refused on skipped prefix boundaries.
        let fixed_len = 32usize;
        let swa_plane_len = 4 * row_bytes;
        let mut seg = vec![0u8; fixed_len];
        slot.read(0, &mut seg).expect("read fixed prefix");
        assert_eq!(seg, snap.buffer()[..fixed_len]);

        let mut swa_k = vec![0u8; swa_plane_len];
        slot.read(fixed_len, &mut swa_k).expect("read swa K plane");
        assert_eq!(swa_k, snap.buffer()[fixed_len..fixed_len + swa_plane_len]);

        let mut swa_v = vec![0u8; swa_plane_len];
        slot.read(fixed_len + swa_plane_len, &mut swa_v)
            .expect("read swa V plane");
        assert_eq!(
            swa_v,
            snap.buffer()[fixed_len + swa_plane_len..fixed_len + 2 * swa_plane_len]
        );

        let head_len = fixed_len + 2 * swa_plane_len;
        let g_tail_off = head_len + 6 * row_bytes;
        let mut skipped_probe = vec![0u8; row_bytes];
        assert!(
            slot.read(head_len, &mut skipped_probe).is_err(),
            "reading skipped prefix range must fail closed"
        );
        let mut g_tail_buf = vec![0u8; (total_bytes as usize) - g_tail_off];
        slot.read(g_tail_off, &mut g_tail_buf)
            .expect("read dirty global suffix");
        assert_eq!(g_tail_buf, snap.buffer()[g_tail_off..]);

        // Zero-KV-row fast path returns fixed_bytes intact without allocating a new slab.
        let fixed_only = vec![0xCDu8; 32];
        let zero_snap = pack_snapshot_planes(&shape, 0, fixed_only.clone(), |_, _, _, _, _| {
            panic!("zero-row pack must not invoke read_visit")
        })
        .expect("zero-row pack");
        assert_eq!(zero_snap.buffer(), fixed_only.as_slice());

        // Partial writes leave untouched bytes zeroed (virtual zero pages via alloc_zeroed_bytes).
        let sparse_fill = pack_snapshot_planes(
            &shape,
            positions,
            fixed_only,
            |slot, _start, _rows, k_dst, _v_opt| {
                if slot == 0 {
                    k_dst[0] = 0x5A;
                }
                Ok(())
            },
        )
        .expect("sparse zero-fill pack");
        assert_eq!(sparse_fill.buffer()[32], 0x5A);
        assert!(sparse_fill.buffer()[33..].iter().all(|&b| b == 0));

        // Early callback failure propagates cleanly without returning a partial snapshot.
        let err = pack_snapshot_planes(&shape, positions, vec![0xEFu8; 32], |_, _, _, _, _| {
            Err(EngError::Checkpoint("injected pack failure".into()))
        });
        assert!(err.is_err());
    }

    #[test]
    fn transformed_step_disk_tier_isolates_foreign_transforms_and_persists_across_restart() {
        use crate::family::kv_format::{
            KvBasis, KvSignPolicy, KvSinkPolicy, KvStoredRepr, KvTransformMeta,
        };
        use crate::family::step::layout::AttentionSpec;

        let make_layout = |tx: KvTransformMeta| {
            StepStateLayout::builder(4_096)
                .recurrent_with_kind(RecurrentKind::DeltaNet, 2, 64, 256)
                .push_attention(
                    AttentionSpec::uniform(
                        KV_INT8_G32,
                        KvRowShape {
                            heads_kv: 2,
                            head_dim: 256,
                        },
                        None,
                    )
                    .with_transform(tx),
                )
                .position_encoding(test_position())
                .finalize()
                .unwrap()
        };

        let tx_q8_rot = KvTransformMeta::FWHT_Q8_D256;
        let layout_rot = make_layout(tx_q8_rot);
        let plan = CheckpointPlan::for_layout(&layout_rot, 256, 2, None).unwrap();
        let shape_rot = SnapshotShape::from_layout(&layout_rot, 0).unwrap();
        assert_eq!(shape_rot.visit_transforms, vec![tx_q8_rot]);

        let dir = tempfile::tempdir().unwrap();
        let fed = 1_279usize;
        let k = key(fed + 1, 77);
        let snap = snapshot(&shape_rot, fed, 99);
        let expected_bytes = snap.buffer().to_vec();

        // 1. Spill transformed snapshot and drain across "process restart".
        let load_rot = load_identity(
            &identity(),
            &shape_rot,
            test_contract(&shape_rot),
            format!("{NUMERIC}; tx={}", tx_q8_rot.tag()),
        );
        {
            let disk = open_with_load(dir.path(), &load_rot).expect("open rot disk");
            let mut tier = StepDiskTier::new(disk, &layout_rot, plan, Vec::new()).unwrap();
            assert!(tier.spill_snapshot(&k, SaveKind::Tip, snap));
            let outcome = tier.drain_pending_with_bound(&PATIENT);
            assert!(outcome.persisted && !outcome.pending && !outcome.failed_or_timed_out);
        }

        // 2. Reopen under incompatible plain, different salt, sink policy, or carrier repr -> zero hits.
        let incompatible = [
            KvTransformMeta::NONE,
            KvTransformMeta {
                basis: KvBasis::SylvesterFwht256,
                sign: KvSignPolicy::SplitMix64LayerV1 { salt: 0x1234_5678 },
                sink: KvSinkPolicy::None,
                repr: KvStoredRepr::Native,
            },
            KvTransformMeta::RESEARCH_Q4_SYM_DH256,
            KvTransformMeta::RESEARCH_Q4_SYM_DH256_SINK4,
        ];
        for foreign_tx in incompatible {
            let layout_f = make_layout(foreign_tx);
            let shape_f = SnapshotShape::from_layout(&layout_f, 0).unwrap();
            let load_f = load_identity(
                &identity(),
                &shape_f,
                test_contract(&shape_f),
                format!("{NUMERIC}; tx={}", foreign_tx.tag()),
            );
            assert_ne!(load_rot.namespace(), load_f.namespace());
            let disk_f = open_with_load(dir.path(), &load_f).expect("open foreign disk");
            let mut tier_f = StepDiskTier::new(disk_f, &layout_f, plan, Vec::new()).unwrap();
            assert!(
                tier_f.promote_snapshot(&longer(&k), 0).is_none(),
                "foreign transform {} must never hit {} disk entry",
                foreign_tx.tag(),
                tx_q8_rot.tag()
            );
        }

        // 3. Reopen under matching transform -> positive restart hit with bitwise parity.
        {
            let disk_ok = open_with_load(dir.path(), &load_rot).expect("reopen rot disk");
            let mut tier_ok = StepDiskTier::new(disk_ok, &layout_rot, plan, Vec::new()).unwrap();
            let (restored_len, restored) = tier_ok
                .promote_snapshot(&longer(&k), 0)
                .expect("matching transformed reopen must restore");
            assert_eq!(restored_len, k.len());
            assert_eq!(restored.fed(), fed);
            assert_eq!(restored.buffer(), expected_bytes.as_slice());
            assert_eq!(restored.shape().visit_transforms, vec![tx_q8_rot]);
        }

        // 4. Corrupt one object byte on disk -> rejected fail-closed and counted as corrupt_rejects.
        let mut flipped = false;
        for path in object_files(dir.path()) {
            if path.is_file() {
                let mut bytes = std::fs::read(&path).unwrap();
                if let Some(last) = bytes.last_mut() {
                    *last ^= 0x55;
                    std::fs::write(&path, &bytes).unwrap();
                    flipped = true;
                    break;
                }
            }
        }
        assert!(flipped, "expected persisted object file in objects_dir");

        let disk_bad = open_with_load(dir.path(), &load_rot).expect("reopen after corruption");
        let mut tier_bad = StepDiskTier::new(disk_bad, &layout_rot, plan, Vec::new()).unwrap();
        assert!(tier_bad.promote_snapshot(&longer(&k), 0).is_none());
        assert!(
            tier_bad.disk_stats().corrupt_rejects >= 1,
            "corrupted transformed disk object must increment corrupt_rejects"
        );
    }

    #[test]
    fn promote_snapshot_for_prompt_respects_active_tenant_scope() {
        let dir = tempfile::tempdir().unwrap();
        let layout = StepStateLayout::builder(2_048)
            .push_attention(AttentionSpec::uniform(
                KvFormat::F16,
                KvRowShape {
                    heads_kv: 2,
                    head_dim: 64,
                },
                None,
            ))
            .position_encoding(test_position())
            .finalize()
            .unwrap();
        let shape = SnapshotShape::from_layout(&layout, 0).unwrap();
        let load = load_identity(
            &identity(),
            &shape,
            test_contract(&shape),
            NUMERIC.to_owned(),
        );
        let plan = CheckpointPlan::for_layout(&layout, 256, 2, None).unwrap();
        let fed = 1_279usize;
        let k = key(fed + 1, 77);
        let snap = snapshot(&shape, fed, 91);
        let expected = snap.buffer().to_vec();

        // Process 1: save under tenant A and drain to disk.
        {
            let disk = open_with_load(dir.path(), &load).expect("open disk p1");
            let mut tier = StepDiskTier::new(disk, &layout, plan, Vec::new()).unwrap();
            tier.set_tenant_scope(Some("tenant-a"));
            assert!(tier.spill_snapshot(&k, SaveKind::Tip, snap));
            let outcome = tier.drain_pending_with_bound(&PATIENT);
            assert!(outcome.persisted && !outcome.pending && !outcome.failed_or_timed_out);
        }

        // Process 2: reopen fresh tier; unscoped and tenant B miss, tenant A restores verbatim.
        {
            let disk = open_with_load(dir.path(), &load).expect("open disk p2");
            let mut tier = StepDiskTier::new(disk, &layout, plan, Vec::new()).unwrap();
            assert!(
                tier.promote_snapshot_for_prompt(&longer(&k), k.len() + 4, 0, 1)
                    .is_none(),
                "unscoped lookup must not restore tenant-a entry"
            );
            tier.set_tenant_scope(Some("tenant-b"));
            assert!(
                tier.promote_snapshot_for_prompt(&longer(&k), k.len() + 4, 0, 1)
                    .is_none(),
                "tenant-b lookup must not restore tenant-a entry"
            );
            tier.set_tenant_scope(Some("tenant-a"));
            let (restored_len, restored) = tier
                .promote_snapshot_for_prompt(&longer(&k), k.len() + 4, 0, 1)
                .expect("tenant-a lookup must restore persisted checkpoint");
            assert_eq!(restored_len, k.len());
            assert_eq!(restored.fed(), fed);
            assert_eq!(restored.buffer(), expected.as_slice());
        }
    }

    #[test]
    fn select_explicit_gguf_card_reuse_gates_prefix_reuse_and_pooled_disk() {
        let dir = tempfile::tempdir().unwrap();
        let gguf = dir.path().join("model.gguf");
        let mut raw = b"GGUF".to_vec();
        raw.extend_from_slice(&3u32.to_le_bytes());
        raw.extend_from_slice(&0u64.to_le_bytes());
        raw.extend_from_slice(&0u64.to_le_bytes());
        std::fs::write(&gguf, raw).unwrap();

        let cache_dir = dir.path().join("kv-cache");
        std::fs::create_dir_all(&cache_dir).unwrap();
        let kv = crate::family::kv_disk::KvCacheSettings {
            enabled: Some(true),
            dir: Some(cache_dir.clone()),
            quota_bytes: Some(1 << 30),
        };
        let text_id = crate::tokenizer::TokenizerIdentity {
            tokenizer_json: [1u8; 32],
            tokenizer_config_json: [3u8; 32],
            chat_template_jinja: [2u8; 32],
            generation_config_json: [4u8; 32],
        };

        let off = select_explicit_gguf_card_reuse(
            "sensenova",
            "sensenova",
            Some(&kv),
            false,
            true,
            &gguf,
            1 << 20,
            &text_id,
        )
        .expect("reuse off succeeds");
        assert_eq!(off.prefix_limits, StoreLimits::NONE);
        assert_eq!(off.plain_reuse, None);
        assert!(off.disk.is_none());

        let single = select_explicit_gguf_card_reuse(
            "sensenova",
            "sensenova",
            Some(&kv),
            true,
            false,
            &gguf,
            1 << 20,
            &text_id,
        )
        .expect("single session succeeds");
        assert_eq!(
            single.prefix_limits,
            crate::family::session::POOLED_PREFIX_LIMITS
        );
        assert_eq!(
            single.plain_reuse,
            Some(crate::family::executor::KEPT_LIMITS)
        );
        assert!(single.disk.is_none());

        let pooled = select_explicit_gguf_card_reuse(
            "sensenova",
            "sensenova",
            Some(&kv),
            true,
            true,
            &gguf,
            1 << 20,
            &text_id,
        )
        .expect("pooled reuse succeeds");
        assert_eq!(
            pooled.prefix_limits,
            crate::family::session::POOLED_PREFIX_LIMITS
        );
        assert_eq!(
            pooled.plain_reuse,
            Some(crate::family::executor::KEPT_LIMITS)
        );
        let plan = pooled.disk.expect("pooled disk plan armed");
        assert_eq!(plan.resolved.dir, cache_dir);

        // A RAM-only cache must not reopen a checkpoint just to name disk entries.
        let header = crate::weights::shared_header(&gguf, 1 << 20).unwrap();
        std::fs::remove_file(&gguf).unwrap();
        let disabled = crate::family::kv_disk::KvCacheSettings {
            enabled: Some(false),
            ..kv.clone()
        };
        let open = |settings| {
            open_gguf_host_store_disk(
                "test",
                "test",
                "step.test",
                Some(settings),
                true,
                &gguf,
                &header,
                &text_id,
                &shape(false),
                &PositionEncoding::None,
                NUMERIC.into(),
                1,
            )
        };
        assert!(matches!(open(&kv), Err(EngError::Checkpoint(_))));
        assert!(open(&disabled).unwrap().is_none());
        let ram = select_explicit_gguf_card_reuse(
            "test",
            "test",
            Some(&disabled),
            true,
            true,
            &gguf,
            1 << 20,
            &text_id,
        )
        .unwrap();
        assert!(ram.disk.is_none());
        assert_eq!(ram.prefix_limits, pooled.prefix_limits);
    }

    #[cfg(unix)]
    #[test]
    fn open_explicit_with_min_disk_entries_applies_floor_for_env_only_kv_cache() {
        use std::os::unix::fs::PermissionsExt;

        let dir = tempfile::tempdir().unwrap();
        let cache_dir = dir.path().join("kv-env");
        std::fs::create_dir_all(&cache_dir).unwrap();
        std::fs::set_permissions(&cache_dir, std::fs::Permissions::from_mode(0o700)).unwrap();

        let layout = StepStateLayout::builder(2_048)
            .push_attention(AttentionSpec::uniform(
                KvFormat::F16,
                KvRowShape {
                    heads_kv: 2,
                    head_dim: 64,
                },
                None,
            ))
            .position_encoding(test_position())
            .finalize()
            .unwrap();
        let text_id = crate::tokenizer::TokenizerIdentity {
            tokenizer_json: [1u8; 32],
            tokenizer_config_json: [3u8; 32],
            chat_template_jinja: [2u8; 32],
            generation_config_json: [4u8; 32],
        };
        let base_limits = StoreLimits {
            roots: 0,
            entries: 2,
        };
        let env_on = crate::family::kv_disk::KvEnv {
            dir: Some(cache_dir.display().to_string()),
            quota: Some("1073741824".to_owned()),
            host_bytes: None,
            switch: Some("1".to_owned()),
            xdg_cache_home: None,
            home: None,
            family_dir: "mellum",
        };
        let opened = HostSnapshotReuse::open_explicit_with_env_and_min_disk_entries(
            "mellum",
            "mellum.metal",
            "metal",
            None,
            true,
            "00".repeat(32),
            &text_id,
            &layout,
            "metal;kv=f16".to_owned(),
            base_limits,
            34,
            &env_on,
        )
        .expect("env-only disk open succeeds");
        assert!(opened.has_disk_tier());
        assert_eq!(opened.prefix_limits().entries, 34);

        let env_off = crate::family::kv_disk::KvEnv {
            switch: Some("0".to_owned()),
            ..env_on
        };
        let disabled = HostSnapshotReuse::open_explicit_with_env_and_min_disk_entries(
            "mellum",
            "mellum.metal",
            "metal",
            None,
            true,
            "00".repeat(32),
            &text_id,
            &layout,
            "metal;kv=f16".to_owned(),
            base_limits,
            34,
            &env_off,
        )
        .expect("disabled env disk open succeeds");
        assert!(!disabled.has_disk_tier());
        assert_eq!(disabled.prefix_limits().entries, 2);

        // When HostStoreDisk::open refuses an insecure directory, entries stay unbumped.
        let insecure_dir = dir.path().join("kv-open-fail");
        std::fs::create_dir_all(&insecure_dir).unwrap();
        std::fs::set_permissions(&insecure_dir, std::fs::Permissions::from_mode(0o777)).unwrap();
        let env_bad = crate::family::kv_disk::KvEnv {
            dir: Some(insecure_dir.display().to_string()),
            quota: Some("1073741824".to_owned()),
            host_bytes: None,
            switch: Some("1".to_owned()),
            xdg_cache_home: None,
            home: None,
            family_dir: "mellum",
        };
        let fallback = HostSnapshotReuse::open_explicit_with_env_and_min_disk_entries(
            "mellum",
            "mellum.metal",
            "metal",
            None,
            true,
            "00".repeat(32),
            &text_id,
            &layout,
            "metal;kv=f16".to_owned(),
            base_limits,
            34,
            &env_bad,
        )
        .expect("fallback disk open succeeds");
        assert!(!fallback.has_disk_tier());
        assert_eq!(fallback.prefix_limits().entries, 2);
    }

    #[cfg(unix)]
    #[test]
    fn open_explicit_with_shape_preserves_extra_fixed_tail_on_ram_and_disk() {
        use std::os::unix::fs::PermissionsExt;

        use crate::family::step::snapshot::{host_ple_tail_bytes, pack_host_ple_tail};

        let dir = tempfile::tempdir().unwrap();
        let cache_dir = dir.path().join("kv-ple");
        std::fs::create_dir_all(&cache_dir).unwrap();
        std::fs::set_permissions(&cache_dir, std::fs::Permissions::from_mode(0o700)).unwrap();

        let layout = StepStateLayout::builder(2_048)
            .push_attention(AttentionSpec::uniform(
                KvFormat::F16,
                KvRowShape {
                    heads_kv: 2,
                    head_dim: 64,
                },
                None,
            ))
            .position_encoding(test_position())
            .finalize()
            .unwrap();
        let tail = pack_host_ple_tail(&[11, 29], &[0.5f32, -1.0, 2.25, 0.0, 3.5, -4.0, 1.0, 0.25])
            .expect("pack ple tail");
        let tail_bytes = host_ple_tail_bytes(8).expect("ple tail bytes");
        assert_eq!(tail.len(), tail_bytes);
        let base_shape = SnapshotShape::from_layout(&layout, 0).expect("base shape");
        let ple_shape = base_shape
            .clone()
            .with_extra_fixed_tail(tail_bytes)
            .expect("ple shape");
        assert!(base_shape.extra_fixed.is_none());
        assert_eq!(ple_shape.extra_fixed, Some(tail_bytes));

        let text_id = crate::tokenizer::TokenizerIdentity {
            tokenizer_json: [1u8; 32],
            tokenizer_config_json: [3u8; 32],
            chat_template_jinja: [2u8; 32],
            generation_config_json: [4u8; 32],
        };
        let env_on = crate::family::kv_disk::KvEnv {
            dir: Some(cache_dir.display().to_string()),
            quota: Some("1073741824".to_owned()),
            host_bytes: None,
            switch: Some("1".to_owned()),
            xdg_cache_home: None,
            home: None,
            family_dir: "flash_next",
        };
        let limits = StoreLimits {
            roots: 2,
            entries: 4,
        };
        let prefix_len = MIN_POSITIONS + 8;
        let prompt: Vec<u32> = (0..prefix_len + 4).map(|i| (i % 31 + 1) as u32).collect();
        let key = &prompt[..prefix_len + 1];

        let mut payload = vec![0x3cu8; ple_shape.bytes(prefix_len).expect("ple bytes")];
        payload[..tail.len()].copy_from_slice(&tail);
        let snap_with_tail =
            StateSnapshot::from_parts(ple_shape.clone(), prefix_len, payload).expect("ple snap");
        let snap_without_tail = StateSnapshot::from_parts(
            base_shape.clone(),
            prefix_len,
            vec![0x11u8; base_shape.bytes(prefix_len).expect("base bytes")],
        )
        .expect("base snap");

        crate::family::kv_disk::with_test_probe_rate(
            crate::family::kv_disk::HEALTHY_TEST_PROBE_RATE_BPS,
            || {
                let mut writer =
                    HostSnapshotReuse::open_explicit_with_env_shape_and_min_disk_entries(
                        "flash_next",
                        "step.flash_next.metal",
                        "metal",
                        None,
                        true,
                        "ab".repeat(32),
                        &text_id,
                        ple_shape.clone(),
                        layout.rows(),
                        "metal;kv=f16".to_owned(),
                        limits,
                        34,
                        &env_on,
                    )
                    .expect("writer open");
                assert!(writer.has_disk_tier());
                assert_eq!(writer.prefix_limits().entries, 34);
                assert_eq!(writer.shape.extra_fixed, Some(tail_bytes));

                {
                    let parts = writer.disk_parts(None).expect("disk parts");
                    assert!(parts.family.view(&snap_with_tail).is_some());
                    assert!(parts.family.view(&snap_without_tail).is_none());
                }

                let mut session = DecodeSession::default();
                session.apply_restored_prefix(key);
                assert!(
                    writer
                        .save(
                            &session,
                            prefix_len,
                            key,
                            SaveKind::Tip,
                            "flash_next",
                            || { Ok(snap_with_tail.clone()) }
                        )
                        .expect("save ple tip")
                );
                let mut restored_ram = None;
                let got_ram = writer
                    .restore(&mut session, &prompt, |snap| {
                        restored_ram = Some(snap.clone());
                        Ok(())
                    })
                    .expect("ram restore");
                assert_eq!(got_ram, key.len());
                let ram_snap = restored_ram.expect("ram snap");
                assert_eq!(ram_snap.shape().extra_fixed, Some(tail_bytes));
                assert_eq!(&ram_snap.buffer()[..tail.len()], tail.as_slice());

                writer.spill_entry_now(key, SaveKind::Tip);
                writer.background_drain();
                drop(writer);

                let mut reader =
                    HostSnapshotReuse::open_explicit_with_env_shape_and_min_disk_entries(
                        "flash_next",
                        "step.flash_next.metal",
                        "metal",
                        None,
                        true,
                        "ab".repeat(32),
                        &text_id,
                        ple_shape.clone(),
                        layout.rows(),
                        "metal;kv=f16".to_owned(),
                        limits,
                        34,
                        &env_on,
                    )
                    .expect("reader open");
                assert!(reader.has_disk_tier());
                let mut restored_disk = None;
                let got_disk = reader
                    .restore(&mut session, &prompt, |snap| {
                        restored_disk = Some(snap.clone());
                        Ok(())
                    })
                    .expect("disk restore");
                assert_eq!(got_disk, key.len());
                let disk_snap = restored_disk.expect("disk snap");
                assert_eq!(disk_snap.shape().extra_fixed, Some(tail_bytes));
                assert_eq!(&disk_snap.buffer()[..tail.len()], tail.as_slice());
                drop(reader);

                let mut wrong_shape =
                    HostSnapshotReuse::open_explicit_with_env_shape_and_min_disk_entries(
                        "flash_next",
                        "step.flash_next.metal",
                        "metal",
                        None,
                        true,
                        "ab".repeat(32),
                        &text_id,
                        base_shape,
                        layout.rows(),
                        "metal;kv=f16".to_owned(),
                        limits,
                        34,
                        &env_on,
                    )
                    .expect("wrong shape open");
                assert!(wrong_shape.has_disk_tier());
                assert_eq!(
                    wrong_shape
                        .restore(&mut session, &prompt, |_| Ok(()))
                        .expect("wrong shape restore"),
                    0
                );
            },
        );
    }
}
