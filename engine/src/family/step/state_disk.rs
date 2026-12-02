//! The shared step's unified, versioned on-disk prefix tier.
//!
//! Every model family running on `family::step` persists and restores its saved prefixes through
//! one [`HostFamily`] adapter ([`StateFamily`]) and one versioned layout contract
//! (`step-state-v2` / `step.state-snapshot.v2`). A saved prefix is a host [`StateSnapshot`]:
//! optional recurrent convolution rings and state records (tagged by `RecurrentKind`), followed by
//! each attention visit's canonical stored key plane and optional value plane in that visit's own
//! geometry, format, and sliding-window policy.
//!
//! [`StateFamily`] maps each non-empty snapshot part to one object (fixed state first, then one
//! `Pages` object per full or sliding-window plane), streams stored snapshot buffers in place with
//! zero packing copies, and lands verified reads in one allocation admitted by
//! `mem::entry_room_bytes`. [`StepDiskTier`] wraps [`HostStoreDisk`] + [`StateFamily`] +
//! [`CheckpointPlan`] for single-session `SerialDecode` executors (such as Raon-1) with both full
//! `StateSnapshot` persistence (surviving process restarts) and `Kept` evict-and-shorten promotion.

use std::{marker::PhantomData, rc::Rc, time::Instant};

use super::layout::{CheckpointPlan, PositionEncoding, StepStateLayout};
use super::snapshot::{PartKind, SnapshotShape, StateSnapshot};
use crate::{
    EngError,
    family::{
        kv_disk::{
            Capture, DEFAULT_FRAME_ROWS, DiskTier, FamilyContract, HostFamily, HostStoreDisk,
            IndexConsistencyReport, LoadIdentity, MIN_POSITIONS, ObjectRole, PUMP_EMIT_BYTES, Plan,
            Reason, Resolved, Run, SlabLayout, SlotBytes, SnapshotView, drain_bound,
            effective_frame_rows, held_of, hurry_flag, place_in_vec, restore_tier, vec_landing,
        },
        kv_format::{KvFormat, KvRowShape},
        session::{Kept, PrefixIdentity, PrefixStore, SaveKind, StoreLimits},
    },
    sched::job::PrefixTier,
};

/// What the shared tier calls the card step in its log lines.
pub(crate) const TIER_LABEL: &str = "card step";

/// Names the versioned layout of a step snapshot's buffer: bump whenever [`StateSnapshot`] stores
/// its parts, per-visit metadata, or canonical ordering differently. Entries written under earlier
/// tags (such as `card-step-state-v1`) hash to a different namespace and fall back to cold prefill.
pub(crate) const LAYOUT_TAG: &str = "step-state-v2";

/// Versioned snapshot schema carried inside [`FamilyContract::snapshot_schema`].
pub(crate) const SNAPSHOT_SCHEMA: &str = "step.state-snapshot.v2";

/// Pure policy resolver for [`mlx_canonical_snapshot_flagged`]: canonical `step-state-v2` MLX
/// disk snapshots are enabled by default; explicit rollback values (`0`, `false`, `off`) restore
/// legacy v1 persistence.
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
/// Rollback: `FIFI_MLX_CANONICAL_SNAPSHOT=0` (read once per process; restart to change).
#[cfg(all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64"))]
pub(crate) fn mlx_canonical_snapshot_flagged() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        let raw = std::env::var_os("FIFI_MLX_CANONICAL_SNAPSHOT");
        mlx_canonical_snapshot_enabled(raw.as_deref().and_then(std::ffi::OsStr::to_str))
    })
}

/// Pure policy resolver for [`mlx_incremental_snapshot_flagged`]: incremental `PageChunk` framed
/// disk persistence is enabled by default for canonical MLX loads; explicit rollback values
/// (`0`, `false`, `off`, `no`) restore whole-layer `Pages` objects.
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

/// Default-on gate for incremental `PageChunk` canonical MLX disk persistence.
/// Rollback: `FIFI_MLX_INCREMENTAL_SNAPSHOT=0` (read once per process; restart to change).
#[cfg(all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64"))]
pub(crate) fn mlx_incremental_snapshot_flagged() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        let raw = std::env::var_os("FIFI_MLX_INCREMENTAL_SNAPSHOT");
        mlx_incremental_snapshot_enabled(raw.as_deref().and_then(std::ffi::OsStr::to_str))
    })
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

/// The shared step as the host-store adapter sees it: the shape of its snapshots and the most
/// positions a session of the load can reach (not what the part in the step holds now). `P` is
/// the path its prefix store keeps entries under.
pub(crate) struct StateFamily<'a, P> {
    shape: &'a SnapshotShape,
    longest: usize,
    /// The host memory one more stored entry may take, read when a read begins and after a save:
    /// the figure a save of an entry is admitted against, so a read lands exactly the entries the
    /// store would keep, and the store goes to disk when a save would be refused.
    available: fn(&'static str) -> Option<u64>,
    path: PhantomData<fn() -> P>,
}

impl<'a, P> StateFamily<'a, P> {
    pub(crate) fn new(shape: &'a SnapshotShape, longest: usize) -> Self {
        Self {
            shape,
            longest,
            available: crate::family::mem::entry_room_bytes,
            path: PhantomData,
        }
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

    /// A stored snapshot offers its buffer: the writer copies it out while the store still holds
    /// it, so a spill makes no packed copy. A snapshot laid out otherwise is not this load's.
    fn view(&self, snapshot: &StateSnapshot) -> Option<SnapshotView> {
        (snapshot.shape() == self.shape).then(|| SnapshotView {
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
        entry_layout(self.shape, positions)
    }

    /// One allocation of the entry's bytes, admitted as a save of the same entry is: against the
    /// host memory one more entry may take now, which the store, the queued writes and every other
    /// owner already hold out of. The read takes nothing more than this until it is stored.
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

    /// The landing becomes the snapshot's buffer: no copy.
    fn finish_landing(
        &mut self,
        landing: Vec<u8>,
        positions: usize,
    ) -> Result<StateSnapshot, EngError> {
        StateSnapshot::from_parts(self.shape.clone(), positions, landing)
    }
}

/// The layout of an entry of `positions`: one object per part of the snapshot's buffer, back to
/// back in its order. The recurrent ring and record are fixed state tagged by their mixer kind
/// (`convolution`, `deltanet`, `mamba`); full and sliding-window attention planes are pages. A
/// part of no bytes has no object.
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
    Ok(layout)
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
            if group == 0
                || param_bytes == 0
                || !head_dim.is_multiple_of(4)
                || !head_dim.is_multiple_of(group)
            {
                return Err(EngError::BadRequest(format!(
                    "invalid Affine8 plane geometry: head_dim={head_dim} group={group} param_bytes={param_bytes}"
                )));
            }
            let groups = head_dim / group;
            let param_row = groups * param_bytes;
            Ok(vec![head_dim, param_row, param_row])
        }
        KvFormat::Int8 { group, scale_bytes } => {
            let group = group as usize;
            let scale_bytes = scale_bytes as usize;
            if group == 0 || !head_dim.is_multiple_of(group) {
                return Err(EngError::BadRequest("invalid Int8 plane geometry".into()));
            }
            Ok(vec![head_dim + (head_dim / group) * scale_bytes])
        }
        KvFormat::Int4 { group, scale_bytes } => {
            let group = group as usize;
            let scale_bytes = scale_bytes as usize;
            if group == 0 || !head_dim.is_multiple_of(2) || !head_dim.is_multiple_of(group) {
                return Err(EngError::BadRequest("invalid Int4 plane geometry".into()));
            }
            Ok(vec![head_dim / 2 + (head_dim / group) * scale_bytes])
        }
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

/// Incremental `ObjectRole::PageChunk` layout for a canonical `StateSnapshot` of `positions`:
/// fixed-state objects first, then each full linear attention visit sliced into immutable
/// `frame_rows`-row `PageChunk` objects (packing K + V sub-tensors across heads so full frames are
/// content-identical across growing prefix lengths). Windowed/indexed visits emit whole `Pages`.
#[allow(dead_code, reason = "used by MLX PageChunk snapshot persistence")]
pub(crate) fn entry_layout_framed(
    shape: &SnapshotShape,
    positions: usize,
    frame_rows: usize,
) -> Result<SlabLayout, EngError> {
    let overflow = || EngError::MemoryPlan("a framed kv disk entry's size overflows".into());
    let mut at = 0usize;
    let mut layout = SlabLayout {
        objects: Vec::new(),
        roles: Vec::new(),
    };
    if let Some(bytes) = shape.ring.filter(|&n| n > 0) {
        layout.objects.push(vec![Run { slab: at, bytes }]);
        layout.roles.push(ObjectRole::FixedState {
            kind: shape.ring_role_kind(),
        });
        at = at.checked_add(bytes).ok_or_else(overflow)?;
    }
    if let Some(bytes) = shape.record.filter(|&n| n > 0) {
        layout.objects.push(vec![Run { slab: at, bytes }]);
        layout.roles.push(ObjectRole::FixedState {
            kind: shape.record_role_kind(),
        });
        at = at.checked_add(bytes).ok_or_else(overflow)?;
    }
    if let Some(bytes) = shape.extra_fixed.filter(|&n| n > 0) {
        layout.objects.push(vec![Run { slab: at, bytes }]);
        layout
            .roles
            .push(ObjectRole::FixedState { kind: "adapter" });
        at = at.checked_add(bytes).ok_or_else(overflow)?;
    }
    for (visit_idx, visit) in shape.visits.iter().enumerate() {
        let range = visit.stored_range(positions);
        let rows = range.end.saturating_sub(range.start);
        if visit.window.is_none() && visit.indexer.is_none() {
            if rows == 0 {
                continue;
            }
            let heads = usize::try_from(visit.row_shape.heads_kv).map_err(|_| overflow())?;
            let mut tensors: Vec<(usize, usize, usize)> = Vec::new();
            for row_bytes in plane_subtensor_row_bytes(visit.k_format, visit.row_shape)? {
                let bytes = heads
                    .checked_mul(rows)
                    .and_then(|n| n.checked_mul(row_bytes))
                    .ok_or_else(overflow)?;
                tensors.push((at, heads, row_bytes));
                at = at.checked_add(bytes).ok_or_else(overflow)?;
            }
            if let Some(vf) = visit.v_format {
                for row_bytes in plane_subtensor_row_bytes(vf, visit.row_shape)? {
                    let bytes = heads
                        .checked_mul(rows)
                        .and_then(|n| n.checked_mul(row_bytes))
                        .ok_or_else(overflow)?;
                    tensors.push((at, heads, row_bytes));
                    at = at.checked_add(bytes).ok_or_else(overflow)?;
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
            })?;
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
            "framed layout bytes ({at}) differ from canonical snapshot bytes ({expected})"
        )));
    }
    Ok(layout)
}

/// What names a shared-step load to an entry kept outside the process: the checkpoint, the
/// tokenizer and template digests, the dynamic [`FamilyContract`], the canonical per-visit
/// layout description under [`LAYOUT_TAG`], and the numeric path.
pub(crate) fn load_identity(
    identity: &PrefixIdentity,
    shape: &SnapshotShape,
    family: FamilyContract,
    numeric_path: String,
) -> LoadIdentity {
    LoadIdentity {
        weights: identity.weights.to_string(),
        tokenizer: identity.tokenizer.to_string(),
        template: identity.template.to_string(),
        numeric_path,
        family,
        layout: format!("{LAYOUT_TAG}; {}", shape.describe_canonical()),
    }
}

/// What a pooled card start needs to keep its saved prefixes on disk: the tier's directory and
/// bounds, why it is on, and the checkpoint, tokenizer and template digests its entries are named
/// by. `session_park::open_card_disk` opens the tier from it.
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
    /// The disk plan of a start whose tier `planned` resolved: none while the tier is off,
    /// otherwise its directory and origin with the digests `identity` names the load's entries by
    /// (asked for only when the tier is on).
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

/// Opt-out switch for latency-aware NVMe restore admission (`T_restore + T_delta <= T_cold`).
/// Default ON; set `FIFI_KV_DISK_COST_GATE=0`/`false`/`off`/`no` to force unconditional disk hits.
pub(crate) const KV_DISK_COST_GATE_VAR: &str = "FIFI_KV_DISK_COST_GATE";

#[cfg(test)]
#[allow(dead_code)]
static COST_GATE_TEST_OVERRIDE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

#[cfg(test)]
#[allow(dead_code)]
pub(crate) fn set_cost_gate_override_for_test(enabled: Option<bool>) {
    let raw = match enabled {
        None => 0,
        Some(false) => 1,
        Some(true) => 2,
    };
    COST_GATE_TEST_OVERRIDE.store(raw, std::sync::atomic::Ordering::SeqCst);
}

pub(crate) fn cost_gate_enabled() -> bool {
    #[cfg(test)]
    match COST_GATE_TEST_OVERRIDE.load(std::sync::atomic::Ordering::SeqCst) {
        1 => return false,
        2 => return true,
        _ => {}
    }
    match std::env::var(KV_DISK_COST_GATE_VAR).ok().as_deref() {
        Some(v) => !matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "off" | "no"
        ),
        None => true,
    }
}

/// Minimum prefill rows required before recording a throughput sample into the prefill EWMA so
/// tiny 1-token suffix boundaries do not distort chunked prefill rate estimates.
pub(crate) const MIN_PREFILL_CALIBRATION_ROWS: usize = 16;
/// Row threshold separating weight-bandwidth-bound conversational deltas (`< 512` rows) from
/// compute-amortized bulk prefill chunks (`>= 512` rows), preventing small MoE delta samples from
/// overestimating multi-thousand-token cold prefill latency.
pub(crate) const BULK_PREFILL_ROWS: usize = 512;
const COST_EWMA_ALPHA: f64 = 0.30;
const RESTORE_BASE_OVERHEAD_MS: f64 = 12.0;
const MIN_PREFILL_TOKS_PER_MS: f64 = 0.01;
const MAX_PREFILL_TOKS_PER_MS: f64 = 1_000.0;
const MIN_RESTORE_BYTES_PER_MS: f64 = 10_000.0;
const MAX_RESTORE_BYTES_PER_MS: f64 = 20_000_000.0;

/// Model-agnostic latency comparison between restoring a disk checkpoint (`T_restore + T_delta`)
/// and recomputing from the best in-memory baseline (`T_cold`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct RestoreCostEstimate {
    pub(crate) restore_ms: f64,
    pub(crate) delta_prefill_ms: f64,
    pub(crate) cold_prefill_ms: f64,
}

impl RestoreCostEstimate {
    /// Estimated total prefill-completion latency when restoring the disk checkpoint.
    pub(crate) fn total_restored_ms(self) -> f64 {
        self.restore_ms + self.delta_prefill_ms
    }

    /// True when restoring from disk plus delta prefill is faster than or equal to recomputation.
    pub(crate) fn favors_restore(self) -> bool {
        self.total_restored_ms() <= self.cold_prefill_ms
    }
}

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
    plan: CheckpointPlan,
    part_lengths: Vec<usize>,
    available: fn(&'static str) -> Option<u64>,
    stats: StepDiskStats,
    last_tier: PrefixTier,
    last_durable_positions: Option<usize>,
    max_enqueued_positions: Option<usize>,
    failed_before_drain: u64,
    ewma_small_prefill_toks_per_ms: Option<f64>,
    ewma_bulk_prefill_toks_per_ms: Option<f64>,
    ewma_restore_bytes_per_ms: Option<f64>,
}

impl StepDiskTier {
    /// Builds a [`StepDiskTier`] directly from a validated [`StepStateLayout`] and its
    /// [`CheckpointPlan`].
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
        disk: HostStoreDisk,
        shape: SnapshotShape,
        longest: usize,
        plan: CheckpointPlan,
        part_lengths: Vec<usize>,
    ) -> Self {
        let failed_before_drain = disk.tier.counters.failed;
        Self {
            disk,
            shape,
            longest,
            plan,
            part_lengths,
            available: crate::family::mem::entry_room_bytes,
            stats: StepDiskStats::default(),
            last_tier: PrefixTier::default(),
            last_durable_positions: None,
            max_enqueued_positions: None,
            failed_before_drain,
            ewma_small_prefill_toks_per_ms: None,
            ewma_bulk_prefill_toks_per_ms: None,
            ewma_restore_bytes_per_ms: None,
        }
    }

    fn has_prefill_calibration(&self) -> bool {
        self.ewma_bulk_prefill_toks_per_ms.is_some()
            || self.ewma_small_prefill_toks_per_ms.is_some()
    }

    fn rate_for_rows(&self, rows: usize) -> Option<f64> {
        if rows >= BULK_PREFILL_ROWS {
            self.ewma_bulk_prefill_toks_per_ms
                .or(self.ewma_small_prefill_toks_per_ms)
        } else {
            self.ewma_small_prefill_toks_per_ms
                .or(self.ewma_bulk_prefill_toks_per_ms)
        }
    }

    /// Records an observed prefill throughput sample (`rows` tokens fed in `ms` milliseconds) into
    /// either the bulk (`>= 512` rows) or small-delta (`16..512` rows) EWMA. Sub-millisecond
    /// synthetic samples (such as zero-weight test fakes) are ignored.
    pub(crate) fn record_prefill_sample(&mut self, rows: usize, ms: f64) {
        if rows < MIN_PREFILL_CALIBRATION_ROWS || !ms.is_finite() || ms < 1.0 {
            return;
        }
        let sample = ((rows as f64) / ms).clamp(MIN_PREFILL_TOKS_PER_MS, MAX_PREFILL_TOKS_PER_MS);
        let slot = if rows >= BULK_PREFILL_ROWS {
            &mut self.ewma_bulk_prefill_toks_per_ms
        } else {
            &mut self.ewma_small_prefill_toks_per_ms
        };
        *slot = Some(match *slot {
            Some(prev) => COST_EWMA_ALPHA * sample + (1.0 - COST_EWMA_ALPHA) * prev,
            None => sample,
        });
        #[cfg(test)]
        push_prefill_sample_for_test(rows, ms);
    }

    /// Records an observed end-to-end disk restore sample (`bytes` payload restored + imported in
    /// `ms` milliseconds).
    pub(crate) fn record_restore_sample(&mut self, bytes: u64, ms: f64) {
        if bytes == 0 || !ms.is_finite() || ms <= 0.0 {
            return;
        }
        let sample =
            ((bytes as f64) / ms).clamp(MIN_RESTORE_BYTES_PER_MS, MAX_RESTORE_BYTES_PER_MS);
        self.ewma_restore_bytes_per_ms = Some(match self.ewma_restore_bytes_per_ms {
            Some(prev) => COST_EWMA_ALPHA * sample + (1.0 - COST_EWMA_ALPHA) * prev,
            None => sample,
        });
        #[cfg(test)]
        push_restore_sample_for_test(bytes, ms);
    }

    /// Estimates `T_restore + T_delta_prefill` vs `T_cold_prefill` once restore byte throughput
    /// and the applicable prefill throughput regime have been measured.
    ///
    /// Both arms execute `delta_rows` at the delta regime rate; cold recomputation replaces
    /// `T_restore` with `bypassed_rows / bulk_rate` (requiring a bulk sample whenever
    /// `bypassed_rows >= BULK_PREFILL_ROWS` so weight-bound MoE deltas never inflate `T_cold`).
    pub(crate) fn estimate_restore_cost(
        &self,
        total_prompt_tokens: usize,
        ram_best_len: usize,
        candidate_key_len: usize,
    ) -> Option<RestoreCostEstimate> {
        let restore_rate = self.ewma_restore_bytes_per_ms?;
        if candidate_key_len < 2 || total_prompt_tokens < candidate_key_len {
            return None;
        }
        let positions = candidate_key_len - 1;
        let snapshot_bytes = self.shape.bytes(positions).ok()? as u64;
        let restore_ms = RESTORE_BASE_OVERHEAD_MS + (snapshot_bytes as f64) / restore_rate;
        let total_rows = total_prompt_tokens.saturating_sub(1);
        let baseline_rows = if ram_best_len >= 2 {
            ram_best_len - 1
        } else {
            0
        };
        let bypassed_rows = positions.saturating_sub(baseline_rows);
        let bypassed_rate = if bypassed_rows >= BULK_PREFILL_ROWS {
            self.ewma_bulk_prefill_toks_per_ms?
        } else {
            self.rate_for_rows(bypassed_rows)?
        };
        let delta_rows = total_rows.saturating_sub(positions);
        let delta_rate = self.rate_for_rows(delta_rows)?;
        let delta_prefill_ms = (delta_rows as f64) / delta_rate;
        let cold_prefill_ms = (bypassed_rows as f64) / bypassed_rate + delta_prefill_ms;
        Some(RestoreCostEstimate {
            restore_ms,
            delta_prefill_ms,
            cold_prefill_ms,
        })
    }

    fn family(&self) -> StateFamily<'_, ()> {
        StateFamily::new(&self.shape, self.longest).with_available(self.available)
    }

    /// Whether `key` is eligible to be spilled to disk (avoiding unnecessary GPU D2H exports
    /// for short prefixes or keys already queued/present on disk).
    pub(crate) fn would_spill(&self, key: &[u32]) -> bool {
        if key.len() < 2 {
            return false;
        }
        let positions = key.len() - 1;
        positions >= MIN_POSITIONS && positions <= self.longest && !self.disk.tier.has(key)
    }

    /// Enqueues a full [`StateSnapshot`] for zero-copy background persistence when eligible.
    pub(crate) fn spill_snapshot(
        &mut self,
        key: &[u32],
        kind: SaveKind,
        snapshot: StateSnapshot,
    ) -> bool {
        if key.len() < 2 {
            return false;
        }
        let positions = key.len() - 1;
        if positions < MIN_POSITIONS || positions > self.longest || snapshot.fed() != positions {
            return false;
        }
        if self.disk.tier.has(key) {
            return false;
        }
        let offer = {
            let family = self.family();
            let Some(offer) = held_of(&family, key, kind, &snapshot, Reason::Watermark) else {
                return false;
            };
            offer
        };
        self.disk.tier.enqueue(offer);
        self.stats.spills += 1;
        self.max_enqueued_positions = Some(
            self.max_enqueued_positions
                .map_or(positions, |prev| prev.max(positions)),
        );
        self.pump_background(PUMP_EMIT_BYTES);
        if self.disk.tier.cache.has_exact(key) {
            self.last_durable_positions = Some(
                self.last_durable_positions
                    .map_or(positions, |prev| prev.max(positions)),
            );
        }
        true
    }

    /// Packs a [`Kept`] snapshot according to this tier's [`SnapshotShape`] and enqueues it for
    /// background persistence when eligible.
    pub(crate) fn spill_if_eligible<P: PartialEq>(
        &mut self,
        _store: &PrefixStore<Kept, P>,
        key: &[u32],
        _path: P,
        kind: SaveKind,
        kept: &Kept,
    ) -> bool {
        if key.len() < 2 {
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

    /// Promotes the longest verified full [`StateSnapshot`] from disk strictly longer than
    /// `ram_best_len` using [`HostStoreDisk::promote`] and [`StateFamily`].
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn promote_snapshot(
        &mut self,
        below: &[u32],
        ram_best_len: usize,
    ) -> Option<(usize, StateSnapshot)> {
        self.promote_snapshot_aligned(below, ram_best_len, 1)
    }

    /// Promotes the longest `piece`-aligned verified full [`StateSnapshot`] from disk strictly
    /// longer than `ram_best_len`, skipping off-lattice entries and shortening cleanly when tight
    /// host RAM admission or corrupt manifests reject a longer candidate.
    pub(crate) fn promote_snapshot_aligned(
        &mut self,
        below: &[u32],
        ram_best_len: usize,
        piece: usize,
    ) -> Option<(usize, StateSnapshot)> {
        self.promote_snapshot_for_prompt(below, below.len(), ram_best_len, piece)
    }

    /// Promotes the fastest admissible `piece`-aligned verified full [`StateSnapshot`] from disk
    /// strictly longer than `ram_best_len`. When prefill throughput has been calibrated and the
    /// cost gate is enabled, skips candidates whose `T_restore + T_delta_prefill` exceeds
    /// recomputation (`T_cold_prefill`) without removing their valid manifests from disk.
    pub(crate) fn promote_snapshot_for_prompt(
        &mut self,
        below: &[u32],
        total_prompt_tokens: usize,
        ram_best_len: usize,
        piece: usize,
    ) -> Option<(usize, StateSnapshot)> {
        self.last_tier = PrefixTier::default();
        let candidates = self.disk.tier.cache.lookup_all(below);
        if candidates.is_empty() {
            return None;
        }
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
        if eligible.is_empty() {
            if skipped_by_cost {
                self.stats.cost_skipped_promotions += 1;
            }
            self.last_tier = restore_tier(Some(&mut self.disk), 0, None);
            return None;
        }
        // When cost estimates are available, prefer the candidate with the lowest total estimated
        // completion time (`T_restore + T_delta_prefill`), breaking ties by longest `key_len`.
        if check_cost {
            eligible.sort_by(|a, b| match (a.2, b.2) {
                (Some(ca), Some(cb)) => ca
                    .total_cmp(&cb)
                    .then_with(|| b.1.key_len.cmp(&a.1.key_len)),
                _ => a.0.cmp(&b.0),
            });
        }
        for (orig_idx, candidate, _) in eligible {
            if orig_idx > 0 {
                skipped_longer = true;
            }
            let missed_before = self.disk.tier.counters.missed;
            let mut temp: PrefixStore<StateSnapshot, ()> = PrefixStore::with_limits(StoreLimits {
                roots: 0,
                entries: 1,
            });
            let shape = self.shape.clone();
            let mut family =
                StateFamily::<()>::new(&shape, self.longest).with_available(self.available);
            self.disk.tier.hit = None;
            self.disk
                .promote(&mut family, &mut temp, &(), &below[..candidate.key_len + 1]);
            let corrupt_delta = self.disk.tier.counters.missed.saturating_sub(missed_before);
            if corrupt_delta > 0 {
                self.stats.corrupt_rejects += corrupt_delta;
            }
            if let Some(hit) = self.disk.tier.hit
                && hit.key_len == candidate.key_len
                && let Some(snap) = temp.take_snapshot(&below[..hit.key_len], &())
            {
                self.last_tier = restore_tier(Some(&mut self.disk), hit.key_len, None);
                self.stats.promotions += 1;
                if skipped_longer {
                    self.stats.shortened_promotions += 1;
                }
                return Some((hit.key_len, snap));
            }
            skipped_longer = true;
        }
        self.last_tier = restore_tier(Some(&mut self.disk), 0, None);
        None
    }

    /// Promotes the longest admissible [`Kept`] checkpoint from disk strictly longer than what
    /// `store` already holds, evicting RAM entries and shortening to an earlier saved checkpoint
    /// when tight RAM admission declines a longer candidate.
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
            let need_u64 = bytes as u64;
            if let Some(limit) = ram_budget {
                if need_u64 > limit {
                    tried_longer = true;
                    continue;
                }
                while store.snapshots().map(Kept::bytes).sum::<u64>() + need_u64 > limit {
                    if !store.evict_lru_one(None) {
                        break;
                    }
                }
                if store.snapshots().map(Kept::bytes).sum::<u64>() + need_u64 > limit {
                    tried_longer = true;
                    continue;
                }
            }
            if admit(bytes).is_err() {
                // Evict cached RAM entries to free room before giving up on this candidate.
                while admit(bytes).is_err() {
                    if !store.evict_lru_one(None) {
                        break;
                    }
                }
                if admit(bytes).is_err() {
                    tried_longer = true;
                    continue;
                }
            }
            let shape = self.shape.clone();
            let mut family =
                StateFamily::<()>::new(&shape, self.longest).with_available(self.available);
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
                    .read_into(&candidate, below, &slab_layout, &mut |slab, part| {
                        place_in_vec(&mut landing, slab, part)
                    });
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
                self.disk.tier.counters.restored += 1;
                self.disk.tier.hit = Some(crate::family::kv_disk::Hit {
                    key_len: candidate.key_len,
                    bytes: stats.bytes,
                    ms: stats.ms,
                });
                self.last_tier = restore_tier(Some(&mut self.disk), candidate.key_len, None);
                self.stats.promotions += 1;
                if tried_longer {
                    self.stats.shortened_promotions += 1;
                }
                let elapsed_ms = began.elapsed().as_secs_f64() * 1_000.0;
                self.record_restore_sample(stats.bytes, elapsed_ms);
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
        let family = StateFamily::<()>::new(&shape, self.longest).with_available(self.available);
        self.disk.pump_with(&family, budget);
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
        let family = StateFamily::<()>::new(&shape, self.longest).with_available(self.available);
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

    /// Verifies that every indexed disk manifest still has its underlying content-addressed
    /// objects on disk, removing any stale manifests cleanly.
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

    /// Updates [`Self::last_tier`] after a RAM restore when disk was not used.
    pub(crate) fn note_ram_restore(&mut self, restored_len: usize) {
        self.disk.tier.hit = None;
        self.last_tier = restore_tier(Some(&mut self.disk), restored_len, None);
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
    let identity = PrefixIdentity {
        weights: weights_hex.into(),
        tokenizer: crate::weights::sha256_hex(&text_identity.tokenizer_json).into(),
        template: crate::weights::sha256_hex(&text_identity.chat_template_jinja).into(),
    };
    let contract = family_contract(adapter, backend_tag, shape, position_encoding, "chat");
    let load = load_identity(&identity, shape, contract, numeric_path);
    Ok(HostStoreDisk::open(
        label,
        &resolved,
        origin,
        &load,
        slots.max(1),
    ))
}

/// Plans and opens an opt-in [`HostStoreDisk`] for any GGUF-backed CUDA family using the shared
/// `step-state-v2` load identity. Requires an explicit `kv_cache` configuration or environment
/// opt-in (`FIFI_KV_CACHE=1` / `FIFI_KV_CACHE_DIR`); enabling in-memory `prefix_reuse` alone never
/// opens a default cache directory or writes conversation-derived state to disk.
#[cfg(feature = "native-cuda")]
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
    let weights_hex = crate::weights::sha256_hex(
        &crate::weights::gguf_identity_digest(header, gguf_path, None)
            .map_err(|error| EngError::Checkpoint(format!("{label} prefix identity: {error}")))?,
    );
    open_host_store_disk(
        label,
        family_dir,
        adapter,
        "cuda.single-card",
        kv_cache,
        prefix_reuse,
        weights_hex,
        text_identity,
        shape,
        position_encoding,
        numeric_path,
        slots,
        false,
    )
}

/// Plans and opens a portable [`StepDiskTier`] for any single-session family using the shared
/// versioned [`StateFamily`] contract (`step-state-v2`). When `default_on` is false, the tier
/// activates only when `kv_cache` is explicitly configured (or opted in via environment).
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

/// Plans and opens an opt-in [`StepDiskTier`] from a [`PrefixIdentity`] and [`SnapshotShape`].
/// Stays off unless `kv_cache` or `FIFI_KV_CACHE=1` / `FIFI_KV_CACHE_DIR` is explicitly configured.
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
/// explicit `kv_cache` configuration or environment opt-in (`FIFI_KV_CACHE=1` / `FIFI_KV_CACHE_DIR`);
/// enabling in-memory `prefix_reuse` alone never opens a default cache directory or writes
/// conversation-derived state to disk.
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

#[cfg(test)]
#[derive(Debug, Clone, Copy)]
#[allow(dead_code)]
pub(crate) struct CostGateTrace {
    pub(crate) decisions: [(usize, usize, RestoreCostEstimate); 8],
    pub(crate) decision_count: usize,
    pub(crate) last_restore: Option<(u64, f64)>,
    pub(crate) prefill_ms_sum: f64,
    pub(crate) prefill_rows_sum: usize,
}

#[cfg(test)]
static TRACE_COST_ACTIVE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
#[cfg(test)]
static TRACE_COST_STATE: std::sync::Mutex<Option<CostGateTrace>> = std::sync::Mutex::new(None);

#[cfg(test)]
#[allow(dead_code)]
pub(crate) fn begin_cost_gate_trace_for_test() {
    let empty = CostGateTrace {
        decisions: [(
            0,
            0,
            RestoreCostEstimate {
                restore_ms: 0.0,
                delta_prefill_ms: 0.0,
                cold_prefill_ms: 0.0,
            },
        ); 8],
        decision_count: 0,
        last_restore: None,
        prefill_ms_sum: 0.0,
        prefill_rows_sum: 0,
    };
    *TRACE_COST_STATE.lock().unwrap() = Some(empty);
    TRACE_COST_ACTIVE.store(true, std::sync::atomic::Ordering::SeqCst);
}

#[cfg(test)]
#[allow(dead_code)]
pub(crate) fn take_cost_gate_trace_for_test() -> Option<CostGateTrace> {
    TRACE_COST_ACTIVE.store(false, std::sync::atomic::Ordering::SeqCst);
    TRACE_COST_STATE.lock().unwrap().take()
}

#[cfg(test)]
fn push_cost_decision_for_test(prompt: usize, key_len: usize, est: RestoreCostEstimate) {
    if !TRACE_COST_ACTIVE.load(std::sync::atomic::Ordering::SeqCst) {
        return;
    }
    if let Some(tr) = TRACE_COST_STATE.lock().unwrap().as_mut()
        && tr.decision_count < tr.decisions.len()
    {
        tr.decisions[tr.decision_count] = (prompt, key_len, est);
        tr.decision_count += 1;
    }
}

#[cfg(test)]
fn push_restore_sample_for_test(bytes: u64, ms: f64) {
    if !TRACE_COST_ACTIVE.load(std::sync::atomic::Ordering::SeqCst) {
        return;
    }
    if let Some(tr) = TRACE_COST_STATE.lock().unwrap().as_mut() {
        tr.last_restore = Some((bytes, ms));
    }
}

#[cfg(test)]
fn push_prefill_sample_for_test(rows: usize, ms: f64) {
    if !TRACE_COST_ACTIVE.load(std::sync::atomic::Ordering::SeqCst) {
        return;
    }
    if let Some(tr) = TRACE_COST_STATE.lock().unwrap().as_mut() {
        tr.prefill_rows_sum += rows;
        tr.prefill_ms_sum += ms;
    }
}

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
        PrefixIdentity {
            weights: "w".into(),
            tokenizer: "t".into(),
            template: "p".into(),
        }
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
        let v1_load = LoadIdentity {
            weights: identity().weights.to_string(),
            tokenizer: identity().tokenizer.to_string(),
            template: identity().template.to_string(),
            numeric_path: NUMERIC.to_owned(),
            family: FamilyContract {
                adapter: "step.card",
                backend: "cuda.single-card",
                snapshot_schema: "step.state-snapshot.v1",
                payload_abi: "delta-ring-record.kv-planes-by-visit.v1",
                position_policy: "absolute-rope-from-zero",
                render_mode: "chat",
            },
            layout: format!("card-step-state-v1; {}", sh.describe()),
        };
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
        let id = PrefixIdentity {
            weights: "flash-weights".into(),
            tokenizer: "flash-tok".into(),
            template: "flash-tmpl".into(),
        };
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
}
