//! Opt-in canonical `step-state-v2` disk tier for Flint MLX (`FIFI_MLX_CANONICAL_SNAPSHOT=1`
//! with `FIFI_FLINT_PREFIX_REUSE=1` and explicit `FIFI_KV_CACHE_DIR` / `FIFI_KV_CACHE=1`).
//!
//! Keeps hot in-memory prefixes device-authoritative (`Rc`-shared `PrefixSnapshot` handles, zero
//! permanent duplicate host copies). On spill or graceful shutdown, exports canonical chronological
//! `StateSnapshot` bytes (`14` full + `35` SWA `WINDOW = 513` BF16 visits) through shared
//! `kv_disk::HostStoreDisk`; on restart or cache miss, verifies and rewraps SWA rings back into
//! device planes via `PrefixSnapshot::from_canonical_snapshot`.

use super::{
    factory::{context_limit, tokenizer_pin},
    mlx_executor::{FlintExecutor, FlintPath, PREFIX_STORE_LIMITS},
    mlx_state::{
        PrefixSnapshot, capacity_target, compact_kv_flagged, mlx_canonical_snapshot_shape,
    },
    park_identity::pack_fingerprint,
};
use crate::{
    EngError,
    family::{
        kv_disk::{
            DiskOwner, DiskParts, HostStoreDisk, LoadIdentity, SlabLayout, SlotBytes, SnapshotView,
            VecFamily, plan_tier_explicit,
        },
        step::{
            layout::PositionEncoding,
            snapshot::StateSnapshot,
            state_disk::{self, mlx_canonical_snapshot_flagged, mlx_incremental_snapshot_flagged},
        },
    },
    kernels::MlxKernels,
    weights::sha256_hex,
};
use std::{cell::RefCell, path::Path, rc::Rc};

const TIER_LABEL: &str = "flint mlx";

pub(super) struct FlintDiskFamily<'a> {
    pub(super) kernels: RefCell<&'a mut MlxKernels>,
    pub(super) context_limit: usize,
    pub(super) frame_rows: Option<usize>,
    pub(super) retention_cap: u64,
    pub(super) retained_bytes: u64,
}

impl VecFamily for FlintDiskFamily<'_> {
    type Snapshot = PrefixSnapshot;
    type Path = FlintPath;
    const LABEL: &'static str = TIER_LABEL;

    fn longest_entry(&self) -> usize {
        self.context_limit.saturating_sub(1)
    }

    fn part_bytes(&self, positions: usize) -> Result<Vec<usize>, EngError> {
        let shape = mlx_canonical_snapshot_shape()?;
        Ok(shape
            .parts(positions)?
            .into_iter()
            .filter(|p| p.bytes > 0)
            .map(|p| p.bytes)
            .collect())
    }

    fn slab_layout(&self, positions: usize) -> Result<SlabLayout, EngError> {
        let shape = mlx_canonical_snapshot_shape()?;
        if let Some(frame_rows) = self.frame_rows {
            return state_disk::entry_layout_framed(&shape, positions, frame_rows);
        }
        state_disk::entry_layout(&shape, positions)
    }

    fn legacy_slab_layout(&self, positions: usize) -> Result<SlabLayout, EngError> {
        let shape = mlx_canonical_snapshot_shape()?;
        state_disk::entry_layout(&shape, positions)
    }

    fn prepare_slot(
        &self,
        snapshot: &PrefixSnapshot,
    ) -> Result<Option<Rc<dyn SlotBytes>>, EngError> {
        let copy = snapshot.make_canonical_host_copy(&mut self.kernels.borrow_mut())?;
        Ok(Some(copy))
    }

    fn prepare_slot_incremental(
        &self,
        snapshot: &PrefixSnapshot,
        skip_prefix_rows: usize,
    ) -> Result<Option<Rc<dyn SlotBytes>>, EngError> {
        let copy = snapshot.make_incremental_canonical_host_copy(
            &mut self.kernels.borrow_mut(),
            skip_prefix_rows,
        )?;
        Ok(Some(copy))
    }

    fn serializes_device_prepare(&self) -> bool {
        true
    }

    fn view_of(&self, snapshot: &PrefixSnapshot) -> Option<SnapshotView> {
        let positions = snapshot.pos() as usize;
        let shape = mlx_canonical_snapshot_shape().ok()?;
        let bytes = shape.bytes(positions).ok()? as u64;
        let slot: Rc<Vec<u8>> = snapshot
            .host_copy()
            .get()
            .unwrap_or_else(|| Rc::new(Vec::new()));
        Some(SnapshotView {
            positions,
            bytes,
            slot,
        })
    }

    fn resident(&self) -> u64 {
        self.kernels
            .borrow()
            .memory_stats()
            .map_or(0, |stats| stats.active)
    }

    fn room_for(&self, positions: usize) -> Result<(), EngError> {
        let limit = u32::try_from(self.context_limit).unwrap_or(u32::MAX);
        let pos = u32::try_from(positions).map_err(|_| {
            EngError::ContextLimit("Flint disk restore position overflows u32".into())
        })?;
        let full_cap = restored_full_capacity(pos, limit);
        let need =
            super::mlx_state::mlx_step_state_layout(full_cap as usize)?.standalone_bytes()?;
        if !crate::family::mlx_budget::retention_admitted(
            need,
            self.retained_bytes,
            self.retention_cap,
        ) {
            return Err(EngError::MemoryPlan(format!(
                "flint disk restore requires {need} B over retention cap {}",
                self.retention_cap
            )));
        }
        Ok(())
    }

    fn finish(&mut self, landing: Vec<u8>, positions: usize) -> Result<PrefixSnapshot, EngError> {
        let shape = mlx_canonical_snapshot_shape()?;
        let snapshot = StateSnapshot::from_parts(shape, positions, landing)?;
        let limit = u32::try_from(self.context_limit).unwrap_or(u32::MAX);
        let pos = u32::try_from(positions).map_err(|_| {
            EngError::ContextLimit("Flint disk restore position overflows u32".into())
        })?;
        let full_cap = restored_full_capacity(pos, limit);
        PrefixSnapshot::from_canonical_snapshot(self.kernels.get_mut(), &snapshot, full_cap)
    }

    fn finish_legacy(
        &mut self,
        landing: Vec<u8>,
        positions: usize,
    ) -> Result<PrefixSnapshot, EngError> {
        self.finish(landing, positions)
    }
}

fn restored_full_capacity(pos: u32, limit: u32) -> u32 {
    if pos == 0 {
        return 0;
    }
    if compact_kv_flagged() {
        crate::family::mlx_kv::compact_capacity(pos, limit)
    } else {
        capacity_target(pos, 0, limit)
    }
}

pub(super) fn load_identity(
    root: &Path,
    template_sha: &[u8; 32],
    path: &FlintPath,
    frame_rows: Option<usize>,
) -> Result<LoadIdentity, EngError> {
    let shape = mlx_canonical_snapshot_shape()?;
    let pos_enc = shape
        .position_encoding
        .as_ref()
        .unwrap_or(&PositionEncoding::None);
    let family =
        state_disk::family_contract("flint.mlx", "mlx.apple-silicon", &shape, pos_enc, "chat");
    let weights_sha = sha256_hex(&pack_fingerprint(root)?);
    let pin = tokenizer_pin();
    let layout = match frame_rows {
        Some(rows) => format!(
            "{}; {}; frame_rows={rows}",
            state_disk::LAYOUT_TAG,
            shape.describe_canonical()
        ),
        None => format!("{}; {}", state_disk::LAYOUT_TAG, shape.describe_canonical()),
    };
    Ok(LoadIdentity {
        weights: weights_sha,
        tokenizer: sha256_hex(&pin.tokenizer_json),
        template: sha256_hex(template_sha),
        numeric_path: format!("mlx {path:?}"),
        family,
        layout,
    })
}

impl FlintExecutor {
    /// Opens the opt-in canonical `step-state-v2` disk tier when `FIFI_MLX_CANONICAL_SNAPSHOT=1`,
    /// `FIFI_FLINT_PREFIX_REUSE=1`, and an explicit KV cache setting (`FIFI_KV_CACHE=1` /
    /// `FIFI_KV_CACHE_DIR`) are armed. Default stays completely off.
    pub(super) fn enable_canonical_disk_tier(&mut self) -> Result<(), EngError> {
        if !mlx_canonical_snapshot_flagged() || !super::prefix_reuse_opt_in() {
            return Ok(());
        }
        let Some((resolved, origin)) = plan_tier_explicit(None, "flint", TIER_LABEL)? else {
            return Ok(());
        };
        let shape = mlx_canonical_snapshot_shape()?;
        let frame_rows = if mlx_incremental_snapshot_flagged() {
            Some(state_disk::framed_layout_rows(
                &shape,
                context_limit() as usize,
            )?)
        } else {
            None
        };
        let path = FlintPath::now(&self.root, self.prefill_piece);
        let load = match load_identity(&self.root, &self.template_sha, &path, frame_rows) {
            Ok(load) => load,
            Err(error) => {
                eprintln!("{TIER_LABEL}: kv disk tier off: the load cannot be named: {error:?}");
                return Ok(());
            }
        };
        let legacy_load = if frame_rows.is_some() {
            load_identity(&self.root, &self.template_sha, &path, None).ok()
        } else {
            None
        };
        self.disk_frame_rows = frame_rows;
        self.disk = HostStoreDisk::open_with_legacy(
            TIER_LABEL,
            &resolved,
            origin,
            &load,
            legacy_load.as_ref(),
            PREFIX_STORE_LIMITS.roots + PREFIX_STORE_LIMITS.entries,
        );
        if let Some(disk) = self.disk.as_mut() {
            disk.set_single_session_mode(true);
            match frame_rows {
                Some(rows) => eprintln!(
                    "{TIER_LABEL}: kv disk snapshot format: step-state-v2 (canonical, incremental PageChunk frame_rows={rows}; auto-migrates whole-layer v2 entries)"
                ),
                None => eprintln!(
                    "{TIER_LABEL}: kv disk snapshot format: step-state-v2 (canonical, whole-layer)"
                ),
            }
        }
        Ok(())
    }
}

impl DiskOwner for FlintExecutor {
    type Snapshot = PrefixSnapshot;
    type Path = FlintPath;
    type Family<'a> = FlintDiskFamily<'a>;
    type Restore = ();

    fn disk_ref(&self) -> Option<&HostStoreDisk> {
        self.disk.as_ref()
    }

    fn disk_mut(&mut self) -> Option<&mut HostStoreDisk> {
        self.disk.as_mut()
    }

    fn disk_parts(&mut self, _restore: Option<()>) -> Option<DiskParts<'_, FlintDiskFamily<'_>>> {
        let disk = self.disk.as_mut()?;
        let retained_bytes: u64 = self
            .prefix
            .snapshots()
            .map(|snapshot| snapshot.charged_bytes())
            .sum();
        Some(DiskParts {
            disk,
            family: FlintDiskFamily {
                kernels: RefCell::new(&mut self.model.kernels),
                context_limit: context_limit() as usize,
                frame_rows: self.disk_frame_rows,
                retention_cap: self.prefix_retention_cap,
                retained_bytes,
            },
            store: &mut self.prefix,
        })
    }

    fn restore_path(&self) -> FlintPath {
        FlintPath::now(&self.root, self.prefill_piece)
    }
}
