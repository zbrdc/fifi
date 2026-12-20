//! Opt-in canonical `step-state-v2` disk tier for Flash-Next MLX (`kv_cache` config or
//! `FIFI_KV_CACHE=1` / `FIFI_KV_CACHE_DIR`, with `prefix_reuse` enabled and
//! `FIFI_MLX_CANONICAL_SNAPSHOT` not set to `0`).
//!
//! Keeps hot in-memory prefixes device-authoritative (`ResidentSnapshot`, zero permanent
//! duplicate host copies). On spill or graceful stop, exports canonical chronological
//! `StateSnapshot` bytes (DeltaNet rings/records, host PLE trailer, and QSA K/V/IndexKeys)
//! through shared `kv_disk::HostStoreDisk` and `state_disk::open_host_store_disk`; on restart or
//! cache miss, verifies and reimports device planes via
//! `ResidentSnapshot::from_canonical_snapshot`.

use super::{
    executor::FlashExecutor,
    state::{ResidentSnapshot, canonical_snapshot_shape, state_bytes_at_context},
    weights::{RAttn, ResidentWeights},
};
use crate::{
    EngError,
    family::{
        kv_disk::{
            DiskOwner, DiskParts, HostStoreDisk, KvCacheSettings, SlabLayout, SlotBytes,
            SnapshotView, VecFamily, default_host_budget,
        },
        prompt_feed::PrefillPath,
        step::{
            layout::PositionEncoding,
            snapshot::StateSnapshot,
            state_disk::{self, mlx_canonical_snapshot_flagged},
        },
    },
    kernels::MlxKernels,
    sched::SessionBudget,
    tokenizer::TokenizerIdentity,
    weights::{Hidden, pack_digest, sha256_hex},
};
use std::{cell::RefCell, path::Path, rc::Rc};

const TIER_LABEL: &str = "flash-next mlx";

pub(crate) struct FlashDiskFamily<'a> {
    pub(super) kernels: RefCell<&'a mut MlxKernels>,
    pub(super) weights: &'a ResidentWeights,
    pub(super) budget: &'a mut SessionBudget,
    pub(super) context_limit: usize,
    pub(super) prefix_budget: Option<u64>,
    pub(super) cap: Option<u64>,
}

impl VecFamily for FlashDiskFamily<'_> {
    type Snapshot = ResidentSnapshot;
    type Path = PrefillPath;
    const LABEL: &'static str = TIER_LABEL;

    fn longest_entry(&self) -> usize {
        self.context_limit.saturating_sub(1)
    }

    fn part_bytes(&self, positions: usize) -> Result<Vec<usize>, EngError> {
        state_disk::canonical_part_bytes(&canonical_snapshot_shape(self.weights)?, positions)
    }

    fn slab_layout(&self, positions: usize) -> Result<SlabLayout, EngError> {
        state_disk::canonical_slab_layout(&canonical_snapshot_shape(self.weights)?, positions, None)
    }

    fn prepare_slot(
        &self,
        snapshot: &ResidentSnapshot,
    ) -> Result<Option<Rc<dyn SlotBytes>>, EngError> {
        let mut kernels = self.kernels.borrow_mut();
        let canonical = snapshot.to_canonical_snapshot(&mut kernels, self.weights)?;
        Ok(Some(canonical.data))
    }

    fn serializes_device_prepare(&self) -> bool {
        true
    }

    fn view_of(&self, snapshot: &ResidentSnapshot) -> Option<SnapshotView> {
        let positions = snapshot.pos() as usize;
        let shape = canonical_snapshot_shape(self.weights).ok()?;
        let bytes = shape.bytes(positions).ok()? as u64;
        Some(SnapshotView {
            positions,
            bytes,
            slot: Rc::new(Vec::new()),
        })
    }

    fn available_bytes(&self) -> Option<u64> {
        crate::family::mlx_budget::mlx_disk_available_bytes(Self::LABEL, self.cap, &self.kernels)
    }

    fn budget_bytes(&self) -> Option<u64> {
        self.prefix_budget
            .or_else(|| default_host_budget(self.resident()))
    }

    fn resident(&self) -> u64 {
        crate::family::mlx_budget::mlx_disk_resident_bytes(&self.kernels)
    }

    fn room_for(&self, positions: usize) -> Result<(), EngError> {
        let Some(limit) = self.prefix_budget else {
            return Ok(());
        };
        let pos = u32::try_from(positions).map_err(|_| {
            EngError::ContextLimit("Flash-Next MLX disk restore position overflows u32".into())
        })?;
        let kinds: Vec<bool> = self
            .weights
            .layers
            .iter()
            .map(|l| matches!(l.attn, RAttn::Qsa(_)))
            .collect();
        let need = state_bytes_at_context(&self.weights.shape, &kinds, pos)?;
        if need > limit {
            return Err(EngError::MemoryPlan(format!(
                "flash-next mlx disk restore requires {need} B over prefix budget {limit}"
            )));
        }
        Ok(())
    }

    fn finish(&mut self, landing: Vec<u8>, positions: usize) -> Result<ResidentSnapshot, EngError> {
        let shape = canonical_snapshot_shape(self.weights)?;
        let snapshot = StateSnapshot::from_parts(shape, positions, landing)?;
        ResidentSnapshot::from_canonical_snapshot(
            &mut self.kernels.borrow_mut(),
            self.weights,
            self.budget,
            &snapshot,
        )
    }
}

impl FlashExecutor {
    /// Opens the opt-in canonical `step-state-v2` disk tier when `prefix_reuse` is on,
    /// `FIFI_MLX_CANONICAL_SNAPSHOT` is not `0`, and `kv_cache` or `FIFI_KV_CACHE*` opts in.
    pub(in super::super) fn enable_canonical_disk_tier(
        &mut self,
        artifact: &Path,
        kv_cache: Option<&KvCacheSettings>,
        prefix_reuse: bool,
        text_identity: &TokenizerIdentity,
    ) -> Result<(), EngError> {
        self.enable_canonical_disk_tier_with_flag(
            artifact,
            kv_cache,
            prefix_reuse,
            text_identity,
            mlx_canonical_snapshot_flagged(),
        )
    }

    fn enable_canonical_disk_tier_with_flag(
        &mut self,
        artifact: &Path,
        kv_cache: Option<&KvCacheSettings>,
        prefix_reuse: bool,
        text_identity: &TokenizerIdentity,
        canonical_enabled: bool,
    ) -> Result<(), EngError> {
        if !prefix_reuse {
            if kv_cache.is_some() {
                eprintln!("{TIER_LABEL}: kv disk tier off: prefix_reuse is disabled");
            }
            return Ok(());
        }
        if !canonical_enabled {
            if kv_cache.is_some() {
                eprintln!("{TIER_LABEL}: kv disk tier off: FIFI_MLX_CANONICAL_SNAPSHOT=0");
            }
            return Ok(());
        }
        let shape = canonical_snapshot_shape(&self.decoder.weights)?;
        let pos_enc = shape
            .position_encoding
            .as_ref()
            .unwrap_or(&PositionEncoding::None);
        let weights_hex = sha256_hex(&pack_digest(artifact, Hidden::Counted)?);
        let limits = self.prefix.limits();
        let slots = limits.roots + limits.entries;
        let path = self.prefill_path();
        self.disk = state_disk::open_host_store_disk(
            TIER_LABEL,
            "flash_next",
            "flash_next.mlx",
            "mlx.apple-silicon",
            kv_cache,
            prefix_reuse,
            weights_hex,
            text_identity,
            &shape,
            pos_enc,
            format!("mlx {path:?}"),
            slots,
            false,
        )?;
        if let Some(disk) = self.disk.as_mut() {
            disk.attach_resource_ledger(&self.resource_ledger);
            crate::family::mlx_budget::init_single_session_disk_mode(disk);
            crate::family::mlx_budget::log_snapshot_format(TIER_LABEL, None);
            self.log_host_budget();
        }
        Ok(())
    }
}

impl DiskOwner for FlashExecutor {
    type Snapshot = ResidentSnapshot;
    type Path = PrefillPath;
    type Family<'a> = FlashDiskFamily<'a>;
    type Restore = ();

    fn disk_ref(&self) -> Option<&HostStoreDisk> {
        self.disk.as_ref()
    }

    fn disk_mut(&mut self) -> Option<&mut HostStoreDisk> {
        self.disk.as_mut()
    }

    fn disk_parts(&mut self, _restore: Option<()>) -> Option<DiskParts<'_, FlashDiskFamily<'_>>> {
        let disk = self.disk.as_mut()?;
        Some(DiskParts {
            disk,
            family: FlashDiskFamily {
                kernels: RefCell::new(&mut self.decoder.kernels),
                weights: &self.decoder.weights,
                budget: &mut self.decoder.budget,
                context_limit: self.context_limit,
                prefix_budget: self.prefix_budget,
                cap: self.tier_cap,
            },
            store: &mut self.prefix,
        })
    }

    fn restore_path(&self) -> PrefillPath {
        self.prefill_path()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::family::kv_disk::AsyncDiskOwner;
    use crate::family::session::StoreLimits;

    fn test_kv(dir: &Path) -> KvCacheSettings {
        KvCacheSettings {
            enabled: Some(true),
            dir: Some(dir.to_path_buf()),
            quota_bytes: Some(256 << 20),
        }
    }

    fn test_identity() -> TokenizerIdentity {
        TokenizerIdentity {
            tokenizer_json: [1u8; 32],
            tokenizer_config_json: [2u8; 32],
            chat_template_jinja: [3u8; 32],
            generation_config_json: [4u8; 32],
        }
    }

    fn test_pack_dir() -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("config.json"), b"{}").unwrap();
        std::fs::write(dir.path().join("model.safetensors.index.json"), b"{}").unwrap();
        std::fs::write(
            dir.path().join("model-00001-of-00001.safetensors"),
            b"synthetic-flash-next-mlx-shard",
        )
        .unwrap();
        dir
    }

    #[test]
    fn flash_next_mlx_disk_tier_gates_roundtrips_and_enforces_budget() {
        let _serial = crate::native_test_lock();
        let pack = test_pack_dir();
        let kv_root = tempfile::tempdir().unwrap();
        let kv_dir = kv_root.path().join("kv");
        let kv = test_kv(&kv_dir);
        let id = test_identity();

        use crate::family::executor::ExecutorOps;
        let (mut exec, mut session) = super::super::executor::tests::build(
            super::super::executor::tests::rules(vec![], super::super::executor::tests::VOCAB),
        );

        // Default-off with no config leaves disk unarmed.
        exec.enable_canonical_disk_tier(pack.path(), None, true, &id)
            .unwrap();
        assert!(exec.disk_ref().is_none());

        // Disabled prefix_reuse refuses to arm disk even with explicit kv_cache.
        exec.enable_canonical_disk_tier(pack.path(), Some(&kv), false, &id)
            .unwrap();
        assert!(exec.disk_ref().is_none());

        // Rollback flag (FIFI_MLX_CANONICAL_SNAPSHOT=0) refuses to arm disk even with kv_cache.
        exec.enable_canonical_disk_tier_with_flag(pack.path(), Some(&kv), true, &id, false)
            .unwrap();
        assert!(exec.disk_ref().is_none());

        // Explicit kv_cache with prefix_reuse opens owner-only step-state-v2 HostStoreDisk.
        exec.enable_canonical_disk_tier(pack.path(), Some(&kv), true, &id)
            .unwrap();
        assert!(exec.disk_ref().is_some());
        assert_eq!(exec.prefix.limits(), StoreLimits::default());

        // `prefill` holds the trailing prompt token pending, so `[1, 2, 3]` feeds `pos == 2`.
        exec.prefill(&mut session, &[1, 2, 3]).unwrap();
        let saved = exec.decoder.snapshot(&session.state).unwrap();
        let pos = saved.pos() as usize;
        assert_eq!(pos, 2);
        let parts = exec.disk_parts(None).expect("disk armed");
        let prepared = parts
            .family
            .prepare_slot(&saved)
            .unwrap()
            .expect("canonical bytes");
        let layout = parts.family.slab_layout(pos).unwrap();
        let total = usize::try_from(layout.object_bytes().into_iter().sum::<u64>()).unwrap();
        let mut raw = vec![0u8; total];
        prepared.read(0, &mut raw).unwrap();
        let first_bytes = raw.clone();

        let mut parts = exec.disk_parts(None).expect("disk armed");
        let restored = parts.family.finish(raw, pos).unwrap();
        assert_eq!(restored.pos() as usize, pos);
        let reexported = parts
            .family
            .prepare_slot(&restored)
            .unwrap()
            .expect("reexported bytes");
        let mut second_bytes = vec![0u8; total];
        reexported.read(0, &mut second_bytes).unwrap();
        assert_eq!(second_bytes, first_bytes);

        // Tenant scope propagates to both store and disk tier.
        exec.set_tenant_scope(Some("tenant-a"));
        assert_eq!(exec.prefix.tenant_scope(), Some("tenant-a"));
        exec.set_tenant_scope(Some("tenant-b"));
        assert_eq!(exec.prefix.tenant_scope(), Some("tenant-b"));

        // Over-budget restore fails closed.
        exec.prefix_budget = Some(1);
        let parts = exec.disk_parts(None).expect("disk armed");
        assert!(parts.family.room_for(pos).is_err());

        // Explicit cancel handles empty async promote queue cleanly.
        exec.cancel_async_disk_promote_owner(None);

        // When prefix reuse is disabled (StoreLimits::NONE), reporting and catalog stay empty.
        exec.prefix = crate::family::session::PrefixSlot::with_limits(StoreLimits::NONE);
        assert_eq!(exec.prefix_limits(), StoreLimits::NONE);
        assert!(!exec.prefix_store_active());
        assert!(exec.prefix_report().is_none());
        assert!(exec.prefix_catalog().is_empty());
    }

    #[test]
    fn flash_next_mlx_disk_cross_tenant_isolation_and_prefix_reporting() {
        let _serial = crate::native_test_lock();
        let pack = test_pack_dir();
        let kv_root = tempfile::tempdir().unwrap();
        let kv_dir = kv_root.path().join("kv");
        let kv = test_kv(&kv_dir);
        let id = test_identity();

        use crate::family::executor::ExecutorOps;
        use crate::family::kv_disk::MIN_POSITIONS;
        use crate::family::session::SaveKind;
        use crate::sched::job::PrefixHit;

        let (mut exec, mut session) = super::super::executor::tests::build(
            super::super::executor::tests::rules(vec![], super::super::executor::tests::VOCAB),
        );
        exec.enable_canonical_disk_tier(pack.path(), Some(&kv), true, &id)
            .unwrap();
        assert!(exec.has_disk_tier());
        let ledger = exec.resource_ledger_arc().expect("resource ledger");
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            let snap = ledger.snapshot();
            assert!(snap.topology.total_physical_capacity_bytes() > 0);
            assert!(snap.effective_physical.backed_bytes > 0);
        }
        let _ = ledger;

        // HostStoreDisk only persists entries with at least MIN_POSITIONS fed rows (`len >= MIN_POSITIONS + 1`).
        let vocab = super::super::executor::tests::VOCAB as u32;
        let prompt: Vec<u32> = (0..=MIN_POSITIONS).map(|i| (i as u32) % vocab).collect();
        let mut extended = prompt.clone();
        extended.push(0);

        // Tenant A saves a tip and flushes it durably onto the shared HostStoreDisk.
        exec.set_tenant_scope(Some("tenant-a"));
        exec.prefill(&mut session, &prompt).unwrap();
        assert!(exec.save_prefix(&session, &prompt, SaveKind::Tip).unwrap());
        let report_a = exec.prefix_report().expect("prefix report");
        assert_eq!(report_a.entries, 1);
        assert!(report_a.bytes > 0);
        let catalog_a = exec.prefix_catalog();
        assert_eq!(catalog_a.len(), 1);
        assert_eq!(catalog_a[0].key.as_ref(), prompt.as_slice());
        assert!(catalog_a[0].restore_bytes > 0);

        exec.spill_now();
        exec.drain_disk();

        // Simulate eviction from RAM while keeping the persisted disk tier intact.
        exec.prefix = crate::family::session::PrefixSlot::default();
        assert_eq!(exec.prefix_report().unwrap().entries, 0);

        // Tenant B must neither observe nor restore Tenant A's persisted prefix.
        exec.set_tenant_scope(Some("tenant-b"));
        assert!(exec.prefix_catalog().is_empty());
        exec.reset(&mut session).unwrap();
        assert_eq!(exec.restore_prefix(&mut session, &extended).unwrap(), 0);
        assert_eq!(exec.prefix_report().unwrap().hit, PrefixHit::Miss);

        // Tenant A still sees the catalog entry on disk and restores it verbatim.
        exec.set_tenant_scope(Some("tenant-a"));
        let disk_catalog = exec.prefix_catalog();
        assert_eq!(disk_catalog.len(), 1);
        assert_eq!(disk_catalog[0].key.as_ref(), prompt.as_slice());
        assert!(disk_catalog[0].restore_ms_hint.is_some());
        exec.reset(&mut session).unwrap();
        assert_eq!(
            exec.restore_prefix(&mut session, &extended).unwrap(),
            prompt.len()
        );
        assert_eq!(exec.prefix_report().unwrap().hit, PrefixHit::Tip);
        assert_eq!(session.state.pos() as usize, MIN_POSITIONS);
    }
}
