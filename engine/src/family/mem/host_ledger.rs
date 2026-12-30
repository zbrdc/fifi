//! The host ledger stores the host memory promises of the fifisrv processes inside their load
//! window. Every host admission of the same user's fifisrv processes on the machine reads
//! those promises.
//!
//! A family's load plan admits its host need against [`super::HostFacts`] once and allocates it
//! over the seconds of its load. Two processes can admit inside that window (a front loading one
//! engine while a residency or supervised worker loads another, or two fronts). They each read the
//! host before the other's allocation shows in `MemAvailable`, and both pass. The ledger closes
//! that window without a second memory authority: it keeps no figure of the host. It keeps, per
//! process, the largest host figure that process admitted inside its load window.
//! [`super::HostFacts::spare`] and [`super::HostFacts::payload_spare`] subtract the promises of the
//! other live processes. Bytes of the need that an allocation materializes inside the window are
//! reported by that allocation (`HostLedger::materialized`). They are credited back to the owner's
//! later checks, so each byte is counted once. No family reports any today (Inkling's text state
//! grows after its window closes). So the report and the credit are compiled into test builds only
//! until the first production allocation reports inside a window. A production promise carries the
//! need in full. Every admission caller coordinates through that one subtraction and through
//! nothing else. The callers are each family's load plan, the host store, the KV disk parking, the
//! tier plans, and progressive residency. A refusal inside another process's window names the
//! promised bytes. The window covers the synchronous load up to the starter's return. An admission
//! that allocates right after it needs no window.
//!
//! One file per pid lives under one directory shared by every fifisrv process of the same user on
//! the machine. That directory is `$XDG_RUNTIME_DIR/enginesrv-host-ledger`, or else the temp
//! directory. A lane sets its own `TMPDIR`, so the runtime directory is preferred. A worker
//! inherits its front's environment and resolves the same directory by the same rule. Creating
//! and removing a file are atomic, so no reader parses a half-written promise. The admission itself
//! (inspect the other promises, decide, publish this one) runs under one advisory lock per shared
//! directory ([`HostLedger::try_admission`]). So two processes that admit against room for one pass
//! one of them, however close together they admit. The next reader ignores and removes a dead pid's
//! file, so a crashed or exited process leaves no stale promise. The window's largest admitted
//! figure stands for the plan because the plan's parts are admitted again inside it. The window
//! opens before the starter runs and closes at the end of the load on whichever thread runs it.
//! Each load receives an authoritative window identity (`LoadWindowGuard` on the starter thread).
//! The starter hands that identity explicitly to a spawned engine thread as an
//! [`EngineWindowToken`] via [`HostLedger::take_window_for_engine_thread`]. Concurrent loads in
//! the same process maintain independent commitments aggregated into the pid's promise file.
//! Finishing, failing, canceling, or unwinding one load releases only its own commitment. It never
//! disturbs a sibling load or an unrelated thread.
//!
//! `FIFI_HOST_LEDGER` is the tri-state switch, `env_override.unwrap_or(qualified_default)`, with
//! `qualified_default = false` until the two-load race is qualified on a device host. Values are
//! `1` for on, `0` for off, and unset or any other value for the default. The effect is Linux-only,
//! where the host facts are read. The Mac reader keeps the unified-memory pool. The ledger does not
//! see the host load of processes that are not fifisrv. The OS floor stays the guard against them.

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, LazyLock, Mutex, MutexGuard, OnceLock};

/// The environment name of the switch.
pub(crate) const HOST_LEDGER_VAR: &str = "FIFI_HOST_LEDGER";

/// Optional environment variable naming the predictive/residency stage key transferred
/// atomically into this worker's load promise under the ledger lock.
pub(crate) const HOST_LEDGER_STAGE_KEY_ENV: &str = "FIFI_HOST_LEDGER_STAGE_KEY";

/// Optional internal environment handoff specifying the shared `HostLedger` directory,
/// canonical device key, and parent-authorized per-domain resource grant passed by
/// `ResidencyManager` or `WorkerSupervisor` to supervised `fifisrv` child processes.
pub(crate) const HOST_LEDGER_WORKER_GRANT_ENV: &str = "FIFI_HOST_LEDGER_WORKER_GRANT";

/// Domain slot count shared with [`super::resource_ledger::PhysicalMemoryDomain`].
pub(crate) const PHYSICAL_DOMAIN_COUNT: usize = 4;

/// The lock file of the shared directory: not a pid, so no reader counts it as a promise.
const LOCK_FILE: &str = ".lock";

/// Prefix for cross-process quarantine records that intentionally outlive crashed/dead processes
/// until release confirmation.
const QUARANTINE_PREFIX: &str = "quar.";

static INSTANCE_SEQ: AtomicU64 = AtomicU64::new(1);
static DIR_MUTEXES: OnceLock<Mutex<BTreeMap<PathBuf, Arc<Mutex<()>>>>> = OnceLock::new();

/// Cross-process hardware topology kind recorded inside `.phys.` state files.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum CrossProcessTopologyKind {
    Discrete,
    Unified,
}

/// Physical pool selector for computing cross-process aggregate commitments and headroom.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CrossProcessPool {
    DiscreteDevice,
    HostRam,
    PinnedHost,
    UnifiedMemory,
    UnifiedAccel,
    LocalNvme,
}

/// Parent-issued worker resource grant recorded in the parent's `.phys.` commitment file.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct IssuedGrantSpec {
    pub(crate) grant_id: u64,
    pub(crate) device_key: Option<String>,
    pub(crate) strict_ceiling: bool,
    pub(crate) authorized_bytes: [u64; PHYSICAL_DOMAIN_COUNT],
    pub(crate) parent_backed_bytes: [u64; PHYSICAL_DOMAIN_COUNT],
    pub(crate) unified_accel_authorized: u64,
    pub(crate) unified_accel_parent_backed: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) device_set: Option<DeviceSetMember>,
}

/// Durable membership in one admission. Pinned bytes are part of the lead's host budget.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct DeviceSetMember {
    pub(crate) lead_instance: u64,
    pub(crate) lead_grant: u64,
    pub(crate) worker_pid: Option<u32>,
    pub(crate) index: usize,
    pub(crate) count: usize,
    pub(crate) pinned: u64,
    #[serde(default)]
    pub(crate) free_floor: u64,
}

/// Serialized worker grant payload passed from `ResidencyManager` or `WorkerSupervisor` to a
/// spawned worker via [`HOST_LEDGER_WORKER_GRANT_ENV`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct WorkerGrantSpec {
    pub(crate) directory: PathBuf,
    pub(crate) parent_pid: u32,
    pub(crate) parent_instance_id: u64,
    pub(crate) grant_id: u64,
    pub(crate) device_key: Option<String>,
    pub(crate) strict_ceiling: bool,
    pub(crate) authorized_bytes: [u64; PHYSICAL_DOMAIN_COUNT],
    pub(crate) unified_accel_authorized: u64,
    /// The parent's commitment version. An older parent sends none, so a worker that decodes
    /// this grant reports version zero and the parent refuses to reconcile against it.
    #[serde(default)]
    pub(crate) commitment_version: u64,
}

/// Per-instance physical commitments published by one `ResourceLedger` instance.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct LocalPhysicalState {
    #[serde(default)]
    pub(crate) claim_free_floor: u64,
    #[serde(default)]
    pub(crate) pinned_host_bytes: u64,
    pub(crate) healthy_backed_bytes: [u64; PHYSICAL_DOMAIN_COUNT],
    pub(crate) outstanding_credits: [u64; PHYSICAL_DOMAIN_COUNT],
    pub(crate) unified_accel_healthy_backed: u64,
    pub(crate) unified_accel_credits: u64,
    pub(crate) claim_grant: Option<(u64, u64)>,
    pub(crate) issued_grants: Vec<IssuedGrantSpec>,
}

/// Full peer commitment record serialized in `<pid>.phys.<instance_hex>.json`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct PeerPhysicalRecord {
    pub(crate) pid: u32,
    pub(crate) instance_id: u64,
    pub(crate) device_key: Option<String>,
    pub(crate) topology: CrossProcessTopologyKind,
    pub(crate) state: LocalPhysicalState,
}

/// Owner-independent physical quarantine record persisted in `quar.<instance_hex>.<handle_id>.json`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(
    not(test),
    allow(
        dead_code,
        reason = "serialized quarantine audit fields read by recovery tests and external quarantine inspection"
    )
)]
pub(crate) struct CrossProcessQuarantineRecord {
    pub(crate) owner_pid: u32,
    pub(crate) instance_id: u64,
    pub(crate) handle_id: u64,
    pub(crate) owner_id: u64,
    pub(crate) domain: u8,
    pub(crate) slot_dom: u8,
    pub(crate) category: u8,
    pub(crate) device_key: Option<String>,
    pub(crate) bytes: u64,
    pub(crate) unified_accel: bool,
    pub(crate) reason: String,
}

/// Authoritative point-in-time cross-process snapshot read under exclusive `HostLedger` lock.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct CrossProcessSnapshot {
    pub(crate) peers: Vec<PeerPhysicalRecord>,
    pub(crate) quarantines: Vec<CrossProcessQuarantineRecord>,
}

/// Normalizes a PCI bus ID (`00000000:01:00.0` or `0000:01:00.0`) or device ordinal into a
/// canonical shared physical-device identifier (`cuda:pci:<bus>` or `cuda:ord:<ordinal>`).
pub(crate) fn canonical_gpu_device_key(pci_bus_id: Option<&str>, ordinal: usize) -> String {
    if let Some(bus) = pci_bus_id.map(str::trim).filter(|s| !s.is_empty()) {
        let normalized = crate::capability::probe::pci_sysfs_address(bus)
            .unwrap_or_else(|| bus.to_ascii_lowercase());
        format!("cuda:pci:{normalized}")
    } else {
        format!("cuda:ord:{ordinal}")
    }
}

/// Encodes [`WorkerGrantSpec`] for [`HOST_LEDGER_WORKER_GRANT_ENV`].
pub(crate) fn encode_worker_grant_env(spec: &WorkerGrantSpec) -> Result<String, crate::EngError> {
    serde_json::to_string(spec).map_err(|err| {
        crate::EngError::BadRequest(format!("host ledger: failed to encode worker grant: {err}"))
    })
}

/// Decodes and checks [`WorkerGrantSpec`] from [`HOST_LEDGER_WORKER_GRANT_ENV`].
pub(crate) fn decode_worker_grant_env(raw: &str) -> Result<WorkerGrantSpec, crate::EngError> {
    if raw.trim_start().starts_with('[') {
        return Err(crate::EngError::MemoryPlan(
            "scalar worker cannot claim a device set".to_owned(),
        ));
    }
    let spec: WorkerGrantSpec = serde_json::from_str(raw).map_err(|err| {
        crate::EngError::BadRequest(format!(
            "host ledger: malformed {HOST_LEDGER_WORKER_GRANT_ENV} JSON: {err}"
        ))
    })?;
    if spec.directory.as_os_str().is_empty() || spec.parent_instance_id == 0 || spec.grant_id == 0 {
        return Err(crate::EngError::BadRequest(format!(
            "host ledger: invalid {HOST_LEDGER_WORKER_GRANT_ENV} grant identity"
        )));
    }
    Ok(spec)
}

fn device_keys_share_pool(a: Option<&str>, b: Option<&str>) -> bool {
    match (a, b) {
        (Some(x), Some(y)) => x == y,
        (None, None) => true,
        _ => false,
    }
}

fn dir_mutex_for(directory: &Path) -> Arc<Mutex<()>> {
    let key = std::fs::canonicalize(directory).unwrap_or_else(|_| directory.to_path_buf());
    let map = DIR_MUTEXES.get_or_init(|| Mutex::new(BTreeMap::new()));
    let mut guard = map.lock().unwrap_or_else(|e| e.into_inner());
    Arc::clone(guard.entry(key).or_insert_with(|| Arc::new(Mutex::new(()))))
}

fn allocate_instance_id() -> u64 {
    use std::hash::{BuildHasher, Hasher};
    let seq = INSTANCE_SEQ.fetch_add(1, Ordering::Relaxed);
    let mut hasher = std::collections::hash_map::RandomState::new().build_hasher();
    hasher.write_u32(std::process::id());
    hasher.write_u64(seq);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos() as u64);
    hasher.write_u64(nanos);
    let h = hasher.finish().rotate_left(13) ^ seq;
    if h == 0 { 1 } else { h }
}

impl CrossProcessPool {
    fn state_commitment(
        self,
        state: &LocalPhysicalState,
        device_key: Option<&str>,
        self_device_key: Option<&str>,
        include_credits: bool,
    ) -> u64 {
        let cr = |idx: usize| -> u64 {
            if include_credits {
                state.outstanding_credits[idx]
            } else {
                0
            }
        };
        match self {
            Self::DiscreteDevice => {
                if device_keys_share_pool(self_device_key, device_key) {
                    state.healthy_backed_bytes[0].saturating_add(cr(0))
                } else {
                    0
                }
            }
            Self::PinnedHost => state.pinned_host_bytes,
            Self::HostRam | Self::UnifiedMemory => state.healthy_backed_bytes[1]
                .saturating_add(cr(1))
                .saturating_add(state.healthy_backed_bytes[2])
                .saturating_add(cr(2)),
            Self::UnifiedAccel => {
                if device_keys_share_pool(self_device_key, device_key) {
                    state
                        .unified_accel_healthy_backed
                        .saturating_add(if include_credits {
                            state.unified_accel_credits
                        } else {
                            0
                        })
                } else {
                    0
                }
            }
            Self::LocalNvme => state.healthy_backed_bytes[3].saturating_add(cr(3)),
        }
    }

    fn grant_budgets(
        self,
        grant: &IssuedGrantSpec,
        parent_key: Option<&str>,
        self_device_key: Option<&str>,
    ) -> (u64, u64) {
        let g_key = grant.device_key.as_deref().or(parent_key);
        match self {
            Self::DiscreteDevice => {
                if device_keys_share_pool(self_device_key, g_key) {
                    (grant.authorized_bytes[0], grant.parent_backed_bytes[0])
                } else {
                    (0, 0)
                }
            }
            Self::PinnedHost => {
                let bytes = grant.device_set.map_or(0, |set| set.pinned);
                (bytes, bytes)
            }
            Self::HostRam | Self::UnifiedMemory => (
                grant.authorized_bytes[1].saturating_add(grant.authorized_bytes[2]),
                grant.parent_backed_bytes[1].saturating_add(grant.parent_backed_bytes[2]),
            ),
            Self::UnifiedAccel => {
                if device_keys_share_pool(self_device_key, g_key) {
                    (
                        grant.unified_accel_authorized,
                        grant.unified_accel_parent_backed,
                    )
                } else {
                    (0, 0)
                }
            }
            Self::LocalNvme => (grant.authorized_bytes[3], grant.parent_backed_bytes[3]),
        }
    }

    fn worker_grant_authorized(
        self,
        grant: &WorkerGrantSpec,
        self_device_key: Option<&str>,
    ) -> u64 {
        match self {
            Self::DiscreteDevice => {
                if device_keys_share_pool(self_device_key, grant.device_key.as_deref()) {
                    grant.authorized_bytes[0]
                } else {
                    0
                }
            }
            Self::PinnedHost => 0, // no new pinned allocations on an orphaned set
            Self::HostRam | Self::UnifiedMemory => {
                grant.authorized_bytes[1].saturating_add(grant.authorized_bytes[2])
            }
            Self::UnifiedAccel => {
                if device_keys_share_pool(self_device_key, grant.device_key.as_deref()) {
                    grant.unified_accel_authorized
                } else {
                    0
                }
            }
            Self::LocalNvme => grant.authorized_bytes[3],
        }
    }

    fn quarantine_bytes(
        self,
        rec: &CrossProcessQuarantineRecord,
        self_device_key: Option<&str>,
    ) -> u64 {
        match self {
            Self::DiscreteDevice => {
                if rec.slot_dom == 0
                    && device_keys_share_pool(self_device_key, rec.device_key.as_deref())
                {
                    rec.bytes
                } else {
                    0
                }
            }
            Self::PinnedHost => 0, // VMM quarantines are not host pin reservations
            Self::HostRam | Self::UnifiedMemory => {
                if rec.slot_dom == 1 || rec.slot_dom == 2 {
                    rec.bytes
                } else {
                    0
                }
            }
            Self::UnifiedAccel => {
                if rec.unified_accel
                    && device_keys_share_pool(self_device_key, rec.device_key.as_deref())
                {
                    rec.bytes
                } else {
                    0
                }
            }
            Self::LocalNvme => {
                if rec.slot_dom == 3 {
                    rec.bytes
                } else {
                    0
                }
            }
        }
    }
}

impl CrossProcessSnapshot {
    /// Returns true for another live peer process on a matching device pool or non-zero host pool
    /// in the directory. Cold peers at 0 committed bytes on a matching device pool count as live
    /// peer processes. Also returns true for any surviving quarantine record for `self_device_key`
    /// or host pools.
    pub(crate) fn has_active_peers_for_device(&self, self_device_key: Option<&str>) -> bool {
        let has_quarantine = self.quarantines.iter().any(|q| {
            CrossProcessPool::DiscreteDevice.quarantine_bytes(q, self_device_key) > 0
                || CrossProcessPool::HostRam.quarantine_bytes(q, self_device_key) > 0
                || CrossProcessPool::UnifiedMemory.quarantine_bytes(q, self_device_key) > 0
                || CrossProcessPool::UnifiedAccel.quarantine_bytes(q, self_device_key) > 0
        });
        if has_quarantine {
            return true;
        }
        self.peers.iter().any(|peer| {
            let same_dev = device_keys_share_pool(self_device_key, peer.device_key.as_deref());
            let host = CrossProcessPool::HostRam.state_commitment(
                &peer.state,
                peer.device_key.as_deref(),
                self_device_key,
                true,
            );
            same_dev || host > 0
        })
    }

    /// A free floor is a shared minimum, never backing or spending authority.
    /// A surviving claim keeps it visible even after the parent disappears.
    pub(crate) fn device_free_floor(&self, key: Option<&str>, local: &LocalPhysicalState) -> u64 {
        self.peers
            .iter()
            .filter(|p| device_keys_share_pool(key, p.device_key.as_deref()))
            .map(|p| &p.state)
            .chain(std::iter::once(local))
            .map(|state| {
                state
                    .issued_grants
                    .iter()
                    .filter_map(|g| g.device_set.map(|set| set.free_floor))
                    .fold(state.claim_free_floor, u64::max)
            })
            .max()
            .unwrap_or(0)
    }

    /// Returns total quarantine bytes across all owners (including crashed processes) for `pool`.
    pub(crate) fn quarantine_total_for_pool(
        &self,
        self_device_key: Option<&str>,
        pool: CrossProcessPool,
    ) -> u64 {
        self.quarantines
            .iter()
            .map(|q| pool.quarantine_bytes(q, self_device_key))
            .fold(0u64, u64::saturating_add)
    }

    /// Returns already-backed bytes (`healthy_backed` + surviving `quarantines`, excluding unbacked
    /// `outstanding_credits`) deduplicated across parent-worker grant pairs so newly created
    /// `ResourceLedger` instances do not double-count peers against startup OS/driver probes.
    pub(crate) fn initial_backed_for_reconcile(
        &self,
        self_device_key: Option<&str>,
        pool: CrossProcessPool,
    ) -> u64 {
        let mut grants: BTreeMap<(u64, u64), u64> = BTreeMap::new();
        let mut children: BTreeMap<(u64, u64), u64> = BTreeMap::new();
        let mut ungranted_sum = 0u64;

        for peer in &self.peers {
            let own = pool.state_commitment(
                &peer.state,
                peer.device_key.as_deref(),
                self_device_key,
                false,
            );
            let mut remaining = own;
            for g in &peer.state.issued_grants {
                let (_, req_backed) =
                    pool.grant_budgets(g, peer.device_key.as_deref(), self_device_key);
                let backed = req_backed.min(remaining);
                remaining -= backed;
                grants.insert((peer.instance_id, g.grant_id), backed);
            }
            if let Some(claim) = peer.state.claim_grant {
                let entry = children.entry(claim).or_insert(0);
                *entry = entry.saturating_add(own);
            } else {
                ungranted_sum = ungranted_sum.saturating_add(remaining);
            }
        }
        for (claim, sum) in children {
            if grants.contains_key(&claim) {
                let entry = grants.get_mut(&claim).expect("checked");
                *entry = (*entry).max(sum);
            } else {
                ungranted_sum = ungranted_sum.saturating_add(sum);
            }
        }
        let grant_sum: u64 = grants.values().copied().fold(0u64, u64::saturating_add);
        ungranted_sum
            .saturating_add(grant_sum)
            .saturating_add(self.quarantine_total_for_pool(self_device_key, pool))
    }

    /// Returns total live commitments (backed + credits) claimed by child peers against
    /// `(parent_instance_id, grant_id)` on `pool`.
    pub(crate) fn children_sum_for_grant(
        &self,
        parent_instance_id: u64,
        grant_id: u64,
        self_device_key: Option<&str>,
        pool: CrossProcessPool,
    ) -> u64 {
        self.peers
            .iter()
            .filter(|peer| peer.state.claim_grant == Some((parent_instance_id, grant_id)))
            .map(|peer| {
                pool.state_commitment(
                    &peer.state,
                    peer.device_key.as_deref(),
                    self_device_key,
                    true,
                )
            })
            .fold(0u64, u64::saturating_add)
    }

    /// Computes aggregate committed physical bytes and remaining headroom for `self` on `pool`,
    /// deduplicating parent-to-child worker grants, enforcing strict ceilings, and conserving
    /// owner-independent quarantines.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn headroom_for_self(
        &self,
        self_instance_id: u64,
        self_device_key: Option<&str>,
        self_state: &LocalPhysicalState,
        self_claim_grant: Option<&WorkerGrantSpec>,
        pool: CrossProcessPool,
        pool_capacity: u64,
        local_static_reserve: u64,
        local_external_usage: u64,
    ) -> u64 {
        let mut grants: BTreeMap<(u64, u64), (u64, bool, u64)> = BTreeMap::new();
        let mut children: BTreeMap<(u64, u64), u64> = BTreeMap::new();
        let mut ungranted_list: Vec<(Option<(u64, u64)>, u64)> =
            Vec::with_capacity(self.peers.len() + 1);

        let mut ingest = |inst_id: u64, dev_key: Option<&str>, state: &LocalPhysicalState| {
            let own = pool.state_commitment(state, dev_key, self_device_key, true);
            let mut remaining = own;
            for g in &state.issued_grants {
                let (auth, req_backed) = pool.grant_budgets(g, dev_key, self_device_key);
                let backed = req_backed.min(remaining);
                remaining -= backed;
                grants.insert((inst_id, g.grant_id), (backed, g.strict_ceiling, auth));
            }
            if let Some(claim) = state.claim_grant {
                let entry = children.entry(claim).or_insert(0);
                *entry = entry.saturating_add(own);
                // If this child also issued sub-grants, count remaining beyond self own=0 -> none,
                // OR if orphaned later we recover `own`. Keep `(Some(claim), own)` in list for
                // orphan detection cleanly.
                ungranted_list.push((Some(claim), own));
            } else {
                ungranted_list.push((None, remaining));
            }
        };

        ingest(self_instance_id, self_device_key, self_state);
        for peer in &self.peers {
            if peer.instance_id == self_instance_id {
                continue;
            }
            ingest(peer.instance_id, peer.device_key.as_deref(), &peer.state);
        }

        let mut standalone_or_orphan = 0u64;
        for (claim, val) in ungranted_list {
            match claim {
                None => standalone_or_orphan = standalone_or_orphan.saturating_add(val),
                Some(key) if !grants.contains_key(&key) => {
                    standalone_or_orphan = standalone_or_orphan.saturating_add(val);
                }
                Some(_) => {}
            }
        }

        let mut grants_total = 0u64;
        for (key, (p_backed, _, _)) in &grants {
            let child_sum = children.get(key).copied().unwrap_or(0);
            grants_total = grants_total.saturating_add((*p_backed).max(child_sum));
        }

        let quar_total = self.quarantine_total_for_pool(self_device_key, pool);
        let total_used = standalone_or_orphan
            .saturating_add(grants_total)
            .saturating_add(quar_total)
            .saturating_add(local_static_reserve)
            .saturating_add(local_external_usage);

        let Some(claim_spec) = self_claim_grant else {
            return pool_capacity.saturating_sub(total_used);
        };
        let self_quar: u64 = self
            .quarantines
            .iter()
            .filter(|q| q.instance_id == self_instance_id)
            .map(|q| pool.quarantine_bytes(q, self_device_key))
            .fold(0u64, u64::saturating_add);
        let claim_key = (claim_spec.parent_instance_id, claim_spec.grant_id);
        if let Some(&(p_backed, live_strict, live_auth)) = grants.get(&claim_key) {
            let child_sum = children.get(&claim_key).copied().unwrap_or(0);
            let group_contrib = p_backed.max(child_sum);
            let other_excl_group = total_used.saturating_sub(group_contrib);
            let pool_ceiling_for_group = pool_capacity.saturating_sub(other_excl_group);
            let max_children = if live_strict {
                pool_ceiling_for_group.min(live_auth.saturating_sub(self_quar))
            } else {
                pool_ceiling_for_group
            };
            return max_children.saturating_sub(child_sum);
        }

        // Parent is gone (orphaned child): remain bounded cleanly by both physical capacity and
        // the strict worker ceiling carried from startup.
        let self_own = pool.state_commitment(self_state, self_device_key, self_device_key, true);
        let other_excl_self = total_used.saturating_sub(self_own);
        let pool_ceiling_for_self = pool_capacity.saturating_sub(other_excl_self);
        let max_self = if claim_spec.strict_ceiling {
            pool_ceiling_for_self.min(
                pool.worker_grant_authorized(claim_spec, self_device_key)
                    .saturating_sub(self_quar),
            )
        } else {
            pool_ceiling_for_self
        };
        max_self.saturating_sub(self_own)
    }
}

/// Exclusive lock guard synchronizing both threads within the same process (`_dir_guard`) and
/// separate `fifisrv` processes (`_flock`). Field drop order releases OS `flock` before the
/// intra-process mutex.
pub(crate) struct BridgeLockGuard<'a> {
    _flock: std::fs::File,
    _dir_guard: MutexGuard<'a, ()>,
}

/// Live cross-process coordination bridge connecting a `ResourceLedger` instance to the shared
/// `HostLedger` directory (`<pid>.phys.<instance_hex>.json` and `quar.<instance_hex>.<id>.json`).
#[derive(Debug)]
pub(crate) struct HostPhysicalBridge {
    directory: PathBuf,
    pid: u32,
    instance_id: u64,
    device_key: Option<String>,
    topology: CrossProcessTopologyKind,
    dir_mutex: Arc<Mutex<()>>,
}

#[cfg(test)]
std::thread_local! {
    pub(crate) static FAIL_PUBLICATION: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

impl HostPhysicalBridge {
    pub(crate) fn new(
        directory: PathBuf,
        pid: u32,
        device_key: Option<String>,
        topology: CrossProcessTopologyKind,
    ) -> Self {
        let dir_mutex = dir_mutex_for(&directory);
        Self {
            directory,
            pid,
            instance_id: allocate_instance_id(),
            device_key,
            topology,
            dir_mutex,
        }
    }

    #[inline]
    pub(crate) fn directory(&self) -> &Path {
        &self.directory
    }

    #[inline]
    pub(crate) fn pid(&self) -> u32 {
        self.pid
    }

    #[inline]
    pub(crate) const fn instance_id(&self) -> u64 {
        self.instance_id
    }

    #[inline]
    pub(crate) fn device_key(&self) -> Option<&str> {
        self.device_key.as_deref()
    }

    fn record_path(&self) -> PathBuf {
        self.directory
            .join(format!("{}.phys.{:016x}.json", self.pid, self.instance_id))
    }

    fn quarantine_path(&self, handle_id: u64) -> PathBuf {
        quarantine_file_of(&self.directory, self.instance_id, handle_id)
    }

    /// Acquires the intra-process mutex followed by the OS advisory `flock` on `.lock`.
    pub(crate) fn lock_exclusive(&self) -> Result<BridgeLockGuard<'_>, crate::EngError> {
        let dir_guard = self.dir_mutex.lock().unwrap_or_else(|e| e.into_inner());
        let flock = HostLedger::new(self.directory.clone(), self.pid).try_lock()?;
        Ok(BridgeLockGuard {
            _flock: flock,
            _dir_guard: dir_guard,
        })
    }

    /// Scans peer `<pid>.phys.*.json` files (reaping dead PIDs) and all surviving `quar.*.json`
    /// files under exclusive lock.
    pub(crate) fn snapshot_peers_locked(
        &self,
        _lock: &BridgeLockGuard<'_>,
    ) -> Result<CrossProcessSnapshot, crate::EngError> {
        scan_cross_process_dir_locked(&self.directory, self.pid, Some(self.instance_id))
    }

    /// Atomically publishes this instance's current [`LocalPhysicalState`].
    pub(crate) fn publish_state_locked(
        &self,
        _lock: &BridgeLockGuard<'_>,
        state: &LocalPhysicalState,
    ) -> Result<(), crate::EngError> {
        #[cfg(test)]
        if FAIL_PUBLICATION.with(|n| n.replace(n.get().saturating_sub(1)) == 1) {
            return Err(crate::EngError::MemoryPlan(
                "injected publication failure".into(),
            ));
        }
        let record = PeerPhysicalRecord {
            pid: self.pid,
            instance_id: self.instance_id,
            device_key: self.device_key.clone(),
            topology: self.topology,
            state: state.clone(),
        };
        let bytes = serde_json::to_vec(&record).map_err(|err| {
            crate::EngError::MemoryPlan(format!(
                "host ledger: failed to serialize physical commitment record: {err}"
            ))
        })?;
        atomic_write_file(&self.directory, &self.record_path(), self.pid, &bytes)
    }

    pub(crate) fn remove_claim_locked(&self, _lock: &BridgeLockGuard<'_>) -> std::io::Result<()> {
        std::fs::remove_file(self.record_path())
    }

    /// Atomically persists an owner-independent quarantine file (`quar.<instance>.<handle>.json`).
    pub(crate) fn write_quarantine_locked(
        &self,
        _lock: &BridgeLockGuard<'_>,
        record: &CrossProcessQuarantineRecord,
    ) -> Result<(), crate::EngError> {
        let bytes = serde_json::to_vec(record).map_err(|err| {
            crate::EngError::MemoryPlan(format!(
                "host ledger: failed to serialize quarantine record: {err}"
            ))
        })?;
        atomic_write_file(
            &self.directory,
            &self.quarantine_path(record.handle_id),
            self.pid,
            &bytes,
        )
    }

    /// Checks and removes a quarantine record ONLY for a present entry with matching
    /// expected bytes.
    pub(crate) fn confirm_remove_quarantine_locked(
        &self,
        _lock: &BridgeLockGuard<'_>,
        handle_id: u64,
        expected_bytes: u64,
    ) -> Result<u64, crate::EngError> {
        confirm_remove_quarantine_file(&self.directory, self.instance_id, handle_id, expected_bytes)
    }
}

impl Drop for HostPhysicalBridge {
    fn drop(&mut self) {
        if let Ok(_lock) = self.lock_exclusive() {
            let _ = std::fs::remove_file(self.record_path());
        } else {
            let _ = std::fs::remove_file(self.record_path());
        }
    }
}

fn quarantine_file_of(directory: &Path, instance_id: u64, handle_id: u64) -> PathBuf {
    directory.join(format!(
        "{QUARANTINE_PREFIX}{instance_id:016x}.{handle_id}.json"
    ))
}

fn atomic_write_file(
    directory: &Path,
    dest: &Path,
    pid: u32,
    bytes: &[u8],
) -> Result<(), crate::EngError> {
    std::fs::create_dir_all(directory).map_err(|err| {
        crate::EngError::MemoryPlan(format!(
            "host ledger: failed to create directory {}: {err}",
            directory.display()
        ))
    })?;
    let tmp = directory.join(format!(
        ".{pid}.{}.phys.tmp",
        TEMPORARY.fetch_add(1, Ordering::Relaxed)
    ));
    let written = std::fs::write(&tmp, bytes).and_then(|()| std::fs::rename(&tmp, dest));
    if let Err(err) = written {
        let _ = std::fs::remove_file(&tmp);
        return Err(crate::EngError::MemoryPlan(format!(
            "host ledger: failed atomic write to {}: {err}",
            dest.display()
        )));
    }
    Ok(())
}

fn scan_cross_process_dir_locked(
    directory: &Path,
    reader_pid: u32,
    exclude_instance_id: Option<u64>,
) -> Result<CrossProcessSnapshot, crate::EngError> {
    let entries = match std::fs::read_dir(directory) {
        Ok(entries) => entries,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            return Ok(CrossProcessSnapshot::default());
        }
        Err(err) => {
            return Err(crate::EngError::MemoryPlan(format!(
                "host ledger: failed to read directory {}: {err}",
                directory.display()
            )));
        }
    };
    let mut snap = CrossProcessSnapshot::default();
    for entry_res in entries {
        let entry = entry_res.map_err(|err| {
            crate::EngError::MemoryPlan(format!(
                "host ledger: failed to iterate directory {}: {err}",
                directory.display()
            ))
        })?;
        let path = entry.path();
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if name.ends_with(".tmp") || name == LOCK_FILE {
            continue;
        }
        if name.starts_with(QUARANTINE_PREFIX) && name.ends_with(".json") {
            match std::fs::read(&path) {
                Ok(raw) => {
                    let rec: CrossProcessQuarantineRecord =
                        serde_json::from_slice(&raw).map_err(|err| {
                            crate::EngError::MemoryPlan(format!(
                                "host ledger: corrupted quarantine record {}: {err}",
                                path.display()
                            ))
                        })?;
                    snap.quarantines.push(rec);
                }
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => continue,
                Err(err) => {
                    return Err(crate::EngError::MemoryPlan(format!(
                        "host ledger: failed to read quarantine record {}: {err}",
                        path.display()
                    )));
                }
            }
            continue;
        }
        if let Some((pid_str, suffix)) = name.split_once(".phys.")
            && let Some(hex_str) = suffix.strip_suffix(".json")
            && let (Ok(pid), Ok(inst_id)) =
                (pid_str.parse::<u32>(), u64::from_str_radix(hex_str, 16))
        {
            if !process_alive(pid) {
                if std::fs::remove_file(&path).is_ok() {
                    eprintln!(
                        "host ledger: pid {reader_pid} reaped stale physical commitment record of \
                         dead pid {pid} (instance={inst_id:016x})"
                    );
                }
                continue;
            }
            if exclude_instance_id == Some(inst_id) {
                continue;
            }
            match std::fs::read(&path) {
                Ok(raw) => {
                    let rec: PeerPhysicalRecord = serde_json::from_slice(&raw).map_err(|err| {
                        crate::EngError::MemoryPlan(format!(
                            "host ledger: corrupted physical record {}: {err}",
                            path.display()
                        ))
                    })?;
                    snap.peers.push(rec);
                }
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => continue,
                Err(err) => {
                    return Err(crate::EngError::MemoryPlan(format!(
                        "host ledger: failed to read physical record {}: {err}",
                        path.display()
                    )));
                }
            }
        }
    }
    Ok(snap)
}

fn confirm_remove_quarantine_file(
    directory: &Path,
    instance_id: u64,
    handle_id: u64,
    expected_bytes: u64,
) -> Result<u64, crate::EngError> {
    let path = quarantine_file_of(directory, instance_id, handle_id);
    let raw = match std::fs::read(&path) {
        Ok(raw) => raw,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            return Err(crate::EngError::BadRequest(format!(
                "cross-process quarantine handle {instance_id:016x}:{handle_id} is unknown or already released"
            )));
        }
        Err(err) => {
            return Err(crate::EngError::MemoryPlan(format!(
                "host ledger: failed to read quarantine file {}: {err}",
                path.display()
            )));
        }
    };
    let rec: CrossProcessQuarantineRecord = serde_json::from_slice(&raw).map_err(|err| {
        crate::EngError::MemoryPlan(format!(
            "host ledger: corrupted quarantine file {}: {err}",
            path.display()
        ))
    })?;
    if rec.bytes != expected_bytes {
        return Err(crate::EngError::BadRequest(format!(
            "cross-process quarantine handle {instance_id:016x}:{handle_id} size mismatch: expected {} bytes, got {expected_bytes}",
            rec.bytes
        )));
    }
    match std::fs::remove_file(&path) {
        Ok(()) => Ok(rec.bytes),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            Err(crate::EngError::BadRequest(format!(
                "cross-process quarantine handle {instance_id:016x}:{handle_id} was already released"
            )))
        }
        Err(err) => Err(crate::EngError::MemoryPlan(format!(
            "host ledger: failed to remove quarantine file {}: {err}",
            path.display()
        ))),
    }
}

/// The ledger of one process: the directory every fifisrv process of the user shares, and
/// this process's pid, which names its own file.
#[derive(Debug, Clone)]
pub(crate) struct HostLedger {
    directory: PathBuf,
    pid: u32,
}

/// Unique identity of one active load window inside this process.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct LoadWindowId(u64);

/// One active load's commitment inside the process-wide authoritative [`HostLedger`] registry.
#[derive(Clone, Debug)]
struct WindowEntry {
    ledger: HostLedger,
    need: u64,
    device: u64,
    /// Bytes reported materialized of this window's need (`#[cfg(test)]` only).
    #[cfg(test)]
    materialized: u64,
}

impl WindowEntry {
    fn outstanding(&self) -> u64 {
        let total = self.need.saturating_add(self.device);
        #[cfg(test)]
        let total = total.saturating_sub(self.materialized.min(self.need));
        total
    }
}

#[derive(Default)]
struct ThreadWindow {
    /// Window currently owned by this thread (not yet closed or handed off).
    active: Option<LoadWindowId>,
    /// Most recent window opened by this thread and handed off to a spawned engine thread. This
    /// lets [`HostLedger::window_open`] on the starter thread reflect whether its handed-off load
    /// is still active.
    handed_off: Option<LoadWindowId>,
}

thread_local! {
    static THREAD_WINDOW: RefCell<ThreadWindow> = RefCell::new(ThreadWindow::default());
    #[cfg(test)]
    static TEST_LEDGER_OVERRIDE: RefCell<Option<Arc<HostLedger>>> = const { RefCell::new(None) };
    #[cfg(test)]
    static TEST_FAIL_STAGE_PUBLISH: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

static LEDGER: OnceLock<Option<Arc<HostLedger>>> = OnceLock::new();
static NEXT_WINDOW_ID: AtomicU64 = AtomicU64::new(1);
/// Authoritative per-load window registry for this process. Combined with filesystem coordination,
/// the lock order is strictly `dir_mutex -> flock -> WINDOWS`.
static WINDOWS: LazyLock<Mutex<BTreeMap<LoadWindowId, WindowEntry>>> =
    LazyLock::new(|| Mutex::new(BTreeMap::new()));
static TEMPORARY: AtomicU64 = AtomicU64::new(0);
#[cfg(test)]
pub(crate) static TEST_LOCK: Mutex<()> = Mutex::new(());

/// RAII guard for a load window opened by [`HostLedger::begin_load`].
///
/// For a starter that spawns an engine thread calling
/// [`HostLedger::take_window_for_engine_thread`], ownership moves into the resulting
/// [`EngineWindowToken`]. Dropping this guard then leaves the engine thread's window open.
/// Otherwise (synchronous load, early error, or unwind), dropping this guard releases only this
/// load's commitment.
#[must_use = "dropping LoadWindowGuard immediately closes the load window"]
pub(crate) struct LoadWindowGuard {
    id: Option<LoadWindowId>,
    prev_active: Option<LoadWindowId>,
    /// `LoadWindowGuard` binds to the starter thread's `THREAD_WINDOW`. Moving it across
    /// threads is forbidden at compile time. Transfer to an engine thread goes exclusively
    /// through [`EngineWindowToken`].
    _not_send: std::marker::PhantomData<*const ()>,
}

impl Drop for LoadWindowGuard {
    fn drop(&mut self) {
        let Some(id) = self.id.take() else {
            return;
        };
        let still_owned = THREAD_WINDOW.with(|cell| {
            let mut slot = cell.borrow_mut();
            if slot.active == Some(id) {
                slot.active = self.prev_active;
                true
            } else {
                if slot.active.is_none() {
                    slot.active = self.prev_active;
                }
                false
            }
        });
        if still_owned {
            HostLedger::close_window_by_id(id, "the starter's load call returned");
        }
    }
}

/// Transferable ownership token for a load window handed from a starter thread to its spawned
/// engine thread via [`HostLedger::take_window_for_engine_thread`].
///
/// Moving this token into the spawned thread guarantees:
/// - Unrelated `spawn_engine` callers without an active window receive `None` and never disturb any
///   other load's window.
/// - On a failed thread spawn, dropping the token releases only its own window.
/// - After the engine thread finishes, fails, cancels, or unwinds, dropping the token releases only
///   its own window. It preserves any concurrent sibling load's promise.
pub(crate) struct EngineWindowToken {
    id: Option<LoadWindowId>,
}

impl EngineWindowToken {
    /// Runs `make` with this load window bound to the current (engine) thread. It releases only
    /// this window after `make` returns or unwinds.
    pub(crate) fn run_with<T>(token: Option<Self>, make: impl FnOnce() -> T) -> T {
        struct Scope {
            token: Option<EngineWindowToken>,
            prev_active: Option<LoadWindowId>,
        }
        impl Drop for Scope {
            fn drop(&mut self) {
                if self.token.is_some() {
                    THREAD_WINDOW.with(|cell| {
                        cell.borrow_mut().active = self.prev_active;
                    });
                }
                drop(self.token.take());
            }
        }
        let prev_active = token.as_ref().and_then(|tok| {
            tok.id.map(|id| {
                THREAD_WINDOW.with(|cell| {
                    let mut slot = cell.borrow_mut();
                    let prev = slot.active;
                    slot.active = Some(id);
                    prev
                })
            })
        });
        let _scope = Scope {
            token,
            prev_active: prev_active.flatten(),
        };
        make()
    }
}

impl Drop for EngineWindowToken {
    fn drop(&mut self) {
        if let Some(id) = self.id.take() {
            HostLedger::close_window_by_id(
                id,
                "the engine thread's load ended, on return or on unwind",
            );
        }
    }
}

fn current_active_window_id() -> Option<LoadWindowId> {
    THREAD_WINDOW.with(|cell| cell.borrow().active)
}

fn aggregate_other_outstanding(
    windows: &BTreeMap<LoadWindowId, WindowEntry>,
    exclude: LoadWindowId,
    directory: &Path,
    pid: u32,
) -> (usize, u64) {
    let mut count = 0usize;
    let mut total = 0u64;
    for (&id, entry) in windows {
        if id != exclude && entry.ledger.directory == directory && entry.ledger.pid == pid {
            count += 1;
            total = total.saturating_add(entry.outstanding());
        }
    }
    (count, total)
}

impl HostLedger {
    fn new(directory: PathBuf, pid: u32) -> Self {
        Self { directory, pid }
    }

    /// Decodes an optional worker budget grant from [`HOST_LEDGER_WORKER_GRANT_ENV`].
    /// Fails closed on malformed JSON or invalid grant identity.
    pub(crate) fn worker_grant_from_env() -> Result<Option<WorkerGrantSpec>, crate::EngError> {
        Self::worker_grant_raw()?
            .as_deref()
            .map(decode_worker_grant_env)
            .transpose()
    }

    pub(crate) fn worker_grant_raw() -> Result<Option<String>, crate::EngError> {
        let raw = match std::env::var(HOST_LEDGER_WORKER_GRANT_ENV) {
            Ok(val) => val,
            Err(std::env::VarError::NotPresent) => return Ok(None),
            Err(err) => {
                return Err(crate::EngError::BadRequest(format!(
                    "{HOST_LEDGER_WORKER_GRANT_ENV} is unreadable: {err}"
                )));
            }
        };
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Ok(None);
        }
        Ok(Some(raw))
    }

    /// Reads all active owner-independent cross-process quarantine records in `directory`
    /// (preserving crashed-process handles until confirmation of physical release).
    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "cross-process quarantine inspection API exercised in recovery tests"
        )
    )]
    pub(crate) fn list_cross_process_quarantined(
        directory: &Path,
    ) -> Result<Vec<CrossProcessQuarantineRecord>, crate::EngError> {
        if !directory.exists() {
            return Ok(Vec::new());
        }
        let mutex = dir_mutex_for(directory);
        let _dir_guard = mutex.lock().unwrap_or_else(|e| e.into_inner());
        let ledger = Self::new(directory.to_path_buf(), std::process::id());
        let _flock = ledger.try_lock()?;
        Ok(scan_cross_process_dir_locked(directory, ledger.pid, None)?.quarantines)
    }

    /// Releases a previously persisted cross-process quarantine record by
    /// `(instance_id, handle_id)` after positive confirmation of physical hardware release. Works
    /// even after the original process exited, and refuses unknown/double-release requests
    /// without underflow.
    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "cross-process quarantine release recovery API exercised in recovery tests"
        )
    )]
    pub(crate) fn confirm_cross_process_quarantined_release(
        directory: &Path,
        instance_id: u64,
        handle_id: u64,
        expected_bytes: u64,
    ) -> Result<u64, crate::EngError> {
        let mutex = dir_mutex_for(directory);
        let _dir_guard = mutex.lock().unwrap_or_else(|e| e.into_inner());
        let ledger = Self::new(directory.to_path_buf(), std::process::id());
        let _flock = ledger.try_lock()?;
        confirm_remove_quarantine_file(directory, instance_id, handle_id, expected_bytes)
    }

    #[cfg(test)]
    pub(crate) fn reap_stale_in_dir(
        directory: &Path,
    ) -> Result<CrossProcessSnapshot, crate::EngError> {
        let mutex = dir_mutex_for(directory);
        let _dir_guard = mutex.lock().unwrap_or_else(|e| e.into_inner());
        let ledger = Self::new(directory.to_path_buf(), std::process::id());
        let _flock = ledger.try_lock()?;
        scan_cross_process_dir_locked(directory, ledger.pid, None)
    }

    /// `FIFI_HOST_LEDGER` as the operator set it: `None` for an unset or unrecognized value.
    pub(crate) fn env_override() -> Option<bool> {
        crate::env_switch::parse_bool_word_yes_no(&std::env::var(HOST_LEDGER_VAR).ok()?)
    }

    /// Off until the two-load race is qualified on a device host.
    pub(crate) fn qualified_default() -> bool {
        false
    }

    /// Whether the ledger is on for this process.
    pub(crate) fn enabled() -> bool {
        Self::env_override().unwrap_or_else(Self::qualified_default)
    }

    /// The directory every fifisrv process of the user shares.
    pub(crate) fn shared_directory() -> PathBuf {
        std::env::var_os("XDG_RUNTIME_DIR")
            .map(PathBuf::from)
            .filter(|directory| directory.is_absolute())
            .unwrap_or_else(std::env::temp_dir)
            .join("enginesrv-host-ledger")
    }

    /// This process's ledger with the switch on, resolved once per process.
    pub(crate) fn here() -> Option<Arc<HostLedger>> {
        #[cfg(test)]
        if let Some(ledger) = TEST_LEDGER_OVERRIDE.with(|cell| cell.borrow().clone()) {
            return Some(ledger);
        }
        LEDGER
            .get_or_init(|| {
                Self::enabled().then(|| {
                    Arc::new(HostLedger::new(
                        Self::shared_directory(),
                        std::process::id(),
                    ))
                })
            })
            .clone()
    }

    /// Runs `f` on the current test thread with an enabled, isolated `HostLedger` backed by
    /// `directory`. Always restores the previous thread-local override, even on unwind.
    #[cfg(test)]
    pub(crate) fn with_test_ledger<T>(directory: &Path, f: impl FnOnce() -> T) -> T {
        struct Guard(Option<Arc<HostLedger>>);
        impl Drop for Guard {
            fn drop(&mut self) {
                TEST_LEDGER_OVERRIDE.with(|cell| {
                    *cell.borrow_mut() = self.0.take();
                });
            }
        }
        let ledger = Arc::new(HostLedger::new(directory.to_path_buf(), std::process::id()));
        let prev = TEST_LEDGER_OVERRIDE.with(|cell| cell.borrow_mut().replace(ledger));
        let _guard = Guard(prev);
        f()
    }

    /// Runs `f` on the current test thread with forced stage-publication failure enabled. This
    /// exercises fail-closed rollback paths deterministically, even as root.
    #[cfg(test)]
    pub(crate) fn with_test_stage_publish_failure<T>(f: impl FnOnce() -> T) -> T {
        struct Guard(bool);
        impl Drop for Guard {
            fn drop(&mut self) {
                TEST_FAIL_STAGE_PUBLISH.with(|cell| cell.set(self.0));
            }
        }
        let prev = TEST_FAIL_STAGE_PUBLISH.with(|cell| {
            let old = cell.get();
            cell.set(true);
            old
        });
        let _guard = Guard(prev);
        f()
    }

    /// Directly toggles the thread-local stage-publication failure seam (used to inject failure
    /// mid-transition, e.g. on `StagedHostTransition::update` after `enter` succeeded).
    #[cfg(test)]
    pub(crate) fn set_test_stage_publish_failure(fail: bool) {
        TEST_FAIL_STAGE_PUBLISH.with(|cell| cell.set(fail));
    }

    /// Whether the process-wide host ledger is enabled.
    pub(crate) fn is_active() -> bool {
        Self::here().is_some()
    }

    /// Whether the current thread's load window (active or handed off to its spawned engine
    /// thread) is still open.
    pub(crate) fn window_open() -> bool {
        let candidate = THREAD_WINDOW.with(|cell| {
            let slot = cell.borrow();
            slot.active.or(slot.handed_off)
        });
        let Some(id) = candidate else {
            return false;
        };
        let open = WINDOWS
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
            .contains_key(&id);
        if !open {
            THREAD_WINDOW.with(|cell| {
                let mut slot = cell.borrow_mut();
                if slot.handed_off == Some(id) {
                    slot.handed_off = None;
                }
            });
        }
        open
    }

    /// The bytes the other live processes promised. This sums the figures of every other file with
    /// a live pid, plus live staged reservations not yet transferred into a load promise. A dead
    /// pid's file is removed. Fails closed on ledger I/O errors (other than a missing ledger
    /// directory before first publication).
    #[cfg_attr(
        not(any(test, target_os = "linux")),
        allow(dead_code, reason = "the Linux host facts read the ledger")
    )]
    pub(crate) fn try_others_promised_bytes() -> Result<u64, crate::EngError> {
        Self::try_others_promised_bytes_excluding(None)
    }

    /// Same as [`Self::try_others_promised_bytes`], plus excluding an explicit per-transition stage
    /// key held by the current caller (alongside any process-wide `FIFI_HOST_LEDGER_STAGE_KEY`).
    /// So a transactional transition does not double-count its own staged peak while still charging
    /// every other live promise and stage entry.
    #[cfg_attr(
        not(any(test, target_os = "linux")),
        allow(dead_code, reason = "the Linux host facts read the ledger")
    )]
    pub(crate) fn try_others_promised_bytes_excluding(
        extra_exclude_stage_key: Option<&str>,
    ) -> Result<u64, crate::EngError> {
        let current_stage = std::env::var(HOST_LEDGER_STAGE_KEY_ENV).ok();
        match Self::here() {
            Some(ledger) => {
                let mut exclude: Vec<&str> = Vec::with_capacity(2);
                if let Some(env_key) = current_stage.as_deref() {
                    exclude.push(env_key);
                }
                if let Some(extra) = extra_exclude_stage_key {
                    exclude.push(extra);
                }
                ledger.try_others_promised_excluding_keys(&exclude)
            }
            None => Ok(0),
        }
    }

    /// Best-effort wrapper around [`Self::try_others_promised_bytes`] for infallible diagnostics.
    pub(crate) fn others_promised_bytes() -> u64 {
        Self::try_others_promised_bytes().unwrap_or(0)
    }

    /// Publishes a staged memory promise for `key` owned by this process until withdrawn via
    /// [`HostLedger::unstage`] or atomically superseded by a matching load promise.
    ///
    /// Returns `true` only after the lock and atomic file write succeed.
    pub(crate) fn try_stage(key: &str, bytes: u64) -> bool {
        if bytes == 0 {
            return false;
        }
        match Self::here() {
            Some(ledger) => ledger.try_record_stage(key, bytes),
            None => false,
        }
    }

    /// Fail-closed variant of [`Self::try_stage`] for transactional transitions. Returns
    /// `Ok(false)` for a disabled host ledger or `bytes == 0`. Returns `Ok(true)` after the lock
    /// and atomic stage publication succeed. Returns `Err(EngError::MemoryPlan)` for an enabled
    /// host ledger with failed stage publication.
    #[cfg_attr(
        not(any(test, feature = "native-cuda")),
        allow(
            dead_code,
            reason = "used by transactional host staging buffer transitions"
        )
    )]
    pub(crate) fn try_stage_strict(key: &str, bytes: u64) -> Result<bool, crate::EngError> {
        if bytes == 0 {
            return Ok(false);
        }
        match Self::here() {
            Some(ledger) => {
                ledger.try_record_stage_checked(key, bytes)?;
                Ok(true)
            }
            None => Ok(false),
        }
    }

    /// Withdraws a previously published staged reservation for `key` held by this process.
    pub(crate) fn unstage(key: &str) {
        if let Some(ledger) = Self::here() {
            ledger.clear_stage(key);
        }
    }

    /// Opens a per-load window bound to the current thread and returns an RAII guard. The guard
    /// releases only this load's commitment on drop. An ownership transfer to a spawned engine
    /// thread via [`HostLedger::take_window_for_engine_thread`] prevents that release.
    pub(crate) fn begin_load() -> LoadWindowGuard {
        match Self::here() {
            Some(ledger) => ledger.open_window_guard(),
            None => LoadWindowGuard {
                id: None,
                prev_active: None,
                _not_send: std::marker::PhantomData,
            },
        }
    }

    /// Closes the load window currently owned by this thread and withdraws only its commitment.
    /// A window already transferred to a spawned engine thread via
    /// [`HostLedger::take_window_for_engine_thread`] is not affected.
    #[cfg(test)]
    pub(crate) fn end_load() {
        let id = THREAD_WINDOW.with(|cell| cell.borrow_mut().active.take());
        if let Some(id) = id {
            Self::close_window_by_id(id, "the starter's load call returned");
        }
    }

    /// Transfers the current thread's active load window into an [`EngineWindowToken`] to be moved
    /// into a spawned engine thread. Returns `None` for a thread without an open load window,
    /// leaving every other thread's or engine's window untouched.
    pub(crate) fn take_window_for_engine_thread() -> Option<EngineWindowToken> {
        THREAD_WINDOW.with(|cell| {
            let mut slot = cell.borrow_mut();
            let id = slot.active.take()?;
            slot.handed_off = Some(id);
            Some(EngineWindowToken { id: Some(id) })
        })
    }

    /// Releases only `id` from the process window registry. Under the authoritative
    /// `dir_mutex -> flock -> WINDOWS` lock order, it republishes the pid's promise file,
    /// or removes it with no windows left.
    fn close_window_by_id(id: LoadWindowId, reason: &str) {
        let ledger = {
            let windows = WINDOWS.lock().unwrap_or_else(|poison| poison.into_inner());
            windows.get(&id).map(|entry| entry.ledger.clone())
        };
        let Some(ledger) = ledger else {
            return;
        };
        let mutex = dir_mutex_for(&ledger.directory);
        let _dir_guard = mutex.lock().unwrap_or_else(|poison| poison.into_inner());
        let _flock = ledger.lock();
        let mut windows = WINDOWS.lock().unwrap_or_else(|poison| poison.into_inner());
        let Some(removed) = windows.remove(&id) else {
            return;
        };
        let (remaining_count, remaining_outstanding) = aggregate_other_outstanding(
            &windows,
            id,
            &removed.ledger.directory,
            removed.ledger.pid,
        );
        let need = removed.need;
        let device = removed.device;
        let released = if need == 0 && device == 0 {
            "closed its load window with no promise".to_string()
        } else {
            #[cfg(test)]
            let materialized = removed.materialized.min(need);
            #[cfg(not(test))]
            let materialized = 0;
            format!(
                "withdrew its promise of {need} bytes ({materialized} materialized, {device} on the device)"
            )
        };
        if remaining_count > 0 {
            if remaining_outstanding > 0 {
                let _ = removed
                    .ledger
                    .write_promise_file(remaining_outstanding, "concurrent load");
            } else {
                let _ = std::fs::remove_file(removed.ledger.file_of(removed.ledger.pid));
            }
            eprintln!(
                "host ledger: pid {} window {} {released}; {remaining_outstanding} bytes remain across {remaining_count} concurrent load(s) ({reason})",
                removed.ledger.pid, id.0
            );
        } else if std::fs::remove_file(removed.ledger.file_of(removed.ledger.pid)).is_ok() {
            eprintln!(
                "host ledger: pid {} {released} ({reason})",
                removed.ledger.pid
            );
        }
    }

    /// Records an admission that passed: only inside the window, and the window's largest
    /// figure stands as its need.
    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "production callers hand stage keys via promise_for"
        )
    )]
    fn promise(&self, required: u64, what: &str) {
        self.promise_for(None, required, what);
    }

    /// Records a load promise under the caller's admission lock and atomically removes any matching
    /// staged reservation for `stage_key` so staged-to-load transfers count each byte once.
    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "tests exercise promise transfer directly on HostLedger instances"
        )
    )]
    fn promise_for(&self, stage_key: Option<&str>, required: u64, what: &str) {
        let _ = self.try_promise_for(stage_key, required, what);
    }

    /// Fail-closed variant of [`Self::promise_for`]: publishes the updated aggregate figure to disk
    /// before advancing this window's `need`, returning `EngError::MemoryPlan` on write or rename
    /// failure.
    fn try_promise_for(
        &self,
        stage_key: Option<&str>,
        required: u64,
        what: &str,
    ) -> Result<(), crate::EngError> {
        let Some(id) = current_active_window_id() else {
            return Ok(());
        };
        let mut windows = WINDOWS.lock().unwrap_or_else(|poison| poison.into_inner());
        let Some(entry) = windows.get(&id) else {
            return Ok(());
        };
        let next_need = entry.need.max(required);
        let candidate_self = {
            let total = next_need.saturating_add(entry.device);
            #[cfg(test)]
            let total = total.saturating_sub(entry.materialized.min(entry.need));
            total
        };
        let (_, other_outstanding) =
            aggregate_other_outstanding(&windows, id, &self.directory, self.pid);
        self.write_promise_file(candidate_self.saturating_add(other_outstanding), what)?;
        if let Some(entry) = windows.get_mut(&id) {
            entry.need = next_need;
        }
        if let Some(key) = stage_key {
            self.clear_stage_digest_in_dir(&stage_key_digest(key));
        }
        Ok(())
    }

    /// Joins a device plan admitted on a unified-memory device to this process's promise.
    #[cfg(test)]
    fn device(&self, required: u64, what: &str) {
        let _ = self.try_device(required, what);
    }

    /// Fail-closed variant of [`Self::device`]: publishes the updated aggregate figure to disk
    /// before advancing this window's `device`.
    fn try_device(&self, required: u64, what: &str) -> Result<(), crate::EngError> {
        let Some(id) = current_active_window_id() else {
            return Ok(());
        };
        let mut windows = WINDOWS.lock().unwrap_or_else(|poison| poison.into_inner());
        let Some(entry) = windows.get(&id) else {
            return Ok(());
        };
        let next_device = entry.device.max(required);
        let candidate_self = {
            let total = entry.need.saturating_add(next_device);
            #[cfg(test)]
            let total = total.saturating_sub(entry.materialized.min(entry.need));
            total
        };
        let (_, other_outstanding) =
            aggregate_other_outstanding(&windows, id, &self.directory, self.pid);
        self.write_promise_file(candidate_self.saturating_add(other_outstanding), what)?;
        if let Some(entry) = windows.get_mut(&id) {
            entry.device = next_device;
        }
        Ok(())
    }

    /// Current thread's active window `need`, or 0 with no active window.
    #[cfg(test)]
    fn current_window_need() -> u64 {
        let Some(id) = current_active_window_id() else {
            return 0;
        };
        WINDOWS
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
            .get(&id)
            .map_or(0, |entry| entry.need)
    }

    /// The bytes the current thread's load window materialized of its need: what its allocations
    /// reported, capped at the need. Outside a window, this returns 0. A later check of the same
    /// need counts these bytes as taken already. Test builds only.
    #[cfg(test)]
    pub(crate) fn own_materialized_bytes() -> u64 {
        let Some(id) = current_active_window_id() else {
            return 0;
        };
        WINDOWS
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
            .get(&id)
            .map_or(0, |entry| entry.materialized.min(entry.need))
    }

    /// Reports the bytes an allocation of the current thread's open window has materialized.
    /// Nothing changes outside an active window on the current thread. Test builds only.
    #[cfg(test)]
    pub(crate) fn materialized(bytes: u64, what: &'static str) {
        let Some(id) = current_active_window_id() else {
            return;
        };
        let ledger = {
            let mut windows = WINDOWS.lock().unwrap_or_else(|poison| poison.into_inner());
            let Some(entry) = windows.get_mut(&id) else {
                return;
            };
            entry.materialized = entry.materialized.max(bytes);
            entry.ledger.clone()
        };
        let _ = ledger.try_admission_with(|| {
            let windows = WINDOWS.lock().unwrap_or_else(|poison| poison.into_inner());
            let Some(entry) = windows.get(&id) else {
                return Ok(());
            };
            let (_, other_outstanding) =
                aggregate_other_outstanding(&windows, id, &ledger.directory, ledger.pid);
            let _ = ledger
                .write_promise_file(entry.outstanding().saturating_add(other_outstanding), what);
            Ok(())
        });
    }

    /// Joins a device plan's bytes to the current thread's open window promise. On a unified-memory
    /// device the pool is one, so the next host admission of another process subtracts them. With
    /// an active ledger and open window, it fails closed on a promise-file publication failure.
    pub(crate) fn try_record_device(required: u64, what: &str) -> Result<(), crate::EngError> {
        if let Some(ledger) = Self::here()
            && current_active_window_id().is_some()
        {
            ledger.try_device(required, what)?;
        }
        Ok(())
    }

    fn write_promise_file(&self, outstanding: u64, what: &str) -> Result<(), crate::EngError> {
        std::fs::create_dir_all(&self.directory).map_err(|err| {
            crate::EngError::MemoryPlan(format!(
                "host ledger: failed to create promise directory {}: {err}",
                self.directory.display()
            ))
        })?;
        let temporary = self.directory.join(format!(
            "{}.{}.tmp",
            self.pid,
            TEMPORARY.fetch_add(1, Ordering::Relaxed)
        ));
        let written = std::fs::write(&temporary, format!("{outstanding} {what}\n"))
            .and_then(|()| std::fs::rename(&temporary, self.file_of(self.pid)));
        if let Err(err) = written {
            let _ = std::fs::remove_file(&temporary);
            return Err(crate::EngError::MemoryPlan(format!(
                "host ledger: failed to publish promise in {}: {err}",
                self.directory.display()
            )));
        }
        Ok(())
    }

    /// Records an admission that passed: only inside the window, and the window's largest figure
    /// stands as its need. Removes any staged entry for `FIFI_HOST_LEDGER_STAGE_KEY` under the
    /// enclosing admission lock. Fails closed on promise publication failure.
    pub(crate) fn try_record(required: u64, what: &str) -> Result<(), crate::EngError> {
        let stage_key = std::env::var(HOST_LEDGER_STAGE_KEY_ENV).ok();
        if let Some(ledger) = Self::here() {
            ledger.try_promise_for(stage_key.as_deref(), required, what)?;
        }
        Ok(())
    }

    fn file_of(&self, pid: u32) -> PathBuf {
        self.directory.join(pid.to_string())
    }

    fn stage_file_of(&self, pid: u32, digest: &str) -> PathBuf {
        self.directory.join(format!("{pid}.stage.{digest}"))
    }

    fn try_record_stage_checked(&self, key: &str, bytes: u64) -> Result<(), crate::EngError> {
        #[cfg(test)]
        if TEST_FAIL_STAGE_PUBLISH.with(std::cell::Cell::get) {
            return Err(crate::EngError::MemoryPlan(format!(
                "host ledger: injected stage publication failure for key {key}"
            )));
        }
        let _lock = self.try_lock()?;
        let digest = stage_key_digest(key);
        std::fs::create_dir_all(&self.directory).map_err(|err| {
            crate::EngError::MemoryPlan(format!(
                "host ledger: failed to create stage directory {}: {err}",
                self.directory.display()
            ))
        })?;
        let temporary = self.directory.join(format!(
            "{}.{}.tmp",
            self.pid,
            TEMPORARY.fetch_add(1, Ordering::Relaxed)
        ));
        let target = self.stage_file_of(self.pid, &digest);
        let written = std::fs::write(&temporary, format!("{bytes} staged\n"))
            .and_then(|()| std::fs::rename(&temporary, &target));
        if let Err(err) = written {
            let _ = std::fs::remove_file(&temporary);
            return Err(crate::EngError::MemoryPlan(format!(
                "host ledger: failed to publish stage {}: {err}",
                target.display()
            )));
        }
        Ok(())
    }

    fn try_record_stage(&self, key: &str, bytes: u64) -> bool {
        self.try_record_stage_checked(key, bytes).is_ok()
    }

    #[cfg(test)]
    fn record_stage(&self, key: &str, bytes: u64) {
        let _ = self.try_record_stage(key, bytes);
    }

    fn clear_stage(&self, key: &str) {
        let Some(_lock) = self.lock() else {
            return;
        };
        let _ = std::fs::remove_file(self.stage_file_of(self.pid, &stage_key_digest(key)));
    }

    fn clear_stage_digest_in_dir(&self, digest: &str) {
        let suffix = format!(".stage.{digest}");
        let Ok(entries) = std::fs::read_dir(&self.directory) else {
            return;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|name| name.ends_with(&suffix))
            {
                let _ = std::fs::remove_file(path);
            }
        }
    }

    /// Runs one admission with the ledger lock held. Inspecting other processes' promises,
    /// deciding, and publishing this process's promise are one step across every fifisrv process of
    /// the host. The lock is an advisory `flock` on the shared directory's lock file. The kernel
    /// releases it on process exit, so a killed process leaves no lock behind. With the ledger
    /// switch off, it runs without a lock. With the switch active and lock acquisition failing, it
    /// fails closed with `EngError::MemoryPlan`.
    pub(crate) fn try_admission<T>(
        admit: impl FnOnce() -> Result<T, crate::EngError>,
    ) -> Result<T, crate::EngError> {
        let Some(ledger) = Self::here() else {
            return admit();
        };
        ledger.try_admission_with(admit)
    }

    fn try_admission_with<T>(
        &self,
        admit: impl FnOnce() -> Result<T, crate::EngError>,
    ) -> Result<T, crate::EngError> {
        let _lock = self.try_lock()?;
        admit()
    }

    /// The exclusive ledger lock, blocking until it is free. Fails closed on filesystem
    /// or lock errors.
    fn try_lock(&self) -> Result<std::fs::File, crate::EngError> {
        std::fs::create_dir_all(&self.directory).map_err(|err| {
            crate::EngError::MemoryPlan(format!(
                "host ledger: failed to create lock directory {}: {err}",
                self.directory.display()
            ))
        })?;
        let lock_path = self.directory.join(LOCK_FILE);
        let file = std::fs::OpenOptions::new()
            .create(true)
            .truncate(false)
            .write(true)
            .open(&lock_path)
            .map_err(|err| {
                crate::EngError::MemoryPlan(format!(
                    "host ledger: failed to open lock file {}: {err}",
                    lock_path.display()
                ))
            })?;
        loop {
            match rustix::fs::flock(&file, rustix::fs::FlockOperation::LockExclusive) {
                Ok(()) => return Ok(file),
                Err(rustix::io::Errno::INTR) => continue,
                Err(err) => {
                    return Err(crate::EngError::MemoryPlan(format!(
                        "host ledger: failed to acquire lock {}: {err}",
                        lock_path.display()
                    )));
                }
            }
        }
    }

    /// Best-effort lock helper for advisory pre-staging markers.
    fn lock(&self) -> Option<std::fs::File> {
        self.try_lock().ok()
    }

    fn open_window_guard(&self) -> LoadWindowGuard {
        let id = LoadWindowId(NEXT_WINDOW_ID.fetch_add(1, Ordering::Relaxed));
        let mutex = dir_mutex_for(&self.directory);
        let _dir_guard = mutex.lock().unwrap_or_else(|poison| poison.into_inner());
        let _flock = self.lock();
        let mut windows = WINDOWS.lock().unwrap_or_else(|poison| poison.into_inner());
        let (existing_count, _) =
            aggregate_other_outstanding(&windows, id, &self.directory, self.pid);
        if existing_count == 0 {
            let _ = std::fs::remove_file(self.file_of(self.pid));
        }
        windows.insert(
            id,
            WindowEntry {
                ledger: self.clone(),
                need: 0,
                device: 0,
                #[cfg(test)]
                materialized: 0,
            },
        );
        drop(windows);
        let prev_active = THREAD_WINDOW.with(|cell| {
            let mut slot = cell.borrow_mut();
            let prev = slot.active.replace(id);
            slot.handed_off = None;
            prev
        });
        LoadWindowGuard {
            id: Some(id),
            prev_active,
            _not_send: std::marker::PhantomData,
        }
    }

    #[cfg(test)]
    fn open_window(&self) {
        let mut guard = self.open_window_guard();
        // Legacy test helper keeps the window open until `close_window` or `end_load` runs.
        guard.id = None;
    }

    #[cfg(test)]
    fn close_window(&self) {
        let id = THREAD_WINDOW.with(|cell| cell.borrow_mut().active.take());
        if let Some(id) = id {
            Self::close_window_by_id(id, "the ledger's window was closed by its holder");
        }
    }

    #[cfg(test)]
    fn others_promised(&self) -> u64 {
        self.others_promised_excluding(None)
    }

    #[cfg(test)]
    fn others_promised_excluding(&self, excluding_stage_key: Option<&str>) -> u64 {
        self.try_others_promised_excluding(excluding_stage_key)
            .unwrap_or(0)
    }

    #[cfg(test)]
    fn try_others_promised_excluding(
        &self,
        excluding_stage_key: Option<&str>,
    ) -> Result<u64, crate::EngError> {
        match excluding_stage_key {
            Some(key) => self.try_others_promised_excluding_keys(&[key]),
            None => self.try_others_promised_excluding_keys(&[]),
        }
    }

    fn try_others_promised_excluding_keys(
        &self,
        excluding_stage_keys: &[&str],
    ) -> Result<u64, crate::EngError> {
        let entries = match std::fs::read_dir(&self.directory) {
            Ok(entries) => entries,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(0),
            Err(err) => {
                return Err(crate::EngError::MemoryPlan(format!(
                    "host ledger: failed to read promise directory {}: {err}",
                    self.directory.display()
                )));
            }
        };
        let exclude_digests: Vec<String> = excluding_stage_keys
            .iter()
            .map(|k| stage_key_digest(k))
            .collect();
        let mut sum = 0u64;
        for entry_res in entries {
            let entry = entry_res.map_err(|err| {
                crate::EngError::MemoryPlan(format!(
                    "host ledger: failed to iterate promise directory {}: {err}",
                    self.directory.display()
                ))
            })?;
            let path = entry.path();
            let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            if name.ends_with(".tmp") {
                continue;
            }
            if let Some((pid_str, digest)) = name.split_once(".stage.") {
                let Ok(pid) = pid_str.parse::<u32>() else {
                    continue;
                };
                if !process_alive(pid) {
                    let stale = promised_bytes(&path).unwrap_or(0);
                    if std::fs::remove_file(&path).is_ok() {
                        eprintln!(
                            "host ledger: pid {} reclaimed the stale staged reservation of \
                             pid {pid} ({stale} bytes): the pid is gone",
                            self.pid
                        );
                    }
                    continue;
                }
                if exclude_digests.iter().any(|d| d == digest) {
                    continue;
                }
                sum = sum.saturating_add(read_promised_bytes_checked(&path)?);
                continue;
            }
            let Ok(pid) = name.parse::<u32>() else {
                continue;
            };
            if pid == self.pid {
                continue;
            }
            if !process_alive(pid) {
                let stale = promised_bytes(&path).unwrap_or(0);
                if std::fs::remove_file(&path).is_ok() {
                    eprintln!(
                        "host ledger: pid {} reclaimed the stale promise of pid {pid} \
                         ({stale} bytes): the pid is gone",
                        self.pid
                    );
                }
                continue;
            }
            sum = sum.saturating_add(read_promised_bytes_checked(&path)?);
        }
        Ok(sum)
    }
}

fn read_promised_bytes_checked(path: &Path) -> Result<u64, crate::EngError> {
    match std::fs::read_to_string(path) {
        Ok(text) => Ok(text
            .split_whitespace()
            .next()
            .and_then(|tok| tok.parse::<u64>().ok())
            .unwrap_or(0)),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(0),
        Err(err) => Err(crate::EngError::MemoryPlan(format!(
            "host ledger: failed to read promise file {}: {err}",
            path.display()
        ))),
    }
}

fn stage_key_digest(key: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(b"fifi-host-ledger-stage-key:");
    hasher.update(key.as_bytes());
    let digest = hasher.finalize();
    let mut out = String::with_capacity(32);
    for b in &digest[..16] {
        use std::fmt::Write as _;
        let _ = write!(out, "{b:02x}");
    }
    out
}

/// The promised bytes of one ledger file: its first field.
fn promised_bytes(path: &Path) -> Option<u64> {
    std::fs::read_to_string(path)
        .ok()?
        .split_whitespace()
        .next()?
        .parse()
        .ok()
}

/// Whether a process exists: `kill(pid, 0)` succeeds, or is refused for permission, which
/// also means the process exists. Zero and out-of-range pids name no process.
/// Shared-ledger seams for other resource authorities (disk, not a second lock).
pub(crate) fn shared_dir_mutex(directory: &Path) -> Arc<Mutex<()>> {
    dir_mutex_for(directory)
}

/// Acquires the same exclusive directory lock used by the host ledger.
pub(crate) fn lock_shared_dir(
    directory: &Path,
    pid: u32,
) -> Result<std::fs::File, crate::EngError> {
    HostLedger::new(directory.to_path_buf(), pid).try_lock()
}

/// Atomically publishes a shared-ledger record with the host ledger's write discipline.
pub(crate) fn write_shared_record(
    directory: &Path,
    dest: &Path,
    pid: u32,
    bytes: &[u8],
) -> Result<(), crate::EngError> {
    atomic_write_file(directory, dest, pid, bytes)
}

/// PID liveness used to reap stale shared-ledger records.
pub(crate) fn shared_process_alive(pid: u32) -> bool {
    process_alive(pid)
}

fn process_alive(pid: u32) -> bool {
    if pid == 0 || pid > i32::MAX as u32 {
        return false;
    }
    let Some(pid) = rustix::process::Pid::from_raw(pid as i32) else {
        return false;
    };
    match rustix::process::test_kill_process(pid) {
        Ok(()) | Err(rustix::io::Errno::PERM) => true,
        Err(_) => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(name: &str) -> PathBuf {
        let directory = std::env::temp_dir().join(format!(
            "fifi-host-ledger-test-{}-{name}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&directory);
        std::fs::create_dir_all(&directory).unwrap();
        directory
    }

    /// A process that is always alive and not this one: `init`. A permission error counts as
    /// alive by the rule under test, so a non-root host exercises that branch.
    const OTHER_ALIVE: u32 = 1;

    #[test]
    fn switch_words() {
        use crate::env_switch::parse_bool_word_yes_no as switch_word;
        assert_eq!(switch_word("1"), Some(true));
        assert_eq!(switch_word(" true\n"), Some(true));
        assert_eq!(switch_word("ON"), Some(true));
        assert_eq!(switch_word("0"), Some(false));
        assert_eq!(switch_word(" off"), Some(false));
        assert_eq!(switch_word("no"), Some(false));
        assert_eq!(switch_word(""), None);
        assert_eq!(switch_word("2"), None);
        assert_eq!(switch_word("yes please"), None);
        assert!(!HostLedger::qualified_default());
    }

    #[test]
    fn other_promises_are_summed_and_a_dead_process_leaves_none() {
        let _serialized = TEST_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let directory = scratch("others");
        let ledger = HostLedger::new(directory.clone(), std::process::id());
        let dead = i32::MAX as u32;
        std::fs::write(ledger.file_of(OTHER_ALIVE), "3000 a loading engine\n").unwrap();
        std::fs::write(ledger.file_of(dead), "9000 a crashed engine\n").unwrap();
        std::fs::write(ledger.file_of(ledger.pid), "700 this process\n").unwrap();
        std::fs::write(directory.join("notes.txt"), "5000 not a pid\n").unwrap();
        assert_eq!(ledger.others_promised(), 3000);
        assert!(
            !ledger.file_of(dead).exists(),
            "a dead pid's file is removed"
        );
        assert!(
            ledger.file_of(OTHER_ALIVE).exists() && ledger.file_of(ledger.pid).exists(),
            "live and own files stay"
        );
        let _ = std::fs::remove_dir_all(&directory);
    }

    #[test]
    fn staging_rollback_withdraws_only_the_failed_key_and_preserves_siblings() {
        let _serialized = TEST_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let directory = scratch("stage-rollback");
        let ledger = HostLedger::new(directory.clone(), std::process::id());
        assert!(ledger.try_record_stage("failed-load", 4096));
        assert!(ledger.try_record_stage("kept-load", 8192));
        assert_eq!(
            ledger
                .try_others_promised_excluding(None)
                .expect("live staged promises are readable"),
            12_288
        );
        // Rolling back the failed load removes only its stage file; the sibling promise stays.
        ledger.clear_stage("failed-load");
        assert!(
            !ledger
                .stage_file_of(ledger.pid, &stage_key_digest("failed-load"))
                .exists(),
            "the failed stage is withdrawn"
        );
        assert!(
            ledger
                .stage_file_of(ledger.pid, &stage_key_digest("kept-load"))
                .exists(),
            "an unrelated staged promise is preserved"
        );
        assert_eq!(
            ledger
                .try_others_promised_excluding(None)
                .expect("sibling promise remains readable"),
            8192
        );
        ledger.clear_stage("kept-load");
        let _ = std::fs::remove_dir_all(&directory);
    }

    #[test]
    fn the_window_keeps_its_largest_figure_and_withdraws_it_when_it_closes() {
        let _serialized = TEST_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let directory = scratch("window");
        let ledger = HostLedger::new(directory.clone(), std::process::id());
        ledger.promise(100, "a plan");
        assert!(
            !ledger.file_of(ledger.pid).exists(),
            "no promise outside the window"
        );
        ledger.open_window();
        assert!(HostLedger::window_open());
        ledger.promise(100, "the plan");
        ledger.promise(50, "a part of the plan");
        assert_eq!(promised_bytes(&ledger.file_of(ledger.pid)), Some(100));
        ledger.promise(200, "a larger plan");
        assert_eq!(promised_bytes(&ledger.file_of(ledger.pid)), Some(200));
        ledger.close_window();
        assert!(!HostLedger::window_open());
        assert!(
            !ledger.file_of(ledger.pid).exists(),
            "the promise is withdrawn"
        );
        let _ = std::fs::remove_dir_all(&directory);
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn a_promise_carries_the_outstanding_reservation() {
        let _serialized = TEST_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let directory = scratch("outstanding");
        let ledger = HostLedger::new(directory.clone(), std::process::id());
        // Outside a window the report changes nothing.
        HostLedger::materialized(64 << 20, "the state");
        assert!(!ledger.file_of(ledger.pid).exists());
        ledger.open_window();
        ledger.promise(128 << 20, "the state");
        assert_eq!(promised_bytes(&ledger.file_of(ledger.pid)), Some(128 << 20));
        // The allocation of the state materializes 64 MiB of the need.
        HostLedger::materialized(64 << 20, "the state");
        let after_state = promised_bytes(&ledger.file_of(ledger.pid));
        let own = HostLedger::own_materialized_bytes();
        ledger.device(32 << 20, "the plan on unified memory");
        let after_plan = promised_bytes(&ledger.file_of(ledger.pid));
        ledger.close_window();
        assert_eq!(after_state, Some(64 << 20));
        assert_eq!(own, 64 << 20);
        assert_eq!(after_plan, Some(96 << 20));
        let _ = std::fs::remove_dir_all(&directory);
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn the_materialized_credit_is_capped_by_the_need() {
        let _serialized = TEST_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let directory = scratch("capped");
        let ledger = HostLedger::new(directory.clone(), std::process::id());
        ledger.open_window();
        ledger.promise(32 << 20, "a small need");
        // More has materialized than the need: the credit stops at the need.
        HostLedger::materialized(64 << 20, "a small need");
        let own = HostLedger::own_materialized_bytes();
        let outstanding = promised_bytes(&ledger.file_of(ledger.pid));
        ledger.close_window();
        assert_eq!(own, 32 << 20);
        assert_eq!(outstanding, Some(0));
        let _ = std::fs::remove_dir_all(&directory);
    }

    #[test]
    fn an_unreadable_or_half_written_file_promises_nothing() {
        let _serialized = TEST_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let directory = scratch("unreadable");
        let ledger = HostLedger::new(directory.clone(), std::process::id());
        std::fs::write(ledger.file_of(OTHER_ALIVE), "not a figure\n").unwrap();
        std::fs::write(
            directory.join(format!("{}.tmp", OTHER_ALIVE)),
            "1 half written\n",
        )
        .unwrap();
        assert_eq!(ledger.others_promised(), 0);
        let _ = std::fs::remove_dir_all(&directory);
    }

    #[test]
    fn zero_and_out_of_range_pids_name_no_process() {
        assert!(!process_alive(0));
        assert!(!process_alive(u32::MAX));
        assert!(process_alive(OTHER_ALIVE));
        assert!(process_alive(std::process::id()));
    }

    #[test]
    fn the_engine_thread_keeps_the_window_open_until_its_load_ends() {
        let directory = scratch("engine-thread-window");
        let ledger = HostLedger::new(directory.clone(), std::process::id());
        ledger.open_window();
        let token = HostLedger::take_window_for_engine_thread();
        assert!(token.is_some(), "open window hands off a token");
        HostLedger::end_load();
        assert!(
            HostLedger::window_open(),
            "the starter returned; the load still runs on the engine thread"
        );
        drop(token);
        assert!(
            !HostLedger::window_open(),
            "the load ended: the window closed"
        );
        assert!(
            HostLedger::take_window_for_engine_thread().is_none(),
            "a second take with no active window returns None"
        );
        // A synchronous starter: no engine thread took the window, so its return closes it.
        ledger.open_window();
        HostLedger::end_load();
        assert!(!HostLedger::window_open());
        // No window open at the hand-over: the next starter's return stays in charge.
        assert!(HostLedger::take_window_for_engine_thread().is_none());
        ledger.open_window();
        HostLedger::end_load();
        assert!(!HostLedger::window_open());
        let _ = std::fs::remove_dir_all(&directory);
    }

    /// An executor for a load that needs no device: every operation succeeds with nothing.
    struct NothingExec;

    impl crate::family::executor::ExecutorOps for NothingExec {
        type Session = ();

        fn history<'s>(&self, _session: &'s ()) -> &'s [u32] {
            &[]
        }

        fn reset(&mut self, _session: &mut ()) -> Result<(), crate::EngError> {
            Ok(())
        }

        fn prefill(&mut self, _session: &mut (), _tokens: &[u32]) -> Result<(), crate::EngError> {
            Ok(())
        }

        fn decode(
            &mut self,
            _session: &mut (),
            _generation: &mut crate::family::executor::GenerationState,
        ) -> Result<crate::tokenizer::DecodeBatch, crate::EngError> {
            Ok(crate::tokenizer::DecodeBatch {
                tokens: Vec::new(),
                text: String::new(),
                finish: None,
            })
        }

        fn boundary(&mut self, _session: &mut ()) {}
    }

    #[test]
    fn a_spawned_load_keeps_its_promise_until_the_engine_thread_ends_the_load() {
        let _serialized = TEST_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let directory = scratch("engine-thread-load");
        let ledger = Arc::new(HostLedger::new(directory.clone(), std::process::id()));
        ledger.open_window();
        let (release, released) = std::sync::mpsc::channel::<()>();
        let (ended, ended_rx) = std::sync::mpsc::channel::<()>();
        let publisher = Arc::clone(&ledger);
        let engine = crate::sched::worker::spawn_engine_noted::<NothingExec, _>(
            1,
            Some(Box::new(move |_| {
                let _ = ended.send(());
            })),
            move |_stages| {
                publisher.promise(1 << 30, "the plan");
                released.recv().expect("the test's release");
                Ok((NothingExec, ()))
            },
        )
        .expect("spawn");
        let file = ledger.file_of(ledger.pid);
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while !file.exists() && std::time::Instant::now() < deadline {
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        // The starter's return (`start_one`): the engine thread holds the window.
        HostLedger::end_load();
        assert!(HostLedger::window_open(), "the load still runs");
        assert_eq!(promised_bytes(&file), Some(1 << 30));
        release.send(()).expect("release the load");
        ended_rx
            .recv_timeout(std::time::Duration::from_secs(10))
            .expect("the load ended");
        assert!(
            !HostLedger::window_open(),
            "the load ended: the window closed"
        );
        assert!(
            !file.exists(),
            "the promise is withdrawn, got {:?}",
            promised_bytes(&file)
        );
        drop(engine);
        let _ = std::fs::remove_dir_all(&directory);
    }

    #[test]
    fn concurrent_spawned_loads_keep_independent_promises_and_republish_on_partial_release() {
        let dir = tempfile::tempdir().expect("tempdir");
        let ledger = Arc::new(HostLedger::new(
            dir.path().to_path_buf(),
            std::process::id(),
        ));
        let file = ledger.file_of(ledger.pid);

        // Engine A opens its window and spawns its load thread.
        let (a_promised_tx, a_promised_rx) = std::sync::mpsc::channel::<()>();
        let (a_release_tx, a_release_rx) = std::sync::mpsc::channel::<()>();
        let (a_ended_tx, a_ended_rx) = std::sync::mpsc::channel::<()>();
        let a_guard = ledger.open_window_guard();
        let pub_a = Arc::clone(&ledger);
        let engine_a = crate::sched::worker::spawn_engine_noted::<NothingExec, _>(
            16,
            Some(Box::new(move |_| {
                let _ = a_ended_tx.send(());
            })),
            move |_| {
                pub_a.promise(20 << 30, "engine A");
                a_promised_tx.send(()).expect("notify A promised");
                a_release_rx.recv().expect("release A");
                Ok((NothingExec, ()))
            },
        )
        .expect("spawn engine A");
        drop(a_guard);
        a_promised_rx
            .recv_timeout(std::time::Duration::from_secs(10))
            .expect("A published");
        assert_eq!(promised_bytes(&file), Some(20 << 30));

        // Engine B starts concurrently in the same process while Engine A is still loading.
        let (b_promised_tx, b_promised_rx) = std::sync::mpsc::channel::<()>();
        let (b_release_tx, b_release_rx) = std::sync::mpsc::channel::<()>();
        let (b_ended_tx, b_ended_rx) = std::sync::mpsc::channel::<()>();
        let b_guard = ledger.open_window_guard();
        let pub_b = Arc::clone(&ledger);
        let engine_b = crate::sched::worker::spawn_engine_noted::<NothingExec, _>(
            16,
            Some(Box::new(move |_| {
                let _ = b_ended_tx.send(());
            })),
            move |_| {
                pub_b.promise(10 << 30, "engine B");
                b_promised_tx.send(()).expect("notify B promised");
                b_release_rx.recv().expect("release B");
                Ok((NothingExec, ()))
            },
        )
        .expect("spawn engine B");
        drop(b_guard);
        b_promised_rx
            .recv_timeout(std::time::Duration::from_secs(10))
            .expect("B published");
        assert_eq!(
            promised_bytes(&file),
            Some(30 << 30),
            "concurrent loads must aggregate commitments rather than clobber each other"
        );

        // Finishing Engine B must release ONLY Engine B's 10 GiB and leave Engine A's 20 GiB intact.
        b_release_tx.send(()).expect("release B");
        b_ended_rx
            .recv_timeout(std::time::Duration::from_secs(10))
            .expect("B ended");
        assert_eq!(
            promised_bytes(&file),
            Some(20 << 30),
            "Engine B finishing must preserve Engine A's live commitment"
        );

        // Finishing Engine A withdraws the last commitment and removes the pid file.
        a_release_tx.send(()).expect("release A");
        a_ended_rx
            .recv_timeout(std::time::Duration::from_secs(10))
            .expect("A ended");
        assert!(
            !file.exists(),
            "all concurrent loads ended; promise file must be withdrawn, got {:?}",
            promised_bytes(&file)
        );
        drop(engine_b);
        drop(engine_a);
    }

    #[test]
    fn unrelated_spawn_engine_never_steals_or_closes_an_active_load_window() {
        let dir = tempfile::tempdir().expect("tempdir");
        let ledger = HostLedger::new(dir.path().to_path_buf(), std::process::id());
        let file = ledger.file_of(ledger.pid);
        let _guard = ledger.open_window_guard();
        ledger.promise(16 << 30, "active load");
        assert!(HostLedger::window_open());
        assert_eq!(promised_bytes(&file), Some(16 << 30));

        // Spawn an unrelated engine on another thread without opening a HostLedger window.
        let handle = std::thread::spawn(|| {
            let (done_tx, done_rx) = std::sync::mpsc::channel::<()>();
            let engine = crate::sched::worker::spawn_engine_noted::<NothingExec, _>(
                16,
                Some(Box::new(move |_| {
                    let _ = done_tx.send(());
                })),
                move |_| Ok((NothingExec, ())),
            )
            .expect("spawn unrelated engine");
            done_rx
                .recv_timeout(std::time::Duration::from_secs(10))
                .expect("unrelated engine ready");
            drop(engine);
        });
        handle.join().expect("unrelated thread joined");

        assert!(
            HostLedger::window_open(),
            "unrelated spawn_engine must never close another thread's load window"
        );
        assert_eq!(
            promised_bytes(&file),
            Some(16 << 30),
            "unrelated spawn_engine must never withdraw another thread's promise"
        );
        drop(_guard);
        assert!(!HostLedger::window_open());
        assert!(!file.exists());
    }

    #[test]
    fn failed_or_panicking_engine_load_releases_only_its_own_window() {
        let dir = tempfile::tempdir().expect("tempdir");
        let ledger = Arc::new(HostLedger::new(
            dir.path().to_path_buf(),
            std::process::id(),
        ));
        let file = ledger.file_of(ledger.pid);

        // Hold an active load window on the main thread (12 GiB).
        let main_guard = ledger.open_window_guard();
        ledger.promise(12 << 30, "main load");
        assert_eq!(promised_bytes(&file), Some(12 << 30));

        // Spawn a sibling load on another thread that promises 8 GiB then panics inside make().
        let sibling_ledger = Arc::clone(&ledger);
        let sibling = std::thread::spawn(move || {
            let (promised_tx, promised_rx) = std::sync::mpsc::channel::<()>();
            let (go_tx, go_rx) = std::sync::mpsc::channel::<()>();
            let g = sibling_ledger.open_window_guard();
            let pub_s = Arc::clone(&sibling_ledger);
            let engine =
                crate::sched::worker::spawn_engine_noted::<NothingExec, _>(16, None, move |_| {
                    pub_s.promise(8 << 30, "panicking sibling");
                    let _ = promised_tx.send(());
                    let _ = go_rx.recv();
                    panic!("simulated load failure");
                })
                .expect("spawn panicking sibling");
            drop(g);
            promised_rx
                .recv_timeout(std::time::Duration::from_secs(10))
                .expect("sibling promised");
            assert_eq!(
                promised_bytes(&sibling_ledger.file_of(sibling_ledger.pid)),
                Some(20 << 30)
            );
            let _ = go_tx.send(());
            // Wait until the engine thread records the panic and closes its window.
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
            while engine.handle().state() == crate::sched::worker::EngineState::Loading
                && std::time::Instant::now() < deadline
            {
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
            assert!(!HostLedger::window_open());
            drop(engine);
        });
        sibling.join().expect("sibling thread joined");

        // Main thread's 12 GiB window must still be open and intact.
        assert!(HostLedger::window_open());
        assert_eq!(promised_bytes(&file), Some(12 << 30));
        drop(main_guard);
        assert!(!HostLedger::window_open());
        assert!(!file.exists());
    }

    #[test]
    fn load_window_guard_releases_only_its_own_commitment_on_unwind() {
        let dir = tempfile::tempdir().expect("tempdir");
        let ledger = Arc::new(HostLedger::new(
            dir.path().to_path_buf(),
            std::process::id(),
        ));
        let file = ledger.file_of(ledger.pid);

        let outer_guard = ledger.open_window_guard();
        ledger.promise(5 << 30, "outer load");
        assert_eq!(promised_bytes(&file), Some(5 << 30));

        let inner_ledger = Arc::clone(&ledger);
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
            let _inner = inner_ledger.open_window_guard();
            inner_ledger.promise(7 << 30, "unwinding starter");
            assert_eq!(
                promised_bytes(&inner_ledger.file_of(inner_ledger.pid)),
                Some(12 << 30)
            );
            panic!("starter panic before spawn");
        }));
        assert!(res.is_err());

        // Inner guard unwound cleanly; outer guard's 5 GiB commitment stays active.
        assert!(HostLedger::window_open());
        assert_eq!(promised_bytes(&file), Some(5 << 30));
        drop(outer_guard);
        assert!(!HostLedger::window_open());
        assert!(!file.exists());
    }

    #[test]
    fn nested_inner_handoff_restores_outer_guard_without_leaking() {
        let dir = tempfile::tempdir().expect("tempdir");
        let ledger = HostLedger::new(dir.path().to_path_buf(), std::process::id());
        let file = ledger.file_of(ledger.pid);

        let outer_guard = ledger.open_window_guard();
        ledger.promise(5 << 30, "outer load");
        assert_eq!(promised_bytes(&file), Some(5 << 30));

        // Inner guard hands off to an engine thread token and drops; outer guard must remain
        // active on this thread and still close cleanly on drop.
        let inner_token = {
            let _inner_guard = ledger.open_window_guard();
            ledger.promise(7 << 30, "inner load");
            assert_eq!(promised_bytes(&file), Some(12 << 30));
            HostLedger::take_window_for_engine_thread().expect("inner handoff token")
        };

        // Outer guard's window is restored as active on this thread while inner token stays open.
        ledger.promise(6 << 30, "outer load grew");
        assert_eq!(promised_bytes(&file), Some(13 << 30));

        // Dropping outer guard releases only outer's 6 GiB, leaving inner's 7 GiB intact.
        drop(outer_guard);
        assert_eq!(promised_bytes(&file), Some(7 << 30));

        // Dropping inner token withdraws the last commitment and removes the file.
        drop(inner_token);
        assert!(!HostLedger::window_open());
        assert!(!file.exists());
    }

    #[test]
    fn staged_promise_transfers_atomically_to_load_promise_under_lock() {
        let _guard = TEST_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let directory = scratch("stage-transfer");
        let staker_pid = 900_001u32;
        let loader_pid = std::process::id();
        let observer_pid = 900_002u32;
        let staker = HostLedger::new(directory.clone(), staker_pid);
        let loader = HostLedger::new(directory.clone(), loader_pid);
        let observer = HostLedger::new(directory.clone(), observer_pid);

        // Wait: `staker_pid` won't be `process_alive`, so use live `loader_pid` as staker and a
        // separate key vs `loader_pid` promise, then also test dead-staker cleanup!
        let _ = std::fs::remove_file(staker.file_of(staker_pid));
        staker.record_stage("model-a", 4 << 30);
        // Unrelated dead staker file must be reclaimed when observed.
        assert_eq!(observer.others_promised_excluding(None), 0);
        assert!(
            !staker
                .stage_file_of(staker_pid, &stage_key_digest("model-a"))
                .exists()
        );

        // Use own live pid as the staker so liveness holds during transfer into observer window.
        loader.record_stage("model-a", 4 << 30);
        loader.record_stage("model-b", 1 << 30);
        assert_eq!(observer.others_promised_excluding(None), 5 << 30);
        // Matching-key exclusion hides `model-a` staged bytes during `model-a`'s own check while
        // preserving unrelated `model-b`.
        assert_eq!(observer.others_promised_excluding(Some("model-a")), 1 << 30);

        // Inside `loader`'s window, committing `promise_for("model-a", ...)` replaces the staged
        // file with the window promise so external viewers never double-count 4 GiB.
        loader.open_window();
        loader.promise_for(Some("model-a"), 4 << 30, "model-a-load");
        assert!(
            !loader
                .stage_file_of(loader_pid, &stage_key_digest("model-a"))
                .exists()
        );
        assert_eq!(observer.others_promised_excluding(None), 5 << 30);

        loader.clear_stage("model-b");
        assert_eq!(observer.others_promised_excluding(None), 4 << 30);
        loader.close_window();
        assert_eq!(observer.others_promised_excluding(None), 0);
        let _ = std::fs::remove_dir_all(&directory);
    }

    #[test]
    fn host_ledger_fails_closed_when_directory_is_unusable() {
        let _guard = TEST_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let root = scratch("fail-closed");
        let file_as_dir = root.join("not-a-dir");
        std::fs::write(&file_as_dir, "occupied\n").unwrap();
        let ledger = HostLedger::new(file_as_dir.clone(), std::process::id());

        let mut ran = false;
        let lock_err = ledger
            .try_admission_with(|| {
                ran = true;
                Ok(())
            })
            .expect_err("unusable ledger lock directory must fail closed");
        assert!(
            matches!(lock_err, crate::EngError::MemoryPlan(_)),
            "expected MemoryPlan, got {lock_err:?}"
        );
        assert!(!ran, "admission closure must not run when lock fails");
        assert!(
            !ledger.try_record_stage("fail-stage", 2 << 30),
            "unusable ledger directory must fail try_record_stage closed"
        );

        let read_err = ledger
            .try_others_promised_excluding(None)
            .expect_err("unusable ledger read_dir must fail closed");
        assert!(
            matches!(read_err, crate::EngError::MemoryPlan(_)),
            "expected MemoryPlan, got {read_err:?}"
        );

        ledger.open_window();
        let pub_err = ledger
            .try_promise_for(None, 2 << 30, "fail-closed")
            .expect_err("unusable ledger directory must fail closed on promise publish");
        assert!(
            matches!(pub_err, crate::EngError::MemoryPlan(_)),
            "expected MemoryPlan, got {pub_err:?}"
        );
        assert_eq!(
            HostLedger::current_window_need(),
            0,
            "failed publish must not advance the window's need"
        );
        ledger.close_window();

        let missing = root.join("not-created-yet");
        let fresh = HostLedger::new(missing, std::process::id());
        assert_eq!(
            fresh.try_others_promised_excluding(None).unwrap(),
            0,
            "missing ledger directory before first publication cleanly promises zero"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn canonical_gpu_device_key_normalizes_pci_domains_and_ordinals() {
        assert_eq!(
            canonical_gpu_device_key(Some("00000000:01:00.0"), 0),
            "cuda:pci:0000:01:00.0"
        );
        assert_eq!(
            canonical_gpu_device_key(Some(" 0000:01:00.0 "), 3),
            "cuda:pci:0000:01:00.0"
        );
        assert_eq!(
            canonical_gpu_device_key(Some("00000000:AB:0C.2"), 0),
            "cuda:pci:0000:ab:0c.2"
        );
        assert_eq!(canonical_gpu_device_key(None, 2), "cuda:ord:2");
        assert_eq!(canonical_gpu_device_key(Some("  "), 1), "cuda:ord:1");
    }

    #[test]
    fn worker_grant_env_round_trips_and_fails_closed_on_malformed() {
        let spec = WorkerGrantSpec {
            directory: PathBuf::from("/tmp/host-ledger-grant-test"),
            parent_pid: 4242,
            parent_instance_id: 0xdead_beef,
            grant_id: 7,
            device_key: Some("cuda:pci:0000:01:00.0".to_owned()),
            strict_ceiling: true,
            authorized_bytes: [8 << 30, 2 << 30, 0, 0],
            unified_accel_authorized: 0,
            commitment_version: 0,
        };
        let encoded = encode_worker_grant_env(&spec).expect("encode worker grant");
        let decoded = decode_worker_grant_env(&encoded).expect("decode worker grant");
        assert_eq!(decoded, spec);

        assert!(decode_worker_grant_env("not json").is_err());
        let mut zero_id = spec.clone();
        zero_id.grant_id = 0;
        let zero_json = encode_worker_grant_env(&zero_id).unwrap();
        assert!(decode_worker_grant_env(&zero_json).is_err());
    }

    #[test]
    fn cross_process_dead_pid_reaping_preserves_quarantines_and_refuses_double_release() {
        let _guard = TEST_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let dir = scratch("cross-proc-quarantine");
        let dead_pid = i32::MAX as u32;
        let dead_bridge = HostPhysicalBridge::new(
            dir.clone(),
            dead_pid,
            Some("cuda:pci:0000:01:00.0".to_owned()),
            CrossProcessTopologyKind::Discrete,
        );
        let dead_inst = dead_bridge.instance_id();
        {
            let lock = dead_bridge.lock_exclusive().expect("lock dead bridge");
            dead_bridge
                .publish_state_locked(
                    &lock,
                    &LocalPhysicalState {
                        healthy_backed_bytes: [4 << 30, 0, 0, 0],
                        outstanding_credits: [1 << 30, 0, 0, 0],
                        ..LocalPhysicalState::default()
                    },
                )
                .expect("publish dead state");
            dead_bridge
                .write_quarantine_locked(
                    &lock,
                    &CrossProcessQuarantineRecord {
                        owner_pid: dead_pid,
                        instance_id: dead_inst,
                        handle_id: 99,
                        owner_id: 3,
                        domain: 0,
                        slot_dom: 0,
                        category: 2,
                        device_key: Some("cuda:pci:0000:01:00.0".to_owned()),
                        bytes: 512 << 20,
                        unified_accel: false,
                        reason: "graph_capture_still_live".to_owned(),
                    },
                )
                .expect("write quarantine record");
        }
        std::mem::forget(dead_bridge);

        let snap = HostLedger::reap_stale_in_dir(&dir).expect("reap dead pid");
        assert!(
            snap.peers.is_empty(),
            "dead pid .phys. record must be reaped"
        );
        assert_eq!(snap.quarantines.len(), 1);
        assert_eq!(snap.quarantines[0].bytes, 512 << 20);
        assert_eq!(
            snap.quarantine_total_for_pool(
                Some("cuda:pci:0000:01:00.0"),
                CrossProcessPool::DiscreteDevice
            ),
            512 << 20
        );
        // Legacy window reader ignores both .phys. and quar.* files cleanly.
        let observer = HostLedger::new(dir.clone(), std::process::id());
        assert_eq!(observer.others_promised_excluding(None), 0);

        // Size mismatch must fail closed without releasing quarantine.
        assert!(
            HostLedger::confirm_cross_process_quarantined_release(&dir, dead_inst, 99, 128)
                .is_err()
        );
        assert_eq!(
            HostLedger::list_cross_process_quarantined(&dir)
                .unwrap()
                .len(),
            1
        );

        // First confirmed release succeeds; duplicate release must fail closed.
        assert_eq!(
            HostLedger::confirm_cross_process_quarantined_release(&dir, dead_inst, 99, 512 << 20)
                .unwrap(),
            512 << 20
        );
        assert!(
            HostLedger::list_cross_process_quarantined(&dir)
                .unwrap()
                .is_empty()
        );
        assert!(
            HostLedger::confirm_cross_process_quarantined_release(&dir, dead_inst, 99, 512 << 20)
                .is_err()
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn real_child_process_death_reaps_phys_commitment_while_retaining_quarantine() {
        let _guard = TEST_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let dir = scratch("real-child-reap");
        let mut child = std::process::Command::new("sleep")
            .arg("60")
            .spawn()
            .expect("spawn child");
        let child_pid = child.id();
        let child_bridge = HostPhysicalBridge::new(
            dir.clone(),
            child_pid,
            Some("cuda:pci:0000:01:00.0".to_owned()),
            CrossProcessTopologyKind::Discrete,
        );
        let child_inst = child_bridge.instance_id();
        {
            let lock = child_bridge.lock_exclusive().expect("lock child bridge");
            child_bridge
                .publish_state_locked(
                    &lock,
                    &LocalPhysicalState {
                        healthy_backed_bytes: [2 << 30, 0, 0, 0],
                        ..LocalPhysicalState::default()
                    },
                )
                .expect("publish live child record");
            child_bridge
                .write_quarantine_locked(
                    &lock,
                    &CrossProcessQuarantineRecord {
                        owner_pid: child_pid,
                        instance_id: child_inst,
                        handle_id: 1,
                        owner_id: 1,
                        domain: 0,
                        slot_dom: 0,
                        category: 2,
                        device_key: Some("cuda:pci:0000:01:00.0".to_owned()),
                        bytes: 256 << 20,
                        unified_accel: false,
                        reason: "cuda_graph_in_flight".to_owned(),
                    },
                )
                .expect("write child quarantine");
        }
        // Avoid Drop removing child's file before we kill the real OS child process.
        std::mem::forget(child_bridge);

        let while_alive = HostLedger::reap_stale_in_dir(&dir).expect("snapshot alive");
        assert_eq!(while_alive.peers.len(), 1);
        assert_eq!(while_alive.quarantines.len(), 1);

        let _ = child.kill();
        let _ = child.wait();

        let after_kill = HostLedger::reap_stale_in_dir(&dir).expect("snapshot after kill");
        assert!(after_kill.peers.is_empty(), "dead child .phys. reaped");
        assert_eq!(after_kill.quarantines.len(), 1, "quarantine survives death");

        assert_eq!(
            HostLedger::confirm_cross_process_quarantined_release(&dir, child_inst, 1, 256 << 20)
                .unwrap(),
            256 << 20
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}

/// Stateful property campaign for the admission window's promise arithmetic.
///
/// The model tracks the window's largest need, its device figure, and the largest materialized
/// report. It also tracks the need that was current at the last promise publication. The
/// materialized credit is capped by that figure, not by a later larger need. An observer ledger
/// with a different live pid reads the promise file after every operation. It must see exactly the
/// modeled outstanding bytes.
#[cfg(test)]
mod property_window {
    use std::cell::RefCell;

    use proptest::prelude::*;
    use proptest::test_runner::{Config, RngSeed, TestCaseError, TestError, TestRunner};

    use super::*;
    use crate::property::digest::SequenceDigest;
    use crate::property::model::run_sequence;
    use crate::property::report::{PropertyRun, bounded_cases, replay_hint, seed_for, started};

    const WINDOW_OP_NAMES: [&str; 6] = [
        "open",
        "promise",
        "device",
        "materialized",
        "close",
        "observe",
    ];

    #[derive(Clone, Debug)]
    enum Op {
        Open,
        Promise(u64),
        Device(u64),
        Materialized(u64),
        Close,
        Observe,
    }

    struct WindowWorld {
        owner: HostLedger,
        observer: HostLedger,
        open: bool,
        need: u64,
        device: u64,
        materialized_raw: u64,
        credit_need: u64,
        op_counts: [u64; 6],
        _dir: tempfile::TempDir,
    }

    impl WindowWorld {
        fn new() -> Self {
            let dir = tempfile::tempdir().expect("host ledger property tempdir");
            let owner = HostLedger::new(dir.path().to_path_buf(), std::process::id());
            let observer = HostLedger::new(dir.path().to_path_buf(), 1);
            Self {
                owner,
                observer,
                open: false,
                need: 0,
                device: 0,
                materialized_raw: 0,
                credit_need: 0,
                op_counts: [0; 6],
                _dir: dir,
            }
        }

        fn expected(&self) -> u64 {
            if !self.open {
                return 0;
            }
            self.need
                .saturating_add(self.device)
                .saturating_sub(self.materialized_raw.min(self.credit_need))
        }

        fn apply(&mut self, op: &Op) -> Result<(), String> {
            match op {
                Op::Open => {
                    self.op_counts[0] += 1;
                    if !self.open {
                        self.owner.open_window();
                        self.open = true;
                        self.need = 0;
                        self.device = 0;
                        self.materialized_raw = 0;
                        self.credit_need = 0;
                    }
                }
                Op::Promise(bytes) => {
                    self.op_counts[1] += 1;
                    if self.open {
                        let old_need = self.need;
                        self.owner.promise(*bytes, "property window");
                        self.need = self.need.max(*bytes);
                        self.credit_need = old_need;
                    }
                }
                Op::Device(bytes) => {
                    self.op_counts[2] += 1;
                    if self.open {
                        self.owner.device(*bytes, "property window");
                        self.device = self.device.max(*bytes);
                        self.credit_need = self.need;
                    }
                }
                Op::Materialized(bytes) => {
                    self.op_counts[3] += 1;
                    if self.open {
                        HostLedger::materialized(*bytes, "property window");
                        self.materialized_raw = self.materialized_raw.max(*bytes);
                        self.credit_need = self.need;
                    }
                }
                Op::Close => {
                    self.op_counts[4] += 1;
                    if self.open {
                        self.owner.close_window();
                        self.open = false;
                        self.need = 0;
                        self.device = 0;
                        self.materialized_raw = 0;
                        self.credit_need = 0;
                    }
                }
                Op::Observe => {
                    self.op_counts[5] += 1;
                }
            }
            Ok(())
        }

        fn check(&self) -> Result<(), String> {
            let actual = self.observer.others_promised();
            let expected = self.expected();
            if actual != expected {
                return Err(format!(
                    "observer promised {actual}, model expected {expected} \
                     (open={} need={} device={} materialized_raw={} credit_need={})",
                    self.open, self.need, self.device, self.materialized_raw, self.credit_need
                ));
            }
            Ok(())
        }
    }

    impl Drop for WindowWorld {
        fn drop(&mut self) {
            if self.open {
                self.owner.close_window();
            }
        }
    }

    impl crate::property::model::SequenceModel for WindowWorld {
        type Op = Op;

        fn apply(&mut self, op: &Self::Op) -> Result<(), String> {
            WindowWorld::apply(self, op)
        }

        fn check(&self) -> Result<(), String> {
            WindowWorld::check(self)
        }
    }

    fn op_strategy() -> impl Strategy<Value = Op> {
        prop_oneof![
            Just(Op::Open),
            (0..=8u64 << 30).prop_map(Op::Promise),
            (0..=8u64 << 30).prop_map(Op::Device),
            (0..=8u64 << 30).prop_map(Op::Materialized),
            Just(Op::Close),
            Just(Op::Observe),
        ]
    }

    fn run_window_campaign(cases: u32) -> [u64; 6] {
        let name = "host_ledger.window";
        let seed = seed_for(name);
        let started = started();
        let config = Config {
            cases,
            rng_seed: RngSeed::Fixed(seed),
            failure_persistence: None,
            max_shrink_iters: 4096,
            ..Config::default()
        };
        let mut runner = TestRunner::new(config);
        let counts = std::cell::Cell::new([0u64; 6]);
        let digest = RefCell::new(SequenceDigest::new());
        let result = runner.run(&proptest::collection::vec(op_strategy(), 4..24), |ops| {
            digest.borrow_mut().add(&ops);
            let mut world = WindowWorld::new();
            run_sequence(&mut world, &ops).map_err(TestCaseError::fail)?;
            let mut tally = counts.get();
            for (index, count) in world.op_counts.iter().enumerate() {
                if *count > 0 {
                    tally[index] += 1;
                }
            }
            counts.set(tally);
            Ok(())
        });
        let elapsed = started.elapsed();
        let tally = counts.get();
        let digest = digest.into_inner().finish();
        let mut run = PropertyRun::new(
            name,
            seed,
            cases,
            elapsed,
            WINDOW_OP_NAMES
                .iter()
                .zip(tally)
                .filter(|(_, count)| *count > 0)
                .map(|(name, count)| (*name, count))
                .collect(),
        );
        run.sequence_digest = digest;
        run.result = if result.is_ok() { "ok" } else { "fail" };
        run.finish();
        match result {
            Ok(()) => tally,
            Err(TestError::Abort(reason)) => panic!("property {name} aborted: {reason}"),
            Err(TestError::Fail(reason, minimal)) => panic!(
                "property {name} failed: {reason}\nminimal input: {minimal:#?}\n{}",
                replay_hint(name, seed, &minimal)
            ),
        }
    }

    #[test]
    fn host_ledger_window_promises_are_exact_and_withdrawn() {
        let _serialized = TEST_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let counts = run_window_campaign(bounded_cases());
        for (index, name) in WINDOW_OP_NAMES.iter().enumerate() {
            assert!(
                counts[index] > 0,
                "window operation {name} was never applied"
            );
        }
    }

    #[test]
    fn headroom_for_self_strict_grant_subtracts_only_self_quarantine() {
        let dev = "cuda:ord:0";
        let parent_state = LocalPhysicalState {
            healthy_backed_bytes: [2048, 0, 0, 0],
            issued_grants: vec![IssuedGrantSpec {
                grant_id: 7,
                device_key: Some(dev.to_owned()),
                strict_ceiling: true,
                authorized_bytes: [1024, 0, 0, 0],
                parent_backed_bytes: [512, 0, 0, 0],
                ..IssuedGrantSpec::default()
            }],
            ..LocalPhysicalState::default()
        };
        let parent_peer = PeerPhysicalRecord {
            pid: 100,
            instance_id: 1,
            device_key: Some(dev.to_owned()),
            topology: CrossProcessTopologyKind::Discrete,
            state: parent_state,
        };
        let self_state = LocalPhysicalState {
            healthy_backed_bytes: [256, 0, 0, 0],
            claim_grant: Some((1, 7)),
            ..LocalPhysicalState::default()
        };
        let claim_spec = WorkerGrantSpec {
            directory: PathBuf::from("/tmp/host-ledger-quarantine-unit"),
            parent_pid: 100,
            parent_instance_id: 1,
            grant_id: 7,
            device_key: Some(dev.to_owned()),
            strict_ceiling: true,
            authorized_bytes: [1024, 0, 0, 0],
            unified_accel_authorized: 0,
            commitment_version: 1,
        };
        let mk_quar = |instance_id: u64, handle_id: u64, bytes: u64| CrossProcessQuarantineRecord {
            owner_pid: 100 + instance_id as u32,
            instance_id,
            handle_id,
            owner_id: instance_id,
            domain: 0,
            slot_dom: 0,
            category: 0,
            device_key: Some(dev.to_owned()),
            bytes,
            unified_accel: false,
            reason: "unit test".to_owned(),
        };
        let self_quar = mk_quar(2, 1, 128);
        let peer_quar = mk_quar(3, 2, 384);

        let headroom = |quarantines: Vec<CrossProcessQuarantineRecord>| {
            CrossProcessSnapshot {
                peers: vec![parent_peer.clone()],
                quarantines,
            }
            .headroom_for_self(
                2,
                Some(dev),
                &self_state,
                Some(&claim_spec),
                CrossProcessPool::DiscreteDevice,
                8192,
                0,
                0,
            )
        };

        // Strict ceiling 1024 - self quarantine 128 - self backed 256 = 640 (peer 384 excluded).
        assert_eq!(headroom(vec![self_quar.clone(), peer_quar.clone()]), 640);
        // Only self quarantine still subtracts 128.
        assert_eq!(headroom(vec![self_quar]), 640);
        // Only peer quarantine leaves the strict grant ceiling at 1024 - 256 = 768.
        assert_eq!(headroom(vec![peer_quar]), 768);
    }
}
