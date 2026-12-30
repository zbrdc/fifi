//! The memory facts every plan reads, and the numbers every host plan shares.
//!
//! The engine reads one [`Facts`] per start and passes it to each stage of that start. It records
//! the host (`MemTotal`, `MemAvailable`, and remaining enclosing cgroup bytes). It also records
//! free and total card bytes, and free bytes for each directory a plan writes to. A plan uses the
//! given facts and never re-reads the machine. Thus two stages of one start cannot read the host in
//! two frames.
//!
//! The policy numbers of the host side also live here once. [`os_floor_of`] is the bytes the
//! OS keeps out of every plan. [`HOST_MARGIN_BYTES`] is the slack beyond that floor for a
//! plan that pins a store. A family supplies the byte costs of its own objects, never a floor
//! or a margin.

// The facts are read by the CUDA-build starts; the host build compiles them without a reader.
#![allow(dead_code, reason = "the CUDA-build starts read the facts")]

// The sampler reads the CUDA driver. The host and Mac builds compile the names the schedulers
// call as no-ops, so the schedulers keep one call path on every build.
pub(crate) mod accounting_report;
#[cfg(feature = "native-cuda")]
pub(crate) mod alloc_sampler;
#[cfg(not(feature = "native-cuda"))]
#[path = "alloc_sampler_host.rs"]
pub(crate) mod alloc_sampler;
pub(crate) mod card_short;
mod device;
pub(crate) mod elastic_arena;
pub(crate) mod fill;
// The host facts exist on every target: `/proc` and the cgroup tree on Linux, the unified memory
// of `unified` on a Mac.
mod host;
pub(crate) mod host_ledger;
pub(crate) mod hybrid_kv;
pub(crate) mod kv_expert_arbitrage;
pub(crate) mod layer_rung;
#[cfg(test)]
mod layer_rung_real_tests;
pub(crate) mod mlx_kv_plan;
pub(crate) mod moe_context;
pub(crate) mod moe_evict;
pub(crate) mod moe_heat;
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
pub(crate) mod paging_plan;
pub(crate) mod phase_residency;
pub(crate) mod quota;
pub(crate) mod residency_transition;
pub(crate) mod resource_cost;
pub(crate) mod resource_ledger;
pub(crate) mod streamed_admission;
pub(crate) mod tp_placement;
pub(crate) mod unified;

// The Mac half of the facts: unified-memory fractions, Metal's working set and the expert bytes
// of a checkpoint. Every item keeps the gating it has in `unified`.
#[allow(
    unused_imports,
    reason = "read by the MLX starts and the tests; a given build reads a subset"
)]
pub(crate) use unified::*;

pub(crate) use device::{DEVICE, expert_tier_headroom_for_total};
#[cfg(any(test, target_os = "macos"))]
#[allow(
    unused_imports,
    reason = "unified-memory builder input exercised on macOS and host unit tests"
)]
pub(crate) use resource_ledger::MacUnifiedLedgerInput;
#[allow(
    unused_imports,
    reason = "re-exported shared physical-resource accounting types read by metrics, worker, and slices"
)]
pub(crate) use resource_ledger::{
    CellPoolLedgerInput, CommittedAllocation, ExpertLedgerBinding, ExpertResidencyLedgerInput,
    ExpertTransientPeakGuard, IssueWorkerGrantInput, IssuedWorkerGrantGuard, LedgerReservation,
    LocalNvmeBudgetInput, LogicalReservation, MemoryTopology, OwnerLedgerSnapshot,
    PagedPoolLedgerInput, PhysicalMemoryDomain, PooledKvBackingSummary, PooledKvLedgerInput,
    PooledKvVmmTelemetryInput, PressureHeadroomSnapshot, ProductionLedgerTopology,
    ProgressiveKvLedgerInput, QuarantinedPhysicalRecord, RESOURCE_AUDIT_ENV, RESOURCE_AUDIT_SCHEMA,
    ResourceAccountingReport, ResourceCategory, ResourceLedger, ResourceLedgerSnapshot,
    ResourceLedgerVmmHooks, ResourceMetrics, ResourceOwnerId, ResourceOwnerKind,
    ResourceReserveError, ResourceSavingsAttribution, StepLayoutLedgerInput,
    parse_resource_audit_override, parse_tristate_switch, resolve_qualified_switch,
    resource_audit_enabled, resource_audit_enabled_for_path,
};

/// The host memory one more stored prefix entry may take now. It follows the admission rule for a
/// save ([`HostFacts::admit_payload`], against [`HostFacts::payload_spare`]). It uses
/// `MemAvailable` above the OS floor. Inside a binding cgroup, it is at most the cgroup room minus
/// the host margin. In a binding cgroup, the file cache left by a model read counts as free. On a
/// Mac, it is the unified-memory figure (free, inactive, and speculative pages the OS can give
/// without paging). Returns `None` for an unreadable host.
///
/// The one figure every disk tier reads for two decisions. It decides whether the host is short
/// enough for the store to spill to disk. It also decides whether a disk read may land. Thus a read
/// is admitted exactly where a save of the same entry is.
pub(crate) fn entry_room_bytes(label: &'static str) -> Option<u64> {
    #[cfg(test)]
    if let Some(host) = FAKE_HOST.with(|fake| fake.borrow().clone()) {
        return Some(host.payload_spare());
    }
    #[cfg(target_os = "macos")]
    {
        let _ = label;
        unified::available_memory_bytes()
    }
    #[cfg(not(target_os = "macos"))]
    {
        HostFacts::read(label, label)
            .ok()
            .map(|host| host.payload_spare())
    }
}

/// The bytes of snapshots a host store may hold with no planner-funded figure. It equals the
/// machine's memory minus the OS floor and minus the `resident` bytes the engine already holds. It
/// is also at most the room the enclosing cgroup leaves for a payload. [`HostFacts::admit_payload`]
/// admits saves against that same room. Thus a store never funds an entry that admission then
/// refuses. Returns `None` for unknown machine memory.
pub(crate) fn host_store_budget(resident: u64) -> Option<u64> {
    let total = physical_memory_bytes()?;
    let host = {
        #[cfg(test)]
        let fake = FAKE_HOST.with(|fake| fake.borrow().clone());
        #[cfg(not(test))]
        let fake: Option<HostFacts> = None;
        fake.or_else(|| HostFacts::read("kv disk", "kv disk").ok())
    };
    let cgroup = host.and_then(|host| host.cgroup_payload_room());
    Some(host_store_budget_of(total, resident, cgroup))
}

#[cfg(test)]
thread_local! {
    /// The host facts a test makes [`host_store_budget`] and [`entry_room_bytes`] read instead of
    /// this machine's.
    pub(crate) static FAKE_HOST: std::cell::RefCell<Option<HostFacts>> =
        const { std::cell::RefCell::new(None) };
}

/// [`host_store_budget`] of a machine with `total` bytes, `resident` bytes held, and `cgroup` bytes
/// of room left by its cgroup. Use `None` for no binding limit.
pub(crate) fn host_store_budget_of(total: u64, resident: u64, cgroup: Option<u64>) -> u64 {
    let host = total
        .saturating_sub(os_floor_of(total))
        .saturating_sub(resident);
    cgroup.map_or(host, |room| host.min(room))
}

/// The bytes this process holds resident now (its resident set, which counts pinned buffers).
/// Returns zero for unreadable bytes.
pub(crate) fn process_resident_bytes() -> u64 {
    HostFacts::read("kv disk", "kv disk")
        .map(|host| host.process_resident())
        .unwrap_or(0)
}

#[allow(unused_imports, reason = "the name a caller matches a provenance on")]
pub(crate) use host::{HostFacts, Provenance};
#[allow(
    unused_imports,
    reason = "re-exported for host-ledger worker grants and canonical device keys"
)]
pub(crate) use host_ledger::{
    CrossProcessQuarantineRecord, EngineWindowToken, HOST_LEDGER_STAGE_KEY_ENV, HOST_LEDGER_VAR,
    HOST_LEDGER_WORKER_GRANT_ENV, HostLedger, LoadWindowGuard, WorkerGrantSpec,
    canonical_gpu_device_key, decode_worker_grant_env,
};

use std::path::{Path, PathBuf};

use crate::EngError;

/// One gibibyte.
pub(crate) const GIB: u64 = 1 << 30;

/// The smallest OS floor, bytes.
const MIN_OS_FLOOR_BYTES: u64 = 8 * GIB;

/// The slack a plan that pins a host store keeps free beyond the OS floor. This slack keeps the
/// plan off the limit. Before this single rule, the expert caches kept 2 GiB.
pub(crate) const HOST_MARGIN_BYTES: u64 = 2 * GIB;

/// Host bytes kept free beside the CUDA stream banks for the temporary prefetch buffer
/// and allocator overhead.
pub(crate) const CUDA_HOST_STAGING_RESERVE: u64 = 256 << 20;

/// Host DMA ring slot count (`RING_DEPTH * RING_BATCH`) shared by `UngatedExpertStore` and
/// admission geometry.
pub(crate) const CUDA_UNGATED_RING_SLOTS: u64 = 16;

/// The flat headroom an admission of one host object keeps free beside it. Host objects are a
/// mapped expert set, a saved prefix, or the tiered path's scratch and heap. These admissions
/// keep no OS floor yet. Moving them under [`os_floor_of`] changes what they admit, so that is
/// its own change.
pub(crate) const HOST_HEADROOM_BYTES: u64 = GIB;

/// Unpinned host headroom reserved on top of [`HostFacts::payload_spare`] before admitting lazy
/// pinned host-RAM expert slabs (two host margins = 4 GiB).
pub(crate) const PINNED_EXPERT_CACHE_EXTRA_HEADROOM_BYTES: u64 = 2 * HOST_MARGIN_BYTES;

/// The bytes the OS keeps out of every host plan: a tenth of physical memory. It is never under
/// 8 GiB and never over a quarter of physical memory. This cap leaves room for a store on a small
/// host. An 8 GiB host keeps 2 GiB, and a 16 GiB host keeps 4 GiB. A 32 GiB host keeps 8 GiB, and a
/// 62 GiB host keeps 8 GiB. The host guard, every family's host plan, and the facts' `spare` all
/// read this one floor.
pub(crate) fn os_floor_of(total: u64) -> u64 {
    total
        .div_ceil(10)
        .max(MIN_OS_FLOOR_BYTES)
        .min(total / MAX_OS_FLOOR_SHARE)
}

/// The floor is at most this fraction (one over) of physical memory: a quarter.
const MAX_OS_FLOOR_SHARE: u64 = 4;

/// The machine as a host plan reads it: `MemTotal`, the budget (`available`: `MemAvailable`
/// clamped by every cgroup ancestor's remaining bytes) and the bytes of the budget kept back.
///
/// `floor` is what a plan with its own process terms (heap, margin, staging) keeps back. It is the
/// OS floor while the host binds, and nothing while a cgroup binds. The cgroup already fences the
/// process off from the host. `payload_spare` is what a plan that charges only a payload may spend.
/// It equals the same budget minus its floor, plus the host margin for a binding cgroup. Both come
/// from one [`HostFacts`], so a plan and the guard that checks it agree.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct HostMemory {
    pub(crate) total: u64,
    pub(crate) available: u64,
    floor: u64,
    payload_spare: u64,
}

impl HostMemory {
    /// The memory of one start's host facts: the figures the guard admits against.
    pub(crate) fn of(host: &HostFacts) -> Self {
        Self {
            total: host.total(),
            available: host.budget(),
            floor: host.kept_back(),
            payload_spare: host.payload_spare_unreserved(),
        }
    }

    /// A memory with a floor read elsewhere (the report path carries it from the host facts).
    pub(crate) fn with_floor(total: u64, available: u64, floor: u64) -> Self {
        let payload_spare = available.saturating_sub(floor);
        Self {
            total,
            available,
            floor,
            payload_spare,
        }
    }

    /// A memory from a probed pair `(MemTotal, budget)` with no cgroup knowledge. This takes the
    /// host as the binding limit and keeps back the whole OS floor.
    pub(crate) fn from_pair(total: u64, available: u64) -> Self {
        Self::with_floor(total, available, os_floor_of(total))
    }

    /// The bytes of the budget a plan with its own process terms keeps back.
    pub(crate) fn os_floor(&self) -> u64 {
        self.floor
    }

    /// The bytes a payload-only admission may spend.
    pub(crate) fn payload_spare(&self) -> u64 {
        self.payload_spare
    }
}

/// The card's memory as read at one moment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CardFacts {
    pub(crate) free: u64,
    pub(crate) total: u64,
}

/// The free bytes of the filesystem that holds a directory.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct DiskFacts {
    pub(crate) dir: PathBuf,
    /// `None` for an unreadable filesystem.
    pub(crate) free: Option<u64>,
}

/// The free bytes of the filesystem that holds `dir`, probed through the nearest existing ancestor.
/// A cache directory that does not exist yet lives on its parent's filesystem.
pub(crate) fn free_bytes(dir: &Path) -> Option<u64> {
    let mut probe = dir;
    while !probe.exists() {
        probe = probe.parent()?;
    }
    let stat = rustix::fs::statvfs(probe).ok()?;
    stat.f_bavail.checked_mul(stat.f_frsize)
}

/// The facts of one start. Read once, then lent to every stage.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Facts {
    pub(crate) host: HostFacts,
    pub(crate) card: Option<CardFacts>,
    pub(crate) disks: Vec<DiskFacts>,
}

impl Facts {
    /// The facts with the host read from the machine and no card or disk yet.
    pub(crate) fn read(label: &'static str, root_label: &'static str) -> Result<Self, EngError> {
        Ok(Self::with_host(HostFacts::read(label, root_label)?))
    }

    /// The facts of one start's first moment: the host and the card read together. Thus a plan
    /// that sizes both reads one snapshot of both. `card` returns the card's `(free, total)` bytes.
    /// The one CUDA query stays in the caller, and this module holds no CUDA type.
    pub(crate) fn read_card(
        (label, root_label): (&'static str, &'static str),
        card: Result<(u64, u64), EngError>,
    ) -> Result<Self, EngError> {
        let host = HostFacts::read(label, root_label)?;
        let (free, total) = card?;
        Ok(Self::with_host(host).with_card(free, total))
    }

    /// The card's free bytes, or 0 for no card read.
    pub(crate) fn card_free(&self) -> u64 {
        self.card.map_or(0, |card| card.free)
    }

    /// The card's total bytes, or 0 for no card read.
    pub(crate) fn card_total(&self) -> u64 {
        self.card.map_or(0, |card| card.total)
    }

    /// The facts around a host that is already read (or built by a test).
    pub(crate) fn with_host(host: HostFacts) -> Self {
        Self {
            host,
            card: None,
            disks: Vec::new(),
        }
    }

    /// Adds the card's free and total bytes.
    pub(crate) fn with_card(mut self, free: u64, total: u64) -> Self {
        self.card = Some(CardFacts { free, total });
        self
    }

    /// Adds the free bytes of the filesystem that holds `dir`.
    pub(crate) fn with_disk(mut self, dir: &Path) -> Self {
        self.disks.push(DiskFacts {
            dir: dir.to_path_buf(),
            free: free_bytes(dir),
        });
        self
    }

    /// The free bytes read for an added and readable `dir`.
    pub(crate) fn disk_free(&self, dir: &Path) -> Option<u64> {
        self.disks
            .iter()
            .find(|disk| disk.dir == dir)
            .and_then(|disk| disk.free)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SPELLING_OF_THE_FLOOR_RULE: &str = concat!(".div_ceil(", "10).max(");

    #[test]
    fn the_floor_is_a_tenth_never_under_eight_gib_and_never_over_a_quarter() {
        // (total GiB, floor bytes): a quarter below 32 GiB, 8 GiB from 32 to 80 GiB, a tenth above.
        for (total_gib, floor) in [
            (8u64, 2 * GIB),
            (16, 4 * GIB),
            (24, 6 * GIB),
            (32, 8 * GIB),
            (62, 8 * GIB),
            (80, 8 * GIB),
            (128, (128 * GIB).div_ceil(10)),
        ] {
            assert_eq!(os_floor_of(total_gib * GIB), floor, "{total_gib} GiB host");
        }
        assert_eq!(os_floor_of(0), 0);
        assert_eq!(os_floor_of(u64::MAX), u64::MAX.div_ceil(10));
    }

    #[test]
    fn a_cgroup_limit_bounds_the_host_store_budget_to_what_the_save_admission_admits() {
        // The admission reads the process-global test window credit. Hold the ledger
        // test lock so a concurrent window test cannot lend this assertion its
        // materialized bytes and relax the one-byte-over refusal.
        let _serialized = super::host_ledger::TEST_LOCK
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        let text = "MemTotal: 67108864 kB\nMemAvailable: 62914560 kB\n";
        let total = 64 * GIB;
        let floor = os_floor_of(total);

        // No cgroup limit: the machine's figure, as before.
        let free = HostFacts::from_meminfo("test", text, None).unwrap();
        assert_eq!(free.cgroup_payload_room(), None);
        let unlimited = host_store_budget_of(total, GIB, free.cgroup_payload_room());
        assert_eq!(unlimited, total - floor - GIB);

        // A fake 12 GiB cgroup remainder: the budget is the cgroup's room, not the host's.
        let fenced = HostFacts::from_meminfo("test", text, Some(12 * GIB)).unwrap();
        let room = fenced.cgroup_payload_room().expect("a limit binds");
        assert_eq!(room, 12 * GIB - HOST_MARGIN_BYTES);
        let budget = host_store_budget_of(total, GIB, Some(room));
        assert_eq!(budget, room);
        assert!(
            budget < unlimited,
            "the host figure over-counts under a cgroup"
        );

        // The save admission takes exactly what the budget funds and refuses one byte more.
        assert!(fenced.admit_payload(budget, "a stored entry").is_ok());
        assert!(fenced.admit_payload(budget + 1, "a stored entry").is_err());
        assert!(fenced.admit_payload(unlimited, "a stored entry").is_err());

        // A cgroup roomier than the host leaves the host figure binding.
        let roomy = HostFacts::from_meminfo("test", text, Some(200 * GIB)).unwrap();
        assert_eq!(
            host_store_budget_of(total, GIB, roomy.cgroup_payload_room()),
            unlimited
        );

        // A cgroup nearly full leaves nothing, never an underflow.
        let full = HostFacts::from_meminfo("test", text, Some(GIB)).unwrap();
        assert_eq!(
            host_store_budget_of(total, 0, full.cgroup_payload_room()),
            0
        );
    }

    #[test]
    fn facts_floor_and_spare_follow_the_one_rule() {
        let text = "MemTotal: 65011712 kB\nMemAvailable: 33554432 kB\n";
        let host = HostFacts::from_meminfo("test", text, Some(20 * GIB)).unwrap();
        let facts = Facts::with_host(host).with_card(20 * GIB, 24 * GIB);
        assert_eq!(facts.host.os_floor(), os_floor_of(facts.host.total()));
        assert_eq!(facts.host.budget(), 20 * GIB, "the cgroup clamps the host");
        assert_eq!(
            facts.host.spare(),
            20 * GIB,
            "the cgroup binds, so no floor inside it"
        );
        assert_eq!(
            facts.card,
            Some(CardFacts {
                free: 20 * GIB,
                total: 24 * GIB
            })
        );
    }

    #[test]
    fn a_disk_fact_is_read_through_the_nearest_existing_ancestor() {
        let dir = tempfile::tempdir().unwrap();
        let missing = dir.path().join("not").join("yet");
        let text = "MemTotal: 65011712 kB\nMemAvailable: 33554432 kB\n";
        let host = HostFacts::from_meminfo("test", text, None).unwrap();
        let facts = Facts::with_host(host)
            .with_disk(dir.path())
            .with_disk(&missing);
        let there = facts.disk_free(dir.path()).expect("the directory exists");
        assert!(there > 0);
        // The two reads are two moments of one filesystem: equal up to what other writers do
        // between them.
        let through_ancestor = facts.disk_free(&missing).expect("the ancestor exists");
        assert!(
            there.abs_diff(through_ancestor) < GIB,
            "{there} {through_ancestor}"
        );
        assert_eq!(facts.disk_free(Path::new("/never/added")), None);
    }

    fn rust_files(dir: &Path, found: &mut Vec<PathBuf>) {
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                rust_files(&path, found);
            } else if path.extension().is_some_and(|extension| extension == "rs") {
                found.push(path);
            }
        }
    }

    /// The floor rule is spelled in exactly one place. A second copy is how a plan and the guard
    /// that checks it came to disagree about the same RAM.
    #[test]
    fn the_floor_rule_is_written_once_in_the_engine() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let mut files = Vec::new();
        rust_files(&root, &mut files);
        let mut spellings = Vec::new();
        for file in files {
            // Whitespace-blind: a formatter may split the chained calls over lines.
            let text: String = std::fs::read_to_string(&file)
                .unwrap()
                .split_whitespace()
                .collect();
            let count = text.matches(SPELLING_OF_THE_FLOOR_RULE).count();
            if count > 0 {
                spellings.push((file.strip_prefix(&root).unwrap().to_path_buf(), count));
            }
        }
        assert_eq!(
            spellings,
            vec![(PathBuf::from("family/mem/mod.rs"), 1)],
            "{spellings:?}"
        );
    }

    /// One reader of the host: nothing outside `family/mem` opens `/proc/meminfo` or a cgroup
    /// file in production code (tests and benches read their own fixtures). A second reader is a
    /// second rule for an unverifiable tree and a second floor for the same RAM.
    #[test]
    fn nothing_outside_the_facts_reads_meminfo_or_the_cgroup_tree() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let mut files = Vec::new();
        rust_files(&root, &mut files);
        let needles = [
            "\"/proc/meminfo\"",
            "\"/sys/fs/cgroup\"",
            "\"memory.max\"",
            "\"memory.current\"",
            "\"cgroup.procs\"",
        ];
        let mut found = Vec::new();
        for file in files {
            let relative = file.strip_prefix(&root).unwrap().to_path_buf();
            let name = relative.to_string_lossy().to_string();
            if relative.starts_with("family/mem") || name.contains("test") || name.contains("bench")
            {
                continue;
            }
            let text = std::fs::read_to_string(&file).unwrap();
            for (number, line) in text.lines().enumerate() {
                if !line.trim_start().starts_with("//") && needles.iter().any(|n| line.contains(n))
                {
                    found.push(format!("{name}:{}: {}", number + 1, line.trim()));
                }
            }
        }
        assert!(found.is_empty(), "{found:#?}");
    }
}
