//! The on-disk tier of a family's prefix store holds saved prefixes that outlive a restart and host
//! memory eviction. Every family that wires it shares this module. A family supplies its load
//! identity (`LoadIdentity`), byte layout in its slab (`SlabLayout`), and calls into its own prefix
//! store. From here it takes the policy (spill timing, stop wait time, quota, and directory)
//! and the files.
//!
//! An entry holds zero or more fixed-state objects, such as the recurrent state of a hybrid model.
//! One or more attention-layer objects follow them: whole-prefix `Pages` or block-aligned
//! `PageChunk` position frames. Identical objects within an entry or across entries are stored once
//! under their content digest.
//!
//! This module is host-only and holds no CUDA type, so its tests run without the card. An entry is
//! a sequence of byte objects under the record envelope of `expert_bank::disk_store`, with
//! fixed-state objects before attention-layer page objects. Each object is staged, fsynced,
//! and linked under a content name. Publishing renames a manifest carrying the exact tokens, the
//! load identity, and a CRC32C and SHA256 per object. A read verifies every byte before returning
//! `Ok`. Thus a truncated, flipped, or foreign entry is a typed miss and never state.
//!
//! One process owns a cache directory via an advisory lock on `LOCK`. One writer thread streams
//! chunks to disk behind the request path, and one in-memory index answers lookups. The byte quota
//! covers manifests and objects. The least recently used entry goes first.

mod config;
pub(crate) mod cost;
pub(crate) mod cost_model;
mod host_store;
#[cfg(any(
    test,
    all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64")
))]
mod rows;
mod slab;
mod tier;

pub(crate) use config::KV_CACHE_DEFAULT_ON;
pub use config::{KvCacheOptions, KvCacheSettings};
#[cfg(test)]
pub(crate) use host_store::AsyncPromoteStart;
#[cfg(all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64"))]
pub(crate) use host_store::bounded_by_cap;
pub(crate) use host_store::default_host_budget;
#[allow(
    unused_imports,
    reason = "re-exported for MLX and Gemma4/Qwen3.6 kv_tier callers"
)]
pub(crate) use host_store::object_per_part;
pub(crate) use host_store::{
    AsyncDiskOwner, DiskOwner, DiskParts, HostFamily, HostStoreDisk, SnapshotView, VecFamily,
    alloc_zeroed_bytes, held_of, place_in_vec, plan_explicit_origin, plan_tier, plan_tier_explicit,
    restore_tier, vec_landing,
};
#[cfg(all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64"))]
pub(crate) use rows::{cut_rows, pad_rows};
#[allow(
    unused_imports,
    reason = "re-exported for incremental MLX and Metal sparse readback callers"
)]
pub(crate) use slab::SparseCanonicalSlot;
pub(crate) use slab::{DEFAULT_FRAME_ROWS, ObjectRole, Put, Run, SlabLayout, effective_frame_rows};
pub(crate) use tier::{
    AdaptivePumpInputs, DRAIN_OUTCOME_PREFIX, DiskTier, DrainOutcome, Held, Hit, PUMP_EMIT_BYTES,
    PUMP_IDLE_BYTES, PumpPhase, Reason, SlotBytes, adaptive_pump_budget, adaptive_pump_enabled,
    host_memory_is_short, restore_report, retry_while_removed, start_line,
};

use crate::EngError;
use crate::family::expert_bank::{
    disk_store::{
        self, Dependency, DiskMiss, DiskRoot, FixedState, H32, H64, Identity, Manifest,
        PageVersion, Provenance, RingOrigin, SaveLattice,
    },
    host_tier::{ODirectRing, SECTOR},
};
use std::{
    collections::{HashMap, HashSet},
    num::{NonZeroU64, NonZeroUsize},
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex, MutexGuard,
        atomic::{AtomicBool, AtomicUsize, Ordering},
        mpsc::{self, Receiver, Sender, SyncSender, TrySendError},
    },
    thread::JoinHandle,
    time::{Duration, Instant},
};

/// Entries below this many committed positions are not written: a prefill of fewer tokens costs
/// about what reading the fixed DeltaNet state does.
pub(crate) const MIN_POSITIONS: usize = 1_024;
/// Subdirectory under a resolved `--kv-cache` directory where Honeycomb spills evicted blocks for
/// an unset `FIFI_HONEYCOMB_NVME_DIR`.
pub(crate) const HONEYCOMB_PARK_SUBDIR: &str = "honeycomb-park";
/// Prefix of the Honeycomb slab files in [`HONEYCOMB_PARK_SUBDIR`].
#[cfg_attr(not(unix), allow(dead_code))]
pub(crate) const HONEYCOMB_SLAB_PREFIX: &str = "fifi-session-park-";
/// Sidecar lock that serializes slab-directory sweeps and opens.
#[cfg_attr(not(unix), allow(dead_code))]
pub(crate) const SLAB_SWEEP_LOCK_FILE: &str = ".fifi-slab-sweep.lock";
/// Ledger of slab files a process failed to unlink. The next open retries it before sweeping.
#[cfg_attr(not(unix), allow(dead_code))]
pub(crate) const SLAB_UNLINK_LEDGER_FILE: &str = ".fifi-unreclaimed.tsv";
/// The largest share of the cache directory's free space the default quota takes, as a divisor.
pub(crate) const QUOTA_FREE_DIVISOR: u64 = 4;
/// The default quota never exceeds this many bytes.
pub(crate) const QUOTA_CAP_BYTES: u64 = 64 << 30;
/// Below this quota the default plan keeps the tier off: not even three 128K entries would fit.
pub(crate) const QUOTA_FLOOR_BYTES: u64 = 4 << 30;
/// The smallest quota an operator may set: one 32K entry and room to write the next.
pub(crate) const QUOTA_EXPLICIT_MIN_BYTES: u64 = 1 << 30;
/// One read or write chunk, in bytes. A multiple of the sector.
pub(crate) const CHUNK_BYTES: usize = 8 << 20;
/// Free space the cache filesystem must keep beyond an entry's bytes. The cache skips any write
/// that would leave less, so it never takes the last bytes of a shared disk.
pub(crate) const MIN_FREE_RESERVE: u64 = crate::family::mem::DEVICE.disk_free_reserve;
/// The rows the envelope hashes in one block: a property of the envelope, not of a family.
const BLOCK_ROWS: u64 = 256;
/// High-bit tag applied to `ObjectRole::Pages` layer indices in mixed `Pages` + `PageChunk`
/// manifests, such as sliding-window + full-attention hybrids. Whole-layer windowed objects
/// thus never collide with framed `PageChunk` layer indices during incremental reuse.
const WHOLE_LAYER_PAGE_FLAG: u32 = 0x8000_0000;
/// Bytes the start-up probe writes to time the disk.
const PROBE_BYTES: usize = 8 << 20;
/// Chunks queued between the engine thread and the writer (`8 * 8 MiB = 64 MiB` ceiling so
/// healthy prefill/idle pumps saturate NVMe without stalling, while decode/pressure pumps only
/// push `1..=4 MiB`).
const WRITER_QUEUE: usize = 8;

const SCOPE_SEED: &[u8] = b"fifi-kv-scope-v1\0";
const BILLING_SEED: &[u8] = b"fifi-kv-billing-v1\0";
const LOCK_FILE: &str = "LOCK";
const MARKER_FILE: &str = "CACHE.json";
const PROBE_CACHE_FILE: &str = ".direct-probe-cache.json";
const PROBE_CACHE_TTL_VAR: &str = "FIFI_KV_CACHE_PROBE_TTL_SECS";
const DEFAULT_PROBE_CACHE_TTL_SECS: u64 = 900;
const PROBE_DEGRADED_COOLDOWN_VAR: &str = "FIFI_KV_CACHE_DEGRADED_COOLDOWN_SECS";
const DEFAULT_PROBE_DEGRADED_COOLDOWN_SECS: u64 = 60;
const PROBE_SECTOR_WARN_MS_VAR: &str = "FIFI_KV_CACHE_SECTOR_WARN_MS";
/// Experimental starting threshold (ms) for single-sector O_DIRECT verification latency before
/// invalidating a healthy cached probe and re-measuring live storage. Override with
/// `FIFI_KV_CACHE_SECTOR_WARN_MS` (`0` disables absolute latency-triggered re-probing).
const DEFAULT_PROBE_SECTOR_WARN_MS: f64 = 50.0;
const PROBE_SECTOR_REL_MULT_VAR: &str = "FIFI_KV_CACHE_SECTOR_REL_MULT";
/// Experimental multiplier above the drive's persisted healthy sector-verify baseline EWMA
/// before flagging relative storage contention (`0` disables relative contention detection).
const DEFAULT_PROBE_SECTOR_REL_MULT: f64 = 10.0;
const PROBE_SECTOR_REL_FLOOR_MS_VAR: &str = "FIFI_KV_CACHE_SECTOR_REL_FLOOR_MS";
/// Minimum latency floor (ms) for relative sector-verify contention detection so sub-millisecond
/// NVMe jitter never causes false positives (`max(floor, baseline * mult)`).
const DEFAULT_PROBE_SECTOR_REL_FLOOR_MS: f64 = 5.0;
/// EWMA smoothing factor for the persisted healthy single-sector verification latency baseline.
const SECTOR_BASELINE_EWMA_ALPHA: f64 = 0.25;
/// Minimum healthy sector-verify samples required before relative contention detection arms.
const SECTOR_BASELINE_MIN_SAMPLES: u32 = 2;
const PROBE_CACHE_VERSION: u32 = 3;
/// Minimum sustained save payload (4 MiB) before persisting observed write throughput into the
/// device profile, so tiny metadata/test saves do not skew sustained write calibration.
const PROFILE_WRITE_MIN_BYTES: u64 = 4 << 20;
/// EWMA smoothing factor for persisted observed sustained write throughput.
const PROFILE_WRITE_EWMA_ALPHA: f64 = 0.30;
/// Minimum interval (seconds) between routine profile re-writes absent a >= 10% throughput shift
/// or a degradation-state change.
const PROFILE_PERSIST_MIN_INTERVAL_SECS: u64 = 10;
/// Minimum startup probe throughput (100 MiB/s) required to report a drive healthy for default-on
/// and to persist a healthy startup seed in `.direct-probe-cache.json`.
pub(super) const HEALTHY_DEFAULT_PROBE_FLOOR_BPS: f64 = 100.0 * 1024.0 * 1024.0;

fn sha256(parts: &[&[u8]]) -> [u8; 32] {
    let mut hasher = crate::digest::FastSha256::new();
    for part in parts {
        hasher.update(&(part.len() as u64).to_le_bytes());
        hasher.update(part);
    }
    hasher.finalize()
}

/// Which save point wrote an entry. The manifest stores it as `capture_kind`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Capture {
    Tip,
    Periodic,
}

impl Capture {
    fn name(self) -> &'static str {
        match self {
            Capture::Tip => "tip",
            Capture::Periodic => "periodic",
        }
    }

    fn of(name: &str) -> Self {
        if name == "tip" {
            Capture::Tip
        } else {
            Capture::Periodic
        }
    }
}

/// The version of the numeric recipe that produces an entry's state: kernels, precision,
/// and arithmetic order. It enters the namespace of every entry. Changing it makes old entries
/// unreachable rather than restoring state the current kernels would not produce. Bump it for any
/// change that can change a prefill's output bits. Examples include a kernel rewrite, a different
/// accumulation order, a new KV storage format, or a new quantisation of cached state. Changes
/// that leave the output bits alone need no bump.
pub(crate) const NUMERIC_RECIPE_VERSION: u32 = 1;

/// What a looped-depth load walks: `passes` over the layers `core.0..=core.1` and the digest
/// of the adapter (the trained per-pass tensors). That digest is empty for a load without an
/// adapter. The stock walk is one pass over no core with no adapter.
///
/// A non-stock descriptor belongs to a load's execution-state compatibility, never to its weight
/// residency. The base weights hold the same bytes at every depth. A residency holder therefore
/// keys on [`LoadIdentity::weights`] alone, so a depth change reloads nothing. A stock
/// descriptor renders no identity text. A stock load thus keeps its identity from before this
/// contract existed.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct RecurrenceDescriptor {
    pub(crate) passes: usize,
    /// The first and last layer of the looped core, inclusive.
    pub(crate) core: (usize, usize),
    /// SHA-256 of the adapter tensors (empty for a load without one).
    pub(crate) adapter: String,
}

impl RecurrenceDescriptor {
    pub(crate) fn stock() -> Self {
        Self {
            passes: 1,
            core: (0, 0),
            adapter: String::new(),
        }
    }

    /// One pass and no adapter: the descriptor of every load that is not looped.
    pub(crate) fn is_stock(&self) -> bool {
        self.passes == 1 && self.adapter.is_empty()
    }

    /// The identity text of a non-stock descriptor (empty for a stock one).
    pub(crate) fn describe(&self) -> String {
        if self.is_stock() {
            return String::new();
        }
        format!(
            "loop passes={} core={}..={} adapter={}",
            self.passes,
            self.core.0,
            self.core.1,
            if self.adapter.is_empty() {
                "none"
            } else {
                &self.adapter
            }
        )
    }
}

/// What a cache entry was built under. Two loads that differ in any field never share an entry. The
/// identity carries three separable facts. First is the immutable base-weight residency identity
/// (`weights`), keyed on by every weight holder without depth or adapter. Second is the adapter
/// identity (the digest inside `recurrence`). Third is the execution-state compatibility, including
/// the numeric path and per-visit layout.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct LoadIdentity {
    /// The weights digest of the loader (`PrefixIdentity::weights`).
    pub(crate) weights: String,
    pub(crate) tokenizer: String,
    pub(crate) template: String,
    /// The numeric path of the prefill, as text (the KV format).
    pub(crate) numeric_path: String,
    /// The capacity-independent shape of an entry (layer counts, state sizes, KV geometry).
    pub(crate) layout: String,
    /// The family and backend that wrote the entry, its saved-state schema, its payload byte
    /// layout, and its token-position rule. Each names a contract. Only a load that names the same
    /// contract reads the entry.
    pub(crate) family: FamilyContract,
    /// Optional canonical tenant or trusted shared-namespace scope (empty for unscoped loads).
    pub(crate) tenant_scope: String,
    /// The looped-depth walk the entry was built under (stock for every unlooped load).
    pub(crate) recurrence: RecurrenceDescriptor,
}

/// The parts of an entry's identity that a family fixes by its code, not by the checkpoint.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct FamilyContract {
    pub(crate) adapter: &'static str,
    pub(crate) backend: &'static str,
    pub(crate) snapshot_schema: &'static str,
    pub(crate) payload_abi: &'static str,
    pub(crate) position_policy: &'static str,
    /// How the family renders a prompt (`chat`): part of what an entry's tokens mean.
    pub(crate) render_mode: &'static str,
}

impl LoadIdentity {
    /// Constructs a load identity from explicit model/text/contract fields with no tenant scope.
    pub(crate) fn unscoped(
        weights: impl Into<String>,
        tokenizer: impl Into<String>,
        template: impl Into<String>,
        numeric_path: impl Into<String>,
        layout: impl Into<String>,
        family: FamilyContract,
    ) -> Self {
        Self {
            weights: weights.into(),
            tokenizer: tokenizer.into(),
            template: template.into(),
            numeric_path: numeric_path.into(),
            layout: layout.into(),
            family,
            tenant_scope: String::new(),
            recurrence: RecurrenceDescriptor::stock(),
        }
    }

    /// Constructs a load identity bound to a [`crate::family::session::PrefixIdentity`],
    /// preserving any canonical tenant/namespace carried in `identity.tenant`.
    #[cfg_attr(not(any(test, feature = "native-cuda")), allow(dead_code))]
    pub(crate) fn from_prefix(
        identity: &crate::family::session::PrefixIdentity,
        numeric_path: impl Into<String>,
        layout: impl Into<String>,
        family: FamilyContract,
    ) -> Self {
        Self {
            weights: identity.weights.to_string(),
            tokenizer: identity.tokenizer.to_string(),
            template: identity.template.to_string(),
            numeric_path: numeric_path.into(),
            layout: layout.into(),
            family,
            tenant_scope: identity.tenant.to_string(),
            recurrence: RecurrenceDescriptor::stock(),
        }
    }

    /// Returns a copy bound to explicit canonical `tenant_scope` (empty unscopes).
    pub(crate) fn with_tenant_scope(&self, tenant_scope: impl Into<String>) -> Self {
        let mut copy = self.clone();
        copy.tenant_scope = tenant_scope.into();
        copy
    }

    /// Returns a copy built under `recurrence`. The base-weight identity does not change.
    #[cfg_attr(
        not(any(test, feature = "native-cuda")),
        allow(dead_code, reason = "read by the step disk tier and host tests")
    )]
    pub(crate) fn with_recurrence(&self, recurrence: RecurrenceDescriptor) -> Self {
        let mut copy = self.clone();
        copy.recurrence = recurrence;
        copy
    }

    /// False for any missing digest. Such a load must not read or write the cache.
    pub(crate) fn is_complete(&self) -> bool {
        [&self.weights, &self.tokenizer, &self.template]
            .iter()
            .all(|digest| !digest.is_empty())
            && !self.numeric_path.is_empty()
            && !self.layout.is_empty()
    }

    /// The namespace of every entry of this load. Two loads share an entry only for
    /// equal namespaces.
    pub(crate) fn namespace(&self) -> [u8; 32] {
        self.record().namespace()
    }

    fn record(&self) -> Identity {
        let digest =
            |tag: &str, text: &str| H64::from_digest(sha256(&[tag.as_bytes(), text.as_bytes()]));
        let position_policy_digest = if self.tenant_scope.is_empty() {
            digest("position", self.family.position_policy)
        } else {
            H64::from_digest(sha256(&[
                b"position",
                b"\0fifi-tenant-scope-v1\0",
                self.tenant_scope.as_bytes(),
                b"\0",
                self.family.position_policy.as_bytes(),
            ]))
        };
        let recurrence = match self.recurrence.describe() {
            text if text.is_empty() => String::new(),
            text => format!("; {text}"),
        };
        Identity {
            model_digest: digest("model", &self.weights),
            weight_layout_digest: digest("layout", &self.layout),
            tokenizer_digest: digest("tokenizer", &self.tokenizer),
            template_digest: digest("template", &self.template),
            adapter_id: self.family.adapter.to_owned(),
            backend_id: self.family.backend.to_owned(),
            snapshot_schema: self.family.snapshot_schema.to_owned(),
            payload_abi: self.family.payload_abi.to_owned(),
            numeric_recipe_digest: digest(
                "numeric",
                &format!(
                    "recipe-v{NUMERIC_RECIPE_VERSION}; {}{recurrence}",
                    self.numeric_path
                ),
            ),
            position_policy_digest,
            render_mode: self.family.render_mode.to_owned(),
            kv_layout_digest: digest("kv-layout", &self.layout),
        }
    }
}

/// One entry to write: the exact tokens of the key and the sizes of its objects in order.
pub(crate) struct WriteSpec {
    /// The key: `positions + 1` tokens, the last one pending.
    pub(crate) tokens: Vec<u32>,
    pub(crate) capture: Capture,
    /// Byte length of every object, in the order the chunks arrive.
    pub(crate) object_bytes: Vec<u64>,
    /// What each object holds, in the same order: the manifest names fixed state and pages by it.
    pub(crate) object_roles: Vec<ObjectRole>,
    /// Optional per-object verified on-disk [`Dependency`] already persisted by an earlier prefix
    /// entry of this load (`len == 0` or `len == object_bytes.len()`). Reused objects skip device
    /// readback, staging, hashing, and NVMe writes while staying pinned against LRU eviction.
    pub(crate) reused_objects: Vec<Option<Dependency>>,
}

impl WriteSpec {
    fn positions(&self) -> u64 {
        self.tokens.len() as u64 - 1
    }

    fn new_payload_bytes(&self) -> u64 {
        self.object_bytes
            .iter()
            .enumerate()
            .filter(|(i, _)| {
                self.reused_objects
                    .get(*i)
                    .and_then(|dep| dep.as_ref())
                    .is_none()
            })
            .map(|(_, &bytes)| bytes)
            .sum()
    }
}

/// Why a save was not started.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum WriteSkip {
    /// An entry with these exact tokens is already stored (its use order is refreshed).
    Present,
    /// The entry would not fit the quota even with every other entry gone.
    OverQuota { need: u64, quota: u64 },
    /// The filesystem has too little free space left for the entry and the reserve.
    DiskLow { free: u64, need: u64 },
    /// The entry is too short to repay a disk read.
    Short,
    /// The spec has no tokens or no objects.
    Invalid,
    /// The writer thread is gone.
    WriterDown,
}

impl std::fmt::Display for WriteSkip {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            WriteSkip::Present => f.write_str("an entry with these tokens is stored"),
            WriteSkip::OverQuota { need, quota } => {
                write!(f, "the entry needs {need} B, the quota is {quota} B")
            }
            WriteSkip::DiskLow { free, need } => write!(
                f,
                "{free} B free on the cache filesystem is under the {need} B the entry needs and the {MIN_FREE_RESERVE} B reserve"
            ),
            WriteSkip::Short => f.write_str("fewer positions than the minimum"),
            WriteSkip::Invalid => f.write_str("the entry has no tokens or objects"),
            WriteSkip::WriterDown => f.write_str("the writer thread stopped"),
        }
    }
}

/// What the writer thread reports.
#[derive(Debug)]
pub(crate) enum WriteEvent {
    Done {
        id: u64,
        positions: u64,
        /// Total logical bytes referenced by the published entry (manifest + all distinct objects).
        bytes: u64,
        /// Physical object bytes newly written to NVMe by this save (excluding reused `PageChunk`s).
        written_bytes: u64,
        ms: f64,
    },
    Failed {
        id: u64,
        reason: String,
    },
}

/// The outcome of offering one chunk to the writer.
pub(crate) enum Push {
    Sent,
    /// The queue is full: the chunk comes back, try again later.
    Full(Vec<u8>),
    /// The writer stopped or the job was dropped: stop sending.
    Dead,
}

enum Command {
    Begin {
        id: u64,
        spec: Box<WriteSpec>,
        need: u64,
        namespace: [u8; 32],
        identity: Box<Identity>,
        reused_pinned: Vec<H64>,
        reservation: Option<DiskWriteReservation>,
    },
    Data {
        id: u64,
        bytes: Vec<u8>,
        len: usize,
        recycle_gen: u64,
    },
    Abort {
        id: u64,
    },
    Stop,
}

/// Receives an entry's bytes as `(object, offset, bytes)` while it is read.
pub(crate) type ObjectSink<'a> = dyn FnMut(usize, u64, &[u8]) -> Result<(), DiskMiss> + 'a;

/// Minimum interval between disk mtime updates (`touch_entry`) per live record. Repeated read hits
/// and duplicate-write lookups thus avoid inode metadata writes while keeping cross-restart LRU.
const TOUCH_COOLDOWN: Duration = Duration::from_secs(300);

/// Largest object buffered/hashed in RAM prior to `begin_object()` to skip duplicate SSD writes,
/// `verify_object_bytes` readbacks, staging creates/unlinks, and `objects/` sync barriers.
const HASH_FIRST_DEDUP_MAX_BYTES: u64 = 16 << 20;

/// One entry of the in-memory index.
struct Record {
    sha: H64,
    namespace: [u8; 32],
    tokens: Arc<[u32]>,
    capture: Capture,
    /// Objects in order, with their sizes.
    objects: Vec<(H64, u64)>,
    manifest_bytes: u64,
    /// Use order: larger is more recent.
    last_use: u64,
    /// Last time `entries/<sha>.json` mtime was refreshed on disk (or loaded/published).
    last_disk_touch: Instant,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum UnreclaimedKind {
    Entry,
    Object,
}

struct State {
    /// Jobs cancelled by the engine thread. The writer drops each on its next look.
    aborted: HashSet<u64>,
    records: Vec<Record>,
    clock: u64,
    /// Bytes promised to saves in flight.
    reserved: u64,
    /// Entries currently streamed by active sync/async reads (refcounted for K >= 2 readers).
    /// Eviction and stale-tip pruning skip every pinned SHA.
    reading: std::collections::HashMap<[u8; 32], usize>,
    quota: u64,
    /// Entries removed to stay inside the quota since open.
    evicted: u64,
    /// Active query/write namespace, optional legacy migration namespace, and serialized identity
    /// (mutable per request tenant scope).
    namespace: [u8; 32],
    legacy_namespace: Option<[u8; 32]>,
    identity: Identity,
    /// Objects installed by the in-flight save, with the count of saves holding each. An older
    /// entry may already name an installed object, since identical bytes are stored once. Eviction
    /// must not remove it from under the manifest about to name it.
    pinned: std::collections::HashMap<[u8; 32], usize>,
    /// Unique object byte sizes retained on disk solely by `pinned` after LRU or stale-tip
    /// removed every manifest that previously named them. Prevents `State::used()` and
    /// [`SharedDiskBudget`] from dropping credit while the pinned physical object still exists.
    pinned_retained: std::collections::HashMap<[u8; 32], u64>,
    /// Byte size recorded for each currently pinned object. Failed unlinks during abort/release
    /// thus never lose the object's size, even with no manifest ever naming it.
    pinned_bytes: std::collections::HashMap<[u8; 32], u64>,
    /// Manifest or object files whose unlink failed during eviction, abort, or purge. Retains their
    /// on-disk byte charges in `State::used()` and [`SharedDiskBudget`] until a later unlink succeeds.
    unreclaimed_files: std::collections::HashMap<(UnreclaimedKind, [u8; 32]), u64>,
    /// Paths and sizes of unattributable backing present at open. This covers
    /// incompatible/unreadable manifests, objects shielded by incompatible manifests,
    /// and non-standard files. These stay on disk and reconcile against the filesystem at
    /// lifecycle points.
    retained_foreign: Vec<(PathBuf, u64)>,
    retained_foreign_bytes: u64,
    /// Staging files whose unlink failed during abort/finish/publish/open. Refreshed
    /// from `DiskRoot`.
    staging_unreclaimed_bytes: u64,
    /// Stable canonical root key used for persistent [`SharedDiskBudget`] accounting across close/reopen.
    root_key: [u8; 32],
    /// Active entries that tested corrupt or missing while another concurrent reader held an active
    /// fence. They are purged after every reader fence drops, so committed budget is never
    /// reclaimed prematurely.
    deferred_corrupt_entries: Vec<H64>,
    /// Verified-corrupt shared objects whose full manifest purge was deferred while another
    /// concurrent reader or writer still held a reference. Retried as soon as any reader or writer
    /// releases its hold so cancelled concurrent readers never leave poisoned entries indexed.
    deferred_corrupt_objects: Vec<H64>,
    /// Total manifest bytes across all live entries in `records` (matches `State::used()`).
    manifest_bytes_total: u64,
    /// Total bytes across distinct object IDs referenced by `records` (matches `State::used()`).
    unique_object_bytes: u64,
    /// Reference counts and first-seen byte sizes of object IDs named by live `records`.
    object_refs: std::collections::HashMap<[u8; 32], (usize, u64)>,
    /// Objects verified byte-for-byte in this live process (via write install or full read). Starts
    /// empty on [`KvDisk::open`] so rewrite still fixes unread offline corruption.
    verified_live: HashSet<[u8; 32]>,
    /// Open-fd `(dev, ino, size, mtime_sec, mtime_nsec, ctime_sec, ctime_nsec)` captured on full
    /// `SHA-256 + CRC32C` verification for opt-in `FIFI_KV_DISK_WARM_CRC_ONLY=1` re-reads. Empty on [`KvDisk::open`].
    #[cfg(unix)]
    verified_live_stamps: std::collections::HashMap<[u8; 32], disk_store::LiveFileStamp>,
    /// True after at least one object was newly installed or fixed for corruption since the last
    /// successful [`DiskRoot::sync_objects`] barrier.
    objects_dirty: bool,
    /// Reference counts of manifest SHAs present in live `records`.
    record_shas: std::collections::HashMap<[u8; 32], usize>,
    /// Live record indices ordered by `(last_use, idx)` for `O(1)` unfenced LRU eviction.
    lru_order: std::collections::BTreeSet<(u64, usize)>,
    /// Live record indices keyed by manifest SHA for `O(1)` lookup and stale-tip pruning.
    sha_indices: std::collections::HashMap<[u8; 32], Vec<usize>>,
    /// Per-namespace compressed radix trie indexing live `Record::tokens` to `(sha, capture)` for
    /// `O(match_len)` exact, prefix, longest-prefix, and longest-common-prefix lookups.
    prefix_index:
        std::collections::HashMap<[u8; 32], super::prefix_index::TokenPrefixIndex<(H64, Capture)>>,
    /// Optional shared physical storage budget coordinated with Honeycomb NVMe spill.
    shared_budget: Option<Arc<SharedDiskBudget>>,
    /// Live byte footprint currently reconciled into `shared_budget`.
    tracked_committed_bytes: u64,
    /// Eviction count currently reconciled into `shared_budget`.
    tracked_evictions: u64,
}

impl State {
    fn index_record_fields(
        manifest_bytes_total: &mut u64,
        unique_object_bytes: &mut u64,
        object_refs: &mut std::collections::HashMap<[u8; 32], (usize, u64)>,
        record_shas: &mut std::collections::HashMap<[u8; 32], usize>,
        prefix_index: &mut std::collections::HashMap<
            [u8; 32],
            super::prefix_index::TokenPrefixIndex<(H64, Capture)>,
        >,
        record: &Record,
    ) {
        *manifest_bytes_total = manifest_bytes_total.saturating_add(record.manifest_bytes);
        *record_shas.entry(record.sha.0).or_insert(0) += 1;
        prefix_index
            .entry(record.namespace)
            .or_default()
            .insert(Arc::clone(&record.tokens), (record.sha, record.capture));
        for &(id, size) in &record.objects {
            match object_refs.entry(id.0) {
                std::collections::hash_map::Entry::Occupied(mut e) => {
                    debug_assert_eq!(e.get().1, size);
                    e.get_mut().0 += 1;
                }
                std::collections::hash_map::Entry::Vacant(e) => {
                    e.insert((1, size));
                    *unique_object_bytes = unique_object_bytes.saturating_add(size);
                }
            }
        }
    }

    fn index_record_pos(
        lru_order: &mut std::collections::BTreeSet<(u64, usize)>,
        sha_indices: &mut std::collections::HashMap<[u8; 32], Vec<usize>>,
        idx: usize,
        record: &Record,
    ) {
        lru_order.insert((record.last_use, idx));
        sha_indices.entry(record.sha.0).or_default().push(idx);
    }

    fn remove_sha_index(
        sha_indices: &mut std::collections::HashMap<[u8; 32], Vec<usize>>,
        sha: &[u8; 32],
        idx: usize,
    ) {
        if let std::collections::hash_map::Entry::Occupied(mut e) = sha_indices.entry(*sha) {
            if let Some(pos) = e.get().iter().position(|&i| i == idx) {
                e.get_mut().swap_remove(pos);
            }
            if e.get().is_empty() {
                e.remove();
            }
        }
    }

    fn push_record(&mut self, record: Record) {
        Self::index_record_fields(
            &mut self.manifest_bytes_total,
            &mut self.unique_object_bytes,
            &mut self.object_refs,
            &mut self.record_shas,
            &mut self.prefix_index,
            &record,
        );
        let idx = self.records.len();
        Self::index_record_pos(&mut self.lru_order, &mut self.sha_indices, idx, &record);
        self.records.push(record);
        debug_assert_eq!(self.lru_order.len(), self.records.len());
    }

    fn swap_remove_record(&mut self, at: usize) -> Record {
        let old_last = self.records.len() - 1;
        let removed_use = self.records[at].last_use;
        let removed_sha = self.records[at].sha.0;
        let was_lru = self.lru_order.remove(&(removed_use, at));
        debug_assert!(was_lru);
        Self::remove_sha_index(&mut self.sha_indices, &removed_sha, at);
        let removed = self.records.swap_remove(at);
        if at < self.records.len() {
            let moved_use = self.records[at].last_use;
            let moved_sha = self.records[at].sha.0;
            let moved_lru = self.lru_order.remove(&(moved_use, old_last));
            debug_assert!(moved_lru);
            self.lru_order.insert((moved_use, at));
            if let Some(indices) = self.sha_indices.get_mut(&moved_sha)
                && let Some(slot) = indices.iter_mut().find(|i| **i == old_last)
            {
                *slot = at;
            } else {
                debug_assert!(false, "swapped record missing from sha_indices");
            }
        }
        debug_assert_eq!(self.lru_order.len(), self.records.len());
        removed
    }

    fn set_record_last_use(&mut self, idx: usize, stamp: u64) {
        let old = self.records[idx].last_use;
        if old != stamp {
            let was_present = self.lru_order.remove(&(old, idx));
            debug_assert!(was_present);
            self.records[idx].last_use = stamp;
            self.lru_order.insert((stamp, idx));
        }
    }

    fn sha_index_first(&self, sha: &[u8; 32]) -> Option<usize> {
        self.sha_indices
            .get(sha)
            .and_then(|indices| indices.first().copied())
    }

    fn sha_index_in_namespace(&self, sha: &[u8; 32], namespace: [u8; 32]) -> Option<usize> {
        self.sha_indices.get(sha).and_then(|indices| {
            indices
                .iter()
                .copied()
                .find(|&at| self.records[at].namespace == namespace)
        })
    }

    fn indices_for_shas(
        &self,
        shas: &HashSet<[u8; 32]>,
        mut keep: impl FnMut(&Record) -> bool,
    ) -> Vec<usize> {
        let mut found = Vec::new();
        for sha in shas {
            if let Some(indices) = self.sha_indices.get(sha) {
                found.extend(
                    indices
                        .iter()
                        .copied()
                        .filter(|&at| keep(&self.records[at])),
                );
            }
        }
        found.sort_unstable();
        found.dedup();
        found
    }

    fn unindex_record(&mut self, record: &Record) {
        self.manifest_bytes_total = self
            .manifest_bytes_total
            .saturating_sub(record.manifest_bytes);
        if let std::collections::hash_map::Entry::Occupied(mut e) =
            self.record_shas.entry(record.sha.0)
        {
            if *e.get() <= 1 {
                e.remove();
            } else {
                *e.get_mut() -= 1;
            }
        }
        if let Some(trie) = self.prefix_index.get_mut(&record.namespace) {
            let removed = trie.remove_matching(&record.tokens, |&(sha, _)| sha == record.sha);
            debug_assert!(removed.is_some());
            if trie.is_empty() {
                self.prefix_index.remove(&record.namespace);
            }
        }
        for &(id, _) in &record.objects {
            if let std::collections::hash_map::Entry::Occupied(mut e) = self.object_refs.entry(id.0)
            {
                if e.get().0 <= 1 {
                    let (_, size) = e.remove();
                    self.unique_object_bytes = self.unique_object_bytes.saturating_sub(size);
                } else {
                    e.get_mut().0 -= 1;
                }
            }
        }
    }

    fn has_live_object(&self, id: &[u8; 32]) -> bool {
        self.object_refs.contains_key(id)
    }

    /// Bytes on disk: every manifest and each distinct object once (`O(pinned_retained + unreclaimed)`).
    fn used(&self) -> u64 {
        let mut bytes = self
            .manifest_bytes_total
            .saturating_add(self.unique_object_bytes);
        for (&id, &size) in &self.pinned_retained {
            if !self.object_refs.contains_key(&id) {
                bytes = bytes.saturating_add(size);
            }
        }
        for (&(kind, id), &size) in &self.unreclaimed_files {
            match kind {
                UnreclaimedKind::Entry => {
                    if !self.record_shas.contains_key(&id) {
                        bytes = bytes.saturating_add(size);
                    }
                }
                UnreclaimedKind::Object => {
                    if !self.object_refs.contains_key(&id)
                        && !self.pinned_retained.contains_key(&id)
                    {
                        bytes = bytes.saturating_add(size);
                    }
                }
            }
        }
        bytes
            .saturating_add(self.retained_foreign_bytes)
            .saturating_add(self.staging_unreclaimed_bytes)
    }

    fn tick(&mut self) -> u64 {
        self.clock += 1;
        self.clock
    }

    /// Drops retained foreign backing whose file an external cleanup removed and recomputes the
    /// charge. Called at open and at lifecycle budget reconciliation, not on the read/write path.
    fn reconcile_retained_foreign(&mut self) {
        let mut kept = Vec::new();
        let mut bytes = 0u64;
        for (path, size) in self.retained_foreign.drain(..) {
            // `symlink_metadata` does not follow a retained symlink: a dangling symlink still
            // occupies a directory entry and must keep its charge until it is removed. Only
            // `NotFound` proves the path is gone; permission and I/O errors keep the charge.
            if retained_path_present(&path) {
                bytes = bytes.saturating_add(size);
                kept.push((path, size));
            }
        }
        self.retained_foreign = kept;
        self.retained_foreign_bytes = bytes;
    }
}

/// Whether a retained foreign path still occupies a directory entry. Only `NotFound` proves it is
/// gone. Permission and I/O errors retain the charge rather than silently dropping it.
fn retained_path_present(path: &Path) -> bool {
    match std::fs::symlink_metadata(path) {
        Ok(_) => true,
        Err(e) => e.kind() != std::io::ErrorKind::NotFound,
    }
}

struct Shared {
    root: DiskRoot,
    base_load: LoadIdentity,
    /// Optional compatible legacy schema load identity admitted for lossless read-time migration.
    legacy_base_load: Option<LoadIdentity>,
    /// Filesystem- and core-bounded concurrent `ObjectWriter::finish_batched` limit for saves.
    finish_max_workers: usize,
    /// True for a backing cache directory on Linux `btrfs`.
    is_btrfs: bool,
    /// Platform-, filesystem-, and calibration-bounded parallel read worker cap (`12` Apple, `8`
    /// Linux `btrfs` or healthy measured `>= 2.5 GB/s` NVMe, `4` elsewhere). Live restore telemetry
    /// updates it as throughput crosses `FAST_NVME_READ_FLOOR_BPS` or runtime degradation toggles.
    read_max_workers: AtomicUsize,
    state: Mutex<State>,
    /// Lazy bounded extra read rings for solo full-pool restores (`<= 64.03 MiB` Apple,
    /// `<= 32.02 MiB` Linux `btrfs` or healthy measured `>= 2.5 GB/s` NVMe, `0` elsewhere).
    extra_read_rings: Mutex<ExtraReadRingPool>,
    /// Bounded namespace-isolated `CHUNK_BYTES` write-chunk recycle pool (`<= 32 MiB`, zero
    /// cross-tenant reuse via `epoch` invalidation on namespace change).
    write_recycle: Mutex<WriteChunkRecyclePool>,
}

const WRITE_RECYCLE_MAX_BUFS: usize = 4;

#[derive(Default)]
struct WriteChunkRecyclePool {
    epoch: u64,
    last_namespace: Option<[u8; 32]>,
    free: Vec<Vec<u8>>,
}

impl WriteChunkRecyclePool {
    fn prepare_namespace(&mut self, namespace: [u8; 32]) -> u64 {
        if self.last_namespace != Some(namespace) {
            self.free.clear();
            self.epoch = self.epoch.wrapping_add(1).max(1);
            self.last_namespace = Some(namespace);
        }
        self.epoch
    }

    fn pop(&mut self, epoch: u64) -> Option<Vec<u8>> {
        (epoch != 0 && self.epoch == epoch)
            .then(|| self.free.pop())
            .flatten()
    }

    fn push(&mut self, epoch: u64, buf: Vec<u8>) {
        if epoch != 0
            && self.epoch == epoch
            && buf.len() == CHUNK_BYTES
            && buf.capacity() == CHUNK_BYTES
            && self.free.len() < WRITE_RECYCLE_MAX_BUFS
        {
            self.free.push(buf);
        }
    }
}

fn recycle_write_buf(pool: &Mutex<WriteChunkRecyclePool>, epoch: u64, buf: Vec<u8>) {
    if epoch == 0 || buf.len() != CHUNK_BYTES || buf.capacity() != CHUNK_BYTES {
        return;
    }
    pool.lock()
        .unwrap_or_else(|poison| poison.into_inner())
        .push(epoch, buf);
}

fn recycle_write_arc(pool: &Mutex<WriteChunkRecyclePool>, epoch: u64, buf: Arc<Vec<u8>>) {
    if epoch == 0 {
        return;
    }
    if let Ok(vec) = Arc::try_unwrap(buf) {
        recycle_write_buf(pool, epoch, vec);
    }
}

#[derive(Default)]
struct ExtraReadRingPool {
    free: Vec<ODirectRing>,
    created: usize,
}

impl Drop for ExtraReadRingPool {
    fn drop(&mut self) {
        if self.free.is_empty() {
            return;
        }
        let mut spares = SPARE_BUFFERS
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        for ring in std::mem::take(&mut self.free) {
            spares.extend(ring.into_memory());
        }
    }
}

struct ExtraReadRingsGuard<'a> {
    pool: &'a Mutex<ExtraReadRingPool>,
    rings: Vec<ODirectRing>,
    pending_create: usize,
}

impl<'a> ExtraReadRingsGuard<'a> {
    fn acquire(pool: &'a Mutex<ExtraReadRingPool>, want: usize, max_extra: usize) -> Self {
        if want == 0 || max_extra == 0 {
            return Self {
                pool,
                rings: Vec::new(),
                pending_create: 0,
            };
        }
        let (taken, create) = {
            let mut guard = pool.lock().unwrap_or_else(|poison| poison.into_inner());
            let mut taken = Vec::with_capacity(want);
            while taken.len() < want {
                let Some(ring) = guard.free.pop() else {
                    break;
                };
                taken.push(ring);
            }
            let room = max_extra.saturating_sub(guard.created);
            let create = want.saturating_sub(taken.len()).min(room);
            guard.created += create;
            (taken, create)
        };
        let mut out = Self {
            pool,
            rings: taken,
            pending_create: create,
        };
        for _ in 0..create {
            match ODirectRing::new(
                NonZeroUsize::MIN,
                NonZeroU64::new((CHUNK_BYTES as u64) + SECTOR).expect("a nonzero span"),
                aligned_ring_buffer(),
            ) {
                Ok(ring) => {
                    out.rings.push(ring);
                    out.pending_create -= 1;
                }
                Err(_) => break,
            }
        }
        out
    }
}

impl Drop for ExtraReadRingsGuard<'_> {
    fn drop(&mut self) {
        if self.rings.is_empty() && self.pending_create == 0 {
            return;
        }
        let mut guard = self
            .pool
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        guard.created = guard.created.saturating_sub(self.pending_create);
        guard.free.append(&mut self.rings);
    }
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
    }

    fn scoped_namespaces(&self, tenant_scope: Option<&str>) -> ([u8; 32], Option<[u8; 32]>) {
        let scope = tenant_scope.unwrap_or_default();
        let identity = self.base_load.with_tenant_scope(scope).record();
        let namespace = identity.namespace();
        let legacy_namespace = self.legacy_namespace_for(scope, namespace);
        (namespace, legacy_namespace)
    }

    fn scope_pair(&self, state: &State, tenant_scope: Option<&str>) -> ([u8; 32], Identity) {
        match tenant_scope.filter(|s| !s.is_empty()) {
            Some(scope) => {
                let scoped = self.base_load.with_tenant_scope(scope);
                let identity = scoped.record();
                let namespace = identity.namespace();
                (namespace, identity)
            }
            None => (state.namespace, state.identity.clone()),
        }
    }

    fn legacy_namespace_for(&self, scope: &str, canonical_namespace: [u8; 32]) -> Option<[u8; 32]> {
        self.legacy_base_load
            .as_ref()
            .map(|legacy| legacy.with_tenant_scope(scope).record().namespace())
            .filter(|ns| *ns != canonical_namespace)
    }

    fn is_reader_fenced(state: &State, sha: &[u8; 32]) -> bool {
        state.reading.contains_key(sha)
            || state
                .shared_budget
                .as_ref()
                .is_some_and(|b| b.is_reader_fenced(&SharedDiskResource::KvObject(*sha)))
    }

    fn sync_budget_usage(&self, state: &mut State) {
        state.staging_unreclaimed_bytes = self.root.unreclaimed_staging_bytes();
        let new_used = state.used();
        let new_ev = state.evicted;
        if let Some(ref budget) = state.shared_budget {
            budget.reconcile_kv_root(
                state.root_key,
                state.tracked_committed_bytes,
                new_used,
                state.tracked_evictions,
                new_ev,
            );
        }
        state.tracked_committed_bytes = new_used;
        state.tracked_evictions = new_ev;
    }

    fn remove_entry_file(&self, state: &mut State, sha: &H64, manifest_bytes: u64) -> bool {
        if self.root.remove_entry(sha) {
            state
                .unreclaimed_files
                .remove(&(UnreclaimedKind::Entry, sha.0));
            true
        } else {
            let size = state
                .unreclaimed_files
                .get(&(UnreclaimedKind::Entry, sha.0))
                .copied()
                .unwrap_or(manifest_bytes)
                .max(
                    std::fs::metadata(self.root.entry_path(sha))
                        .map(|m| m.len())
                        .unwrap_or(0),
                );
            if size > 0 {
                state
                    .unreclaimed_files
                    .insert((UnreclaimedKind::Entry, sha.0), size);
            }
            false
        }
    }

    fn remove_object_file(&self, state: &mut State, id: &H64, byte_hint: u64) -> bool {
        state.verified_live.remove(&id.0);
        #[cfg(unix)]
        state.verified_live_stamps.remove(&id.0);
        if self.root.remove_object(id) {
            state
                .unreclaimed_files
                .remove(&(UnreclaimedKind::Object, id.0));
            true
        } else {
            let size = state
                .unreclaimed_files
                .get(&(UnreclaimedKind::Object, id.0))
                .copied()
                .unwrap_or(byte_hint)
                .max(
                    std::fs::metadata(self.root.object_path(id))
                        .map(|m| m.len())
                        .unwrap_or(0),
                );
            if size > 0 {
                state
                    .unreclaimed_files
                    .insert((UnreclaimedKind::Object, id.0), size);
            }
            false
        }
    }

    fn retry_unreclaimed_files(&self, state: &mut State) {
        if state.unreclaimed_files.is_empty() {
            return;
        }
        let pending: Vec<((UnreclaimedKind, [u8; 32]), u64)> =
            state.unreclaimed_files.drain().collect();
        for ((kind, id), size) in pending {
            match kind {
                UnreclaimedKind::Entry => {
                    if state.record_shas.contains_key(&id) {
                        continue;
                    }
                    if Self::is_reader_fenced(state, &id)
                        || !self.root.remove_entry(&H64::from_digest(id))
                    {
                        state.unreclaimed_files.insert((kind, id), size);
                    }
                }
                UnreclaimedKind::Object => {
                    let live = state.has_live_object(&id) || state.pinned.contains_key(&id);
                    if live {
                        continue;
                    }
                    if !self.root.remove_object(&H64::from_digest(id)) {
                        state.unreclaimed_files.insert((kind, id), size);
                    }
                }
            }
        }
    }

    /// Removes one entry and every object no other entry names.
    fn remove_record(&self, state: &mut State, at: usize) {
        let record = state.swap_remove_record(at);
        state.unindex_record(&record);
        self.remove_entry_file(state, &record.sha, record.manifest_bytes);
        for &(id, size) in &record.objects {
            if state.has_live_object(&id.0) {
                continue;
            }
            if state.pinned.contains_key(&id.0) {
                state.pinned_retained.entry(id.0).or_insert(size);
            } else {
                self.remove_object_file(state, &id, size);
                state.pinned_retained.remove(&id.0);
            }
        }
    }

    /// Releases one pin hold per object in `ids`. Unlinks any object no longer named by a live
    /// manifest or held by another save, and drops its retained eviction accounting.
    fn release_pinned_objects(&self, state: &mut State, ids: &[H64]) {
        for id in ids {
            let mut size_hint = 0u64;
            if let Some(holds) = state.pinned.get_mut(&id.0) {
                *holds -= 1;
                if *holds == 0 {
                    state.pinned.remove(&id.0);
                    size_hint = state.pinned_bytes.remove(&id.0).unwrap_or(0);
                }
            }
            let still_held = state.has_live_object(&id.0) || state.pinned.contains_key(&id.0);
            if !still_held {
                let retained = state.pinned_retained.remove(&id.0).unwrap_or(size_hint);
                self.remove_object_file(state, id, retained);
            }
        }
    }

    /// Purges every idle manifest referencing a verified-corrupt or missing shared object. Unlinks
    /// the damaged object file with no active reader or writer holding it. While another concurrent
    /// reader or writer holds a reference, records `corrupt_id` in
    /// `state.deferred_corrupt_objects`. The purge then completes as soon as that hold releases.
    fn purge_corrupt_object(&self, state: &mut State, corrupt_id: &H64) {
        state.verified_live.remove(&corrupt_id.0);
        #[cfg(unix)]
        state.verified_live_stamps.remove(&corrupt_id.0);
        if state.has_live_object(&corrupt_id.0) {
            let mut idx = state.records.len();
            while idx > 0 {
                idx -= 1;
                let depends = state.records[idx]
                    .objects
                    .iter()
                    .any(|(id, _)| id == corrupt_id);
                if depends && !Self::is_reader_fenced(state, &state.records[idx].sha.0) {
                    self.remove_record(state, idx);
                }
            }
        }
        let still_held =
            state.has_live_object(&corrupt_id.0) || state.pinned.contains_key(&corrupt_id.0);
        if !still_held {
            let hint = state
                .pinned_retained
                .remove(&corrupt_id.0)
                .or_else(|| state.pinned_bytes.get(&corrupt_id.0).copied())
                .unwrap_or(0);
            self.remove_object_file(state, corrupt_id, hint);
        } else if !state.deferred_corrupt_objects.contains(corrupt_id) {
            state.deferred_corrupt_objects.push(*corrupt_id);
        }
    }

    /// Retries any shared-object or corrupt-entry purges deferred while concurrent readers or
    /// writers were active, plus any previously unlinked files whose deletion failed.
    fn drain_deferred_corrupt_purges(&self, state: &mut State) {
        if !state.deferred_corrupt_entries.is_empty() {
            let entries = std::mem::take(&mut state.deferred_corrupt_entries);
            let mut to_remove = HashSet::new();
            for sha in entries {
                if Self::is_reader_fenced(state, &sha.0) {
                    state.deferred_corrupt_entries.push(sha);
                } else if state.record_shas.contains_key(&sha.0) {
                    to_remove.insert(sha.0);
                }
            }
            if !to_remove.is_empty() {
                for idx in state
                    .indices_for_shas(&to_remove, |_| true)
                    .into_iter()
                    .rev()
                {
                    self.remove_record(state, idx);
                }
            }
        }
        if !state.deferred_corrupt_objects.is_empty() {
            let pending = std::mem::take(&mut state.deferred_corrupt_objects);
            for corrupt_id in pending {
                self.purge_corrupt_object(state, &corrupt_id);
            }
        }
        self.retry_unreclaimed_files(state);
        self.root.retry_unreclaimed_staging();
        state.staging_unreclaimed_bytes = self.root.unreclaimed_staging_bytes();
    }

    fn evict_one_unfenced(&self, state: &mut State) -> bool {
        let victim = state
            .lru_order
            .iter()
            .copied()
            .find(|&(_, idx)| !Self::is_reader_fenced(state, &state.records[idx].sha.0))
            .map(|(_, idx)| idx);
        if let Some(at) = victim {
            self.remove_record(state, at);
            state.evicted += 1;
            true
        } else {
            false
        }
    }

    fn evict_for(&self, state: &mut State, need: u64) -> bool {
        loop {
            if state.used() + state.reserved + need <= state.quota {
                self.sync_budget_usage(state);
                return true;
            }
            if !self.evict_one_unfenced(state) {
                self.sync_budget_usage(state);
                return false;
            }
        }
    }
}

/// What opening a directory found.
#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct OpenReport {
    /// Entries of this load in the opening scope.
    pub(crate) entries: usize,
    /// Entries of this load under another tenant scope or position policy.
    pub(crate) scoped: usize,
    /// Entries of a configured compatible legacy schema eligible for lossless migration.
    pub(crate) legacy: usize,
    /// Entries of another load (kept, evicted by use order like any other).
    pub(crate) foreign: usize,
    /// Entries removed at open: unreadable, corrupt, or missing an object.
    pub(crate) dropped: usize,
    /// Object files removed because no entry named them.
    pub(crate) orphans: usize,
    pub(crate) used_bytes: u64,
    pub(crate) quota_bytes: u64,
    /// Entries removed at open to bring the directory under its quota.
    pub(crate) evicted: u64,
}

fn same_load_other_scope(a: &Identity, b: &Identity) -> bool {
    let Identity {
        model_digest: a_model,
        weight_layout_digest: a_weight,
        tokenizer_digest: a_tok,
        template_digest: a_tpl,
        adapter_id: a_adapter,
        backend_id: a_backend,
        snapshot_schema: a_schema,
        payload_abi: a_abi,
        numeric_recipe_digest: a_num,
        position_policy_digest: a_pos,
        render_mode: a_render,
        kv_layout_digest: a_kv,
    } = a;
    let Identity {
        model_digest: b_model,
        weight_layout_digest: b_weight,
        tokenizer_digest: b_tok,
        template_digest: b_tpl,
        adapter_id: b_adapter,
        backend_id: b_backend,
        snapshot_schema: b_schema,
        payload_abi: b_abi,
        numeric_recipe_digest: b_num,
        position_policy_digest: b_pos,
        render_mode: b_render,
        kv_layout_digest: b_kv,
    } = b;
    (
        a_model, a_weight, a_tok, a_tpl, a_adapter, a_backend, a_schema, a_abi, a_num, a_render,
        a_kv,
    ) == (
        b_model, b_weight, b_tok, b_tpl, b_adapter, b_backend, b_schema, b_abi, b_num, b_render,
        b_kv,
    ) && a_pos != b_pos
}

struct OpenMatch<'a> {
    namespace: &'a [u8; 32],
    identity: &'a Identity,
    legacy_namespace: Option<&'a [u8; 32]>,
    legacy_identity: Option<&'a Identity>,
}

struct OpenEntryScan {
    records: Vec<Record>,
    incompatible: bool,
    unreclaimed_files: std::collections::HashMap<(UnreclaimedKind, [u8; 32]), u64>,
    retained_foreign: Vec<(PathBuf, u64)>,
}

fn record_open_manifest_class(
    report: &mut OpenReport,
    manifest_namespace: &[u8; 32],
    manifest_identity: &Identity,
    expected: &OpenMatch<'_>,
) {
    if manifest_namespace == expected.namespace {
        report.entries += 1;
    } else if expected.legacy_namespace == Some(manifest_namespace) {
        report.legacy += 1;
    } else if same_load_other_scope(manifest_identity, expected.identity)
        || expected
            .legacy_identity
            .is_some_and(|leg| same_load_other_scope(manifest_identity, leg))
    {
        report.scoped += 1;
    } else {
        report.foreign += 1;
    }
}

fn scan_open_entries(
    root: &DiskRoot,
    ordered: Vec<(H64, std::time::SystemTime, u64)>,
    object_sizes: &std::collections::HashMap<[u8; 32], u64>,
    expected: &OpenMatch<'_>,
    report: &mut OpenReport,
) -> OpenEntryScan {
    let mut records = Vec::new();
    let mut incompatible = false;
    let mut unreclaimed_files = std::collections::HashMap::new();
    let mut retained_foreign: Vec<(PathBuf, u64)> = Vec::new();
    for (sha, _modified, file_bytes) in ordered {
        match root.read_entry(&sha) {
            Ok(manifest) => {
                let sizes: Option<Vec<(H64, u64)>> = manifest
                    .dependencies
                    .iter()
                    .map(|dep| {
                        (object_sizes.get(&dep.id.0) == Some(&dep.file_bytes))
                            .then_some((dep.id, dep.file_bytes))
                    })
                    .collect();
                let Some(objects) = sizes else {
                    if !root.remove_entry(&sha) {
                        unreclaimed_files.insert((UnreclaimedKind::Entry, sha.0), file_bytes);
                    }
                    report.dropped += 1;
                    continue;
                };
                record_open_manifest_class(
                    report,
                    &manifest.namespace.0,
                    &manifest.identity,
                    expected,
                );
                let clock = records.len() as u64 + 1;
                records.push(Record {
                    sha,
                    namespace: manifest.namespace.0,
                    tokens: manifest.tokens.clone().into(),
                    capture: Capture::of(&manifest.provenance.capture_kind),
                    objects,
                    manifest_bytes: file_bytes,
                    last_use: clock,
                    last_disk_touch: Instant::now(),
                });
            }
            Err(DiskMiss::Incompatible(_)) => {
                // Keep manifests of another envelope version on disk so capacity stays exact and
                // unattributable objects are not orphan-removed.
                incompatible = true;
                retained_foreign.push((root.entry_path(&sha), file_bytes));
                report.foreign += 1;
            }
            Err(DiskMiss::Corrupt(_) | DiskMiss::Absent) => {
                if !root.remove_entry(&sha) {
                    unreclaimed_files.insert((UnreclaimedKind::Entry, sha.0), file_bytes);
                }
                report.dropped += 1;
            }
            Err(DiskMiss::Refused(_)) => {
                // Leave unreadable entries on disk and count them in physical usage.
                incompatible = true;
                retained_foreign.push((root.entry_path(&sha), file_bytes));
                report.foreign += 1;
            }
        }
    }
    OpenEntryScan {
        records,
        incompatible,
        unreclaimed_files,
        retained_foreign,
    }
}

/// A stored entry that can restore a prompt.
#[derive(Clone, Debug)]
pub(crate) struct Candidate {
    sha: H64,
    /// The key length: positions + 1, the tokens a restore covers.
    pub(crate) key_len: usize,
    pub(crate) capture: Capture,
    /// True for a candidate belonging to `legacy_base_load`. The loader must migrate it losslessly
    /// into the current canonical representation before restoring.
    pub(crate) legacy: bool,
    namespace: [u8; 32],
}

/// What a verified read cost.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct ReadStats {
    pub(crate) bytes: u64,
    pub(crate) ms: f64,
    pub(crate) rings_used: usize,
}

/// Outcome of verifying the in-memory disk index against manifest and object files on disk.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct IndexConsistencyReport {
    pub(crate) verified_entries: usize,
    pub(crate) dropped_stale_entries: usize,
    pub(crate) missing_objects: usize,
    pub(crate) removed_orphan_objects: usize,
}

/// Minimum startup O_DIRECT probe throughput (bytes/sec, 250 MiB/s) required to allow
/// 2 concurrent background NVMe readers. Slower/nearly-full drives stay clamped to 1 reader
/// so concurrent reads never thrash drive IOPS.
pub(crate) const CONCURRENT_READ_RATE_FLOOR: f64 = 250.0 * 1024.0 * 1024.0;
/// Minimum calibrated storage throughput (600 MiB/s) required to acquire up to `READ_WORKERS`
/// parallel `ODirectRing`s for a single large asynchronous read.
pub(crate) const FAST_PARALLEL_READ_RATE_FLOOR: f64 = 600.0 * 1024.0 * 1024.0;
/// Minimum entry payload size (16 MiB) before acquiring multiple `ODirectRing`s for an asynchronous
/// read so small entries avoid thread-scope overhead.
pub(crate) const PARALLEL_READ_MIN_BYTES: usize = 16 << 20;

/// Optional override for maximum concurrent async NVMe readers (`1..=READ_WORKERS`).
pub(crate) const ASYNC_DISK_MAX_READERS_VAR: &str = "FIFI_ASYNC_DISK_MAX_READERS";
/// Tri-state override for adaptive multi-ring checkout on async NVMe reads. `=0` rolls back to
/// single-ring checkout per async read. Default is enabled on qualified paths.
pub(crate) const ASYNC_DISK_ADAPTIVE_RINGS_VAR: &str = "FIFI_ASYNC_DISK_ADAPTIVE_RINGS";
/// Optional explicit upper bound (`1..=READ_WORKERS`) on `ODirectRing`s acquired per async read.
pub(crate) const ASYNC_DISK_MAX_RINGS_PER_READ_VAR: &str = "FIFI_ASYNC_DISK_MAX_RINGS_PER_READ";

pub(crate) fn adaptive_rings_enabled() -> bool {
    // Unset keeps the qualified default on; a malformed or non-UTF-8 value fails closed
    // to single-ring checkout and warns once instead of silently enabling adaptive rings.
    crate::env_switch::rollback_default_on(ASYNC_DISK_ADAPTIVE_RINGS_VAR)
}

struct AsyncReadFinished {
    rings: Vec<ODirectRing>,
    candidate: Candidate,
    result: Result<(Vec<u8>, ReadStats), DiskMiss>,
}

struct ActiveAsyncRead {
    read_id: u64,
    checked_out_rings: usize,
    cancel: Arc<AtomicBool>,
    rx: Receiver<AsyncReadFinished>,
    handle: Option<JoinHandle<()>>,
}

struct LastProfileWrite {
    at: Instant,
    read_bps: Option<f64>,
    write_bps: Option<f64>,
    degraded_streak: u32,
}

/// The cache of one directory.
pub(crate) struct KvDisk {
    shared: Arc<Shared>,
    commands: SyncSender<Command>,
    events: Receiver<WriteEvent>,
    writer: Option<JoinHandle<()>>,
    /// One read ring per reader thread (acquired one-per-job into `async_reads` while active).
    rings: Vec<ODirectRing>,
    async_reads: Vec<ActiveAsyncRead>,
    next_read_id: u64,
    next_id: u64,
    /// Bytes and milliseconds of the most recent saves that completed, for the write rate.
    recent_saves: std::sync::Mutex<std::collections::VecDeque<(u64, u64)>>,
    /// Bytes of every save that completed since open.
    saved_total: std::sync::atomic::AtomicU64,
    /// The write rate the start-up probe measured, in bytes per second.
    probe_rate: f64,
    /// Calibrated verified read+landing throughput (bytes/sec) loaded on open from a fresh,
    /// device-matched persisted device profile.
    calibrated_read_bps: Option<f64>,
    /// Persisted EWMA mean absolute deviation of verified read throughput (bytes/sec).
    calibrated_read_dev_bps: Option<f64>,
    /// Persisted empirical P95 slow-tail read throughput (bytes/sec).
    calibrated_read_p95_bps: Option<f64>,
    /// Persisted verified read sample count loaded at open.
    calibrated_read_samples: u32,
    /// Age (seconds) of the persisted read calibration loaded at open.
    calibrated_read_age_secs: u64,
    /// Largest payload size (bytes) observed during persisted read calibration.
    calibrated_read_max_bytes: u64,
    /// Calibrated sustained KV save write throughput (bytes/sec) loaded on open from a fresh,
    /// device-matched persisted device profile.
    calibrated_write_bps: Option<f64>,
    /// Persisted EWMA mean absolute deviation of sustained write throughput (bytes/sec).
    calibrated_write_dev_bps: Option<f64>,
    /// Persisted sustained write sample count loaded at open.
    calibrated_write_samples: u32,
    /// Latest single-sector O_DIRECT verification latency (ms) measured at open.
    sector_verify_ms: Option<f64>,
    /// Persisted healthy single-sector verification latency baseline EWMA (ms) loaded at open.
    sector_baseline_ms: Option<f64>,
    /// Persisted consecutive degraded-read streak loaded across short-lived workers.
    initial_degraded_streak: u32,
    /// True for tests where `TEST_PROBE_RATE` bypassed live probing (skips mutating the
    /// profile file).
    synthetic_probe: bool,
    /// Last profile persist timestamp + `(read_bps, write_bps, degraded_streak)` for write debouncing.
    last_profile_write: std::sync::Mutex<Option<LastProfileWrite>>,
    /// Set on observed runtime write failures or sustained read degradation on this handle.
    /// Tightens live admission/concurrency without waiting for a restart.
    runtime_degraded: AtomicBool,
    /// The directory, for the free-space verification before a write.
    dir: PathBuf,
    /// Free space a write must leave behind (`MIN_FREE_RESERVE`). A test sets another value.
    min_free: u64,
    // Held for the lifetime of the cache: the advisory lock names this process the owner.
    _lock: std::fs::File,
}

/// Sector-aligned read buffers handed back by closed caches. Every ring uses the same fixed
/// `CHUNK_BYTES + SECTOR` span, so `SPARE_BUFFERS` only retains one buffer size instead of
/// leaking distinct allocations across opens.
const RING_BUFFER_BYTES: usize = CHUNK_BYTES + SECTOR as usize;

static SPARE_BUFFERS: Mutex<Vec<&'static mut [u8]>> = Mutex::new(Vec::new());

/// A sector-aligned ring buffer of `RING_BUFFER_BYTES`: a spare, else a fresh allocation.
fn aligned_ring_buffer() -> &'static mut [u8] {
    let spare = {
        let mut spares = SPARE_BUFFERS
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        spares
            .iter()
            .position(|buffer| buffer.len() == RING_BUFFER_BYTES)
            .map(|at| spares.swap_remove(at))
    };
    if let Some(buffer) = spare {
        return buffer;
    }
    let slop = SECTOR as usize;
    let backing = Box::leak(vec![0u8; RING_BUFFER_BYTES + slop].into_boxed_slice());
    let base = backing.as_ptr() as usize;
    let skip = (slop - base % slop) % slop;
    &mut backing[skip..skip + RING_BUFFER_BYTES]
}

fn credential_scope() -> H32 {
    credential_scope_for(None)
}

/// Derives the `DiskRoot` credential scope from Linux `effective_uid` and an optional explicit
/// tenant/namespace scope. Shared multi-tenant cache roots under one OS user use `None` at
/// `DiskRoot::open_or_create` while isolating entries per tenant via `LoadIdentity::namespace()`.
pub(crate) fn credential_scope_for(tenant_scope: Option<&str>) -> H32 {
    #[cfg(target_os = "linux")]
    let uid = disk_store::effective_uid();
    #[cfg(not(target_os = "linux"))]
    let uid = 0u32;
    let uid_le = uid.to_le_bytes();
    let digest = match tenant_scope.filter(|s| !s.is_empty()) {
        Some(scope) => sha256(&[SCOPE_SEED, &uid_le, b"\0", scope.as_bytes()]),
        None => sha256(&[SCOPE_SEED, &uid_le]),
    };
    let mut id = [0u8; 16];
    id.copy_from_slice(&digest[..16]);
    H32::from_digest(id)
}

fn billing_engine() -> H64 {
    H64::from_digest(sha256(&[BILLING_SEED]))
}

fn io_err(what: &str, error: impl std::fmt::Display) -> String {
    format!("{what}: {error}")
}

/// How long a refused cache-directory lock is retried before the open fails closed: 50 pauses of
/// [`LOCK_RETRY_SLEEP`] (`wa`: 250 ms / 5 ms = 50).
const LOCK_RETRY_BUDGET: std::time::Duration = std::time::Duration::from_millis(250);
/// The pause between two attempts within [`LOCK_RETRY_BUDGET`].
const LOCK_RETRY_SLEEP: std::time::Duration = std::time::Duration::from_millis(5);

/// Creates a missing `dir` (0700) and takes the exclusive advisory lock on `dir/LOCK`.
///
/// A refusal is retried for [`LOCK_RETRY_BUDGET`]. `Command::spawn` in another thread copies the
/// process descriptor table into the child at `clone`, and the copy lives until `execve`. Dropping
/// a handle does not release the lock while that copy exists. A reopen within microseconds is
/// therefore refused by a child that never uses the directory. That window is one scheduler
/// latency. A holder that outlasts the budget fails closed with the errno kept.
fn lock_dir(dir: &Path) -> Result<std::fs::File, String> {
    lock_dir_within(dir, LOCK_RETRY_BUDGET)
}

/// [`lock_dir`] with the retry budget named. A test whose holder releases within the budget gives
/// it seconds. Under the full parallel suite a sleep of milliseconds can outlast 250 ms. That case
/// must not depend on scheduling latency.
fn lock_dir_within(dir: &Path, budget: std::time::Duration) -> Result<std::fs::File, String> {
    use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt};
    std::fs::DirBuilder::new()
        .mode(0o700)
        .recursive(true)
        .create(dir)
        .map_err(|e| io_err("creating the cache directory", e))?;
    let file = std::fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .mode(0o600)
        .open(dir.join(LOCK_FILE))
        .map_err(|e| io_err("opening the cache lock", e))?;
    let first_refusal = std::time::Instant::now();
    loop {
        match rustix::fs::flock(&file, rustix::fs::FlockOperation::NonBlockingLockExclusive) {
            Ok(()) => return Ok(file),
            Err(e) if e == rustix::io::Errno::WOULDBLOCK && first_refusal.elapsed() < budget => {
                std::thread::sleep(LOCK_RETRY_SLEEP);
            }
            Err(e) if e == rustix::io::Errno::WOULDBLOCK => {
                return Err(io_err("another process holds the cache directory", e));
            }
            Err(e) => return Err(io_err("locking the cache directory", e)),
        }
    }
}

#[cfg(test)]
mod lock_retry_tests {
    use super::*;

    /// Opens `dir/LOCK` in another thread, takes the exclusive lock, signals `locked`, and holds
    /// the lock for `held`.
    fn hold_lock_elsewhere(
        dir: &Path,
        held: std::time::Duration,
        locked: std::sync::mpsc::Sender<()>,
    ) -> std::thread::JoinHandle<()> {
        let path = dir.join(LOCK_FILE);
        std::thread::spawn(move || {
            let file = std::fs::OpenOptions::new()
                .create(true)
                .truncate(false)
                .write(true)
                .open(path)
                .unwrap();
            rustix::fs::flock(&file, rustix::fs::FlockOperation::NonBlockingLockExclusive).unwrap();
            locked.send(()).unwrap();
            std::thread::sleep(held);
        })
    }

    #[test]
    fn a_lock_released_within_the_budget_is_taken_on_a_retry() {
        let dir = tempfile::tempdir().unwrap();
        let (locked, taken) = std::sync::mpsc::channel();
        let holder = hold_lock_elsewhere(dir.path(), 2 * LOCK_RETRY_SLEEP, locked);
        taken.recv().unwrap();
        let lock = lock_dir_within(dir.path(), std::time::Duration::from_secs(5));
        holder.join().unwrap();
        assert!(lock.is_ok(), "the retry did not take the lock: {lock:?}");
    }

    #[test]
    fn a_lock_held_past_the_budget_fails_closed_with_the_errno() {
        let dir = tempfile::tempdir().unwrap();
        let (locked, taken) = std::sync::mpsc::channel();
        let holder = hold_lock_elsewhere(dir.path(), 4 * LOCK_RETRY_BUDGET, locked);
        taken.recv().unwrap();
        let started = std::time::Instant::now();
        let err = lock_dir(dir.path()).unwrap_err();
        let waited = started.elapsed();
        holder.join().unwrap();
        assert!(waited >= LOCK_RETRY_BUDGET, "gave up after {waited:?}");
        assert!(
            err.starts_with("another process holds the cache directory: "),
            "{err}"
        );
        assert!(
            err.ends_with(&format!(
                "(os error {})",
                rustix::io::Errno::WOULDBLOCK.raw_os_error()
            )),
            "{err}"
        );
    }
}

/// Writes `PROBE_BYTES` to a scratch file in `dir` with uncached I/O (`O_DIRECT` on Linux
/// and Android, `F_NOCACHE` on Apple platforms). Syncs it, reads a sector back the same way,
/// and returns the measured write rate in bytes per second. A directory whose filesystem refuses
/// direct I/O could take writes and fail every verified read. That would fill the quota with
/// unrestorable entries, so the cache stays off there. Examples include some tmpfs, overlay, and
/// encrypted home directories. A graceful stop plans its first wait from this rate before any
/// entry is written. Other platforms have no uncached open here, so the cache
/// stays off.
#[cfg(not(any(target_os = "linux", target_os = "android", target_vendor = "apple")))]
fn probe_direct_io(_dir: &Path) -> Result<f64, String> {
    Err("uncached I/O is not available on this platform, which the verified reads need".into())
}

#[cfg(not(any(target_os = "linux", target_os = "android", target_vendor = "apple")))]
fn probe_direct_io_cached(dir: &Path) -> Result<ProbeOutcome, String> {
    let rate = probe_direct_io(dir)?;
    Ok(ProbeOutcome {
        rate_bps: rate,
        from_cache: false,
        healthy: rate >= HEALTHY_DEFAULT_PROBE_FLOOR_BPS,
        sector_verify_ms: None,
        sector_baseline_ms: None,
        slow_reprobe: false,
        contention_reason: None,
        calibrated_read_bps: None,
        calibrated_read_dev_bps: None,
        calibrated_read_p95_bps: None,
        calibrated_read_samples: 0,
        calibrated_read_age_secs: 0,
        calibrated_read_max_bytes: 0,
        calibrated_write_bps: None,
        calibrated_write_dev_bps: None,
        calibrated_write_samples: 0,
        degraded_streak: 0,
    })
}

#[cfg(any(target_os = "linux", target_os = "android", target_vendor = "apple"))]
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
struct DirectProbeCache {
    v: u32,
    dev: u64,
    ino: u64,
    rate_bps: f64,
    /// True only for `rate_bps >= HEALTHY_DEFAULT_PROBE_FLOOR_BPS` at measurement time. Degraded
    /// entries are never treated as a healthy startup seed. They only carry a bounded re-probe
    /// cooldown to prevent probe storms under sustained contention.
    healthy: bool,
    ts: u64,
    /// Persisted observed verified read+landing throughput EWMA (bytes/sec).
    #[serde(default)]
    read_bps: Option<f64>,
    /// Persisted EWMA mean absolute deviation of observed read throughput (bytes/sec).
    #[serde(default)]
    read_dev_bps: Option<f64>,
    /// Persisted empirical P95 slow-tail read throughput (5th percentile throughput, bytes/sec).
    #[serde(default)]
    read_p95_bps: Option<f64>,
    #[serde(default)]
    read_samples: u32,
    #[serde(default)]
    read_ts: u64,
    /// Largest verified read payload (bytes) observed so far, for extrapolation confidence.
    #[serde(default)]
    read_max_bytes: u64,
    /// Persisted observed sustained KV save write throughput EWMA (bytes/sec).
    #[serde(default)]
    write_bps: Option<f64>,
    /// Persisted EWMA mean absolute deviation of observed sustained write throughput (bytes/sec).
    #[serde(default)]
    write_dev_bps: Option<f64>,
    #[serde(default)]
    write_samples: u32,
    #[serde(default)]
    write_ts: u64,
    /// Consecutive degraded reads carried across short-lived residency workers.
    #[serde(default)]
    degraded_streak: u32,
    /// Unix timestamp (seconds) of the latest degradation/contention event (0 = none).
    #[serde(default)]
    degraded_ts: u64,
    /// Persisted healthy single-sector O_DIRECT verification latency EWMA (ms).
    #[serde(default)]
    sector_baseline_ms: Option<f64>,
    /// Number of healthy single-sector verification samples folded into `sector_baseline_ms`.
    #[serde(default)]
    sector_samples: u32,
}

#[derive(Clone, Copy, Debug)]
struct ProbeOutcome {
    rate_bps: f64,
    from_cache: bool,
    healthy: bool,
    sector_verify_ms: Option<f64>,
    sector_baseline_ms: Option<f64>,
    slow_reprobe: bool,
    contention_reason: Option<&'static str>,
    calibrated_read_bps: Option<f64>,
    calibrated_read_dev_bps: Option<f64>,
    calibrated_read_p95_bps: Option<f64>,
    calibrated_read_samples: u32,
    calibrated_read_age_secs: u64,
    calibrated_read_max_bytes: u64,
    calibrated_write_bps: Option<f64>,
    calibrated_write_dev_bps: Option<f64>,
    calibrated_write_samples: u32,
    degraded_streak: u32,
}

#[cfg(any(target_os = "linux", target_os = "android", target_vendor = "apple"))]
#[derive(Clone, Copy, Debug)]
struct SectorContentionConfig {
    warn_ms: f64,
    rel_mult: f64,
    rel_floor_ms: f64,
}

#[cfg(any(target_os = "linux", target_os = "android", target_vendor = "apple"))]
fn probe_cache_ttl_secs() -> u64 {
    std::env::var(PROBE_CACHE_TTL_VAR)
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .unwrap_or(DEFAULT_PROBE_CACHE_TTL_SECS)
}

#[cfg(any(target_os = "linux", target_os = "android", target_vendor = "apple"))]
fn probe_degraded_cooldown_secs() -> u64 {
    std::env::var(PROBE_DEGRADED_COOLDOWN_VAR)
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .unwrap_or(DEFAULT_PROBE_DEGRADED_COOLDOWN_SECS)
}

#[cfg(any(target_os = "linux", target_os = "android", target_vendor = "apple"))]
fn probe_sector_warn_ms() -> f64 {
    std::env::var(PROBE_SECTOR_WARN_MS_VAR)
        .ok()
        .and_then(|v| v.trim().parse::<f64>().ok())
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(DEFAULT_PROBE_SECTOR_WARN_MS)
}

#[cfg(any(target_os = "linux", target_os = "android", target_vendor = "apple"))]
fn probe_sector_rel_mult() -> f64 {
    std::env::var(PROBE_SECTOR_REL_MULT_VAR)
        .ok()
        .and_then(|v| v.trim().parse::<f64>().ok())
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(DEFAULT_PROBE_SECTOR_REL_MULT)
}

#[cfg(any(target_os = "linux", target_os = "android", target_vendor = "apple"))]
fn probe_sector_rel_floor_ms() -> f64 {
    std::env::var(PROBE_SECTOR_REL_FLOOR_MS_VAR)
        .ok()
        .and_then(|v| v.trim().parse::<f64>().ok())
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(DEFAULT_PROBE_SECTOR_REL_FLOOR_MS)
}

#[cfg(any(target_os = "linux", target_os = "android", target_vendor = "apple"))]
fn probe_sector_contention_config() -> SectorContentionConfig {
    SectorContentionConfig {
        warn_ms: probe_sector_warn_ms(),
        rel_mult: probe_sector_rel_mult(),
        rel_floor_ms: probe_sector_rel_floor_ms(),
    }
}

#[cfg(any(target_os = "linux", target_os = "android", target_vendor = "apple"))]
fn now_unix_secs() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

#[cfg(any(target_os = "linux", target_os = "android", target_vendor = "apple"))]
fn dir_dev_ino(dir: &Path) -> Option<(u64, u64)> {
    use std::os::unix::fs::MetadataExt;
    let meta = std::fs::metadata(dir).ok()?;
    Some((meta.dev(), meta.ino()))
}

#[cfg(any(target_os = "linux", target_os = "android", target_vendor = "apple"))]
fn read_probe_cache_raw(dir: &Path) -> Option<DirectProbeCache> {
    let path = dir.join(PROBE_CACHE_FILE);
    let meta = std::fs::metadata(&path).ok()?;
    if !meta.is_file() || meta.len() > 4096 {
        return None;
    }
    let bytes = std::fs::read(&path).ok()?;
    let cached: DirectProbeCache = serde_json::from_slice(&bytes).ok()?;
    if cached.v != PROBE_CACHE_VERSION {
        return None;
    }
    let (dev, ino) = dir_dev_ino(dir)?;
    if cached.dev != dev || cached.ino != ino {
        return None;
    }
    Some(cached)
}

#[cfg(any(target_os = "linux", target_os = "android", target_vendor = "apple"))]
fn fresh_calibrated_rate(
    rate: Option<f64>,
    samples: u32,
    ts: u64,
    now_secs: u64,
    ttl_secs: u64,
) -> Option<f64> {
    if samples == 0 || ttl_secs == 0 {
        return None;
    }
    let age = now_secs.checked_sub(ts)?;
    if age > ttl_secs {
        return None;
    }
    rate.filter(|r| r.is_finite() && *r >= WRITE_RATE_FLOOR)
}

#[cfg(any(target_os = "linux", target_os = "android", target_vendor = "apple"))]
fn read_probe_cache(
    dir: &Path,
    now_secs: u64,
    ttl_secs: u64,
    degraded_cooldown_secs: u64,
) -> Option<DirectProbeCache> {
    if ttl_secs == 0 {
        return None;
    }
    let cached = read_probe_cache_raw(dir)?;
    let age = now_secs.checked_sub(cached.ts)?;
    if !cached.rate_bps.is_finite() || cached.rate_bps < WRITE_RATE_FLOOR {
        return None;
    }
    if cached.healthy {
        if cached.rate_bps < HEALTHY_DEFAULT_PROBE_FLOOR_BPS || age > ttl_secs {
            return None;
        }
    } else if degraded_cooldown_secs == 0 || age > degraded_cooldown_secs {
        return None;
    }
    Some(cached)
}

#[cfg(any(target_os = "linux", target_os = "android", target_vendor = "apple"))]
fn write_probe_cache_record(dir: &Path, payload: &DirectProbeCache) -> bool {
    use std::io::Write;
    use std::os::unix::fs::OpenOptionsExt;
    let Ok(bytes) = serde_json::to_vec(payload) else {
        return false;
    };
    let tmp = dir.join(format!(".direct-probe-cache.tmp-{}", std::process::id()));
    let wrote = (|| -> std::io::Result<()> {
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .mode(0o600)
            .open(&tmp)?;
        file.write_all(&bytes)?;
        drop(file);
        std::fs::rename(&tmp, dir.join(PROBE_CACHE_FILE))?;
        #[cfg(test)]
        TEST_PROFILE_PUBLICATIONS.set(TEST_PROFILE_PUBLICATIONS.get() + 1);
        Ok(())
    })();
    if wrote.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    wrote.is_ok()
}

#[cfg(any(target_os = "linux", target_os = "android", target_vendor = "apple"))]
fn write_probe_cache(
    dir: &Path,
    rate_bps: f64,
    healthy: bool,
    now_secs: u64,
    ttl_secs: u64,
    degraded_ts: u64,
    prior: Option<&DirectProbeCache>,
) {
    let Some((dev, ino)) = dir_dev_ino(dir) else {
        return;
    };
    // Preserve fresh observed read/write calibration and healthy sector baseline from the same
    // device+inode across probe refreshes so a fresh write probe never erases learned behavior.
    let (
        read_bps,
        read_dev_bps,
        read_p95_bps,
        read_samples,
        read_ts,
        read_max_bytes,
        write_bps,
        write_dev_bps,
        write_samples,
        write_ts,
        degraded_streak,
        sector_baseline_ms,
        sector_samples,
    ) = match prior {
        Some(p) if p.dev == dev && p.ino == ino => {
            let fresh_read =
                fresh_calibrated_rate(p.read_bps, p.read_samples, p.read_ts, now_secs, ttl_secs);
            let fresh_write =
                fresh_calibrated_rate(p.write_bps, p.write_samples, p.write_ts, now_secs, ttl_secs);
            let baseline = p
                .sector_baseline_ms
                .filter(|b| b.is_finite() && *b > 0.0 && p.sector_samples > 0);
            (
                fresh_read,
                if fresh_read.is_some() {
                    p.read_dev_bps.filter(|d| d.is_finite() && *d >= 0.0)
                } else {
                    None
                },
                if fresh_read.is_some() {
                    p.read_p95_bps
                        .filter(|r| r.is_finite() && *r >= WRITE_RATE_FLOOR)
                } else {
                    None
                },
                if fresh_read.is_some() {
                    p.read_samples
                } else {
                    0
                },
                p.read_ts,
                if fresh_read.is_some() {
                    p.read_max_bytes
                } else {
                    0
                },
                fresh_write,
                if fresh_write.is_some() {
                    p.write_dev_bps.filter(|d| d.is_finite() && *d >= 0.0)
                } else {
                    None
                },
                if fresh_write.is_some() {
                    p.write_samples
                } else {
                    0
                },
                p.write_ts,
                if healthy { 0 } else { p.degraded_streak },
                baseline,
                if baseline.is_some() {
                    p.sector_samples
                } else {
                    0
                },
            )
        }
        _ => (None, None, None, 0, 0, 0, None, None, 0, 0, 0, None, 0),
    };
    let payload = DirectProbeCache {
        v: PROBE_CACHE_VERSION,
        dev,
        ino,
        rate_bps,
        healthy,
        ts: now_secs,
        read_bps,
        read_dev_bps,
        read_p95_bps,
        read_samples,
        read_ts,
        read_max_bytes,
        write_bps,
        write_dev_bps,
        write_samples,
        write_ts,
        degraded_streak,
        degraded_ts,
        sector_baseline_ms,
        sector_samples,
    };
    write_probe_cache_record(dir, &payload);
}

#[cfg(any(target_os = "linux", target_os = "android", target_vendor = "apple"))]
fn open_direct_probe_file(path: &Path) -> Result<std::fs::File, String> {
    use std::os::unix::fs::OpenOptionsExt;
    let mut options = std::fs::OpenOptions::new();
    options
        .read(true)
        .write(true)
        .create(true)
        .truncate(true)
        .mode(0o600);
    #[cfg(any(target_os = "linux", target_os = "android"))]
    options.custom_flags(rustix::fs::OFlags::DIRECT.bits() as i32);
    let file = options
        .open(path)
        .map_err(|e| io_err("opening an uncached file", e))?;
    // Apple platforms have no open flag: the descriptor turns data caching off after the open.
    #[cfg(target_vendor = "apple")]
    rustix::fs::fcntl_nocache(&file, true).map_err(|e| io_err("turning data caching off", e))?;
    Ok(file)
}

/// Fast single-sector uncached open + write + readback (without `sync_all`) run before reusing a
/// cached probe rate. Verifies the filesystem still supports direct I/O without paying the full
/// `PROBE_BYTES` + `fsync` cost on every model switch. Returns wall latency in milliseconds.
#[cfg(any(target_os = "linux", target_os = "android", target_vendor = "apple"))]
fn verify_direct_io_sector(dir: &Path) -> Result<f64, String> {
    use std::os::unix::fs::FileExt;
    let sector = SECTOR as usize;
    let path = dir.join(format!(".direct-probe-check-{}", std::process::id()));
    let began = Instant::now();
    let outcome = (|| -> Result<f64, String> {
        let file = open_direct_probe_file(&path)?;
        let mut backing = vec![0u8; sector * 2];
        let skip = (sector - backing.as_ptr() as usize % sector) % sector;
        let buffer = &mut backing[skip..skip + sector];
        for (at, byte) in buffer.iter_mut().enumerate() {
            *byte = (at % 251) as u8;
        }
        let expected = buffer.to_vec();
        file.write_all_at(buffer, 0)
            .map_err(|e| io_err("an uncached write", e))?;
        buffer.fill(0);
        file.read_exact_at(buffer, 0)
            .map_err(|e| io_err("an uncached read", e))?;
        if buffer != expected.as_slice() {
            return Err("an uncached read returned other bytes than were written".into());
        }
        Ok(began.elapsed().as_secs_f64() * 1000.0)
    })();
    let _ = std::fs::remove_file(&path);
    outcome
}

#[cfg(any(target_os = "linux", target_os = "android", target_vendor = "apple"))]
fn probe_direct_io(dir: &Path) -> Result<f64, String> {
    use std::os::unix::fs::FileExt;
    let sector = SECTOR as usize;
    let path = dir.join(format!(".direct-probe-{}", std::process::id()));
    let outcome = (|| -> Result<f64, String> {
        let file = open_direct_probe_file(&path)?;
        // An uncached buffer must be sector-aligned.
        let mut backing = vec![0u8; PROBE_BYTES + sector];
        let skip = (sector - backing.as_ptr() as usize % sector) % sector;
        let buffer = &mut backing[skip..skip + PROBE_BYTES];
        for (at, byte) in buffer.iter_mut().enumerate() {
            *byte = (at % 251) as u8;
        }
        let began = Instant::now();
        file.write_all_at(buffer, 0)
            .map_err(|e| io_err("an uncached write", e))?;
        file.sync_all()
            .map_err(|e| io_err("syncing the probe file", e))?;
        let seconds = began.elapsed().as_secs_f64().max(1e-6);
        let expected = buffer[..sector].to_vec();
        buffer[..sector].fill(0);
        file.read_exact_at(&mut buffer[..sector], 0)
            .map_err(|e| io_err("an uncached read", e))?;
        if buffer[..sector] != expected[..] {
            return Err("an uncached read returned other bytes than were written".into());
        }
        Ok((PROBE_BYTES as f64 / seconds).max(WRITE_RATE_FLOOR))
    })();
    let _ = std::fs::remove_file(&path);
    outcome.map_err(|reason| {
        format!(
            "{} does not support direct I/O ({reason}), which the verified reads need",
            dir.display()
        )
    })
}

#[cfg(any(target_os = "linux", target_os = "android", target_vendor = "apple"))]
fn probe_direct_io_cached(dir: &Path) -> Result<ProbeOutcome, String> {
    let profile = std::env::var("FIFI_LOAD_PROFILE").as_deref() == Ok("1");
    let began = profile.then(Instant::now);
    let outcome = probe_direct_io_with(
        dir,
        now_unix_secs(),
        probe_cache_ttl_secs(),
        probe_degraded_cooldown_secs(),
        probe_sector_contention_config(),
    )?;
    if let Some(began) = began {
        let r = |v: f64| (v * 100.0).round() / 100.0;
        eprintln!(
            "fifi: load_profile {}",
            serde_json::json!({
                "phase": "kv_disk_probe",
                "from_cache": outcome.from_cache,
                "healthy": outcome.healthy,
                "probe_mib_s": r(outcome.rate_bps / (1024.0 * 1024.0)),
                "calibrated_read_mb_s": outcome.calibrated_read_bps.map(|b| r(b / 1e6)),
                "calibrated_write_mb_s": outcome.calibrated_write_bps.map(|b| r(b / 1e6)),
                "sector_verify_ms": outcome.sector_verify_ms.map(r),
                "sector_baseline_ms": outcome.sector_baseline_ms.map(r),
                "slow_reprobe": outcome.slow_reprobe,
                "contention_reason": outcome.contention_reason,
                "elapsed_ms": r(began.elapsed().as_secs_f64() * 1000.0),
            })
        );
    }
    Ok(outcome)
}

#[cfg(any(target_os = "linux", target_os = "android", target_vendor = "apple"))]
fn probe_direct_io_with(
    dir: &Path,
    now_secs: u64,
    ttl_secs: u64,
    degraded_cooldown_secs: u64,
    sector_cfg: SectorContentionConfig,
) -> Result<ProbeOutcome, String> {
    #[cfg(test)]
    let (sector_fn, probe_fn) = TEST_PROBE_FUNCS
        .with(|cell| cell.get())
        .unwrap_or((verify_direct_io_sector, probe_direct_io));
    #[cfg(not(test))]
    let (sector_fn, probe_fn) = (verify_direct_io_sector, probe_direct_io);
    probe_direct_io_core(
        dir,
        now_secs,
        ttl_secs,
        degraded_cooldown_secs,
        sector_cfg,
        sector_fn,
        probe_fn,
    )
}

#[cfg(any(target_os = "linux", target_os = "android", target_vendor = "apple"))]
struct CalibratedProbeFields {
    read_bps: Option<f64>,
    read_dev_bps: Option<f64>,
    read_p95_bps: Option<f64>,
    read_samples: u32,
    read_age_secs: u64,
    read_max_bytes: u64,
    write_bps: Option<f64>,
    write_dev_bps: Option<f64>,
    write_samples: u32,
}

#[cfg(any(target_os = "linux", target_os = "android", target_vendor = "apple"))]
fn calibrated_probe_fields(
    src: Option<&DirectProbeCache>,
    now_secs: u64,
    ttl_secs: u64,
) -> CalibratedProbeFields {
    let read_bps = src.and_then(|p| {
        fresh_calibrated_rate(p.read_bps, p.read_samples, p.read_ts, now_secs, ttl_secs)
    });
    let write_bps = src.and_then(|p| {
        fresh_calibrated_rate(p.write_bps, p.write_samples, p.write_ts, now_secs, ttl_secs)
    });
    let read_src = read_bps.and(src);
    let write_src = write_bps.and(src);
    CalibratedProbeFields {
        read_bps,
        read_dev_bps: read_src.and_then(|p| p.read_dev_bps.filter(|d| d.is_finite() && *d >= 0.0)),
        read_p95_bps: read_src.and_then(|p| {
            p.read_p95_bps
                .filter(|r| r.is_finite() && *r >= WRITE_RATE_FLOOR)
        }),
        read_samples: read_src.map_or(0, |p| p.read_samples),
        read_age_secs: read_src.map_or(0, |p| now_secs.saturating_sub(p.read_ts)),
        read_max_bytes: read_src.map_or(0, |p| p.read_max_bytes),
        write_bps,
        write_dev_bps: write_src
            .and_then(|p| p.write_dev_bps.filter(|d| d.is_finite() && *d >= 0.0)),
        write_samples: write_src.map_or(0, |p| p.write_samples),
    }
}

#[cfg(any(target_os = "linux", target_os = "android", target_vendor = "apple"))]
enum CachedSectorOutcome {
    Hit(Box<ProbeOutcome>),
    Reprobe {
        sector_verify_ms: f64,
        reason: &'static str,
    },
}

#[cfg(any(target_os = "linux", target_os = "android", target_vendor = "apple"))]
fn evaluate_cached_sector_check(
    dir: &Path,
    mut cached: DirectProbeCache,
    now_secs: u64,
    ttl_secs: u64,
    degraded_cooldown_secs: u64,
    sector_cfg: SectorContentionConfig,
    sector_check: impl Fn(&Path) -> Result<f64, String>,
) -> Result<CachedSectorOutcome, String> {
    let ms = match sector_check(dir) {
        Ok(ms) => ms,
        Err(reason) => {
            let _ = std::fs::remove_file(dir.join(PROBE_CACHE_FILE));
            return Err(format!(
                "{} does not support direct I/O ({reason}), which the verified reads need",
                dir.display()
            ));
        }
    };
    let abs_slow = sector_cfg.warn_ms > 0.0 && ms >= sector_cfg.warn_ms;
    let rel_slow = !abs_slow
        && cached.sector_samples >= SECTOR_BASELINE_MIN_SAMPLES
        && sector_cfg.rel_mult > 0.0
        && cached.sector_baseline_ms.is_some_and(|b| {
            b.is_finite() && b > 0.0 && ms >= sector_cfg.rel_floor_ms.max(b * sector_cfg.rel_mult)
        });
    let in_contention_cooldown = degraded_cooldown_secs > 0
        && cached.degraded_ts > 0
        && now_secs.saturating_sub(cached.degraded_ts) < degraded_cooldown_secs;
    if cached.healthy && (abs_slow || rel_slow) && !in_contention_cooldown {
        // Healthy seed showed absolute or relative sector-latency contention outside cooldown:
        // re-measure live storage.
        return Ok(CachedSectorOutcome::Reprobe {
            sector_verify_ms: ms,
            reason: if abs_slow { "absolute" } else { "relative" },
        });
    }
    let contention_reason = if cached.healthy && (abs_slow || rel_slow) && in_contention_cooldown {
        Some("cooldown_suppressed")
    } else {
        if cached.healthy && ms.is_finite() && ms > 0.0 {
            update_sector_baseline_ewma(dir, &mut cached, ms);
        }
        None
    };
    let cal = calibrated_probe_fields(Some(&cached), now_secs, ttl_secs);
    Ok(CachedSectorOutcome::Hit(Box::new(ProbeOutcome {
        rate_bps: cached.rate_bps,
        from_cache: true,
        healthy: cached.healthy,
        sector_verify_ms: Some(ms),
        sector_baseline_ms: cached.sector_baseline_ms,
        slow_reprobe: false,
        contention_reason,
        calibrated_read_bps: cal.read_bps,
        calibrated_read_dev_bps: cal.read_dev_bps,
        calibrated_read_p95_bps: cal.read_p95_bps,
        calibrated_read_samples: cal.read_samples,
        calibrated_read_age_secs: cal.read_age_secs,
        calibrated_read_max_bytes: cal.read_max_bytes,
        calibrated_write_bps: cal.write_bps,
        calibrated_write_dev_bps: cal.write_dev_bps,
        calibrated_write_samples: cal.write_samples,
        degraded_streak: cached.degraded_streak,
    })))
}

#[cfg(any(target_os = "linux", target_os = "android", target_vendor = "apple"))]
fn update_sector_baseline_ewma(dir: &Path, cached: &mut DirectProbeCache, ms: f64) {
    // Healthy non-contended sector check: refine drive baseline EWMA.
    let prev_baseline = cached
        .sector_baseline_ms
        .filter(|b| b.is_finite() && *b > 0.0);
    let updated = match prev_baseline {
        Some(prev) => SECTOR_BASELINE_EWMA_ALPHA * ms + (1.0 - SECTOR_BASELINE_EWMA_ALPHA) * prev,
        None => ms,
    };
    cached.sector_baseline_ms = Some(updated);
    cached.sector_samples = cached.sector_samples.saturating_add(1);
    let shifted = prev_baseline.is_none_or(|p| ((updated - p).abs() / p) >= 0.15);
    if cached.sector_samples <= 4 || shifted {
        write_probe_cache_record(dir, cached);
    }
}

#[cfg(any(target_os = "linux", target_os = "android", target_vendor = "apple"))]
fn probe_direct_io_core(
    dir: &Path,
    now_secs: u64,
    ttl_secs: u64,
    degraded_cooldown_secs: u64,
    sector_cfg: SectorContentionConfig,
    sector_check: impl Fn(&Path) -> Result<f64, String>,
    full_probe: impl Fn(&Path) -> Result<f64, String>,
) -> Result<ProbeOutcome, String> {
    let prior_raw = (ttl_secs > 0).then(|| read_probe_cache_raw(dir)).flatten();
    let mut sector_verify_ms = None;
    let mut slow_reprobe = false;
    let mut contention_reason: Option<&'static str> = None;
    if let Some(cached) = read_probe_cache(dir, now_secs, ttl_secs, degraded_cooldown_secs) {
        match evaluate_cached_sector_check(
            dir,
            cached,
            now_secs,
            ttl_secs,
            degraded_cooldown_secs,
            sector_cfg,
            sector_check,
        )? {
            CachedSectorOutcome::Hit(outcome) => return Ok(*outcome),
            CachedSectorOutcome::Reprobe {
                sector_verify_ms: ms,
                reason,
            } => {
                sector_verify_ms = Some(ms);
                slow_reprobe = true;
                contention_reason = Some(reason);
            }
        }
    }
    let rate = full_probe(dir)?;
    let healthy = rate >= HEALTHY_DEFAULT_PROBE_FLOOR_BPS;
    let cal = calibrated_probe_fields(prior_raw.as_ref(), now_secs, ttl_secs);
    let sector_baseline_ms = prior_raw.as_ref().and_then(|p| {
        p.sector_baseline_ms
            .filter(|b| b.is_finite() && *b > 0.0 && p.sector_samples > 0)
    });
    let degraded_streak = if healthy {
        0
    } else {
        prior_raw.as_ref().map_or(0, |p| p.degraded_streak)
    };
    let degraded_ts = if !healthy || slow_reprobe {
        now_secs
    } else {
        0
    };
    if ttl_secs > 0 {
        if healthy || degraded_cooldown_secs > 0 {
            write_probe_cache(
                dir,
                rate,
                healthy,
                now_secs,
                ttl_secs,
                degraded_ts,
                prior_raw.as_ref(),
            );
        } else {
            let _ = std::fs::remove_file(dir.join(PROBE_CACHE_FILE));
        }
    }
    Ok(ProbeOutcome {
        rate_bps: rate,
        from_cache: false,
        healthy,
        sector_verify_ms,
        sector_baseline_ms,
        slow_reprobe,
        contention_reason,
        calibrated_read_bps: cal.read_bps,
        calibrated_read_dev_bps: cal.read_dev_bps,
        calibrated_read_p95_bps: cal.read_p95_bps,
        calibrated_read_samples: cal.read_samples,
        calibrated_read_age_secs: cal.read_age_secs,
        calibrated_read_max_bytes: cal.read_max_bytes,
        calibrated_write_bps: cal.write_bps,
        calibrated_write_dev_bps: cal.write_dev_bps,
        calibrated_write_samples: cal.write_samples,
        degraded_streak,
    })
}

/// Synthetic startup direct-I/O probe rate (500 MiB/s) representing healthy NVMe. Unit tests inject
/// this deterministic probe throughput instead of benchmarking shared-host NVMe write speed.
#[cfg(test)]
pub(crate) const HEALTHY_TEST_PROBE_RATE_BPS: f64 = 500.0 * 1024.0 * 1024.0;

#[cfg(test)]
type ProbeHookFn = fn(&Path) -> Result<f64, String>;

#[cfg(test)]
type TestProbeFuncs = (ProbeHookFn, ProbeHookFn);

#[cfg(test)]
thread_local! {
    static TEST_PROFILE_PUBLICATIONS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// Optional synthetic `probe_rate` (`bytes/sec`) injected for deterministic `#[cfg(test)]` runs.
    static TEST_PROBE_RATE: std::cell::Cell<Option<f64>> = const { std::cell::Cell::new(None) };
    /// Optional synthetic `(verify_sector, full_probe)` hooks injected for deterministic cache-policy
    /// calibration tests without contending with parallel host scratch I/O.
    static TEST_PROBE_FUNCS: std::cell::Cell<Option<TestProbeFuncs>> =
        const { std::cell::Cell::new(None) };
}

/// Runs `body` with injected `(sector_check, full_probe)` hooks inside [`probe_direct_io_with`]
/// while restoring the previous thread-local setting cleanly on unwind.
#[cfg(test)]
pub(crate) fn with_test_probe_funcs<T>(
    sector_check: ProbeHookFn,
    full_probe: ProbeHookFn,
    body: impl FnOnce() -> T,
) -> T {
    struct Reset(Option<TestProbeFuncs>);
    impl Drop for Reset {
        fn drop(&mut self) {
            TEST_PROBE_FUNCS.with(|cell| cell.set(self.0));
        }
    }
    let prev = TEST_PROBE_FUNCS.with(|cell| cell.replace(Some((sector_check, full_probe))));
    let _guard = Reset(prev);
    body()
}

/// Runs `body` with an injected startup `probe_rate` (`bytes/sec`), avoiding live `O_DIRECT`
/// scratch-write benchmarking in [`KvDisk::open`] while preserving all production thresholds.
#[cfg(test)]
pub(crate) fn with_test_probe_rate<T>(rate_bps: f64, body: impl FnOnce() -> T) -> T {
    struct Reset(Option<f64>);
    impl Drop for Reset {
        fn drop(&mut self) {
            TEST_PROBE_RATE.with(|cell| cell.set(self.0));
        }
    }
    let clamped = if rate_bps.is_finite() {
        rate_bps.max(WRITE_RATE_FLOOR)
    } else {
        WRITE_RATE_FLOOR
    };
    let prev = TEST_PROBE_RATE.with(|cell| cell.replace(Some(clamped)));
    let _guard = Reset(prev);
    body()
}

impl KvDisk {
    /// Opens (or creates) the cache under `dir` for this load. Entries of other loads stay and age
    /// out by use order. Entries that fail to parse or lack an object are removed.
    pub(crate) fn open(
        dir: &Path,
        quota_bytes: u64,
        load: &LoadIdentity,
    ) -> Result<(Self, OpenReport), String> {
        Self::open_with_legacy(dir, quota_bytes, load, None)
    }

    /// Opens (or creates) the cache under `dir` for `load`, optionally admitting verified reads
    /// from one compatible `legacy` load identity for lossless read-time migration.
    pub(crate) fn open_with_legacy(
        dir: &Path,
        quota_bytes: u64,
        load: &LoadIdentity,
        legacy: Option<&LoadIdentity>,
    ) -> Result<(Self, OpenReport), String> {
        if !load.is_complete() {
            return Err(
                "the load identity is incomplete: no cache entry is written or read".into(),
            );
        }
        if legacy.is_some_and(|l| !l.is_complete()) {
            return Err("the legacy load identity is incomplete".into());
        }
        crate::storage_guard::require_local(dir, "the KV cache directory")
            .map_err(|e| e.describe())?;
        let lock = lock_dir(dir)?;
        let dir =
            std::fs::canonicalize(dir).map_err(|e| io_err("resolving the cache directory", e))?;
        let (probe_outcome, synthetic_probe) = {
            #[cfg(test)]
            let fake = TEST_PROBE_RATE.with(|cell| cell.get());
            #[cfg(not(test))]
            let fake: Option<f64> = None;
            match fake {
                Some(rate) => (
                    ProbeOutcome {
                        rate_bps: rate,
                        from_cache: false,
                        healthy: rate >= HEALTHY_DEFAULT_PROBE_FLOOR_BPS,
                        sector_verify_ms: None,
                        sector_baseline_ms: None,
                        slow_reprobe: false,
                        contention_reason: None,
                        calibrated_read_bps: None,
                        calibrated_read_dev_bps: None,
                        calibrated_read_p95_bps: None,
                        calibrated_read_samples: 0,
                        calibrated_read_age_secs: 0,
                        calibrated_read_max_bytes: 0,
                        calibrated_write_bps: None,
                        calibrated_write_dev_bps: None,
                        calibrated_write_samples: 0,
                        degraded_streak: 0,
                    },
                    true,
                ),
                None => (probe_direct_io_cached(&dir)?, false),
            }
        };
        let probe_rate = probe_outcome.rate_bps;
        let root = DiskRoot::open_or_create(&dir, credential_scope(), billing_engine())
            .map_err(|e| format!("opening the cache root: {e}"))?;
        let identity = load.record();
        let namespace = identity.namespace();
        let legacy_identity = legacy.map(LoadIdentity::record);
        let legacy_namespace = legacy_identity
            .as_ref()
            .map(Identity::namespace)
            .filter(|ns| *ns != namespace);
        let mut report = OpenReport {
            quota_bytes,
            ..OpenReport::default()
        };
        let (entries, _unknown_entries, _unknown_entry_bytes, unknown_entry_paths) =
            root.list_entries_detailed().map_err(|e| e.to_string())?;
        let (objects, _unknown_objects, _unknown_object_bytes, unknown_object_paths) =
            root.list_objects_detailed().map_err(|e| e.to_string())?;
        let object_sizes: std::collections::HashMap<[u8; 32], u64> =
            objects.iter().map(|(id, _, size)| (id.0, *size)).collect();
        let mut ordered = entries;
        ordered.sort_by_key(|(_, modified, _)| *modified);
        let expected = OpenMatch {
            namespace: &namespace,
            identity: &identity,
            legacy_namespace: legacy_namespace.as_ref(),
            legacy_identity: legacy_identity.as_ref(),
        };
        let OpenEntryScan {
            records,
            incompatible,
            mut unreclaimed_files,
            mut retained_foreign,
        } = scan_open_entries(&root, ordered, &object_sizes, &expected, &mut report);
        let named: HashSet<[u8; 32]> = records
            .iter()
            .flat_map(|record| record.objects.iter().map(|(id, _)| id.0))
            .collect();
        if !incompatible {
            for (id, _, size) in &objects {
                if !named.contains(&id.0) {
                    if !root.remove_object(id) {
                        unreclaimed_files.insert((UnreclaimedKind::Object, id.0), *size);
                    }
                    report.orphans += 1;
                }
            }
        } else {
            for (id, _, size) in &objects {
                if !named.contains(&id.0) {
                    retained_foreign.push((root.object_path(id), *size));
                }
            }
        }
        retained_foreign.extend(unknown_entry_paths);
        retained_foreign.extend(unknown_object_paths);
        let retained_foreign_bytes = retained_foreign.iter().map(|(_, bytes)| *bytes).sum();
        let staging_unreclaimed_bytes = root.unreclaimed_staging_bytes();
        let root_key = root.root_key();
        let clock = records.len() as u64;
        let mut manifest_bytes_total = 0u64;
        let mut unique_object_bytes = 0u64;
        let mut object_refs = std::collections::HashMap::new();
        let mut record_shas = std::collections::HashMap::new();
        let mut lru_order = std::collections::BTreeSet::new();
        let mut sha_indices = std::collections::HashMap::new();
        let mut prefix_index = std::collections::HashMap::new();
        for (idx, record) in records.iter().enumerate() {
            State::index_record_fields(
                &mut manifest_bytes_total,
                &mut unique_object_bytes,
                &mut object_refs,
                &mut record_shas,
                &mut prefix_index,
                record,
            );
            State::index_record_pos(&mut lru_order, &mut sha_indices, idx, record);
        }
        let state = State {
            aborted: HashSet::new(),
            records,
            clock,
            reserved: 0,
            reading: std::collections::HashMap::new(),
            quota: quota_bytes,
            evicted: 0,
            namespace,
            legacy_namespace,
            identity,
            pinned: std::collections::HashMap::new(),
            pinned_retained: std::collections::HashMap::new(),
            pinned_bytes: std::collections::HashMap::new(),
            unreclaimed_files,
            retained_foreign,
            retained_foreign_bytes,
            staging_unreclaimed_bytes,
            root_key,
            deferred_corrupt_entries: Vec::new(),
            deferred_corrupt_objects: Vec::new(),
            manifest_bytes_total,
            unique_object_bytes,
            object_refs,
            verified_live: HashSet::new(),
            #[cfg(unix)]
            verified_live_stamps: std::collections::HashMap::new(),
            objects_dirty: false,
            record_shas,
            lru_order,
            sha_indices,
            prefix_index,
            shared_budget: None,
            tracked_committed_bytes: 0,
            tracked_evictions: 0,
        };
        let is_btrfs = path_is_btrfs(&dir);
        let finish_max_workers = finish_worker_limit(
            is_btrfs,
            std::thread::available_parallelism().map_or(FINISH_WORKERS, NonZeroUsize::get),
        );
        let read_max_workers = read_worker_limit(
            cfg!(target_vendor = "apple"),
            is_btrfs,
            probe_outcome
                .calibrated_read_bps
                .filter(|_| probe_outcome.healthy),
        );
        let shared = Arc::new(Shared {
            root,
            base_load: load.clone(),
            legacy_base_load: legacy.cloned(),
            finish_max_workers,
            is_btrfs,
            read_max_workers: AtomicUsize::new(read_max_workers),
            state: Mutex::new(state),
            extra_read_rings: Mutex::new(ExtraReadRingPool::default()),
            write_recycle: Mutex::new(WriteChunkRecyclePool::default()),
        });
        // A quota below what the directory already holds (the disk filled up since, or the
        // operator lowered it) removes the least recently used entries now, so the bytes never
        // sit stranded above the quota with nothing able to write.
        {
            let mut state = shared.lock();
            shared.evict_for(&mut state, 0);
            state.reconcile_retained_foreign();
            report.evicted = state.evicted;
            report.used_bytes = state.used();
        }
        let (commands, command_rx) = mpsc::sync_channel(WRITER_QUEUE + 2);
        let (event_tx, events) = mpsc::channel();
        let writer = {
            let shared = Arc::clone(&shared);
            std::thread::Builder::new()
                .name("kv-disk-writer".into())
                .spawn(move || writer_loop(&shared, &command_rx, &event_tx))
                .map_err(|e| io_err("starting the writer", e))?
        };
        let mut rings = Vec::with_capacity(READ_WORKERS);
        for _ in 0..READ_WORKERS {
            rings.push(
                ODirectRing::new(
                    NonZeroUsize::MIN,
                    NonZeroU64::new((CHUNK_BYTES as u64) + SECTOR).expect("a nonzero span"),
                    aligned_ring_buffer(),
                )
                .map_err(|e| format!("the read ring: {e}"))?,
            );
        }
        Ok((
            Self {
                shared,
                commands,
                events,
                writer: Some(writer),
                rings,
                async_reads: Vec::new(),
                next_read_id: 1,
                next_id: 0,
                recent_saves: std::sync::Mutex::new(std::collections::VecDeque::new()),
                saved_total: std::sync::atomic::AtomicU64::new(0),
                probe_rate,
                calibrated_read_bps: probe_outcome.calibrated_read_bps,
                calibrated_read_dev_bps: probe_outcome.calibrated_read_dev_bps,
                calibrated_read_p95_bps: probe_outcome.calibrated_read_p95_bps,
                calibrated_read_samples: probe_outcome.calibrated_read_samples,
                calibrated_read_age_secs: probe_outcome.calibrated_read_age_secs,
                calibrated_read_max_bytes: probe_outcome.calibrated_read_max_bytes,
                calibrated_write_bps: probe_outcome.calibrated_write_bps,
                calibrated_write_dev_bps: probe_outcome.calibrated_write_dev_bps,
                calibrated_write_samples: probe_outcome.calibrated_write_samples,
                sector_verify_ms: probe_outcome.sector_verify_ms,
                sector_baseline_ms: probe_outcome.sector_baseline_ms,
                initial_degraded_streak: probe_outcome.degraded_streak,
                synthetic_probe,
                last_profile_write: std::sync::Mutex::new(None),
                runtime_degraded: AtomicBool::new(false),
                min_free: MIN_FREE_RESERVE,
                dir,
                _lock: lock,
            },
            report,
        ))
    }

    /// Attaches the authoritative [`SharedDiskBudget`] and seeds current on-disk committed bytes
    /// and evictions so reservation credits and reader fences coordinate across both tiers.
    pub(crate) fn attach_shared_budget(&mut self, budget: Arc<SharedDiskBudget>) {
        let kv_quota = budget.kv_disk_quota_bytes();
        let mut state = self.shared.lock();
        state.reconcile_retained_foreign();
        let root_key = state.root_key;
        state.quota = state.quota.min(kv_quota);
        self.shared.evict_for(&mut state, 0);
        let used = state.used();
        let evictions = state.evicted;
        let already_attached = state
            .shared_budget
            .as_ref()
            .is_some_and(|existing| Arc::ptr_eq(existing, &budget));
        if already_attached {
            budget.reconcile_kv_root(
                root_key,
                state.tracked_committed_bytes,
                used,
                state.tracked_evictions,
                evictions,
            );
        } else {
            budget.attach_persistent_kv_root(root_key, used, evictions);
        }
        state.tracked_committed_bytes = used;
        state.tracked_evictions = evictions;
        state.shared_budget = Some(budget);
    }

    pub(crate) fn sync_shared_budget(&self) {
        let mut state = self.shared.lock();
        state.reconcile_retained_foreign();
        self.shared.drain_deferred_corrupt_purges(&mut state);
        self.shared.sync_budget_usage(&mut state);
    }

    pub(crate) fn quota_bytes(&self) -> u64 {
        self.shared.lock().quota
    }

    /// Startup O_DIRECT probe throughput (bytes/sec) measured at cache open.
    pub(crate) fn probe_rate(&self) -> f64 {
        self.probe_rate
    }

    /// Persisted observed verified read+landing throughput (bytes/sec) loaded at open. Requires
    /// freshness and a match to this cache directory's `(st_dev, st_ino)`.
    pub(crate) fn calibrated_read_bps(&self) -> Option<f64> {
        self.calibrated_read_bps
    }

    /// Persisted EWMA mean absolute deviation of observed read throughput (bytes/sec).
    pub(crate) fn calibrated_read_dev_bps(&self) -> Option<f64> {
        self.calibrated_read_dev_bps
    }

    /// Persisted empirical P95 slow-tail read throughput (bytes/sec).
    pub(crate) fn calibrated_read_p95_bps(&self) -> Option<f64> {
        self.calibrated_read_p95_bps
    }

    /// Persisted verified read sample count loaded at open.
    pub(crate) fn calibrated_read_samples(&self) -> u32 {
        self.calibrated_read_samples
    }

    /// Largest verified read payload (bytes) observed in persisted calibration.
    pub(crate) fn calibrated_read_max_bytes(&self) -> u64 {
        self.calibrated_read_max_bytes
    }

    /// Persisted observed sustained KV write throughput (bytes/sec) loaded at open for a fresh
    /// write calibration.
    pub(crate) fn calibrated_write_bps(&self) -> Option<f64> {
        self.calibrated_write_bps
    }

    /// Constructs a [`cost_model::StorageDeviceProfile`] reflecting this handle's startup probe,
    /// persisted read/write calibration, sector latency baseline, and live degradation state.
    pub(crate) fn device_profile(&self) -> cost_model::StorageDeviceProfile {
        cost_model::StorageDeviceProfile::from_calibration(
            self.probe_rate,
            self.calibrated_read_bps,
            self.calibrated_read_dev_bps,
            self.calibrated_read_p95_bps,
            self.calibrated_read_samples,
            self.calibrated_read_age_secs,
            self.calibrated_read_max_bytes,
            self.calibrated_write_bps,
            self.calibrated_write_dev_bps,
            self.calibrated_write_samples,
            self.sector_verify_ms,
            self.sector_baseline_ms,
            self.is_runtime_degraded(),
        )
    }

    /// Best current verified read throughput (bytes/sec) from F3d calibration, bounded by the
    /// live startup probe rate so write-GC-degraded drives do not oversubscribe.
    pub(crate) fn effective_read_bps(&self) -> f64 {
        self.calibrated_read_bps
            .map_or(self.probe_rate, |cal| cal.min(self.probe_rate))
    }

    /// Best current sustained write throughput (bytes/sec) from live saves, persisted F3d write
    /// calibration, or startup probe fallback.
    pub(crate) fn effective_write_bps(&self) -> f64 {
        match self.write_rate() {
            (rate, RateSource::Saves) => rate,
            (probe, RateSource::Probe) => self.calibrated_write_bps.unwrap_or(probe),
        }
    }

    /// Persisted consecutive degraded-read streak carried across short-lived workers.
    pub(crate) fn initial_degraded_streak(&self) -> u32 {
        self.initial_degraded_streak
    }

    /// Records or clears runtime storage degradation observed on this open handle (write failures
    /// or sustained slow reads), immediately tightening live concurrency and health reporting.
    pub(crate) fn set_runtime_degraded(&self, degraded: bool) {
        self.runtime_degraded.store(degraded, Ordering::Relaxed);
    }

    /// Whether runtime storage degradation is currently active on this open handle.
    pub(crate) fn is_runtime_degraded(&self) -> bool {
        self.runtime_degraded.load(Ordering::Relaxed)
    }

    /// Marks the persisted device profile unhealthy (or removes it as uncalibrated) so future
    /// starts re-probe live storage. This avoids trusting a stale optimistic startup seed. Any
    /// learned real-workload read calibration on the same device stays preserved.
    pub(crate) fn invalidate_probe_cache(&self) {
        #[cfg(any(target_os = "linux", target_os = "android", target_vendor = "apple"))]
        {
            if self.synthetic_probe {
                return;
            }
            let ttl = probe_cache_ttl_secs();
            let now = now_unix_secs();
            if ttl > 0
                && let Some(mut record) = read_probe_cache_raw(&self.dir)
                && fresh_calibrated_rate(
                    record.read_bps,
                    record.read_samples,
                    record.read_ts,
                    now,
                    ttl,
                )
                .is_some()
            {
                record.healthy = false;
                record.ts = 0;
                record.degraded_ts = now;
                write_probe_cache_record(&self.dir, &record);
                return;
            }
        }
        let _ = std::fs::remove_file(self.dir.join(PROBE_CACHE_FILE));
    }

    /// Persists an observed verified read+landing throughput EWMA (`bytes/sec`), deviation EWMA,
    /// and empirical P95 slow-tail rate into the device-scoped profile. Also stores max observed
    /// payload size and degradation streak. Debounced to avoid write amplification. Returns true
    /// on publication.
    pub(crate) fn record_observed_read_bps(
        &self,
        read_bps: f64,
        read_dev_bps: Option<f64>,
        read_p95_bps: Option<f64>,
        read_max_bytes: u64,
        degraded_streak: u32,
        invalidate_probe: bool,
    ) -> bool {
        #[cfg(any(target_os = "linux", target_os = "android", target_vendor = "apple"))]
        {
            if !read_bps.is_finite() || read_bps < WRITE_RATE_FLOOR {
                return false;
            }
            let effective_bps = (!self.is_runtime_degraded()).then_some(read_bps);
            let next_limit = read_worker_limit(
                cfg!(target_vendor = "apple"),
                self.shared.is_btrfs,
                effective_bps,
            );
            self.shared
                .read_max_workers
                .store(next_limit, Ordering::Relaxed);
            if self.synthetic_probe {
                return false;
            }
            let ttl = probe_cache_ttl_secs();
            if ttl == 0 {
                return false;
            }
            let now_inst = Instant::now();
            {
                let mut guard = self
                    .last_profile_write
                    .lock()
                    .unwrap_or_else(|p| p.into_inner());
                let should_write = match &*guard {
                    None => true,
                    Some(prev) => {
                        let streak_changed = prev.degraded_streak != degraded_streak;
                        let shifted = prev
                            .read_bps
                            .is_none_or(|p| ((read_bps - p).abs() / p) >= 0.10);
                        let aged = prev.at.elapsed().as_secs() >= PROFILE_PERSIST_MIN_INTERVAL_SECS;
                        streak_changed || shifted || aged
                    }
                };
                if !should_write {
                    return false;
                }
                let prev_write = guard.as_ref().and_then(|p| p.write_bps);
                *guard = Some(LastProfileWrite {
                    at: now_inst,
                    read_bps: Some(read_bps),
                    write_bps: prev_write,
                    degraded_streak,
                });
            }
            let now = now_unix_secs();
            let Some((dev, ino)) = dir_dev_ino(&self.dir) else {
                return false;
            };
            let mut record = read_probe_cache_raw(&self.dir).unwrap_or(DirectProbeCache {
                v: PROBE_CACHE_VERSION,
                dev,
                ino,
                rate_bps: self.probe_rate,
                healthy: !self.is_runtime_degraded()
                    && self.probe_rate >= HEALTHY_DEFAULT_PROBE_FLOOR_BPS,
                ts: now,
                read_bps: None,
                read_dev_bps: None,
                read_p95_bps: None,
                read_samples: 0,
                read_ts: 0,
                read_max_bytes: 0,
                write_bps: None,
                write_dev_bps: None,
                write_samples: 0,
                write_ts: 0,
                degraded_streak: 0,
                degraded_ts: 0,
                sector_baseline_ms: None,
                sector_samples: 0,
            });
            record.read_bps = Some(read_bps);
            if let Some(dev) = read_dev_bps.filter(|d| d.is_finite() && *d >= 0.0) {
                record.read_dev_bps = Some(dev);
            }
            if let Some(p95) = read_p95_bps.filter(|r| r.is_finite() && *r >= WRITE_RATE_FLOOR) {
                record.read_p95_bps = Some(p95);
            }
            record.read_max_bytes = record.read_max_bytes.max(read_max_bytes);
            record.read_samples = record.read_samples.saturating_add(1);
            record.read_ts = now;
            record.degraded_streak = degraded_streak;
            if invalidate_probe {
                record.ts = 0;
            }
            if invalidate_probe || self.is_runtime_degraded() {
                record.healthy = false;
                record.degraded_ts = now;
            }
            write_probe_cache_record(&self.dir, &record)
        }
        #[cfg(not(any(target_os = "linux", target_os = "android", target_vendor = "apple")))]
        {
            let _ = (
                read_bps,
                read_dev_bps,
                read_p95_bps,
                read_max_bytes,
                degraded_streak,
                invalidate_probe,
            );
            false
        }
    }

    /// Persists an observed sustained KV save throughput sample (`bytes/sec`) into the device
    /// profile (debounced).
    fn record_observed_write_bps(&self, sample_bps: f64) {
        #[cfg(any(target_os = "linux", target_os = "android", target_vendor = "apple"))]
        {
            if self.synthetic_probe || !sample_bps.is_finite() || sample_bps < WRITE_RATE_FLOOR {
                return;
            }
            let ttl = probe_cache_ttl_secs();
            if ttl == 0 {
                return;
            }
            let now_inst = Instant::now();
            {
                let mut guard = self
                    .last_profile_write
                    .lock()
                    .unwrap_or_else(|p| p.into_inner());
                let should_write = match &*guard {
                    None => true,
                    Some(prev) => {
                        let shifted = prev
                            .write_bps
                            .is_none_or(|p| ((sample_bps - p).abs() / p) >= 0.10);
                        let aged = prev.at.elapsed().as_secs() >= PROFILE_PERSIST_MIN_INTERVAL_SECS;
                        shifted || aged
                    }
                };
                if !should_write {
                    return;
                }
                let prev_read = guard.as_ref().and_then(|p| p.read_bps);
                let prev_streak = guard.as_ref().map_or(0, |p| p.degraded_streak);
                *guard = Some(LastProfileWrite {
                    at: now_inst,
                    read_bps: prev_read,
                    write_bps: Some(sample_bps),
                    degraded_streak: prev_streak,
                });
            }
            let now = now_unix_secs();
            let Some((dev, ino)) = dir_dev_ino(&self.dir) else {
                return;
            };
            let mut record = read_probe_cache_raw(&self.dir).unwrap_or(DirectProbeCache {
                v: PROBE_CACHE_VERSION,
                dev,
                ino,
                rate_bps: self.probe_rate,
                healthy: !self.is_runtime_degraded()
                    && self.probe_rate >= HEALTHY_DEFAULT_PROBE_FLOOR_BPS,
                ts: now,
                read_bps: None,
                read_dev_bps: None,
                read_p95_bps: None,
                read_samples: 0,
                read_ts: 0,
                read_max_bytes: 0,
                write_bps: None,
                write_dev_bps: None,
                write_samples: 0,
                write_ts: 0,
                degraded_streak: 0,
                degraded_ts: 0,
                sector_baseline_ms: None,
                sector_samples: 0,
            });
            let prev_write = record.write_bps;
            let updated_write = match prev_write {
                Some(prev) => {
                    PROFILE_WRITE_EWMA_ALPHA * sample_bps + (1.0 - PROFILE_WRITE_EWMA_ALPHA) * prev
                }
                None => sample_bps,
            };
            if let Some(prev) = prev_write {
                let abs_err = (sample_bps - prev).abs();
                record.write_dev_bps = Some(match record.write_dev_bps {
                    Some(prev_dev) => 0.25 * abs_err + 0.75 * prev_dev,
                    None => abs_err,
                });
            }
            record.write_bps = Some(updated_write);
            record.write_samples = record.write_samples.saturating_add(1);
            record.write_ts = now;
            write_probe_cache_record(&self.dir, &record);
        }
        #[cfg(not(any(target_os = "linux", target_os = "android", target_vendor = "apple")))]
        let _ = sample_bps;
    }

    /// Maximum concurrent background NVMe readers permitted for this drive. Value is `1` on
    /// slow/degraded drives to prevent IOPS thrashing, `DEFAULT_CONCURRENT_ASYNC_READS` (2)
    /// on healthy NVMe, or `1..=READ_WORKERS` with explicit `FIFI_ASYNC_DISK_MAX_READERS`.
    /// Delegates to [`cost_model::StorageDeviceProfile::recommended_read_concurrency`].
    /// Keeps the conservative NAND write-GC clamp by default and allows opt-in evaluation
    /// via `FIFI_KV_CACHE_GC_ALLOW_CONCURRENT_READS=1`.
    pub(crate) fn max_concurrent_async_reads(&self) -> usize {
        if let Ok(raw) = std::env::var(ASYNC_DISK_MAX_READERS_VAR)
            && let Ok(n) = raw.trim().parse::<usize>()
        {
            return n.clamp(1, READ_WORKERS);
        }
        self.device_profile().recommended_read_concurrency(
            DEFAULT_CONCURRENT_ASYNC_READS.min(READ_WORKERS),
            cost_model::gc_allow_concurrent_reads_from_env(),
        )
    }

    /// Total `ODirectRing`s currently acquired across all in-flight asynchronous NVMe reads.
    pub(crate) fn active_checked_out_rings(&self) -> usize {
        self.async_reads.iter().map(|r| r.checked_out_rings).sum()
    }

    /// Free `ODirectRing`s currently available in the local pool.
    #[cfg(test)]
    pub(crate) fn available_rings(&self) -> usize {
        self.rings.len()
    }

    /// Selects how many `ODirectRing`s (`0..=READ_WORKERS`) to acquire for a new asynchronous NVMe
    /// read of `object_count` objects (`landing_len` bytes). Bounded by the global `READ_WORKERS`
    /// pool. Guided by F3d / `ResourceCostEstimator` throughput and contention.
    pub(crate) fn select_async_read_rings(
        &self,
        object_count: usize,
        landing_len: usize,
        write_active: bool,
        reserve_peer_ring: bool,
        estimator_read_bps: Option<f64>,
        adaptive_enabled: bool,
    ) -> usize {
        let max_readers = self.max_concurrent_async_reads();
        if self.async_reads.len() >= max_readers || self.rings.is_empty() {
            return 0;
        }
        if !adaptive_enabled || object_count <= 1 || landing_len < PARALLEL_READ_MIN_BYTES {
            return 1;
        }
        // Any drive with runtime degradation or a slow/GC-recovering startup write probe stays
        // strictly clamped to 1 ring so parallel reads never thrash drive IOPS.
        if self.is_runtime_degraded() || self.probe_rate < CONCURRENT_READ_RATE_FLOOR {
            return 1;
        }
        // Distinguish read capacity from the single-stream 8 MiB fsynced startup write probe
        // (e.g., Apple Silicon APFS F_NOCACHE write probe ~480 MiB/s vs >1.5 GB/s parallel reads):
        // prefer live estimator / F3d calibrated read throughput, falling back to the 2.2x write
        // probe read prior used by HostStoreDisk::open.
        let read_capacity_bps = estimator_read_bps
            .filter(|r| r.is_finite() && *r > 0.0)
            .or(self.calibrated_read_bps)
            .unwrap_or(self.probe_rate * 2.2);
        if read_capacity_bps < CONCURRENT_READ_RATE_FLOOR {
            return 1;
        }
        let mut target = if read_capacity_bps >= FAST_PARALLEL_READ_RATE_FLOOR {
            READ_WORKERS
        } else {
            2
        };
        if write_active {
            target = if read_capacity_bps >= FAST_PARALLEL_READ_RATE_FLOOR {
                target.saturating_sub(1).max(2)
            } else {
                1
            };
        }
        if let Ok(raw) = std::env::var(ASYNC_DISK_MAX_RINGS_PER_READ_VAR)
            && let Ok(cap) = raw.trim().parse::<usize>()
        {
            target = target.min(cap.clamp(1, READ_WORKERS));
        }
        let available = self.rings.len();
        // When pooled multi-session concurrency can admit a second concurrent async restore,
        // reserve 1 ring for an incoming peer so competing restores start immediately instead of
        // waiting behind a solo reader while keeping global ring ownership <= READ_WORKERS.
        let reserve = usize::from(
            reserve_peer_ring && max_readers > 1 && self.async_reads.is_empty() && available > 1,
        );
        let usable = available.saturating_sub(reserve).max(1);
        target.min(usable).min(object_count).max(1)
    }

    fn replenish_rings(&mut self) {
        while self.rings.len() + self.active_checked_out_rings() < READ_WORKERS {
            match ODirectRing::new(
                NonZeroUsize::MIN,
                NonZeroU64::new((CHUNK_BYTES as u64) + SECTOR).expect("a nonzero span"),
                aligned_ring_buffer(),
            ) {
                Ok(ring) => self.rings.push(ring),
                Err(_) => break,
            }
        }
    }

    /// Switches the active tenant/namespace scope for subsequent lookups and writes while leaving
    /// already-queued background writes and reads pinned to the namespace they started under.
    pub(crate) fn set_tenant_scope(&self, tenant_scope: Option<&str>) {
        let scope = tenant_scope.unwrap_or_default();
        let scoped = self.shared.base_load.with_tenant_scope(scope);
        let identity = scoped.record();
        let namespace = identity.namespace();
        let legacy_namespace = self.shared.legacy_namespace_for(scope, namespace);
        let mut state = self.shared.lock();
        state.namespace = namespace;
        state.legacy_namespace = legacy_namespace;
        state.identity = identity;
    }

    /// Longest persisted key of this load that is a prefix of (or equal to) `key`.
    pub(crate) fn longest_stored_prefix_len(&self, key: &[u32]) -> usize {
        self.scoped_longest_prefix(key, None).1
    }

    fn scoped_longest_prefix(&self, key: &[u32], tenant_scope: Option<&str>) -> ([u8; 32], usize) {
        let state = self.shared.lock();
        let (namespace, _) = self.shared.scope_pair(&state, tenant_scope);
        let len = state
            .prefix_index
            .get(&namespace)
            .and_then(|trie| trie.longest_prefix(key, key.len()))
            .map_or(0, |(len, _)| len);
        (namespace, len)
    }

    /// Entries removed to stay inside the quota since open.
    pub(crate) fn evicted(&self) -> u64 {
        self.shared.lock().evicted
    }

    /// Bytes the stored entries occupy.
    pub(crate) fn used_bytes(&self) -> u64 {
        self.shared.lock().used()
    }

    /// Whether an entry of this load holds exactly these tokens.
    pub(crate) fn has_exact(&self, tokens: &[u32]) -> bool {
        self.has_exact_in_scope(tokens, None)
    }

    pub(crate) fn has_exact_in_scope(&self, tokens: &[u32], tenant_scope: Option<&str>) -> bool {
        self.scoped_presence(tokens, tenant_scope).1
    }

    fn scoped_presence(&self, tokens: &[u32], tenant_scope: Option<&str>) -> ([u8; 32], bool) {
        let state = self.shared.lock();
        let (namespace, _) = self.shared.scope_pair(&state, tenant_scope);
        let published = state
            .prefix_index
            .get(&namespace)
            .is_some_and(|trie| trie.get(tokens).is_some());
        (namespace, published)
    }

    /// Entries of this load.
    pub(crate) fn entry_count(&self) -> usize {
        let state = self.shared.lock();
        state
            .prefix_index
            .get(&state.namespace)
            .map_or(0, super::prefix_index::TokenPrefixIndex::len)
    }

    /// The longest stored key that is a strict prefix of `prompt`. Canonical always wins over
    /// configured legacy entries at equal length.
    pub(crate) fn lookup(&self, prompt: &[u32]) -> Option<Candidate> {
        let state = self.shared.lock();
        Self::lookup_in_namespaces(&state, state.namespace, state.legacy_namespace, prompt)
    }

    /// The longest stored key visible under exact canonical `tenant_scope` (`None` = unscoped).
    pub(crate) fn lookup_in_scope(
        &self,
        prompt: &[u32],
        tenant_scope: Option<&str>,
    ) -> Option<Candidate> {
        let (namespace, legacy_namespace) = self.shared.scoped_namespaces(tenant_scope);
        let state = self.shared.lock();
        Self::lookup_in_namespaces(&state, namespace, legacy_namespace, prompt)
    }

    fn matching_candidates(
        state: &State,
        namespace: [u8; 32],
        legacy_namespace: Option<[u8; 32]>,
        prompt: &[u32],
    ) -> Vec<Candidate> {
        let Some(max_len) = prompt.len().checked_sub(1) else {
            return Vec::new();
        };
        let mut found = Vec::new();
        if let Some(trie) = state.prefix_index.get(&namespace) {
            for (key_len, &(sha, capture)) in trie.collect_prefixes_descending(prompt, max_len) {
                found.push(Candidate {
                    sha,
                    key_len,
                    capture,
                    legacy: false,
                    namespace,
                });
            }
        }
        if let Some(legacy_ns) = legacy_namespace
            && legacy_ns != namespace
            && let Some(trie) = state.prefix_index.get(&legacy_ns)
        {
            for (key_len, &(sha, capture)) in trie.collect_prefixes_descending(prompt, max_len) {
                found.push(Candidate {
                    sha,
                    key_len,
                    capture,
                    legacy: true,
                    namespace: legacy_ns,
                });
            }
        }
        found.sort_by_key(|candidate| (std::cmp::Reverse(candidate.key_len), candidate.legacy));
        found
    }

    fn lookup_in_namespaces(
        state: &State,
        namespace: [u8; 32],
        legacy_namespace: Option<[u8; 32]>,
        prompt: &[u32],
    ) -> Option<Candidate> {
        let max_len = prompt.len().checked_sub(1)?;
        let mut best: Option<Candidate> = state
            .prefix_index
            .get(&namespace)
            .and_then(|trie| trie.longest_prefix(prompt, max_len))
            .map(|(key_len, &(sha, capture))| Candidate {
                sha,
                key_len,
                capture,
                legacy: false,
                namespace,
            });
        if let Some(legacy_ns) = legacy_namespace
            && legacy_ns != namespace
            && let Some((key_len, &(sha, capture))) = state
                .prefix_index
                .get(&legacy_ns)
                .and_then(|trie| trie.longest_prefix(prompt, max_len))
            && best.as_ref().is_none_or(|b| key_len > b.key_len)
        {
            best = Some(Candidate {
                sha,
                key_len,
                capture,
                legacy: true,
                namespace: legacy_ns,
            });
        }
        best
    }

    /// Every stored key of this load (or configured legacy migration namespace) that is a strict
    /// prefix of `prompt`, longest first (canonical before legacy on ties).
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn lookup_all(&self, prompt: &[u32]) -> Vec<Candidate> {
        let state = self.shared.lock();
        Self::matching_candidates(&state, state.namespace, state.legacy_namespace, prompt)
    }

    /// Scoped variant of [`Self::lookup_all`]. For `tenant_scope` of `None`, resolves to the load's
    /// unscoped root namespace.
    pub(crate) fn lookup_all_in_scope(
        &self,
        prompt: &[u32],
        tenant_scope: Option<&str>,
    ) -> Vec<Candidate> {
        let (namespace, legacy_namespace) = self.shared.scoped_namespaces(tenant_scope);
        let state = self.shared.lock();
        Self::matching_candidates(&state, namespace, legacy_namespace, prompt)
    }

    /// Verified disk-resident catalog entries for this load's namespace. Their manifest
    /// and referenced object files exist on disk with exact expected sizes, and their position
    /// count fits `max_positions`. Never advertises foreign, stale, or corrupt disk entries.
    pub(crate) fn verified_catalog_entries(
        &self,
        max_positions: usize,
    ) -> Vec<(std::sync::Arc<[u32]>, u64)> {
        let candidates = {
            let state = self.shared.lock();
            let namespace = state.namespace;
            state
                .records
                .iter()
                .filter(|record| {
                    record.namespace == namespace
                        && record.tokens.len() > 1
                        && record.tokens.len() - 1 <= max_positions
                })
                .map(|record| {
                    (
                        record.sha,
                        Arc::clone(&record.tokens),
                        record.objects.clone(),
                    )
                })
                .collect::<Vec<_>>()
        };
        let mut entries = Vec::new();
        let mut checked_objects: std::collections::HashMap<[u8; 32], Option<u64>> =
            std::collections::HashMap::new();
        for (sha, tokens, objects) in candidates {
            if !self.shared.root.entry_path(&sha).is_file() {
                continue;
            }
            let mut total_bytes = 0u64;
            let mut valid = true;
            for (obj_id, expected_bytes) in &objects {
                let actual_size = *checked_objects.entry(obj_id.0).or_insert_with(|| {
                    std::fs::metadata(self.shared.root.object_path(obj_id))
                        .ok()
                        .filter(|m| m.is_file())
                        .map(|m| m.len())
                });
                if actual_size != Some(*expected_bytes) {
                    valid = false;
                    break;
                }
                total_bytes = total_bytes.saturating_add(*expected_bytes);
            }
            if valid && total_bytes > 0 {
                entries.push((tokens, total_bytes));
            }
        }
        entries
    }

    /// Verifies every indexed entry against manifest and object files currently present on disk.
    /// Drops stale keys with missing or wrong-sized manifests or referenced objects. Removes
    /// unreferenced orphan objects.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn verify_index_consistency(&self) -> Result<IndexConsistencyReport, String> {
        let mut state = self.shared.lock();
        let (objects, _unknown) = self.shared.root.list_objects().map_err(|e| e.to_string())?;
        let object_sizes: std::collections::HashMap<[u8; 32], u64> =
            objects.iter().map(|(id, _, size)| (id.0, *size)).collect();
        let mut report = IndexConsistencyReport::default();
        let mut stale = Vec::new();
        for (at, record) in state.records.iter().enumerate() {
            if state.reading.contains_key(&record.sha.0) {
                report.verified_entries += 1;
                continue;
            }
            let manifest_present = self.shared.root.entry_path(&record.sha).is_file();
            let missing = record
                .objects
                .iter()
                .filter(|(id, expected)| object_sizes.get(&id.0) != Some(expected))
                .count();
            if !manifest_present || missing > 0 {
                stale.push(at);
                report.missing_objects += missing;
            } else {
                report.verified_entries += 1;
            }
        }
        for at in stale.into_iter().rev() {
            self.shared.remove_record(&mut state, at);
            report.dropped_stale_entries += 1;
        }
        self.shared.sync_budget_usage(&mut state);
        for (id, _, _) in &objects {
            if !state.has_live_object(&id.0) && !state.pinned.contains_key(&id.0) {
                state.verified_live.remove(&id.0);
                #[cfg(unix)]
                state.verified_live_stamps.remove(&id.0);
                self.shared.root.remove_object(id);
                report.removed_orphan_objects += 1;
            }
        }
        Ok(report)
    }

    /// Streams the entry into `sink(object, offset, bytes)` in object order, with every byte
    /// verified against the manifest's CRC32C and SHA256 before returning `Ok`. The sink's bytes
    /// stay provisional until then, and a caller discards them on `Err`. An entry that fails its
    /// own integrity is removed. A transient refusal keeps it.
    pub(crate) fn read(
        &mut self,
        candidate: &Candidate,
        prompt: &[u32],
        object_bytes: &[u64],
        sink: &mut ObjectSink<'_>,
    ) -> Result<ReadStats, DiskMiss> {
        self.cancel_async_read();
        read_entry_into(
            &self.shared,
            &mut self.rings,
            candidate,
            prompt,
            object_bytes,
            None,
            None,
            sink,
        )
    }

    /// Reads the entry directly into disjoint `(slab_offset, &mut [u8])` destination slices in
    /// parallel according to `shape`. Eliminates intermediate chunk buffers, mutexes, and copy
    /// stages while preserving full SHA-256 and CRC32C verification before returning `Ok`.
    /// `targets` must cover every non-empty run of `shape` without overlaps. Otherwise returns
    /// `Err(DiskMiss::Refused)` before spawning I/O. Note that target slice slots are moved out
    /// during intersection (callers release them after return) and discarded on `Err`.
    pub(crate) fn read_into_targets(
        &mut self,
        candidate: &Candidate,
        prompt: &[u32],
        shape: &SlabLayout,
        targets: &mut [SlabTarget<'_>],
    ) -> Result<ReadStats, DiskMiss> {
        self.cancel_async_read();
        read_entry_into_targets(
            &self.shared,
            &mut self.rings,
            candidate,
            prompt,
            shape,
            targets,
            None,
            None,
        )
    }

    /// Reads the entry directly into `target` in parallel according to `shape`. Eliminates the
    /// intermediate per-chunk copy, recycle mutex, and single-threaded scatter bottleneck
    /// while preserving full SHA-256 and CRC32C verification before returning `Ok`. Falls back
    /// cleanly to [`Self::read`] for `shape` with overlapping slab runs. Callers discard `target`
    /// on any `Err`.
    pub(crate) fn read_into_slice(
        &mut self,
        candidate: &Candidate,
        prompt: &[u32],
        shape: &SlabLayout,
        target: &mut [u8],
    ) -> Result<ReadStats, DiskMiss> {
        self.cancel_async_read();
        read_entry_into_slice(
            &self.shared,
            &mut self.rings,
            candidate,
            prompt,
            shape,
            target,
            None,
            None,
        )
    }

    /// Starts an asynchronous background NVMe read and SHA-256 verification into a freshly
    /// allocated host `Vec<u8>` laid out by `shape`. Keeps both page-faulting and disk I/O
    /// off the caller thread. Acquires `1..=READ_WORKERS` `ODirectRing`s adaptively from
    /// F3d / estimator throughput, contention, and competing-reader reservation. Returns
    /// `Ok(read_id)` on start, or `Err(DiskMiss::Refused)` for a full concurrent reader
    /// cap (`max_concurrent_async_reads()`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn start_async_read_slab(
        &mut self,
        candidate: Candidate,
        prompt: Vec<u32>,
        shape: SlabLayout,
        landing_len: usize,
        cancel: Arc<AtomicBool>,
        write_active: bool,
        reserve_peer_ring: bool,
        estimator_read_bps: Option<f64>,
    ) -> Result<u64, DiskMiss> {
        let ring_count = self.select_async_read_rings(
            shape.objects.len(),
            landing_len,
            write_active,
            reserve_peer_ring,
            estimator_read_bps,
            adaptive_rings_enabled(),
        );
        if ring_count == 0 {
            return Err(DiskMiss::Refused(
                "concurrent asynchronous kv disk reader limit reached".into(),
            ));
        }
        let split_at = self.rings.len() - ring_count;
        let mut rings: Vec<ODirectRing> = self.rings.drain(split_at..).collect();
        let checked_out_rings = rings.len();
        let read_id = self.next_read_id;
        self.next_read_id = self.next_read_id.wrapping_add(1).max(1);
        let shared = Arc::clone(&self.shared);
        let cancel_bg = Arc::clone(&cancel);
        let pre_fence = ActiveKvReadFence::acquire(&shared, candidate.sha.0);
        let (tx, rx) = mpsc::sync_channel(1);
        let handle = std::thread::Builder::new()
            .name(format!("kv-disk-reader-{read_id}"))
            .spawn(move || {
                let mut fence_slot = Some(pre_fence);
                let result = (|| -> Result<(Vec<u8>, ReadStats), DiskMiss> {
                    if cancel_bg.load(Ordering::Relaxed) {
                        drop(fence_slot.take());
                        return Err(DiskMiss::Refused("the read was cancelled".into()));
                    }
                    let mut landing =
                        host_store::alloc_zeroed_bytes("kv disk async read", landing_len)
                            .map_err(|e| DiskMiss::Refused(e.describe()))?;
                    let stats = read_entry_into_slice(
                        &shared,
                        &mut rings,
                        &candidate,
                        &prompt,
                        &shape,
                        &mut landing,
                        Some(&cancel_bg),
                        fence_slot.take(),
                    )?;
                    Ok((landing, stats))
                })();
                drop(fence_slot.take());
                let _ = tx.send(AsyncReadFinished {
                    rings,
                    candidate,
                    result,
                });
            })
            .map_err(|e| DiskMiss::Refused(format!("spawn kv-disk-reader: {e}")));
        match handle {
            Ok(handle) => {
                self.async_reads.push(ActiveAsyncRead {
                    read_id,
                    checked_out_rings,
                    cancel,
                    rx,
                    handle: Some(handle),
                });
                Ok(read_id)
            }
            Err(miss) => {
                self.replenish_rings();
                Err(miss)
            }
        }
    }

    /// Non-blocking poll across all active asynchronous NVMe reads, returning every completed
    /// `(read_id, candidate, result)` and reclaiming all `ODirectRing`s owned by each job.
    #[allow(clippy::type_complexity)]
    pub(crate) fn poll_async_reads(
        &mut self,
    ) -> Vec<(u64, Candidate, Result<(Vec<u8>, ReadStats), DiskMiss>)> {
        let mut ready = Vec::new();
        let mut idx = 0;
        while idx < self.async_reads.len() {
            match self.async_reads[idx].rx.try_recv() {
                Ok(done) => {
                    let mut active = self.async_reads.remove(idx);
                    if let Some(handle) = active.handle.take() {
                        let _ = handle.join();
                    }
                    self.rings.extend(done.rings);
                    self.replenish_rings();
                    ready.push((active.read_id, done.candidate, done.result));
                }
                Err(mpsc::TryRecvError::Empty) => {
                    idx += 1;
                }
                Err(mpsc::TryRecvError::Disconnected) => {
                    let mut active = self.async_reads.remove(idx);
                    if let Some(handle) = active.handle.take() {
                        let _ = handle.join();
                    }
                    self.replenish_rings();
                    ready.push((
                        active.read_id,
                        Candidate {
                            sha: H64([0u8; 32]),
                            key_len: 0,
                            capture: Capture::Periodic,
                            legacy: false,
                            namespace: [0u8; 32],
                        },
                        Err(DiskMiss::Refused(
                            "kv-disk-reader thread exited unexpectedly".into(),
                        )),
                    ));
                }
            }
        }
        ready
    }

    pub(crate) fn active_async_read_count(&self) -> usize {
        self.async_reads.len()
    }

    #[cfg(test)]
    pub(crate) fn async_read_pending(&self) -> bool {
        !self.async_reads.is_empty()
    }

    /// Cancels one specific active asynchronous NVMe read by `read_id`. Other concurrent readers
    /// stay untouched, and the call reclaims all `ODirectRing`s acquired by that read.
    pub(crate) fn cancel_async_read_by_id(&mut self, read_id: u64) {
        let Some(pos) = self.async_reads.iter().position(|r| r.read_id == read_id) else {
            return;
        };
        let mut active = self.async_reads.remove(pos);
        active.cancel.store(true, Ordering::SeqCst);
        if let Some(handle) = active.handle.take() {
            let _ = handle.join();
        }
        if let Ok(done) = active.rx.try_recv() {
            self.rings.extend(done.rings);
        }
        self.replenish_rings();
    }

    /// Cancels all active asynchronous NVMe reads, joins their threads cleanly, and reclaims
    /// every sector-aligned `ODirectRing` buffer without leaking memory or deleting valid entries.
    pub(crate) fn cancel_async_read(&mut self) {
        let active_list = std::mem::take(&mut self.async_reads);
        for mut active in active_list {
            active.cancel.store(true, Ordering::SeqCst);
            if let Some(handle) = active.handle.take() {
                let _ = handle.join();
            }
            if let Ok(done) = active.rx.try_recv() {
                self.rings.extend(done.rings);
            }
        }
        self.replenish_rings();
    }
}

struct ActiveKvReadFence {
    shared: Option<Arc<Shared>>,
    sha: [u8; 32],
    budget_fence: Option<DiskReaderFence>,
}

impl ActiveKvReadFence {
    fn acquire(shared: &Arc<Shared>, sha: [u8; 32]) -> Self {
        let mut state = shared.lock();
        *state.reading.entry(sha).or_insert(0) += 1;
        let budget_fence = state
            .shared_budget
            .as_ref()
            .map(|b| b.acquire_reader_fence(SharedDiskResource::KvObject(sha)));
        drop(state);
        Self {
            shared: Some(Arc::clone(shared)),
            sha,
            budget_fence,
        }
    }

    fn release_under_lock(&mut self, state: &mut State) {
        if self.shared.take().is_some() {
            if let Some(count) = state.reading.get_mut(&self.sha) {
                if *count <= 1 {
                    state.reading.remove(&self.sha);
                } else {
                    *count -= 1;
                }
            }
            drop(self.budget_fence.take());
        }
    }
}

impl Drop for ActiveKvReadFence {
    fn drop(&mut self) {
        if let Some(shared) = self.shared.take() {
            drop(self.budget_fence.take());
            let mut state = shared.lock();
            if let Some(count) = state.reading.get_mut(&self.sha) {
                if *count <= 1 {
                    state.reading.remove(&self.sha);
                } else {
                    *count -= 1;
                }
            }
            shared.drain_deferred_corrupt_purges(&mut state);
            shared.sync_budget_usage(&mut state);
        }
    }
}

#[cfg(unix)]
type LiveStampUpdate = ([u8; 32], disk_store::LiveFileStamp);
#[cfg(not(unix))]
type LiveStampUpdate = ([u8; 32], ());
type LiveStampUpdates = Vec<LiveStampUpdate>;

#[allow(clippy::too_many_arguments)]
fn finish_read_fence(
    shared: &Arc<Shared>,
    candidate: &Candidate,
    began: Instant,
    mut fence: ActiveKvReadFence,
    outcome: Result<(u64, usize), DiskMiss>,
    verified_objects: &[H64],
    verified_stamps: &[LiveStampUpdate],
    corrupt_objects: &[H64],
) -> Result<ReadStats, DiskMiss> {
    let mut state = shared.lock();
    fence.release_under_lock(&mut state);
    match &outcome {
        Ok(_) => {
            for id in verified_objects {
                if state.has_live_object(&id.0) || state.pinned.contains_key(&id.0) {
                    state.verified_live.insert(id.0);
                }
            }
            #[cfg(unix)]
            for &(id, stamp) in verified_stamps {
                if state.has_live_object(&id) || state.pinned.contains_key(&id) {
                    state.verified_live_stamps.insert(id, stamp);
                }
            }
            #[cfg(not(unix))]
            let _ = verified_stamps;
            let stamp = state.tick();
            let mut should_touch = false;
            if let Some(at) = state.sha_index_first(&candidate.sha.0) {
                state.set_record_last_use(at, stamp);
                let record = &mut state.records[at];
                if record.last_disk_touch.elapsed() >= TOUCH_COOLDOWN {
                    record.last_disk_touch = Instant::now();
                    should_touch = true;
                }
            }
            shared.drain_deferred_corrupt_purges(&mut state);
            shared.sync_budget_usage(&mut state);
            drop(state);
            if should_touch {
                shared.root.touch_entry(&candidate.sha);
            }
        }
        Err(DiskMiss::Corrupt(_) | DiskMiss::Absent) => {
            if Shared::is_reader_fenced(&state, &candidate.sha.0) {
                if !state.deferred_corrupt_entries.contains(&candidate.sha) {
                    state.deferred_corrupt_entries.push(candidate.sha);
                }
            } else if let Some(at) = state.sha_index_first(&candidate.sha.0) {
                shared.remove_record(&mut state, at);
            }
            for corrupt_id in corrupt_objects {
                shared.purge_corrupt_object(&mut state, corrupt_id);
            }
            shared.drain_deferred_corrupt_purges(&mut state);
            shared.sync_budget_usage(&mut state);
        }
        Err(_) => {
            shared.drain_deferred_corrupt_purges(&mut state);
            shared.sync_budget_usage(&mut state);
        }
    }
    outcome.map(|(bytes, rings_used)| ReadStats {
        bytes,
        ms: began.elapsed().as_secs_f64() * 1000.0,
        rings_used,
    })
}

#[allow(clippy::too_many_arguments)]
fn read_entry_into(
    shared: &Arc<Shared>,
    rings: &mut [ODirectRing],
    candidate: &Candidate,
    prompt: &[u32],
    object_bytes: &[u64],
    cancel: Option<&AtomicBool>,
    preacquired_fence: Option<ActiveKvReadFence>,
    sink: &mut ObjectSink<'_>,
) -> Result<ReadStats, DiskMiss> {
    let began = Instant::now();
    let fence =
        preacquired_fence.unwrap_or_else(|| ActiveKvReadFence::acquire(shared, candidate.sha.0));
    let mut verified_objects: Vec<H64> = Vec::new();
    let mut corrupt_objects: Vec<H64> = Vec::new();
    let outcome = read_inner_on(
        shared,
        rings,
        candidate,
        prompt,
        object_bytes,
        cancel,
        sink,
        &mut verified_objects,
        &mut corrupt_objects,
    );
    finish_read_fence(
        shared,
        candidate,
        began,
        fence,
        outcome,
        &verified_objects,
        &[],
        &corrupt_objects,
    )
}

/// Disjoint caller destination slice mapped to `slab_offset` in a [`SlabLayout`].
pub(crate) type SlabTarget<'a> = (usize, &'a mut [u8]);

#[allow(clippy::too_many_arguments)]
fn read_entry_into_targets(
    shared: &Arc<Shared>,
    rings: &mut [ODirectRing],
    candidate: &Candidate,
    prompt: &[u32],
    shape: &SlabLayout,
    targets: &mut [SlabTarget<'_>],
    cancel: Option<&AtomicBool>,
    preacquired_fence: Option<ActiveKvReadFence>,
) -> Result<ReadStats, DiskMiss> {
    let began = Instant::now();
    let fence =
        preacquired_fence.unwrap_or_else(|| ActiveKvReadFence::acquire(shared, candidate.sha.0));
    let mut verified_objects: Vec<H64> = Vec::new();
    let mut verified_stamps = LiveStampUpdates::new();
    let mut corrupt_objects: Vec<H64> = Vec::new();
    let outcome = read_inner_on_targets(
        shared,
        rings,
        candidate,
        prompt,
        shape,
        targets,
        false,
        cancel,
        &mut verified_objects,
        &mut verified_stamps,
        &mut corrupt_objects,
    );
    finish_read_fence(
        shared,
        candidate,
        began,
        fence,
        outcome,
        &verified_objects,
        &verified_stamps,
        &corrupt_objects,
    )
}

#[allow(clippy::too_many_arguments)]
fn read_entry_into_slice(
    shared: &Arc<Shared>,
    rings: &mut [ODirectRing],
    candidate: &Candidate,
    prompt: &[u32],
    shape: &SlabLayout,
    target: &mut [u8],
    cancel: Option<&AtomicBool>,
    preacquired_fence: Option<ActiveKvReadFence>,
) -> Result<ReadStats, DiskMiss> {
    let began = Instant::now();
    let fence =
        preacquired_fence.unwrap_or_else(|| ActiveKvReadFence::acquire(shared, candidate.sha.0));
    let mut verified_objects: Vec<H64> = Vec::new();
    let mut verified_stamps = LiveStampUpdates::new();
    let mut corrupt_objects: Vec<H64> = Vec::new();
    let mut targets = [(0usize, target)];
    let outcome = read_inner_on_targets(
        shared,
        rings,
        candidate,
        prompt,
        shape,
        &mut targets,
        true,
        cancel,
        &mut verified_objects,
        &mut verified_stamps,
        &mut corrupt_objects,
    );
    finish_read_fence(
        shared,
        candidate,
        began,
        fence,
        outcome,
        &verified_objects,
        &verified_stamps,
        &corrupt_objects,
    )
}

struct PreparedRead {
    manifest: disk_store::Manifest,
    logical: Vec<(usize, u64, u64)>,
    targets_by_dep: Vec<Vec<(usize, u64, u64)>>,
    total_bytes: u64,
    allow_page_cache: bool,
    target: usize,
    max_workers: usize,
}

fn prepare_read_plan(
    shared: &Shared,
    rings_len: usize,
    candidate: &Candidate,
    prompt: &[u32],
    object_bytes: &[u64],
    cancel: Option<&AtomicBool>,
) -> Result<PreparedRead, DiskMiss> {
    if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
        return Err(DiskMiss::Refused("the read was cancelled".into()));
    }
    let manifest = shared.root.read_entry(&candidate.sha)?;
    if candidate.legacy && shared.legacy_base_load.is_none() {
        return Err(DiskMiss::Incompatible(
            "the legacy entry has no configured migration source".into(),
        ));
    }
    if manifest.namespace.0 != candidate.namespace {
        return Err(DiskMiss::Incompatible(
            "the entry belongs to another load".into(),
        ));
    }
    let key_len = candidate.key_len;
    if prompt.len() <= key_len || !manifest.tokens_equal(&prompt[..key_len]) {
        return Err(DiskMiss::Corrupt(
            "the stored tokens are not a prefix of the prompt".into(),
        ));
    }
    let deps = &manifest.dependencies;
    let dep_index: std::collections::HashMap<[u8; 32], usize> = deps
        .iter()
        .enumerate()
        .map(|(idx, dep)| (dep.id.0, idx))
        .collect();
    let mut logical: Vec<(usize, u64, u64)> =
        Vec::with_capacity(manifest.fixed_state.len() + manifest.page_versions.len());
    for fs in &manifest.fixed_state {
        let Some(&idx) = dep_index.get(&fs.dep.0) else {
            return Err(DiskMiss::Corrupt(
                "fixed state references a missing dependency".into(),
            ));
        };
        logical.push((idx, fs.byte_offset, fs.byte_length));
    }
    for pv in &manifest.page_versions {
        let Some(&idx) = dep_index.get(&pv.dep.0) else {
            return Err(DiskMiss::Corrupt(
                "page version references a missing dependency".into(),
            ));
        };
        logical.push((idx, pv.byte_offset, pv.byte_length));
    }
    if logical.len() != object_bytes.len()
        || logical
            .iter()
            .zip(object_bytes)
            .any(|(&(_, _, byte_length), &bytes)| byte_length != bytes)
    {
        return Err(DiskMiss::Incompatible(
            "the entry's objects differ from this layout".into(),
        ));
    }
    let mut targets_by_dep: Vec<Vec<(usize, u64, u64)>> = vec![Vec::new(); deps.len()];
    for (obj_idx, &(dep_idx, byte_offset, byte_length)) in logical.iter().enumerate() {
        targets_by_dep[dep_idx].push((obj_idx, byte_offset, byte_length));
    }
    let total_bytes: u64 = deps.iter().map(|dep| dep.file_bytes).sum();
    let allow_page_cache = resolve_buffered_read_for_entry(total_bytes)?;
    let env_override = std::env::var("FIFI_KV_DISK_READ_WORKERS")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok());
    let cores = std::thread::available_parallelism().map_or(READ_WORKERS, NonZeroUsize::get);
    let max_workers = read_worker_cap_for_mode(
        cfg!(target_vendor = "apple"),
        shared.is_btrfs,
        allow_page_cache,
        shared.read_max_workers.load(Ordering::Relaxed),
    );
    let target = read_worker_target(
        rings_len,
        deps.len(),
        total_bytes,
        env_override,
        cores,
        max_workers,
    );
    Ok(PreparedRead {
        manifest,
        logical,
        targets_by_dep,
        total_bytes,
        allow_page_cache,
        target,
        max_workers,
    })
}

#[allow(clippy::too_many_arguments)]
fn read_inner_on(
    shared: &Shared,
    rings: &mut [ODirectRing],
    candidate: &Candidate,
    prompt: &[u32],
    object_bytes: &[u64],
    cancel: Option<&AtomicBool>,
    sink: &mut ObjectSink<'_>,
    verified_objects: &mut Vec<H64>,
    corrupt_objects: &mut Vec<H64>,
) -> Result<(u64, usize), DiskMiss> {
    let PreparedRead {
        manifest,
        logical: _logical,
        targets_by_dep,
        total_bytes,
        allow_page_cache,
        target,
        max_workers,
    } = prepare_read_plan(shared, rings.len(), candidate, prompt, object_bytes, cancel)?;
    let deps = &manifest.dependencies;
    let mut extra_guard = ExtraReadRingsGuard::acquire(
        &shared.extra_read_rings,
        target.saturating_sub(rings.len()),
        max_workers.saturating_sub(READ_WORKERS),
    );
    let extra_slice: &mut [ODirectRing] = &mut extra_guard.rings;
    let workers = target.min(rings.len() + extra_slice.len());
    let next = AtomicUsize::new(0);
    let stop = AtomicBool::new(false);
    let (tx, rx) = mpsc::sync_channel::<Piece>((2 * workers.max(1) + 4).min(16));
    // Scoped to this single read_entry call so recycled buffers never cross tenants or linger.
    let recycle: std::sync::Mutex<Vec<Vec<u8>>> = std::sync::Mutex::new(Vec::new());
    let root = &shared.root;
    let mut failure: Option<DiskMiss> = None;
    let base_workers = workers.min(rings.len());
    let extra_workers = workers.saturating_sub(base_workers);
    let (primary_base, spare_base) = rings.split_at_mut(base_workers);
    let (primary_extra, spare_extra) = extra_slice.split_at_mut(extra_workers);
    let mut spare_iter = spare_base.iter_mut().chain(spare_extra.iter_mut());
    std::thread::scope(|scope| {
        for ring in primary_base.iter_mut().chain(primary_extra.iter_mut()) {
            let prefetch = spare_iter.next();
            let tx = tx.clone();
            let (next, stop, recycle) = (&next, &stop, &recycle);
            scope.spawn(move || {
                read_objects(
                    root,
                    deps,
                    ring,
                    prefetch,
                    allow_page_cache,
                    next,
                    stop,
                    cancel,
                    &tx,
                    recycle,
                )
            });
        }
        drop(tx);
        for piece in rx {
            match piece {
                Piece::Chunk(dep_idx, dep_offset, bytes) => {
                    if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                        failure.get_or_insert_with(|| {
                            DiskMiss::Refused("the read was cancelled".into())
                        });
                        stop.store(true, Ordering::Relaxed);
                        recycle_chunk_buf(&recycle, bytes);
                        continue;
                    }
                    if failure.is_none() {
                        let chunk_end = dep_offset + bytes.len() as u64;
                        for &(obj_idx, byte_offset, byte_length) in &targets_by_dep[dep_idx] {
                            let obj_end = byte_offset + byte_length;
                            let start = dep_offset.max(byte_offset);
                            let end = chunk_end.min(obj_end);
                            if start < end {
                                let slice_start = (start - dep_offset) as usize;
                                let slice_end = (end - dep_offset) as usize;
                                let obj_offset = start - byte_offset;
                                if let Err(miss) =
                                    sink(obj_idx, obj_offset, &bytes[slice_start..slice_end])
                                {
                                    failure = Some(miss);
                                    stop.store(true, Ordering::Relaxed);
                                    break;
                                }
                            }
                        }
                    }
                    recycle_chunk_buf(&recycle, bytes);
                }
                Piece::Done(dep_idx, Err(miss)) => {
                    if matches!(miss, DiskMiss::Corrupt(_) | DiskMiss::Absent) {
                        let bad_id = deps[dep_idx].id;
                        if !corrupt_objects.contains(&bad_id) {
                            corrupt_objects.push(bad_id);
                        }
                    }
                    failure.get_or_insert(miss);
                    stop.store(true, Ordering::Relaxed);
                }
                Piece::Done(_, Ok(())) => {}
            }
        }
    });
    match failure {
        Some(miss) => Err(miss),
        None => {
            verified_objects.extend(deps.iter().map(|dep| dep.id));
            Ok((total_bytes, workers))
        }
    }
}

/// Reads and verifies every dependency directly into disjoint caller `(slab_offset, &mut [u8])`
/// slices across all active reader workers. Eliminates intermediate chunk buffers, recycle mutexes,
/// channel hops, and single-threaded scatter bottlenecks. For true `allow_overlap_fallback` (single
/// contiguous slab slice at offset 0), overlapping slab runs fall back cleanly to
/// [`read_inner_on`]. Otherwise overlaps or incomplete target coverage fail closed with
/// `DiskMiss::Refused` before spawning I/O.
#[allow(clippy::too_many_arguments)]
fn read_inner_on_targets(
    shared: &Shared,
    rings: &mut [ODirectRing],
    candidate: &Candidate,
    prompt: &[u32],
    shape: &SlabLayout,
    targets: &mut [SlabTarget<'_>],
    allow_overlap_fallback: bool,
    cancel: Option<&AtomicBool>,
    verified_objects: &mut Vec<H64>,
    verified_stamps: &mut LiveStampUpdates,
    corrupt_objects: &mut Vec<H64>,
) -> Result<(u64, usize), DiskMiss> {
    let object_bytes = shape.object_bytes();
    let PreparedRead {
        manifest,
        logical,
        targets_by_dep: _targets_by_dep,
        total_bytes,
        allow_page_cache,
        target: worker_target,
        max_workers,
    } = prepare_read_plan(
        shared,
        rings.len(),
        candidate,
        prompt,
        &object_bytes,
        cancel,
    )?;
    let deps = &manifest.dependencies;
    let mut run_spans: Vec<(usize, usize, usize, u64)> = Vec::new();
    let single_limit = (allow_overlap_fallback && targets.len() == 1 && targets[0].0 == 0)
        .then(|| targets[0].1.len());
    for (obj_idx, &(dep_idx, obj_dep_offset, _)) in logical.iter().enumerate() {
        let mut within = 0u64;
        for run in &shape.objects[obj_idx] {
            if run.bytes > 0 {
                let end = run
                    .slab
                    .checked_add(run.bytes)
                    .filter(|&end| single_limit.is_none_or(|limit| end <= limit))
                    .ok_or_else(|| DiskMiss::Refused("kv disk: a part past the snapshot".into()))?;
                run_spans.push((run.slab, end, dep_idx, obj_dep_offset + within));
                within += run.bytes as u64;
            }
        }
    }
    run_spans.sort_unstable_by_key(|&(start, end, _, _)| (start, end));
    let has_overlap = run_spans.windows(2).any(|pair| pair[0].1 > pair[1].0);
    if has_overlap {
        if allow_overlap_fallback && targets.len() == 1 && targets[0].0 == 0 {
            let target = &mut *targets[0].1;
            return read_inner_on(
                shared,
                rings,
                candidate,
                prompt,
                &object_bytes,
                cancel,
                &mut |object, offset, bytes| {
                    shape
                        .scatter(object, offset, bytes, &mut |slab, part| {
                            host_store::place_in_vec(target, slab, part)
                        })
                        .map_err(|error| DiskMiss::Refused(format!("{error:?}")))
                },
                verified_objects,
                corrupt_objects,
            );
        }
        return Err(DiskMiss::Refused(
            "kv disk: overlapping slab runs require buffered scatter".into(),
        ));
    }
    targets.sort_unstable_by_key(|(start, _)| *start);
    let mut prev_end = 0usize;
    for (i, (start, buf)) in targets.iter().enumerate() {
        let end = start
            .checked_add(buf.len())
            .ok_or_else(|| DiskMiss::Refused("kv disk: read target overflows usize".into()))?;
        if i > 0 && *start < prev_end {
            return Err(DiskMiss::Refused(
                "kv disk: overlapping read targets".into(),
            ));
        }
        prev_end = end;
    }
    let mut slices_by_dep: Vec<DepSlices<'_>> = (0..deps.len()).map(|_| Vec::new()).collect();
    let mut matched_bytes = 0u64;
    let mut run_idx = 0usize;
    for (t_start, t_buf) in targets.iter_mut() {
        let mut rest: &mut [u8] = std::mem::take(t_buf);
        if rest.is_empty() {
            continue;
        }
        let mut cursor = *t_start;
        let t_end = cursor + rest.len();
        while run_idx < run_spans.len() {
            let (r_start, r_end, dep_idx, dep_offset) = run_spans[run_idx];
            if r_end <= cursor {
                run_idx += 1;
                continue;
            }
            if r_start >= t_end {
                break;
            }
            let ov_start = r_start.max(cursor);
            let ov_end = r_end.min(t_end);
            let skip = ov_start - cursor;
            let take = ov_end - ov_start;
            let (_, after_gap) = rest.split_at_mut(skip);
            let (chunk, tail) = after_gap.split_at_mut(take);
            rest = tail;
            cursor = ov_end;
            let off_in_run = (ov_start - r_start) as u64;
            let len = take as u64;
            slices_by_dep[dep_idx].push((
                dep_offset + off_in_run,
                dep_offset + off_in_run + len,
                chunk,
            ));
            matched_bytes += len;
            if ov_end == r_end {
                run_idx += 1;
            } else {
                break;
            }
        }
    }
    let expected_bytes: u64 = run_spans.iter().map(|&(s, e, _, _)| (e - s) as u64).sum();
    if matched_bytes != expected_bytes {
        return Err(DiskMiss::Refused(format!(
            "kv disk: read targets covered {matched_bytes} B of {expected_bytes} B"
        )));
    }
    let dep_jobs: Vec<Mutex<Option<DepSlices<'_>>>> = slices_by_dep
        .into_iter()
        .map(|v| Mutex::new(Some(v)))
        .collect();
    let mut extra_guard = ExtraReadRingsGuard::acquire(
        &shared.extra_read_rings,
        worker_target.saturating_sub(rings.len()),
        max_workers.saturating_sub(READ_WORKERS),
    );
    let extra_slice: &mut [ODirectRing] = &mut extra_guard.rings;
    let workers = worker_target.min(rings.len() + extra_slice.len());
    let next = AtomicUsize::new(0);
    let stop = AtomicBool::new(false);
    let failure: Mutex<Option<DiskMiss>> = Mutex::new(None);
    let corrupt_found: Mutex<Vec<H64>> = Mutex::new(Vec::new());
    let recorded_stamps: Mutex<LiveStampUpdates> = Mutex::new(Vec::new());
    let warm_crc_only = resolve_warm_crc_only();
    #[cfg(unix)]
    let expected_stamps: Vec<Option<disk_store::LiveFileStamp>> = if warm_crc_only {
        let state = shared.lock();
        deps.iter()
            .map(|dep| state.verified_live_stamps.get(&dep.id.0).copied())
            .collect()
    } else {
        vec![None; deps.len()]
    };
    let root = &shared.root;
    let base_workers = workers.min(rings.len());
    let extra_workers = workers.saturating_sub(base_workers);
    let (primary_base, spare_base) = rings.split_at_mut(base_workers);
    let (primary_extra, spare_extra) = extra_slice.split_at_mut(extra_workers);
    let mut spare_iter = spare_base.iter_mut().chain(spare_extra.iter_mut());
    std::thread::scope(|scope| {
        for ring in primary_base.iter_mut().chain(primary_extra.iter_mut()) {
            let prefetch = spare_iter.next();
            let (next, stop, dep_jobs, failure, corrupt_found, recorded_stamps) = (
                &next,
                &stop,
                &dep_jobs,
                &failure,
                &corrupt_found,
                &recorded_stamps,
            );
            #[cfg(unix)]
            let expected_stamps = &expected_stamps;
            scope.spawn(move || {
                read_objects_direct(
                    root,
                    deps,
                    ring,
                    prefetch,
                    allow_page_cache,
                    warm_crc_only,
                    #[cfg(unix)]
                    expected_stamps,
                    next,
                    stop,
                    cancel,
                    dep_jobs,
                    failure,
                    corrupt_found,
                    recorded_stamps,
                );
            });
        }
    });
    verified_stamps.extend(
        recorded_stamps
            .into_inner()
            .unwrap_or_else(|p| p.into_inner()),
    );
    corrupt_objects.extend(
        corrupt_found
            .into_inner()
            .unwrap_or_else(|p| p.into_inner()),
    );
    match failure.into_inner().unwrap_or_else(|p| p.into_inner()) {
        Some(miss) => Err(miss),
        None => {
            verified_objects.extend(deps.iter().map(|dep| dep.id));
            Ok((total_bytes, workers))
        }
    }
}

type DepSlices<'a> = Vec<(u64, u64, &'a mut [u8])>;

/// Reads dependencies directly into disjoint caller slice targets owned by each worker job.
fn try_read_single_direct_buffered(
    root: &DiskRoot,
    dep: &disk_store::Dependency,
    dst: &mut [u8],
    warm_crc_only: bool,
    #[cfg(unix)] expected_stamp: Option<disk_store::LiveFileStamp>,
    recorded_stamps: &Mutex<LiveStampUpdates>,
    should_stop: impl Fn() -> bool,
) -> Option<Result<(), DiskMiss>> {
    #[cfg(unix)]
    if warm_crc_only {
        return match disk_store::read_object_verified_direct_buffered_with_stamp(
            root,
            dep,
            dst,
            expected_stamp,
            should_stop,
        ) {
            Ok(Some(res)) => {
                if !res.crc_only {
                    recorded_stamps
                        .lock()
                        .unwrap_or_else(|p| p.into_inner())
                        .push((dep.id.0, res.stamp));
                }
                Some(Ok(()))
            }
            Ok(None) => None,
            Err(miss) => Some(Err(miss)),
        };
    }
    #[cfg(not(unix))]
    let _ = (warm_crc_only, recorded_stamps);
    match disk_store::read_object_verified_direct_buffered(root, dep, dst, should_stop) {
        Ok(true) => Some(Ok(())),
        Ok(false) => None,
        Err(miss) => Some(Err(miss)),
    }
}

/// Reads a full `0..dep.file_bytes` target directly via `try_read_single_direct_buffered`. Only
/// after integrity verification succeeds, copies overlapping byte ranges into duplicate
/// or secondary target slices in memory without re-reading disk or allocating staging buffers.
/// Returns `(outcome, fallback_allow_page_cache)`.
#[allow(clippy::too_many_arguments)]
fn try_read_full_target_direct_buffered(
    root: &DiskRoot,
    dep: &disk_store::Dependency,
    targets: &mut DepSlices<'_>,
    allow_page_cache: bool,
    warm_crc_only: bool,
    #[cfg(unix)] expected_stamp: Option<disk_store::LiveFileStamp>,
    recorded_stamps: &Mutex<LiveStampUpdates>,
    should_stop: &impl Fn() -> bool,
) -> (Option<Result<(), DiskMiss>>, bool) {
    if !allow_page_cache {
        return (None, false);
    }
    let Some(full_idx) = targets.iter().position(|(ds, de, dst)| {
        *ds == 0 && *de == dep.file_bytes && dst.len() as u64 == dep.file_bytes
    }) else {
        return (None, true);
    };
    let (left, mid_and_right) = targets.split_at_mut(full_idx);
    let Some((primary, right)) = mid_and_right.split_first_mut() else {
        return (None, true);
    };
    let outcome = try_read_single_direct_buffered(
        root,
        dep,
        primary.2,
        warm_crc_only,
        #[cfg(unix)]
        expected_stamp,
        recorded_stamps,
        should_stop,
    );
    let Some(Ok(())) = outcome else {
        return (outcome, false);
    };
    let verified: &[u8] = primary.2;
    let mut secondaries = Vec::with_capacity(left.len() + right.len());
    for (dep_start, dep_end, dst) in left.iter_mut().chain(right.iter_mut()) {
        let (Ok(start), Ok(end)) = (usize::try_from(*dep_start), usize::try_from(*dep_end)) else {
            return (
                Some(Err(DiskMiss::Refused(
                    "kv disk: dedup target range overflows usize".into(),
                ))),
                false,
            );
        };
        if end < start || end > verified.len() || dst.len() != end - start {
            return (
                Some(Err(DiskMiss::Refused(
                    "kv disk: dedup target range out of bounds".into(),
                ))),
                false,
            );
        }
        secondaries.push((start, end, &mut **dst));
    }
    if secondaries.len() == 1 {
        let (start, end, dst) = &mut secondaries[0];
        if should_stop() {
            return (
                Some(Err(DiskMiss::Refused("the read was stopped".into()))),
                false,
            );
        }
        dst.copy_from_slice(&verified[*start..*end]);
    } else if !secondaries.is_empty() {
        // Tile fan-out in L2-resident stripes so deduped source objects are read once across
        // all secondary destinations instead of thrashing L2 per full-object copy.
        const FANOUT_TILE: usize = 256 << 10;
        let mut tile_start = 0usize;
        while tile_start < verified.len() {
            if should_stop() {
                return (
                    Some(Err(DiskMiss::Refused("the read was stopped".into()))),
                    false,
                );
            }
            let tile_end = (tile_start + FANOUT_TILE).min(verified.len());
            for (start, end, dst) in &mut secondaries {
                let ov_start = tile_start.max(*start);
                let ov_end = tile_end.min(*end);
                if ov_start < ov_end {
                    dst[ov_start - *start..ov_end - *start]
                        .copy_from_slice(&verified[ov_start..ov_end]);
                }
            }
            tile_start = tile_end;
        }
    }
    (Some(Ok(())), false)
}

#[allow(clippy::too_many_arguments)]
fn read_objects_direct(
    root: &DiskRoot,
    deps: &[disk_store::Dependency],
    ring: &mut ODirectRing,
    mut prefetch_ring: Option<&mut ODirectRing>,
    allow_page_cache: bool,
    warm_crc_only: bool,
    #[cfg(unix)] expected_stamps: &[Option<disk_store::LiveFileStamp>],
    next: &AtomicUsize,
    stop: &AtomicBool,
    cancel: Option<&AtomicBool>,
    dep_jobs: &[Mutex<Option<DepSlices<'_>>>],
    failure: &Mutex<Option<DiskMiss>>,
    corrupt_found: &Mutex<Vec<H64>>,
    recorded_stamps: &Mutex<LiveStampUpdates>,
) {
    loop {
        let index = next.fetch_add(1, Ordering::Relaxed);
        if index >= deps.len()
            || stop.load(Ordering::Relaxed)
            || cancel.is_some_and(|c| c.load(Ordering::Relaxed))
        {
            return;
        }
        let mut targets = dep_jobs[index]
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .take()
            .unwrap_or_default();
        let should_stop =
            || stop.load(Ordering::Relaxed) || cancel.is_some_and(|c| c.load(Ordering::Relaxed));
        let (direct_outcome, fallback_allow_page_cache) = try_read_full_target_direct_buffered(
            root,
            &deps[index],
            &mut targets,
            allow_page_cache,
            warm_crc_only,
            #[cfg(unix)]
            expected_stamps[index],
            recorded_stamps,
            &should_stop,
        );
        let outcome = match direct_outcome {
            Some(done) => done,
            None => match ring.acquire() {
                None => Err(DiskMiss::Refused("the read ring is busy".into())),
                Some(slot) => {
                    let mut prefetch_slot = if deps[index].file_bytes >= 1 << 20 {
                        prefetch_ring
                            .as_deref_mut()
                            .and_then(|pr| pr.acquire().map(|ps| (pr, ps)))
                    } else {
                        None
                    };
                    let outcome = disk_store::read_object_verified_pipelined_with_mode(
                        root,
                        &deps[index],
                        ring,
                        slot,
                        prefetch_slot.as_mut().map(|(pr, ps)| (&mut **pr, *ps)),
                        fallback_allow_page_cache,
                        &mut |offset, bytes| {
                            if should_stop() {
                                return Err(DiskMiss::Refused("the read was stopped".into()));
                            }
                            let chunk_end = offset + bytes.len() as u64;
                            for (dep_start, dep_end, dst) in &mut targets {
                                let start = offset.max(*dep_start);
                                let end = chunk_end.min(*dep_end);
                                if start < end {
                                    let src_start = (start - offset) as usize;
                                    let src_end = (end - offset) as usize;
                                    let dst_start = (start - *dep_start) as usize;
                                    let dst_end = (end - *dep_start) as usize;
                                    dst[dst_start..dst_end]
                                        .copy_from_slice(&bytes[src_start..src_end]);
                                }
                            }
                            Ok(())
                        },
                    );
                    if let Some((pr, ps)) = prefetch_slot {
                        let _ = pr.abandon(ps);
                    }
                    let _ = ring.abandon(slot);
                    outcome
                }
            },
        };
        if let Err(miss) = outcome {
            if matches!(miss, DiskMiss::Corrupt(_) | DiskMiss::Absent) {
                let bad_id = deps[index].id;
                let mut list = corrupt_found.lock().unwrap_or_else(|p| p.into_inner());
                if !list.contains(&bad_id) {
                    list.push(bad_id);
                }
            }
            failure
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .get_or_insert(miss);
            stop.store(true, Ordering::Relaxed);
            return;
        }
    }
}

impl KvDisk {
    /// Returns verified on-disk [`Dependency`] objects for full, block-aligned `PageChunk` frames
    /// already persisted by the stored entry of this load (or tenant scope). That entry shares the
    /// longest common fed prefix with `tokens`. This covers growing turns with a short divergent
    /// previous-tip suffix and forked branches sharing an immutable prefix. Reusing these
    /// dependencies avoids device readback, staging, hashing, and NVMe writes for immutable prefix
    /// frames. Any missing or size-mismatched object is omitted fail-closed.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn reusable_page_chunks(
        &self,
        tokens: &[u32],
    ) -> std::collections::HashMap<(u32, u64, u64), Dependency> {
        self.reusable_page_chunks_in_scope(tokens, None)
    }

    pub(crate) fn reusable_page_chunks_in_scope(
        &self,
        tokens: &[u32],
        tenant_scope: Option<&str>,
    ) -> std::collections::HashMap<(u32, u64, u64), Dependency> {
        let mut out = std::collections::HashMap::new();
        if tokens.len() < 2 {
            return out;
        }
        let (namespace, found) = {
            let state = self.shared.lock();
            let (namespace, _) = self.shared.scope_pair(&state, tenant_scope);
            let found = state
                .prefix_index
                .get(&namespace)
                .and_then(|trie| trie.best_lcp(tokens, 2, BLOCK_ROWS as usize))
                .map(|(sp, kl, &(sha, _))| (sp, kl, sha));
            (namespace, found)
        };
        let Some((shared_positions, _, sha)) = found else {
            return out;
        };
        let Ok(manifest) = self.shared.root.read_entry(&sha) else {
            return out;
        };
        if manifest.namespace.0 != namespace
            || !manifest.tokens_prefix_equal(&tokens[..shared_positions])
        {
            return out;
        }
        let max_positions = shared_positions as u64;
        let mut checked_deps: std::collections::HashMap<[u8; 32], Option<u64>> =
            std::collections::HashMap::new();
        let dep_by_id: std::collections::HashMap<[u8; 32], Dependency> = manifest
            .dependencies
            .into_iter()
            .filter(|dep| {
                let actual = *checked_deps.entry(dep.id.0).or_insert_with(|| {
                    std::fs::metadata(self.shared.root.object_path(&dep.id))
                        .ok()
                        .filter(|m| m.is_file())
                        .map(|m| m.len())
                });
                actual == Some(dep.file_bytes)
            })
            .map(|dep| (dep.id.0, dep))
            .collect();
        for pv in &manifest.page_versions {
            if pv.layer & WHOLE_LAYER_PAGE_FLAG != 0
                || pv.valid_rows == 0
                || !pv.first_pos.is_multiple_of(BLOCK_ROWS)
                || !pv.valid_rows.is_multiple_of(BLOCK_ROWS)
                || pv
                    .first_pos
                    .checked_add(pv.valid_rows)
                    .is_none_or(|end| end > max_positions)
            {
                continue;
            }
            if let Some(dep) = dep_by_id.get(&pv.dep.0)
                && dep.file_bytes == pv.byte_length
            {
                out.insert((pv.layer, pv.first_pos, pv.valid_rows), dep.clone());
            }
        }
        out
    }

    fn validate_reused_objects(root: &DiskRoot, spec: &WriteSpec) -> Result<Vec<H64>, WriteSkip> {
        let mut reused_pinned: Vec<H64> = Vec::new();
        let mut checked_deps: std::collections::HashMap<[u8; 32], Option<u64>> =
            std::collections::HashMap::new();
        for (idx, maybe_dep) in spec.reused_objects.iter().enumerate() {
            if let Some(dep) = maybe_dep {
                if !matches!(spec.object_roles[idx], ObjectRole::PageChunk { .. })
                    || dep.file_bytes != spec.object_bytes[idx]
                {
                    return Err(WriteSkip::Invalid);
                }
                let actual = *checked_deps.entry(dep.id.0).or_insert_with(|| {
                    std::fs::metadata(root.object_path(&dep.id))
                        .ok()
                        .filter(|m| m.is_file())
                        .map(|m| m.len())
                });
                if actual != Some(dep.file_bytes) {
                    return Err(WriteSkip::Invalid);
                }
                reused_pinned.push(dep.id);
            }
        }
        Ok(reused_pinned)
    }

    /// Starts a save, or says why it is not worth one. The entry's bytes are reserved against the
    /// quota first, evicting the least recently used entries to make room.
    pub(crate) fn begin_write(&mut self, spec: WriteSpec) -> Result<WriteJob, WriteSkip> {
        self.begin_write_for_tenant(spec, None)
    }

    fn validate_write_spec(spec: &WriteSpec) -> Result<(), WriteSkip> {
        if spec.tokens.len() < 2
            || spec.object_bytes.is_empty()
            || spec.object_bytes.contains(&0)
            || spec.object_roles.len() != spec.object_bytes.len()
            || (!spec.reused_objects.is_empty()
                && spec.reused_objects.len() != spec.object_bytes.len())
        {
            return Err(WriteSkip::Invalid);
        }
        let p = spec.positions();
        let mut seen_page = false;
        for role in &spec.object_roles {
            match *role {
                ObjectRole::FixedState { .. } if seen_page => return Err(WriteSkip::Invalid),
                ObjectRole::FixedState { .. } => {}
                ObjectRole::Pages => seen_page = true,
                ObjectRole::PageChunk {
                    layer,
                    first_pos,
                    valid_rows,
                } => {
                    seen_page = true;
                    let Some(end) = first_pos.checked_add(valid_rows) else {
                        return Err(WriteSkip::Invalid);
                    };
                    if layer & WHOLE_LAYER_PAGE_FLAG != 0
                        || valid_rows == 0
                        || end > p
                        || !first_pos.is_multiple_of(BLOCK_ROWS)
                        || (end < p && !valid_rows.is_multiple_of(BLOCK_ROWS))
                    {
                        return Err(WriteSkip::Invalid);
                    }
                }
            }
        }
        Ok(())
    }

    /// Updates LRU metadata for an existing prefix entry.
    /// Returns `Some(Some(sha))` for a due disk touch, `Some(None)` during cooldown or missing record metadata, or `None` for a miss.
    fn touch_existing_entry(
        state: &mut State,
        namespace: [u8; 32],
        tokens: &[u32],
        stamp: u64,
    ) -> Option<Option<H64>> {
        let sha = state
            .prefix_index
            .get(&namespace)
            .and_then(|trie| trie.get(tokens))
            .map(|&(sha, _)| sha)?;
        let mut should_touch = false;
        if let Some(at) = state.sha_index_in_namespace(&sha.0, namespace) {
            state.set_record_last_use(at, stamp);
            let record = &mut state.records[at];
            if record.last_disk_touch.elapsed() >= TOUCH_COOLDOWN {
                record.last_disk_touch = Instant::now();
                should_touch = true;
            }
        }
        Some(should_touch.then_some(sha))
    }

    pub(crate) fn begin_write_for_tenant(
        &mut self,
        spec: WriteSpec,
        tenant_scope: Option<&str>,
    ) -> Result<WriteJob, WriteSkip> {
        Self::validate_write_spec(&spec)?;
        // Fail closed on any reused dependency that is wrong-sized, missing on disk, or attached
        // to non-PageChunk fixed state.
        let reused_pinned = Self::validate_reused_objects(&self.shared.root, &spec)?;
        if (spec.positions() as usize) < MIN_POSITIONS {
            return Err(WriteSkip::Short);
        }
        let need = spec.new_payload_bytes() + 4_096 + 12 * spec.tokens.len() as u64;
        let (namespace, identity, reservation) = {
            let mut state = self.shared.lock();
            let (namespace, identity) = self.shared.scope_pair(&state, tenant_scope);
            let stamp = state.tick();
            if let Some(touch_sha) =
                Self::touch_existing_entry(&mut state, namespace, spec.tokens.as_slice(), stamp)
            {
                drop(state);
                if let Some(sha) = touch_sha {
                    self.shared.root.touch_entry(&sha);
                }
                return Err(WriteSkip::Present);
            }
            // Pin reused objects before eviction so LRU cannot remove any shared dependency while
            // we make room for the new delta objects.
            for dep in spec.reused_objects.iter().flatten() {
                *state.pinned.entry(dep.id.0).or_insert(0) += 1;
                state.pinned_bytes.entry(dep.id.0).or_insert(dep.file_bytes);
            }
            let unpin_reused = |state: &mut State, ids: &[H64]| {
                self.shared.release_pinned_objects(state, ids);
                self.shared.sync_budget_usage(state);
            };
            if need > state.quota {
                let quota = state.quota;
                unpin_reused(&mut state, &reused_pinned);
                return Err(WriteSkip::OverQuota { need, quota });
            }
            if !self.shared.evict_for(&mut state, need) {
                let quota = state.quota;
                unpin_reused(&mut state, &reused_pinned);
                return Err(WriteSkip::OverQuota { need, quota });
            }
            let root_key = state.root_key;
            let reservation = if let Some(budget) = state.shared_budget.clone() {
                loop {
                    match budget.try_reserve_kv_write(root_key, need) {
                        Ok(res) => break Some(res),
                        Err(DiskReservationErr::InsufficientHeadroom { .. })
                            if self.shared.evict_one_unfenced(&mut state) =>
                        {
                            self.shared.sync_budget_usage(&mut state);
                        }
                        Err(_) => {
                            self.shared.sync_budget_usage(&mut state);
                            let quota = state.quota;
                            unpin_reused(&mut state, &reused_pinned);
                            return Err(WriteSkip::OverQuota { need, quota });
                        }
                    }
                }
            } else {
                None
            };
            // The filesystem must keep its reserve after this entry and what other saves have
            // promised: a shared disk that is nearly full is left alone, not filled.
            if let Some(free) = free_bytes(&self.dir)
                && free
                    < state
                        .reserved
                        .saturating_add(need)
                        .saturating_add(self.min_free)
            {
                unpin_reused(&mut state, &reused_pinned);
                drop(reservation);
                return Err(WriteSkip::DiskLow { free, need });
            }
            state.reserved += need;
            (namespace, identity, reservation)
        };
        self.next_id += 1;
        let id = self.next_id;
        let positions = spec.positions();
        let recycle_gen = self
            .shared
            .write_recycle
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
            .prepare_namespace(namespace);
        if self
            .commands
            .send(Command::Begin {
                id,
                spec: Box::new(spec),
                need,
                namespace,
                identity: Box::new(identity),
                reused_pinned: reused_pinned.clone(),
                reservation,
            })
            .is_err()
        {
            let mut state = self.shared.lock();
            state.reserved -= need;
            self.shared
                .release_pinned_objects(&mut state, &reused_pinned);
            self.shared.drain_deferred_corrupt_purges(&mut state);
            self.shared.sync_budget_usage(&mut state);
            return Err(WriteSkip::WriterDown);
        }
        Ok(WriteJob {
            id,
            positions,
            recycle_gen,
            namespace,
        })
    }

    /// Acquires a `CHUNK_BYTES` write buffer from the namespace-scoped recycle pool (zero page
    /// faults and zero re-zeroing because `copy_chunk` overwrites `0..chunk_len`), falling back
    /// to `alloc_zeroed_bytes` on pool miss.
    pub(crate) fn take_write_chunk(
        &self,
        job: &WriteJob,
        chunk_len: usize,
    ) -> Result<Vec<u8>, EngError> {
        if chunk_len == 0 {
            return Ok(Vec::new());
        }
        if chunk_len <= CHUNK_BYTES
            && let Some(buf) = self
                .shared
                .write_recycle
                .lock()
                .unwrap_or_else(|poison| poison.into_inner())
                .pop(job.recycle_gen)
        {
            return Ok(buf);
        }
        alloc_zeroed_bytes("kv disk chunk", chunk_len)
    }

    /// Returns an unsent pooled `CHUNK_BYTES` buffer (e.g. after `Push::Full`).
    pub(crate) fn return_write_chunk(&self, job: &WriteJob, buf: Vec<u8>) {
        recycle_write_buf(&self.shared.write_recycle, job.recycle_gen, buf);
    }

    /// Offers one chunk of the entry's bytes (objects back to back) to the writer.
    pub(crate) fn push(&self, job: &WriteJob, bytes: Vec<u8>) -> Push {
        let len = bytes.len();
        self.push_chunk(job, bytes, len)
    }

    /// Offers the leading `len` valid bytes of `bytes` to the writer. Recycles `bytes` on
    /// completion for buffers from this job's namespace-scoped `CHUNK_BYTES` pool.
    pub(crate) fn push_chunk(&self, job: &WriteJob, bytes: Vec<u8>, len: usize) -> Push {
        debug_assert!(len <= bytes.len());
        let len = len.min(bytes.len());
        let recycle_gen = if bytes.len() == CHUNK_BYTES && bytes.capacity() == CHUNK_BYTES {
            job.recycle_gen
        } else {
            0
        };
        match self.commands.try_send(Command::Data {
            id: job.id,
            bytes,
            len,
            recycle_gen,
        }) {
            Ok(()) => Push::Sent,
            Err(TrySendError::Full(Command::Data { bytes, .. })) => Push::Full(bytes),
            Err(_) => Push::Dead,
        }
    }

    /// Cancels a save: staged bytes are discarded and its reservation is released.
    ///
    /// The cancel is recorded in the shared state read by the writer, so a full command queue
    /// cannot lose it. The command only wakes a waiting writer.
    pub(crate) fn abort(&self, job: &WriteJob) {
        self.shared.lock().aborted.insert(job.id);
        let _ = self.commands.try_send(Command::Abort { id: job.id });
    }

    /// The writer's finished and failed saves since the last call.
    pub(crate) fn poll(&self) -> Vec<WriteEvent> {
        let events: Vec<WriteEvent> = self.events.try_iter().collect();
        for event in &events {
            if let WriteEvent::Done {
                written_bytes, ms, ..
            } = event
                && *written_bytes > 0
            {
                self.record_save(*written_bytes, ms.round().max(1.0) as u64);
            }
        }
        events
    }

    /// Notes a completed save of `bytes` that took `ms` from its start to its report.
    fn record_save(&self, bytes: u64, ms: u64) {
        self.saved_total
            .fetch_add(bytes, std::sync::atomic::Ordering::Relaxed);
        let mut recent = self
            .recent_saves
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        recent.push_back((bytes, ms));
        while recent.len() > RECENT_SAVES {
            recent.pop_front();
        }
        drop(recent);
        if bytes >= PROFILE_WRITE_MIN_BYTES && ms > 0 {
            let sample_bps = (bytes as f64 / (ms as f64 / 1000.0)).max(WRITE_RATE_FLOOR);
            self.record_observed_write_bps(sample_bps);
        }
    }

    /// The write rate in bytes per second that a stop plans with, and its source. After 16 MiB are
    /// written in total, it uses the rate of the most recent saves. That rate is bytes over time
    /// from start to report, including syncs and publication. Aborted saves do not count. It is the
    /// lower of the rate over the last `RECENT_SAVES` saves and the newest save's rate. Thus a disk
    /// that just slowed down is believed immediately, while one that just sped up is not.
    /// Before that, it uses the start-up probe rate. Never below `WRITE_RATE_FLOOR`.
    pub(crate) fn write_rate(&self) -> (f64, RateSource) {
        if self.saved_total.load(std::sync::atomic::Ordering::Relaxed) >= MIN_RATE_BYTES {
            let recent = self
                .recent_saves
                .lock()
                .unwrap_or_else(|poison| poison.into_inner());
            if let Some(rate) = rate_of_recent_saves(recent.iter()) {
                return (rate, RateSource::Saves);
            }
        }
        (self.probe_rate, RateSource::Probe)
    }

    /// Overrides the free space a write must leave behind.
    #[cfg(test)]
    pub(crate) fn set_min_free(&mut self, bytes: u64) {
        self.min_free = bytes;
    }

    /// Whether no save is in flight.
    pub(crate) fn is_idle(&self) -> bool {
        self.shared.lock().reserved == 0
    }

    /// Waits until the writer has finished every save started so far, or `timeout` passes.
    pub(crate) fn wait_idle(&self, timeout: Duration) -> bool {
        let deadline = Instant::now() + timeout;
        loop {
            if self.shared.lock().reserved == 0 {
                return true;
            }
            if Instant::now() >= deadline {
                return false;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
    }
}

impl Drop for KvDisk {
    fn drop(&mut self) {
        self.cancel_async_read();
        let _ = self.commands.send(Command::Stop);
        if let Some(writer) = self.writer.take() {
            let _ = writer.join();
        }
        {
            let mut state = self.shared.lock();
            self.shared.drain_deferred_corrupt_purges(&mut state);
            state.reconcile_retained_foreign();
            self.shared.sync_budget_usage(&mut state);
            let root_key = state.root_key;
            let tracked = state.tracked_committed_bytes;
            if tracked == 0
                && let Some(ref budget) = state.shared_budget
            {
                budget.detach_persistent_kv_root(root_key);
            }
        }
        // The rings' memory goes back to the pool for the next open.
        let mut spares = SPARE_BUFFERS
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        for ring in std::mem::take(&mut self.rings) {
            spares.extend(ring.into_memory());
        }
    }
}

/// The reader threads that verify one entry's objects at once, each with its own ring.
/// Default concurrent async NVMe readers on healthy NVMe drives (`>= CONCURRENT_READ_RATE_FLOOR`).
const DEFAULT_CONCURRENT_ASYNC_READS: usize = 2;

const READ_WORKERS: usize = 4;
/// Upper bound on parallel read workers on Apple Silicon solo full-pool restores. Measured
/// peak is at `w=12` across `120x560 KiB`, `49x4 MiB`, `32x8 MiB`, and `64x8 MiB`
/// `CRC32C`-only `67.9 GB/s`. `w=14` regressed `64x8 MiB` `CRC32C`-only `7.903 -> 8.508 ms`
/// and default `striped_read_and_dedup_probe`.
const APPLE_MAX_READ_WORKERS: usize = 12;
/// Upper bound on parallel verified read workers on Linux `btrfs` or fast measured NVMe drives
/// (`calibrated_read_bps >= FAST_NVME_READ_FLOOR_BPS`). Measured `O_DIRECT` + SHA-256 scaling:
/// `1.24x-1.48x` on `btrfs` (`6,287 MB/s` bare) and `1.16x-1.26x` on fast `ext4` (`4,426 MB/s`
/// bare, `4,422.1 MB/s` at `w=8`), while slower `~1,940 MB/s` `ext4` drives stay at `w=4`.
const FAST_NVME_MAX_READ_WORKERS: usize = 8;
/// Measured read-rate floor (bytes/s) required to expand non-`btrfs` Linux read workers past `4`.
/// Sits above single-core x86 SHA-256 (`2.28-2.48 GB/s`) and `~1.94 GB/s` `ext4` drives.
const FAST_NVME_READ_FLOOR_BPS: f64 = 2_500_000_000.0;
/// Minimum restore payload before expanding beyond `READ_WORKERS`.
const EXTRA_READ_MIN_BYTES: u64 = 8 << 20;

fn read_worker_limit(apple: bool, is_btrfs: bool, calibrated_read_bps: Option<f64>) -> usize {
    if apple {
        APPLE_MAX_READ_WORKERS
    } else if is_btrfs
        || calibrated_read_bps.is_some_and(|bps| bps.is_finite() && bps >= FAST_NVME_READ_FLOOR_BPS)
    {
        FAST_NVME_MAX_READ_WORKERS
    } else {
        READ_WORKERS
    }
}

/// Bounds dynamic read-worker expansion for non-`btrfs` Linux `O_DIRECT` restores. There
/// `8 x 8 MiB` concurrent direct reads regressed `ext4` NVMe bandwidth (`3,190 -> 2,527 MB/s`,
/// `+26.21%` latency). Keeps `w=8` for `RWF_NOWAIT` page-cache reads (`5,060 -> 6,147 MB/s`)
/// and Linux `btrfs`, and `w=12` for Apple Silicon.
fn read_worker_cap_for_mode(
    apple: bool,
    is_btrfs: bool,
    allow_page_cache: bool,
    calibrated_max: usize,
) -> usize {
    if apple || is_btrfs || allow_page_cache {
        calibrated_max
    } else {
        calibrated_max.min(READ_WORKERS)
    }
}

fn read_worker_target(
    base_rings: usize,
    dep_count: usize,
    total_bytes: u64,
    env_override: Option<usize>,
    cores: usize,
    max_workers: usize,
) -> usize {
    if dep_count == 0 {
        return 0;
    }
    let solo_expand = max_workers > READ_WORKERS && base_rings == READ_WORKERS;
    let cap = if solo_expand {
        cores.clamp(READ_WORKERS, max_workers)
    } else {
        base_rings.max(1)
    };
    let wanted = match env_override {
        Some(n) => n.clamp(1, cap),
        None if solo_expand && total_bytes >= EXTRA_READ_MIN_BYTES && dep_count > base_rings => cap,
        None => base_rings.max(1),
    };
    wanted.min(dep_count)
}

/// What a reader thread sends to the thread that owns the sink.
enum Piece {
    Chunk(usize, u64, Vec<u8>),
    Done(usize, Result<(), DiskMiss>),
}

const MIN_RECYCLED_CHUNK_BYTES: usize = 64 * 1024;

fn recycle_chunk_buf(pool: &std::sync::Mutex<Vec<Vec<u8>>>, buf: Vec<u8>) {
    if buf.capacity() < MIN_RECYCLED_CHUNK_BYTES {
        return;
    }
    let rejected = {
        let mut guard = pool.lock().unwrap_or_else(|poison| poison.into_inner());
        crate::family::session_park::push_read_recycle_buf(&mut guard, buf)
    };
    drop(rejected);
}

/// Tri-state page-cache fast-path switch for verified `KvDisk` reads.
/// - `0`/`false`/`off`/`no`: force pure `O_DIRECT` (Linux) / `F_NOCACHE` (Apple).
/// - `1`/`true`/`on`/`yes`: enable buffered page-cache reads (Apple) or `preadv2(RWF_NOWAIT)`
///   warm-hit with `O_DIRECT` fallback (Linux).
/// - unset/`auto`: enabled on unpressured Apple Silicon APFS (`room >= 2 * total_bytes + 2 GiB`).
///   Stays off on Linux until `btrfs` + `ext4` end-to-end qualification completes.
pub(crate) const KV_DISK_BUFFERED_READ_VAR: &str = "FIFI_KV_DISK_BUFFERED_READ";
/// Opt-in experimental switch (`=1`/`true`/`on`/`yes`). On live-process re-reads whose open-fd
/// `(dev, ino, size, mtime_sec, mtime_nsec, ctime_sec, ctime_nsec)` matches an earlier full
/// `SHA-256 + CRC32C` pass, it verifies exact length + hardware `CRC32C` only.
/// Default/unset/`auto`/`0`/malformed stays on full `SHA-256 + CRC32C`.
pub(crate) const KV_DISK_WARM_CRC_ONLY_VAR: &str = "FIFI_KV_DISK_WARM_CRC_ONLY";

fn resolve_warm_crc_only() -> bool {
    crate::env_switch::parse_auto_or_bool_env(KV_DISK_WARM_CRC_ONLY_VAR)
        .ok()
        .flatten()
        .unwrap_or(false)
}
const BUFFERED_READ_MIN_SPARE_BYTES: u64 = 2 << 30;

fn resolve_buffered_read(
    apple: bool,
    total_bytes: u64,
    available_room_bytes: Option<u64>,
    env_override: Option<bool>,
) -> bool {
    match env_override {
        Some(explicit) => explicit,
        None if apple => {
            let required = total_bytes
                .checked_mul(2)
                .and_then(|b| b.checked_add(BUFFERED_READ_MIN_SPARE_BYTES));
            required
                .zip(available_room_bytes)
                .is_some_and(|(need, room)| room >= need)
        }
        None => false,
    }
}

fn resolve_buffered_read_for_entry(total_bytes: u64) -> Result<bool, DiskMiss> {
    let env_override = crate::env_switch::parse_auto_or_bool_env(KV_DISK_BUFFERED_READ_VAR)
        .map_err(DiskMiss::Refused)?;
    let room = (cfg!(target_vendor = "apple") && env_override.is_none())
        .then(|| crate::family::mem::entry_room_bytes("kv disk"))
        .flatten();
    Ok(resolve_buffered_read(
        cfg!(target_vendor = "apple"),
        total_bytes,
        room,
        env_override,
    ))
}

/// Reads objects `next` hands out, one at a time. Verifies each against its manifest entry
/// and sends its chunks using recycled buffers from `recycle`. Stops at once on `stop` or `cancel`.
#[allow(clippy::too_many_arguments)]
fn read_objects(
    root: &DiskRoot,
    deps: &[disk_store::Dependency],
    ring: &mut ODirectRing,
    mut prefetch_ring: Option<&mut ODirectRing>,
    allow_page_cache: bool,
    next: &AtomicUsize,
    stop: &AtomicBool,
    cancel: Option<&AtomicBool>,
    tx: &SyncSender<Piece>,
    recycle: &std::sync::Mutex<Vec<Vec<u8>>>,
) {
    loop {
        let index = next.fetch_add(1, Ordering::Relaxed);
        if index >= deps.len()
            || stop.load(Ordering::Relaxed)
            || cancel.is_some_and(|c| c.load(Ordering::Relaxed))
        {
            return;
        }
        let outcome = match ring.acquire() {
            None => Err(DiskMiss::Refused("the read ring is busy".into())),
            Some(slot) => {
                let mut prefetch_slot = if deps[index].file_bytes >= 1 << 20 {
                    prefetch_ring
                        .as_deref_mut()
                        .and_then(|pr| pr.acquire().map(|ps| (pr, ps)))
                } else {
                    None
                };
                let outcome = disk_store::read_object_verified_pipelined_with_mode(
                    root,
                    &deps[index],
                    ring,
                    slot,
                    prefetch_slot.as_mut().map(|(pr, ps)| (&mut **pr, *ps)),
                    allow_page_cache,
                    &mut |offset, bytes| {
                        if stop.load(Ordering::Relaxed)
                            || cancel.is_some_and(|c| c.load(Ordering::Relaxed))
                        {
                            return Err(DiskMiss::Refused("the read was stopped".into()));
                        }
                        let mut buf = if bytes.len() >= MIN_RECYCLED_CHUNK_BYTES {
                            let reused = {
                                let mut guard =
                                    recycle.lock().unwrap_or_else(|poison| poison.into_inner());
                                crate::family::session_park::pop_best_fit_read_buf(
                                    &mut guard,
                                    bytes.len(),
                                )
                            };
                            reused.unwrap_or_default()
                        } else {
                            Vec::new()
                        };
                        buf.clear();
                        buf.extend_from_slice(bytes);
                        tx.send(Piece::Chunk(index, offset, buf))
                            .map_err(|_| DiskMiss::Refused("the reader's consumer is gone".into()))
                    },
                );
                if let Some((pr, ps)) = prefetch_slot {
                    let _ = pr.abandon(ps);
                }
                let _ = ring.abandon(slot);
                outcome
            }
        };
        if tx.send(Piece::Done(index, outcome)).is_err() {
            return;
        }
    }
}

/// A save in flight.
#[derive(Debug)]
pub(crate) struct WriteJob {
    id: u64,
    positions: u64,
    recycle_gen: u64,
    namespace: [u8; 32],
}

impl WriteJob {
    pub(crate) fn id(&self) -> u64 {
        self.id
    }

    pub(crate) fn positions(&self) -> u64 {
        self.positions
    }
}

/// Maximum concurrent `FinishPool` workers per multi-object save (`HashDedupOrWrite` +
/// `ObjectWriter::finish_batched`). Since Slice BZ moved SHA-256/CRC32C/live-dedup onto
/// `FinishPool`, Apple Silicon APFS scales sharply past `w=4` (`32x8 MiB` dup save:
/// `35.28-35.48 ms` / `18.68-18.90 ms` enqueue at `w=4` -> `18.01-18.03 ms` / `5.92 ms` enqueue
/// at `w=12`, `14.9 GB/s`, matching Linux `ext4` `w=12` and `APPLE_MAX_READ_WORKERS`).
const FINISH_WORKERS: usize = 12;

/// Measured Linux `btrfs` finish-worker knee on NVMe (`120x560 KiB`: `1.59x-2.04x`,
/// `49x4 MiB`: `1.39x-1.40x` vs `w=12`). Non-`btrfs` stays bounded at `FINISH_WORKERS`.
const BTRFS_FINISH_WORKERS: usize = 24;
#[cfg(target_os = "linux")]
const BTRFS_SUPER_MAGIC: rustix::fs::FsWord = 0x9123_683e_u32 as rustix::fs::FsWord;

#[cfg(target_os = "linux")]
fn path_is_btrfs(path: &Path) -> bool {
    rustix::fs::statfs(path).is_ok_and(|stat| stat.f_type == BTRFS_SUPER_MAGIC)
}

#[cfg(not(target_os = "linux"))]
fn path_is_btrfs(_path: &Path) -> bool {
    false
}

fn finish_worker_limit(is_btrfs: bool, cores: usize) -> usize {
    if is_btrfs {
        cores.clamp(FINISH_WORKERS, BTRFS_FINISH_WORKERS)
    } else {
        FINISH_WORKERS
    }
}

/// Soft staging-byte ceiling per active `FinishPool` worker wave (up to 2x including the
/// bounded `sync_channel` queue) so large objects (`OBJECT_BYTE_MAX = 1 GiB`) never multiply into
/// multi-GiB concurrent staging files.
const FINISH_STAGING_CAP_BYTES: u64 = 128 << 20;

#[cfg(test)]
fn finish_worker_count(object_bytes: &[u64], reused: &[Option<disk_store::Dependency>]) -> usize {
    finish_worker_count_for(object_bytes, reused, FINISH_WORKERS)
}

fn finish_worker_count_for(
    object_bytes: &[u64],
    reused: &[Option<disk_store::Dependency>],
    max_workers: usize,
) -> usize {
    let mut unreused = 0usize;
    let mut max_bytes = 0u64;
    for (i, &sz) in object_bytes.iter().enumerate() {
        if !matches!(reused.get(i), Some(Some(_))) {
            unreused += 1;
            max_bytes = max_bytes.max(sz);
        }
    }
    let max_workers = max_workers.max(1);
    let byte_cap = FINISH_STAGING_CAP_BYTES
        .checked_div(max_bytes)
        .map_or(max_workers, |n| {
            usize::try_from(n.max(1)).unwrap_or(max_workers)
        });
    max_workers.min(byte_cap).min(unreused)
}

type FinishMsg = (usize, Result<(disk_store::Dependency, bool), String>);

const GROUP_COMMIT_MAX_ENTRIES: usize = WRITER_QUEUE;

enum FinishTask {
    Writer {
        index: usize,
        writer: disk_store::ObjectWriter,
    },
    HashDedupOrWrite {
        index: usize,
        buf: Arc<Vec<u8>>,
        range: std::ops::Range<usize>,
        size: u64,
        recycle_gen: u64,
    },
}

impl FinishTask {
    fn discard(self, root: &DiskRoot) {
        if let Self::Writer { writer, .. } = self {
            root.discard_object(writer);
        }
    }
}

fn record_verified_object_state(
    state: &mut State,
    dep: &disk_store::Dependency,
    wrote_new: bool,
    #[cfg(unix)] stamp: Option<disk_store::LiveFileStamp>,
) {
    *state.pinned.entry(dep.id.0).or_insert(0) += 1;
    state.pinned_bytes.entry(dep.id.0).or_insert(dep.file_bytes);
    if wrote_new {
        state.objects_dirty = true;
    }
    state.verified_live.insert(dep.id.0);
    #[cfg(unix)]
    if let Some(st) = stamp {
        state.verified_live_stamps.insert(dep.id.0, st);
    } else if wrote_new {
        state.verified_live_stamps.remove(&dep.id.0);
    }
}

fn finish_and_record_writer(
    shared: &Shared,
    writer: disk_store::ObjectWriter,
) -> Result<(disk_store::Dependency, bool), String> {
    #[cfg(unix)]
    let res = writer
        .finish_batched_status_stamped(&shared.root)
        .map_err(|e| e.to_string());
    #[cfg(not(unix))]
    let res = writer
        .finish_batched_status(&shared.root)
        .map_err(|e| e.to_string());
    #[cfg(unix)]
    {
        res.map(|(dep, wrote_new, stamp)| {
            // Pin, mark dirty if newly written, and record verified state + stamp under
            // `shared.lock()` before the next Data chunk or dedup check.
            let mut state = shared.lock();
            record_verified_object_state(&mut state, &dep, wrote_new, stamp);
            (dep, wrote_new)
        })
    }
    #[cfg(not(unix))]
    {
        if let Ok((ref dep, wrote_new)) = res {
            let mut state = shared.lock();
            record_verified_object_state(&mut state, dep, wrote_new);
        }
        res
    }
}

fn run_finish_task(shared: &Shared, task: FinishTask) -> FinishMsg {
    match task {
        FinishTask::Writer { index, writer } => (index, finish_and_record_writer(shared, writer)),
        FinishTask::HashDedupOrWrite {
            index,
            buf,
            range,
            size,
            recycle_gen,
        } => {
            let slice = &buf[range];
            let sha = crate::digest::sha256_bytes(slice);
            let crc = disk_store::crc32c(slice);
            // `try_dedup_verified_live` already pins the object under `shared.lock()`.
            if let Some(dep) = try_dedup_verified_live(shared, sha, crc, size) {
                recycle_write_arc(&shared.write_recycle, recycle_gen, buf);
                return (index, Ok((dep, false)));
            }
            let res = (|| {
                let mut writer = shared.root.begin_object().map_err(|e| e.to_string())?;
                if let Err(err) = writer.write_whole_prehashed(slice, sha, crc) {
                    shared.root.discard_object(writer);
                    return Err(err.to_string());
                }
                finish_and_record_writer(shared, writer)
            })();
            recycle_write_arc(&shared.write_recycle, recycle_gen, buf);
            (index, res)
        }
    }
}

struct FinishPool {
    tx: Option<mpsc::SyncSender<FinishTask>>,
    rx: Receiver<FinishMsg>,
    workers: Vec<std::thread::JoinHandle<()>>,
    capacity: usize,
    in_flight: usize,
    first_err: Option<String>,
    broken: bool,
    worker_panicked: Arc<AtomicBool>,
}

impl Drop for FinishPool {
    fn drop(&mut self) {
        drop(self.tx.take());
        for handle in self.workers.drain(..) {
            let _ = handle.join();
        }
    }
}

impl FinishPool {
    fn new(shared: &Arc<Shared>, worker_count: usize) -> Result<Self, String> {
        let (tx, work_rx) = mpsc::sync_channel::<FinishTask>(worker_count);
        let work_rx = Arc::new(std::sync::Mutex::new(work_rx));
        let (done_tx, rx) = mpsc::channel();
        let worker_panicked = Arc::new(AtomicBool::new(false));
        let mut workers: Vec<std::thread::JoinHandle<()>> = Vec::with_capacity(worker_count);
        for i in 0..worker_count {
            let shared = Arc::clone(shared);
            let work_rx = Arc::clone(&work_rx);
            let done_tx = done_tx.clone();
            let panicked = Arc::clone(&worker_panicked);
            let handle = match std::thread::Builder::new()
                .name(format!("kv-disk-finisher-{i}"))
                .spawn(move || {
                    loop {
                        let next = work_rx.lock().unwrap_or_else(|e| e.into_inner()).recv();
                        let Ok(task) = next else {
                            break;
                        };
                        let msg =
                            match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                                run_finish_task(&shared, task)
                            })) {
                                Ok(msg) => msg,
                                Err(_) => {
                                    panicked.store(true, Ordering::Release);
                                    (0, Err("a finish worker panicked".into()))
                                }
                            };
                        let _ = done_tx.send(msg);
                    }
                }) {
                Ok(handle) => handle,
                Err(e) => {
                    drop(tx);
                    for spawned in workers.drain(..) {
                        let _ = spawned.join();
                    }
                    return Err(format!("starting finish worker {i}: {e}"));
                }
            };
            workers.push(handle);
        }
        Ok(Self {
            tx: Some(tx),
            rx,
            workers,
            capacity: worker_count,
            in_flight: 0,
            first_err: None,
            broken: false,
            worker_panicked,
        })
    }

    fn is_broken(&self) -> bool {
        self.broken || self.worker_panicked.load(Ordering::Acquire)
    }

    fn apply_one(
        &mut self,
        installed: &mut [Option<disk_store::Dependency>],
        newly_pinned: &mut Vec<H64>,
        written_bytes: &mut u64,
        index: usize,
        res: Result<(disk_store::Dependency, bool), String>,
    ) {
        self.in_flight = self.in_flight.saturating_sub(1);
        match res {
            Ok((dep, wrote_new)) => {
                // Worker already inserted the pin and `verified_live` entry under `shared.lock()`.
                newly_pinned.push(dep.id);
                if wrote_new {
                    *written_bytes = written_bytes.saturating_add(dep.file_bytes);
                }
                installed[index] = Some(dep);
            }
            Err(err) => {
                self.first_err.get_or_insert(err);
            }
        }
    }

    fn poll_ready(
        &mut self,
        installed: &mut [Option<disk_store::Dependency>],
        newly_pinned: &mut Vec<H64>,
        written_bytes: &mut u64,
    ) -> Result<(), String> {
        while let Ok((index, res)) = self.rx.try_recv() {
            self.apply_one(installed, newly_pinned, written_bytes, index, res);
        }
        if let Some(err) = self.first_err.clone() {
            return Err(err);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn submit(
        &mut self,
        shared: &Shared,
        installed: &mut [Option<disk_store::Dependency>],
        newly_pinned: &mut Vec<H64>,
        written_bytes: &mut u64,
        max_in_flight: usize,
        task: FinishTask,
    ) -> Result<(), String> {
        if let Err(err) = self.poll_ready(installed, newly_pinned, written_bytes) {
            task.discard(&shared.root);
            return Err(err);
        }
        let wave_cap = max_in_flight.max(1);
        while self.in_flight >= wave_cap {
            match self.rx.recv() {
                Ok((idx, res)) => {
                    self.apply_one(installed, newly_pinned, written_bytes, idx, res);
                    if let Some(err) = self.first_err.clone() {
                        task.discard(&shared.root);
                        return Err(err);
                    }
                }
                Err(_) => {
                    self.broken = true;
                    self.in_flight = 0;
                    task.discard(&shared.root);
                    return Err("the finish worker pool stopped unexpectedly".into());
                }
            }
        }
        let mut pending = task;
        loop {
            let Some(tx) = self.tx.as_ref() else {
                self.broken = true;
                pending.discard(&shared.root);
                return Err("the finish pool is closed".into());
            };
            match tx.try_send(pending) {
                Ok(()) => {
                    self.in_flight += 1;
                    return Ok(());
                }
                Err(mpsc::TrySendError::Full(returned)) => {
                    pending = returned;
                    match self.rx.recv() {
                        Ok((idx, res)) => {
                            self.apply_one(installed, newly_pinned, written_bytes, idx, res);
                            if let Some(err) = self.first_err.clone() {
                                pending.discard(&shared.root);
                                return Err(err);
                            }
                        }
                        Err(_) => {
                            self.broken = true;
                            self.in_flight = 0;
                            pending.discard(&shared.root);
                            return Err("the finish worker pool stopped unexpectedly".into());
                        }
                    }
                }
                Err(mpsc::TrySendError::Disconnected(returned)) => {
                    self.broken = true;
                    self.in_flight = 0;
                    returned.discard(&shared.root);
                    return Err("the finish worker pool stopped unexpectedly".into());
                }
            }
        }
    }

    fn drain_wave(
        &mut self,
        installed: &mut [Option<disk_store::Dependency>],
        newly_pinned: &mut Vec<H64>,
        written_bytes: &mut u64,
    ) -> Result<(), String> {
        while self.in_flight > 0 {
            match self.rx.recv() {
                Ok((index, res)) => {
                    self.apply_one(installed, newly_pinned, written_bytes, index, res);
                }
                Err(_) => {
                    self.broken = true;
                    self.in_flight = 0;
                    return Err("the finish worker pool stopped unexpectedly".into());
                }
            }
        }
        if let Some(err) = self.first_err.take() {
            return Err(err);
        }
        Ok(())
    }
}

fn record_installed(
    shared: &Shared,
    installed: &mut [Option<disk_store::Dependency>],
    newly_pinned: &mut Vec<H64>,
    written_bytes: &mut u64,
    index: usize,
    (dep, wrote_new): (disk_store::Dependency, bool),
    #[cfg(unix)] stamp: Option<disk_store::LiveFileStamp>,
) {
    let mut state = shared.lock();
    if wrote_new {
        *written_bytes = written_bytes.saturating_add(dep.file_bytes);
    }
    record_verified_object_state(
        &mut state,
        &dep,
        wrote_new,
        #[cfg(unix)]
        stamp,
    );
    newly_pinned.push(dep.id);
    installed[index] = Some(dep);
}

fn ensure_verify_pool(
    verify_pool: &mut Option<disk_store::WriteVerifyPool>,
    verify_pool_failed: &mut bool,
    len: usize,
) {
    if len >= disk_store::PARALLEL_WRITE_MIN_BYTES && verify_pool.is_none() && !*verify_pool_failed
    {
        match disk_store::WriteVerifyPool::new() {
            Ok(pool) => *verify_pool = Some(pool),
            Err(_) => *verify_pool_failed = true,
        }
    }
}

fn compute_object_digest(
    buf: &Arc<Vec<u8>>,
    range: std::ops::Range<usize>,
    verify_pool: &mut Option<disk_store::WriteVerifyPool>,
    verify_pool_failed: &mut bool,
) -> ([u8; 32], u32) {
    ensure_verify_pool(verify_pool, verify_pool_failed, range.len());
    if range.len() >= disk_store::PARALLEL_WRITE_MIN_BYTES
        && let Some(pool) = verify_pool.as_mut()
    {
        if let Ok(pair) = pool.hash_and_crc(buf, range.clone()) {
            return pair;
        }
        *verify_pool = None;
        *verify_pool_failed = true;
    }
    let slice = &buf[range];
    (
        crate::digest::sha256_bytes(slice),
        disk_store::crc32c(slice),
    )
}

/// Tests whether `sha` is already verified in this live process and intact on disk. For a match,
/// pins it atomically before releasing the lock for `metadata` so eviction cannot unlink it
/// underneath us.
fn try_dedup_verified_live(
    shared: &Shared,
    sha: [u8; 32],
    crc: u32,
    size: u64,
) -> Option<disk_store::Dependency> {
    if size == 0 {
        return None;
    }
    let id = H64::from_digest(sha);
    #[cfg(unix)]
    let prior_stamp: Option<disk_store::LiveFileStamp>;
    {
        let mut state = shared.lock();
        if !state.verified_live.contains(&sha) {
            return None;
        }
        let known_size = state
            .object_refs
            .get(&sha)
            .map(|&(_, sz)| sz)
            .or_else(|| state.pinned_bytes.get(&sha).copied());
        if known_size != Some(size) {
            return None;
        }
        #[cfg(unix)]
        {
            prior_stamp = state.verified_live_stamps.get(&sha).copied();
        }
        *state.pinned.entry(sha).or_insert(0) += 1;
        state.pinned_bytes.entry(sha).or_insert(size);
    }
    let meta_ok = std::fs::metadata(shared.root.object_path(&id)).is_ok_and(|m| {
        if !m.is_file() || m.len() != size {
            return false;
        }
        #[cfg(unix)]
        if let Some(expected) = prior_stamp
            && disk_store::file_stamp(&m) != expected
        {
            return false;
        }
        true
    });
    let mut state = shared.lock();
    #[cfg(unix)]
    let stamp_stable =
        prior_stamp.is_none_or(|st| state.verified_live_stamps.get(&sha).copied() == Some(st));
    #[cfg(not(unix))]
    let stamp_stable = true;
    if meta_ok && stamp_stable && state.verified_live.contains(&sha) {
        return Some(disk_store::Dependency {
            id,
            file_bytes: size,
            crc32c: disk_store::H8::from_digest(crc.to_be_bytes()),
            billing_engine: shared.root.billing_engine(),
        });
    }
    if !meta_ok {
        state.verified_live.remove(&sha);
        #[cfg(unix)]
        state.verified_live_stamps.remove(&sha);
    }
    shared.release_pinned_objects(&mut state, &[id]);
    None
}

fn submit_finish_task(
    shared: &Arc<Shared>,
    job: &mut Current,
    finisher: &mut Option<FinishPool>,
    pool_workers: usize,
    task: FinishTask,
) -> Result<(), String> {
    if finisher
        .as_ref()
        .is_some_and(|pool| pool.is_broken() || pool.capacity < pool_workers)
    {
        *finisher = None;
    }
    if finisher.is_none() {
        match FinishPool::new(shared, pool_workers) {
            Ok(pool) => *finisher = Some(pool),
            Err(err) => {
                task.discard(&shared.root);
                return Err(err);
            }
        }
    }
    job.submitted_to_finisher = true;
    let pool = finisher.as_mut().expect("the finish pool exists");
    pool.submit(
        shared,
        &mut job.installed,
        &mut job.newly_pinned,
        &mut job.written_bytes,
        pool_workers,
        task,
    )
}

fn submit_finished_writer(
    shared: &Arc<Shared>,
    job: &mut Current,
    finisher: &mut Option<FinishPool>,
    pool_workers: usize,
    index: usize,
    writer: disk_store::ObjectWriter,
) -> Result<(), String> {
    if pool_workers > 1 {
        submit_finish_task(
            shared,
            job,
            finisher,
            pool_workers,
            FinishTask::Writer { index, writer },
        )
    } else {
        #[cfg(unix)]
        let (dep, wrote_new, stamp) = writer
            .finish_batched_status_stamped(&shared.root)
            .map_err(|e| e.to_string())?;
        #[cfg(not(unix))]
        let (dep, wrote_new) = writer
            .finish_batched_status(&shared.root)
            .map_err(|e| e.to_string())?;
        record_installed(
            shared,
            &mut job.installed,
            &mut job.newly_pinned,
            &mut job.written_bytes,
            index,
            (dep, wrote_new),
            #[cfg(unix)]
            stamp,
        );
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
fn submit_hash_first_object(
    shared: &Arc<Shared>,
    job: &mut Current,
    finisher: &mut Option<FinishPool>,
    verify_pool: &mut Option<disk_store::WriteVerifyPool>,
    verify_pool_failed: &mut bool,
    pool_workers: usize,
    index: usize,
    buf: &Arc<Vec<u8>>,
    range: std::ops::Range<usize>,
    size: u64,
    recycle_gen: u64,
) -> Result<(), String> {
    // Dispatch hash + live dedup + conditional write across `FinishPool` on multi-object saves so
    // duplicate and cold striped saves scale past the single-core SHA-256 ceiling.
    if pool_workers > 1 {
        return submit_finish_task(
            shared,
            job,
            finisher,
            pool_workers,
            FinishTask::HashDedupOrWrite {
                index,
                buf: Arc::clone(buf),
                range,
                size,
                recycle_gen,
            },
        );
    }
    let (sha, crc) = compute_object_digest(buf, range.clone(), verify_pool, verify_pool_failed);
    if let Some(dep) = try_dedup_verified_live(shared, sha, crc, size) {
        job.newly_pinned.push(dep.id);
        job.installed[index] = Some(dep);
        return Ok(());
    }
    let mut writer = shared.root.begin_object().map_err(|e| e.to_string())?;
    if let Err(err) = writer.write_whole_prehashed(&buf[range], sha, crc) {
        shared.root.discard_object(writer);
        return Err(err.to_string());
    }
    submit_finished_writer(shared, job, finisher, pool_workers, index, writer)
}

struct Current {
    id: u64,
    spec: WriteSpec,
    need: u64,
    namespace: [u8; 32],
    identity: Identity,
    installed: Vec<Option<disk_store::Dependency>>,
    next_obj: usize,
    /// Pre-existing dependencies pinned by `begin_write`.
    reused_pinned: Vec<H64>,
    /// Newly written (or hash-deduped) dependencies pinned during `feed`.
    newly_pinned: Vec<H64>,
    /// Physical object bytes newly written or fixed on disk by this save.
    written_bytes: u64,
    writer: Option<disk_store::ObjectWriter>,
    /// RAM staging buffer for straddling objects `<= HASH_FIRST_DEDUP_MAX_BYTES`.
    pending_obj_buf: Vec<u8>,
    written_in_object: u64,
    submitted_to_finisher: bool,
    began: Instant,
    reservation: Option<DiskWriteReservation>,
}

fn sweep_aborted(
    shared: &Arc<Shared>,
    current: &mut Option<Current>,
    pending_commits: &mut Vec<Current>,
    finisher: &mut Option<FinishPool>,
) {
    let mut aborted_jobs = Vec::new();
    {
        let mut state = shared.lock();
        if state.aborted.is_empty() {
            return;
        }
        if current
            .as_ref()
            .is_some_and(|job| state.aborted.remove(&job.id))
            && let Some(old) = current.take()
        {
            aborted_jobs.push(old);
        }
        let mut i = 0;
        while i < pending_commits.len() {
            if state.aborted.remove(&pending_commits[i].id) {
                aborted_jobs.push(pending_commits.remove(i));
            } else {
                i += 1;
            }
        }
    }
    for old in aborted_jobs {
        release(shared, old, finisher);
    }
}

fn abort_job_by_id(
    shared: &Arc<Shared>,
    id: u64,
    current: &mut Option<Current>,
    pending_commits: &mut Vec<Current>,
    finisher: &mut Option<FinishPool>,
) {
    if current.as_ref().is_some_and(|c| c.id == id)
        && let Some(old) = current.take()
    {
        release(shared, old, finisher);
    }
    if let Some(pos) = pending_commits.iter().position(|c| c.id == id) {
        let old = pending_commits.remove(pos);
        release(shared, old, finisher);
    }
}

enum RecvStep {
    Cmd(Command),
    Retry,
    Stop,
}

#[derive(Default)]
struct WriterCtx {
    current: Option<Current>,
    pending_commits: Vec<Current>,
    finisher: Option<FinishPool>,
    verify_pool: Option<disk_store::WriteVerifyPool>,
    verify_pool_failed: bool,
}

impl WriterCtx {
    fn poll_awaiting_finisher(&mut self, shared: &Arc<Shared>, events: &Sender<WriteEvent>) {
        sweep_aborted(
            shared,
            &mut self.current,
            &mut self.pending_commits,
            &mut self.finisher,
        );
        if let Some(job) = self.current.as_mut()
            && job.submitted_to_finisher
            && let Some(pool) = self.finisher.as_mut()
            && let Err(reason) = pool.poll_ready(
                &mut job.installed,
                &mut job.newly_pinned,
                &mut job.written_bytes,
            )
        {
            let job = self.current.take().expect("current job exists");
            // An idle writer must have queued every report before the tier polls.
            let _ = events.send(WriteEvent::Failed { id: job.id, reason });
            release(shared, job, &mut self.finisher);
        }
    }

    fn next_command(
        &mut self,
        shared: &Arc<Shared>,
        commands: &Receiver<Command>,
        events: &Sender<WriteEvent>,
    ) -> RecvStep {
        if !self.pending_commits.is_empty() {
            return match commands.try_recv() {
                Ok(cmd) => RecvStep::Cmd(cmd),
                Err(mpsc::TryRecvError::Empty) => {
                    flush_pending_commits(
                        shared,
                        events,
                        &mut self.pending_commits,
                        &mut self.finisher,
                    );
                    RecvStep::Retry
                }
                Err(mpsc::TryRecvError::Disconnected) => {
                    flush_pending_commits(
                        shared,
                        events,
                        &mut self.pending_commits,
                        &mut self.finisher,
                    );
                    RecvStep::Stop
                }
            };
        }
        let awaiting_finisher = self
            .current
            .as_ref()
            .is_some_and(|j| j.submitted_to_finisher)
            && self.finisher.as_ref().is_some_and(|p| p.in_flight > 0);
        if awaiting_finisher {
            return match commands.recv_timeout(Duration::from_millis(5)) {
                Ok(cmd) => RecvStep::Cmd(cmd),
                Err(mpsc::RecvTimeoutError::Timeout) => {
                    self.poll_awaiting_finisher(shared, events);
                    RecvStep::Retry
                }
                Err(mpsc::RecvTimeoutError::Disconnected) => RecvStep::Stop,
            };
        }
        commands.recv().map_or(RecvStep::Stop, RecvStep::Cmd)
    }

    fn feed_job(
        &mut self,
        shared: &Arc<Shared>,
        events: &Sender<WriteEvent>,
        mut job: Current,
        chunk: Option<(&Arc<Vec<u8>>, usize, u64)>,
    ) {
        let id = job.id;
        match feed(
            shared,
            &mut job,
            chunk,
            &mut self.finisher,
            &mut self.verify_pool,
            &mut self.verify_pool_failed,
        ) {
            Ok(false) => self.current = Some(job),
            Ok(true) => self.pending_commits.push(job),
            Err(reason) => {
                let _ = events.send(WriteEvent::Failed { id, reason });
                release(shared, job, &mut self.finisher);
            }
        }
    }

    fn drain_on_exit(&mut self, shared: &Arc<Shared>, events: &Sender<WriteEvent>) {
        if !self.pending_commits.is_empty() {
            flush_pending_commits(
                shared,
                events,
                &mut self.pending_commits,
                &mut self.finisher,
            );
        }
        if let Some(old) = self.current.take() {
            release(shared, old, &mut self.finisher);
        }
    }
}

fn writer_loop(shared: &Arc<Shared>, commands: &Receiver<Command>, events: &Sender<WriteEvent>) {
    let mut ctx = WriterCtx::default();
    loop {
        if ctx.pending_commits.len() >= GROUP_COMMIT_MAX_ENTRIES {
            flush_pending_commits(shared, events, &mut ctx.pending_commits, &mut ctx.finisher);
        }
        let command = match ctx.next_command(shared, commands, events) {
            RecvStep::Cmd(cmd) => cmd,
            RecvStep::Retry => continue,
            RecvStep::Stop => break,
        };
        // A cancel recorded in the shared state takes effect before the next command, even when
        // its own command found the queue full.
        sweep_aborted(
            shared,
            &mut ctx.current,
            &mut ctx.pending_commits,
            &mut ctx.finisher,
        );
        match command {
            Command::Stop => {
                flush_pending_commits(shared, events, &mut ctx.pending_commits, &mut ctx.finisher);
                break;
            }
            Command::Begin {
                id,
                spec,
                need,
                namespace,
                identity,
                reused_pinned,
                reservation,
            } => {
                if let Some(old) = ctx.current.take() {
                    release(shared, old, &mut ctx.finisher);
                }
                let object_count = spec.object_bytes.len();
                let job = Current {
                    id,
                    spec: *spec,
                    need,
                    namespace,
                    identity: *identity,
                    installed: vec![None; object_count],
                    next_obj: 0,
                    reused_pinned,
                    newly_pinned: Vec::new(),
                    written_bytes: 0,
                    writer: None,
                    pending_obj_buf: Vec::new(),
                    written_in_object: 0,
                    submitted_to_finisher: false,
                    began: Instant::now(),
                    reservation,
                };
                ctx.feed_job(shared, events, job, None);
            }
            Command::Abort { id } => {
                abort_job_by_id(
                    shared,
                    id,
                    &mut ctx.current,
                    &mut ctx.pending_commits,
                    &mut ctx.finisher,
                );
            }
            Command::Data {
                id,
                bytes,
                len,
                recycle_gen,
            } => {
                let Some(job) = ctx.current.take_if(|job| job.id == id) else {
                    recycle_write_buf(&shared.write_recycle, recycle_gen, bytes);
                    continue;
                };
                let bytes = Arc::new(bytes);
                ctx.feed_job(shared, events, job, Some((&bytes, len, recycle_gen)));
                recycle_write_arc(&shared.write_recycle, recycle_gen, bytes);
            }
        }
    }
    ctx.drain_on_exit(shared, events);
}

/// Drops any open staging file, drains in-flight object finishes so every completed install is
/// accounted and unpinned, reconciles durable + unreclaimed bytes, and releases reservation credit.
fn release(shared: &Shared, mut job: Current, finisher: &mut Option<FinishPool>) {
    if let Some(writer) = job.writer.take() {
        shared.root.discard_object(writer);
    }
    if job.submitted_to_finisher {
        job.submitted_to_finisher = false;
        let drop_pool = if let Some(pool) = finisher.as_mut() {
            let _ = pool.drain_wave(
                &mut job.installed,
                &mut job.newly_pinned,
                &mut job.written_bytes,
            );
            pool.is_broken()
        } else {
            false
        };
        if drop_pool {
            *finisher = None;
        }
    }
    let mut state = shared.lock();
    state.aborted.remove(&job.id);
    state.reserved = state.reserved.saturating_sub(job.need);
    let release_ids: Vec<H64> = job
        .reused_pinned
        .iter()
        .chain(&job.newly_pinned)
        .copied()
        .collect();
    shared.release_pinned_objects(&mut state, &release_ids);
    shared.drain_deferred_corrupt_purges(&mut state);
    state.staging_unreclaimed_bytes = shared.root.unreclaimed_staging_bytes();
    let new_used = state.used();
    let new_ev = state.evicted;
    let prev_used = state.tracked_committed_bytes;
    let prev_ev = state.tracked_evictions;
    state.tracked_committed_bytes = new_used;
    state.tracked_evictions = new_ev;
    if let Some(res) = job.reservation.take() {
        res.commit_reconciled(prev_used, new_used, prev_ev, new_ev);
    } else {
        shared.sync_budget_usage(&mut state);
    }
}

/// Appends `bytes` across object boundaries, skipping pre-verified reused `PageChunk` dependencies.
/// Returns `Ok(true)` after all objects finish and link under `objects/`.
fn feed(
    shared: &Arc<Shared>,
    job: &mut Current,
    data: Option<(&Arc<Vec<u8>>, usize, u64)>,
    finisher: &mut Option<FinishPool>,
    verify_pool: &mut Option<disk_store::WriteVerifyPool>,
    verify_pool_failed: &mut bool,
) -> Result<bool, String> {
    let advance_reused = |job: &mut Current| {
        while let Some(Some(dep)) = job.spec.reused_objects.get(job.next_obj) {
            job.installed[job.next_obj] = Some(dep.clone());
            job.next_obj += 1;
        }
    };
    advance_reused(job);
    let pool_workers = finish_worker_count_for(
        &job.spec.object_bytes,
        &job.spec.reused_objects,
        shared.finish_max_workers,
    );
    let (bytes, total_len, recycle_gen) = data.map_or((None, 0, 0), |(b, len, epoch)| {
        (Some(b), len.min(b.len()), epoch)
    });
    let mut offset = 0usize;
    while offset < total_len {
        let buf = bytes.expect("non-empty bytes buffer exists");
        let index = job.next_obj;
        let Some(&size) = job.spec.object_bytes.get(index) else {
            return Err("more bytes than the entry holds".into());
        };
        let take = usize::try_from(size - job.written_in_object)
            .unwrap_or(usize::MAX)
            .min(total_len - offset);
        // Hash objects <= 16 MiB in RAM before opening a staging file so live verified duplicates
        // perform zero disk writes, zero readback verification, and zero staging create/unlink.
        if job.writer.is_none() && size <= HASH_FIRST_DEDUP_MAX_BYTES {
            let single_chunk = job.pending_obj_buf.is_empty()
                && job.written_in_object == 0
                && (take as u64) == size;
            if single_chunk {
                submit_hash_first_object(
                    shared,
                    job,
                    finisher,
                    verify_pool,
                    verify_pool_failed,
                    pool_workers,
                    index,
                    buf,
                    offset..offset + take,
                    size,
                    recycle_gen,
                )?;
                job.next_obj += 1;
                offset += take;
                advance_reused(job);
                continue;
            }
            let reserved = if job.pending_obj_buf.is_empty() {
                usize::try_from(size)
                    .ok()
                    .and_then(|cap| job.pending_obj_buf.try_reserve_exact(cap).ok())
                    .is_some()
            } else {
                true
            };
            if reserved {
                job.pending_obj_buf
                    .extend_from_slice(&buf[offset..offset + take]);
                job.written_in_object += take as u64;
                offset += take;
                if job.written_in_object == size {
                    let obj_arc = Arc::new(std::mem::take(&mut job.pending_obj_buf));
                    let obj_len = obj_arc.len();
                    job.written_in_object = 0;
                    submit_hash_first_object(
                        shared,
                        job,
                        finisher,
                        verify_pool,
                        verify_pool_failed,
                        pool_workers,
                        index,
                        &obj_arc,
                        0..obj_len,
                        size,
                        0,
                    )?;
                    job.next_obj += 1;
                    advance_reused(job);
                }
                continue;
            }
        }
        if job.writer.is_none() {
            job.writer = Some(shared.root.begin_object().map_err(|e| e.to_string())?);
            job.written_in_object = 0;
        }
        ensure_verify_pool(verify_pool, verify_pool_failed, take);
        let writer = job.writer.as_mut().expect("the object writer exists");
        let write_res = writer.write_arc(buf, offset..offset + take, verify_pool.as_mut());
        if verify_pool
            .as_ref()
            .is_some_and(disk_store::WriteVerifyPool::is_failed)
        {
            *verify_pool = None;
            *verify_pool_failed = true;
        }
        write_res.map_err(|e| e.to_string())?;
        job.written_in_object += take as u64;
        offset += take;
        if job.written_in_object == size {
            let writer = job.writer.take().expect("the object writer exists");
            job.next_obj += 1;
            submit_finished_writer(shared, job, finisher, pool_workers, index, writer)?;
            advance_reused(job);
        }
    }
    if job.next_obj < job.spec.object_bytes.len() {
        return Ok(false);
    }
    if job.submitted_to_finisher {
        job.submitted_to_finisher = false;
        let res = if let Some(pool) = finisher.as_mut() {
            let res = pool.drain_wave(
                &mut job.installed,
                &mut job.newly_pinned,
                &mut job.written_bytes,
            );
            if pool.is_broken() {
                *finisher = None;
            }
            res
        } else {
            Err("the finish pool is closed".into())
        };
        res?;
    }
    Ok(true)
}

/// Group-commits every completed save in `pending_commits` with one `objects/` barrier and one
/// `entries/` + `staging/` directory sync pair.
fn flush_pending_commits(
    shared: &Arc<Shared>,
    events: &Sender<WriteEvent>,
    pending_commits: &mut Vec<Current>,
    finisher: &mut Option<FinishPool>,
) {
    let mut batch: Vec<Current> = {
        let mut state = shared.lock();
        let mut keep = Vec::with_capacity(pending_commits.len());
        let mut dropped = Vec::new();
        for job in pending_commits.drain(..) {
            if state.aborted.remove(&job.id) {
                dropped.push(job);
            } else {
                keep.push(job);
            }
        }
        drop(state);
        for old in dropped {
            release(shared, old, finisher);
        }
        keep
    };
    if batch.is_empty() {
        return;
    }
    let need_objects_sync = shared.lock().objects_dirty;
    if need_objects_sync {
        if let Err(err) = shared.root.sync_objects() {
            let reason = err.to_string();
            for job in batch {
                let _ = events.send(WriteEvent::Failed {
                    id: job.id,
                    reason: reason.clone(),
                });
                release(shared, job, finisher);
            }
            return;
        }
        shared.lock().objects_dirty = false;
    }
    let mut staged: Vec<(Current, Manifest, H64, u64)> = Vec::with_capacity(batch.len());
    let mut published: Vec<(H64, u64)> = Vec::with_capacity(batch.len());
    for job in batch.drain(..) {
        let manifest = match build_manifest(shared, &job) {
            Ok(manifest) => manifest,
            Err(reason) => {
                let _ = events.send(WriteEvent::Failed { id: job.id, reason });
                release(shared, job, finisher);
                continue;
            }
        };
        match shared.root.stage_and_rename_deferred(&manifest) {
            Ok((sha, manifest_bytes)) => {
                published.push((sha, manifest_bytes));
                staged.push((job, manifest, sha, manifest_bytes));
            }
            Err(err) => {
                let _ = events.send(WriteEvent::Failed {
                    id: job.id,
                    reason: err.to_string(),
                });
                release(shared, job, finisher);
            }
        }
    }
    if staged.is_empty() {
        return;
    }
    if let Err(err) = shared.root.sync_published_manifests(&published) {
        let reason = err.to_string();
        for (job, _, _, _) in staged {
            let _ = events.send(WriteEvent::Failed {
                id: job.id,
                reason: reason.clone(),
            });
            release(shared, job, finisher);
        }
        return;
    }
    for (job, manifest, sha, manifest_bytes) in staged {
        commit_published_job(shared, events, job, manifest, sha, manifest_bytes, finisher);
    }
}

fn commit_published_job(
    shared: &Arc<Shared>,
    events: &Sender<WriteEvent>,
    mut job: Current,
    manifest: Manifest,
    sha: H64,
    manifest_bytes: u64,
    finisher: &mut Option<FinishPool>,
) {
    let objects: Vec<(H64, u64)> = manifest
        .dependencies
        .iter()
        .map(|dep| (dep.id, dep.file_bytes))
        .collect();
    let bytes_total = manifest_bytes + objects.iter().map(|(_, size)| size).sum::<u64>();
    let mut state = shared.lock();
    let stamp = state.tick();
    // A tip that extends an older tip of the same load replaces it, as a restored tip is
    // replaced in memory: the next turn of that conversation reads the longer one.
    let published_ids: Vec<[u8; 32]> = objects.iter().map(|(id, _)| id.0).collect();
    if job.spec.capture == Capture::Tip {
        let stale_shas: HashSet<[u8; 32]> = job
            .spec
            .tokens
            .len()
            .checked_sub(1)
            .and_then(|max_len| {
                state.prefix_index.get(&job.namespace).map(|trie| {
                    trie.collect_prefixes_descending(&job.spec.tokens, max_len)
                        .into_iter()
                        .filter_map(|(_, &(rec_sha, capture))| {
                            (capture == Capture::Tip
                                && !Shared::is_reader_fenced(&state, &rec_sha.0))
                            .then_some(rec_sha.0)
                        })
                        .collect()
                })
            })
            .unwrap_or_default();
        let stale = state.indices_for_shas(&stale_shas, |record| {
            record.namespace == job.namespace && record.capture == Capture::Tip
        });
        // Records are indexed before removal shifts them: remove from the back.
        state.push_record(Record {
            sha,
            namespace: job.namespace,
            tokens: job.spec.tokens.clone().into(),
            capture: job.spec.capture,
            objects,
            manifest_bytes,
            last_use: stamp,
            last_disk_touch: Instant::now(),
        });
        for at in stale.into_iter().rev() {
            shared.remove_record(&mut state, at);
        }
    } else {
        state.push_record(Record {
            sha,
            namespace: job.namespace,
            tokens: job.spec.tokens.clone().into(),
            capture: job.spec.capture,
            objects,
            manifest_bytes,
            last_use: stamp,
            last_disk_touch: Instant::now(),
        });
    }
    state
        .unreclaimed_files
        .remove(&(UnreclaimedKind::Entry, sha.0));
    for id in published_ids {
        state.pinned_retained.remove(&id);
        state
            .unreclaimed_files
            .remove(&(UnreclaimedKind::Object, id));
    }
    state.staging_unreclaimed_bytes = shared.root.unreclaimed_staging_bytes();
    let new_used = state.used();
    let new_ev = state.evicted;
    let prev_used = state.tracked_committed_bytes;
    let prev_ev = state.tracked_evictions;
    state.tracked_committed_bytes = new_used;
    state.tracked_evictions = new_ev;
    if let Some(res) = job.reservation.take() {
        res.commit_reconciled(prev_used, new_used, prev_ev, new_ev);
    } else {
        shared.sync_budget_usage(&mut state);
    }
    drop(state);
    let _ = events.send(WriteEvent::Done {
        id: job.id,
        positions: job.spec.positions(),
        bytes: bytes_total,
        written_bytes: job.written_bytes + manifest_bytes,
        ms: job.began.elapsed().as_secs_f64() * 1000.0,
    });
    release(shared, job, finisher);
}

fn build_manifest(shared: &Shared, job: &Current) -> Result<Manifest, String> {
    let spec = &job.spec;
    let p = spec.positions();
    let q = p + 1;
    let pending_token = *spec.tokens.last().ok_or("an entry without tokens")?;
    let unix_ms = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| u64::try_from(d.as_millis()).unwrap_or(0));
    let mut seen_deps = HashSet::new();
    let mut dependencies = Vec::with_capacity(job.installed.len());
    for dep in &job.installed {
        let dep = dep.as_ref().ok_or("missing installed object")?;
        if seen_deps.insert(dep.id) {
            dependencies.push(dep.clone());
        }
    }
    let mut manifest = Manifest {
        format: "fifi-kv-v3".to_owned(),
        format_version: 1,
        entry_id: disk_store::fresh_entry_id(),
        engine_id: billing_engine(),
        credential_scope: shared.root.credential_scope(),
        namespace: H64::from_digest(job.namespace),
        identity: job.identity.clone(),
        created_unix_ms: unix_ms,
        p,
        q,
        pending_token,
        tokens: spec.tokens.clone(),
        block_size: BLOCK_ROWS,
        block_hashes: Vec::new(),
        provenance: Provenance {
            capture_kind: spec.capture.name().to_owned(),
            numeric_recipe_digest: job.identity.numeric_recipe_digest,
            actual_fed_cuts: vec![p],
            save_lattice: SaveLattice {
                origin_q: q,
                stride_q: BLOCK_ROWS,
                selected_q: vec![q],
                skipped_q: Vec::new(),
            },
        },
        dependencies,
        page_versions: Vec::new(),
        fixed_state: Vec::new(),
    };
    for block in 0..q.div_ceil(BLOCK_ROWS) as usize {
        let hash = manifest.block_hash(block);
        manifest.block_hashes.push(H64::from_digest(hash));
    }
    let has_page_chunks = spec
        .object_roles
        .iter()
        .any(|role| matches!(role, ObjectRole::PageChunk { .. }));
    let mut fixed = 0u32;
    let mut pages = 0u32;
    for (dep, role) in job.installed.iter().zip(&spec.object_roles) {
        let dep = dep.as_ref().ok_or("missing installed object")?;
        match *role {
            ObjectRole::FixedState { kind } => {
                manifest.fixed_state.push(FixedState {
                    layer: fixed,
                    kind: kind.to_owned(),
                    dep: dep.id,
                    byte_offset: 0,
                    byte_length: dep.file_bytes,
                    at_p: p,
                    schema: job.identity.snapshot_schema.clone(),
                });
                fixed += 1;
            }
            ObjectRole::Pages => {
                let page_layer = if has_page_chunks {
                    WHOLE_LAYER_PAGE_FLAG | pages
                } else {
                    pages
                };
                manifest.page_versions.push(PageVersion {
                    layer: page_layer,
                    dep: dep.id,
                    byte_offset: 0,
                    byte_length: dep.file_bytes,
                    first_pos: 0,
                    valid_rows: p,
                    page_rows: BLOCK_ROWS,
                    tail_rows: u32::try_from(1 + (p - 1) % BLOCK_ROWS)
                        .map_err(|_| "tail rows".to_owned())?,
                    version: disk_store::fresh_entry_id(),
                    ring_origin: RingOrigin::Null(()),
                });
                pages += 1;
            }
            ObjectRole::PageChunk {
                layer,
                first_pos,
                valid_rows,
            } => {
                let end = first_pos
                    .checked_add(valid_rows)
                    .ok_or_else(|| "page chunk range overflows".to_owned())?;
                if valid_rows == 0
                    || end > p
                    || !first_pos.is_multiple_of(BLOCK_ROWS)
                    || (end < p && !valid_rows.is_multiple_of(BLOCK_ROWS))
                {
                    return Err("invalid page chunk bounds".to_owned());
                }
                manifest.page_versions.push(PageVersion {
                    layer,
                    dep: dep.id,
                    byte_offset: 0,
                    byte_length: dep.file_bytes,
                    first_pos,
                    valid_rows,
                    page_rows: BLOCK_ROWS,
                    tail_rows: u32::try_from(1 + (valid_rows - 1) % BLOCK_ROWS)
                        .map_err(|_| "tail rows".to_owned())?,
                    version: disk_store::fresh_entry_id(),
                    ring_origin: RingOrigin::Null(()),
                });
            }
        }
    }
    Ok(manifest)
}

/// What a purge removed.
#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct PurgeReport {
    pub(crate) entries: usize,
    pub(crate) bytes: u64,
    /// Honeycomb slab files removed from the derived `honeycomb-park` subdirectory.
    pub(crate) honeycomb_slabs: usize,
    /// Bytes in those Honeycomb slab files.
    pub(crate) honeycomb_bytes: u64,
    /// Per-file removal failures that did not abort the purge. The purge is preflight-verified
    /// but not atomic across directories. These names say exactly what remains.
    pub(crate) errors: Vec<String>,
    /// Ledgered slabs the purge left alone on purpose, one line each with its path. A retry keeps
    /// such a slab as a record, and the orphan sweep removes the free slab. These are not failures:
    /// the purge command prints them and exits as it would without them.
    pub(crate) kept: Vec<String>,
}

/// Empties a cache directory. It refuses a directory that holds anything besides the cache's own
/// files (no `CACHE.json` and not empty) and one another process holds open.
pub(crate) fn purge(dir: &Path) -> Result<PurgeReport, String> {
    if !dir.exists() {
        return Ok(PurgeReport::default());
    }
    crate::storage_guard::require_local(dir, "the KV cache directory").map_err(|e| e.describe())?;
    let marker = dir.join(MARKER_FILE);
    let empty = std::fs::read_dir(dir)
        .map_err(|e| io_err("reading the cache directory", e))?
        .next()
        .is_none();
    if !marker.exists() && !dir.join(LOCK_FILE).exists() && !empty {
        return Err(format!(
            "{} holds no {MARKER_FILE}: it is not a cache directory and is left alone",
            dir.display()
        ));
    }
    let _lock = lock_dir(dir)?;
    // Validate the derived Honeycomb directory and take its sweep lock before any removal, so a
    // foreign file or a live slab owner refuses the whole purge and leaves the KV entries intact.
    #[cfg(unix)]
    let mut honeycomb = inspect_honeycomb_park(dir)?;
    let mut report = PurgeReport::default();
    for name in ["entries", "objects", "staging"] {
        let sub = dir.join(name);
        let Ok(listing) = std::fs::read_dir(&sub) else {
            continue;
        };
        for item in listing.flatten() {
            if let Ok(meta) = item.metadata()
                && meta.is_file()
            {
                report.bytes += meta.len();
                if name == "entries" {
                    report.entries += 1;
                }
            }
        }
        if let Err(e) = std::fs::remove_dir_all(&sub) {
            return Err(format!(
                "removing a cache directory: {e}; already removed {} entries and {} B",
                report.entries, report.bytes
            ));
        }
    }
    #[cfg(unix)]
    let park_path = dir.join(HONEYCOMB_PARK_SUBDIR);
    #[cfg(unix)]
    let mut park_holds_payload = false;
    #[cfg(unix)]
    if let Some(park) = honeycomb.take() {
        let HoneycombPurge { sweep, slabs, kept } = park;
        report.kept.extend(kept.into_iter().map(|path| {
            format!(
                "{} is ledgered with another identity; it is left alone",
                path.display()
            )
        }));
        for (path, file, bytes, identity) in slabs {
            // Keep the exclusive slab flock alive through both unlink and ledger clear so a
            // concurrent opener cannot race onto the path before the entry and obligation settle.
            match remove_honeycomb_slab(&path, identity, bytes, &park_path) {
                Ok(()) => {
                    report.honeycomb_slabs += 1;
                    report.honeycomb_bytes += bytes;
                    if let Err(record) =
                        crate::family::step::dormant_stage::clear_unlink_obligation_locked(
                            &park_path, &path, identity,
                        )
                    {
                        report.errors.push(format!(
                            "clearing unlink obligation for {}: {}",
                            path.display(),
                            record.describe()
                        ));
                    }
                }
                Err(error) => report.errors.push(error),
            }
            drop(file);
        }
        if let Err(record) =
            crate::family::step::dormant_stage::prune_missing_unlink_obligations_locked(
                &park_path,
                &[HONEYCOMB_SLAB_PREFIX],
            )
        {
            report.errors.push(format!(
                "pruning missing unlink obligations in {}: {}",
                park_path.display(),
                record.describe()
            ));
        }
        // Keep the sweep-lock inode and the directory: they remain the authoritative
        // synchronization point for a concurrent slab opener. Removing the lock file while
        // holding it would let a new process create a different lock and race the deletion.
        // The park directory and its sweep lock survive every purge. Preserve the root cache
        // identifiers whenever the park exists so a repeated purge is admitted and returns an
        // empty report instead of refusing a directory that still holds the lock.
        park_holds_payload = park_path.exists();
        drop(sweep);
    }
    if park_holds_payload {
        // Slabs survived this purge. Keep the cache marker and the root lock so a second purge
        // can take the root lock and retry after the operator restores permissions.
        return Ok(report);
    }
    if marker.exists() {
        std::fs::remove_file(&marker).map_err(|e| io_err("removing the cache marker", e))?;
    }
    // The lock is released when `_lock` drops; the file goes first, so the directory is empty.
    let _ = std::fs::remove_file(dir.join(PROBE_CACHE_FILE));
    let _ = std::fs::remove_file(dir.join(LOCK_FILE));
    Ok(report)
}

/// Removes one locked Honeycomb slab only for a path still naming the preflight identity. On a
/// mismatch or removal failure it publishes the preflight identity in the ledger so the next purge
/// vetoes a replacement.
#[cfg(unix)]
fn remove_honeycomb_slab(
    path: &Path,
    identity: (u64, u64),
    bytes: u64,
    park_path: &Path,
) -> Result<(), String> {
    use std::os::unix::fs::MetadataExt;

    let identity_ok = std::fs::symlink_metadata(path)
        .map(|meta| (meta.dev(), meta.ino()) == identity)
        .unwrap_or(false);
    let removal = if identity_ok {
        std::fs::remove_file(path)
    } else {
        Err(std::io::Error::other("slab identity changed during purge"))
    };
    if let Err(e) = removal {
        let mut error = format!("removing {}: {e}", path.display());
        // Publish the preflight identity even when the path now names a replacement.
        if let Err(record) = crate::family::step::dormant_stage::record_unlink_obligation_locked(
            park_path, path, bytes, identity,
        ) {
            error.push_str(&format!(
                "; recording the unlink obligation: {}",
                record.describe()
            ));
        }
        return Err(error);
    }
    Ok(())
}

/// A verified Honeycomb slab directory held for purge. The sweep-lock file stays in place: it is
/// the authoritative synchronization mechanism for concurrent openers.
#[cfg(unix)]
struct HoneycombPurge {
    sweep: std::fs::File,
    slabs: Vec<(PathBuf, std::fs::File, u64, (u64, u64))>,
    /// The paths of the ledgered slabs the purge left alone.
    kept: Vec<PathBuf>,
}

/// Verifies the derived `honeycomb-park` directory and takes an exclusive `flock` on every slab it
/// hands back. A foreign entry, a symlink, or a slab held by a live process refuses the purge
/// before touching the KV entries. A slab whose ledger entry does not name its backing is left
/// alone and reported. The sweep lock and slab handles stay open while the caller removes the slab
/// files. A concurrent opener thus cannot create or reclaim a slab in between.
#[cfg(unix)]
fn inspect_honeycomb_park(dir: &Path) -> Result<Option<HoneycombPurge>, String> {
    use std::os::unix::fs::{MetadataExt, OpenOptionsExt};

    let park = dir.join(HONEYCOMB_PARK_SUBDIR);
    let meta = match std::fs::symlink_metadata(&park) {
        Ok(meta) => meta,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(io_err("inspecting the Honeycomb cache directory", e)),
    };
    if meta.file_type().is_symlink() {
        return Err(format!("{} is a symlink and is left alone", park.display()));
    }
    if !meta.is_dir() {
        return Err(format!(
            "{} is not a directory and is left alone",
            park.display()
        ));
    }
    let sweep = crate::family::step::dormant_stage::acquire_dir_sweep_lock(
        &park,
        "the Honeycomb cache directory",
    )
    .map_err(|e| e.describe())?;
    crate::family::step::dormant_stage::validate_unlink_ledger(&park).map_err(|e| e.describe())?;
    let uid = rustix::process::geteuid().as_raw();
    let mut slabs = Vec::new();
    let mut kept = Vec::new();
    for entry in
        std::fs::read_dir(&park).map_err(|e| io_err("reading the Honeycomb cache directory", e))?
    {
        let entry = entry.map_err(|e| io_err("reading the Honeycomb cache directory", e))?;
        let name = entry.file_name();
        let Some(name) = name.to_str() else {
            return Err(format!(
                "{} holds a non-UTF-8 entry and is left alone",
                park.display()
            ));
        };
        if name == SLAB_SWEEP_LOCK_FILE || name == SLAB_UNLINK_LEDGER_FILE {
            continue;
        }
        if !(name.starts_with(HONEYCOMB_SLAB_PREFIX) && name.ends_with(".slab")) {
            return Err(format!(
                "{} holds {name}, which is not a Honeycomb slab; it is left alone",
                park.display()
            ));
        }
        let path = entry.path();
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .custom_flags(
                (rustix::fs::OFlags::NOFOLLOW | rustix::fs::OFlags::NONBLOCK).bits() as i32,
            )
            .open(&path)
            .map_err(|e| io_err("opening a Honeycomb slab for purge", e))?;
        let meta = file
            .metadata()
            .map_err(|e| io_err("inspecting a Honeycomb slab", e))?;
        if !meta.is_file() || meta.uid() != uid {
            return Err(format!(
                "{} is not an owned regular slab file; it is left alone",
                path.display()
            ));
        }
        let identity = (meta.dev(), meta.ino());
        // A ledger entry names the backing that may be purged. An entry for another backing, or
        // for none: `(0, 0)` is what `record_unlink_obligation` writes when the path had no
        // identity. Both leave the slab in place: the retry keeps it as a record, and the orphan
        // sweep removes it when it is free. The report names it, so a purge that keeps a slab is
        // never silent (#661).
        if let Some(recorded) =
            crate::family::step::dormant_stage::unlink_obligation_identity(&park, &path)
                .map_err(|e| e.describe())?
            && recorded != identity
        {
            kept.push(path);
            continue;
        }
        match rustix::fs::flock(&file, rustix::fs::FlockOperation::NonBlockingLockExclusive) {
            Ok(()) => slabs.push((path, file, meta.len(), identity)),
            Err(_) => {
                return Err(format!(
                    "{} is held by a live process; the purge is refused",
                    path.display()
                ));
            }
        }
    }
    Ok(Some(HoneycombPurge { sweep, slabs, kept }))
}

/// The settings of the tier as the operator wrote them, before the host is probed.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Wanted {
    /// The directory, or `None` for the default location.
    pub(crate) dir: Option<PathBuf>,
    /// The quota in bytes, or `None` for the share of the free space.
    pub(crate) quota_bytes: Option<u64>,
}

/// A resolved directory and quota.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Resolved {
    pub(crate) dir: PathBuf,
    pub(crate) quota_bytes: u64,
    /// The operator's bound on the bytes of snapshots held by the host store
    /// (`FIFI_KV_CACHE_HOST_BYTES`). Without it, the family's planner or the machine's memory sets
    /// the bound.
    pub(crate) host_bytes: Option<u64>,
}

/// Tier identity under [`SharedDiskBudget`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum SharedDiskTier {
    KvDisk,
    Honeycomb,
}

/// Logical resource identity protected by an active [`DiskReaderFence`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum SharedDiskResource {
    /// Content/manifest digest inside [`KvDisk`].
    KvObject([u8; 32]),
    /// Content-addressed Honeycomb spill chunk ID.
    HoneycombChunk([u8; 32]),
}

/// Reason a [`SharedDiskBudget::try_reserve_write`] admission test refused credits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DiskReservationErr {
    /// Requested reservation exceeds the tier's or shared budget's configured capacity.
    ExceedsQuota {
        requested_bytes: u64,
        quota_bytes: u64,
    },
    /// Current committed plus in-flight reservations leave insufficient headroom until eviction
    /// or completion releases credits.
    InsufficientHeadroom {
        requested_bytes: u64,
        available_bytes: u64,
    },
}

#[derive(Default, Debug)]
struct TierDiskAccounting {
    quota_bytes: u64,
    /// Active reservations committed through `DiskWriteReservation` and protected from premature
    /// passive reclamation until explicitly released on eviction, removal, or store close.
    committed_reserved_bytes: u64,
    /// Passive or externally synced tier footprint (`>= committed_reserved_bytes`).
    reported_used_bytes: u64,
    /// Uncommitted reservation credits currently held by in-flight writes.
    in_flight_bytes: u64,
    evictions: u64,
    active_readers: u64,
}

impl TierDiskAccounting {
    fn used_bytes(&self) -> u64 {
        self.committed_reserved_bytes.max(self.reported_used_bytes)
    }

    fn total_reserved_or_used(&self) -> u64 {
        self.used_bytes().saturating_add(self.in_flight_bytes)
    }

    fn release_committed(&mut self, bytes: u64) {
        self.committed_reserved_bytes = self.committed_reserved_bytes.saturating_sub(bytes);
        self.reported_used_bytes = self
            .reported_used_bytes
            .saturating_sub(bytes)
            .max(self.committed_reserved_bytes);
    }

    fn reconcile_tracked(
        &mut self,
        prev_used: u64,
        new_used: u64,
        prev_evictions: u64,
        new_evictions: u64,
    ) {
        if new_used >= prev_used {
            self.committed_reserved_bytes = self
                .committed_reserved_bytes
                .saturating_add(new_used - prev_used);
        } else {
            self.committed_reserved_bytes = self
                .committed_reserved_bytes
                .saturating_sub(prev_used - new_used);
        }
        self.reported_used_bytes = self.committed_reserved_bytes;
        if new_evictions > prev_evictions {
            self.evictions = self
                .evictions
                .saturating_add(new_evictions - prev_evictions);
        }
    }
}

#[derive(Debug)]
struct FailedUnlinkCharge {
    path: PathBuf,
    bytes: u64,
    dev: u64,
    ino: u64,
}

/// The physical filesystem and host reserve a [`SharedDiskBudget`] must respect in addition to its
/// logical tier quota. `device` binds the guard to the recorded backing: a remount or a replaced
/// path fails closed instead of admitting against a different filesystem's free space.
#[derive(Debug, Clone)]
struct FilesystemGuard {
    dir: PathBuf,
    reserve_bytes: u64,
    device: u64,
    fsid: u64,
}

impl FilesystemGuard {
    /// Physical bytes still available to this budget, or zero for a missing path, a changed
    /// filesystem identity, or a `statvfs` failure. Both `st_dev` and `statvfs.f_fsid` must match:
    /// a remount can preserve the device number while presenting a different filesystem.
    fn headroom(&self) -> u64 {
        let Ok((device, fsid)) = disk_ledger::filesystem_identity(&self.dir) else {
            return 0;
        };
        if device != self.device || fsid != self.fsid {
            return 0;
        }
        free_bytes(&self.dir)
            .unwrap_or(0)
            .saturating_sub(self.reserve_bytes)
    }
}

#[derive(Default, Debug)]
struct SharedDiskBudgetInner {
    total_quota_bytes: u64,
    kv_disk: TierDiskAccounting,
    honeycomb: TierDiskAccounting,
    active_reader_refs: HashMap<SharedDiskResource, usize>,
    active_reader_bytes: HashMap<SharedDiskResource, u64>,
    kv_root_committed: HashMap<[u8; 32], u64>,
    /// Honeycomb charges retained after a failed unlink, keyed by the backing identity captured at
    /// spill-file open. Admission and snapshot reconcile them. The on-disk ledger never supplies a
    /// byte credit.
    failed_unlinks: Vec<FailedUnlinkCharge>,
    filesystem_guard: Option<FilesystemGuard>,
    ledger: Option<Arc<disk_ledger::DiskLedger>>,
    honeycomb_slabs: HashMap<u64, crate::family::expert_bank::host_tier::SlabPhysicalAccounting>,
}

impl SharedDiskBudgetInner {
    fn tier_mut(&mut self, tier: SharedDiskTier) -> &mut TierDiskAccounting {
        match tier {
            SharedDiskTier::KvDisk => &mut self.kv_disk,
            SharedDiskTier::Honeycomb => &mut self.honeycomb,
        }
    }

    fn combined_used_and_inflight(&self) -> u64 {
        self.kv_disk
            .total_reserved_or_used()
            .saturating_add(self.honeycomb.total_reserved_or_used())
    }

    /// Releases failed-unlink charges whose original backing is observably gone. A reused path
    /// or an unreadable path keeps its charge: only `NotFound` proves the original inode was
    /// removed from the directory.
    #[cfg(unix)]
    fn reconcile_failed_unlinks(&mut self) {
        use std::os::unix::fs::MetadataExt;

        if self.failed_unlinks.is_empty() {
            return;
        }
        let mut kept = Vec::new();
        let mut release = 0u64;
        for charge in self.failed_unlinks.drain(..) {
            match std::fs::symlink_metadata(&charge.path) {
                Ok(meta) if (meta.dev(), meta.ino()) == (charge.dev, charge.ino) => {
                    kept.push(charge);
                }
                // A different inode at the path does not prove the original inode is gone (it
                // may have been renamed), so the charge stays.
                Ok(_) => kept.push(charge),
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                    release = release.saturating_add(charge.bytes);
                }
                Err(_) => kept.push(charge),
            }
        }
        self.failed_unlinks = kept;
        if release > 0 {
            self.honeycomb.release_committed(release);
            if let Some(ledger) = &self.ledger {
                let total_committed = self.combined_committed_bytes();
                Self::with_ledger_locked(ledger, |lock| {
                    ledger.sync_committed_and_clear_failed_deletion_locked(
                        lock,
                        total_committed,
                        release,
                    )
                });
            }
        }
    }

    #[cfg(not(unix))]
    fn reconcile_failed_unlinks(&mut self) {}

    fn combined_committed_bytes(&self) -> u64 {
        self.kv_disk
            .committed_reserved_bytes
            .saturating_add(self.honeycomb.committed_reserved_bytes)
    }

    fn with_ledger_locked(
        ledger: &disk_ledger::DiskLedger,
        op: impl FnOnce(&disk_ledger::DiskLedgerLock<'_>) -> Result<(), EngError>,
    ) {
        match ledger.lock_exclusive() {
            Ok(lock) => {
                if op(&lock).is_err() {
                    ledger.mark_degraded();
                }
            }
            Err(_) => ledger.mark_degraded(),
        }
    }

    fn sync_ledger_committed(&self) {
        if let Some(ledger) = &self.ledger {
            Self::with_ledger_locked(ledger, |lock| {
                ledger.sync_committed_locked(lock, self.combined_committed_bytes())
            });
        }
    }
}

/// RAII reservation guard for an in-flight disk write under [`SharedDiskBudget`].
///
/// Credits stay accounted as `in_flight_bytes` until committed into durable tier usage (`commit` /
/// `commit_reconciled`) or released cleanly. Release happens on failure, cancellation, or drop,
/// so cancelled or failed writes can never leak credits.
#[derive(Debug)]
pub(crate) struct DiskWriteReservation {
    budget: Arc<SharedDiskBudget>,
    tier: SharedDiskTier,
    reserved_bytes: u64,
    kv_root_key: Option<[u8; 32]>,
    ledger: Option<Arc<disk_ledger::DiskLedger>>,
    active: bool,
}

impl DiskWriteReservation {
    /// Returns the reserved byte count still held against `in_flight_bytes`.
    #[cfg_attr(not(unix), allow(dead_code))]
    pub(crate) fn reserved_bytes(&self) -> u64 {
        self.reserved_bytes
    }

    fn finish_commit_locked(&self, inner: &mut SharedDiskBudgetInner, actual_bytes: u64) {
        let tier = inner.tier_mut(self.tier);
        tier.in_flight_bytes = tier.in_flight_bytes.saturating_sub(self.reserved_bytes);
        tier.committed_reserved_bytes = tier.committed_reserved_bytes.saturating_add(actual_bytes);
        tier.reported_used_bytes = tier
            .reported_used_bytes
            .saturating_add(actual_bytes)
            .max(tier.committed_reserved_bytes);
        if let Some(ledger) = &self.ledger {
            SharedDiskBudgetInner::with_ledger_locked(ledger, |lock| {
                ledger.settle_locked(lock, self.reserved_bytes, actual_bytes)
            });
        }
    }

    /// Atomically transitions `self.reserved_bytes` out of `in_flight_bytes` and commits
    /// `actual_bytes` into durable tier usage (protected from premature passive reclamation).
    pub(crate) fn commit(mut self, actual_bytes: u64) {
        if !self.active {
            return;
        }
        self.active = false;
        let mut inner = self.budget.lock();
        self.finish_commit_locked(&mut inner, actual_bytes);
        drop(inner);
        self.budget.sync_resource_ledger();
    }

    /// Atomically commits `actual_bytes` and updates `honeycomb_slabs` for `slab_source_id` before
    /// publishing once to attached [`ResourceLedger`] instances, eliminating intermediate commit windows.
    #[cfg_attr(not(unix), allow(dead_code))]
    pub(crate) fn commit_with_honeycomb_slab(
        mut self,
        actual_bytes: u64,
        slab_source_id: u64,
        slab: crate::family::expert_bank::host_tier::SlabPhysicalAccounting,
    ) {
        if !self.active {
            return;
        }
        self.active = false;
        let mut inner = self.budget.lock();
        self.finish_commit_locked(&mut inner, actual_bytes);
        inner.honeycomb_slabs.insert(slab_source_id, slab);
        drop(inner);
        self.budget.sync_resource_ledger();
    }

    /// Atomically releases `in_flight_bytes` and reconciles a delta-tracked tier (such as content-
    /// addressed [`KvDisk`]) whose committed footprint reflects deduplicated records on disk.
    pub(crate) fn commit_reconciled(
        mut self,
        prev_tracked: u64,
        new_tracked: u64,
        prev_evictions: u64,
        new_evictions: u64,
    ) {
        if !self.active {
            return;
        }
        self.active = false;
        let mut inner = self.budget.lock();
        if self.tier == SharedDiskTier::KvDisk
            && let Some(root_key) = self.kv_root_key
        {
            inner.kv_root_committed.insert(root_key, new_tracked);
        }
        let tier = inner.tier_mut(self.tier);
        tier.in_flight_bytes = tier.in_flight_bytes.saturating_sub(self.reserved_bytes);
        tier.reconcile_tracked(prev_tracked, new_tracked, prev_evictions, new_evictions);
        let total_committed = inner.combined_committed_bytes();
        if let Some(ledger) = &self.ledger {
            SharedDiskBudgetInner::with_ledger_locked(ledger, |lock| {
                ledger.settle_to_committed_locked(lock, self.reserved_bytes, total_committed)
            });
        }
        drop(inner);
        self.budget.sync_resource_ledger();
    }

    /// Cancels an uncommitted in-flight reservation immediately, releasing 100% of its credits.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn cancel(self) {
        drop(self);
    }
}

impl Drop for DiskWriteReservation {
    fn drop(&mut self) {
        if self.active {
            self.active = false;
            let mut inner = self.budget.lock();
            let tier = inner.tier_mut(self.tier);
            tier.in_flight_bytes = tier.in_flight_bytes.saturating_sub(self.reserved_bytes);
            if let Some(ledger) = &self.ledger {
                SharedDiskBudgetInner::with_ledger_locked(ledger, |lock| {
                    ledger.cancel_locked(lock, self.reserved_bytes)
                });
            }
            drop(inner);
            self.budget.sync_resource_ledger();
        }
    }
}

/// RAII eviction fence pinning one [`SharedDiskResource`] while an active reader streams or
/// verifies bytes on disk. Automatically releases on drop, completion, or cancellation.
#[derive(Debug)]
pub(crate) struct DiskReaderFence {
    budget: Arc<SharedDiskBudget>,
    resource: SharedDiskResource,
    active: bool,
}

impl Drop for DiskReaderFence {
    fn drop(&mut self) {
        if self.active {
            self.active = false;
            self.budget.release_reader_fence(&self.resource);
        }
    }
}

/// Shared physical storage budget, reservation credit ledger, reader eviction fences, and
/// contention telemetry across standard KV disk persistence ([`HostStoreDisk`]) and Honeycomb
/// NVMe block spilling (`SessionParkStore`).
///
/// Guarantees `kv_disk_quota_bytes + honeycomb_quota_bytes <= total_quota_bytes` so neither tier
/// independently assumes ownership of the same physical disk capacity.
#[derive(Debug)]
pub(crate) struct SharedDiskBudget {
    ledger_source_id: u64,
    inner: Mutex<SharedDiskBudgetInner>,
    ledgers: Mutex<Vec<std::sync::Weak<crate::family::mem::resource_ledger::ResourceLedger>>>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct SharedDiskBudgetSnapshot {
    pub(crate) total_quota_bytes: u64,
    pub(crate) kv_disk_quota_bytes: u64,
    pub(crate) honeycomb_quota_bytes: u64,
    pub(crate) kv_disk_used_bytes: u64,
    pub(crate) honeycomb_used_bytes: u64,
    pub(crate) kv_disk_in_flight_bytes: u64,
    pub(crate) honeycomb_in_flight_bytes: u64,
    pub(crate) kv_disk_active_readers: u64,
    pub(crate) honeycomb_active_readers: u64,
    pub(crate) contention_events: u64,
}

impl SharedDiskBudget {
    fn lock(&self) -> MutexGuard<'_, SharedDiskBudgetInner> {
        self.inner
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
    }

    /// Partitions `total_quota_bytes` into non-overlapping sub-quotas for standard KV disk
    /// and Honeycomb NVMe spill. For true `share_with_kv_disk` and `honeycomb_override_bytes` equal
    /// to `None`, splits capacity evenly (`50/50`). An explicit Honeycomb cap is bounded by
    /// `total_quota_bytes` and subtracted from `kv_disk_quota_bytes`.
    pub(crate) fn partition(
        total_quota_bytes: u64,
        honeycomb_override_bytes: Option<u64>,
        share_with_kv_disk: bool,
    ) -> Arc<Self> {
        let (kv_disk_quota_bytes, honeycomb_quota_bytes) = if share_with_kv_disk {
            let hc = match honeycomb_override_bytes {
                Some(req) => req.min(total_quota_bytes),
                None => total_quota_bytes / 2,
            };
            (total_quota_bytes.saturating_sub(hc), hc)
        } else {
            let hc = honeycomb_override_bytes
                .unwrap_or(total_quota_bytes)
                .min(total_quota_bytes);
            (0, hc)
        };
        Arc::new(Self {
            ledger_source_id:
                crate::family::mem::resource_ledger::ResourceLedger::next_local_nvme_source_id(),
            inner: Mutex::new(SharedDiskBudgetInner {
                total_quota_bytes,
                kv_disk: TierDiskAccounting {
                    quota_bytes: kv_disk_quota_bytes,
                    ..TierDiskAccounting::default()
                },
                honeycomb: TierDiskAccounting {
                    quota_bytes: honeycomb_quota_bytes,
                    ..TierDiskAccounting::default()
                },
                active_reader_refs: HashMap::new(),
                active_reader_bytes: HashMap::new(),
                kv_root_committed: HashMap::new(),
                failed_unlinks: Vec::new(),
                filesystem_guard: None,
                ledger: None,
                honeycomb_slabs: HashMap::new(),
            }),
            ledgers: Mutex::new(Vec::new()),
        })
    }

    #[cfg(test)]
    pub(crate) fn shared_for_test(total_quota_bytes: u64) -> Arc<Self> {
        Arc::new(Self {
            ledger_source_id:
                crate::family::mem::resource_ledger::ResourceLedger::next_local_nvme_source_id(),
            inner: Mutex::new(SharedDiskBudgetInner {
                total_quota_bytes,
                kv_disk: TierDiskAccounting {
                    quota_bytes: total_quota_bytes,
                    ..TierDiskAccounting::default()
                },
                honeycomb: TierDiskAccounting {
                    quota_bytes: total_quota_bytes,
                    ..TierDiskAccounting::default()
                },
                active_reader_refs: HashMap::new(),
                active_reader_bytes: HashMap::new(),
                kv_root_committed: HashMap::new(),
                failed_unlinks: Vec::new(),
                filesystem_guard: None,
                ledger: None,
                honeycomb_slabs: HashMap::new(),
            }),
            ledgers: Mutex::new(Vec::new()),
        })
    }

    pub(crate) fn next_honeycomb_slab_source_id() -> u64 {
        static NEXT_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        NEXT_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    }

    /// Registers a physical [`crate::family::mem::resource_ledger::ResourceLedger`] to receive
    /// authoritative local NVMe quota, physical, in-flight, and reclaimable byte updates across
    /// both `KvDisk` and Honeycomb spill tiers.
    pub(crate) fn attach_resource_ledger(
        &self,
        ledger: &Arc<crate::family::mem::resource_ledger::ResourceLedger>,
    ) {
        let weak = Arc::downgrade(ledger);
        {
            let mut guard = self.ledgers.lock().unwrap_or_else(|e| e.into_inner());
            guard.retain(|w| w.strong_count() > 0 && !w.ptr_eq(&weak));
            guard.push(weak);
        }
        self.sync_resource_ledger();
    }

    fn aggregate_slabs_locked(
        inner: &SharedDiskBudgetInner,
    ) -> Option<crate::family::expert_bank::host_tier::SlabPhysicalAccounting> {
        if inner.honeycomb_slabs.is_empty() {
            return None;
        }
        let mut total = crate::family::expert_bank::host_tier::SlabPhysicalAccounting::default();
        for acct in inner.honeycomb_slabs.values().copied() {
            total = total.saturating_add(acct);
        }
        Some(total)
    }

    /// Pushes current `KvDisk` + Honeycomb slab accounting into all attached live `ResourceLedger`s
    /// without holding any `SharedDiskBudget` lock across the ledger update.
    pub(crate) fn sync_resource_ledger(&self) {
        let live: Vec<Arc<crate::family::mem::resource_ledger::ResourceLedger>> = {
            let mut guard = self.ledgers.lock().unwrap_or_else(|e| e.into_inner());
            if guard.is_empty() {
                return;
            }
            let mut out = Vec::with_capacity(guard.len());
            guard.retain(|w| {
                if let Some(arc) = w.upgrade() {
                    out.push(arc);
                    true
                } else {
                    false
                }
            });
            out
        };
        if live.is_empty() {
            return;
        }
        let (shared, slab) = self.snapshot_and_honeycomb_slab();
        let input = match slab {
            Some(ref s) => {
                crate::family::mem::resource_ledger::LocalNvmeBudgetInput::from_shared_disk_and_slab(
                    &shared, s,
                )
            }
            None => {
                crate::family::mem::resource_ledger::LocalNvmeBudgetInput::from_shared_disk_snapshot(
                    &shared,
                    shared.honeycomb_used_bytes,
                )
            }
        };
        for ledger in live {
            ledger.record_local_nvme_budget_for(self.ledger_source_id, input);
        }
    }

    pub(crate) fn set_honeycomb_slab_accounting(
        &self,
        source_id: u64,
        accounting: crate::family::expert_bank::host_tier::SlabPhysicalAccounting,
    ) {
        {
            self.lock().honeycomb_slabs.insert(source_id, accounting);
        }
        self.sync_resource_ledger();
    }

    pub(crate) fn remove_honeycomb_slab_accounting(&self, source_id: u64) {
        {
            self.lock().honeycomb_slabs.remove(&source_id);
        }
        self.sync_resource_ledger();
    }

    pub(crate) fn aggregated_honeycomb_slab_accounting(
        &self,
    ) -> Option<crate::family::expert_bank::host_tier::SlabPhysicalAccounting> {
        let inner = self.lock();
        Self::aggregate_slabs_locked(&inner)
    }

    pub(crate) fn kv_disk_quota_bytes(&self) -> u64 {
        self.lock().kv_disk.quota_bytes
    }

    pub(crate) fn honeycomb_quota_bytes(&self) -> u64 {
        self.lock().honeycomb.quota_bytes
    }

    /// Records a Honeycomb charge retained after a failed unlink. The identity comes from the
    /// file handle captured at open, so a later reconciliation cannot credit a reused path.
    pub(crate) fn record_failed_unlink(&self, path: &Path, bytes: u64, identity: (u64, u64)) {
        if bytes == 0 || identity == (0, 0) {
            return;
        }
        {
            let mut inner = self.lock();
            inner.failed_unlinks.push(FailedUnlinkCharge {
                path: path.to_path_buf(),
                bytes,
                dev: identity.0,
                ino: identity.1,
            });
        }
        self.sync_resource_ledger();
    }

    /// Records the physical filesystem backing `dir` and the host reserve that must stay free on
    /// it. Every later reservation is verified against that filesystem's actual free space in
    /// addition to the logical tier quota. External consumption thus cannot hide behind an unfilled
    /// quota. A remount or a replaced path fails closed.
    pub(crate) fn attach_filesystem_guard(
        &self,
        dir: impl Into<PathBuf>,
        reserve_bytes: u64,
    ) -> Result<(), EngError> {
        let dir = dir.into();
        let meta = std::fs::symlink_metadata(&dir).map_err(|e| {
            EngError::MemoryPlan(format!(
                "reading the filesystem identity of {}: {e}",
                dir.display()
            ))
        })?;
        #[cfg(unix)]
        let device = {
            use std::os::unix::fs::MetadataExt;
            meta.dev()
        };
        #[cfg(not(unix))]
        let device = 0;
        let (_, fsid) = disk_ledger::filesystem_identity(&dir)?;
        self.lock().filesystem_guard = Some(FilesystemGuard {
            dir,
            reserve_bytes,
            device,
            fsid,
        });
        Ok(())
    }

    /// Physical headroom on the guarded filesystem, or `None` with no guard attached.
    pub(crate) fn filesystem_headroom_bytes(&self) -> Option<u64> {
        self.lock()
            .filesystem_guard
            .as_ref()
            .map(FilesystemGuard::headroom)
    }

    /// Attaches the cross-process ledger rooted at `dir`. Every later reservation is admitted under
    /// the ledger's exclusive lock after scanning peer records and dead-owner orphans. Separate
    /// processes thus cannot oversubscribe the filesystem's unmaterialized headroom.
    pub(crate) fn attach_cross_process_ledger(
        &self,
        dir: impl Into<PathBuf>,
    ) -> Result<(), EngError> {
        let dir = dir.into();
        std::fs::create_dir_all(&dir).map_err(|err| {
            EngError::MemoryPlan(format!(
                "disk ledger: failed to create directory {}: {err}",
                dir.display()
            ))
        })?;
        let (device, fsid) = disk_ledger::filesystem_identity(&dir)?;
        let ledger = Arc::new(disk_ledger::DiskLedger::attach(
            dir,
            std::process::id(),
            device,
            fsid,
        )?);
        let inner = self.lock();
        let committed = inner.combined_committed_bytes();
        if committed > 0 {
            let lock = ledger.lock_exclusive()?;
            ledger.sync_committed_locked(&lock, committed)?;
        }
        drop(inner);
        self.lock().ledger = Some(ledger);
        Ok(())
    }

    /// Binds the physical filesystem guard (with `reserve_bytes` host floor) to `backing_dir`. Also
    /// binds a per-`(st_dev, fsid)` cross-process ledger under `HostLedger::shared_directory()`.
    /// Sibling directories on the same filesystem thus coordinate physical headroom without writing
    /// ledger files into `backing_dir`.
    pub(crate) fn attach_local_storage_backing_if_unset(
        &self,
        backing_dir: &Path,
        reserve_bytes: u64,
    ) -> Result<(), EngError> {
        {
            let inner = self.lock();
            if inner.filesystem_guard.is_some() && inner.ledger.is_some() {
                return Ok(());
            }
        }
        let (device, fsid) = disk_ledger::filesystem_identity(backing_dir)?;
        #[cfg(not(test))]
        let ledger_dir = crate::family::mem::host_ledger::HostLedger::shared_directory()
            .join("disk")
            .join(format!("{device:016x}-{fsid:016x}"));
        #[cfg(test)]
        let ledger_dir = std::env::temp_dir().join(format!(
            "fifi-test-disk-ledger-{}-{device:016x}-{fsid:016x}",
            std::process::id()
        ));
        self.attach_filesystem_guard(backing_dir.to_path_buf(), reserve_bytes)?;
        let ledger = Arc::new(disk_ledger::DiskLedger::attach_for_backing(
            ledger_dir,
            backing_dir.to_path_buf(),
            std::process::id(),
            device,
            fsid,
        )?);
        let mut inner = self.lock();
        if inner.ledger.is_none() {
            let committed = inner.combined_committed_bytes();
            if committed > 0 {
                let lock = ledger.lock_exclusive()?;
                ledger.sync_committed_locked(&lock, committed)?;
            }
            inner.ledger = Some(ledger);
        }
        Ok(())
    }

    /// Explicitly reclaims dead-owner orphan records on any attached ledger
    /// idempotently after backing reconciliation.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn reconcile_ledger_orphans(&self) -> Result<u64, EngError> {
        let inner = self.lock();
        let Some(ledger) = inner.ledger.clone() else {
            return Ok(0);
        };
        let lock = ledger.lock_exclusive()?;
        ledger.reconcile_orphans_locked(&lock)
    }

    /// Aggregated cross-process accounting, or `None` without an attached ledger.
    pub(crate) fn disk_ledger_snapshot(&self) -> Option<disk_ledger::DiskLedgerSnapshot> {
        let inner = self.lock();
        let ledger = inner.ledger.clone()?;
        let lock = ledger.lock_exclusive().ok()?;
        ledger.snapshot_locked(&lock).ok()
    }

    /// Atomically reserves `bytes` of in-flight write credit on `tier` after verifying both the
    /// tier quota and the combined physical budget have headroom.
    pub(crate) fn try_reserve_write(
        self: &Arc<Self>,
        tier: SharedDiskTier,
        bytes: u64,
    ) -> Result<DiskWriteReservation, DiskReservationErr> {
        self.try_reserve_write_inner(tier, None, bytes)
    }

    pub(crate) fn try_reserve_kv_write(
        self: &Arc<Self>,
        root_key: [u8; 32],
        bytes: u64,
    ) -> Result<DiskWriteReservation, DiskReservationErr> {
        self.try_reserve_write_inner(SharedDiskTier::KvDisk, Some(root_key), bytes)
    }

    fn try_reserve_write_inner(
        self: &Arc<Self>,
        tier: SharedDiskTier,
        kv_root_key: Option<[u8; 32]>,
        bytes: u64,
    ) -> Result<DiskWriteReservation, DiskReservationErr> {
        let mut inner = self.lock();
        inner.reconcile_failed_unlinks();
        let total_quota = inner.total_quota_bytes;
        let tier_quota = match tier {
            SharedDiskTier::KvDisk => inner.kv_disk.quota_bytes,
            SharedDiskTier::Honeycomb => inner.honeycomb.quota_bytes,
        };
        let effective_quota = tier_quota.min(total_quota);
        if bytes > effective_quota {
            return Err(DiskReservationErr::ExceedsQuota {
                requested_bytes: bytes,
                quota_bytes: effective_quota,
            });
        }
        let tier_used = match tier {
            SharedDiskTier::KvDisk => inner.kv_disk.total_reserved_or_used(),
            SharedDiskTier::Honeycomb => inner.honeycomb.total_reserved_or_used(),
        };
        let tier_headroom = tier_quota.saturating_sub(tier_used);
        if bytes > tier_headroom {
            return Err(DiskReservationErr::InsufficientHeadroom {
                requested_bytes: bytes,
                available_bytes: tier_headroom,
            });
        }
        if let Some(guard) = &inner.filesystem_guard {
            let headroom = guard.headroom();
            if bytes > headroom {
                return Err(DiskReservationErr::InsufficientHeadroom {
                    requested_bytes: bytes,
                    available_bytes: headroom,
                });
            }
        }
        let reserve_bytes = inner
            .filesystem_guard
            .as_ref()
            .map(|guard| guard.reserve_bytes)
            .unwrap_or(0);
        let ledger = inner.ledger.clone();
        if let Some(ledger) = &ledger {
            // Single exclusive ledger hold under SharedDiskBudget::inner (preserving lock order
            // and eliminating scan-then-admit TOCTOU and double-counting of local committed bytes).
            let lock =
                ledger
                    .lock_exclusive()
                    .map_err(|_| DiskReservationErr::InsufficientHeadroom {
                        requested_bytes: bytes,
                        available_bytes: 0,
                    })?;
            let peers = ledger.scan_locked(&lock).map_err(|_| {
                DiskReservationErr::InsufficientHeadroom {
                    requested_bytes: bytes,
                    available_bytes: 0,
                }
            })?;
            let peer_committed = peers
                .scoped_committed_bytes
                .saturating_add(peers.scoped_orphaned_bytes);
            let combined_used = inner
                .combined_used_and_inflight()
                .saturating_add(peer_committed);
            let total_headroom = total_quota.saturating_sub(combined_used);
            let available = tier_headroom.min(total_headroom);
            if bytes > available {
                return Err(DiskReservationErr::InsufficientHeadroom {
                    requested_bytes: bytes,
                    available_bytes: available,
                });
            }
            ledger
                .admit_with_peers_locked(&lock, &peers, tier, bytes, reserve_bytes)
                .map_err(|error| match error {
                    disk_ledger::DiskLedgerErr::InsufficientPhysicalHeadroom {
                        requested_bytes,
                        available_bytes,
                    } => DiskReservationErr::InsufficientHeadroom {
                        requested_bytes,
                        available_bytes,
                    },
                    disk_ledger::DiskLedgerErr::IdentityChanged
                    | disk_ledger::DiskLedgerErr::Backend(_) => {
                        DiskReservationErr::InsufficientHeadroom {
                            requested_bytes: bytes,
                            available_bytes: 0,
                        }
                    }
                })?;
        } else {
            let combined_used = inner.combined_used_and_inflight();
            let total_headroom = total_quota.saturating_sub(combined_used);
            let available = tier_headroom.min(total_headroom);
            if bytes > available {
                return Err(DiskReservationErr::InsufficientHeadroom {
                    requested_bytes: bytes,
                    available_bytes: available,
                });
            }
        }
        let acc = inner.tier_mut(tier);
        acc.in_flight_bytes = acc.in_flight_bytes.saturating_add(bytes);
        drop(inner);
        self.sync_resource_ledger();
        Ok(DiskWriteReservation {
            budget: Arc::clone(self),
            tier,
            reserved_bytes: bytes,
            kv_root_key,
            ledger,
            active: true,
        })
    }

    /// Attaches or idempotently reconciles a persistent `KvDisk` root so committed on-disk bytes
    /// remain tracked across close/reopen without double-counting.
    pub(crate) fn attach_persistent_kv_root(
        &self,
        root_key: [u8; 32],
        used_bytes: u64,
        evictions: u64,
    ) {
        let mut inner = self.lock();
        let prev = inner
            .kv_root_committed
            .insert(root_key, used_bytes)
            .unwrap_or(0);
        inner
            .kv_disk
            .reconcile_tracked(prev, used_bytes, 0, evictions);
        inner.sync_ledger_committed();
    }

    /// Explicitly detaches a persistent `KvDisk` root from `SharedDiskBudget` and releases its
    /// tracked committed bytes (for empty closes or after external removal of the backing root).
    pub(crate) fn detach_persistent_kv_root(&self, root_key: [u8; 32]) -> u64 {
        let mut inner = self.lock();
        let released = inner.kv_root_committed.remove(&root_key).unwrap_or(0);
        if released > 0 {
            inner.kv_disk.release_committed(released);
            inner.sync_ledger_committed();
        }
        released
    }

    /// Seeds initial committed usage while attaching an already-populated tier store.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn seed_tier(&self, tier: SharedDiskTier, used_bytes: u64, evictions: u64) {
        let mut inner = self.lock();
        let acc = inner.tier_mut(tier);
        acc.committed_reserved_bytes = acc.committed_reserved_bytes.saturating_add(used_bytes);
        acc.reported_used_bytes = acc.committed_reserved_bytes;
        acc.evictions = acc.evictions.saturating_add(evictions);
        inner.sync_ledger_committed();
    }

    /// Reconciles delta changes from a keyed persistent `KvDisk` root without changing active
    /// in-flight write reservations.
    pub(crate) fn reconcile_kv_root(
        &self,
        root_key: [u8; 32],
        prev_used: u64,
        new_used: u64,
        prev_evictions: u64,
        new_evictions: u64,
    ) {
        {
            let mut inner = self.lock();
            inner.kv_root_committed.insert(root_key, new_used);
            inner
                .kv_disk
                .reconcile_tracked(prev_used, new_used, prev_evictions, new_evictions);
            inner.sync_ledger_committed();
        }
        self.sync_resource_ledger();
    }

    /// Reconciles delta changes from a tier (adding newly committed bytes or releasing evicted
    /// ones) without changing active in-flight write reservations.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn reconcile_tier(
        &self,
        tier: SharedDiskTier,
        prev_used: u64,
        new_used: u64,
        prev_evictions: u64,
        new_evictions: u64,
    ) {
        {
            let mut inner = self.lock();
            inner.tier_mut(tier).reconcile_tracked(
                prev_used,
                new_used,
                prev_evictions,
                new_evictions,
            );
            inner.sync_ledger_committed();
        }
        self.sync_resource_ledger();
    }

    /// Explicitly releases committed bytes belonging to evicted, purged, or closed entries.
    pub(crate) fn release_committed(&self, tier: SharedDiskTier, bytes: u64) {
        {
            let mut inner = self.lock();
            inner.tier_mut(tier).release_committed(bytes);
            inner.sync_ledger_committed();
        }
        self.sync_resource_ledger();
    }

    /// Releases committed bytes for an evicted entry and records `evictions` contention events.
    pub(crate) fn release_committed_and_evict(
        &self,
        tier: SharedDiskTier,
        bytes: u64,
        evictions: u64,
    ) {
        {
            let mut inner = self.lock();
            let acc = inner.tier_mut(tier);
            acc.release_committed(bytes);
            acc.evictions = acc.evictions.saturating_add(evictions);
            inner.sync_ledger_committed();
        }
        self.sync_resource_ledger();
    }

    pub(crate) fn record_eviction(&self, tier: SharedDiskTier, evictions: u64) {
        let mut inner = self.lock();
        let acc = inner.tier_mut(tier);
        acc.evictions = acc.evictions.saturating_add(evictions);
    }

    /// Records `bytes` whose physical unlink failed so the attached ledger keeps
    /// that backing flagged for retry reconciliation.
    pub(crate) fn record_failed_deletion(&self, bytes: u64) {
        if bytes == 0 {
            return;
        }
        let inner = self.lock();
        if let Some(ledger) = &inner.ledger {
            SharedDiskBudgetInner::with_ledger_locked(ledger, |lock| {
                ledger.record_failed_deletion_locked(lock, bytes)
            });
        }
    }

    /// Clears `bytes` of failed-unlink obligation on the attached ledger after retry succeeds.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn clear_failed_deletion(&self, bytes: u64) {
        if bytes == 0 {
            return;
        }
        let inner = self.lock();
        if let Some(ledger) = &inner.ledger {
            SharedDiskBudgetInner::with_ledger_locked(ledger, |lock| {
                ledger.clear_failed_deletion_locked(lock, bytes)
            });
        }
    }

    /// Acquires an RAII eviction fence pinning `resource` while an active reader holds it.
    pub(crate) fn acquire_reader_fence(
        self: &Arc<Self>,
        resource: SharedDiskResource,
    ) -> DiskReaderFence {
        self.acquire_reader_fence_bytes(resource, 0)
    }

    /// Acquires an RAII eviction fence pinning `resource` (`bytes` retained in any
    /// attached cross-process ledger on the `0 -> 1` reader refcount transition).
    pub(crate) fn acquire_reader_fence_bytes(
        self: &Arc<Self>,
        resource: SharedDiskResource,
        bytes: u64,
    ) -> DiskReaderFence {
        let mut inner = self.lock();
        let count = inner.active_reader_refs.entry(resource).or_insert(0);
        let first = *count == 0;
        *count += 1;
        if first && bytes > 0 {
            inner.active_reader_bytes.insert(resource, bytes);
            if let Some(ledger) = &inner.ledger {
                SharedDiskBudgetInner::with_ledger_locked(ledger, |lock| {
                    ledger.retain_locked(lock, bytes)
                });
            }
        }
        let tier = match resource {
            SharedDiskResource::KvObject(_) => SharedDiskTier::KvDisk,
            SharedDiskResource::HoneycombChunk(_) => SharedDiskTier::Honeycomb,
        };
        let acc = inner.tier_mut(tier);
        acc.active_readers = acc.active_readers.saturating_add(1);
        DiskReaderFence {
            budget: Arc::clone(self),
            resource,
            active: true,
        }
    }

    fn release_reader_fence(&self, resource: &SharedDiskResource) {
        let mut inner = self.lock();
        let removed_last = if let Some(cnt) = inner.active_reader_refs.get_mut(resource) {
            if *cnt <= 1 {
                inner.active_reader_refs.remove(resource);
                true
            } else {
                *cnt -= 1;
                false
            }
        } else {
            false
        };
        if removed_last
            && let Some(bytes) = inner.active_reader_bytes.remove(resource)
            && bytes > 0
            && let Some(ledger) = &inner.ledger
        {
            SharedDiskBudgetInner::with_ledger_locked(ledger, |lock| {
                ledger.release_retained_locked(lock, bytes)
            });
        }
        let tier = match resource {
            SharedDiskResource::KvObject(_) => SharedDiskTier::KvDisk,
            SharedDiskResource::HoneycombChunk(_) => SharedDiskTier::Honeycomb,
        };
        let acc = inner.tier_mut(tier);
        acc.active_readers = acc.active_readers.saturating_sub(1);
    }

    pub(crate) fn is_reader_fenced(&self, resource: &SharedDiskResource) -> bool {
        self.lock().active_reader_refs.contains_key(resource)
    }

    #[cfg(test)]
    pub(crate) fn active_readers_for_resource(&self, resource: &SharedDiskResource) -> usize {
        self.lock()
            .active_reader_refs
            .get(resource)
            .copied()
            .unwrap_or(0)
    }

    pub(crate) fn set_kv_disk_state(&self, used_bytes: u64, evictions: u64) {
        let mut inner = self.lock();
        let kv = &mut inner.kv_disk;
        kv.reported_used_bytes = used_bytes.max(kv.committed_reserved_bytes);
        kv.evictions = kv.evictions.max(evictions);
    }

    pub(crate) fn set_honeycomb_state(&self, used_bytes: u64, evictions: u64) {
        {
            let mut inner = self.lock();
            let hc = &mut inner.honeycomb;
            hc.reported_used_bytes = used_bytes.max(hc.committed_reserved_bytes);
            hc.evictions = hc.evictions.max(evictions);
        }
        self.sync_resource_ledger();
    }

    fn snapshot_and_honeycomb_slab(
        &self,
    ) -> (
        SharedDiskBudgetSnapshot,
        Option<crate::family::expert_bank::host_tier::SlabPhysicalAccounting>,
    ) {
        let mut inner = self.lock();
        inner.reconcile_failed_unlinks();
        let snap = SharedDiskBudgetSnapshot {
            total_quota_bytes: inner.total_quota_bytes,
            kv_disk_quota_bytes: inner.kv_disk.quota_bytes,
            honeycomb_quota_bytes: inner.honeycomb.quota_bytes,
            kv_disk_used_bytes: inner.kv_disk.used_bytes(),
            honeycomb_used_bytes: inner.honeycomb.used_bytes(),
            kv_disk_in_flight_bytes: inner.kv_disk.in_flight_bytes,
            honeycomb_in_flight_bytes: inner.honeycomb.in_flight_bytes,
            kv_disk_active_readers: inner.kv_disk.active_readers,
            honeycomb_active_readers: inner.honeycomb.active_readers,
            contention_events: inner
                .kv_disk
                .evictions
                .saturating_add(inner.honeycomb.evictions),
        };
        let slab = Self::aggregate_slabs_locked(&inner);
        (snap, slab)
    }

    pub(crate) fn snapshot(&self) -> SharedDiskBudgetSnapshot {
        self.snapshot_and_honeycomb_slab().0
    }
}

/// Parses Linux `/proc/self/io` `read_bytes` and `write_bytes` block-layer counters.
pub(crate) fn parse_proc_self_io_bytes(text: &str) -> Option<(u64, u64)> {
    let field = |name: &str| -> Option<u64> {
        text.lines()
            .find(|l| l.starts_with(name))
            .and_then(|l| l.split_whitespace().nth(1))
            .and_then(|v| v.parse().ok())
    };
    Some((field("read_bytes:")?, field("write_bytes:")?))
}

/// Best-effort snapshot of Linux `/proc/self/io` `(read_bytes, write_bytes)` block-layer counters.
/// Returns `None` off Linux or for an unavailable `/proc/self/io`.
#[cfg_attr(
    not(any(test, feature = "native-cuda")),
    allow(
        dead_code,
        reason = "used by persistent-state and unified KV diagnostics"
    )
)]
pub(crate) fn read_proc_self_io_bytes() -> Option<(u64, u64)> {
    #[cfg(target_os = "linux")]
    {
        parse_proc_self_io_bytes(&std::fs::read_to_string("/proc/self/io").ok()?)
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

impl Drop for SharedDiskBudget {
    fn drop(&mut self) {
        for weak in self
            .ledgers
            .get_mut()
            .unwrap_or_else(|e| e.into_inner())
            .drain(..)
        {
            if let Some(ledger) = weak.upgrade() {
                ledger.clear_local_nvme_budget_for(self.ledger_source_id);
            }
        }
    }
}

/// The default directory under the user's cache directory.
pub(crate) fn default_dir(xdg_cache_home: Option<&str>, home: Option<&str>) -> Option<PathBuf> {
    let base = match (
        xdg_cache_home.filter(|v| !v.is_empty()),
        home.filter(|v| !v.is_empty()),
    ) {
        (Some(xdg), _) if Path::new(xdg).is_absolute() => PathBuf::from(xdg),
        (_, Some(home)) if Path::new(home).is_absolute() => Path::new(home).join(".cache"),
        _ => return None,
    };
    Some(base.join("fifi").join("kv"))
}

/// `dir` for one family: a subdirectory for a family that names one.
pub(crate) fn in_family(dir: PathBuf, family_dir: &str) -> PathBuf {
    if family_dir.is_empty() {
        dir
    } else {
        dir.join(family_dir)
    }
}

/// The default quota for `free_bytes` of free space is a quarter of it, at most 64 GiB. For a
/// result under 4 GiB, returns `None` and the tier stays off.
pub(crate) fn default_quota(free_bytes: u64) -> Option<u64> {
    let quota = (free_bytes / QUOTA_FREE_DIVISOR).min(QUOTA_CAP_BYTES);
    (quota >= QUOTA_FLOOR_BYTES).then_some(quota)
}

/// The free bytes of the filesystem that holds `dir`, probed through the nearest existing
/// ancestor.
pub(crate) fn free_bytes(dir: &Path) -> Option<u64> {
    let mut probe = dir;
    while !probe.exists() {
        probe = probe.parent()?;
    }
    let stat = rustix::fs::statvfs(probe).ok()?;
    stat.f_bavail.checked_mul(stat.f_frsize)
}

/// The slab capacity for `max_bytes` given `free` bytes on the filesystem. An unconfigured store
/// gets the same quarter-of-free-space share as the KV cache default, capped at
/// [`QUOTA_CAP_BYTES`]. An explicit cap is clamped to the space above [`MIN_FREE_RESERVE`]. Zero
/// fails closed so an unconfigured store can never exhaust a shared filesystem.
pub(crate) fn slab_capacity_from_free(max_bytes: Option<u64>, free: u64) -> Result<u64, EngError> {
    let usable = free.saturating_sub(MIN_FREE_RESERVE);
    if usable == 0 {
        return Err(EngError::MemoryPlan(format!(
            "the filesystem has {free} B free, below the {MIN_FREE_RESERVE} B reserve; refusing an unbounded spill"
        )));
    }
    let requested = match max_bytes {
        Some(0) => {
            return Err(EngError::BadRequest(
                "NVMe spill max_bytes must be nonzero".to_owned(),
            ));
        }
        Some(bytes) => bytes,
        None => (usable / QUOTA_FREE_DIVISOR).min(QUOTA_CAP_BYTES),
    };
    let bounded = requested.min(usable);
    if bounded == 0 {
        return Err(EngError::MemoryPlan(format!(
            "the requested slab capacity {requested} B leaves no space above the {MIN_FREE_RESERVE} B reserve"
        )));
    }
    Ok(bounded)
}

/// Resolves the slab capacity against the live filesystem. Fails closed for unknown free space
/// or space below the reserve.
pub(crate) fn bounded_slab_max_bytes(dir: &Path, max_bytes: Option<u64>) -> Result<u64, EngError> {
    let free = free_bytes(dir).ok_or_else(|| {
        EngError::MemoryPlan(format!(
            "the free space of {} is unknown; refusing an unbounded spill",
            dir.display()
        ))
    })?;
    slab_capacity_from_free(max_bytes, free)
}

/// The bytes a cache directory already holds: the entries, objects and staged files of a
/// directory that carries the cache marker, whichever load wrote them. Zero for anything else.
pub(crate) fn held_bytes(dir: &Path) -> u64 {
    if !dir.join(MARKER_FILE).exists() {
        return 0;
    }
    ["entries", "objects", "staging"]
        .iter()
        .filter_map(|name| std::fs::read_dir(dir.join(name)).ok())
        .flatten()
        .flatten()
        .filter_map(|item| item.metadata().ok())
        .filter(std::fs::Metadata::is_file)
        .map(|meta| meta.len())
        .sum()
}

/// Resolves the wanted directory and quota against the host. `Err` names why the tier stays off.
/// The default quota counts bytes already held by the directory as available, because they belong
/// to the cache. A disk that filled up since then thus does not strand them.
pub(crate) fn resolve(
    wanted: &Wanted,
    xdg_cache_home: Option<&str>,
    home: Option<&str>,
    free: impl Fn(&Path) -> Option<u64>,
    held: impl Fn(&Path) -> u64,
) -> Result<Resolved, String> {
    let dir = match &wanted.dir {
        Some(dir) => dir.clone(),
        None => default_dir(xdg_cache_home, home)
            .ok_or("no cache directory: neither XDG_CACHE_HOME nor HOME is an absolute path")?,
    };
    let quota_bytes = match wanted.quota_bytes {
        Some(quota) => quota,
        None => {
            let free = free(&dir).ok_or("the free space of the cache directory is unknown")?;
            let held = held(&dir);
            default_quota(free.saturating_add(held)).ok_or_else(|| {
                let stranded = if held > 0 {
                    format!(
                        "; the directory still holds {held} B of saved prefixes that no start can use or evict while the tier is off: empty it with --purge-kv-cache"
                    )
                } else {
                    String::new()
                };
                format!(
                    "{free} B free and {held} B already held there: a quarter of the sum is below {QUOTA_FLOOR_BYTES} B{stranded}"
                )
            })?
        }
    };
    Ok(Resolved {
        dir,
        quota_bytes,
        host_bytes: None,
    })
}

/// The number of entries a pinned store of `retained` slots may hold before the disk tier starts
/// taking its least recently used ones. That number is all but one of the slots (a pool of one
/// or two uses them all). The eviction a save causes thus never waits for a write.
pub(crate) fn watermark(retained: usize) -> usize {
    if retained <= 2 {
        retained.max(1)
    } else {
        retained - 1
    }
}

/// How many least recently used entries to write now, with `entries` stored. These are the entries
/// the next saves would push out after the count reaches the watermark.
pub(crate) fn spill_candidates(entries: usize, retained: usize) -> usize {
    (entries + 1)
        .saturating_sub(watermark(retained))
        .min(entries)
}

/// How many of the newest completed saves the write rate is read from.
const RECENT_SAVES: usize = 4;

/// Bytes that must have been written in total before the saves' rate replaces the probe's.
const MIN_RATE_BYTES: u64 = 16 << 20;

/// The lowest write rate a stop plans with, in bytes per second.
pub(crate) const WRITE_RATE_FLOOR: f64 = 1e6;

/// Where a write rate comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RateSource {
    /// The timed write of the start-up probe.
    Probe,
    /// The saves that completed.
    Saves,
}

impl RateSource {
    pub(crate) fn describe(self) -> &'static str {
        match self {
            RateSource::Probe => "the start-up probe's rate",
            RateSource::Saves => "the rate of its last saves",
        }
    }
}

/// The write rate from `saves` (bytes, milliseconds, oldest first). It is the lower of their
/// average and the newest save's rate, never below `WRITE_RATE_FLOOR`. `None` without a timed save.
pub(crate) fn rate_of_recent_saves<'a>(
    saves: impl IntoIterator<Item = &'a (u64, u64)>,
) -> Option<f64> {
    let saves: Vec<&(u64, u64)> = saves.into_iter().collect();
    let bytes: u64 = saves.iter().map(|save| save.0).sum();
    let ms: u64 = saves.iter().map(|save| save.1).sum();
    if bytes == 0 || ms == 0 {
        return None;
    }
    let over_all = bytes as f64 / (ms as f64 / 1e3);
    let newest = saves.last().filter(|save| save.1 > 0 && save.0 >= 1 << 20);
    let rate = newest.map_or(over_all, |&&(bytes, ms)| {
        over_all.min(bytes as f64 / (ms as f64 / 1e3))
    });
    Some(rate.max(WRITE_RATE_FLOOR))
}

/// The write rate assumed before measurement, in bytes per second. A busy shared disk measured
/// 25 to 40 MB/s for a verified write during a build.
pub(crate) const ASSUMED_WRITE_RATE: f64 = 20e6;

/// How long a graceful stop waits for `remaining` bytes of tip saves. It multiplies the time
/// needed at the recent saves' rate (or the assumed one before any) by three. That factor
/// covers the copy out of memory and the syncs omitted by the busy-time rate. It then adds
/// 10 s and clamps the total between 15 s and 300 s.
pub(crate) fn drain_bound(remaining: u64, rate: Option<f64>) -> Duration {
    let rate = rate
        .filter(|rate| rate.is_finite() && *rate > 0.0)
        .unwrap_or(ASSUMED_WRITE_RATE);
    let seconds = remaining as f64 / rate * 3.0 + 10.0;
    Duration::from_secs_f64(seconds.clamp(15.0, 300.0))
}

/// Set by the second stop signal of the process. A graceful stop still writing prefixes to disk
/// gives up at once rather than waiting out its bound.
static HURRY: AtomicBool = AtomicBool::new(false);

/// Asks every stop that is flushing prefixes to give up now.
pub(crate) fn request_hurry() {
    HURRY.store(true, Ordering::SeqCst);
}

/// The flag a flush polls.
pub(crate) fn hurry_flag() -> &'static AtomicBool {
    &HURRY
}

/// The environment names that override the `kv_cache` member.
pub(crate) const DIR_ENV: &str = "FIFI_KV_CACHE_DIR";
pub(crate) const QUOTA_ENV: &str = "FIFI_KV_CACHE_QUOTA_BYTES";
pub(crate) const SWITCH_ENV: &str = "FIFI_KV_CACHE";
pub(crate) const HOST_BYTES_ENV: &str = "FIFI_KV_CACHE_HOST_BYTES";

/// The raw values of the environment overrides.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct KvEnv {
    pub(crate) dir: Option<String>,
    pub(crate) quota: Option<String>,
    pub(crate) host_bytes: Option<String>,
    pub(crate) switch: Option<String>,
    pub(crate) xdg_cache_home: Option<String>,
    pub(crate) home: Option<String>,
    /// The subdirectory of the default location this family keeps its cache in, so two families
    /// of one process never share a directory by default. Empty for the location itself.
    pub(crate) family_dir: &'static str,
}

impl KvEnv {
    /// The same environment for one family's engines: its default directory is `family_dir`
    /// under the default location.
    pub(crate) fn for_family(mut self, family_dir: &'static str) -> Self {
        self.family_dir = family_dir;
        self
    }

    pub(crate) fn from_process() -> Self {
        let get = |name: &str| std::env::var(name).ok();
        // The names of the first family to wire the cache keep working.
        let named = |name: &str, old: &str| get(name).or_else(|| get(old));
        Self {
            dir: named(DIR_ENV, "Q36_KV_CACHE_DIR"),
            quota: named(QUOTA_ENV, "Q36_KV_CACHE_QUOTA_BYTES"),
            host_bytes: get(HOST_BYTES_ENV),
            switch: named(SWITCH_ENV, "Q36_KV_CACHE"),
            xdg_cache_home: get("XDG_CACHE_HOME"),
            home: get("HOME"),
            family_dir: "",
        }
    }
}

/// The directory `--purge-kv-cache` empties for one engine: the environment's, else the config
/// member's, else the default location. `None` for none that can be named.
pub(crate) fn purge_dir(
    options: Option<&KvCacheOptions>,
    env: &KvEnv,
) -> Result<Option<PathBuf>, String> {
    if let Some(dir) = env.dir.as_deref() {
        return if Path::new(dir).is_absolute() {
            Ok(Some(PathBuf::from(dir)))
        } else {
            Err(format!("{DIR_ENV} must be an absolute path, got {dir:?}"))
        };
    }
    Ok(options.and_then(|options| options.dir.clone()).or_else(|| {
        default_dir(env.xdg_cache_home.as_deref(), env.home.as_deref())
            .map(|dir| in_family(dir, env.family_dir))
    }))
}

/// What the tier will do at start.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Plan {
    /// Off, and why (one start line says it).
    Off(String),
    /// On at this directory and quota. `origin` says what asked for it.
    On {
        resolved: Resolved,
        origin: &'static str,
    },
}

struct ParsedKvEnv {
    switch: Option<bool>,
    dir: Option<PathBuf>,
    quota: Option<u64>,
    host_bytes: Option<u64>,
}

fn parse_kv_env(env: &KvEnv) -> Result<ParsedKvEnv, String> {
    let switch = match env.switch.as_deref().map(str::trim) {
        None => None,
        Some("0" | "off" | "false") => Some(false),
        Some("1" | "on" | "true") => Some(true),
        Some(other) => {
            return Err(format!(
                "{SWITCH_ENV} must be 0, off, 1 or on, got {other:?}"
            ));
        }
    };
    let dir = match env.dir.as_deref() {
        None => None,
        Some(dir) if Path::new(dir).is_absolute() => Some(PathBuf::from(dir)),
        Some(dir) => return Err(format!("{DIR_ENV} must be an absolute path, got {dir:?}")),
    };
    let quota = match env.quota.as_deref() {
        None => None,
        Some(text) => match text.trim().parse::<u64>() {
            Ok(quota) if quota >= QUOTA_EXPLICIT_MIN_BYTES => Some(quota),
            _ => {
                return Err(format!(
                    "{QUOTA_ENV} must be a byte count of at least {QUOTA_EXPLICIT_MIN_BYTES}, got {text:?}"
                ));
            }
        },
    };
    let host_bytes = match env.host_bytes.as_deref() {
        None => None,
        Some(text) => text
            .trim()
            .parse::<u64>()
            .map(Some)
            .map_err(|_| format!("{HOST_BYTES_ENV} must be a byte count, got {text:?}"))?,
    };
    Ok(ParsedKvEnv {
        switch,
        dir,
        quota,
        host_bytes,
    })
}

fn select_kv_origin(
    switch: Option<bool>,
    config_enabled: Option<bool>,
    has_env_dir: bool,
    has_config_dir: bool,
    default_on: bool,
) -> Result<&'static str, Plan> {
    if switch == Some(false) {
        return Err(Plan::Off(format!("{SWITCH_ENV} is off")));
    }
    if switch == Some(true) {
        return Ok("environment");
    }
    if config_enabled == Some(false) {
        // An explicit off in the config wins over a directory named in the environment; only
        // `FIFI_KV_CACHE=1` overrides it.
        return Err(Plan::Off("kv_cache.enabled is false".into()));
    }
    if has_env_dir {
        return Ok("environment");
    }
    if config_enabled == Some(true) || has_config_dir {
        return Ok("config");
    }
    if default_on {
        return Ok("default");
    }
    Err(Plan::Off(
        "not configured: set kv_cache.dir in the engine's family object or FIFI_KV_CACHE_DIR"
            .into(),
    ))
}

/// Decides whether the tier runs and where, from the config member, the environment and the
/// build's default. The environment wins over the config, except that `kv_cache.enabled: false`
/// is not undone by `FIFI_KV_CACHE_DIR` alone (only `FIFI_KV_CACHE=1` does that). A malformed environment value is an
/// error (a typo must not silently turn the cache off or point it elsewhere).
pub(crate) fn plan(
    config: Option<&KvCacheSettings>,
    env: &KvEnv,
    default_on: bool,
    free: impl Fn(&Path) -> Option<u64>,
) -> Result<Plan, String> {
    let parsed = parse_kv_env(env)?;
    let config_enabled = config.and_then(|c| c.enabled);
    let config_dir = config.and_then(|c| c.dir.clone());
    let origin = match select_kv_origin(
        parsed.switch,
        config_enabled,
        parsed.dir.is_some(),
        config_dir.is_some(),
        default_on,
    ) {
        Ok(origin) => origin,
        Err(off) => return Ok(off),
    };
    let wanted = Wanted {
        dir: parsed.dir.or(config_dir).or_else(|| {
            default_dir(env.xdg_cache_home.as_deref(), env.home.as_deref())
                .map(|dir| in_family(dir, env.family_dir))
        }),
        quota_bytes: parsed.quota.or(config.and_then(|c| c.quota_bytes)),
    };
    match resolve(
        &wanted,
        env.xdg_cache_home.as_deref(),
        env.home.as_deref(),
        free,
        held_bytes,
    ) {
        Ok(resolved) => Ok(Plan::On {
            resolved: Resolved {
                host_bytes: parsed.host_bytes,
                ..resolved
            },
            origin,
        }),
        Err(reason) => Ok(Plan::Off(reason)),
    }
}

/// Plans the disk tier of one start of `family_key`'s engines under the process environment and the
/// build default. Off with `blocker` for a family naming a reason the start keeps no prefix entries
/// to persist. Otherwise [`plan`] decides. A malformed override is a `BadRequest`. A typo
/// thus never silently turns the cache off, points it elsewhere, or picks a backend.
pub(crate) fn start_plan(
    config: Option<&KvCacheSettings>,
    family_key: &'static str,
    blocker: Option<&str>,
) -> Result<Plan, crate::EngError> {
    start_plan_with(
        config,
        blocker,
        &KvEnv::from_process().for_family(family_key),
        KV_CACHE_DEFAULT_ON,
        free_bytes,
    )
}

/// [`start_plan`] under `env`, the build default `default_on` and the free-space probe `free`.
pub(crate) fn start_plan_with(
    config: Option<&KvCacheSettings>,
    blocker: Option<&str>,
    env: &KvEnv,
    default_on: bool,
    free: impl Fn(&Path) -> Option<u64>,
) -> Result<Plan, crate::EngError> {
    if let Some(reason) = blocker {
        return Ok(Plan::Off(reason.into()));
    }
    plan(config, env, default_on, free)
        .map_err(|message| crate::EngError::BadRequest(format!("engine config: {message}")))
}

#[cfg(test)]
mod frame_dedup_tests {
    use super::*;
    use crate::EngError;

    fn test_load() -> LoadIdentity {
        LoadIdentity::unscoped(
            "w-frame-dedup",
            "tok",
            "tpl",
            "steps-fp16",
            "attn-frame-test",
            FamilyContract {
                adapter: "test.adapter",
                backend: "test.backend",
                snapshot_schema: "test.state.v1",
                payload_abi: "test.payload.v1",
                position_policy: "absolute",
                render_mode: "chat",
            },
        )
    }

    fn make_tokens(len: usize, seed: u32) -> Vec<u32> {
        (0..len as u32)
            .map(|i| i.wrapping_mul(31).wrapping_add(seed))
            .collect()
    }

    fn pattern_bytes(len: usize, seed: u8) -> Vec<u8> {
        (0..len)
            .map(|i| (i as u8).wrapping_mul(13).wrapping_add(seed))
            .collect()
    }

    fn write_from_slab(
        cache: &mut KvDisk,
        tokens: Vec<u32>,
        capture: Capture,
        layout: &SlabLayout,
        slab: &[u8],
    ) -> Result<WriteEvent, WriteSkip> {
        let spec = WriteSpec {
            tokens,
            capture,
            object_bytes: layout.object_bytes(),
            object_roles: layout.roles.clone(),
            reused_objects: Vec::new(),
        };
        let job = cache.begin_write(spec)?;
        let mut payload = Vec::new();
        for run in layout.flat() {
            payload.extend_from_slice(&slab[run.slab..run.slab + run.bytes]);
        }
        for chunk in payload.chunks(7_919) {
            let mut chunk = chunk.to_vec();
            loop {
                match cache.push(&job, chunk) {
                    Push::Sent => break,
                    Push::Full(back) => {
                        chunk = back;
                        std::thread::sleep(Duration::from_millis(1));
                    }
                    Push::Dead => panic!("writer thread stopped"),
                }
            }
        }
        assert!(cache.wait_idle(Duration::from_secs(120)));
        let events = cache.poll();
        assert_eq!(events.len(), 1, "expected one write event: {events:?}");
        Ok(events.into_iter().next().unwrap())
    }

    fn read_to_slab(
        cache: &mut KvDisk,
        prompt: &[u32],
        layout: &SlabLayout,
        slab_len: usize,
    ) -> (Candidate, ReadStats, Vec<u8>) {
        let candidate = cache.lookup(prompt).expect("prefix entry present");
        let mut slab = vec![0u8; slab_len];
        let mut put = |offset: usize, bytes: &[u8]| -> Result<(), EngError> {
            slab[offset..offset + bytes.len()].copy_from_slice(bytes);
            Ok(())
        };
        let stats = cache
            .read(
                &candidate,
                prompt,
                &layout.object_bytes(),
                &mut |object, offset, bytes| {
                    layout
                        .scatter(object, offset, bytes, &mut put)
                        .map_err(|e| DiskMiss::Refused(format!("{e:?}")))
                },
            )
            .expect("verified read succeeds");
        (candidate, stats, slab)
    }

    #[test]
    fn pure_attention_entry_round_trips_through_lookup_read_and_scatter() {
        let dir = tempfile::tempdir().unwrap();
        let (mut cache, _) = KvDisk::open(&dir.path().join("c"), 1 << 30, &test_load()).unwrap();

        let layout = SlabLayout {
            objects: vec![
                vec![
                    Run {
                        slab: 0,
                        bytes: 4_096,
                    },
                    Run {
                        slab: 32_768,
                        bytes: 2_048,
                    },
                ],
                vec![Run {
                    slab: 8_192,
                    bytes: 6_144,
                }],
                vec![
                    Run {
                        slab: 16_384,
                        bytes: 5_120,
                    },
                    Run {
                        slab: 40_960,
                        bytes: 1_024,
                    },
                ],
                vec![Run {
                    slab: 24_576,
                    bytes: 7_168,
                }],
            ],
            roles: vec![ObjectRole::Pages; 4],
        };
        let slab_len = 42_000;
        let mut expected_slab = vec![0u8; slab_len];
        for (idx, run) in layout.flat().iter().enumerate() {
            let bytes = pattern_bytes(run.bytes, 10 + idx as u8);
            expected_slab[run.slab..run.slab + run.bytes].copy_from_slice(&bytes);
        }

        let key = make_tokens(1_025, 11);
        let event = write_from_slab(
            &mut cache,
            key.clone(),
            Capture::Tip,
            &layout,
            &expected_slab,
        )
        .expect("begin_write succeeds");
        assert!(matches!(
            event,
            WriteEvent::Done {
                positions: 1_024,
                ..
            }
        ));

        let mut prompt = key.clone();
        prompt.extend([99_001, 99_002]);
        let (candidate, stats, got_slab) = read_to_slab(&mut cache, &prompt, &layout, slab_len);
        assert_eq!(candidate.key_len, key.len());
        assert_eq!(stats.bytes, layout.object_bytes().iter().sum::<u64>());
        assert_eq!(got_slab, expected_slab);
    }

    #[test]
    fn begin_write_rejects_fixed_state_after_pages_and_invalid_page_chunks() {
        let dir = tempfile::tempdir().unwrap();
        let (mut cache, _) = KvDisk::open(&dir.path().join("c"), 1 << 30, &test_load()).unwrap();

        let fixed_after_pages = WriteSpec {
            tokens: make_tokens(1_025, 1),
            capture: Capture::Tip,
            object_bytes: vec![4_096, 4_096],
            object_roles: vec![
                ObjectRole::Pages,
                ObjectRole::FixedState { kind: "deltanet" },
            ],
            reused_objects: Vec::new(),
        };
        assert_eq!(
            cache.begin_write(fixed_after_pages).unwrap_err(),
            WriteSkip::Invalid
        );

        let bad_chunks = [
            ObjectRole::PageChunk {
                layer: 0,
                first_pos: 0,
                valid_rows: 0,
            },
            ObjectRole::PageChunk {
                layer: 0,
                first_pos: 128,
                valid_rows: 256,
            },
            ObjectRole::PageChunk {
                layer: 0,
                first_pos: 0,
                valid_rows: 300,
            },
            ObjectRole::PageChunk {
                layer: 0,
                first_pos: 768,
                valid_rows: 512,
            },
        ];
        for role in bad_chunks {
            let spec = WriteSpec {
                tokens: make_tokens(1_025, 2),
                capture: Capture::Tip,
                object_bytes: vec![4_096],
                object_roles: vec![role],
                reused_objects: Vec::new(),
            };
            assert_eq!(cache.begin_write(spec).unwrap_err(), WriteSkip::Invalid);
        }
    }

    #[test]
    fn intra_entry_identical_objects_deduplicate_and_restore_every_layer() {
        let dir = tempfile::tempdir().unwrap();
        let cache_dir = dir.path().join("c");
        let (mut cache, _) = KvDisk::open(&cache_dir, 1 << 30, &test_load()).unwrap();

        let layer0 = pattern_bytes(12_288, 1);
        let shared = pattern_bytes(12_288, 77);
        let layer2 = pattern_bytes(12_288, 3);
        let layout = SlabLayout {
            objects: vec![
                vec![Run {
                    slab: 0,
                    bytes: 12_288,
                }],
                vec![Run {
                    slab: 12_288,
                    bytes: 12_288,
                }],
                vec![Run {
                    slab: 24_576,
                    bytes: 12_288,
                }],
                vec![Run {
                    slab: 36_864,
                    bytes: 12_288,
                }],
            ],
            roles: vec![ObjectRole::Pages; 4],
        };
        let mut expected_slab = Vec::with_capacity(49_152);
        expected_slab.extend_from_slice(&layer0);
        expected_slab.extend_from_slice(&shared);
        expected_slab.extend_from_slice(&layer2);
        expected_slab.extend_from_slice(&shared);

        let key = make_tokens(1_025, 21);
        let event = write_from_slab(
            &mut cache,
            key.clone(),
            Capture::Tip,
            &layout,
            &expected_slab,
        )
        .expect("begin_write succeeds");
        assert!(matches!(
            event,
            WriteEvent::Done {
                positions: 1_024,
                ..
            }
        ));

        let (disk_objects, _) = cache.shared.root.list_objects().unwrap();
        assert_eq!(
            disk_objects.len(),
            3,
            "identical layer objects must share one file on disk"
        );
        let report = cache.verify_index_consistency().unwrap();
        assert_eq!(
            report,
            IndexConsistencyReport {
                verified_entries: 1,
                dropped_stale_entries: 0,
                missing_objects: 0,
                removed_orphan_objects: 0,
            }
        );

        let mut prompt = key.clone();
        prompt.push(42_424);
        let (_, stats, got_slab) = read_to_slab(&mut cache, &prompt, &layout, expected_slab.len());
        assert_eq!(stats.bytes, 3 * 12_288);
        assert_eq!(got_slab, expected_slab);

        drop(cache);
        let (mut reopened, open_report) = KvDisk::open(&cache_dir, 1 << 30, &test_load()).unwrap();
        assert_eq!(open_report.entries, 1);
        assert_eq!(open_report.dropped, 0);
        assert_eq!(open_report.orphans, 0);
        let (_, _, reopened_slab) =
            read_to_slab(&mut reopened, &prompt, &layout, expected_slab.len());
        assert_eq!(reopened_slab, expected_slab);
    }

    #[test]
    fn multi_turn_comb_frames_deduplicate_and_survive_earlier_turn_eviction() {
        let dir = tempfile::tempdir().unwrap();
        let (mut cache, _) = KvDisk::open(&dir.path().join("c"), 1 << 30, &test_load()).unwrap();

        let fixed_bytes = 4_096usize;
        let row_bytes = 32usize;
        let frame_rows = 1_024usize;
        let frame_bytes = frame_rows * row_bytes;

        let build_turn = |rows: usize, fixed_seed: u8| -> (SlabLayout, Vec<u8>) {
            let frames_per_layer = rows.div_ceil(frame_rows);
            let total_bytes = fixed_bytes + 2 * frames_per_layer * frame_bytes;
            let mut slab = vec![0u8; total_bytes];
            slab[..fixed_bytes].copy_from_slice(&pattern_bytes(fixed_bytes, fixed_seed));
            let mut cursor = fixed_bytes;
            let mut layout = SlabLayout {
                objects: vec![vec![Run {
                    slab: 0,
                    bytes: fixed_bytes,
                }]],
                roles: vec![ObjectRole::FixedState { kind: "deltanet" }],
            };
            for layer in 0..2u32 {
                layout
                    .push_framed_linear_layer(layer, rows, frame_rows, |first_pos, valid_rows| {
                        let len = valid_rows * row_bytes;
                        let frame_idx = first_pos / frame_rows;
                        let seed = (layer as u8).wrapping_mul(17).wrapping_add(frame_idx as u8);
                        slab[cursor..cursor + len].copy_from_slice(&pattern_bytes(len, seed));
                        let run = Run {
                            slab: cursor,
                            bytes: len,
                        };
                        cursor += len;
                        Ok(vec![run])
                    })
                    .unwrap();
            }
            assert_eq!(cursor, total_bytes);
            (layout, slab)
        };

        // Turn 1 (Periodic) at p = 2,048: 1 fixed + 2 layers x 2 frames = 5 objects.
        let turn1_tokens = make_tokens(2_049, 100);
        let (t1_layout, t1_slab) = build_turn(2_048, 1);
        let t1_event = write_from_slab(
            &mut cache,
            turn1_tokens.clone(),
            Capture::Periodic,
            &t1_layout,
            &t1_slab,
        )
        .expect("turn 1 begins");
        assert!(matches!(
            t1_event,
            WriteEvent::Done {
                positions: 2_048,
                ..
            }
        ));

        // Turn 2 (Tip) extending the same prefix to p = 3,072: first 2 frames per layer match Turn 1.
        let mut turn2_tokens = turn1_tokens.clone();
        turn2_tokens.extend((0..1_024u32).map(|i| 500_000 + i));
        let (t2_layout, t2_slab) = build_turn(3_072, 2);
        let t2_event = write_from_slab(
            &mut cache,
            turn2_tokens.clone(),
            Capture::Tip,
            &t2_layout,
            &t2_slab,
        )
        .expect("turn 2 begins");
        assert!(matches!(
            t2_event,
            WriteEvent::Done {
                positions: 3_072,
                ..
            }
        ));

        assert_eq!(cache.entry_count(), 2);
        // Shared first 2 frames x 2 layers (4 frame objects) are charged once across both entries.
        let manifest_sum: u64 = {
            let state = cache.shared.lock();
            state.records.iter().map(|r| r.manifest_bytes).sum()
        };
        let expected_unique_objects = 2 * fixed_bytes as u64 + 6 * frame_bytes as u64;
        assert_eq!(cache.used_bytes(), manifest_sum + expected_unique_objects);

        // Evict Turn 1 (oldest) and verify Turn 2 retains all shared frames and reads back exact.
        {
            let mut state = cache.shared.lock();
            state.quota = state.used() - 1;
            assert!(cache.shared.evict_for(&mut state, 0));
        }
        assert_eq!(cache.entry_count(), 1);
        assert!(!cache.has_exact(&turn1_tokens));
        assert!(cache.has_exact(&turn2_tokens));

        let mut prompt = turn2_tokens.clone();
        prompt.extend([700_001, 700_002]);
        let (candidate, stats, got_t2_slab) =
            read_to_slab(&mut cache, &prompt, &t2_layout, t2_slab.len());
        assert_eq!(candidate.key_len, turn2_tokens.len());
        assert_eq!(stats.bytes, t2_slab.len() as u64);
        assert_eq!(got_t2_slab, t2_slab);
    }

    #[test]
    fn incremental_reused_page_chunks_skip_nvme_writes_pin_against_eviction_and_fail_closed() {
        let dir = tempfile::tempdir().unwrap();
        let cache_dir = dir.path().join("c");
        let (mut cache, _) = KvDisk::open(&cache_dir, 1 << 30, &test_load()).unwrap();

        let fixed_bytes = 4_096usize;
        let row_bytes = 32usize;
        let frame_rows = 1_024usize;
        let frame_bytes = frame_rows * row_bytes;

        let build_turn = |rows: usize, fixed_seed: u8| -> (SlabLayout, Vec<u8>) {
            let frames_per_layer = rows.div_ceil(frame_rows);
            let total_bytes = fixed_bytes + 2 * frames_per_layer * frame_bytes;
            let mut slab = vec![0u8; total_bytes];
            slab[..fixed_bytes].copy_from_slice(&pattern_bytes(fixed_bytes, fixed_seed));
            let mut cursor = fixed_bytes;
            let mut layout = SlabLayout {
                objects: vec![vec![Run {
                    slab: 0,
                    bytes: fixed_bytes,
                }]],
                roles: vec![ObjectRole::FixedState { kind: "deltanet" }],
            };
            for layer in 0..2u32 {
                layout
                    .push_framed_linear_layer(layer, rows, frame_rows, |first_pos, valid_rows| {
                        let len = valid_rows * row_bytes;
                        let frame_idx = first_pos / frame_rows;
                        let seed = (layer as u8).wrapping_mul(17).wrapping_add(frame_idx as u8);
                        slab[cursor..cursor + len].copy_from_slice(&pattern_bytes(len, seed));
                        let run = Run {
                            slab: cursor,
                            bytes: len,
                        };
                        cursor += len;
                        Ok(vec![run])
                    })
                    .unwrap();
            }
            (layout, slab)
        };

        // Turn 1 at p = 2,048: 1 fixed + 4 frames.
        let turn1_tokens = make_tokens(2_049, 200);
        let (t1_layout, t1_slab) = build_turn(2_048, 10);
        let t1_ev = write_from_slab(
            &mut cache,
            turn1_tokens.clone(),
            Capture::Periodic,
            &t1_layout,
            &t1_slab,
        )
        .unwrap();
        assert!(matches!(
            t1_ev,
            WriteEvent::Done {
                positions: 2_048,
                ..
            }
        ));

        // Turn 2 at p = 3,072: reuse all 4 immutable frames from Turn 1, send ONLY fixed + 2 new frames!
        let mut turn2_tokens = turn1_tokens.clone();
        turn2_tokens.extend((0..1_024u32).map(|i| 800_000 + i));
        let (t2_layout, t2_slab) = build_turn(3_072, 20);
        let reusable = cache.reusable_page_chunks(&turn2_tokens);
        assert_eq!(
            reusable.len(),
            4,
            "must discover all 4 full frames from Turn 1"
        );

        let obj_bytes = t2_layout.object_bytes();
        let reused_objects: Vec<Option<Dependency>> = t2_layout
            .roles
            .iter()
            .enumerate()
            .map(|(idx, role)| match *role {
                ObjectRole::PageChunk {
                    layer,
                    first_pos,
                    valid_rows,
                } => reusable
                    .get(&(layer, first_pos, valid_rows))
                    .filter(|d| d.file_bytes == obj_bytes[idx])
                    .cloned(),
                _ => None,
            })
            .collect();
        assert_eq!(
            reused_objects.iter().filter(|d| d.is_some()).count(),
            4,
            "4 of 6 frame objects reused"
        );

        let spec = WriteSpec {
            tokens: turn2_tokens.clone(),
            capture: Capture::Tip,
            object_bytes: obj_bytes,
            object_roles: t2_layout.roles.clone(),
            reused_objects: reused_objects.clone(),
        };
        let job = cache
            .begin_write(spec)
            .expect("incremental begin_write succeeds");
        // Send ONLY the non-reused objects (fixed + 2 new tail frames).
        let mut delta_payload = Vec::new();
        for (idx, runs) in t2_layout.objects.iter().enumerate() {
            if reused_objects[idx].is_none() {
                for run in runs {
                    delta_payload.extend_from_slice(&t2_slab[run.slab..run.slab + run.bytes]);
                }
            }
        }
        assert_eq!(delta_payload.len(), fixed_bytes + 2 * frame_bytes);
        for chunk in delta_payload.chunks(4_096) {
            let mut chunk = chunk.to_vec();
            loop {
                match cache.push(&job, chunk) {
                    Push::Sent => break,
                    Push::Full(back) => {
                        chunk = back;
                        std::thread::sleep(Duration::from_millis(1));
                    }
                    Push::Dead => panic!("writer stopped"),
                }
            }
        }
        assert!(cache.wait_idle(Duration::from_secs(60)));
        let events = cache.poll();
        assert_eq!(events.len(), 1);
        match events[0] {
            WriteEvent::Done {
                positions,
                bytes,
                written_bytes,
                ..
            } => {
                assert_eq!(positions, 3_072);
                assert!(
                    written_bytes < bytes / 2,
                    "physical written_bytes ({written_bytes}) must be < 50% of logical bytes ({bytes})"
                );
            }
            ref other => panic!("expected Done, got {other:?}"),
        }

        // Reopen from disk and verify Turn 2 restores bit-for-bit even after evicting Turn 1.
        {
            let mut state = cache.shared.lock();
            state.quota = state.used() - 1;
            assert!(cache.shared.evict_for(&mut state, 0));
        }
        drop(cache);
        let (mut reopened, report) = KvDisk::open(&cache_dir, 1 << 30, &test_load()).unwrap();
        assert_eq!(report.entries, 1);
        assert_eq!(report.dropped, 0);
        let mut prompt = turn2_tokens.clone();
        prompt.push(999_999);
        let (_, _, got_slab) = read_to_slab(&mut reopened, &prompt, &t2_layout, t2_slab.len());
        assert_eq!(got_slab, t2_slab);

        // Fail-closed: bogus missing dependency in `reused_objects` is refused with WriteSkip::Invalid.
        let mut bad_reused = reused_objects;
        for slot in &mut bad_reused {
            if let Some(dep) = slot.as_mut() {
                dep.id = H64([0xAB; 32]);
                break;
            }
        }
        let mut turn3_tokens = turn2_tokens.clone();
        turn3_tokens.push(888_888);
        let bad_spec = WriteSpec {
            tokens: turn3_tokens,
            capture: Capture::Tip,
            object_bytes: t2_layout.object_bytes(),
            object_roles: t2_layout.roles.clone(),
            reused_objects: bad_reused,
        };
        assert_eq!(
            reopened.begin_write(bad_spec).unwrap_err(),
            WriteSkip::Invalid,
            "missing reused dependency must fail closed"
        );
    }

    #[test]
    fn corrupt_shared_page_chunk_purges_all_referencing_entries_and_self_repairs() {
        let dir = tempfile::tempdir().unwrap();
        let cache_dir = dir.path().join("kv-corrupt-shared");
        let (mut cache, _) = KvDisk::open(&cache_dir, 1 << 30, &test_load()).unwrap();

        let fixed_bytes = 4_096usize;
        let row_bytes = 32usize;
        let frame_rows = 1_024usize;
        let frame_bytes = frame_rows * row_bytes;

        let build_turn = |rows: usize, fixed_seed: u8| -> (SlabLayout, Vec<u8>) {
            let frames_per_layer = rows.div_ceil(frame_rows);
            let total_bytes = fixed_bytes + 2 * frames_per_layer * frame_bytes;
            let mut slab = vec![0u8; total_bytes];
            slab[..fixed_bytes].copy_from_slice(&pattern_bytes(fixed_bytes, fixed_seed));
            let mut cursor = fixed_bytes;
            let mut layout = SlabLayout {
                objects: vec![vec![Run {
                    slab: 0,
                    bytes: fixed_bytes,
                }]],
                roles: vec![ObjectRole::FixedState { kind: "deltanet" }],
            };
            for layer in 0..2u32 {
                layout
                    .push_framed_linear_layer(layer, rows, frame_rows, |first_pos, valid_rows| {
                        let len = valid_rows * row_bytes;
                        let frame_idx = first_pos / frame_rows;
                        let seed = (layer as u8).wrapping_mul(17).wrapping_add(frame_idx as u8);
                        slab[cursor..cursor + len].copy_from_slice(&pattern_bytes(len, seed));
                        let run = Run {
                            slab: cursor,
                            bytes: len,
                        };
                        cursor += len;
                        Ok(vec![run])
                    })
                    .unwrap();
            }
            (layout, slab)
        };

        let turn1_tokens = make_tokens(2_049, 300);
        let (t1_layout, t1_slab) = build_turn(2_048, 0x11);
        write_from_slab(
            &mut cache,
            turn1_tokens.clone(),
            Capture::Periodic,
            &t1_layout,
            &t1_slab,
        )
        .unwrap();

        let mut turn2_tokens = turn1_tokens.clone();
        turn2_tokens.extend((0..1_024u32).map(|i| 800_000 + i));
        let (t2_layout, t2_slab) = build_turn(3_072, 0x22);
        let reusable = cache.reusable_page_chunks(&turn2_tokens);
        let shared_dep = reusable
            .get(&(0, 0, frame_rows as u64))
            .expect("frame 0 layer 0 must be reusable")
            .clone();
        write_from_slab(
            &mut cache,
            turn2_tokens.clone(),
            Capture::Tip,
            &t2_layout,
            &t2_slab,
        )
        .unwrap();
        assert_eq!(cache.entry_count(), 2);

        // Corrupt the shared frame-0 object file on disk.
        let corrupt_path = cache.shared.root.object_path(&shared_dep.id);
        assert!(corrupt_path.is_file());
        let mut raw = std::fs::read(&corrupt_path).unwrap();
        let mid = raw.len() / 2;
        raw[mid] ^= 0xFF;
        std::fs::write(&corrupt_path, &raw).unwrap();

        // Reading Turn 2 must fail closed with Corrupt, purge BOTH Turn 2 and Turn 1 (which also
        // depends on the corrupt shared chunk), and unlink the damaged object file.
        let mut prompt = turn2_tokens.clone();
        prompt.push(999_999);
        let cand = cache.lookup(&prompt).expect("turn 2 present");
        let mut dst = vec![0u8; t2_slab.len()];
        let mut put = |offset: usize, bytes: &[u8]| -> Result<(), EngError> {
            dst[offset..offset + bytes.len()].copy_from_slice(bytes);
            Ok(())
        };
        let err = cache
            .read(
                &cand,
                &prompt,
                &t2_layout.object_bytes(),
                &mut |object, offset, bytes| {
                    t2_layout
                        .scatter(object, offset, bytes, &mut put)
                        .map_err(|e| DiskMiss::Refused(format!("{e:?}")))
                },
            )
            .unwrap_err();
        assert!(matches!(err, DiskMiss::Corrupt(_)));
        assert!(
            cache.lookup(&prompt).is_none(),
            "every entry referencing the corrupt shared chunk must be purged"
        );
        assert_eq!(cache.entry_count(), 0);
        assert!(
            cache.reusable_page_chunks(&turn2_tokens).is_empty(),
            "corrupt shared chunk must never be offered for incremental reuse"
        );
        assert!(
            !corrupt_path.exists(),
            "corrupt shared object file must be unlinked so self-repair can rewrite it"
        );

        // Self-repair: rewriting Turn 2 succeeds cleanly and restores bit-for-bit on restart.
        let repaired = write_from_slab(
            &mut cache,
            turn2_tokens.clone(),
            Capture::Tip,
            &t2_layout,
            &t2_slab,
        )
        .unwrap();
        assert!(matches!(
            repaired,
            WriteEvent::Done {
                positions: 3_072,
                ..
            }
        ));
        drop(cache);
        let (mut reopened, report) = KvDisk::open(&cache_dir, 1 << 30, &test_load()).unwrap();
        assert_eq!(report.entries, 1);
        let (_, _, got_slab) = read_to_slab(&mut reopened, &prompt, &t2_layout, t2_slab.len());
        assert_eq!(got_slab, t2_slab);
    }

    #[test]
    fn concurrent_readers_on_corrupt_shared_page_chunk_defer_and_complete_purge_on_cancel() {
        let dir = tempfile::tempdir().unwrap();
        let cache_dir = dir.path().join("kv-corrupt-concurrent");
        let (mut cache, _) = KvDisk::open(&cache_dir, 1 << 30, &test_load()).unwrap();

        let fixed_bytes = 4_096usize;
        let row_bytes = 32usize;
        let frame_rows = 1_024usize;
        let frame_bytes = frame_rows * row_bytes;

        let build_turn = |rows: usize, fixed_seed: u8| -> (SlabLayout, Vec<u8>) {
            let frames_per_layer = rows.div_ceil(frame_rows);
            let total_bytes = fixed_bytes + 2 * frames_per_layer * frame_bytes;
            let mut slab = vec![0u8; total_bytes];
            slab[..fixed_bytes].copy_from_slice(&pattern_bytes(fixed_bytes, fixed_seed));
            let mut cursor = fixed_bytes;
            let mut layout = SlabLayout {
                objects: vec![vec![Run {
                    slab: 0,
                    bytes: fixed_bytes,
                }]],
                roles: vec![ObjectRole::FixedState { kind: "deltanet" }],
            };
            for layer in 0..2u32 {
                layout
                    .push_framed_linear_layer(layer, rows, frame_rows, |first_pos, valid_rows| {
                        let len = valid_rows * row_bytes;
                        let frame_idx = first_pos / frame_rows;
                        let seed = (layer as u8).wrapping_mul(17).wrapping_add(frame_idx as u8);
                        slab[cursor..cursor + len].copy_from_slice(&pattern_bytes(len, seed));
                        let run = Run {
                            slab: cursor,
                            bytes: len,
                        };
                        cursor += len;
                        Ok(vec![run])
                    })
                    .unwrap();
            }
            (layout, slab)
        };

        let turn1_tokens = make_tokens(2_049, 400);
        let (t1_layout, t1_slab) = build_turn(2_048, 0x31);
        write_from_slab(
            &mut cache,
            turn1_tokens.clone(),
            Capture::Periodic,
            &t1_layout,
            &t1_slab,
        )
        .unwrap();

        let mut turn2_tokens = turn1_tokens.clone();
        turn2_tokens.extend((0..1_024u32).map(|i| 900_000 + i));
        let (t2_layout, t2_slab) = build_turn(3_072, 0x42);
        let shared_dep = cache
            .reusable_page_chunks(&turn2_tokens)
            .get(&(0, 0, frame_rows as u64))
            .expect("shared frame 0")
            .clone();
        write_from_slab(
            &mut cache,
            turn2_tokens.clone(),
            Capture::Tip,
            &t2_layout,
            &t2_slab,
        )
        .unwrap();

        // Corrupt shared frame-0 on disk while Reader 1 holds Turn 1 pinned in `state.reading`.
        let corrupt_path = cache.shared.root.object_path(&shared_dep.id);
        let mut raw = std::fs::read(&corrupt_path).unwrap();
        raw[0] ^= 0xFF;
        std::fs::write(&corrupt_path, &raw).unwrap();

        let mut prompt1 = turn1_tokens.clone();
        prompt1.push(777_001);
        let mut prompt2 = turn2_tokens.clone();
        prompt2.push(777_002);
        let cand1 = cache.lookup(&prompt1).expect("turn 1");
        let cand2 = cache.lookup(&prompt2).expect("turn 2");

        // Simulate concurrent Reader 1 actively streaming Turn 1 while Reader 2 hits Corrupt.
        {
            let mut state = cache.shared.lock();
            *state.reading.entry(cand1.sha.0).or_insert(0) += 1;
        }
        let mut dst2 = vec![0u8; t2_slab.len()];
        let mut put2 = |offset: usize, bytes: &[u8]| -> Result<(), EngError> {
            dst2[offset..offset + bytes.len()].copy_from_slice(bytes);
            Ok(())
        };
        let err2 = cache
            .read(
                &cand2,
                &prompt2,
                &t2_layout.object_bytes(),
                &mut |object, offset, bytes| {
                    t2_layout
                        .scatter(object, offset, bytes, &mut put2)
                        .map_err(|e| DiskMiss::Refused(format!("{e:?}")))
                },
            )
            .unwrap_err();
        assert!(matches!(err2, DiskMiss::Corrupt(_)));
        // Turn 2 is removed immediately, while Turn 1 remains protected until Reader 1 releases,
        // and the corrupt chunk is recorded in `deferred_corrupt_objects`.
        assert_eq!(cache.entry_count(), 1);
        assert!(corrupt_path.exists());
        assert!(
            cache
                .shared
                .lock()
                .deferred_corrupt_objects
                .contains(&shared_dep.id)
        );

        // Now Reader 1 is cancelled before reading the corrupt chunk (`Err(DiskMiss::Refused)`).
        // Even on cancellation, releasing `state.reading` must drain deferred purges, remove Turn 1,
        // and unlink the damaged shared object file so self-repair succeeds cleanly.
        let cancelled = Arc::new(AtomicBool::new(true));
        let mut dst1 = vec![0u8; t1_slab.len()];
        let mut put1 = |offset: usize, bytes: &[u8]| -> Result<(), EngError> {
            dst1[offset..offset + bytes.len()].copy_from_slice(bytes);
            Ok(())
        };
        // Remove our simulated extra hold so `read_entry_into` drops `reading[cand1]` to 0.
        {
            let mut state = cache.shared.lock();
            state.reading.remove(&cand1.sha.0);
        }
        let err1 = read_entry_into(
            &cache.shared,
            &mut cache.rings,
            &cand1,
            &prompt1,
            &t1_layout.object_bytes(),
            Some(&cancelled),
            None,
            &mut |object, offset, bytes| {
                t1_layout
                    .scatter(object, offset, bytes, &mut put1)
                    .map_err(|e| DiskMiss::Refused(format!("{e:?}")))
            },
        )
        .unwrap_err();
        assert!(matches!(err1, DiskMiss::Refused(_)));
        assert_eq!(
            cache.entry_count(),
            0,
            "deferred purge must remove Turn 1 when cancelled concurrent reader exits"
        );
        assert!(
            !corrupt_path.exists(),
            "deferred purge must unlink corrupt shared chunk once no reader holds it"
        );
        assert!(cache.shared.lock().deferred_corrupt_objects.is_empty());

        // Self-repair rewrite succeeds and restores bit-for-bit.
        write_from_slab(
            &mut cache,
            turn2_tokens.clone(),
            Capture::Tip,
            &t2_layout,
            &t2_slab,
        )
        .unwrap();
        let (_, _, got) = read_to_slab(&mut cache, &prompt2, &t2_layout, t2_slab.len());
        assert_eq!(got, t2_slab);
    }

    #[test]
    fn interrupted_repair_unread_corrupt_object_and_staging_leftovers_self_heal() {
        let dir = tempfile::tempdir().unwrap();
        let cache_dir = dir.path().join("kv-interrupted-repair");
        let (mut cache, _) = KvDisk::open(&cache_dir, 1 << 30, &test_load()).unwrap();

        let fixed_bytes = 4_096usize;
        let row_bytes = 32usize;
        let frame_rows = 1_024usize;
        let frame_bytes = frame_rows * row_bytes;
        let mut slab = vec![0u8; fixed_bytes + frame_bytes];
        slab[..fixed_bytes].copy_from_slice(&pattern_bytes(fixed_bytes, 0x55));
        slab[fixed_bytes..].copy_from_slice(&pattern_bytes(frame_bytes, 0x66));
        let layout = SlabLayout {
            objects: vec![
                vec![Run {
                    slab: 0,
                    bytes: fixed_bytes,
                }],
                vec![Run {
                    slab: fixed_bytes,
                    bytes: frame_bytes,
                }],
            ],
            roles: vec![
                ObjectRole::FixedState { kind: "deltanet" },
                ObjectRole::PageChunk {
                    layer: 0,
                    first_pos: 0,
                    valid_rows: frame_rows as u64,
                },
            ],
        };
        let tokens = make_tokens(1_025, 500);
        write_from_slab(&mut cache, tokens.clone(), Capture::Tip, &layout, &slab).unwrap();

        // Corrupt the installed frame object on disk WITHOUT reading it first, leave a torn
        // `.part` staging file, and drop an unreferenced orphan object (simulating SIGKILL).
        let frame_id = cache.shared.lock().records[0].objects[1].0;
        let frame_path = cache.shared.root.object_path(&frame_id);
        let mut raw = std::fs::read(&frame_path).unwrap();
        let mid = raw.len() / 2;
        raw[mid] ^= 0xFF;
        std::fs::write(&frame_path, &raw).unwrap();

        let stray_part = cache_dir.join("staging").join("crash_leftover.part");
        let orphan_obj = cache_dir
            .join("objects")
            .join(format!("{}.bin", H64([0xEE; 32])));
        {
            use std::io::Write;
            #[cfg(unix)]
            use std::os::unix::fs::OpenOptionsExt;
            let mut opts = std::fs::OpenOptions::new();
            opts.write(true).create_new(true);
            #[cfg(unix)]
            opts.mode(0o600);
            opts.open(&stray_part)
                .unwrap()
                .write_all(b"partial-write-before-sigkill")
                .unwrap();
            opts.open(&orphan_obj)
                .unwrap()
                .write_all(b"orphan-after-crash")
                .unwrap();
        }
        drop(cache);

        // Reopen sweeps staging leftovers and unreferenced orphan objects cleanly.
        let (mut reopened, report) = KvDisk::open(&cache_dir, 1 << 30, &test_load()).unwrap();
        assert!(!stray_part.exists(), "staging leftover must be swept");
        assert!(!orphan_obj.exists(), "orphan object must be cleaned");
        assert_eq!(report.orphans, 1);

        // Writing a new entry whose content hashes to the same `frame_id` must atomically replace
        // the unread corrupt object via `ObjectWriter::finish` instead of failing forever.
        let mut tokens2 = make_tokens(1_025, 600);
        let mut slab2 = slab.clone();
        slab2[..fixed_bytes].copy_from_slice(&pattern_bytes(fixed_bytes, 0x77));
        write_from_slab(
            &mut reopened,
            tokens2.clone(),
            Capture::Tip,
            &layout,
            &slab2,
        )
        .unwrap();
        tokens2.push(999_001);
        let (_, _, got) = read_to_slab(&mut reopened, &tokens2, &layout, slab2.len());
        assert_eq!(got, slab2);
    }

    #[test]
    fn lcp_forked_turns_reuse_immutable_page_chunks_up_to_divergence_point() {
        let dir = tempfile::tempdir().unwrap();
        let cache_dir = dir.path().join("kv-lcp-fork");
        let (mut cache, _) = KvDisk::open(&cache_dir, 1 << 30, &test_load()).unwrap();

        let fixed_bytes = 4_096usize;
        let row_bytes = 32usize;
        let frame_rows = 1_024usize;

        let build_turn = |rows: usize, fixed_seed: u8, tail_seed: u8| -> (SlabLayout, Vec<u8>) {
            let total_bytes = fixed_bytes + rows * row_bytes;
            let mut slab = vec![0u8; total_bytes];
            slab[..fixed_bytes].copy_from_slice(&pattern_bytes(fixed_bytes, fixed_seed));
            let mut cursor = fixed_bytes;
            let mut layout = SlabLayout {
                objects: vec![vec![Run {
                    slab: 0,
                    bytes: fixed_bytes,
                }]],
                roles: vec![ObjectRole::FixedState { kind: "deltanet" }],
            };
            layout
                .push_framed_linear_layer(0, rows, frame_rows, |first_pos, valid_rows| {
                    let len = valid_rows * row_bytes;
                    let seed = if first_pos < 2_048 {
                        (first_pos / frame_rows) as u8 + 10
                    } else {
                        tail_seed
                    };
                    slab[cursor..cursor + len].copy_from_slice(&pattern_bytes(len, seed));
                    let run = Run {
                        slab: cursor,
                        bytes: len,
                    };
                    cursor += len;
                    Ok(vec![run])
                })
                .unwrap();
            (layout, slab)
        };

        // Turn 1: 2,048 shared prefix tokens + 32-token divergent question tail (total 2,080 pos).
        let shared_prefix = make_tokens(2_048, 1_000);
        let mut turn1_tokens = shared_prefix.clone();
        turn1_tokens.extend((0..33u32).map(|i| 500_000 + i));
        let (t1_layout, t1_slab) = build_turn(2_080, 0x11, 0xAA);
        write_from_slab(&mut cache, turn1_tokens, Capture::Tip, &t1_layout, &t1_slab).unwrap();

        // Turn 2: SAME 2,048 shared prefix + different continuation (diverges at position 2,048!).
        let mut turn2_tokens = shared_prefix;
        turn2_tokens.extend((0..1_025u32).map(|i| 700_000 + i));
        let reusable = cache.reusable_page_chunks(&turn2_tokens);
        assert_eq!(
            reusable.len(),
            2,
            "both full frames [0..1024) and [1024..2048) before divergence must be reusable"
        );
        assert!(reusable.contains_key(&(0, 0, 1_024)));
        assert!(reusable.contains_key(&(0, 1_024, 1_024)));
        assert!(
            !reusable.keys().any(|&(_, first, _)| first >= 2_048),
            "partial frame past divergence must never be reused"
        );
    }

    #[test]
    fn mixed_pages_and_page_chunk_layout_avoids_layer_collision_and_reuses_full_chunks() {
        let dir = tempfile::tempdir().unwrap();
        let cache_dir = dir.path().join("kv-mixed-swa-full");
        let (mut cache, _) = KvDisk::open(&cache_dir, 1 << 30, &test_load()).unwrap();

        let swa_bytes = 2_048usize;
        let row_bytes = 16usize;
        let frame_rows = 1_024usize;

        // Mirrors Flint's interleaved layout: SWA layers (`ObjectRole::Pages`) mixed with
        // full-attention layers (`ObjectRole::PageChunk` at visit indices 0 and 3).
        let build_mixed =
            |rows: usize, swa_seed: u8, full_tail_seed: u8| -> (SlabLayout, Vec<u8>) {
                let mut slab = Vec::new();
                let mut layout = SlabLayout {
                    objects: Vec::new(),
                    roles: Vec::new(),
                };
                // Layer 0 (full) -> PageChunk layer=0
                let full0_base = slab.len();
                slab.resize(full0_base + rows * row_bytes, 0);
                layout
                    .push_framed_linear_layer(0, rows, frame_rows, |first_pos, valid_rows| {
                        let len = valid_rows * row_bytes;
                        let off = full0_base + first_pos * row_bytes;
                        let seed = if first_pos < 1_024 {
                            0x10
                        } else {
                            full_tail_seed
                        };
                        slab[off..off + len].copy_from_slice(&pattern_bytes(len, seed));
                        Ok(vec![Run {
                            slab: off,
                            bytes: len,
                        }])
                    })
                    .unwrap();
                // Layers 1..=2 (SWA K+V = 4 `ObjectRole::Pages` objects -> pages=0,1,2,3!).
                // Without WHOLE_LAYER_PAGE_FLAG, pages=0 and pages=3 would collide with full layers
                // 0 and 3 at `p == frame_rows == 1_024`!
                for s in 0..4u8 {
                    let off = slab.len();
                    slab.extend_from_slice(&pattern_bytes(swa_bytes, swa_seed.wrapping_add(s)));
                    layout.objects.push(vec![Run {
                        slab: off,
                        bytes: swa_bytes,
                    }]);
                    layout.roles.push(ObjectRole::Pages);
                }
                // Layer 3 (full) -> PageChunk layer=3
                let full3_base = slab.len();
                slab.resize(full3_base + rows * row_bytes, 0);
                layout
                    .push_framed_linear_layer(3, rows, frame_rows, |first_pos, valid_rows| {
                        let len = valid_rows * row_bytes;
                        let off = full3_base + first_pos * row_bytes;
                        let seed = if first_pos < 1_024 {
                            0x30
                        } else {
                            full_tail_seed.wrapping_add(1)
                        };
                        slab[off..off + len].copy_from_slice(&pattern_bytes(len, seed));
                        Ok(vec![Run {
                            slab: off,
                            bytes: len,
                        }])
                    })
                    .unwrap();
                (layout, slab)
            };

        // Turn 1 at exact frame boundary (`p = 1_024 == frame_rows`), where `ObjectRole::Pages`
        // also has `first_pos = 0, valid_rows = 1_024`.
        let t1_tokens = make_tokens(1_025, 100);
        let (t1_layout, t1_slab) = build_mixed(1_024, 0xA0, 0x50);
        write_from_slab(&mut cache, t1_tokens, Capture::Tip, &t1_layout, &t1_slab).unwrap();

        // Turn 2 extends to `p = 2_048` with fresh SWA bytes (`0xB0`) and tail full frames (`0x60`).
        let mut t2_tokens = make_tokens(2_049, 100);
        let (t2_layout, t2_slab) = build_mixed(2_048, 0xB0, 0x60);
        let reusable = cache.reusable_page_chunks(&t2_tokens);
        assert_eq!(
            reusable.len(),
            2,
            "only the 2 full-layer PageChunks (layers 0 and 3) may be reusable; SWA Pages must not collide"
        );
        assert!(reusable.contains_key(&(0, 0, 1_024)));
        assert!(reusable.contains_key(&(3, 0, 1_024)));
        assert!(
            reusable
                .keys()
                .all(|&(layer, _, _)| layer & WHOLE_LAYER_PAGE_FLAG == 0)
        );

        let obj_bytes = t2_layout.object_bytes();
        let reused_objects: Vec<Option<Dependency>> = t2_layout
            .roles
            .iter()
            .enumerate()
            .map(|(i, role)| match *role {
                ObjectRole::PageChunk {
                    layer,
                    first_pos,
                    valid_rows,
                } => reusable
                    .get(&(layer, first_pos, valid_rows))
                    .filter(|dep| dep.file_bytes == obj_bytes[i])
                    .cloned(),
                ObjectRole::FixedState { .. } | ObjectRole::Pages => None,
            })
            .collect();
        assert_eq!(reused_objects.iter().filter(|d| d.is_some()).count(), 2);

        let job = cache
            .begin_write(WriteSpec {
                tokens: t2_tokens.clone(),
                capture: Capture::Tip,
                object_bytes: obj_bytes,
                object_roles: t2_layout.roles.clone(),
                reused_objects: reused_objects.clone(),
            })
            .unwrap();
        let full_payload: u64 = t2_layout.object_bytes().iter().sum();
        let mut skipped_chunk_objects = 0usize;
        let mut delta_payload = Vec::new();
        for (obj_idx, runs) in t2_layout.objects.iter().enumerate() {
            if reused_objects[obj_idx].is_some() {
                skipped_chunk_objects += 1;
                continue;
            }
            for run in runs {
                delta_payload.extend_from_slice(&t2_slab[run.slab..run.slab + run.bytes]);
            }
        }
        assert_eq!(skipped_chunk_objects, 2);
        for chunk in delta_payload.chunks(4_096) {
            let mut chunk = chunk.to_vec();
            loop {
                match cache.push(&job, chunk) {
                    Push::Sent => break,
                    Push::Full(back) => {
                        chunk = back;
                        std::thread::sleep(Duration::from_millis(1));
                    }
                    Push::Dead => panic!("writer stopped"),
                }
            }
        }
        assert!(cache.wait_idle(Duration::from_secs(60)));
        let events = cache.poll();
        assert_eq!(events.len(), 1);
        let written_bytes = match events[0] {
            WriteEvent::Done { written_bytes, .. } => written_bytes,
            ref other => panic!("expected Done, got {other:?}"),
        };
        assert!(
            written_bytes < full_payload,
            "reused full-layer PageChunks must reduce physical writes ({written_bytes} < {full_payload})"
        );

        t2_tokens.push(999_999);
        let (_, _, got) = read_to_slab(&mut cache, &t2_tokens, &t2_layout, t2_slab.len());
        assert_eq!(
            got, t2_slab,
            "restored mixed SWA + full-layer slab must match byte-for-byte"
        );
    }

    #[test]
    fn eviction_during_reused_object_write_retains_pinned_credit_and_refuses_quota_overrun() {
        let dir = tempfile::tempdir().unwrap();
        let cache_dir = dir.path().join("c");

        let fixed_bytes = 64_000usize;
        let row_bytes = 32usize;
        let frame_rows = 1_024usize;
        let frame_bytes = frame_rows * row_bytes; // 32_768 B per frame

        let build_turn = |rows: usize, fixed_seed: u8| -> (SlabLayout, Vec<u8>) {
            let frames_per_layer = rows.div_ceil(frame_rows);
            let total_bytes = fixed_bytes + frames_per_layer * frame_bytes;
            let mut slab = vec![0u8; total_bytes];
            slab[..fixed_bytes].copy_from_slice(&pattern_bytes(fixed_bytes, fixed_seed));
            let mut cursor = fixed_bytes;
            let mut layout = SlabLayout {
                objects: vec![vec![Run {
                    slab: 0,
                    bytes: fixed_bytes,
                }]],
                roles: vec![ObjectRole::FixedState { kind: "deltanet" }],
            };
            layout
                .push_framed_linear_layer(0, rows, frame_rows, |first_pos, valid_rows| {
                    let len = valid_rows * row_bytes;
                    let frame_idx = first_pos / frame_rows;
                    let seed = 17u8.wrapping_add(frame_idx as u8);
                    slab[cursor..cursor + len].copy_from_slice(&pattern_bytes(len, seed));
                    let run = Run {
                        slab: cursor,
                        bytes: len,
                    };
                    cursor += len;
                    Ok(vec![run])
                })
                .unwrap();
            (layout, slab)
        };

        // Turn 1: fixed (64_000 B) + 2 frames (65_536 B) = 129_536 B objects (~130 KiB + manifest).
        // Turn 2 reuses the 2 frames (65_536 B) and reserves new fixed (64_000 B) + 2 new frames
        // (65_536 B) + manifest reserve (4_096 + 12 * 4_097 = 53_260 B) = 182_796 B delta.
        // Quota = 300_000 B forces eviction of Turn 1 (130 KiB + 182_796 > 300_000), holds Turn 2
        // + retained reused frames (65_536 + 182_796 = 248_332 B), and refuses Turn 3 (108_684 B,
        // which would fit at 291_480 B if retained pinned bytes dropped to 0, but overflows at
        // 357_016 B when retained bytes stay charged).
        let quota = 300_000u64;
        let budget = super::SharedDiskBudget::partition(quota, Some(0), true);
        let (mut cache, _) = KvDisk::open(&cache_dir, quota, &test_load()).unwrap();
        cache.attach_shared_budget(Arc::clone(&budget));

        let turn1_tokens = make_tokens(2_049, 200);
        let (t1_layout, t1_slab) = build_turn(2_048, 10);
        assert!(matches!(
            write_from_slab(
                &mut cache,
                turn1_tokens.clone(),
                Capture::Periodic,
                &t1_layout,
                &t1_slab,
            )
            .unwrap(),
            WriteEvent::Done { .. }
        ));
        let reused = cache.reusable_page_chunks(&{
            let mut k = turn1_tokens.clone();
            k.extend((0..2_048u32).map(|i| 800_000 + i));
            k
        });
        assert_eq!(reused.len(), 2);
        let reused_bytes: u64 = reused.values().map(|d| d.file_bytes).sum();
        assert_eq!(reused_bytes, 2 * frame_bytes as u64);

        let mut turn2_tokens = turn1_tokens.clone();
        turn2_tokens.extend((0..2_048u32).map(|i| 800_000 + i));
        let (t2_layout, t2_slab) = build_turn(4_096, 20);
        let obj_bytes = t2_layout.object_bytes();
        let reused_objects: Vec<Option<Dependency>> = t2_layout
            .roles
            .iter()
            .enumerate()
            .map(|(idx, role)| match *role {
                ObjectRole::PageChunk {
                    layer,
                    first_pos,
                    valid_rows,
                } => reused
                    .get(&(layer, first_pos, valid_rows))
                    .filter(|d| d.file_bytes == obj_bytes[idx])
                    .cloned(),
                _ => None,
            })
            .collect();
        assert_eq!(reused_objects.iter().filter(|d| d.is_some()).count(), 2);

        let job2 = cache
            .begin_write(WriteSpec {
                tokens: turn2_tokens.clone(),
                capture: Capture::Tip,
                object_bytes: obj_bytes.clone(),
                object_roles: t2_layout.roles.clone(),
                reused_objects: reused_objects.clone(),
            })
            .expect("evicting Turn 1 leaves reused frames + delta within quota");

        assert_eq!(cache.entry_count(), 0, "Turn 1 manifest must be evicted");
        {
            let state = cache.shared.lock();
            assert_eq!(
                state.used(),
                reused_bytes,
                "evicted-manifest pinned reused objects must remain accounted in State::used()"
            );
            assert!(
                state.reserved > 0,
                "Turn 2 delta must be reserved while in flight"
            );
        }
        assert_eq!(budget.snapshot().kv_disk_used_bytes, reused_bytes);

        // Concurrent Turn 3 asking for 80_000 B fits only if reused_bytes were forgotten!
        let err3 = cache
            .begin_write(WriteSpec {
                tokens: make_tokens(2_049, 900),
                capture: Capture::Periodic,
                object_bytes: vec![80_000],
                object_roles: vec![ObjectRole::FixedState { kind: "deltanet" }],
                reused_objects: Vec::new(),
            })
            .unwrap_err();
        assert!(
            matches!(err3, WriteSkip::OverQuota { .. }),
            "retained pinned bytes + reserved delta must reject Turn 3 with OverQuota, got {err3:?}"
        );

        // Stream Turn 2 delta bytes and confirm publication adopts pinned_retained without double-counting.
        let mut delta_payload = Vec::new();
        for (idx, runs) in t2_layout.objects.iter().enumerate() {
            if reused_objects[idx].is_none() {
                for run in runs {
                    delta_payload.extend_from_slice(&t2_slab[run.slab..run.slab + run.bytes]);
                }
            }
        }
        for chunk in delta_payload.chunks(4_096) {
            let mut chunk = chunk.to_vec();
            loop {
                match cache.push(&job2, chunk) {
                    Push::Sent => break,
                    Push::Full(back) => {
                        chunk = back;
                        std::thread::sleep(Duration::from_millis(1));
                    }
                    Push::Dead => panic!("writer stopped"),
                }
            }
        }
        assert!(cache.wait_idle(Duration::from_secs(60)));
        assert!(matches!(
            cache.poll().as_slice(),
            [WriteEvent::Done {
                positions: 4_096,
                ..
            }]
        ));
        {
            let state = cache.shared.lock();
            assert!(
                state.pinned_retained.is_empty(),
                "publish must transfer reused objects back into state.records"
            );
            assert!(state.used() <= quota);
        }
        let mut prompt2 = turn2_tokens.clone();
        prompt2.push(999_999);
        let (_, _, got2) = read_to_slab(&mut cache, &prompt2, &t2_layout, t2_slab.len());
        assert_eq!(got2, t2_slab);

        // Second cycle: evict Turn 2 during Turn 3 begin_write (reusing the same 2 frames), then ABORT
        // Turn 3; unreferenced retained objects must be unlinked and all budget credits released to 0.
        let reused_paths: Vec<_> = reused
            .values()
            .map(|d| cache.shared.root.object_path(&d.id))
            .collect();
        let mut turn3_tokens = turn2_tokens.clone();
        turn3_tokens.push(777_777);
        let job3 = cache
            .begin_write(WriteSpec {
                tokens: turn3_tokens,
                capture: Capture::Tip,
                object_bytes: obj_bytes,
                object_roles: t2_layout.roles,
                reused_objects,
            })
            .expect("Turn 3 evicts Turn 2 while pinning reused frames");
        assert_eq!(cache.entry_count(), 0);
        assert_eq!(budget.snapshot().kv_disk_used_bytes, reused_bytes);
        cache.abort(&job3);
        assert!(cache.wait_idle(Duration::from_secs(30)));
        {
            let state = cache.shared.lock();
            assert!(state.pinned.is_empty());
            assert!(state.pinned_retained.is_empty());
            assert_eq!(state.used(), 0);
        }
        for path in reused_paths {
            assert!(
                !path.exists(),
                "aborted writer must unlink retained object once last pin drops: {path:?}"
            );
        }
        let snap = budget.snapshot();
        assert_eq!(snap.kv_disk_used_bytes, 0);
        assert_eq!(snap.kv_disk_in_flight_bytes, 0);
    }

    #[test]
    fn indexed_accounting_matches_naive_scan_across_lifecycle() {
        fn naive_used(state: &State) -> u64 {
            let mut seen = HashSet::new();
            let mut bytes = 0u64;
            for record in &state.records {
                bytes = bytes.saturating_add(record.manifest_bytes);
                for &(id, size) in &record.objects {
                    if seen.insert(id.0) {
                        bytes = bytes.saturating_add(size);
                    }
                }
            }
            for (&id, &size) in &state.pinned_retained {
                if seen.insert(id) {
                    bytes = bytes.saturating_add(size);
                }
            }
            for (&(kind, id), &size) in &state.unreclaimed_files {
                match kind {
                    UnreclaimedKind::Entry => {
                        if !state.records.iter().any(|r| r.sha.0 == id) {
                            bytes = bytes.saturating_add(size);
                        }
                    }
                    UnreclaimedKind::Object => {
                        if seen.insert(id) {
                            bytes = bytes.saturating_add(size);
                        }
                    }
                }
            }
            bytes
                .saturating_add(state.retained_foreign_bytes)
                .saturating_add(state.staging_unreclaimed_bytes)
        }

        let dir = tempfile::tempdir().unwrap();
        let cache_dir = dir.path().join("c");
        let (cache, _) = KvDisk::open(&cache_dir, 1024 * 1024, &test_load()).unwrap();
        let sha_a = H64::from_digest([1u8; 32]);
        let sha_b = H64::from_digest([2u8; 32]);
        let sha_c = H64::from_digest([3u8; 32]);
        let obj_shared = H64::from_digest([10u8; 32]);
        let obj_dup = H64::from_digest([11u8; 32]);
        let obj_only_b = H64::from_digest([12u8; 32]);
        let obj_orphan = H64::from_digest([13u8; 32]);

        let mut state = cache.shared.lock();
        let ns = state.namespace;
        state.push_record(Record {
            sha: sha_a,
            namespace: ns,
            tokens: vec![1, 2, 3].into(),
            capture: Capture::Tip,
            objects: vec![(obj_shared, 100), (obj_dup, 250), (obj_dup, 250)],
            manifest_bytes: 40,
            last_use: 1,
            last_disk_touch: Instant::now(),
        });
        assert_eq!(state.used(), naive_used(&state));
        assert_eq!(state.used(), 390);

        state.push_record(Record {
            sha: sha_b,
            namespace: ns,
            tokens: vec![1, 2, 4].into(),
            capture: Capture::Periodic,
            objects: vec![(obj_shared, 100), (obj_only_b, 300)],
            manifest_bytes: 50,
            last_use: 2,
            last_disk_touch: Instant::now(),
        });
        state.push_record(Record {
            sha: sha_c,
            namespace: ns,
            tokens: vec![1, 2, 5].into(),
            capture: Capture::Periodic,
            objects: vec![(obj_only_b, 300)],
            manifest_bytes: 60,
            last_use: 3,
            last_disk_touch: Instant::now(),
        });
        // Overlapping pinned_retained + unreclaimed_files entries must each count once.
        state.pinned_retained.insert(obj_shared.0, 100);
        state.pinned_retained.insert(obj_orphan.0, 77);
        state
            .unreclaimed_files
            .insert((UnreclaimedKind::Entry, sha_a.0), 40);
        state
            .unreclaimed_files
            .insert((UnreclaimedKind::Entry, [9u8; 32]), 33);
        state
            .unreclaimed_files
            .insert((UnreclaimedKind::Object, obj_shared.0), 100);
        state
            .unreclaimed_files
            .insert((UnreclaimedKind::Object, obj_orphan.0), 77);
        state
            .unreclaimed_files
            .insert((UnreclaimedKind::Object, [8u8; 32]), 19);
        assert_eq!(state.used(), naive_used(&state));

        // Removing sha_a drops obj_dup (refcount 2 -> 0) while keeping obj_shared (2 -> 1).
        cache.shared.remove_record(&mut state, 0);
        assert!(!state.has_live_object(&obj_dup.0));
        assert!(state.has_live_object(&obj_shared.0));
        assert!(!state.record_shas.contains_key(&sha_a.0));
        assert_eq!(state.used(), naive_used(&state));

        // Deferred corrupt purge keeps fenced sha_b and removes unfenced sha_c in one sweep.
        state.reading.insert(sha_b.0, 1);
        state.deferred_corrupt_entries.push(sha_b);
        state.deferred_corrupt_entries.push(sha_c);
        cache.shared.drain_deferred_corrupt_purges(&mut state);
        assert!(state.record_shas.contains_key(&sha_b.0));
        assert!(!state.record_shas.contains_key(&sha_c.0));
        assert_eq!(state.deferred_corrupt_entries, vec![sha_b]);
        assert_eq!(state.used(), naive_used(&state));

        // Dropping reader fence lets purge_corrupt_object clear sha_b and obj_shared refcount.
        state.reading.remove(&sha_b.0);
        cache.shared.purge_corrupt_object(&mut state, &obj_shared);
        assert!(!state.has_live_object(&obj_shared.0));
        assert!(!state.has_live_object(&obj_only_b.0));
        assert!(state.records.is_empty());
        assert_eq!(state.manifest_bytes_total, 0);
        assert_eq!(state.unique_object_bytes, 0);
        assert!(state.object_refs.is_empty());
        assert!(state.record_shas.is_empty());
        assert!(state.lru_order.is_empty());
        assert!(state.sha_indices.is_empty());
        assert_eq!(state.used(), naive_used(&state));
    }

    #[test]
    fn state_lru_and_sha_index_survive_swap_remove_updates_and_dups() {
        let dir = tempfile::tempdir().unwrap();
        let (cache, _) = KvDisk::open(&dir.path().join("c"), 1024 * 1024, &test_load()).unwrap();
        let sha_dup = H64::from_digest([21u8; 32]);
        let sha_b = H64::from_digest([22u8; 32]);
        let sha_c = H64::from_digest([23u8; 32]);
        let sha_d = H64::from_digest([24u8; 32]);
        let ns_a = [1u8; 32];
        let ns_b = [2u8; 32];
        let assert_indexes = |state: &State| {
            let expected_lru: std::collections::BTreeSet<(u64, usize)> = state
                .records
                .iter()
                .enumerate()
                .map(|(i, r)| (r.last_use, i))
                .collect();
            let mut expected_sha: std::collections::HashMap<[u8; 32], Vec<usize>> =
                std::collections::HashMap::new();
            for (i, r) in state.records.iter().enumerate() {
                expected_sha.entry(r.sha.0).or_default().push(i);
            }
            for v in expected_sha.values_mut() {
                v.sort_unstable();
            }
            assert_eq!(state.lru_order, expected_lru);
            assert_eq!(state.sha_indices.len(), expected_sha.len());
            for (k, exp) in &expected_sha {
                let mut got = state.sha_indices.get(k).cloned().unwrap_or_default();
                got.sort_unstable();
                assert_eq!(&got, exp);
            }
        };
        let mut state = cache.shared.lock();
        for (sha, ns, tok, last_use) in [
            (sha_dup, ns_a, 1u32, 1u64),
            (sha_b, ns_a, 2, 2),
            (sha_dup, ns_b, 3, 3),
            (sha_c, ns_a, 4, 4),
            (sha_d, ns_a, 5, 5),
        ] {
            state.push_record(Record {
                sha,
                namespace: ns,
                tokens: vec![tok, tok + 10].into(),
                capture: Capture::Periodic,
                objects: Vec::new(),
                manifest_bytes: 16,
                last_use,
                last_disk_touch: Instant::now(),
            });
        }
        assert_indexes(&state);
        let ns_b_idx = state.sha_index_in_namespace(&sha_dup.0, ns_b).unwrap();
        assert_eq!(state.records[ns_b_idx].namespace, ns_b);
        state.set_record_last_use(0, 100);
        assert_indexes(&state);
        // Fence oldest (sha_b, last_use=2); eviction must skip it and drop sha_dup (ns_b, 3).
        state.reading.insert(sha_b.0, 1);
        assert!(cache.shared.evict_one_unfenced(&mut state));
        assert_indexes(&state);
        assert_eq!(state.sha_index_in_namespace(&sha_dup.0, ns_b), None);
        assert!(state.sha_index_in_namespace(&sha_dup.0, ns_a).is_some());
        state.reading.remove(&sha_b.0);
        assert!(cache.shared.evict_one_unfenced(&mut state));
        assert_indexes(&state);
        assert_eq!(state.sha_index_first(&sha_b.0), None);
        while cache.shared.evict_one_unfenced(&mut state) {
            assert_indexes(&state);
        }
        assert!(state.records.is_empty());
        assert!(state.lru_order.is_empty());
        assert!(state.sha_indices.is_empty());
        drop(state);
        drop(cache);
    }

    #[test]
    #[ignore = "release benchmark probe for kv_disk State lru_order and sha_indices scaling"]
    fn state_evict_and_lookup_scale_probe() {
        let dir = tempfile::tempdir().unwrap();
        let make_rec = |i: usize, ns: [u8; 32]| {
            let mut d = [0u8; 32];
            d[..8].copy_from_slice(&(i as u64).to_le_bytes());
            Record {
                sha: H64::from_digest(d),
                namespace: ns,
                tokens: vec![i as u32, (i + 1) as u32].into(),
                capture: Capture::Periodic,
                objects: Vec::new(),
                manifest_bytes: 16,
                last_use: (i + 1) as u64,
                last_disk_touch: Instant::now(),
            }
        };
        let ns = [7u8; 32];
        for &n in &[256usize, 1024, 4096] {
            let (cache_base, _) = KvDisk::open(
                &dir.path().join(format!("b-{n}")),
                1024 * 1024,
                &test_load(),
            )
            .unwrap();
            let (cache_idx, _) = KvDisk::open(
                &dir.path().join(format!("i-{n}")),
                1024 * 1024,
                &test_load(),
            )
            .unwrap();
            let mut shas = Vec::with_capacity(n);
            {
                let mut sb = cache_base.shared.lock();
                let mut si = cache_idx.shared.lock();
                for i in 0..n {
                    let r = make_rec(i, ns);
                    shas.push(r.sha);
                    sb.records.push(Record {
                        sha: r.sha,
                        namespace: r.namespace,
                        tokens: Arc::clone(&r.tokens),
                        capture: r.capture,
                        objects: Vec::new(),
                        manifest_bytes: r.manifest_bytes,
                        last_use: r.last_use,
                        last_disk_touch: r.last_disk_touch,
                    });
                    si.push_record(r);
                }
            }
            let half = n / 2;
            let t0 = Instant::now();
            let mut base_hits = 0usize;
            {
                let sb = cache_base.shared.lock();
                for sha in shas.iter().rev() {
                    if let Some(at) = sb.records.iter().position(|r| r.sha == *sha) {
                        base_hits += at;
                    }
                }
            }
            let lookup_base_ms = t0.elapsed().as_secs_f64() * 1_000.0;
            let t1 = Instant::now();
            let mut idx_hits = 0usize;
            {
                let si = cache_idx.shared.lock();
                for sha in shas.iter().rev() {
                    if let Some(at) = si.sha_index_first(&sha.0) {
                        idx_hits += at;
                    }
                }
            }
            let lookup_idx_ms = t1.elapsed().as_secs_f64() * 1_000.0;
            assert_eq!(base_hits, idx_hits);
            let t2 = Instant::now();
            let mut ev_base = Vec::with_capacity(half);
            {
                let mut sb = cache_base.shared.lock();
                for _ in 0..half {
                    let at = sb
                        .records
                        .iter()
                        .enumerate()
                        .min_by_key(|(_, r)| r.last_use)
                        .map(|(i, _)| i)
                        .unwrap();
                    ev_base.push(sb.records.remove(at).sha.0);
                }
            }
            let evict_base_ms = t2.elapsed().as_secs_f64() * 1_000.0;
            let t3 = Instant::now();
            let mut ev_idx = Vec::with_capacity(half);
            {
                let mut si = cache_idx.shared.lock();
                for _ in 0..half {
                    let at = si.lru_order.iter().next().copied().unwrap().1;
                    ev_idx.push(si.swap_remove_record(at).sha.0);
                }
            }
            let evict_idx_ms = t3.elapsed().as_secs_f64() * 1_000.0;
            assert_eq!(ev_base, ev_idx);
            println!(
                "n={n} half={half} lookup_base_ms={lookup_base_ms:.3} lookup_idx_ms={lookup_idx_ms:.3} \
                 evict_base_ms={evict_base_ms:.3} evict_idx_ms={evict_idx_ms:.3} hits={idx_hits}"
            );
        }
    }
}

pub(crate) mod disk_ledger;

#[cfg(test)]
mod tests;
