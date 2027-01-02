//! Device memory and projections behind one CUDA adapter lease.
//!
//! A [`CudaContext`] holds one of the two process leases.
//! Every buffer it creates shares that lease, so the slot stays reserved until
//! the context and all its buffers are gone. Context and buffers stay on the
//! creating thread. Each native call runs inside the process dispatch guard.
//!
//! Uncached buffers attempt a synchronized free in `Drop`. Opted-in buffers synchronize
//! before exact-size idle reuse, or stay charged in quarantine after a terminal failure.
//! A failed free latches the backend terminal. Drop never panics.
//! After a terminal failure no native call runs, so the remaining buffers are
//! left to the process exit instead of a poisoned context.
//!
//! Every public operation first reports a terminal failure as `Backend`
//! `execute`, then validates its input, then enters the dispatch guard.
//!
//! A capture window (`graph`) lets only launch-only calls through. While one is open on the thread,
//! every call above that copies synchronously, allocates, or synchronizes is refused with
//! `BadRequest` before any native call. A drop is deferred until the window closes.
//!
//! A tiled upload stages the host in whole 8-row groups. Each stage holds one chunk of source
//! blocks read from the caller plus one chunk of repacked tiles. Each chunk is at most the chunk
//! limit ([`CHUNK_LIMIT`] in production), however large the tensor is. The device buffer is
//! allocated once, and each chunk lands at the byte offset of its first group. Host memory stays
//! near twice the chunk limit, far inside the 1 GiB host bound of the CUDA loader.
//!
//! Every context owns one activation workspace (see `workspace`): the device regions that a linear
//! call reads its input from and writes its output to. The workspace is allocated with the context
//! and grown, never shrunk, by a larger call. Thus a call allocates and frees no device memory. The
//! caller sizes the workspace with an `Admission` and says whether a larger call may grow it. A
//! `DeviceArena` serves what the workspace refuses. An `ArenaHold` keeps the workspace from
//! replacement during use by a graph.

use std::{
    cell::{Cell, OnceCell, RefCell},
    ffi::c_int,
    marker::PhantomData,
    rc::Rc,
    sync::atomic::{AtomicU64, AtomicUsize, Ordering},
};

use super::{
    ADAPTER_OPERATION, ALLOCATE_OPERATION, INITIALIZE_OPERATION, TERMINAL,
    diagnostic_backend_error,
    guard::{DispatchGuard, Lease},
    memory_info_operation,
    native::{self, Activations, DeviceFailure, RawDevice, TILE_ROWS, TileVec, Tiled, TiledType},
    native_error, require_device,
};
use crate::EngError;
use crate::family::execution_identity::DeviceRef;
use crate::family::mem::resource_ledger::worker_set::WorkerBacking;
use crate::kernels::cuda::native::resident::matmul_q5_0::MAX_DENSE_TOKENS;
use crate::weights::GgufType;
use workspace::Workspace;

mod alloc_cache;
#[cfg(all(test, feature = "native-cuda", target_os = "linux"))]
pub(crate) mod allocation_probe;

/// One device's capability record, from the static attributes a context reads once. The record is
/// the shared representation (`family::execution_identity::DeviceRef`). This owner fills what its
/// attributes report and leaves the rest unknown, never zero. The adapter below derives the figure
/// that prefill sizing needs from the record.
pub(crate) fn device_record_of(attributes: &native::device_info::DeviceAttributes) -> DeviceRef {
    let (major, minor) = attributes.compute_capability;
    DeviceRef {
        name: None,
        uuid: None,
        compute_capability: (major > 0).then(|| format!("{major}.{minor}")),
        sm_count: (attributes.sm_count != 0).then_some(attributes.sm_count),
        vram_total_bytes: None,
        driver: None,
        cuda_runtime: None,
        unified_addressing: None,
        managed_memory: None,
        integrated: None,
        pcie_link: None,
    }
}

/// The multiprocessor count a sizing decision budgets against, from a device's capability record. A
/// record that carries none is a refusal, never a zero. The figure is hardware, and a startup
/// that cannot read it must not size an arena from a guess.
pub(crate) fn multiprocessors_of(device: &DeviceRef) -> Result<usize, EngError> {
    match device.sm_count {
        Some(count) if count > 0 => Ok(count as usize),
        _ => {
            crate::family::hardware_capability::record_refusal(
                "device.multiprocessors",
                "no owner reports the device's multiprocessor count",
            );
            Err(EngError::Backend {
                operation: "device multiprocessors",
                message: "no owner reports the device's multiprocessor count".to_owned(),
            })
        }
    }
}

/// Adapter leases held in this process.
static SLOTS: AtomicUsize = AtomicUsize::new(0);

/// Test-only companion of [`super::reset_terminal_latch_for_test`]. A lease dropped during a
/// latched terminal state stays reserved for the process because its device memory may still be
/// owned. Thus an unwound assert leaves `SLOTS` at its cap, and every later device test refuses at
/// `CudaContext::new`. Serving code never calls this. There the reservation is correct.
#[cfg(test)]
pub(super) fn reset_lease_slots_for_test() {
    SLOTS.store(0, Ordering::Release);
}

/// Device bytes held by live buffers of this process. On an integrated GPU (Jetson), device memory
/// is system RAM. Thus `cudaMemGetInfo` free memory moves with the host heap and page cache
/// and cannot show a leak. Tests read this count instead. A buffer skipped after a terminal failure
/// stays counted.
static LIVE_BYTES: AtomicUsize = AtomicUsize::new(0);

/// Device bytes held by live buffers of this process: zero after every engine stops.
pub(crate) fn live_device_bytes() -> usize {
    LIVE_BYTES.load(Ordering::Acquire)
}

/// Live streams of this process. Like [`LIVE_BYTES`], an owner skipped after a
/// terminal failure stays counted.
static LIVE_STREAMS: AtomicUsize = AtomicUsize::new(0);

/// Live events of this process. An owner skipped after a terminal failure stays
/// counted.
static LIVE_EVENTS: AtomicUsize = AtomicUsize::new(0);

/// Bytes of pinned host memory held by live owners of this process. An owner
/// skipped after a terminal failure stays counted.
static LIVE_PINNED: AtomicUsize = AtomicUsize::new(0);

/// The last stream id handed out. Ids count from 1, so 0 names no stream.
static STREAM_IDS: AtomicU64 = AtomicU64::new(0);

/// Host calls that blocked on the device since process startup: stream and event waits and the
/// blocking pageable copies of the buffers. The step phase clock reports them per step.
static BLOCKING_CALLS: AtomicU64 = AtomicU64::new(0);

/// Live executable graphs of this process. An owner skipped after a terminal
/// failure stays counted.
static LIVE_GRAPHS: AtomicUsize = AtomicUsize::new(0);

/// Native destroy calls made by streams, events, pinned words and graphs. Incremented
/// right before the call, so a test proves that a terminal `Drop` makes none.
#[cfg(test)]
static DESTROY_CALLS: AtomicUsize = AtomicUsize::new(0);

/// The live resident owners of the process, for tests.
#[cfg(test)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct OwnerCounts {
    pub(crate) streams: usize,
    pub(crate) events: usize,
    pub(crate) pinned: usize,
    pub(crate) graphs: usize,
}

/// The largest buffer of repacked tiles held on the host at once, and thus also the largest chunk
/// of source blocks. A repacked group is never smaller than its source. The upload reads, repacks,
/// and uploads source blocks in chunks of whole 8-row groups. Thus the host holds at most two such
/// buffers, 128 MiB, however large the tensor is. A single group is the floor: one group of the
/// widest row (`k` = 32768) is under 300 KB. The definition lives in [`crate::kernels`]
/// because host-side pack planning bounds its staging with the same figure without a device.
pub(crate) use crate::kernels::CHUNK_LIMIT;

/// The largest finite fp16 value. Repacked Q6_K stores `d * scale` as fp16.
const F16_MAX: f32 = 65504.0;

/// Free and total device memory in bytes, from `cudaMemGetInfo`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct MemoryInfo {
    pub(crate) free: usize,
    pub(crate) total: usize,
}

/// One quantized checkpoint tensor with `n_rows` rows of `k` values, whose
/// ggml blocks are `source_len` bytes read through a [`BlockReader`].
#[derive(Debug, Clone, Copy)]
pub(crate) struct QuantTensor<'a> {
    pub(crate) name: &'a str,
    pub(crate) ty: GgufType,
    pub(crate) n_rows: usize,
    pub(crate) k: usize,
    pub(crate) source_len: usize,
}

/// Fills a buffer with the tensor's source bytes from the given byte offset onward. The upload asks
/// for whole 8-row groups, in order.
pub(crate) type BlockReader<'a> = &'a mut dyn FnMut(usize, &mut [u8]) -> Result<(), EngError>;

/// Phase breakdown accumulated by [`CudaContext::upload_native`] for `FIFI_LOAD_PROFILE=1`.
#[derive(Debug, Default, Clone, Copy)]
pub(crate) struct NativeUploadProfile {
    pub(crate) tensors: usize,
    pub(crate) bytes: u64,
    pub(crate) chunks: usize,
    pub(crate) drains: usize,
    pub(crate) ring_init_ns: u64,
    pub(crate) alloc_ns: u64,
    pub(crate) wait_ns: u64,
    pub(crate) read_ns: u64,
    pub(crate) h2d_ns: u64,
    pub(crate) drain_ns: u64,
}

/// One CUDA adapter lease on one device (device 0 by default, or another device
/// via [`CudaContext::with_admission_on`]).
pub(crate) struct CudaContext {
    lease: Rc<Lease>,
    workspace: RefCell<Workspace>,
    // Only a committed workspace or load on this context can bind its scratch.
    backing_ledger: RefCell<std::sync::Weak<crate::family::mem::ResourceLedger>>,
    pinned_stage: RefCell<Option<pinned_stage::Stage>>,
    /// The page-locked double buffer of the native weight upload, kept for the next tensor.
    upload_ring: RefCell<Option<native_weight::UploadRing>>,
    /// A true value makes `with_upload_ring` defer draining until the enclosing batch finishes.
    upload_ring_batched: Cell<bool>,
    /// Per-phase native upload timings accumulated for `FIFI_LOAD_PROFILE=1`.
    pub(crate) native_upload_profile: Cell<NativeUploadProfile>,
    /// Whether a call larger than the workspace may grow it.
    growth: Growth,
    /// Test-only cross-device Q4_K reduction plan. It never changes admission or hardware facts.
    #[cfg(all(test, feature = "cuda-arms-qualification"))]
    pub(crate) q4k_partition_sms: Cell<Option<i32>>,
    /// Static native device attributes of this context's device, read at most once.
    device_attrs: OnceCell<native::device_info::DeviceAttributes>,
    /// Integrated-GPU flag (`cudaDevAttrIntegrated`) for this context's device, read at most once.
    integrated: OnceCell<bool>,
    /// This context's device capability record, built at most once from `device_attrs`.
    device_record: OnceCell<DeviceRef>,
    // Device region of one argmax reduction, allocated on first use.
    argmax_scratch: RefCell<Option<ArenaBacking>>,
    // Lazy stream and 60-byte compact score buffer for workspace projections, allocated on first use.
    row_score_lane: RefCell<Option<(DeviceStream, ArenaBacking)>>,
    // Lazy shortlist scratch and optional packed grammar-bitmask buffer sharing `row_score_lane`'s stream.
    row_shortlist_scratch: RefCell<Option<(DeviceBuffer, Option<DeviceBuffer>)>>,
    /// Read-only IQ lookup table buffer uploaded once on first use of an in-house IQ1_S/IQ2_*
    /// routed-expert kernel.
    iq_expert_tables: RefCell<Option<ArenaBacking>>,
    /// Optional auxiliary stream + fork/done events initialized lazily outside graph capture for
    /// independent multi-stream kernel overlap (`FIFI_CUDA_AUX_STREAM=0` disables).
    aux_lane: OnceCell<(DeviceStream, DeviceEvent, DeviceEvent)>,
    /// Workspace allocations made, the first one included. Tests compare this count.
    #[cfg(test)]
    workspace_allocations: std::cell::Cell<usize>,
    #[cfg(all(test, feature = "native-cuda"))]
    successful_allocations: std::cell::Cell<usize>,
    /// The dense matvec kernels the session that owns this context chose: the plain kernels until
    /// it sets them, so two engines in one process choose apart.
    pub(in crate::kernels::cuda) dense_group_policy:
        std::cell::Cell<super::resident::dense_gemv::DenseGroupPolicy>,
    /// Launches per K-row kernel identity (test builds; see `kernels/row_launches.rs`).
    #[cfg(test)]
    pub(in crate::kernels::cuda) row_launches:
        std::cell::Cell<crate::kernels::row_launches::RowLaunches>,
    _thread_confined: PhantomData<*const ()>,
    alloc_cache: Option<Rc<alloc_cache::AllocCache>>,
    /// Keep this field last. It returns credit only after native owners finish cleanup.
    pinned_stage_admission: Option<pinned_stage::StageAdmission>,
}

/// Raised allocation cache limits; see [`CudaContext::raise_alloc_cache`].
#[must_use = "the raised limits end when this guard drops"]
pub(crate) struct RaisedAllocCache<'a>(&'a CudaContext);

impl Drop for RaisedAllocCache<'_> {
    fn drop(&mut self) {
        if let Some(cache) = &self.0.alloc_cache {
            cache.set_limits(alloc_cache::CacheLimits::default());
            // A failed free leaves the cache terminal, and the next allocation reports it.
            let _ = cache.drain();
        }
    }
}

/// A single charge for the root, not one per alias. Field order queues retirement
/// after the device free, even for the last slice dropped during capture.
pub(crate) struct ArenaBacking {
    pub(crate) buffer: DeviceBuffer,
    pub(crate) _credit: Option<WorkerBacking>,
}

struct ArenaSlice {
    backing: Rc<ArenaBacking>,
    offset: usize,
    len: usize,
}

enum BufferStorage {
    Empty,
    // Direct weights own their credit here, even when a loader returns a bare buffer.
    Device(RawDevice, Option<Box<WorkerBacking>>),
    HostMapped(native::resident::mailbox::RawMapped),
    Vmm(Box<vmm::DeviceVmmBuffer>),
    ArenaSlice(Box<ArenaSlice>),
}

pub(crate) struct DeviceBuffer {
    storage: BufferStorage,
    lease: Rc<Lease>,
    _thread_confined: PhantomData<*const ()>,
    alloc_cache: Option<Rc<alloc_cache::AllocCache>>,
}

/// A weight repacked into the vendored tile layout and resident on the device.
pub(crate) struct TiledWeight {
    buffer: DeviceBuffer,
    tiled: Tiled,
}

impl CudaContext {
    /// Plans one non-growing single-row workspace and its lazy head scratch.
    ///
    /// This calls host-only sizing. It does not acquire a device lease and does not require a
    /// usable backend. Thus admission planning still answers for a terminal backend.
    pub(crate) fn fixed_projection_plan(
        [rows, columns]: [usize; 2],
    ) -> Result<(Admission, u64), EngError> {
        // Invalid axes are a client error: the pure validation answers
        // BadRequest for bad shapes without any device work (the contract
        // test rejects invalid axes before any device work).
        let invalid = || {
            EngError::BadRequest(
                "cuda fixed projection dimensions exceed backend bounds".to_owned(),
            )
        };
        if rows == 0 || columns == 0 || columns > native::MAX_DIM {
            return Err(invalid());
        }
        let rows = rows
            .checked_next_multiple_of(TILE_ROWS)
            .ok_or_else(invalid)?;
        let columns = columns
            .checked_next_multiple_of(native::TILE_COLS)
            .ok_or_else(invalid)?;
        if rows > c_int::MAX as usize || columns > native::MAX_DIM {
            return Err(invalid());
        }
        let admission = Admission {
            shapes: vec![WorkspaceShape {
                n_rows: rows,
                k: columns,
                tokens: 1,
            }],
            growth: Growth::Fixed,
        };
        let workspace = workspace::place(admission.caps()?)?;
        let bytes = workspace
            .total
            .checked_add(native::ARGMAX_SCRATCH_BYTES)
            .and_then(|bytes| u64::try_from(bytes).ok())
            .ok_or_else(|| {
                EngError::MemoryPlan("cuda fixed projection byte count overflows".to_owned())
            })?;
        Ok((admission, bytes))
    }

    /// Takes one adapter lease and allocates the workspace that `admission` sizes. Returns
    /// `BadRequest` for an admission the adapter would reject. Returns `Backend` with no device
    /// present, with two leases already held, or after a terminal failure. Returns `MemoryPlan` for
    /// a workspace the device cannot hold, and releases the lease again.
    pub(crate) fn with_admission(admission: &Admission) -> Result<Self, EngError> {
        Self::build(admission.caps()?, admission.growth)
    }

    /// Like [`Self::with_admission`], on the CUDA device `device` instead of
    /// device 0. An ordinal at or above the visible device count is a
    /// `Backend` failure before any lease is taken. Every owner this context
    /// creates lives on `device` for its whole life.
    pub(crate) fn with_admission_on(
        device: usize,
        admission: &Admission,
    ) -> Result<Self, EngError> {
        Self::build_on(device, admission.caps()?, admission.growth)
    }

    /// Opens a lightweight secondary KV storage context on `device` with a minimal non-growing
    /// activation workspace. Thus almost all device VRAM stays available for KV slabs.
    pub(crate) fn peer_storage_on(device: usize) -> Result<Self, EngError> {
        let admission = Admission {
            shapes: vec![WorkspaceShape {
                n_rows: TILE_ROWS,
                k: native::TILE_COLS,
                tokens: 1,
            }],
            growth: Growth::Fixed,
        };
        Self::with_admission_on(device, &admission)
    }

    /// The CUDA device ordinal this context and all its owners live on.
    pub(crate) fn device(&self) -> usize {
        usize::try_from(self.lease.device()).unwrap_or(0)
    }

    /// Opts this lease into bounded backing reuse. Other constructors stay uncached.
    pub(crate) fn with_admission_cache(
        admission: &Admission,
        enabled: bool,
    ) -> Result<Self, EngError> {
        Self::with_admission(admission)?.attach_alloc_cache(enabled)
    }

    /// Lets cached blocks go idle without a device synchronize while the adapter owns one stream.
    /// A no-op without the cache.
    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "no start owns a single stream, only the cache tests call it"
        )
    )]
    pub(crate) fn set_lazy_alloc_return(&self, lazy: bool) {
        if let Some(cache) = &self.alloc_cache {
            cache.set_lazy_return(lazy);
        }
    }

    /// Raises what the allocation cache serves and keeps, for a pass whose frames are tall: blocks
    /// up to `max_block` bytes, `max_idle` bytes idle beyond the default. After the scope ends, the
    /// default limits return and the idle blocks are freed. Idle blocks count as free in
    /// [`Self::memory_info`], and an allocation the card cannot fit frees them and tries again. A
    /// no-op without the cache.
    pub(crate) fn raise_alloc_cache(
        &self,
        max_block: usize,
        max_idle: usize,
    ) -> RaisedAllocCache<'_> {
        if let Some(cache) = &self.alloc_cache {
            let default = alloc_cache::CacheLimits::default();
            cache.set_limits(alloc_cache::CacheLimits {
                max_block: max_block.max(default.max_block),
                max_idle: max_idle.saturating_add(default.max_idle),
            });
        }
        RaisedAllocCache(self)
    }

    pub(crate) fn drain_alloc_cache(&self) -> Result<(), EngError> {
        match &self.alloc_cache {
            Some(cache) => cache.drain(),
            None => Ok(()),
        }
    }

    /// A context sized for the served model (`served_admission`), for the tests.
    #[cfg(test)]
    pub(crate) fn new() -> Result<Self, EngError> {
        Self::with_admission(&crate::family::project::cuda::served_admission())
    }

    /// Like [`Self::new`], with a growable workspace of the given sizes.
    #[cfg(test)]
    fn with_workspace(caps: Activations) -> Result<Self, EngError> {
        Self::build(caps, Growth::Unbounded)
    }

    #[cfg(test)]
    fn with_workspace_cache(caps: Activations, enabled: bool) -> Result<Self, EngError> {
        Self::with_workspace(caps)?.attach_alloc_cache(enabled)
    }

    fn attach_alloc_cache(mut self, enabled: bool) -> Result<Self, EngError> {
        if enabled {
            self.alloc_cache = Some(Rc::new(alloc_cache::AllocCache::new(Rc::clone(
                &self.lease,
            ))?));
        }
        Ok(self)
    }

    fn build(caps: Activations, growth: Growth) -> Result<Self, EngError> {
        Self::build_on(0, caps, growth)
    }

    fn acquire_on(device: usize) -> Result<Rc<Lease>, EngError> {
        let count = super::device_count()?;
        require_device(count)?;
        if device >= count {
            return Err(EngError::Backend {
                operation: INITIALIZE_OPERATION,
                message: format!("CUDA device {device} is not visible ({count} devices)"),
            });
        }
        let ordinal = c_int::try_from(device).map_err(|_| EngError::Backend {
            operation: INITIALIZE_OPERATION,
            message: format!("CUDA device {device} does not fit a device ordinal"),
        })?;
        super::ensure_blocking_sync_for_device(ordinal)?;
        Lease::acquire_on(&SLOTS, &TERMINAL, ordinal)
    }

    fn build_on(device: usize, caps: Activations, growth: Growth) -> Result<Self, EngError> {
        let lease = Self::acquire_on(device)?;
        let _dispatch = enter_on(lease.device())?;
        Self::open_workspace(lease, caps, growth)
    }

    fn from_workspace(lease: Rc<Lease>, workspace: Workspace, growth: Growth) -> Self {
        Self {
            lease,
            workspace: RefCell::new(workspace),
            backing_ledger: RefCell::default(),
            growth,
            #[cfg(all(test, feature = "cuda-arms-qualification"))]
            q4k_partition_sms: Cell::new(None),
            device_attrs: OnceCell::new(),
            integrated: OnceCell::new(),
            device_record: OnceCell::new(),
            argmax_scratch: RefCell::new(None),
            row_score_lane: RefCell::new(None),
            row_shortlist_scratch: RefCell::new(None),
            iq_expert_tables: RefCell::new(None),
            aux_lane: OnceCell::new(),
            pinned_stage: RefCell::new(None),
            upload_ring: RefCell::new(None),
            #[cfg(test)]
            workspace_allocations: std::cell::Cell::new(1),
            #[cfg(all(test, feature = "native-cuda"))]
            successful_allocations: std::cell::Cell::new(0),
            _thread_confined: PhantomData,
            alloc_cache: None,
            dense_group_policy: std::cell::Cell::new(Default::default()),
            #[cfg(test)]
            row_launches: std::cell::Cell::new(Default::default()),
            pinned_stage_admission: None,
            upload_ring_batched: Cell::new(false),
            native_upload_profile: Cell::new(NativeUploadProfile::default()),
        }
    }

    #[cfg(target_os = "linux")]
    pub(crate) fn require_uncached_backing(&self) -> Result<(), EngError> {
        if self.alloc_cache.is_some() {
            return Err(EngError::MemoryPlan(
                "worker allocation requires uncached device backing".into(),
            ));
        }
        Ok(())
    }

    /// Queue accounting behind device frees. A terminal or abandoned capture
    /// leaves the backing charged until the worker is reaped.
    #[cfg(target_os = "linux")]
    pub(crate) fn retire_after_device_frees<T: 'static>(charge: T) {
        let charge = std::mem::ManuallyDrop::new(charge);
        graph::run_or_defer(move || {
            if !TERMINAL.load(Ordering::Acquire) {
                drop(std::mem::ManuallyDrop::into_inner(charge));
            }
        });
    }

    pub(crate) fn ensure_usable(&self) -> Result<(), EngError> {
        super::ensure_usable(&TERMINAL)
    }

    /// Qualified default for `FIFI_CUDA_AUX_STREAM`. Enabled automatically on discrete Ampere+
    /// (`sm_80+`) CUDA devices where multi-stream graph forks overlap without integrated-SM
    /// starvation. Pre-Ampere and integrated UMA contexts remain opt-in.
    pub(crate) fn aux_stream_qualified_default(integrated: bool, cc: Option<(u32, u32)>) -> bool {
        !integrated && cc.is_some_and(|(major, _)| major >= 8)
    }

    /// Resolves `FIFI_CUDA_AUX_STREAM` (`env_override.unwrap_or(qualified_default)`), retaining
    /// `0`/`off`/`false`/`no` rollback and `1`/`on`/`true`/`yes` opt-in while failing closed on
    /// unrecognized values.
    pub(crate) fn aux_stream_enabled_with(
        integrated: bool,
        cc: Option<(u32, u32)>,
        raw_env: Option<&str>,
    ) -> Result<bool, EngError> {
        let default_on = Self::aux_stream_qualified_default(integrated, cc);
        let Some(raw) = raw_env.map(str::trim).filter(|s| !s.is_empty()) else {
            return Ok(default_on);
        };
        match raw.to_ascii_lowercase().as_str() {
            "0" | "off" | "false" | "no" => Ok(false),
            "1" | "on" | "true" | "yes" => Ok(true),
            other => Err(EngError::BadRequest(format!(
                "FIFI_CUDA_AUX_STREAM={other:?} must be one of 0/off/false/no or 1/on/true/yes"
            ))),
        }
    }

    /// Initializes the optional auxiliary stream and fork/done events outside capture for an
    /// enabled `FIFI_CUDA_AUX_STREAM` (`qualified_default` on discrete `sm_80+` CUDA).
    pub(crate) fn ensure_aux_lane(&self) -> Result<(), EngError> {
        if self.aux_lane.get().is_some() {
            return Ok(());
        }
        static OVERRIDE: std::sync::OnceLock<Result<Option<bool>, String>> =
            std::sync::OnceLock::new();
        let env_override = *OVERRIDE
            .get_or_init(|| match std::env::var("FIFI_CUDA_AUX_STREAM") {
                Ok(raw) => {
                    let trimmed = raw.trim();
                    if trimmed.is_empty() {
                        Ok(None)
                    } else {
                        Self::aux_stream_enabled_with(false, Some((8, 0)), Some(trimmed))
                            .map(Some)
                            .map_err(|e| match e {
                                EngError::BadRequest(msg) => msg,
                                other => format!("{other:?}"),
                            })
                    }
                }
                Err(std::env::VarError::NotPresent) => Ok(None),
                Err(e) => Err(format!("FIFI_CUDA_AUX_STREAM: {e}")),
            })
            .as_ref()
            .map_err(|msg| EngError::BadRequest(msg.clone()))?;
        let integrated = self.is_integrated().unwrap_or(true);
        let cc = self
            .device_attributes_cached()
            .ok()
            .map(|attrs| attrs.compute_capability);
        let on = env_override.unwrap_or_else(|| Self::aux_stream_qualified_default(integrated, cc));
        if !on {
            return Ok(());
        }
        graph::ensure_closed("auxiliary stream setup")?;
        if self.aux_lane.get().is_none() {
            let s = self.stream()?;
            let fork = self.event()?;
            let done = self.event()?;
            let _ = self.aux_lane.set((s, fork, done));
        }
        Ok(())
    }

    /// Returns the initialized auxiliary `(stream, fork_event, done_event)` while active.
    pub(crate) fn aux_lane(&self) -> Option<&(DeviceStream, DeviceEvent, DeviceEvent)> {
        self.aux_lane.get()
    }

    pub(crate) fn memory_info(&self) -> Result<MemoryInfo, EngError> {
        graph::ensure_closed("a memory query")?;
        let _dispatch = self.enter()?;
        let (free, total) = native::memory_info()
            .map_err(|status| native_error(&TERMINAL, memory_info_operation(status), status))?;
        // Idle cache blocks are free to whoever asks next: an allocation frees them if it must.
        let idle = self
            .alloc_cache
            .as_ref()
            .map_or(0, |cache| cache.idle_bytes());
        Ok(MemoryInfo {
            free: free.saturating_add(idle).min(total),
            total,
        })
    }

    /// Cached static device attributes queried at most once through `native/device_info.cu`. Safe
    /// to read on every launch, including inside a CUDA Graph capture window. The underlying query
    /// reads static device properties without allocating, copying, or touching any stream.
    pub(crate) fn device_attributes_cached(
        &self,
    ) -> Result<&native::device_info::DeviceAttributes, EngError> {
        self.ensure_usable()?;
        if let Some(attrs) = self.device_attrs.get() {
            return Ok(attrs);
        }
        let _dispatch = self.enter()?;
        let attrs = native::device_info::device_attributes()
            .map_err(|status| diagnostic_backend_error("device attributes", status))?;
        Ok(self.device_attrs.get_or_init(|| attrs))
    }

    /// The device's static facts for the load-time tuner: multiprocessor count, compute capability,
    /// and PCI bus id. A diagnostic: failures map through the non-latching
    /// `diagnostic_backend_error`, so a driver that refuses the query cannot fail a startup
    /// that used to succeed.
    // The production caller is the tuner line in the next commit.
    #[allow(dead_code)]
    pub(crate) fn device_attributes(
        &self,
    ) -> Result<native::device_info::DeviceAttributes, EngError> {
        graph::ensure_closed("a device query")?;
        self.device_attributes_cached().cloned()
    }

    /// Whether this context's bound device shares physical memory with the host
    /// (`cudaDevAttrIntegrated`, e.g. Jetson SoC), cached once using non-latching error mapping.
    pub(crate) fn is_integrated(&self) -> Result<bool, EngError> {
        self.ensure_usable()?;
        if let Some(&val) = self.integrated.get() {
            return Ok(val);
        }
        let _dispatch = self.enter()?;
        let val = native::device_info::device_integrated()
            .map_err(|status| diagnostic_backend_error("device integrated", status))?;
        Ok(*self.integrated.get_or_init(|| val))
    }

    /// Stable physical-device identifier shared across [`CudaContext`] leases and ledgers on the
    /// same accelerator (`cuda:pci:<bus_id>` normalized for a reported bus ID,
    /// else `cuda:ord:<ordinal>`).
    pub(crate) fn physical_device_key(&self) -> String {
        let bus = self
            .device_attributes_cached()
            .ok()
            .map(|attrs| attrs.bus_id.as_str());
        crate::family::mem::canonical_gpu_device_key(bus, self.device())
    }

    /// This context's device capability record, built at most once from the cached static
    /// attributes. Safe to call on every launch (including inside a CUDA Graph capture window):
    /// after the first call it reads the cache only. Whether this device shares memory with the
    /// host, from `cudaDevAttrIntegrated`. A driver that refuses the query leaves the fact unknown
    /// rather than failing startup: an unknown fact denies a capability, it never grants one.
    fn device_integrated(&self) -> Option<bool> {
        let _dispatch = self.enter().ok()?;
        native::device_info::device_integrated().ok()
    }

    pub(crate) fn device_ref(&self) -> Result<&DeviceRef, EngError> {
        if let Some(device) = self.device_record.get() {
            return Ok(device);
        }
        let attrs = self.device_attributes_cached()?;
        let integrated = self.device_integrated();
        Ok(self.device_record.get_or_init(|| {
            let mut record = device_record_of(attrs);
            record.integrated = integrated;
            record
        }))
    }

    /// The device's multiprocessor count, from its capability record: the figure the prefill
    /// sizing budgets against. A record that carries none is a refusal.
    pub(crate) fn device_multiprocessors(&self) -> Result<usize, EngError> {
        multiprocessors_of(self.device_ref()?)
    }

    /// Whether the bound device is Ampere (`sm_80`) or newer.
    pub(crate) fn is_ampere(&self) -> Result<bool, EngError> {
        Ok(self.device_attributes_cached()?.compute_capability >= (8, 0))
    }

    /// The driver's module loading mode: 1 is `CU_MODULE_EAGER_LOADING` and 2 is
    /// `CU_MODULE_LAZY_LOADING` (cuda.h of the build image), through the adapter's own query
    /// entry. The device-side observation point of the adapter's eager-loading constructor.
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "the query entry of the eager-loading pins, called by their tests only"
        )
    )]
    pub(crate) fn module_loading_mode(&self) -> Result<i32, EngError> {
        self.ensure_usable()?;
        let _dispatch = self.enter()?;
        native::module_loading_mode()
            .map_err(|status| native_error(&TERMINAL, "inference_cuda_module_loading_mode", status))
    }

    #[cfg(test)]
    pub(crate) fn live_bytes(&self) -> usize {
        LIVE_BYTES.load(Ordering::Acquire)
    }

    #[cfg(test)]
    pub(crate) fn live_owners(&self) -> OwnerCounts {
        OwnerCounts {
            streams: LIVE_STREAMS.load(Ordering::Acquire),
            events: LIVE_EVENTS.load(Ordering::Acquire),
            pinned: LIVE_PINNED.load(Ordering::Acquire),
            graphs: LIVE_GRAPHS.load(Ordering::Acquire),
        }
    }

    #[cfg(test)]
    pub(crate) fn destroy_calls(&self) -> usize {
        DESTROY_CALLS.load(Ordering::Acquire)
    }

    #[cfg(test)]
    pub(crate) fn workspace_allocations(&self) -> usize {
        self.workspace_allocations.get()
    }

    /// Successful `ctx.alloc` requests. Native upload/workspace allocations are separate.
    #[cfg(all(test, feature = "native-cuda"))]
    pub(crate) fn successful_allocations(&self) -> usize {
        self.successful_allocations.get()
    }

    #[cfg(test)]
    pub(crate) fn workspace_bytes(&self) -> usize {
        self.workspace.borrow().buffer.bytes()
    }

    /// Copies `bytes` into a new device allocation. Empty input is a
    /// `BadRequest`, because the device holds no zero-length allocation.
    pub(crate) fn upload(&self, bytes: &[u8]) -> Result<DeviceBuffer, EngError> {
        self.ensure_usable()?;
        graph::ensure_closed("an upload")?;
        if bytes.is_empty() {
            return Err(EngError::BadRequest("cuda upload of zero bytes".to_owned()));
        }
        let _dispatch = self.enter()?;
        if self.alloc_cache.is_some() {
            let buffer = self.alloc(bytes.len())?;
            let BufferStorage::Device(raw, _) = &buffer.storage else {
                unreachable!("newly owned cached buffer holds device backing");
            };
            if let Some(cache) = &buffer.alloc_cache {
                cache.copy(raw, bytes)?;
            } else {
                native::upload_at(raw, 0, bytes).map_err(device_error)?;
            }
            return Ok(buffer);
        }
        let raw = native::upload(bytes).map_err(device_error)?;
        Ok(self.wrap(raw))
    }

    /// Copies `bytes` into a new uncached device allocation, for ledger-charged backing.
    pub(crate) fn upload_uncached(&self, bytes: &[u8]) -> Result<DeviceBuffer, EngError> {
        self.ensure_usable()?;
        graph::ensure_closed("an uncached upload")?;
        if bytes.is_empty() {
            return Err(EngError::BadRequest("cuda upload of zero bytes".to_owned()));
        }
        let _dispatch = self.enter()?;
        let raw = native::upload(bytes).map_err(device_error)?;
        Ok(self.wrap(raw))
    }

    /// Writes `bytes` into an existing device buffer at `offset` (the
    /// prefix snapshot restore refills planes without reallocating).
    pub(crate) fn upload_at(
        &self,
        buffer: &DeviceBuffer,
        offset: usize,
        bytes: &[u8],
    ) -> Result<(), EngError> {
        self.ensure_usable()?;
        graph::ensure_closed("an upload")?;
        if let BufferStorage::ArenaSlice(slice) = &buffer.storage {
            let in_range = offset
                .checked_add(bytes.len())
                .is_some_and(|end| end <= slice.len);
            if bytes.is_empty() || !in_range {
                return Err(EngError::BadRequest(format!(
                    "cuda upload of {} bytes at {} into a buffer of {} bytes",
                    bytes.len(),
                    offset,
                    slice.len
                )));
            }
            return self.upload_at(&slice.backing.buffer, slice.offset + offset, bytes);
        }
        let raw = self.owned(buffer)?;
        let in_range = offset
            .checked_add(bytes.len())
            .is_some_and(|end| end <= raw.bytes());
        if bytes.is_empty() || !in_range {
            return Err(EngError::BadRequest(format!(
                "cuda upload of {} bytes at {} into a buffer of {} bytes",
                bytes.len(),
                offset,
                raw.bytes()
            )));
        }
        let _dispatch = self.enter()?;
        host_write(buffer, raw, offset, bytes)
    }

    /// Copies a device buffer back to the host. `out` must not be longer than the buffer. The
    /// device chain reads kernel outputs and the small values a caller must see. The same-stream
    /// cudaMemcpy provides ordering for launch-only kernels.
    pub(crate) fn download(&self, buffer: &DeviceBuffer, out: &mut [u8]) -> Result<(), EngError> {
        self.ensure_usable()?;
        graph::ensure_closed("a download")?;
        if let BufferStorage::ArenaSlice(slice) = &buffer.storage {
            if out.is_empty() || out.len() > slice.len {
                return Err(EngError::BadRequest(format!(
                    "cuda download of {} bytes from a buffer of {} bytes",
                    out.len(),
                    slice.len
                )));
            }
            return self.download_range(buffer.range(0, out.len())?, out);
        }
        let raw = self.owned(buffer)?;
        if out.is_empty() || out.len() > raw.bytes() {
            return Err(EngError::BadRequest(format!(
                "cuda download of {} bytes from a buffer of {} bytes",
                out.len(),
                raw.bytes()
            )));
        }
        let _dispatch = self.enter()?;
        native::download(raw, out).map_err(device_error)
    }

    /// Copies the first `out.len()` bytes of `range` into host memory.
    pub(crate) fn download_range(
        &self,
        range: DeviceRange<'_>,
        out: &mut [u8],
    ) -> Result<(), EngError> {
        self.ensure_usable()?;
        graph::ensure_closed("a download")?;
        let raw = self.owned(range.buffer())?;
        if out.is_empty() || out.len() > range.bytes() {
            return Err(EngError::BadRequest(format!(
                "cuda download of {} bytes from a range of {} bytes",
                out.len(),
                range.bytes()
            )));
        }
        let _dispatch = self.enter()?;
        native::download_at(raw, range.offset(), out).map_err(device_error)
    }

    /// Reads a Q4_K, Q6_K, Q8_0 or Q5_0 tensor through `read` in chunks of whole
    /// 8-row groups, repacks each chunk on the host and uploads its tiles.
    ///
    /// A chunk holds as many groups as fit in `chunk_limit` tile bytes, and
    /// at least one. The device buffer is allocated once up front.
    ///
    /// Returns `Checkpoint` naming the tensor for another type, a shape the tiles cannot hold, or a
    /// wrong source length. A Q6_K or Q8_0 scale outside the fp16 range is the caller's to reject
    /// with [`check_q6k_scales`] or [`check_q8_0_scales`], which the load does during planning.
    /// Returns `MemoryPlan` for tiles the device cannot hold or chunks the host cannot allocate. An
    /// error from `read` is returned unchanged. A repack failure is an adapter failure
    /// and terminal. A failed read or upload drops the device owner. Cleanup runs only while the
    /// backend remains usable.
    pub(crate) fn upload_tiled(
        &self,
        tensor: QuantTensor<'_>,
        chunk_limit: usize,
        read: BlockReader<'_>,
    ) -> Result<TiledWeight, EngError> {
        self.ensure_usable()?;
        graph::ensure_closed("a tiled upload")?;
        let tiled = checked_tiled(tensor)?;
        let tile_bytes = tiled
            .tile_vecs()
            .and_then(|vecs| vecs.checked_mul(size_of::<TileVec>()))
            .ok_or_else(|| {
                EngError::MemoryPlan(format!(
                    "{ALLOCATE_OPERATION}: tiles of tensor {} overflow the address space",
                    tensor.name
                ))
            })?;
        let buffer = self.alloc(tile_bytes)?;
        let plan = ChunkPlan::new(tensor, tiled, tile_bytes, chunk_limit);
        self.upload_groups(plan, &buffer, read)?;
        Ok(TiledWeight { buffer, tiled })
    }

    /// Returns `x · Wᵀ` for `x.len() / k` tokens of `k` values each.
    ///
    /// Returns `BadRequest` for an `x` that is not a whole number of tokens, holds none, or holds
    /// more than the matmul accepts. A weight belonging to another context returns the same error.
    pub(crate) fn linear(&self, weight: &TiledWeight, x: &[f32]) -> Result<Vec<f32>, EngError> {
        self.linear_rows(weight, 0, weight.tiled.n_rows, x)
    }

    /// Like [`Self::linear`], for the `rows` rows of the weight from row `first` on, without
    /// copying them. The tiles are group-major. Thus a run of whole 8-row groups is contiguous in
    /// the device buffer, and the matmul reads it at a byte offset. One expert of a stacked 3-D
    /// tensor is such a run. The result holds `rows` values per token.
    ///
    /// Returns `BadRequest` for a `first` or `rows` that is not a multiple of 8, for `rows` equal
    /// to 0, or for a range ending past the weight. The input conditions of [`Self::linear`] return
    /// the same error.
    ///
    /// Uses the context's workspace. Allocates only for a call larger than every earlier call
    /// (see `workspace`).
    pub(crate) fn linear_rows(
        &self,
        weight: &TiledWeight,
        first: usize,
        rows: usize,
        x: &[f32],
    ) -> Result<Vec<f32>, EngError> {
        self.ensure_usable()?;
        graph::ensure_closed("a blocking linear call")?;
        let raw = self.owned(&weight.buffer)?;
        let (view, offset) = row_range(weight.tiled, first, rows)?;
        let tokens = token_count(view, x.len())?;
        let mut y = host_floats(tokens * view.n_rows)?;
        let k_x = native::activation_k(view.ty, view.k);
        let need = native::activation_bytes(view.n_rows, k_x, tokens)
            .map_err(|status| native_error(&TERMINAL, ADAPTER_OPERATION, status))?;
        let _dispatch = self.enter()?;
        let mut workspace = self
            .workspace
            .try_borrow_mut()
            .map_err(|_| workspace_in_use())?;
        self.reserve_workspace(&mut workspace, need)?;
        // A grow frees the old allocation, and a failed free latches the
        // backend. `enter` checked the latch before that, so check it again.
        self.ensure_usable()?;
        let device = self.owned(&workspace.buffer)?;
        native::linear(view, raw.at(offset), workspace.work(device), x, &mut y)
            .map_err(device_error)?;
        Ok(y)
    }

    /// Returns `W · x` for a contiguous row-major F32 weight of `[rows, columns]`.
    /// Rejects invalid shapes, extents, inputs and foreign buffers as `BadRequest`.
    /// This staged binding has no production family caller yet.
    #[allow(
        dead_code,
        reason = "staged Nemotron F32 binding; family caller follows separately"
    )]
    pub(crate) fn linear_f32(
        &self,
        weight: &DeviceBuffer,
        shape: [usize; 2],
        x: &[f32],
    ) -> Result<Vec<f32>, EngError> {
        self.ensure_usable()?;
        let raw = self.owned(weight)?;
        let (weight_bytes, need) = native::f32_projection_bytes(shape).ok_or_else(|| {
            EngError::BadRequest("cuda F32 projection shape is empty or overflows".to_owned())
        })?;
        if raw.bytes() < weight_bytes || x.len() != shape[1] || !x.iter().all(|v| v.is_finite()) {
            return Err(EngError::BadRequest(
                "cuda F32 projection requires sufficient weight bytes and one finite input row"
                    .to_owned(),
            ));
        }
        let mut y = host_floats(shape[0])?;
        let _dispatch = self.enter()?;
        let mut workspace = self
            .workspace
            .try_borrow_mut()
            .map_err(|_| workspace_in_use())?;
        self.reserve_workspace(&mut workspace, need)?;
        // Growth frees the old allocation, which can latch a terminal failure.
        self.ensure_usable()?;
        let device = self.owned(&workspace.buffer)?;
        native::linear_f32(raw, shape, workspace.work(device), x, &mut y).map_err(device_error)?;
        Ok(y)
    }

    /// Computes `W_nvfp4 * x` for one finite host row against packed NVFP4
    /// device weights, without expanding the matrix to F32 on the host.
    /// `packed` holds one nibble per value, low nibble first, `scale` one
    /// E4M3FN byte per group of sixteen values, both row-major, and
    /// `weight_scale_2` is the F32 per-tensor multiplier. Returns
    /// `BadRequest` for a shape, extent or input the host reference rejects,
    /// and for a group scale or decoded weight the device flags as not
    /// finite.
    pub(crate) fn nvfp4_matvec(
        &self,
        packed: &DeviceBuffer,
        scale: &DeviceBuffer,
        weight_scale_2: f32,
        shape: [usize; 2],
        x: &[f32],
    ) -> Result<Vec<f32>, EngError> {
        self.nvfp4_matvec_range(
            packed.range(0, packed.bytes())?,
            scale.range(0, scale.bytes())?,
            weight_scale_2,
            shape,
            x,
        )
    }

    pub(crate) fn nvfp4_matvec_range(
        &self,
        packed: DeviceRange<'_>,
        scale: DeviceRange<'_>,
        weight_scale_2: f32,
        shape: [usize; 2],
        x: &[f32],
    ) -> Result<Vec<f32>, EngError> {
        self.ensure_usable()?;
        let packed_raw = self.raw_range(&packed)?;
        let scale_raw = self.raw_range(&scale)?;
        let (packed_bytes, scale_bytes, need) =
            native::nvfp4_matvec_bytes(shape).ok_or_else(|| {
                EngError::BadRequest(
                    "cuda NVFP4 matvec: matrix dimensions must be positive and group aligned"
                        .to_owned(),
                )
            })?;
        if packed.bytes() != packed_bytes {
            return Err(EngError::BadRequest(
                "cuda NVFP4 matvec: stored packed bytes differ from the matrix shape".to_owned(),
            ));
        }
        if scale.bytes() != scale_bytes {
            return Err(EngError::BadRequest(
                "cuda NVFP4 matvec: stored scale bytes differ from the matrix shape".to_owned(),
            ));
        }
        if x.len() != shape[1] || !x.iter().all(|v| v.is_finite()) {
            return Err(EngError::BadRequest(
                "cuda NVFP4 matvec requires one finite activation row of the weight width"
                    .to_owned(),
            ));
        }
        if !weight_scale_2.is_finite() || weight_scale_2 <= 0.0 {
            return Err(EngError::BadRequest(
                "cuda NVFP4 matvec: weight_scale_2 must be finite and positive".to_owned(),
            ));
        }
        launch::require_apart(
            &launch::Claim::of("weight codes", &packed, packed.bytes()),
            &launch::Claim::of("weight scales", &scale, scale.bytes()),
        )?;
        let mut y = host_floats(shape[0])?;
        let _dispatch = self.enter()?;
        let mut workspace = self
            .workspace
            .try_borrow_mut()
            .map_err(|_| workspace_in_use())?;
        self.reserve_workspace(&mut workspace, need)?;
        // Growth frees the old allocation, which can latch a terminal failure.
        self.ensure_usable()?;
        let device = self.owned(&workspace.buffer)?;
        native::nvfp4_gemv(
            packed_raw,
            scale_raw,
            weight_scale_2,
            shape,
            workspace.work(device),
            x,
            &mut y,
        )
        .map_err(|failure| {
            if failure.status == native::STATUS_INVALID_ARGUMENT {
                EngError::BadRequest(
                    "cuda NVFP4 matvec: a group scale or decoded weight was not finite".to_owned(),
                )
            } else {
                device_error(failure)
            }
        })?;
        Ok(y)
    }

    /// Synchronously computes one BF16 matvec from a resident code buffer.
    /// The device widens the stored 16-bit codes, so the host never
    /// materializes the F32 matrix.
    pub(crate) fn bf16_matvec(
        &self,
        codes: &DeviceBuffer,
        shape: [usize; 2],
        x: &[f32],
    ) -> Result<Vec<f32>, EngError> {
        self.ensure_usable()?;
        let codes_raw = self.owned(codes)?;
        let (codes_bytes, need) = native::bf16_matvec_bytes(shape).ok_or_else(|| {
            EngError::BadRequest("cuda BF16 matvec: matrix dimensions must be positive".to_owned())
        })?;
        if codes.bytes() != codes_bytes {
            return Err(EngError::BadRequest(
                "cuda BF16 matvec: stored code bytes differ from the matrix shape".to_owned(),
            ));
        }
        if x.len() != shape[1] || !x.iter().all(|v| v.is_finite()) {
            return Err(EngError::BadRequest(
                "cuda BF16 matvec requires one finite activation row of the weight width"
                    .to_owned(),
            ));
        }
        let mut y = host_floats(shape[0])?;
        let _dispatch = self.enter()?;
        let mut workspace = self
            .workspace
            .try_borrow_mut()
            .map_err(|_| workspace_in_use())?;
        self.reserve_workspace(&mut workspace, need)?;
        // Growth frees the old allocation, which can latch a terminal failure.
        self.ensure_usable()?;
        let device = self.owned(&workspace.buffer)?;
        native::bf16_gemv(codes_raw, shape, workspace.work(device), x, &mut y).map_err(
            |failure| {
                if failure.status == native::STATUS_INVALID_ARGUMENT {
                    EngError::BadRequest(
                        "cuda BF16 matvec: a widened weight was not finite".to_owned(),
                    )
                } else {
                    device_error(failure)
                }
            },
        )?;
        Ok(y)
    }

    /// Little-endian host bytes of one descriptor table, for small uploads
    /// that die with the call that consumes them.
    fn table_bytes(values: &[u64]) -> Vec<u8> {
        values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect()
    }

    /// Little-endian host bytes of one f32 row (per-expert scale factors).
    fn scale_bytes(values: &[f32]) -> Vec<u8> {
        values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect()
    }

    /// Reference batch using the qualified single-row GPU GEMV for each pair.
    /// The old native batch returns zero, so it is not used for flag-off runs.
    #[allow(clippy::too_many_arguments, reason = "mirrors the native batch ABI")]
    pub(crate) fn nvfp4_matvec_batch(
        &self,
        packed: &[&DeviceBuffer],
        scale: &[&DeviceBuffer],
        weight_scales: &[f32],
        shape: [usize; 2],
        x: &[f32],
    ) -> Result<Vec<f32>, EngError> {
        self.nvfp4_batch_impl(packed, scale, weight_scales, shape, x, false)
    }

    /// NVFP4 grouped GEMM: FP16 operands, FP32 tensor-core accumulation.
    pub(crate) fn nvfp4_grouped_gemm(
        &self,
        packed: &[&DeviceBuffer],
        scale: &[&DeviceBuffer],
        weight_scales: &[f32],
        shape: [usize; 2],
        x: &[f32],
    ) -> Result<Vec<f32>, EngError> {
        self.nvfp4_batch_impl(packed, scale, weight_scales, shape, x, true)
    }

    fn nvfp4_batch_impl(
        &self,
        packed: &[&DeviceBuffer],
        scale: &[&DeviceBuffer],
        weight_scales: &[f32],
        shape: [usize; 2],
        x: &[f32],
        grouped: bool,
    ) -> Result<Vec<f32>, EngError> {
        self.ensure_usable()?;
        let n = packed.len();
        if n == 0 || scale.len() != n || weight_scales.len() != n {
            return Err(EngError::BadRequest(
                "cuda NVFP4 batch: experts, scales and tables must align".to_owned(),
            ));
        }
        if weight_scales
            .iter()
            .any(|value| !value.is_finite() || *value <= 0.0)
        {
            return Err(EngError::BadRequest(
                "cuda NVFP4 batch: weight_scale_2 values must be finite and positive".to_owned(),
            ));
        }
        let (packed_bytes, scale_bytes, _) =
            native::nvfp4_matvec_bytes(shape).ok_or_else(|| {
                EngError::BadRequest(
                    "cuda NVFP4 batch: dimensions must be positive and group aligned".to_owned(),
                )
            })?;
        for expert in 0..n {
            if packed[expert].bytes() != packed_bytes || scale[expert].bytes() != scale_bytes {
                return Err(EngError::BadRequest(
                    "cuda NVFP4 batch: a payload differs from the batch shape".to_owned(),
                ));
            }
        }
        let (_, need) = native::nvfp4_batch_bytes(n, shape)
            .ok_or_else(|| EngError::BadRequest("cuda NVFP4 batch: extents overflow".to_owned()))?;
        if x.len() != need.x / size_of::<f32>() || !x.iter().all(|v| v.is_finite()) {
            return Err(EngError::BadRequest(
                "cuda NVFP4 batch needs one finite input row per expert of the width".to_owned(),
            ));
        }
        let packed_raws: Vec<_> = packed
            .iter()
            .map(|buffer| self.owned(buffer))
            .collect::<Result<Vec<_>, _>>()?;
        let scale_raws: Vec<_> = scale
            .iter()
            .map(|buffer| self.owned(buffer))
            .collect::<Result<Vec<_>, _>>()?;
        if !grouped {
            // The legacy native batch returns zeros; keep flag-off on the qualified GPU reference.
            let mut output = host_floats(need.y / size_of::<f32>())?;
            for pair in 0..n {
                let values = self.nvfp4_matvec(
                    packed[pair],
                    scale[pair],
                    weight_scales[pair],
                    shape,
                    &x[pair * shape[1]..(pair + 1) * shape[1]],
                )?;
                output[pair * shape[0]..(pair + 1) * shape[0]].copy_from_slice(&values);
            }
            return Ok(output);
        }
        let packed_table: Vec<u64> = packed_raws.iter().map(|raw| raw.address()).collect();
        let scale_table: Vec<u64> = scale_raws.iter().map(|raw| raw.address()).collect();
        let mut y = host_floats(n * shape[0])?;
        // shortcut: the shared workspace cannot grow to batch size without
        // freeing the old allocation (which latches terminal); a dedicated
        // buffer serves the batch. Layout: x, then xf at a 16-byte boundary,
        // then y at a 4-byte boundary; x and y are float arrays so already 4.
        let xf_offset = need.x.checked_next_multiple_of(16).ok_or_else(|| {
            EngError::BadRequest("cuda NVFP4 batch: workspace extents overflow".to_owned())
        })?;
        let y_offset = xf_offset
            .checked_add(need.xf)
            .and_then(|end| end.checked_next_multiple_of(4))
            .ok_or_else(|| {
                EngError::BadRequest("cuda NVFP4 batch: workspace extents overflow".to_owned())
            })?;
        let total = y_offset.checked_add(need.y).ok_or_else(|| {
            EngError::BadRequest("cuda NVFP4 batch: workspace extents overflow".to_owned())
        })?;
        let batch_scratch = self.allocate_zeroed(total)?;
        let _dispatch = self.enter()?;
        let packed_table_device = self.upload(&Self::table_bytes(&packed_table))?;
        let scale_table_device = self.upload(&Self::table_bytes(&scale_table))?;
        let scales_device = self.upload(&Self::scale_bytes(weight_scales))?;
        let scratch_raw = self.owned(&batch_scratch)?;
        let batch_work = native::Work {
            device: scratch_raw,
            x: native::Region {
                offset: 0,
                bytes: need.x,
            },
            xf: native::Region {
                offset: xf_offset,
                bytes: need.xf,
            },
            y: native::Region {
                offset: y_offset,
                bytes: need.y,
            },
        };
        native::nvfp4_gemv_batch(
            self.owned(&packed_table_device)?,
            self.owned(&scale_table_device)?,
            self.owned(&scales_device)?,
            n,
            shape,
            batch_work,
            x,
            &mut y,
            grouped,
        )
        .map_err(|failure| {
            if failure.status == native::STATUS_INVALID_ARGUMENT {
                EngError::BadRequest(
                    "cuda NVFP4 batch: invalid weight or FP16 operand overflow".to_owned(),
                )
            } else {
                device_error(failure)
            }
        })?;
        Ok(y)
    }

    /// Synchronously computes one F8_E4M3 matvec from a resident code buffer.
    /// The device decodes the stored codes, so the host never materializes the
    /// F32 matrix (no F32 weight materialization on host or device).
    pub(crate) fn f8_matvec(
        &self,
        codes: &DeviceBuffer,
        weight_scale: f32,
        shape: [usize; 2],
        x: &[f32],
    ) -> Result<Vec<f32>, EngError> {
        self.ensure_usable()?;
        let codes_raw = self.owned(codes)?;
        let (codes_bytes, need) = native::f8_matvec_bytes(shape).ok_or_else(|| {
            EngError::BadRequest("cuda F8 matvec: matrix dimensions must be positive".to_owned())
        })?;
        if codes.bytes() != codes_bytes {
            return Err(EngError::BadRequest(
                "cuda F8 matvec: stored code bytes differ from the matrix shape".to_owned(),
            ));
        }
        if x.len() != shape[1] || !x.iter().all(|v| v.is_finite()) {
            return Err(EngError::BadRequest(
                "cuda F8 matvec requires one finite activation row of the weight width".to_owned(),
            ));
        }
        if !weight_scale.is_finite() || weight_scale <= 0.0 {
            return Err(EngError::BadRequest(
                "cuda F8 matvec: weight_scale must be finite and positive".to_owned(),
            ));
        }
        let mut y = host_floats(shape[0])?;
        let _dispatch = self.enter()?;
        let mut workspace = self
            .workspace
            .try_borrow_mut()
            .map_err(|_| workspace_in_use())?;
        self.reserve_workspace(&mut workspace, need)?;
        // Growth frees the old allocation, which can latch a terminal failure.
        self.ensure_usable()?;
        let device = self.owned(&workspace.buffer)?;
        native::f8_gemv(
            codes_raw,
            weight_scale,
            shape,
            workspace.work(device),
            x,
            &mut y,
        )
        .map_err(|failure| {
            if failure.status == native::STATUS_INVALID_ARGUMENT {
                EngError::BadRequest("cuda F8 matvec: a decoded weight was not finite".to_owned())
            } else {
                device_error(failure)
            }
        })?;
        Ok(y)
    }

    /// Projects through E4M3FN codes with an E8M0 exponent for each block of 32.
    pub(crate) fn mxfp8_matvec(
        &self,
        codes: DeviceRange<'_>,
        scales: DeviceRange<'_>,
        shape: [usize; 2],
        x: &[f32],
    ) -> Result<Vec<f32>, EngError> {
        self.ensure_usable()?;
        let codes_raw = self.raw_range(&codes)?;
        let scales_raw = self.raw_range(&scales)?;
        let invalid = || {
            EngError::BadRequest(
                "cuda MXFP8 matvec: expected packed codes, block scales, and finite activations"
                    .into(),
            )
        };
        let (codes_bytes, need) = native::f8_matvec_bytes(shape).ok_or_else(invalid)?;
        if !shape[1].is_multiple_of(32)
            || codes.bytes() != codes_bytes
            || scales.bytes() != codes_bytes / 32
            || x.len() != shape[1]
            || !x.iter().all(|value| value.is_finite())
        {
            return Err(invalid());
        }
        launch::require_apart(
            &launch::Claim::of("weight codes", &codes, codes.bytes()),
            &launch::Claim::of("weight scales", &scales, scales.bytes()),
        )?;
        let mut y = host_floats(shape[0])?;
        let _dispatch = self.enter()?;
        let mut workspace = self
            .workspace
            .try_borrow_mut()
            .map_err(|_| workspace_in_use())?;
        self.reserve_workspace(&mut workspace, need)?;
        self.ensure_usable()?;
        let device = self.owned(&workspace.buffer)?;
        native::mxfp8_gemv(
            codes_raw,
            scales_raw,
            shape,
            workspace.work(device),
            x,
            &mut y,
        )
        .map_err(|failure| {
            if failure.status == native::STATUS_INVALID_ARGUMENT {
                invalid()
            } else {
                device_error(failure)
            }
        })?;
        Ok(y)
    }

    /// Projects one finite host row and returns the lowest index holding the
    /// largest logit, with its value. The device reduces the row, so the host
    /// receives 8 bytes instead of the whole vocabulary.
    pub(crate) fn linear_argmax_f32(
        &self,
        weight: &DeviceBuffer,
        shape: [usize; 2],
        x: &[f32],
    ) -> Result<(u32, f32), EngError> {
        self.ensure_usable()?;
        let raw = self.owned(weight)?;
        let (weight_bytes, need) = native::f32_projection_bytes(shape).ok_or_else(|| {
            EngError::BadRequest(
                "cuda argmax head: projection needs positive dimensions".to_owned(),
            )
        })?;
        if raw.bytes() < weight_bytes || x.len() != shape[1] || !x.iter().all(|v| v.is_finite()) {
            return Err(EngError::BadRequest(
                "cuda argmax head: projection needs sufficient weight bytes and one finite input row"
                    .to_owned(),
            ));
        }
        let mut scratch_slot = self
            .argmax_scratch
            .try_borrow_mut()
            .map_err(|_| workspace_in_use())?;
        if scratch_slot.is_none() {
            *scratch_slot = Some(self.projection_scratch(native::ARGMAX_SCRATCH_BYTES)?);
        }
        let scratch = self.owned(
            &scratch_slot
                .as_ref()
                .expect("scratch was just ensured")
                .buffer,
        )?;
        let _dispatch = self.enter()?;
        let mut workspace = self
            .workspace
            .try_borrow_mut()
            .map_err(|_| workspace_in_use())?;
        self.reserve_workspace(&mut workspace, need)?;
        self.ensure_usable()?;
        let device = self.owned(&workspace.buffer)?;
        native::linear_argmax_f32(raw, shape, workspace.work(device), scratch, x).map_err(
            |failure| {
                if failure.status == native::STATUS_INVALID_ARGUMENT {
                    EngError::BadRequest("cuda argmax head: a logit was not finite".to_owned())
                } else {
                    device_error(failure)
                }
            },
        )
    }

    fn ensure_row_score_lane(&self) -> Result<(), EngError> {
        let mut lane = self
            .row_score_lane
            .try_borrow_mut()
            .map_err(|_| workspace_in_use())?;
        if lane.is_none() {
            let stream = self.stream()?;
            let out = self.projection_scratch(64)?;
            self.upload_at(&out.buffer, 0, &[0u8; 64])?;
            *lane = Some((stream, out));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_workspace_projection(
        &self,
        stream: &DeviceStream,
        weight: &DeviceBuffer,
        need: native::Activations,
        x: &[f32],
        row_bytes: usize,
        op_label: &str,
        launch: impl FnOnce(
            &native::RawDevice,
            native::Work<'_>,
            &native::resident::RawStream,
        ) -> Result<(), native::DeviceFailure>,
    ) -> Result<(workspace::Placement, u64, std::time::Instant), EngError> {
        let upload_started = std::time::Instant::now();
        let mut workspace = self
            .workspace
            .try_borrow_mut()
            .map_err(|_| workspace_in_use())?;
        self.reserve_workspace(&mut workspace, need)?;
        self.ensure_usable()?;
        let place = workspace.placement;
        let _ = workspace.buffer.range(place.y.offset, row_bytes)?;
        let x_bytes: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
        workspace
            .buffer
            .write_at_enqueue(stream, place.x.offset, &x_bytes)?;
        let upload_ns = upload_started.elapsed().as_nanos() as u64;
        let launch_started = std::time::Instant::now();
        let _dispatch = self.enter()?;
        let raw_weight = self.owned(weight)?;
        let raw_work = self.owned(&workspace.buffer)?;
        let raw_stream = stream.raw()?;
        launch(raw_weight, workspace.work(raw_work), raw_stream).map_err(|failure| {
            if failure.status == native::STATUS_INVALID_ARGUMENT {
                EngError::BadRequest(format!("{op_label}: invalid projection arguments"))
            } else {
                device_error(failure)
            }
        })?;
        stream.note_enqueue();
        Ok((place, upload_ns, launch_started))
    }

    fn checked_f32_head(
        &self,
        weight: &DeviceBuffer,
        shape: [usize; 2],
        op_label: &str,
    ) -> Result<native::Activations, EngError> {
        let raw = self.owned(weight)?;
        let (weight_bytes, need) = native::f32_projection_bytes(shape).ok_or_else(|| {
            EngError::BadRequest(format!("{op_label}: projection needs positive dimensions"))
        })?;
        if raw.bytes() < weight_bytes {
            return Err(EngError::BadRequest(format!(
                "{op_label}: insufficient weight bytes"
            )));
        }
        Ok(need)
    }

    fn checked_bf16_head(
        &self,
        codes: &DeviceBuffer,
        shape: [usize; 2],
        op_label: &str,
    ) -> Result<native::Activations, EngError> {
        let raw = self.owned(codes)?;
        let (codes_bytes, need) = native::bf16_matvec_bytes(shape)
            .ok_or_else(|| EngError::BadRequest(format!("{op_label}: invalid matrix shape")))?;
        if raw.bytes() != codes_bytes {
            return Err(EngError::BadRequest(format!(
                "{op_label}: code byte count does not match shape"
            )));
        }
        Ok(need)
    }

    fn checked_f8_head(
        &self,
        codes: &DeviceBuffer,
        weight_scale: f32,
        shape: [usize; 2],
        op_label: &str,
    ) -> Result<native::Activations, EngError> {
        let raw = self.owned(codes)?;
        let (codes_bytes, need) = native::f8_matvec_bytes(shape)
            .ok_or_else(|| EngError::BadRequest(format!("{op_label}: invalid matrix shape")))?;
        if raw.bytes() != codes_bytes || !weight_scale.is_finite() || weight_scale <= 0.0 {
            return Err(EngError::BadRequest(format!(
                "{op_label}: code bytes or scale mismatch"
            )));
        }
        Ok(need)
    }

    #[allow(clippy::too_many_arguments)]
    fn workspace_row_score(
        &self,
        weight: &DeviceBuffer,
        shape: [usize; 2],
        need: native::Activations,
        x: &[f32],
        selected: u32,
        sampler_vocab: usize,
        check_xf: bool,
        launch: impl FnOnce(
            &native::RawDevice,
            native::Work<'_>,
            &native::resident::RawStream,
        ) -> Result<(), native::DeviceFailure>,
    ) -> Result<super::resident::top_logits::RowScore, EngError> {
        self.ensure_usable()?;
        graph::ensure_closed("a compact row score")?;
        if !(2..=4_194_304).contains(&sampler_vocab) || sampler_vocab > shape[0] {
            return Err(EngError::BadRequest(format!(
                "cuda compact head: sampler_vocab {sampler_vocab} invalid for {} rows",
                shape[0]
            )));
        }
        if usize::try_from(selected)
            .ok()
            .is_none_or(|token| token >= sampler_vocab)
        {
            return Err(EngError::BadRequest(format!(
                "cuda compact head: selected token {selected} outside sampler_vocab {sampler_vocab}"
            )));
        }
        if x.len() != shape[1] || !x.iter().all(|v| v.is_finite()) {
            return Err(EngError::BadRequest(
                "cuda compact head: expected finite input row matching columns".to_owned(),
            ));
        }
        let row_bytes = sampler_vocab
            .checked_mul(4)
            .ok_or_else(|| EngError::BadRequest("score: vocabulary overflows bytes".to_owned()))?;
        let lane_started = std::time::Instant::now();
        self.ensure_row_score_lane()?;
        let lane = self
            .row_score_lane
            .try_borrow()
            .map_err(|_| workspace_in_use())?;
        let (stream, out) = lane.as_ref().expect("row_score_lane just ensured");
        let out = &out.buffer;
        let _ = out.range(0, 60)?;
        self.check_launch_stream(stream)?;
        let lane_ns = lane_started.elapsed().as_nanos() as u64;

        let (place, proj_upload_ns, launch_started) = self.launch_workspace_projection(
            stream,
            weight,
            need,
            x,
            row_bytes,
            "cuda compact head",
            launch,
        )?;
        let upload_ns = lane_ns.saturating_add(proj_upload_ns);
        let workspace = self
            .workspace
            .try_borrow()
            .map_err(|_| workspace_in_use())?;
        if let Err(err) = (|| -> Result<(), EngError> {
            self.row_score_launch(
                stream,
                workspace.buffer.range(place.y.offset, row_bytes)?,
                sampler_vocab,
                selected,
                out.range(0, 60)?,
            )
        })() {
            let _ = stream.synchronize();
            return Err(err);
        }
        let launch_ns = launch_started.elapsed().as_nanos() as u64;
        self.finish_row_score_into_with_xf(
            stream,
            sampler_vocab,
            check_xf.then_some((&workspace.buffer, place.xf.offset)),
            out,
            upload_ns,
            launch_ns,
        )
    }

    /// Projects one row into the workspace and draws one token via device shortlist.
    /// Reads back `176–240 B/tok`, or uses a bitmask-fused masked shortlist for `Some(bitmask)`.
    ///
    /// Validates sampler and bitmask preconditions before allocating scratch or launching. With
    /// `check_xf`, coalesces the `xf` finiteness flag into the shortlist readback so non-finite
    /// BF16/F8 weights fail before decoding `y` or mutating `sampler`.
    #[allow(clippy::too_many_arguments)]
    fn workspace_shortlist_sample(
        &self,
        weight: &DeviceBuffer,
        shape: [usize; 2],
        need: native::Activations,
        x: &[f32],
        sampler: &mut crate::family::sampler::Sampler,
        sampler_vocab: usize,
        bitmask: Option<&crate::tokenizer::lazy_grammar::LogitBitmask>,
        check_xf: bool,
        launch: impl FnOnce(
            &native::RawDevice,
            native::Work<'_>,
            &native::resident::RawStream,
        ) -> Result<(), native::DeviceFailure>,
    ) -> Result<u32, EngError> {
        use crate::family::step::tail;
        use crate::kernels::cuda::resident::{logit_mask, shortlist};

        self.ensure_usable()?;
        graph::ensure_closed("a shortlist row sample")?;
        if !(1..=4_194_304).contains(&sampler_vocab) || sampler_vocab > shape[0] {
            return Err(EngError::BadRequest(format!(
                "cuda shortlist head: sampler_vocab {sampler_vocab} invalid for {} rows",
                shape[0]
            )));
        }
        if x.len() != shape[1] || !x.iter().all(|v| v.is_finite()) {
            return Err(EngError::BadRequest(
                "cuda shortlist head: expected finite input row matching columns".to_owned(),
            ));
        }
        let needed_mask_bytes = match bitmask {
            None => {
                if sampler.is_grammar_mask_active()
                    || !sampler.can_take_device_shortlist(shortlist::K as u32)
                {
                    return Err(EngError::BadRequest(
                        "cuda shortlist head: sampler is ineligible for unmasked device shortlist"
                            .to_owned(),
                    ));
                }
                None
            }
            Some(mask) => {
                if !sampler.can_shortlist_sample_masked(false) {
                    return Err(EngError::BadRequest(
                        "cuda shortlist head: sampler is ineligible for masked device shortlist"
                            .to_owned(),
                    ));
                }
                let geom = logit_mask::plan_geometry(1, sampler_vocab)?;
                if mask.vocab < sampler_vocab || mask.as_words().len() < geom.mask_words {
                    return Err(EngError::BadRequest(format!(
                        "logit bitmask covers {} tokens ({} words), but vocab {sampler_vocab} needs {} words",
                        mask.vocab,
                        mask.as_words().len(),
                        geom.mask_words
                    )));
                }
                Some(geom.mask_bytes)
            }
        };
        let row_bytes = sampler_vocab.checked_mul(4).ok_or_else(|| {
            EngError::BadRequest("shortlist: vocabulary overflows bytes".to_owned())
        })?;
        self.ensure_row_score_lane()?;
        {
            let mut slot = self
                .row_shortlist_scratch
                .try_borrow_mut()
                .map_err(|_| workspace_in_use())?;
            if slot.is_none() {
                let bytes = shortlist::MASS_SCRATCH_BYTES + 4;
                let scratch = DeviceBuffer::allocate(&self.lease, bytes)?;
                let lane = self
                    .row_score_lane
                    .try_borrow()
                    .map_err(|_| workspace_in_use())?;
                let (stream, _) = lane.as_ref().expect("row_score_lane just ensured");
                let zero_res = scratch.zero_at(stream, 0, bytes);
                let sync_res = stream.synchronize();
                zero_res?;
                sync_res?;
                *slot = Some((scratch, None));
            }
            if let Some(mask_bytes) = needed_mask_bytes {
                let (_, mask_slot) = slot.as_mut().expect("row_shortlist_scratch just ensured");
                if mask_slot
                    .as_ref()
                    .is_none_or(|buf| buf.bytes() < mask_bytes)
                {
                    *mask_slot = Some(DeviceBuffer::allocate(&self.lease, mask_bytes)?);
                }
            }
        }
        let lane = self
            .row_score_lane
            .try_borrow()
            .map_err(|_| workspace_in_use())?;
        let (stream, _) = lane.as_ref().expect("row_score_lane just ensured");
        self.check_launch_stream(stream)?;
        let (place, _, _) = self.launch_workspace_projection(
            stream,
            weight,
            need,
            x,
            row_bytes,
            "cuda shortlist head",
            launch,
        )?;
        let workspace = self
            .workspace
            .try_borrow()
            .map_err(|_| workspace_in_use())?;
        // BF16/F8 kernels skip writing y[row] on non-finite weights, so coalesce `xf` into the
        // single shortlist D2H readback and check it before decoding `y` or mutating `sampler`.
        let xf_range = check_xf
            .then(|| workspace.buffer.range(place.xf.offset, 4))
            .transpose()?;
        let scratch_ref = self
            .row_shortlist_scratch
            .try_borrow()
            .map_err(|_| workspace_in_use())?;
        let (scratch, mask_slot) = scratch_ref
            .as_ref()
            .expect("row_shortlist_scratch just ensured");
        let logits_range = workspace.buffer.range(place.y.offset, row_bytes)?;
        let scratch_range = scratch.range(0, scratch.bytes())?;
        let picked = match bitmask {
            Some(mask) => {
                let mask_buf = mask_slot.as_ref().expect("mask buffer just ensured");
                tail::sample_shortlist_masked_range_with_xf(
                    self,
                    stream,
                    logits_range,
                    scratch_range,
                    mask_buf.range(0, mask_buf.bytes())?,
                    mask,
                    sampler,
                    sampler_vocab,
                    xf_range,
                )
            }
            None => tail::sample_shortlist_range_with_xf(
                self,
                stream,
                logits_range,
                scratch_range,
                sampler,
                sampler_vocab,
                xf_range,
            ),
        };
        if picked.is_err() {
            let _ = stream.synchronize();
        }
        picked
    }

    /// Projects one finite F32 row on the device and returns the 60-byte compact row score.
    pub(crate) fn linear_row_score_f32(
        &self,
        weight: &DeviceBuffer,
        shape: [usize; 2],
        x: &[f32],
        selected: u32,
        sampler_vocab: usize,
    ) -> Result<super::resident::top_logits::RowScore, EngError> {
        let need = self.checked_f32_head(weight, shape, "cuda compact head")?;
        self.workspace_row_score(
            weight,
            shape,
            need,
            x,
            selected,
            sampler_vocab,
            false,
            |w, work, s| native::linear_f32_launch(w, shape, work, s),
        )
    }

    /// Enqueues one BF16 matvec over caller-owned device ranges on `stream` with no wait.
    pub(crate) fn bf16_gemv_launch_on(
        &self,
        stream: &DeviceStream,
        codes: &DeviceBuffer,
        shape: [usize; 2],
        x: DeviceRange<'_>,
        y: DeviceRange<'_>,
        flag: DeviceRange<'_>,
    ) -> Result<(), EngError> {
        let need = self.checked_bf16_head(codes, shape, "cuda bf16 gemv launch")?;
        let codes_range = self.raw_range(&codes.range(0, codes.bytes())?)?;
        let xr = self.raw_range(&x)?;
        let yr = self.raw_range(&y)?;
        let fr = self.raw_range(&flag)?;
        native::validate_range_gemv_workspace(
            codes_range,
            codes_range.bytes(),
            align_of::<u16>(),
            xr,
            yr,
            fr,
            need,
        )
        .map_err(|_| {
            EngError::BadRequest(
                "cuda bf16 gemv launch: misaligned, undersized, or overlapping ranges".into(),
            )
        })?;
        self.launch_on(stream, |raw| {
            native::bf16_gemv_launch_ranges(codes_range, shape, xr, yr, fr, raw)
        })
    }

    /// Enqueues one F8_E4M3 matvec over caller-owned device ranges on `stream` with no wait.
    #[allow(
        clippy::too_many_arguments,
        reason = "forwards scale, shape, and device ranges"
    )]
    pub(crate) fn f8_gemv_launch_on(
        &self,
        stream: &DeviceStream,
        codes: &DeviceBuffer,
        weight_scale: f32,
        shape: [usize; 2],
        x: DeviceRange<'_>,
        y: DeviceRange<'_>,
        flag: DeviceRange<'_>,
    ) -> Result<(), EngError> {
        let need = self.checked_f8_head(codes, weight_scale, shape, "cuda f8 gemv launch")?;
        let codes_range = self.raw_range(&codes.range(0, codes.bytes())?)?;
        let xr = self.raw_range(&x)?;
        let yr = self.raw_range(&y)?;
        let fr = self.raw_range(&flag)?;
        native::validate_range_gemv_workspace(
            codes_range,
            codes_range.bytes(),
            1,
            xr,
            yr,
            fr,
            need,
        )
        .map_err(|_| {
            EngError::BadRequest(
                "cuda f8 gemv launch: misaligned, undersized, or overlapping ranges".into(),
            )
        })?;
        self.launch_on(stream, |raw| {
            native::f8_gemv_launch_ranges(codes_range, weight_scale, shape, xr, yr, fr, raw)
        })
    }

    /// Projects one BF16 resident row on the device and returns the 60-byte compact row score.
    pub(crate) fn bf16_matvec_row_score(
        &self,
        codes: &DeviceBuffer,
        shape: [usize; 2],
        x: &[f32],
        selected: u32,
        sampler_vocab: usize,
    ) -> Result<super::resident::top_logits::RowScore, EngError> {
        let need = self.checked_bf16_head(codes, shape, "cuda bf16 compact head")?;
        self.workspace_row_score(
            codes,
            shape,
            need,
            x,
            selected,
            sampler_vocab,
            true,
            |w, work, s| native::bf16_gemv_launch(w, shape, work, s),
        )
    }

    /// Projects one F8_E4M3 resident row on the device and returns the 60-byte compact row score.
    pub(crate) fn f8_matvec_row_score(
        &self,
        codes: &DeviceBuffer,
        weight_scale: f32,
        shape: [usize; 2],
        x: &[f32],
        selected: u32,
        sampler_vocab: usize,
    ) -> Result<super::resident::top_logits::RowScore, EngError> {
        let need = self.checked_f8_head(codes, weight_scale, shape, "cuda f8 compact head")?;
        self.workspace_row_score(
            codes,
            shape,
            need,
            x,
            selected,
            sampler_vocab,
            true,
            |w, work, s| native::f8_gemv_launch(w, weight_scale, shape, work, s),
        )
    }

    /// Projects one finite F32 row on the device and draws one token via device shortlist.
    pub(crate) fn linear_shortlist_sample_f32(
        &self,
        weight: &DeviceBuffer,
        shape: [usize; 2],
        x: &[f32],
        sampler: &mut crate::family::sampler::Sampler,
        sampler_vocab: usize,
        bitmask: Option<&crate::tokenizer::lazy_grammar::LogitBitmask>,
    ) -> Result<u32, EngError> {
        let need = self.checked_f32_head(weight, shape, "cuda shortlist head")?;
        self.workspace_shortlist_sample(
            weight,
            shape,
            need,
            x,
            sampler,
            sampler_vocab,
            bitmask,
            false,
            |w, work, s| native::linear_f32_launch(w, shape, work, s),
        )
    }

    /// Projects one BF16 resident row on the device and draws one token via device shortlist.
    pub(crate) fn bf16_matvec_shortlist_sample(
        &self,
        codes: &DeviceBuffer,
        shape: [usize; 2],
        x: &[f32],
        sampler: &mut crate::family::sampler::Sampler,
        sampler_vocab: usize,
        bitmask: Option<&crate::tokenizer::lazy_grammar::LogitBitmask>,
    ) -> Result<u32, EngError> {
        let need = self.checked_bf16_head(codes, shape, "cuda bf16 shortlist head")?;
        self.workspace_shortlist_sample(
            codes,
            shape,
            need,
            x,
            sampler,
            sampler_vocab,
            bitmask,
            true,
            |w, work, s| native::bf16_gemv_launch(w, shape, work, s),
        )
    }

    /// Projects one F8_E4M3 resident row on the device and draws one token via device shortlist.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn f8_matvec_shortlist_sample(
        &self,
        codes: &DeviceBuffer,
        weight_scale: f32,
        shape: [usize; 2],
        x: &[f32],
        sampler: &mut crate::family::sampler::Sampler,
        sampler_vocab: usize,
        bitmask: Option<&crate::tokenizer::lazy_grammar::LogitBitmask>,
    ) -> Result<u32, EngError> {
        let need = self.checked_f8_head(codes, weight_scale, shape, "cuda f8 shortlist head")?;
        self.workspace_shortlist_sample(
            codes,
            shape,
            need,
            x,
            sampler,
            sampler_vocab,
            bitmask,
            true,
            |w, work, s| native::f8_gemv_launch(w, weight_scale, shape, work, s),
        )
    }

    /// Whether freeing the allocation cache's idle blocks leaves room for `bytes`.
    fn idle_makes_room(&self, bytes: usize) -> bool {
        self.alloc_cache
            .as_ref()
            .is_some_and(|cache| cache.idle_bytes() > 0)
            && self.memory_info().is_ok_and(|info| bytes <= info.free)
    }

    fn alloc(&self, bytes: usize) -> Result<DeviceBuffer, EngError> {
        let attempt = || match &self.alloc_cache {
            Some(cache) if bytes <= cache.max_block() => cache.allocate(bytes),
            _ => DeviceBuffer::allocate(&self.lease, bytes),
        };
        let buffer = match attempt() {
            // Idle cache blocks count as free memory: a card they fill frees them and tries
            // again when that leaves room for the block.
            Err(EngError::MemoryPlan(_)) if self.idle_makes_room(bytes) => {
                self.drain_alloc_cache()?;
                attempt()?
            }
            result => result?,
        };
        #[cfg(all(test, feature = "native-cuda"))]
        self.successful_allocations
            .set(self.successful_allocations.get().saturating_add(1));
        Ok(buffer)
    }

    /// Test builds: counts one launch of a K-row kernel.
    #[cfg(test)]
    pub(in crate::kernels::cuda) fn note_row_kernel(
        &self,
        kernel: crate::kernels::row_launches::RowKernel,
    ) {
        let mut counts = self.row_launches.get();
        counts.record(kernel);
        self.row_launches.set(counts);
    }

    /// Ensures the shared read-only IQ lookup tables are resident on this context's device. For an
    /// IQ1_S, IQ2_*, or IQ3_* in-house expert launch that will run inside a CUDA graph capture,
    /// call this before opening the capture.
    pub(crate) fn ensure_iq_expert_tables(&self) -> Result<(), EngError> {
        if self
            .iq_expert_tables
            .try_borrow()
            .map_err(|_| workspace_in_use())?
            .is_some()
        {
            return Ok(());
        }
        let bytes = native::resident::matvec_expert_q::build_iq_tables();
        let buffer = ArenaBacking::materialize(self.workspace_credit(bytes.len())?, || {
            self.upload_uncached(&bytes)
        })?;
        let mut slot = self
            .iq_expert_tables
            .try_borrow_mut()
            .map_err(|_| workspace_in_use())?;
        if slot.is_none() {
            *slot = Some(buffer);
        }
        Ok(())
    }

    /// Borrows a sub-range `(offset, bytes)` of the context's read-only IQ lookup table buffer,
    /// uploading it once on first use.
    pub(in crate::kernels::cuda) fn with_iq_expert_table<R>(
        &self,
        offset: usize,
        bytes: usize,
        f: impl FnOnce(native::resident::RawRange<'_>) -> Result<R, EngError>,
    ) -> Result<R, EngError> {
        self.ensure_iq_expert_tables()?;
        let slot = self
            .iq_expert_tables
            .try_borrow()
            .map_err(|_| workspace_in_use())?;
        let tables = slot.as_ref().expect("IQ tables were just ensured");
        let raw = self.owned(&tables.buffer)?;
        let range = native::resident::RawRange::new(raw, offset, bytes).ok_or_else(|| {
            EngError::BadRequest("CUDA IQ lookup table range out of bounds".to_owned())
        })?;
        f(range)
    }

    /// The tiles are group-major, so each chunk lands at the byte offset of
    /// its first group.
    fn upload_groups(
        &self,
        plan: ChunkPlan<'_>,
        buffer: &DeviceBuffer,
        read: BlockReader<'_>,
    ) -> Result<(), EngError> {
        let raw = self.owned(buffer)?;
        let name = plan.tensor.name;
        let mut source = host_source(name, plan.per_chunk * plan.group_src)?;
        // The tiles of a chunk are repacked straight into a page-locked staging buffer while the
        // copy of the previous chunk runs; without page-locked memory they go through a
        // pageable buffer.
        let tile_bytes = plan.per_chunk * plan.group_bytes;
        let ringed = self.with_upload_ring(tile_bytes, |ring| {
            for first in (0..plan.groups).step_by(plan.per_chunk) {
                let part = plan
                    .tiled
                    .with_groups(plan.per_chunk.min(plan.groups - first));
                let src = &mut source[..part.groups() * plan.group_src];
                read(first * plan.group_src, src)?;
                let bytes = part.groups() * plan.group_bytes;
                self.stage_chunk(ring, buffer, first * plan.group_bytes, bytes, |dst| {
                    let vecs = TileVec::from_bytes_mut(dst).ok_or_else(|| {
                        EngError::BadRequest(format!(
                            "tensor {name}: the pinned staging buffer is not 16-byte aligned"
                        ))
                    })?;
                    repack_chunk(name, part, src, vecs)
                })?;
            }
            Ok(())
        })?;
        if ringed.is_some() {
            return Ok(());
        }
        let mut staging = host_tiles(name, plan.per_chunk * plan.group_vecs())?;
        for first in (0..plan.groups).step_by(plan.per_chunk) {
            let part = plan
                .tiled
                .with_groups(plan.per_chunk.min(plan.groups - first));
            let src = &mut source[..part.groups() * plan.group_src];
            read(first * plan.group_src, src)?;
            let vecs = &mut staging[..part.groups() * plan.group_vecs()];
            repack_chunk(name, part, src, vecs)?;
            let _dispatch = self.enter()?;
            host_write(
                buffer,
                raw,
                first * plan.group_bytes,
                TileVec::as_bytes(vecs),
            )?;
        }
        Ok(())
    }

    fn wrap(&self, raw: RawDevice) -> DeviceBuffer {
        DeviceBuffer::from_raw(&self.lease, raw)
    }

    /// Hold dispatch before taking the ledger lock. Per-device memory queries
    /// nest this guard rather than waiting for dispatch while the book is locked.
    pub(crate) fn worker_claim_dispatch() -> Result<impl Drop, EngError> {
        enter_dispatch()
    }

    pub(super) fn enter(&self) -> Result<DispatchGuard<'static>, EngError> {
        enter_on(self.lease.device())
    }

    /// Returns the allocation of a buffer that this context created.
    pub(crate) fn owned<'b>(&self, buffer: &'b DeviceBuffer) -> Result<&'b RawDevice, EngError> {
        if !Rc::ptr_eq(&self.lease, &buffer.lease) {
            return Err(EngError::BadRequest(
                "the CUDA buffer belongs to another adapter".to_owned(),
            ));
        }
        if matches!(buffer.storage, BufferStorage::Vmm(_)) {
            return Err(EngError::BadRequest(
                "VMM-backed CUDA buffers require an active VmmBackingLease".to_owned(),
            ));
        }
        if matches!(buffer.storage, BufferStorage::ArenaSlice(_)) {
            return Err(EngError::BadRequest(
                "arena-sliced CUDA buffers must be accessed through DeviceRange".to_owned(),
            ));
        }
        buffer
            .raw_view()
            .ok_or_else(|| EngError::BadRequest("the CUDA buffer was already freed".to_owned()))
    }
}

fn enter_dispatch() -> Result<DispatchGuard<'static>, EngError> {
    let dispatch = DispatchGuard::enter(&TERMINAL);
    super::ensure_usable(&TERMINAL)?;
    Ok(dispatch)
}

thread_local! {
    /// The device this thread last selected through [`select_device`], or -1
    /// before the first selection. The cache is sound only because every
    /// device selection in the backend goes through that one function.
    static SELECTED_DEVICE: Cell<c_int> = const { Cell::new(-1) };
}

/// Makes `device` the calling thread's current CUDA device. The caller must
/// hold the dispatch guard. A repeat selection of the same device makes no
/// native call. A failed selection is terminal (`native_error` latches it),
/// because which device later calls would hit is then unknown.
///
/// On a host with no visible device, the selection is a no-op that succeeds. There is no device a
/// later call could be misdirected to. Host-only paths (the allocation cache's metadata entry is
/// one) must keep working exactly as they did before device selection existed. The visible count is
/// read once per process for this. It cannot change while the process runs.
pub(in crate::kernels::cuda) fn select_device(device: c_int) -> Result<(), EngError> {
    if SELECTED_DEVICE.with(Cell::get) == device {
        return Ok(());
    }
    static VISIBLE_DEVICES: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    // The count is read through the raw native entry, never `super::device_count`:
    // that wrapper latches the backend on a no-driver host, and selection runs on
    // host-only entries that predate any device probe. A failed raw query means
    // no usable device here, which is the no-op case below.
    let visible = match VISIBLE_DEVICES.get() {
        Some(&count) => count,
        None => {
            let count = native::device_count()
                .ok()
                .and_then(|raw| usize::try_from(raw).ok())
                .unwrap_or(0);
            let _ = VISIBLE_DEVICES.set(count);
            count
        }
    };
    if visible == 0 {
        SELECTED_DEVICE.with(|selected| selected.set(device));
        return Ok(());
    }
    native::peer_probe::set_device(device)
        .map_err(|status| native_error(&TERMINAL, INITIALIZE_OPERATION, status))?;
    SELECTED_DEVICE.with(|selected| selected.set(device));
    Ok(())
}

/// Enters the dispatch guard and selects `device`, so the native calls that follow run on the
/// device of the owner they serve. Entries for owners of a lease all pass that lease's device.
/// Host-only planning keeps [`enter_dispatch`] and must not make a device call.
pub(super) fn enter_on(device: c_int) -> Result<DispatchGuard<'static>, EngError> {
    let dispatch = enter_dispatch()?;
    select_device(device)?;
    Ok(dispatch)
}

/// Physical memory backing of a GPU-addressable [`DeviceBuffer`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BufferBacking {
    /// Physical allocation in device memory (`cudaMalloc`, or shared DRAM on integrated GPUs).
    Device,
    /// Page-locked host RAM mapped into GPU address space (`cudaHostAllocMapped`).
    HostMapped,
    /// Stock-driver virtual address reservation backed by discrete physical VMM handles.
    Vmm,
    /// Freed, empty, or ambiguous buffer state.
    Unknown,
}

impl BufferBacking {
    pub(crate) const fn label(self) -> &'static str {
        match self {
            Self::Device => "device",
            Self::HostMapped => "host-mapped",
            Self::Vmm => "vmm",
            Self::Unknown => "unknown",
        }
    }
}

impl DeviceBuffer {
    /// Physical backing domain of this GPU-addressable buffer.
    pub(crate) fn backing(&self) -> BufferBacking {
        match &self.storage {
            BufferStorage::Device(..) => BufferBacking::Device,
            BufferStorage::HostMapped(_) => BufferBacking::HostMapped,
            BufferStorage::Vmm(_) => BufferBacking::Vmm,
            BufferStorage::ArenaSlice(slice) => slice.backing.buffer.backing(),
            BufferStorage::Empty => BufferBacking::Unknown,
        }
    }

    /// Allocation backing for internal diagnostics. Unexpected combinations stay unknown.
    pub(crate) fn backing_label(&self) -> &'static str {
        self.backing().label()
    }

    /// Logical GPU-accessible byte length regardless of device, host-mapped, or VMM backing.
    pub(crate) fn bytes(&self) -> usize {
        match &self.storage {
            BufferStorage::Device(raw, _) => raw.bytes(),
            BufferStorage::HostMapped(mapped) => mapped.device().bytes(),
            BufferStorage::Vmm(vmm) => vmm.logical_bytes(),
            BufferStorage::ArenaSlice(slice) => slice.len,
            BufferStorage::Empty => 0,
        }
    }

    /// Reserved virtual address bytes for VMM-backed buffers, or logical bytes for conventional
    /// buffers.
    #[allow(
        dead_code,
        reason = "queried by VMM substrate qualification and downstream elastic backing callers"
    )]
    pub(crate) fn reserved_va_bytes(&self) -> usize {
        match &self.storage {
            BufferStorage::Vmm(vmm) => {
                usize::try_from(vmm.accounting().reserved_va_bytes).unwrap_or(usize::MAX)
            }
            _ => self.bytes(),
        }
    }

    /// Physical bytes allocated in device memory. Reports `0` for host-mapped buffers and arena
    /// slices whose backing buffer holds the physical allocation. Reports actual committed physical
    /// bytes for VMM-backed buffers, distinct from reserved virtual address space.
    pub(crate) fn physical_device_bytes(&self) -> usize {
        match &self.storage {
            BufferStorage::Device(raw, _) => raw.bytes(),
            BufferStorage::Vmm(vmm) => {
                usize::try_from(vmm.accounting().committed_physical_bytes).unwrap_or(usize::MAX)
            }
            BufferStorage::HostMapped(_) | BufferStorage::ArenaSlice(_) | BufferStorage::Empty => 0,
        }
    }

    /// Physical bytes allocated in page-locked host memory mapped for device access.
    pub(crate) fn host_mapped_bytes(&self) -> usize {
        match &self.storage {
            BufferStorage::HostMapped(mapped) => mapped.device().bytes(),
            BufferStorage::Device(..)
            | BufferStorage::Vmm(_)
            | BufferStorage::ArenaSlice(_)
            | BufferStorage::Empty => 0,
        }
    }

    /// Constructs a logical sub-buffer backed by `[offset .. offset + len)` of a shared
    /// conventional device allocation (`backing`). Preserves `ARENA_ALIGN` alignment, zero physical
    /// double-counting (`physical_device_bytes() == 0`), and full `require_apart` overlap
    /// validation via the shared backing identity.
    pub(crate) fn arena_slice(
        root: &Rc<ArenaBacking>,
        offset: usize,
        len: usize,
    ) -> Result<Self, EngError> {
        let backing = &root.buffer;
        if !matches!(backing.storage, BufferStorage::Device(..)) {
            return Err(EngError::BadRequest(
                "CUDA arena slice requires a conventional device backing buffer".to_owned(),
            ));
        }
        if !offset.is_multiple_of(super::arena::ARENA_ALIGN) {
            return Err(EngError::BadRequest(format!(
                "CUDA arena slice offset {offset} is not a multiple of {}",
                super::arena::ARENA_ALIGN
            )));
        }
        if len == 0
            || offset
                .checked_add(len)
                .is_none_or(|end| end > backing.bytes())
        {
            return Err(EngError::BadRequest(format!(
                "CUDA arena slice of {len} bytes at offset {offset} does not fit backing of {} bytes",
                backing.bytes()
            )));
        }
        Ok(Self {
            storage: BufferStorage::ArenaSlice(Box::new(ArenaSlice {
                backing: Rc::clone(root),
                offset,
                len,
            })),
            lease: Rc::clone(&backing.lease),
            _thread_confined: PhantomData,
            alloc_cache: None,
        })
    }

    /// For a [`BufferStorage::ArenaSlice`], returns its backing buffer and byte
    /// `(offset, len)` window.
    pub(super) fn arena_slice_parts(&self) -> Option<(&DeviceBuffer, usize, usize)> {
        match &self.storage {
            BufferStorage::ArenaSlice(slice) => {
                Some((&slice.backing.buffer, slice.offset, slice.len))
            }
            _ => None,
        }
    }

    fn raw_view(&self) -> Option<&RawDevice> {
        // VMM-backed and arena-sliced buffers intentionally return `None` here so callers cannot
        // bypass VMM backing leases or arena slice offsets.
        match &self.storage {
            BufferStorage::Device(raw, _) => Some(raw),
            BufferStorage::HostMapped(mapped) => Some(mapped.device()),
            BufferStorage::Vmm(_) | BufferStorage::ArenaSlice(_) | BufferStorage::Empty => None,
        }
    }

    /// A buffer with no allocation: the placeholder for a plane that carries no data on the mixed
    /// profile ("q8k" keeps no V scale plane). `bytes()` is 0. Nothing writes through it.
    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    pub(in crate::kernels::cuda) fn empty(lease: &Rc<Lease>) -> Self {
        Self {
            storage: BufferStorage::Empty,
            lease: Rc::clone(lease),
            _thread_confined: PhantomData,
            alloc_cache: None,
        }
    }

    /// Allocates `bytes` of uninitialized device memory on the adapter of `lease`.
    fn allocate(lease: &Rc<Lease>, bytes: usize) -> Result<Self, EngError> {
        graph::ensure_closed("an allocation")?;
        let _dispatch = enter_on(lease.device())?;
        if bytes >= TRACED_ALLOCATION_BYTES {
            trace_large_allocation(bytes);
        }
        let raw = native::alloc(bytes).map_err(|failure| allocation_refused(failure, bytes))?;
        Ok(Self::from_raw(lease, raw))
    }

    fn free_after_capture(mut self) {
        let BufferStorage::Device(raw, None) =
            std::mem::replace(&mut self.storage, BufferStorage::Empty)
        else {
            unreachable!("deferred cached buffer owns device backing");
        };
        let cache = self
            .alloc_cache
            .as_ref()
            .expect("deferred buffer owns cache");
        let _ = cache.free(raw);
    }

    fn from_raw(lease: &Rc<Lease>, raw: RawDevice) -> Self {
        LIVE_BYTES.fetch_add(raw.bytes(), Ordering::AcqRel);
        #[cfg(all(test, feature = "native-cuda", target_os = "linux"))]
        allocation_probe::allocated(lease.device(), raw.bytes());
        Self {
            storage: BufferStorage::Device(raw, None),
            lease: Rc::clone(lease),
            _thread_confined: PhantomData,
            alloc_cache: None,
        }
    }
}

#[cfg(test)]
fn backing_of(device: bool, mapped: bool) -> BufferBacking {
    match (device, mapped) {
        (true, false) => BufferBacking::Device,
        (false, true) => BufferBacking::HostMapped,
        _ => BufferBacking::Unknown,
    }
}

#[cfg(test)]
mod backing_label_tests {
    use super::{BufferBacking, backing_of};

    #[test]
    fn reports_only_unambiguous_backing() {
        assert_eq!(backing_of(true, false), BufferBacking::Device);
        assert_eq!(backing_of(false, true), BufferBacking::HostMapped);
        assert_eq!(backing_of(false, false), BufferBacking::Unknown);
        assert_eq!(backing_of(true, true), BufferBacking::Unknown);
        assert_eq!(backing_of(true, false).label(), "device");
        assert_eq!(backing_of(false, true).label(), "host-mapped");
        assert_eq!(backing_of(false, false).label(), "unknown");
        assert_eq!(backing_of(true, true).label(), "unknown");
    }
}

impl Drop for DeviceBuffer {
    fn drop(&mut self) {
        match std::mem::replace(&mut self.storage, BufferStorage::Empty) {
            BufferStorage::Empty => {}
            BufferStorage::HostMapped(mapped) => {
                let bytes = mapped.device().bytes();
                let lease = Rc::clone(&self.lease);
                graph::run_or_defer(move || {
                    let device = lease.device();
                    let _lease = lease;
                    stream::release(
                        mapped,
                        native::resident::mailbox::mapped_free,
                        &LIVE_PINNED,
                        bytes,
                        device,
                    );
                });
            }
            // Bind the charge until after release_buffer has run or been queued.
            BufferStorage::Device(raw, _credit) => {
                if TERMINAL.load(Ordering::Acquire) {
                    if let Some(cache) = &self.alloc_cache {
                        cache.quarantine(raw);
                    }
                    return;
                }
                if let Some(cache) = self.alloc_cache.take() {
                    if graph::window_open() {
                        // Abandoned closures must drop an owner that records quarantine.
                        let deferred = Self {
                            storage: BufferStorage::Device(raw, None),
                            lease: Rc::clone(&self.lease),
                            _thread_confined: PhantomData,
                            alloc_cache: Some(cache),
                        };
                        graph::run_or_defer(move || deferred.free_after_capture());
                    } else {
                        cache.return_block(raw);
                    }
                    return;
                }
                // Default-OFF backing also owns its lease until the deferred free completes.
                let lease = Rc::clone(&self.lease);
                graph::run_or_defer(move || {
                    let device = lease.device();
                    let _lease = lease;
                    release_buffer(raw, device);
                });
            }
            BufferStorage::Vmm(vmm) => {
                // `DeviceVmmBuffer::drop` handles terminal containment and capture-window deferral.
                drop(vmm);
            }
            BufferStorage::ArenaSlice(slice) => {
                // Releases only the `Rc` reference; backing frees once the final owner drops.
                drop(slice);
            }
        }
    }
}

/// Frees one allocation, for `Drop` and for the frees a capture window kept. A failed free is
/// terminal: it latches the backend, and after that no free runs.
fn release_buffer(raw: RawDevice, device: c_int) {
    let _dispatch = DispatchGuard::enter(&TERMINAL);
    if select_device(device).is_err() {
        return;
    }
    // The context may be poisoned after a terminal failure. `RawDevice` has
    // no `Drop`, so skipping `free` leaves the memory to the process exit.
    if TERMINAL.load(Ordering::Acquire) {
        return;
    }
    let bytes = raw.bytes();
    match native::free(raw) {
        Ok(()) => {
            LIVE_BYTES.fetch_sub(bytes, Ordering::AcqRel);
            #[cfg(all(test, feature = "native-cuda", target_os = "linux"))]
            allocation_probe::freed(device, bytes);
        }
        Err(_) => TERMINAL.store(true, Ordering::Release),
    }
}

impl TiledWeight {
    pub(crate) fn n_rows(&self) -> usize {
        self.tiled.n_rows
    }

    pub(crate) fn k(&self) -> usize {
        self.tiled.k
    }

    /// The device tiles, for parity tests of the repacked layout.
    pub(crate) fn buffer(&self) -> &DeviceBuffer {
        &self.buffer
    }
}

/// Drops the page cache of `len` bytes of `file` from `offset`.
///
/// The call is host only, so its failure leaves the backend usable. It runs also for a terminal
/// backend. A page-cache eviction cannot touch device state, and OOM recovery needs it whatever
/// preceded it.
pub(crate) fn drop_page_cache(file: &std::fs::File, offset: u64, len: u64) -> Result<(), EngError> {
    native::drop_page_cache(file, offset, len).map_err(|failure| {
        // Errno 0 means the adapter rejected the call itself, and
        // `io::Error` would render it as "Success".
        let cause = match failure.errno {
            0 => String::new(),
            errno => format!(": {}", std::io::Error::from_raw_os_error(errno)),
        };
        EngError::Backend {
            operation: ADAPTER_OPERATION,
            message: format!(
                "posix_fadvise(DONTNEED) of {len} bytes at {offset} failed with status {}, errno {}{cause}",
                failure.status, failure.errno
            ),
        }
    })
}

pub(crate) fn device_error(failure: DeviceFailure) -> EngError {
    native_error(&TERMINAL, graph::operation_of(&failure), failure.status)
}

/// The allocation failure with the requested byte count, so a refusal reported away from
/// its call site names its size. Under `FIFI_LOAD_PROFILE=1` the refusal also prints its
/// backtrace: a caller that turns a refusal into a fallback leaves no line of its own.
pub(crate) fn allocation_refused(failure: DeviceFailure, bytes: usize) -> EngError {
    named_allocation(device_error(failure), bytes)
}

/// A request of at least this size prints its backtrace under `FIFI_LOAD_PROFILE=1`. The driver can
/// refuse and retry it inside its own layer, so no refusal ever reaches the caller.
const TRACED_ALLOCATION_BYTES: usize = 1 << 30;

fn trace_large_allocation(bytes: usize) {
    if std::env::var("FIFI_LOAD_PROFILE").as_deref() == Ok("1") {
        eprintln!(
            "CUDA allocation: {bytes} bytes requested\n{}",
            std::backtrace::Backtrace::force_capture()
        );
    }
}

fn named_allocation(error: EngError, bytes: usize) -> EngError {
    match error {
        EngError::MemoryPlan(message) => {
            if std::env::var("FIFI_LOAD_PROFILE").as_deref() == Ok("1") {
                eprintln!(
                    "CUDA allocation refused: {bytes} bytes requested\n{}",
                    std::backtrace::Backtrace::force_capture()
                );
            }
            EngError::MemoryPlan(format!("{message}; {bytes} bytes requested"))
        }
        other => other,
    }
}

#[cfg(test)]
mod named_allocation_tests {
    use super::named_allocation;
    use crate::EngError;

    #[test]
    fn memory_plan_failure_names_the_requested_bytes() {
        let error = named_allocation(
            EngError::MemoryPlan("cuda allocate: out of memory (status 2)".to_string()),
            1074810371,
        );
        let EngError::MemoryPlan(message) = error else {
            panic!("expected MemoryPlan, got {error:?}");
        };
        assert!(message.starts_with("cuda allocate: "), "{message}");
        assert!(
            message.ends_with("; 1074810371 bytes requested"),
            "{message}"
        );
    }

    #[test]
    fn other_failure_keeps_its_variant() {
        let error = EngError::Backend {
            operation: "cuda copy",
            message: "a failure (status 1)".to_string(),
        };
        assert!(matches!(
            named_allocation(error, 8),
            EngError::Backend {
                operation: "cuda copy",
                ..
            }
        ));
    }
}

/// A nested borrow of the workspace. No code path takes one today.
fn workspace_in_use() -> EngError {
    EngError::Backend {
        operation: ADAPTER_OPERATION,
        message: "the CUDA workspace is already in use".to_owned(),
    }
}

#[derive(Clone, Copy)]
struct ChunkPlan<'a> {
    tensor: QuantTensor<'a>,
    tiled: Tiled,
    groups: usize,
    /// Groups per chunk: at least one, and as many as fit in the chunk limit
    /// of tile bytes. A group's source is never larger than its tiles, so the
    /// source chunk obeys the same limit.
    per_chunk: usize,
    group_src: usize,
    /// Device bytes of one group's tiles.
    group_bytes: usize,
}

impl<'a> ChunkPlan<'a> {
    /// `tile_bytes` is the device size of the whole tensor, which the caller computed from `tiled`.
    /// `tensor.source_len` was validated against it.
    fn new(tensor: QuantTensor<'a>, tiled: Tiled, tile_bytes: usize, chunk_limit: usize) -> Self {
        let groups = tiled.groups();
        let group_bytes = tile_bytes / groups;
        // `linear_rows` finds a row range at `Tiled::group_bytes` per group and
        // the upload writes group `g` at `g * group_bytes`; they must agree.
        debug_assert_eq!(
            tiled.group_bytes(),
            Some(group_bytes),
            "upload and row-range reads disagree on the bytes of a group"
        );
        Self {
            tensor,
            tiled,
            groups,
            per_chunk: (chunk_limit / group_bytes).clamp(1, groups),
            group_src: tensor.source_len / groups,
            group_bytes,
        }
    }

    fn group_vecs(&self) -> usize {
        self.group_bytes / size_of::<TileVec>()
    }
}

fn checked_tiled(tensor: QuantTensor<'_>) -> Result<Tiled, EngError> {
    let ty = match tensor.ty {
        GgufType::Q4K => TiledType::Q4K,
        GgufType::Q6K => TiledType::Q6K,
        GgufType::Q80 => TiledType::Q80,
        GgufType::Q50 => TiledType::Q50,
        other => {
            return Err(EngError::Checkpoint(format!(
                "tensor {} has type {other:?}, which the CUDA matmul does not execute",
                tensor.name
            )));
        }
    };
    let tiled = Tiled {
        ty,
        n_rows: tensor.n_rows,
        k: tensor.k,
    };
    if !tiled.fits() {
        return Err(EngError::Checkpoint(format!(
            "tensor {} has {} rows of {} values, which the CUDA tiles cannot hold",
            tensor.name, tensor.n_rows, tensor.k
        )));
    }
    if tiled.source_bytes() != Some(tensor.source_len) {
        return Err(EngError::Checkpoint(format!(
            "tensor {} has {} bytes of blocks for {} rows of {} values",
            tensor.name, tensor.source_len, tensor.n_rows, tensor.k
        )));
    }
    Ok(tiled)
}

/// Rejects a Q6_K tensor whose `d * scale` would overflow the fp16 scale of
/// the repacked tile. The vendored repack would store
/// infinity there. `CudaProjector::load` runs it for every Q6_K tensor
/// before the first upload, so `upload_tiled` does not repeat it.
///
/// `blocks` may be one chunk of the tensor from block `first_block` onward. The error names the
/// block by its index from the first block of the tensor.
pub(crate) fn check_q6k_scales(
    name: &str,
    first_block: usize,
    blocks: &[u8],
) -> Result<(), EngError> {
    for (offset, block) in blocks
        .chunks_exact(TiledType::Q6K.bytes_per_256())
        .enumerate()
    {
        let index = first_block + offset;
        let d = f16_to_f32(u16::from_le_bytes([block[208], block[209]]));
        for &scale in &block[192..208] {
            // NaN (from a NaN or infinite `d`) is rejected with the overflow.
            let product = (d * f32::from(scale.cast_signed())).abs();
            if product.is_nan() || product > F16_MAX {
                return Err(EngError::Checkpoint(format!(
                    "tensor {name} block {index}: Q6_K scale product {product} exceeds the fp16 range"
                )));
            }
        }
    }
    Ok(())
}

/// Bytes of one Q8_0 block: an fp16 `d` and 32 signed quants.
const Q8_0_BLOCK_BYTES: usize = 34;

/// Rejects a Q8_0 tensor whose `d * q` would leave the fp16 range during device dequantization.
/// That covers `|d| * max|q| > 65504` over the block's quants (with `q = -128` counted as 128),
/// or a NaN or infinite `d`. `CudaProjector::load` runs it for every Q8_0 tensor before the
/// first upload.
///
/// `blocks` may be one chunk of the tensor from block `first_block` onward. The error names the
/// block by its index from the first block of the tensor.
pub(crate) fn check_q8_0_scales(
    name: &str,
    first_block: usize,
    blocks: &[u8],
) -> Result<(), EngError> {
    for (offset, block) in blocks.as_chunks::<Q8_0_BLOCK_BYTES>().0.iter().enumerate() {
        let index = first_block + offset;
        let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        let max_q = block[2..]
            .iter()
            .map(|&q| q.cast_signed().unsigned_abs())
            .max()
            .unwrap_or(0);
        // A NaN or infinite `d` fails even when every quant is zero.
        let product = d.abs() * f32::from(max_q);
        if !d.is_finite() || product > F16_MAX {
            return Err(EngError::Checkpoint(format!(
                "tensor {name} block {index}: Q8_0 scale {d} times quant {max_q} exceeds the fp16 range"
            )));
        }
    }
    Ok(())
}

/// Bytes of one Q5_0 block: an fp16 `d`, four `qh` bytes and 16 `qs` bytes.
const Q5_0_BLOCK_BYTES: usize = 22;
/// Largest `|q5 - 16|` of a Q5_0 quant (`q5` is 0..=31).
const Q5_0_MAX_QUANT: f32 = 16.0;

/// Rejects a Q5_0 tensor whose `(q5 - 16) * d` would leave the fp16 range during device
/// dequantization: `16 |d| > 65504`, or a NaN or infinite `d`. The quants are unconstrained, so the
/// bound is on `d` alone (`|d| <= 4094`). `CudaProjector::load` runs it for every Q5_0 tensor
/// before the first upload.
///
/// `blocks` may be one chunk of the tensor from block `first_block` onward. The error names the
/// block by its index from the first block of the tensor.
pub(crate) fn check_q5_0_scales(
    name: &str,
    first_block: usize,
    blocks: &[u8],
) -> Result<(), EngError> {
    for (offset, block) in blocks.as_chunks::<Q5_0_BLOCK_BYTES>().0.iter().enumerate() {
        let index = first_block + offset;
        let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        if !d.is_finite() || d.abs() * Q5_0_MAX_QUANT > F16_MAX {
            return Err(EngError::Checkpoint(format!(
                "tensor {name} block {index}: Q5_0 scale {d} times quant {Q5_0_MAX_QUANT} exceeds the fp16 range"
            )));
        }
    }
    Ok(())
}

/// Decodes an IEEE binary16 value. `gguf_dequant` keeps its own private copy. This one feeds the
/// range validation above and the tile tests.
pub(crate) fn f16_to_f32(bits: u16) -> f32 {
    let sign = if bits & 0x8000 != 0 { -1.0 } else { 1.0 };
    let exponent = i32::from((bits >> 10) & 0x1f);
    let mantissa = f32::from(bits & 0x3ff);
    let magnitude = match exponent {
        0 => mantissa * 2.0_f32.powi(-24),
        31 if mantissa == 0.0 => f32::INFINITY,
        31 => f32::NAN,
        _ => (1.0 + mantissa / 1024.0) * 2.0_f32.powi(exponent - 15),
    };
    sign * magnitude
}

/// Repacks one chunk of whole groups into `staging`. Q5_0 is a host byte permutation. The other
/// types go through the vendored repack. A future repack-time conversion is a new arm here, never a
/// decode-path branch.
fn repack_chunk(
    name: &str,
    part: Tiled,
    src: &[u8],
    staging: &mut [TileVec],
) -> Result<(), EngError> {
    if part.ty == TiledType::Q50 {
        return tile_q5_0::pack_q5_0(src, part.k, TileVec::as_bytes_mut(staging));
    }
    native::repack(part, src, staging).map_err(|status| repack_error(name, status))
}

/// A repack failure is an adapter rejection or exception, which is terminal
/// even though no CUDA call ran.
fn repack_error(name: &str, status: c_int) -> EngError {
    match native_error(&TERMINAL, ADAPTER_OPERATION, status) {
        EngError::Backend { operation, message } => EngError::Backend {
            operation,
            message: format!("repack of tensor {name}: {message}"),
        },
        other => other,
    }
}

fn host_source(name: &str, len: usize) -> Result<Vec<u8>, EngError> {
    crate::alloc_zeroed_bytes(name, len)
}

fn host_tiles(name: &str, vecs: usize) -> Result<Vec<TileVec>, EngError> {
    let mut tiles = Vec::new();
    tiles.try_reserve_exact(vecs).map_err(|error| {
        EngError::MemoryPlan(format!(
            "{ALLOCATE_OPERATION}: host tiles of tensor {name}: {error}"
        ))
    })?;
    tiles.resize(vecs, TileVec::default());
    Ok(tiles)
}

/// The shape of rows `first..first + rows` of `tiled` and the byte offset of
/// their tiles. Both bounds are whole 8-row groups, so the offset is a multiple
/// of the 16-byte tile vector.
fn row_range(tiled: Tiled, first: usize, rows: usize) -> Result<(Tiled, usize), EngError> {
    let end = first.checked_add(rows).filter(|&end| end <= tiled.n_rows);
    let whole_groups = first.is_multiple_of(TILE_ROWS) && rows.is_multiple_of(TILE_ROWS);
    if rows == 0 || end.is_none() || !whole_groups {
        return Err(EngError::BadRequest(format!(
            "cuda linear rows: {rows} rows from row {first} are not whole 8-row groups of a weight with {} rows",
            tiled.n_rows
        )));
    }
    let group_bytes = tiled
        .group_bytes()
        .ok_or_else(|| EngError::BadRequest("cuda linear group size overflows".to_owned()))?;
    let offset = (first / TILE_ROWS)
        .checked_mul(group_bytes)
        .ok_or_else(|| {
            EngError::BadRequest(format!("cuda linear offset of row {first} overflows"))
        })?;
    Ok((
        Tiled {
            n_rows: rows,
            ..tiled
        },
        offset,
    ))
}

/// `BadRequest` for a Q5_0 weight not asked for 1 to 16 tokens, the most its decode kernel takes.
/// Raised in Rust before any native call, because a native rejection latches the backend terminal.
/// Other types are unaffected. Prefill on a Q5_0 weight waits for a Q5_0 read in the vendored MMQ.
fn check_q5_0_tokens(ty: TiledType, tokens: usize) -> Result<(), EngError> {
    if ty == TiledType::Q50 && !(1..=MAX_DENSE_TOKENS).contains(&tokens) {
        return Err(EngError::BadRequest(format!(
            "the CUDA Q5_0 decode matmul takes 1 to {MAX_DENSE_TOKENS} tokens, got {tokens}; \
             Q5_0 prefill is not supported"
        )));
    }
    Ok(())
}

fn token_count(tiled: Tiled, values: usize) -> Result<usize, EngError> {
    let tokens = values / tiled.k;
    check_q5_0_tokens(tiled.ty, tokens)?;
    if tokens == 0 || tokens * tiled.k != values || tokens > native::MAX_DIM {
        return Err(EngError::BadRequest(format!(
            "cuda linear input has {values} values; the weight takes 1 to {} tokens of {}",
            native::MAX_DIM,
            tiled.k
        )));
    }
    Ok(tokens)
}

fn host_floats(len: usize) -> Result<Vec<f32>, EngError> {
    let mut out = Vec::new();
    out.try_reserve_exact(len).map_err(|error| {
        EngError::MemoryPlan(format!(
            "{ALLOCATE_OPERATION}: host output of {len} floats: {error}"
        ))
    })?;
    out.resize(len, 0.0);
    Ok(out)
}

mod buffer_io;
mod device_arena;
mod expert_bank;
mod graph;
mod launch;
mod mailbox;
mod native_weight;
mod nvfp4_launch;
mod pinned;
mod pinned_buf;
mod pinned_stage;
mod range;
mod stream;
mod tile_q5_0;
mod vmm;
mod workspace;

pub(crate) use device_arena::{ArenaHold, CardShard, DeviceArena};
pub(crate) use expert_bank::{ExpertBank, ExpertBankGeometry};
#[cfg(test)]
pub(crate) use graph::resolve_graph_device_gate;
pub(crate) use graph::window_open as graph_window_open;
pub(crate) use graph::{
    CapturePlan, CudaGraphDeviceGate, GraphExec, is_capture_refusal, parse_graph_override,
    resolve_graph_device_gate_env,
};
pub(crate) use launch::{Claim, require_apart, require_fit};
pub(crate) use launch::{MatmulIo, PackCall, Projection};
pub(crate) use mailbox::{Mailbox, MailboxPort};
pub(crate) use native_weight::{BorrowedNativeWeight, NativeBlocks, NativeWeight};
pub(crate) use nvfp4_launch::Nvfp4WeightRange;
/// Writes `bytes` into `buffer` at `offset` from the host, synchronously. No stream orders such
/// a write, so a cached block that went idle without a device synchronize settles first. Every
/// host-synchronous write into a device buffer goes through here or through `AllocCache::copy`,
/// which settles the same way.
pub(super) fn host_write(
    buffer: &DeviceBuffer,
    raw: &RawDevice,
    offset: usize,
    bytes: &[u8],
) -> Result<(), EngError> {
    if let Some(cache) = &buffer.alloc_cache {
        cache.settle()?;
    }
    native::upload_at(raw, offset, bytes).map_err(device_error)
}

/// Page-lock helpers re-exported for the expert bank's host store.
pub(crate) use native::resident::{host_register, host_unregister};
#[cfg(test)]
pub(crate) use nvfp4_launch::{Nvfp4GroupedPlan, Nvfp4LaunchStatus};
pub(crate) use pinned::{PinnedWord, WordValue};
pub(crate) use pinned_buf::{PinnedBuf, PinnedPingPong, PinnedUploader};
pub(crate) use pinned_stage::PINNED_STAGE_LIMIT_BYTES;
pub(crate) use range::DeviceRange;
pub(crate) use stream::{DeviceEvent, DeviceStream, L2AccessProperty, L2PersistGuard, TimingEvent};
pub(crate) use vmm::DeviceVmmBuffer;
pub(crate) use workspace::{Admission, Growth, WorkspaceShape};

#[cfg(test)]
mod tests;

/// The upload and the row-range reads must agree on the bytes of a group.
#[cfg(test)]
mod group_stride_tests {
    use super::*;

    /// A tensor of `n_rows` rows of `k` values and its plan, with no chunk limit.
    fn plan_of(ty: GgufType, n_rows: usize, k: usize) -> (ChunkPlan<'static>, Tiled, usize) {
        let block_bytes = match ty {
            GgufType::Q4K => TiledType::Q4K.bytes_per_256(),
            GgufType::Q6K => TiledType::Q6K.bytes_per_256(),
            _ => TiledType::Q80.bytes_per_256(),
        };
        let tensor = QuantTensor {
            name: "w",
            ty,
            n_rows,
            k,
            source_len: n_rows * (k / 256) * block_bytes,
        };
        let tiled = checked_tiled(tensor).expect("a valid shape");
        let tile_bytes = tiled.tile_vecs().expect("tile vectors") * size_of::<TileVec>();
        (
            ChunkPlan::new(tensor, tiled, tile_bytes, usize::MAX),
            tiled,
            tile_bytes,
        )
    }

    #[test]
    fn the_upload_stride_is_the_row_range_stride_for_every_tiled_type() {
        for (ty, k, group_bytes) in [
            (GgufType::Q4K, 256, 1152),
            (GgufType::Q4K, 512, 2304),
            (GgufType::Q6K, 256, 1792),
            (GgufType::Q6K, 512, 3584),
            (GgufType::Q80, 256, 2176),
            (GgufType::Q80, 512, 4352),
        ] {
            let (plan, tiled, _) = plan_of(ty, 24, k);
            assert_eq!(plan.group_bytes, group_bytes, "{ty:?} k={k}");
            assert_eq!(tiled.group_bytes(), Some(group_bytes), "{ty:?} k={k}");
            for group in 0..3 {
                let (_, offset) = row_range(tiled, group * TILE_ROWS, TILE_ROWS).expect("a group");
                assert_eq!(
                    offset,
                    group * plan.group_bytes,
                    "{ty:?} k={k} group {group}"
                );
            }
        }
    }

    #[test]
    fn each_expert_of_a_stacked_tensor_starts_where_the_upload_wrote_it() {
        let (plan, tiled, tile_bytes) = plan_of(GgufType::Q6K, 48, 512);
        for expert in 0..3 {
            let (view, offset) = row_range(tiled, expert * 16, 16).expect("one expert");
            assert_eq!(view.n_rows, 16);
            assert_eq!(offset, expert * tile_bytes / 3, "expert {expert}");
            assert_eq!(offset, expert * 2 * plan.group_bytes, "expert {expert}");
        }
    }
}

#[cfg(test)]
mod f32_projection_tests {
    use super::*;

    fn upload_floats(ctx: &CudaContext, values: &[f32]) -> DeviceBuffer {
        let bytes: Vec<_> = values
            .iter()
            .flat_map(|value| value.to_ne_bytes())
            .collect();
        ctx.upload(&bytes).expect("upload F32 weight")
    }

    #[test]
    fn a_context_on_device_zero_round_trips_and_an_invisible_device_refuses() {
        // The shared cached gate, not this module's local one: after a no-driver
        // latch the local helper's fresh count query panics instead of skipping.
        if !super::super::device_present(
            "a_context_on_device_zero_round_trips_and_an_invisible_device_refuses",
        ) {
            return;
        }
        let admission = crate::family::project::cuda::served_admission();
        let ctx = CudaContext::with_admission_on(0, &admission).expect("context on device 0");
        assert_eq!(ctx.device(), 0);
        let weight = upload_floats(&ctx, &[1.0, -2.0, 3.0, -4.0, 5.0, 6.0]);
        assert_eq!(
            ctx.linear_f32(&weight, [2, 3], &[2.0, -1.0, 0.5]).unwrap(),
            [5.5, -10.0]
        );
        let refused = CudaContext::with_admission_on(99, &admission)
            .map(|_| ())
            .expect_err("device 99 is not visible");
        match refused {
            EngError::Backend { message, .. } => {
                assert!(message.contains("device 99 is not visible"), "{message}");
            }
            other => panic!("want Backend, got {other:?}"),
        }
        ctx.ensure_usable()
            .expect("a refused ordinal leaves the backend usable");
    }

    #[test]
    fn linear_f32_rejects_caller_errors_without_poisoning_or_growing() {
        if !super::super::device_present(
            "linear_f32_rejects_caller_errors_without_poisoning_or_growing",
        ) {
            return;
        }
        let caps = Activations { x: 4, xf: 4, y: 4 };
        let ctx = CudaContext::with_workspace(caps).expect("context");
        let other = CudaContext::with_workspace(caps).expect("another context");
        let weight = upload_floats(&ctx, &[1.0, -2.0, 3.0, -4.0, 5.0, 6.0]);
        let foreign = upload_floats(&other, &[1.0, -2.0, 3.0, -4.0, 5.0, 6.0]);
        let short = upload_floats(&ctx, &[1.0]);
        for (buffer, shape, x) in [
            (&weight, [0, 3], vec![2.0, -1.0, 0.5]),
            (&weight, [2, 0], vec![]),
            (&weight, [usize::MAX, 3], vec![2.0, -1.0, 0.5]),
            (&weight, [2, usize::MAX], vec![]),
            (&weight, [usize::MAX / 4, 3], vec![2.0, -1.0, 0.5]),
            (&weight, [2, 3], vec![]),
            (&weight, [2, 3], vec![2.0, -1.0]),
            (&weight, [2, 3], vec![2.0, -1.0, 0.5, 4.0]),
            (&weight, [2, 3], vec![2.0, f32::NAN, 0.5]),
            (&weight, [2, 3], vec![f32::INFINITY, -1.0, 0.5]),
            (&weight, [2, 3], vec![2.0, -1.0, f32::NEG_INFINITY]),
            (&short, [2, 3], vec![2.0, -1.0, 0.5]),
            (&foreign, [2, 3], vec![2.0, -1.0, 0.5]),
        ] {
            assert!(matches!(
                ctx.linear_f32(buffer, shape, &x),
                Err(EngError::BadRequest(_))
            ));
            ctx.ensure_usable()
                .expect("caller errors leave the backend usable");
            assert_eq!(ctx.workspace_allocations(), 1);
        }
        assert_eq!(
            ctx.linear_f32(&weight, [2, 3], &[2.0, -1.0, 0.5]).unwrap(),
            [5.5, -10.0]
        );
    }

    #[test]
    fn linear_f32_returns_nonzero_rows_and_reuses_a_grown_workspace() {
        if !super::super::device_present(
            "linear_f32_returns_nonzero_rows_and_reuses_a_grown_workspace",
        ) {
            return;
        }
        let ctx = CudaContext::with_workspace(Activations { x: 4, xf: 4, y: 4 })
            .expect("small workspace");
        let weight = upload_floats(&ctx, &[1.0, -2.0, 3.0, -4.0, 5.0, 6.0]);
        // [1, -2, 3] dot [2, -1, 0.5] = 5.5; [-4, 5, 6] dot it = -10.
        assert_eq!(
            ctx.linear_f32(&weight, [2, 3], &[2.0, -1.0, 0.5]).unwrap(),
            [5.5, -10.0]
        );
        assert_eq!(ctx.workspace_allocations(), 2);
        let bytes = ctx.workspace_bytes();
        for _ in 0..3 {
            assert_eq!(
                ctx.linear_f32(&weight, [2, 3], &[-1.0, 2.0, -0.5]).unwrap(),
                [-6.5, 11.0]
            );
            assert_eq!(ctx.workspace_allocations(), 2);
            assert_eq!(ctx.workspace_bytes(), bytes);
        }
        assert_eq!(ctx.linear_f32(&weight, [1, 1], &[3.0]).unwrap(), [3.0]);
        assert_eq!(ctx.workspace_allocations(), 2);
        assert_eq!(ctx.workspace_bytes(), bytes);
    }

    #[test]
    fn workspace_row_score_f32_bf16_and_f8_match_full_logits() {
        if !super::super::device_present("workspace_row_score_f32_bf16_and_f8_match_full_logits") {
            return;
        }
        use crate::family::scoring::assert_compact_row_close;
        use crate::family::step::stepper::{compact_row_from_logits, compact_row_from_score};

        let ctx = CudaContext::with_workspace(Activations { x: 4, xf: 4, y: 4 })
            .expect("small workspace");
        let x = [0.75_f32, -0.5, 1.25, 0.25];

        // 1. F32 row score with sampler_vocab < rows.
        let f32_weights: Vec<f32> = vec![
            0.5, -1.0, 0.25, 2.0, //
            -0.5, 0.75, 1.5, -0.25, //
            1.0, 0.5, -0.75, 0.5, //
            -1.25, -0.5, 0.25, 1.5, //
            9.0, 9.0, 9.0, 9.0, // excluded above sampler_vocab=4
        ];
        let w_f32 = upload_floats(&ctx, &f32_weights);
        let full_f32 = ctx.linear_f32(&w_f32, [5, 4], &x).unwrap();
        let want_f32 = compact_row_from_logits(&full_f32, 5, 4, 2).unwrap();
        let d2h_60_before = ctx
            .buffer_requests()
            .ranged_d2h
            .get(&60)
            .copied()
            .unwrap_or(0);
        let got_f32 =
            compact_row_from_score(ctx.linear_row_score_f32(&w_f32, [5, 4], &x, 2, 4).unwrap());
        assert_compact_row_close(&got_f32, &want_f32);
        assert_eq!(
            ctx.buffer_requests()
                .ranged_d2h
                .get(&60)
                .copied()
                .unwrap_or(0),
            d2h_60_before + 1
        );
        assert!(ctx.linear_row_score_f32(&w_f32, [5, 4], &x, 4, 4).is_err());

        // 2. BF16 row score + non-finite code xf check.
        let bf16_codes: Vec<u16> = f32_weights[..16]
            .iter()
            .map(|&v| half::bf16::from_f32(v).to_bits())
            .collect();
        let bf16_bytes: Vec<u8> = bf16_codes.iter().flat_map(|c| c.to_le_bytes()).collect();
        let w_bf16 = ctx.upload(&bf16_bytes).unwrap();
        let full_bf16 = ctx.bf16_matvec(&w_bf16, [4, 4], &x).unwrap();
        let want_bf16 = compact_row_from_logits(&full_bf16, 4, 3, 1).unwrap();
        let got_bf16 = compact_row_from_score(
            ctx.bf16_matvec_row_score(&w_bf16, [4, 4], &x, 1, 3)
                .unwrap(),
        );
        assert_compact_row_close(&got_bf16, &want_bf16);

        let mut bad_bf16_codes = bf16_codes;
        bad_bf16_codes[5] = 0x7fc0; // quiet NaN in bf16
        let bad_bf16 = ctx
            .upload(
                &bad_bf16_codes
                    .iter()
                    .flat_map(|c| c.to_le_bytes())
                    .collect::<Vec<_>>(),
            )
            .unwrap();
        assert!(matches!(
            ctx.bf16_matvec_row_score(&bad_bf16, [4, 4], &x, 1, 4),
            Err(EngError::BadRequest(_))
        ));
        ctx.ensure_usable().unwrap();

        // 3. F8_E4M3 row score with positive scale.
        let f8_codes: Vec<u8> = vec![
            0x38, 0xb8, 0x30, 0x40, //
            0xb0, 0x3c, 0x44, 0x80, //
            0x34, 0x3a, 0xbc, 0x3e, //
            0x42, 0xaa, 0x32, 0x36, //
        ];
        let w_f8 = ctx.upload(&f8_codes).unwrap();
        let full_f8 = ctx.f8_matvec(&w_f8, 0.5, [4, 4], &x).unwrap();
        let want_f8 = compact_row_from_logits(&full_f8, 4, 4, 3).unwrap();
        let d2h_64_before = ctx
            .buffer_requests()
            .ranged_d2h
            .get(&64)
            .copied()
            .unwrap_or(0);
        let scalar_before = ctx.scalar_read_requests();
        let got_f8 = compact_row_from_score(
            ctx.f8_matvec_row_score(&w_f8, 0.5, [4, 4], &x, 3, 4)
                .unwrap(),
        );
        assert_compact_row_close(&got_f8, &want_f8);
        assert_eq!(
            ctx.buffer_requests()
                .ranged_d2h
                .get(&64)
                .copied()
                .unwrap_or(0),
            d2h_64_before + 1
        );
        assert_eq!(ctx.scalar_read_requests(), scalar_before);
        assert!(
            ctx.f8_matvec_row_score(&w_f8, 0.0, [4, 4], &x, 3, 4)
                .is_err()
        );
        ctx.ensure_usable().unwrap();
    }

    #[test]
    fn workspace_shortlist_sample_f32_bf16_and_f8_match_host_sampler() {
        if !super::super::device_present(
            "workspace_shortlist_sample_f32_bf16_and_f8_match_host_sampler",
        ) {
            return;
        }
        use crate::family::sampler::{Sampler, SamplingParams};
        use crate::tokenizer::{
            AllowedTokenSet, LazyGrammarConfig, LazyGrammarController, LogitBitmask,
        };

        let mk_masked = |params: SamplingParams, seed: u64, allowed: Vec<u32>, vocab: usize| {
            let cfg = LazyGrammarConfig::new(vocab, (vocab - 1) as u32, vec![]);
            let ctrl =
                LazyGrammarController::new(cfg, AllowedTokenSet::new(allowed, vec![])).into_boxed();
            Sampler::new(params, seed).with_lazy_grammar(ctrl)
        };

        let ctx = CudaContext::with_workspace(Activations {
            x: 16,
            xf: 4,
            y: 20,
        })
        .expect("workspace sized in bytes");
        let x = [0.75_f32, -0.5, 1.25, 0.25];
        let f32_weights: Vec<f32> = vec![
            0.5, -1.0, 0.25, 2.0, // row 0: 1.6875 (unmasked argmax)
            -0.5, 0.75, 1.5, -0.25, // row 1: 1.0625
            1.0, 0.5, -0.75, 0.5, // row 2: -0.3125
            -1.25, -0.5, 0.25, 1.5, // row 3: 0.0
            9.0, 9.0, 9.0, 9.0, // row 4: excluded by sampler_vocab=4
        ];
        let w_f32 = upload_floats(&ctx, &f32_weights);
        let full_f32 = ctx.linear_f32(&w_f32, [5, 4], &x).unwrap();

        let params_k2 = SamplingParams::new(0.8, 0.9, 2).unwrap();
        let params_open = SamplingParams::new(0.8, 0.95, 0).unwrap();
        for (params, seed) in [(params_k2, 7u64), (params_open, 13u64)] {
            let mut host_s = Sampler::new(params, seed);
            let want = host_s.sample(&full_f32[..4]).unwrap();
            let mut dev_s = Sampler::new(params, seed);
            let got = ctx
                .linear_shortlist_sample_f32(&w_f32, [5, 4], &x, &mut dev_s, 4, None)
                .unwrap();
            assert_eq!(got, want);
            assert_eq!(dev_s.rng_state(), host_s.rng_state());
        }

        // Validations refuse ineligible samplers / undersized bitmask / unmasked active grammar.
        let mut greedy = Sampler::greedy();
        assert!(matches!(
            ctx.linear_shortlist_sample_f32(&w_f32, [5, 4], &x, &mut greedy, 4, None),
            Err(EngError::BadRequest(_))
        ));
        let mut k21 = Sampler::new(SamplingParams::new(0.8, 0.9, 21).unwrap(), 1);
        assert!(matches!(
            ctx.linear_shortlist_sample_f32(&w_f32, [5, 4], &x, &mut k21, 4, None),
            Err(EngError::BadRequest(_))
        ));

        // Masked GPU-bitmask shortlist excludes row 0 (unmasked argmax) and matches host sampler.
        let allowed = vec![1u32, 3];
        let mut mask = LogitBitmask::empty(4);
        for &id in &allowed {
            mask.set(id, true);
        }
        let mut host_masked = mk_masked(SamplingParams::greedy(), 0, allowed.clone(), 4);
        let want_masked = host_masked.sample(&full_f32[..4]).unwrap();
        let mut dev_masked = mk_masked(SamplingParams::greedy(), 0, allowed.clone(), 4);
        let got_masked = ctx
            .linear_shortlist_sample_f32(&w_f32, [5, 4], &x, &mut dev_masked, 4, Some(&mask))
            .unwrap();
        dev_masked.observe_external_token(got_masked).unwrap();
        assert_eq!(got_masked, want_masked);
        assert_eq!(dev_masked.rng_state(), host_masked.rng_state());
        assert!(matches!(
            ctx.linear_shortlist_sample_f32(&w_f32, [5, 4], &x, &mut dev_masked, 4, None),
            Err(EngError::BadRequest(ref m)) if m.contains("ineligible")
        ));
        let short_mask = LogitBitmask::all_allowed(3);
        assert!(matches!(
            ctx.linear_shortlist_sample_f32(
                &w_f32,
                [5, 4],
                &x,
                &mut dev_masked,
                4,
                Some(&short_mask)
            ),
            Err(EngError::BadRequest(ref m)) if m.contains("bitmask")
        ));

        // Edge case: sampler_vocab == 1.
        let mut host_v1 = Sampler::new(params_k2, 3);
        let want_v1 = host_v1.sample(&full_f32[..1]).unwrap();
        let mut dev_v1 = Sampler::new(params_k2, 3);
        assert_eq!(
            ctx.linear_shortlist_sample_f32(&w_f32, [5, 4], &x, &mut dev_v1, 1, None)
                .unwrap(),
            want_v1
        );

        // BF16 resident shortlist + masked open draw + non-finite xf refusal before sampling.
        let bf16_codes: Vec<u16> = f32_weights[..16]
            .iter()
            .map(|&v| half::bf16::from_f32(v).to_bits())
            .collect();
        let w_bf16 = ctx
            .upload(
                &bf16_codes
                    .iter()
                    .flat_map(|c| c.to_le_bytes())
                    .collect::<Vec<_>>(),
            )
            .unwrap();
        let full_bf16 = ctx.bf16_matvec(&w_bf16, [4, 4], &x).unwrap();
        let mut host_b = mk_masked(params_open, 19, allowed.clone(), 4);
        let want_b = host_b.sample(&full_bf16).unwrap();
        let mut dev_b = mk_masked(params_open, 19, allowed, 4);
        let got_b = ctx
            .bf16_matvec_shortlist_sample(&w_bf16, [4, 4], &x, &mut dev_b, 4, Some(&mask))
            .unwrap();
        dev_b.observe_external_token(got_b).unwrap();
        assert_eq!(got_b, want_b);
        assert_eq!(dev_b.rng_state(), host_b.rng_state());

        let mut bad_bf16_codes = bf16_codes;
        bad_bf16_codes[5] = 0x7fc0;
        let bad_bf16 = ctx
            .upload(
                &bad_bf16_codes
                    .iter()
                    .flat_map(|c| c.to_le_bytes())
                    .collect::<Vec<_>>(),
            )
            .unwrap();
        let mut bad_s = Sampler::new(params_k2, 19);
        let rng_before = bad_s.rng_state();
        let err = ctx
            .bf16_matvec_shortlist_sample(&bad_bf16, [4, 4], &x, &mut bad_s, 4, None)
            .unwrap_err();
        assert!(
            matches!(err, EngError::BadRequest(ref m) if m.contains("non-finite")),
            "got: {err:?}"
        );
        assert_eq!(bad_s.rng_state(), rng_before);
        let mut bad_masked = mk_masked(params_open, 19, vec![1, 3], 4);
        let masked_rng_before = bad_masked.rng_state();
        let masked_err = ctx
            .bf16_matvec_shortlist_sample(&bad_bf16, [4, 4], &x, &mut bad_masked, 4, Some(&mask))
            .unwrap_err();
        assert!(
            matches!(masked_err, EngError::BadRequest(ref m) if m.contains("non-finite")),
            "got: {masked_err:?}"
        );
        assert_eq!(bad_masked.rng_state(), masked_rng_before);
        ctx.ensure_usable().unwrap();

        // F8_E4M3 resident shortlist matches host sampler, coalesces xf into one 244 B D2H,
        // and rejects non-positive scale.
        let f8_codes: Vec<u8> = vec![
            0x38, 0xb8, 0x30, 0x40, //
            0xb0, 0x3c, 0x44, 0x80, //
            0x34, 0x3a, 0xbc, 0x3e, //
            0x42, 0xaa, 0x32, 0x36, //
        ];
        let w_f8 = ctx.upload(&f8_codes).unwrap();
        let full_f8 = ctx.f8_matvec(&w_f8, 0.5, [4, 4], &x).unwrap();
        let mut host_f8 = Sampler::new(params_k2, 23);
        let want_f8 = host_f8.sample(&full_f8).unwrap();
        let mut dev_f8 = Sampler::new(params_k2, 23);
        let d2h_244_before = ctx
            .buffer_requests()
            .ranged_d2h
            .get(&244)
            .copied()
            .unwrap_or(0);
        let scalar_before = ctx.scalar_read_requests();
        let got_f8 = ctx
            .f8_matvec_shortlist_sample(&w_f8, 0.5, [4, 4], &x, &mut dev_f8, 4, None)
            .unwrap();
        assert_eq!(got_f8, want_f8);
        assert_eq!(dev_f8.rng_state(), host_f8.rng_state());
        assert_eq!(
            ctx.buffer_requests()
                .ranged_d2h
                .get(&244)
                .copied()
                .unwrap_or(0),
            d2h_244_before + 1
        );
        assert_eq!(ctx.scalar_read_requests(), scalar_before);
        assert!(
            ctx.f8_matvec_shortlist_sample(&w_f8, 0.0, [4, 4], &x, &mut dev_f8, 4, None)
                .is_err()
        );
        ctx.ensure_usable().unwrap();
    }
}

#[cfg(test)]
mod fixed_projection_contract_tests {
    use super::*;

    #[test]
    fn fixed_projection_plan_contract_accepts_vocab_above_input_width_limit() {
        let (plan, charged) = CudaContext::fixed_projection_plan([131_071, 8191]).unwrap();
        assert_eq!(plan.growth, Growth::Fixed);
        assert_eq!(plan.shapes.len(), 1);
        assert_eq!(plan.shapes[0].n_rows, 131_072);
        assert_eq!(plan.shapes[0].k, 8192);
        assert_eq!(plan.shapes[0].tokens, 1);
        assert!(plan.shapes[0].n_rows > native::MAX_DIM);
        let workspace = workspace::place(plan.caps().unwrap()).unwrap().total;
        assert_eq!(
            charged,
            u64::try_from(workspace.checked_add(native::ARGMAX_SCRATCH_BYTES).unwrap()).unwrap()
        );
    }

    #[test]
    fn fixed_projection_plan_contract_rejects_invalid_axes_before_native_sizing() {
        for shape in [
            [0, 16],
            [128, 0],
            [128, native::MAX_DIM + 1],
            [usize::MAX, 16],
            [c_int::MAX as usize, 16],
        ] {
            assert!(matches!(
                CudaContext::fixed_projection_plan(shape),
                Err(EngError::BadRequest(_))
            ));
        }
    }
}
