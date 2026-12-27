//! Portable transactional Virtual Memory Management (VMM) core (`kernels::vmm_core`).
//!
//! Owns the backend-neutral substrate state machine, conservative seven-quantity accounting
//! contract, aggregate credit subdivision, authoritative backing lifetime leases with
//! exclude-before-drain mutation protection, generation-based graph invalidation, and the
//! default-off `FIFI_CUDA_VMM` tri-state switch parser.
//!
//! Concrete CUDA driver calls and `DeviceBuffer` integration live in `kernels::cuda::vmm` and
//! `kernels::cuda::native::vmm`. This module contains zero `unsafe` code so the entire
//! fault-injection and accounting contract matrix runs on every host build as well as on live
//! CUDA hardware.

#![allow(
    dead_code,
    reason = "experimental default-off VMM substrate staged ahead of downstream KV and expert callers"
)]

use std::ops::Range;
#[cfg(test)]
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use crate::EngError;
use crate::env_switch::{parse_auto_or_bool, parse_opt_utf8};
use crate::family::execution_identity::DeviceRef;

/// Structured cancellation error for VMM transactions (never latches backend terminal state).
pub(crate) fn vmm_cancelled_error() -> EngError {
    EngError::BadRequest("cuda vmm: operation cancelled".to_owned())
}

/// True when `err` represents an explicit VMM transaction cancellation.
pub(crate) fn is_vmm_cancelled(err: &EngError) -> bool {
    matches!(err, EngError::BadRequest(msg) if msg == "cuda vmm: operation cancelled")
}

/// Constructs an all-unknown [`DeviceRef`] fallback when static device attributes are unavailable.
pub(crate) fn unknown_device_ref() -> DeviceRef {
    DeviceRef {
        name: None,
        uuid: None,
        compute_capability: None,
        sm_count: None,
        vram_total_bytes: None,
        driver: None,
        cuda_runtime: None,
        unified_addressing: None,
        managed_memory: None,
        integrated: None,
        pcie_link: None,
    }
}

/// Experimental default-off environment switch opting into stock-driver CUDA VMM physical
/// backing (`0`/`false`/`off`/`no` explicit rollback, `auto`/unset defaults off, `1`/`true`/`on`
/// opts in subject to hardware capability and memory admission).
pub(crate) const CUDA_VMM_ENV: &str = "FIFI_CUDA_VMM";

/// Resolved configuration for [`CUDA_VMM_ENV`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct VmmSwitchConfig {
    /// Effective enablement after applying `explicit_override.unwrap_or(qualified_default)`.
    pub(crate) enabled: bool,
    /// Explicit environment override, if set to a boolean word (`None` for unset/blank/`auto`).
    pub(crate) explicit_override: Option<bool>,
}

impl VmmSwitchConfig {
    /// Default-off configuration (unset / `auto` with `qualified_default == false`).
    pub(crate) const fn disabled() -> Self {
        Self {
            enabled: false,
            explicit_override: None,
        }
    }

    /// Explicit opt-in (`FIFI_CUDA_VMM=1`).
    #[cfg(test)]
    pub(crate) const fn explicit_enabled() -> Self {
        Self {
            enabled: true,
            explicit_override: Some(true),
        }
    }

    /// Explicit rollback (`FIFI_CUDA_VMM=0`).
    #[cfg(test)]
    pub(crate) const fn explicit_disabled() -> Self {
        Self {
            enabled: false,
            explicit_override: Some(false),
        }
    }

    /// Qualified automatic default for the VMM substrate: remains `false` until independent
    /// combined-stack production qualification promotes a specific operating envelope.
    pub(crate) const fn qualified_default() -> bool {
        false
    }

    /// Parses [`CUDA_VMM_ENV`] from the current process environment (fail-closed on invalid UTF-8
    /// or unrecognized tokens).
    pub(crate) fn from_env() -> Result<Self, EngError> {
        let raw = std::env::var_os(CUDA_VMM_ENV);
        let text = parse_opt_utf8(CUDA_VMM_ENV, raw.as_deref()).map_err(EngError::BadRequest)?;
        Self::resolve(text)
    }

    /// Pure parser for testing without mutating process-global environment variables.
    pub(crate) fn resolve(raw: Option<&str>) -> Result<Self, EngError> {
        let explicit_override =
            parse_auto_or_bool(CUDA_VMM_ENV, raw).map_err(EngError::BadRequest)?;
        let enabled = explicit_override.unwrap_or(Self::qualified_default());
        Ok(Self {
            enabled,
            explicit_override,
        })
    }
}

/// Structured, machine-readable refusal reason when stock-driver CUDA VMM cannot be activated.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum VmmRefusalReason {
    /// Default-off experimental switch is unset/`auto` or explicitly rolled back (`=0`).
    SwitchDisabled,
    /// Scoped discrete-GPU boundary: integrated/unified memory devices use conventional or
    /// dedicated unified-memory elastic backing rather than discrete CUDA VMM handles.
    IntegratedUnifiedMemory,
    /// CUDA driver library or required VMM entry points are unavailable (e.g. driverless host).
    DriverUnavailable,
    /// Device reports `CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED == 0`.
    DeviceUnsupported,
    /// Driver returned zero, non-power-of-two, or inconsistent minimum/recommended granularities.
    InvalidGranularity,
    /// Diagnostic device or driver capability query failed without latching backend state.
    DeviceQueryFailed,
}

impl VmmRefusalReason {
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::SwitchDisabled => "switch_disabled",
            Self::IntegratedUnifiedMemory => "integrated_unified_memory",
            Self::DriverUnavailable => "driver_unavailable",
            Self::DeviceUnsupported => "device_unsupported",
            Self::InvalidGranularity => "invalid_granularity",
            Self::DeviceQueryFailed => "device_query_failed",
        }
    }
}

/// Raw probe output from the platform driver before policy/topology evaluation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct VmmProbeSnapshot {
    pub(crate) supported: bool,
    pub(crate) min_granularity: usize,
    pub(crate) recommended_granularity: usize,
    pub(crate) refusal_hint: Option<VmmRefusalReason>,
}

/// Authoritative runtime capability record for stock-driver CUDA VMM on one device.
///
/// Consumes [`DeviceRef`] and the device's integrated-memory attribute rather than hardcoding
/// GPU names or a fixed `2 MiB` granularity.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct VmmDeviceCapabilities {
    pub(crate) device_ordinal: i32,
    pub(crate) compute_capability: Option<String>,
    pub(crate) sm_count: Option<u32>,
    pub(crate) integrated: bool,
    pub(crate) min_granularity: usize,
    pub(crate) recommended_granularity: usize,
    pub(crate) supported: bool,
    pub(crate) refusal: Option<VmmRefusalReason>,
}

impl VmmDeviceCapabilities {
    /// Evaluates runtime VMM eligibility from authoritative [`DeviceRef`], `integrated` topology
    /// flag, and raw driver probe output. Never assumes a hardcoded allocation granularity.
    pub(crate) fn evaluate(
        device_ordinal: i32,
        device_ref: &DeviceRef,
        integrated: bool,
        probe: VmmProbeSnapshot,
    ) -> Self {
        let mut caps = Self {
            device_ordinal,
            compute_capability: device_ref.compute_capability.clone(),
            sm_count: device_ref.sm_count,
            integrated,
            min_granularity: 0,
            recommended_granularity: 0,
            supported: false,
            refusal: None,
        };
        if integrated {
            caps.refusal = Some(VmmRefusalReason::IntegratedUnifiedMemory);
            return caps;
        }
        if !probe.supported {
            caps.refusal = Some(
                probe
                    .refusal_hint
                    .unwrap_or(VmmRefusalReason::DeviceUnsupported),
            );
            return caps;
        }
        let min_g = probe.min_granularity;
        let rec_g = probe.recommended_granularity;
        let valid_gran = min_g > 0
            && min_g.is_power_of_two()
            && rec_g >= min_g
            && rec_g.is_power_of_two()
            && rec_g.is_multiple_of(min_g);
        if !valid_gran {
            caps.refusal = Some(VmmRefusalReason::InvalidGranularity);
            return caps;
        }
        caps.min_granularity = min_g;
        caps.recommended_granularity = rec_g;
        caps.supported = true;
        caps
    }

    /// Rounds `bytes` up to a whole multiple of `chunk_bytes` (validated against runtime
    /// `min_granularity`), returning `None` on zero/invalid granularity or overflow.
    pub(crate) fn align_va_bytes(&self, bytes: usize, chunk_bytes: usize) -> Option<usize> {
        if !self.supported || bytes == 0 || !self.valid_chunk_bytes(chunk_bytes) {
            return None;
        }
        bytes.checked_next_multiple_of(chunk_bytes)
    }

    /// Validates that `chunk_bytes` is a positive multiple of the runtime-queried minimum
    /// physical allocation granularity.
    pub(crate) fn valid_chunk_bytes(&self, chunk_bytes: usize) -> bool {
        self.supported
            && self.min_granularity > 0
            && chunk_bytes >= self.min_granularity
            && chunk_bytes.is_multiple_of(self.min_granularity)
    }
}

/// Machine-readable reason why a caller fell back to conventional allocation instead of VMM.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum VmmFallbackReason {
    CapabilityRefused(VmmRefusalReason),
    VirtualReserveFailed,
    PhysicalAllocationOom,
    BackendTerminal,
}

impl VmmFallbackReason {
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::CapabilityRefused(reason) => reason.as_str(),
            Self::VirtualReserveFailed => "virtual_reserve_failed",
            Self::PhysicalAllocationOom => "physical_allocation_oom",
            Self::BackendTerminal => "backend_terminal",
        }
    }
}

/// Decision returned when requesting VMM backing with conventional allocation fallback.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum VmmFallbackDecision {
    UseVmm {
        chunk_bytes: usize,
        reserved_va_bytes: usize,
    },
    UseConventional {
        reason: VmmFallbackReason,
    },
}

impl VmmFallbackDecision {
    pub(crate) const fn is_vmm(&self) -> bool {
        matches!(self, Self::UseVmm { .. })
    }

    pub(crate) const fn reason_str(&self) -> &'static str {
        match self {
            Self::UseVmm { .. } => "vmm_enabled",
            Self::UseConventional { reason } => reason.as_str(),
        }
    }
}

/// Evaluates whether an allocation request should use VMM or fall back to conventional backing.
pub(crate) fn decide_vmm_or_conventional(
    switch: VmmSwitchConfig,
    caps: &VmmDeviceCapabilities,
    logical_bytes: usize,
    requested_chunk_bytes: Option<usize>,
) -> VmmFallbackDecision {
    if !switch.enabled {
        return VmmFallbackDecision::UseConventional {
            reason: VmmFallbackReason::CapabilityRefused(VmmRefusalReason::SwitchDisabled),
        };
    }
    if !caps.supported {
        let refusal = caps.refusal.unwrap_or(VmmRefusalReason::DeviceUnsupported);
        return VmmFallbackDecision::UseConventional {
            reason: VmmFallbackReason::CapabilityRefused(refusal),
        };
    }
    let chunk_bytes = requested_chunk_bytes.unwrap_or(caps.recommended_granularity);
    let Some(reserved_va_bytes) = caps.align_va_bytes(logical_bytes, chunk_bytes) else {
        return VmmFallbackDecision::UseConventional {
            reason: VmmFallbackReason::CapabilityRefused(VmmRefusalReason::InvalidGranularity),
        };
    };
    VmmFallbackDecision::UseVmm {
        chunk_bytes,
        reserved_va_bytes,
    }
}

/// Driver-level error classification for [`VmmDriverOps`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum VmmDriverError {
    /// Non-terminal out-of-memory refusal (`CUDA_ERROR_OUT_OF_MEMORY`).
    OutOfMemory { message: String },
    /// Driver library or VMM symbols unavailable.
    DriverUnavailable,
    /// Operation rejected due to invalid arguments before hitting device state.
    InvalidArgument(String),
    /// Driver or stream failure with native status code.
    DeviceFailure { status: i32, message: String },
}

impl VmmDriverError {
    pub(crate) fn into_eng_error(self, operation: &'static str) -> EngError {
        match self {
            Self::OutOfMemory { message } => {
                EngError::MemoryPlan(format!("{operation}: {message}"))
            }
            Self::DriverUnavailable => EngError::Backend {
                operation,
                message: "CUDA driver VMM symbols unavailable".to_owned(),
            },
            Self::InvalidArgument(message) => {
                EngError::BadRequest(format!("{operation}: {message}"))
            }
            Self::DeviceFailure { status, message } => EngError::Backend {
                operation,
                message: format!("{message} (status {status})"),
            },
        }
    }
}

/// Low-level VMM driver operations abstracted for deterministic fault injection and live CUDA.
pub(crate) trait VmmDriverOps {
    fn device_ordinal(&self) -> i32;
    fn is_terminal(&self) -> bool;
    fn capture_window_open(&self) -> bool;

    fn reserve_va(&self, bytes: usize, alignment: usize) -> Result<u64, VmmDriverError>;
    fn free_va(&self, va: u64, bytes: usize) -> Result<(), VmmDriverError>;

    fn create_physical(&self, bytes: usize) -> Result<u64, VmmDriverError>;
    fn release_physical(&self, handle: u64) -> Result<(), VmmDriverError>;

    fn map_chunk(&self, va: u64, bytes: usize, handle: u64) -> Result<(), VmmDriverError>;
    fn set_access_rw(&self, va: u64, bytes: usize) -> Result<(), VmmDriverError>;
    fn set_access_none(&self, va: u64, bytes: usize) -> Result<(), VmmDriverError>;
    fn unmap_chunk(&self, va: u64, bytes: usize) -> Result<(), VmmDriverError>;

    /// Zero-fills `va..va + bytes` and fences completion before publication so cross-tenant
    /// physical pages never leak prior tenant bytes.
    fn zero_and_fence(&self, va: u64, bytes: usize) -> Result<(), VmmDriverError>;

    /// Waits for a previously recorded asynchronous reader fence (`fence_id`) to complete.
    fn wait_fence(&self, fence_id: u64) -> Result<(), VmmDriverError>;
}

/// Opaque credit handle returned by [`VmmAccountingHooks::reserve_physical`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct VmmCreditToken {
    pub(crate) id: u64,
    pub(crate) bytes: u64,
}

/// Opaque committed physical allocation handle created at `cuMemCreate` and retained until all
/// mappings and references resolve and `cuMemRelease` positively succeeds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct VmmPhysicalToken {
    pub(crate) id: u64,
    pub(crate) bytes: u64,
}

/// Authoritative accounting seam for binding `VmmBackingCore` into `ResourceLedger` without
/// introducing a parallel ledger or double-reserving aggregate credits.
pub(crate) trait VmmAccountingHooks {
    fn reserve_physical(&self, bytes: u64) -> Result<VmmCreditToken, EngError>;
    fn commit_allocated(&self, credit: VmmCreditToken) -> VmmPhysicalToken;
    fn mark_quarantined(&self, physical: &VmmPhysicalToken, reason: &'static str);
    fn release_physical(&self, physical: VmmPhysicalToken);
    fn cancel_credit(&self, credit: VmmCreditToken);
    fn on_va_reserved(&self, va_bytes: u64, logical_bytes: u64);
    fn on_va_released(&self, va_bytes: u64, logical_bytes: u64);
}

/// No-op accounting hooks restricted strictly to host unit tests.
#[cfg(test)]
#[derive(Debug, Default)]
pub(crate) struct NoopVmmAccountingHooks {
    next_id: AtomicU64,
}

#[cfg(test)]
impl VmmAccountingHooks for NoopVmmAccountingHooks {
    fn reserve_physical(&self, bytes: u64) -> Result<VmmCreditToken, EngError> {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed) + 1;
        Ok(VmmCreditToken { id, bytes })
    }

    fn commit_allocated(&self, credit: VmmCreditToken) -> VmmPhysicalToken {
        VmmPhysicalToken {
            id: credit.id,
            bytes: credit.bytes,
        }
    }

    fn mark_quarantined(&self, _physical: &VmmPhysicalToken, _reason: &'static str) {}
    fn release_physical(&self, _physical: VmmPhysicalToken) {}
    fn cancel_credit(&self, _credit: VmmCreditToken) {}
    fn on_va_reserved(&self, _va_bytes: u64, _logical_bytes: u64) {}
    fn on_va_released(&self, _va_bytes: u64, _logical_bytes: u64) {}
}

/// Pre-admitted aggregate credit subdivider preventing double reservation between an outer
/// multi-layer planner (e.g. progressive KV growth) and inner per-chunk `cuMemCreate` calls.
///
/// Acquires ONE aggregate reservation via `reserve_physical(total_bytes)` up front, subdivides
/// chunk credits locally without calling `reserve_physical` again, and returns any unspent
/// remainder cleanly when dropped.
pub(crate) struct VmmCreditSubdivider<'a, A: VmmAccountingHooks> {
    hooks: &'a A,
    token: Option<VmmCreditToken>,
    remaining_bytes: u64,
}

impl<'a, A: VmmAccountingHooks> VmmCreditSubdivider<'a, A> {
    pub(crate) fn reserve_aggregate(hooks: &'a A, total_bytes: u64) -> Result<Self, EngError> {
        let token = hooks.reserve_physical(total_bytes)?;
        Ok(Self {
            hooks,
            token: Some(token),
            remaining_bytes: total_bytes,
        })
    }

    /// Wraps an already-admitted [`VmmCreditToken`] (e.g., sliced out of an outer
    /// `LedgerReservation`) without calling `hooks.reserve_physical` a second time, returning any
    /// unspent remainder cleanly when finished or dropped.
    pub(crate) fn from_pre_reserved(hooks: &'a A, token: VmmCreditToken) -> Self {
        let remaining_bytes = token.bytes;
        Self {
            hooks,
            token: Some(token),
            remaining_bytes,
        }
    }

    pub(crate) fn remaining_bytes(&self) -> u64 {
        self.remaining_bytes
    }

    /// Carves `bytes` out of the pre-reserved aggregate credit without performing another
    /// admission reservation, preserving the parent reservation `id` for downstream ledger debit.
    pub(crate) fn take_slice(&mut self, bytes: u64) -> Result<VmmCreditToken, EngError> {
        if bytes > self.remaining_bytes {
            return Err(EngError::MemoryPlan(format!(
                "VMM aggregate credit slice of {bytes} bytes exceeds remaining {} bytes",
                self.remaining_bytes
            )));
        }
        self.remaining_bytes -= bytes;
        let parent_id = self.token.map_or(0, |t| t.id);
        Ok(VmmCreditToken {
            id: parent_id,
            bytes,
        })
    }

    /// Returns an unused slice back into the subdivider's remaining balance (e.g. if `cuMemCreate`
    /// failed before committing).
    pub(crate) fn return_slice(&mut self, slice: VmmCreditToken) {
        self.remaining_bytes = self.remaining_bytes.saturating_add(slice.bytes);
    }

    /// Cancels all unspent credit cleanly.
    pub(crate) fn finish(mut self) {
        self.cancel_remaining();
    }

    fn cancel_remaining(&mut self) {
        if let Some(mut tok) = self.token.take()
            && self.remaining_bytes > 0
        {
            tok.bytes = self.remaining_bytes;
            self.hooks.cancel_credit(tok);
            self.remaining_bytes = 0;
        }
    }
}

impl<A: VmmAccountingHooks> Drop for VmmCreditSubdivider<'_, A> {
    fn drop(&mut self) {
        self.cancel_remaining();
    }
}

trait CreditSliceSource {
    fn take_slice(&mut self, bytes: u64) -> Result<VmmCreditToken, EngError>;
    fn return_slice(&mut self, slice: VmmCreditToken);
}

impl<A: VmmAccountingHooks> CreditSliceSource for VmmCreditSubdivider<'_, A> {
    fn take_slice(&mut self, bytes: u64) -> Result<VmmCreditToken, EngError> {
        VmmCreditSubdivider::take_slice(self, bytes)
    }

    fn return_slice(&mut self, slice: VmmCreditToken) {
        VmmCreditSubdivider::return_slice(self, slice);
    }
}

struct StandaloneCreditPool {
    base_id: u64,
    remaining_bytes: u64,
}

impl CreditSliceSource for StandaloneCreditPool {
    fn take_slice(&mut self, bytes: u64) -> Result<VmmCreditToken, EngError> {
        if bytes > self.remaining_bytes {
            return Err(EngError::MemoryPlan(
                "VMM standalone credit exhaustion".to_owned(),
            ));
        }
        self.remaining_bytes -= bytes;
        Ok(VmmCreditToken {
            id: self.base_id,
            bytes,
        })
    }

    fn return_slice(&mut self, slice: VmmCreditToken) {
        self.remaining_bytes = self.remaining_bytes.saturating_add(slice.bytes);
    }
}

/// Explicit per-chunk physical allocation and mapping lifecycle state.
///
/// Supplements (never replaces) the seven authoritative accounting quantities in
/// [`VmmBufferAccounting`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum VmmChunkState {
    /// Virtual address slot has no physical handle allocated or mapped.
    Unallocated,
    /// `cuMemCreate` succeeded; physical memory is committed even though no VA mapping exists.
    AllocatedUnmapped,
    /// `cuMemMap` succeeded; access permissions are not yet enabled.
    MappedNoAccess,
    /// `cuMemSetAccess(RW)` succeeded; cross-tenant sanitization zero-fill is in progress.
    MappedSanitizing,
    /// Sanitization fenced; visible to callers holding an authoritative [`VmmBackingLease`].
    Published,
    /// Phase A unmap completed (`PROT_NONE` + `cuMemUnmap`) with physical handle retained for
    /// exact rollback until logical contraction commits in Phase B.
    UnmappingReversible,
    /// All mappings and references resolved and `cuMemRelease` positively returned success.
    Released,
    /// Rollback, unmap, or `cuMemRelease` failed (or backend terminated while handle was live);
    /// physical commitment remains conservatively charged and conflicting admission is refused.
    Quarantined,
}

impl VmmChunkState {
    /// True whenever the chunk holds unresolved physical memory that MUST remain charged in
    /// `committed_physical_bytes`.
    pub(crate) const fn is_physically_committed(self) -> bool {
        matches!(
            self,
            Self::AllocatedUnmapped
                | Self::MappedNoAccess
                | Self::MappedSanitizing
                | Self::Published
                | Self::UnmappingReversible
                | Self::Quarantined
        )
    }

    pub(crate) const fn is_mapped(self) -> bool {
        matches!(
            self,
            Self::MappedNoAccess | Self::MappedSanitizing | Self::Published
        )
    }
}

/// Per-chunk ownership record tracking handle identity, mappings, external references, tenant
/// epoch, occupancy, and quarantine diagnostics.
#[derive(Clone, Debug)]
pub(crate) struct VmmChunkRecord {
    pub(crate) state: VmmChunkState,
    pub(crate) handle: Option<u64>,
    pub(crate) physical_token: Option<VmmPhysicalToken>,
    pub(crate) mapping_count: u32,
    pub(crate) external_ref_count: u32,
    pub(crate) pinned_refs: u32,
    pub(crate) occupied_bytes: u64,
    pub(crate) tenant_epoch: u64,
    pub(crate) quarantine_reason: Option<&'static str>,
}

impl Default for VmmChunkRecord {
    fn default() -> Self {
        Self {
            state: VmmChunkState::Unallocated,
            handle: None,
            physical_token: None,
            mapping_count: 0,
            external_ref_count: 0,
            pinned_refs: 0,
            occupied_bytes: 0,
            tenant_epoch: 0,
            quarantine_reason: None,
        }
    }
}

/// Seven authoritative per-buffer accounting quantities supplemented by mapped/published subsets.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct VmmBufferAccounting {
    /// Logical capacity requested by the owning consumer.
    pub(crate) logical_bytes: u64,
    /// Granularity-aligned virtual address reservation (`chunk_count * chunk_bytes`).
    pub(crate) reserved_va_bytes: u64,
    /// Total physically allocated bytes whose release across all mappings and references is not
    /// yet positively confirmed (includes unmapped-allocated, reversible-unmap, and quarantined).
    pub(crate) committed_physical_bytes: u64,
    /// Subset of `committed_physical_bytes` currently mapped into the VA range.
    pub(crate) mapped_physical_bytes: u64,
    /// Subset of `mapped_physical_bytes` sanitized and published for leased execution.
    pub(crate) published_physical_bytes: u64,
    /// Valid live payload bytes currently stored inside published chunks.
    pub(crate) occupied_bytes: u64,
    /// Unspent in-flight admission credits held during a transaction.
    pub(crate) outstanding_admission_credits: u64,
    /// Subset of `committed_physical_bytes` in `Quarantined` state (conservatively committed).
    pub(crate) quarantined_bytes: u64,
    /// Whole granularity-aligned published chunks meeting ALL five reclamation preconditions
    /// (zero pins, zero external refs, zero active leases, zero pending fences, zero conflicting
    /// admission credits, unoccupied). Never conflated with `committed - occupied`.
    pub(crate) reclaimable_bytes: u64,
}

#[derive(Debug)]
struct LeaseGateState {
    backing_generation: u64,
    mutating: bool,
    poisoned: bool,
    closed: bool,
    active_leases: u64,
    next_lease_id: u64,
    pending_fences: Vec<u64>,
}

/// Authoritative backing lifetime lease gate implementing exclude-before-drain mutation safety.
#[derive(Clone, Debug)]
pub(crate) struct VmmLeaseGate {
    inner: Arc<Mutex<LeaseGateState>>,
}

impl VmmLeaseGate {
    pub(crate) fn new() -> Self {
        Self {
            inner: Arc::new(Mutex::new(LeaseGateState {
                backing_generation: 1,
                mutating: false,
                poisoned: false,
                closed: false,
                active_leases: 0,
                next_lease_id: 0,
                pending_fences: Vec::new(),
            })),
        }
    }

    pub(crate) fn backing_generation(&self) -> u64 {
        self.inner
            .lock()
            .expect("VmmLeaseGate lock poisoned")
            .backing_generation
    }

    pub(crate) fn active_leases(&self) -> u64 {
        self.inner
            .lock()
            .expect("VmmLeaseGate lock poisoned")
            .active_leases
    }

    pub(crate) fn pending_fence_count(&self) -> usize {
        self.inner
            .lock()
            .expect("VmmLeaseGate lock poisoned")
            .pending_fences
            .len()
    }

    pub(crate) fn is_mutating(&self) -> bool {
        self.inner
            .lock()
            .expect("VmmLeaseGate lock poisoned")
            .mutating
    }

    pub(crate) fn is_poisoned(&self) -> bool {
        self.inner
            .lock()
            .expect("VmmLeaseGate lock poisoned")
            .poisoned
    }

    pub(crate) fn is_closed(&self) -> bool {
        self.inner
            .lock()
            .expect("VmmLeaseGate lock poisoned")
            .closed
    }

    pub(crate) fn mark_poisoned(&self) {
        let mut st = self.inner.lock().expect("VmmLeaseGate lock poisoned");
        st.poisoned = true;
    }

    pub(crate) fn mark_closed(&self) {
        let mut st = self.inner.lock().expect("VmmLeaseGate lock poisoned");
        st.closed = true;
    }

    /// Acquires an authoritative backing lifetime lease for `byte_range` at `expected_generation`.
    /// Fails closed if the backing is closed, poisoned, mutating (excluded), or if
    /// `expected_generation` is stale.
    pub(crate) fn try_acquire_lease(
        &self,
        va_base: u64,
        byte_range: Range<usize>,
        expected_generation: u64,
        range_published: bool,
    ) -> Result<VmmBackingLease, EngError> {
        let mut st = self.inner.lock().expect("VmmLeaseGate lock poisoned");
        if st.closed {
            return Err(EngError::BadRequest(
                "VMM backing lease refused: backing is closed".to_owned(),
            ));
        }
        if st.poisoned {
            return Err(EngError::Backend {
                operation: "cuda vmm lease",
                message: "VMM backing is poisoned fail-closed after unresolved mutation failure"
                    .to_owned(),
            });
        }
        if st.mutating {
            return Err(EngError::BadRequest(
                "VMM backing lease excluded: structural mutation in progress".to_owned(),
            ));
        }
        if st.backing_generation != expected_generation {
            return Err(EngError::BadRequest(format!(
                "stale VMM backing_generation: expected {expected_generation}, current {}",
                st.backing_generation
            )));
        }
        if byte_range.is_empty() || !range_published {
            return Err(EngError::BadRequest(
                "VMM backing lease refused: requested byte range is empty or not fully published"
                    .to_owned(),
            ));
        }
        st.active_leases = st.active_leases.saturating_add(1);
        st.next_lease_id = st.next_lease_id.saturating_add(1);
        let lease_id = st.next_lease_id;
        Ok(VmmBackingLease {
            gate: Arc::clone(&self.inner),
            va_base,
            offset: byte_range.start,
            bytes: byte_range.len(),
            generation: expected_generation,
            lease_id,
            active: true,
            strided: false,
        })
    }

    /// Step 1 of exclude-before-drain: marks the gate mutating (immediately rejecting all new
    /// reader leases, captures, and async transfers) and advances `backing_generation`.
    pub(crate) fn begin_exclusion(&self) -> Result<VmmMutationExclusionGuard, EngError> {
        let mut st = self.inner.lock().expect("VmmLeaseGate lock poisoned");
        if st.closed {
            return Err(EngError::BadRequest(
                "VMM structural mutation refused: backing is closed".to_owned(),
            ));
        }
        if st.poisoned {
            return Err(EngError::Backend {
                operation: "cuda vmm mutate",
                message: "VMM structural mutation refused: backing is poisoned fail-closed"
                    .to_owned(),
            });
        }
        if st.mutating {
            return Err(EngError::BadRequest(
                "VMM structural mutation already in progress".to_owned(),
            ));
        }
        st.mutating = true;
        st.backing_generation = st.backing_generation.saturating_add(1);
        let new_generation = st.backing_generation;
        Ok(VmmMutationExclusionGuard {
            gate: Arc::clone(&self.inner),
            new_generation,
        })
    }
}

/// Active backing lifetime lease covering descriptor validation, kernel launch, asynchronous
/// transfer enqueue, and completion fence registration.
#[derive(Debug)]
#[must_use = "hold VmmBackingLease across submission and completion fence registration"]
pub(crate) struct VmmBackingLease {
    gate: Arc<Mutex<LeaseGateState>>,
    va_base: u64,
    offset: usize,
    bytes: usize,
    generation: u64,
    lease_id: u64,
    active: bool,
    strided: bool,
}

impl VmmBackingLease {
    pub(crate) fn va(&self) -> u64 {
        self.va_base.saturating_add(self.offset as u64)
    }

    pub(crate) fn offset(&self) -> usize {
        self.offset
    }

    pub(crate) fn bytes(&self) -> usize {
        self.bytes
    }

    pub(crate) fn generation(&self) -> u64 {
        self.generation
    }

    pub(crate) fn lease_id(&self) -> u64 {
        self.lease_id
    }

    /// True iff this lease is owned by `gate` (pointer identity check preventing cross-buffer
    /// lease reuse when CUDA recycles virtual addresses across distinct buffers).
    pub(crate) fn belongs_to(&self, gate: &VmmLeaseGate) -> bool {
        Arc::ptr_eq(&self.gate, &gate.inner)
    }

    /// True while this lease has not yet been explicitly released or dropped.
    pub(crate) fn is_active(&self) -> bool {
        self.active
    }

    /// True iff this lease spans strided multi-head windows with unmapped inter-head VA holes.
    /// Linear whole-span operations (`fill_u8_on`, `read_bytes_on`, `add_u32_on`, `io_range`)
    /// refuse strided leases; only strided kernels consume them via `range_or_leased`.
    pub(crate) fn is_strided(&self) -> bool {
        self.strided
    }

    /// Records an asynchronous device completion fence (e.g. a recorded stream event ID) that
    /// MUST be drained before any subsequent structural mutation unmaps backing.
    pub(crate) fn attach_async_fence(&self, fence_id: u64) {
        let mut st = self.gate.lock().expect("VmmLeaseGate lock poisoned");
        st.pending_fences.push(fence_id);
    }

    /// Explicitly releases this lease after synchronous completion or fence attachment.
    pub(crate) fn release(mut self) {
        self.release_inner();
    }

    fn release_inner(&mut self) {
        if !self.active {
            return;
        }
        self.active = false;
        let mut st = self.gate.lock().expect("VmmLeaseGate lock poisoned");
        st.active_leases = st.active_leases.saturating_sub(1);
    }
}

impl Drop for VmmBackingLease {
    fn drop(&mut self) {
        self.release_inner();
    }
}

/// RAII exclude-before-drain guard. While held, all new reader leases are rejected and
/// `backing_generation` has already advanced; mutations proceed only after `active_leases == 0`
/// and all recorded async completion fences have drained.
#[derive(Debug)]
pub(crate) struct VmmMutationExclusionGuard {
    gate: Arc<Mutex<LeaseGateState>>,
    new_generation: u64,
}

impl VmmMutationExclusionGuard {
    pub(crate) fn new_generation(&self) -> u64 {
        self.new_generation
    }

    /// Verifies zero active leases remain and drains every recorded async completion fence
    /// through `wait_fence`. Fails closed if any reader lease is still active or any fence wait
    /// returns an error (preserving un-drained fences).
    pub(crate) fn verify_drained_and_wait_fences<D: VmmDriverOps>(
        &self,
        driver: &D,
    ) -> Result<usize, EngError> {
        let pending = {
            let mut st = self.gate.lock().expect("VmmLeaseGate lock poisoned");
            if st.active_leases > 0 {
                return Err(EngError::BadRequest(format!(
                    "VMM structural mutation blocked: {} active backing lease(s) still held",
                    st.active_leases
                )));
            }
            std::mem::take(&mut st.pending_fences)
        };
        let mut drained = 0usize;
        for (idx, fence_id) in pending.iter().copied().enumerate() {
            if let Err(err) = driver.wait_fence(fence_id) {
                let mut st = self.gate.lock().expect("VmmLeaseGate lock poisoned");
                st.pending_fences.extend_from_slice(&pending[idx..]);
                return Err(err.into_eng_error("cuda vmm drain"));
            }
            drained += 1;
        }
        Ok(drained)
    }
}

impl Drop for VmmMutationExclusionGuard {
    fn drop(&mut self) {
        let mut st = self.gate.lock().expect("VmmLeaseGate lock poisoned");
        st.mutating = false;
    }
}

/// Strict generation-based CUDA Graph binding.
///
/// Stable virtual addresses alone do NOT establish safe graph replay: any structural VMM mutation
/// advances `backing_generation`, causing stale bindings to fail closed and force recapture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct VmmGraphBinding {
    pub(crate) backing_generation: u64,
}

#[derive(Default)]
struct CloseChunkOutcome {
    still_mapped: bool,
    quarantined: bool,
    err: Option<EngError>,
}

/// Portable VMM backing core owning one reserved VA range and its per-chunk transactional
/// physical mapping state machine.
pub(crate) struct VmmBackingCore<D: VmmDriverOps, A: VmmAccountingHooks> {
    driver: D,
    hooks: A,
    logical_bytes: usize,
    chunk_bytes: usize,
    reserved_va_bytes: usize,
    va_base: u64,
    va_released: bool,
    chunks: Vec<VmmChunkRecord>,
    gate: VmmLeaseGate,
    in_flight_credits: u64,
    confirmed_releases: u64,
    quarantine_events: u64,
    sanitize_ops: u64,
}

impl<D: VmmDriverOps, A: VmmAccountingHooks> VmmBackingCore<D, A> {
    /// Reserves one contiguous virtual address range sized to hold `logical_bytes` in whole
    /// `chunk_bytes` units (validated against `caps.min_granularity`). Allocates zero physical
    /// memory at creation.
    pub(crate) fn reserve(
        driver: D,
        hooks: A,
        caps: &VmmDeviceCapabilities,
        logical_bytes: usize,
        requested_chunk_bytes: Option<usize>,
    ) -> Result<Self, EngError> {
        if driver.is_terminal() {
            return Err(EngError::Backend {
                operation: "cuda vmm reserve",
                message: "CUDA backend is terminal".to_owned(),
            });
        }
        if driver.capture_window_open() {
            return Err(EngError::BadRequest(
                "cuda capture: VMM virtual reservation is not allowed inside a capture window"
                    .to_owned(),
            ));
        }
        if !caps.supported {
            let reason = caps
                .refusal
                .unwrap_or(VmmRefusalReason::DeviceUnsupported)
                .as_str();
            return Err(EngError::Backend {
                operation: "cuda vmm reserve",
                message: format!("CUDA VMM unavailable on device ({reason})"),
            });
        }
        let chunk_bytes = requested_chunk_bytes.unwrap_or(caps.recommended_granularity);
        let reserved_va_bytes = caps
            .align_va_bytes(logical_bytes, chunk_bytes)
            .ok_or_else(|| {
                EngError::BadRequest(format!(
                    "invalid VMM reservation geometry: logical={logical_bytes}, chunk={chunk_bytes}, min_gran={}",
                    caps.min_granularity
                ))
            })?;
        let chunk_count = reserved_va_bytes / chunk_bytes;
        let va_base = driver
            .reserve_va(reserved_va_bytes, caps.min_granularity)
            .map_err(|err| err.into_eng_error("cuda vmm reserve"))?;
        hooks.on_va_reserved(reserved_va_bytes as u64, logical_bytes as u64);
        Ok(Self {
            driver,
            hooks,
            logical_bytes,
            chunk_bytes,
            reserved_va_bytes,
            va_base,
            va_released: false,
            chunks: vec![VmmChunkRecord::default(); chunk_count],
            gate: VmmLeaseGate::new(),
            in_flight_credits: 0,
            confirmed_releases: 0,
            quarantine_events: 0,
            sanitize_ops: 0,
        })
    }

    pub(crate) fn driver(&self) -> &D {
        &self.driver
    }

    pub(crate) fn hooks(&self) -> &A {
        &self.hooks
    }

    pub(crate) fn va_base(&self) -> u64 {
        self.va_base
    }

    pub(crate) fn logical_bytes(&self) -> usize {
        self.logical_bytes
    }

    pub(crate) fn chunk_bytes(&self) -> usize {
        self.chunk_bytes
    }

    pub(crate) fn reserved_va_bytes(&self) -> usize {
        self.reserved_va_bytes
    }

    pub(crate) fn chunk_count(&self) -> usize {
        self.chunks.len()
    }

    pub(crate) fn chunk_state(&self, idx: usize) -> Option<VmmChunkState> {
        self.chunks.get(idx).map(|c| c.state)
    }

    pub(crate) fn chunk_record(&self, idx: usize) -> Option<&VmmChunkRecord> {
        self.chunks.get(idx)
    }

    pub(crate) fn backing_generation(&self) -> u64 {
        self.gate.backing_generation()
    }

    pub(crate) fn lease_gate(&self) -> &VmmLeaseGate {
        &self.gate
    }

    pub(crate) fn is_poisoned(&self) -> bool {
        self.gate.is_poisoned()
    }

    pub(crate) fn is_closed(&self) -> bool {
        self.gate.is_closed()
    }

    pub(crate) fn confirmed_releases(&self) -> u64 {
        self.confirmed_releases
    }

    pub(crate) fn quarantine_events(&self) -> u64 {
        self.quarantine_events
    }

    pub(crate) fn sanitize_ops(&self) -> u64 {
        self.sanitize_ops
    }

    /// Computes the exact seven authoritative accounting quantities from live chunk records and
    /// lease gate state (structural zero-drift conservation).
    pub(crate) fn accounting(&self) -> VmmBufferAccounting {
        let cb = self.chunk_bytes as u64;
        let mut committed = 0u64;
        let mut mapped = 0u64;
        let mut published = 0u64;
        let mut occupied = 0u64;
        let mut quarantined = 0u64;
        let mut reclaimable = 0u64;
        let can_reclaim = !self.gate.is_poisoned()
            && !self.gate.is_closed()
            && !self.gate.is_mutating()
            && self.gate.active_leases() == 0
            && self.gate.pending_fence_count() == 0
            && self.in_flight_credits == 0;
        for chunk in &self.chunks {
            if chunk.state.is_physically_committed() {
                committed = committed.saturating_add(cb);
            }
            if chunk.state.is_mapped() {
                mapped = mapped.saturating_add(cb);
            }
            if chunk.state == VmmChunkState::Published {
                published = published.saturating_add(cb);
                occupied = occupied.saturating_add(chunk.occupied_bytes.min(cb));
                if can_reclaim
                    && chunk.occupied_bytes == 0
                    && chunk.pinned_refs == 0
                    && chunk.external_ref_count == 0
                {
                    reclaimable = reclaimable.saturating_add(cb);
                }
            }
            if chunk.state == VmmChunkState::Quarantined {
                quarantined = quarantined.saturating_add(cb);
            }
        }
        VmmBufferAccounting {
            logical_bytes: self.logical_bytes as u64,
            reserved_va_bytes: if self.va_released {
                0
            } else {
                self.reserved_va_bytes as u64
            },
            committed_physical_bytes: committed,
            mapped_physical_bytes: mapped,
            published_physical_bytes: published,
            occupied_bytes: occupied,
            outstanding_admission_credits: self.in_flight_credits,
            quarantined_bytes: quarantined,
            reclaimable_bytes: reclaimable,
        }
    }

    /// Records the occupied payload bytes inside a published chunk (capped at `chunk_bytes`).
    pub(crate) fn set_chunk_occupied_bytes(
        &mut self,
        chunk_idx: usize,
        occupied_bytes: u64,
    ) -> Result<(), EngError> {
        let Some(chunk) = self.chunks.get_mut(chunk_idx) else {
            return Err(EngError::BadRequest(format!(
                "chunk index {chunk_idx} out of bounds ({})",
                self.chunks.len()
            )));
        };
        if chunk.state != VmmChunkState::Published {
            return Err(EngError::BadRequest(format!(
                "cannot set occupancy on chunk {chunk_idx} in state {:?}",
                chunk.state
            )));
        }
        chunk.occupied_bytes = occupied_bytes.min(self.chunk_bytes as u64);
        Ok(())
    }

    /// Increments logical pin count (e.g. shared prefix / CoW pin), preventing reclamation.
    pub(crate) fn pin_chunk(&mut self, chunk_idx: usize) -> Result<(), EngError> {
        let Some(chunk) = self.chunks.get_mut(chunk_idx) else {
            return Err(EngError::BadRequest(format!(
                "chunk index {chunk_idx} out of bounds"
            )));
        };
        if chunk.state != VmmChunkState::Published {
            return Err(EngError::BadRequest(format!(
                "cannot pin non-published chunk {chunk_idx} ({:?})",
                chunk.state
            )));
        }
        chunk.pinned_refs = chunk.pinned_refs.saturating_add(1);
        Ok(())
    }

    pub(crate) fn unpin_chunk(&mut self, chunk_idx: usize) -> Result<(), EngError> {
        let Some(chunk) = self.chunks.get_mut(chunk_idx) else {
            return Err(EngError::BadRequest(format!(
                "chunk index {chunk_idx} out of bounds"
            )));
        };
        if chunk.pinned_refs == 0 {
            return Err(EngError::BadRequest(format!(
                "chunk {chunk_idx} has zero pinned_refs"
            )));
        }
        chunk.pinned_refs -= 1;
        Ok(())
    }

    /// Acquires an external handle reference (e.g. shared/imported physical handle) on chunk
    /// `chunk_idx`. Physical recovery will NOT be credited until ALL mappings AND ALL external
    /// references have been resolved and `cuMemRelease` positively succeeds.
    pub(crate) fn acquire_external_handle_ref(&mut self, chunk_idx: usize) -> Result<(), EngError> {
        let Some(chunk) = self.chunks.get_mut(chunk_idx) else {
            return Err(EngError::BadRequest(format!(
                "chunk index {chunk_idx} out of bounds"
            )));
        };
        if chunk.handle.is_none() || chunk.state == VmmChunkState::Quarantined {
            return Err(EngError::BadRequest(format!(
                "chunk {chunk_idx} has no live physical handle to reference"
            )));
        }
        chunk.external_ref_count = chunk.external_ref_count.saturating_add(1);
        Ok(())
    }

    /// Releases one external handle reference on chunk `chunk_idx`. Only if this drops
    /// `external_ref_count` to `0` AND `mapping_count == 0` does it execute `cuMemRelease` and
    /// credit physical recovery on positive success (or quarantine on failure).
    pub(crate) fn release_external_handle_ref(&mut self, chunk_idx: usize) -> Result<(), EngError> {
        let Some(chunk) = self.chunks.get(chunk_idx) else {
            return Err(EngError::BadRequest(format!(
                "chunk index {chunk_idx} out of bounds"
            )));
        };
        if chunk.external_ref_count == 0 {
            return Err(EngError::BadRequest(format!(
                "chunk {chunk_idx} has zero external handle references"
            )));
        }
        let will_release = chunk.external_ref_count == 1
            && chunk.mapping_count == 0
            && chunk.state == VmmChunkState::AllocatedUnmapped;
        if will_release && self.driver.capture_window_open() {
            return Err(EngError::BadRequest(
                "cuda capture: VMM external handle release is not allowed inside a capture window"
                    .to_owned(),
            ));
        }
        let chunk = &mut self.chunks[chunk_idx];
        chunk.external_ref_count -= 1;
        if chunk.external_ref_count == 0
            && chunk.mapping_count == 0
            && chunk.state == VmmChunkState::AllocatedUnmapped
        {
            if self.driver.is_terminal() {
                if let Some(tok) = chunk.physical_token.as_ref() {
                    self.hooks
                        .mark_quarantined(tok, "terminal_before_external_ref_release");
                }
                chunk.state = VmmChunkState::Quarantined;
                chunk.quarantine_reason = Some("terminal_before_external_ref_release");
                self.quarantine_events += 1;
                self.gate.mark_poisoned();
                return Err(EngError::Backend {
                    operation: "cuda vmm release",
                    message: "backend terminal before external reference final release".to_owned(),
                });
            }
            if let Some(handle) = chunk.handle {
                match self.driver.release_physical(handle) {
                    Ok(()) => {
                        if let Some(tok) = chunk.physical_token.take() {
                            self.hooks.release_physical(tok);
                        }
                        chunk.handle = None;
                        chunk.state = VmmChunkState::Unallocated;
                        chunk.occupied_bytes = 0;
                        chunk.tenant_epoch = 0;
                        self.confirmed_releases += 1;
                    }
                    Err(err) => {
                        if let Some(tok) = chunk.physical_token.as_ref() {
                            self.hooks
                                .mark_quarantined(tok, "external_ref_cuMemRelease_failed");
                        }
                        chunk.state = VmmChunkState::Quarantined;
                        chunk.quarantine_reason = Some("external_ref_cuMemRelease_failed");
                        self.quarantine_events += 1;
                        self.gate.mark_poisoned();
                        return Err(err.into_eng_error("cuda vmm release"));
                    }
                }
            }
        }
        Ok(())
    }

    /// Acquires an authoritative [`VmmBackingLease`] covering `byte_range` at
    /// `expected_generation`. Rejects unmapped, partially mapped, stale-generation, poisoned,
    /// closed, or mutation-excluded requests before any GPU launch or transfer.
    pub(crate) fn acquire_lease(
        &self,
        byte_range: Range<usize>,
        expected_generation: u64,
    ) -> Result<VmmBackingLease, EngError> {
        let published = self.range_is_published(&byte_range);
        self.gate
            .try_acquire_lease(self.va_base, byte_range, expected_generation, published)
    }

    /// Acquires an authoritative [`VmmBackingLease`] covering `head_count` strided head windows
    /// `[h * head_stride_bytes .. h * head_stride_bytes + mapped_bytes_per_head)` inside one
    /// fixed-VA `HeadMajorFixedVaStride` reservation. Every active head window must be fully
    /// `Published`; unmapped inter-head holes remain unmapped (`PROT_NONE` defense-in-depth).
    pub(crate) fn acquire_strided_lease(
        &self,
        head_count: usize,
        head_stride_bytes: usize,
        mapped_bytes_per_head: usize,
        expected_generation: u64,
    ) -> Result<VmmBackingLease, EngError> {
        let total_va = head_count.saturating_mul(head_stride_bytes);
        let published = head_count > 0
            && mapped_bytes_per_head > 0
            && mapped_bytes_per_head <= head_stride_bytes
            && total_va <= self.reserved_va_bytes
            && (0..head_count).all(|h| {
                let start = h * head_stride_bytes;
                self.range_is_published(&(start..start + mapped_bytes_per_head))
            });
        let span = if published { 0..total_va } else { 0..0 };
        let mut lease =
            self.gate
                .try_acquire_lease(self.va_base, span, expected_generation, published)?;
        lease.strided = true;
        Ok(lease)
    }

    /// Pre-validates that an unmap mutation can legally enter before a multi-layer caller commits
    /// logical contraction (preventing logical-before-physical desync when unmap would be refused).
    pub(crate) fn check_unmap_ready(&self) -> Result<(), EngError> {
        if self.driver.is_terminal() {
            return Err(EngError::Backend {
                operation: "cuda vmm unmap",
                message: "CUDA backend is terminal".to_owned(),
            });
        }
        if self.driver.capture_window_open() {
            return Err(EngError::BadRequest(
                "cuda capture: VMM unmap is not allowed inside a capture window".to_owned(),
            ));
        }
        if self.gate.is_closed() {
            return Err(EngError::BadRequest(
                "VMM unmap refused: backing is closed".to_owned(),
            ));
        }
        if self.gate.is_poisoned() {
            return Err(EngError::Backend {
                operation: "cuda vmm unmap",
                message: "VMM backing is poisoned fail-closed".to_owned(),
            });
        }
        if self.gate.is_mutating() || self.gate.active_leases() > 0 {
            return Err(EngError::BadRequest(
                "VMM unmap refused: active backing lease or concurrent mutation in progress"
                    .to_owned(),
            ));
        }
        Ok(())
    }

    /// Number of pending async reader fences attached to this backing's lease gate.
    #[cfg(test)]
    pub(crate) fn pending_fence_count(&self) -> usize {
        self.gate.pending_fence_count()
    }

    /// Captures a strict generation-based graph binding for the current published layout.
    pub(crate) fn graph_binding(&self) -> Result<VmmGraphBinding, EngError> {
        if self.gate.is_closed() || self.gate.is_poisoned() || self.gate.is_mutating() {
            return Err(EngError::BadRequest(
                "cannot bind CUDA graph while VMM backing is closed, poisoned, or mutating"
                    .to_owned(),
            ));
        }
        Ok(VmmGraphBinding {
            backing_generation: self.gate.backing_generation(),
        })
    }

    /// Acquires a replay lease bound to `binding`. Stale graphs whose `backing_generation` no
    /// longer matches are rejected cleanly before replay without touching device memory.
    pub(crate) fn acquire_graph_replay_lease(
        &self,
        binding: VmmGraphBinding,
        byte_range: Range<usize>,
    ) -> Result<VmmBackingLease, EngError> {
        self.acquire_lease(byte_range, binding.backing_generation)
    }

    fn range_is_published(&self, byte_range: &Range<usize>) -> bool {
        if byte_range.is_empty() || byte_range.end > self.reserved_va_bytes {
            return false;
        }
        let first = byte_range.start / self.chunk_bytes;
        let last = (byte_range.end - 1) / self.chunk_bytes;
        (first..=last).all(|idx| {
            self.chunks
                .get(idx)
                .is_some_and(|c| c.state == VmmChunkState::Published)
        })
    }

    /// Maps, grants access, sanitizes (cross-tenant zero-fill + fence), and publishes
    /// `chunk_range` atomically using standalone admission via `self.hooks`.
    pub(crate) fn map_chunks(
        &mut self,
        chunk_range: Range<usize>,
        tenant_epoch: u64,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<u64, EngError> {
        let indices: Vec<usize> = chunk_range.collect();
        self.map_chunk_list(&indices, tenant_epoch, cancelled)
    }

    /// Maps, grants access, sanitizes, and publishes a distinct set of `chunk_indices` (used by
    /// both contiguous `BlockMajorSlab` and strided `HeadMajorFixedVaStride` growth) atomically
    /// using standalone admission via `self.hooks`.
    pub(crate) fn map_chunk_list(
        &mut self,
        chunk_indices: &[usize],
        tenant_epoch: u64,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<u64, EngError> {
        self.validate_map_indices(chunk_indices)?;
        if cancelled() {
            return Err(vmm_cancelled_error());
        }
        let total_bytes = (chunk_indices.len() as u64)
            .checked_mul(self.chunk_bytes as u64)
            .ok_or_else(|| EngError::MemoryPlan("VMM chunk byte count overflow".to_owned()))?;
        let credit = self.hooks.reserve_physical(total_bytes)?;
        self.in_flight_credits = self.in_flight_credits.saturating_add(total_bytes);
        let mut pool = StandaloneCreditPool {
            base_id: credit.id,
            remaining_bytes: total_bytes,
        };
        let res =
            self.map_chunk_indices_with_source(chunk_indices, tenant_epoch, cancelled, &mut pool);
        if pool.remaining_bytes > 0 {
            self.hooks.cancel_credit(VmmCreditToken {
                id: credit.id,
                bytes: pool.remaining_bytes,
            });
        }
        self.in_flight_credits = self.in_flight_credits.saturating_sub(total_bytes);
        res
    }

    /// Maps, sanitizes, and publishes `chunk_range` atomically using pre-admitted credit slices
    /// from an outer [`VmmCreditSubdivider`] — zero double reservation.
    pub(crate) fn map_chunks_pre_reserved(
        &mut self,
        chunk_range: Range<usize>,
        tenant_epoch: u64,
        subdivider: &mut VmmCreditSubdivider<'_, A>,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<u64, EngError> {
        let indices: Vec<usize> = chunk_range.collect();
        self.map_chunk_list_pre_reserved(&indices, tenant_epoch, subdivider, cancelled)
    }

    /// Maps, sanitizes, and publishes a distinct set of `chunk_indices` atomically using
    /// pre-admitted credit slices from an outer [`VmmCreditSubdivider`] — zero double reservation.
    pub(crate) fn map_chunk_list_pre_reserved(
        &mut self,
        chunk_indices: &[usize],
        tenant_epoch: u64,
        subdivider: &mut VmmCreditSubdivider<'_, A>,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<u64, EngError> {
        self.validate_map_indices(chunk_indices)?;
        if cancelled() {
            return Err(vmm_cancelled_error());
        }
        self.map_chunk_indices_with_source(chunk_indices, tenant_epoch, cancelled, subdivider)
    }

    fn validate_map_indices(&self, chunk_indices: &[usize]) -> Result<(), EngError> {
        if self.driver.is_terminal() {
            return Err(EngError::Backend {
                operation: "cuda vmm map",
                message: "CUDA backend is terminal".to_owned(),
            });
        }
        if self.driver.capture_window_open() {
            return Err(EngError::BadRequest(
                "cuda capture: VMM map is not allowed inside a capture window".to_owned(),
            ));
        }
        if chunk_indices.is_empty() {
            return Err(EngError::BadRequest(format!(
                "invalid empty VMM map chunk list for {} chunks",
                self.chunks.len()
            )));
        }
        let mut seen = vec![false; self.chunks.len()];
        for &idx in chunk_indices {
            if idx >= self.chunks.len() {
                return Err(EngError::BadRequest(format!(
                    "invalid VMM map chunk index {idx} for {} chunks",
                    self.chunks.len()
                )));
            }
            if seen[idx] {
                return Err(EngError::BadRequest(format!(
                    "duplicate VMM map chunk index {idx}"
                )));
            }
            seen[idx] = true;
            if self.chunks[idx].state != VmmChunkState::Unallocated {
                return Err(EngError::BadRequest(format!(
                    "VMM map refused: chunk {idx} is in state {:?}, expected Unallocated",
                    self.chunks[idx].state
                )));
            }
        }
        Ok(())
    }

    fn map_chunk_indices_with_source<S: CreditSliceSource>(
        &mut self,
        chunk_indices: &[usize],
        tenant_epoch: u64,
        cancelled: &dyn Fn() -> bool,
        credit_source: &mut S,
    ) -> Result<u64, EngError> {
        let exclusion = self.gate.begin_exclusion()?;
        exclusion.verify_drained_and_wait_fences(&self.driver)?;

        let mut touched: Vec<usize> = Vec::with_capacity(chunk_indices.len());
        for &idx in chunk_indices {
            if cancelled() {
                let rollback_err = self.rollback_partial_map(&touched);
                return Err(rollback_err.unwrap_or_else(vmm_cancelled_error));
            }
            let credit = match credit_source.take_slice(self.chunk_bytes as u64) {
                Ok(c) => c,
                Err(err) => {
                    let rb = self.rollback_partial_map(&touched);
                    return Err(rb.unwrap_or(err));
                }
            };
            let handle = match self.driver.create_physical(self.chunk_bytes) {
                Ok(h) => h,
                Err(err) => {
                    credit_source.return_slice(credit);
                    let rb = self.rollback_partial_map(&touched);
                    let primary = err.into_eng_error("cuda vmm create");
                    return Err(rb.unwrap_or(primary));
                }
            };
            // Physical commitment begins immediately on `cuMemCreate`, BEFORE `cuMemMap`.
            let physical = self.hooks.commit_allocated(credit);
            self.chunks[idx] = VmmChunkRecord {
                state: VmmChunkState::AllocatedUnmapped,
                handle: Some(handle),
                physical_token: Some(physical),
                mapping_count: 0,
                external_ref_count: 0,
                pinned_refs: 0,
                occupied_bytes: 0,
                tenant_epoch,
                quarantine_reason: None,
            };
            touched.push(idx);

            let chunk_va = self.chunk_va(idx);
            if let Err(err) = self.driver.map_chunk(chunk_va, self.chunk_bytes, handle) {
                let rb = self.rollback_partial_map(&touched);
                let primary = err.into_eng_error("cuda vmm map");
                return Err(rb.unwrap_or(primary));
            }
            self.chunks[idx].state = VmmChunkState::MappedNoAccess;
            self.chunks[idx].mapping_count = 1;

            if let Err(err) = self.driver.set_access_rw(chunk_va, self.chunk_bytes) {
                let rb = self.rollback_partial_map(&touched);
                let primary = err.into_eng_error("cuda vmm set_access");
                return Err(rb.unwrap_or(primary));
            }
            self.chunks[idx].state = VmmChunkState::MappedSanitizing;

            // Cross-tenant sanitization: zero-fill and fence BEFORE publication.
            if let Err(err) = self.driver.zero_and_fence(chunk_va, self.chunk_bytes) {
                let rb = self.rollback_partial_map(&touched);
                let primary = err.into_eng_error("cuda vmm sanitize");
                return Err(rb.unwrap_or(primary));
            }
            self.sanitize_ops = self.sanitize_ops.saturating_add(1);
        }

        // All chunks succeeded sanitization: publish atomically.
        for &idx in chunk_indices {
            self.chunks[idx].state = VmmChunkState::Published;
        }
        Ok(exclusion.new_generation())
    }

    /// Rolls back chunks created/mapped during a failed or cancelled `map_chunks` transaction.
    /// Returns `Some(err)` if rollback itself failed and quarantined one or more physical handles.
    fn rollback_partial_map(&mut self, touched: &[usize]) -> Option<EngError> {
        let mut quarantine_err: Option<EngError> = None;
        for &idx in touched.iter().rev() {
            let chunk_va = self.chunk_va(idx);
            let chunk = &mut self.chunks[idx];
            if self.driver.is_terminal() {
                if chunk.state.is_physically_committed()
                    && chunk.state != VmmChunkState::Quarantined
                {
                    if let Some(tok) = chunk.physical_token.as_ref() {
                        self.hooks
                            .mark_quarantined(tok, "map_rollback_backend_terminal");
                    }
                    chunk.state = VmmChunkState::Quarantined;
                    chunk.quarantine_reason = Some("map_rollback_backend_terminal");
                    self.quarantine_events += 1;
                    self.gate.mark_poisoned();
                }
                if quarantine_err.is_none() {
                    quarantine_err = Some(EngError::Backend {
                        operation: "cuda vmm map rollback",
                        message: "CUDA backend terminal during map rollback".to_owned(),
                    });
                }
                continue;
            }
            if chunk.state == VmmChunkState::MappedSanitizing {
                // Defense-in-depth revocation before unmap; failure is non-fatal if unmap works.
                let _ = self.driver.set_access_none(chunk_va, self.chunk_bytes);
            }
            if chunk.mapping_count > 0 {
                if let Err(err) = self.driver.unmap_chunk(chunk_va, self.chunk_bytes) {
                    if let Some(tok) = chunk.physical_token.as_ref() {
                        self.hooks
                            .mark_quarantined(tok, "map_rollback_cuMemUnmap_failed");
                    }
                    chunk.state = VmmChunkState::Quarantined;
                    chunk.quarantine_reason = Some("map_rollback_cuMemUnmap_failed");
                    self.quarantine_events += 1;
                    self.gate.mark_poisoned();
                    if quarantine_err.is_none() {
                        quarantine_err = Some(err.into_eng_error("cuda vmm map rollback"));
                    }
                    continue;
                }
                chunk.mapping_count = chunk.mapping_count.saturating_sub(1);
                chunk.state = VmmChunkState::AllocatedUnmapped;
            }
            if chunk.mapping_count == 0
                && chunk.external_ref_count == 0
                && let Some(handle) = chunk.handle
            {
                match self.driver.release_physical(handle) {
                    Ok(()) => {
                        if let Some(tok) = chunk.physical_token.take() {
                            self.hooks.release_physical(tok);
                        }
                        chunk.handle = None;
                        chunk.state = VmmChunkState::Unallocated;
                        chunk.occupied_bytes = 0;
                        chunk.tenant_epoch = 0;
                        self.confirmed_releases += 1;
                    }
                    Err(err) => {
                        if let Some(tok) = chunk.physical_token.as_ref() {
                            self.hooks
                                .mark_quarantined(tok, "map_rollback_cuMemRelease_failed");
                        }
                        chunk.state = VmmChunkState::Quarantined;
                        chunk.quarantine_reason = Some("map_rollback_cuMemRelease_failed");
                        self.quarantine_events += 1;
                        self.gate.mark_poisoned();
                        if quarantine_err.is_none() {
                            quarantine_err = Some(err.into_eng_error("cuda vmm map rollback"));
                        }
                    }
                }
            }
        }
        quarantine_err
    }

    /// Two-phase transactional unmap and release for `chunk_range`:
    /// - Phase A (reversible): excludes readers, drains leases/fences, revokes access (`PROT_NONE`
    ///   defense-in-depth), and unmaps while RETAINING all physical handles and commitments.
    ///   Failure or cancellation before Phase B runs exact rollback (remapping retained handles),
    ///   or fail-closed quarantine with retained physical commitments if rollback itself fails.
    /// - Phase B (irreversible): commits logical contraction and calls `cuMemRelease` ONLY on
    ///   handles with `mapping_count == 0 && external_ref_count == 0`, crediting physical recovery
    ///   strictly on confirmed release and quarantining any failed release.
    pub(crate) fn unmap_chunks(
        &mut self,
        chunk_range: Range<usize>,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<u64, EngError> {
        let indices: Vec<usize> = chunk_range.collect();
        self.unmap_chunk_list(&indices, cancelled)
    }

    /// Two-phase transactional unmap and release for a distinct list of `chunk_indices` (used by
    /// both contiguous `BlockMajorSlab` and strided `HeadMajorFixedVaStride` contraction).
    pub(crate) fn unmap_chunk_list(
        &mut self,
        chunk_indices: &[usize],
        cancelled: &dyn Fn() -> bool,
    ) -> Result<u64, EngError> {
        if self.driver.is_terminal() {
            return Err(EngError::Backend {
                operation: "cuda vmm unmap",
                message: "CUDA backend is terminal".to_owned(),
            });
        }
        if self.driver.capture_window_open() {
            return Err(EngError::BadRequest(
                "cuda capture: VMM unmap is not allowed inside a capture window".to_owned(),
            ));
        }
        if chunk_indices.is_empty() {
            return Err(EngError::BadRequest(format!(
                "invalid empty VMM unmap chunk list for {} chunks",
                self.chunks.len()
            )));
        }
        if cancelled() {
            return Err(vmm_cancelled_error());
        }
        let mut seen = vec![false; self.chunks.len()];
        for &idx in chunk_indices {
            if idx >= self.chunks.len() {
                return Err(EngError::BadRequest(format!(
                    "invalid VMM unmap chunk index {idx} for {} chunks",
                    self.chunks.len()
                )));
            }
            if seen[idx] {
                return Err(EngError::BadRequest(format!(
                    "duplicate VMM unmap chunk index {idx}"
                )));
            }
            seen[idx] = true;
            let chunk = &self.chunks[idx];
            if chunk.state != VmmChunkState::Published {
                return Err(EngError::BadRequest(format!(
                    "VMM unmap refused: chunk {idx} is in state {:?}, expected Published",
                    chunk.state
                )));
            }
            if chunk.pinned_refs > 0 {
                return Err(EngError::BadRequest(format!(
                    "VMM unmap refused: chunk {idx} has {} active logical pin(s)",
                    chunk.pinned_refs
                )));
            }
        }

        let exclusion = self.gate.begin_exclusion()?;
        exclusion.verify_drained_and_wait_fences(&self.driver)?;

        // Phase A: reversible unmap (handles and physical commitments RETAINED).
        let mut unmapped: Vec<usize> = Vec::with_capacity(chunk_indices.len());
        for &idx in chunk_indices {
            if cancelled() {
                let rb = self.rollback_phase_a_unmap(&unmapped);
                return Err(rb.unwrap_or_else(vmm_cancelled_error));
            }
            let chunk_va = self.chunk_va(idx);
            if let Err(err) = self.driver.set_access_none(chunk_va, self.chunk_bytes) {
                let rb = self.rollback_phase_a_unmap(&unmapped);
                let primary = err.into_eng_error("cuda vmm set_access_none");
                return Err(rb.unwrap_or(primary));
            }
            if let Err(err) = self.driver.unmap_chunk(chunk_va, self.chunk_bytes) {
                // Attempt to restore RW on `idx` (which remained mapped after failed unmap),
                // then roll back previously unmapped chunks in `unmapped`.
                if self
                    .driver
                    .set_access_rw(chunk_va, self.chunk_bytes)
                    .is_err()
                {
                    let chunk = &mut self.chunks[idx];
                    if let Some(tok) = chunk.physical_token.as_ref() {
                        self.hooks
                            .mark_quarantined(tok, "unmap_fail_restore_access_failed");
                    }
                    chunk.state = VmmChunkState::Quarantined;
                    chunk.quarantine_reason = Some("unmap_fail_restore_access_failed");
                    self.quarantine_events += 1;
                    self.gate.mark_poisoned();
                }
                let rb = self.rollback_phase_a_unmap(&unmapped);
                let primary = err.into_eng_error("cuda vmm unmap");
                return Err(rb.unwrap_or(primary));
            }
            let chunk = &mut self.chunks[idx];
            chunk.mapping_count = chunk.mapping_count.saturating_sub(1);
            chunk.state = VmmChunkState::UnmappingReversible;
            unmapped.push(idx);
        }

        // Final cancellation gate before entering irreversible Phase B physical release.
        if cancelled() {
            let rb = self.rollback_phase_a_unmap(&unmapped);
            return Err(rb.unwrap_or_else(vmm_cancelled_error));
        }

        // Phase B: logical contraction commit & irreversible physical release.
        let mut release_err: Option<EngError> = None;
        for idx in unmapped {
            let chunk = &mut self.chunks[idx];
            if chunk.mapping_count > 0 || chunk.external_ref_count > 0 {
                // Retain handle and physical commitment until ALL mappings and references clear.
                chunk.state = VmmChunkState::AllocatedUnmapped;
                chunk.occupied_bytes = 0;
                continue;
            }
            let Some(handle) = chunk.handle else {
                chunk.state = VmmChunkState::Unallocated;
                continue;
            };
            match self.driver.release_physical(handle) {
                Ok(()) => {
                    if let Some(tok) = chunk.physical_token.take() {
                        self.hooks.release_physical(tok);
                    }
                    chunk.handle = None;
                    chunk.state = VmmChunkState::Unallocated;
                    chunk.occupied_bytes = 0;
                    chunk.tenant_epoch = 0;
                    self.confirmed_releases += 1;
                }
                Err(err) => {
                    if let Some(tok) = chunk.physical_token.as_ref() {
                        self.hooks
                            .mark_quarantined(tok, "phase_b_cuMemRelease_failed");
                    }
                    chunk.state = VmmChunkState::Quarantined;
                    chunk.quarantine_reason = Some("phase_b_cuMemRelease_failed");
                    self.quarantine_events += 1;
                    self.gate.mark_poisoned();
                    if release_err.is_none() {
                        release_err = Some(err.into_eng_error("cuda vmm release"));
                    }
                }
            }
        }

        if let Some(err) = release_err {
            return Err(err);
        }
        Ok(exclusion.new_generation())
    }

    /// Re-maps retained handles from `UnmappingReversible` back to `Published` on Phase A failure
    /// or cancellation. Any chunk whose remap fails transitions to `Quarantined` with physical
    /// commitments conservatively retained and poisons the buffer fail-closed.
    fn rollback_phase_a_unmap(&mut self, unmapped: &[usize]) -> Option<EngError> {
        let mut quarantine_err: Option<EngError> = None;
        for &idx in unmapped.iter().rev() {
            let chunk_va = self.chunk_va(idx);
            let chunk = &mut self.chunks[idx];
            let Some(handle) = chunk.handle else {
                continue;
            };
            if self.driver.is_terminal() {
                if let Some(tok) = chunk.physical_token.as_ref() {
                    self.hooks
                        .mark_quarantined(tok, "unmap_rollback_backend_terminal");
                }
                chunk.state = VmmChunkState::Quarantined;
                chunk.quarantine_reason = Some("unmap_rollback_backend_terminal");
                self.quarantine_events += 1;
                self.gate.mark_poisoned();
                if quarantine_err.is_none() {
                    quarantine_err = Some(EngError::Backend {
                        operation: "cuda vmm unmap rollback",
                        message: "CUDA backend terminal during unmap rollback".to_owned(),
                    });
                }
                continue;
            }
            let map_res = self.driver.map_chunk(chunk_va, self.chunk_bytes, handle);
            if let Err(err) = map_res {
                if let Some(tok) = chunk.physical_token.as_ref() {
                    self.hooks
                        .mark_quarantined(tok, "unmap_rollback_cuMemMap_failed");
                }
                chunk.state = VmmChunkState::Quarantined;
                chunk.quarantine_reason = Some("unmap_rollback_cuMemMap_failed");
                self.quarantine_events += 1;
                self.gate.mark_poisoned();
                if quarantine_err.is_none() {
                    quarantine_err = Some(err.into_eng_error("cuda vmm unmap rollback"));
                }
                continue;
            }
            chunk.mapping_count = chunk.mapping_count.saturating_add(1);
            if let Err(err) = self.driver.set_access_rw(chunk_va, self.chunk_bytes) {
                if let Some(tok) = chunk.physical_token.as_ref() {
                    self.hooks
                        .mark_quarantined(tok, "unmap_rollback_set_access_failed");
                }
                chunk.state = VmmChunkState::Quarantined;
                chunk.quarantine_reason = Some("unmap_rollback_set_access_failed");
                self.quarantine_events += 1;
                self.gate.mark_poisoned();
                if quarantine_err.is_none() {
                    quarantine_err = Some(err.into_eng_error("cuda vmm unmap rollback"));
                }
                continue;
            }
            chunk.state = VmmChunkState::Published;
        }
        quarantine_err
    }

    /// Fail-closed containment without issuing any driver calls (used on terminal backend latch,
    /// abandoned deferred capture drops, or panic unwinds). Retains all physical commitments
    /// conservatively under quarantine and marks the lease gate closed.
    pub(crate) fn quarantine_without_driver_calls(&mut self, reason: &'static str) {
        if self.gate.is_closed() {
            return;
        }
        self.quarantine_all_live(reason);
        self.gate.mark_closed();
    }

    fn quarantine_chunk(&mut self, idx: usize, reason: &'static str) {
        let chunk = &mut self.chunks[idx];
        if let Some(tok) = chunk.physical_token.as_ref() {
            self.hooks.mark_quarantined(tok, reason);
        }
        chunk.state = VmmChunkState::Quarantined;
        chunk.quarantine_reason = Some(reason);
        self.quarantine_events += 1;
    }

    fn drain_close_fences(&mut self) -> Result<(), EngError> {
        // Exclude new readers even if buffer was already poisoned.
        let mut st = self.gate.inner.lock().expect("VmmLeaseGate lock poisoned");
        if st.active_leases > 0 {
            return Err(EngError::BadRequest(format!(
                "VMM close refused: {} active backing lease(s) still held",
                st.active_leases
            )));
        }
        st.mutating = true;
        st.backing_generation = st.backing_generation.saturating_add(1);
        let pending = std::mem::take(&mut st.pending_fences);
        drop(st);

        for (i, fence_id) in pending.iter().copied().enumerate() {
            if let Err(err) = self.driver.wait_fence(fence_id) {
                let mut st = self.gate.inner.lock().expect("VmmLeaseGate lock poisoned");
                st.pending_fences.extend_from_slice(&pending[i..]);
                st.mutating = false;
                st.poisoned = true;
                return Err(err.into_eng_error("cuda vmm close drain"));
            }
        }
        Ok(())
    }

    fn release_chunk_physical(
        &mut self,
        idx: usize,
        quarantine_reason: &'static str,
        err_op: &'static str,
    ) -> Result<(), EngError> {
        let Some(handle) = self.chunks[idx].handle else {
            return Ok(());
        };
        match self.driver.release_physical(handle) {
            Ok(()) => {
                let chunk = &mut self.chunks[idx];
                if let Some(tok) = chunk.physical_token.take() {
                    self.hooks.release_physical(tok);
                }
                chunk.handle = None;
                chunk.state = VmmChunkState::Unallocated;
                chunk.occupied_bytes = 0;
                chunk.tenant_epoch = 0;
                self.confirmed_releases += 1;
                Ok(())
            }
            Err(err) => {
                self.quarantine_chunk(idx, quarantine_reason);
                Err(err.into_eng_error(err_op))
            }
        }
    }

    fn close_chunk(&mut self, idx: usize) -> CloseChunkOutcome {
        // Never retry unmap or release on an already-quarantined chunk. This preserves
        // fail-closed physical commitments and prevents double-release hazards.
        if self.chunks[idx].state == VmmChunkState::Quarantined {
            return CloseChunkOutcome {
                still_mapped: self.chunks[idx].mapping_count > 0,
                quarantined: true,
                err: None,
            };
        }
        if self.driver.is_terminal() {
            if self.chunks[idx].state.is_physically_committed() {
                self.quarantine_chunk(idx, "close_backend_became_terminal");
                return CloseChunkOutcome {
                    still_mapped: self.chunks[idx].mapping_count > 0,
                    quarantined: true,
                    err: None,
                };
            }
            return CloseChunkOutcome::default();
        }
        if self.chunks[idx].mapping_count > 0 {
            let chunk_va = self.chunk_va(idx);
            let _ = self.driver.set_access_none(chunk_va, self.chunk_bytes);
            match self.driver.unmap_chunk(chunk_va, self.chunk_bytes) {
                Ok(()) => {
                    let chunk = &mut self.chunks[idx];
                    chunk.mapping_count = chunk.mapping_count.saturating_sub(1);
                }
                Err(err) => {
                    self.quarantine_chunk(idx, "close_cuMemUnmap_failed");
                    return CloseChunkOutcome {
                        still_mapped: true,
                        quarantined: true,
                        err: Some(err.into_eng_error("cuda vmm close unmap")),
                    };
                }
            }
        }
        if self.chunks[idx].mapping_count == 0 && self.chunks[idx].external_ref_count == 0 {
            if let Err(err) = self.release_chunk_physical(
                idx,
                "close_cuMemRelease_failed",
                "cuda vmm close release",
            ) {
                return CloseChunkOutcome {
                    still_mapped: false,
                    quarantined: true,
                    err: Some(err),
                };
            }
        } else if self.chunks[idx].handle.is_some() {
            // External references remain: keep physical commitment intact.
            self.chunks[idx].state = VmmChunkState::AllocatedUnmapped;
        }
        CloseChunkOutcome::default()
    }

    fn finish_close_va(
        &mut self,
        any_still_mapped: bool,
        any_quarantined: bool,
        first_err: &mut Option<EngError>,
    ) {
        if !any_still_mapped && !any_quarantined && !self.va_released {
            match self.driver.free_va(self.va_base, self.reserved_va_bytes) {
                Ok(()) => {
                    self.va_released = true;
                    self.hooks
                        .on_va_released(self.reserved_va_bytes as u64, self.logical_bytes as u64);
                }
                Err(err) => {
                    if first_err.is_none() {
                        *first_err = Some(err.into_eng_error("cuda vmm free_va"));
                    }
                }
            }
        }
    }

    /// Explicit, ordered asynchronous-safe teardown: excludes new readers, verifies zero active
    /// leases, drains all recorded completion fences, unmaps and releases non-quarantined physical
    /// handles (never retrying already-quarantined handles and conservatively quarantining any
    /// handle whose unmap/release fails or when backend is terminal), and frees the virtual
    /// address range only when zero mappings or quarantined handles remain.
    pub(crate) fn close(&mut self) -> Result<(), EngError> {
        if self.gate.is_closed() {
            return Ok(());
        }

        // Terminal driver containment takes priority over capture-window checks: make zero driver
        // calls and keep physical commitments conservatively charged.
        if self.driver.is_terminal() {
            self.quarantine_without_driver_calls("teardown_backend_terminal");
            return Ok(());
        }

        if self.driver.capture_window_open() {
            return Err(EngError::BadRequest(
                "cuda capture: VMM close is not allowed inside a capture window".to_owned(),
            ));
        }

        self.drain_close_fences()?;

        let mut first_err: Option<EngError> = None;
        let mut any_still_mapped = false;
        let mut any_quarantined = false;
        for idx in 0..self.chunks.len() {
            let outcome = self.close_chunk(idx);
            any_still_mapped |= outcome.still_mapped;
            any_quarantined |= outcome.quarantined;
            if first_err.is_none() {
                first_err = outcome.err;
            }
        }

        self.finish_close_va(any_still_mapped, any_quarantined, &mut first_err);

        let mut st = self.gate.inner.lock().expect("VmmLeaseGate lock poisoned");
        st.mutating = false;
        st.closed = true;
        if first_err.is_some() || any_quarantined {
            st.poisoned = true;
        }
        drop(st);

        match first_err {
            Some(err) => Err(err),
            None => Ok(()),
        }
    }

    fn quarantine_all_live(&mut self, reason: &'static str) {
        for chunk in &mut self.chunks {
            if chunk.state.is_physically_committed() && chunk.state != VmmChunkState::Quarantined {
                if let Some(tok) = chunk.physical_token.as_ref() {
                    self.hooks.mark_quarantined(tok, reason);
                }
                chunk.state = VmmChunkState::Quarantined;
                chunk.quarantine_reason = Some(reason);
                self.quarantine_events += 1;
            }
        }
        self.gate.mark_poisoned();
    }

    fn chunk_va(&self, chunk_idx: usize) -> u64 {
        self.va_base
            .saturating_add((chunk_idx as u64).saturating_mul(self.chunk_bytes as u64))
    }
}

impl<D: VmmDriverOps, A: VmmAccountingHooks> Drop for VmmBackingCore<D, A> {
    fn drop(&mut self) {
        if self.gate.is_closed() {
            return;
        }
        if self.driver.is_terminal() {
            self.quarantine_without_driver_calls("drop_backend_terminal");
            return;
        }
        if self.driver.capture_window_open() {
            self.quarantine_without_driver_calls("drop_during_capture_window");
            return;
        }
        if std::thread::panicking() {
            self.quarantine_without_driver_calls("drop_during_panic_unwind");
            return;
        }
        // Best-effort defensive teardown when dropped without explicit `close()`.
        // Any incomplete close (e.g. active lease or fence drain failure) quarantines all
        // remaining live physical handles and closes the gate conservatively.
        if self.close().is_err() || !self.gate.is_closed() {
            self.quarantine_all_live("drop_close_incomplete");
            self.gate.mark_closed();
        }
    }
}

fn multi_layer_total_bytes<D: VmmDriverOps, A: VmmAccountingHooks>(
    layers: &[VmmBackingCore<D, A>],
    chunk_range: &Range<usize>,
) -> Result<u64, EngError> {
    let mut total_bytes = 0u64;
    for layer in layers {
        let layer_bytes = (chunk_range.len() as u64)
            .checked_mul(layer.chunk_bytes() as u64)
            .ok_or_else(|| EngError::MemoryPlan("multi-layer VMM byte overflow".to_owned()))?;
        total_bytes = total_bytes
            .checked_add(layer_bytes)
            .ok_or_else(|| EngError::MemoryPlan("multi-layer VMM byte overflow".to_owned()))?;
    }
    Ok(total_bytes)
}

/// Atomic multi-buffer (multi-layer) VMM growth transaction consuming pre-admitted slices from an
/// existing [`VmmCreditSubdivider`] — zero double reservation. Any failure at layer `l` rolls
/// back layers `0..l` atomically while leaving unspent slices inside `subdivider`.
pub(crate) fn map_multi_layer_atomic_pre_reserved<D: VmmDriverOps, A: VmmAccountingHooks>(
    layers: &mut [VmmBackingCore<D, A>],
    chunk_range: Range<usize>,
    tenant_epoch: u64,
    subdivider: &mut VmmCreditSubdivider<'_, A>,
    cancelled: &dyn Fn() -> bool,
) -> Result<(), EngError> {
    if layers.is_empty() || chunk_range.is_empty() {
        return Ok(());
    }
    if cancelled() {
        return Err(vmm_cancelled_error());
    }
    let total_bytes = multi_layer_total_bytes(layers, &chunk_range)?;
    if total_bytes > subdivider.remaining_bytes() {
        return Err(EngError::MemoryPlan(format!(
            "multi-layer VMM pre-reserved credit {} bytes is below required {} bytes",
            subdivider.remaining_bytes(),
            total_bytes
        )));
    }
    let mut mapped_layers: Vec<usize> = Vec::with_capacity(layers.len());
    for (layer_idx, layer) in layers.iter_mut().enumerate() {
        match layer.map_chunks_pre_reserved(
            chunk_range.clone(),
            tenant_epoch,
            subdivider,
            cancelled,
        ) {
            Ok(_) => mapped_layers.push(layer_idx),
            Err(err) => {
                // Roll back earlier layers atomically (never cancel rollback).
                let mut rollback_err: Option<EngError> = None;
                for prev in mapped_layers.into_iter().rev() {
                    if let Err(rb) = layers[prev].unmap_chunks(chunk_range.clone(), &|| false)
                        && rollback_err.is_none()
                    {
                        rollback_err = Some(rb);
                    }
                }
                return Err(rollback_err.unwrap_or(err));
            }
        }
    }
    Ok(())
}

/// Atomic multi-buffer (multi-layer) VMM growth transaction sharing ONE aggregate
/// [`VmmCreditSubdivider`] so physical bytes are reserved once and any failure at layer `l`
/// rolls back layers `0..l` atomically.
pub(crate) fn map_multi_layer_atomic<D: VmmDriverOps, A: VmmAccountingHooks>(
    layers: &mut [VmmBackingCore<D, A>],
    chunk_range: Range<usize>,
    tenant_epoch: u64,
    hooks: &A,
    cancelled: &dyn Fn() -> bool,
) -> Result<(), EngError> {
    if layers.is_empty() || chunk_range.is_empty() {
        return Ok(());
    }
    if cancelled() {
        return Err(vmm_cancelled_error());
    }
    let total_bytes = multi_layer_total_bytes(layers, &chunk_range)?;
    let mut subdivider = VmmCreditSubdivider::reserve_aggregate(hooks, total_bytes)?;
    let result = map_multi_layer_atomic_pre_reserved(
        layers,
        chunk_range,
        tenant_epoch,
        &mut subdivider,
        cancelled,
    );
    subdivider.finish();
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::{BTreeMap, VecDeque};
    use std::sync::atomic::AtomicBool;

    #[derive(Clone, Debug, PartialEq, Eq)]
    enum OpKind {
        ReserveVa,
        FreeVa,
        Create,
        Release,
        Map,
        SetAccessRw,
        SetAccessNone,
        Unmap,
        Zero,
        WaitFence,
    }

    #[derive(Default)]
    struct MockDriverState {
        next_va: u64,
        next_handle: u64,
        terminal: bool,
        capture_open: bool,
        faults: BTreeMap<usize, (OpKind, VmmDriverError)>,
        op_counts: BTreeMap<&'static str, usize>,
        live_handles: BTreeMap<u64, usize>,
        mapped_vas: BTreeMap<u64, (u64, bool)>,
        /// Simulated device byte contents per physical handle for cross-tenant sanitization check.
        handle_bytes: BTreeMap<u64, Vec<u8>>,
        recycled_dirty_byte: Option<u8>,
        drained_fences: Vec<u64>,
        /// Sequence of operations for strict ordering verification.
        log: Vec<(&'static str, u64)>,
        fault_queue: VecDeque<(OpKind, usize, VmmDriverError)>,
    }

    #[derive(Clone)]
    struct MockVmmDriver {
        device: i32,
        state: Arc<Mutex<MockDriverState>>,
    }

    impl MockVmmDriver {
        fn new() -> Self {
            let st = MockDriverState {
                next_va: 0x1000_0000,
                next_handle: 100,
                ..Default::default()
            };
            Self {
                device: 0,
                state: Arc::new(Mutex::new(st)),
            }
        }

        /// Injects a fault on the `nth` (1-based) invocation of `kind`.
        fn inject_fault_on(&self, kind: OpKind, nth: usize, err: VmmDriverError) {
            self.state
                .lock()
                .unwrap()
                .fault_queue
                .push_back((kind, nth, err));
        }

        fn set_terminal(&self, terminal: bool) {
            self.state.lock().unwrap().terminal = terminal;
        }

        fn set_capture_open(&self, open: bool) {
            self.state.lock().unwrap().capture_open = open;
        }

        fn set_recycled_dirty_byte(&self, byte: u8) {
            self.state.lock().unwrap().recycled_dirty_byte = Some(byte);
        }

        fn write_va_pattern(&self, va: u64, byte: u8) {
            let mut st = self.state.lock().unwrap();
            let (handle, rw) = st.mapped_vas.get(&va).copied().expect("va must be mapped");
            assert!(rw, "va must be mapped RW before write");
            if let Some(buf) = st.handle_bytes.get_mut(&handle) {
                buf.fill(byte);
            }
        }

        fn read_va_bytes(&self, va: u64) -> Vec<u8> {
            let st = self.state.lock().unwrap();
            let (handle, rw) = st.mapped_vas.get(&va).copied().expect("va must be mapped");
            assert!(rw, "va must be mapped RW before read");
            st.handle_bytes.get(&handle).cloned().unwrap_or_default()
        }

        fn count_op(&self, name: &'static str) -> usize {
            *self.state.lock().unwrap().op_counts.get(name).unwrap_or(&0)
        }

        fn live_handle_count(&self) -> usize {
            self.state.lock().unwrap().live_handles.len()
        }

        fn check_fault(
            st: &mut MockDriverState,
            kind: OpKind,
            name: &'static str,
        ) -> Result<(), VmmDriverError> {
            let count = {
                let entry = st.op_counts.entry(name).or_insert(0);
                *entry += 1;
                *entry
            };
            if let Some(pos) = st
                .fault_queue
                .iter()
                .position(|(k, nth, _)| *k == kind && *nth == count)
            {
                let (_, _, err) = st.fault_queue.remove(pos).unwrap();
                return Err(err);
            }
            Ok(())
        }
    }

    impl VmmDriverOps for MockVmmDriver {
        fn device_ordinal(&self) -> i32 {
            self.device
        }

        fn is_terminal(&self) -> bool {
            self.state.lock().unwrap().terminal
        }

        fn capture_window_open(&self) -> bool {
            self.state.lock().unwrap().capture_open
        }

        fn reserve_va(&self, bytes: usize, _alignment: usize) -> Result<u64, VmmDriverError> {
            let mut st = self.state.lock().unwrap();
            Self::check_fault(&mut st, OpKind::ReserveVa, "reserve_va")?;
            let va = st.next_va;
            st.next_va = st.next_va.saturating_add(bytes as u64 + 0x100_0000);
            st.log.push(("reserve_va", va));
            Ok(va)
        }

        fn free_va(&self, va: u64, _bytes: usize) -> Result<(), VmmDriverError> {
            let mut st = self.state.lock().unwrap();
            Self::check_fault(&mut st, OpKind::FreeVa, "free_va")?;
            st.log.push(("free_va", va));
            Ok(())
        }

        fn create_physical(&self, bytes: usize) -> Result<u64, VmmDriverError> {
            let mut st = self.state.lock().unwrap();
            Self::check_fault(&mut st, OpKind::Create, "create")?;
            let h = st.next_handle;
            st.next_handle += 1;
            st.live_handles.insert(h, bytes);
            let fill = st.recycled_dirty_byte.unwrap_or(0xA5);
            st.handle_bytes.insert(h, vec![fill; bytes.min(4096)]);
            st.log.push(("create", h));
            Ok(h)
        }

        fn release_physical(&self, handle: u64) -> Result<(), VmmDriverError> {
            let mut st = self.state.lock().unwrap();
            Self::check_fault(&mut st, OpKind::Release, "release")?;
            st.live_handles.remove(&handle);
            st.handle_bytes.remove(&handle);
            st.log.push(("release", handle));
            Ok(())
        }

        fn map_chunk(&self, va: u64, _bytes: usize, handle: u64) -> Result<(), VmmDriverError> {
            let mut st = self.state.lock().unwrap();
            Self::check_fault(&mut st, OpKind::Map, "map")?;
            st.mapped_vas.insert(va, (handle, false));
            st.log.push(("map", va));
            Ok(())
        }

        fn set_access_rw(&self, va: u64, _bytes: usize) -> Result<(), VmmDriverError> {
            let mut st = self.state.lock().unwrap();
            Self::check_fault(&mut st, OpKind::SetAccessRw, "set_access_rw")?;
            if let Some(entry) = st.mapped_vas.get_mut(&va) {
                entry.1 = true;
            }
            st.log.push(("set_access_rw", va));
            Ok(())
        }

        fn set_access_none(&self, va: u64, _bytes: usize) -> Result<(), VmmDriverError> {
            let mut st = self.state.lock().unwrap();
            Self::check_fault(&mut st, OpKind::SetAccessNone, "set_access_none")?;
            if let Some(entry) = st.mapped_vas.get_mut(&va) {
                entry.1 = false;
            }
            st.log.push(("set_access_none", va));
            Ok(())
        }

        fn unmap_chunk(&self, va: u64, _bytes: usize) -> Result<(), VmmDriverError> {
            let mut st = self.state.lock().unwrap();
            Self::check_fault(&mut st, OpKind::Unmap, "unmap")?;
            st.mapped_vas.remove(&va);
            st.log.push(("unmap", va));
            Ok(())
        }

        fn zero_and_fence(&self, va: u64, _bytes: usize) -> Result<(), VmmDriverError> {
            let mut st = self.state.lock().unwrap();
            Self::check_fault(&mut st, OpKind::Zero, "zero")?;
            if let Some((handle, rw)) = st.mapped_vas.get(&va).copied() {
                if !rw {
                    return Err(VmmDriverError::DeviceFailure {
                        status: 700,
                        message: "zero on non-RW mapping".to_owned(),
                    });
                }
                if let Some(buf) = st.handle_bytes.get_mut(&handle) {
                    buf.fill(0);
                }
            }
            st.log.push(("zero", va));
            Ok(())
        }

        fn wait_fence(&self, fence_id: u64) -> Result<(), VmmDriverError> {
            let mut st = self.state.lock().unwrap();
            Self::check_fault(&mut st, OpKind::WaitFence, "wait_fence")?;
            st.drained_fences.push(fence_id);
            st.log.push(("wait_fence", fence_id));
            Ok(())
        }
    }

    /// Strict finite-capacity accounting verifier matching `ResourceLedger` conservation rules.
    #[derive(Default)]
    struct VerifierHooksState {
        capacity_bytes: u64,
        outstanding_credits: u64,
        committed_physical: u64,
        quarantined_physical: u64,
        reserved_va: u64,
        logical_bytes: u64,
        reserve_calls: u64,
        next_id: u64,
        live_physical_ids: BTreeMap<u64, (u64, bool)>,
    }

    #[derive(Clone)]
    struct VerifierAccountingHooks {
        state: Arc<Mutex<VerifierHooksState>>,
    }

    impl VerifierAccountingHooks {
        fn with_capacity(capacity_bytes: u64) -> Self {
            Self {
                state: Arc::new(Mutex::new(VerifierHooksState {
                    capacity_bytes,
                    ..Default::default()
                })),
            }
        }

        fn snapshot(&self) -> (u64, u64, u64, u64, u64) {
            let st = self.state.lock().unwrap();
            (
                st.outstanding_credits,
                st.committed_physical,
                st.quarantined_physical,
                st.reserved_va,
                st.reserve_calls,
            )
        }
    }

    impl VmmAccountingHooks for VerifierAccountingHooks {
        fn reserve_physical(&self, bytes: u64) -> Result<VmmCreditToken, EngError> {
            let mut st = self.state.lock().unwrap();
            st.reserve_calls += 1;
            let used = st.committed_physical.saturating_add(st.outstanding_credits);
            if used.saturating_add(bytes) > st.capacity_bytes {
                return Err(EngError::MemoryPlan(format!(
                    "physical capacity exceeded: used={used} (quarantined={}) + req={bytes} > cap={}",
                    st.quarantined_physical, st.capacity_bytes
                )));
            }
            st.outstanding_credits = st.outstanding_credits.saturating_add(bytes);
            st.next_id += 1;
            Ok(VmmCreditToken {
                id: st.next_id,
                bytes,
            })
        }

        fn commit_allocated(&self, credit: VmmCreditToken) -> VmmPhysicalToken {
            let mut st = self.state.lock().unwrap();
            assert!(
                st.outstanding_credits >= credit.bytes,
                "commit_allocated exceeded outstanding_credits"
            );
            st.outstanding_credits -= credit.bytes;
            st.committed_physical = st.committed_physical.saturating_add(credit.bytes);
            st.next_id += 1;
            let id = st.next_id;
            st.live_physical_ids.insert(id, (credit.bytes, false));
            VmmPhysicalToken {
                id,
                bytes: credit.bytes,
            }
        }

        fn mark_quarantined(&self, physical: &VmmPhysicalToken, _reason: &'static str) {
            let mut st = self.state.lock().unwrap();
            if let Some((bytes, already_q)) = st.live_physical_ids.get_mut(&physical.id)
                && !*already_q
            {
                *already_q = true;
                let b = *bytes;
                st.quarantined_physical = st.quarantined_physical.saturating_add(b);
            }
        }

        fn release_physical(&self, physical: VmmPhysicalToken) {
            let mut st = self.state.lock().unwrap();
            let (bytes, was_q) = st
                .live_physical_ids
                .remove(&physical.id)
                .expect("release_physical on unknown or already-released physical token");
            assert_eq!(bytes, physical.bytes);
            st.committed_physical = st.committed_physical.saturating_sub(bytes);
            if was_q {
                st.quarantined_physical = st.quarantined_physical.saturating_sub(bytes);
            }
        }

        fn cancel_credit(&self, credit: VmmCreditToken) {
            let mut st = self.state.lock().unwrap();
            assert!(
                st.outstanding_credits >= credit.bytes,
                "cancel_credit underflow"
            );
            st.outstanding_credits -= credit.bytes;
        }

        fn on_va_reserved(&self, va_bytes: u64, logical_bytes: u64) {
            let mut st = self.state.lock().unwrap();
            st.reserved_va = st.reserved_va.saturating_add(va_bytes);
            st.logical_bytes = st.logical_bytes.saturating_add(logical_bytes);
        }

        fn on_va_released(&self, va_bytes: u64, logical_bytes: u64) {
            let mut st = self.state.lock().unwrap();
            st.reserved_va = st.reserved_va.saturating_sub(va_bytes);
            st.logical_bytes = st.logical_bytes.saturating_sub(logical_bytes);
        }
    }

    fn discrete_caps(min_g: usize, rec_g: usize) -> VmmDeviceCapabilities {
        let dev = DeviceRef {
            name: Some("Discrete Test GPU".to_owned()),
            uuid: None,
            compute_capability: Some("8.6".to_owned()),
            sm_count: Some(82),
            vram_total_bytes: None,
            driver: None,
            cuda_runtime: None,
            unified_addressing: Some(true),
            managed_memory: Some(true),
            integrated: Some(false),
            pcie_link: None,
        };
        VmmDeviceCapabilities::evaluate(
            0,
            &dev,
            false,
            VmmProbeSnapshot {
                supported: true,
                min_granularity: min_g,
                recommended_granularity: rec_g,
                refusal_hint: None,
            },
        )
    }

    #[test]
    fn tri_state_vmm_switch_is_default_off_and_fails_closed() {
        assert_eq!(
            VmmSwitchConfig::resolve(None).unwrap(),
            VmmSwitchConfig {
                enabled: false,
                explicit_override: None,
            }
        );
        assert_eq!(
            VmmSwitchConfig::resolve(Some("auto")).unwrap(),
            VmmSwitchConfig {
                enabled: false,
                explicit_override: None,
            }
        );
        assert_eq!(
            VmmSwitchConfig::resolve(Some("0")).unwrap(),
            VmmSwitchConfig {
                enabled: false,
                explicit_override: Some(false),
            }
        );
        assert_eq!(
            VmmSwitchConfig::resolve(Some("1")).unwrap(),
            VmmSwitchConfig {
                enabled: true,
                explicit_override: Some(true),
            }
        );
        assert!(matches!(
            VmmSwitchConfig::resolve(Some("maybe")),
            Err(EngError::BadRequest(_))
        ));
    }

    #[test]
    fn capability_evaluation_refuses_integrated_invalid_granularity_and_driverless() {
        let dev = unknown_device_ref();
        // Scoped discrete boundary: integrated/unified memory falls back cleanly.
        let integrated = VmmDeviceCapabilities::evaluate(
            0,
            &dev,
            true,
            VmmProbeSnapshot {
                supported: true,
                min_granularity: 2 << 20,
                recommended_granularity: 2 << 20,
                refusal_hint: None,
            },
        );
        assert!(!integrated.supported);
        assert_eq!(
            integrated.refusal,
            Some(VmmRefusalReason::IntegratedUnifiedMemory)
        );
        assert_eq!(
            decide_vmm_or_conventional(
                VmmSwitchConfig::resolve(Some("1")).unwrap(),
                &integrated,
                4 << 20,
                None,
            ),
            VmmFallbackDecision::UseConventional {
                reason: VmmFallbackReason::CapabilityRefused(
                    VmmRefusalReason::IntegratedUnifiedMemory
                ),
            }
        );

        // Non-power-of-two granularity refused (never hardcode 2 MiB).
        let bad_gran = VmmDeviceCapabilities::evaluate(
            0,
            &dev,
            false,
            VmmProbeSnapshot {
                supported: true,
                min_granularity: 3 << 20,
                recommended_granularity: 3 << 20,
                refusal_hint: None,
            },
        );
        assert!(!bad_gran.supported);
        assert_eq!(bad_gran.refusal, Some(VmmRefusalReason::InvalidGranularity));

        // Driverless container refusal falls back to conventional backing.
        let driverless = VmmDeviceCapabilities::evaluate(
            0,
            &dev,
            false,
            VmmProbeSnapshot {
                supported: false,
                min_granularity: 0,
                recommended_granularity: 0,
                refusal_hint: Some(VmmRefusalReason::DriverUnavailable),
            },
        );
        assert_eq!(
            decide_vmm_or_conventional(
                VmmSwitchConfig::resolve(Some("1")).unwrap(),
                &driverless,
                4 << 20,
                None,
            ),
            VmmFallbackDecision::UseConventional {
                reason: VmmFallbackReason::CapabilityRefused(VmmRefusalReason::DriverUnavailable),
            }
        );

        // Runtime non-2MiB granularity (e.g. 64 KiB min / 256 KiB rec) works cleanly.
        let fine = discrete_caps(64 << 10, 256 << 10);
        assert!(fine.supported);
        assert_eq!(
            decide_vmm_or_conventional(
                VmmSwitchConfig::resolve(Some("1")).unwrap(),
                &fine,
                300 << 10,
                None,
            ),
            VmmFallbackDecision::UseVmm {
                chunk_bytes: 256 << 10,
                reserved_va_bytes: 512 << 10,
            }
        );
    }

    #[test]
    fn fault_1_created_but_unmapped_physical_handle_stays_committed_until_released() {
        let g = 2 << 20;
        let caps = discrete_caps(g, g);
        let driver = MockVmmDriver::new();
        let hooks = VerifierAccountingHooks::with_capacity((4 * g) as u64);
        let mut buf = VmmBackingCore::reserve(driver.clone(), hooks.clone(), &caps, 4 * g, None)
            .expect("reserve");

        // Chunk 0 succeeds; chunk 1 succeeds cuMemCreate then fails cuMemMap -> rollback releases
        // both handles cleanly.
        driver.inject_fault_on(
            OpKind::Map,
            2,
            VmmDriverError::DeviceFailure {
                status: 1,
                message: "injected map failure".to_owned(),
            },
        );
        let err = buf.map_chunks(0..2, 1, &|| false).unwrap_err();
        assert!(matches!(err, EngError::Backend { .. }));
        assert!(!buf.is_poisoned());
        assert_eq!(driver.live_handle_count(), 0);
        let (credits, committed, quarantined, _, _) = hooks.snapshot();
        assert_eq!((credits, committed, quarantined), (0, 0, 0));

        // Now inject map failure AND release failure on that created-but-unmapped handle:
        // handle MUST remain conservatively committed and quarantined!
        driver.inject_fault_on(
            OpKind::Map,
            3,
            VmmDriverError::DeviceFailure {
                status: 1,
                message: "map fail 2".to_owned(),
            },
        );
        driver.inject_fault_on(
            OpKind::Release,
            3,
            VmmDriverError::DeviceFailure {
                status: 999,
                message: "release fail on unmapped handle".to_owned(),
            },
        );
        let _ = buf.map_chunks(0..1, 1, &|| false).unwrap_err();
        assert!(buf.is_poisoned());
        assert_eq!(buf.chunk_state(0), Some(VmmChunkState::Quarantined));
        let acct = buf.accounting();
        assert_eq!(acct.committed_physical_bytes, g as u64);
        assert_eq!(acct.quarantined_bytes, g as u64);
        assert_eq!(acct.mapped_physical_bytes, 0);
        assert_eq!(acct.reclaimable_bytes, 0);
        let (credits, committed, quarantined, _, _) = hooks.snapshot();
        assert_eq!((credits, committed, quarantined), (0, g as u64, g as u64));

        // B1 regression: dropping or closing the poisoned buffer MUST NOT retry `cuMemRelease`
        // or wipe quarantined physical commitments!
        let releases_before_drop = driver.count_op("release");
        drop(buf);
        assert_eq!(driver.count_op("release"), releases_before_drop);
        let (credits, committed, quarantined, _, _) = hooks.snapshot();
        assert_eq!((credits, committed, quarantined), (0, g as u64, g as u64));
    }

    #[test]
    fn fault_2_and_3_failed_release_quarantines_and_refuses_conflicting_admission() {
        let g = 2 << 20;
        let caps = discrete_caps(g, g);
        let driver = MockVmmDriver::new();
        // Exact capacity for 2 chunks only.
        let hooks = VerifierAccountingHooks::with_capacity((2 * g) as u64);
        let mut buf = VmmBackingCore::reserve(driver.clone(), hooks.clone(), &caps, 2 * g, None)
            .expect("reserve");
        buf.map_chunks(0..2, 1, &|| false).expect("map 0..2");

        // Fail cuMemRelease on chunk 1 during Phase B unmap.
        driver.inject_fault_on(
            OpKind::Release,
            2,
            VmmDriverError::DeviceFailure {
                status: 700,
                message: "injected release fail".to_owned(),
            },
        );
        let err = buf.unmap_chunks(0..2, &|| false).unwrap_err();
        assert!(matches!(err, EngError::Backend { .. }));
        assert!(buf.is_poisoned());
        assert_eq!(buf.chunk_state(0), Some(VmmChunkState::Unallocated));
        assert_eq!(buf.chunk_state(1), Some(VmmChunkState::Quarantined));

        // Chunk 0 was confirmed released; chunk 1 stays conservatively committed & quarantined.
        let acct = buf.accounting();
        assert_eq!(acct.committed_physical_bytes, g as u64);
        assert_eq!(acct.quarantined_bytes, g as u64);
        assert_eq!(acct.reclaimable_bytes, 0);
        let (credits, committed, quarantined, _, _) = hooks.snapshot();
        assert_eq!((credits, committed, quarantined), (0, g as u64, g as u64));

        // Conflicting admission requesting the full 2*g MUST be refused because 1*g is quarantined!
        let conflict = hooks.reserve_physical((2 * g) as u64);
        assert!(matches!(conflict, Err(EngError::MemoryPlan(_))));
        // Only the confirmed-free 1*g remains admittable.
        let ok_tok = hooks.reserve_physical(g as u64).expect("1 chunk free");
        hooks.cancel_credit(ok_tok);

        // B1 regression: closing/dropping `buf` MUST retain quarantined commitment and refuse
        // conflicting admission without retrying `cuMemRelease`.
        let releases_before_drop = driver.count_op("release");
        drop(buf);
        assert_eq!(driver.count_op("release"), releases_before_drop);
        assert_eq!(hooks.snapshot().1, g as u64);
        assert_eq!(hooks.snapshot().2, g as u64);
        assert!(matches!(
            hooks.reserve_physical((2 * g) as u64),
            Err(EngError::MemoryPlan(_))
        ));
    }

    #[test]
    fn physical_recovery_waits_for_all_mappings_and_all_external_references() {
        let g = 2 << 20;
        let caps = discrete_caps(g, g);
        let driver = MockVmmDriver::new();
        let hooks = VerifierAccountingHooks::with_capacity((2 * g) as u64);
        let mut buf = VmmBackingCore::reserve(driver.clone(), hooks.clone(), &caps, g, None)
            .expect("reserve");
        buf.map_chunks(0..1, 1, &|| false).expect("map");
        buf.acquire_external_handle_ref(0).expect("ref 1");
        buf.acquire_external_handle_ref(0).expect("ref 2");

        // Unmapping clears the VA mapping, but 2 external refs remain -> MUST stay committed!
        buf.unmap_chunks(0..1, &|| false).expect("unmap");
        assert_eq!(buf.chunk_state(0), Some(VmmChunkState::AllocatedUnmapped));
        assert_eq!(driver.count_op("release"), 0);
        assert_eq!(buf.accounting().committed_physical_bytes, g as u64);
        assert_eq!(hooks.snapshot().1, g as u64);

        // Releasing ONE reference is still insufficient!
        buf.release_external_handle_ref(0).expect("drop ref 1");
        assert_eq!(driver.count_op("release"), 0);
        assert_eq!(buf.accounting().committed_physical_bytes, g as u64);
        assert_eq!(hooks.snapshot().1, g as u64);

        // Releasing the FINAL reference executes cuMemRelease and credits recovery.
        buf.release_external_handle_ref(0).expect("drop ref 2");
        assert_eq!(driver.count_op("release"), 1);
        assert_eq!(buf.chunk_state(0), Some(VmmChunkState::Unallocated));
        assert_eq!(buf.accounting().committed_physical_bytes, 0);
        assert_eq!(hooks.snapshot().1, 0);
    }

    #[test]
    fn fault_4_failed_unmap_and_failed_rollback_retains_physical_commitments() {
        let g = 2 << 20;
        let caps = discrete_caps(g, g);
        let driver = MockVmmDriver::new();
        let hooks = VerifierAccountingHooks::with_capacity((2 * g) as u64);
        let mut buf = VmmBackingCore::reserve(driver.clone(), hooks.clone(), &caps, 2 * g, None)
            .expect("reserve");
        buf.map_chunks(0..2, 1, &|| false).expect("map");

        // Chunk 0 unmaps cleanly into UnmappingReversible; chunk 1 fails unmap; then rollback
        // cuMemMap of chunk 0 ALSO fails -> chunk 0 quarantined fail-closed, commitments retained!
        driver.inject_fault_on(
            OpKind::Unmap,
            2,
            VmmDriverError::DeviceFailure {
                status: 400,
                message: "unmap fail chunk 1".to_owned(),
            },
        );
        driver.inject_fault_on(
            OpKind::Map,
            3,
            VmmDriverError::DeviceFailure {
                status: 400,
                message: "rollback remap fail chunk 0".to_owned(),
            },
        );
        let err = buf.unmap_chunks(0..2, &|| false).unwrap_err();
        assert!(matches!(err, EngError::Backend { .. }));
        assert!(buf.is_poisoned());
        assert_eq!(buf.chunk_state(0), Some(VmmChunkState::Quarantined));
        assert_eq!(buf.chunk_state(1), Some(VmmChunkState::Published));
        // Both physical handles are still committed; zero physical credits returned!
        assert_eq!(buf.accounting().committed_physical_bytes, (2 * g) as u64);
        assert_eq!(buf.accounting().quarantined_bytes, g as u64);
        assert_eq!(hooks.snapshot().1, (2 * g) as u64);
        assert_eq!(hooks.snapshot().2, g as u64);

        // B1 regression: dropping the buffer releases clean Published chunk 1, but NEVER retries
        // quarantined chunk 0 and NEVER frees VA while quarantined handles exist!
        let frees_before_drop = driver.count_op("free_va");
        drop(buf);
        assert_eq!(driver.count_op("free_va"), frees_before_drop);
        assert_eq!(hooks.snapshot().1, g as u64);
        assert_eq!(hooks.snapshot().2, g as u64);
    }

    #[test]
    fn fault_5_and_6_exclude_before_drain_async_fences_and_stale_graph_rejection() {
        let g = 2 << 20;
        let caps = discrete_caps(g, g);
        let driver = MockVmmDriver::new();
        let hooks = VerifierAccountingHooks::with_capacity((2 * g) as u64);
        let mut buf = VmmBackingCore::reserve(driver.clone(), hooks.clone(), &caps, 2 * g, None)
            .expect("reserve");
        let gen1 = buf.map_chunks(0..2, 1, &|| false).expect("map");
        let graph_binding = buf.graph_binding().expect("graph binding");
        assert_eq!(graph_binding.backing_generation, gen1);

        // Reader 1 holds an active backing lease.
        let lease1 = buf.acquire_lease(0..g, gen1).expect("lease 1");
        assert_eq!(buf.lease_gate().active_leases(), 1);
        // Reclaimable MUST be 0 while an active lease exists!
        assert_eq!(buf.accounting().reclaimable_bytes, 0);

        // Step 1 of exclude-before-drain: exclude new readers BEFORE draining lease 1.
        let excl = buf.lease_gate().begin_exclusion().expect("begin exclude");
        assert!(buf.lease_gate().is_mutating());
        let gen2 = excl.new_generation();
        assert!(gen2 > gen1);

        // Concurrent reader admission during mutation is IMMEDIATELY excluded for BOTH old and new gen.
        assert!(buf.acquire_lease(0..g, gen1).is_err());
        assert!(buf.acquire_lease(0..g, gen2).is_err());
        // Trying to mutate while lease 1 is still active is refused.
        assert!(excl.verify_drained_and_wait_fences(&driver).is_err());

        // Reader 1 attaches an async completion fence and drops its lease.
        lease1.attach_async_fence(42);
        drop(lease1);
        assert_eq!(buf.lease_gate().active_leases(), 0);
        assert_eq!(buf.lease_gate().pending_fence_count(), 1);

        // Drain waits on fence 42 before allowing mutation.
        let drained = excl
            .verify_drained_and_wait_fences(&driver)
            .expect("drain fence 42");
        assert_eq!(drained, 1);
        drop(excl);

        // Unmap chunk 1 -> advances generation again.
        let gen3 = buf.unmap_chunks(1..2, &|| false).expect("unmap chunk 1");
        assert!(gen3 > gen2);

        // Stale graph binding from gen1 is rejected cleanly before replay (zero illegal-address fault).
        assert!(buf.acquire_graph_replay_lease(graph_binding, 0..g).is_err());
        // Fresh binding on still-published chunk 0 succeeds; unmapped chunk 1 fails cleanly.
        let fresh_binding = buf.graph_binding().expect("fresh binding");
        let replay_lease = buf
            .acquire_graph_replay_lease(fresh_binding, 0..g)
            .expect("fresh replay lease on chunk 0");
        drop(replay_lease);
        assert!(
            buf.acquire_graph_replay_lease(fresh_binding, g..(2 * g))
                .is_err()
        );
    }

    #[test]
    fn fault_7_and_8_aggregate_subdivision_no_double_reserve_and_multi_layer_rollback() {
        let g = 2 << 20;
        let caps = discrete_caps(g, g);
        let driver = MockVmmDriver::new();
        // Exact capacity for 3 layers * 1 chunk = 3 * g (double reservation would fail!).
        let hooks = VerifierAccountingHooks::with_capacity((3 * g) as u64);
        let mut layers: Vec<_> = (0..3)
            .map(|_| {
                VmmBackingCore::reserve(driver.clone(), hooks.clone(), &caps, 2 * g, None)
                    .expect("reserve layer")
            })
            .collect();

        // Succeeds with EXACTLY ONE reserve_physical call across all 3 layers!
        map_multi_layer_atomic(&mut layers, 0..1, 1, &hooks, &|| false).expect("atomic 3-layer");
        let (credits, committed, quarantined, _, reserve_calls) = hooks.snapshot();
        assert_eq!(reserve_calls, 1, "must reserve aggregate credit once");
        assert_eq!((credits, committed, quarantined), (0, (3 * g) as u64, 0));

        // Now expand capacity to 6*g and inject OOM on layer 2 (3rd create of next wave = 6th total).
        hooks.state.lock().unwrap().capacity_bytes = (6 * g) as u64;
        driver.inject_fault_on(
            OpKind::Create,
            6,
            VmmDriverError::OutOfMemory {
                message: "simulated OOM at layer 2".to_owned(),
            },
        );
        let err = map_multi_layer_atomic(&mut layers, 1..2, 1, &hooks, &|| false).unwrap_err();
        assert!(matches!(err, EngError::MemoryPlan(_)));
        // Layers 0 and 1 MUST have rolled back chunk 1 atomically!
        for (l, layer) in layers.iter().enumerate() {
            assert_eq!(layer.chunk_state(0), Some(VmmChunkState::Published), "L{l}");
            assert_eq!(
                layer.chunk_state(1),
                Some(VmmChunkState::Unallocated),
                "L{l} chunk 1 must be rolled back"
            );
        }
        let (credits, committed, quarantined, _, _) = hooks.snapshot();
        assert_eq!((credits, committed, quarantined), (0, (3 * g) as u64, 0));
    }

    #[test]
    fn fault_9_cancellation_pre_reserve_and_mid_phase_a_leaves_zero_leaks() {
        let g = 2 << 20;
        let caps = discrete_caps(g, g);
        let driver = MockVmmDriver::new();
        let hooks = VerifierAccountingHooks::with_capacity((4 * g) as u64);
        let mut buf = VmmBackingCore::reserve(driver.clone(), hooks.clone(), &caps, 2 * g, None)
            .expect("reserve");

        // Pre-reserve cancellation makes zero reserve or driver calls.
        let pre_err = buf.map_chunks(0..2, 1, &|| true).unwrap_err();
        assert!(is_vmm_cancelled(&pre_err));
        assert_eq!(hooks.snapshot().4, 0);
        assert_eq!(driver.count_op("create"), 0);

        buf.map_chunks(0..2, 1, &|| false).expect("map 0..2");
        // Mid-Phase-A cancellation after chunk 0 unmaps rolls chunk 0 cleanly back to Published!
        let calls = AtomicU64::new(0);
        let cancel_mid_phase_a = || calls.fetch_add(1, Ordering::Relaxed) >= 2;
        let mid_err = buf.unmap_chunks(0..2, &cancel_mid_phase_a).unwrap_err();
        assert!(is_vmm_cancelled(&mid_err));
        assert!(!buf.is_poisoned());
        assert_eq!(buf.chunk_state(0), Some(VmmChunkState::Published));
        assert_eq!(buf.chunk_state(1), Some(VmmChunkState::Published));
        assert_eq!(buf.accounting().committed_physical_bytes, (2 * g) as u64);
        assert_eq!(hooks.snapshot().1, (2 * g) as u64);
    }

    #[test]
    fn fault_10_cross_tenant_sanitization_zeroes_recycled_physical_pages() {
        let g = 2 << 20;
        let caps = discrete_caps(g, g);
        let driver = MockVmmDriver::new();
        driver.set_recycled_dirty_byte(0xA5);
        let hooks = VerifierAccountingHooks::with_capacity((2 * g) as u64);
        let mut buf = VmmBackingCore::reserve(driver.clone(), hooks.clone(), &caps, g, None)
            .expect("reserve");

        // Tenant A maps chunk 0 -> sanitized to 0x00, then Tenant A writes 0xA5.
        let gen_a = buf.map_chunks(0..1, 10, &|| false).expect("map tenant A");
        assert!(driver.read_va_bytes(buf.va_base()).iter().all(|&b| b == 0));
        let lease_a = buf.acquire_lease(0..g, gen_a).expect("lease A");
        driver.write_va_pattern(lease_a.va(), 0xA5);
        assert!(
            driver
                .read_va_bytes(lease_a.va())
                .iter()
                .all(|&b| b == 0xA5)
        );
        drop(lease_a);

        // Tenant A unmaps and releases; Tenant B maps recycled dirty physical page -> MUST read 0x00!
        buf.unmap_chunks(0..1, &|| false).expect("unmap tenant A");
        let gen_b = buf.map_chunks(0..1, 20, &|| false).expect("map tenant B");
        let lease_b = buf.acquire_lease(0..g, gen_b).expect("lease B");
        assert!(
            driver.read_va_bytes(lease_b.va()).iter().all(|&b| b == 0),
            "Tenant B must observe byte-for-byte zeroed memory"
        );
        assert_eq!(buf.sanitize_ops(), 2);
        drop(lease_b);
    }

    #[test]
    fn fault_11_reclaimable_never_conflated_with_backed_minus_occupied() {
        let g = 2 << 20;
        let caps = discrete_caps(g, g);
        let driver = MockVmmDriver::new();
        let hooks = VerifierAccountingHooks::with_capacity((4 * g) as u64);
        let mut buf = VmmBackingCore::reserve(driver.clone(), hooks.clone(), &caps, 2 * g, None)
            .expect("reserve");
        buf.map_chunks(0..2, 1, &|| false).expect("map 0..2");

        // Partially occupied chunk 0 (`1 KiB` out of `2 MiB`) MUST NOT report `2 MiB - 1 KiB`
        // reclaimable! Only whole unoccupied, unpinned, unleased chunk 1 is reclaimable.
        buf.set_chunk_occupied_bytes(0, 1024).expect("set occ");
        let acct = buf.accounting();
        assert_eq!(acct.committed_physical_bytes, (2 * g) as u64);
        assert_eq!(acct.occupied_bytes, 1024);
        assert_eq!(acct.reclaimable_bytes, g as u64);

        // Pinning chunk 1 reduces reclaimable_bytes to 0.
        buf.pin_chunk(1).expect("pin chunk 1");
        assert_eq!(buf.accounting().reclaimable_bytes, 0);
        assert!(buf.unmap_chunks(1..2, &|| false).is_err());
        buf.unpin_chunk(1).expect("unpin chunk 1");
        assert_eq!(buf.accounting().reclaimable_bytes, g as u64);
    }

    #[test]
    fn fault_12_capture_window_and_terminal_teardown_containment() {
        let g = 2 << 20;
        let caps = discrete_caps(g, g);
        let driver = MockVmmDriver::new();
        let hooks = VerifierAccountingHooks::with_capacity((2 * g) as u64);
        let mut buf = VmmBackingCore::reserve(driver.clone(), hooks.clone(), &caps, g, None)
            .expect("reserve");
        buf.map_chunks(0..1, 1, &|| false).expect("map");

        // Inside capture window, structural VMM operations are refused cleanly.
        driver.set_capture_open(true);
        assert!(matches!(
            buf.unmap_chunks(0..1, &|| false),
            Err(EngError::BadRequest(_))
        ));
        assert!(matches!(buf.close(), Err(EngError::BadRequest(_))));
        driver.set_capture_open(false);

        // After terminal latch, close/drop makes ZERO driver calls and retains conservative
        // quarantined accounting.
        let unmaps_before = driver.count_op("unmap");
        let releases_before = driver.count_op("release");
        let frees_before = driver.count_op("free_va");
        driver.set_terminal(true);
        buf.close().expect("terminal close contains without panic");
        assert_eq!(driver.count_op("unmap"), unmaps_before);
        assert_eq!(driver.count_op("release"), releases_before);
        assert_eq!(driver.count_op("free_va"), frees_before);
        assert!(buf.is_closed());
        assert!(buf.is_poisoned());
        assert_eq!(buf.accounting().committed_physical_bytes, g as u64);
        assert_eq!(buf.accounting().quarantined_bytes, g as u64);
        assert_eq!(hooks.snapshot().1, g as u64);
        assert_eq!(hooks.snapshot().2, g as u64);
    }

    #[test]
    fn fault_13_sanitization_failure_rolls_back_cleanly_without_publishing() {
        let g = 2 << 20;
        let caps = discrete_caps(g, g);
        let driver = MockVmmDriver::new();
        let hooks = VerifierAccountingHooks::with_capacity((2 * g) as u64);
        let mut buf = VmmBackingCore::reserve(driver.clone(), hooks.clone(), &caps, g, None)
            .expect("reserve");

        driver.inject_fault_on(
            OpKind::Zero,
            1,
            VmmDriverError::DeviceFailure {
                status: 700,
                message: "sanitize memset failed".to_owned(),
            },
        );
        let err = buf.map_chunks(0..1, 1, &|| false).unwrap_err();
        assert!(matches!(err, EngError::Backend { .. }));
        assert_eq!(buf.chunk_state(0), Some(VmmChunkState::Unallocated));
        assert_eq!(driver.live_handle_count(), 0);
        assert_eq!(hooks.snapshot().1, 0);
        // Concurrent readers never see unsanitized chunk 0.
        assert!(buf.acquire_lease(0..g, buf.backing_generation()).is_err());
    }

    #[test]
    fn fault_14_multithreaded_exclude_before_drain_rejects_concurrent_readers() {
        let g = 2 << 20;
        let caps = discrete_caps(g, g);
        let driver = MockVmmDriver::new();
        let hooks = VerifierAccountingHooks::with_capacity((2 * g) as u64);
        let mut buf = VmmBackingCore::reserve(driver.clone(), hooks.clone(), &caps, g, None)
            .expect("reserve");
        let gen1 = buf.map_chunks(0..1, 1, &|| false).expect("map");
        let gate = buf.lease_gate().clone();
        let va = buf.va_base();
        let excl = gate.begin_exclusion().expect("exclude");
        let gen2 = excl.new_generation();
        let observed_rejection = Arc::new(AtomicBool::new(false));
        let flag = Arc::clone(&observed_rejection);
        let handle = std::thread::spawn(move || {
            let r1 = gate.try_acquire_lease(va, 0..g, gen1, true);
            let r2 = gate.try_acquire_lease(va, 0..g, gen2, true);
            if r1.is_err() && r2.is_err() {
                flag.store(true, Ordering::Release);
            }
        });
        handle.join().unwrap();
        assert!(observed_rejection.load(Ordering::Acquire));
        drop(excl);
    }

    #[test]
    fn fault_15_drop_during_active_lease_capture_or_drain_failure_quarantines_conservatively() {
        let g = 2 << 20;
        let caps = discrete_caps(g, g);

        // Case A: Drop while an active lease is still held -> close() refuses, Drop quarantines
        // live handles and closes gate with zero unsafe unmaps/releases!
        let driver_a = MockVmmDriver::new();
        let hooks_a = VerifierAccountingHooks::with_capacity((2 * g) as u64);
        let mut buf_a = VmmBackingCore::reserve(driver_a.clone(), hooks_a.clone(), &caps, g, None)
            .expect("reserve A");
        let gen_a = buf_a.map_chunks(0..1, 1, &|| false).expect("map A");
        let gate_a = buf_a.lease_gate().clone();
        let lease_a = buf_a.acquire_lease(0..g, gen_a).expect("lease A");
        drop(buf_a);
        assert!(gate_a.is_closed());
        assert!(gate_a.is_poisoned());
        assert_eq!(driver_a.count_op("unmap"), 0);
        assert_eq!(driver_a.count_op("release"), 0);
        assert_eq!(hooks_a.snapshot().1, g as u64);
        assert_eq!(hooks_a.snapshot().2, g as u64);
        drop(lease_a);

        // Case B: Drop during open capture window -> zero driver calls, quarantined & closed!
        let driver_b = MockVmmDriver::new();
        let hooks_b = VerifierAccountingHooks::with_capacity((2 * g) as u64);
        let mut buf_b = VmmBackingCore::reserve(driver_b.clone(), hooks_b.clone(), &caps, g, None)
            .expect("reserve B");
        buf_b.map_chunks(0..1, 1, &|| false).expect("map B");
        let gate_b = buf_b.lease_gate().clone();
        driver_b.set_capture_open(true);
        drop(buf_b);
        assert!(gate_b.is_closed());
        assert!(gate_b.is_poisoned());
        assert_eq!(driver_b.count_op("unmap"), 0);
        assert_eq!(driver_b.count_op("release"), 0);
        assert_eq!(hooks_b.snapshot().1, g as u64);
        assert_eq!(hooks_b.snapshot().2, g as u64);

        // Case C: Drop when pending fence wait fails -> quarantined & closed!
        let driver_c = MockVmmDriver::new();
        let hooks_c = VerifierAccountingHooks::with_capacity((2 * g) as u64);
        let mut buf_c = VmmBackingCore::reserve(driver_c.clone(), hooks_c.clone(), &caps, g, None)
            .expect("reserve C");
        let gen_c = buf_c.map_chunks(0..1, 1, &|| false).expect("map C");
        let gate_c = buf_c.lease_gate().clone();
        let lease_c = buf_c.acquire_lease(0..g, gen_c).expect("lease C");
        lease_c.attach_async_fence(77);
        drop(lease_c);
        driver_c.inject_fault_on(
            OpKind::WaitFence,
            1,
            VmmDriverError::DeviceFailure {
                status: 700,
                message: "fence wait failed during drop".to_owned(),
            },
        );
        drop(buf_c);
        assert!(gate_c.is_closed());
        assert!(gate_c.is_poisoned());
        assert_eq!(driver_c.count_op("unmap"), 0);
        assert_eq!(hooks_c.snapshot().1, g as u64);
        assert_eq!(hooks_c.snapshot().2, g as u64);
    }

    #[test]
    fn fault_16_lease_gate_identity_and_capture_refusal_on_external_ref_release() {
        let g = 2 << 20;
        let caps = discrete_caps(g, g);
        let driver = MockVmmDriver::new();
        let hooks = VerifierAccountingHooks::with_capacity((4 * g) as u64);
        let mut buf_a = VmmBackingCore::reserve(driver.clone(), hooks.clone(), &caps, g, None)
            .expect("reserve A");
        let mut buf_b = VmmBackingCore::reserve(driver.clone(), hooks.clone(), &caps, g, None)
            .expect("reserve B");
        let gen_a = buf_a.map_chunks(0..1, 1, &|| false).expect("map A");
        let _gen_b = buf_b.map_chunks(0..1, 1, &|| false).expect("map B");
        let lease_a = buf_a.acquire_lease(0..g, gen_a).expect("lease A");
        assert!(lease_a.is_active());
        assert!(lease_a.belongs_to(buf_a.lease_gate()));
        assert!(!lease_a.belongs_to(buf_b.lease_gate()));
        drop(lease_a);

        // Final external-handle release must refuse cleanly inside a capture window without
        // decrementing external_ref_count or calling cuMemRelease.
        buf_a.acquire_external_handle_ref(0).expect("ref");
        buf_a.unmap_chunks(0..1, &|| false).expect("unmap A");
        driver.set_capture_open(true);
        assert!(matches!(
            buf_a.release_external_handle_ref(0),
            Err(EngError::BadRequest(_))
        ));
        assert_eq!(driver.count_op("release"), 0);
        assert_eq!(buf_a.chunk_record(0).unwrap().external_ref_count, 1);
        driver.set_capture_open(false);
        buf_a
            .release_external_handle_ref(0)
            .expect("release after capture closes");
        assert_eq!(driver.count_op("release"), 1);
    }

    #[test]
    fn fault_17_pre_reserved_multi_layer_subdivider_zero_double_reservation_and_rollback() {
        let g = 2 << 20;
        let caps = discrete_caps(g, g);
        let driver = MockVmmDriver::new();
        let hooks = VerifierAccountingHooks::with_capacity((8 * g) as u64);
        let mut layers = vec![
            VmmBackingCore::reserve(driver.clone(), hooks.clone(), &caps, 2 * g, None)
                .expect("layer 0"),
            VmmBackingCore::reserve(driver.clone(), hooks.clone(), &caps, 2 * g, None)
                .expect("layer 1"),
            VmmBackingCore::reserve(driver.clone(), hooks.clone(), &caps, 2 * g, None)
                .expect("layer 2"),
        ];

        // Insufficient pre-reserved aggregate credit fails BEFORE touching any layer.
        let small_tok = hooks.reserve_physical((5 * g) as u64).expect("reserve 5g");
        {
            let mut small_sub = VmmCreditSubdivider::from_pre_reserved(&hooks, small_tok);
            let err =
                map_multi_layer_atomic_pre_reserved(&mut layers, 0..2, 1, &mut small_sub, &|| {
                    false
                })
                .unwrap_err();
            assert!(matches!(err, EngError::MemoryPlan(_)));
        }
        assert_eq!(
            hooks.snapshot().0,
            0,
            "Drop returned 5g pre-reserved credit"
        );

        // Pre-reserve exact 6g once via outer credit -> inject OOM on 6th create -> full rollback.
        driver.inject_fault_on(
            OpKind::Create,
            6,
            VmmDriverError::OutOfMemory {
                message: "layer 2 chunk 1 OOM".to_owned(),
            },
        );
        let tok = hooks.reserve_physical((6 * g) as u64).expect("reserve 6g");
        let calls_before = hooks.snapshot().4;
        {
            let mut sub = VmmCreditSubdivider::from_pre_reserved(&hooks, tok);
            let err =
                map_multi_layer_atomic_pre_reserved(&mut layers, 0..2, 1, &mut sub, &|| false)
                    .unwrap_err();
            assert!(matches!(err, EngError::MemoryPlan(_)));
        }
        // Zero additional reserve_physical calls beyond the initial outer reservation!
        assert_eq!(hooks.snapshot().4, calls_before);
        assert_eq!(hooks.snapshot().0, 0);
        assert_eq!(hooks.snapshot().1, 0);
        assert_eq!(driver.live_handle_count(), 0);

        // Retry with pre-reserved aggregate succeeds atomically with 0 leftover credits.
        let ok_tok = hooks.reserve_physical((6 * g) as u64).expect("reserve ok");
        let calls_before_ok = hooks.snapshot().4;
        {
            let mut sub = VmmCreditSubdivider::from_pre_reserved(&hooks, ok_tok);
            map_multi_layer_atomic_pre_reserved(&mut layers, 0..2, 2, &mut sub, &|| false)
                .expect("pre-reserved multi-layer grow");
            assert_eq!(sub.remaining_bytes(), 0);
        }
        assert_eq!(hooks.snapshot().4, calls_before_ok);
        assert_eq!(hooks.snapshot().0, 0);
        assert_eq!(hooks.snapshot().1, (6 * g) as u64);
    }

    #[test]
    fn fault_18_strided_head_major_chunk_list_lease_rollback_and_quarantine() {
        let g = 2 << 20;
        let caps = discrete_caps(g, g);
        let driver = MockVmmDriver::new();
        let hooks = VerifierAccountingHooks::with_capacity((12 * g) as u64);
        // 2 KV heads, each stride = 4 chunks (8 MiB), total VA = 8 chunks (16 MiB).
        let mut core =
            VmmBackingCore::reserve(driver.clone(), hooks.clone(), &caps, 8 * g, None).unwrap();

        // Map chunk 0 of head 0 and head 1 (`[0, 4]`) via pre-reserved credit.
        let tok = hooks.reserve_physical((2 * g) as u64).unwrap();
        {
            let mut sub = VmmCreditSubdivider::from_pre_reserved(&hooks, tok);
            core.map_chunk_list_pre_reserved(&[0, 4], 7, &mut sub, &|| false)
                .expect("map strided initial");
            assert_eq!(sub.remaining_bytes(), 0);
        }
        assert_eq!(core.accounting().committed_physical_bytes, (2 * g) as u64);
        assert_eq!(core.accounting().reserved_va_bytes, (8 * g) as u64);

        // Strided lease covering 1 chunk per head across 2 heads succeeds; covering 2 chunks fails.
        let backing_gen = core.backing_generation();
        let lease = core
            .acquire_strided_lease(2, 4 * g, g, backing_gen)
            .expect("strided lease for 1 mapped chunk per head");
        assert_eq!(lease.offset(), 0);
        assert_eq!(lease.bytes(), 8 * g);
        assert!(lease.is_strided(), "strided lease must be tagged strided");
        assert!(
            core.check_unmap_ready().is_err(),
            "B3: active lease must fail check_unmap_ready pre-validation"
        );
        assert!(
            core.acquire_strided_lease(2, 4 * g, 2 * g, backing_gen)
                .is_err(),
            "strided lease must fail when chunk 1 per head is unmapped"
        );
        // Active strided lease blocks structural growth.
        let blocked_tok = hooks.reserve_physical((2 * g) as u64).unwrap();
        {
            let mut sub = VmmCreditSubdivider::from_pre_reserved(&hooks, blocked_tok);
            assert!(
                core.map_chunk_list_pre_reserved(&[1, 5], 7, &mut sub, &|| false)
                    .is_err()
            );
        }
        lease.release();
        assert!(
            core.check_unmap_ready().is_ok(),
            "B3: releasing active lease restores check_unmap_ready"
        );
        assert_eq!(hooks.snapshot().0, 0, "blocked grow returned credit");

        // Inject OOM on 2nd create during strided grow `[1, 5]`: rolls back chunk 1 completely.
        let creates_before = driver.count_op("create");
        driver.inject_fault_on(
            OpKind::Create,
            creates_before + 2,
            VmmDriverError::OutOfMemory {
                message: "head 1 OOM".to_owned(),
            },
        );
        let tok2 = hooks.reserve_physical((2 * g) as u64).unwrap();
        {
            let mut sub = VmmCreditSubdivider::from_pre_reserved(&hooks, tok2);
            let err = core
                .map_chunk_list_pre_reserved(&[1, 5], 7, &mut sub, &|| false)
                .unwrap_err();
            assert!(matches!(err, EngError::MemoryPlan(_)));
        }
        assert_eq!(core.accounting().committed_physical_bytes, (2 * g) as u64);
        assert_eq!(core.chunk_state(1), Some(VmmChunkState::Unallocated));
        assert_eq!(core.chunk_state(5), Some(VmmChunkState::Unallocated));
        assert_eq!(hooks.snapshot().0, 0);

        // Retry strided grow `[1, 5]` succeeds -> strided lease over 2 chunks/head succeeds.
        let tok3 = hooks.reserve_physical((2 * g) as u64).unwrap();
        {
            let mut sub = VmmCreditSubdivider::from_pre_reserved(&hooks, tok3);
            core.map_chunk_list_pre_reserved(&[1, 5], 7, &mut sub, &|| false)
                .expect("strided grow retry");
        }
        assert_eq!(core.accounting().committed_physical_bytes, (4 * g) as u64);
        let gen2 = core.backing_generation();
        let lease2 = core
            .acquire_strided_lease(2, 4 * g, 2 * g, gen2)
            .expect("2-chunk strided lease");
        lease2.release();

        // Strided shrink `[1, 5]` with release failure on chunk 5 quarantines chunk 5 conservatively.
        let rels_before = driver.count_op("release");
        driver.inject_fault_on(
            OpKind::Release,
            rels_before + 2,
            VmmDriverError::DeviceFailure {
                status: 999,
                message: "release fail".to_owned(),
            },
        );
        assert!(core.unmap_chunk_list(&[1, 5], &|| false).is_err());
        assert_eq!(core.chunk_state(1), Some(VmmChunkState::Unallocated));
        assert_eq!(core.chunk_state(5), Some(VmmChunkState::Quarantined));
        assert_eq!(core.accounting().quarantined_bytes, g as u64);
        assert_eq!(
            core.accounting().committed_physical_bytes,
            (3 * g) as u64,
            "quarantined chunk 5 stays conservatively committed"
        );
    }
}
