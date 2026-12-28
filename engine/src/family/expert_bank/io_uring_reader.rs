//! Capability-discovered Linux `io_uring` (`IORING_OP_READ_FIXED` + `O_DIRECT`) small-block
//! reader with registered aligned buffers for `NvmeSpillFile`.
//!
//! Opt-in through `FIFI_KV_DORMANT_IO_URING` (default off). Non-Linux targets, restricted
//! containers (`ENOSYS`, `EPERM`, `EACCES`), memory-lock limits, and buffered filesystems return a
//! structured [`IoUringFallbackReason`] so callers fall back cleanly to synchronous reads.

use crate::EngError;

/// Environment switch arming the opt-in `io_uring` small-block NVMe reader.
pub(crate) const IO_URING_VAR: &str = "FIFI_KV_DORMANT_IO_URING";

/// Default submission/completion queue depth and registered fixed-buffer slot count.
pub(crate) const DEFAULT_URING_QD: u32 = 64;

/// Maximum supported queue depth for [`FixedBufferUringReader`].
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
pub(crate) const MAX_URING_QD: u32 = 128;

/// Maximum single-read byte count accepted by Linux (`MAX_RW_COUNT`), keeping CQE `res: i32`
/// strictly non-negative on success.
#[cfg(target_os = "linux")]
const MAX_RW_COUNT: usize = 0x7fff_f000;

/// Structured reason explaining why [`FixedBufferUringReader`] stays inactive.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum IoUringFallbackReason {
    /// Disabled by unset/`auto`/`0` environment policy.
    DisabledByConfig,
    /// Target OS does not implement Linux `io_uring`.
    UnsupportedPlatform,
    /// `io_uring_setup` returned the recorded OS errno.
    SetupDenied(i32),
    /// Ring `mmap` failed with the recorded OS errno.
    MmapDenied(i32),
    /// `IORING_REGISTER_BUFFERS` failed with the recorded OS errno.
    RegisterBuffersDenied(i32),
    /// Direct I/O is inactive on the backing slab file.
    DirectIoInactive,
    /// Slab alignment or stride exceeds supported registered-buffer bounds.
    InvalidGeometry,
}

/// Capability probe summary recorded on slab open.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct IoUringProbeReport {
    pub(crate) active: bool,
    pub(crate) queue_depth: u32,
    pub(crate) registered_slot_bytes: usize,
    pub(crate) fallback: Option<IoUringFallbackReason>,
}

impl IoUringProbeReport {
    /// Builds an inactive report for default-off configuration.
    pub(crate) const fn disabled() -> Self {
        Self {
            active: false,
            queue_depth: 0,
            registered_slot_bytes: 0,
            fallback: Some(IoUringFallbackReason::DisabledByConfig),
        }
    }

    /// Builds an inactive report for slabs without active direct I/O.
    pub(crate) const fn direct_io_inactive() -> Self {
        Self {
            active: false,
            queue_depth: 0,
            registered_slot_bytes: 0,
            fallback: Some(IoUringFallbackReason::DirectIoInactive),
        }
    }

    /// Builds an inactive report with an explicit fallback cause.
    pub(crate) const fn inactive(reason: IoUringFallbackReason) -> Self {
        Self {
            active: false,
            queue_depth: 0,
            registered_slot_bytes: 0,
            fallback: Some(reason),
        }
    }
}

/// Parses an explicit `FIFI_KV_DORMANT_IO_URING` value (`unset`/`auto`/`0` keeps it off).
pub(crate) fn parse_io_uring_opt_in_value(raw: Option<&str>) -> Result<bool, EngError> {
    crate::env_switch::parse_auto_or_bool(IO_URING_VAR, raw)
        .map(|v| v.unwrap_or(false))
        .map_err(EngError::BadRequest)
}

/// Reads and validates `FIFI_KV_DORMANT_IO_URING` from the process environment.
pub(crate) fn parse_io_uring_opt_in_env() -> Result<bool, EngError> {
    crate::env_switch::parse_auto_or_bool_env(IO_URING_VAR)
        .map(|v| v.unwrap_or(false))
        .map_err(EngError::BadRequest)
}

#[cfg(target_os = "linux")]
fn validate_geometry(
    queue_depth: u32,
    slot_bytes: usize,
    align_bytes: usize,
) -> Result<usize, IoUringFallbackReason> {
    if queue_depth == 0 || !queue_depth.is_power_of_two() || queue_depth > MAX_URING_QD {
        return Err(IoUringFallbackReason::InvalidGeometry);
    }
    if slot_bytes == 0 || align_bytes < 4096 || !align_bytes.is_power_of_two() {
        return Err(IoUringFallbackReason::InvalidGeometry);
    }
    let aligned = slot_bytes
        .checked_next_multiple_of(align_bytes)
        .ok_or(IoUringFallbackReason::InvalidGeometry)?;
    if aligned > MAX_RW_COUNT {
        return Err(IoUringFallbackReason::InvalidGeometry);
    }
    let _total = (queue_depth as usize)
        .checked_mul(aligned)
        .ok_or(IoUringFallbackReason::InvalidGeometry)?;
    Ok(aligned)
}

/// Clamps `requested_qd` to a power of two within half of `memlock_soft_bytes`.
///
/// The other half stays reserved for ring pages and peer locked buffers.
/// A return value of `0` indicates one slot exceeds `memlock_soft_bytes`.
/// A return value of `1` indicates one slot fits within `memlock_soft_bytes`.
#[cfg_attr(not(any(test, target_os = "linux")), allow(dead_code))]
pub(crate) fn clamp_qd_for_memlock_limit(
    requested_qd: u32,
    aligned_slot_bytes: usize,
    memlock_soft_bytes: Option<u64>,
) -> u32 {
    if requested_qd == 0 || aligned_slot_bytes == 0 {
        return 0;
    }
    let Some(soft_bytes) = memlock_soft_bytes else {
        return 1u32 << requested_qd.ilog2();
    };
    let slot_u64 = aligned_slot_bytes as u64;
    if soft_bytes < slot_u64 {
        return 0;
    }
    let usable = (soft_bytes / 2).max(slot_u64);
    let max_slots = (usable / slot_u64).min(u64::from(requested_qd)) as u32;
    1u32 << max_slots.ilog2()
}

type CoalescedRequests = (Vec<(u64, usize)>, Vec<Vec<(usize, usize)>>);

/// Coalesces duplicate file offsets in a read batch while keeping exact per-request `(idx, len)`.
#[cfg_attr(not(any(test, target_os = "linux")), allow(dead_code))]
pub(crate) fn coalesce_read_requests(requests: &[(u64, usize)]) -> CoalescedRequests {
    use std::collections::HashMap;
    let mut index_by_off: HashMap<u64, usize> = HashMap::with_capacity(requests.len());
    let mut unique_reqs: Vec<(u64, usize)> = Vec::with_capacity(requests.len());
    let mut groups: Vec<Vec<(usize, usize)>> = Vec::with_capacity(requests.len());
    for (req_idx, &(off, len)) in requests.iter().enumerate() {
        if let Some(&u) = index_by_off.get(&off) {
            if len > unique_reqs[u].1 {
                unique_reqs[u].1 = len;
            }
            groups[u].push((req_idx, len));
        } else {
            let u = unique_reqs.len();
            index_by_off.insert(off, u);
            unique_reqs.push((off, len));
            groups.push(vec![(req_idx, len)]);
        }
    }
    (unique_reqs, groups)
}

#[cfg(target_os = "linux")]
#[allow(
    unsafe_code,
    reason = "Linux io_uring ring mmap, registered fixed buffers, and syscall FFI"
)]
mod imp {
    use super::{
        IoUringFallbackReason, IoUringProbeReport, MAX_RW_COUNT, clamp_qd_for_memlock_limit,
        coalesce_read_requests, validate_geometry,
    };
    use crate::EngError;
    use rustix::fd::{AsRawFd, OwnedFd};
    use rustix::io::Errno;
    use rustix::io_uring::{
        IORING_OFF_CQ_RING, IORING_OFF_SQ_RING, IORING_OFF_SQES, IoringEnterFlags,
        IoringFeatureFlags, IoringOp, IoringRegisterOp, IoringSqeFlags,
        addr_or_splice_off_in_union, buf_union, io_uring_cqe, io_uring_enter, io_uring_params,
        io_uring_ptr, io_uring_register, io_uring_setup, io_uring_sqe, io_uring_user_data, iovec,
        len_union, off_or_addr2_union,
    };
    use rustix::mm::{MapFlags, ProtFlags, mmap, munmap};
    use std::alloc::{Layout, alloc_zeroed, dealloc};
    use std::ffi::c_void;
    use std::fs::File;
    use std::mem::{ManuallyDrop, size_of};
    use std::ptr::null_mut;
    use std::sync::atomic::{AtomicU32, Ordering};

    const MAX_SUBMIT_STALLS: u32 = 16;

    struct MappedRegion {
        ptr: *mut c_void,
        len: usize,
    }

    impl Drop for MappedRegion {
        fn drop(&mut self) {
            // SAFETY: `self.ptr` and `self.len` came from a successful `rustix::mm::mmap` call and
            // are unmapped exactly once on drop.
            unsafe {
                let _ = munmap(self.ptr, self.len);
            }
        }
    }

    /// Stable non-relocating aligned backing allocation required by `IORING_REGISTER_BUFFERS`.
    /// Unlike `host_tier::AlignedIoBuffer` (growable `Vec`), this allocation never reallocates
    /// while registered with the kernel.
    pub(super) struct AlignedSlabBuf {
        ptr: *mut u8,
        layout: Layout,
    }

    impl AlignedSlabBuf {
        pub(super) fn allocate(
            total_bytes: usize,
            align_bytes: usize,
        ) -> Result<Self, IoUringFallbackReason> {
            let layout = Layout::from_size_align(total_bytes, align_bytes)
                .map_err(|_| IoUringFallbackReason::InvalidGeometry)?;
            // SAFETY: `total_bytes > 0` and `align_bytes` is a validated power of two.
            let ptr = unsafe { alloc_zeroed(layout) };
            if ptr.is_null() {
                return Err(IoUringFallbackReason::RegisterBuffersDenied(
                    Errno::NOMEM.raw_os_error(),
                ));
            }
            Ok(Self { ptr, layout })
        }

        pub(super) fn slot_ptr(&self, slot_idx: usize, slot_bytes: usize) -> *mut u8 {
            // SAFETY: callers bound `slot_idx < queue_depth`, within `self.layout.size()`.
            unsafe { self.ptr.add(slot_idx * slot_bytes) }
        }

        pub(super) unsafe fn slot_slice_mut(&mut self, len: usize) -> &mut [u8] {
            // SAFETY: caller exclusively borrows `self` and passes `len <= self.layout.size()`.
            unsafe { std::slice::from_raw_parts_mut(self.ptr, len) }
        }

        unsafe fn slot_slice(&self, slot_idx: usize, slot_bytes: usize, len: usize) -> &[u8] {
            // SAFETY: callers pass `len <= slot_bytes` after kernel CQE completion confirms
            // initialization of the first `len` bytes.
            unsafe { std::slice::from_raw_parts(self.slot_ptr(slot_idx, slot_bytes), len) }
        }
    }

    impl Drop for AlignedSlabBuf {
        fn drop(&mut self) {
            // SAFETY: `self.ptr` was allocated with `self.layout` via `alloc_zeroed`.
            unsafe { dealloc(self.ptr, self.layout) };
        }
    }

    struct RingMaps {
        sq_map: MappedRegion,
        cq_map: Option<MappedRegion>,
        sqes_map: MappedRegion,
        sq_head_off: usize,
        sq_tail_off: usize,
        sq_mask: u32,
        sq_array_off: usize,
        cq_head_off: usize,
        cq_tail_off: usize,
        cq_mask: u32,
        cq_cqes_off: usize,
    }

    fn check_u32_off(off: u32, map_len: usize) -> Result<usize, IoUringFallbackReason> {
        let off_usize = off as usize;
        let end = off_usize
            .checked_add(size_of::<u32>())
            .ok_or(IoUringFallbackReason::InvalidGeometry)?;
        if !off_usize.is_multiple_of(align_of::<u32>()) || end > map_len {
            return Err(IoUringFallbackReason::InvalidGeometry);
        }
        Ok(off_usize)
    }

    impl RingMaps {
        fn map(fd: &OwnedFd, params: &io_uring_params) -> Result<Self, IoUringFallbackReason> {
            if params.sq_entries == 0 || params.cq_entries == 0 {
                return Err(IoUringFallbackReason::InvalidGeometry);
            }
            let sq_ring_len = (params.sq_off.array as usize)
                .checked_add(
                    (params.sq_entries as usize)
                        .checked_mul(size_of::<u32>())
                        .ok_or(IoUringFallbackReason::InvalidGeometry)?,
                )
                .ok_or(IoUringFallbackReason::InvalidGeometry)?;
            let cq_ring_len = (params.cq_off.cqes as usize)
                .checked_add(
                    (params.cq_entries as usize)
                        .checked_mul(size_of::<io_uring_cqe>())
                        .ok_or(IoUringFallbackReason::InvalidGeometry)?,
                )
                .ok_or(IoUringFallbackReason::InvalidGeometry)?;
            let single = params.features.contains(IoringFeatureFlags::SINGLE_MMAP);
            let sq_map_len = if single {
                sq_ring_len.max(cq_ring_len)
            } else {
                sq_ring_len
            };
            let prot = ProtFlags::READ | ProtFlags::WRITE;
            let flags = MapFlags::SHARED | MapFlags::POPULATE;
            // SAFETY: `fd` is a valid `io_uring` descriptor from `io_uring_setup`.
            let sq_ptr =
                unsafe { mmap(null_mut(), sq_map_len, prot, flags, fd, IORING_OFF_SQ_RING) }
                    .map_err(|e| IoUringFallbackReason::MmapDenied(e.raw_os_error()))?;
            let sq_map = MappedRegion {
                ptr: sq_ptr,
                len: sq_map_len,
            };
            let cq_map = if single {
                None
            } else {
                // SAFETY: `fd` is a valid `io_uring` descriptor; separate CQ ring offset.
                let cq_ptr =
                    unsafe { mmap(null_mut(), cq_ring_len, prot, flags, fd, IORING_OFF_CQ_RING) }
                        .map_err(|e| IoUringFallbackReason::MmapDenied(e.raw_os_error()))?;
                Some(MappedRegion {
                    ptr: cq_ptr,
                    len: cq_ring_len,
                })
            };
            let sqes_len = (params.sq_entries as usize)
                .checked_mul(size_of::<io_uring_sqe>())
                .ok_or(IoUringFallbackReason::InvalidGeometry)?;
            // SAFETY: `fd` is a valid `io_uring` descriptor; SQE array offset.
            let sqes_ptr = unsafe { mmap(null_mut(), sqes_len, prot, flags, fd, IORING_OFF_SQES) }
                .map_err(|e| IoUringFallbackReason::MmapDenied(e.raw_os_error()))?;
            let sqes_map = MappedRegion {
                ptr: sqes_ptr,
                len: sqes_len,
            };
            let actual_cq_len = cq_map.as_ref().map_or(sq_map.len, |m| m.len);
            let sq_head_off = check_u32_off(params.sq_off.head, sq_map.len)?;
            let sq_tail_off = check_u32_off(params.sq_off.tail, sq_map.len)?;
            let sq_mask_off = check_u32_off(params.sq_off.ring_mask, sq_map.len)?;
            let sq_array_off = check_u32_off(params.sq_off.array, sq_map.len)?;
            let cq_head_off = check_u32_off(params.cq_off.head, actual_cq_len)?;
            let cq_tail_off = check_u32_off(params.cq_off.tail, actual_cq_len)?;
            let cq_mask_off = check_u32_off(params.cq_off.ring_mask, actual_cq_len)?;
            let cq_cqes_off = params.cq_off.cqes as usize;
            if !cq_cqes_off.is_multiple_of(align_of::<io_uring_cqe>()) {
                return Err(IoUringFallbackReason::InvalidGeometry);
            }
            // SAFETY: validated header offsets lie within mapped SQ/CQ regions.
            let (sq_mask, cq_mask) = unsafe {
                let sq_mask_ptr = sq_map.ptr.cast::<u8>().add(sq_mask_off).cast::<u32>();
                let cq_base = cq_map.as_ref().map_or(sq_map.ptr, |m| m.ptr);
                let cq_mask_ptr = cq_base.cast::<u8>().add(cq_mask_off).cast::<u32>();
                (*sq_mask_ptr, *cq_mask_ptr)
            };
            if sq_mask >= params.sq_entries || cq_mask >= params.cq_entries {
                return Err(IoUringFallbackReason::InvalidGeometry);
            }
            Ok(Self {
                sq_map,
                cq_map,
                sqes_map,
                sq_head_off,
                sq_tail_off,
                sq_mask,
                sq_array_off,
                cq_head_off,
                cq_tail_off,
                cq_mask,
                cq_cqes_off,
            })
        }

        fn cq_base(&self) -> *mut u8 {
            self.cq_map
                .as_ref()
                .map_or(self.sq_map.ptr, |m| m.ptr)
                .cast::<u8>()
        }

        fn sq_base(&self) -> *mut u8 {
            self.sq_map.ptr.cast::<u8>()
        }

        fn sq_head(&self) -> &AtomicU32 {
            // SAFETY: aligned kernel `u32` ring head inside live `sq_map`.
            unsafe { &*self.sq_base().add(self.sq_head_off).cast::<AtomicU32>() }
        }

        fn sq_tail(&self) -> &AtomicU32 {
            // SAFETY: aligned kernel `u32` ring tail inside live `sq_map`.
            unsafe { &*self.sq_base().add(self.sq_tail_off).cast::<AtomicU32>() }
        }

        fn cq_head(&self) -> &AtomicU32 {
            // SAFETY: aligned kernel `u32` ring head inside live CQ ring map.
            unsafe { &*self.cq_base().add(self.cq_head_off).cast::<AtomicU32>() }
        }

        fn cq_tail(&self) -> &AtomicU32 {
            // SAFETY: aligned kernel `u32` ring tail inside live CQ ring map.
            unsafe { &*self.cq_base().add(self.cq_tail_off).cast::<AtomicU32>() }
        }

        fn write_sqe(&mut self, slot: u32, sqe: io_uring_sqe) {
            let idx = (slot & self.sq_mask) as usize;
            // SAFETY: `idx <= sq_mask < sq_entries` inside live `sqes_map`.
            unsafe {
                let dst = self.sqes_map.ptr.cast::<io_uring_sqe>().add(idx);
                dst.write(sqe);
                let arr = self.sq_base().add(self.sq_array_off).cast::<u32>();
                arr.add(idx).write(slot & self.sq_mask);
            }
        }

        fn read_cqe(&self, head: u32) -> (u64, i32) {
            let idx = (head & self.cq_mask) as usize;
            // SAFETY: `idx <= cq_mask < cq_entries` inside live CQ ring map, read after Acquire on
            // `cq_tail`.
            unsafe {
                let cqe = &*self
                    .cq_base()
                    .add(self.cq_cqes_off)
                    .cast::<io_uring_cqe>()
                    .add(idx);
                (cqe.user_data.u64_, cqe.res)
            }
        }
    }

    struct SlotCompletion<'a> {
        wave_idx: usize,
        res: i32,
        unique_len: usize,
        group: &'a [(usize, usize)],
    }

    /// Exclusive Linux `io_uring` reader holding registered page-aligned fixed buffers.
    pub(crate) struct FixedBufferUringReader {
        ring_fd: OwnedFd,
        maps: RingMaps,
        buf: ManuallyDrop<AlignedSlabBuf>,
        queue_depth: u32,
        slot_bytes: usize,
        align_bytes: usize,
        buffers_registered: bool,
        poisoned: bool,
        #[cfg(test)]
        last_batch_unique_sqes: usize,
    }

    // SAFETY: `FixedBufferUringReader` exclusively owns its ring FD, mmap regions, and registered
    // buffer allocation with no shared interior mutability.
    unsafe impl Send for FixedBufferUringReader {}

    fn open_with_exact_qd(
        queue_depth: u32,
        aligned_slot: usize,
        align_bytes: usize,
    ) -> Result<(FixedBufferUringReader, IoUringProbeReport), IoUringFallbackReason> {
        let mut params = io_uring_params::default();
        // SAFETY: `params` is zero-initialized with no `ATTACH_WQ` flag.
        let ring_fd = unsafe { io_uring_setup(queue_depth, &mut params) }
            .map_err(|e| IoUringFallbackReason::SetupDenied(e.raw_os_error()))?;
        let maps = RingMaps::map(&ring_fd, &params)?;
        let total_bytes = (queue_depth as usize) * aligned_slot;
        let buf = AlignedSlabBuf::allocate(total_bytes, align_bytes)?;
        let iovecs: Vec<iovec> = (0..queue_depth as usize)
            .map(|i| iovec {
                iov_base: buf.slot_ptr(i, aligned_slot).cast::<c_void>(),
                iov_len: aligned_slot,
            })
            .collect();
        // SAFETY: every `iovec` points to live, disjoint memory owned by `buf` for the full
        // lifetime of registration (unregistered before `buf` drops).
        unsafe {
            io_uring_register(
                &ring_fd,
                IoringRegisterOp::RegisterBuffers,
                iovecs.as_ptr().cast::<c_void>(),
                queue_depth,
            )
        }
        .map_err(|e| IoUringFallbackReason::RegisterBuffersDenied(e.raw_os_error()))?;
        let report = IoUringProbeReport {
            active: true,
            queue_depth,
            registered_slot_bytes: aligned_slot,
            fallback: None,
        };
        Ok((
            FixedBufferUringReader {
                ring_fd,
                maps,
                buf: ManuallyDrop::new(buf),
                queue_depth,
                slot_bytes: aligned_slot,
                align_bytes,
                buffers_registered: true,
                poisoned: false,
                #[cfg(test)]
                last_batch_unique_sqes: 0,
            },
            report,
        ))
    }

    impl FixedBufferUringReader {
        /// Probes Linux `io_uring` and registers up to `queue_depth` aligned buffers of
        /// `slot_bytes`, clamping to `RLIMIT_MEMLOCK` and halving on `ENOMEM` down to `1`.
        pub(crate) fn probe_and_open(
            queue_depth: u32,
            slot_bytes: usize,
            align_bytes: usize,
        ) -> (Option<Self>, IoUringProbeReport) {
            let aligned_slot = match validate_geometry(queue_depth, slot_bytes, align_bytes) {
                Ok(n) => n,
                Err(reason) => return (None, IoUringProbeReport::inactive(reason)),
            };
            let memlock_soft =
                rustix::process::getrlimit(rustix::process::Resource::Memlock).current;
            let mut qd = clamp_qd_for_memlock_limit(queue_depth, aligned_slot, memlock_soft);
            if qd == 0 {
                return (
                    None,
                    IoUringProbeReport::inactive(IoUringFallbackReason::RegisterBuffersDenied(
                        Errno::NOMEM.raw_os_error(),
                    )),
                );
            }
            loop {
                match open_with_exact_qd(qd, aligned_slot, align_bytes) {
                    Ok((reader, report)) => return (Some(reader), report),
                    Err(IoUringFallbackReason::RegisterBuffersDenied(e))
                        if e == Errno::NOMEM.raw_os_error() && qd > 1 =>
                    {
                        qd /= 2;
                    }
                    Err(reason) => return (None, IoUringProbeReport::inactive(reason)),
                }
            }
        }

        /// Returns the registered byte capacity per fixed buffer slot.
        pub(crate) const fn registered_slot_bytes(&self) -> usize {
            self.slot_bytes
        }

        /// Reports whether a prior ring error poisoned this reader against further reuse.
        #[allow(dead_code)]
        pub(crate) const fn is_poisoned(&self) -> bool {
            self.poisoned
        }

        #[cfg(test)]
        pub(crate) const fn last_batch_unique_sqes(&self) -> usize {
            self.last_batch_unique_sqes
        }

        /// Reads `(file_offset, logical_len)` requests in waves through registered fixed buffers.
        ///
        /// Invokes `on_slot(req_idx, data)` directly on each completed healthy slot buffer.
        /// Returns `Ok(item_errors)` with per-request CQE and short-read failures for healthy,
        /// drained waves. Returns `Err(ring_err)` and poisons the ring on submit or wait failures.
        pub(crate) fn read_batch_with<F>(
            &mut self,
            file: &File,
            requests: &[(u64, usize)],
            mut on_slot: F,
        ) -> Result<Vec<(usize, EngError)>, EngError>
        where
            F: FnMut(usize, &[u8]) -> Result<(), EngError>,
        {
            if self.poisoned {
                return Err(EngError::Checkpoint(
                    "io_uring_reader: ring poisoned after prior I/O failure".into(),
                ));
            }
            if requests.is_empty() {
                #[cfg(test)]
                {
                    self.last_batch_unique_sqes = 0;
                }
                return Ok(Vec::new());
            }
            self.validate_requests(requests)?;
            let (unique_reqs, groups) = coalesce_read_requests(requests);
            #[cfg(test)]
            {
                self.last_batch_unique_sqes = unique_reqs.len();
            }
            let raw_fd = file.as_raw_fd();
            let max_wave = self.queue_depth as usize;
            let mut item_errors = Vec::new();
            let mut base = 0usize;
            while base < unique_reqs.len() {
                let end = (base + max_wave).min(unique_reqs.len());
                self.run_wave(
                    raw_fd,
                    &unique_reqs[base..end],
                    &groups[base..end],
                    &mut on_slot,
                    &mut item_errors,
                )?;
                base = end;
            }
            Ok(item_errors)
        }

        fn validate_requests(&self, requests: &[(u64, usize)]) -> Result<(), EngError> {
            let align_u64 = self.align_bytes as u64;
            for (req_idx, &(off, len)) in requests.iter().enumerate() {
                if !off.is_multiple_of(align_u64) {
                    return Err(EngError::BadRequest(format!(
                        "io_uring_reader: request {req_idx} offset {off} is unaligned to {}",
                        self.align_bytes
                    )));
                }
                let aligned_len =
                    len.checked_next_multiple_of(self.align_bytes)
                        .ok_or_else(|| {
                            EngError::BadRequest(format!(
                                "io_uring_reader: request {req_idx} len overflows"
                            ))
                        })?;
                if aligned_len > self.slot_bytes || aligned_len > MAX_RW_COUNT {
                    return Err(EngError::BadRequest(format!(
                        "io_uring_reader: request {req_idx} aligned len {aligned_len} exceeds slot {}",
                        self.slot_bytes
                    )));
                }
            }
            Ok(())
        }

        fn submit_wave(&mut self, sq_tail: u32, wave_len: u32) -> Result<(), EngError> {
            let mut stalls = 0u32;
            loop {
                let unsubmitted = sq_tail.wrapping_sub(self.maps.sq_head().load(Ordering::Acquire));
                if unsubmitted == 0 {
                    return Ok(());
                }
                // SAFETY: SQEs published above point strictly into live registered `self.buf` slots
                // and open borrowed `raw_fd` for the duration of this wave.
                match unsafe {
                    io_uring_enter(&self.ring_fd, unsubmitted, 0, IoringEnterFlags::empty())
                } {
                    Ok(0) => {
                        stalls += 1;
                        if stalls >= MAX_SUBMIT_STALLS {
                            let submitted = wave_len.saturating_sub(
                                sq_tail.wrapping_sub(self.maps.sq_head().load(Ordering::Acquire)),
                            );
                            let _ = self.drain_cqes(submitted);
                            self.poisoned = true;
                            return Err(EngError::Checkpoint(
                                "io_uring_reader: submit stalled with unsubmitted SQEs".into(),
                            ));
                        }
                    }
                    Ok(_) => stalls = 0,
                    Err(Errno::INTR) => continue,
                    Err(e) => {
                        let submitted = wave_len.saturating_sub(
                            sq_tail.wrapping_sub(self.maps.sq_head().load(Ordering::Acquire)),
                        );
                        let _ = self.drain_cqes(submitted);
                        self.poisoned = true;
                        return Err(EngError::Checkpoint(format!(
                            "io_uring_reader: submit failed: {e}"
                        )));
                    }
                }
            }
        }

        fn dispatch_completed_slot<F>(
            &self,
            slot: SlotCompletion<'_>,
            on_slot: &mut F,
            item_errors: &mut Vec<(usize, EngError)>,
            fatal_err: &mut Option<EngError>,
        ) where
            F: FnMut(usize, &[u8]) -> Result<(), EngError>,
        {
            if slot.res < 0 {
                let errno = slot
                    .res
                    .checked_neg()
                    .map_or(Errno::IO, Errno::from_raw_os_error);
                for &(req_idx, _) in slot.group {
                    item_errors.push((
                        req_idx,
                        EngError::Checkpoint(format!(
                            "io_uring_reader: read {req_idx} failed: {errno}"
                        )),
                    ));
                }
                return;
            }
            let got = slot.res as usize;
            let ready_len = got.min(slot.unique_len);
            // SAFETY: CQE completion guarantees the kernel finished writing `got` bytes
            // (`ready_len <= got` and `ready_len <= unique_len <= slot_bytes`) into `wave_idx`.
            let data = unsafe {
                self.buf
                    .slot_slice(slot.wave_idx, self.slot_bytes, ready_len)
            };
            for &(req_idx, expected) in slot.group {
                if got < expected {
                    item_errors.push((
                        req_idx,
                        EngError::Checkpoint(format!(
                            "io_uring_reader: short read on {req_idx}: got {got} < expected {expected}"
                        )),
                    ));
                } else if fatal_err.is_none()
                    && let Err(err) = on_slot(req_idx, &data[..expected])
                {
                    *fatal_err = Some(err);
                }
            }
        }

        fn run_wave<F>(
            &mut self,
            raw_fd: i32,
            wave: &[(u64, usize)],
            wave_groups: &[Vec<(usize, usize)>],
            on_slot: &mut F,
            item_errors: &mut Vec<(usize, EngError)>,
        ) -> Result<(), EngError>
        where
            F: FnMut(usize, &[u8]) -> Result<(), EngError>,
        {
            let mut sq_tail = self.maps.sq_tail().load(Ordering::Relaxed);
            for (wave_idx, &(off, len)) in wave.iter().enumerate() {
                let aligned_len = len
                    .checked_next_multiple_of(self.align_bytes)
                    .expect("validated above");
                // SAFETY: `io_uring_sqe` is `#[repr(C)]` plain integers/unions; zeroed is valid.
                let mut sqe: io_uring_sqe = unsafe { std::mem::zeroed() };
                sqe.opcode = IoringOp::ReadFixed;
                sqe.flags = IoringSqeFlags::empty();
                sqe.fd = raw_fd;
                sqe.off_or_addr2 = off_or_addr2_union { off };
                sqe.addr_or_splice_off_in = addr_or_splice_off_in_union {
                    addr: io_uring_ptr::from(
                        self.buf
                            .slot_ptr(wave_idx, self.slot_bytes)
                            .cast::<c_void>(),
                    ),
                };
                sqe.len = len_union {
                    len: aligned_len as u32,
                };
                sqe.buf = buf_union {
                    buf_index: wave_idx as u16,
                };
                sqe.user_data = io_uring_user_data {
                    u64_: wave_idx as u64,
                };
                self.maps.write_sqe(sq_tail, sqe);
                sq_tail = sq_tail.wrapping_add(1);
            }
            self.maps.sq_tail().store(sq_tail, Ordering::Release);

            let wave_len = wave.len() as u32;
            self.submit_wave(sq_tail, wave_len)?;

            let mut fatal_err: Option<EngError> = None;
            let mut completed = 0u32;
            let mut cq_head = self.maps.cq_head().load(Ordering::Relaxed);
            while completed < wave_len {
                let cq_tail = self.maps.cq_tail().load(Ordering::Acquire);
                if cq_head == cq_tail {
                    let wait = wave_len - completed;
                    // SAFETY: waiting for already-submitted CQEs only.
                    match unsafe {
                        io_uring_enter(&self.ring_fd, 0, wait, IoringEnterFlags::GETEVENTS)
                    } {
                        Ok(_) | Err(Errno::INTR) => continue,
                        Err(e) => {
                            self.maps.cq_head().store(cq_head, Ordering::Release);
                            self.poisoned = true;
                            return Err(EngError::Checkpoint(format!(
                                "io_uring_reader: wait failed: {e}"
                            )));
                        }
                    }
                }
                while cq_head != cq_tail && completed < wave_len {
                    let (tag, res) = self.maps.read_cqe(cq_head);
                    cq_head = cq_head.wrapping_add(1);
                    completed += 1;
                    let Ok(wave_idx) = usize::try_from(tag) else {
                        self.poisoned = true;
                        if fatal_err.is_none() {
                            fatal_err = Some(EngError::Checkpoint(format!(
                                "io_uring_reader: CQE tag {tag} overflows usize"
                            )));
                        }
                        continue;
                    };
                    if wave_idx >= wave.len() {
                        self.poisoned = true;
                        if fatal_err.is_none() {
                            fatal_err = Some(EngError::Checkpoint(format!(
                                "io_uring_reader: out-of-range CQE tag {wave_idx}"
                            )));
                        }
                        continue;
                    }
                    self.dispatch_completed_slot(
                        SlotCompletion {
                            wave_idx,
                            res,
                            unique_len: wave[wave_idx].1,
                            group: &wave_groups[wave_idx],
                        },
                        on_slot,
                        item_errors,
                        &mut fatal_err,
                    );
                }
                self.maps.cq_head().store(cq_head, Ordering::Release);
            }
            if let Some(err) = fatal_err {
                return Err(err);
            }
            Ok(())
        }

        fn drain_cqes(&mut self, count: u32) -> bool {
            let mut completed = 0u32;
            let mut cq_head = self.maps.cq_head().load(Ordering::Relaxed);
            while completed < count {
                let cq_tail = self.maps.cq_tail().load(Ordering::Acquire);
                if cq_head == cq_tail {
                    // SAFETY: drain already-submitted CQEs before returning an error.
                    match unsafe {
                        io_uring_enter(
                            &self.ring_fd,
                            0,
                            count - completed,
                            IoringEnterFlags::GETEVENTS,
                        )
                    } {
                        Ok(_) | Err(Errno::INTR) => continue,
                        Err(_) => {
                            self.maps.cq_head().store(cq_head, Ordering::Release);
                            return false;
                        }
                    }
                }
                let avail = cq_tail.wrapping_sub(cq_head).min(count - completed);
                cq_head = cq_head.wrapping_add(avail);
                completed += avail;
                self.maps.cq_head().store(cq_head, Ordering::Release);
            }
            true
        }
    }

    impl Drop for FixedBufferUringReader {
        fn drop(&mut self) {
            let mut safe_to_free = true;
            if self.buffers_registered {
                // SAFETY: all healthy waves drain CQEs before returning; unregister buffers before
                // freeing `self.buf`. Leak `self.buf` if unregister fails so active kernel DMA
                // cannot touch freed heap memory.
                let res = unsafe {
                    io_uring_register(
                        &self.ring_fd,
                        IoringRegisterOp::UnregisterBuffers,
                        null_mut(),
                        0,
                    )
                };
                self.buffers_registered = false;
                if res.is_err() {
                    safe_to_free = false;
                }
            }
            if safe_to_free {
                // SAFETY: buffer is no longer registered with the kernel (never registered or
                // unregistered cleanly above).
                unsafe { ManuallyDrop::drop(&mut self.buf) };
            }
        }
    }
}

#[cfg(not(target_os = "linux"))]
mod imp {
    use super::{IoUringFallbackReason, IoUringProbeReport};
    #[cfg(unix)]
    use crate::EngError;
    #[cfg(unix)]
    use std::fs::File;

    /// Non-Linux fallback stub keeping shared callers cross-platform.
    pub(crate) struct FixedBufferUringReader;

    impl FixedBufferUringReader {
        pub(crate) fn probe_and_open(
            _queue_depth: u32,
            _slot_bytes: usize,
            _align_bytes: usize,
        ) -> (Option<Self>, IoUringProbeReport) {
            (
                None,
                IoUringProbeReport::inactive(IoUringFallbackReason::UnsupportedPlatform),
            )
        }

        #[allow(dead_code)]
        pub(crate) const fn registered_slot_bytes(&self) -> usize {
            0
        }

        #[allow(dead_code)]
        pub(crate) const fn is_poisoned(&self) -> bool {
            false
        }

        #[cfg(unix)]
        #[allow(dead_code)]
        pub(crate) fn read_batch_with<F>(
            &mut self,
            _file: &File,
            _requests: &[(u64, usize)],
            _on_slot: F,
        ) -> Result<Vec<(usize, EngError)>, EngError>
        where
            F: FnMut(usize, &[u8]) -> Result<(), EngError>,
        {
            Err(EngError::BadRequest(
                "io_uring_reader: unsupported platform".into(),
            ))
        }
    }
}

pub(crate) use imp::FixedBufferUringReader;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_io_uring_opt_in_value_tri_state_and_fail_closed() {
        assert!(!parse_io_uring_opt_in_value(None).unwrap());
        assert!(!parse_io_uring_opt_in_value(Some("")).unwrap());
        assert!(!parse_io_uring_opt_in_value(Some("auto")).unwrap());
        for off in ["0", "false", "off", "no", "OFF"] {
            assert!(!parse_io_uring_opt_in_value(Some(off)).unwrap(), "{off}");
        }
        for on in ["1", "true", "on", "yes", "TRUE"] {
            assert!(parse_io_uring_opt_in_value(Some(on)).unwrap(), "{on}");
        }
        for bad in ["maybe", "2", "fast"] {
            assert!(matches!(
                parse_io_uring_opt_in_value(Some(bad)),
                Err(EngError::BadRequest(_))
            ));
        }
    }

    #[test]
    fn clamp_qd_for_memlock_limit_bounds_to_power_of_two_and_rejects_tiny_limit() {
        assert_eq!(clamp_qd_for_memlock_limit(128, 139_264, None), 128);
        assert_eq!(clamp_qd_for_memlock_limit(64, 4_096, None), 64);
        assert_eq!(
            clamp_qd_for_memlock_limit(128, 139_264, Some(8 * 1024 * 1024)),
            16
        );
        assert_eq!(
            clamp_qd_for_memlock_limit(128, 69_632, Some(8 * 1024 * 1024)),
            32
        );
        assert_eq!(
            clamp_qd_for_memlock_limit(128, 4_096, Some(8 * 1024 * 1024)),
            128
        );
        assert_eq!(clamp_qd_for_memlock_limit(64, 139_264, Some(204_800)), 1);
        assert_eq!(clamp_qd_for_memlock_limit(64, 139_264, Some(139_264)), 1);
        assert_eq!(clamp_qd_for_memlock_limit(64, 139_264, Some(278_528)), 1);
        assert_eq!(clamp_qd_for_memlock_limit(48, 4_096, None), 32);
        assert_eq!(clamp_qd_for_memlock_limit(64, 139_264, Some(65_536)), 0);
        assert_eq!(clamp_qd_for_memlock_limit(0, 4_096, None), 0);
        assert_eq!(clamp_qd_for_memlock_limit(16, 0, None), 0);
    }

    #[test]
    fn coalesce_read_requests_dedups_offsets_and_keeps_max_len() {
        let (u_empty, g_empty) = coalesce_read_requests(&[]);
        assert!(u_empty.is_empty());
        assert!(g_empty.is_empty());

        let reqs = [
            (0u64, 4_096usize),
            (16_384, 8_192),
            (0, 16_384),
            (32_768, 4_096),
            (0, 4_096),
            (16_384, 4_096),
        ];
        let (unique, groups) = coalesce_read_requests(&reqs);
        assert_eq!(unique, vec![(0, 16_384), (16_384, 8_192), (32_768, 4_096)]);
        assert_eq!(
            groups,
            vec![
                vec![(0, 4_096), (2, 16_384), (4, 4_096)],
                vec![(1, 8_192), (5, 4_096)],
                vec![(3, 4_096)],
            ]
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn io_uring_reader_clamps_qd_and_coalesces_duplicate_offsets() {
        use rustix::fs::OFlags;
        use std::os::unix::fs::{FileExt, OpenOptionsExt};

        const SLOT: usize = 139_264;
        const ALIGN: usize = 4_096;
        let (reader, report) = FixedBufferUringReader::probe_and_open(128, SLOT, ALIGN);
        let Some(mut reader) = reader else {
            eprintln!(
                "skipping io_uring clamp/coalesce test: {:?}",
                report.fallback
            );
            return;
        };
        assert!(report.active);
        assert!(report.queue_depth >= 1 && report.queue_depth.is_power_of_two());
        assert!(report.queue_depth <= 128);
        assert_eq!(report.registered_slot_bytes, SLOT);
        if let Some(soft) = rustix::process::getrlimit(rustix::process::Resource::Memlock).current
            && soft <= 8 * 1024 * 1024
        {
            assert!(
                report.queue_depth <= 16,
                "expected clamped qd <= 16 under soft={soft}, got {}",
                report.queue_depth
            );
        }

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("uring-coalesce.slab");
        let stride = SLOT;
        let blocks = 4usize;
        let mut backing = vec![0u8; blocks * stride];
        for b in 0..blocks {
            let start = b * stride;
            for i in 0..stride {
                backing[start + i] = ((b.wrapping_mul(41) + i.wrapping_mul(19)) & 0xff) as u8;
            }
        }
        std::fs::write(&path, &backing).unwrap();
        std::fs::File::open(&path).unwrap().sync_all().unwrap();

        let direct = match std::fs::OpenOptions::new()
            .read(true)
            .custom_flags(OFlags::DIRECT.bits() as i32)
            .open(&path)
        {
            Ok(f) => f,
            Err(e) => {
                eprintln!("skipping O_DIRECT coalesce test: {e}");
                return;
            }
        };
        let buffered = std::fs::File::open(&path).unwrap();
        let reqs = [
            (0u64, 4_096usize),
            (stride as u64, 16_384),
            (0u64, 16_384),
            ((2 * stride) as u64, 4_096),
            (0u64, 4_096),
            (stride as u64, 8_192),
        ];
        let mut got: Vec<Vec<u8>> = vec![Vec::new(); reqs.len()];
        let errs = reader
            .read_batch_with(&direct, &reqs, |idx, bytes| {
                got[idx] = bytes.to_vec();
                Ok(())
            })
            .unwrap();
        assert!(errs.is_empty(), "unexpected item errors: {errs:?}");
        assert_eq!(reader.last_batch_unique_sqes(), 3);
        assert!(reader.last_batch_unique_sqes() < reqs.len());
        for (idx, &(off, len)) in reqs.iter().enumerate() {
            let mut want = vec![0u8; len];
            buffered.read_exact_at(&mut want, off).unwrap();
            assert_eq!(got[idx], want, "mismatch at req {idx} off={off} len={len}");
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn io_uring_reader_round_trip_fixed_buffers_and_waves() {
        use rustix::fs::OFlags;
        use std::os::unix::fs::{FileExt, OpenOptionsExt};

        let (reader, report) = FixedBufferUringReader::probe_and_open(16, 65_536, 4096);
        let Some(mut reader) = reader else {
            eprintln!("skipping io_uring test: {:?}", report.fallback);
            return;
        };
        assert!(report.active);
        assert_eq!(report.queue_depth, 16);
        assert_eq!(report.registered_slot_bytes, 65_536);

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("uring-rt.slab");
        let block_stride = 65_536usize;
        let blocks = 40usize;
        let mut backing = vec![0u8; blocks * block_stride];
        for b in 0..blocks {
            let start = b * block_stride;
            for i in 0..block_stride {
                backing[start + i] = ((b.wrapping_mul(31) + i.wrapping_mul(17)) & 0xff) as u8;
            }
        }
        std::fs::write(&path, &backing).unwrap();
        std::fs::File::open(&path).unwrap().sync_all().unwrap();

        let direct = match std::fs::OpenOptions::new()
            .read(true)
            .custom_flags(OFlags::DIRECT.bits() as i32)
            .open(&path)
        {
            Ok(f) => f,
            Err(e) => {
                eprintln!("skipping O_DIRECT io_uring test: {e}");
                return;
            }
        };
        let buffered = std::fs::File::open(&path).unwrap();

        let reqs: Vec<(u64, usize)> = (0..blocks)
            .map(|i| {
                let b = (i * 13 + 7) % blocks;
                let len = match i % 3 {
                    0 => 4_096,
                    1 => 16_384,
                    _ => 65_536,
                };
                ((b * block_stride) as u64, len)
            })
            .collect();
        let mut got: Vec<Vec<u8>> = vec![Vec::new(); reqs.len()];
        let item_errs = reader
            .read_batch_with(&direct, &reqs, |idx, bytes| {
                got[idx] = bytes.to_vec();
                Ok(())
            })
            .unwrap();
        assert!(
            item_errs.is_empty(),
            "unexpected item errors: {item_errs:?}"
        );
        for (idx, &(off, len)) in reqs.iter().enumerate() {
            let mut want = vec![0u8; len];
            buffered.read_exact_at(&mut want, off).unwrap();
            assert_eq!(got[idx], want, "mismatch at req {idx} off={off} len={len}");
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    #[ignore]
    #[allow(
        unsafe_code,
        reason = "borrows AlignedSlabBuf slice for O_DIRECT pread baseline comparison"
    )]
    fn nvme_pread_vs_io_uring_qd_matrix_probe() {
        use rustix::fs::OFlags;
        use std::os::unix::fs::{FileExt, OpenOptionsExt};
        use std::time::Instant;

        const SLAB_BYTES: usize = 64 << 20;
        const ALIGN: usize = 4096;
        const MAX_BLOCK: usize = 139_264;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("uring-bench.slab");
        let mut backing = vec![0u8; SLAB_BYTES];
        for (i, byte) in backing.iter_mut().enumerate() {
            *byte = ((i.wrapping_mul(131) ^ (i >> 8)) & 0xff) as u8;
        }
        std::fs::write(&path, &backing).unwrap();
        std::fs::File::open(&path).unwrap().sync_all().unwrap();

        let direct = match std::fs::OpenOptions::new()
            .read(true)
            .custom_flags(OFlags::DIRECT.bits() as i32)
            .open(&path)
        {
            Ok(f) => f,
            Err(e) => {
                eprintln!("skipping nvme_pread_vs_io_uring_qd_matrix_probe: {e}");
                return;
            }
        };
        let (reader_opt, report) = FixedBufferUringReader::probe_and_open(128, MAX_BLOCK, ALIGN);
        let Some(mut reader) = reader_opt else {
            eprintln!("skipping nvme_pread_vs_io_uring_qd_matrix_probe: {report:?}");
            return;
        };
        eprintln!(
            "nvme_pread_vs_io_uring_qd_matrix_probe: active qd={} slot_bytes={}",
            report.queue_depth, report.registered_slot_bytes
        );
        let mut pread_alloc = imp::AlignedSlabBuf::allocate(MAX_BLOCK, ALIGN).unwrap();
        // SAFETY: `pread_alloc` holds `MAX_BLOCK` initialized aligned bytes owned by this test.
        let pread_buf = unsafe { pread_alloc.slot_slice_mut(MAX_BLOCK) };

        let pct = |samples: &mut [f64], p: usize| -> f64 {
            samples.sort_by(f64::total_cmp);
            let idx = ((samples.len() - 1) * p) / 100;
            samples[idx]
        };

        for &blk in &[4_096usize, 16_384, 65_536, MAX_BLOCK] {
            let max_slots = SLAB_BYTES / blk;
            // Verify full byte-for-byte parity once before timing this block size.
            let check_reqs: Vec<(u64, usize)> = (0..8)
                .map(|i| (((i * 19) % max_slots * blk) as u64, blk))
                .collect();
            let check_errs = reader
                .read_batch_with(&direct, &check_reqs, |idx, bytes| {
                    let off = check_reqs[idx].0 as usize;
                    assert_eq!(bytes, &backing[off..off + blk]);
                    Ok(())
                })
                .unwrap();
            assert!(check_errs.is_empty());

            for &qd in &[1usize, 8, 32, 64, 128] {
                let iters = 32usize;
                let mut pread_ms = Vec::with_capacity(iters);
                let mut uring_ms = Vec::with_capacity(iters);
                for it in 0..iters {
                    let reqs: Vec<(u64, usize)> = (0..qd)
                        .map(|i| {
                            let s = (it.wrapping_mul(97) + i.wrapping_mul(37)) % max_slots;
                            ((s * blk) as u64, blk)
                        })
                        .collect();
                    let t0 = Instant::now();
                    let mut pread_xor = 0u8;
                    for &(off, len) in &reqs {
                        direct.read_exact_at(&mut pread_buf[..len], off).unwrap();
                        pread_xor ^= pread_buf[0] ^ pread_buf[len - 1];
                    }
                    pread_ms.push(t0.elapsed().as_secs_f64() * 1_000.0);

                    let t1 = Instant::now();
                    let mut uring_xor = 0u8;
                    let errs = reader
                        .read_batch_with(&direct, &reqs, |_idx, bytes| {
                            uring_xor ^= bytes[0] ^ bytes[bytes.len() - 1];
                            Ok(())
                        })
                        .unwrap();
                    uring_ms.push(t1.elapsed().as_secs_f64() * 1_000.0);
                    assert!(errs.is_empty(), "item errs blk={blk} qd={qd}: {errs:?}");
                    assert_eq!(pread_xor, uring_xor, "xor parity blk={blk} qd={qd}");
                }
                let p_p50 = pct(&mut pread_ms, 50).max(1e-6);
                let p_p99 = pct(&mut pread_ms, 99);
                let u_p50 = pct(&mut uring_ms, 50).max(1e-6);
                let u_p99 = pct(&mut uring_ms, 99);
                let total_mib = ((qd * blk) as f64) / (1024.0 * 1024.0);
                let p_mbs = total_mib / (p_p50 / 1_000.0);
                let u_mbs = total_mib / (u_p50 / 1_000.0);
                let p_iops = (qd as f64) / (p_p50 / 1_000.0);
                let u_iops = (qd as f64) / (u_p50 / 1_000.0);
                println!(
                    "BENCH blk={blk} qd={qd} pread_p50_ms={p_p50:.3} pread_p99_ms={p_p99:.3} pread_mbs={p_mbs:.1} pread_iops={p_iops:.0} uring_p50_ms={u_p50:.3} uring_p99_ms={u_p99:.3} uring_mbs={u_mbs:.1} uring_iops={u_iops:.0}"
                );
            }
        }
    }
}
