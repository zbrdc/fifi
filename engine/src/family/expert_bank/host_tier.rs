//! The host tier above the bank: an O_DIRECT ring and the LRU that governs
//! the resident spare places.
//!
//! The bank's [`ReplaceOnMissLru`](policy::ReplaceOnMissLru) decides which
//! expert a device SLOT holds; this module is the second, host-side level:
//! which expert each resident host PLACE holds (the LRU here), and how a
//! miss that no host place holds reaches RAM at all (the ring). The ring
//! stages aligned spans of the pack straight into pinned host memory, so
//! the kernel page cache never holds a second copy of expert bytes and the
//! admission budget stays honest.
//!
//! The ring never allocates: the caller hands it the pinned slot memory
//! (`cudaHostAlloc` on the CUDA path, leaked for the process lifetime like
//! every other bank owner), because a plain-`alloc` buffer is neither
//! pinned nor registered and an async H2D from it would not be truly
//! async. Records are read as ALIGNED SPANS — offset rounded down, end
//! rounded up to the sector — so files are never required to pad records;
//! the exact bytes are then placed where the record layout wants them.

use std::cell::Cell;
use std::fs::File;
use std::io;
use std::num::{NonZeroU64, NonZeroUsize};
// Every read_at call site here is Linux-gated (the shared retry loop in
// weights::expert_store carries the trait itself); the import must match
// or non-Linux clippy fails it as unused.
#[cfg(target_os = "linux")]
use std::os::unix::fs::FileExt;
// O_DIRECT exists only on Linux; the trait import must match the cfg on
// custom_flags below or non-Linux clippy fails it as unused.
#[cfg(target_os = "linux")]
use std::os::unix::fs::OpenOptionsExt;
use std::path::Path;

/// The alignment every direct read here is measured against: 4096, the
/// atomic write unit of modern drives and the interface alignment NVMe and
/// ext4 both accept.
pub(crate) const SECTOR: u64 = 4096;

/// Environment switch for experimental opt-in `O_DIRECT` / `F_NOCACHE` on mutable Honeycomb and
/// dormant-stage NVMe spill slabs (`0`/`false`/`off`/`no` explicit rollback, `1`/`true`/`on`/`yes`
/// opt-in with runtime alignment discovery and structured buffered fallback, unset/`auto`
/// default-off experimental).
pub(crate) const HONEYCOMB_NVME_DIRECT_IO_VAR: &str = "FIFI_HONEYCOMB_NVME_DIRECT_IO";

/// Linux `STATX_DIO_READ_ALIGN` mask bit (Linux 6.14+, `<linux/stat.h>`).
#[cfg(target_os = "linux")]
const STATX_DIO_READ_ALIGN_MASK: u32 = 0x0002_0000;

/// Operator override state for spill-slab direct I/O.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DirectIoEnvOverride {
    Auto,
    ForceDirect,
    ForceBuffered,
}

/// Model-tier and host-memory inputs guiding automatic `FIFI_HONEYCOMB_NVME_DIRECT_IO`
/// selection (`env_override.unwrap_or(qualified_default)`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct HoneycombDirectIoPolicyInput {
    /// True when executing on verified discrete-GPU Linux local-NVMe hardware (`!integrated`).
    pub(crate) hardware_qualified: bool,
    /// True when `TierPlan` / `StepKvTierPlan` / host admission indicates active host-RAM pressure
    /// or non-trivial NVMe cold-tier spill where OS page-cache double-buffering harms headroom.
    pub(crate) host_pressure_or_nvme_spill: bool,
    /// Conservative automatic qualification gate (remains `false` until cold-page-cache A/B + C5
    /// combined-stack hardware evidence qualifies automatic activation).
    pub(crate) promotion_qualified: bool,
}

impl HoneycombDirectIoPolicyInput {
    #[allow(dead_code)]
    pub(crate) const fn auto_direct_eligible(self) -> bool {
        self.promotion_qualified && self.hardware_qualified && self.host_pressure_or_nvme_spill
    }
}

/// Operator request state for spill-slab direct I/O.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum DirectIoRequest {
    /// Unset or `auto`: remains default-off experimental until independently qualified.
    #[default]
    DefaultOff,
    /// Explicit opt-in (`1`/`true`/`on`/`yes`): probe filesystem direct-I/O alignment and fall
    /// back cleanly to buffered I/O with a structured reason if unsupported.
    OptIn,
    /// Explicit rollback (`0`/`false`/`off`/`no`): force buffered I/O.
    ForceBuffered,
}

/// Parses [`HONEYCOMB_NVME_DIRECT_IO_VAR`] into tri-state override semantics.
pub(crate) fn direct_io_env_override_from_raw(
    raw: Option<&str>,
) -> Result<DirectIoEnvOverride, crate::EngError> {
    let Some(v) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(DirectIoEnvOverride::Auto);
    };
    if v.eq_ignore_ascii_case("auto") {
        return Ok(DirectIoEnvOverride::Auto);
    }
    match crate::env_switch::parse_bool_word_yes_no(v) {
        Some(true) => Ok(DirectIoEnvOverride::ForceDirect),
        Some(false) => Ok(DirectIoEnvOverride::ForceBuffered),
        None => Err(crate::EngError::BadRequest(format!(
            "{HONEYCOMB_NVME_DIRECT_IO_VAR} accepts auto, 1/true/on/yes, or 0/false/off/no; got {v:?}"
        ))),
    }
}

/// Reads [`HONEYCOMB_NVME_DIRECT_IO_VAR`] into tri-state override semantics.
#[allow(dead_code)]
pub(crate) fn direct_io_env_override_from_env() -> Result<DirectIoEnvOverride, crate::EngError> {
    match std::env::var(HONEYCOMB_NVME_DIRECT_IO_VAR) {
        Ok(v) => direct_io_env_override_from_raw(Some(&v)),
        Err(std::env::VarError::NotPresent) => Ok(DirectIoEnvOverride::Auto),
        Err(std::env::VarError::NotUnicode(_)) => Err(crate::EngError::BadRequest(format!(
            "{HONEYCOMB_NVME_DIRECT_IO_VAR} contains invalid UTF-8"
        ))),
    }
}

/// Resolves [`DirectIoRequest`] via tri-state override and `TierPlan`-informed capability policy.
#[allow(dead_code)]
pub(crate) fn resolve_direct_io_request_with_policy(
    raw: Option<&str>,
    policy: HoneycombDirectIoPolicyInput,
) -> Result<DirectIoRequest, crate::EngError> {
    match direct_io_env_override_from_raw(raw)? {
        DirectIoEnvOverride::ForceDirect => Ok(DirectIoRequest::OptIn),
        DirectIoEnvOverride::ForceBuffered => Ok(DirectIoRequest::ForceBuffered),
        DirectIoEnvOverride::Auto => Ok(if policy.auto_direct_eligible() {
            DirectIoRequest::OptIn
        } else {
            DirectIoRequest::DefaultOff
        }),
    }
}

/// Parses [`HONEYCOMB_NVME_DIRECT_IO_VAR`] with tri-state fail-closed semantics:
/// `None` / `"auto"` -> [`DirectIoRequest::DefaultOff`], truthy -> [`DirectIoRequest::OptIn`],
/// falsy -> [`DirectIoRequest::ForceBuffered`], unrecognized -> `Err(EngError::BadRequest)`.
pub(crate) fn direct_io_request_from_raw(
    raw: Option<&str>,
) -> Result<DirectIoRequest, crate::EngError> {
    match direct_io_env_override_from_raw(raw)? {
        DirectIoEnvOverride::Auto => Ok(DirectIoRequest::DefaultOff),
        DirectIoEnvOverride::ForceDirect => Ok(DirectIoRequest::OptIn),
        DirectIoEnvOverride::ForceBuffered => Ok(DirectIoRequest::ForceBuffered),
    }
}

/// Reads [`HONEYCOMB_NVME_DIRECT_IO_VAR`] from the process environment (fail-closed on invalid
/// tokens).
pub(crate) fn direct_io_request_from_env() -> Result<DirectIoRequest, crate::EngError> {
    match std::env::var(HONEYCOMB_NVME_DIRECT_IO_VAR) {
        Ok(v) => direct_io_request_from_raw(Some(&v)),
        Err(std::env::VarError::NotPresent) => Ok(DirectIoRequest::DefaultOff),
        Err(std::env::VarError::NotUnicode(_)) => Err(crate::EngError::BadRequest(format!(
            "{HONEYCOMB_NVME_DIRECT_IO_VAR} contains invalid UTF-8"
        ))),
    }
}

/// Independently represented direct-I/O alignment constraints queried from the kernel/filesystem.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DirectIoAlignment {
    /// Required memory-buffer pointer alignment in bytes (`stx_dio_mem_align` or probed).
    pub(crate) mem_align_bytes: usize,
    /// Required file-offset and transfer-length alignment for direct reads (`stx_dio_read_offset_align`
    /// when reported by Linux 6.14+, otherwise `stx_dio_offset_align` or probed).
    pub(crate) read_offset_align_bytes: u64,
    /// Required file-offset and transfer-length alignment for direct writes (`stx_dio_offset_align`
    /// or probed).
    pub(crate) write_offset_align_bytes: u64,
    /// Filesystem preferred block size (`st_blksize` / `stx_blksize`).
    pub(crate) fs_block_size_bytes: u64,
}

impl DirectIoAlignment {
    /// Unaligned buffered-I/O geometry (`1`-byte alignment, `fs_block_size_bytes` informational).
    pub(crate) const fn buffered(fs_block_size_bytes: u64) -> Self {
        Self {
            mem_align_bytes: 1,
            read_offset_align_bytes: 1,
            write_offset_align_bytes: 1,
            fs_block_size_bytes,
        }
    }

    /// Least common multiple of read and write offset alignments so fixed-stride slab offsets
    /// satisfy both direct-read and direct-write alignment simultaneously. Returns `None` on
    /// `u64` overflow so callers fail closed to buffered fallback rather than using a non-multiple.
    pub(crate) fn stride_align_bytes(&self) -> Option<u64> {
        fn gcd(mut a: u64, mut b: u64) -> u64 {
            while b != 0 {
                let r = a % b;
                a = b;
                b = r;
            }
            a.max(1)
        }
        let r = self.read_offset_align_bytes.max(1);
        let w = self.write_offset_align_bytes.max(1);
        let g = gcd(r, w);
        (r / g).checked_mul(w)
    }
}

/// Checked round-up of `n` to a multiple of `align` (`align >= 1`).
pub(crate) fn align_up_checked_u64(n: u64, align: u64) -> Option<u64> {
    let a = align.max(1);
    let rem = n % a;
    if rem == 0 {
        Some(n)
    } else {
        n.checked_add(a - rem)
    }
}

/// Checked round-up of `n` to a multiple of `align` (`align >= 1`).
pub(crate) fn align_up_checked_usize(n: usize, align: u64) -> Option<usize> {
    let aligned = align_up_checked_u64(n as u64, align)?;
    usize::try_from(aligned).ok()
}

/// Provenance of the active direct-I/O alignment geometry.
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DirectIoAlignSource {
    /// Reported directly by Linux `statx(STATX_DIOALIGN)` (and `STATX_DIO_READ_ALIGN` when set).
    StatxDioAlign,
    /// Verified empirically via aligned probe write/read when `STATX_DIOALIGN` was unavailable.
    ProbeVerified,
    /// Apple `F_NOCACHE` uncached descriptor (no strict Linux `O_DIRECT` alignment constraint).
    AppleNoCache,
    /// Buffered page-cache I/O fallback.
    FallbackBuffered,
}

impl DirectIoAlignSource {
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::StatxDioAlign => "statx_dioalign",
            Self::ProbeVerified => "probe_verified",
            Self::AppleNoCache => "apple_nocache",
            Self::FallbackBuffered => "fallback_buffered",
        }
    }
}

/// Discoverable, machine-readable reason why a spill slab is using buffered I/O instead of direct
/// I/O.
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DirectIoFallbackReason {
    /// Unset or `auto` while `FIFI_HONEYCOMB_NVME_DIRECT_IO` remains default-off experimental.
    ExperimentalDefaultOff,
    /// TierPlan/host-memory headroom policy selected buffered page-cache I/O.
    PolicyBuffered,
    /// Explicitly rolled back via `FIFI_HONEYCOMB_NVME_DIRECT_IO=0|false|off|no`.
    DisabledByOperator,
    /// Target OS has no supported direct-I/O / uncached descriptor contract.
    UnsupportedPlatform,
    /// Opening the slab with `O_DIRECT` / `F_NOCACHE` was refused by the filesystem or kernel.
    FilesystemRefused,
    /// Runtime alignment probe write/read failed on all candidate alignments.
    AlignmentProbeFailed,
    /// Aligning the caller's slot stride overflowed address/size bounds.
    UnalignedGeometry,
}

impl DirectIoFallbackReason {
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::ExperimentalDefaultOff => "experimental_default_off",
            Self::PolicyBuffered => "policy_buffered",
            Self::DisabledByOperator => "disabled_by_operator",
            Self::UnsupportedPlatform => "unsupported_platform",
            Self::FilesystemRefused => "filesystem_refused",
            Self::AlignmentProbeFailed => "alignment_probe_failed",
            Self::UnalignedGeometry => "unaligned_geometry",
        }
    }
}

/// Runtime direct-I/O capability and fallback report for a spill slab.
///
/// `O_DIRECT` / `F_NOCACHE` bypasses the OS page cache only and **never** establishes durability;
/// durable metadata/object commits still require explicit `sync_data` / `fsync_dir`.
#[allow(dead_code)]
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct DirectIoProbeReport {
    pub(crate) active: bool,
    /// Explicit invariant reminder: direct I/O bypasses page cache only and does not imply `fsync`.
    pub(crate) direct_io_is_not_durable: bool,
    pub(crate) alignment: DirectIoAlignment,
    pub(crate) filesystem: Option<String>,
    pub(crate) source: DirectIoAlignSource,
    pub(crate) fallback_reason: Option<DirectIoFallbackReason>,
}

impl DirectIoProbeReport {
    pub(crate) fn buffered(
        fs_block_size_bytes: u64,
        filesystem: Option<String>,
        reason: DirectIoFallbackReason,
    ) -> Self {
        Self {
            active: false,
            direct_io_is_not_durable: true,
            alignment: DirectIoAlignment::buffered(fs_block_size_bytes),
            filesystem,
            source: DirectIoAlignSource::FallbackBuffered,
            fallback_reason: Some(reason),
        }
    }

    /// Emits a bounded, allowlist-compliant lifecycle trace event (and a single operator banner
    /// line when `FIFI_HONEYCOMB_NVME_DIRECT_IO` was explicitly opted into) describing the active
    /// or fallback NVMe spill I/O mode.
    pub(crate) fn emit_open_trace(
        &self,
        resource: &'static str,
        req: DirectIoRequest,
        logical_stride_bytes: usize,
        aligned_stride_bytes: usize,
    ) {
        let mode = if self.active { "direct_io" } else { "buffered" };
        let outcome = if self.active {
            "active"
        } else {
            "fallback_buffered"
        };
        let reason = self
            .fallback_reason
            .map_or("direct_io_active", DirectIoFallbackReason::as_str);
        tracing::info!(
            operation = "nvme_spill_open",
            resource = resource,
            tier = "nvme",
            mode = mode,
            source = self.source.as_str(),
            outcome = outcome,
            reason = reason,
            bytes = aligned_stride_bytes as u64,
            "opened honeycomb NVMe spill slab"
        );
        #[cfg(not(test))]
        if self.active || req == DirectIoRequest::OptIn {
            eprintln!(
                "honeycomb nvme ({resource}): mode={mode} source={} reason={reason} fs={} mem_align={} read_align={} write_align={} stride={}->{}",
                self.source.as_str(),
                self.filesystem.as_deref().unwrap_or("unknown"),
                self.alignment.mem_align_bytes,
                self.alignment.read_offset_align_bytes,
                self.alignment.write_offset_align_bytes,
                logical_stride_bytes,
                aligned_stride_bytes,
            );
        }
        #[cfg(test)]
        let _ = (req, logical_stride_bytes);
    }
}

/// Mutually distinct physical storage accounting for a spill slab.
///
/// Never equates `apparent_file_bytes - logical_payload_bytes` with `reclaimable_bytes`:
/// reclamation requires unfenced, non-active-writer trailing free slots eligible for truncation.
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct SlabPhysicalAccounting {
    /// Sum of unpadded KV payload bytes across currently live slots.
    pub(crate) logical_payload_bytes: u64,
    /// Sum of aligned slot extents across currently live slots (`live_slots * aligned_stride`).
    pub(crate) aligned_extent_bytes: u64,
    /// Internal slot padding overhead across live slots (`aligned_extent_bytes - logical_payload_bytes`).
    pub(crate) padding_overhead_bytes: u64,
    /// Apparent file size (`st_size` or `high_water_slots * aligned_stride`).
    pub(crate) apparent_file_bytes: u64,
    /// Actual filesystem-allocated physical blocks (`st_blocks * 512` on Unix, else apparent size).
    pub(crate) physical_allocated_bytes: u64,
    /// Outstanding uncommitted write reservations held in `SharedDiskBudget`.
    pub(crate) in_flight_reservation_bytes: u64,
    /// Strictly unfenced, non-active-writer trailing free-slot bytes eligible for `set_len` shrink.
    pub(crate) reclaimable_bytes: u64,
}

impl SlabPhysicalAccounting {
    /// Combines two disjoint Honeycomb slab accounting snapshots (saturating per bucket).
    pub(crate) fn saturating_add(self, rhs: Self) -> Self {
        Self {
            logical_payload_bytes: self
                .logical_payload_bytes
                .saturating_add(rhs.logical_payload_bytes),
            aligned_extent_bytes: self
                .aligned_extent_bytes
                .saturating_add(rhs.aligned_extent_bytes),
            padding_overhead_bytes: self
                .padding_overhead_bytes
                .saturating_add(rhs.padding_overhead_bytes),
            apparent_file_bytes: self
                .apparent_file_bytes
                .saturating_add(rhs.apparent_file_bytes),
            physical_allocated_bytes: self
                .physical_allocated_bytes
                .saturating_add(rhs.physical_allocated_bytes),
            in_flight_reservation_bytes: self
                .in_flight_reservation_bytes
                .saturating_add(rhs.in_flight_reservation_bytes),
            reclaimable_bytes: self.reclaimable_bytes.saturating_add(rhs.reclaimable_bytes),
        }
    }
}

/// Queries `(apparent_st_size, physical_st_blocks_bytes)` for `file` from OS metadata.
#[cfg(unix)]
pub(crate) fn query_file_footprint(file: &File, fallback_apparent: u64) -> (u64, u64) {
    use std::os::unix::fs::MetadataExt;
    match file.metadata() {
        Ok(meta) => (meta.size(), meta.blocks().saturating_mul(512)),
        Err(_) => (fallback_apparent, fallback_apparent),
    }
}

/// Zero-unsafe dynamically aligned staging buffer for direct I/O (`O_DIRECT` requires buffer
/// pointers aligned to `mem_align_bytes`, whereas a plain `Vec<u8>` only guarantees alignment 1).
#[derive(Clone, Debug)]
pub(crate) struct AlignedIoBuffer {
    raw: Vec<u8>,
    align: usize,
    head: usize,
    len: usize,
}

impl Default for AlignedIoBuffer {
    fn default() -> Self {
        Self::with_alignment(SECTOR as usize)
    }
}

impl AlignedIoBuffer {
    /// Creates an empty aligned buffer targeting `align`-byte pointer alignment (`align >= 1`).
    pub(crate) fn with_alignment(align: usize) -> Self {
        Self {
            raw: Vec::new(),
            align: align.max(1),
            head: 0,
            len: 0,
        }
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn alignment(&self) -> usize {
        self.align
    }

    /// Returns a `bytes`-long mutable slice whose start pointer is a multiple of `self.align`,
    /// growing `self.raw` only when needed.
    pub(crate) fn window_mut(&mut self, bytes: usize) -> &mut [u8] {
        let align = self.align.max(1);
        let need = bytes.saturating_add(align.saturating_sub(1));
        if self.raw.len() < need {
            self.raw.resize(need, 0);
        }
        let addr = self.raw.as_ptr() as usize;
        let head = if align <= 1 {
            0
        } else {
            (align - (addr % align)) % align
        };
        self.head = head;
        self.len = bytes;
        &mut self.raw[head..head + bytes]
    }

    /// Returns the active aligned window previously initialized via [`Self::window_mut`].
    #[cfg_attr(not(any(target_os = "linux", test)), allow(dead_code))]
    pub(crate) fn as_slice(&self) -> &[u8] {
        &self.raw[self.head..self.head + self.len]
    }
}

/// Writes `bytes` completely at `offset` via `pwrite`, retrying on `EINTR`.
#[cfg(unix)]
pub(crate) fn write_all_at_retry(file: &File, mut offset: u64, mut bytes: &[u8]) -> io::Result<()> {
    use std::os::unix::fs::FileExt as UnixFileExt;
    while !bytes.is_empty() {
        match file.write_at(bytes, offset) {
            Ok(0) => {
                return Err(io::Error::new(
                    io::ErrorKind::WriteZero,
                    "zero-byte write_at to NVMe spill slab",
                ));
            }
            Ok(n) => {
                offset = offset.checked_add(n as u64).ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidInput, "write_at offset overflow")
                })?;
                bytes = &bytes[n..];
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

/// Reads at least `min_bytes` (up to `buf.len()`) starting at `offset` via `pread`, retrying on
/// `EINTR`.
///
/// For direct I/O (`O_DIRECT`), callers supply an aligned buffer of length `>= min_bytes` and stop
/// once `done >= min_bytes` so a short trailing file never loops into past-EOF unaligned reads.
#[cfg(unix)]
pub(crate) fn read_at_least_retry(
    file: &File,
    mut offset: u64,
    buf: &mut [u8],
    min_bytes: usize,
) -> io::Result<usize> {
    use std::os::unix::fs::FileExt as UnixFileExt;
    if min_bytes > buf.len() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "read_at_least_retry min_bytes exceeds buffer length",
        ));
    }
    let mut done = 0usize;
    while done < min_bytes {
        match file.read_at(&mut buf[done..], offset) {
            Ok(0) => {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "unexpected EOF reading NVMe spill slab",
                ));
            }
            Ok(n) => {
                done += n;
                offset = offset.checked_add(n as u64).ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidInput, "read_at offset overflow")
                })?;
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(done)
}

/// Queries the kernel for exact direct-I/O alignment constraints on `file` via Linux
/// `statx(STATX_DIOALIGN | STATX_DIO_READ_ALIGN)`.
#[cfg(target_os = "linux")]
pub(crate) fn query_direct_io_alignment(
    file: &File,
) -> Option<(DirectIoAlignment, DirectIoAlignSource)> {
    use rustix::fs::{AtFlags, StatxFlags};
    let mask = StatxFlags::DIOALIGN
        | StatxFlags::BASIC_STATS
        | StatxFlags::from_bits_retain(STATX_DIO_READ_ALIGN_MASK);
    let stx = rustix::fs::statx(file, "", AtFlags::EMPTY_PATH, mask).ok()?;
    let fs_blk = u64::from(stx.stx_blksize).max(512);
    if (stx.stx_mask & StatxFlags::DIOALIGN.bits()) != 0
        && stx.stx_dio_mem_align > 0
        && stx.stx_dio_offset_align > 0
    {
        let write_align = u64::from(stx.stx_dio_offset_align);
        let read_align = if (stx.stx_mask & STATX_DIO_READ_ALIGN_MASK) != 0
            && stx.stx_dio_read_offset_align > 0
        {
            u64::from(stx.stx_dio_read_offset_align)
        } else {
            write_align
        };
        return Some((
            DirectIoAlignment {
                mem_align_bytes: stx.stx_dio_mem_align as usize,
                read_offset_align_bytes: read_align,
                write_offset_align_bytes: write_align,
                fs_block_size_bytes: fs_blk,
            },
            DirectIoAlignSource::StatxDioAlign,
        ));
    }
    None
}

#[cfg(target_os = "linux")]
fn probe_direct_rw_candidate(
    direct_file: &File,
    truncate_fd: &File,
    align: DirectIoAlignment,
) -> bool {
    let Some(stride) = align.stride_align_bytes() else {
        return false;
    };
    let probe_len = usize::try_from(stride).unwrap_or(0);
    if probe_len == 0 || probe_len > 65_536 {
        return false;
    }
    let mut wbuf = AlignedIoBuffer::with_alignment(align.mem_align_bytes);
    let wslice = wbuf.window_mut(probe_len);
    for (i, b) in wslice.iter_mut().enumerate() {
        *b = ((i.wrapping_mul(31)) ^ 0xA5) as u8;
    }
    let write_ok = write_all_at_retry(direct_file, 0, wslice).is_ok();
    let mut rbuf = AlignedIoBuffer::with_alignment(align.mem_align_bytes);
    let rslice = rbuf.window_mut(probe_len);
    let read_ok = write_ok && read_at_least_retry(direct_file, 0, rslice, probe_len).is_ok();
    let mut matched = read_ok && rslice == wbuf.as_slice();
    // When read alignment is strictly smaller than write alignment, independently verify a
    // `read_offset_align_bytes`-length direct read succeeds before committing to that geometry.
    let rlen = usize::try_from(align.read_offset_align_bytes).unwrap_or(0);
    if matched && rlen > 0 && rlen < probe_len {
        let mut rsmall = AlignedIoBuffer::with_alignment(align.mem_align_bytes);
        let small_slice = rsmall.window_mut(rlen);
        matched = read_at_least_retry(direct_file, 0, small_slice, rlen).is_ok()
            && small_slice == &wbuf.as_slice()[..rlen];
    }
    let truncated_ok = truncate_fd.set_len(0).is_ok();
    matched && truncated_ok
}

/// Opens a direct-I/O handle on a freshly created, empty mutable spill slab at `path` when
/// `request == DirectIoRequest::OptIn`, dynamically querying kernel alignment constraints and
/// verifying them with a live write/readback probe before truncating back to 0.
///
/// Enforces fail-closed invariants before any write-probe:
/// - `existing_fd` must be a regular file of length `0` (immutable checkpoints and populated slabs
///   are never modified and cleanly fall back to buffered I/O).
/// - The reopened `O_DIRECT` / `F_NOCACHE` descriptor must match `existing_fd`'s `(st_dev, st_ino)`
///   identity, closing path-swap TOCTOU races.
///
/// Immutable checkpoint weight shards must never pass through this write-probe path; they use
/// read-only [`open_direct`].
#[cfg(unix)]
pub(crate) fn open_slab_direct_rw(
    path: &Path,
    existing_fd: &File,
    request: DirectIoRequest,
) -> (Option<File>, DirectIoProbeReport) {
    use std::os::unix::fs::MetadataExt;
    let existing_meta = existing_fd.metadata().ok();
    let fs_blk = existing_meta
        .as_ref()
        .map(|m| m.blksize().max(512))
        .unwrap_or(SECTOR);
    let fs_name = filesystem_of(path);
    match request {
        DirectIoRequest::DefaultOff => {
            return (
                None,
                DirectIoProbeReport::buffered(
                    fs_blk,
                    fs_name,
                    DirectIoFallbackReason::ExperimentalDefaultOff,
                ),
            );
        }
        DirectIoRequest::ForceBuffered => {
            return (
                None,
                DirectIoProbeReport::buffered(
                    fs_blk,
                    fs_name,
                    DirectIoFallbackReason::DisabledByOperator,
                ),
            );
        }
        DirectIoRequest::OptIn => {}
    }
    let Some(existing_meta) = existing_meta else {
        return (
            None,
            DirectIoProbeReport::buffered(
                fs_blk,
                fs_name,
                DirectIoFallbackReason::FilesystemRefused,
            ),
        );
    };
    if !existing_meta.is_file() || existing_meta.len() != 0 {
        return (
            None,
            DirectIoProbeReport::buffered(
                fs_blk,
                fs_name,
                DirectIoFallbackReason::UnalignedGeometry,
            ),
        );
    }
    let same_inode = |candidate: &File| -> bool {
        candidate.metadata().is_ok_and(|m| {
            m.is_file() && m.dev() == existing_meta.dev() && m.ino() == existing_meta.ino()
        })
    };
    #[cfg(target_os = "linux")]
    {
        let open_res = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .custom_flags((OFlags::DIRECT | OFlags::NOFOLLOW).bits() as i32)
            .open(path);
        let Ok(direct_file) = open_res else {
            return (
                None,
                DirectIoProbeReport::buffered(
                    fs_blk,
                    fs_name,
                    DirectIoFallbackReason::FilesystemRefused,
                ),
            );
        };
        if !same_inode(&direct_file) {
            return (
                None,
                DirectIoProbeReport::buffered(
                    fs_blk,
                    fs_name,
                    DirectIoFallbackReason::FilesystemRefused,
                ),
            );
        }
        let mut candidates: Vec<(DirectIoAlignment, DirectIoAlignSource)> = Vec::new();
        if let Some((statx_align, src)) = query_direct_io_alignment(&direct_file) {
            candidates.push((statx_align, src));
        }
        for cand in [fs_blk, 4096, 8192, 16384, 512] {
            if cand == 0 || !cand.is_power_of_two() {
                continue;
            }
            let a = DirectIoAlignment {
                mem_align_bytes: cand as usize,
                read_offset_align_bytes: cand,
                write_offset_align_bytes: cand,
                fs_block_size_bytes: fs_blk,
            };
            if !candidates.iter().any(|(existing, _)| *existing == a) {
                candidates.push((a, DirectIoAlignSource::ProbeVerified));
            }
        }
        for (align, source) in candidates {
            if probe_direct_rw_candidate(&direct_file, existing_fd, align) {
                return (
                    Some(direct_file),
                    DirectIoProbeReport {
                        active: true,
                        direct_io_is_not_durable: true,
                        alignment: align,
                        filesystem: fs_name,
                        source,
                        fallback_reason: None,
                    },
                );
            }
        }
        (
            None,
            DirectIoProbeReport::buffered(
                fs_blk,
                fs_name,
                DirectIoFallbackReason::AlignmentProbeFailed,
            ),
        )
    }
    #[cfg(target_vendor = "apple")]
    {
        use std::os::unix::fs::OpenOptionsExt;
        let open_res = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .custom_flags(rustix::fs::OFlags::NOFOLLOW.bits() as i32)
            .open(path);
        match open_res {
            Ok(file) if same_inode(&file) && rustix::fs::fcntl_nocache(&file, true).is_ok() => (
                Some(file),
                DirectIoProbeReport {
                    active: true,
                    direct_io_is_not_durable: true,
                    alignment: DirectIoAlignment::buffered(fs_blk),
                    filesystem: fs_name,
                    source: DirectIoAlignSource::AppleNoCache,
                    fallback_reason: None,
                },
            ),
            _ => (
                None,
                DirectIoProbeReport::buffered(
                    fs_blk,
                    fs_name,
                    DirectIoFallbackReason::FilesystemRefused,
                ),
            ),
        }
    }
    #[cfg(not(any(target_os = "linux", target_vendor = "apple")))]
    {
        let _ = same_inode;
        (
            None,
            DirectIoProbeReport::buffered(
                fs_blk,
                fs_name,
                DirectIoFallbackReason::UnsupportedPlatform,
            ),
        )
    }
}

/// The direct-read open flag comes from rustix's per-target tables:
/// the numeric `O_DIRECT` value differs between Linux archs (x86_64
/// 0o040000, aarch64 0o200000), so no literal is written here. The
/// engine's CUDA paths are Linux-only, and this alias exists only for
/// them.
#[cfg(target_os = "linux")]
use rustix::fs::OFlags;

/// The filesystem type holding `path`, by longest mount-point prefix of
/// `/proc/self/mounts` — the name the refusal carries so an O_DIRECT
/// rejection on tmpfs says tmpfs instead of a bare errno.
pub(crate) fn filesystem_of(path: &Path) -> Option<String> {
    let mounts = std::fs::read_to_string("/proc/self/mounts").ok()?;
    let absolute = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    let mut best: Option<(usize, String)> = None;
    for line in mounts.lines() {
        let mut fields = line.split_whitespace();
        let (_dev, mount_point, fs_type) = (fields.next()?, fields.next()?, fields.next()?);
        let mount_point = Path::new(mount_point);
        if absolute.starts_with(mount_point) {
            let len = mount_point.as_os_str().len();
            if best.as_ref().is_none_or(|&(prev, _)| len > prev) {
                best = Some((len, fs_type.to_string()));
            }
        }
    }
    best.map(|(_, fs_type)| fs_type)
}

/// Opens a pack file for direct reads and PROBES it with one aligned
/// sector read, so a filesystem that silently refuses O_DIRECT (tmpfs
/// answers EINVAL) is caught here, at open, with the path and the
/// filesystem named — never mid-decode. Refusing is the only failure
/// mode: the caller's plan falls to the next valid tier or stops, it
/// never routes expert bytes through the page cache by accident.
pub(crate) fn open_direct(path: &Path) -> io::Result<File> {
    #[cfg(target_os = "linux")]
    {
        let file = std::fs::OpenOptions::new()
            .read(true)
            .custom_flags((OFlags::DIRECT).bits() as i32)
            .open(path)
            .map_err(|error| {
                io::Error::new(
                    error.kind(),
                    format!(
                        "O_DIRECT refused on {path:?} (filesystem {}): {error}",
                        filesystem_of(path).as_deref().unwrap_or("unknown")
                    ),
                )
            })?;
        // The probe: a sector sub-slice of a 2*SECTOR box is always
        // sector-aligned in memory, without unsafe alignment tricks.
        let mut box_ = vec![0u8; 2 * SECTOR as usize].into_boxed_slice();
        let start = SECTOR as usize - (box_.as_ptr() as usize % SECTOR as usize);
        let probe = &mut box_[start..start + SECTOR as usize];
        file.read_at(probe, 0).map_err(|error| {
            io::Error::new(
                error.kind(),
                format!("the O_DIRECT probe read on {path:?} failed: {error}"),
            )
        })?;
        Ok(file)
    }
    #[cfg(not(target_os = "linux"))]
    {
        // A missing file still reports NotFound, so callers that tell a missing pack file from a
        // refusing filesystem see the same kinds on every platform.
        std::fs::metadata(path)?;
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "the O_DIRECT ring is Linux-only",
        ))
    }
}

/// Rounds `n` down to a multiple of [`SECTOR`].
pub(crate) fn align_down_sector(n: u64) -> u64 {
    n / SECTOR * SECTOR
}

/// Rounds `n` up to a multiple of [`SECTOR`].
pub(crate) fn align_up_sector(n: u64) -> u64 {
    n.div_ceil(SECTOR) * SECTOR
}

/// The aligned span a direct read of `len` bytes at `offset` must cover:
/// `(start, total)`, with the start rounded down and the end rounded up to
/// the sector. The record's exact bytes sit at `offset - start` inside the
/// span.
pub(crate) fn aligned_span(offset: u64, len: u64) -> (u64, u64) {
    let start = align_down_sector(offset);
    (start, align_up_sector(offset + len) - start)
}

/// A pinned slot handle. Freed by [`ODirectRing::release`], which only the
/// completion of the slot's recorded copy fence may call; never outlives
/// the ring because it is only handed out by the ring's free list.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Slot(pub(crate) usize);

/// The copy-completion fence recorded at `begin_copy`. The ring stays
/// CUDA-free: it only asks whether the copy has completed, so no caller
/// promise can free a slot the device is still writing — the CUDA side
/// implements this with an event query.
pub(crate) trait CopyFence: Send + Sync {
    fn is_complete(&self) -> bool;
}

/// The already-complete fence for the synchronous copy path in TESTS:
/// production records a real fence (the CUDA event query); a
/// always-complete default in shipped code would defeat the fence.
#[cfg(test)]
pub(crate) struct ImmediateFence;
#[cfg(test)]
impl CopyFence for ImmediateFence {
    fn is_complete(&self) -> bool {
        true
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SlotState {
    /// On the free list.
    Free,
    /// Acquired; spans may be staged and the record assembled.
    Reading,
    /// The record is complete and the H2D copy is in flight; the slot
    /// returns to the free list only when the copy's event completes.
    Copying,
}

/// The O_DIRECT ring: `slots` slots of `slot_span` bytes each inside
/// caller-pinned memory. A slot walks Free → Reading → Copying → Free with
/// checked transitions: acquire hands out Free slots only, `stage_span`
/// and `place` are refused outside Reading, `begin_copy` arms the H2D
/// phase and records the slot's [`CopyFence`], and `release` frees the
/// slot only when that fence reports completion — queried inside release,
/// not promised by the caller. `abandon` returns a slot whose read failed,
/// before anything was armed. Nothing here knows about layers, experts or
/// record layouts; the pack reader owns that mapping.
pub(crate) struct ODirectRing {
    /// One sector-aligned span per slot, split at construction. `None`
    /// while the span is ON LOAN to a read pool's outside-the-lock read
    /// ([`Self::loan_span`]): the Option, not the type system, enforces the
    /// one-reader-per-slot rule, so a double loan is a runtime error, never
    /// undefined behavior.
    slots_mem: Vec<Option<&'static mut [u8]>>,
    slot_span: NonZeroU64,
    slots: NonZeroUsize,
    free: Vec<usize>,
    states: Vec<Cell<SlotState>>,
    fences: Vec<std::cell::RefCell<Option<std::sync::Arc<dyn CopyFence>>>>,
}

// SAFETY-free by construction: the memory is injected by the caller.
impl std::fmt::Debug for ODirectRing {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ODirectRing")
            .field("slots", &self.slots)
            .field("slot_span", &self.slot_span)
            .field("free", &self.free.len())
            .finish()
    }
}

impl ODirectRing {
    /// Gives the slots' memory back to a caller that pools it. A slot on loan is not returned.
    pub(crate) fn into_memory(self) -> Vec<&'static mut [u8]> {
        self.slots_mem.into_iter().flatten().collect()
    }

    /// Wraps `mem` — pinned by the caller — as `slots` slots of exactly
    /// `slot_span` bytes. `slot_span` must cover the worst-case record plus
    /// the worst-case staging spans the pack reader will issue (the reader
    /// sizes it); records are never required to be padded.
    pub(crate) fn new(
        slots: NonZeroUsize,
        slot_span: NonZeroU64,
        mem: &'static mut [u8],
    ) -> Result<Self, String> {
        let want = slots
            .get()
            .checked_mul(slot_span.get() as usize)
            .and_then(|bytes| u64::try_from(bytes).ok())
            .ok_or_else(|| "ring: slot bytes overflow".to_string())?;
        if mem.len() as u64 != want {
            return Err(format!(
                "ring: {slots} slots of {} bytes need {want} pinned bytes, the caller handed {}",
                slot_span.get(),
                mem.len()
            ));
        }
        // O_DIRECT reads land at `mem + slot*slot_span + stage_offset`, so
        // EVERY slot's buffer must be sector-aligned: the base pointer and
        // the slot stride both. Refuse here rather than fail per read.
        if !slot_span.get().is_multiple_of(SECTOR) {
            return Err(format!(
                "ring: the {slot_span}-byte slot span is not a multiple of the {SECTOR}-byte sector; O_DIRECT buffers must be sector-strided"
            ));
        }
        if !(mem.as_ptr() as usize).is_multiple_of(SECTOR as usize) {
            return Err(format!(
                "ring: the pinned memory is not {SECTOR}-byte aligned; O_DIRECT refuses it"
            ));
        }
        let free = (0..slots.get()).rev().collect();
        let states = (0..slots.get())
            .map(|_| Cell::new(SlotState::Free))
            .collect();
        let fences = (0..slots.get())
            .map(|_| std::cell::RefCell::new(None))
            .collect();
        let mut rest = mem;
        let mut slots_mem = Vec::with_capacity(slots.get());
        for _ in 0..slots.get() {
            let (span, tail) = rest.split_at_mut(slot_span.get() as usize);
            slots_mem.push(Some(span));
            rest = tail;
        }
        Ok(Self {
            slots_mem,
            slot_span,
            slots,
            free,
            states,
            fences,
        })
    }

    pub(crate) fn slots(&self) -> usize {
        self.slots.get()
    }

    /// One slot's span in bytes: the worst-case record plus staging.
    pub(crate) fn slot_span(&self) -> u64 {
        self.slot_span.get()
    }

    /// Total pinned bytes the ring covers: `slots * slot_span`, the figure
    /// the tier charges to its process budget.
    pub(crate) fn ring_bytes(&self) -> u64 {
        self.slot_span.get() * self.slots.get() as u64
    }

    fn state(&self, slot: Slot) -> Result<SlotState, String> {
        if slot.0 >= self.slots.get() {
            return Err(format!("ring: slot {} is outside the ring", slot.0));
        }
        Ok(self.states[slot.0].get())
    }

    /// Acquires the next free slot, in stream order; `None` when every
    /// slot is in flight and the caller must wait for a copy completion.
    pub(crate) fn acquire(&mut self) -> Option<Slot> {
        let slot = Slot(self.free.pop()?);
        self.states[slot.0].set(SlotState::Reading);
        Some(slot)
    }

    /// Arms the H2D phase and records the slot's copy fence: the record is
    /// assembled and the copy is about to be enqueued. Only the recorded
    /// fence's completion may `release`.
    pub(crate) fn begin_copy(
        &self,
        slot: Slot,
        fence: std::sync::Arc<dyn CopyFence>,
    ) -> Result<(), String> {
        match self.state(slot)? {
            SlotState::Reading => {
                self.states[slot.0].set(SlotState::Copying);
                *self.fences[slot.0].borrow_mut() = Some(fence);
                Ok(())
            }
            other => Err(format!(
                "ring: slot {} cannot begin its copy from {other:?}",
                slot.0
            )),
        }
    }

    /// Returns a slot to the free list — only the recorded fence's
    /// completion frees it: `release` queries the fence itself, so a
    /// caller's bare promise that the copy finished is not enough. An
    /// incomplete fence leaves the slot in `Copying` for a later release.
    pub(crate) fn release(&mut self, slot: Slot) -> Result<(), String> {
        match self.state(slot) {
            Ok(SlotState::Copying) => {
                let complete = self.fences[slot.0]
                    .borrow()
                    .as_ref()
                    .map(|fence| fence.is_complete())
                    .unwrap_or(false);
                if !complete {
                    return Err(format!(
                        "ring: slot {}'s copy fence is not complete; the device may still be writing it",
                        slot.0
                    ));
                }
                *self.fences[slot.0].borrow_mut() = None;
                self.states[slot.0].set(SlotState::Free);
                self.free.push(slot.0);
                Ok(())
            }
            Ok(other) => Err(format!(
                "ring: slot {} cannot be released from {other:?}; release follows the copy fence",
                slot.0
            )),
            Err(err) => Err(err),
        }
    }

    /// Returns a slot whose read FAILED, before any copy was armed: the
    /// slot goes straight back to the free list. A slot whose copy is in
    /// flight cannot be abandoned — its fence must complete first.
    pub(crate) fn abandon(&mut self, slot: Slot) -> Result<(), String> {
        match self.state(slot) {
            Ok(SlotState::Reading) => {
                self.states[slot.0].set(SlotState::Free);
                self.free.push(slot.0);
                Ok(())
            }
            Ok(other) => Err(format!(
                "ring: slot {} cannot be abandoned from {other:?}; only a failed read abandons",
                slot.0
            )),
            Err(err) => Err(err),
        }
    }

    fn checked_range(
        &self,
        slot: Slot,
        offset: u64,
        len: u64,
    ) -> Result<std::ops::Range<usize>, String> {
        self.state(slot)?;
        let end = offset
            .checked_add(len)
            .ok_or_else(|| "ring: the range overflows".to_string())?;
        if end > self.slot_span.get() {
            return Err(format!(
                "ring: {} bytes at +{offset} escape slot {}'s {}-byte span",
                len,
                slot.0,
                self.slot_span.get()
            ));
        }
        Ok(offset as usize..end as usize)
    }

    /// Stages one aligned span of the file into the slot at `stage_offset`,
    /// which must itself be sector-aligned so the buffer address matches
    /// the read's alignment. `file_offset` and `len` are the EXACT wanted
    /// bytes; the read covers their aligned span. Returns the offset of
    /// the wanted bytes inside the staged span (`file_offset - span start`)
    /// so the caller can `place` them without recomputing.
    pub(crate) fn stage_span(
        &mut self,
        file: &File,
        file_offset: u64,
        len: u64,
        slot: Slot,
        stage_offset: u64,
    ) -> io::Result<u64> {
        if self.state(slot).map_err(io::Error::other)? != SlotState::Reading {
            return Err(io::Error::other(format!(
                "ring: slot {} is not reading; spans stage before the copy",
                slot.0
            )));
        }
        if !stage_offset.is_multiple_of(SECTOR) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("ring: the stage offset {stage_offset} is not sector-aligned"),
            ));
        }
        let (start, total) = aligned_span(file_offset, len);
        let range = self
            .checked_range(slot, stage_offset, total)
            .map_err(io::Error::other)?;
        // A span's padding may run past EOF when the shard ends unaligned:
        // read what exists, then require the WANTED bytes to be covered.
        // The padding tail beyond the record is never read by anyone.
        let got = pread_at_most(
            file,
            &mut self.span_slice(slot).map_err(io::Error::other)?[range],
            start,
        )?;
        let want_start = (file_offset - start) as usize;
        if got < want_start + len as usize {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "the pack ended inside the wanted bytes",
            ));
        }
        Ok(file_offset - start)
    }

    /// Copies `len` exact bytes from the staged span at `from` to the
    /// record position `to`, inside one slot. Pure host memory movement —
    /// cheap against the disk read that staged the span.
    pub(crate) fn place(&mut self, slot: Slot, from: u64, to: u64, len: u64) -> Result<(), String> {
        if self.state(slot)? != SlotState::Reading {
            return Err(format!(
                "ring: slot {} is not reading; records assemble before the copy",
                slot.0
            ));
        }
        let len_usize = len as usize;
        let src = self.checked_range(slot, from, len)?.start;
        let dst = self.checked_range(slot, to, len)?.start;
        self.span_slice(slot)?
            .copy_within(src..src + len_usize, dst);
        Ok(())
    }

    /// The slot's span, exclusively, for a read issued OUTSIDE the ring
    /// lock by a read pool. The slice is `'static` (the pinned memory is
    /// process-static) and disjoint from every other slot by construction;
    /// the loan makes the slot's span invisible to the ring's own methods
    /// until [`Self::return_span`] puts it back, so a loaned span cannot
    /// race the in-ring paths. Sound only while the caller owns the slot
    /// (acquired, not yet released or abandoned).
    pub(crate) fn loan_span(&mut self, slot: Slot) -> Result<&'static mut [u8], String> {
        if self.state(slot)? != SlotState::Reading {
            return Err(format!(
                "ring: slot {} is not reading; an outside read needs the acquired slot",
                slot.0
            ));
        }
        self.slots_mem
            .get_mut(slot.0)
            .and_then(|span| span.take())
            .ok_or_else(|| format!("ring: slot {}'s span is already on loan", slot.0))
    }

    /// Puts a loaned span back. The slot's in-ring paths (place, copy,
    /// window) refuse while the span is out, so the loan discipline is: loan,
    /// read outside the lock, return, then assemble.
    pub(crate) fn return_span(
        &mut self,
        slot: Slot,
        span: &'static mut [u8],
    ) -> Result<(), String> {
        match self.slots_mem.get_mut(slot.0) {
            Some(hole @ None) => {
                *hole = Some(span);
                Ok(())
            }
            Some(Some(_)) => Err(format!("ring: slot {}'s span was not on loan", slot.0)),
            None => Err(format!("ring: slot {} is outside the ring", slot.0)),
        }
    }

    /// The slot's span for an in-ring read or copy. Refuses while the span
    /// is on loan to an outside read.
    fn span_slice(&mut self, slot: Slot) -> Result<&mut [u8], String> {
        self.slots_mem
            .get_mut(slot.0)
            .and_then(|span| span.as_deref_mut())
            .ok_or_else(|| format!("ring: slot {}'s span is on loan to an outside read", slot.0))
    }

    /// The exact record bytes at `offset..offset+len` of the slot, for the
    /// H2D staging copy. Valid in Reading (assembled) and Copying.
    /// The slot's assembled record, mutable — while READING only. Once the
    /// copy is armed the buffer feeds DMA, and a writer through `&mut`
    /// could race it, so the Copying phase gets the read-only view instead
    /// ([`Self::slot_window`]).
    pub(crate) fn slot_range(
        &mut self,
        slot: Slot,
        offset: u64,
        len: u64,
    ) -> Result<&mut [u8], String> {
        match self.state(slot)? {
            SlotState::Reading => {
                let range = self.checked_range(slot, offset, len)?;
                Ok(&mut self.span_slice(slot)?[range])
            }
            SlotState::Copying => Err(format!(
                "ring: slot {} is Copying; a mutable range would race the DMA read - use slot_window",
                slot.0
            )),
            SlotState::Free => Err(format!(
                "ring: slot {} is free; nothing to hand out",
                slot.0
            )),
        }
    }

    /// The slot's record as a read-only view, for the Copying phase: the
    /// H2D enqueue reads the buffer; nothing may write it again until the
    /// fence completes and the slot returns to the free list.
    pub(crate) fn slot_window(&self, slot: Slot, offset: u64, len: u64) -> Result<&[u8], String> {
        match self.state(slot)? {
            SlotState::Copying => {
                let range = self.checked_range(slot, offset, len)?;
                self.slots_mem
                    .get(slot.0)
                    .and_then(|span| span.as_deref())
                    .ok_or_else(|| {
                        format!("ring: slot {}'s span is on loan to an outside read", slot.0)
                    })
                    .map(|span| &span[range])
            }
            other => Err(format!(
                "ring: slot {} is {other:?}; the read-only window exists only while Copying",
                slot.0
            )),
        }
    }
}

/// Positional read into `buf` (pread semantics: the shared file offset is
/// never touched), short at EOF: returns how many bytes were read before the
/// file ended. The wanted-exactness check is the caller's, because only it
/// knows which part of the aligned span is record and which is padding.
/// The retry loop itself lives in `weights::expert_store` (shared with the
/// expert record stores); this is a thin adapter over the shared handle.
fn pread_at_most(file: &File, buf: &mut [u8], offset: u64) -> io::Result<usize> {
    crate::weights::expert_store::pread_at_most(file, buf, offset)
}

/// The host tier's LRU over the resident spare places: per layer, which
/// expert each host place holds. Stacked ABOVE the bank's
/// [`ReplaceOnMissLru`](policy::ReplaceOnMissLru) — the same eviction
/// discipline at the second level; the bank's slot-level LRU stays the
/// inner one and is untouched.
///
/// Per layer, `places` experts are resident (zero places is a valid tier:
/// every miss streams from disk and nothing is resident). `admit` returns
/// a typed outcome carrying the freed PLACE; `note` refreshes.
pub(crate) struct HostTierLru {
    per_layer: Vec<LayerTier>,
}

/// What an admission did: the expert was already resident, or it took a
/// place — with that place's index and the expert it evicted, if any.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum AdmitOutcome {
    AlreadyResident,
    Admitted {
        place: usize,
        evicted: Option<u32>,
    },
    /// The tier holds zero places — a valid ring-only tier where every
    /// miss streams from disk; there is no place to take or evict.
    NoPlaces,
}

struct LayerTier {
    resident: Vec<Option<u32>>,
    free_places: Vec<usize>,
    recency: std::collections::VecDeque<u32>,
}

impl HostTierLru {
    /// Fresh from a fill: `resident[layer]` lists the experts of that
    /// layer's places, oldest first (the fill's popularity order, so the
    /// head of `recency` is the coldest expert of the layer).
    pub(crate) fn from_fill(
        layers: usize,
        places_per_layer: usize,
        resident: &[Vec<u32>],
    ) -> Result<Self, String> {
        if resident.len() != layers {
            return Err("host-tier lru: one resident list per layer".to_string());
        }
        let mut per_layer = Vec::with_capacity(layers);
        for row in resident.iter() {
            if row.len() > places_per_layer {
                return Err("host-tier lru: more residents than places".to_string());
            }
            if row.len() != places_per_layer {
                return Err(
                    "host-tier lru: every place starts filled (mirror of the bank)".to_string(),
                );
            }
            let mut slots = vec![None; places_per_layer];
            let mut recency = std::collections::VecDeque::with_capacity(places_per_layer);
            for (place, &expert) in row.iter().enumerate() {
                if slots.contains(&Some(expert)) {
                    return Err("host-tier lru: an expert is resident twice".to_string());
                }
                slots[place] = Some(expert);
                recency.push_back(expert);
            }
            per_layer.push(LayerTier {
                resident: slots,
                free_places: Vec::new(),
                recency,
            });
        }
        Ok(Self { per_layer })
    }

    /// Refreshes an expert's recency; returns false when the expert is not
    /// resident (a miss the host tier must stream through the ring).
    pub(crate) fn note(&mut self, layer: usize, expert: u32) -> bool {
        let Some(tier) = self.per_layer.get_mut(layer) else {
            return false;
        };
        if !tier.resident.contains(&Some(expert)) {
            return false;
        }
        tier.recency.retain(|&e| e != expert);
        tier.recency.push_back(expert);
        true
    }

    /// Admits an expert to the layer. The outcome names what happened: an
    /// already-resident expert is a no-op, and an admission carries the
    /// freed place's index and the evicted expert, so the caller retires
    /// the victim's bytes from the pinned store before the copy lands.
    pub(crate) fn admit(&mut self, layer: usize, expert: u32) -> Result<AdmitOutcome, String> {
        let tier = self
            .per_layer
            .get_mut(layer)
            .ok_or_else(|| format!("host-tier lru: layer {layer} is outside the tier"))?;
        if tier.resident.contains(&Some(expert)) {
            return Ok(AdmitOutcome::AlreadyResident);
        }
        if let Some(place) = tier.free_places.pop() {
            tier.resident[place] = Some(expert);
            tier.recency.push_back(expert);
            return Ok(AdmitOutcome::Admitted {
                place,
                evicted: None,
            });
        }
        // Zero places is a valid tier (the ring-only plan): every miss
        // streams, so admission is a typed no-op, never an error.
        if tier.resident.is_empty() {
            return Ok(AdmitOutcome::NoPlaces);
        }
        let victim = tier
            .recency
            .pop_front()
            .ok_or("host-tier lru: a full tier with no recency is a broken invariant")?;
        let place = tier
            .resident
            .iter()
            .position(|&held| held == Some(victim))
            .ok_or("host-tier lru: the victim holds no place; a broken invariant")?;
        tier.resident[place] = Some(expert);
        tier.recency.push_back(expert);
        Ok(AdmitOutcome::Admitted {
            place,
            evicted: Some(victim),
        })
    }
}

#[cfg(test)]
pub(crate) mod tests {
    //! Exact-byte and exact-order checks, host only. The direct-read test
    //! needs a filesystem that answers O_DIRECT: it prefers
    //! `FIFI_TEST_DIRECT_DIR`, then `CARGO_TARGET_TMPDIR`, then the temp
    //! dir, prints which directory and filesystem answered (tmpfs accepts
    //! O_DIRECT from kernel 6.6 on, so only the printed fs name says what
    //! was proven), and skips, with a printed note, where the directory is
    //! unwritable or O_DIRECT is refused there.

    /// The ring opens with rustix's `O_DIRECT`; this pins the per-target
    /// value against the arch's known number, so a rustix table change or
    /// a cross-arch mixup cannot pass silently. The values themselves are
    /// why the production code takes the flag from rustix: x86_64 and
    /// aarch64 Linux disagree on every one of them.
    #[test]
    #[cfg(target_os = "linux")]
    fn the_direct_flag_matches_the_platform_o_direct() {
        #[cfg(target_arch = "x86_64")]
        const EXPECTED: u32 = 0o040000;
        #[cfg(target_arch = "aarch64")]
        const EXPECTED: u32 = 0o200000;
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        const EXPECTED: u32 = 0;
        assert_eq!(rustix::fs::OFlags::DIRECT.bits(), EXPECTED);
    }

    use super::{
        AdmitOutcome, AlignedIoBuffer, CopyFence, DirectIoAlignment, DirectIoFallbackReason,
        DirectIoRequest, HoneycombDirectIoPolicyInput, HostTierLru, ImmediateFence, ODirectRing,
        SECTOR, align_down_sector, align_up_checked_u64, align_up_checked_usize, align_up_sector,
        aligned_span, direct_io_request_from_raw, open_direct, open_slab_direct_rw,
        resolve_direct_io_request_with_policy,
    };
    use std::num::{NonZeroU64, NonZeroUsize};

    /// The filesystem type the direct-read test runs on, from mountinfo
    /// (longest mount-point prefix wins), so the log says what answered
    /// O_DIRECT — tmpfs accepts it from 6.6 on, which proves no bypass.
    fn filesystem_of(path: &std::path::Path) -> String {
        let mut best = (0usize, "unknown".to_string());
        for line in std::fs::read_to_string("/proc/self/mountinfo")
            .unwrap_or_default()
            .lines()
        {
            let Some((left, right)) = line.split_once(" - ") else {
                continue;
            };
            let mut fields = left.split(' ');
            let _ = (fields.next(), fields.next(), fields.next(), fields.next());
            let (Some(mount_point), Some(fstype)) = (fields.next(), right.split(' ').next()) else {
                continue;
            };
            if path.starts_with(mount_point) && mount_point.len() >= best.0 {
                best = (mount_point.len(), fstype.to_string());
            }
        }
        best.1
    }

    fn pinned(len: usize) -> &'static mut [u8] {
        // A Vec's pointer is only 16-byte aligned; production ring memory
        // (cudaHostAlloc/mmap) is page-aligned. Carve a sector-aligned
        // sub-slice out of an oversized leaked buffer instead — no unsafe
        // in tests.
        let slop = SECTOR as usize - 1;
        let box_ = Box::leak(vec![0u8; len + slop].into_boxed_slice());
        let base = box_.as_ptr() as usize;
        let off = (SECTOR as usize - (base % SECTOR as usize)) % SECTOR as usize;
        &mut box_[off..off + len]
    }

    #[test]
    fn span_math_is_exact() {
        assert_eq!(align_down_sector(SECTOR), SECTOR);
        assert_eq!(align_down_sector(SECTOR + 1), SECTOR);
        assert_eq!(align_up_sector(1), SECTOR);
        assert_eq!(align_up_sector(SECTOR), SECTOR);
        // A 1,881,600-byte record at an unaligned file offset: the span
        // rounds down and up around it.
        let (start, total) = aligned_span(1_881_601, 1_881_600);
        assert_eq!(start, align_down_sector(1_881_601));
        assert_eq!(total, align_up_sector(1_881_601 + 1_881_600) - start);
        assert!(total % SECTOR == 0);
    }

    #[test]
    fn a_wrong_memory_size_is_refused() {
        let err = ODirectRing::new(
            NonZeroUsize::new(2).unwrap(),
            NonZeroU64::new(SECTOR).unwrap(),
            pinned(SECTOR as usize),
        )
        .unwrap_err();
        assert!(err.contains("need"), "{err}");
    }

    #[test]
    fn an_unaligned_span_or_base_is_refused() {
        // The stride must be a sector multiple: slot buffers sit at
        // base + slot*span, so an unaligned stride misaligns every slot
        // past the first.
        let err = ODirectRing::new(
            NonZeroUsize::new(2).unwrap(),
            NonZeroU64::new(SECTOR + 8).unwrap(),
            pinned(2 * (SECTOR + 8) as usize),
        )
        .unwrap_err();
        assert!(err.contains("sector"), "{err}");
        // The pinned base itself must be aligned; a Vec box is, so an
        // unaligned base is simulated by leaking a shifted sub-slice of
        // exactly the byte count the ring demands.
        let box_ = Box::leak(vec![0u8; SECTOR as usize + 1].into_boxed_slice());
        let mem = &mut box_[1..];
        let err = ODirectRing::new(
            NonZeroUsize::new(1).unwrap(),
            NonZeroU64::new(SECTOR).unwrap(),
            mem,
        )
        .unwrap_err();
        assert!(err.contains("aligned"), "{err}");
    }

    #[test]
    fn slots_walk_the_checked_state_machine() {
        let span = 2 * SECTOR;
        let mut ring = ODirectRing::new(
            NonZeroUsize::new(2).unwrap(),
            NonZeroU64::new(span).unwrap(),
            pinned(2 * span as usize),
        )
        .unwrap();
        assert_eq!(ring.ring_bytes(), 2 * span);
        let a = ring.acquire().unwrap();
        let b = ring.acquire().unwrap();
        assert!(ring.acquire().is_none(), "both slots are in flight");
        // Release before any copy is a state error, not a silent free.
        assert!(ring.release(a).is_err());
        // A failed read abandons: the slot returns straight to the free list.
        assert!(ring.abandon(a).is_ok());
        assert_eq!(ring.acquire(), Some(a), "the abandoned slot recycles first");
        ring.begin_copy(a, std::sync::Arc::new(ImmediateFence))
            .unwrap();
        // Staging after the copy is armed is refused.
        let err = ring.place(a, 0, 0, 8).unwrap_err();
        assert!(err.contains("copy"), "{err}");
        // While Copying, the record is read-only: a mutable range would
        // race the DMA read, so the enqueue takes the window instead.
        let err = ring.slot_range(a, 0, 8).unwrap_err();
        assert!(err.contains("slot_window"), "{err}");
        assert_eq!(ring.slot_window(a, 0, 8).unwrap().len(), 8);
        ring.release(a).unwrap();
        // begin_copy from Free (just released, not yet acquired) is refused.
        assert!(
            ring.begin_copy(a, std::sync::Arc::new(ImmediateFence))
                .is_err()
        );
        assert_eq!(ring.acquire(), Some(a), "the released slot recycles first");
        ring.begin_copy(a, std::sync::Arc::new(ImmediateFence))
            .unwrap();
        assert!(
            ring.stage_span(&std::fs::File::open("/dev/null").unwrap(), 0, 1, a, 0)
                .is_err()
        );
        // A copy in flight cannot be abandoned: its fence must complete.
        assert!(ring.abandon(a).is_err());
        ring.release(a).unwrap();
        // b is still Reading; begin_copy from Reading is legal, and release
        // then requires the copy phase.
        ring.begin_copy(b, std::sync::Arc::new(ImmediateFence))
            .unwrap();
        ring.release(b).unwrap();
    }

    /// A fence the test flips: incomplete at first, complete on demand.
    struct FlagFence(std::sync::atomic::AtomicBool);
    impl CopyFence for FlagFence {
        fn is_complete(&self) -> bool {
            self.0.load(std::sync::atomic::Ordering::Relaxed)
        }
    }

    #[test]
    fn a_pending_fence_keeps_the_slot_until_it_completes() {
        let span = 2 * SECTOR;
        let mut ring = ODirectRing::new(
            NonZeroUsize::new(1).unwrap(),
            NonZeroU64::new(span).unwrap(),
            pinned(span as usize),
        )
        .unwrap();
        let slot = ring.acquire().unwrap();
        let fence = std::sync::Arc::new(FlagFence(std::sync::atomic::AtomicBool::new(false)));
        ring.begin_copy(slot, std::sync::Arc::clone(&fence) as _)
            .unwrap();
        // The device is still writing: release refuses, the slot stays
        // Copying, and no caller promise can change that — the ring asks
        // the fence itself.
        assert!(ring.release(slot).is_err());
        assert_eq!(ring.acquire(), None, "the incomplete slot never recycled");
        fence.0.store(true, std::sync::atomic::Ordering::Relaxed);
        ring.release(slot).unwrap();
        assert_eq!(ring.acquire(), Some(slot), "the completed slot recycles");
    }

    #[test]
    fn a_zero_place_tier_admits_nothing_and_streams() {
        let mut lru = HostTierLru::from_fill(2, 0, &[vec![], vec![]]).unwrap();
        assert!(!lru.note(0, 7), "nothing is resident in a zero-place tier");
        assert_eq!(lru.admit(0, 7).unwrap(), AdmitOutcome::NoPlaces);
        assert!(!lru.note(0, 7), "the NoPlaces admit left nothing resident");
    }

    #[test]
    fn an_out_of_span_range_is_refused() {
        let span = 2 * SECTOR;
        let mut ring = ODirectRing::new(
            NonZeroUsize::new(1).unwrap(),
            NonZeroU64::new(span).unwrap(),
            pinned(span as usize),
        )
        .unwrap();
        let slot = ring.acquire().unwrap();
        assert!(
            ring.place(slot, 0, span - 4, 8).is_err(),
            "escapes the span"
        );
    }

    /// The directory O_DIRECT tests write their scratch shard into, and
    /// its filesystem type for the log: an env override first, then the
    /// cargo tmp, then the plain temp dir. One choice shared by every
    /// direct-reading test so the override reaches them all.
    pub(crate) fn direct_test_dir() -> (std::path::PathBuf, String) {
        let dir = std::env::var("FIFI_TEST_DIRECT_DIR")
            .map(std::path::PathBuf::from)
            .or_else(|_| std::env::var("CARGO_TARGET_TMPDIR").map(std::path::PathBuf::from))
            .unwrap_or_else(|_| std::env::temp_dir());
        let filesystem = filesystem_of(&dir);
        (dir, filesystem)
    }

    #[test]
    fn a_direct_span_read_stages_and_places_exact_bytes() {
        let (dir, filesystem) = direct_test_dir();
        eprintln!("direct-read test: {dir:?} on {filesystem}");
        let path = dir.join(format!("odirect-ring-test-{}.bin", std::process::id()));
        if let Err(e) = write_pattern(&path) {
            eprintln!(
                "direct-read test: cannot write {path:?} ({e}); alignment, order and \
                 state checks stand, the byte-exact read skips"
            );
            return;
        }
        let file = match open_direct(&path) {
            Ok(file) => file,
            Err(e) => {
                eprintln!("direct-read test: {e}; the byte-exact read skips");
                let _ = std::fs::remove_file(&path);
                return;
            }
        };
        // Slot: one record area of a sector and one staging sector.
        let span = 2 * SECTOR;
        let mut ring = ODirectRing::new(
            NonZeroUsize::new(1).unwrap(),
            NonZeroU64::new(span).unwrap(),
            pinned(span as usize),
        )
        .unwrap();
        let slot = ring.acquire().unwrap();
        // The wanted bytes: the second half of sector 1 (unaligned extent,
        // pattern 0xEE) placed at the record's head.
        let wanted = SECTOR + SECTOR / 2;
        let in_span = ring
            .stage_span(&file, wanted, SECTOR / 2, slot, SECTOR)
            .unwrap();
        assert_eq!(in_span, SECTOR / 2);
        ring.place(slot, SECTOR + in_span, 0, SECTOR / 2).unwrap();
        let record = ring.slot_range(slot, 0, SECTOR / 2).unwrap();
        assert!(
            record.iter().all(|&b| b == 0xEE),
            "the exact sub-range, no more"
        );
        let _ = std::fs::remove_file(&path);
    }

    fn write_pattern(path: &std::path::Path) -> std::io::Result<()> {
        use std::io::Write;
        let mut f = std::fs::File::create(path)?;
        f.write_all(&vec![0x11u8; SECTOR as usize])?;
        f.write_all(&vec![0xEEu8; SECTOR as usize])?;
        f.write_all(&vec![0x22u8; SECTOR as usize])?;
        f.flush()
    }

    #[test]
    fn the_host_tier_lru_evicts_least_recent_first_and_note_refreshes() {
        let resident = vec![vec![10, 11, 12]];
        let mut lru = HostTierLru::from_fill(1, 3, &resident).unwrap();
        // 10 is coldest; touching 10 makes 11 the victim of place 1.
        assert!(lru.note(0, 10));
        assert_eq!(
            lru.admit(0, 13),
            Ok(AdmitOutcome::Admitted {
                place: 1,
                evicted: Some(11)
            })
        );
        assert!(!lru.note(0, 11), "the victim is gone");
        assert!(lru.note(0, 13));
        assert_eq!(
            lru.admit(0, 14),
            Ok(AdmitOutcome::Admitted {
                place: 2,
                evicted: Some(12)
            })
        );
        // Re-admitting a resident expert evicts nothing.
        assert_eq!(lru.admit(0, 10), Ok(AdmitOutcome::AlreadyResident));
        // An unknown layer is a typed error, not a None.
        assert!(lru.admit(9, 1).is_err());
    }

    #[test]
    fn a_wrong_fill_is_refused() {
        let short = vec![vec![10, 11]];
        assert!(HostTierLru::from_fill(1, 3, &short).is_err());
        let twice = vec![vec![10, 10, 11]];
        assert!(HostTierLru::from_fill(1, 3, &twice).is_err());
    }

    #[test]
    fn c3_direct_io_tri_state_switch_is_default_off_and_fails_closed() {
        assert_eq!(
            direct_io_request_from_raw(None).unwrap(),
            DirectIoRequest::DefaultOff
        );
        assert_eq!(
            direct_io_request_from_raw(Some("")).unwrap(),
            DirectIoRequest::DefaultOff
        );
        assert_eq!(
            direct_io_request_from_raw(Some("auto")).unwrap(),
            DirectIoRequest::DefaultOff
        );
        for truthy in ["1", "true", "on", "yes", "TRUE"] {
            assert_eq!(
                direct_io_request_from_raw(Some(truthy)).unwrap(),
                DirectIoRequest::OptIn
            );
        }
        for falsy in ["0", "false", "off", "no", "OFF"] {
            assert_eq!(
                direct_io_request_from_raw(Some(falsy)).unwrap(),
                DirectIoRequest::ForceBuffered
            );
        }
        assert!(direct_io_request_from_raw(Some("sometimes")).is_err());
    }

    #[test]
    fn c3_direct_io_alignment_lcm_checked_overflow_and_aligned_io_buffer() {
        let asym = DirectIoAlignment {
            mem_align_bytes: 512,
            read_offset_align_bytes: 512,
            write_offset_align_bytes: 4096,
            fs_block_size_bytes: 4096,
        };
        assert_eq!(asym.stride_align_bytes(), Some(4096));
        let overflow_align = DirectIoAlignment {
            mem_align_bytes: 4096,
            read_offset_align_bytes: u64::MAX,
            write_offset_align_bytes: u64::MAX - 1,
            fs_block_size_bytes: 4096,
        };
        assert_eq!(overflow_align.stride_align_bytes(), None);
        assert_eq!(align_up_checked_u64(0, 4096), Some(0));
        assert_eq!(align_up_checked_u64(4096, 4096), Some(4096));
        assert_eq!(align_up_checked_u64(4097, 4096), Some(8192));
        assert_eq!(align_up_checked_u64(u64::MAX, 4096), None);
        assert_eq!(align_up_checked_usize(usize::MAX, 4096), None);

        for align in [512usize, 4096, 8192] {
            let mut buf = AlignedIoBuffer::with_alignment(align);
            assert_eq!(buf.alignment(), align);
            let w = buf.window_mut(align + 137);
            assert_eq!(w.len(), align + 137);
            assert_eq!(
                (w.as_ptr() as usize) % align,
                0,
                "AlignedIoBuffer pointer must satisfy runtime mem_align={align}"
            );
            w[0] = 0x5A;
            w[align + 136] = 0xA5;
            assert_eq!(buf.as_slice()[0], 0x5A);
            assert_eq!(buf.as_slice()[align + 136], 0xA5);
        }
    }

    #[cfg(unix)]
    #[test]
    fn c3_direct_io_slab_probe_discovers_alignment_or_records_fallback_reason() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("probe.slab");
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .open(&path)
            .expect("create slab");

        let (df_off, rep_off) = open_slab_direct_rw(&path, &file, DirectIoRequest::DefaultOff);
        assert!(df_off.is_none());
        assert!(!rep_off.active);
        assert_eq!(
            rep_off.fallback_reason,
            Some(DirectIoFallbackReason::ExperimentalDefaultOff)
        );
        assert!(rep_off.direct_io_is_not_durable);

        let (df_rb, rep_rb) = open_slab_direct_rw(&path, &file, DirectIoRequest::ForceBuffered);
        assert!(df_rb.is_none());
        assert!(!rep_rb.active);
        assert_eq!(
            rep_rb.fallback_reason,
            Some(DirectIoFallbackReason::DisabledByOperator)
        );

        let (df_opt, rep_opt) = open_slab_direct_rw(&path, &file, DirectIoRequest::OptIn);
        assert!(rep_opt.direct_io_is_not_durable);
        if rep_opt.active {
            assert!(df_opt.is_some());
            assert!(rep_opt.fallback_reason.is_none());
            assert!(rep_opt.alignment.mem_align_bytes >= 1);
            assert!(rep_opt.alignment.read_offset_align_bytes >= 1);
            assert!(rep_opt.alignment.write_offset_align_bytes >= 1);
            assert_eq!(
                file.metadata().expect("stat").len(),
                0,
                "probe must truncate empty slab back to 0 bytes"
            );
        } else {
            assert!(df_opt.is_none());
            assert!(rep_opt.fallback_reason.is_some());
        }

        // Non-empty files (e.g. immutable checkpoints or populated slabs) must NEVER be modified
        // by the write-probe and must fail closed to buffered fallback.
        let non_empty_path = dir.path().join("immutable.bin");
        let sentinel = b"immutable-checkpoint-sentinel-bytes";
        std::fs::write(&non_empty_path, sentinel).expect("write sentinel");
        let non_empty_fd = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(&non_empty_path)
            .expect("open sentinel");
        let (df_non_empty, rep_non_empty) =
            open_slab_direct_rw(&non_empty_path, &non_empty_fd, DirectIoRequest::OptIn);
        assert!(df_non_empty.is_none());
        assert!(!rep_non_empty.active);
        assert_eq!(
            rep_non_empty.fallback_reason,
            Some(DirectIoFallbackReason::UnalignedGeometry)
        );
        assert_eq!(
            std::fs::read(&non_empty_path).expect("read sentinel"),
            sentinel,
            "open_slab_direct_rw must never overwrite non-empty files"
        );
    }

    #[test]
    fn honeycomb_direct_io_tier_plan_tri_state_policy_respects_overrides_and_gate() {
        let base_policy = HoneycombDirectIoPolicyInput {
            hardware_qualified: true,
            host_pressure_or_nvme_spill: true,
            promotion_qualified: false,
        };
        assert_eq!(
            resolve_direct_io_request_with_policy(None, base_policy).unwrap(),
            DirectIoRequest::DefaultOff
        );
        assert_eq!(
            resolve_direct_io_request_with_policy(Some("1"), base_policy).unwrap(),
            DirectIoRequest::OptIn
        );
        assert_eq!(
            resolve_direct_io_request_with_policy(Some("0"), base_policy).unwrap(),
            DirectIoRequest::ForceBuffered
        );

        let qualified_pressured = HoneycombDirectIoPolicyInput {
            hardware_qualified: true,
            host_pressure_or_nvme_spill: true,
            promotion_qualified: true,
        };
        assert_eq!(
            resolve_direct_io_request_with_policy(None, qualified_pressured).unwrap(),
            DirectIoRequest::OptIn
        );
        assert_eq!(
            resolve_direct_io_request_with_policy(Some("auto"), qualified_pressured).unwrap(),
            DirectIoRequest::OptIn
        );
        assert_eq!(
            resolve_direct_io_request_with_policy(Some("0"), qualified_pressured).unwrap(),
            DirectIoRequest::ForceBuffered,
            "explicit =0 rollback must always force buffered even inside qualified scope"
        );

        let qualified_spacious = HoneycombDirectIoPolicyInput {
            hardware_qualified: true,
            host_pressure_or_nvme_spill: false,
            promotion_qualified: true,
        };
        assert_eq!(
            resolve_direct_io_request_with_policy(None, qualified_spacious).unwrap(),
            DirectIoRequest::DefaultOff,
            "TierPlan without host-memory pressure or cold NVMe spill stays buffered by default"
        );
        assert_eq!(
            DirectIoFallbackReason::PolicyBuffered.as_str(),
            "policy_buffered"
        );
    }
}
