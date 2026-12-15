//! A checked byte range of one device allocation.
//!
//! The pinned-word copy takes a [`DeviceRange`] instead of a raw pointer, so
//! the bounds are proved once, in safe code, when the range is made. The
//! native layer checks them again (`native::resident::RawRange`).

use super::DeviceBuffer;
use crate::EngError;
use crate::kernels::vmm_core::VmmBackingLease;

#[derive(Clone, Copy)]
pub(crate) struct DeviceRange<'b> {
    buffer: &'b DeviceBuffer,
    offset: usize,
    bytes: usize,
    vmm_lease: Option<&'b VmmBackingLease>,
    from_arena_slice: bool,
}

impl DeviceBuffer {
    /// The `bytes` bytes of this allocation from `offset` on.
    ///
    /// Returns `BadRequest` for an empty range, a range past the end of the
    /// allocation, a VMM-backed buffer (which requires [`Self::leased_range`]),
    /// or a buffer that was already freed.
    pub(crate) fn range(&self, offset: usize, bytes: usize) -> Result<DeviceRange<'_>, EngError> {
        if let Some((backing, base_offset, slice_len)) = self.arena_slice_parts() {
            let inside = offset
                .checked_add(bytes)
                .is_some_and(|end| end <= slice_len);
            if bytes == 0 || !inside {
                return Err(EngError::BadRequest(format!(
                    "the CUDA range of {bytes} bytes at offset {offset} does not fit a buffer of {slice_len} bytes"
                )));
            }
            let mut range = backing.range(base_offset + offset, bytes)?;
            range.from_arena_slice = true;
            return Ok(range);
        }
        if self.backing() == super::BufferBacking::Vmm {
            return Err(EngError::BadRequest(
                "VMM-backed CUDA buffers require an active VmmBackingLease".to_owned(),
            ));
        }
        let Some(raw) = self.raw_view() else {
            return Err(EngError::BadRequest(
                "the CUDA buffer was already freed".to_owned(),
            ));
        };
        let inside = offset
            .checked_add(bytes)
            .is_some_and(|end| end <= raw.bytes());
        if bytes == 0 || !inside {
            return Err(EngError::BadRequest(format!(
                "the CUDA range of {bytes} bytes at offset {offset} does not fit a buffer of {} bytes",
                raw.bytes()
            )));
        }
        Ok(DeviceRange {
            buffer: self,
            offset,
            bytes,
            vmm_lease: None,
            from_arena_slice: false,
        })
    }

    /// A compile-time lifetime-bound range into a VMM-backed [`DeviceBuffer`] validated against
    /// an active [`VmmBackingLease`]. Refuses non-VMM buffers, inactive/foreign/stale leases, and
    /// out-of-lease offsets fail-closed.
    pub(crate) fn leased_range<'b>(
        &'b self,
        lease: &'b VmmBackingLease,
        offset: usize,
        bytes: usize,
    ) -> Result<DeviceRange<'b>, EngError> {
        let Some(vmm) = self.vmm() else {
            return Err(EngError::BadRequest(
                "leased_range requires a VMM-backed CUDA buffer".to_owned(),
            ));
        };
        vmm.validate_submission_range(lease, offset, bytes)?;
        Ok(DeviceRange {
            buffer: self,
            offset,
            bytes,
            vmm_lease: Some(lease),
            from_arena_slice: false,
        })
    }

    /// Convenience adapter for callers polymorphic over conventional and VMM-backed buffers:
    /// requires `Some(lease)` when `self` is VMM-backed and `None` when conventional.
    pub(crate) fn range_or_leased<'b>(
        &'b self,
        lease: Option<&'b VmmBackingLease>,
        offset: usize,
        bytes: usize,
    ) -> Result<DeviceRange<'b>, EngError> {
        match lease {
            Some(lease) => self.leased_range(lease, offset, bytes),
            None => self.range(offset, bytes),
        }
    }
}

impl<'b> DeviceRange<'b> {
    /// A checked slice relative to this range, not to the whole allocation.
    pub(crate) fn slice(self, offset: usize, bytes: usize) -> Result<Self, EngError> {
        if offset.checked_add(bytes).is_none_or(|end| end > self.bytes) {
            return Err(EngError::BadRequest(
                "CUDA slice exceeds its parent range".into(),
            ));
        }
        let mut out = match self.vmm_lease {
            Some(lease) => self.buffer.leased_range(lease, self.offset + offset, bytes),
            None => self.buffer.range(self.offset + offset, bytes),
        }?;
        out.from_arena_slice = self.from_arena_slice;
        Ok(out)
    }

    pub(crate) fn offset(&self) -> usize {
        self.offset
    }

    pub(crate) fn bytes(&self) -> usize {
        self.bytes
    }

    pub(crate) fn buffer(&self) -> &'b DeviceBuffer {
        self.buffer
    }

    /// True when `self` and `other` address overlapping byte intervals within the same backing
    /// allocation (including disjoint vs overlapping [`super::BufferStorage::ArenaSlice`] views).
    pub(crate) fn overlaps(&self, other: &Self) -> bool {
        if !std::ptr::eq(self.buffer, other.buffer) {
            return false;
        }
        let Some(a_end) = self.offset.checked_add(self.bytes) else {
            return true;
        };
        let Some(b_end) = other.offset.checked_add(other.bytes) else {
            return true;
        };
        a_end > other.offset && b_end > self.offset
    }

    pub(crate) fn is_arena_slice(&self) -> bool {
        self.from_arena_slice
    }

    pub(in crate::kernels::cuda) fn vmm_lease(&self) -> Option<&'b VmmBackingLease> {
        self.vmm_lease
    }
}
