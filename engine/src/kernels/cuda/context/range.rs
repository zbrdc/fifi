//! A checked byte range of one device allocation.
//!
//! The pinned-word copy takes a [`DeviceRange`] instead of a raw pointer, so
//! the bounds are proved once, in safe code, when the range is made. The
//! native layer checks them again (`native::resident::RawRange`).

use super::DeviceBuffer;
use crate::EngError;

#[derive(Clone, Copy)]
pub(crate) struct DeviceRange<'b> {
    buffer: &'b DeviceBuffer,
    offset: usize,
    bytes: usize,
}

impl DeviceBuffer {
    /// The `bytes` bytes of this allocation from `offset` on.
    ///
    /// Returns `BadRequest` for an empty range, a range past the end of the
    /// allocation, or a buffer that was already freed.
    pub(crate) fn range(&self, offset: usize, bytes: usize) -> Result<DeviceRange<'_>, EngError> {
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
        })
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
        self.buffer.range(self.offset + offset, bytes)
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
}
