//! A page-locked host copy of a model file, for the expert tiers that read cold experts from
//! host memory.
//!
//! A read-only mapping of the file cannot be page-locked in place: the driver refuses the
//! registration of file-backed pages. [`PinnedRegion`] therefore copies the bytes once into
//! anonymous memory and registers that. Both readers of a cold expert then see stable resident
//! memory: the CPU pool no longer faults through the page cache, which other tenants can evict
//! to the SSD, and a host-to-device copy of a slice runs as a direct DMA instead of through the
//! driver's staging buffer (about 22 GB/s against 13 GB/s for a 1.7 MB slice, measured).
//!
//! The copy is admitted against the host budget before it is made. A host that cannot hold the
//! file beside the OS floor keeps serving from the mapping.

use crate::EngError;
use crate::family::mem::HostFacts;
use crate::kernels::cuda::{host_register, host_unregister};

/// Bytes copied per step, so a failed allocation or a stalled read surfaces between steps.
const COPY_STEP: usize = 64 << 20;

/// Page-locked bytes that equal the source they were copied from.
pub(crate) struct PinnedRegion {
    bytes: Vec<u8>,
}

impl PinnedRegion {
    /// Copies `source` into page-locked memory when `facts` admit its size. `what` names the
    /// store in the refusal.
    pub(crate) fn copy_of(source: &[u8], facts: &HostFacts, what: &str) -> Result<Self, EngError> {
        let len = u64::try_from(source.len()).unwrap_or(u64::MAX);
        facts.admit_payload(len, what)?;
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(source.len()).map_err(|error| {
            EngError::MemoryPlan(format!(
                "{what}: {} bytes of host memory were refused: {error}",
                source.len()
            ))
        })?;
        for step in source.chunks(COPY_STEP) {
            bytes.extend_from_slice(step);
        }
        host_register(&bytes).map_err(|error| {
            EngError::MemoryPlan(format!("{what}: the page lock was refused: {error:?}"))
        })?;
        Ok(Self { bytes })
    }
}

impl AsRef<[u8]> for PinnedRegion {
    fn as_ref(&self) -> &[u8] {
        &self.bytes
    }
}

impl Drop for PinnedRegion {
    fn drop(&mut self) {
        // The lock must end before the allocation does. A failure here leaves nothing to undo:
        // the process is tearing the card down.
        let _ = host_unregister(&self.bytes);
    }
}

/// Reusable host scratch and shared double-buffered [`crate::kernels::cuda::PinnedUploader`]
/// for staging file-backed cold expert slices cleanly without per-miss heap allocations or
/// partial device poisoning on read error.
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
pub(crate) struct PinnedMissStager {
    host_scratch: Vec<u8>,
    cursor: usize,
    uploader: Option<crate::kernels::cuda::PinnedUploader>,
    chunk_bytes: usize,
}

#[cfg(all(feature = "native-cuda", target_os = "linux"))]
impl PinnedMissStager {
    pub(crate) fn new(
        ctx: &crate::kernels::cuda::CudaContext,
        initial_scratch: usize,
        chunk_bytes: usize,
    ) -> Result<Self, EngError> {
        let clamped = chunk_bytes.clamp(
            4096,
            crate::kernels::cuda::PinnedUploader::DEFAULT_CHUNK_BYTES,
        );
        Ok(Self {
            host_scratch: vec![0u8; initial_scratch],
            cursor: 0,
            uploader: Some(crate::kernels::cuda::PinnedUploader::new(ctx, clamped)?),
            chunk_bytes: clamped,
        })
    }

    pub(crate) fn empty() -> Self {
        Self {
            host_scratch: Vec::new(),
            cursor: 0,
            uploader: None,
            chunk_bytes: 0,
        }
    }

    pub(crate) fn reset(&mut self) {
        self.cursor = 0;
    }

    /// Physical CUDA page-locked host bytes held by the double-buffered async uploader (zero when
    /// created via [`Self::empty`]). Accounted as software `pinned_bytes` in `ResourceLedger`.
    #[allow(dead_code)]
    pub(crate) fn pinned_host_bytes(&self) -> u64 {
        self.uploader
            .as_ref()
            .map_or(0, crate::kernels::cuda::PinnedUploader::pinned_bytes)
    }

    /// Total CUDA page-locked host RAM bytes held by `store` plus this miss stager.
    #[allow(dead_code)]
    pub(crate) fn pinned_host_bytes_with(&self, store: &[crate::kernels::cuda::PinnedBuf]) -> u64 {
        store.iter().fold(self.pinned_host_bytes(), |acc, buf| {
            acc.saturating_add(buf.len() as u64)
        })
    }

    /// Reads `len` bytes from `file` at `file_offset` into reusable host scratch before any
    /// device copy is queued, leaving device state untouched on read failure.
    pub(crate) fn stage_file_at(
        &mut self,
        file: &std::fs::File,
        file_offset: u64,
        len: usize,
        expert: usize,
    ) -> Result<std::ops::Range<usize>, EngError> {
        use std::os::unix::fs::FileExt;
        let end = self
            .cursor
            .checked_add(len)
            .ok_or_else(|| EngError::MemoryPlan("pinned miss stager scratch overflow".into()))?;
        if self.host_scratch.len() < end {
            self.host_scratch.resize(end, 0);
        }
        let start = self.cursor;
        file.read_exact_at(&mut self.host_scratch[start..end], file_offset)
            .map_err(|e| EngError::MemoryPlan(format!("read of expert {expert}: {e}")))?;
        self.cursor = end;
        Ok(start..end)
    }

    pub(crate) fn enqueue(
        &mut self,
        ctx: &crate::kernels::cuda::CudaContext,
        dst: &crate::kernels::cuda::DeviceBuffer,
        dst_offset: usize,
        range: std::ops::Range<usize>,
    ) -> Result<(), EngError> {
        let chunk = self.chunk_bytes.max(range.len()).clamp(
            4096,
            crate::kernels::cuda::PinnedUploader::DEFAULT_CHUNK_BYTES,
        );
        if self.uploader.is_none() {
            self.uploader = Some(crate::kernels::cuda::PinnedUploader::new(ctx, chunk)?);
            self.chunk_bytes = chunk;
        }
        self.uploader
            .as_mut()
            .expect("uploader initialized")
            .upload(ctx, dst, dst_offset, &self.host_scratch[range])
    }

    pub(crate) fn finish(&mut self) -> Result<(), EngError> {
        match self.uploader.as_mut() {
            Some(uploader) => uploader.finish(),
            None => Ok(()),
        }
    }
}

#[cfg(all(feature = "native-cuda", target_os = "linux"))]
impl Drop for PinnedMissStager {
    fn drop(&mut self) {
        if let Some(uploader) = self.uploader.as_mut() {
            let _ = uploader.finish();
        }
    }
}

/// Opens shard `shard` once through the local-storage guard and caches its handle in `files`.
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
pub(crate) fn open_local_shard(
    label: &str,
    paths: &[std::path::PathBuf],
    shard: usize,
    files: &mut [Option<std::sync::Arc<std::fs::File>>],
) -> Result<std::sync::Arc<std::fs::File>, EngError> {
    if let Some(Some(open)) = files.get(shard) {
        return Ok(std::sync::Arc::clone(open));
    }
    let path = paths
        .get(shard)
        .ok_or_else(|| EngError::MemoryPlan(format!("{label}: shard {shard} is not open")))?;
    crate::storage_guard::require_local(path, "expert stacks")?;
    let file = std::sync::Arc::new(std::fs::File::open(path).map_err(|error| {
        EngError::MemoryPlan(format!("{label}: cannot open {}: {error}", path.display()))
    })?);
    if let Some(slot) = files.get_mut(shard) {
        *slot = Some(std::sync::Arc::clone(&file));
    }
    Ok(file)
}

#[cfg(test)]
mod tests {
    use super::PinnedRegion;
    use crate::family::mem::HostFacts;
    use crate::kernels::cuda::CudaContext;

    fn facts(available_kib: u64) -> HostFacts {
        let meminfo =
            format!("MemTotal: 67108864 kB\nMemAvailable: {available_kib} kB\nMemFree: 1 kB\n");
        HostFacts::from_meminfo("pinned region test", &meminfo, None).expect("meminfo parses")
    }

    #[test]
    fn a_host_without_room_refuses_before_any_copy() {
        let source = vec![7u8; 1 << 20];
        // 4 GiB available is under the OS floor, so nothing is spare for a payload.
        let refused = PinnedRegion::copy_of(&source, &facts(4 << 20), "pinned store");
        assert!(refused.is_err());
    }

    #[test]
    fn a_pinned_copy_holds_the_same_bytes() {
        const TEST: &str = "expert_bank::pinned_region::a_pinned_copy_holds_the_same_bytes";
        if !crate::kernels::cuda::device_present(TEST) {
            return;
        }
        // The page lock needs a CUDA context; `device_present` skips without a card
        // unless `INFERENCE_CUDA_REQUIRE_DEVICE` is set.
        let _ctx = CudaContext::new().expect("CUDA context");
        let source: Vec<u8> = (0..(3 << 20) + 5).map(|i| (i * 31 % 251) as u8).collect();
        let region = PinnedRegion::copy_of(&source, &facts(32 << 20), "pinned store").unwrap();
        assert_eq!(region.as_ref(), source.as_slice());
        crate::kernels::cuda::record_device_test_passed(TEST);
    }
}
