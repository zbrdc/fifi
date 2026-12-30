#![allow(unsafe_code)]
//! The one scoped module that maps a model file read-only.
//!
//! WHAT: [`MappedFile`] opens a file read-only and refuses a length the caller did not expect (the
//! GGUF header's end of data). It maps the whole file PROT_READ, so the CPU expert tier reads
//! experts straight from the OS page cache with plain faults and DEFAULT advice. A measurement
//! showed that any madvise hint is harmful at map time. Under the integrated load policy, this
//! module gives `MADV_WILLNEED` from [`MappedFile::prefetch`] and `MADV_DONTNEED` on a range
//! after its device upload. WHY: `memmap2` 0.9.11 marks the file-backed map constructor `unsafe`
//! because another writer can invalidate the mapped references. The crate's unsafe-code policy
//! forbids a safe constructor that silently passes that obligation on. This file is the ONE place
//! carrying this scoped `allow(unsafe_code)`. It opens and maps read-only only, and it records
//! length and mtime at open. It also checks length and mtime again around the map and on demand. It
//! holds exactly TWO `unsafe` blocks, each under its stated argument. Those blocks are the `Mmap`
//! map call and one `madvise(MADV_DONTNEED)` of a range whose device upload returned. Its only view
//! out is `AsRef<[u8]>`, a safe [`MappedRegion`](super::cpu_pool::MappedRegion), so no pointer
//! leaves. Residual risk: truncation under a live mapping still faults (SIGBUS) on a touch to a
//! page past the new end. An in-place overwrite by another process changes the bytes behind the
//! `&[u8]` without any fault. No Rust-level check closes that window. It only narrows the window,
//! and model files are immutable by policy. The tiered load opens this mapping.

use std::fmt;
use std::fs::File;
use std::path::Path;
use std::time::SystemTime;

use memmap2::{Mmap, MmapOptions};

/// Why a mapping could not be made or trusted. Every variant leaves no mapping.
#[derive(Debug, PartialEq)]
pub enum MapError {
    Io(String),
    /// The file has zero bytes: an empty mapping would hide a wrong-path bug.
    Empty,
    /// The file length differs from the `expected_len` the caller passed (the GGUF header's end of
    /// data). Slicing expert ranges into the file runs out of bounds.
    LengthMismatch {
        expected: u64,
        actual: u64,
    },
    /// The length or mtime of the open handle differs from what was recorded
    /// at open, so the bytes cannot be trusted. `what` is `"length"` or `"mtime"`.
    Changed {
        what: &'static str,
    },
    /// The length does not fit a `usize` on this host, so no slice can address it.
    TooLarge,
}

impl fmt::Display for MapError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            MapError::Io(message) => write!(f, "mapping I/O failure: {message}"),
            MapError::Empty => write!(f, "refusing to map an empty file"),
            MapError::LengthMismatch { expected, actual } => {
                write!(f, "file is {actual} bytes, expected {expected}")
            }
            MapError::Changed { what } => write!(f, "the open file's {what} changed"),
            MapError::TooLarge => write!(f, "file length does not fit a usize here"),
        }
    }
}

impl std::error::Error for MapError {}

/// A read-only mapping of a whole file, kept with the open handle that created it. That handle lets
/// callers check the recorded length and mtime against the same inode at any time. A rename-over of
/// the path cannot matter because the handle and the mapping belong to the inode. The struct keeps
/// the handle so `check_unchanged` fstats the mapped file. `AsRef<[u8]>` is the only view out,
/// which makes this a region for the CPU pool.
pub struct MappedFile {
    file: File,
    map: Mmap,
    len: u64,
    mtime: SystemTime,
}

impl MappedFile {
    pub fn open(path: &Path, expected_len: u64) -> Result<MappedFile, MapError> {
        let file = File::open(path).map_err(io_err)?;
        let (len, mtime) = stat(&file)?;
        Self::map(file, expected_len, len, mtime)
    }

    /// Maps the original read-only handle after a caller checks its metadata.
    pub(crate) fn from_file(
        file: File,
        expected_len: u64,
        expected_mtime: SystemTime,
    ) -> Result<Self, MapError> {
        let (len, mtime) = stat(&file)?;
        if mtime != expected_mtime {
            return Err(MapError::Changed { what: "mtime" });
        }
        Self::map(file, expected_len, len, mtime)
    }

    fn map(file: File, expected_len: u64, len: u64, mtime: SystemTime) -> Result<Self, MapError> {
        if len == 0 {
            return Err(MapError::Empty);
        }
        if len != expected_len {
            return Err(MapError::LengthMismatch {
                expected: expected_len,
                actual: len,
            });
        }
        if usize::try_from(len).is_err() {
            return Err(MapError::TooLarge);
        }
        // SAFETY: the file was opened read-only and this maps it PROT_READ (no
        // writable, no MAP_SHARED-writable mapping); the expected length was
        // just confirmed on this handle and the second stat below confirms
        // length and mtime did not move across the map. Residual risk: a
        // truncation under the live map still SIGBUSes on touch and the metadata checks
        // cannot close that window; an in-place overwrite by another process raises no
        // fault at all and changes the bytes the CPU tier reads. Model files
        // are immutable by policy, the operator's contract (stated on
        // `TieredOptions`), and that is the argument this block rests on.
        let map = unsafe { MmapOptions::new().map(&file) }.map_err(io_err)?;
        let (after_len, after_mtime) = stat(&file)?;
        if after_len != len {
            return Err(MapError::Changed { what: "length" });
        }
        if after_mtime != mtime {
            return Err(MapError::Changed { what: "mtime" });
        }
        Ok(MappedFile {
            file,
            map,
            len,
            mtime,
        })
    }

    /// The modification timestamp checked at open.
    pub(crate) fn mtime(&self) -> SystemTime {
        self.mtime
    }

    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    pub(crate) fn drop_cache(&self, bytes: std::ops::Range<usize>) -> Result<(), crate::EngError> {
        crate::weights::page_cache::drop_file_range(
            &self.file,
            bytes.start as u64,
            bytes.len() as u64,
        )
        .map_err(|error| crate::EngError::Checkpoint(format!("drop mapped expert cache: {error}")))
    }

    /// Releases from this process the pages of `bytes` (`madvise(MADV_DONTNEED)`). The advice of
    /// [`Self::drop_cache`] cannot release them because it leaves a mapped page in place. The pages
    /// stay in the page cache, so a later read faults them back without I/O. The release is
    /// page-granular: rounding shifts the start down to a page and the end up. Thus a page shared
    /// with a neighbouring range is also released and re-faults on its next read. The load drops a
    /// range after the synchronous upload that read it returns.
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    pub(crate) fn unmap(&self, bytes: std::ops::Range<usize>) -> Result<(), crate::EngError> {
        let in_range = bytes.start <= bytes.end && bytes.end <= self.map.len();
        if !in_range {
            return Err(crate::EngError::BadRequest(format!(
                "release of mapped range {bytes:?} outside a file of {} bytes",
                self.map.len()
            )));
        }
        // SAFETY: the range is checked against the map above. This mapping is read-only and
        // MAP_SHARED, so MADV_DONTNEED has no write to discard and shows no zeros: it drops
        // page-table entries only, and a live reference keeps its address and re-faults the
        // file's bytes (immutable by the policy above), so no Rust-level rule is broken.
        unsafe {
            self.map.unchecked_advise_range(
                memmap2::UncheckedAdvice::DontNeed,
                bytes.start,
                bytes.len(),
            )
        }
        .map_err(|error| {
            crate::EngError::Checkpoint(format!("release mapped expert pages: {error}"))
        })
    }

    /// Rule 2 of the load policy for a mapped checkpoint: drops the pages of `bytes` after their
    /// upload. A policy that drops each tensor's pages releases them from this mapping first. Every
    /// policy then gives the advice, which is all a discrete GPU's load did before.
    #[cfg(all(
        feature = "native-cuda",
        target_os = "linux",
        target_pointer_width = "64"
    ))]
    pub(crate) fn drop_uploaded(
        &self,
        policy: &crate::kernels::cuda::LoadPolicy,
        bytes: std::ops::Range<usize>,
    ) -> Result<(), crate::EngError> {
        if policy.drop_each_tensor {
            self.unmap(bytes.clone())?;
        }
        self.drop_cache(bytes)
    }

    /// Rule 1 for a mapped checkpoint: under a policy that evicts the model file, releases the
    /// whole mapping. It also drops every page of the file before the uploads start.
    #[cfg(all(
        feature = "native-cuda",
        target_os = "linux",
        target_pointer_width = "64"
    ))]
    pub(crate) fn evict(
        &self,
        policy: &crate::kernels::cuda::LoadPolicy,
    ) -> Result<(), crate::EngError> {
        if !policy.evict_file {
            return Ok(());
        }
        self.unmap(0..usize::try_from(self.len).expect("checked at map"))?;
        crate::kernels::cuda::evict_model(&self.file)
    }

    /// Queue page-cache reads against the same inode that demand will access.
    #[cfg(target_os = "linux")]
    pub(crate) fn prefetch(&self, bytes: std::ops::Range<usize>) -> std::io::Result<()> {
        self.map
            .advise_range(memmap2::Advice::WillNeed, bytes.start, bytes.len())
    }

    pub fn len(&self) -> u64 {
        self.len
    }

    /// Always false because `open` refuses an empty file. This method exists for
    /// container conventions.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Re-stats the OPEN handle with fstat. A rename-over of the path cannot matter because the
    /// mapping belongs to the inode. Returns `Changed { what: "length" | "mtime" }` for a file
    /// that differs from the recorded values, else `Ok(())`. The success result is the narrowest
    /// cheap evidence that the bytes did not move. It narrows the window for observing a mutation
    /// without closing it.
    pub fn check_unchanged(&self) -> Result<(), MapError> {
        let (len, mtime) = stat(&self.file)?;
        if len != self.len {
            return Err(MapError::Changed { what: "length" });
        }
        if mtime != self.mtime {
            return Err(MapError::Changed { what: "mtime" });
        }
        Ok(())
    }
}

fn io_err(error: std::io::Error) -> MapError {
    MapError::Io(error.to_string())
}

/// fstats the open handle: its length and mtime, the identity pair.
fn stat(file: &File) -> Result<(u64, SystemTime), MapError> {
    let metadata = file.metadata().map_err(io_err)?;
    let mtime = metadata.modified().map_err(io_err)?;
    Ok((metadata.len(), mtime))
}

impl AsRef<[u8]> for MappedFile {
    fn as_ref(&self) -> &[u8] {
        self.map.as_ref()
    }
}

impl fmt::Debug for MappedFile {
    /// Prints the length and recorded mtime only, never bytes (a model file
    /// is gigabytes).
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MappedFile")
            .field("len", &self.len)
            .field("mtime", &self.mtime)
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use super::{MapError, MappedFile};
    use std::fs;
    use std::io::Write as _;
    use tempfile::NamedTempFile;

    /// The tests' deterministic generator: an in-file LCG with a fixed seed.
    struct Lcg(u64);

    impl Lcg {
        fn next_u64(&mut self) -> u64 {
            let mixed = self.0.wrapping_mul(6364136223846793005);
            self.0 = mixed.wrapping_add(1442695040888963407);
            self.0 ^ (self.0 >> 21)
        }

        fn fill(&mut self, bytes: &mut [u8]) {
            for chunk in bytes.chunks_mut(8) {
                let value = self.next_u64().to_le_bytes();
                chunk.copy_from_slice(&value[..chunk.len()]);
            }
        }
    }

    /// Writes a fresh `NamedTempFile` of `len` bytes shaped like a GGUF: the
    /// magic then a fixed-seed LCG pattern; the handle is returned so the
    /// file is removed on every path.
    fn gguf_shaped(len: u64) -> NamedTempFile {
        let mut file = NamedTempFile::new().expect("temp file in TMPDIR");
        let mut bytes = vec![0u8; usize::try_from(len).expect("test length fits usize")];
        bytes[..4].copy_from_slice(b"GGUF");
        Lcg(0x5eed_1234_5678_9abc).fill(&mut bytes[4..]);
        file.write_all(&bytes).expect("fixture write");
        file.flush().expect("fixture flush");
        file
    }

    #[test]
    fn open_refuses_a_length_mismatch_an_empty_file_and_a_missing_file() {
        let file = gguf_shaped(4096);
        assert!(matches!(
            MappedFile::open(file.path(), 4097),
            Err(MapError::LengthMismatch {
                expected: 4097,
                actual: 4096
            })
        ));
        let empty = NamedTempFile::new().expect("temp file in TMPDIR");
        match MappedFile::open(empty.path(), 0) {
            Err(MapError::Empty) => {}
            other => panic!("expected an empty refusal, got {other:?}"),
        }
        let missing = NamedTempFile::new().expect("temp file in TMPDIR");
        let gone = missing.path().to_path_buf();
        drop(missing); // NamedTempFile removes it, so the path is gone.
        match MappedFile::open(&gone, 1) {
            Err(MapError::Io(_)) => {}
            other => panic!("expected an I/O failure, got {other:?}"),
        }
    }

    #[test]
    fn check_unchanged_passes_on_an_untouched_file_and_names_a_truncation() {
        let len: u64 = 8192 + 96;
        let file = gguf_shaped(len);
        let mapped = MappedFile::open(file.path(), len).expect("matching length maps");
        assert_eq!(mapped.check_unchanged(), Ok(()));
        // Truncate through a SECOND handle; this test never reads the mapped
        // bytes again (a page past the new end is the documented SIGBUS).
        let second = fs::OpenOptions::new()
            .write(true)
            .open(file.path())
            .expect("second writable handle");
        second.set_len(len - 4096).expect("truncate");
        match mapped.check_unchanged() {
            Err(MapError::Changed { what: "length" }) => {}
            other => panic!("expected a length change, got {other:?}"),
        }
        drop(mapped);
        drop(second);
    }

    #[test]
    fn a_renamed_over_path_does_not_disturb_an_open_mapping() {
        let len: u64 = 8192 + 7;
        let file = gguf_shaped(len);
        let expected = fs::read(file.path()).expect("plain read of the original");
        let mapped = MappedFile::open(file.path(), len).expect("matching length maps");
        let mut other = NamedTempFile::new().expect("temp file in TMPDIR");
        other.write_all(&[7u8; 128]).expect("fixture write");
        other.flush().expect("fixture flush");
        fs::rename(other.path(), file.path()).expect("rename over the mapped path");
        // The open handle pins the ORIGINAL inode, so nothing checked can move.
        assert_eq!(mapped.check_unchanged(), Ok(()));
        assert_eq!(mapped.as_ref(), expected.as_slice());
    }

    /// The address range of a `smaps` entry header (`low-high perms ...`); any other line of
    /// the file, field lines included, is `None`.
    #[cfg(all(
        feature = "native-cuda",
        target_os = "linux",
        target_pointer_width = "64"
    ))]
    fn vma_bounds(line: &str) -> Option<(usize, usize)> {
        let (bounds, _) = line.split_once(' ')?;
        let (low, high) = bounds.split_once('-')?;
        Some((
            usize::from_str_radix(low, 16).ok()?,
            usize::from_str_radix(high, 16).ok()?,
        ))
    }

    /// Resident bytes of the mapping behind `bytes`, summed over its entries of `/proc/self/smaps`.
    #[cfg(all(
        feature = "native-cuda",
        target_os = "linux",
        target_pointer_width = "64"
    ))]
    fn mapped_resident(bytes: &[u8]) -> u64 {
        let start = bytes.as_ptr() as usize;
        let end = start + bytes.len();
        let mut resident = 0;
        let mut inside = false;
        for line in fs::read_to_string("/proc/self/smaps")
            .expect("smaps")
            .lines()
        {
            if let Some((low, high)) = vma_bounds(line) {
                inside = low < end && start < high;
            } else if inside {
                resident += resident_kib(line) * 1024;
            }
        }
        resident
    }

    /// The `Rss:` field of a `smaps` entry in KiB, 0 for any other line.
    #[cfg(all(
        feature = "native-cuda",
        target_os = "linux",
        target_pointer_width = "64"
    ))]
    fn resident_kib(line: &str) -> u64 {
        line.strip_prefix("Rss:")
            .and_then(|rest| rest.trim().strip_suffix(" kB"))
            .and_then(|kib| kib.parse().ok())
            .unwrap_or(0)
    }

    #[cfg(all(
        feature = "native-cuda",
        target_os = "linux",
        target_pointer_width = "64"
    ))]
    fn path_is_tmpfs(path: &std::path::Path) -> bool {
        const TMPFS_MAGIC: rustix::fs::FsWord = 0x0102_1994_u32 as rustix::fs::FsWord;
        rustix::fs::statfs(path).is_ok_and(|stat| stat.f_type == TMPFS_MAGIC)
    }

    /// Rule 2 for a mapped checkpoint, as measured: the advice alone, which was every load's
    /// only drop, releases nothing that the process maps; under the integrated policy an uploaded
    /// range leaves the page tables and the page cache, and reads the same bytes again.
    #[cfg(all(
        feature = "native-cuda",
        target_os = "linux",
        target_pointer_width = "64"
    ))]
    #[test]
    fn an_integrated_policy_releases_an_uploaded_range_and_the_advice_alone_keeps_it() {
        use crate::kernels::cuda::{
            LoadPolicy,
            load_policy::tests::{page_cache_probe_required, resident_bytes},
        };

        let len = 16 << 20;
        let page_starts = |bytes: &[u8]| bytes.chunks(4096).fold(0u8, |sum, page| sum ^ page[0]);
        let file = gguf_shaped(len);
        file.as_file().sync_all().expect("clean pages");
        let plain = fs::read(file.path()).expect("plain read");
        let mapped = MappedFile::open(file.path(), len).expect("matching length maps");
        let sum = page_starts(mapped.as_ref());
        assert_eq!(
            sum,
            page_starts(&plain),
            "the mapped bytes equal a plain read"
        );
        // Control: tmpfs keeps its pages, so there the release cannot be told from a no-op.
        if path_is_tmpfs(file.path()) {
            assert!(
                !page_cache_probe_required(),
                "an_integrated_policy_releases: TMPDIR is tmpfs; point it at a disk filesystem"
            );
            println!("SKIPPED an_integrated_policy_releases: tmpfs keeps its pages");
            return;
        }
        if resident_bytes(file.path()) != Some(len) {
            assert!(
                !page_cache_probe_required(),
                "an_integrated_policy_releases: fincore must show the file cached here"
            );
            println!(
                "SKIPPED an_integrated_policy_releases: fincore does not show the file cached"
            );
            return;
        }
        let whole = 0..len as usize;
        assert_eq!(mapped_resident(mapped.as_ref()), len);

        mapped
            .drop_uploaded(&LoadPolicy::DISCRETE, whole.clone())
            .expect("the advice");
        assert_eq!(mapped_resident(mapped.as_ref()), len, "still mapped");
        assert_eq!(resident_bytes(file.path()), Some(len), "still cached");

        mapped
            .drop_uploaded(&LoadPolicy::INTEGRATED, whole.clone())
            .expect("the release");
        assert_eq!(mapped_resident(mapped.as_ref()), 0, "unmapped");
        assert_eq!(resident_bytes(file.path()), Some(0), "evicted");
        assert_eq!(
            page_starts(mapped.as_ref()),
            sum,
            "the bytes re-fault unchanged"
        );

        mapped.evict(&LoadPolicy::INTEGRATED).expect("the eviction");
        assert_eq!(
            (
                mapped_resident(mapped.as_ref()),
                resident_bytes(file.path())
            ),
            (0, Some(0))
        );
        assert_eq!(page_starts(mapped.as_ref()), sum);
    }
}
