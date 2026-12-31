//! Per-tensor reader for a GGUF checkpoint of one file or one split set.
//!
//! `GgufWeights` is portable: it parses the header once, checks every tensor's type up front,
//! and then reads tensors on request. By default it uses positioned file reads without mapping the
//! file. With admitted opt-in shared immutable host-weight backing, reads copy through a
//! reclaimable read-only `MAP_SHARED` backing and fall back cleanly to positioned reads under
//! pressure. `read_tensor` reads one tensor at a time into a transient owned buffer, so its peak
//! host memory is the largest tensor, not the file. Device upload belongs to the CUDA adapter, not
//! to this module.
//!
//! `read_range` reads any byte range of one tensor into the caller's buffer. Thus a caller that
//! cannot hold a whole tensor streams it in chunks and holds only one chunk at a time.
//!
//! A split set (`<stem>-00001-of-0000N.gguf` and its siblings) opens from any one of its shard
//! files. The reader finds the other shards by name in the same directory and checks that they form
//! one consistent set. It indexes every tensor of every shard under its own name. `header()` is the
//! joined view: the metadata of shard 1 and all tensors, each tensor with its shard number and its
//! offset inside that shard's file.

use std::{
    fs::File,
    io::{BufReader, ErrorKind},
    os::unix::fs::FileExt,
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    time::SystemTime,
};

use super::gguf::{ArrayMeta, GgufHeader, GgufTensor, GgufType, MetaValue};
use super::gguf_split::shard_name_of;
use super::host_backing::{
    HostBackingClass, LogicalBackingId, LogicalRegionKind, PARALLEL_COPY_MIN_BYTES,
    RegionStageOutcome, SharedHostWeightBacking, StreamingPteReaperGuard, WeightRegionExtent,
    host_weight_backing_enabled,
};
use crate::EngError;

/// Tensor types the CUDA path loads: F32 and F16 hold norms and small tables, every quantized
/// type with a native kernel (`GgufType::has_native_kernel`) holds matrices. Which role takes
/// which type is the model open's rule.
fn supported_type(ty: GgufType) -> bool {
    matches!(ty, GgufType::F32 | GgufType::F16) || ty.has_native_kernel()
}

/// Size limits checked before anything large is allocated.
#[derive(Debug, Clone, Copy)]
pub struct GgufLimits {
    /// Upper bound on the header and tensor table, passed to the header parser.
    pub max_header_bytes: u64,
    /// Upper bound on one tensor's payload, and so on one read buffer.
    pub max_tensor_bytes: u64,
}

/// An open GGUF checkpoint (one file or a split set) whose header and tensor types have
/// been checked.
#[derive(Debug)]
pub struct GgufWeights {
    /// One handle per shard, in shard order. One entry for a single file.
    files: Vec<File>,
    paths: Vec<PathBuf>,
    /// The length of each file at open.
    file_lens: Vec<u64>,
    /// The modification timestamp of each file at open.
    file_mtimes: Vec<SystemTime>,
    header: GgufHeader,
    /// The tensors a family's inventory names as dense projections (see [`Self::mark_dense`]).
    #[cfg(feature = "native-cuda")]
    dense: std::collections::HashSet<String>,
    /// The tensors a family explicitly opts into raw BF16 upload (see [`Self::mark_raw_bf16`]).
    #[cfg(feature = "native-cuda")]
    raw_bf16: std::collections::HashSet<String>,
    /// Fast lock-free indicator so default-off positioned reads avoid touching `host_backing`.
    has_backing: AtomicBool,
    /// Optional admitted read-only shared host-weight backing over the open shard files.
    host_backing: Mutex<Option<Arc<SharedHostWeightBacking>>>,
    /// Runtime-discovered rotational block device capability (Linux sysfs `queue/rotational == 1`).
    is_rotational: bool,
    /// Explicit `FIFI_LOAD_READ_THREADS` override state recorded at open.
    explicit_read_threads: bool,
}

/// A logical tensor over one stored tensor: the whole of it, or a contiguous range of its rows. A
/// fused checkpoint layout stores matrices that read the same input side by side as one tensor. A
/// row of a quantized tensor is whole encoded blocks. For both reasons, such a range is a byte span
/// of the stored tensor. A reader goes through the span and sees the logical tensor whichever way
/// the file stores it. A capability of the weight reader, not of a family: any loader whose
/// checkpoint stores matrices side by side reads them through it.
#[cfg_attr(
    not(any(test, all(feature = "native-cuda", target_os = "linux"))),
    expect(dead_code, reason = "the Qwen loader is its first user")
)]
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct TensorSpan {
    /// The stored tensor.
    pub(crate) name: String,
    /// Stored bytes before the span: whole rows of the stored tensor.
    pub(crate) offset: u64,
    /// Stored bytes of the span.
    pub(crate) len: u64,
}

#[cfg_attr(
    not(any(test, all(feature = "native-cuda", target_os = "linux"))),
    expect(dead_code, reason = "the Qwen loader is its first user")
)]
impl TensorSpan {
    /// The span of a whole tensor of `len` stored bytes.
    #[cfg(test)]
    pub(crate) fn whole(name: impl Into<String>, len: u64) -> Self {
        Self {
            name: name.into(),
            offset: 0,
            len,
        }
    }

    /// The `len` stored bytes of tensor `name` that follow its first `offset` bytes.
    pub(crate) fn new(name: impl Into<String>, offset: u64, len: u64) -> Self {
        Self {
            name: name.into(),
            offset,
            len,
        }
    }
}

impl GgufWeights {
    /// Opens `path` and checks the header, the recorded header hash, the split
    /// metadata, every tensor's type, and every tensor's size.
    ///
    /// The header parser already checks that every tensor range lies inside
    /// the file. A tensor of an unsupported type, a missing or inconsistent
    /// shard of a split set, or a hash mismatch fails with `EngError::Checkpoint`.
    /// A tensor above `limits.max_tensor_bytes` fails with `EngError::MemoryPlan`.
    ///
    /// `path` may be any shard of a split set. The set opens as a whole. The call compares
    /// `header_sha256` with the header digest of shard 1.
    pub(crate) fn open(
        path: &Path,
        limits: GgufLimits,
        header_sha256: Option<&str>,
    ) -> Result<Self, EngError> {
        Self::open_checked(path, limits, header_sha256, true)
    }

    /// [`Self::open`] without the check of tensor types: every type the header reader can
    /// size is accepted. A loader that maps the tensors itself and refuses the types its
    /// kernels lack uses this.
    pub(crate) fn open_any_type(
        path: &Path,
        limits: GgufLimits,
        header_sha256: Option<&str>,
    ) -> Result<Self, EngError> {
        Self::open_checked(path, limits, header_sha256, false)
    }

    fn open_checked(
        path: &Path,
        limits: GgufLimits,
        header_sha256: Option<&str>,
        check_types: bool,
    ) -> Result<Self, EngError> {
        let (first_file, first_len, first_mtime, first) = open_one(path, limits)?;
        let Some(split) = first.split().filter(|split| split.count > 1) else {
            if let Some(expected) = header_sha256 {
                first.check_header_sha256(expected)?;
            }
            check_tensors(&first, limits, check_types)?;
            let is_rotational = file_is_rotational(&first_file);
            let explicit_read_threads = Self::env_read_threads_override().is_some();
            return Ok(Self {
                files: vec![first_file],
                paths: vec![path.to_path_buf()],
                file_lens: vec![first_len],
                file_mtimes: vec![first_mtime],
                header: first,
                #[cfg(feature = "native-cuda")]
                dense: Default::default(),
                #[cfg(feature = "native-cuda")]
                raw_bf16: Default::default(),
                has_backing: AtomicBool::new(false),
                host_backing: Mutex::new(None),
                is_rotational,
                explicit_read_threads,
            });
        };
        let name = shard_name_of(path).ok_or_else(|| {
            checkpoint(format!(
                "{} is shard {} of a split GGUF set of {}, but its file name does not follow \
                 the <name>-00001-of-0000N.gguf pattern, so the other shards cannot be found",
                path.display(),
                split.no + 1,
                split.count
            ))
        })?;
        if u64::from(name.number) != split.no + 1 || u64::from(name.count) != split.count {
            return Err(checkpoint(format!(
                "{}: the file name says shard {} of {}, the file's own split metadata says shard \
                 {} of {}",
                path.display(),
                name.number,
                name.count,
                split.no + 1,
                split.count
            )));
        }
        let mut opened = Vec::new();
        let mut paths = Vec::new();
        let mut handed = Some((first_file, first_len, first_mtime, first));
        for number in 1..=name.count {
            let shard_path = name.sibling(path, number);
            if number == name.number
                && let Some(one) = handed.take()
            {
                opened.push(one);
                paths.push(shard_path);
                continue;
            }
            if !shard_path.is_file() {
                return Err(checkpoint(format!(
                    "split GGUF set is incomplete: shard {number} of {} is missing ({})",
                    name.count,
                    shard_path.display()
                )));
            }
            let one = open_one(&shard_path, limits).map_err(|error| match error {
                EngError::Checkpoint(message) => EngError::Checkpoint(format!(
                    "split GGUF shard {number} of {} ({}): {message}",
                    name.count,
                    shard_path.display()
                )),
                other => other,
            })?;
            opened.push(one);
            paths.push(shard_path);
        }
        let mut files = Vec::new();
        let mut file_lens = Vec::new();
        let mut file_mtimes = Vec::new();
        let mut headers = Vec::new();
        for ((file, len, mtime, header), shard_path) in opened.into_iter().zip(&paths) {
            let shard = headers.len();
            if header
                .split()
                .is_none_or(|info| info.count != split.count || info.no != shard as u64)
            {
                return Err(checkpoint(format!(
                    "{} is not shard {} of {}: its split metadata names another position or \
                     another set",
                    shard_path.display(),
                    shard + 1,
                    split.count
                )));
            }
            files.push(file);
            file_lens.push(len);
            file_mtimes.push(mtime);
            headers.push(header);
        }
        let header = GgufHeader::merge_split(headers)?;
        if let Some(expected) = header_sha256 {
            header.check_header_sha256(expected)?;
        }
        check_tensors(&header, limits, check_types)?;
        let is_rotational = files.iter().any(file_is_rotational);
        let explicit_read_threads = Self::env_read_threads_override().is_some();
        Ok(Self {
            files,
            paths,
            file_lens,
            file_mtimes,
            header,
            #[cfg(feature = "native-cuda")]
            dense: Default::default(),
            #[cfg(feature = "native-cuda")]
            raw_bf16: Default::default(),
            has_backing: AtomicBool::new(false),
            host_backing: Mutex::new(None),
            is_rotational,
            explicit_read_threads,
        })
    }

    /// Attaches an admitted [`SharedHostWeightBacking`] handle directly to this checkpoint reader.
    #[cfg(test)]
    pub(crate) fn attach_host_backing(&self, backing: Arc<SharedHostWeightBacking>) {
        let mut guard = self.host_backing.lock().unwrap_or_else(|e| e.into_inner());
        *guard = Some(backing);
        self.has_backing.store(true, Ordering::Release);
    }

    /// Starts overlapped background `MADV_DONTNEED` PTE release on the currently attached host
    /// weight backing. Thus transient worker uploads keep `VmRSS` bounded and drop final `munmap`
    /// latency to <1 ms without evicting OS page cache.
    #[cfg_attr(
        not(feature = "native-cuda"),
        allow(dead_code, reason = "called by the CUDA borrowed loader RAII guard")
    )]
    pub(crate) fn begin_streaming_pte_release(&self) -> Option<StreamingPteReaperGuard> {
        self.current_host_backing()
            .and_then(|backing| backing.start_streaming_pte_release())
    }

    /// Detaches any attached shared host-weight backing and reverts subsequent reads to positioned
    /// file I/O (`pread`). For a true `drop_page_cache`, the method also releases clean OS page
    /// cache via [`SharedHostWeightBacking::reclaim_under_pressure`]. Otherwise, it drops only this
    /// process's VMA, so OS page cache stays warm while `VmRSS` drops back to baseline.
    #[cfg_attr(
        not(any(test, feature = "native-cuda")),
        allow(
            dead_code,
            reason = "called by the CUDA borrowed loader RAII guard and unit tests"
        )
    )]
    pub(crate) fn detach_host_backing(&self, drop_page_cache: bool) -> u64 {
        let taken = {
            let mut guard = self.host_backing.lock().unwrap_or_else(|e| e.into_inner());
            self.has_backing.store(false, Ordering::Release);
            guard.take()
        };
        match taken {
            Some(backing) if drop_page_cache => backing.reclaim_under_pressure(),
            Some(backing) => backing.total_bytes(),
            None => 0,
        }
    }

    /// Reclaims any attached shared host-weight backing (including OS page cache) and reverts
    /// subsequent reads to positioned file I/O (`pread`).
    #[cfg(test)]
    pub(crate) fn reclaim_host_backing(&self) -> u64 {
        self.detach_host_backing(true)
    }

    /// Transactionally admits and attaches read-only shared host-weight backing with
    /// `FIFI_HOST_WEIGHT_BACKING` enabled and a host/device topology that admits it.
    ///
    /// Returns `(backing_class, fallback_reason, attached_here)` for loader telemetry and transient
    /// VMA cleanup. On refusal, the method never fails loading and falls back cleanly to positioned
    /// file reads (`pread`).
    #[cfg_attr(
        not(any(test, feature = "native-cuda")),
        allow(
            dead_code,
            reason = "called by the CUDA borrowed loader and unit tests"
        )
    )]
    pub(crate) fn maybe_attach_host_backing(
        &self,
        integrated_device: bool,
    ) -> (&'static str, Option<&'static str>, bool) {
        if !host_weight_backing_enabled() {
            return (
                HostBackingClass::ColdStorageFallback.as_str(),
                Some("switch_disabled"),
                false,
            );
        }
        {
            let guard = self.host_backing.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(existing) = guard.as_ref()
                && !existing.is_reclaimed()
            {
                return (existing.class().as_str(), None, false);
            }
        }
        match SharedHostWeightBacking::from_open_shards(
            &self.files,
            &self.paths,
            &self.file_lens,
            &self.file_mtimes,
            integrated_device,
        ) {
            Ok(Ok(backing)) => {
                let class = backing.class().as_str();
                let mut guard = self.host_backing.lock().unwrap_or_else(|e| e.into_inner());
                *guard = Some(backing);
                self.has_backing.store(true, Ordering::Release);
                (class, None, true)
            }
            Ok(Err(reason)) => (
                HostBackingClass::ColdStorageFallback.as_str(),
                Some(reason),
                false,
            ),
            Err(_) => (
                HostBackingClass::ColdStorageFallback.as_str(),
                Some("map_open_failed"),
                false,
            ),
        }
    }

    /// Returns the lock-free attachment bit for a [`SharedHostWeightBacking`] (not a live
    /// reclamation check). `copy_range` handles concurrent reclaim/detach by falling back
    /// to `pread`.
    #[cfg_attr(
        not(feature = "native-cuda"),
        allow(dead_code, reason = "used by CompactedExpertStore")
    )]
    pub(crate) fn has_host_backing(&self) -> bool {
        self.has_backing.load(Ordering::Acquire)
    }

    fn current_host_backing(&self) -> Option<Arc<SharedHostWeightBacking>> {
        if !self.has_backing.load(Ordering::Acquire) {
            return None;
        }
        self.host_backing
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// Stable logical identity of any attached shared host-weight backing.
    #[cfg_attr(
        not(test),
        allow(dead_code, reason = "queried by region-level telemetry and tests")
    )]
    pub(crate) fn host_backing_logical_id(&self) -> Option<LogicalBackingId> {
        self.current_host_backing()
            .filter(|b| !b.is_reclaimed())
            .map(|b| b.logical_id())
    }

    /// Translates a logical tensor byte range `(name, offset, len)` into an independently
    /// stageable [`WeightRegionExtent`] on its owning shard.
    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "independent tensor/layer/expert-block region extent builder for shared loaders"
        )
    )]
    pub(crate) fn tensor_region_extent(
        &self,
        name: &str,
        offset: u64,
        len: u64,
        kind: LogicalRegionKind,
    ) -> Result<WeightRegionExtent, EngError> {
        let tensor = self.tensor(name)?;
        let end = offset.checked_add(len);
        if end.is_none_or(|end| end > tensor.byte_len()) {
            return Err(EngError::BadRequest(format!(
                "gguf: region of {len} bytes at offset {offset} lies outside tensor {name} of {} bytes",
                tensor.byte_len()
            )));
        }
        let abs = tensor.abs_offset().checked_add(offset).ok_or_else(|| {
            checkpoint(format!("tensor {name} offset {offset} overflows the file"))
        })?;
        Ok(WeightRegionExtent::new(tensor.shard(), abs, len, kind))
    }

    /// Independently stages one tensor, layer-group, or expert-block byte range through the
    /// attached shared host-weight backing without requiring whole-checkpoint staging. Returns
    /// `Ok(None)` without an active shared backing (cold fallback).
    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "independent tensor/layer/expert-block region staging entry point"
        )
    )]
    pub(crate) fn stage_tensor_region(
        &self,
        name: &str,
        offset: u64,
        len: u64,
        kind: LogicalRegionKind,
        cancel: &AtomicBool,
    ) -> Result<Option<RegionStageOutcome>, EngError> {
        let extent = self.tensor_region_extent(name, offset, len, kind)?;
        let Some(backing) = self.current_host_backing() else {
            return Ok(None);
        };
        if backing.is_reclaimed() {
            return Ok(None);
        }
        backing.stage_region(extent, cancel).map(Some)
    }

    /// Records the tensors the family's inventory names as dense projections. A native load encodes
    /// one of these that the file stores as F32, F16 or BF16 to Q8_0 blocks. Its matvec and GEMM
    /// read that form. A tensor not named loads as the file has it. The model opener sets this from
    /// its plan. Thus every load of the model's weights, whole, partial or sliced, applies the same
    /// set, and no caller can leave it out.
    #[cfg(feature = "native-cuda")]
    pub(crate) fn mark_dense<'n>(&mut self, names: impl IntoIterator<Item = &'n str>) {
        self.dense = names.into_iter().map(str::to_owned).collect();
    }

    /// Whether the family's inventory names `name` a dense projection.
    #[cfg(feature = "native-cuda")]
    pub(crate) fn is_dense(&self, name: &str) -> bool {
        self.dense.contains(name)
    }

    /// Records BF16 matrices a family explicitly consumes in native BF16 kernels without Q8_0
    /// encoding. Unmarked 2D BF16 matrices stay rejected by native CUDA loads.
    #[cfg(feature = "native-cuda")]
    pub(crate) fn mark_raw_bf16<'n>(&mut self, names: impl IntoIterator<Item = &'n str>) {
        self.raw_bf16 = names.into_iter().map(str::to_owned).collect();
    }

    /// Whether the family opts `name` into raw native BF16 upload.
    #[cfg(feature = "native-cuda")]
    pub(crate) fn is_raw_bf16(&self, name: &str) -> bool {
        self.raw_bf16.contains(name)
    }

    /// The shard files in order. One path for a single file.
    pub(crate) fn paths(&self) -> &[PathBuf] {
        &self.paths
    }

    /// The length of each shard file at open, in shard order.
    #[allow(
        dead_code,
        reason = "read by the expert index, which only the CUDA build's start reaches"
    )]
    pub(crate) fn shard_lens(&self) -> &[u64] {
        &self.file_lens
    }

    /// Whether the checkpoint is a split set of more than one file.
    pub(crate) fn is_split(&self) -> bool {
        self.files.len() > 1
    }

    /// Fails for a split set. A caller that addresses tensor bytes by file offset through its own
    /// handle on one path reads the wrong bytes of a set. Such a caller names itself in `what`.
    pub(crate) fn require_single_file(&self, what: &str) -> Result<(), EngError> {
        if self.is_split() {
            return Err(checkpoint(format!(
                "{what} reads tensor bytes by file offset and does not take a split GGUF set \
                 ({} shards starting at {}); merge the shards into one file",
                self.files.len(),
                self.paths[0].display()
            )));
        }
        Ok(())
    }

    pub(crate) fn header(&self) -> &GgufHeader {
        &self.header
    }

    /// Optional reporting only. Do not reopen a path after the load. Do not name
    /// a partial set after a change to any backing file.
    pub(crate) fn sampled_identity(&self) -> Option<String> {
        let unchanged = || {
            self.files.iter().enumerate().all(|(i, file)| {
                file.metadata().is_ok_and(|meta| {
                    meta.len() == self.file_lens[i]
                        && meta.modified().ok() == Some(self.file_mtimes[i])
                })
            })
        };
        if !unchanged() {
            return None;
        }
        let digest =
            super::gguf_identity::digest_from_files(&self.header, &self.files, None).ok()?;
        unchanged().then(|| super::sha256_hex(&digest))
    }

    /// The open file of shard 1 (the whole file outside a split set). The CUDA loader drops its
    /// page cache. The handle is read-only.
    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    pub(crate) fn file(&self) -> &File {
        &self.files[0]
    }

    /// Every open shard file in order. Read-only handles.
    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    pub(crate) fn files(&self) -> &[File] {
        &self.files
    }

    /// The open file that holds `tensor`.
    #[cfg_attr(
        not(any(
            test,
            all(feature = "native-cuda", target_os = "linux"),
            all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
        )),
        expect(
            dead_code,
            reason = "used by the span reads and the CUDA/Metal loaders"
        )
    )]
    pub(crate) fn file_of(&self, tensor: &GgufTensor) -> &File {
        &self.files[tensor.shard()]
    }

    /// Reads one tensor's raw payload into a new buffer of exactly its length.
    ///
    /// The method checks the file length against the parsed header before and after the read.
    /// Thus a file replaced or truncated after `open` fails with `EngError::Checkpoint` instead of
    /// returning mixed bytes.
    pub(crate) fn read_tensor(&self, name: &str) -> Result<(GgufType, Vec<u8>), EngError> {
        let tensor = self.tensor(name)?;
        let len = usize::try_from(tensor.byte_len()).map_err(|_| {
            EngError::MemoryPlan(format!("gguf: tensor {name} does not fit in memory"))
        })?;
        let mut buf = crate::alloc_zeroed_bytes(name, len)?;
        self.read_range(name, 0, &mut buf)?;
        Ok((tensor.ggml_type(), buf))
    }

    /// Fills `buf` with the payload bytes of tensor `name` that start `offset`
    /// bytes into the tensor, so a caller can stream a tensor in chunks.
    ///
    /// The range must lie inside the tensor. One that does not (including an offset that overflows)
    /// fails with `EngError::BadRequest` before any read. An unknown name fails with
    /// `EngError::Checkpoint`, and so does a file length that differs from the parsed header. The
    /// method checks the file length after the read, and on read error before returning,
    /// so truncation preserves the `file length changed` diagnostic. Host backing checks shard size
    /// before copying. On a length-change error after reading starts, `buf` may hold partial bytes,
    /// and the caller must discard it.
    pub(crate) fn read_range(
        &self,
        name: &str,
        offset: u64,
        buf: &mut [u8],
    ) -> Result<(), EngError> {
        let tensor = self.tensor(name)?;
        let len = buf.len() as u64;
        let end = offset.checked_add(len);
        if end.is_none_or(|end| end > tensor.byte_len()) {
            return Err(EngError::BadRequest(format!(
                "gguf: range of {len} bytes at offset {offset} lies outside tensor {name} of {} bytes",
                tensor.byte_len()
            )));
        }
        // The header parser checked that the whole tensor lies inside the
        // file, so this sum stays below the file length.
        let at = tensor.abs_offset().checked_add(offset).ok_or_else(|| {
            checkpoint(format!("tensor {name} offset {offset} overflows the file"))
        })?;
        if let Some(backing) = self.current_host_backing()
            && backing.copy_range(tensor.shard(), at, buf, 1)?
        {
            return self.check_len(tensor.shard());
        }
        // A positioned read shares no file cursor, so concurrent callers on
        // one `GgufWeights` cannot receive each other's bytes. Check length once
        // after a successful read (and before surfacing a read error so truncation
        // keeps the `file length changed` diagnostic).
        if let Err(e) = self.files[tensor.shard()].read_exact_at(buf, at) {
            self.check_len(tensor.shard())?;
            return Err(read_error(name, &e));
        }
        self.check_len(tensor.shard())
    }

    /// Fills `buf` with the bytes of `span` that start `begin` bytes into the span. The range must
    /// lie inside the span and fails with `EngError::BadRequest` before any read. The stored
    /// tensor's checks of [`Self::read_range`] then apply.
    #[cfg_attr(
        not(any(test, all(feature = "native-cuda", target_os = "linux"))),
        expect(dead_code, reason = "the Qwen loader is its first user")
    )]
    pub(crate) fn read_span_range(
        &self,
        span: &TensorSpan,
        begin: u64,
        buf: &mut [u8],
    ) -> Result<(), EngError> {
        let len = buf.len() as u64;
        if begin.checked_add(len).is_none_or(|end| end > span.len) {
            return Err(EngError::BadRequest(format!(
                "gguf: range of {len} bytes at offset {begin} lies outside tensor {} of {} bytes",
                span.name, span.len
            )));
        }
        let at = span.offset.checked_add(begin).ok_or_else(|| {
            checkpoint(format!(
                "tensor {} offset {} overflows the file",
                span.name, begin
            ))
        })?;
        self.read_range(&span.name, at, buf)
    }

    /// The whole span and the stored tensor's type.
    #[cfg_attr(
        not(any(test, all(feature = "native-cuda", target_os = "linux"))),
        expect(dead_code, reason = "the Qwen loader is its first user")
    )]
    pub(crate) fn read_span(&self, span: &TensorSpan) -> Result<(GgufType, Vec<u8>), EngError> {
        let ty = self.tensor(&span.name)?.ggml_type();
        let len = usize::try_from(span.len).map_err(|_| {
            EngError::MemoryPlan(format!("gguf: tensor {} does not fit in memory", span.name))
        })?;
        let mut buf = crate::alloc_zeroed_bytes(&span.name, len)?;
        self.read_span_range(span, 0, &mut buf)?;
        Ok((ty, buf))
    }

    /// The shard that holds `span` and the byte offset in it where the span starts. A span
    /// that does not lie inside its stored tensor fails with `EngError::Checkpoint`.
    #[cfg_attr(
        not(any(test, all(feature = "native-cuda", target_os = "linux"))),
        expect(dead_code, reason = "the Qwen loader is its first user")
    )]
    pub(crate) fn span_location(&self, span: &TensorSpan) -> Result<(usize, u64), EngError> {
        let tensor = self.tensor(&span.name)?;
        let end = span.offset.checked_add(span.len);
        if end.is_none_or(|end| end > tensor.byte_len()) {
            return Err(checkpoint(format!(
                "tensor {} of {} bytes has no span of {} bytes at offset {}",
                span.name,
                tensor.byte_len(),
                span.len,
                span.offset
            )));
        }
        Ok((tensor.shard(), tensor.abs_offset() + span.offset))
    }

    /// Default worker count for [`Self::read_range_parallel`].
    #[cfg_attr(
        not(any(test, feature = "native-cuda")),
        expect(dead_code, reason = "used by the CUDA loader and unit tests")
    )]
    pub(crate) const DEFAULT_READ_THREADS: usize = 4;

    /// Upper bound on worker threads for [`Self::read_range_parallel`].
    pub(crate) const MAX_READ_THREADS: usize = 8;

    /// Parses `FIFI_LOAD_READ_THREADS` (`1..=MAX_READ_THREADS`), returning `None` for unset or invalid values.
    /// Single authoritative production reader for `FIFI_LOAD_READ_THREADS`.
    pub(crate) fn env_read_threads_override() -> Option<usize> {
        std::env::var("FIFI_LOAD_READ_THREADS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .map(|n| n.clamp(1, Self::MAX_READ_THREADS))
    }

    /// Minimum chunk size before [`Self::read_range_parallel`] spawns scoped worker threads.
    #[cfg_attr(
        not(any(
            test,
            feature = "native-cuda",
            all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
        )),
        expect(dead_code, reason = "used by the CUDA/Metal loaders and unit tests")
    )]
    const PARALLEL_READ_MIN_BYTES: usize = 4 << 20;

    /// Page-aligned stripe boundary for [`Self::read_range_parallel`].
    #[cfg_attr(
        not(any(
            test,
            feature = "native-cuda",
            all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
        )),
        expect(dead_code, reason = "used by the CUDA/Metal loaders and unit tests")
    )]
    const PARALLEL_READ_ALIGN: usize = 4096;

    /// Like [`Self::read_range`], splitting large buffers across up to `threads` scoped workers
    /// issuing concurrent `pread` (`read_exact_at`) calls against the same open shard descriptor.
    ///
    /// Falls back directly to [`Self::read_range`] for `threads <= 1` or a `buf.len()` below
    /// `PARALLEL_READ_MIN_BYTES` (4 MiB). Preserves identical bounds checks and before/after
    /// file-length validation.
    #[cfg_attr(
        not(any(
            test,
            feature = "native-cuda",
            all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
        )),
        expect(dead_code, reason = "used by the CUDA/Metal loaders and unit tests")
    )]
    pub(crate) fn read_range_parallel(
        &self,
        name: &str,
        offset: u64,
        buf: &mut [u8],
        threads: usize,
    ) -> Result<(), EngError> {
        self.read_range_parallel_with_min(name, offset, buf, threads, Self::PARALLEL_READ_MIN_BYTES)
    }

    /// Whether the underlying block device reported rotational media (`queue/rotational == 1`)
    /// at open time.
    #[cfg_attr(
        not(any(test, all(feature = "native-cuda", target_os = "linux"))),
        expect(dead_code, reason = "used by the Linux CUDA loader and unit tests")
    )]
    pub(crate) fn is_rotational(&self) -> bool {
        self.is_rotational
    }

    /// Effective parallel read worker count for `requested` workers after applying device
    /// rotation, shared host-backing, and explicit `FIFI_LOAD_READ_THREADS` rules.
    #[cfg_attr(
        not(any(test, all(feature = "native-cuda", target_os = "linux"))),
        expect(dead_code, reason = "used by the Linux CUDA loader and unit tests")
    )]
    pub(crate) fn effective_read_threads(&self, requested: usize) -> usize {
        self.effective_read_threads_with_backing(
            requested,
            self.has_backing.load(Ordering::Acquire),
        )
    }

    #[cfg_attr(
        not(any(
            test,
            feature = "native-cuda",
            all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
        )),
        expect(dead_code, reason = "used by the CUDA/Metal loaders and unit tests")
    )]
    fn effective_read_threads_with_backing(&self, requested: usize, has_backing: bool) -> usize {
        effective_parallel_workers(
            requested,
            Self::MAX_READ_THREADS,
            self.is_rotational,
            has_backing,
            self.explicit_read_threads,
        )
    }

    #[cfg_attr(
        not(any(
            test,
            feature = "native-cuda",
            all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
        )),
        expect(dead_code, reason = "used by the CUDA/Metal loaders and unit tests")
    )]
    fn read_range_parallel_with_min(
        &self,
        name: &str,
        offset: u64,
        buf: &mut [u8],
        threads: usize,
        min_bytes: usize,
    ) -> Result<(), EngError> {
        let has_backing = self.has_backing.load(Ordering::Acquire);
        let workers = self.effective_read_threads_with_backing(threads, has_backing);
        let below_min =
            buf.len() < min_bytes && (!has_backing || buf.len() < PARALLEL_COPY_MIN_BYTES);
        if workers <= 1 || below_min {
            return self.read_range(name, offset, buf);
        }
        let tensor = self.tensor(name)?;
        let len = buf.len() as u64;
        let end = offset.checked_add(len);
        if end.is_none_or(|end| end > tensor.byte_len()) {
            return Err(EngError::BadRequest(format!(
                "gguf: range of {len} bytes at offset {offset} lies outside tensor {name} of {} bytes",
                tensor.byte_len()
            )));
        }
        let at = tensor.abs_offset().checked_add(offset).ok_or_else(|| {
            checkpoint(format!("tensor {name} offset {offset} overflows the file"))
        })?;
        self.check_len(tensor.shard())?;
        if let Some(backing) = self.current_host_backing()
            && backing.copy_range(tensor.shard(), at, buf, workers)?
        {
            return self.check_len(tensor.shard());
        }
        if buf.len() < min_bytes {
            self.files[tensor.shard()]
                .read_exact_at(buf, at)
                .map_err(|e| read_error(name, &e))?;
            return self.check_len(tensor.shard());
        }
        let raw_chunk = buf.len().div_ceil(workers);
        let chunk_size = raw_chunk
            .div_ceil(Self::PARALLEL_READ_ALIGN)
            .saturating_mul(Self::PARALLEL_READ_ALIGN)
            .max(Self::PARALLEL_READ_ALIGN);
        let file = &self.files[tensor.shard()];
        if chunk_size >= buf.len() {
            file.read_exact_at(buf, at)
                .map_err(|e| read_error(name, &e))?;
            return self.check_len(tensor.shard());
        }
        let mut pieces = buf.chunks_mut(chunk_size);
        let first = pieces.next().expect("non-empty buffer");
        let mut cur_at = at + first.len() as u64;
        let read_err: Result<(), std::io::Error> = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(workers - 1);
            for piece in pieces {
                let piece_at = cur_at;
                cur_at += piece.len() as u64;
                handles.push(scope.spawn(move || file.read_exact_at(piece, piece_at)));
            }
            let mut outcome = file.read_exact_at(first, at);
            for handle in handles {
                match handle.join() {
                    Ok(res) => {
                        if outcome.is_ok() {
                            outcome = res;
                        }
                    }
                    Err(_) => {
                        if outcome.is_ok() {
                            outcome = Err(std::io::Error::other("parallel reader thread panicked"));
                        }
                    }
                }
            }
            outcome
        });
        read_err.map_err(|e| read_error(name, &e))?;
        self.check_len(tensor.shard())
    }

    /// Fills each buffer from its shard file at the given absolute offset, as `reads` lists
    /// `(shard, file offset, buffer)`. Every range must lie inside its shard's length at open
    /// (`EngError::BadRequest` before any read otherwise). The method checks each distinct
    /// shard's length once before and once after the reads, so a file changed since open fails
    /// the whole call.
    #[cfg_attr(
        not(any(test, feature = "native-cuda")),
        allow(dead_code, reason = "shared by tests and CUDA expert staging")
    )]
    pub(crate) fn read_file_ranges(
        &self,
        reads: &mut [(usize, u64, &mut [u8])],
    ) -> Result<(), EngError> {
        for (shard, offset, buf) in reads.iter() {
            let len =
                self.file_lens.get(*shard).copied().ok_or_else(|| {
                    EngError::BadRequest(format!("gguf: shard {shard} is not open"))
                })?;
            let end = offset.checked_add(buf.len() as u64);
            if end.is_none_or(|end| end > len) {
                return Err(EngError::BadRequest(format!(
                    "gguf: {} bytes at offset {offset} lie outside shard {shard} of {len} bytes",
                    buf.len()
                )));
            }
        }
        let mut pre_checked: Vec<usize> = Vec::new();
        for (shard, _, _) in reads.iter() {
            if !pre_checked.contains(shard) {
                self.check_len(*shard)?;
                pre_checked.push(*shard);
            }
        }
        let backing = self.current_host_backing();
        for (shard, offset, buf) in reads.iter_mut() {
            if let Some(ref shared) = backing
                && shared.copy_range(*shard, *offset, buf, 1)?
            {
                continue;
            }
            self.files[*shard]
                .read_exact_at(buf, *offset)
                .map_err(|e| read_error(&format!("shard {shard}"), &e))?;
        }
        let mut checked: Vec<usize> = Vec::new();
        for (shard, _, _) in reads.iter() {
            if !checked.contains(shard) {
                self.check_len(*shard)?;
                checked.push(*shard);
            }
        }
        Ok(())
    }

    /// Reads fixed-width slices indexed by `ids` from tensor `name` directly into `dst`. The method
    /// coalesces contiguous increasing runs (`id[i + 1] == id[i] + 1`) into a single positioned
    /// read per run. It delegates to [`Self::read_file_ranges`], so the call checks shard length
    /// once before and once after the batch rather than twice per slice.
    #[cfg_attr(
        not(any(test, feature = "native-cuda")),
        allow(dead_code, reason = "called by CUDA expert_store::stage_into")
    )]
    pub(crate) fn read_tensor_runs(
        &self,
        name: &str,
        slice_bytes: usize,
        ids: &[u16],
        dst: &mut [u8],
    ) -> Result<(), EngError> {
        let expected = ids
            .len()
            .checked_mul(slice_bytes)
            .ok_or_else(|| EngError::BadRequest("gguf: run read size overflows".into()))?;
        if dst.len() != expected {
            return Err(EngError::BadRequest(format!(
                "gguf: run read buffer is {} bytes, expected {expected}",
                dst.len()
            )));
        }
        if ids.is_empty() || slice_bytes == 0 {
            return Ok(());
        }
        let tensor = self.tensor(name)?;
        let shard = tensor.shard();
        let tensor_base = tensor.abs_offset();
        let tensor_len = tensor.byte_len();
        let mut reads: Vec<(usize, u64, &mut [u8])> = Vec::with_capacity(ids.len());
        let mut rest = dst;
        let mut idx = 0usize;
        while idx < ids.len() {
            let start_id = usize::from(ids[idx]);
            let mut run = 1usize;
            while idx + run < ids.len() && usize::from(ids[idx + run]) == start_id + run {
                run += 1;
            }
            let rel_off = (start_id as u64)
                .checked_mul(slice_bytes as u64)
                .ok_or_else(|| EngError::BadRequest("gguf: slice offset overflows".into()))?;
            let run_bytes = run
                .checked_mul(slice_bytes)
                .ok_or_else(|| EngError::BadRequest("gguf: run byte length overflows".into()))?;
            if rel_off
                .checked_add(run_bytes as u64)
                .is_none_or(|end| end > tensor_len)
            {
                return Err(EngError::BadRequest(format!(
                    "gguf: run of {run_bytes} bytes at offset {rel_off} lies outside tensor {name} of {tensor_len} bytes"
                )));
            }
            let abs_off = tensor_base.checked_add(rel_off).ok_or_else(|| {
                checkpoint(format!("tensor {name} offset {rel_off} overflows the file"))
            })?;
            let (chunk, tail) = rest.split_at_mut(run_bytes);
            reads.push((shard, abs_off, chunk));
            rest = tail;
            idx += run;
        }
        self.read_file_ranges(&mut reads)
    }

    /// Fills buf with header bytes at file offset offset of shard 1 (the file itself
    /// outside a split set), where the metadata lives.
    ///
    /// The range must lie inside the parsed header extent: one that does not
    /// fails with EngError::BadRequest before any read. The file length is
    /// checked before and after the read as in read_range, so a file replaced
    /// after open fails with EngError::Checkpoint.
    pub(crate) fn read_header_range(&self, offset: u64, buf: &mut [u8]) -> Result<(), EngError> {
        let end = offset.checked_add(buf.len() as u64);
        if end.is_none_or(|end| end > self.header.data_start()) {
            return Err(EngError::BadRequest(format!(
                "gguf: header range of {} bytes at offset {offset} lies outside the header",
                buf.len()
            )));
        }
        self.check_len(0)?;
        self.files[0]
            .read_exact_at(buf, offset)
            .map_err(|e| read_error("metadata array", &e))?;
        self.check_len(0)
    }

    fn meta_array(
        &self,
        key: &str,
        elem_types: &[u32],
        max_len: usize,
    ) -> Result<Option<ArrayMeta>, EngError> {
        let Some(value) = self.header.meta(key) else {
            return Ok(None);
        };
        let MetaValue::Array(arr) = value else {
            return Err(checkpoint(format!(
                "metadata key {key} is not a GGUF array"
            )));
        };
        if !elem_types.contains(&arr.elem_type) {
            let expected = elem_types
                .iter()
                .map(u32::to_string)
                .collect::<Vec<_>>()
                .join(" or ");
            return Err(checkpoint(format!(
                "metadata key {key} has array elem_type {}, expected {expected}",
                arr.elem_type
            )));
        }
        if arr.len > max_len as u64 {
            return Err(checkpoint(format!(
                "metadata key {key} has length {}, above limit {max_len}",
                arr.len
            )));
        }
        Ok(Some(arr.clone()))
    }

    /// Reads an optional GGUF `f32` metadata array with length bounded by `max_len`.
    pub(crate) fn read_meta_f32_array(
        &self,
        key: &str,
        max_len: usize,
    ) -> Result<Option<Vec<f32>>, EngError> {
        let Some(arr) = self.meta_array(key, &[6], max_len)? else {
            return Ok(None);
        };
        let need = (arr.len as usize)
            .checked_mul(4)
            .ok_or_else(|| checkpoint(format!("metadata key {key} byte length overflows")))?;
        if arr.byte_range.end.saturating_sub(arr.byte_range.start) != need as u64 {
            return Err(checkpoint(format!(
                "metadata key {key} byte range disagrees with {} f32 elements",
                arr.len
            )));
        }
        let mut raw = vec![0u8; need];
        self.read_header_range(arr.byte_range.start, &mut raw)?;
        Ok(Some(
            raw.as_chunks::<4>()
                .0
                .iter()
                .map(|&c| f32::from_le_bytes(c))
                .collect(),
        ))
    }

    /// Reads an optional GGUF `u32` or non-negative `i32` metadata array bounded by `max_len`.
    pub(crate) fn read_meta_u32_array(
        &self,
        key: &str,
        max_len: usize,
    ) -> Result<Option<Vec<u32>>, EngError> {
        let Some(arr) = self.meta_array(key, &[4, 5], max_len)? else {
            return Ok(None);
        };
        let need = (arr.len as usize)
            .checked_mul(4)
            .ok_or_else(|| checkpoint(format!("metadata key {key} byte length overflows")))?;
        if arr.byte_range.end.saturating_sub(arr.byte_range.start) != need as u64 {
            return Err(checkpoint(format!(
                "metadata key {key} byte range disagrees with {} u32 elements",
                arr.len
            )));
        }
        let mut raw = vec![0u8; need];
        self.read_header_range(arr.byte_range.start, &mut raw)?;
        if arr.elem_type == 4 {
            return Ok(Some(
                raw.as_chunks::<4>()
                    .0
                    .iter()
                    .map(|&c| u32::from_le_bytes(c))
                    .collect(),
            ));
        }
        let mut out = Vec::with_capacity(arr.len as usize);
        for &c in raw.as_chunks::<4>().0 {
            let v = i32::from_le_bytes(c);
            let u = u32::try_from(v).map_err(|_| {
                checkpoint(format!(
                    "metadata key {key} contains negative i32 value {v}"
                ))
            })?;
            out.push(u);
        }
        Ok(Some(out))
    }

    /// Reads an optional GGUF string metadata array bounded by `max_len` items and `max_bytes`.
    pub(crate) fn read_meta_string_array(
        &self,
        key: &str,
        max_len: usize,
        max_bytes: usize,
    ) -> Result<Option<Vec<String>>, EngError> {
        let Some(arr) = self.meta_array(key, &[8], max_len)? else {
            return Ok(None);
        };
        let span = arr.byte_range.end.saturating_sub(arr.byte_range.start);
        if span > max_bytes as u64 {
            return Err(checkpoint(format!(
                "metadata key {key} string array uses {span} bytes, above limit {max_bytes}"
            )));
        }
        let mut raw = vec![0u8; span as usize];
        self.read_header_range(arr.byte_range.start, &mut raw)?;
        let mut out = Vec::with_capacity(arr.len as usize);
        let mut at = 0usize;
        for _ in 0..arr.len {
            let len_end = at
                .checked_add(8)
                .ok_or_else(|| checkpoint(format!("metadata key {key} is truncated")))?;
            let Some(len_bytes) = raw.get(at..len_end) else {
                return Err(checkpoint(format!("metadata key {key} is truncated")));
            };
            let slen = u64::from_le_bytes(len_bytes.try_into().expect("8 bytes"));
            at = len_end;
            let slen = usize::try_from(slen)
                .map_err(|_| checkpoint(format!("metadata key {key} string length overflows")))?;
            let end = at
                .checked_add(slen)
                .ok_or_else(|| checkpoint(format!("metadata key {key} string length overflows")))?;
            let Some(bytes) = raw.get(at..end) else {
                return Err(checkpoint(format!(
                    "metadata key {key} string is truncated"
                )));
            };
            let text = std::str::from_utf8(bytes)
                .map_err(|_| checkpoint(format!("metadata key {key} contains invalid UTF-8")))?;
            out.push(text.to_owned());
            at = end;
        }
        if at != raw.len() {
            return Err(checkpoint(format!(
                "metadata key {key} has trailing bytes after {} strings",
                arr.len
            )));
        }
        Ok(Some(out))
    }

    fn tensor(&self, name: &str) -> Result<&GgufTensor, EngError> {
        self.header
            .tensor(name)
            .ok_or_else(|| checkpoint(format!("tensor {name} is not in the file")))
    }

    fn check_len(&self, shard: usize) -> Result<(), EngError> {
        let now = current_len(&self.files[shard])?;
        if now != self.file_lens[shard] {
            return Err(checkpoint(format!(
                "file length changed from {} to {now} after open",
                self.file_lens[shard]
            )));
        }
        Ok(())
    }
}

/// Opens one file through the local-storage guard and parses its header.
fn open_one(
    path: &Path,
    limits: GgufLimits,
) -> Result<(File, u64, SystemTime, GgufHeader), EngError> {
    crate::storage_guard::require_local(path, "model weights")?;
    let file = File::open(path).map_err(|e| io_error(path, &e))?;
    let meta = file.metadata().map_err(|e| io_error(path, &e))?;
    let file_len = meta.len();
    let file_mtime = meta.modified().map_err(|e| io_error(path, &e))?;
    let header = GgufHeader::parse(
        &mut BufReader::new(&file),
        file_len,
        limits.max_header_bytes,
    )?;
    Ok((file, file_len, file_mtime, header))
}

fn check_tensors(
    header: &GgufHeader,
    limits: GgufLimits,
    check_types: bool,
) -> Result<(), EngError> {
    for tensor in header.tensors() {
        check_tensor(tensor, limits.max_tensor_bytes, check_types)?;
    }
    Ok(())
}

fn check_tensor(
    tensor: &GgufTensor,
    max_tensor_bytes: u64,
    check_types: bool,
) -> Result<(), EngError> {
    let ty = tensor.ggml_type();
    // A BF16 norm or gate vector is widened to F32 at load, so it is a supported tensor.
    let widened = ty == GgufType::Bf16 && tensor.is_small_half_vector();
    if check_types && !supported_type(ty) && !widened {
        return Err(checkpoint(format!(
            "tensor {} has unsupported type {}",
            tensor.name(),
            ty.name()
        )));
    }
    if tensor.byte_len() > max_tensor_bytes {
        return Err(EngError::MemoryPlan(format!(
            "gguf: tensor {} has {} bytes, above the limit of {max_tensor_bytes}",
            tensor.name(),
            tensor.byte_len()
        )));
    }
    Ok(())
}

fn current_len(file: &File) -> Result<u64, EngError> {
    file.metadata()
        .map(|meta| meta.len())
        .map_err(|e| checkpoint(format!("cannot read file metadata: {e}")))
}

#[cfg(any(test, target_os = "linux"))]
fn linux_dev_major_minor(dev: u64) -> (u64, u64) {
    let major = ((dev & 0x0000_0000_000f_ff00) >> 8) | ((dev & 0xffff_f000_0000_0000) >> 32);
    let minor = (dev & 0x0000_0000_0000_00ff) | ((dev & 0x0000_0fff_fff0_0000) >> 12);
    (major, minor)
}

#[cfg(target_os = "linux")]
fn file_is_rotational(file: &File) -> bool {
    use std::os::unix::fs::MetadataExt;
    let Ok(meta) = file.metadata() else {
        return false;
    };
    let (maj, min) = linux_dev_major_minor(meta.dev());
    for rel in ["queue/rotational", "../queue/rotational"] {
        let path = format!("/sys/dev/block/{maj}:{min}/{rel}");
        if let Ok(text) = std::fs::read_to_string(path) {
            return text.trim() == "1";
        }
    }
    false
}

#[cfg(not(target_os = "linux"))]
fn file_is_rotational(_file: &File) -> bool {
    false
}

#[cfg_attr(
    not(any(
        test,
        feature = "native-cuda",
        all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
    )),
    expect(dead_code, reason = "used by the CUDA/Metal loaders and unit tests")
)]
fn effective_parallel_workers(
    requested: usize,
    max_workers: usize,
    is_rotational: bool,
    has_backing: bool,
    explicit_override: bool,
) -> usize {
    if is_rotational && !has_backing && !explicit_override {
        return 1;
    }
    requested.min(max_workers)
}

fn checkpoint(message: String) -> EngError {
    EngError::Checkpoint(format!("gguf: {message}"))
}

fn io_error(path: &Path, error: &std::io::Error) -> EngError {
    checkpoint(format!("cannot open {}: {error}", path.display()))
}

fn read_error(name: &str, error: &std::io::Error) -> EngError {
    if error.kind() == ErrorKind::UnexpectedEof {
        return checkpoint(format!("tensor {name} ends past the end of the file"));
    }
    checkpoint(format!("cannot read tensor {name}: {error}"))
}

#[cfg(test)]
mod tests {
    use std::{fs::OpenOptions, io::Write, path::PathBuf};

    use super::*;
    use crate::weights::host_backing::assert_admission_policy_refusal;
    use crate::weights::{dequantize, sha256_hex};

    const LIMITS: GgufLimits = GgufLimits {
        max_header_bytes: 1 << 20,
        max_tensor_bytes: 1 << 20,
    };
    const ALIGN: usize = 32;

    // The real entry point on a real network mount: without the guard the
    // error would be the missing file. Skipped with a note on a host with no
    // network mount.
    #[cfg(target_os = "linux")]
    #[test]
    fn gguf_open_refuses_a_live_network_path() {
        let Some(path) = crate::storage_guard::seam::live_network_path() else {
            eprintln!("skipped: no network mount on this host");
            return;
        };
        let error = GgufWeights::open(&path, LIMITS, None).expect_err("refused");
        assert!(
            error.describe().contains("must be on local storage"),
            "{}",
            error.describe()
        );
    }

    // Fails if `GgufWeights::open` stops guarding the file: without the guard
    // the error would be the missing file, not the storage refusal.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_gguf_file_on_a_network_mount_is_refused_before_it_is_opened() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("model.gguf");
        let error = crate::storage_guard::seam::with_nfs_at(dir.path(), || {
            GgufWeights::open(&path, LIMITS, None).expect_err("refused")
        });
        assert!(
            error.describe().contains("must be on local storage"),
            "{}",
            error.describe()
        );
    }

    fn string(text: &str) -> Vec<u8> {
        let mut out = (text.len() as u64).to_le_bytes().to_vec();
        out.extend_from_slice(text.as_bytes());
        out
    }

    fn kv_u16(key: &str, value: u16) -> Vec<u8> {
        let mut out = string(key);
        out.extend_from_slice(&2u32.to_le_bytes());
        out.extend_from_slice(&value.to_le_bytes());
        out
    }

    /// One tensor: name, element count (one dimension), type, and payload.
    struct Entry<'a> {
        name: &'a str,
        elements: u64,
        ty: GgufType,
        payload: &'a [u8],
    }

    /// Builds a GGUF v3 file with one-dimensional tensors at aligned offsets.
    fn gguf(kvs: &[Vec<u8>], entries: &[Entry<'_>]) -> Vec<u8> {
        let mut out = b"GGUF".to_vec();
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(entries.len() as u64).to_le_bytes());
        out.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
        for kv in kvs {
            out.extend_from_slice(kv);
        }
        let mut offset = 0usize;
        for entry in entries {
            out.extend_from_slice(&string(entry.name));
            out.extend_from_slice(&1u32.to_le_bytes());
            out.extend_from_slice(&entry.elements.to_le_bytes());
            out.extend_from_slice(&entry.ty.id().to_le_bytes());
            out.extend_from_slice(&(offset as u64).to_le_bytes());
            offset = (offset + entry.payload.len()).div_ceil(ALIGN) * ALIGN;
        }
        for entry in entries {
            out.resize(out.len().div_ceil(ALIGN) * ALIGN, 0);
            out.extend_from_slice(entry.payload);
        }
        out
    }

    fn write(dir: &tempfile::TempDir, bytes: &[u8]) -> PathBuf {
        let path = dir.path().join("model.gguf");
        std::fs::write(&path, bytes).expect("write fixture");
        path
    }

    fn fixture(name: &str) -> Vec<u8> {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/gguf-dequant")
            .join(name);
        std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
    }

    fn elements(ty: GgufType, payload: &[u8]) -> u64 {
        payload.len() as u64 / ty.block_bytes() * ty.block_elems()
    }

    fn entry<'a>(name: &'a str, ty: GgufType, payload: &'a [u8]) -> Entry<'a> {
        Entry {
            name,
            elements: elements(ty, payload),
            ty,
            payload,
        }
    }

    /// One one-dimensional tensor `w` whose type field is the raw ggml id, so the header bytes
    /// do not pass through the type table under test.
    fn gguf_with_type_id(elements: u64, type_id: u32, payload: &[u8]) -> Vec<u8> {
        let mut out = b"GGUF".to_vec();
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&1u64.to_le_bytes());
        out.extend_from_slice(&0u64.to_le_bytes());
        out.extend_from_slice(&string("w"));
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&elements.to_le_bytes());
        out.extend_from_slice(&type_id.to_le_bytes());
        out.extend_from_slice(&0u64.to_le_bytes());
        out.resize(out.len().div_ceil(ALIGN) * ALIGN, 0);
        out.extend_from_slice(payload);
        out
    }

    fn expect_checkpoint<T: std::fmt::Debug>(result: Result<T, EngError>, expect: &str) {
        match result {
            Err(EngError::Checkpoint(message)) => {
                assert!(message.contains(expect), "{expect:?} not in {message:?}");
            }
            other => panic!("expected Checkpoint with {expect:?}, got {other:?}"),
        }
    }

    #[test]
    fn tensors_read_back_and_match_the_cpu_dequantizer_fixtures() {
        let cases = [
            ("f32", GgufType::F32),
            ("f16", GgufType::F16),
            ("q4_k", GgufType::Q4K),
            ("q6_k", GgufType::Q6K),
            ("q8_0", GgufType::Q80),
        ];
        let payloads: Vec<Vec<u8>> = cases
            .iter()
            .map(|(name, _)| fixture(&format!("{name}.blocks")))
            .collect();
        let entries: Vec<Entry<'_>> = cases
            .iter()
            .zip(&payloads)
            .map(|((name, ty), payload)| entry(name, *ty, payload))
            .collect();
        let dir = tempfile::tempdir().expect("tempdir");
        let weights =
            GgufWeights::open(&write(&dir, &gguf(&[], &entries)), LIMITS, None).expect("open");
        for ((name, ty), payload) in cases.iter().zip(&payloads) {
            let (read_ty, bytes) = weights.read_tensor(name).expect("read");
            assert_eq!(read_ty, *ty, "{name}");
            assert_eq!(&bytes, payload, "{name}");
            let values = dequantize(read_ty, &bytes).expect("dequantize");
            let want = fixture(&format!("{name}.f32"));
            let (want, rest) = want.as_chunks::<4>();
            assert!(rest.is_empty(), "{name} oracle length");
            assert_eq!(values.len(), want.len(), "{name} values");
            for (i, (got, want)) in values.iter().zip(want).enumerate() {
                let want = f32::from_le_bytes(*want);
                // x86 and arm64 default NaNs differ in sign; tests/gguf_dequant.rs
                // pins the exact bits per architecture.
                let same = got.to_bits() == want.to_bits() || (got.is_nan() && want.is_nan());
                assert!(same, "{name}[{i}]: {got:?} != {want:?}");
            }
        }
    }

    #[test]
    fn a_q5_0_tensor_opens_and_reads_back_its_blocks() {
        // Two blocks of 22 bytes with distinct bytes.
        let blocks: Vec<u8> = (0..44u8)
            .map(|i| i.wrapping_mul(5).wrapping_add(1))
            .collect();
        let dir = tempfile::tempdir().expect("tempdir");
        let path = write(&dir, &gguf(&[], &[entry("q5", GgufType::Q50, &blocks)]));
        let weights = GgufWeights::open(&path, LIMITS, None).expect("Q5_0 opens");
        let (ty, bytes) = weights.read_tensor("q5").expect("read");
        assert_eq!(ty, GgufType::Q50);
        assert_eq!(bytes, blocks);
        assert_eq!(dequantize(ty, &bytes).expect("decode").len(), 64);
    }

    #[test]
    fn unsupported_tensor_types_fail_the_open_naming_the_tensor() {
        let blocks = fixture("q5_k.blocks");
        let f32s = fixture("f32.blocks");
        let entries = [
            entry("norm", GgufType::F32, &f32s),
            entry("blk.0.ffn_down", GgufType::Q41, &blocks),
        ];
        let dir = tempfile::tempdir().expect("tempdir");
        let path = write(&dir, &gguf(&[], &entries));
        expect_checkpoint(
            GgufWeights::open(&path, LIMITS, None),
            "tensor blk.0.ffn_down has unsupported type Q4_1",
        );
    }

    #[test]
    fn a_split_file_with_an_unpatterned_name_names_the_pattern() {
        let kvs = [
            kv_u16("split.no", 0),
            kv_u16("split.count", 2),
            kv_u16("split.tensors.count", 2),
        ];
        let payload = [0u8; 8];
        let dir = tempfile::tempdir().expect("tempdir");
        let path = write(&dir, &gguf(&kvs, &[entry("a", GgufType::F32, &payload)]));
        expect_checkpoint(
            GgufWeights::open(&path, LIMITS, None),
            "does not follow the <name>-00001-of-0000N.gguf pattern",
        );
    }

    fn kv_str(key: &str, value: &str) -> Vec<u8> {
        let mut out = string(key);
        out.extend_from_slice(&8u32.to_le_bytes());
        out.extend_from_slice(&string(value));
        out
    }

    /// The tensors of a split fixture: shard `i` holds `names[i]`, each an F32
    /// tensor of 8 values whose bytes are the shard number and tensor position.
    struct Split {
        dir: tempfile::TempDir,
        names: Vec<Vec<&'static str>>,
    }

    impl Split {
        fn path(&self, number: usize) -> PathBuf {
            let count = self.names.len();
            self.dir
                .path()
                .join(format!("m-{number:05}-of-{count:05}.gguf"))
        }

        fn payload(shard: usize, at: usize) -> Vec<u8> {
            vec![(shard * 16 + at) as u8; 32]
        }

        /// Shard 1 carries the model keys; later shards carry only the split keys.
        fn shard_bytes(&self, shard: usize, total: usize, extra: &[Vec<u8>]) -> Vec<u8> {
            let mut kvs = Vec::new();
            if shard == 0 {
                kvs.push(kv_str("general.architecture", "test"));
            }
            kvs.push(kv_u16("split.no", shard as u16));
            kvs.push(kv_u16("split.count", self.names.len() as u16));
            kvs.push(kv_u16("split.tensors.count", total as u16));
            kvs.extend(extra.iter().cloned());
            let payloads: Vec<Vec<u8>> = (0..self.names[shard].len())
                .map(|at| Self::payload(shard, at))
                .collect();
            let entries: Vec<Entry<'_>> = self.names[shard]
                .iter()
                .zip(&payloads)
                .map(|(name, payload)| entry(name, GgufType::F32, payload))
                .collect();
            gguf(&kvs, &entries)
        }

        fn new(names: Vec<Vec<&'static str>>) -> Self {
            let split = Self {
                dir: tempfile::tempdir().expect("tempdir"),
                names,
            };
            let total = split.names.iter().map(Vec::len).sum();
            for shard in 0..split.names.len() {
                std::fs::write(split.path(shard + 1), split.shard_bytes(shard, total, &[]))
                    .expect("write shard");
            }
            split
        }
    }

    #[test]
    fn sampled_identity_uses_the_loaded_files_and_all_split_offsets() {
        let dir = tempfile::tempdir().unwrap();
        let path = write(&dir, &gguf(&[], &[entry("a", GgufType::F32, &[1; 32])]));
        let weights = GgufWeights::open(&path, LIMITS, None).unwrap();
        let expected = crate::weights::gguf_identity_digest(weights.header(), &path, None).unwrap();
        std::fs::rename(&path, dir.path().join("moved")).unwrap();
        assert_eq!(
            weights.sampled_identity(),
            Some(crate::weights::sha256_hex(&expected))
        );

        let split = Split::new(vec![vec!["a"], vec!["b"]]);
        let open = |n| GgufWeights::open(&split.path(n), LIMITS, None).unwrap();
        let loaded = open(1);
        let before = loaded.sampled_identity().unwrap();
        assert_eq!(open(2).sampled_identity().unwrap(), before);
        let second = split.path(2);
        let mut bytes = std::fs::read(&second).unwrap();
        *bytes.last_mut().unwrap() ^= 1;
        let mtime = std::fs::metadata(&second).unwrap().modified().unwrap();
        std::fs::write(&second, bytes).unwrap();
        std::fs::File::options()
            .write(true)
            .open(&second)
            .unwrap()
            .set_modified(mtime)
            .unwrap();
        assert_ne!(open(1).sampled_identity().unwrap(), before);
        std::fs::write(&second, []).unwrap();
        assert!(loaded.sampled_identity().is_none());
    }

    #[test]
    fn a_split_set_opens_from_any_shard_and_reads_each_tensor_from_its_file() {
        let split = Split::new(vec![vec![], vec!["a", "b"], vec!["c"]]);
        for from in 1..=3 {
            let weights = GgufWeights::open(&split.path(from), LIMITS, None).expect("open the set");
            assert!(weights.is_split(), "from shard {from}");
            assert_eq!(weights.paths().len(), 3);
            assert_eq!(weights.header().tensors().len(), 3);
            for (shard, at, name) in [(1, 0, "a"), (1, 1, "b"), (2, 0, "c")] {
                let tensor = weights.header().tensor(name).expect("indexed");
                assert_eq!(tensor.shard(), shard, "{name}");
                let (ty, bytes) = weights.read_tensor(name).expect("read");
                assert_eq!(ty, GgufType::F32);
                assert_eq!(bytes, Split::payload(shard, at), "{name} from shard {from}");
                let mut tail = [0u8; 4];
                weights.read_range(name, 28, &mut tail).expect("range");
                assert_eq!(tail, [Split::payload(shard, at)[0]; 4], "{name}");
            }
            // Shard 1 holds the model keys and the metadata arrays are read from it.
            assert!(weights.header().meta("general.architecture").is_some());
        }
    }

    #[test]
    fn a_missing_shard_is_named_with_its_number_and_path() {
        let split = Split::new(vec![vec![], vec!["a"], vec!["b"], vec!["c"]]);
        std::fs::remove_file(split.path(3)).expect("remove");
        let error = GgufWeights::open(&split.path(1), LIMITS, None).expect_err("incomplete");
        let text = error.describe();
        assert!(
            text.contains("shard 3 of 4 is missing") && text.contains("m-00003-of-00004.gguf"),
            "{text}"
        );
    }

    #[test]
    fn a_shard_with_another_position_in_its_metadata_is_refused() {
        let split = Split::new(vec![vec!["a"], vec!["b"], vec!["c"]]);
        // Shard 3's file claims to be shard 2.
        let total = 3;
        let mut wrong = split.shard_bytes(1, total, &[]);
        std::fs::write(split.path(3), std::mem::take(&mut wrong)).expect("overwrite");
        expect_checkpoint(
            GgufWeights::open(&split.path(1), LIMITS, None),
            "is not shard 3 of 3",
        );
    }

    #[test]
    fn a_file_name_that_disagrees_with_its_own_metadata_is_refused() {
        let split = Split::new(vec![vec!["a"], vec!["b"]]);
        // Copy shard 2's bytes under a name that says shard 1 of 2.
        let bytes = std::fs::read(split.path(2)).expect("read");
        std::fs::write(split.path(1), bytes).expect("overwrite");
        expect_checkpoint(
            GgufWeights::open(&split.path(1), LIMITS, None),
            "the file name says shard 1 of 2",
        );
    }

    #[test]
    fn shards_that_disagree_on_a_model_key_or_a_total_are_refused() {
        let split = Split::new(vec![vec!["a"], vec!["b"]]);
        let total = 2;
        // A later shard may repeat a model key only with shard 1's value.
        std::fs::write(
            split.path(2),
            split.shard_bytes(1, total, &[kv_str("general.architecture", "other")]),
        )
        .expect("overwrite");
        expect_checkpoint(
            GgufWeights::open(&split.path(1), LIMITS, None),
            "disagrees with shard 1 on metadata key general.architecture",
        );
        std::fs::write(
            split.path(2),
            split.shard_bytes(1, total, &[kv_str("general.name", "x")]),
        )
        .expect("overwrite");
        expect_checkpoint(
            GgufWeights::open(&split.path(1), LIMITS, None),
            "has metadata key general.name, which shard 1 lacks",
        );
        std::fs::write(
            split.path(2),
            split.shard_bytes(1, total, &[kv_str("general.architecture", "test")]),
        )
        .expect("overwrite");
        GgufWeights::open(&split.path(1), LIMITS, None).expect("a repeated equal key is fine");
        std::fs::write(split.path(2), split.shard_bytes(1, total + 1, &[])).expect("overwrite");
        expect_checkpoint(
            GgufWeights::open(&split.path(1), LIMITS, None),
            "split.tensors.count",
        );
    }

    #[test]
    fn a_tensor_name_in_two_shards_is_refused() {
        let split = Split::new(vec![vec!["a"], vec!["a"]]);
        expect_checkpoint(
            GgufWeights::open(&split.path(2), LIMITS, None),
            "tensor a appears in more than one shard",
        );
    }

    #[test]
    fn the_header_hash_of_a_set_is_the_hash_of_shard_one() {
        let split = Split::new(vec![vec![], vec!["a"]]);
        let first = GgufWeights::open(&split.path(1), LIMITS, None).expect("open");
        let recorded = sha256_hex(&first.header().header_sha256());
        GgufWeights::open(&split.path(2), LIMITS, Some(&recorded)).expect("shard 1 hash");
        expect_checkpoint(
            GgufWeights::open(&split.path(2), LIMITS, Some(&"0".repeat(64))),
            "header sha256",
        );
    }

    #[test]
    fn a_length_change_of_one_shard_fails_reads_of_its_tensors_only() {
        let split = Split::new(vec![vec!["a"], vec!["b"]]);
        let weights = GgufWeights::open(&split.path(1), LIMITS, None).expect("open");
        let mut file = OpenOptions::new()
            .append(true)
            .open(split.path(2))
            .expect("reopen");
        file.write_all(&[0]).expect("append");
        weights.read_tensor("a").expect("shard 1 is unchanged");
        expect_checkpoint(weights.read_tensor("b"), "file length changed");
    }

    #[test]
    fn require_single_file_refuses_a_set_and_names_the_caller() {
        let split = Split::new(vec![vec!["a"], vec!["b"]]);
        let weights = GgufWeights::open(&split.path(1), LIMITS, None).expect("open");
        expect_checkpoint(
            weights.require_single_file("the expert locator"),
            "the expert locator",
        );
        let (_dir, _path, whole, _first, _second) = range_fixture();
        whole.require_single_file("anything").expect("one file");
    }

    #[test]
    fn single_shard_split_metadata_is_accepted() {
        let kvs = [kv_u16("split.no", 0), kv_u16("split.count", 1)];
        let payload = [0u8; 8];
        let dir = tempfile::tempdir().expect("tempdir");
        let path = write(&dir, &gguf(&kvs, &[entry("a", GgufType::F32, &payload)]));
        GgufWeights::open(&path, LIMITS, None).expect("one shard is a whole file");
    }

    #[test]
    fn open_any_type_accepts_what_open_refuses_by_type() {
        let blocks = fixture("q5_k.blocks");
        let dir = tempfile::tempdir().expect("tempdir");
        let path = write(&dir, &gguf(&[], &[entry("w", GgufType::Q41, &blocks)]));
        expect_checkpoint(
            GgufWeights::open(&path, LIMITS, None),
            "unsupported type Q4_1",
        );
        GgufWeights::open_any_type(&path, LIMITS, None).expect("types are the caller's to judge");
    }

    #[test]
    fn a_q1_0_header_entry_is_sized_and_refused_by_name_until_a_kernel_exists() {
        // Three 128-element blocks of one-bit quants at 18 bytes each.
        let dir = tempfile::tempdir().expect("tempdir");
        let path = write(&dir, &gguf_with_type_id(384, 41, &[0u8; 54]));
        expect_checkpoint(
            GgufWeights::open(&path, LIMITS, None),
            "tensor w has unsupported type Q1_0",
        );
        let weights = GgufWeights::open_any_type(&path, LIMITS, None)
            .expect("a sized type opens without a kernel");
        let tensor = weights.header().tensor("w").expect("the header lists w");
        assert_eq!(tensor.ggml_type(), GgufType::Q10);
        assert_eq!(tensor.element_count(), 384);
        assert_eq!(tensor.byte_len(), 54);
        // A row length that is a multiple of 32 but not of 128 names the block size.
        let path = write(&dir, &gguf_with_type_id(96, 41, &[0u8; 18]));
        expect_checkpoint(
            GgufWeights::open_any_type(&path, LIMITS, None),
            "row length 96 is not a multiple of the Q1_0 block size 128",
        );
    }

    #[test]
    fn tensors_above_the_size_limit_are_memory_plan_errors() {
        let payload = [0u8; 64];
        let dir = tempfile::tempdir().expect("tempdir");
        let path = write(&dir, &gguf(&[], &[entry("big", GgufType::F32, &payload)]));
        let limits = GgufLimits {
            max_tensor_bytes: 63,
            ..LIMITS
        };
        match GgufWeights::open(&path, limits, None) {
            Err(EngError::MemoryPlan(message)) => {
                assert!(message.contains("tensor big has 64 bytes"), "{message}");
            }
            other => panic!("expected MemoryPlan, got {other:?}"),
        }
        let limits = GgufLimits {
            max_tensor_bytes: 64,
            ..LIMITS
        };
        GgufWeights::open(&path, limits, None).expect("a tensor at the limit fits");
    }

    #[test]
    fn the_recorded_header_hash_is_checked() {
        let payload = [0u8; 8];
        let bytes = gguf(&[], &[entry("a", GgufType::F32, &payload)]);
        let dir = tempfile::tempdir().expect("tempdir");
        let path = write(&dir, &bytes);
        let weights = GgufWeights::open(&path, LIMITS, None).expect("open");
        let recorded = sha256_hex(&weights.header().header_sha256());
        GgufWeights::open(&path, LIMITS, Some(&recorded)).expect("matching hash");
        let wrong = "0".repeat(64);
        expect_checkpoint(
            GgufWeights::open(&path, LIMITS, Some(&wrong)),
            "header sha256",
        );
    }

    #[test]
    fn tensor_ranges_past_the_file_end_fail_the_open() {
        let payload = [0u8; 64];
        let mut bytes = gguf(&[], &[entry("a", GgufType::F32, &payload)]);
        bytes.truncate(bytes.len() - 1);
        let dir = tempfile::tempdir().expect("tempdir");
        let path = write(&dir, &bytes);
        assert!(matches!(
            GgufWeights::open(&path, LIMITS, None),
            Err(EngError::Checkpoint(_))
        ));
    }

    #[test]
    fn a_file_length_change_after_open_fails_the_read() {
        let payload = [1u8; 16];
        let dir = tempfile::tempdir().expect("tempdir");
        let path = write(&dir, &gguf(&[], &[entry("a", GgufType::F32, &payload)]));
        let weights = GgufWeights::open(&path, LIMITS, None).expect("open");
        let mut file = OpenOptions::new().append(true).open(&path).expect("reopen");
        file.write_all(&[0]).expect("append");
        expect_checkpoint(weights.read_tensor("a"), "file length changed");
    }

    #[test]
    fn a_truncation_after_open_fails_before_the_read() {
        let payload = [1u8; 16];
        let dir = tempfile::tempdir().expect("tempdir");
        let path = write(&dir, &gguf(&[], &[entry("a", GgufType::F32, &payload)]));
        let weights = GgufWeights::open(&path, LIMITS, None).expect("open");
        let len = std::fs::metadata(&path).expect("metadata").len();
        let file = OpenOptions::new().write(true).open(&path).expect("reopen");
        file.set_len(len - 8).expect("truncate");
        expect_checkpoint(weights.read_tensor("a"), "file length changed");
    }

    #[test]
    fn two_threads_read_their_own_tensors() {
        let first = fixture("q4_k.blocks");
        let second = fixture("q6_k.blocks");
        let entries = [
            entry("first", GgufType::Q4K, &first),
            entry("second", GgufType::Q6K, &second),
        ];
        let dir = tempfile::tempdir().expect("tempdir");
        let weights =
            GgufWeights::open(&write(&dir, &gguf(&[], &entries)), LIMITS, None).expect("open");
        let read_many = |name: &str, want: &[u8]| {
            for _ in 0..200 {
                let (_, bytes) = weights.read_tensor(name).expect("read");
                assert_eq!(bytes, want, "{name}");
            }
        };
        std::thread::scope(|scope| {
            scope.spawn(|| read_many("first", &first));
            scope.spawn(|| read_many("second", &second));
        });
    }

    /// Two F32 tensors with distinct byte patterns, so a range read at the wrong
    /// tensor offset or from the wrong tensor shows up as a byte mismatch.
    fn range_fixture() -> (tempfile::TempDir, PathBuf, GgufWeights, Vec<u8>, Vec<u8>) {
        let first: Vec<u8> = (0..64u8).collect();
        let second: Vec<u8> = (0..40u8).map(|byte| 200 - byte).collect();
        let entries = [
            entry("first", GgufType::F32, &first),
            entry("second", GgufType::F32, &second),
        ];
        let dir = tempfile::tempdir().expect("tempdir");
        let path = write(&dir, &gguf(&[], &entries));
        let weights = GgufWeights::open(&path, LIMITS, None).expect("open");
        (dir, path, weights, first, second)
    }

    fn expect_bad_request<T: std::fmt::Debug>(result: Result<T, EngError>, expect: &str) {
        match result {
            Err(EngError::BadRequest(message)) => {
                assert!(message.contains(expect), "{expect:?} not in {message:?}");
            }
            other => panic!("expected BadRequest with {expect:?}, got {other:?}"),
        }
    }

    #[test]
    fn read_range_returns_the_bytes_at_each_offset_of_each_tensor() {
        let (_dir, _path, weights, first, second) = range_fixture();
        for (name, payload) in [("first", &first), ("second", &second)] {
            for (offset, len) in [(0, payload.len()), (0, 1), (7, 13), (payload.len() - 4, 4)] {
                let mut buf = vec![0xAAu8; len];
                weights
                    .read_range(name, offset as u64, &mut buf)
                    .expect("read the range");
                assert_eq!(buf, payload[offset..offset + len], "{name} {offset}+{len}");
            }
        }
    }

    /// A span of whole rows of a stored tensor reads as the logical tensor it names, bound
    /// to the span and not to the stored tensor, and locates itself in the shard.
    #[test]
    fn a_tensor_span_reads_its_rows_and_refuses_what_lies_beyond_it() {
        let (_dir, _path, weights, first, _second) = range_fixture();
        // Rows of four F32 values: the span is rows 1 and 2 of `first`.
        let span = TensorSpan::new("first", 16, 32);
        let (ty, bytes) = weights.read_span(&span).expect("read the span");
        assert_eq!(ty, GgufType::F32);
        assert_eq!(bytes, first[16..48]);
        let mut buf = [0xAAu8; 8];
        weights
            .read_span_range(&span, 8, &mut buf)
            .expect("read inside the span");
        assert_eq!(buf, first[24..32]);
        let mut one = [0u8; 1];
        for begin in [32, 33, u64::MAX] {
            let result = weights.read_span_range(&span, begin, &mut one);
            expect_bad_request(result, "of 32 bytes");
        }
        let (shard, at) = weights.span_location(&span).expect("locate the span");
        let stored = weights.header().tensor("first").expect("the stored tensor");
        assert_eq!((shard, at), (stored.shard(), stored.abs_offset() + 16));
        let beyond = TensorSpan::new("first", 48, 17);
        assert!(weights.span_location(&beyond).is_err());
        let whole = TensorSpan::whole("second", 40);
        assert_eq!(
            weights.read_span(&whole).expect("a whole span").1,
            weights.read_tensor("second").expect("read_tensor").1
        );
    }

    /// Whole rows of every representative stored type read through a span as the same logical
    /// values as the whole tensor's rows: the published Qwen4 file's Q8_0 (32-value blocks),
    /// BF16, Q4_K (256-value super-blocks) and IQ4_NL, the kit's Q6_K and F16, and F32. A row
    /// of a quantized tensor is whole blocks, so a range of rows is a byte span whatever the
    /// type; the reader has one path for all of them.
    #[test]
    fn a_tensor_span_reads_whole_rows_of_each_representative_type() {
        use GgufType::*;
        // (type, columns, stored rows, first row of the span, rows of the span): the published
        // shapes where the file has them (`attn_qkv_gate` 12288 wide in Q8_0; the inject rows
        // from row 256 of `hc_ffn_down_inject`, 260 wide, in BF16; an expert's 512 rows of a
        // 2048-wide Q4_K tensor; `per_layer_token_embd` 128 wide in IQ4_NL).
        let cases = [
            (Q80, 12288usize, 6usize, 2usize, 3usize),
            (Bf16, 260, 300, 256, 4),
            (Q4K, 2048, 600, 64, 512),
            (Iq4Nl, 128, 1000, 160, 8),
            (Q6K, 2048, 8, 1, 2),
            (F16, 64, 10, 3, 4),
            (F32, 32, 10, 1, 2),
        ];
        let mut lcg = 0x9E37_79B9_7F4A_7C15u64;
        let mut byte = move || {
            lcg = lcg
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (lcg >> 56) as u8
        };
        let stored: Vec<Vec<u8>> = cases
            .iter()
            .map(|(ty, cols, rows, _, _)| {
                let row_bytes = cols * ty.block_bytes() as usize / ty.block_elems() as usize;
                (0..rows * row_bytes).map(|_| byte()).collect()
            })
            .collect();
        let names: Vec<String> = (0..cases.len()).map(|i| format!("t{i}")).collect();
        let entries: Vec<_> = names
            .iter()
            .zip(&cases)
            .zip(&stored)
            .map(|((name, (ty, ..)), bytes)| entry(name, *ty, bytes))
            .collect();
        let dir = tempfile::tempdir().expect("tempdir");
        let path = write(&dir, &gguf(&[], &entries));
        let weights = GgufWeights::open(&path, LIMITS, None).expect("open");
        let bits = |values: &[f32]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        for (i, (ty, cols, rows, first, count)) in cases.iter().enumerate() {
            let name = format!("t{i}");
            let row_bytes = (cols * ty.block_bytes() as usize / ty.block_elems() as usize) as u64;
            assert_eq!(row_bytes * *rows as u64, stored[i].len() as u64, "{ty:?}");
            let (whole_ty, whole) = weights.read_tensor(&name).expect("the whole tensor");
            assert_eq!(whole_ty, *ty);
            let span = TensorSpan::new(&name, row_bytes * *first as u64, row_bytes * *count as u64);
            let (span_ty, bytes) = weights.read_span(&span).expect("the span");
            assert_eq!(span_ty, *ty);
            let at = (row_bytes * *first as u64) as usize;
            let end = at + (row_bytes * *count as u64) as usize;
            assert_eq!(
                bytes,
                stored[i][at..end],
                "{ty:?}: the stored bytes of the rows"
            );
            let whole_values = dequantize(*ty, &whole).expect("decode the whole");
            let span_values = dequantize(*ty, &bytes).expect("decode the span");
            assert_eq!(
                bits(&span_values),
                bits(&whole_values[first * cols..(first + count) * cols]),
                "{ty:?}: the same values row for row"
            );
            let mut one_row = vec![0xAAu8; row_bytes as usize];
            weights
                .read_span_range(&span, row_bytes, &mut one_row)
                .expect("the second row of the span");
            assert_eq!(
                one_row,
                stored[i][at + row_bytes as usize..at + 2 * row_bytes as usize]
            );
            let stored_tensor = weights.header().tensor(&name).expect("the stored tensor");
            assert_eq!(
                weights.span_location(&span).expect("locate"),
                (
                    stored_tensor.shard(),
                    stored_tensor.abs_offset() + row_bytes * *first as u64
                )
            );
        }
    }

    #[test]
    fn read_range_chunks_concatenate_to_the_whole_tensor() {
        let (_dir, _path, weights, first, _second) = range_fixture();
        let mut joined = Vec::new();
        for offset in (0..first.len()).step_by(24) {
            let mut buf = vec![0u8; 24.min(first.len() - offset)];
            weights
                .read_range("first", offset as u64, &mut buf)
                .expect("read a chunk");
            joined.extend_from_slice(&buf);
        }
        let (_, whole) = weights.read_tensor("first").expect("read_tensor");
        assert_eq!(joined, first);
        assert_eq!(whole, first);
    }

    #[test]
    fn read_range_accepts_an_empty_range_at_the_tensor_end() {
        let (_dir, _path, weights, first, _second) = range_fixture();
        weights
            .read_range("first", first.len() as u64, &mut [])
            .expect("an empty range at the end lies inside the tensor");
    }

    #[test]
    fn read_range_rejects_ranges_outside_the_tensor_before_reading() {
        let (_dir, _path, weights, first, second) = range_fixture();
        let mut buf = [0x55u8; 8];
        // One byte past the end of `second`.
        let past_end = second.len() as u64 - 7;
        expect_bad_request(
            weights.read_range("second", past_end, &mut buf),
            "range of 8 bytes at offset 33 lies outside tensor second of 40 bytes",
        );
        expect_bad_request(
            weights.read_range("first", first.len() as u64 + 1, &mut []),
            "outside tensor first",
        );
        expect_bad_request(
            weights.read_range("first", u64::MAX - 3, &mut buf),
            "outside tensor first",
        );
        // `first` is followed by `second` in the file, so only the tensor bound
        // rejects this range.
        let mut long = vec![0u8; first.len() + 1];
        expect_bad_request(
            weights.read_range("first", 0, &mut long),
            "outside tensor first",
        );
        assert_eq!(buf, [0x55; 8], "a rejected range wrote into the buffer");
        assert!(long.iter().all(|&byte| byte == 0));
    }

    #[test]
    fn read_range_names_a_missing_tensor() {
        let (_dir, _path, weights, _first, _second) = range_fixture();
        expect_checkpoint(
            weights.read_range("absent", 0, &mut [0u8; 4]),
            "tensor absent is not in the file",
        );
    }

    #[test]
    fn read_range_fails_when_the_file_length_changed_after_open() {
        let (_dir, path, weights, _first, _second) = range_fixture();
        let mut file = OpenOptions::new().append(true).open(&path).expect("reopen");
        file.write_all(&[0]).expect("append");
        expect_checkpoint(
            weights.read_range("first", 0, &mut [0u8; 4]),
            "file length changed",
        );
    }

    #[test]
    fn read_range_fails_before_reading_when_the_file_shrank() {
        let (_dir, path, weights, _first, _second) = range_fixture();
        let len = std::fs::metadata(&path).expect("metadata").len();
        let file = OpenOptions::new().write(true).open(&path).expect("reopen");
        file.set_len(len - 8).expect("truncate");
        // The range lies in the cut-off tail: without the length check before
        // the read, the failure would be a short read, not a length change.
        expect_checkpoint(
            weights.read_range("second", 32, &mut [0u8; 8]),
            "file length changed",
        );
    }

    #[test]
    fn missing_tensors_are_checkpoint_errors() {
        let payload = [0u8; 8];
        let dir = tempfile::tempdir().expect("tempdir");
        let path = write(&dir, &gguf(&[], &[entry("a", GgufType::F32, &payload)]));
        let weights = GgufWeights::open(&path, LIMITS, None).expect("open");
        expect_checkpoint(weights.read_tensor("b"), "tensor b is not in the file");
    }

    #[test]
    fn a_missing_file_is_a_checkpoint_error() {
        let dir = tempfile::tempdir().expect("tempdir");
        expect_checkpoint(
            GgufWeights::open(&dir.path().join("absent.gguf"), LIMITS, None),
            "cannot open",
        );
    }

    #[test]
    fn short_reads_report_the_tensor() {
        let error = std::io::Error::from(ErrorKind::UnexpectedEof);
        expect_checkpoint::<()>(Err(read_error("w", &error)), "tensor w ends past");
        let error = std::io::Error::other("disk");
        expect_checkpoint::<()>(Err(read_error("w", &error)), "cannot read tensor w");
    }

    #[test]
    fn read_range_parallel_matches_read_range_across_thread_counts_and_checks_errors() {
        // 5 MiB + 140 bytes (valid F32 length) crosses PARALLEL_READ_MIN_BYTES (4 MiB) and leaves
        // a non-page-aligned tail stripe.
        let total: usize = (5 << 20) + 140;
        let payload: Vec<u8> = (0..total)
            .map(|i| ((i.wrapping_mul(31) ^ (i >> 7)) & 0xff) as u8)
            .collect();
        let dir = tempfile::tempdir().expect("tempdir");
        let path = write(&dir, &gguf(&[], &[entry("big", GgufType::F32, &payload)]));
        let limits = GgufLimits {
            max_header_bytes: 1 << 20,
            max_tensor_bytes: 16 << 20,
        };
        let weights = GgufWeights::open(&path, limits, None).expect("open");

        let mut baseline = vec![0u8; total];
        weights.read_range("big", 0, &mut baseline).expect("serial");
        assert_eq!(baseline, payload);

        for threads in [
            0,
            1,
            2,
            GgufWeights::DEFAULT_READ_THREADS,
            GgufWeights::MAX_READ_THREADS,
            16,
        ] {
            let mut got = vec![0u8; total];
            weights
                .read_range_parallel("big", 0, &mut got, threads)
                .unwrap_or_else(|e| panic!("threads={threads} failed: {e:?}"));
            assert_eq!(got, baseline, "full read mismatch at threads={threads}");
        }

        // Unaligned sub-range with forced small min_bytes so multiple stripes run on small slices.
        for (offset, len) in [
            (0u64, 9_001usize),
            (1_337, 25_003),
            (total as u64 - 16_385, 16_385),
        ] {
            let mut want = vec![0u8; len];
            weights
                .read_range("big", offset, &mut want)
                .expect("serial sub");
            for threads in [1, 2, 4, 8] {
                let mut got = vec![0u8; len];
                weights
                    .read_range_parallel_with_min("big", offset, &mut got, threads, 8192)
                    .expect("parallel sub");
                assert_eq!(got, want, "offset={offset} len={len} threads={threads}");
            }
        }

        // Out-of-bounds range is BadRequest, unknown tensor is Checkpoint.
        let oob =
            weights.read_range_parallel_with_min("big", total as u64 - 10, &mut [0u8; 32], 4, 1);
        assert!(matches!(oob, Err(EngError::BadRequest(_))), "{oob:?}");
        expect_checkpoint(
            weights.read_range_parallel_with_min("missing", 0, &mut [0u8; 16], 4, 1),
            "tensor missing is not in the file",
        );

        // File truncation after open fails with Checkpoint, matching read_range.
        let truncated = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
        truncated.set_len(64).unwrap();
        expect_checkpoint(
            weights.read_range_parallel("big", 0, &mut vec![0u8; total], 4),
            "file length changed",
        );
    }

    /// Per-tensor type inventory of a real file, for the kernel-routing
    /// receipts: when FIFI_GGUF_INVENTORY points at a GGUF the header opens
    /// and the histogram prints (run with --nocapture). Skipped when unset.
    #[test]
    fn real_file_type_inventory() {
        let Ok(path) = std::env::var("FIFI_GGUF_INVENTORY") else {
            eprintln!("skipped: FIFI_GGUF_INVENTORY is unset");
            return;
        };
        let limits = GgufLimits {
            max_header_bytes: 100_000_000,
            max_tensor_bytes: 8 << 30,
        };
        let weights = GgufWeights::open_any_type(std::path::Path::new(&path), limits, None)
            .unwrap_or_else(|error| panic!("the file must open: {error:?}"));
        let mut rows: Vec<(String, usize, u64, &str)> = Vec::new();
        for tensor in weights.header().tensors() {
            let ty = tensor.ggml_type();
            let elements: u64 = tensor.dims().iter().product();
            let blocks: u64 = elements / ty.block_elems();
            let bytes = ty.block_bytes().checked_mul(blocks).unwrap_or(0);
            match rows.iter_mut().find(|r| r.0 == ty.name()) {
                Some(row) => {
                    row.1 += 1;
                    row.2 += bytes;
                }
                None => rows.push((ty.name().to_owned(), 1, bytes, tensor.name())),
            }
        }
        rows.sort();
        for (ty, count, bytes, example) in &rows {
            println!("{ty:8} {count:4} tensors {bytes:14} bytes  e.g. {example}");
        }
        assert!(!rows.is_empty());
    }

    #[test]
    fn shared_host_backing_matches_cold_read_and_falls_back_after_reclaim() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("backing.gguf");
        let payload: Vec<u8> = (0..(128 * 1024usize))
            .map(|i| ((i * 29 + 11) % 251) as u8)
            .collect();
        let bytes = gguf(&[], &[entry("blk.0.weight", GgufType::F32, &payload)]);
        std::fs::write(&path, &bytes).expect("write gguf");
        let weights = GgufWeights::open(&path, LIMITS, None).expect("open");

        let mut cold = vec![0u8; payload.len()];
        weights
            .read_range_parallel_with_min("blk.0.weight", 0, &mut cold, 4, 16 * 1024)
            .expect("cold read");
        assert_eq!(cold, payload);

        let opened = SharedHostWeightBacking::from_open_shards(
            &weights.files,
            &weights.paths,
            &weights.file_lens,
            &weights.file_mtimes,
            false,
        )
        .expect("from_open_shards");
        let backing = match opened {
            Ok(b) => b,
            Err(reason) => {
                assert_admission_policy_refusal(reason);
                // The admission refused on this host: bare cgroup provenance, unified memory,
                // headroom, or a non-Linux host. The switch-disabled path must still work.
                assert_eq!(
                    weights.maybe_attach_host_backing(true),
                    ("cold_storage_fallback", Some("switch_disabled"), false)
                );
                return;
            }
        };
        weights.attach_host_backing(Arc::clone(&backing));

        let mut warm = vec![0u8; payload.len()];
        weights
            .read_range_parallel_with_min("blk.0.weight", 0, &mut warm, 4, 16 * 1024)
            .expect("backed parallel read");
        assert_eq!(warm, payload);
        assert!(backing.bytes_served() >= payload.len() as u64);

        let mut sub = vec![0u8; 4096];
        weights
            .read_range("blk.0.weight", 8192, &mut sub)
            .expect("backed range read");
        assert_eq!(sub, payload[8192..8192 + 4096]);

        assert!(weights.reclaim_host_backing() > 0);
        let mut after_reclaim = vec![0u8; payload.len()];
        weights
            .read_range("blk.0.weight", 0, &mut after_reclaim)
            .expect("cold fallback read after reclaim");
        assert_eq!(after_reclaim, payload);
    }

    #[test]
    fn tensor_region_extent_and_stage_cover_independent_logical_regions() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("regions.gguf");
        let payload: Vec<u8> = (0..(64 * 1024usize))
            .map(|i| ((i * 17 + 3) % 251) as u8)
            .collect();
        let bytes = gguf(
            &[],
            &[entry("blk.0.ffn_gate_exps.weight", GgufType::F32, &payload)],
        );
        std::fs::write(&path, &bytes).expect("write gguf");
        let weights = GgufWeights::open(&path, LIMITS, None).expect("open");

        let kinds = [
            LogicalRegionKind::TensorRange,
            LogicalRegionKind::LayerGroup {
                first_layer: 0,
                last_layer: 3,
            },
            LogicalRegionKind::ExpertBlock {
                layer: 0,
                expert: 7,
            },
            LogicalRegionKind::AuxiliarySlice,
        ];
        for (idx, kind) in kinds.iter().copied().enumerate() {
            let off = (idx as u64) * 8192;
            let extent = weights
                .tensor_region_extent("blk.0.ffn_gate_exps.weight", off, 8192, kind)
                .expect("extent");
            assert_eq!(extent.shard_index, 0);
            assert_eq!(extent.len, 8192);
            assert_eq!(extent.kind, kind);
        }

        // Out-of-bounds region fails cleanly before touching storage or mappings.
        assert!(
            weights
                .tensor_region_extent(
                    "blk.0.ffn_gate_exps.weight",
                    payload.len() as u64 - 4096,
                    8192,
                    LogicalRegionKind::TensorRange,
                )
                .is_err()
        );

        // Cold path (no backing attached) returns Ok(None) cleanly.
        let cancel = AtomicBool::new(false);
        assert!(
            weights
                .stage_tensor_region(
                    "blk.0.ffn_gate_exps.weight",
                    0,
                    8192,
                    LogicalRegionKind::ExpertBlock {
                        layer: 0,
                        expert: 0,
                    },
                    &cancel,
                )
                .expect("cold stage")
                .is_none()
        );
        assert!(weights.host_backing_logical_id().is_none());

        // When admitted backing is attached, independent region staging succeeds and exposes a
        // stable LogicalBackingId + sub_region taxonomy across worker lifetimes.
        let opened = SharedHostWeightBacking::from_open_shards(
            &weights.files,
            &weights.paths,
            &weights.file_lens,
            &weights.file_mtimes,
            false,
        )
        .expect("from_open_shards");
        let backing = match opened {
            Ok(backing) => backing,
            Err(reason) => {
                assert_admission_policy_refusal(reason);
                return;
            }
        };
        weights.attach_host_backing(Arc::clone(&backing));
        let id = weights.host_backing_logical_id().expect("logical id");
        let expert_id = id.sub_region(
            0,
            LogicalRegionKind::ExpertBlock {
                layer: 0,
                expert: 7,
            },
        );
        assert_eq!(expert_id.short_hex(), id.short_hex());
        let outcome = weights
            .stage_tensor_region(
                "blk.0.ffn_gate_exps.weight",
                16 * 1024,
                16 * 1024,
                LogicalRegionKind::ExpertBlock {
                    layer: 0,
                    expert: 7,
                },
                &cancel,
            )
            .expect("region stage")
            .expect("backing present");
        assert_eq!(outcome.len, 16 * 1024);
        assert!(!outcome.canceled);
        assert!(weights.reclaim_host_backing() > 0);
        assert!(weights.host_backing_logical_id().is_none());
    }

    #[test]
    fn read_tensor_runs_matches_read_range_and_refuses_bad_inputs() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("runs.gguf");
        let slice_bytes = 64usize;
        let slices = 8usize;
        let mut payload = vec![0u8; slice_bytes * slices];
        for (i, byte) in payload.iter_mut().enumerate() {
            *byte = ((i * 37 + 13) & 0xff) as u8;
        }
        let raw = gguf(
            &[],
            &[Entry {
                name: "t",
                elements: (payload.len() / 4) as u64,
                ty: GgufType::F32,
                payload: &payload,
            }],
        );
        std::fs::write(&path, &raw).expect("write gguf");
        let weights = GgufWeights::open(&path, LIMITS, None).expect("open gguf");

        // Mixes contiguous runs ([1,2,3]), duplicate ([3]), descending ([5,4]), and tail ([7]).
        let ids = [1u16, 2, 3, 3, 5, 4, 7];
        let mut got = vec![0u8; ids.len() * slice_bytes];
        weights
            .read_tensor_runs("t", slice_bytes, &ids, &mut got)
            .expect("read_tensor_runs");
        let mut expected = vec![0u8; slice_bytes];
        for (pos, &id) in ids.iter().enumerate() {
            weights
                .read_range("t", (id as u64) * (slice_bytes as u64), &mut expected)
                .expect("read_range");
            assert_eq!(
                &got[pos * slice_bytes..(pos + 1) * slice_bytes],
                &expected[..],
                "pos={pos} id={id}"
            );
        }

        // Empty slice list is a no-op; mismatched dst length or out-of-bounds id fails cleanly.
        weights
            .read_tensor_runs("t", slice_bytes, &[], &mut [])
            .expect("empty");
        assert!(matches!(
            weights.read_tensor_runs("t", slice_bytes, &[0, 1], &mut vec![0u8; slice_bytes]),
            Err(EngError::BadRequest(_))
        ));
        let mut sentinel = vec![0xa5u8; 2 * slice_bytes];
        assert!(matches!(
            weights.read_tensor_runs("t", slice_bytes, &[0, 8], &mut sentinel),
            Err(EngError::BadRequest(_))
        ));
        assert!(sentinel.iter().all(|&b| b == 0xa5));
    }

    #[test]
    fn rotational_storage_clamps_default_read_workers_without_blocking_override_or_backing() {
        assert_eq!(linux_dev_major_minor(0x0801), (8, 1));
        assert_eq!(linux_dev_major_minor((259u64 << 8) | 2), (259, 2));
        // Exercise high-bit masks (major >= 4096, minor >= 256).
        let dev_high = (1u64 << 44) | 1u64; // major = 4096, minor = 1
        assert_eq!(linux_dev_major_minor(dev_high), (4096, 1));
        let dev_big_minor = (259u64 << 8) | 0xffu64 | (0x0fffu64 << 20); // major = 259, minor = 1_048_575
        assert_eq!(linux_dev_major_minor(dev_big_minor), (259, 1_048_575));
        // Rotational disk without host backing or explicit override falls back to 1 worker.
        assert_eq!(effective_parallel_workers(4, 8, true, false, false), 1);
        // Explicit FIFI_LOAD_READ_THREADS override is respected even on rotational storage.
        assert_eq!(effective_parallel_workers(4, 8, true, false, true), 4);
        // Memory-backed shared host weights keep parallel copies even if the source file is rotational.
        assert_eq!(effective_parallel_workers(4, 8, true, true, false), 4);
        // Non-rotational storage (NVMe/SSD/non-Linux) keeps requested workers clamped to max.
        assert_eq!(effective_parallel_workers(4, 8, false, false, false), 4);
        assert_eq!(effective_parallel_workers(16, 8, false, false, false), 8);
        // Opened weights expose consistent effective_read_threads matching the helper.
        let dir = tempfile::tempdir().unwrap();
        let path = write(&dir, &gguf(&[], &[]));
        let mut weights = GgufWeights::open(&path, LIMITS, None).unwrap();
        weights.is_rotational = true;
        weights.explicit_read_threads = false;
        assert!(weights.is_rotational());
        assert_eq!(weights.effective_read_threads(4), 1);
        weights.explicit_read_threads = true;
        assert_eq!(weights.effective_read_threads(4), 4);
        weights.explicit_read_threads = false;
        weights.has_backing.store(true, Ordering::Release);
        assert_eq!(weights.effective_read_threads(4), 4);
    }

    #[test]
    fn meta_array_readers_decode_and_fail_closed() {
        let kv_arr = |key: &str, elem_type: u32, count: u64, payload: &[u8]| -> Vec<u8> {
            let mut out = string(key);
            out.extend_from_slice(&9u32.to_le_bytes());
            out.extend_from_slice(&elem_type.to_le_bytes());
            out.extend_from_slice(&count.to_le_bytes());
            out.extend_from_slice(payload);
            out
        };
        let mut f32_bytes = Vec::new();
        for v in [0.3f32, 0.05, 0.0] {
            f32_bytes.extend_from_slice(&v.to_le_bytes());
        }
        let mut u32_bytes = Vec::new();
        for v in [12u32, 14, 16] {
            u32_bytes.extend_from_slice(&v.to_le_bytes());
        }
        let mut i32_bytes = Vec::new();
        for v in [12i32, 14, 16] {
            i32_bytes.extend_from_slice(&v.to_le_bytes());
        }
        let mut i32_neg_bytes = Vec::new();
        for v in [12i32, -1] {
            i32_neg_bytes.extend_from_slice(&v.to_le_bytes());
        }
        let mut str_bytes = Vec::new();
        for s in ["low", "high"] {
            str_bytes.extend_from_slice(&string(s));
        }
        let kvs = vec![
            kv_arr("k.f32", 6, 3, &f32_bytes),
            kv_arr("k.u32", 4, 3, &u32_bytes),
            kv_arr("k.i32", 5, 3, &i32_bytes),
            kv_arr("k.i32_neg", 5, 2, &i32_neg_bytes),
            kv_arr("k.str", 8, 2, &str_bytes),
        ];
        let dir = tempfile::tempdir().unwrap();
        let path = write(&dir, &gguf(&kvs, &[]));
        let weights = GgufWeights::open(&path, LIMITS, None).unwrap();
        assert_eq!(
            weights.read_meta_f32_array("k.f32", 4).unwrap(),
            Some(vec![0.3, 0.05, 0.0])
        );
        assert_eq!(
            weights.read_meta_u32_array("k.u32", 4).unwrap(),
            Some(vec![12, 14, 16])
        );
        assert_eq!(
            weights.read_meta_u32_array("k.i32", 4).unwrap(),
            Some(vec![12, 14, 16])
        );
        assert!(matches!(
            weights.read_meta_u32_array("k.i32_neg", 4),
            Err(EngError::Checkpoint(_))
        ));
        assert_eq!(
            weights.read_meta_string_array("k.str", 4, 64).unwrap(),
            Some(vec!["low".to_owned(), "high".to_owned()])
        );
        assert_eq!(weights.read_meta_f32_array("k.absent", 4).unwrap(), None);
        assert!(matches!(
            weights.read_meta_u32_array("k.f32", 4),
            Err(EngError::Checkpoint(_))
        ));
        assert!(matches!(
            weights.read_meta_f32_array("k.f32", 2),
            Err(EngError::Checkpoint(_))
        ));
        assert!(matches!(
            weights.read_meta_string_array("k.str", 4, 4),
            Err(EngError::Checkpoint(_))
        ));
    }
}
