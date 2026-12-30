//! Shared MoE expert-slot cassette registry and live overlay engine.
//!
//! A cassette is an external binary overlay (`manifest.json` and `.bin`, schema v1) produced by
//! `scripts/moe_cassette.py`. An apply or revert updates only the target slot byte ranges through
//! [`CassetteBackend`]. It saves original bytes lazily for lossless revert. It also bumps a
//! monotonic generation counter so callers invalidate captured graphs and prefix KV entries.
//!
//! Switching runs only at a step boundary, off the hot decode path.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::Read as _;
use std::path::{Component, Path};
use std::sync::{Arc, Mutex};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::EngError;
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
use crate::family::project::cuda::{CudaWeight, CudaWeights};
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
use crate::family::step::expert_store::CompactedExpertStore;
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
use crate::kernels::cuda::{BufferBacking, CudaContext, DeviceBuffer, DeviceStream};

/// Supported cassette manifest schema version (matches `scripts/moe_cassette.py`).
pub const CASSETTE_SCHEMA_VERSION: u32 = 1;

/// Maximum cassette manifest file size accepted from disk (16 MiB).
const MAX_MANIFEST_BYTES: u64 = 16 * 1024 * 1024;

/// Maximum cassette payload file size accepted from disk (2 GiB).
const MAX_PAYLOAD_BYTES: u64 = 2 * 1024 * 1024 * 1024;

/// Default cumulative payload byte cap across all loaded cassettes in one registry (2 GiB).
pub const DEFAULT_MAX_REGISTRY_BYTES: u64 = 2 * 1024 * 1024 * 1024;

/// One contiguous byte replacement inside a stacked expert, router, bias, or scale tensor.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CassetteEntry {
    pub layer: usize,
    pub slot: usize,
    pub tensor: String,
    #[serde(rename = "type")]
    pub tensor_type: String,
    pub abs_offset: u64,
    pub byte_len: usize,
    pub orig_sha256: String,
    pub new_sha256: String,
    pub orig_payload_offset: u64,
    pub new_payload_offset: u64,
}

/// Serialized header for a cassette bundle (`manifest.json`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CassetteManifest {
    pub schema: u32,
    pub kind: String,
    pub arch: String,
    pub source_file_size: u64,
    pub expert_count: usize,
    pub payload_file: String,
    pub payload_bytes: u64,
    pub entries: Vec<CassetteEntry>,
}

/// In-memory validated cassette bundle ready to apply and revert.
#[derive(Debug, Clone)]
pub struct CassetteBundle {
    pub manifest: CassetteManifest,
    payload: Vec<u8>,
}

/// Read-only status summary returned to callers and HTTP status handlers.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct CassetteSummary {
    pub id: String,
    pub kind: String,
    pub arch: String,
    pub entry_count: usize,
    pub patch_bytes: usize,
    pub active: bool,
}

/// Optional engine target fields validated before any revert or write.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CassetteTargetMetadata {
    pub arch: Option<String>,
    pub expert_count: Option<usize>,
    pub source_file_size: Option<u64>,
}

impl CassetteTargetMetadata {
    /// Builds target metadata from optional arch and expert count values.
    #[cfg_attr(
        not(any(
            all(feature = "native-cuda", target_os = "linux"),
            all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"),
            test
        )),
        allow(dead_code)
    )]
    pub fn new(arch: Option<&str>, expert_count: Option<usize>) -> Self {
        Self {
            arch: arch.map(str::to_owned),
            expert_count,
            source_file_size: None,
        }
    }
}

/// Hardware-agnostic slice read and write interface for resident or host-mapped backends.
pub trait CassetteBackend {
    /// Validates manifest fields against engine target facts before any revert or write.
    fn validate_manifest(&self, _manifest: &CassetteManifest) -> Result<(), EngError> {
        Ok(())
    }
    fn read_slice(&mut self, entry: &CassetteEntry, out: &mut [u8]) -> Result<(), EngError>;
    fn write_slice(&mut self, entry: &CassetteEntry, data: &[u8]) -> Result<(), EngError>;
    fn invalidate_after_swap(&mut self);
}

/// Reply returned after a step-boundary cassette selection completes on the engine worker.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct CassetteSelectReply {
    pub(crate) active_id: Option<String>,
    pub(crate) generation: u64,
    pub(crate) snapshot_bytes: usize,
}

/// Outcome of applying a cassette switch, separating invalidation from request error status.
#[derive(Debug)]
pub(crate) struct CassetteApplyOutcome {
    pub(crate) result: Result<CassetteSelectReply, EngError>,
    pub(crate) invalidated: bool,
    pub(crate) active_after: bool,
    #[cfg_attr(
        not(any(
            feature = "server",
            feature = "native-cuda",
            all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"),
            test
        )),
        allow(dead_code)
    )]
    pub(crate) generation_after: u64,
}

/// Builds a non-invalidating refusal for backends without runtime MoE cassette support.
pub(crate) fn unsupported_outcome() -> CassetteApplyOutcome {
    CassetteApplyOutcome {
        result: Err(bad(
            "this engine backend does not support runtime MoE cassettes",
        )),
        invalidated: false,
        active_after: false,
        generation_after: 0,
    }
}

/// Cross-layer step-boundary cassette selection request sent from HTTP handlers to the worker.
#[derive(Clone)]
#[cfg_attr(
    not(any(
        feature = "native-cuda",
        all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"),
        test
    )),
    allow(dead_code)
)]
pub(crate) struct CassetteSelectOp {
    pub(crate) registry: Arc<Mutex<CassetteRegistry>>,
    pub(crate) target_id: Option<String>,
}

impl CassetteSelectOp {
    /// Locks the shared [`CassetteRegistry`] and applies `target_id` through `backend`.
    /// Reports cache and graph invalidation for every weight change, including `Err` results.
    #[cfg_attr(
        not(any(
            feature = "native-cuda",
            all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"),
            test
        )),
        allow(dead_code)
    )]
    pub(crate) fn execute_outcome<B: CassetteBackend>(
        &self,
        backend: &mut B,
    ) -> CassetteApplyOutcome {
        let Ok(mut reg) = self.registry.lock() else {
            return CassetteApplyOutcome {
                result: Err(bad("cassette registry lock poisoned")),
                invalidated: false,
                active_after: false,
                generation_after: 0,
            };
        };
        let gen_before = reg.generation();
        let res = reg.select(self.target_id.as_deref(), backend);
        let gen_after = reg.generation();
        let active_after = reg.active_id().is_some() || reg.is_dirty();
        let invalidated = gen_after != gen_before;
        let result = res.map(|generation| CassetteSelectReply {
            active_id: reg.active_id().map(str::to_owned),
            generation,
            snapshot_bytes: reg.snapshot_bytes(),
        });
        CassetteApplyOutcome {
            result,
            invalidated,
            active_after,
            generation_after: gen_after,
        }
    }
}

/// Runs a step-boundary cassette selection through [`CudaCassetteBackend`].
/// Reports full invalidation state for every weight change, including mid-switch failures.
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
pub(crate) fn execute_cuda_cassette_op(
    ctx: &CudaContext,
    stream: &DeviceStream,
    weights: &CudaWeights,
    expert_store: Option<&CompactedExpertStore>,
    target: CassetteTargetMetadata,
    op: &CassetteSelectOp,
) -> CassetteApplyOutcome {
    let mut dummy_invalidated = false;
    let mut on_invalidate = || {
        dummy_invalidated = true;
    };
    let mut backend = CudaCassetteBackend::new(
        ctx,
        stream,
        weights,
        expert_store,
        target,
        &mut on_invalidate,
    );
    let mut outcome = op.execute_outcome(&mut backend);
    outcome.invalidated |= dummy_invalidated;
    outcome
}

/// Validates a cassette entry against resolved weight dtype and buffer size.
#[cfg_attr(
    not(any(
        all(feature = "native-cuda", target_os = "linux"),
        all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"),
        test
    )),
    allow(dead_code)
)]
pub(crate) fn validate_weight_entry(
    entry: &CassetteEntry,
    weight_type_name: &str,
    buf_bytes: usize,
    expected_experts: Option<usize>,
) -> Result<(), EngError> {
    if !weight_type_name.eq_ignore_ascii_case(&entry.tensor_type) {
        return Err(bad(format!(
            "cassette tensor {} dtype mismatch: manifest says {}, engine holds {weight_type_name}",
            entry.tensor, entry.tensor_type
        )));
    }
    if let Some(experts) = expected_experts {
        let expected_bytes = entry
            .byte_len
            .checked_mul(experts)
            .ok_or_else(|| bad("cassette expected tensor byte length overflow"))?;
        if experts == 0 || buf_bytes != expected_bytes {
            return Err(bad(format!(
                "cassette tensor {} size mismatch: engine holds {buf_bytes} bytes, expected {expected_bytes} ({experts} experts * {})",
                entry.tensor, entry.byte_len
            )));
        }
    }
    Ok(())
}

/// Validates manifest fields against optional engine target facts.
#[cfg_attr(
    not(any(
        all(feature = "native-cuda", target_os = "linux"),
        all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"),
        test
    )),
    allow(dead_code)
)]
pub(crate) fn validate_manifest_against_target(
    manifest: &CassetteManifest,
    target: &CassetteTargetMetadata,
) -> Result<(), EngError> {
    if let Some(arch) = target.arch.as_deref()
        && manifest.arch != arch
    {
        return Err(bad(format!(
            "cassette arch mismatch: manifest says {:?}, engine expects {arch:?}",
            manifest.arch
        )));
    }
    if let Some(experts) = target.expert_count
        && manifest.expert_count != experts
    {
        return Err(bad(format!(
            "cassette expert_count mismatch: manifest says {}, engine expects {experts}",
            manifest.expert_count
        )));
    }
    if let Some(file_size) = target.source_file_size
        && manifest.source_file_size != file_size
    {
        return Err(bad(format!(
            "cassette source_file_size mismatch: manifest says {}, engine expects {file_size}",
            manifest.source_file_size
        )));
    }
    Ok(())
}

/// Shared CUDA [`CassetteBackend`] operating on native or raw resident weight buffers.
///
/// Refuses tiled weights, compacted/evicted expert layers, and CUDA VMM buffers before issuing
/// any device transfer so invalid cassette requests return host errors without latching
/// `TERMINAL`.
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
pub(crate) struct CudaCassetteBackend<'a> {
    ctx: &'a CudaContext,
    stream: &'a DeviceStream,
    weights: &'a CudaWeights,
    expert_store: Option<&'a CompactedExpertStore>,
    target: CassetteTargetMetadata,
    synced: bool,
    on_invalidate: &'a mut dyn FnMut(),
}

#[cfg(all(feature = "native-cuda", target_os = "linux"))]
impl<'a> CudaCassetteBackend<'a> {
    pub(crate) fn new(
        ctx: &'a CudaContext,
        stream: &'a DeviceStream,
        weights: &'a CudaWeights,
        expert_store: Option<&'a CompactedExpertStore>,
        target: CassetteTargetMetadata,
        on_invalidate: &'a mut dyn FnMut(),
    ) -> Self {
        Self {
            ctx,
            stream,
            weights,
            expert_store,
            target,
            synced: false,
            on_invalidate,
        }
    }

    fn ensure_synced(&mut self) -> Result<(), EngError> {
        if !self.synced {
            self.stream.synchronize()?;
            self.synced = true;
        }
        Ok(())
    }

    fn resolve_buffer(&self, entry: &CassetteEntry) -> Result<(&'a DeviceBuffer, usize), EngError> {
        let (buf, weight_type_name, weight_experts) = if let Some(store) = self.expert_store
            && let Some(buf) = store.cassette_buffer(&entry.tensor)?
        {
            return Err(bad(format!(
                "cassette tensor {} is managed by CompactedExpertStore ({} bytes)",
                entry.tensor,
                buf.bytes()
            )));
        } else {
            match self.weights.get(&entry.tensor) {
                Some(CudaWeight::Native { weight, .. }) => (
                    weight.buffer(),
                    weight.quant().gguf().name(),
                    weight.experts(),
                ),
                Some(CudaWeight::Raw { ty, buffer, .. }) => (buffer, ty.name(), None),
                Some(CudaWeight::Tiled { .. }) => {
                    return Err(bad(format!(
                        "cassette tensor {} uses tiled layout; native block layout required",
                        entry.tensor
                    )));
                }
                None => {
                    return Err(bad(format!(
                        "cassette tensor {} not loaded on this engine",
                        entry.tensor
                    )));
                }
            }
        };
        if !matches!(
            buf.backing(),
            BufferBacking::Device | BufferBacking::HostMapped
        ) {
            return Err(bad(format!(
                "cassette slice IO over {} buffers is not supported yet for {}",
                buf.backing().label(),
                entry.tensor
            )));
        }
        if entry.byte_len == 0 {
            return Err(bad(format!(
                "cassette slice {} has zero length",
                entry.tensor
            )));
        }
        let expected_experts = self.target.expert_count.or(weight_experts);
        validate_weight_entry(entry, weight_type_name, buf.bytes(), expected_experts)?;
        let offset = entry
            .slot
            .checked_mul(entry.byte_len)
            .ok_or_else(|| bad("cassette slot offset overflow"))?;
        let end = offset
            .checked_add(entry.byte_len)
            .ok_or_else(|| bad("cassette slice end overflow"))?;
        if end > buf.bytes() {
            return Err(bad(format!(
                "cassette slice {}[{}] ({offset}..{end}) exceeds buffer length {}",
                entry.tensor,
                entry.slot,
                buf.bytes()
            )));
        }
        Ok((buf, offset))
    }
}

#[cfg(all(feature = "native-cuda", target_os = "linux"))]
impl CassetteBackend for CudaCassetteBackend<'_> {
    fn validate_manifest(&self, manifest: &CassetteManifest) -> Result<(), EngError> {
        validate_manifest_against_target(manifest, &self.target)
    }

    fn read_slice(&mut self, entry: &CassetteEntry, out: &mut [u8]) -> Result<(), EngError> {
        let (buf, offset) = self.resolve_buffer(entry)?;
        self.ensure_synced()?;
        self.ctx
            .download_range(buf.range(offset, entry.byte_len)?, out)
    }

    fn write_slice(&mut self, entry: &CassetteEntry, data: &[u8]) -> Result<(), EngError> {
        let (buf, offset) = self.resolve_buffer(entry)?;
        self.ensure_synced()?;
        self.ctx.upload_at(buf, offset, data)
    }

    fn invalidate_after_swap(&mut self) {
        (self.on_invalidate)();
    }
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct SliceKey {
    tensor: String,
    abs_offset: u64,
    byte_len: usize,
}

/// Single owner of loaded cassettes, active selection, generation counter, and base snapshots.
#[derive(Debug)]
pub struct CassetteRegistry {
    bundles: BTreeMap<String, CassetteBundle>,
    active_id: Option<String>,
    dirty: bool,
    generation: u64,
    max_total_bytes: u64,
    base_snapshots: BTreeMap<SliceKey, (CassetteEntry, Vec<u8>)>,
}

impl Default for CassetteRegistry {
    fn default() -> Self {
        Self::with_max_total_bytes(DEFAULT_MAX_REGISTRY_BYTES)
    }
}

fn bad(message: impl Into<String>) -> EngError {
    EngError::BadRequest(message.into())
}

fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(64);
    for byte in digest {
        use std::fmt::Write as _;
        let _ = write!(out, "{byte:02x}");
    }
    out
}

fn slice_payload(payload: &[u8], offset: u64, len: usize) -> Result<&[u8], EngError> {
    let start = usize::try_from(offset).map_err(|_| bad("cassette payload offset overflow"))?;
    let end = start
        .checked_add(len)
        .ok_or_else(|| bad("cassette payload length overflow"))?;
    payload
        .get(start..end)
        .ok_or_else(|| bad("cassette payload slice out of bounds"))
}

fn validate_single_filename(name: &str) -> Result<(), EngError> {
    let mut comps = Path::new(name).components();
    match (comps.next(), comps.next()) {
        (Some(Component::Normal(_)), None) => Ok(()),
        _ => Err(bad("invalid cassette payload_file name")),
    }
}

fn validate_no_overlaps(entries: &[CassetteEntry]) -> Result<(), EngError> {
    let mut ranges: Vec<(u64, u64, &str)> = Vec::with_capacity(entries.len());
    for entry in entries {
        let len = u64::try_from(entry.byte_len).map_err(|_| bad("cassette byte_len overflow"))?;
        let end = entry
            .abs_offset
            .checked_add(len)
            .ok_or_else(|| bad("cassette abs_offset overflow"))?;
        ranges.push((entry.abs_offset, end, entry.tensor.as_str()));
    }
    ranges.sort_by_key(|&(start, end, _)| (start, end));
    for pair in ranges.windows(2) {
        let (a_start, a_end, a_name) = pair[0];
        let (b_start, _, b_name) = pair[1];
        if b_start < a_end {
            return Err(bad(format!(
                "overlapping cassette slices: {a_name} [{a_start}..{a_end}) collides with {b_name} at {b_start}"
            )));
        }
    }
    Ok(())
}

fn read_regular_file_capped(path: &Path, limit: u64, label: &str) -> Result<Vec<u8>, EngError> {
    let sym_meta = fs::symlink_metadata(path)
        .map_err(|err| bad(format!("read cassette {label}: {:?}", err.kind())))?;
    if !sym_meta.file_type().is_file() {
        return Err(bad(format!("cassette {label} is not a regular file")));
    }
    let file = fs::File::open(path)
        .map_err(|err| bad(format!("read cassette {label}: {:?}", err.kind())))?;
    let meta = file
        .metadata()
        .map_err(|err| bad(format!("read cassette {label}: {:?}", err.kind())))?;
    if !meta.is_file() {
        return Err(bad(format!("cassette {label} is not a regular file")));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if meta.nlink() > 1 {
            return Err(bad(format!("cassette {label} hard links are not allowed")));
        }
    }
    if meta.len() > limit {
        return Err(bad(format!(
            "cassette {label} exceeds maximum allowed size"
        )));
    }
    let mut buf = Vec::new();
    file.take(limit.saturating_add(1))
        .read_to_end(&mut buf)
        .map_err(|err| bad(format!("read cassette {label}: {:?}", err.kind())))?;
    let read_len = u64::try_from(buf.len()).map_err(|_| bad("cassette file length overflow"))?;
    if read_len > limit {
        return Err(bad(format!(
            "cassette {label} exceeds maximum allowed size"
        )));
    }
    Ok(buf)
}

fn check_no_symlink_below(canon_root: &Path, target: &Path, label: &str) -> Result<(), EngError> {
    let rel = target.strip_prefix(canon_root).map_err(|_| {
        bad(format!(
            "cassette {label} path must stay inside the configured cassette directory"
        ))
    })?;
    if rel.as_os_str().is_empty() {
        return Err(bad(format!(
            "cassette {label} path must stay inside the configured cassette directory"
        )));
    }
    let mut cur = canon_root.to_path_buf();
    for comp in rel.components() {
        cur.push(comp);
        let meta = fs::symlink_metadata(&cur)
            .map_err(|err| bad(format!("read cassette {label}: {:?}", err.kind())))?;
        if meta.file_type().is_symlink() {
            return Err(bad(format!("cassette {label} symlinks are not allowed")));
        }
    }
    Ok(())
}

fn canonical_path_within_root(
    canon_root: &Path,
    path: &Path,
    label: &str,
) -> Result<std::path::PathBuf, EngError> {
    check_no_symlink_below(canon_root, path, label)?;
    let sym_meta = fs::symlink_metadata(path)
        .map_err(|err| bad(format!("read cassette {label}: {:?}", err.kind())))?;
    if sym_meta.file_type().is_symlink() {
        return Err(bad(format!("cassette {label} symlinks are not allowed")));
    }
    if !sym_meta.file_type().is_file() {
        return Err(bad(format!("cassette {label} is not a regular file")));
    }
    let canon = fs::canonicalize(path)
        .map_err(|err| bad(format!("read cassette {label}: {:?}", err.kind())))?;
    if !canon.starts_with(canon_root) || canon == canon_root {
        return Err(bad(format!(
            "cassette {label} path must stay inside the configured cassette directory"
        )));
    }
    check_no_symlink_below(canon_root, &canon, label)?;
    Ok(canon)
}

impl CassetteBundle {
    /// Loads a cassette bundle inside `root` while capping payload reads to `max_payload_bytes`.
    /// All returned errors omit host filesystem paths.
    pub fn load_within_root_with_limit(
        manifest_path: &Path,
        root: &Path,
        max_payload_bytes: u64,
    ) -> Result<Self, EngError> {
        let root_sym = fs::symlink_metadata(root)
            .map_err(|_| bad("configured cassette directory is unavailable"))?;
        if root_sym.file_type().is_symlink() {
            return Err(bad(
                "configured cassette directory symlinks are not allowed",
            ));
        }
        if !root_sym.file_type().is_dir() {
            return Err(bad("configured cassette directory is not a directory"));
        }
        let canon_root = fs::canonicalize(root)
            .map_err(|_| bad("configured cassette directory is unavailable"))?;
        let root_meta = fs::metadata(&canon_root)
            .map_err(|_| bad("configured cassette directory is unavailable"))?;
        if !root_meta.is_dir() {
            return Err(bad("configured cassette directory is not a directory"));
        }
        if manifest_path
            .components()
            .any(|c| matches!(c, Component::ParentDir))
        {
            return Err(bad(
                "cassette manifest path must stay inside the configured cassette directory",
            ));
        }
        let candidate = if manifest_path.is_absolute() {
            let rel = manifest_path
                .strip_prefix(&canon_root)
                .or_else(|_| manifest_path.strip_prefix(root))
                .map_err(|_| {
                    bad("cassette manifest path must stay inside the configured cassette directory")
                })?;
            if rel.as_os_str().is_empty() {
                return Err(bad(
                    "cassette manifest path must stay inside the configured cassette directory",
                ));
            }
            canon_root.join(rel)
        } else {
            canon_root.join(manifest_path)
        };
        let canon_manifest = canonical_path_within_root(&canon_root, &candidate, "manifest")?;
        let raw_bytes = read_regular_file_capped(&canon_manifest, MAX_MANIFEST_BYTES, "manifest")?;
        let raw = String::from_utf8(raw_bytes)
            .map_err(|_| bad("cassette manifest is not valid UTF-8"))?;
        let manifest: CassetteManifest = serde_json::from_str(&raw)
            .map_err(|err| bad(format!("parse cassette manifest: {err}")))?;
        validate_single_filename(&manifest.payload_file)?;
        if manifest.payload_bytes > MAX_PAYLOAD_BYTES {
            return Err(bad("cassette payload exceeds maximum allowed size"));
        }
        let effective_limit = MAX_PAYLOAD_BYTES.min(max_payload_bytes);
        if manifest.payload_bytes > effective_limit {
            return Err(bad("cassette registry byte cap exceeded"));
        }
        let parent = canon_manifest
            .parent()
            .ok_or_else(|| bad("cassette manifest path has no parent directory"))?;
        let payload_path = parent.join(&manifest.payload_file);
        let canon_payload = canonical_path_within_root(&canon_root, &payload_path, "payload")?;
        let payload = read_regular_file_capped(&canon_payload, effective_limit, "payload")
            .map_err(|err| {
                if effective_limit < MAX_PAYLOAD_BYTES
                    && err.describe().contains("exceeds maximum allowed size")
                {
                    bad("cassette registry byte cap exceeded")
                } else {
                    err
                }
            })?;
        Self::from_parts(manifest, payload)
    }

    /// Loads a cassette bundle from `manifest_path` for unit tests.
    #[cfg(test)]
    pub fn load(manifest_path: &Path) -> Result<Self, EngError> {
        let raw_bytes = read_regular_file_capped(manifest_path, MAX_MANIFEST_BYTES, "manifest")?;
        let raw = String::from_utf8(raw_bytes)
            .map_err(|_| bad("cassette manifest is not valid UTF-8"))?;
        let manifest: CassetteManifest = serde_json::from_str(&raw)
            .map_err(|err| bad(format!("parse cassette manifest: {err}")))?;
        validate_single_filename(&manifest.payload_file)?;
        if manifest.payload_bytes > MAX_PAYLOAD_BYTES {
            return Err(bad("cassette payload exceeds maximum allowed size"));
        }
        let parent = manifest_path
            .parent()
            .ok_or_else(|| bad("cassette manifest path has no parent directory"))?;
        let payload_path = parent.join(&manifest.payload_file);
        let payload = read_regular_file_capped(&payload_path, MAX_PAYLOAD_BYTES, "payload")?;
        Self::from_parts(manifest, payload)
    }

    /// Construct and validate a cassette bundle from parsed manifest and raw payload bytes.
    pub fn from_parts(manifest: CassetteManifest, payload: Vec<u8>) -> Result<Self, EngError> {
        if manifest.schema != CASSETTE_SCHEMA_VERSION {
            return Err(bad(format!(
                "unsupported cassette schema {} (expected {CASSETTE_SCHEMA_VERSION})",
                manifest.schema
            )));
        }
        if manifest.expert_count == 0 {
            return Err(bad("cassette manifest expert_count must be positive"));
        }
        if manifest.entries.is_empty() {
            return Err(bad("cassette manifest contains no entries"));
        }
        let payload_len =
            u64::try_from(payload.len()).map_err(|_| bad("payload length overflow"))?;
        if payload_len != manifest.payload_bytes {
            return Err(bad(format!(
                "cassette payload length mismatch: got {payload_len}, manifest says {}",
                manifest.payload_bytes
            )));
        }
        validate_no_overlaps(&manifest.entries)?;
        let mut seen_slots: BTreeSet<(&str, usize)> = BTreeSet::new();
        let mut tensor_meta: BTreeMap<&str, (&str, usize)> = BTreeMap::new();
        for entry in &manifest.entries {
            if entry.byte_len == 0 {
                return Err(bad(format!(
                    "cassette entry for {}[{}] has zero byte_len",
                    entry.tensor, entry.slot
                )));
            }
            if entry.slot >= manifest.expert_count {
                return Err(bad(format!(
                    "cassette slot {} out of bounds for expert_count {}",
                    entry.slot, manifest.expert_count
                )));
            }
            if let Some(&(prev_type, prev_len)) = tensor_meta.get(entry.tensor.as_str()) {
                if !prev_type.eq_ignore_ascii_case(&entry.tensor_type) || prev_len != entry.byte_len
                {
                    return Err(bad(format!(
                        "inconsistent cassette metadata for {}: expected ({prev_type}, {prev_len} bytes), got ({}, {} bytes)",
                        entry.tensor, entry.tensor_type, entry.byte_len
                    )));
                }
            } else {
                tensor_meta.insert(
                    entry.tensor.as_str(),
                    (entry.tensor_type.as_str(), entry.byte_len),
                );
            }
            if !seen_slots.insert((entry.tensor.as_str(), entry.slot)) {
                return Err(bad(format!(
                    "duplicate cassette entry for {}[{}]",
                    entry.tensor, entry.slot
                )));
            }
            let orig = slice_payload(&payload, entry.orig_payload_offset, entry.byte_len)?;
            if sha256_hex(orig) != entry.orig_sha256 {
                return Err(bad(format!(
                    "cassette orig_sha256 mismatch for {}[{}]",
                    entry.tensor, entry.slot
                )));
            }
            let new = slice_payload(&payload, entry.new_payload_offset, entry.byte_len)?;
            if sha256_hex(new) != entry.new_sha256 {
                return Err(bad(format!(
                    "cassette new_sha256 mismatch for {}[{}]",
                    entry.tensor, entry.slot
                )));
            }
        }
        Ok(Self { manifest, payload })
    }

    /// Total replacement bytes written on activation.
    pub fn patch_bytes(&self) -> usize {
        self.manifest.entries.iter().map(|e| e.byte_len).sum()
    }

    /// Total host payload bytes retained in memory for this bundle.
    pub fn payload_bytes(&self) -> usize {
        self.payload.len()
    }

    fn replacement(&self, entry: &CassetteEntry) -> Result<&[u8], EngError> {
        slice_payload(&self.payload, entry.new_payload_offset, entry.byte_len)
    }
}

fn slice_key(entry: &CassetteEntry) -> SliceKey {
    SliceKey {
        tensor: entry.tensor.clone(),
        abs_offset: entry.abs_offset,
        byte_len: entry.byte_len,
    }
}

/// Reads and verifies every target slice before any device write runs.
fn verify_and_capture<B: CassetteBackend>(
    id: &str,
    bundle: &CassetteBundle,
    backend: &mut B,
) -> Result<Vec<(SliceKey, CassetteEntry, Vec<u8>)>, EngError> {
    let mut captured = Vec::with_capacity(bundle.manifest.entries.len());
    for entry in &bundle.manifest.entries {
        let mut buf = vec![0u8; entry.byte_len];
        backend.read_slice(entry, &mut buf)?;
        if sha256_hex(&buf) != entry.orig_sha256 {
            return Err(bad(format!(
                "base checkpoint digest mismatch for {}[{}]; refusing to apply cassette {id:?}",
                entry.tensor, entry.slot
            )));
        }
        captured.push((slice_key(entry), entry.clone(), buf));
    }
    Ok(captured)
}

/// Writes `bundle` replacements and rolls back every already-written slice on failure.
/// Returns `Err((err, rollback_failed))`. `rollback_failed` is true after a failed rollback write,
/// which can leave weights torn.
fn apply_with_rollback<B: CassetteBackend>(
    bundle: &CassetteBundle,
    captured: &[(SliceKey, CassetteEntry, Vec<u8>)],
    backend: &mut B,
) -> Result<(), (EngError, bool)> {
    for (written, entry) in bundle.manifest.entries.iter().enumerate() {
        let res = bundle
            .replacement(entry)
            .and_then(|bytes| backend.write_slice(entry, bytes));
        if let Err(err) = res {
            let mut rollback_failed = false;
            for idx in (0..written).rev() {
                if backend
                    .write_slice(&bundle.manifest.entries[idx], &captured[idx].2)
                    .is_err()
                {
                    rollback_failed = true;
                }
            }
            return Err((err, rollback_failed));
        }
    }
    Ok(())
}

fn revert_all_snapshots<B: CassetteBackend>(
    snapshots: &BTreeMap<SliceKey, (CassetteEntry, Vec<u8>)>,
    backend: &mut B,
) -> Result<(), (EngError, bool)> {
    for (entry, saved) in snapshots.values() {
        if let Err(err) = backend.write_slice(entry, saved) {
            // Conservatively mark dirty even on slice 0 because a transfer may fail mid-write.
            return Err((err, true));
        }
    }
    Ok(())
}

/// Attempts to re-apply `bundle` after a failed switch. Returns `Err(clean_base)` where
/// `clean_base == true` means zero writes landed or every undo write succeeded, and `false` means
/// weights may remain torn.
fn reapply_bundle<B: CassetteBackend>(
    bundle: &CassetteBundle,
    backend: &mut B,
) -> Result<(), bool> {
    for (written, entry) in bundle.manifest.entries.iter().enumerate() {
        let res = bundle
            .replacement(entry)
            .and_then(|bytes| backend.write_slice(entry, bytes));
        if res.is_err() {
            // Best-effort undo of partial re-apply so backend stays on base weights.
            let mut clean_base = true;
            for idx in (0..written).rev() {
                let prev = &bundle.manifest.entries[idx];
                match slice_payload(&bundle.payload, prev.orig_payload_offset, prev.byte_len) {
                    Ok(orig) => {
                        if backend.write_slice(prev, orig).is_err() {
                            clean_base = false;
                        }
                    }
                    Err(_) => {
                        clean_base = false;
                    }
                }
            }
            return Err(clean_base);
        }
    }
    Ok(())
}

impl CassetteRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_max_total_bytes(max_total_bytes: u64) -> Self {
        Self {
            bundles: BTreeMap::new(),
            active_id: None,
            dirty: false,
            generation: 0,
            max_total_bytes,
            base_snapshots: BTreeMap::new(),
        }
    }

    pub fn active_id(&self) -> Option<&str> {
        self.active_id.as_deref()
    }

    /// True after a partial write or failed rollback that can leave backend weights torn.
    pub fn is_dirty(&self) -> bool {
        self.dirty
    }

    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// Total host payload bytes retained across all loaded bundles.
    pub fn total_payload_bytes(&self) -> u64 {
        self.bundles.values().fold(0u64, |acc, bundle| {
            acc.saturating_add(bundle.payload_bytes() as u64)
        })
    }

    /// Remaining payload bytes available under `max_total_bytes` for `id`.
    pub fn remaining_bytes_for(&self, id: &str) -> u64 {
        let existing = self
            .bundles
            .get(id)
            .map_or(0u64, |old| old.payload_bytes() as u64);
        let used = self.total_payload_bytes().saturating_sub(existing);
        self.max_total_bytes.saturating_sub(used)
    }

    /// Total host bytes currently retained in lazy base-weight snapshots.
    pub fn snapshot_bytes(&self) -> usize {
        self.base_snapshots
            .values()
            .map(|(_, bytes)| bytes.len())
            .sum()
    }

    /// Registers a cassette bundle under `id`. Refuses to replace an active cassette
    /// or exceed `max_total_bytes`. Returns `Ok(true)` on overwrite of an inactive id.
    pub fn register(
        &mut self,
        id: impl Into<String>,
        bundle: CassetteBundle,
    ) -> Result<bool, EngError> {
        let id = id.into();
        if id.trim().is_empty() {
            return Err(bad("cassette id must not be empty"));
        }
        if self.active_id.as_deref() == Some(id.as_str()) {
            return Err(bad(format!(
                "cannot overwrite active cassette {id:?}; deactivate first"
            )));
        }
        let existing_bytes = self
            .bundles
            .get(&id)
            .map_or(0u64, |old| old.payload_bytes() as u64);
        let replaced = self.bundles.contains_key(&id);
        let incoming_bytes = bundle.payload_bytes() as u64;
        let current_without_old = self.total_payload_bytes().saturating_sub(existing_bytes);
        let projected = current_without_old
            .checked_add(incoming_bytes)
            .ok_or_else(|| bad("cassette payload exceeds registry byte cap"))?;
        if projected > self.max_total_bytes {
            return Err(bad(format!(
                "cassette payload exceeds registry byte cap ({projected} > {} bytes)",
                self.max_total_bytes
            )));
        }
        self.bundles.insert(id, bundle);
        Ok(replaced)
    }

    /// List summaries for all loaded cassettes in deterministic ID order.
    pub fn list(&self) -> Vec<CassetteSummary> {
        self.bundles
            .iter()
            .map(|(id, bundle)| CassetteSummary {
                id: id.clone(),
                kind: bundle.manifest.kind.clone(),
                arch: bundle.manifest.arch.clone(),
                entry_count: bundle.manifest.entries.len(),
                patch_bytes: bundle.patch_bytes(),
                active: self.active_id.as_deref() == Some(id.as_str()),
            })
            .collect()
    }

    fn recover_after_failed_apply<B: CassetteBackend>(
        &mut self,
        prev_id: Option<String>,
        was_dirty: bool,
        backend: &mut B,
    ) {
        if let Some(prev_id) = prev_id {
            match reapply_bundle(&self.bundles[&prev_id], backend) {
                Ok(()) => {
                    self.dirty = false;
                    if was_dirty {
                        self.generation = self.generation.wrapping_add(1);
                        backend.invalidate_after_swap();
                    }
                }
                Err(true) => {
                    self.base_snapshots.clear();
                    self.active_id = None;
                    self.dirty = false;
                    self.generation = self.generation.wrapping_add(1);
                    backend.invalidate_after_swap();
                }
                Err(false) => {
                    self.dirty = true;
                    self.generation = self.generation.wrapping_add(1);
                    backend.invalidate_after_swap();
                }
            }
        } else if !self.base_snapshots.is_empty() || was_dirty {
            self.base_snapshots.clear();
            self.dirty = false;
            self.generation = self.generation.wrapping_add(1);
            backend.invalidate_after_swap();
        }
    }

    fn store_snapshots(&mut self, captured: Vec<(SliceKey, CassetteEntry, Vec<u8>)>) {
        self.base_snapshots.clear();
        for (key, entry, bytes) in captured {
            self.base_snapshots.insert(key, (entry, bytes));
        }
    }

    /// Activate `target_id` at a step boundary, or pass `None` to revert to base weights.
    pub fn select<B: CassetteBackend>(
        &mut self,
        target_id: Option<&str>,
        backend: &mut B,
    ) -> Result<u64, EngError> {
        if !self.dirty && self.active_id.as_deref() == target_id {
            return Ok(self.generation);
        }
        if let Some(id) = target_id {
            let Some(bundle) = self.bundles.get(id) else {
                return Err(bad(format!("unknown cassette id {id:?}")));
            };
            backend.validate_manifest(&bundle.manifest)?;
        }
        let was_dirty = self.dirty;
        let prev_id = self.active_id.clone();

        if !self.base_snapshots.is_empty() {
            if let Err((err, wrote_any)) = revert_all_snapshots(&self.base_snapshots, backend) {
                if wrote_any {
                    self.dirty = true;
                    self.generation = self.generation.wrapping_add(1);
                    backend.invalidate_after_swap();
                }
                return Err(err);
            }
            if target_id.is_none() {
                self.base_snapshots.clear();
                self.active_id = None;
                self.dirty = false;
                self.generation = self.generation.wrapping_add(1);
                backend.invalidate_after_swap();
                return Ok(self.generation);
            }
        }
        let Some(id) = target_id else {
            self.dirty = false;
            return Ok(self.generation);
        };

        let restore_err = match verify_and_capture(id, &self.bundles[id], backend) {
            Ok(captured) => match apply_with_rollback(&self.bundles[id], &captured, backend) {
                Ok(()) => {
                    self.store_snapshots(captured);
                    self.active_id = Some(id.to_owned());
                    self.dirty = false;
                    self.generation = self.generation.wrapping_add(1);
                    backend.invalidate_after_swap();
                    return Ok(self.generation);
                }
                Err((err, true)) => {
                    // Retain the target's base snapshots so a later `select(None)` repairs torn slices.
                    self.store_snapshots(captured);
                    self.active_id = None;
                    self.dirty = true;
                    self.generation = self.generation.wrapping_add(1);
                    backend.invalidate_after_swap();
                    return Err(err);
                }
                Err((err, false)) => err,
            },
            Err(err) => err,
        };
        self.recover_after_failed_apply(prev_id, was_dirty, backend);
        Err(restore_err)
    }

    /// Unload a cassette. Revert an active cassette to base weights first.
    pub fn unload<B: CassetteBackend>(
        &mut self,
        id: &str,
        backend: &mut B,
    ) -> Result<(), EngError> {
        if !self.bundles.contains_key(id) {
            return Err(bad(format!("unknown cassette id {id:?}")));
        }
        if self.active_id.as_deref() == Some(id) {
            self.select(None, backend)?;
        }
        self.bundles.remove(id);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct MemBackend {
        bytes: Vec<u8>,
        invalidations: usize,
    }

    impl CassetteBackend for MemBackend {
        fn read_slice(&mut self, entry: &CassetteEntry, out: &mut [u8]) -> Result<(), EngError> {
            let start = usize::try_from(entry.abs_offset).expect("offset");
            out.copy_from_slice(&self.bytes[start..start + entry.byte_len]);
            Ok(())
        }

        fn write_slice(&mut self, entry: &CassetteEntry, data: &[u8]) -> Result<(), EngError> {
            let start = usize::try_from(entry.abs_offset).expect("offset");
            self.bytes[start..start + entry.byte_len].copy_from_slice(data);
            Ok(())
        }

        fn invalidate_after_swap(&mut self) {
            self.invalidations += 1;
        }
    }

    fn make_bundle(arch: &str, offset: u64, orig: &[u8], new: &[u8]) -> CassetteBundle {
        let mut payload = Vec::with_capacity(orig.len() + new.len());
        payload.extend_from_slice(orig);
        let new_off = payload.len() as u64;
        payload.extend_from_slice(new);
        let manifest = CassetteManifest {
            schema: CASSETTE_SCHEMA_VERSION,
            kind: "test_patch".to_owned(),
            arch: arch.to_owned(),
            source_file_size: 64,
            expert_count: 4,
            payload_file: "patch.bin".to_owned(),
            payload_bytes: payload.len() as u64,
            entries: vec![CassetteEntry {
                layer: 1,
                slot: 0,
                tensor: "blk.1.exp_probs_b.bias".to_owned(),
                tensor_type: "F32".to_owned(),
                abs_offset: offset,
                byte_len: orig.len(),
                orig_sha256: sha256_hex(orig),
                new_sha256: sha256_hex(new),
                orig_payload_offset: 0,
                new_payload_offset: new_off,
            }],
        };
        CassetteBundle::from_parts(manifest, payload).expect("valid bundle")
    }

    #[test]
    fn select_switch_and_revert_restores_exact_base_bytes() {
        let base = vec![0u8, 1, 2, 3, 4, 5, 6, 7];
        let mut backend = MemBackend {
            bytes: base.clone(),
            invalidations: 0,
        };
        let mut reg = CassetteRegistry::new();
        reg.register(
            "cuda",
            make_bundle("raon1", 2, &[2, 3, 4, 5], &[9, 9, 9, 9]),
        )
        .expect("register cuda");
        reg.register("sql", make_bundle("raon1", 2, &[2, 3, 4, 5], &[7, 7, 7, 7]))
            .expect("register sql");

        assert_eq!(
            reg.select(Some("cuda"), &mut backend).expect("apply cuda"),
            1
        );
        assert_eq!(backend.bytes, vec![0, 1, 9, 9, 9, 9, 6, 7]);
        assert_eq!(reg.snapshot_bytes(), 4);
        assert_eq!(backend.invalidations, 1);

        assert_eq!(
            reg.select(Some("sql"), &mut backend).expect("switch sql"),
            2
        );
        assert_eq!(backend.bytes, vec![0, 1, 7, 7, 7, 7, 6, 7]);
        assert_eq!(backend.invalidations, 2);

        reg.unload("sql", &mut backend).expect("unload sql");
        assert_eq!(backend.bytes, base);
        assert_eq!(reg.snapshot_bytes(), 0);
        assert_eq!(reg.active_id(), None);
        assert_eq!(backend.invalidations, 3);
    }

    #[test]
    fn digest_mismatch_refuses_swap_without_mutation() {
        let mut backend = MemBackend {
            bytes: vec![42u8; 8],
            invalidations: 0,
        };
        let mut reg = CassetteRegistry::new();
        reg.register("bad", make_bundle("raon1", 0, &[1, 2, 3, 4], &[9, 9, 9, 9]))
            .expect("register");
        let err = reg
            .select(Some("bad"), &mut backend)
            .expect_err("must refuse mismatch");
        assert!(err.describe().contains("digest mismatch"));
        assert_eq!(backend.bytes, vec![42u8; 8]);
        assert_eq!(backend.invalidations, 0);
    }

    struct FailingWriteBackend {
        bytes: Vec<u8>,
        fail_on_write: usize,
        writes: usize,
        invalidations: usize,
    }

    impl CassetteBackend for FailingWriteBackend {
        fn read_slice(&mut self, entry: &CassetteEntry, out: &mut [u8]) -> Result<(), EngError> {
            let start = usize::try_from(entry.abs_offset).expect("offset");
            out.copy_from_slice(&self.bytes[start..start + entry.byte_len]);
            Ok(())
        }

        fn write_slice(&mut self, entry: &CassetteEntry, data: &[u8]) -> Result<(), EngError> {
            self.writes += 1;
            if self.writes == self.fail_on_write {
                return Err(bad("injected write failure"));
            }
            let start = usize::try_from(entry.abs_offset).expect("offset");
            self.bytes[start..start + entry.byte_len].copy_from_slice(data);
            Ok(())
        }

        fn invalidate_after_swap(&mut self) {
            self.invalidations += 1;
        }
    }

    fn make_two_slice_bundle(
        orig_a: &[u8],
        new_a: &[u8],
        orig_b: &[u8],
        new_b: &[u8],
    ) -> CassetteBundle {
        let mut payload = Vec::new();
        let oa = payload.len() as u64;
        payload.extend_from_slice(orig_a);
        let na = payload.len() as u64;
        payload.extend_from_slice(new_a);
        let ob = payload.len() as u64;
        payload.extend_from_slice(orig_b);
        let nb = payload.len() as u64;
        payload.extend_from_slice(new_b);
        let manifest = CassetteManifest {
            schema: CASSETTE_SCHEMA_VERSION,
            kind: "test_patch".to_owned(),
            arch: "raon1".to_owned(),
            source_file_size: 64,
            expert_count: 4,
            payload_file: "patch.bin".to_owned(),
            payload_bytes: payload.len() as u64,
            entries: vec![
                CassetteEntry {
                    layer: 1,
                    slot: 0,
                    tensor: "blk.1.exp_probs_b.bias".to_owned(),
                    tensor_type: "F32".to_owned(),
                    abs_offset: 0,
                    byte_len: orig_a.len(),
                    orig_sha256: sha256_hex(orig_a),
                    new_sha256: sha256_hex(new_a),
                    orig_payload_offset: oa,
                    new_payload_offset: na,
                },
                CassetteEntry {
                    layer: 2,
                    slot: 0,
                    tensor: "blk.2.exp_probs_b.bias".to_owned(),
                    tensor_type: "F32".to_owned(),
                    abs_offset: 4,
                    byte_len: orig_b.len(),
                    orig_sha256: sha256_hex(orig_b),
                    new_sha256: sha256_hex(new_b),
                    orig_payload_offset: ob,
                    new_payload_offset: nb,
                },
            ],
        };
        CassetteBundle::from_parts(manifest, payload).expect("valid two-slice bundle")
    }

    #[test]
    fn switch_preflight_mismatch_leaves_previous_cassette_intact() {
        let mut backend = MemBackend {
            bytes: vec![0, 1, 2, 3, 4, 5, 6, 7],
            invalidations: 0,
        };
        let mut reg = CassetteRegistry::new();
        reg.register(
            "good",
            make_bundle("raon1", 2, &[2, 3, 4, 5], &[9, 9, 9, 9]),
        )
        .expect("register good");
        reg.register(
            "bad",
            make_two_slice_bundle(&[0, 1, 2, 3], &[8, 8, 8, 8], &[9, 9, 9, 9], &[7, 7, 7, 7]),
        )
        .expect("register bad");
        assert_eq!(reg.select(Some("good"), &mut backend).expect("apply"), 1);
        assert_eq!(backend.bytes, vec![0, 1, 9, 9, 9, 9, 6, 7]);

        let err = reg
            .select(Some("bad"), &mut backend)
            .expect_err("must reject mismatch");
        assert!(err.describe().contains("digest mismatch"));
        assert_eq!(backend.bytes, vec![0, 1, 9, 9, 9, 9, 6, 7]);
        assert_eq!(reg.active_id(), Some("good"));
        assert_eq!(reg.generation(), 1);
        assert_eq!(backend.invalidations, 1);
    }

    #[test]
    fn mid_write_error_rolls_back_already_written_slices() {
        let base = vec![10, 11, 12, 13, 20, 21, 22, 23];
        let mut backend = FailingWriteBackend {
            bytes: base.clone(),
            fail_on_write: 2,
            writes: 0,
            invalidations: 0,
        };
        let mut reg = CassetteRegistry::new();
        reg.register(
            "two",
            make_two_slice_bundle(
                &[10, 11, 12, 13],
                &[90, 91, 92, 93],
                &[20, 21, 22, 23],
                &[80, 81, 82, 83],
            ),
        )
        .expect("register two");

        let err = reg
            .select(Some("two"), &mut backend)
            .expect_err("second write fails");
        assert!(err.describe().contains("injected write failure"));
        assert_eq!(backend.bytes, base);
        assert_eq!(reg.active_id(), None);
        assert_eq!(reg.generation(), 0);
        assert_eq!(reg.snapshot_bytes(), 0);
        assert_eq!(backend.invalidations, 0);
    }

    #[test]
    fn duplicate_tensor_slot_and_oob_slot_are_rejected() {
        let orig = [1u8, 2, 3, 4];
        let new = [9u8, 9, 9, 9];
        let mut payload = Vec::new();
        payload.extend_from_slice(&orig);
        let new_off = payload.len() as u64;
        payload.extend_from_slice(&new);
        let make_entry = |offset: u64, slot: usize| CassetteEntry {
            layer: 1,
            slot,
            tensor: "blk.1.exp_probs_b.bias".to_owned(),
            tensor_type: "F32".to_owned(),
            abs_offset: offset,
            byte_len: orig.len(),
            orig_sha256: sha256_hex(&orig),
            new_sha256: sha256_hex(&new),
            orig_payload_offset: 0,
            new_payload_offset: new_off,
        };
        let dup_manifest = CassetteManifest {
            schema: CASSETTE_SCHEMA_VERSION,
            kind: "test_patch".to_owned(),
            arch: "raon1".to_owned(),
            source_file_size: 64,
            expert_count: 4,
            payload_file: "patch.bin".to_owned(),
            payload_bytes: payload.len() as u64,
            entries: vec![make_entry(0, 0), make_entry(8, 0)],
        };
        let err = CassetteBundle::from_parts(dup_manifest, payload.clone())
            .expect_err("duplicate (tensor, slot) must be rejected");
        assert!(err.describe().contains("duplicate cassette entry"));

        let oob_manifest = CassetteManifest {
            schema: CASSETTE_SCHEMA_VERSION,
            kind: "test_patch".to_owned(),
            arch: "raon1".to_owned(),
            source_file_size: 64,
            expert_count: 2,
            payload_file: "patch.bin".to_owned(),
            payload_bytes: payload.len() as u64,
            entries: vec![make_entry(0, 2)],
        };
        let err = CassetteBundle::from_parts(oob_manifest, payload)
            .expect_err("slot >= expert_count must be rejected");
        assert!(err.describe().contains("out of bounds"));
    }

    #[test]
    fn revert_mid_write_failure_invalidates_and_bumps_generation() {
        let base = vec![10, 11, 12, 13, 20, 21, 22, 23];
        let mut backend = FailingWriteBackend {
            bytes: base,
            fail_on_write: 4,
            writes: 0,
            invalidations: 0,
        };
        let reg = Arc::new(Mutex::new(CassetteRegistry::new()));
        reg.lock()
            .expect("lock")
            .register(
                "two",
                make_two_slice_bundle(
                    &[10, 11, 12, 13],
                    &[90, 91, 92, 93],
                    &[20, 21, 22, 23],
                    &[80, 81, 82, 83],
                ),
            )
            .expect("register");

        let op_on = CassetteSelectOp {
            registry: Arc::clone(&reg),
            target_id: Some("two".to_owned()),
        };
        let on = op_on.execute_outcome(&mut backend);
        assert!(on.result.is_ok());
        assert!(on.invalidated);
        assert!(on.active_after);
        assert_eq!(on.generation_after, 1);

        // No-op re-select does not invalidate.
        let noop = op_on.execute_outcome(&mut backend);
        assert!(noop.result.is_ok());
        assert!(!noop.invalidated);
        assert!(noop.active_after);
        assert_eq!(noop.generation_after, 1);

        // Revert writes slice 1 (write #3) then fails on slice 2 (write #4).
        let op_off = CassetteSelectOp {
            registry: Arc::clone(&reg),
            target_id: None,
        };
        let off = op_off.execute_outcome(&mut backend);
        assert!(off.result.is_err());
        assert!(off.invalidated);
        assert_eq!(off.generation_after, 2);
        assert_eq!(backend.invalidations, 2);
    }

    #[test]
    fn failed_switch_with_failed_reapply_reports_invalidated_and_base_state() {
        let base = vec![0, 1, 2, 3, 4, 5, 6, 7];
        let backend = FailingWriteBackend {
            bytes: base,
            // Apply "good" (write 1), revert "good" (write 2), apply "two" slice 1 (write 3),
            // fail "two" slice 2 (write 4), rollback "two" slice 1 (write 5),
            // fail reapply "good" (write 6).
            fail_on_write: 4,
            writes: 0,
            invalidations: 0,
        };
        struct MultiFailBackend {
            inner: FailingWriteBackend,
            also_fail_on: usize,
        }
        impl CassetteBackend for MultiFailBackend {
            fn read_slice(
                &mut self,
                entry: &CassetteEntry,
                out: &mut [u8],
            ) -> Result<(), EngError> {
                self.inner.read_slice(entry, out)
            }
            fn write_slice(&mut self, entry: &CassetteEntry, data: &[u8]) -> Result<(), EngError> {
                if self.inner.writes + 1 == self.also_fail_on {
                    self.inner.writes += 1;
                    return Err(bad("reapply failed"));
                }
                self.inner.write_slice(entry, data)
            }
            fn invalidate_after_swap(&mut self) {
                self.inner.invalidate_after_swap();
            }
        }
        let mut multi = MultiFailBackend {
            inner: backend,
            also_fail_on: 6,
        };
        let reg = Arc::new(Mutex::new(CassetteRegistry::new()));
        {
            let mut r = reg.lock().expect("lock");
            r.register(
                "good",
                make_bundle("raon1", 0, &[0, 1, 2, 3], &[9, 9, 9, 9]),
            )
            .expect("register good");
            r.register(
                "two",
                make_two_slice_bundle(&[0, 1, 2, 3], &[8, 8, 8, 8], &[4, 5, 6, 7], &[7, 7, 7, 7]),
            )
            .expect("register two");
        }
        let first = CassetteSelectOp {
            registry: Arc::clone(&reg),
            target_id: Some("good".to_owned()),
        }
        .execute_outcome(&mut multi);
        assert!(first.result.is_ok());
        assert_eq!(first.generation_after, 1);

        let second = CassetteSelectOp {
            registry: Arc::clone(&reg),
            target_id: Some("two".to_owned()),
        }
        .execute_outcome(&mut multi);
        assert!(second.result.is_err());
        assert!(second.invalidated);
        assert!(!second.active_after);
        assert_eq!(second.generation_after, 2);
        assert_eq!(multi.inner.invalidations, 2);
    }

    #[test]
    fn partial_revert_failure_marks_dirty_and_reselect_repairs() {
        let base = vec![10, 11, 12, 13, 20, 21, 22, 23];
        let mut backend = FailingWriteBackend {
            bytes: base.clone(),
            fail_on_write: 4,
            writes: 0,
            invalidations: 0,
        };
        let mut reg = CassetteRegistry::new();
        reg.register(
            "two",
            make_two_slice_bundle(
                &[10, 11, 12, 13],
                &[90, 91, 92, 93],
                &[20, 21, 22, 23],
                &[80, 81, 82, 83],
            ),
        )
        .expect("register");

        assert_eq!(reg.select(Some("two"), &mut backend).expect("apply"), 1);
        assert!(!reg.is_dirty());
        assert_eq!(backend.bytes, vec![90, 91, 92, 93, 80, 81, 82, 83]);

        // Revert writes slice 0 (write 3) and fails on slice 1 (write 4).
        let err = reg
            .select(None, &mut backend)
            .expect_err("mid-revert failure");
        assert!(err.describe().contains("injected write failure"));
        assert!(reg.is_dirty());
        assert_eq!(reg.active_id(), Some("two"));
        assert_eq!(reg.generation(), 2);
        assert_eq!(backend.invalidations, 2);
        assert_eq!(backend.bytes, vec![10, 11, 12, 13, 80, 81, 82, 83]);

        // Re-selecting "two" while dirty must NOT silently no-op: it reverts and re-applies.
        assert_eq!(
            reg.select(Some("two"), &mut backend)
                .expect("repair re-select"),
            3
        );
        assert!(!reg.is_dirty());
        assert_eq!(reg.active_id(), Some("two"));
        assert_eq!(backend.invalidations, 3);
        assert_eq!(backend.bytes, vec![90, 91, 92, 93, 80, 81, 82, 83]);

        assert_eq!(reg.select(None, &mut backend).expect("clean revert"), 4);
        assert!(!reg.is_dirty());
        assert_eq!(reg.active_id(), None);
        assert_eq!(reg.snapshot_bytes(), 0);
        assert_eq!(backend.bytes, base);
    }

    #[test]
    fn failed_reapply_with_failed_undo_preserves_dirty_and_snapshots_until_revert() {
        let base = vec![0, 1, 2, 3, 4, 5, 6, 7];
        struct SetFailBackend {
            bytes: Vec<u8>,
            writes: usize,
            fail_writes: BTreeSet<usize>,
            invalidations: usize,
        }
        impl CassetteBackend for SetFailBackend {
            fn read_slice(
                &mut self,
                entry: &CassetteEntry,
                out: &mut [u8],
            ) -> Result<(), EngError> {
                let start = usize::try_from(entry.abs_offset).expect("offset fits");
                out.copy_from_slice(&self.bytes[start..start + entry.byte_len]);
                Ok(())
            }
            fn write_slice(&mut self, entry: &CassetteEntry, data: &[u8]) -> Result<(), EngError> {
                self.writes += 1;
                if self.fail_writes.contains(&self.writes) {
                    return Err(bad(format!("injected write failure #{}", self.writes)));
                }
                let start = usize::try_from(entry.abs_offset).expect("offset fits");
                self.bytes[start..start + entry.byte_len].copy_from_slice(data);
                Ok(())
            }
            fn invalidate_after_swap(&mut self) {
                self.invalidations += 1;
            }
        }

        let mut backend = SetFailBackend {
            bytes: base.clone(),
            writes: 0,
            // Apply good (1, 2), revert good (3, 4), apply two slice 0 (5), fail two slice 1 (6),
            // rollback two slice 0 (7), reapply good slice 0 (8), fail reapply good slice 1 (9),
            // fail undo of reapply slice 0 (10).
            fail_writes: BTreeSet::from([6, 9, 10]),
            invalidations: 0,
        };
        let reg = Arc::new(Mutex::new(CassetteRegistry::new()));
        {
            let mut r = reg.lock().expect("lock");
            r.register(
                "good",
                make_two_slice_bundle(&[0, 1, 2, 3], &[9, 9, 9, 9], &[4, 5, 6, 7], &[6, 6, 6, 6]),
            )
            .expect("register good");
            r.register(
                "two",
                make_two_slice_bundle(&[0, 1, 2, 3], &[8, 8, 8, 8], &[4, 5, 6, 7], &[7, 7, 7, 7]),
            )
            .expect("register two");
        }

        let first = CassetteSelectOp {
            registry: Arc::clone(&reg),
            target_id: Some("good".to_owned()),
        }
        .execute_outcome(&mut backend);
        assert!(first.result.is_ok());
        assert_eq!(first.generation_after, 1);

        let second = CassetteSelectOp {
            registry: Arc::clone(&reg),
            target_id: Some("two".to_owned()),
        }
        .execute_outcome(&mut backend);
        assert!(second.result.is_err());
        assert!(second.invalidated);
        assert!(second.active_after);
        assert_eq!(second.generation_after, 2);
        {
            let r = reg.lock().expect("lock");
            assert!(r.is_dirty());
            assert_eq!(r.active_id(), Some("good"));
            assert!(r.snapshot_bytes() > 0);
        }

        let revert = CassetteSelectOp {
            registry: Arc::clone(&reg),
            target_id: None,
        }
        .execute_outcome(&mut backend);
        assert!(revert.result.is_ok());
        assert!(revert.invalidated);
        assert!(!revert.active_after);
        assert_eq!(revert.generation_after, 3);
        assert_eq!(backend.bytes, base);
        let r = reg.lock().expect("lock");
        assert!(!r.is_dirty());
        assert_eq!(r.snapshot_bytes(), 0);
    }

    #[test]
    fn from_parts_rejects_zero_byte_len() {
        let empty_hash = sha256_hex(&[]);
        let manifest = CassetteManifest {
            schema: CASSETTE_SCHEMA_VERSION,
            kind: "test_patch".to_owned(),
            arch: "raon1".to_owned(),
            source_file_size: 64,
            expert_count: 2,
            payload_file: "patch.bin".to_owned(),
            payload_bytes: 0,
            entries: vec![CassetteEntry {
                layer: 0,
                slot: 0,
                tensor: "blk.0.exp_probs_b.bias".to_owned(),
                tensor_type: "F32".to_owned(),
                abs_offset: 0,
                byte_len: 0,
                orig_sha256: empty_hash.clone(),
                new_sha256: empty_hash,
                orig_payload_offset: 0,
                new_payload_offset: 0,
            }],
        };
        let err = CassetteBundle::from_parts(manifest, Vec::new())
            .expect_err("zero byte_len must be rejected");
        assert!(err.describe().contains("zero byte_len"));
    }

    #[test]
    fn disjoint_switch_with_failed_target_rollback_preserves_dirty_and_repairs() {
        let base = vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
        struct SetFailBackend {
            bytes: Vec<u8>,
            writes: usize,
            fail_writes: BTreeSet<usize>,
            invalidations: usize,
        }
        impl CassetteBackend for SetFailBackend {
            fn read_slice(
                &mut self,
                entry: &CassetteEntry,
                out: &mut [u8],
            ) -> Result<(), EngError> {
                let start = usize::try_from(entry.abs_offset).expect("offset fits");
                out.copy_from_slice(&self.bytes[start..start + entry.byte_len]);
                Ok(())
            }
            fn write_slice(&mut self, entry: &CassetteEntry, data: &[u8]) -> Result<(), EngError> {
                self.writes += 1;
                if self.fail_writes.contains(&self.writes) {
                    return Err(bad(format!("injected write failure #{}", self.writes)));
                }
                let start = usize::try_from(entry.abs_offset).expect("offset fits");
                self.bytes[start..start + entry.byte_len].copy_from_slice(data);
                Ok(())
            }
            fn invalidate_after_swap(&mut self) {
                self.invalidations += 1;
            }
        }

        let make_disjoint = |orig1: &[u8], new1: &[u8], orig2: &[u8], new2: &[u8]| {
            let mut payload = Vec::new();
            let o1 = payload.len() as u64;
            payload.extend_from_slice(orig1);
            let n1 = payload.len() as u64;
            payload.extend_from_slice(new1);
            let o2 = payload.len() as u64;
            payload.extend_from_slice(orig2);
            let n2 = payload.len() as u64;
            payload.extend_from_slice(new2);
            let manifest = CassetteManifest {
                schema: CASSETTE_SCHEMA_VERSION,
                kind: "test_patch".to_owned(),
                arch: "raon1".to_owned(),
                source_file_size: 128,
                expert_count: 4,
                payload_file: "patch.bin".to_owned(),
                payload_bytes: payload.len() as u64,
                entries: vec![
                    CassetteEntry {
                        layer: 1,
                        slot: 0,
                        tensor: "blk.1.ffn_gate_exps.weight".to_owned(),
                        tensor_type: "F32".to_owned(),
                        abs_offset: 4,
                        byte_len: orig1.len(),
                        orig_sha256: sha256_hex(orig1),
                        new_sha256: sha256_hex(new1),
                        orig_payload_offset: o1,
                        new_payload_offset: n1,
                    },
                    CassetteEntry {
                        layer: 1,
                        slot: 1,
                        tensor: "blk.1.ffn_gate_exps.weight".to_owned(),
                        tensor_type: "F32".to_owned(),
                        abs_offset: 8,
                        byte_len: orig2.len(),
                        orig_sha256: sha256_hex(orig2),
                        new_sha256: sha256_hex(new2),
                        orig_payload_offset: o2,
                        new_payload_offset: n2,
                    },
                ],
            };
            CassetteBundle::from_parts(manifest, payload).expect("valid disjoint bundle")
        };

        let mut backend = SetFailBackend {
            bytes: base.clone(),
            writes: 0,
            // Apply good (1), revert good (2), write other slice 0 (3),
            // fail other slice 1 (4), fail rollback of other slice 0 (5).
            fail_writes: BTreeSet::from([4, 5]),
            invalidations: 0,
        };
        let reg = Arc::new(Mutex::new(CassetteRegistry::new()));
        {
            let mut r = reg.lock().expect("lock");
            r.register(
                "good",
                make_bundle("raon1", 0, &[0, 1, 2, 3], &[9, 9, 9, 9]),
            )
            .expect("register good");
            r.register(
                "other",
                make_disjoint(&[4, 5, 6, 7], &[7, 7, 7, 7], &[8, 9, 10, 11], &[6, 6, 6, 6]),
            )
            .expect("register other");
        }

        let first = CassetteSelectOp {
            registry: Arc::clone(&reg),
            target_id: Some("good".to_owned()),
        }
        .execute_outcome(&mut backend);
        assert!(first.result.is_ok());
        assert_eq!(first.generation_after, 1);

        let second = CassetteSelectOp {
            registry: Arc::clone(&reg),
            target_id: Some("other".to_owned()),
        }
        .execute_outcome(&mut backend);
        assert!(second.result.is_err());
        assert!(second.invalidated);
        assert!(second.active_after);
        assert_eq!(second.generation_after, 2);
        assert_eq!(backend.bytes, vec![0, 1, 2, 3, 7, 7, 7, 7, 8, 9, 10, 11]);
        {
            let r = reg.lock().expect("lock");
            assert!(r.is_dirty());
            assert_eq!(r.active_id(), None);
            assert_eq!(r.snapshot_bytes(), 8);
        }

        let repair = CassetteSelectOp {
            registry: Arc::clone(&reg),
            target_id: None,
        }
        .execute_outcome(&mut backend);
        assert!(repair.result.is_ok());
        assert!(repair.invalidated);
        assert!(!repair.active_after);
        assert_eq!(repair.generation_after, 3);
        assert_eq!(backend.bytes, base);
        let r = reg.lock().expect("lock");
        assert!(!r.is_dirty());
        assert_eq!(r.snapshot_bytes(), 0);
    }

    #[test]
    fn load_rejects_directory_and_oversized_manifest() {
        let dir = tempfile::tempdir().expect("create temp dir");

        let dir_err = CassetteBundle::load(dir.path()).expect_err("directory must be rejected");
        assert!(dir_err.describe().contains("not a regular file"));

        let big_path = dir.path().join("oversized.json");
        let file = fs::File::create(&big_path).expect("create oversized file");
        file.set_len(MAX_MANIFEST_BYTES + 1)
            .expect("set oversized len");
        drop(file);

        let size_err =
            CassetteBundle::load(&big_path).expect_err("oversized manifest must be rejected");
        assert!(size_err.describe().contains("exceeds maximum allowed size"));
    }

    #[test]
    fn registry_byte_cap_tracks_total_allows_overwrite_and_preserves_state() {
        let mut reg = CassetteRegistry::with_max_total_bytes(16);
        let b1 = make_bundle("raon1", 0, &[1, 2, 3, 4], &[5, 6, 7, 8]); // 8 payload bytes
        let b2 = make_bundle("raon1", 0, &[1, 2, 3, 4], &[9, 9, 9, 9]); // 8 payload bytes
        let b3 = make_bundle("raon1", 0, &[1, 2, 3, 4], &[7, 7, 7, 7]); // 8 payload bytes

        assert!(!reg.register("a", b1).expect("first fits"));
        assert_eq!(reg.total_payload_bytes(), 8);
        assert!(!reg.register("b", b2.clone()).expect("second fits exactly"));
        assert_eq!(reg.total_payload_bytes(), 16);

        let err = reg
            .register("c", b3.clone())
            .expect_err("third exceeds cumulative cap");
        assert!(err.describe().contains("registry byte cap"));
        assert_eq!(reg.total_payload_bytes(), 16);
        assert_eq!(reg.list().len(), 2);

        // Overwriting an existing inactive entry frees its old payload size before checking cap.
        assert!(reg.register("b", b3).expect("overwrite within cap"));
        assert_eq!(reg.total_payload_bytes(), 16);
    }

    #[test]
    fn from_parts_rejects_inconsistent_tensor_type_and_byte_len() {
        let build = |ty2: &str, orig2: &[u8], new2: &[u8]| {
            let orig1 = [1u8, 2, 3, 4];
            let new1 = [9u8, 9, 9, 9];
            let mut payload = Vec::new();
            let o1 = payload.len() as u64;
            payload.extend_from_slice(&orig1);
            let n1 = payload.len() as u64;
            payload.extend_from_slice(&new1);
            let o2 = payload.len() as u64;
            payload.extend_from_slice(orig2);
            let n2 = payload.len() as u64;
            payload.extend_from_slice(new2);
            let manifest = CassetteManifest {
                schema: CASSETTE_SCHEMA_VERSION,
                kind: "test_patch".to_owned(),
                arch: "raon1".to_owned(),
                source_file_size: 64,
                expert_count: 4,
                payload_file: "patch.bin".to_owned(),
                payload_bytes: payload.len() as u64,
                entries: vec![
                    CassetteEntry {
                        layer: 1,
                        slot: 0,
                        tensor: "blk.1.ffn_gate_exps.weight".to_owned(),
                        tensor_type: "F32".to_owned(),
                        abs_offset: 0,
                        byte_len: orig1.len(),
                        orig_sha256: sha256_hex(&orig1),
                        new_sha256: sha256_hex(&new1),
                        orig_payload_offset: o1,
                        new_payload_offset: n1,
                    },
                    CassetteEntry {
                        layer: 1,
                        slot: 1,
                        tensor: "blk.1.ffn_gate_exps.weight".to_owned(),
                        tensor_type: ty2.to_owned(),
                        abs_offset: 16,
                        byte_len: orig2.len(),
                        orig_sha256: sha256_hex(orig2),
                        new_sha256: sha256_hex(new2),
                        orig_payload_offset: o2,
                        new_payload_offset: n2,
                    },
                ],
            };
            CassetteBundle::from_parts(manifest, payload)
        };
        assert!(
            build("F16", &[1, 2, 3, 4], &[8, 8, 8, 8])
                .expect_err("type mismatch")
                .describe()
                .contains("inconsistent cassette metadata")
        );
        assert!(
            build("F32", &[1, 2], &[8, 8])
                .expect_err("byte_len mismatch")
                .describe()
                .contains("inconsistent cassette metadata")
        );
    }

    #[test]
    fn target_metadata_and_weight_checks_reject_before_mutation() {
        struct MetaBackend {
            inner: MemBackend,
            target: CassetteTargetMetadata,
        }
        impl CassetteBackend for MetaBackend {
            fn validate_manifest(&self, manifest: &CassetteManifest) -> Result<(), EngError> {
                validate_manifest_against_target(manifest, &self.target)
            }
            fn read_slice(
                &mut self,
                entry: &CassetteEntry,
                out: &mut [u8],
            ) -> Result<(), EngError> {
                self.inner.read_slice(entry, out)
            }
            fn write_slice(&mut self, entry: &CassetteEntry, data: &[u8]) -> Result<(), EngError> {
                self.inner.write_slice(entry, data)
            }
            fn invalidate_after_swap(&mut self) {
                self.inner.invalidate_after_swap();
            }
        }

        let base = vec![0u8, 1, 2, 3, 4, 5, 6, 7];
        let mut reg = CassetteRegistry::new();
        let good = make_bundle("raon1", 2, &[2, 3, 4, 5], &[9, 9, 9, 9]);
        let wrong_arch = make_bundle("other_arch", 2, &[2, 3, 4, 5], &[8, 8, 8, 8]);
        let entry = good.manifest.entries[0].clone();
        reg.register("good", good).expect("register good");
        reg.register("wrong", wrong_arch).expect("register wrong");

        let mut backend = MetaBackend {
            inner: MemBackend {
                bytes: base.clone(),
                invalidations: 0,
            },
            target: CassetteTargetMetadata {
                arch: Some("raon1".to_owned()),
                expert_count: Some(4),
                source_file_size: Some(64),
            },
        };
        assert_eq!(reg.select(Some("good"), &mut backend).expect("apply"), 1);
        let err = reg
            .select(Some("wrong"), &mut backend)
            .expect_err("arch mismatch");
        assert!(err.describe().contains("arch mismatch"));
        // Active cassette stays untouched with zero extra invalidation.
        assert_eq!(reg.active_id(), Some("good"));
        assert_eq!(reg.generation(), 1);
        assert_eq!(backend.inner.invalidations, 1);
        assert_eq!(backend.inner.bytes, vec![0, 1, 9, 9, 9, 9, 6, 7]);

        assert!(validate_weight_entry(&entry, "F32", 16, Some(4)).is_ok());
        assert!(
            validate_weight_entry(&entry, "Q4_K", 16, Some(4))
                .expect_err("dtype mismatch")
                .describe()
                .contains("dtype mismatch")
        );
        assert!(
            validate_weight_entry(&entry, "F32", 12, Some(4))
                .expect_err("size mismatch")
                .describe()
                .contains("size mismatch")
        );
        assert!(
            validate_manifest_against_target(
                &make_bundle("raon1", 0, &[1, 2, 3, 4], &[9, 9, 9, 9]).manifest,
                &CassetteTargetMetadata {
                    arch: None,
                    expert_count: Some(8),
                    source_file_size: None,
                },
            )
            .expect_err("expert mismatch")
            .describe()
            .contains("expert_count mismatch")
        );
        assert!(
            validate_manifest_against_target(
                &make_bundle("raon1", 0, &[1, 2, 3, 4], &[9, 9, 9, 9]).manifest,
                &CassetteTargetMetadata {
                    arch: None,
                    expert_count: None,
                    source_file_size: Some(128),
                },
            )
            .expect_err("file size mismatch")
            .describe()
            .contains("source_file_size mismatch")
        );
    }

    #[test]
    fn load_within_root_enforces_symlinks_traversal_and_remaining_cap() {
        let root = tempfile::tempdir().expect("root");
        let outside = tempfile::tempdir().expect("outside");
        let payload_bytes = vec![1u8; 8];
        let manifest_path = root.path().join("m.json");
        let bin_path = root.path().join("m.bin");
        fs::write(&bin_path, &payload_bytes).expect("write bin");
        let manifest = serde_json::json!({
            "schema": CASSETTE_SCHEMA_VERSION,
            "kind": "test_patch",
            "arch": "raon1",
            "source_file_size": 64,
            "expert_count": 4,
            "payload_file": "m.bin",
            "payload_bytes": 8,
            "entries": []
        });
        fs::write(&manifest_path, serde_json::to_vec(&manifest).expect("json"))
            .expect("write manifest");

        // Remaining budget below payload_bytes fails before reading payload.
        let cap_err =
            CassetteBundle::load_within_root_with_limit(Path::new("m.json"), root.path(), 4)
                .expect_err("remaining cap must reject");
        assert!(cap_err.describe().contains("registry byte cap"));

        // Absolute path with ParentDir fails lexically.
        let abs_dotdot = root.path().join("a/../m.json");
        let dd_err = CassetteBundle::load_within_root_with_limit(
            &abs_dotdot,
            root.path(),
            MAX_PAYLOAD_BYTES,
        )
        .expect_err("abs parent dir must reject");
        assert!(
            dd_err
                .describe()
                .contains("inside the configured cassette directory")
        );

        #[cfg(unix)]
        {
            // External symlink pointing inside root must not pass lexical prefix check.
            let ext_link = outside.path().join("ext_to_root");
            std::os::unix::fs::symlink(root.path(), &ext_link).expect("ext symlink");
            let ext_err = CassetteBundle::load_within_root_with_limit(
                &ext_link.join("m.json"),
                root.path(),
                MAX_PAYLOAD_BYTES,
            )
            .expect_err("external symlink into root must reject");
            assert!(
                ext_err
                    .describe()
                    .contains("inside the configured cassette directory")
            );

            // Symlinked root itself must be rejected.
            let root_link = outside.path().join("root_link");
            std::os::unix::fs::symlink(root.path(), &root_link).expect("root symlink");
            let r_err = CassetteBundle::load_within_root_with_limit(
                Path::new("m.json"),
                &root_link,
                MAX_PAYLOAD_BYTES,
            )
            .expect_err("symlink root must reject");
            assert!(r_err.describe().contains("symlinks are not allowed"));

            // Hard-linked payload file must be rejected.
            let hl_path = root.path().join("hl.bin");
            fs::hard_link(&bin_path, &hl_path).expect("hard link");
            let hl_err = CassetteBundle::load_within_root_with_limit(
                Path::new("m.json"),
                root.path(),
                MAX_PAYLOAD_BYTES,
            )
            .expect_err("hard link payload must reject");
            assert!(hl_err.describe().contains("hard links are not allowed"));
            fs::remove_file(&hl_path).expect("cleanup hl");
        }
    }
}
