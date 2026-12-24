//! Resolved checkpoint file accounting and host-portable device tensor sizing.
//!
//! Pre-spawn memory admission derives its storage inputs directly from the exact files resolved by
//! each model loader. Every file reference must resolve to a local regular file and follow symbolic
//! links cleanly. The admission must also deduplicate repeated paths, hard links, and symlinks by
//! physical Unix `(dev, ino)` identity, so the admission charges each physical shard once. Indexed
//! safetensors checkpoints verify bounded index JSON and per-shard header extents without reading
//! tensor payloads.

use std::{
    collections::{BTreeMap, BTreeSet},
    fs::{self, File},
    io::Read,
    path::{Path, PathBuf},
};

use crate::{
    EngError,
    storage_guard::LocalGuard,
    weights::{
        GgufLimits, GgufType, GgufWeights, SMALL_VECTOR_BYTES, indexed::parse_weight_map, q8_0_len,
        shard::read_stored_header,
    },
};

/// Upper bound on `model.safetensors.index.json` bytes read during metadata validation.
const INDEX_LIMIT: u64 = 64 * 1024 * 1024;
/// Upper bound on one safetensors shard header during metadata validation.
const SHARD_HEADER_LIMIT: u64 = 64 * 1024 * 1024;
/// Upper bound on tensor row width matching native CUDA matmul kernels.
const MAX_NATIVE_COLS: u64 = 32_768;

/// Verified, deduplicated physical checkpoint files resolved for one model load.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ResolvedFileSet {
    pub(crate) unique_files: Vec<PathBuf>,
    pub(crate) unique_bytes: u64,
    pub(crate) deduplicated_links: usize,
}

/// Metadata summary of an indexed `.safetensors` checkpoint (`model.safetensors.index.json`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct IndexedSafetensorsPlan {
    pub(crate) files: ResolvedFileSet,
    pub(crate) indexed_tensors: usize,
    pub(crate) payload_bytes: u64,
    pub(crate) largest_tensor_bytes: u64,
    #[allow(
        dead_code,
        reason = "diagnostic extent exposed alongside largest_tensor_bytes"
    )]
    pub(crate) largest_shard_bytes: u64,
}

#[cfg(unix)]
fn file_identity(meta: &fs::Metadata, canonical: &Path) -> (u64, u64, PathBuf) {
    use std::os::unix::fs::MetadataExt;
    (meta.dev(), meta.ino(), canonical.to_path_buf())
}

#[cfg(not(unix))]
fn file_identity(meta: &fs::Metadata, canonical: &Path) -> (u64, u64, PathBuf) {
    let _ = meta;
    (0, 0, canonical.to_path_buf())
}

/// Resolves every referenced loader path to a verified local file and deduplicates
/// repeated references, hard links, and symbolic links to the same physical inode.
pub(crate) fn resolve_referenced_files(paths: &[PathBuf]) -> Result<ResolvedFileSet, EngError> {
    if paths.is_empty() {
        return Err(EngError::Checkpoint(
            "checkpoint admission requires at least one resolved weight file".into(),
        ));
    }
    let guard = LocalGuard::new()?;
    let mut unique_files = Vec::new();
    let mut unique_bytes = 0u64;
    let mut deduplicated_links = 0usize;
    #[cfg(unix)]
    let mut seen_ids: BTreeSet<(u64, u64)> = BTreeSet::new();
    #[cfg(not(unix))]
    let mut seen_ids: BTreeSet<PathBuf> = BTreeSet::new();

    for raw_path in paths {
        if raw_path.as_os_str().is_empty() {
            return Err(EngError::Checkpoint(
                "checkpoint weight file path must be non-empty".into(),
            ));
        }
        guard.check(raw_path, "model weights")?;
        let meta = fs::metadata(raw_path).map_err(|error| {
            EngError::Checkpoint(format!(
                "checkpoint weight file {} is inaccessible: {error}",
                raw_path.display()
            ))
        })?;
        if !meta.is_file() {
            return Err(EngError::Checkpoint(format!(
                "checkpoint weight path {} must resolve to a regular file",
                raw_path.display()
            )));
        }
        let canonical = fs::canonicalize(raw_path).unwrap_or_else(|_| raw_path.clone());
        let (dev, ino, canon_key) = file_identity(&meta, &canonical);
        #[cfg(unix)]
        let inserted = seen_ids.insert((dev, ino));
        #[cfg(not(unix))]
        let inserted = seen_ids.insert(canon_key);
        #[cfg(unix)]
        let _ = canon_key;
        #[cfg(not(unix))]
        let _ = (dev, ino);

        if inserted {
            unique_bytes = unique_bytes.checked_add(meta.len()).ok_or_else(|| {
                EngError::MemoryPlan("checkpoint weight byte total overflows u64".into())
            })?;
            unique_files.push(canonical);
        } else {
            deduplicated_links += 1;
        }
    }

    Ok(ResolvedFileSet {
        unique_files,
        unique_bytes,
        deduplicated_links,
    })
}

/// Verifies and summarizes an indexed `.safetensors` directory from its
/// `model.safetensors.index.json` weight map and individual shard headers without reading
/// tensor payloads.
pub(crate) fn resolve_indexed_safetensors(dir: &Path) -> Result<IndexedSafetensorsPlan, EngError> {
    let guard = LocalGuard::new()?;
    guard.check(dir, "model weights")?;
    let index_path = dir.join("model.safetensors.index.json");
    guard.check(&index_path, "model weights")?;

    let index_file = File::open(&index_path).map_err(|error| {
        EngError::Checkpoint(format!(
            "cannot open checkpoint index {}: {error}",
            index_path.display()
        ))
    })?;
    let mut index_bytes = Vec::new();
    index_file
        .take(INDEX_LIMIT + 1)
        .read_to_end(&mut index_bytes)
        .map_err(|error| {
            EngError::Checkpoint(format!(
                "cannot read checkpoint index {}: {error}",
                index_path.display()
            ))
        })?;
    if index_bytes.len() as u64 > INDEX_LIMIT {
        return Err(EngError::MemoryPlan(format!(
            "checkpoint index {} exceeds {INDEX_LIMIT} bytes",
            index_path.display()
        )));
    }

    let weight_map = parse_weight_map(&index_bytes)?;
    let unique_shard_names: BTreeSet<String> = weight_map.values().cloned().collect();
    let mut shard_tensors: BTreeMap<String, BTreeMap<String, u64>> = BTreeMap::new();
    let mut shard_paths = Vec::with_capacity(unique_shard_names.len());
    let mut largest_shard_bytes = 0u64;

    for shard_name in &unique_shard_names {
        let shard_path = dir.join(shard_name);
        guard.check(&shard_path, "model weights")?;
        let mut file = File::open(&shard_path).map_err(|error| {
            EngError::Checkpoint(format!(
                "cannot open indexed shard {}: {error}",
                shard_path.display()
            ))
        })?;
        let meta = file.metadata().map_err(|error| {
            EngError::Checkpoint(format!(
                "cannot stat indexed shard {}: {error}",
                shard_path.display()
            ))
        })?;
        if !meta.is_file() {
            return Err(EngError::Checkpoint(format!(
                "indexed shard {} must be a regular file",
                shard_path.display()
            )));
        }
        let shard_len = meta.len();
        largest_shard_bytes = largest_shard_bytes.max(shard_len);
        let (_, entries) = read_stored_header(&mut file, shard_len, SHARD_HEADER_LIMIT)?;
        let mut map = BTreeMap::new();
        for (tensor_name, info) in entries {
            let span = (info.data_offsets.1 as u64)
                .checked_sub(info.data_offsets.0 as u64)
                .ok_or_else(|| {
                    EngError::Checkpoint(format!(
                        "shard {shard_name} tensor {tensor_name} has inverted data offsets"
                    ))
                })?;
            map.insert(tensor_name, span);
        }
        shard_tensors.insert(shard_name.clone(), map);
        shard_paths.push(shard_path);
    }

    let mut payload_bytes = 0u64;
    let mut largest_tensor_bytes = 0u64;
    for (tensor_name, shard_name) in &weight_map {
        let span = shard_tensors
            .get(shard_name)
            .and_then(|tensors| tensors.get(tensor_name))
            .copied()
            .ok_or_else(|| {
                EngError::Checkpoint(format!(
                    "indexed tensor {tensor_name:?} is missing from declared shard {shard_name:?}"
                ))
            })?;
        payload_bytes = payload_bytes.checked_add(span).ok_or_else(|| {
            EngError::MemoryPlan("indexed checkpoint payload total overflows u64".into())
        })?;
        largest_tensor_bytes = largest_tensor_bytes.max(span);
    }

    let files = resolve_referenced_files(&shard_paths)?;
    Ok(IndexedSafetensorsPlan {
        files,
        indexed_tensors: weight_map.len(),
        payload_bytes,
        largest_tensor_bytes,
        largest_shard_bytes,
    })
}

/// Verifies and opens a single GGUF file or complete split GGUF set, returning the verified
/// [`GgufWeights`] reader alongside its deduplicated physical shard files.
pub(crate) fn resolve_single_or_split_gguf(
    path: &Path,
    limits: GgufLimits,
) -> Result<(GgufWeights, ResolvedFileSet), EngError> {
    resolve_gguf_with_check(path, limits, false)
}

/// Verifies and opens a single GGUF file or complete split GGUF set using
/// [`GgufWeights::open_any_type`] (matching Flint/SenseNova loaders). The call returns the reader
/// and its deduplicated physical shard files.
pub(crate) fn resolve_single_or_split_gguf_any_type(
    path: &Path,
    limits: GgufLimits,
) -> Result<(GgufWeights, ResolvedFileSet), EngError> {
    resolve_gguf_with_check(path, limits, true)
}

fn resolve_gguf_with_check(
    path: &Path,
    limits: GgufLimits,
    any_type: bool,
) -> Result<(GgufWeights, ResolvedFileSet), EngError> {
    LocalGuard::new()?.check(path, "model weights")?;
    let weights = if any_type {
        GgufWeights::open_any_type(path, limits, None)?
    } else {
        GgufWeights::open(path, limits, None)?
    };
    let files = resolve_referenced_files(weights.paths())?;
    Ok((weights, files))
}

/// Host-portable device byte size of one tensor in native GGUF storage layout.
///
/// Mirrors `kernels::cuda::plan::native_device_bytes`: plain F32 stays 4 bytes/elem, and small 1D
/// F16/BF16 vectors (< `SMALL_VECTOR_BYTES`) widen to F32. Larger half tensors keep 2 bytes/elem,
/// and quantized types keep their packed native block layout.
pub(crate) fn gguf_tensor_native_bytes(
    name: &str,
    ty: GgufType,
    dims: &[u64],
) -> Result<u64, EngError> {
    let overflow = || EngError::MemoryPlan(format!("tensor {name}: device size overflows u64"));
    let (&cols, rest) = dims
        .split_first()
        .ok_or_else(|| EngError::Checkpoint(format!("tensor {name} has no dimensions")))?;
    let rows = rest
        .iter()
        .try_fold(1u64, |rows, &dim| rows.checked_mul(dim))
        .ok_or_else(overflow)?;
    let elements = rows.checked_mul(cols).ok_or_else(overflow)?;
    match ty {
        GgufType::F32 => return elements.checked_mul(4).ok_or_else(overflow),
        GgufType::F16 | GgufType::Bf16
            if dims.len() == 1 && elements.saturating_mul(2) < SMALL_VECTOR_BYTES =>
        {
            return elements.checked_mul(4).ok_or_else(overflow);
        }
        GgufType::F16 | GgufType::Bf16 => return elements.checked_mul(2).ok_or_else(overflow),
        _ => {}
    }
    if !ty.has_native_kernel() {
        return Err(EngError::Checkpoint(format!(
            "tensor {name} has type {ty:?}, which the CUDA native weights do not take"
        )));
    }
    let block_size = ty.block_elems();
    let block_bytes = ty.block_bytes();
    if rows == 0 || cols == 0 || !cols.is_multiple_of(block_size) || cols > MAX_NATIVE_COLS {
        return Err(EngError::Checkpoint(format!(
            "tensor {name} ({ty:?}) has {rows} rows of {cols}; the native layout needs positive rows \
             and row length divisible by {block_size} up to {MAX_NATIVE_COLS}"
        )));
    }
    rows.checked_mul(cols / block_size)
        .and_then(|blocks| blocks.checked_mul(block_bytes))
        .ok_or_else(overflow)
}

/// Host-portable device byte size of a plain-float matrix promoted to `Q8_0` blocks at load.
pub(crate) fn gguf_q8_0_encoded_bytes(name: &str, dims: &[u64]) -> Result<u64, EngError> {
    let overflow = || EngError::MemoryPlan(format!("tensor {name}: device size overflows u64"));
    let (&cols, rest) = dims
        .split_first()
        .ok_or_else(|| EngError::Checkpoint(format!("tensor {name} has no dimensions")))?;
    if cols == 0 || !cols.is_multiple_of(32) {
        return Err(EngError::Checkpoint(format!(
            "tensor {name} has rows of {cols} values; Q8_0 encoding requires multiples of 32"
        )));
    }
    let rows = rest
        .iter()
        .try_fold(1u64, |rows, &dim| rows.checked_mul(dim))
        .ok_or_else(overflow)?;
    let elements = rows.checked_mul(cols).ok_or_else(overflow)?;
    let elements_usize = usize::try_from(elements).map_err(|_| overflow())?;
    Ok(q8_0_len(elements_usize) as u64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn deduplicates_hard_links_symlinks_and_rejects_broken_links() {
        let dir = tempfile::tempdir().unwrap();
        let shard = dir.path().join("model-00001-of-00001.safetensors");
        let hard = dir.path().join("shard-hardlink.safetensors");
        let sym = dir.path().join("shard-symlink.safetensors");
        let broken = dir.path().join("shard-broken.safetensors");

        std::fs::write(&shard, vec![7u8; 4096]).unwrap();
        std::fs::hard_link(&shard, &hard).unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink(&shard, &sym).unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink(dir.path().join("missing-target.safetensors"), &broken).unwrap();

        let paths = vec![shard.clone(), hard, sym.clone(), shard.clone()];
        let resolved = resolve_referenced_files(&paths).expect("valid links resolve");
        assert_eq!(resolved.unique_files.len(), 1);
        assert_eq!(resolved.unique_bytes, 4096);
        assert_eq!(resolved.deduplicated_links, 3);

        #[cfg(unix)]
        {
            let err = resolve_referenced_files(&[broken]).expect_err("broken symlink fails");
            assert!(matches!(err, EngError::Checkpoint(_)), "{err:?}");
        }
    }

    #[test]
    fn indexed_safetensors_ignores_unrelated_files_and_validates_headers() {
        let dir = tempfile::tempdir().unwrap();
        let mut st_bytes = Vec::new();
        let header = br#"{"w":{"dtype":"F32","shape":[2,2],"data_offsets":[0,16]},"w2":{"dtype":"F32","shape":[2,2],"data_offsets":[16,32]}}"#;
        st_bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
        st_bytes.extend_from_slice(header);
        st_bytes.extend_from_slice(&[0u8; 32]);

        let shard = dir.path().join("shard-a.safetensors");
        let link = dir.path().join("shard-a-link.safetensors");
        std::fs::write(&shard, &st_bytes).unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink(&shard, &link).unwrap();

        // Unrelated files in the directory stay excluded from the indexed checkpoint accounting.
        std::fs::write(dir.path().join("extra.safetensors"), vec![9u8; 1024 * 1024]).unwrap();
        std::fs::write(dir.path().join("stale.gguf"), vec![1u8; 2 * 1024 * 1024]).unwrap();
        std::fs::write(
            dir.path().join("model.safetensors.index.json"),
            br#"{"weight_map":{"w":"shard-a.safetensors","w2":"shard-a.safetensors"}}"#,
        )
        .unwrap();

        let plan = resolve_indexed_safetensors(dir.path()).expect("valid indexed checkpoint");
        assert_eq!(plan.files.unique_bytes, st_bytes.len() as u64);
        assert_eq!(plan.indexed_tensors, 2);
        assert_eq!(plan.payload_bytes, 32);

        // Symlinked duplicate shard reference deduplicates by inode cleanly.
        #[cfg(unix)]
        {
            std::fs::write(
                dir.path().join("model.safetensors.index.json"),
                br#"{"weight_map":{"w":"shard-a-link.safetensors","w2":"shard-a.safetensors"}}"#,
            )
            .unwrap();
            let linked_plan =
                resolve_indexed_safetensors(dir.path()).expect("symlinked duplicate resolves");
            assert_eq!(linked_plan.files.unique_bytes, st_bytes.len() as u64);
            assert_eq!(linked_plan.files.deduplicated_links, 1);
        }

        // Missing shard fails closed.
        std::fs::write(
            dir.path().join("model.safetensors.index.json"),
            br#"{"weight_map":{"w":"missing.safetensors"}}"#,
        )
        .unwrap();
        assert!(resolve_indexed_safetensors(dir.path()).is_err());

        // Path traversal fails closed.
        std::fs::write(
            dir.path().join("model.safetensors.index.json"),
            br#"{"weight_map":{"w":"../outside.safetensors"}}"#,
        )
        .unwrap();
        assert!(resolve_indexed_safetensors(dir.path()).is_err());

        // Unreferenced tensor missing from declared shard fails closed.
        let mut bad_idx = File::create(dir.path().join("model.safetensors.index.json")).unwrap();
        bad_idx
            .write_all(br#"{"weight_map":{"missing_tensor":"shard-a.safetensors"}}"#)
            .unwrap();
        assert!(resolve_indexed_safetensors(dir.path()).is_err());
    }

    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    #[test]
    fn host_native_device_bytes_match_cuda_plan_exact() {
        for ty in GgufType::native_types() {
            let cols = ty.block_elems().max(256);
            let dims = [cols, 8];
            let host = gguf_tensor_native_bytes("test.w", ty, &dims).unwrap();
            let cuda =
                crate::kernels::cuda::plan::native_device_bytes("test.w", ty, &dims).unwrap();
            assert_eq!(host, cuda, "mismatch for {ty:?}");
        }
        for dims in [&[128u64][..], &[128u64, 64][..]] {
            assert_eq!(
                gguf_tensor_native_bytes("f16", GgufType::F16, dims).unwrap(),
                crate::kernels::cuda::plan::native_device_bytes("f16", GgufType::F16, dims)
                    .unwrap()
            );
        }
        assert_eq!(
            gguf_q8_0_encoded_bytes("dense", &[256, 32]).unwrap(),
            crate::kernels::cuda::plan::q8_0_encoded_bytes("dense", &[256, 32]).unwrap()
        );
    }
}
