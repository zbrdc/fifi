//! The identity digest of a GGUF checkpoint, for the on-disk prefix cache.
//!
//! A cache entry holds the model's state after a prompt, so only checkpoints that hold the same
//! weights may share a cache namespace. Hashing the whole file at every start costs tens of seconds
//! on a large checkpoint. Thus the digest covers the header, a sample of every tensor's bytes, the
//! file length and its modification time. The header names every tensor with its type, shape
//! and offset. The digest also covers a full-file SHA-256 that the operator pinned. A fine-tune
//! or merge changes values throughout a tensor. Thus the samples of every tensor tell it from its
//! base. A change confined to bytes the samples skip is not seen.

use super::GgufHeader;
use crate::digest::FastSha256;
use std::{io, os::unix::fs::FileExt, path::Path, time::UNIX_EPOCH};

/// Bytes read from the start, the middle and the end of every tensor. A tensor of at most three
/// samples is read whole.
pub const TENSOR_SAMPLE: u64 = 4096;

/// The identity digest of the checkpoint at `file`, whose header is `header`. `pinned_sha256` is
/// the operator's configured full-file digest (the open has already checked it against the file).
/// A multi-shard header (`shard() > 0`) uses the split shard file name for `file`. This function
/// opens all sibling shards in that directory and calls `digest_from_files` under
/// `fifi-gguf-split-identity-v1\0`.
pub fn gguf_identity_digest(
    header: &GgufHeader,
    file: &Path,
    pinned_sha256: Option<&str>,
) -> Result<[u8; 32], io::Error> {
    let files = open_shard_files(header, file)?;
    digest_from_files(header, &files, pinned_sha256)
}

fn open_shard_files(header: &GgufHeader, file: &Path) -> io::Result<Vec<std::fs::File>> {
    let max_shard = header
        .tensors()
        .iter()
        .map(|t| t.shard())
        .max()
        .unwrap_or(0);
    if max_shard == 0 {
        return Ok(vec![std::fs::File::open(file)?]);
    }
    let shard_name = super::gguf_split::shard_name_of(file).ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "multi-shard header references shard {} but {} is not a split shard file name",
                max_shard + 1,
                file.display()
            ),
        )
    })?;
    if let Some(split) = header.split()
        && split.count != u64::from(shard_name.count)
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "split header count {} disagrees with file name shard count {}",
                split.count, shard_name.count
            ),
        ));
    }
    let count = shard_name.count as usize;
    if max_shard >= count {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "multi-shard header references shard {} out of {count}",
                max_shard + 1
            ),
        ));
    }
    let mut files = Vec::with_capacity(count);
    for idx in 0..count {
        let path = shard_name.sibling(file, (idx + 1) as u32);
        let handle = std::fs::File::open(&path).map_err(|err| {
            io::Error::new(err.kind(), format!("open shard {}: {err}", path.display()))
        })?;
        files.push(handle);
    }
    Ok(files)
}

/// Sample the actual open handles. The one-file stream remains byte-for-byte
/// compatible with the v2 disk key. Split offsets are relative to each shard.
pub(super) fn digest_from_files(
    header: &GgufHeader,
    files: &[std::fs::File],
    pinned_sha256: Option<&str>,
) -> io::Result<[u8; 32]> {
    let mut hasher = FastSha256::new();
    if files.len() > 1 {
        hasher.update(b"fifi-gguf-split-identity-v1\0");
        hasher.update(&(files.len() as u64).to_le_bytes());
    } else {
        hasher.update(b"fifi-gguf-identity-v2\0");
    }
    hasher.update(&header.header_sha256());
    match pinned_sha256 {
        Some(pinned) => {
            hasher.update(&[1u8]);
            hasher.update(pinned.to_ascii_lowercase().as_bytes());
        }
        None => hasher.update(&[0u8]),
    }
    let mut lengths = Vec::with_capacity(files.len());
    for handle in files {
        let meta = handle.metadata()?;
        lengths.push(meta.len());
        hasher.update(&meta.len().to_le_bytes());
        // The modification time breaks a tie between files of one length and sampled content; a
        // copy made without preserving it starts a new namespace, which costs only a cold prefill.
        let modified = meta
            .modified()
            .ok()
            .and_then(|time| time.duration_since(UNIX_EPOCH).ok())
            .unwrap_or_default();
        hasher.update(&modified.as_secs().to_le_bytes());
        hasher.update(&modified.subsec_nanos().to_le_bytes());
    }
    // A tensor of up to three samples is read whole, so the buffer holds three.
    let mut buf = vec![0u8; 3 * TENSOR_SAMPLE as usize];
    for tensor in header.tensors() {
        let (start, len) = (tensor.abs_offset(), tensor.byte_len());
        let shard = tensor.shard();
        let handle = files.get(shard).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, "missing GGUF tensor shard")
        })?;
        if files.len() > 1 {
            hasher.update(&(shard as u64).to_le_bytes());
        }
        if start
            .checked_add(len)
            .is_none_or(|end| end > lengths[shard])
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("tensor {} lies beyond the end of the file", tensor.name()),
            ));
        }
        hasher.update(&(tensor.name().len() as u64).to_le_bytes());
        hasher.update(tensor.name().as_bytes());
        hasher.update(&start.to_le_bytes());
        hasher.update(&len.to_le_bytes());
        let mut hash_at = |at: u64, take: u64| -> Result<(), io::Error> {
            let part = &mut buf[..take as usize];
            handle.read_exact_at(part, at)?;
            hasher.update(&*part);
            Ok(())
        };
        if len <= 3 * TENSOR_SAMPLE {
            hash_at(start, len)?;
        } else {
            hash_at(start, TENSOR_SAMPLE)?;
            hash_at(start + (len - TENSOR_SAMPLE) / 2, TENSOR_SAMPLE)?;
            hash_at(start + len - TENSOR_SAMPLE, TENSOR_SAMPLE)?;
        }
    }
    Ok(hasher.finalize())
}

#[cfg(test)]
mod tests {
    use super::*;

    const ALIGN: usize = 32;

    fn string(text: &str) -> Vec<u8> {
        let mut out = (text.len() as u64).to_le_bytes().to_vec();
        out.extend_from_slice(text.as_bytes());
        out
    }

    /// A GGUF v3 file with one F32 tensor per payload, no metadata, at aligned offsets.
    fn gguf(payloads: &[Vec<u8>]) -> Vec<u8> {
        let mut out = b"GGUF".to_vec();
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(payloads.len() as u64).to_le_bytes());
        out.extend_from_slice(&0u64.to_le_bytes());
        let mut offset = 0usize;
        for (index, payload) in payloads.iter().enumerate() {
            out.extend_from_slice(&string(&format!("blk.{index}.weight")));
            out.extend_from_slice(&1u32.to_le_bytes());
            out.extend_from_slice(&(payload.len() as u64 / 4).to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(&(offset as u64).to_le_bytes());
            offset = (offset + payload.len()).div_ceil(ALIGN) * ALIGN;
        }
        for payload in payloads {
            out.resize(out.len().div_ceil(ALIGN) * ALIGN, 0);
            out.extend_from_slice(payload);
        }
        out
    }

    fn digest_of(
        dir: &tempfile::TempDir,
        name: &str,
        bytes: &[u8],
        pinned: Option<&str>,
        mtime: u64,
    ) -> [u8; 32] {
        let path = dir.path().join(name);
        std::fs::write(&path, bytes).unwrap();
        let file = std::fs::File::options().write(true).open(&path).unwrap();
        file.set_modified(UNIX_EPOCH + std::time::Duration::from_secs(mtime))
            .unwrap();
        let header = GgufHeader::from_bytes(bytes, bytes.len() as u64, 1 << 20).unwrap();
        gguf_identity_digest(&header, &path, pinned).unwrap()
    }

    fn model(middle_byte: u8) -> Vec<u8> {
        let tensor = |fill: u8| vec![fill; 16 * 1024];
        let mut middle = tensor(7);
        let at = (middle.len() - TENSOR_SAMPLE as usize) / 2 + 100;
        middle[at] = middle_byte;
        gguf(&[tensor(1), middle, tensor(3)])
    }

    #[test]
    fn two_files_differing_only_in_a_middle_tensor_get_different_digests() {
        let dir = tempfile::tempdir().unwrap();
        let base = digest_of(&dir, "base.gguf", &model(7), None, 10);
        let tuned = digest_of(&dir, "tuned.gguf", &model(8), None, 10);
        let same = digest_of(&dir, "same.gguf", &model(7), None, 10);
        assert_ne!(base, tuned);
        assert_eq!(base, same);
    }

    #[test]
    fn tensors_smaller_than_three_samples_are_read_whole() {
        let dir = tempfile::tempdir().unwrap();
        // 8 KiB and 12 KiB tensors (two and three samples) sit beside tiny ones, as norm weights do.
        let small = |fill: u8, len: usize| vec![fill; len];
        let base = gguf(&[
            small(1, 64),
            small(2, 8 * 1024),
            small(3, 12 * 1024),
            small(4, 4),
        ]);
        let mut changed = base.clone();
        let at = changed.len() - 4 - 100;
        changed[at] ^= 0x01;
        let a = digest_of(&dir, "a.gguf", &base, None, 10);
        let b = digest_of(&dir, "b.gguf", &changed, None, 10);
        assert_ne!(a, b, "a byte inside a whole-read tensor changes the digest");
    }

    #[test]
    fn the_pinned_digest_and_the_modification_time_enter_the_identity() {
        let dir = tempfile::tempdir().unwrap();
        let bytes = model(7);
        let plain = digest_of(&dir, "a.gguf", &bytes, None, 10);
        let pinned = digest_of(&dir, "b.gguf", &bytes, Some("ab"), 10);
        let other_pin = digest_of(&dir, "c.gguf", &bytes, Some("cd"), 10);
        let later = digest_of(&dir, "d.gguf", &bytes, None, 11);
        assert_ne!(plain, pinned);
        assert_ne!(pinned, other_pin);
        assert_ne!(plain, later);
    }

    #[test]
    fn a_tensor_beyond_the_end_of_the_file_is_refused() {
        let dir = tempfile::tempdir().unwrap();
        let bytes = model(7);
        let header = GgufHeader::from_bytes(&bytes, bytes.len() as u64, 1 << 20).unwrap();
        let path = dir.path().join("short.gguf");
        std::fs::write(&path, &bytes[..bytes.len() - 1024]).unwrap();
        let error = gguf_identity_digest(&header, &path, None).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::InvalidData);
    }

    fn split_shard(
        split_no: u16,
        split_count: u16,
        total_tensors: u64,
        tensors: &[(&str, Vec<u8>)],
    ) -> Vec<u8> {
        let kv_u16 = |key: &str, value: u16| {
            let mut out = string(key);
            out.extend_from_slice(&2u32.to_le_bytes());
            out.extend_from_slice(&value.to_le_bytes());
            out
        };
        let mut out = b"GGUF".to_vec();
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&3u64.to_le_bytes());
        out.extend(kv_u16("split.no", split_no));
        out.extend(kv_u16("split.count", split_count));
        out.extend(kv_u16("split.tensors.count", total_tensors as u16));
        let mut offset = 0usize;
        for (name, payload) in tensors {
            out.extend_from_slice(&string(name));
            out.extend_from_slice(&1u32.to_le_bytes());
            out.extend_from_slice(&(payload.len() as u64 / 4).to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(&(offset as u64).to_le_bytes());
            offset = (offset + payload.len()).div_ceil(ALIGN) * ALIGN;
        }
        for (_, payload) in tensors {
            out.resize(out.len().div_ceil(ALIGN) * ALIGN, 0);
            out.extend_from_slice(payload);
        }
        out
    }

    fn write_split_pair(
        dir: &tempfile::TempDir,
        stem: &str,
        shard2_mid_byte: u8,
        shard2_mtime: u64,
    ) -> (std::path::PathBuf, std::path::PathBuf, GgufHeader) {
        let small = vec![1u8; 64];
        let mut large = vec![7u8; 16 * 1024];
        let mid = (large.len() - TENSOR_SAMPLE as usize) / 2 + 100;
        large[mid] = shard2_mid_byte;
        let b1 = split_shard(0, 2, 2, &[("blk.0.weight", small)]);
        let b2 = split_shard(1, 2, 2, &[("output.weight", large)]);
        let p1 = dir.path().join(format!("{stem}-00001-of-00002.gguf"));
        let p2 = dir.path().join(format!("{stem}-00002-of-00002.gguf"));
        std::fs::write(&p1, &b1).unwrap();
        std::fs::write(&p2, &b2).unwrap();
        std::fs::File::options()
            .write(true)
            .open(&p1)
            .unwrap()
            .set_modified(UNIX_EPOCH + std::time::Duration::from_secs(10))
            .unwrap();
        std::fs::File::options()
            .write(true)
            .open(&p2)
            .unwrap()
            .set_modified(UNIX_EPOCH + std::time::Duration::from_secs(shard2_mtime))
            .unwrap();
        let h1 = GgufHeader::from_bytes(&b1, b1.len() as u64, 1 << 20).unwrap();
        let h2 = GgufHeader::from_bytes(&b2, b2.len() as u64, 1 << 20).unwrap();
        let merged = GgufHeader::merge_split(vec![h1, h2]).unwrap();
        (p1, p2, merged)
    }

    #[test]
    fn split_set_samples_each_tensor_from_its_own_shard_and_detects_later_shard_edits() {
        let dir = tempfile::tempdir().unwrap();
        let (p1, p2, merged) = write_split_pair(&dir, "base", 7, 10);
        let (p1_same, _, merged_same) = write_split_pair(&dir, "same", 7, 10);
        let (p1_edit, _, merged_edit) = write_split_pair(&dir, "edit", 8, 10);
        let (p1_mtime, _, merged_mtime) = write_split_pair(&dir, "mtime", 7, 11);
        let d_base = gguf_identity_digest(&merged, &p1, None).unwrap();
        let d_from_p2 = gguf_identity_digest(&merged, &p2, None).unwrap();
        let d_direct = digest_from_files(
            &merged,
            &[
                std::fs::File::open(&p1).unwrap(),
                std::fs::File::open(&p2).unwrap(),
            ],
            None,
        )
        .unwrap();
        let d_same = gguf_identity_digest(&merged_same, &p1_same, None).unwrap();
        let d_edit = gguf_identity_digest(&merged_edit, &p1_edit, None).unwrap();
        let d_mtime = gguf_identity_digest(&merged_mtime, &p1_mtime, None).unwrap();
        assert_eq!(d_base, d_from_p2);
        assert_eq!(d_base, d_direct);
        assert_eq!(d_base, d_same);
        assert_ne!(d_base, d_edit);
        assert_ne!(d_base, d_mtime);
    }

    #[test]
    fn split_set_refuses_truncated_later_shard_and_non_split_path() {
        let dir = tempfile::tempdir().unwrap();
        let (p1, p2, merged) = write_split_pair(&dir, "trunc", 7, 10);
        let b2 = std::fs::read(&p2).unwrap();
        std::fs::write(&p2, &b2[..b2.len() - 1024]).unwrap();
        let trunc_err = gguf_identity_digest(&merged, &p1, None).unwrap_err();
        assert_eq!(trunc_err.kind(), io::ErrorKind::InvalidData);
        assert!(trunc_err.to_string().contains("output.weight"));

        let non_split = dir.path().join("plain.gguf");
        std::fs::copy(&p1, &non_split).unwrap();
        let name_err = gguf_identity_digest(&merged, &non_split, None).unwrap_err();
        assert_eq!(name_err.kind(), io::ErrorKind::InvalidData);
        assert!(name_err.to_string().contains("not a split shard"));
    }

    #[test]
    fn identity_header_before_the_open_covers_a_split_set_and_keeps_a_single_file() {
        let dir = tempfile::tempdir().unwrap();
        let (p1, _, merged) = write_split_pair(&dir, "base", 7, 10);
        let (p1_edit, _, _) = write_split_pair(&dir, "edit", 8, 10);
        // The header of the first shard alone does not see the edit in the second shard.
        let first = super::super::shared_header(&p1, 1 << 20).unwrap();
        let first_of_edit = super::super::shared_header(&p1_edit, 1 << 20).unwrap();
        assert_eq!(
            gguf_identity_digest(&first, &p1, None).unwrap(),
            gguf_identity_digest(&first_of_edit, &p1_edit, None).unwrap()
        );
        let header = super::super::shared_identity_header(&p1, 1 << 20).unwrap();
        let base = gguf_identity_digest(&header, &p1, None).unwrap();
        assert_eq!(base, gguf_identity_digest(&merged, &p1, None).unwrap());
        let edited = super::super::shared_identity_header(&p1_edit, 1 << 20).unwrap();
        assert_ne!(base, gguf_identity_digest(&edited, &p1_edit, None).unwrap());

        let single = dir.path().join("single.gguf");
        std::fs::write(&single, model(7)).unwrap();
        let one = super::super::shared_identity_header(&single, 1 << 20).unwrap();
        assert_eq!(
            gguf_identity_digest(&one, &single, None).unwrap(),
            gguf_identity_digest(
                &super::super::shared_header(&single, 1 << 20).unwrap(),
                &single,
                None
            )
            .unwrap()
        );
    }
}
