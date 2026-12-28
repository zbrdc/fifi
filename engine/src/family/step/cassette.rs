//! Shared MoE expert-slot cassette registry and live overlay engine.
//!
//! A cassette is an external binary overlay (`manifest.json` and `.bin`, schema v1) produced by
//! `scripts/moe_cassette.py`. An apply or revert updates only the target slot byte ranges through
//! [`CassetteBackend`]. It saves original bytes lazily for lossless revert. It also bumps a
//! monotonic generation counter so callers invalidate captured graphs and prefix KV entries.
//!
//! Switching runs only at a step boundary, off the hot decode path.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Component, Path};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::EngError;

/// Supported cassette manifest schema version (matches `scripts/moe_cassette.py`).
pub const CASSETTE_SCHEMA_VERSION: u32 = 1;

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

/// Hardware-agnostic slice read and write interface for resident or host-mapped backends.
pub trait CassetteBackend {
    fn read_slice(&mut self, entry: &CassetteEntry, out: &mut [u8]) -> Result<(), EngError>;
    fn write_slice(&mut self, entry: &CassetteEntry, data: &[u8]) -> Result<(), EngError>;
    fn invalidate_after_swap(&mut self);
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct SliceKey {
    tensor: String,
    abs_offset: u64,
    byte_len: usize,
}

/// Single owner of loaded cassettes, active selection, generation counter, and base snapshots.
#[derive(Debug, Default)]
pub struct CassetteRegistry {
    bundles: BTreeMap<String, CassetteBundle>,
    active_id: Option<String>,
    generation: u64,
    base_snapshots: BTreeMap<SliceKey, Vec<u8>>,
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

fn slice_payload<'a>(payload: &'a [u8], offset: u64, len: usize) -> Result<&'a [u8], EngError> {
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
        _ => Err(bad(format!("invalid cassette payload_file name: {name:?}"))),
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

impl CassetteBundle {
    /// Load and fully validate a cassette bundle from its `manifest.json` path.
    pub fn load(manifest_path: &Path) -> Result<Self, EngError> {
        let raw = fs::read_to_string(manifest_path).map_err(|err| {
            bad(format!(
                "read cassette manifest {}: {err}",
                manifest_path.display()
            ))
        })?;
        let manifest: CassetteManifest = serde_json::from_str(&raw).map_err(|err| {
            bad(format!(
                "parse cassette manifest {}: {err}",
                manifest_path.display()
            ))
        })?;
        validate_single_filename(&manifest.payload_file)?;
        let parent = manifest_path
            .parent()
            .ok_or_else(|| bad("cassette manifest path has no parent directory"))?;
        let payload_path = parent.join(&manifest.payload_file);
        let payload = fs::read(&payload_path).map_err(|err| {
            bad(format!(
                "read cassette payload {}: {err}",
                payload_path.display()
            ))
        })?;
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
        for entry in &manifest.entries {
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

    fn replacement(&self, entry: &CassetteEntry) -> Result<&[u8], EngError> {
        slice_payload(&self.payload, entry.new_payload_offset, entry.byte_len)
    }
}

impl CassetteRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn active_id(&self) -> Option<&str> {
        self.active_id.as_deref()
    }

    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// Total host bytes currently retained in lazy base-weight snapshots.
    pub fn snapshot_bytes(&self) -> usize {
        self.base_snapshots.values().map(Vec::len).sum()
    }

    /// Register a validated cassette bundle under `id`. Refuses to replace an active cassette.
    pub fn register(
        &mut self,
        id: impl Into<String>,
        bundle: CassetteBundle,
    ) -> Result<(), EngError> {
        let id = id.into();
        if id.trim().is_empty() {
            return Err(bad("cassette id must not be empty"));
        }
        if self.active_id.as_deref() == Some(id.as_str()) {
            return Err(bad(format!(
                "cannot overwrite active cassette {id:?}; deactivate first"
            )));
        }
        self.bundles.insert(id, bundle);
        Ok(())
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

    /// Activate `target_id` at a step boundary, or pass `None` to revert to base weights.
    pub fn select<B: CassetteBackend>(
        &mut self,
        target_id: Option<&str>,
        backend: &mut B,
    ) -> Result<u64, EngError> {
        if self.active_id.as_deref() == target_id {
            return Ok(self.generation);
        }
        if let Some(id) = target_id {
            if !self.bundles.contains_key(id) {
                return Err(bad(format!("unknown cassette id {id:?}")));
            }
            if self.active_id.is_none() {
                let bundle = &self.bundles[id];
                let mut scratch = Vec::new();
                for entry in &bundle.manifest.entries {
                    scratch.resize(entry.byte_len, 0);
                    backend.read_slice(entry, &mut scratch)?;
                    if sha256_hex(&scratch) != entry.orig_sha256 {
                        return Err(bad(format!(
                            "base checkpoint digest mismatch for {}[{}]; refusing to apply cassette {id:?}",
                            entry.tensor, entry.slot
                        )));
                    }
                }
            }
        }

        if let Some(prev_id) = self.active_id.take() {
            let prev = self.bundles[&prev_id].manifest.entries.clone();
            for entry in &prev {
                let key = SliceKey {
                    tensor: entry.tensor.clone(),
                    abs_offset: entry.abs_offset,
                    byte_len: entry.byte_len,
                };
                let saved = self.base_snapshots.remove(&key).ok_or_else(|| {
                    bad(format!(
                        "missing base snapshot for {}[{}]",
                        entry.tensor, entry.slot
                    ))
                })?;
                backend.write_slice(entry, &saved)?;
            }
        }

        if let Some(id) = target_id {
            let bundle = &self.bundles[id];
            let mut read_buf = Vec::new();
            for entry in &bundle.manifest.entries {
                read_buf.resize(entry.byte_len, 0);
                backend.read_slice(entry, &mut read_buf)?;
                if sha256_hex(&read_buf) != entry.orig_sha256 {
                    return Err(bad(format!(
                        "base checkpoint digest mismatch for {}[{}]; refusing to apply cassette {id:?}",
                        entry.tensor, entry.slot
                    )));
                }
                let key = SliceKey {
                    tensor: entry.tensor.clone(),
                    abs_offset: entry.abs_offset,
                    byte_len: entry.byte_len,
                };
                self.base_snapshots.insert(key, read_buf.clone());
                let new_bytes = bundle.replacement(entry)?;
                backend.write_slice(entry, new_bytes)?;
            }
            self.active_id = Some(id.to_owned());
        }

        self.generation = self.generation.wrapping_add(1);
        backend.invalidate_after_swap();
        Ok(self.generation)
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
}
