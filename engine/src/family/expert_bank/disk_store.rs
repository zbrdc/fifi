//! Bounded disk-record envelope for shared-KV persistence.
//!
//! Host-only and UNWIRED: no configuration keys, and no session or executor integration. It
//! deliberately omits the lease machinery: no lease, no `ACCOUNTING` baseline, no recovery fence,
//! and no touches/retired/quarantine directories. A root created here is therefore not yet a
//! production root for writes. Production writes arrive after the lease machinery is wired. This
//! module exists so the manifest schema, publication order, and O_DIRECT read path can be qualified
//! independently of the lease machinery.
//!
//! Privacy: files carry prompt-derived state and exact tokens. Thus this module creates every
//! directory 0700 and every file 0600. This module's own miss reasons are opaque: no token text,
//! no manifest strings, and no paths. Two non-promises apply. First, io::Error values from the
//! kernel can still carry a path some OTHER layer added, though nothing here adds one. Second,
//! the root's owner can read the bytes by design. The modes keep everyone else out.

use std::{
    fmt,
    io::{self, Read, Write},
    path::{Path, PathBuf},
};

use rustix::fs::OFlags;
use serde::{Deserialize, Serialize};

use super::host_tier::{ODirectRing, SECTOR, Slot};

/// The byte cap on one manifest before anything is parsed.
const MANIFEST_BYTE_CAP: u64 = 32 * 1024 * 1024;
/// Objects are 1..=1 GiB. A registered adapter must split larger snapshots. This envelope refuses
/// to stage a read that could not have been written.
const OBJECT_BYTE_MAX: u64 = 1_073_741_824;
/// One dependency may reference at most this many objects. The count is checked before any file
/// is opened.
const DEPENDENCY_MAX: usize = 256;
const PAGE_VERSION_MAX: usize = 65_536;
const FIXED_STATE_MAX: usize = 4_096;
const TOKEN_MAX: u64 = 1_048_576;
const LATTICE_MAX: usize = 1_048_576;
const STRING_BYTE_MAX: usize = 128;

/// Why a disk record did not produce a usable entry. Typed so a caller can
/// fall to the next candidate or stop, and never has to string-match an
/// error to learn which happened.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum DiskMiss {
    /// The named object or entry does not exist under the root.
    Absent,
    /// The record belongs to an envelope, schema, ABI or version this
    /// build does not implement. Decided before any payload bytes are
    /// interpreted.
    Incompatible(String),
    /// The record exists but fails its own integrity contract — bad CRC,
    /// bad hash, torn staging, structural violation of the manifest.
    Corrupt(String),
    /// The environment refused the operation (O_DIRECT on this
    /// filesystem, a symlinked or foreign root, ENOSPC-style failures).
    Refused(String),
}

impl fmt::Display for DiskMiss {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DiskMiss::Absent => f.write_str("absent"),
            DiskMiss::Incompatible(r) => write!(f, "incompatible: {r}"),
            DiskMiss::Corrupt(r) => write!(f, "corrupt: {r}"),
            DiskMiss::Refused(r) => write!(f, "refused: {r}"),
        }
    }
}

impl std::error::Error for DiskMiss {}

fn corrupt(reason: impl Into<String>) -> DiskMiss {
    DiskMiss::Corrupt(reason.into())
}

fn incompatible(reason: impl Into<String>) -> DiskMiss {
    DiskMiss::Incompatible(reason.into())
}

/// The format's H32/H64/H8 digests: exactly `$digits` lowercase hex digits,
/// stored as the `$bytes` they name. Three concrete types, not one
/// generic over digit count, because array-length arithmetic on const
/// generics needs unstable `generic_const_exprs`.
macro_rules! hex_digest {
    ($name:ident, $digits:literal, $bytes:literal) => {
        #[derive(Clone, Copy, PartialEq, Eq, Hash)]
        pub(crate) struct $name(pub(crate) [u8; $bytes]);

        impl $name {
            pub(crate) fn from_digest(bytes: [u8; $bytes]) -> Self {
                Self(bytes)
            }

            fn parse(text: &str) -> Result<Self, String> {
                if text.len() != $digits
                    || !text
                        .bytes()
                        .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
                {
                    return Err(format!("expected {} lowercase hex digits", $digits));
                }
                let mut out = [0u8; $bytes];
                for (i, chunk) in text.as_bytes().chunks(2).enumerate() {
                    let hi = (chunk[0] as char).to_digit(16).unwrap() as u8;
                    let lo = (chunk[1] as char).to_digit(16).unwrap() as u8;
                    out[i] = hi << 4 | lo;
                }
                Ok(Self(out))
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                for byte in self.0 {
                    write!(f, "{byte:02x}")?;
                }
                Ok(())
            }
        }

        impl fmt::Debug for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                fmt::Display::fmt(self, f)
            }
        }

        impl serde::Serialize for $name {
            fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
                s.collect_str(self)
            }
        }

        impl<'de> serde::Deserialize<'de> for $name {
            fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
                struct V;
                impl<'de> serde::de::Visitor<'de> for V {
                    type Value = $name;
                    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                        write!(f, "{} lowercase hex digits", $digits)
                    }
                    fn visit_str<E: serde::de::Error>(self, v: &str) -> Result<Self::Value, E> {
                        $name::parse(v).map_err(E::custom)
                    }
                }
                d.deserialize_str(V)
            }
        }
    };
}

hex_digest!(H32, 32, 16);
hex_digest!(H64, 64, 32);
hex_digest!(H8, 8, 4);

/// CRC32C, reflected Castagnoli 0x82f63b78 with initial and final xor
/// 0xffffffff, printed as eight lowercase hex digits.
pub(crate) fn crc32c(bytes: &[u8]) -> u32 {
    crate::digest::crc32c(bytes)
}

fn crc32c_resume(state: u32, bytes: &[u8]) -> u32 {
    crate::digest::crc32c_resume(state, bytes)
}

fn sha256(bytes: &[u8]) -> [u8; 32] {
    crate::digest::sha256_bytes(bytes)
}

/// The twelve identity fields in the fixed namespace order.
const IDENTITY_ORDER: [&str; 12] = [
    "model_digest",
    "weight_layout_digest",
    "tokenizer_digest",
    "template_digest",
    "adapter_id",
    "backend_id",
    "snapshot_schema",
    "payload_abi",
    "numeric_recipe_digest",
    "position_policy_digest",
    "render_mode",
    "kv_layout_digest",
];

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(crate) struct Identity {
    pub(crate) model_digest: H64,
    pub(crate) weight_layout_digest: H64,
    pub(crate) tokenizer_digest: H64,
    pub(crate) template_digest: H64,
    pub(crate) adapter_id: String,
    pub(crate) backend_id: String,
    pub(crate) snapshot_schema: String,
    pub(crate) payload_abi: String,
    pub(crate) numeric_recipe_digest: H64,
    pub(crate) position_policy_digest: H64,
    pub(crate) render_mode: String,
    pub(crate) kv_layout_digest: H64,
}

impl Identity {
    fn values_in_order(&self) -> [String; 12] {
        [
            self.model_digest.to_string(),
            self.weight_layout_digest.to_string(),
            self.tokenizer_digest.to_string(),
            self.template_digest.to_string(),
            self.adapter_id.clone(),
            self.backend_id.clone(),
            self.snapshot_schema.clone(),
            self.payload_abi.clone(),
            self.numeric_recipe_digest.to_string(),
            self.position_policy_digest.to_string(),
            self.render_mode.clone(),
            self.kv_layout_digest.to_string(),
        ]
    }

    fn check(&self) -> Result<(), DiskMiss> {
        for (i, value) in self.values_in_order().into_iter().enumerate() {
            let field = IDENTITY_ORDER[i];
            let is_digest = field.ends_with("_digest");
            if is_digest {
                continue;
            }
            if value.is_empty()
                || value.len() > STRING_BYTE_MAX
                || !value
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b':' | b'-'))
            {
                return Err(incompatible(format!(
                    "identity field {field} is not a nonempty [A-Za-z0-9._:-] identifier of at most {STRING_BYTE_MAX} bytes"
                )));
            }
        }
        Ok(())
    }

    /// `SHA256("fifi-kv-namespace-v1" NUL || values…, each u32-LE-length
    /// prefixed)` over the fixed field order.
    pub(crate) fn namespace(&self) -> [u8; 32] {
        let mut buf = b"fifi-kv-namespace-v1\0".to_vec();
        for value in self.values_in_order() {
            buf.extend_from_slice(&(value.len() as u32).to_le_bytes());
            buf.extend_from_slice(value.as_bytes());
        }
        sha256(&buf)
    }
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(crate) struct SaveLattice {
    pub(crate) origin_q: u64,
    pub(crate) stride_q: u64,
    pub(crate) selected_q: Vec<u64>,
    pub(crate) skipped_q: Vec<u64>,
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(crate) struct Provenance {
    pub(crate) capture_kind: String,
    pub(crate) numeric_recipe_digest: H64,
    pub(crate) actual_fed_cuts: Vec<u64>,
    pub(crate) save_lattice: SaveLattice,
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(crate) struct Dependency {
    pub(crate) id: H64,
    pub(crate) file_bytes: u64,
    pub(crate) crc32c: H8,
    pub(crate) billing_engine: H64,
}

/// `ring_origin` must be PRESENT as either a u64 or JSON null. Omitting the field causes rejection.
/// `Option<Option<u64>>` cannot express that requirement because serde defaults an absent Option
/// field to None. So the field is a plain untagged enum: absent → "missing field", `null` → `Null`,
/// a number → `Pos`.
#[derive(Serialize, Deserialize, Debug, Clone, Copy, PartialEq, Eq)]
#[serde(untagged)]
pub(crate) enum RingOrigin {
    Null(()),
    Pos(u64),
}

#[derive(Serialize, Deserialize, Debug, Clone, Copy, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(crate) struct PageVersion {
    pub(crate) layer: u32,
    pub(crate) dep: H64,
    pub(crate) byte_offset: u64,
    pub(crate) byte_length: u64,
    pub(crate) first_pos: u64,
    pub(crate) valid_rows: u64,
    pub(crate) page_rows: u64,
    pub(crate) tail_rows: u32,
    pub(crate) version: H32,
    pub(crate) ring_origin: RingOrigin,
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(crate) struct FixedState {
    pub(crate) layer: u32,
    pub(crate) kind: String,
    pub(crate) dep: H64,
    pub(crate) byte_offset: u64,
    pub(crate) byte_length: u64,
    pub(crate) at_p: u64,
    pub(crate) schema: String,
}

/// Manifest version 1, field-for-field. Serialization uses the declaration order above, which is
/// the manifest's canonical order. The entry filename is the SHA256 of these exact bytes.
#[derive(Serialize, Deserialize, Clone, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(crate) struct Manifest {
    pub(crate) format: String,
    pub(crate) format_version: u64,
    pub(crate) entry_id: H32,
    pub(crate) engine_id: H64,
    pub(crate) credential_scope: H32,
    pub(crate) namespace: H64,
    pub(crate) identity: Identity,
    pub(crate) created_unix_ms: u64,
    pub(crate) p: u64,
    pub(crate) q: u64,
    pub(crate) pending_token: u32,
    pub(crate) tokens: Vec<u32>,
    pub(crate) block_size: u64,
    pub(crate) block_hashes: Vec<H64>,
    pub(crate) provenance: Provenance,
    pub(crate) dependencies: Vec<Dependency>,
    pub(crate) page_versions: Vec<PageVersion>,
    pub(crate) fixed_state: Vec<FixedState>,
}

impl std::fmt::Debug for Manifest {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // Exact tokens never appear in a Debug dump: they are the payload.
        f.debug_struct("Manifest")
            .field("format", &self.format)
            .field("format_version", &self.format_version)
            .field("entry_id", &self.entry_id)
            .field("engine_id", &self.engine_id)
            .field("credential_scope", &self.credential_scope)
            .field("namespace", &self.namespace)
            .field("identity", &self.identity)
            .field("created_unix_ms", &self.created_unix_ms)
            .field("p", &self.p)
            .field("q", &self.q)
            .field("tokens", &format!("<{} redacted>", self.tokens.len()))
            .field("block_size", &self.block_size)
            .field("block_hashes", &self.block_hashes)
            .field("provenance", &self.provenance)
            .field("dependencies", &self.dependencies)
            .field("page_versions", &self.page_versions)
            .field("fixed_state", &self.fixed_state)
            .finish()
    }
}

impl Manifest {
    /// Strict parse: byte cap, BOM, and trailing-content rejection happen before serde.
    /// `deny_unknown_fields`, the typed digests, and the non-optional scalars make serde itself
    /// refuse unknown/extra fields, duplicate keys, floats, and negative or overflowing numbers.
    /// Every cross-field rule then runs in [`Self::check`] before any caller opens a payload file.
    pub(crate) fn parse(bytes: &[u8]) -> Result<Self, DiskMiss> {
        if bytes.len() as u64 > MANIFEST_BYTE_CAP {
            return Err(corrupt(format!(
                "manifest is {} bytes, over the {MANIFEST_BYTE_CAP} cap; rejected before parsing",
                bytes.len()
            )));
        }
        if bytes.starts_with(&[0xef, 0xbb, 0xbf]) {
            return Err(corrupt("manifest carries a UTF-8 BOM"));
        }
        let text =
            std::str::from_utf8(bytes).map_err(|_| corrupt("manifest is not valid UTF-8"))?;
        // Envelope peek before the strict parse: a manifest from a future
        // version may carry fields this schema has never heard of, and the
        // strict schema would read that as corruption. Peek permissively
        // first so a foreign envelope stays Incompatible — preserved, not
        // quarantined — whatever else its version changes.
        #[derive(Deserialize)]
        struct EnvelopePeek {
            format: String,
            format_version: u64,
        }
        if let Ok(peek) = serde_json::from_str::<EnvelopePeek>(text)
            && (peek.format != "fifi-kv-v3" || peek.format_version != 1)
        {
            return Err(incompatible(
                "the manifest belongs to another envelope version",
            ));
        }
        let raw: Manifest =
            serde_json::from_str(text).map_err(|_| corrupt(String::from("manifest rejected")))?;
        raw.check()?;
        Ok(raw)
    }

    /// The canonical serialized bytes: the write path stores exactly these
    /// and names the entry by their SHA256.
    pub(crate) fn canonical_bytes(&self) -> Vec<u8> {
        serde_json::to_vec(self).expect("manifest serialization is infallible")
    }

    /// Block `i` hashes `"fifi-kv-block-v1" NUL || namespace || previous
    /// hash || u64-LE absolute offset || u32-LE count || u32-LE tokens`
    /// (32 zero bytes as the previous hash of block 0).
    pub(crate) fn block_hash(&self, i: usize) -> [u8; 32] {
        let mut buf = b"fifi-kv-block-v1\0".to_vec();
        buf.extend_from_slice(&self.identity.namespace());
        let prev = if i == 0 {
            [0u8; 32]
        } else {
            self.block_hashes[i - 1].0
        };
        buf.extend_from_slice(&prev);
        let start = (i * 256) as u64;
        let count = self.tokens[i * 256..].len().min(256) as u64;
        buf.extend_from_slice(&start.to_le_bytes());
        buf.extend_from_slice(&(count as u32).to_le_bytes());
        for &token in &self.tokens[i * 256..i * 256 + count as usize] {
            buf.extend_from_slice(&token.to_le_bytes());
        }
        sha256(&buf)
    }

    fn dep_bytes(&self, id: &H64) -> Option<u64> {
        self.dependencies
            .iter()
            .find(|d| &d.id == id)
            .map(|d| d.file_bytes)
    }

    fn check(&self) -> Result<(), DiskMiss> {
        self.identity.check()?;
        if self.q
            != self
                .p
                .checked_add(1)
                .ok_or_else(|| corrupt("p+1 overflows"))?
        {
            return Err(corrupt("q is not p+1"));
        }
        if self.q == 0 || self.q > TOKEN_MAX {
            return Err(corrupt(format!("q={} is outside 1..={TOKEN_MAX}", self.q)));
        }
        if self.tokens.len() as u64 != self.q {
            return Err(corrupt(format!(
                "tokens lists {} IDs, but q={}",
                self.tokens.len(),
                self.q
            )));
        }
        if self.tokens.last().copied() != Some(self.pending_token) {
            return Err(corrupt("the final token is not the pending token"));
        }
        if self.block_size != 256 {
            return Err(corrupt("block_size is not the literal 256"));
        }
        let want_blocks = self.q.div_ceil(256) as usize;
        if self.block_hashes.len() != want_blocks {
            return Err(corrupt(format!(
                "{} block hashes for {} blocks",
                self.block_hashes.len(),
                want_blocks
            )));
        }
        if self.identity.namespace() != self.namespace.0 {
            return Err(corrupt("the namespace does not match the identity"));
        }
        for (i, stored) in self.block_hashes.iter().enumerate() {
            if self.block_hash(i) != stored.0 {
                return Err(corrupt(format!("block hash {i} does not verify")));
            }
        }
        self.check_provenance()?;
        if self.dependencies.is_empty() || self.dependencies.len() > DEPENDENCY_MAX {
            return Err(corrupt(format!(
                "manifest lists {} dependencies, outside 1..={DEPENDENCY_MAX}",
                self.dependencies.len()
            )));
        }
        let mut seen = std::collections::HashSet::new();
        for dep in &self.dependencies {
            if !seen.insert(dep.id) {
                return Err(corrupt("a dependency object is listed twice"));
            }
            if dep.file_bytes == 0 || dep.file_bytes > OBJECT_BYTE_MAX {
                return Err(corrupt(format!(
                    "dependency {} is {} bytes, outside 1..={OBJECT_BYTE_MAX}",
                    dep.id, dep.file_bytes
                )));
            }
        }
        self.check_coverage()?;
        Ok(())
    }

    fn check_provenance(&self) -> Result<(), DiskMiss> {
        let p = &self.provenance;
        if !matches!(p.capture_kind.as_str(), "root" | "periodic" | "tip") {
            return Err(corrupt("capture_kind is not root|periodic|tip".to_string()));
        }
        if p.numeric_recipe_digest != self.identity.numeric_recipe_digest {
            return Err(corrupt(
                "provenance numeric_recipe_digest differs from identity",
            ));
        }
        if p.actual_fed_cuts.len() > LATTICE_MAX {
            return Err(corrupt("actual_fed_cuts exceeds the lattice cap"));
        }
        if self.p == 0 {
            if !p.actual_fed_cuts.is_empty() {
                return Err(corrupt("p=0 but actual_fed_cuts is nonempty"));
            }
        } else {
            let cuts = &p.actual_fed_cuts;
            if cuts.is_empty()
                || cuts.last().copied() != Some(self.p)
                || cuts.first().copied().unwrap_or(0) == 0
                || cuts.windows(2).any(|w| w[0] >= w[1])
            {
                return Err(corrupt(
                    "actual_fed_cuts must be positive, strictly increasing and end at p",
                ));
            }
        }
        let lattice = &p.save_lattice;
        if lattice.origin_q == 0 || lattice.stride_q == 0 {
            return Err(corrupt("the save lattice has a zero origin or stride"));
        }
        let on_grid = |v: u64| -> bool {
            v >= lattice.origin_q
                && v <= self.q
                && (v - lattice.origin_q).is_multiple_of(lattice.stride_q)
        };
        for (name, list) in [
            ("selected_q", &lattice.selected_q),
            ("skipped_q", &lattice.skipped_q),
        ] {
            if list.len() > LATTICE_MAX {
                return Err(corrupt(format!("{name} exceeds the lattice cap")));
            }
            if list.windows(2).any(|w| w[0] >= w[1]) {
                return Err(corrupt(format!("{name} is not sorted distinct")));
            }
            if list.iter().any(|&v| !on_grid(v)) {
                return Err(corrupt(format!(
                    "{name} holds a value that is not a lattice point <= q"
                )));
            }
        }
        let mut all = lattice.selected_q.clone();
        all.extend(lattice.skipped_q.iter().copied());
        all.sort_unstable();
        if all.windows(2).any(|w| w[0] == w[1]) {
            return Err(corrupt("selected_q and skipped_q overlap"));
        }
        if p.capture_kind == "periodic" && !lattice.selected_q.contains(&self.q) {
            return Err(corrupt("a periodic capture must select q"));
        }
        Ok(())
    }

    fn check_coverage(&self) -> Result<(), DiskMiss> {
        if self.page_versions.len() > PAGE_VERSION_MAX {
            return Err(corrupt("page_versions exceeds its cap"));
        }
        if self.fixed_state.len() > FIXED_STATE_MAX {
            return Err(corrupt("fixed_state exceeds its cap"));
        }
        let mut referenced = std::collections::HashSet::new();
        for (i, pv) in self.page_versions.iter().enumerate() {
            let Some(file_bytes) = self.dep_bytes(&pv.dep) else {
                return Err(corrupt(format!(
                    "page version {i} names dependency {} outside the manifest",
                    pv.dep
                )));
            };
            let end = pv
                .byte_offset
                .checked_add(pv.byte_length)
                .filter(|&e| e <= file_bytes);
            if pv.byte_length == 0 || end.is_none() {
                // The bound is decided from the manifest ALONE, before any
                // file is opened: a lying length never stages a read.
                return Err(corrupt(format!(
                    "page version {i} range escapes dependency {} ({} bytes)",
                    pv.dep, file_bytes
                )));
            }
            if pv.page_rows != 256 || pv.valid_rows == 0 {
                return Err(corrupt("page_rows must be 256 and valid_rows positive"));
            }
            if pv.tail_rows as u64 != 1 + (pv.valid_rows - 1) % 256 {
                return Err(corrupt("tail_rows does not match valid_rows"));
            }
            referenced.insert(pv.dep);
        }
        for (i, fs) in self.fixed_state.iter().enumerate() {
            let Some(file_bytes) = self.dep_bytes(&fs.dep) else {
                return Err(corrupt(format!(
                    "fixed state {i} names dependency {} outside the manifest",
                    fs.dep
                )));
            };
            let end = fs
                .byte_offset
                .checked_add(fs.byte_length)
                .filter(|&e| e <= file_bytes);
            if fs.byte_length == 0 || end.is_none() {
                return Err(corrupt(format!(
                    "fixed state {i} range escapes dependency {} ({} bytes)",
                    fs.dep, file_bytes
                )));
            }
            if fs.at_p != self.p {
                return Err(corrupt("a fixed-state record is not at p"));
            }
            if !matches!(
                fs.kind.as_str(),
                "deltanet" | "deltaproduct" | "mamba" | "convolution" | "adapter"
            ) {
                return Err(corrupt("fixed-state kind is unknown".to_string()));
            }
            if fs.schema.is_empty() || fs.schema.len() > STRING_BYTE_MAX {
                return Err(corrupt("fixed-state schema is not a bounded identifier"));
            }
            referenced.insert(fs.dep);
        }
        for dep in &self.dependencies {
            if !referenced.contains(&dep.id) {
                return Err(corrupt(format!(
                    "dependency {} is listed but never referenced by coverage",
                    dep.id
                )));
            }
        }
        Ok(())
    }

    /// Hashes accelerate lookup. They never replace the equality check. Returns `true` only on
    /// exact stored-token equality.
    pub(crate) fn tokens_equal(&self, other: &[u32]) -> bool {
        self.tokens == other
    }

    /// Returns `true` for a manifest with strictly more tokens than `prefix` whose leading
    /// `prefix.len()` fed tokens match `prefix` exactly. The extra count leaves at least one
    /// trailing pending token.
    pub(crate) fn tokens_prefix_equal(&self, prefix: &[u32]) -> bool {
        self.tokens.len() > prefix.len() && self.tokens[..prefix.len()] == *prefix
    }
}

/// The root marker, exactly `{format, format_version, root_id,
/// credential_scope, billing_engine}` and at most 512 bytes on disk.
#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
struct RootMarker {
    format: String,
    format_version: u64,
    root_id: H32,
    credential_scope: H32,
    billing_engine: H64,
}

/// An opened or freshly created bounded record root. Creation makes the root, `objects/`,
/// `entries/`, and `staging/` 0700, and the marker 0600. This module intentionally does not create
/// the retirement machinery: `touches/`, `retired/`, `quarantine/`, the lease, and `ACCOUNTING`.
pub(crate) struct DiskRoot {
    path: PathBuf,
    marker: RootMarker,
    /// The Unix UID that owns the root directory. Every file the root
    /// touches must carry it, and no group or other access bits.
    owner_uid: u32,
    #[cfg(test)]
    inject_unlink_failure: std::sync::atomic::AtomicBool,
    #[cfg(test)]
    inject_stat_failure: std::sync::atomic::AtomicBool,
    #[cfg(test)]
    /// `0` = disabled, `1` = fail `entries` sync, `2` = fail `staging` sync,
    /// `3` = fail `entries` sync and arm unlink failure for rollback,
    /// `4` = fail `staging` sync and arm unlink failure for rollback.
    inject_fsync_dir_target: std::sync::atomic::AtomicU8,
    #[cfg(test)]
    inject_partial_write_failure: std::sync::Arc<std::sync::atomic::AtomicBool>,
    #[cfg(test)]
    objects_sync_count: std::sync::atomic::AtomicU64,
    #[cfg(test)]
    entries_sync_count: std::sync::atomic::AtomicU64,
    #[cfg(test)]
    touch_entry_count: std::sync::atomic::AtomicU64,
    /// Serializes `hard_link` + staging-unlink and corrupt-repair `rename` + stamp capture so
    /// concurrent installers on the same `DiskRoot` never observe a transient `nlink == 2` object
    /// during `regular_file` or race stamp reads against replacement.
    install_lock: std::sync::Mutex<()>,
    unreclaimed_staging: std::sync::Mutex<std::collections::HashMap<PathBuf, u64>>,
}

#[cfg(test)]
thread_local! {
    static TEST_INJECT_UNLINK_FAILURE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static TEST_INJECT_SCAN_FAILURE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static TEST_WRONG_UID_OBJECT_ID: std::cell::Cell<Option<[u8; 32]>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(crate) fn with_test_unlink_failure<T>(fail: bool, body: impl FnOnce() -> T) -> T {
    struct Reset(bool);
    impl Drop for Reset {
        fn drop(&mut self) {
            TEST_INJECT_UNLINK_FAILURE.with(|cell| cell.set(self.0));
        }
    }
    let prev = TEST_INJECT_UNLINK_FAILURE.with(|cell| cell.replace(fail));
    let _guard = Reset(prev);
    body()
}

#[cfg(test)]
pub(crate) fn with_test_scan_failure<T>(fail: bool, body: impl FnOnce() -> T) -> T {
    struct Reset(bool);
    impl Drop for Reset {
        fn drop(&mut self) {
            TEST_INJECT_SCAN_FAILURE.with(|cell| cell.set(self.0));
        }
    }
    let prev = TEST_INJECT_SCAN_FAILURE.with(|cell| cell.replace(fail));
    let _guard = Reset(prev);
    body()
}

#[cfg(test)]
pub(crate) fn with_test_wrong_uid_id<T>(id: Option<[u8; 32]>, body: impl FnOnce() -> T) -> T {
    struct Reset(Option<[u8; 32]>);
    impl Drop for Reset {
        fn drop(&mut self) {
            TEST_WRONG_UID_OBJECT_ID.with(|cell| cell.set(self.0));
        }
    }
    let prev = TEST_WRONG_UID_OBJECT_ID.with(|cell| cell.replace(id));
    let _guard = Reset(prev);
    body()
}

impl std::fmt::Debug for DiskRoot {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // The path never appears: a root location is operator-territory and
        // a Debug dump is not the place for it.
        f.debug_struct("DiskRoot")
            .field("marker", &self.marker)
            .field("owner_uid", &self.owner_uid)
            .finish_non_exhaustive()
    }
}

/// `path` with the symbolic links of its parent directories resolved and its last component kept.
/// This is the real location of a root that is not itself a link.
#[cfg(unix)]
fn resolved_root(path: &Path) -> Result<PathBuf, DiskMiss> {
    let name = path.file_name().ok_or_else(|| {
        DiskMiss::Refused(format!("the cache root {} has no name", path.display()))
    })?;
    let parent = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let parent = std::fs::canonicalize(parent).map_err(|e| {
        DiskMiss::Refused(format!(
            "the directory above the cache root {} cannot be resolved: {e}",
            path.display()
        ))
    })?;
    Ok(parent.join(name))
}

impl DiskRoot {
    /// Opens an existing root or creates one. A root that is itself a symbolic link is refused.
    /// For a symlink root, the error names the path and the link target. A marker whose credential
    /// scope does not match is also refused. A different credential may not adopt a root just
    /// because the Unix UID matches.
    pub(crate) fn open_or_create(
        path: &Path,
        credential_scope: H32,
        billing_engine: H64,
    ) -> Result<Self, DiskMiss> {
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            let existed = path.is_dir();
            // The root itself must be a real directory; the directories above it may be
            // symbolic links (macOS keeps /var and /tmp behind /private, and a user's cache or
            // temp directory can sit behind one). They are resolved once here and every later
            // operation uses the resolved path.
            let root = if existed {
                let link = std::fs::symlink_metadata(path)
                    .map_err(|e| DiskMiss::Refused(format!("root stat {}: {e}", path.display())))?
                    .file_type()
                    .is_symlink();
                if link {
                    let target = std::fs::read_link(path)
                        .map(|t| t.display().to_string())
                        .unwrap_or_else(|_| "an unreadable target".into());
                    return Err(DiskMiss::Refused(format!(
                        "the cache root {} is a symbolic link to {target}; name the real directory",
                        path.display()
                    )));
                }
                resolved_root(path)?
            } else {
                let parent = path.parent().ok_or_else(|| {
                    DiskMiss::Refused(format!("the cache root {} has no parent", path.display()))
                })?;
                let mut builder = std::fs::DirBuilder::new();
                builder.mode(0o700).recursive(true);
                match builder.create(parent) {
                    Err(e) if e.kind() != io::ErrorKind::AlreadyExists => {
                        return Err(DiskMiss::Refused(format!("parent creation: {e}")));
                    }
                    _ => {}
                }
                let root = resolved_root(path)?;
                std::fs::DirBuilder::new()
                    .mode(0o700)
                    .create(&root)
                    .map_err(|e| DiskMiss::Refused(format!("root creation: {e}")))?;
                // The parent's entry for the new root must be durable too.
                fsync_dir(parent)?;
                root
            };
            let path = root.as_path();
            // Verify the existing root BEFORE creating anything inside it:
            // the owner, mode and link checks name a root this process may
            // use, not one it would widen by adding directories to it.
            use std::os::unix::fs::MetadataExt;
            let owner_uid = std::fs::symlink_metadata(path)
                .map_err(|e| DiskMiss::Refused(format!("root stat: {e}")))?
                .uid();
            if existed {
                owned_dir(path, owner_uid)?;
            }
            #[cfg(target_os = "linux")]
            if owner_uid != effective_uid() {
                return Err(DiskMiss::Refused("the root belongs to another user".into()));
            }
            // recursive tolerates an existing root's fixed directories (the
            // mode applies to what this call creates; an existing directory's
            // mode is not re-asserted).
            for dir in ["objects", "entries", "staging"] {
                std::fs::DirBuilder::new()
                    .mode(0o700)
                    .recursive(true)
                    .create(path.join(dir))
                    .map_err(|e| DiskMiss::Refused(format!("directory {dir}: {e}")))?;
            }
            for dir in ["objects", "entries", "staging"] {
                owned_dir(&path.join(dir), owner_uid)?;
            }
            let marker_path = path.join("CACHE.json");
            let marker = if marker_path.exists() {
                let (file, meta) = open_owned(&marker_path, owner_uid)?;
                if meta.len() > 512 {
                    return Err(corrupt("CACHE.json exceeds 512 bytes"));
                }
                let mut bytes = Vec::with_capacity(meta.len() as usize);
                (&file)
                    .take(513)
                    .read_to_end(&mut bytes)
                    .map_err(|e| DiskMiss::Refused(format!("marker read: {e}")))?;
                if bytes.len() > 512 {
                    return Err(corrupt("CACHE.json exceeds 512 bytes"));
                }
                let m: RootMarker = serde_json::from_slice(&bytes)
                    .map_err(|_| corrupt(String::from("CACHE.json rejected")))?;
                if m.format != "fifi-kv-root" || m.format_version != 1 {
                    return Err(incompatible("CACHE.json is not fifi-kv-root v1"));
                }
                m
            } else {
                let m = RootMarker {
                    format: "fifi-kv-root".into(),
                    format_version: 1,
                    root_id: fresh_h32(b"root"),
                    credential_scope,
                    billing_engine,
                };
                let bytes = serde_json::to_vec(&m).expect("marker serialization");
                // Through staging and rename, never in place: a torn in-place
                // CACHE.json would brick the root on every later open, while
                // a crash before the rename leaves only staging junk the
                // sweeper discards and the root opens as fresh. A fresh name
                // can collide only with leftovers from a torn attempt; a new
                // name is free, so retry instead of refusing the open.
                #[cfg(unix)]
                let staged = {
                    use std::os::unix::fs::OpenOptionsExt;
                    let mut written = None;
                    for _ in 0..3 {
                        let candidate = path
                            .join("staging")
                            .join(format!("{}.json", fresh_h32(b"mark")));
                        match std::fs::OpenOptions::new()
                            .write(true)
                            .create_new(true)
                            .mode(0o600)
                            .open(&candidate)
                        {
                            Ok(mut f) => {
                                let outcome = f.write_all(&bytes).and_then(|()| f.sync_all());
                                if let Err(e) = outcome {
                                    let _ = std::fs::remove_file(&candidate);
                                    return Err(DiskMiss::Refused(format!("marker write: {e}")));
                                }
                                written = Some(candidate);
                                break;
                            }
                            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
                            Err(e) => {
                                return Err(DiskMiss::Refused(format!("marker write: {e}")));
                            }
                        }
                    }
                    written.ok_or_else(|| {
                        DiskMiss::Refused("marker staging: three name collisions".into())
                    })?
                };
                // Linked, never renamed: a rename would silently replace a
                // marker a concurrent opener just created; a link fails
                // EEXIST and this opener loses cleanly instead.
                std::fs::hard_link(&staged, &marker_path).map_err(|e| {
                    let _ = std::fs::remove_file(&staged);
                    DiskMiss::Refused(format!("marker commit: {e}"))
                })?;
                fsync_dir(path)?;
                let _ = std::fs::remove_file(&staged);
                m
            };
            if marker.credential_scope != credential_scope {
                return Err(DiskMiss::Refused(
                    "the root belongs to a different credential scope".into(),
                ));
            }
            let unreclaimed_staging = sweep_staging(path, owner_uid)?;
            Ok(Self {
                path: path.to_path_buf(),
                marker,
                owner_uid,
                #[cfg(test)]
                inject_unlink_failure: std::sync::atomic::AtomicBool::new(false),
                #[cfg(test)]
                inject_stat_failure: std::sync::atomic::AtomicBool::new(false),
                #[cfg(test)]
                inject_fsync_dir_target: std::sync::atomic::AtomicU8::new(0),
                #[cfg(test)]
                inject_partial_write_failure: std::sync::Arc::new(
                    std::sync::atomic::AtomicBool::new(false),
                ),
                #[cfg(test)]
                objects_sync_count: std::sync::atomic::AtomicU64::new(0),
                #[cfg(test)]
                entries_sync_count: std::sync::atomic::AtomicU64::new(0),
                #[cfg(test)]
                touch_entry_count: std::sync::atomic::AtomicU64::new(0),
                install_lock: std::sync::Mutex::new(()),
                unreclaimed_staging: std::sync::Mutex::new(unreclaimed_staging),
            })
        }
        #[cfg(not(unix))]
        {
            let _ = (path, credential_scope, billing_engine);
            Err(DiskMiss::Refused(
                "the disk record envelope is unix-only for now".into(),
            ))
        }
    }

    pub(crate) fn entry_path(&self, manifest_sha: &H64) -> PathBuf {
        self.path
            .join("entries")
            .join(format!("{manifest_sha}.json"))
    }

    pub(crate) fn object_path(&self, dep: &H64) -> PathBuf {
        self.path.join("objects").join(format!("{dep}.bin"))
    }

    /// Reads and parses the authoritative entry named by the manifest
    /// digest, refusing before any payload interpretation when the
    /// envelope is not one this build implements.
    pub(crate) fn read_entry(&self, manifest_sha: &H64) -> Result<Manifest, DiskMiss> {
        let path = self.entry_path(manifest_sha);
        let (file, meta) = open_owned(&path, self.owner_uid)?;
        if !meta.is_file() || meta.len() > MANIFEST_BYTE_CAP {
            return Err(corrupt(format!(
                "manifest is {} bytes, over the {MANIFEST_BYTE_CAP} cap; rejected before parsing",
                meta.len()
            )));
        }
        let mut bytes = Vec::with_capacity(meta.len() as usize);
        (&file)
            .take(MANIFEST_BYTE_CAP + 1)
            .read_to_end(&mut bytes)
            .map_err(|e| DiskMiss::Refused(format!("entry read: {e}")))?;
        let manifest = Manifest::parse(&bytes)?;
        if sha256(&bytes) != manifest_sha.0 {
            return Err(corrupt(
                "the entry file name does not match the manifest bytes",
            ));
        }
        if manifest.credential_scope != self.marker.credential_scope {
            return Err(DiskMiss::Refused(
                "the entry belongs to a different credential scope".into(),
            ));
        }
        Ok(manifest)
    }
}

fn fsync_dir(dir: &Path) -> Result<(), DiskMiss> {
    fsync_dir_mode(dir, false)
}

fn fsync_dir_mode(dir: &Path, defer_full_flush: bool) -> Result<(), DiskMiss> {
    #[cfg(unix)]
    {
        std::fs::File::open(dir)
            .and_then(|f| {
                #[cfg(target_vendor = "apple")]
                if defer_full_flush {
                    return rustix::fs::fsync(&f).map_err(std::io::Error::from);
                }
                let _ = defer_full_flush;
                f.sync_all()
            })
            .map_err(|e| DiskMiss::Refused(format!("directory sync failed: {e}")))
    }
    #[cfg(not(unix))]
    {
        let _ = (dir, defer_full_flush);
        Ok(())
    }
}

fn dir_tree_bytes(dir: &Path) -> Result<u64, DiskMiss> {
    let mut total = 0u64;
    let listing =
        std::fs::read_dir(dir).map_err(|e| DiskMiss::Refused(format!("dir scan: {e}")))?;
    for item in listing {
        let item = item.map_err(|e| DiskMiss::Refused(format!("dir scan: {e}")))?;
        let meta = std::fs::symlink_metadata(item.path())
            .map_err(|e| DiskMiss::Refused(format!("dir stat: {e}")))?;
        if meta.is_dir() {
            total = total.saturating_add(dir_tree_bytes(&item.path())?);
        } else {
            total = total.saturating_add(meta.len().max(1));
        }
    }
    Ok(total.max(SECTOR))
}

/// A fresh staging transaction id: an H32 of the payload identity, wall
/// clock and process — unique per attempt, carrying no user text.
fn fresh_h32(seed: &[u8]) -> H32 {
    use std::time::{SystemTime, UNIX_EPOCH};
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let mut buf = seed.to_vec();
    buf.extend_from_slice(&nanos.to_le_bytes());
    buf.extend_from_slice(&std::process::id().to_le_bytes());
    buf.extend_from_slice(
        &std::sync::atomic::AtomicU64::fetch_add(
            &STAGING_COUNTER,
            1,
            std::sync::atomic::Ordering::Relaxed,
        )
        .to_le_bytes(),
    );
    let mut id = [0u8; 16];
    id.copy_from_slice(&sha256(&buf)[..16]);
    H32::from_digest(id)
}

static STAGING_COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The payloads one save wants to publish, keyed by dependency id.
#[cfg(test)]
pub(crate) struct PendingObject<'a> {
    pub(crate) id: H64,
    pub(crate) bytes: &'a [u8],
}

/// Publishes one entry in exact order. Stage and fsync every object, then check the complete bytes
/// against the manifest. Install each object under its content name without replacing anything,
/// then fsync `objects/`. Stage and fsync the manifest, rename the manifest into `entries/`, then
/// fsync both directories. Any error abandons the save: staging is discarded, never resumed,
/// and nothing under `entries/` is ever overwritten in place. Test-only write path: no lease, no
/// accounting, and the name says so. A production root is never written through this entry point.
/// After the wiring lands, the accounted writer is a separate function.
#[cfg(test)]
pub(crate) fn write_entry_unaccounted(
    root: &DiskRoot,
    manifest: &Manifest,
    objects: &[PendingObject<'_>],
) -> Result<H64, DiskMiss> {
    if objects.len() != manifest.dependencies.len() {
        return Err(corrupt(
            "the save carries a different object count than the manifest",
        ));
    }
    for dep in &manifest.dependencies {
        if dep.billing_engine != root.marker.billing_engine {
            return Err(DiskMiss::Refused(
                "a dependency is billed to a different engine than the root".into(),
            ));
        }
    }
    // The save validates exactly what its own reader will, before any
    // file moves: a manifest this build would reject must never reach
    // entries/, and an entry billed under another credential scope never
    // adopts this root (the read path enforces the same rule).
    manifest.check()?;
    if Manifest::parse(&manifest.canonical_bytes())? != *manifest {
        return Err(corrupt(
            "the manifest does not survive its canonical round trip",
        ));
    }
    if manifest.credential_scope != root.marker.credential_scope {
        return Err(DiskMiss::Refused(
            "the entry belongs to a different credential scope than the root".into(),
        ));
    }
    // Stage and fsync per object, then one objects/ sync after all installs.
    // Index by content digest for large saves so lookup stays O(D + O).
    let object_map = (objects.len() > 8).then(|| {
        let mut map = std::collections::HashMap::with_capacity(objects.len());
        for obj in objects {
            map.entry(obj.id.0).or_insert(obj);
        }
        map
    });
    for dep in &manifest.dependencies {
        let obj = match &object_map {
            Some(map) => map.get(&dep.id.0).copied(),
            None => objects.iter().find(|o| o.id == dep.id),
        };
        let Some(obj) = obj else {
            return Err(corrupt(format!(
                "payload for dependency {} is missing from the save",
                dep.id
            )));
        };
        if obj.bytes.len() as u64 != dep.file_bytes {
            return Err(corrupt(format!(
                "dependency {} carries {} bytes, the manifest says {}",
                dep.id,
                obj.bytes.len(),
                dep.file_bytes
            )));
        }
        let sha = sha256(obj.bytes);
        if sha != dep.id.0 {
            return Err(corrupt(format!(
                "dependency {}'s bytes do not hash to its name",
                dep.id
            )));
        }
        let crc = H8::from_digest(crc32c(obj.bytes).to_be_bytes());
        if crc != dep.crc32c {
            return Err(corrupt(format!(
                "dependency {}'s CRC32C does not match the manifest",
                dep.id
            )));
        }
        let installed = root.object_path(&dep.id);
        if regular_file(&installed, root.owner_uid)?.is_some() {
            // Content-addressed: an existing file with this name either
            // holds the same bytes (validated before reuse) or the root
            // is corrupt.
            verify_object_bytes(
                &installed,
                &dep.id,
                dep.file_bytes,
                dep.crc32c,
                root.owner_uid,
            )?;
            continue;
        }
        let staging = root
            .path
            .join("staging")
            .join(format!("{}.part", fresh_h32(b"obj")));
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .mode(0o600)
                .open(&staging)
                .and_then(|mut f| {
                    f.write_all(obj.bytes)?;
                    f.sync_all()
                })
                .map_err(|e| {
                    // A failed write leaves a partial file behind: staging
                    // must be empty after any failure, not only success.
                    let _ = std::fs::remove_file(&staging);
                    DiskMiss::Refused(format!("staging write: {e}"))
                })?;
        }
        // No-replace install: a hard link makes the content name durable
        // atomically and fails EEXIST instead of clobbering a racing twin.
        match std::fs::hard_link(&staging, &installed) {
            Ok(()) => {}
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {
                let _ = std::fs::remove_file(&staging);
                verify_object_bytes(
                    &installed,
                    &dep.id,
                    dep.file_bytes,
                    dep.crc32c,
                    root.owner_uid,
                )?;
                continue;
            }
            Err(e) => {
                let _ = std::fs::remove_file(&staging);
                return Err(DiskMiss::Refused(format!("object install: {e}")));
            }
        }
        let _ = std::fs::remove_file(&staging);
    }
    fsync_dir(&root.path.join("objects"))?;
    // The manifest in staging, fsynced, then renamed into place; both directories are synced.
    root.stage_and_rename(&manifest.canonical_bytes())
}

/// Completes or discards interrupted installs. A crash between an object's hard link and its
/// staging unlink leaves the content name with two links plus a dead `.part`. Anything else in
/// `staging/` is a write that never reached its link. Each leftover is unlinked from staging only,
/// never from `objects/`. Thus the content name returns to one link, and the root reopens instead
/// of wedging behind the single-link rule.
///
/// A second opener while a first is writing ABORTS the first's live save. This sweep unlinks the
/// first writer's in-flight staging file. Thus the first writer's install or rename fails, and the
/// save is refused. One writer per root at a time is the contract until the lease machinery lands.
fn sweep_staging(
    path: &Path,
    owner_uid: u32,
) -> Result<std::collections::HashMap<PathBuf, u64>, DiskMiss> {
    use std::os::unix::fs::{MetadataExt, PermissionsExt};
    let mut unreclaimed = std::collections::HashMap::new();
    for entry in std::fs::read_dir(path.join("staging"))
        .map_err(|e| DiskMiss::Refused(format!("staging sweep: {e}")))?
    {
        let entry = entry.map_err(|e| DiskMiss::Refused(format!("staging sweep: {e}")))?;
        let meta = entry
            .metadata()
            .map_err(|e| DiskMiss::Refused(format!("staging sweep: {e}")))?;
        if !meta.is_file() || meta.uid() != owner_uid || meta.permissions().mode() & 0o077 != 0 {
            return Err(corrupt("staging holds a file this root does not own"));
        }
        let file_path = entry.path();
        #[cfg(test)]
        let inject_fail = TEST_INJECT_UNLINK_FAILURE.with(|cell| cell.get());
        #[cfg(not(test))]
        let inject_fail = false;
        let unlinked = if inject_fail {
            false
        } else {
            match std::fs::remove_file(&file_path) {
                Ok(()) => true,
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => true,
                Err(_) => false,
            }
        };
        if !unlinked {
            unreclaimed.insert(file_path, meta.len());
        }
    }
    Ok(unreclaimed)
}

/// Opens one file of the root with `O_NOFOLLOW`, and checks uid, mode, link count, and regularity
/// on the open descriptor. Returns both the file and that checked `Metadata` so callers avoid a
/// redundant `fstat(2)` syscall. A path check cannot give this guarantee. A plain `File::open`
/// follows a symlink swapped in after the path check.
fn open_owned(path: &Path, owner_uid: u32) -> Result<(std::fs::File, std::fs::Metadata), DiskMiss> {
    open_owned_with(path, owner_uid, OFlags::NOFOLLOW)
}

/// `open_owned` with `O_DIRECT` (Linux) or `F_NOCACHE` (Apple with `!allow_page_cache`).
fn open_owned_read(
    path: &Path,
    owner_uid: u32,
    allow_page_cache: bool,
) -> Result<(std::fs::File, std::fs::Metadata), DiskMiss> {
    #[cfg(target_os = "linux")]
    let flags = {
        let _ = allow_page_cache;
        OFlags::NOFOLLOW | OFlags::DIRECT
    };
    #[cfg(not(target_os = "linux"))]
    let flags = OFlags::NOFOLLOW;
    let (file, meta) = open_owned_with(path, owner_uid, flags)?;
    #[cfg(target_vendor = "apple")]
    if !allow_page_cache {
        rustix::fs::fcntl_nocache(&file, true)
            .map_err(|e| DiskMiss::Refused(format!("turning data caching off: {e}")))?;
    }
    #[cfg(not(target_vendor = "apple"))]
    let _ = allow_page_cache;
    Ok((file, meta))
}

/// `open_owned` with `O_DIRECT` added for the ring readers: the same
/// descriptor rule, and the alignment the ring needs. The flag values come
/// from rustix, which carries the per-arch Linux tables — the literal values
/// differ between x86_64 and aarch64.
fn open_owned_direct(
    path: &Path,
    owner_uid: u32,
) -> Result<(std::fs::File, std::fs::Metadata), DiskMiss> {
    open_owned_read(path, owner_uid, false)
}

/// Returns the byte length of the contiguous OS-page-cache-resident prefix starting at offset `0`
/// using `mincore(2)` without triggering disk I/O or kernel readahead. Failing closed to `0`
/// avoids Linux `preadv2(RWF_NOWAIT)` phantom readahead observed on cold and partial misses
/// (`131,072 B` on `ext4`, `1–2 MiB` on `btrfs` on Linux 6.17).
#[cfg(all(target_os = "linux", not(target_os = "android")))]
fn resident_prefix_bytes(file: &std::fs::File, file_len: u64) -> u64 {
    const SC_PAGESIZE: core::ffi::c_int = 30;
    #[allow(
        unsafe_code,
        reason = "Linux mincore queries page residency without RWF_NOWAIT phantom readahead"
    )]
    unsafe extern "C" {
        fn sysconf(name: core::ffi::c_int) -> core::ffi::c_long;
        fn mincore(addr: *mut core::ffi::c_void, length: usize, vec: *mut u8) -> core::ffi::c_int;
    }
    let Ok(len) = usize::try_from(file_len) else {
        return 0;
    };
    if len == 0 {
        return 0;
    }
    // SAFETY: `sysconf(_SC_PAGESIZE)` reads a process-static constant with no side effects.
    #[allow(unsafe_code, reason = "queries OS page size for mincore vector sizing")]
    let page_size = unsafe { sysconf(SC_PAGESIZE) };
    let Some(page_size) = usize::try_from(page_size)
        .ok()
        .filter(|&n| n >= 4096 && n.is_power_of_two())
    else {
        return 0;
    };
    // SAFETY: `file` is an owned regular descriptor verified to have length `file_len`; the
    // mapping is read-only and never dereferenced (passed strictly to `mincore`, then unmapped
    // on drop), so concurrent truncation cannot fault.
    #[allow(
        unsafe_code,
        reason = "read-only mapping never dereferenced; solely queried by mincore"
    )]
    let Ok(map) = (unsafe { memmap2::MmapOptions::new().len(len).map(file) }) else {
        return 0;
    };
    let pages = len.div_ceil(page_size);
    let mut vec = vec![0u8; pages];
    // SAFETY: `map.as_ptr()` is page-aligned and spans `len` bytes, and `vec` holds
    // `ceil(len / page_size)` writable bytes as required by Linux `mincore(2)`.
    #[allow(
        unsafe_code,
        reason = "map spans len page-aligned bytes and vec holds ceil(len/page_size) bytes"
    )]
    let rc = unsafe {
        mincore(
            map.as_ptr() as *mut core::ffi::c_void,
            len,
            vec.as_mut_ptr(),
        )
    };
    drop(map);
    if rc != 0 {
        return 0;
    }
    let first_missing = vec.iter().position(|&b| (b & 1) == 0).unwrap_or(pages);
    ((first_missing as u64).saturating_mul(page_size as u64)).min(file_len)
}

/// Reads already-resident OS page-cache bytes into `dst`. Callers on Linux guard offsets with
/// [`resident_prefix_bytes`] first so cold/partial misses never trigger kernel readahead. Returns
/// `Ok(n)`, where `n < dst.len()` signals a cache miss (`EAGAIN`/`EWOULDBLOCK`/`EOPNOTSUPP`
/// or `EINVAL`). Thus the caller can fall back to `O_DIRECT` from `offset + n`.
#[cfg(all(target_os = "linux", not(target_os = "android")))]
fn try_preadv2_nowait_exact(
    file: &std::fs::File,
    dst: &mut [u8],
    offset: u64,
) -> std::io::Result<usize> {
    let mut filled = 0usize;
    while filled < dst.len() {
        let mut iov = [std::io::IoSliceMut::new(&mut dst[filled..])];
        match rustix::io::preadv2(
            file,
            &mut iov,
            offset.saturating_add(filled as u64),
            rustix::io::ReadWriteFlags::NOWAIT,
        ) {
            Ok(0) => break,
            Ok(n) => filled += n,
            Err(rustix::io::Errno::INTR) => continue,
            Err(
                rustix::io::Errno::AGAIN
                | rustix::io::Errno::OPNOTSUPP
                | rustix::io::Errno::INVAL
                | rustix::io::Errno::NOSYS,
            ) => break,
            Err(err) => return Err(std::io::Error::from(err)),
        }
    }
    Ok(filled)
}

/// Test support: whether `read_object_verified_direct_buffered_impl` passes its Linux declines.
/// It asks the kernel the reader's two questions: the whole object is resident, and a `NOWAIT` read
/// returns it in full.
#[cfg(all(test, target_os = "linux", not(target_os = "android")))]
pub(crate) fn direct_fast_path_served(file: &std::fs::File, file_len: u64) -> bool {
    let Ok(len) = usize::try_from(file_len) else {
        return false;
    };
    let mut probe = vec![0u8; len];
    resident_prefix_bytes(file, file_len) == file_len
        && try_preadv2_nowait_exact(file, &mut probe, 0).ok() == Some(len)
}

fn open_owned_with(
    path: &Path,
    owner_uid: u32,
    flags: OFlags,
) -> Result<(std::fs::File, std::fs::Metadata), DiskMiss> {
    use std::os::unix::fs::OpenOptionsExt;
    let file = std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(flags.bits() as i32)
        .open(path)
        .map_err(|e| match e.kind() {
            io::ErrorKind::NotFound => DiskMiss::Absent,
            _ => DiskMiss::Refused(String::from("open refused")),
        })?;
    use std::os::unix::fs::{MetadataExt, PermissionsExt};
    let meta = file
        .metadata()
        .map_err(|e| DiskMiss::Refused(format!("descriptor stat: {e}")))?;
    if !meta.is_file()
        || meta.nlink() != 1
        || meta.uid() != owner_uid
        || meta.permissions().mode() & 0o077 != 0
    {
        return Err(corrupt(String::from(
            "a file of the root is not a regular single-link owner-only file",
        )));
    }
    Ok((file, meta))
}

/// The file is a regular single-link owner-only file (`None` on absence). Symlinks, special files,
/// group or other access bits, extra links, and foreign owners are refused before opening.
fn regular_file(path: &Path, owner_uid: u32) -> Result<Option<()>, DiskMiss> {
    match std::fs::symlink_metadata(path) {
        Ok(meta) => {
            use std::os::unix::fs::{MetadataExt, PermissionsExt};
            if !meta.is_file()
                || meta.nlink() != 1
                || meta.uid() != owner_uid
                || meta.permissions().mode() & 0o077 != 0
            {
                return Err(corrupt(
                    "a file of the root is not a regular single-link owner-only file",
                ));
            }
            Ok(Some(()))
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(DiskMiss::Refused(format!("file stat: {e}"))),
    }
}

/// A directory this credential owns alone: not a symlink, no group or other access bits, owned by
/// `owner_uid`. The effective uid, read from the kernel's own entry for this process. Returns
/// `u32::MAX` on read failure, so any owner comparison refuses.
#[cfg(target_os = "linux")]
pub(crate) fn effective_uid() -> u32 {
    use std::os::unix::fs::MetadataExt;
    std::fs::metadata("/proc/self")
        .map(|meta| meta.uid())
        .unwrap_or(u32::MAX)
}

fn owned_dir(path: &Path, owner_uid: u32) -> Result<(), DiskMiss> {
    use std::os::unix::fs::{MetadataExt, PermissionsExt};
    let meta = std::fs::symlink_metadata(path)
        .map_err(|e| DiskMiss::Refused(format!("directory stat: {e}")))?;
    if !meta.is_dir() || meta.uid() != owner_uid || meta.permissions().mode() & 0o077 != 0 {
        return Err(DiskMiss::Refused(
            "a directory of the root is not owner-only".into(),
        ));
    }
    Ok(())
}

/// Minimum object size that overlaps `read` + CRC32C against a `FastSha256` worker.
const VERIFY_PARALLEL_MIN_BYTES: u64 = 1 << 20;
/// Stack buffer size for small objects and fallback serial checking.
const VERIFY_SERIAL_CHUNK_BYTES: usize = 64 * 1024;
/// L2-resident ping-pong buffer size for parallel object checking.
const VERIFY_PARALLEL_CHUNK_BYTES: usize = 256 << 10;

fn verify_object_bytes_serial(
    file: &std::fs::File,
    id: &H64,
    file_bytes: u64,
    crc: H8,
) -> Result<(), DiskMiss> {
    let mut reader = file.take(file_bytes.saturating_add(1));
    let mut buf = [0u8; VERIFY_SERIAL_CHUNK_BYTES];
    let mut hasher = crate::digest::FastSha256::new();
    let mut crc_state = 0xffff_ffff;
    let mut seen: u64 = 0;
    loop {
        let n = match reader.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(DiskMiss::Refused(format!("object read: {e}"))),
        };
        seen = seen.saturating_add(n as u64);
        if seen > file_bytes {
            return Err(corrupt(format!(
                "installed object {} fails its length, hash or CRC",
                id
            )));
        }
        let chunk = &buf[..n];
        hasher.update(chunk);
        crc_state = crc32c_resume(crc_state, chunk);
    }
    if seen != file_bytes
        || hasher.finalize() != id.0
        || H8::from_digest((crc32c_resume(crc_state, &[]) ^ 0xffff_ffff).to_be_bytes()) != crc
    {
        return Err(corrupt(format!(
            "installed object {} fails its length, hash or CRC",
            id
        )));
    }
    Ok(())
}

fn verify_object_bytes_parallel(
    file: &std::fs::File,
    id: &H64,
    file_bytes: u64,
    crc: H8,
) -> Result<(), DiskMiss> {
    let (Ok(mut buf), Ok(spare)) = (
        crate::alloc_zeroed_bytes("disk_store verify buffer A", VERIFY_PARALLEL_CHUNK_BYTES),
        crate::alloc_zeroed_bytes("disk_store verify buffer B", VERIFY_PARALLEL_CHUNK_BYTES),
    ) else {
        return verify_object_bytes_serial(file, id, file_bytes, crc);
    };
    let (tx, rx) = std::sync::mpsc::sync_channel::<(Vec<u8>, usize)>(1);
    let (ret_tx, ret_rx) = std::sync::mpsc::sync_channel::<Vec<u8>>(1);
    let _ = ret_tx.send(spare);
    let worker = match std::thread::Builder::new()
        .name("disk-verify-sha".into())
        .spawn(move || {
            let mut hasher = crate::digest::FastSha256::new();
            while let Ok((chunk, n)) = rx.recv() {
                hasher.update(&chunk[..n]);
                if ret_tx.send(chunk).is_err() {
                    break;
                }
            }
            hasher.finalize()
        }) {
        Ok(handle) => handle,
        Err(_) => {
            drop((buf, tx, ret_rx));
            return verify_object_bytes_serial(file, id, file_bytes, crc);
        }
    };
    let mut reader = file.take(file_bytes.saturating_add(1));
    let mut crc_state = 0xffff_ffff;
    let mut seen: u64 = 0;
    let loop_res: Result<(), DiskMiss> = loop {
        let n = match reader.read(&mut buf) {
            Ok(0) => break Ok(()),
            Ok(n) => n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => break Err(DiskMiss::Refused(format!("object read: {e}"))),
        };
        seen = seen.saturating_add(n as u64);
        if seen > file_bytes {
            break Err(corrupt(format!(
                "installed object {} fails its length, hash or CRC",
                id
            )));
        }
        crc_state = crc32c_resume(crc_state, &buf[..n]);
        if tx.send((buf, n)).is_err() {
            break Err(DiskMiss::Refused("sha256 verify worker closed".into()));
        }
        buf = match ret_rx.recv() {
            Ok(next) => next,
            Err(_) => break Err(DiskMiss::Refused("sha256 verify worker closed".into())),
        };
    };
    drop(tx);
    let digest = worker
        .join()
        .map_err(|_| DiskMiss::Refused("sha256 verify worker panicked".into()))?;
    loop_res?;
    if seen != file_bytes
        || digest != id.0
        || H8::from_digest((crc32c_resume(crc_state, &[]) ^ 0xffff_ffff).to_be_bytes()) != crc
    {
        return Err(corrupt(format!(
            "installed object {} fails its length, hash or CRC",
            id
        )));
    }
    Ok(())
}

#[cfg(unix)]
type VerifyStamp = LiveFileStamp;
#[cfg(not(unix))]
type VerifyStamp = ();
#[cfg(unix)]
type FinishStamp = Option<LiveFileStamp>;
#[cfg(not(unix))]
type FinishStamp = ();

#[cfg(unix)]
fn installed_file_stamp(path: &Path, expected_len: u64) -> Option<LiveFileStamp> {
    std::fs::symlink_metadata(path)
        .ok()
        .filter(|m| m.is_file() && m.len() == expected_len)
        .map(|m| file_stamp(&m))
}

fn verify_stamp_to_finish(stamp: VerifyStamp) -> FinishStamp {
    #[cfg(unix)]
    {
        Some(stamp)
    }
    #[cfg(not(unix))]
    {
        stamp
    }
}

fn repair_object_under_lock(
    root: &DiskRoot,
    staged: &Path,
    installed: &Path,
    expected_len: u64,
    capture_stamp: bool,
) -> Result<FinishStamp, DiskMiss> {
    let _guard = root.install_lock.lock().unwrap_or_else(|e| e.into_inner());
    std::fs::rename(staged, installed)
        .map_err(|e| DiskMiss::Refused(format!("object repair rename: {e}")))?;
    Ok(installed_stamp_after_write(
        installed,
        expected_len,
        capture_stamp,
    ))
}

fn installed_stamp_after_write(path: &Path, expected_len: u64, capture_stamp: bool) -> FinishStamp {
    #[cfg(unix)]
    {
        capture_stamp
            .then(|| installed_file_stamp(path, expected_len))
            .flatten()
    }
    #[cfg(not(unix))]
    {
        let _ = (path, expected_len, capture_stamp);
    }
}

fn verify_object_bytes_stamped(
    path: &Path,
    id: &H64,
    file_bytes: u64,
    crc: H8,
    owner_uid: u32,
) -> Result<VerifyStamp, DiskMiss> {
    let (file, meta) = open_owned(path, owner_uid)?;
    if meta.len() != file_bytes {
        return Err(corrupt(format!(
            "installed object {} is {} bytes on disk, the manifest says {file_bytes}",
            id,
            meta.len()
        )));
    }
    #[cfg(unix)]
    let stamp = file_stamp(&meta);
    #[cfg(not(unix))]
    let stamp = ();
    if file_bytes >= VERIFY_PARALLEL_MIN_BYTES {
        verify_object_bytes_parallel(&file, id, file_bytes, crc)?;
    } else {
        verify_object_bytes_serial(&file, id, file_bytes, crc)?;
    }
    Ok(stamp)
}

/// Checks exact length, SHA-256, and CRC32C of an installed object file in one pass.
/// Objects at or above 1 MiB overlap `read` and CRC32C with a SHA-256 worker thread.
#[cfg(test)]
fn verify_object_bytes(
    path: &Path,
    id: &H64,
    file_bytes: u64,
    crc: H8,
    owner_uid: u32,
) -> Result<(), DiskMiss> {
    verify_object_bytes_stamped(path, id, file_bytes, crc, owner_uid).map(|_| ())
}

/// Stages the exact wanted bytes of one dependency into a ring slot via the shared O_DIRECT reader,
/// and returns their offset inside the slot. The bytes are NOT identity-checked here. The
/// manifest's hash and CRC32C cover the whole file, so a span cannot be checked in isolation.
/// Callers treat what lands in the slot as unchecked until the owning restore path checks the state
/// it builds from those bytes. Padding beyond EOF is tolerated. The wanted span is not. The open
/// itself carries the shape check on the descriptor: regular, single-link, owner-only, no symlink.
/// A file shorter than the manifest says is `Corrupt`.
pub(crate) fn read_unverified_span(
    root: &DiskRoot,
    dep: &Dependency,
    file_offset: u64,
    len: u64,
    ring: &mut ODirectRing,
    slot: Slot,
    stage_offset: u64,
) -> Result<u64, DiskMiss> {
    // A hand-built Dependency never passed the manifest parser, so the
    // byte cap is re-asserted here before aligned_span can see the value.
    if dep.file_bytes == 0 || dep.file_bytes > OBJECT_BYTE_MAX {
        return Err(corrupt(format!(
            "dependency {} is {} bytes, outside 1..={OBJECT_BYTE_MAX}",
            dep.id, dep.file_bytes
        )));
    }
    let end = file_offset
        .checked_add(len)
        .filter(|&e| e <= dep.file_bytes);
    if len == 0 || end.is_none() {
        return Err(corrupt(format!(
            "the requested span escapes dependency {} ({} bytes)",
            dep.id, dep.file_bytes
        )));
    }
    let path = root.object_path(&dep.id);
    let (file, meta) = open_owned_direct(&path, root.owner_uid)?;
    let actual_len = meta.len();
    if actual_len < dep.file_bytes {
        return Err(corrupt(format!(
            "object {} is {actual_len} bytes on disk, the manifest says {} — truncated",
            dep.id, dep.file_bytes
        )));
    }
    ring.stage_span(&file, file_offset, len, slot, stage_offset)
        .map_err(|e| DiskMiss::Refused(format!("ring stage: {e}")))
}

/// Receives the chunks of an object as `(offset, bytes)` while it is read.
pub(crate) type ChunkSink<'a> = dyn FnMut(u64, &[u8]) -> Result<(), DiskMiss> + 'a;

/// The files of one directory the root recognises as `(id, modified time, bytes)`, and the number
/// of items it does not.
pub(crate) type Listing = (Vec<(H64, std::time::SystemTime, u64)>, usize);
pub(crate) type DetailedListing = (
    Vec<(H64, std::time::SystemTime, u64)>,
    usize,
    u64,
    Vec<(PathBuf, u64)>,
);

/// Checks one dependency end-to-end through the O_DIRECT ring, the same read path a restore will
/// use. Streams the dependency's exact bytes in sector-sized chunks and checks SHA256 and CRC32C
/// against the manifest. A flipped bit is a typed `Corrupt` miss, decided before any caller
/// interprets the payload.
pub(crate) fn verify_dependency(
    root: &DiskRoot,
    dep: &Dependency,
    ring: &mut ODirectRing,
    slot: Slot,
) -> Result<(), DiskMiss> {
    read_object_verified(root, dep, ring, slot, &mut |_, _| Ok(()))
}

/// [`verify_dependency`] that also hands every chunk to `sink` as `(offset, bytes)` in file order.
/// The sink sees bytes before the whole-file hash and CRC32C are checked. So the bytes received are
/// unchecked until this function returns `Ok`. A caller that stages the bytes somewhere must
/// discard them on any `Err` and may use them only after `Ok`.
pub(crate) fn read_object_verified(
    root: &DiskRoot,
    dep: &Dependency,
    ring: &mut ODirectRing,
    slot: Slot,
    sink: &mut ChunkSink<'_>,
) -> Result<(), DiskMiss> {
    read_object_verified_pipelined(root, dep, ring, slot, None, sink)
}

/// Like [`read_object_verified`], optionally double-buffering `stage_span` across a second
/// ring slot so the next chunk's `O_DIRECT` read overlaps with SHA-256, CRC32C, and `sink`.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn read_object_verified_pipelined(
    root: &DiskRoot,
    dep: &Dependency,
    ring: &mut ODirectRing,
    slot: Slot,
    prefetch: Option<(&mut ODirectRing, Slot)>,
    sink: &mut ChunkSink<'_>,
) -> Result<(), DiskMiss> {
    read_object_verified_pipelined_with_mode(root, dep, ring, slot, prefetch, false, sink)
}

/// Open-fd file identity used to guard opt-in live-process `CRC32C`-only re-reads.
#[cfg(unix)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct LiveFileStamp {
    dev: u64,
    ino: u64,
    size: u64,
    mtime_sec: i64,
    mtime_nsec: i64,
    ctime_sec: i64,
    ctime_nsec: i64,
}

#[cfg(unix)]
pub(crate) fn file_stamp(meta: &std::fs::Metadata) -> LiveFileStamp {
    use std::os::unix::fs::MetadataExt;
    LiveFileStamp {
        dev: meta.dev(),
        ino: meta.ino(),
        size: meta.len(),
        mtime_sec: meta.mtime(),
        mtime_nsec: meta.mtime_nsec(),
        ctime_sec: meta.ctime(),
        ctime_nsec: meta.ctime_nsec(),
    }
}

/// Result metadata returned by [`read_object_verified_direct_buffered_with_stamp`].
#[cfg(unix)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DirectReadStamp {
    pub(crate) stamp: LiveFileStamp,
    pub(crate) crc_only: bool,
}

/// Shared implementation behind [`read_object_verified_direct_buffered`] and
/// [`read_object_verified_direct_buffered_with_stamp`].
#[cfg(unix)]
fn read_object_verified_direct_buffered_impl(
    root: &DiskRoot,
    dep: &Dependency,
    dst: &mut [u8],
    expected_stamp: Option<LiveFileStamp>,
    should_stop: impl Fn() -> bool,
) -> Result<Option<DirectReadStamp>, DiskMiss> {
    if dep.file_bytes == 0 || dep.file_bytes > OBJECT_BYTE_MAX {
        return Err(corrupt(format!(
            "dependency {} is {} bytes, outside 1..={OBJECT_BYTE_MAX}",
            dep.id, dep.file_bytes
        )));
    }
    if dst.len() as u64 != dep.file_bytes {
        return Err(DiskMiss::Refused(format!(
            "direct read buffer for {} is {} bytes, expected {}",
            dep.id,
            dst.len(),
            dep.file_bytes
        )));
    }
    let path = root.object_path(&dep.id);
    let (file, meta) = open_owned(&path, root.owner_uid)?;
    if meta.len() != dep.file_bytes {
        return Err(corrupt(format!(
            "object {} is {} bytes on disk, the manifest says {} — truncated or padded",
            dep.id,
            meta.len(),
            dep.file_bytes
        )));
    }
    if should_stop() {
        return Err(DiskMiss::Refused("the read was stopped".into()));
    }
    #[cfg(all(target_os = "linux", not(target_os = "android")))]
    if resident_prefix_bytes(&file, dep.file_bytes) < dep.file_bytes {
        return Ok(None);
    }
    let stamp = file_stamp(&meta);
    let crc_only = expected_stamp.is_some_and(|exp| exp == stamp);
    // Measured L2 sweet spot across Zen 4 (`1 MiB`/core: btrfs `+6.35%`, ext4 `+14.04%` vs 512 KiB)
    // and M4 Max (`16 MiB` shared: `+0.48%` vs 512 KiB, `+7.94%` vs 8 MiB).
    const DIRECT_VERIFY_CHUNK: usize = 256 << 10;
    let mut hasher = (!crc_only).then(crate::digest::FastSha256::new);
    let mut crc_state = 0xffff_ffff;
    let mut done = 0usize;
    while done < dst.len() {
        if should_stop() {
            return Err(DiskMiss::Refused("the read was stopped".into()));
        }
        let end = (done + DIRECT_VERIFY_CHUNK).min(dst.len());
        let slice = &mut dst[done..end];
        #[cfg(all(target_os = "linux", not(target_os = "android")))]
        let got = try_preadv2_nowait_exact(&file, slice, done as u64)
            .map_err(|e| DiskMiss::Refused(format!("object read: {e}")))?;
        #[cfg(not(all(target_os = "linux", not(target_os = "android"))))]
        let got = crate::weights::expert_store::pread_at_most(&file, slice, done as u64)
            .map_err(|e| DiskMiss::Refused(format!("object read: {e}")))?;
        if got < slice.len() {
            #[cfg(all(target_os = "linux", not(target_os = "android")))]
            return Ok(None);
            #[cfg(not(all(target_os = "linux", not(target_os = "android"))))]
            return Err(corrupt(format!(
                "object {} ended after {} bytes, the manifest says {} — truncated",
                dep.id,
                done + got,
                dep.file_bytes
            )));
        }
        if let Some(h) = hasher.as_mut() {
            h.update(slice);
        }
        crc_state = crc32c_resume(crc_state, slice);
        done = end;
    }
    let crc_ok = (crc32c_resume(crc_state, &[]) ^ 0xffff_ffff) == u32::from_be_bytes(dep.crc32c.0);
    let sha_ok = hasher.is_none_or(|h| h.finalize()[..] == dep.id.0);
    if !sha_ok || !crc_ok {
        return Err(corrupt(format!(
            "object {} fails its hash or CRC32C on read-back",
            dep.id
        )));
    }
    Ok(Some(DirectReadStamp { stamp, crc_only }))
}

/// Fast-path checked buffered read straight into a caller-owned full-object destination buffer,
/// bypassing the staging `ODirectRing` copy and per-chunk `std::thread::scope` sink hop.
///
/// Opens with [`open_owned`] (keeps `O_NOFOLLOW`, regularity, single-link, and owner-only checks).
/// On Linux, it skips `O_DIRECT`. On Apple, it skips `F_NOCACHE`.
/// On Linux, it checks [`resident_prefix_bytes`] first and returns `Ok(false)` on a cold or partial
/// miss so `preadv2(RWF_NOWAIT)` avoids kernel readahead. It reads resident bytes in L2-hot
/// 256 KiB slices. On non-Linux targets, it reads directly via `pread_at_most`. It applies the same
/// size bounds, stop check, and SHA-256 + CRC32C checks as
/// [`read_object_verified_pipelined_with_mode`].
pub(crate) fn read_object_verified_direct_buffered(
    root: &DiskRoot,
    dep: &Dependency,
    dst: &mut [u8],
    should_stop: impl Fn() -> bool,
) -> Result<bool, DiskMiss> {
    read_object_verified_direct_buffered_impl(root, dep, dst, None, should_stop)
        .map(|res| res.is_some())
}

/// Opt-in stamp-guarded counterpart of [`read_object_verified_direct_buffered`].
///
/// Always enforces `open_owned` (`O_NOFOLLOW`, regular, single-link, owner-only), exact file
/// length, cooperative stop checks, and full hardware `CRC32C`. On Linux this checks
/// [`resident_prefix_bytes`] first and returns `Ok(None)` on any cold or partial miss
/// so `preadv2(RWF_NOWAIT)` never triggers kernel readahead. Skips `SHA-256` solely on a match
/// between `expected_stamp` and the open descriptor's
/// `(dev, ino, size, mtime_sec, mtime_nsec, ctime_sec, ctime_nsec)`. Any cold open, external touch,
/// chmod, inode swap, or size change transparently falls back to full `SHA-256 + CRC32C`.
#[cfg(unix)]
pub(crate) fn read_object_verified_direct_buffered_with_stamp(
    root: &DiskRoot,
    dep: &Dependency,
    dst: &mut [u8],
    expected_stamp: Option<LiveFileStamp>,
    should_stop: impl Fn() -> bool,
) -> Result<Option<DirectReadStamp>, DiskMiss> {
    read_object_verified_direct_buffered_impl(root, dep, dst, expected_stamp, should_stop)
}

/// Reads any contiguous OS-page-cache-resident prefix of `path` on Linux using `mincore(2)` +
/// `preadv2(RWF_NOWAIT)` into `ring[slot]`, feeding checked chunks to `verify_and_sink`. Returns
/// `(bytes_done, Some((dev, ino)))` so the caller can resume via `O_DIRECT` after identity check.
#[cfg(all(target_os = "linux", not(target_os = "android")))]
fn read_warm_nowait_prefix(
    path: &Path,
    owner_uid: u32,
    dep: &Dependency,
    ring: &mut ODirectRing,
    slot: Slot,
    chunk: u64,
    verify_and_sink: &mut impl FnMut(&[u8], u64) -> Result<(), DiskMiss>,
) -> Result<(u64, Option<(u64, u64)>), DiskMiss> {
    use std::os::unix::fs::MetadataExt;
    let (buf_file, meta) = open_owned(path, owner_uid)?;
    if meta.len() != dep.file_bytes {
        return Err(corrupt(format!(
            "object {} is {} bytes on disk, the manifest says {} — truncated or padded",
            dep.id,
            meta.len(),
            dep.file_bytes
        )));
    }
    let warm_limit = resident_prefix_bytes(&buf_file, dep.file_bytes);
    let done = if warm_limit == 0 {
        0
    } else {
        let span = ring
            .loan_span(slot)
            .map_err(|e| DiskMiss::Refused(format!("ring loan: {e}")))?;
        let nowait_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut done = 0u64;
            while done < warm_limit {
                let want = ((warm_limit - done).min(chunk)) as usize;
                let got = try_preadv2_nowait_exact(&buf_file, &mut span[..want], done)
                    .map_err(|e| DiskMiss::Refused(format!("object read: {e}")))?;
                if got > 0 {
                    verify_and_sink(&span[..got], done)?;
                    done += got as u64;
                }
                if got < want {
                    break;
                }
            }
            Ok::<u64, DiskMiss>(done)
        }));
        let _ = ring.return_span(slot, span);
        match nowait_res {
            Ok(res) => res?,
            Err(payload) => std::panic::resume_unwind(payload),
        }
    };
    Ok((done, Some((meta.dev(), meta.ino()))))
}

/// Like [`read_object_verified_pipelined`], optionally reads through the OS page cache for true
/// `allow_page_cache`. Skips `F_NOCACHE` on unpressured Apple Silicon. On Linux, probes resident
/// pages via `preadv2(RWF_NOWAIT)` with `O_DIRECT` fallback.
pub(crate) fn read_object_verified_pipelined_with_mode(
    root: &DiskRoot,
    dep: &Dependency,
    ring: &mut ODirectRing,
    slot: Slot,
    prefetch: Option<(&mut ODirectRing, Slot)>,
    allow_page_cache: bool,
    sink: &mut ChunkSink<'_>,
) -> Result<(), DiskMiss> {
    // Same re-assertion as read_unverified_span: the parser's cap does
    // not bind a hand-built Dependency.
    if dep.file_bytes == 0 || dep.file_bytes > OBJECT_BYTE_MAX {
        return Err(corrupt(format!(
            "dependency {} is {} bytes, outside 1..={OBJECT_BYTE_MAX}",
            dep.id, dep.file_bytes
        )));
    }
    let path = root.object_path(&dep.id);
    let mut hasher = crate::digest::FastSha256::new();
    let mut crc_state = 0xffff_ffff;
    // Overlap SHA-256 against CRC32C and the caller sink on chunks >= 1 MiB
    // so the object's read verification tracks the single-core SHA-256 ceiling
    // instead of the serial sum of SHA-256 + CRC32C + sink copy.
    const PARALLEL_VERIFY_MIN_BYTES: u64 = 1 << 20;
    // An aligned span can be up to SECTOR bytes longer than the wanted
    // bytes (round-down at the front, round-up at the back), so every
    // chunk must leave one sector of headroom inside the slot.
    let min_span = match prefetch.as_ref() {
        Some((p_ring, _)) => ring.slot_span().min(p_ring.slot_span()),
        None => ring.slot_span(),
    };
    let chunk = min_span.saturating_sub(SECTOR);
    if chunk == 0 {
        return Err(DiskMiss::Refused(format!(
            "the {min_span}-byte slot span cannot stage a sector-aligned read"
        )));
    }
    let verify_and_sink = |hasher: &mut crate::digest::FastSha256,
                           crc_state: &mut u32,
                           done: u64,
                           window: &[u8],
                           sink: &mut ChunkSink<'_>|
     -> Result<(), DiskMiss> {
        if dep.file_bytes >= PARALLEL_VERIFY_MIN_BYTES
            && window.len() as u64 >= PARALLEL_VERIFY_MIN_BYTES
        {
            let mut sink_err = None;
            std::thread::scope(|s| {
                let sha_task = s.spawn(|| hasher.update(window));
                *crc_state = crc32c_resume(*crc_state, window);
                if let Err(err) = sink(done, window) {
                    sink_err = Some(err);
                }
                if let Err(payload) = sha_task.join() {
                    std::panic::resume_unwind(payload);
                }
            });
            if let Some(err) = sink_err {
                return Err(err);
            }
        } else {
            hasher.update(window);
            *crc_state = crc32c_resume(*crc_state, window);
            sink(done, window)?;
        }
        Ok(())
    };
    #[cfg(all(target_os = "linux", not(target_os = "android")))]
    let (start_offset, expected_identity): (u64, Option<(u64, u64)>) = if allow_page_cache {
        let mut on_chunk = |window: &[u8], done: u64| {
            verify_and_sink(&mut hasher, &mut crc_state, done, window, sink)
        };
        read_warm_nowait_prefix(&path, root.owner_uid, dep, ring, slot, chunk, &mut on_chunk)?
    } else {
        (0, None)
    };
    #[cfg(not(all(target_os = "linux", not(target_os = "android"))))]
    let (start_offset, expected_identity): (u64, Option<(u64, u64)>) = (0, None);

    if start_offset < dep.file_bytes {
        let (file, meta) = open_owned_read(&path, root.owner_uid, allow_page_cache)?;
        let len = meta.len();
        if len != dep.file_bytes {
            return Err(corrupt(format!(
                "object {} is {len} bytes on disk, the manifest says {} — truncated or padded",
                dep.id, dep.file_bytes
            )));
        }
        #[cfg(all(target_os = "linux", not(target_os = "android")))]
        if let Some(prev_id) = expected_identity {
            use std::os::unix::fs::MetadataExt;
            if (meta.dev(), meta.ino()) != prev_id {
                return Err(corrupt(format!(
                    "object {} changed identity between warm check and direct read",
                    dep.id
                )));
            }
        }
        #[cfg(not(all(target_os = "linux", not(target_os = "android"))))]
        let _ = expected_identity;
        if let Some((p_ring, p_slot)) = prefetch
            && dep.file_bytes >= PARALLEL_VERIFY_MIN_BYTES
            && dep.file_bytes.saturating_sub(start_offset) > chunk
        {
            let mut cur = (ring, slot);
            let mut next = (p_ring, p_slot);
            let mut done: u64 = start_offset;
            let mut cur_want = (dep.file_bytes - done).min(chunk);
            let mut cur_in_slot = cur
                .0
                .stage_span(&file, done, cur_want, cur.1, 0)
                .map_err(|e| DiskMiss::Refused(format!("ring stage: {e}")))?;
            loop {
                let window: &[u8] = cur
                    .0
                    .slot_range(cur.1, cur_in_slot, cur_want)
                    .map_err(|e| corrupt(format!("ring window: {e}")))?;
                let next_done = done + cur_want;
                let next_want = (dep.file_bytes - next_done).min(chunk);
                let mut sink_err = None;
                let pref_res = if cur_want >= PARALLEL_VERIFY_MIN_BYTES || next_want > 0 {
                    let (nr, ns) = (&mut *next.0, next.1);
                    let pref = std::thread::scope(|s| {
                        let sha_task = s.spawn(|| hasher.update(window));
                        let pref_task = (next_want > 0)
                            .then(|| s.spawn(|| nr.stage_span(&file, next_done, next_want, ns, 0)));
                        crc_state = crc32c_resume(crc_state, window);
                        if let Err(err) = sink(done, window) {
                            sink_err = Some(err);
                        }
                        let pref_res = pref_task.map(std::thread::ScopedJoinHandle::join);
                        let sha_res = sha_task.join();
                        if let Err(payload) = sha_res {
                            std::panic::resume_unwind(payload);
                        }
                        match pref_res {
                            Some(Ok(res)) => Some(res),
                            Some(Err(payload)) => std::panic::resume_unwind(payload),
                            None => None,
                        }
                    });
                    if let Some(err) = sink_err {
                        return Err(err);
                    }
                    pref
                } else {
                    hasher.update(window);
                    crc_state = crc32c_resume(crc_state, window);
                    sink(done, window)?;
                    None
                };
                let Some(in_slot_res) = pref_res else {
                    break;
                };
                cur_in_slot =
                    in_slot_res.map_err(|e| DiskMiss::Refused(format!("ring stage: {e}")))?;
                done = next_done;
                cur_want = next_want;
                std::mem::swap(&mut cur, &mut next);
            }
        } else {
            let mut done: u64 = start_offset;
            while done < dep.file_bytes {
                let want = (dep.file_bytes - done).min(chunk);
                let in_slot = ring
                    .stage_span(&file, done, want, slot, 0)
                    .map_err(|e| DiskMiss::Refused(format!("ring stage: {e}")))?;
                let window: &[u8] = ring
                    .slot_range(slot, in_slot, want)
                    .map_err(|e| corrupt(format!("ring window: {e}")))?;
                verify_and_sink(&mut hasher, &mut crc_state, done, window, sink)?;
                done += want;
            }
        }
    }
    let crc_ok = (crc32c_resume(crc_state, &[]) ^ 0xffff_ffff) == u32::from_be_bytes(dep.crc32c.0);
    if hasher.finalize()[..] != dep.id.0 || !crc_ok {
        return Err(corrupt(format!(
            "object {} fails its hash or CRC32C on read-back",
            dep.id
        )));
    }
    Ok(())
}

/// One object being written from a stream of chunks: staged under `staging/`, hashed and
/// checksummed as it goes, then installed under its content name by [`ObjectWriter::finish`].
/// A dropped writer removes its staging file, so an abandoned or failed save leaves nothing.
pub(crate) struct ObjectWriter {
    file: Option<std::fs::File>,
    path: PathBuf,
    hasher: crate::digest::FastSha256,
    crc: u32,
    precomputed: Option<([u8; 32], u32)>,
    len: u64,
    attempted_len: u64,
    failed: bool,
    #[cfg(test)]
    inject_partial_write_failure: std::sync::Arc<std::sync::atomic::AtomicBool>,
}

impl Drop for ObjectWriter {
    fn drop(&mut self) {
        if let Some(file) = self.file.take() {
            drop(file);
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

pub(crate) const PARALLEL_WRITE_MIN_BYTES: usize = 1 << 20;

type ShaReq = (
    crate::digest::FastSha256,
    std::sync::Arc<Vec<u8>>,
    std::ops::Range<usize>,
);
type CrcReq = (u32, std::sync::Arc<Vec<u8>>, std::ops::Range<usize>);

/// Persistent two-thread SHA-256 + CRC32C helper reused across [`ObjectWriter::write_arc`] calls
/// so multi-object saves spawn checking threads once per writer loop instead of twice per chunk
/// (`>= 1 MiB`). Drops senders and joins both workers cleanly on drop.
pub(crate) struct WriteVerifyPool {
    sha_tx: Option<std::sync::mpsc::SyncSender<ShaReq>>,
    sha_rx: std::sync::mpsc::Receiver<crate::digest::FastSha256>,
    crc_tx: Option<std::sync::mpsc::SyncSender<CrcReq>>,
    crc_rx: std::sync::mpsc::Receiver<u32>,
    sha_thread: Option<std::thread::JoinHandle<()>>,
    crc_thread: Option<std::thread::JoinHandle<()>>,
    failed: bool,
}

impl WriteVerifyPool {
    pub(crate) fn new() -> Result<Self, DiskMiss> {
        let (sha_tx, sha_in) = std::sync::mpsc::sync_channel::<ShaReq>(1);
        let (sha_out, sha_rx) = std::sync::mpsc::sync_channel::<crate::digest::FastSha256>(1);
        let sha_thread = std::thread::Builder::new()
            .name("kv-disk-sha256".into())
            .spawn(move || {
                while let Ok((mut hasher, buf, range)) = sha_in.recv() {
                    hasher.update(&buf[range]);
                    if sha_out.send(hasher).is_err() {
                        break;
                    }
                }
            })
            .map_err(|e| DiskMiss::Refused(format!("starting sha256 verify worker: {e}")))?;

        let (crc_tx, crc_in) = std::sync::mpsc::sync_channel::<CrcReq>(1);
        let (crc_out, crc_rx) = std::sync::mpsc::sync_channel::<u32>(1);
        let crc_thread = match std::thread::Builder::new()
            .name("kv-disk-crc32c".into())
            .spawn(move || {
                while let Ok((crc, buf, range)) = crc_in.recv() {
                    let next = crc32c_resume(crc, &buf[range]);
                    if crc_out.send(next).is_err() {
                        break;
                    }
                }
            }) {
            Ok(handle) => handle,
            Err(e) => {
                drop(sha_tx);
                let _ = sha_thread.join();
                return Err(DiskMiss::Refused(format!(
                    "starting crc32c verify worker: {e}"
                )));
            }
        };

        Ok(Self {
            sha_tx: Some(sha_tx),
            sha_rx,
            crc_tx: Some(crc_tx),
            crc_rx,
            sha_thread: Some(sha_thread),
            crc_thread: Some(crc_thread),
            failed: false,
        })
    }

    pub(crate) fn is_failed(&self) -> bool {
        self.failed
    }

    /// Computes SHA-256 and finalized CRC32C of `buf[range]` concurrently using the persistent
    /// worker threads without copying `buf`.
    pub(crate) fn hash_and_crc(
        &mut self,
        buf: &std::sync::Arc<Vec<u8>>,
        range: std::ops::Range<usize>,
    ) -> Result<([u8; 32], u32), DiskMiss> {
        if self.failed {
            return Err(DiskMiss::Refused("verification worker failed".into()));
        }
        let Some(sha_tx) = self.sha_tx.as_ref() else {
            return Err(DiskMiss::Refused("sha256 worker closed".into()));
        };
        let Some(crc_tx) = self.crc_tx.as_ref() else {
            return Err(DiskMiss::Refused("crc32c worker closed".into()));
        };
        let sha_sent = sha_tx
            .send((
                crate::digest::FastSha256::new(),
                std::sync::Arc::clone(buf),
                range.clone(),
            ))
            .is_ok();
        let crc_sent = crc_tx
            .send((0xffff_ffff, std::sync::Arc::clone(buf), range))
            .is_ok();
        let sha_res = sha_sent.then(|| self.sha_rx.recv());
        let crc_res = crc_sent.then(|| self.crc_rx.recv());
        let (Some(Ok(hasher)), Some(Ok(crc))) = (sha_res, crc_res) else {
            self.failed = true;
            return Err(DiskMiss::Refused("verification worker exited".into()));
        };
        Ok((hasher.finalize(), crc ^ 0xffff_ffff))
    }
}

impl Drop for WriteVerifyPool {
    fn drop(&mut self) {
        drop(self.sha_tx.take());
        drop(self.crc_tx.take());
        if let Some(handle) = self.sha_thread.take() {
            let _ = handle.join();
        }
        if let Some(handle) = self.crc_thread.take() {
            let _ = handle.join();
        }
    }
}

impl ObjectWriter {
    fn prepare_write(&mut self, bytes: &[u8]) -> Result<(), DiskMiss> {
        if self.failed {
            return Err(DiskMiss::Refused(
                "the object writer previously failed".into(),
            ));
        }
        self.attempted_len = self.attempted_len.saturating_add(bytes.len() as u64);
        #[cfg_attr(not(test), allow(unused_variables))]
        let file = self
            .file
            .as_mut()
            .ok_or_else(|| DiskMiss::Refused("the object writer is finished".into()))?;
        #[cfg(test)]
        if self
            .inject_partial_write_failure
            .load(std::sync::atomic::Ordering::Relaxed)
            && !bytes.is_empty()
        {
            let partial = (bytes.len() / 2).max(1);
            let _ = file.write_all(&bytes[..partial]);
            self.failed = true;
            return Err(DiskMiss::Refused(
                "injected partial staging write failure".into(),
            ));
        }
        Ok(())
    }

    /// Writes a whole object whose SHA-256 and finalized CRC32C were already computed in RAM.
    pub(crate) fn write_whole_prehashed(
        &mut self,
        bytes: &[u8],
        sha: [u8; 32],
        crc: u32,
    ) -> Result<(), DiskMiss> {
        if self.len != 0 || self.precomputed.is_some() {
            return Err(DiskMiss::Refused(
                "write_whole_prehashed requires an empty object writer".into(),
            ));
        }
        self.prepare_write(bytes)?;
        let file = self.file.as_mut().expect("checked in prepare_write");
        if let Err(e) = file.write_all(bytes) {
            self.failed = true;
            return Err(DiskMiss::Refused(format!("staging write: {e}")));
        }
        self.len = bytes.len() as u64;
        self.precomputed = Some((sha, crc));
        Ok(())
    }

    /// Writes `buf[range]` while reusing a persistent [`WriteVerifyPool`] for chunks `>= 1 MiB` to
    /// avoid spawning two OS threads per chunk. Falls back cleanly to serial [`Self::write`] for
    /// smaller chunks or without a healthy pool.
    pub(crate) fn write_arc(
        &mut self,
        buf: &std::sync::Arc<Vec<u8>>,
        range: std::ops::Range<usize>,
        pool: Option<&mut WriteVerifyPool>,
    ) -> Result<(), DiskMiss> {
        if self.precomputed.is_some() {
            return Err(DiskMiss::Refused(
                "cannot append after write_whole_prehashed".into(),
            ));
        }
        let Some(pool) = pool.filter(|p| !p.failed) else {
            return self.write(&buf[range]);
        };
        if range.len() < PARALLEL_WRITE_MIN_BYTES {
            return self.write(&buf[range]);
        }
        let Some(sha_tx) = pool.sha_tx.as_ref() else {
            return self.write(&buf[range]);
        };
        let Some(crc_tx) = pool.crc_tx.as_ref() else {
            return self.write(&buf[range]);
        };
        let chunk_len = range.len() as u64;
        self.prepare_write(&buf[range.clone()])?;
        let hasher = std::mem::replace(&mut self.hasher, crate::digest::FastSha256::new());
        let crc_in = self.crc;
        self.failed = true;
        let sha_sent = sha_tx
            .send((hasher, std::sync::Arc::clone(buf), range.clone()))
            .is_ok();
        let crc_sent = crc_tx
            .send((crc_in, std::sync::Arc::clone(buf), range.clone()))
            .is_ok();
        let file = self.file.as_mut().expect("checked in prepare_write");
        let write_res = file.write_all(&buf[range]);
        let sha_res = sha_sent.then(|| pool.sha_rx.recv());
        let crc_res = crc_sent.then(|| pool.crc_rx.recv());
        let (Some(Ok(next_hasher)), Some(Ok(next_crc))) = (sha_res, crc_res) else {
            pool.failed = true;
            return Err(DiskMiss::Refused("verification worker exited".into()));
        };
        if let Err(e) = write_res {
            return Err(DiskMiss::Refused(format!("staging write: {e}")));
        }
        self.hasher = next_hasher;
        self.crc = next_crc;
        self.len += chunk_len;
        self.failed = false;
        Ok(())
    }

    pub(crate) fn write(&mut self, bytes: &[u8]) -> Result<(), DiskMiss> {
        if self.precomputed.is_some() {
            return Err(DiskMiss::Refused(
                "cannot append after write_whole_prehashed".into(),
            ));
        }
        self.prepare_write(bytes)?;
        let file = self.file.as_mut().expect("checked in prepare_write");
        // Overlap staging write, SHA-256, and CRC32C on chunks >= 1 MiB so write throughput
        // tracks the slowest stage instead of their serial sum.
        if bytes.len() >= PARALLEL_WRITE_MIN_BYTES {
            let hasher = &mut self.hasher;
            let crc_in = self.crc;
            self.failed = true;
            let (write_res, next_crc) = std::thread::scope(|s| {
                let sha_task = s.spawn(|| hasher.update(bytes));
                let crc_task = s.spawn(|| crc32c_resume(crc_in, bytes));
                let write_res = file.write_all(bytes);
                let crc_res = crc_task.join();
                let sha_res = sha_task.join();
                if let Err(payload) = sha_res {
                    std::panic::resume_unwind(payload);
                }
                let next_crc = match crc_res {
                    Ok(v) => v,
                    Err(payload) => std::panic::resume_unwind(payload),
                };
                (write_res, next_crc)
            });
            if let Err(e) = write_res {
                return Err(DiskMiss::Refused(format!("staging write: {e}")));
            }
            self.failed = false;
            self.crc = next_crc;
            self.len += bytes.len() as u64;
            return Ok(());
        }
        if let Err(e) = file.write_all(bytes) {
            self.failed = true;
            return Err(DiskMiss::Refused(format!("staging write: {e}")));
        }
        self.hasher.update(bytes);
        self.crc = crc32c_resume(self.crc, bytes);
        self.len += bytes.len() as u64;
        Ok(())
    }

    /// Syncs the staged bytes during an install or a corrupt-object replacement. Names the object
    /// by its SHA256 and links it into `objects/` without replacing anything. For an identical
    /// checked object already on disk, skips `sync_all()` and discards the staging file.
    pub(crate) fn finish(self, root: &DiskRoot) -> Result<Dependency, DiskMiss> {
        self.finish_inner(root, false).map(|(dep, _)| dep)
    }

    /// Like [`Self::finish`], but on Apple platforms uses `fsync` instead of per-file
    /// `F_FULLFSYNC` on new installs so multi-object saves coalesce hardware cache flushes.
    ///
    /// Callers MUST invoke [`DiskRoot::sync_objects`] (`F_FULLFSYNC` on Apple platforms) strictly
    /// before publishing any manifest referencing the returned dependency. Corrupt replacements
    /// and non-Apple targets retain `file.sync_all()`.
    pub(crate) fn finish_batched(self, root: &DiskRoot) -> Result<Dependency, DiskMiss> {
        self.finish_inner(root, true).map(|(dep, _)| dep)
    }

    /// Like [`Self::finish_batched`], also reporting `true` only for a newly installed object
    /// or a replacement after corruption. Reports `false` for an identical checked object
    /// that already existed.
    #[cfg_attr(unix, allow(dead_code))]
    pub(crate) fn finish_batched_status(
        self,
        root: &DiskRoot,
    ) -> Result<(Dependency, bool), DiskMiss> {
        self.finish_inner(root, true)
    }

    /// Like [`Self::finish_batched_status`], also returning the post-install [`LiveFileStamp`] on
    /// Unix (`open_owned` `fstat` on dedup hits, `symlink_metadata` after install or replacement).
    #[cfg(unix)]
    pub(crate) fn finish_batched_status_stamped(
        self,
        root: &DiskRoot,
    ) -> Result<(Dependency, bool, Option<LiveFileStamp>), DiskMiss> {
        self.finish_inner_with_stamp(root, true, true)
    }

    fn finish_inner(
        self,
        root: &DiskRoot,
        defer_full_flush: bool,
    ) -> Result<(Dependency, bool), DiskMiss> {
        self.finish_inner_with_stamp(root, defer_full_flush, false)
            .map(|(dep, wrote_new, _)| (dep, wrote_new))
    }

    fn finish_inner_with_stamp(
        mut self,
        root: &DiskRoot,
        defer_full_flush: bool,
        capture_stamp: bool,
    ) -> Result<(Dependency, bool, FinishStamp), DiskMiss> {
        let staged = self.path.clone();
        let byte_hint = self.attempted_len.max(self.len);
        let valid_len = self.len;
        let file = self.file.take();
        let failed = self.failed;
        let mut cleaned = false;
        let outcome = (|| {
            if failed {
                return Err(DiskMiss::Refused(
                    "the object writer previously failed".into(),
                ));
            }
            if valid_len == 0 || valid_len > OBJECT_BYTE_MAX {
                return Err(corrupt(format!(
                    "an object of {valid_len} bytes is outside 1..={OBJECT_BYTE_MAX}"
                )));
            }
            let file =
                file.ok_or_else(|| DiskMiss::Refused("the object writer is finished".into()))?;
            let (digest, crc_final) = match self.precomputed {
                Some(pair) => pair,
                None => (self.hasher.clone().finalize(), self.crc ^ 0xffff_ffff),
            };
            let dep = Dependency {
                id: H64::from_digest(digest),
                file_bytes: self.len,
                crc32c: H8::from_digest(crc_final.to_be_bytes()),
                billing_engine: root.marker.billing_engine,
            };
            let installed = root.object_path(&dep.id);
            let exists = {
                let _guard = root.install_lock.lock().unwrap_or_else(|e| e.into_inner());
                regular_file(&installed, root.owner_uid)?.is_some()
            };
            if exists {
                match verify_object_bytes_stamped(
                    &installed,
                    &dep.id,
                    dep.file_bytes,
                    dep.crc32c,
                    root.owner_uid,
                ) {
                    // Already durable and verified on disk: drop staging without fsync.
                    Ok(stamp) => {
                        drop(file);
                        return Ok((dep, false, verify_stamp_to_finish(stamp)));
                    }
                    Err(DiskMiss::Corrupt(_)) => {
                        // The existing file on disk is corrupt (e.g. unread bit-flip or
                        // interrupted repair); sync and atomically replace it with our
                        // digest-verified staged object.
                        file.sync_all()
                            .map_err(|e| DiskMiss::Refused(format!("staging sync: {e}")))?;
                        drop(file);
                        let stamp = repair_object_under_lock(
                            root,
                            &staged,
                            &installed,
                            dep.file_bytes,
                            capture_stamp,
                        )?;
                        cleaned = true;
                        return Ok((dep, true, stamp));
                    }
                    Err(other) => {
                        drop(file);
                        return Err(other);
                    }
                }
            }
            #[cfg(target_vendor = "apple")]
            if defer_full_flush {
                rustix::fs::fsync(&file)
                    .map_err(|e| DiskMiss::Refused(format!("staging fsync: {e}")))?;
            } else {
                file.sync_all()
                    .map_err(|e| DiskMiss::Refused(format!("staging sync: {e}")))?;
            }
            #[cfg(not(target_vendor = "apple"))]
            {
                let _ = defer_full_flush;
                file.sync_all()
                    .map_err(|e| DiskMiss::Refused(format!("staging sync: {e}")))?;
            }
            drop(file);
            let (link_res, installed_stamp) = {
                let _guard = root.install_lock.lock().unwrap_or_else(|e| e.into_inner());
                let res = std::fs::hard_link(&staged, &installed);
                let mut stamp = FinishStamp::default();
                if res.is_ok() {
                    let _ = root.record_or_unlink_staging(&staged, byte_hint);
                    cleaned = true;
                    stamp = installed_stamp_after_write(&installed, dep.file_bytes, capture_stamp);
                }
                (res, stamp)
            };
            match link_res {
                Ok(()) => Ok((dep, true, installed_stamp)),
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {
                    match verify_object_bytes_stamped(
                        &installed,
                        &dep.id,
                        dep.file_bytes,
                        dep.crc32c,
                        root.owner_uid,
                    ) {
                        Ok(stamp) => Ok((dep, false, verify_stamp_to_finish(stamp))),
                        Err(DiskMiss::Corrupt(_)) => {
                            let stamp = repair_object_under_lock(
                                root,
                                &staged,
                                &installed,
                                dep.file_bytes,
                                capture_stamp,
                            )?;
                            cleaned = true;
                            Ok((dep, true, stamp))
                        }
                        Err(other) => Err(other),
                    }
                }
                Err(e) => Err(DiskMiss::Refused(format!("object install: {e}"))),
            }
        })();
        if !cleaned {
            let _ = root.record_or_unlink_staging(&staged, byte_hint);
        }
        outcome
    }
}

/// A fresh entry id for a manifest: unique per attempt, carrying no user text.
pub(crate) fn fresh_entry_id() -> H32 {
    fresh_h32(b"entry")
}

impl DiskRoot {
    /// The credential scope this root belongs to.
    pub(crate) fn credential_scope(&self) -> H32 {
        self.marker.credential_scope
    }

    /// The engine every object of this root is billed to.
    pub(crate) fn billing_engine(&self) -> H64 {
        self.marker.billing_engine
    }

    /// Starts one streamed object under `staging/` (0600, created exclusively).
    pub(crate) fn begin_object(&self) -> Result<ObjectWriter, DiskMiss> {
        use std::os::unix::fs::OpenOptionsExt;
        let path = self
            .path
            .join("staging")
            .join(format!("{}.part", fresh_h32(b"obj")));
        let file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&path)
            .map_err(|e| DiskMiss::Refused(format!("staging create: {e}")))?;
        Ok(ObjectWriter {
            file: Some(file),
            path,
            hasher: crate::digest::FastSha256::new(),
            crc: 0xffff_ffff,
            precomputed: None,
            len: 0,
            attempted_len: 0,
            failed: false,
            #[cfg(test)]
            inject_partial_write_failure: std::sync::Arc::clone(&self.inject_partial_write_failure),
        })
    }

    /// Syncs `objects/` after one or more saves installed their objects.
    pub(crate) fn sync_objects(&self) -> Result<(), DiskMiss> {
        #[cfg(test)]
        self.objects_sync_count
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        fsync_dir(&self.path.join("objects"))
    }

    /// Validates, stages, fsyncs, and renames `manifest` into `entries/` without syncing the
    /// parent directories. Callers MUST invoke [`Self::sync_published_manifests`] before exposing
    /// the returned entry digest as durable.
    pub(crate) fn stage_and_rename_deferred(
        &self,
        manifest: &Manifest,
    ) -> Result<(H64, u64), DiskMiss> {
        for dep in &manifest.dependencies {
            if dep.billing_engine != self.marker.billing_engine {
                return Err(DiskMiss::Refused(
                    "a dependency is billed to a different engine than the root".into(),
                ));
            }
        }
        manifest.check()?;
        let bytes = manifest.canonical_bytes();
        if Manifest::parse(&bytes)? != *manifest {
            return Err(corrupt(
                "the manifest does not survive its canonical round trip",
            ));
        }
        if manifest.credential_scope != self.marker.credential_scope {
            return Err(DiskMiss::Refused(
                "the entry belongs to a different credential scope than the root".into(),
            ));
        }
        for dep in &manifest.dependencies {
            if regular_file(&self.object_path(&dep.id), self.owner_uid)?.is_none() {
                return Err(corrupt(format!(
                    "dependency {} is not installed under the root",
                    dep.id
                )));
            }
        }
        self.stage_and_rename_bytes_deferred(&bytes)
    }

    /// Issues the shared `entries/` (full flush) and `staging/` directory syncs for one or more
    /// manifests renamed by [`Self::stage_and_rename_deferred`]. On failure, rolls back every
    /// renamed entry in `published` so no unindexed manifest remains uncharged.
    pub(crate) fn sync_published_manifests(
        &self,
        published: &[(H64, u64)],
    ) -> Result<(), DiskMiss> {
        if published.is_empty() {
            return Ok(());
        }
        #[cfg(test)]
        self.entries_sync_count
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        // `entries/` stays full `F_FULLFSYNC`; `staging/` only removes temp links afterwards,
        // and any stale temp left by immediate power loss is swept on next open.
        if let Err(err) = self
            .fsync_root_dir("entries", false)
            .and_then(|()| self.fsync_root_dir("staging", true))
        {
            for &(entry_sha, bytes_len) in published {
                let _ = self.record_or_unlink_staging(&self.entry_path(&entry_sha), bytes_len);
            }
            return Err(err);
        }
        Ok(())
    }

    /// Publishes a manifest whose objects are all installed. The manifest must pass the same
    /// checks its reader applies. The method renames the manifest into `entries/` under the SHA256
    /// of its bytes.
    #[cfg(test)]
    pub(crate) fn publish_manifest(&self, manifest: &Manifest) -> Result<H64, DiskMiss> {
        let (entry_sha, bytes_len) = self.stage_and_rename_deferred(manifest)?;
        self.sync_published_manifests(&[(entry_sha, bytes_len)])?;
        Ok(entry_sha)
    }

    #[cfg(test)]
    fn stage_and_rename(&self, bytes: &[u8]) -> Result<H64, DiskMiss> {
        let (entry_sha, bytes_len) = self.stage_and_rename_bytes_deferred(bytes)?;
        self.sync_published_manifests(&[(entry_sha, bytes_len)])?;
        Ok(entry_sha)
    }

    fn stage_and_rename_bytes_deferred(&self, bytes: &[u8]) -> Result<(H64, u64), DiskMiss> {
        use std::os::unix::fs::OpenOptionsExt;
        let entry_sha = H64::from_digest(sha256(bytes));
        let staged = self
            .path
            .join("staging")
            .join(format!("{}.json", fresh_h32(b"man")));
        std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&staged)
            .and_then(|mut f| {
                f.write_all(bytes)?;
                // On Apple APFS, `entries/` below issues `F_FULLFSYNC`, flushing the entire
                // volume write cache; `fsync` here matches `ObjectWriter::finish_batched` without
                // paying a redundant full drive flush before the rename.
                #[cfg(target_vendor = "apple")]
                {
                    rustix::fs::fsync(&f).map_err(std::io::Error::from)
                }
                #[cfg(not(target_vendor = "apple"))]
                {
                    f.sync_all()
                }
            })
            .map_err(|e| {
                let _ = self.record_or_unlink_staging(&staged, bytes.len() as u64);
                DiskMiss::Refused(format!("manifest staging: {e}"))
            })?;
        let entry_path = self.entry_path(&entry_sha);
        std::fs::rename(&staged, &entry_path).map_err(|e| {
            let _ = self.record_or_unlink_staging(&staged, bytes.len() as u64);
            DiskMiss::Refused(format!("entry rename: {e}"))
        })?;
        Ok((entry_sha, bytes.len() as u64))
    }

    fn fsync_root_dir(&self, sub: &str, defer_full_flush: bool) -> Result<(), DiskMiss> {
        #[cfg(test)]
        {
            let target = self
                .inject_fsync_dir_target
                .load(std::sync::atomic::Ordering::Relaxed);
            let hit = ((target == 1 || target == 3) && sub == "entries")
                || ((target == 2 || target == 4) && sub == "staging");
            if hit {
                if target == 3 || target == 4 {
                    self.inject_unlink_failure
                        .store(true, std::sync::atomic::Ordering::Relaxed);
                }
                return Err(DiskMiss::Refused(format!(
                    "injected directory sync failure for {sub}"
                )));
            }
        }
        fsync_dir_mode(&self.path.join(sub), defer_full_flush)
    }

    /// Every entry file under `entries/` as `(manifest digest, modified time, file bytes)`, and
    /// the number of items that are not a `<64 hex>.json` regular file of this root's owner.
    pub(crate) fn list_entries(&self) -> Result<Listing, DiskMiss> {
        let (found, unknown, _, _) = self.list_named_detailed("entries", ".json")?;
        Ok((found, unknown))
    }

    pub(crate) fn list_entries_detailed(&self) -> Result<DetailedListing, DiskMiss> {
        self.list_named_detailed("entries", ".json")
    }

    /// Every object under `objects/` as `(content digest, modified time, file bytes)`, and the
    /// number of items that are not a `<64 hex>.bin` regular file of this root's owner.
    pub(crate) fn list_objects(&self) -> Result<Listing, DiskMiss> {
        let (found, unknown, _, _) = self.list_named_detailed("objects", ".bin")?;
        Ok((found, unknown))
    }

    pub(crate) fn list_objects_detailed(&self) -> Result<DetailedListing, DiskMiss> {
        self.list_named_detailed("objects", ".bin")
    }

    fn list_named_detailed(&self, dir: &str, suffix: &str) -> Result<DetailedListing, DiskMiss> {
        use std::os::unix::fs::MetadataExt;
        #[cfg(test)]
        if TEST_INJECT_SCAN_FAILURE.with(|cell| cell.get()) {
            return Err(DiskMiss::Refused(format!(
                "{dir} listing: injected scan failure"
            )));
        }
        let mut found = Vec::new();
        let mut unknown = 0usize;
        let mut unknown_bytes = 0u64;
        let mut unknown_paths = Vec::new();
        let listing = std::fs::read_dir(self.path.join(dir))
            .map_err(|e| DiskMiss::Refused(format!("{dir} listing: {e}")))?;
        for item in listing {
            let item = item.map_err(|e| DiskMiss::Refused(format!("{dir} listing: {e}")))?;
            let name = item.file_name();
            let id = name
                .to_str()
                .and_then(|name| name.strip_suffix(suffix))
                .and_then(|stem| H64::parse(stem).ok());
            let meta = std::fs::symlink_metadata(item.path())
                .map_err(|e| DiskMiss::Refused(format!("{dir} stat: {e}")))?;
            #[cfg(test)]
            let effective_uid = if id.is_some_and(|candidate| {
                TEST_WRONG_UID_OBJECT_ID
                    .with(|cell| cell.get())
                    .is_some_and(|foreign| foreign == candidate.0)
            }) {
                self.owner_uid.wrapping_add(1)
            } else {
                meta.uid()
            };
            #[cfg(not(test))]
            let effective_uid = meta.uid();
            match id {
                Some(id) if meta.is_file() && effective_uid == self.owner_uid => {
                    let modified = meta.modified().unwrap_or(std::time::UNIX_EPOCH);
                    found.push((id, modified, meta.len()));
                }
                _ => {
                    unknown += 1;
                    let bytes = if meta.is_dir() {
                        dir_tree_bytes(&item.path())?
                    } else {
                        meta.len().max(1)
                    };
                    unknown_bytes = unknown_bytes.saturating_add(bytes);
                    unknown_paths.push((item.path(), bytes));
                }
            }
        }
        Ok((found, unknown, unknown_bytes, unknown_paths))
    }

    #[cfg(test)]
    pub(crate) fn set_inject_unlink_failure(&self, fail: bool) {
        self.inject_unlink_failure
            .store(fail, std::sync::atomic::Ordering::Relaxed);
    }

    #[cfg(test)]
    pub(crate) fn set_inject_stat_failure(&self, fail: bool) {
        self.inject_stat_failure
            .store(fail, std::sync::atomic::Ordering::Relaxed);
    }

    #[cfg(test)]
    pub(crate) fn set_inject_fsync_dir_target(&self, target: u8) {
        self.inject_fsync_dir_target
            .store(target, std::sync::atomic::Ordering::Relaxed);
    }

    #[cfg(test)]
    pub(crate) fn set_inject_partial_write_failure(&self, fail: bool) {
        self.inject_partial_write_failure
            .store(fail, std::sync::atomic::Ordering::Relaxed);
    }

    #[cfg(test)]
    pub(crate) fn objects_sync_count(&self) -> u64 {
        self.objects_sync_count
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    #[cfg(test)]
    pub(crate) fn entries_sync_count(&self) -> u64 {
        self.entries_sync_count
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    #[cfg(test)]
    pub(crate) fn touch_entry_count(&self) -> u64 {
        self.touch_entry_count
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    pub(crate) fn root_key(&self) -> [u8; 32] {
        let mut h = crate::digest::FastSha256::new();
        h.update(b"fifi-kv-root-key-v1\0");
        h.update(self.path.to_string_lossy().as_bytes());
        h.finalize()
    }

    fn unlink_or_absent(&self, path: &Path) -> bool {
        #[cfg(test)]
        if self
            .inject_unlink_failure
            .load(std::sync::atomic::Ordering::Relaxed)
            || TEST_INJECT_UNLINK_FAILURE.with(|cell| cell.get())
        {
            return false;
        }
        match std::fs::remove_file(path) {
            Ok(()) => true,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => true,
            Err(_) => false,
        }
    }

    pub(crate) fn record_or_unlink_staging(&self, path: &Path, byte_hint: u64) -> bool {
        let mut map = self
            .unreclaimed_staging
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if self.unlink_or_absent(path) {
            map.remove(path);
            true
        } else {
            #[cfg(test)]
            let stat_res = if self
                .inject_stat_failure
                .load(std::sync::atomic::Ordering::Relaxed)
            {
                Err(std::io::Error::other("injected stat failure"))
            } else {
                std::fs::metadata(path)
            };
            #[cfg(not(test))]
            let stat_res = std::fs::metadata(path);
            let size = match stat_res {
                Ok(m) => m.len().max(byte_hint),
                Err(_) => byte_hint.max(SECTOR),
            };
            if size > 0 {
                map.insert(path.to_path_buf(), size);
            }
            false
        }
    }

    pub(crate) fn discard_object(&self, mut writer: ObjectWriter) -> bool {
        let _ = writer.file.take();
        let byte_hint = writer.attempted_len.max(writer.len);
        self.record_or_unlink_staging(&writer.path, byte_hint)
    }

    pub(crate) fn retry_unreclaimed_staging(&self) {
        let mut map = self
            .unreclaimed_staging
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if map.is_empty() {
            return;
        }
        let pending: Vec<(PathBuf, u64)> = map.drain().collect();
        for (path, size) in pending {
            if !self.unlink_or_absent(&path) {
                map.insert(path, size);
            }
        }
    }

    pub(crate) fn unreclaimed_staging_bytes(&self) -> u64 {
        self.unreclaimed_staging
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .values()
            .copied()
            .sum()
    }

    /// Removes one entry file. Its objects stay until [`Self::remove_object`]. Returns `true` for a
    /// gone or already absent file, or `false` on unlink failure.
    pub(crate) fn remove_entry(&self, id: &H64) -> bool {
        self.unlink_or_absent(&self.entry_path(id))
    }

    /// Removes one object file. Returns `true` for a gone or already absent file, or `false`
    /// on error.
    pub(crate) fn remove_object(&self, id: &H64) -> bool {
        self.unlink_or_absent(&self.object_path(id))
    }

    /// Marks an entry as used now, so a restart keeps the use order.
    pub(crate) fn touch_entry(&self, id: &H64) {
        #[cfg(test)]
        self.touch_entry_count
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if let Ok(file) = std::fs::File::options()
            .write(true)
            .open(self.entry_path(id))
        {
            let _ = file.set_modified(std::time::SystemTime::now());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::num::{NonZeroU64, NonZeroUsize};

    /// The format's complete published fixture, byte for byte. Every
    /// golden digest in it was cross-checked against an independent
    /// implementation.
    const FIXTURE: &str = r#"{
  "format": "fifi-kv-v3", "format_version": 1,
  "entry_id": "11111111111111111111111111111111",
  "engine_id": "eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee",
  "credential_scope": "cccccccccccccccccccccccccccccccc",
  "namespace": "94671bc0719914c52026961adefbed2cc996d5f3e37559228154fa4a2bd2634a",
  "identity": {
    "model_digest": "a2180e3331e72c839099bc3ac48fca5bc8a0c258ed69b50165228f0ca72ae9d7",
    "weight_layout_digest": "3edc15b240a139ce8efead621406ffe93ea68a9b0b6a445887fe911cde881a91",
    "tokenizer_digest": "d33d4209cfd6937ce44ecbf698b88fbb6622fd4ccf125bb1a4be9a61f16d29a8",
    "template_digest": "941e36cd5fcfb959b89b9c93dec823584963d237fe77182730ac19f59e4c758d",
    "adapter_id": "fixture.attention", "backend_id": "fixture.cpu",
    "snapshot_schema": "fixture.complete.v1", "payload_abi": "fixture.kv-u8.v1",
    "numeric_recipe_digest": "c41f2c4c8dc38107aa91580bd926ddfe8f3a36092f444119d166ff1b9e14e26b",
    "position_policy_digest": "d778dc9b0c20462b4b5d9ed616f86dda0913beb3dd29367332c64f34eac3e040",
    "render_mode": "completion",
    "kv_layout_digest": "85d7c1ddc144b66c13025c209d2d849e0f2b64d3e422ce5072d7240e4cb85e43"
  },
  "created_unix_ms": 1700000000000,
  "p": 2, "q": 3, "pending_token": 13, "tokens": [7, 11, 13],
  "block_size": 256,
  "block_hashes": ["47c2265873ac4f52a1fe0a0cb5f89379c43ed7b0e29b3011dff9c914561d7fc7"],
  "provenance": {
    "capture_kind": "periodic",
    "numeric_recipe_digest": "c41f2c4c8dc38107aa91580bd926ddfe8f3a36092f444119d166ff1b9e14e26b",
    "actual_fed_cuts": [2],
    "save_lattice": {"origin_q": 3, "stride_q": 256, "selected_q": [3], "skipped_q": []}
  },
  "dependencies": [{
    "id": "df3f619804a92fdb4057192dc43dd748ea778adc52bc498ce80524c014b81119",
    "file_bytes": 4, "crc32c": "48674bc7",
    "billing_engine": "eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee"
  }],
  "page_versions": [{
    "layer": 0, "dep": "df3f619804a92fdb4057192dc43dd748ea778adc52bc498ce80524c014b81119",
    "byte_offset": 0, "byte_length": 4, "first_pos": 0, "valid_rows": 2,
    "page_rows": 256, "tail_rows": 2, "version": "22222222222222222222222222222222", "ring_origin": null
  }],
  "fixed_state": []
}"#;

    fn fixture() -> Manifest {
        Manifest::parse(FIXTURE.as_bytes()).expect("the fixture must parse")
    }

    fn scope() -> H32 {
        H32::parse(&"c".repeat(32)).unwrap()
    }

    fn engine() -> H64 {
        H64::parse(&"e".repeat(64)).unwrap()
    }

    /// A sector-aligned leaked buffer, as the production ring memory
    /// (cudaHostAlloc/mmap) would be.
    fn pinned(len: usize) -> &'static mut [u8] {
        let slop = SECTOR as usize - 1;
        let box_ = Box::leak(vec![0u8; len + slop].into_boxed_slice());
        let base = box_.as_ptr() as usize;
        let off = (SECTOR as usize - (base % SECTOR as usize)) % SECTOR as usize;
        &mut box_[off..off + len]
    }

    fn one_ring() -> ODirectRing {
        ODirectRing::new(
            NonZeroUsize::new(1).unwrap(),
            NonZeroU64::new(2 * SECTOR).unwrap(),
            pinned((2 * SECTOR) as usize),
        )
        .unwrap()
    }

    fn assert_corrupt(bytes: &[u8], needle: &str) {
        match Manifest::parse(bytes) {
            Err(DiskMiss::Corrupt(r)) => {
                assert!(r.contains(needle), "reason {r:?} lacks {needle:?}")
            }
            other => panic!("expected Corrupt({needle:?}), got {other:?}"),
        }
    }

    #[test]
    fn crc32c_matches_the_reference_vectors() {
        assert_eq!(crc32c(&[0, 0, 0, 0]), 0x4867_4bc7);
        // The canonical CRC32C check value.
        assert_eq!(crc32c(b"123456789"), 0xe306_9283);
        assert_eq!(crc32c(&[]), 0);
    }

    #[test]
    fn the_published_fixture_parses_and_every_digest_verifies() {
        let m = fixture();
        assert_eq!(m.identity.namespace(), m.namespace.0);
        assert_eq!(m.block_hash(0), m.block_hashes[0].0);
        assert_eq!(
            m.dependencies[0].id.to_string(),
            "df3f619804a92fdb4057192dc43dd748ea778adc52bc498ce80524c014b81119"
        );
        // The dependency object IS the four zero bytes: its name hashes.
        assert_eq!(sha256(&[0, 0, 0, 0]), m.dependencies[0].id.0);
        assert_eq!(
            H8::from_digest(crc32c(&[0, 0, 0, 0]).to_be_bytes()),
            m.dependencies[0].crc32c
        );
    }

    #[test]
    fn canonical_bytes_round_trip_and_the_entry_name_is_their_sha() {
        let m = fixture();
        let bytes = m.canonical_bytes();
        let again = Manifest::parse(&bytes).expect("canonical bytes re-parse");
        assert_eq!(again, m);
        let name = H64::from_digest(sha256(&bytes));
        assert_eq!(name.to_string().len(), 64);
    }

    #[test]
    fn strict_parsing_rejects_before_any_payload_work() {
        assert_corrupt(
            format!("\u{feff}{}", FIXTURE.trim_start()).as_bytes(),
            "BOM",
        );
        assert_corrupt(format!("{FIXTURE} trailing").as_bytes(), "rejected");
        // Duplicate keys: serde's derived struct visitor rejects them.
        assert_corrupt(
            FIXTURE
                .replace(
                    "\"tokens\": [7, 11, 13],",
                    "\"tokens\": [7, 11, 13], \"tokens\": [7, 11, 13],",
                )
                .as_bytes(),
            "rejected",
        );
        // Floats never stand in for integers.
        assert_corrupt(
            FIXTURE.replace("\"q\": 3", "\"q\": 3.0").as_bytes(),
            "rejected",
        );
        assert_corrupt(
            FIXTURE
                .replace(
                    "\"created_unix_ms\": 1700000000000,",
                    "\"created_unix_ms\": 1700000000000, \"surprise\": 1,",
                )
                .as_bytes(),
            "rejected",
        );
        assert_corrupt(
            FIXTURE
                .replace("\"created_unix_ms\": 1700000000000,", "")
                .as_bytes(),
            "rejected",
        );
        // Uppercase hex is not the canonical form.
        assert_corrupt(
            FIXTURE.replace("48674bc7", "48674BC7").as_bytes(),
            "rejected",
        );
        // ring_origin must be present-and-null, not absent.
        assert_corrupt(
            FIXTURE.replace(", \"ring_origin\": null", "").as_bytes(),
            "rejected",
        );
        // Structural cross-field rules.
        assert_corrupt(
            FIXTURE
                .replace("\"p\": 2, \"q\": 3", "\"p\": 2, \"q\": 4")
                .as_bytes(),
            "q is not p+1",
        );
        assert_corrupt(
            FIXTURE
                .replace("\"tail_rows\": 2", "\"tail_rows\": 3")
                .as_bytes(),
            "tail_rows",
        );
        assert_corrupt(
            FIXTURE
                .replace("\"actual_fed_cuts\": [2]", "\"actual_fed_cuts\": [1]")
                .as_bytes(),
            "end at p",
        );
        // The namespace must match the identity.
        assert_corrupt(
            FIXTURE
                .replace("94671bc0719914c5", "94671bc0719914c6")
                .as_bytes(),
            "namespace",
        );
    }

    /// Structural rules easier to reach by mutating a valid manifest than
    /// by string surgery on the fixture.
    #[test]
    fn structural_rules_reject_after_parse() {
        // A dependency nothing references is not publishable coverage.
        let mut m = fixture();
        m.page_versions.clear();
        assert_corrupt(&m.canonical_bytes(), "never referenced");
        // A lying byte_length is decided from the manifest alone, before
        // any file is opened.
        let mut m = fixture();
        m.page_versions[0].byte_length = 8;
        assert_corrupt(&m.canonical_bytes(), "escapes");
        // A block hash that does not match its tokens is corruption.
        let mut m = fixture();
        m.block_hashes[0].0[0] ^= 1;
        assert_corrupt(&m.canonical_bytes(), "block hash");
        // A save point off the lattice grid is refused.
        let mut m = fixture();
        m.provenance.save_lattice.selected_q = vec![4];
        assert_corrupt(&m.canonical_bytes(), "lattice");
    }

    #[test]
    fn foreign_envelopes_are_incompatible_not_corrupt() {
        for (text, why) in [
            (FIXTURE.replace("fifi-kv-v3", "fifi-kv-v9"), "envelope"),
            (
                FIXTURE.replace("\"format_version\": 1", "\"format_version\": 2"),
                "envelope",
            ),
        ] {
            match Manifest::parse(text.as_bytes()) {
                Err(DiskMiss::Incompatible(r)) => assert!(r.contains(why), "{r}"),
                other => panic!("expected Incompatible, got {other:?}"),
            }
        }
    }

    #[test]
    fn a_future_envelope_stays_incompatible_whatever_fields_it_adds() {
        // A version-2 manifest may carry a field this schema has never
        // heard of; without the permissive envelope peek the strict schema
        // reads that as corruption and the record would be quarantined
        // instead of preserved for the newer build.
        let text = FIXTURE
            .replace("\"format_version\": 1", "\"format_version\": 2")
            .replace(
                "\"created_unix_ms\": 1700000000000,",
                "\"created_unix_ms\": 1700000000000, \"v2_field\": true,",
            );
        match Manifest::parse(text.as_bytes()) {
            Err(DiskMiss::Incompatible(r)) => assert!(r.contains("envelope"), "{r}"),
            other => panic!("expected Incompatible, got {other:?}"),
        }
    }

    #[test]
    fn a_save_validates_before_it_publishes_anything() {
        let dir = tempfile::tempdir().unwrap();
        let root = DiskRoot::open_or_create(&dir.path().join("kv"), scope(), engine()).unwrap();
        let payload = [PendingObject {
            id: fixture().dependencies[0].id,
            bytes: &[0, 0, 0, 0],
        }];
        let staging_empty = || {
            std::fs::read_dir(root.path.join("staging"))
                .unwrap()
                .count()
                == 0
        };
        // A manifest the save's own reader would reject (the tokens no
        // longer hash to the stored block hash) must never be published.
        let mut lying = fixture();
        lying.tokens[0] ^= 1;
        assert!(write_entry_unaccounted(&root, &lying, &payload).is_err());
        assert!(staging_empty(), "a refused save left staging residue");
        // An entry billed under another credential scope never adopts the
        // root, exactly as the read path refuses it.
        let mut foreign = fixture();
        foreign.credential_scope = H32::parse(&"d".repeat(32)).unwrap();
        assert!(write_entry_unaccounted(&root, &foreign, &payload).is_err());
        assert!(staging_empty(), "a refused save left staging residue");
        let name = H64::from_digest(sha256(&foreign.canonical_bytes()));
        assert!(!root.entry_path(&name).exists());
    }

    #[test]
    fn publication_follows_its_four_step_order() {
        let dir = tempfile::tempdir().unwrap();
        let root = DiskRoot::open_or_create(&dir.path().join("kv"), scope(), engine()).unwrap();
        let m = fixture();
        let name = write_entry_unaccounted(
            &root,
            &m,
            &[PendingObject {
                id: m.dependencies[0].id,
                bytes: &[0, 0, 0, 0],
            }],
        )
        .unwrap();
        // The publication order leaves no staging residue, exactly one
        // object, one entry.
        assert!(
            std::fs::read_dir(root.path.join("staging"))
                .unwrap()
                .next()
                .is_none()
        );
        let objects: Vec<_> = std::fs::read_dir(root.path.join("objects"))
            .unwrap()
            .collect();
        assert_eq!(objects.len(), 1);
        assert!(root.object_path(&m.dependencies[0].id).is_file());
        assert!(root.entry_path(&name).is_file());
        // The published entry re-reads and re-verifies.
        assert_eq!(root.read_entry(&name).unwrap(), m);
        // Re-publication of the identical save is a no-op that still succeeds.
        write_entry_unaccounted(
            &root,
            &m,
            &[PendingObject {
                id: m.dependencies[0].id,
                bytes: &[0, 0, 0, 0],
            }],
        )
        .unwrap();
        let objects: Vec<_> = std::fs::read_dir(root.path.join("objects"))
            .unwrap()
            .collect();
        assert_eq!(objects.len(), 1, "content-named objects never duplicate");
    }

    #[test]
    fn payloads_that_do_not_match_the_manifest_are_refused() {
        let dir = tempfile::tempdir().unwrap();
        let root = DiskRoot::open_or_create(&dir.path().join("kv"), scope(), engine()).unwrap();
        let m = fixture();
        let wrong = write_entry_unaccounted(
            &root,
            &m,
            &[PendingObject {
                id: m.dependencies[0].id,
                bytes: &[1, 2, 3, 4],
            }],
        );
        match wrong {
            Err(DiskMiss::Corrupt(r)) => assert!(r.contains("hash"), "{r}"),
            other => panic!("expected a hash refusal, got {other:?}"),
        }
        // Nothing leaked into the published namespaces.
        assert!(
            std::fs::read_dir(root.path.join("entries"))
                .unwrap()
                .next()
                .is_none()
        );
    }

    #[test]
    fn published_objects_verify_through_the_o_direct_ring() {
        let dir = tempfile::tempdir().unwrap();
        // tmpfs and some container filesystems refuse O_DIRECT outright; like
        // host_tier's ring test, skip with a printed note where the kernel
        // will not serve the mode instead of failing on environment.
        #[cfg(target_os = "linux")]
        {
            use rustix::fs::OFlags;
            use std::os::unix::fs::OpenOptionsExt;
            let probe = dir.path().join("direct-probe");
            std::fs::write(&probe, vec![0u8; 8192]).unwrap();
            if std::fs::OpenOptions::new()
                .read(true)
                .custom_flags((OFlags::DIRECT).bits() as i32)
                .open(&probe)
                .is_err()
            {
                eprintln!(
                    "direct-read test: O_DIRECT refused on {}; the byte-exact read skips",
                    dir.path().display()
                );
                return;
            }
        }
        let root = DiskRoot::open_or_create(&dir.path().join("kv"), scope(), engine()).unwrap();
        let m = fixture();
        write_entry_unaccounted(
            &root,
            &m,
            &[PendingObject {
                id: m.dependencies[0].id,
                bytes: &[0, 0, 0, 0],
            }],
        )
        .unwrap();
        let mut ring = one_ring();
        let slot = ring.acquire().unwrap();
        verify_dependency(&root, &m.dependencies[0], &mut ring, slot).unwrap();
        ring.abandon(slot).unwrap();
        // A flipped bit is a typed miss decided before any decode.
        let path = root.object_path(&m.dependencies[0].id);
        let mut bytes = std::fs::read(&path).unwrap();
        bytes[2] ^= 1;
        std::fs::write(&path, &bytes).unwrap();
        let mut ring = one_ring();
        let slot = ring.acquire().unwrap();
        match verify_dependency(&root, &m.dependencies[0], &mut ring, slot) {
            Err(DiskMiss::Corrupt(r)) => assert!(r.contains("CRC") || r.contains("hash"), "{r}"),
            other => panic!("expected corruption, got {other:?}"),
        }
        // And an absent object is Absent, not an error to decode.
        std::fs::remove_file(&path).unwrap();
        let mut ring = one_ring();
        let slot = ring.acquire().unwrap();
        assert_eq!(
            verify_dependency(&root, &m.dependencies[0], &mut ring, slot),
            Err(DiskMiss::Absent)
        );
    }

    #[test]
    fn a_fresh_root_creates_directories_and_files_owner_only() {
        let dir = tempfile::tempdir().unwrap();
        let root = DiskRoot::open_or_create(&dir.path().join("kv"), scope(), engine()).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode =
                |p: &std::path::Path| std::fs::metadata(p).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode(&root.path), 0o700);
            for d in ["objects", "entries", "staging"] {
                assert_eq!(mode(&root.path.join(d)), 0o700, "{d}");
            }
            assert_eq!(mode(&root.path.join("CACHE.json")), 0o600);
        }
        // A published entry and its object land owner-only as well.
        let m = fixture();
        let name = write_entry_unaccounted(
            &root,
            &m,
            &[PendingObject {
                id: m.dependencies[0].id,
                bytes: &[0, 0, 0, 0],
            }],
        )
        .unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode =
                |p: &std::path::Path| std::fs::metadata(p).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode(&root.object_path(&m.dependencies[0].id)), 0o600);
            assert_eq!(mode(&root.entry_path(&name)), 0o600);
        }
    }

    #[test]
    fn a_torn_published_manifest_is_corrupt_not_refused() {
        let dir = tempfile::tempdir().unwrap();
        let root = DiskRoot::open_or_create(&dir.path().join("kv"), scope(), engine()).unwrap();
        let m = fixture();
        let name = H64::from_digest(sha256(&m.canonical_bytes()));
        let bytes = m.canonical_bytes();
        let torn = &bytes[..bytes.len() / 2];
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::write(root.entry_path(&name), torn).unwrap();
            std::fs::set_permissions(
                root.entry_path(&name),
                std::fs::Permissions::from_mode(0o600),
            )
            .unwrap();
        }
        match root.read_entry(&name) {
            Err(DiskMiss::Corrupt(_)) => {}
            other => panic!("expected Corrupt for a torn manifest, got {other:?}"),
        }
    }

    #[test]
    fn a_crc_only_mismatch_in_a_placed_manifest_is_corrupt() {
        // The object hashes to its id but the placed manifest carries a
        // wrong CRC32C: the write path refuses such a pair, so this file
        // can only arrive by placement; the read path must name it Corrupt.
        let dir = tempfile::tempdir().unwrap();
        let root = DiskRoot::open_or_create(&dir.path().join("kv"), scope(), engine()).unwrap();
        let m = fixture();
        write_entry_unaccounted(
            &root,
            &m,
            &[PendingObject {
                id: m.dependencies[0].id,
                bytes: &[0, 0, 0, 0],
            }],
        )
        .unwrap();
        let mut lying = m.clone();
        lying.dependencies[0].crc32c = H8::parse(&"f".repeat(8)).unwrap();
        let lying_name = H64::from_digest(sha256(&lying.canonical_bytes()));
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::write(root.entry_path(&lying_name), lying.canonical_bytes()).unwrap();
            std::fs::set_permissions(
                root.entry_path(&lying_name),
                std::fs::Permissions::from_mode(0o600),
            )
            .unwrap();
        }
        root.read_entry(&lying_name).unwrap();
        let mut ring = one_ring();
        let slot = ring.acquire().unwrap();
        match verify_dependency(&root, &lying.dependencies[0], &mut ring, slot) {
            Err(DiskMiss::Corrupt(r)) => assert!(r.contains("CRC"), "{r}"),
            other => panic!("expected a CRC corruption, got {other:?}"),
        }
    }

    #[test]
    fn staging_leftovers_stay_invisible() {
        let dir = tempfile::tempdir().unwrap();
        let root = DiskRoot::open_or_create(&dir.path().join("kv"), scope(), engine()).unwrap();
        // A torn staging manifest naming an entry that "exists" only in
        // staging must not be readable.
        let m = fixture();
        let staged_name = H64::from_digest(sha256(&m.canonical_bytes()));
        std::fs::write(
            root.path
                .join("staging")
                .join(format!("{staged_name}.json")),
            m.canonical_bytes(),
        )
        .unwrap();
        assert_eq!(root.read_entry(&staged_name), Err(DiskMiss::Absent));
    }

    #[test]
    fn a_foreign_credential_cannot_adopt_the_root() {
        let dir = tempfile::tempdir().unwrap();
        let root_path = dir.path().join("kv");
        DiskRoot::open_or_create(&root_path, scope(), engine()).unwrap();
        let other = H32::parse(&"d".repeat(32)).unwrap();
        match DiskRoot::open_or_create(&root_path, other, engine()) {
            Err(DiskMiss::Refused(r)) => assert!(r.contains("credential"), "{r}"),
            other => panic!("expected a scope refusal, got {other:?}"),
        }
    }

    #[test]
    fn a_second_opener_sweeps_a_live_writers_staging_file() {
        // The documented contract: the sweep at open removes even a file
        // a first writer still considers in flight, aborting that save.
        let dir = tempfile::tempdir().unwrap();
        let root_path = dir.path().join("kv");
        let writer = DiskRoot::open_or_create(&root_path, scope(), engine()).unwrap();
        let in_flight = root_path.join("staging").join("live.0.part");
        std::fs::write(&in_flight, b"partial").unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&in_flight, std::fs::Permissions::from_mode(0o600)).unwrap();
        }
        DiskRoot::open_or_create(&root_path, scope(), engine()).unwrap();
        assert!(!in_flight.exists());
        drop(writer);
    }

    #[test]
    fn a_root_that_is_a_symlink_is_refused_naming_the_path_and_the_target() {
        let dir = tempfile::tempdir().unwrap();
        let real = dir.path().join("kv");
        DiskRoot::open_or_create(&real, scope(), engine()).unwrap();
        let link = dir.path().join("link");
        std::os::unix::fs::symlink(&real, &link).unwrap();
        match DiskRoot::open_or_create(&link, scope(), engine()) {
            Err(DiskMiss::Refused(r)) => {
                assert!(r.contains("symbolic link"), "{r}");
                assert!(
                    r.contains(&link.display().to_string()),
                    "names the root: {r}"
                );
                assert!(
                    r.contains(&real.display().to_string()),
                    "names the target: {r}"
                );
            }
            other => panic!("expected a symlink refusal, got {other:?}"),
        }
    }

    /// A temp or cache directory can sit behind a link (macOS keeps /var behind /private): the
    /// root opens through it, records the real path, and a second open by either name finds the
    /// same root.
    #[test]
    fn a_root_below_a_symlinked_directory_opens_at_its_real_path() {
        let dir = tempfile::tempdir().unwrap();
        let real_parent = dir.path().join("real");
        std::fs::create_dir(&real_parent).unwrap();
        let link_parent = dir.path().join("link");
        std::os::unix::fs::symlink(&real_parent, &link_parent).unwrap();
        let through_link = link_parent.join("kv");
        let first = DiskRoot::open_or_create(&through_link, scope(), engine()).unwrap();
        let real_root = std::fs::canonicalize(real_parent.join("kv")).unwrap();
        assert_eq!(first.path, real_root);
        let again = DiskRoot::open_or_create(&real_parent.join("kv"), scope(), engine()).unwrap();
        assert_eq!(again.marker.root_id, first.marker.root_id);
        let created_below =
            DiskRoot::open_or_create(&link_parent.join("a/b/kv"), scope(), engine()).unwrap();
        assert_eq!(
            created_below.path,
            std::fs::canonicalize(real_parent.join("a/b"))
                .unwrap()
                .join("kv")
        );
    }

    #[test]
    fn reopening_completes_an_interrupted_object_install() {
        let dir = tempfile::tempdir().unwrap();
        let root = DiskRoot::open_or_create(&dir.path().join("kv"), scope(), engine()).unwrap();
        let m = fixture();
        // The crash window by hand: the staging file exists and the content
        // name is its second link, so the object sits at nlink 2 and the
        // single-link rule poisons it.
        let staging = root.path.join("staging").join("torn.part");
        {
            use std::os::unix::fs::OpenOptionsExt;
            std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .mode(0o600)
                .open(&staging)
                .and_then(|mut f| std::io::Write::write_all(&mut f, &[0, 0, 0, 0]))
                .unwrap();
        }
        let installed = root.object_path(&m.dependencies[0].id);
        std::fs::hard_link(&staging, &installed).unwrap();
        let mut ring = one_ring();
        let slot = ring.acquire().unwrap();
        assert!(verify_dependency(&root, &m.dependencies[0], &mut ring, slot).is_err());
        ring.abandon(slot).unwrap();
        // Reopen sweeps staging: the leftover disappears and the content
        // name returns to one link with the right bytes.
        let root = DiskRoot::open_or_create(&root.path, scope(), engine()).unwrap();
        assert!(
            std::fs::read_dir(root.path.join("staging"))
                .unwrap()
                .next()
                .is_none()
        );
        let mut ring = one_ring();
        let slot = ring.acquire().unwrap();
        verify_dependency(&root, &m.dependencies[0], &mut ring, slot).unwrap();
        ring.abandon(slot).unwrap();
    }

    #[test]
    fn a_truncated_or_padded_object_is_corrupt_not_refused() {
        let dir = tempfile::tempdir().unwrap();
        let root = DiskRoot::open_or_create(&dir.path().join("kv"), scope(), engine()).unwrap();
        let m = fixture();
        write_entry_unaccounted(
            &root,
            &m,
            &[PendingObject {
                id: m.dependencies[0].id,
                bytes: &[0, 0, 0, 0],
            }],
        )
        .unwrap();
        let object = root.object_path(&m.dependencies[0].id);
        for (label, bytes) in [("truncated", &[][..]), ("padded", &[0u8, 0, 0, 0, 0][..])] {
            std::fs::write(&object, bytes).unwrap();
            let mut ring = one_ring();
            let slot = ring.acquire().unwrap();
            match verify_dependency(&root, &m.dependencies[0], &mut ring, slot) {
                Err(DiskMiss::Corrupt(r)) => {
                    assert!(r.contains("truncated or padded"), "{label}: {r}")
                }
                other => panic!("{label}: expected Corrupt, got {other:?}"),
            }
            ring.abandon(slot).unwrap();
        }
    }

    #[test]
    fn token_equality_is_exact_not_hashed() {
        let m = fixture();
        assert!(m.tokens_equal(&[7, 11, 13]));
        assert!(!m.tokens_equal(&[7, 11, 14]));
    }

    #[test]
    fn a_symlink_swapped_for_a_published_file_is_not_followed() {
        let dir = tempfile::tempdir().unwrap();
        let root = DiskRoot::open_or_create(&dir.path().join("kv"), scope(), engine()).unwrap();
        let m = fixture();
        let name = write_entry_unaccounted(
            &root,
            &m,
            &[PendingObject {
                id: m.dependencies[0].id,
                bytes: &[0, 0, 0, 0],
            }],
        )
        .unwrap();
        // The entry, replaced by a symlink to a byte-perfect copy of
        // itself: the path check refuses before the open, so the swap never
        // reads, even though following the link would "work".
        let decoy = dir.path().join("decoy.json");
        std::fs::write(&decoy, m.canonical_bytes()).unwrap();
        // A perfectly acceptable target (owner-only, single link, exact
        // bytes): only its symlink-ness can cause the refusal, so the
        // test fails if the O_NOFOLLOW defence is ever removed.
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&decoy, std::fs::Permissions::from_mode(0o600)).unwrap();
        }
        let entry = root.entry_path(&name);
        std::fs::remove_file(&entry).unwrap();
        std::os::unix::fs::symlink(&decoy, &entry).unwrap();
        match root.read_entry(&name) {
            // The open itself refuses a symlink now (O_NOFOLLOW), so the
            // swap never reaches the shape checks that named it a
            // non-regular file; any refusal is the defence.
            Err(_) => {}
            other => panic!("expected a refusal, got {other:?}"),
        }
        // The object, likewise: a symlink to the correct object bytes is
        // still refused, and the refusal precedes any hash pass.
        let object = root.object_path(&m.dependencies[0].id);
        let decoy_object = dir.path().join("decoy.bin");
        std::fs::write(&decoy_object, [0u8; 4]).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&decoy_object, std::fs::Permissions::from_mode(0o600))
                .unwrap();
        }
        std::fs::remove_file(&object).unwrap();
        std::os::unix::fs::symlink(&decoy_object, &object).unwrap();
        let mut ring = one_ring();
        let slot = ring.acquire().unwrap();
        match verify_dependency(&root, &m.dependencies[0], &mut ring, slot) {
            // The open refuses a symlink (O_NOFOLLOW) before any hash pass.
            Err(_) => {}
            other => panic!("expected a refusal, got {other:?}"),
        }
        ring.abandon(slot).unwrap();
    }

    #[test]
    fn a_dependency_over_the_cap_is_refused_at_parse() {
        let oversize = FIXTURE.replace("\"file_bytes\": 4", "\"file_bytes\": 1073741825");
        assert_ne!(oversize, FIXTURE, "the surgery must land");
        match Manifest::parse(oversize.as_bytes()) {
            Err(DiskMiss::Corrupt(r)) => assert!(
                r.contains("outside 1..=1073741824") && r.contains("1073741825"),
                "{r}"
            ),
            other => panic!("expected a cap refusal, got {other:?}"),
        }
    }

    #[test]
    fn a_group_readable_published_object_is_refused() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        let root = DiskRoot::open_or_create(&dir.path().join("kv"), scope(), engine()).unwrap();
        let m = fixture();
        write_entry_unaccounted(
            &root,
            &m,
            &[PendingObject {
                id: m.dependencies[0].id,
                bytes: &[0, 0, 0, 0],
            }],
        )
        .unwrap();
        let object = root.object_path(&m.dependencies[0].id);
        std::fs::set_permissions(&object, std::fs::Permissions::from_mode(0o644)).unwrap();
        let mut ring = one_ring();
        let slot = ring.acquire().unwrap();
        match verify_dependency(&root, &m.dependencies[0], &mut ring, slot) {
            Err(DiskMiss::Corrupt(r)) => {
                assert!(r.contains("not a regular"), "{r}")
            }
            other => panic!("expected a refusal, got {other:?}"),
        }
        ring.abandon(slot).unwrap();
    }

    #[test]
    fn object_writer_skips_sync_on_dedup_hit_and_repairs_corrupt() {
        let dir = tempfile::tempdir().unwrap();
        let root = DiskRoot::open_or_create(&dir.path().join("kv"), scope(), engine()).unwrap();
        let data: Vec<u8> = (0..128 * 1024)
            .map(|i| ((i * 29 + 7) & 0xff) as u8)
            .collect();

        let mut w1 = root.begin_object().unwrap();
        w1.write(&data).unwrap();
        let (dep1, installed1) = w1.finish_inner(&root, false).unwrap();
        assert!(installed1);

        let mut w2 = root.begin_object().unwrap();
        w2.write(&data).unwrap();
        let (dep2, installed2) = w2.finish_inner(&root, false).unwrap();
        assert_eq!(dep2, dep1);
        assert!(!installed2);
        assert!(
            root.path
                .join("staging")
                .read_dir()
                .unwrap()
                .next()
                .is_none()
        );

        let mut corrupt_data = data.clone();
        corrupt_data[42] ^= 0xff;
        std::fs::write(root.object_path(&dep1.id), &corrupt_data).unwrap();

        let mut w3 = root.begin_object().unwrap();
        w3.write(&data).unwrap();
        let (dep3, installed3) = w3.finish_inner(&root, false).unwrap();
        assert_eq!(dep3, dep1);
        assert!(installed3);
        assert_eq!(std::fs::read(root.object_path(&dep1.id)).unwrap(), data);
        assert!(
            root.path
                .join("staging")
                .read_dir()
                .unwrap()
                .next()
                .is_none()
        );
    }

    #[test]
    fn object_writer_finish_batched_installs_and_dedups_before_sync_objects() {
        let dir = tempfile::tempdir().unwrap();
        let root = DiskRoot::open_or_create(&dir.path().join("kv"), scope(), engine()).unwrap();
        let data: Vec<u8> = (0..64 * 1024)
            .map(|i| ((i * 31 + 11) & 0xff) as u8)
            .collect();

        let mut w1 = root.begin_object().unwrap();
        w1.write(&data).unwrap();
        let dep1 = w1.finish_batched(&root).unwrap();
        root.sync_objects().unwrap();
        assert_eq!(std::fs::read(root.object_path(&dep1.id)).unwrap(), data);

        let mut w2 = root.begin_object().unwrap();
        w2.write(&data).unwrap();
        let (dep2, installed2) = w2.finish_inner(&root, true).unwrap();
        assert_eq!(dep2, dep1);
        assert!(!installed2);
        assert!(
            root.path
                .join("staging")
                .read_dir()
                .unwrap()
                .next()
                .is_none()
        );
    }

    #[test]
    fn read_object_verified_pipelined_matches_single_ring_and_detects_corrupt_or_sink_err() {
        let dir = tempfile::tempdir().unwrap();
        let root = DiskRoot::open_or_create(&dir.path().join("kv"), scope(), engine()).unwrap();
        let len = 3 * 1024 * 1024 + 777;
        let mut data: Vec<u8> = (0..len).map(|i| ((i * 41 + 19) & 0xff) as u8).collect();
        let mut writer = root.begin_object().unwrap();
        writer.write(&data).unwrap();
        let dep = writer.finish(&root).unwrap();

        let span = (1024 * 1024) + SECTOR as usize;
        let make_ring = || {
            ODirectRing::new(
                NonZeroUsize::new(1).unwrap(),
                NonZeroU64::new(span as u64).unwrap(),
                pinned(span),
            )
            .unwrap()
        };
        let mut r1 = make_ring();
        let mut r2 = make_ring();
        let s1 = r1.acquire().unwrap();
        let s2 = r2.acquire().unwrap();

        let mut out = vec![0u8; len];
        read_object_verified_pipelined(
            &root,
            &dep,
            &mut r1,
            s1,
            Some((&mut r2, s2)),
            &mut |off, bytes| {
                let start = off as usize;
                out[start..start + bytes.len()].copy_from_slice(bytes);
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(out, data);

        // Sink error aborts cleanly mid-stream without panic or stuck ring.
        let err = read_object_verified_pipelined(
            &root,
            &dep,
            &mut r1,
            s1,
            Some((&mut r2, s2)),
            &mut |_, _| Err(DiskMiss::Refused("stop".into())),
        );
        assert!(matches!(err, Err(DiskMiss::Refused(_))));

        // Corrupt byte is caught on the pipelined path.
        data[2 * 1024 * 1024 + 33] ^= 0x80;
        std::fs::write(root.object_path(&dep.id), &data).unwrap();
        let err = read_object_verified_pipelined(
            &root,
            &dep,
            &mut r1,
            s1,
            Some((&mut r2, s2)),
            &mut |_, _| Ok(()),
        );
        assert!(matches!(err, Err(DiskMiss::Corrupt(_))));

        // Same corruption is caught on the page-cache fast path too.
        let err_cached = read_object_verified_pipelined_with_mode(
            &root,
            &dep,
            &mut r1,
            s1,
            Some((&mut r2, s2)),
            true,
            &mut |_, _| Ok(()),
        );
        assert!(matches!(err_cached, Err(DiskMiss::Corrupt(_))));

        // Restoring original bytes matches byte-exact with allow_page_cache = true.
        data[2 * 1024 * 1024 + 33] ^= 0x80;
        std::fs::write(root.object_path(&dep.id), &data).unwrap();
        out.fill(0);
        read_object_verified_pipelined_with_mode(
            &root,
            &dep,
            &mut r1,
            s1,
            Some((&mut r2, s2)),
            true,
            &mut |off, bytes| {
                let start = off as usize;
                out[start..start + bytes.len()].copy_from_slice(bytes);
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(out, data);

        let _ = r1.abandon(s1);
        let _ = r2.abandon(s2);
    }

    #[cfg(all(target_os = "linux", not(target_os = "android")))]
    #[test]
    fn resident_prefix_bytes_tracks_warm_and_empty_objects() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("obj.bin");
        let payload = vec![0x5Au8; 65_536 + 137];
        std::fs::write(&path, &payload).unwrap();
        let file = std::fs::File::open(&path).unwrap();
        assert_eq!(resident_prefix_bytes(&file, 0), 0);
        assert_eq!(
            resident_prefix_bytes(&file, payload.len() as u64),
            payload.len() as u64
        );
    }

    #[cfg(all(target_os = "linux", not(target_os = "android")))]
    #[test]
    fn direct_buffered_read_checks_mincore_and_stop_before_nowait() {
        let dir = tempfile::tempdir().unwrap();
        let root = DiskRoot::open_or_create(&dir.path().join("kv"), scope(), engine()).unwrap();
        let payload: Vec<u8> = (0..(65_536 + 137))
            .map(|i| ((i * 29 + 7) & 0xff) as u8)
            .collect();
        let mut writer = root.begin_object().unwrap();
        writer.write(&payload).unwrap();
        let (dep, _) = writer.finish_inner(&root, false).unwrap();

        // The fast path is expected where the kernel served a resident `NOWAIT` read at the probe.
        // tmpfs returns `EOPNOTSUPP` on the first call, so the buffer stays untouched there.
        let file = std::fs::File::open(root.object_path(&dep.id)).unwrap();
        let fast_path = direct_fast_path_served(&file, dep.file_bytes);
        let mut out = vec![0xA5u8; payload.len()];
        assert_eq!(
            read_object_verified_direct_buffered(&root, &dep, &mut out, || false).unwrap(),
            fast_path,
            "the reader declines only on a residency miss or a refused NOWAIT read"
        );
        if fast_path {
            assert_eq!(out, payload);
        } else {
            assert!(out.iter().all(|&b| b == 0xA5));
        }

        assert!(matches!(
            read_object_verified_direct_buffered(&root, &dep, &mut out, || true),
            Err(DiskMiss::Refused(_))
        ));

        file.sync_all().unwrap();
        crate::weights::page_cache::drop_file_range(&file, 0, dep.file_bytes).unwrap();
        if resident_prefix_bytes(&file, dep.file_bytes) < dep.file_bytes {
            out.fill(0x5Au8);
            assert!(
                !read_object_verified_direct_buffered(&root, &dep, &mut out, || false).unwrap()
            );
            assert!(out.iter().all(|&b| b == 0x5A));
            let mut head = [0u8; 4096];
            std::os::unix::fs::FileExt::read_exact_at(&file, &mut head, 0).unwrap();
            if resident_prefix_bytes(&file, dep.file_bytes) < dep.file_bytes {
                out.fill(0x3Cu8);
                assert!(
                    !read_object_verified_direct_buffered(&root, &dep, &mut out, || false).unwrap()
                );
                assert!(out.iter().all(|&b| b == 0x3C));
            }
        }
    }

    #[test]
    fn object_writer_parallel_write_matches_digest_and_rejects_after_failure() {
        let dir = tempfile::tempdir().unwrap();
        let root = DiskRoot::open_or_create(&dir.path().join("kv"), scope(), engine()).unwrap();
        let first_len = 2 * 1024 * 1024 + 13_579;
        let tail_len = 4096;
        let all: Vec<u8> = (0..first_len + tail_len)
            .map(|i| ((i * 37 + 13) & 0xff) as u8)
            .collect();

        let mut writer = root.begin_object().unwrap();
        writer.write(&all[..first_len]).unwrap();
        writer.write(&all[first_len..]).unwrap();
        let (dep, installed) = writer.finish_inner(&root, false).unwrap();
        assert!(installed);
        assert_eq!(dep.file_bytes, all.len() as u64);
        assert_eq!(dep.id, H64::from_digest(sha256(&all)));
        assert_eq!(dep.crc32c, H8::from_digest(crc32c(&all).to_be_bytes()));
        assert_eq!(std::fs::read(root.object_path(&dep.id)).unwrap(), all);

        root.inject_partial_write_failure
            .store(true, std::sync::atomic::Ordering::Relaxed);
        let mut failed_writer = root.begin_object().unwrap();
        assert!(matches!(
            failed_writer.write(&all[..first_len]),
            Err(DiskMiss::Refused(_))
        ));
        root.inject_partial_write_failure
            .store(false, std::sync::atomic::Ordering::Relaxed);
        assert!(matches!(
            failed_writer.write(b"after-error"),
            Err(DiskMiss::Refused(_))
        ));
        assert!(matches!(
            failed_writer.finish_inner(&root, false),
            Err(DiskMiss::Refused(_))
        ));
        assert!(
            root.path
                .join("staging")
                .read_dir()
                .unwrap()
                .next()
                .is_none()
        );
    }

    #[test]
    fn write_verify_pool_matches_digest_across_objects_and_recovers_after_error() {
        let dir = tempfile::tempdir().unwrap();
        let root = DiskRoot::open_or_create(&dir.path().join("kv"), scope(), engine()).unwrap();
        let mut pool = WriteVerifyPool::new().unwrap();
        let first_len = 2 * 1024 * 1024 + 13_579;
        let tail_len = 4096;
        let all = std::sync::Arc::new(
            (0..first_len + tail_len)
                .map(|i| ((i * 53 + 7) & 0xff) as u8)
                .collect::<Vec<u8>>(),
        );

        for _ in 0..3 {
            let mut writer = root.begin_object().unwrap();
            writer
                .write_arc(&all, 0..first_len, Some(&mut pool))
                .unwrap();
            writer
                .write_arc(&all, first_len..first_len + tail_len, Some(&mut pool))
                .unwrap();
            let (dep, _) = writer.finish_inner(&root, false).unwrap();
            assert_eq!(dep.file_bytes, all.len() as u64);
            assert_eq!(dep.id, H64::from_digest(sha256(&all)));
            assert_eq!(dep.crc32c, H8::from_digest(crc32c(&all).to_be_bytes()));
        }

        // Injected partial write failure leaves the reusable pool healthy for subsequent saves.
        root.inject_partial_write_failure
            .store(true, std::sync::atomic::Ordering::Relaxed);
        let mut failed_writer = root.begin_object().unwrap();
        assert!(matches!(
            failed_writer.write_arc(&all, 0..first_len, Some(&mut pool)),
            Err(DiskMiss::Refused(_))
        ));
        root.inject_partial_write_failure
            .store(false, std::sync::atomic::Ordering::Relaxed);
        let mut recovered = root.begin_object().unwrap();
        recovered
            .write_arc(&all, 0..first_len + tail_len, Some(&mut pool))
            .unwrap();
        let (dep, _) = recovered.finish_inner(&root, false).unwrap();
        assert_eq!(dep.id, H64::from_digest(sha256(&all)));
        assert_eq!(dep.crc32c, H8::from_digest(crc32c(&all).to_be_bytes()));
    }

    fn assert_verify_object_cases(len: usize, flip_idx: usize) {
        use std::os::unix::fs::{MetadataExt, PermissionsExt};
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("obj");
        let mut data: Vec<u8> = (0..len).map(|i| ((i * 53 + 11) & 0xff) as u8).collect();
        std::fs::write(&path, &data).unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600)).unwrap();
        let id = H64::from_digest(sha256(&data));
        let crc = H8::from_digest(crc32c(&data).to_be_bytes());
        let uid = std::fs::metadata(&path).unwrap().uid();
        verify_object_bytes(&path, &id, len as u64, crc, uid).unwrap();

        data[flip_idx] ^= 0x01;
        std::fs::write(&path, &data).unwrap();
        assert!(matches!(
            verify_object_bytes(&path, &id, len as u64, crc, uid),
            Err(DiskMiss::Corrupt(_))
        ));

        data[flip_idx] ^= 0x01;
        std::fs::write(&path, &data[..len - 1]).unwrap();
        assert!(matches!(
            verify_object_bytes(&path, &id, len as u64, crc, uid),
            Err(DiskMiss::Corrupt(_))
        ));

        data.push(0x42);
        std::fs::write(&path, &data).unwrap();
        assert!(matches!(
            verify_object_bytes(&path, &id, len as u64, crc, uid),
            Err(DiskMiss::Corrupt(_))
        ));
    }

    #[test]
    fn verify_object_bytes_streams_exact_short_long_and_corrupt() {
        assert_verify_object_cases(64 * 1024 * 2 + 1234, 64 * 1024 * 2 + 7);
    }

    #[test]
    fn verify_object_bytes_parallel_streams_exact_short_long_and_corrupt() {
        assert_verify_object_cases(1024 * 1024 + 256 * 1024 + 1234, 1024 * 1024 + 7);
    }

    #[test]
    fn verify_object_bytes_parallel_boundary_and_crc_mismatch() {
        use std::os::unix::fs::{MetadataExt, PermissionsExt};
        let len = VERIFY_PARALLEL_MIN_BYTES as usize;
        assert_verify_object_cases(len, len - 1);

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("obj-boundary");
        let data: Vec<u8> = (0..len).map(|i| ((i * 71 + 3) & 0xff) as u8).collect();
        std::fs::write(&path, &data).unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600)).unwrap();
        let id = H64::from_digest(sha256(&data));
        let mut bad_crc = crc32c(&data).to_be_bytes();
        bad_crc[3] ^= 0x01;
        let bad_crc = H8::from_digest(bad_crc);
        let good_crc = H8::from_digest(crc32c(&data).to_be_bytes());
        let uid = std::fs::metadata(&path).unwrap().uid();

        assert!(matches!(
            verify_object_bytes(&path, &id, len as u64, bad_crc, uid),
            Err(DiskMiss::Corrupt(_))
        ));

        let file = std::fs::File::open(&path).unwrap();
        assert!(matches!(
            verify_object_bytes_parallel(&file, &id, (len - 1) as u64, good_crc),
            Err(DiskMiss::Corrupt(_))
        ));
        let file = std::fs::File::open(&path).unwrap();
        assert!(matches!(
            verify_object_bytes_parallel(&file, &id, (len + 1) as u64, good_crc),
            Err(DiskMiss::Corrupt(_))
        ));
    }

    #[test]
    fn a_group_accessible_root_directory_refuses_reopen() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        let root_path = dir.path().join("kv");
        DiskRoot::open_or_create(&root_path, scope(), engine()).unwrap();
        std::fs::set_permissions(&root_path, std::fs::Permissions::from_mode(0o755)).unwrap();
        match DiskRoot::open_or_create(&root_path, scope(), engine()) {
            Err(DiskMiss::Refused(r)) => assert!(r.contains("owner-only"), "{r}"),
            other => panic!("expected a directory refusal, got {other:?}"),
        }
    }
}
