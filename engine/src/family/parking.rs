//! Conversation parking (CPU mechanics): a host byte-budgeted
//! LRU store of parked conversation states, keyed by identity and
//! token prefix. The identity is the pack fingerprint (model), the
//! pinned chat-template digest, the cache-config hash (kv profile,
//! prefill numeric path, row block, context limit, layer major), the
//! format version, the profile and the image list; identities are
//! assembled in `flint::park_identity`. This module is the store, its
//! exact byte accounting and its tests; the device-side wiring (cut at
//! the server `keep` position, upload through the pinned staging pair,
//! adoption as the restored prefix) is not part of this module.

use crate::EngError;
use std::mem::size_of;

/// The KV profile a park was taken under. A park restores only into the
/// same profile: parked bytes are the profile's own encoding (q8 codes
/// stay q8), so cross-profile adoption is refused rather than lossy.
/// KV dtype stays a per-profile parameter; nothing here locks it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum ParkProfile {
    F16,
    Q8,
    AsymmetricQ8KF16,
}

/// Region of a parked payload being staged through the ping-pong buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum StagingRegion {
    State,
    KvRows,
}

/// A single bounded staging chunk for asynchronous H2D/D2H transfer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct StagingChunk {
    /// Alternating staging buffer slot (`0` or `1`).
    pub(crate) buffer_slot: u8,
    /// Whether this chunk belongs to `State` or `KvRows`.
    pub(crate) region: StagingRegion,
    /// Byte offset within the payload slice (`state` or `kv_rows`).
    pub(crate) src_offset: usize,
    /// Number of bytes in this chunk (`<= stage_bytes`).
    pub(crate) len: usize,
}

/// The stable identity half of a park key: everything a restore must
/// match exactly before token-prefix matching may even look at entries.
/// `model` is the pack fingerprint (sha256 of the pack's SHA256SUMS
/// manifest, or of all shards in name order when the pack ships none);
/// `template` is the chat-template content hash; `cache_config` is a
/// hash of everything the payload encoding depends on beside the
/// profile (serialized row-block size and layout constants) — a
/// requantized or relaid-out model can never restore another's park,
/// the same rule as the upstream tier-3 fingerprint; `format` is the
/// payload layout version. `images` reserves the per-image content
/// hashes of image turns from the start, so a park that ever carries
/// images never matches one that does not.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ParkIdentity {
    pub(crate) model: [u8; 32],
    pub(crate) template: [u8; 32],
    pub(crate) cache_config: [u8; 32],
    pub(crate) format: u32,
    pub(crate) profile: ParkProfile,
    pub(crate) images: Vec<[u8; 32]>,
}

/// Identity of a parked conversation state: the stable half plus the
/// token prefix that was parked.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ParkKey {
    pub(crate) identity: ParkIdentity,
    pub(crate) tokens: Vec<u32>,
}

/// The park payload layout version. Bump when `ParkedPayload`'s
/// encoding changes: an old-format park then simply never matches a
/// new-format identity, so no stale bytes can restore.
pub(crate) const PARK_FORMAT_VERSION: u32 = 1;

impl ParkKey {
    /// Logical byte size this key charges against the park budget: the
    /// identity's fixed bytes (three 32-byte hashes, the format version
    /// and the profile tag) plus the variable bytes (4 per token id, 32
    /// per reserved image hash). Logical, not exact: container and
    /// struct overhead is not charged. Charging the variable bytes
    /// bounds key-only growth: no count of tiny parks can grow memory
    /// outside the budget.
    pub(crate) fn byte_len(&self) -> u64 {
        let fixed = 3 * size_of::<[u8; 32]>() + size_of::<u32>() + size_of::<ParkProfile>();
        (fixed
            + self.tokens.len() * size_of::<u32>()
            + self.identity.images.len() * size_of::<[u8; 32]>()) as u64
    }
}

/// A `(ParkKey, ParkedPayload)` pair returned on eviction or refusal.
pub(crate) type ParkedEntryPair = (ParkKey, ParkedPayload);

/// The serialized state of a parked conversation: the checkpoint payload
/// (recurrent/conv/PLE and QSA-ring state) and the K/V rows, both in the
/// profile's own encoding. `encode`/`decode` round-trip exactly; there is
/// no lossy step anywhere in the park path.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ParkedPayload {
    pub(crate) state: Vec<u8>,
    pub(crate) kv_rows: Vec<u8>,
}

impl ParkedPayload {
    /// Logical byte size this payload charges against the park budget.
    pub(crate) fn byte_len(&self) -> u64 {
        (self.state.len() + self.kv_rows.len()) as u64
    }

    pub(crate) fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(16 + self.state.len() + self.kv_rows.len());
        out.extend_from_slice(&(self.state.len() as u64).to_le_bytes());
        out.extend_from_slice(&self.state);
        out.extend_from_slice(&(self.kv_rows.len() as u64).to_le_bytes());
        out.extend_from_slice(&self.kv_rows);
        out
    }

    pub(crate) fn decode(bytes: &[u8]) -> Result<Self, EngError> {
        let short = |what: &str| EngError::Checkpoint(format!("parked payload truncated: {what}"));
        let (len, rest) = bytes
            .split_at_checked(8)
            .ok_or_else(|| short("state length"))?;
        let state_len = usize::try_from(u64::from_le_bytes(len.try_into().expect("8 bytes")))
            .map_err(|_| short("state length overflows usize"))?;
        let state = rest
            .split_at_checked(state_len)
            .ok_or_else(|| short("state bytes"))?
            .0;
        let rest = &rest[state_len..];
        let (len, rest) = rest.split_at_checked(8).ok_or_else(|| short("kv length"))?;
        let kv_len = usize::try_from(u64::from_le_bytes(len.try_into().expect("8 bytes")))
            .map_err(|_| short("kv length overflows usize"))?;
        let kv_rows = rest
            .split_at_checked(kv_len)
            .ok_or_else(|| short("kv bytes"))?
            .0;
        if !rest[kv_len..].is_empty() {
            return Err(EngError::Checkpoint(
                "parked payload has trailing bytes".to_string(),
            ));
        }
        Ok(Self {
            state: state.to_vec(),
            kv_rows: kv_rows.to_vec(),
        })
    }

    /// Generates a bounded double-buffer staging plan splitting payload sections
    /// into chunks of at most `stage_bytes` with alternating ping-pong `buffer_slot` (`0` or `1`).
    pub(crate) fn staging_chunks(&self, stage_bytes: usize) -> Result<Vec<StagingChunk>, EngError> {
        if stage_bytes == 0 {
            return Err(EngError::BadRequest(
                "staging_chunks requires stage_bytes >= 1".to_string(),
            ));
        }

        let mut chunks = Vec::new();
        let mut slot_toggle = 0u8;

        let mut state_offset = 0;
        while state_offset < self.state.len() {
            let chunk_len = std::cmp::min(stage_bytes, self.state.len() - state_offset);
            chunks.push(StagingChunk {
                buffer_slot: slot_toggle,
                region: StagingRegion::State,
                src_offset: state_offset,
                len: chunk_len,
            });
            slot_toggle = 1 - slot_toggle;
            state_offset += chunk_len;
        }

        let mut kv_offset = 0;
        while kv_offset < self.kv_rows.len() {
            let chunk_len = std::cmp::min(stage_bytes, self.kv_rows.len() - kv_offset);
            chunks.push(StagingChunk {
                buffer_slot: slot_toggle,
                region: StagingRegion::KvRows,
                src_offset: kv_offset,
                len: chunk_len,
            });
            slot_toggle = 1 - slot_toggle;
            kv_offset += chunk_len;
        }

        Ok(chunks)
    }

    /// Reassembles `ParkedPayload` from transferred chunks after D2H capture verification,
    /// verifying exact coverage without gaps, overlaps, invalid buffer slots, or out-of-bounds writes.
    pub(crate) fn reassemble_from_chunks(
        state_len: usize,
        kv_len: usize,
        chunks: &[(StagingChunk, &[u8])],
    ) -> Result<Self, EngError> {
        let mut state = vec![0u8; state_len];
        let mut kv_rows = vec![0u8; kv_len];
        let mut state_covered = vec![false; state_len];
        let mut kv_covered = vec![false; kv_len];

        for (chunk, bytes) in chunks {
            if chunk.buffer_slot > 1 {
                return Err(EngError::Checkpoint(format!(
                    "invalid staging buffer slot {}: expected 0 or 1",
                    chunk.buffer_slot
                )));
            }
            if bytes.len() != chunk.len {
                return Err(EngError::Checkpoint(format!(
                    "staging chunk byte len mismatch: expected {}, got {}",
                    chunk.len,
                    bytes.len()
                )));
            }
            match chunk.region {
                StagingRegion::State => {
                    let end = chunk.src_offset.checked_add(chunk.len).ok_or_else(|| {
                        EngError::Checkpoint("state staging chunk offset overflow".to_string())
                    })?;
                    if end > state_len {
                        return Err(EngError::Checkpoint(format!(
                            "state staging chunk out of bounds: end {end} > state_len {state_len}"
                        )));
                    }
                    for (i, &b) in bytes.iter().enumerate() {
                        let pos = chunk.src_offset + i;
                        if state_covered[pos] {
                            return Err(EngError::Checkpoint(format!(
                                "state staging chunk overlap at index {pos}"
                            )));
                        }
                        state[pos] = b;
                        state_covered[pos] = true;
                    }
                }
                StagingRegion::KvRows => {
                    let end = chunk.src_offset.checked_add(chunk.len).ok_or_else(|| {
                        EngError::Checkpoint("kv_rows staging chunk offset overflow".to_string())
                    })?;
                    if end > kv_len {
                        return Err(EngError::Checkpoint(format!(
                            "kv_rows staging chunk out of bounds: end {end} > kv_len {kv_len}"
                        )));
                    }
                    for (i, &b) in bytes.iter().enumerate() {
                        let pos = chunk.src_offset + i;
                        if kv_covered[pos] {
                            return Err(EngError::Checkpoint(format!(
                                "kv_rows staging chunk overlap at index {pos}"
                            )));
                        }
                        kv_rows[pos] = b;
                        kv_covered[pos] = true;
                    }
                }
            }
        }

        if !state_covered.iter().all(|&c| c) {
            return Err(EngError::Checkpoint(
                "state payload reassembly has gaps or missing bytes".to_string(),
            ));
        }
        if !kv_covered.iter().all(|&c| c) {
            return Err(EngError::Checkpoint(
                "kv_rows payload reassembly has gaps or missing bytes".to_string(),
            ));
        }

        Ok(Self { state, kv_rows })
    }
}

#[derive(Clone)]
struct ParkEntry {
    key: ParkKey,
    payload: ParkedPayload,
    clean_shadow: bool,
    pinned: bool,
}

impl ParkEntry {
    fn charge(&self) -> u64 {
        self.key.byte_len() + self.payload.byte_len()
    }
}

/// Exact point-in-time snapshot of [`ParkStore`] entries and LRU order for transactional rollback.
#[cfg_attr(not(any(test, feature = "native-cuda")), allow(dead_code))]
#[derive(Clone)]
pub(crate) struct ParkStoreSnapshot {
    entries: Vec<ParkEntry>,
    used: u64,
}

/// The host-tier park store: LRU entries under one absolute byte budget
/// (`conversation_cache_bytes`; 0 = parking off). The store refuses the
/// park, never the process: when the payload cannot fit even after
/// evicting every evictable entry, `park` returns false and the store is
/// unchanged. Accounting is logical bytes: `used_bytes` always
/// equals the sum of each stored entry's key and payload charge
/// bytes (container and struct overhead is not counted).
pub(crate) struct ParkStore {
    /// LRU order: least recently used first.
    entries: Vec<ParkEntry>,
    budget: u64,
    used: u64,
}

impl ParkStore {
    pub(crate) fn new(budget_bytes: u64) -> Self {
        Self {
            entries: Vec::new(),
            budget: budget_bytes,
            used: 0,
        }
    }

    pub(crate) fn budget_bytes(&self) -> u64 {
        self.budget
    }

    pub(crate) fn used_bytes(&self) -> u64 {
        self.used
    }

    pub(crate) fn len(&self) -> usize {
        self.entries.len()
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Updates `clean_shadow` on the entry matching `key`; returns `false` if absent.
    #[cfg_attr(not(any(test, feature = "native-cuda")), allow(dead_code))]
    pub(crate) fn set_clean_shadow(&mut self, key: &ParkKey, clean: bool) -> bool {
        if let Some(entry) = self.entries.iter_mut().find(|e| e.key == *key) {
            entry.clean_shadow = clean;
            true
        } else {
            false
        }
    }

    /// Pins or unpins an entry against eviction (used to protect same-step promotions).
    #[cfg_attr(not(any(test, feature = "native-cuda")), allow(dead_code))]
    pub(crate) fn set_pinned(&mut self, key: &ParkKey, pinned: bool) -> bool {
        if let Some(entry) = self.entries.iter_mut().find(|e| e.key == *key) {
            entry.pinned = pinned;
            true
        } else {
            false
        }
    }

    /// Captures an exact snapshot of entries and LRU order for transactional rollback.
    #[cfg_attr(not(any(test, feature = "native-cuda")), allow(dead_code))]
    pub(crate) fn snapshot(&self) -> ParkStoreSnapshot {
        ParkStoreSnapshot {
            entries: self.entries.clone(),
            used: self.used,
        }
    }

    /// Restores entries and exact LRU order from [`Self::snapshot`].
    #[cfg_attr(not(any(test, feature = "native-cuda")), allow(dead_code))]
    pub(crate) fn restore_snapshot(&mut self, snap: ParkStoreSnapshot) {
        self.entries = snap.entries;
        self.used = snap.used;
    }

    /// Returns `Some(clean_shadow)` if `key` is resident in the store.
    #[cfg_attr(not(any(test, feature = "native-cuda")), allow(dead_code))]
    pub(crate) fn is_clean_shadow(&self, key: &ParkKey) -> Option<bool> {
        self.entries
            .iter()
            .find(|e| e.key == *key)
            .map(|e| e.clean_shadow)
    }

    /// Removes `key` from the store, releasing its byte charge and returning its payload.
    #[cfg_attr(not(any(test, feature = "native-cuda")), allow(dead_code))]
    pub(crate) fn remove(&mut self, key: &ParkKey) -> Option<ParkedPayload> {
        let pos = self.entries.iter().position(|e| e.key == *key)?;
        let removed = self.entries.remove(pos);
        self.used -= removed.charge();
        Some(removed.payload)
    }

    /// Free budget bytes plus the total charge of unpinned entries marked `clean_shadow == true`.
    #[cfg_attr(not(any(test, feature = "native-cuda")), allow(dead_code))]
    pub(crate) fn evictable_clean_plus_free_bytes(&self) -> u64 {
        let clean_bytes: u64 = self
            .entries
            .iter()
            .filter(|e| !e.pinned && e.clean_shadow)
            .map(ParkEntry::charge)
            .sum();
        (self.budget - self.used) + clean_bytes
    }

    /// Parks `payload` under `key`. The charge is the payload plus the
    /// key's bytes, evicting LRU entries until it fits; refuses (returns
    /// false, store otherwise unchanged) when the charge alone exceeds
    /// the budget — for budget 0 that is every park, since any key
    /// charges at least its fixed bytes (parking off). Replacing the same
    /// key charges only once and a refused replacement keeps the old
    /// entry.
    pub(crate) fn park(&mut self, key: ParkKey, payload: ParkedPayload) -> bool {
        self.park_with_evictions(key, payload).is_ok()
    }

    /// Parks `payload` under `key`, returning any LRU entries evicted to stay
    /// within the byte budget. Returns `Err((key, payload))` unchanged when the
    /// single entry charge exceeds the store budget.
    /// A `(ParkKey, ParkedPayload)` entry returned on eviction or refusal.
    pub(crate) fn park_with_evictions(
        &mut self,
        key: ParkKey,
        payload: ParkedPayload,
    ) -> Result<Vec<ParkedEntryPair>, Box<ParkedEntryPair>> {
        self.park_with_evictions_shadow(key, payload, false)
            .map(|evicted| evicted.into_iter().map(|(k, p, _)| (k, p)).collect())
    }

    /// Parks `payload` under `key` with an explicit `clean_shadow` flag, evicting the oldest
    /// `clean_shadow == true` entries before falling back to oldest `clean_shadow == false`
    /// entries, and returning `(key, payload, clean_shadow)` for each evicted entry.
    pub(crate) fn park_with_evictions_shadow(
        &mut self,
        key: ParkKey,
        payload: ParkedPayload,
        clean_shadow: bool,
    ) -> Result<Vec<(ParkKey, ParkedPayload, bool)>, Box<ParkedEntryPair>> {
        let charge = key.byte_len() + payload.byte_len();
        if charge > self.budget {
            return Err(Box::new((key, payload)));
        }
        let pinned_other_bytes: u64 = self
            .entries
            .iter()
            .filter(|e| e.pinned && e.key != key)
            .map(ParkEntry::charge)
            .sum();
        if self.budget - pinned_other_bytes < charge {
            return Err(Box::new((key, payload)));
        }
        if let Some(pos) = self.entries.iter().position(|e| e.key == key) {
            self.used -= self.entries[pos].charge();
            self.entries.remove(pos);
        }
        // Overflow-safe room check: `used <= budget` always holds, so the
        // subtraction cannot underflow and no `used + charge` is computed.
        let mut evicted_out = Vec::new();
        while self.budget - self.used < charge {
            let Some(victim_pos) = self
                .entries
                .iter()
                .position(|e| !e.pinned && e.clean_shadow)
                .or_else(|| self.entries.iter().position(|e| !e.pinned))
            else {
                return Err(Box::new((key, payload)));
            };
            let evicted = self.entries.remove(victim_pos);
            self.used -= evicted.charge();
            evicted_out.push((evicted.key, evicted.payload, evicted.clean_shadow));
        }
        self.used += charge;
        self.entries.push(ParkEntry {
            key,
            payload,
            clean_shadow,
            pinned: false,
        });
        Ok(evicted_out)
    }

    /// The longest restore for `prompt`: the entry whose full identity
    /// matches and whose tokens are a prefix of `prompt`, maximal in
    /// tokens. The match may cover the entire `prompt` (`matched ==
    /// prompt.len()`): the caller must still evaluate at least one fresh
    /// token of its own — restore never short-circuits generation.
    /// Restoring touches the entry (LRU): a conversation in active
    /// rotation is the last thing evicted.
    pub(crate) fn restore(
        &mut self,
        prompt: &[u32],
        identity: &ParkIdentity,
    ) -> Option<(usize, ParkedPayload)> {
        let best = self
            .entries
            .iter()
            .enumerate()
            .filter(|(_, e)| {
                e.key.identity == *identity
                    && e.key.tokens.len() <= prompt.len()
                    && e.key.tokens.iter().zip(prompt).all(|(k, p)| k == p)
            })
            .max_by_key(|(_, e)| e.key.tokens.len())
            .map(|(pos, _)| pos)?;
        let entry = self.entries.remove(best);
        let matched = entry.key.tokens.len();
        let payload = entry.payload.clone();
        // Reinsert at the MRU end: the restore marks the conversation live.
        self.entries.push(entry);
        Some((matched, payload))
    }

    /// Bounded restore considering only entries where `e.key.tokens.len() + leave_tail <= prompt.len()`
    /// (`leave_tail >= 1`), picking the longest admissible prefix and updating LRU order.
    pub(crate) fn restore_bounded(
        &mut self,
        prompt: &[u32],
        identity: &ParkIdentity,
        leave_tail: usize,
    ) -> Option<(usize, ParkedPayload)> {
        if leave_tail == 0 {
            return None;
        }
        let best = self
            .entries
            .iter()
            .enumerate()
            .filter(|(_, e)| {
                e.key.identity == *identity
                    && e.key
                        .tokens
                        .len()
                        .checked_add(leave_tail)
                        .is_some_and(|limit| limit <= prompt.len())
                    && e.key.tokens.iter().zip(prompt).all(|(k, p)| k == p)
            })
            .max_by_key(|(_, e)| e.key.tokens.len())
            .map(|(pos, _)| pos)?;
        let entry = self.entries.remove(best);
        let matched = entry.key.tokens.len();
        let payload = entry.payload.clone();
        self.entries.push(entry);
        Some((matched, payload))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ident(profile: ParkProfile) -> ParkIdentity {
        ParkIdentity {
            model: [1; 32],
            template: [2; 32],
            cache_config: [4; 32],
            format: PARK_FORMAT_VERSION,
            profile,
            images: Vec::new(),
        }
    }

    fn key(tokens: &[u32], profile: ParkProfile) -> ParkKey {
        ParkKey {
            identity: ident(profile),
            tokens: tokens.to_vec(),
        }
    }

    fn payload(state: usize, kv: usize) -> ParkedPayload {
        ParkedPayload {
            state: vec![0xA5; state],
            kv_rows: vec![0x5A; kv],
        }
    }

    #[test]
    fn key_charge_is_pinned_and_the_budget_edge_admits() {
        // The fixed identity charge: three 32-byte hashes, the format
        // version, and the one-byte (repr(u8)) profile tag. A new key
        // field must change both sides here.
        let bare = key(&[], ParkProfile::F16);
        assert_eq!(bare.byte_len(), 3 * 32 + 4 + 1);
        assert_eq!(bare.byte_len(), 101);
        // A charge exactly at the budget is admitted, filling it.
        let mut store = ParkStore::new(101);
        assert!(store.park(
            bare,
            ParkedPayload {
                state: Vec::new(),
                kv_rows: Vec::new(),
            }
        ));
        assert_eq!(store.used_bytes(), store.budget_bytes());
    }

    #[test]
    fn accounting_is_exact_and_replacement_charges_once() {
        let mut store = ParkStore::new(1_000);
        let first = (key(&[1, 2, 3], ParkProfile::F16), payload(100, 50));
        assert!(store.park(first.0.clone(), first.1.clone()));
        assert_eq!(store.used_bytes(), first.0.byte_len() + first.1.byte_len());
        let second = (key(&[1, 2, 3], ParkProfile::F16), payload(200, 0));
        assert!(store.park(second.0.clone(), second.1.clone()));
        assert_eq!(
            store.used_bytes(),
            second.0.byte_len() + second.1.byte_len()
        );
        assert_eq!(store.len(), 1);
        assert_eq!(
            store.entries.iter().map(|e| e.charge()).sum::<u64>(),
            store.used_bytes()
        );
    }

    #[test]
    fn over_budget_park_is_refused_and_the_store_is_unchanged() {
        let mut store = ParkStore::new(200);
        assert!(store.park(key(&[1], ParkProfile::F16), payload(60, 0)));
        let used = store.used_bytes();
        assert!(!store.park(key(&[2], ParkProfile::F16), payload(120, 0)));
        assert_eq!(store.used_bytes(), used);
        assert_eq!(store.len(), 1);
    }

    #[test]
    fn budget_zero_is_off() {
        let mut store = ParkStore::new(0);
        assert!(!store.park(key(&[1], ParkProfile::F16), payload(1, 1)));
        assert!(store.is_empty());
    }

    #[test]
    fn duplicate_repark_larger_than_budget_keeps_the_old_entry() {
        let mut store = ParkStore::new(200);
        assert!(store.park(key(&[1], ParkProfile::F16), payload(50, 0)));
        assert!(!store.park(key(&[1], ParkProfile::F16), payload(200, 0)));
        let (matched, got) = store
            .restore(&[1], &ident(ParkProfile::F16))
            .expect("the refused re-park keeps the old entry");
        assert_eq!(matched, 1);
        assert_eq!(got, payload(50, 0));
    }

    #[test]
    fn park_evicts_lru_until_it_fits() {
        let mut store = ParkStore::new(400);
        assert!(store.park(key(&[1], ParkProfile::F16), payload(90, 0)));
        assert!(store.park(key(&[2], ParkProfile::F16), payload(90, 0)));
        assert!(store.park(key(&[3], ParkProfile::F16), payload(90, 0)));
        assert_eq!(store.len(), 2);
        assert!(
            store.restore(&[1], &ident(ParkProfile::F16)).is_none(),
            "the evicted entry is gone through the whole eviction chain"
        );
        assert!(store.restore(&[2], &ident(ParkProfile::F16)).is_some());
    }

    #[test]
    fn restore_takes_the_longest_token_prefix() {
        let mut store = ParkStore::new(10_000);
        assert!(store.park(key(&[1, 2, 3, 4], ParkProfile::F16), payload(1, 1)));
        assert!(store.park(key(&[1, 2], ParkProfile::F16), payload(1, 1)));
        let (matched, _) = store
            .restore(&[1, 2, 3, 4, 5], &ident(ParkProfile::F16))
            .expect("longest prefix wins");
        assert_eq!(matched, 4);
        let (matched, _) = store
            .restore(&[1, 2, 9], &ident(ParkProfile::F16))
            .expect("shorter entry matches the divergent prompt");
        assert_eq!(matched, 2);
        assert!(store.restore(&[9, 9], &ident(ParkProfile::F16)).is_none());
    }

    #[test]
    fn restore_never_crosses_cache_config_or_format() {
        let mut store = ParkStore::new(10_000);
        assert!(store.park(key(&[1, 2], ParkProfile::F16), payload(1, 1)));
        // A different cache layout (row-block size, layout constants)
        // parks beside the original and never restores it.
        let mut reconfigured = ident(ParkProfile::F16);
        reconfigured.cache_config = [9; 32];
        assert!(store.park(
            ParkKey {
                identity: reconfigured.clone(),
                tokens: vec![1, 2],
            },
            payload(2, 2)
        ));
        let (matched, got) = store
            .restore(&[1, 2], &ident(ParkProfile::F16))
            .expect("the original cache config still matches its own park");
        assert_eq!(matched, 2);
        assert_eq!(got, payload(1, 1), "the reconfigured park must not win");
        let (matched, got) = store
            .restore(&[1, 2], &reconfigured)
            .expect("the reconfigured identity restores its own park");
        assert_eq!(matched, 2);
        assert_eq!(got, payload(2, 2));
        // A layout-version change never matches either side.
        let mut bumped = ident(ParkProfile::F16);
        bumped.format = PARK_FORMAT_VERSION + 1;
        assert!(
            store.restore(&[1, 2], &bumped).is_none(),
            "a bumped park-format version never matches"
        );
    }

    #[test]
    fn restore_never_crosses_model_template_profile_or_images() {
        let mut store = ParkStore::new(10_000);
        assert!(store.park(key(&[1, 2], ParkProfile::F16), payload(1, 1)));
        let mut other_model = ident(ParkProfile::F16);
        other_model.model = [9; 32];
        assert!(
            store.restore(&[1, 2], &other_model).is_none(),
            "different model never matches"
        );
        let mut other_template = ident(ParkProfile::F16);
        other_template.template = [9; 32];
        assert!(
            store.restore(&[1, 2], &other_template).is_none(),
            "different template never matches"
        );
        assert!(
            store.restore(&[1, 2], &ident(ParkProfile::Q8)).is_none(),
            "different profile never matches"
        );
        // Two parks over the same tokens that differ ONLY in the image
        // list, with distinct payloads so a wrong restore is observable.
        let mut imaged = ident(ParkProfile::F16);
        imaged.images = vec![[7; 32]];
        assert!(store.park(
            ParkKey {
                identity: imaged.clone(),
                tokens: vec![1, 2],
            },
            payload(3, 1)
        ));
        let (matched, got) = store
            .restore(&[1, 2], &ident(ParkProfile::F16))
            .expect("the imageless prompt restores the imageless park");
        assert_eq!(matched, 2);
        assert_eq!(
            got,
            payload(1, 1),
            "the imageless prompt must not restore the imaged park"
        );
        let (matched, got) = store
            .restore(&[1, 2], &imaged)
            .expect("the imaged prompt restores the imaged park");
        assert_eq!(matched, 2);
        assert_eq!(
            got,
            payload(3, 1),
            "the imaged prompt must not restore the imageless park"
        );
        let mut only_imageless = ParkStore::new(10_000);
        assert!(only_imageless.park(key(&[1, 2], ParkProfile::F16), payload(1, 1)));
        assert!(
            only_imageless.restore(&[1, 2], &imaged).is_none(),
            "an imaged prompt never restores an imageless park"
        );
        let mut only_imaged = ParkStore::new(10_000);
        assert!(only_imaged.park(
            ParkKey {
                identity: imaged,
                tokens: vec![1, 2],
            },
            payload(3, 1)
        ));
        assert!(
            only_imaged
                .restore(&[1, 2], &ident(ParkProfile::F16))
                .is_none(),
            "an imageless prompt never restores an imaged park"
        );
    }

    #[test]
    fn restore_touches_lru_so_live_conversations_are_evicted_last() {
        let mut store = ParkStore::new(400);
        assert!(store.park(key(&[1], ParkProfile::F16), payload(90, 0)));
        assert!(store.park(key(&[2], ParkProfile::F16), payload(90, 0)));
        // Touch the first entry.
        store.restore(&[1, 5], &ident(ParkProfile::F16));
        // A park that needs room evicts the untouched (second) entry.
        assert!(store.park(key(&[3], ParkProfile::F16), payload(90, 0)));
        assert!(store.restore(&[2], &ident(ParkProfile::F16)).is_none());
        assert!(store.restore(&[1], &ident(ParkProfile::F16)).is_some());
    }

    #[test]
    fn payload_round_trip_is_byte_exact() {
        let p = payload(1_024, 2_048);
        let bytes = p.encode();
        assert_eq!(ParkedPayload::decode(&bytes).expect("decode"), p);
        assert_eq!(bytes.len() as u64, p.byte_len() + 16);
    }

    #[test]
    fn payload_decode_rejects_impossible_lengths() {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&u64::MAX.to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes());
        assert!(ParkedPayload::decode(&bytes).is_err());
    }

    #[test]
    fn payload_decode_rejects_corruption() {
        let bytes = ParkedPayload {
            state: vec![1; 10],
            kv_rows: Vec::new(),
        }
        .encode();
        let mut corrupt = bytes.clone();
        corrupt[0] ^= 0xFF;
        assert!(ParkedPayload::decode(&corrupt).is_err());
        let mut trailing = bytes;
        trailing.push(0);
        assert!(ParkedPayload::decode(&trailing).is_err());
        let mut truncated = trailing;
        truncated.pop();
        assert!(ParkedPayload::decode(&truncated[..truncated.len() - 1]).is_err());
    }

    #[test]
    fn staging_chunks_ping_pong_and_reassembly_round_trip() {
        let p = ParkedPayload {
            state: vec![1, 2, 3, 4, 5],
            kv_rows: vec![10, 20, 30],
        };
        let stage_bytes = 2;
        let chunks = p.staging_chunks(stage_bytes).expect("staging chunks");
        assert!(!chunks.is_empty());

        // Verify slot alternation (0, 1, 0, 1...) and invalid buffer_slot rejection
        for (i, chunk) in chunks.iter().enumerate() {
            assert_eq!(chunk.buffer_slot, (i % 2) as u8);
        }
        assert!(
            ParkedPayload::reassemble_from_chunks(
                0,
                0,
                &[(
                    StagingChunk {
                        buffer_slot: 2,
                        region: StagingRegion::State,
                        src_offset: 0,
                        len: 0,
                    },
                    &[][..]
                )]
            )
            .is_err()
        );

        // Collect chunk data for reassembly
        let chunk_data: Vec<(StagingChunk, Vec<u8>)> = chunks
            .iter()
            .map(|c| {
                let src = match c.region {
                    StagingRegion::State => &p.state,
                    StagingRegion::KvRows => &p.kv_rows,
                };
                let slice = src[c.src_offset..c.src_offset + c.len].to_vec();
                (*c, slice)
            })
            .collect();

        let chunk_refs: Vec<(StagingChunk, &[u8])> =
            chunk_data.iter().map(|(c, b)| (*c, b.as_slice())).collect();

        let reassembled =
            ParkedPayload::reassemble_from_chunks(5, 3, &chunk_refs).expect("reassemble");
        assert_eq!(reassembled, p);
    }

    #[test]
    fn restore_bounded_enforces_leave_tail() {
        let mut store = ParkStore::new(100_000);
        // Park snapshot at 1024 tokens and 1800 tokens.
        assert!(store.park(
            key(&(0..1024).collect::<Vec<_>>(), ParkProfile::F16),
            payload(10, 10)
        ));
        assert!(store.park(
            key(&(0..1800).collect::<Vec<_>>(), ParkProfile::F16),
            payload(20, 20)
        ));
        assert_eq!(store.len(), 2);

        let prompt: Vec<u32> = (0..2000).collect();
        assert!(
            store
                .restore_bounded(&prompt, &ident(ParkProfile::F16), 0)
                .is_none()
        );
        // With leave_tail = 576:
        // - 1800-token park leaves 200 tokens (< 576), so it is skipped.
        // - 1024-token park leaves 976 tokens (>= 576), so it is selected.
        let (matched, got) = store
            .restore_bounded(&prompt, &ident(ParkProfile::F16), 576)
            .expect("restore_bounded picks valid entry");
        assert_eq!(matched, 1024);
        assert_eq!(got, payload(10, 10));

        // With leave_tail = 100: both are eligible, longest wins (1800).
        let (matched, _) = store
            .restore_bounded(&prompt, &ident(ParkProfile::F16), 100)
            .expect("longest valid");
        assert_eq!(matched, 1800);
    }

    #[test]
    fn clean_shadow_entries_evict_before_older_sole_cold_entries() {
        // Each key(&[n], F16) charges 101 + 4 = 105 B; payload(95, 0) charges 95 B -> 200 B/entry.
        // Budget 400 B holds 2 entries; inserting a 3rd evicts 1 entry.
        let mut store = ParkStore::new(400);
        let k_sole = key(&[1], ParkProfile::F16);
        let k_shadow = key(&[2], ParkProfile::F16);
        let k_new = key(&[3], ParkProfile::F16);

        assert!(store.park(k_sole.clone(), payload(95, 0)));
        assert!(store.park(k_shadow.clone(), payload(95, 0)));
        // Mark the newer entry as clean_shadow = true; the older entry stays clean_shadow = false.
        assert!(store.set_clean_shadow(&k_shadow, true));
        assert!(!store.set_clean_shadow(&key(&[99], ParkProfile::F16), true));
        assert_eq!(store.evictable_clean_plus_free_bytes(), 200);

        // Inserting k_new must evict k_shadow (clean_shadow = true), preserving older k_sole.
        let evicted = store
            .park_with_evictions(k_new.clone(), payload(95, 0))
            .expect("park k_new");
        assert_eq!(evicted.len(), 1);
        assert_eq!(evicted[0].0, k_shadow);
        assert_eq!(store.evictable_clean_plus_free_bytes(), 0);

        assert!(store.restore(&[1], &ident(ParkProfile::F16)).is_some());
        assert!(store.restore(&[2], &ident(ParkProfile::F16)).is_none());
        assert!(store.restore(&[3], &ident(ParkProfile::F16)).is_some());

        // Removing an entry releases its byte charge accurately.
        assert!(store.remove(&k_sole).is_some());
        assert!(store.remove(&k_sole).is_none());
        assert_eq!(store.used_bytes(), 200);
        assert_eq!(store.evictable_clean_plus_free_bytes(), 200);
    }

    #[test]
    fn pinned_protection_and_snapshot_rollback_preserve_order_and_entries() {
        let mut store = ParkStore::new(400);
        let k1 = key(&[1], ParkProfile::F16);
        let k2 = key(&[2], ParkProfile::F16);
        let k3 = key(&[3], ParkProfile::F16);
        let k4 = key(&[4], ParkProfile::F16);

        assert!(store.park(k1.clone(), payload(95, 0)));
        assert!(store.park(k2.clone(), payload(95, 0)));
        assert!(store.set_pinned(&k1, true));
        assert!(store.set_pinned(&k2, true));
        // Both entries pinned -> new insert refuses without evicting anything.
        assert!(
            store
                .park_with_evictions(k3.clone(), payload(95, 0))
                .is_err()
        );
        assert_eq!(store.len(), 2);

        // Snapshot before replacement + eviction, verify restore_snapshot restores LRU order & replaced payload.
        assert!(store.set_pinned(&k2, false));
        let snap = store.snapshot();
        let ev = store
            .park_with_evictions(k4.clone(), payload(95, 0))
            .expect("evicts unpinned k2 while k1 stays pinned");
        assert_eq!(ev.len(), 1);
        assert_eq!(ev[0].0, k2);
        assert!(store.restore(&[1], &ident(ParkProfile::F16)).is_some());
        assert!(store.restore(&[2], &ident(ParkProfile::F16)).is_none());

        store.restore_snapshot(snap);
        assert_eq!(store.used_bytes(), 400);
        assert!(store.restore(&[2], &ident(ParkProfile::F16)).is_some());
        assert!(store.restore(&[4], &ident(ParkProfile::F16)).is_none());
        // k1 was still pinned, so even after restoring k2 (moving k2 to MRU), inserting k3 evicts k2 (not pinned k1).
        assert!(
            store
                .park_with_evictions(k3.clone(), payload(95, 0))
                .is_ok()
        );
        assert!(store.restore(&[1], &ident(ParkProfile::F16)).is_some());
    }
}
