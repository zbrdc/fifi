//! Conversation parking (CPU mechanics): a host byte-budgeted LRU store of parked conversation
//! states, keyed by identity and token prefix. The identity holds the pack fingerprint (model), the
//! pinned chat-template digest, the format version, the profile, and the image list. It also holds
//! the cache-config hash (kv profile, prefill numeric path, row block, context limit, layer major).
//! `flint::park_identity` assembles identities. This module contains the store, its exact byte
//! accounting, and its tests. The device-side wiring (cut at the server `keep` position, upload
//! through the pinned staging pair, and adoption as the restored prefix) is outside this module.

use crate::EngError;
use crate::family::prefix_index::TokenPrefixIndex;
use std::collections::HashMap;
use std::mem::size_of;
use std::sync::Arc;

/// The KV profile under which a park was taken. A park restores only into the same profile.
/// Parked bytes keep the profile's own encoding (q8 codes stay q8), so the store refuses
/// cross-profile adoption instead of making it lossy. KV dtype stays a per-profile parameter.
/// Nothing here locks it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub(crate) enum ParkProfile {
    F16,
    Q8,
    AsymmetricQ8KF16,
    /// Four-byte elements, no scales: the GDP families' F32 visits (#752).
    F32,
}

/// Region of a parked payload being staged through the ping-pong buffer.
#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum StagingRegion {
    State,
    KvRows,
}

/// A single bounded staging chunk for asynchronous H2D/D2H transfer.
#[cfg(test)]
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

/// The stable identity half of a park key: everything a restore must match exactly
/// before token-prefix matching can look at entries. `model` is the pack fingerprint. It is the
/// sha256 of the pack's SHA256SUMS manifest, or of all shards in name order for a pack without one.
/// `template` is the chat-template content hash. For `SessionParkStore`,
/// `park_template_digest(tokenizer_digest, adapter_digest)` binds both tokenizer
/// and chat-template/adapter identities so neither can alias. `cache_config` is a hash of
/// everything the payload encoding depends on beside the profile (serialized row-block size
/// and layout constants). Thus a requantized or relaid-out model can never restore another model's
/// park, following the upstream tier-3 fingerprint rule. `format` is the payload layout version.
/// `images` reserves the per-image content hashes of image turns from the start. Thus a park with
/// images never matches a park without images.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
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
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct ParkKey {
    pub(crate) identity: ParkIdentity,
    pub(crate) tokens: Vec<u32>,
}

/// The park payload layout version. Bump this value on any change to `ParkedPayload`'s encoding. An
/// old-format park then never matches a new-format identity, so no stale bytes can restore.
pub(crate) const PARK_FORMAT_VERSION: u32 = 1;

impl ParkKey {
    /// Logical byte size this key charges against the park budget. It sums the identity's fixed
    /// bytes (three 32-byte hashes, the format version, and the profile tag) plus the variable
    /// bytes. The variable bytes are 4 per token id and 32 per reserved image hash. This count is
    /// logical, not exact: container and struct overhead is not charged. Charging the variable
    /// bytes bounds key-only growth, so no count of tiny parks can grow memory outside the budget.
    pub(crate) fn byte_len(&self) -> u64 {
        let fixed = 3 * size_of::<[u8; 32]>() + size_of::<u32>() + size_of::<ParkProfile>();
        (fixed
            + self.tokens.len() * size_of::<u32>()
            + self.identity.images.len() * size_of::<[u8; 32]>()) as u64
    }
}

/// A `(ParkKey, ParkedPayload)` pair returned on eviction or refusal.
pub(crate) type ParkedEntryPair = (ParkKey, ParkedPayload);

/// Shared eviction entry `(key, payload, clean_shadow)` returned without copying payloads.
pub(crate) type EvictedArcEntry = (Arc<ParkKey>, Arc<ParkedPayload>, bool);

/// The serialized state of a parked conversation: the checkpoint payload (recurrent/conv/PLE
/// and QSA-ring state) and the K/V rows. Both stay in the profile's own encoding. `encode`/`decode`
/// round-trip exactly. The park path has no lossy step.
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
    #[cfg(test)]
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

    /// Reassembles `ParkedPayload` from transferred chunks after a D2H capture check, checking
    /// exact coverage without gaps, overlaps, invalid buffer slots, or out-of-bounds writes.
    #[cfg(test)]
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

const TIER_CLEAN: usize = 0;
const TIER_LIVE: usize = 1;
const TIER_SHARED: usize = 2;
const TIER_PINNED: usize = 3;
const NUM_TIERS: usize = 4;

#[inline]
fn tier_of(pinned: bool, clean_shadow: bool, shared_hot: bool) -> usize {
    if pinned {
        TIER_PINNED
    } else if clean_shadow {
        TIER_CLEAN
    } else if shared_hot {
        TIER_SHARED
    } else {
        TIER_LIVE
    }
}

#[derive(Clone)]
struct ParkNode {
    key: Arc<ParkKey>,
    tokens_arc: Arc<[u32]>,
    payload: Arc<ParkedPayload>,
    charge: u64,
    clean_shadow: bool,
    shared_hot: bool,
    pinned: bool,
    prev: Option<usize>,
    next: Option<usize>,
}

impl ParkNode {
    #[inline]
    fn tier(&self) -> usize {
        tier_of(self.pinned, self.clean_shadow, self.shared_hot)
    }
}

/// Exact point-in-time snapshot of [`ParkStore`] entries and LRU order for transactional rollback.
///
/// Keys and payloads are reference-counted (`Arc`), so capturing a snapshot never deep-copies
/// stored KV byte buffers.
#[cfg_attr(not(any(test, feature = "native-cuda")), allow(dead_code))]
#[derive(Clone)]
pub(crate) struct ParkStoreSnapshot {
    nodes: Vec<Option<ParkNode>>,
    free: Vec<usize>,
    by_key: HashMap<Arc<ParkKey>, usize>,
    tier_head: [Option<usize>; NUM_TIERS],
    tier_tail: [Option<usize>; NUM_TIERS],
    used: u64,
    pinned_bytes: u64,
    clean_unpinned_bytes: u64,
    shared_unpinned_bytes: u64,
}

enum ParkUndoOp {
    Removed {
        idx: usize,
        key: Arc<ParkKey>,
        tokens_arc: Arc<[u32]>,
        payload: Arc<ParkedPayload>,
        charge: u64,
        clean_shadow: bool,
        shared_hot: bool,
        pinned: bool,
        prev: Option<usize>,
        next: Option<usize>,
    },
    Inserted {
        idx: usize,
        pushed_new_slot: bool,
    },
    MovedToTail {
        idx: usize,
        old_prev: Option<usize>,
        old_next: Option<usize>,
    },
    FlagsChanged {
        idx: usize,
        clean_shadow: bool,
        shared_hot: bool,
        pinned: bool,
        old_prev: Option<usize>,
        old_next: Option<usize>,
    },
}

/// Delta-sized LIFO undo log for [`ParkStore`] transactions (`O(1)` start, `O(delta)` rollback).
///
/// Avoids cloning `nodes`, `by_key`, or bumping payload `Arc` counts on untouched entries.
#[derive(Default)]
pub(crate) struct ParkUndoLog {
    ops: Vec<ParkUndoOp>,
}

impl ParkUndoLog {
    pub(crate) fn new() -> Self {
        Self { ops: Vec::new() }
    }
}

/// The host-tier park store: LRU entries under one absolute byte budget
/// (`conversation_cache_bytes`, where 0 turns parking off). The store refuses the park, never the
/// process. For a payload that cannot fit even after evicting every evictable entry, `park`
/// returns false and leaves the store unchanged. Accounting uses logical bytes. `used_bytes`
/// always equals the sum of each stored entry's key and payload charge bytes (excluding container
/// and struct overhead).
pub(crate) struct ParkStore {
    /// Four tier-indexed intrusive LRU doubly-linked lists (`tier_head` = LRU, `tier_tail` = MRU)
    /// ordered `TIER_CLEAN`, `TIER_LIVE`, `TIER_SHARED`, `TIER_PINNED`, with an O(1) key index.
    /// Cross-tier flag transitions append to the destination tier's MRU tail. Undo replays exact
    /// prior `(prev, next)` placement within the original tier.
    nodes: Vec<Option<ParkNode>>,
    free: Vec<usize>,
    by_key: HashMap<Arc<ParkKey>, usize>,
    prefix_index: HashMap<ParkIdentity, TokenPrefixIndex<usize>>,
    tier_head: [Option<usize>; NUM_TIERS],
    tier_tail: [Option<usize>; NUM_TIERS],
    budget: u64,
    used: u64,
    pinned_bytes: u64,
    clean_unpinned_bytes: u64,
    shared_unpinned_bytes: u64,
}

impl ParkStore {
    pub(crate) fn new(budget_bytes: u64) -> Self {
        Self {
            nodes: Vec::new(),
            free: Vec::new(),
            by_key: HashMap::new(),
            prefix_index: HashMap::new(),
            tier_head: [None; NUM_TIERS],
            tier_tail: [None; NUM_TIERS],
            budget: budget_bytes,
            used: 0,
            pinned_bytes: 0,
            clean_unpinned_bytes: 0,
            shared_unpinned_bytes: 0,
        }
    }

    pub(crate) fn budget_bytes(&self) -> u64 {
        self.budget
    }

    pub(crate) fn used_bytes(&self) -> u64 {
        self.used
    }

    pub(crate) fn len(&self) -> usize {
        self.by_key.len()
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.by_key.is_empty()
    }

    fn unlink(&mut self, idx: usize, tier: usize) {
        let (prev, next) = {
            let node = self.nodes[idx].as_mut().expect("live park node");
            let p = node.prev.take();
            let n = node.next.take();
            (p, n)
        };
        match prev {
            Some(p) => self.nodes[p].as_mut().expect("prev park node").next = next,
            None => self.tier_head[tier] = next,
        }
        match next {
            Some(n) => self.nodes[n].as_mut().expect("next park node").prev = prev,
            None => self.tier_tail[tier] = prev,
        }
    }

    fn push_tail(&mut self, idx: usize, tier: usize) {
        let old_tail = self.tier_tail[tier];
        {
            let node = self.nodes[idx].as_mut().expect("live park node");
            node.prev = old_tail;
            node.next = None;
        }
        match old_tail {
            Some(t) => self.nodes[t].as_mut().expect("tail park node").next = Some(idx),
            None => self.tier_head[tier] = Some(idx),
        }
        self.tier_tail[tier] = Some(idx);
    }

    fn move_to_tail(&mut self, idx: usize) {
        let tier = self.nodes[idx].as_ref().expect("live park node").tier();
        if self.tier_tail[tier] == Some(idx) {
            return;
        }
        self.unlink(idx, tier);
        self.push_tail(idx, tier);
    }

    fn splice_between(
        &mut self,
        idx: usize,
        tier: usize,
        prev: Option<usize>,
        next: Option<usize>,
    ) {
        {
            let node = self.nodes[idx].as_mut().expect("live park node");
            node.prev = prev;
            node.next = next;
        }
        match prev {
            Some(p) => self.nodes[p].as_mut().expect("prev park node").next = Some(idx),
            None => self.tier_head[tier] = Some(idx),
        }
        match next {
            Some(n) => self.nodes[n].as_mut().expect("next park node").prev = Some(idx),
            None => self.tier_tail[tier] = Some(idx),
        }
    }

    fn adjust_tier_bytes(
        &mut self,
        charge: u64,
        pinned: bool,
        clean_shadow: bool,
        shared_hot: bool,
        add: bool,
    ) {
        let target = if pinned {
            &mut self.pinned_bytes
        } else if clean_shadow {
            &mut self.clean_unpinned_bytes
        } else if shared_hot {
            &mut self.shared_unpinned_bytes
        } else {
            return;
        };
        if add {
            *target += charge;
        } else {
            *target -= charge;
        }
    }

    fn move_to_tail_logged(&mut self, idx: usize, undo: Option<&mut ParkUndoLog>) {
        let (tier, old_prev, old_next) = {
            let node = self.nodes[idx].as_ref().expect("live park node");
            (node.tier(), node.prev, node.next)
        };
        if self.tier_tail[tier] == Some(idx) {
            return;
        }
        if let Some(log) = undo {
            log.ops.push(ParkUndoOp::MovedToTail {
                idx,
                old_prev,
                old_next,
            });
        }
        self.unlink(idx, tier);
        self.push_tail(idx, tier);
    }

    /// Applies `update` to `(clean_shadow, shared_hot, pinned)` for `key`. It moves the entry
    /// between tier lists on a tier change. It records the prior state in a supplied `undo` log.
    pub(crate) fn set_flags_logged(
        &mut self,
        key: &ParkKey,
        update: impl FnOnce(bool, bool, bool) -> (bool, bool, bool),
        undo: Option<&mut ParkUndoLog>,
    ) -> bool {
        let Some(&idx) = self.by_key.get(key) else {
            return false;
        };
        let (charge, prev_clean, prev_shared, prev_pinned, old_prev, old_next) = {
            let node = self.nodes[idx].as_ref().expect("live park node");
            (
                node.charge,
                node.clean_shadow,
                node.shared_hot,
                node.pinned,
                node.prev,
                node.next,
            )
        };
        let (new_clean, new_shared, new_pinned) = update(prev_clean, prev_shared, prev_pinned);
        if (prev_clean, prev_shared, prev_pinned) != (new_clean, new_shared, new_pinned) {
            if let Some(log) = undo {
                log.ops.push(ParkUndoOp::FlagsChanged {
                    idx,
                    clean_shadow: prev_clean,
                    shared_hot: prev_shared,
                    pinned: prev_pinned,
                    old_prev,
                    old_next,
                });
            }
            let old_tier = tier_of(prev_pinned, prev_clean, prev_shared);
            let new_tier = tier_of(new_pinned, new_clean, new_shared);
            self.adjust_tier_bytes(charge, prev_pinned, prev_clean, prev_shared, false);
            {
                let node = self.nodes[idx].as_mut().expect("live park node");
                node.clean_shadow = new_clean;
                node.shared_hot = new_shared;
                node.pinned = new_pinned;
            }
            self.adjust_tier_bytes(charge, new_pinned, new_clean, new_shared, true);
            if old_tier != new_tier {
                self.unlink(idx, old_tier);
                self.push_tail(idx, new_tier);
            }
        }
        true
    }

    fn remove_idx_logged(&mut self, idx: usize, undo: Option<&mut ParkUndoLog>) -> ParkNode {
        if let Some(log) = undo {
            let node = self.nodes[idx].as_ref().expect("live park node");
            log.ops.push(ParkUndoOp::Removed {
                idx,
                key: Arc::clone(&node.key),
                tokens_arc: Arc::clone(&node.tokens_arc),
                payload: Arc::clone(&node.payload),
                charge: node.charge,
                clean_shadow: node.clean_shadow,
                shared_hot: node.shared_hot,
                pinned: node.pinned,
                prev: node.prev,
                next: node.next,
            });
        }
        self.remove_idx(idx)
    }

    fn remove_idx(&mut self, idx: usize) -> ParkNode {
        let tier = self.nodes[idx].as_ref().expect("live park node").tier();
        self.unlink(idx, tier);
        let node = self.nodes[idx].take().expect("live park node");
        self.free.push(idx);
        self.by_key.remove(&node.key);
        if let Some(trie) = self.prefix_index.get_mut(&node.key.identity) {
            let removed = trie.remove_matching(&node.key.tokens, |&v| v == idx);
            debug_assert_eq!(removed, Some(idx));
            if trie.is_empty() {
                self.prefix_index.remove(&node.key.identity);
            }
        }
        self.used -= node.charge;
        self.adjust_tier_bytes(
            node.charge,
            node.pinned,
            node.clean_shadow,
            node.shared_hot,
            false,
        );
        node
    }

    /// Replays a [`ParkUndoLog`] in strict LIFO order, restoring exact entries, flags, byte
    /// counters, freelist state, and per-tier doubly-linked LRU order in `O(delta)`.
    pub(crate) fn rollback_undo(&mut self, mut undo: ParkUndoLog) {
        while let Some(op) = undo.ops.pop() {
            match op {
                ParkUndoOp::Inserted {
                    idx,
                    pushed_new_slot,
                } => {
                    let tier = self.nodes[idx].as_ref().expect("live park node").tier();
                    debug_assert_eq!(self.tier_tail[tier], Some(idx));
                    let _ = self.remove_idx(idx);
                    if pushed_new_slot {
                        let popped_free = self.free.pop();
                        debug_assert_eq!(popped_free, Some(idx));
                        let popped_node = self.nodes.pop();
                        debug_assert!(matches!(popped_node, Some(None)));
                    }
                }
                ParkUndoOp::Removed {
                    idx,
                    key,
                    tokens_arc,
                    payload,
                    charge,
                    clean_shadow,
                    shared_hot,
                    pinned,
                    prev,
                    next,
                } => {
                    debug_assert!(self.nodes[idx].is_none());
                    let popped = self.free.pop();
                    debug_assert_eq!(popped, Some(idx));
                    let tier = tier_of(pinned, clean_shadow, shared_hot);
                    self.nodes[idx] = Some(ParkNode {
                        key: Arc::clone(&key),
                        tokens_arc: Arc::clone(&tokens_arc),
                        payload,
                        charge,
                        clean_shadow,
                        shared_hot,
                        pinned,
                        prev: None,
                        next: None,
                    });
                    self.splice_between(idx, tier, prev, next);
                    self.prefix_index
                        .entry(key.identity.clone())
                        .or_default()
                        .insert(tokens_arc, idx);
                    self.by_key.insert(key, idx);
                    self.used += charge;
                    self.adjust_tier_bytes(charge, pinned, clean_shadow, shared_hot, true);
                }
                ParkUndoOp::MovedToTail {
                    idx,
                    old_prev,
                    old_next,
                } => {
                    let tier = self.nodes[idx].as_ref().expect("live park node").tier();
                    self.unlink(idx, tier);
                    self.splice_between(idx, tier, old_prev, old_next);
                }
                ParkUndoOp::FlagsChanged {
                    idx,
                    clean_shadow,
                    shared_hot,
                    pinned,
                    old_prev,
                    old_next,
                } => {
                    let (charge, cur_p, cur_c, cur_s) = {
                        let node = self.nodes[idx].as_ref().expect("live park node");
                        (node.charge, node.pinned, node.clean_shadow, node.shared_hot)
                    };
                    let cur_tier = tier_of(cur_p, cur_c, cur_s);
                    let old_tier = tier_of(pinned, clean_shadow, shared_hot);
                    self.adjust_tier_bytes(charge, cur_p, cur_c, cur_s, false);
                    {
                        let node = self.nodes[idx].as_mut().expect("live park node");
                        node.clean_shadow = clean_shadow;
                        node.shared_hot = shared_hot;
                        node.pinned = pinned;
                    }
                    self.adjust_tier_bytes(charge, pinned, clean_shadow, shared_hot, true);
                    if cur_tier != old_tier {
                        self.unlink(idx, cur_tier);
                        self.splice_between(idx, old_tier, old_prev, old_next);
                    }
                }
            }
        }
    }

    #[inline]
    fn find_lru_victim(&self) -> Option<usize> {
        self.tier_head[TIER_CLEAN]
            .or(self.tier_head[TIER_LIVE])
            .or(self.tier_head[TIER_SHARED])
    }

    /// Read-only admissibility check mirroring [`Self::park_with_evictions_shadow_arc`] eviction
    /// order (Tier 0 `clean_shadow` -> Tier 1 single-anchor -> Tier 2 `shared_hot`) without
    /// cloning the store or bumping payload `Arc` counts.
    ///
    /// Returns `true` iff `key` with `charge` fits while every evicted victim satisfies `pred`. It
    /// runs in `O(1)` with sufficient free space and `O(victims)` otherwise. It never scans pinned
    /// or higher-tier blocks.
    pub(crate) fn can_evict_to_fit_matching(
        &self,
        key: &ParkKey,
        charge: u64,
        allow_shared_hot: bool,
        mut pred: impl FnMut(&ParkKey) -> bool,
    ) -> bool {
        if charge > self.budget {
            return false;
        }
        let existing_idx = self.by_key.get(key).copied();
        let (existing_charge, existing_pinned, existing_clean, existing_shared) = existing_idx
            .and_then(|idx| self.nodes[idx].as_ref())
            .map_or((0, false, false, false), |node| {
                (node.charge, node.pinned, node.clean_shadow, node.shared_hot)
            });
        let pinned_other_bytes =
            self.pinned_bytes - if existing_pinned { existing_charge } else { 0 };
        if self.budget - pinned_other_bytes < charge {
            return false;
        }
        let available = (self.budget - self.used).saturating_add(existing_charge);
        let need = charge.saturating_sub(available);
        if need == 0 {
            return true;
        }
        let remaining_clean = self.clean_unpinned_bytes
            - if !existing_pinned && existing_clean {
                existing_charge
            } else {
                0
            };
        let remaining_tier1 = self
            .used
            .saturating_sub(self.pinned_bytes)
            .saturating_sub(self.clean_unpinned_bytes)
            .saturating_sub(self.shared_unpinned_bytes)
            - if !existing_pinned && !existing_clean && !existing_shared {
                existing_charge
            } else {
                0
            };
        let remaining_shared = if allow_shared_hot {
            self.shared_unpinned_bytes
                - if !existing_pinned && !existing_clean && existing_shared {
                    existing_charge
                } else {
                    0
                }
        } else {
            0
        };
        if need
            > remaining_clean
                .saturating_add(remaining_tier1)
                .saturating_add(remaining_shared)
        {
            return false;
        }
        let mut freed = 0u64;
        let tiers: &[usize] = if allow_shared_hot {
            &[TIER_CLEAN, TIER_LIVE, TIER_SHARED]
        } else {
            &[TIER_CLEAN, TIER_LIVE]
        };
        for &tier in tiers {
            let mut cur = self.tier_head[tier];
            while let Some(idx) = cur {
                let node = self.nodes[idx].as_ref().expect("live park node");
                debug_assert!(node.charge > 0);
                cur = node.next;
                if Some(idx) == existing_idx {
                    continue;
                }
                if !pred(&node.key) {
                    return false;
                }
                freed = freed.saturating_add(node.charge);
                if freed >= need {
                    return true;
                }
            }
        }
        false
    }

    /// Updates `clean_shadow` on the entry matching `key`. Returns `false` for an absent key.
    #[cfg_attr(not(any(test, feature = "native-cuda")), allow(dead_code))]
    pub(crate) fn set_clean_shadow(&mut self, key: &ParkKey, clean: bool) -> bool {
        self.set_clean_shadow_logged(key, clean, None)
    }

    pub(crate) fn set_clean_shadow_logged(
        &mut self,
        key: &ParkKey,
        clean: bool,
        undo: Option<&mut ParkUndoLog>,
    ) -> bool {
        self.set_flags_logged(key, |_, shared, pinned| (clean, shared, pinned), undo)
    }

    /// Marks an entry as shared across multiple live anchors (`shared_hot`) so LRU eviction
    /// spills single-anchor entries before shared prefix blocks.
    #[cfg_attr(not(any(test, feature = "native-cuda")), allow(dead_code))]
    pub(crate) fn set_shared_hot(&mut self, key: &ParkKey, shared: bool) -> bool {
        self.set_shared_hot_logged(key, shared, None)
    }

    pub(crate) fn set_shared_hot_logged(
        &mut self,
        key: &ParkKey,
        shared: bool,
        undo: Option<&mut ParkUndoLog>,
    ) -> bool {
        self.set_flags_logged(key, |clean, _, pinned| (clean, shared, pinned), undo)
    }

    /// Free budget bytes plus unpinned non-shared entries (Tier 0 dead shadows and Tier 1
    /// single-anchor blocks), excluding `pinned` and `shared_hot` entries.
    #[cfg_attr(not(any(test, feature = "native-cuda")), allow(dead_code))]
    pub(crate) fn evictable_non_shared_plus_free_bytes(&self) -> u64 {
        self.budget - self.pinned_bytes - self.shared_unpinned_bytes
    }

    /// Free budget bytes plus the charge of the contiguous LRU victim prefix satisfying `pred`
    /// across Tier 0, Tier 1, and Tier 2 (for `allow_shared_hot`). Stops at the first mismatch.
    #[cfg_attr(not(any(test, feature = "native-cuda")), allow(dead_code))]
    pub(crate) fn evictable_matching_prefix_bytes(
        &self,
        allow_shared_hot: bool,
        mut pred: impl FnMut(&ParkKey) -> bool,
    ) -> u64 {
        let mut freed = 0u64;
        let tiers: &[usize] = if allow_shared_hot {
            &[TIER_CLEAN, TIER_LIVE, TIER_SHARED]
        } else {
            &[TIER_CLEAN, TIER_LIVE]
        };
        'outer: for &tier in tiers {
            let mut cur = self.tier_head[tier];
            while let Some(idx) = cur {
                let node = self.nodes[idx].as_ref().expect("live park node");
                debug_assert!(node.charge > 0);
                cur = node.next;
                if !pred(&node.key) {
                    break 'outer;
                }
                freed = freed.saturating_add(node.charge);
            }
        }
        (self.budget - self.used).saturating_add(freed)
    }

    /// Pins or unpins an entry against eviction (used to protect same-step promotions).
    #[cfg_attr(not(any(test, feature = "native-cuda")), allow(dead_code))]
    pub(crate) fn set_pinned(&mut self, key: &ParkKey, pinned: bool) -> bool {
        self.set_pinned_logged(key, pinned, None)
    }

    pub(crate) fn set_pinned_logged(
        &mut self,
        key: &ParkKey,
        pinned: bool,
        undo: Option<&mut ParkUndoLog>,
    ) -> bool {
        self.set_flags_logged(key, |clean, shared, _| (clean, shared, pinned), undo)
    }

    /// Captures an exact snapshot of entries and LRU order for transactional rollback.
    #[cfg_attr(not(any(test, feature = "native-cuda")), allow(dead_code))]
    pub(crate) fn snapshot(&self) -> ParkStoreSnapshot {
        ParkStoreSnapshot {
            nodes: self.nodes.clone(),
            free: self.free.clone(),
            by_key: self.by_key.clone(),
            tier_head: self.tier_head,
            tier_tail: self.tier_tail,
            used: self.used,
            pinned_bytes: self.pinned_bytes,
            clean_unpinned_bytes: self.clean_unpinned_bytes,
            shared_unpinned_bytes: self.shared_unpinned_bytes,
        }
    }

    /// Restores entries and exact LRU order from [`Self::snapshot`].
    #[cfg_attr(not(any(test, feature = "native-cuda")), allow(dead_code))]
    pub(crate) fn restore_snapshot(&mut self, snap: ParkStoreSnapshot) {
        self.nodes = snap.nodes;
        self.free = snap.free;
        self.by_key = snap.by_key;
        self.prefix_index.clear();
        for (idx, slot) in self.nodes.iter().enumerate() {
            if let Some(node) = slot {
                self.prefix_index
                    .entry(node.key.identity.clone())
                    .or_default()
                    .insert(Arc::clone(&node.tokens_arc), idx);
            }
        }
        self.tier_head = snap.tier_head;
        self.tier_tail = snap.tier_tail;
        self.used = snap.used;
        self.pinned_bytes = snap.pinned_bytes;
        self.clean_unpinned_bytes = snap.clean_unpinned_bytes;
        self.shared_unpinned_bytes = snap.shared_unpinned_bytes;
    }

    /// Returns `Some(clean_shadow)` for a `key` resident in the store.
    #[cfg_attr(not(any(test, feature = "native-cuda")), allow(dead_code))]
    pub(crate) fn is_clean_shadow(&self, key: &ParkKey) -> Option<bool> {
        let &idx = self.by_key.get(key)?;
        Some(
            self.nodes[idx]
                .as_ref()
                .expect("live park node")
                .clean_shadow,
        )
    }

    /// Touches an exact key in O(1), moving it to the MRU end without copying its payload.
    #[cfg_attr(not(any(test, feature = "native-cuda")), allow(dead_code))]
    pub(crate) fn touch_exact(&mut self, key: &ParkKey) -> bool {
        self.touch_exact_logged(key, None)
    }

    pub(crate) fn touch_exact_logged(
        &mut self,
        key: &ParkKey,
        undo: Option<&mut ParkUndoLog>,
    ) -> bool {
        let Some(&idx) = self.by_key.get(key) else {
            return false;
        };
        self.move_to_tail_logged(idx, undo);
        true
    }

    /// Restores an exact key in O(1), touching LRU and returning a shared `Arc<ParkedPayload>`.
    #[cfg_attr(not(any(test, feature = "native-cuda")), allow(dead_code))]
    pub(crate) fn restore_exact(&mut self, key: &ParkKey) -> Option<Arc<ParkedPayload>> {
        let &idx = self.by_key.get(key)?;
        self.move_to_tail(idx);
        Some(Arc::clone(
            &self.nodes[idx].as_ref().expect("live park node").payload,
        ))
    }

    /// Removes `key` from the store, releasing its byte charge and returning its payload.
    #[cfg_attr(not(any(test, feature = "native-cuda")), allow(dead_code))]
    pub(crate) fn remove(&mut self, key: &ParkKey) -> Option<ParkedPayload> {
        let &idx = self.by_key.get(key)?;
        let removed = self.remove_idx(idx);
        Some(Arc::unwrap_or_clone(removed.payload))
    }

    /// Free budget bytes plus the total charge of unpinned entries marked `clean_shadow == true`.
    #[cfg_attr(not(any(test, feature = "native-cuda")), allow(dead_code))]
    pub(crate) fn evictable_clean_plus_free_bytes(&self) -> u64 {
        (self.budget - self.used) + self.clean_unpinned_bytes
    }

    /// Parks `payload` under `key`. The charge is the payload bytes plus the key bytes. The store
    /// evicts LRU entries until the charge fits. For a charge exceeding the budget, the store
    /// refuses (returns false, store otherwise unchanged). At budget 0, this refuses every park
    /// because any key charges at least its fixed bytes (parking off). Replacing the same key
    /// charges only once, and a refused replacement keeps the old entry.
    pub(crate) fn park(&mut self, key: ParkKey, payload: ParkedPayload) -> bool {
        self.park_with_evictions(key, payload).is_ok()
    }

    /// Parks `payload` under `key` and returns any LRU entries evicted to stay within the byte
    /// budget. For a single entry charge exceeding the store budget, returns `Err((key, payload))`
    /// unchanged. A `(ParkKey, ParkedPayload)` entry returned on eviction or refusal.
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
        self.park_with_evictions_shadow_arc_logged(key, payload, clean_shadow, None)
            .map(|evicted| {
                evicted
                    .into_iter()
                    .map(|(k, p, c)| (Arc::unwrap_or_clone(k), Arc::unwrap_or_clone(p), c))
                    .collect()
            })
    }

    /// Zero-copy variant of [`Self::park_with_evictions_shadow`] returning shared `Arc` handles
    /// for evicted entries and optionally recording delta rollback ops in `undo`.
    pub(crate) fn park_with_evictions_shadow_arc_logged(
        &mut self,
        key: ParkKey,
        payload: ParkedPayload,
        clean_shadow: bool,
        mut undo: Option<&mut ParkUndoLog>,
    ) -> Result<Vec<EvictedArcEntry>, Box<ParkedEntryPair>> {
        let charge = key.byte_len() + payload.byte_len();
        if charge > self.budget {
            return Err(Box::new((key, payload)));
        }
        let existing_idx = self.by_key.get(&key).copied();
        let existing_pinned_charge = existing_idx
            .and_then(|idx| self.nodes[idx].as_ref())
            .filter(|node| node.pinned)
            .map_or(0, |node| node.charge);
        let pinned_other_bytes = self.pinned_bytes - existing_pinned_charge;
        if self.budget - pinned_other_bytes < charge {
            return Err(Box::new((key, payload)));
        }
        if let Some(idx) = existing_idx {
            let _ = self.remove_idx_logged(idx, undo.as_deref_mut());
        }
        // Overflow-safe room check: `used <= budget` always holds, so the
        // subtraction cannot underflow and no `used + charge` is computed.
        let mut evicted_out = Vec::new();
        while self.budget - self.used < charge {
            let Some(victim_idx) = self.find_lru_victim() else {
                return Err(Box::new((key, payload)));
            };
            let evicted = self.remove_idx_logged(victim_idx, undo.as_deref_mut());
            evicted_out.push((evicted.key, evicted.payload, evicted.clean_shadow));
        }
        let tokens_arc: Arc<[u32]> = Arc::from(key.tokens.as_slice());
        let key_arc = Arc::new(key);
        let payload_arc = Arc::new(payload);
        let node = ParkNode {
            key: Arc::clone(&key_arc),
            tokens_arc: Arc::clone(&tokens_arc),
            payload: payload_arc,
            charge,
            clean_shadow,
            shared_hot: false,
            pinned: false,
            prev: None,
            next: None,
        };
        let (idx, pushed_new_slot) = match self.free.pop() {
            Some(slot) => {
                self.nodes[slot] = Some(node);
                (slot, false)
            }
            None => {
                let slot = self.nodes.len();
                self.nodes.push(Some(node));
                (slot, true)
            }
        };
        if let Some(log) = undo {
            log.ops.push(ParkUndoOp::Inserted {
                idx,
                pushed_new_slot,
            });
        }
        self.prefix_index
            .entry(key_arc.identity.clone())
            .or_default()
            .insert(tokens_arc, idx);
        self.by_key.insert(key_arc, idx);
        self.push_tail(idx, tier_of(false, clean_shadow, false));
        self.used += charge;
        if clean_shadow {
            self.clean_unpinned_bytes += charge;
        }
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
        let (matched, &best_idx) = self
            .prefix_index
            .get(identity)?
            .longest_prefix(prompt, prompt.len())?;
        self.move_to_tail(best_idx);
        let payload = self.nodes[best_idx]
            .as_ref()
            .expect("live park node")
            .payload
            .as_ref()
            .clone();
        Some((matched, payload))
    }

    /// O(1) exact-key read-only lookup returning a shared handle to the immutable parked payload
    /// without cloning its bytes or mutating LRU ordering.
    #[cfg_attr(not(any(test, feature = "native-cuda")), allow(dead_code))]
    pub(crate) fn peek_exact(&self, key: &ParkKey) -> Option<Arc<ParkedPayload>> {
        let &idx = self.by_key.get(key)?;
        let node = self.nodes[idx].as_ref()?;
        Some(Arc::clone(&node.payload))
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
        let max_len = prompt.len().checked_sub(leave_tail)?;
        let (matched, &best_idx) = self
            .prefix_index
            .get(identity)?
            .longest_prefix(prompt, max_len)?;
        self.move_to_tail(best_idx);
        let payload = self.nodes[best_idx]
            .as_ref()
            .expect("live park node")
            .payload
            .as_ref()
            .clone();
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
            store.nodes.iter().flatten().map(|n| n.charge).sum::<u64>(),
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

    #[test]
    fn touch_exact_and_restore_exact_share_arc_payload_and_update_lru() {
        let mut store = ParkStore::new(400);
        let k1 = key(&[1], ParkProfile::Q8);
        let k2 = key(&[2], ParkProfile::Q8);
        let k3 = key(&[3], ParkProfile::Q8);

        assert!(store.park(k1.clone(), payload(0, 95)));
        assert!(store.park(k2.clone(), payload(0, 95)));
        // Touch k1 so k2 becomes the LRU victim.
        assert!(store.touch_exact(&k1));
        assert!(!store.touch_exact(&k3));

        let p1_a = store.restore_exact(&k1).expect("k1 present");
        let p1_b = store.restore_exact(&k1).expect("k1 still present");
        assert!(Arc::ptr_eq(&p1_a, &p1_b));
        assert_eq!(p1_a.kv_rows.len(), 95);

        let snap = store.snapshot();
        let snap_node = snap.nodes[*snap.by_key.get(&k1).expect("k1 in snap")]
            .as_ref()
            .expect("live node");
        assert!(Arc::ptr_eq(&p1_a, &snap_node.payload));

        let evicted = store
            .park_with_evictions(k3.clone(), payload(0, 95))
            .expect("evicts LRU k2");
        assert_eq!(evicted.len(), 1);
        assert_eq!(evicted[0].0, k2);
        assert!(store.restore_exact(&k1).is_some());
        assert!(store.restore_exact(&k3).is_some());
        assert!(store.restore_exact(&k2).is_none());

        store.restore_snapshot(snap);
        assert_eq!(store.len(), 2);
        assert!(store.restore_exact(&k2).is_some());
        assert!(store.restore_exact(&k3).is_none());
    }

    #[test]
    fn accounting_lru_links_freelist_and_weak_drop_invariants_hold() {
        let check_invariants = |store: &ParkStore| {
            let mut total_nodes = 0usize;
            let mut sum_used = 0u64;
            let mut sum_pinned = 0u64;
            let mut sum_clean_unpinned = 0u64;
            let mut sum_shared_unpinned = 0u64;
            for tier in 0..NUM_TIERS {
                let mut cur = store.tier_head[tier];
                let mut prev = None;
                while let Some(idx) = cur {
                    let node = store.nodes[idx].as_ref().expect("live forward node");
                    assert_eq!(node.tier(), tier);
                    assert_eq!(node.prev, prev);
                    assert_eq!(store.by_key.get(&node.key).copied(), Some(idx));
                    sum_used += node.charge;
                    if node.pinned {
                        sum_pinned += node.charge;
                    } else if node.clean_shadow {
                        sum_clean_unpinned += node.charge;
                    } else if node.shared_hot {
                        sum_shared_unpinned += node.charge;
                    }
                    total_nodes += 1;
                    prev = Some(idx);
                    cur = node.next;
                }
                assert_eq!(prev, store.tier_tail[tier]);
            }
            assert_eq!(total_nodes, store.by_key.len());
            assert_eq!(sum_used, store.used_bytes());
            assert_eq!(sum_pinned, store.pinned_bytes);
            assert_eq!(sum_clean_unpinned, store.clean_unpinned_bytes);
            assert_eq!(sum_shared_unpinned, store.shared_unpinned_bytes);
            assert_eq!(
                store.evictable_clean_plus_free_bytes(),
                (store.budget_bytes() - store.used_bytes()) + sum_clean_unpinned
            );
        };

        let mut store = ParkStore::new(600);
        let k1 = key(&[1], ParkProfile::Q8);
        let k2 = key(&[2], ParkProfile::Q8);
        let k3 = key(&[3], ParkProfile::Q8);
        let k4 = key(&[4], ParkProfile::Q8);

        // Insert 3 entries (200 B each) exercising clean_shadow + pinned flag transitions.
        store
            .park_with_evictions_shadow(k1.clone(), payload(0, 95), true)
            .unwrap();
        store
            .park_with_evictions_shadow(k2.clone(), payload(0, 95), false)
            .unwrap();
        store
            .park_with_evictions_shadow(k3.clone(), payload(0, 95), true)
            .unwrap();
        check_invariants(&store);

        // Transition k1 through all (pinned, clean_shadow) combinations.
        assert!(store.set_pinned(&k1, true));
        check_invariants(&store);
        assert!(store.set_clean_shadow(&k1, false));
        check_invariants(&store);
        assert!(store.set_clean_shadow(&k1, true));
        check_invariants(&store);
        assert!(store.set_pinned(&k1, false));
        check_invariants(&store);

        // Replace an existing pinned+clean entry (k3) with a clean=false entry.
        assert!(store.set_pinned(&k3, true));
        check_invariants(&store);
        store
            .park_with_evictions_shadow(k3.clone(), payload(0, 95), false)
            .unwrap();
        check_invariants(&store);

        // Capture a Weak handle to k2's payload and verify zero lingering retention after removal.
        let p2_arc = store.restore_exact(&k2).expect("k2 present");
        let p2_weak = Arc::downgrade(&p2_arc);
        drop(p2_arc);
        assert_eq!(p2_weak.strong_count(), 1);

        // Remove middle (k3 -> after restore_exact(k2), order is k1, k3, k2), then head (k1), then tail (k2).
        assert!(store.remove(&k3).is_some());
        check_invariants(&store);
        assert!(store.remove(&k1).is_some());
        check_invariants(&store);
        assert!(store.remove(&k2).is_some());
        check_invariants(&store);
        assert_eq!(p2_weak.strong_count(), 0);
        assert!(store.is_empty());

        // Reinsert to exercise freelist slot reuse and snapshot rollback Weak drop.
        store
            .park_with_evictions_shadow(k1.clone(), payload(0, 95), false)
            .unwrap();
        store
            .park_with_evictions_shadow(k2.clone(), payload(0, 95), false)
            .unwrap();
        store
            .park_with_evictions_shadow(k3.clone(), payload(0, 95), false)
            .unwrap();
        check_invariants(&store);
        assert!(store.free.is_empty());

        let snap = store.snapshot();
        // Evict k1 by inserting k4 with clean_unpinned_bytes == 0 (O(1) victim path).
        let evicted = store
            .park_with_evictions_shadow(k4.clone(), payload(0, 95), false)
            .unwrap();
        assert_eq!(evicted.len(), 1);
        assert_eq!(evicted[0].0, k1);
        let p4_weak = Arc::downgrade(&store.restore_exact(&k4).expect("k4 present"));
        check_invariants(&store);

        store.restore_snapshot(snap);
        check_invariants(&store);
        assert_eq!(p4_weak.strong_count(), 0);
        assert!(store.restore_exact(&k1).is_some());
        assert!(store.restore_exact(&k4).is_none());
    }

    #[test]
    fn park_store_never_restores_across_kv_transform_cache_config() {
        use crate::family::kv_format::{
            KvBasis, KvSignPolicy, KvSinkPolicy, KvStoredRepr, KvTransformMeta,
        };
        use crate::family::step::chunk_identity::RopeAndLayoutSpec;

        let spec = RopeAndLayoutSpec {
            k_format: crate::family::kv_format::KvFormat::Int8 {
                group: 32,
                scale_bytes: 2,
            },
            v_format: crate::family::kv_format::KvFormat::Int8 {
                group: 32,
                scale_bytes: 2,
            },
            heads_kv: 2,
            head_dim: 256,
            block_tokens: 64,
            attend_slots: 10,
            delta_slots: 30,
            rot_dims: 64,
            rope_sections: [0; 4],
            freq_base: 10_000_000.0,
            rope_factor: 1.0,
            original_context: 262_144,
        };
        let mut plain = ident(ParkProfile::Q8);
        plain.cache_config = spec.digest_with_transform(true, KvTransformMeta::NONE);

        let mut rotated = ident(ParkProfile::Q8);
        rotated.cache_config = spec.digest_with_transform(true, KvTransformMeta::FWHT_Q8_D256);

        let mut alt_salt = ident(ParkProfile::Q8);
        alt_salt.cache_config = spec.digest_with_transform(
            true,
            KvTransformMeta {
                basis: KvBasis::SylvesterFwht256,
                sign: KvSignPolicy::SplitMix64LayerV1 { salt: 42 },
                sink: KvSinkPolicy::None,
                repr: KvStoredRepr::Native,
            },
        );

        let mut q4_carrier = ident(ParkProfile::Q8);
        q4_carrier.cache_config =
            spec.digest_with_transform(true, KvTransformMeta::RESEARCH_Q4_SYM_DH256);

        let mut store = ParkStore::new(1024);
        assert!(store.park(
            ParkKey {
                identity: rotated.clone(),
                tokens: vec![11, 22, 33, 44],
            },
            payload(32, 64),
        ));
        assert!(store.restore(&[11, 22, 33, 44], &rotated).is_some());
        assert!(store.restore(&[11, 22, 33, 44], &plain).is_none());
        assert!(store.restore(&[11, 22, 33, 44], &alt_salt).is_none());
        assert!(store.restore(&[11, 22, 33, 44], &q4_carrier).is_none());
    }

    #[test]
    fn can_evict_to_fit_matching_matches_tier_order_and_short_circuits() {
        // Each key charges 105 B (fixed 101 + 1 token * 4); payload 95 B => 200 B/entry.
        let mut store = ParkStore::new(800);
        let k = |t: u32| key(&[t], ParkProfile::F16);
        let (k1, k2, k3, k4, k5) = (k(1), k(2), k(3), k(4), k(5));

        assert!(store.park(k1.clone(), payload(0, 95)));
        assert!(store.park(k2.clone(), payload(0, 95)));
        assert!(store.park(k3.clone(), payload(0, 95)));
        // Free space fits k4 without inspecting any victim.
        let mut calls = 0usize;
        assert!(store.can_evict_to_fit_matching(&k4, 200, false, |_| {
            calls += 1;
            false
        }));
        assert_eq!(calls, 0);

        assert!(store.park(k4.clone(), payload(0, 95)));
        // clean_unpinned_bytes == 0: checks only oldest Tier 1 victim (k1), never scans k2..k4.
        calls = 0;
        assert!(store.can_evict_to_fit_matching(&k5, 200, false, |ek| {
            calls += 1;
            ek == &k1
        }));
        assert_eq!(calls, 1);
        calls = 0;
        assert!(!store.can_evict_to_fit_matching(&k5, 200, false, |_| {
            calls += 1;
            false
        }));
        assert_eq!(calls, 1);

        // Tier 0 clean_shadow at tail (k4) beats Tier 1 at head (k1), even when k1 fails pred.
        assert!(store.set_clean_shadow(&k4, true));
        assert!(store.can_evict_to_fit_matching(&k5, 200, false, |ek| ek == &k4));
        // Failing Tier 0 victim blocks eviction even if Tier 1 passes.
        assert!(!store.can_evict_to_fit_matching(&k5, 200, false, |ek| ek != &k4));
        // Passing Tier 0 (k4) before a failing Tier 0 (k3) succeeds when k4 alone covers need.
        assert!(store.set_clean_shadow(&k3, true));
        assert!(store.touch_exact(&k4));
        assert!(!store.can_evict_to_fit_matching(&k5, 200, false, |ek| ek == &k4));
        assert!(store.can_evict_to_fit_matching(&k5, 200, false, |ek| ek == &k3));

        // allow_shared_hot == false refuses Tier 2 when Tier 0+1 are insufficient.
        assert!(store.set_clean_shadow(&k3, false));
        assert!(store.set_clean_shadow(&k4, false));
        for sk in [&k1, &k2, &k3, &k4] {
            assert!(store.set_shared_hot(sk, true));
        }
        assert!(!store.can_evict_to_fit_matching(&k5, 200, false, |_| true));
        assert!(store.can_evict_to_fit_matching(&k5, 200, true, |ek| ek == &k1));
        assert!(!store.can_evict_to_fit_matching(&k5, 200, true, |ek| ek != &k1));

        // Replacing an existing entry credits its own charge before checking victims.
        assert!(store.can_evict_to_fit_matching(&k2, 200, false, |_| false));
        assert!(store.set_pinned(&k2, true));
        assert!(store.can_evict_to_fit_matching(&k2, 200, false, |_| false));

        // Tier 1 prefix covers remainder even if a later Tier 1 node fails `pred` before Tier 0.
        // Layout (LRU -> MRU): k1(T1, ok), k2(T1, fail), k3(T0, ok), k4(T2, fail). need = 400.
        let mut s_t1 = ParkStore::new(800);
        for sk in [&k1, &k2, &k3, &k4] {
            assert!(s_t1.park(sk.clone(), payload(0, 95)));
        }
        assert!(s_t1.set_clean_shadow(&k3, true));
        assert!(s_t1.set_shared_hot(&k4, true));
        assert!(s_t1.can_evict_to_fit_matching(&k5, 400, false, |ek| ek == &k1 || ek == &k3));

        // Tier 2 prefix covers remainder even if a later Tier 2 node fails `pred` before Tier 1.
        // Layout (LRU -> MRU): k1(T2, ok), k2(T2, fail), k3(T1, ok), k4(T2, ok). need = 400.
        let mut s_t2 = ParkStore::new(800);
        for sk in [&k1, &k2, &k3, &k4] {
            assert!(s_t2.park(sk.clone(), payload(0, 95)));
        }
        assert!(s_t2.set_shared_hot(&k1, true));
        assert!(s_t2.set_shared_hot(&k2, true));
        assert!(s_t2.set_shared_hot(&k4, true));
        assert!(s_t2.can_evict_to_fit_matching(&k5, 400, true, |ek| ek == &k1 || ek == &k3));
    }

    #[test]
    fn undo_log_restores_exact_state_lru_order_freelist_and_shares_evicted_arc() {
        let mut store = ParkStore::new(600);
        let k = |t: u32| key(&[t], ParkProfile::Q8);
        let (k1, k2, k3, k4, k5) = (k(1), k(2), k(3), k(4), k(5));
        assert!(store.park(k1.clone(), payload(0, 95)));
        assert!(store.park(k2.clone(), payload(0, 95)));
        assert!(store.park(k3.clone(), payload(0, 95)));
        assert!(store.set_shared_hot(&k2, true));
        assert!(store.set_pinned(&k3, true));

        let snap = store.snapshot();
        let order_of = |nodes: &[Option<ParkNode>], heads: [Option<usize>; NUM_TIERS]| {
            let mut out = Vec::new();
            for (tier, head) in heads.into_iter().enumerate() {
                let mut cur = head;
                while let Some(idx) = cur {
                    let n = nodes[idx].as_ref().expect("live");
                    out.push((
                        tier,
                        idx,
                        n.key.tokens.clone(),
                        n.payload.kv_rows.clone(),
                        n.clean_shadow,
                        n.shared_hot,
                        n.pinned,
                    ));
                    cur = n.next;
                }
            }
            out
        };
        let snap_order = order_of(&snap.nodes, snap.tier_head);
        let p2_orig = store.peek_exact(&k2).expect("k2");
        let p3_orig = store.peek_exact(&k3).expect("k3");
        assert_eq!(Arc::strong_count(&p2_orig), 3); // store + snap + p2_orig

        let mut undo = ParkUndoLog::new();
        // Untouched entries do not gain an extra strong reference from ParkUndoLog.
        assert!(store.set_clean_shadow_logged(&k1, true, Some(&mut undo)));
        assert!(store.set_clean_shadow_logged(&k1, false, Some(&mut undo)));
        assert!(store.set_shared_hot_logged(&k2, false, Some(&mut undo)));
        assert!(store.set_pinned_logged(&k3, false, Some(&mut undo)));
        assert!(store.touch_exact_logged(&k1, Some(&mut undo)));
        assert_eq!(Arc::strong_count(&p2_orig), 3);

        // Overwrite k2 (records Removed, reuses slot 1). LRU order becomes k3, k1, k2.
        let ev_k2 = store
            .park_with_evictions_shadow_arc_logged(
                k2.clone(),
                payload(0, 95),
                false,
                Some(&mut undo),
            )
            .expect("replace k2");
        assert!(ev_k2.is_empty());
        // Insert k4 (clean_shadow = true): evicts oldest Tier 1 (k3) with zero payload copy.
        let ev_k4 = store
            .park_with_evictions_shadow_arc_logged(
                k4.clone(),
                payload(0, 95),
                true,
                Some(&mut undo),
            )
            .expect("insert k4 evicting k3");
        assert_eq!(ev_k4.len(), 1);
        assert_eq!(ev_k4[0].0.tokens, vec![3]);
        assert!(Arc::ptr_eq(&ev_k4[0].1, &p3_orig));
        // Insert k5: Tier 0 (k4) beats Tier 1 (k1).
        let ev_k5 = store
            .park_with_evictions_shadow_arc_logged(
                k5.clone(),
                payload(0, 95),
                false,
                Some(&mut undo),
            )
            .expect("insert k5 evicting k4");
        assert_eq!(ev_k5.len(), 1);
        assert_eq!(ev_k5[0].0.tokens, vec![4]);
        drop(ev_k4);
        drop(ev_k5);
        drop(p2_orig);
        drop(p3_orig);

        store.rollback_undo(undo);
        assert_eq!(order_of(&store.nodes, store.tier_head), snap_order);
        assert_eq!(store.free, snap.free);
        assert_eq!(store.nodes.len(), snap.nodes.len());
        assert_eq!(store.tier_head, snap.tier_head);
        assert_eq!(store.tier_tail, snap.tier_tail);
        assert_eq!(store.used, snap.used);
        assert_eq!(store.pinned_bytes, snap.pinned_bytes);
        assert_eq!(store.clean_unpinned_bytes, snap.clean_unpinned_bytes);
        assert_eq!(store.shared_unpinned_bytes, snap.shared_unpinned_bytes);
        assert_eq!(store.len(), snap.by_key.len());

        // Also exercise pushed_new_slot rollback (growing `nodes` past its prior high water).
        let mut growing = ParkStore::new(400);
        assert!(growing.park(k1.clone(), payload(0, 95)));
        let mut grow_undo = ParkUndoLog::new();
        assert!(
            growing
                .park_with_evictions_shadow_arc_logged(
                    k2.clone(),
                    payload(0, 95),
                    false,
                    Some(&mut grow_undo),
                )
                .is_ok()
        );
        assert_eq!(growing.nodes.len(), 2);
        growing.rollback_undo(grow_undo);
        assert_eq!(growing.nodes.len(), 1);
        assert!(growing.free.is_empty());
        assert_eq!(growing.len(), 1);
        assert_eq!(growing.used_bytes(), 200);

        // Overwriting an existing pinned entry credits its own pinned bytes (kills 1085:52 - -> +).
        // With budget=600 and k1,k2 pinned (200 each), mutating `-` to `+` yields
        // pinned_other_bytes=600 and fails even without overflow-check panics.
        let mut pinned_replace = ParkStore::new(600);
        assert!(pinned_replace.park(k1.clone(), payload(0, 95)));
        assert!(pinned_replace.park(k2.clone(), payload(0, 95)));
        assert!(pinned_replace.set_pinned(&k1, true));
        assert!(pinned_replace.set_pinned(&k2, true));
        assert_eq!(pinned_replace.pinned_bytes, 400);
        assert!(
            pinned_replace
                .park_with_evictions_shadow_arc_logged(k1.clone(), payload(0, 95), false, None)
                .is_ok()
        );
        assert_eq!(pinned_replace.len(), 2);
        assert_eq!(pinned_replace.used_bytes(), 400);
        assert_eq!(pinned_replace.pinned_bytes, 200);

        // Reject overwriting an unpinned entry before mutating state or undo when other pinned
        // entries leave insufficient budget (kills 1086:24 - -> +).
        let mut reject_store = ParkStore::new(400);
        assert!(reject_store.park(k1.clone(), payload(0, 95)));
        assert!(reject_store.park(k2.clone(), payload(0, 95)));
        assert!(reject_store.set_pinned(&k2, true));
        assert_eq!(reject_store.pinned_bytes, 200);
        assert_eq!(reject_store.used_bytes(), 400);
        let mut reject_undo = ParkUndoLog::new();
        let rej = reject_store.park_with_evictions_shadow_arc_logged(
            k1.clone(),
            payload(0, 145),
            false,
            Some(&mut reject_undo),
        );
        assert!(rej.is_err());
        assert_eq!(reject_store.len(), 2);
        assert!(reject_store.peek_exact(&k1).is_some());
        assert_eq!(reject_store.used_bytes(), 400);
        assert!(reject_undo.ops.is_empty());
    }

    #[test]
    fn find_lru_victim_and_can_evict_pick_tier_heads_past_pinned_entries() {
        const PINNED: u32 = 256;
        let entry_bytes = 200u64;
        let mut store = ParkStore::new((PINNED as u64 + 2) * entry_bytes);
        for i in 0..PINNED {
            let k = key(&[i], ParkProfile::Q8);
            assert!(store.park(k.clone(), payload(0, 95)));
            assert!(store.set_pinned(&k, true));
        }
        let live_old = key(&[PINNED], ParkProfile::Q8);
        let clean_new = key(&[PINNED + 1], ParkProfile::Q8);
        assert!(store.park(live_old.clone(), payload(0, 95)));
        assert!(
            store
                .park_with_evictions_shadow(clean_new.clone(), payload(0, 95), true)
                .is_ok()
        );

        let probe = key(&[PINNED + 2], ParkProfile::Q8);
        let mut seen = Vec::new();
        assert!(
            store.can_evict_to_fit_matching(&probe, entry_bytes, false, |ek| {
                seen.push(ek.tokens[0]);
                ek == &clean_new
            })
        );
        assert_eq!(seen, vec![PINNED + 1]);

        let ev1 = store
            .park_with_evictions_shadow(probe.clone(), payload(0, 95), false)
            .unwrap();
        assert_eq!(ev1.len(), 1);
        assert_eq!(ev1[0].0, clean_new);
        let probe2 = key(&[PINNED + 3], ParkProfile::Q8);
        let ev2 = store
            .park_with_evictions_shadow(probe2, payload(0, 95), false)
            .unwrap();
        assert_eq!(ev2.len(), 1);
        assert_eq!(ev2[0].0, live_old);
        assert_eq!(store.tier_head[TIER_CLEAN], None);
        assert_eq!(store.tier_head[TIER_LIVE], Some(store.by_key[&probe]));

        // Non-singleton FlagsChanged rollback: move middle pinned node out and restore exact links.
        let (p0, p1, p2) = (
            key(&[0], ParkProfile::Q8),
            key(&[1], ParkProfile::Q8),
            key(&[2], ParkProfile::Q8),
        );
        let (i0, i1, i2) = (store.by_key[&p0], store.by_key[&p1], store.by_key[&p2]);
        assert_eq!(store.nodes[i1].as_ref().unwrap().prev, Some(i0));
        assert_eq!(store.nodes[i1].as_ref().unwrap().next, Some(i2));
        let mut undo = ParkUndoLog::new();
        assert!(store.set_pinned_logged(&p1, false, Some(&mut undo)));
        assert_eq!(store.nodes[i0].as_ref().unwrap().next, Some(i2));
        assert_eq!(store.nodes[i2].as_ref().unwrap().prev, Some(i0));
        store.rollback_undo(undo);
        assert_eq!(store.nodes[i1].as_ref().unwrap().prev, Some(i0));
        assert_eq!(store.nodes[i1].as_ref().unwrap().next, Some(i2));
        assert_eq!(store.nodes[i0].as_ref().unwrap().next, Some(i1));
        assert_eq!(store.nodes[i2].as_ref().unwrap().prev, Some(i1));
    }
}
