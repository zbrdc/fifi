//! Shared host-side paged KV block pool with reference counting, copy-on-write
//! sequence forking, deferred unpin fences, and a separate non-pageable
//! per-sequence state-slot allocator.

use std::borrow::Borrow;
use std::collections::{BTreeSet, HashMap, HashSet};

use crate::EngError;

/// Block index `0` is permanently reserved as the null/placeholder block.
/// It is never allocated, pinned, freed, or referenced as a valid KV block.
pub const NULL_BLOCK: u32 = 0;

/// Output of [`PrefixBlockCache::match_prefix`].
#[derive(Debug, PartialEq, Eq)]
pub struct PrefixMatch {
    /// Shared physical blocks pinned for the caller.
    pub shared_blocks: Vec<u32>,
    /// Number of tokens matched and covered by `shared_blocks`.
    pub matched_tokens: usize,
}

/// Immutable token-block key enabling zero-allocation `&[u32]` lookups in [`HashMap`].
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct TokenBlockKey(Box<[u32]>);

impl Borrow<[u32]> for TokenBlockKey {
    fn borrow(&self) -> &[u32] {
        &self.0
    }
}

/// Arena-allocated node in the content-addressed prefix trie (`PrefixBlockCache`).
#[derive(Debug, Clone)]
struct TrieNode {
    physical_block: u32,
    parent: Option<usize>,
    key_in_parent: TokenBlockKey,
    children: HashMap<TokenBlockKey, usize>,
    last_access_tick: u64,
}

/// Content-addressed in-VRAM prefix block cache coordinated with [`PagedBlockPool`].
///
/// Uses an arena-indexed trie with `O(1)` physical-block lookup (`block_to_node`) and an ordered
/// leaf LRU index (`leaf_lru`). Prefix matching, physical remapping, and long-context (`128K-1M`)
/// LRU eviction thus avoid full-trie scans and per-node path cloning.
pub struct PrefixBlockCache {
    block_size: usize,
    namespace: [u8; 32],
    root: HashMap<TokenBlockKey, usize>,
    nodes: Vec<Option<TrieNode>>,
    free_slots: Vec<usize>,
    block_to_node: HashMap<u32, usize>,
    leaf_lru: BTreeSet<(u64, u32)>,
    next_tick: u64,
}

impl PrefixBlockCache {
    /// Creates a new prefix cache bound to `block_size` and `namespace`.
    pub fn new(block_size: usize, namespace: [u8; 32]) -> Result<Self, EngError> {
        if block_size == 0 {
            return Err(EngError::BadRequest(
                "PrefixBlockCache requires block_size >= 1".to_string(),
            ));
        }
        Ok(Self {
            block_size,
            namespace,
            root: HashMap::new(),
            nodes: Vec::new(),
            free_slots: Vec::new(),
            block_to_node: HashMap::new(),
            leaf_lru: BTreeSet::new(),
            next_tick: 1,
        })
    }

    /// Block size in tokens per physical block.
    pub fn block_size(&self) -> usize {
        self.block_size
    }

    /// Namespace digest binding model, weights, and KV layout identity.
    pub fn namespace(&self) -> &[u8; 32] {
        &self.namespace
    }

    /// Number of cached nodes in the trie.
    pub fn cached_blocks(&self) -> usize {
        self.block_to_node.len()
    }

    /// True iff physical block `phys_block` currently holds a cache pin inside this trie.
    pub fn contains_physical_block(&self, phys_block: u32) -> bool {
        self.block_to_node.contains_key(&phys_block)
    }

    /// Visits every physical block currently holding a cache pin in this trie (one visit per
    /// pin). Used by shared-slab owner verification to classify cache pins in one pass.
    pub fn for_each_cached_physical_block(&self, f: &mut dyn FnMut(u32)) {
        for &block in self.block_to_node.keys() {
            f(block);
        }
    }

    /// Number of cached nodes whose physical block has `refcount == 1` (owned solely by cache)
    /// and which have no children, making them immediately evictable idle leaf nodes.
    pub fn evictable_blocks(&self, pool: &PagedBlockPool) -> usize {
        self.leaf_lru
            .iter()
            .filter(|&&(_, phys)| pool.refcount(phys) == Some(1))
            .count()
    }

    /// Exact number of cached nodes that [`Self::evict_lru`] can iteratively reclaim: every node
    /// whose own physical block and entire descendant subtree have `refcount == 1`.
    ///
    /// Uses an iterative bottom-up peel over the arena so deep long-context chains (`128K-1M`)
    /// never recurse.
    #[cfg_attr(not(any(test, feature = "native-cuda")), allow(dead_code))]
    pub fn reclaimable_blocks(&self, pool: &PagedBlockPool) -> usize {
        if self.block_to_node.is_empty() {
            return 0;
        }
        let mut live_children = vec![0usize; self.nodes.len()];
        let mut worklist = Vec::with_capacity(self.leaf_lru.len());
        for (idx, slot) in self.nodes.iter().enumerate() {
            let Some(node) = slot.as_ref() else {
                continue;
            };
            let n_children = node.children.len();
            live_children[idx] = n_children;
            if n_children == 0 {
                worklist.push(idx);
            }
        }
        let mut reclaimable = 0usize;
        while let Some(idx) = worklist.pop() {
            let Some(node) = self.nodes[idx].as_ref() else {
                continue;
            };
            if pool.refcount(node.physical_block) != Some(1) {
                continue;
            }
            reclaimable += 1;
            if let Some(parent_idx) = node.parent {
                live_children[parent_idx] = live_children[parent_idx].saturating_sub(1);
                if live_children[parent_idx] == 0 {
                    worklist.push(parent_idx);
                }
            }
        }
        reclaimable
    }

    fn verify_namespace(&self, namespace: &[u8; 32]) -> Result<(), EngError> {
        if self.namespace != *namespace {
            return Err(EngError::BadRequest(
                "PrefixBlockCache namespace mismatch".to_string(),
            ));
        }
        Ok(())
    }

    fn touch_node_tick(&mut self, idx: usize, tick: u64) {
        let Some(node) = self.nodes.get_mut(idx).and_then(Option::as_mut) else {
            return;
        };
        if node.last_access_tick == tick {
            return;
        }
        if node.children.is_empty() {
            self.leaf_lru
                .remove(&(node.last_access_tick, node.physical_block));
            node.last_access_tick = tick;
            self.leaf_lru.insert((tick, node.physical_block));
        } else {
            node.last_access_tick = tick;
        }
    }

    fn alloc_node(&mut self, node: TrieNode) -> usize {
        if let Some(slot) = self.free_slots.pop() {
            self.nodes[slot] = Some(node);
            slot
        } else {
            let slot = self.nodes.len();
            self.nodes.push(Some(node));
            slot
        }
    }

    fn evict_leaf_node(
        &mut self,
        pool: &mut PagedBlockPool,
        tick: u64,
        phys_block: u32,
    ) -> Result<(), EngError> {
        // Release pool pin first so any pool error leaves the trie untouched.
        pool.release(phys_block)?;
        self.leaf_lru.remove(&(tick, phys_block));
        let Some(idx) = self.block_to_node.remove(&phys_block) else {
            return Err(EngError::BadRequest(format!(
                "PrefixBlockCache index inconsistency: evicted block {phys_block} missing"
            )));
        };
        let Some(node) = self.nodes.get_mut(idx).and_then(Option::take) else {
            return Err(EngError::BadRequest(format!(
                "PrefixBlockCache arena inconsistency: slot {idx} empty for block {phys_block}"
            )));
        };
        self.free_slots.push(idx);
        if let Some(parent_idx) = node.parent {
            if let Some(parent) = self.nodes.get_mut(parent_idx).and_then(Option::as_mut) {
                parent.children.remove(&node.key_in_parent);
                if parent.children.is_empty() {
                    self.leaf_lru
                        .insert((parent.last_access_tick, parent.physical_block));
                }
            }
        } else {
            self.root.remove(&node.key_in_parent);
        }
        Ok(())
    }

    /// Matches up to `(prompt.len().saturating_sub(leave_tail)) / block_size` full blocks
    /// along the token trie after verifying `namespace`, atomically pinning each matched
    /// physical block in `pool`. Leaves `self` and `pool` untouched on error.
    pub fn match_prefix_in(
        &mut self,
        pool: &mut PagedBlockPool,
        namespace: &[u8; 32],
        prompt: &[u32],
        leave_tail: usize,
    ) -> Result<PrefixMatch, EngError> {
        self.verify_namespace(namespace)?;
        self.match_prefix(pool, prompt, leave_tail)
    }

    /// Matches up to `(prompt.len().saturating_sub(leave_tail)) / block_size` full blocks
    /// along the token trie, atomically pinning each physical block in `pool`.
    /// Leaves `self` and `pool` untouched on error.
    pub fn match_prefix(
        &mut self,
        pool: &mut PagedBlockPool,
        prompt: &[u32],
        leave_tail: usize,
    ) -> Result<PrefixMatch, EngError> {
        if leave_tail == 0 {
            return Err(EngError::BadRequest(
                "PrefixBlockCache::match_prefix requires leave_tail >= 1".to_string(),
            ));
        }
        let usable_len = prompt.len().saturating_sub(leave_tail);
        let max_full_blocks = usable_len / self.block_size;
        if max_full_blocks == 0 || prompt.len() < self.block_size {
            return Ok(PrefixMatch {
                shared_blocks: Vec::new(),
                matched_tokens: 0,
            });
        }

        // Pass 1: single-pass zero-allocation trie lookup + refcount headroom pre-validation.
        let mut shared_blocks = Vec::new();
        let mut matched_nodes = Vec::new();
        let mut curr_map = &self.root;
        for block_idx in 0..max_full_blocks {
            let start = block_idx * self.block_size;
            let end = start + self.block_size;
            let Some(&node_idx) = curr_map.get(&prompt[start..end]) else {
                break;
            };
            let Some(node) = self.nodes.get(node_idx).and_then(Option::as_ref) else {
                return Err(EngError::BadRequest(format!(
                    "PrefixBlockCache arena inconsistency at slot {node_idx}"
                )));
            };
            let phys = node.physical_block;
            pool.validate_live_block(phys)?;
            // Every trie node owns a unique physical_block (enforced by `block_to_node`), so
            // matching a prefix path pins each physical block at most once.
            if pool.refcounts[phys as usize].checked_add(1).is_none() {
                return Err(EngError::MemoryPlan(format!(
                    "block {phys} reference count would overflow on match_prefix"
                )));
            }
            shared_blocks.push(phys);
            matched_nodes.push(node_idx);
            curr_map = &node.children;
        }

        if shared_blocks.is_empty() {
            return Ok(PrefixMatch {
                shared_blocks,
                matched_tokens: 0,
            });
        }

        // Pass 2: commit pins and LRU ticks in O(1) per node via arena indices (no second walk).
        let tick = self.next_tick;
        self.next_tick = self.next_tick.saturating_add(1);
        for (&node_idx, &phys) in matched_nodes.iter().zip(shared_blocks.iter()) {
            let _ = pool.pin(phys)?;
            self.touch_node_tick(node_idx, tick);
        }

        let matched_tokens = shared_blocks.len() * self.block_size;
        Ok(PrefixMatch {
            shared_blocks,
            matched_tokens,
        })
    }

    /// Registers full blocks of a sequence into the trie after verifying `namespace`.
    pub fn insert_prefix_in(
        &mut self,
        pool: &mut PagedBlockPool,
        namespace: &[u8; 32],
        tokens: &[u32],
        blocks: &[u32],
    ) -> Result<usize, EngError> {
        self.verify_namespace(namespace)?;
        self.insert_prefix(pool, tokens, blocks)
    }

    /// Registers full blocks of a sequence into the trie, atomically pinning newly inserted
    /// nodes (`cache_pin`). Leaves `self` and `pool` untouched on error.
    pub fn insert_prefix(
        &mut self,
        pool: &mut PagedBlockPool,
        tokens: &[u32],
        blocks: &[u32],
    ) -> Result<usize, EngError> {
        let full_blocks = tokens.len() / self.block_size;
        if blocks.len() < full_blocks {
            return Err(EngError::BadRequest(format!(
                "insert_prefix expected at least {full_blocks} blocks for {} tokens (block_size {}), got {}",
                tokens.len(),
                self.block_size,
                blocks.len()
            )));
        }
        if full_blocks == 0 {
            return Ok(0);
        }

        // Pass 1: validate every candidate block, collect existing matched prefix nodes with zero
        // allocation, and reject duplicate physical blocks across distinct cached trie nodes before
        // mutating `self` or `pool`.
        let mut curr_read: Option<&HashMap<TokenBlockKey, usize>> = Some(&self.root);
        let mut existing_nodes: Vec<usize> = Vec::new();
        let mut new_pins: HashSet<u32> = HashSet::new();
        for (b, &phys_block) in blocks.iter().take(full_blocks).enumerate() {
            pool.validate_live_block(phys_block)?;
            let start = b * self.block_size;
            let end = start + self.block_size;
            let existing = curr_read.and_then(|m| m.get(&tokens[start..end]).copied());
            if let Some(node_idx) = existing {
                let Some(node) = self.nodes.get(node_idx).and_then(Option::as_ref) else {
                    return Err(EngError::BadRequest(format!(
                        "PrefixBlockCache arena inconsistency at slot {node_idx}"
                    )));
                };
                existing_nodes.push(node_idx);
                curr_read = Some(&node.children);
            } else {
                curr_read = None;
                if self.block_to_node.contains_key(&phys_block) || new_pins.contains(&phys_block) {
                    return Err(EngError::BadRequest(format!(
                        "physical block {phys_block} is already registered at another prefix node"
                    )));
                }
                if pool.refcounts[phys_block as usize].checked_add(1).is_none() {
                    return Err(EngError::MemoryPlan(format!(
                        "block {phys_block} reference count would overflow on insert_prefix"
                    )));
                }
                new_pins.insert(phys_block);
            }
        }

        // Pass 2: apply mutations atomically; allocate keys ONLY for newly inserted suffix nodes.
        let tick = self.next_tick;
        self.next_tick = self.next_tick.saturating_add(1);
        for &node_idx in &existing_nodes {
            self.touch_node_tick(node_idx, tick);
        }
        let mut parent_idx = existing_nodes.last().copied();
        let mut newly_cached = 0;
        for (b, &phys_block) in blocks
            .iter()
            .take(full_blocks)
            .enumerate()
            .skip(existing_nodes.len())
        {
            let start = b * self.block_size;
            let end = start + self.block_size;
            let key = TokenBlockKey(tokens[start..end].into());
            let _ = pool.pin(phys_block)?;
            let child_idx = self.alloc_node(TrieNode {
                physical_block: phys_block,
                parent: parent_idx,
                key_in_parent: key.clone(),
                children: HashMap::new(),
                last_access_tick: tick,
            });
            if let Some(p_idx) = parent_idx {
                if let Some(parent) = self.nodes.get_mut(p_idx).and_then(Option::as_mut) {
                    if parent.children.is_empty() {
                        self.leaf_lru
                            .remove(&(parent.last_access_tick, parent.physical_block));
                    }
                    parent.children.insert(key, child_idx);
                }
            } else {
                self.root.insert(key, child_idx);
            }
            self.block_to_node.insert(phys_block, child_idx);
            self.leaf_lru.insert((tick, phys_block));
            newly_cached += 1;
            parent_idx = Some(child_idx);
        }

        Ok(newly_cached)
    }

    /// Evicts idle leaf nodes (`refcount == 1` and `children.is_empty()`) in strict
    /// oldest-`last_access_tick` order until `pool.available_blocks() >= target_available`.
    pub fn evict_lru(
        &mut self,
        pool: &mut PagedBlockPool,
        target_available: usize,
    ) -> Result<usize, EngError> {
        let mut evicted_count = 0;

        while pool.available_blocks() < target_available {
            let Some(&(tick, phys_block)) = self
                .leaf_lru
                .iter()
                .find(|&&(_, phys)| pool.refcount(phys) == Some(1))
            else {
                break;
            };
            self.evict_leaf_node(pool, tick, phys_block)?;
            evicted_count += 1;
        }

        Ok(evicted_count)
    }

    /// Evicts idle leaf nodes (`refcount == 1` and `children.is_empty()`) whose physical block id
    /// is `>= threshold_block`, in oldest-`last_access_tick` order, until none remain above
    /// `threshold_block`. Preserves cached prefixes stored below `threshold_block`.
    pub fn evict_lru_above(
        &mut self,
        pool: &mut PagedBlockPool,
        threshold_block: u32,
    ) -> Result<usize, EngError> {
        let mut evicted_count = 0;

        while let Some(&(tick, phys_block)) = self
            .leaf_lru
            .iter()
            .find(|&&(_, phys)| phys >= threshold_block && pool.refcount(phys) == Some(1))
        {
            self.evict_leaf_node(pool, tick, phys_block)?;
            evicted_count += 1;
        }

        Ok(evicted_count)
    }

    /// Atomically updates the cached trie node referencing `old_block` to point to `new_block`,
    /// preserving shared-prefix identity across physical tail evacuation. Returns `Ok(true)` for an
    /// `old_block` present in this cache, `Ok(false)` for an absent one, and `Err` for a
    /// `new_block` that would collide with an existing cached block.
    pub fn remap_physical_block(
        &mut self,
        old_block: u32,
        new_block: u32,
    ) -> Result<bool, EngError> {
        let Some(&idx) = self.block_to_node.get(&old_block) else {
            return Ok(false);
        };
        if old_block == new_block {
            return Ok(true);
        }
        if self.block_to_node.contains_key(&new_block) {
            return Err(EngError::BadRequest(format!(
                "PrefixBlockCache remap target block {new_block} is already cached"
            )));
        }
        let Some(node) = self.nodes.get_mut(idx).and_then(Option::as_mut) else {
            return Err(EngError::BadRequest(format!(
                "PrefixBlockCache index inconsistency: block {old_block} missing from trie"
            )));
        };
        if node.children.is_empty() {
            self.leaf_lru.remove(&(node.last_access_tick, old_block));
            self.leaf_lru.insert((node.last_access_tick, new_block));
        }
        node.physical_block = new_block;
        self.block_to_node.remove(&old_block);
        self.block_to_node.insert(new_block, idx);
        Ok(true)
    }

    /// Prunes the cached trie subtree rooted at `target_block`, removing `target_block` and its
    /// descendants from `self` and releasing their cache pins in `pool`. Returns every physical
    /// block in the pruned subtree whose refcount dropped to `0` (now free). Live sequences
    /// holding pins on any descendant block retain their blocks untouched (`refcount >= 1`).
    pub fn prune_phys_subtree(
        &mut self,
        pool: &mut PagedBlockPool,
        target_block: u32,
    ) -> Result<Vec<u32>, EngError> {
        let Some(&root_idx) = self.block_to_node.get(&target_block) else {
            return Ok(Vec::new());
        };
        let mut stack = vec![root_idx];
        let mut subtree = Vec::new();
        while let Some(idx) = stack.pop() {
            let Some(node) = self.nodes.get(idx).and_then(Option::as_ref) else {
                return Err(EngError::BadRequest(format!(
                    "PrefixBlockCache arena inconsistency: slot {idx} empty during subtree prune"
                )));
            };
            subtree.push((idx, node.physical_block));
            for &child_idx in node.children.values() {
                stack.push(child_idx);
            }
        }
        // Validate every pool refcount before mutating trie or pool.
        for &(_idx, phys) in &subtree {
            if pool.refcount(phys).unwrap_or(0) == 0 {
                return Err(EngError::BadRequest(format!(
                    "PrefixBlockCache prune_phys_subtree: block {phys} is not live in pool"
                )));
            }
        }
        let (parent_opt, root_key) = {
            let root = self.nodes[root_idx]
                .as_ref()
                .expect("validated root node present");
            (root.parent, root.key_in_parent.clone())
        };
        if let Some(parent_idx) = parent_opt {
            if let Some(parent) = self.nodes.get_mut(parent_idx).and_then(Option::as_mut) {
                parent.children.remove(&root_key);
                if parent.children.is_empty() {
                    self.leaf_lru
                        .insert((parent.last_access_tick, parent.physical_block));
                }
            }
        } else {
            self.root.remove(&root_key);
        }
        let mut freed = Vec::new();
        for (idx, phys) in subtree {
            if let Some(node) = self.nodes.get_mut(idx).and_then(Option::take) {
                if node.children.is_empty() {
                    self.leaf_lru
                        .remove(&(node.last_access_tick, node.physical_block));
                }
                self.free_slots.push(idx);
            }
            self.block_to_node.remove(&phys);
            if pool.release(phys)? == 0 {
                freed.push(phys);
            }
        }
        Ok(freed)
    }

    /// Allocates `n` blocks, evicting cached idle prefix blocks in LRU order until at least
    /// `n` free blocks are available in `pool`.
    pub fn allocate_with_eviction(
        &mut self,
        pool: &mut PagedBlockPool,
        n: usize,
    ) -> Result<Vec<u32>, EngError> {
        if pool.available_blocks() < n {
            let _ = self.evict_lru(pool, n)?;
        }
        pool.allocate(n)
    }
}

/// Linear fence token returned by [`PagedBlockPool::fork_sequence`] for a partial tail block that
/// must be copied asynchronously before its parent block may be recycled.
#[derive(Debug, PartialEq, Eq)]
pub struct DeferredUnpin {
    id: u64,
}

impl DeferredUnpin {
    /// Stable monotonic identifier of this pending unpin fence.
    pub fn id(&self) -> u64 {
        self.id
    }
}

/// Describes the asynchronous block copy required for a partial tail block on fork.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TailCopy {
    /// Parent physical block containing the partial tail tokens.
    pub src_block: u32,
    /// Newly allocated child physical block receiving the tail copy.
    pub dst_block: u32,
    /// Number of valid tokens (`1..block_size`) to copy from `src_block` into `dst_block`.
    pub tokens: usize,
}

/// Output of [`PagedBlockPool::fork_sequence`].
#[derive(Debug, PartialEq, Eq)]
pub struct ForkResult {
    /// Physical block table for the forked child sequence.
    pub child_blocks: Vec<u32>,
    /// Number of full parent blocks shared via reference-count pinning.
    pub shared_full_blocks: usize,
    /// Present only for `parent_len % block_size != 0`.
    pub tail_copy: Option<TailCopy>,
    /// Fence token pinning the parent's partial tail block until the async
    /// copy-done event completes and [`PagedBlockPool::complete_deferred_unpin`] runs.
    pub deferred_unpin: Option<DeferredUnpin>,
}

/// Verified physical-block ownership over a shared KV slab.
///
/// Every live block is classified by the owner sets that pin it. Physical blocks shared by active
/// CoW handles, dormant-recall handles, or the prefix cache are counted once in
/// [`Self::live_blocks`] and [`Self::cache_only_blocks`]. The slab's occupied backing can thus be
/// split into live and cache-only bytes without double-counting shared prefixes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SharedSlabOwnerPins {
    /// Unique physical blocks referenced by at least one active owner handle.
    pub active_owner_blocks: usize,
    /// Unique physical blocks referenced by at least one dormant/retained owner handle.
    pub dormant_owner_blocks: usize,
    /// Unique physical blocks referenced by both active and dormant owners.
    pub active_dormant_shared_blocks: usize,
    /// Unique physical blocks referenced by a transient staging owner (active host stage).
    pub transient_owner_blocks: usize,
    /// Unique physical blocks pinned by an in-flight deferred-unpin fence.
    pub pending_unpin_blocks: usize,
    /// Unique physical blocks referenced only by the prefix cache and no live owner or fence.
    pub cache_only_blocks: usize,
    /// Unique physical blocks pinned by any live owner (`active ∪ dormant ∪ transient ∪ fence`).
    pub live_blocks: usize,
}

/// Reference-counted physical KV block allocator.
///
/// Block `0` ([`NULL_BLOCK`]) is permanently reserved and never appears in the
/// free list. Usable block indices span `1..total_blocks`.
pub struct PagedBlockPool {
    total_blocks: usize,
    refcounts: Vec<u32>,
    /// Per-block count of in-flight deferred-unpin fence pins. Kept in lockstep with
    /// `pending_unpins` so ownership verification is O(total_blocks) rather than O(fences).
    pending_block_refs: Vec<u32>,
    free: Vec<u32>,
    next_unpin_id: u64,
    pending_unpins: HashMap<u64, Vec<u32>>,
}

impl PagedBlockPool {
    /// Constructs a pool with `total_blocks` physical slots, permanently
    /// reserving block `0` as [`NULL_BLOCK`].
    pub fn new(total_blocks: usize) -> Result<Self, EngError> {
        if total_blocks == 0 {
            return Err(EngError::BadRequest(
                "paged block pool requires at least 1 slot for the reserved null block".to_string(),
            ));
        }
        if total_blocks > u32::MAX as usize {
            return Err(EngError::BadRequest(
                "paged block pool total_blocks exceeds u32::MAX".to_string(),
            ));
        }
        let usable = total_blocks - 1;
        // Store in descending order so pop() hands out low indices 1, 2, 3... first.
        let mut free = Vec::with_capacity(usable);
        for block in (1..total_blocks).rev() {
            free.push(block as u32);
        }
        Ok(Self {
            total_blocks,
            refcounts: vec![0; total_blocks],
            pending_block_refs: vec![0; total_blocks],
            free,
            next_unpin_id: 1,
            pending_unpins: HashMap::new(),
        })
    }

    /// Total physical block slots including the reserved null block `0`.
    pub fn total_blocks(&self) -> usize {
        self.total_blocks
    }

    /// Total allocatable blocks excluding reserved block `0`.
    pub fn usable_blocks(&self) -> usize {
        self.total_blocks - 1
    }

    /// Number of currently free allocatable blocks.
    pub fn available_blocks(&self) -> usize {
        self.free.len()
    }

    /// Number of currently allocated (refcount > 0) blocks.
    pub fn in_use_blocks(&self) -> usize {
        self.usable_blocks().saturating_sub(self.free.len())
    }

    /// Fraction of usable blocks currently allocated, in `[0.0, 1.0]`.
    pub fn usage_fraction(&self) -> f64 {
        let usable = self.usable_blocks();
        if usable == 0 {
            return 0.0;
        }
        (self.in_use_blocks() as f64) / (usable as f64)
    }

    /// Current reference count of `block`, or `None` for an out-of-range block.
    pub fn refcount(&self, block: u32) -> Option<u32> {
        self.refcounts.get(block as usize).copied()
    }

    /// Number of uncompleted deferred-unpin fences currently holding parent blocks.
    pub fn pending_unpins(&self) -> usize {
        self.pending_unpins.len()
    }

    /// Total physical blocks currently held by uncompleted deferred-unpin fences.
    pub fn pending_unpin_block_count(&self) -> usize {
        self.pending_unpins.values().map(Vec::len).sum()
    }

    /// Number of in-flight deferred-unpin fences pinning `block`.
    pub fn pending_unpin_refcount(&self, block: u32) -> u32 {
        self.pending_block_refs
            .get(block as usize)
            .copied()
            .unwrap_or(0)
    }

    /// Verifies that each live refcount on the slab has exactly one of the named owners. The named
    /// owners are active handles, dormant-recall handles, transient owner blocks, prefix-cache
    /// pins, and deferred-unpin fences. The function returns the deduplicated block counts.
    ///
    /// Returns `None` for an unknown pin on any block or a handle that names an invalid
    /// or null-block reference. A refcount that overflows the owner sum, or an owner that names a
    /// block the pool does not hold, gives the same result. Callers must treat `None` as
    /// withholding liveness rather than guessing that unaccounted pins are reclaimable.
    pub fn verify_shared_owner_pins(
        &self,
        active_blocks: &[u32],
        dormant_blocks: &[u32],
        transient_blocks: &[u32],
        cache_blocks: &[u32],
        scratch: &mut Vec<[u32; 4]>,
    ) -> Option<SharedSlabOwnerPins> {
        scratch.clear();
        scratch.resize(self.total_blocks, [0u32; 4]);
        let mut record = |blocks: &[u32], column: usize| -> Option<()> {
            for &block in blocks {
                if block == NULL_BLOCK {
                    continue;
                }
                let idx = block as usize;
                if idx >= self.total_blocks {
                    return None;
                }
                let cell = &mut scratch[idx][column];
                *cell = cell.checked_add(1)?;
            }
            Some(())
        };
        record(active_blocks, 0)?;
        record(dormant_blocks, 1)?;
        record(transient_blocks, 2)?;
        record(cache_blocks, 3)?;
        let mut out = SharedSlabOwnerPins::default();
        for ((cell, &pending), &refcount) in scratch
            .iter()
            .zip(self.pending_block_refs.iter())
            .zip(self.refcounts.iter())
            .take(self.total_blocks)
            .skip(1)
        {
            let [active, dormant, transient, cache] = *cell;
            let known = active
                .checked_add(dormant)?
                .checked_add(transient)?
                .checked_add(cache)?
                .checked_add(pending)?;
            if known != refcount {
                return None;
            }
            if refcount == 0 {
                continue;
            }
            let owned = active.saturating_add(dormant).saturating_add(transient);
            if active > 0 {
                out.active_owner_blocks += 1;
            }
            if dormant > 0 {
                out.dormant_owner_blocks += 1;
            }
            if active > 0 && dormant > 0 {
                out.active_dormant_shared_blocks += 1;
            }
            if transient > 0 {
                out.transient_owner_blocks += 1;
            }
            if pending > 0 {
                out.pending_unpin_blocks += 1;
            }
            if owned > 0 || pending > 0 {
                out.live_blocks += 1;
            } else if cache > 0 {
                out.cache_only_blocks += 1;
            }
        }
        Some(out)
    }

    /// Atomically allocates `n` fresh blocks with reference count `1`.
    /// Never returns [`NULL_BLOCK`]. On insufficient capacity, leaves the pool unchanged.
    pub fn allocate(&mut self, n: usize) -> Result<Vec<u32>, EngError> {
        if n > self.free.len() {
            return Err(EngError::MemoryPlan(format!(
                "paged block pool cannot allocate {n} blocks (available: {})",
                self.free.len()
            )));
        }
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            let block = self
                .free
                .pop()
                .expect("free length checked before allocation");
            debug_assert_ne!(block, NULL_BLOCK);
            let slot = &mut self.refcounts[block as usize];
            debug_assert_eq!(*slot, 0);
            *slot = 1;
            out.push(block);
        }
        Ok(out)
    }

    /// Increments the reference count of an already-allocated non-null block.
    pub fn pin(&mut self, block: u32) -> Result<u32, EngError> {
        self.validate_live_block(block)?;
        let count = &mut self.refcounts[block as usize];
        let next = count.checked_add(1).ok_or_else(|| {
            EngError::MemoryPlan(format!("block {block} reference count overflow"))
        })?;
        *count = next;
        Ok(next)
    }

    /// Decrements the reference count of a live non-null block, returning it to the free list only
    /// at a reference count of `0`.
    pub fn release(&mut self, block: u32) -> Result<u32, EngError> {
        self.validate_live_block(block)?;
        let count = &mut self.refcounts[block as usize];
        *count -= 1;
        let remaining = *count;
        if remaining == 0 {
            self.free.push(block);
        }
        Ok(remaining)
    }

    /// Releases every block in `blocks`. Runs the validation of all entries before mutating so an
    /// invalid block id cannot leave the pool partially updated.
    pub fn release_all(&mut self, blocks: &[u32]) -> Result<(), EngError> {
        let mut counts: HashMap<u32, u32> = HashMap::new();
        for &block in blocks {
            self.validate_live_block(block)?;
            let needed = counts.entry(block).or_insert(0);
            *needed = needed.saturating_add(1);
            if *needed > self.refcounts[block as usize] {
                return Err(EngError::BadRequest(format!(
                    "release_all releases block {block} more times than its refcount"
                )));
            }
        }
        for &block in blocks {
            let _ = self.release(block)?;
        }
        Ok(())
    }

    /// Releases every non-null (`!= NULL_BLOCK`) entry in `blocks`. Runs the validation of all live
    /// entries before mutating so an invalid block id cannot leave the pool partially updated.
    pub fn release_all_non_null(&mut self, blocks: &[u32]) -> Result<(), EngError> {
        let mut counts: HashMap<u32, u32> = HashMap::new();
        for &block in blocks {
            if block == NULL_BLOCK {
                continue;
            }
            self.validate_live_block(block)?;
            let needed = counts.entry(block).or_insert(0);
            *needed = needed.saturating_add(1);
            if *needed > self.refcounts[block as usize] {
                return Err(EngError::BadRequest(format!(
                    "release_all_non_null releases block {block} more times than its refcount"
                )));
            }
        }
        for &block in blocks {
            if block != NULL_BLOCK {
                let _ = self.release(block)?;
            }
        }
        Ok(())
    }

    /// Copy-on-write forks a parent sequence of `parent_len` tokens across `parent_blocks`.
    ///
    /// - Pins every full block (`parent_len / block_size`) of the parent for shared read access.
    /// - Allocates a fresh tail block **only** for `parent_len % block_size != 0`.
    /// - Registers a [`DeferredUnpin`] token pinning the parent's partial tail block so it cannot
    ///   be recycled before the caller's async copy-done fence completes.
    pub fn fork_sequence(
        &mut self,
        parent_blocks: &[u32],
        parent_len: usize,
        block_size: usize,
    ) -> Result<ForkResult, EngError> {
        if block_size == 0 {
            return Err(EngError::BadRequest(
                "fork_sequence block_size must be at least 1".to_string(),
            ));
        }
        let expected_blocks = parent_len.div_ceil(block_size);
        if parent_blocks.len() != expected_blocks {
            return Err(EngError::BadRequest(format!(
                "fork_sequence expected {expected_blocks} parent blocks for len {parent_len} \
                 (block_size {block_size}), got {}",
                parent_blocks.len()
            )));
        }
        // Validate every parent block and check refcount headroom before mutating.
        let mut required_pins: HashMap<u32, u32> = HashMap::new();
        for &block in parent_blocks {
            self.validate_live_block(block)?;
            let entry = required_pins.entry(block).or_insert(0);
            *entry = entry.saturating_add(1);
            if self.refcounts[block as usize].checked_add(*entry).is_none() {
                return Err(EngError::MemoryPlan(format!(
                    "block {block} reference count would overflow on fork"
                )));
            }
        }

        let full_blocks = parent_len / block_size;
        let tail_tokens = parent_len % block_size;
        if tail_tokens > 0 && self.free.is_empty() {
            return Err(EngError::MemoryPlan(
                "paged block pool has no free block for forked partial tail".to_string(),
            ));
        }
        if tail_tokens > 0 && self.next_unpin_id == u64::MAX {
            return Err(EngError::MemoryPlan(
                "deferred unpin id overflow".to_string(),
            ));
        }

        let mut child_blocks = Vec::with_capacity(expected_blocks);
        for &block in &parent_blocks[..full_blocks] {
            let _ = self.pin(block)?;
            child_blocks.push(block);
        }

        let (tail_copy, deferred_unpin) = if tail_tokens > 0 {
            let src_block = parent_blocks[full_blocks];
            let dst_block = self.allocate(1)?[0];
            child_blocks.push(dst_block);
            // Pin the parent partial tail block under a deferred-unpin fence so
            // releasing the parent before the async copy completes cannot free it.
            let _ = self.pin(src_block)?;
            let token_id = self.next_unpin_id;
            self.next_unpin_id = self
                .next_unpin_id
                .checked_add(1)
                .ok_or_else(|| EngError::MemoryPlan("deferred unpin id overflow".to_string()))?;
            let pending_refs = &mut self.pending_block_refs[src_block as usize];
            *pending_refs = pending_refs.checked_add(1).ok_or_else(|| {
                EngError::MemoryPlan(format!(
                    "deferred unpin reference count overflow for block {src_block}"
                ))
            })?;
            self.pending_unpins.insert(token_id, vec![src_block]);
            (
                Some(TailCopy {
                    src_block,
                    dst_block,
                    tokens: tail_tokens,
                }),
                Some(DeferredUnpin { id: token_id }),
            )
        } else {
            (None, None)
        };

        Ok(ForkResult {
            child_blocks,
            shared_full_blocks: full_blocks,
            tail_copy,
            deferred_unpin,
        })
    }

    /// Tiered Copy-on-Write fork for sequences that may have cold/evicted (`NULL_BLOCK`) full
    /// blocks backed in host RAM or local NVMe:
    /// - Pins every hot (`!= NULL_BLOCK`) full block (`refcount += 1`).
    /// - Preserves cold (`NULL_BLOCK`) full blocks as `NULL_BLOCK` in `child_blocks` without
    ///   touching pool refcounts.
    /// - Requires any partial tail block (`parent_len % block_size != 0`) to be hot (`!= NULL_BLOCK`)
    ///   for Copy-on-Write tail cloning and [`DeferredUnpin`] reader fencing.
    pub fn fork_sequence_tiered(
        &mut self,
        parent_blocks: &[u32],
        parent_len: usize,
        block_size: usize,
    ) -> Result<ForkResult, EngError> {
        if block_size == 0 {
            return Err(EngError::BadRequest(
                "fork_sequence_tiered block_size must be at least 1".to_string(),
            ));
        }
        let expected_blocks = parent_len.div_ceil(block_size);
        if parent_blocks.len() != expected_blocks {
            return Err(EngError::BadRequest(format!(
                "fork_sequence_tiered expected {expected_blocks} parent blocks for len {parent_len} \
                 (block_size {block_size}), got {}",
                parent_blocks.len()
            )));
        }
        let full_blocks = parent_len / block_size;
        let tail_tokens = parent_len % block_size;
        let mut required_pins: HashMap<u32, u32> = HashMap::new();
        for (idx, &block) in parent_blocks.iter().enumerate() {
            if block == NULL_BLOCK {
                if idx == full_blocks && tail_tokens > 0 {
                    return Err(EngError::BadRequest(
                        "fork_sequence_tiered requires hot partial tail block before CoW fork"
                            .to_string(),
                    ));
                }
                continue;
            }
            self.validate_live_block(block)?;
            let entry = required_pins.entry(block).or_insert(0);
            *entry = entry.saturating_add(1);
            if self.refcounts[block as usize].checked_add(*entry).is_none() {
                return Err(EngError::MemoryPlan(format!(
                    "block {block} reference count would overflow on tiered fork"
                )));
            }
        }
        if tail_tokens > 0 && self.free.is_empty() {
            return Err(EngError::MemoryPlan(
                "paged block pool has no free block for forked partial tail".to_string(),
            ));
        }
        if tail_tokens > 0 && self.next_unpin_id == u64::MAX {
            return Err(EngError::MemoryPlan(
                "deferred unpin id overflow".to_string(),
            ));
        }

        let mut child_blocks = Vec::with_capacity(expected_blocks);
        let mut shared_hot_full = 0usize;
        for &block in &parent_blocks[..full_blocks] {
            if block == NULL_BLOCK {
                child_blocks.push(NULL_BLOCK);
            } else {
                let _ = self.pin(block)?;
                child_blocks.push(block);
                shared_hot_full += 1;
            }
        }

        let (tail_copy, deferred_unpin) = if tail_tokens > 0 {
            let src_block = parent_blocks[full_blocks];
            let dst_block = self.allocate(1)?[0];
            child_blocks.push(dst_block);
            let _ = self.pin(src_block)?;
            let token_id = self.next_unpin_id;
            self.next_unpin_id = self
                .next_unpin_id
                .checked_add(1)
                .ok_or_else(|| EngError::MemoryPlan("deferred unpin id overflow".to_string()))?;
            let pending_refs = &mut self.pending_block_refs[src_block as usize];
            *pending_refs = pending_refs.checked_add(1).ok_or_else(|| {
                EngError::MemoryPlan(format!(
                    "deferred unpin reference count overflow for block {src_block}"
                ))
            })?;
            self.pending_unpins.insert(token_id, vec![src_block]);
            (
                Some(TailCopy {
                    src_block,
                    dst_block,
                    tokens: tail_tokens,
                }),
                Some(DeferredUnpin { id: token_id }),
            )
        } else {
            (None, None)
        };

        Ok(ForkResult {
            child_blocks,
            shared_full_blocks: shared_hot_full,
            tail_copy,
            deferred_unpin,
        })
    }

    /// Completes a [`DeferredUnpin`] fence after the async copy-done event has fired,
    /// releasing the pinned parent blocks. Returns how many block pins were released.
    pub fn complete_deferred_unpin(&mut self, token: DeferredUnpin) -> Result<usize, EngError> {
        let Some(blocks) = self.pending_unpins.remove(&token.id) else {
            return Err(EngError::BadRequest(format!(
                "unknown or already completed deferred unpin token {}",
                token.id
            )));
        };
        let count = blocks.len();
        for block in blocks {
            let idx = block as usize;
            let pending = self.pending_block_refs.get_mut(idx).ok_or_else(|| {
                EngError::BadRequest(format!(
                    "deferred unpin block {block} out of range for pool"
                ))
            })?;
            *pending = pending.checked_sub(1).ok_or_else(|| {
                EngError::BadRequest(format!(
                    "deferred unpin block {block} has no pending fence record"
                ))
            })?;
            let _ = self.release(block)?;
        }
        Ok(count)
    }

    /// Returns true for a `block` currently pinned by any in-flight [`DeferredUnpin`] fence.
    pub fn has_pending_unpin_for(&self, block: u32) -> bool {
        self.pending_unpins
            .values()
            .any(|blocks| blocks.contains(&block))
    }

    /// Extends physical slot capacity to `new_total_blocks` without disturbing existing pins or
    /// refcounts. Newly added high-index slots are placed underneath existing low-index free slots
    /// so normal O(1) allocations continue favoring low indices.
    pub fn grow_capacity(&mut self, new_total_blocks: usize) -> Result<usize, EngError> {
        if new_total_blocks < self.total_blocks {
            return Err(EngError::BadRequest(format!(
                "paged block pool grow_capacity target {new_total_blocks} < current {}",
                self.total_blocks
            )));
        }
        if new_total_blocks > u32::MAX as usize {
            return Err(EngError::BadRequest(
                "paged block pool new_total_blocks exceeds u32::MAX".to_string(),
            ));
        }
        let added = new_total_blocks - self.total_blocks;
        if added == 0 {
            return Ok(0);
        }
        let old_total = self.total_blocks;
        self.refcounts.resize(new_total_blocks, 0);
        self.pending_block_refs.resize(new_total_blocks, 0);
        let mut new_free = Vec::with_capacity(self.free.len() + added);
        for block in (old_total..new_total_blocks).rev() {
            new_free.push(block as u32);
        }
        new_free.extend_from_slice(&self.free);
        self.free = new_free;
        self.total_blocks = new_total_blocks;
        Ok(added)
    }

    /// Returns all currently live (`refcount > 0`) physical block indices `>= target_total_blocks`.
    pub fn live_blocks_above(&self, target_total_blocks: usize) -> Vec<u32> {
        if target_total_blocks >= self.total_blocks {
            return Vec::new();
        }
        let mut out = Vec::new();
        for b in target_total_blocks..self.total_blocks {
            if self.refcounts[b] > 0 {
                out.push(b as u32);
            }
        }
        out
    }

    /// Returns true iff every physical block `>= target_total_blocks` has `refcount == 0` and is
    /// not held by any pending [`DeferredUnpin`] fence.
    pub fn can_shrink_to(&self, target_total_blocks: usize) -> bool {
        if target_total_blocks < 2 || target_total_blocks > self.total_blocks {
            return false;
        }
        for b in target_total_blocks..self.total_blocks {
            if self.refcounts[b] != 0 || self.has_pending_unpin_for(b as u32) {
                return false;
            }
        }
        true
    }

    /// Atomically allocates `n` free blocks with physical index strictly `< limit_block`
    /// (preferring lowest free indices). Leaves the pool untouched with fewer than `n` low
    /// blocks free.
    pub fn allocate_below(&mut self, n: usize, limit_block: u32) -> Result<Vec<u32>, EngError> {
        if n == 0 {
            return Ok(Vec::new());
        }
        let mut chosen_positions = Vec::with_capacity(n);
        for (idx, &block) in self.free.iter().enumerate().rev() {
            if block < limit_block {
                chosen_positions.push(idx);
                if chosen_positions.len() == n {
                    break;
                }
            }
        }
        if chosen_positions.len() < n {
            return Err(EngError::MemoryPlan(format!(
                "paged block pool cannot allocate {n} blocks below {limit_block} (found {})",
                chosen_positions.len()
            )));
        }
        // `chosen_positions` is strictly descending in `self.free`, so `remove` preserves the
        // remaining indices cleanly.
        let mut out = Vec::with_capacity(n);
        for pos in chosen_positions {
            let block = self.free.remove(pos);
            debug_assert_ne!(block, NULL_BLOCK);
            debug_assert_eq!(self.refcounts[block as usize], 0);
            self.refcounts[block as usize] = 1;
            out.push(block);
        }
        Ok(out)
    }

    /// Transfers all reference counts from live `old_block` onto a freshly allocated exclusive
    /// destination `new_block` (`refcount == 1`), returning `old_block` to the free list.
    /// Refuses blocks held by any in-flight [`DeferredUnpin`] fence.
    pub fn remap_live_block(&mut self, old_block: u32, new_block: u32) -> Result<(), EngError> {
        self.validate_live_block(old_block)?;
        self.validate_live_block(new_block)?;
        if old_block == new_block {
            return Err(EngError::BadRequest(format!(
                "remap_live_block requires distinct src/dst blocks (got {old_block})"
            )));
        }
        if self.refcounts[new_block as usize] != 1 {
            return Err(EngError::BadRequest(format!(
                "remap_live_block destination block {new_block} must have refcount 1 (got {})",
                self.refcounts[new_block as usize]
            )));
        }
        if self.has_pending_unpin_for(old_block) || self.has_pending_unpin_for(new_block) {
            return Err(EngError::BadRequest(format!(
                "remap_live_block refused while deferred unpin fence pins block {old_block} or {new_block}"
            )));
        }
        let rc = self.refcounts[old_block as usize];
        self.refcounts[new_block as usize] = rc;
        self.refcounts[old_block as usize] = 0;
        self.free.push(old_block);
        Ok(())
    }

    /// Contracts physical slot capacity down to `target_total_blocks` after verifying zero live
    /// references and zero pending deferred-unpin fences remain in `target_total_blocks..total_blocks`.
    pub fn shrink_capacity(&mut self, target_total_blocks: usize) -> Result<usize, EngError> {
        if target_total_blocks < 2 || target_total_blocks > self.total_blocks {
            return Err(EngError::BadRequest(format!(
                "paged block pool shrink_capacity target {target_total_blocks} outside 2..={}",
                self.total_blocks
            )));
        }
        let removed = self.total_blocks - target_total_blocks;
        if removed == 0 {
            return Ok(0);
        }
        if !self.can_shrink_to(target_total_blocks) {
            return Err(EngError::BadRequest(format!(
                "paged block pool cannot shrink to {target_total_blocks}: live refs or pending unpins remain"
            )));
        }
        self.free.retain(|&b| (b as usize) < target_total_blocks);
        self.refcounts.truncate(target_total_blocks);
        self.pending_block_refs.truncate(target_total_blocks);
        self.total_blocks = target_total_blocks;
        Ok(removed)
    }

    fn validate_live_block(&self, block: u32) -> Result<(), EngError> {
        if block == NULL_BLOCK {
            return Err(EngError::BadRequest(
                "block 0 is permanently reserved as the null block".to_string(),
            ));
        }
        let Some(&rc) = self.refcounts.get(block as usize) else {
            return Err(EngError::BadRequest(format!(
                "block {block} is out of range (total_blocks: {})",
                self.total_blocks
            )));
        };
        if rc == 0 {
            return Err(EngError::BadRequest(format!(
                "block {block} is not allocated (refcount is 0)"
            )));
        }
        Ok(())
    }
}

/// Expands a compact logical token range `(start_pos, len)` over `block_table` into
/// physical KV slot indices (`physical_block * block_size + intra_block_offset`) with
/// an explicit `i32` overflow guard.
pub fn expand_block_indices(
    block_table: &[u32],
    start_pos: usize,
    len: usize,
    block_size: usize,
) -> Result<Vec<i32>, EngError> {
    if block_size == 0 {
        return Err(EngError::BadRequest(
            "expand_block_indices block_size must be at least 1".to_string(),
        ));
    }
    if len == 0 {
        return Ok(Vec::new());
    }
    let end_pos = start_pos.checked_add(len).ok_or_else(|| {
        EngError::BadRequest("expand_block_indices range overflows usize".to_string())
    })?;
    let last_logical_block = (end_pos - 1) / block_size;
    if last_logical_block >= block_table.len() {
        return Err(EngError::BadRequest(format!(
            "logical block {last_logical_block} out of range for block_table len {}",
            block_table.len()
        )));
    }

    let mut out = Vec::with_capacity(len);
    for pos in start_pos..end_pos {
        let logical_block = pos / block_size;
        let offset = pos % block_size;
        let phys_block = block_table[logical_block];
        if phys_block == NULL_BLOCK {
            return Err(EngError::BadRequest(format!(
                "block_table[{logical_block}] references reserved null block 0"
            )));
        }
        let slot = (phys_block as usize)
            .checked_mul(block_size)
            .and_then(|base| base.checked_add(offset))
            .ok_or_else(|| {
                EngError::MemoryPlan(format!(
                    "physical KV slot index for block {phys_block} offset {offset} overflows usize"
                ))
            })?;
        let slot_i32 = i32::try_from(slot).map_err(|_| {
            EngError::MemoryPlan(format!(
                "physical KV slot index {slot} (block {phys_block}, block_size {block_size}, \
                 offset {offset}) overflows i32"
            ))
        })?;
        out.push(slot_i32);
    }
    Ok(out)
}

/// Generation-tagged logical handle referencing a physical recurrent/convolutional state slot
/// inside [`StateSlotPool`].
///
/// Releasing a handle increments its slot table generation so any copied stale [`StateHandle`]
/// is rejected deterministically even after `handle_id` is recycled.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct StateHandle {
    pub handle_id: u32,
    pub generation: u64,
}

/// Action required before executing a mutating recurrent-state step on a [`StateHandle`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StateWriteAction {
    /// Handle is the sole owner (`ref_count == 1`) of `slot_id`. Mutate in place with zero copy.
    InPlace { slot_id: u32 },
    /// Handle shared `src_slot` (`ref_count > 1`). A private `dst_slot` has been allocated for the
    /// caller to copy `src_slot -> dst_slot` before mutating this token step.
    CopyOnWrite { src_slot: u32, dst_slot: u32 },
}

/// Byte-normalized recomputation utility (`FLOPs_saved / recurrent_bytes`) for ordering unpinned
/// recurrent checkpoints under slot pressure (Marconi utility-density principle).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RecurrentCheckpointCost {
    /// Total recomputation FLOPs saved by restoring from this checkpoint instead of re-prefilling.
    pub flops_saved: f64,
    /// Estimated net latency savings (`ms`) relative to cold recomputation, with calibration.
    pub net_ms_saved: f64,
    /// Physical recurrent-state bytes occupied by one contiguous state slot.
    pub recurrent_bytes: u64,
}

impl RecurrentCheckpointCost {
    /// Constructs checkpoint utility directly from saved recomputation FLOPs and slot byte size.
    pub fn from_flops(flops_saved: f64, recurrent_bytes: u64) -> Self {
        Self {
            flops_saved: if flops_saved.is_finite() {
                flops_saved.max(0.0)
            } else {
                0.0
            },
            net_ms_saved: 0.0,
            recurrent_bytes: recurrent_bytes.max(1),
        }
    }

    /// Bridges [`crate::family::kv_disk::cost::RestoreCostEstimate`] into byte-normalized
    /// checkpoint utility given calibrated `flops_per_ms` and recurrent slot byte footprint.
    #[allow(
        dead_code,
        reason = "shared RestoreCostEstimate bridge for recurrent checkpoint eviction priority"
    )]
    pub(crate) fn from_restore_estimate(
        est: crate::family::kv_disk::cost::RestoreCostEstimate,
        flops_per_ms: f64,
        recurrent_bytes: u64,
    ) -> Self {
        let net_ms = (est.cold_prefill_ms - est.total_restored_ms()).max(0.0);
        let rate = if flops_per_ms.is_finite() {
            flops_per_ms.max(0.0)
        } else {
            0.0
        };
        Self {
            flops_saved: net_ms * rate,
            net_ms_saved: net_ms,
            recurrent_bytes: recurrent_bytes.max(1),
        }
    }

    /// Utility density (`FLOPs_saved / recurrent_bytes`). Lower values are evicted first.
    pub fn utility_per_byte(self) -> f64 {
        self.flops_saved.max(0.0) / (self.recurrent_bytes.max(1) as f64)
    }
}

#[derive(Clone, Copy, Debug)]
struct StateHandleEntry {
    slot_id: u32,
    generation: u64,
    alive: bool,
    immutable_checkpoint: bool,
    pinned: bool,
    cost: Option<RecurrentCheckpointCost>,
    created_tick: u64,
}

/// Non-pageable per-sequence state slot allocator (for recurrent or convolutional layer states that
/// must remain contiguous per live sequence). It provides reference-counted copy-on-write
/// [`StateHandle`] aliasing, immutable checkpoints, and $O(1)$ rollback.
pub struct StateSlotPool {
    capacity: usize,
    ref_counts: Vec<u32>,
    direct_owned: Vec<bool>,
    free: Vec<u32>,
    handles: Vec<StateHandleEntry>,
    free_handles: Vec<u32>,
    live_handle_count: usize,
    next_tick: u64,
}

impl StateSlotPool {
    /// Computes the recommended slot capacity `ceil(1.2 * max_seqs) + 1` using
    /// exact integer arithmetic so transient swap/fork overlaps have headroom.
    pub fn recommended_capacity(max_seqs: usize) -> usize {
        max_seqs.saturating_mul(6).div_ceil(5).saturating_add(1)
    }

    /// Creates a state-slot pool sized via [`StateSlotPool::recommended_capacity`].
    pub fn for_max_seqs(max_seqs: usize) -> Result<Self, EngError> {
        Self::new(Self::recommended_capacity(max_seqs))
    }

    /// Creates a state-slot pool with an explicit number of slots (`0..capacity`).
    pub fn new(capacity: usize) -> Result<Self, EngError> {
        if capacity > u32::MAX as usize {
            return Err(EngError::BadRequest(
                "state slot pool capacity exceeds u32::MAX".to_string(),
            ));
        }
        let mut free = Vec::with_capacity(capacity);
        for slot in (0..capacity).rev() {
            free.push(slot as u32);
        }
        Ok(Self {
            capacity,
            ref_counts: vec![0; capacity],
            direct_owned: vec![false; capacity],
            free,
            handles: Vec::new(),
            free_handles: Vec::new(),
            live_handle_count: 0,
            next_tick: 1,
        })
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn available(&self) -> usize {
        self.free.len()
    }

    pub fn in_use(&self) -> usize {
        self.capacity.saturating_sub(self.free.len())
    }

    /// Current reference count of physical `slot`, or `None` for an out-of-range slot.
    pub fn slot_refcount(&self, slot: u32) -> Option<u32> {
        self.ref_counts.get(slot as usize).copied()
    }

    /// Number of currently live logical [`StateHandle`]s.
    pub fn live_handles(&self) -> usize {
        self.live_handle_count
    }

    /// Resolves `handle` to its current physical `slot_id`, rejecting stale or released handles.
    pub fn physical_slot(&self, handle: StateHandle) -> Result<u32, EngError> {
        Ok(self.validate_handle(handle)?.slot_id)
    }

    /// Acquires one raw unshared state slot (`ref_count = 1`) or returns `MemoryPlan`
    /// on exhaustion.
    pub fn acquire(&mut self) -> Result<u32, EngError> {
        let slot = self.alloc_physical_slot()?;
        self.direct_owned[slot as usize] = true;
        Ok(slot)
    }

    /// Releases a state slot previously acquired via [`Self::acquire`].
    pub fn release(&mut self, slot: u32) -> Result<(), EngError> {
        let idx = slot as usize;
        if idx >= self.capacity {
            return Err(EngError::BadRequest(format!(
                "state slot {slot} out of range (capacity: {})",
                self.capacity
            )));
        }
        if self.ref_counts[idx] == 0 {
            return Err(EngError::BadRequest(format!(
                "state slot {slot} is not currently acquired"
            )));
        }
        if !self.direct_owned[idx] {
            return Err(EngError::BadRequest(format!(
                "state slot {slot} is managed by logical StateHandles; use release_handle"
            )));
        }
        self.direct_owned[idx] = false;
        self.dec_slot_ref(slot);
        Ok(())
    }

    /// Allocates a private physical state slot (`ref_count = 1`) wrapped in a generation-safe
    /// [`StateHandle`], evicting an unpinned checkpoint as needed.
    pub fn acquire_handle(&mut self) -> Result<StateHandle, EngError> {
        let slot = self.alloc_physical_slot()?;
        self.alloc_handle_entry(slot, false, false, None)
    }

    /// Zero-copy $O(1)$ fork of `parent`: returns a new mutable [`StateHandle`] sharing `parent`'s
    /// physical slot (`ref_count += 1`) without allocating a new physical slot until mutation.
    pub fn fork_handle(&mut self, parent: StateHandle) -> Result<StateHandle, EngError> {
        let slot_id = self.validate_handle(parent)?.slot_id;
        self.inc_slot_ref(slot_id)?;
        match self.alloc_handle_entry(slot_id, false, false, None) {
            Ok(h) => Ok(h),
            Err(err) => {
                self.dec_slot_ref(slot_id);
                Err(err)
            }
        }
    }

    /// Zero-copy $O(1)$ immutable checkpoint over `source` with Marconi recomputation-cost metadata.
    ///
    /// Immutable checkpoints reject [`Self::prepare_write`]. While `pinned == true`, they are also
    /// protected from automatic slot-pressure eviction.
    pub fn pin_checkpoint(
        &mut self,
        source: StateHandle,
        cost: RecurrentCheckpointCost,
        pinned: bool,
    ) -> Result<StateHandle, EngError> {
        let slot_id = self.validate_handle(source)?.slot_id;
        self.inc_slot_ref(slot_id)?;
        match self.alloc_handle_entry(slot_id, true, pinned, Some(cost)) {
            Ok(h) => Ok(h),
            Err(err) => {
                self.dec_slot_ref(slot_id);
                Err(err)
            }
        }
    }

    /// Updates whether an immutable `checkpoint` handle is protected from slot-pressure eviction.
    pub fn set_checkpoint_pinned(
        &mut self,
        checkpoint: StateHandle,
        pinned: bool,
    ) -> Result<(), EngError> {
        let entry = self.validate_handle_mut(checkpoint)?;
        if !entry.immutable_checkpoint {
            return Err(EngError::BadRequest(format!(
                "state handle {} is not an immutable checkpoint",
                checkpoint.handle_id
            )));
        }
        entry.pinned = pinned;
        Ok(())
    }

    /// Evicts unpinned immutable checkpoints in ascending Marconi `utility_per_byte()` order
    /// (`FLOPs_saved / recurrent_bytes`, breaking ties by oldest creation tick). The eviction
    /// continues until at least `needed_slots` physical slots are available or no eligible unpinned
    /// checkpoint remains.
    pub fn evict_checkpoints_for_slots(
        &mut self,
        needed_slots: usize,
    ) -> Result<Vec<StateHandle>, EngError> {
        let mut evicted = Vec::new();
        while self.free.len() < needed_slots {
            let Some(victim) = self.select_checkpoint_eviction_victim() else {
                break;
            };
            let _ = self.release_handle(victim)?;
            evicted.push(victim);
        }
        Ok(evicted)
    }

    /// Ensures `handle` owns a private writable physical slot before a mutating recurrent step:
    /// - Returns [`StateWriteAction::InPlace`] for `ref_count == 1` (zero copy).
    /// - Returns [`StateWriteAction::CopyOnWrite`] for `ref_count > 1`, allocating `dst_slot` only
    ///   on the first mutating step and leaving all shared checkpoints/forks untouched.
    pub fn prepare_write(&mut self, handle: StateHandle) -> Result<StateWriteAction, EngError> {
        let (src_slot, immutable) = {
            let entry = self.validate_handle(handle)?;
            (entry.slot_id, entry.immutable_checkpoint)
        };
        if immutable {
            return Err(EngError::BadRequest(format!(
                "cannot mutate immutable recurrent checkpoint handle {}",
                handle.handle_id
            )));
        }
        let rc = self.ref_counts[src_slot as usize];
        debug_assert!(rc >= 1);
        if rc == 1 {
            return Ok(StateWriteAction::InPlace { slot_id: src_slot });
        }
        let dst_slot = self.alloc_physical_slot()?;
        self.dec_slot_ref(src_slot);
        self.handles[handle.handle_id as usize].slot_id = dst_slot;
        Ok(StateWriteAction::CopyOnWrite { src_slot, dst_slot })
    }

    /// Transactional $O(1)$ rollback: releases the physical slot of a `branch` that diverged from
    /// `checkpoint` and re-aliases `branch` back onto `checkpoint`'s physical slot.
    pub fn rollback_to(
        &mut self,
        branch: StateHandle,
        checkpoint: StateHandle,
    ) -> Result<u32, EngError> {
        let (branch_slot, branch_immutable) = {
            let b = self.validate_handle(branch)?;
            (b.slot_id, b.immutable_checkpoint)
        };
        if branch_immutable {
            return Err(EngError::BadRequest(format!(
                "cannot roll back immutable checkpoint handle {}",
                branch.handle_id
            )));
        }
        let checkpoint_slot = self.validate_handle(checkpoint)?.slot_id;
        if branch_slot == checkpoint_slot {
            return Ok(checkpoint_slot);
        }
        self.inc_slot_ref(checkpoint_slot)?;
        self.dec_slot_ref(branch_slot);
        self.handles[branch.handle_id as usize].slot_id = checkpoint_slot;
        Ok(checkpoint_slot)
    }

    /// Commits a speculative `branch` past `checkpoint`, releasing `checkpoint`'s handle reference
    /// (freeing an unshared pre-speculation slot) and returning `branch`'s active `slot_id`.
    pub fn commit_branch(
        &mut self,
        branch: StateHandle,
        checkpoint: StateHandle,
    ) -> Result<u32, EngError> {
        if branch == checkpoint {
            return Err(EngError::BadRequest(
                "commit_branch requires distinct branch and checkpoint handles".to_string(),
            ));
        }
        let (branch_slot, branch_immutable) = {
            let b = self.validate_handle(branch)?;
            (b.slot_id, b.immutable_checkpoint)
        };
        if branch_immutable {
            return Err(EngError::BadRequest(format!(
                "cannot commit an immutable checkpoint handle {}",
                branch.handle_id
            )));
        }
        let _ = self.validate_handle(checkpoint)?;
        let _ = self.release_handle(checkpoint)?;
        Ok(branch_slot)
    }

    /// Releases a live [`StateHandle`], bumping its generation to invalidate stale copies
    /// and returning the physical slot to the free list at a reference count of `0`.
    pub fn release_handle(&mut self, handle: StateHandle) -> Result<u32, EngError> {
        let slot_id = {
            let entry = self.validate_handle_mut(handle)?;
            let slot_id = entry.slot_id;
            entry.alive = false;
            entry.immutable_checkpoint = false;
            entry.pinned = false;
            entry.cost = None;
            entry.generation = entry.generation.wrapping_add(1).max(1);
            slot_id
        };
        self.live_handle_count = self.live_handle_count.saturating_sub(1);
        self.free_handles.push(handle.handle_id);
        Ok(self.dec_slot_ref(slot_id))
    }

    /// Verifies that every acquired state slot and logical handle has been released.
    pub fn assert_no_leaks(&self) -> Result<(), EngError> {
        let leaked = self.in_use();
        if leaked > 0 || self.live_handle_count > 0 {
            return Err(EngError::MemoryPlan(format!(
                "state slot pool leak detected: {leaked} of {} slots and {} handles still in use",
                self.capacity, self.live_handle_count
            )));
        }
        Ok(())
    }

    fn alloc_physical_slot(&mut self) -> Result<u32, EngError> {
        if self.free.is_empty() {
            let _ = self.evict_checkpoints_for_slots(1)?;
        }
        let Some(slot) = self.free.pop() else {
            return Err(EngError::MemoryPlan(format!(
                "state slot pool exhausted (capacity: {})",
                self.capacity
            )));
        };
        debug_assert_eq!(self.ref_counts[slot as usize], 0);
        self.ref_counts[slot as usize] = 1;
        self.direct_owned[slot as usize] = false;
        Ok(slot)
    }

    fn inc_slot_ref(&mut self, slot: u32) -> Result<u32, EngError> {
        let rc = &mut self.ref_counts[slot as usize];
        let next = rc.checked_add(1).ok_or_else(|| {
            EngError::MemoryPlan(format!("state slot {slot} reference count overflow"))
        })?;
        *rc = next;
        Ok(next)
    }

    fn dec_slot_ref(&mut self, slot: u32) -> u32 {
        let rc = &mut self.ref_counts[slot as usize];
        debug_assert!(*rc >= 1);
        *rc -= 1;
        let rem = *rc;
        if rem == 0 {
            self.free.push(slot);
        }
        rem
    }

    fn alloc_handle_entry(
        &mut self,
        slot_id: u32,
        immutable_checkpoint: bool,
        pinned: bool,
        cost: Option<RecurrentCheckpointCost>,
    ) -> Result<StateHandle, EngError> {
        let tick = self.next_tick;
        self.next_tick = self.next_tick.saturating_add(1);
        if let Some(handle_id) = self.free_handles.pop() {
            let entry = &mut self.handles[handle_id as usize];
            entry.slot_id = slot_id;
            entry.alive = true;
            entry.immutable_checkpoint = immutable_checkpoint;
            entry.pinned = pinned;
            entry.cost = cost;
            entry.created_tick = tick;
            self.live_handle_count += 1;
            return Ok(StateHandle {
                handle_id,
                generation: entry.generation,
            });
        }
        let handle_id = u32::try_from(self.handles.len()).map_err(|_| {
            EngError::MemoryPlan("state handle table exceeds u32::MAX entries".to_string())
        })?;
        let generation = 1;
        self.handles.push(StateHandleEntry {
            slot_id,
            generation,
            alive: true,
            immutable_checkpoint,
            pinned,
            cost,
            created_tick: tick,
        });
        self.live_handle_count += 1;
        Ok(StateHandle {
            handle_id,
            generation,
        })
    }

    fn validate_handle(&self, handle: StateHandle) -> Result<&StateHandleEntry, EngError> {
        let Some(entry) = self.handles.get(handle.handle_id as usize) else {
            return Err(EngError::BadRequest(format!(
                "state handle {} out of range",
                handle.handle_id
            )));
        };
        if !entry.alive || entry.generation != handle.generation {
            return Err(EngError::BadRequest(format!(
                "stale or released state handle {} (gen {}, current gen {})",
                handle.handle_id, handle.generation, entry.generation
            )));
        }
        Ok(entry)
    }

    fn validate_handle_mut(
        &mut self,
        handle: StateHandle,
    ) -> Result<&mut StateHandleEntry, EngError> {
        let Some(entry) = self.handles.get_mut(handle.handle_id as usize) else {
            return Err(EngError::BadRequest(format!(
                "state handle {} out of range",
                handle.handle_id
            )));
        };
        if !entry.alive || entry.generation != handle.generation {
            return Err(EngError::BadRequest(format!(
                "stale or released state handle {} (gen {}, current gen {})",
                handle.handle_id, handle.generation, entry.generation
            )));
        }
        Ok(entry)
    }

    fn select_checkpoint_eviction_victim(&self) -> Option<StateHandle> {
        // Prefer unpinned immutable checkpoints whose physical slot has ref_count == 1 (so
        // evicting the checkpoint immediately frees a physical slot), ordered by lowest
        // FLOPs_saved / recurrent_bytes, breaking ties by oldest created_tick.
        let mut best: Option<(bool, f64, u64, StateHandle)> = None;
        for (idx, entry) in self.handles.iter().enumerate() {
            if !entry.alive || !entry.immutable_checkpoint || entry.pinned {
                continue;
            }
            let sole_owner = self.ref_counts[entry.slot_id as usize] == 1;
            let utility = entry
                .cost
                .map_or(0.0, RecurrentCheckpointCost::utility_per_byte);
            let candidate = StateHandle {
                handle_id: idx as u32,
                generation: entry.generation,
            };
            let replace = match best {
                None => true,
                Some((best_sole, best_util, best_tick, _)) => {
                    if sole_owner != best_sole {
                        sole_owner
                    } else {
                        match utility.partial_cmp(&best_util) {
                            Some(std::cmp::Ordering::Less) => true,
                            Some(std::cmp::Ordering::Equal) => entry.created_tick < best_tick,
                            _ => false,
                        }
                    }
                }
            };
            if replace {
                best = Some((sole_owner, utility, entry.created_tick, candidate));
            }
        }
        best.and_then(|(sole_owner, _, _, h)| sole_owner.then_some(h))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn null_block_zero_is_permanently_reserved_and_never_allocated_or_freed() {
        let mut pool = PagedBlockPool::new(5).expect("pool");
        assert_eq!(pool.total_blocks(), 5);
        assert_eq!(pool.usable_blocks(), 4);
        assert_eq!(pool.available_blocks(), 4);
        assert_eq!(pool.refcount(NULL_BLOCK), Some(0));

        // Pinning or releasing block 0 is always refused.
        assert!(matches!(pool.pin(NULL_BLOCK), Err(EngError::BadRequest(_))));
        assert!(matches!(
            pool.release(NULL_BLOCK),
            Err(EngError::BadRequest(_))
        ));

        // Allocating all usable blocks yields 1..=4, never 0.
        let blocks = pool.allocate(4).expect("allocate all usable");
        assert_eq!(blocks, vec![1, 2, 3, 4]);
        assert!(!blocks.contains(&NULL_BLOCK));
        assert_eq!(pool.available_blocks(), 0);
        assert!((pool.usage_fraction() - 1.0).abs() < 1e-12);

        // Requesting one more fails without corrupting state.
        assert!(matches!(pool.allocate(1), Err(EngError::MemoryPlan(_))));
        assert_eq!(pool.available_blocks(), 0);

        // Releasing all returns them cleanly.
        pool.release_all(&blocks).expect("release all");
        assert_eq!(pool.available_blocks(), 4);
        assert_eq!(pool.usage_fraction(), 0.0);
    }

    #[test]
    fn refcount_sharing_returns_block_only_when_count_hits_zero() {
        let mut pool = PagedBlockPool::new(4).expect("pool");
        let b = pool.allocate(1).expect("alloc")[0];
        assert_eq!(pool.refcount(b), Some(1));
        assert_eq!(pool.available_blocks(), 2);

        assert_eq!(pool.pin(b).expect("pin 1"), 2);
        assert_eq!(pool.pin(b).expect("pin 2"), 3);
        assert_eq!(pool.available_blocks(), 2);

        assert_eq!(pool.release(b).expect("rel 1"), 2);
        assert_eq!(pool.available_blocks(), 2, "still pinned twice");
        assert_eq!(pool.release(b).expect("rel 2"), 1);
        assert_eq!(pool.available_blocks(), 2, "still pinned once");
        assert_eq!(pool.release(b).expect("rel 3"), 0);
        assert_eq!(pool.available_blocks(), 3, "freed on last release");

        // Double release is refused.
        assert!(matches!(pool.release(b), Err(EngError::BadRequest(_))));
    }

    #[test]
    fn cow_fork_exact_block_boundary_allocates_no_tail_and_shares_all_blocks() {
        let mut pool = PagedBlockPool::new(5).expect("pool");
        let parent = pool.allocate(2).expect("parent blocks"); // 2 * 16 = 32 tokens
        let avail_before = pool.available_blocks();

        let fork = pool
            .fork_sequence(&parent, 32, 16)
            .expect("fork exact boundary");
        assert_eq!(fork.child_blocks, parent);
        assert_eq!(fork.shared_full_blocks, 2);
        assert_eq!(fork.tail_copy, None);
        assert_eq!(fork.deferred_unpin, None);
        assert_eq!(
            pool.available_blocks(),
            avail_before,
            "no fresh block needed"
        );
        for &b in &parent {
            assert_eq!(pool.refcount(b), Some(2));
        }

        // Releasing parent leaves child blocks live at refcount 1.
        pool.release_all(&parent).expect("release parent");
        assert_eq!(pool.available_blocks(), avail_before);
        for &b in &fork.child_blocks {
            assert_eq!(pool.refcount(b), Some(1));
        }

        // Releasing child frees both blocks.
        pool.release_all(&fork.child_blocks).expect("release child");
        assert_eq!(pool.available_blocks(), pool.usable_blocks());
    }

    #[test]
    fn cow_fork_partial_tail_registers_deferred_unpin_preventing_premature_reuse() {
        let mut pool = PagedBlockPool::new(5).expect("pool"); // usable: 1, 2, 3, 4
        // 2 full blocks + 5 tail tokens = 37 tokens across 3 blocks.
        let parent = pool.allocate(3).expect("parent");
        assert_eq!(pool.available_blocks(), 1);

        let fork = pool.fork_sequence(&parent, 37, 16).expect("fork partial");
        assert_eq!(fork.shared_full_blocks, 2);
        assert_eq!(fork.child_blocks.len(), 3);
        assert_eq!(fork.child_blocks[0], parent[0]);
        assert_eq!(fork.child_blocks[1], parent[1]);
        assert_ne!(fork.child_blocks[2], parent[2]);
        assert_eq!(
            fork.tail_copy,
            Some(TailCopy {
                src_block: parent[2],
                dst_block: fork.child_blocks[2],
                tokens: 5,
            })
        );
        let token = fork
            .deferred_unpin
            .expect("partial tail must register deferred unpin");
        assert_eq!(pool.pending_unpins(), 1);
        assert_eq!(pool.available_blocks(), 0);
        // Parent's partial tail block has refcount 2 (parent + deferred unpin fence).
        assert_eq!(pool.refcount(parent[2]), Some(2));

        // Parent finishes/drops BEFORE the async copy-done fence completes.
        pool.release_all(&parent).expect("release parent");
        // Full blocks are still held by child (rc=1); parent's partial tail block
        // MUST stay pinned (rc=1) and NOT return to the free list yet!
        assert_eq!(pool.refcount(parent[2]), Some(1));
        assert_eq!(
            pool.available_blocks(),
            0,
            "parent partial tail must not be recycled before async copy-done fence"
        );
        assert!(matches!(pool.allocate(1), Err(EngError::MemoryPlan(_))));

        // Async copy-done fence fires -> complete_deferred_unpin releases parent[2].
        let released = pool.complete_deferred_unpin(token).expect("complete unpin");
        assert_eq!(released, 1);
        assert_eq!(pool.pending_unpins(), 0);
        assert_eq!(pool.refcount(parent[2]), Some(0));
        assert_eq!(pool.available_blocks(), 1);

        // Releasing child frees remaining blocks cleanly.
        pool.release_all(&fork.child_blocks).expect("release child");
        assert_eq!(pool.available_blocks(), 4);
    }

    #[test]
    fn expand_block_indices_maps_positions_and_guards_i32_overflow() {
        let table = [3_u32, 7, 2];
        // Positions 14..18 with block_size 16 cross from logical block 0 (phys 3)
        // into logical block 1 (phys 7).
        let indices = expand_block_indices(&table, 14, 4, 16).expect("expand");
        assert_eq!(indices, vec![3 * 16 + 14, 3 * 16 + 15, 7 * 16, 7 * 16 + 1]);

        // Empty range yields empty vec.
        assert_eq!(
            expand_block_indices(&table, 0, 0, 16).expect("empty"),
            Vec::<i32>::new()
        );

        // References to null block 0 are refused.
        assert!(matches!(
            expand_block_indices(&[0, 2], 0, 2, 16),
            Err(EngError::BadRequest(_))
        ));

        // Physical slot index exceeding i32::MAX is explicitly refused.
        let huge_block = (i32::MAX as u32 / 16) + 1;
        let err = expand_block_indices(&[huge_block], 0, 1, 16).expect_err("i32 overflow");
        assert!(matches!(err, EngError::MemoryPlan(_)), "got {err:?}");
        assert!(
            err.describe().contains("overflows i32"),
            "{}",
            err.describe()
        );
    }

    #[test]
    fn state_slot_pool_recommended_capacity_exhaustion_recycle_and_leak_check() {
        assert_eq!(StateSlotPool::recommended_capacity(1), 3);
        assert_eq!(StateSlotPool::recommended_capacity(4), 6);
        assert_eq!(StateSlotPool::recommended_capacity(5), 7);
        assert_eq!(StateSlotPool::recommended_capacity(8), 11);

        let mut pool = StateSlotPool::for_max_seqs(2).expect("pool"); // ceil(2.4)+1 = 4
        assert_eq!(pool.capacity(), 4);
        assert_eq!(pool.available(), 4);
        pool.assert_no_leaks().expect("clean at start");

        let mut held = Vec::new();
        for expected in 0..4u32 {
            let slot = pool.acquire().expect("acquire");
            assert_eq!(slot, expected);
            held.push(slot);
        }
        assert_eq!(pool.available(), 0);
        assert_eq!(pool.in_use(), 4);
        assert!(matches!(pool.acquire(), Err(EngError::MemoryPlan(_))));
        assert!(matches!(
            pool.assert_no_leaks(),
            Err(EngError::MemoryPlan(_))
        ));

        // Release one slot and verify recycle + double-release guard.
        pool.release(held[1]).expect("release slot 1");
        assert!(matches!(
            pool.release(held[1]),
            Err(EngError::BadRequest(_))
        ));
        let reused = pool.acquire().expect("reacquire");
        assert_eq!(reused, held[1]);

        for slot in held {
            pool.release(slot).expect("release");
        }
        pool.assert_no_leaks().expect("all released");
        assert_eq!(pool.available(), 4);
    }

    #[test]
    fn prefix_block_cache_cross_session_sharing_and_leave_tail() {
        let mut pool = PagedBlockPool::new(10).expect("pool"); // 9 usable blocks (1..=9)
        let mut cache = PrefixBlockCache::new(256, [0; 32]).expect("cache");
        assert_eq!(cache.cached_blocks(), 0);

        // Session A: 4 full blocks (1024 tokens, block_size = 256)
        let tokens_a: Vec<u32> = (0..1024).collect();
        let blocks_a = pool.allocate(4).expect("alloc a");
        cache
            .insert_prefix(&mut pool, &tokens_a, &blocks_a)
            .expect("insert a");
        assert_eq!(cache.cached_blocks(), 4);
        // Session A finishes and calls release_all. Blocks remain pinned by cache (refcount == 1).
        pool.release_all(&blocks_a).expect("release a");
        for &b in &blocks_a {
            assert_eq!(pool.refcount(b), Some(1));
        }

        // Session B: 1200-token prompt sharing the first 1024 tokens.
        let mut tokens_b: Vec<u32> = (0..1024).collect();
        tokens_b.extend(1024..1200);

        // match_prefix with leave_tail = 1 matches all 4 blocks (1024 tokens).
        let prefix_match = cache.match_prefix(&mut pool, &tokens_b, 1).expect("match");
        assert_eq!(prefix_match.matched_tokens, 1024);
        assert_eq!(prefix_match.shared_blocks, blocks_a);
        for &b in &blocks_a {
            assert_eq!(pool.refcount(b), Some(2)); // cache pin + session B pin
        }
        pool.release_all(&prefix_match.shared_blocks)
            .expect("release b");

        // leave_tail enforcement on exact multiple prompt: 1024 tokens with block_size 256, leave_tail 256
        // Usable len = 1024 - 256 = 768 -> matches 3 blocks (768 tokens), leaving 256 tail tokens.
        let exact_prompt: Vec<u32> = (0..1024).collect();
        let m2 = cache
            .match_prefix(&mut pool, &exact_prompt, 256)
            .expect("match exact");
        assert_eq!(m2.matched_tokens, 768);
        assert_eq!(m2.shared_blocks.len(), 3);
        pool.release_all(&m2.shared_blocks).expect("release m2");
    }

    #[test]
    fn prefix_block_cache_namespace_and_duplicate_block_guards() {
        let mut pool = PagedBlockPool::new(10).expect("pool");
        let mut cache = PrefixBlockCache::new(16, [1; 32]).expect("c1");
        assert_eq!(cache.block_size(), 16);
        assert_eq!(cache.namespace(), &[1; 32]);

        let tokens: Vec<u32> = (0..32).collect();
        let b1 = pool.allocate(2).expect("b1");

        // Wrong namespace is refused without mutating pool or cache.
        assert!(matches!(
            cache.insert_prefix_in(&mut pool, &[2; 32], &tokens, &b1),
            Err(EngError::BadRequest(_))
        ));
        assert_eq!(cache.cached_blocks(), 0);
        assert_eq!(pool.refcount(b1[0]), Some(1));

        cache
            .insert_prefix_in(&mut pool, &[1; 32], &tokens, &b1)
            .expect("ins1");
        assert!(matches!(
            cache.match_prefix_in(&mut pool, &[2; 32], &tokens, 1),
            Err(EngError::BadRequest(_))
        ));

        // Duplicate physical block registration at a distinct prefix node is refused atomically.
        let other_tokens: Vec<u32> = (100..132).collect();
        let b_other = pool.allocate(1).expect("b_other");
        assert!(matches!(
            cache.insert_prefix(&mut pool, &other_tokens, &[b_other[0], b1[0]]),
            Err(EngError::BadRequest(_))
        ));
        assert_eq!(cache.cached_blocks(), 2);
        assert_eq!(pool.refcount(b_other[0]), Some(1));

        pool.release_all(&b_other).expect("rel other");
        pool.release_all(&b1).expect("rel1");
    }

    #[test]
    fn prefix_block_cache_lru_cascading_eviction_and_live_pin_protection() {
        let mut pool = PagedBlockPool::new(6).expect("pool"); // 5 usable blocks (1..=5)
        let mut cache = PrefixBlockCache::new(16, [0; 32]).expect("cache");

        // Branch A (2 deep: parent + child, oldest)
        let branch_a: Vec<u32> = (0..32).collect();
        let blocks_a = pool.allocate(2).expect("alloc a");
        cache
            .insert_prefix(&mut pool, &branch_a, &blocks_a)
            .expect("ins a");
        pool.release_all(&blocks_a).expect("rel a");

        // Branch B (1 block, newer, kept pinned by a live session so refcount == 2)
        let branch_b: Vec<u32> = (32..48).collect();
        let blocks_b = pool.allocate(1).expect("alloc b");
        cache
            .insert_prefix(&mut pool, &branch_b, &blocks_b)
            .expect("ins b");
        assert_eq!(pool.refcount(blocks_b[0]), Some(2));

        // Currently 2 free blocks (5 usable - 2 idle cached - 1 live pinned = 2 available).
        assert_eq!(pool.available_blocks(), 2);
        // Only the child leaf of branch A is immediately evictable; once evicted, its parent becomes evictable.
        assert_eq!(cache.evictable_blocks(&pool), 1);

        // Request 4 blocks (where 2 * available >= 4): must cascade through both blocks of branch A,
        // while NEVER evicting live-pinned branch B!
        let allocated = cache
            .allocate_with_eviction(&mut pool, 4)
            .expect("alloc 4 via cascading eviction");
        assert_eq!(allocated.len(), 4);
        assert_eq!(cache.cached_blocks(), 1);
        assert_eq!(pool.refcount(blocks_b[0]), Some(2));

        // Requesting 1 more block fails cleanly because branch B is still pinned by a live session.
        assert!(matches!(
            cache.allocate_with_eviction(&mut pool, 1),
            Err(EngError::MemoryPlan(_))
        ));
        assert_eq!(cache.cached_blocks(), 1);

        pool.release_all(&blocks_b).expect("rel b");
        pool.release_all(&allocated).expect("release allocated");
    }

    #[test]
    fn state_slot_pool_cow_fork_isolation_multi_branch_cancel_and_stale_generation_rejection() {
        let mut pool = StateSlotPool::new(4).expect("pool");
        let root = pool.acquire_handle().expect("root");
        let root_slot = pool.physical_slot(root).unwrap();
        assert_eq!(root_slot, 0);
        assert_eq!(pool.slot_refcount(root_slot), Some(1));
        assert_eq!(pool.available(), 3);

        // Sole owner mutates in place with zero copy.
        assert_eq!(
            pool.prepare_write(root).unwrap(),
            StateWriteAction::InPlace { slot_id: 0 }
        );

        // Multi-branch agent fork (3 branches + root = 4 handles sharing physical slot 0 in O(1)!).
        let b1 = pool.fork_handle(root).expect("fork b1");
        let b2 = pool.fork_handle(root).expect("fork b2");
        let b3 = pool.fork_handle(root).expect("fork b3");
        assert_eq!(pool.available(), 3, "O(1) zero-copy fork allocates 0 slots");
        assert_eq!(pool.slot_refcount(0), Some(4));
        for h in [b1, b2, b3] {
            assert_eq!(pool.physical_slot(h).unwrap(), 0);
        }

        // Branch b1 mutates first -> allocates private slot 1 via CopyOnWrite; subsequent step is InPlace!
        assert_eq!(
            pool.prepare_write(b1).unwrap(),
            StateWriteAction::CopyOnWrite {
                src_slot: 0,
                dst_slot: 1,
            }
        );
        assert_eq!(pool.slot_refcount(0), Some(3));
        assert_eq!(pool.slot_refcount(1), Some(1));
        assert_eq!(
            pool.prepare_write(b1).unwrap(),
            StateWriteAction::InPlace { slot_id: 1 }
        );

        // Branch b2 cancels BEFORE mutating -> drops its alias to slot 0 without touching slot 0 or b1!
        let rem0 = pool.release_handle(b2).expect("cancel unmutated b2");
        assert_eq!(rem0, 2);
        assert_eq!(pool.available(), 2);

        // Stale copy of released b2 is rejected even after another handle recycles its handle_id!
        assert!(matches!(
            pool.physical_slot(b2),
            Err(EngError::BadRequest(_))
        ));
        assert!(matches!(
            pool.prepare_write(b2),
            Err(EngError::BadRequest(_))
        ));
        let b4 = pool
            .fork_handle(root)
            .expect("reuses b2 handle_id with bumped generation");
        assert_eq!(b4.handle_id, b2.handle_id);
        assert_ne!(b4.generation, b2.generation);
        assert!(matches!(pool.fork_handle(b2), Err(EngError::BadRequest(_))));
        assert!(matches!(
            pool.release_handle(b2),
            Err(EngError::BadRequest(_))
        ));

        // Branch b1 cancels AFTER mutating -> frees private slot 1 immediately!
        assert_eq!(pool.release_handle(b1).expect("cancel diverged b1"), 0);
        assert_eq!(pool.slot_refcount(1), Some(0));
        assert_eq!(pool.available(), 3);

        // Release b3 and b4 -> root becomes sole owner of slot 0 again (`InPlace`)!
        assert_eq!(pool.release_handle(b3).unwrap(), 2);
        assert_eq!(pool.release_handle(b4).unwrap(), 1);
        assert_eq!(
            pool.prepare_write(root).unwrap(),
            StateWriteAction::InPlace { slot_id: 0 }
        );
        assert_eq!(pool.release_handle(root).unwrap(), 0);
        pool.assert_no_leaks().expect("zero leaks");
    }

    #[test]
    fn state_slot_pool_speculative_commit_vs_rollback_and_marconi_checkpoint_eviction() {
        use crate::family::kv_disk::cost::RestoreCostEstimate;

        let mut pool = StateSlotPool::new(3).expect("pool");
        let main_h = pool.acquire_handle().expect("main");
        assert_eq!(pool.physical_slot(main_h).unwrap(), 0);

        // 1. Pin immutable checkpoint before speculative draft round.
        let ckpt = pool
            .pin_checkpoint(
                main_h,
                RecurrentCheckpointCost::from_flops(1.0e12, 65_863_680),
                true,
            )
            .expect("pin checkpoint");
        // Direct mutation of an immutable checkpoint is refused.
        assert!(matches!(
            pool.prepare_write(ckpt),
            Err(EngError::BadRequest(_))
        ));

        // 2. Speculative draft mutates `main_h` -> CoW allocates slot 1 while `ckpt` holds slot 0.
        assert_eq!(
            pool.prepare_write(main_h).unwrap(),
            StateWriteAction::CopyOnWrite {
                src_slot: 0,
                dst_slot: 1,
            }
        );
        assert_eq!(pool.available(), 1);

        // Speculation rejected -> transactional O(1) rollback frees dirty slot 1 and re-aliases slot 0!
        let rolled_slot = pool.rollback_to(main_h, ckpt).expect("rollback");
        assert_eq!(rolled_slot, 0);
        assert_eq!(pool.physical_slot(main_h).unwrap(), 0);
        assert_eq!(pool.slot_refcount(1), Some(0));
        assert_eq!(pool.slot_refcount(0), Some(2));
        assert_eq!(pool.available(), 2);

        // 3. Second speculative round accepted -> CoW to private slot, then `commit_branch` releases ckpt!
        let diverged = match pool.prepare_write(main_h).unwrap() {
            StateWriteAction::CopyOnWrite {
                src_slot: 0,
                dst_slot,
            } => dst_slot,
            other => panic!("expected CoW, got {other:?}"),
        };
        let committed_slot = pool.commit_branch(main_h, ckpt).expect("commit branch");
        assert_eq!(committed_slot, diverged);
        assert_eq!(pool.slot_refcount(0), Some(0), "pre-speculation slot freed");
        assert_eq!(pool.slot_refcount(diverged), Some(1));
        assert!(matches!(
            pool.physical_slot(ckpt),
            Err(EngError::BadRequest(_))
        ));

        // 4. Marconi utility-density (`FLOPs_saved / recurrent_bytes`) + RestoreCostEstimate eviction:
        //    Create two unpinned sole-owner checkpoints occupying the remaining 2 slots:
        //    - `low_util` (short prefix: 20 ms net saved)
        //    - `high_util` (deep prefix: 400 ms net saved)
        let s_low = pool.acquire_handle().expect("s_low");
        let low_cost = RecurrentCheckpointCost::from_restore_estimate(
            RestoreCostEstimate {
                restore_ms: 15.0,
                delta_prefill_ms: 10.0,
                cold_prefill_ms: 45.0,
            },
            1.0e9,
            65_863_680,
        );
        let ckpt_low = pool
            .pin_checkpoint(s_low, low_cost, false)
            .expect("ckpt_low");
        pool.release_handle(s_low).expect("drop s_low writer");

        let s_high = pool.acquire_handle().expect("s_high");
        let high_cost = RecurrentCheckpointCost::from_restore_estimate(
            RestoreCostEstimate {
                restore_ms: 20.0,
                delta_prefill_ms: 10.0,
                cold_prefill_ms: 430.0,
            },
            1.0e9,
            65_863_680,
        );
        let ckpt_high = pool
            .pin_checkpoint(s_high, high_cost, false)
            .expect("ckpt_high");
        pool.release_handle(s_high).expect("drop s_high writer");

        assert_eq!(pool.available(), 0, "all 3 physical slots occupied");
        assert!(low_cost.utility_per_byte() < high_cost.utility_per_byte());

        // Acquiring a new handle under slot exhaustion automatically evicts `ckpt_low` first,
        // preserving higher-utility `ckpt_high`!
        let fresh = pool.acquire_handle().expect("evicts ckpt_low");
        assert!(
            matches!(pool.physical_slot(ckpt_low), Err(EngError::BadRequest(_))),
            "lowest utility-per-byte checkpoint must be evicted first"
        );
        assert!(
            pool.physical_slot(ckpt_high).is_ok(),
            "higher utility-per-byte checkpoint must survive"
        );

        // Pin `ckpt_high` -> now slot exhaustion refuses cleanly instead of evicting pinned checkpoint!
        pool.set_checkpoint_pinned(ckpt_high, true).unwrap();
        assert!(matches!(
            pool.acquire_handle(),
            Err(EngError::MemoryPlan(_))
        ));

        pool.release_handle(fresh).unwrap();
        pool.release_handle(ckpt_high).unwrap();
        pool.release_handle(main_h).unwrap();
        pool.assert_no_leaks().expect("zero leaks");
    }

    #[test]
    fn paged_pool_elastic_grow_shrink_and_cow_tail_evacuation() {
        let mut pool = PagedBlockPool::new(5).expect("initial 5 slots (1..=4)");
        let mut cache = PrefixBlockCache::new(16, [0x42; 32]).expect("cache");

        // Grow capacity 5 -> 9; low free indices must still allocate before newly grown 5..=8.
        assert_eq!(pool.grow_capacity(9).expect("grow"), 4);
        assert_eq!(pool.total_blocks(), 9);
        assert_eq!(pool.usable_blocks(), 8);
        let first_four = pool.allocate(4).expect("alloc low 1..=4");
        assert_eq!(first_four, vec![1, 2, 3, 4]);
        let high_four = pool.allocate(4).expect("alloc high 5..=8");
        assert_eq!(high_four, vec![5, 6, 7, 8]);

        // Publish high blocks 5, 6 as a cached prefix, share block 5 with a second reader,
        // and leave block 6 idle (refcount == 1) in cache. Release low blocks 2, 3 to create
        // free low slots for evacuation.
        let tok_hi: Vec<u32> = (0..32).collect();
        cache
            .insert_prefix(&mut pool, &tok_hi, &high_four[..2])
            .expect("insert hi prefix");
        assert!(cache.contains_physical_block(5));
        assert!(cache.contains_physical_block(6));
        // Release session pin on 6 (leaving cache-only refcount 1), keep pin on 5 (refcount 2),
        // release 7, 8 completely, and release low blocks 2, 3.
        pool.release_all(&[6, 7, 8, 2, 3]).expect("release");
        assert_eq!(pool.refcount(5), Some(2));
        assert_eq!(pool.refcount(6), Some(1));

        // Evict idle cached leaves strictly >= 5 (evicts block 6 without touching block 5).
        assert_eq!(cache.evict_lru_above(&mut pool, 5).expect("evict above"), 1);
        assert!(!cache.contains_physical_block(6));
        assert_eq!(pool.refcount(6), Some(0));
        assert!(cache.contains_physical_block(5));
        assert_eq!(pool.live_blocks_above(5), vec![5]);
        assert!(!pool.can_shrink_to(5));

        // Active DeferredUnpin fence blocks remap_live_block and shrink_capacity.
        let fork = pool.fork_sequence(&[5], 10, 16).expect("fork partial tail");
        let dst_temp = fork.child_blocks[0];
        let tok = fork.deferred_unpin.expect("pending fence");
        assert!(pool.has_pending_unpin_for(5));
        let low = pool.allocate_below(1, 5).expect("alloc below 5");
        assert!(low[0] < 5);
        assert!(
            pool.remap_live_block(5, low[0]).is_err(),
            "remap must refuse block pinned by pending DeferredUnpin fence"
        );
        pool.complete_deferred_unpin(tok).expect("complete fence");
        pool.release(dst_temp).expect("release fork child");
        assert!(!pool.has_pending_unpin_for(5));

        // Evacuate live shared block 5 -> low[0]: preserves refcount 2 AND prefix cache trie!
        assert!(cache.remap_physical_block(5, low[0]).expect("remap cache"));
        pool.remap_live_block(5, low[0]).expect("remap live");
        assert_eq!(pool.refcount(low[0]), Some(2));
        assert_eq!(pool.refcount(5), Some(0));
        assert!(!cache.contains_physical_block(5));
        assert!(cache.contains_physical_block(low[0]));

        // Prefix match now resolves the evacuated low physical block!
        let m = cache
            .match_prefix(&mut pool, &(0..20).collect::<Vec<u32>>(), 1)
            .expect("match evacuated");
        assert_eq!(m.shared_blocks, vec![low[0]]);
        assert_eq!(pool.refcount(low[0]), Some(3));
        pool.release(low[0]).expect("release match pin");

        // Now shrink 9 -> 5 succeeds cleanly and removes high slots 5..=8.
        assert!(pool.can_shrink_to(5));
        assert_eq!(pool.shrink_capacity(5).expect("shrink"), 4);
        assert_eq!(pool.total_blocks(), 5);
        assert_eq!(pool.usable_blocks(), 4);
        assert_eq!(pool.refcount(5), None);
        assert_eq!(pool.refcount(low[0]), Some(2));
    }

    #[test]
    fn prefix_block_cache_long_context_256k_eviction_remap_and_slot_reuse() {
        // 256K context (2,048 blocks of 128 tokens) plus second branch to exercise cascading
        // O(log N) LRU eviction, O(1) physical remap, arena slot recycling, and strict LRU order.
        let block_size = 128usize;
        let depth = 2048usize;
        let mut pool = PagedBlockPool::new(depth + 65).expect("pool");
        let mut cache = PrefixBlockCache::new(block_size, [0x77; 32]).expect("cache");

        let tokens_a: Vec<u32> = (0..(depth * block_size) as u32).collect();
        let blocks_a = pool.allocate(depth).expect("alloc 256k");
        let inserted = cache
            .insert_prefix(&mut pool, &tokens_a, &blocks_a)
            .expect("insert 256k");
        assert_eq!(inserted, depth);
        assert_eq!(cache.cached_blocks(), depth);

        // Re-inserting an identical prefix must be a zero-growth no-op.
        let inserted_again = cache
            .insert_prefix(&mut pool, &tokens_a, &blocks_a)
            .expect("re-insert 256k");
        assert_eq!(inserted_again, 0);
        assert_eq!(cache.cached_blocks(), depth);

        // Match full 256K prefix (leave_tail = 1 -> 2,047 full blocks matched).
        let m = cache
            .match_prefix(&mut pool, &tokens_a, 1)
            .expect("match 256k");
        assert_eq!(m.shared_blocks.len(), depth - 1);
        assert_eq!(m.matched_tokens, (depth - 1) * block_size);
        pool.release_all(&m.shared_blocks)
            .expect("release match pins");

        // Remap the deepest leaf block in O(1) and verify subsequent match resolves the new id.
        let old_leaf = *blocks_a.last().unwrap();
        let spare = pool.allocate(1).expect("spare")[0];
        assert!(
            cache
                .remap_physical_block(old_leaf, spare)
                .expect("remap leaf")
        );
        pool.remap_live_block(old_leaf, spare)
            .expect("remap live leaf");
        assert!(!cache.contains_physical_block(old_leaf));
        assert!(cache.contains_physical_block(spare));
        let mut blocks_a_live = blocks_a;
        *blocks_a_live.last_mut().unwrap() = spare;
        let mut prompt_plus_one = tokens_a.clone();
        prompt_plus_one.push(u32::MAX);
        let m_remapped = cache
            .match_prefix(&mut pool, &prompt_plus_one, 1)
            .expect("match remapped leaf");
        assert_eq!(m_remapped.shared_blocks.last(), Some(&spare));
        pool.release_all(&m_remapped.shared_blocks)
            .expect("release remapped");

        // Drop session pins so all 2,048 cached blocks become idle (refcount == 1).
        pool.release_all(&blocks_a_live)
            .expect("release session pins");
        assert_eq!(cache.evictable_blocks(&pool), 1);

        // Cascading eviction of 1,024 blocks from the 2,048-deep chain must complete in O(N log N)
        // and leave the upper 1,024 prefix blocks intact.
        let avail_before = pool.available_blocks();
        let evicted = cache
            .evict_lru(&mut pool, avail_before + 1024)
            .expect("evict 1024");
        assert_eq!(evicted, 1024);
        assert_eq!(cache.cached_blocks(), depth - 1024);
        assert_eq!(cache.evictable_blocks(&pool), 1);

        // Re-insert a new 64-block branch to verify arena free-slot recycling preserves exact counts.
        let tokens_b: Vec<u32> = (0..(64 * block_size) as u32)
            .map(|x| x.wrapping_add(10_000_000))
            .collect();
        let blocks_b = pool.allocate(64).expect("alloc branch b");
        assert_eq!(
            cache
                .insert_prefix(&mut pool, &tokens_b, &blocks_b)
                .expect("insert branch b"),
            64
        );
        assert_eq!(cache.cached_blocks(), depth - 1024 + 64);
        pool.release_all(&blocks_b).expect("release b");
        assert_eq!(cache.evictable_blocks(&pool), 2);
    }

    #[test]
    fn paged_pool_release_all_non_null_and_fork_sequence_tiered() {
        let mut pool = PagedBlockPool::new(8).expect("pool");
        let b = pool.allocate(3).expect("alloc 3 blocks");
        // Logical sequence: [hot b[0], cold NULL_BLOCK, hot b[1], hot partial tail b[2]] (3*16 + 7 = 55 tok)
        let parent = vec![b[0], NULL_BLOCK, b[1], b[2]];
        let fork = pool
            .fork_sequence_tiered(&parent, 55, 16)
            .expect("tiered fork with cold full block and hot partial tail");
        assert_eq!(fork.shared_full_blocks, 2);
        assert_eq!(fork.child_blocks.len(), 4);
        assert_eq!(fork.child_blocks[0], b[0]);
        assert_eq!(fork.child_blocks[1], NULL_BLOCK);
        assert_eq!(fork.child_blocks[2], b[1]);
        assert_ne!(fork.child_blocks[3], b[2]);
        assert_ne!(fork.child_blocks[3], NULL_BLOCK);
        assert_eq!(pool.refcount(b[0]), Some(2));
        assert_eq!(pool.refcount(b[1]), Some(2));
        // Parent tail block b[2] has refcount 2 (parent + DeferredUnpin fence).
        assert_eq!(pool.refcount(b[2]), Some(2));
        assert_eq!(pool.refcount(fork.child_blocks[3]), Some(1));

        let tok = fork.deferred_unpin.expect("tail deferred unpin");
        // Releasing parent while fence is active keeps b[2] pinned until fence completes.
        pool.release_all_non_null(&parent).expect("release parent");
        assert_eq!(pool.refcount(b[2]), Some(1));
        assert_eq!(pool.complete_deferred_unpin(tok).expect("unpin"), 1);
        assert_eq!(pool.refcount(b[2]), Some(0));

        // Cold partial tail must fail closed without mutating pool.
        let cold_tail = vec![fork.child_blocks[0], NULL_BLOCK];
        let err = pool.fork_sequence_tiered(&cold_tail, 20, 16).unwrap_err();
        assert!(matches!(err, EngError::BadRequest(_)), "got {err:?}");

        pool.release_all_non_null(&fork.child_blocks)
            .expect("release child");
        assert_eq!(pool.in_use_blocks(), 0);
        assert_eq!(pool.available_blocks(), pool.usable_blocks());
        assert_eq!(pool.pending_unpins(), 0);
    }

    #[test]
    fn prefix_block_cache_prune_phys_subtree_maintains_arena_and_leaf_lru() {
        let mut pool = PagedBlockPool::new(10).expect("pool");
        let mut cache = PrefixBlockCache::new(16, [0x99; 32]).expect("cache");
        let blocks = pool.allocate(4).expect("alloc 4");
        let tokens: Vec<u32> = (0..64).collect();
        assert_eq!(
            cache
                .insert_prefix(&mut pool, &tokens, &blocks)
                .expect("insert"),
            4
        );
        // Drop session pins on blocks[0], blocks[1], blocks[3]; keep live pin on blocks[2].
        pool.release_all(&[blocks[0], blocks[1], blocks[3]])
            .expect("release");
        assert_eq!(cache.cached_blocks(), 4);
        assert_eq!(cache.evictable_blocks(&pool), 1);

        // Pruning subtree rooted at blocks[1] removes blocks[1..=3], frees idle blocks[1] and
        // blocks[3], leaves live-pinned blocks[2] at refcount 1, and promotes parent blocks[0]
        // into leaf_lru so blocks[0] is now evictable.
        let mut freed = cache
            .prune_phys_subtree(&mut pool, blocks[1])
            .expect("prune subtree");
        freed.sort_unstable();
        let mut expected_freed = vec![blocks[1], blocks[3]];
        expected_freed.sort_unstable();
        assert_eq!(freed, expected_freed);
        assert_eq!(cache.cached_blocks(), 1);
        assert!(cache.contains_physical_block(blocks[0]));
        assert!(!cache.contains_physical_block(blocks[1]));
        assert!(!cache.contains_physical_block(blocks[2]));
        assert!(!cache.contains_physical_block(blocks[3]));
        assert_eq!(pool.refcount(blocks[2]), Some(1));
        assert_eq!(cache.evictable_blocks(&pool), 1);
        assert_eq!(cache.free_slots.len(), 3);

        // Re-inserting 2 new blocks recycles arena free_slots cleanly without growing `nodes`.
        let nodes_before = cache.nodes.len();
        let fresh = pool.allocate(2).expect("alloc 2");
        let fresh_tokens: Vec<u32> = (1000..1032).collect();
        assert_eq!(
            cache
                .insert_prefix(&mut pool, &fresh_tokens, &fresh)
                .expect("reinsert"),
            2
        );
        assert_eq!(cache.nodes.len(), nodes_before);
        assert_eq!(cache.free_slots.len(), 1);
        assert_eq!(cache.cached_blocks(), 3);

        // Cleanup remaining pins.
        pool.release_all(&[blocks[2], fresh[0], fresh[1]])
            .expect("release remaining");
        let _ = cache
            .prune_phys_subtree(&mut pool, blocks[0])
            .expect("prune root 0");
        let _ = cache
            .prune_phys_subtree(&mut pool, fresh[0])
            .expect("prune root fresh");
        assert_eq!(cache.cached_blocks(), 0);
        assert_eq!(cache.evictable_blocks(&pool), 0);
        assert_eq!(pool.in_use_blocks(), 0);
    }

    #[test]
    fn shared_owner_pin_verification_dedups_and_withholds_unknown_pins() {
        let mut pool = PagedBlockPool::new(10).expect("pool");
        let blocks = pool.allocate(3).expect("owner blocks");
        let (shared, active_only, dormant_only) = (blocks[0], blocks[1], blocks[2]);
        // One physical block is shared by the active and dormant handles (two pins).
        pool.pin(shared).expect("dormant shares active block");
        let active = vec![shared, active_only];
        let dormant = vec![shared, dormant_only];
        let mut scratch = Vec::new();
        let verified = pool
            .verify_shared_owner_pins(&active, &dormant, &[], &[], &mut scratch)
            .expect("every pin classified");
        assert_eq!(verified.active_owner_blocks, 2);
        assert_eq!(verified.dormant_owner_blocks, 2);
        assert_eq!(verified.active_dormant_shared_blocks, 1);
        assert_eq!(verified.transient_owner_blocks, 0);
        assert_eq!(verified.pending_unpin_blocks, 0);
        assert_eq!(verified.cache_only_blocks, 0);
        assert_eq!(verified.live_blocks, 3, "shared block is counted once");
        assert_eq!(scratch.len(), 10);

        // A cache-only pin is classified as retained cache, not live.
        let cached = pool.allocate(1).expect("cached block")[0];
        let cached_pins = [cached];
        let with_cache = pool
            .verify_shared_owner_pins(&active, &dormant, &[], &cached_pins, &mut scratch)
            .expect("cache pin classified");
        assert_eq!(with_cache.cache_only_blocks, 1);
        assert_eq!(with_cache.live_blocks, 3);
        // Omitting the cache pin leaves an unknown pin and withholds every figure.
        assert!(
            pool.verify_shared_owner_pins(&active, &dormant, &[], &[], &mut scratch)
                .is_none()
        );

        // A transient staging pin is a known live owner.
        pool.release(cached).expect("release cached");
        let transient_block = pool.allocate(1).expect("transient block")[0];
        let transient_pins = [transient_block];
        let with_transient = pool
            .verify_shared_owner_pins(&active, &dormant, &transient_pins, &[], &mut scratch)
            .expect("transient pin classified");
        assert_eq!(with_transient.transient_owner_blocks, 1);
        assert_eq!(with_transient.live_blocks, 4);

        // A block id outside the pool is refused rather than misclassified.
        assert!(
            pool.verify_shared_owner_pins(&[999], &dormant, &transient_pins, &[], &mut scratch)
                .is_none()
        );
        // An extra handle pin that no owner claims withholds verification.
        pool.pin(active_only).expect("unknown extra pin");
        assert!(
            pool.verify_shared_owner_pins(&active, &dormant, &transient_pins, &[], &mut scratch)
                .is_none()
        );
    }

    #[test]
    fn shared_owner_pin_verification_accounts_deferred_unpin_fence() {
        let mut pool = PagedBlockPool::new(6).expect("pool");
        let parent = pool.allocate(2).expect("parent blocks");
        let fork = pool
            .fork_sequence(&parent, 21, 16)
            .expect("partial tail fork");
        let mut active = parent.clone();
        active.extend_from_slice(&fork.child_blocks);
        let mut scratch = Vec::new();
        let verified = pool
            .verify_shared_owner_pins(&active, &[], &[], &[], &mut scratch)
            .expect("fence is a known owner");
        assert_eq!(verified.pending_unpin_blocks, 1);
        assert_eq!(verified.active_owner_blocks, 3);
        assert_eq!(verified.live_blocks, 3);

        // Releasing the parent leaves only the fence pin on its partial tail; the fence keeps
        // that block live until the copy-done unpin completes.
        pool.release_all(&parent).expect("release parent");
        let after_parent = pool
            .verify_shared_owner_pins(&fork.child_blocks, &[], &[], &[], &mut scratch)
            .expect("fence pin remains classified");
        assert_eq!(after_parent.pending_unpin_blocks, 1);
        assert_eq!(after_parent.live_blocks, 3);

        pool.complete_deferred_unpin(fork.deferred_unpin.expect("fence"))
            .expect("complete fence");
        let after_fence = pool
            .verify_shared_owner_pins(&fork.child_blocks, &[], &[], &[], &mut scratch)
            .expect("fence released");
        assert_eq!(after_fence.pending_unpin_blocks, 0);
        assert_eq!(after_fence.live_blocks, 2);
    }

    #[test]
    fn prefix_cache_reclaimable_blocks_counts_idle_chains_and_excludes_pinned_ancestors() {
        let mut pool = PagedBlockPool::new(16).expect("pool");
        let ns = [0x42u8; 32];
        let mut cache = PrefixBlockCache::new(16, ns).expect("cache");

        // Chain A: b0 -> b1 -> b2 (all 3 blocks) and branch B off b0: b0 -> b3 -> b4.
        let chain_a = pool.allocate(3).expect("alloc chain A");
        let toks_a: Vec<u32> = (0..48).collect();
        assert_eq!(
            cache.insert_prefix(&mut pool, &toks_a, &chain_a).unwrap(),
            3
        );

        let branch_b = pool.allocate(2).expect("alloc branch B");
        let mut toks_b: Vec<u32> = (0..16).collect();
        toks_b.extend(200..232);
        let b_blocks = vec![chain_a[0], branch_b[0], branch_b[1]];
        assert_eq!(
            cache.insert_prefix(&mut pool, &toks_b, &b_blocks).unwrap(),
            2
        );

        // Release caller pins on all 5 blocks so cache is sole owner (refcount == 1 for all 5).
        pool.release_all(&chain_a).unwrap();
        pool.release_all(&branch_b).unwrap();
        // Only 2 leaves (b2, b4) are immediately evictable, but all 5 blocks peel cleanly.
        assert_eq!(cache.evictable_blocks(&pool), 2);
        assert_eq!(cache.reclaimable_blocks(&pool), 5);

        // Pin descendant b4 (refcount == 2): b4, its parent b3, and root b0 are NOT reclaimable,
        // while idle sibling branch b1 -> b2 (2 blocks) IS reclaimable.
        pool.pin(branch_b[1]).unwrap();
        assert_eq!(cache.evictable_blocks(&pool), 1);
        assert_eq!(cache.reclaimable_blocks(&pool), 2);

        // Pin b1 directly: only leaf b2 (1 block) remains reclaimable.
        pool.pin(chain_a[1]).unwrap();
        assert_eq!(cache.reclaimable_blocks(&pool), 1);

        // Release both extra pins and verify evict_lru reclaims the exact count reported.
        pool.release(chain_a[1]).unwrap();
        pool.release(branch_b[1]).unwrap();
        assert_eq!(cache.reclaimable_blocks(&pool), 5);
        let usable = pool.usable_blocks();
        let evicted = cache.evict_lru(&mut pool, usable).unwrap();
        assert_eq!(evicted, 5);
        assert_eq!(cache.reclaimable_blocks(&pool), 0);
        assert_eq!(pool.in_use_blocks(), 0);
    }
}
