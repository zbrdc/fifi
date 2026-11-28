//! Shared host-side paged KV block pool with reference counting, copy-on-write
//! sequence forking, deferred unpin fences, and a separate non-pageable
//! per-sequence state-slot allocator.

use std::collections::{BTreeMap, HashMap};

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

/// Node in the content-addressed prefix trie (`PrefixBlockCache`).
#[derive(Debug, Clone)]
struct TrieNode {
    physical_block: u32,
    children: BTreeMap<Vec<u32>, TrieNode>,
    last_access_tick: u64,
}

/// Content-addressed in-VRAM prefix block cache coordinated with [`PagedBlockPool`].
pub struct PrefixBlockCache {
    block_size: usize,
    namespace: [u8; 32],
    root: BTreeMap<Vec<u32>, TrieNode>,
    cached_set: HashMap<u32, usize>,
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
            root: BTreeMap::new(),
            cached_set: HashMap::new(),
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
        self.cached_set.len()
    }

    /// Number of cached nodes whose physical block has `refcount == 1` (owned solely by cache)
    /// and which have no children, making them immediately evictable idle leaf nodes.
    pub fn evictable_blocks(&self, pool: &PagedBlockPool) -> usize {
        fn count_evictable(nodes: &BTreeMap<Vec<u32>, TrieNode>, pool: &PagedBlockPool) -> usize {
            let mut c = 0;
            for node in nodes.values() {
                if node.children.is_empty() {
                    if pool.refcount(node.physical_block) == Some(1) {
                        c += 1;
                    }
                } else {
                    c += count_evictable(&node.children, pool);
                }
            }
            c
        }
        count_evictable(&self.root, pool)
    }

    fn verify_namespace(&self, namespace: &[u8; 32]) -> Result<(), EngError> {
        if self.namespace != *namespace {
            return Err(EngError::BadRequest(
                "PrefixBlockCache namespace mismatch".to_string(),
            ));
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

        // Pass 1: read-only walk + refcount headroom pre-validation.
        let mut shared_blocks = Vec::new();
        let mut required_pins: HashMap<u32, u32> = HashMap::new();
        let mut curr_read = &self.root;
        for block_idx in 0..max_full_blocks {
            let start = block_idx * self.block_size;
            let end = start + self.block_size;
            let Some(node) = curr_read.get(&prompt[start..end]) else {
                break;
            };
            let phys = node.physical_block;
            pool.validate_live_block(phys)?;
            let entry = required_pins.entry(phys).or_insert(0);
            *entry = entry.saturating_add(1);
            if pool.refcounts[phys as usize].checked_add(*entry).is_none() {
                return Err(EngError::MemoryPlan(format!(
                    "block {phys} reference count would overflow on match_prefix"
                )));
            }
            shared_blocks.push(phys);
            curr_read = &node.children;
        }

        if shared_blocks.is_empty() {
            return Ok(PrefixMatch {
                shared_blocks,
                matched_tokens: 0,
            });
        }

        // Pass 2: commit pins and LRU ticks (infallible after pre-validation).
        let tick = self.next_tick;
        self.next_tick = self.next_tick.saturating_add(1);
        let mut curr_mut = &mut self.root;
        for (block_idx, &phys) in shared_blocks.iter().enumerate() {
            let start = block_idx * self.block_size;
            let end = start + self.block_size;
            let node = curr_mut
                .get_mut(&prompt[start..end])
                .expect("matched node verified in pass 1");
            let _ = pool.pin(phys)?;
            node.last_access_tick = tick;
            curr_mut = &mut node.children;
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

        // Pass 1: validate every candidate block, determine which suffix of blocks will be
        // newly inserted into the trie, and reject duplicate physical blocks across distinct
        // cached trie nodes before mutating `self` or `pool`.
        let mut curr_read: Option<&BTreeMap<Vec<u32>, TrieNode>> = Some(&self.root);
        let mut new_pins: HashMap<u32, usize> = HashMap::new();
        for (b, &phys_block) in blocks.iter().take(full_blocks).enumerate() {
            pool.validate_live_block(phys_block)?;
            let start = b * self.block_size;
            let end = start + self.block_size;
            let existing = curr_read.and_then(|m| m.get(&tokens[start..end]));
            if let Some(node) = existing {
                curr_read = Some(&node.children);
            } else {
                curr_read = None;
                if self.cached_set.contains_key(&phys_block) || new_pins.contains_key(&phys_block) {
                    return Err(EngError::BadRequest(format!(
                        "physical block {phys_block} is already registered at another prefix node"
                    )));
                }
                if pool.refcounts[phys_block as usize].checked_add(1).is_none() {
                    return Err(EngError::MemoryPlan(format!(
                        "block {phys_block} reference count would overflow on insert_prefix"
                    )));
                }
                new_pins.insert(phys_block, b);
            }
        }

        // Pass 2: apply mutations atomically.
        let tick = self.next_tick;
        self.next_tick = self.next_tick.saturating_add(1);
        let mut newly_cached = 0;
        let mut curr_nodes = &mut self.root;
        for (b, &phys_block) in blocks.iter().take(full_blocks).enumerate() {
            let start = b * self.block_size;
            let end = start + self.block_size;
            let chunk = tokens[start..end].to_vec();
            let is_new = !curr_nodes.contains_key(&chunk);
            if is_new {
                let _ = pool.pin(phys_block)?;
                self.cached_set.insert(phys_block, 1);
                newly_cached += 1;
            }
            let node = curr_nodes.entry(chunk).or_insert_with(|| TrieNode {
                physical_block: phys_block,
                children: BTreeMap::new(),
                last_access_tick: tick,
            });
            node.last_access_tick = tick;
            curr_nodes = &mut node.children;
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
            let Some((path, phys_block)) = Self::find_oldest_evictable_leaf(&self.root, pool)
            else {
                break;
            };

            Self::remove_node_path(&mut self.root, &path);
            self.cached_set.remove(&phys_block);
            pool.release(phys_block)?;
            evicted_count += 1;
        }

        Ok(evicted_count)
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

    fn find_oldest_evictable_leaf(
        nodes: &BTreeMap<Vec<u32>, TrieNode>,
        pool: &PagedBlockPool,
    ) -> Option<(Vec<Vec<u32>>, u32)> {
        let mut oldest_tick: Option<u64> = None;
        let mut best_path: Option<(Vec<Vec<u32>>, u32)> = None;

        fn walk(
            nodes: &BTreeMap<Vec<u32>, TrieNode>,
            pool: &PagedBlockPool,
            prefix: &mut Vec<Vec<u32>>,
            oldest_tick: &mut Option<u64>,
            best_path: &mut Option<(Vec<Vec<u32>>, u32)>,
        ) {
            for (chunk, node) in nodes {
                prefix.push(chunk.clone());
                if node.children.is_empty() {
                    if pool.refcount(node.physical_block) == Some(1)
                        && oldest_tick.is_none_or(|t| node.last_access_tick < t)
                    {
                        *oldest_tick = Some(node.last_access_tick);
                        *best_path = Some((prefix.clone(), node.physical_block));
                    }
                } else {
                    walk(&node.children, pool, prefix, oldest_tick, best_path);
                }
                prefix.pop();
            }
        }

        let mut prefix = Vec::new();
        walk(nodes, pool, &mut prefix, &mut oldest_tick, &mut best_path);
        best_path
    }

    fn remove_node_path(nodes: &mut BTreeMap<Vec<u32>, TrieNode>, path: &[Vec<u32>]) {
        if path.is_empty() {
            return;
        }
        if path.len() == 1 {
            nodes.remove(&path[0]);
        } else if let Some(child) = nodes.get_mut(&path[0]) {
            Self::remove_node_path(&mut child.children, &path[1..]);
        }
    }
}

/// Linear fence token returned by [`PagedBlockPool::fork_sequence`] when a
/// partial tail block must be copied asynchronously before its parent block
/// may be recycled.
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
    /// Present only when `parent_len % block_size != 0`.
    pub tail_copy: Option<TailCopy>,
    /// Fence token pinning the parent's partial tail block until the async
    /// copy-done event completes and [`PagedBlockPool::complete_deferred_unpin`] runs.
    pub deferred_unpin: Option<DeferredUnpin>,
}

/// Reference-counted physical KV block allocator.
///
/// Block `0` ([`NULL_BLOCK`]) is permanently reserved and never appears in the
/// free list. Usable block indices span `1..total_blocks`.
pub struct PagedBlockPool {
    total_blocks: usize,
    refcounts: Vec<u32>,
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

    /// Current reference count of `block`, or `None` if out of range.
    pub fn refcount(&self, block: u32) -> Option<u32> {
        self.refcounts.get(block as usize).copied()
    }

    /// Number of uncompleted deferred-unpin fences currently holding parent blocks.
    pub fn pending_unpins(&self) -> usize {
        self.pending_unpins.len()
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

    /// Decrements the reference count of a live non-null block, returning it to
    /// the free list only when its reference count reaches `0`.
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

    /// Releases every block in `blocks`. Validates all entries before mutating so
    /// an invalid block id cannot leave the pool partially updated.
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

    /// Copy-on-write forks a parent sequence of `parent_len` tokens across `parent_blocks`.
    ///
    /// - Pins every full block (`parent_len / block_size`) of the parent for shared read access.
    /// - Allocates a fresh tail block **only** when `parent_len % block_size != 0`.
    /// - Registers a [`DeferredUnpin`] token pinning the parent's partial tail block so it
    ///   cannot be recycled before the caller's async copy-done fence completes.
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
            let _ = self.release(block)?;
        }
        Ok(count)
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

/// Non-pageable per-sequence state slot allocator (for recurrent or convolutional
/// layer states that must remain contiguous per live sequence).
pub struct StateSlotPool {
    capacity: usize,
    in_use: Vec<bool>,
    free: Vec<u32>,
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
            in_use: vec![false; capacity],
            free,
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

    /// Acquires one free state slot or returns `MemoryPlan` if exhausted.
    pub fn acquire(&mut self) -> Result<u32, EngError> {
        let Some(slot) = self.free.pop() else {
            return Err(EngError::MemoryPlan(format!(
                "state slot pool exhausted (capacity: {})",
                self.capacity
            )));
        };
        self.in_use[slot as usize] = true;
        Ok(slot)
    }

    /// Releases a previously acquired state slot back to the pool.
    pub fn release(&mut self, slot: u32) -> Result<(), EngError> {
        let Some(occupied) = self.in_use.get_mut(slot as usize) else {
            return Err(EngError::BadRequest(format!(
                "state slot {slot} out of range (capacity: {})",
                self.capacity
            )));
        };
        if !*occupied {
            return Err(EngError::BadRequest(format!(
                "state slot {slot} is not currently acquired"
            )));
        }
        *occupied = false;
        self.free.push(slot);
        Ok(())
    }

    /// Verifies that every acquired state slot has been released.
    pub fn assert_no_leaks(&self) -> Result<(), EngError> {
        let leaked = self.in_use();
        if leaked > 0 {
            return Err(EngError::MemoryPlan(format!(
                "state slot pool leak detected: {leaked} of {} slots still in use",
                self.capacity
            )));
        }
        Ok(())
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
}
