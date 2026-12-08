//! Shared GPU Copy-on-Write (`CoW`) KV8 physical block pool for Honeycomb prefix sharing.
//!
//! Bridges the host-side reference-counted [`PagedBlockPool`] and radix-trie [`PrefixBlockCache`]
//! (`sched::paged_pool`) onto pre-allocated CUDA KV8 slabs (`[n_kv_head][total_blocks * 128][D]`),
//! providing:
//! - Zero-copy O(1) physical prefix sharing across concurrent sequences in the same tenant/model
//!   namespace (`attach_sequence`, `publish_full_blocks`).
//! - Structural multi-tenant isolation (each 32-byte namespace digest owns its own radix trie over
//!   the shared physical block pool).
//! - Copy-on-Write partial-tail sequence forking (`fork_sequence`) via single-launch D2D block
//!   copy (`kv8_bt_copy_block`) guarded by CUDA [`DeviceEvent`] + [`DeferredUnpin`] fences.
//! - Fixed-address per-sequence device block tables updated in-place on stream, preserving CUDA
//!   Graph capture validity across block allocations and forks.

#![cfg_attr(
    not(test),
    expect(dead_code, reason = "staged for Honeycomb GPU CoW KV integration")
)]

use std::collections::BTreeMap;

use crate::EngError;
use crate::kernels::cuda::resident::kv8_block_table::{
    KV8_BT_BLOCK_TOKENS, Kv8BtCopyBlockCall, Kv8BtSlab, Kv8BtSlabShape,
};
use crate::kernels::cuda::{CudaContext, DeviceBuffer, DeviceEvent, DeviceRange, DeviceStream};
use crate::sched::paged_pool::{DeferredUnpin, NULL_BLOCK, PagedBlockPool, PrefixBlockCache};

/// Pre-allocated GPU KV8 slab for one full-attention layer.
pub(crate) struct GpuKvLayerSlab {
    shape: Kv8BtSlabShape,
    k_codes: DeviceBuffer,
    k_scales: DeviceBuffer,
    v_codes: DeviceBuffer,
    v_scales: DeviceBuffer,
}

impl GpuKvLayerSlab {
    pub(crate) fn allocate(ctx: &CudaContext, shape: Kv8BtSlabShape) -> Result<Self, EngError> {
        let code_bytes = shape.code_bytes();
        let scale_bytes = shape.scale_bytes();
        let k_codes = ctx.allocate(code_bytes)?;
        let k_scales = ctx.allocate(scale_bytes)?;
        let v_codes = ctx.allocate(code_bytes)?;
        let v_scales = ctx.allocate(scale_bytes)?;
        Ok(Self {
            shape,
            k_codes,
            k_scales,
            v_codes,
            v_scales,
        })
    }

    pub(crate) fn as_slab(&self) -> Result<Kv8BtSlab<'_>, EngError> {
        Ok(Kv8BtSlab {
            shape: self.shape,
            k_codes: self.k_codes.range(0, self.shape.code_bytes())?,
            k_scales: self.k_scales.range(0, self.shape.scale_bytes())?,
            v_codes: self.v_codes.range(0, self.shape.code_bytes())?,
            v_scales: self.v_scales.range(0, self.shape.scale_bytes())?,
        })
    }

    pub(crate) fn vram_bytes(&self) -> usize {
        self.shape.total_slab_bytes()
    }

    fn plane_buffers(&self) -> [(&DeviceBuffer, usize); 4] {
        let head = self.shape.head_dim;
        [
            (&self.k_codes, head),
            (&self.k_scales, (head / 32) * 2),
            (&self.v_codes, head),
            (&self.v_scales, (head / 32) * 2),
        ]
    }
}

/// Telemetry snapshot of a [`GpuKvBlockPool`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct GpuKvPoolStats {
    pub(crate) total_blocks: usize,
    pub(crate) usable_blocks: usize,
    pub(crate) in_use_blocks: usize,
    pub(crate) available_blocks: usize,
    pub(crate) cached_blocks: usize,
    pub(crate) pending_unpins: usize,
    pub(crate) reserved_bytes: usize,
    pub(crate) occupied_bytes: usize,
    pub(crate) attach_hits: u64,
    pub(crate) attach_misses: u64,
    pub(crate) shared_blocks_pinned_total: u64,
    pub(crate) h2d_bytes_saved_total: u64,
    pub(crate) cow_copies_total: u64,
    pub(crate) cow_bytes_copied_total: u64,
    pub(crate) alloc_failures_total: u64,
    pub(crate) rollbacks_total: u64,
    pub(crate) evictions_total: u64,
}

#[cfg(test)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CowFaultStage {
    AfterAllocBeforeCopy,
    AfterCopyBeforeTablePublish,
}

/// Active sequence's logical-to-physical block table handle.
///
/// `device_table` is allocated once up to `max_blocks` (`u32[max_blocks]`) and updated in place
/// via stream-ordered H2D copies so captured CUDA Graphs never observe a pointer change.
pub(crate) struct GpuKvSequenceHandle {
    namespace: [u8; 32],
    host_blocks: Vec<u32>,
    device_table: DeviceBuffer,
    max_blocks: usize,
    token_len: usize,
    shared_prefix_blocks: usize,
    /// Private physical blocks reserved in `GpuKvBlockPool::reserved_private_blocks` for this
    /// sequence's active request (shrunk by `shared_prefix_blocks` on GPU prefix attach, cleared
    /// on reset/drop). Prevents over-admitting cold unshared bursts into mid-prefill OOM.
    reserved_private_blocks: usize,
}

impl GpuKvSequenceHandle {
    pub(crate) fn namespace(&self) -> &[u8; 32] {
        &self.namespace
    }

    /// Binds this empty handle to `namespace` before blocks are attached or allocated.
    pub(crate) fn set_namespace(&mut self, namespace: [u8; 32]) -> Result<(), EngError> {
        if !self.host_blocks.is_empty() {
            return Err(EngError::BadRequest(
                "gpu_kv_pool: cannot rebind sequence namespace while blocks are pinned".into(),
            ));
        }
        self.namespace = namespace;
        Ok(())
    }

    pub(crate) fn host_blocks(&self) -> &[u32] {
        &self.host_blocks
    }

    pub(crate) fn max_blocks(&self) -> usize {
        self.max_blocks
    }

    pub(crate) fn token_len(&self) -> usize {
        self.token_len
    }

    pub(crate) fn set_token_len(&mut self, len: usize) -> Result<(), EngError> {
        if len > self.host_blocks.len().saturating_mul(KV8_BT_BLOCK_TOKENS) {
            return Err(EngError::BadRequest(format!(
                "gpu_kv_pool: token_len {len} exceeds mapped capacity ({} blocks)",
                self.host_blocks.len()
            )));
        }
        self.token_len = len;
        Ok(())
    }

    pub(crate) fn shared_prefix_blocks(&self) -> usize {
        self.shared_prefix_blocks
    }

    pub(crate) fn device_table_range(&self) -> Result<DeviceRange<'_>, EngError> {
        self.device_table.range(0, self.max_blocks * 4)
    }

    fn upload_table(&self, stream: &DeviceStream) -> Result<(), EngError> {
        let mut bytes = Vec::with_capacity(self.max_blocks * 4);
        for &b in &self.host_blocks {
            bytes.extend_from_slice(&b.to_le_bytes());
        }
        for _ in self.host_blocks.len()..self.max_blocks {
            bytes.extend_from_slice(&NULL_BLOCK.to_le_bytes());
        }
        self.device_table.write_at_enqueue(stream, 0, &bytes)
    }
}

/// Output of [`GpuKvBlockPool::fork_sequence`].
pub(crate) struct GpuKvFork {
    pub(crate) child: GpuKvSequenceHandle,
    pub(crate) shared_full_blocks: usize,
    pub(crate) copy_done: Option<DeviceEvent>,
    pub(crate) deferred_unpin: Option<DeferredUnpin>,
}

/// Multi-layer, multi-tenant GPU Copy-on-Write KV8 block pool.
pub(crate) struct GpuKvBlockPool {
    shape: Kv8BtSlabShape,
    layers: Vec<GpuKvLayerSlab>,
    pool: PagedBlockPool,
    caches: BTreeMap<[u8; 32], PrefixBlockCache>,
    attach_hits: u64,
    attach_misses: u64,
    shared_blocks_pinned_total: u64,
    h2d_bytes_saved_total: u64,
    cow_copies_total: u64,
    cow_bytes_copied_total: u64,
    alloc_failures_total: u64,
    rollbacks_total: u64,
    evictions_total: u64,
    /// Sum of `reserved_private_blocks` across all currently live sequence handles.
    reserved_private_blocks: usize,
    #[cfg(test)]
    injected_fault: Option<CowFaultStage>,
}

impl GpuKvBlockPool {
    /// Allocates `num_layers` physical KV8 slabs of `total_blocks` blocks (`128` tokens each,
    /// block `0` reserved as `NULL_BLOCK`).
    pub(crate) fn new(
        ctx: &CudaContext,
        num_layers: usize,
        n_kv_head: usize,
        head_dim: usize,
        total_blocks: usize,
    ) -> Result<Self, EngError> {
        if num_layers == 0 {
            return Err(EngError::BadRequest(
                "gpu_kv_pool: num_layers must be >= 1".into(),
            ));
        }
        let shape = Kv8BtSlabShape {
            n_kv_head,
            head_dim,
            total_blocks,
        };
        let pool = PagedBlockPool::new(total_blocks)?;
        let mut layers = Vec::with_capacity(num_layers);
        for _ in 0..num_layers {
            layers.push(GpuKvLayerSlab::allocate(ctx, shape)?);
        }
        Ok(Self {
            shape,
            layers,
            pool,
            caches: BTreeMap::new(),
            attach_hits: 0,
            attach_misses: 0,
            shared_blocks_pinned_total: 0,
            h2d_bytes_saved_total: 0,
            cow_copies_total: 0,
            cow_bytes_copied_total: 0,
            alloc_failures_total: 0,
            rollbacks_total: 0,
            evictions_total: 0,
            reserved_private_blocks: 0,
            #[cfg(test)]
            injected_fault: None,
        })
    }

    /// Physical blocks currently pinned by BOTH the prefix cache and at least one live sequence
    /// (counted once per unique physical block, not per sharing sequence).
    fn active_shared_unique_blocks(&self) -> usize {
        // Every cached block has a cache pin (`refcount >= 1`). Any cached block also pinned by
        // one or more live sequences has `refcount >= 2` and cannot be evicted until released.
        let mut count = 0usize;
        for b in 1..self.pool.total_blocks() {
            if self.pool.refcount(b as u32).unwrap_or(0) >= 2 {
                count += 1;
            }
        }
        count
    }

    /// Maximum physical blocks `seq` can safely reserve right now without over-committing the
    /// physical block pool (`usable - active_shared_unique - other_reserved_private`).
    pub(crate) fn reachable_blocks_for(&self, seq: &GpuKvSequenceHandle) -> usize {
        let other_reserved = self
            .reserved_private_blocks
            .saturating_sub(seq.reserved_private_blocks);
        let committed = self
            .active_shared_unique_blocks()
            .saturating_add(other_reserved);
        self.pool.usable_blocks().saturating_sub(committed)
    }

    /// Updates `seq`'s private physical block reservation for an incoming request (`need_blocks`).
    /// Returns `EngError::MemoryPlan` (causing the worker to queue cleanly) if the pool cannot
    /// currently back `need_blocks` private blocks alongside other live sessions' reservations.
    pub(crate) fn reserve_private_blocks(
        &mut self,
        seq: &mut GpuKvSequenceHandle,
        need_blocks: usize,
    ) -> Result<(), EngError> {
        let reachable = self.reachable_blocks_for(seq);
        if need_blocks > reachable {
            return Err(EngError::MemoryPlan(format!(
                "gpu_kv_pool: request needs {need_blocks} private blocks, only {reachable} reachable \
                 (usable={}, active_shared={}, reserved_private={})",
                self.pool.usable_blocks(),
                self.active_shared_unique_blocks(),
                self.reserved_private_blocks,
            )));
        }
        self.reserved_private_blocks = self
            .reserved_private_blocks
            .saturating_sub(seq.reserved_private_blocks)
            .saturating_add(need_blocks);
        seq.reserved_private_blocks = need_blocks;
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn inject_next_cow_fault(&mut self, stage: Option<CowFaultStage>) {
        self.injected_fault = stage;
    }

    /// Bytes of one physical block across all layers and all four KV8 planes.
    pub(crate) fn bytes_per_block(&self) -> usize {
        let per_pos =
            self.shape.n_kv_head * 2 * (self.shape.head_dim + (self.shape.head_dim / 32) * 2);
        per_pos * KV8_BT_BLOCK_TOKENS * self.layers.len()
    }

    pub(crate) fn stats(&self) -> GpuKvPoolStats {
        let cached_blocks = self
            .caches
            .values()
            .map(PrefixBlockCache::cached_blocks)
            .sum();
        let in_use_blocks = self.pool.in_use_blocks();
        GpuKvPoolStats {
            total_blocks: self.pool.total_blocks(),
            usable_blocks: self.pool.usable_blocks(),
            in_use_blocks,
            available_blocks: self.pool.available_blocks(),
            cached_blocks,
            pending_unpins: self.pool.pending_unpins(),
            reserved_bytes: self.total_vram_bytes(),
            occupied_bytes: in_use_blocks.saturating_mul(self.bytes_per_block()),
            attach_hits: self.attach_hits,
            attach_misses: self.attach_misses,
            shared_blocks_pinned_total: self.shared_blocks_pinned_total,
            h2d_bytes_saved_total: self.h2d_bytes_saved_total,
            cow_copies_total: self.cow_copies_total,
            cow_bytes_copied_total: self.cow_bytes_copied_total,
            alloc_failures_total: self.alloc_failures_total,
            rollbacks_total: self.rollbacks_total,
            evictions_total: self.evictions_total,
        }
    }

    /// Captures an authoritative point-in-time [`PooledKvBackingSummary`] directly from physical
    /// slab allocations, refcounts, leaf-evictable prefix blocks, and pending unpin fences.
    pub(crate) fn ledger_summary(
        &self,
        fixed_bytes_per_part: u64,
    ) -> crate::family::mem::resource_ledger::PooledKvBackingSummary {
        let mut shared_blocks = 0usize;
        let mut logical_ref_blocks = 0usize;
        for b in 1..self.pool.total_blocks() {
            let rc = self.pool.refcount(b as u32).unwrap_or(0) as usize;
            if rc > 0 {
                logical_ref_blocks = logical_ref_blocks.saturating_add(rc);
                if rc >= 2 {
                    shared_blocks = shared_blocks.saturating_add(1);
                }
            }
        }
        let evictable_blocks: usize = self
            .caches
            .values()
            .map(|c| c.evictable_blocks(&self.pool))
            .sum();
        let pending_unpin_blocks = self.pool.pending_unpin_block_count();
        crate::family::mem::resource_ledger::PooledKvBackingSummary::PagedCowPool {
            fixed_bytes_per_part,
            bytes_per_block: self.bytes_per_block() as u64,
            block_tokens: KV8_BT_BLOCK_TOKENS,
            slab_backed_bytes: self.total_vram_bytes() as u64,
            usable_blocks: self.pool.usable_blocks(),
            in_use_blocks: self.pool.in_use_blocks(),
            shared_blocks,
            logical_ref_blocks,
            evictable_blocks,
            pending_unpin_blocks,
            reserved_private_blocks: self.reserved_private_blocks,
            transient_cow_blocks: pending_unpin_blocks,
        }
    }

    pub(crate) fn shape(&self) -> Kv8BtSlabShape {
        self.shape
    }

    pub(crate) fn num_layers(&self) -> usize {
        self.layers.len()
    }

    pub(crate) fn layer_slab(&self, layer: usize) -> Result<Kv8BtSlab<'_>, EngError> {
        self.layers
            .get(layer)
            .ok_or_else(|| {
                EngError::BadRequest(format!("gpu_kv_pool: layer {layer} out of range"))
            })?
            .as_slab()
    }

    /// Returns the four underlying slab device buffers (`[k_codes, k_scales, v_codes, v_scales]`)
    /// for `layer`, suitable for passing into paged `WideAttention`.
    pub(crate) fn layer_plane_buffers(&self, layer: usize) -> Result<[&DeviceBuffer; 4], EngError> {
        let slab = self.layers.get(layer).ok_or_else(|| {
            EngError::BadRequest(format!("gpu_kv_pool: layer {layer} out of range"))
        })?;
        Ok([&slab.k_codes, &slab.k_scales, &slab.v_codes, &slab.v_scales])
    }

    pub(crate) fn total_vram_bytes(&self) -> usize {
        self.layers.iter().map(GpuKvLayerSlab::vram_bytes).sum()
    }

    pub(crate) fn total_blocks(&self) -> usize {
        self.pool.total_blocks()
    }

    pub(crate) fn usable_blocks(&self) -> usize {
        self.pool.usable_blocks()
    }

    pub(crate) fn in_use_blocks(&self) -> usize {
        self.pool.in_use_blocks()
    }

    pub(crate) fn available_blocks(&self) -> usize {
        self.pool.available_blocks()
    }

    pub(crate) fn refcount(&self, block: u32) -> Option<u32> {
        self.pool.refcount(block)
    }

    pub(crate) fn pending_unpins(&self) -> usize {
        self.pool.pending_unpins()
    }

    pub(crate) fn cached_blocks(&self, namespace: &[u8; 32]) -> usize {
        self.caches
            .get(namespace)
            .map_or(0, PrefixBlockCache::cached_blocks)
    }

    /// Evicts idle (`refcount == 1`) cached prefix leaf blocks across all tenant namespaces until
    /// `available_blocks() >= target_available` or no evictable blocks remain.
    pub(crate) fn evict_lru(&mut self, target_available: usize) -> Result<usize, EngError> {
        let mut evicted = 0;
        for cache in self.caches.values_mut() {
            if self.pool.available_blocks() >= target_available {
                break;
            }
            evicted += cache.evict_lru(&mut self.pool, target_available)?;
        }
        self.evictions_total = self.evictions_total.saturating_add(evicted as u64);
        Ok(evicted)
    }

    /// Creates an empty sequence handle with a fixed-address `device_table` zeroed to `NULL_BLOCK`.
    pub(crate) fn new_empty_handle(
        &self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        namespace: [u8; 32],
        max_blocks: usize,
    ) -> Result<GpuKvSequenceHandle, EngError> {
        if max_blocks == 0 {
            return Err(EngError::BadRequest(
                "gpu_kv_pool: max_blocks must be >= 1".into(),
            ));
        }
        let device_table = ctx.allocate(max_blocks * 4)?;
        let handle = GpuKvSequenceHandle {
            namespace,
            host_blocks: Vec::new(),
            device_table,
            max_blocks,
            token_len: 0,
            shared_prefix_blocks: 0,
            reserved_private_blocks: 0,
        };
        handle.upload_table(stream)?;
        Ok(handle)
    }

    /// Releases all physical block pins currently held by `seq` while keeping `seq.device_table`
    /// allocated at the exact same device address (CUDA Graph safe).
    pub(crate) fn reset_handle_in_place(
        &mut self,
        stream: &DeviceStream,
        seq: &mut GpuKvSequenceHandle,
    ) -> Result<(), EngError> {
        if !seq.host_blocks.is_empty() {
            self.pool.release_all(&seq.host_blocks)?;
            seq.host_blocks.clear();
        }
        self.reserved_private_blocks = self
            .reserved_private_blocks
            .saturating_sub(seq.reserved_private_blocks);
        seq.reserved_private_blocks = 0;
        seq.token_len = 0;
        seq.shared_prefix_blocks = 0;
        seq.upload_table(stream)
    }

    /// Releases all block pins held by `seq` without dropping `seq.device_table` (used by RAII
    /// `Drop` guards on owning sequence wrappers).
    pub(crate) fn release_handle_blocks(
        &mut self,
        seq: &mut GpuKvSequenceHandle,
    ) -> Result<(), EngError> {
        if !seq.host_blocks.is_empty() {
            self.pool.release_all(&seq.host_blocks)?;
            seq.host_blocks.clear();
        }
        self.reserved_private_blocks = self
            .reserved_private_blocks
            .saturating_sub(seq.reserved_private_blocks);
        seq.reserved_private_blocks = 0;
        seq.token_len = 0;
        seq.shared_prefix_blocks = 0;
        Ok(())
    }

    /// Resets `seq` in place, pins all matching full 128-token prefix blocks for `prefix_probe`
    /// (up to `total_fed` tokens, keeping `device_table` at its fixed address), and allocates
    /// private physical blocks for any remaining uncached blocks up to `total_fed`.
    ///
    /// `prefix_probe` should contain at least `total_fed + 1` tokens when available so an exact
    /// block-boundary `total_fed` matches every full block under `leave_tail = 1`.
    /// Returns the number of full prefix tokens pinned directly on the GPU (`matched_blocks * 128`).
    pub(crate) fn attach_prefix_in_place(
        &mut self,
        stream: &DeviceStream,
        seq: &mut GpuKvSequenceHandle,
        prefix_probe: &[u32],
        total_fed: usize,
    ) -> Result<usize, EngError> {
        if !seq.host_blocks.is_empty() {
            self.pool.release_all(&seq.host_blocks)?;
            seq.host_blocks.clear();
        }
        seq.token_len = 0;
        seq.shared_prefix_blocks = 0;
        if total_fed == 0 {
            seq.upload_table(stream)?;
            return Ok(0);
        }
        let needed_blocks = total_fed.div_ceil(KV8_BT_BLOCK_TOKENS);
        if needed_blocks > seq.max_blocks {
            return Err(EngError::MemoryPlan(format!(
                "gpu_kv_pool: attach total_fed {total_fed} needs {needed_blocks} blocks > max_blocks {}",
                seq.max_blocks
            )));
        }
        let max_probe_len = (total_fed + 1).min(prefix_probe.len());
        let probe = &prefix_probe[..max_probe_len];
        let mut shared_blocks = if probe.len() > KV8_BT_BLOCK_TOKENS {
            if let Some(cache) = self.caches.get_mut(&seq.namespace) {
                cache
                    .match_prefix_in(&mut self.pool, &seq.namespace, probe, 1)?
                    .shared_blocks
            } else {
                Vec::new()
            }
        } else {
            Vec::new()
        };
        let max_full = total_fed / KV8_BT_BLOCK_TOKENS;
        if shared_blocks.len() > max_full {
            let extra = shared_blocks.split_off(max_full);
            let _ = self.pool.release_all(&extra);
        }
        let shared_count = shared_blocks.len();
        let private_needed = needed_blocks - shared_count;
        let private_blocks = match self.allocate_blocks(private_needed) {
            Ok(blocks) => blocks,
            Err(err) => {
                let _ = self.pool.release_all(&shared_blocks);
                return Err(err);
            }
        };
        seq.host_blocks = shared_blocks;
        seq.host_blocks.extend_from_slice(&private_blocks);
        seq.token_len = total_fed;
        seq.shared_prefix_blocks = shared_count;
        // Shrink this sequence's private reservation by the blocks pinned from the shared GPU
        // pool, immediately returning those credits so concurrent followers can be admitted.
        if shared_count > 0 && seq.reserved_private_blocks > 0 {
            let new_res = seq
                .reserved_private_blocks
                .saturating_sub(shared_count)
                .max(private_blocks.len());
            let freed = seq.reserved_private_blocks.saturating_sub(new_res);
            self.reserved_private_blocks = self.reserved_private_blocks.saturating_sub(freed);
            seq.reserved_private_blocks = new_res;
        }
        if let Err(err) = seq.upload_table(stream) {
            let _ = self.pool.release_all(&seq.host_blocks);
            seq.host_blocks.clear();
            seq.token_len = 0;
            seq.shared_prefix_blocks = 0;
            return Err(err);
        }
        if shared_count > 0 {
            self.attach_hits = self.attach_hits.saturating_add(1);
            self.shared_blocks_pinned_total = self
                .shared_blocks_pinned_total
                .saturating_add(shared_count as u64);
            self.h2d_bytes_saved_total = self
                .h2d_bytes_saved_total
                .saturating_add((shared_count * self.bytes_per_block()) as u64);
        } else {
            self.attach_misses = self.attach_misses.saturating_add(1);
        }
        Ok(shared_count * KV8_BT_BLOCK_TOKENS)
    }

    /// Ensures every logical block covering `[start_pos, end_pos)` is mapped in `seq` and
    /// privately owned (`refcount == 1`), allocating fresh blocks or performing Copy-on-Write
    /// privatization of any shared block before mutation. Updates `seq.device_table` in place.
    ///
    /// Atomic on allocation failure: all required extension and CoW blocks are allocated up front
    /// before mutating `seq.host_blocks`, `seq.device_table`, or releasing any existing pins, so
    /// an OOM error leaves `seq` and the pool completely untouched.
    pub(crate) fn ensure_writable_range(
        &mut self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        seq: &mut GpuKvSequenceHandle,
        start_pos: usize,
        end_pos: usize,
    ) -> Result<(), EngError> {
        if end_pos <= start_pos {
            return Ok(());
        }
        let last_pos = end_pos - 1;
        let need_blocks = last_pos / KV8_BT_BLOCK_TOKENS + 1;
        if need_blocks > seq.max_blocks {
            return Err(EngError::MemoryPlan(format!(
                "gpu_kv_pool: position {last_pos} exceeds sequence max_blocks {}",
                seq.max_blocks
            )));
        }
        let old_len = seq.host_blocks.len();
        let extend_count = need_blocks.saturating_sub(old_len);
        let first_block = start_pos / KV8_BT_BLOCK_TOKENS;
        let last_block = last_pos / KV8_BT_BLOCK_TOKENS;
        // Identify every existing block in `[first_block, last_block]` that is shared (`refcount > 1`).
        let mut cow_targets: Vec<(usize, u32, usize)> = Vec::new();
        for b in first_block..old_len.min(last_block + 1) {
            let old_phys = seq.host_blocks[b];
            if self.pool.refcount(old_phys).unwrap_or(0) > 1 {
                let preserve_tokens = if b == first_block {
                    start_pos % KV8_BT_BLOCK_TOKENS
                } else {
                    0
                };
                cow_targets.push((b, old_phys, preserve_tokens));
            }
        }
        let total_fresh = extend_count + cow_targets.len();
        if total_fresh == 0 {
            if end_pos > seq.token_len {
                seq.token_len = end_pos;
            }
            return Ok(());
        }
        // Pre-allocate ALL required blocks atomically before any state mutation.
        let fresh_all = match self.allocate_blocks(total_fresh) {
            Ok(blocks) => blocks,
            Err(err) => {
                self.alloc_failures_total = self.alloc_failures_total.saturating_add(1);
                return Err(err);
            }
        };
        let fresh_ext = &fresh_all[..extend_count];
        let fresh_cow = &fresh_all[extend_count..];

        #[cfg(test)]
        if self.injected_fault == Some(CowFaultStage::AfterAllocBeforeCopy) {
            self.injected_fault = None;
            let _ = self.pool.release_all(&fresh_all);
            self.rollbacks_total = self.rollbacks_total.saturating_add(1);
            return Err(EngError::Backend {
                operation: "gpu_kv_pool::ensure_writable_range",
                message: "injected fault after allocation before D2D copy".to_owned(),
            });
        }

        // Queue any required D2D partial-block copies before mutating `seq` or releasing old pins.
        let mut did_copy = 0u64;
        let mut copied_tokens = 0usize;
        for (&(_, old_phys, preserve_tokens), &dst_phys) in cow_targets.iter().zip(fresh_cow.iter())
        {
            if preserve_tokens > 0 {
                for layer in &self.layers {
                    let slab = layer.as_slab()?;
                    if let Err(err) = ctx.kv8_bt_copy_block(
                        stream,
                        Kv8BtCopyBlockCall {
                            slab,
                            src_block: old_phys,
                            dst_block: dst_phys,
                            valid_tokens: preserve_tokens,
                        },
                    ) {
                        let _ = self.pool.release_all(&fresh_all);
                        self.rollbacks_total = self.rollbacks_total.saturating_add(1);
                        return Err(err);
                    }
                }
                did_copy += 1;
                copied_tokens = copied_tokens.saturating_add(preserve_tokens);
            }
        }
        if did_copy > 0
            && let Err(err) = stream.synchronize()
        {
            let _ = self.pool.release_all(&fresh_all);
            self.rollbacks_total = self.rollbacks_total.saturating_add(1);
            return Err(err);
        }

        #[cfg(test)]
        if self.injected_fault == Some(CowFaultStage::AfterCopyBeforeTablePublish) {
            self.injected_fault = None;
            let _ = self.pool.release_all(&fresh_all);
            self.rollbacks_total = self.rollbacks_total.saturating_add(1);
            return Err(EngError::Backend {
                operation: "gpu_kv_pool::ensure_writable_range",
                message: "injected fault after D2D copy before device-table publication".to_owned(),
            });
        }

        // Upload table patches; roll back atomically if any H2D copy fails.
        let mut new_host = seq.host_blocks.clone();
        new_host.extend_from_slice(fresh_ext);
        for (&(b, _, _), &dst_phys) in cow_targets.iter().zip(fresh_cow.iter()) {
            new_host[b] = dst_phys;
        }
        let upload_res = if cow_targets.is_empty() {
            // Fast path (normal append): patch only the newly appended suffix entries!
            let mut patch = Vec::with_capacity(extend_count * 4);
            for &b in fresh_ext {
                patch.extend_from_slice(&b.to_le_bytes());
            }
            seq.device_table
                .write_at_enqueue(stream, old_len * 4, &patch)
        } else {
            // CoW privatization: upload the compact modified span `[min_b..new_host.len()]`.
            let min_b = cow_targets[0].0;
            let mut patch = Vec::with_capacity((new_host.len() - min_b) * 4);
            for &b in &new_host[min_b..] {
                patch.extend_from_slice(&b.to_le_bytes());
            }
            seq.device_table.write_at_enqueue(stream, min_b * 4, &patch)
        };
        if let Err(err) = upload_res {
            let _ = self.pool.release_all(&fresh_all);
            self.rollbacks_total = self.rollbacks_total.saturating_add(1);
            return Err(err);
        }

        // Commit state and release replaced shared block pins.
        seq.host_blocks = new_host;
        for &(b, old_phys, _) in &cow_targets {
            self.pool.release(old_phys)?;
            if b < seq.shared_prefix_blocks {
                seq.shared_prefix_blocks = b;
            }
        }
        let per_pos_all_layers = self.bytes_per_block() / KV8_BT_BLOCK_TOKENS;
        self.cow_copies_total = self.cow_copies_total.saturating_add(did_copy);
        self.cow_bytes_copied_total = self
            .cow_bytes_copied_total
            .saturating_add((copied_tokens * per_pos_all_layers) as u64);
        if end_pos > seq.token_len {
            seq.token_len = end_pos;
        }
        Ok(())
    }

    /// Reads positions `0..fed` of `layer` from `seq`'s block-table slab into `out` in contiguous
    /// snapshot layout: `[k_codes, k_scales, v_codes, v_scales]`, each `[kv_head][0..fed][unit]`.
    pub(crate) fn read_layer_snapshot(
        &self,
        stream: &DeviceStream,
        layer: usize,
        seq: &GpuKvSequenceHandle,
        fed: usize,
        out: &mut [u8],
    ) -> Result<usize, EngError> {
        let slab = self.layers.get(layer).ok_or_else(|| {
            EngError::BadRequest(format!("gpu_kv_pool: layer {layer} out of range"))
        })?;
        if fed == 0 {
            return Ok(0);
        }
        let need_blocks = fed.div_ceil(KV8_BT_BLOCK_TOKENS);
        if seq.host_blocks.len() < need_blocks {
            return Err(EngError::BadRequest(format!(
                "gpu_kv_pool: snapshot fed {fed} exceeds mapped blocks {}",
                seq.host_blocks.len()
            )));
        }
        let total_cells = self.shape.cells();
        let mut at = 0usize;
        for (buf, unit) in slab.plane_buffers() {
            for kv_head in 0..self.shape.n_kv_head {
                let head_base = kv_head * total_cells * unit;
                for (b, &phys) in seq.host_blocks.iter().take(need_blocks).enumerate() {
                    let len = (fed - b * KV8_BT_BLOCK_TOKENS).min(KV8_BT_BLOCK_TOKENS);
                    let bytes = len * unit;
                    let src_off = head_base + (phys as usize) * KV8_BT_BLOCK_TOKENS * unit;
                    buf.read_at(stream, src_off, &mut out[at..at + bytes])?;
                    at += bytes;
                }
            }
        }
        Ok(at)
    }

    /// Writes positions `skip_tokens..fed` of `layer` from a contiguous `BoltSnapshot` layer slice
    /// (`0..fed`) into `seq`'s block-table slab, skipping the `0..skip_tokens` prefix already
    /// pinned on the GPU (`skip_tokens` must be a multiple of 128).
    /// Returns the total byte length of the layer slice (`0..fed`) so the caller advances `at`.
    pub(crate) fn write_layer_snapshot(
        &self,
        stream: &DeviceStream,
        layer: usize,
        seq: &GpuKvSequenceHandle,
        fed: usize,
        skip_tokens: usize,
        data: &[u8],
    ) -> Result<usize, EngError> {
        let slab = self.layers.get(layer).ok_or_else(|| {
            EngError::BadRequest(format!("gpu_kv_pool: layer {layer} out of range"))
        })?;
        if fed == 0 {
            return Ok(0);
        }
        if !skip_tokens.is_multiple_of(KV8_BT_BLOCK_TOKENS) || skip_tokens > fed {
            return Err(EngError::BadRequest(format!(
                "gpu_kv_pool: invalid skip_tokens {skip_tokens} for fed {fed}"
            )));
        }
        let need_blocks = fed.div_ceil(KV8_BT_BLOCK_TOKENS);
        if seq.host_blocks.len() < need_blocks {
            return Err(EngError::BadRequest(format!(
                "gpu_kv_pool: restore fed {fed} exceeds mapped blocks {}",
                seq.host_blocks.len()
            )));
        }
        let total_cells = self.shape.cells();
        let skip_blocks = skip_tokens / KV8_BT_BLOCK_TOKENS;
        let mut at = 0usize;
        for (buf, unit) in slab.plane_buffers() {
            let head_slice_bytes = fed * unit;
            for kv_head in 0..self.shape.n_kv_head {
                let head_base = kv_head * total_cells * unit;
                let mut pos_at = at + skip_tokens * unit;
                for (b, &phys) in seq
                    .host_blocks
                    .iter()
                    .enumerate()
                    .take(need_blocks)
                    .skip(skip_blocks)
                {
                    let len = (fed - b * KV8_BT_BLOCK_TOKENS).min(KV8_BT_BLOCK_TOKENS);
                    let bytes = len * unit;
                    let dst_off = head_base + (phys as usize) * KV8_BT_BLOCK_TOKENS * unit;
                    buf.write_at(stream, dst_off, &data[pos_at..pos_at + bytes])?;
                    pos_at += bytes;
                }
                at += head_slice_bytes;
            }
        }
        Ok(at)
    }

    fn allocate_blocks(&mut self, n: usize) -> Result<Vec<u32>, EngError> {
        if n == 0 {
            return Ok(Vec::new());
        }
        if self.pool.available_blocks() < n {
            let _ = self.evict_lru(n)?;
        }
        self.pool.allocate(n)
    }

    /// Attaches a new sequence for `prompt_tokens` under `namespace`:
    /// 1. Pins any full matching prefix blocks from `namespace`'s radix trie (`leave_tail = 1`).
    /// 2. Allocates private physical blocks for the uncached suffix (evicting idle cached leaves
    ///    if necessary).
    /// 3. Uploads the sequence's block table into its fixed-address device buffer on `stream`.
    ///
    /// Returns `(handle, matched_tokens)` where `handle.token_len()` starts at `matched_tokens`.
    pub(crate) fn attach_sequence(
        &mut self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        namespace: [u8; 32],
        prompt_tokens: &[u32],
        max_blocks: usize,
    ) -> Result<(GpuKvSequenceHandle, usize), EngError> {
        if prompt_tokens.is_empty() {
            return Err(EngError::BadRequest(
                "gpu_kv_pool: prompt_tokens must be non-empty".into(),
            ));
        }
        let needed_blocks = prompt_tokens.len().div_ceil(KV8_BT_BLOCK_TOKENS);
        if max_blocks < needed_blocks {
            return Err(EngError::BadRequest(format!(
                "gpu_kv_pool: max_blocks {max_blocks} < needed {needed_blocks}"
            )));
        }
        let prefix_match = if let Some(cache) = self.caches.get_mut(&namespace) {
            cache.match_prefix_in(&mut self.pool, &namespace, prompt_tokens, 1)?
        } else {
            crate::sched::paged_pool::PrefixMatch {
                shared_blocks: Vec::new(),
                matched_tokens: 0,
            }
        };
        let shared_count = prefix_match.shared_blocks.len();
        let tail_blocks = needed_blocks - shared_count;
        let private_blocks = match self.allocate_blocks(tail_blocks) {
            Ok(blocks) => blocks,
            Err(err) => {
                // Roll back shared pins on OOM so zero pins leak.
                let _ = self.pool.release_all(&prefix_match.shared_blocks);
                return Err(err);
            }
        };
        let mut host_blocks = prefix_match.shared_blocks;
        host_blocks.extend_from_slice(&private_blocks);
        let device_table = match ctx.allocate(max_blocks * 4) {
            Ok(buf) => buf,
            Err(err) => {
                let _ = self.pool.release_all(&host_blocks);
                return Err(err);
            }
        };
        let handle = GpuKvSequenceHandle {
            namespace,
            host_blocks,
            device_table,
            max_blocks,
            token_len: prefix_match.matched_tokens,
            shared_prefix_blocks: shared_count,
            reserved_private_blocks: 0,
        };
        if let Err(err) = handle.upload_table(stream) {
            let _ = self.pool.release_all(&handle.host_blocks);
            return Err(err);
        }
        Ok((handle, prefix_match.matched_tokens))
    }

    /// Ensures `seq` has a mapped physical block for its next logical token (`seq.token_len()`),
    /// allocating one fresh block if `seq.token_len()` starts a new 128-token block and updating
    /// `seq.device_table` in place on `stream`.
    pub(crate) fn ensure_capacity_for_token(
        &mut self,
        stream: &DeviceStream,
        seq: &mut GpuKvSequenceHandle,
        next_pos: usize,
    ) -> Result<(), EngError> {
        let need_blocks = next_pos / KV8_BT_BLOCK_TOKENS + 1;
        if need_blocks <= seq.host_blocks.len() {
            return Ok(());
        }
        if need_blocks > seq.max_blocks {
            return Err(EngError::MemoryPlan(format!(
                "gpu_kv_pool: position {next_pos} exceeds sequence max_blocks {}",
                seq.max_blocks
            )));
        }
        let add = need_blocks - seq.host_blocks.len();
        let fresh = self.allocate_blocks(add)?;
        let start_idx = seq.host_blocks.len();
        seq.host_blocks.extend_from_slice(&fresh);
        let mut patch = Vec::with_capacity(add * 4);
        for &b in &fresh {
            patch.extend_from_slice(&b.to_le_bytes());
        }
        if let Err(err) = seq
            .device_table
            .write_at_enqueue(stream, start_idx * 4, &patch)
        {
            seq.host_blocks.truncate(start_idx);
            let _ = self.pool.release_all(&fresh);
            return Err(err);
        }
        Ok(())
    }

    /// Publishes all full 128-token prefix blocks of `seq` corresponding to `tokens` into
    /// `seq.namespace()`'s radix trie so concurrent or subsequent requests share them via CoW.
    pub(crate) fn publish_full_blocks(
        &mut self,
        seq: &GpuKvSequenceHandle,
        tokens: &[u32],
    ) -> Result<usize, EngError> {
        if tokens.len() > seq.token_len {
            return Err(EngError::BadRequest(format!(
                "gpu_kv_pool: publish_full_blocks len {} > sequence token_len {}",
                tokens.len(),
                seq.token_len
            )));
        }
        let ns = seq.namespace;
        let cache = self.caches.entry(ns).or_insert_with(|| {
            PrefixBlockCache::new(KV8_BT_BLOCK_TOKENS, ns).expect("block_size > 0")
        });
        cache.insert_prefix_in(&mut self.pool, &ns, tokens, &seq.host_blocks)
    }

    /// Copy-on-Write forks `parent` at `parent.token_len()`:
    /// - Shares every full 128-token block (`refcount += 1`, zero bytes copied).
    /// - When `parent.token_len() % 128 != 0`, allocates one private child tail block, queues
    ///   single-launch D2D block copies across all layers on `stream`, and records a CUDA
    ///   [`DeviceEvent`] guarding the [`DeferredUnpin`] fence on the parent's partial tail block.
    pub(crate) fn fork_sequence(
        &mut self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        parent: &GpuKvSequenceHandle,
        max_blocks: usize,
    ) -> Result<GpuKvFork, EngError> {
        let needed_blocks = parent.token_len.div_ceil(KV8_BT_BLOCK_TOKENS);
        if max_blocks < needed_blocks.max(1) {
            return Err(EngError::BadRequest(format!(
                "gpu_kv_pool: fork max_blocks {max_blocks} < needed {}",
                needed_blocks.max(1)
            )));
        }
        if !parent.token_len.is_multiple_of(KV8_BT_BLOCK_TOKENS)
            && self.pool.available_blocks() == 0
        {
            let _ = self.evict_lru(1)?;
        }
        let active_parent_blocks = &parent.host_blocks[..needed_blocks];
        let fork =
            self.pool
                .fork_sequence(active_parent_blocks, parent.token_len, KV8_BT_BLOCK_TOKENS)?;
        let copy_done = if let Some(tail) = fork.tail_copy {
            for layer in &self.layers {
                let slab = layer.as_slab()?;
                ctx.kv8_bt_copy_block(
                    stream,
                    Kv8BtCopyBlockCall {
                        slab,
                        src_block: tail.src_block,
                        dst_block: tail.dst_block,
                        valid_tokens: tail.tokens,
                    },
                )?;
            }
            let event = ctx.event()?;
            stream.record(&event)?;
            Some(event)
        } else {
            None
        };
        let device_table = match ctx.allocate(max_blocks * 4) {
            Ok(buf) => buf,
            Err(err) => {
                let _ = self.pool.release_all(&fork.child_blocks);
                if let Some(tok) = fork.deferred_unpin {
                    let _ = self.pool.complete_deferred_unpin(tok);
                }
                return Err(err);
            }
        };
        let child = GpuKvSequenceHandle {
            namespace: parent.namespace,
            host_blocks: fork.child_blocks,
            device_table,
            max_blocks,
            token_len: parent.token_len,
            shared_prefix_blocks: fork.shared_full_blocks,
            reserved_private_blocks: 0,
        };
        if let Err(err) = child.upload_table(stream) {
            let _ = self.pool.release_all(&child.host_blocks);
            if let Some(tok) = fork.deferred_unpin {
                let _ = self.pool.complete_deferred_unpin(tok);
            }
            return Err(err);
        }
        Ok(GpuKvFork {
            child,
            shared_full_blocks: fork.shared_full_blocks,
            copy_done,
            deferred_unpin: fork.deferred_unpin,
        })
    }

    /// Waits for `copy_done` (if present) and completes the [`DeferredUnpin`] fence so the
    /// parent's partial tail block can be recycled once its own sequence releases it.
    pub(crate) fn complete_fork_unpin(
        &mut self,
        copy_done: Option<&DeviceEvent>,
        token: DeferredUnpin,
    ) -> Result<usize, EngError> {
        if let Some(ev) = copy_done {
            ev.synchronize()?;
        }
        self.pool.complete_deferred_unpin(token)
    }

    /// Releases all block pins held by `seq`. Private blocks return immediately to the free list;
    /// shared or prefix-cached blocks stay pinned until all remaining holders release or evict.
    pub(crate) fn release_sequence(&mut self, seq: GpuKvSequenceHandle) -> Result<(), EngError> {
        self.pool.release_all(&seq.host_blocks)
    }
}
