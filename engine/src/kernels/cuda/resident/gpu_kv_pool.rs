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
}

impl GpuKvSequenceHandle {
    pub(crate) fn namespace(&self) -> &[u8; 32] {
        &self.namespace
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
        })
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
            .ok_or_else(|| EngError::BadRequest(format!("gpu_kv_pool: layer {layer} out of range")))?
            .as_slab()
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
        Ok(evicted)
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
        let cache = self
            .caches
            .entry(ns)
            .or_insert_with(|| PrefixBlockCache::new(KV8_BT_BLOCK_TOKENS, ns).expect("block_size > 0"));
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
        let fork = self.pool.fork_sequence(
            active_parent_blocks,
            parent.token_len,
            KV8_BT_BLOCK_TOKENS,
        )?;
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
