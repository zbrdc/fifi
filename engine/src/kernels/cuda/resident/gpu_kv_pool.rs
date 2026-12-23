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

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::EngError;
use crate::family::kv_format::{
    KvAddressingLayout, KvBlockReprDesc, KvCapacityBounds, KvFormat, KvPlanePair, KvRowShape,
    KvTransformMeta,
};
use crate::family::mem::resource_ledger::{
    CommittedAllocation, PooledKvVmmTelemetryInput, ResourceLedgerVmmHooks,
};
use crate::family::session_park::PingPongStaging;
use crate::kernels::cuda::resident::kv8_block_table::{
    KV8_BT_BLOCK_TOKENS, Kv8BtCopyBlockCall, Kv8BtSlab, Kv8BtSlabLayout, Kv8BtSlabShape,
    kv8_bt_max_blocks_for, kv8_bt_valid_block_tokens,
};
use crate::kernels::cuda::{CudaContext, DeviceBuffer, DeviceEvent, DeviceRange, DeviceStream};
use crate::kernels::vmm_core::{
    VmmAccountingHooks, VmmBackingLease, VmmCreditSubdivider, VmmFallbackDecision, VmmSwitchConfig,
    decide_vmm_or_conventional, vmm_cancelled_error,
};
use crate::sched::paged_pool::{
    DeferredUnpin, NULL_BLOCK, PagedBlockPool, PrefixBlockCache, SharedSlabOwnerPins,
};

const fn gcd_usize(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

fn lcm_usize(a: usize, b: usize) -> Result<usize, EngError> {
    if a == 0 || b == 0 {
        return Err(EngError::BadRequest(
            "gpu_kv_pool: non-positive alignment operand".into(),
        ));
    }
    let g = gcd_usize(a, b);
    (a / g).checked_mul(b).ok_or_else(|| {
        EngError::BadRequest("gpu_kv_pool: VMM stride alignment overflows usize".into())
    })
}

/// Physical backing mode for a [`GpuKvBlockPool`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum GpuKvSlabBackingMode {
    /// Conventional fixed-size `cudaMalloc` head-major slabs (`[n_kv_head][total_blocks*128][elem]`).
    Conventional,
    /// Stock-driver CUDA VMM head-major slabs with fixed per-head virtual stride aligned to
    /// runtime-queried VMM granularity. `scale_vmm == false` keeps the smaller
    /// `k_scales`/`v_scales` planes conventionally allocated (and `ResourceLedger`-committed) to
    /// avoid scale-plane VMM granularity stranding. `scale_vmm == true` backs scales with VMM
    /// as well.
    VmmHeadMajorFixedVaStride { scale_vmm: bool },
    /// Stock-driver CUDA VMM block-major slabs (`[total_blocks][n_kv_head][128][elem]`) provide a
    /// single contiguous VA tail across all KV heads. For `n_kv_head >= 2`, they have half the
    /// minimum growth rung of head-major slabs.
    VmmBlockMajorSlab { scale_vmm: bool },
}

impl GpuKvSlabBackingMode {
    pub(crate) const fn is_vmm(self) -> bool {
        !matches!(self, Self::Conventional)
    }

    pub(crate) const fn scale_vmm(self) -> bool {
        match self {
            Self::Conventional => false,
            Self::VmmHeadMajorFixedVaStride { scale_vmm }
            | Self::VmmBlockMajorSlab { scale_vmm } => scale_vmm,
        }
    }

    pub(crate) const fn label(self) -> &'static str {
        match self {
            Self::Conventional => "conventional",
            Self::VmmHeadMajorFixedVaStride { scale_vmm: false } => "vmm_head_major_fixed_va",
            Self::VmmHeadMajorFixedVaStride { scale_vmm: true } => {
                "vmm_head_major_fixed_va_scale_vmm"
            }
            Self::VmmBlockMajorSlab { scale_vmm: false } => "vmm_block_major_slab",
            Self::VmmBlockMajorSlab { scale_vmm: true } => "vmm_block_major_slab_scale_vmm",
        }
    }
}

/// Configuration for creating an elastic VMM-capable [`GpuKvBlockPool`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct GpuKvVmmConfig {
    pub(crate) mode: GpuKvSlabBackingMode,
    /// Logical ceiling in physical blocks (including reserved `NULL_BLOCK = 0`).
    pub(crate) max_blocks: usize,
    /// Resolved `FIFI_CUDA_VMM` tri-state switch policy (default-off until promoted).
    pub(crate) switch_cfg: VmmSwitchConfig,
    /// Tenant / session epoch stamped onto initial mapped VMM chunks for cross-tenant isolation.
    pub(crate) tenant_epoch: u64,
}

/// Exact separation of logical, virtual, committed, mapped, occupied, stranded, quarantined, and
/// safely reclaimable physical backing quantities for an elastic [`GpuKvBlockPool`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct GpuKvElasticTelemetry {
    pub(crate) mode: GpuKvSlabBackingMode,
    pub(crate) layout: Kv8BtSlabLayout,
    pub(crate) chunk_bytes: usize,
    pub(crate) mapped_blocks: usize,
    pub(crate) max_blocks: usize,
    pub(crate) logical_capacity_bytes: u64,
    pub(crate) reserved_va_bytes: u64,
    pub(crate) vmm_committed_physical_bytes: u64,
    pub(crate) conventional_sidecar_bytes: u64,
    pub(crate) total_physical_bytes: u64,
    pub(crate) mapped_payload_bytes: u64,
    pub(crate) occupied_bytes: u64,
    pub(crate) stranded_bytes: u64,
    pub(crate) quarantined_bytes: u64,
    pub(crate) reclaimable_physical_bytes: u64,
    pub(crate) avoided_copy_bytes: u64,
    pub(crate) grow_ops: u64,
    pub(crate) shrink_ops: u64,
    pub(crate) evacuation_copies: u64,
    pub(crate) backing_generation: u64,
    pub(crate) fallback_decision: Option<VmmFallbackDecision>,
}

/// Outcome of an elastic tail contraction attempt on [`GpuKvBlockPool`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct GpuKvShrinkReport {
    pub(crate) old_blocks: usize,
    pub(crate) new_blocks: usize,
    pub(crate) evicted_prefix_blocks: usize,
    pub(crate) evacuated_live_blocks: usize,
    pub(crate) reclaimed_physical_bytes: u64,
    pub(crate) backing_generation: u64,
}

type EvacuationTargets = (Vec<u32>, Vec<u32>);

#[derive(Debug, Clone, Copy)]
struct CowTarget {
    logical_block: usize,
    old_phys: u32,
    preserve_tokens: usize,
}

#[derive(Debug, Clone, Copy)]
struct CowCopyStats {
    copied_blocks: u64,
    copied_tokens: usize,
}

#[derive(Debug, Clone, Copy)]
struct VmmSlabPlan {
    mode: GpuKvSlabBackingMode,
    chunk_bytes: usize,
    max_blocks: usize,
    code_head_va_bytes: usize,
    scale_head_va_bytes: usize,
    code_chunks_per_head: usize,
    scale_chunks_per_head: usize,
}

impl VmmSlabPlan {
    fn compute(
        mode: GpuKvSlabBackingMode,
        n_kv_head: usize,
        head_dim: usize,
        initial_blocks: usize,
        max_blocks: usize,
        chunk_bytes: usize,
        block_tokens: usize,
    ) -> Result<(Self, Kv8BtSlabShape), EngError> {
        if !mode.is_vmm() {
            return Err(EngError::BadRequest(
                "gpu_kv_pool: VmmSlabPlan requires a VMM backing mode".into(),
            ));
        }
        if !kv8_bt_valid_block_tokens(block_tokens) {
            return Err(EngError::BadRequest(format!(
                "gpu_kv_pool: unsupported block_tokens {block_tokens}"
            )));
        }
        if chunk_bytes == 0 || n_kv_head == 0 || head_dim == 0 || !head_dim.is_multiple_of(32) {
            return Err(EngError::BadRequest(
                "gpu_kv_pool: invalid VMM slab geometry or granularity".into(),
            ));
        }
        let max_bt_blocks = kv8_bt_max_blocks_for(block_tokens);
        if !(2..=max_bt_blocks).contains(&max_blocks) || !(2..=max_blocks).contains(&initial_blocks)
        {
            return Err(EngError::BadRequest(format!(
                "gpu_kv_pool: invalid VMM block bounds initial={initial_blocks}, max={max_blocks} (limit={max_bt_blocks})"
            )));
        }
        let code_block_per_head = block_tokens
            .checked_mul(head_dim)
            .ok_or_else(|| EngError::BadRequest("gpu_kv_pool: code block byte overflow".into()))?;
        let scale_block_per_head = block_tokens
            .checked_mul((head_dim / 32) * 2)
            .ok_or_else(|| EngError::BadRequest("gpu_kv_pool: scale block byte overflow".into()))?;
        match mode {
            GpuKvSlabBackingMode::Conventional => unreachable!(),
            GpuKvSlabBackingMode::VmmBlockMajorSlab { .. } => {
                let code_block_all =
                    n_kv_head.checked_mul(code_block_per_head).ok_or_else(|| {
                        EngError::BadRequest("gpu_kv_pool: code stride overflow".into())
                    })?;
                let scale_block_all =
                    n_kv_head.checked_mul(scale_block_per_head).ok_or_else(|| {
                        EngError::BadRequest("gpu_kv_pool: scale stride overflow".into())
                    })?;
                let code_va = max_blocks
                    .checked_mul(code_block_all)
                    .and_then(|b| b.checked_next_multiple_of(chunk_bytes))
                    .ok_or_else(|| EngError::BadRequest("gpu_kv_pool: code VA overflow".into()))?;
                let scale_va = max_blocks
                    .checked_mul(scale_block_all)
                    .and_then(|b| b.checked_next_multiple_of(chunk_bytes))
                    .ok_or_else(|| EngError::BadRequest("gpu_kv_pool: scale VA overflow".into()))?;
                let plan = Self {
                    mode,
                    chunk_bytes,
                    max_blocks,
                    code_head_va_bytes: code_va,
                    scale_head_va_bytes: scale_va,
                    code_chunks_per_head: code_va / chunk_bytes,
                    scale_chunks_per_head: scale_va / chunk_bytes,
                };
                let shape = Kv8BtSlabShape::block_major(n_kv_head, head_dim, initial_blocks)
                    .with_block_tokens(block_tokens);
                Ok((plan, shape))
            }
            GpuKvSlabBackingMode::VmmHeadMajorFixedVaStride { scale_vmm } => {
                let code_align = lcm_usize(chunk_bytes, code_block_per_head)?;
                let code_head_va = max_blocks
                    .checked_mul(code_block_per_head)
                    .and_then(|b| b.checked_next_multiple_of(code_align))
                    .ok_or_else(|| {
                        EngError::BadRequest("gpu_kv_pool: head-major code VA overflow".into())
                    })?;
                let code_stride_blocks = code_head_va / code_block_per_head;
                if code_stride_blocks > max_bt_blocks {
                    return Err(EngError::BadRequest(format!(
                        "gpu_kv_pool: head-major code stride {code_stride_blocks} exceeds max blocks {max_bt_blocks}"
                    )));
                }
                let (scale_head_va, scale_stride_blocks) = if scale_vmm {
                    let scale_align = lcm_usize(chunk_bytes, scale_block_per_head)?;
                    let va = max_blocks
                        .checked_mul(scale_block_per_head)
                        .and_then(|b| b.checked_next_multiple_of(scale_align))
                        .ok_or_else(|| {
                            EngError::BadRequest("gpu_kv_pool: head-major scale VA overflow".into())
                        })?;
                    let sb = va / scale_block_per_head;
                    if sb > max_bt_blocks {
                        return Err(EngError::BadRequest(format!(
                            "gpu_kv_pool: head-major scale stride {sb} exceeds max blocks {max_bt_blocks}"
                        )));
                    }
                    (va, sb)
                } else {
                    let va = max_blocks
                        .checked_mul(scale_block_per_head)
                        .ok_or_else(|| {
                            EngError::BadRequest("gpu_kv_pool: fixed scale byte overflow".into())
                        })?;
                    (va, max_blocks)
                };
                let plan = Self {
                    mode,
                    chunk_bytes,
                    max_blocks,
                    code_head_va_bytes: code_head_va,
                    scale_head_va_bytes: scale_head_va,
                    code_chunks_per_head: code_head_va / chunk_bytes,
                    scale_chunks_per_head: if scale_vmm {
                        scale_head_va / chunk_bytes
                    } else {
                        0
                    },
                };
                let shape = Kv8BtSlabShape::head_major_strided(
                    n_kv_head,
                    head_dim,
                    initial_blocks,
                    code_stride_blocks,
                    scale_stride_blocks,
                )
                .with_block_tokens(block_tokens);
                Ok((plan, shape))
            }
        }
    }

    fn code_reserve_bytes(&self, n_kv_head: usize) -> Result<usize, EngError> {
        match self.mode {
            GpuKvSlabBackingMode::VmmBlockMajorSlab { .. } => Ok(self.code_head_va_bytes),
            GpuKvSlabBackingMode::VmmHeadMajorFixedVaStride { .. } => n_kv_head
                .checked_mul(self.code_head_va_bytes)
                .ok_or_else(|| EngError::BadRequest("gpu_kv_pool: code VA total overflow".into())),
            GpuKvSlabBackingMode::Conventional => Ok(0),
        }
    }

    fn scale_reserve_bytes(&self, n_kv_head: usize) -> Result<usize, EngError> {
        match self.mode {
            GpuKvSlabBackingMode::VmmBlockMajorSlab { .. } => Ok(self.scale_head_va_bytes),
            GpuKvSlabBackingMode::VmmHeadMajorFixedVaStride { .. } => n_kv_head
                .checked_mul(self.scale_head_va_bytes)
                .ok_or_else(|| EngError::BadRequest("gpu_kv_pool: scale VA total overflow".into())),
            GpuKvSlabBackingMode::Conventional => Ok(0),
        }
    }

    fn conventional_scale_bytes_per_plane(&self, shape: Kv8BtSlabShape) -> usize {
        if self.mode.scale_vmm() {
            return 0;
        }
        let scale_block_per_head = shape.block_tokens * (shape.head_dim / 32) * 2;
        shape.n_kv_head * self.max_blocks * scale_block_per_head
    }

    fn code_chunks_for_blocks(&self, shape: Kv8BtSlabShape, blocks: usize) -> usize {
        match self.mode {
            GpuKvSlabBackingMode::VmmBlockMajorSlab { .. } => {
                let bytes = blocks * shape.n_kv_head * shape.block_tokens * shape.head_dim;
                bytes.div_ceil(self.chunk_bytes)
            }
            GpuKvSlabBackingMode::VmmHeadMajorFixedVaStride { .. } => {
                let per_head_bytes = blocks * shape.block_tokens * shape.head_dim;
                per_head_bytes.div_ceil(self.chunk_bytes)
            }
            GpuKvSlabBackingMode::Conventional => 0,
        }
    }

    fn scale_chunks_for_blocks(&self, shape: Kv8BtSlabShape, blocks: usize) -> usize {
        if !self.mode.scale_vmm() {
            return 0;
        }
        let scale_unit = (shape.head_dim / 32) * 2;
        match self.mode {
            GpuKvSlabBackingMode::VmmBlockMajorSlab { .. } => {
                let bytes = blocks * shape.n_kv_head * shape.block_tokens * scale_unit;
                bytes.div_ceil(self.chunk_bytes)
            }
            GpuKvSlabBackingMode::VmmHeadMajorFixedVaStride { .. } => {
                let per_head_bytes = blocks * shape.block_tokens * scale_unit;
                per_head_bytes.div_ceil(self.chunk_bytes)
            }
            GpuKvSlabBackingMode::Conventional => 0,
        }
    }

    fn delta_chunk_indices(
        &self,
        shape: Kv8BtSlabShape,
        lo: usize,
        hi: usize,
        chunks_per_head: usize,
    ) -> Vec<usize> {
        if hi <= lo {
            return Vec::new();
        }
        match self.mode {
            GpuKvSlabBackingMode::VmmBlockMajorSlab { .. } => (lo..hi).collect(),
            GpuKvSlabBackingMode::VmmHeadMajorFixedVaStride { .. } => {
                let mut out = Vec::with_capacity(shape.n_kv_head * (hi - lo));
                for h in 0..shape.n_kv_head {
                    let base = h * chunks_per_head;
                    for c in lo..hi {
                        out.push(base + c);
                    }
                }
                out
            }
            GpuKvSlabBackingMode::Conventional => Vec::new(),
        }
    }

    fn delta_code_chunk_indices(
        &self,
        shape: Kv8BtSlabShape,
        lo_blocks: usize,
        hi_blocks: usize,
    ) -> Vec<usize> {
        let lo = self.code_chunks_for_blocks(shape, lo_blocks);
        let hi = self.code_chunks_for_blocks(shape, hi_blocks);
        self.delta_chunk_indices(shape, lo, hi, self.code_chunks_per_head)
    }

    fn delta_scale_chunk_indices(
        &self,
        shape: Kv8BtSlabShape,
        lo_blocks: usize,
        hi_blocks: usize,
    ) -> Vec<usize> {
        if !self.mode.scale_vmm() {
            return Vec::new();
        }
        let lo = self.scale_chunks_for_blocks(shape, lo_blocks);
        let hi = self.scale_chunks_for_blocks(shape, hi_blocks);
        self.delta_chunk_indices(shape, lo, hi, self.scale_chunks_per_head)
    }

    /// Rounds `target_blocks` upward to the largest block boundary fitting the same retained
    /// physical code chunks. This avoids evacuating live blocks from a chunk that must remain
    /// physically mapped.
    fn aligned_shrink_boundary(&self, shape: Kv8BtSlabShape, target_blocks: usize) -> usize {
        let clamped = target_blocks.clamp(2, shape.total_blocks);
        let keep_chunks = self.code_chunks_for_blocks(shape, clamped);
        let block_bytes = match self.mode {
            GpuKvSlabBackingMode::VmmBlockMajorSlab { .. } => {
                shape.n_kv_head * shape.block_tokens * shape.head_dim
            }
            GpuKvSlabBackingMode::VmmHeadMajorFixedVaStride { .. } => {
                shape.block_tokens * shape.head_dim
            }
            GpuKvSlabBackingMode::Conventional => return shape.total_blocks,
        };
        let max_in_kept = keep_chunks
            .saturating_mul(self.chunk_bytes)
            .checked_div(block_bytes)
            .unwrap_or(clamped);
        max_in_kept.max(clamped).min(shape.total_blocks)
    }
}

/// Active backing-lifetime lease guard for one [`GpuKvLayerSlab`].
///
/// For conventional slabs this holds zero locks and performs zero syscalls. For VMM slabs this
/// holds authoritative [`VmmBackingLease`] guards across kernel submission and records reusable
/// per-stream [`DeviceEvent`] completion fences via [`Self::finish_on`] before releasing them.
#[must_use = "call finish_on(ctx, stream) after enqueuing work on a leased layer slab"]
pub(crate) struct LeasedLayerSlab<'a> {
    slab: &'a GpuKvLayerSlab,
    k_codes_lease: Option<VmmBackingLease>,
    k_scales_lease: Option<VmmBackingLease>,
    v_codes_lease: Option<VmmBackingLease>,
    v_scales_lease: Option<VmmBackingLease>,
}

impl<'a> LeasedLayerSlab<'a> {
    pub(crate) fn slab(&self) -> Result<Kv8BtSlab<'_>, EngError> {
        let shape = self.slab.shape;
        let code_span = shape.code_span_bytes();
        let scale_span = shape.scale_span_bytes();
        Ok(Kv8BtSlab {
            shape,
            k_codes: self.slab.k_codes.range_or_leased(
                self.k_codes_lease.as_ref(),
                0,
                code_span,
            )?,
            k_scales: self.slab.k_scales.range_or_leased(
                self.k_scales_lease.as_ref(),
                0,
                scale_span,
            )?,
            v_codes: self.slab.v_codes.range_or_leased(
                self.v_codes_lease.as_ref(),
                0,
                code_span,
            )?,
            v_scales: self.slab.v_scales.range_or_leased(
                self.v_scales_lease.as_ref(),
                0,
                scale_span,
            )?,
        })
    }

    fn plane_buffers_with_leases(
        &self,
    ) -> [(&DeviceBuffer, Option<&VmmBackingLease>, bool, usize); 4] {
        let head = self.slab.shape.head_dim;
        [
            (&self.slab.k_codes, self.k_codes_lease.as_ref(), false, head),
            (
                &self.slab.k_scales,
                self.k_scales_lease.as_ref(),
                true,
                (head / 32) * 2,
            ),
            (&self.slab.v_codes, self.v_codes_lease.as_ref(), false, head),
            (
                &self.slab.v_scales,
                self.v_scales_lease.as_ref(),
                true,
                (head / 32) * 2,
            ),
        ]
    }

    /// Records capture-aware per-stream completion fences for every active VMM lease, then
    /// releases all leases.
    pub(crate) fn finish_on(
        self,
        ctx: &CudaContext,
        stream: &DeviceStream,
    ) -> Result<(), EngError> {
        let mut first_err: Option<EngError> = None;
        let mut record = |buf: &DeviceBuffer, lease: &Option<VmmBackingLease>| {
            if let (Some(vmm), Some(l)) = (buf.vmm(), lease.as_ref())
                && let Err(err) = vmm.record_lease_fence_if_not_capturing(ctx, l, stream)
                && first_err.is_none()
            {
                first_err = Some(err);
            }
        };
        record(&self.slab.k_codes, &self.k_codes_lease);
        record(&self.slab.k_scales, &self.k_scales_lease);
        record(&self.slab.v_codes, &self.v_codes_lease);
        record(&self.slab.v_scales, &self.v_scales_lease);
        drop(self);
        if let Some(err) = first_err {
            return Err(err);
        }
        Ok(())
    }
}

/// GPU KV8 slab for one full-attention layer (conventional or elastic CUDA VMM).
pub(crate) struct GpuKvLayerSlab {
    shape: Kv8BtSlabShape,
    vmm_plan: Option<VmmSlabPlan>,
    k_codes: DeviceBuffer,
    k_scales: DeviceBuffer,
    v_codes: DeviceBuffer,
    v_scales: DeviceBuffer,
}

impl GpuKvLayerSlab {
    pub(crate) fn allocate(ctx: &CudaContext, shape: Kv8BtSlabShape) -> Result<Self, EngError> {
        let code_bytes = shape.code_span_bytes();
        let scale_bytes = shape.scale_span_bytes();
        let k_codes = ctx.allocate(code_bytes)?;
        let k_scales = ctx.allocate(scale_bytes)?;
        let v_codes = ctx.allocate(code_bytes)?;
        let v_scales = ctx.allocate(scale_bytes)?;
        Ok(Self {
            shape,
            vmm_plan: None,
            k_codes,
            k_scales,
            v_codes,
            v_scales,
        })
    }

    fn reserve_vmm(
        ctx: &CudaContext,
        hooks: &ResourceLedgerVmmHooks,
        shape: Kv8BtSlabShape,
        plan: VmmSlabPlan,
    ) -> Result<Self, EngError> {
        let code_va = plan.code_reserve_bytes(shape.n_kv_head)?;
        let k_codes = ctx.allocate_vmm_reserved(hooks.clone(), code_va, Some(plan.chunk_bytes))?;
        let v_codes = ctx.allocate_vmm_reserved(hooks.clone(), code_va, Some(plan.chunk_bytes))?;
        let (k_scales, v_scales) = if plan.mode.scale_vmm() {
            let scale_va = plan.scale_reserve_bytes(shape.n_kv_head)?;
            (
                ctx.allocate_vmm_reserved(hooks.clone(), scale_va, Some(plan.chunk_bytes))?,
                ctx.allocate_vmm_reserved(hooks.clone(), scale_va, Some(plan.chunk_bytes))?,
            )
        } else {
            let conv_bytes = plan.conventional_scale_bytes_per_plane(shape);
            (ctx.allocate(conv_bytes)?, ctx.allocate(conv_bytes)?)
        };
        Ok(Self {
            shape,
            vmm_plan: Some(plan),
            k_codes,
            k_scales,
            v_codes,
            v_scales,
        })
    }

    fn acquire_plane_lease(
        buf: &DeviceBuffer,
        shape: Kv8BtSlabShape,
        plan: VmmSlabPlan,
        is_scale: bool,
    ) -> Result<Option<VmmBackingLease>, EngError> {
        let Some(vmm) = buf.vmm() else {
            return Ok(None);
        };
        let backing_gen = vmm.backing_generation();
        let lease = match plan.mode {
            GpuKvSlabBackingMode::VmmBlockMajorSlab { .. } => {
                let span = if is_scale {
                    shape.scale_span_bytes()
                } else {
                    shape.code_span_bytes()
                };
                vmm.acquire_lease(0..span, backing_gen)?
            }
            GpuKvSlabBackingMode::VmmHeadMajorFixedVaStride { .. } => {
                let (head_stride_bytes, unit) = if is_scale {
                    (plan.scale_head_va_bytes, (shape.head_dim / 32) * 2)
                } else {
                    (plan.code_head_va_bytes, shape.head_dim)
                };
                let mapped_per_head = shape.total_blocks * shape.block_tokens * unit;
                vmm.acquire_strided_lease(
                    shape.n_kv_head,
                    head_stride_bytes,
                    mapped_per_head,
                    backing_gen,
                )?
            }
            GpuKvSlabBackingMode::Conventional => return Ok(None),
        };
        Ok(Some(lease))
    }

    pub(crate) fn acquire_leased(&self) -> Result<LeasedLayerSlab<'_>, EngError> {
        let Some(plan) = self.vmm_plan else {
            return Ok(LeasedLayerSlab {
                slab: self,
                k_codes_lease: None,
                k_scales_lease: None,
                v_codes_lease: None,
                v_scales_lease: None,
            });
        };
        let k_codes_lease = Self::acquire_plane_lease(&self.k_codes, self.shape, plan, false)?;
        let k_scales_lease = Self::acquire_plane_lease(&self.k_scales, self.shape, plan, true)?;
        let v_codes_lease = Self::acquire_plane_lease(&self.v_codes, self.shape, plan, false)?;
        let v_scales_lease = Self::acquire_plane_lease(&self.v_scales, self.shape, plan, true)?;
        Ok(LeasedLayerSlab {
            slab: self,
            k_codes_lease,
            k_scales_lease,
            v_codes_lease,
            v_scales_lease,
        })
    }

    pub(crate) fn as_slab(&self) -> Result<Kv8BtSlab<'_>, EngError> {
        if self.vmm_plan.is_some() {
            return Err(EngError::BadRequest(
                "gpu_kv_pool: VMM-backed slab requires acquire_layer_slab / with_leased_layer_slab"
                    .into(),
            ));
        }
        Ok(Kv8BtSlab {
            shape: self.shape,
            k_codes: self.k_codes.range(0, self.shape.code_span_bytes())?,
            k_scales: self.k_scales.range(0, self.shape.scale_span_bytes())?,
            v_codes: self.v_codes.range(0, self.shape.code_span_bytes())?,
            v_scales: self.v_scales.range(0, self.shape.scale_span_bytes())?,
        })
    }

    pub(crate) fn vram_bytes(&self) -> usize {
        self.k_codes.physical_device_bytes()
            + self.k_scales.physical_device_bytes()
            + self.v_codes.physical_device_bytes()
            + self.v_scales.physical_device_bytes()
    }

    pub(crate) fn reserved_va_bytes(&self) -> usize {
        self.k_codes.reserved_va_bytes()
            + self.k_scales.reserved_va_bytes()
            + self.v_codes.reserved_va_bytes()
            + self.v_scales.reserved_va_bytes()
    }

    fn vmm_committed_bytes(&self) -> u64 {
        let mut total = 0u64;
        for b in [&self.k_codes, &self.k_scales, &self.v_codes, &self.v_scales] {
            if let Some(vmm) = b.vmm() {
                total = total.saturating_add(vmm.accounting().committed_physical_bytes);
            }
        }
        total
    }

    fn conventional_sidecar_bytes(&self) -> u64 {
        let mut total = 0u64;
        for b in [&self.k_codes, &self.k_scales, &self.v_codes, &self.v_scales] {
            if b.vmm().is_none() {
                total = total.saturating_add(b.physical_device_bytes() as u64);
            }
        }
        total
    }

    fn quarantined_bytes(&self) -> u64 {
        let mut total = 0u64;
        for b in [&self.k_codes, &self.k_scales, &self.v_codes, &self.v_scales] {
            if let Some(vmm) = b.vmm() {
                total = total.saturating_add(vmm.accounting().quarantined_bytes);
            }
        }
        total
    }

    fn is_poisoned(&self) -> bool {
        [&self.k_codes, &self.k_scales, &self.v_codes, &self.v_scales]
            .into_iter()
            .any(|b| b.vmm().is_some_and(|v| v.is_poisoned()))
    }

    fn plane_buffers_with_kind(&self) -> [(&DeviceBuffer, bool, usize); 4] {
        let head = self.shape.head_dim;
        [
            (&self.k_codes, false, head),
            (&self.k_scales, true, (head / 32) * 2),
            (&self.v_codes, false, head),
            (&self.v_scales, true, (head / 32) * 2),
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
    /// Reusable host staging buffer (`max_blocks * 4` bytes) for zero-allocation in-place
    /// `device_table` updates.
    host_table_bytes: Vec<u8>,
    /// High-water number of entries currently populated (non-null) in `device_table`, allowing
    /// resets and short attaches to patch only `[0..dirty_end]` instead of the full `max_blocks`.
    uploaded_len: usize,
    max_blocks: usize,
    block_tokens: usize,
    token_len: usize,
    shared_prefix_blocks: usize,
    /// Private physical blocks reserved in `GpuKvBlockPool::reserved_private_blocks` for this
    /// sequence's active request (shrunk by `shared_prefix_blocks` on GPU prefix attach, cleared
    /// on reset/drop). Prevents over-admitting cold unshared bursts into mid-prefill OOM.
    reserved_private_blocks: usize,
    /// Number of logical blocks in `host_blocks` currently evicted to cold tiers (`NULL_BLOCK`). At
    /// `0`, every logical block `0..host_blocks.len()` is hot in `GpuKvBlockPool` VRAM. CUDA Graph
    /// / fast block-table attention then applies directly.
    cold_block_count: usize,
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
        if len > self.host_blocks.len().saturating_mul(self.block_tokens) {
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

    pub(crate) fn cold_block_count(&self) -> usize {
        self.cold_block_count
    }

    pub(crate) fn has_cold_blocks(&self) -> bool {
        self.cold_block_count > 0
    }

    pub(crate) fn hot_block_count(&self) -> usize {
        self.host_blocks.len().saturating_sub(self.cold_block_count)
    }

    pub(crate) fn is_block_hot(&self, logical_block: usize) -> bool {
        self.host_blocks
            .get(logical_block)
            .is_some_and(|&phys| phys != NULL_BLOCK)
    }

    pub(crate) fn device_table_range(&self) -> Result<DeviceRange<'_>, EngError> {
        self.device_table.range(0, self.max_blocks * 4)
    }

    #[cfg(test)]
    pub(crate) fn read_device_table_u32(
        &self,
        stream: &DeviceStream,
    ) -> Result<Vec<u32>, EngError> {
        let mut raw = vec![0u8; self.max_blocks * 4];
        self.device_table.read_at(stream, 0, &mut raw)?;
        Ok(raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect())
    }

    fn upload_table_full(&mut self, stream: &DeviceStream) -> Result<(), EngError> {
        let active = self.host_blocks.len();
        for (i, &b) in self.host_blocks.iter().enumerate() {
            let off = i * 4;
            self.host_table_bytes[off..off + 4].copy_from_slice(&b.to_le_bytes());
        }
        for i in active..self.max_blocks {
            let off = i * 4;
            self.host_table_bytes[off..off + 4].copy_from_slice(&NULL_BLOCK.to_le_bytes());
        }
        self.device_table
            .write_at_enqueue(stream, 0, &self.host_table_bytes)?;
        self.uploaded_len = active;
        Ok(())
    }

    /// Uploads only the dirty prefix `[0..max(host_blocks.len(), uploaded_len)]` into the fixed-VA
    /// `device_table` without allocating a temporary host buffer.
    fn upload_table(&mut self, stream: &DeviceStream) -> Result<(), EngError> {
        let active = self.host_blocks.len();
        let dirty_end = active.max(self.uploaded_len).min(self.max_blocks);
        if dirty_end == 0 {
            return Ok(());
        }
        for (i, &b) in self.host_blocks.iter().enumerate() {
            let off = i * 4;
            self.host_table_bytes[off..off + 4].copy_from_slice(&b.to_le_bytes());
        }
        for i in active..dirty_end {
            let off = i * 4;
            self.host_table_bytes[off..off + 4].copy_from_slice(&NULL_BLOCK.to_le_bytes());
        }
        self.device_table
            .write_at_enqueue(stream, 0, &self.host_table_bytes[..dirty_end * 4])?;
        self.uploaded_len = active;
        Ok(())
    }

    /// Patches `[start_block..host_blocks.len()]` in-place in `device_table` and clears any stale
    /// trailing `[host_blocks.len()..uploaded_len]` slots to `NULL_BLOCK` with zero heap
    /// allocation, preserving the fixed CUDA Graph VA.
    fn upload_dirty_suffix(
        &mut self,
        stream: &DeviceStream,
        start_block: usize,
    ) -> Result<usize, EngError> {
        let active = self.host_blocks.len();
        let dirty_end = active.max(self.uploaded_len).min(self.max_blocks);
        let effective_start = if self.uploaded_len > active {
            start_block.min(active)
        } else {
            start_block
        };
        if effective_start >= dirty_end {
            return Ok(0);
        }
        for i in effective_start..active {
            let off = i * 4;
            self.host_table_bytes[off..off + 4].copy_from_slice(&self.host_blocks[i].to_le_bytes());
        }
        for i in active..dirty_end {
            let off = i * 4;
            self.host_table_bytes[off..off + 4].copy_from_slice(&NULL_BLOCK.to_le_bytes());
        }
        let byte_start = effective_start * 4;
        let byte_end = dirty_end * 4;
        self.device_table.write_at_enqueue(
            stream,
            byte_start,
            &self.host_table_bytes[byte_start..byte_end],
        )?;
        self.uploaded_len = active;
        Ok(dirty_end - effective_start)
    }

    /// Patches `[start_block..start_block + entries.len()]` in-place in `device_table` and clears
    /// any stale trailing `[active_len..uploaded_len]` slots to `NULL_BLOCK` using the reusable
    /// `host_table_bytes` buffer (zero heap allocation, fixed CUDA Graph VA).
    fn upload_dirty_patch(
        &mut self,
        stream: &DeviceStream,
        start_block: usize,
        entries: &[u32],
        active_len: usize,
    ) -> Result<(), EngError> {
        let end_entry = start_block.checked_add(entries.len()).ok_or_else(|| {
            EngError::BadRequest("gpu_kv_pool: dirty block-table range overflows".into())
        })?;
        if end_entry > active_len || active_len > self.max_blocks {
            return Err(EngError::BadRequest(format!(
                "gpu_kv_pool: dirty block-table end {end_entry} / active {active_len} > max_blocks {}",
                self.max_blocks
            )));
        }
        let dirty_end = active_len.max(self.uploaded_len).min(self.max_blocks);
        if entries.is_empty() && self.uploaded_len <= active_len {
            return Ok(());
        }
        let upload_start = if entries.is_empty() {
            active_len
        } else {
            start_block
        };
        for (i, &b) in entries.iter().enumerate() {
            let off = (start_block + i) * 4;
            self.host_table_bytes[off..off + 4].copy_from_slice(&b.to_le_bytes());
        }
        for i in active_len..dirty_end {
            let off = i * 4;
            self.host_table_bytes[off..off + 4].copy_from_slice(&NULL_BLOCK.to_le_bytes());
        }
        let byte_start = upload_start * 4;
        let byte_end = dirty_end * 4;
        self.device_table.write_at_enqueue(
            stream,
            byte_start,
            &self.host_table_bytes[byte_start..byte_end],
        )?;
        self.uploaded_len = active_len;
        Ok(())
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
    backing_mode: GpuKvSlabBackingMode,
    vmm_plan: Option<VmmSlabPlan>,
    vmm_hooks: Option<ResourceLedgerVmmHooks>,
    /// Authoritative [`ResourceLedger`] commitment for fixed conventional scale planes under VMM
    /// backing with `scale_vmm == false`. Drops release this commitment automatically.
    _fixed_scale_commitment: Option<CommittedAllocation>,
    fallback_decision: Option<VmmFallbackDecision>,
    backing_generation: u64,
    avoided_copy_bytes: u64,
    grow_ops: u64,
    shrink_ops: u64,
    evacuation_copies: u64,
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
    /// Reusable per-block owner counters for [`Self::verify_owner_pins`] (avoids per-snapshot
    /// allocations on the shared slab accounting boundary).
    owner_scratch: RefCell<Vec<[u32; 4]>>,
    /// Reusable prefix-cache pin observations for [`Self::verify_owner_pins`].
    cache_scratch: RefCell<Vec<u32>>,
    #[cfg(test)]
    injected_fault: Option<CowFaultStage>,
}

impl Drop for GpuKvBlockPool {
    fn drop(&mut self) {
        // Physical commitments belong to the buffers, but the pool owns the occupancy overlay.
        if let Some(hooks) = &self.vmm_hooks {
            hooks.ledger().remove_owner_overlay(hooks.owner());
        }
    }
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
        Self::new_with_block_tokens(
            ctx,
            num_layers,
            n_kv_head,
            head_dim,
            total_blocks,
            KV8_BT_BLOCK_TOKENS,
        )
    }

    /// Allocates `num_layers` physical KV8 slabs with `block_tokens` tokens per block
    /// (`{16, 32, 64, 128, 256}`, with block `0` reserved as `NULL_BLOCK`).
    pub(crate) fn new_with_block_tokens(
        ctx: &CudaContext,
        num_layers: usize,
        n_kv_head: usize,
        head_dim: usize,
        total_blocks: usize,
        block_tokens: usize,
    ) -> Result<Self, EngError> {
        if num_layers == 0 {
            return Err(EngError::BadRequest(
                "gpu_kv_pool: num_layers must be >= 1".into(),
            ));
        }
        if !kv8_bt_valid_block_tokens(block_tokens) {
            return Err(EngError::BadRequest(format!(
                "gpu_kv_pool: unsupported block_tokens {block_tokens}"
            )));
        }
        let shape = Kv8BtSlabShape::conventional(n_kv_head, head_dim, total_blocks)
            .with_block_tokens(block_tokens);
        let pool = PagedBlockPool::new(total_blocks)?;
        let mut layers = Vec::with_capacity(num_layers);
        for _ in 0..num_layers {
            layers.push(GpuKvLayerSlab::allocate(ctx, shape)?);
        }
        Ok(Self {
            shape,
            backing_mode: GpuKvSlabBackingMode::Conventional,
            vmm_plan: None,
            vmm_hooks: None,
            _fixed_scale_commitment: None,
            fallback_decision: None,
            backing_generation: 0,
            avoided_copy_bytes: 0,
            grow_ops: 0,
            shrink_ops: 0,
            evacuation_copies: 0,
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
            owner_scratch: RefCell::new(Vec::new()),
            cache_scratch: RefCell::new(Vec::new()),
            #[cfg(test)]
            injected_fault: None,
        })
    }

    /// Creates an elastic VMM-capable [`GpuKvBlockPool`] bound to authoritative
    /// [`ResourceLedgerVmmHooks`].
    ///
    /// Probes runtime VMM capability and allocation granularity and evaluates `cfg.switch_cfg` via
    /// [`decide_vmm_or_conventional`]. Falls back to conventional allocation and records the
    /// structured [`VmmFallbackDecision`]. That fallback runs for `FIFI_CUDA_VMM` off, `=0`
    /// rollback, or an unsupported active device.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new_elastic_vmm(
        ctx: &CudaContext,
        hooks: ResourceLedgerVmmHooks,
        num_layers: usize,
        n_kv_head: usize,
        head_dim: usize,
        initial_blocks: usize,
        cfg: GpuKvVmmConfig,
    ) -> Result<Self, EngError> {
        Self::new_elastic_vmm_with_block_tokens(
            ctx,
            hooks,
            num_layers,
            n_kv_head,
            head_dim,
            initial_blocks,
            KV8_BT_BLOCK_TOKENS,
            cfg,
        )
    }

    /// Creates an elastic VMM-capable [`GpuKvBlockPool`] with `block_tokens` tokens per block
    /// (`{16, 32, 64, 128, 256}`), bound to authoritative [`ResourceLedgerVmmHooks`].
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new_elastic_vmm_with_block_tokens(
        ctx: &CudaContext,
        hooks: ResourceLedgerVmmHooks,
        num_layers: usize,
        n_kv_head: usize,
        head_dim: usize,
        initial_blocks: usize,
        block_tokens: usize,
        cfg: GpuKvVmmConfig,
    ) -> Result<Self, EngError> {
        if num_layers == 0 {
            return Err(EngError::BadRequest(
                "gpu_kv_pool: num_layers must be >= 1".into(),
            ));
        }
        if !kv8_bt_valid_block_tokens(block_tokens) {
            return Err(EngError::BadRequest(format!(
                "gpu_kv_pool: unsupported block_tokens {block_tokens}"
            )));
        }
        let caps = ctx.probe_vmm();
        let probe_logical = cfg
            .max_blocks
            .max(initial_blocks)
            .saturating_mul(n_kv_head)
            .saturating_mul(block_tokens)
            .saturating_mul(head_dim)
            .max(1);
        let decision = decide_vmm_or_conventional(cfg.switch_cfg, &caps, probe_logical, None);
        if !cfg.mode.is_vmm() || !decision.is_vmm() {
            let mut conv = Self::new_with_block_tokens(
                ctx,
                num_layers,
                n_kv_head,
                head_dim,
                initial_blocks,
                block_tokens,
            )?;
            conv.fallback_decision = Some(decision);
            return Ok(conv);
        }
        let chunk_bytes = caps.recommended_granularity;
        let (plan, shape) = VmmSlabPlan::compute(
            cfg.mode,
            n_kv_head,
            head_dim,
            initial_blocks,
            cfg.max_blocks,
            chunk_bytes,
            block_tokens,
        )?;
        let pool = PagedBlockPool::new(initial_blocks)?;

        // If scale planes remain conventional fixed allocations (`scale_vmm == false`), admit
        // and commit their physical bytes through the same authoritative `ResourceLedger` before
        // touching GPU memory so physical accounting stays exact.
        let fixed_scale_res = if !plan.mode.scale_vmm() {
            let per_plane = plan.conventional_scale_bytes_per_plane(shape) as u64;
            let total_scale_bytes = per_plane
                .checked_mul(2)
                .and_then(|v| v.checked_mul(num_layers as u64))
                .ok_or_else(|| {
                    EngError::BadRequest("gpu_kv_pool: fixed scale ledger byte overflow".into())
                })?;
            Some(
                hooks
                    .ledger()
                    .try_reserve(
                        hooks.owner(),
                        hooks.domain(),
                        hooks.category(),
                        total_scale_bytes,
                    )
                    .map_err(|err| EngError::MemoryPlan(err.to_string()))?,
            )
        } else {
            None
        };

        let mut layers = Vec::with_capacity(num_layers);
        for _ in 0..num_layers {
            layers.push(GpuKvLayerSlab::reserve_vmm(ctx, &hooks, shape, plan)?);
        }
        let fixed_scale_commitment = fixed_scale_res.map(|res| res.commit());
        if !plan.mode.scale_vmm() {
            // Zero-initialize conventional fixed scale sidecars before publication so
            // cross-tenant hygiene matches VMM code planes and full-block tail evacuation
            // (`valid_tokens = shape.block_tokens`) never reads uninitialized tail slots.
            let conv_bytes = plan.conventional_scale_bytes_per_plane(shape);
            if conv_bytes > 0 {
                let zero_stream = ctx.stream()?;
                for layer in &layers {
                    layer.k_scales.zero_at(&zero_stream, 0, conv_bytes)?;
                    layer.v_scales.zero_at(&zero_stream, 0, conv_bytes)?;
                }
                zero_stream.synchronize()?;
            }
        }

        // Pre-reserve ONE aggregate VMM credit for all initial code (and optional scale) chunks
        // across all layers and subdivide without double-reservation.
        let code_chunks = plan.delta_code_chunk_indices(shape, 0, initial_blocks);
        let scale_chunks = plan.delta_scale_chunk_indices(shape, 0, initial_blocks);
        let chunks_per_layer = code_chunks
            .len()
            .saturating_mul(2)
            .saturating_add(scale_chunks.len().saturating_mul(2));
        let total_initial_bytes = (chunks_per_layer as u64)
            .checked_mul(num_layers as u64)
            .and_then(|c| c.checked_mul(chunk_bytes as u64))
            .ok_or_else(|| {
                EngError::MemoryPlan("gpu_kv_pool: initial VMM mapping byte count overflow".into())
            })?;
        let aggregate_credit = hooks.reserve_physical(total_initial_bytes)?;
        let mut subdivider = VmmCreditSubdivider::from_pre_reserved(&hooks, aggregate_credit);

        let never_cancel = || false;
        let mut mapped_ok: Vec<(usize, bool, bool, bool, bool)> = Vec::with_capacity(num_layers);
        for (layer_idx, layer) in layers.iter_mut().enumerate() {
            let mut flags = (false, false, false, false);
            let res: Result<(), EngError> = (|| {
                if !code_chunks.is_empty() {
                    layer
                        .k_codes
                        .vmm_mut()
                        .expect("VMM k_codes")
                        .map_chunk_list_pre_reserved(
                            &code_chunks,
                            cfg.tenant_epoch,
                            &mut subdivider,
                            &never_cancel,
                        )?;
                    flags.0 = true;
                    layer
                        .v_codes
                        .vmm_mut()
                        .expect("VMM v_codes")
                        .map_chunk_list_pre_reserved(
                            &code_chunks,
                            cfg.tenant_epoch,
                            &mut subdivider,
                            &never_cancel,
                        )?;
                    flags.1 = true;
                }
                if !scale_chunks.is_empty() {
                    layer
                        .k_scales
                        .vmm_mut()
                        .expect("VMM k_scales")
                        .map_chunk_list_pre_reserved(
                            &scale_chunks,
                            cfg.tenant_epoch,
                            &mut subdivider,
                            &never_cancel,
                        )?;
                    flags.2 = true;
                    layer
                        .v_scales
                        .vmm_mut()
                        .expect("VMM v_scales")
                        .map_chunk_list_pre_reserved(
                            &scale_chunks,
                            cfg.tenant_epoch,
                            &mut subdivider,
                            &never_cancel,
                        )?;
                    flags.3 = true;
                }
                Ok(())
            })();
            if let Err(err) = res {
                // Roll back partial layer flags and all prior layers before returning error;
                // dropping `subdivider` and `layers` releases remaining credits/VA cleanly.
                Self::rollback_layer_chunk_maps(
                    &mut layers,
                    layer_idx,
                    flags,
                    &mapped_ok,
                    &code_chunks,
                    &scale_chunks,
                );
                return Err(err);
            }
            mapped_ok.push((layer_idx, flags.0, flags.1, flags.2, flags.3));
        }
        drop(subdivider);

        let created = Self {
            shape,
            backing_mode: cfg.mode,
            vmm_plan: Some(plan),
            vmm_hooks: Some(hooks),
            _fixed_scale_commitment: fixed_scale_commitment,
            fallback_decision: Some(decision),
            backing_generation: 1,
            avoided_copy_bytes: 0,
            grow_ops: 0,
            shrink_ops: 0,
            evacuation_copies: 0,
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
            owner_scratch: RefCell::new(Vec::new()),
            cache_scratch: RefCell::new(Vec::new()),
            #[cfg(test)]
            injected_fault: None,
        };
        let repr = created.repr_desc(KvTransformMeta::NONE)?;
        let repr_bytes = repr.allocated_bytes_per_block()?;
        let pool_bytes = created.bytes_per_block();
        if repr_bytes != pool_bytes {
            return Err(EngError::BadRequest(format!(
                "gpu_kv_pool: Contract B KvBlockReprDesc bytes/block ({repr_bytes}) != pool ({pool_bytes})"
            )));
        }
        created.capacity_bounds(0).validate()?;
        Ok(created)
    }

    fn rollback_layer_chunk_maps(
        layers: &mut [GpuKvLayerSlab],
        failing_layer: usize,
        failing_flags: (bool, bool, bool, bool),
        prior_layers: &[(usize, bool, bool, bool, bool)],
        code_chunks: &[usize],
        scale_chunks: &[usize],
    ) {
        let never_cancel = || false;
        let unmap_one = |layer: &mut GpuKvLayerSlab, (kc, vc, ks, vs): (bool, bool, bool, bool)| {
            if vs && let Some(vmm) = layer.v_scales.vmm_mut() {
                let _ = vmm.unmap_chunk_list(scale_chunks, &never_cancel);
            }
            if ks && let Some(vmm) = layer.k_scales.vmm_mut() {
                let _ = vmm.unmap_chunk_list(scale_chunks, &never_cancel);
            }
            if vc && let Some(vmm) = layer.v_codes.vmm_mut() {
                let _ = vmm.unmap_chunk_list(code_chunks, &never_cancel);
            }
            if kc && let Some(vmm) = layer.k_codes.vmm_mut() {
                let _ = vmm.unmap_chunk_list(code_chunks, &never_cancel);
            }
        };
        if let Some(layer) = layers.get_mut(failing_layer) {
            unmap_one(layer, failing_flags);
        }
        for &(idx, kc, vc, ks, vs) in prior_layers.iter().rev() {
            if let Some(layer) = layers.get_mut(idx) {
                unmap_one(layer, (kc, vc, ks, vs));
            }
        }
    }

    pub(crate) fn backing_mode(&self) -> GpuKvSlabBackingMode {
        self.backing_mode
    }

    pub(crate) fn is_vmm(&self) -> bool {
        self.vmm_plan.is_some()
    }

    pub(crate) fn max_blocks(&self) -> usize {
        self.vmm_plan
            .map_or(self.shape.total_blocks, |p| p.max_blocks)
    }

    pub(crate) fn backing_generation(&self) -> u64 {
        self.backing_generation
    }

    pub(crate) fn fallback_decision(&self) -> Option<VmmFallbackDecision> {
        self.fallback_decision
    }

    /// Acquires authoritative backing-lifetime leases for `layer`. Callers MUST invoke
    /// [`LeasedLayerSlab::finish_on`] after enqueuing device work.
    pub(crate) fn acquire_layer_slab(&self, layer: usize) -> Result<LeasedLayerSlab<'_>, EngError> {
        self.layers
            .get(layer)
            .ok_or_else(|| {
                EngError::BadRequest(format!("gpu_kv_pool: layer {layer} out of range"))
            })?
            .acquire_leased()
    }

    /// Executes `f` with a leased [`Kv8BtSlab`] for `layer`. Always records completion fences on
    /// `stream`, including after an error from `f` following partial enqueueing.
    pub(crate) fn with_leased_layer_slab<T>(
        &self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        layer: usize,
        f: impl FnOnce(Kv8BtSlab<'_>) -> Result<T, EngError>,
    ) -> Result<T, EngError> {
        let leased = self.acquire_layer_slab(layer)?;
        let res = match leased.slab() {
            Ok(slab) => f(slab),
            Err(err) => Err(err),
        };
        let fence_res = leased.finish_on(ctx, stream);
        let value = res?;
        fence_res?;
        Ok(value)
    }

    /// Acquires all layer VMM leases and records reusable per-stream completion fences after a
    /// CUDA Graph replay on `stream` (no-op for conventional slabs).
    pub(crate) fn record_graph_replay_fences(
        &self,
        ctx: &CudaContext,
        stream: &DeviceStream,
    ) -> Result<(), EngError> {
        if !self.is_vmm() {
            return Ok(());
        }
        for layer in &self.layers {
            let leased = layer.acquire_leased()?;
            leased.finish_on(ctx, stream)?;
        }
        Ok(())
    }

    /// Atomically grows mapped physical VMM capacity up to `new_mapped_blocks` across all layers
    /// with zero D2D copying of existing KV payloads and single aggregate credit pre-reservation.
    ///
    /// Leaves the pool, block tables, and `ResourceLedger` physical accounting unchanged on OOM,
    /// cancellation, or partial mapping failure. On a rollback handle release failure, retains
    /// conservative quarantine accounting.
    pub(crate) fn grow_blocks(
        &mut self,
        new_mapped_blocks: usize,
        tenant_epoch: u64,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<usize, EngError> {
        let (Some(plan), Some(hooks)) = (self.vmm_plan, self.vmm_hooks.as_ref()) else {
            return Err(EngError::BadRequest(
                "gpu_kv_pool::grow_blocks requires an elastic VMM-backed pool".into(),
            ));
        };
        if new_mapped_blocks <= self.shape.total_blocks {
            return Ok(0);
        }
        if new_mapped_blocks > plan.max_blocks {
            return Err(EngError::MemoryPlan(format!(
                "gpu_kv_pool::grow_blocks target {new_mapped_blocks} exceeds reserved ceiling {}",
                plan.max_blocks
            )));
        }
        if cancelled() {
            return Err(vmm_cancelled_error());
        }
        let old_blocks = self.shape.total_blocks;
        let code_chunks = plan.delta_code_chunk_indices(self.shape, old_blocks, new_mapped_blocks);
        let scale_chunks =
            plan.delta_scale_chunk_indices(self.shape, old_blocks, new_mapped_blocks);
        let chunks_per_layer = code_chunks
            .len()
            .saturating_mul(2)
            .saturating_add(scale_chunks.len().saturating_mul(2));
        let total_new_bytes = (chunks_per_layer as u64)
            .checked_mul(self.layers.len() as u64)
            .and_then(|c| c.checked_mul(plan.chunk_bytes as u64))
            .ok_or_else(|| {
                EngError::MemoryPlan("gpu_kv_pool::grow_blocks byte count overflow".into())
            })?;

        if total_new_bytes > 0 {
            let aggregate_credit = hooks.reserve_physical(total_new_bytes)?;
            let mut subdivider = VmmCreditSubdivider::from_pre_reserved(hooks, aggregate_credit);
            let mut mapped_ok: Vec<(usize, bool, bool, bool, bool)> =
                Vec::with_capacity(self.layers.len());
            for (layer_idx, layer) in self.layers.iter_mut().enumerate() {
                if cancelled() {
                    Self::rollback_layer_chunk_maps(
                        &mut self.layers,
                        layer_idx,
                        (false, false, false, false),
                        &mapped_ok,
                        &code_chunks,
                        &scale_chunks,
                    );
                    self.rollbacks_total = self.rollbacks_total.saturating_add(1);
                    self.backing_generation = self.backing_generation.saturating_add(1);
                    return Err(vmm_cancelled_error());
                }
                let mut flags = (false, false, false, false);
                let res: Result<(), EngError> = (|| {
                    if !code_chunks.is_empty() {
                        layer
                            .k_codes
                            .vmm_mut()
                            .expect("VMM k_codes")
                            .map_chunk_list_pre_reserved(
                                &code_chunks,
                                tenant_epoch,
                                &mut subdivider,
                                cancelled,
                            )?;
                        flags.0 = true;
                        layer
                            .v_codes
                            .vmm_mut()
                            .expect("VMM v_codes")
                            .map_chunk_list_pre_reserved(
                                &code_chunks,
                                tenant_epoch,
                                &mut subdivider,
                                cancelled,
                            )?;
                        flags.1 = true;
                    }
                    if !scale_chunks.is_empty() {
                        layer
                            .k_scales
                            .vmm_mut()
                            .expect("VMM k_scales")
                            .map_chunk_list_pre_reserved(
                                &scale_chunks,
                                tenant_epoch,
                                &mut subdivider,
                                cancelled,
                            )?;
                        flags.2 = true;
                        layer
                            .v_scales
                            .vmm_mut()
                            .expect("VMM v_scales")
                            .map_chunk_list_pre_reserved(
                                &scale_chunks,
                                tenant_epoch,
                                &mut subdivider,
                                cancelled,
                            )?;
                        flags.3 = true;
                    }
                    Ok(())
                })();
                if let Err(err) = res {
                    Self::rollback_layer_chunk_maps(
                        &mut self.layers,
                        layer_idx,
                        flags,
                        &mapped_ok,
                        &code_chunks,
                        &scale_chunks,
                    );
                    self.rollbacks_total = self.rollbacks_total.saturating_add(1);
                    self.backing_generation = self.backing_generation.saturating_add(1);
                    return Err(err);
                }
                mapped_ok.push((layer_idx, flags.0, flags.1, flags.2, flags.3));
            }
        }

        let added = self.pool.grow_capacity(new_mapped_blocks)?;
        self.shape.total_blocks = new_mapped_blocks;
        if self.shape.layout == Kv8BtSlabLayout::BlockMajor {
            self.shape.code_stride_blocks = new_mapped_blocks;
            self.shape.scale_stride_blocks = new_mapped_blocks;
        }
        for layer in &mut self.layers {
            layer.shape = self.shape;
        }
        // Conventional reallocation would have copied every existing occupied block across all
        // layers to a freshly allocated whole slab; VMM tail growth avoids that D2D copy.
        let occupied_blocks_preserved = self.pool.in_use_blocks();
        let avoided =
            (occupied_blocks_preserved as u64).saturating_mul(self.bytes_per_block() as u64);
        self.avoided_copy_bytes = self.avoided_copy_bytes.saturating_add(avoided);
        self.grow_ops = self.grow_ops.saturating_add(1);
        self.backing_generation = self.backing_generation.saturating_add(1);
        Ok(added)
    }

    /// Contracts mapped physical VMM capacity down to the chunk-aligned boundary covering
    /// `target_mapped_blocks`, preserving all live sequence blocks, shared-prefix radix-trie
    /// identities, CoW refcounts, and asynchronous reader fences.
    ///
    /// Steps:
    /// 1. Align `target_mapped_blocks` up to the retained physical chunk boundary to avoid wasted
    ///    evacuation inside a chunk that must remain mapped.
    /// 2. Refuse/defer for any active `DeferredUnpin` async fork fence.
    /// 3. Evict idle (`refcount == 1`) cached prefix leaves strictly `>= aligned_target`.
    /// 4. For any remaining live/shared blocks `>= aligned_target`, verify enough free low blocks
    ///    `< aligned_target` exist, evicting idle low prefix leaves only as needed. Copy each
    ///    block into a low slot via `kv8_bt_copy_block` under leased slabs and synchronize
    ///    `stream`. Atomically remap `PagedBlockPool`, `PrefixBlockCache`, and every affected
    ///    `GpuKvSequenceHandle` (`host_blocks` + `device_table` upload + sync).
    /// 5. Drain VMM reader fences and unmap/release tail VMM chunks across all layers. Shrink
    ///    `PagedBlockPool` and advance `backing_generation`, forcing CUDA Graph recapture.
    pub(crate) fn shrink_blocks(
        &mut self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        target_mapped_blocks: usize,
        live_handles: &mut [&mut GpuKvSequenceHandle],
        cancelled: &dyn Fn() -> bool,
    ) -> Result<GpuKvShrinkReport, EngError> {
        self.shrink_blocks_with_transient(
            ctx,
            stream,
            target_mapped_blocks,
            live_handles,
            &[],
            cancelled,
        )
    }

    /// [`Self::shrink_blocks`] variant that also names transient active-host staging block pins.
    /// The pool verifies transient blocks as known owners and never treats them as excess.
    /// Transient blocks in the tail scheduled for unmapping prevent contraction.
    pub(crate) fn shrink_blocks_with_transient(
        &mut self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        target_mapped_blocks: usize,
        live_handles: &mut [&mut GpuKvSequenceHandle],
        transient_blocks: &[u32],
        cancelled: &dyn Fn() -> bool,
    ) -> Result<GpuKvShrinkReport, EngError> {
        let Some(plan) = self.vmm_plan else {
            return Err(EngError::BadRequest(
                "gpu_kv_pool::shrink_blocks requires an elastic VMM-backed pool".into(),
            ));
        };
        let old_blocks = self.shape.total_blocks;
        let Some(effective_target) = self.resolve_shrink_target(
            plan,
            old_blocks,
            target_mapped_blocks,
            live_handles,
            transient_blocks,
            cancelled,
        )?
        else {
            return Ok(self.noop_shrink_report(old_blocks, 0, 0));
        };

        // Pre-validate VMM unmap readiness across every target plane BEFORE evicting prefix leaves,
        // evacuating live blocks, or mutating logical pool capacity (B3: prevents logical-before-
        // physical desync if an active backing lease, capture window, poison, or terminal state
        // would refuse unmap cleanly).
        let pre_code_chunks =
            plan.delta_code_chunk_indices(self.shape, effective_target, old_blocks);
        let pre_scale_chunks =
            plan.delta_scale_chunk_indices(self.shape, effective_target, old_blocks);
        self.check_vmm_unmap_readiness(&pre_code_chunks, &pre_scale_chunks)?;

        // Step 1: Evict idle cached prefix leaves strictly in the tail `[effective_target..old]`.
        let mut evicted_prefix_blocks = self.evict_tail_prefix_blocks(effective_target)?;

        // Step 2: Identify remaining live blocks in the tail and evacuate them into free low slots.
        let live_tail = self.pool.live_blocks_above(effective_target);
        let mut evacuated_live_blocks = 0usize;
        if !live_tail.is_empty() {
            // Check that every live tail block is accounted for by either `live_handles`,
            // `caches`, or `transient_blocks`; if there are unattached/unknown live pins we cannot
            // safely rewrite their block tables, so refuse contraction cleanly.
            if !self.tail_blocks_fully_accounted(&live_tail, live_handles, transient_blocks) {
                return Ok(self.noop_shrink_report(old_blocks, evicted_prefix_blocks, 0));
            }
            let Some((remaining_tail, dst_blocks)) = self.allocate_evacuation_targets(
                live_tail,
                effective_target,
                &mut evicted_prefix_blocks,
            )?
            else {
                return Ok(self.noop_shrink_report(old_blocks, evicted_prefix_blocks, 0));
            };
            if cancelled() {
                let _ = self.pool.release_all(&dst_blocks);
                return Err(vmm_cancelled_error());
            }
            self.copy_tail_blocks_to_targets(ctx, stream, &remaining_tail, &dst_blocks)?;
            self.rewrite_relocated_tail_refs(stream, live_handles, &remaining_tail, &dst_blocks)?;
            evacuated_live_blocks = remaining_tail.len();
            self.evacuation_copies = self
                .evacuation_copies
                .saturating_add(evacuated_live_blocks as u64);
        }

        if !self.pool.can_shrink_to(effective_target) {
            return Ok(self.noop_shrink_report(
                old_blocks,
                evicted_prefix_blocks,
                evacuated_live_blocks,
            ));
        }

        let reclaimed_physical_bytes =
            self.unmap_and_commit_shrink(stream, plan, effective_target, old_blocks)?;
        Ok(GpuKvShrinkReport {
            old_blocks,
            new_blocks: effective_target,
            evicted_prefix_blocks,
            evacuated_live_blocks,
            reclaimed_physical_bytes,
            backing_generation: self.backing_generation,
        })
    }

    fn noop_shrink_report(
        &self,
        old_blocks: usize,
        evicted_prefix_blocks: usize,
        evacuated_live_blocks: usize,
    ) -> GpuKvShrinkReport {
        GpuKvShrinkReport {
            old_blocks,
            new_blocks: old_blocks,
            evicted_prefix_blocks,
            evacuated_live_blocks,
            reclaimed_physical_bytes: 0,
            backing_generation: self.backing_generation,
        }
    }

    fn resolve_shrink_target(
        &self,
        plan: VmmSlabPlan,
        old_blocks: usize,
        target_mapped_blocks: usize,
        live_handles: &[&mut GpuKvSequenceHandle],
        transient_blocks: &[u32],
        cancelled: &dyn Fn() -> bool,
    ) -> Result<Option<usize>, EngError> {
        let aligned_target = plan.aligned_shrink_boundary(self.shape, target_mapped_blocks);
        if aligned_target >= old_blocks {
            return Ok(None);
        }
        if self.pool.pending_unpins() > 0 {
            // Active async fork fence may pin high blocks; defer contraction cleanly without
            // disrupting live sequences.
            return Ok(None);
        }
        if cancelled() {
            return Err(vmm_cancelled_error());
        }

        // Verify every live slab pin belongs to a known handle owner, prefix-cache pin, or
        // deferred-unpin fence before touching the backing. Unaccounted pins withhold contraction
        // so no block can be released while an unknown owner still references it.
        let mut owner_blocks = Vec::new();
        for handle in live_handles.iter() {
            owner_blocks.extend_from_slice(handle.host_blocks());
        }
        let Some(owner_pins) = self.verify_owner_pins(&owner_blocks, &[], transient_blocks) else {
            return Ok(None);
        };

        // Respect verified owner pins and committed private admission reservations so contraction
        // never undercuts live references or admitted requests.
        let min_for_commitments = self
            .reserved_private_blocks
            .saturating_add(self.active_shared_unique_blocks())
            .saturating_add(1)
            .max(owner_pins.live_blocks.saturating_add(1));
        let effective_target =
            plan.aligned_shrink_boundary(self.shape, aligned_target.max(min_for_commitments));
        if effective_target >= old_blocks
            || transient_blocks
                .iter()
                .any(|&block| block != NULL_BLOCK && block as usize >= effective_target)
        {
            return Ok(None);
        }
        Ok(Some(effective_target))
    }

    fn check_vmm_unmap_readiness(
        &self,
        code_chunks: &[usize],
        scale_chunks: &[usize],
    ) -> Result<(), EngError> {
        for layer in &self.layers {
            if !code_chunks.is_empty() {
                layer
                    .k_codes
                    .vmm()
                    .expect("VMM k_codes")
                    .check_unmap_ready()?;
                layer
                    .v_codes
                    .vmm()
                    .expect("VMM v_codes")
                    .check_unmap_ready()?;
            }
            if !scale_chunks.is_empty() {
                layer
                    .k_scales
                    .vmm()
                    .expect("VMM k_scales")
                    .check_unmap_ready()?;
                layer
                    .v_scales
                    .vmm()
                    .expect("VMM v_scales")
                    .check_unmap_ready()?;
            }
        }
        Ok(())
    }

    fn evict_tail_prefix_blocks(&mut self, effective_target: usize) -> Result<usize, EngError> {
        let mut evicted_prefix_blocks = 0usize;
        for cache in self.caches.values_mut() {
            evicted_prefix_blocks +=
                cache.evict_lru_above(&mut self.pool, effective_target as u32)?;
        }
        self.evictions_total = self
            .evictions_total
            .saturating_add(evicted_prefix_blocks as u64);
        Ok(evicted_prefix_blocks)
    }

    fn tail_blocks_fully_accounted(
        &self,
        live_tail: &[u32],
        live_handles: &[&mut GpuKvSequenceHandle],
        transient_blocks: &[u32],
    ) -> bool {
        for &old_pb in live_tail {
            let handle_refs: u32 = live_handles
                .iter()
                .map(|h| h.host_blocks.iter().filter(|&&b| b == old_pb).count() as u32)
                .sum();
            let cache_refs: u32 = self
                .caches
                .values()
                .filter(|c| c.contains_physical_block(old_pb))
                .count() as u32;
            let transient_refs = transient_blocks.iter().filter(|&&b| b == old_pb).count() as u32;
            let actual_rc = self.pool.refcount(old_pb).unwrap_or(0);
            if actual_rc
                > handle_refs
                    .saturating_add(cache_refs)
                    .saturating_add(transient_refs)
            {
                return false;
            }
        }
        true
    }

    fn allocate_evacuation_targets(
        &mut self,
        mut remaining_tail: Vec<u32>,
        effective_target: usize,
        evicted_prefix_blocks: &mut usize,
    ) -> Result<Option<EvacuationTargets>, EngError> {
        // Ensure enough free low blocks `< effective_target` exist (evicting idle low leaves
        // only when strictly required to relocate active tail blocks).
        if let Ok(dst_blocks) = self
            .pool
            .allocate_below(remaining_tail.len(), effective_target as u32)
        {
            return Ok(Some((remaining_tail, dst_blocks)));
        }
        // Evict idle prefix leaves across caches to free low slots.
        let need_total = self.pool.available_blocks() + remaining_tail.len();
        let extra_evicted = self.evict_lru(need_total)?;
        *evicted_prefix_blocks += extra_evicted;
        remaining_tail = self.pool.live_blocks_above(effective_target);
        match self
            .pool
            .allocate_below(remaining_tail.len(), effective_target as u32)
        {
            Ok(dst_blocks) => Ok(Some((remaining_tail, dst_blocks))),
            // Not enough free low blocks to evacuate; leave capacity unchanged.
            Err(_) => Ok(None),
        }
    }

    fn copy_tail_blocks_to_targets(
        &mut self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        remaining_tail: &[u32],
        dst_blocks: &[u32],
    ) -> Result<(), EngError> {
        // Queue full-block D2D copies across all layers under active VMM leases.
        for (&src_pb, &dst_pb) in remaining_tail.iter().zip(dst_blocks.iter()) {
            for layer_idx in 0..self.layers.len() {
                if let Err(err) = self.with_leased_layer_slab(ctx, stream, layer_idx, |slab| {
                    ctx.kv8_bt_copy_block(
                        stream,
                        Kv8BtCopyBlockCall {
                            slab,
                            src_block: src_pb,
                            dst_block: dst_pb,
                            valid_tokens: self.shape.block_tokens,
                        },
                    )
                }) {
                    let _ = self.pool.release_all(dst_blocks);
                    self.rollbacks_total = self.rollbacks_total.saturating_add(1);
                    return Err(err);
                }
            }
        }
        if !remaining_tail.is_empty()
            && let Err(err) = stream.synchronize()
        {
            let _ = self.pool.release_all(dst_blocks);
            self.rollbacks_total = self.rollbacks_total.saturating_add(1);
            return Err(err);
        }
        Ok(())
    }

    fn rollback_handle_tables(
        &mut self,
        stream: &DeviceStream,
        live_handles: &mut [&mut GpuKvSequenceHandle],
        touched_handles: Vec<(usize, Vec<u32>)>,
        dst_blocks: &[u32],
    ) {
        for (t_idx, old_vec) in touched_handles.into_iter().rev() {
            live_handles[t_idx].host_blocks = old_vec;
            let _ = live_handles[t_idx].upload_table(stream);
        }
        let _ = stream.synchronize();
        let _ = self.pool.release_all(dst_blocks);
        self.rollbacks_total = self.rollbacks_total.saturating_add(1);
    }

    fn rewrite_relocated_tail_refs(
        &mut self,
        stream: &DeviceStream,
        live_handles: &mut [&mut GpuKvSequenceHandle],
        remaining_tail: &[u32],
        dst_blocks: &[u32],
    ) -> Result<(), EngError> {
        // Atomically update every live sequence's host + device block tables BEFORE releasing
        // old tail blocks, rolling back cleanly if any H2D table upload fails.
        let remap_map: BTreeMap<u32, u32> = remaining_tail
            .iter()
            .copied()
            .zip(dst_blocks.iter().copied())
            .collect();
        let mut touched_handles: Vec<(usize, Vec<u32>)> = Vec::new();
        for idx in 0..live_handles.len() {
            if !live_handles[idx]
                .host_blocks
                .iter()
                .any(|b| remap_map.contains_key(b))
            {
                continue;
            }
            let prev = live_handles[idx].host_blocks.clone();
            for b in &mut live_handles[idx].host_blocks {
                if let Some(&new_pb) = remap_map.get(b) {
                    *b = new_pb;
                }
            }
            if let Err(err) = live_handles[idx].upload_table(stream) {
                live_handles[idx].host_blocks = prev;
                self.rollback_handle_tables(stream, live_handles, touched_handles, dst_blocks);
                return Err(err);
            }
            touched_handles.push((idx, prev));
        }
        if !touched_handles.is_empty()
            && let Err(err) = stream.synchronize()
        {
            self.rollback_handle_tables(stream, live_handles, touched_handles, dst_blocks);
            return Err(err);
        }

        // Commit trie remaps and refcount transfers (now guaranteed consistent with device
        // block tables).
        for (&src_pb, &dst_pb) in remaining_tail.iter().zip(dst_blocks.iter()) {
            for cache in self.caches.values_mut() {
                let _ = cache.remap_physical_block(src_pb, dst_pb)?;
            }
            self.pool.remap_live_block(src_pb, dst_pb)?;
        }
        Ok(())
    }

    fn unmap_vmm_pair(
        first_plane: &mut DeviceBuffer,
        second_plane: &mut DeviceBuffer,
        chunks: &[usize],
        labels: (&str, &str),
        first_err: &mut Option<EngError>,
    ) {
        if chunks.is_empty() {
            return;
        }
        let never_cancel = || false;
        for (plane, label) in [(first_plane, labels.0), (second_plane, labels.1)] {
            if let Err(err) = plane
                .vmm_mut()
                .expect(label)
                .unmap_chunk_list(chunks, &never_cancel)
            {
                first_err.get_or_insert(err);
            }
        }
    }

    fn unmap_vmm_tail_chunks(
        &mut self,
        code_chunks: &[usize],
        scale_chunks: &[usize],
    ) -> Result<(), EngError> {
        let mut first_err: Option<EngError> = None;
        for layer in &mut self.layers {
            Self::unmap_vmm_pair(
                &mut layer.k_codes,
                &mut layer.v_codes,
                code_chunks,
                ("VMM k_codes", "VMM v_codes"),
                &mut first_err,
            );
            Self::unmap_vmm_pair(
                &mut layer.k_scales,
                &mut layer.v_scales,
                scale_chunks,
                ("VMM k_scales", "VMM v_scales"),
                &mut first_err,
            );
        }
        if let Some(err) = first_err {
            return Err(err);
        }
        Ok(())
    }

    fn zero_conventional_scale_tail(
        &self,
        stream: &DeviceStream,
        plan: VmmSlabPlan,
        effective_target: usize,
        old_blocks: usize,
    ) -> Result<(), EngError> {
        // Sanitize reclaimed tail slots in conventional fixed scale sidecars so evicted
        // tenant metadata cannot linger across subsequent elastic regrow.
        let scale_block_per_head = self.shape.block_tokens * (self.shape.head_dim / 32) * 2;
        let tail_blocks = old_blocks - effective_target;
        match self.shape.layout {
            Kv8BtSlabLayout::BlockMajor => {
                let block_bytes = self.shape.n_kv_head * scale_block_per_head;
                let off = effective_target * block_bytes;
                let len = tail_blocks * block_bytes;
                if len == 0 {
                    return Ok(());
                }
                for layer in &self.layers {
                    layer.k_scales.zero_at(stream, off, len)?;
                    layer.v_scales.zero_at(stream, off, len)?;
                }
            }
            Kv8BtSlabLayout::HeadMajor => {
                let len = tail_blocks * scale_block_per_head;
                if len == 0 {
                    return Ok(());
                }
                for layer in &self.layers {
                    for h in 0..self.shape.n_kv_head {
                        let off =
                            h * plan.scale_head_va_bytes + effective_target * scale_block_per_head;
                        layer.k_scales.zero_at(stream, off, len)?;
                        layer.v_scales.zero_at(stream, off, len)?;
                    }
                }
            }
        }
        stream.synchronize()
    }

    fn unmap_and_commit_shrink(
        &mut self,
        stream: &DeviceStream,
        plan: VmmSlabPlan,
        effective_target: usize,
        old_blocks: usize,
    ) -> Result<u64, EngError> {
        // Step 3: Commit logical contraction before irreversible multi-layer physical unmap/release
        // (guaranteed zero live tail blocks and zero pending unpins above). If any layer encounters
        // a driver unmap/release failure, VmmBackingCore quarantines unresolved handles with
        // conservative physical accounting while `self.pool` and every `layer.shape` remain
        // consistent at `effective_target` so no future allocation can address tail blocks.
        let code_chunks = plan.delta_code_chunk_indices(self.shape, effective_target, old_blocks);
        let scale_chunks = plan.delta_scale_chunk_indices(self.shape, effective_target, old_blocks);
        self.check_vmm_unmap_readiness(&code_chunks, &scale_chunks)?;
        let before_phys = self.total_vram_bytes() as u64;
        let _ = self.pool.shrink_capacity(effective_target)?;
        self.shape.total_blocks = effective_target;
        if self.shape.layout == Kv8BtSlabLayout::BlockMajor {
            self.shape.code_stride_blocks = effective_target;
            self.shape.scale_stride_blocks = effective_target;
        }
        for layer in &mut self.layers {
            layer.shape = self.shape;
        }
        self.backing_generation = self.backing_generation.saturating_add(1);

        self.unmap_vmm_tail_chunks(&code_chunks, &scale_chunks)?;
        if !plan.mode.scale_vmm() && effective_target < old_blocks {
            self.zero_conventional_scale_tail(stream, plan, effective_target, old_blocks)?;
        }
        let after_phys = self.total_vram_bytes() as u64;
        self.shrink_ops = self.shrink_ops.saturating_add(1);
        Ok(before_phys.saturating_sub(after_phys))
    }

    /// Computes safely reclaimable physical tail bytes. Respects live sequence pins,
    /// committed private reservations, active `DeferredUnpin` fences, poisoned VMM
    /// states, and runtime-queried VMM chunk granularity. Never equates
    /// `backed - occupied` with reclaimable.
    pub(crate) fn safely_reclaimable_physical_bytes(&self) -> u64 {
        let Some(plan) = self.vmm_plan else {
            return 0;
        };
        if self.pool.pending_unpins() > 0 || self.layers.iter().any(GpuKvLayerSlab::is_poisoned) {
            return 0;
        }
        let evictable_blocks: usize = self
            .caches
            .values()
            .map(|c| c.evictable_blocks(&self.pool))
            .sum();
        let active_in_use = self.pool.in_use_blocks().saturating_sub(evictable_blocks);
        let min_keep_blocks = active_in_use
            .saturating_add(self.reserved_private_blocks)
            .saturating_add(1)
            .max(2);
        let aligned_keep = plan.aligned_shrink_boundary(self.shape, min_keep_blocks);
        if aligned_keep >= self.shape.total_blocks {
            return 0;
        }
        let code_chunks =
            plan.delta_code_chunk_indices(self.shape, aligned_keep, self.shape.total_blocks);
        let scale_chunks =
            plan.delta_scale_chunk_indices(self.shape, aligned_keep, self.shape.total_blocks);
        let chunks_per_layer = code_chunks
            .len()
            .saturating_mul(2)
            .saturating_add(scale_chunks.len().saturating_mul(2));
        (chunks_per_layer as u64)
            .saturating_mul(self.layers.len() as u64)
            .saturating_mul(plan.chunk_bytes as u64)
    }

    /// Returns a complete elastic backing telemetry snapshot. Separates logical capacity, VA
    /// reservation, committed physical backing, conventional sidecars, occupied bytes, granularity
    /// stranding, quarantined allocations, and safely reclaimable physical tail capacity.
    pub(crate) fn elastic_telemetry(&self) -> GpuKvElasticTelemetry {
        let max_blocks = self.max_blocks();
        let bytes_per_block = self.bytes_per_block() as u64;
        let logical_capacity_bytes = (max_blocks as u64).saturating_mul(bytes_per_block);
        let reserved_va_bytes: u64 = self
            .layers
            .iter()
            .map(|l| l.reserved_va_bytes() as u64)
            .sum();
        let vmm_committed_physical_bytes: u64 = self
            .layers
            .iter()
            .map(GpuKvLayerSlab::vmm_committed_bytes)
            .sum();
        let conventional_sidecar_bytes: u64 = self
            .layers
            .iter()
            .map(GpuKvLayerSlab::conventional_sidecar_bytes)
            .sum();
        let total_physical_bytes =
            vmm_committed_physical_bytes.saturating_add(conventional_sidecar_bytes);
        let mapped_payload_bytes = (self.shape.total_blocks as u64).saturating_mul(bytes_per_block);
        let occupied_bytes = (self.pool.in_use_blocks() as u64).saturating_mul(bytes_per_block);
        let quarantined_bytes: u64 = self
            .layers
            .iter()
            .map(GpuKvLayerSlab::quarantined_bytes)
            .sum();
        let healthy_physical = total_physical_bytes.saturating_sub(quarantined_bytes);
        // Stranded bytes represent physical granularity rounding + pre-allocated fixed-scale
        // overhang beyond the exact dense mapped payload for `shape.total_blocks`.
        let stranded_bytes = healthy_physical.saturating_sub(mapped_payload_bytes);
        GpuKvElasticTelemetry {
            mode: self.backing_mode,
            layout: self.shape.layout,
            chunk_bytes: self.vmm_plan.map_or(0, |p| p.chunk_bytes),
            mapped_blocks: self.shape.total_blocks,
            max_blocks,
            logical_capacity_bytes,
            reserved_va_bytes,
            vmm_committed_physical_bytes,
            conventional_sidecar_bytes,
            total_physical_bytes,
            mapped_payload_bytes,
            occupied_bytes,
            stranded_bytes,
            quarantined_bytes,
            reclaimable_physical_bytes: self.safely_reclaimable_physical_bytes(),
            avoided_copy_bytes: self.avoided_copy_bytes,
            grow_ops: self.grow_ops,
            shrink_ops: self.shrink_ops,
            evacuation_copies: self.evacuation_copies,
            backing_generation: self.backing_generation,
            fallback_decision: self.fallback_decision,
        }
    }

    /// Derives the authoritative Contract B [`KvBlockReprDesc`] describing this pool's physical
    /// representation (`Int8G32`, `block_tokens`, `HeadMajorFixedVaStride` vs
    /// `BlockMajorSlab`), consuming shared layout math rather than duplicating representation
    /// descriptors.
    pub(crate) fn repr_desc(
        &self,
        transform: KvTransformMeta,
    ) -> Result<KvBlockReprDesc, EngError> {
        let bt = self.shape.block_tokens;
        let pair = KvPlanePair::uniform(
            KvFormat::Int8 {
                group: 32,
                scale_bytes: 2,
            },
            transform,
        );
        let row = KvRowShape {
            heads_kv: u64::try_from(self.shape.n_kv_head).map_err(|_| {
                EngError::BadRequest("gpu_kv_pool: n_kv_head exceeds u64".to_owned())
            })?,
            head_dim: u64::try_from(self.shape.head_dim).map_err(|_| {
                EngError::BadRequest("gpu_kv_pool: head_dim exceeds u64".to_owned())
            })?,
        };
        let desc = KvBlockReprDesc::derive(pair, row, self.layers.len(), bt, 1)?;
        let addressing = match self.shape.layout {
            Kv8BtSlabLayout::HeadMajor => KvAddressingLayout::HeadMajorFixedVaStride {
                virtual_stride_rows: self.shape.code_stride_blocks.saturating_mul(bt),
            },
            Kv8BtSlabLayout::BlockMajor => KvAddressingLayout::BlockMajorSlab { block_tokens: bt },
        };
        desc.with_addressing(addressing)
    }

    /// Returns Contract B's authoritative five-field [`KvCapacityBounds`] separating logical
    /// capacity, physical backing capacity, addressing stride, kernel-visible mapped rows, and
    /// live occupied tokens.
    pub(crate) fn capacity_bounds(&self, live_tokens: usize) -> KvCapacityBounds {
        let bt = self.shape.block_tokens;
        let logical_capacity_tokens = self.max_blocks().saturating_sub(1).saturating_mul(bt);
        let mapped_rows = self.shape.total_blocks.saturating_sub(1).saturating_mul(bt);
        let address_stride_rows = match self.shape.layout {
            Kv8BtSlabLayout::HeadMajor => self.shape.code_stride_blocks.saturating_mul(bt),
            Kv8BtSlabLayout::BlockMajor => bt,
        };
        KvCapacityBounds {
            logical_capacity_tokens,
            physical_backing_tokens: mapped_rows,
            address_stride_rows,
            mapped_rows,
            live_tokens: live_tokens.min(mapped_rows),
        }
    }

    /// Builds a [`PooledKvVmmTelemetryInput`] ready for [`ResourceLedger::record_pooled_kv_vmm_telemetry`].
    pub(crate) fn vmm_telemetry_input(
        &self,
        recurrent_backed_bytes: u64,
        recurrent_logical_bytes: u64,
        recurrent_reclaimable_bytes: u64,
    ) -> Option<PooledKvVmmTelemetryInput> {
        let hooks = self.vmm_hooks.as_ref()?;
        let tel = self.elastic_telemetry();
        let shared_bytes = (self.active_shared_unique_blocks() as u64)
            .saturating_mul(self.bytes_per_block() as u64);
        let transient_peak_bytes = (self.pool.pending_unpin_block_count() as u64)
            .saturating_mul(self.bytes_per_block() as u64);
        Some(PooledKvVmmTelemetryInput {
            domain: hooks.domain(),
            owner: Some(hooks.owner()),
            logical_ceiling_bytes: tel.logical_capacity_bytes,
            occupied_bytes: tel.occupied_bytes,
            sidecar_bytes: tel.conventional_sidecar_bytes,
            padding_bytes: tel.stranded_bytes,
            shared_bytes,
            reclaimable_bytes: tel.reclaimable_physical_bytes,
            live_bytes: None,
            transient_peak_bytes,
            recurrent_backed_bytes,
            recurrent_logical_bytes,
            recurrent_reclaimable_bytes,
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
    /// Returns `EngError::MemoryPlan`, causing the worker to queue, for insufficient capacity to
    /// back `need_blocks` private blocks alongside other live sessions' reservations.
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
        per_pos * self.shape.block_tokens * self.layers.len()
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

    /// Verifies that every live physical block pin in the slab is accounted for by the named
    /// active/dormant/transient owners, prefix-cache pins, or deferred-unpin fences.
    ///
    /// Returns `None` for any unaccounted pin. Callers thus cannot publish a liveness or excess
    /// figure that ignores an unknown reference.
    pub(crate) fn verify_owner_pins(
        &self,
        active_blocks: &[u32],
        dormant_blocks: &[u32],
        transient_blocks: &[u32],
    ) -> Option<SharedSlabOwnerPins> {
        let mut cache_blocks = self.cache_scratch.borrow_mut();
        cache_blocks.clear();
        for cache in self.caches.values() {
            cache.for_each_cached_physical_block(&mut |block| cache_blocks.push(block));
        }
        let mut scratch = self.owner_scratch.borrow_mut();
        self.pool.verify_shared_owner_pins(
            active_blocks,
            dormant_blocks,
            transient_blocks,
            &cache_blocks,
            &mut scratch,
        )
    }

    fn ledger_summary_inner(
        &self,
        fixed_bytes_per_part: u64,
        owners: Option<(&[u32], &[u32], &[u32])>,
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
        let owner_pins = owners.and_then(|(active, dormant, transient)| {
            self.verify_owner_pins(active, dormant, transient)
        });
        crate::family::mem::resource_ledger::PooledKvBackingSummary::PagedCowPool {
            fixed_bytes_per_part,
            bytes_per_block: self.bytes_per_block() as u64,
            block_tokens: self.shape.block_tokens,
            slab_backed_bytes: self.total_vram_bytes() as u64,
            usable_blocks: self.pool.usable_blocks(),
            in_use_blocks: self.pool.in_use_blocks(),
            shared_blocks,
            logical_ref_blocks,
            evictable_blocks,
            pending_unpin_blocks,
            reserved_private_blocks: self.reserved_private_blocks,
            transient_cow_blocks: pending_unpin_blocks,
            active_owner_blocks: owner_pins.map(|p| p.active_owner_blocks),
            dormant_owner_blocks: owner_pins.map(|p| p.dormant_owner_blocks),
            owner_live_blocks: owner_pins.map(|p| p.live_blocks),
            cache_only_blocks: owner_pins.map(|p| p.cache_only_blocks),
        }
    }

    /// Captures an authoritative point-in-time [`PooledKvBackingSummary`] directly from physical
    /// slab allocations, refcounts, leaf-evictable prefix blocks, and pending unpin fences.
    /// Owner liveness remains absent until a caller names every active/dormant handle owner.
    pub(crate) fn ledger_summary(
        &self,
        fixed_bytes_per_part: u64,
    ) -> crate::family::mem::resource_ledger::PooledKvBackingSummary {
        self.ledger_summary_inner(fixed_bytes_per_part, None)
    }

    /// Captures a pooled backing summary whose live/active/dormant/cache-only block counts are
    /// verified against the named active CoW handles, dormant-recall handles, and transient
    /// active-host staging blocks. Shared physical blocks are counted once across all owners.
    pub(crate) fn ledger_summary_with_owner_blocks(
        &self,
        fixed_bytes_per_part: u64,
        active_blocks: &[u32],
        dormant_blocks: &[u32],
        transient_blocks: &[u32],
    ) -> crate::family::mem::resource_ledger::PooledKvBackingSummary {
        self.ledger_summary_inner(
            fixed_bytes_per_part,
            Some((active_blocks, dormant_blocks, transient_blocks)),
        )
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

    pub(crate) fn block_tokens(&self) -> usize {
        self.shape.block_tokens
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

    /// Effective usable block ceiling including lazy elastic VMM capacity on armed pools.
    pub(crate) fn effective_usable_blocks(&self) -> usize {
        if self.vmm_plan.is_some() {
            self.max_blocks().saturating_sub(1)
        } else {
            self.pool.usable_blocks()
        }
    }

    /// Physical blocks immediately available without evicting `warm_idle` sessions: free list
    /// blocks plus idle `PrefixBlockCache` chains (`refcount == 1`) plus unmapped elastic VMM
    /// growth headroom.
    pub(crate) fn reclaimable_blocks(&self) -> usize {
        let cache_reclaimable: usize = self
            .caches
            .values()
            .map(|c| c.reclaimable_blocks(&self.pool))
            .sum();
        let vmm_unmapped = if self.vmm_plan.is_some() {
            self.max_blocks().saturating_sub(self.shape.total_blocks)
        } else {
            0
        };
        self.pool
            .available_blocks()
            .saturating_add(cache_reclaimable)
            .saturating_add(vmm_unmapped)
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
        let mut handle = GpuKvSequenceHandle {
            namespace,
            host_blocks: Vec::new(),
            device_table,
            host_table_bytes: vec![0u8; max_blocks * 4],
            uploaded_len: 0,
            max_blocks,
            block_tokens: self.shape.block_tokens,
            token_len: 0,
            shared_prefix_blocks: 0,
            reserved_private_blocks: 0,
            cold_block_count: 0,
        };
        handle.upload_table_full(stream)?;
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
            self.pool.release_all_non_null(&seq.host_blocks)?;
            seq.host_blocks.clear();
        }
        self.reserved_private_blocks = self
            .reserved_private_blocks
            .saturating_sub(seq.reserved_private_blocks);
        seq.reserved_private_blocks = 0;
        seq.token_len = 0;
        seq.shared_prefix_blocks = 0;
        seq.cold_block_count = 0;
        seq.upload_table(stream)
    }

    /// Releases all block pins held by `seq` without dropping `seq.device_table` (used by RAII
    /// `Drop` guards on owning sequence wrappers).
    pub(crate) fn release_handle_blocks(
        &mut self,
        seq: &mut GpuKvSequenceHandle,
    ) -> Result<(), EngError> {
        if !seq.host_blocks.is_empty() {
            self.pool.release_all_non_null(&seq.host_blocks)?;
            seq.host_blocks.clear();
        }
        self.reserved_private_blocks = self
            .reserved_private_blocks
            .saturating_sub(seq.reserved_private_blocks);
        seq.reserved_private_blocks = 0;
        seq.token_len = 0;
        seq.shared_prefix_blocks = 0;
        seq.cold_block_count = 0;
        Ok(())
    }

    /// Resets `seq` in place and pins all matching full 128-token prefix blocks for `prefix_probe`
    /// up to `total_fed` tokens. Keeps `device_table` at its fixed address and allocates private
    /// physical blocks for any remaining uncached blocks up to `total_fed`.
    ///
    /// Supply at least `total_fed + 1` tokens in `prefix_probe` where available. An exact
    /// block-boundary `total_fed` then matches every full block under `leave_tail = 1`. Returns the
    /// number of full prefix tokens pinned directly on the GPU (`matched_blocks * 128`).
    pub(crate) fn attach_prefix_in_place(
        &mut self,
        stream: &DeviceStream,
        seq: &mut GpuKvSequenceHandle,
        prefix_probe: &[u32],
        total_fed: usize,
    ) -> Result<usize, EngError> {
        if !seq.host_blocks.is_empty() {
            self.pool.release_all_non_null(&seq.host_blocks)?;
            seq.host_blocks.clear();
        }
        seq.token_len = 0;
        seq.shared_prefix_blocks = 0;
        seq.cold_block_count = 0;
        if total_fed == 0 {
            seq.upload_table(stream)?;
            return Ok(0);
        }
        let bt = self.shape.block_tokens;
        let needed_blocks = total_fed.div_ceil(bt);
        if needed_blocks > seq.max_blocks {
            return Err(EngError::MemoryPlan(format!(
                "gpu_kv_pool: attach total_fed {total_fed} needs {needed_blocks} blocks > max_blocks {}",
                seq.max_blocks
            )));
        }
        let max_probe_len = (total_fed + 1).min(prefix_probe.len());
        let probe = &prefix_probe[..max_probe_len];
        let mut shared_blocks = if probe.len() > bt {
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
        let max_full = total_fed / bt;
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
        Ok(shared_count * bt)
    }

    /// Ensures every logical block covering `[start_pos, end_pos)` is mapped in `seq` and
    /// privately owned (`refcount == 1`), allocating fresh blocks or performing Copy-on-Write
    /// privatization of any shared block before mutation. Updates `seq.device_table` in place.
    ///
    /// Atomic on allocation failure. Allocates all required extension and CoW blocks
    /// before mutating `seq.host_blocks`, `seq.device_table`, or releasing any existing pins.
    /// Thus an OOM error leaves `seq` and the pool untouched.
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
        let need_blocks = last_pos / self.shape.block_tokens + 1;
        if need_blocks > seq.max_blocks {
            return Err(EngError::MemoryPlan(format!(
                "gpu_kv_pool: position {last_pos} exceeds sequence max_blocks {}",
                seq.max_blocks
            )));
        }
        let old_len = seq.host_blocks.len();
        let extend_count = need_blocks.saturating_sub(old_len);
        let cow_targets = self.collect_cow_targets(seq, start_pos, last_pos)?;
        let total_fresh = extend_count + cow_targets.len();
        if total_fresh == 0 {
            if seq.uploaded_len > old_len {
                seq.upload_dirty_patch(stream, old_len, &[], old_len)?;
            }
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

        #[cfg(test)]
        if self.injected_fault == Some(CowFaultStage::AfterAllocBeforeCopy) {
            self.injected_fault = None;
            self.rollback_cow_allocation(&fresh_all);
            return Err(EngError::Backend {
                operation: "gpu_kv_pool::ensure_writable_range",
                message: "injected fault after allocation before D2D copy".to_owned(),
            });
        }

        // Queue any required D2D partial-block copies before mutating `seq` or releasing old pins.
        let copy_stats = match self.copy_cow_partial_blocks(
            ctx,
            stream,
            &cow_targets,
            &fresh_all[extend_count..],
        ) {
            Ok(stats) => stats,
            Err(err) => {
                self.rollback_cow_allocation(&fresh_all);
                return Err(err);
            }
        };

        #[cfg(test)]
        if self.injected_fault == Some(CowFaultStage::AfterCopyBeforeTablePublish) {
            self.injected_fault = None;
            self.rollback_cow_allocation(&fresh_all);
            return Err(EngError::Backend {
                operation: "gpu_kv_pool::ensure_writable_range",
                message: "injected fault after D2D copy before device-table publication".to_owned(),
            });
        }

        // Upload table patches using reusable host staging (zero per-step Vec alloc);
        // roll back atomically if any H2D copy fails.
        let new_host =
            self.publish_writable_table(stream, seq, &cow_targets, &fresh_all, extend_count)?;
        self.commit_writable_range(seq, new_host, &cow_targets, copy_stats, end_pos)
    }

    fn rollback_cow_allocation(&mut self, fresh_all: &[u32]) {
        let _ = self.pool.release_all(fresh_all);
        self.rollbacks_total = self.rollbacks_total.saturating_add(1);
    }

    // Identify every existing block in `[first_block, last_block]` that is either cold
    // (`NULL_BLOCK`, requiring fresh private allocation if overwritten from offset 0) or
    // shared (`refcount > 1`, requiring CoW privatization).
    fn collect_cow_targets(
        &self,
        seq: &GpuKvSequenceHandle,
        start_pos: usize,
        last_pos: usize,
    ) -> Result<Vec<CowTarget>, EngError> {
        let old_len = seq.host_blocks.len();
        let bt = self.shape.block_tokens;
        let first_block = start_pos / bt;
        let last_block = last_pos / bt;
        let mut cow_targets = Vec::new();
        for b in first_block..old_len.min(last_block + 1) {
            let old_phys = seq.host_blocks[b];
            let preserve_tokens = if b == first_block { start_pos % bt } else { 0 };
            if old_phys == NULL_BLOCK {
                if preserve_tokens > 0 {
                    return Err(EngError::BadRequest(format!(
                        "gpu_kv_pool: logical block {b} is evicted (cold) and must be recalled \
                         before partial write at position {start_pos}"
                    )));
                }
                cow_targets.push(CowTarget {
                    logical_block: b,
                    old_phys: NULL_BLOCK,
                    preserve_tokens: 0,
                });
            } else if self.pool.refcount(old_phys).unwrap_or(0) > 1 {
                cow_targets.push(CowTarget {
                    logical_block: b,
                    old_phys,
                    preserve_tokens,
                });
            }
        }
        Ok(cow_targets)
    }

    fn copy_cow_partial_blocks(
        &self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        cow_targets: &[CowTarget],
        fresh_cow: &[u32],
    ) -> Result<CowCopyStats, EngError> {
        let mut copied_blocks = 0u64;
        let mut copied_tokens = 0usize;
        for (&target, &dst_phys) in cow_targets.iter().zip(fresh_cow.iter()) {
            if target.preserve_tokens == 0 {
                continue;
            }
            for layer_idx in 0..self.layers.len() {
                self.with_leased_layer_slab(ctx, stream, layer_idx, |slab| {
                    ctx.kv8_bt_copy_block(
                        stream,
                        Kv8BtCopyBlockCall {
                            slab,
                            src_block: target.old_phys,
                            dst_block: dst_phys,
                            valid_tokens: target.preserve_tokens,
                        },
                    )
                })?;
            }
            copied_blocks += 1;
            copied_tokens = copied_tokens.saturating_add(target.preserve_tokens);
        }
        if copied_blocks > 0 {
            stream.synchronize()?;
        }
        Ok(CowCopyStats {
            copied_blocks,
            copied_tokens,
        })
    }

    fn publish_writable_table(
        &mut self,
        stream: &DeviceStream,
        seq: &mut GpuKvSequenceHandle,
        cow_targets: &[CowTarget],
        fresh_all: &[u32],
        extend_count: usize,
    ) -> Result<Vec<u32>, EngError> {
        let old_len = seq.host_blocks.len();
        let fresh_ext = &fresh_all[..extend_count];
        let fresh_cow = &fresh_all[extend_count..];
        let mut new_host = seq.host_blocks.clone();
        new_host.extend_from_slice(fresh_ext);
        for (&target, &dst_phys) in cow_targets.iter().zip(fresh_cow.iter()) {
            new_host[target.logical_block] = dst_phys;
        }
        let upload_res = if cow_targets.is_empty() {
            // Fast path (normal append): patch newly appended suffix entries and clear any stale tail.
            seq.upload_dirty_patch(stream, old_len, fresh_ext, new_host.len())
        } else {
            // CoW privatization: upload the compact modified span `[min_b..new_host.len()]` and
            // clear any stale tail beyond `new_host.len()`.
            let min_b = cow_targets[0].logical_block;
            seq.upload_dirty_patch(stream, min_b, &new_host[min_b..], new_host.len())
        };
        if let Err(err) = upload_res {
            self.rollback_cow_allocation(fresh_all);
            return Err(err);
        }
        Ok(new_host)
    }

    // Commit state and release replaced shared block pins (skipping cold `NULL_BLOCK` entries).
    fn commit_writable_range(
        &mut self,
        seq: &mut GpuKvSequenceHandle,
        new_host: Vec<u32>,
        cow_targets: &[CowTarget],
        copy_stats: CowCopyStats,
        end_pos: usize,
    ) -> Result<(), EngError> {
        seq.host_blocks = new_host;
        for &target in cow_targets {
            if target.old_phys == NULL_BLOCK {
                seq.cold_block_count = seq.cold_block_count.saturating_sub(1);
            } else {
                self.pool.release(target.old_phys)?;
            }
            if target.logical_block < seq.shared_prefix_blocks {
                seq.shared_prefix_blocks = target.logical_block;
            }
        }
        let per_pos_all_layers = self.bytes_per_block() / self.shape.block_tokens;
        self.cow_copies_total = self
            .cow_copies_total
            .saturating_add(copy_stats.copied_blocks);
        self.cow_bytes_copied_total = self
            .cow_bytes_copied_total
            .saturating_add((copy_stats.copied_tokens * per_pos_all_layers) as u64);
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
        self.read_layer_snapshot_with(&mut DirectSink { stream, out }, layer, seq, fed)
    }

    /// [`Self::read_layer_snapshot`] with each contiguous run handed to `sink`, which copies it
    /// into host memory either at once or through a staged copy.
    pub(crate) fn read_layer_snapshot_with<'a>(
        &'a self,
        sink: &mut impl SnapshotSink<'a>,
        layer: usize,
        seq: &GpuKvSequenceHandle,
        fed: usize,
    ) -> Result<usize, EngError> {
        let slab = self.layers.get(layer).ok_or_else(|| {
            EngError::BadRequest(format!("gpu_kv_pool: layer {layer} out of range"))
        })?;
        if fed == 0 {
            return Ok(0);
        }
        let bt = self.shape.block_tokens;
        let need_blocks = fed.div_ceil(bt);
        if seq.host_blocks.len() < need_blocks {
            return Err(EngError::BadRequest(format!(
                "gpu_kv_pool: snapshot fed {fed} exceeds mapped blocks {}",
                seq.host_blocks.len()
            )));
        }
        let active = &seq.host_blocks[..need_blocks];
        if active.contains(&NULL_BLOCK) {
            return Err(EngError::BadRequest(
                "gpu_kv_pool: read_layer_snapshot encountered evicted (cold) block; use tiered export"
                    .into(),
            ));
        }
        for &p in active {
            if (p as usize) >= self.shape.total_blocks {
                return Err(EngError::BadRequest(format!(
                    "gpu_kv_pool: snapshot block {p} out of range (total_blocks={})",
                    self.shape.total_blocks
                )));
            }
        }
        let planes = slab.plane_buffers_with_kind();
        let expected_bytes = planes
            .iter()
            .try_fold(0usize, |acc, &(_, _, unit)| {
                fed.checked_mul(unit)
                    .and_then(|v| v.checked_mul(self.shape.n_kv_head))
                    .and_then(|v| acc.checked_add(v))
            })
            .ok_or_else(|| {
                EngError::BadRequest("gpu_kv_pool: snapshot byte length overflows".into())
            })?;
        let mut at = 0usize;
        for (buf, is_scale, unit) in planes {
            for kv_head in 0..self.shape.n_kv_head {
                let mut b = 0usize;
                while b < need_blocks {
                    let p0 = active[b] as usize;
                    let src_off = self.shape.plane_block_byte_offset(is_scale, kv_head, p0);
                    let mut run_bytes = (fed - b * bt).min(bt) * unit;
                    let mut run_end = b + 1;
                    // Coalesce consecutive physical blocks whose plane offsets form a single
                    // contiguous VRAM span (e.g., HeadMajor sequential runs).
                    while run_end < need_blocks {
                        let pn = active[run_end] as usize;
                        let next_off = self.shape.plane_block_byte_offset(is_scale, kv_head, pn);
                        if src_off.checked_add(run_bytes) != Some(next_off) {
                            break;
                        }
                        let blk_len = (fed - run_end * bt).min(bt);
                        run_bytes += blk_len * unit;
                        run_end += 1;
                    }
                    sink.device_run(buf, src_off, at, run_bytes)?;
                    at += run_bytes;
                    b = run_end;
                }
            }
        }
        if at != expected_bytes {
            return Err(EngError::Checkpoint(format!(
                "gpu_kv_pool: snapshot read {at} B, expected {expected_bytes} B"
            )));
        }
        Ok(at)
    }

    /// Reads positions `0..fed` of `layer` into canonical `StateSnapshot` layout, supporting
    /// sequences with evicted (`NULL_BLOCK`) blocks by fetching their packed `BlockPlaneLayout`
    /// bytes through `read_cold(logical_block)` without round-tripping through GPU VRAM.
    pub(crate) fn read_layer_snapshot_tiered(
        &self,
        stream: &DeviceStream,
        layer: usize,
        seq: &GpuKvSequenceHandle,
        fed: usize,
        out: &mut [u8],
        read_cold: impl FnMut(usize) -> Result<Vec<u8>, EngError>,
    ) -> Result<usize, EngError> {
        self.read_layer_snapshot_tiered_with(
            &mut DirectSink { stream, out },
            layer,
            seq,
            fed,
            read_cold,
        )
    }

    /// [`Self::read_layer_snapshot_tiered`] with each contiguous run handed to `sink`.
    pub(crate) fn read_layer_snapshot_tiered_with<'a>(
        &'a self,
        sink: &mut impl SnapshotSink<'a>,
        layer: usize,
        seq: &GpuKvSequenceHandle,
        fed: usize,
        mut read_cold: impl FnMut(usize) -> Result<Vec<u8>, EngError>,
    ) -> Result<usize, EngError> {
        if fed == 0 {
            return Ok(0);
        }
        let bt = self.shape.block_tokens;
        let need_blocks = fed.div_ceil(bt);
        if seq.host_blocks.len() < need_blocks {
            return Err(EngError::BadRequest(format!(
                "gpu_kv_pool: snapshot fed {fed} exceeds mapped blocks {}",
                seq.host_blocks.len()
            )));
        }
        if seq
            .host_blocks
            .iter()
            .take(need_blocks)
            .all(|&p| p != NULL_BLOCK)
        {
            return self.read_layer_snapshot_with(sink, layer, seq, fed);
        }
        let slab = self.layers.get(layer).ok_or_else(|| {
            EngError::BadRequest(format!("gpu_kv_pool: layer {layer} out of range"))
        })?;
        let expected_cold_bytes = self.bytes_per_block() / self.layers.len();
        let mut cold_map = std::collections::HashMap::new();
        for (b, &phys) in seq.host_blocks.iter().take(need_blocks).enumerate() {
            if phys == NULL_BLOCK {
                let bytes = read_cold(b)?;
                if bytes.len() != expected_cold_bytes {
                    return Err(EngError::Checkpoint(format!(
                        "gpu_kv_pool: tiered snapshot cold block {b} bytes {} != expected {expected_cold_bytes}",
                        bytes.len()
                    )));
                }
                cold_map.insert(b, bytes);
            }
        }
        let mut at = 0usize;
        let mut plane_base_off = 0usize;
        for (buf, is_scale, unit) in slab.plane_buffers_with_kind() {
            let head_block_bytes = bt * unit;
            for kv_head in 0..self.shape.n_kv_head {
                let head_off = plane_base_off + kv_head * head_block_bytes;
                for (b, &phys) in seq.host_blocks.iter().take(need_blocks).enumerate() {
                    let len = (fed - b * bt).min(bt);
                    let bytes = len * unit;
                    if phys != NULL_BLOCK {
                        let src_off =
                            self.shape
                                .plane_block_byte_offset(is_scale, kv_head, phys as usize);
                        sink.device_run(buf, src_off, at, bytes)?;
                    } else {
                        let cold = &cold_map[&b];
                        sink.host_run(&cold[head_off..head_off + bytes], at)?;
                    }
                    at += bytes;
                }
            }
            plane_base_off += self.shape.n_kv_head * head_block_bytes;
        }
        Ok(at)
    }

    /// Prepares `seq` in-place for a tiered restore of `fed` tokens. Full blocks in `cold_range`
    /// remain unmapped (`NULL_BLOCK`, parked in host RAM/NVMe). All other blocks in
    /// `0..need_blocks` receive freshly allocated hot physical blocks in `GpuKvBlockPool`.
    pub(crate) fn prepare_tiered_restore_handle(
        &mut self,
        stream: &DeviceStream,
        seq: &mut GpuKvSequenceHandle,
        fed: usize,
        cold_range: std::ops::Range<usize>,
    ) -> Result<(), EngError> {
        let bt = self.shape.block_tokens;
        let need_blocks = fed.div_ceil(bt);
        if need_blocks > seq.max_blocks {
            return Err(EngError::ContextLimit(format!(
                "gpu_kv_pool: tiered restore needs {need_blocks} blocks > max_blocks {}",
                seq.max_blocks
            )));
        }
        self.reset_handle_in_place(stream, seq)?;
        let hot_count = (0..need_blocks).filter(|b| !cold_range.contains(b)).count();
        self.ensure_available_blocks(hot_count)?;
        let allocated = self.allocate_blocks(hot_count)?;
        let mut alloc_iter = allocated.into_iter();
        let mut table = Vec::with_capacity(need_blocks);
        for b in 0..need_blocks {
            if cold_range.contains(&b) {
                table.push(NULL_BLOCK);
            } else {
                table.push(alloc_iter.next().expect("exact hot_count allocated"));
            }
        }
        seq.host_blocks = table;
        seq.token_len = fed;
        seq.shared_prefix_blocks = 0;
        seq.cold_block_count = need_blocks.saturating_sub(hot_count);
        if let Err(err) = seq.upload_table(stream) {
            let doomed = std::mem::take(&mut seq.host_blocks);
            for phys in doomed {
                if phys != NULL_BLOCK {
                    let _ = self.pool.release(phys);
                }
            }
            seq.token_len = 0;
            seq.cold_block_count = 0;
            return Err(err);
        }
        Ok(())
    }

    /// Writes positions `skip_tokens..fed` of `layer` from a contiguous `BoltSnapshot` layer slice
    /// (`0..fed`) into `seq`'s block-table slab. Skips the `0..skip_tokens` prefix already pinned
    /// on the GPU (`skip_tokens` must be a multiple of 128). Returns the total byte length of the
    /// layer slice (`0..fed`) so the caller advances `at`.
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
        let bt = self.shape.block_tokens;
        if !skip_tokens.is_multiple_of(bt) || skip_tokens > fed {
            return Err(EngError::BadRequest(format!(
                "gpu_kv_pool: invalid skip_tokens {skip_tokens} for fed {fed}"
            )));
        }
        let need_blocks = fed.div_ceil(bt);
        if seq.host_blocks.len() < need_blocks {
            return Err(EngError::BadRequest(format!(
                "gpu_kv_pool: restore fed {fed} exceeds mapped blocks {}",
                seq.host_blocks.len()
            )));
        }
        let skip_blocks = skip_tokens / bt;
        let active = &seq.host_blocks[..need_blocks];
        if active[skip_blocks..].contains(&NULL_BLOCK) {
            return Err(EngError::BadRequest(
                "gpu_kv_pool: write_layer_snapshot encountered evicted (cold) block; recall before writing"
                    .into(),
            ));
        }
        for &p in &active[skip_blocks..] {
            if (p as usize) >= self.shape.total_blocks {
                return Err(EngError::BadRequest(format!(
                    "gpu_kv_pool: restore block {p} out of range (total_blocks={})",
                    self.shape.total_blocks
                )));
            }
        }
        let planes = slab.plane_buffers_with_kind();
        let expected_bytes = planes
            .iter()
            .try_fold(0usize, |acc, &(_, _, unit)| {
                fed.checked_mul(unit)
                    .and_then(|v| v.checked_mul(self.shape.n_kv_head))
                    .and_then(|v| acc.checked_add(v))
            })
            .ok_or_else(|| {
                EngError::BadRequest("gpu_kv_pool: restore snapshot byte length overflows".into())
            })?;
        if data.len() < expected_bytes {
            return Err(EngError::BadRequest(format!(
                "gpu_kv_pool: restore input len {} < expected {expected_bytes}",
                data.len()
            )));
        }
        let mut at = 0usize;
        for (buf, is_scale, unit) in planes {
            let head_slice_bytes = fed * unit;
            for kv_head in 0..self.shape.n_kv_head {
                let mut pos_at = at + skip_tokens * unit;
                let mut b = skip_blocks;
                while b < need_blocks {
                    let p0 = active[b] as usize;
                    let dst_off = self.shape.plane_block_byte_offset(is_scale, kv_head, p0);
                    let mut run_bytes = (fed - b * bt).min(bt) * unit;
                    let mut run_end = b + 1;
                    while run_end < need_blocks {
                        let pn = active[run_end] as usize;
                        let next_off = self.shape.plane_block_byte_offset(is_scale, kv_head, pn);
                        if dst_off.checked_add(run_bytes) != Some(next_off) {
                            break;
                        }
                        let blk_len = (fed - run_end * bt).min(bt);
                        run_bytes += blk_len * unit;
                        run_end += 1;
                    }
                    buf.write_at(stream, dst_off, &data[pos_at..pos_at + run_bytes])?;
                    pos_at += run_bytes;
                    b = run_end;
                }
                at += head_slice_bytes;
            }
        }
        Ok(at)
    }

    /// Ensures at least `n` free blocks exist in the pool. On elastic VMM pools below
    /// `max_blocks()`, expands mapped physical chunks lazily on demand (amortized to >= 32
    /// blocks). After physical admission hits capacity, falls back to LRU eviction of idle cached
    /// prefix leaves.
    fn ensure_available_blocks(&mut self, n: usize) -> Result<(), EngError> {
        if n == 0 || self.pool.available_blocks() >= n {
            return Ok(());
        }
        if self.vmm_plan.is_some() && self.shape.total_blocks < self.max_blocks() {
            let deficit = n.saturating_sub(self.pool.available_blocks());
            let exact_target = self
                .shape
                .total_blocks
                .saturating_add(deficit)
                .min(self.max_blocks());
            let rung = self
                .shape
                .total_blocks
                .saturating_add(32.max(deficit))
                .min(self.max_blocks());
            if rung > self.shape.total_blocks {
                match self.grow_blocks(rung, 1, &|| false) {
                    Ok(_) => {}
                    Err(EngError::MemoryPlan(_)) if exact_target < rung => {
                        match self.grow_blocks(exact_target, 1, &|| false) {
                            Ok(_) | Err(EngError::MemoryPlan(_)) => {}
                            Err(err) => return Err(err),
                        }
                    }
                    Err(EngError::MemoryPlan(_)) => {
                        // Physical headroom tight: fall through to idle prefix cache eviction.
                    }
                    Err(err) => return Err(err),
                }
            }
        }
        if self.pool.available_blocks() < n {
            let _ = self.evict_lru(n)?;
        }
        Ok(())
    }

    /// Attempts to make at least `n` physical blocks available via free list, VMM growth, and
    /// idle `PrefixBlockCache` LRU eviction, returning the resulting `available_blocks()`.
    pub(crate) fn try_ensure_available_blocks(&mut self, n: usize) -> Result<usize, EngError> {
        self.ensure_available_blocks(n)?;
        Ok(self.pool.available_blocks())
    }

    fn allocate_blocks(&mut self, n: usize) -> Result<Vec<u32>, EngError> {
        if n == 0 {
            return Ok(Vec::new());
        }
        self.ensure_available_blocks(n)?;
        self.pool.allocate(n)
    }

    /// Attaches a new sequence for `prompt_tokens` under `namespace`:
    /// 1. Pins any full matching prefix blocks from `namespace`'s radix trie (`leave_tail = 1`).
    /// 2. Allocates private physical blocks for the uncached suffix, evicting idle cached leaves
    ///    as needed.
    /// 3. Uploads the sequence's block table into its fixed-address device buffer on `stream`.
    ///
    /// Returns `(handle, matched_tokens)` with `handle.token_len()` initially equal
    /// to `matched_tokens`.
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
        let needed_blocks = prompt_tokens.len().div_ceil(self.shape.block_tokens);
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
        let mut handle = GpuKvSequenceHandle {
            namespace,
            host_blocks,
            device_table,
            host_table_bytes: vec![0u8; max_blocks * 4],
            uploaded_len: 0,
            max_blocks,
            block_tokens: self.shape.block_tokens,
            token_len: prefix_match.matched_tokens,
            shared_prefix_blocks: shared_count,
            reserved_private_blocks: 0,
            cold_block_count: 0,
        };
        if let Err(err) = handle.upload_table_full(stream) {
            let _ = self.pool.release_all(&handle.host_blocks);
            return Err(err);
        }
        Ok((handle, prefix_match.matched_tokens))
    }

    /// Ensures `seq` has a mapped physical block for its next logical token (`seq.token_len()`).
    /// Allocates one fresh block for a `seq.token_len()` opening a new 128-token block. Updates
    /// `seq.device_table` in place on `stream`.
    pub(crate) fn ensure_capacity_for_token(
        &mut self,
        stream: &DeviceStream,
        seq: &mut GpuKvSequenceHandle,
        next_pos: usize,
    ) -> Result<(), EngError> {
        let need_blocks = next_pos / self.shape.block_tokens + 1;
        if need_blocks <= seq.host_blocks.len() {
            if seq.host_blocks[need_blocks - 1] == NULL_BLOCK {
                return Err(EngError::BadRequest(format!(
                    "gpu_kv_pool: logical block {} for position {next_pos} is evicted (cold)",
                    need_blocks - 1
                )));
            }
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
        let new_len = start_idx + fresh.len();
        if let Err(err) = seq.upload_dirty_patch(stream, start_idx, &fresh, new_len) {
            let _ = self.pool.release_all(&fresh);
            return Err(err);
        }
        seq.host_blocks.extend_from_slice(&fresh);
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
        let contiguous_hot = seq
            .host_blocks
            .iter()
            .take_while(|&&b| b != NULL_BLOCK)
            .count();
        let bt = self.shape.block_tokens;
        let publish_len = tokens.len().min(contiguous_hot.saturating_mul(bt));
        if publish_len < bt {
            return Ok(0);
        }
        let ns = seq.namespace;
        let cache = self
            .caches
            .entry(ns)
            .or_insert_with(|| PrefixBlockCache::new(bt, ns).expect("block_size > 0"));
        cache.insert_prefix_in(
            &mut self.pool,
            &ns,
            &tokens[..publish_len],
            &seq.host_blocks[..contiguous_hot],
        )
    }

    /// Evicts `logical_block` from `seq` in-place (preserving `seq.device_table`'s fixed VA for
    /// CUDA Graph stability), unpinning `seq`'s reference to the underlying physical block.
    ///
    /// - For the last holder `seq` (`refcount` drops to `0`), the physical block returns to the
    ///   free list immediately. With `zero_evicted` set to `true`, the pool zero-fills its four KV8
    ///   planes across all layers on `stream` under active VMM leases for cross-tenant hygiene.
    /// - For another live sequence or `PrefixBlockCache` holding a reference (`refcount > 0`), the
    ///   physical block remains intact and unzeroed for its remaining readers.
    ///
    /// Returns `Ok(true)` iff the physical GPU block was freed (`refcount == 0`).
    pub(crate) fn evict_logical_block_from_handle(
        &mut self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        seq: &mut GpuKvSequenceHandle,
        logical_block: usize,
        zero_evicted: bool,
    ) -> Result<bool, EngError> {
        let Some(&old_phys) = seq.host_blocks.get(logical_block) else {
            return Err(EngError::BadRequest(format!(
                "gpu_kv_pool: evict logical_block {logical_block} out of range ({})",
                seq.host_blocks.len()
            )));
        };
        if old_phys == NULL_BLOCK {
            return Ok(false);
        }
        // Pre-validate live refcount before mutating device_table or pool state.
        let cur_rc = self.pool.refcount(old_phys).ok_or_else(|| {
            EngError::BadRequest(format!(
                "gpu_kv_pool: evict logical_block {logical_block} phys {old_phys} out of range"
            ))
        })?;
        if cur_rc == 0 {
            return Err(EngError::BadRequest(format!(
                "gpu_kv_pool: evict logical_block {logical_block} phys {old_phys} has zero refcount"
            )));
        }
        // Patch the fixed-address device block table BEFORE releasing the pool pin so any upload
        // failure leaves `seq` and `self.pool` completely untouched.
        seq.device_table
            .write_at_enqueue(stream, logical_block * 4, &NULL_BLOCK.to_le_bytes())?;
        // When this sequence is the sole remaining holder (`cur_rc == 1`) and `zero_evicted` is
        // armed, zero-fill and synchronize BEFORE returning `old_phys` to the free list so a
        // zeroing failure can never leak an unzeroed block into cross-tenant reuse.
        if cur_rc == 1
            && zero_evicted
            && let Err(err) = self
                .zero_phys_block_all_layers(ctx, stream, old_phys)
                .and_then(|()| stream.synchronize())
        {
            let _ = seq.device_table.write_at_enqueue(
                stream,
                logical_block * 4,
                &old_phys.to_le_bytes(),
            );
            self.rollbacks_total = self.rollbacks_total.saturating_add(1);
            return Err(err);
        }
        let remaining_rc = self.pool.release(old_phys)?;
        seq.host_blocks[logical_block] = NULL_BLOCK;
        seq.cold_block_count = seq.cold_block_count.saturating_add(1);
        if logical_block < seq.shared_prefix_blocks {
            seq.shared_prefix_blocks = logical_block;
        }
        if remaining_rc == 0 {
            self.evictions_total = self.evictions_total.saturating_add(1);
            return Ok(true);
        }
        // If `old_phys` is now pinned solely by `PrefixBlockCache` (even as an interior trie node),
        // prune its trie subtree so middle-block eviction cannot be stranded behind hot descendants.
        if remaining_rc == 1
            && let Some(cache) = self.caches.get_mut(&seq.namespace)
        {
            let freed_from_cache = cache.prune_phys_subtree(&mut self.pool, old_phys)?;
            if !freed_from_cache.is_empty() {
                if zero_evicted {
                    for &freed_phys in &freed_from_cache {
                        self.zero_phys_block_all_layers(ctx, stream, freed_phys)?;
                    }
                    stream.synchronize()?;
                }
                self.evictions_total = self
                    .evictions_total
                    .saturating_add(freed_from_cache.len() as u64);
                return Ok(freed_from_cache.contains(&old_phys));
            }
        }
        Ok(false)
    }

    /// Allocates a private physical block for an evicted (`NULL_BLOCK`) `logical_block` in `seq`,
    /// patching `seq.device_table` in-place (fixed VA) and returning the allocated `phys_block`.
    /// Callers upload the recalled payload into `phys_block` via [`Self::write_phys_block_packed`].
    pub(crate) fn recall_logical_block_into_handle(
        &mut self,
        stream: &DeviceStream,
        seq: &mut GpuKvSequenceHandle,
        logical_block: usize,
    ) -> Result<u32, EngError> {
        let Some(&cur) = seq.host_blocks.get(logical_block) else {
            return Err(EngError::BadRequest(format!(
                "gpu_kv_pool: recall logical_block {logical_block} out of range ({})",
                seq.host_blocks.len()
            )));
        };
        if cur != NULL_BLOCK {
            return Ok(cur);
        }
        let phys = match self.allocate_blocks(1) {
            Ok(blocks) => blocks[0],
            Err(err) => {
                self.alloc_failures_total = self.alloc_failures_total.saturating_add(1);
                return Err(err);
            }
        };
        if let Err(err) =
            seq.device_table
                .write_at_enqueue(stream, logical_block * 4, &phys.to_le_bytes())
        {
            let _ = self.pool.release(phys);
            self.rollbacks_total = self.rollbacks_total.saturating_add(1);
            return Err(err);
        }
        seq.host_blocks[logical_block] = phys;
        seq.cold_block_count = seq.cold_block_count.saturating_sub(1);
        Ok(phys)
    }

    /// Zero-fills one physical block `phys` across every attention layer and all four KV8 planes
    /// on `stream` under contiguous per-slice VMM leases (supporting `Conventional`,
    /// `VmmHeadMajorFixedVaStride`, and `VmmBlockMajorSlab` layouts).
    fn zero_phys_block_all_layers(
        &self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        phys: u32,
    ) -> Result<(), EngError> {
        if phys == NULL_BLOCK || (phys as usize) >= self.shape.total_blocks {
            return Err(EngError::BadRequest(format!(
                "gpu_kv_pool: zero_phys_block invalid phys {phys} (total_blocks={})",
                self.shape.total_blocks
            )));
        }
        for layer in &self.layers {
            for (buf, is_scale, unit) in layer.plane_buffers_with_kind() {
                let block_bytes = self.shape.block_tokens * unit;
                for kv_head in 0..self.shape.n_kv_head {
                    let off = self
                        .shape
                        .plane_block_byte_offset(is_scale, kv_head, phys as usize);
                    let end = off.checked_add(block_bytes).ok_or_else(|| {
                        EngError::BadRequest("gpu_kv_pool: zero_phys_block offset overflow".into())
                    })?;
                    if let Some(vmm) = buf.vmm() {
                        let lease = vmm.acquire_lease(off..end, vmm.backing_generation())?;
                        let res = buf.zero_at_leased(stream, off, block_bytes, Some(&lease));
                        let fence_res =
                            vmm.record_lease_fence_if_not_capturing(ctx, &lease, stream);
                        drop(lease);
                        res?;
                        fence_res?;
                    } else {
                        buf.zero_at(stream, off, block_bytes)?;
                    }
                }
            }
        }
        Ok(())
    }

    /// Reads one full 128-token physical block `phys` of `layer` into `out` in canonical
    /// `BlockPlaneLayout` packed order (`[k_codes, k_scales, v_codes, v_scales]`, each
    /// `[kv_head][128 * unit]`), matching `DormantRecallStage` and `SessionParkStore` byte-for-byte.
    pub(crate) fn read_phys_block_packed(
        &self,
        stream: &DeviceStream,
        layer: usize,
        phys: u32,
        out: &mut [u8],
    ) -> Result<usize, EngError> {
        let slab = self.layers.get(layer).ok_or_else(|| {
            EngError::BadRequest(format!("gpu_kv_pool: layer {layer} out of range"))
        })?;
        if phys == NULL_BLOCK || (phys as usize) >= self.shape.total_blocks {
            return Err(EngError::BadRequest(format!(
                "gpu_kv_pool: read_phys_block_packed invalid phys {phys}"
            )));
        }
        let expected_bytes = self.bytes_per_block() / self.layers.len();
        if out.len() < expected_bytes {
            return Err(EngError::BadRequest(format!(
                "gpu_kv_pool: packed read buffer too small ({} < {expected_bytes})",
                out.len()
            )));
        }
        let mut at = 0usize;
        for (buf, is_scale, unit) in slab.plane_buffers_with_kind() {
            let bytes = self.shape.block_tokens * unit;
            for kv_head in 0..self.shape.n_kv_head {
                let end = at + bytes;
                let src_off = self
                    .shape
                    .plane_block_byte_offset(is_scale, kv_head, phys as usize);
                buf.read_at(stream, src_off, &mut out[at..end])?;
                at = end;
            }
        }
        Ok(at)
    }

    /// Writes one full 128-token physical block `phys` of `layer` from canonical
    /// `BlockPlaneLayout` packed bytes (`[k_codes, k_scales, v_codes, v_scales]`, each
    /// `[kv_head][128 * unit]`).
    pub(crate) fn write_phys_block_packed(
        &self,
        stream: &DeviceStream,
        layer: usize,
        phys: u32,
        data: &[u8],
    ) -> Result<usize, EngError> {
        let slab = self.layers.get(layer).ok_or_else(|| {
            EngError::BadRequest(format!("gpu_kv_pool: layer {layer} out of range"))
        })?;
        if phys == NULL_BLOCK || (phys as usize) >= self.shape.total_blocks {
            return Err(EngError::BadRequest(format!(
                "gpu_kv_pool: write_phys_block_packed invalid phys {phys}"
            )));
        }
        let expected_bytes = self.bytes_per_block() / self.layers.len();
        if data.len() < expected_bytes {
            return Err(EngError::BadRequest(format!(
                "gpu_kv_pool: packed write payload too small ({} < {expected_bytes})",
                data.len()
            )));
        }
        let mut at = 0usize;
        for (buf, is_scale, unit) in slab.plane_buffers_with_kind() {
            let bytes = self.shape.block_tokens * unit;
            for kv_head in 0..self.shape.n_kv_head {
                let end = at + bytes;
                let dst_off = self
                    .shape
                    .plane_block_byte_offset(is_scale, kv_head, phys as usize);
                buf.write_at(stream, dst_off, &data[at..end])?;
                at = end;
            }
        }
        Ok(at)
    }

    /// Enqueues a zero-host-bounce VMM-leased D2D copy of one hot physical block `phys` in `layer`
    /// from `GpuKvBlockPool` (`HeadMajor` or `BlockMajor`) into linear wave staging slot
    /// `stage_block_slot` of `(stage_k, stage_v)` (`[kv_head][stage_capacity_rows][unit]`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn copy_phys_block_to_linear_stage(
        &self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        layer: usize,
        phys: u32,
        stage_k: &DeviceBuffer,
        stage_v: &DeviceBuffer,
        stage_k_scales_offset: usize,
        stage_v_scales_offset: usize,
        stage_capacity_rows: usize,
        stage_block_slot: usize,
    ) -> Result<(), EngError> {
        if phys == NULL_BLOCK || (phys as usize) >= self.shape.total_blocks {
            return Err(EngError::BadRequest(format!(
                "gpu_kv_pool: copy_phys_block_to_linear_stage invalid phys {phys}"
            )));
        }
        let bt = self.shape.block_tokens;
        let row_offset = stage_block_slot.checked_mul(bt).ok_or_else(|| {
            EngError::BadRequest("gpu_kv_pool: linear stage row offset overflow".into())
        })?;
        if row_offset
            .checked_add(bt)
            .is_none_or(|end| end > stage_capacity_rows)
        {
            return Err(EngError::BadRequest(format!(
                "gpu_kv_pool: linear stage slot {stage_block_slot} exceeds capacity {stage_capacity_rows}"
            )));
        }
        let leased = self.acquire_layer_slab(layer)?;
        let res: Result<(), EngError> = (|| {
            let planes = leased.plane_buffers_with_leases();
            let dst_specs: [(&DeviceBuffer, usize); 4] = [
                (stage_k, 0),
                (stage_k, stage_k_scales_offset),
                (stage_v, 0),
                (stage_v, stage_v_scales_offset),
            ];
            for ((src_buf, lease, is_scale, unit), (dst_buf, dst_base)) in
                planes.into_iter().zip(dst_specs)
            {
                let block_bytes = bt * unit;
                let dst_head_stride = stage_capacity_rows.checked_mul(unit).ok_or_else(|| {
                    EngError::BadRequest("gpu_kv_pool: linear stage stride overflow".into())
                })?;
                let row_bytes = row_offset.checked_mul(unit).ok_or_else(|| {
                    EngError::BadRequest("gpu_kv_pool: linear stage row bytes overflow".into())
                })?;
                for kv_head in 0..self.shape.n_kv_head {
                    let src_off =
                        self.shape
                            .plane_block_byte_offset(is_scale, kv_head, phys as usize);
                    let dst_off = kv_head
                        .checked_mul(dst_head_stride)
                        .and_then(|h| dst_base.checked_add(h))
                        .and_then(|b| b.checked_add(row_bytes))
                        .ok_or_else(|| {
                            EngError::BadRequest("gpu_kv_pool: linear stage offset overflow".into())
                        })?;
                    let src_range = src_buf.range_or_leased(lease, src_off, block_bytes)?;
                    let dst_range = dst_buf.range(dst_off, block_bytes)?;
                    ctx.copy_device_pinned(stream, src_range, dst_range)?;
                }
            }
            Ok(())
        })();
        let fence_res = leased.finish_on(ctx, stream);
        res?;
        fence_res
    }

    /// Copy-on-Write forks `parent` at `parent.token_len()`:
    /// - Shares every full 128-token block (`refcount += 1`, zero bytes copied).
    /// - For `parent.token_len() % 128 != 0`, allocates one private child tail block and queues
    ///   single-launch D2D block copies across all layers on `stream`. Records a CUDA
    ///   [`DeviceEvent`] guarding the [`DeferredUnpin`] fence on the parent's partial tail block.
    pub(crate) fn fork_sequence(
        &mut self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        parent: &GpuKvSequenceHandle,
        max_blocks: usize,
    ) -> Result<GpuKvFork, EngError> {
        let bt = self.shape.block_tokens;
        let needed_blocks = parent.token_len.div_ceil(bt);
        if max_blocks < needed_blocks.max(1) {
            return Err(EngError::BadRequest(format!(
                "gpu_kv_pool: fork max_blocks {max_blocks} < needed {}",
                needed_blocks.max(1)
            )));
        }
        if !parent.token_len.is_multiple_of(bt) && self.pool.available_blocks() == 0 {
            self.ensure_available_blocks(1)?;
        }
        let active_parent_blocks = &parent.host_blocks[..needed_blocks];
        let fork = self
            .pool
            .fork_sequence_tiered(active_parent_blocks, parent.token_len, bt)?;
        let copy_done = if let Some(tail) = fork.tail_copy {
            for layer_idx in 0..self.layers.len() {
                if let Err(err) = self.with_leased_layer_slab(ctx, stream, layer_idx, |slab| {
                    ctx.kv8_bt_copy_block(
                        stream,
                        Kv8BtCopyBlockCall {
                            slab,
                            src_block: tail.src_block,
                            dst_block: tail.dst_block,
                            valid_tokens: tail.tokens,
                        },
                    )
                }) {
                    let _ = self.pool.release_all_non_null(&fork.child_blocks);
                    if let Some(tok) = fork.deferred_unpin {
                        let _ = self.pool.complete_deferred_unpin(tok);
                    }
                    return Err(err);
                }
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
                let _ = self.pool.release_all_non_null(&fork.child_blocks);
                if let Some(tok) = fork.deferred_unpin {
                    let _ = self.pool.complete_deferred_unpin(tok);
                }
                return Err(err);
            }
        };
        let child_cold_count = fork
            .child_blocks
            .iter()
            .filter(|&&b| b == NULL_BLOCK)
            .count();
        let child_leading_shared_prefix = fork
            .child_blocks
            .iter()
            .take(parent.token_len / bt)
            .take_while(|&&b| b != NULL_BLOCK)
            .count();
        let mut child = GpuKvSequenceHandle {
            namespace: parent.namespace,
            host_blocks: fork.child_blocks,
            device_table,
            host_table_bytes: vec![0u8; max_blocks * 4],
            uploaded_len: 0,
            max_blocks,
            block_tokens: bt,
            token_len: parent.token_len,
            shared_prefix_blocks: child_leading_shared_prefix,
            reserved_private_blocks: 0,
            cold_block_count: child_cold_count,
        };
        if let Err(err) = child.upload_table_full(stream) {
            let _ = self.pool.release_all_non_null(&child.host_blocks);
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

    /// Waits for any present `copy_done` and completes the [`DeferredUnpin`] fence. The parent's
    /// partial tail block can then be recycled after its own sequence releases it.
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

    #[cfg(test)]
    pub(crate) fn acquire_layer_code_lease_for_test(
        &self,
        layer_idx: usize,
    ) -> Result<VmmBackingLease, EngError> {
        let layer = &self.layers[layer_idx];
        let plan = self
            .vmm_plan
            .ok_or_else(|| EngError::BadRequest("not a VMM pool".into()))?;
        GpuKvLayerSlab::acquire_plane_lease(&layer.k_codes, layer.shape, plan, false)?
            .ok_or_else(|| EngError::BadRequest("k_codes is not VMM-backed".into()))
    }

    /// Releases all block pins held by `seq`. Private blocks return immediately to the free list.
    /// Shared or prefix-cached blocks stay pinned until all remaining holders release or evict.
    pub(crate) fn release_sequence(&mut self, seq: GpuKvSequenceHandle) -> Result<(), EngError> {
        self.reserved_private_blocks = self
            .reserved_private_blocks
            .saturating_sub(seq.reserved_private_blocks);
        self.pool.release_all_non_null(&seq.host_blocks)
    }

    /// Batches dirty block-table range updates across multiple active sequences on `stream` without
    /// per-sequence heap allocation, preserving every sequence's fixed CUDA Graph `device_table` VA.
    pub(crate) fn upload_dirty_tables_batched(
        stream: &DeviceStream,
        updates: &mut [(&mut GpuKvSequenceHandle, usize)],
    ) -> Result<usize, EngError> {
        let mut entries_uploaded = 0usize;
        for (seq, start_block) in updates.iter_mut() {
            let count = seq.upload_dirty_suffix(stream, *start_block)?;
            entries_uploaded = entries_uploaded.saturating_add(count);
        }
        Ok(entries_uploaded)
    }
}

/// Handle returned by [`ActiveHostKvStagePool::stage_wave_async`] identifying one staged cold-KV
/// transfer wave pinned in fixed-address VRAM staging blocks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ActiveKvWaveHandle {
    pub(crate) slot_idx: usize,
    pub(crate) valid_blocks: usize,
    pub(crate) valid_tokens: usize,
}

struct ActiveKvStageSlot {
    phys_blocks: Vec<u32>,
    device_table: DeviceBuffer,
    host_table_bytes: Vec<u8>,
    h2d_done: DeviceEvent,
    compute_done: DeviceEvent,
    h2d_recorded: bool,
    in_flight_compute: bool,
    valid_blocks: usize,
    valid_tokens: usize,
}

/// Graph-compatible double-buffered active host-backed KV staging controller built directly atop
/// [`GpuKvBlockPool`] physical blocks and [`PingPongStaging`].
///
/// Reserves a bounded `2 * wave_blocks` window of physical blocks inside the authoritative
/// [`GpuKvBlockPool`] with zero competing allocators or cache managers. Exposes fixed-address
/// per-wave `device_table` buffers for CUDA Graph replay across cold host-backed KV waves.
/// Overlaps `copy_stream` coalesced H2D staging with `compute_stream` attention via hardware
/// [`DeviceEvent`] fences.
pub(crate) struct ActiveHostKvStagePool {
    wave_blocks: usize,
    slots: [ActiveKvStageSlot; 2],
    next_stage: usize,
    waves_staged: u64,
    bytes_staged: u64,
}

#[allow(clippy::too_many_arguments)]
fn stage_plane_head_runs<'a>(
    ctx: &CudaContext,
    copy_stream: &DeviceStream,
    staging: &mut PingPongStaging,
    buf: &DeviceBuffer,
    shape: Kv8BtSlabShape,
    is_scale: bool,
    kv_head: usize,
    active_phys: &[u32],
    blocks: &[&'a [u8]],
    slice_off: usize,
    slen: usize,
    slices: &mut Vec<&'a [u8]>,
) -> Result<u64, EngError> {
    let n_blocks = active_phys.len();
    let mut staged_bytes = 0u64;
    let mut pos = 0usize;
    while pos < n_blocks {
        let p0 = active_phys[pos] as usize;
        let off0 = shape.plane_block_byte_offset(is_scale, kv_head, p0);
        let mut run_end = pos + 1;
        while run_end < n_blocks {
            let pn = active_phys[run_end] as usize;
            let run_span = (run_end - pos).checked_mul(slen);
            let expect = run_span.and_then(|s| off0.checked_add(s));
            let actual = shape.plane_block_byte_offset(is_scale, kv_head, pn);
            if expect != Some(actual) {
                break;
            }
            run_end += 1;
        }
        slices.clear();
        slices.extend(
            blocks[pos..run_end]
                .iter()
                .map(|blk| &blk[slice_off..slice_off + slen]),
        );
        if let Err(err) =
            staging.write_contiguous_blocks_async(ctx, copy_stream, buf, off0, slen, slices)
        {
            let _ = staging.drain_all(copy_stream);
            return Err(err);
        }
        let run_bytes = (run_end - pos).checked_mul(slen).ok_or_else(|| {
            EngError::BadRequest("active_host_kv_stage: run bytes overflow".into())
        })?;
        staged_bytes = staged_bytes.saturating_add(run_bytes as u64);
        pos = run_end;
    }
    Ok(staged_bytes)
}

impl ActiveHostKvStagePool {
    /// Reserves `2 * wave_blocks` staging blocks from `pool` and allocates fixed-address wave
    /// block-table buffers (`u32[wave_blocks]` each) plus stream-handoff [`DeviceEvent`]s.
    pub(crate) fn open(
        ctx: &CudaContext,
        copy_stream: &DeviceStream,
        pool: &mut GpuKvBlockPool,
        wave_blocks: usize,
    ) -> Result<Self, EngError> {
        if wave_blocks == 0 {
            return Err(EngError::BadRequest(
                "active_host_kv_stage: wave_blocks must be >= 1".into(),
            ));
        }
        let total_needed = wave_blocks.checked_mul(2).ok_or_else(|| {
            EngError::BadRequest("active_host_kv_stage: wave_blocks * 2 overflows".into())
        })?;
        let reserved = pool.allocate_blocks(total_needed)?;
        let (b0, b1) = reserved.split_at(wave_blocks);

        let make_slot = |phys: &[u32]| -> Result<ActiveKvStageSlot, EngError> {
            let table_bytes = wave_blocks.checked_mul(4).ok_or_else(|| {
                EngError::BadRequest("active_host_kv_stage: table byte length overflows".into())
            })?;
            let device_table = ctx.allocate(table_bytes)?;
            let mut host_table_bytes = vec![0u8; table_bytes];
            for i in 0..wave_blocks {
                let off = i * 4;
                host_table_bytes[off..off + 4].copy_from_slice(&NULL_BLOCK.to_le_bytes());
            }
            device_table.write_at_enqueue(copy_stream, 0, &host_table_bytes)?;
            Ok(ActiveKvStageSlot {
                phys_blocks: phys.to_vec(),
                device_table,
                host_table_bytes,
                h2d_done: ctx.event()?,
                compute_done: ctx.event()?,
                h2d_recorded: false,
                in_flight_compute: false,
                valid_blocks: 0,
                valid_tokens: 0,
            })
        };

        let slot0 = match make_slot(b0) {
            Ok(s) => s,
            Err(err) => {
                let _ = pool.pool.release_all(&reserved);
                return Err(err);
            }
        };
        let slot1 = match make_slot(b1) {
            Ok(s) => s,
            Err(err) => {
                let _ = pool.pool.release_all(&reserved);
                return Err(err);
            }
        };

        Ok(Self {
            wave_blocks,
            slots: [slot0, slot1],
            next_stage: 0,
            waves_staged: 0,
            bytes_staged: 0,
        })
    }

    pub(crate) fn waves_staged(&self) -> u64 {
        self.waves_staged
    }

    pub(crate) fn bytes_staged(&self) -> u64 {
        self.bytes_staged
    }

    /// Visits every physical block reserved by the active-host staging slots. The shared slab owner
    /// verifier thus accounts for these transient owners rather than treating them as unknown.
    pub(crate) fn for_each_phys_block(&self, f: &mut dyn FnMut(u32)) {
        for slot in &self.slots {
            for &block in &slot.phys_blocks {
                f(block);
            }
        }
    }

    /// Returns the fixed device-table range for `slot_idx` (`0` or `1`) for CUDA Graph capture.
    pub(crate) fn fixed_device_table_range(
        &self,
        slot_idx: usize,
    ) -> Result<DeviceRange<'_>, EngError> {
        let slot = self.slots.get(slot_idx).ok_or_else(|| {
            EngError::BadRequest(format!("active_host_kv_stage: invalid slot {slot_idx}"))
        })?;
        slot.device_table.range(0, self.wave_blocks * 4)
    }

    fn validate_stage_wave_inputs(
        &self,
        pool: &GpuKvBlockPool,
        layer_payloads: &[&[&[u8]]],
        valid_tokens: usize,
    ) -> Result<(usize, usize, usize), EngError> {
        if layer_payloads.len() != pool.num_layers() {
            return Err(EngError::BadRequest(format!(
                "active_host_kv_stage: layer count {} != pool layers {}",
                layer_payloads.len(),
                pool.num_layers()
            )));
        }
        let n_blocks = layer_payloads.first().map_or(0, |l| l.len());
        if n_blocks == 0 || n_blocks > self.wave_blocks {
            return Err(EngError::BadRequest(format!(
                "active_host_kv_stage: n_blocks {n_blocks} out of 1..={}",
                self.wave_blocks
            )));
        }
        let shape = pool.shape();
        let bt = shape.block_tokens;
        let max_tokens = n_blocks.checked_mul(bt).ok_or_else(|| {
            EngError::BadRequest("active_host_kv_stage: valid_tokens capacity overflows".into())
        })?;
        if valid_tokens == 0 || valid_tokens > max_tokens {
            return Err(EngError::BadRequest(format!(
                "active_host_kv_stage: valid_tokens {valid_tokens} out of 1..={max_tokens}"
            )));
        }
        let code_slice_bytes = bt.checked_mul(shape.head_dim).ok_or_else(|| {
            EngError::BadRequest("active_host_kv_stage: code slice overflows".into())
        })?;
        let scale_slice_bytes = bt
            .checked_mul(shape.head_dim / 32)
            .and_then(|n| n.checked_mul(2))
            .ok_or_else(|| {
                EngError::BadRequest("active_host_kv_stage: scale slice overflows".into())
            })?;
        let expected_block_bytes = (code_slice_bytes + scale_slice_bytes)
            .checked_mul(2)
            .and_then(|n| n.checked_mul(shape.n_kv_head))
            .ok_or_else(|| {
                EngError::BadRequest("active_host_kv_stage: block bytes overflow".into())
            })?;
        for (l_idx, blocks) in layer_payloads.iter().enumerate() {
            if blocks.len() != n_blocks {
                return Err(EngError::BadRequest(format!(
                    "active_host_kv_stage: layer {l_idx} block count {} != {n_blocks}",
                    blocks.len()
                )));
            }
            for (b_idx, payload) in blocks.iter().enumerate() {
                if payload.len() != expected_block_bytes {
                    return Err(EngError::BadRequest(format!(
                        "active_host_kv_stage: layer {l_idx} block {b_idx} len {} != {expected_block_bytes}",
                        payload.len()
                    )));
                }
            }
        }
        Ok((n_blocks, code_slice_bytes, scale_slice_bytes))
    }

    /// Stages one cold-KV wave (`<= wave_blocks` full 128-token blocks per layer, packed in the
    /// canonical `[k_codes, k_scales, v_codes, v_scales]` head-major per-block payload layout used
    /// by `SessionParkStore`) onto `copy_stream` using `staging` (`PingPongStaging`).
    ///
    /// Waits on the GPU-side `compute_done` fence before overwriting a previously consumed buffer
    /// (zero host stall) and updates the buffer's fixed-VA `device_table` in place.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn stage_wave_async(
        &mut self,
        ctx: &CudaContext,
        copy_stream: &DeviceStream,
        pool: &GpuKvBlockPool,
        staging: &mut PingPongStaging,
        layer_payloads: &[&[&[u8]]],
        valid_tokens: usize,
        cancel: &AtomicBool,
    ) -> Result<Option<ActiveKvWaveHandle>, EngError> {
        let (n_blocks, code_slice_bytes, scale_slice_bytes) =
            self.validate_stage_wave_inputs(pool, layer_payloads, valid_tokens)?;
        let shape = pool.shape();
        if cancel.load(Ordering::SeqCst) {
            return Ok(None);
        }

        let slot_idx = self.next_stage;
        let slot = &mut self.slots[slot_idx];
        for &p in &slot.phys_blocks[..n_blocks] {
            if (p as usize) >= shape.total_blocks {
                return Err(EngError::BadRequest(format!(
                    "active_host_kv_stage: staging block {p} out of range (total_blocks={})",
                    shape.total_blocks
                )));
            }
        }
        if slot.in_flight_compute {
            copy_stream.wait(&slot.compute_done)?;
            slot.in_flight_compute = false;
        }
        // Invalidate previous wave state BEFORE writing into `slot.phys_blocks`, so any mid-wave
        // cancellation or DMA error cannot leave a partially overwritten slot marked ready.
        slot.h2d_recorded = false;
        slot.valid_blocks = 0;
        slot.valid_tokens = 0;

        let active_phys = &slot.phys_blocks[..n_blocks];
        let plane_spec = [
            (0usize, false, code_slice_bytes),
            (1usize, true, scale_slice_bytes),
            (2usize, false, code_slice_bytes),
            (3usize, true, scale_slice_bytes),
        ];
        let mut slices: Vec<&[u8]> = Vec::with_capacity(n_blocks);
        let mut staged_bytes = 0u64;
        for (layer_idx, blocks) in layer_payloads.iter().enumerate() {
            if cancel.load(Ordering::SeqCst) {
                let _ = staging.drain_all(copy_stream);
                return Ok(None);
            }
            let planes = pool.layer_plane_buffers(layer_idx)?;
            let mut slice_off = 0usize;
            for (plane_idx, is_scale, slen) in plane_spec {
                let buf = planes[plane_idx];
                for kv_head in 0..shape.n_kv_head {
                    let head_bytes = stage_plane_head_runs(
                        ctx,
                        copy_stream,
                        staging,
                        buf,
                        shape,
                        is_scale,
                        kv_head,
                        active_phys,
                        blocks,
                        slice_off,
                        slen,
                        &mut slices,
                    )?;
                    staged_bytes = staged_bytes.saturating_add(head_bytes);
                    slice_off += slen;
                }
            }
        }

        for (i, &phys) in active_phys.iter().enumerate() {
            let off = i * 4;
            slot.host_table_bytes[off..off + 4].copy_from_slice(&phys.to_le_bytes());
        }
        for i in n_blocks..self.wave_blocks {
            let off = i * 4;
            slot.host_table_bytes[off..off + 4].copy_from_slice(&NULL_BLOCK.to_le_bytes());
        }
        if let Err(err) = slot
            .device_table
            .write_at_enqueue(copy_stream, 0, &slot.host_table_bytes)
        {
            let _ = staging.drain_all(copy_stream);
            return Err(err);
        }
        if let Err(err) = copy_stream.record(&slot.h2d_done) {
            let _ = staging.drain_all(copy_stream);
            return Err(err);
        }
        slot.h2d_recorded = true;
        slot.valid_blocks = n_blocks;
        slot.valid_tokens = valid_tokens;
        self.next_stage = 1 - slot_idx;
        self.waves_staged = self.waves_staged.saturating_add(1);
        self.bytes_staged = self.bytes_staged.saturating_add(staged_bytes);
        Ok(Some(ActiveKvWaveHandle {
            slot_idx,
            valid_blocks: n_blocks,
            valid_tokens,
        }))
    }

    /// Returns the physical block backing wave block `block_idx` of `slot_idx` after a successful
    /// [`Self::stage_wave_async`]. Callers use this to publish the staged wave into an existing
    /// sequence's private blocks with the shared `kv8_bt_copy_block` kernel.
    pub(crate) fn staged_phys_block(
        &self,
        slot_idx: usize,
        block_idx: usize,
    ) -> Result<u32, EngError> {
        let slot = self.slots.get(slot_idx).ok_or_else(|| {
            EngError::BadRequest(format!("active_host_kv_stage: invalid slot {slot_idx}"))
        })?;
        if block_idx >= slot.valid_blocks {
            return Err(EngError::BadRequest(format!(
                "active_host_kv_stage: wave block {block_idx} outside valid_blocks {}",
                slot.valid_blocks
            )));
        }
        slot.phys_blocks.get(block_idx).copied().ok_or_else(|| {
            EngError::BadRequest(format!(
                "active_host_kv_stage: staging slot {slot_idx} missing block {block_idx}"
            ))
        })
    }

    /// Orders `compute_stream` behind `wave`'s coalesced H2D staging completion and returns the
    /// wave's fixed-address `device_table` range for attention / CUDA Graph replay.
    pub(crate) fn begin_wave_compute(
        &self,
        compute_stream: &DeviceStream,
        wave: ActiveKvWaveHandle,
    ) -> Result<DeviceRange<'_>, EngError> {
        let slot = self.slots.get(wave.slot_idx).ok_or_else(|| {
            EngError::BadRequest(format!(
                "active_host_kv_stage: invalid slot {}",
                wave.slot_idx
            ))
        })?;
        if !slot.h2d_recorded
            || slot.valid_blocks != wave.valid_blocks
            || slot.valid_tokens != wave.valid_tokens
        {
            return Err(EngError::BadRequest(
                "active_host_kv_stage: begin_wave_compute on unstaged or invalidated wave".into(),
            ));
        }
        compute_stream.wait(&slot.h2d_done)?;
        slot.device_table.range(0, self.wave_blocks * 4)
    }

    /// Records a hardware reader fence on `compute_stream` so the next `stage_wave_async` reusing
    /// `wave.slot_idx` cannot overwrite staging blocks while attention is still reading them.
    pub(crate) fn end_wave_compute(
        &mut self,
        compute_stream: &DeviceStream,
        wave: ActiveKvWaveHandle,
    ) -> Result<(), EngError> {
        let slot = self.slots.get_mut(wave.slot_idx).ok_or_else(|| {
            EngError::BadRequest(format!(
                "active_host_kv_stage: invalid slot {}",
                wave.slot_idx
            ))
        })?;
        compute_stream.record(&slot.compute_done)?;
        slot.in_flight_compute = true;
        Ok(())
    }

    /// Synchronizes any in-flight copy/compute fences and returns all reserved staging blocks back
    /// to `pool` with exact physical block conservation.
    pub(crate) fn release_into(
        self,
        pool: &mut GpuKvBlockPool,
        copy_stream: &DeviceStream,
        compute_stream: &DeviceStream,
    ) -> Result<(), EngError> {
        let copy_res = copy_stream.synchronize();
        let compute_res = compute_stream.synchronize();
        copy_res?;
        compute_res?;
        let mut all_blocks = Vec::with_capacity(self.wave_blocks * 2);
        for slot in self.slots {
            all_blocks.extend_from_slice(&slot.phys_blocks);
        }
        pool.pool.release_all(&all_blocks)
    }
}

/// Destination of one contiguous snapshot read run at host offset `dst`. Holds either `bytes`
/// device bytes at `src_off` of `buf`, or bytes already in host memory (an evicted block).
///
/// `dst` is relative to the first byte of this read call. A sink writing into a larger buffer adds
/// its own base offset.
pub(crate) trait SnapshotSink<'a> {
    fn device_run(
        &mut self,
        buf: &'a DeviceBuffer,
        src_off: usize,
        dst: usize,
        bytes: usize,
    ) -> Result<(), EngError>;
    fn host_run(&mut self, bytes: &[u8], dst: usize) -> Result<(), EngError>;
}

/// [`SnapshotSink`] of the plain reads. Reads every run into `out` at once, so each call returns
/// only after its bytes are in host memory.
struct DirectSink<'a> {
    stream: &'a DeviceStream,
    out: &'a mut [u8],
}

impl<'a> SnapshotSink<'a> for DirectSink<'_> {
    fn device_run(
        &mut self,
        buf: &'a DeviceBuffer,
        src_off: usize,
        dst: usize,
        bytes: usize,
    ) -> Result<(), EngError> {
        buf.read_at(self.stream, src_off, run_slice(self.out, dst, bytes)?)
    }

    fn host_run(&mut self, bytes: &[u8], dst: usize) -> Result<(), EngError> {
        run_slice(self.out, dst, bytes.len())?.copy_from_slice(bytes);
        Ok(())
    }
}

/// The part of a snapshot `out` that receives a run of `len` bytes at `dst`.
pub(crate) fn run_slice(out: &mut [u8], dst: usize, len: usize) -> Result<&mut [u8], EngError> {
    let end = dst.checked_add(len).ok_or_else(|| {
        EngError::BadRequest("gpu_kv_pool: snapshot byte length overflows".into())
    })?;
    let out_len = out.len();
    out.get_mut(dst..end).ok_or_else(|| {
        EngError::BadRequest(format!(
            "gpu_kv_pool: snapshot output len {out_len} < run end {end}"
        ))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vmm_slab_plan_supports_variable_block_tokens_and_rejects_invalid() {
        let chunk = 2 * 1024 * 1024;
        for &bt in &[16usize, 32, 64, 128, 256] {
            for mode in [
                GpuKvSlabBackingMode::VmmBlockMajorSlab { scale_vmm: false },
                GpuKvSlabBackingMode::VmmHeadMajorFixedVaStride { scale_vmm: true },
            ] {
                let (plan, shape) = VmmSlabPlan::compute(mode, 2, 128, 4, 16, chunk, bt).unwrap();
                assert_eq!(shape.block_tokens, bt);
                assert_eq!(shape.code_bytes(), 2 * 4 * bt * 128);
                assert_eq!(shape.scale_bytes(), 2 * 4 * bt * (128 / 32) * 2);
                assert_eq!(
                    plan.conventional_scale_bytes_per_plane(shape),
                    if mode.scale_vmm() {
                        0
                    } else {
                        2 * 16 * bt * (128 / 32) * 2
                    }
                );
                let shrink = plan.aligned_shrink_boundary(shape, 2);
                assert!((2..=shape.total_blocks).contains(&shrink));
                assert!(plan.code_chunks_for_blocks(shape, 4) >= 1);
            }
            let max_bt = kv8_bt_max_blocks_for(bt);
            assert!(
                VmmSlabPlan::compute(
                    GpuKvSlabBackingMode::VmmBlockMajorSlab { scale_vmm: false },
                    2,
                    128,
                    2,
                    max_bt + 1,
                    chunk,
                    bt,
                )
                .is_err()
            );
        }
        assert!(
            VmmSlabPlan::compute(
                GpuKvSlabBackingMode::VmmBlockMajorSlab { scale_vmm: false },
                2,
                128,
                2,
                16,
                chunk,
                48,
            )
            .is_err()
        );
    }
}
