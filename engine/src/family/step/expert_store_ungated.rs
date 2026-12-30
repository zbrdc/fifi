//! Shared physical 2-stack ungated routed-expert store for CUDA models (`[up, down]`).
//!
//! Keeps a prefix of layers fully resident in VRAM ([`NativeWeight`] pairs, zero staging VRAM, zero
//! host sync). Pins remaining layers up to the shared [`layer_rung`] host budget in page-locked
//! RAM. Those [`PinnedBuf`] pairs copy straight to the card via `copy_from_pinned` with coalesced
//! spans and zero disk re-reads. Serves any leftover layers from coalesced
//! `GgufWeights::read_tensor_runs` into a page-locked [`PinnedBuf`] DMA ring. That ring feeds two
//! ping-pong ungated [`ExpertBank`] staging banks. Omitting the dummy gate stack saves one third of
//! VRAM and host staging versus 3-stack banks.

#![allow(
    dead_code,
    reason = "some helpers are only called on Linux native-cuda paths"
)]

use std::cell::Cell;
use std::collections::BTreeMap;
use std::sync::Arc;

use crate::EngError;
use crate::expert_tier::LayerOccupancySnapshot;
use crate::family::expert_bank::pinned_region::read_pinned_buf;
use crate::family::mem::layer_rung;
use crate::family::mem::resource_ledger::{
    ExpertResidencyLedgerInput, ResourceLedger, ResourceOwnerId, ResourceOwnerKind,
    parse_tristate_switch, resolve_qualified_switch,
};
use crate::family::mem::{CUDA_HOST_STAGING_RESERVE, CUDA_UNGATED_RING_SLOTS, HostFacts};
#[cfg(target_os = "linux")]
use crate::family::project::cuda::{CudaWeight, CudaWeights};
#[cfg(target_os = "linux")]
use crate::family::step::cassette::{
    CassetteApplyOutcome, CassetteBackend, CassetteEntry, CassetteManifest, CassetteSelectOp,
    CassetteTargetMetadata, CudaCassetteBackend,
};
use crate::family::step::moe_heat_gpu::StepMoeHeat;
use crate::family::step::rows::{Rows, StepIo};
#[cfg(target_os = "linux")]
use crate::kernels::cuda::BufferBacking;
use crate::kernels::cuda::resident::block_ops::BlockOp;
use crate::kernels::cuda::resident::matvec_expert::ExpertMatvecCall;
use crate::kernels::cuda::resident::matvec_q::QuantType;
use crate::kernels::cuda::resident::quantize_q8_1::{QuantizeCall, q8_1_bytes};
use crate::kernels::cuda::{
    CHUNK_LIMIT, CudaContext, DeviceBuffer, DeviceEvent, DeviceStream, ExpertBank,
    ExpertBankGeometry, NativeWeight, PinnedBuf, QuantTensor,
};
#[cfg(target_os = "linux")]
use crate::weights::MetaValue;
use crate::weights::{GgufType, GgufWeights, page_cache};

const F32: usize = size_of::<f32>();
const RING_DEPTH: usize = 4;
const RING_BATCH: usize = 4;
const _: () = assert!((RING_DEPTH * RING_BATCH) as u64 == CUDA_UNGATED_RING_SLOTS);
const MAX_STAGE_SLOTS: usize = 64;
const PINNED_FILL_CHUNK: usize = 64 << 20;
/// Opt-in tri-state switch. `1`/`true`/`on`/`yes` enables zero-copy `cudaHostAllocMapped` expert
/// stacks. Unset/`0` keeps `HostPinned` DMA staging until RTX 3090 parity/bandwidth passes.
pub(crate) const HOST_MAPPED_ENV: &str = "FIFI_UNGATED_HOST_MAPPED";

/// Tensor names of one ungated 2-stack MoE layer.
#[derive(Clone, Debug)]
pub(crate) struct UngatedLayerNames {
    pub(crate) up: String,
    pub(crate) down: String,
}

/// Geometry and residency budget for an [`UngatedExpertStore`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct UngatedStoreConfig {
    /// Input width of `up` and output width of `down` (for latent MoE, this is `latent`).
    pub(crate) hidden: usize,
    /// Per-expert intermediate width (rows of `up`, columns of `down`).
    pub(crate) inter: usize,
    /// Total experts per layer stack.
    pub(crate) experts: usize,
    /// Experts routed per token row.
    pub(crate) top_k: usize,
    /// Slots per ping-pong ungated staging bank (`top_k <= stage_slots <= 64`).
    pub(crate) stage_slots: usize,
    /// Number of leading layers kept fully resident in VRAM.
    pub(crate) resident_layers: usize,
    /// Host RAM budget passed to [`layer_rung::place`] for pinning cold layers (`0` keeps all
    /// non-resident layers on disk).
    pub(crate) host_budget_bytes: u64,
    /// For `true`, pins cold layers via `upload_native_mapped`. That uses zero-copy
    /// `cudaHostAllocMapped` UVA, so `forward_layer` runs without per-layer `ids_dev.read_at` syncs
    /// or DMA staging.
    pub(crate) host_mapped: bool,
    /// Finite `ClampedRelu2` tanh clamp (`<= 0.0` runs unclamped `relu2`).
    pub(crate) clamp: f32,
}

impl UngatedStoreConfig {
    /// Validates shapes and bounds before any allocation or launch.
    pub(crate) fn validate(self) -> Result<(), EngError> {
        if self.hidden == 0
            || self.hidden > 65_536
            || !self.hidden.is_multiple_of(32)
            || self.inter == 0
            || self.inter > 65_536
            || !self.inter.is_multiple_of(32)
            || !(1..=32).contains(&self.top_k)
            || self.experts < self.top_k
            || self.experts > usize::from(u16::MAX) + 1
            || !(self.top_k..=MAX_STAGE_SLOTS).contains(&self.stage_slots)
            || !self.clamp.is_finite()
        {
            return Err(EngError::BadRequest(format!(
                "ungated expert store: invalid config (hidden={}, inter={}, experts={}, top_k={}, stage_slots={}, clamp={})",
                self.hidden, self.inter, self.experts, self.top_k, self.stage_slots, self.clamp
            )));
        }
        Ok(())
    }
}

/// Counts how many leading layers in `layer_bytes` fit inside `device_budget`.
pub(crate) fn plan_resident_layers(layer_bytes: &[u64], device_budget: u64) -> usize {
    let mut used = 0u64;
    let mut count = 0usize;
    for &bytes in layer_bytes {
        let Some(next) = used.checked_add(bytes) else {
            break;
        };
        if next > device_budget {
            break;
        }
        used = next;
        count += 1;
    }
    count
}

/// Plans resident layers against `free_bytes`, charging `stage_reserve` only for at least one layer
/// streaming through the ping-pong staging pool.
pub(crate) fn plan_resident_layers_with_stage(
    layer_bytes: &[u64],
    free_bytes: u64,
    base_reserve: u64,
    stage_reserve: u64,
) -> usize {
    let total = layer_bytes.iter().copied().try_fold(0u64, u64::checked_add);
    if total.is_some_and(|sum| sum <= free_bytes.saturating_sub(base_reserve)) {
        layer_bytes.len()
    } else {
        plan_resident_layers(
            layer_bytes,
            free_bytes.saturating_sub(base_reserve.saturating_add(stage_reserve)),
        )
    }
}

/// Reusable device workspace for [`UngatedExpertStore::forward_layer`].
pub(crate) struct UngatedScratch<'a> {
    /// `f32[top_k * inter]` buffer for `up` output and `ClampedRelu2` activations.
    pub(crate) up_out: &'a DeviceBuffer,
    /// `f32[top_k * inter]` buffer distinct from `up_out` for `ClampedRelu2` output.
    pub(crate) act: &'a DeviceBuffer,
    /// `q8_1` buffer for `top_k` rows of `inter` values feeding `down`.
    pub(crate) down_q8: &'a DeviceBuffer,
    /// `f32[top_k * hidden]` buffer for per-slot `down` outputs.
    pub(crate) slot_out: &'a DeviceBuffer,
    /// `f32[hidden]` buffer for one chunk's weighted sum.
    pub(crate) row_out: &'a DeviceBuffer,
    /// `f32[hidden]` buffer for ping-pong accumulation across multi-chunk batches.
    pub(crate) row_acc: &'a DeviceBuffer,
    /// `i32[top_k]` buffer of remapped bank slot ids. Used during host/disk layer staging.
    pub(crate) mapped_ids: &'a DeviceBuffer,
    /// `f32[top_k]` buffer holding filtered routing weights for multi-chunk batches.
    pub(crate) mapped_weights: &'a DeviceBuffer,
}

enum LayerBacking {
    Resident([NativeWeight; 2]),
    /// Read-only `cudaHostAllocMapped` stacks addressed directly by `matvec_expert` over PCIe
    /// without per-layer `ids_dev.read_at` syncs, DMA staging banks, or `BTreeMap` remapping.
    HostMapped([NativeWeight; 2]),
    /// Read-only after load. Copied exclusively on `StagePool::copy_stream`. Thus sequential
    /// `copy_from_pinned` calls reuse the same stream, and `UngatedExpertStore::drop` drains
    /// and clears `pending` via `complete` before dropping the buffers.
    HostPinned([PinnedBuf; 2]),
    Disk,
}

struct UngatedLayer {
    names: UngatedLayerNames,
    quant: [GgufType; 2],
    slice_bytes: [usize; 2],
    backing: LayerBacking,
}

impl UngatedLayer {
    fn total_bytes(&self, experts: usize) -> u64 {
        (self.slice_bytes[0].saturating_add(self.slice_bytes[1]) as u64)
            .saturating_mul(experts as u64)
    }

    fn resident_vram_bytes(&self) -> u64 {
        match &self.backing {
            LayerBacking::Resident([up, down]) => {
                (up.active_bytes() as u64).saturating_add(down.active_bytes() as u64)
            }
            LayerBacking::HostMapped(_) | LayerBacking::HostPinned(_) | LayerBacking::Disk => 0,
        }
    }
}

/// Returns `(start_idx, len)` spans of consecutive ascending expert IDs within `experts`.
fn contiguous_expert_runs(experts: &[u16]) -> Vec<(usize, usize)> {
    let mut runs = Vec::new();
    let mut start = 0usize;
    while start < experts.len() {
        let mut end = start + 1;
        while end < experts.len() && usize::from(experts[end]) == usize::from(experts[end - 1]) + 1
        {
            end += 1;
        }
        runs.push((start, end - start));
        start = end;
    }
    runs
}

/// Returns `(slot_bytes, total_bytes)` for the page-locked host DMA ring.
/// Rejects arithmetic overflow in `max_slice * RING_BATCH * RING_DEPTH`.
fn stage_host_ring_bytes(max_slice: usize) -> Result<(usize, u64), EngError> {
    let slot_bytes = max_slice
        .checked_mul(RING_BATCH)
        .ok_or_else(|| EngError::MemoryPlan("ungated stage: ring slot overflows".into()))?;
    let total = (slot_bytes as u64)
        .checked_mul(RING_DEPTH as u64)
        .ok_or_else(|| EngError::MemoryPlan("ungated stage: ring total overflows".into()))?;
    Ok((slot_bytes, total))
}

/// Returns the minimum count of trailing pinned layers whose summed bytes reach `need_bytes`.
/// Returns `0` for `need_bytes == 0` and `pinned_sizes.len()` for totals below `need_bytes`.
fn trailing_unpins_for_disk_ring(pinned_sizes: &[u64], need_bytes: u64) -> usize {
    if need_bytes == 0 {
        return 0;
    }
    let mut reclaimed = 0u64;
    let mut count = 0usize;
    for &bytes in pinned_sizes.iter().rev() {
        reclaimed = reclaimed.saturating_add(bytes);
        count += 1;
        if reclaimed >= need_bytes {
            break;
        }
    }
    count
}

/// Selects cold layer indices in `cold_bytes` to pin in host RAM via shared
/// [`layer_rung::plan_host_pinned_with_spare`]. Always reserves [`CUDA_HOST_STAGING_RESERVE`] and
/// deducts `disk_ring_bytes` for any plan that leaves a cold layer on disk.
fn plan_host_pinned_layers(
    cold_bytes: &[u64],
    host_budget_bytes: u64,
    disk_ring_bytes: u64,
) -> Vec<bool> {
    let after_reserve = host_budget_bytes.saturating_sub(CUDA_HOST_STAGING_RESERVE);
    let all_pinned = layer_rung::plan_host_pinned_with_spare(cold_bytes, after_reserve);
    if all_pinned.iter().all(|&pinned| pinned) {
        return all_pinned;
    }
    layer_rung::plan_host_pinned_with_spare(
        cold_bytes,
        after_reserve.saturating_sub(disk_ring_bytes),
    )
}

/// Advises the OS to drop clean page-cache pages for `name` after VRAM or pinned-RAM copy. This
/// keeps resident layers from double-buffering against remaining disk layers.
fn release_tensor_page_cache(gguf: &GgufWeights, name: &str) {
    let Some(tensor) = gguf.header().tensor(name) else {
        return;
    };
    let file = gguf.file_of(tensor);
    if let Err(err) = page_cache::drop_file_range(file, tensor.abs_offset(), tensor.byte_len()) {
        tracing::warn!(
            tensor = name,
            error = %err,
            "ungated_store: posix_fadvise(DONTNEED) failed; continuing"
        );
    }
}

struct RingSlot {
    buf: PinnedBuf,
    event: DeviceEvent,
    pending: bool,
}

struct StageSlot {
    bank: ExpertBank,
    ready: DeviceEvent,
    consumed: DeviceEvent,
    live: bool,
}

struct StagePool {
    banks: [StageSlot; 2],
    copy_stream: DeviceStream,
    ring: Vec<RingSlot>,
    ring_cursor: usize,
    stage_cursor: usize,
    vram_bytes: u64,
    pinned_bytes: u64,
}

impl StagePool {
    fn new(
        ctx: &CudaContext,
        base_geom: ExpertBankGeometry,
        quants: &[[GgufType; 2]],
        cap: usize,
        has_disk_layers: bool,
    ) -> Result<Self, EngError> {
        let widest = ExpertBankGeometry::widest_ungated(base_geom, quants)?;
        let [up_b, down_b] = widest.ungated_slice_bytes()?;
        let max_slice = up_b.max(down_b);
        let (ring, ring_total) = if has_disk_layers {
            let (slot_bytes, total) = stage_host_ring_bytes(max_slice)?;
            if let Ok(facts) = HostFacts::read("ungated stage pool", "UngatedExpertStore") {
                facts.admit_payload(total, "ungated stage pinned ring")?;
            }
            let mut ring = Vec::with_capacity(RING_DEPTH);
            for _ in 0..RING_DEPTH {
                ring.push(RingSlot {
                    buf: ctx.pinned_buf(slot_bytes)?,
                    event: ctx.host_sync_event()?,
                    pending: false,
                });
            }
            (ring, total)
        } else {
            (Vec::new(), 0)
        };
        let bank0 = ExpertBank::new_ungated(ctx, widest, cap)?;
        let bank1 = ExpertBank::new_ungated(ctx, widest, cap)?;
        let vram_bytes = bank0.total_bytes().saturating_add(bank1.total_bytes());
        let banks = [
            StageSlot {
                bank: bank0,
                ready: ctx.event()?,
                consumed: ctx.event()?,
                live: false,
            },
            StageSlot {
                bank: bank1,
                ready: ctx.event()?,
                consumed: ctx.event()?,
                live: false,
            },
        ];
        Ok(Self {
            banks,
            copy_stream: ctx.stream()?,
            ring,
            ring_cursor: 0,
            stage_cursor: 0,
            vram_bytes,
            pinned_bytes: ring_total,
        })
    }

    fn drain(&mut self) {
        let _ = self.copy_stream.synchronize();
        for slot in &mut self.ring {
            if slot.pending && slot.buf.complete(&self.copy_stream).is_ok() {
                slot.pending = false;
            }
        }
    }

    fn stage_pinned_chunk(
        &mut self,
        ctx: &CudaContext,
        compute_stream: &DeviceStream,
        pinned: &mut [PinnedBuf; 2],
        slice_bytes: [usize; 2],
        experts: &[u16],
    ) -> Result<(usize, u64), EngError> {
        let bank_idx = self.stage_cursor & 1;
        let slots_cap = self.banks[bank_idx].bank.slots_of();
        if experts.is_empty() || experts.len() > slots_cap {
            return Err(EngError::BadRequest(format!(
                "ungated stage: invalid expert batch len {} for bank capacity {slots_cap}",
                experts.len()
            )));
        }
        self.stage_cursor ^= 1;
        let runs = contiguous_expert_runs(experts);
        let res = (|| -> Result<u64, EngError> {
            let stage = &mut self.banks[bank_idx];
            if stage.live {
                self.copy_stream.wait(&stage.consumed)?;
            }
            let [up_pin, down_pin] = pinned;
            let mut dma_bytes = 0u64;
            for (src_pin, sb, dst_buf) in [
                (up_pin, slice_bytes[0], stage.bank.up().buffer()),
                (down_pin, slice_bytes[1], stage.bank.down().buffer()),
            ] {
                for &(run_start, count) in &runs {
                    let src_off =
                        usize::from(experts[run_start])
                            .checked_mul(sb)
                            .ok_or_else(|| {
                                EngError::BadRequest(
                                    "ungated stage: pinned src offset overflow".into(),
                                )
                            })?;
                    let batch_bytes = count.checked_mul(sb).ok_or_else(|| {
                        EngError::BadRequest("ungated stage: pinned batch bytes overflow".into())
                    })?;
                    let dst_off = run_start.checked_mul(sb).ok_or_else(|| {
                        EngError::BadRequest("ungated stage: pinned dst offset overflow".into())
                    })?;
                    let dst = dst_buf.range(dst_off, batch_bytes)?;
                    ctx.copy_from_pinned(&self.copy_stream, src_pin, src_off, dst)?;
                    dma_bytes = dma_bytes.saturating_add(batch_bytes as u64);
                }
            }
            self.copy_stream.record(&stage.ready)?;
            compute_stream.wait(&stage.ready)?;
            Ok(dma_bytes)
        })();
        match res {
            Ok(dma_bytes) => Ok((bank_idx, dma_bytes)),
            Err(err) => {
                self.drain();
                Err(err)
            }
        }
    }

    fn stage_disk_chunk(
        &mut self,
        ctx: &CudaContext,
        compute_stream: &DeviceStream,
        gguf: &GgufWeights,
        names: &UngatedLayerNames,
        slice_bytes: [usize; 2],
        experts: &[u16],
    ) -> Result<(usize, u64), EngError> {
        let bank_idx = self.stage_cursor & 1;
        let slots_cap = self.banks[bank_idx].bank.slots_of();
        if experts.is_empty() || experts.len() > slots_cap {
            return Err(EngError::BadRequest(format!(
                "ungated stage: invalid expert batch len {} for bank capacity {slots_cap}",
                experts.len()
            )));
        }
        if self.ring.is_empty() {
            return Err(EngError::Backend {
                operation: "ungated_store",
                message: "disk staging ring is not allocated".into(),
            });
        }
        self.stage_cursor ^= 1;
        let res = (|| -> Result<u64, EngError> {
            let stage = &mut self.banks[bank_idx];
            if stage.live {
                self.copy_stream.wait(&stage.consumed)?;
            }
            let mut dma_bytes = 0u64;
            for (name, slice_bytes, dst_buf) in [
                (&names.up, slice_bytes[0], stage.bank.up().buffer()),
                (&names.down, slice_bytes[1], stage.bank.down().buffer()),
            ] {
                for (batch_idx, batch) in experts.chunks(RING_BATCH).enumerate() {
                    let batch_bytes = batch.len().checked_mul(slice_bytes).ok_or_else(|| {
                        EngError::BadRequest("ungated stage: batch bytes overflow".into())
                    })?;
                    let first_slot = batch_idx * RING_BATCH;
                    let slot_idx = self.ring_cursor % self.ring.len();
                    self.ring_cursor = self.ring_cursor.wrapping_add(1);
                    let ring_slot = &mut self.ring[slot_idx];
                    if ring_slot.pending {
                        ring_slot.buf.wait(&ring_slot.event)?;
                        ring_slot.pending = false;
                    }
                    ring_slot.buf.fill_range(0, batch_bytes, |dst| {
                        gguf.read_tensor_runs(name, slice_bytes, batch, dst)
                    })?;
                    let dst = dst_buf.range(first_slot * slice_bytes, batch_bytes)?;
                    ctx.copy_from_pinned(&self.copy_stream, &mut ring_slot.buf, 0, dst)?;
                    ring_slot.pending = true;
                    self.copy_stream.record(&ring_slot.event)?;
                    dma_bytes = dma_bytes.saturating_add(batch_bytes as u64);
                }
            }
            self.copy_stream.record(&stage.ready)?;
            compute_stream.wait(&stage.ready)?;
            Ok(dma_bytes)
        })();
        match res {
            Ok(dma_bytes) => Ok((bank_idx, dma_bytes)),
            Err(err) => {
                // Drain partial H2D copies so `ring_slot.pending` never wedges on a stale event.
                self.drain();
                Err(err)
            }
        }
    }
}

impl Drop for StagePool {
    fn drop(&mut self) {
        self.drain();
    }
}

/// Shared CUDA store owning 2-stack ungated MoE layers (`[up, down]`).
pub(crate) struct UngatedExpertStore {
    cfg: UngatedStoreConfig,
    gguf: Arc<GgufWeights>,
    // Field order matters: `stages` drops first, synchronizing `copy_stream` before any
    // `LayerBacking::HostPinned` `PinnedBuf` is freed.
    stages: Option<StagePool>,
    layers: Vec<UngatedLayer>,
    ledger: Option<(Arc<ResourceLedger>, ResourceOwnerId)>,
    device_resident_bytes: u64,
    host_pinned_expert_bytes: u64,
    dma_bytes: Cell<u64>,
    pinned_stage_calls: Cell<u64>,
    disk_stage_calls: Cell<u64>,
}

fn stack_quant_tensor<'a>(
    gguf: &GgufWeights,
    name: &'a str,
    n_rows_per_expert: usize,
    k: usize,
    n_experts: usize,
) -> Result<QuantTensor<'a>, EngError> {
    let tensor = gguf
        .header()
        .tensor(name)
        .ok_or_else(|| EngError::Checkpoint(format!("ungated_store: missing tensor {name}")))?;
    let total_rows = n_rows_per_expert
        .checked_mul(n_experts)
        .ok_or_else(|| EngError::BadRequest(format!("ungated_store: rows overflow for {name}")))?;
    let source_len = usize::try_from(tensor.byte_len()).map_err(|_| {
        EngError::Checkpoint(format!("ungated_store: byte_len overflow for {name}"))
    })?;
    Ok(QuantTensor {
        name,
        ty: tensor.ggml_type(),
        n_rows: total_rows,
        k,
        source_len,
    })
}

fn upload_stack(
    ctx: &CudaContext,
    gguf: &GgufWeights,
    name: &str,
    n_rows_per_expert: usize,
    k: usize,
    n_experts: usize,
) -> Result<NativeWeight, EngError> {
    let qt = stack_quant_tensor(gguf, name, n_rows_per_expert, k, n_experts)?;
    let read_threads = crate::family::project::cuda::load_read_threads();
    let mut read = |offset: usize, out: &mut [u8]| {
        gguf.read_range_parallel(name, offset as u64, out, read_threads)
    };
    Ok(ctx
        .upload_native(qt, CHUNK_LIMIT, &mut read)?
        .with_experts(Some(n_experts)))
}

fn upload_mapped_stack(
    ctx: &CudaContext,
    gguf: &GgufWeights,
    name: &str,
    n_rows_per_expert: usize,
    k: usize,
    n_experts: usize,
) -> Result<NativeWeight, EngError> {
    let qt = stack_quant_tensor(gguf, name, n_rows_per_expert, k, n_experts)?;
    let mut read = |offset: usize, out: &mut [u8]| gguf.read_range(name, offset as u64, out);
    Ok(ctx
        .upload_native_mapped(qt, PINNED_FILL_CHUNK, &mut read)?
        .with_experts(Some(n_experts)))
}

fn resolve_host_mapped(raw: Option<&str>) -> bool {
    let env_override = match parse_tristate_switch(HOST_MAPPED_ENV, raw) {
        Ok(val) => val,
        Err(err) => {
            tracing::warn!(
                env = HOST_MAPPED_ENV,
                error = %err.describe(),
                "ungated_store: ignoring invalid switch override; keeping default"
            );
            None
        }
    };
    resolve_qualified_switch(env_override, false)
}

fn dedup_sorted_valid_ids(raw_ids: &[i32], experts: usize) -> Vec<u16> {
    let mut out: Vec<u16> = raw_ids
        .iter()
        .copied()
        .filter(|&id| id >= 0 && (id as usize) < experts)
        .map(|id| id as u16)
        .collect();
    out.sort_unstable();
    out.dedup();
    out
}

fn checked_f32_bytes(label: &str, a: usize, b: usize) -> Result<usize, EngError> {
    a.checked_mul(b)
        .and_then(|v| v.checked_mul(F32))
        .ok_or_else(|| EngError::BadRequest(format!("ungated_store: {label} bytes overflow")))
}

fn i32_slice_bytes(vals: &[i32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn f32_slice_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

impl UngatedExpertStore {
    /// Opens `layer_names` using the first `cfg.resident_layers` layers in VRAM and staging the
    /// remainder through two ping-pong ungated [`ExpertBank`]s. With every layer in VRAM, it uses
    /// zero staging VRAM.
    pub(crate) fn from_gguf(
        ctx: &CudaContext,
        gguf: Arc<GgufWeights>,
        layer_names: &[UngatedLayerNames],
        cfg: UngatedStoreConfig,
    ) -> Result<Self, EngError> {
        cfg.validate()?;
        if layer_names.is_empty() {
            return Err(EngError::BadRequest(
                "ungated expert store: at least one layer is required".into(),
            ));
        }
        let mut layers = Vec::with_capacity(layer_names.len());
        let mut cold_bytes = Vec::new();
        let mut max_cold_slice = 0usize;
        let mut device_resident_bytes = 0u64;
        for (idx, names) in layer_names.iter().enumerate() {
            let up_t = gguf.header().tensor(&names.up).ok_or_else(|| {
                EngError::Checkpoint(format!("ungated_store: missing {}", names.up))
            })?;
            let down_t = gguf.header().tensor(&names.down).ok_or_else(|| {
                EngError::Checkpoint(format!("ungated_store: missing {}", names.down))
            })?;
            let quant = [up_t.ggml_type(), down_t.ggml_type()];
            let geom = ExpertBankGeometry {
                hidden: cfg.hidden,
                inter: cfg.inter,
                top_k: cfg.top_k,
                quant: [GgufType::F32, quant[0], quant[1]],
            };
            let slice_bytes = geom.ungated_slice_bytes()?;
            let backing = if idx < cfg.resident_layers {
                let up_w = upload_stack(ctx, &gguf, &names.up, cfg.inter, cfg.hidden, cfg.experts)?;
                let down_w =
                    upload_stack(ctx, &gguf, &names.down, cfg.hidden, cfg.inter, cfg.experts)?;
                device_resident_bytes = device_resident_bytes
                    .saturating_add(up_w.active_bytes() as u64)
                    .saturating_add(down_w.active_bytes() as u64);
                release_tensor_page_cache(&gguf, &names.up);
                release_tensor_page_cache(&gguf, &names.down);
                LayerBacking::Resident([up_w, down_w])
            } else {
                for (name, got, slice) in [
                    (&names.up, up_t.byte_len(), slice_bytes[0]),
                    (&names.down, down_t.byte_len(), slice_bytes[1]),
                ] {
                    let want = (cfg.experts as u64)
                        .checked_mul(slice as u64)
                        .ok_or_else(|| {
                            EngError::Checkpoint(format!(
                                "ungated_store: expected size overflow for {name}"
                            ))
                        })?;
                    if got != want {
                        return Err(EngError::Checkpoint(format!(
                            "ungated_store: tensor {name} has {got} bytes, expected {want}"
                        )));
                    }
                }
                cold_bytes.push(up_t.byte_len().saturating_add(down_t.byte_len()));
                max_cold_slice = max_cold_slice.max(slice_bytes[0].max(slice_bytes[1]));
                LayerBacking::Disk
            };
            layers.push(UngatedLayer {
                names: names.clone(),
                quant,
                slice_bytes,
                backing,
            });
        }

        let disk_ring_bytes = if cold_bytes.is_empty() {
            0
        } else {
            stage_host_ring_bytes(max_cold_slice)?.1
        };
        let pin_mask = plan_host_pinned_layers(&cold_bytes, cfg.host_budget_bytes, disk_ring_bytes);
        let planned_all_pinned = pin_mask.iter().all(|&p| p);
        let mut host_pinned_expert_bytes = 0u64;
        let mut pinned_layers: Vec<(usize, u64)> = Vec::new();
        let mut cold_idx = 0usize;
        let mut pinning_stopped = false;
        for (layer_idx, layer) in layers.iter_mut().enumerate() {
            if !matches!(layer.backing, LayerBacking::Disk) {
                continue;
            }
            let want_pin = pin_mask.get(cold_idx).copied().unwrap_or(false);
            cold_idx += 1;
            if !want_pin || pinning_stopped {
                continue;
            }
            match pin_cold_layer(ctx, &gguf, cfg, layer_idx, layer)? {
                Some((backing, bytes)) => {
                    host_pinned_expert_bytes = host_pinned_expert_bytes.saturating_add(bytes);
                    pinned_layers.push((layer_idx, bytes));
                    layer.backing = backing;
                }
                None => pinning_stopped = true,
            }
        }
        if planned_all_pinned && pinning_stopped && disk_ring_bytes > 0 {
            let static_unused = cfg
                .host_budget_bytes
                .saturating_sub(CUDA_HOST_STAGING_RESERVE)
                .saturating_sub(host_pinned_expert_bytes);
            let unused_budget = match HostFacts::read("ungated stage pool", "UngatedExpertStore") {
                Ok(facts) => facts.payload_spare().min(static_unused),
                Err(_) => static_unused,
            };
            if unused_budget < disk_ring_bytes {
                let shortfall = disk_ring_bytes - unused_budget;
                let sizes: Vec<u64> = pinned_layers.iter().map(|&(_, b)| b).collect();
                let unpin_count = trailing_unpins_for_disk_ring(&sizes, shortfall);
                let mut reclaimed = 0u64;
                for _ in 0..unpin_count {
                    if let Some((idx, bytes)) = pinned_layers.pop() {
                        layers[idx].backing = LayerBacking::Disk;
                        host_pinned_expert_bytes = host_pinned_expert_bytes.saturating_sub(bytes);
                        reclaimed = reclaimed.saturating_add(bytes);
                    }
                }
                if unpin_count > 0 {
                    tracing::warn!(
                        unpin_count,
                        reclaimed_bytes = reclaimed,
                        disk_ring_bytes,
                        shortfall,
                        "ungated_store: unpinned trailing cold layers to reserve host DMA ring after pinning stopped"
                    );
                }
            }
        }

        let stage_quants: Vec<[GgufType; 2]> = layers
            .iter()
            .filter(|l| matches!(l.backing, LayerBacking::HostPinned(_) | LayerBacking::Disk))
            .map(|l| l.quant)
            .collect();
        let has_disk_layers = layers
            .iter()
            .any(|l| matches!(l.backing, LayerBacking::Disk));
        let stages = if stage_quants.is_empty() {
            None
        } else {
            let base_geom = ExpertBankGeometry {
                hidden: cfg.hidden,
                inter: cfg.inter,
                top_k: cfg.top_k,
                quant: [GgufType::F32, stage_quants[0][0], stage_quants[0][1]],
            };
            Some(StagePool::new(
                ctx,
                base_geom,
                &stage_quants,
                cfg.stage_slots,
                has_disk_layers,
            )?)
        };
        Ok(Self {
            cfg,
            gguf,
            stages,
            layers,
            ledger: None,
            device_resident_bytes,
            host_pinned_expert_bytes,
            dma_bytes: Cell::new(0),
            pinned_stage_calls: Cell::new(0),
            disk_stage_calls: Cell::new(0),
        })
    }

    pub(crate) fn bind_resource_ledger(
        &mut self,
        ledger: &Arc<ResourceLedger>,
        adopt_preallocated: bool,
    ) {
        if let Some((prev, owner)) = self.ledger.take() {
            prev.remove_owner_overlay(owner);
        }
        let owner = ledger.register_owner(ResourceOwnerKind::ExpertPool, "ungated_expert_store");
        self.ledger = Some((Arc::clone(ledger), owner));
        self.sync_resource_ledger(adopt_preallocated);
    }

    pub(crate) fn sync_resource_ledger(&self, adopt_preallocated: bool) {
        let Some((ledger, owner)) = self.ledger.as_ref() else {
            return;
        };
        let logical_expert_bytes = self.layers.iter().fold(0u64, |acc, l| {
            acc.saturating_add(l.total_bytes(self.cfg.experts))
        });
        let resident_blocks = self
            .layers
            .iter()
            .filter(|l| matches!(l.backing, LayerBacking::Resident(_)))
            .count()
            .saturating_mul(self.cfg.experts);
        let staging_bytes = self.staging_vram_bytes();
        let occupancy = LayerOccupancySnapshot {
            resident_bytes: self.device_resident_bytes,
            staging_bytes,
            reclaimable_bytes: self.device_resident_bytes,
            temporary_peak_bytes: staging_bytes,
            resident_blocks,
            ..LayerOccupancySnapshot::default()
        };
        ledger.record_expert_residency_for_owner(
            Some(*owner),
            ExpertResidencyLedgerInput {
                logical_expert_bytes,
                occupancy,
                device_staging_bytes: 0,
                device_staging_reclaimable_bytes: 0,
                host_pinned_expert_bytes: self.host_pinned_expert_bytes,
                host_pinned_staging_bytes: self.pinned_host_bytes(),
                host_pageable_staging_bytes: 0,
                transient_migration_bytes: 0,
                adopt_preallocated,
            },
        );
    }

    pub(crate) fn config(&self) -> UngatedStoreConfig {
        self.cfg
    }

    pub(crate) fn resource_ledger(&self) -> Option<Arc<ResourceLedger>> {
        self.ledger.as_ref().map(|(ledger, _)| Arc::clone(ledger))
    }

    pub(crate) fn layer_count(&self) -> usize {
        self.layers.len()
    }

    /// Maps dense routed-layer indices to physical GGUF block indices parsed from `names.up`.
    /// Uses dense `0..layers.len()` for non-unique or non-numeric `blk.<N>` prefixes.
    pub(crate) fn layer_map(&self) -> Vec<usize> {
        let names: Vec<&str> = self.layers.iter().map(|l| l.names.up.as_str()).collect();
        layer_map_from_names(&names)
    }

    /// Opens the shared step-level MoE heat observer for this store's routed layers.
    pub(crate) fn open_moe_heat(
        &self,
        ctx: &CudaContext,
        family: &str,
        kv_bytes_per_cell: u64,
    ) -> Result<Option<StepMoeHeat>, EngError> {
        if self.layers.is_empty() {
            return Ok(None);
        }
        let total_routed_bytes = self.layers.iter().fold(0u64, |acc, layer| {
            acc.saturating_add(layer.total_bytes(self.cfg.experts))
        });
        let total_experts = (self.layers.len() as u64)
            .saturating_mul(self.cfg.experts as u64)
            .max(1);
        let mean_expert_bytes = (total_routed_bytes / total_experts).max(1);
        StepMoeHeat::open_with_default_granule(
            ctx,
            family,
            self.layers.len(),
            self.cfg.experts,
            self.cfg.top_k,
            mean_expert_bytes,
            kv_bytes_per_cell.max(1),
            false,
        )
    }

    #[cfg(target_os = "linux")]
    fn gguf_architecture(&self) -> Option<&str> {
        match self.gguf.header().meta("general.architecture") {
            Some(MetaValue::String(arch)) => Some(arch.as_str()),
            _ => None,
        }
    }

    #[cfg(target_os = "linux")]
    fn resolve_cassette_layer(&self, tensor: &str) -> Option<(usize, usize)> {
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            if layer.names.up == tensor {
                return Some((layer_idx, 0));
            }
            if layer.names.down == tensor {
                return Some((layer_idx, 1));
            }
        }
        None
    }

    #[cfg(target_os = "linux")]
    fn validate_cassette_entry_at(
        &self,
        layer_idx: usize,
        stack_idx: usize,
        entry: &CassetteEntry,
    ) -> Result<usize, EngError> {
        let layer = &self.layers[layer_idx];
        let slice_bytes = layer.slice_bytes[stack_idx];
        let offset = check_cassette_slice_bounds(
            &entry.tensor,
            entry.slot,
            entry.byte_len,
            &entry.tensor_type,
            slice_bytes,
            layer.quant[stack_idx],
            self.cfg.experts,
        )?;
        let expected_bytes = slice_bytes.checked_mul(self.cfg.experts).ok_or_else(|| {
            EngError::BadRequest("cassette expected tensor byte length overflow".into())
        })?;
        let end = offset
            .checked_add(entry.byte_len)
            .ok_or_else(|| EngError::BadRequest("cassette slice end overflow".into()))?;
        match &layer.backing {
            LayerBacking::Resident(pair) | LayerBacking::HostMapped(pair) => {
                let buf = pair[stack_idx].buffer();
                if !matches!(
                    buf.backing(),
                    BufferBacking::Device | BufferBacking::HostMapped
                ) {
                    return Err(EngError::BadRequest(format!(
                        "cassette slice IO over {} buffers is not supported yet for {}",
                        buf.backing().label(),
                        entry.tensor
                    )));
                }
                if buf.bytes() != expected_bytes || end > buf.bytes() {
                    return Err(EngError::BadRequest(format!(
                        "cassette tensor {} size mismatch: engine holds {} bytes, expected {expected_bytes}",
                        entry.tensor,
                        buf.bytes()
                    )));
                }
            }
            LayerBacking::HostPinned(pair) => {
                if pair[stack_idx].len() != expected_bytes || end > pair[stack_idx].len() {
                    return Err(EngError::BadRequest(format!(
                        "cassette tensor {} pinned size mismatch: engine holds {} bytes, expected {expected_bytes}",
                        entry.tensor,
                        pair[stack_idx].len()
                    )));
                }
            }
            LayerBacking::Disk => {
                return Err(EngError::BadRequest(format!(
                    "cassette tensor {} is Disk-backed (read-only); resident, host-mapped, or host-pinned backing required",
                    entry.tensor
                )));
            }
        }
        Ok(offset)
    }

    #[cfg(target_os = "linux")]
    fn validate_cassette_entry(&self, entry: &CassetteEntry) -> Result<bool, EngError> {
        let Some((layer_idx, stack_idx)) = self.resolve_cassette_layer(&entry.tensor) else {
            return Ok(false);
        };
        self.validate_cassette_entry_at(layer_idx, stack_idx, entry)?;
        Ok(true)
    }

    #[cfg(target_os = "linux")]
    fn prepare_cassette_io(
        &mut self,
        stream: &DeviceStream,
        synced: &mut bool,
        entry: &CassetteEntry,
        payload_len: usize,
        op_label: &str,
    ) -> Result<Option<(usize, usize, usize)>, EngError> {
        let Some((layer_idx, stack_idx)) = self.resolve_cassette_layer(&entry.tensor) else {
            return Ok(None);
        };
        let offset = self.validate_cassette_entry_at(layer_idx, stack_idx, entry)?;
        if payload_len != entry.byte_len {
            return Err(EngError::BadRequest(format!(
                "cassette {op_label} buffer length {payload_len} does not match entry byte_len {}",
                entry.byte_len
            )));
        }
        if !*synced {
            stream.synchronize()?;
            *synced = true;
        }
        let is_pinned = matches!(self.layers[layer_idx].backing, LayerBacking::HostPinned(_));
        if is_pinned && let Some(stages) = self.stages.as_mut() {
            // `drain()` ignores copy-stream errors; `pair[stack_idx].complete(cs)?` propagates them.
            stages.drain();
        }
        Ok(Some((layer_idx, stack_idx, offset)))
    }

    #[cfg(target_os = "linux")]
    fn read_cassette_slice(
        &mut self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        synced: &mut bool,
        entry: &CassetteEntry,
        out: &mut [u8],
    ) -> Result<bool, EngError> {
        let Some((layer_idx, stack_idx, offset)) =
            self.prepare_cassette_io(stream, synced, entry, out.len(), "read")?
        else {
            return Ok(false);
        };
        let copy_stream = self.stages.as_ref().map(|s| &s.copy_stream);
        match &mut self.layers[layer_idx].backing {
            LayerBacking::Resident(pair) | LayerBacking::HostMapped(pair) => {
                ctx.download_range(pair[stack_idx].buffer().range(offset, entry.byte_len)?, out)?;
            }
            LayerBacking::HostPinned(pair) => {
                if let Some(cs) = copy_stream {
                    pair[stack_idx].complete(cs)?;
                }
                pair[stack_idx].read(offset, out)?;
            }
            LayerBacking::Disk => {
                return Err(EngError::BadRequest(format!(
                    "cassette tensor {} is Disk-backed (read-only); resident, host-mapped, or host-pinned backing required",
                    entry.tensor
                )));
            }
        }
        Ok(true)
    }

    #[cfg(target_os = "linux")]
    fn write_cassette_slice(
        &mut self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        synced: &mut bool,
        entry: &CassetteEntry,
        data: &[u8],
    ) -> Result<bool, EngError> {
        let Some((layer_idx, stack_idx, offset)) =
            self.prepare_cassette_io(stream, synced, entry, data.len(), "write")?
        else {
            return Ok(false);
        };
        let copy_stream = self.stages.as_ref().map(|s| &s.copy_stream);
        match &mut self.layers[layer_idx].backing {
            LayerBacking::Resident(pair) | LayerBacking::HostMapped(pair) => {
                ctx.upload_at(pair[stack_idx].buffer(), offset, data)?;
            }
            LayerBacking::HostPinned(pair) => {
                if let Some(cs) = copy_stream {
                    pair[stack_idx].complete(cs)?;
                }
                pair[stack_idx].fill_range(offset, data.len(), |dst| {
                    dst.copy_from_slice(data);
                    Ok(())
                })?;
            }
            LayerBacking::Disk => {
                return Err(EngError::BadRequest(format!(
                    "cassette tensor {} is Disk-backed (read-only); resident, host-mapped, or host-pinned backing required",
                    entry.tensor
                )));
            }
        }
        Ok(true)
    }

    pub(crate) fn resident_layer_count(&self) -> usize {
        self.layers
            .iter()
            .filter(|l| matches!(l.backing, LayerBacking::Resident(_)))
            .count()
    }

    pub(crate) fn host_mapped_enabled() -> bool {
        match std::env::var_os(HOST_MAPPED_ENV) {
            None => false,
            Some(os) => match os.to_str() {
                Some(s) => resolve_host_mapped(Some(s)),
                None => {
                    tracing::warn!(
                        env = HOST_MAPPED_ENV,
                        "ungated_store: ignoring non-UTF-8 switch override; keeping default"
                    );
                    false
                }
            },
        }
    }

    pub(crate) fn host_mapped_layer_count(&self) -> usize {
        self.layers
            .iter()
            .filter(|l| matches!(l.backing, LayerBacking::HostMapped(_)))
            .count()
    }

    pub(crate) fn host_pinned_layer_count(&self) -> usize {
        self.layers
            .iter()
            .filter(|l| matches!(l.backing, LayerBacking::HostPinned(_)))
            .count()
    }

    pub(crate) fn disk_layer_count(&self) -> usize {
        self.layers
            .iter()
            .filter(|l| matches!(l.backing, LayerBacking::Disk))
            .count()
    }

    pub(crate) fn is_layer_resident(&self, layer_idx: usize) -> bool {
        self.layers
            .get(layer_idx)
            .is_some_and(|l| matches!(l.backing, LayerBacking::Resident(_)))
    }

    pub(crate) fn device_resident_bytes(&self) -> u64 {
        self.device_resident_bytes
    }

    pub(crate) fn host_pinned_expert_bytes(&self) -> u64 {
        self.host_pinned_expert_bytes
    }

    pub(crate) fn staging_vram_bytes(&self) -> u64 {
        self.stages.as_ref().map_or(0, |s| s.vram_bytes)
    }

    pub(crate) fn pinned_host_bytes(&self) -> u64 {
        self.stages.as_ref().map_or(0, |s| s.pinned_bytes)
    }

    pub(crate) fn dma_bytes(&self) -> u64 {
        self.dma_bytes.get()
    }

    pub(crate) fn host_stage_calls(&self) -> u64 {
        self.pinned_stage_calls
            .get()
            .saturating_add(self.disk_stage_calls.get())
    }

    pub(crate) fn pinned_stage_calls(&self) -> u64 {
        self.pinned_stage_calls.get()
    }

    pub(crate) fn disk_stage_calls(&self) -> u64 {
        self.disk_stage_calls.get()
    }

    pub(crate) fn read_host_budget(label: &'static str, root: &'static str) -> u64 {
        match HostFacts::read(label, root) {
            Ok(h) => h.payload_spare(),
            Err(err) => {
                tracing::warn!(error = %err.describe(), "{label}: HostFacts::read failed");
                0
            }
        }
    }

    pub(crate) fn residency_summary(&self) -> String {
        format!(
            "resident={} host_mapped={} host_pinned={} disk={} total={} resident_bytes={} host_pinned_bytes={} staging_vram_bytes={} staging_ring_bytes={} stage_slots={}",
            self.resident_layer_count(),
            self.host_mapped_layer_count(),
            self.host_pinned_layer_count(),
            self.disk_layer_count(),
            self.layers.len(),
            self.device_resident_bytes,
            self.host_pinned_expert_bytes,
            self.staging_vram_bytes(),
            self.pinned_host_bytes(),
            self.cfg.stage_slots,
        )
    }

    /// Runs `layer_idx` for `n` rows reading `x` (`[n, hidden]`), `ids_dev` (`i32[n * top_k]`),
    /// and `weights_dev` (`f32[n * top_k]`), writing `[n, hidden]` into `out`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_layer(
        &mut self,
        io: &StepIo<'_>,
        layer_idx: usize,
        x: Rows<'_>,
        n: usize,
        ids_dev: &DeviceBuffer,
        weights_dev: &DeviceBuffer,
        sc: &UngatedScratch<'_>,
        out: &DeviceBuffer,
    ) -> Result<(), EngError> {
        let cfg = self.cfg;
        if layer_idx >= self.layers.len() || n == 0 {
            return Err(EngError::BadRequest(format!(
                "ungated_store: invalid layer {layer_idx}/{} or n={n}",
                self.layers.len()
            )));
        }
        let h_row_bytes = checked_f32_bytes("hidden row", 1, cfg.hidden)?;
        let h_all_bytes = checked_f32_bytes("hidden all", n, cfg.hidden)?;
        let pick_bytes = checked_f32_bytes("picks", n, cfg.top_k)?;
        let one_pick_bytes = checked_f32_bytes("one pick", 1, cfg.top_k)?;
        let up_bytes = checked_f32_bytes("up_out", cfg.top_k, cfg.inter)?;
        let slot_out_bytes = checked_f32_bytes("slot_out", cfg.top_k, cfg.hidden)?;
        let x_q8_bytes = q8_1_bytes(cfg.hidden, 1)
            .ok_or_else(|| EngError::BadRequest("ungated_store: x q8_1 overflow".into()))?;
        let x_q8_all = q8_1_bytes(cfg.hidden, n)
            .ok_or_else(|| EngError::BadRequest("ungated_store: x all q8_1 overflow".into()))?;
        let down_q8_bytes = q8_1_bytes(cfg.inter, cfg.top_k)
            .ok_or_else(|| EngError::BadRequest("ungated_store: down q8_1 overflow".into()))?;

        // Validate every buffer range before any kernel launch or D2H/H2D copy.
        let _ = (
            x.q8.range(0, x_q8_all)?,
            ids_dev.range(0, pick_bytes)?,
            weights_dev.range(0, pick_bytes)?,
            sc.up_out.range(0, up_bytes)?,
            sc.act.range(0, up_bytes)?,
            sc.down_q8.range(0, down_q8_bytes)?,
            sc.slot_out.range(0, slot_out_bytes)?,
            sc.row_out.range(0, h_row_bytes)?,
            sc.row_acc.range(0, h_row_bytes)?,
            sc.mapped_ids.range(0, one_pick_bytes)?,
            sc.mapped_weights.range(0, one_pick_bytes)?,
            out.range(0, h_all_bytes)?,
        );
        let x_q8_buf = x.q8;

        let layer = &mut self.layers[layer_idx];
        match &mut layer.backing {
            LayerBacking::Resident([up_w, down_w]) | LayerBacking::HostMapped([up_w, down_w]) => {
                let up_ty = up_w.quant();
                let down_ty = down_w.quant();
                let up_len = cfg
                    .experts
                    .checked_mul(layer.slice_bytes[0])
                    .ok_or_else(|| EngError::BadRequest("ungated_store: up len overflow".into()))?;
                let down_len = cfg
                    .experts
                    .checked_mul(layer.slice_bytes[1])
                    .ok_or_else(|| {
                        EngError::BadRequest("ungated_store: down len overflow".into())
                    })?;
                for r in 0..n {
                    let x_row_q8 = x_q8_buf.range(r * x_q8_bytes, x_q8_bytes)?;
                    let ids_r = ids_dev.range(r * one_pick_bytes, one_pick_bytes)?;
                    let w_r = weights_dev.range(r * one_pick_bytes, one_pick_bytes)?;
                    let out_r = out.range(r * h_row_bytes, h_row_bytes)?;
                    launch_slot_ffn(
                        io,
                        cfg,
                        (up_ty, up_w.buffer().range(0, up_len)?),
                        (down_ty, down_w.buffer().range(0, down_len)?),
                        cfg.experts,
                        cfg.top_k,
                        x_row_q8,
                        ids_r,
                        w_r,
                        sc,
                        out_r,
                    )?;
                }
                Ok(())
            }
            backing @ (LayerBacking::HostPinned(_) | LayerBacking::Disk) => {
                let mut raw_id_bytes = vec![0u8; pick_bytes];
                ids_dev.read_at(io.stream, 0, &mut raw_id_bytes)?;
                let raw_ids: Vec<i32> = raw_id_bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|b| i32::from_le_bytes(*b))
                    .collect();
                let unique = dedup_sorted_valid_ids(&raw_ids, cfg.experts);
                let up_ty = QuantType::from_gguf(layer.quant[0]).ok_or_else(|| {
                    EngError::BadRequest(format!(
                        "ungated_store: unsupported up quant {}",
                        layer.quant[0].name()
                    ))
                })?;
                let down_ty = QuantType::from_gguf(layer.quant[1]).ok_or_else(|| {
                    EngError::BadRequest(format!(
                        "ungated_store: unsupported down quant {}",
                        layer.quant[1].name()
                    ))
                })?;
                let stages = self.stages.as_mut().ok_or_else(|| EngError::Backend {
                    operation: "ungated_store",
                    message: "missing stage pool for non-resident layer".into(),
                })?;
                let chunks: Vec<&[u16]> = if unique.is_empty() {
                    Vec::new()
                } else {
                    unique.chunks(cfg.stage_slots).collect()
                };
                if chunks.len() <= 1 {
                    let slot_map: BTreeMap<u16, i32> = chunks
                        .first()
                        .into_iter()
                        .flat_map(|c| c.iter().enumerate())
                        .map(|(slot, &id)| (id, slot as i32))
                        .collect();
                    let (bank_idx, bank_slots) = if let Some(chunk) = chunks.first() {
                        let idx = stage_layer_chunk(
                            stages,
                            io.ctx,
                            io.stream,
                            &self.gguf,
                            backing,
                            &layer.names,
                            layer.slice_bytes,
                            chunk,
                            &self.dma_bytes,
                            &self.pinned_stage_calls,
                            &self.disk_stage_calls,
                        )?;
                        (Some(idx), stages.banks[idx].bank.slots_of())
                    } else {
                        (None, cfg.stage_slots)
                    };
                    let mapped: Vec<i32> = raw_ids
                        .iter()
                        .map(|&id| {
                            if id >= 0 && (id as usize) < cfg.experts {
                                slot_map.get(&(id as u16)).copied().unwrap_or(-1)
                            } else {
                                -1
                            }
                        })
                        .collect();
                    let Some(bank_idx) = bank_idx else {
                        // All router ids were invalid; refuse without launching on an empty bank.
                        return Err(EngError::BadRequest(
                            "ungated_store: router produced no valid expert ids".into(),
                        ));
                    };
                    let mut queued = false;
                    let mut record_ok = true;
                    let res = {
                        let stage = &mut stages.banks[bank_idx];
                        let up_len = bank_slots * layer.slice_bytes[0];
                        let down_len = bank_slots * layer.slice_bytes[1];
                        let inner = (|| -> Result<(), EngError> {
                            for r in 0..n {
                                let row_mapped = &mapped[r * cfg.top_k..(r + 1) * cfg.top_k];
                                sc.mapped_ids.write_at_enqueue(
                                    io.stream,
                                    0,
                                    &i32_slice_bytes(row_mapped),
                                )?;
                                queued = true;
                                launch_slot_ffn(
                                    io,
                                    cfg,
                                    (up_ty, stage.bank.up().buffer().range(0, up_len)?),
                                    (down_ty, stage.bank.down().buffer().range(0, down_len)?),
                                    bank_slots,
                                    cfg.top_k,
                                    x_q8_buf.range(r * x_q8_bytes, x_q8_bytes)?,
                                    sc.mapped_ids.range(0, one_pick_bytes)?,
                                    weights_dev.range(r * one_pick_bytes, one_pick_bytes)?,
                                    sc,
                                    out.range(r * h_row_bytes, h_row_bytes)?,
                                )?;
                            }
                            Ok(())
                        })();
                        if queued {
                            record_ok = io.stream.record(&stage.consumed).is_ok();
                            stage.live = record_ok;
                        }
                        inner
                    };
                    if queued && !record_ok {
                        let _ = io.stream.synchronize();
                        stages.drain();
                    }
                    return res;
                }

                // Multi-chunk path (n >= 2 with > stage_slots unique active experts).
                if raw_ids
                    .iter()
                    .any(|&id| id < 0 || (id as usize) >= cfg.experts)
                {
                    return Err(EngError::BadRequest(
                        "ungated_store: router produced out-of-range expert id in multi-chunk batch"
                            .into(),
                    ));
                }
                let mut raw_w_bytes = vec![0u8; pick_bytes];
                weights_dev.read_at(io.stream, 0, &mut raw_w_bytes)?;
                let raw_weights: Vec<f32> = raw_w_bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|b| f32::from_le_bytes(*b))
                    .collect();
                let mut row_has_data = vec![false; n];
                for chunk in chunks {
                    let slot_map: BTreeMap<u16, i32> = chunk
                        .iter()
                        .enumerate()
                        .map(|(slot, &id)| (id, slot as i32))
                        .collect();
                    let bank_idx = stage_layer_chunk(
                        stages,
                        io.ctx,
                        io.stream,
                        &self.gguf,
                        backing,
                        &layer.names,
                        layer.slice_bytes,
                        chunk,
                        &self.dma_bytes,
                        &self.pinned_stage_calls,
                        &self.disk_stage_calls,
                    )?;
                    let mut queued = false;
                    let mut record_ok = true;
                    let res = {
                        let stage = &mut stages.banks[bank_idx];
                        let bank_slots = stage.bank.slots_of();
                        let up_len = bank_slots * layer.slice_bytes[0];
                        let down_len = bank_slots * layer.slice_bytes[1];
                        let inner = (|| -> Result<(), EngError> {
                            for (r, started) in row_has_data.iter_mut().enumerate() {
                                let mut hit_ids = Vec::with_capacity(cfg.top_k);
                                let mut hit_w = Vec::with_capacity(cfg.top_k);
                                for slot in 0..cfg.top_k {
                                    let idx = r * cfg.top_k + slot;
                                    if let Some(&mapped) = slot_map.get(&(raw_ids[idx] as u16)) {
                                        hit_ids.push(mapped);
                                        hit_w.push(raw_weights[idx]);
                                    }
                                }
                                if hit_ids.is_empty() {
                                    continue;
                                }
                                let used = hit_ids.len();
                                let used_bytes = used * 4;
                                sc.mapped_ids.write_at_enqueue(
                                    io.stream,
                                    0,
                                    &i32_slice_bytes(&hit_ids),
                                )?;
                                sc.mapped_weights.write_at_enqueue(
                                    io.stream,
                                    0,
                                    &f32_slice_bytes(&hit_w),
                                )?;
                                let out_r = out.range(r * h_row_bytes, h_row_bytes)?;
                                let target = if *started {
                                    sc.row_out.range(0, h_row_bytes)?
                                } else {
                                    out_r
                                };
                                queued = true;
                                launch_slot_ffn(
                                    io,
                                    cfg,
                                    (up_ty, stage.bank.up().buffer().range(0, up_len)?),
                                    (down_ty, stage.bank.down().buffer().range(0, down_len)?),
                                    bank_slots,
                                    used,
                                    x_q8_buf.range(r * x_q8_bytes, x_q8_bytes)?,
                                    sc.mapped_ids.range(0, used_bytes)?,
                                    sc.mapped_weights.range(0, used_bytes)?,
                                    sc,
                                    target,
                                )?;
                                if *started {
                                    io.run(BlockOp::vec_add(
                                        cfg.hidden,
                                        out_r,
                                        sc.row_out.range(0, h_row_bytes)?,
                                        sc.row_acc.range(0, h_row_bytes)?,
                                    )?)?;
                                    io.ctx.copy_device_nonoverlapping(
                                        io.stream,
                                        sc.row_acc.range(0, h_row_bytes)?,
                                        out_r,
                                    )?;
                                } else {
                                    *started = true;
                                }
                            }
                            Ok(())
                        })();
                        if queued {
                            record_ok = io.stream.record(&stage.consumed).is_ok();
                            stage.live = record_ok;
                        }
                        inner
                    };
                    if queued && !record_ok {
                        let _ = io.stream.synchronize();
                        stages.drain();
                    }
                    res?;
                }
                Ok(())
            }
        }
    }
}

impl Drop for UngatedExpertStore {
    fn drop(&mut self) {
        if let Some(stages) = self.stages.as_mut() {
            stages.drain();
            for layer in &mut self.layers {
                if let LayerBacking::HostPinned(pins) = &mut layer.backing {
                    for pin in pins {
                        let _ = pin.complete(&stages.copy_stream);
                    }
                }
            }
        }
        if let Some((ledger, owner)) = self.ledger.take() {
            ledger.remove_owner_overlay(owner);
        }
    }
}

fn parse_blk_layer(stack_name: &str) -> Option<usize> {
    let rest = stack_name.strip_prefix("blk.")?;
    let digits = rest.split('.').next()?;
    digits.parse::<usize>().ok()
}

fn layer_map_from_names(names: &[&str]) -> Vec<usize> {
    let mut parsed = Vec::with_capacity(names.len());
    let mut seen = std::collections::HashSet::with_capacity(names.len());
    for name in names {
        match parse_blk_layer(name) {
            Some(idx) if seen.insert(idx) => parsed.push(idx),
            _ => return (0..names.len()).collect(),
        }
    }
    parsed
}

#[cfg(any(target_os = "linux", test))]
fn check_cassette_slice_bounds(
    entry_tensor: &str,
    entry_slot: usize,
    entry_byte_len: usize,
    entry_type: &str,
    slice_bytes: usize,
    quant: GgufType,
    experts: usize,
) -> Result<usize, EngError> {
    if entry_byte_len == 0 {
        return Err(EngError::BadRequest(format!(
            "cassette slice {entry_tensor} has zero length"
        )));
    }
    if entry_slot >= experts {
        return Err(EngError::BadRequest(format!(
            "cassette slice {entry_tensor}[{entry_slot}] exceeds expert_count {experts}"
        )));
    }
    if entry_byte_len != slice_bytes {
        return Err(EngError::BadRequest(format!(
            "cassette slice {entry_tensor} byte_len mismatch: manifest says {entry_byte_len}, engine holds {slice_bytes}"
        )));
    }
    if !quant.name().eq_ignore_ascii_case(entry_type) {
        return Err(EngError::BadRequest(format!(
            "cassette tensor {entry_tensor} dtype mismatch: manifest says {entry_type}, engine holds {}",
            quant.name()
        )));
    }
    entry_slot
        .checked_mul(entry_byte_len)
        .and_then(|off| off.checked_add(entry_byte_len).map(|_| off))
        .ok_or_else(|| EngError::BadRequest("cassette slice offset overflow".into()))
}

#[cfg(target_os = "linux")]
fn validate_dense_cassette_entry<'a>(
    weights: &'a CudaWeights,
    target_experts: Option<usize>,
    entry: &CassetteEntry,
) -> Result<(&'a DeviceBuffer, usize), EngError> {
    let (buf, weight_type_name, weight_experts) = match weights.get(&entry.tensor) {
        Some(CudaWeight::Native { weight, .. }) => (
            weight.buffer(),
            weight.quant().gguf().name(),
            weight.experts(),
        ),
        Some(CudaWeight::Raw { ty, buffer, .. }) => (buffer, ty.name(), None),
        Some(CudaWeight::Tiled { .. }) => {
            return Err(EngError::BadRequest(format!(
                "cassette tensor {} uses tiled layout; native block layout required",
                entry.tensor
            )));
        }
        None => {
            return Err(EngError::BadRequest(format!(
                "cassette tensor {} not loaded on this engine",
                entry.tensor
            )));
        }
    };
    if !matches!(
        buf.backing(),
        BufferBacking::Device | BufferBacking::HostMapped
    ) {
        return Err(EngError::BadRequest(format!(
            "cassette slice IO over {} buffers is not supported yet for {}",
            buf.backing().label(),
            entry.tensor
        )));
    }
    if entry.byte_len == 0 {
        return Err(EngError::BadRequest(format!(
            "cassette slice {} has zero length",
            entry.tensor
        )));
    }
    if !weight_type_name.eq_ignore_ascii_case(&entry.tensor_type) {
        return Err(EngError::BadRequest(format!(
            "cassette tensor {} dtype mismatch: manifest says {}, engine holds {weight_type_name}",
            entry.tensor, entry.tensor_type
        )));
    }
    if let Some(experts) = target_experts.or(weight_experts) {
        let expected_bytes = entry.byte_len.checked_mul(experts).ok_or_else(|| {
            EngError::BadRequest("cassette expected tensor byte length overflow".into())
        })?;
        if experts == 0 || entry.slot >= experts || buf.bytes() != expected_bytes {
            return Err(EngError::BadRequest(format!(
                "cassette tensor {} size mismatch: engine holds {} bytes, expected {expected_bytes} ({experts} experts * {})",
                entry.tensor,
                buf.bytes(),
                entry.byte_len
            )));
        }
    }
    let offset = entry
        .slot
        .checked_mul(entry.byte_len)
        .ok_or_else(|| EngError::BadRequest("cassette slot offset overflow".into()))?;
    let end = offset
        .checked_add(entry.byte_len)
        .ok_or_else(|| EngError::BadRequest("cassette slice end overflow".into()))?;
    if end > buf.bytes() {
        return Err(EngError::BadRequest(format!(
            "cassette slice {}[{}] ({offset}..{end}) exceeds buffer length {}",
            entry.tensor,
            entry.slot,
            buf.bytes()
        )));
    }
    Ok((buf, offset))
}

#[cfg(target_os = "linux")]
struct UngatedCudaCassetteBackend<'a> {
    ctx: &'a CudaContext,
    stream: &'a DeviceStream,
    weights: &'a CudaWeights,
    experts: &'a mut UngatedExpertStore,
    target: CassetteTargetMetadata,
    synced: bool,
    invalidated: bool,
}

#[cfg(target_os = "linux")]
impl UngatedCudaCassetteBackend<'_> {
    fn ensure_synced(&mut self) -> Result<(), EngError> {
        if !self.synced {
            self.stream.synchronize()?;
            self.synced = true;
        }
        Ok(())
    }
}

#[cfg(target_os = "linux")]
impl CassetteBackend for UngatedCudaCassetteBackend<'_> {
    fn validate_manifest(&self, manifest: &CassetteManifest) -> Result<(), EngError> {
        let mut ignored = || {};
        let dense = CudaCassetteBackend::new(
            self.ctx,
            self.stream,
            self.weights,
            None,
            self.target.clone(),
            &mut ignored,
        );
        dense.validate_manifest(manifest)?;
        for entry in &manifest.entries {
            if !self.experts.validate_cassette_entry(entry)? {
                validate_dense_cassette_entry(self.weights, self.target.expert_count, entry)?;
            }
        }
        Ok(())
    }

    fn read_slice(&mut self, entry: &CassetteEntry, out: &mut [u8]) -> Result<(), EngError> {
        if self
            .experts
            .read_cassette_slice(self.ctx, self.stream, &mut self.synced, entry, out)?
        {
            return Ok(());
        }
        let (buf, offset) =
            validate_dense_cassette_entry(self.weights, self.target.expert_count, entry)?;
        if out.len() != entry.byte_len {
            return Err(EngError::BadRequest(format!(
                "cassette read buffer length {} does not match entry byte_len {}",
                out.len(),
                entry.byte_len
            )));
        }
        self.ensure_synced()?;
        self.ctx
            .download_range(buf.range(offset, entry.byte_len)?, out)
    }

    fn write_slice(&mut self, entry: &CassetteEntry, data: &[u8]) -> Result<(), EngError> {
        if self.experts.write_cassette_slice(
            self.ctx,
            self.stream,
            &mut self.synced,
            entry,
            data,
        )? {
            return Ok(());
        }
        let (buf, offset) =
            validate_dense_cassette_entry(self.weights, self.target.expert_count, entry)?;
        if data.len() != entry.byte_len {
            return Err(EngError::BadRequest(format!(
                "cassette write buffer length {} does not match entry byte_len {}",
                data.len(),
                entry.byte_len
            )));
        }
        self.ensure_synced()?;
        self.ctx.upload_at(buf, offset, data)
    }

    fn invalidate_after_swap(&mut self) {
        self.invalidated = true;
    }
}

/// Runs a step-boundary MoE cassette switch over an [`UngatedExpertStore`] and dense weights.
///
/// Validates all entries before any revert or write. Rejects Disk-backed layers, tiled layouts,
/// VMM buffers, and shape or dtype mismatches without mutating state.
#[cfg(target_os = "linux")]
pub(crate) fn execute_ungated_cuda_cassette_op(
    ctx: &CudaContext,
    stream: &DeviceStream,
    weights: &CudaWeights,
    experts: &mut UngatedExpertStore,
    op: &CassetteSelectOp,
) -> CassetteApplyOutcome {
    let target =
        CassetteTargetMetadata::new(experts.gguf_architecture(), Some(experts.cfg.experts));
    let mut backend = UngatedCudaCassetteBackend {
        ctx,
        stream,
        weights,
        experts,
        target,
        synced: false,
        invalidated: false,
    };
    let mut outcome = op.execute_outcome(&mut backend);
    outcome.invalidated |= backend.invalidated;
    outcome
}

fn pin_cold_layer(
    ctx: &CudaContext,
    gguf: &GgufWeights,
    cfg: UngatedStoreConfig,
    layer_idx: usize,
    layer: &UngatedLayer,
) -> Result<Option<(LayerBacking, u64)>, EngError> {
    let up_bytes = cfg
        .experts
        .checked_mul(layer.slice_bytes[0])
        .ok_or_else(|| EngError::MemoryPlan("ungated_store: up pinned bytes overflow".into()))?;
    let down_bytes = cfg
        .experts
        .checked_mul(layer.slice_bytes[1])
        .ok_or_else(|| EngError::MemoryPlan("ungated_store: down pinned bytes overflow".into()))?;
    let warn_stop = |mode: &str, err: &EngError| {
        tracing::warn!(
            layer_idx,
            error = %err.describe(),
            "ungated_store: stopping host {mode} after budget refusal; remaining layers stay on disk"
        );
    };
    if cfg.host_mapped {
        let label = "ungated expert host-mapped layer";
        let layer_host_bytes = (up_bytes as u64)
            .checked_add(down_bytes as u64)
            .ok_or_else(|| {
                EngError::MemoryPlan("ungated_store: mapped layer bytes overflow".into())
            })?;
        if let Ok(facts) = HostFacts::read(label, label)
            && let Err(err @ EngError::MemoryPlan(_)) = facts.admit_payload(layer_host_bytes, label)
        {
            warn_stop("mapping", &err);
            return Ok(None);
        }
        let up_w = match upload_mapped_stack(
            ctx,
            gguf,
            &layer.names.up,
            cfg.inter,
            cfg.hidden,
            cfg.experts,
        ) {
            Ok(buf) => buf,
            Err(err @ EngError::MemoryPlan(_)) => {
                warn_stop("mapping", &err);
                return Ok(None);
            }
            Err(err) => return Err(err),
        };
        let down_w = match upload_mapped_stack(
            ctx,
            gguf,
            &layer.names.down,
            cfg.hidden,
            cfg.inter,
            cfg.experts,
        ) {
            Ok(buf) => buf,
            Err(err @ EngError::MemoryPlan(_)) => {
                drop(up_w);
                warn_stop("mapping", &err);
                return Ok(None);
            }
            Err(err) => return Err(err),
        };
        release_tensor_page_cache(gguf, &layer.names.up);
        release_tensor_page_cache(gguf, &layer.names.down);
        let bytes = (up_w.buffer().host_mapped_bytes() as u64)
            .saturating_add(down_w.buffer().host_mapped_bytes() as u64);
        return Ok(Some((LayerBacking::HostMapped([up_w, down_w]), bytes)));
    }
    let label = "ungated expert pinned layer";
    let up_pin = match read_pinned_buf(ctx, up_bytes, PINNED_FILL_CHUNK, label, |off, dst| {
        gguf.read_range(&layer.names.up, off, dst)
    }) {
        Ok(buf) => buf,
        Err(err @ EngError::MemoryPlan(_)) => {
            warn_stop("pinning", &err);
            return Ok(None);
        }
        Err(err) => return Err(err),
    };
    let down_pin = match read_pinned_buf(ctx, down_bytes, PINNED_FILL_CHUNK, label, |off, dst| {
        gguf.read_range(&layer.names.down, off, dst)
    }) {
        Ok(buf) => buf,
        Err(err @ EngError::MemoryPlan(_)) => {
            drop(up_pin);
            warn_stop("pinning", &err);
            return Ok(None);
        }
        Err(err) => return Err(err),
    };
    release_tensor_page_cache(gguf, &layer.names.up);
    release_tensor_page_cache(gguf, &layer.names.down);
    let bytes = (up_pin.len() as u64).saturating_add(down_pin.len() as u64);
    Ok(Some((LayerBacking::HostPinned([up_pin, down_pin]), bytes)))
}

#[allow(clippy::too_many_arguments)]
fn stage_layer_chunk(
    stages: &mut StagePool,
    ctx: &CudaContext,
    compute_stream: &DeviceStream,
    gguf: &GgufWeights,
    backing: &mut LayerBacking,
    names: &UngatedLayerNames,
    slice_bytes: [usize; 2],
    chunk: &[u16],
    dma_bytes: &Cell<u64>,
    pinned_stage_calls: &Cell<u64>,
    disk_stage_calls: &Cell<u64>,
) -> Result<usize, EngError> {
    let (idx, bytes) = match backing {
        LayerBacking::HostPinned(pins) => {
            let out = stages.stage_pinned_chunk(ctx, compute_stream, pins, slice_bytes, chunk)?;
            pinned_stage_calls.set(pinned_stage_calls.get().saturating_add(1));
            out
        }
        LayerBacking::Disk => {
            let out =
                stages.stage_disk_chunk(ctx, compute_stream, gguf, names, slice_bytes, chunk)?;
            disk_stage_calls.set(disk_stage_calls.get().saturating_add(1));
            out
        }
        LayerBacking::Resident(_) | LayerBacking::HostMapped(_) => unreachable!(),
    };
    dma_bytes.set(dma_bytes.get().saturating_add(bytes));
    Ok(idx)
}

#[allow(clippy::too_many_arguments)]
fn launch_slot_ffn<'a, 'b>(
    io: &StepIo<'a>,
    cfg: UngatedStoreConfig,
    up: (QuantType, crate::kernels::cuda::DeviceRange<'b>),
    down: (QuantType, crate::kernels::cuda::DeviceRange<'b>),
    n_expert: usize,
    n_used: usize,
    x_q8: crate::kernels::cuda::DeviceRange<'b>,
    ids: crate::kernels::cuda::DeviceRange<'b>,
    weights: crate::kernels::cuda::DeviceRange<'b>,
    sc: &UngatedScratch<'b>,
    out: crate::kernels::cuda::DeviceRange<'b>,
) -> Result<(), EngError> {
    let up_bytes = n_used * cfg.inter * F32;
    let down_q8_bytes = q8_1_bytes(cfg.inter, n_used)
        .ok_or_else(|| EngError::BadRequest("ungated_store: down q8_1 overflow".into()))?;
    let slot_out_bytes = n_used * cfg.hidden * F32;
    io.ctx.matvec_expert(
        io.stream,
        ExpertMatvecCall {
            ty: up.0,
            w_stack: up.1,
            ids,
            x_q8,
            x_per_slot: false,
            y: sc.up_out.range(0, up_bytes)?,
            y_slot_stride: cfg.inter,
            k: cfg.hidden,
            rows: cfg.inter,
            n_expert,
            n_used,
            glu_gate: None,
        },
    )?;
    io.run(BlockOp::clamped_relu2(
        n_used * cfg.inter,
        cfg.clamp,
        sc.up_out.range(0, up_bytes)?,
        sc.act.range(0, up_bytes)?,
    )?)?;
    io.ctx.quantize_q8_1_rows(
        io.stream,
        QuantizeCall {
            x: sc.act.range(0, up_bytes)?,
            y: sc.down_q8.range(0, down_q8_bytes)?,
            k: cfg.inter,
            ncols: n_used,
        },
    )?;
    io.ctx.matvec_expert(
        io.stream,
        ExpertMatvecCall {
            ty: down.0,
            w_stack: down.1,
            ids,
            x_q8: sc.down_q8.range(0, down_q8_bytes)?,
            x_per_slot: true,
            y: sc.slot_out.range(0, slot_out_bytes)?,
            y_slot_stride: cfg.hidden,
            k: cfg.inter,
            rows: cfg.hidden,
            n_expert,
            n_used,
            glu_gate: None,
        },
    )?;
    io.run(BlockOp::weighted_sum_rows(
        n_used,
        cfg.hidden,
        sc.slot_out.range(0, slot_out_bytes)?,
        weights,
        out,
    )?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plan_resident_layers_stops_at_first_overflowing_layer() {
        assert_eq!(plan_resident_layers(&[], 100), 0);
        assert_eq!(plan_resident_layers(&[50, 50, 1], 100), 2);
        assert_eq!(plan_resident_layers(&[101, 1], 100), 0);
        assert_eq!(plan_resident_layers(&[10, 20, 30], 100), 3);
        assert_eq!(plan_resident_layers(&[u64::MAX, 1], u64::MAX), 1);
        assert_eq!(plan_resident_layers_with_stage(&[50, 50], 120, 20, 30), 2);
        assert_eq!(plan_resident_layers_with_stage(&[50, 50], 119, 20, 30), 1);
        assert_eq!(
            plan_resident_layers_with_stage(&[u64::MAX, 1], u64::MAX, 0, 0),
            1
        );
    }

    #[test]
    fn ungated_store_config_validation_rejects_bad_geometry() {
        let base = UngatedStoreConfig {
            hidden: 768,
            inter: 4096,
            experts: 512,
            top_k: 8,
            stage_slots: 8,
            resident_layers: 0,
            host_budget_bytes: 0,
            host_mapped: false,
            clamp: 16.0,
        };
        assert!(base.validate().is_ok());
        assert!(
            UngatedStoreConfig {
                hidden: 770,
                ..base
            }
            .validate()
            .is_err()
        );
        assert!(
            UngatedStoreConfig {
                inter: 4090,
                ..base
            }
            .validate()
            .is_err()
        );
        assert!(UngatedStoreConfig { top_k: 0, ..base }.validate().is_err());
        assert!(
            UngatedStoreConfig {
                top_k: 33,
                stage_slots: 33,
                ..base
            }
            .validate()
            .is_err()
        );
        assert!(
            UngatedStoreConfig {
                stage_slots: 7,
                ..base
            }
            .validate()
            .is_err()
        );
        assert!(
            UngatedStoreConfig {
                experts: 65_537,
                ..base
            }
            .validate()
            .is_err()
        );
        assert!(
            UngatedStoreConfig {
                clamp: f32::NAN,
                ..base
            }
            .validate()
            .is_err()
        );
        assert!(
            UngatedStoreConfig {
                clamp: f32::INFINITY,
                ..base
            }
            .validate()
            .is_err()
        );
    }

    #[test]
    fn dedup_sorted_valid_ids_skips_invalid_and_coalesces() {
        assert_eq!(
            dedup_sorted_valid_ids(&[9, -1, 3, 9, 512, 0, 3], 512),
            vec![0, 3, 9]
        );
        assert!(dedup_sorted_valid_ids(&[-1, 512], 512).is_empty());
    }

    #[test]
    fn contiguous_expert_runs_coalesces_adjacent_ids() {
        assert!(contiguous_expert_runs(&[]).is_empty());
        assert_eq!(contiguous_expert_runs(&[5]), vec![(0, 1)]);
        assert_eq!(
            contiguous_expert_runs(&[2, 3, 4, 9, 10]),
            vec![(0, 3), (3, 2)]
        );
        assert_eq!(contiguous_expert_runs(&[0, u16::MAX]), vec![(0, 1), (1, 1)]);
        assert_eq!(
            contiguous_expert_runs(&[u16::MAX, u16::MAX]),
            vec![(0, 1), (1, 1)]
        );
    }

    #[test]
    fn plan_host_pinned_layers_uses_layer_rung_budget() {
        let reserve = CUDA_HOST_STAGING_RESERVE;
        let ring = layer_rung::STAGE_CHUNK_RING_BYTES;
        let disk_ring = 50u64;
        assert!(plan_host_pinned_layers(&[], u64::MAX, disk_ring).is_empty());
        assert_eq!(
            plan_host_pinned_layers(&[100, 100], 0, disk_ring),
            vec![false, false]
        );
        assert_eq!(
            plan_host_pinned_layers(&[100, 100], reserve, disk_ring),
            vec![false, false]
        );
        assert_eq!(
            plan_host_pinned_layers(&[100, 100], reserve + ring, disk_ring),
            vec![false, false]
        );
        assert_eq!(
            plan_host_pinned_layers(&[100], reserve + ring + 99, disk_ring),
            vec![false]
        );
        assert_eq!(
            plan_host_pinned_layers(&[100], reserve + ring + 100, disk_ring),
            vec![true]
        );
        assert_eq!(
            plan_host_pinned_layers(&[100, 100], reserve + ring + 200, disk_ring),
            vec![true, true]
        );
        assert_eq!(
            plan_host_pinned_layers(&[100, 100], reserve + ring + 100, disk_ring),
            vec![false, false]
        );
        assert_eq!(
            plan_host_pinned_layers(&[100, 100], reserve + ring + disk_ring + 99, disk_ring),
            vec![false, false]
        );
        assert_eq!(
            plan_host_pinned_layers(&[100, 100], reserve + ring + disk_ring + 100, disk_ring),
            vec![true, false]
        );
        assert_eq!(
            plan_host_pinned_layers(
                &[100, 100, 100],
                reserve + ring + disk_ring + 199,
                disk_ring
            ),
            vec![true, false, false]
        );
        assert_eq!(
            plan_host_pinned_layers(
                &[100, 100, 100],
                reserve + ring + disk_ring + 200,
                disk_ring
            ),
            vec![true, true, false]
        );
        assert_eq!(
            plan_host_pinned_layers(&[200, 100], reserve + ring + 299, disk_ring),
            vec![true, false]
        );
        assert_eq!(
            plan_host_pinned_layers(&[200, 100], reserve + ring + disk_ring + 199, disk_ring),
            vec![false, true]
        );
        assert_eq!(
            plan_host_pinned_layers(&[200, 100], reserve + ring + disk_ring + 200, disk_ring),
            vec![true, false]
        );
        assert_eq!(
            plan_host_pinned_layers(&[100, 200], reserve + ring + disk_ring + 99, disk_ring),
            vec![false, false]
        );
        assert_eq!(
            plan_host_pinned_layers(&[100, 200], reserve + ring + disk_ring + 100, disk_ring),
            vec![true, false]
        );
        assert_eq!(
            plan_host_pinned_layers(&[100, 200], reserve + ring + disk_ring + 299, disk_ring),
            vec![true, true]
        );
    }

    #[test]
    fn trailing_unpins_for_disk_ring_reclaims_minimum_tail() {
        assert_eq!(trailing_unpins_for_disk_ring(&[], 0), 0);
        assert_eq!(trailing_unpins_for_disk_ring(&[100, 50], 0), 0);
        assert_eq!(trailing_unpins_for_disk_ring(&[100, 50], 1), 1);
        assert_eq!(trailing_unpins_for_disk_ring(&[100, 50], 50), 1);
        assert_eq!(trailing_unpins_for_disk_ring(&[100, 50], 51), 2);
        assert_eq!(trailing_unpins_for_disk_ring(&[100, 50], 150), 2);
        assert_eq!(trailing_unpins_for_disk_ring(&[100, 50], 500), 2);
        assert_eq!(trailing_unpins_for_disk_ring(&[100, 200, 50], 250), 2);
    }

    #[test]
    fn stage_host_ring_bytes_scales_and_rejects_overflow() {
        assert_eq!(stage_host_ring_bytes(0).unwrap(), (0, 0));
        assert_eq!(stage_host_ring_bytes(1024).unwrap(), (4096, 16_384));
        assert!(stage_host_ring_bytes(usize::MAX).is_err());
        assert!(stage_host_ring_bytes(usize::MAX / RING_BATCH + 1).is_err());
    }

    #[test]
    fn resolve_host_mapped_defaults_off_and_honors_tristate() {
        assert!(!resolve_host_mapped(None));
        assert!(!resolve_host_mapped(Some("auto")));
        assert!(!resolve_host_mapped(Some("0")));
        assert!(!resolve_host_mapped(Some("false")));
        assert!(resolve_host_mapped(Some("1")));
        assert!(resolve_host_mapped(Some("true")));
        assert!(resolve_host_mapped(Some("on")));
        assert!(!resolve_host_mapped(Some("bogus")));
    }

    #[test]
    fn layer_map_from_names_parses_unique_blk_indices_and_falls_back() {
        assert_eq!(
            layer_map_from_names(&["blk.3.ffn_up_exps.weight", "blk.7.ffn_up_exps.weight"]),
            vec![3, 7]
        );
        assert_eq!(
            layer_map_from_names(&["blk.3.ffn_up_exps.weight", "blk.3.ffn_up_exps.weight"]),
            vec![0, 1]
        );
        assert_eq!(
            layer_map_from_names(&["layer_a.up", "blk.4.ffn_up_exps.weight"]),
            vec![0, 1]
        );
        assert!(layer_map_from_names(&[]).is_empty());
    }

    #[test]
    fn check_cassette_slice_bounds_rejects_invalid_entries() {
        assert_eq!(
            check_cassette_slice_bounds(
                "blk.0.ffn_up_exps.weight",
                2,
                1088,
                "q8_0",
                1088,
                GgufType::Q80,
                4
            )
            .unwrap(),
            2176
        );
        assert!(
            check_cassette_slice_bounds(
                "blk.0.ffn_up_exps.weight",
                0,
                0,
                "Q8_0",
                1088,
                GgufType::Q80,
                4
            )
            .is_err()
        );
        assert!(
            check_cassette_slice_bounds(
                "blk.0.ffn_up_exps.weight",
                4,
                1088,
                "Q8_0",
                1088,
                GgufType::Q80,
                4
            )
            .is_err()
        );
        assert!(
            check_cassette_slice_bounds(
                "blk.0.ffn_up_exps.weight",
                1,
                512,
                "Q8_0",
                1088,
                GgufType::Q80,
                4
            )
            .is_err()
        );
        assert!(
            check_cassette_slice_bounds(
                "blk.0.ffn_up_exps.weight",
                1,
                1088,
                "Q4_K",
                1088,
                GgufType::Q80,
                4
            )
            .is_err()
        );
    }

    #[cfg(target_os = "linux")]
    fn write_synthetic_ungated_gguf(
        path: &std::path::Path,
        arch: &str,
        layers: usize,
        experts: usize,
        hidden: usize,
        inter: usize,
    ) {
        let up_slice = (hidden / 32) * inter * 34;
        let down_slice = (inter / 32) * hidden * 34;
        let mut entries: Vec<(String, [u64; 3], Vec<u8>)> = Vec::new();
        for l in 0..layers {
            let mut up = vec![0u8; experts * up_slice];
            let mut down = vec![0u8; experts * down_slice];
            for (i, b) in up.iter_mut().enumerate() {
                *b = ((l * 131 + i) & 0xff) as u8;
            }
            for (i, b) in down.iter_mut().enumerate() {
                *b = ((l * 197 + i * 3) & 0xff) as u8;
            }
            entries.push((
                format!("blk.{l}.ffn_up_exps.weight"),
                [hidden as u64, inter as u64, experts as u64],
                up,
            ));
            entries.push((
                format!("blk.{l}.ffn_down_exps.weight"),
                [inter as u64, hidden as u64, experts as u64],
                down,
            ));
        }
        let mut offsets = Vec::with_capacity(entries.len());
        let mut cursor = 0u64;
        for (_, _, payload) in &entries {
            offsets.push(cursor);
            cursor = (cursor + payload.len() as u64).div_ceil(32) * 32;
        }
        let mut out = Vec::new();
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(entries.len() as u64).to_le_bytes());
        out.extend_from_slice(&1u64.to_le_bytes()); // 1 KV entry: general.architecture
        let key = "general.architecture";
        out.extend_from_slice(&(key.len() as u64).to_le_bytes());
        out.extend_from_slice(key.as_bytes());
        out.extend_from_slice(&8u32.to_le_bytes()); // GGUF string
        out.extend_from_slice(&(arch.len() as u64).to_le_bytes());
        out.extend_from_slice(arch.as_bytes());
        for ((name, dims, _), &off) in entries.iter().zip(&offsets) {
            out.extend_from_slice(&(name.len() as u64).to_le_bytes());
            out.extend_from_slice(name.as_bytes());
            out.extend_from_slice(&3u32.to_le_bytes());
            for d in dims {
                out.extend_from_slice(&d.to_le_bytes());
            }
            out.extend_from_slice(&8u32.to_le_bytes()); // Q8_0
            out.extend_from_slice(&off.to_le_bytes());
        }
        while out.len() % 32 != 0 {
            out.push(0);
        }
        let data_start = out.len();
        for ((_, _, payload), &off) in entries.iter().zip(&offsets) {
            let at = data_start + off as usize;
            if out.len() < at + payload.len() {
                out.resize(at + payload.len(), 0);
            }
            out[at..at + payload.len()].copy_from_slice(payload);
        }
        std::fs::write(path, out).expect("write synthetic ungated gguf");
    }

    #[cfg(target_os = "linux")]
    type CassetteSliceSpec = (usize, usize, String, Vec<u8>, Vec<u8>);

    #[cfg(target_os = "linux")]
    fn cassette_bundle_for_slices(
        arch: &str,
        file_size: u64,
        experts: usize,
        slices: &[CassetteSliceSpec],
    ) -> crate::family::step::cassette::CassetteBundle {
        use sha2::{Digest, Sha256};

        fn hex_sha(bytes: &[u8]) -> String {
            let mut s = String::with_capacity(64);
            for b in Sha256::digest(bytes) {
                use std::fmt::Write as _;
                let _ = write!(s, "{b:02x}");
            }
            s
        }

        let mut payload = Vec::new();
        let mut entries = Vec::with_capacity(slices.len());
        for (idx, (layer, slot, tensor, orig, new_data)) in slices.iter().enumerate() {
            let orig_off = payload.len() as u64;
            payload.extend_from_slice(orig);
            let new_off = payload.len() as u64;
            payload.extend_from_slice(new_data);
            entries.push(CassetteEntry {
                layer: *layer,
                slot: *slot,
                tensor: tensor.clone(),
                tensor_type: "Q8_0".to_owned(),
                abs_offset: (idx as u64 + 1) * 4096,
                byte_len: orig.len(),
                orig_sha256: hex_sha(orig),
                new_sha256: hex_sha(new_data),
                orig_payload_offset: orig_off,
                new_payload_offset: new_off,
            });
        }
        let manifest = CassetteManifest {
            schema: crate::family::step::cassette::CASSETTE_SCHEMA_VERSION,
            kind: "expert_patch".to_owned(),
            arch: arch.to_owned(),
            source_file_size: file_size,
            expert_count: experts,
            payload_file: "patch.bin".to_owned(),
            payload_bytes: payload.len() as u64,
            entries,
        };
        crate::family::step::cassette::CassetteBundle::from_parts(manifest, payload)
            .expect("cassette bundle")
    }

    #[cfg(target_os = "linux")]
    #[test]
    #[ignore = "requires admitted CUDA GPU; run via fifi-gpu-run with --ignored --test-threads=1"]
    fn ungated_store_cassette_swaps_resident_and_pinned_and_refuses_disk() {
        use crate::family::step::cassette::CassetteRegistry;
        use crate::weights::GgufLimits;
        use std::sync::Mutex;

        let tmp = tempfile::tempdir().expect("tempdir");
        let path = tmp.path().join("ungated_cassette.gguf");
        let (hidden, inter, experts, top_k) = (32usize, 32usize, 32usize, 2usize);
        let slice_bytes = (hidden / 32) * inter * 34;
        let layer_bytes = (experts * 2 * slice_bytes) as u64;
        let disk_ring_bytes = stage_host_ring_bytes(slice_bytes).unwrap().1;
        write_synthetic_ungated_gguf(&path, "test_ungated", 3, experts, hidden, inter);
        let file_size = std::fs::metadata(&path).expect("metadata").len();
        let gguf = Arc::new(
            GgufWeights::open_any_type(
                &path,
                GgufLimits {
                    max_header_bytes: 1 << 20,
                    max_tensor_bytes: 16 << 20,
                },
                None,
            )
            .expect("open gguf"),
        );
        let names: Vec<UngatedLayerNames> = (0..3)
            .map(|l| UngatedLayerNames {
                up: format!("blk.{l}.ffn_up_exps.weight"),
                down: format!("blk.{l}.ffn_down_exps.weight"),
            })
            .collect();
        let ctx = CudaContext::new().expect("cuda ctx");
        let stream = ctx.stream().expect("cuda stream");
        let cfg = UngatedStoreConfig {
            hidden,
            inter,
            experts,
            top_k,
            stage_slots: 4,
            resident_layers: 1,
            host_budget_bytes: CUDA_HOST_STAGING_RESERVE
                + layer_rung::STAGE_CHUNK_RING_BYTES
                + disk_ring_bytes
                + layer_bytes,
            host_mapped: false,
            clamp: 16.0,
        };
        let mut store = UngatedExpertStore::from_gguf(&ctx, Arc::clone(&gguf), &names, cfg)
            .expect("open ungated store");
        assert_eq!(store.resident_layer_count(), 1);
        assert_eq!(store.host_pinned_layer_count(), 1);
        assert_eq!(store.disk_layer_count(), 1);

        let weights = CudaWeights::from_weights(Vec::new()).expect("empty dense weights");
        let read_orig = |name: &str, slot: usize| -> Vec<u8> {
            let mut buf = vec![0u8; slice_bytes];
            gguf.read_range(name, (slot * slice_bytes) as u64, &mut buf)
                .expect("read orig");
            buf
        };
        let orig0 = read_orig("blk.0.ffn_up_exps.weight", 1);
        let new0 = orig0.iter().map(|b| b ^ 0x55).collect::<Vec<_>>();
        let orig1 = read_orig("blk.1.ffn_down_exps.weight", 3);
        let new1 = orig1.iter().map(|b| b ^ 0xAA).collect::<Vec<_>>();
        let orig2 = read_orig("blk.2.ffn_up_exps.weight", 0);
        let new2 = orig2.iter().map(|b| b ^ 0x33).collect::<Vec<_>>();

        let good_bundle = cassette_bundle_for_slices(
            "test_ungated",
            file_size,
            experts,
            &[
                (
                    0,
                    1,
                    "blk.0.ffn_up_exps.weight".into(),
                    orig0.clone(),
                    new0.clone(),
                ),
                (
                    1,
                    3,
                    "blk.1.ffn_down_exps.weight".into(),
                    orig1.clone(),
                    new1.clone(),
                ),
            ],
        );
        let disk_bundle = cassette_bundle_for_slices(
            "test_ungated",
            file_size,
            experts,
            &[
                (
                    0,
                    1,
                    "blk.0.ffn_up_exps.weight".into(),
                    orig0.clone(),
                    new0.clone(),
                ),
                (2, 0, "blk.2.ffn_up_exps.weight".into(), orig2, new2),
            ],
        );

        let reg = Arc::new(Mutex::new(CassetteRegistry::default()));
        {
            let mut guard = reg.lock().unwrap();
            guard.register("good", good_bundle).expect("register good");
            guard.register("disk", disk_bundle).expect("register disk");
        }

        let e0 = CassetteEntry {
            layer: 0,
            slot: 1,
            tensor: "blk.0.ffn_up_exps.weight".into(),
            tensor_type: "Q8_0".into(),
            abs_offset: 4096,
            byte_len: slice_bytes,
            orig_sha256: String::new(),
            new_sha256: String::new(),
            orig_payload_offset: 0,
            new_payload_offset: 0,
        };
        let mut synced = false;
        let mut check0 = vec![0u8; slice_bytes];
        let mut check1 = vec![0u8; slice_bytes];

        // 1. Refuse Disk-backed target before touching Resident layer 0.
        let disk_op = CassetteSelectOp {
            registry: Arc::clone(&reg),
            target_id: Some("disk".into()),
        };
        let refused =
            execute_ungated_cuda_cassette_op(&ctx, &stream, &weights, &mut store, &disk_op);
        assert!(refused.result.is_err());
        assert!(!refused.invalidated);
        assert!(!refused.active_after);
        assert!(!reg.lock().unwrap().is_dirty());
        assert!(
            store
                .read_cassette_slice(&ctx, &stream, &mut synced, &e0, &mut check0)
                .unwrap()
        );
        assert_eq!(check0, orig0);

        // 2. Apply Resident + HostPinned bundle and verify exact patched bytes.
        let apply_op = CassetteSelectOp {
            registry: Arc::clone(&reg),
            target_id: Some("good".into()),
        };
        let applied =
            execute_ungated_cuda_cassette_op(&ctx, &stream, &weights, &mut store, &apply_op);
        assert!(applied.result.is_ok());
        assert!(applied.invalidated);
        assert!(applied.active_after);
        let e1 = CassetteEntry {
            layer: 1,
            slot: 3,
            tensor: "blk.1.ffn_down_exps.weight".into(),
            tensor_type: "Q8_0".into(),
            abs_offset: 8192,
            byte_len: slice_bytes,
            orig_sha256: String::new(),
            new_sha256: String::new(),
            orig_payload_offset: 0,
            new_payload_offset: 0,
        };
        assert!(
            store
                .read_cassette_slice(&ctx, &stream, &mut synced, &e0, &mut check0)
                .unwrap()
        );
        assert!(
            store
                .read_cassette_slice(&ctx, &stream, &mut synced, &e1, &mut check1)
                .unwrap()
        );
        assert_eq!(check0, new0);
        assert_eq!(check1, new1);

        // 3. Revert and verify bit-exact restoration on both Resident and HostPinned.
        let revert_op = CassetteSelectOp {
            registry: Arc::clone(&reg),
            target_id: None,
        };
        let reverted =
            execute_ungated_cuda_cassette_op(&ctx, &stream, &weights, &mut store, &revert_op);
        assert!(reverted.result.is_ok());
        assert!(reverted.invalidated);
        assert!(!reverted.active_after);
        assert!(
            store
                .read_cassette_slice(&ctx, &stream, &mut synced, &e0, &mut check0)
                .unwrap()
        );
        assert!(
            store
                .read_cassette_slice(&ctx, &stream, &mut synced, &e1, &mut check1)
                .unwrap()
        );
        assert_eq!(check0, orig0);
        assert_eq!(check1, orig1);
    }
}
