//! Shared physical 2-stack ungated routed-expert store for CUDA models (`[up, down]`).
//!
//! Keeps a prefix of layers fully resident in VRAM ([`NativeWeight`] pairs, zero staging VRAM,
//! zero host sync) and serves remaining layers from an attached `SharedHostWeightBacking` (zero
//! NVMe reads when RAM fits) or coalesced `GgufWeights::read_tensor_runs` into a page-locked
//! [`PinnedBuf`] DMA ring feeding two ping-pong ungated [`ExpertBank`] staging banks (saving
//! one third of VRAM and host staging versus 3-stack banks by omitting the dummy gate stack).

#![allow(dead_code, reason = "wired by NemoChonk LoopStep recipe in Slice 2C-3")]

use std::cell::Cell;
use std::collections::BTreeMap;
use std::sync::Arc;

use crate::EngError;
use crate::expert_tier::LayerOccupancySnapshot;
use crate::family::mem::HostFacts;
use crate::family::mem::resource_ledger::{
    ExpertResidencyLedgerInput, ResourceLedger, ResourceOwnerId, ResourceOwnerKind,
};
use crate::family::step::rows::{Rows, StepIo};
use crate::kernels::cuda::resident::block_ops::BlockOp;
use crate::kernels::cuda::resident::matvec_expert::ExpertMatvecCall;
use crate::kernels::cuda::resident::matvec_q::QuantType;
use crate::kernels::cuda::resident::quantize_q8_1::{QuantizeCall, q8_1_bytes};
use crate::kernels::cuda::{
    CHUNK_LIMIT, CudaContext, DeviceBuffer, DeviceEvent, DeviceStream, ExpertBank,
    ExpertBankGeometry, NativeWeight, PinnedBuf, QuantTensor,
};
use crate::weights::{GgufType, GgufWeights};

const F32: usize = size_of::<f32>();
const RING_DEPTH: usize = 4;
const RING_BATCH: usize = 4;
const MAX_STAGE_SLOTS: usize = 64;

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
    /// `i32[top_k]` buffer holding remapped bank slot ids when staging host/disk layers.
    pub(crate) mapped_ids: &'a DeviceBuffer,
    /// `f32[top_k]` buffer holding filtered routing weights for multi-chunk batches.
    pub(crate) mapped_weights: &'a DeviceBuffer,
}

enum LayerBacking {
    Resident([NativeWeight; 2]),
    HostOrDisk,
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
            LayerBacking::HostOrDisk => 0,
        }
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
    ) -> Result<Self, EngError> {
        let widest = ExpertBankGeometry::widest_ungated(base_geom, quants)?;
        let [up_b, down_b] = widest.ungated_slice_bytes()?;
        let max_slice = up_b.max(down_b);
        let slot_bytes = max_slice
            .checked_mul(RING_BATCH)
            .ok_or_else(|| EngError::MemoryPlan("ungated stage: ring slot overflows".into()))?;
        let ring_total = (slot_bytes as u64)
            .checked_mul(RING_DEPTH as u64)
            .ok_or_else(|| EngError::MemoryPlan("ungated stage: ring total overflows".into()))?;
        if let Ok(facts) = HostFacts::read("ungated stage pool", "UngatedExpertStore") {
            facts.admit_payload(ring_total, "ungated stage pinned ring")?;
        }
        let bank0 = ExpertBank::new_ungated(ctx, widest, cap)?;
        let bank1 = ExpertBank::new_ungated(ctx, widest, cap)?;
        let vram_bytes = bank0.total_bytes().saturating_add(bank1.total_bytes());
        let mut ring = Vec::with_capacity(RING_DEPTH);
        for _ in 0..RING_DEPTH {
            ring.push(RingSlot {
                buf: ctx.pinned_buf(slot_bytes)?,
                event: ctx.host_sync_event()?,
                pending: false,
            });
        }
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

    fn stage_chunk(
        &mut self,
        ctx: &CudaContext,
        compute_stream: &DeviceStream,
        gguf: &GgufWeights,
        layer: &UngatedLayer,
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
        let res = (|| -> Result<u64, EngError> {
            let stage = &mut self.banks[bank_idx];
            if stage.live {
                self.copy_stream.wait(&stage.consumed)?;
            }
            let mut dma_bytes = 0u64;
            for (name, slice_bytes, dst_buf) in [
                (
                    &layer.names.up,
                    layer.slice_bytes[0],
                    stage.bank.up().buffer(),
                ),
                (
                    &layer.names.down,
                    layer.slice_bytes[1],
                    stage.bank.down().buffer(),
                ),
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
    layers: Vec<UngatedLayer>,
    stages: Option<StagePool>,
    ledger: Option<(Arc<ResourceLedger>, ResourceOwnerId)>,
    device_resident_bytes: u64,
    dma_bytes: Cell<u64>,
    host_stage_calls: Cell<u64>,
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
    /// remainder through two ping-pong ungated [`ExpertBank`]s (zero staging VRAM when every layer
    /// fits in VRAM).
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
        let mut cold_quants = Vec::new();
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
                cold_quants.push(quant);
                LayerBacking::HostOrDisk
            };
            layers.push(UngatedLayer {
                names: names.clone(),
                quant,
                slice_bytes,
                backing,
            });
        }
        let stages = if cold_quants.is_empty() {
            None
        } else {
            let base_geom = ExpertBankGeometry {
                hidden: cfg.hidden,
                inter: cfg.inter,
                top_k: cfg.top_k,
                quant: [GgufType::F32, cold_quants[0][0], cold_quants[0][1]],
            };
            Some(StagePool::new(
                ctx,
                base_geom,
                &cold_quants,
                cfg.stage_slots,
            )?)
        };
        Ok(Self {
            cfg,
            gguf,
            layers,
            stages,
            ledger: None,
            device_resident_bytes,
            dma_bytes: Cell::new(0),
            host_stage_calls: Cell::new(0),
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
                host_pinned_expert_bytes: 0,
                host_pinned_staging_bytes: self.pinned_host_bytes(),
                host_pageable_staging_bytes: 0,
                transient_migration_bytes: 0,
                adopt_preallocated,
            },
        );
    }

    pub(crate) fn layer_count(&self) -> usize {
        self.layers.len()
    }

    pub(crate) fn resident_layer_count(&self) -> usize {
        self.layers
            .iter()
            .filter(|l| matches!(l.backing, LayerBacking::Resident(_)))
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
        self.host_stage_calls.get()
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

        let layer = &self.layers[layer_idx];
        match &layer.backing {
            LayerBacking::Resident([up_w, down_w]) => {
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
            LayerBacking::HostOrDisk => {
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
                        let (idx, bytes) =
                            stages.stage_chunk(io.ctx, io.stream, &self.gguf, layer, chunk)?;
                        self.dma_bytes
                            .set(self.dma_bytes.get().saturating_add(bytes));
                        self.host_stage_calls
                            .set(self.host_stage_calls.get().saturating_add(1));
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
                    let (bank_idx, bytes) =
                        stages.stage_chunk(io.ctx, io.stream, &self.gguf, layer, chunk)?;
                    self.dma_bytes
                        .set(self.dma_bytes.get().saturating_add(bytes));
                    self.host_stage_calls
                        .set(self.host_stage_calls.get().saturating_add(1));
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
        if let Some((ledger, owner)) = self.ledger.take() {
            ledger.remove_owner_overlay(owner);
        }
    }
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
}
