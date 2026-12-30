//! Adapt contiguous GGUF expert stacks to the shared expert tier.

use std::{cell::Cell, collections::BTreeMap, ops::Range, sync::Arc};

use super::super::{PackedBuffers, bad};
use crate::{
    EngError,
    expert_tier::{
        BlockBacking, BlockDescriptor, ExpertId, ExpertPayload, ExpertPayloadSource,
        GpuExpertStore, GpuLayerPlan, LayerBlockTable, LayerOccupancySnapshot, LogicalBlockKind,
        Placement, Residency, auto_fit_gpu_layers_with_headroom, copy_coalesced_d2d_buffers,
        expert_cache_reserve, place_gpu_layers, sum_indexed_occupancy_snapshots,
        sum_occupancy_snapshots, upload_coalesced_host_buffers, vram_headroom_for_total,
    },
    family::inkling::inkling2::switches::Switch,
    family::mapped_file::MappedFile,
    family::mem::{ExpertLedgerBinding, ResourceLedger},
    kernels::cuda::{
        CudaContext, DeviceBuffer, DeviceRange, LoadMode, LoadPolicy, LoadRequirement,
        PinnedUploader, decide, device_is_integrated, retry_on_oom,
    },
    weights::repack_nvfp4_into,
};

pub(in crate::family::inkling::inkling2) struct ExpertStack<'a> {
    pub bytes: &'a [u8],
    pub file_range: Range<usize>,
    pub tensor_scales: Option<&'a [u8]>,
    pub shape: [u32; 2],
}

pub(in crate::family::inkling::inkling2) struct ExpertLayer<'a> {
    pub layer: u32,
    pub parts: [ExpertStack<'a>; 2],
}

enum Bank {
    Original(DeviceBuffer),
    Converted(PackedBuffers),
}

pub(super) enum Weight<'a> {
    Original(DeviceRange<'a>),
    Converted([DeviceRange<'a>; 2]),
}

struct PackedLayerMeta {
    strides: [usize; 2],
    shapes: [[usize; 2]; 2],
    scales: [Vec<f32>; 2],
}

impl PackedLayerMeta {
    fn from_layer(layer: &ExpertLayer<'_>, experts: u32) -> Result<Self, EngError> {
        let n = experts as usize;
        if n == 0 {
            return Err(bad("GGUF packed layer requires non-zero experts"));
        }
        let [gate, down] = &layer.parts;
        let strides = [gate.bytes.len() / n, down.bytes.len() / n];
        let shapes = [
            gate.shape.map(|d| d as usize),
            down.shape.map(|d| d as usize),
        ];
        let mut s0 = Vec::with_capacity(n);
        let mut s1 = Vec::with_capacity(n);
        for e in 0..n {
            s0.push(
                crate::family::inkling::inkling2::gguf_weights::expert_scale(
                    gate.tensor_scales,
                    e,
                )?,
            );
            s1.push(
                crate::family::inkling::inkling2::gguf_weights::expert_scale(
                    down.tensor_scales,
                    e,
                )?,
            );
        }
        Ok(Self {
            strides,
            shapes,
            scales: [s0, s1],
        })
    }
}

/// Preferred maximum contiguous DMA chunk for coalescing adjacent Inkling-2 expert copies.
const INKLING_TRANSFER_CHUNK_BYTES: u64 = 16 << 20;

pub(super) struct ResidentExperts {
    placement: Residency,
    banks: BTreeMap<u32, [Option<Bank>; 2]>,
    /// Shared per-layer block residency table: `FullDirect` for layers uploaded whole (zero-
    /// indirection fast path) and `Indexed` for compacted expert layers.
    layer_tables: BTreeMap<u32, LayerBlockTable>,
    /// Per-layer packed geometry and scalar tensor scales for direct compacted GPU dispatch.
    part_meta: BTreeMap<u32, PackedLayerMeta>,
    /// The load policy of the load that built this (`kernels::cuda::load_policy`). Its synchronous
    /// reloads drop each layer's pages under this policy.
    policy: LoadPolicy,
    /// Shared authoritative [`ResourceLedger`] binding for block-granular expert residency.
    ledger: ExpertLedgerBinding,
    /// Exact allocated bytes held by adaptive `LayerCache` banks beside whole/compacted layers.
    cache_bytes: u64,
}

pub(super) fn device_headroom(ctx: &CudaContext) -> Result<u64, EngError> {
    Ok(vram_headroom_for_total(ctx.memory_info()?.total as u64))
}

/// The host's two figures for the load's rule, read once through the reader that every admission
/// and the host ledger use (`HostFacts`). The figures are what a plan may spend
/// (`HostFacts::spare`) and the host's memory at load (`HostFacts::window`, the budget less other
/// engines' promises).
fn host_figures() -> Result<(u64, u64), EngError> {
    crate::family::mem::HostFacts::read("Inkling GGUF load policy", "Inkling")
        .map(|host| (host.spare(), host.window()))
}

/// The rules of this load and whether its mode records, decided by [`decide`] from the switch row's
/// mode. The caller prints its own line after the load. The unset name and `auto` let the host's
/// figures choose on an integrated device (`LoadMode::Auto`, the row's default). `0` selects the
/// stock procedure (`LoadPolicy::DISCRETE`) used by every load before the policy became shared.
/// That procedure asks and prints nothing. `1` selects the rules of the device class (the
/// integrated rules after the class question). On an integrated device, the host's figures are
/// printed with the choice. Thus a forced load shows what the host would have selected. An
/// unreadable host fails no load.
fn load_policy(
    ctx: &CudaContext,
    planned_device_bytes: u64,
    file_bytes: u64,
) -> Result<(LoadPolicy, bool), EngError> {
    let switch = Switch::LoadPolicy;
    let mode = LoadMode::of_value(switch.value());
    let (policy, lines) = decide(
        mode,
        "Inkling GGUF load policy",
        device_is_integrated,
        host_figures,
        |host_spare, host_window| {
            Ok(LoadRequirement {
                planned_device_bytes,
                file_bytes,
                reserve_bytes: device_headroom(ctx)?,
                host_spare,
                host_window,
            })
        },
    )?;
    for line in &lines {
        eprintln!("{line}");
    }
    let recorded = !lines.is_empty();
    Ok((policy, recorded))
}

/// Rule 2 of the load policy after a synchronous upload of both stacks of `layer`: drops their
/// pages of the mapped file.
fn drop_parts(
    policy: &LoadPolicy,
    file: &MappedFile,
    layer: &ExpertLayer<'_>,
) -> Result<(), EngError> {
    for part in &layer.parts {
        file.drop_uploaded(policy, part.file_range.clone())?;
    }
    Ok(())
}

fn packed_capacity(ctx: &CudaContext, budget: u64) -> Result<u64, EngError> {
    let info = ctx.memory_info()?;
    let headroom = vram_headroom_for_total(info.total as u64);
    Ok((info.free as u64).saturating_sub(headroom).min(budget))
}

pub(super) fn packed_model_fits(
    ctx: &CudaContext,
    layers: &[ExpertLayer<'_>],
    budget: u64,
) -> Result<bool, EngError> {
    Ok(layers.iter().map(layer_bytes).sum::<u64>() <= packed_capacity(ctx, budget)?)
}

pub(super) struct PackedBudget {
    pub(super) total: u64,
    pub(super) cache: Option<u64>,
}

impl ResidentExperts {
    fn empty(banks: BTreeMap<u32, [Option<Bank>; 2]>, policy: LoadPolicy) -> Self {
        Self {
            placement: Residency::default(),
            banks,
            layer_tables: BTreeMap::new(),
            part_meta: BTreeMap::new(),
            policy,
            ledger: ExpertLedgerBinding::default(),
            cache_bytes: 0,
        }
    }

    pub(super) fn bind_resource_ledger(
        &mut self,
        ledger: &Arc<ResourceLedger>,
        host_pinned_staging: u64,
        adopt: bool,
    ) {
        self.ledger.bind_tables_reclaimable(
            ledger,
            self.layer_tables.values(),
            self.cache_bytes,
            host_pinned_staging,
            adopt,
        );
    }

    pub(super) fn set_cache_bytes(&mut self, bytes: u64) {
        if self.cache_bytes != bytes {
            self.cache_bytes = bytes;
            self.sync_ledger();
        }
    }

    pub(super) fn scoped_transient(
        &self,
        bytes: u64,
    ) -> Option<crate::family::mem::ExpertTransientPeakGuard<'_>> {
        self.ledger.scoped_transient(bytes)
    }

    fn sync_ledger(&self) {
        self.ledger
            .sync_device_staging(self.total_occupancy_summary(), self.cache_bytes, false);
    }

    fn record_whole_table(&mut self, layer: u32, experts: u32, layer_total_bytes: u64) {
        let table = LayerBlockTable::new_full_direct_chunked(
            [0; 8],
            LogicalBlockKind::RoutedExpert,
            layer,
            experts,
            0,
            layer_total_bytes,
            INKLING_TRANSFER_CHUNK_BYTES,
        );
        self.layer_tables.insert(layer, table);
    }

    pub(super) fn load_nvfp4(
        ctx: &CudaContext,
        experts: u32,
        layers: &[ExpertLayer<'_>],
        file: &MappedFile,
        direct: bool,
    ) -> Result<Self, EngError> {
        let mut banks = BTreeMap::new();
        let Some(first) = layers.first() else {
            return Ok(Self::empty(banks, LoadPolicy::DISCRETE));
        };
        let bytes = layer_bytes(first);
        // A validated Inkling backbone gives every NVFP4 layer the same geometry.
        if layers.iter().any(|layer| layer_bytes(layer) != bytes) {
            return Err(bad("GGUF NVFP4 layers disagree on their packed sizes"));
        }
        // The shared placement walk consumes its order from the end.
        let ids: Vec<_> = layers.iter().rev().map(|layer| layer.layer).collect();
        let mut source = Source {
            layers,
            direct,
            file,
            experts,
        };
        let mut store = Store {
            ctx,
            experts,
            banks: &mut banks,
        };
        let placement = place_gpu_layers(
            GpuLayerPlan::Auto,
            &ids,
            experts,
            bytes,
            &mut store,
            &mut source,
        )?;
        let mut resident = Self {
            placement,
            ..Self::empty(banks, LoadPolicy::DISCRETE)
        };
        let loaded_layers: Vec<u32> = resident.banks.keys().copied().collect();
        for layer in loaded_layers {
            resident.record_whole_table(layer, experts, bytes);
        }
        Ok(resident)
    }

    /// Packed tensors can have different sizes in each layer. Allocate both
    /// parts before admitting the layer so driver rounding cannot consume headroom.
    ///
    /// Under the load policy (`kernels::cuda::load_policy`), an integrated device first evicts the
    /// whole file. It then retries one layer's upload after a device out-of-memory. It drops each
    /// layer's file pages after both of that layer's stacks reach the device.
    pub(super) fn load_packed(
        ctx: &CudaContext,
        experts: u32,
        layers: &[ExpertLayer<'_>],
        file: &MappedFile,
        budget: PackedBudget,
    ) -> Result<Self, EngError> {
        let planned_device_bytes = layers
            .iter()
            .map(layer_bytes)
            .fold(0u64, u64::saturating_add)
            .min(budget.total);
        let (policy, recorded) = load_policy(ctx, planned_device_bytes, file.len())?;
        let mut residency = Self::empty(BTreeMap::new(), policy);
        file.evict(&policy)?;
        let retries = Cell::new(0u32);
        let reserve = if budget.cache != Some(0) {
            let capacity = packed_capacity(ctx, budget.total)?;
            expert_cache_reserve(layers.iter().map(layer_bytes).sum(), capacity, budget.cache)
        } else {
            0
        };
        if reserve > 0 {
            eprintln!("Inkling GGUF reserved {reserve} expert bytes for adaptive caching");
        }
        let headroom = device_headroom(ctx)?;
        let mut remaining = budget.total.saturating_sub(reserve);
        let mut resident_bytes = 0u64;
        for layer in layers {
            let bytes = layer_bytes(layer);
            let free = ctx.memory_info()?.free as u64;
            if bytes > remaining
                || auto_fit_gpu_layers_with_headroom(free, reserve, headroom, bytes, 1) == 0
            {
                continue;
            }
            let [gate, down] = &layer.parts;
            let upload = || -> Result<Option<[DeviceBuffer; 2]>, EngError> {
                let w13 = ctx.allocate(gate.bytes.len())?;
                let w2 = ctx.allocate(down.bytes.len())?;
                if (ctx.memory_info()?.free as u64) < headroom + reserve {
                    return Ok(None);
                }
                ctx.upload_at(&w13, 0, gate.bytes)?;
                ctx.upload_at(&w2, 0, down.bytes)?;
                Ok(Some([w13, w2]))
            };
            let recover = || -> Result<(), EngError> {
                file.evict(&policy)?;
                std::thread::sleep(policy.retry_pause);
                Ok(())
            };
            let Some([w13, w2]) = retry_on_oom(&policy, &retries, upload, recover)? else {
                continue;
            };
            drop_parts(&policy, file, layer)?;
            residency.banks.insert(
                layer.layer,
                [Some(Bank::Original(w13)), Some(Bank::Original(w2))],
            );
            residency.record_whole_table(layer.layer, experts, bytes);
            resident_bytes += bytes;
            if experts > 0 {
                residency
                    .part_meta
                    .insert(layer.layer, PackedLayerMeta::from_layer(layer, experts)?);
            }
            for expert in 0..experts {
                residency
                    .placement
                    .mark_expert(layer.layer, expert, experts);
            }
            remaining -= bytes;
        }
        if retries.get() > 0 {
            eprintln!(
                "Inkling GGUF load: {} layer-upload retries after a device out-of-memory",
                retries.get()
            );
        }
        if recorded {
            let whole_count = residency
                .layer_tables
                .values()
                .filter(|t| t.is_full_direct())
                .count();
            eprintln!(
                "Inkling GGUF load: {} of {} expert layers resident ({} bytes) under the {} rules",
                whole_count,
                layers.len(),
                resident_bytes,
                policy.name(),
            );
        }
        Ok(residency)
    }

    /// Physically frees both packed expert stacks of `layer` and marks all of its experts
    /// non-resident (`Placement::Nvme`), returning the exact device bytes freed.
    pub(super) fn evict_whole_layer(&mut self, layer: u32) -> u64 {
        self.layer_tables.remove(&layer);
        self.placement.evict_layer(layer);
        let Some(parts) = self.banks.remove(&layer) else {
            return 0;
        };
        let freed = parts
            .into_iter()
            .flatten()
            .map(|bank| match bank {
                Bank::Original(raw) => raw.bytes() as u64,
                Bank::Converted(p) => (p.codes.bytes() + p.scales.bytes()) as u64,
            })
            .sum();
        self.sync_ledger();
        freed
    }

    /// Re-uploads both packed expert stacks of `layer` directly from the mapped file. Startup
    /// rollback uses this for a cold-eviction unlock attempt that still cannot fit its target. Full
    /// layer restoration after per-expert compaction also uses this.
    pub(super) fn reload_whole_layer(
        &mut self,
        ctx: &CudaContext,
        experts: u32,
        layer: &ExpertLayer<'_>,
        file: &MappedFile,
    ) -> Result<(), EngError> {
        self.reload_whole_layer_with_cache_hint(ctx, experts, layer, file, true)
    }

    /// Re-uploads both packed expert stacks of `layer` from `file`. With `drop_page_cache = false`,
    /// it retains the OS page cache. Thus repeated phase-residency promotions stream from warm host
    /// RAM over PCIe instead of re-reading NVMe.
    pub(super) fn reload_whole_layer_with_cache_hint(
        &mut self,
        ctx: &CudaContext,
        experts: u32,
        layer: &ExpertLayer<'_>,
        file: &MappedFile,
        drop_page_cache: bool,
    ) -> Result<(), EngError> {
        let [gate, down] = &layer.parts;
        let w13 = ctx.allocate(gate.bytes.len())?;
        let w2 = ctx.allocate(down.bytes.len())?;
        ctx.upload_at(&w13, 0, gate.bytes)?;
        ctx.upload_at(&w2, 0, down.bytes)?;
        self.finish_whole_layer_insert(experts, layer, file, w13, w2, drop_page_cache)
    }

    /// Re-uploads both packed expert stacks of `layer` through a double-buffered asynchronous
    /// [`PinnedUploader`]. It proceeds only for post-allocation free VRAM that respects
    /// `headroom`. It returns `Ok(true)` after admission and enqueue. A driver-rounded allocation
    /// that would breach `headroom` makes it return `Ok(false)`, leaving VRAM untouched with zero
    /// DMA queued. The caller must call `uploader.finish()` before launching kernels against the
    /// promoted layers.
    pub(super) fn reload_whole_layer_pinned(
        &mut self,
        ctx: &CudaContext,
        uploader: &mut PinnedUploader,
        experts: u32,
        layer: &ExpertLayer<'_>,
        file: &MappedFile,
        headroom: u64,
    ) -> Result<bool, EngError> {
        let [gate, down] = &layer.parts;
        let w13 = ctx.allocate(gate.bytes.len())?;
        let w2 = ctx.allocate(down.bytes.len())?;
        if (ctx.memory_info()?.free as u64) < headroom {
            drop(w2);
            drop(w13);
            return Ok(false);
        }
        uploader.upload(ctx, &w13, 0, gate.bytes)?;
        uploader.upload(ctx, &w2, 0, down.bytes)?;
        self.finish_whole_layer_insert(experts, layer, file, w13, w2, false)?;
        Ok(true)
    }

    fn finish_whole_layer_insert(
        &mut self,
        experts: u32,
        layer: &ExpertLayer<'_>,
        file: &MappedFile,
        w13: DeviceBuffer,
        w2: DeviceBuffer,
        drop_page_cache: bool,
    ) -> Result<(), EngError> {
        if drop_page_cache {
            drop_parts(&self.policy, file, layer)?;
        }
        self.banks.insert(
            layer.layer,
            [Some(Bank::Original(w13)), Some(Bank::Original(w2))],
        );
        self.record_whole_table(layer.layer, experts, layer_bytes(layer));
        if experts > 0 {
            self.part_meta
                .insert(layer.layer, PackedLayerMeta::from_layer(layer, experts)?);
        }
        for expert in 0..experts {
            self.placement.mark_expert(layer.layer, expert, experts);
        }
        self.sync_ledger();
        Ok(())
    }

    /// Physically compacts or restores `layer`'s packed expert stacks to hold exactly the experts
    /// marked `true` in `resident_mask`. It returns the signed VRAM delta
    /// (`new_bytes - old_bytes`), which is negative after freeing VRAM.
    ///
    /// - All `false`: delegates to [`Self::evict_whole_layer`].
    /// - All `true`: restores the contiguous full layer (re-enabling `whole_layer` / CUDA Graphs).
    /// - Partial subset (`0 < keep < experts`): compacts kept experts into tighter `DeviceBuffer`s
    ///   using zero-PCIe GPU device-to-device copy under sufficient VRAM headroom. Under tight
    ///   VRAM, it falls back to drop-then-upload of only the kept experts from `layer.parts`.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) fn apply_layer_mask(
        &mut self,
        ctx: &CudaContext,
        experts: u32,
        layer: &ExpertLayer<'_>,
        file: &MappedFile,
        resident_mask: &[bool],
    ) -> Result<i64, EngError> {
        let n_exp = experts as usize;
        if n_exp == 0 || resident_mask.len() != n_exp {
            return Err(bad("GGUF per-expert compaction mask length mismatch"));
        }
        let lid = layer.layer;
        let old_bytes = self.layer_vram_bytes(lid);
        let keep_ids: Vec<usize> = resident_mask
            .iter()
            .enumerate()
            .filter_map(|(idx, &keep)| keep.then_some(idx))
            .collect();

        // Wait for any in-flight GPU compute before reallocating or freeing expert buffers.
        crate::kernels::cuda::device_synchronize().map_err(|err| EngError::Backend {
            operation: "inkling2_moe_compact_sync",
            message: format!("CUDA synchronize failed before expert compaction: {err:?}"),
        })?;

        if keep_ids.is_empty() {
            let freed = self.evict_whole_layer(lid);
            return Ok(-(freed as i64));
        }

        if keep_ids.len() == n_exp {
            if self
                .layer_tables
                .get(&lid)
                .is_some_and(LayerBlockTable::is_full_direct)
            {
                return Ok(0);
            }
            // Drop any compacted buffers first so restoring does not peak at old + full VRAM.
            let _ = self.evict_whole_layer(lid);
            self.reload_whole_layer(ctx, experts, layer, file)?;
            let new_bytes = self.layer_vram_bytes(lid);
            return Ok(new_bytes as i64 - old_bytes as i64);
        }

        let [gate, down] = &layer.parts;
        if gate.bytes.len() % n_exp != 0 || down.bytes.len() % n_exp != 0 {
            return Err(bad("GGUF expert stack bytes not divisible by expert count"));
        }
        let strides = [gate.bytes.len() / n_exp, down.bytes.len() / n_exp];
        let new_sizes = [keep_ids.len() * strides[0], keep_ids.len() * strides[1]];

        // Fast path: zero-PCIe GPU D2D compaction when every kept expert is already resident on GPU
        // and both compacted allocations fit alongside the old buffers. Adjacent kept runs are
        // coalesced into bulk D2D copies via `plan_coalesced_slot_copies`.
        let all_kept_currently_resident = keep_ids.iter().all(|&e| {
            self.placement.placement(ExpertId {
                layer: lid,
                expert: e as u32,
            }) == Placement::Gpu
        });
        let compacted_pair: Option<[DeviceBuffer; 2]> = if all_kept_currently_resident
            && let Some([Some(Bank::Original(old_g)), Some(Bank::Original(old_d))]) =
                self.banks.get(&lid)
            && let Ok(new_g) = ctx.allocate(new_sizes[0])
            && let Ok(new_d) = ctx.allocate(new_sizes[1])
        {
            let _transient_guard = self
                .ledger
                .scoped_transient((new_sizes[0] + new_sizes[1]) as u64);
            let stream = ctx.stream()?;
            let old_table = self.layer_tables.get(&lid);
            let pairs: Vec<(usize, usize)> = keep_ids
                .iter()
                .enumerate()
                .map(|(dst_slot, &exp)| {
                    let src_slot = old_table
                        .filter(|t| !t.is_full_direct())
                        .and_then(|t| t.slot_of(exp as u32))
                        .unwrap_or(exp);
                    (src_slot, dst_slot)
                })
                .collect();
            copy_coalesced_d2d_buffers(
                ctx,
                &stream,
                &pairs,
                strides,
                [old_g, old_d],
                [&new_g, &new_d],
                INKLING_TRANSFER_CHUNK_BYTES,
            )?;
            stream.synchronize()?;
            Some([new_g, new_d])
        } else {
            None
        };

        let [new_g, new_d] = match compacted_pair {
            Some(pair) => pair,
            None => {
                // Tight-VRAM or cold-reload path: release old buffers first, then upload coalesced
                // runs of kept experts from the mapped GGUF file.
                let _ = self.evict_whole_layer(lid);
                let new_g = ctx.allocate(new_sizes[0])?;
                let new_d = ctx.allocate(new_sizes[1])?;
                let pairs: Vec<(usize, usize)> = keep_ids
                    .iter()
                    .enumerate()
                    .map(|(dst_slot, &exp)| (exp, dst_slot))
                    .collect();
                upload_coalesced_host_buffers(
                    ctx,
                    &pairs,
                    strides,
                    [gate.bytes, down.bytes],
                    [&new_g, &new_d],
                    INKLING_TRANSFER_CHUNK_BYTES,
                )?;
                drop_parts(&self.policy, file, layer)?;
                [new_g, new_d]
            }
        };

        let block_bytes = (strides[0] + strides[1]) as u64;
        let keep_u32: Vec<u32> = keep_ids.iter().map(|&e| e as u32).collect();
        let table = LayerBlockTable::new_indexed_gpu_chunked(
            lid,
            n_exp,
            &keep_u32,
            block_bytes,
            INKLING_TRANSFER_CHUNK_BYTES,
        )?;
        let meta = PackedLayerMeta::from_layer(layer, experts)?;
        self.banks.insert(
            lid,
            [Some(Bank::Original(new_g)), Some(Bank::Original(new_d))],
        );
        self.placement.sync_layer_from_table(&table)?;
        self.layer_tables.insert(lid, table);
        self.part_meta.insert(lid, meta);
        self.sync_ledger();
        let new_bytes = self.layer_vram_bytes(lid);
        Ok(new_bytes as i64 - old_bytes as i64)
    }

    fn slot_of(&self, id: ExpertId) -> Result<usize, EngError> {
        if let Some(table) = self.layer_tables.get(&id.layer)
            && !table.is_full_direct()
        {
            table
                .slot_of(id.expert)
                .ok_or_else(|| bad("GGUF compacted layer missing slot for resident expert"))
        } else {
            Ok(id.expert as usize)
        }
    }

    pub(super) fn is_compacted(&self, layer: u32) -> bool {
        self.layer_tables
            .get(&layer)
            .is_some_and(|table| !table.is_full_direct())
    }

    pub(super) fn has_compacted_layers(&self) -> bool {
        self.layer_tables
            .values()
            .any(|table| !table.is_full_direct())
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) fn layer_table(&self, layer: u32) -> Option<&LayerBlockTable> {
        self.layer_tables.get(&layer)
    }

    #[allow(dead_code)]
    pub(super) fn indexed_occupancy_summary(&self) -> LayerOccupancySnapshot {
        sum_indexed_occupancy_snapshots(self.layer_tables.values())
    }

    #[allow(dead_code)]
    pub(super) fn total_occupancy_summary(&self) -> LayerOccupancySnapshot {
        sum_occupancy_snapshots(self.layer_tables.values())
    }

    pub(super) fn can_swap_compacted_slot(
        &self,
        experts: u32,
        layer: u32,
        evict_expert: u32,
        promote_expert: u32,
    ) -> bool {
        if evict_expert == promote_expert || evict_expert >= experts || promote_expert >= experts {
            return false;
        }
        let Some(table) = self.layer_tables.get(&layer) else {
            return false;
        };
        if table.is_full_direct() {
            return false;
        }
        let Some([Some(Bank::Original(_)), Some(Bank::Original(_))]) = self.banks.get(&layer)
        else {
            return false;
        };
        if !self.part_meta.contains_key(&layer) {
            return false;
        }
        let evict_id = ExpertId {
            layer,
            expert: evict_expert,
        };
        let promote_id = ExpertId {
            layer,
            expert: promote_expert,
        };
        self.placement.placement(evict_id) == Placement::Gpu
            && self.placement.placement(promote_id) != Placement::Gpu
            && table
                .descriptor(evict_expert)
                .is_some_and(BlockDescriptor::is_evictable)
            && table.find_owned_slot(promote_expert).is_none()
    }

    /// Zero-net-VRAM in-place replacement of a single compacted slot: overwrites `evict_expert`'s
    /// physical slot in `[w13, w2]` with `promote_expert`'s raw GGUF slices and flips the shared
    /// [`LayerBlockTable`] and `Residency` placement. Caller must synchronize GPU streams before
    /// invoking so no active kernel reads `evict_expert`'s slot.
    pub(super) fn swap_compacted_slot(
        &mut self,
        ctx: &CudaContext,
        experts: u32,
        layer: u32,
        evict_expert: u32,
        promote_expert: u32,
        parts: [&[u8]; 2],
    ) -> Result<u64, EngError> {
        let [gate_bytes, down_bytes] = parts;
        if !self.can_swap_compacted_slot(experts, layer, evict_expert, promote_expert) {
            return Err(bad(
                "GGUF compacted in-place swap rejected: layer or expert state mismatch",
            ));
        }
        let strides = self
            .part_meta
            .get(&layer)
            .ok_or_else(|| bad("GGUF compacted layer missing part metadata"))?
            .strides;
        let [s0, s1] = strides;
        if gate_bytes.len() != s0 || down_bytes.len() != s1 {
            return Err(bad("GGUF compacted in-place swap payload length mismatch"));
        }
        let slot = self
            .layer_tables
            .get(&layer)
            .and_then(|t| t.slot_of(evict_expert))
            .ok_or_else(|| bad("GGUF compacted slot disappeared before swap"))?;

        let (gate_off, down_off) = (
            slot.checked_mul(s0)
                .ok_or_else(|| bad("GGUF compacted swap gate offset overflow"))?,
            slot.checked_mul(s1)
                .ok_or_else(|| bad("GGUF compacted swap down offset overflow"))?,
        );

        let Some(
            [
                Some(Bank::Original(gate_buf)),
                Some(Bank::Original(down_buf)),
            ],
        ) = self.banks.get(&layer)
        else {
            return Err(bad("GGUF compacted layer missing original packed banks"));
        };
        if gate_off.saturating_add(s0) > gate_buf.bytes()
            || down_off.saturating_add(s1) > down_buf.bytes()
        {
            return Err(bad("GGUF compacted swap target exceeds bank bounds"));
        }

        ctx.upload_at(gate_buf, gate_off, gate_bytes)?;
        if let Err(err) = ctx.upload_at(down_buf, down_off, down_bytes) {
            // Fail closed: `gate_buf` already overwrote `evict_expert`'s slot, so poison the slot
            // in the shared block table rather than allowing a torn [promote_gate, evict_down]
            // pair to execute.
            if let Some(table) = self.layer_tables.get_mut(&layer) {
                let _ = table.poison_slot(slot);
            }
            let _ = self.placement.apply_block_backing(
                ExpertId {
                    layer,
                    expert: evict_expert,
                },
                experts,
                BlockBacking::LocalNvme,
            );
            self.sync_ledger();
            return Err(err);
        }

        let block_bytes = (s0 + s1) as u64;
        let table = self
            .layer_tables
            .get_mut(&layer)
            .ok_or_else(|| bad("GGUF compacted block table missing during commit"))?;
        let (swapped, generation, _delta) =
            table.migrate_block_in_place(evict_expert, promote_expert, block_bytes, 0, 0)?;
        debug_assert_eq!(swapped, slot);
        self.placement.apply_swap_backings(
            layer,
            experts,
            evict_expert,
            promote_expert,
            slot as u32,
            generation,
            0,
        )?;
        self.sync_ledger();
        Ok(block_bytes)
    }

    /// Returns the `[gate_up, down]` device ranges of `id` for an expert currently resident
    /// in an original packed bank (full or compacted). For an evicted `id` (`Nvme`), it
    /// returns `Ok(None)`.
    pub(super) fn original_expert_pair(
        &self,
        id: ExpertId,
    ) -> Result<Option<[DeviceRange<'_>; 2]>, EngError> {
        if self.placement.placement(id) != Placement::Gpu {
            return Ok(None);
        }
        let Some([Some(Bank::Original(gate)), Some(Bank::Original(down))]) =
            self.banks.get(&id.layer)
        else {
            return Ok(None);
        };
        let Some(meta) = self.part_meta.get(&id.layer) else {
            return Ok(None);
        };
        let slot = self.slot_of(id)?;
        let [s0, s1] = meta.strides;
        Ok(Some([
            gate.range(slot * s0, s0)?,
            down.range(slot * s1, s1)?,
        ]))
    }

    /// Returns `[gate_up, down]` streaming [`super::streaming::Matrix`] views directly into
    /// `id`'s GPU-resident packed buffers (zero PCIe DMA). For an evicted `id` (`Nvme`), it
    /// returns `Ok(None)`.
    pub(super) fn original_expert_matrices(
        &self,
        id: ExpertId,
    ) -> Result<Option<[super::streaming::Matrix<'_>; 2]>, EngError> {
        if self.placement.placement(id) != Placement::Gpu {
            return Ok(None);
        }
        let Some([Some(Bank::Original(gate)), Some(Bank::Original(down))]) =
            self.banks.get(&id.layer)
        else {
            return Ok(None);
        };
        let Some(meta) = self.part_meta.get(&id.layer) else {
            return Ok(None);
        };
        let slot = self.slot_of(id)?;
        let e = id.expert as usize;
        let (Some(&scale0), Some(&scale1)) = (meta.scales[0].get(e), meta.scales[1].get(e)) else {
            return Err(bad("GGUF packed layer missing expert tensor scale"));
        };
        let [s0, s1] = meta.strides;
        Ok(Some([
            super::streaming::Matrix {
                data: gate.range(slot * s0, s0)?,
                shape: meta.shapes[0],
                scale: scale0,
            },
            super::streaming::Matrix {
                data: down.range(slot * s1, s1)?,
                shape: meta.shapes[1],
                scale: scale1,
            },
        ]))
    }

    fn cassette_original_bank(
        &self,
        id: ExpertId,
        part: usize,
        experts: u32,
        slice_len: usize,
    ) -> Result<Option<(&DeviceBuffer, usize)>, EngError> {
        let Some(bank) = self
            .banks
            .get(&id.layer)
            .and_then(|parts| parts.get(part))
            .and_then(Option::as_ref)
        else {
            return Ok(None);
        };
        let raw = match bank {
            Bank::Original(buf) => buf,
            Bank::Converted(_) => {
                return Err(EngError::BadRequest(
                    "Inkling cassette does not support converted NVFP4 resident banks".into(),
                ));
            }
        };
        if self.placement.placement(id) != Placement::Gpu {
            return Ok(None);
        }
        let n = experts as usize;
        let stride = if let Some(meta) = self.part_meta.get(&id.layer) {
            meta.strides[part]
        } else if n > 0 && raw.bytes().is_multiple_of(n) {
            raw.bytes() / n
        } else {
            return Err(EngError::BadRequest(
                "Inkling cassette bank size is not divisible by expert count".into(),
            ));
        };
        if slice_len != stride {
            return Err(EngError::BadRequest(format!(
                "Inkling cassette slice length {slice_len} does not match bank stride {stride}"
            )));
        }
        let slot = self.slot_of(id)?;
        let offset = slot
            .checked_mul(stride)
            .ok_or_else(|| EngError::BadRequest("Inkling cassette bank offset overflow".into()))?;
        if offset
            .checked_add(stride)
            .ok_or_else(|| EngError::BadRequest("Inkling cassette bank offset overflow".into()))?
            > raw.bytes()
        {
            return Err(EngError::BadRequest(
                "Inkling cassette offset exceeds resident bank bounds".into(),
            ));
        }
        Ok(Some((raw, offset)))
    }

    /// Validates that one expert slice targets a cold slot or an original packed GPU bank.
    pub(super) fn validate_cassette_slice(
        &self,
        id: ExpertId,
        part: usize,
        experts: u32,
        slice_len: usize,
    ) -> Result<(), EngError> {
        self.cassette_original_bank(id, part, experts, slice_len)
            .map(|_| ())
    }

    /// Reads one resident expert slice from an original packed GPU bank into `out`.
    /// Returns `Ok(false)` for a cold (`Nvme`) expert.
    pub(super) fn read_cassette_slice(
        &self,
        ctx: &CudaContext,
        id: ExpertId,
        part: usize,
        experts: u32,
        sync: impl FnOnce() -> Result<(), EngError>,
        out: &mut [u8],
    ) -> Result<bool, EngError> {
        let Some((raw, offset)) = self.cassette_original_bank(id, part, experts, out.len())? else {
            return Ok(false);
        };
        sync()?;
        ctx.download_range(raw.range(offset, out.len())?, out)?;
        Ok(true)
    }

    /// Writes one expert slice into an original packed GPU bank for a resident expert.
    /// Returns `Ok(false)` for a cold (`Nvme`) expert.
    pub(super) fn write_cassette_slice(
        &self,
        ctx: &CudaContext,
        id: ExpertId,
        part: usize,
        experts: u32,
        sync: impl FnOnce() -> Result<(), EngError>,
        data: &[u8],
    ) -> Result<bool, EngError> {
        let Some((raw, offset)) = self.cassette_original_bank(id, part, experts, data.len())?
        else {
            return Ok(false);
        };
        sync()?;
        ctx.upload_at(raw, offset, data)?;
        Ok(true)
    }

    /// Device bytes currently held by `layer`'s resident expert stacks (`0` for a
    /// non-resident layer).
    pub(super) fn layer_vram_bytes(&self, layer: u32) -> u64 {
        self.banks
            .get(&layer)
            .into_iter()
            .flatten()
            .flatten()
            .map(|bank| match bank {
                Bank::Original(raw) => raw.bytes() as u64,
                Bank::Converted(p) => (p.codes.bytes() + p.scales.bytes()) as u64,
            })
            .sum()
    }

    /// The two original stacks of `layer`.
    pub(super) fn original_layer(&self, layer: u32) -> Result<[DeviceRange<'_>; 2], EngError> {
        let Some([Some(Bank::Original(gate)), Some(Bank::Original(down))]) = self.banks.get(&layer)
        else {
            return Err(bad("GGUF resident layer has no original packed stacks"));
        };
        Ok([gate.range(0, gate.bytes())?, down.range(0, down.bytes())?])
    }

    /// The two original stacks of a layer uploaded whole (`LayerBlockMode::FullDirect`): the
    /// stacks the grouped tensor-core GEMM may read with zero slot indirection, `None` for any
    /// other layer.
    pub(super) fn whole_layer(&self, layer: u32) -> Option<[DeviceRange<'_>; 2]> {
        if !self
            .layer_tables
            .get(&layer)
            .is_some_and(LayerBlockTable::is_full_direct)
        {
            return None;
        }
        let Some([Some(Bank::Original(gate)), Some(Bank::Original(down))]) = self.banks.get(&layer)
        else {
            return None;
        };
        Some([
            gate.range(0, gate.bytes()).ok()?,
            down.range(0, down.bytes()).ok()?,
        ])
    }

    pub(super) fn ranges(
        &self,
        id: ExpertId,
        part: usize,
        lengths: [usize; 2],
    ) -> Result<Option<Weight<'_>>, EngError> {
        if self.placement.placement(id) != Placement::Gpu {
            return Ok(None);
        }
        let buffers = self
            .banks
            .get(&id.layer)
            .and_then(|bank| bank.get(part))
            .and_then(Option::as_ref)
            .ok_or_else(|| bad("GGUF tier assigned an expert without a device bank"))?;
        let index = self.slot_of(id)?;
        Ok(Some(match buffers {
            Bank::Original(raw) => {
                let len = lengths[0] + lengths[1];
                Weight::Original(raw.range(index * len, len)?)
            }
            Bank::Converted(p) => Weight::Converted(p.ranges_len(index, lengths)?),
        }))
    }

    pub(super) fn placement(&self) -> &Residency {
        &self.placement
    }

    pub(super) fn bytes(&self) -> u64 {
        self.banks
            .values()
            .flatten()
            .flatten()
            .map(|bank| match bank {
                Bank::Original(raw) => raw.bytes() as u64,
                Bank::Converted(p) => (p.codes.bytes() + p.scales.bytes()) as u64,
            })
            .sum()
    }
}

fn layer_bytes(layer: &ExpertLayer<'_>) -> u64 {
    layer.parts.iter().map(|part| part.bytes.len() as u64).sum()
}

struct Source<'a> {
    direct: bool,
    layers: &'a [ExpertLayer<'a>],
    file: &'a MappedFile,
    experts: u32,
}

impl Source<'_> {
    fn layer(&self, layer: u32) -> Result<&ExpertLayer<'_>, EngError> {
        self.layers
            .iter()
            .find(|entry| entry.layer == layer)
            .ok_or_else(|| bad("GGUF tier requested an unknown layer"))
    }
}

impl ExpertPayloadSource for Source<'_> {
    fn parts(&self) -> usize {
        2
    }

    fn payload(&mut self, id: ExpertId, part: usize) -> Result<ExpertPayload, EngError> {
        let part = self
            .layer(id.layer)?
            .parts
            .get(part)
            .ok_or_else(|| bad("GGUF tier requested an unknown expert part"))?;
        if id.expert >= self.experts {
            return Err(bad("GGUF tier requested an out-of-range expert"));
        }
        let size = part.bytes.len() / self.experts as usize;
        let offset = id.expert as usize * size;
        let n = part.shape[0] as usize * part.shape[1] as usize;
        let raw = &part.bytes[offset..][..size];
        let (data, scales) = if self.direct {
            (raw.to_vec(), Vec::new())
        } else {
            let mut data = vec![0; n / 2];
            let mut scales = vec![0; n / 16];
            repack_nvfp4_into(raw, &mut data, &mut scales)?;
            (data, scales)
        };
        let tensor_scale = crate::family::inkling::inkling2::gguf_weights::expert_scale(
            part.tensor_scales,
            id.expert as usize,
        )?;
        Ok(ExpertPayload {
            data,
            scales,
            tensor_scale,
            shape: part.shape,
        })
    }

    fn release_layer(&mut self, layer: u32) -> Result<(), EngError> {
        for part in &self.layer(layer)?.parts {
            self.file.drop_cache(part.file_range.clone())?;
        }
        Ok(())
    }
}

struct Store<'a> {
    ctx: &'a CudaContext,
    experts: u32,
    banks: &'a mut BTreeMap<u32, [Option<Bank>; 2]>,
}

impl GpuExpertStore for Store<'_> {
    fn upload(
        &mut self,
        id: ExpertId,
        part: usize,
        payload: &ExpertPayload,
    ) -> Result<(), EngError> {
        let [data, scales] = [payload.data.as_slice(), payload.scales.as_slice()];
        let slot = self
            .banks
            .entry(id.layer)
            .or_default()
            .get_mut(part)
            .ok_or_else(|| bad("GGUF tier requested an unknown device bank"))?;
        if slot.is_none() {
            let count = self.experts as usize;
            let bank_bytes = |one: usize| {
                one.checked_mul(count)
                    .ok_or_else(|| bad("GGUF expert bank size overflows usize"))
            };
            let codes = self.ctx.allocate(bank_bytes(data.len())?)?;
            *slot = Some(if scales.is_empty() {
                Bank::Original(codes)
            } else {
                Bank::Converted(PackedBuffers {
                    codes,
                    scales: self.ctx.allocate(bank_bytes(scales.len())?)?,
                })
            });
        }
        let bank = slot.as_ref().expect("allocated bank");
        match bank {
            Bank::Original(raw) => self
                .ctx
                .upload_at(raw, id.expert as usize * data.len(), data),
            Bank::Converted(bank) => {
                let [d, s] = bank.ranges_len(id.expert as usize, [data.len(), scales.len()])?;
                self.ctx.upload_at(d.buffer(), d.offset(), data)?;
                self.ctx.upload_at(s.buffer(), s.offset(), scales)
            }
        }
    }

    fn free_bytes(&self) -> Result<u64, EngError> {
        Ok(self.ctx.memory_info()?.free as u64)
    }

    fn headroom_bytes(&self) -> Result<u64, EngError> {
        device_headroom(self.ctx)
    }

    fn reserved_bytes(&self) -> u64 {
        // Dense, streaming and activation buffers were admitted and allocated first.
        0
    }

    fn finish_placement(&mut self, _: u64) -> Result<(), EngError> {
        Ok(())
    }
}

#[cfg(test)]
mod compaction_tests {
    use crate::expert_tier::{LayerBlockTable, LogicalBlockKind};

    #[test]
    fn compacted_slot_map_tracks_kept_and_evicted_experts() {
        let table = LayerBlockTable::new_indexed_from_slots(
            [0; 8],
            LogicalBlockKind::RoutedExpert,
            0,
            8,
            &[1, 3, 6],
            128,
            0,
            None,
        )
        .unwrap();
        assert_eq!(
            table.block_to_slot().unwrap(),
            &[-1, 0, -1, 1, -1, -1, 2, -1]
        );
        let empty = LayerBlockTable::new_indexed_from_slots(
            [0; 8],
            LogicalBlockKind::RoutedExpert,
            0,
            4,
            &[],
            128,
            0,
            None,
        )
        .unwrap();
        assert_eq!(empty.block_to_slot().unwrap(), &[-1, -1, -1, -1]);
        let full = LayerBlockTable::new_indexed_from_slots(
            [0; 8],
            LogicalBlockKind::RoutedExpert,
            0,
            4,
            &[0, 1, 2, 3],
            128,
            0,
            None,
        )
        .unwrap();
        assert_eq!(full.block_to_slot().unwrap(), &[0, 1, 2, 3]);
    }

    #[test]
    fn compacted_slot_map_in_place_swap_reuses_exact_slot_and_rejects_invalid_pairs() {
        let mut table = LayerBlockTable::new_indexed_from_slots(
            [0; 8],
            LogicalBlockKind::RoutedExpert,
            0,
            6,
            &[1, 3, 5],
            128,
            0,
            None,
        )
        .unwrap();
        let (slot, _gen, delta) = table.migrate_block_in_place(3, 0, 128, 0, 1).unwrap();
        assert_eq!((slot, delta), (1, 0));
        assert_eq!(table.block_to_slot().unwrap(), &[1, 0, -1, -1, -1, 2]);
        // Reject self-swap, non-resident evict, already-resident promote, and out-of-bounds.
        assert!(table.migrate_block_in_place(1, 1, 128, 0, 2).is_err());
        assert!(table.migrate_block_in_place(3, 2, 128, 0, 2).is_err());
        assert!(table.migrate_block_in_place(1, 5, 128, 0, 2).is_err());
        assert!(table.migrate_block_in_place(1, 6, 128, 0, 2).is_err());
        assert_eq!(table.block_to_slot().unwrap(), &[1, 0, -1, -1, -1, 2]);
    }

    #[test]
    #[ignore = "requires admitted CUDA GPU; run via fifi-gpu-run with --ignored --test-threads=1"]
    fn swap_compacted_slot_in_place_preserves_vram_and_payload_parity() {
        use super::{Bank, INKLING_TRANSFER_CHUNK_BYTES, PackedLayerMeta, ResidentExperts};
        use crate::{
            expert_tier::{ExpertId, LayerBlockTable, Placement, Residency},
            kernels::cuda::{CudaContext, device_present, record_device_test_passed},
        };
        use std::collections::BTreeMap;

        let test_name = "swap_compacted_slot_in_place_preserves_vram_and_payload_parity";
        if !device_present(test_name) {
            return;
        }
        let ctx = CudaContext::new().expect("open CUDA context");
        let layer = 0u32;
        let experts = 4u32;
        let s0 = 64usize;
        let s1 = 48usize;

        // Compacted bank holds 2 slots: initially expert 1 in slot 0 and expert 3 in slot 1.
        let gate_buf = ctx.allocate(2 * s0).expect("alloc gate");
        let down_buf = ctx.allocate(2 * s1).expect("alloc down");
        let exp_payload = |e: u8, len: usize| -> Vec<u8> {
            (0..len)
                .map(|i| e.wrapping_mul(37).wrapping_add(i as u8))
                .collect()
        };
        let e1_g = exp_payload(1, s0);
        let e1_d = exp_payload(11, s1);
        let e3_g = exp_payload(3, s0);
        let e3_d = exp_payload(13, s1);
        let e2_g = exp_payload(2, s0);
        let e2_d = exp_payload(12, s1);

        ctx.upload_at(&gate_buf, 0, &e1_g).unwrap();
        ctx.upload_at(&down_buf, 0, &e1_d).unwrap();
        ctx.upload_at(&gate_buf, s0, &e3_g).unwrap();
        ctx.upload_at(&down_buf, s1, &e3_d).unwrap();

        let mut placement = Residency::default();
        placement.mark_expert(layer, 1, experts);
        placement.mark_expert(layer, 3, experts);
        let mut banks = BTreeMap::new();
        banks.insert(
            layer,
            [
                Some(Bank::Original(gate_buf)),
                Some(Bank::Original(down_buf)),
            ],
        );
        let block_bytes = (s0 + s1) as u64;
        let mut layer_tables = BTreeMap::new();
        layer_tables.insert(
            layer,
            LayerBlockTable::new_indexed_gpu_chunked(
                layer,
                experts as usize,
                &[1, 3],
                block_bytes,
                INKLING_TRANSFER_CHUNK_BYTES,
            )
            .unwrap(),
        );
        let mut part_meta = BTreeMap::new();
        part_meta.insert(
            layer,
            PackedLayerMeta {
                strides: [s0, s1],
                shapes: [[8, 8], [8, 6]],
                scales: [vec![1.0, 1.1, 1.2, 1.3], vec![2.0, 2.1, 2.2, 2.3]],
            },
        );

        let mut resident = ResidentExperts {
            placement,
            banks,
            layer_tables,
            part_meta,
            policy: super::LoadPolicy::DISCRETE,
            ledger: crate::family::mem::ExpertLedgerBinding::default(),
            cache_bytes: 0,
        };
        let ledger = std::sync::Arc::new(crate::family::mem::ResourceLedger::discrete(
            4 << 30,
            8 << 30,
        ));
        // Mirror production order: cache bytes allocated before ledger bind are adopted.
        resident.set_cache_bytes(4096);
        resident.bind_resource_ledger(&ledger, 0, true);
        assert_eq!(
            ledger
                .snapshot()
                .domain(crate::family::mem::PhysicalMemoryDomain::DiscreteDevice)
                .committed_physical_bytes(),
            2 * block_bytes + 4096
        );
        resident.sync_ledger();
        let staged = ledger.snapshot().category(
            crate::family::mem::PhysicalMemoryDomain::DiscreteDevice,
            crate::family::mem::ResourceCategory::StagingBuffers,
        );
        assert_eq!(staged.occupied_bytes, 4096);
        assert_eq!(staged.reclaimable_bytes, 4096);
        resident.set_cache_bytes(0);
        let cleared = ledger.snapshot().category(
            crate::family::mem::PhysicalMemoryDomain::DiscreteDevice,
            crate::family::mem::ResourceCategory::StagingBuffers,
        );
        assert_eq!(cleared.peak_live_bytes, 4096);
        assert_eq!(cleared.reclaimable_bytes, 0);
        assert_eq!(
            ledger
                .snapshot()
                .domain(crate::family::mem::PhysicalMemoryDomain::DiscreteDevice)
                .committed_physical_bytes(),
            2 * block_bytes
        );
        let bytes_before = resident.bytes();
        assert!(resident.is_compacted(layer));
        assert!(resident.has_compacted_layers());
        assert_eq!(
            resident.indexed_occupancy_summary().resident_bytes,
            2 * block_bytes
        );
        assert_eq!(
            resident.total_occupancy_summary().resident_bytes,
            2 * block_bytes
        );
        assert!(resident.can_swap_compacted_slot(experts, layer, 3, 2));
        assert!(!resident.can_swap_compacted_slot(experts, layer, 0, 2));
        assert!(!resident.can_swap_compacted_slot(experts, layer, 3, 1));

        // Swap out expert 3 (slot 1) and promote expert 2 in place.
        let uploaded = resident
            .swap_compacted_slot(&ctx, experts, layer, 3, 2, [&e2_g, &e2_d])
            .expect("in-place swap should succeed");
        assert_eq!(uploaded, (s0 + s1) as u64);
        assert_eq!(resident.bytes(), bytes_before, "zero net VRAM delta");
        assert_eq!(
            resident.indexed_occupancy_summary().resident_bytes,
            2 * block_bytes
        );
        assert_eq!(
            resident.total_occupancy_summary().resident_bytes,
            2 * block_bytes
        );
        assert!(
            resident
                .layer_table(layer)
                .unwrap()
                .check_invariants()
                .is_ok()
        );
        assert_eq!(
            resident
                .placement()
                .placement(ExpertId { layer, expert: 3 }),
            Placement::Nvme
        );
        assert_eq!(
            resident
                .placement()
                .placement(ExpertId { layer, expert: 2 }),
            Placement::Gpu
        );
        assert!(
            resident
                .original_expert_matrices(ExpertId { layer, expert: 3 })
                .unwrap()
                .is_none()
        );
        let mats2 = resident
            .original_expert_matrices(ExpertId { layer, expert: 2 })
            .unwrap()
            .expect("promoted expert 2 resident");
        assert_eq!(mats2[0].scale, 1.2);
        assert_eq!(mats2[1].scale, 2.2);
        assert_eq!(mats2[0].data.offset(), s0);
        assert_eq!(mats2[1].data.offset(), s1);

        // Download full compacted banks and verify exact bytes for both untouched slot 0 (expert 1)
        // and replaced slot 1 (expert 2).
        let Some([Some(Bank::Original(g_buf)), Some(Bank::Original(d_buf))]) =
            resident.banks.get(&layer)
        else {
            panic!("expected original compacted banks");
        };
        let mut g_host = vec![0u8; 2 * s0];
        let mut d_host = vec![0u8; 2 * s1];
        ctx.download(g_buf, &mut g_host).unwrap();
        ctx.download(d_buf, &mut d_host).unwrap();
        assert_eq!(&g_host[..s0], e1_g.as_slice());
        assert_eq!(&d_host[..s1], e1_d.as_slice());
        assert_eq!(&g_host[s0..], e2_g.as_slice());
        assert_eq!(&d_host[s1..], e2_d.as_slice());

        // Reject invalid swap after commit without corrupting resident state.
        assert!(
            resident
                .swap_compacted_slot(&ctx, experts, layer, 3, 0, [&e2_g, &e2_d])
                .is_err()
        );
        record_device_test_passed(test_name);
    }
}
