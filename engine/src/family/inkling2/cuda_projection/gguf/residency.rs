//! Adapt contiguous GGUF expert stacks to the shared expert tier.

use std::{
    cell::Cell,
    collections::{BTreeMap, BTreeSet},
    ops::Range,
};

use super::super::{PackedBuffers, bad};
use crate::{
    EngError,
    expert_tier::{
        ExpertId, ExpertPayload, ExpertPayloadSource, GpuExpertStore, GpuLayerPlan, Placement,
        Residency, auto_fit_gpu_layers_with_headroom, expert_cache_reserve, place_gpu_layers,
        vram_headroom_for_total,
    },
    family::inkling2::switches::Switch,
    family::mapped_file::MappedFile,
    kernels::cuda::{
        CudaContext, DeviceBuffer, DeviceRange, LoadPolicy, LoadRequirement, PinnedUploader,
        device_is_integrated, retry_on_oom,
    },
    weights::repack_nvfp4_into,
};

pub(in crate::family::inkling2) struct ExpertStack<'a> {
    pub bytes: &'a [u8],
    pub file_range: Range<usize>,
    pub tensor_scales: Option<&'a [u8]>,
    pub shape: [u32; 2],
}

pub(in crate::family::inkling2) struct ExpertLayer<'a> {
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
            s0.push(crate::family::inkling2::gguf_weights::expert_scale(
                gate.tensor_scales,
                e,
            )?);
            s1.push(crate::family::inkling2::gguf_weights::expert_scale(
                down.tensor_scales,
                e,
            )?);
        }
        Ok(Self {
            strides,
            shapes,
            scales: [s0, s1],
        })
    }
}

pub(super) struct ResidentExperts {
    placement: Residency,
    banks: BTreeMap<u32, [Option<Bank>; 2]>,
    /// The layers whose two original stacks were uploaded whole at load (not filled slot by slot
    /// through the expert cache).
    whole: BTreeSet<u32>,
    /// Per-layer compacted slot map (`expert_id -> Some(compact_slot)`) for layers physically
    /// compacted to a subset of resident experts via `apply_layer_mask`. Absent for full layers.
    compacted_slots: BTreeMap<u32, Vec<Option<usize>>>,
    /// Per-layer packed geometry and scalar tensor scales for direct compacted GPU dispatch.
    part_meta: BTreeMap<u32, PackedLayerMeta>,
    /// The load policy of the load that built this (`kernels::cuda::load_policy`); its
    /// synchronous reloads drop each layer's pages under it.
    policy: LoadPolicy,
}

pub(super) fn device_headroom(ctx: &CudaContext) -> Result<u64, EngError> {
    Ok(vram_headroom_for_total(ctx.memory_info()?.total as u64))
}

/// The host's two figures for the load's rule, read once: what a plan may spend
/// (`HostFacts::spare`: `MemAvailable` above the OS floor and the other engines' promises, the
/// figure every admission refuses against) and the host's memory at the load (the spare plus
/// `HostFacts::kept_back`, the bytes the floor keeps from a plan).
fn host_figures() -> Result<(u64, u64), EngError> {
    crate::family::mem::HostFacts::read("Inkling GGUF load policy", "Inkling")
        .map(|host| (host.spare(), host.spare().saturating_add(host.kept_back())))
}

/// The rules of this load and the line that records the choice, returned with whether the mode
/// is one of the two that record (the caller prints its own line after the load). The unset
/// name and every value other than `1` and `auto` keep the discrete rules, those of every load
/// before the policy was shared, and read and print nothing. `1` arms the rules of the device
/// class (`LoadPolicy::for_device`); `auto` lets the host's figures choose
/// (`LoadRequirement::select`). On an integrated device those figures are printed with the
/// choice, so a forced arm shows what the host would have selected.
fn load_policy(
    ctx: &CudaContext,
    planned_device_bytes: u64,
    file_bytes: u64,
) -> Result<(LoadPolicy, bool), EngError> {
    let forced = Switch::LoadPolicy.on();
    if !forced && !Switch::LoadPolicy.automatic() {
        return Ok((LoadPolicy::DISCRETE, false));
    }
    if !device_is_integrated()? {
        return Ok((LoadPolicy::for_device(false), true));
    }
    let (host_spare, host_window) = host_figures()?;
    let requirement = LoadRequirement {
        planned_device_bytes,
        file_bytes,
        reserve_bytes: device_headroom(ctx)?,
        host_spare,
        host_window,
    };
    let by_host = requirement.select();
    let (policy, source) = if forced {
        (LoadPolicy::for_device(true), "the switch")
    } else {
        (by_host, "the host")
    };
    eprintln!(
        "Inkling GGUF load policy: {} rules by {}; the host selects the {} rules; stock peak {} \
         bytes (expert plan {}, file {}, reserve {}) against a host window of {} bytes \
         (a host spare of {} bytes)",
        rules_name(policy),
        source,
        rules_name(by_host),
        requirement
            .stock_peak_bytes()
            .map_or_else(|| "beyond u64".to_owned(), |peak| peak.to_string()),
        requirement.planned_device_bytes,
        requirement.file_bytes,
        requirement.reserve_bytes,
        requirement.host_window,
        requirement.host_spare,
    );
    Ok((policy, true))
}

fn rules_name(policy: LoadPolicy) -> &'static str {
    if policy == LoadPolicy::DISCRETE {
        "discrete"
    } else {
        "integrated"
    }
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
            whole: BTreeSet::new(),
            compacted_slots: BTreeMap::new(),
            part_meta: BTreeMap::new(),
            policy,
        }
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
        Ok(Self {
            placement,
            ..Self::empty(banks, LoadPolicy::DISCRETE)
        })
    }

    /// Packed tensors can have different sizes in each layer. Allocate both
    /// parts before admitting the layer so driver rounding cannot consume headroom.
    ///
    /// Under the load policy an integrated device evicts the whole file first, retries one
    /// layer's upload after a device out-of-memory, and drops each layer's pages of the file
    /// once both of its stacks are on the device (`kernels::cuda::load_policy`).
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
            residency.whole.insert(layer.layer);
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
            eprintln!(
                "Inkling GGUF load: {} of {} expert layers resident ({} bytes) under the {} rules",
                residency.whole.len(),
                layers.len(),
                resident_bytes,
                rules_name(policy),
            );
        }
        Ok(residency)
    }

    /// Physically frees both packed expert stacks of `layer` and marks all of its experts
    /// non-resident (`Placement::Nvme`), returning the exact device bytes freed.
    pub(super) fn evict_whole_layer(&mut self, layer: u32) -> u64 {
        self.whole.remove(&layer);
        self.compacted_slots.remove(&layer);
        self.placement.evict_layer(layer);
        let Some(parts) = self.banks.remove(&layer) else {
            return 0;
        };
        parts
            .into_iter()
            .flatten()
            .map(|bank| match bank {
                Bank::Original(raw) => raw.bytes() as u64,
                Bank::Converted(p) => (p.codes.bytes() + p.scales.bytes()) as u64,
            })
            .sum()
    }

    /// Re-uploads both packed expert stacks of `layer` directly from the mapped file (used for
    /// startup rollback if a cold-eviction unlock attempt still could not fit its target, and for
    /// full layer restoration after per-expert compaction).
    pub(super) fn reload_whole_layer(
        &mut self,
        ctx: &CudaContext,
        experts: u32,
        layer: &ExpertLayer<'_>,
        file: &MappedFile,
    ) -> Result<(), EngError> {
        self.reload_whole_layer_with_cache_hint(ctx, experts, layer, file, true)
    }

    /// Re-uploads both packed expert stacks of `layer` from `file`, optionally retaining the
    /// OS page cache (`drop_page_cache = false`) so repeated phase-residency promotions stream
    /// from warm host RAM over PCIe instead of re-reading NVMe.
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
    /// [`PinnedUploader`] only if the post-allocation free VRAM respects `headroom`. Returns
    /// `Ok(true)` when admitted and enqueued, or `Ok(false)` (leaving VRAM untouched with zero
    /// DMA queued) if the driver-rounded allocation would breach `headroom`. Caller must call
    /// `uploader.finish()` before launching kernels against the promoted layers.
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
        self.compacted_slots.remove(&layer.layer);
        self.banks.insert(
            layer.layer,
            [Some(Bank::Original(w13)), Some(Bank::Original(w2))],
        );
        self.whole.insert(layer.layer);
        if experts > 0 {
            self.part_meta
                .insert(layer.layer, PackedLayerMeta::from_layer(layer, experts)?);
        }
        for expert in 0..experts {
            self.placement.mark_expert(layer.layer, expert, experts);
        }
        Ok(())
    }

    /// Physically compacts or restores `layer`'s packed expert stacks to hold exactly the experts
    /// marked `true` in `resident_mask`, returning the signed VRAM delta (`new_bytes - old_bytes`,
    /// negative when VRAM was freed).
    ///
    /// - All `false`: delegates to [`Self::evict_whole_layer`].
    /// - All `true`: restores the contiguous full layer (re-enabling `whole_layer` / CUDA Graphs).
    /// - Partial subset (`0 < keep < experts`): compacts kept experts into tighter `DeviceBuffer`s
    ///   using zero-PCIe GPU device-to-device copy when VRAM headroom permits, falling back to
    ///   drop-then-upload of only the kept experts from `layer.parts` when VRAM is tight.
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
            if self.whole.contains(&lid) && !self.compacted_slots.contains_key(&lid) {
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
        // and both compacted allocations fit alongside the old buffers.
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
            let stream = ctx.stream()?;
            let old_map = self.compacted_slots.get(&lid);
            for (dst_slot, &exp) in keep_ids.iter().enumerate() {
                let src_slot = old_map
                    .and_then(|m| m.get(exp).copied().flatten())
                    .unwrap_or(exp);
                ctx.copy_device(
                    &stream,
                    old_g.range(src_slot * strides[0], strides[0])?,
                    new_g.range(dst_slot * strides[0], strides[0])?,
                )?;
                ctx.copy_device(
                    &stream,
                    old_d.range(src_slot * strides[1], strides[1])?,
                    new_d.range(dst_slot * strides[1], strides[1])?,
                )?;
            }
            stream.synchronize()?;
            Some([new_g, new_d])
        } else {
            None
        };

        let [new_g, new_d] = match compacted_pair {
            Some(pair) => pair,
            None => {
                // Tight-VRAM or cold-reload path: release old buffers first, then upload only the
                // kept experts from the mapped GGUF file.
                let _ = self.evict_whole_layer(lid);
                let new_g = ctx.allocate(new_sizes[0])?;
                let new_d = ctx.allocate(new_sizes[1])?;
                for (dst_slot, &exp) in keep_ids.iter().enumerate() {
                    let g_src = &gate.bytes[exp * strides[0]..][..strides[0]];
                    let d_src = &down.bytes[exp * strides[1]..][..strides[1]];
                    ctx.upload_at(&new_g, dst_slot * strides[0], g_src)?;
                    ctx.upload_at(&new_d, dst_slot * strides[1], d_src)?;
                }
                drop_parts(&self.policy, file, layer)?;
                [new_g, new_d]
            }
        };

        let slot_map = build_compacted_slot_map(n_exp, &keep_ids);
        let meta = PackedLayerMeta::from_layer(layer, experts)?;
        self.whole.remove(&lid);
        self.banks.insert(
            lid,
            [Some(Bank::Original(new_g)), Some(Bank::Original(new_d))],
        );
        self.compacted_slots.insert(lid, slot_map);
        self.part_meta.insert(lid, meta);
        self.placement.evict_layer(lid);
        for &exp in &keep_ids {
            self.placement.mark_expert(lid, exp as u32, experts);
        }
        let new_bytes = self.layer_vram_bytes(lid);
        Ok(new_bytes as i64 - old_bytes as i64)
    }

    fn slot_of(&self, id: ExpertId) -> Result<usize, EngError> {
        if let Some(map) = self.compacted_slots.get(&id.layer) {
            map.get(id.expert as usize)
                .copied()
                .flatten()
                .ok_or_else(|| bad("GGUF compacted layer missing slot for resident expert"))
        } else {
            Ok(id.expert as usize)
        }
    }

    pub(super) fn is_compacted(&self, layer: u32) -> bool {
        self.compacted_slots.contains_key(&layer)
    }

    pub(super) fn has_compacted_layers(&self) -> bool {
        !self.compacted_slots.is_empty()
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
        let Some(slot_map) = self.compacted_slots.get(&layer) else {
            return false;
        };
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
            && slot_map
                .get(evict_expert as usize)
                .copied()
                .flatten()
                .is_some()
            && slot_map
                .get(promote_expert as usize)
                .copied()
                .flatten()
                .is_none()
    }

    /// Zero-net-VRAM in-place replacement of a single compacted slot: overwrites `evict_expert`'s
    /// physical slot in `[w13, w2]` with `promote_expert`'s raw GGUF slices and flips the slot map
    /// and `Residency` placement. Caller must synchronize GPU streams before invoking so no active
    /// kernel reads `evict_expert`'s slot.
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
            .compacted_slots
            .get(&layer)
            .and_then(|m| m.get(evict_expert as usize).copied().flatten())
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
            // Fail closed: `gate_buf` already overwrote `evict_expert`'s slot, so unmap it
            // rather than allowing a torn [promote_gate, evict_down] pair to execute.
            if let Some(slot_map) = self.compacted_slots.get_mut(&layer)
                && let Some(entry) = slot_map.get_mut(evict_expert as usize)
            {
                *entry = None;
            }
            let _ = self.placement.set_placement(
                ExpertId {
                    layer,
                    expert: evict_expert,
                },
                experts,
                Placement::Nvme,
            );
            return Err(err);
        }

        let slot_map = self
            .compacted_slots
            .get_mut(&layer)
            .ok_or_else(|| bad("GGUF compacted slot map missing during commit"))?;
        let swapped =
            swap_compacted_slot_map(slot_map, evict_expert as usize, promote_expert as usize)
                .ok_or_else(|| bad("GGUF compacted slot map swap failed"))?;
        debug_assert_eq!(swapped, slot);
        self.placement.set_placement(
            ExpertId {
                layer,
                expert: evict_expert,
            },
            experts,
            Placement::Nvme,
        )?;
        self.placement.set_placement(
            ExpertId {
                layer,
                expert: promote_expert,
            },
            experts,
            Placement::Gpu,
        )?;
        Ok((s0 + s1) as u64)
    }

    /// Returns the `[gate_up, down]` device ranges of `id` when it is currently resident in an
    /// original packed bank (full or compacted), or `Ok(None)` when `id` is evicted (`Nvme`).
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

    /// Returns `[gate_up, down]` streaming [`super::streaming::Matrix`] views directly into `id`'s
    /// GPU-resident packed buffers (zero PCIe DMA), or `Ok(None)` when `id` is evicted (`Nvme`).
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

    /// Device bytes currently held by `layer`'s resident expert stacks (`0` if not resident).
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

    /// The two original stacks of a layer uploaded whole: the stacks the grouped tensor-core GEMM
    /// may read, `None` for any other layer.
    pub(super) fn whole_layer(&self, layer: u32) -> Option<[DeviceRange<'_>; 2]> {
        if !self.whole.contains(&layer) {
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

fn build_compacted_slot_map(experts: usize, keep_ids: &[usize]) -> Vec<Option<usize>> {
    let mut map = vec![None; experts];
    for (slot, &exp) in keep_ids.iter().enumerate() {
        if exp < experts {
            map[exp] = Some(slot);
        }
    }
    map
}

fn swap_compacted_slot_map(
    slot_map: &mut [Option<usize>],
    evict_expert: usize,
    promote_expert: usize,
) -> Option<usize> {
    if evict_expert == promote_expert
        || evict_expert >= slot_map.len()
        || promote_expert >= slot_map.len()
    {
        return None;
    }
    if slot_map[promote_expert].is_some() {
        return None;
    }
    let slot = slot_map[evict_expert]?;
    slot_map[evict_expert] = None;
    slot_map[promote_expert] = Some(slot);
    Some(slot)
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
        let tensor_scale = crate::family::inkling2::gguf_weights::expert_scale(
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
    use super::{build_compacted_slot_map, swap_compacted_slot_map};

    #[test]
    fn compacted_slot_map_tracks_kept_and_evicted_experts() {
        let map = build_compacted_slot_map(8, &[1, 3, 6]);
        assert_eq!(
            map,
            vec![None, Some(0), None, Some(1), None, None, Some(2), None]
        );
        assert_eq!(build_compacted_slot_map(4, &[]), vec![None; 4]);
        assert_eq!(
            build_compacted_slot_map(4, &[0, 1, 2, 3]),
            vec![Some(0), Some(1), Some(2), Some(3)]
        );
    }

    #[test]
    fn compacted_slot_map_in_place_swap_reuses_exact_slot_and_rejects_invalid_pairs() {
        let mut map = build_compacted_slot_map(6, &[1, 3, 5]);
        assert_eq!(swap_compacted_slot_map(&mut map, 3, 0), Some(1));
        assert_eq!(map, vec![Some(1), Some(0), None, None, None, Some(2)]);
        // Reject self-swap, non-resident evict, already-resident promote, and out-of-bounds.
        assert_eq!(swap_compacted_slot_map(&mut map, 1, 1), None);
        assert_eq!(swap_compacted_slot_map(&mut map, 3, 2), None);
        assert_eq!(swap_compacted_slot_map(&mut map, 1, 5), None);
        assert_eq!(swap_compacted_slot_map(&mut map, 1, 6), None);
        assert_eq!(map, vec![Some(1), Some(0), None, None, None, Some(2)]);
    }

    #[test]
    #[ignore = "requires admitted CUDA GPU; run via fifi-gpu-run with --ignored --test-threads=1"]
    fn swap_compacted_slot_in_place_preserves_vram_and_payload_parity() {
        use super::{Bank, PackedLayerMeta, ResidentExperts};
        use crate::{
            expert_tier::{ExpertId, Placement, Residency},
            kernels::cuda::{CudaContext, device_present, record_device_test_passed},
        };
        use std::collections::{BTreeMap, BTreeSet};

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
        let mut compacted_slots = BTreeMap::new();
        compacted_slots.insert(layer, build_compacted_slot_map(experts as usize, &[1, 3]));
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
            whole: BTreeSet::new(),
            compacted_slots,
            part_meta,
            policy: super::LoadPolicy::DISCRETE,
        };
        let bytes_before = resident.bytes();
        assert!(resident.is_compacted(layer));
        assert!(resident.has_compacted_layers());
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
