//! The routed experts of a Flash-Next GGUF that do not all fit the card. This module keeps a cache
//! of the experts each layer picks most, in the file's own quantization, per stack.
//!
//! Every layer holds `slots` experts of its three stacks (gate, up, down) in device buffers. Those
//! buffers are native weights of `slots` experts each. The shared per-layer least-recently-used
//! policy (`expert_bank::policy::LayerLru`) decides which expert holds which slot. A pick
//! that holds a slot is a hit. A miss takes the least recent slot that no pick of the token
//! protects. For layers inside the host budget, the cache copies the missed experts' records from
//! pinned host memory into their slots. Otherwise it reads those records from the model file in
//! place into their slots. The block then runs on the slot stacks with the router's expert ids
//! replaced by slot ids.
//!
//! Counters track hits and misses per pick and the bytes that misses moved. They also track the
//! bytes of every picked expert (what the launches read). Thus a receipt shows how much of a
//! token's expert bytes the card already held.

use std::{fs::File, rc::Rc, sync::Arc, time::Instant};

use super::super::load::gguf::{
    GgufModel,
    placement::{CachePlan, LayerStacks},
};
use crate::{
    EngError,
    expert_tier::{LayerBlockTable, LayerOccupancySnapshot, sum_occupancy_snapshots},
    family::{
        expert_bank::{
            layer_stream::Home,
            pinned_region::{PinnedMissStager, load_pinned_or_file_prefix, open_local_shard},
            policy::LayerLru,
        },
        step::mailbox_decode::{MailboxDecode, MailboxTotals},
    },
    kernels::cuda::{
        CudaContext, DeviceEvent, DeviceStream, NativeWeight, PinnedBuf,
        resident::matvec_q::QuantType,
    },
    kernels::expert_cpu::{ExpertActivation, ExpertShape},
};

fn refuse(detail: impl AsRef<str>) -> EngError {
    EngError::MemoryPlan(format!("Flash-Next GGUF expert cache: {}", detail.as_ref()))
}

/// Host bytes one pinned fill reads at a time.
const FILL_CHUNK: usize = 64 << 20;

/// Where the records of one stack of one layer are held between tokens.
enum Source {
    /// In the pinned buffer `buf` of the cache's store, from byte 0.
    Pinned { buf: usize },
    /// In a model file, from `offset`, read in place on a miss.
    File { file: Arc<File>, offset: u64 },
}

struct CacheLayer {
    lru: LayerLru,
    table: LayerBlockTable,
    stacks: [NativeWeight; 3],
    sources: [Source; 3],
    record: [usize; 3],
}

/// What the cache has done over its life.
#[derive(Debug, Default, Clone, Copy)]
pub(in crate::family::qwen::flash_next) struct StreamTotals {
    /// Layer visits (one per layer per token).
    pub(in crate::family::qwen::flash_next) visits: u64,
    /// Picked experts (distinct per visit) that held a slot.
    pub(in crate::family::qwen::flash_next) hits: u64,
    /// Picked experts copied into a slot.
    pub(in crate::family::qwen::flash_next) misses: u64,
    /// Bytes copied to the card.
    pub(in crate::family::qwen::flash_next) moved: u64,
    /// Bytes of the picked experts: what the launches read.
    pub(in crate::family::qwen::flash_next) needed: u64,
    /// Seconds the host spent staging (the reads, the copies and their wait).
    pub(in crate::family::qwen::flash_next) host_seconds: f64,
}

/// The expert caches of every layer and the copy path that fills them.
pub(in crate::family::qwen::flash_next) struct ExpertCache {
    ctx: Rc<CudaContext>,
    copy: DeviceStream,
    copied: DeviceEvent,
    layers: Vec<CacheLayer>,
    store: Vec<PinnedBuf>,
    /// Reusable pageable staging and shared async pinned pipeline for file-backed misses.
    stager: PinnedMissStager,
    /// Opt-in zero-D2H / zero-sync CPU Mailbox decode (`FIFI_MOE_EVICT_MAILBOX=1`).
    pub(super) mailbox: Option<MailboxDecode>,
    slots: usize,
    totals: StreamTotals,
    /// Why a pass failed after it queued a copy: the slots hold bytes the row does not describe.
    poisoned: Option<String>,
}

fn should_pin_layer(home: Home, mailbox_active: bool) -> bool {
    !mailbox_active && matches!(home, Home::Pinned)
}

impl ExpertCache {
    /// The cache of `plan.slots` experts per layer. With `FIFI_MOE_EVICT_MAILBOX=1` opening
    /// the shared read-only shard-mapped [`MailboxDecode`] server first, `Home::Pinned` layers
    /// skip redundant host pinning and startup reads. Those layers keep `Source::File` handles
    /// for fallback.
    pub(in crate::family::qwen::flash_next) fn new(
        model: &GgufModel,
        stacks: &[LayerStacks],
        plan: &CachePlan,
        ctx: &Rc<CudaContext>,
    ) -> Result<Self, EngError> {
        let experts = model.config().experts();
        let slots = plan.slots;
        let weights = &*model.weights;
        let mailbox = match (stacks.first(), weights.paths().first()) {
            (Some(first), Some(path)) => MailboxDecode::try_open_from_env(
                ctx,
                weights,
                path,
                &(0..stacks.len()).collect::<Vec<_>>(),
                experts,
                slots,
                plan.top_k,
                ExpertShape {
                    hidden: first.stacks[0].k,
                    inter: first.stacks[2].k,
                },
                ExpertActivation::Swiglu,
                "flash-next gguf",
            )?,
            _ => None,
        };
        let mut files: Vec<Option<Arc<File>>> = vec![None; weights.paths().len()];
        let mut store: Vec<PinnedBuf> = Vec::new();
        let index = model.expert_index()?;
        let copy = ctx.stream()?;
        let mut layers = Vec::with_capacity(stacks.len());
        for (layer, facts) in stacks.iter().enumerate() {
            let slices = index
                .slices(layer, 0)
                .map_err(|error| refuse(format!("layer {layer}: {error:?}")))?;
            let [gate, up, down] = slices
                .three()
                .map_err(|error| refuse(format!("layer {layer}: {error:?}")))?;
            let mut record = [0usize; 3];
            let mut sources: Vec<Source> = Vec::with_capacity(3);
            let mut bufs: Vec<NativeWeight> = Vec::with_capacity(3);
            for (part, (stack, slice)) in facts.stacks.iter().zip([gate, up, down]).enumerate() {
                let quant = QuantType::from_gguf(stack.ty).ok_or_else(|| {
                    refuse(format!(
                        "{} is {}, with no kernel",
                        stack.name,
                        stack.ty.name()
                    ))
                })?;
                let bytes = usize::try_from(stack.bytes)
                    .map_err(|_| refuse(format!("{} overflows usize", stack.name)))?;
                if bytes % experts != 0 || stack.rows % experts != 0 {
                    return Err(refuse(format!(
                        "{} holds {bytes} bytes in {} rows, not whole records of {experts} experts",
                        stack.name, stack.rows
                    )));
                }
                let each = bytes / experts;
                record[part] = each;
                let is_pin = should_pin_layer(plan.homes[layer], mailbox.is_some());
                let (pin, buffer) = load_pinned_or_file_prefix(
                    ctx,
                    &copy,
                    is_pin,
                    bytes,
                    FILL_CHUNK,
                    each * slots,
                    "Flash-Next pinned",
                    |o, d| weights.read_range(&stack.name, o, d),
                )?;
                let source = if let Some(p) = pin {
                    store.push(p);
                    Source::Pinned {
                        buf: store.len() - 1,
                    }
                } else {
                    Source::File {
                        file: open_local_shard(
                            "Flash-Next GGUF expert cache",
                            weights.paths(),
                            stack.shard,
                            &mut files,
                        )?,
                        offset: slice.file_range.start,
                    }
                };
                bufs.push(NativeWeight::from_buffer(
                    buffer,
                    quant,
                    stack.k,
                    stack.rows / experts * slots,
                    Some(slots),
                )?);
                sources.push(source);
            }
            let stacks3: [NativeWeight; 3] = bufs
                .try_into()
                .map_err(|_| refuse(format!("layer {layer} lost a stack")))?;
            let sources3: [Source; 3] = sources
                .try_into()
                .map_err(|_| refuse(format!("layer {layer} lost a source")))?;
            let block_bytes = record.iter().sum::<usize>() as u64;
            let table = LayerBlockTable::new_identity_gpu(
                layer as u32,
                experts,
                slots,
                block_bytes,
                FILL_CHUNK as u64,
            )?;
            layers.push(CacheLayer {
                lru: LayerLru::from_identity(experts, slots),
                table,
                stacks: stacks3,
                sources: sources3,
                record,
            });
        }
        Ok(Self {
            ctx: Rc::clone(ctx),
            copy,
            copied: ctx.host_sync_event()?,
            layers,
            store,
            stager: PinnedMissStager::empty(),
            mailbox,
            slots,
            totals: StreamTotals::default(),
            poisoned: None,
        })
    }

    /// Experts held per layer.
    pub(in crate::family::qwen::flash_next) fn slots(&self) -> usize {
        self.slots
    }

    /// Stack `stack` (0 gate, 1 up, 2 down) of `layer`: `slots` experts.
    pub(in crate::family::qwen::flash_next) fn stack(
        &self,
        layer: usize,
        stack: usize,
    ) -> Result<&NativeWeight, EngError> {
        self.layers
            .get(layer)
            .map(|layer| &layer.stacks[stack])
            .ok_or_else(|| refuse(format!("layer {layer} does not exist")))
    }

    /// Queues asynchronous router-pick D2H on `self.copy` ordered after `compute`'s router
    /// launch. This allows `compute` to execute independent shared-expert work while picks arrive
    /// on the host.
    pub(in crate::family::qwen::flash_next) fn begin_picks(
        &mut self,
        compute: &DeviceStream,
        ids: crate::kernels::cuda::DeviceRange<'_>,
    ) -> Result<(), EngError> {
        if let Some(why) = &self.poisoned {
            return Err(refuse(format!(
                "earlier pass failed ({why}); cache is poisoned"
            )));
        }
        self.stager
            .begin_picks_readback(&self.ctx, compute, &self.copy, ids)
    }

    /// Finishes overlapped pick readback, plans LRU moves, copies missed experts + remapped slot
    /// IDs on `self.copy`, and orders `compute` after `self.copied` with a GPU-only event wait.
    pub(in crate::family::qwen::flash_next) fn stage_and_upload_slots(
        &mut self,
        compute: &DeviceStream,
        ids: crate::kernels::cuda::DeviceRange<'_>,
        layer: usize,
        experts: usize,
    ) -> Result<(), EngError> {
        let started = Instant::now();
        if let Some(why) = &self.poisoned {
            return Err(refuse(format!(
                "layer {layer}: a pass failed earlier ({why}); the cache is poisoned"
            )));
        }
        let picks = match self.stager.finish_picks_readback(&mut self.store, experts) {
            Ok(p) => p,
            Err(err) => {
                self.stager.drain_on_error(&self.copy, &mut self.store);
                self.poisoned = Some(format!("{err:?}"));
                return Err(err);
            }
        };
        let cache = self
            .layers
            .get_mut(layer)
            .ok_or_else(|| refuse(format!("layer {layer} does not exist")))?;
        let (order, plan, next) = cache.lru.plan_pass(&picks.distinct).map_err(refuse)?;
        let record_bytes: usize = cache.record.iter().sum();
        let move_iter = plan.moves.iter().map(|m| {
            (
                usize::from(m.slot),
                u32::from(m.outgoing),
                u32::from(m.incoming),
            )
        });
        let next_table = cache.table.clone_with_slot_moves(
            move_iter,
            record_bytes as u64,
            0,
            self.totals.visits + 1,
        )?;
        let active_table = next_table.as_ref().unwrap_or(&cache.table);
        let distinct_slots: Vec<i32> = picks
            .distinct
            .iter()
            .map(|&pick| {
                active_table
                    .slot_of(pick)
                    .map(|slot| slot as i32)
                    .ok_or_else(|| refuse(format!("expert {pick} holds no slot after its pass")))
            })
            .collect::<Result<_, _>>()?;
        self.stager.reset();
        let mut file_jobs = Vec::new();
        let mut pinned_pairs: [Vec<(usize, usize)>; 3] = Default::default();
        for m in &plan.moves {
            let (slot, incoming) = (usize::from(m.slot), usize::from(m.incoming));
            for (part, pairs) in pinned_pairs.iter_mut().enumerate() {
                match &cache.sources[part] {
                    Source::Pinned { .. } => pairs.push((incoming, slot)),
                    Source::File { file, offset } => {
                        let each = cache.record[part];
                        let off = *offset + (incoming * each) as u64;
                        let r = self.stager.stage_file_at(file, off, each, incoming)?;
                        file_jobs.push((part, slot, r));
                    }
                }
            }
        }
        let dsts = std::array::from_fn(|p| cache.stacks[p].buffer());
        let pinned_src = std::array::from_fn(|p| match cache.sources[p] {
            Source::Pinned { buf } => Some(buf),
            Source::File { .. } => None,
        });
        let copied = self.stager.run_three_stack_pass_overlapped(
            &self.ctx,
            compute,
            &self.copy,
            &self.copied,
            &mut self.store,
            dsts,
            pinned_src,
            &pinned_pairs,
            cache.record,
            FILL_CHUNK as u64,
            file_jobs,
            ids,
            &picks,
            &distinct_slots,
        );
        if let Err(error) = copied {
            cache
                .table
                .poison_slots(plan.moves.iter().map(|m| usize::from(m.slot)));
            self.poisoned = Some(format!("{error:?}"));
            self.sync_ledger();
            return Err(error);
        }
        if let Some(tbl) = next_table {
            cache.table = tbl;
        }
        cache.lru = next;
        if !plan.moves.is_empty() {
            self.sync_ledger();
        }
        self.totals.visits += 1;
        self.totals.hits += plan.hits as u64;
        self.totals.misses += plan.moves.len() as u64;
        self.totals.moved += (plan.moves.len() * record_bytes) as u64;
        self.totals.needed += (order.len() * record_bytes) as u64;
        self.totals.host_seconds += started.elapsed().as_secs_f64();
        Ok(())
    }

    pub(super) fn mailbox_totals(&self) -> Option<MailboxTotals> {
        self.mailbox.as_ref().map(MailboxDecode::totals)
    }

    pub(in crate::family::qwen::flash_next) fn totals(&self) -> StreamTotals {
        self.totals
    }
    pub(in crate::family::qwen::flash_next) fn occupancy_summary(&self) -> LayerOccupancySnapshot {
        sum_occupancy_snapshots(self.layers.iter().map(|c| &c.table))
    }
    fn sync_ledger(&self) {
        self.stager
            .sync_ledger(self.occupancy_summary(), &self.store, false);
    }
    pub(in crate::family::qwen::flash_next) fn adopt_receipt(
        cache: Option<&mut Self>,
        ctx: &CudaContext,
        receipt: Option<&crate::family::mem::fill::TierReceipt>,
    ) -> Result<Arc<crate::family::mem::ResourceLedger>, EngError> {
        let arg = cache.map(|c| {
            let occ = c.occupancy_summary();
            (&mut c.stager, occ, c.store.as_slice())
        });
        PinnedMissStager::adopt_cuda_receipt(arg, ctx, receipt)
    }
}

impl Drop for ExpertCache {
    fn drop(&mut self) {
        // A failed or overlapped pass can leave copies in flight on `copy`: drain before dropping.
        self.stager.drain_on_error(&self.copy, &mut self.store);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A refused pass leaves the live row as it was; a planned pass moves the picks on the copy
    /// only, so a copy that fails before the commit cannot publish a hit the slots do not hold.
    #[test]
    fn a_pass_is_planned_on_a_copy_of_the_row() {
        let lru = LayerLru::from_identity(4, 2);
        let before = lru.state();
        let refused = lru.plan_pass(&[0, 1, 2]);
        assert!(
            refused.is_err(),
            "two slots cannot take three demanded picks"
        );
        assert_eq!(lru.state(), before);
        let (_, plan, next) = lru.plan_pass(&[2, 0]).expect("two picks fit");
        assert_eq!((plan.hits, plan.moves.len()), (1, 1));
        assert!(next.slot_of(2).is_some());
        assert_eq!(lru.slot_of(2), None, "the live row waits for the copies");
        assert_eq!(lru.state(), before);
    }

    #[test]
    fn mailbox_skips_redundant_home_pinned_allocation() {
        assert!(should_pin_layer(Home::Pinned, false));
        assert!(!should_pin_layer(Home::Pinned, true));
        assert!(!should_pin_layer(Home::Disk, false));
        assert!(!should_pin_layer(Home::Disk, true));
    }
}
