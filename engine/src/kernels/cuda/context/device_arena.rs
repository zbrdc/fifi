//! A generic device arena that hands out only checked views, and the hold that
//! keeps an arena from being replaced.
//!
//! A [`DeviceArena`] is ONE device allocation, planned once from a list of
//! [`ArenaTensor`]s by [`plan_arena`]. Invariants:
//!
//! - It never grows. A call that needs more builds a new arena (and, for a captured graph, new
//!   graphs). Nothing here moves or resizes an allocation.
//! - Every view is a checked [`DeviceRange`] inside the allocation. For [`DeviceArena::view`], it
//!   is a multiple of `ARENA_ALIGN` bytes from the arena start. With the 256-byte aligned
//!   allocation base, that offset rule aligns each view for every kernel. [`DeviceArena::tensor`]
//!   returns the planned range of one tensor.
//! - An [`ArenaHold`] is a runtime token, not a borrow. The holder (a graph that lives as long
//!   as the resident step) cannot keep a Rust borrow of the owner behind a `RefCell`. While a hold
//!   lives, `reserve_workspace` refuses to replace the allocation (see `workspace`). The counter is
//!   `Rc` based, so holds are `!Send` like the context.
//! - Dropping the arena drops its `DeviceBuffer`, which follows the terminal-release rule: after a
//!   terminal failure nothing is freed. The arena has no `Drop` of its own and does not look at the
//!   hold count. The holder keeps the arena alive by borrowing it. Thus the step cannot drop an
//!   arena that a graph still uses. The counter protects the one path that replaces an allocation
//!   behind a borrow.
#![cfg_attr(
    not(test),
    expect(dead_code, reason = "staged for the resident decode step")
)]

use std::{cell::Cell, rc::Rc};

use super::{ArenaBacking, CudaContext, DeviceBuffer, DeviceRange, DeviceStream};
use crate::EngError;
use crate::family::mem::resource_ledger::{
    ResourceCategory, ResourceLedger, VmmAdmission, worker_set::WorkerBacking,
};
use crate::kernels::cuda::arena::{ARENA_ALIGN, ArenaPlan, ArenaTensor, plan_arena};

/// Counts the live holds of one arena or workspace.
#[derive(Default)]
pub(super) struct HoldCount(Rc<Cell<usize>>);

impl HoldCount {
    /// Takes one hold. It counts until the returned token is dropped.
    pub(super) fn take(&self) -> ArenaHold {
        self.0.set(self.0.get().saturating_add(1));
        ArenaHold {
            count: Rc::clone(&self.0),
        }
    }

    pub(super) fn active(&self) -> usize {
        self.0.get()
    }
}

/// While a hold lives, the arena it came from is not replaced, grown or freed by
/// the context ("retire, never free"). It is not `Clone`: every hold is taken
/// from the owner and counted.
pub(crate) struct ArenaHold {
    count: Rc<Cell<usize>>,
}

impl Drop for ArenaHold {
    fn drop(&mut self) {
        self.count.set(self.count.get().saturating_sub(1));
    }
}

pub(crate) struct DeviceArena {
    buffer: DeviceBuffer,
    plan: ArenaPlan,
    tensors: Vec<ArenaTensor>,
    holds: HoldCount,
    _funding: Option<WorkerBacking>,
}

/// Keep the status word and arena under one reservation until both retire.
pub(crate) struct CardShard {
    ring_word: DeviceBuffer,
    arena: DeviceArena,
}

impl CardShard {
    pub(crate) fn backing_bytes(arena: &ArenaPlan) -> Result<u64, EngError> {
        if arena.total == 0 {
            return Err(EngError::BadRequest("empty shard arena".into()));
        }
        arena
            .total
            .checked_add(std::mem::size_of::<u32>())
            .map(|bytes| bytes as u64)
            .ok_or_else(|| EngError::MemoryPlan("shard bytes overflow".into()))
    }

    pub(crate) fn group(
        contexts: &[CudaContext],
        streams: &[DeviceStream],
        tensors: Vec<Vec<ArenaTensor>>,
    ) -> Result<Vec<Self>, EngError> {
        if contexts.is_empty()
            || streams.len() != contexts.len()
            || tensors.len() != contexts.len()
            || tensors.iter().any(Vec::is_empty)
        {
            return Err(EngError::BadRequest("incomplete shard plans".into()));
        }
        let pending = contexts
            .iter()
            .zip(streams)
            .zip(tensors)
            .enumerate()
            .map(|(i, ((ctx, stream), tensors))| {
                ctx.check_launch_stream(stream)?;
                let plan = plan_arena(&tensors)?;
                let total = Self::backing_bytes(&plan)?;
                let funding = if let Some((ledger, _)) =
                    ResourceLedger::cuda_staging_member(ctx, i, contexts.len())?
                {
                    ctx.ensure_uncaptured("shard construction")?;
                    ctx.require_uncached_backing()?;
                    Some(WorkerBacking::device(
                        &ledger,
                        ResourceCategory::ExecutionWorkspace,
                        total,
                    )?)
                } else {
                    None
                };
                Ok((ctx, stream, tensors, plan, funding))
            })
            .collect::<Result<Vec<_>, EngError>>()?;
        pending
            .into_iter()
            .map(|(ctx, stream, tensors, plan, mut funding)| {
                let buffer = ctx.alloc(plan.total)?;
                let ring_word = ctx.allocate(4)?;
                ring_word.write_at(stream, 0, &0u32.to_le_bytes())?;
                if let Some(charge) = &mut funding {
                    stream.synchronize()?;
                    charge.commit(
                        (buffer.physical_device_bytes() + ring_word.physical_device_bytes()) as u64,
                    )?;
                }
                Ok(Self {
                    ring_word,
                    arena: DeviceArena {
                        buffer,
                        plan,
                        tensors,
                        holds: HoldCount::default(),
                        _funding: funding,
                    },
                })
            })
            .collect()
    }

    /// The card's arena (the card block driver resolves its op slots
    /// against it through `MixerViews::for_card`).
    pub(crate) fn arena(&self) -> &DeviceArena {
        &self.arena
    }

    /// Arena tensor `index` of this card's plan: the same slot, at the
    /// plan's own offset and byte count.
    pub(crate) fn tensor(&self, index: usize) -> Result<DeviceRange<'_>, EngError> {
        self.arena.tensor(index)
    }

    /// The card's ring status word as the range the ring operations take.
    pub(crate) fn ring_status(&self) -> Result<DeviceRange<'_>, EngError> {
        self.ring_word.range(0, 4)
    }

    /// The status word's buffer, for the read-back that folds it.
    pub(crate) fn ring_word(&self) -> &DeviceBuffer {
        &self.ring_word
    }
}

impl ArenaBacking {
    /// On a failed commit, the new buffer must drop before the pending credit.
    pub(crate) fn materialize(
        mut credit: Option<WorkerBacking>,
        allocate: impl FnOnce() -> Result<DeviceBuffer, EngError>,
    ) -> Result<Self, EngError> {
        let buffer = allocate()?;
        if let Some(charge) = &mut credit {
            charge.commit(buffer.physical_device_bytes() as u64)?;
        }
        Ok(Self {
            buffer,
            _credit: credit,
        })
    }
}

impl CudaContext {
    pub(crate) fn bind_step_backing(&self, charge: &WorkerBacking) {
        if let Some(bound) = charge.step_admission() {
            self.backing_ledger
                .replace(std::sync::Arc::downgrade(&bound.ledger));
        }
    }

    pub(crate) fn backing_ledger(
        &self,
    ) -> Result<Option<std::sync::Arc<ResourceLedger>>, EngError> {
        let ledger = self.backing_ledger.borrow().upgrade();
        if let Some(ledger) = &ledger {
            ledger.check_stepper_worker_grant(&self.physical_device_key())?;
        }
        Ok(ledger)
    }

    pub(super) fn workspace_credit(&self, bytes: usize) -> Result<Option<WorkerBacking>, EngError> {
        let worker = ResourceLedger::cuda_worker_set_arc(std::slice::from_ref(self))?;
        self.fixed_credit(
            ResourceCategory::ExecutionWorkspace,
            bytes,
            worker.as_ref(),
            true,
        )
    }

    /// Credit for backing allocated directly with `DeviceBuffer::allocate`. That buffer returns
    /// to the driver on drop, even with an allocation cache attached to this context.
    pub(super) fn workspace_credit_uncached(
        &self,
        bytes: usize,
    ) -> Result<Option<WorkerBacking>, EngError> {
        let worker = ResourceLedger::cuda_worker_set_arc(std::slice::from_ref(self))?;
        self.fixed_credit(
            ResourceCategory::ExecutionWorkspace,
            bytes,
            worker.as_ref(),
            false,
        )
    }

    pub(super) fn fixed_credit(
        &self,
        category: ResourceCategory,
        bytes: usize,
        worker: Option<&std::sync::Arc<ResourceLedger>>,
        require_uncached: bool,
    ) -> Result<Option<WorkerBacking>, EngError> {
        self.ensure_uncaptured("fixed backing allocation")?;
        if let Some(ledger) = worker {
            if require_uncached {
                self.require_uncached_backing()?;
            }
            return WorkerBacking::device(ledger, category, bytes as u64).map(Some);
        }
        let Some(ledger) = self.backing_ledger()? else {
            return Ok(None);
        };
        if require_uncached {
            self.require_uncached_backing()?;
        }
        let admission = VmmAdmission {
            ledger,
            snapshot_covers_experts: false,
        };
        WorkerBacking::step(&admission, category, bytes as u64).map(Some)
    }

    pub(super) fn projection_scratch(&self, bytes: usize) -> Result<ArenaBacking, EngError> {
        ArenaBacking::materialize(self.workspace_credit_uncached(bytes)?, || {
            DeviceBuffer::allocate(&self.lease, bytes)
        })
    }

    /// Plans `tensors` with [`plan_arena`] and allocates the arena that holds them.
    ///
    /// Returns `BadRequest` for no tensors, a tensor of 0 bytes, or a tensor that ends before it
    /// starts. Returns `MemoryPlan` for planned bytes that overflow or exceed what the device can
    /// hold. Nothing is kept on error.
    pub(crate) fn arena(&self, tensors: &[ArenaTensor]) -> Result<DeviceArena, EngError> {
        self.ensure_usable()?;
        if tensors.is_empty() {
            return Err(EngError::BadRequest("cuda arena of no tensors".to_owned()));
        }
        let plan = plan_arena(tensors)?;
        let credit = self.workspace_credit_uncached(plan.total)?;
        let charged = credit.is_some();
        let backing = ArenaBacking::materialize(credit, || {
            if charged {
                DeviceBuffer::allocate(&self.lease, plan.total)
            } else {
                self.alloc(plan.total)
            }
        })?;
        Ok(DeviceArena {
            buffer: backing.buffer,
            plan,
            tensors: tensors.to_vec(),
            holds: HoldCount::default(),
            _funding: backing._credit,
        })
    }
}

impl DeviceArena {
    pub(crate) fn bytes(&self) -> usize {
        self.buffer.bytes()
    }

    /// Tensors the arena was planned for.
    pub(crate) fn len(&self) -> usize {
        self.tensors.len()
    }

    /// The planned range of tensor `index`, in the order given to [`CudaContext::arena`].
    ///
    /// Returns `BadRequest` for an index past the last tensor.
    pub(crate) fn tensor(&self, index: usize) -> Result<DeviceRange<'_>, EngError> {
        let (Some(&offset), Some(tensor)) = (self.plan.offsets.get(index), self.tensors.get(index))
        else {
            return Err(EngError::BadRequest(format!(
                "the CUDA arena has {} tensors, not a tensor {index}",
                self.len()
            )));
        };
        self.buffer.range(offset, tensor.bytes)
    }

    /// The `bytes` bytes of the arena from `offset` on.
    ///
    /// Returns `BadRequest` for an `offset` that is not a multiple of `ARENA_ALIGN`. It also
    /// returns that error for `bytes` equal to 0, or for a range that ends outside the arena. An
    /// offset sum that overflows is outside.
    pub(crate) fn view(&self, offset: usize, bytes: usize) -> Result<DeviceRange<'_>, EngError> {
        if !offset.is_multiple_of(ARENA_ALIGN) {
            return Err(EngError::BadRequest(format!(
                "the CUDA arena view starts at offset {offset}, which is not a multiple of {ARENA_ALIGN}"
            )));
        }
        let inside = offset
            .checked_add(bytes)
            .is_some_and(|end| end <= self.plan.total);
        if bytes == 0 || !inside {
            return Err(EngError::BadRequest(format!(
                "the CUDA arena view of {bytes} bytes at offset {offset} does not fit an arena of {} bytes",
                self.plan.total
            )));
        }
        self.buffer.range(offset, bytes)
    }

    pub(crate) fn hold(&self) -> ArenaHold {
        self.holds.take()
    }

    pub(crate) fn holds(&self) -> usize {
        self.holds.active()
    }

    /// The allocation, for `read_at` and `write_at`.
    pub(crate) fn buffer(&self) -> &DeviceBuffer {
        &self.buffer
    }
}

#[cfg(test)]
mod tests;
