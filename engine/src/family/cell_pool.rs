//! The cache cells every session of one executor shares.
//!
//! An executor that allocates a cache per session used to cut the card into equal sessions at
//! start. That design refused a prompt above one session's cells while the rest of the card sat
//! idle. A pool holds the cells the card carries once. Each session leases the cells its request
//! needs, up to a per-session ceiling. A request the pool cannot fund yet queues until a session
//! releases cells. This module is pure arithmetic: the executor owns the device planes and asks the
//! pool only how many cells it may allocate.

#![cfg_attr(
    not(feature = "native-cuda"),
    allow(dead_code, reason = "the CUDA-build executors lease from the pool")
)]

use crate::EngError;
use std::sync::{Arc, Mutex};

/// The step a session's cells are rounded up to.
pub(crate) const CELL_GRANULE: usize = 1024;

/// The positions a request without a completion limit may generate after its prompt, at least.
pub(crate) const OPEN_COMPLETION_CELLS: usize = 4096;

/// The cells a session holds before a request sizes it.
pub(crate) const INITIAL_CELLS: usize = CELL_GRANULE;

/// The room a request gets beyond its prompt at admission, for any generation limit it names. A
/// session holds the cells of its current tokens and grows as it decodes. Thus a request that may
/// generate 32K tokens does not reserve them up front.
pub(crate) fn admission_room(completion_limit: Option<u32>) -> u32 {
    let room = INITIAL_CELLS as u32;
    completion_limit.map_or(room, |limit| limit.min(room))
}

/// The new cell count for a session holding `current` cells that needs room for `needed` positions.
/// The target is half again what the session holds, so a long decode grows a few times and not at
/// every token. It is rounded to whole granules, never more than `ceiling` and never fewer than the
/// session needs.
pub(crate) fn grow_target(current: usize, needed: usize, ceiling: usize) -> usize {
    let wanted = needed.max(current.saturating_add(current / 2));
    wanted
        .div_ceil(CELL_GRANULE)
        .saturating_mul(CELL_GRANULE)
        .min(ceiling)
        .max(needed.min(ceiling))
}

/// Funds the growth of session `who`, which holds `held` cells, to room for `positions`. The
/// function leases the cells of [`grow_target`] from the pool. Without enough free cells for
/// that target, it leases only what the positions need. It returns the cells the lease now holds. A
/// pool that cannot fund even that refuses with a memory-plan error naming the session and the
/// shortfall. In that case, the lease stays as it was. A request for more than one session can hold
/// is refused with a context-limit error and leaves the lease as it was. This is the one rule of
/// every family that grows its sessions on the pool.
pub(crate) fn fund_growth(
    lease: &mut CellLease,
    who: impl std::fmt::Display,
    held: usize,
    positions: usize,
    ceiling: usize,
) -> Result<usize, EngError> {
    if positions > ceiling {
        return Err(EngError::ContextLimit(format!(
            "session {who}: {positions} positions exceed the {ceiling} cells of one session"
        )));
    }
    let target = grow_target(held, positions, ceiling);
    if lease.resize_for(target, ceiling).is_ok() {
        return Ok(target);
    }
    let least = grow_target(held, positions, positions);
    lease.resize_for(least, ceiling).map_err(|_| {
        EngError::MemoryPlan(format!(
            "session {who} needs {} more cells to hold {positions} positions and the pool has {} \
             of {} free; the request ends here and the others go on",
            least.saturating_sub(held),
            lease.pool.free(),
            lease.pool.total()
        ))
    })?;
    Ok(least)
}

/// Checks the card before session `who` re-lays its planes. The old planes stay until the copy
/// ends, so the new ones (`bytes_of(cells)`) must fit in the free bytes beside them. Without enough
/// space for those planes, the session retries once at exactly the cells its positions need. A
/// second shortfall refuses the session, names the bytes it needs and the card has, and returns its
/// lease to `held`. An unreadable card reports `free` as `None`, and the allocation decides then.
/// Returns the cells the lease now holds.
pub(crate) fn fit_planes(
    lease: &mut CellLease,
    who: impl std::fmt::Display,
    held: usize,
    cells: usize,
    positions: usize,
    free: Option<u64>,
    bytes_of: impl Fn(usize) -> u64,
) -> Result<usize, EngError> {
    let Some(free) = free else {
        return Ok(cells);
    };
    if free >= bytes_of(cells) {
        return Ok(cells);
    }
    if positions < cells && free >= bytes_of(positions) {
        lease.resize(positions);
        return Ok(positions);
    }
    lease.resize(held);
    Err(EngError::MemoryPlan(format!(
        "session {who} cannot grow from {held} to {cells} cells: the new planes need {} B beside \
         the old ones until the copy ends and the card has {free} B free; the request ends here \
         and the others go on",
        bytes_of(cells)
    )))
}

/// The cells of an even share of a pool of `pool` cells among `sessions`, whole granules.
pub(crate) fn even_share(pool: usize, sessions: usize) -> usize {
    (pool / sessions.max(1) / CELL_GRANULE * CELL_GRANULE).max(INITIAL_CELLS)
}

fn check_cells(cells: usize, ceiling: usize) -> Result<(), EngError> {
    if cells == 0 || cells > ceiling {
        return Err(EngError::BadRequest(format!(
            "a session holds 1 to {ceiling} cells, got {cells}"
        )));
    }
    Ok(())
}

/// The cells a request must be able to generate into, at least, before it is admitted.
const MIN_COMPLETION_CELLS: usize = 256;

#[derive(Clone, Copy, Debug)]
struct PoolState {
    total: usize,
    used: usize,
}

/// The cells of one executor, shared by its sessions.
pub(crate) struct CellPool {
    state: Mutex<PoolState>,
}

impl CellPool {
    pub(crate) fn new(total: usize) -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new(PoolState { total, used: 0 }),
        })
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, PoolState> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    pub(crate) fn total(&self) -> usize {
        self.lock().total
    }

    #[allow(dead_code, reason = "Stage 5 physical expert/KV arbitration")]
    pub(crate) fn used(&self) -> usize {
        self.lock().used
    }

    /// The cells no session holds.
    pub(crate) fn free(&self) -> usize {
        let s = self.lock();
        s.total.saturating_sub(s.used)
    }

    /// Expands pool capacity by `extra_cells` (e.g. after reclaiming cold-expert VRAM) and returns
    /// the new total capacity.
    #[allow(dead_code, reason = "Stage 5 physical expert/KV arbitration")]
    pub(crate) fn grow_total(&self, extra_cells: usize) -> usize {
        let mut s = self.lock();
        s.total = s.total.saturating_add(extra_cells);
        s.total
    }

    /// Contracts pool capacity by up to `reclaim_cells` without ever dropping below currently
    /// leased `used` cells (e.g. before restoring evicted experts to VRAM). Returns the actual
    /// number of cells reclaimed from the pool.
    #[allow(dead_code, reason = "Stage 5 physical expert/KV arbitration")]
    pub(crate) fn shrink_total(&self, reclaim_cells: usize) -> usize {
        let mut s = self.lock();
        let free = s.total.saturating_sub(s.used);
        let taken = reclaim_cells.min(free);
        s.total -= taken;
        taken
    }

    /// A lease of `cells` for a session of at most `ceiling`. A pool with fewer free cells returns
    /// a memory-plan error, so the request queues.
    pub(crate) fn lease_for(
        self: &Arc<Self>,
        cells: usize,
        ceiling: usize,
    ) -> Result<CellLease, EngError> {
        check_cells(cells, ceiling)?;
        self.lease(cells).ok_or_else(|| {
            EngError::MemoryPlan(format!(
                "the cache pool has {} cells free, {cells} are needed",
                self.free()
            ))
        })
    }

    /// Takes `cells` for a new session, or `None` for a pool with fewer free cells.
    pub(crate) fn lease(self: &Arc<Self>, cells: usize) -> Option<CellLease> {
        let mut s = self.lock();
        let next = s.used.checked_add(cells).filter(|&next| next <= s.total)?;
        s.used = next;
        Some(CellLease {
            pool: Arc::clone(self),
            cells,
        })
    }
}

/// One session's cells. Dropping the lease returns the cells to the pool.
pub(crate) struct CellLease {
    pool: Arc<CellPool>,
    cells: usize,
}

impl CellLease {
    pub(crate) fn cells(&self) -> usize {
        self.cells
    }

    /// The most this lease can be resized to: its own cells and every free one.
    pub(crate) fn reachable(&self) -> usize {
        self.cells + self.pool.free()
    }

    /// [`CellLease::resize`] for a session of at most `ceiling`. A pool that cannot fund the growth
    /// returns a memory-plan error and makes no change.
    pub(crate) fn resize_for(&mut self, cells: usize, ceiling: usize) -> Result<(), EngError> {
        check_cells(cells, ceiling)?;
        let more = cells.saturating_sub(self.cells);
        if self.resize(cells) {
            return Ok(());
        }
        Err(EngError::MemoryPlan(format!(
            "the cache pool has {} cells free, {more} more are needed",
            self.pool.free()
        )))
    }

    /// Changes the lease to `cells`. A pool that cannot fund the growth returns `false` and makes
    /// no change.
    pub(crate) fn resize(&mut self, cells: usize) -> bool {
        let mut s = self.pool.lock();
        if cells <= self.cells {
            s.used = s.used.saturating_sub(self.cells - cells);
            self.cells = cells;
            return true;
        }
        let growth = cells - self.cells;
        let Some(next) = s.used.checked_add(growth).filter(|&next| next <= s.total) else {
            return false;
        };
        s.used = next;
        self.cells = cells;
        true
    }
}

impl Drop for CellLease {
    fn drop(&mut self) {
        let mut s = self.pool.lock();
        s.used = s.used.saturating_sub(self.cells);
    }
}

/// What the request asks of a session.
#[derive(Clone, Copy, Debug)]
pub(crate) struct CellRequest {
    pub(crate) prompt: usize,
    /// The generation limit, or `None` for a request that names none.
    pub(crate) completion: Option<u32>,
}

/// What a session's cell count is sized against.
#[derive(Clone, Copy, Debug)]
pub(crate) struct CellRoom {
    /// The cells the session may reach: its own and every free one in the pool.
    pub(crate) reachable: usize,
    /// The most one session carries (the model's context).
    pub(crate) ceiling: usize,
    /// The even share of the pool: what a request that names no limit may use for its whole
    /// context while other sessions keep theirs.
    pub(crate) share: usize,
}

fn round_up(cells: usize) -> usize {
    cells.div_ceil(CELL_GRANULE).saturating_mul(CELL_GRANULE)
}

/// The cells one request's session holds. Returns `None` for a pool that cannot fund the prompt
/// and a minimal generation yet, so the request queues.
///
/// A request that names its generation limit takes the prompt and that limit. A request without a
/// limit takes the larger of the even share or the prompt plus [`OPEN_COMPLETION_CELLS`]. Thus a
/// prompt above an even share is never refused while the pool can hold it. The count is rounded up
/// to [`CELL_GRANULE`], capped by the ceiling, and cut to what the pool can reach.
pub(crate) fn session_cells(request: CellRequest, room: CellRoom) -> Option<usize> {
    let completion = request.completion.map(|limit| limit as usize);
    let wanted = match completion {
        Some(limit) => request.prompt.saturating_add(limit.max(1)),
        None => room
            .share
            .max(request.prompt.saturating_add(OPEN_COMPLETION_CELLS)),
    };
    let wanted = round_up(wanted).min(room.ceiling);
    if request.prompt >= room.ceiling {
        return None;
    }
    let least = request
        .prompt
        .saturating_add(
            completion
                .unwrap_or(MIN_COMPLETION_CELLS)
                .clamp(1, MIN_COMPLETION_CELLS),
        )
        .min(room.ceiling);
    if room.reachable < least {
        return None;
    }
    Some(wanted.min(room.reachable).max(least))
}

/// Minimum cells a session must lease before a request of `prompt` tokens and optional `completion`
/// limit can start at all. Returns `None` for `prompt >= ceiling`.
pub(crate) fn min_session_cells(
    prompt: usize,
    completion: Option<u32>,
    ceiling: usize,
) -> Option<usize> {
    if ceiling == 0 || prompt >= ceiling {
        return None;
    }
    let min_gen = completion
        .map(|limit| limit as usize)
        .unwrap_or(MIN_COMPLETION_CELLS)
        .clamp(1, MIN_COMPLETION_CELLS);
    Some(prompt.saturating_add(min_gen).min(ceiling))
}

/// Initial cell lease target requested by `PooledSessions::reset_for_request` for a prompt on an
/// unconstrained pool of `ceiling` cells.
pub(crate) fn target_session_cells(
    prompt: usize,
    completion: Option<u32>,
    ceiling: usize,
) -> usize {
    if ceiling == 0 {
        return 0;
    }
    session_cells(
        CellRequest {
            prompt,
            completion: Some(admission_room(completion)),
        },
        CellRoom {
            reachable: ceiling,
            ceiling,
            share: INITIAL_CELLS.min(ceiling),
        },
    )
    .unwrap_or(ceiling)
}

/// [`session_cells`] as a refusal: returns a memory-plan error for a pool that cannot fund the
/// request yet.
pub(crate) fn session_cells_or_queue(
    request: CellRequest,
    room: CellRoom,
) -> Result<usize, EngError> {
    session_cells(request, room).ok_or_else(|| {
        EngError::MemoryPlan(format!(
            "the cache pool holds {} cells for this session; a {} token prompt and its generation \
             need more",
            room.reachable, request.prompt
        ))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_session_grows_by_half_in_whole_granules_up_to_its_ceiling() {
        assert_eq!(grow_target(1024, 1025, 65_536), 2048);
        assert_eq!(grow_target(4096, 4097, 65_536), 6144);
        assert_eq!(grow_target(60_000, 60_001, 65_536), 65_536);
        // A need beyond half again is met, rounded up.
        assert_eq!(grow_target(1024, 5000, 65_536), 5120);
        // Never fewer than the need, never more than the ceiling.
        assert_eq!(grow_target(1024, 1025, 1025), 1025);
        assert_eq!(grow_target(1024, 1025, 1500), 1500);
        for current in [1024, 3072, 40_960] {
            let next = grow_target(current, current + 1, 262_144);
            assert!(next > current && next.is_multiple_of(CELL_GRANULE));
        }
    }

    const CEILING: usize = 65_536;

    fn room(reachable: usize, share: usize) -> CellRoom {
        CellRoom {
            reachable,
            ceiling: CEILING,
            share,
        }
    }

    #[test]
    fn the_pool_funds_leases_until_it_is_spent_and_takes_cells_back_on_drop() {
        let pool = CellPool::new(10_000);
        let mut first = pool.lease(6_000).expect("first");
        assert_eq!(pool.free(), 4_000);
        assert!(pool.lease(4_001).is_none());
        let second = pool.lease(4_000).expect("second");
        assert_eq!(pool.free(), 0);
        assert!(!first.resize(7_000), "no cell is free to grow into");
        assert_eq!(first.cells(), 6_000);
        drop(second);
        assert!(first.resize(9_000));
        assert_eq!(pool.free(), 1_000);
        assert!(first.resize(2_000));
        assert_eq!(pool.free(), 8_000);
        assert_eq!(first.reachable(), 10_000);
        drop(first);
        assert_eq!(pool.free(), 10_000);
    }

    #[test]
    fn pool_grows_and_shrinks_without_dropping_below_used_cells() {
        let pool = CellPool::new(4_096);
        let a = pool.lease(3_072).expect("lease a");
        assert_eq!(pool.total(), 4_096);
        assert_eq!(pool.used(), 3_072);
        assert_eq!(pool.free(), 1_024);

        // Grow total capacity after reclaiming cold-expert VRAM.
        assert_eq!(pool.grow_total(4_096), 8_192);
        assert_eq!(pool.free(), 5_120);
        let b = pool.lease(4_096).expect("lease b fits after grow");
        assert_eq!(pool.used(), 7_168);
        assert_eq!(pool.free(), 1_024);

        // Shrinking more than free clamps to free and never violates used <= total.
        assert_eq!(pool.shrink_total(4_096), 1_024);
        assert_eq!(pool.total(), 7_168);
        assert_eq!(pool.free(), 0);
        assert!(pool.lease(1).is_none());

        drop(b);
        assert_eq!(pool.shrink_total(4_096), 4_096);
        assert_eq!(pool.total(), 3_072);
        assert_eq!(pool.free(), 0);
        drop(a);
        assert_eq!(pool.free(), 3_072);
    }

    #[test]
    fn a_prompt_above_the_even_share_takes_what_it_needs_while_the_pool_holds_it() {
        // Eight even shares of 61,440 cells: a 64K prompt is above one share.
        let share = 61_440;
        let lone = session_cells(
            CellRequest {
                prompt: 63_000,
                completion: None,
            },
            room(8 * share, share),
        );
        assert_eq!(lone, Some(CEILING));
        // The same prompt while seven shares are held: the pool still holds it.
        let busy = session_cells(
            CellRequest {
                prompt: 63_000,
                completion: None,
            },
            room(share + 4_000, share),
        );
        assert_eq!(busy, Some(share + 4_000));
        // Not while the pool cannot hold the prompt and a minimal generation: it queues.
        let queued = session_cells(
            CellRequest {
                prompt: 63_000,
                completion: None,
            },
            room(63_100, share),
        );
        assert_eq!(queued, None);
    }

    #[test]
    fn short_requests_take_their_even_share_and_eight_of_them_fit_the_pool() {
        let share = 61_440;
        let pool = CellPool::new(8 * share);
        let leases: Vec<_> = (0..8)
            .map(|_| {
                let cells = session_cells(
                    CellRequest {
                        prompt: 40,
                        completion: None,
                    },
                    room(pool.free(), share),
                )
                .expect("cells");
                assert_eq!(cells, share);
                pool.lease(cells).expect("lease")
            })
            .collect();
        assert_eq!(pool.free(), 0);
        drop(leases);
    }

    #[test]
    fn a_request_with_a_limit_takes_the_prompt_and_the_limit() {
        let cells = session_cells(
            CellRequest {
                prompt: 40,
                completion: Some(200),
            },
            room(1 << 20, 61_440),
        );
        assert_eq!(cells, Some(1024));
        let cells = session_cells(
            CellRequest {
                prompt: 3_000,
                completion: Some(2_000),
            },
            room(1 << 20, 61_440),
        );
        assert_eq!(cells, Some(5_120));
    }

    #[test]
    fn the_ceiling_bounds_a_session_and_a_prompt_that_cannot_generate_queues_nowhere() {
        let cells = session_cells(
            CellRequest {
                prompt: 10,
                completion: Some(10_000_000),
            },
            room(1 << 30, 61_440),
        );
        assert_eq!(cells, Some(CEILING));
        // No cell is left to generate into: the request is not a queue candidate.
        let none = session_cells(
            CellRequest {
                prompt: CEILING,
                completion: None,
            },
            room(1 << 30, 61_440),
        );
        assert_eq!(none, None);
    }

    #[test]
    fn a_session_is_never_given_fewer_cells_than_its_prompt_and_a_minimal_generation() {
        for prompt in [1usize, 100, 1_023, 1_024, 30_000, 65_000] {
            for completion in [None, Some(0u32), Some(1), Some(5_000)] {
                for reachable in [prompt, prompt + 255, prompt + 256, 80_000, 1 << 20] {
                    let got =
                        session_cells(CellRequest { prompt, completion }, room(reachable, 8_192));
                    if let Some(cells) = got {
                        assert!(cells > prompt, "{prompt} {completion:?} {reachable}");
                        assert!(cells <= reachable.min(CEILING));
                    }
                }
            }
        }
    }
}
