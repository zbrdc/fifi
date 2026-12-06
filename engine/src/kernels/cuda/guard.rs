//! Process-wide serialization and adapter leases of the CUDA backend.
//!
//! The CUDA backend follows the dispatch and lease rules of the other native
//! backends: one dispatch guard serializes every native call across threads,
//! and the process admits at most two adapter leases at once. Device buffers
//! share their adapter's lease, so a slot stays held until the last buffer is
//! freed.
//!
//! The failure flag is passed in, not global here, so the tests can use their
//! own flag and counter while other tests run native calls in parallel.

use std::{
    cell::Cell,
    rc::Rc,
    sync::{
        Mutex, MutexGuard,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
};

use crate::EngError;

pub(super) const MAX_LEASES: usize = 2;

static DISPATCH: Mutex<()> = Mutex::new(());

thread_local! {
    static DISPATCH_HELD: Cell<bool> = const { Cell::new(false) };
}

/// Serializes native work across threads.
///
/// The guard nests on one thread. An inner guard holds no lock and still runs
/// its cleanup. Mutex poison and unwinding latch `failed` before any further
/// native call, because the interrupted call's device state is unknown.
pub(super) struct DispatchGuard<'a> {
    lock: Option<MutexGuard<'static, ()>>,
    failed: &'a AtomicBool,
}

impl<'a> DispatchGuard<'a> {
    pub(super) fn enter(failed: &'a AtomicBool) -> Self {
        let lock = if DISPATCH_HELD.with(Cell::get) {
            None
        } else {
            let lock = DISPATCH.lock().unwrap_or_else(|poisoned| {
                failed.store(true, Ordering::Release);
                poisoned.into_inner()
            });
            DISPATCH_HELD.with(|held| held.set(true));
            Some(lock)
        };
        if std::thread::panicking() {
            failed.store(true, Ordering::Release);
        }
        Self { lock, failed }
    }

    #[cfg(test)]
    fn holds_lock(&self) -> bool {
        self.lock.is_some()
    }
}

impl Drop for DispatchGuard<'_> {
    fn drop(&mut self) {
        if self.lock.is_some() {
            if std::thread::panicking() {
                self.failed.store(true, Ordering::Release);
            }
            DISPATCH_HELD.with(|held| held.set(false));
        }
    }
}

/// One admitted adapter slot, shared by the adapter and its device buffers.
struct PendingSlotRollback<'a> {
    slots: &'a AtomicUsize,
    armed: bool,
}

impl Drop for PendingSlotRollback<'_> {
    fn drop(&mut self) {
        if self.armed {
            self.slots.fetch_sub(1, Ordering::Release);
        }
    }
}

pub(super) struct Lease {
    slots: &'static AtomicUsize,
    failed: &'static AtomicBool,
    /// The CUDA device ordinal every owner of this lease lives on. Fixed at
    /// acquisition: an owner never migrates, and every native entry for an
    /// owner of this lease selects this device first (`context::enter_on`).
    device: std::ffi::c_int,
    /// Streams the adapter has created. One stream means all device work is ordered by it.
    streams: Cell<usize>,
    /// Lifetime host-staging reservation charged to `HostLedger` for this lease's transient
    /// host copy envelope (`CHUNK_LIMIT`), including the first two leases.
    host_reservation: Option<crate::family::mem::HostReservation>,
}

impl Lease {
    /// Test helper: admits one adapter on device 0 against the default base cap (`2`).
    #[cfg(test)]
    pub(super) fn acquire(
        slots: &'static AtomicUsize,
        failed: &'static AtomicBool,
    ) -> Result<Rc<Self>, EngError> {
        Self::acquire_on(slots, failed, 0)
    }

    /// Test helper: admits one adapter on `device` against the default base cap (`2`).
    #[cfg(test)]
    pub(super) fn acquire_on(
        slots: &'static AtomicUsize,
        failed: &'static AtomicBool,
        device: std::ffi::c_int,
    ) -> Result<Rc<Self>, EngError> {
        Self::acquire_budgeted_on(slots, failed, device, MAX_LEASES, |_| Ok(None))
    }

    /// Atomically admits one more adapter on `device` against `slots` up to `max_slots`
    /// while acquiring its host resource commitment (`reserve_host(next)`) for EVERY lease,
    /// rolling back `slots` cleanly if reservation or subsequent initialization fails.
    pub(super) fn acquire_budgeted_on(
        slots: &'static AtomicUsize,
        failed: &'static AtomicBool,
        device: std::ffi::c_int,
        max_slots: usize,
        reserve_host: impl FnOnce(
            usize,
        )
            -> Result<Option<crate::family::mem::HostReservation>, EngError>,
    ) -> Result<Rc<Self>, EngError> {
        let _dispatch = DispatchGuard::enter(failed);
        super::ensure_usable(failed)?;
        let cap = max_slots.max(MAX_LEASES);
        let prev = slots
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |count| {
                count.checked_add(1).filter(|&next| next <= cap)
            })
            .map_err(|_| EngError::Backend {
                operation: super::INITIALIZE_OPERATION,
                message: if cap == MAX_LEASES {
                    "this process already holds two CUDA adapter leases".into()
                } else {
                    format!("this process already holds {cap} CUDA adapter leases")
                },
            })?;
        let next = prev + 1;
        let mut rollback = PendingSlotRollback { slots, armed: true };
        let host_reservation = reserve_host(next)?;
        rollback.armed = false;
        Ok(Rc::new(Self {
            slots,
            failed,
            device,
            streams: Cell::new(0),
            host_reservation,
        }))
    }

    /// The device ordinal this lease and all its owners live on.
    pub(super) fn device(&self) -> std::ffi::c_int {
        self.device
    }

    pub(super) fn note_stream(&self) {
        self.streams.set(self.streams.get().saturating_add(1));
    }

    pub(super) fn streams(&self) -> usize {
        self.streams.get()
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        let _dispatch = DispatchGuard::enter(self.failed);
        // Release the unsettled transient host staging reservation on destruction even if the
        // backend latched terminal (no future copy can allocate against this lease), while
        // keeping `slots` reserved when `TERMINAL` so leaked device memory stays accounted for.
        drop(self.host_reservation.take());
        if !self.failed.load(Ordering::Acquire) {
            self.slots.fetch_sub(1, Ordering::Release);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dispatch_guards_nest_on_one_thread() {
        static FAILED: AtomicBool = AtomicBool::new(false);
        let outer = DispatchGuard::enter(&FAILED);
        let inner = DispatchGuard::enter(&FAILED);
        assert!(outer.holds_lock());
        assert!(!inner.holds_lock());
        drop(inner);
        assert!(DISPATCH_HELD.with(Cell::get));
        drop(outer);
        assert!(!DISPATCH_HELD.with(Cell::get));
        assert!(!FAILED.load(Ordering::Acquire));
    }

    #[test]
    fn a_lease_acquired_inside_a_dispatch_guard_does_not_deadlock() {
        static SLOTS: AtomicUsize = AtomicUsize::new(0);
        static FAILED: AtomicBool = AtomicBool::new(false);
        let _outer = DispatchGuard::enter(&FAILED);
        let lease = Lease::acquire(&SLOTS, &FAILED).expect("first lease");
        drop(lease);
        assert_eq!(SLOTS.load(Ordering::Acquire), 0);
    }

    #[test]
    fn a_third_lease_is_rejected_until_one_is_released() {
        static SLOTS: AtomicUsize = AtomicUsize::new(0);
        static FAILED: AtomicBool = AtomicBool::new(false);
        let first = Lease::acquire(&SLOTS, &FAILED).expect("first lease");
        let _second = Lease::acquire(&SLOTS, &FAILED).expect("second lease");
        let error = Lease::acquire(&SLOTS, &FAILED)
            .err()
            .expect("third lease must fail");
        assert_eq!(
            error,
            EngError::Backend {
                operation: "cuda initialize",
                message: "this process already holds two CUDA adapter leases".into(),
            }
        );
        let shared = Rc::clone(&first);
        drop(first);
        assert!(
            Lease::acquire(&SLOTS, &FAILED).is_err(),
            "a shared lease keeps its slot"
        );
        drop(shared);
        let _replacement = Lease::acquire(&SLOTS, &FAILED).expect("released slot");
    }

    #[test]
    fn a_terminal_backend_keeps_its_slots_and_admits_no_lease() {
        static SLOTS: AtomicUsize = AtomicUsize::new(0);
        static FAILED: AtomicBool = AtomicBool::new(false);
        let lease = Lease::acquire(&SLOTS, &FAILED).expect("first lease");
        FAILED.store(true, Ordering::Release);
        drop(lease);
        assert_eq!(SLOTS.load(Ordering::Acquire), 1);
        let error = Lease::acquire(&SLOTS, &FAILED)
            .err()
            .expect("terminal backend");
        assert!(
            matches!(
                error,
                EngError::Backend {
                    operation: "execute",
                    ..
                }
            ),
            "{error:?}"
        );
    }

    #[test]
    fn budgeted_leases_enforce_atomic_admission_for_all_slots_and_release_on_drop() {
        let _serialized = crate::family::mem::host_ledger::RESERVATION_TEST_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        static SLOTS: AtomicUsize = AtomicUsize::new(0);
        static FAILED: AtomicBool = AtomicBool::new(false);
        // Even slot 1 rolls back atomically when host reservation fails.
        let denied_first = Lease::acquire_budgeted_on(&SLOTS, &FAILED, 0, 4, |_| {
            Err(EngError::MemoryPlan(
                "tight first lease host staging".into(),
            ))
        });
        assert!(matches!(denied_first, Err(EngError::MemoryPlan(_))));
        assert_eq!(SLOTS.load(Ordering::Acquire), 0);

        let tight = crate::family::mem::HostFacts::from_meminfo(
            "test",
            "MemTotal: 16777216 kB\nMemAvailable: 4292608 kB\n",
            None,
        )
        .expect("tight ~100 MiB spare");
        crate::family::mem::FAKE_HOST.with(|slot| *slot.borrow_mut() = Some(tight));
        let spare0 = crate::family::mem::entry_room_bytes("test").expect("spare0");
        // First 64 MiB lease fits; second 64 MiB lease fails cleanly without leaking SLOTS.
        let l1 = Lease::acquire_budgeted_on(&SLOTS, &FAILED, 0, 4, |_| {
            crate::family::mem::HostReservation::acquire(64 << 20, "test lease").map(Some)
        })
        .expect("1st lease");
        assert_eq!(SLOTS.load(Ordering::Acquire), 1);
        assert_eq!(
            crate::family::mem::entry_room_bytes("test").expect("spare after 1"),
            spare0 - (64 << 20)
        );
        let denied_second = Lease::acquire_budgeted_on(&SLOTS, &FAILED, 1, 4, |_| {
            crate::family::mem::HostReservation::acquire(64 << 20, "test lease").map(Some)
        });
        assert!(matches!(denied_second, Err(EngError::MemoryPlan(_))));
        assert_eq!(SLOTS.load(Ordering::Acquire), 1);
        drop(l1);
        assert_eq!(SLOTS.load(Ordering::Acquire), 0);
        assert_eq!(
            crate::family::mem::entry_room_bytes("test").expect("spare restored"),
            spare0
        );

        // Roomy host permits 1..=4 up to cap=4 and refuses 5th.
        let roomy = crate::family::mem::HostFacts::from_meminfo(
            "test",
            "MemTotal: 16777216 kB\nMemAvailable: 12582912 kB\n",
            None,
        )
        .expect("roomy");
        crate::family::mem::FAKE_HOST.with(|slot| *slot.borrow_mut() = Some(roomy));
        let l1 = Lease::acquire_budgeted_on(&SLOTS, &FAILED, 0, 4, |_| {
            crate::family::mem::HostReservation::acquire(64 << 20, "test lease").map(Some)
        })
        .expect("1st");
        let l2 = Lease::acquire_budgeted_on(&SLOTS, &FAILED, 1, 4, |_| {
            crate::family::mem::HostReservation::acquire(64 << 20, "test lease").map(Some)
        })
        .expect("2nd");
        let l3 = Lease::acquire_budgeted_on(&SLOTS, &FAILED, 2, 4, |_| {
            crate::family::mem::HostReservation::acquire(64 << 20, "test lease").map(Some)
        })
        .expect("3rd");
        let l4 = Lease::acquire_budgeted_on(&SLOTS, &FAILED, 3, 4, |_| {
            crate::family::mem::HostReservation::acquire(64 << 20, "test lease").map(Some)
        })
        .expect("4th");
        assert_eq!(SLOTS.load(Ordering::Acquire), 4);
        assert_eq!(
            crate::family::mem::host_ledger::HostLedger::persistent_reserved_bytes(),
            4 * (64 << 20)
        );
        assert!(
            Lease::acquire_budgeted_on(&SLOTS, &FAILED, 0, 4, |_| Ok(None)).is_err(),
            "provisional cap refuses 5th"
        );
        drop((l1, l2, l3, l4));
        assert_eq!(SLOTS.load(Ordering::Acquire), 0);
        assert_eq!(
            crate::family::mem::host_ledger::HostLedger::persistent_reserved_bytes(),
            0
        );
        crate::family::mem::FAKE_HOST.with(|slot| *slot.borrow_mut() = None);
    }
}
