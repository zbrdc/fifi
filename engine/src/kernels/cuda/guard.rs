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
pub(super) struct Lease {
    slots: &'static AtomicUsize,
    failed: &'static AtomicBool,
    /// The CUDA device ordinal every owner of this lease lives on. Fixed at
    /// acquisition: an owner never migrates, and every native entry for an
    /// owner of this lease selects this device first (`context::enter_on`).
    device: std::ffi::c_int,
    /// Streams the adapter has created. One stream means all device work is ordered by it.
    streams: Cell<usize>,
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
        Self::acquire_budgeted_on(slots, failed, device, MAX_LEASES, |_| Ok(()))
    }

    /// Admits one more adapter on `device` against `slots` up to `max_slots`,
    /// running `admit_extra(next)` under the dispatch lock whenever `next > MAX_LEASES`.
    pub(super) fn acquire_budgeted_on(
        slots: &'static AtomicUsize,
        failed: &'static AtomicBool,
        device: std::ffi::c_int,
        max_slots: usize,
        mut admit_extra: impl FnMut(usize) -> Result<(), EngError>,
    ) -> Result<Rc<Self>, EngError> {
        let _dispatch = DispatchGuard::enter(failed);
        super::ensure_usable(failed)?;
        let cap = max_slots.max(MAX_LEASES);
        let current = slots.load(Ordering::Acquire);
        let Some(next) = current.checked_add(1).filter(|&next| next <= cap) else {
            return Err(EngError::Backend {
                operation: super::INITIALIZE_OPERATION,
                message: if cap == MAX_LEASES {
                    "this process already holds two CUDA adapter leases".into()
                } else {
                    format!("this process already holds {cap} CUDA adapter leases")
                },
            });
        };
        if next > MAX_LEASES {
            admit_extra(next)?;
        }
        slots
            .fetch_update(Ordering::Acquire, Ordering::Relaxed, |count| {
                count.checked_add(1).filter(|&n| n <= cap)
            })
            .map_err(|_| EngError::Backend {
                operation: super::INITIALIZE_OPERATION,
                message: if cap == MAX_LEASES {
                    "this process already holds two CUDA adapter leases".into()
                } else {
                    format!("this process already holds {cap} CUDA adapter leases")
                },
            })?;
        Ok(Rc::new(Self {
            slots,
            failed,
            device,
            streams: Cell::new(0),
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
        // A terminal backend may still own device memory of this lease, so the
        // slot stays reserved for the rest of the process.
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
    fn budgeted_leases_enforce_extra_admission_and_scalable_cap() {
        static SLOTS: AtomicUsize = AtomicUsize::new(0);
        static FAILED: AtomicBool = AtomicBool::new(false);
        let l1 = Lease::acquire_budgeted_on(&SLOTS, &FAILED, 0, 4, |_| Ok(())).expect("1st");
        let l2 = Lease::acquire_budgeted_on(&SLOTS, &FAILED, 1, 4, |_| Ok(())).expect("2nd");
        // Admission check refuses 3rd slot without leaking SLOTS.
        let denied = Lease::acquire_budgeted_on(&SLOTS, &FAILED, 2, 4, |_| {
            Err(EngError::MemoryPlan("tight host staging".into()))
        });
        assert!(matches!(denied, Err(EngError::MemoryPlan(_))));
        assert_eq!(SLOTS.load(Ordering::Acquire), 2);
        // When admission passes, 3rd and 4th devices/rings succeed up to cap 4; 5th fails.
        let l3 = Lease::acquire_budgeted_on(&SLOTS, &FAILED, 2, 4, |_| Ok(())).expect("3rd");
        let l4 = Lease::acquire_budgeted_on(&SLOTS, &FAILED, 3, 4, |_| Ok(())).expect("4th");
        assert_eq!(SLOTS.load(Ordering::Acquire), 4);
        assert!(Lease::acquire_budgeted_on(&SLOTS, &FAILED, 0, 4, |_| Ok(())).is_err());
        drop((l1, l2, l3, l4));
        assert_eq!(SLOTS.load(Ordering::Acquire), 0);
    }
}
