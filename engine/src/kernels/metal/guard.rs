//! Process-wide serialization and adapter leases of the Metal backend.
//!
//! The Metal backend follows the dispatch and lease rules of the other native backends. One
//! dispatch guard serializes every native call across threads, and the process admits at most two
//! adapter leases at once. Device buffers share their adapter's lease, so a slot stays held
//! until the last buffer is freed.
//!
//! The failure flag is passed in, not global here. Thus the tests can use their own flag
//! and counter while other tests run native calls in parallel.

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

/// The adapter leases the process holds.
pub(super) static SLOTS: AtomicUsize = AtomicUsize::new(0);

/// The process leases alive in a test build. The reset of a failed test restores the slot count
/// from it.
#[cfg(test)]
pub(super) static LIVE_LEASES: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    static DISPATCH_HELD: Cell<bool> = const { Cell::new(false) };
}

/// Serializes native work across threads.
///
/// The guard nests on one thread. An inner guard holds no lock and still runs its cleanup.
/// Mutex poison and unwinding latch `failed` before any further native call, because the
/// interrupted call's device state is unknown.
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
}

impl Lease {
    /// Admits one more adapter against `slots`, or reports why it cannot. A terminal backend admits
    /// nothing, even with a free slot.
    pub(super) fn acquire(
        slots: &'static AtomicUsize,
        failed: &'static AtomicBool,
    ) -> Result<Rc<Self>, EngError> {
        let _dispatch = DispatchGuard::enter(failed);
        super::ensure_usable(failed)?;
        slots
            .fetch_update(Ordering::Acquire, Ordering::Relaxed, |count| {
                count.checked_add(1).filter(|&next| next <= MAX_LEASES)
            })
            .map_err(|_| EngError::Backend {
                operation: super::INITIALIZE_OPERATION,
                message: "this process already holds two Metal adapter leases".into(),
            })?;
        // The reset of a failed test counts the live process leases.
        #[cfg(test)]
        if std::ptr::eq(slots, &SLOTS) {
            LIVE_LEASES.fetch_add(1, Ordering::Release);
        }
        Ok(Rc::new(Self { slots, failed }))
    }
}

/// Admits one more adapter of the process's backend: the lease of every context and of the raw
/// rigs of the native tests. A test that takes a lease after a failed test starts from a usable
/// backend. A native failure keeps the backend terminal.
pub(super) fn acquire_process_lease() -> Result<Rc<Lease>, EngError> {
    #[cfg(test)]
    super::reset_terminal_for_test();
    Lease::acquire(&SLOTS, &super::TERMINAL)
}

/// Forgets that a test panicked inside a dispatch guard. The reset of a test build calls this on
/// every process lease, and the next guard locks the mutex again.
#[cfg(test)]
pub(super) fn clear_dispatch_poison_for_test() {
    DISPATCH.clear_poison();
}

impl Drop for Lease {
    fn drop(&mut self) {
        // The reset of a failed test counts the live process leases.
        #[cfg(test)]
        if std::ptr::eq(self.slots, &SLOTS) {
            LIVE_LEASES.fetch_sub(1, Ordering::Release);
        }
        let _dispatch = DispatchGuard::enter(self.failed);
        // A terminal backend may still own device memory of this lease, so the slot stays
        // reserved for the rest of the process.
        if !self.failed.load(Ordering::Acquire) {
            self.slots.fetch_sub(1, Ordering::Release);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // TODO(fix-597-guard-test-cascade): a failing guard test still poisons DISPATCH and can latch
    // the shadow flags of the other three guard tests. Give the shadow tests their own dispatch
    // mutex. Owner: the Metal guard owner. Wake: a guard test that fails spuriously.

    #[test]
    fn dispatch_guards_nest_on_one_thread() {
        static FAILED: AtomicBool = AtomicBool::new(false);
        let outer = DispatchGuard::enter(&FAILED);
        assert!(outer.lock.is_some());
        let inner = DispatchGuard::enter(&FAILED);
        assert!(inner.lock.is_none());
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
                operation: "metal initialize",
                message: "this process already holds two Metal adapter leases".into(),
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
}
