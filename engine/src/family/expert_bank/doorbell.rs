//! Scoped host-synchronization guard enforcing non-blocking launch scopes per thread.
//!
//! Inside an active [`HostSyncGuard`] no-sync launch scope, any accidental blocking host
//! synchronization fails immediately with [`EngError::Backend`] naming the offending operation.

use std::cell::Cell;
use std::marker::PhantomData;

#[cfg(test)]
use crate::EngError;

thread_local! {
    static NO_SYNC_SCOPE_DEPTH: Cell<usize> = const { Cell::new(0) };
}

/// RAII scope guard entered by [`enter_no_sync_scope`] (or [`HostSyncGuard::enter`]).
///
/// While at least one guard is live on the current thread, [`check_host_sync`] fails closed with
/// [`EngError::Backend`]. Dropping the guard decrements the thread-local nesting counter cleanly
/// even during stack unwinding.
#[derive(Debug)]
pub(crate) struct NoSyncScopeGuard {
    _thread_confined: PhantomData<*const ()>,
}

impl Drop for NoSyncScopeGuard {
    fn drop(&mut self) {
        NO_SYNC_SCOPE_DEPTH.with(|depth| {
            let current = depth.get();
            depth.set(current.saturating_sub(1));
        });
    }
}

/// Thread-local guard enforcing that non-blocking launch scopes never execute a blocking host
/// synchronization call.
#[derive(Clone, Copy, Debug)]
pub(crate) struct HostSyncGuard;

impl HostSyncGuard {
    /// Enters a nested no-sync launch scope on the current thread.
    pub(crate) fn enter() -> NoSyncScopeGuard {
        enter_no_sync_scope()
    }

    /// Returns whether the current thread is inside any no-sync launch scope.
    #[cfg(test)]
    pub(crate) fn is_active() -> bool {
        Self::depth() > 0
    }

    /// Returns the current thread's no-sync nesting depth (`0` outside any scope).
    #[cfg(test)]
    pub(crate) fn depth() -> usize {
        NO_SYNC_SCOPE_DEPTH.with(Cell::get)
    }
}

/// Enters a no-sync launch scope on the current thread.
pub(crate) fn enter_no_sync_scope() -> NoSyncScopeGuard {
    NO_SYNC_SCOPE_DEPTH.with(|depth| {
        let next = depth
            .get()
            .checked_add(1)
            .expect("no-sync scope depth overflow");
        depth.set(next);
    });
    NoSyncScopeGuard {
        _thread_confined: PhantomData,
    }
}

/// Checks whether a blocking host synchronization `operation` is allowed right now.
///
/// Outside a no-sync scope this performs a single thread-local counter read and returns `Ok(())`.
/// Inside a no-sync scope it returns `Err(EngError::Backend)` naming `operation`.
#[cfg(test)]
#[inline]
pub(crate) fn check_host_sync(operation: &'static str) -> Result<(), EngError> {
    let depth = NO_SYNC_SCOPE_DEPTH.with(Cell::get);
    if depth == 0 {
        return Ok(());
    }
    Err(EngError::Backend {
        operation,
        message: format!(
            "blocking host synchronization `{operation}` is forbidden inside a no-sync launch scope \
             (nesting depth {depth})"
        ),
    })
}
