//! Per-thread host synchronization guard for no-sync launch scopes.
//!
//! Callers enter [`forbid_host_sync`] or [`run_no_sync`] around work that must
//! queue backend operations without blocking the host thread. Backend sync
//! entrypoints call [`check_host_sync`] before issuing a blocking wait or
//! blocking transfer.
//!
//! Nested scopes push onto a thread-local stack so an inner
//! [`allow_host_sync`] or [`run_allow_sync`] overrides an outer forbid scope
//! on the same thread only. Dropping a guard restores the exact prior entry
//! on normal return, error return, and panic unwind without leaking across
//! threads.

use std::cell::RefCell;
use std::marker::PhantomData;

use crate::EngError;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SyncMode {
    Forbid,
    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "shared escape hatch for nested no-sync scopes alongside allow_host_sync"
        )
    )]
    Allow,
}

thread_local! {
    static SYNC_SCOPE_STACK: RefCell<Vec<SyncMode>> = const { RefCell::new(Vec::new()) };
}

/// RAII scope guard that restores the thread-local sync mode on drop.
#[derive(Debug)]
pub(crate) struct SyncScopeGuard {
    expected: SyncMode,
    _thread_confined: PhantomData<*const ()>,
}

impl Drop for SyncScopeGuard {
    fn drop(&mut self) {
        let _ = SYNC_SCOPE_STACK.try_with(|stack| {
            let popped = stack.borrow_mut().pop();
            debug_assert_eq!(popped, Some(self.expected));
        });
    }
}

fn push_mode(mode: SyncMode) -> SyncScopeGuard {
    let _ = SYNC_SCOPE_STACK.try_with(|stack| {
        stack.borrow_mut().push(mode);
    });
    SyncScopeGuard {
        expected: mode,
        _thread_confined: PhantomData,
    }
}

/// Enters a scope on the current thread that rejects blocking host waits.
///
/// Drop returned guards in LIFO order. Prefer [`run_no_sync`].
pub(crate) fn forbid_host_sync() -> SyncScopeGuard {
    push_mode(SyncMode::Forbid)
}

/// Enters a scope on the current thread that allows blocking host waits.
///
/// Overrides an enclosing [`forbid_host_sync`] scope on this thread until the
/// returned guard drops. Drop returned guards in LIFO order. Prefer
/// [`run_allow_sync`].
#[cfg_attr(
    not(test),
    allow(dead_code, reason = "shared escape hatch for nested no-sync scopes")
)]
pub(crate) fn allow_host_sync() -> SyncScopeGuard {
    push_mode(SyncMode::Allow)
}

/// Runs `body` inside a [`forbid_host_sync`] scope.
pub(crate) fn run_no_sync<T>(body: impl FnOnce() -> Result<T, EngError>) -> Result<T, EngError> {
    let _guard = forbid_host_sync();
    body()
}

/// Runs `body` inside an [`allow_host_sync`] scope.
#[cfg_attr(
    not(test),
    allow(
        dead_code,
        reason = "shared escape hatch for nested sync scopes alongside allow_host_sync"
    )
)]
pub(crate) fn run_allow_sync<T>(body: impl FnOnce() -> Result<T, EngError>) -> Result<T, EngError> {
    let _guard = allow_host_sync();
    body()
}

/// Reports whether the innermost scope on the current thread forbids host sync.
pub(crate) fn is_forbidden() -> bool {
    SYNC_SCOPE_STACK
        .try_with(|stack| stack.borrow().last().copied() == Some(SyncMode::Forbid))
        .unwrap_or(false)
}

/// Counts active forbid entries on the current thread's scope stack.
pub(crate) fn forbid_depth() -> usize {
    SYNC_SCOPE_STACK
        .try_with(|stack| {
            stack
                .borrow()
                .iter()
                .filter(|&&mode| mode == SyncMode::Forbid)
                .count()
        })
        .unwrap_or(0)
}

/// Checks the current thread sync mode and fails with [`EngError::Backend`] under a forbid scope.
#[inline]
pub(crate) fn check_host_sync(operation: &'static str) -> Result<(), EngError> {
    if !is_forbidden() {
        return Ok(());
    }
    let depth = forbid_depth();
    Err(EngError::Backend {
        operation,
        message: format!(
            "blocking host synchronization `{operation}` is forbidden inside a no-sync launch scope (forbid depth {depth})"
        ),
    })
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Barrier};
    use std::thread;

    use super::*;

    #[test]
    fn default_state_allows_host_sync() {
        assert!(!is_forbidden());
        assert_eq!(forbid_depth(), 0);
        assert!(check_host_sync("test.default").is_ok());
    }

    #[test]
    fn nested_forbid_allow_forbid_restores_exact_modes() {
        {
            let _f1 = forbid_host_sync();
            assert!(is_forbidden());
            assert_eq!(forbid_depth(), 1);
            let err = check_host_sync("test.outer_forbid").unwrap_err();
            assert!(matches!(
                err,
                EngError::Backend {
                    operation: "test.outer_forbid",
                    ..
                }
            ));

            {
                let _a1 = allow_host_sync();
                assert!(!is_forbidden());
                assert_eq!(forbid_depth(), 1);
                assert!(check_host_sync("test.inner_allow").is_ok());

                {
                    let _f2 = forbid_host_sync();
                    assert!(is_forbidden());
                    assert_eq!(forbid_depth(), 2);
                    assert!(check_host_sync("test.inner_forbid").is_err());
                }

                assert!(!is_forbidden());
                assert_eq!(forbid_depth(), 1);
                assert!(check_host_sync("test.after_inner_forbid").is_ok());
            }

            assert!(is_forbidden());
            assert_eq!(forbid_depth(), 1);
            assert!(check_host_sync("test.after_inner_allow").is_err());
        }

        assert!(!is_forbidden());
        assert_eq!(forbid_depth(), 0);
        assert!(check_host_sync("test.after_outer_forbid").is_ok());
    }

    #[test]
    fn run_wrappers_unwind_cleanly_on_err_and_panic() {
        let value = run_no_sync(|| {
            assert!(is_forbidden());
            let inner = run_allow_sync(|| {
                assert!(!is_forbidden());
                check_host_sync("test.run_allow")?;
                Ok(42usize)
            })?;
            assert!(is_forbidden());
            Ok(inner + 1)
        })
        .unwrap();
        assert_eq!(value, 43);
        assert!(!is_forbidden());
        assert_eq!(forbid_depth(), 0);

        let err = run_no_sync::<()>(|| {
            check_host_sync("test.run_err")?;
            Ok(())
        })
        .unwrap_err();
        assert!(matches!(
            err,
            EngError::Backend {
                operation: "test.run_err",
                ..
            }
        ));
        assert!(!is_forbidden());
        assert_eq!(forbid_depth(), 0);

        let panicked = std::panic::catch_unwind(|| {
            let _ = run_no_sync::<()>(|| {
                assert!(is_forbidden());
                panic!("simulated no-sync panic");
            });
        });
        assert!(panicked.is_err());
        assert!(!is_forbidden());
        assert_eq!(forbid_depth(), 0);

        let allow_panicked = std::panic::catch_unwind(|| {
            let _ = run_no_sync::<()>(|| {
                let _ = run_allow_sync::<()>(|| {
                    assert!(!is_forbidden());
                    panic!("simulated allow-sync panic");
                });
                Ok(())
            });
        });
        assert!(allow_panicked.is_err());
        assert!(!is_forbidden());
        assert_eq!(forbid_depth(), 0);
    }

    #[test]
    fn interleaved_threads_do_not_leak_or_cross_block() {
        let b0 = Arc::new(Barrier::new(2));
        let b1 = Arc::new(Barrier::new(2));
        let b2 = Arc::new(Barrier::new(2));

        let b0_a = Arc::clone(&b0);
        let b1_a = Arc::clone(&b1);
        let b2_a = Arc::clone(&b2);
        let thread_a = thread::spawn(move || {
            let _guard = forbid_host_sync();
            assert!(is_forbidden());
            assert!(check_host_sync("test.thread_a").is_err());
            b0_a.wait();
            b1_a.wait();
            drop(_guard);
            assert!(!is_forbidden());
            b2_a.wait();
        });

        let b0_b = Arc::clone(&b0);
        let b1_b = Arc::clone(&b1);
        let b2_b = Arc::clone(&b2);
        let thread_b = thread::spawn(move || {
            b0_b.wait();
            // Thread A holds forbid; thread B stays allowed without an explicit allow scope.
            assert!(!is_forbidden());
            assert!(check_host_sync("test.thread_b_default").is_ok());

            let _allow = allow_host_sync();
            assert!(!is_forbidden());
            b1_b.wait();
            b2_b.wait();
            // Thread A already exited forbid; thread B still sees allow and restores cleanly.
            assert!(!is_forbidden());
            assert!(check_host_sync("test.thread_b_after_a_exit").is_ok());
            drop(_allow);
            assert!(!is_forbidden());
            assert_eq!(forbid_depth(), 0);
        });

        thread_a.join().expect("thread_a panicked");
        thread_b.join().expect("thread_b panicked");
        assert!(!is_forbidden());
        assert_eq!(forbid_depth(), 0);
    }
}
