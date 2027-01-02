pub mod capability;
pub mod cats;
mod checkpoint_json;
pub(crate) mod digest;

#[cfg(all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64"))]
pub mod cache;
mod env_switch;
pub mod eval;
#[cfg(test)]
mod exec_fake;
pub mod expert_tier;
pub mod family;
pub mod kernels;
pub mod memory;
#[cfg(test)]
mod property;
pub mod sched;
#[cfg(feature = "server")]
pub mod server;
pub mod storage_guard;
pub mod tensor;
#[cfg(test)]
#[allow(
    dead_code,
    reason = "shared test parity helpers consumed across host, CUDA, and Metal suites"
)]
pub(crate) mod test_parity;
#[cfg(test)]
mod test_paths;
/// Helpers shared by tests that need a controlled process environment.
#[cfg(test)]
pub(crate) mod test_support {
    /// Runs the calling test in a child test process with `FIFI_HOST_LEDGER=0` and a fresh
    /// `XDG_RUNTIME_DIR`. Single-process tests predating the default-on switch would otherwise
    /// coordinate with unrelated host-ledger peers and enter co-resident admission. Returns
    /// `true` in the child, which should run the test body.
    pub(crate) fn enter_without_host_ledger(test_name: &str) -> bool {
        use crate::family::mem::{HOST_LEDGER_VAR, HOST_LEDGER_WORKER_GRANT_ENV};
        if std::env::var("FIFI_TEST_NO_HOST_LEDGER").as_deref() == Ok(test_name) {
            return true;
        }
        let dir = tempfile::tempdir().expect("tempdir");
        let output = std::process::Command::new(std::env::current_exe().expect("test binary"))
            .args(["--exact", test_name, "--test-threads=1"])
            .env("FIFI_TEST_NO_HOST_LEDGER", test_name)
            .env("XDG_RUNTIME_DIR", dir.path())
            .env(HOST_LEDGER_VAR, "0")
            .env_remove(HOST_LEDGER_WORKER_GRANT_ENV)
            .output()
            .expect("run isolated host-ledger test");
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            output.status.success() && stdout.contains("1 passed"),
            "{test_name} with FIFI_HOST_LEDGER=0 failed:\n{stdout}\n{stderr}"
        );
        false
    }
}
pub mod text;
pub mod tokenizer;
pub mod trace;
pub mod weights;

/// The process admits two adapter leases, so every library test module shares this one lock.
#[cfg(all(
    test,
    feature = "native-mlx",
    target_os = "macos",
    target_arch = "aarch64"
))]
pub(crate) fn native_test_lock() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    LOCK.lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EngError {
    Checkpoint(String),
    /// Invalid model output fails one job. Native backend/status failures remain terminal.
    ModelOutput(String),
    BadRequest(String),
    MemoryPlan(String),
    ContextLimit(String),
    /// The request's prompt exceeds the token ceiling the engine can honor right now. That ceiling
    /// is `limit_tokens`, the largest prompt admissible at this instant, after eviction — the
    /// effective pool-derived ceiling, at most the configured context limit. `prompt_tokens` is the
    /// request's total prompt. The invariant is `prompt_tokens > limit_tokens`. The Anthropic
    /// surface reports it in the exact over-length form Claude Code matches to auto-compact.
    PromptTooLong {
        prompt_tokens: u64,
        limit_tokens: u64,
    },
    Backend {
        operation: &'static str,
        message: String,
    },
}

impl EngError {
    /// The stable machine code of this failure. The server's HTTP error codes for engine failures
    /// are these strings (`server::error` delegates here), and structured load diagnostics carry
    /// the same code. Thus a client sees one vocabulary on every surface.
    pub fn code(&self) -> &'static str {
        match self {
            EngError::BadRequest(_) => "bad_request",
            EngError::MemoryPlan(_) => "memory_plan",
            EngError::ContextLimit(_) => "context_limit",
            EngError::PromptTooLong { .. } => "context_length_exceeded",
            EngError::Checkpoint(_) => "checkpoint_failure",
            EngError::ModelOutput(_) | EngError::Backend { .. } => "backend_error",
        }
    }

    /// The full human-readable cause, for logs and authenticated
    /// diagnostics. Inference responses do **not** use this for
    /// `Backend`/`ModelOutput` failures: they show the fixed
    /// `server::error::BACKEND_MESSAGE` instead.
    pub fn describe(&self) -> String {
        match self {
            EngError::ModelOutput(message)
            | EngError::Checkpoint(message)
            | EngError::BadRequest(message)
            | EngError::MemoryPlan(message)
            | EngError::ContextLimit(message) => message.clone(),
            EngError::PromptTooLong {
                prompt_tokens,
                limit_tokens,
            } => EngError::prompt_too_long_message(*prompt_tokens, *limit_tokens),
            EngError::Backend { operation, message } => format!("{operation}: {message}"),
        }
    }

    /// The wire form of the over-length refusal: the exact string Claude Code
    /// matches to auto-compact. One source for every surface that renders it.
    pub fn prompt_too_long_message(prompt_tokens: u64, limit_tokens: u64) -> String {
        format!("prompt is too long: {prompt_tokens} tokens > {limit_tokens} maximum")
    }
}

/// Allocates `total` zeroed host bytes via OS `alloc_zeroed`, so large buffers skip eager
/// user-space zero-fill before callers overwrite them. The function keeps untouched pages unfaulted
/// on early failure or cancellation, and fails cleanly with [`EngError::MemoryPlan`] instead of
/// aborting on overflow or OOM.
pub(crate) fn alloc_zeroed_bytes(label: &str, total: usize) -> Result<Vec<u8>, EngError> {
    if total == 0 {
        return Ok(Vec::new());
    }
    let alloc_layout = std::alloc::Layout::array::<u8>(total).map_err(|_| {
        EngError::MemoryPlan(format!("{label}: {total} host bytes do not fit in memory"))
    })?;
    // SAFETY: `total > 0`, `alloc_layout` matches `Vec<u8>`'s exact global allocator layout
    // (`align == 1, size == total`), and null is checked before calling `Vec::from_raw_parts`.
    #[allow(
        unsafe_code,
        reason = "fallible OS alloc_zeroed avoids eager user-space zero-fill before overwrite"
    )]
    let ptr = unsafe { std::alloc::alloc_zeroed(alloc_layout) };
    if ptr.is_null() {
        return Err(EngError::MemoryPlan(format!(
            "{label}: {total} host bytes do not fit in memory"
        )));
    }
    // SAFETY: `ptr` was returned non-null by `alloc_zeroed(alloc_layout)` with `total` zeroed bytes.
    #[allow(
        unsafe_code,
        reason = "fallible OS alloc_zeroed avoids eager user-space zero-fill before overwrite"
    )]
    let data = unsafe { Vec::from_raw_parts(ptr, total, total) };
    Ok(data)
}

#[cfg(test)]
mod alloc_zeroed_tests {
    use super::{EngError, alloc_zeroed_bytes};

    #[test]
    fn alloc_zeroed_bytes_handles_zero_nonzero_and_overflow() {
        assert!(alloc_zeroed_bytes("empty", 0).unwrap().is_empty());
        let buf = alloc_zeroed_bytes("nonzero", 4097).unwrap();
        assert_eq!(buf.len(), 4097);
        assert!(buf.iter().all(|&b| b == 0));
        assert!(matches!(
            alloc_zeroed_bytes("overflow", isize::MAX as usize + 1),
            Err(EngError::MemoryPlan(_))
        ));
    }
}
