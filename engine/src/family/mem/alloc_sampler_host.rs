//! The host and Mac builds' sampler: the names the schedulers call, with no sampler behind them.
//! The CUDA build compiles `alloc_sampler.rs` in their place (`family/mem/mod.rs`). Here the stub
//! enters no phase, counts no request, and writes nothing, matching the sampler with
//! `FIFI_ALLOC_SAMPLER` unset. A scheduler that reads `false` from [`phase`] takes no sample.
//!
//! This module defines only the entries a host-compiled caller needs. The loader bindings stay with
//! the CUDA module, whose callers the feature gates as well.

/// A request's open sampler lifetime. This stub counts nothing here.
#[must_use = "the scope ends its request when dropped; keep it for the request's life"]
pub(crate) struct RequestScope;

/// Opens a request's sampler lifetime. See [`RequestScope`].
pub(crate) fn request_scope() -> RequestScope {
    RequestScope
}

/// No sampler is compiled in, so no phase is entered and nothing changed.
pub(crate) fn phase(_name: &str) -> bool {
    false
}

/// Records nothing.
pub(crate) fn sample(_stage: &str) {}

#[cfg(test)]
mod tests {
    #[test]
    fn no_phase_is_entered_and_a_scope_can_be_held() {
        let _scope = super::request_scope();
        assert!(!super::phase("decode"));
        super::sample("decode_steady");
    }
}
