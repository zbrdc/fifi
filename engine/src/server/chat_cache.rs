//! Bounded per-engine exact-response cache for deterministic chat completions.
//!
//! Opt-in via `FIFI_CHAT_RESPONSE_CACHE=1` (default off). A cached response is returned only
//! for the same engine entry, tenant, and exact request body, after the request resolved to a
//! greedy sampler and the engine produced a normal non-streaming completion without tool calls.
//! The cached JSON is re-issued with a fresh completion id and timestamp, preserving the
//! wire contract while avoiding repeated prompt prefill and decode for repeated workloads.

use super::auth::TenantId;
use super::budget::BudgetPlan;
use super::validate::ChatInput;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::{HashMap, VecDeque};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

pub(crate) const VAR: &str = "FIFI_CHAT_RESPONSE_CACHE";
const MAX_ENTRIES: usize = 256;
const MAX_BYTES: usize = 64 * 1024 * 1024;

#[cfg(test)]
thread_local! {
    static TEST_ENABLED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Test-only switch for route tests; the crate denies unsafe env mutation.
#[cfg(test)]
pub(crate) fn set_test_enabled(enabled: bool) {
    TEST_ENABLED.with(|flag| flag.set(enabled));
}

/// Whether the chat response cache is explicitly enabled. Unset or any non-affirmative value is
/// off; `0`/`false`/`off`/`no` keeps it off and is the rollback value.
pub(crate) fn enabled() -> bool {
    #[cfg(test)]
    if TEST_ENABLED.with(std::cell::Cell::get) {
        return true;
    }
    std::env::var(VAR).is_ok_and(|value| {
        matches!(
            value.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "on" | "yes"
        )
    })
}

/// Exact key over tenant and raw request body for one engine entry's cache.
pub(crate) fn key(tenant: &TenantId, body: &[u8]) -> [u8; 32] {
    let mut hash = Sha256::new();
    hash.update(b"fifi-chat-response-cache-v1\0");
    hash.update(tenant.as_str().as_bytes());
    hash.update(b"\0");
    hash.update(body);
    let digest = hash.finalize();
    let mut key = [0u8; 32];
    key.copy_from_slice(&digest);
    key
}

/// The cached JSON completion and the admission budget headers of the original response.
#[derive(Clone)]
pub(crate) struct CachedResponse {
    pub(crate) body: Value,
    pub(crate) budget: BudgetPlan,
}

impl CachedResponse {
    /// Re-issues the cached completion with a fresh id and timestamp.
    pub(crate) fn reissue(mut self, id: String, created: u64) -> (Value, BudgetPlan) {
        self.body["id"] = Value::String(id);
        self.body["created"] = Value::Number(created.into());
        (self.body, self.budget)
    }
}

/// Whether a parsed request is stateless and non-streaming enough to consider caching. The caller
/// also requires a resolved greedy sampler and no self-correction arm.
pub(crate) fn eligible_input(input: &ChatInput) -> bool {
    !input.stream && !input.sample_trace && input.session.is_none()
}

/// Whether a serialized completion is cacheable: every choice must have no tool calls, whose ids
/// derive from the original completion id and cannot be replayed verbatim.
pub(crate) fn cacheable(body: &Value) -> bool {
    body["choices"].as_array().is_some_and(|choices| {
        !choices.is_empty()
            && choices.iter().all(|choice| {
                choice["message"]["tool_calls"]
                    .as_array()
                    .is_none_or(Vec::is_empty)
            })
    })
}

pub(crate) struct ChatResponseCache {
    state: Mutex<CacheState>,
    hits: AtomicU64,
    misses: AtomicU64,
    inserts: AtomicU64,
}

#[derive(Default)]
struct CacheState {
    entries: HashMap<[u8; 32], Entry>,
    order: VecDeque<[u8; 32]>,
    bytes: usize,
}

struct Entry {
    response: CachedResponse,
    bytes: usize,
}

impl Default for ChatResponseCache {
    fn default() -> Self {
        Self {
            state: Mutex::new(CacheState::default()),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            inserts: AtomicU64::new(0),
        }
    }
}

impl ChatResponseCache {
    pub(crate) fn lookup(&self, key: &[u8; 32]) -> Option<CachedResponse> {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(entry) = state.entries.get(key) else {
            self.misses.fetch_add(1, Ordering::Relaxed);
            return None;
        };
        let response = entry.response.clone();
        state.order.retain(|seen| seen != key);
        state.order.push_back(*key);
        self.hits.fetch_add(1, Ordering::Relaxed);
        Some(response)
    }

    pub(crate) fn insert(&self, key: [u8; 32], response: CachedResponse) {
        let bytes = serde_json::to_vec(&response.body).map_or(usize::MAX, |body| body.len());
        if bytes > MAX_BYTES {
            return;
        }
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(old) = state.entries.remove(&key) {
            state.bytes = state.bytes.saturating_sub(old.bytes);
            state.order.retain(|seen| *seen != key);
        }
        while state.entries.len() >= MAX_ENTRIES || state.bytes.saturating_add(bytes) > MAX_BYTES {
            let Some(oldest) = state.order.pop_front() else {
                break;
            };
            if let Some(old) = state.entries.remove(&oldest) {
                state.bytes = state.bytes.saturating_sub(old.bytes);
            }
        }
        state.bytes = state.bytes.saturating_add(bytes);
        state.entries.insert(key, Entry { response, bytes });
        state.order.push_back(key);
        self.inserts.fetch_add(1, Ordering::Relaxed);
    }

    #[cfg(test)]
    pub(crate) fn stats(&self) -> (u64, u64, u64, usize, usize) {
        let state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        (
            self.hits.load(Ordering::Relaxed),
            self.misses.load(Ordering::Relaxed),
            self.inserts.load(Ordering::Relaxed),
            state.entries.len(),
            state.bytes,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn budget() -> BudgetPlan {
        BudgetPlan::new(64, 64, "max_tokens", 4096, 1, false)
    }

    fn cached(id: &str) -> CachedResponse {
        CachedResponse {
            body: json!({
                "id": id,
                "object": "chat.completion",
                "created": 1,
                "model": "m",
                "engine": "e",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"}}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
            }),
            budget: budget(),
        }
    }

    #[test]
    fn exact_key_separates_tenants_and_bodies() {
        let a = TenantId::new("a");
        let b = TenantId::new("b");
        assert_eq!(key(&a, b"same"), key(&a, b"same"));
        assert_ne!(key(&a, b"same"), key(&b, b"same"));
        assert_ne!(key(&a, b"same"), key(&a, b"other"));
    }

    #[test]
    fn lookup_is_lru_and_hits_count() {
        let cache = ChatResponseCache::default();
        let k1 = [1u8; 32];
        let k2 = [2u8; 32];
        cache.insert(k1, cached("a"));
        cache.insert(k2, cached("b"));
        assert_eq!(cache.lookup(&k1).unwrap().body["id"], "a");
        assert_eq!(cache.lookup(&k2).unwrap().body["id"], "b");
        assert_eq!(cache.stats(), (2, 0, 2, 2, cache.stats().4));
        assert!(cache.lookup(&[3u8; 32]).is_none());
        assert_eq!(cache.stats().1, 1);
    }

    #[test]
    fn cacheable_rejects_tool_calls_and_empty_choices() {
        assert!(cacheable(
            &json!({"choices": [{"message": {"content": "ok"}}]})
        ));
        assert!(!cacheable(&json!({"choices": []})));
        assert!(!cacheable(
            &json!({"choices": [{"message": {"tool_calls": [{"id": "x"}]}}]})
        ));
    }
}
