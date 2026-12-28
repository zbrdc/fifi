//! Bounded per-engine exact-response cache for deterministic chat completions.
//!
//! Opt-in via `FIFI_CHAT_RESPONSE_CACHE=1` (default off). A cached response is returned only for
//! the same engine entry, tenant, and exact request body. The cache stores a response only after
//! the request resolved to a greedy sampler and the engine produced a normal non-streaming
//! completion without tool calls. The cached JSON is re-issued with a fresh completion id
//! and timestamp. This preserves the wire contract and avoids repeated prompt prefill and decode
//! for repeated workloads.

use super::auth::TenantId;
use super::budget::BudgetPlan;
use super::reqlog::PromptDigest;
use super::validate::ChatInput;
use super::wire::{FinishReason, Usage};
use crate::digest::FastSha256;
use serde_json::Value;
use std::collections::{HashMap, VecDeque};
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

pub(crate) const VAR: &str = "FIFI_CHAT_RESPONSE_CACHE";
const MAX_ENTRIES: usize = 256;
const MAX_BYTES: usize = 64 * 1024 * 1024;

#[cfg(test)]
thread_local! {
    static TEST_ENABLED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Test-only switch for route tests. The crate denies unsafe env mutation.
#[cfg(test)]
pub(crate) fn set_test_enabled(enabled: bool) {
    TEST_ENABLED.with(|flag| flag.set(enabled));
}

/// Whether the chat response cache is explicitly enabled. Unset or any non-affirmative value is
/// off. `0`/`false`/`off`/`no` keeps it off and is the rollback value.
pub(crate) fn enabled() -> bool {
    #[cfg(test)]
    if TEST_ENABLED.with(std::cell::Cell::get) {
        return true;
    }
    // Supervised/residency workers authenticate every caller as their single worker tenant; the
    // cache key cannot isolate callers there, so keep it off until tenant identity is propagated.
    if std::env::var_os(super::supervisor::SUPERVISED_ENV).is_some() {
        return false;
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
    let mut hash = FastSha256::new();
    hash.update(b"fifi-chat-response-cache-v1\0");
    hash.update(&(tenant.as_str().len() as u64).to_le_bytes());
    hash.update(tenant.as_str().as_bytes());
    hash.update(body);
    hash.finalize()
}

/// The cached serialized JSON completion and the response metadata of the original response.
#[derive(Clone)]
pub(crate) struct CachedResponse {
    pub(crate) body: Arc<[u8]>,
    pub(crate) budget: BudgetPlan,
    pub(crate) usage: Usage,
    pub(crate) finish: FinishReason,
    pub(crate) prompt_digests: PromptDigest,
}

impl CachedResponse {
    /// Re-issues the cached completion with a fresh id and timestamp.
    pub(crate) fn reissue(
        self,
        id: String,
        created: u64,
    ) -> (Value, BudgetPlan, Usage, FinishReason) {
        let mut body: Value =
            serde_json::from_slice(&self.body).expect("cached chat completion JSON stays valid");
        body["id"] = Value::String(id);
        body["created"] = Value::Number(created.into());
        // A cache hit runs no prefix reuse or prefill on the engine; report zero reused tokens
        // rather than replaying the original request's engine-side prefix accounting.
        if let Some(usage) = body.get_mut("usage").and_then(Value::as_object_mut) {
            usage.insert("reused_tokens".to_string(), Value::from(0));
            if let Some(details) = usage
                .get_mut("prompt_tokens_details")
                .and_then(Value::as_object_mut)
            {
                details.insert("cached_tokens".to_string(), Value::from(0));
            }
        }
        let usage = Usage::new(
            self.usage.prompt_tokens(),
            self.usage.completion_tokens(),
            0,
        );
        (body, self.budget, usage, self.finish)
    }
}

/// Whether a parsed request is stateless and non-streaming enough to consider caching. The caller
/// also requires a resolved greedy sampler and no self-correction arm.
pub(crate) fn eligible_input(input: &ChatInput) -> bool {
    !input.stream && !input.sample_trace && input.session.is_none()
}

/// Whether a serialized completion is cacheable: every choice must have no tool calls. The ids of
/// tool calls derive from the original completion id and cannot be replayed verbatim.
pub(crate) fn cacheable(body: &Value) -> bool {
    body["choices"].as_array().is_some_and(|choices| {
        !choices.is_empty()
            && choices.iter().all(|choice| {
                choice["finish_reason"] != "tool_calls"
                    && choice["message"]["tool_calls"]
                        .as_array()
                        .is_none_or(Vec::is_empty)
            })
    })
}

pub(crate) struct ChatResponseCache {
    state: Mutex<CacheState>,
    epoch: AtomicU64,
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
            epoch: AtomicU64::new(0),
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

    /// Current invalidation epoch, bumped atomically on every [`Self::clear`].
    pub(crate) fn epoch(&self) -> u64 {
        self.epoch.load(Ordering::Acquire)
    }

    #[cfg(test)]
    pub(crate) fn insert(&self, key: [u8; 32], response: CachedResponse) {
        self.insert_inner(None, key, response);
    }

    /// Inserts `response` for a matching [`Self::epoch`] and `expected_epoch`.
    /// Prevents an in-flight completion under pre-switch weights from refilling a cleared cache.
    pub(crate) fn insert_if_epoch(
        &self,
        expected_epoch: u64,
        key: [u8; 32],
        response: CachedResponse,
    ) {
        self.insert_inner(Some(expected_epoch), key, response);
    }

    fn insert_inner(&self, expected_epoch: Option<u64>, key: [u8; 32], response: CachedResponse) {
        let bytes = response
            .body
            .len()
            .saturating_add(response.prompt_digests.retained_bytes());
        if bytes > MAX_BYTES {
            return;
        }
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(expected) = expected_epoch
            && self.epoch.load(Ordering::Acquire) != expected
        {
            return;
        }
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

    /// Drops every cached completion, resets the retained byte counter, and bumps the epoch.
    pub(crate) fn clear(&self) {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        self.epoch.fetch_add(1, Ordering::AcqRel);
        state.entries.clear();
        state.order.clear();
        state.bytes = 0;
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
        let body = json!({
            "id": id,
            "object": "chat.completion",
            "created": 1,
            "model": "m",
            "engine": "e",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"}}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
        });
        CachedResponse {
            body: serde_json::to_vec(&body).expect("json").into(),
            budget: budget(),
            usage: Usage::new(1, 1, 0),
            finish: FinishReason::Stop,
            prompt_digests: PromptDigest::default(),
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
        let (body, _, _, _) = cache.lookup(&k1).unwrap().reissue("a2".into(), 2);
        assert_eq!(body["id"], "a2");
        let (body, _, _, _) = cache.lookup(&k2).unwrap().reissue("b2".into(), 2);
        assert_eq!(body["id"], "b2");
        assert_eq!(cache.stats(), (2, 0, 2, 2, cache.stats().4));
        assert!(cache.lookup(&[3u8; 32]).is_none());
        assert_eq!(cache.stats().1, 1);
    }

    #[test]
    fn inserts_evict_at_entry_cap_and_reject_oversized_bodies() {
        let cache = ChatResponseCache::default();
        for i in 0..=MAX_ENTRIES {
            let mut key = [0u8; 32];
            key[0] = i as u8;
            key[1] = (i >> 8) as u8;
            cache.insert(key, cached("x"));
        }
        let (_, _, inserts, entries, bytes) = cache.stats();
        assert_eq!(inserts, (MAX_ENTRIES + 1) as u64);
        assert_eq!(entries, MAX_ENTRIES);
        assert!(bytes <= MAX_BYTES);
        assert!(cache.lookup(&[0u8; 32]).is_none());
        let mut newest = [0u8; 32];
        newest[0] = MAX_ENTRIES as u8;
        newest[1] = (MAX_ENTRIES >> 8) as u8;
        assert!(cache.lookup(&newest).is_some());
        let old = cache.stats().2;
        let oversized = CachedResponse {
            body: vec![b'x'; MAX_BYTES + 1].into(),
            budget: budget(),
            usage: Usage::new(1, 1, 0),
            finish: FinishReason::Stop,
            prompt_digests: PromptDigest::default(),
        };
        cache.insert([9u8; 32], oversized);
        assert_eq!(cache.stats().2, old);
        assert!(cache.lookup(&[9u8; 32]).is_none());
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
        assert!(!cacheable(
            &json!({"choices": [{"finish_reason": "tool_calls", "message": {}}]})
        ));
    }

    #[test]
    fn tenant_length_prefix_keeps_boundaries_distinct() {
        let a = TenantId::new("a\0b");
        let b = TenantId::new("a");
        assert_ne!(key(&a, b"c"), key(&b, b"\0c"));
    }

    #[test]
    fn insert_if_epoch_drops_stale_entry_after_clear() {
        let cache = ChatResponseCache::default();
        let before = cache.epoch();
        cache.insert_if_epoch(before, [1u8; 32], cached("before"));
        assert_eq!(cache.stats().3, 1);

        cache.clear();
        assert_eq!(cache.stats().3, 0);
        let after = cache.epoch();
        assert_ne!(after, before);

        cache.insert_if_epoch(before, [2u8; 32], cached("stale"));
        assert!(cache.lookup(&[2u8; 32]).is_none());
        assert_eq!(cache.stats().3, 0);

        cache.insert_if_epoch(after, [3u8; 32], cached("fresh"));
        assert!(cache.lookup(&[3u8; 32]).is_some());
        assert_eq!(cache.stats().3, 1);
    }
}
