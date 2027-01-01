//! Loopback-only HttpOnly web session cookies for the built-in web UI.
//!
//! Security contract:
//! - Session creation (`POST /v1/web-session`) and cookie authentication are active only for a
//!   configured `web_dir` AND for a bound listener and a request peer address on loopback
//!   (`127.0.0.1` or `::1`).
//! - Session IDs are 256-bit OS-CSPRNG hex tokens stored in memory only as their SHA-256 digests
//!   and compared in constant time. Restarting the server revokes every session immediately.
//! - Idle TTL is 2 hours and absolute TTL is 8 hours. Expired entries are pruned.
//! - Every cookie-authenticated request (and `/v1/web-session` mutation) validates `Sec-Fetch-Site`
//!   and same-origin loopback `Origin` against `Host`. State-changing requests require an explicit
//!   matching `Origin` header.
//! - Bearer authentication stays authoritative with an `Authorization` header present. Cookies
//!   never override or fall back from an `Authorization` header.

use std::net::SocketAddr;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use axum::http::{HeaderMap, Method, StatusCode, header};
use sha2::{Digest, Sha256};

use super::auth::{TenantId, constant_time_eq};

pub(crate) const COOKIE_NAME: &str = "fifi_session";
pub(crate) const SESSION_IDLE_TTL: Duration = Duration::from_secs(2 * 60 * 60);
pub(crate) const SESSION_ABSOLUTE_TTL: Duration = Duration::from_secs(8 * 60 * 60);
const MAX_SESSIONS: usize = 64;
const TOKEN_HEX_LEN: usize = 64;

/// Strict Content-Security-Policy served on the web UI HTML shell (`GET /`).
pub(crate) const WEB_CSP: &str = "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data: blob:; font-src 'self'; connect-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'";

struct SessionEntry {
    digest: [u8; 32],
    tenant: TenantId,
    created_at: Instant,
    last_seen: Instant,
}

impl SessionEntry {
    fn is_expired(&self, now: Instant) -> bool {
        now.saturating_duration_since(self.last_seen) >= SESSION_IDLE_TTL
            || now.saturating_duration_since(self.created_at) >= SESSION_ABSOLUTE_TTL
    }
}

/// Purely in-memory session table bound to one server process lifetime.
#[derive(Default)]
pub(crate) struct WebSessionStore {
    entries: Mutex<Vec<SessionEntry>>,
}

fn sha256_bytes(text: &str) -> [u8; 32] {
    Sha256::digest(text.as_bytes()).into()
}

fn is_valid_token_shape(token: &str) -> bool {
    token.len() == TOKEN_HEX_LEN && token.bytes().all(|b| b.is_ascii_hexdigit())
}

impl WebSessionStore {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    pub(crate) fn create(&self, tenant: TenantId, now: Instant) -> std::io::Result<String> {
        let token = super::loopback_key::generate_token()?;
        let digest = sha256_bytes(&token);
        let mut guard = self
            .entries
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.retain(|entry| !entry.is_expired(now));
        if guard.len() >= MAX_SESSIONS
            && let Some((oldest_idx, _)) = guard
                .iter()
                .enumerate()
                .min_by_key(|(_, entry)| entry.last_seen)
        {
            guard.remove(oldest_idx);
        }
        guard.push(SessionEntry {
            digest,
            tenant,
            created_at: now,
            last_seen: now,
        });
        Ok(token)
    }

    /// Validates `token` in constant time, updates `last_seen`, and returns the bound tenant.
    pub(crate) fn verify_and_touch(&self, token: &str, now: Instant) -> Option<TenantId> {
        if !is_valid_token_shape(token) {
            return None;
        }
        let digest = sha256_bytes(token);
        let mut guard = self
            .entries
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.retain(|entry| !entry.is_expired(now));
        let mut matched_idx: Option<usize> = None;
        for (idx, entry) in guard.iter().enumerate() {
            if constant_time_eq(&entry.digest, &digest) && matched_idx.is_none() {
                matched_idx = Some(idx);
            }
        }
        let idx = matched_idx?;
        let entry = &mut guard[idx];
        entry.last_seen = now;
        Some(entry.tenant.clone())
    }

    pub(crate) fn revoke(&self, token: &str) {
        if !is_valid_token_shape(token) {
            return;
        }
        let digest = sha256_bytes(token);
        let mut guard = self
            .entries
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut matched_idx: Option<usize> = None;
        for (idx, entry) in guard.iter().enumerate() {
            if constant_time_eq(&entry.digest, &digest) && matched_idx.is_none() {
                matched_idx = Some(idx);
            }
        }
        if let Some(idx) = matched_idx {
            guard.remove(idx);
        }
    }
}

pub(crate) fn is_loopback_peer(peer: Option<SocketAddr>) -> bool {
    peer.is_some_and(|addr| addr.ip().is_loopback())
}

pub(crate) fn extract_session_cookie(headers: &HeaderMap) -> Option<&str> {
    for value in headers.get_all(header::COOKIE) {
        let Ok(raw) = value.to_str() else {
            continue;
        };
        for part in raw.split(';') {
            let trimmed = part.trim();
            if let Some((name, val)) = trimmed.split_once('=')
                && name.trim() == COOKIE_NAME
            {
                return Some(val.trim());
            }
        }
    }
    None
}

pub(crate) fn set_cookie_header(token: &str) -> String {
    format!(
        "{COOKIE_NAME}={token}; HttpOnly; SameSite=Strict; Path=/; Max-Age={}",
        SESSION_ABSOLUTE_TTL.as_secs()
    )
}

pub(crate) fn clear_cookie_header() -> &'static str {
    "fifi_session=; HttpOnly; SameSite=Strict; Path=/; Max-Age=0"
}

/// Whether an authority names one of the loopback spellings accepted by this server:
/// `localhost`, `127.0.0.1` or `::1`, with an optional port. A bracketed IPv6 literal may
/// carry a port after `]`. Otherwise the host is the text before the first `:`. Browsers never
/// put userinfo in `Host` or `Origin`, so that leniency is not reachable from a page.
pub(crate) fn is_loopback_authority(authority: &str) -> bool {
    let host = if let Some(rest) = authority.strip_prefix('[') {
        match rest.split_once(']') {
            Some((ipv6, suffix)) if suffix.is_empty() || suffix.starts_with(':') => ipv6,
            _ => return false,
        }
    } else {
        authority.split_once(':').map_or(authority, |(h, _)| h)
    };
    host.eq_ignore_ascii_case("localhost") || host == "127.0.0.1" || host == "::1"
}

/// The loopback authority of an `http://` or `https://` `Origin` value, or `None` otherwise.
/// Refuses a path, any other scheme, and non-loopback hosts.
pub(crate) fn loopback_origin_authority(origin: &str) -> Option<&str> {
    let authority = origin
        .strip_prefix("http://")
        .or_else(|| origin.strip_prefix("https://"))?;
    (!authority.contains('/') && is_loopback_authority(authority)).then_some(authority)
}

/// Validates same-origin loopback browser metadata on cookie-bearing or session-lifecycle requests.
/// Rejects cross-site `Sec-Fetch-Site` values, mismatched or non-loopback `Origin`, and any
/// state-changing request missing an explicit matching `Origin`.
pub(crate) fn validate_same_origin(method: &Method, headers: &HeaderMap) -> Result<(), StatusCode> {
    if super::auth::is_cross_site_browser_request(headers) {
        return Err(StatusCode::FORBIDDEN);
    }

    let host = headers
        .get(header::HOST)
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|h| !h.is_empty() && is_loopback_authority(h));

    let origin = match headers.get(header::ORIGIN) {
        Some(raw) => {
            let Ok(text) = raw.to_str() else {
                return Err(StatusCode::FORBIDDEN);
            };
            Some(text.trim())
        }
        None => None,
    };

    let mutating = !matches!(*method, Method::GET | Method::HEAD | Method::OPTIONS);
    if mutating && origin.is_none() {
        return Err(StatusCode::FORBIDDEN);
    }

    if let Some(origin) = origin {
        let Some(host) = host else {
            return Err(StatusCode::FORBIDDEN);
        };
        let Some(origin_authority) = loopback_origin_authority(origin) else {
            return Err(StatusCode::FORBIDDEN);
        };
        if !origin_authority.eq_ignore_ascii_case(host) {
            return Err(StatusCode::FORBIDDEN);
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::http::HeaderValue;

    #[test]
    fn session_create_verify_ttl_and_revoke_lifecycle() {
        let store = WebSessionStore::new();
        let t0 = Instant::now();
        let token = store.create(TenantId::new("t1"), t0).expect("token");
        assert_eq!(token.len(), TOKEN_HEX_LEN);

        // Valid before idle TTL and refreshes last_seen.
        let t1 = t0 + Duration::from_secs(3600);
        assert_eq!(
            store.verify_and_touch(&token, t1),
            Some(TenantId::new("t1"))
        );

        // Still valid 1.5h after t1 (2.5h after t0) because last_seen moved forward.
        let t2 = t1 + Duration::from_secs(5400);
        assert_eq!(
            store.verify_and_touch(&token, t2),
            Some(TenantId::new("t1"))
        );

        // Idle expiry after 2h without activity.
        let idle_expired = t2 + SESSION_IDLE_TTL;
        assert_eq!(store.verify_and_touch(&token, idle_expired), None);

        // Absolute expiry after 8h even with continuous activity.
        let token2 = store
            .create(TenantId::default_tenant(), t0)
            .expect("token2");
        let mut cursor = t0;
        for _ in 0..7 {
            cursor += Duration::from_secs(3600);
            assert!(store.verify_and_touch(&token2, cursor).is_some());
        }
        assert_eq!(
            store.verify_and_touch(&token2, t0 + SESSION_ABSOLUTE_TTL),
            None
        );

        // Explicit revocation invalidates immediately.
        let token3 = store
            .create(TenantId::default_tenant(), t0)
            .expect("token3");
        store.revoke(&token3);
        assert_eq!(store.verify_and_touch(&token3, t0), None);
    }

    #[test]
    fn validate_same_origin_enforces_loopback_and_mutation_origin() {
        let mut headers = HeaderMap::new();
        headers.insert(header::HOST, HeaderValue::from_static("127.0.0.1:18791"));
        assert!(validate_same_origin(&Method::GET, &headers).is_ok());
        // Mutating requests without Origin are rejected.
        assert_eq!(
            validate_same_origin(&Method::POST, &headers),
            Err(StatusCode::FORBIDDEN)
        );
        // Matching loopback Origin passes.
        headers.insert(
            header::ORIGIN,
            HeaderValue::from_static("http://127.0.0.1:18791"),
        );
        headers.insert("sec-fetch-site", HeaderValue::from_static("same-origin"));
        assert!(validate_same_origin(&Method::POST, &headers).is_ok());

        // Cross-site Sec-Fetch-Site is rejected even on GET.
        headers.insert("sec-fetch-site", HeaderValue::from_static("cross-site"));
        assert_eq!(
            validate_same_origin(&Method::GET, &headers),
            Err(StatusCode::FORBIDDEN)
        );

        // Evil origin is rejected.
        let mut evil = HeaderMap::new();
        evil.insert(header::HOST, HeaderValue::from_static("127.0.0.1:18791"));
        evil.insert(
            header::ORIGIN,
            HeaderValue::from_static("http://evil.example"),
        );
        assert_eq!(
            validate_same_origin(&Method::POST, &evil),
            Err(StatusCode::FORBIDDEN)
        );

        // Port mismatch on loopback is rejected.
        let mut wrong_port = HeaderMap::new();
        wrong_port.insert(header::HOST, HeaderValue::from_static("127.0.0.1:18791"));
        wrong_port.insert(
            header::ORIGIN,
            HeaderValue::from_static("http://127.0.0.1:9999"),
        );
        assert_eq!(
            validate_same_origin(&Method::POST, &wrong_port),
            Err(StatusCode::FORBIDDEN)
        );
    }

    #[test]
    fn extract_session_cookie_parses_multiple_cookies() {
        let mut headers = HeaderMap::new();
        headers.insert(
            header::COOKIE,
            HeaderValue::from_static("other=1; fifi_session=abcd; theme=dark"),
        );
        assert_eq!(extract_session_cookie(&headers), Some("abcd"));
    }
}
