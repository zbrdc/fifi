//! Contract: `api/openapi.yaml` (`securitySchemes.apiKey`). A route with an empty `security`
//! array skips this check. The router applies it to the other routes.

use super::config::StartupError;
use super::error::ServerError;
use axum::http::{HeaderMap, header};

/// The variable that turns the API key requirement on. An unset or empty variable, `0`, `false`
/// or `off` needs no credential. The values `1`, `true` and `on` require one. Any other value,
/// including one that is not UTF-8, stops startup, so a typo never leaves a server open by
/// accident.
pub(crate) const REQUIRE_API_KEY_ENV: &str = "ENGINESRV_REQUIRE_API_KEY";

/// Whether a request must carry a credential, read from `env`.
pub(crate) fn api_key_required(
    env: &dyn Fn(&str) -> Result<String, std::env::VarError>,
) -> Result<bool, StartupError> {
    let raw = match env(REQUIRE_API_KEY_ENV) {
        Ok(value) => value,
        Err(std::env::VarError::NotPresent) => return Ok(false),
        Err(std::env::VarError::NotUnicode(_)) => return Err(unrecognized_value()),
    };
    let raw = raw.trim();
    if raw.is_empty() {
        return Ok(false);
    }
    crate::env_switch::parse_bool_word(raw, false).ok_or_else(unrecognized_value)
}

fn unrecognized_value() -> StartupError {
    StartupError(format!(
        "{REQUIRE_API_KEY_ENV} must be 1, true, on, 0, false or off"
    ))
}

/// Whether a browser made the request for a page on another origin. The browser sets
/// `Sec-Fetch-Site` itself, and page script cannot set it. A request that carries the header with
/// a value other than `same-origin` or `none` comes from a page this server did not serve.
/// Clients that are not browsers do not send the header. A value that is not valid text counts as
/// another origin.
pub(crate) fn is_cross_site_browser_request(headers: &HeaderMap) -> bool {
    headers
        .get_all("sec-fetch-site")
        .iter()
        .any(|value| !matches!(value.to_str(), Ok("same-origin" | "none")))
}

/// Whether a keyless response must refuse this request as a browser request from another origin.
/// Browsers set `Sec-Fetch-Site` themselves and cannot forge it. Its presence marks a browser
/// request, where both the header value and the `Host`/`Origin` authority must name a loopback
/// origin. Non-browser clients that omit `Sec-Fetch-Site` use their own `Host` and stay free to call the loopback server.
pub(crate) fn is_keyless_browser_refusal(headers: &HeaderMap) -> bool {
    if !headers.contains_key("sec-fetch-site") {
        return false;
    }
    is_cross_site_browser_request(headers) || has_non_loopback_authority(headers)
}

/// Whether a request names a non-loopback `Host` or `Origin` authority. A DNS-rebinding page
/// sends `Sec-Fetch-Site: same-origin` with its own domain as `Host`. Clients that address a
/// loopback authority and omit `Origin` pass. Non-loopback aliases are refused.
pub(crate) fn has_non_loopback_authority(headers: &HeaderMap) -> bool {
    use axum::http::header::{HOST, ORIGIN};
    let bad_host = headers.get_all(HOST).iter().any(|value| {
        !value
            .to_str()
            .is_ok_and(|text| super::web_session::is_loopback_authority(text.trim()))
    });
    let bad_origin = headers.get_all(ORIGIN).iter().any(|value| {
        !value
            .to_str()
            .is_ok_and(|text| super::web_session::loopback_origin_authority(text.trim()).is_some())
    });
    bad_host || bad_origin
}

/// Logical tenant identity attached to an authenticated request.
///
/// Carries the tenant label (never raw secret key bytes). Single-key servers
/// authenticate every request as [`TenantId::default_tenant`].
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct TenantId(String);

impl TenantId {
    /// Logical tenant label for the primary process API key.
    pub(crate) const DEFAULT_NAME: &'static str = "default";

    pub(crate) fn default_tenant() -> Self {
        Self(Self::DEFAULT_NAME.to_owned())
    }

    pub(crate) fn new(id: impl Into<String>) -> Self {
        Self(id.into())
    }

    pub(crate) fn as_str(&self) -> &str {
        &self.0
    }

    pub(crate) fn from_extension(ext: Option<axum::extract::Extension<Self>>) -> Self {
        ext.map_or_else(Self::default_tenant, |axum::extract::Extension(id)| id)
    }
}

/// Canonical cache namespace string for an isolated, unmapped tenant id.
/// Prefixed distinctly from [`canonical_shared_scope`] so an unmapped tenant id can never collide
/// with an explicitly configured trusted shared-namespace label.
pub(crate) fn canonical_tenant_scope(tenant_id: &str) -> String {
    format!("tenant:{tenant_id}")
}

/// Canonical cache namespace string for an explicitly configured trusted shared namespace.
pub(crate) fn canonical_shared_scope(namespace: &str) -> String {
    format!("shared:{namespace}")
}

#[derive(Clone)]
struct TenantKey {
    tenant: TenantId,
    secret: Vec<u8>,
}

/// Constant-time API key table mapping bearer/API credentials to [`TenantId`] and resolving each
/// tenant to an isolated or explicitly configured trusted shared namespace scope.
#[derive(Clone)]
pub(crate) struct KeyTable {
    entries: Vec<TenantKey>,
    trusted_namespaces: std::collections::HashMap<String, String>,
}

impl KeyTable {
    /// Single-key table matching the primary API key as [`TenantId::default_tenant`].
    pub(crate) fn single(primary_key: &[u8]) -> Self {
        Self {
            entries: vec![TenantKey {
                tenant: TenantId::default_tenant(),
                secret: primary_key.to_vec(),
            }],
            trusted_namespaces: std::collections::HashMap::new(),
        }
    }

    /// Adds additional `(tenant_id, secret)` entries while keeping the primary key.
    pub(crate) fn with_tenants(mut self, extra: Vec<(String, String)>) -> Self {
        for (tenant, secret) in extra {
            self.entries.push(TenantKey {
                tenant: TenantId::new(tenant),
                secret: secret.into_bytes(),
            });
        }
        self
    }

    /// Attaches explicit `tenant_id -> shared_namespace` mappings. Empty tenant ids
    /// or empty namespace labels are ignored cleanly here (checked at config load time
    /// by `Config::collect_check_errors`).
    pub(crate) fn with_trusted_namespaces<I, K, V>(mut self, mapping: I) -> Self
    where
        I: IntoIterator<Item = (K, V)>,
        K: Into<String>,
        V: Into<String>,
    {
        for (tenant, namespace) in mapping {
            let tenant = tenant.into();
            let namespace = namespace.into();
            if !tenant.is_empty() && !namespace.is_empty() {
                self.trusted_namespaces.insert(tenant, namespace);
            }
        }
        self
    }

    /// Resolves `tenant` into its canonical cache namespace label (`shared:<ns>` for a tenant
    /// mapped to an explicit trusted namespace, otherwise `tenant:<id>`).
    pub(crate) fn resolve_namespace(&self, tenant: &TenantId) -> String {
        match self.trusted_namespaces.get(tenant.as_str()) {
            Some(ns) if !ns.is_empty() => canonical_shared_scope(ns),
            _ => canonical_tenant_scope(tenant.as_str()),
        }
    }

    /// Evaluates every configured key in constant time without short-circuiting.
    /// Empty configured secrets never match.
    pub(crate) fn authenticate_token(&self, token: &[u8]) -> Result<TenantId, ServerError> {
        let mut matched: Option<TenantId> = None;
        for entry in &self.entries {
            let ok = !entry.secret.is_empty() && constant_time_eq(token, &entry.secret);
            if ok && matched.is_none() {
                matched = Some(entry.tenant.clone());
            }
        }
        matched.ok_or(ServerError::Unauthorized)
    }
}

/// Extracts and checks an `Authorization: Bearer <token>` credential against `keys`.
pub(crate) fn authenticate_bearer(
    headers: &HeaderMap,
    keys: &KeyTable,
) -> Result<TenantId, ServerError> {
    let value = headers
        .get(header::AUTHORIZATION)
        .and_then(|value| value.to_str().ok())
        .ok_or(ServerError::Unauthorized)?;
    let (scheme, token) = value.split_once(' ').ok_or(ServerError::Unauthorized)?;
    if scheme.eq_ignore_ascii_case("bearer") {
        keys.authenticate_token(token.as_bytes())
    } else {
        Err(ServerError::Unauthorized)
    }
}

/// Authenticates `/v1/messages` routes via `x-api-key` or `Authorization: Bearer`.
/// A set `x-api-key` must match with no fallback to bearer.
pub(crate) fn authenticate_messages(
    headers: &HeaderMap,
    keys: &KeyTable,
) -> Result<TenantId, ServerError> {
    let api_keys = headers.get_all("x-api-key");
    if api_keys.iter().count() > 1 {
        return Err(ServerError::Unauthorized);
    }
    if let Some(value) = api_keys.iter().next() {
        return match value.to_str() {
            Ok(value) => keys.authenticate_token(value.as_bytes()),
            Err(_) => Err(ServerError::Unauthorized),
        };
    }
    authenticate_bearer(headers, keys)
}

/// An empty key rejects every request, so a misconfigured server never runs open.
#[cfg(test)]
pub(crate) fn check_bearer(headers: &HeaderMap, key: &[u8]) -> Result<(), ServerError> {
    authenticate_bearer(headers, &KeyTable::single(key)).map(|_| ())
}

/// Accepts `/v1/messages`: `x-api-key: <key>` (the Anthropic client header) or the `Authorization`
/// bearer form. A set `x-api-key` must match, including one that is not valid header text or one of
/// several. A client that sends both uses one credential, so there is no fallback to the bearer
/// form. An empty key rejects every request.
#[cfg(test)]
pub(crate) fn check_messages(headers: &HeaderMap, key: &[u8]) -> Result<(), ServerError> {
    authenticate_messages(headers, &KeyTable::single(key)).map(|_| ())
}

/// Compares two byte strings without an early exit on the first difference.
/// A length difference counts as a difference.
pub(crate) fn constant_time_eq(left: &[u8], right: &[u8]) -> bool {
    let mut difference = left.len() ^ right.len();
    for index in 0..left.len().max(right.len()) {
        let a = left.get(index).copied().unwrap_or(0);
        let b = right.get(index).copied().unwrap_or(0);
        difference |= usize::from(a ^ b);
    }
    difference == 0
}

#[cfg(test)]
mod tests {
    use super::{api_key_required, check_bearer, check_messages, constant_time_eq};
    use crate::server::error::ServerError;
    use axum::http::{HeaderMap, HeaderValue, header};

    #[test]
    fn the_key_requirement_is_off_unless_the_variable_enables_it() {
        let absent = std::env::VarError::NotPresent;
        let of = |value: Option<&str>| {
            api_key_required(&|_| value.map(str::to_string).ok_or_else(|| absent.clone()))
                .expect("a recognized value")
        };
        assert!(!of(None), "an absent variable needs no credential");
        assert!(!of(Some("")), "an empty variable needs no credential");
        assert!(!of(Some("0")) && !of(Some("off")) && !of(Some("FALSE")));
        assert!(of(Some("1")) && of(Some("true")) && of(Some(" On ")));
        for typo in ["yes", "enabled", "2"] {
            assert!(
                api_key_required(&|_| Ok(typo.to_string())).is_err(),
                "{typo}"
            );
        }
        #[cfg(unix)]
        {
            use std::os::unix::ffi::OsStringExt;
            let raw = std::ffi::OsString::from_vec(vec![b'1', 0xff]);
            assert!(
                api_key_required(&|_| Err(std::env::VarError::NotUnicode(raw.clone()))).is_err(),
                "a value that is not UTF-8 stops startup"
            );
        }
    }

    #[test]
    fn an_empty_configured_key_rejects_every_x_api_key_value() {
        let mut empty = HeaderMap::new();
        empty.insert("x-api-key", HeaderValue::from_static(""));
        assert!(matches!(
            check_messages(&empty, b""),
            Err(ServerError::Unauthorized)
        ));
        let mut wrong = HeaderMap::new();
        wrong.insert("x-api-key", HeaderValue::from_static("sentinel"));
        assert!(matches!(
            check_messages(&wrong, b""),
            Err(ServerError::Unauthorized)
        ));
    }

    fn headers(authorization: Option<&str>) -> HeaderMap {
        let mut map = HeaderMap::new();
        if let Some(value) = authorization {
            map.insert(
                header::AUTHORIZATION,
                HeaderValue::from_str(value).expect("header value"),
            );
        }
        map
    }

    #[test]
    fn the_configured_key_passes() {
        assert_eq!(
            check_bearer(&headers(Some("Bearer sk-local")), b"sk-local"),
            Ok(())
        );
    }

    #[test]
    fn the_messages_route_accepts_the_api_key_header() {
        let mut map = headers(None);
        map.insert(
            "x-api-key",
            HeaderValue::from_str("sk-local").expect("header value"),
        );
        assert_eq!(check_messages(&map, b"sk-local"), Ok(()));
    }

    #[test]
    fn the_messages_route_accepts_the_bearer_form() {
        assert_eq!(
            check_messages(&headers(Some("Bearer sk-local")), b"sk-local"),
            Ok(())
        );
    }

    #[test]
    fn a_wrong_api_key_header_is_unauthorized_without_bearer_fallback() {
        let mut map = headers(Some("Bearer sk-local"));
        map.insert(
            "x-api-key",
            HeaderValue::from_str("sk-other").expect("header value"),
        );
        assert_eq!(
            check_messages(&map, b"sk-local"),
            Err(ServerError::Unauthorized)
        );
    }

    #[test]
    fn the_messages_route_rejects_without_credentials() {
        assert_eq!(
            check_messages(&headers(None), b"sk-local"),
            Err(ServerError::Unauthorized)
        );
    }

    #[test]
    fn an_api_key_that_is_not_header_text_is_unauthorized() {
        let mut map = headers(Some("Bearer sk-local"));
        map.insert(
            "x-api-key",
            HeaderValue::from_bytes(&[0xff, 0xfe]).expect("opaque header value"),
        );
        assert_eq!(
            check_messages(&map, b"sk-local"),
            Err(ServerError::Unauthorized)
        );
    }

    #[test]
    fn two_api_key_headers_are_unauthorized() {
        let mut map = headers(None);
        map.append(
            "x-api-key",
            HeaderValue::from_str("sk-local").expect("header value"),
        );
        map.append(
            "x-api-key",
            HeaderValue::from_str("sk-local").expect("header value"),
        );
        assert_eq!(
            check_messages(&map, b"sk-local"),
            Err(ServerError::Unauthorized)
        );
    }

    #[test]
    fn the_scheme_name_ignores_case() {
        assert_eq!(
            check_bearer(&headers(Some("bearer sk-local")), b"sk-local"),
            Ok(())
        );
    }

    #[test]
    fn a_missing_header_is_unauthorized() {
        assert_eq!(
            check_bearer(&headers(None), b"sk-local"),
            Err(ServerError::Unauthorized)
        );
    }

    #[test]
    fn a_wrong_token_is_unauthorized() {
        assert_eq!(
            check_bearer(&headers(Some("Bearer sk-other")), b"sk-local"),
            Err(ServerError::Unauthorized)
        );
    }

    #[test]
    fn another_scheme_with_the_right_token_is_unauthorized() {
        assert_eq!(
            check_bearer(&headers(Some("Basic sk-local")), b"sk-local"),
            Err(ServerError::Unauthorized)
        );
    }

    #[test]
    fn a_header_without_a_space_is_unauthorized() {
        assert_eq!(
            check_bearer(&headers(Some("sk-local")), b"sk-local"),
            Err(ServerError::Unauthorized)
        );
    }

    #[test]
    fn an_empty_key_rejects_an_empty_token() {
        assert_eq!(
            check_bearer(&headers(Some("Bearer ")), b""),
            Err(ServerError::Unauthorized)
        );
    }

    #[test]
    fn equal_strings_compare_equal() {
        assert!(constant_time_eq(b"abc", b"abc"));
        assert!(constant_time_eq(b"", b""));
    }

    #[test]
    fn a_difference_in_the_last_byte_is_found() {
        assert!(!constant_time_eq(b"abc", b"abd"));
    }

    #[test]
    fn a_difference_in_the_first_byte_is_found() {
        assert!(!constant_time_eq(b"xbc", b"abc"));
    }

    #[test]
    fn a_zero_padded_string_differs_from_the_original() {
        assert!(!constant_time_eq(b"ab", b"ab\0"));
        assert!(!constant_time_eq(b"ab\0", b"ab"));
    }

    #[test]
    fn key_table_resolves_primary_and_tenant_identities() {
        use super::{KeyTable, TenantId, authenticate_bearer, authenticate_messages};
        let keys = KeyTable::single(b"sk-primary").with_tenants(vec![
            ("alpha".to_owned(), "sk-alpha".to_owned()),
            ("beta".to_owned(), "sk-beta".to_owned()),
            ("empty".to_owned(), String::new()),
        ]);
        assert_eq!(
            authenticate_bearer(&headers(Some("Bearer sk-primary")), &keys),
            Ok(TenantId::default_tenant())
        );
        assert_eq!(
            authenticate_bearer(&headers(Some("Bearer sk-alpha")), &keys),
            Ok(TenantId::new("alpha"))
        );
        assert_eq!(
            authenticate_bearer(&headers(Some("Bearer sk-beta")), &keys),
            Ok(TenantId::new("beta"))
        );
        assert_eq!(
            authenticate_bearer(&headers(Some("Bearer ")), &keys),
            Err(ServerError::Unauthorized)
        );
        assert_eq!(
            authenticate_bearer(&headers(Some("Bearer sk-unknown")), &keys),
            Err(ServerError::Unauthorized)
        );
        let mut msg = HeaderMap::new();
        msg.insert("x-api-key", HeaderValue::from_static("sk-beta"));
        assert_eq!(
            authenticate_messages(&msg, &keys),
            Ok(TenantId::new("beta"))
        );
    }

    #[test]
    fn trusted_namespace_mapping_shares_explicit_team_and_isolates_unmapped() {
        use super::{KeyTable, TenantId};
        let keys = KeyTable::single(b"sk-primary")
            .with_tenants(vec![
                ("alpha".to_owned(), "sk-alpha".to_owned()),
                ("beta".to_owned(), "sk-beta".to_owned()),
                ("gamma".to_owned(), "sk-gamma".to_owned()),
                ("team".to_owned(), "sk-team".to_owned()),
                ("shared:team".to_owned(), "sk-literal".to_owned()),
            ])
            .with_trusted_namespaces([("alpha", "team"), ("gamma", "team")]);
        let ns_default = keys.resolve_namespace(&TenantId::default_tenant());
        let ns_alpha = keys.resolve_namespace(&TenantId::new("alpha"));
        let ns_beta = keys.resolve_namespace(&TenantId::new("beta"));
        let ns_gamma = keys.resolve_namespace(&TenantId::new("gamma"));
        let ns_team = keys.resolve_namespace(&TenantId::new("team"));
        let ns_literal = keys.resolve_namespace(&TenantId::new("shared:team"));

        assert_eq!(ns_alpha, ns_gamma);
        assert_ne!(ns_alpha, ns_beta);
        assert_ne!(ns_alpha, ns_default);
        assert_ne!(ns_beta, ns_default);
        // Unmapped tenants named "team" or "shared:team" must never alias the trusted namespace.
        assert_ne!(ns_team, ns_alpha);
        assert_ne!(ns_literal, ns_alpha);
    }

    #[test]
    fn the_fetch_site_header_identifies_a_page_on_another_origin() {
        use super::is_cross_site_browser_request;
        let mut headers = HeaderMap::new();
        assert!(!is_cross_site_browser_request(&headers));
        for served in ["same-origin", "none"] {
            headers.insert("sec-fetch-site", HeaderValue::from_static(served));
            assert!(!is_cross_site_browser_request(&headers), "{served}");
        }
        for other in ["cross-site", "same-site", "", "Same-Origin"] {
            headers.insert("sec-fetch-site", HeaderValue::from_static(other));
            assert!(is_cross_site_browser_request(&headers), "{other}");
        }
        headers.insert(
            "sec-fetch-site",
            HeaderValue::from_bytes(&[0xff]).expect("header value"),
        );
        assert!(is_cross_site_browser_request(&headers));
        headers.append("sec-fetch-site", HeaderValue::from_static("same-origin"));
        headers.append("sec-fetch-site", HeaderValue::from_static("cross-site"));
        assert!(is_cross_site_browser_request(&headers));
    }

    #[test]
    fn host_and_origin_must_name_a_loopback_authority() {
        use super::has_non_loopback_authority;
        use axum::http::header::{HOST, ORIGIN};
        let mut headers = HeaderMap::new();
        assert!(!has_non_loopback_authority(&headers));
        for allowed in ["127.0.0.1:18791", "localhost:18791", "[::1]:18791"] {
            headers.insert(HOST, HeaderValue::from_static(allowed));
            assert!(!has_non_loopback_authority(&headers), "{allowed}");
        }
        for denied in ["evil.example", "127.0.0.1.evil.example:18791", ""] {
            headers.insert(HOST, HeaderValue::from_static(denied));
            assert!(has_non_loopback_authority(&headers), "{denied}");
        }
        headers.remove(HOST);
        headers.insert(ORIGIN, HeaderValue::from_static("http://127.0.0.1:5173"));
        assert!(!has_non_loopback_authority(&headers));
        headers.insert(ORIGIN, HeaderValue::from_static("http://evil.example"));
        assert!(has_non_loopback_authority(&headers));
        headers.insert(ORIGIN, HeaderValue::from_static("null"));
        assert!(has_non_loopback_authority(&headers));
        headers.insert(ORIGIN, HeaderValue::from_static("https://[::1]:5173"));
        assert!(!has_non_loopback_authority(&headers));
        headers.insert(HOST, HeaderValue::from_static("LOCALHOST:18791"));
        assert!(!has_non_loopback_authority(&headers));
        headers.append(HOST, HeaderValue::from_static("evil.example"));
        assert!(has_non_loopback_authority(&headers));
        headers.remove(HOST);
        headers.append(ORIGIN, HeaderValue::from_static("http://127.0.0.1:5173"));
        headers.append(ORIGIN, HeaderValue::from_static("http://evil.example"));
        assert!(has_non_loopback_authority(&headers));
        headers.insert(
            ORIGIN,
            HeaderValue::from_bytes(&[0xff]).expect("header value"),
        );
        assert!(has_non_loopback_authority(&headers));
    }

    #[test]
    fn the_keyless_refusal_requires_fetch_metadata_headers() {
        use super::is_keyless_browser_refusal;
        use axum::http::header::{HOST, ORIGIN};
        let mut headers = HeaderMap::new();
        // Non-browser clients omit Sec-Fetch-Site and may send a synthetic Host on loopback.
        headers.insert(HOST, HeaderValue::from_static("t"));
        assert!(!is_keyless_browser_refusal(&headers));
        headers.insert(ORIGIN, HeaderValue::from_static("http://evil.example"));
        assert!(!is_keyless_browser_refusal(&headers));
        // A browser sends Sec-Fetch-Site. DNS rebinding then fails on the non-loopback Host.
        headers.insert("sec-fetch-site", HeaderValue::from_static("same-origin"));
        assert!(is_keyless_browser_refusal(&headers));
        headers.insert(HOST, HeaderValue::from_static("127.0.0.1:18791"));
        assert!(is_keyless_browser_refusal(&headers));
        headers.remove(ORIGIN);
        assert!(!is_keyless_browser_refusal(&headers));
        headers.insert("sec-fetch-site", HeaderValue::from_static("cross-site"));
        assert!(is_keyless_browser_refusal(&headers));
    }
}
