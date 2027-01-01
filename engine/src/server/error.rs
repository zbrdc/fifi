//! The table "Error codes" in the server design is normative.

use super::wire::Usage;
use crate::EngError;
use axum::Json;
use axum::http::{StatusCode, header};
use axum::response::{IntoResponse, Response};
use serde_json::{Value, json};

/// The only message that a `Backend` failure shows to a client.
pub(crate) const BACKEND_MESSAGE: &str = "Model execution failed.";

/// A failure that a route returns or that a stream reports after its headers.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum ServerError {
    Eng(EngError),
    /// The bearer credential is missing or wrong.
    Unauthorized,
    /// The server needs no credential, and the request comes from a page on another origin.
    Forbidden,
    /// The requested engine, model, session, or route does not exist.
    NotFound(String),
    /// The bounded queue or the engine state refuses the job.
    Overloaded(String),
    /// SLO admission or queue-head deadline shed the job with a Retry-After hint.
    OverloadedRetry {
        message: String,
        retry_after_secs: u64,
    },
}

impl From<EngError> for ServerError {
    fn from(error: EngError) -> Self {
        ServerError::Eng(error)
    }
}

impl ServerError {
    pub(crate) fn status(&self) -> StatusCode {
        match self {
            ServerError::Eng(EngError::BadRequest(_)) => StatusCode::BAD_REQUEST,
            ServerError::Eng(EngError::MemoryPlan(_) | EngError::ContextLimit(_)) => {
                StatusCode::CONFLICT
            }
            // OpenAI-style clients recognize the 400 context_length_exceeded
            // form; this is a request property, not a conflict.
            ServerError::Eng(EngError::PromptTooLong { .. }) => StatusCode::BAD_REQUEST,
            ServerError::Eng(EngError::Checkpoint(_)) => StatusCode::UNPROCESSABLE_ENTITY,
            ServerError::Eng(EngError::ModelOutput(_)) => StatusCode::INTERNAL_SERVER_ERROR,
            ServerError::Eng(EngError::Backend { .. }) => StatusCode::INTERNAL_SERVER_ERROR,
            ServerError::Unauthorized => StatusCode::UNAUTHORIZED,
            ServerError::Forbidden => StatusCode::FORBIDDEN,
            ServerError::NotFound(_) => StatusCode::NOT_FOUND,
            ServerError::Overloaded(_) | ServerError::OverloadedRetry { .. } => {
                StatusCode::SERVICE_UNAVAILABLE
            }
        }
    }

    pub(crate) fn code(&self) -> &'static str {
        match self {
            ServerError::Eng(error) => error.code(),
            ServerError::Unauthorized => "unauthorized",
            ServerError::Forbidden => "forbidden",
            ServerError::NotFound(_) => "not_found",
            ServerError::Overloaded(_) | ServerError::OverloadedRetry { .. } => "overloaded",
        }
    }

    /// Optional `Retry-After` header value in whole seconds for overload responses.
    pub(crate) fn retry_after_secs(&self) -> Option<u64> {
        match self {
            ServerError::OverloadedRetry {
                retry_after_secs, ..
            } => Some((*retry_after_secs).max(1)),
            _ => None,
        }
    }

    /// A `Backend` failure never shows its native diagnostic text.
    pub(crate) fn message(&self) -> String {
        match self {
            ServerError::Eng(EngError::BadRequest(message))
            | ServerError::Eng(EngError::MemoryPlan(message))
            | ServerError::Eng(EngError::ContextLimit(message))
            | ServerError::Eng(EngError::Checkpoint(message))
            | ServerError::NotFound(message)
            | ServerError::Overloaded(message)
            | ServerError::OverloadedRetry { message, .. } => message.clone(),
            ServerError::Eng(EngError::PromptTooLong {
                prompt_tokens,
                limit_tokens,
            }) => EngError::prompt_too_long_message(*prompt_tokens, *limit_tokens),
            ServerError::Eng(EngError::ModelOutput(_)) => BACKEND_MESSAGE.to_string(),
            ServerError::Eng(EngError::Backend { .. }) => BACKEND_MESSAGE.to_string(),
            ServerError::Unauthorized => "missing or invalid bearer token".to_string(),
            ServerError::Forbidden => {
                "a keyless server refuses a request from a page on another origin".to_string()
            }
        }
    }

    /// It also serves as the data of an `event: error`.
    pub(crate) fn body(&self) -> Value {
        json!({"error": {"message": self.message(), "code": self.code()}})
    }

    /// The OpenAI-form error body of a request that had started running: the plain body plus the
    /// work the job had done before it failed. Only the OpenAI-style routes carry the member. The
    /// Anthropic error keeps its exact spec form.
    pub(crate) fn body_with_usage(&self, usage: &Usage) -> Value {
        let mut body = self.body();
        body["usage"] = serde_json::to_value(usage).expect("usage serializes");
        body
    }

    /// Converts an error with partial usage into an HTTP response, preserving any `Retry-After`
    /// (e.g., queue-head SLO deadline expiration).
    pub(crate) fn into_response_with_usage(self, usage: &Usage) -> Response {
        self.log();
        let body = self.body_with_usage(usage);
        if let Some(secs) = self.retry_after_secs() {
            return (
                self.status(),
                [(header::RETRY_AFTER, secs.to_string())],
                Json(body),
            )
                .into_response();
        }
        (self.status(), Json(body)).into_response()
    }

    pub(crate) fn log(&self) {
        if let ServerError::Eng(EngError::Backend { operation, message }) = self {
            eprintln!("backend failure in {operation}: {message}");
        }
        if let ServerError::Eng(EngError::ModelOutput(message)) = self {
            eprintln!("model output failure: {message}");
        }
    }
}

impl IntoResponse for ServerError {
    fn into_response(self) -> Response {
        self.log();
        if let Some(secs) = self.retry_after_secs() {
            return (
                self.status(),
                [(header::RETRY_AFTER, secs.to_string())],
                Json(self.body()),
            )
                .into_response();
        }
        (self.status(), Json(self.body())).into_response()
    }
}

#[cfg(test)]
mod tests {
    use super::{BACKEND_MESSAGE, ServerError};
    use crate::EngError;
    use crate::server::contract::assert_schema;
    use crate::server::contract::matches_schema;
    use crate::server::wire::Usage;
    use axum::http::{StatusCode, header};
    use axum::response::IntoResponse;
    use serde_json::json;

    fn backend() -> ServerError {
        ServerError::Eng(EngError::Backend {
            operation: "qmm",
            message: "Metal command buffer 7 failed".to_string(),
        })
    }

    #[test]
    fn every_variant_maps_to_the_status_and_code_of_the_design_table() {
        let rows = [
            (EngError::BadRequest("m".into()).into(), 400, "bad_request"),
            (ServerError::Unauthorized, 401, "unauthorized"),
            (ServerError::NotFound("m".into()), 404, "not_found"),
            (EngError::MemoryPlan("m".into()).into(), 409, "memory_plan"),
            (
                EngError::ContextLimit("m".into()).into(),
                409,
                "context_limit",
            ),
            (
                EngError::PromptTooLong {
                    prompt_tokens: 118_930,
                    limit_tokens: 110_000,
                }
                .into(),
                400,
                "context_length_exceeded",
            ),
            (
                EngError::Checkpoint("m".into()).into(),
                422,
                "checkpoint_failure",
            ),
            (ServerError::Overloaded("m".into()), 503, "overloaded"),
            (backend(), 500, "backend_error"),
        ];
        for (error, status, code) in rows {
            assert_eq!(error.status().as_u16(), status, "status of {code}");
            assert_eq!(error.code(), code, "code for status {status}");
        }
    }

    #[test]
    fn every_error_body_matches_the_error_schema() {
        let errors = [
            ServerError::from(EngError::BadRequest("max_tokens must be at least 1".into())),
            ServerError::Unauthorized,
            ServerError::NotFound("unknown engine".into()),
            ServerError::from(EngError::MemoryPlan("no room".into())),
            ServerError::from(EngError::ContextLimit("too long".into())),
            ServerError::from(EngError::PromptTooLong {
                prompt_tokens: 118_930,
                limit_tokens: 110_000,
            }),
            ServerError::from(EngError::Checkpoint("bad template".into())),
            ServerError::Overloaded("queue full".into()),
        ];
        for error in errors {
            assert_schema("Error", &error.body());
        }
    }

    #[test]
    fn the_backend_body_matches_the_backend_error_schema_and_hides_the_diagnostic() {
        let body = backend().body();
        assert_schema("BackendError", &body);
        assert_eq!(body["error"]["message"], BACKEND_MESSAGE);
        let text = body.to_string();
        assert!(!text.contains("qmm"), "operation name leaked: {text}");
        assert!(!text.contains("Metal"), "diagnostic text leaked: {text}");
    }

    #[test]
    fn a_body_with_usage_keeps_the_sanitization_and_matches_both_schemas() {
        let error = backend();
        let body = error.body_with_usage(&Usage::new(21, 2, 5));
        assert_schema("Error", &body);
        assert_schema("BackendError", &body);
        assert_eq!(body["usage"]["prompt_tokens"], 21);
        assert_eq!(body["usage"]["completion_tokens"], 2);
        assert_eq!(body["usage"]["total_tokens"], 23);
        let text = body.to_string();
        assert!(!text.contains("qmm"), "operation name leaked: {text}");
        assert!(!text.contains("Metal"), "diagnostic text leaked: {text}");
        // A usage that breaks the contract fails the schema, like any other member.
        let bad = json!({"error": {"message": "x", "code": "bad_request"}, "usage": 5});
        assert!(!matches_schema("Error", &bad));
    }

    #[test]
    fn model_output_is_a_sanitized_internal_error() {
        let error = ServerError::from(EngError::ModelOutput("nonfinite private logits".into()));
        assert_eq!(error.status(), StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(error.code(), "backend_error");
        assert_eq!(error.message(), BACKEND_MESSAGE);
        assert_schema("BackendError", &error.body());
        assert!(!error.body().to_string().contains("private"));
    }

    #[test]
    fn memory_plan_and_context_limit_keep_their_own_messages_and_codes() {
        let memory = ServerError::from(EngError::MemoryPlan("budget 10 used 9".into()));
        let context = ServerError::from(EngError::ContextLimit("prompt 9 limit 8".into()));
        assert_eq!(memory.status(), context.status());
        assert_ne!(memory.code(), context.code());
        assert_eq!(memory.body()["error"]["message"], "budget 10 used 9");
        assert_eq!(context.body()["error"]["message"], "prompt 9 limit 8");
    }

    #[tokio::test]
    async fn a_failure_renders_as_a_json_response_with_its_status() {
        let response = ServerError::NotFound("no engine named e9".into()).into_response();
        assert_eq!(response.status(), StatusCode::NOT_FOUND);
        let content_type = response.headers()[header::CONTENT_TYPE]
            .to_str()
            .expect("header");
        assert_eq!(content_type, "application/json");
        let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .expect("body");
        let parsed: serde_json::Value = serde_json::from_slice(&bytes).expect("json body");
        assert_eq!(
            parsed,
            json!({"error": {"message": "no engine named e9", "code": "not_found"}})
        );
    }

    #[tokio::test]
    async fn overloaded_retry_sets_503_retry_after_and_matches_error_schema() {
        let error = ServerError::OverloadedRetry {
            message: "SLO admission rejected: predicted TTFT 2400 ms exceeds 2000 ms budget; retry after 2s".into(),
            retry_after_secs: 2,
        };
        assert_schema("Error", &error.body());
        assert_eq!(error.code(), "overloaded");
        let response = error.into_response();
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(
            response.headers()[header::RETRY_AFTER]
                .to_str()
                .expect("retry-after header"),
            "2"
        );
    }
}
