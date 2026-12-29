//! Shared request and response payloads for classifier-style decision engines.
//!
//! A decision job carries the raw JSON request object and returns the rendered
//! JSON response body alongside the total input tokens processed across all
//! questions. The executor runs through the standard worker queue so admission,
//! cancellation, tenant scoping, and request logging stay shared with generation.

use crate::EngError;
use crate::family::mem::resource_ledger::ResourceLedger;
use serde_json::Value;
use std::sync::{Arc, atomic::AtomicBool};

/// One decision request submitted through `POST /v1/decision`.
#[derive(Clone, Debug)]
pub(crate) struct DecisionRequest {
    pub(crate) payload: Value,
}

/// The rendered JSON reply and token count returned by a decision executor.
#[derive(Clone, Debug)]
pub struct DecisionOutput {
    pub body: Value,
    pub input_tokens: u32,
}

/// Stateless pre-admission schema validator run on the HTTP thread before queueing.
pub(crate) type DecisionValidator =
    Arc<dyn Fn(&DecisionRequest) -> Result<(), EngError> + Send + Sync>;

/// Backend contract wrapped by `executor::DecisionAdapter` for `POST /v1/decision`.
/// Engine runners live on a single worker thread so `Send` is not required.
pub(crate) trait DecisionRunner: 'static {
    /// Returns an optional `Send + Sync` payload validator executed before queue admission.
    fn decision_validator(&self) -> Option<DecisionValidator> {
        None
    }

    fn run_decision(
        &mut self,
        request: &DecisionRequest,
        cancel: &AtomicBool,
    ) -> Result<Option<DecisionOutput>, EngError>;

    fn resource_ledger_arc(&self) -> Option<Arc<ResourceLedger>> {
        None
    }
}
