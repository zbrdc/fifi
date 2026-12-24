//! Property-based qualification harness (P0).
//!
//! The harness is compiled only for `cfg(test)`. It drives production handles with
//! generated operation sequences. It compares the result after every operation with an
//! independent reference model and reduces any failure to a literal replayable sequence.
//! Nothing here changes production policy, capacity arithmetic, or admission behavior.

pub(crate) mod c5_attachment;
pub(crate) mod digest;
mod executor_forwarding;
pub(crate) mod model;
pub(crate) mod report;
pub(crate) mod shrink;

#[cfg(feature = "native-cuda")]
mod nvfp4_down_coop;
mod reconciliation;
mod resource_ledger;
mod selfcheck;
mod storage_budget;
mod tier_plan;
