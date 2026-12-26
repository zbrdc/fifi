//! Property-based qualification harness (P0).
//!
//! The harness is compiled only for `cfg(test)`. It drives production handles with
//! generated operation sequences. It compares the result after every operation with an
//! independent reference model and reduces any failure to a literal replayable sequence.
//! Nothing here changes production policy, capacity arithmetic, or admission behavior.

pub(crate) mod c5_attachment;
mod cow_kv_accounting;
pub(crate) mod digest;
mod executor_forwarding;
mod kvq_pack;
pub(crate) mod model;
mod prefix_index;
pub(crate) mod report;
mod sampler_determinism;
pub(crate) mod shrink;

#[cfg(feature = "native-cuda")]
mod nvfp4_down_coop;
mod reconciliation;
mod resource_ledger;
mod selfcheck;
mod storage_budget;
mod tier_plan;
