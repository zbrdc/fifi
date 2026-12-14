//! The resident Qwen3.6 CUDA decode step: the pure host planning, the state owner, the mixers, the
//! MoE block and the token loop. Chunked prefill has its own plan beside the decode plan.
//!
//! `dims` holds the checked dimensions and the session options; `step_plan` derives the
//! activation tensors of a decode step and their lifetimes; `state_layout` fixes the byte offsets
//! and the element order of the persistent state and words (read its module doc for the layout,
//! its transposes against llama.cpp and the export contract). No model number is written in this
//! module: everything comes from the layout record (`HostShape`), the inventory roles and the
//! kernel wrappers' own size functions.

#[cfg(all(test, feature = "research-activation"))]
mod activation_device_tests;
mod card_attn;
#[cfg(test)]
mod card_attn_device_tests;
mod card_block;
#[cfg(test)]
mod card_block_device_tests;
#[cfg(test)]
mod card_chunk_device_tests;
mod card_expert_timing;
mod card_load;
#[cfg(test)]
mod card_load_tests;
#[cfg(test)]
mod card_moe_device_tests;
mod card_prefill;
mod card_router_trace;
mod card_session;
#[cfg(test)]
mod card_session_device_tests;
mod card_step;
mod card_token;
#[cfg(test)]
mod card_token_device_tests;
mod card_weights;
#[cfg(test)]
mod card_weights_tests;
#[cfg(test)]
mod common_tests;
mod dims;
mod executor;
#[cfg(test)]
mod executor_tests;
pub mod gate;
#[cfg(test)]
mod geometry_tests;
#[cfg(test)]
mod grow_step_device_tests;
#[cfg(test)]
mod kv8_step_device_tests;
#[cfg(test)]
mod kv_bytes_golden_host_tests;
#[cfg(all(test, feature = "native-cuda"))]
mod kv_quality_run;
pub(in crate::family) mod layer_table;
#[cfg(test)]
mod layer_tests;
#[cfg(all(test, feature = "native-cuda"))]
#[path = "m3_run.rs"]
mod m3_run;
mod mixer;
mod mixer_ops;
mod mixer_shapes;
#[cfg(test)]
mod mixer_tests;
pub(in crate::family) mod mixer_weights;
pub(in crate::family) mod moe;
mod multi;
#[cfg(test)]
mod native_device_rig;
#[cfg(test)]
mod native_guard_tests;
#[cfg(test)]
mod native_mixer_device_tests;
#[cfg(test)]
mod native_moe_device_tests;
#[cfg(test)]
mod native_ops_tests;
#[cfg(test)]
mod native_plan_tests;
#[cfg(test)]
mod native_tiered_device_tests;
#[cfg(test)]
mod ops_tests;
#[cfg(test)]
mod paging_bound_tests;
#[cfg(test)]
mod paging_boundary_tests;
#[cfg(test)]
mod paging_capture_tests;
#[cfg(test)]
mod paging_cow_refusal_tests;
#[cfg(test)]
mod paging_cow_tests;
#[cfg(test)]
mod paging_decode_guard_tests;
#[cfg(test)]
mod paging_decode_tests;
#[cfg(test)]
mod paging_pipeline_tests;
#[cfg(all(test, feature = "native-cuda", target_os = "linux"))]
pub(crate) mod paired_fixture;
use crate::family::mem::paging_plan;
#[cfg(test)]
mod paging_plan_tests;
#[cfg(test)]
mod paging_state_tests;
#[cfg(test)]
mod paging_store_tests;
mod pinned;
mod placement;
#[cfg(test)]
mod placement_tests;
mod prefill;
#[cfg(test)]
mod prefill_device_tests;
mod prefill_driver;
#[cfg(test)]
mod prefill_driver_tests;
mod prefill_plan;
#[cfg(test)]
mod prefill_plan_tests;
#[cfg(test)]
mod prefill_step_device_tests;
#[cfg(test)]
mod prefill_tests;
#[cfg(test)]
mod prefix_device_tests;
#[cfg(test)]
mod r5_fmt;
mod resources;
#[cfg(test)]
mod resources_tests;
#[cfg(test)]
mod routed_device_tests;
#[cfg(test)]
mod router_tests;
use crate::family::decode_step::{paging_store, prefix, readback, run_report, state, verdict};
#[cfg(test)]
mod peer_payload_tests;
mod rules;
#[cfg(test)]
mod rules_tests;
mod section_timing;
#[cfg(all(test, feature = "native-cuda"))]
#[path = "section_timing_device_tests.rs"]
mod section_timing_device_tests;
#[cfg(test)]
mod section_timing_tests;
#[cfg(test)]
mod shape_tests;
mod sparse_exec;
#[cfg(test)]
mod sparse_step_device_tests;
pub(crate) mod start;
#[cfg(test)]
mod start_health_tests;
#[cfg(test)]
mod start_pins;
#[cfg(test)]
mod start_tests;
mod step;
mod step_ops;
#[cfg(test)]
mod step_ops_tests;
mod step_plan;
#[cfg(test)]
mod step_tests;
#[cfg(test)]
mod tests;
pub(crate) mod tiered_load;
mod tiered_step;
mod trace;
