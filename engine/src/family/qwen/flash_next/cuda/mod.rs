//! The Qwen3.8 Flash-Next CUDA path (`docs/plans/flash-next-cuda.md`).
//!
//! - Loading: `load` (the trunk tensors from the pack walk) and the host feeds `embedding`,
//!   `ple_feed`, `feeds`, `pack_feeds` and `stream_io`.
//! - State: `state` and `step_plan` (the device state and the decode arena plan).
//! - Expert placement: `bank` (device slots, pinned host store and the slot policy), `bank_source`
//!   (the records from the pack) and `moe_block` (the MoE block split over the bank).
//! - The decode step: `step`, `mixer`, `driver`, `executor`, `device` and `start`.
//!
//! Each module's own header says what it does.

mod bank;
// The resume switch: INFERENCE_FLASH_NEXT_PREFIX_RESUME, read once, strict spelling. It rides
// the driver's cfg: the switch only matters where a driver can be built.
#[cfg(any(test, all(feature = "native-cuda", target_os = "linux")))]
pub(super) mod resume;

// The pack reader exists where the pack files do (`load::pack_files`): tests and native-cuda Linux.
#[cfg(test)]
mod bank_pick_golden_host_tests;
#[cfg(any(test, all(feature = "native-cuda", target_os = "linux")))]
mod bank_source;
#[cfg(test)]
mod bank_source_tests;
#[cfg(test)]
mod bank_tests;
#[cfg(any(test, all(feature = "native-cuda", target_os = "linux")))]
mod disk_prefetch;
#[cfg(test)]
mod driver_glue_tests;
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
pub(in crate::family::qwen::flash_next) mod gguf_device;
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
pub(in crate::family::qwen::flash_next) mod gguf_moe;
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
pub(in crate::family::qwen::flash_next) mod gguf_stream;
mod moe_block;
#[cfg(all(test, feature = "native-cuda", target_os = "linux"))]
mod moe_block_device_tests;
#[cfg(test)]
mod moe_block_tests;
mod prefill_adapter;
#[cfg(test)]
mod prefill_adapter_host_tests;
mod prefill_ring;
#[cfg(all(test, feature = "native-cuda", target_os = "linux"))]
mod prefill_ring_device_tests;
#[cfg(test)]
mod prefill_ring_tests;
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
mod router_proxy;
#[cfg(any(test, all(feature = "native-cuda", target_os = "linux")))]
#[cfg(test)]
#[cfg(all(test, feature = "native-cuda", target_os = "linux"))]
mod rung_device_tests;
#[cfg(any(test, all(feature = "native-cuda", target_os = "linux")))]
mod victim_cache;
// S3: the state and decode arena plans size device memory with the kernel wrappers, so they build
// with the native CUDA backend only. Staged: the decode step (S4) is the first caller.
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
#[cfg_attr(
    not(test),
    allow(dead_code, reason = "staged for the decode step (S4)")
)]
mod state;
#[cfg(all(test, feature = "native-cuda", target_os = "linux"))]
mod state_device_tests;
#[cfg(all(test, feature = "native-cuda", target_os = "linux"))]
mod state_tests;
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
#[cfg_attr(
    not(test),
    allow(dead_code, reason = "staged for the decode step (S4)")
)]
mod step_plan;

/// Size the exact aligned single-row GGUF owner arena, without allocating it.
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
pub(super) fn gguf_decode_arena_bytes(
    shape: &super::step::ModelShape,
    kinds: &[bool],
    positions: usize,
    sm_count: u32,
    max_k: usize,
) -> Result<u64, crate::EngError> {
    let geometry = state::FlashGeometry::new(shape, kinds)?;
    let plan = step_plan::StepPlan::gguf_decode(
        &geometry,
        positions,
        &step_plan::StepOptions::for_sm_count(sm_count),
        max_k,
    )?;
    u64::try_from(plan.arena_bytes())
        .map_err(|_| crate::EngError::MemoryPlan("GGUF decode arena size overflows".into()))
}

#[cfg(all(test, feature = "native-cuda", target_os = "linux"))]
mod step_plan_hazard_tests;
#[cfg(all(test, feature = "native-cuda", target_os = "linux"))]
mod step_plan_tests;
// The trunk list needs the pack walk (`load::exl3_pack`), which exists in tests and on native-cuda
// Linux.
#[cfg(any(test, all(feature = "native-cuda", target_os = "linux")))]
mod embedding;
#[cfg(any(test, all(feature = "native-cuda", target_os = "linux")))]
mod feeds;
#[cfg(any(test, all(feature = "native-cuda", target_os = "linux")))]
pub(super) mod load;
#[cfg(test)]
mod load_tests;
#[cfg(any(test, all(feature = "native-cuda", target_os = "linux")))]
pub(in crate::family::qwen::flash_next) mod ple_feed;
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
mod stream_io;

#[cfg(test)]
mod testkit {
    //! An in-memory safetensors checkpoint for the host tests of the feeds.

    use crate::weights::{ShardIo, StreamedCheckpoint};

    /// One shard holding `(name, dtype, shape, bytes)` tensors.
    pub(super) fn checkpoint(tensors: &[(&str, &str, Vec<u32>, Vec<u8>)]) -> StreamedCheckpoint {
        let mut header = serde_json::Map::new();
        let mut payload = Vec::new();
        let mut index = serde_json::Map::new();
        for (name, dtype, shape, bytes) in tensors {
            let start = payload.len();
            payload.extend_from_slice(bytes);
            header.insert(
                name.to_string(),
                serde_json::json!({"dtype": dtype, "shape": shape, "data_offsets": [start, payload.len()]}),
            );
            index.insert(name.to_string(), serde_json::json!("m.safetensors"));
        }
        let header = serde_json::to_vec(&header).unwrap();
        let mut file = (header.len() as u64).to_le_bytes().to_vec();
        file.extend_from_slice(&header);
        file.extend_from_slice(&payload);
        let index = serde_json::to_vec(&serde_json::json!({"weight_map": index})).unwrap();
        let len = file.len() as u64;
        let reader: Box<dyn ShardIo + Send> = Box::new(std::io::Cursor::new(file));
        StreamedCheckpoint::open(
            &index,
            vec![("m.safetensors".to_string(), reader, len)],
            1 << 20,
        )
        .unwrap()
    }
}

// The decode step of the opt-in GGUF serving path. It needs the state and step plans, so it
// builds with the native CUDA backend only. Staged: the executor is the first caller. It is
// `staged_moe` because main's own `gguf_moe` (the native MoE block over resident experts) has
// the name the PR gives this module.
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
mod staged_moe;
// The token driver's card device over the GGUF step (the opt-in GGUF serving path).
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
mod gguf_shared;
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
mod staged_device;
// The executor build of that path on the engine thread; `load::gguf::start` spawns it.
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
pub(in crate::family::qwen::flash_next) mod gguf_start;
/// The pack start's one-engine flag, which the GGUF start's engine thread takes as well.
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
pub(in crate::family::qwen::flash_next) use start::BuildGuard;
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
mod mixer;
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
mod step;
#[cfg(all(test, feature = "native-cuda", target_os = "linux"))]
mod step_tests;

// The token driver and the executor on top of it. The driver runs against fakes in host tests;
// the card implementations and the engine start need the native CUDA backend.
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
mod device;
#[cfg(any(test, all(feature = "native-cuda", target_os = "linux")))]
#[cfg_attr(not(test), allow(dead_code, reason = "staged for the engine start"))]
pub(in crate::family::qwen::flash_next) mod driver;
#[cfg(all(test, feature = "native-cuda", target_os = "linux"))]
mod driver_device_tests;
#[cfg(any(test, all(feature = "native-cuda", target_os = "linux")))]
#[cfg_attr(not(test), allow(dead_code, reason = "staged for the engine start"))]
pub(in crate::family::qwen::flash_next) mod executor;
#[cfg(any(test, all(feature = "native-cuda", target_os = "linux")))]
#[cfg_attr(not(test), allow(dead_code, reason = "staged for the engine start"))]
pub(in crate::family::qwen::flash_next) mod pack_feeds;
/// The phases of the decode token for the shared phase clock (the profile switch).
#[cfg(any(test, all(feature = "native-cuda", target_os = "linux")))]
#[cfg_attr(
    not(feature = "native-cuda"),
    allow(
        dead_code,
        reason = "the phase names are read by the CUDA device that owns the clock"
    )
)]
pub(in crate::family::qwen::flash_next) mod phases;
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
pub(in crate::family::qwen::flash_next) mod start;
