//! The Qwen3.8 Flash-Next CUDA GGUF path.
//!
//! - Loading & feeds: `embedding`, `ple_feed`, `feeds`, `pack_feeds`, `stream_io`, `load::gguf`.
//! - State: `state` and `step_plan` (the device state and the decode arena plan).
//! - The decode step: `step`, `mixer`, `staged_moe`, `gguf_moe`, `gguf_stream`, `gguf_device`,
//!   `staged_device`, `gguf_start`, `driver`, `executor`, `decode_misses`.

// The resume switch: INFERENCE_FLASH_NEXT_PREFIX_RESUME, read once, strict spelling. It rides
// the driver's cfg: the switch only matters where a driver can be built.
#[cfg(any(test, all(feature = "native-cuda", target_os = "linux")))]
pub(super) mod resume;

#[cfg(test)]
mod bank_pick_golden_host_tests;
#[cfg(any(test, all(feature = "native-cuda", target_os = "linux")))]
mod decode_misses;
#[cfg(test)]
mod driver_glue_tests;
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
pub(in crate::family::qwen::flash_next) mod gguf_device;
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
pub(in crate::family::qwen::flash_next) mod gguf_moe;
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
pub(in crate::family::qwen::flash_next) mod gguf_stream;
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
mod router_proxy;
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
    gguf_decode_arena_bytes_rows(shape, kinds, positions, sm_count, max_k, 1)
}

/// Size the exact aligned GGUF owner arena for a `rows`-row decode step, without allocating it.
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
pub(super) fn gguf_decode_arena_bytes_rows(
    shape: &super::step::ModelShape,
    kinds: &[bool],
    positions: usize,
    sm_count: u32,
    max_k: usize,
    rows: usize,
) -> Result<u64, crate::EngError> {
    let geometry = state::FlashGeometry::new(shape, kinds)?;
    let plan = step_plan::StepPlan::gguf_decode_rows(
        &geometry,
        rows,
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
// The trunk & PLE host feeds for GGUF decode and host unit tests.
#[cfg(any(test, all(feature = "native-cuda", target_os = "linux")))]
mod embedding;
#[cfg(any(test, all(feature = "native-cuda", target_os = "linux")))]
mod feeds;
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
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
mod mixer;
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
mod step;
#[cfg(all(test, feature = "native-cuda", target_os = "linux"))]
mod step_tests;

// The token driver and the executor on top of it. The driver runs against fakes in host tests;
// the card implementations and the engine start need the native CUDA backend.
#[cfg(any(test, all(feature = "native-cuda", target_os = "linux")))]
#[cfg_attr(not(test), allow(dead_code, reason = "staged for the engine start"))]
pub(in crate::family::qwen::flash_next) mod driver;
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
