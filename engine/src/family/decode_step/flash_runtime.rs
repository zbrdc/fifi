//! Runtime guard and host-feed threading helpers shared across Flash-Next CUDA starts.

use std::sync::atomic::{AtomicBool, Ordering};

use crate::EngError;

/// Worker threads for reading and decoding the per-token n-gram rows on the host.
/// `INFERENCE_FLASH_NEXT_PLE_THREADS` overrides the default (`8`, clamped `1..=128`).
pub(in crate::family) fn ple_threads() -> usize {
    std::env::var("INFERENCE_FLASH_NEXT_PLE_THREADS")
        .ok()
        .and_then(|text| text.parse::<usize>().ok())
        .map(|n| n.clamp(1, 128))
        .unwrap_or(8)
}

static CUDA_ENGINE_BUILT: AtomicBool = AtomicBool::new(false);

fn already_built() -> EngError {
    EngError::BadRequest(
        "engine config: the Flash-Next CUDA backend builds one engine per process: its weights are leaked for the process lifetime; configure a single qwen3_8_flash_next entry and restart the process to reload"
            .to_string(),
    )
}

/// Takes the one-engine process guard. The drop releases the guard, except for a guard committed
/// after the first leak.
pub(in crate::family) struct BuildGuard {
    committed: bool,
}

impl BuildGuard {
    pub(in crate::family) fn acquire() -> Result<Self, EngError> {
        CUDA_ENGINE_BUILT
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .map_err(|_| already_built())?;
        Ok(Self { committed: false })
    }

    pub(in crate::family) fn commit(&mut self) {
        self.committed = true;
    }
}

impl Drop for BuildGuard {
    fn drop(&mut self) {
        if !self.committed {
            CUDA_ENGINE_BUILT.store(false, Ordering::Release);
        }
    }
}
