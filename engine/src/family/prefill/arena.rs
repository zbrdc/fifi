//! The CUDA arena-fill and chunk-driver primitives of the chunked prefill, shared by every family
//! that arenas prompt chunks (promoted from the first chunked family).
//!
//! [`allocate_zeroed`] creates one arena and optionally scribbles `0xA5` at the golden capture
//! arm's request. It zeroes the whole allocation with one stream-ordered `DeviceBuffer::zero_at`
//! (`cudaMemsetAsync`, zero host staging and zero PCIe transfers). [`zero_spans`] and
//! [`ZERO_CHUNK`] remain for chunked-fill planning tests and the `scribble` sentinel path. The
//! family's test-only I/O counters ride along as [`ArenaHooks`] fn pointers, so no family name
//! travels through here. [`PrefillStep`] is the family-neutral step the shared chunk loop plans
//! and walks.

use crate::{
    EngError,
    kernels::cuda::{ArenaTensor, CudaContext, DeviceArena, DeviceStream},
};

/// Chunk size (`8 MiB`) retained for [`zero_spans`] planning tests and the golden-capture
/// `0xA5` scribble path.
pub(crate) const ZERO_CHUNK: usize = 8 << 20;

/// The spans that cover `[0, total)` exactly once, each `1..=chunk` bytes long, contiguous
/// from 0. With these spans, the zero fill of a whole arena (the fixup range included) runs
/// through one reused host buffer of at most [`ZERO_CHUNK`] bytes. Refuses a zero-byte span.
#[cfg(test)]
pub(crate) fn zero_spans(total: usize, chunk: usize) -> Result<Vec<(usize, usize)>, EngError> {
    if chunk == 0 {
        return Err(EngError::BadRequest(format!(
            "prefill arena: a zero fill of {total} B cannot write zero-byte spans"
        )));
    }
    let mut spans = Vec::new();
    let mut at = 0;
    while at < total {
        let len = chunk.min(total - at);
        spans.push((at, len));
        at += len;
    }
    Ok(spans)
}

/// The family's test-only I/O counters of the fill: fn pointers so the shared fill cannot name a
/// family module. `NONE` in production. The family binds its own counters in test builds.
#[derive(Clone, Copy, Default)]
pub(crate) struct ArenaHooks {
    pub(crate) on_alloc: Option<fn()>,
    pub(crate) on_scribble: Option<fn()>,
    pub(crate) on_span_write: Option<fn()>,
}

/// Builds ONE device arena for `tensors` and zero-fills the WHOLE arena (the fixup range included)
/// with one stream-ordered async `DeviceBuffer::zero_at` (`cudaMemsetAsync`, zero host staging
/// and zero PCIe transfers). `scribble` (the golden capture arm) writes a `0xA5` pattern over the
/// whole fresh allocation first, so an unzeroed byte cannot hide behind the allocator. A set
/// `hooks.on_span_write` fires once for the single whole-arena fill so tests exercise the exact
/// production path.
pub(crate) fn allocate_zeroed(
    ctx: &CudaContext,
    stream: &DeviceStream,
    tensors: &[ArenaTensor],
    scribble: bool,
    hooks: ArenaHooks,
) -> Result<DeviceArena, EngError> {
    let arena = ctx.arena(tensors)?;
    if let Some(on_alloc) = hooks.on_alloc {
        on_alloc();
    }
    if scribble {
        let pattern = vec![0xA5u8; ZERO_CHUNK.min(arena.bytes())];
        let mut at = 0;
        while at < arena.bytes() {
            let len = ZERO_CHUNK.min(arena.bytes() - at);
            arena.buffer().write_at(stream, at, &pattern[..len])?;
            if let Some(on_scribble) = hooks.on_scribble {
                on_scribble();
            }
            at += len;
        }
    }
    arena.buffer().zero_at(stream, 0, arena.bytes())?;
    if let Some(on_span_write) = hooks.on_span_write {
        on_span_write();
    }
    Ok(arena)
}

// The pure walk is also used by host-backed drivers; retain the first family's import paths.
pub(crate) use super::steps::{PrefillStep, check_chunk_start};
