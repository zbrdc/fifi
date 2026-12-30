//! The tiered wait-add of one layer of the resident decode step. The kernel waits, with no host
//! synchronization, for the CPU server's answer through the mailbox. It then adds that partial into
//! the residual row.
//!
//! Original code. `native/resident/tiered_wait_add.h` documents the kernel and its semantics.
//!
//! [`CudaContext::tiered_wait_add`] queues one kernel on a [`DeviceStream`] and returns. It
//! allocates nothing, copies nothing, and never synchronizes. A fault in the queued work surfaces
//! at the next synchronize of the stream. The caller owns the order. `ctrl` must hold the layer's
//! miss count and expected sequence before the caller queues the call (classify writes them on the
//! same stream). The mailbox must belong to this context's tiered runtime. The caller reads
//! `resid` and `word` only behind the stream. The kernel blocks its own block until the server
//! answers or the timeout passes. Thus the caller must never queue it on a stream that the host
//! must free mid-token.
//!
//! Every refusal is a `BadRequest` and happens before any native call, because a native rejection
//! latches the backend terminal. The rules run in this order. First, the backend is usable. Second,
//! every range belongs to this context. Third, the shape passes [`check_shape`]. Fourth, the
//! `hidden` of the call equals the mailbox's. Fifth, each caller range holds what the call uses
//! and has its required alignment. Sixth, every range that the kernel writes (`resid`, `word`)
//! overlaps no other range. Last, as the caller queues the launch, the stream belongs to this
//! context. The two mailbox ranges are exact and aligned by construction (`Mailbox::answer_range`,
//! `Mailbox::partial_range`). The native entry and the C entry repeat every check on the addresses.
//! A refused call changes nothing.

use std::ffi::c_int;

use crate::EngError;
use crate::kernels::cuda::context::{
    Claim, CudaContext, DeviceRange, DeviceStream, Mailbox, require_apart, require_fit,
};
use crate::kernels::cuda::native::resident::tiered_wait_add::{WaitAddRaw, tiered_wait_add_launch};

const MAX_HIDDEN: usize = 65536;
/// The longest wait that the kernel accepts is 120 seconds. The server's own timeout fires first in
/// production (the design adds a margin to `TieredPlan.timeout_ms`).
pub(crate) const MAX_TIMEOUT_NS: u64 = 120_000_000_000;
/// Bytes of the control block the call reads: u64 `[0]` miss count, `[1]` expected sequence.
pub(crate) const CTRL_BYTES: usize = 64;

/// Qwen3.6 is `hidden` 2048. The timeout is the tiered plan's plus a margin.
#[derive(Debug, Clone, Copy)]
pub(crate) struct WaitAddShape {
    /// Must equal the mailbox's `hidden`.
    pub(crate) hidden: usize,
    pub(crate) timeout_ns: u64,
}

/// One wait-add call. The layout of every range is in `native/resident/tiered_wait_add.h`.
pub(crate) struct WaitAddCall<'b> {
    pub(crate) hidden: usize,
    /// [`CTRL_BYTES`], 8-byte aligned: the layer's control block, written by classify.
    pub(crate) ctrl: DeviceRange<'b>,
    /// i32, 4-byte aligned, written: the tiered word. The kernel only ORs bits into it.
    pub(crate) word: DeviceRange<'b>,
    /// f32 `[hidden]`, 16-byte aligned, written in place: the residual row.
    pub(crate) resid: DeviceRange<'b>,
    /// The mailbox whose answer line and partial the kernel waits for. Its `hidden` must match.
    pub(crate) mailbox: &'b Mailbox,
    pub(crate) timeout_ns: u64,
}

/// Pure: no device is needed.
pub(crate) fn check_shape(shape: &WaitAddShape) -> Result<(), EngError> {
    let WaitAddShape { hidden, timeout_ns } = *shape;
    let inside = (4..=MAX_HIDDEN).contains(&hidden)
        && hidden.is_multiple_of(4)
        && (1..=MAX_TIMEOUT_NS).contains(&timeout_ns);
    if inside {
        return Ok(());
    }
    Err(EngError::BadRequest(format!(
        "the CUDA tiered wait-add takes hidden a multiple of 4 from 4 to {MAX_HIDDEN} and a timeout \
         from 1 to {MAX_TIMEOUT_NS} nanoseconds; got hidden {hidden}, timeout {timeout_ns} \
         nanoseconds"
    )))
}

struct Part<'x, 'b> {
    name: &'static str,
    range: &'x DeviceRange<'b>,
    bytes: usize,
    align: usize,
    written: bool,
}

/// The three caller ranges of a call, with what the kernel needs of each. The two mailbox ranges
/// are not here. `Mailbox::answer_range` and `Mailbox::partial_range` hand out exactly the bytes
/// that the kernel reads (128 and the mailbox's `hidden * 4`). The hidden refusal already matched
/// that size to the call. These bytes lie on 128-byte-aligned lines inside the mapping. The mapping
/// is an allocation of its own, so it shares no byte with any device buffer. The native entry
/// proves alignment and separation again on the addresses.
fn parts<'x, 'b>(call: &'x WaitAddCall<'b>) -> [Part<'x, 'b>; 3] {
    let row = call.hidden * 4;
    let part = |name, range, bytes, align, written| Part {
        name,
        range,
        bytes,
        align,
        written,
    };
    [
        part("ctrl", &call.ctrl, CTRL_BYTES, 8, false),
        part("word", &call.word, 4, 4, true),
        part("resid", &call.resid, row, 16, true),
    ]
}

fn check_ranges(call: &WaitAddCall<'_>) -> Result<(), EngError> {
    let parts = parts(call);
    for part in &parts {
        require_fit(part.name, part.range, part.bytes, part.align)?;
    }
    for (i, a) in parts.iter().enumerate() {
        for b in &parts[i + 1..] {
            if !(a.written || b.written) {
                continue;
            }
            let (first, second) = if a.written { (a, b) } else { (b, a) };
            require_apart(
                &Claim::of(first.name, first.range, first.bytes),
                &Claim::of(second.name, second.range, second.bytes),
            )?;
        }
    }
    Ok(())
}

fn to_int(value: usize) -> Result<c_int, EngError> {
    c_int::try_from(value)
        .map_err(|_| EngError::BadRequest("the CUDA tiered wait-add hidden exceeds i32".to_owned()))
}

impl CudaContext {
    /// Queues the wait-add of one layer on `stream`. See the module doc and
    /// `native/resident/tiered_wait_add.h` for the semantics.
    pub(crate) fn tiered_wait_add(
        &self,
        stream: &DeviceStream,
        call: WaitAddCall<'_>,
    ) -> Result<(), EngError> {
        self.ensure_usable()?;
        let raw = self.plan_wait_add(&call)?;
        self.launch_on(stream, |stream_raw| {
            tiered_wait_add_launch(stream_raw, &raw)
        })
    }

    fn plan_wait_add<'b>(&self, call: &WaitAddCall<'b>) -> Result<WaitAddRaw<'b>, EngError> {
        call.mailbox.check_adapter(self)?;
        let (ctrl, word, resid) = (
            self.raw_range(&call.ctrl)?,
            self.raw_range(&call.word)?,
            self.raw_range(&call.resid)?,
        );
        let (mbox_ans, mbox_partial) =
            (call.mailbox.answer_range()?, call.mailbox.partial_range()?);
        check_shape(&WaitAddShape {
            hidden: call.hidden,
            timeout_ns: call.timeout_ns,
        })?;
        let mailbox_hidden = call.mailbox.hidden();
        if call.hidden != mailbox_hidden {
            return Err(EngError::BadRequest(format!(
                "the CUDA tiered wait-add takes the hidden width of its mailbox, {mailbox_hidden}; \
                 got {}",
                call.hidden
            )));
        }
        check_ranges(call)?;
        Ok(WaitAddRaw {
            ctrl,
            word,
            mbox_ans,
            mbox_partial,
            resid,
            hidden: to_int(call.hidden)?,
            timeout_ns: call.timeout_ns,
        })
    }
}

#[cfg(test)]
mod tests;
