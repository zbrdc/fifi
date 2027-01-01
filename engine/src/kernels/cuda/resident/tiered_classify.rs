//! The tiered classification of one layer of the resident decode step: the router's picks mapped
//! through the layer's slot table row, in one launch. The host oracle is
//! `family::tiered_classify::classify_reference`.
//!
//! This is original code. `native/resident/tiered_classify.h` documents the kernel
//! and its semantics.
//!
//! [`CudaContext::tiered_classify`] queues one kernel on a [`DeviceStream`] and returns. It
//! allocates nothing, copies nothing, and never synchronizes. A fault in the queued work surfaces
//! at the next synchronize of the stream. The caller owns the order. `ids`, `weights`, `slot_row`,
//! and `norm_row` must hold their data before the call is queued (by stream or event). The caller
//! reads the ranges the kernel writes only behind the stream.
//!
//! Every refusal is a `BadRequest` and happens before any native call. This prevents a rejection
//! from the native layer from latching the backend terminal. The checks run in order. First, the
//! backend is usable. Second, every range belongs to this context. Third, the shape passes (see
//! [`check_shape`]). Fourth, each range holds what the call uses and sits at its alignment. Fifth,
//! every range the call writes overlaps no other range. Last, for the queued launch, the stream
//! belongs to this context. The native entry and the C entry repeat the checks on the ranges. A
//! refused call changes nothing.

use std::ffi::c_int;

use crate::EngError;
use crate::kernels::cuda::context::{
    Claim, CudaContext, DeviceRange, DeviceStream, require_apart, require_fit,
};
use crate::kernels::cuda::native::resident::tiered_classify::{
    ClassifyRaw, check_classify_lru, tiered_classify_launch, tiered_classify_lru_launch,
};

const MAX_EXPERT: usize = 4096;
/// Picks one launch may classify. MiniCPM5 selects 16, Flash-Next selects 10, and Qwen3.6 selects 8.
pub(crate) const MAX_TOP_K: usize = 16;
const _: () = assert!(MAX_TOP_K == crate::expert_tier::server::MAX_PICKS);
/// Picks whose entries sit in the first half of the request line, where they always sat. A launch
/// of more picks also fills the tail entries (see [`request_pick_at`]). A launch of at most this
/// many leaves the tail alone.
pub(crate) const BASE_PICKS: usize = 8;
const MAX_HIDDEN: usize = 65536;
const MAX_LAYER: usize = 1023;
/// Bytes of the control block: u64 `[0]` miss count, `[1]` expected sequence, `[2]` sequence
/// counter, `[3]` visit sequence (`tiered_classify_lru` only).
pub(crate) const CTRL_BYTES: usize = 64;
/// The request line fills two 128-byte lines. The first holds seq, layer, count, and 8 base picks
/// at 16 and 48. The second holds 8 tail ids at 128 and 8 tail weights at 160.
pub(crate) const REQUEST_BYTES: usize = 256;
/// Byte offsets inside the request line of pick `index` (`0..MAX_TOP_K`): its expert id and its
/// router weight. Picks 0 to 7 are `ids[8]` at byte 16 and `weights[8]` at byte 48. Picks 8 to
/// 15 are `ids[8]` at byte 128 and `weights[8]` at byte 160. `native/resident/tiered_classify.h`
/// is the other copy of this table.
pub(crate) const fn request_pick_at(index: usize) -> (usize, usize) {
    if index < BASE_PICKS {
        (16 + 4 * index, 48 + 4 * index)
    } else {
        (
            128 + 4 * (index - BASE_PICKS),
            160 + 4 * (index - BASE_PICKS),
        )
    }
}

/// Bytes of one logged pick: an i32 id and the f32 bits of its weight.
pub(crate) const LOG_BYTES_PER_PICK: usize = 8;

/// Qwen3.6 is `n_expert` 256, `top_k` 8, and `hidden` 2048. `slots` is the bank size of the layer.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ClassifyShape {
    pub(crate) n_expert: usize,
    pub(crate) slots: usize,
    pub(crate) top_k: usize,
    pub(crate) hidden: usize,
    /// Layer 0 is the first layer of a token (it clears the tiered word).
    pub(crate) layer: usize,
}

/// One classification call. The layout of every range is in `native/resident/tiered_classify.h`.
pub(crate) struct ClassifyCall<'b> {
    pub(crate) shape: ClassifyShape,
    /// i32 `[top_k]`, 4-byte aligned: the router's picks.
    pub(crate) ids: DeviceRange<'b>,
    /// f32 `[top_k]`, 4-byte aligned: the router's weights.
    pub(crate) weights: DeviceRange<'b>,
    /// i32 `[n_expert]`, 4-byte aligned: the layer's slot table row.
    pub(crate) slot_row: DeviceRange<'b>,
    /// f32 `[hidden]`, 16-byte aligned: the normed row.
    pub(crate) norm_row: DeviceRange<'b>,
    /// i32 `[top_k]`, 4-byte aligned, written: the slot of each pick.
    pub(crate) slot_ids_out: DeviceRange<'b>,
    /// f32 `[top_k]`, 4-byte aligned, written: the combine weight of each pick.
    pub(crate) weights_out: DeviceRange<'b>,
    /// `8 * top_k` bytes, 8-byte aligned, written: the route log of the layer.
    pub(crate) log_out: DeviceRange<'b>,
    /// [`CTRL_BYTES`], 8-byte aligned, written: the control block.
    pub(crate) ctrl: DeviceRange<'b>,
    /// i32, 4-byte aligned, written: the tiered word.
    pub(crate) word: DeviceRange<'b>,
    /// [`REQUEST_BYTES`], 8-byte aligned, written: the request line of the mailbox.
    pub(crate) mbox_req: DeviceRange<'b>,
    /// f32 `[hidden]`, 16-byte aligned, written: the row of the mailbox.
    pub(crate) mbox_row: DeviceRange<'b>,
}

/// Pure: no device is needed.
pub(crate) fn check_shape(shape: &ClassifyShape) -> Result<(), EngError> {
    let ClassifyShape {
        n_expert,
        slots,
        top_k,
        hidden,
        layer,
    } = *shape;
    let inside = (1..=MAX_EXPERT).contains(&n_expert)
        && (1..=n_expert).contains(&slots)
        && (1..=MAX_TOP_K).contains(&top_k)
        && (4..=MAX_HIDDEN).contains(&hidden)
        && hidden.is_multiple_of(4)
        && layer <= MAX_LAYER;
    if inside {
        return Ok(());
    }
    Err(EngError::BadRequest(format!(
        "the CUDA tiered classify takes n_expert 1 to {MAX_EXPERT}, slots 1 to n_expert, top_k 1 to \
         {MAX_TOP_K}, hidden a multiple of 4 from 4 to {MAX_HIDDEN} and layer 0 to {MAX_LAYER}; got \
         n_expert {n_expert}, slots {slots}, top_k {top_k}, hidden {hidden}, layer {layer}"
    )))
}

struct Part<'x, 'b> {
    name: &'static str,
    range: &'x DeviceRange<'b>,
    bytes: usize,
    align: usize,
    written: bool,
}

fn parts<'x, 'b>(call: &'x ClassifyCall<'b>) -> [Part<'x, 'b>; 11] {
    let s = &call.shape;
    let (top, row) = (s.top_k * 4, s.hidden * 4);
    let part = |name, range, bytes, align, written| Part {
        name,
        range,
        bytes,
        align,
        written,
    };
    [
        part("ids", &call.ids, top, 4, false),
        part("weights", &call.weights, top, 4, false),
        part("slot_row", &call.slot_row, s.n_expert * 4, 4, false),
        part("norm_row", &call.norm_row, row, 16, false),
        part("slot_ids_out", &call.slot_ids_out, top, 4, true),
        part("weights_out", &call.weights_out, top, 4, true),
        part(
            "log_out",
            &call.log_out,
            s.top_k * LOG_BYTES_PER_PICK,
            8,
            true,
        ),
        part("ctrl", &call.ctrl, CTRL_BYTES, 8, true),
        part("word", &call.word, 4, 4, true),
        part("mbox_req", &call.mbox_req, REQUEST_BYTES, 8, true),
        part("mbox_row", &call.mbox_row, row, 16, true),
    ]
}

fn check_ranges(call: &ClassifyCall<'_>) -> Result<(), EngError> {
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

fn to_int(name: &str, value: usize) -> Result<c_int, EngError> {
    c_int::try_from(value)
        .map_err(|_| EngError::BadRequest(format!("the CUDA tiered classify {name} exceeds i32")))
}

impl CudaContext {
    /// Queues the classification of one layer on `stream`. See the module doc and
    /// `native/resident/tiered_classify.h` for the semantics.
    #[cfg(test)]
    pub(crate) fn tiered_classify(
        &self,
        stream: &DeviceStream,
        call: ClassifyCall<'_>,
    ) -> Result<(), EngError> {
        self.ensure_usable()?;
        let raw = self.plan_classify(&call)?;
        self.launch_on(stream, |stream_raw| {
            tiered_classify_launch(stream_raw, &raw)
        })
    }

    fn plan_classify<'b>(&self, call: &ClassifyCall<'b>) -> Result<ClassifyRaw<'b>, EngError> {
        let raw = |range: &DeviceRange<'b>| self.raw_range(range);
        let ranges = (
            raw(&call.ids)?,
            raw(&call.weights)?,
            raw(&call.slot_row)?,
            raw(&call.norm_row)?,
            raw(&call.slot_ids_out)?,
            raw(&call.weights_out)?,
            raw(&call.log_out)?,
            raw(&call.ctrl)?,
            raw(&call.word)?,
            raw(&call.mbox_req)?,
            raw(&call.mbox_row)?,
        );
        check_shape(&call.shape)?;
        check_ranges(call)?;
        let ClassifyShape {
            n_expert,
            slots,
            top_k,
            hidden,
            layer,
        } = call.shape;
        Ok(ClassifyRaw {
            ids: ranges.0,
            weights: ranges.1,
            slot_row: ranges.2,
            norm_row: ranges.3,
            slot_ids_out: ranges.4,
            weights_out: ranges.5,
            log_out: ranges.6,
            ctrl: ranges.7,
            word: ranges.8,
            mbox_req: ranges.9,
            mbox_row: ranges.10,
            n_expert: to_int("n_expert", n_expert)?,
            slots: to_int("slots", slots)?,
            top_k: to_int("top_k", top_k)?,
            hidden: to_int("hidden", hidden)?,
            layer: to_int("layer", layer)?,
        })
    }
}

impl CudaContext {
    /// Queues [`Self::tiered_classify`] while stamping `last_seen[slot]` in VRAM on every valid
    /// hit using `ctrl[3]` as the monotonic visit sequence.
    #[cfg(test)]
    pub(crate) fn tiered_classify_lru<'b>(
        &self,
        stream: &DeviceStream,
        call: ClassifyCall<'b>,
        last_seen: DeviceRange<'b>,
    ) -> Result<(), EngError> {
        self.ensure_usable()?;
        let raw = self.plan_classify(&call)?;
        let seen = self.plan_last_seen(&call, &raw, &last_seen)?;
        self.launch_on(stream, |stream_raw| {
            tiered_classify_lru_launch(stream_raw, &raw, &seen)
        })
    }

    fn plan_last_seen<'b>(
        &self,
        call: &ClassifyCall<'b>,
        raw: &ClassifyRaw<'b>,
        last_seen: &DeviceRange<'b>,
    ) -> Result<crate::kernels::cuda::native::resident::RawRange<'b>, EngError> {
        let seen = self.raw_range(last_seen)?;
        let bytes = call.shape.slots.checked_mul(8).ok_or_else(|| {
            EngError::BadRequest("the CUDA tiered classify slots overflow".into())
        })?;
        require_fit("last_seen", last_seen, bytes, 8)?;
        let seen_claim = Claim::of("last_seen", last_seen, bytes);
        for part in &parts(call) {
            require_apart(&seen_claim, &Claim::of(part.name, part.range, part.bytes))?;
        }
        check_classify_lru(raw, &seen).map_err(|_| {
            EngError::BadRequest(
                "the CUDA tiered classify_lru last_seen fails range or mailbox disjointness validation"
                    .into(),
            )
        })?;
        Ok(seen)
    }

    fn plan_mailbox_classify<'b>(
        &self,
        call: &ClassifyCall<'b>,
        mailbox: &'b crate::kernels::cuda::context::Mailbox,
    ) -> Result<ClassifyRaw<'b>, EngError> {
        mailbox.check_adapter(self)?;
        if mailbox.hidden() != call.shape.hidden {
            return Err(EngError::BadRequest(format!(
                "the CUDA tiered classify takes the hidden width of its mailbox, {}; got {}",
                mailbox.hidden(),
                call.shape.hidden
            )));
        }
        let mut raw = self.plan_classify(call)?;
        raw.mbox_req = mailbox.request_range()?;
        raw.mbox_row = mailbox.row_range()?;
        Ok(raw)
    }

    /// [`Self::tiered_classify`] with the request line and the row published into
    /// `mailbox`, the mapped memory a CPU server polls. `call.mbox_req` and `call.mbox_row` are
    /// checked as usual and then replaced by the mailbox's mapped device ranges.
    #[expect(
        dead_code,
        reason = "non-LRU mailbox baseline retained for parity; production uses tiered_classify_lru_to_mailbox"
    )]
    pub(crate) fn tiered_classify_to_mailbox<'b>(
        &self,
        stream: &DeviceStream,
        call: ClassifyCall<'b>,
        mailbox: &'b crate::kernels::cuda::context::Mailbox,
    ) -> Result<(), EngError> {
        self.ensure_usable()?;
        let raw = self.plan_mailbox_classify(&call, mailbox)?;
        self.launch_on(stream, |stream_raw| {
            tiered_classify_launch(stream_raw, &raw)
        })
    }

    /// [`Self::tiered_classify_to_mailbox`] with in-VRAM `last_seen[slots]` LRU hit stamps.
    pub(crate) fn tiered_classify_lru_to_mailbox<'b>(
        &self,
        stream: &DeviceStream,
        call: ClassifyCall<'b>,
        last_seen: DeviceRange<'b>,
        mailbox: &'b crate::kernels::cuda::context::Mailbox,
    ) -> Result<(), EngError> {
        self.ensure_usable()?;
        let raw = self.plan_mailbox_classify(&call, mailbox)?;
        let seen = self.plan_last_seen(&call, &raw, &last_seen)?;
        self.launch_on(stream, |stream_raw| {
            tiered_classify_lru_launch(stream_raw, &raw, &seen)
        })
    }
}

#[cfg(test)]
mod tests;
