//! Which device sampler a request's settings take, and the arguments each one is given.
//!
//! A request whose `top_k` is within the ranked width draws from the shortlist the card ranked.
//! This is exact: nothing below the width can be drawn. Greedy is the same draw at temperature 0.
//! Any other request (no `top_k`, or one wider than the ranking) draws from the whole row. Both use
//! the Philox uniform of the seed and the position, so a request replays the same tokens.

use crate::EngError;
use crate::family::sampler::{Sampler, SamplingParams};
use crate::family::step::tail::{
    can_shortlist_sample, sample_shortlist_masked_range, sample_shortlist_range,
};
use crate::kernels::cuda::resident::logit_mask::plan_geometry;
use crate::kernels::cuda::resident::sample::{
    SampleCall, SampleParams, SampleShortlistCall, ShortlistDraw,
};
use crate::kernels::cuda::resident::shortlist::{self, ShortlistRowsCall};
use crate::kernels::cuda::{
    CudaContext, DeviceBuffer, DeviceEvent, DeviceRange, DeviceStream, PinnedBuf,
};
use crate::tokenizer::lazy_grammar::LogitBitmask;
use std::cell::RefCell;

/// The sampler one token takes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum DrawRoute {
    /// A draw over the ranked shortlist of `width` candidates.
    Shortlist(ShortlistDraw),
    /// A draw over the whole row.
    FullRow(SampleParams),
}

/// The `top_k` and `top_p` a device draw runs with for `params`, over rows of `vocab` logits. This
/// lets the device keep the tokens the host sampler keeps. A `top_k` that reaches the vocabulary
/// keeps every token (0). A `top_p` of zero, or one that casts to zero in f32, keeps the top token
/// alone (`top_k` 1). The device refuses a zero `top_p` mid-generation.
pub(crate) fn filters(params: SamplingParams, vocab: usize) -> (usize, f32) {
    let top_p = params.top_p() as f32;
    if top_p.is_nan() || top_p <= 0.0 {
        return (1, 1.0);
    }
    let top_k = params.top_k() as usize;
    (if top_k >= vocab { 0 } else { top_k }, top_p)
}

/// The sampling settings a device shortlist draw runs under: [`filters`] applied to `params`.
pub(crate) fn kept_params(params: SamplingParams, vocab: usize) -> SamplingParams {
    if params.is_greedy() {
        return params;
    }
    let (top_k, top_p) = filters(params, vocab);
    SamplingParams::new(
        params.temperature(),
        f64::from(top_p),
        u32::try_from(top_k).unwrap_or(u32::MAX),
    )
    .and_then(|kept| kept.with_penalties(params.presence_penalty(), params.frequency_penalty()))
    .and_then(|kept| {
        kept.with_extensions(
            params.min_p(),
            params.typical_p(),
            params.repetition_penalty(),
        )
    })
    .unwrap_or(params)
}

/// Draws the next token on the host from one logits row for a request whose sampler records its
/// draws. Only the host walk has the candidates to record.
pub(crate) fn host_draw(
    operation: &'static str,
    logits: &[f32],
    sampler: &mut Sampler,
    vocab: usize,
) -> Result<u32, EngError> {
    let visible = logits.get(..vocab).ok_or_else(|| EngError::Backend {
        operation,
        message: format!(
            "logits have {} values but the sampler vocabulary is {vocab}",
            logits.len()
        ),
    })?;
    sampler.sample(visible)
}

/// Runs `draw` via the bitmask-fused device shortlist for a `sampler` that allows masked device
/// sampling and supplies a grammar bitmask covering `vocab`. Then notifies the sampler via
/// `observe_external_token`. Returns `Ok(None)` without invoking `draw` for an ineligible sampler.
pub(crate) fn try_draw_masked(
    sampler: &mut Sampler,
    vocab: usize,
    draw: impl FnOnce(&LogitBitmask, &mut Sampler) -> Result<u32, EngError>,
) -> Result<Option<u32>, EngError> {
    try_draw_masked_opt(sampler, vocab, |mask, s| draw(mask, s).map(Some))
}

/// As [`try_draw_masked`] for callers whose device path may decline with `Ok(None)`, leaving the
/// grammar untouched for the host fallback.
pub(crate) fn try_draw_masked_opt(
    sampler: &mut Sampler,
    vocab: usize,
    draw: impl FnOnce(&LogitBitmask, &mut Sampler) -> Result<Option<u32>, EngError>,
) -> Result<Option<u32>, EngError> {
    if !sampler.can_shortlist_sample_masked(true) {
        return Ok(None);
    }
    let Some(mask) = sampler.next_grammar_bitmask()? else {
        return Ok(None);
    };
    if mask.vocab < vocab || !mask.has_any_allowed_in(vocab) {
        return Ok(None);
    }
    let Some(drawn) = draw(&mask, sampler)? else {
        return Ok(None);
    };
    sampler.observe_external_token(drawn)?;
    Ok(Some(drawn))
}

/// Runs `draw` via the unmasked device shortlist (176–240 B readback) for an unconstrained
/// `sampler` eligible for [`can_shortlist_sample`]. Returns `Ok(None)` without invoking `draw` for
/// an ineligible sampler or after the device path declines.
pub(crate) fn try_draw_shortlist_opt(
    sampler: &mut Sampler,
    draw: impl FnOnce(&mut Sampler) -> Result<Option<u32>, EngError>,
) -> Result<Option<u32>, EngError> {
    if sampler.is_constrained() || !can_shortlist_sample(sampler) {
        return Ok(None);
    }
    draw(sampler)
}

/// Lazily allocated `(shortlist_mass_scratch, bitmask)` buffers for resident shortlist
/// and constrained/JSON GPU sampling. Uses `0 B` bitmask VRAM for unconstrained sampling. Uses
/// `0 B` total for greedy or host-sampled requests. Reused across subsequent tokens.
#[derive(Default)]
pub(crate) struct LazyMaskedDraw {
    scratch: RefCell<Option<DeviceBuffer>>,
    mask: RefCell<Option<(usize, DeviceBuffer)>>,
}

impl LazyMaskedDraw {
    #[cfg(test)]
    pub(crate) fn is_allocated(&self) -> bool {
        self.scratch.borrow().is_some() && self.mask.borrow().is_some()
    }

    fn ensure_scratch(&self, ctx: &CudaContext) -> Result<(), EngError> {
        let mut scratch_slot = self.scratch.borrow_mut();
        if scratch_slot.is_none() {
            *scratch_slot = Some(ctx.allocate(shortlist::MASS_SCRATCH_BYTES)?);
        }
        Ok(())
    }

    /// Draws one unconstrained token from a pre-sliced device logits range via
    /// [`sample_shortlist_range`], lazily allocating only the constant-size mass scratch (`0 B`
    /// bitmask VRAM allocated).
    pub(crate) fn draw_shortlist_range(
        &self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        logits: DeviceRange<'_>,
        sampler: &mut Sampler,
        sampler_vocab: usize,
    ) -> Result<u32, EngError> {
        self.ensure_scratch(ctx)?;
        let scratch_slot = self.scratch.borrow();
        let scratch = scratch_slot
            .as_ref()
            .expect("shortlist scratch initialized");
        sample_shortlist_range(
            ctx,
            stream,
            logits,
            scratch.range(0, shortlist::MASS_SCRATCH_BYTES)?,
            sampler,
            sampler_vocab,
        )
    }

    /// Draws one grammar-masked token from a pre-sliced device logits range via
    /// [`sample_shortlist_masked_range`]. Keeps the constant-size mass scratch allocated once.
    /// Grows the cached bitmask buffer only for `sampler_vocab` exceeding its capacity.
    pub(crate) fn draw_range(
        &self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        logits: DeviceRange<'_>,
        bitmask: &LogitBitmask,
        sampler: &mut Sampler,
        sampler_vocab: usize,
    ) -> Result<u32, EngError> {
        let geom = plan_geometry(1, sampler_vocab)?;
        self.ensure_scratch(ctx)?;
        let scratch_slot = self.scratch.borrow();
        let mut mask_slot = self.mask.borrow_mut();
        if mask_slot
            .as_ref()
            .is_none_or(|(cap, _)| *cap < sampler_vocab)
        {
            *mask_slot = Some((sampler_vocab, ctx.allocate(geom.mask_bytes)?));
        }
        let scratch = scratch_slot.as_ref().expect("masked scratch initialized");
        let (_, mask_buf) = mask_slot.as_ref().expect("masked bitmask initialized");
        sample_shortlist_masked_range(
            ctx,
            stream,
            logits,
            scratch.range(0, shortlist::MASS_SCRATCH_BYTES)?,
            mask_buf.range(0, geom.mask_bytes)?,
            bitmask,
            sampler,
            sampler_vocab,
        )
    }
}

/// The route of the next token of `sampler`, drawn at `position`, with the card ranking `width`
/// candidates per row of `vocab` logits.
pub(crate) fn route(sampler: &Sampler, position: u64, width: usize, vocab: usize) -> DrawRoute {
    let params = sampler.params();
    let greedy = params.is_greedy();
    let temperature = if greedy {
        0.0
    } else {
        params.temperature() as f32
    };
    let (top_k, top_p) = filters(params, vocab);
    if greedy || (1..=width).contains(&top_k) {
        return DrawRoute::Shortlist(ShortlistDraw {
            temperature,
            top_k: if greedy { 0 } else { top_k },
            top_p: if greedy { 1.0 } else { top_p },
            seed: sampler.seed(),
            position,
        });
    }
    DrawRoute::FullRow(SampleParams {
        temperature,
        top_k,
        top_p,
        min_p: 0.0,
        seed: sampler.seed(),
        position,
    })
}

/// Bytes of the words of one row of a draw (token, log probability, and status, padded to 16).
const WORD_BYTES: usize = 16;

/// The device buffers of a token draw for up to `rows` rows of `vocab` logits each, ranked at
/// `width` candidates. Holds the partials and records of the ranking, the words the sampler writes,
/// and the probability row of a whole-row draw.
pub(crate) struct DrawBuffers {
    scratch: DeviceBuffer,
    records: DeviceBuffer,
    words: DeviceBuffer,
    probs: DeviceBuffer,
    /// Lazily allocated `(shortlist_mass_scratch, bitmask)` for constrained/JSON GPU sampling
    /// (`0 B` allocated for unconstrained sampling).
    masked: LazyMaskedDraw,
    /// Lazily allocated `(pinned_host, event)` for coalescing `words` and extra 4-byte device
    /// status reads into a single event wait (`0` pinned pages while unused).
    pinned: RefCell<Option<(PinnedBuf, DeviceEvent)>>,
    rows: usize,
    vocab: usize,
    ld: usize,
    width: usize,
}

impl DrawBuffers {
    pub(crate) fn new(
        ctx: &CudaContext,
        rows: usize,
        vocab: usize,
        width: usize,
    ) -> Result<Self, EngError> {
        Self::new_strided(ctx, rows, vocab, vocab, width)
    }

    /// As [`Self::new`] for a head matrix with padded rows (`ld >= vocab`). Each logits row is `ld`
    /// floats apart, and the sampler ranks and draws only from `0..vocab`.
    pub(crate) fn new_strided(
        ctx: &CudaContext,
        rows: usize,
        vocab: usize,
        ld: usize,
        width: usize,
    ) -> Result<Self, EngError> {
        if ld < vocab {
            return Err(EngError::BadRequest(format!(
                "draw buffers: row stride {ld} is below sampler vocab {vocab}"
            )));
        }
        let ranking = shortlist::shape(width)?;
        Ok(Self {
            scratch: ctx.allocate(rows * ranking.result_offset)?,
            records: ctx.allocate(rows * ranking.part_bytes)?,
            words: ctx.allocate(rows * WORD_BYTES)?,
            probs: ctx.allocate(vocab * 4)?,
            masked: LazyMaskedDraw::default(),
            pinned: RefCell::new(None),
            rows,
            vocab,
            ld,
            width,
        })
    }

    /// Draws one grammar-masked token from row 0 of `logits` on `stream` via
    /// [`sample_shortlist_masked_range`], lazily allocating the bitmask and mass scratch once.
    pub(crate) fn draw_masked(
        &self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        logits: &DeviceBuffer,
        bitmask: &LogitBitmask,
        sampler: &mut Sampler,
        sampler_vocab: usize,
    ) -> Result<u32, EngError> {
        let geom = plan_geometry(1, sampler_vocab)?;
        let range = logits.range(0, geom.logits_bytes)?;
        self.draw_masked_range(ctx, stream, range, bitmask, sampler, sampler_vocab)
    }

    /// As [`Self::draw_masked`] for a pre-sliced device logits range.
    pub(crate) fn draw_masked_range(
        &self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        logits: DeviceRange<'_>,
        bitmask: &LogitBitmask,
        sampler: &mut Sampler,
        sampler_vocab: usize,
    ) -> Result<u32, EngError> {
        if sampler_vocab != self.vocab {
            return Err(EngError::BadRequest(format!(
                "masked draw buffers cover vocab {}, got {sampler_vocab}",
                self.vocab
            )));
        }
        self.masked
            .draw_range(ctx, stream, logits, bitmask, sampler, sampler_vocab)
    }

    /// Ranks each of the `routes.len()` logits rows of `logits` and draws one token from each by
    /// its route, on `stream`. The token and the status of each row come back in one read.
    pub(crate) fn draw(
        &self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        logits: &DeviceBuffer,
        routes: &[DrawRoute],
    ) -> Result<Vec<u32>, EngError> {
        let m = routes.len();
        let base = logits.range(0, m * self.ld * 4)?;
        self.draw_at(ctx, stream, base, routes)
    }

    /// As [`Self::draw`], also coalescing `extra_status` (4-byte `i32` device words) into the same
    /// single pinned D2H event wait. Avoids extra `cuStreamSynchronize` round-trips, D2D staging
    /// copies, and heap staging allocations on batched decode windows.
    pub(crate) fn draw_with_statuses(
        &self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        logits: &DeviceBuffer,
        routes: &[DrawRoute],
        extra_status: &[DeviceRange<'_>],
        out_statuses: &mut [i32],
    ) -> Result<Vec<u32>, EngError> {
        let m = routes.len();
        let base = logits.range(0, m * self.ld * 4)?;
        self.draw_at_with_statuses(ctx, stream, base, routes, extra_status, out_statuses)
    }

    /// As [`Self::draw_with_statuses`] returning the first non-zero status word in `extra_status`
    /// without allocating a status `Vec` for up to 17 words.
    pub(crate) fn draw_checking_statuses(
        &self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        logits: &DeviceBuffer,
        routes: &[DrawRoute],
        extra_status: &[DeviceRange<'_>],
    ) -> Result<(Vec<u32>, Option<i32>), EngError> {
        let mut stack = [0i32; 17];
        let mut vec;
        let out = if extra_status.len() <= stack.len() {
            &mut stack[..extra_status.len()]
        } else {
            vec = vec![0i32; extra_status.len()];
            &mut vec[..]
        };
        let drawn = self.draw_with_statuses(ctx, stream, logits, routes, extra_status, out)?;
        let fault = out.iter().copied().find(|&s| s != 0);
        Ok((drawn, fault))
    }

    /// As [`Self::draw`] with the logits row starting at `base` (a step arena slot range), each
    /// row `ld` floats apart.
    pub(crate) fn draw_at(
        &self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        base: DeviceRange<'_>,
        routes: &[DrawRoute],
    ) -> Result<Vec<u32>, EngError> {
        self.draw_at_with_statuses(ctx, stream, base, routes, &[], &mut [])
    }

    /// As [`Self::draw_at`] while coalescing `extra_status` (4-byte `i32` device words) into the
    /// same single pinned D2H event wait.
    pub(crate) fn draw_at_with_statuses(
        &self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        base: DeviceRange<'_>,
        routes: &[DrawRoute],
        extra_status: &[DeviceRange<'_>],
        out_statuses: &mut [i32],
    ) -> Result<Vec<u32>, EngError> {
        let m = routes.len();
        if m == 0 || m > self.rows {
            return Err(EngError::BadRequest(format!(
                "a draw takes 1 to {} rows, got {m}",
                self.rows
            )));
        }
        if base.bytes() < m * self.ld * 4 {
            return Err(EngError::BadRequest(format!(
                "a draw needs {} logits bytes, got {}",
                m * self.ld * 4,
                base.bytes()
            )));
        }
        if extra_status.len() != out_statuses.len() {
            return Err(EngError::BadRequest(format!(
                "draw status slice length {} does not match {} device ranges",
                out_statuses.len(),
                extra_status.len()
            )));
        }
        for (i, range) in extra_status.iter().enumerate() {
            if range.bytes() != size_of::<i32>() {
                return Err(EngError::BadRequest(format!(
                    "draw extra status[{i}] has {} bytes, expected {}",
                    range.bytes(),
                    size_of::<i32>()
                )));
            }
        }
        let logits = base;
        let (vocab, ld, width) = (self.vocab, self.ld, self.width);
        let ranking = shortlist::shape(width)?;
        let zero_stack = [0u8; 16 * WORD_BYTES];
        let zero_bytes = m * WORD_BYTES;
        if zero_bytes <= zero_stack.len() {
            self.words
                .write_at_enqueue(stream, 0, &zero_stack[..zero_bytes])?;
        } else {
            self.words
                .write_at_enqueue(stream, 0, &vec![0u8; zero_bytes])?;
        }
        if routes.iter().any(|r| matches!(r, DrawRoute::Shortlist(_))) {
            ctx.shortlist_rows(
                stream,
                ShortlistRowsCall {
                    k: width,
                    m,
                    n: vocab,
                    ld,
                    logits: logits.buffer().range(logits.offset(), m * ld * 4)?,
                    scratch: self.scratch.range(0, m * ranking.result_offset)?,
                    scratch_stride: ranking.result_offset,
                    out: self.records.range(0, m * ranking.part_bytes)?,
                },
            )?;
        }
        for (row, route) in routes.iter().enumerate() {
            let word = row * WORD_BYTES;
            let (token, logprob, status) = (
                self.words.range(word, 4)?,
                self.words.range(word + 4, 4)?,
                self.words.range(word + 8, 4)?,
            );
            match route {
                DrawRoute::Shortlist(settings) => {
                    let record = row * ranking.part_bytes;
                    ctx.sample_shortlist(
                        stream,
                        SampleShortlistCall {
                            token,
                            logprob,
                            status,
                            entries: self.records.range(record, width * 8)?,
                            flag: self.records.range(record + width * 8, 4)?,
                            count: width,
                            draw: *settings,
                        },
                    )?;
                }
                DrawRoute::FullRow(params) => {
                    ctx.sample(
                        stream,
                        SampleCall {
                            token,
                            logprob,
                            status,
                            probs: self.probs.range(0, vocab * 4)?,
                            logits: logits
                                .buffer()
                                .range(logits.offset() + row * ld * 4, vocab * 4)?,
                            n: vocab,
                            params: *params,
                        },
                    )?;
                }
            }
        }
        let words_bytes = m * WORD_BYTES;
        let mut word_stack = [0u8; 16 * WORD_BYTES];
        let mut word_vec;
        let word_out = if words_bytes <= word_stack.len() {
            &mut word_stack[..words_bytes]
        } else {
            word_vec = vec![0u8; words_bytes];
            &mut word_vec[..]
        };
        if extra_status.is_empty() {
            self.words.read_at(stream, 0, word_out)?;
        } else {
            let extra_bytes = extra_status.len() * size_of::<i32>();
            let total_bytes = words_bytes.checked_add(extra_bytes).ok_or_else(|| {
                EngError::MemoryPlan("draw pinned status buffer size overflows".into())
            })?;
            let mut slot = self.pinned.borrow_mut();
            if slot.as_ref().is_none_or(|(buf, _)| buf.len() < total_bytes) {
                *slot = Some((ctx.pinned_buf(total_bytes)?, ctx.host_sync_event()?));
            }
            let (pin, event) = slot.as_mut().expect("pinned draw slot initialized");
            let enqueue_res = (|| {
                ctx.copy_to_pinned(stream, self.words.range(0, words_bytes)?, pin, 0)?;
                for (j, range) in extra_status.iter().enumerate() {
                    ctx.copy_to_pinned(stream, *range, pin, words_bytes + j * size_of::<i32>())?;
                }
                stream.record(event)
            })();
            if let Err(err) = enqueue_res {
                let _ = pin.synchronize(stream);
                return Err(err);
            }
            PinnedBuf::wait_all(&mut [pin], event)?;
            pin.read(0, word_out)?;
            let mut extra_stack = [0u8; 17 * size_of::<i32>()];
            let mut extra_vec;
            let extra_out = if extra_bytes <= extra_stack.len() {
                &mut extra_stack[..extra_bytes]
            } else {
                extra_vec = vec![0u8; extra_bytes];
                &mut extra_vec[..]
            };
            pin.read(words_bytes, extra_out)?;
            for (dst, raw) in out_statuses
                .iter_mut()
                .zip(extra_out.as_chunks::<4>().0.iter())
            {
                *dst = i32::from_le_bytes(*raw);
            }
        }
        word_out
            .as_chunks::<WORD_BYTES>()
            .0
            .iter()
            .map(|word| {
                let token = u32::from_le_bytes(word[0..4].try_into().expect("token word"));
                let status = u32::from_le_bytes(word[8..12].try_into().expect("status word"));
                if status != 0 {
                    return Err(EngError::Backend {
                        operation: "device draw",
                        message: format!(
                            "the device draw refused the row (status {status}: 2 empty, 4 non-finite)"
                        ),
                    });
                }
                Ok(token)
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const VOCAB: usize = 262_144;

    fn sampler(temperature: f64, top_p: f64, top_k: u32) -> Sampler {
        Sampler::new(SamplingParams::new(temperature, top_p, top_k).unwrap(), 7)
    }

    fn at(top_k: u32, width: usize) -> DrawRoute {
        route(&sampler(1.0, 0.95, top_k), 12, width, VOCAB)
    }

    #[test]
    fn a_top_k_within_the_width_draws_from_the_shortlist() {
        let route = at(64, 64);
        assert!(matches!(route, DrawRoute::Shortlist(d) if d.top_k == 64 && d.position == 12));
        assert!(
            matches!(at(64, 20), DrawRoute::FullRow(_)),
            "64 is wider than 20"
        );
    }

    #[test]
    fn the_top_k_edges_of_the_width_and_the_vocabulary_take_the_route_the_host_keeps() {
        assert!(
            matches!(at(0, 64), DrawRoute::FullRow(p) if p.top_k == 0),
            "0 keeps every token"
        );
        assert!(matches!(at(64, 64), DrawRoute::Shortlist(d) if d.top_k == 64));
        assert!(
            matches!(at(65, 64), DrawRoute::FullRow(p) if p.top_k == 65),
            "65 is past the width"
        );
        let vocab = VOCAB as u32;
        assert!(
            matches!(at(vocab - 1, 64), DrawRoute::FullRow(p) if p.top_k == VOCAB - 1),
            "one below the vocabulary still cuts a token"
        );
        assert!(
            matches!(at(vocab, 64), DrawRoute::FullRow(p) if p.top_k == 0),
            "the vocabulary keeps every token"
        );
        assert!(matches!(at(vocab + 1, 64), DrawRoute::FullRow(p) if p.top_k == 0));
        assert!(matches!(at(1_000_000, 64), DrawRoute::FullRow(p) if p.top_k == 0));
    }

    #[test]
    fn a_zero_top_p_keeps_the_top_token_on_either_route() {
        for top_k in [0, 5, 64, 100, VOCAB as u32 + 1] {
            for top_p in [0.0, 1e-50] {
                let route = route(&sampler(1.0, top_p, top_k), 3, 64, VOCAB);
                assert!(
                    matches!(route, DrawRoute::Shortlist(d) if d.top_k == 1 && d.top_p == 1.0),
                    "top_k {top_k} top_p {top_p}: {route:?}"
                );
            }
        }
        assert_eq!(
            filters(SamplingParams::new(1.0, 0.0, 0).unwrap(), VOCAB),
            (1, 1.0)
        );
    }

    #[test]
    fn greedy_is_a_shortlist_draw_at_temperature_zero() {
        let route = route(&Sampler::greedy(), 0, 20, VOCAB);
        assert!(matches!(route, DrawRoute::Shortlist(d) if d.temperature == 0.0));
    }

    #[test]
    fn no_top_k_draws_from_the_whole_row() {
        let route = route(&sampler(0.7, 1.0, 0), 3, 64, VOCAB);
        assert!(matches!(route, DrawRoute::FullRow(p) if p.top_k == 0 && p.seed == 7));
    }

    /// A non-zero status word from the device draw is a backend error, and the next draw is
    /// valid. At a temperature whose reciprocal overflows f32 the kernel finds no positive
    /// probability mass and leaves status 2 (empty) in the word; at temperature zero the same row
    /// draws its peak. Without a device this test fails: it is run on one, one per process.
    ///
    /// Mutation check: in `DrawBuffers::draw`, drop the `status != 0` test. The refused draw then
    /// returns a token, and this test fails.
    #[test]
    #[ignore = "requires a CUDA device; run with --ignored, one per process"]
    fn a_device_draw_status_is_a_backend_error() {
        assert!(crate::kernels::cuda::device_present(
            "a_device_draw_status_is_a_backend_error"
        ));
        let ctx = CudaContext::new().expect("context");
        let stream = ctx.stream().expect("stream");
        let mut row = [-30.0_f32; 32];
        row[0] = 30.0;
        let bytes: Vec<u8> = row.into_iter().flat_map(f32::to_le_bytes).collect();
        let logits = ctx.upload(&bytes).expect("logits");
        // The device shortlist ranks 20 or 64 candidates (`kernels::cuda::resident::shortlist`).
        let buffers = DrawBuffers::new(&ctx, 1, 32, 20).expect("draw buffers");
        let refused = buffers.draw(
            &ctx,
            &stream,
            &logits,
            &[route(&sampler(1e-40, 1.0, 0), 0, 20, 32)],
        );
        assert!(
            matches!(refused, Err(EngError::Backend { ref message, .. }) if message.contains("status 2")),
            "expected the empty-row status 2, got {refused:?}"
        );
        let drawn = buffers
            .draw(
                &ctx,
                &stream,
                &logits,
                &[route(&sampler(0.0, 1.0, 0), 0, 20, 32)],
            )
            .expect("the next draw is valid");
        assert_eq!(drawn, vec![0]);
    }

    #[test]
    fn try_draw_masked_skips_unmasked_and_observes_only_on_success() {
        use crate::tokenizer::lazy_grammar::{
            ConstraintError, ConstraintMatcher, LazyGrammarConfig, LazyGrammarController,
        };
        struct CountingMatcher(std::sync::Arc<std::sync::atomic::AtomicUsize>);
        impl ConstraintMatcher for CountingMatcher {
            fn fill_bitmask(&mut self, mask: &mut LogitBitmask) -> Result<(), ConstraintError> {
                mask.set(7, true);
                Ok(())
            }
            fn accept_token(&mut self, id: u32) -> Result<bool, ConstraintError> {
                assert_eq!(id, 7);
                self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                Ok(false)
            }
            fn checkpoint(&mut self) -> Result<(), ConstraintError> {
                Ok(())
            }
            fn rollback(&mut self, _: usize) -> Result<(), ConstraintError> {
                Ok(())
            }
            fn reset(&mut self) {}
        }
        let mut unmasked = sampler(0.0, 1.0, 0);
        let mut called = false;
        let out = try_draw_masked(&mut unmasked, VOCAB, |_, _| {
            called = true;
            Ok(1)
        })
        .expect("unmasked");
        assert_eq!(out, None);
        assert!(!called);

        let accepted = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let mut s = Sampler::greedy().with_lazy_grammar(LazyGrammarController::new(
            LazyGrammarConfig::new(32, 31, vec![]),
            Box::new(CountingMatcher(accepted.clone())) as Box<dyn ConstraintMatcher>,
        ));
        let mut row = [0.0_f32; 32];
        row[7] = 10.0;
        s.sample(&row).expect("latch margin");
        let before = accepted.load(std::sync::atomic::Ordering::SeqCst);
        let err = try_draw_masked(&mut s, 32, |_, _| Err(EngError::BadRequest("boom".into())));
        assert!(err.is_err());
        assert_eq!(accepted.load(std::sync::atomic::Ordering::SeqCst), before);
        let declined =
            try_draw_masked_opt(&mut s, 32, |_, _| Ok(None)).expect("declined device path");
        assert_eq!(declined, None);
        assert_eq!(accepted.load(std::sync::atomic::Ordering::SeqCst), before);
        let picked = try_draw_masked(&mut s, 32, |mask, _| {
            assert!(mask.is_allowed(7));
            Ok(7)
        })
        .expect("masked ok");
        assert_eq!(picked, Some(7));
        assert_eq!(
            accepted.load(std::sync::atomic::Ordering::SeqCst),
            before + 1
        );
    }

    #[test]
    #[ignore = "requires a CUDA device; run with --ignored, one per process"]
    fn a_device_masked_draw_respects_bitmask_and_reuses_lazy_buffers() {
        use crate::tokenizer::lazy_grammar::{
            ConstraintError, ConstraintMatcher, LazyGrammarConfig, LazyGrammarController,
        };
        struct AllowSet(Vec<u32>);
        impl ConstraintMatcher for AllowSet {
            fn fill_bitmask(&mut self, mask: &mut LogitBitmask) -> Result<(), ConstraintError> {
                for &id in &self.0 {
                    mask.set(id, true);
                }
                Ok(())
            }
            fn accept_token(&mut self, _: u32) -> Result<bool, ConstraintError> {
                Ok(false)
            }
            fn checkpoint(&mut self) -> Result<(), ConstraintError> {
                Ok(())
            }
            fn rollback(&mut self, _: usize) -> Result<(), ConstraintError> {
                Ok(())
            }
            fn reset(&mut self) {}
        }
        assert!(crate::kernels::cuda::device_present(
            "a_device_masked_draw_respects_bitmask_and_reuses_lazy_buffers"
        ));
        let ctx = CudaContext::new().expect("context");
        let stream = ctx.stream().expect("stream");
        let mut row = [0.0_f32; 32];
        row[0] = 50.0; // disallowed winner
        row[7] = 10.0; // allowed winner
        let bytes: Vec<u8> = row.into_iter().flat_map(f32::to_le_bytes).collect();
        let logits = ctx.upload(&bytes).expect("logits");
        let buffers = DrawBuffers::new(&ctx, 1, 32, 20).expect("draw buffers");
        assert!(!buffers.masked.is_allocated());
        let mut s = Sampler::greedy().with_lazy_grammar(LazyGrammarController::new(
            LazyGrammarConfig::new(32, 31, vec![]),
            Box::new(AllowSet(vec![7, 9])) as Box<dyn ConstraintMatcher>,
        ));
        // Latch first-token margin as production does before masked device draw.
        s.sample(&row).expect("first token");
        let mask = s.next_grammar_bitmask().expect("mask").expect("some mask");
        let picked = buffers
            .draw_masked(&ctx, &stream, &logits, &mask, &mut s, 32)
            .expect("masked draw");
        assert_eq!(picked, 7);
        assert!(buffers.masked.is_allocated());
        let live_after_first = ctx.live_bytes();
        let picked_again = buffers
            .draw_masked(&ctx, &stream, &logits, &mask, &mut s, 32)
            .expect("second masked draw");
        assert_eq!(picked_again, 7);
        assert_eq!(ctx.live_bytes(), live_after_first);
        let short_mask = LogitBitmask::all_allowed(16);
        assert!(
            buffers
                .draw_masked(&ctx, &stream, &logits, &short_mask, &mut s, 32)
                .is_err()
        );
        // Exercise LazyMaskedDraw shrink-reuse (16 <= 32) and growth (64 > 32, same scratch).
        let lazy = LazyMaskedDraw::default();
        let wide_row = vec![0.0_f32; 64];
        let wide_bytes: Vec<u8> = wide_row.iter().flat_map(|v| v.to_le_bytes()).collect();
        let wide_logits = ctx.upload(&wide_bytes).expect("wide logits");
        let p32 = lazy
            .draw_range(
                &ctx,
                &stream,
                wide_logits.range(0, 32 * 4).expect("32"),
                &mask,
                &mut s,
                32,
            )
            .expect("lazy 32");
        assert_eq!(p32, 7);
        let live32 = ctx.live_bytes();
        let p16 = lazy
            .draw_range(
                &ctx,
                &stream,
                wide_logits.range(0, 16 * 4).expect("16"),
                &short_mask,
                &mut s,
                16,
            )
            .expect("lazy 16 shrink-reuse");
        assert!(p16 < 16);
        assert_eq!(ctx.live_bytes(), live32);
        let wide_mask = LogitBitmask::all_allowed(64);
        let p64 = lazy
            .draw_range(
                &ctx,
                &stream,
                wide_logits.range(0, 64 * 4).expect("64"),
                &wide_mask,
                &mut s,
                64,
            )
            .expect("lazy 64 grow");
        assert!(p64 < 64);
        assert_eq!(lazy.mask.borrow().as_ref().map(|(c, _)| *c), Some(64));
    }

    #[test]
    #[ignore = "requires a CUDA device; run with --ignored, one per process"]
    fn draw_with_statuses_coalesces_disjoint_words_and_reuses_pinned_slot() {
        assert!(crate::kernels::cuda::device_present(
            "draw_with_statuses_coalesces_disjoint_words_and_reuses_pinned_slot"
        ));
        let ctx = CudaContext::new().expect("context");
        let stream = ctx.stream().expect("stream");
        let mut row = [-30.0_f32; 32];
        row[3] = 30.0;
        let bytes: Vec<u8> = row.into_iter().flat_map(f32::to_le_bytes).collect();
        let logits = ctx.upload(&bytes).expect("logits");
        let st_a = ctx.upload(&0x1234_i32.to_le_bytes()).expect("st_a");
        let st_b = ctx.upload(&(-7_i32).to_le_bytes()).expect("st_b");
        let buffers = DrawBuffers::new(&ctx, 1, 32, 20).expect("draw buffers");
        assert!(buffers.pinned.borrow().is_none());
        let mut out = [0_i32; 2];
        let mismatch = buffers.draw_with_statuses(
            &ctx,
            &stream,
            &logits,
            &[route(&sampler(0.0, 1.0, 0), 0, 20, 32)],
            &[st_a.range(0, 4).expect("a")],
            &mut out,
        );
        assert!(matches!(mismatch, Err(EngError::BadRequest(_))));
        let bad_len = buffers.draw_with_statuses(
            &ctx,
            &stream,
            &logits,
            &[route(&sampler(0.0, 1.0, 0), 0, 20, 32)],
            &[st_a.range(0, 2).expect("short")],
            &mut out[..1],
        );
        assert!(matches!(bad_len, Err(EngError::BadRequest(_))));
        let drawn = buffers
            .draw_with_statuses(
                &ctx,
                &stream,
                &logits,
                &[route(&sampler(0.0, 1.0, 0), 0, 20, 32)],
                &[st_a.range(0, 4).expect("a"), st_b.range(0, 4).expect("b")],
                &mut out,
            )
            .expect("coalesced draw");
        assert_eq!(drawn, vec![3]);
        assert_eq!(out, [0x1234, -7]);
        let pinned_len = buffers.pinned.borrow().as_ref().expect("pinned").0.len();
        let live_after_first = ctx.live_bytes();
        out = [0_i32; 2];
        let drawn_again = buffers
            .draw_with_statuses(
                &ctx,
                &stream,
                &logits,
                &[route(&sampler(0.0, 1.0, 0), 0, 20, 32)],
                &[st_b.range(0, 4).expect("b"), st_a.range(0, 4).expect("a")],
                &mut out,
            )
            .expect("reused coalesced draw");
        assert_eq!(drawn_again, vec![3]);
        assert_eq!(out, [-7, 0x1234]);
        assert_eq!(
            buffers.pinned.borrow().as_ref().expect("pinned").0.len(),
            pinned_len
        );
        assert_eq!(ctx.live_bytes(), live_after_first);
        let refused = buffers.draw_with_statuses(
            &ctx,
            &stream,
            &logits,
            &[route(&sampler(1e-40, 1.0, 0), 0, 20, 32)],
            &[st_a.range(0, 4).expect("a"), st_b.range(0, 4).expect("b")],
            &mut out,
        );
        assert!(matches!(refused, Err(EngError::Backend { .. })));
    }

    #[test]
    #[ignore = "requires a CUDA device; run with --ignored, one per process"]
    fn a_device_shortlist_draw_skips_mask_alloc_and_reuses_scratch() {
        use crate::family::sampler::SamplingParams;
        assert!(crate::kernels::cuda::device_present(
            "a_device_shortlist_draw_skips_mask_alloc_and_reuses_scratch"
        ));
        let ctx = CudaContext::new().expect("context");
        let stream = ctx.stream().expect("stream");
        let mut row = [0.0_f32; 32];
        row[11] = 20.0;
        let bytes: Vec<u8> = row.into_iter().flat_map(f32::to_le_bytes).collect();
        let logits = ctx.upload(&bytes).expect("logits");
        let lazy = LazyMaskedDraw::default();
        let mut s = Sampler::new(SamplingParams::new(0.8, 0.9, 1).expect("params"), 42);
        let p1 = lazy
            .draw_shortlist_range(
                &ctx,
                &stream,
                logits.range(0, 32 * 4).expect("r"),
                &mut s,
                32,
            )
            .expect("first shortlist draw");
        assert_eq!(p1, 11);
        assert!(lazy.scratch.borrow().is_some());
        assert!(lazy.mask.borrow().is_none());
        let live_after_first = ctx.live_bytes();
        let p2 = lazy
            .draw_shortlist_range(
                &ctx,
                &stream,
                logits.range(0, 32 * 4).expect("r"),
                &mut s,
                32,
            )
            .expect("second shortlist draw");
        assert_eq!(p2, 11);
        assert!(lazy.mask.borrow().is_none());
        assert_eq!(ctx.live_bytes(), live_after_first);
        // Open-vocabulary top_k=0 path uses softmax-mass certificate on the same scratch.
        let mut s_open = Sampler::new(SamplingParams::new(0.8, 0.95, 0).expect("open"), 7);
        let p_open = lazy
            .draw_shortlist_range(
                &ctx,
                &stream,
                logits.range(0, 32 * 4).expect("r"),
                &mut s_open,
                32,
            )
            .expect("open shortlist draw");
        assert_eq!(p_open, 11);
        assert!(lazy.mask.borrow().is_none());
        assert_eq!(ctx.live_bytes(), live_after_first);
    }
}
