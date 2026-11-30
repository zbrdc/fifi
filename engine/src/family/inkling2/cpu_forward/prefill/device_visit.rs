//! Prompt visits run on the device prompt streams. The depth mixes, norms, attention, residual,
//! MLP input, routing, experts and both output convolutions stay on the device; the host reads
//! back each visit's statuses and expert grouping, and the last raw rows its convolution
//! histories keep. The core passes' prelude and message bank stay on the device too (`banked`
//! runs the visits that read the bank).

use super::super::prompt_streams::{MixTarget, PromptStreams};
use super::{
    Attention, CpuForward, EngError, GgufTextWeights, LayerVisit, MessageBank, PromptRow, Role,
    VisitState, attention_norm_name, bad, resident_mlp::Route,
};
use crate::family::inkling2::{
    cuda_projection::gguf::{PROMPT_TILES, attention::prefill},
    switches::Switch,
};
use crate::family::step::tail::Tail;
use crate::kernels::cuda::{
    CudaContext, DeviceBuffer, DeviceEvent, DeviceRange, DeviceStream, PinnedBuf,
    prefill::gemm_q::M_MAX,
    resident::{
        depth_attention::{MAX_BLOCKS, MAX_STATES},
        embed::EMBED_MAX_TOKENS,
    },
};

mod banked;

pub(super) use banked::banked_enabled;

const WORD: usize = size_of::<f32>();
/// Constant rows per visit: three attention queries (0..3) and norms (3..6), the MLP query (6)
/// and norm (7); banked visits add the three attention control queries (8..11) and the MLP
/// control query (11).
pub(super) const CONSTANTS: usize = 12;

/// Either a single-visit scratch buffer uploaded per visit (rollback path) or a pre-resolved
/// table holding all physical layers' 12 constant rows plus `embed_norm.weight` at the end.
enum VisitConstants {
    Scratch(DeviceBuffer),
    Table { buf: DeviceBuffer, layers: usize },
}

impl VisitConstants {
    fn slice_view(&self, physical: usize) -> (&DeviceBuffer, usize) {
        match self {
            Self::Scratch(buf) => (buf, 0),
            Self::Table { buf, .. } => (buf, physical * CONSTANTS),
        }
    }

    fn is_pre_resolved(&self) -> bool {
        matches!(self, Self::Table { .. })
    }

    fn embed_norm(&self, width: usize) -> Result<DeviceRange<'_>, EngError> {
        match self {
            Self::Table { buf, layers } => buf.range(layers * CONSTANTS * width * WORD, width * WORD),
            Self::Scratch(_) => Err(bad("visit constants table has no embed_norm row")),
        }
    }
}

/// A prompt's device streams and the planes its visits reuse.
pub(super) struct DevicePrompt {
    streams: PromptStreams,
    /// The streams at the first core pass's start, which each later pass restarts from.
    prelude: Option<PromptStreams>,
    /// The previous pass's streams, which a banked visit's controllers read.
    bank: Option<Bank>,
    /// Parked prelude/bank backing buffers reused across passes and chunks when workspace pooling is on.
    spare_prelude: Option<PromptStreams>,
    spare_bank: Option<PromptStreams>,
    stream: DeviceStream,
    ready: DeviceEvent,
    /// Each row's three attention inputs, packed.
    inputs: DeviceBuffer,
    /// Each row's MLP input (also reused as raw gathered-embedding scratch before visit 0).
    mlp: DeviceBuffer,
    constants: VisitConstants,
    /// Shared GPU embedding gatherer for chunk-level token seeding (reuses decode's `EmbedTable`).
    tail: Option<Tail>,
    /// The controller pairs of banked visits, allocated by the first.
    controls: Option<Controls>,
}

impl Drop for DevicePrompt {
    fn drop(&mut self) {
        let _ = self.stream.synchronize();
        if let Some(controls) = self.controls.as_mut()
            && controls.health_pinned.pending_stream().is_some()
        {
            let _ = controls.health_pinned.wait(&controls.health_done);
        }
    }
}

/// The message bank on the device: `MessageBank` of every row.
struct Bank {
    streams: PromptStreams,
    first_block: usize,
}

/// Each attention role's [input, message] pair per row (role-major), and two health words per
/// pair for the gates prepared from them.
struct Controls {
    pairs: DeviceBuffer,
    health: DeviceBuffer,
    health_pinned: PinnedBuf,
    health_done: DeviceEvent,
}

/// Drains borrowed CUDA streams on early error return before local buffers (such as
/// `PrefillConv`) are dropped. Disarmed on normal completion for zero happy-path overhead.
struct DrainGuard<'a, const N: usize> {
    streams: [Option<&'a DeviceStream>; N],
    armed: bool,
}

impl<'a, const N: usize> DrainGuard<'a, N> {
    fn new(streams: [Option<&'a DeviceStream>; N]) -> Self {
        Self {
            streams,
            armed: true,
        }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl<const N: usize> Drop for DrainGuard<'_, N> {
    fn drop(&mut self) {
        if self.armed {
            for stream in self.streams.into_iter().flatten() {
                let _ = stream.synchronize();
            }
        }
    }
}

impl DevicePrompt {
    /// Gathers `tokens` directly on the device via shared [`Tail`] and [`PromptStreams`]
    /// (`Depth::seed_rows`), reusing `pooled` buffers when they fit and pre-resolving all
    /// physical-layer visit constants once. Returns `None` when device embedding is disabled,
    /// unavailable, or does not fit in free VRAM.
    pub(super) fn open_or_reuse_tokens(
        pooled: &mut Option<Self>,
        forward: &CpuForward,
        weights: &GgufTextWeights,
        tokens: &[u32],
        peak: usize,
    ) -> Result<Option<Self>, EngError> {
        let Some((context, _)) = weights.resident_attention() else {
            return Ok(None);
        };
        let rows = tokens.len();
        let capacity = peak.min(MAX_BLOCKS);
        if !Switch::PrefillDeviceEmbed.on()
            || !Switch::PrefillDevicePrompt.on()
            || !prefill::enabled()
            || !super::prefill_projection_batch_enabled()
            || (!prefill::resident_query_enabled() && !prefill::device_side_enabled())
            || forward.draft_window_enabled()
            || !forward.taps.is_empty()
            || !(2..=MAX_STATES.min(EMBED_MAX_TOKENS)).contains(&rows)
        {
            return Ok(None);
        }
        let width = forward.hidden();
        if weights
            .resident_embedding_bytes(width, forward.spec.vocab_size as usize)?
            .is_none()
        {
            return Ok(None);
        }
        let had_embed = forward.has_shared_embedding();
        let embed = match forward.shared_embedding(context) {
            Ok(Some(embed)) => embed,
            Ok(None) | Err(EngError::MemoryPlan(_)) => return Ok(None),
            Err(error) => return Err(error),
        };
        let need_inputs = rows * 3 * width * WORD;
        let need_mlp = rows * width * WORD;
        if let Some(mut existing) = pooled.take() {
            existing.park_passes();
            if existing.inputs.bytes() >= need_inputs
                && existing.mlp.bytes() >= need_mlp
                && existing.constants.is_pre_resolved()
                && existing.streams.can_fit(rows, width, capacity)
                && existing
                    .tail
                    .as_ref()
                    .is_some_and(|tail| tail.chunk_capacity() >= rows)
            {
                let raw_rows = existing.mlp.range(0, need_mlp)?;
                let embed_norm = existing.constants.embed_norm(width)?;
                existing.tail.as_ref().unwrap().gather_chunk_rows(
                    context,
                    &existing.stream,
                    tokens,
                    width,
                    raw_rows,
                )?;
                let seeded = existing.streams.reload_from_device_rows(
                    context,
                    &existing.stream,
                    raw_rows,
                    (rows, width, capacity),
                    (embed_norm, forward.math.rms_norm_eps),
                )?;
                debug_assert!(seeded);
                return Ok(Some(existing));
            }
            drop(existing);
        }
        let opened = (|| {
            let stream = context.stream()?;
            let ready = context.event()?;
            // Allocate every device buffer before launching any async kernel work so an OOM
            // declines cleanly before touching the stream.
            let mut streams = PromptStreams::allocate_empty(context, (rows, width, capacity))?;
            let inputs = context.allocate(need_inputs)?;
            let mlp = context.allocate(need_mlp)?;
            let tail = Tail::from_shared_chunks(
                context,
                embed,
                forward.spec.vocab_size as usize,
                rows,
            )?;
            let constants = forward.upload_constants_table(context)?;
            // Declared after all local device buffers so an error drains `&stream` before drop.
            let mut guard = DrainGuard::new([Some(&stream)]);
            let raw_rows = mlp.range(0, need_mlp)?;
            let embed_norm = constants.embed_norm(width)?;
            tail.gather_chunk_rows(context, &stream, tokens, width, raw_rows)?;
            let seeded = streams.reload_from_device_rows(
                context,
                &stream,
                raw_rows,
                (rows, width, capacity),
                (embed_norm, forward.math.rms_norm_eps),
            )?;
            debug_assert!(seeded);
            guard.disarm();
            drop(guard);
            Ok::<_, EngError>(Self {
                streams,
                prelude: None,
                bank: None,
                spare_prelude: None,
                spare_bank: None,
                inputs,
                mlp,
                constants,
                tail: Some(tail),
                controls: None,
                stream,
                ready,
            })
        })();
        match opened {
            Ok(prompt) => Ok(Some(prompt)),
            Err(EngError::MemoryPlan(_)) => {
                if !had_embed {
                    forward.release_unshared_embedding();
                }
                Ok(None)
            }
            Err(error) => {
                if !had_embed {
                    forward.release_unshared_embedding();
                }
                Err(error)
            }
        }
    }

    /// Uploads the rows' streams, reusing `pooled` buffers when they fit, or declines when the
    /// device path or one it uses is off, or the prompt does not fit. `peak` is the most sealed
    /// blocks the coming visits reach.
    pub(super) fn open_or_reuse(
        pooled: &mut Option<Self>,
        forward: &CpuForward,
        weights: &GgufTextWeights,
        rows: &[PromptRow<'_>],
        peak: usize,
    ) -> Result<Option<Self>, EngError> {
        let Some((context, _)) = weights.resident_attention() else {
            return Ok(None);
        };
        let Some(first) = rows.first() else {
            return Ok(None);
        };
        let blocks = first.stream.block_count();
        let capacity = peak.min(MAX_BLOCKS);
        // The visits project and attend through the batched prefill bridge, so its switches
        // decline the device prompt as they decline the host's grouped visits.
        if !Switch::PrefillDevicePrompt.on()
            || !prefill::enabled()
            || !super::prefill_projection_batch_enabled()
            || (!prefill::resident_query_enabled() && !prefill::device_side_enabled())
            || forward.draft_window_enabled()
            || !(2..=MAX_STATES).contains(&rows.len())
            || blocks > capacity
            || !forward.taps.is_empty()
            || rows
                .iter()
                .any(|row| row.bank.is_some() || row.prelude.is_some() || row.journal.is_some())
        {
            return Ok(None);
        }
        let width = forward.hidden();
        let need_inputs = rows.len() * 3 * width * WORD;
        let need_mlp = rows.len() * width * WORD;
        let need_constants = CONSTANTS * width * WORD;
        let streams: Vec<_> = rows.iter().map(|row| &row.stream).collect();
        if let Some(mut existing) = pooled.take() {
            existing.park_passes();
            let constants_ok = match &existing.constants {
                VisitConstants::Scratch(buf) => buf.bytes() >= need_constants,
                VisitConstants::Table { .. } => true,
            };
            if existing.inputs.bytes() >= need_inputs
                && existing.mlp.bytes() >= need_mlp
                && constants_ok
                && existing
                    .streams
                    .reload(&existing.stream, &streams, capacity)?
            {
                return Ok(Some(existing));
            }
            // Drop the undersized pooled workspace before allocating a larger one so old and new
            // buffers never coexist in VRAM.
            drop(existing);
        }
        let opened = (|| {
            let stream = context.stream()?;
            let ready = context.event()?;
            Ok::<_, EngError>(Self {
                streams: PromptStreams::upload(context, &stream, &streams, capacity)?,
                prelude: None,
                bank: None,
                spare_prelude: None,
                spare_bank: None,
                inputs: context.allocate(need_inputs)?,
                mlp: context.allocate(need_mlp)?,
                constants: VisitConstants::Scratch(context.allocate(need_constants)?),
                tail: None,
                controls: None,
                stream,
                ready,
            })
        })();
        match opened {
            Ok(prompt) => Ok(Some(prompt)),
            Err(EngError::MemoryPlan(_)) => Ok(None),
            Err(error) => Err(error),
        }
    }

    /// Parks any active prelude/bank buffers into spares without freeing device memory.
    pub(super) fn park_passes(&mut self) {
        if let Some(prelude) = self.prelude.take() {
            self.spare_prelude = Some(prelude);
        }
        if let Some(bank) = self.bank.take() {
            self.spare_bank = Some(bank.streams);
        }
    }

    /// `PromptRow::begin_pass` of every row: the first pass keeps a prelude of the streams,
    /// a later one banks the streams and restarts them from the prelude. A failed allocation
    /// declines, with the streams unchanged.
    pub(super) fn begin_pass(
        &mut self,
        context: &CudaContext,
        pass: usize,
    ) -> Result<bool, EngError> {
        let reuse = Switch::PrefillWorkspacePool.on();
        let begun = if pass == 0 {
            let copied = if reuse && let Some(mut spare) = self.spare_prelude.take() {
                if self.streams.copy_into(context, &self.stream, &mut spare)? {
                    self.prelude = Some(spare);
                    true
                } else {
                    drop(spare);
                    false
                }
            } else {
                false
            };
            if copied {
                Ok(())
            } else {
                self.streams
                    .duplicate(context, &self.stream)
                    .map(|prelude| self.prelude = Some(prelude))
            }
        } else {
            // Sticky health on the outgoing bank must be checked before pass > 1 overwrites or
            // drops it when per-visit checks are deferred.
            if Switch::PrefillEventSync.on()
                && let Some(bank) = &self.bank
            {
                bank.streams.check(&self.stream)?;
            }
            let Some(prelude) = &self.prelude else {
                return Ok(false);
            };
            let first_block = prelude.blocks() + 1;
            let reused = if reuse {
                if let Some(bank) = self.bank.as_mut() {
                    if prelude.copy_into(context, &self.stream, &mut bank.streams)? {
                        std::mem::swap(&mut self.streams, &mut bank.streams);
                        bank.first_block = first_block;
                        true
                    } else {
                        false
                    }
                } else if let Some(mut dst) = self.spare_bank.take() {
                    if prelude.copy_into(context, &self.stream, &mut dst)? {
                        let streams = std::mem::replace(&mut self.streams, dst);
                        self.bank = Some(Bank {
                            streams,
                            first_block,
                        });
                        true
                    } else {
                        drop(dst);
                        false
                    }
                } else {
                    false
                }
            } else {
                false
            };
            if reused {
                Ok(())
            } else {
                prelude.duplicate(context, &self.stream).map(|restart| {
                    let streams = std::mem::replace(&mut self.streams, restart);
                    self.bank = Some(Bank {
                        streams,
                        first_block,
                    });
                })
            }
        };
        match begun {
            Ok(()) => Ok(true),
            Err(EngError::MemoryPlan(_)) => Ok(false),
            Err(error) => Err(error),
        }
    }

    /// Whether the visits read the message bank.
    pub(super) fn banked(&self) -> bool {
        self.bank.is_some()
    }

    /// The coda reads neither the prelude nor the bank. When per-visit health checks are
    /// deferred, validates the streams, prelude and bank before parking or dropping them.
    pub(super) fn end_passes(&mut self) -> Result<(), EngError> {
        if Switch::PrefillEventSync.on() {
            self.check()?;
        }
        if Switch::PrefillWorkspacePool.on() {
            self.park_passes();
        } else {
            self.prelude = None;
            self.bank = None;
        }
        Ok(())
    }

    /// Fails when a launch on the device streams, prelude or bank saw a value that was not
    /// finite: the checks [`Self::materialize`] makes, without the download.
    pub(super) fn check(&self) -> Result<(), EngError> {
        self.streams.check(&self.stream)?;
        if let Some(prelude) = &self.prelude {
            prelude.check(&self.stream)?;
        }
        if let Some(bank) = &self.bank {
            bank.streams.check(&self.stream)?;
        }
        Ok(())
    }

    /// Writes the device streams, prelude and bank back into `rows` (populating `rows` if lazy
    /// device embedding skipped upfront host `PromptRow` creation).
    pub(super) fn materialize<'a>(
        &self,
        rows: &mut Vec<PromptRow<'a>>,
        taps: &'a [usize],
        hidden: usize,
    ) -> Result<(), EngError> {
        let expected = if rows.is_empty() {
            self.streams.rows()
        } else {
            rows.len()
        };
        let download = |streams: &PromptStreams| {
            let streams = streams.download(&self.stream)?;
            if streams.len() != expected {
                return Err(bad("device prompt streams lost a row"));
            }
            Ok(streams)
        };
        let streams = download(&self.streams)?;
        let mut preludes = self
            .prelude
            .as_ref()
            .map(download)
            .transpose()?
            .map(Vec::into_iter);
        let mut banks = self
            .bank
            .as_ref()
            .map(|bank| Ok::<_, EngError>((download(&bank.streams)?.into_iter(), bank.first_block)))
            .transpose()?;
        if rows.is_empty() {
            rows.reserve(expected);
            for stream in streams {
                rows.push(PromptRow {
                    stream,
                    prelude: preludes.as_mut().and_then(Iterator::next),
                    bank: banks.as_mut().and_then(|(banks, first_block)| {
                        banks.next().map(|stream| MessageBank {
                            first_block: *first_block,
                            stream,
                        })
                    }),
                    taps: super::TapRow::new(taps, hidden),
                    journal: None,
                });
            }
            return Ok(());
        }
        for (row, stream) in rows.iter_mut().zip(streams) {
            row.stream = stream;
            row.prelude = preludes.as_mut().and_then(Iterator::next);
            row.bank = banks.as_mut().and_then(|(banks, first_block)| {
                banks.next().map(|stream| MessageBank {
                    first_block: *first_block,
                    stream,
                })
            });
        }
        Ok(())
    }
}

/// Rows of the next projection launch, of `left` rows and a stage of `capacity`: the
/// tensor-core GEMM takes all it can hold, the exact kernels a whole prompt tile or what is left. Each row's outputs do not depend on the count.
pub(super) fn projection_rows(left: usize, capacity: usize, tensor_core: bool) -> usize {
    let rows = left.min(capacity);
    if tensor_core {
        return rows.min(M_MAX);
    }
    PROMPT_TILES
        .into_iter()
        .find(|&tile| rows >= tile)
        .unwrap_or(rows)
}

#[test]
fn exact_projections_take_whole_visit_tiles() {
    let runs = |mut left: usize, capacity, tensor_core| {
        let mut runs = Vec::new();
        while left > 0 {
            let rows = projection_rows(left, capacity, tensor_core);
            runs.push(rows);
            left -= rows;
        }
        runs
    };
    assert_eq!(runs(1024, 1024, false), [512, 512]);
    assert_eq!(runs(512, 1024, false), [512]);
    assert_eq!(runs(511, 1024, false), [256, 128, 64, 63]);
    assert_eq!(runs(512, 100, false), [64; 8]);
    assert_eq!(runs(30, 1024, false), [30]);
    assert_eq!(runs(512, 1024, true), [512]);
    assert_eq!(runs(512, 300, true), [300, 212]);
    assert_eq!(runs(2048, 2048, true), [2048]);
    assert_eq!(runs(5000, 5000, true), [M_MAX, 5000 - M_MAX]);
}

fn constant_at(
    constants: &DeviceBuffer,
    base_row: usize,
    index: usize,
    width: usize,
) -> Result<DeviceRange<'_>, EngError> {
    constants.range((base_row + index) * width * WORD, width * WORD)
}

impl CpuForward {
    /// Runs an unbanked prompt visit on the device prompt streams. Returns false, with nothing
    /// advanced, when the visit cannot run there.
    pub(super) fn device_prompt_visit(
        &self,
        visit: LayerVisit,
        state: &mut VisitState,
        prompt: &mut DevicePrompt,
        weights: &GgufTextWeights,
        (layer, prefix): (&str, &str),
    ) -> Result<bool, EngError> {
        let rows = prompt.streams.rows();
        let width = self.hidden();
        let physical = visit.weight_layer;
        let experts = self.spec.n_routed_experts as usize;
        let router = format!("{prefix}.gate.weight");
        let expert_names = [
            format!("{prefix}.experts.w13_weight"),
            format!("{prefix}.experts.w2_weight"),
        ];
        let names = expert_names.each_ref().map(String::as_str);
        let caps = [self.math.mlp_gate_softcap, self.math.mlp_up_softcap];
        let seal = physical.is_multiple_of(self.spec.n_layers_per_attn_res_block);
        if (seal && !prompt.streams.has_room())
            || weights.resident_prefill_router_shape(physical as u32, &router, rows)
                != Some([experts, width])
        {
            return Ok(false);
        }
        let Some((context, attention)) = weights.resident_attention() else {
            return Ok(false);
        };
        let Some(bridge) = self.prefill_bridge(layer, visit, prefill::resident_query_enabled())?
        else {
            return Ok(false);
        };
        let keep = bridge.keep();
        let widths = [width; 3];
        let Some(projector) = self.attention_requests(layer, visit.attention, |calls| {
            weights.prefill_projection(widths, calls)
        })?
        else {
            return Ok(false);
        };
        let projected = projector.capacity_for(widths, keep)?;
        if bridge.tile_capacity().min(projected) < 2 {
            return Ok(false);
        }
        let Some(mut conv) = bridge.admit_conv(self, state, rows)? else {
            return Ok(false);
        };
        let Some(mut mlp_conv) = self.admit_prompt_mlp_conv(state, layer, rows)? else {
            return Ok(false);
        };
        let dims = [rows, self.spec.num_experts_per_tok as usize, width, experts];
        if !weights.admit_resident_prefill_experts(names, physical as u32, dims, caps)? {
            return Ok(false);
        }
        if !prompt.constants.is_pre_resolved() {
            self.upload_visit_constants(prompt, visit, layer, false)?;
        }
        let (const_buf, const_base) = prompt.constants.slice_view(physical);
        let bias = self.weights.vec(&format!("{prefix}.gate.bias"), experts)?;
        let eps = self.math.rms_norm_eps;
        let event_sync = Switch::PrefillEventSync.on();
        // From here the visit advances state; a failure is an error, not a decline.
        // Declared after `conv` and `mlp_conv` so an early error drains in-flight streams
        // before local device buffers drop.
        let mut guard = DrainGuard::new([
            Some(&prompt.stream),
            Some(attention.stream()),
            Some(projector.stream()),
        ]);
        let local = visit.attention == Attention::Local;
        let row_words = 3 * width;
        for role in 0..3 {
            // Local roles share the first role's input, as `attention_inputs_scalar` does.
            let source = if local { 0 } else { role };
            prompt.streams.mix(
                context,
                &prompt.stream,
                MixTarget {
                    query: (visit.weight_layer > 0)
                        .then(|| constant_at(const_buf, const_base, source, width))
                        .transpose()?,
                    norm: Some((constant_at(const_buf, const_base, 3 + source, width)?, eps)),
                    first_block: 0,
                    out: prompt
                        .inputs
                        .range(role * width * WORD, ((rows - 1) * row_words + width) * WORD)?,
                    stride: row_words,
                },
            )?;
        }
        if event_sync {
            prompt.stream.record(&prompt.ready)?;
            projector.wait_event(&prompt.ready)?;
        } else {
            prompt.stream.synchronize()?;
        }
        let mut first = 0;
        while first < rows {
            // The attention splits each projected run into its own tiles.
            let count = projection_rows(
                rows - first,
                projected,
                Switch::PrefillTensorCoreProjections.on(),
            );
            let x = prompt
                .inputs
                .range(first * row_words * WORD, count * row_words * WORD)?;
            let (host, side, ready) = if event_sync {
                projector.tile_device_event(x, (count, widths), keep)?
            } else {
                let (host, side) = projector.tile_device(x, (count, widths), keep)?;
                (host, side, None)
            };
            if let Some(ev) = ready {
                bridge.wait_event(ev)?;
            }
            if !bridge
                .consume(self, state, host, side, Some((&mut conv, false)))?
                .is_empty()
            {
                return Err(bad("unexpected device prompt attention readback"));
            }
            first += count;
        }
        let attended = conv.convolved_plane()?;
        if seal {
            prompt.streams.seal(context, &prompt.stream, attended)?;
        } else {
            prompt.streams.add(context, &prompt.stream, attended)?;
        }
        let activations = prompt.mlp.range(0, rows * width * WORD)?;
        prompt.streams.mix(
            context,
            &prompt.stream,
            MixTarget {
                query: Some(constant_at(const_buf, const_base, 6, width)?),
                norm: Some((constant_at(const_buf, const_base, 7, width)?, eps)),
                first_block: 0,
                out: activations,
                stride: width,
            },
        )?;
        let route = Route {
            physical: physical as u32,
            weights,
            router: &router,
            bias: &bias,
            experts: &expert_names,
            caps,
        };
        if event_sync {
            prompt.stream.record(&prompt.ready)?;
            route.dispatch_after(
                self,
                rows,
                activations,
                Some(mlp_conv.expert_destination()?),
                Some(&prompt.ready),
            )?;
            let conv_done = attention.enqueue_prefill_expert_conv(context, &mut mlp_conv)?;
            prompt.stream.wait(conv_done)?;
            prompt
                .streams
                .add(context, &prompt.stream, mlp_conv.convolved_plane()?)?;
            prompt.stream.record(&prompt.ready)?;
            self.publish_visit_conv_tails_checked(state, conv, mlp_conv, &prompt.ready)?;
        } else {
            // The attention plane is free once the residual has read it.
            prompt.stream.synchronize()?;
            bridge.publish_conv_tail(state, conv)?;
            route.dispatch(
                self,
                rows,
                activations,
                Some(mlp_conv.expert_destination()?),
            )?;
            attention.finish_prefill_expert_conv(context, &mut mlp_conv)?;
            prompt
                .streams
                .add(context, &prompt.stream, mlp_conv.convolved_plane()?)?;
            prompt.stream.synchronize()?;
            prompt.streams.check(&prompt.stream)?;
            self.publish_prompt_mlp_tail(state, mlp_conv)?;
        }
        guard.disarm();
        static USED: std::sync::Once = std::sync::Once::new();
        USED.call_once(|| eprintln!("Inkling CUDA kept prompt depth streams on the device"));
        Ok(true)
    }

    /// Pre-resolves every physical layer's 12 visit-constant rows plus `model.llm.embed_norm.weight`
    /// into one device table, uploaded once per pooled `DevicePrompt` (~2.54 MiB for Inkling 2 Mini).
    fn upload_constants_table(&self, context: &CudaContext) -> Result<VisitConstants, EngError> {
        let width = self.hidden();
        let layers = self.spec.stored_layers();
        let total_rows = layers * CONSTANTS + 1;
        let mut words = vec![0.0f32; total_rows * width];
        let core = &self.spec.core;
        for physical in 0..layers {
            let layer = format!("model.llm.layers.{physical}");
            let local = self.spec.local_layer_ids.binary_search(&physical).is_ok();
            let banked = core.num_passes > 1 && (core.core_start..core.core_end).contains(&physical);
            self.fill_visit_constants(
                &mut words[physical * CONSTANTS * width..][..CONSTANTS * width],
                physical,
                &layer,
                local,
                banked,
            )?;
        }
        let embed_norm = self.weights.vec("model.llm.embed_norm.weight", width)?;
        words[layers * CONSTANTS * width..][..width].copy_from_slice(&embed_norm);
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_ne_bytes()).collect();
        Ok(VisitConstants::Table {
            buf: context.upload(&bytes)?,
            layers,
        })
    }

    pub(super) fn fill_visit_constants(
        &self,
        words: &mut [f32],
        physical: usize,
        layer: &str,
        local: bool,
        banked: bool,
    ) -> Result<(), EngError> {
        let width = self.hidden();
        let roles = if local { 1 } else { 3 };
        let mut put = |index: usize, values: &[f32]| {
            words[index * width..][..width].copy_from_slice(values);
        };
        if let Some(query) = physical.checked_sub(1) {
            for role in 0..roles {
                let name = format!("model.llm.attn_res.attn_queries.{query}");
                put(role, &self.weights.row(&name, role, width)?);
            }
        }
        for role in 0..roles {
            put(
                3 + role,
                &self
                    .weights
                    .vec(&attention_norm_name(layer, local, role), width)?,
            );
        }
        put(
            6,
            &self
                .weights
                .vec(&format!("model.llm.attn_res.mlp_queries.{physical}"), width)?,
        );
        put(
            7,
            &self
                .weights
                .vec(&format!("{layer}.mlp_norm.weight"), width)?,
        );
        if banked {
            let roles = [Role::Query, Role::Key, Role::Value, Role::Mlp];
            for (index, role) in (8..).zip(roles) {
                put(index, &self.control_query(physical, role)?);
            }
        }
        Ok(())
    }

    /// The visit's attention queries and norms (one role on local visits), its MLP query and
    /// norm, and on a banked visit the control queries, in the order of [`CONSTANTS`].
    fn upload_visit_constants(
        &self,
        prompt: &DevicePrompt,
        visit: LayerVisit,
        layer: &str,
        banked: bool,
    ) -> Result<(), EngError> {
        let VisitConstants::Scratch(buf) = &prompt.constants else {
            return Ok(());
        };
        let width = self.hidden();
        let mut words = vec![0.0; CONSTANTS * width];
        self.fill_visit_constants(
            &mut words,
            visit.weight_layer,
            layer,
            visit.attention == Attention::Local,
            banked,
        )?;
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_ne_bytes()).collect();
        // Queued behind the previous visit's reads on the prompt stream; the controllers on
        // their own stream read the constants only after the prompt stream's next synchronize
        // or `prompt.ready` event wait.
        buf.write_at_enqueue(&prompt.stream, 0, &bytes)
    }
}
