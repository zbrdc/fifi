//! Shared [`TokenStepper`] adapter over a resident device step.
//!
//! Tracks the consumed sequence position, the cache generation (bumped when a new sequence writes
//! at position 0 or after a full failure reset), and whether a step failed since the last full
//! clear. Greedy single-token steps pick on the device when the model has a resident embedding
//! table and the sampler does not need host logits; non-greedy requests with `top_k <= 20` or open
//! vocabulary draw via the host-equal device shortlist and softmax-mass certificate; other steps
//! read logits back to the host sampler. Host-memory denials (`EngError::MemoryPlan`) during
//! `keep` or `put_back` leave device state intact and do not latch failure.

use crate::EngError;
use crate::family::executor::SerialDecode;
use crate::family::mem::resource_ledger::{ResourceLedger, ResourceOwnerId, ResourceOwnerKind};
use crate::family::sampler::Sampler;
use crate::family::scoring::{CompactRow, TopLogprob};
use crate::family::session::{DecodeSession, Kept, StoreLimits, TokenStepper, sample_logits};
use crate::family::step::tail::{can_shortlist_sample, read_logits_row, sample_shortlist};
use crate::kernels::cuda::{CudaContext, DeviceBuffer, DeviceRange, DeviceStream};
use std::sync::Arc;

/// Builds the shared [`SerialDecode`] executor with prompt reuse and its initial [`DecodeSession`]
/// over a [`DeviceStepper`].
pub(crate) fn serial_reuse<D: DeviceStep>(
    stepper: DeviceStepper<D>,
    eos: Vec<u32>,
    vocab: usize,
    context: usize,
    chunk: usize,
) -> (SerialDecode<DeviceStepper<D>>, DecodeSession) {
    serial_reuse_limits(
        stepper,
        eos,
        vocab,
        context,
        chunk,
        crate::family::executor::KEPT_LIMITS,
    )
}

/// Like [`serial_reuse`], additionally attaching a shared versioned GGUF [`StepDiskTier`] when
/// `prefix_reuse` and the disk plan are enabled and the device exposes [`DeviceStep::step_state`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn serial_reuse_gguf_disk<D: DeviceStep>(
    device: D,
    eos: Vec<u32>,
    vocab: usize,
    context: usize,
    chunk: usize,
    family_dir: &'static str,
    adapter: &'static str,
    kv_cache: Option<&crate::family::kv_disk::KvCacheSettings>,
    prefix_reuse: bool,
    gguf_path: &std::path::Path,
    header: &crate::weights::GgufHeader,
    text_identity: &crate::tokenizer::TokenizerIdentity,
    position_encoding: &crate::family::step::layout::PositionEncoding,
    numeric_path: String,
) -> Result<(SerialDecode<DeviceStepper<D>>, DecodeSession), EngError> {
    let tier = if let Some((state, _)) = device.step_state() {
        let shape = state.snapshot_shape();
        crate::family::step::state_disk::open_serial_gguf_disk_tier(
            D::OPERATION,
            family_dir,
            adapter,
            kv_cache,
            prefix_reuse,
            gguf_path,
            header,
            text_identity,
            &shape,
            context,
            position_encoding,
            chunk,
            numeric_path,
        )?
    } else {
        None
    };
    if !prefix_reuse {
        return Ok((
            SerialDecode::new(DeviceStepper::over(device), eos, vocab, context),
            DecodeSession::default(),
        ));
    }
    let (mut exec, session) = serial_reuse(DeviceStepper::over(device), eos, vocab, context, chunk);
    if let Some(tier) = tier {
        exec = exec.with_disk_tier(tier);
    }
    Ok((exec, session))
}

/// Like [`serial_reuse`], with the kept-state store bounded by `limits`.
pub(crate) fn serial_reuse_limits<D: DeviceStep>(
    stepper: DeviceStepper<D>,
    eos: Vec<u32>,
    vocab: usize,
    context: usize,
    chunk: usize,
    limits: StoreLimits,
) -> (SerialDecode<DeviceStepper<D>>, DecodeSession) {
    let budget =
        crate::family::mem::host_store_budget(crate::family::mem::process_resident_bytes());
    let executor = SerialDecode::new(stepper, eos, vocab, context).with_reuse_limits(
        chunk,
        budget,
        crate::family::step::keep::admit,
        limits,
    );
    (executor, DecodeSession::default())
}

/// Device buffers of a single-token step for logits readback and host-equal shortlist sampling.
pub(crate) struct ShortlistIo<'a> {
    pub(crate) ctx: &'a CudaContext,
    pub(crate) stream: &'a DeviceStream,
    pub(crate) logits: &'a DeviceBuffer,
    pub(crate) scratch: &'a DeviceBuffer,
    pub(crate) vocab: usize,
}

/// Scores the resident `logits` row on the device for `selected` and returns the compact report.
/// One 60-byte host readback and one stream synchronization per call; the vocabulary row stays on
/// the card. `-inf` masks are skipped; NaN, `+inf`, a masked selected token, and fewer than two
/// unmasked ids are refused by [`CudaContext::row_score`].
#[cfg(feature = "native-cuda")]
pub(crate) fn compact_row_from_device(
    ctx: &CudaContext,
    stream: &DeviceStream,
    logits: &DeviceBuffer,
    vocab: usize,
    sampler_vocab: usize,
    selected: u32,
) -> Result<CompactRow, EngError> {
    let bytes = sampler_vocab
        .checked_mul(4)
        .ok_or_else(|| EngError::BadRequest("score: vocabulary overflows bytes".into()))?;
    compact_row_from_device_range(
        ctx,
        stream,
        logits.range(0, bytes)?,
        vocab,
        sampler_vocab,
        selected,
    )
}

/// The same reduction over a checked range of a resident row. Flash-Next holds its logits in a
/// slot of a shared arena, so the row starts at a non-zero offset of the arena buffer.
#[cfg(feature = "native-cuda")]
pub(crate) fn check_compact_vocab(vocab: usize, sampler_vocab: usize) -> Result<(), EngError> {
    if !(2..=vocab).contains(&sampler_vocab) {
        return Err(EngError::BadRequest(format!(
            "score: sampler vocabulary {sampler_vocab} is outside 2..={vocab}"
        )));
    }
    Ok(())
}

/// Validates a multi-row compact scoring batch (`inputs == selected`, `sampler_vocab` in bounds)
/// and reports whether `inputs` falls in the batched window `2..=limit`.
#[cfg(feature = "native-cuda")]
pub(crate) fn check_compact_batch(
    inputs: usize,
    selected: usize,
    vocab: usize,
    sampler_vocab: usize,
    limit: usize,
) -> Result<bool, EngError> {
    if inputs != selected {
        return Err(EngError::BadRequest(
            "score: compact batch input/selected length mismatch".into(),
        ));
    }
    if !(2..=limit).contains(&inputs) {
        return Ok(false);
    }
    check_compact_vocab(vocab, sampler_vocab)?;
    Ok(true)
}

#[cfg(feature = "native-cuda")]
pub(crate) fn compact_row_from_score(
    score: crate::kernels::cuda::resident::top_logits::RowScore,
) -> CompactRow {
    let top = score.top[..score.top_len]
        .iter()
        .map(|&(token, logprob)| TopLogprob {
            token,
            logprob: f64::from(logprob),
        })
        .collect();
    CompactRow {
        selected_logprob: f64::from(score.selected_logprob),
        entropy: f64::from(score.entropy),
        argmax: score.argmax,
        runner_up: score.runner_up,
        margin: f64::from(score.margin),
        top,
    }
}

/// Selects the index of the largest candidate scratch buffer (breaking ties in favor of the
/// earliest entry) so callers with small FFN scratch (e.g. Qwen3.6 `gu` = 4 MiB) reuse wider idle
/// post-walk buffers (e.g. `part` = 64 MiB) for batched LM-head scoring without extra VRAM.
#[cfg_attr(not(feature = "native-cuda"), allow(dead_code))]
pub(crate) fn select_largest_scratch_index(sizes: &[usize]) -> Option<usize> {
    sizes
        .iter()
        .enumerate()
        .fold(
            None,
            |best: Option<(usize, usize)>, (idx, &bytes)| match best {
                Some((_, best_bytes)) if best_bytes >= bytes => best,
                _ => Some((idx, bytes)),
            },
        )
        .map(|(idx, _)| idx)
}

#[cfg(feature = "native-cuda")]
pub(crate) struct BatchedNativeHead<'a> {
    pub(crate) ctx: &'a CudaContext,
    pub(crate) stream: &'a DeviceStream,
    pub(crate) hidden: DeviceRange<'a>,
    pub(crate) d: usize,
    pub(crate) eps: f32,
    pub(crate) output_norm: DeviceRange<'a>,
    pub(crate) head: &'a crate::kernels::cuda::NativeWeight,
    pub(crate) scratch: DeviceRange<'a>,
    pub(crate) selected: &'a [u32],
    pub(crate) sampler_vocab: usize,
}

#[cfg(feature = "native-cuda")]
pub(crate) fn disjoint_arena_scratch<'a>(
    arena: &'a crate::kernels::cuda::DeviceArena,
    keep: DeviceRange<'a>,
) -> Result<Option<DeviceRange<'a>>, EngError> {
    const ALIGN: usize = 256;
    let keep_start = keep.offset();
    let keep_end = keep
        .offset()
        .checked_add(keep.bytes())
        .and_then(|end| end.checked_next_multiple_of(ALIGN))
        .unwrap_or(arena.bytes());
    let prefix_len = keep_start & !(ALIGN - 1);
    let suffix_len = arena.bytes().saturating_sub(keep_end);
    if prefix_len >= suffix_len {
        if prefix_len == 0 {
            Ok(None)
        } else {
            Ok(Some(arena.view(0, prefix_len)?))
        }
    } else if suffix_len == 0 {
        Ok(None)
    } else {
        Ok(Some(arena.view(keep_end, suffix_len)?))
    }
}

#[cfg(feature = "native-cuda")]
pub(crate) fn score_arena_native_head_rows(
    (ctx, stream, arena): (
        &CudaContext,
        &DeviceStream,
        &crate::kernels::cuda::DeviceArena,
    ),
    hidden: DeviceRange<'_>,
    (d, eps): (usize, f32),
    (output_norm, head): (&DeviceBuffer, &crate::kernels::cuda::NativeWeight),
    (selected, sampler_vocab): (&[u32], usize),
) -> Result<Option<Vec<CompactRow>>, EngError> {
    let Some(scratch) = disjoint_arena_scratch(arena, hidden)? else {
        return Ok(None);
    };
    let stride = d
        .checked_mul(4)
        .ok_or_else(|| EngError::BadRequest("score: hidden stride overflows".into()))?;
    score_native_head_rows_batched(BatchedNativeHead {
        ctx,
        stream,
        hidden: hidden.slice(0, selected.len() * stride)?,
        d,
        eps,
        output_norm: output_norm.range(0, stride)?,
        head,
        scratch,
        selected,
        sampler_vocab,
    })
}

/// Scores `m` contiguous hidden rows through a native block-quantized LM head using multi-row
/// RMSNorm (`add_rmsnorm_q8`), column-invariant batched `matvec_native_invariant`, and parallel
/// multi-CTA `row_score_batch_launch` entirely inside caller-owned `scratch` (zero per-chunk
/// `cudaMalloc`). Returns `Ok(None)` without touching device state if `scratch` cannot fit at
/// least one batched tile.
#[cfg(feature = "native-cuda")]
pub(crate) fn score_native_head_rows_batched(
    args: BatchedNativeHead<'_>,
) -> Result<Option<Vec<CompactRow>>, EngError> {
    use crate::kernels::cuda::resident::{
        add_rmsnorm_q8::AddNormQ8Call, quantize_q8_1::q8_1_bytes,
    };
    const ALIGN: usize = 256;
    let align_up = |n: usize| n.checked_next_multiple_of(ALIGN);
    let m = args.selected.len();
    if m == 0 {
        return Ok(Some(Vec::new()));
    }
    let vocab = args.head.n_rows();
    check_compact_vocab(vocab, args.sampler_vocab)?;
    let row_bytes = args
        .d
        .checked_mul(4)
        .ok_or_else(|| EngError::BadRequest("score: hidden row overflows bytes".into()))?;
    let logits_row_bytes = vocab
        .checked_mul(4)
        .ok_or_else(|| EngError::BadRequest("score: vocabulary overflows bytes".into()))?;
    let Some(compact_span) = m.checked_mul(60).and_then(align_up) else {
        return Ok(None);
    };
    let avail = args.scratch.bytes();
    if compact_span >= avail {
        return Ok(None);
    }
    let max_b = m.min(CudaContext::ROW_SCORE_BATCH_MAX);
    let mut b = max_b;
    while b >= 1 {
        let fit = (|| -> Option<usize> {
            let norm_span = align_up(b.checked_mul(row_bytes)?)?;
            let q8_span = align_up(q8_1_bytes(args.d, b)?)?;
            let logits_span = b.checked_mul(logits_row_bytes)?;
            compact_span
                .checked_add(norm_span)?
                .checked_add(q8_span)?
                .checked_add(logits_span)
        })();
        if fit.is_some_and(|need| need <= avail) {
            break;
        }
        b /= 2;
    }
    if b == 0 {
        return Ok(None);
    }
    let compact_out = args.scratch.slice(0, m * 60)?;
    let norm_off = compact_span;
    let norm_span = align_up(b * row_bytes).expect("checked");
    let q8_off = norm_off + norm_span;
    let q8_span = align_up(q8_1_bytes(args.d, b).expect("checked")).expect("checked");
    let logits_off = q8_off + q8_span;

    for off in (0..m).step_by(b) {
        let take = b.min(m - off);
        let h_slice = args.hidden.slice(off * row_bytes, take * row_bytes)?;
        let norm_slice = args.scratch.slice(norm_off, take * row_bytes)?;
        let q8_bytes = q8_1_bytes(args.d, take)
            .ok_or_else(|| EngError::BadRequest("score: q8 batch overflows bytes".into()))?;
        let q8_slice = args.scratch.slice(q8_off, q8_bytes)?;
        let logits_slice = args.scratch.slice(logits_off, take * logits_row_bytes)?;
        args.ctx.add_rmsnorm_q8(
            args.stream,
            AddNormQ8Call {
                n: args.d,
                eps: args.eps,
                h: h_slice,
                delta: None,
                weight: args.output_norm,
                norm_out: norm_slice,
                q8: q8_slice,
                rows: take,
            },
        )?;
        args.ctx
            .matvec_native_invariant(args.stream, args.head, q8_slice, logits_slice, take)?;
        args.ctx.row_score_batch_launch(
            args.stream,
            logits_slice,
            vocab,
            args.sampler_vocab,
            &args.selected[off..off + take],
            compact_out.slice(off * 60, take * 60)?,
        )?;
    }
    Ok(Some(
        args.ctx
            .row_score_batch_readback_range(args.stream, compact_out, m, args.sampler_vocab)?
            .into_iter()
            .map(compact_row_from_score)
            .collect(),
    ))
}

#[cfg(feature = "native-cuda")]
pub(crate) fn score_chunk_rows<'a>(
    ctx: &CudaContext,
    stream: &DeviceStream,
    selected: &[u32],
    sampler_vocab: usize,
    mut head_logits: impl FnMut(usize) -> Result<DeviceRange<'a>, EngError>,
) -> Result<Vec<CompactRow>, EngError> {
    let m = selected.len();
    let out = ctx.allocate(m * 60)?;
    let bytes = sampler_vocab
        .checked_mul(4)
        .ok_or_else(|| EngError::BadRequest("score: vocabulary overflows bytes".into()))?;
    for (row, &sel) in selected.iter().enumerate() {
        let logits = head_logits(row)?;
        ctx.row_score_launch(
            stream,
            logits.slice(0, bytes)?,
            sampler_vocab,
            sel,
            out.range(row * 60, 60)?,
        )?;
    }
    Ok(ctx
        .row_score_batch_readback(stream, &out, m, sampler_vocab)?
        .into_iter()
        .map(compact_row_from_score)
        .collect())
}

#[cfg(feature = "native-cuda")]
pub(crate) fn compact_row_from_device_range(
    ctx: &CudaContext,
    stream: &DeviceStream,
    logits: DeviceRange<'_>,
    vocab: usize,
    sampler_vocab: usize,
    selected: u32,
) -> Result<CompactRow, EngError> {
    check_compact_vocab(vocab, sampler_vocab)?;
    let bytes = sampler_vocab
        .checked_mul(4)
        .ok_or_else(|| EngError::BadRequest("score: vocabulary overflows bytes".into()))?;
    let score = ctx.row_score(stream, logits.slice(0, bytes)?, sampler_vocab, selected)?;
    Ok(compact_row_from_score(score))
}

/// Model-specific device operations driven by [`DeviceStepper`].
pub(crate) trait DeviceStep {
    /// Operation label attached to backend and sampling errors.
    const OPERATION: &'static str;

    /// The layer visits of this device's visit list when it walks a core range more than
    /// once (`None` for a stock list).
    fn layer_visit_report(&self) -> Option<crate::sched::job::LayerVisitReport> {
        None
    }

    /// Feeds `tokens` starting at `pos` without running the output head.
    fn feed_rows(&mut self, tokens: &[u32], pos: usize) -> Result<(), EngError>;

    /// Runs one decode step at `pos`, leaving the logits row on the device.
    fn decode_to_logits(&mut self, _token: u32, _pos: usize) -> Result<(), EngError> {
        Err(EngError::BadRequest(
            "this device step does not implement decode_to_logits".into(),
        ))
    }

    /// Maximum batch size supported by [`Self::compact_rows_batch`].
    fn compact_batch_size(&self) -> usize {
        1
    }

    /// Feeds `inputs` starting at `pos` and scores each resulting row for `selected` without
    /// reading vocabulary rows back to the host. Returning `Ok(None)` leaves state unchanged.
    #[cfg(feature = "native-cuda")]
    fn compact_rows_batch(
        &mut self,
        _inputs: &[u32],
        _selected: &[u32],
        _pos: usize,
        _sampler_vocab: usize,
    ) -> Result<Option<Vec<CompactRow>>, EngError> {
        Ok(None)
    }

    /// Device context, stream, logits row and shortlist scratch of this step, when resident.
    fn shortlist_io(&self) -> Option<ShortlistIo<'_>> {
        None
    }

    /// Dormant KV recall telemetry snapshot when armed on this step (`None` when inactive).
    fn dormant_report(&self) -> Option<crate::sched::job::DormantReport> {
        None
    }

    /// Opt-in routed-MoE working-set heat and shadow eviction snapshot (`None` when inactive).
    fn moe_heat_report(&self) -> Option<crate::family::mem::moe_heat::MoeHeatReport> {
        None
    }

    /// Opt-in physical routed-MoE expert eviction controller snapshot (`None` when inactive).
    fn moe_evict_report(&self) -> Option<crate::family::mem::moe_evict::MoeEvictReport> {
        None
    }

    /// Active native KV transform on this step ([`KvTransformMeta::NONE`] when untransformed).
    fn kv_transform(&self) -> crate::family::kv_format::KvTransformMeta {
        crate::family::kv_format::KvTransformMeta::NONE
    }

    /// Post-sync hook called after a single-token decode step has completed on the device (or
    /// failed before sampling), allowing opt-in physical expert eviction to disarm its mailbox
    /// server and check device-side tiered faults.
    fn after_decode_sync(&self) -> Result<(), EngError> {
        Ok(())
    }

    /// Feeds one `token` at `pos` and returns the host logits row.
    fn logits(&mut self, token: u32, pos: usize) -> Result<Vec<f32>, EngError> {
        let decoded = self.decode_to_logits(token, pos);
        if decoded.is_err() {
            let _ = self.after_decode_sync();
        }
        decoded?;
        let Some(io) = self.shortlist_io() else {
            let _ = self.after_decode_sync();
            return Err(EngError::BadRequest(
                "this device step has no logits buffer".into(),
            ));
        };
        let res = read_logits_row(io.stream, io.logits, io.vocab);
        let post = self.after_decode_sync();
        let row = res?;
        post?;
        Ok(row)
    }

    /// Whether this device step has verified constraint-respecting sampling/readback on its
    /// backend.
    fn enforces_output_constraints(&self) -> bool {
        true
    }

    /// Whether [`Self::decode_token`] is available for on-device greedy picks.
    fn takes_tokens(&self) -> bool;

    /// Runs one greedy decode step on the device at `pos` over `sampler_vocab` ids.
    fn decode_token(
        &mut self,
        token: u32,
        pos: usize,
        sampler_vocab: usize,
    ) -> Result<u32, EngError>;

    /// Whether [`Self::sample_from_logits`] can draw non-greedy requests on the device via the
    /// host-equal shortlist and softmax-mass certificate.
    fn takes_shortlist(&self) -> bool {
        self.shortlist_io().is_some()
    }

    /// Draws one token from the logits row left on the device by [`Self::decode_to_logits`] via
    /// `sampler`'s host-equal shortlist or open-vocabulary certificate path.
    fn sample_from_logits(
        &self,
        sampler: &mut Sampler,
        sampler_vocab: usize,
    ) -> Result<u32, EngError> {
        let Some(io) = self.shortlist_io() else {
            let _ = self.after_decode_sync();
            return Err(EngError::BadRequest(
                "this device step has no shortlist scratch".into(),
            ));
        };
        if sampler_vocab == 0 || sampler_vocab > io.vocab {
            let _ = self.after_decode_sync();
            return Err(EngError::Backend {
                operation: Self::OPERATION,
                message: format!(
                    "logits row has {} entries, need at least {sampler_vocab}",
                    io.vocab
                ),
            });
        }
        let res = sample_shortlist(
            io.ctx,
            io.stream,
            io.logits,
            io.scratch,
            sampler,
            sampler_vocab,
        );
        let post = self.after_decode_sync();
        let picked = res?;
        post?;
        Ok(picked)
    }

    /// Full clear after a failed step: zeroes both running state and position-addressed cache.
    fn reset(&mut self) -> Result<(), EngError>;

    /// Clears only the running state so position-addressed cache rows stay for prefix reuse.
    fn reset_running(&mut self) -> Result<(), EngError>;

    /// Byte size of one kept running-state snapshot.
    fn kept_bytes(&self) -> u64;

    /// Snapshots the running state after `rows` positions.
    fn keep(&self, rows: usize) -> Result<Kept, EngError>;

    /// Restores a previously kept running-state snapshot.
    fn put_back(&mut self, kept: &Kept) -> Result<(), EngError>;

    /// Shared device [`State`] and execution [`DeviceStream`] when this device supports full
    /// self-contained snapshot export/import for restart-safe disk persistence.
    fn step_state(&self) -> Option<(&crate::family::step::state::State, &DeviceStream)> {
        None
    }

    /// Post-import hook (e.g. resetting a residual cursor) run right after importing a snapshot.
    fn after_state_import(&mut self) {}

    /// Whether this device supports self-contained full [`StateSnapshot`] export/import.
    fn supports_full_snapshot(&self) -> bool {
        self.step_state().is_some()
    }

    /// Exports a full device [`StateSnapshot`] at `rows` committed positions.
    fn export_snapshot(
        &self,
        rows: usize,
    ) -> Result<Option<crate::family::step::snapshot::StateSnapshot>, EngError> {
        match self.step_state() {
            Some((state, stream)) => state.export_cuda_snapshot(stream, rows).map(Some),
            None => Ok(None),
        }
    }

    /// Mutable variant of [`Self::export_snapshot`] for devices that must materialize small
    /// resident conv/recurrent tails into host state before packing a snapshot.
    fn export_snapshot_mut(
        &mut self,
        rows: usize,
    ) -> Result<Option<crate::family::step::snapshot::StateSnapshot>, EngError> {
        self.export_snapshot(rows)
    }

    /// Imports a full device [`StateSnapshot`] (including recurrent and attention planes).
    fn import_snapshot(
        &mut self,
        snap: &crate::family::step::snapshot::StateSnapshot,
    ) -> Result<(), EngError> {
        let Some((state, stream)) = self.step_state() else {
            return Err(EngError::BadRequest(
                "this device step does not support full state snapshots".into(),
            ));
        };
        state.import_cuda_snapshot(stream, snap)?;
        self.after_state_import();
        Ok(())
    }

    /// Variant of [`Self::import_snapshot`] that also passes the restored prefix `tokens` when
    /// available (used by `LoopStep` dormant recall to preserve causal chunk identity).
    fn import_snapshot_with_tokens(
        &mut self,
        snap: &crate::family::step::snapshot::StateSnapshot,
        _tokens: Option<&[u32]>,
    ) -> Result<(), EngError> {
        self.import_snapshot(snap)
    }

    /// Physical `(device_total_bytes, device_free_bytes, static_reserve_bytes)` bounds for
    /// [`ResourceLedger`] construction when this device owns an accelerator context.
    fn device_memory_bounds(&self) -> Option<(u64, u64, u64)> {
        let io = self.shortlist_io()?;
        let info = io.ctx.memory_info().ok()?;
        Some((info.total as u64, info.free as u64, 0))
    }

    /// Canonical shared physical-device ledger key when backed by a concrete accelerator context,
    /// allowing independent steppers on the same device to share one authoritative [`ResourceLedger`].
    fn device_ledger_key(&self) -> Option<String> {
        self.shortlist_io().map(|io| io.ctx.physical_device_key())
    }

    /// Returns the shared [`CompactedExpertStore`] when this device owns one, allowing
    /// [`DeviceStepper`] to bind and adopt its `LayerBlockTable` occupancy onto `ResourceLedger`.
    #[cfg(feature = "native-cuda")]
    fn compacted_expert_store(
        &self,
    ) -> Option<&crate::family::step::expert_store::CompactedExpertStore> {
        None
    }

    /// Returns an existing authoritative [`ResourceLedger`] already bound by this device (e.g.
    /// when VMM backing allocated against it during open), so [`DeviceStepper::over`] reuses it
    /// instead of constructing a second ledger.
    fn existing_resource_ledger(&self) -> Option<Arc<ResourceLedger>> {
        #[cfg(feature = "native-cuda")]
        if let Some(ledger) = self
            .compacted_expert_store()
            .filter(|s| s.is_vmm_backed())
            .and_then(crate::family::step::expert_store::CompactedExpertStore::resource_ledger)
        {
            return Some(ledger);
        }
        None
    }

    /// Reclassifies initial pre-allocated device KV, recurrent, and expert-store buffers onto
    /// `ledger` after the startup snapshot so [`DeviceStepper`] and [`PooledSessions`] conserve
    /// physical memory.
    fn adopt_initial_ledger(&self, ledger: &Arc<ResourceLedger>) {
        #[cfg(feature = "native-cuda")]
        if let Some((state, _)) = self.step_state() {
            let (global_kv, swa_kv, recurrent) = state.category_backed_bytes();
            ledger.adopt_preallocated_categories(
                ledger.canonical_device_domain(),
                global_kv,
                swa_kv,
                recurrent,
            );
        }
        #[cfg(feature = "native-cuda")]
        if let Some(store) = self.compacted_expert_store() {
            store.bind_resource_ledger(ledger, true);
        }
        #[cfg(not(feature = "native-cuda"))]
        let _ = ledger;
    }

    /// Owner-scoped variant of [`Self::adopt_initial_ledger`] that isolates per-stepper overlays
    /// and deducts unattributed startup baseline only when `is_new_shared` is true.
    fn adopt_initial_ledger_for_owner(
        &self,
        ledger: &Arc<ResourceLedger>,
        owner: ResourceOwnerId,
        is_new_shared: bool,
    ) {
        if self.step_state().is_some() || self.compacted_expert_store().is_some() {
            if let Some((state, _)) = self.step_state() {
                let (global_kv, swa_kv, recurrent) = state.category_backed_bytes();
                ledger.adopt_preallocated_categories_for_owner(
                    Some(owner),
                    ledger.canonical_device_domain(),
                    global_kv,
                    swa_kv,
                    recurrent,
                    is_new_shared,
                );
            }
            if let Some(store) = self.compacted_expert_store() {
                store.bind_resource_ledger(ledger, is_new_shared);
            }
        } else if is_new_shared {
            self.adopt_initial_ledger(ledger);
        }
    }

    /// Rebinds any device-resident resource tables onto a shared [`ResourceLedger`].
    fn bind_resource_ledger(&self, ledger: &Arc<ResourceLedger>) {
        #[cfg(feature = "native-cuda")]
        if let Some(store) = self.compacted_expert_store() {
            let adopt = store
                .resource_ledger()
                .is_none_or(|cur| !Arc::ptr_eq(&cur, ledger));
            store.bind_resource_ledger(ledger, adopt);
        }
        #[cfg(not(feature = "native-cuda"))]
        let _ = ledger;
    }
}

struct StepperOwnerDropGuard {
    ledger: Arc<ResourceLedger>,
    owner: ResourceOwnerId,
}

impl Drop for StepperOwnerDropGuard {
    fn drop(&mut self) {
        self.ledger.remove_owner_overlay(self.owner);
    }
}

/// Shared [`TokenStepper`] over any [`DeviceStep`].
pub(crate) struct DeviceStepper<D> {
    device: D,
    pos: usize,
    /// Counts sequences that started at position 0 and full clears after a failure.
    generation: u64,
    /// A step failed since the last full clear: what the cache planes hold is unknown.
    failed: bool,
    ledger: Arc<ResourceLedger>,
    owner_id: ResourceOwnerId,
    owner_guard: StepperOwnerDropGuard,
}

impl<D: DeviceStep> DeviceStepper<D> {
    pub(crate) fn over(device: D) -> Self {
        Self::over_with_ledger_opt(device, None)
    }

    /// Constructs a [`DeviceStepper`] explicitly attached to a pre-constructed shared
    /// [`ResourceLedger`] with its own isolated [`ResourceOwnerId`].
    pub(crate) fn over_with_ledger(device: D, ledger: Arc<ResourceLedger>) -> Self {
        Self::over_with_ledger_opt(device, Some(ledger))
    }

    fn over_with_ledger_opt(device: D, ledger_override: Option<Arc<ResourceLedger>>) -> Self {
        let dev_key = device.device_ledger_key();
        let (ledger, is_new_shared, from_existing) = match ledger_override {
            Some(explicit) => (explicit, false, false),
            None => match device.existing_resource_ledger() {
                Some(existing) => (existing, true, true),
                None => {
                    let bounds = device.device_memory_bounds();
                    let build = || {
                        let (total, free, reserve) = bounds.unwrap_or((0, 0, 0));
                        match ResourceLedger::try_from_current_host_with_device_key(
                            total,
                            free,
                            reserve,
                            dev_key.clone(),
                        ) {
                            Ok(l) => Arc::new(l),
                            Err(err) => {
                                eprintln!(
                                    "resource_ledger: fail-closed DeviceStepper ledger error: {}",
                                    err.describe()
                                );
                                Arc::new(ResourceLedger::from_current_host(0, 0, 0))
                            }
                        }
                    };
                    if let Some(ref key) = dev_key {
                        let (l, is_new) = ResourceLedger::shared_or_insert_for_device(key, build);
                        (l, is_new, false)
                    } else {
                        (build(), true, false)
                    }
                }
            },
        };
        let owner_id = ledger.register_owner(ResourceOwnerKind::Engine, D::OPERATION);
        if from_existing {
            device.adopt_initial_ledger(&ledger);
            #[cfg(feature = "native-cuda")]
            if let Some(store) = device.compacted_expert_store() {
                store.bind_resource_ledger(&ledger, true);
            }
        } else {
            device.adopt_initial_ledger_for_owner(&ledger, owner_id, is_new_shared);
        }
        device.bind_resource_ledger(&ledger);
        Self {
            device,
            pos: 0,
            generation: 0,
            failed: false,
            owner_guard: StepperOwnerDropGuard {
                ledger: Arc::clone(&ledger),
                owner: owner_id,
            },
            owner_id,
            ledger,
        }
    }
}

impl<D> DeviceStepper<D> {
    /// Returns the distinct [`ResourceOwnerId`] registered for this stepper on its [`ResourceLedger`].
    pub(crate) const fn ledger_owner_id(&self) -> ResourceOwnerId {
        self.owner_id
    }
    pub(crate) fn device(&self) -> &D {
        &self.device
    }

    pub(crate) fn device_mut(&mut self) -> &mut D {
        &mut self.device
    }

    /// Swaps the stepper's logical position and failure latch with an inactive sequence part.
    pub(crate) fn swap_part_cursor(&mut self, fed: &mut usize, failed: &mut bool) {
        std::mem::swap(&mut self.pos, fed);
        std::mem::swap(&mut self.failed, failed);
    }

    /// Whether a device step failed since the last full clear.
    pub(crate) fn is_failed(&self) -> bool {
        self.failed
    }

    /// Updates the stepper's logical position after restoring a full device state snapshot.
    pub(crate) fn set_restored_pos(&mut self, pos: usize) {
        self.pos = pos;
        self.failed = false;
    }

    /// Before a step at the stepper's position: a step at position 0 starts a sequence that
    /// writes over the rows of the one before.
    fn begin(&mut self) {
        if self.pos == 0 {
            self.generation += 1;
        }
    }

    /// Notes a failed step, so the next reset clears everything the device carries.
    fn checked<T>(&mut self, result: Result<T, EngError>) -> Result<T, EngError> {
        self.failed |= result.is_err();
        result
    }
}

impl<D: DeviceStep> TokenStepper for DeviceStepper<D> {
    const OPERATION: &'static str = D::OPERATION;

    fn stepper_layer_visit_report(&self) -> Option<crate::sched::job::LayerVisitReport> {
        self.device.layer_visit_report()
    }

    fn feed(&mut self, token: u32) -> Result<(), EngError> {
        self.feed_rows(&[token])
    }

    fn feed_rows(&mut self, tokens: &[u32]) -> Result<(), EngError> {
        self.begin();
        let fed = self.device.feed_rows(tokens, self.pos);
        self.checked(fed)?;
        self.pos += tokens.len();
        Ok(())
    }

    fn logits(&mut self, token: u32) -> Result<Vec<f32>, EngError> {
        self.begin();
        let row = self.device.logits(token, self.pos);
        let row = self.checked(row)?;
        self.pos += 1;
        Ok(row)
    }
    fn supports_compact_scoring(&self) -> bool {
        self.device.shortlist_io().is_some()
    }

    #[cfg(feature = "native-cuda")]
    fn compact_row(
        &mut self,
        token: u32,
        selected: u32,
        sampler_vocab: usize,
    ) -> Result<Option<CompactRow>, EngError> {
        self.begin();
        let Some(vocab) = self.device.shortlist_io().map(|io| io.vocab) else {
            return Ok(None);
        };
        if !(2..=vocab).contains(&sampler_vocab) {
            return Err(EngError::BadRequest(format!(
                "score: sampler vocabulary {sampler_vocab} is outside 2..={vocab}"
            )));
        }
        let decoded = self.device.decode_to_logits(token, self.pos);
        if decoded.is_err() {
            let _ = self.device.after_decode_sync();
        }
        self.checked(decoded)?;
        self.pos += 1;
        let result = {
            let io = self
                .device
                .shortlist_io()
                .expect("shortlist io was checked before the step");
            compact_row_from_device(
                io.ctx,
                io.stream,
                io.logits,
                io.vocab,
                sampler_vocab,
                selected,
            )
        };
        let score = self.checked(result)?;
        let post = self.device.after_decode_sync();
        self.checked(post)?;
        Ok(Some(score))
    }

    #[cfg(feature = "native-cuda")]
    fn compact_batch_size(&self) -> usize {
        self.device.compact_batch_size()
    }

    #[cfg(feature = "native-cuda")]
    fn compact_rows_batch(
        &mut self,
        inputs: &[u32],
        selected: &[u32],
        sampler_vocab: usize,
    ) -> Result<Option<Vec<CompactRow>>, EngError> {
        if inputs.len() != selected.len() {
            return Err(EngError::BadRequest(
                "score: batch inputs and selected tokens have different lengths".into(),
            ));
        }
        if inputs.is_empty() {
            return Ok(Some(Vec::new()));
        }
        self.begin();
        let Some(vocab) = self.device.shortlist_io().map(|io| io.vocab) else {
            return Ok(None);
        };
        check_compact_vocab(vocab, sampler_vocab)?;
        if inputs.len() == 1 {
            return self
                .compact_row(inputs[0], selected[0], sampler_vocab)
                .map(|row| row.map(|entry| vec![entry]));
        }
        let batch = self
            .device
            .compact_rows_batch(inputs, selected, self.pos, sampler_vocab);
        if batch.is_err() {
            let _ = self.device.after_decode_sync();
        }
        let Some(rows) = self.checked(batch)? else {
            return Ok(None);
        };
        self.pos += inputs.len();
        let post = self.device.after_decode_sync();
        self.checked(post)?;
        Ok(Some(rows))
    }

    /// A greedy pick is made on the device when the step holds the embedding table (after the
    /// first token records its top-2 margin) and no grammar bitmask is active. Non-greedy requests
    /// with `top_k` in `1..=20` or open-vocabulary `top_k == 0` draw via the host-equal device
    /// shortlist (+ softmax-mass certificate) when no grammar bitmask is active, reading only
    /// 176–240 bytes unless an open draw is uncertified. Pre-trigger device picks advance the
    /// lazy grammar trigger detector; requests with capture armed, an active grammar mask, or
    /// `top_k > 20` take the full logits row to the host sampler.
    fn next_token(
        &mut self,
        token: u32,
        sampler: &mut Sampler,
        sampler_vocab: usize,
    ) -> Result<u32, EngError> {
        let greedy_on_device =
            self.device.takes_tokens() && sampler.can_take_device_greedy(true, false);
        if greedy_on_device {
            self.begin();
            let picked = self.device.decode_token(token, self.pos, sampler_vocab);
            let picked = self.checked(picked)?;
            self.pos += 1;
            let accepted = sampler.accept_device_greedy(picked);
            self.checked(accepted)?;
            return Ok(picked);
        }
        if self.device.takes_shortlist()
            && !sampler.is_grammar_mask_active()
            && !sampler.has_logits_modifiers()
            && !sampler.wants_logprobs()
            && can_shortlist_sample(sampler)
        {
            self.begin();
            let decoded = self.device.decode_to_logits(token, self.pos);
            if decoded.is_err() {
                let _ = self.device.after_decode_sync();
            }
            self.checked(decoded)?;
            self.pos += 1;
            let picked = self.device.sample_from_logits(sampler, sampler_vocab);
            let picked = self.checked(picked)?;
            if sampler.is_constrained() {
                let observed = sampler.observe_external_token(picked);
                self.checked(observed)?;
            }
            return Ok(picked);
        }
        let logits = self.logits(token)?;
        let drawn = sample_logits(Self::OPERATION, &logits, sampler, sampler_vocab);
        self.checked(drawn)
    }

    fn fed(&self) -> usize {
        self.pos
    }

    fn enforces_output_constraints(&self) -> bool {
        self.device.enforces_output_constraints()
    }

    /// A new sequence: the running state returns to zeros and the cache rows stay, for a later
    /// request that returns to a kept state. After a failed step everything is cleared and no kept
    /// state matches any more.
    fn reset(&mut self) -> Result<(), EngError> {
        if self.failed {
            self.device.reset()?;
            self.generation += 1;
            self.failed = false;
        } else {
            let cleared = self.device.reset_running();
            self.checked(cleared)?;
        }
        self.pos = 0;
        Ok(())
    }

    fn kept_bytes(&self) -> Option<u64> {
        Some(self.device.kept_bytes())
    }

    fn keep(&mut self) -> Result<Kept, EngError> {
        let kept = self.device.keep(self.pos);
        // Host-memory denial during a D2H snapshot leaves device state untouched.
        if !matches!(kept, Err(EngError::MemoryPlan(_))) {
            return self.checked(kept);
        }
        kept
    }

    fn put_back(&mut self, kept: &Kept) -> Result<(), EngError> {
        let put = self.device.put_back(kept);
        if !matches!(put, Err(EngError::MemoryPlan(_))) {
            self.checked(put)?;
        } else {
            put?;
        }
        self.pos = kept.rows;
        Ok(())
    }

    fn kept_generation(&self) -> u64 {
        self.generation
    }

    fn supports_full_snapshot(&self) -> bool {
        self.device.supports_full_snapshot()
    }

    fn export_snapshot(
        &mut self,
    ) -> Result<Option<crate::family::step::snapshot::StateSnapshot>, EngError> {
        self.device.export_snapshot(self.pos)
    }

    fn import_snapshot(
        &mut self,
        snap: &crate::family::step::snapshot::StateSnapshot,
    ) -> Result<(), EngError> {
        let res = self.device.import_snapshot(snap);
        if !matches!(res, Err(EngError::MemoryPlan(_))) {
            self.checked(res)?;
        } else {
            res?;
        }
        self.generation += 1;
        self.pos = snap.fed();
        self.failed = false;
        Ok(())
    }

    fn dormant_report(&self) -> Option<crate::sched::job::DormantReport> {
        self.device.dormant_report()
    }

    fn moe_heat_report(&self) -> Option<crate::family::mem::moe_heat::MoeHeatReport> {
        self.device.moe_heat_report()
    }

    fn moe_evict_report(&self) -> Option<crate::family::mem::moe_evict::MoeEvictReport> {
        self.device.moe_evict_report()
    }

    fn kv_transform(&self) -> crate::family::kv_format::KvTransformMeta {
        self.device.kv_transform()
    }

    fn resource_ledger_arc(&self) -> Option<Arc<ResourceLedger>> {
        Some(Arc::clone(&self.ledger))
    }

    fn bind_resource_ledger(&mut self, ledger: &Arc<ResourceLedger>) {
        if !Arc::ptr_eq(&self.ledger, ledger) {
            self.ledger.remove_owner_overlay(self.owner_id);
            let new_owner = ledger.register_owner(ResourceOwnerKind::Engine, D::OPERATION);
            self.ledger = Arc::clone(ledger);
            self.owner_id = new_owner;
            self.owner_guard = StepperOwnerDropGuard {
                ledger: Arc::clone(ledger),
                owner: new_owner,
            };
            self.device
                .adopt_initial_ledger_for_owner(ledger, new_owner, false);
        }
        self.device.bind_resource_ledger(ledger);
    }
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use super::*;
    use crate::family::sampler::{Sampler, SamplingParams};

    #[derive(Default)]
    struct FakeDevice {
        takes_tokens: bool,
        takes_shortlist: bool,
        disable_output_constraints: bool,
        full_resets: usize,
        running_resets: usize,
        device_picks: usize,
        host_logits: usize,
        fail_keep: Cell<Option<EngError>>,
        fail_put_back: Option<EngError>,
        fail_feed: bool,
        fail_decode: bool,
        fail_reset_running: bool,
        fail_sample_token: bool,
        shortlist_decodes: usize,
    }

    impl DeviceStep for FakeDevice {
        const OPERATION: &'static str = "fake_device";

        fn enforces_output_constraints(&self) -> bool {
            !self.disable_output_constraints
        }

        fn feed_rows(&mut self, _tokens: &[u32], _pos: usize) -> Result<(), EngError> {
            if self.fail_feed {
                return Err(EngError::Backend {
                    operation: Self::OPERATION,
                    message: "injected feed error".into(),
                });
            }
            Ok(())
        }

        fn decode_to_logits(&mut self, _token: u32, _pos: usize) -> Result<(), EngError> {
            if self.fail_decode {
                return Err(EngError::Backend {
                    operation: Self::OPERATION,
                    message: "injected decode error".into(),
                });
            }
            self.shortlist_decodes += 1;
            Ok(())
        }

        fn logits(&mut self, _token: u32, _pos: usize) -> Result<Vec<f32>, EngError> {
            self.host_logits += 1;
            Ok(vec![0.0, 2.0, 1.0])
        }

        fn takes_tokens(&self) -> bool {
            self.takes_tokens
        }

        fn decode_token(
            &mut self,
            _token: u32,
            _pos: usize,
            _sampler_vocab: usize,
        ) -> Result<u32, EngError> {
            self.device_picks += 1;
            Ok(1)
        }

        fn takes_shortlist(&self) -> bool {
            self.takes_shortlist
        }

        fn sample_from_logits(
            &self,
            sampler: &mut Sampler,
            sampler_vocab: usize,
        ) -> Result<u32, EngError> {
            if self.fail_sample_token {
                return Err(EngError::Backend {
                    operation: Self::OPERATION,
                    message: "injected sample_from_logits error".into(),
                });
            }
            let ranked = [(1u32, 2.0f32), (2, 1.0), (0, 0.0)];
            if sampler.open_draw_on_device() {
                let top = 2.0_f64;
                let t = sampler.params().temperature();
                let mass: f64 = ranked
                    .iter()
                    .map(|&(_, l)| ((f64::from(l) - top) / t).exp())
                    .sum();
                sampler
                    .sample_open_shortlist(&ranked, sampler_vocab, mass, || Ok(vec![0.0, 2.0, 1.0]))
            } else {
                sampler.sample_shortlist(&ranked, sampler_vocab)
            }
        }

        fn reset(&mut self) -> Result<(), EngError> {
            self.full_resets += 1;
            Ok(())
        }

        fn reset_running(&mut self) -> Result<(), EngError> {
            if self.fail_reset_running {
                self.fail_reset_running = false;
                return Err(EngError::Backend {
                    operation: Self::OPERATION,
                    message: "injected reset_running error".into(),
                });
            }
            self.running_resets += 1;
            Ok(())
        }

        fn kept_bytes(&self) -> u64 {
            16
        }

        fn keep(&self, rows: usize) -> Result<Kept, EngError> {
            if let Some(err) = self.fail_keep.take() {
                return Err(err);
            }
            Ok(Kept {
                rows,
                parts: vec![vec![0u8; 16]],
            })
        }

        fn put_back(&mut self, _kept: &Kept) -> Result<(), EngError> {
            if let Some(err) = self.fail_put_back.take() {
                return Err(err);
            }
            Ok(())
        }
    }

    #[test]
    fn memory_plan_on_keep_or_put_back_does_not_latch_failure() {
        let mut step = DeviceStepper::over(FakeDevice::default());
        step.feed_rows(&[1, 2, 3]).unwrap();
        assert_eq!(step.kept_generation(), 1);
        assert_eq!(step.fed(), 3);

        step.device
            .fail_keep
            .set(Some(EngError::MemoryPlan("oom".into())));
        assert!(matches!(step.keep(), Err(EngError::MemoryPlan(_))));
        step.reset().unwrap();
        assert_eq!(step.device().full_resets, 0);
        assert_eq!(step.device().running_resets, 1);
        assert_eq!(step.kept_generation(), 1);

        let kept = Kept {
            rows: 2,
            parts: vec![vec![0u8; 16]],
        };
        step.device.fail_put_back = Some(EngError::MemoryPlan("oom".into()));
        assert!(matches!(step.put_back(&kept), Err(EngError::MemoryPlan(_))));
        assert_eq!(step.fed(), 0);
        step.reset().unwrap();
        assert_eq!(step.device().full_resets, 0);
        assert_eq!(step.device().running_resets, 2);

        step.put_back(&kept).unwrap();
        assert_eq!(step.fed(), 2);
    }

    #[test]
    fn backend_errors_on_keep_put_back_and_reset_running_latch_full_reset() {
        let mut step = DeviceStepper::over(FakeDevice::default());
        step.feed_rows(&[1, 2]).unwrap();
        let gen0 = step.kept_generation();

        step.device.fail_keep.set(Some(EngError::Backend {
            operation: "fake_device",
            message: "d2h failed".into(),
        }));
        assert!(step.keep().is_err());
        step.reset().unwrap();
        assert_eq!(step.device().full_resets, 1);
        assert_eq!(step.kept_generation(), gen0 + 1);

        let kept = Kept {
            rows: 2,
            parts: vec![vec![0u8; 16]],
        };
        step.device.fail_put_back = Some(EngError::Backend {
            operation: "fake_device",
            message: "h2d failed".into(),
        });
        assert!(step.put_back(&kept).is_err());
        assert_eq!(step.fed(), 0);
        step.reset().unwrap();
        assert_eq!(step.device().full_resets, 2);
        assert_eq!(step.kept_generation(), gen0 + 2);

        step.device.fail_reset_running = true;
        assert!(step.reset().is_err());
        step.reset().unwrap();
        assert_eq!(step.device().full_resets, 3);
        assert_eq!(step.kept_generation(), gen0 + 3);
    }

    #[test]
    fn backend_failure_latches_full_reset_and_bumps_generation() {
        let mut step = DeviceStepper::over(FakeDevice {
            fail_feed: true,
            ..FakeDevice::default()
        });
        assert!(step.feed_rows(&[1]).is_err());
        let gen_before = step.kept_generation();
        step.reset().unwrap();
        assert_eq!(step.device().full_resets, 1);
        assert_eq!(step.kept_generation(), gen_before + 1);
        step.reset().unwrap();
        assert_eq!(step.device().full_resets, 1);
        assert_eq!(step.device().running_resets, 1);
    }

    #[test]
    fn next_token_uses_device_pick_only_after_first_margin_on_greedy_without_capture() {
        let mut step = DeviceStepper::over(FakeDevice {
            takes_tokens: true,
            ..FakeDevice::default()
        });
        let mut greedy = Sampler::greedy();
        assert_eq!(step.next_token(0, &mut greedy, 3).unwrap(), 1);
        assert_eq!(step.device().host_logits, 1);
        assert_eq!(step.device().device_picks, 0);

        assert_eq!(step.next_token(1, &mut greedy, 3).unwrap(), 1);
        assert_eq!(step.device().host_logits, 1);
        assert_eq!(step.device().device_picks, 1);

        let _cap = greedy.arm_capture(4);
        assert_eq!(step.next_token(1, &mut greedy, 3).unwrap(), 1);
        assert_eq!(step.device().host_logits, 2);
        assert_eq!(step.device().device_picks, 1);

        let mut sampled = Sampler::new(SamplingParams::new(0.8, 1.0, 0).unwrap(), 7);
        step.next_token(1, &mut sampled, 3).unwrap();
        step.next_token(1, &mut sampled, 3).unwrap();
        assert_eq!(step.device().device_picks, 1);
        assert_eq!(step.device().host_logits, 4);
    }

    #[test]
    fn shortlist_routes_bounded_and_open_sampling_and_falls_back_otherwise() {
        let mut step = DeviceStepper::over(FakeDevice {
            takes_shortlist: true,
            ..FakeDevice::default()
        });
        // Bounded top_k in 1..=20 takes shortlist even on token 0 (and latches margin).
        let mut bounded = Sampler::new(SamplingParams::new(0.8, 0.9, 20).unwrap(), 42);
        let mut bounded_ref = Sampler::new(SamplingParams::new(0.8, 0.9, 20).unwrap(), 42);
        let got = step.next_token(0, &mut bounded, 3).unwrap();
        let want = bounded_ref.sample(&[0.0, 2.0, 1.0]).unwrap();
        assert_eq!(got, want);
        assert_eq!(bounded.rng_state(), bounded_ref.rng_state());
        assert_eq!(bounded.first_top2_margin(), bounded_ref.first_top2_margin());
        assert_eq!(step.device().shortlist_decodes, 1);
        assert_eq!(step.device().host_logits, 0);

        // Open-vocabulary top_k == 0 takes shortlist + mass certificate even on token 0.
        let mut open = Sampler::new(SamplingParams::new(0.8, 0.95, 0).unwrap(), 7);
        let mut open_ref = Sampler::new(SamplingParams::new(0.8, 0.95, 0).unwrap(), 7);
        let got = step.next_token(1, &mut open, 3).unwrap();
        let want = open_ref.sample(&[0.0, 2.0, 1.0]).unwrap();
        assert_eq!(got, want);
        assert_eq!(open.rng_state(), open_ref.rng_state());
        assert_eq!(open.first_top2_margin(), open_ref.first_top2_margin());
        assert_eq!(step.device().shortlist_decodes, 2);
        assert_eq!(step.device().host_logits, 0);

        // top_k > 20 falls back to host logits.
        let mut wide = Sampler::new(SamplingParams::new(0.8, 0.95, 21).unwrap(), 7);
        step.next_token(1, &mut wide, 3).unwrap();
        assert_eq!(step.device().shortlist_decodes, 2);
        assert_eq!(step.device().host_logits, 1);

        // Armed capture falls back to host logits even when top_k <= 20.
        let mut captured = Sampler::new(SamplingParams::new(0.8, 0.9, 10).unwrap(), 7);
        let _cap = captured.arm_capture(4);
        step.next_token(1, &mut captured, 3).unwrap();
        assert_eq!(step.device().shortlist_decodes, 2);
        assert_eq!(step.device().host_logits, 2);

        // Error in decode_to_logits leaves fed unchanged and latches full reset.
        let pos_before = step.fed();
        step.device.fail_decode = true;
        assert!(step.next_token(1, &mut bounded, 3).is_err());
        assert_eq!(step.fed(), pos_before);
        step.device.fail_decode = false;
        let gen0 = step.kept_generation();
        step.reset().unwrap();
        assert_eq!(step.device().full_resets, 1);
        assert_eq!(step.kept_generation(), gen0 + 1);

        // Error in sample_from_logits advances fed (token was consumed) and latches full reset.
        step.device.fail_sample_token = true;
        assert!(step.next_token(1, &mut bounded, 3).is_err());
        assert_eq!(step.fed(), 1);
        let gen1 = step.kept_generation();
        step.reset().unwrap();
        assert_eq!(step.device().full_resets, 2);
        assert_eq!(step.kept_generation(), gen1 + 1);
    }

    #[test]
    fn device_stepper_routes_active_grammar_to_host_masking_and_tracks_pre_trigger_device_picks() {
        use crate::tokenizer::{
            AllowedTokenSet, GrammarPhase, LazyGrammarConfig, LazyGrammarController,
        };

        // FakeDevice returns logits [0.0, 2.0, 1.0] (argmax = 1) and decode_token() = 1.
        // Trigger = [1, 1]; once triggered, only token 0 is allowed (disallowing argmax token 1).
        let mut step = DeviceStepper::over(FakeDevice {
            takes_tokens: true,
            takes_shortlist: true,
            ..FakeDevice::default()
        });
        let cfg = LazyGrammarConfig::new(3, 2, vec![1, 1]);
        let ctrl =
            LazyGrammarController::new(cfg, AllowedTokenSet::new(vec![0], vec![])).into_boxed();
        let mut greedy = Sampler::greedy().with_lazy_grammar(ctrl);

        assert!(greedy.is_constrained());
        assert!(!greedy.is_grammar_mask_active());

        // Token 0: first_top2_margin is None -> host logits picks 1, advancing trigger KMP 0 -> 1.
        assert_eq!(step.next_token(0, &mut greedy, 3).unwrap(), 1);
        assert_eq!(step.device().host_logits, 1);
        assert_eq!(step.device().device_picks, 0);
        assert!(!greedy.is_grammar_mask_active());

        // Token 1: still pre-trigger -> runs greedy on device, picks 1, observe_external_token
        // completes trigger [1, 1] and activates grammar masking!
        assert_eq!(step.next_token(1, &mut greedy, 3).unwrap(), 1);
        assert_eq!(step.device().host_logits, 1);
        assert_eq!(step.device().device_picks, 1);
        assert!(greedy.is_grammar_mask_active());
        assert_eq!(greedy.grammar_phase(), Some(&GrammarPhase::Constrained));

        // Token 2: grammar mask is active -> must bypass device greedy and route to host logits,
        // masking disallowed tokens 1 and 2 so token 0 is picked despite having the lowest logit!
        assert_eq!(step.next_token(1, &mut greedy, 3).unwrap(), 0);
        assert_eq!(step.device().host_logits, 2);
        assert_eq!(step.device().device_picks, 1);

        // Non-greedy shortlist path: pre-trigger uses device shortlist and tracks emitted token;
        // once active, bypasses shortlist and routes to host masking.
        let shortlist_cfg = LazyGrammarConfig::new(3, 2, vec![1]);
        let shortlist_ctrl =
            LazyGrammarController::new(shortlist_cfg, AllowedTokenSet::new(vec![0], vec![]))
                .into_boxed();
        let mut bounded = Sampler::new(SamplingParams::new(0.8, 0.9, 1).unwrap(), 7)
            .with_lazy_grammar(shortlist_ctrl);
        // top_k = 1 always picks top token 1 on the shortlist, firing trigger [1]!
        assert_eq!(step.next_token(0, &mut bounded, 3).unwrap(), 1);
        assert_eq!(step.device().shortlist_decodes, 1);
        assert_eq!(step.device().host_logits, 2);
        assert!(bounded.is_grammar_mask_active());

        // Next step bypasses shortlist and routes to host logits where only token 0 is allowed.
        assert_eq!(step.next_token(1, &mut bounded, 3).unwrap(), 0);
        assert_eq!(step.device().shortlist_decodes, 1);
        assert_eq!(step.device().host_logits, 3);
    }

    #[test]
    fn shared_device_steppers_share_ledger_serialize_concurrent_reserves_and_clean_on_drop() {
        use crate::family::mem::resource_ledger::{PhysicalMemoryDomain, ResourceCategory};
        struct KeyedFakeDevice {
            key: String,
            bounds: Option<(u64, u64, u64)>,
        }
        impl DeviceStep for KeyedFakeDevice {
            const OPERATION: &'static str = "keyed_fake";
            fn feed_rows(&mut self, _tokens: &[u32], _pos: usize) -> Result<(), EngError> {
                Ok(())
            }
            fn takes_tokens(&self) -> bool {
                false
            }
            fn decode_token(
                &mut self,
                _token: u32,
                _pos: usize,
                _sampler_vocab: usize,
            ) -> Result<u32, EngError> {
                Ok(0)
            }
            fn reset(&mut self) -> Result<(), EngError> {
                Ok(())
            }
            fn reset_running(&mut self) -> Result<(), EngError> {
                Ok(())
            }
            fn kept_bytes(&self) -> u64 {
                0
            }
            fn keep(&self, rows: usize) -> Result<Kept, EngError> {
                Ok(Kept {
                    rows,
                    parts: Vec::new(),
                })
            }
            fn put_back(&mut self, _kept: &Kept) -> Result<(), EngError> {
                Ok(())
            }
            fn device_memory_bounds(&self) -> Option<(u64, u64, u64)> {
                self.bounds
            }
            fn device_ledger_key(&self) -> Option<String> {
                Some(self.key.clone())
            }
        }

        // Unprobed device_memory_bounds == None stays fail-closed (0 device capacity).
        let unprobed = DeviceStepper::over(FakeDevice::default());
        let unprobed_ledger = unprobed.resource_ledger_arc().unwrap();
        assert_eq!(
            unprobed_ledger.domain_capacity(PhysicalMemoryDomain::DiscreteDevice),
            0
        );
        assert_eq!(
            unprobed_ledger.domain_headroom(PhysicalMemoryDomain::DiscreteDevice),
            0
        );
        drop(unprobed);

        const GIB: u64 = 1 << 30;
        let shared_key = format!("cuda:pci:0000:fc:{:02x}.0", std::process::id() & 0xff);
        let shared_backing = Arc::new(ResourceLedger::discrete(10 * GIB, 16 * GIB));
        let (s1, new1) = ResourceLedger::shared_or_insert_for_device(&shared_key, || {
            Arc::clone(&shared_backing)
        });
        assert!(new1);
        let step1 = DeviceStepper::over(KeyedFakeDevice {
            key: shared_key.clone(),
            bounds: Some((10 * GIB, 10 * GIB, 0)),
        });
        let step2 = DeviceStepper::over(KeyedFakeDevice {
            key: shared_key.clone(),
            bounds: Some((10 * GIB, 10 * GIB, 0)),
        });
        let l1 = step1.resource_ledger_arc().unwrap();
        let l2 = step2.resource_ledger_arc().unwrap();
        assert!(Arc::ptr_eq(&s1, &l1));
        assert!(Arc::ptr_eq(&l1, &l2));
        assert_ne!(step1.ledger_owner_id(), step2.ledger_owner_id());

        let ow1 = step1.ledger_owner_id();
        let ow2 = step2.ledger_owner_id();
        let winners = std::thread::scope(|scope| {
            let la = Arc::clone(&l1);
            let lb = Arc::clone(&l2);
            let t1 = scope.spawn(move || {
                la.try_reserve(
                    ow1,
                    PhysicalMemoryDomain::DiscreteDevice,
                    ResourceCategory::DenseWeights,
                    6 * GIB,
                )
            });
            let t2 = scope.spawn(move || {
                lb.try_reserve(
                    ow2,
                    PhysicalMemoryDomain::DiscreteDevice,
                    ResourceCategory::DenseWeights,
                    6 * GIB,
                )
            });
            let mut wins = Vec::new();
            for r in [t1.join().unwrap(), t2.join().unwrap()]
                .into_iter()
                .flatten()
            {
                wins.push(r);
            }
            wins
        });
        assert_eq!(winners.len(), 1);
        assert_eq!(
            l1.domain_headroom(PhysicalMemoryDomain::DiscreteDevice),
            4 * GIB
        );
        drop(winners);
        assert_eq!(
            l1.domain_headroom(PhysicalMemoryDomain::DiscreteDevice),
            10 * GIB
        );
        drop(step1);
        drop(step2);
    }

    #[test]
    fn device_stepper_delegates_enforces_output_constraints_and_honors_modifiers() {
        let mut step = DeviceStepper::over(FakeDevice {
            takes_tokens: true,
            disable_output_constraints: true,
            ..FakeDevice::default()
        });
        assert!(!step.enforces_output_constraints());
        step.device_mut().disable_output_constraints = false;
        assert!(step.enforces_output_constraints());

        // Latch margin on a greedy host step, then confirm modifiers and logprobs stand down
        // from device greedy picks so FakeDevice::logits runs instead of decode_token.
        let mut biased = Sampler::greedy().with_logit_bias(vec![(0, 10.0)]).unwrap();
        biased.sample(&[0.0, 2.0, 1.0]).unwrap();
        assert_eq!(step.next_token(0, &mut biased, 3).unwrap(), 0);
        assert_eq!(step.device().host_logits, 1);
        assert_eq!(step.device().device_picks, 0);

        let mut with_lp = Sampler::greedy().with_logprobs(Some(1)).unwrap();
        with_lp.sample(&[0.0, 2.0, 1.0]).unwrap();
        assert_eq!(with_lp.take_logprobs().len(), 1);
        assert_eq!(step.next_token(0, &mut with_lp, 3).unwrap(), 1);
        assert_eq!(step.device().host_logits, 2);
        assert_eq!(step.device().device_picks, 0);
        assert_eq!(with_lp.take_logprobs().len(), 1);
    }

    #[test]
    fn select_largest_scratch_index_picks_widest_idle_buffer() {
        assert_eq!(select_largest_scratch_index(&[]), None);
        // Qwen3.6 LoopStep: part=64 MiB, gu=4 MiB, proj=48 MiB -> selects part (0).
        assert_eq!(
            select_largest_scratch_index(&[64 << 20, 4 << 20, 48 << 20]),
            Some(0)
        );
        // Wide dense FFN LoopStep: part=64 MiB, gu=96 MiB, proj=48 MiB -> selects gu (1).
        assert_eq!(
            select_largest_scratch_index(&[64 << 20, 96 << 20, 48 << 20]),
            Some(1)
        );
        // Ties prefer the earliest candidate deterministically.
        assert_eq!(
            select_largest_scratch_index(&[64 << 20, 64 << 20, 32 << 20]),
            Some(0)
        );
    }
}

#[cfg(all(test, feature = "native-cuda"))]
mod compact_device_tests {
    use super::*;
    use crate::family::scoring::score_row;

    struct RowDevice {
        ctx: CudaContext,
        stream: DeviceStream,
        logits: DeviceBuffer,
        scratch: DeviceBuffer,
        vocab: usize,
    }

    impl DeviceStep for RowDevice {
        const OPERATION: &'static str = "fake_compact_row";

        fn feed_rows(&mut self, _tokens: &[u32], _pos: usize) -> Result<(), EngError> {
            Ok(())
        }

        fn takes_tokens(&self) -> bool {
            false
        }

        fn decode_token(
            &mut self,
            _token: u32,
            _pos: usize,
            _sampler_vocab: usize,
        ) -> Result<u32, EngError> {
            Err(EngError::BadRequest("fake: no greedy decode".into()))
        }

        fn reset(&mut self) -> Result<(), EngError> {
            Ok(())
        }

        fn reset_running(&mut self) -> Result<(), EngError> {
            Ok(())
        }

        fn kept_bytes(&self) -> u64 {
            0
        }

        fn keep(&self, _rows: usize) -> Result<Kept, EngError> {
            Err(EngError::BadRequest("fake: no kept state".into()))
        }

        fn put_back(&mut self, _kept: &Kept) -> Result<(), EngError> {
            Err(EngError::BadRequest("fake: no kept state".into()))
        }

        fn decode_to_logits(&mut self, _token: u32, _pos: usize) -> Result<(), EngError> {
            Ok(())
        }

        fn shortlist_io(&self) -> Option<ShortlistIo<'_>> {
            Some(ShortlistIo {
                ctx: &self.ctx,
                stream: &self.stream,
                logits: &self.logits,
                scratch: &self.scratch,
                vocab: self.vocab,
            })
        }
    }

    #[test]
    fn compact_row_reads_a_nonzero_offset_range() {
        if !crate::kernels::cuda::device_present("compact range adapter") {
            return;
        }
        let values: Vec<f32> = (0..32)
            .map(|i| ((i as f32) * 0.37 - 4.0).sin() * 2.0 + i as f32 * 0.03)
            .collect();
        let sampler_vocab = 24usize;
        let selected = 7u32;
        let prefix = 64usize;
        let ctx = CudaContext::new().expect("cuda context");
        let stream = ctx.stream().expect("cuda stream");
        let mut bytes = vec![0u8; prefix];
        for value in &values {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        let arena = ctx.upload(&bytes).expect("arena");
        let row = arena.range(prefix, sampler_vocab * 4).expect("row range");
        let got = compact_row_from_device_range(
            &ctx,
            &stream,
            row,
            values.len(),
            sampler_vocab,
            selected,
        )
        .expect("compact row");
        let want = score_row(0, &values, sampler_vocab, selected, 5).expect("host score");
        assert_eq!((got.argmax, got.runner_up), (want.argmax, want.runner_up));
        assert_eq!(got.top.len(), want.top_logprobs.len());
        assert!((got.selected_logprob - want.logprob).abs() < 1e-6);
    }

    #[test]
    fn device_stepper_compact_row_matches_the_host_reduction() {
        if !crate::kernels::cuda::device_present("compact stepper adapter") {
            return;
        }
        let mut values: Vec<f32> = (0..32)
            .map(|i| ((i as f32) * 0.37 - 4.0).sin() * 2.0 + i as f32 * 0.03)
            .collect();
        // The padded tail must not enter the normalizer or the reported ids.
        for (index, value) in values.iter_mut().enumerate().skip(24) {
            *value = 1_000.0 + index as f32;
        }
        let sampler_vocab = 24usize;
        let ctx = CudaContext::new().expect("cuda context");
        let stream = ctx.stream().expect("cuda stream");
        let mut bytes = Vec::with_capacity(values.len() * 4);
        for value in &values {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        let logits = ctx.upload(&bytes).expect("logits");
        let scratch = ctx.upload(&[0u8; 64]).expect("scratch");
        let device = RowDevice {
            ctx,
            stream,
            logits,
            scratch,
            vocab: values.len(),
        };
        let mut step = DeviceStepper::over(device);
        assert!(step.supports_compact_scoring());
        let selected = 7u32;
        let got = step
            .compact_row(selected, selected, sampler_vocab)
            .expect("compact row")
            .expect("compact row present");
        let want = score_row(0, &values, sampler_vocab, selected, 5).expect("host score");
        assert!((got.argmax as usize) < sampler_vocab);
        assert!((got.runner_up as usize) < sampler_vocab);
        assert!(
            got.top
                .iter()
                .all(|entry| (entry.token as usize) < sampler_vocab),
            "padded ids must not be reported: {got:?}"
        );
        assert!(
            step.compact_row(selected, 30, sampler_vocab).is_err(),
            "a selected id in the padded tail must be refused"
        );
        let within = |a: f64, b: f64| (a - b).abs() <= 1e-6 * a.abs().max(b.abs()).max(1.0);
        assert!(
            within(got.selected_logprob, want.logprob),
            "{got:?} {want:?}"
        );
        assert!(within(got.entropy, want.entropy), "{got:?} {want:?}");
        assert_eq!((got.argmax, got.runner_up), (want.argmax, want.runner_up));
        assert!(within(got.margin, want.margin), "{got:?} {want:?}");
        assert_eq!(got.top.len(), want.top_logprobs.len());
        for (device, host) in got.top.iter().zip(&want.top_logprobs) {
            assert_eq!(device.token, host.token);
            assert!(within(device.logprob, host.logprob), "{device:?} {host:?}");
        }
        assert!(step.fed() > 0, "the compact step consumed its prompt token");
        let began = std::time::Instant::now();
        for _ in 0..100 {
            let _ = step
                .compact_row(selected, selected, sampler_vocab)
                .expect("compact row");
        }
        let per_row = began.elapsed().as_secs_f64() * 1e3 / 100.0;
        eprintln!("compact row reduction + 60 B readback + sync: {per_row:.4} ms/row");
    }
}
