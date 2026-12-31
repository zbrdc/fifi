//! The walk of the Loop trunk over a chunk of rows, and the mixers of a chunk of several rows.
//! Every launch of those is the rows twin of the one-row launch over the same weights and shared
//! state. The shared state holds the per-visit GDN states and conv rings, the attention planes,
//! and the YaRN table. The dense projections are the vendored MMQ over the quantized f32 rows. The
//! GDN visit runs `gdn_conv` then the sequential scan. The kernel's own test equates a chunk of
//! that scan to that many decode steps. The attention visit runs `attn_prep_chunk` then the
//! production prefill attention. The mHC kernels take the row count.
//!
//! The scratch holds [`PREFILL_ROWS`] rows, allocated with the step. A prompt walks every chunk
//! through all the visits in order. So each chunk leaves the shared state where the same tokens
//! decoded one by one would. The head runs on the last row.

use super::*;
use crate::family::mem::tp_placement::AttentionGeometry;
use crate::family::speculate::taps::FeatureTapBuffer;
use crate::family::step::layout::QsaIndexerSpec;
use crate::family::step::recipe::{Layer, Mixer, Model, Walk};
use crate::family::step::rows::HyperDtype;
use crate::family::step::rows::{FEW_ROWS, Out as StepOut, Rows as StepRows, StepIo};
use crate::family::step::scratch::{
    Core, LoopStepDsaDims, LoopStepGatedDims, LoopStepIndexerDims as IndexerScratch,
    LoopStepNgramDims, LoopStepScratch, LoopStepScratchSpec, open_loop_step_scratch,
    plan_loop_step_scratch_bytes,
};
use crate::family::step::spec_host::{
    StepModelHost, TappedStep, VerifySpecState, can_run_verify_spec_host,
    decode_greedy_tapped_model, decode_tapped_model, feed_tapped_model,
    verify_onehot_chain_from_spec, verify_rows_device_only_model, verify_rows_greedy_tapped_model,
    verify_rows_tapped_model,
};
use crate::family::step::state::{RunningCheckpoints, State};
use crate::family::step::walk::{self, Half, Visits};
use crate::family::step::{attend, delta, ffn, mamba, recipe, site};
use crate::weights::GgufHeader;

/// Default rows of one chunk, overridden by an admitted
/// [`crate::family::step::prefill_geometry::PrefillGeometry`]. The prefill chunk cap is 4096. At
/// 1024, the attention partials fit three splits under the 64 MiB part cap. At that size, `row_add`
/// takes a whole chunk's residual add in one launch. Production code reads the admitted geometry.
/// The tests keep this name for the default piece.
#[cfg(test)]
pub(crate) const PREFILL_ROWS: usize =
    crate::family::step::prefill_geometry::DEFAULT_CHUNK_ROWS as usize;

/// `FIFI_SENSENOVA_PREFILL_GEMM=dq` puts every Q4_K/Q6_K projection on the dequantizing GEMM (f32
/// activations, no q8_1 step). This path is 4.8x slower than MMQ at 1024 rows (305 against
/// 1490 tok/s on the 3090). It serves as the accuracy reference until an f16 tensor-core GEMM
/// serves these blocks. Cached: every projection launch would otherwise take an env lock.
pub(super) fn exact_gemm() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("FIFI_SENSENOVA_PREFILL_GEMM").is_ok_and(|v| v == "dq"))
}

/// The scratch the layers' indexer-scored visits need under a cache of `cache_rows` (and single-row
/// decode headroom up to `max_rows`). Returns `None` without an indexer-scored visit.
pub(super) fn indexer_scratch(
    layers: &[Layer],
    cache_rows: usize,
    max_rows: usize,
) -> Option<IndexerScratch> {
    let mut scratch: Option<IndexerScratch> = None;
    let max_rows = max_rows.max(cache_rows);
    for layer in layers {
        let Mixer::Attend {
            scoring: attend::Scoring::Sparse { indexer, .. },
            ..
        } = &layer.mixer
        else {
            continue;
        };
        // The open path already refused a geometry outside the kernels' limits; a spec that
        // still refuses here is a programming error, not a reason to run without scratch.
        let spec = QsaIndexerSpec::new(indexer.geometry.ratio, indexer.geometry.head_dim)
            .expect("the sparse visit's geometry was admitted at the load");
        let cap_blocks = spec.cap_blocks(cache_rows);
        let budget_blocks = spec.budget_blocks(indexer.geometry.budget as usize, cache_rows);
        let max_cap_blocks = spec.cap_blocks(max_rows);
        let max_budget_blocks = spec.budget_blocks(indexer.geometry.budget as usize, max_rows);
        let dims = IndexerScratch {
            heads: indexer.geometry.heads as usize,
            dim: indexer.geometry.head_dim as usize,
            cap_blocks,
            budget_blocks,
            max_cap_blocks,
            max_budget_blocks,
        };
        scratch = Some(match scratch {
            None => dims,
            Some(seen) => IndexerScratch {
                heads: seen.heads.max(dims.heads),
                dim: seen.dim.max(dims.dim),
                cap_blocks: seen.cap_blocks.max(dims.cap_blocks),
                budget_blocks: seen.budget_blocks.max(dims.budget_blocks),
                max_cap_blocks: seen.max_cap_blocks.max(dims.max_cap_blocks),
                max_budget_blocks: seen.max_budget_blocks.max(dims.max_budget_blocks),
            },
        });
    }
    scratch
}

/// The prefill scratch backed by a single lifetime-aliased `LoopArena` slab.
pub(super) struct Rows {
    pub(super) piece_rows: usize,
    sc: LoopStepScratch,
    nsm: usize,
}

impl std::ops::Deref for Rows {
    type Target = LoopStepScratch;
    fn deref(&self) -> &Self::Target {
        &self.sc
    }
}

impl Rows {
    pub(super) fn attn_out(&self) -> &DeviceBuffer {
        &self.sc.attn_out
    }
}

#[allow(clippy::too_many_arguments)]
fn build_scratch_spec(
    shape: &LoopShape,
    delta_dims: delta::Dims,
    householders: usize,
    dense_ff: usize,
    shared_ff: usize,
    has_gate: bool,
    layers: &[Layer],
    nsm: usize,
    q8_kv: bool,
    piece_rows: usize,
    indexer: Option<IndexerScratch>,
    dsa: Option<LoopStepDsaDims>,
    moe_dims: Option<moe::Dims>,
    mamba_dims: Option<crate::family::step::mamba::MambaDims>,
    ext: &super::StepExtensions,
    gated: Option<LoopStepGatedDims>,
    ngram: Option<LoopStepNgramDims>,
    ungated_moe: Option<crate::family::step::moe_ungated::LoopStepUngatedMoeDims>,
) -> Result<LoopStepScratchSpec, EngError> {
    let h = shape.hidden;
    let ff = shape.feed_forward.max(dense_ff).max(shared_ff);
    let value_width = shape
        .delta_inner()
        .max(mamba_dims.map_or(0, |d| d.inner_size()))
        .max(
            ext.latent
                .as_ref()
                .map_or(0, |l| l.dims.heads * l.dims.head_dim),
        );
    let has_standard_attend = layers.iter().any(|l| {
        matches!(
            &l.mixer,
            Mixer::Attend { scoring, .. }
                if !matches!(scoring, attend::Scoring::Latent(_))
        )
    });
    let (q, kv) = AttentionGeometry::new(shape.heads_q, shape.heads_kv, shape.head_dim)
        .and_then(|a| a.projection_ranges(0..shape.heads_q))
        .map_err(EngError::BadRequest)?;
    let q_width = if has_standard_attend { q.len() } else { 0 };
    let idx_cols = indexer.map_or(0, |i| i.heads * i.dim + i.dim);
    let gate = if has_gate { q.len() } else { 0 };
    let attn_proj = if has_standard_attend {
        [q.len(), gate, kv.len(), kv.len(), idx_cols]
            .into_iter()
            .try_fold(0usize, usize::checked_add)
            .ok_or_else(|| EngError::BadRequest("LoopStep attention projection overflow".into()))?
    } else {
        0
    };
    let conv_width = shape
        .conv_dim()
        .max(delta_dims.conv_dim)
        .max(delta::householder_conv_dim(
            delta_dims.key_heads,
            delta_dims.key_dim,
            delta_dims.value_heads,
            delta_dims.value_dim,
            householders,
        ))
        .max(mamba_dims.map_or(0, |d| d.conv_dim()))
        .max(1);
    let proj_width = (shape.qkvz_dim() + 2 * shape.delta_value_heads)
        .max(delta::householder_proj_width(
            conv_width,
            delta_dims.key_heads,
            delta_dims.value_heads,
            delta_dims.value_dim,
            householders,
        ))
        .max(attn_proj)
        .max(mamba_dims.map_or(0, |d| d.proj_dim()))
        .max(1);
    let fixup = crate::kernels::cuda::prefill::gemm_q::gemm_q_fixup_bytes_for_sm(nsm)?;
    Ok(LoopStepScratchSpec {
        rows: piece_rows,
        hidden: h,
        streams: ext.streams,
        ff,
        proj_width,
        conv_width,
        value_width: value_width.max(1),
        q_width,
        kv_width: kv.len(),
        vocab: shape.vocab,
        fixup,
        q8_kv,
        mixed_site: ext.mixed_site.is_some(),
        channel_delta: ext.channel_delta,
        latent: ext
            .latent
            .as_ref()
            .map(attend::latent::LatentExtension::scratch_spec),
        indexer,
        dsa,
        moe: moe_dims,
        gated,
        ngram,
        ungated_moe,
    })
}

/// Computes the exact packed `LoopArena` scratch bytes required by [`open_rows_and_moe`].
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
#[allow(clippy::too_many_arguments)]
pub(super) fn plan_rows_and_moe_bytes(
    shape: &LoopShape,
    delta_dims: delta::Dims,
    householders: usize,
    dense_ff: usize,
    shared_ff: usize,
    has_gate: bool,
    layers: &[Layer],
    nsm: usize,
    q8_kv: bool,
    piece_rows: usize,
    indexer: Option<IndexerScratch>,
    dsa: Option<LoopStepDsaDims>,
    moe_dims: Option<moe::Dims>,
    mamba_dims: Option<crate::family::step::mamba::MambaDims>,
    ext: &super::StepExtensions,
    gated: Option<LoopStepGatedDims>,
    ngram: Option<LoopStepNgramDims>,
    ungated_moe: Option<crate::family::step::moe_ungated::LoopStepUngatedMoeDims>,
) -> Result<u64, EngError> {
    let spec = build_scratch_spec(
        shape,
        delta_dims,
        householders,
        dense_ff,
        shared_ff,
        has_gate,
        layers,
        nsm,
        q8_kv,
        piece_rows,
        indexer,
        dsa,
        moe_dims,
        mamba_dims,
        ext,
        gated,
        ngram,
        ungated_moe,
    )?;
    plan_loop_step_scratch_bytes(&spec)
}

/// Allocates the shared lifetime-aliased `LoopArena` scratch for a step of `shape` (prefill rows
/// plus optional MoE scratch) with prefill pieces of `piece_rows` rows.
#[allow(clippy::too_many_arguments)]
pub(super) fn open_rows_and_moe(
    ctx: &CudaContext,
    shape: &LoopShape,
    delta_dims: delta::Dims,
    householders: usize,
    dense_ff: usize,
    shared_ff: usize,
    has_gate: bool,
    layers: &[Layer],
    nsm: usize,
    q8_kv: bool,
    piece_rows: usize,
    indexer: Option<IndexerScratch>,
    dsa: Option<LoopStepDsaDims>,
    moe_dims: Option<moe::Dims>,
    mamba_dims: Option<crate::family::step::mamba::MambaDims>,
    ext: &super::StepExtensions,
    gated: Option<LoopStepGatedDims>,
    ngram: Option<LoopStepNgramDims>,
    ungated_moe: Option<crate::family::step::moe_ungated::LoopStepUngatedMoeDims>,
) -> Result<(Rows, Option<(moe::Dims, moe::Scratch)>), EngError> {
    let spec = build_scratch_spec(
        shape,
        delta_dims,
        householders,
        dense_ff,
        shared_ff,
        has_gate,
        layers,
        nsm,
        q8_kv,
        piece_rows,
        indexer,
        dsa,
        moe_dims,
        mamba_dims,
        ext,
        gated,
        ngram,
        ungated_moe,
    )?;
    let (mut sc, _) = open_loop_step_scratch(ctx, &spec)?;
    let moe = moe_dims.zip(sc.moe.take());
    Ok((
        Rows {
            piece_rows,
            sc,
            nsm,
        },
        moe,
    ))
}

impl LoopStep<'_> {
    /// Row width of external embeddings. Keys off `gated_site` because `Site::Mixed` keeps
    /// hidden-wide rows.
    pub(super) fn stream_width(&self) -> usize {
        self.shape.hidden * self.gated_site.as_ref().map_or(1, |g| g.branches)
    }

    pub(super) fn clear_ngram(&self) {
        if let Some(ng) = &self.ngram {
            ng.clear_staged();
        }
    }

    pub(super) fn fold_ngram(&self, n: usize) -> Result<(), EngError> {
        let Some(ng) = &self.ngram else {
            return Ok(());
        };
        ng.fold_core(
            &self.io(self.exact(n)),
            self.rows.ngram.as_ref(),
            &self.rows.core,
            n,
            self.shape.eps,
        )
    }

    #[cfg(all(test, target_os = "linux"))]
    pub(crate) fn set_prefill_attention_partition(
        &mut self,
        sm_count: usize,
    ) -> Result<(), EngError> {
        if sm_count == 0 || sm_count > self.ctx.device_multiprocessors()? {
            return Err(EngError::BadRequest(
                "invalid prefill partition width".into(),
            ));
        }
        self.rows.nsm = sm_count;
        Ok(())
    }

    /// The prompt: `embed_rows` holds `[m][stream_width]`, token `t` at position `p0 + t`. Every
    /// chunk walks the visits. The head runs on the last row, so `logits_row` is the next token's
    /// row, as after a decode step.
    pub(crate) fn prefill(&mut self, embed_rows: &[f32], p0: usize) -> Result<(), EngError> {
        self.prefill_with(embed_rows, &[], None, p0, true)
    }

    /// Feeds precomputed `[m][stream_width]` embedding rows from `p0` through the trunk
    /// without running the output head or applying `embed_norm_eps`.
    pub(crate) fn prefill_no_head(
        &mut self,
        embed_rows: &[f32],
        p0: usize,
    ) -> Result<(), EngError> {
        self.prefill_with(embed_rows, &[], None, p0, false)
    }

    /// Prompt prefill with explicit token IDs for steps carrying n-gram PLE input rows.
    #[cfg_attr(
        not(test),
        allow(dead_code, reason = "consumed by Slice 4B qwen4exp GGUF opener")
    )]
    pub(crate) fn prefill_with_ngram_tokens(
        &mut self,
        embed_rows: &[f32],
        tokens: &[u32],
        p0: usize,
    ) -> Result<(), EngError> {
        self.prefill_with(embed_rows, &[], Some(tokens), p0, true)
    }

    /// Token-id prompt prefill: gathers chunk embeddings directly on the device via
    /// [`Tail::gather_chunk_rows`], avoiding host dequantization and `[m][hidden]` H2D uploads.
    pub(crate) fn prefill_tokens(&mut self, tokens: &[u32], p0: usize) -> Result<(), EngError> {
        if tokens.is_empty() {
            return Err(EngError::BadRequest("the token chunk is empty".to_owned()));
        }
        self.prefill_with(&[], tokens, None, p0, true)
    }

    fn prefill_with(
        &mut self,
        embed_rows: &[f32],
        tokens: &[u32],
        ngram_tokens: Option<&[u32]>,
        p0: usize,
        run_head: bool,
    ) -> Result<(), EngError> {
        self.finish_moe_evict_mailbox_if_armed()?;
        let h = self.stream_width();
        let by_tok = !tokens.is_empty();
        let rows = if by_tok {
            let cap = self.tail.as_ref().map_or(0, super::Tail::chunk_capacity);
            if cap == 0
                || self.dormant.is_some()
                || self.embed_norm_eps.is_some()
                || self.gated_site.is_some()
                || self.ungated.has_static_hyper()
                || self.ngram.is_some()
            {
                return Err(EngError::BadRequest(format!(
                    "{}: prefill_tokens unavailable on this step",
                    self.family
                )));
            }
            tokens.len()
        } else {
            if embed_rows.is_empty() || !embed_rows.len().is_multiple_of(h) {
                return Err(EngError::BadRequest(
                    "the embed rows are empty or not whole stream-wide rows".to_owned(),
                ));
            }
            embed_rows.len() / h
        };
        crate::family::step::input_rows::validate_prefill_ngram(
            self.family,
            self.ngram.as_ref(),
            ngram_tokens,
            rows,
        )?;
        // A chunk may regrow the workspace the recorded step holds: the next steps record again.
        self.forget_records();
        if !by_tok && let Some(d) = &self.dormant {
            d.expand_for_prefill(&self.ctx, &self.stream, &mut self.state, p0, embed_rows, h)?;
        }
        let mut piece = self.prefill_piece_rows()?;
        if by_tok {
            piece = piece.min(self.tail.as_ref().expect("checked tail").chunk_capacity());
        }
        let (mut cur, mut m) = (0, 0);
        while cur < rows {
            m = (rows - cur).min(piece);
            let chunk_p0 = p0 + cur;
            ensure_rows(chunk_p0, m, self.cache_rows)?;
            let _drv = self.derived.scope(true, Some(chunk_p0 + m));
            if by_tok {
                self.ensure_cow_writable(chunk_p0, chunk_p0 + m)?;
                let tail = self.tail.as_ref().expect("checked tail");
                if let Some(ms) = &self.rows.mixed_site {
                    tail.gather_chunk(
                        &self.ctx,
                        &self.stream,
                        &tokens[cur..cur + m],
                        (self.streams, h),
                        &ms.branch,
                        &self.rows.core.resid[0],
                    )?;
                } else {
                    let dst = self.rows.core.resid[0].range(0, m * h * F32)?;
                    tail.gather_chunk_rows(&self.ctx, &self.stream, &tokens[cur..cur + m], h, dst)?;
                }
                if self.at_step_position(m) {
                    let params = StepParams::new(0, chunk_p0 as i32)?;
                    self.params
                        .write_at_enqueue(&self.stream, 0, &params.to_bytes())?;
                }
                self.visits(m, chunk_p0, None)?;
                drop(_drv);
                self.derived.sync();
            } else {
                if let (Some(ng), Some(nt)) = (&self.ngram, ngram_tokens) {
                    ng.stage_tokens(&nt[cur..cur + m]);
                }
                let slice = &embed_rows[cur * h..(cur + m) * h];
                self.walk(&le_f32(slice), m, chunk_p0, None)
                    .inspect_err(|_| self.clear_ngram())?;
                drop(_drv);
                self.derived.sync();
                if let Some(d) = &self.dormant {
                    d.note_prefill_chunk(chunk_p0, m);
                }
            }
            cur += m;
        }
        let (c, d) = (self.active_cow.as_mut(), self.dormant.as_deref());
        if super::seal_prefill_cow_dormant_opt(
            c,
            d,
            &self.ctx,
            &self.stream,
            &mut self.state,
            p0,
            rows,
        )? {
            self.forget_records();
        }
        if run_head {
            self.head(m - 1, self.dq)?;
        }
        self.finish_moe_heat_step(true)
    }

    /// Maximum rows per prefill chunk for the active attention geometry.
    pub(crate) fn prefill_piece_rows(&self) -> Result<usize, EngError> {
        if self.latent.is_some() || self.rows.part.bytes() == 0 {
            return Ok(self.rows.piece_rows);
        }
        if self.exact_chunks {
            let one = self.attn_dims.row_part_bytes(1)?;
            Ok((self.rows.part.bytes() / one)
                .clamp(1, attend::ROW_ATTENTION_ROWS)
                .min(self.rows.piece_rows))
        } else {
            Ok(self.rows.piece_rows)
        }
    }

    /// Walks one prefill piece of `m` rows from `p0`. It scores every row on the device
    /// for `selected`, and reads back `m * 60` bytes in a single stream synchronization.
    pub(crate) fn prefill_compact_rows(
        &mut self,
        embed_rows: &[f32],
        p0: usize,
        selected: &[u32],
        sampler_vocab: usize,
    ) -> Result<Vec<crate::family::scoring::CompactRow>, EngError> {
        self.finish_moe_evict_mailbox_if_armed()?;
        self.reject_gated_or_ngram("prefill_compact_rows")?;
        if self.output_norm_index.is_none() {
            return Err(EngError::BadRequest(format!(
                "{}: prefill_compact_rows requires output_norm.weight",
                self.family
            )));
        }
        let h = self.shape.hidden;
        if embed_rows.is_empty()
            || !embed_rows.len().is_multiple_of(h)
            || embed_rows.len() / h != selected.len()
        {
            return Err(EngError::BadRequest(
                "score: embed rows do not match selected token count".to_owned(),
            ));
        }
        let m = selected.len();
        let piece = self.prefill_piece_rows()?;
        if m > piece {
            return Err(EngError::BadRequest(format!(
                "score: chunk size {m} exceeds prefill piece {piece}"
            )));
        }
        crate::family::step::stepper::check_compact_vocab(
            self.shortlist_io().vocab,
            sampler_vocab,
        )?;
        self.forget_records();
        if let Some(d) = &self.dormant {
            d.expand_for_prefill(&self.ctx, &self.stream, &mut self.state, p0, embed_rows, h)?;
        }
        ensure_rows(p0, m, self.cache_rows)?;
        let _drv = self.derived.scope(true, Some(p0 + m));
        self.walk(&le_f32(embed_rows), m, p0, None)?;
        drop(_drv);
        self.derived.sync();
        if let Some(d) = &self.dormant {
            d.note_prefill_chunk(p0, m);
            d.seal_prefill(&self.ctx, &self.stream, &mut self.state, p0, m)?;
        }
        let output_norm = self
            .output_norm_buf()
            .expect("validated output_norm_index above");
        let hidden = if let Some(ms) = &self.rows.mixed_site {
            self.ctx.hc_mean_rows(
                &self.stream,
                &self.rows.core.resid[self.rows.core.cur.get()],
                &ms.branch,
                m,
                self.streams,
                h,
            )?;
            ms.branch.range(0, m * h * F32)?
        } else {
            self.rows.core.resid[self.rows.core.cur.get()].range(0, m * h * F32)?
        };
        // Pick the largest idle post-walk scratch buffer (disjoint from `resid`) so wide-vocab
        // models with small FFN `gu` (e.g. Qwen3.6 shared_ff=512 -> 4 MiB) still reach full
        // batched-head tile width (`b=64` inside the 64 MiB `part` buffer) with zero extra VRAM.
        // Latent-only steps keep `part` empty and reuse Phase-2 `latent.absorbed` instead.
        let scratch_candidates = [
            Some(&self.rows.part),
            Some(&self.rows.gu),
            Some(&self.rows.core.proj),
            self.rows.latent.as_ref().map(|l| &l.absorbed),
        ];
        let scratch_sizes = scratch_candidates.map(|buf| buf.map_or(0, DeviceBuffer::bytes));
        let scratch_idx =
            crate::family::step::stepper::select_largest_scratch_index(&scratch_sizes)
                .expect("non-empty scratch candidates");
        let scratch_buf = scratch_candidates[scratch_idx].expect("largest scratch is present");
        let rows = if !self.ungated.has_static_hyper()
            && let Some(batched) = crate::family::step::stepper::score_native_head_rows_batched(
                crate::family::step::stepper::BatchedNativeHead {
                    ctx: &self.ctx,
                    stream: &self.stream,
                    hidden,
                    d: h,
                    eps: self.shape.eps,
                    output_norm: output_norm.range(0, h * F32)?,
                    head: self.head_weight(),
                    scratch: scratch_buf.range(0, scratch_buf.bytes())?,
                    fixup: Some(
                        self.rows
                            .core
                            .fixup
                            .range(0, self.rows.core.fixup.bytes())?,
                    ),
                    softcap: self.softcap,
                    selected,
                    sampler_vocab,
                },
            )? {
            batched
        } else {
            crate::family::step::stepper::score_chunk_rows(
                &self.ctx,
                &self.stream,
                selected,
                sampler_vocab,
                |row| {
                    self.head(row, false)?;
                    self.rows.core.logits.range(0, sampler_vocab * 4)
                },
            )?
        };
        self.finish_moe_heat_step(true)?;
        Ok(rows)
    }

    /// The output norm of residual row `row` and the head, into the logits row.
    pub(super) fn head(&self, row: usize, exact: bool) -> Result<(), EngError> {
        site::dispatch_native_head_row(
            &self.io(exact),
            self.rows.mixed_site.as_ref(),
            self.gated_site.as_ref(),
            self.ungated.static_hyper(),
            self.output_norm_buf(),
            self.rows.gated.as_ref(),
            self.shape.hidden,
            self.shape.eps,
            self.head_weight(),
            self.softcap,
            &self.rows.core,
            row,
        )
    }

    /// Row 0 of `buffer` joins the trace after the stream drained.
    fn snap(
        &self,
        trace: &mut Option<&mut Vec<Vec<f32>>>,
        buffer: &DeviceBuffer,
        width: usize,
    ) -> Result<(), EngError> {
        let Some(trace) = trace.as_deref_mut() else {
            return Ok(());
        };
        let mut bytes = vec![0u8; width * F32];
        buffer.read_at(&self.stream, 0, &mut bytes)?;
        let row = bytes.as_chunks::<4>().0.iter();
        trace.push(row.map(|c| f32::from_le_bytes(*c)).collect());
        Ok(())
    }

    /// One chunk: `m` rows whose first token sits at `p0`, through every visit in order. One
    /// row is a decode step: its mixers are the one-row kernels, which read the position from
    /// the step parameters. `trace` takes row 0 of every visit's mixer output and residual.
    pub(super) fn walk(
        &mut self,
        embed: &[u8],
        m: usize,
        p0: usize,
        mut trace: Option<&mut Vec<Vec<f32>>>,
    ) -> Result<(), EngError> {
        self.ensure_cow_writable(p0, p0 + m)?;
        self.feed(embed, m, p0)?;
        self.visits(m, p0, trace.take())
    }

    /// Whether the attention of an `n`-row chunk reads its position from the step parameters
    /// and scores in f32. This holds always for a few rows and for speculative verify windows up to
    /// 8 rows. It also holds for every chunk on the decoding routes, whose tensor-core attention
    /// would round its queries.
    fn at_step_position(&self, n: usize) -> bool {
        n <= FEW_ROWS || self.exact_chunks || self.verify_window(n)
    }

    /// The uploads of one chunk: its embedding rows into the residual and, for one row, the
    /// position into the step parameters.
    pub(super) fn feed(&self, embed: &[u8], m: usize, p0: usize) -> Result<(), EngError> {
        // Behind the last chunk's kernels: a blocking copy would land at once, and the
        // chunk before would write its final residual over it.
        if let Some(ms) = &self.rows.mixed_site {
            let h = self.shape.hidden;
            ms.branch.write_at_enqueue(&self.stream, 0, embed)?;
            self.ctx.block_op(
                &self.stream,
                crate::kernels::cuda::resident::block_ops::BlockOp::hc_broadcast(
                    m,
                    self.streams,
                    h,
                    ms.branch.range(0, m * h * F32)?,
                    self.rows.core.resid[0].range(0, m * self.streams * h * F32)?,
                )?,
            )?;
        } else if self.ungated.has_static_hyper() && self.streams > 1 {
            let h = self.shape.hidden;
            self.rows
                .core
                .normed
                .write_at_enqueue(&self.stream, 0, embed)?;
            self.ctx.block_op(
                &self.stream,
                crate::kernels::cuda::resident::block_ops::BlockOp::hc_broadcast(
                    m,
                    self.streams,
                    h,
                    self.rows.core.normed.range(0, m * h * F32)?,
                    self.rows.core.resid[0].range(0, m * self.streams * h * F32)?,
                )?,
            )?;
        } else {
            self.rows.core.resid[0].write_at_enqueue(&self.stream, 0, embed)?;
        }
        // Every branch above uploads into `resid[0]`, so the live half is 0 from here. The
        // index said so before only once the first visit began; a reader between the upload
        // and that visit saw the half the previous chunk left behind (#370).
        self.rows.core.cur.set(0);
        if self.at_step_position(m) {
            let params = StepParams::new(0, p0 as i32)?;
            self.params
                .write_at_enqueue(&self.stream, 0, &params.to_bytes())?;
        }
        Ok(())
    }

    /// The visits of one fed chunk, in order. Without `trace`, it queues launches only. For one
    /// row, the launches do not depend on `p0`. `trace` takes row 0 of every visit's mixer output
    /// and residual.
    pub(super) fn visits(
        &self,
        m: usize,
        p0: usize,
        mut trace: Option<&mut Vec<Vec<f32>>>,
    ) -> Result<(), EngError> {
        let stage_on = self.has_stage_trace();
        #[cfg(test)]
        self.trace_rows.set(m);
        self.trace_active.set(trace.is_some() || stage_on);
        let trunk_eligible = trace.is_none() && !stage_on && self.decode_trunk_graph.get();
        let res = if trunk_eligible && m == 1 {
            let key = u64::from(self.decode_bucket_for(p0) as u32);
            crate::family::step::replay::TrunkGraphSet::run_or_eager(
                true,
                &self.graphs.trunk,
                &mut Walk(self),
                1,
                p0,
                key,
                &self.ctx,
                &self.stream,
            )
            .and_then(|any_recorded| {
                if any_recorded {
                    self.record_vmm_graph_fences()?;
                }
                Ok(())
            })
        } else {
            let mut walker = Walk(self);
            (|| {
                walker.begin(m)?;
                if self.ngram.as_ref().is_some_and(|ng| ng.spec.layer == 0) {
                    self.fold_ngram(m)?;
                }
                let range = walker.range();
                walk::visits_in(&mut walker, range, m, p0, |_, half| {
                    let (rows, width) = match half {
                        Half::Mixer => (&self.rows.core.mix_out, self.shape.hidden),
                        Half::Forward => (
                            &self.rows.core.resid[self.rows.core.cur.get()],
                            self.stream_width(),
                        ),
                    };
                    self.snap(&mut trace, rows, width)
                })
            })()
        };
        self.trace_active.set(false);
        if res.is_err() {
            self.clear_ngram();
        }
        res
    }

    /// What the shared projections of this step need. `exact` puts them on the decoding
    /// routes.
    pub(super) fn io(&self, exact: bool) -> StepIo<'_> {
        Model::io(self, exact)
    }

    fn ffn_scratch(&self, n: usize, ff: usize) -> Result<(ffn::Join, ffn::Scratch<'_>), EngError> {
        let (gate, up) = match self.ffn_join {
            ffn::Join::Swiglu => {
                let gu = floats(&self.rows.gu, 0, n * 2 * ff)?;
                let half = |col_off| StepOut {
                    dst: gu,
                    ld: 2 * ff,
                    col_off,
                };
                (half(0), half(ff))
            }
            ffn::Join::Situ { .. } | ffn::Join::GeluTanh => {
                let gate = StepOut {
                    dst: floats(&self.rows.gu, 0, n * ff)?,
                    ld: ff,
                    col_off: 0,
                };
                let up = StepOut {
                    dst: floats(&self.rows.gu, n * ff, n * ff)?,
                    ld: ff,
                    col_off: 0,
                };
                (gate, up)
            }
            ffn::Join::ClampedRelu2 { .. } => {
                return Err(EngError::BadRequest(format!(
                    "{}: ClampedRelu2 is ungated and uses routed_ungated",
                    self.family
                )));
            }
        };
        let scratch = ffn::Scratch {
            gate,
            up,
            // The matvec route reads these q8_1 rows; the batched route reads the f32 rows.
            act: StepRows::both(&self.rows.q8f, &self.rows.act),
        };
        Ok((self.ffn_join, scratch))
    }
}

impl Model for LoopStep<'_> {
    fn family(&self) -> &'static str {
        self.family
    }

    fn can_defer_forward_delta(&self, visit: usize) -> bool {
        if self.streams != 1 || self.trace_active.get() {
            return false;
        }
        self.layers.get(visit + 1).is_some_and(|next| {
            matches!(next.site, crate::family::step::recipe::Site::Plain) && next.norms[0].is_some()
        })
    }

    fn layers(&self) -> &[Layer] {
        &self.layers
    }

    fn io(&self, exact: bool) -> StepIo<'_> {
        StepIo {
            family: self.family,
            ctx: &self.ctx,
            stream: &self.stream,
            weights: &self.weights,
            derived: self.derived_weights.as_ref(),
            product_q8: &self.rows.core.product_q8,
            fixup: &self.rows.core.fixup,
            exact,
        }
    }

    /// Each row count has its own switch for the decoding routes.
    fn exact(&self, n: usize) -> bool {
        if n == 1 { self.dq } else { self.exact_chunks }
    }

    fn core(&self) -> &Core {
        &self.rows.core
    }

    fn state(&self) -> &State {
        &self.state
    }

    fn hidden(&self) -> usize {
        self.shape.hidden
    }

    fn eps(&self) -> f32 {
        self.shape.eps
    }

    fn forward_steer(&self, visit: usize) -> Option<(&str, f32)> {
        self.forward_steer.as_ref().and_then(|fs| fs.at(visit))
    }

    /// A chunk of a few rows reads its first position from the step parameters. Mamba-2 steps clear
    /// `OFFSET_STATUS` once here so per-layer kernels perform zero `cudaMemsetAsync`.
    fn begin(&self, n: usize) -> Result<(), EngError> {
        if self.at_step_position(n) || self.mamba_dims.is_some() || self.ungated.has_store() {
            self.ctx
                .step_begin(&self.stream, bytes_range(&self.params, STEP_PARAMS_BYTES)?)?;
        }
        Ok(())
    }

    fn forward_routed_external(
        &self,
        visit: usize,
        names: &moe::Names,
        n: usize,
    ) -> Result<bool, EngError> {
        let Some(store) = &self.expert_store else {
            return Ok(false);
        };
        let Some(routed_idx) = self.visit_to_routed.get(visit).copied().flatten() else {
            return Ok(false);
        };
        let (dims, sc, shared) = self.routed(n)?;
        let io = self.io(self.exact(n));
        let x = self.rows.core.normed_rows();
        let out = &self.rows.core.forward_out;
        let allow_mailbox =
            n == 1 && self.moe_heat_is_decode.get() && !self.verify_window_active.get();
        store.forward_routed(
            &io,
            routed_idx,
            names,
            dims,
            sc,
            Some(shared),
            x,
            n,
            out,
            allow_mailbox,
        )?;
        Ok(true)
    }

    fn observe_routed(&self, visit: usize, n: usize) -> Result<(), EngError> {
        let Some(heat) = &self.moe_heat else {
            return Ok(());
        };
        if let Some((dims, sc)) = &self.moe {
            let Some(routed_idx) = self.visit_to_routed.get(visit).copied().flatten() else {
                return Ok(());
            };
            return heat.observe_ids(
                &self.ctx,
                &self.stream,
                routed_idx,
                !self.moe_heat_is_decode.get(),
                n,
                dims.used,
                &sc.ids,
            );
        }
        let (Some(store), Some(u_rows)) = (self.ungated.store(), self.rows.sc.ungated_moe.as_ref())
        else {
            return Ok(());
        };
        let Some(slot) = self.ungated.store_slot_for_visit(visit, &self.layers) else {
            return Ok(());
        };
        let top_k = store.borrow().config().top_k;
        heat.observe_ids(
            &self.ctx,
            &self.stream,
            slot,
            !self.moe_heat_is_decode.get(),
            n,
            top_k,
            &u_rows.router_ids,
        )
    }

    fn input_rows(&self, visit: usize, n: usize, _p0: usize) -> Result<(), EngError> {
        if self
            .ngram
            .as_ref()
            .is_some_and(|ng| visit + 1 == ng.spec.layer)
        {
            self.fold_ngram(n)?;
        }
        Ok(())
    }

    fn delta(&self) -> Result<(delta::Dims, Option<delta::ChannelRows<'_>>), EngError> {
        let channels = self
            .rows
            .channel_delta
            .as_ref()
            .map(|c| delta::ChannelRows {
                low: &c.low,
                decay_in: &c.decay_in,
                decay: &c.decay,
                gate_in: &c.gate_in,
                beta: &c.beta,
                delta: &c.delta,
                strengths: &c.strengths,
            });
        Ok((self.delta_dims, channels))
    }

    fn delta_heads_form(&self) -> delta::GdnHeadsForm {
        self.gdn_form
    }

    fn latent(
        &self,
        slot: usize,
        n: usize,
    ) -> Result<(attend::latent::Dims, attend::latent::LatentRows<'_>), EngError> {
        let (Some(ext), Some(lr)) = (self.latent.as_ref(), self.rows.latent.as_ref()) else {
            return Err(EngError::BadRequest(format!(
                "{}: this step has no Scoring::Latent scratch",
                self.family
            )));
        };
        let factors = ext
            .slot_to_factor
            .get(slot)
            .and_then(|&idx| ext.factors.get(idx))
            .ok_or_else(|| {
                EngError::BadRequest(format!(
                    "{}: no latent attention in slot {slot}",
                    self.family
                ))
            })?;
        let d = ext.dims;
        let layer_cache = self.cache_rows * (d.rank + d.rot_dims) * 2;
        let step_pos = (n == 1
            && !self.exact(n)
            && (crate::kernels::cuda::resident::block_ops::MLA_GROUP..=256).contains(&d.heads))
        .then(|| self.params_word(OFFSET_POS))
        .transpose()?;
        let rows = attend::latent::LatentRows {
            input: self.rows.core.normed_rows(),
            query_low: &lr.query_low,
            query_low_q8: &lr.query_low_q8,
            query: &lr.query,
            latent: &lr.latent,
            absorbed: &lr.absorbed,
            part: &lr.part,
            mixed: &lr.mixed,
            attended: &lr.attended,
            gate: &lr.gate,
            gated: StepRows::both(&self.rows.core.read_q8, &lr.gated),
            out: &self.rows.core.mix_out,
            key_factor: StepIo::whole(&factors.wk_b)?,
            value_factor: StepIo::whole(&factors.wv_b)?,
            cache: self.state.key_buffer(slot)?.range(0, layer_cache)?,
            cells: self.cache_rows,
            step_pos,
        };
        Ok((d, rows))
    }

    fn mixed_site(&self) -> Result<site::Mixed<'_>, EngError> {
        let (Some(cfg), Some(ms)) = (self.mixed_site, self.rows.mixed_site.as_ref()) else {
            return Err(EngError::BadRequest(format!(
                "{}: this step has no Site::Mixed scratch",
                self.family
            )));
        };
        Ok(site::Mixed {
            hidden: self.shape.hidden,
            eps: cfg.eps,
            magnitude: cfg.magnitude,
            input: &ms.branch,
            post: &ms.post,
            comb: &ms.comb,
        })
    }

    fn mamba(&self, visit: usize, slot: usize, n: usize, _p0: usize) -> Result<(), EngError> {
        let Some(dims) = self.mamba_dims else {
            return Err(EngError::BadRequest(format!(
                "{}: this step has no Mamba-2 geometry",
                self.family
            )));
        };
        let Some(scan) = &self.mamba_scan else {
            return Err(EngError::BadRequest(format!(
                "{}: this step has no Mamba-2 scan scratch",
                self.family
            )));
        };
        let Mixer::Mamba { names, .. } = &self.layers[visit].mixer else {
            return Err(EngError::BadRequest(format!(
                "{}: visit {visit} is not a Mamba-2 mixer",
                self.family
            )));
        };
        let io = self.io(self.exact(n));
        let resolved = crate::family::step::mamba::Mamba::resolve(names, &io.map(), dims)?;
        let err = || EngError::BadRequest(format!("{}: no Mamba-2 state", self.family));
        let (rings, records) = self.state.delta_buffers_opt().ok_or_else(err)?;
        let ring_bytes = dims.ring_floats() * F32;
        let rec_bytes = dims.record_floats() * F32;
        let state = crate::family::step::mamba::MambaState {
            conv_state: rings.range(slot * ring_bytes, ring_bytes)?,
            ssm_state: records.range(slot * rec_bytes, rec_bytes)?,
        };
        let rows = crate::family::step::mamba::MambaRows {
            input: self.rows.core.normed_rows(),
            proj: &self.rows.core.proj,
            conv_out: &self.rows.core.conv_out,
            scan,
            normed: StepRows::both(&self.rows.core.read_q8, &self.rows.core.read),
            out: &self.rows.core.mix_out,
            nonfinite: self.params_word(OFFSET_STATUS)?,
            ssd_scratch: self.mamba_ssd.as_ref(),
        };
        let v = mamba::MambaVerify::new(slot, self.running_checkpoints(), self.verify_window(n));
        mamba::mix_cuda_checkpointed(&io, &resolved, &rows, state, v, n)
    }

    fn routed_ungated(
        &self,
        visit: usize,
        router: &str,
        bias: Option<&str>,
        stacks: &[String; 2],
        shared: Option<&[String; 2]>,
        n: usize,
    ) -> Result<(), EngError> {
        let Some((dims, scratch)) = &self.moe else {
            return Err(EngError::BadRequest(format!(
                "{}: this model has no routed feed-forward",
                self.family
            )));
        };
        let Some(rule) = self.ungated_moe_rule else {
            return Err(EngError::BadRequest(format!(
                "{}: ungated MoE has no configured sigmoid rule",
                self.family
            )));
        };
        let io = self.io(self.exact(n));
        let shared_arg = shared.map(|names| {
            (
                names,
                moe::UngatedShared {
                    up_out: &self.rows.gu,
                    act_f32: &self.rows.act,
                    act_q8: &self.rows.q8f,
                    inner: self.shared_ff,
                },
            )
        });
        if self.ungated.has_plain_slot(visit) {
            return self.ungated.forward_plain(
                &io,
                visit,
                router,
                bias,
                rule,
                shared_arg.map(|(n, s)| (n, s, &scratch.shared)),
                self.rows.ungated_moe.as_ref(),
                self.params_word(OFFSET_STATUS)?,
                self.rows.core.normed_rows(),
                n,
                &self.rows.core.forward_out,
            );
        }
        moe::forward_ungated_relu2_cuda(
            &io,
            router,
            bias,
            rule,
            stacks,
            shared_arg,
            *dims,
            scratch,
            self.rows.core.normed_rows(),
            n,
            &self.rows.core.forward_out,
        )
    }

    fn verify_window(&self, n: usize) -> bool {
        self.verify_window_active.get() && n <= crate::family::step::rows::VERIFY_WINDOW_ROWS
    }

    fn running_checkpoints(&self) -> Option<&RunningCheckpoints> {
        self.verify_window_active
            .get()
            .then(|| {
                self.verify_spec
                    .as_ref()
                    .and_then(VerifySpecState::checkpoints)
            })
            .flatten()
    }

    fn attend(
        &self,
        n: usize,
        p0: usize,
    ) -> Result<(attend::Dims, attend::AttendRows<'_>, attend::At<'_>), EngError> {
        self.attend_slot(0, n, p0)
    }

    fn attend_slot(
        &self,
        slot: usize,
        n: usize,
        p0: usize,
    ) -> Result<(attend::Dims, attend::AttendRows<'_>, attend::At<'_>), EngError> {
        let rows = &self.rows;
        let at = if self.at_step_position(n) {
            attend::At::Row {
                pos: self.params_word(OFFSET_POS)?,
                kv_len: self.params_word(OFFSET_KV_LEN)?,
                status: self.params_word(OFFSET_STATUS)?,
            }
        } else {
            attend::At::Chunk {
                p0,
                sm_count: rows.nsm,
            }
        };
        let mut dims = self
            .attn_slot_dims
            .get(slot)
            .copied()
            .unwrap_or(self.attn_dims);
        if self.at_step_position(n) {
            dims.row_splits = self.decode_row_splits(dims.row_splits, slot);
        }
        let spec_opt = self.state.visit_spec(slot).ok();
        let visit_quantized = spec_opt.map_or(self.q8_kv, |s| s.is_quantized());
        let fallback_scales = if visit_quantized {
            attend::plane_scales_offset(self.cache_rows, dims.kv_heads, dims.head_dim)
        } else {
            0
        };
        let (cow_on, ctx, st) = (self.active_cow.is_some(), &self.ctx, &self.stream);
        StepCowPool::ensure_l2_window_opt(self.cow_pool.as_ref(), cow_on, ctx, st, slot)?;
        let attend_rows = attend::AttendRows {
            input: rows.core.normed_rows(),
            proj: &rows.core.proj,
            query: &rows.q_out,
            attended: StepRows::both(&rows.q8a, &rows.attn_out),
            part: &rows.part,
            inv_freq: &self.inv_freq,
            indexer: rows.indexer.as_ref().map(|i| attend::IndexerRows {
                queries: &i.queries,
                scores: &i.scores,
                chosen: &i.chosen,
            }),
            out: &rows.core.mix_out,
            q8: rows
                .kv_q8
                .as_ref()
                .filter(|_| visit_quantized)
                .map(|(k_rows, v_rows)| {
                    attend::Q8Attend::from_visit_spec(
                        k_rows,
                        v_rows,
                        spec_opt,
                        fallback_scales,
                        self.kv_transform,
                        self.dormant.as_deref().map(|exec| (exec, p0)),
                        self.active_cow.as_ref().map(|c| StepCowAttend {
                            pool: c.pool(),
                            handle: c.handle(),
                            row_buf: c.row_buf(),
                            params: &self.params,
                            p0,
                        }),
                    )
                }),
        };
        Ok((dims, attend_rows, at))
    }

    fn attend_window(&self, slot: usize) -> Option<usize> {
        self.attn_slot_window.get(slot).copied().flatten()
    }

    fn dsa(
        &self,
        _visit: usize,
        names: &attend::dsa::Names,
        slot: usize,
        n: usize,
        p0: usize,
    ) -> Result<(), EngError> {
        attend::dsa::run_step(
            &self.io(self.exact(n)),
            names,
            self.dsa_dims,
            &self.state,
            &self.rows,
            (slot, n, p0, self.cache_rows),
        )
    }

    /// The gate and up rows share one strided row for the swiglu.
    fn dense(&self, n: usize) -> Result<(ffn::Join, ffn::Scratch<'_>), EngError> {
        self.ffn_scratch(n, self.dense_ff)
    }

    /// The shared expert works in its own `shared_ff` width inside the shared FFN scratch.
    fn routed(
        &self,
        n: usize,
    ) -> Result<((moe::Dims, ffn::Join), &moe::Scratch, ffn::Scratch<'_>), EngError> {
        let Some((dims, scratch)) = &self.moe else {
            return Err(EngError::BadRequest(format!(
                "{}: this model has no routed feed-forward",
                self.family
            )));
        };
        let (join, shared) = self.ffn_scratch(n, self.shared_ff)?;
        Ok(((*dims, join), scratch, shared))
    }

    fn routed_site(&self) -> Result<site::Routed<'_>, EngError> {
        let rows = &self.rows;
        Ok(site::Routed {
            hidden: self.shape.hidden,
            eps: self.shape.eps,
            pre_scale: self.routing.pre_scale,
            iterations: self.routing.iterations,
            fixed_identity: self.routing.fixed_identity,
            ones: &self.ones_router,
            streams: &rows.streams,
            normed: &rows.router_normed,
            normed_q8: &rows.router_q8,
            logits: &rows.router_logits,
            input: &rows.routed,
            cell: &rows.route_cell,
        })
    }

    fn dense_ungated(&self, _n: usize) -> Result<(&DeviceBuffer, StepRows<'_>), EngError> {
        Ok((
            &self.rows.gu,
            StepRows::both(&self.rows.q8f, &self.rows.act),
        ))
    }

    fn static_hyper_site(&self) -> Result<site::StaticHyper<'_>, EngError> {
        site::static_hyper_site_opt(
            self.ungated.static_hyper(),
            self.family,
            self.shape.hidden,
            self.shape.eps,
            &self.rows.core,
        )
    }

    fn static_hyper_shortcut(
        &self,
        read_w: &str,
        norm_w: &str,
        cur: &DeviceBuffer,
        n: usize,
    ) -> Result<(), EngError> {
        let dst = self
            .rows
            .ungated_moe
            .as_ref()
            .and_then(|u| u.shortcut.as_ref());
        site::read_static_hyper_shortcut_opt(
            &self.io(self.exact(n)),
            self.ungated.static_hyper(),
            dst,
            self.shape.hidden,
            self.shape.eps,
            read_w,
            norm_w,
            cur,
            n,
        )
    }

    fn routed_ungated_latent(
        &self,
        _visit: usize,
        names: &recipe::LatentUngatedNames,
        n: usize,
    ) -> Result<(), EngError> {
        self.ungated.forward_latent_opt(
            &self.io(self.exact(n)),
            names,
            self.rows.ungated_moe.as_ref(),
            self.rows.core.normed_rows(),
            self.shape.hidden,
            n,
            &self.rows.core.forward_out,
        )
    }

    fn gated_site(&self) -> Result<site::Gated<'_>, EngError> {
        site::gated_site_opt(
            self.gated_site.as_ref(),
            self.family,
            self.shape.hidden,
            self.shape.eps,
            &self.rows.core,
            self.rows.gated.as_ref(),
        )
    }

    fn gated_dtype(&self, half: Half) -> Result<HyperDtype, EngError> {
        site::gated_dtype_opt(self.gated_site.as_ref(), self.family, half)
    }

    fn gated_dtype_at(&self, visit: usize, half: Half) -> Result<HyperDtype, EngError> {
        site::gated_dtype_at_opt(self.gated_site.as_ref(), self.family, visit, half)
    }

    #[cfg(test)]
    fn tap(
        &self,
        visit: usize,
        half: Half,
        stage: crate::family::step::recipe::Stage,
    ) -> Result<(), EngError> {
        use crate::family::step::recipe::{Forward, Stage as WalkStage};
        if self.stage_trace.borrow().is_none() {
            return Ok(());
        }
        let n = self.trace_rows.get();
        let snap_f32 = |name: String, buf: &DeviceBuffer, values: usize| -> Result<(), EngError> {
            let mut bytes = vec![0u8; values * F32];
            buf.read_at(&self.stream, 0, &mut bytes)?;
            if let Some(trace) = self.stage_trace.borrow_mut().as_mut() {
                trace.push((name, crate::family::step::tail::f32_values(&bytes)));
            }
            Ok(())
        };
        let label = |mixer: &str, forward: &str| match half {
            Half::Mixer => format!("{mixer}-{visit}"),
            Half::Forward => format!("{forward}-{visit}"),
        };
        match stage {
            WalkStage::Read => snap_f32(
                label("attn_norm", "ffn_norm"),
                &self.rows.core.normed,
                n * self.shape.hidden,
            ),
            WalkStage::Branch => {
                if half == Half::Mixer
                    && matches!(
                        self.layers[visit].mixer.scoring(),
                        Some(attend::Scoring::Latent(_))
                    )
                    && let (Some(ext), Some(lr)) = (self.latent.as_ref(), self.rows.latent.as_ref())
                {
                    let width = ext.dims.heads * ext.dims.head_dim;
                    snap_f32("mla_out".to_owned(), &lr.attended, n * width)?;
                    snap_f32("mla_gate".to_owned(), &lr.gate, n * width)?;
                }
                if half == Half::Forward
                    && matches!(self.layers[visit].forward, Forward::Routed(_))
                    && let Some((dims, sc)) = self.moe.as_ref()
                {
                    let mut bytes = vec![0u8; n * dims.used * F32];
                    sc.ids.read_at(&self.stream, 0, &mut bytes)?;
                    let ids = bytes
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|c| i32::from_le_bytes(*c) as f32)
                        .collect();
                    if let Some(trace) = self.stage_trace.borrow_mut().as_mut() {
                        trace.push((format!("moe_ids-{visit}"), ids));
                    }
                }
                Ok(())
            }
            WalkStage::Apply => snap_f32(
                label("hc_attn_out", "l_out"),
                &self.rows.core.resid[self.rows.core.cur.get()],
                n * self.streams * self.shape.hidden,
            ),
        }
    }
}

impl StepModelHost for LoopStep<'static> {
    fn host_ctx(&self) -> Rc<CudaContext> {
        Rc::clone(&self.ctx)
    }
    fn host_stream(&self) -> &DeviceStream {
        &self.stream
    }
    fn host_output_norm(&self) -> &DeviceBuffer {
        self.output_norm_buf()
            .expect("gated steps reject StepModelHost verify")
    }
    fn host_head(&self) -> &NativeWeight {
        self.head_weight()
    }
    fn host_vocab(&self) -> usize {
        self.shape.vocab
    }
    fn host_dq(&self) -> bool {
        self.dq
    }
    fn host_prefill_piece(&self) -> Result<usize, EngError> {
        self.prefill_piece_rows()
    }
    fn host_can_graph(&self, pos: usize) -> bool {
        self.gated_site.is_none()
            && !self.ungated.has_static_hyper()
            && !self.ungated.has_store()
            && self.ngram.is_none()
            && self.dsa_dims.is_none()
            // The add-epsilon sigmoid scan takes a host position a captured graph would bake.
            && self.gdn_form == delta::GdnHeadsForm::GgmlSilu
            && self.latent_graph_ok()
            && !self.moe_heat_disables_graph()
            && super::step_can_capture_graph(self.dormant.as_deref(), self.active_cow.as_ref(), pos)
    }
    fn host_ensure_rows(&self, pos: usize, m: usize) -> Result<(), EngError> {
        ensure_rows(pos, m, self.cache_rows)
    }
    fn host_prepare_walk(&mut self) {
        self.sync_vmm_graph_generations();
        if self.dormant.is_some() {
            self.forget_records();
        }
    }
    fn host_feed(&self, embed_rows: &[f32], m: usize, pos: usize) -> Result<(), EngError> {
        self.feed(&le_f32(embed_rows), m, pos)
    }
    fn host_row_head(&self, row: usize) -> Result<(), EngError> {
        self.head(row, self.dq)
    }
    fn host_softcap(&self) -> Option<f32> {
        self.softcap
    }
    fn host_verify_spec(&self) -> Option<&VerifySpecState> {
        self.verify_spec.as_ref()
    }
    fn host_verify_spec_mut(&mut self) -> Option<&mut VerifySpecState> {
        self.verify_spec.as_mut()
    }
    fn host_set_verify_active(&self, active: bool) {
        self.verify_window_active.set(active);
    }
    fn host_record_vmm_graph_fences(&self) -> Result<(), EngError> {
        self.record_vmm_graph_fences()
    }
    fn host_dormant_parts(
        &mut self,
    ) -> Option<crate::family::step::dormant_exec::DormantParts<'_>> {
        self.dormant
            .as_deref()
            .map(|d| (&*self.ctx, &self.stream, &mut self.state, d))
    }
}

impl LoopStep<'static> {
    /// Returns a lifetime-independent handle to the resident vocabulary head weight.
    pub(crate) fn head_ref(&self) -> crate::family::speculate::cuda_output::CudaHeadRef {
        crate::family::speculate::cuda_output::CudaHeadRef::from_weights(
            &self.weights,
            self.head_index,
        )
    }

    fn with_decode_heat<T>(
        &mut self,
        f: impl FnOnce(&mut Self) -> Result<T, EngError>,
    ) -> Result<T, EngError> {
        let prev = self.moe_heat_is_decode.replace(true);
        let res = f(self);
        self.moe_heat_is_decode.set(prev);
        res
    }
}

impl TappedStep for LoopStep<'static> {
    const OPERATION: &'static str = "lineage_spec_logits";

    fn target_embed_norm_eps(&self) -> Option<f32> {
        LoopStep::embed_norm_eps(self)
    }

    fn feed_tapped(
        &mut self,
        embed_rows: &[f32],
        pos: usize,
        taps: &mut FeatureTapBuffer,
    ) -> Result<(), EngError> {
        self.reject_unsupported_verify("feed_tapped")?;
        feed_tapped_model(self, embed_rows, pos, taps)?;
        self.finish_moe_heat_step(true)
    }
    fn decode_tapped(
        &mut self,
        embed_row: &[f32],
        pos: usize,
        taps: &mut FeatureTapBuffer,
    ) -> Result<Vec<f32>, EngError> {
        self.reject_unsupported_verify("decode_tapped")?;
        let out = self.with_decode_heat(|s| decode_tapped_model(s, embed_row, pos, taps))?;
        self.finish_moe_heat_step(false)?;
        Ok(out)
    }
    fn decode_greedy_tapped(
        &mut self,
        embed_row: &[f32],
        pos: usize,
        taps: &mut FeatureTapBuffer,
        vocab: usize,
    ) -> Result<Option<u32>, EngError> {
        self.reject_unsupported_verify("decode_greedy_tapped")?;
        let out =
            self.with_decode_heat(|s| decode_greedy_tapped_model(s, embed_row, pos, taps, vocab))?;
        if out.is_some() {
            self.finish_moe_heat_step(false)?;
        }
        Ok(out)
    }
    fn verify_rows_greedy_tapped(
        &mut self,
        embed_rows: &[f32],
        pos: usize,
        taps: &mut FeatureTapBuffer,
        vocab: usize,
    ) -> Result<Option<Vec<u32>>, EngError> {
        self.reject_unsupported_verify("verify_rows_greedy_tapped")?;
        let out = self.with_decode_heat(|s| {
            verify_rows_greedy_tapped_model(s, embed_rows, pos, taps, vocab)
        })?;
        if out.is_some() {
            self.finish_moe_heat_step(false)?;
        }
        Ok(out)
    }
    fn verify_rows_tapped(
        &mut self,
        embed_rows: &[f32],
        pos: usize,
        taps: &mut FeatureTapBuffer,
    ) -> Result<Vec<Vec<f32>>, EngError> {
        self.reject_unsupported_verify("verify_rows_tapped")?;
        let out = self.with_decode_heat(|s| verify_rows_tapped_model(s, embed_rows, pos, taps))?;
        self.finish_moe_heat_step(false)?;
        Ok(out)
    }
    fn can_verify_rows_exact(&self, rows: usize, pos: usize, sampler_vocab: usize) -> bool {
        self.mixed_site.is_none()
            && self.latent.is_none()
            && can_run_verify_spec_host(self, rows, pos)
            && self
                .host_verify_spec()
                .is_some_and(|spec| sampler_vocab > 0 && sampler_vocab <= spec.vocab())
    }
    fn verify_rows_device_only_tapped(
        &mut self,
        embed_rows: &[f32],
        pos: usize,
        taps: &mut FeatureTapBuffer,
    ) -> Result<bool, EngError> {
        self.reject_unsupported_verify("verify_rows_device_only_tapped")?;
        let ran =
            self.with_decode_heat(|s| verify_rows_device_only_model(s, embed_rows, pos, taps))?;
        if ran {
            self.finish_moe_heat_step(false)?;
        }
        Ok(ran)
    }
    fn verify_rows_exact_tapped(
        &mut self,
        pos: usize,
        taps: &mut FeatureTapBuffer,
        drafts: &[u32],
        sampler_vocab: usize,
        seed: u64,
        params: crate::family::sampler::SamplingParams,
        eos: &[u32],
        limit: usize,
    ) -> Result<Option<crate::family::speculate::exact_sample::ChainVerdict>, EngError> {
        let m = drafts.len() + 1;
        let Some(spec) = self.host_verify_spec() else {
            return Ok(None);
        };
        if m > spec.max_rows() || sampler_vocab == 0 || sampler_vocab > spec.vocab() {
            return Ok(None);
        }
        let verdict = verify_onehot_chain_from_spec(
            spec,
            &self.host_ctx(),
            self.host_stream(),
            drafts,
            m,
            sampler_vocab,
            1.0 / params.temperature(),
            seed,
            pos as u64,
            eos,
            limit,
        )?;
        spec.read_taps_into(self.host_stream(), pos, m, taps)?;
        Ok(Some(verdict))
    }
    fn device_taps(
        &self,
        start_pos: usize,
        valid_rows: usize,
        expected_visits: &[usize],
        per_tap_width: usize,
    ) -> Option<crate::family::speculate::driver::DeviceTaps<'_>> {
        self.host_verify_spec()?
            .device_taps(start_pos, valid_rows, expected_visits, per_tap_width)
    }

    fn has_verify_checkpoints(&self) -> bool {
        self.verify_spec
            .as_ref()
            .is_some_and(|s| s.checkpoints().is_some())
    }
    fn last_verify_step_kind(&self) -> crate::family::speculate::planner::VerifyStepKind {
        self.host_last_step_kind()
    }
    fn kv_dtype_label(&self) -> Option<String> {
        Some(LoopStep::kv_format_label(self).to_owned())
    }
    fn kv_transform(&self) -> crate::family::kv_format::KvTransformMeta {
        LoopStep::kv_transform(self)
    }
    fn set_verify_graphs_enabled(&mut self, enabled: bool) {
        self.host_set_verify_graphs_enabled(enabled);
    }
    fn restore_verify_checkpoint(&mut self, kept_rows: usize) -> Result<(), EngError> {
        self.verify_spec
            .as_ref()
            .and_then(VerifySpecState::checkpoints)
            .map_or(Ok(()), |ckpts| {
                ckpts.restore(&self.ctx, &self.stream, &self.state, kept_rows)
            })
    }

    fn configure_dormant_identity(&mut self, header: &GgufHeader) -> Result<(), EngError> {
        LoopStep::configure_dormant_identity(self, header, false)
    }

    fn dormant_parts_mut(&mut self) -> Option<crate::family::step::dormant_exec::DormantParts<'_>> {
        self.host_dormant_parts()
    }

    fn reset(&mut self) -> Result<(), EngError> {
        LoopStep::reset(self)
    }

    fn reset_running(&mut self) -> Result<(), EngError> {
        LoopStep::reset_running(self)
    }

    fn kept_bytes(&self) -> u64 {
        LoopStep::kept_bytes(self)
    }

    fn keep(&self, rows: usize) -> Result<Kept, EngError> {
        LoopStep::keep(self, rows)
    }

    fn put_back(&mut self, kept: &Kept) -> Result<(), EngError> {
        LoopStep::put_back(self, kept)
    }
}
