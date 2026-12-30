//! Reusable CUDA [`DraftOutput`] over a target model's already-resident [`NativeWeight`] output
//! head and host GGUF embedding table.
//!
//! Sharing the target's resident `output.weight` costs zero extra weight VRAM and projects all `m`
//! draft hidden rows (`m <= 16`) in a single column-invariant `matvec_native_invariant` launch.

use std::cell::RefCell;
use std::rc::Rc;
use std::sync::Arc;

use super::driver::{DraftOutput, TopKRow};
pub(crate) use super::taps::{GgufEmbedding, TargetEmbedding};
use crate::EngError;
use crate::family::project::cuda::{CudaWeights, WeightsBacking};
use crate::kernels::cuda::resident::quantize_q8_1::{QuantizeCall, q8_1_bytes};
use crate::kernels::cuda::resident::shortlist::{
    self, ShortlistCall, ShortlistMassCall, ShortlistRowsCall,
};
use crate::kernels::cuda::{
    CudaContext, DeviceBuffer, DeviceEvent, DeviceRange, DeviceStream, NativeWeight,
};
use crate::weights::GgufWeights;

const F32: usize = size_of::<f32>();

/// Maximum rows projected in a single `matvec_native_invariant` launch.
const MAX_BATCH_ROWS: usize = 16;

/// Lazily allocated scratch/output pair for compact draft-head shortlist readbacks (`0 B`
/// while unused).
struct ShortlistScratch {
    scratch: DeviceBuffer,
    out: DeviceBuffer,
}

/// Target vocabulary head reference, either statically borrowed or backed by shared weights.
pub(crate) enum CudaHeadRef {
    Static(&'static NativeWeight),
    Owned {
        weights: Rc<CudaWeights>,
        index: usize,
    },
}

impl CudaHeadRef {
    pub(crate) fn from_owned(weights: Rc<CudaWeights>, index: usize) -> Result<Self, EngError> {
        if weights.native_at(index).is_none() {
            return Err(EngError::BadRequest(format!(
                "cuda draft head index {index} does not reference a native weight"
            )));
        }
        Ok(Self::Owned { weights, index })
    }

    pub(crate) fn from_weights(weights: &WeightsBacking<'static>, index: usize) -> Self {
        match weights {
            WeightsBacking::Borrowed(w) => Self::Static(
                w.native_at(index)
                    .expect("validated output.weight native index"),
            ),
            WeightsBacking::Owned(w) => {
                Self::from_owned(Rc::clone(w), index).expect("validated output.weight native index")
            }
        }
    }

    pub(crate) fn as_weight(&self) -> &NativeWeight {
        match self {
            Self::Static(weight) => weight,
            Self::Owned { weights, index } => weights
                .native_at(*index)
                .expect("validated native head index"),
        }
    }
}

impl From<&'static NativeWeight> for CudaHeadRef {
    fn from(weight: &'static NativeWeight) -> Self {
        Self::Static(weight)
    }
}

/// Target LM-head and embedding adapter for CUDA model-conditioned drafters (DFlash2 / DSpark).
pub(crate) struct CudaHeadOutput {
    ctx: Rc<CudaContext>,
    stream: DeviceStream,
    head: CudaHeadRef,
    embedding: GgufEmbedding,
    embed_norm_eps: Option<f32>,
    vocab: usize,
    hidden: usize,
    max_m: usize,
    x_f32: DeviceBuffer,
    x_q8: DeviceBuffer,
    y_logits: DeviceBuffer,
    shortlist_scratch: RefCell<Option<ShortlistScratch>>,
}

impl CudaHeadOutput {
    pub(crate) fn new(
        ctx: Rc<CudaContext>,
        head: impl Into<CudaHeadRef>,
        file: &Arc<GgufWeights>,
        vocab: usize,
        hidden: usize,
        max_m: usize,
        embed_norm_eps: Option<f32>,
    ) -> Result<Self, EngError> {
        let head = head.into();
        let head_w = head.as_weight();
        let max_m = max_m.clamp(1, MAX_BATCH_ROWS);
        if head_w.n_rows() != vocab || head_w.k() != hidden {
            return Err(EngError::BadRequest(format!(
                "cuda draft head shape mismatch: weight is {}x{}, expected {}x{}",
                head_w.n_rows(),
                head_w.k(),
                vocab,
                hidden
            )));
        }
        let q8_bytes = q8_1_bytes(hidden, max_m)
            .ok_or_else(|| EngError::BadRequest("cuda draft head q8_1 size overflows".into()))?;
        let stream = ctx.stream()?;
        let x_f32 = ctx.allocate(max_m * hidden * F32)?;
        let x_q8 = ctx.allocate(q8_bytes)?;
        let y_logits = ctx.allocate(max_m * vocab * F32)?;
        let embedding = GgufEmbedding::new(file, vocab, hidden)?;
        Ok(Self {
            ctx,
            stream,
            head,
            embedding,
            embed_norm_eps,
            vocab,
            hidden,
            max_m,
            x_f32,
            x_q8,
            y_logits,
            shortlist_scratch: RefCell::new(None),
        })
    }

    /// Looks up one or more embedding rows through the shared bounded host cache (`0 B` VRAM).
    pub(crate) fn embed_rows(&self, tokens: &[u32]) -> Result<Vec<f32>, EngError> {
        let mut rows = self.embedding.rows(tokens)?;
        if let Some(eps) = self.embed_norm_eps {
            crate::family::step::embed_norm::norm_embed_rows(&mut rows, self.hidden, eps);
        }
        Ok(rows)
    }
    fn pin_row(&self, token: u32) -> Result<(), EngError> {
        self.embedding.pin_row(token)
    }
    fn cache_stats(&self) -> (u64, u64) {
        self.embedding.cache_stats()
    }

    /// Preloads and permanently pins `token` (e.g. DFlash2's `mask_token_id`) in the host cache.
    pub(crate) fn pin_embedding(&self, token: u32) -> Result<(), EngError> {
        self.pin_row(token)
    }

    /// Returns `(hits, misses)` recorded by the host embedding row cache.
    #[cfg_attr(
        not(test),
        allow(dead_code, reason = "host embed cache telemetry inspected in tests")
    )]
    pub(crate) fn embed_cache_stats(&self) -> (u64, u64) {
        self.cache_stats()
    }

    fn ensure_shortlist_scratch(&self) -> Result<(), EngError> {
        let mut slot = self.shortlist_scratch.borrow_mut();
        if slot.is_some() {
            return Ok(());
        }
        let narrow = shortlist::shape(shortlist::K)?;
        let wide = shortlist::shape(shortlist::WIDE_K)?;
        let scratch_bytes = (self.max_m * wide.result_offset).max(narrow.mass_scratch_bytes);
        let out_bytes = self.max_m * wide.part_bytes;
        let scratch = self.ctx.allocate(scratch_bytes)?;
        let out = self.ctx.allocate(out_bytes)?;
        *slot = Some(ShortlistScratch { scratch, out });
        Ok(())
    }

    fn enqueue_head_logits(&self, rows: &[&[f32]]) -> Result<usize, EngError> {
        let m = rows.len();
        debug_assert!(m >= 1 && m <= self.max_m);
        let mut x_bytes = Vec::with_capacity(m * self.hidden * F32);
        for &row in rows {
            if row.len() != self.hidden {
                return Err(EngError::BadRequest(format!(
                    "cuda draft head input width {}, expected {}",
                    row.len(),
                    self.hidden
                )));
            }
            for &v in row {
                x_bytes.extend_from_slice(&v.to_le_bytes());
            }
        }
        let x_range = self.x_f32.range(0, x_bytes.len())?;
        let q8_len = q8_1_bytes(self.hidden, m)
            .ok_or_else(|| EngError::BadRequest("cuda draft head q8_1 size overflows".into()))?;
        let q8_range = self.x_q8.range(0, q8_len)?;
        let y_bytes_len = m * self.vocab * F32;
        let y_range = self.y_logits.range(0, y_bytes_len)?;

        self.x_f32.write_at_enqueue(&self.stream, 0, &x_bytes)?;
        self.ctx.quantize_q8_1(
            &self.stream,
            QuantizeCall {
                x: x_range,
                y: q8_range,
                k: self.hidden,
                ncols: m,
            },
        )?;
        self.ctx.matvec_native_invariant(
            &self.stream,
            self.head.as_weight(),
            q8_range,
            y_range,
            m,
        )?;
        Ok(y_bytes_len)
    }

    fn project_chunk(&self, rows: &[Vec<f32>]) -> Result<Vec<Vec<f32>>, EngError> {
        let refs: Vec<&[f32]> = rows.iter().map(Vec::as_slice).collect();
        let y_bytes_len = self.enqueue_head_logits(&refs)?;
        let mut raw = vec![0u8; y_bytes_len];
        self.y_logits.read_at(&self.stream, 0, &mut raw)?;

        let mut out = Vec::with_capacity(rows.len());
        for chunk in raw.chunks_exact(self.vocab * F32) {
            out.push(
                chunk
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .copied()
                    .map(f32::from_le_bytes)
                    .collect(),
            );
        }
        Ok(out)
    }

    fn project_chunk_top_k(
        &self,
        rows: &[Vec<f32>],
        k: usize,
        layout: shortlist::Shape,
    ) -> Result<Option<Vec<TopKRow>>, EngError> {
        let m = rows.len();
        let refs: Vec<&[f32]> = rows.iter().map(Vec::as_slice).collect();
        self.ensure_shortlist_scratch()?;
        let y_bytes_len = self.enqueue_head_logits(&refs)?;
        let guard = self.shortlist_scratch.borrow();
        let buf = guard.as_ref().expect("shortlist scratch initialized");
        read_batch_top_k(
            &self.ctx,
            &self.stream,
            self.y_logits.range(0, y_bytes_len)?,
            buf,
            self.vocab,
            m,
            k,
            layout,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn read_batch_top_k(
    ctx: &CudaContext,
    stream: &DeviceStream,
    logits: crate::kernels::cuda::DeviceRange<'_>,
    buf: &ShortlistScratch,
    vocab: usize,
    m: usize,
    k: usize,
    layout: shortlist::Shape,
) -> Result<Option<Vec<TopKRow>>, EngError> {
    let scratch_stride = layout.result_offset;
    ctx.shortlist_rows(
        stream,
        ShortlistRowsCall {
            m,
            n: vocab,
            ld: vocab,
            logits,
            scratch: buf.scratch.range(0, m * scratch_stride)?,
            scratch_stride,
            out: buf.out.range(0, m * layout.part_bytes)?,
            k: layout.k,
        },
    )?;
    let mut raw = vec![0u8; m * layout.part_bytes];
    buf.out.read_at(stream, 0, &mut raw)?;
    let mut out = Vec::with_capacity(m);
    let take = k.min(vocab);
    for rec in raw.chunks_exact(layout.part_bytes) {
        let Some(mut row) = decode_shortlist_record(rec, layout, vocab) else {
            return Ok(None);
        };
        row.truncate(take);
        // shortlist.cu treats -0.0 == +0.0, whereas DFlash2's top_k_logits uses total_cmp.
        if row.iter().any(|&(_, v)| v == 0.0) {
            return Ok(None);
        }
        out.push(row);
    }
    Ok(Some(out))
}

fn read_top1_prob(
    ctx: &CudaContext,
    stream: &DeviceStream,
    logits: crate::kernels::cuda::DeviceRange<'_>,
    buf: &ShortlistScratch,
    vocab: usize,
) -> Result<Option<(u32, f32)>, EngError> {
    let layout = shortlist::shape(shortlist::K)?;
    ctx.shortlist(
        stream,
        ShortlistCall {
            logits,
            scratch: buf.scratch.range(0, layout.scratch_bytes)?,
            n: vocab,
            k: layout.k,
        },
    )?;
    ctx.shortlist_mass(
        stream,
        ShortlistMassCall {
            logits,
            scratch: buf.scratch.range(0, layout.mass_scratch_bytes)?,
            n: vocab,
            inv_temperature: 1.0,
            k: layout.k,
        },
    )?;
    // Final shortlist record and f64 mass partials sit contiguously at RESULT_OFFSET.
    const COMBINED: usize = shortlist::RESULT_BYTES + shortlist::MASS_PARTS * 8;
    let mut raw = [0u8; COMBINED];
    buf.scratch
        .read_at(stream, shortlist::RESULT_OFFSET, &mut raw)?;
    let Some(cands) = decode_shortlist_record(&raw[..shortlist::RESULT_BYTES], layout, vocab)
    else {
        return Ok(None);
    };
    let Some(&(top_id, _)) = cands.first() else {
        return Ok(None);
    };
    let denom: f64 = raw[shortlist::RESULT_BYTES..]
        .as_chunks::<8>()
        .0
        .iter()
        .map(|p| f64::from_le_bytes(*p))
        .sum();
    if !denom.is_finite() || denom <= 0.0 {
        return Ok(None);
    }
    let prob = (1.0 / denom).clamp(0.0, 1.0) as f32;
    Ok(Some((top_id as u32, prob)))
}

/// Decodes one native shortlist record (`k` `(logit, id)` pairs followed by the non-finite flag).
/// Returns `None` on truncation, non-finite flag, non-finite logit, or out-of-range id.
fn decode_shortlist_record(
    bytes: &[u8],
    layout: shortlist::Shape,
    vocab: usize,
) -> Option<TopKRow> {
    if bytes.len() < layout.part_bytes {
        return None;
    }
    let flag_at = layout.k * 8;
    if bytes[flag_at..flag_at + 4] != [0; 4] {
        return None;
    }
    let count = vocab.min(layout.k);
    let mut out = Vec::with_capacity(count);
    for entry in bytes[..count * 8].as_chunks::<8>().0 {
        let logit = f32::from_le_bytes(entry[..4].try_into().ok()?);
        let id = u32::from_le_bytes(entry[4..8].try_into().ok()?) as usize;
        if !logit.is_finite() || id >= vocab {
            return None;
        }
        out.push((id, logit));
    }
    Some(out)
}

impl TargetEmbedding for CudaHeadOutput {
    fn embed_rows(&self, tokens: &[u32]) -> Result<Vec<f32>, EngError> {
        CudaHeadOutput::embed_rows(self, tokens)
    }
    fn draft_output(&self) -> Option<&dyn DraftOutput> {
        Some(self)
    }
}

impl DraftOutput for CudaHeadOutput {
    fn embedding(&self, token: u32) -> Result<Vec<f32>, EngError> {
        self.embedding.rows(&[token])
    }

    fn project(&self, hidden: &[f32]) -> Result<Vec<f32>, EngError> {
        let mut rows = self.project_chunk(&[hidden.to_vec()])?;
        Ok(rows.pop().expect("one projected row"))
    }

    fn project_batch(&self, hidden: &[Vec<f32>]) -> Result<Vec<Vec<f32>>, EngError> {
        if hidden.is_empty() {
            return Ok(Vec::new());
        }
        let mut out = Vec::with_capacity(hidden.len());
        for chunk in hidden.chunks(self.max_m) {
            out.extend(self.project_chunk(chunk)?);
        }
        Ok(out)
    }

    fn project_batch_top_k(
        &self,
        hidden: &[Vec<f32>],
        k: usize,
    ) -> Result<Option<Vec<TopKRow>>, EngError> {
        if hidden.is_empty() {
            return Ok(Some(Vec::new()));
        }
        if k == 0 {
            for row in hidden {
                if row.len() != self.hidden {
                    return Err(EngError::BadRequest(format!(
                        "cuda draft head input width {}, expected {}",
                        row.len(),
                        self.hidden
                    )));
                }
            }
            return Ok(Some(vec![Vec::new(); hidden.len()]));
        }
        if self.vocab == 0 || self.vocab > shortlist::MAX_LOGITS || k > shortlist::WIDE_K {
            return Ok(None);
        }
        let layout = shortlist::shape(if k <= shortlist::K {
            shortlist::K
        } else {
            shortlist::WIDE_K
        })?;
        let mut out = Vec::with_capacity(hidden.len());
        for chunk in hidden.chunks(self.max_m) {
            let Some(rows) = self.project_chunk_top_k(chunk, k, layout)? else {
                return Ok(None);
            };
            out.extend(rows);
        }
        Ok(Some(out))
    }

    fn project_device_top_k(
        &self,
        hidden: DeviceRange<'_>,
        ready: &DeviceEvent,
        rows: usize,
        k: usize,
    ) -> Result<Option<Vec<TopKRow>>, EngError> {
        if rows == 0 {
            return Ok(Some(Vec::new()));
        }
        let expected_bytes = rows
            .checked_mul(self.hidden)
            .and_then(|n| n.checked_mul(F32))
            .ok_or_else(|| EngError::BadRequest("cuda draft head hidden size overflows".into()))?;
        if hidden.bytes() != expected_bytes {
            return Err(EngError::BadRequest(format!(
                "cuda draft head device hidden bytes {}, expected {}",
                hidden.bytes(),
                expected_bytes
            )));
        }
        if !hidden.offset().is_multiple_of(F32) {
            return Err(EngError::BadRequest(format!(
                "cuda draft head device hidden offset {} is not {F32}-byte aligned",
                hidden.offset()
            )));
        }
        if k == 0 {
            return Ok(Some(vec![Vec::new(); rows]));
        }
        if rows > self.max_m
            || !self.hidden.is_multiple_of(32)
            || self.vocab == 0
            || self.vocab > shortlist::MAX_LOGITS
            || k > shortlist::WIDE_K
        {
            return Ok(None);
        }
        let layout = shortlist::shape(if k <= shortlist::K {
            shortlist::K
        } else {
            shortlist::WIDE_K
        })?;
        let q8_len = q8_1_bytes(self.hidden, rows)
            .ok_or_else(|| EngError::BadRequest("cuda draft head q8_1 size overflows".into()))?;
        let y_bytes_len = rows
            .checked_mul(self.vocab)
            .and_then(|n| n.checked_mul(F32))
            .ok_or_else(|| EngError::BadRequest("cuda draft head logits size overflows".into()))?;
        // Validate scratch and ranges before waiting on `ready` so host errors never leave
        // `self.stream` reading `hidden` on unwind.
        self.ensure_shortlist_scratch()?;
        let q8_range = self.x_q8.range(0, q8_len)?;
        let y_range = self.y_logits.range(0, y_bytes_len)?;
        self.stream.wait(ready)?;
        let run = (|| {
            self.ctx.quantize_q8_1(
                &self.stream,
                QuantizeCall {
                    x: hidden,
                    y: q8_range,
                    k: self.hidden,
                    ncols: rows,
                },
            )?;
            self.ctx.matvec_native_invariant(
                &self.stream,
                self.head.as_weight(),
                q8_range,
                y_range,
                rows,
            )?;
            let guard = self.shortlist_scratch.borrow();
            let buf = guard.as_ref().expect("shortlist scratch initialized");
            read_batch_top_k(
                &self.ctx,
                &self.stream,
                y_range,
                buf,
                self.vocab,
                rows,
                k,
                layout,
            )
        })();
        if run.is_err() {
            let _ = self.stream.synchronize();
        }
        run
    }

    fn project_top1_prob(&self, hidden: &[f32]) -> Result<Option<(u32, f32)>, EngError> {
        if self.vocab == 0 || self.vocab > shortlist::MAX_LOGITS {
            return Ok(None);
        }
        self.ensure_shortlist_scratch()?;
        let y_bytes_len = self.enqueue_head_logits(&[hidden])?;
        let guard = self.shortlist_scratch.borrow();
        let buf = guard.as_ref().expect("shortlist scratch initialized");
        let y_range = self.y_logits.range(0, y_bytes_len)?;
        read_top1_prob(&self.ctx, &self.stream, y_range, buf, self.vocab)
    }

    fn cuda_context(&self) -> Option<&CudaContext> {
        Some(&self.ctx)
    }
}

impl Drop for CudaHeadOutput {
    fn drop(&mut self) {
        // Drain pending GPU work before owned weights and buffers release.
        let _ = self.stream.synchronize();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn encode_record(
        layout: shortlist::Shape,
        entries: &[(usize, f32)],
        nonfinite: u32,
    ) -> Vec<u8> {
        let mut buf = vec![0u8; layout.part_bytes];
        for (i, &(id, logit)) in entries.iter().enumerate() {
            buf[i * 8..i * 8 + 4].copy_from_slice(&logit.to_le_bytes());
            buf[i * 8 + 4..i * 8 + 8].copy_from_slice(&(id as u32).to_le_bytes());
        }
        let flag_at = layout.k * 8;
        buf[flag_at..flag_at + 4].copy_from_slice(&nonfinite.to_le_bytes());
        buf
    }

    #[test]
    fn decode_shortlist_record_handles_k20_k64_short_vocab_and_failures() {
        for k in [shortlist::K, shortlist::WIDE_K] {
            let layout = shortlist::shape(k).unwrap();
            let short_vocab = 3;
            let entries = [(7 % short_vocab, 4.5), (2, 1.25), (0, -0.5)];
            let ok = encode_record(layout, &entries, 0);
            assert_eq!(
                decode_shortlist_record(&ok, layout, short_vocab),
                Some(entries.to_vec())
            );
            assert_eq!(
                decode_shortlist_record(&ok[..ok.len() - 1], layout, short_vocab),
                None
            );
            let flagged = encode_record(layout, &entries, 1);
            assert_eq!(decode_shortlist_record(&flagged, layout, short_vocab), None);
            let oob = encode_record(layout, &[(3, 4.5), (2, 1.0), (0, -1.0)], 0);
            assert_eq!(decode_shortlist_record(&oob, layout, short_vocab), None);
            let nan = encode_record(layout, &[(1, f32::NAN), (2, 1.0), (0, -1.0)], 0);
            assert_eq!(decode_shortlist_record(&nan, layout, short_vocab), None);
        }
    }

    fn upload_f32(ctx: &CudaContext, stream: &DeviceStream, vals: &[f32]) -> DeviceBuffer {
        let mut bytes = Vec::with_capacity(vals.len() * F32);
        for &v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        let buf = ctx.allocate(bytes.len()).expect("alloc f32 buffer");
        buf.write_at_enqueue(stream, 0, &bytes)
            .expect("upload f32 buffer");
        buf
    }

    #[test]
    fn cuda_head_shortlist_rows_and_top1_match_host_reference() {
        const NAME: &str = "family::speculate::cuda_output::tests::cuda_head_shortlist_rows_and_top1_match_host_reference";
        if !crate::kernels::cuda::device_present(NAME) {
            return;
        }
        let ctx = CudaContext::new().expect("cuda ctx");
        let stream = ctx.stream().expect("stream");
        let (m, vocab) = (4usize, 513usize);
        let narrow = shortlist::shape(shortlist::K).unwrap();
        let wide = shortlist::shape(shortlist::WIDE_K).unwrap();
        let buf = ShortlistScratch {
            scratch: ctx
                .allocate((m * wide.result_offset).max(narrow.mass_scratch_bytes))
                .unwrap(),
            out: ctx.allocate(m * wide.part_bytes).unwrap(),
        };

        let mut rows = vec![vec![0.0f32; vocab]; m];
        for (r, row) in rows.iter_mut().enumerate() {
            for (i, v) in row.iter_mut().enumerate() {
                *v = ((r * 131 + i * 17) as f32 * 0.031).sin() * 4.0 + 0.25;
            }
            // Inject an exact finite tie on row 1 to verify lowest-id ordering.
            if r == 1 {
                row[19] = 9.5;
                row[7] = 9.5;
            }
        }
        let flat: Vec<f32> = rows.iter().flatten().copied().collect();
        let dev = upload_f32(&ctx, &stream, &flat);
        for (req_k, layout) in [(8usize, narrow), (32usize, wide)] {
            let got = read_batch_top_k(
                &ctx,
                &stream,
                dev.range(0, flat.len() * F32).unwrap(),
                &buf,
                vocab,
                m,
                req_k,
                layout,
            )
            .unwrap()
            .expect("finite non-zero top-k");
            assert_eq!(got.len(), m);
            for (r, row) in rows.iter().enumerate() {
                let mut want: Vec<(usize, f32)> = row.iter().copied().enumerate().collect();
                want.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
                want.truncate(req_k);
                assert_eq!(got[r], want, "row {r} k={req_k}");
            }
        }

        // Signed-zero candidate forces safe fallback to full logits (total_cmp parity).
        let mut sz_row = vec![-1.0f32; vocab];
        sz_row[2] = -0.0;
        sz_row[5] = 0.0;
        let sz_dev = upload_f32(&ctx, &stream, &sz_row);
        assert_eq!(
            read_batch_top_k(
                &ctx,
                &stream,
                sz_dev.range(0, vocab * F32).unwrap(),
                &buf,
                vocab,
                1,
                4,
                narrow,
            )
            .unwrap(),
            None
        );

        // Non-finite row forces safe fallback on both batch top-k and top1+mass.
        let mut nan_row = rows[0].clone();
        nan_row[42] = f32::NAN;
        let nan_dev = upload_f32(&ctx, &stream, &nan_row);
        assert_eq!(
            read_batch_top_k(
                &ctx,
                &stream,
                nan_dev.range(0, vocab * F32).unwrap(),
                &buf,
                vocab,
                1,
                8,
                narrow,
            )
            .unwrap(),
            None
        );
        assert_eq!(
            read_top1_prob(
                &ctx,
                &stream,
                nan_dev.range(0, vocab * F32).unwrap(),
                &buf,
                vocab,
            )
            .unwrap(),
            None
        );

        // Finite top1 + softmax mass matches f64 host reference tightly.
        let row0_dev = upload_f32(&ctx, &stream, &rows[0]);
        let (top_id, prob) = read_top1_prob(
            &ctx,
            &stream,
            row0_dev.range(0, vocab * F32).unwrap(),
            &buf,
            vocab,
        )
        .unwrap()
        .expect("finite top1");
        let (want_id, want_max) =
            rows[0]
                .iter()
                .enumerate()
                .fold((0usize, f32::NEG_INFINITY), |(bi, bv), (i, &v)| {
                    if v > bv { (i, v) } else { (bi, bv) }
                });
        let want_denom: f64 = rows[0]
            .iter()
            .map(|&v| (f64::from(v) - f64::from(want_max)).exp())
            .sum();
        let want_prob = (1.0 / want_denom).clamp(0.0, 1.0) as f32;
        assert_eq!(top_id, want_id as u32);
        assert!(
            (prob - want_prob).abs() <= 1e-6,
            "prob={prob} want={want_prob}"
        );
        crate::kernels::cuda::record_device_test_passed(NAME);
    }

    #[test]
    fn cuda_device_event_handoff_quantize_matches_host_upload() {
        const NAME: &str = "family::speculate::cuda_output::tests::cuda_device_event_handoff_quantize_matches_host_upload";
        if !crate::kernels::cuda::device_present(NAME) {
            return;
        }
        let ctx = CudaContext::new().expect("cuda ctx");
        let producer = ctx.stream().expect("producer stream");
        let consumer = ctx.stream().expect("consumer stream");
        let ready = ctx.event().expect("ready event");
        let (rows, hidden) = (3usize, 64usize);
        let total = rows * hidden;
        let data: Vec<f32> = (0..total)
            .map(|i| ((i * 29) as f32 * 0.041).sin() * 2.5)
            .collect();
        let dev_src = upload_f32(&ctx, &producer, &data);
        producer.record(&ready).expect("record ready");

        let q8_len = q8_1_bytes(hidden, rows).expect("q8 size");
        let q8_direct = ctx.allocate(q8_len).expect("q8 direct");
        let q8_reupload = ctx.allocate(q8_len).expect("q8 reupload");

        // Consumer stream waits on GPU event and quantizes directly from producer's buffer.
        consumer.wait(&ready).expect("wait ready");
        ctx.quantize_q8_1(
            &consumer,
            QuantizeCall {
                x: dev_src.range(0, total * F32).unwrap(),
                y: q8_direct.range(0, q8_len).unwrap(),
                k: hidden,
                ncols: rows,
            },
        )
        .expect("direct quantize");
        let mut got = vec![0u8; q8_len];
        q8_direct.read_at(&consumer, 0, &mut got).unwrap();

        // Reference: host round-trip upload into a separate buffer then quantize.
        let dev_reupload = upload_f32(&ctx, &consumer, &data);
        ctx.quantize_q8_1(
            &consumer,
            QuantizeCall {
                x: dev_reupload.range(0, total * F32).unwrap(),
                y: q8_reupload.range(0, q8_len).unwrap(),
                k: hidden,
                ncols: rows,
            },
        )
        .expect("reupload quantize");
        let mut want = vec![0u8; q8_len];
        q8_reupload.read_at(&consumer, 0, &mut want).unwrap();
        assert_eq!(got, want);
        crate::kernels::cuda::record_device_test_passed(NAME);
    }

    #[test]
    fn cuda_head_ref_rejects_out_of_range_index() {
        let empty = Rc::new(CudaWeights::from_weights(Vec::new()).expect("empty weights"));
        let err = match CudaHeadRef::from_owned(empty, 0) {
            Ok(_) => panic!("missing native head index must fail"),
            Err(err) => err,
        };
        assert!(
            err.describe()
                .contains("does not reference a native weight"),
            "{err:?}"
        );
    }
}
