//! Reusable CUDA [`DraftOutput`] over a target model's already-resident [`NativeWeight`] output
//! head and host GGUF embedding table.
//!
//! Sharing the target's resident `output.weight` costs zero extra weight VRAM and projects all `m`
//! draft hidden rows (`m <= 16`) in a single column-invariant `matvec_native_invariant` launch.

use std::cell::RefCell;
use std::rc::Rc;
use std::sync::Arc;

use super::driver::DraftOutput;
use crate::EngError;
use crate::family::project::Projector;
use crate::family::project::gguf::{GgufMatrix, GgufProjector};
use crate::kernels::cuda::resident::quantize_q8_1::{QuantizeCall, q8_1_bytes};
use crate::kernels::cuda::{CudaContext, DeviceBuffer, DeviceStream, NativeWeight};
use crate::weights::GgufWeights;

const F32: usize = size_of::<f32>();

/// Maximum rows projected in a single `matvec_native_invariant` launch.
const MAX_BATCH_ROWS: usize = 16;
/// Bounded host-RAM embedding row cache capacity (`4,096 * 4096 * 4 B = 64 MiB` max, `0 B` VRAM).
const HOST_EMBED_CACHE_ROWS: usize = 4096;

/// What a verify window needs from the target model's embedding: host rows of its own
/// `token_embd.weight` for the rows it feeds or verifies, and — when the provider is also a
/// draft output — that output, for the conditioning a model-conditioned drafter reads from the
/// captured taps. The step's own embedding table stays where it is; this is the host-side read.
pub(crate) trait TargetEmbedding {
    fn embed_rows(&self, tokens: &[u32]) -> Result<Vec<f32>, EngError>;
    /// The draft output behind this embedding, when a model-conditioned drafter shares it.
    fn draft_output(&self) -> Option<&dyn DraftOutput> {
        None
    }
}

/// Rows of the target's own `token_embd.weight`, read from the GGUF through the bounded host
/// cache (`0 B` VRAM). The provider of an arm that drafts from tokens alone, such as n-gram.
pub(crate) struct GgufEmbedding {
    embd: GgufMatrix,
    projector: RefCell<GgufProjector>,
}

impl GgufEmbedding {
    pub(crate) fn new(
        file: &Arc<GgufWeights>,
        vocab: usize,
        hidden: usize,
    ) -> Result<Self, EngError> {
        let embd = GgufMatrix::new(file.header(), "token_embd.weight", vocab, hidden)?;
        Ok(Self {
            embd,
            projector: RefCell::new(
                GgufProjector::new(Arc::clone(file)).with_row_cache(HOST_EMBED_CACHE_ROWS),
            ),
        })
    }
    fn rows(&self, tokens: &[u32]) -> Result<Vec<f32>, EngError> {
        self.projector.borrow_mut().rows(&self.embd, tokens)
    }
    fn pin_row(&self, token: u32) -> Result<(), EngError> {
        self.projector.borrow_mut().pin_row(&self.embd, token)
    }
    fn cache_stats(&self) -> (u64, u64) {
        self.projector.borrow().row_cache_stats()
    }
}

impl TargetEmbedding for GgufEmbedding {
    fn embed_rows(&self, tokens: &[u32]) -> Result<Vec<f32>, EngError> {
        self.rows(tokens)
    }
}

/// Target LM-head and embedding adapter for CUDA model-conditioned drafters (DFlash2 / DSpark).
pub(crate) struct CudaHeadOutput {
    ctx: Rc<CudaContext>,
    stream: DeviceStream,
    head: &'static NativeWeight,
    embedding: GgufEmbedding,
    embed_norm_eps: Option<f32>,
    vocab: usize,
    hidden: usize,
    max_m: usize,
    x_f32: DeviceBuffer,
    x_q8: DeviceBuffer,
    y_logits: DeviceBuffer,
}

impl CudaHeadOutput {
    pub(crate) fn new(
        ctx: Rc<CudaContext>,
        head: &'static NativeWeight,
        file: &Arc<GgufWeights>,
        vocab: usize,
        hidden: usize,
        max_m: usize,
        embed_norm_eps: Option<f32>,
    ) -> Result<Self, EngError> {
        let max_m = max_m.clamp(1, MAX_BATCH_ROWS);
        if head.n_rows() != vocab || head.k() != hidden {
            return Err(EngError::BadRequest(format!(
                "cuda draft head shape mismatch: weight is {}x{}, expected {}x{}",
                head.n_rows(),
                head.k(),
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

    fn project_chunk(&self, rows: &[Vec<f32>]) -> Result<Vec<Vec<f32>>, EngError> {
        let m = rows.len();
        debug_assert!(m >= 1 && m <= self.max_m);
        let mut x_bytes = Vec::with_capacity(m * self.hidden * F32);
        for row in rows {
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
        self.ctx
            .matvec_native_invariant(&self.stream, self.head, q8_range, y_range, m)?;
        let mut raw = vec![0u8; y_bytes_len];
        self.y_logits.read_at(&self.stream, 0, &mut raw)?;

        let mut out = Vec::with_capacity(m);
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

    fn cuda_context(&self) -> Option<&CudaContext> {
        Some(&self.ctx)
    }
}
