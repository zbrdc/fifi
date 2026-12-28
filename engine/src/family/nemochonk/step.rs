//! Host F32 prefill/decode state for NemoChonk GGUF weights.
//!
//! One [`Step::advance`] consumes one token through the 40-block hybrid trunk and returns its final
//! hidden state. [`Step::logits`] projects the vocabulary row. Packed trunk matrices stay behind
//! [`GgufProjector`] and routed MXFP4 experts behind [`GgufExpertIndex`]. Only activations,
//! recurrent/Householder state, sparse KV/indexer rows and small norms live on the host.

use crate::{
    EngError,
    family::{
        kv_disk::RecurrenceDescriptor,
        kv_format::{KvFormat, KvRowShape},
        math::{delta_rule, dot, dot64, rms_plain, sigmoid, silu, softplus},
        project::Projector,
        sampler::Sampler,
        scoring::CompactRow,
        session::{Kept, TokenStepper},
        step::{
            layout::{PositionEncoding, QsaIndexerSpec, RecurrentKind},
            snapshot::{SnapshotShape, VisitSnapshotShape},
        },
    },
};

use super::project::NemoProjector;
use super::weights::{
    ACTIVATION_CLAMP, CONV_KERNEL, FfnWeights, GdpWeights, Geometry, HOUSEHOLDERS, MixerWeights,
    MoeFfn, SparseWeights, Weights, WideConnection,
};

/// Recurrent convolution and delta-rule state of one GDP block.
#[derive(Debug, Clone)]
struct GdpState {
    /// `conv_dim * (CONV_KERNEL - 1)` history, oldest sample first per channel.
    conv: Vec<f32>,
    /// `v_heads` matrices of `v_head_dim x qk_head_dim`, row-major.
    recurrent: Vec<f32>,
}

/// Sparse MQA cache and DSA indexer key cache of one sparse block.
#[derive(Debug, Clone)]
struct SparseState {
    /// One `[kv_heads][head_dim]` row per consumed position.
    keys: Vec<f32>,
    values: Vec<f32>,
    /// One `dsa_head_dim` row per consumed position.
    indexer_keys: Vec<f32>,
}

#[derive(Debug, Clone)]
enum BlockState {
    Gdp(GdpState),
    Sparse(SparseState),
}

/// All per-sequence state advanced by one token.
#[derive(Debug, Clone)]
pub(crate) struct ModelState {
    blocks: Vec<BlockState>,
    pub(crate) pos: usize,
    generation: u64,
}

impl ModelState {
    pub(crate) fn new(geometry: &Geometry) -> Self {
        let blocks = geometry
            .blocks
            .iter()
            .map(|plan| match plan.mixer {
                super::MixerKind::Gdp => BlockState::Gdp(GdpState {
                    conv: vec![0.0; geometry.conv_dim() * (CONV_KERNEL - 1)],
                    recurrent: vec![0.0; geometry.inner() * geometry.qk_head_dim],
                }),
                super::MixerKind::SparseAttention => BlockState::Sparse(SparseState {
                    keys: Vec::new(),
                    values: Vec::new(),
                    indexer_keys: Vec::new(),
                }),
            })
            .collect();
        Self {
            blocks,
            pos: 0,
            generation: 1,
        }
    }

    pub(crate) fn clear(&mut self, geometry: &Geometry) {
        // Kept snapshots own complete copies of the state, so a new sequence
        // at position 0 does not invalidate them and the generation stays.
        self.blocks = Self::new(geometry).blocks;
        self.pos = 0;
    }
}

/// One GGUF-loaded NemoChonk model with its live sequence state.
pub(crate) struct Step {
    pub(crate) weights: Weights,
    pub(crate) projector: NemoProjector,
    pub(crate) state: ModelState,
}

impl Step {
    pub(crate) fn open(weights: Weights) -> Self {
        let projector = weights.projector();
        let state = ModelState::new(weights.geometry());
        Self {
            weights,
            projector,
            state,
        }
    }

    /// Advances the model by one token and returns its final hidden state.
    pub(crate) fn advance(&mut self, token: u32) -> Result<Vec<f32>, EngError> {
        let geometry = self.weights.geometry().clone();
        if token as usize >= geometry.vocab {
            return Err(EngError::BadRequest(format!(
                "nemochonk: token {token} is outside the vocabulary {}",
                geometry.vocab
            )));
        }
        if self.state.pos >= geometry.context {
            return Err(EngError::BadRequest(format!(
                "nemochonk: position {} exceeds declared context {}",
                self.state.pos, geometry.context
            )));
        }
        let pos = self.state.pos;
        let weights = &self.weights;
        let projector = &mut self.projector;
        let state = &mut self.state;

        let embedded = projector.rows(weights.token_embd(), &[token])?;
        if embedded.len() != geometry.dim {
            return Err(EngError::Checkpoint(format!(
                "nemochonk: embedding row has {} values, expected {}",
                embedded.len(),
                geometry.dim
            )));
        }
        let mut streams = vec![0.0; geometry.hyper * geometry.dim];
        for stream in 0..geometry.hyper {
            streams[stream * geometry.dim..(stream + 1) * geometry.dim].copy_from_slice(&embedded);
        }

        for (block, layer) in weights.layers().iter().enumerate() {
            let attn_input = read_streams(
                &layer.attn_connection,
                &layer.attn_norm,
                &streams,
                geometry.eps,
                geometry.dim,
            )?;
            // The latent shortcut reads the streams before the attention write.
            let shortcut = match &layer.shortcut {
                Some((read, norm)) => Some(read_streams_weights(
                    read,
                    norm,
                    &streams,
                    geometry.eps,
                    geometry.dim,
                )?),
                None => None,
            };
            let update = match (&layer.mixer, &mut state.blocks[block]) {
                (MixerWeights::Gdp(gdp), BlockState::Gdp(gdp_state)) => {
                    gdp_step(&geometry, gdp, gdp_state, projector, &attn_input, block)?
                }
                (MixerWeights::Sparse(sparse), BlockState::Sparse(sparse_state)) => sparse_step(
                    &geometry,
                    sparse,
                    sparse_state,
                    projector,
                    &attn_input,
                    pos,
                    block,
                )?,
                _ => {
                    return Err(EngError::Checkpoint(format!(
                        "nemochonk: block {block} state does not match its mixer"
                    )));
                }
            };
            write_streams(
                &layer.attn_connection,
                &mut streams,
                &update,
                geometry.hyper,
                geometry.dim,
            );

            if let Some(norm) = &layer.ffn_norm {
                let connection = layer.ffn_connection.as_ref().ok_or_else(|| {
                    EngError::Checkpoint(format!(
                        "nemochonk: block {block} has an FFN norm without a connection"
                    ))
                })?;
                let ffn_input =
                    read_streams(connection, norm, &streams, geometry.eps, geometry.dim)?;
                let update = match &layer.ffn {
                    FfnWeights::None => {
                        return Err(EngError::Checkpoint(format!(
                            "nemochonk: block {block} has no FFN for its norm"
                        )));
                    }
                    FfnWeights::Dense(dense) => {
                        let mut hidden = projector.linear(&dense.up, &ffn_input)?;
                        clamped_relu2(&mut hidden);
                        projector.linear(&dense.down, &hidden)?
                    }
                    FfnWeights::Moe(moe) => {
                        let shortcut = shortcut.as_deref().ok_or_else(|| {
                            EngError::Checkpoint(format!(
                                "nemochonk: MoE block {block} has no shortcut read"
                            ))
                        })?;
                        moe_step(weights, projector, &geometry, moe, &ffn_input, shortcut)?
                    }
                };
                write_streams(
                    connection,
                    &mut streams,
                    &update,
                    geometry.hyper,
                    geometry.dim,
                );
            }
        }

        let final_hidden = read_streams_weights(
            weights.head_read(),
            weights.output_norm(),
            &streams,
            geometry.eps,
            geometry.dim,
        )?;
        state.pos += 1;
        Ok(final_hidden)
    }

    /// Advances the model by one chunk of prompt tokens layer-by-layer so shared
    /// cold MoE experts are staged once per bank batch across the chunk.
    pub(crate) fn advance_rows(&mut self, tokens: &[u32]) -> Result<(), EngError> {
        if tokens.is_empty() {
            return Ok(());
        }
        if tokens.len() == 1 {
            return self.advance(tokens[0]).map(drop);
        }
        let geometry = self.weights.geometry().clone();
        let (end_pos, mut rows) = self.embed_prompt_rows(&geometry, tokens)?;
        let base_pos = self.state.pos;
        for block in 0..self.weights.layers().len() {
            let shortcuts = self.advance_layer_attention(&geometry, block, &mut rows, base_pos)?;
            self.advance_layer_ffn(&geometry, block, &mut rows, &shortcuts)?;
        }
        self.state.pos = end_pos;
        Ok(())
    }

    fn embed_prompt_rows(
        &mut self,
        geometry: &Geometry,
        tokens: &[u32],
    ) -> Result<(usize, Vec<Vec<f32>>), EngError> {
        for &token in tokens {
            if token as usize >= geometry.vocab {
                return Err(EngError::BadRequest(format!(
                    "nemochonk: token {token} is outside the vocabulary {}",
                    geometry.vocab
                )));
            }
        }
        let end_pos = self.state.pos.checked_add(tokens.len()).ok_or_else(|| {
            EngError::BadRequest("nemochonk: prompt length overflows context".into())
        })?;
        if end_pos > geometry.context {
            return Err(EngError::BadRequest(format!(
                "nemochonk: position {} exceeds declared context {}",
                end_pos - 1,
                geometry.context
            )));
        }
        let mut rows = Vec::with_capacity(tokens.len());
        for &token in tokens {
            let embedded = self.projector.rows(self.weights.token_embd(), &[token])?;
            if embedded.len() != geometry.dim {
                return Err(EngError::Checkpoint(format!(
                    "nemochonk: embedding row has {} values, expected {}",
                    embedded.len(),
                    geometry.dim
                )));
            }
            let mut streams = vec![0.0; geometry.hyper * geometry.dim];
            for stream in 0..geometry.hyper {
                streams[stream * geometry.dim..(stream + 1) * geometry.dim]
                    .copy_from_slice(&embedded);
            }
            rows.push(streams);
        }
        Ok((end_pos, rows))
    }

    fn advance_layer_attention(
        &mut self,
        geometry: &Geometry,
        block: usize,
        rows: &mut [Vec<f32>],
        base_pos: usize,
    ) -> Result<Vec<Option<Vec<f32>>>, EngError> {
        let layer = &self.weights.layers()[block];
        let block_state = &mut self.state.blocks[block];
        let mut shortcuts = Vec::with_capacity(rows.len());
        for (row_idx, streams) in rows.iter_mut().enumerate() {
            let attn_input = read_streams(
                &layer.attn_connection,
                &layer.attn_norm,
                streams,
                geometry.eps,
                geometry.dim,
            )?;
            let shortcut = match &layer.shortcut {
                Some((read, norm)) => Some(read_streams_weights(
                    read,
                    norm,
                    streams,
                    geometry.eps,
                    geometry.dim,
                )?),
                None => None,
            };
            let update = match (&layer.mixer, &mut *block_state) {
                (MixerWeights::Gdp(gdp), BlockState::Gdp(gdp_state)) => gdp_step(
                    geometry,
                    gdp,
                    gdp_state,
                    &mut self.projector,
                    &attn_input,
                    block,
                )?,
                (MixerWeights::Sparse(sparse), BlockState::Sparse(sparse_state)) => sparse_step(
                    geometry,
                    sparse,
                    sparse_state,
                    &mut self.projector,
                    &attn_input,
                    base_pos + row_idx,
                    block,
                )?,
                _ => {
                    return Err(EngError::Checkpoint(format!(
                        "nemochonk: block {block} state does not match its mixer"
                    )));
                }
            };
            write_streams(
                &layer.attn_connection,
                streams,
                &update,
                geometry.hyper,
                geometry.dim,
            );
            shortcuts.push(shortcut);
        }
        Ok(shortcuts)
    }

    fn advance_layer_ffn(
        &mut self,
        geometry: &Geometry,
        block: usize,
        rows: &mut [Vec<f32>],
        shortcuts: &[Option<Vec<f32>>],
    ) -> Result<(), EngError> {
        let layer = &self.weights.layers()[block];
        let Some(norm) = &layer.ffn_norm else {
            return Ok(());
        };
        let connection = layer.ffn_connection.as_ref().ok_or_else(|| {
            EngError::Checkpoint(format!(
                "nemochonk: block {block} has an FFN norm without a connection"
            ))
        })?;
        match &layer.ffn {
            FfnWeights::None => Err(EngError::Checkpoint(format!(
                "nemochonk: block {block} has no FFN for its norm"
            ))),
            FfnWeights::Dense(dense) => {
                for streams in rows {
                    let ffn_input =
                        read_streams(connection, norm, streams, geometry.eps, geometry.dim)?;
                    let mut hidden = self.projector.linear(&dense.up, &ffn_input)?;
                    clamped_relu2(&mut hidden);
                    let update = self.projector.linear(&dense.down, &hidden)?;
                    write_streams(connection, streams, &update, geometry.hyper, geometry.dim);
                }
                Ok(())
            }
            FfnWeights::Moe(moe) => advance_layer_moe(
                (&self.weights, &mut self.projector, geometry),
                (moe, connection, norm, block),
                rows,
                shortcuts,
            ),
        }
    }

    fn head_logits(&mut self, hidden: &[f32]) -> Result<Vec<f32>, EngError> {
        let output = self.weights.output();
        let logits = self.projector.linear(output, hidden)?;
        let vocab = self.weights.geometry().vocab;
        if logits.len() != vocab {
            return Err(EngError::Checkpoint(format!(
                "nemochonk: logits row has {} values, expected {vocab}",
                logits.len()
            )));
        }
        if logits.iter().any(|value| !value.is_finite()) {
            return Err(EngError::Checkpoint(
                "nemochonk: forward pass produced non-finite logits".into(),
            ));
        }
        Ok(logits)
    }

    fn state_bytes(&self) -> u64 {
        state_bytes(&self.weights.geometry().clone(), &self.state)
    }
}

impl TokenStepper for Step {
    const OPERATION: &'static str = "nemochonk_logits";

    fn feed(&mut self, token: u32) -> Result<(), EngError> {
        self.advance(token).map(drop)
    }

    fn feed_rows(&mut self, tokens: &[u32]) -> Result<(), EngError> {
        self.advance_rows(tokens)
    }

    fn logits(&mut self, token: u32) -> Result<Vec<f32>, EngError> {
        let hidden = self.advance(token)?;
        self.head_logits(&hidden)
    }

    fn fed(&self) -> usize {
        self.state.pos
    }

    fn reset(&mut self) -> Result<(), EngError> {
        let geometry = self.weights.geometry().clone();
        self.state.clear(&geometry);
        Ok(())
    }

    fn kept_bytes(&self) -> Option<u64> {
        Some(self.state_bytes())
    }

    fn keeps_full_state_in_ram(&self) -> bool {
        true
    }

    fn keep(&mut self) -> Result<Kept, EngError> {
        let geometry = self.weights.geometry();
        let bytes = state_bytes(geometry, &self.state);
        let mut part = Vec::new();
        part.try_reserve_exact(usize::try_from(bytes).unwrap_or(usize::MAX))
            .map_err(|error| EngError::MemoryPlan(error.to_string()))?;
        // Canonical SnapshotShape order: all GDP conv rings, all GDP recurrent matrices,
        // then per sparse block (keys, values, indexer_keys).
        for block in &self.state.blocks {
            if let BlockState::Gdp(gdp) = block {
                push_f32s(&mut part, &gdp.conv);
            }
        }
        for block in &self.state.blocks {
            if let BlockState::Gdp(gdp) = block {
                push_f32s(&mut part, &gdp.recurrent);
            }
        }
        for block in &self.state.blocks {
            if let BlockState::Sparse(sparse) = block {
                push_f32s(&mut part, &sparse.keys);
                push_f32s(&mut part, &sparse.values);
                push_f32s(&mut part, &sparse.indexer_keys);
            }
        }
        Ok(Kept {
            rows: self.state.pos,
            parts: vec![part],
        })
    }

    fn put_back(&mut self, kept: &Kept) -> Result<(), EngError> {
        let geometry = self.weights.geometry();
        if kept.rows > geometry.context {
            return Err(EngError::Checkpoint(format!(
                "nemochonk: kept position {} exceeds declared context {}",
                kept.rows, geometry.context
            )));
        }
        let mut cursor = PartCursor::new(&kept.parts);
        let conv_len = geometry.conv_dim() * (CONV_KERNEL - 1);
        let rec_len = geometry.inner() * geometry.qk_head_dim;
        let gdp_count = self
            .state
            .blocks
            .iter()
            .filter(|b| matches!(b, BlockState::Gdp(_)))
            .count();
        let mut convs = Vec::with_capacity(gdp_count);
        for _ in 0..gdp_count {
            convs.push(cursor.take_f32s(conv_len)?);
        }
        let mut recs = Vec::with_capacity(gdp_count);
        for _ in 0..gdp_count {
            recs.push(cursor.take_f32s(rec_len)?);
        }
        let mut convs = convs.into_iter();
        let mut recs = recs.into_iter();
        let mut blocks = Vec::with_capacity(self.state.blocks.len());
        for block in &self.state.blocks {
            match block {
                BlockState::Gdp(_) => {
                    blocks.push(BlockState::Gdp(GdpState {
                        conv: convs.next().expect("gdp conv count matches"),
                        recurrent: recs.next().expect("gdp recurrent count matches"),
                    }));
                }
                BlockState::Sparse(_) => {
                    let kv_row = geometry.kv_heads * geometry.head_dim;
                    let len = kept.rows.checked_mul(kv_row).ok_or_else(|| {
                        EngError::Checkpoint("nemochonk: kept KV size overflows".into())
                    })?;
                    let keys = cursor.take_f32s(len)?;
                    let values = cursor.take_f32s(len)?;
                    let indexer_len =
                        kept.rows
                            .checked_mul(geometry.dsa_head_dim)
                            .ok_or_else(|| {
                                EngError::Checkpoint(
                                    "nemochonk: kept indexer size overflows".into(),
                                )
                            })?;
                    let indexer_keys = cursor.take_f32s(indexer_len)?;
                    blocks.push(BlockState::Sparse(SparseState {
                        keys,
                        values,
                        indexer_keys,
                    }));
                }
            }
        }
        let trailing = cursor.remaining();
        if trailing != 0 {
            return Err(EngError::Checkpoint(format!(
                "nemochonk: kept state has {trailing} trailing bytes"
            )));
        }
        self.state.blocks = blocks;
        self.state.pos = kept.rows;
        Ok(())
    }

    fn kept_generation(&self) -> u64 {
        self.state.generation
    }
}

/// Serving stepper selecting CUDA, native Metal, or the host CPU rollback/checkpoint step.
pub(crate) enum ServeStep {
    Cpu(Box<Step>),
    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    Cuda(Box<super::cuda_step::CudaStep>),
    #[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
    Metal {
        step: Box<crate::family::step::metal_hybrid_step::MetalHybridStep>,
        geometry: Box<Geometry>,
    },
    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    LoopStep(Box<super::recipe::LoopServeStep>),
}

impl ServeStep {
    pub(crate) fn open(
        weights: Weights,
        cuda: bool,
        loop_step: bool,
        limit: u32,
    ) -> Result<Self, EngError> {
        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
        if cuda {
            if loop_step {
                return Ok(Self::LoopStep(Box::new(
                    super::recipe::LoopServeStep::open(weights, limit as usize)?,
                )));
            }
            return Ok(Self::Cuda(Box::new(super::cuda_step::CudaStep::open(
                weights,
                limit as usize,
            )?)));
        }
        let _ = (cuda, loop_step, limit);
        Ok(Self::Cpu(Box::new(Step::open(weights))))
    }

    #[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
    pub(crate) fn open_metal(
        file: &std::path::Path,
        geometry: Geometry,
        limit: u32,
        max_piece: usize,
    ) -> Result<Self, EngError> {
        let spec = super::metal_serve::hybrid_spec_for(&geometry);
        let step = crate::family::step::metal_hybrid_step::MetalHybridStep::open_gguf(
            file,
            super::weights::LIMITS.max_header_bytes,
            spec,
            limit as usize,
            max_piece,
        )?;
        Ok(Self::Metal {
            step: Box::new(step),
            geometry: Box::new(geometry),
        })
    }

    pub(crate) fn geometry(&self) -> &Geometry {
        match self {
            Self::Cpu(step) => step.weights.geometry(),
            #[cfg(all(feature = "native-cuda", target_os = "linux"))]
            Self::Cuda(step) => step.geometry(),
            #[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
            Self::Metal { geometry, .. } => geometry,
            #[cfg(all(feature = "native-cuda", target_os = "linux"))]
            Self::LoopStep(step) => step.geometry(),
        }
    }
}

impl TokenStepper for ServeStep {
    const OPERATION: &'static str = "nemochonk_logits";

    fn feed(&mut self, token: u32) -> Result<(), EngError> {
        match self {
            Self::Cpu(step) => step.feed(token),
            #[cfg(all(feature = "native-cuda", target_os = "linux"))]
            Self::Cuda(step) => step.feed(token),
            #[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
            Self::Metal { step, .. } => step.feed(token),
            #[cfg(all(feature = "native-cuda", target_os = "linux"))]
            Self::LoopStep(step) => step.feed(token),
        }
    }

    fn feed_rows(&mut self, tokens: &[u32]) -> Result<(), EngError> {
        match self {
            Self::Cpu(step) => step.feed_rows(tokens),
            #[cfg(all(feature = "native-cuda", target_os = "linux"))]
            Self::Cuda(step) => step.feed_rows(tokens),
            #[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
            Self::Metal { step, .. } => step.feed_rows(tokens),
            #[cfg(all(feature = "native-cuda", target_os = "linux"))]
            Self::LoopStep(step) => step.feed_rows(tokens),
        }
    }

    fn logits(&mut self, token: u32) -> Result<Vec<f32>, EngError> {
        match self {
            Self::Cpu(step) => step.logits(token),
            #[cfg(all(feature = "native-cuda", target_os = "linux"))]
            Self::Cuda(step) => step.logits(token),
            #[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
            Self::Metal { step, .. } => step.logits(token),
            #[cfg(all(feature = "native-cuda", target_os = "linux"))]
            Self::LoopStep(step) => step.logits(token),
        }
    }

    fn supports_compact_scoring(&self) -> bool {
        match self {
            Self::Cpu(step) => step.supports_compact_scoring(),
            #[cfg(all(feature = "native-cuda", target_os = "linux"))]
            Self::Cuda(step) => step.supports_compact_scoring(),
            #[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
            Self::Metal { step, .. } => step.supports_compact_scoring(),
            #[cfg(all(feature = "native-cuda", target_os = "linux"))]
            Self::LoopStep(step) => step.supports_compact_scoring(),
        }
    }

    fn compact_row(
        &mut self,
        token: u32,
        selected: u32,
        sampler_vocab: usize,
    ) -> Result<Option<CompactRow>, EngError> {
        match self {
            Self::Cpu(step) => step.compact_row(token, selected, sampler_vocab),
            #[cfg(all(feature = "native-cuda", target_os = "linux"))]
            Self::Cuda(step) => step.compact_row(token, selected, sampler_vocab),
            #[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
            Self::Metal { step, .. } => step.compact_row(token, selected, sampler_vocab),
            #[cfg(all(feature = "native-cuda", target_os = "linux"))]
            Self::LoopStep(step) => step.compact_row(token, selected, sampler_vocab),
        }
    }

    fn next_token(
        &mut self,
        token: u32,
        sampler: &mut Sampler,
        sampler_vocab: usize,
    ) -> Result<u32, EngError> {
        match self {
            Self::Cpu(step) => step.next_token(token, sampler, sampler_vocab),
            #[cfg(all(feature = "native-cuda", target_os = "linux"))]
            Self::Cuda(step) => step.next_token(token, sampler, sampler_vocab),
            #[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
            Self::Metal { step, .. } => step.next_token(token, sampler, sampler_vocab),
            #[cfg(all(feature = "native-cuda", target_os = "linux"))]
            Self::LoopStep(step) => step.next_token(token, sampler, sampler_vocab),
        }
    }

    fn fed(&self) -> usize {
        match self {
            Self::Cpu(step) => step.fed(),
            #[cfg(all(feature = "native-cuda", target_os = "linux"))]
            Self::Cuda(step) => step.fed(),
            #[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
            Self::Metal { step, .. } => step.fed(),
            #[cfg(all(feature = "native-cuda", target_os = "linux"))]
            Self::LoopStep(step) => step.fed(),
        }
    }

    fn reset(&mut self) -> Result<(), EngError> {
        match self {
            Self::Cpu(step) => step.reset(),
            #[cfg(all(feature = "native-cuda", target_os = "linux"))]
            Self::Cuda(step) => step.reset(),
            #[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
            Self::Metal { step, .. } => step.reset(),
            #[cfg(all(feature = "native-cuda", target_os = "linux"))]
            Self::LoopStep(step) => step.reset(),
        }
    }

    fn kept_bytes(&self) -> Option<u64> {
        match self {
            Self::Cpu(step) => step.kept_bytes(),
            #[cfg(all(feature = "native-cuda", target_os = "linux"))]
            Self::Cuda(step) => step.kept_bytes(),
            #[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
            Self::Metal { step, .. } => step.kept_bytes(),
            #[cfg(all(feature = "native-cuda", target_os = "linux"))]
            Self::LoopStep(step) => step.kept_bytes(),
        }
    }

    fn keeps_full_state_in_ram(&self) -> bool {
        match self {
            Self::Cpu(step) => step.keeps_full_state_in_ram(),
            #[cfg(all(feature = "native-cuda", target_os = "linux"))]
            Self::Cuda(step) => step.keeps_full_state_in_ram(),
            #[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
            Self::Metal { step, .. } => step.keeps_full_state_in_ram(),
            #[cfg(all(feature = "native-cuda", target_os = "linux"))]
            Self::LoopStep(step) => step.keeps_full_state_in_ram(),
        }
    }

    fn keep(&mut self) -> Result<Kept, EngError> {
        match self {
            Self::Cpu(step) => step.keep(),
            #[cfg(all(feature = "native-cuda", target_os = "linux"))]
            Self::Cuda(step) => step.keep(),
            #[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
            Self::Metal { step, .. } => step.keep(),
            #[cfg(all(feature = "native-cuda", target_os = "linux"))]
            Self::LoopStep(step) => step.keep(),
        }
    }

    fn put_back(&mut self, kept: &Kept) -> Result<(), EngError> {
        match self {
            Self::Cpu(step) => step.put_back(kept),
            #[cfg(all(feature = "native-cuda", target_os = "linux"))]
            Self::Cuda(step) => step.put_back(kept),
            #[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
            Self::Metal { step, .. } => step.put_back(kept),
            #[cfg(all(feature = "native-cuda", target_os = "linux"))]
            Self::LoopStep(step) => step.put_back(kept),
        }
    }

    fn kept_generation(&self) -> u64 {
        match self {
            Self::Cpu(step) => step.kept_generation(),
            #[cfg(all(feature = "native-cuda", target_os = "linux"))]
            Self::Cuda(step) => step.kept_generation(),
            #[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
            Self::Metal { step, .. } => step.kept_generation(),
            #[cfg(all(feature = "native-cuda", target_os = "linux"))]
            Self::LoopStep(step) => step.kept_generation(),
        }
    }

    fn moe_heat_counts(&self) -> Option<crate::family::mem::moe_heat::MoeHeatCountsSnapshot> {
        match self {
            #[cfg(all(feature = "native-cuda", target_os = "linux"))]
            Self::Cuda(step) => step.moe_heat_counts(),
            #[cfg(all(feature = "native-cuda", target_os = "linux"))]
            Self::LoopStep(step) => step.moe_heat_counts(),
            #[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
            Self::Metal { step, .. } => step.moe_heat_counts(),
            _ => None,
        }
    }

    fn apply_cassette_op(
        &mut self,
        op: &crate::family::step::cassette::CassetteSelectOp,
    ) -> crate::family::step::cassette::CassetteApplyOutcome {
        let _ = op;
        match self {
            #[cfg(all(feature = "native-cuda", target_os = "linux"))]
            Self::Cuda(step) => step.apply_cassette_op(op),
            #[cfg(all(feature = "native-cuda", target_os = "linux"))]
            Self::LoopStep(step) => step.apply_cassette_op(op),
            #[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
            Self::Metal { step, .. } => step.apply_cassette_op(op),
            _ => crate::family::step::cassette::unsupported_outcome(),
        }
    }
}

fn read_streams(
    connection: &WideConnection,
    norm: &[f32],
    streams: &[f32],
    eps: f32,
    dim: usize,
) -> Result<Vec<f32>, EngError> {
    read_streams_weights(&connection.read, norm, streams, eps, dim)
}

fn read_streams_weights(
    read: &[f32],
    norm: &[f32],
    streams: &[f32],
    eps: f32,
    dim: usize,
) -> Result<Vec<f32>, EngError> {
    let hyper = read.len();
    if streams.len() != hyper * dim {
        return Err(EngError::Checkpoint(format!(
            "nemochonk: residual streams have {} values, expected {}",
            streams.len(),
            hyper * dim
        )));
    }
    let mut mixed = vec![0.0f32; dim];
    for (stream, &factor) in read.iter().enumerate() {
        let row = &streams[stream * dim..(stream + 1) * dim];
        for (value, source) in mixed.iter_mut().zip(row) {
            *value += factor * source;
        }
    }
    rms_plain(&mixed, norm, eps)
}

fn write_streams(
    connection: &WideConnection,
    streams: &mut [f32],
    update: &[f32],
    hyper: usize,
    dim: usize,
) {
    let old = streams.to_vec();
    for out_stream in 0..hyper {
        let write = connection.write[out_stream];
        let out = &mut streams[out_stream * dim..(out_stream + 1) * dim];
        for i in 0..dim {
            let mut value = 0.0f32;
            for in_stream in 0..hyper {
                let mix = connection.mix[out_stream * hyper + in_stream];
                value += mix * old[in_stream * dim + i];
            }
            out[i] = value + write * update[i];
        }
    }
}

fn gdp_step(
    geometry: &Geometry,
    gdp: &GdpWeights,
    state: &mut GdpState,
    projector: &mut NemoProjector,
    x: &[f32],
    block: usize,
) -> Result<Vec<f32>, EngError> {
    let q_raw = projector.linear(&gdp.q, x)?;
    let k_raw = projector.linear(&gdp.k, x)?;
    let v_raw = projector.linear(&gdp.v, x)?;
    let mut raw = Vec::with_capacity(geometry.conv_dim());
    raw.extend_from_slice(&q_raw);
    raw.extend_from_slice(&k_raw);
    raw.extend_from_slice(&v_raw);
    if raw.len() != geometry.conv_dim()
        || state.conv.len() != geometry.conv_dim() * (CONV_KERNEL - 1)
    {
        return Err(EngError::Checkpoint(format!(
            "nemochonk: block {block} GDP projection width differs from geometry"
        )));
    }

    let mut mixed = vec![0.0f32; geometry.conv_dim()];
    for channel in 0..geometry.conv_dim() {
        let history = channel * (CONV_KERNEL - 1);
        let taps = &gdp.conv[channel * CONV_KERNEL..(channel + 1) * CONV_KERNEL];
        let mut value = 0.0f32;
        for (tap, &sample) in taps[..CONV_KERNEL - 1]
            .iter()
            .zip(&state.conv[history..history + CONV_KERNEL - 1])
        {
            value += tap * sample;
        }
        value += taps[CONV_KERNEL - 1] * raw[channel];
        state.conv[history] = state.conv[history + 1];
        state.conv[history + 1] = state.conv[history + 2];
        state.conv[history + 2] = raw[channel];
        mixed[channel] = silu(value);
    }

    let q_dim = geometry.q_dim();
    let k_dim = geometry.k_dim();
    let v_dim = geometry.v_dim();
    let inner = geometry.inner();
    let d = geometry.qk_head_dim;
    let dv = geometry.v_head_dim;
    let v_base = q_dim + k_dim;
    if v_base + v_dim != mixed.len() {
        return Err(EngError::Checkpoint(format!(
            "nemochonk: block {block} GDP value layout differs from geometry"
        )));
    }
    let q_scale = 1.0f32 / (d as f32).sqrt();

    let mut q_norm = vec![0.0f32; q_dim];
    for head in 0..geometry.qk_heads {
        let src = &mixed[head * d..(head + 1) * d];
        let norm = l2_normalize(src);
        for (dst, value) in q_norm[head * d..(head + 1) * d].iter_mut().zip(norm) {
            *dst = value * q_scale;
        }
    }
    let mut k_norm = vec![0.0f32; k_dim];
    for step in 0..HOUSEHOLDERS {
        for head in 0..geometry.qk_heads {
            let offset = q_dim + (step * geometry.qk_heads + head) * d;
            let src = &mixed[offset..offset + d];
            let norm = l2_normalize(src);
            k_norm
                [(step * geometry.qk_heads + head) * d..(step * geometry.qk_heads + head + 1) * d]
                .copy_from_slice(&norm);
        }
    }
    let alpha = projector.linear(&gdp.alpha, x)?;
    let beta_logits = projector.linear(&gdp.beta, x)?;
    if alpha.len() != geometry.qk_heads || beta_logits.len() != geometry.qk_heads * HOUSEHOLDERS {
        return Err(EngError::Checkpoint(format!(
            "nemochonk: block {block} GDP gates differ from geometry"
        )));
    }

    if state.recurrent.len() != inner * d {
        return Err(EngError::Checkpoint(format!(
            "nemochonk: block {block} GDP recurrent state has wrong size"
        )));
    }
    let mut final_out = vec![0.0f32; inner];
    let zero_q = vec![0.0f32; d];
    for head in 0..geometry.v_heads {
        // GGUF conversion stores `-exp(A_log)`, so this is the vendor's
        // `-a_log.exp() * softplus(alpha + dt_bias)` with its lower bound.
        let mut log_decay = gdp.a[head] * softplus(alpha[head] + gdp.dt_bias[head]);
        if let Some(lower) = geometry.decay_min {
            log_decay = log_decay.max(lower);
        }
        let decay = log_decay.exp();
        let state_slice = &mut state.recurrent[head * dv * d..(head + 1) * dv * d];
        for step in 0..HOUSEHOLDERS {
            let q = if step == HOUSEHOLDERS - 1 {
                &q_norm[head * d..(head + 1) * d]
            } else {
                &zero_q[..]
            };
            let k_offset = (step * geometry.qk_heads + head) * d;
            let k = &k_norm[k_offset..k_offset + d];
            let v_offset = v_base + (step * geometry.qk_heads + head) * dv;
            let v = &mixed[v_offset..v_offset + dv];
            let beta = sigmoid(beta_logits[step * geometry.qk_heads + head]);
            let out = delta_rule(
                state_slice,
                (q, k, v),
                (if step == 0 { decay } else { 1.0 }, beta),
            );
            if step == HOUSEHOLDERS - 1 {
                final_out[head * dv..(head + 1) * dv].copy_from_slice(&out);
            }
        }
    }

    let gate = projector.linear(&gdp.gate, x)?;
    if gate.len() != inner {
        return Err(EngError::Checkpoint(format!(
            "nemochonk: block {block} GDP output gate differs from geometry"
        )));
    }
    for (value, &g) in final_out.iter_mut().zip(&gate) {
        *value *= silu(g);
    }
    let mut normed = vec![0.0f32; inner];
    for head in 0..geometry.v_heads {
        let start = head * dv;
        let norm = rms_plain(
            &final_out[start..start + dv],
            &gdp.norm[start..start + dv],
            geometry.eps,
        )?;
        normed[start..start + dv].copy_from_slice(&norm);
    }
    projector.linear(&gdp.output, &normed)
}

fn sparse_step(
    geometry: &Geometry,
    sparse: &SparseWeights,
    state: &mut SparseState,
    projector: &mut NemoProjector,
    x: &[f32],
    pos: usize,
    block: usize,
) -> Result<Vec<f32>, EngError> {
    let q = projector.linear(&sparse.q, x)?;
    let k = projector.linear(&sparse.k, x)?;
    let v = projector.linear(&sparse.v, x)?;
    let q_width = geometry.heads * geometry.head_dim;
    let kv_width = geometry.kv_heads * geometry.head_dim;
    if q.len() != q_width || k.len() != kv_width || v.len() != kv_width {
        return Err(EngError::Checkpoint(format!(
            "nemochonk: block {block} sparse projections differ from geometry"
        )));
    }
    let expected_rows = pos;
    if state.keys.len() != expected_rows * kv_width
        || state.values.len() != expected_rows * kv_width
        || state.indexer_keys.len() != expected_rows * geometry.dsa_head_dim
    {
        return Err(EngError::Checkpoint(format!(
            "nemochonk: block {block} sparse cache is not at position {pos}"
        )));
    }
    state.keys.extend_from_slice(&k);
    state.values.extend_from_slice(&v);

    let idx = &sparse.indexer;
    let q_input_norm = layer_norm(x, &idx.q_norm_weight, &idx.q_norm_bias, geometry.dsa_eps)?;
    let q_idx = projector.linear(&idx.attn_q_b, &q_input_norm)?;
    let mut weights = projector.linear(&idx.proj, x)?;
    let k_raw = projector.linear(&idx.attn_k, x)?;
    let k_idx = layer_norm(
        &k_raw,
        &idx.k_norm_weight,
        &idx.k_norm_bias,
        geometry.dsa_eps,
    )?;
    if q_idx.len() != geometry.dsa_heads * geometry.dsa_head_dim
        || weights.len() != geometry.dsa_heads
        || k_idx.len() != geometry.dsa_head_dim
    {
        return Err(EngError::Checkpoint(format!(
            "nemochonk: block {block} indexer projections differ from geometry"
        )));
    }
    let weight_scale = 1.0f32 / ((geometry.dsa_head_dim * geometry.dsa_heads) as f32).sqrt();
    for weight in &mut weights {
        *weight *= weight_scale;
    }
    state.indexer_keys.extend_from_slice(&k_idx);

    let rows = pos + 1;
    let selected = if rows <= geometry.dsa_topk {
        (0..rows).collect::<Vec<_>>()
    } else {
        top_k_indices(
            &q_idx,
            &weights,
            &state.indexer_keys,
            rows,
            geometry.dsa_heads,
            geometry.dsa_head_dim,
            geometry.dsa_topk,
        )
    };

    let group = geometry.heads / geometry.kv_heads;
    let scale = 1.0f32 / (geometry.head_dim as f32).sqrt();
    let mut attended = vec![0.0f32; q_width];
    let mut logits = vec![0.0f32; selected.len()];
    for head in 0..geometry.heads {
        let qh = &q[head * geometry.head_dim..(head + 1) * geometry.head_dim];
        let kv_head = head / group;
        for (slot, &row) in selected.iter().enumerate() {
            let key = &state.keys[row * kv_width + kv_head * geometry.head_dim
                ..row * kv_width + (kv_head + 1) * geometry.head_dim];
            logits[slot] = dot(qh, key)? * scale;
        }
        let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0.0f32;
        for logit in &mut logits {
            *logit = (*logit - max).exp();
            sum += *logit;
        }
        for (slot, &row) in selected.iter().enumerate() {
            let weight = logits[slot] / sum;
            let value = &state.values[row * kv_width + kv_head * geometry.head_dim
                ..row * kv_width + (kv_head + 1) * geometry.head_dim];
            for j in 0..geometry.head_dim {
                attended[head * geometry.head_dim + j] += weight * value[j];
            }
        }
    }
    projector.linear(&sparse.output, &attended)
}

fn top_k_indices(
    q: &[f32],
    weights: &[f32],
    keys: &[f32],
    rows: usize,
    heads: usize,
    dim: usize,
    topk: usize,
) -> Vec<usize> {
    let mut scores: Vec<(f32, usize)> = Vec::with_capacity(rows);
    for row in 0..rows {
        let key = &keys[row * dim..(row + 1) * dim];
        let mut score = 0.0f32;
        for head in 0..heads {
            let qh = &q[head * dim..(head + 1) * dim];
            let dot = dot64(qh, key) as f32;
            if dot > 0.0 {
                score += weights[head] * dot;
            }
        }
        scores.push((score, row));
    }
    scores.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    scores.truncate(topk);
    let mut selected: Vec<usize> = scores.into_iter().map(|(_, row)| row).collect();
    selected.sort_unstable();
    selected
}

fn advance_layer_moe(
    (weights, projector, geometry): (&Weights, &mut NemoProjector, &Geometry),
    (moe, connection, norm, block): (&MoeFfn, &WideConnection, &[f32], usize),
    rows: &mut [Vec<f32>],
    shortcuts: &[Option<Vec<f32>>],
) -> Result<(), EngError> {
    let mut ffn_inputs = Vec::with_capacity(rows.len());
    let mut selected_rows = Vec::with_capacity(rows.len());
    let mut latents = Vec::with_capacity(rows.len());
    for (row_idx, streams) in rows.iter().enumerate() {
        let ffn_input = read_streams(connection, norm, streams, geometry.eps, geometry.dim)?;
        let shortcut = shortcuts[row_idx].as_deref().ok_or_else(|| {
            EngError::Checkpoint(format!("nemochonk: MoE block {block} has no shortcut read"))
        })?;
        let (selected, latent) = moe_route_and_latent(projector, geometry, moe, shortcut)?;
        ffn_inputs.push(ffn_input);
        selected_rows.push(selected);
        latents.push(latent);
    }
    let mut routed_rows = Vec::with_capacity(rows.len());
    for (selected, latent) in selected_rows.iter().zip(&latents) {
        routed_rows.push(moe_accumulate_routed(
            weights, projector, geometry, moe, selected, latent,
        )?);
    }
    for ((streams, ffn_input), routed) in rows.iter_mut().zip(&ffn_inputs).zip(&routed_rows) {
        let update = moe_finish_output(projector, geometry, moe, ffn_input, routed)?;
        write_streams(connection, streams, &update, geometry.hyper, geometry.dim);
    }
    Ok(())
}

type SelectedExperts = Vec<(usize, f32)>;

fn moe_route_and_latent(
    projector: &mut NemoProjector,
    geometry: &Geometry,
    moe: &MoeFfn,
    shortcut: &[f32],
) -> Result<(SelectedExperts, Vec<f32>), EngError> {
    let logits = projector.linear(&moe.gate, shortcut)?;
    if logits.len() != geometry.experts || moe.exp_bias.len() != geometry.experts {
        return Err(EngError::Checkpoint(format!(
            "nemochonk: MoE router width differs from geometry at slot {}",
            moe.expert_slot
        )));
    }
    let selected = select_experts(
        &logits,
        &moe.exp_bias,
        geometry.top_k,
        geometry.routed_scale,
        geometry.router_bias_on_logits,
    );
    let latent = projector.linear(&moe.latent_down, shortcut)?;
    if latent.len() != geometry.latent {
        return Err(EngError::Checkpoint(
            "nemochonk: latent down projection width differs from geometry".into(),
        ));
    }
    Ok((selected, latent))
}

fn moe_accumulate_routed(
    weights: &Weights,
    projector: &mut NemoProjector,
    geometry: &Geometry,
    moe: &MoeFfn,
    selected: &[(usize, f32)],
    latent: &[f32],
) -> Result<Vec<f32>, EngError> {
    let mut routed = vec![0.0f32; geometry.latent];
    for &(expert, weight) in selected {
        let slices = weights.expert_index().slices(moe.expert_slot, expert)?;
        let mut up = projector.expert_slice_linear(
            &slices.up,
            geometry.expert_ff,
            geometry.latent,
            latent,
        )?;
        clamped_relu2(&mut up);
        let down = projector.expert_slice_linear(
            &slices.down,
            geometry.latent,
            geometry.expert_ff,
            &up,
        )?;
        for (acc, value) in routed.iter_mut().zip(down) {
            *acc += weight * value;
        }
    }
    Ok(routed)
}

fn moe_finish_output(
    projector: &mut NemoProjector,
    geometry: &Geometry,
    moe: &MoeFfn,
    hidden: &[f32],
    routed: &[f32],
) -> Result<Vec<f32>, EngError> {
    let routed_norm = rms_plain(routed, &moe.routed_norm, geometry.eps)?;
    let routed_up = projector.linear(&moe.latent_up, &routed_norm)?;
    let mut shared = projector.linear(&moe.shared_up, hidden)?;
    clamped_relu2(&mut shared);
    let shared_down = projector.linear(&moe.shared_down, &shared)?;
    if routed_up.len() != geometry.dim || shared_down.len() != geometry.dim {
        return Err(EngError::Checkpoint(
            "nemochonk: MoE output width differs from geometry".into(),
        ));
    }
    Ok(shared_down
        .into_iter()
        .zip(routed_up)
        .map(|(shared, routed)| shared + routed)
        .collect())
}

fn moe_step(
    weights: &Weights,
    projector: &mut NemoProjector,
    geometry: &Geometry,
    moe: &MoeFfn,
    hidden: &[f32],
    shortcut: &[f32],
) -> Result<Vec<f32>, EngError> {
    let (selected, latent) = moe_route_and_latent(projector, geometry, moe, shortcut)?;
    let routed = moe_accumulate_routed(weights, projector, geometry, moe, &selected, &latent)?;
    moe_finish_output(projector, geometry, moe, hidden, &routed)
}

/// Signed float radix key of the MistralLarge5 router: finite values preserve
/// their order and `+0.0` ranks above `-0.0`. The caller replaces NaN keys
/// with `+inf` so they tie `+inf` and fall through to the lower expert id.
fn router_radix_key(value: f32) -> i32 {
    let bits = value.to_bits();
    if (bits as i32) < 0 {
        (bits ^ 0x7fff_ffff) as i32
    } else {
        bits as i32
    }
}

/// Rank experts the way `MistralLarge5` `sigmoid_bias_routing` / `_sigmoid_bias_topk_kernel` do.
/// Keys are `logit + bias` or `sigmoid(logit) + bias`. NaN keys become `+inf`. The highest `top_k`
/// keys win, with ties going to the lower expert id. The weights are the raw unbiased sigmoid
/// scores divided by their plain sum and scaled by `routed_scale`. A zero or NaN sum
/// therefore propagates NaN weights.
fn select_experts(
    logits: &[f32],
    bias: &[f32],
    top_k: usize,
    routed_scale: f32,
    bias_on_logits: bool,
) -> Vec<(usize, f32)> {
    let scores: Vec<f32> = logits.iter().map(|&value| sigmoid(value)).collect();
    let mut ranking: Vec<(i32, usize)> = (0..logits.len())
        .map(|expert| {
            let key = if bias_on_logits {
                logits[expert] + bias[expert]
            } else {
                scores[expert] + bias[expert]
            };
            let key = if key.is_nan() { f32::INFINITY } else { key };
            (router_radix_key(key), expert)
        })
        .collect();
    ranking.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    ranking.truncate(top_k);
    let mass: f32 = ranking.iter().map(|&(_, expert)| scores[expert]).sum();
    ranking
        .into_iter()
        .map(|(_, expert)| (expert, scores[expert] / mass * routed_scale))
        .collect()
}

fn clamped_relu2(values: &mut [f32]) {
    for value in values {
        let clamped = ACTIVATION_CLAMP * (*value / ACTIVATION_CLAMP).tanh();
        // The vendor activation epilogue uses a NaN-propagating max with 0.
        *value = if clamped > 0.0 || clamped.is_nan() {
            clamped * clamped
        } else {
            0.0
        };
    }
}

fn l2_normalize(values: &[f32]) -> Vec<f32> {
    let sum: f32 = values.iter().map(|value| value * value).sum();
    let scale = 1.0f32 / (sum + 1e-6).sqrt();
    values.iter().map(|value| value * scale).collect()
}

fn layer_norm(
    values: &[f32],
    weight: &[f32],
    bias: &[f32],
    eps: f32,
) -> Result<Vec<f32>, EngError> {
    if values.len() != weight.len() || values.len() != bias.len() || values.is_empty() {
        return Err(EngError::Checkpoint(format!(
            "nemochonk: layer norm lengths {} / {} / {} disagree",
            values.len(),
            weight.len(),
            bias.len()
        )));
    }
    let n = values.len() as f64;
    let mean = values.iter().map(|&value| f64::from(value)).sum::<f64>() / n;
    let variance = values
        .iter()
        .map(|&value| {
            let delta = f64::from(value) - mean;
            delta * delta
        })
        .sum::<f64>()
        / n;
    let scale = 1.0 / (variance + f64::from(eps)).sqrt();
    Ok(values
        .iter()
        .zip(weight.iter().zip(bias))
        .map(|(&value, (&w, &b))| (((f64::from(value) - mean) * scale) as f32) * w + b)
        .collect())
}

fn state_bytes(geometry: &Geometry, state: &ModelState) -> u64 {
    state_bytes_at(geometry, state.pos)
}

/// Host F32 state bytes after `positions` consumed tokens: fixed GDP convolution
/// and recurrent matrices plus one sparse KV and indexer-key row per position.
pub(crate) fn state_bytes_at(geometry: &Geometry, positions: usize) -> u64 {
    let kv_row = geometry.kv_heads.saturating_mul(geometry.head_dim);
    let base = geometry
        .conv_dim()
        .saturating_mul(CONV_KERNEL - 1)
        .saturating_add(geometry.inner().saturating_mul(geometry.qk_head_dim))
        as u64;
    let sparse = kv_row
        .saturating_mul(2)
        .saturating_add(geometry.dsa_head_dim) as u64;
    let positions = u64::try_from(positions).unwrap_or(u64::MAX);
    geometry
        .blocks
        .iter()
        .map(|plan| match plan.mixer {
            super::MixerKind::Gdp => base,
            super::MixerKind::SparseAttention => sparse.saturating_mul(positions),
        })
        .fold(0u64, u64::saturating_add)
        .saturating_mul(4)
}

/// Canonical `step-state-v2` snapshot descriptor matching [`Step::keep`] and [`Step::put_back`].
pub(crate) fn snapshot_shape(geometry: &Geometry) -> Result<SnapshotShape, EngError> {
    let gdp_count = geometry
        .blocks
        .iter()
        .filter(|plan| plan.mixer == super::MixerKind::Gdp)
        .count();
    let ring_per_block = geometry
        .conv_dim()
        .checked_mul(CONV_KERNEL - 1)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| EngError::MemoryPlan("nemochonk: conv ring bytes overflow".into()))?;
    let rec_per_block = geometry
        .inner()
        .checked_mul(geometry.qk_head_dim)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| EngError::MemoryPlan("nemochonk: recurrent bytes overflow".into()))?;
    let ring_bytes = gdp_count
        .checked_mul(ring_per_block)
        .ok_or_else(|| EngError::MemoryPlan("nemochonk: total conv ring bytes overflow".into()))?;
    let record_bytes = gdp_count
        .checked_mul(rec_per_block)
        .ok_or_else(|| EngError::MemoryPlan("nemochonk: total recurrent bytes overflow".into()))?;
    let ring = (ring_bytes > 0).then_some(ring_bytes);
    let record = (record_bytes > 0).then_some(record_bytes);
    let idx_dim = u32::try_from(geometry.dsa_head_dim)
        .map_err(|_| EngError::Checkpoint("nemochonk: dsa_head_dim exceeds u32::MAX".into()))?;
    let indexer = QsaIndexerSpec::new(1, idx_dim)?;
    let row_shape = KvRowShape {
        heads_kv: geometry.kv_heads as u64,
        head_dim: geometry.head_dim as u64,
    };
    let visits = geometry
        .blocks
        .iter()
        .filter(|plan| plan.mixer == super::MixerKind::SparseAttention)
        .map(|_| VisitSnapshotShape {
            row_shape,
            k_format: KvFormat::F32,
            v_format: Some(KvFormat::F32),
            window: None,
            indexer: Some(indexer),
        })
        .collect();
    Ok(SnapshotShape {
        recurrent_kind: (ring.is_some() || record.is_some()).then_some(RecurrentKind::DeltaProduct),
        ring,
        record,
        extra_fixed: None,
        visits,
        visit_transforms: Vec::new(),
        position_encoding: Some(PositionEncoding::None),
        recurrence: RecurrenceDescriptor::stock(),
    })
}

fn push_f32s(out: &mut Vec<u8>, values: &[f32]) {
    out.reserve(values.len().saturating_mul(4));
    for chunk in values.chunks(256) {
        let mut buf = [0u8; 1024];
        for (dst, &value) in buf.as_chunks_mut::<4>().0.iter_mut().zip(chunk) {
            *dst = value.to_le_bytes();
        }
        out.extend_from_slice(&buf[..chunk.len() * 4]);
    }
}

struct PartCursor<'a> {
    parts: &'a [Vec<u8>],
    part: usize,
    offset: usize,
    rem: usize,
}

impl<'a> PartCursor<'a> {
    fn new(parts: &'a [Vec<u8>]) -> Self {
        Self {
            parts,
            part: 0,
            offset: 0,
            rem: parts.iter().map(Vec::len).sum(),
        }
    }

    fn remaining(&self) -> usize {
        self.rem
    }

    fn next_byte(&mut self) -> Result<u8, EngError> {
        while let Some(buf) = self.parts.get(self.part) {
            if let Some(&b) = buf.get(self.offset) {
                self.offset += 1;
                self.rem = self.rem.saturating_sub(1);
                return Ok(b);
            }
            self.part += 1;
            self.offset = 0;
        }
        Err(EngError::Checkpoint(
            "nemochonk: kept state is shorter than its geometry".into(),
        ))
    }

    fn take_f32s(&mut self, count: usize) -> Result<Vec<f32>, EngError> {
        let need = count
            .checked_mul(4)
            .ok_or_else(|| EngError::Checkpoint("nemochonk: kept state size overflows".into()))?;
        if self.rem < need {
            return Err(EngError::Checkpoint(
                "nemochonk: kept state is shorter than its geometry".into(),
            ));
        }
        while let Some(buf) = self.parts.get(self.part) {
            if self.offset < buf.len() {
                break;
            }
            self.part += 1;
            self.offset = 0;
        }
        if let Some(end) = self.offset.checked_add(need)
            && let Some(slice) = self
                .parts
                .get(self.part)
                .and_then(|p| p.get(self.offset..end))
        {
            self.offset = end;
            self.rem -= need;
            return Ok(slice
                .as_chunks::<4>()
                .0
                .iter()
                .map(|raw| f32::from_le_bytes(*raw))
                .collect());
        }
        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            let raw = [
                self.next_byte()?,
                self.next_byte()?,
                self.next_byte()?,
                self.next_byte()?,
            ];
            out.push(f32::from_le_bytes(raw));
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests;
