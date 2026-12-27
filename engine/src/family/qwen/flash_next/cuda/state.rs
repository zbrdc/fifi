//! Flash-Next CUDA model-shape validation and adapter onto canonical [`StepStateLayout`] and
//! shared [`ArenaStatePlan`] (`family/decode_step/arena_state.rs`).

pub(super) use super::driver::StateSlot;
pub(in super::super) use crate::family::decode_step::arena_state::QsaCacheStorage;
pub(super) use crate::family::decode_step::arena_state::{
    ArenaStateBytes as StateBytes, QsaGeometry, WORD_RESULT_PAIR, WORD_STEP_PARAMS,
};
#[cfg(test)]
pub(super) use crate::family::decode_step::arena_state::{WORD_PREFILL_STATUS, WORDS_BYTES};
use crate::{
    EngError,
    family::{
        AttentionKind,
        decode_step::arena_state::ArenaStatePlan,
        qwen::flash_next::{moe::context_budget::KvFormat, step::ModelShape},
        step::layout::{QsaIndexFormat, StepStateLayout},
    },
    kernels::cuda::resident::{
        gdn_conv::{ConvShape, conv_bytes},
        step_params::POS_MAX,
    },
};

const F32: usize = size_of::<f32>();

/// Head size of the Gated DeltaNet scan (`GDN_SCAN_HEAD_DIM`).
const GDN_HEAD_DIM: usize = 128;
/// Conv taps of the resident conv kernel. The kernel's ring holds `GDN_CONV_KERNEL - 1` input rows.
const GDN_CONV_KERNEL: usize = 4;

pub(super) fn overflow() -> EngError {
    EngError::MemoryPlan("Flash-Next state plan: a size overflows".to_owned())
}

pub(super) fn product(factors: &[usize]) -> Result<usize, EngError> {
    factors
        .iter()
        .try_fold(1usize, |total, &factor| total.checked_mul(factor))
        .ok_or_else(overflow)
}

pub(super) fn sum(terms: &[usize]) -> Result<usize, EngError> {
    terms
        .iter()
        .try_fold(0usize, |total, &term| total.checked_add(term))
        .ok_or_else(overflow)
}

fn refuse(detail: String) -> EngError {
    EngError::BadRequest(format!("Flash-Next state plan: {detail}"))
}

/// Gated DeltaNet dimensions the device state and step plan read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct DeltaGeometry {
    pub(super) key_heads: usize,
    pub(super) key_dim: usize,
    pub(super) value_heads: usize,
    pub(super) value_dim: usize,
    /// Channels of the conv: `2 * key_heads * key_dim + value_heads * value_dim`.
    pub(super) conv_dim: usize,
}

impl DeltaGeometry {
    pub(super) fn value_width(&self) -> usize {
        self.value_heads * self.value_dim
    }

    pub(super) fn proj_ld(&self) -> usize {
        self.conv_dim + self.value_width() + 2 * self.value_heads
    }

    fn rec_floats(&self) -> Result<usize, EngError> {
        product(&[self.value_heads, self.key_dim, self.value_dim])
    }

    fn conv_ring_floats(&self) -> Result<usize, EngError> {
        let bytes = conv_bytes(ConvShape {
            m: 1,
            channels: self.conv_dim,
            ld: self.conv_dim,
        })?
        .state;
        Ok(bytes / F32)
    }
}

/// Validated model facts read from [`ModelShape`] and per-layer mixer kinds.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct FlashGeometry {
    pub(super) layers: Vec<AttentionKind>,
    pub(super) hidden: usize,
    pub(super) branches: usize,
    pub(super) rank: usize,
    pub(super) delta: DeltaGeometry,
    pub(super) qsa: QsaGeometry,
    pub(super) experts: usize,
    pub(super) top_k: usize,
    pub(super) inter: usize,
    pub(super) shared_inter: usize,
    pub(super) vocab: usize,
    pub(super) ple_ring_floats: usize,
    pub(super) ple_embed: usize,
    pub(super) ple_layer: usize,
}

impl FlashGeometry {
    pub(super) fn new(shape: &ModelShape, kinds: &[bool]) -> Result<Self, EngError> {
        let delta = &shape.delta;
        let dims = shape.qsa.dims();
        let ple = shape.ple.dims();
        let to_usize = |value: u32| usize::try_from(value).map_err(|_| overflow());
        if delta.key_dim() != GDN_HEAD_DIM || delta.value_dim() != GDN_HEAD_DIM {
            return Err(refuse(format!(
                "the DeltaNet scan takes heads of {GDN_HEAD_DIM} values, got key {} and value {}",
                delta.key_dim(),
                delta.value_dim()
            )));
        }
        if delta.conv_kernel() != GDN_CONV_KERNEL {
            return Err(refuse(format!(
                "the resident conv takes a kernel of {GDN_CONV_KERNEL}, got {}",
                delta.conv_kernel()
            )));
        }
        if shape.ple_layer >= kinds.len() {
            return Err(refuse(format!(
                "the PLE layer {} is outside the {} layers",
                shape.ple_layer,
                kinds.len()
            )));
        }
        let layers: Vec<AttentionKind> = kinds
            .iter()
            .map(|&qsa| {
                if qsa {
                    AttentionKind::Qsa
                } else {
                    AttentionKind::DeltaNet
                }
            })
            .collect();
        let cached_layers = layers
            .iter()
            .filter(|&&kind| kind == AttentionKind::Qsa)
            .count();
        let qsa = QsaGeometry {
            cached_layers,
            heads_kv: to_usize(dims.heads_kv)?,
            head_dim: to_usize(dims.head_dim)?,
            idx_dim: to_usize(dims.idx_dim)?,
            ratio: to_usize(dims.ratio)?,
            heads_q: to_usize(dims.heads_q)?,
            idx_heads: to_usize(dims.idx_heads)?,
            budget: to_usize(dims.budget)?,
        }
        .validate_kernel_limits("Flash-Next state plan")?;
        let ple_heads = product(&[to_usize(ple.ngram - 1)?, to_usize(ple.heads_per_ngram)?])?;
        let hyper_width = shape.hyper.width();
        Ok(Self {
            layers,
            hidden: shape.hyper.hidden(),
            branches: shape.hyper.branches(),
            rank: shape.hyper.rank(),
            delta: DeltaGeometry {
                key_heads: delta.key_heads(),
                key_dim: delta.key_dim(),
                value_heads: delta.value_heads(),
                value_dim: delta.value_dim(),
                conv_dim: delta.conv_dim(),
            },
            qsa,
            experts: shape.moe.experts(),
            top_k: shape.moe.top_k(),
            inter: shape.moe.inter(),
            shared_inter: shape.moe.shared_inter(),
            vocab: shape.vocab,
            ple_ring_floats: product(&[
                hyper_width,
                to_usize(ple.conv_kernel - 1)?,
                to_usize(ple.ngram)?,
            ])?,
            ple_embed: product(&[ple_heads, to_usize(ple.head_dim)?])?,
            ple_layer: shape.ple_layer,
        })
    }

    pub(super) fn width(&self) -> usize {
        self.branches * self.hidden
    }

    pub(super) fn delta_layers(&self) -> usize {
        self.layers.len() - self.qsa.cached_layers
    }

    /// Projects this model geometry into a canonical [`StepStateLayout`].
    pub(super) fn canonical_state_layout(
        &self,
        positions: usize,
        qsa_cache: QsaCacheStorage,
        index_format: QsaIndexFormat,
    ) -> Result<StepStateLayout, EngError> {
        let qsa_spec = self.qsa.attention_spec(qsa_cache, index_format)?;
        let mut builder = StepStateLayout::builder(positions)
            .recurrent(
                self.delta_layers(),
                self.delta.conv_ring_floats()?,
                self.delta.rec_floats()?,
            )
            .extra_fixed_bytes(product(&[self.ple_ring_floats, F32])?);
        for _ in 0..self.qsa.cached_layers {
            builder = builder.push_attention(qsa_spec);
        }
        builder.finalize()
    }
}

/// Thin adapter binding [`FlashGeometry`] onto shared [`ArenaStatePlan`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct StatePlan(pub(super) ArenaStatePlan);

impl std::ops::Deref for StatePlan {
    type Target = ArenaStatePlan;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl StatePlan {
    pub(super) fn new(
        geometry: &FlashGeometry,
        positions: usize,
        format: KvFormat,
    ) -> Result<Self, EngError> {
        Self::with_qsa_cache(
            geometry,
            positions,
            format,
            QsaCacheStorage::F16,
            QsaIndexFormat::F32,
        )
    }

    pub(super) fn with_qsa_cache(
        geometry: &FlashGeometry,
        positions: usize,
        format: KvFormat,
        qsa_cache: QsaCacheStorage,
        index_format: QsaIndexFormat,
    ) -> Result<Self, EngError> {
        if !format.has_kernels() {
            return Err(refuse(format!(
                "{format:?} K/V has no attention kernel yet"
            )));
        }
        if qsa_cache == QsaCacheStorage::F32 && format != KvFormat::F16 {
            return Err(refuse(format!(
                "{format:?} K/V has no f32 attention: f32 QSA caches are an fp16 layout"
            )));
        }
        if positions == 0 || positions > POS_MAX as usize {
            return Err(refuse(format!(
                "a context of {positions} positions is outside 1..={POS_MAX}"
            )));
        }
        let layout = geometry.canonical_state_layout(positions, qsa_cache, index_format)?;
        Ok(Self(ArenaStatePlan::from_layout(layout, &geometry.layers)?))
    }

    pub(super) const fn is_position_state(slot: StateSlot) -> bool {
        ArenaStatePlan::is_position_state(slot)
    }
}
