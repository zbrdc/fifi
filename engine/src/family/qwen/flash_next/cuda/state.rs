//! Flash-Next CUDA model-shape validation and adapter onto canonical [`StepStateLayout`] and
//! shared [`ArenaStatePlan`] (`family/decode_step/arena_state.rs`).

pub(super) use super::driver::StateSlot;
pub(in super::super) use crate::family::decode_step::arena_state::QsaCacheStorage;
pub(super) use crate::family::decode_step::arena_state::{
    ArenaStateBytes as StateBytes, WORD_STEP_PARAMS,
};
#[cfg(test)]
pub(super) use crate::family::decode_step::arena_state::{
    WORD_PREFILL_STATUS, WORD_RESULT_PAIR, WORDS_BYTES,
};
use crate::{
    EngError,
    family::{
        AttentionKind,
        decode_step::arena_state::ArenaStatePlan,
        kv_format::KvRowShape,
        qwen::flash_next::{
            moe::context_budget::{KvFormat, KvGeometry},
            step::ModelShape,
        },
        step::layout::{AttentionSpec, QsaIndexFormat, QsaIndexerSpec, StepStateLayout},
    },
    kernels::cuda::resident::{
        gdn_conv::{ConvShape, conv_bytes},
        step_params::POS_MAX,
    },
};

const F32: usize = size_of::<f32>();

/// Head size of the QSA attention kernel (`QSA_ATTN_HEAD`).
const QSA_HEAD_DIM: usize = 256;
/// Head size of the Gated DeltaNet scan (`GDN_SCAN_HEAD_DIM`).
const GDN_HEAD_DIM: usize = 128;
/// Limits of the QSA kernels (`qsa_index.h`, `qsa_attn.h`).
const QSA_MAX_IDX_DIM: usize = 1024;
const QSA_MAX_QUERY_FLOATS: usize = 8192;
const QSA_MAX_RATIO: usize = 64;
const QSA_MAX_GROUP: usize = 32;
/// Conv taps of the resident conv kernel; its ring holds `GDN_CONV_KERNEL - 1` input rows.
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

/// QSA dimensions shared with the context budget and step plan.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct QsaGeometry {
    pub(super) cached_layers: usize,
    pub(super) heads_kv: usize,
    pub(super) head_dim: usize,
    pub(super) idx_dim: usize,
    pub(super) ratio: usize,
    pub(super) heads_q: usize,
    pub(super) idx_heads: usize,
    pub(super) budget: usize,
}

impl QsaGeometry {
    pub(super) fn q_width(&self) -> usize {
        self.heads_q * self.head_dim
    }

    pub(super) fn kv_width(&self) -> usize {
        self.heads_kv * self.head_dim
    }

    pub(super) fn idx_proj(&self) -> usize {
        (self.idx_heads + 1) * self.idx_dim
    }

    pub(super) fn proj_ld(&self) -> usize {
        2 * self.q_width() + 2 * self.kv_width() + self.idx_proj()
    }

    pub(super) fn budget_blocks(&self) -> usize {
        self.budget / self.ratio
    }

    pub(super) fn cap_blocks(&self, positions: usize) -> usize {
        positions.div_ceil(self.ratio)
    }

    pub(super) fn kv_geometry(&self) -> Result<KvGeometry, EngError> {
        let wide = |value: usize| u64::try_from(value).map_err(|_| overflow());
        Ok(KvGeometry {
            cached_layers: wide(self.cached_layers)?,
            heads_kv: wide(self.heads_kv)?,
            head_dim: wide(self.head_dim)?,
            idx_dim: wide(self.idx_dim)?,
            ratio: wide(self.ratio)?,
        })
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
        if to_usize(dims.head_dim)? != QSA_HEAD_DIM {
            return Err(refuse(format!(
                "the QSA attention takes heads of {QSA_HEAD_DIM} values, got {}",
                dims.head_dim
            )));
        }
        let (idx_dim, ratio) = (to_usize(dims.idx_dim)?, to_usize(dims.ratio)?);
        if !(32..=QSA_MAX_IDX_DIM).contains(&idx_dim)
            || !idx_dim.is_multiple_of(32)
            || to_usize(dims.idx_heads)? * idx_dim > QSA_MAX_QUERY_FLOATS
            || !(1..=QSA_MAX_RATIO).contains(&ratio)
            || to_usize(dims.heads_q)? / to_usize(dims.heads_kv)? > QSA_MAX_GROUP
        {
            return Err(refuse(format!(
                "the QSA kernels take an indexer head of a multiple of 32 up to {QSA_MAX_IDX_DIM}, \
                 at most {QSA_MAX_QUERY_FLOATS} query values, a ratio of 1 to {QSA_MAX_RATIO} and \
                 at most {QSA_MAX_GROUP} query heads per kv head, got idx_dim {idx_dim}, \
                 idx_heads {}, ratio {ratio}, heads_q {}, heads_kv {}",
                dims.idx_heads, dims.heads_q, dims.heads_kv
            )));
        }
        if dims.ratio == 0 || !(to_usize(dims.idx_dim)? * F32).is_multiple_of(to_usize(dims.ratio)?)
        {
            return Err(refuse(format!(
                "the indexer key of {} f32 values does not divide over {} positions",
                dims.idx_dim, dims.ratio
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
            qsa: QsaGeometry {
                cached_layers,
                heads_kv: to_usize(dims.heads_kv)?,
                head_dim: to_usize(dims.head_dim)?,
                idx_dim,
                ratio,
                heads_q: to_usize(dims.heads_q)?,
                idx_heads: to_usize(dims.idx_heads)?,
                budget: to_usize(dims.budget)?,
            },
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
        let indexer = QsaIndexerSpec::with_format(
            u32::try_from(self.qsa.ratio).map_err(|_| overflow())?,
            u32::try_from(self.qsa.idx_dim).map_err(|_| overflow())?,
            index_format,
        )?;
        let qsa_spec = AttentionSpec::uniform(
            qsa_cache.kv_format(),
            KvRowShape {
                heads_kv: u64::try_from(self.qsa.heads_kv).map_err(|_| overflow())?,
                head_dim: u64::try_from(self.qsa.head_dim).map_err(|_| overflow())?,
            },
            None,
        )
        .with_indexer(indexer);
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
