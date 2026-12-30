//! The memory plan of a Flash-Next GGUF. It joins the sizes from the tensor map to the context
//! budget and the expert tier planner that the EXL3 pack uses.
//!
//! What differs from the pack is the expert size. A pack stores every routed expert in one format,
//! so every expert has one size. A GGUF quantizes each layer's expert matrices independently. A
//! 3-bit mixed-quant file mixes IQ2_S, IQ3_XXS, IQ4_XS, IQ4_NL, and Q2_0 across layers. Thus the
//! expert size differs between layers. The planner's uniform slot is the rounded-up mean expert
//! size. Part-major stacks can add up to six bytes of alignment padding per layer. The planner
//! reserves that worst case separately from free VRAM. The staged `ExpertAllocation` computes exact
//! stack sizes. This planner is not yet wired to use it. The plan charges the disk-tier staging
//! ring for the largest record.
//!
//! The first tier puts expert slots in video memory with the same count in every layer. The
//! remaining experts sit in pinned host memory while the host's budget carries them. Otherwise, a
//! miss reads them from the GGUF files through the staging ring. Thus a host that cannot pin the
//! cold experts of an 83.6 GB model plans the disk tier. It does not refuse.

use super::{
    GgufModel,
    tensors::{Mapped, Place},
};
use crate::family::{
    qwen::flash_next::host_plan::{HostFrame, HostMemory, HostTerms},
    recipe::Global,
};
use crate::{
    EngError,
    family::{
        expert_bank::bank_tier::rung_ring_placeholder_bytes,
        qwen::flash_next::moe::{
            load_plan::FlashLoadPlan,
            tier_plan::{TierInputs, TierShape},
        },
    },
};

fn refuse(detail: impl AsRef<str>) -> EngError {
    EngError::MemoryPlan(format!("Flash-Next GGUF plan: {}", detail.as_ref()))
}

/// Two additional part starts per layer, each rounded up by at most three bytes.
pub(crate) fn stack_alignment_reserve(layers: usize) -> Result<u64, EngError> {
    u64::try_from(layers)
        .ok()
        .and_then(|n| n.checked_mul(6))
        .ok_or_else(|| refuse("expert alignment reserve overflows"))
}

/// What the plan reads from the file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(in crate::family::qwen::flash_next) struct GgufSizes {
    pub(in crate::family::qwen::flash_next) shape: TierShape,
    /// Device bytes of the resident trunk in the forms the start uploads it in.
    pub(in crate::family::qwen::flash_next) trunk_bytes: u64,
    /// The embedding table, whose rows the host gathers.
    pub(in crate::family::qwen::flash_next) embedding_bytes: u64,
    /// The n-gram table, read row by row from its file.
    pub(in crate::family::qwen::flash_next) ngram_bytes: u64,
    /// The largest per-layer expert record: what one staging slot holds.
    pub(in crate::family::qwen::flash_next) record_bytes_max: u64,
    /// The routed experts of all layers, as stored.
    pub(in crate::family::qwen::flash_next) expert_bytes: u64,
    /// Bytes of one expert record in each layer. The tier shape's uniform expert is the mean of
    /// these sizes. Thus the plan's bank bytes are exact only for a bank whose layer slots hold
    /// that layer's own record size.
    pub(in crate::family::qwen::flash_next) layer_record_bytes: Vec<u64>,
}

/// What the machine offers: the card's free memory after the CUDA context exists, and the
/// host's total and available memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Card {
    pub(crate) free_vram: u64,
    pub(crate) host: HostMemory,
    /// Video memory set aside for the prefill ring before the bank sizes itself.
    pub(crate) ring_budget: u64,
}

impl Card {
    pub(in super::super::super) fn free_after_reserves(
        self,
        layers: usize,
    ) -> Result<u64, EngError> {
        Ok(self
            .free_vram
            .saturating_sub(self.ring_budget)
            .saturating_sub(stack_alignment_reserve(layers)?))
    }
}

impl GgufModel {
    /// Keep a filler slot beside the routed picks, even without an explicit bank size.
    #[cfg(any(test, all(feature = "native-cuda", target_os = "linux")))]
    pub(crate) fn expert_slot_floor(&self, requested: Option<u32>) -> usize {
        (self.config().top_k() + 1).max(requested.unwrap_or_default() as usize)
    }

    /// The sizes the memory plan needs: the trunk as the trunk loader uploads it.
    pub(in crate::family::qwen::flash_next) fn sizes(&self) -> Result<GgufSizes, EngError> {
        self.sizes_by(Mapped::device_bytes)
    }

    /// The same sizes for the staged start, which keeps a Q8_0 hyper mixing matrix as stored.
    pub(in crate::family::qwen::flash_next) fn staged_sizes(&self) -> Result<GgufSizes, EngError> {
        self.sizes_by(Mapped::staged_device_bytes)
    }

    fn sizes_by(&self, device_bytes: fn(&Mapped) -> u64) -> Result<GgufSizes, EngError> {
        let layers = self.config.layers();
        let experts = u64::from(self.config.dims.experts);
        let top_k = self.config.dims.top_k as usize;
        let index = self.expert_index()?;
        let mut per_layer = Vec::with_capacity(layers);
        for layer in 0..layers {
            per_layer.push(
                index
                    .record_bytes(layer)
                    .map_err(|error| refuse(format!("layer {layer}: {error:?}")))?,
            );
        }
        let total = index
            .total_bytes()
            .map_err(|error| refuse(format!("{error:?}")))?;
        let record_max = index
            .max_record_bytes()
            .map_err(|error| refuse(format!("{error:?}")))?;
        let count = u64::try_from(layers)
            .ok()
            .and_then(|n| n.checked_mul(experts))
            .filter(|&n| n != 0)
            .ok_or_else(|| refuse("expert count is zero or overflows"))?;
        let shape = TierShape {
            layers,
            experts: experts as usize,
            top_k,
            expert_bytes: total.div_ceil(count),
        };
        let embedding = self
            .map
            .get(Global::Embedding, None)
            .ok_or_else(|| refuse("no embedding tensor"))?
            .bytes;
        let ngram = self
            .map
            .get(Global::NgramTable, None)
            .ok_or_else(|| refuse("no n-gram table"))?
            .bytes;
        debug_assert_eq!(total, self.map.file_bytes(Place::Experts));
        Ok(GgufSizes {
            shape,
            trunk_bytes: self.map.entries().iter().map(device_bytes).sum(),
            embedding_bytes: embedding,
            ngram_bytes: ngram,
            record_bytes_max: record_max,
            expert_bytes: total,
            layer_record_bytes: per_layer,
        })
    }

    /// The host terms of the plan come from the plan's own numbers. They include the default
    /// heap and the two host F32 PLE projections (the bytes that the pack start charges for its
    /// own). They also include the expert cache's pinned bounce buffer (one pass of the largest
    /// layer's records).
    pub(in super::super::super) fn host_terms(
        &self,
        sizes: &GgufSizes,
    ) -> Result<HostTerms, EngError> {
        let dims = &self.config.dims;
        let ple_rows = (u64::from(dims.hidden) * u64::from(dims.branches) + u64::from(dims.hidden))
            * self.config.model_shape()?.ple.embed() as u64;
        let largest = sizes.layer_record_bytes.iter().copied().max().unwrap_or(0);
        let engine_heap = HostTerms::DEFAULT
            .engine_heap
            .checked_add(ple_rows * 4)
            .and_then(|bytes| bytes.checked_add(self.config.top_k() as u64 * largest))
            .ok_or_else(|| refuse("the host terms overflow"))?;
        Ok(HostTerms {
            engine_heap,
            ..HostTerms::DEFAULT
        })
    }

    /// Stage a decode-only load plan after reserving the complete aligned GGUF step arena. Rebuild
    /// per context. This is not a prefill plan or production executor admission.
    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    pub(crate) fn load_plan_with_decode_arena(
        &self,
        card: Card,
        positions: usize,
        sm_count: u32,
    ) -> Result<(FlashLoadPlan, u64), EngError> {
        self.load_plan_with_decode_arena_rows(card, positions, sm_count, 1)
    }

    /// Stage a decode-only load plan after reserving the decode arena of a `rows`-row step.
    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    pub(crate) fn load_plan_with_decode_arena_rows(
        &self,
        card: Card,
        positions: usize,
        sm_count: u32,
        rows: usize,
    ) -> Result<(FlashLoadPlan, u64), EngError> {
        let shape = self.config.model_shape()?;
        let max_k = self.map.max_quantized_input_width()?;
        let bytes = super::super::super::cuda::gguf_decode_arena_bytes_rows(
            &shape,
            self.config.kinds(),
            positions,
            sm_count,
            max_k,
            rows,
        )?;
        let free_vram = card
            .free_vram
            .checked_sub(bytes)
            .ok_or_else(|| refuse("decode arena exceeds free VRAM"))?;
        Ok((self.load_plan_staged(Card { free_vram, ..card })?, bytes))
    }

    /// The load plan on `card`. The plan offers the disk tier and charges the staging ring. Thus a
    /// host that cannot pin cold experts plans the tier to read them from files.
    pub(in super::super::super) fn load_plan(&self, card: Card) -> Result<FlashLoadPlan, EngError> {
        self.plan_on(card, self.sizes()?)
    }

    /// The same plan for the staged start, on [`Self::staged_sizes`].
    pub(crate) fn load_plan_staged(&self, card: Card) -> Result<FlashLoadPlan, EngError> {
        self.plan_on(card, self.staged_sizes()?)
    }

    fn plan_on(&self, card: Card, sizes: GgufSizes) -> Result<FlashLoadPlan, EngError> {
        let inputs = TierInputs::measured(
            sizes.shape,
            (0, 0),
            crate::family::device_budget::KvPlan {
                positions: 1,
                bytes_per_position: 1,
            },
            card.free_after_reserves(sizes.shape.layers)?,
            HostFrame::new(card.host, self.host_terms(&sizes)?),
            rung_ring_placeholder_bytes(
                usize::try_from(sizes.record_bytes_max)
                    .map_err(|_| refuse("the largest expert record overflows usize"))?,
            ),
        );
        let shape = self.config.model_shape()?;
        FlashLoadPlan::from_sizes(
            &shape,
            self.config.kinds(),
            (sizes.shape, sizes.trunk_bytes, sizes.embedding_bytes),
            sizes.ngram_bytes,
            inputs,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::family::qwen::flash_next::load::gguf::testkit::{Spec, write_flash};

    /// The terms grow by the PLE projections' F32 bytes and the bounce buffer, and by nothing
    /// else.
    #[test]
    fn the_host_terms_charge_the_ple_projections_and_the_bounce_buffer() {
        let written = write_flash(&Spec::default());
        let model = GgufModel::open(&written.first)
            .expect("open")
            .expect("a model");
        let sizes = model.sizes().expect("sizes");
        let terms = model.host_terms(&sizes).expect("terms");
        let dims = &model.config().dims;
        let ple = (u64::from(dims.hidden) * u64::from(dims.branches) + u64::from(dims.hidden))
            * model.config().model_shape().expect("shape").ple.embed() as u64
            * 4;
        let largest = sizes.layer_record_bytes.iter().copied().max().unwrap_or(0);
        assert_eq!(
            terms.engine_heap,
            HostTerms::DEFAULT.engine_heap + ple + model.config().top_k() as u64 * largest
        );
        assert_eq!(
            terms,
            HostTerms {
                engine_heap: terms.engine_heap,
                ..HostTerms::DEFAULT
            }
        );
    }
}
