//! Flash-Next pack-shape adapter over shared [`StreamedMoeLoadPlan`](crate::family::mem::moe_context::StreamedMoeLoadPlan).

#![cfg_attr(not(test), allow(dead_code))]

use std::ops::Deref;

#[allow(unused_imports)]
pub(in super::super) use crate::family::mem::moe_context::LoadPlan;
use crate::{
    EngError,
    family::{
        exl3_pack::PackReport,
        mem::moe_context::{KvGeometry, StreamedMoeLoadPlan, TierInputs, TierShape},
        qwen::flash_next::{deltanet::DeltaState, load::model_shape, step::ModelShape},
    },
};

fn refuse(detail: String) -> EngError {
    EngError::MemoryPlan(format!("Flash-Next load plan: {detail}"))
}

/// Thin Flash-Next pack/config constructor wrapper around [`StreamedMoeLoadPlan`].
#[derive(Debug, Clone, Copy)]
pub(in super::super) struct FlashLoadPlan(StreamedMoeLoadPlan);

impl Deref for FlashLoadPlan {
    type Target = StreamedMoeLoadPlan;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl FlashLoadPlan {
    pub(in super::super) fn new(
        report: &PackReport,
        model_config: &[u8],
        ngram_bytes: u64,
        card: TierInputs,
    ) -> Result<Self, EngError> {
        let (model, kinds) = model_shape(model_config)?;
        let moe = model.moe;
        let shape = TierShape::from_pack(kinds.len(), moe.experts, moe.top_k, report.expert_bytes)?;
        let embedding_bytes = (model.vocab as u64)
            .checked_mul(moe.hidden as u64 * 2)
            .ok_or_else(|| refuse("the embedding size overflows".into()))?;
        let trunk_bytes = report
            .device_bytes
            .checked_sub(report.expert_bytes)
            .and_then(|rest| rest.checked_sub(embedding_bytes))
            .ok_or_else(|| {
                refuse("the experts and the embedding exceed the pack's device bytes".into())
            })?;
        Self::from_sizes(
            &model,
            &kinds,
            (shape, trunk_bytes, embedding_bytes),
            ngram_bytes,
            card,
        )
    }

    pub(in super::super) fn from_sizes(
        model: &ModelShape,
        kinds: &[bool],
        (shape, trunk_bytes, embedding_bytes): (TierShape, u64, u64),
        ngram_bytes: u64,
        card: TierInputs,
    ) -> Result<Self, EngError> {
        let cached_layers = kinds.iter().filter(|&&attention| attention).count() as u64;
        let delta_layers = kinds.len() as u64 - cached_layers;
        let delta_state_bytes = delta_layers
            .checked_mul(DeltaState::new(&model.delta).byte_len() as u64)
            .ok_or_else(|| refuse("the DeltaNet state bytes overflow".into()))?;
        let dims = model.qsa.dims();
        let geometry = KvGeometry {
            cached_layers,
            heads_kv: u64::from(dims.heads_kv),
            head_dim: u64::from(dims.head_dim),
            idx_dim: u64::from(dims.idx_dim),
            ratio: u64::from(dims.ratio),
        };
        StreamedMoeLoadPlan::from_geometry(
            ("Flash-Next load", "Flash-Next context budget"),
            shape,
            geometry,
            (trunk_bytes, embedding_bytes, delta_state_bytes, ngram_bytes),
            card,
        )
        .map(Self)
    }

    pub(in super::super) fn with_index_format(
        self,
        index_format: crate::family::step::layout::QsaIndexFormat,
    ) -> Self {
        Self(self.0.with_index_format(index_format))
    }
}

#[cfg(test)]
use crate::family::{device_budget::KvPlan, mem::moe_context::KvFormat, plan_rows::PlanRows};

#[cfg(test)]
mod kv_bytes_golden_tests;
#[cfg(test)]
mod tests;
