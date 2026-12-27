//! Translate the ShardTable manifest once for shared spill planning and upload.
use crate::family::decode_step::shard::ShardLoad;
use crate::family::project::cuda::CardUploadPlan;
use crate::family::qwen::qwen36::cuda::card_load::CardLoad;
#[cfg(test)]
use crate::{
    EngError,
    family::project::cuda::{BorrowedLoader, CudaWeights, LoadOptions},
    weights::GgufWeights,
};

/// The `load_sliced` arguments of `card`'s manifest: whole tensors named whole, sliced tensors
/// named with their slice. These arguments name the card-zero-only tensor (the embedding) only on
/// card 0.
pub(crate) fn card_upload_plan(load: &CardLoad, card: usize) -> CardUploadPlan {
    let mut plan = CardUploadPlan::default();
    for entry in &load.entries {
        match &entry.load {
            // Absent from every other card: not named, so nothing uploads
            // and no launcher can reach for it there.
            ShardLoad::CardZeroOnly if card != 0 => continue,
            ShardLoad::Sliced(spec) => {
                plan.slices.push((entry.name.clone(), spec.clone()));
                plan.names.push(entry.name.clone());
            }
            ShardLoad::Whole | ShardLoad::CardZeroOnly => {
                plan.names.push(entry.name.clone());
            }
        }
    }
    plan
}

#[cfg(test)]
pub(crate) fn load_card_weights(
    loader: &BorrowedLoader<'_>,
    weights: &GgufWeights,
    load: &CardLoad,
    card: usize,
    options: LoadOptions<'_>,
) -> Result<CudaWeights, EngError> {
    card_upload_plan(load, card).load_on(loader, weights, options)
}
