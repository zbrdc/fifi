//! Model side of the development-only residency test. Plan from the very same
//! GGUF the worker opens. No special-case weights or synthetic CUDA allocations.
use super::{
    card_load::card_loads,
    card_session::{CardSession, Q36CudaStep},
    card_session_device_tests::{rig_options, rig_spec, rig_weights},
    card_step::CardStack,
    card_weights::card_upload_plan,
    dims::StepDims,
};
use crate::{
    EngError,
    family::{
        decode_step::layer_table::LayerTable,
        decode_step::shard::ShardTable,
        gguf_model::Inventory,
        project::cuda::{
            CardUploadPlan, LoadOptions, WeightLayout, load_card_group, startup::StartupDemand,
        },
        qwen::qwen36::host::HostShape,
        session::{DecodeSession, StoreLimits},
    },
    kernels::cuda::peer_ring::{RingTransport, uniform_routes},
    weights::{GgufLimits, GgufType, GgufWeights},
};
use std::path::Path;

pub(crate) const MODEL: &str = "two-layer-session";
const CONTEXT: usize = 64;
struct Rig {
    inv: Inventory,
    dims: StepDims,
    layers: LayerTable,
    shard: ShardTable,
    uploads: Vec<CardUploadPlan>,
}

impl Rig {
    fn new() -> Result<Self, EngError> {
        let spec = rig_spec();
        let inv = Inventory::for_spec(&spec)?;
        let dims = StepDims::new(&HostShape::from_spec(&spec, 64)?, &inv)?;
        let layers = LayerTable::new(&dims, &inv)?;
        let shard = ShardTable::new(&dims.shape, 2, 32)?;
        let uploads = card_loads(&shard, &inv, GgufType::Q4K)?
            .iter()
            .enumerate()
            .map(|(card, load)| card_upload_plan(load, card))
            .collect();
        Ok(Self {
            inv,
            dims,
            layers,
            shard,
            uploads,
        })
    }
}

pub(crate) fn checkpoint() -> Result<tempfile::TempDir, EngError> {
    let rig = Rig::new()?;
    Ok(rig_weights(&rig.dims, &rig.inv, &rig.layers, true)?.0)
}

fn open(dir: &Path) -> Result<GgufWeights, EngError> {
    GgufWeights::open(
        &dir.join("session.gguf"),
        GgufLimits {
            max_header_bytes: 1 << 22,
            max_tensor_bytes: 1 << 30,
        },
        None,
    )
}

pub(crate) fn plan(dir: &Path, keys: &[String]) -> Result<StartupDemand, EngError> {
    let rig = Rig::new()?;
    CardStack::startup_demand(
        &rig.dims,
        &rig_options(CONTEXT),
        &rig.shard,
        keys,
        &uniform_routes(2, RingTransport::HostStaged),
        &open(dir)?,
        &rig.uploads,
    )
}

/// Called only inside the worker's engine thread. As in the served start,
/// the immutable model objects have process lifetime.
pub(crate) fn load(
    dir: &Path,
) -> Result<
    (
        impl crate::family::executor::ExecutorOps<Session = DecodeSession> + use<>,
        DecodeSession,
    ),
    EngError,
> {
    let rig = Rig::new()?;
    let options = rig_options(CONTEXT);
    let (mut stack, states) = CardStack::paired_fixture(&rig.dims, &options, &rig.shard)?;
    stack.enable_broadcast_sync_for_test();
    let loaded = load_card_group(
        stack.contexts(),
        &open(dir)?,
        LoadOptions {
            layout: WeightLayout::Native,
            ..Default::default()
        },
        &rig.uploads,
    )?;
    let weights = Box::leak(loaded.into_boxed_slice())
        .iter()
        .collect::<Vec<_>>();
    let session = CardSession::new(
        Box::leak(Box::new(stack)),
        states,
        Box::leak(weights.into_boxed_slice()),
        Box::leak(Box::new(rig.layers)),
        &rig.inv,
        &rig.dims,
        &options,
        vec![7].into(),
        rig.dims.shape.vocab,
        Default::default(),
        StoreLimits {
            roots: 0,
            entries: 0,
        },
        None,
        // The paired fixture does not dispatch token scoring; it does not claim
        // a score capability it has not qualified.
        false,
    )?;
    Ok((
        Q36CudaStep::Cards(Box::new(session)),
        DecodeSession::default(),
    ))
}
pub(crate) fn vocab() -> u32 {
    rig_spec().vocab
}
