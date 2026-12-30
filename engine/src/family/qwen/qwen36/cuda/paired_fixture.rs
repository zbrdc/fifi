//! Model side of the development-only residency test. Plan from the very same
//! GGUF the worker opens. No special-case weights or synthetic CUDA allocations.
use super::{
    card_load::card_loads,
    card_session::CardSession,
    card_session_device_tests::{rig_options, rig_spec, rig_weights},
    card_step::CardStack,
    card_weights::card_upload_plan,
    dims::StepDims,
};
use crate::family::mem::WorkerGrantSpec;
use crate::weights::{sha256_hex, sha256_stream};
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
use sha2::{Digest, Sha256};
use std::{
    io::{Seek, SeekFrom},
    os::unix::fs::MetadataExt,
    path::Path,
};

pub(crate) const MODEL: &str = "two-layer-session";
const INITIAL: usize = 4;
const PAIRED_CONTEXT_ROWS: usize = 64;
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

// The trusted generator pins the entire payload, not a header or edge sample.
// Each worker re-derives the admission from the very handles used for upload.
fn stamp(weights: &GgufWeights) -> Result<(u64, i64, i64), EngError> {
    weights.require_single_file("paired rig")?;
    let m = weights
        .file()
        .metadata()
        .map_err(|e| EngError::Checkpoint(e.to_string()))?;
    Ok((m.len(), m.ctime(), m.ctime_nsec()))
}
fn content(weights: &GgufWeights) -> Result<String, EngError> {
    let mut file = weights.file();
    file.seek(SeekFrom::Start(0))
        .map_err(|e| EngError::Checkpoint(e.to_string()))?;
    let (digest, size) = sha256_stream(&mut file)?;
    if weights.shard_lens() != [size] {
        return Err(EngError::Checkpoint("paired checkpoint resized".into()));
    }
    Ok(sha256_hex(&digest))
}
pub(crate) fn anchor(dir: &Path) -> Result<String, EngError> {
    content(&open(dir)?)
}

pub(crate) fn identity(hash: &str, plan: &StartupDemand, grants: &[WorkerGrantSpec]) -> String {
    let cards = plan
        .devices()
        .iter()
        .map(|d| (&d.key, d.startup, d.peak, d.free_floor))
        .collect::<Vec<_>>();
    let bytes = serde_json::to_vec(&(
        "paired/native/q4k/host-staged/growth-v2",
        MODEL,
        INITIAL,
        PAIRED_CONTEXT_ROWS,
        hash,
        cards,
        plan.pinned_bytes(),
        plan.settled_pin,
        grants,
    ))
    .unwrap();
    let digest = sha256_hex(&Sha256::digest(&bytes).into());
    eprintln!(
        "PAIRED_PLAN pid={} digest={digest} inputs={}",
        std::process::id(),
        std::str::from_utf8(&bytes).unwrap()
    );
    digest
}

pub(crate) fn plan(dir: &Path, keys: &[String]) -> Result<StartupDemand, EngError> {
    demand(&Rig::new()?, &open(dir)?, keys)
}
fn demand(rig: &Rig, weights: &GgufWeights, keys: &[String]) -> Result<StartupDemand, EngError> {
    CardStack::startup_demand(
        &rig.dims,
        &rig_options(INITIAL),
        &rig.shard,
        keys,
        &uniform_routes(2, RingTransport::HostStaged),
        weights,
        &rig.uploads,
        Some(PAIRED_CONTEXT_ROWS),
    )
}

/// Called only inside the worker's engine thread. As in the served start,
/// the immutable model objects have process lifetime.
pub(crate) fn load(
    dir: &Path,
    expected: (&str, &str),
    grants: &[WorkerGrantSpec],
    verified: std::sync::mpsc::Sender<String>,
) -> Result<
    (
        impl crate::family::executor::ExecutorOps<Session = DecodeSession> + use<>,
        DecodeSession,
    ),
    EngError,
> {
    let rig = Rig::new()?;
    let source = open(dir)?;
    let before = stamp(&source)?;
    let keys = grants
        .iter()
        .map(|g| {
            g.device_key
                .clone()
                .ok_or_else(|| EngError::Checkpoint("missing device identity".into()))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let hash = content(&source)?;
    if hash != expected.0 {
        return Err(EngError::Checkpoint(format!(
            "paired payload mismatch: {hash}"
        )));
    }
    let measured = identity(&hash, &demand(&rig, &source, &keys)?, grants);
    if measured != expected.1 {
        return Err(EngError::Checkpoint(
            "paired admission identity mismatch".into(),
        ));
    }
    let options = rig_options(INITIAL);
    let (mut stack, states) = CardStack::paired_fixture(&rig.dims, &options, &rig.shard)?;
    stack.enable_broadcast_sync_for_test();
    let loaded = load_card_group(
        stack.contexts(),
        &source,
        LoadOptions {
            layout: WeightLayout::Native,
            ..Default::default()
        },
        &rig.uploads,
    )?;
    if before != stamp(&source)? {
        return Err(EngError::Checkpoint(
            "checkpoint changed during loading".into(),
        ));
    }
    let weights = Box::leak(loaded.into_boxed_slice())
        .iter()
        .collect::<Vec<_>>();
    let mut session = CardSession::new(
        Box::leak(Box::new(stack)),
        states,
        Box::leak(weights.into_boxed_slice()),
        Box::leak(Box::new(rig.layers)),
        &rig.inv,
        &rig.dims,
        &options,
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
    session.arm_growth(&rig.dims, rig_options(PAIRED_CONTEXT_ROWS));
    let exec = session.into_serial_decode(vec![7]);
    if crate::family::executor::ExecutorOps::has_disk_tier(&exec) {
        return Err(EngError::Checkpoint(
            "paired fixture requires a nonpersistent executor".into(),
        ));
    }
    verified
        .send(measured)
        .map_err(|_| EngError::Checkpoint("paired receiver gone".into()))?;
    Ok((exec, DecodeSession::default()))
}
pub(crate) fn vocab() -> u32 {
    rig_spec().vocab
}

// Only armed in the isolated worker subprocess, after warmup. Stop at the
// real executor boundary, not merely at queue submission.
use std::sync::{Mutex, mpsc};
type Gate = (mpsc::Sender<()>, mpsc::Receiver<()>);
static DECODE_GATE: Mutex<Option<Gate>> = Mutex::new(None);
pub(crate) fn gate_next_decode() -> (mpsc::Receiver<()>, mpsc::Sender<()>) {
    let (reached, rx) = mpsc::channel();
    let (tx, resume) = mpsc::channel();
    assert!(
        DECODE_GATE
            .lock()
            .unwrap()
            .replace((reached, resume))
            .is_none()
    );
    (rx, tx)
}
pub(super) fn before_decode() {
    let gate = DECODE_GATE.lock().unwrap().take();
    if let Some((reached, resume)) = gate {
        reached.send(()).unwrap();
        resume
            .recv_timeout(std::time::Duration::from_secs(30))
            .unwrap();
    }
}
