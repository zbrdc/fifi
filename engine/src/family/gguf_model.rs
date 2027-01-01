//! GGUF model opener for Qwen3.6-35B-A3B.
//!
//! The open is strict. It fails on a tensor whose type the role does not allow, an extra or missing
//! tensor, or a wrong count. The failure names the tensor or key. There is no skip mode.

use std::{
    collections::HashMap,
    path::{Path, PathBuf},
};

use self::inventory::ExpectedTensor;
pub(crate) use self::inventory::Inventory;
use super::{FamilySpec, QWEN3_6_35B_A3B};
use crate::{
    EngError,
    weights::{GgufHeader, GgufLimits, GgufTensor, GgufWeights, MetaValue, dequantize},
};

mod inventory;
#[cfg(test)]
mod tests;

#[cfg(any(test, all(feature = "native-cuda", target_os = "linux")))]
pub(crate) use inventory::Role;
pub use inventory::TensorPath;

/// `general.architecture` of the llama.cpp conversion of Qwen3.6-35B-A3B.
pub(crate) const ARCHITECTURE: &str = "qwen35moe";
const LIMITS: GgufLimits = GgufLimits {
    max_header_bytes: 100_000_000,
    max_tensor_bytes: 1 << 30,
};
// The CUDA tile rules of `kernels::cuda::plan` (Linux with native-cuda only). Keep both in step.
const TILE_ROWS: u64 = 8;
const TILE_COLS: u64 = 256;
const MAX_TILE_COLS: u64 = 32768;

/// The checks of this module cover metadata, tensor set, type, dims, and tile rules. They fail
/// as `EngError::Checkpoint` with the prefix `gguf model: `. The message names the tensor
/// or metadata key. Failures of `GgufWeights::open` pass through unchanged. A parse, IO, split,
/// unsupported-type, or header-hash failure is `Checkpoint` with the prefix `gguf: `. A tensor over
/// the 1 GiB limit is `EngError::MemoryPlan`.
pub fn open_qwen3_6_35b_a3b(
    path: &Path,
    header_sha256: Option<&str>,
) -> Result<GgufModel, EngError> {
    open_with_spec(path, header_sha256, &QWEN3_6_35B_A3B)
}

#[derive(Debug)]
pub struct GgufModel {
    /// The CUDA projector reads the planned tensors from this reader.
    pub(crate) weights: GgufWeights,
    plan: ModelPlan,
    path: PathBuf,
}

impl GgufModel {
    pub fn plan(&self) -> &ModelPlan {
        &self.plan
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// The oracle copy of the tensors that also sit on the device. The CUDA load does not call
    /// this method.
    pub fn read_host_f32(&self) -> Result<HashMap<String, Vec<f32>>, EngError> {
        let mut host = HashMap::new();
        for (name, path) in self.plan.tensors() {
            if path != TensorPath::DeviceF32 {
                continue;
            }
            let (ty, bytes) = self.weights.read_tensor(name)?;
            host.insert(name.to_owned(), dequantize(ty, &bytes)?);
        }
        Ok(host)
    }
}

/// The classified tensors of one model, in inventory order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelPlan {
    tensors: Vec<PlannedTensor>,
}

impl ModelPlan {
    pub fn tensors(&self) -> impl Iterator<Item = (&str, TensorPath)> {
        self.tensors
            .iter()
            .map(|tensor| (tensor.name.as_str(), tensor.path))
    }

    pub fn count(&self, path: TensorPath) -> usize {
        self.tensors
            .iter()
            .filter(|tensor| tensor.path == path)
            .count()
    }

    pub fn source_bytes(&self, path: TensorPath) -> u64 {
        self.tensors
            .iter()
            .filter(|tensor| tensor.path == path)
            .map(|tensor| tensor.source_bytes)
            .sum()
    }

    /// The dense projections of the family inventory. For F32, F16, or BF16 file storage, a native
    /// load encodes these tensors to Q8_0. A family that serves a role raw does not list that role,
    /// so the role keeps its raw half.
    pub fn dense_names(&self) -> Vec<&str> {
        self.tensors
            .iter()
            .filter(|tensor| tensor.dense)
            .map(|tensor| tensor.name.as_str())
            .collect()
    }

    /// Names of every tensor of the plan: each one goes to the device.
    pub fn device_names(&self) -> Vec<&str> {
        self.tensors
            .iter()
            .map(|tensor| tensor.name.as_str())
            .collect()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct PlannedTensor {
    name: String,
    path: TensorPath,
    source_bytes: u64,
    /// A dense projection of the family inventory, not a routed expert stack. For a projection
    /// stored as a plain float in the file, the native load encodes it to Q8_0.
    dense: bool,
}

fn open_with_spec(
    path: &Path,
    header_sha256: Option<&str>,
    spec: &FamilySpec,
) -> Result<GgufModel, EngError> {
    let inventory = Inventory::for_spec(spec)?;
    #[cfg_attr(
        not(feature = "native-cuda"),
        expect(unused_mut, reason = "only the CUDA load reads the dense set")
    )]
    let mut weights = GgufWeights::open(path, LIMITS, header_sha256)?;
    weights.require_single_file("the Qwen3.6 GGUF engine")?;
    let nextn = nextn_layers(weights.header())?;
    check_metadata(weights.header(), spec, nextn)?;
    if nextn > 0 {
        eprintln!(
            "gguf model: skipping the {nextn} next-token prediction block(s) blk.{}..: the {} spec has no MTP head",
            spec.layers, spec.name
        );
    }
    let pairs = match_tensors(weights.header(), &inventory, spec.name, spec.layers, nextn)?;
    let mut tensors = Vec::with_capacity(pairs.len());
    for (expected, tensor) in pairs {
        tensors.push(classify(expected, tensor)?);
    }
    let plan = ModelPlan { tensors };
    #[cfg(feature = "native-cuda")]
    weights.mark_dense(plan.dense_names());
    Ok(GgufModel {
        weights,
        plan,
        path: path.to_path_buf(),
    })
}

fn reject(message: impl Into<String>) -> EngError {
    EngError::Checkpoint(format!("gguf model: {}", message.into()))
}

/// The blocks after the model's own layers that a file carries for next-token prediction
/// (`qwen35moe.nextn_predict_layers`). An absent key yields zero. These blocks are data of the file
/// and never a reason to refuse the file.
fn nextn_layers(header: &GgufHeader) -> Result<u32, EngError> {
    let key = format!("{ARCHITECTURE}.nextn_predict_layers");
    if header.meta(&key).is_none() {
        return Ok(0);
    }
    u32::try_from(meta_count(header, &key)?)
        .map_err(|_| reject(format!("metadata key {key} is out of range")))
}

/// Reads the non-empty `general.architecture` string from `header`.
pub(crate) fn read_architecture(
    header: &GgufHeader,
    reject: impl FnOnce(String) -> EngError,
) -> Result<&str, EngError> {
    match header.meta("general.architecture") {
        Some(MetaValue::String(name)) if !name.is_empty() => Ok(name.as_str()),
        Some(MetaValue::String(_)) => {
            Err(reject("metadata key general.architecture is empty".into()))
        }
        Some(_) => Err(reject(
            "metadata key general.architecture is not a string".into(),
        )),
        None => Err(reject(
            "metadata key general.architecture is missing".into(),
        )),
    }
}

/// Checks that `header` declares `general.architecture == expected`.
pub(crate) fn expect_architecture(
    header: &GgufHeader,
    expected: &str,
    reject: impl FnOnce(String) -> EngError,
) -> Result<(), EngError> {
    let mut reject = Some(reject);
    let found = read_architecture(header, |msg| reject.take().expect("called once")(msg))?;
    if found == expected {
        return Ok(());
    }
    Err(reject.take().expect("called once")(format!(
        "metadata key general.architecture is {found:?}, expected {expected:?}"
    )))
}

fn check_metadata(header: &GgufHeader, spec: &FamilySpec, nextn: u32) -> Result<(), EngError> {
    expect_architecture(header, ARCHITECTURE, reject)?;
    let counts = [
        ("block_count", spec.layers + nextn),
        ("embedding_length", spec.hidden),
        ("expert_count", spec.experts),
        ("expert_used_count", spec.top_k),
    ];
    for (suffix, expected) in counts {
        let key = format!("{ARCHITECTURE}.{suffix}");
        let found = meta_count(header, &key)?;
        if found != u64::from(expected) {
            return Err(reject(format!(
                "metadata key {key} is {found}, expected {expected}"
            )));
        }
    }
    crate::family::yarn_policy::check_gguf_override_allowed(header, ARCHITECTURE)?;
    Ok(())
}

/// A count key of the llama.cpp conversion, which writes them as u32 or u64.
fn meta_count(header: &GgufHeader, key: &str) -> Result<u64, EngError> {
    header.meta_u64(key).ok_or_else(|| {
        let what = if header.meta(key).is_none() {
            "is missing"
        } else {
            "is not a u32 or u64 integer"
        };
        reject(format!("metadata key {key} {what}"))
    })
}

fn match_tensors<'a>(
    header: &'a GgufHeader,
    inventory: &'a Inventory,
    family: &str,
    layers: u32,
    nextn: u32,
) -> Result<Vec<(&'a ExpectedTensor, &'a GgufTensor)>, EngError> {
    // The tensors of the next-token prediction blocks are skipped, not matched.
    let skipped = |name: &str| {
        (layers..layers + nextn).any(|block| name.starts_with(&format!("blk.{block}.")))
    };
    for tensor in header.tensors() {
        if skipped(tensor.name()) {
            continue;
        }
        if inventory.get(tensor.name()).is_none() {
            return Err(reject(format!(
                "tensor {} is not in the {family} inventory",
                tensor.name()
            )));
        }
    }
    let mut pairs = Vec::with_capacity(inventory.tensors().len());
    for expected in inventory.tensors() {
        let tensor = header
            .tensor(&expected.name)
            .ok_or_else(|| reject(format!("tensor {} is missing", expected.name)))?;
        pairs.push((expected, tensor));
    }
    Ok(pairs)
}

fn classify(expected: &ExpectedTensor, tensor: &GgufTensor) -> Result<PlannedTensor, EngError> {
    let ty = tensor.ggml_type();
    let allowed = expected.allowed_types();
    // A norm, bias or gate vector that the file keeps in half precision is widened at load.
    let widened = expected.path() == TensorPath::DeviceF32 && tensor.is_small_half_vector();
    if !allowed.contains(&ty) && !widened {
        let names = allowed
            .iter()
            .map(|allowed| allowed.name())
            .collect::<Vec<_>>()
            .join(", ");
        return Err(reject(format!(
            "tensor {} has type {}, expected one of {}",
            expected.name,
            ty.name(),
            names
        )));
    }
    if tensor.dims() != expected.dims.as_slice() {
        return Err(reject(format!(
            "tensor {} has dims {:?}, expected {:?}",
            expected.name,
            tensor.dims(),
            expected.dims
        )));
    }
    let path = expected.path();
    if path == TensorPath::DeviceTiled {
        check_tiles(&expected.name, tensor.dims())?;
    }
    Ok(PlannedTensor {
        name: expected.name.clone(),
        path,
        source_bytes: expected.byte_len(ty)?,
        dense: expected.is_dense_matrix(),
    })
}

/// A rank-3 expert stack also needs its output count a multiple of `TILE_ROWS`, so every
/// expert slice starts on a tile row group. `dims` must be non-empty: `classify` calls this
/// only after the dims equal the inventory's, which never has none.
fn check_tiles(name: &str, dims: &[u64]) -> Result<(), EngError> {
    let cols = dims[0];
    let rows = dims[1..].iter().product::<u64>();
    let stack_ok = dims.len() != 3 || dims[1].is_multiple_of(TILE_ROWS);
    if rows.is_multiple_of(TILE_ROWS)
        && cols.is_multiple_of(TILE_COLS)
        && cols <= MAX_TILE_COLS
        && stack_ok
    {
        return Ok(());
    }
    Err(reject(format!(
        "tensor {name} has dims {dims:?} that the CUDA tiles cannot hold: rows must be a multiple of {TILE_ROWS}, the row length a multiple of {TILE_COLS} up to {MAX_TILE_COLS}, and the output count of a rank-3 stack a multiple of {TILE_ROWS}"
    )))
}
