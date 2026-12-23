//! CUDA adapter of the projection seam.
//!
//! [`CudaProjector`] loads Q4_K, Q6_K and Q8_0 tensors of a GGUF file into the vendored tile layout
//! and runs `linear` through the tiled matmul. With `LoadOptions::layout` set to `Native`, it
//! uploads the file's own blocks for the MMVQ kernels instead. Each load uses one layout, never
//! both, and the default stays `Tiled`, so no existing caller changes behaviour. F32 and F16
//! tensors load as raw device copies for later norms and tables, and `linear` rejects them. A
//! rank-3 tensor is a stack of experts and loads as one tiled weight of `out * experts` rows. For
//! that stack, `expert_linear` runs the matmul on the tiles of one expert in place, and `linear`
//! rejects the stack. Row gathers are not implemented, so `rows` returns `BadRequest`.
//!
//! A load checks every tensor and admits the whole device demand before the first upload. A tiled
//! load also scans the fp16 scale range of every Q6_K, Q8_0 and Q5_0 tensor first. A native load
//! scans nothing, because a native block keeps its exact scales. A load reads, repacks and uploads
//! a quantized tensor in chunks of whole 8-row groups. The scale scan reads chunks of the same
//! size. Thus host memory holds one chunk of source blocks plus one chunk of repacked tiles,
//! whatever the tensor size. Each chunk holds at most [`CHUNK_LIMIT`] (64 MiB). The cap of
//! `GgufWeights::open` (1 GiB) alone bounds the tensor size. A load stages an F32 or F16 tensor
//! whole under that same cap. Uploaded weights are freed in reverse load order, including after a
//! midway load failure.
//!
//! [`CudaProjector::load_model`] loads a whole [`GgufModel`]: every tensor of its plan goes
//! to the device, the tiled ones as tiles and the F32 ones as raw copies.
//!
//! On an integrated GPU (Jetson), device memory is system RAM. So a load evicts the model file
//! before admission and after the scale scan. It also drops each tensor's pages after upload even
//! without a caller-supplied file. It retries one tensor's upload at most twice after a device
//! out-of-memory. A discrete GPU keeps the caller's options and never retries. See
//! `kernels::cuda::load_policy` for the rules and the ownership argument.
//!
//! Every operation first reports a terminal backend failure as `Backend` `execute`, then checks its
//! input as `BadRequest`.

use std::{
    cell::Cell,
    collections::{HashMap, HashSet},
    fs::File,
    rc::Rc,
    time::{Duration, Instant},
};

use super::Projector;
use crate::family::mem::resource_ledger::{
    ResourceCategory, ResourceLedger, VmmAdmission, worker_set::WorkerBacking,
};
use crate::kernels::cuda::{LoadPolicy, evict_model, recover_files, retry_on_oom};
use crate::{
    EngError,
    family::gguf_model::GgufModel,
    kernels::cuda::{
        self, Admission, CHUNK_LIMIT, CudaContext, DeviceBuffer, Growth, MemoryInfo, NativeWeight,
        QuantTensor, TiledWeight, WorkspaceShape, plan,
    },
    weights::{
        GgufTensor, GgufType, GgufWeights, is_plain_float,
        query_gate::{GateFuse, fused_shape},
    },
};

/// Device memory that a load keeps free beside its weights, in bytes.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Reserve {
    pub(crate) kv_cache: u64,
    pub(crate) work: u64,
    pub(crate) headroom: u64,
}

/// The device layout of the quantized tensors of one load. The choices are the vendored tiles
/// (the default, which every merged reader reads) or the file's own native blocks. The MMVQ kernels
/// and the native embedding gather read the native blocks. Each load uses one layout, never both.
/// A load in one layout serves only readers of that layout. The default keeps every existing caller
/// and test on the tiled path.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) enum WeightLayout {
    #[default]
    Tiled,
    /// Read by the resident step through [`CudaWeights::layout`].
    Native,
}

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct LoadOptions<'a> {
    pub(crate) reserve: Reserve,
    /// The checkpoint file whose page cache the load drops for each uploaded range
    /// (`posix_fadvise(DONTNEED)`), or `None` to keep the page cache. The call stays only on a
    /// measured gain on the Xavier.
    pub(crate) drop_page_cache: Option<&'a File>,
    /// The device layout of the quantized tensors of this load. The default is `Tiled`. `Native`
    /// applies to resident-step loads only. The host `Projector` oracle reads tiles and refuses a
    /// native weight with a typed error.
    pub(crate) layout: WeightLayout,
}

/// One tensor's slice of a sliced load: the column range and row ranges (in values, GGUF order)
/// this device uploads. Ranges must land on the tensor type's native block boundaries.
/// `plan::plan_slice_rows` checks them. Several row ranges concatenate in order (a fused tensor's
/// logical row groups).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SliceSpec {
    pub(crate) cols: std::ops::Range<u64>,
    pub(crate) rows: Vec<std::ops::Range<u64>>,
}

/// Reads `buf.len()` source bytes of one tensor at byte `offset`, the shape
/// of `GgufWeights::read_range` a sliced upload reads through.
type RangeReader<'a> = dyn FnMut(u64, &mut [u8]) -> Result<(), EngError> + 'a;

/// Serves an assembled slice byte stream from its source segments. Given an offset into the
/// assembled stream, it fills the buffer by reading the corresponding file ranges. A sliced native
/// upload hands this reader to `upload_native`. The chunk offsets of `upload_native` address the
/// assembled (sliced) tensor exactly as they address a whole one today.
struct SliceReader<'s> {
    segments: &'s [(u64, u64)],
    /// Assembled-stream offset at which each segment starts.
    starts: Vec<u64>,
}

impl<'s> SliceReader<'s> {
    fn new(segments: &'s [(u64, u64)]) -> Self {
        let mut starts = Vec::with_capacity(segments.len());
        let mut at = 0u64;
        for &(_, len) in segments {
            starts.push(at);
            at += len;
        }
        Self { segments, starts }
    }

    fn fill(
        &self,
        at: u64,
        out: &mut [u8],
        read_range: &mut RangeReader<'_>,
    ) -> Result<(), EngError> {
        let mut done = 0usize;
        while done < out.len() {
            let pos = at + done as u64;
            let index = match self.starts.binary_search(&pos) {
                Ok(index) => index,
                Err(next) => next.checked_sub(1).ok_or_else(|| {
                    EngError::Checkpoint(
                        "cuda sliced upload: a read starts before the slice".into(),
                    )
                })?,
            };
            let (source, len) = self.segments[index];
            let within = pos - self.starts[index];
            if within >= len {
                return Err(EngError::Checkpoint(
                    "cuda sliced upload: a read runs past the slice".into(),
                ));
            }
            let take = usize::try_from(len - within)
                .map_err(|_| EngError::MemoryPlan("cuda sliced upload: size overflows".into()))?
                .min(out.len() - done);
            read_range(source + within, &mut out[done..done + take])?;
            done += take;
        }
        Ok(())
    }
}

/// One planned tensor of a load: its file record, its admitted device bytes, and for a sliced load
/// the slice it uploads under.
struct PlannedTensor<'w> {
    tensor: &'w GgufTensor,
    bytes: u64,
    slice: Option<plan::TensorSlice>,
    mapped: bool,
    /// A dense plain-float matrix the native load encodes to Q8_0 (`bytes` counts the encoded
    /// form).
    encode: bool,
}

/// One checkpoint tensor resident on the device.
pub(crate) enum CudaWeight {
    /// A Q4_K, Q6_K or Q8_0 matrix in the vendored tile layout. `experts` is
    /// the stack depth of a rank-3 tensor, whose rows are the `experts`
    /// consecutive matrices of `weight.n_rows() / experts` rows each.
    Tiled {
        name: String,
        weight: TiledWeight,
        experts: Option<usize>,
    },
    /// A quantized matrix in the file's native block layout: the MMVQ matvec kernels and the
    /// native embedding gather read it. The stack depth of a rank-3 tensor rides
    /// `weight.experts()`.
    Native { name: String, weight: NativeWeight },
    /// An F32 or F16 tensor copied as read.
    Raw {
        name: String,
        ty: GgufType,
        buffer: DeviceBuffer,
    },
}

impl CudaWeight {
    pub(crate) fn name(&self) -> &str {
        match self {
            Self::Tiled { name, .. } | Self::Native { name, .. } | Self::Raw { name, .. } => name,
        }
    }

    fn buffers(&self) -> Vec<&DeviceBuffer> {
        match self {
            Self::Tiled { weight, .. } => vec![weight.buffer()],
            Self::Native { weight, .. } => vec![weight.buffer()],
            Self::Raw { buffer, .. } => vec![buffer],
        }
    }

    /// Logical GPU-accessible byte length across device-resident and host-mapped backings.
    /// Use [`Self::physical_device_bytes`] and [`Self::host_mapped_bytes`] for physical memory
    /// accounting.
    pub(crate) fn device_bytes(&self) -> usize {
        match self {
            Self::Tiled { weight, .. } => weight.buffer().bytes(),
            Self::Native { weight, .. } => weight.buffer().bytes(),
            Self::Raw { buffer, .. } => buffer.bytes(),
        }
    }

    /// Physical bytes held in device memory (`0` for a host-mapped weight).
    pub(crate) fn physical_device_bytes(&self) -> usize {
        self.buffers()
            .into_iter()
            .map(DeviceBuffer::physical_device_bytes)
            .sum()
    }

    /// Physical bytes held in page-locked host memory mapped for device access.
    pub(crate) fn host_mapped_bytes(&self) -> usize {
        self.buffers()
            .into_iter()
            .map(DeviceBuffer::host_mapped_bytes)
            .sum()
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct LoadTimes {
    /// The pre-upload scale scan of the Q6_K and Q8_0 tensors.
    pub(crate) scan: Duration,
    /// The reads, repacks, uploads and page-cache drops of all tensors.
    pub(crate) upload: Duration,
}

/// The tensors of one load, freed in reverse load order.
pub(crate) struct CudaWeights {
    weights: Vec<CudaWeight>,
    index: HashMap<String, usize>,
    times: LoadTimes,
    funding: Vec<WorkerBacking>,
}

impl CudaWeights {
    /// Own weights a caller uploaded itself under names it chose (the names must be unique).
    /// Unlike [`Self::from_exl3`] this checks no layout: the caller mixes native blocks and
    /// raw tensors as its step reads them.
    pub(crate) fn from_weights(weights: Vec<CudaWeight>) -> Result<Self, EngError> {
        let names: Vec<_> = weights.iter().map(CudaWeight::name).collect();
        let index = load_index(&names)?;
        Ok(Self {
            weights,
            index,
            times: LoadTimes::default(),
            funding: Vec::new(),
        })
    }

    /// Own a native GGUF load after its source adapter checked the stored metadata.
    /// Raw auxiliaries may accompany native matrices, but a raw-only or mixed load is refused.
    pub(crate) fn from_native(weights: Vec<CudaWeight>) -> Result<Self, EngError> {
        let mut loaded = Self {
            weights,
            index: HashMap::new(),
            times: LoadTimes::default(),
            funding: Vec::new(),
        };
        let names: Vec<_> = loaded.weights.iter().map(CudaWeight::name).collect();
        loaded.index = load_index(&names)?;
        // This GGUF owner does not support the separate tiled-head override.
        let layout = load_layout(
            loaded
                .weights
                .iter()
                .map(|weight| (weight.name(), weight.kind())),
        )?;
        if layout != WeightLayout::Native {
            return Err(EngError::Checkpoint(
                "native load has no native matrices".into(),
            ));
        }
        Ok(loaded)
    }

    pub(crate) fn get(&self, name: &str) -> Option<&CudaWeight> {
        self.index.get(name).map(|&slot| &self.weights[slot])
    }

    pub(crate) fn index_of(&self, name: &str) -> Option<usize> {
        self.index.get(name).copied()
    }

    pub(crate) fn index_of_required(&self, family: &str, name: &str) -> Result<usize, EngError> {
        self.index_of(name)
            .ok_or_else(|| EngError::Checkpoint(format!("{family}: missing weight {name}")))
    }

    pub(crate) fn native_at(&self, index: usize) -> Option<&NativeWeight> {
        match self.weights.get(index) {
            Some(CudaWeight::Native { weight, .. }) => Some(weight),
            _ => None,
        }
    }

    pub(crate) fn raw_at(&self, index: usize) -> Option<&DeviceBuffer> {
        match self.weights.get(index) {
            Some(CudaWeight::Raw { buffer, .. }) => Some(buffer),
            _ => None,
        }
    }

    /// Applies an elementwise host transform to an uploaded raw F32 tensor and re-uploads it once
    /// at load time (zero extra runtime kernel runs).
    pub(crate) fn map_raw_f32(
        &mut self,
        ctx: &CudaContext,
        name: &str,
        mut f: impl FnMut(usize, f32) -> Result<f32, EngError>,
    ) -> Result<(), EngError> {
        let Some(&slot) = self.index.get(name) else {
            return Err(EngError::Checkpoint(format!(
                "missing raw F32 tensor {name}"
            )));
        };
        let CudaWeight::Raw { ty, buffer, .. } = &mut self.weights[slot] else {
            return Err(EngError::Checkpoint(format!(
                "tensor {name} is not a raw buffer"
            )));
        };
        if *ty != GgufType::F32 || !buffer.bytes().is_multiple_of(4) {
            return Err(EngError::Checkpoint(format!(
                "tensor {name} must be raw F32 to transform in place"
            )));
        }
        let mut bytes = vec![0u8; buffer.bytes()];
        ctx.download(buffer, &mut bytes)?;
        let (chunks, _) = bytes.as_chunks_mut::<4>();
        for (i, chunk) in chunks.iter_mut().enumerate() {
            let v = f(i, f32::from_le_bytes(*chunk))?;
            *chunk = v.to_le_bytes();
        }
        *buffer = ctx.upload(&bytes)?;
        Ok(())
    }

    /// Multiplies an uploaded raw F32 tensor by `scale` once on the host and re-uploads it. For
    /// example, this folds `logit_scale` into `output_norm.weight` with zero extra kernel runs.
    pub(crate) fn scale_raw_f32(
        &mut self,
        ctx: &CudaContext,
        name: &str,
        scale: f32,
    ) -> Result<(), EngError> {
        self.map_raw_f32(ctx, name, |_i, v| Ok(v * scale))
    }

    #[allow(
        dead_code,
        reason = "adopted by Slice 4B-2C gated/sparse/PLE CUDA LoopStep serving"
    )]
    fn validate_raw_entries(&self, raw: &[CudaWeight]) -> Result<u64, EngError> {
        let mut seen = HashSet::with_capacity(raw.len());
        let mut total_bytes = 0u64;
        for weight in raw {
            if !matches!(weight, CudaWeight::Raw { .. }) {
                return Err(EngError::BadRequest(format!(
                    "merge_raw expects CudaWeight::Raw for {}",
                    weight.name()
                )));
            }
            if weight.host_mapped_bytes() != 0 {
                return Err(EngError::BadRequest(format!(
                    "merge_raw refuses host-mapped CudaWeight::Raw for {}",
                    weight.name()
                )));
            }
            if self.index.contains_key(weight.name()) || !seen.insert(weight.name()) {
                return Err(EngError::Checkpoint(format!(
                    "duplicate weight {} in merge_raw",
                    weight.name()
                )));
            }
            total_bytes = total_bytes
                .checked_add(weight.physical_device_bytes() as u64)
                .ok_or_else(|| {
                    EngError::MemoryPlan("merge_raw device byte total overflows".into())
                })?;
        }
        Ok(total_bytes)
    }

    #[allow(
        dead_code,
        reason = "adopted by Slice 4B-2C gated/sparse/PLE CUDA LoopStep serving"
    )]
    fn push_raw_entries(&mut self, raw: Vec<CudaWeight>) {
        self.weights.reserve(raw.len());
        self.index.reserve(raw.len());
        for weight in raw {
            let slot = self.weights.len();
            self.index.insert(weight.name().to_owned(), slot);
            self.weights.push(weight);
        }
    }

    /// Appends explicitly staged [`CudaWeight::Raw`] override tensors, refusing non-raw entries
    /// or duplicate tensor names without mutating existing weights on error.
    #[allow(
        dead_code,
        reason = "adopted by Slice 4B-2C gated/sparse/PLE CUDA LoopStep serving"
    )]
    pub(crate) fn merge_raw(&mut self, raw: Vec<CudaWeight>) -> Result<(), EngError> {
        if !self.funding.is_empty() {
            return Err(EngError::BadRequest(
                "merge_raw refuses funded CudaWeights without explicit ResourceLedger charge"
                    .into(),
            ));
        }
        self.validate_raw_entries(&raw)?;
        self.push_raw_entries(raw);
        Ok(())
    }

    /// Appends explicitly staged [`CudaWeight::Raw`] override tensors while charging
    /// `ledger` under `category` via a committed [`WorkerBacking`]. Validation finishes
    /// before reserving or mutating `self`.
    #[allow(
        dead_code,
        reason = "adopted by Slice 4B-2C gated/sparse/PLE CUDA LoopStep serving"
    )]
    pub(crate) fn merge_raw_funded(
        &mut self,
        raw: Vec<CudaWeight>,
        ledger: &std::sync::Arc<ResourceLedger>,
        category: ResourceCategory,
    ) -> Result<(), EngError> {
        let total_bytes = self.validate_raw_entries(&raw)?;
        if total_bytes != 0 {
            let mut backing = WorkerBacking::device(ledger, category, total_bytes)?;
            backing.commit(total_bytes)?;
            self.funding.push(backing);
        }
        self.push_raw_entries(raw);
        Ok(())
    }

    pub(crate) fn len(&self) -> usize {
        self.weights.len()
    }

    /// Logical GPU-accessible bytes across all loaded weights (device-resident plus host-mapped).
    /// For physical VRAM vs host RAM accounting, call [`Self::physical_device_bytes`],
    /// [`Self::host_mapped_bytes`], or [`Self::physical_metrics`].
    pub(crate) fn device_bytes(&self) -> usize {
        self.weights.iter().map(CudaWeight::device_bytes).sum()
    }

    /// Physical bytes allocated in device memory across all loaded weights.
    pub(crate) fn physical_device_bytes(&self) -> usize {
        self.weights
            .iter()
            .map(CudaWeight::physical_device_bytes)
            .sum()
    }

    /// Physical bytes allocated in host-mapped pinned RAM across all loaded weights.
    pub(crate) fn host_mapped_bytes(&self) -> usize {
        self.weights.iter().map(CudaWeight::host_mapped_bytes).sum()
    }

    /// Physical backing metrics distinguishing logical accessibility from physical domain usage.
    pub(crate) fn physical_metrics(
        &self,
        label: &'static str,
        integrated: bool,
    ) -> Result<crate::family::step::expert_placement::PhysicalPlacementMetrics, EngError> {
        crate::family::step::expert_placement::PhysicalPlacementMetrics::for_loaded_weights(
            label,
            self.physical_device_bytes() as u64,
            self.host_mapped_bytes() as u64,
            integrated,
        )
    }

    /// Every device buffer of the load, in load order: the leaked pin slice of a resident
    /// step reads them, beside the arena slot.
    pub(crate) fn device_buffers(&self) -> impl Iterator<Item = &DeviceBuffer> {
        self.weights.iter().flat_map(CudaWeight::buffers)
    }

    /// Preserve the mapping's snapshot provenance. Fixed dense funding also binds
    /// the stepper when the state falls back to conventional storage.
    pub(crate) fn step_admission(&self, mapped: Option<&VmmAdmission>) -> Option<VmmAdmission> {
        mapped
            .cloned()
            .or_else(|| self.funding.first()?.step_admission())
    }

    pub(crate) fn times(&self) -> LoadTimes {
        self.times
    }

    /// The one device layout of this load's quantized tensors. The resident step derives its mode
    /// from it, and a mixed load is a typed refusal naming the tensor.
    pub(crate) fn layout(&self) -> Result<WeightLayout, EngError> {
        // The tiled-head hybrid's overridden names do not make the load mixed: they are exempt
        // from the one-layout rule exactly like the fused in-projection's hidden siblings.
        let overrides = tiled_head_overrides();
        load_layout(
            self.weights
                .iter()
                .map(|weight| (weight.name(), weight.kind()))
                .filter(|(name, _)| !overrides.iter().any(|o| o == name)),
        )
    }
}

impl Drop for CudaWeights {
    fn drop(&mut self) {
        while self.weights.pop().is_some() {}
    }
}

/// Borrowed or shared-owned CUDA weights backing an executor.
#[derive(Clone)]
pub(crate) enum WeightsBacking<'a> {
    Borrowed(&'a CudaWeights),
    Owned(Rc<CudaWeights>),
}

impl std::ops::Deref for WeightsBacking<'_> {
    type Target = CudaWeights;

    fn deref(&self) -> &Self::Target {
        match self {
            Self::Borrowed(weights) => weights,
            Self::Owned(weights) => weights,
        }
    }
}

impl<'a> From<&'a CudaWeights> for WeightsBacking<'a> {
    fn from(weights: &'a CudaWeights) -> Self {
        Self::Borrowed(weights)
    }
}

impl From<Rc<CudaWeights>> for WeightsBacking<'static> {
    fn from(weights: Rc<CudaWeights>) -> Self {
        Self::Owned(weights)
    }
}

/// The layout kind of one checkpoint tensor as a layout input. The choices are the vendored tiles,
/// the file's own native blocks, or a raw F32/F16 copy (which no layout rule reads).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TensorKind {
    Tiled,
    Native,
    Raw,
}

impl CudaWeight {
    pub(crate) fn kind(&self) -> TensorKind {
        match self {
            Self::Tiled { .. } => TensorKind::Tiled,
            Self::Native { .. } => TensorKind::Native,
            Self::Raw { .. } => TensorKind::Raw,
        }
    }
}

/// The one device layout of a load's quantized tensors. Every quantized tensor of a load is `Tiled`
/// or every one is `Native` — one layout per load, never both. A mix is a `Checkpoint` naming the
/// tensor that broke it. A load of raw tensors only has no quantized reader and answers `Tiled`.
/// Pure: no context, no device.
pub(crate) fn load_layout<'a>(
    tensors: impl Iterator<Item = (&'a str, TensorKind)>,
) -> Result<WeightLayout, EngError> {
    let mut layout: Option<WeightLayout> = None;
    for (name, kind) in tensors {
        let this = match kind {
            TensorKind::Tiled => WeightLayout::Tiled,
            TensorKind::Native => WeightLayout::Native,
            TensorKind::Raw => continue,
        };
        let earlier = layout.replace(this);
        if earlier.is_some_and(|earlier| earlier != this) {
            return Err(EngError::Checkpoint(format!(
                "tensor {name} is loaded in the {this:?} layout beside {earlier:?} tensors: \
                 one load serves one layout"
            )));
        }
    }
    Ok(layout.unwrap_or(WeightLayout::Tiled))
}

pub(crate) struct LoadedModel {
    pub(crate) device: CudaWeights,
    /// The load layout of the quantized tensors, so the resident step can assert it: one layout per
    /// load, never both. Staged: no production reader yet. The resident step asserts it.
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "the resident step asserts the layout of its weights"
        )
    )]
    pub(crate) layout: WeightLayout,
}

struct LoadPlan<'a> {
    tensors: Vec<PlannedTensor<'a>>,
    policy: LoadPolicy,
    drop_file: Option<&'a File>,
    /// The load layout - the `tiled_overrides` names of a native load upload as tiles beside
    /// it and do not change this field.
    layout: WeightLayout,
    /// The names this load uploads in the `Tiled` layout beside the `Native` load
    /// (`INFERENCE_CUDA_TILED_HEAD`). This list is empty with the hybrid off.
    tiled_overrides: Vec<String>,
    /// The fused GDN input-projection groups of this load,
    /// as `(qkv position, [sibling positions in column order])`. This list is empty with the fusion
    /// flag unset. The sibling positions still hold their admission bytes but never upload.
    fused: Vec<(usize, [usize; 3])>,
    /// The query/gate pairs this load merges per head, as `(query position, gate position,
    /// head_dim)`. The gate positions hold their admission bytes but never upload.
    gated: Vec<(usize, usize, usize)>,
    host_backing_class: &'static str,
    host_backing_fallback: Option<&'static str>,
}

/// Tokens of the largest call the default workspace holds without growing: the
/// smallest row-major call (one more than the 16 tokens of the fragment-order
/// buffer).
const SERVED_TOKENS: usize = 17;
/// Longest input row of the surveyed Qwen3.6-35B-A3B Q8_0 shapes.
const SERVED_K: usize = 5120;
/// Output rows of `output.weight` of Qwen3.6-35B-A3B.
const SERVED_ROWS: usize = 248_320;

/// The workspace sizes of this model, from P6-workbuf: the larger of a one-token
/// and a `SERVED_TOKENS`-token call at the widest shape. The kernel wrappers take
/// an [`Admission`] and know no model.
pub(crate) fn served_admission() -> Admission {
    let widest = |tokens| WorkspaceShape {
        n_rows: SERVED_ROWS,
        k: SERVED_K,
        tokens,
    };
    Admission {
        shapes: vec![widest(1), widest(SERVED_TOKENS)],
        growth: Growth::Unbounded,
    }
}

pub(crate) struct CudaProjector {
    context: std::rc::Rc<CudaContext>,
    /// Tile bytes per upload chunk, and the size of a scan chunk.
    chunk_limit: usize,
    /// Whether the device shares memory with the host (a Jetson). It selects the [`LoadPolicy`] of
    /// every load.
    integrated: bool,
    oom_retries: Cell<u32>,
}

/// Parallel `pread` worker count for large weight chunks (`FIFI_LOAD_READ_THREADS`, clamped
/// `1..=8`, default `4`). `1` forces single-threaded `read_range`.
pub(crate) fn load_read_threads() -> usize {
    GgufWeights::env_read_threads_override().unwrap_or(GgufWeights::DEFAULT_READ_THREADS)
}

/// What the weight load path reads from its owner: the allocating context, the upload chunk limit,
/// and the load policy flag. It also reads the out-of-memory retry budget and the parallel read
/// thread count. [`CudaProjector`] supplies its own. A [`BorrowedLoader`] runs the same functions
/// over a caller's context.
pub(crate) struct LoadKnobs<'a> {
    context: &'a CudaContext,
    chunk_limit: usize,
    integrated: bool,
    oom_retries: &'a Cell<u32>,
    read_threads: usize,
    /// The shared step owns all destinations in this immutable, non-routed load.
    step_dense: bool,
}

/// One sliced load over a borrowed context: the per-card loads of the two-device start. They run on
/// the session's own card contexts and take no projector adapter lease of their own (the process
/// admits two).
pub(crate) struct BorrowedLoader<'a> {
    context: &'a CudaContext,
    chunk_limit: usize,
    integrated: bool,
    oom_retries: Cell<u32>,
}

/// One destination's whole and sliced tensor manifest, with its planned spill.
#[derive(Debug, Default)]
pub(crate) struct CardUploadPlan {
    pub(crate) names: Vec<String>,
    pub(crate) slices: Vec<(String, SliceSpec)>,
    pub(crate) host_expert_bytes: u64,
}

impl CardUploadPlan {
    pub(crate) fn refs(&self) -> (Vec<&str>, Vec<(&str, SliceSpec)>) {
        (
            self.names.iter().map(String::as_str).collect(),
            self.slices
                .iter()
                .map(|(name, spec)| (name.as_str(), spec.clone()))
                .collect(),
        )
    }

    pub(crate) fn load_on(
        &self,
        loader: &BorrowedLoader<'_>,
        weights: &GgufWeights,
        options: LoadOptions<'_>,
    ) -> Result<CudaWeights, EngError> {
        let (names, slices) = self.refs();
        loader.load_sliced(weights, &names, options, &slices, self.host_expert_bytes)
    }
}

fn card_upload_ledgers(
    contexts: &[CudaContext],
) -> Result<Vec<std::sync::Arc<ResourceLedger>>, EngError> {
    let mut ledgers = Vec::new();
    for (i, ctx) in contexts.iter().enumerate() {
        if let Some((ledger, _)) = ResourceLedger::cuda_staging_member(ctx, i, contexts.len())? {
            ledgers.push(ledger);
        }
    }
    if ledgers.is_empty() {
        if contexts.len() > 1 && crate::family::mem::HostLedger::worker_grant_raw()?.is_some() {
            return Err(EngError::MemoryPlan(
                "scalar worker cannot fund multiple weight destinations".into(),
            ));
        }
    } else if ledgers.len() != contexts.len() {
        return Err(EngError::MemoryPlan(
            "incomplete CUDA worker weight set".into(),
        ));
    }
    Ok(ledgers)
}

/// Set workers reserve all destinations before the first upload. No partially uploaded group
/// escapes on a later transfer or publication failure.
pub(crate) fn load_card_group(
    contexts: &[CudaContext],
    weights: &GgufWeights,
    options: LoadOptions<'_>,
    cards: &[CardUploadPlan],
) -> Result<Vec<CudaWeights>, EngError> {
    if contexts.is_empty() || contexts.len() != cards.len() {
        return Err(EngError::BadRequest("incomplete CUDA weight plans".into()));
    }
    let ledgers = card_upload_ledgers(contexts)?;
    if ledgers.is_empty() {
        return contexts
            .iter()
            .zip(cards)
            .map(|(ctx, card)| card.load_on(&BorrowedLoader::new(ctx)?, weights, options))
            .collect();
    }
    let loaders = contexts
        .iter()
        .map(BorrowedLoader::new)
        .collect::<Result<Vec<_>, _>>()?;
    let knobs = loaders
        .iter()
        .map(BorrowedLoader::knobs)
        .collect::<Vec<_>>();
    let pending = cards
        .iter()
        .zip(&knobs)
        .zip(&ledgers)
        .map(|((card, knobs), ledger)| {
            let (names, slices) = card.refs();
            let (plan, _) = prepare_load(
                knobs,
                weights,
                &names,
                &[],
                &[],
                options,
                &slices,
                card.host_expert_bytes,
                true,
            )?;
            reserve_worker_load(knobs, plan, ledger)
        })
        .collect::<Result<Vec<_>, _>>()?;
    transfer_workers(weights, pending, &ledgers[0])
}

impl<'a> BorrowedLoader<'a> {
    pub(crate) fn new(context: &'a CudaContext) -> Result<Self, EngError> {
        let integrated = cuda::device_is_integrated_on(context.device())?;
        Ok(Self {
            context,
            chunk_limit: CHUNK_LIMIT,
            integrated,
            oom_retries: Cell::new(0),
        })
    }

    fn knobs(&self) -> LoadKnobs<'_> {
        LoadKnobs {
            context: self.context,
            chunk_limit: self.chunk_limit,
            integrated: self.integrated,
            oom_retries: &self.oom_retries,
            read_threads: load_read_threads(),
            step_dense: false,
        }
    }

    /// The sliced load of [`CudaProjector::load_sliced`], on the caller's
    /// context.
    pub(crate) fn load_sliced(
        &self,
        weights: &GgufWeights,
        names: &[&str],
        options: LoadOptions<'_>,
        slices: &[(&str, SliceSpec)],
        host_expert_bytes: u64,
    ) -> Result<CudaWeights, EngError> {
        load_inner(
            &self.knobs(),
            weights,
            names,
            &[],
            &[],
            options,
            slices,
            host_expert_bytes,
            None,
        )
    }

    /// Like [`Self::load_sliced`], with explicit `dense` tensor names. The load encodes their
    /// plain-float (`F32`/`F16`/`BF16`) 2D matrices to `Q8_0` blocks under `WeightLayout::Native`,
    /// matching [`GgufWeights::mark_dense`]. Native quantized tensors in `dense` stay untouched.
    /// `fuses` merge query/gate pairs per head. In a sliced load, each such pair
    /// must cover the same contiguous, full-width run of complete heads.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn load_sliced_dense(
        &self,
        weights: &GgufWeights,
        names: &[&str],
        dense: &[&str],
        fuses: &[GateFuse],
        options: LoadOptions<'_>,
        slices: &[(&str, SliceSpec)],
        host_expert_bytes: u64,
    ) -> Result<CudaWeights, EngError> {
        load_inner(
            &self.knobs(),
            weights,
            names,
            dense,
            fuses,
            options,
            slices,
            host_expert_bytes,
            None,
        )
    }

    /// Load an immutable shared-step trunk. Worker sets keep their group admission.
    pub(crate) fn load_step_dense(
        ctx: &'a CudaContext,
        weights: &GgufWeights,
        names: &[String],
        dense: &[String],
        fuses: &[GateFuse],
    ) -> Result<CudaWeights, EngError> {
        let loader = Self::new(ctx)?;
        let mut knobs = loader.knobs();
        if crate::kernels::vmm_core::VmmSwitchConfig::from_env()?.enabled {
            if names.iter().any(|name| {
                crate::family::step::expert_placement::is_routed_expert_stack_name(name)
            }) {
                crate::family::hardware_capability::record_refusal(
                    "cuda.step_dense_admission",
                    "mixed_routed_load",
                );
            } else {
                knobs.step_dense = true;
            }
        }
        let names: Vec<_> = names.iter().map(String::as_str).collect();
        let dense: Vec<_> = dense.iter().map(String::as_str).collect();
        let opts = LoadOptions {
            layout: WeightLayout::Native,
            ..Default::default()
        };
        load_inner(&knobs, weights, &names, &dense, fuses, opts, &[], 0, None)
    }

    pub(crate) fn load_native_dense(
        ctx: &'a std::rc::Rc<CudaContext>,
        weights: &GgufWeights,
        names: &[String],
        dense: &[String],
        fuses: &[GateFuse],
    ) -> Result<CudaWeights, EngError> {
        Self::load_native_dense_with_host_experts(ctx, weights, names, dense, fuses, 0)
    }

    pub(crate) fn load_native_dense_with_host_experts(
        ctx: &'a std::rc::Rc<CudaContext>,
        weights: &GgufWeights,
        names: &[String],
        dense: &[String],
        fuses: &[GateFuse],
        host_expert_bytes: u64,
    ) -> Result<CudaWeights, EngError> {
        let refs: Vec<&str> = names.iter().map(String::as_str).collect();
        let drefs: Vec<&str> = dense.iter().map(String::as_str).collect();
        let opts = LoadOptions {
            layout: WeightLayout::Native,
            ..LoadOptions::default()
        };
        Self::new(ctx)?.load_sliced_dense(
            weights,
            &refs,
            &drefs,
            fuses,
            opts,
            &[],
            host_expert_bytes,
        )
    }

    /// Like [`Self::load_native_dense_with_host_experts`], for a GGUF with attention query and key
    /// rows in interleaved-RoPE rowwise order (`muse-glimmer`'s GGUF). The upload reorders each
    /// head's query and key rows to the model's half-split order. This matches the shared
    /// half-split rotary attention and the unpermuted output gate, value and output projections.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn load_native_dense_with_host_experts_uninterleave_qk(
        ctx: &'a std::rc::Rc<CudaContext>,
        weights: &GgufWeights,
        names: &[String],
        dense: &[String],
        fuses: &[GateFuse],
        host_expert_bytes: u64,
        head_dim: usize,
    ) -> Result<CudaWeights, EngError> {
        let refs: Vec<&str> = names.iter().map(String::as_str).collect();
        let drefs: Vec<&str> = dense.iter().map(String::as_str).collect();
        let opts = LoadOptions {
            layout: WeightLayout::Native,
            ..LoadOptions::default()
        };
        load_inner(
            &Self::new(ctx)?.knobs(),
            weights,
            &refs,
            &drefs,
            fuses,
            opts,
            &[],
            host_expert_bytes,
            Some(head_dim),
        )
    }
}

impl CudaProjector {
    /// Takes one of the two process adapter leases.
    pub(crate) fn new() -> Result<Self, EngError> {
        Ok(Self {
            context: std::rc::Rc::new(CudaContext::with_admission(&served_admission())?),
            chunk_limit: CHUNK_LIMIT,
            integrated: cuda::device_is_integrated()?,
            oom_retries: Cell::new(0),
        })
    }

    /// Like [`Self::new`], on CUDA device `device`: one projector per device
    /// of a multi-device load, each admitting against its own device's free
    /// memory. The integrated-GPU load policy is a one-device (Jetson)
    /// concern and is read for device 0 as today.
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "staged for the two-device start, which builds one projector per device"
        )
    )]
    pub(crate) fn on_device(device: usize) -> Result<Self, EngError> {
        Ok(Self {
            context: std::rc::Rc::new(CudaContext::with_admission_on(device, &served_admission())?),
            chunk_limit: CHUNK_LIMIT,
            integrated: cuda::device_is_integrated()?,
            oom_retries: Cell::new(0),
        })
    }

    /// Shrinks the upload and scan chunks so a small test tensor spans several.
    #[cfg(test)]
    pub(crate) fn with_chunk_limit(self, chunk_limit: usize) -> Self {
        Self {
            chunk_limit,
            ..self
        }
    }

    /// Forces the integrated or discrete load policy, so the policy logic runs
    /// on either kind of device.
    #[cfg(test)]
    pub(crate) fn with_integrated(self, integrated: bool) -> Self {
        Self { integrated, ..self }
    }

    #[cfg(test)]
    pub(crate) fn integrated(&self) -> bool {
        self.integrated
    }

    pub(crate) fn oom_retries(&self) -> u32 {
        self.oom_retries.get()
    }

    pub(crate) fn memory_info(&self) -> Result<MemoryInfo, EngError> {
        self.context.memory_info()
    }

    /// The device facts the tuner line prints: multiprocessors, compute capability and PCIe link.
    /// A refused query degrades to zeros without latching the backend.
    pub(crate) fn device_facts(&self) -> (u32, (u32, u32), (u32, u32)) {
        use crate::capability::tuning::HardwareFacts;
        self.context
            .device_attributes()
            .map_or((0, (0, 0), (0, 0)), |attributes| {
                (
                    attributes.sm_count,
                    attributes.compute_capability,
                    HardwareFacts::pcie_link_of(
                        &attributes.bus_id,
                        std::path::Path::new("/sys/bus/pci/devices"),
                    ),
                )
            })
    }

    /// The card's `(free, total)` bytes.
    pub(crate) fn card_bytes(&self) -> Result<(u64, u64), EngError> {
        let card = self.context.memory_info()?;
        Ok((
            u64::try_from(card.free).unwrap_or(u64::MAX),
            u64::try_from(card.total).unwrap_or(u64::MAX),
        ))
    }

    /// The CUDA context that this projector's weights live on. The resident step is built from
    /// it and a `&CudaWeights`, so both share one adapter lease.
    pub(crate) fn context(&self) -> &CudaContext {
        &self.context
    }

    /// The context as a shared handle, for an owner that keeps it alive beside a step.
    pub(crate) fn shared_context(&self) -> std::rc::Rc<CudaContext> {
        std::rc::Rc::clone(&self.context)
    }

    #[cfg(test)]
    pub(crate) fn live_bytes(&self) -> usize {
        self.context.live_bytes()
    }

    /// Uploads the tensors `names` of `weights`.
    ///
    /// The load checks every tensor and admits the whole demand against free device memory
    /// before the first upload. A missing tensor, a repeated name, or an unsupported type or shape
    /// fails without any upload. On the tiled layout only, a Q6_K, Q8_0 or Q5_0 scale outside the
    /// fp16 range also fails without any upload. A demand above free memory (`MemoryPlan`) fails in
    /// the same way. The scale error names the tensor and the block index from the start of the
    /// tensor, wherever its chunk lies.
    ///
    /// On an integrated GPU, the load also evicts the model file before admission. It forces the
    /// per-tensor page-cache drop and retries a tensor's upload after a device out-of-memory.
    /// See `load_policy`.
    fn knobs(&self) -> LoadKnobs<'_> {
        LoadKnobs {
            context: &self.context,
            chunk_limit: self.chunk_limit,
            integrated: self.integrated,
            oom_retries: &self.oom_retries,
            read_threads: load_read_threads(),
            step_dense: false,
        }
    }

    /// Admission of one load request against this projector's device.
    pub(crate) fn admit(&self, tensors: u64, reserve: Reserve) -> Result<(), EngError> {
        admit(&self.knobs(), tensors, reserve)
    }

    /// The transfer of one planned load, for the load-policy tests.
    #[cfg(test)]
    fn transfer(&self, weights: &GgufWeights, plan: LoadPlan<'_>) -> Result<CudaWeights, EngError> {
        transfer(&self.knobs(), weights, plan, false, None)
    }

    pub(crate) fn load(
        &self,
        weights: &GgufWeights,
        names: &[&str],
        options: LoadOptions<'_>,
    ) -> Result<CudaWeights, EngError> {
        load_inner(
            &self.knobs(),
            weights,
            names,
            &[],
            &[],
            options,
            &[],
            0,
            None,
        )
    }

    /// Like [`Self::load_sliced`], with explicit `dense` tensor names for plain-float `Q8_0`
    /// promotion.
    #[cfg(test)]
    pub(crate) fn load_sliced_dense(
        &self,
        weights: &GgufWeights,
        names: &[&str],
        dense: &[&str],
        fuses: &[GateFuse],
        options: LoadOptions<'_>,
        slices: &[(&str, SliceSpec)],
    ) -> Result<CudaWeights, EngError> {
        load_inner(
            &self.knobs(),
            weights,
            names,
            dense,
            fuses,
            options,
            slices,
            0,
            None,
        )
    }

    /// Like [`Self::load`], uploading only the named tensors' slices. Each tensor of `slices` lands
    /// under its own name with the sliced shape (its `NativeWeight` rows and `k` are the slice's).
    /// Every other named tensor loads whole. Admission counts slice bytes, so per-device demand is
    /// this device's share alone. Sliced loads are Native-layout only and never fuse the GDN input
    /// projections. They refuse a slice for a tensor the load did not name or a name sliced twice.
    /// An empty `slices` is exactly [`Self::load`].
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "staged for the two-device start, which loads one slice set per device"
        )
    )]
    pub(crate) fn load_sliced(
        &self,
        weights: &GgufWeights,
        names: &[&str],
        options: LoadOptions<'_>,
        slices: &[(&str, SliceSpec)],
    ) -> Result<CudaWeights, EngError> {
        load_inner(
            &self.knobs(),
            weights,
            names,
            &[],
            &[],
            options,
            slices,
            0,
            None,
        )
    }

    /// Loads every tensor of `model` onto the device: the tiled tensors as
    /// tiles, the F32 tensors as raw copies.
    ///
    /// This is one [`Self::load`] of the plan's names in inventory order. Thus the caller's
    /// `options` carry the reserve and the file whose page cache the load drops. Admission counts
    /// the F32 bytes with the tiles, and a failure after any upload frees the uploaded weights.
    pub(crate) fn load_model(
        &self,
        model: &GgufModel,
        options: LoadOptions<'_>,
    ) -> Result<LoadedModel, EngError> {
        let names = model.plan().device_names();
        let layout = options.layout;
        let device = self.load(&model.weights, &names, options)?;
        Ok(LoadedModel { device, layout })
    }

    /// Uploads the fused GDN input projection as ONE native matrix of `n_rows = sum` under the
    /// `qkv` name. That matrix holds the `qkv` tensor's bytes followed by its three siblings'. The
    /// function refuses a group whose four parts do not share the quant type and input width.
    /// Callers invoke it only on the Native layout for a full four-name group
    /// (`gdn_inproj_groups`). The device holds the exact bytes of the four separate uploads (VRAM
    /// delta zero). Every output row keeps its dot, so the fused run is bitwise per segment
    /// (pinned by an A/B run).
    fn upload_fused_inproj(
        &self,
        weights: &GgufWeights,
        qkv: &GgufTensor,
        sibs: [&GgufTensor; 3],
        layout: WeightLayout,
    ) -> Result<CudaWeight, EngError> {
        if layout != WeightLayout::Native {
            return Err(EngError::Checkpoint(format!(
                "tensor {}: the GDN input-projection fusion is native-only",
                qkv.name()
            )));
        }
        let parts = [qkv, sibs[0], sibs[1], sibs[2]];
        let (rows, k) = fused_inproj_shape(qkv, [sibs[0], sibs[1], sibs[2]])?;
        let sources: Vec<(&str, u64)> = parts
            .iter()
            .map(|part| (part.name(), part.byte_len()))
            .collect();
        let total: u64 = sources.iter().map(|&(_, len)| len).sum();
        let quant = QuantTensor {
            name: qkv.name(),
            ty: qkv.ggml_type(),
            n_rows: rows,
            k,
            source_len: usize::try_from(total).map_err(|_| {
                EngError::MemoryPlan(format!(
                    "tensor {}: the fused input projection does not fit",
                    qkv.name()
                ))
            })?,
        };
        let weight = self
            .context
            .upload_native(quant, self.chunk_limit, &mut |at, buf| {
                // One chunk can span several sources: walk to the source holding `at`, read
                // its tail, then every later source from its start (offset 0).
                let at64 = at as u64;
                let mut filled = 0;
                let mut base = 0u64;
                let mut started = false;
                for &(name, len) in &sources {
                    let offset = if started {
                        0
                    } else {
                        if at64 >= base + len {
                            base += len;
                            continue;
                        }
                        at64 - base
                    };
                    // take is bounded by the REMAINING destination, not buf.len(): a chunk
                    // that crosses into a later source must not overrun the slice (F2).
                    let take = (buf.len() - filled).min((len - offset) as usize);
                    weights.read_range(name, offset, &mut buf[filled..filled + take])?;
                    filled += take;
                    if filled == buf.len() {
                        return Ok(());
                    }
                    started = true;
                    base += len;
                }
                Err(EngError::BadRequest(format!(
                    "tensor {}: the fused input-projection read ran past its sources",
                    qkv.name()
                )))
            })?;
        Ok(CudaWeight::Native {
            name: qkv.name().to_owned(),
            weight,
        })
    }

    fn upload(
        &self,
        weights: &GgufWeights,
        tensor: &GgufTensor,
        layout: WeightLayout,
    ) -> Result<CudaWeight, EngError> {
        let name = tensor.name();
        match (tensor.ggml_type(), layout) {
            (ty, layout) if ty.has_native_kernel() => {
                self.upload_quant(weights, tensor, name, ty, layout)
            }
            (GgufType::F16 | GgufType::Bf16, _) if tensor.is_small_half_vector() => {
                let (ty, bytes) = weights.read_tensor(name)?;
                Ok(CudaWeight::Raw {
                    name: name.to_owned(),
                    ty: GgufType::F32,
                    buffer: self
                        .context
                        .upload(&crate::weights::widen_to_f32_bytes(ty, &bytes)?)?,
                })
            }
            (ty @ (GgufType::F32 | GgufType::F16), _) => {
                let (_, bytes) = weights.read_tensor(name)?;
                Ok(CudaWeight::Raw {
                    name: name.to_owned(),
                    ty,
                    buffer: self.context.upload(&bytes)?,
                })
            }
            (ty @ GgufType::Bf16, _) if weights.is_raw_bf16(name) => {
                let (_, bytes) = weights.read_tensor(name)?;
                Ok(CudaWeight::Raw {
                    name: name.to_owned(),
                    ty,
                    buffer: self.context.upload(&bytes)?,
                })
            }
            (other, WeightLayout::Native) => Err(EngError::Checkpoint(format!(
                "tensor {name} has type {other:?}, which the CUDA native weights do not take"
            ))),
            (other, _) => Err(EngError::Checkpoint(format!(
                "tensor {name} has type {other:?}, which the CUDA backend does not load"
            ))),
        }
    }

    /// Uploads one quantized tensor in `layout`. It sends repacked tiles through `upload_tiled`
    /// (whose dequantisation the fp16 scale scans guard), or the file's own blocks through
    /// `upload_native` (no repack, no scan). For a rank-3 tensor, the stack depth rides the weight.
    fn upload_quant(
        &self,
        weights: &GgufWeights,
        tensor: &GgufTensor,
        name: &str,
        ty: GgufType,
        layout: WeightLayout,
    ) -> Result<CudaWeight, EngError> {
        let (n_rows, k) = matrix_shape(tensor)?;
        let experts = stack_depth(tensor)?;
        let source_len = usize::try_from(tensor.byte_len()).map_err(|_| {
            EngError::MemoryPlan(format!("cuda allocate: tensor {name} does not fit"))
        })?;
        let quant = QuantTensor {
            name,
            ty,
            n_rows,
            k,
            source_len,
        };
        match layout {
            WeightLayout::Tiled => {
                let weight =
                    self.context
                        .upload_tiled(quant, self.chunk_limit, &mut |at, buf| {
                            weights.read_range(name, at as u64, buf)
                        })?;
                Ok(CudaWeight::Tiled {
                    name: name.to_owned(),
                    weight,
                    experts,
                })
            }
            WeightLayout::Native => {
                // The file's own blocks, no repack and no scale scan.
                let weight = self
                    .context
                    .upload_native(quant, self.chunk_limit, &mut |at, buf| {
                        weights.read_range(name, at as u64, buf)
                    })?
                    .with_experts(experts);
                Ok(CudaWeight::Native {
                    name: name.to_owned(),
                    weight,
                })
            }
        }
    }
}

impl CudaProjector {
    /// Projects a raw F32 matrix already uploaded through this projector. The shared
    /// `Projector::linear` contract keeps rejecting raw tensors. This entry exists for a family
    /// that stores small routing matrices as F32 and executes them with the same CUDA context.
    pub(crate) fn linear_f32_raw(
        &mut self,
        weight: &CudaWeight,
        x: &[f32],
    ) -> Result<Vec<f32>, EngError> {
        self.context.ensure_usable()?;
        let CudaWeight::Raw {
            name,
            ty: GgufType::F32,
            buffer,
        } = weight
        else {
            return Err(EngError::Checkpoint(format!(
                "tensor {} is not a raw F32 matrix",
                weight.name()
            )));
        };
        if x.is_empty() {
            return Err(EngError::BadRequest(format!(
                "cuda linear input for tensor {name} is empty"
            )));
        }
        let row_bytes = x
            .len()
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or_else(|| EngError::MemoryPlan(format!("tensor {name} input overflows")))?;
        if !buffer.bytes().is_multiple_of(row_bytes) {
            return Err(EngError::Checkpoint(format!(
                "tensor {name} has {} raw F32 bytes, not a whole number of {}-value rows",
                buffer.bytes(),
                x.len()
            )));
        }
        let rows = buffer.bytes() / row_bytes;
        if rows == 0 {
            return Err(EngError::Checkpoint(format!(
                "tensor {name} has no raw F32 rows"
            )));
        }
        self.context.linear_f32(buffer, [rows, x.len()], x)
    }
}

impl Projector for CudaProjector {
    type Weight = CudaWeight;

    fn linear(&mut self, weight: &CudaWeight, x: &[f32]) -> Result<Vec<f32>, EngError> {
        self.context.ensure_usable()?;
        let tiled = tiled(weight, "linear")?;
        if let CudaWeight::Tiled {
            name,
            experts: Some(_),
            ..
        } = weight
        {
            return Err(EngError::BadRequest(format!(
                "tensor {name} is a 3-D expert stack; use expert_linear"
            )));
        }
        if x.len() != tiled.k() {
            return Err(EngError::BadRequest(format!(
                "cuda linear input has {} values, expected {}",
                x.len(),
                tiled.k()
            )));
        }
        self.context.linear(tiled, x)
    }

    fn expert_linear(
        &mut self,
        stack: &CudaWeight,
        expert: u32,
        x: &[f32],
    ) -> Result<Vec<f32>, EngError> {
        self.context.ensure_usable()?;
        let (name, tiled, experts) = expert_stack(stack)?;
        let index = usize::try_from(expert)
            .ok()
            .filter(|&index| index < experts)
            .ok_or_else(|| {
                EngError::BadRequest(format!(
                    "expert {expert} is outside the {experts} experts of tensor {name}"
                ))
            })?;
        if x.len() != tiled.k() {
            return Err(EngError::BadRequest(format!(
                "cuda expert_linear input has {} values, expected {}",
                x.len(),
                tiled.k()
            )));
        }
        // `experts` divides the rows of the weight, see `stack_depth`, and it is
        // not 0 because a weight of 0 rows fails to upload.
        let out = tiled.n_rows() / experts;
        self.context.linear_rows(tiled, index * out, out, x)
    }

    fn rows(&mut self, _table: &CudaWeight, _rows: &[u32]) -> Result<Vec<f32>, EngError> {
        self.context.ensure_usable()?;
        Err(EngError::BadRequest("cuda rows is not implemented".into()))
    }
}

/// Returns the tiles of a weight that the projection `operation` executes. A raw tensor
/// fails before any native call with a `Checkpoint` naming the operation, and the backend
/// stays usable. A native weight fails the same way: the host projection reads tiles and
/// never reinterprets the other layout.
fn tiled<'w>(weight: &'w CudaWeight, operation: &str) -> Result<&'w TiledWeight, EngError> {
    match weight {
        CudaWeight::Tiled { weight, .. } => Ok(weight),
        CudaWeight::Native { name, .. } => Err(EngError::Checkpoint(format!(
            "tensor {name} is loaded in the native layout; cuda {operation} reads tiles"
        ))),
        CudaWeight::Raw { name, ty, .. } => Err(EngError::Checkpoint(format!(
            "tensor {name} has type {ty:?}; cuda {operation} executes Q4_K, Q6_K and Q8_0 only"
        ))),
    }
}

/// Returns the name, tiles and depth of a stack that `expert_linear` executes.
/// A raw tensor fails like in [`tiled`], and a tiled tensor that is not a
/// rank-3 stack is a `BadRequest` naming it.
fn expert_stack(stack: &CudaWeight) -> Result<(&str, &TiledWeight, usize), EngError> {
    let weight = tiled(stack, "expert_linear")?;
    match stack {
        CudaWeight::Tiled {
            name,
            experts: Some(experts),
            ..
        } => Ok((name, weight, *experts)),
        _ => Err(EngError::BadRequest(format!(
            "tensor {} is not a 3-D expert stack",
            stack.name()
        ))),
    }
}

/// The opt-in GDN input-projection fusion (default OFF). The four Q8_0 siblings (`attn_qkv` |
/// `attn_gate` | `ssm_beta` | `ssm_alpha`, in DeltaProj column order) read one q8_1 row. They
/// upload as ONE row-concatenated matrix and run once. An exclusive A/B run
/// (`matvec_q_gdn_sibling_fusion_ab_bench`) showed the fused run bitwise-identical per segment
/// and ~20% faster on the sibling set. Read once per load and per step construction, like the
/// `INFERENCE_CUDA_ATTN_Q8_MMA` precedent.
pub(crate) fn gdn_fuse_inproj() -> bool {
    std::env::var("INFERENCE_CUDA_GDN_FUSE_INPROJ")
        .ok()
        .as_deref()
        == Some("1")
}

/// The opt-in fused MoE gate+up+SwiGLU matvec (default OFF). With this flag set, a Native qwen36
/// load's expert gate and up matvecs run as ONE `matvec_expert` call. That kernel applies
/// up*silu(gate) per element (`glu_gate`), and the expert swiglu then only quantizes that result
/// (`glu_done`). Read per step construction, like the `INFERENCE_CUDA_GDN_FUSE_INPROJ` precedent.
pub(crate) fn moe_glu_fuse() -> bool {
    std::env::var("INFERENCE_CUDA_MOE_GLU_FUSE").ok().as_deref() == Some("1")
}

/// The decode-only tiled-head hybrid: comma-separated tensor names that a `Native` load uploads in
/// the `Tiled` layout instead. The qwen36 step then runs the vendored tiled head matmul beside its
/// native ops. Read per load and per `CudaWeights::layout()`, like the
/// `INFERENCE_CUDA_GDN_FUSE_INPROJ` precedent. Empty or unset means no override (default).
pub(crate) fn tiled_head_overrides() -> Vec<String> {
    std::env::var("INFERENCE_CUDA_TILED_HEAD")
        .unwrap_or_default()
        .split(',')
        .map(str::trim)
        .filter(|name| !name.is_empty())
        .map(str::to_owned)
        .collect()
}

/// The tiled-head override admission: every override name must be part of this load, so a typo
/// cannot silently load the head native. This admission is inert on the other layouts.
/// Pure, so the CPU tests pin the refusal without a device load.
pub(crate) fn tiled_override_admission(
    layout: WeightLayout,
    names: &[&str],
    overrides: &[String],
) -> Result<Vec<String>, EngError> {
    if layout != WeightLayout::Native {
        return Ok(Vec::new());
    }
    for name in overrides {
        if !names.contains(&name.as_str()) {
            return Err(EngError::Checkpoint(format!(
                "tensor {name}: the INFERENCE_CUDA_TILED_HEAD override is not part of this load"
            )));
        }
    }
    Ok(overrides.to_vec())
}

/// A name that is both sliced and overridden to tiles refuses. A sliced tensor plans rows from the
/// weight's own shape, and only the native readers take those shapes. Pure, so the CPU tests pin
/// the refusal.
pub(crate) fn check_sliced_override(
    name: &str,
    tensor_layout: WeightLayout,
    sliced: bool,
) -> Result<(), EngError> {
    if sliced && tensor_layout == WeightLayout::Tiled {
        return Err(EngError::Checkpoint(format!(
            "tensor {name}: a sliced load cannot override a name to tiles"
        )));
    }
    Ok(())
}

/// The sibling suffixes of an `attn_qkv` tensor, in DeltaProj column order.
const GDN_INPROJ_SIBLINGS: [&str; 3] =
    [".attn_gate.weight", ".ssm_beta.weight", ".ssm_alpha.weight"];

/// The fused groups of a native load: for every `*.attn_qkv.weight` name whose three siblings
/// are also loaded, `(qkv position, [sibling positions in column order])`. A `qkv` without all
/// three siblings is left alone (a partial group never fuses).
fn gdn_inproj_groups(names: &[&str]) -> Vec<(usize, [usize; 3])> {
    let mut groups = Vec::new();
    for (qkv, name) in names.iter().enumerate() {
        let Some(prefix) = name.strip_suffix(".attn_qkv.weight") else {
            continue;
        };
        let sibs = GDN_INPROJ_SIBLINGS.map(|suffix| {
            names.iter().position(|other| {
                other
                    .strip_prefix(prefix)
                    .is_some_and(|rest| rest == suffix)
            })
        });
        if let [Some(a), Some(b), Some(c)] = sibs {
            groups.push((qkv, [a, b, c]));
        }
    }
    groups
}

fn load_index(names: &[&str]) -> Result<HashMap<String, usize>, EngError> {
    let mut index = HashMap::with_capacity(names.len());
    for (slot, &name) in names.iter().enumerate() {
        if index.insert(name.to_owned(), slot).is_some() {
            return Err(EngError::BadRequest(format!(
                "cuda load names tensor {name} twice"
            )));
        }
    }
    Ok(index)
}

/// Looks up a tensor and returns its device bytes after upload, counted for `layout`. The tiles
/// and the native blocks differ only for Q6_K. A tiled rank-3 stack whose experts do not start on
/// 8-row tile groups fails here, before any upload. A native stack has no such rule, because the
/// MMVQ expert kernel reads the device-side id.
fn planned<'w>(
    weights: &'w GgufWeights,
    name: &str,
    layout: WeightLayout,
) -> Result<(&'w GgufTensor, u64), EngError> {
    let tensor = weights
        .header()
        .tensor(name)
        .ok_or_else(|| EngError::Checkpoint(format!("tensor {name} is not in the file")))?;
    let bytes = match layout {
        WeightLayout::Tiled => plan::device_bytes(name, tensor.ggml_type(), tensor.dims())?,
        WeightLayout::Native => plan::native_device_bytes(name, tensor.ggml_type(), tensor.dims())?,
    };
    if layout == WeightLayout::Tiled
        && let &[_, out, _] = tensor.dims()
        && tensor.ggml_type().is_tiled_block_quant()
        && !out.is_multiple_of(plan::TILE_ROWS)
    {
        return Err(EngError::Checkpoint(format!(
            "tensor {name} stacks experts of {out} rows, which do not start on {}-row tile groups",
            plan::TILE_ROWS
        )));
    }
    Ok((tensor, bytes))
}

/// Checks explicit `dense` promotion names against `names` and `layout`.
fn validate_dense_names<'a>(
    names: &[&str],
    dense: &[&'a str],
    layout: WeightLayout,
) -> Result<HashSet<&'a str>, EngError> {
    let mut dense_set = HashSet::with_capacity(dense.len());
    for &name in dense {
        if !dense_set.insert(name) {
            return Err(EngError::Checkpoint(format!(
                "tensor {name} is marked dense twice in one load"
            )));
        }
        if !names.contains(&name) {
            return Err(EngError::Checkpoint(format!(
                "tensor {name} is marked dense but not part of this load"
            )));
        }
    }
    if !dense_set.is_empty() && layout != WeightLayout::Native {
        return Err(EngError::Checkpoint(
            "dense plain-float promotion needs the Native layout".into(),
        ));
    }
    Ok(dense_set)
}

/// Checks that a plain-float tensor promoted to `Q8_0` has a non-empty 2D dense matrix shape.
fn validate_dense_plain_float(name: &str, dims: &[u64]) -> Result<(), EngError> {
    if dims.len() != 2 {
        return Err(EngError::Checkpoint(format!(
            "tensor {name} has {} dimensions; Q8_0 plain-float promotion requires a 2D dense matrix",
            dims.len()
        )));
    }
    if dims[1] == 0 {
        return Err(EngError::Checkpoint(format!(
            "tensor {name} has zero rows; Q8_0 plain-float promotion requires a non-empty matrix"
        )));
    }
    Ok(())
}

/// The device bytes a Native-layout load of `names` admits. This is the sum of the per-tensor
/// figures `load` compares to the free bytes, before the KV, work and headroom terms. Thus a start
/// can ask the same question without uploading anything.
pub(crate) fn native_load_bytes(weights: &GgufWeights, names: &[&str]) -> Result<u64, EngError> {
    native_load_bytes_with_dense(weights, names, &[])
}

fn plan_tensor_entry<'w>(
    weights: &'w GgufWeights,
    name: &str,
    tensor_layout: WeightLayout,
    dense_set: &HashSet<&str>,
    slice_spec: Option<&SliceSpec>,
) -> Result<PlannedTensor<'w>, EngError> {
    let (tensor, whole_bytes) = planned(weights, name, tensor_layout)?;
    check_sliced_override(name, tensor_layout, slice_spec.is_some())?;
    // A dense plain-float matrix of a native load is encoded to Q8_0; admission counts
    // the encoded bytes through the function the upload sizes itself with.
    let encode = tensor_layout == WeightLayout::Native
        && is_plain_float(tensor.ggml_type())
        && (weights.is_dense(name) || dense_set.contains(name));
    if encode {
        validate_dense_plain_float(name, tensor.dims())?;
    }
    let admitted = |dims: &[u64], raw: u64| {
        if encode {
            plan::q8_0_encoded_bytes(name, dims)
        } else {
            Ok(raw)
        }
    };
    match slice_spec {
        None => Ok(PlannedTensor {
            tensor,
            bytes: admitted(tensor.dims(), whole_bytes)?,
            slice: None,
            mapped: false,
            encode,
        }),
        Some(spec) => {
            let slice = plan::plan_slice_rows(
                name,
                tensor.ggml_type(),
                tensor.dims(),
                spec.cols.clone(),
                &spec.rows,
            )?;
            let bytes = admitted(&slice.dims, slice.bytes)?;
            Ok(PlannedTensor {
                tensor,
                bytes,
                slice: Some(slice),
                mapped: false,
                encode,
            })
        }
    }
}

/// Exact planned device bytes per tensor for a native load (accounting for `dense` Q8_0
/// encoding and optional `slices`), before any host-expert spillover.
pub(crate) fn planned_native_sizes<'w>(
    weights: &'w GgufWeights,
    names: &[&str],
    dense: &[&str],
    slices: &[(&str, SliceSpec)],
) -> Result<Vec<(&'w GgufTensor, u64)>, EngError> {
    let dense_set = validate_dense_names(names, dense, WeightLayout::Native)?;
    let slice_map: HashMap<&str, &SliceSpec> = slices.iter().map(|(n, s)| (*n, s)).collect();
    let mut sized = Vec::with_capacity(names.len());
    for &name in names {
        let entry = plan_tensor_entry(
            weights,
            name,
            WeightLayout::Native,
            &dense_set,
            slice_map.get(name).copied(),
        )?;
        sized.push((entry.tensor, entry.bytes));
    }
    Ok(sized)
}

/// Like [`native_load_bytes`], accounting for explicit `dense` plain-float tensors promoted to
/// `Q8_0` blocks under `WeightLayout::Native`.
pub(crate) fn native_load_bytes_with_dense(
    weights: &GgufWeights,
    names: &[&str],
    dense: &[&str],
) -> Result<u64, EngError> {
    planned_native_sizes(weights, names, dense, &[])?
        .into_iter()
        .try_fold(0u64, |sum, (_, bytes)| {
            sum.checked_add(bytes)
                .ok_or_else(|| EngError::MemoryPlan("cuda admission: tensors overflow u64".into()))
        })
}

/// Rejects a Q6_K, Q8_0 or Q5_0 tensor whose scales overflow fp16 before the first upload. This
/// reads each such tensor once more than the upload does, one tensor and one chunk of whole blocks
/// at a time. Thus host memory stays at one chunk of at most `chunk_limit` bytes.
fn check_scale_ranges(
    weights: &GgufWeights,
    tensors: &[&PlannedTensor<'_>],
    chunk_limit: usize,
) -> Result<(), EngError> {
    for planned_tensor in tensors {
        let tensor = planned_tensor.tensor;
        let check = match tensor.ggml_type() {
            GgufType::Q6K => cuda::check_q6k_scales,
            GgufType::Q80 => cuda::check_q8_0_scales,
            GgufType::Q50 => cuda::check_q5_0_scales,
            _ => continue,
        };
        scan_blocks(weights, tensor, chunk_limit, check)?;
    }
    Ok(())
}

/// Reads `tensor` in chunks of whole blocks, each at most `chunk_limit` bytes (one block at least).
/// It passes every chunk to `check` with the index of its first block.
fn scan_blocks(
    weights: &GgufWeights,
    tensor: &GgufTensor,
    chunk_limit: usize,
    check: fn(&str, usize, &[u8]) -> Result<(), EngError>,
) -> Result<(), EngError> {
    let name = tensor.name();
    let does_not_fit =
        || EngError::MemoryPlan(format!("cuda allocate: tensor {name} does not fit"));
    let block = usize::try_from(tensor.ggml_type().block_bytes()).map_err(|_| does_not_fit())?;
    let len = usize::try_from(tensor.byte_len()).map_err(|_| does_not_fit())?;
    let total = len / block;
    let per_chunk = (chunk_limit / block).clamp(1, total.max(1));
    let mut chunk = Vec::new();
    chunk
        .try_reserve_exact(per_chunk * block)
        .map_err(|error| {
            EngError::MemoryPlan(format!(
                "cuda allocate: scan chunk of tensor {name}: {error}"
            ))
        })?;
    chunk.resize(per_chunk * block, 0);
    for first in (0..total).step_by(per_chunk) {
        let blocks = per_chunk.min(total - first);
        let part = &mut chunk[..blocks * block];
        weights.read_range(name, (first * block) as u64, part)?;
        check(name, first, part)?;
    }
    Ok(())
}

/// Returns the stack depth of a rank-3 tensor `[k, out, experts]`, or `None` for any other rank.
/// Expert `e` owns rows `e * out..(e + 1) * out`. Those rows start on a tile group only with `out`
/// a multiple of 8. `planned` rejects other stacks for a TILED load before any upload. A native
/// stack has no tile groups and loads at any expert height.
fn stack_depth(tensor: &GgufTensor) -> Result<Option<usize>, EngError> {
    let &[_, _, experts] = tensor.dims() else {
        return Ok(None);
    };
    usize::try_from(experts).map(Some).map_err(|_| {
        EngError::Checkpoint(format!("tensor {} has an unusable shape", tensor.name()))
    })
}

/// Returns `(rows, k)` of the fused in-projection: the qkv matrix's own shape plus one row count
/// per sibling segment. Each sibling segment must share the qkv part's quant type and input width.
/// A mixed-type group refuses here, naming the part. After fusion, the kernel decodes every segment
/// with the qkv part's type.
fn fused_inproj_shape(
    qkv: &GgufTensor,
    parts: [&GgufTensor; 3],
) -> Result<(usize, usize), EngError> {
    let (mut rows, k) = matrix_shape(qkv)?;
    for part in parts {
        let (part_rows, part_k) = matrix_shape(part)?;
        if part_k != k || part.ggml_type() != qkv.ggml_type() {
            return Err(EngError::Checkpoint(format!(
                "tensor {}: the GDN input-projection fusion needs {} siblings of the same \
                 type and input width, found {} of {:?}",
                qkv.name(),
                k,
                part.name(),
                part.ggml_type()
            )));
        }
        rows += part_rows;
    }
    Ok((rows, k))
}

/// Returns `(n_rows, k)` of a tensor whose GGUF `dims[0]` is the row length and
/// the product of the remaining dims is the row count.
fn matrix_shape(tensor: &GgufTensor) -> Result<(usize, usize), EngError> {
    let shape_error =
        || EngError::Checkpoint(format!("tensor {} has an unusable shape", tensor.name()));
    let (&k, rest) = tensor.dims().split_first().ok_or_else(shape_error)?;
    let n_rows = rest
        .iter()
        .try_fold(1u64, |rows, &dim| rows.checked_mul(dim))
        .ok_or_else(shape_error)?;
    let n_rows = usize::try_from(n_rows).map_err(|_| shape_error())?;
    let k = usize::try_from(k).map_err(|_| shape_error())?;
    Ok((n_rows, k))
}

pub(crate) mod matrix;
#[cfg(test)]
mod model_tests;
mod plain_float;
pub(crate) mod startup;

fn admit_mapped_experts(host_bytes: u64, available: u64) -> Result<(), EngError> {
    crate::family::step::expert_placement::HostPlacementBudget::with_headroom(
        available,
        crate::family::mem::HOST_HEADROOM_BYTES,
    )
    .admit(host_bytes)?;
    Ok(())
}

/// Select whole eligible slices from the end of the load until the requested
/// minimum is met. The only possible overshoot is one complete expert slice.
fn select_host_experts(
    candidates: &[(bool, u64)],
    minimum: u64,
) -> Result<(Vec<bool>, u64), EngError> {
    crate::family::step::expert_placement::select_whole_stack_spill(candidates, minimum)
}

/// `attn_q.weight` of `blk.3.attn_q.weight`. A name without a layer prefix stays as it is.
fn role_suffix(name: &str) -> &str {
    name.strip_prefix("blk.")
        .and_then(|rest| rest.split_once('.'))
        .map_or(name, |(_, role)| role)
}

/// A query/key tensor row index in the model's half-split order, mapped to its source row in an
/// interleaved-RoPE GGUF. Even source rows hold the first half, and odd source rows hold the
/// second half.
fn uninterleave_qk_row(row: usize, head_dim: usize) -> usize {
    let head = row / head_dim;
    let local = row % head_dim;
    let half = head_dim / 2;
    let source = if local < half {
        2 * local
    } else {
        2 * (local - half) + 1
    };
    head * head_dim + source
}

#[allow(clippy::too_many_arguments)]
fn load_inner(
    knobs: &LoadKnobs<'_>,
    weights: &GgufWeights,
    names: &[&str],
    dense: &[&str],
    fuses: &[GateFuse],
    options: LoadOptions<'_>,
    slices: &[(&str, SliceSpec)],
    host_expert_bytes: u64,
    uninterleave_qk: Option<usize>,
) -> Result<CudaWeights, EngError> {
    let worker = ResourceLedger::cuda_worker_set_arc(std::slice::from_ref(knobs.context))?;
    let (mut plan, device_bytes) = prepare_load(
        knobs,
        weights,
        names,
        dense,
        fuses,
        options,
        slices,
        host_expert_bytes,
        worker.is_some(),
    )?;
    if let Some(ledger) = worker {
        let pending = reserve_worker_load(knobs, plan, &ledger)?;
        return transfer_workers(weights, vec![pending], &ledger)
            .map(|mut group| group.pop().expect("one worker load"));
    }
    let drop_file = plan.drop_file;
    struct DetachHostBackingOnDrop<'a> {
        reaper: Option<crate::weights::host_backing::StreamingPteReaperGuard>,
        weights: &'a GgufWeights,
        attached_here: bool,
    }
    impl Drop for DetachHostBackingOnDrop<'_> {
        fn drop(&mut self) {
            // Drain and join the overlapped PTE reaper first so final `munmap` tears down an
            // empty page table (<1 ms instead of ~500 ms) while leaving OS page cache intact.
            drop(self.reaper.take());
            if self.attached_here {
                // Unmap this worker's transient MAP_SHARED VMA without dropping OS page cache
                // so post-load `VmRSS` / `host_store_budget` is never inflated by weight pages.
                self.weights.detach_host_backing(false);
            }
        }
    }
    let (host_backing_class, host_backing_fallback, attached_here) =
        if !crate::weights::host_backing::host_weight_backing_enabled() {
            if drop_file.is_some() {
                weights.detach_host_backing(true);
            }
            ("cold_storage_fallback", Some("switch_disabled"), false)
        } else if drop_file.is_some() {
            weights.detach_host_backing(true);
            (
                "cold_storage_fallback",
                Some("drop_page_cache_active"),
                false,
            )
        } else {
            weights.maybe_attach_host_backing(knobs.integrated)
        };
    let reaper = if attached_here {
        weights.begin_streaming_pte_release()
    } else {
        None
    };
    let _detach_guard = DetachHostBackingOnDrop {
        reaper,
        weights,
        attached_here,
    };
    plan.host_backing_class = host_backing_class;
    plan.host_backing_fallback = host_backing_fallback;
    // Declare credit before the load: on failure, the upload ring and all destinations
    // must retire before the pending credit can return to the shared device.
    let mut funding =
        if knobs.step_dense && device_bytes != 0 && knobs.context.probe_vmm().supported {
            knobs.context.require_uncached_backing()?;
            let admission = VmmAdmission::cuda(knobs.context, None)?;
            Some(WorkerBacking::step(
                &admission,
                ResourceCategory::DenseWeights,
                device_bytes,
            )?)
        } else {
            None
        };
    let mut loaded = transfer(knobs, weights, plan, false, uninterleave_qk)?;
    if let Some(credit) = &mut funding {
        credit.commit(loaded.physical_device_bytes() as u64)?;
    }
    loaded.funding.extend(funding);
    Ok(loaded)
}

#[allow(clippy::too_many_arguments)]
fn prepare_load<'w>(
    knobs: &LoadKnobs<'_>,
    weights: &'w GgufWeights,
    names: &[&str],
    dense: &[&str],
    fuses: &[GateFuse],
    options: LoadOptions<'w>,
    slices: &[(&str, SliceSpec)],
    host_expert_bytes: u64,
    worker: bool,
) -> Result<(LoadPlan<'w>, u64), EngError> {
    knobs.context.ensure_usable()?;
    if worker {
        knobs.context.check_worker_upload()?;
    }
    let plan = plan_load(
        knobs.integrated,
        weights,
        names,
        dense,
        fuses,
        options,
        slices,
        host_expert_bytes,
        worker,
    )?;
    let total = plan
        .tensors
        .iter()
        .try_fold(0u64, |sum, planned_tensor| {
            sum.checked_add(if planned_tensor.mapped {
                0
            } else {
                planned_tensor.bytes
            })
        })
        .ok_or_else(|| EngError::MemoryPlan("cuda admission: tensors overflow u64".into()))?;
    // Before admission: the free figure of an integrated GPU counts cache as
    // free, so evicting first lets the allocator find that memory.
    if plan.policy.evict_file {
        for file in weights.files() {
            evict_model(file)?;
        }
    }
    admit(knobs, total, options.reserve)?;
    Ok((plan, total))
}

/// Checks and indexes per-tensor slice requests against `names` and `layout`.
fn collect_slice_specs<'a, 's>(
    names: &[&str],
    slices: &'s [(&'a str, SliceSpec)],
    layout: WeightLayout,
) -> Result<HashMap<&'a str, &'s SliceSpec>, EngError> {
    let mut slice_specs: HashMap<&'a str, &'s SliceSpec> = HashMap::with_capacity(slices.len());
    for (name, spec) in slices {
        if slice_specs.insert(*name, spec).is_some() {
            return Err(EngError::Checkpoint(format!(
                "tensor {name} is sliced twice in one load"
            )));
        }
        if !names.contains(name) {
            return Err(EngError::Checkpoint(format!(
                "tensor {name} is sliced but not part of this load"
            )));
        }
    }
    if !slice_specs.is_empty() && layout != WeightLayout::Native {
        return Err(EngError::Checkpoint(
            "a sliced load needs the Native layout".into(),
        ));
    }
    Ok(slice_specs)
}

/// Plans every tensor entry for a load, rejects unencoded BF16 matrices, and logs roles
/// encoded to `Q8_0`.
fn plan_load_tensors<'w>(
    weights: &'w GgufWeights,
    names: &[&str],
    layout: WeightLayout,
    tiled_overrides: &[String],
    dense_set: &HashSet<&str>,
    slice_specs: &HashMap<&str, &SliceSpec>,
) -> Result<Vec<PlannedTensor<'w>>, EngError> {
    let mut tensors = Vec::with_capacity(names.len());
    for &name in names {
        // A hybrid-overridden name plans (admission bytes, tile-row stacks) as tiles.
        let tensor_layout = if tiled_overrides.iter().any(|o| o.as_str() == name) {
            WeightLayout::Tiled
        } else {
            layout
        };
        let entry = plan_tensor_entry(
            weights,
            name,
            tensor_layout,
            dense_set,
            slice_specs.get(name).copied(),
        )?;
        if entry.tensor.ggml_type() == GgufType::Bf16
            && entry.tensor.dims().len() > 1
            && !entry.encode
            && !weights.is_raw_bf16(name)
        {
            return Err(EngError::Checkpoint(format!(
                "tensor {name} is a BF16 matrix; a load takes it only as a dense projection \
                 encoded to Q8_0"
            )));
        }
        tensors.push(entry);
    }
    let encoded: Vec<&str> = tensors
        .iter()
        .filter(|t| t.encode)
        .map(|t| t.tensor.name())
        .collect();
    if !encoded.is_empty() {
        let mut roles: Vec<&str> = encoded.iter().map(|name| role_suffix(name)).collect();
        roles.sort_unstable();
        roles.dedup();
        eprintln!(
            "cuda load: {} dense tensors the file stores as F32/F16/BF16 are encoded to Q8_0 ({}); \
             no half kernel serves these roles",
            encoded.len(),
            roles.join(", ")
        );
    }
    Ok(tensors)
}

/// Refuses worker loads that require conversions, fusions, overrides, host backing, or
/// non-native tensor layouts.
fn validate_worker_load(
    layout: WeightLayout,
    host_expert_bytes: u64,
    weights: &GgufWeights,
    has_transforms: bool,
    tensors: &[PlannedTensor<'_>],
) -> Result<(), EngError> {
    let invalid = || {
        EngError::MemoryPlan(
            "worker requires unfused device-native weights without conversion or shared host backing"
                .into(),
        )
    };
    if layout != WeightLayout::Native
        || host_expert_bytes != 0
        || weights.host_backing_logical_id().is_some()
        || has_transforms
        || tensors.is_empty()
    {
        return Err(invalid());
    }
    for t in tensors {
        let ty = t.tensor.ggml_type();
        if t.encode
            || t.tensor.is_small_half_vector()
            || !(ty.has_native_kernel() || matches!(ty, GgufType::F32 | GgufType::F16))
        {
            return Err(invalid());
        }
    }
    Ok(())
}

/// Admits host-mapped expert bytes on discrete devices and refuses unified-memory integrated
/// devices where host DRAM is shared with the GPU.
fn admit_cuda_mapped_experts(integrated: bool, host_bytes: u64) -> Result<(), EngError> {
    if host_bytes == 0 {
        return Ok(());
    }
    if integrated {
        return Err(EngError::MemoryPlan(format!(
            "cuda mapped experts: integrated unified-memory device shares host DRAM and cannot place {host_bytes} bytes in host memory"
        )));
    }
    let available =
        crate::family::mem::HostFacts::read("cuda mapped experts", "cuda mapped experts")?
            .unreserved_budget();
    admit_mapped_experts(host_bytes, available)?;
    eprintln!(
        "cuda mapped experts: placing {host_bytes} bytes in host memory (unreserved host/cgroup bytes {available})"
    );
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn plan_load<'w>(
    integrated: bool,
    weights: &'w GgufWeights,
    names: &[&str],
    dense: &[&str],
    fuses: &[GateFuse],
    options: LoadOptions<'w>,
    slices: &[(&str, SliceSpec)],
    host_expert_bytes: u64,
    worker: bool,
) -> Result<LoadPlan<'w>, EngError> {
    load_index(names)?; // the duplicate-name refusal still covers the whole request
    let layout = options.layout;
    let dense_set = validate_dense_names(names, dense, layout)?;
    // The tiled-head hybrid (`INFERENCE_CUDA_TILED_HEAD`): tensor names that upload in the
    // Tiled layout beside this native load. On any other layout the override is inert (the
    // tensors already upload as tiles under Tiled, and EXL3 never reaches here); an override
    // that names no tensor of this load refuses - a typo must not silently load the head
    // native.
    let tiled_overrides: Vec<String> =
        tiled_override_admission(layout, names, &tiled_head_overrides())?;
    // The slice set of a sliced load, by tensor name. A slice for a tensor this load
    // did not name, a name sliced twice, or any slice on a non-native layout refuses
    // before planning: a sliced tensor has a different shape than its file record,
    // and only the native readers take shapes from the weight itself.
    let slice_specs = collect_slice_specs(names, slices, layout)?;
    // The fused GDN input projections (default OFF): the four siblings keep their admission
    // bytes (the fused matrix is the same bytes) but upload as ONE tensor under the qkv
    // name, and the sibling index entries vanish. The skipped siblings also COMPACT the
    // uploaded vector, so the surviving entries renumber to their upload positions - a
    // later tensor must not keep its pre-skip slot (review F1). A sliced load never
    // fuses: the siblings slice by different head ranges than the fused matrix has.
    let fused = if layout == WeightLayout::Native && slice_specs.is_empty() && gdn_fuse_inproj() {
        gdn_inproj_groups(names)
    } else {
        Vec::new()
    };
    // Gate rows live in the query: validate pair membership before compacting the index.
    let gated = gate_fuses(names, fuses, layout)?;
    let gdn_slots: HashSet<usize> = fused
        .iter()
        .flat_map(|(qkv, sibs)| [*qkv].into_iter().chain(sibs.iter().copied()))
        .collect();
    if let Some(slot) = gated
        .iter()
        .flat_map(|&(query, gate, _)| [query, gate])
        .find(|slot| gdn_slots.contains(slot))
    {
        return Err(EngError::Checkpoint(format!(
            "tensor {} is part of a GDN input-projection fusion and cannot be a query or a gate",
            names[slot]
        )));
    }
    let mut tensors = plan_load_tensors(
        weights,
        names,
        layout,
        &tiled_overrides,
        &dense_set,
        &slice_specs,
    )?;
    validate_gate_slices(&tensors, &gated, !slices.is_empty())?;
    let candidates: Vec<_> = tensors
        .iter()
        .map(|t| {
            let name = t.tensor.name();
            let eligible = layout == WeightLayout::Native
                && t.tensor.dims().len() == 3
                && crate::family::step::expert_placement::is_routed_expert_stack_name(name)
                && t.tensor.ggml_type().is_host_mapped_expert_quant();
            (eligible, t.bytes)
        })
        .collect();
    if worker {
        validate_worker_load(
            layout,
            host_expert_bytes,
            weights,
            !fused.is_empty() || !gated.is_empty() || !tiled_overrides.is_empty(),
            &tensors,
        )?;
    }
    let (mapped, host_bytes) = select_host_experts(&candidates, host_expert_bytes)?;
    for (tensor, mapped) in tensors.iter_mut().zip(mapped) {
        tensor.mapped = mapped;
    }
    admit_cuda_mapped_experts(integrated, host_bytes)?;
    let policy = LoadPolicy::for_device(integrated);
    let drop_file = policy.drop_file(weights.file(), options.drop_page_cache);
    Ok(LoadPlan {
        tensors,
        policy,
        drop_file,
        layout,
        tiled_overrides,
        fused,
        gated,
        host_backing_class: "cold_storage_fallback",
        host_backing_fallback: Some("worker_device_only"),
    })
}

struct WorkerLoad<'a, 'w> {
    knobs: &'a LoadKnobs<'a>,
    plan: LoadPlan<'w>,
    slot: usize,
    totals: [u64; 2],
    funding: Vec<WorkerBacking>,
}

fn worker_geometry(plan: &LoadPlan<'_>, chunk_limit: usize) -> Result<([u64; 2], usize), EngError> {
    use crate::family::step::expert_placement::is_routed_expert_stack_name as expert;
    let invalid = || EngError::MemoryPlan("invalid native worker upload size".into());
    let mut slot = 0;
    let mut totals = [0u64; 2];
    for t in &plan.tensors {
        let dims = t
            .slice
            .as_ref()
            .map_or(t.tensor.dims(), |s| s.dims.as_slice());
        let rows = dims[1..]
            .iter()
            .try_fold(1u64, |n, d| n.checked_mul(*d))
            .and_then(|n| usize::try_from(n).ok())
            .ok_or_else(invalid)?;
        let bytes = usize::try_from(t.bytes).map_err(|_| invalid())?;
        if rows == 0 || bytes == 0 || !bytes.is_multiple_of(rows) {
            return Err(invalid());
        }
        slot = slot.max(if t.tensor.ggml_type().has_native_kernel() {
            CudaContext::native_slot_bytes(rows, bytes / rows, chunk_limit)
        } else {
            CudaContext::native_slot_bytes(bytes, 1, chunk_limit)
        });
        let n = &mut totals[expert(t.tensor.name()) as usize];
        *n = n.checked_add(t.bytes).ok_or_else(invalid)?;
    }
    Ok((totals, slot))
}

fn reserve_worker_load<'a, 'w>(
    knobs: &'a LoadKnobs<'a>,
    plan: LoadPlan<'w>,
    ledger: &std::sync::Arc<ResourceLedger>,
) -> Result<WorkerLoad<'a, 'w>, EngError> {
    let (totals, slot) = worker_geometry(&plan, knobs.chunk_limit)?;
    let mut funding = Vec::new();
    for (cat, bytes) in [
        ResourceCategory::DenseWeights,
        ResourceCategory::ExpertWeights,
    ]
    .into_iter()
    .zip(totals)
    {
        if bytes != 0 {
            funding.push(WorkerBacking::device(ledger, cat, bytes)?);
        }
    }
    Ok(WorkerLoad {
        knobs,
        plan,
        slot,
        totals,
        funding,
    })
}

fn upload_slot_bytes(slot: usize) -> Result<u64, EngError> {
    (slot as u64)
        .checked_mul(2)
        .ok_or_else(|| EngError::MemoryPlan("upload slots overflow".into()))
}

fn transfer_workers(
    weights: &GgufWeights,
    pending: Vec<WorkerLoad<'_, '_>>,
    lead: &std::sync::Arc<ResourceLedger>,
) -> Result<Vec<CudaWeights>, EngError> {
    use crate::family::step::expert_placement::is_routed_expert_stack_name as expert;
    let slot = pending
        .iter()
        .map(|p| p.slot)
        .max()
        .expect("nonempty worker group");
    let bytes = upload_slot_bytes(slot)?;
    let mut slots = WorkerBacking::upload_slots(lead, bytes)?;
    let mut completed = Vec::with_capacity(pending.len());
    for WorkerLoad {
        knobs,
        plan,
        totals,
        mut funding,
        ..
    } in pending
    {
        if !completed.is_empty() {
            slots.recycle_upload_slots()?;
        }
        let (loaded, retired) = knobs.context.with_worker_upload(slots, slot, || {
            let mut loaded = transfer(knobs, weights, plan, true, None)?;
            let mut charges = funding.iter_mut();
            for (i, total) in totals.into_iter().enumerate() {
                if total != 0 {
                    let bytes = loaded
                        .weights
                        .iter()
                        .filter(|w| expert(w.name()) as usize == i)
                        .map(|w| w.physical_device_bytes() as u64)
                        .sum();
                    charges.next().unwrap().commit(bytes)?;
                }
            }
            loaded.funding = funding;
            Ok(loaded)
        })?;
        completed.push(loaded);
        slots = retired;
    }
    Ok(completed)
}

// A sliced load may fuse only matched cuts. Check the actual file-relative byte plans
// before admission, not just their lengths: equal shapes can select different heads.
fn validate_gate_slices(
    tensors: &[PlannedTensor<'_>],
    gated: &[(usize, usize, usize)],
    sliced: bool,
) -> Result<(), EngError> {
    if sliced {
        for &(q, g, dim) in gated {
            if tensors[q].slice.is_none() {
                return Err(EngError::Checkpoint(
                    "a sliced query/gate merge needs both slices".into(),
                ));
            }
            gate_region(&tensors[q], &tensors[g], dim)?;
        }
    }
    Ok(())
}

/// Fused rows, input width and the common starting byte in the two source tensors.
fn gate_region(
    query: &PlannedTensor<'_>,
    gate: &PlannedTensor<'_>,
    head_dim: usize,
) -> Result<(usize, usize, u64), EngError> {
    let ty = query.tensor.ggml_type();
    let (rows, k) = fused_shape(
        (ty, query.tensor.dims()),
        (gate.tensor.ggml_type(), gate.tensor.dims()),
        head_dim,
    )?;
    match (&query.slice, &gate.slice) {
        (None, None) => Ok((rows, k, 0)),
        (Some(q), Some(g)) if q == g && q.dims[0] == k as u64 && ty.has_native_kernel() => {
            let row_bytes = query.tensor.byte_len() / query.tensor.dims()[1];
            let head_bytes = row_bytes * head_dim as u64;
            if let &[(start, len)] = q.segments.as_slice()
                && head_bytes != 0
                && start.is_multiple_of(head_bytes)
                && len.is_multiple_of(head_bytes)
            {
                return Ok((2 * q.dims[1] as usize, k, start));
            }
            Err(EngError::Checkpoint(
                "a sliced query/gate merge needs one contiguous run of whole heads".into(),
            ))
        }
        _ => Err(EngError::Checkpoint(
            "a sliced query/gate merge needs matching full-width native slices".into(),
        )),
    }
}

/// The per-head query/gate merges of a load, as `(query position, gate position, head_dim)`.
fn gate_fuses(
    names: &[&str],
    fuses: &[GateFuse],
    layout: WeightLayout,
) -> Result<Vec<(usize, usize, usize)>, EngError> {
    let mut out = Vec::with_capacity(fuses.len());
    let mut taken: HashSet<usize> = HashSet::with_capacity(2 * fuses.len());
    for fuse in fuses {
        if layout != WeightLayout::Native {
            return Err(EngError::Checkpoint(
                "a query/gate merge needs a native load".into(),
            ));
        }
        let position = |name: &str| {
            names
                .iter()
                .position(|other| *other == name)
                .ok_or_else(|| {
                    EngError::Checkpoint(format!(
                        "tensor {name} is fused but not part of this load"
                    ))
                })
        };
        let (query, gate) = (position(&fuse.query)?, position(&fuse.gate)?);
        if !taken.insert(query) || !taken.insert(gate) {
            return Err(EngError::Checkpoint(format!(
                "tensor {} or {} is fused twice in one load",
                fuse.query, fuse.gate
            )));
        }
        out.push((query, gate, fuse.head_dim));
    }
    Ok(out)
}

/// Orders non-skipped planned tensor slots by `(shard, abs_offset, position)` so multi-hundred-
/// tensor GGUF uploads stream sequentially without backward seeks while preserving layer-order
/// expert placement (`select_host_experts`).
fn sequential_upload_order(tensors: &[PlannedTensor<'_>], skip: &HashSet<usize>) -> Vec<usize> {
    let mut order: Vec<usize> = (0..tensors.len())
        .filter(|pos| !skip.contains(pos))
        .collect();
    order.sort_by_key(|&pos| {
        let t = tensors[pos].tensor;
        (t.shard(), t.abs_offset(), pos)
    });
    order
}

/// Scans, then uploads the planned tensors. Tests call it to reach the upload
/// loop with a tensor that admission would refuse.
///
/// Ownership: a tensor joins `loaded` only after its upload returned `Ok`. Any `?` drops
/// `loaded`, which frees its tensors in reverse load order. A failed attempt owns
/// nothing and leaves the live byte count unchanged, so a retry starts from the same
/// state. No retry runs after a terminal latch, because the attempt then returns
/// `Backend` `execute`, which is never retried.
#[allow(clippy::too_many_arguments)]
fn transfer(
    knobs: &LoadKnobs<'_>,
    weights: &GgufWeights,
    plan: LoadPlan<'_>,
    worker: bool,
    uninterleave_qk: Option<usize>,
) -> Result<CudaWeights, EngError> {
    let LoadPlan {
        tensors,
        policy,
        drop_file,
        layout,
        tiled_overrides,
        fused,
        gated,
        host_backing_class,
        host_backing_fallback,
    } = plan;
    let scan_began = Instant::now();
    // The fp16 scale scans guard the tile dequantisation (fp16(d * scale)); a native load
    // keeps the file's exact scales and scans nothing - except the hybrid's overridden
    // names, which dequantise through the same fp16 tile path.
    if layout == WeightLayout::Tiled {
        let scanned: Vec<&PlannedTensor> = tensors.iter().collect();
        check_scale_ranges(weights, &scanned, knobs.chunk_limit)?;
    } else if !tiled_overrides.is_empty() {
        let overridden: Vec<&PlannedTensor> = tensors
            .iter()
            .filter(|t| tiled_overrides.iter().any(|o| o == t.tensor.name()))
            .collect();
        check_scale_ranges(weights, &overridden, knobs.chunk_limit)?;
    }
    let scan = scan_began.elapsed();
    // A tiled load's scan read every Q6_K, Q8_0 and Q5_0 tensor once and refilled the
    // cache; a native load ran no scan.
    if policy.evict_file {
        for file in weights.files() {
            evict_model(file)?;
        }
    }
    let mut loaded = CudaWeights {
        funding: Vec::new(),
        weights: Vec::new(),
        index: HashMap::new(),
        times: LoadTimes::default(),
    };
    // Declared AFTER `loaded` so any early `?` or unwind drains `ring.stream` BEFORE `loaded`
    // drops any uploaded `DeviceBuffer`.
    let upload_batch = knobs.context.begin_upload_ring_batch();
    let profile_on = std::env::var("FIFI_LOAD_PROFILE").as_deref() == Ok("1");
    if profile_on {
        knobs.context.native_upload_profile.set(Default::default());
    }
    let upload_began = Instant::now();
    let mut fused_at: HashMap<usize, [usize; 3]> = fused.into_iter().collect();
    let mut gated_at: HashMap<usize, (usize, usize)> = gated
        .into_iter()
        .map(|(query, gate, head_dim)| (query, (gate, head_dim)))
        .collect();
    let skip: HashSet<usize> = fused_at
        .values()
        .flatten()
        .copied()
        .chain(gated_at.values().map(|&(gate, _)| gate))
        .collect();
    let visit_order = sequential_upload_order(&tensors, &skip);
    loaded.weights = Vec::with_capacity(visit_order.len());
    loaded.index = HashMap::with_capacity(visit_order.len());
    for position in visit_order {
        let planned_tensor = &tensors[position];
        let tensor = planned_tensor.tensor;
        let weight = if let Some(sibs) = fused_at.remove(&position) {
            let sib_positions = sibs;
            let sibs = sib_positions.map(|slot| tensors[slot].tensor);
            let weight = retry_on_oom(
                &policy,
                knobs.oom_retries,
                || upload_fused_inproj(knobs, weights, tensor, sibs, layout),
                || {
                    let _ = knobs.context.drain_upload_ring();
                    recover_files(weights.files(), policy.retry_pause)
                },
            )?;
            // The fused upload read every sibling's range, so every sibling's pages are
            // evictable exactly like the pushed tensor's own range (review F5).
            if let Some(file) = drop_file {
                for &slot in &sib_positions {
                    let sib = tensors[slot].tensor;
                    // A split set keeps each tensor in its own shard file.
                    let file = if weights.is_split() {
                        weights.file_of(sib)
                    } else {
                        file
                    };
                    cuda::drop_page_cache(file, sib.abs_offset(), sib.byte_len())?;
                }
            }
            weight
        } else if let Some((gate_slot, head_dim)) = gated_at.remove(&position) {
            let gate = tensors[gate_slot].tensor;
            let weight = retry_on_oom(
                &policy,
                knobs.oom_retries,
                || {
                    upload_fused_gate(
                        knobs,
                        weights,
                        planned_tensor,
                        &tensors[gate_slot],
                        head_dim,
                        layout,
                        uninterleave_qk,
                    )
                },
                || {
                    let _ = knobs.context.drain_upload_ring();
                    recover_files(weights.files(), policy.retry_pause)
                },
            )?;
            // The merged upload read the gate's range, so its pages are evictable like the
            // query's own range.
            if let Some(file) = drop_file {
                // A split set keeps each tensor in its own shard file.
                let file = if weights.is_split() {
                    weights.file_of(gate)
                } else {
                    file
                };
                cuda::drop_page_cache(file, gate.abs_offset(), gate.byte_len())?;
            }
            weight
        } else {
            retry_on_oom(
                &policy,
                knobs.oom_retries,
                || {
                    if worker && !tensor.ggml_type().has_native_kernel() {
                        return upload_worker_raw(knobs, weights, planned_tensor);
                    }
                    let qk_permute = uninterleave_qk.filter(|_| {
                        matches!(
                            role_suffix(tensor.name()),
                            "attn_q.weight" | "attn_k.weight"
                        )
                    });
                    upload(
                        knobs,
                        weights,
                        tensor,
                        // A hybrid-overridden name uploads as tiles beside the native load.
                        if tiled_overrides.iter().any(|o| o == tensor.name()) {
                            WeightLayout::Tiled
                        } else {
                            layout
                        },
                        planned_tensor.slice.as_ref(),
                        planned_tensor.mapped,
                        planned_tensor.encode,
                        qk_permute,
                    )
                },
                || {
                    let _ = knobs.context.drain_upload_ring();
                    recover_files(weights.files(), policy.retry_pause)
                },
            )?
        };
        loaded
            .index
            .insert(weight.name().to_owned(), loaded.weights.len());
        loaded.weights.push(weight);
        if let Some(file) = drop_file {
            let file = if weights.is_split() {
                weights.file_of(tensor)
            } else {
                file
            };
            cuda::drop_page_cache(file, tensor.abs_offset(), tensor.byte_len())?;
        }
    }
    upload_batch.finish()?;
    let upload_elapsed = upload_began.elapsed();
    if profile_on {
        let p = knobs.context.native_upload_profile.get();
        let ms = |ns: u64| (ns as f64 / 1e6 * 10.0).round() / 10.0;
        let total_ms = (upload_elapsed.as_secs_f64() * 1e3 * 10.0).round() / 10.0;
        let native_sum_ms = ms(p
            .ring_init_ns
            .saturating_add(p.alloc_ns)
            .saturating_add(p.wait_ns)
            .saturating_add(p.read_ns)
            .saturating_add(p.h2d_ns)
            .saturating_add(p.drain_ns));
        let other_ms = ((total_ms - native_sum_ms).max(0.0) * 10.0).round() / 10.0;
        eprintln!(
            "fifi: load_profile {}",
            serde_json::json!({
                "phase": "borrowed_loader",
                "read_threads": weights.effective_read_threads(knobs.read_threads),
                "rotational": weights.is_rotational(),
                "total_tensors": tensors.len(),
                "native_tensors": p.tensors,
                "native_bytes": p.bytes,
                "native_chunks": p.chunks,
                "native_drains": p.drains,
                "scan_ms": (scan.as_secs_f64() * 1e3 * 10.0).round() / 10.0,
                "ring_init_ms": ms(p.ring_init_ns),
                "alloc_ms": ms(p.alloc_ns),
                "read_ms": ms(p.read_ns),
                "wait_ms": ms(p.wait_ns),
                "h2d_ms": ms(p.h2d_ns),
                "drain_ms": ms(p.drain_ns),
                "raw_and_other_ms": other_ms,
                "total_ms": total_ms,
                "host_backing": host_backing_class,
                "host_backing_fallback": host_backing_fallback,
            })
        );
    }
    loaded.times = LoadTimes {
        scan,
        upload: upload_elapsed,
    };
    Ok(loaded)
}

pub(crate) fn admit(knobs: &LoadKnobs<'_>, tensors: u64, reserve: Reserve) -> Result<(), EngError> {
    let demand = plan::Demand {
        tensors,
        kv_cache: reserve.kv_cache,
        work: reserve.work,
        headroom: reserve.headroom,
    };
    let free = knobs.context.memory_info()?.free;
    plan::admit(&demand, u64::try_from(free).unwrap_or(u64::MAX)).map(drop)
}

/// Uploads the fused GDN input projection as ONE native matrix of `n_rows = sum` under the `qkv`
/// name. That matrix holds the `qkv` tensor's bytes followed by its three siblings'. The function
/// refuses a group whose four parts do not share the quant type and input width. Callers invoke
/// it only on the Native layout for a full four-name group (`gdn_inproj_groups`). The device holds
/// the exact bytes of the four separate uploads (VRAM delta zero). Every output row keeps its dot,
/// so the fused run is bitwise per segment (pinned by an A/B run).
fn upload_fused_inproj(
    knobs: &LoadKnobs<'_>,
    weights: &GgufWeights,
    qkv: &GgufTensor,
    sibs: [&GgufTensor; 3],
    layout: WeightLayout,
) -> Result<CudaWeight, EngError> {
    if layout != WeightLayout::Native {
        return Err(EngError::Checkpoint(format!(
            "tensor {}: the GDN input-projection fusion is native-only",
            qkv.name()
        )));
    }
    let parts = [qkv, sibs[0], sibs[1], sibs[2]];
    let (rows, k) = fused_inproj_shape(qkv, [sibs[0], sibs[1], sibs[2]])?;
    let sources: Vec<(&str, u64)> = parts
        .iter()
        .map(|part| (part.name(), part.byte_len()))
        .collect();
    let total: u64 = sources.iter().map(|&(_, len)| len).sum();
    let quant = QuantTensor {
        name: qkv.name(),
        ty: qkv.ggml_type(),
        n_rows: rows,
        k,
        source_len: usize::try_from(total).map_err(|_| {
            EngError::MemoryPlan(format!(
                "tensor {}: the fused input projection does not fit",
                qkv.name()
            ))
        })?,
    };
    let weight = knobs
        .context
        .upload_native(quant, knobs.chunk_limit, &mut |at, buf| {
            // One chunk can span several sources: walk to the source holding `at`, read
            // its tail, then every later source from its start (offset 0).
            let at64 = at as u64;
            let mut filled = 0;
            let mut base = 0u64;
            let mut started = false;
            for &(name, len) in &sources {
                let offset = if started {
                    0
                } else {
                    if at64 >= base + len {
                        base += len;
                        continue;
                    }
                    at64 - base
                };
                // take is bounded by the REMAINING destination, not buf.len(): a chunk
                // that crosses into a later source must not overrun the slice (F2).
                let take = (buf.len() - filled).min((len - offset) as usize);
                weights.read_range_parallel(
                    name,
                    offset,
                    &mut buf[filled..filled + take],
                    knobs.read_threads,
                )?;
                filled += take;
                if filled == buf.len() {
                    return Ok(());
                }
                started = true;
                base += len;
            }
            Err(EngError::BadRequest(format!(
                "tensor {}: the fused input-projection read ran past its sources",
                qkv.name()
            )))
        })?;
    Ok(CudaWeight::Native {
        name: qkv.name().to_owned(),
        weight,
    })
}

/// Uploads the query of a checkpoint that keeps its output gate apart. Each head's query rows
/// precede its gate rows in ONE native matrix under the query name. The device holds the bytes
/// [`crate::weights::query_gate::merge_per_head`] builds. The load reads both source ranges one
/// chunk at a time, so no fused matrix exists in host memory. The sources must be one quantized
/// type with a native kernel. A plain-float pair would need the Q8_0 encoding that the merged
/// stream lacks.
#[allow(clippy::too_many_arguments)]
fn upload_fused_gate(
    knobs: &LoadKnobs<'_>,
    weights: &GgufWeights,
    query: &PlannedTensor<'_>,
    gate: &PlannedTensor<'_>,
    head_dim: usize,
    layout: WeightLayout,
    uninterleave_qk: Option<usize>,
) -> Result<CudaWeight, EngError> {
    let (rows, k, first_byte) = gate_region(query, gate, head_dim)?;
    let (query, gate) = (query.tensor, gate.tensor);
    if layout != WeightLayout::Native {
        return Err(EngError::Checkpoint(format!(
            "tensor {}: the query/gate merge is native-only",
            query.name()
        )));
    }
    let ty = query.ggml_type();
    if !ty.has_native_kernel() {
        return Err(EngError::Checkpoint(format!(
            "tensor {}: a fused query needs a quantized type with a native kernel, found {ty:?}",
            query.name()
        )));
    }
    let too_big = || {
        EngError::MemoryPlan(format!(
            "tensor {}: the fused query does not fit",
            query.name()
        ))
    };
    let (q_rows, _) = matrix_shape(query)?;
    let q_rows = u64::try_from(q_rows).map_err(|_| too_big())?;
    let row_bytes = query.byte_len() / q_rows;
    if row_bytes == 0 || row_bytes * q_rows != query.byte_len() {
        return Err(EngError::Checkpoint(format!(
            "tensor {} has an unusable row length",
            query.name()
        )));
    }
    let head_bytes = u64::try_from(head_dim).map_err(|_| too_big())? * row_bytes;
    let heads = u64::try_from(rows / head_dim).map_err(|_| too_big())?;
    let quant = QuantTensor {
        name: query.name(),
        ty,
        n_rows: rows,
        k,
        source_len: usize::try_from(head_bytes * heads).map_err(|_| too_big())?,
    };
    let permute = uninterleave_qk.is_some();
    let weight = knobs
        .context
        .upload_native(quant, knobs.chunk_limit, &mut |at, buf| {
            // The merged stream alternates each head's query rows and gate rows; a chunk may
            // split a row or span several rows. The query rows are read from the source in
            // interleaved-RoPE order when the checkpoint stores them so.
            let mut filled = 0usize;
            let mut at64 = at as u64;
            let row_bytes_u64 = row_bytes;
            while filled < buf.len() {
                let out_row = (at64 / row_bytes_u64) as usize;
                let within = (at64 % row_bytes_u64) as usize;
                let head = out_row / (2 * head_dim);
                let local = out_row % (2 * head_dim);
                let (source, source_row) = if local < head_dim {
                    let source_local = if permute {
                        let half = head_dim / 2;
                        if local < half {
                            2 * local
                        } else {
                            2 * (local - half) + 1
                        }
                    } else {
                        local
                    };
                    (query, head * head_dim + source_local)
                } else {
                    (gate, head * head_dim + local - head_dim)
                };
                let take = (buf.len() - filled).min(row_bytes as usize - within);
                let offset = first_byte + source_row as u64 * row_bytes_u64 + within as u64;
                weights.read_range_parallel(
                    source.name(),
                    offset,
                    &mut buf[filled..filled + take],
                    knobs.read_threads,
                )?;
                filled += take;
                at64 += take as u64;
            }
            Ok(())
        })?;
    Ok(CudaWeight::Native {
        name: query.name().to_owned(),
        weight,
    })
}

fn upload_worker_raw(
    knobs: &LoadKnobs<'_>,
    weights: &GgufWeights,
    t: &PlannedTensor<'_>,
) -> Result<CudaWeight, EngError> {
    let name = t.tensor.name();
    let bytes = usize::try_from(t.bytes)
        .map_err(|_| EngError::MemoryPlan("raw tensor too large".into()))?;
    let slice = t.slice.as_ref().map(|s| SliceReader::new(&s.segments));
    let mut read =
        |at, part: &mut [u8]| weights.read_range_parallel(name, at, part, knobs.read_threads);
    let buffer = knobs
        .context
        .upload_worker_raw(bytes, knobs.chunk_limit, &mut |at, part| match &slice {
            Some(reader) => reader.fill(at as u64, part, &mut read),
            None => read(at as u64, part),
        })?;
    Ok(CudaWeight::Raw {
        name: name.to_owned(),
        ty: t.tensor.ggml_type(),
        buffer,
    })
}

#[allow(clippy::too_many_arguments)]
fn upload(
    knobs: &LoadKnobs<'_>,
    weights: &GgufWeights,
    tensor: &GgufTensor,
    layout: WeightLayout,
    slice: Option<&plan::TensorSlice>,
    mapped: bool,
    encode: bool,
    uninterleave_qk: Option<usize>,
) -> Result<CudaWeight, EngError> {
    let name = tensor.name();
    match (tensor.ggml_type(), layout) {
        (ty, layout) if ty.has_native_kernel() => {
            if let Some(head_dim) = uninterleave_qk {
                return upload_quant_uninterleaved(
                    knobs, weights, tensor, ty, layout, slice, mapped, head_dim,
                );
            }
            upload_quant(knobs, weights, tensor, ty, layout, slice, mapped)
        }
        (GgufType::F16 | GgufType::Bf16, _) if tensor.is_small_half_vector() => {
            let (ty, bytes) = weights.read_tensor(name)?;
            let bytes = crate::weights::widen_to_f32_bytes(ty, &bytes)?;
            let bytes = match slice {
                Some(slice) => plan::assemble_slice(&bytes, slice)?,
                None => bytes,
            };
            Ok(CudaWeight::Raw {
                name: name.to_owned(),
                ty: GgufType::F32,
                buffer: knobs.context.upload(&bytes)?,
            })
        }
        (_, WeightLayout::Native) if encode => {
            plain_float::upload_as_q8_0(knobs, weights, tensor, slice)
        }
        (ty @ (GgufType::F32 | GgufType::F16), _) => {
            let (_, bytes) = weights.read_tensor(name)?;
            let bytes = match slice {
                Some(slice) => plan::assemble_slice(&bytes, slice)?,
                None => bytes,
            };
            Ok(CudaWeight::Raw {
                name: name.to_owned(),
                ty,
                buffer: knobs.context.upload(&bytes)?,
            })
        }
        (ty @ GgufType::Bf16, _) if weights.is_raw_bf16(name) => {
            let (_, bytes) = weights.read_tensor(name)?;
            let bytes = match slice {
                Some(slice) => plan::assemble_slice(&bytes, slice)?,
                None => bytes,
            };
            Ok(CudaWeight::Raw {
                name: name.to_owned(),
                ty,
                buffer: knobs.context.upload(&bytes)?,
            })
        }
        (other, WeightLayout::Native) => Err(EngError::Checkpoint(format!(
            "tensor {name} has type {other:?}, which the CUDA native weights do not take"
        ))),
        (other, _) => Err(EngError::Checkpoint(format!(
            "tensor {name} has type {other:?}, which the CUDA backend does not load"
        ))),
    }
}

/// Native upload of one quantized tensor whose output rows per `head_dim` head use interleaved-RoPE
/// rowwise order. The upload reads each whole source row for its corresponding row in the model's
/// half-split order. Thus the device holds the model's row layout without any dequantization
/// or copy of the whole matrix.
#[allow(clippy::too_many_arguments)]
fn upload_quant_uninterleaved(
    knobs: &LoadKnobs<'_>,
    weights: &GgufWeights,
    tensor: &GgufTensor,
    ty: GgufType,
    layout: WeightLayout,
    slice: Option<&plan::TensorSlice>,
    mapped: bool,
    head_dim: usize,
) -> Result<CudaWeight, EngError> {
    let name = tensor.name();
    if layout != WeightLayout::Native || slice.is_some() {
        return Err(EngError::Checkpoint(format!(
            "tensor {name}: the query/key row reorder needs the native layout"
        )));
    }
    if head_dim == 0 || !head_dim.is_multiple_of(2) {
        return Err(EngError::Checkpoint(format!(
            "tensor {name}: query/key head dimension {head_dim} must be a positive even number"
        )));
    }
    let (n_rows, k) = matrix_shape(tensor)?;
    let experts = stack_depth(tensor)?;
    if !n_rows.is_multiple_of(head_dim) {
        return Err(EngError::Checkpoint(format!(
            "tensor {name}: {n_rows} rows do not hold whole {head_dim}-row query/key heads"
        )));
    }
    let source_len = usize::try_from(tensor.byte_len())
        .map_err(|_| EngError::MemoryPlan(format!("cuda allocate: tensor {name} does not fit")))?;
    let row_bytes = source_len / n_rows;
    if row_bytes == 0 || row_bytes * n_rows != source_len {
        return Err(EngError::Checkpoint(format!(
            "tensor {name} has an unusable row length for a query/key row reorder"
        )));
    }
    let quant = QuantTensor {
        name,
        ty,
        n_rows,
        k,
        source_len,
    };
    let mut read = |at: usize, buf: &mut [u8]| -> Result<(), EngError> {
        let mut filled = 0usize;
        let mut cursor = at as u64;
        while filled < buf.len() {
            let row = (cursor / row_bytes as u64) as usize;
            let within = (cursor % row_bytes as u64) as usize;
            if row >= n_rows {
                return Err(EngError::Checkpoint(format!(
                    "tensor {name}: row reorder read past {n_rows} rows"
                )));
            }
            let source_row = uninterleave_qk_row(row, head_dim);
            let take = (buf.len() - filled).min(row_bytes - within);
            weights.read_range_parallel(
                name,
                source_row as u64 * row_bytes as u64 + within as u64,
                &mut buf[filled..filled + take],
                knobs.read_threads,
            )?;
            filled += take;
            cursor += take as u64;
        }
        Ok(())
    };
    let weight = if mapped {
        knobs
            .context
            .upload_native_mapped(quant, knobs.chunk_limit, &mut read)?
    } else {
        knobs
            .context
            .upload_native(quant, knobs.chunk_limit, &mut read)?
    }
    .with_experts(experts);
    Ok(CudaWeight::Native {
        name: name.to_owned(),
        weight,
    })
}

/// Uploads one quantized tensor in `layout`. It sends repacked tiles through `upload_tiled` (whose
/// dequantisation the fp16 scale scans guard), or the file's own blocks through `upload_native` (no
/// repack, no scan). For a rank-3 tensor, the stack depth rides the weight.
fn upload_quant(
    knobs: &LoadKnobs<'_>,
    weights: &GgufWeights,
    tensor: &GgufTensor,
    ty: GgufType,
    layout: WeightLayout,
    slice: Option<&plan::TensorSlice>,
    mapped: bool,
) -> Result<CudaWeight, EngError> {
    let name = tensor.name();
    if let Some(slice) = slice {
        return upload_quant_sliced(knobs, weights, tensor, name, ty, slice, mapped);
    }
    let (n_rows, k) = matrix_shape(tensor)?;
    let experts = stack_depth(tensor)?;
    let source_len = usize::try_from(tensor.byte_len())
        .map_err(|_| EngError::MemoryPlan(format!("cuda allocate: tensor {name} does not fit")))?;
    let quant = QuantTensor {
        name,
        ty,
        n_rows,
        k,
        source_len,
    };
    match layout {
        WeightLayout::Tiled => {
            let weight = knobs
                .context
                .upload_tiled(quant, knobs.chunk_limit, &mut |at, buf| {
                    weights.read_range_parallel(name, at as u64, buf, knobs.read_threads)
                })?;
            Ok(CudaWeight::Tiled {
                name: name.to_owned(),
                weight,
                experts,
            })
        }
        WeightLayout::Native => {
            // The file's own blocks, no repack and no scale scan; optionally mapped in pinned host RAM.
            let mut read = |at, buf: &mut [u8]| {
                weights.read_range_parallel(name, at as u64, buf, knobs.read_threads)
            };
            let weight = if mapped {
                knobs
                    .context
                    .upload_native_mapped(quant, knobs.chunk_limit, &mut read)?
            } else {
                knobs
                    .context
                    .upload_native(quant, knobs.chunk_limit, &mut read)?
            }
            .with_experts(experts);
            Ok(CudaWeight::Native {
                name: name.to_owned(),
                weight,
            })
        }
    }
}

/// Uploads one slice of a quantized tensor in the native layout. The sliced shape uses the same
/// `upload_native` chunking as a whole tensor. A reader maps assembled offsets to the slice's file
/// segments. The device then holds exactly the bytes a file containing only the sliced tensor
/// would upload.
fn upload_quant_sliced(
    knobs: &LoadKnobs<'_>,
    weights: &GgufWeights,
    tensor: &GgufTensor,
    name: &str,
    ty: GgufType,
    slice: &plan::TensorSlice,
    mapped: bool,
) -> Result<CudaWeight, EngError> {
    let shape_error =
        || EngError::Checkpoint(format!("tensor {name} has an unusable sliced shape"));
    if slice.dims.len() != tensor.dims().len() {
        return Err(shape_error());
    }
    let k = usize::try_from(slice.dims[0]).map_err(|_| shape_error())?;
    let n_rows = slice.dims[1..]
        .iter()
        .try_fold(1u64, |rows, &dim| rows.checked_mul(dim))
        .and_then(|rows| usize::try_from(rows).ok())
        .ok_or_else(shape_error)?;
    let experts = match slice.dims.get(2) {
        Some(&depth) => Some(usize::try_from(depth).map_err(|_| shape_error())?),
        None => None,
    };
    let source_len = usize::try_from(slice.bytes).map_err(|_| {
        EngError::MemoryPlan(format!("cuda allocate: tensor {name} slice does not fit"))
    })?;
    let quant = QuantTensor {
        name,
        ty,
        n_rows,
        k,
        source_len,
    };
    let reader = SliceReader::new(&slice.segments);
    let mut fill = |at, buf: &mut [u8]| {
        reader.fill(at as u64, buf, &mut |offset, part| {
            weights.read_range_parallel(name, offset, part, knobs.read_threads)
        })
    };
    let weight = if mapped {
        knobs
            .context
            .upload_native_mapped(quant, knobs.chunk_limit, &mut fill)?
    } else {
        knobs
            .context
            .upload_native(quant, knobs.chunk_limit, &mut fill)?
    }
    .with_experts(experts);
    Ok(CudaWeight::Native {
        name: name.to_owned(),
        weight,
    })
}

#[cfg(test)]
pub(crate) use tests::{grant_group, grant_load, grant_manifest, startup_load};
#[cfg(test)]
mod tests;
