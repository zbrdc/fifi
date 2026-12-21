//! Projection wrapper for NemoChonk's two weight backends: GGUF and the
//! consolidated safetensors checkpoint. Forward-step code uses one seam.

use std::sync::{Arc, Mutex};

use crate::{
    EngError,
    family::{
        mem::layer_rung::{
            self, Home as RungHome, Placement as RungPlacement, RungBudget, RungModel,
        },
        nemochonk::{FfnKind, MixerKind, weights::Geometry},
    },
    weights::{
        ExpertSlice, GgufExpertIndex, GgufHeader, GgufType, GgufWeights, LocatorError,
        nemochonk_checkpoint::CheckpointManifest,
    },
};

use super::{
    Projector,
    checkpoint::{CheckpointMatrix, CheckpointProjector, MatrixKind, RowPermutation},
    gguf::{GgufMatrix, GgufProjector},
};

pub(crate) use crate::family::mem::CUDA_HOST_STAGING_RESERVE;

/// Bytes of one MXFP4 expert slice in the GGUF block layout: 32 values pack into 16
/// bytes plus one UE8M0 scale byte (17 bytes per 32-value block).
pub(crate) fn mxfp4_slice_bytes(
    rows: usize,
    cols: usize,
    x_len: usize,
    name: &str,
) -> Result<usize, EngError> {
    if rows == 0 || cols == 0 || !cols.is_multiple_of(32) || x_len != cols {
        return Err(EngError::BadRequest(format!(
            "nemochonk cuda: expert tensor {name} slice {rows}x{cols} needs {cols} inputs, got {x_len}"
        )));
    }
    let row_bytes = (cols / 32)
        .checked_mul(17)
        .ok_or_else(|| EngError::MemoryPlan("nemochonk cuda: row overflow".into()))?;
    rows.checked_mul(row_bytes)
        .ok_or_else(|| EngError::MemoryPlan("nemochonk cuda: slice overflow".into()))
}

/// Device-budget arithmetic of the NemoChonk CUDA expert tier, shared by the loader
/// and the header-only admission planner so both size the same tiers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct CudaDemandGeometry {
    pub(crate) moe_layers: usize,
    pub(crate) layer_bytes: u64,
    pub(crate) scratch_bytes: u64,
    pub(crate) bank_plan: crate::expert_tier::StreamBankPlan,
    pub(crate) part_bytes: [usize; 2],
}

pub(crate) fn cuda_demand_geometry(
    moe_layers: usize,
    expert_ff: usize,
    latent: usize,
    experts: usize,
    top_k: usize,
) -> Result<CudaDemandGeometry, EngError> {
    if moe_layers == 0
        || expert_ff == 0
        || latent == 0
        || experts == 0
        || top_k == 0
        || top_k > experts
    {
        return Err(EngError::BadRequest(
            "nemochonk cuda: invalid dense or expert geometry".into(),
        ));
    }
    let up_bytes = mxfp4_slice_bytes(expert_ff, latent, latent, "ffn_up_exps")?;
    let down_bytes = mxfp4_slice_bytes(latent, expert_ff, expert_ff, "ffn_down_exps")?;
    let part_bytes = [up_bytes, down_bytes];
    let max_dim = expert_ff.max(latent);
    let scratch_values = top_k
        .checked_mul(max_dim)
        .ok_or_else(|| EngError::MemoryPlan("nemochonk cuda: scratch geometry overflow".into()))?;
    let scratch_bytes = scratch_values
        .checked_mul(4)
        .ok_or_else(|| EngError::MemoryPlan("nemochonk cuda: scratch byte overflow".into()))?;
    let align = crate::expert_tier::STREAM_PAYLOAD_ALIGNMENT;
    let aligned_up = up_bytes
        .checked_next_multiple_of(align)
        .ok_or_else(|| EngError::MemoryPlan("nemochonk cuda: stream alignment overflow".into()))?;
    let aligned_down = down_bytes
        .checked_next_multiple_of(align)
        .ok_or_else(|| EngError::MemoryPlan("nemochonk cuda: stream alignment overflow".into()))?;
    let bank_bytes =
        top_k
            .checked_mul(aligned_up.checked_add(aligned_down).ok_or_else(|| {
                EngError::MemoryPlan("nemochonk cuda: stream bank overflow".into())
            })?)
            .ok_or_else(|| EngError::MemoryPlan("nemochonk cuda: stream bank overflow".into()))?;
    let bank_bytes_u64 = u64::try_from(bank_bytes)
        .map_err(|_| EngError::MemoryPlan("nemochonk cuda: stream bank overflow".into()))?;
    // The shared bank plan reserves metadata plus one temporary payload per slot;
    // twice the bank plus a MiB keeps both the metadata and payload checks clear.
    let bank_scratch = bank_bytes
        .checked_add(1 << 20)
        .and_then(|bytes| bytes.checked_mul(2))
        .ok_or_else(|| EngError::MemoryPlan("nemochonk cuda: stream scratch overflow".into()))?;
    let bank_plan = crate::expert_tier::StreamBankPlan::new(
        bank_bytes_u64,
        0,
        u64::try_from(bank_scratch)
            .map_err(|_| EngError::MemoryPlan("nemochonk cuda: stream scratch overflow".into()))?,
    )?;
    let layer_bytes = part_bytes
        .iter()
        .try_fold(0u64, |sum, &bytes| sum.checked_add(bytes as u64))
        .and_then(|one| one.checked_mul(experts as u64))
        .ok_or_else(|| {
            EngError::MemoryPlan("nemochonk cuda: resident layer size overflow".into())
        })?;
    Ok(CudaDemandGeometry {
        moe_layers,
        layer_bytes,
        scratch_bytes: u64::try_from(scratch_bytes)
            .map_err(|_| EngError::MemoryPlan("nemochonk cuda: scratch byte overflow".into()))?,
        bank_plan,
        part_bytes,
    })
}

/// Dense GGUF tensors the CUDA projector uploads: the loader and the admission
/// planner read this same role list from the header and geometry.
pub(crate) fn cuda_dense_names_for(header: &GgufHeader, geometry: &Geometry) -> Vec<String> {
    fn push(header: &GgufHeader, name: &str, names: &mut Vec<String>) {
        let Some(tensor) = header.tensor(name) else {
            return;
        };
        let dims = tensor.dims();
        let cols = dims.first().copied().unwrap_or(0);
        let rows = dims.get(1).copied().unwrap_or(1);
        // Shared tiled Q8_0 projection needs 8-row groups and 256-value k tiles;
        // off-grid or unsupported dense tensors stay on the host projector.
        let eligible = match tensor.ggml_type() {
            GgufType::F32 => true,
            GgufType::Q80 => rows.is_multiple_of(8) && cols.is_multiple_of(256) && cols <= 32_768,
            _ => false,
        };
        if eligible {
            names.push(name.to_owned());
        }
    }
    let mut names = Vec::new();
    push(header, "output.weight", &mut names);
    for (block, plan) in geometry.blocks.iter().enumerate() {
        let prefix = format!("blk.{block}.");
        let suffix = |name: &str| format!("{prefix}{name}");
        match plan.mixer {
            MixerKind::Gdp => {
                for name in [
                    "attn_q.weight",
                    "attn_k.weight",
                    "attn_v.weight",
                    "attn_output.weight",
                    "attn_gate.weight",
                    "ssm_alpha.weight",
                    "ssm_beta.weight",
                ] {
                    push(header, &suffix(name), &mut names);
                }
            }
            MixerKind::SparseAttention => {
                for name in [
                    "attn_q.weight",
                    "attn_k.weight",
                    "attn_v.weight",
                    "attn_output.weight",
                    "indexer.attn_k.weight",
                    "indexer.attn_q_b.weight",
                    "indexer.proj.weight",
                ] {
                    push(header, &suffix(name), &mut names);
                }
            }
        }
        match plan.ffn {
            FfnKind::None => {}
            FfnKind::Dense => {
                push(header, &suffix("ffn_up.weight"), &mut names);
                push(header, &suffix("ffn_down.weight"), &mut names);
            }
            FfnKind::Moe => {
                for name in [
                    "ffn_gate_inp.weight",
                    "ffn_latent_down.weight",
                    "ffn_latent_up.weight",
                    "ffn_up_shexp.weight",
                    "ffn_down_shexp.weight",
                ] {
                    push(header, &suffix(name), &mut names);
                }
            }
        }
    }
    names
}

/// Device bytes of the dense tensors the CUDA projector uploads. Every eligible
/// tensor is F32 or a tile-aligned Q8_0, whose tiled device bytes equal its stored
/// bytes (the projector's default Tiled layout performs no promotion).
pub(crate) fn cuda_dense_device_bytes(
    header: &GgufHeader,
    geometry: &Geometry,
) -> Result<u64, EngError> {
    let mut total = 0u64;
    for name in cuda_dense_names_for(header, geometry) {
        let tensor = header.tensor(&name).ok_or_else(|| {
            EngError::Checkpoint(format!(
                "nemochonk cuda: tensor {name} is in the header roles"
            ))
        })?;
        let bytes =
            crate::weights::gguf_tensor_native_bytes(&name, tensor.ggml_type(), tensor.dims())?;
        total = total.checked_add(bytes).ok_or_else(|| {
            EngError::MemoryPlan("nemochonk cuda: dense bytes overflow u64".into())
        })?;
    }
    Ok(total)
}

#[derive(Debug, Clone)]
pub(crate) enum NemoMatrix {
    Gguf(GgufMatrix),
    Checkpoint(CheckpointMatrix),
}

impl NemoMatrix {
    pub(crate) fn new(
        header: &GgufHeader,
        name: &str,
        rows: usize,
        cols: usize,
    ) -> Result<Self, EngError> {
        Ok(Self::Gguf(GgufMatrix::new(header, name, rows, cols)?))
    }

    pub(crate) fn checkpoint_auto(
        manifest: Arc<Mutex<CheckpointManifest>>,
        name: String,
        rows: usize,
        cols: usize,
        permute: Option<RowPermutation>,
    ) -> Result<Self, EngError> {
        Ok(Self::Checkpoint(CheckpointMatrix::auto(
            manifest, name, rows, cols, permute,
        )?))
    }

    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    pub(crate) fn gguf_name(&self) -> Option<&str> {
        match self {
            Self::Gguf(matrix) => Some(matrix.name()),
            Self::Checkpoint(_) => None,
        }
    }
}

pub(crate) enum NemoExpertTensor<'a> {
    Gguf(ExpertSlice<'a>),
    Checkpoint(&'a CheckpointMatrix),
}

pub(crate) struct NemoExpertSlices<'a> {
    pub(crate) up: NemoExpertTensor<'a>,
    pub(crate) down: NemoExpertTensor<'a>,
}

pub(crate) struct CheckpointExpertIndex {
    matrices: Vec<(CheckpointMatrix, CheckpointMatrix)>,
    experts: usize,
    layers: usize,
}

impl CheckpointExpertIndex {
    pub(crate) fn new(
        manifest: Arc<Mutex<CheckpointManifest>>,
        layers: &[usize],
        experts: usize,
        (hidden, inter): (usize, usize),
    ) -> Result<Self, EngError> {
        if layers.is_empty() || experts == 0 || hidden == 0 || inter == 0 {
            return Err(EngError::Checkpoint(
                "nemochonk checkpoint: invalid expert geometry".into(),
            ));
        }
        let count = layers.len().checked_mul(experts).ok_or_else(|| {
            EngError::Checkpoint("nemochonk checkpoint: expert count overflows".into())
        })?;
        let mut matrices = Vec::new();
        matrices
            .try_reserve_exact(count)
            .map_err(|error| EngError::MemoryPlan(error.to_string()))?;
        for &layer in layers {
            for expert in 0..experts {
                let prefix = format!("layers.{layer}.experts.{expert}");
                let up = CheckpointMatrix::new(
                    Arc::clone(&manifest),
                    format!("{prefix}.w1.weight"),
                    inter,
                    hidden,
                    MatrixKind::Mxfp4,
                    None,
                )?;
                let down = CheckpointMatrix::new(
                    Arc::clone(&manifest),
                    format!("{prefix}.w2.weight"),
                    hidden,
                    inter,
                    MatrixKind::Mxfp4,
                    None,
                )?;
                matrices.push((up, down));
            }
        }
        Ok(Self {
            matrices,
            experts,
            layers: layers.len(),
        })
    }
}

pub(crate) enum NemoExpertIndex {
    Gguf(GgufExpertIndex),
    Checkpoint(CheckpointExpertIndex),
}

impl NemoExpertIndex {
    pub(crate) fn slices(
        &self,
        slot: usize,
        expert: usize,
    ) -> Result<NemoExpertSlices<'_>, EngError> {
        match self {
            Self::Gguf(index) => {
                let slices = index.slices(slot, expert)?;
                Ok(NemoExpertSlices {
                    up: NemoExpertTensor::Gguf(slices.up),
                    down: NemoExpertTensor::Gguf(slices.down),
                })
            }
            Self::Checkpoint(index) => {
                if slot >= index.layers || expert >= index.experts {
                    return Err(LocatorError::OutOfRange {
                        layer: slot,
                        expert,
                    }
                    .into());
                }
                let at = slot
                    .checked_mul(index.experts)
                    .and_then(|base| base.checked_add(expert))
                    .ok_or(LocatorError::Overflow)?;
                let (up, down) = index.matrices.get(at).ok_or(LocatorError::OutOfRange {
                    layer: slot,
                    expert,
                })?;
                Ok(NemoExpertSlices {
                    up: NemoExpertTensor::Checkpoint(up),
                    down: NemoExpertTensor::Checkpoint(down),
                })
            }
        }
    }
}

/// NemoChonk CUDA plans device and host tiers from separate budgets, so an integrated
/// unified-memory host must refuse the CUDA path at every start boundary.
pub(crate) fn require_discrete_cuda_host(integrated_uma: bool) -> Result<(), EngError> {
    if integrated_uma {
        return Err(EngError::MemoryPlan(
            "NemoChonk CUDA requires discrete device and host memory; unified/integrated UMA hosts are refused"
                .into(),
        ));
    }
    Ok(())
}

/// Chooses which non-resident MoE layers fit the admitted host budget as pinned layers.
///
/// Resident MoE layers were already placed by `place_gpu_layers`. A virtual one-layer card
/// room leaves every remaining layer to the shared layer rung: its `Streamed` answer assigns
/// the largest layers that fit `host_spare` to pinned host RAM and the rest to disk.
pub(crate) fn choose_host_pinned_layers(
    cold_layers: &[u32],
    layer_bytes: u64,
    host_spare: u64,
) -> Result<Vec<u32>, EngError> {
    if cold_layers.is_empty() {
        return Ok(Vec::new());
    }
    let model = RungModel {
        layers: vec![layer_bytes; cold_layers.len()],
        card_fixed_bytes: 0,
        host_table_bytes: 0,
    };
    let budget = RungBudget {
        card_free: layer_bytes,
        state_bytes: 0,
        reserve_bytes: 0,
        host_spare,
    };
    let placement = layer_rung::place(&model, &budget).map_err(|refusal| {
        EngError::MemoryPlan(format!(
            "nemochonk cuda: host layer rung refused {}: needs {} bytes, has {}",
            refusal.what, refusal.needed, refusal.have
        ))
    })?;
    Ok(match placement {
        RungPlacement::Resident => {
            let room = host_spare.saturating_sub(layer_rung::STAGE_CHUNK_RING_BYTES);
            if layer_bytes <= room {
                cold_layers.to_vec()
            } else {
                Vec::new()
            }
        }
        RungPlacement::Streamed(rung) => cold_layers
            .iter()
            .copied()
            .zip(rung.homes)
            .filter_map(|(layer, home)| (home == RungHome::Pinned).then_some(layer))
            .collect(),
    })
}

pub(crate) struct NemoProjector {
    gguf: Option<GgufProjector>,
    checkpoint: Option<CheckpointProjector>,
    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    cuda: Option<NemoCuda>,
}

impl NemoProjector {
    pub(crate) fn new(
        gguf: Option<Arc<GgufWeights>>,
        checkpoint: Option<Arc<Mutex<CheckpointManifest>>>,
    ) -> Self {
        Self {
            gguf: gguf.map(GgufProjector::new),
            checkpoint: checkpoint.map(CheckpointProjector::new),
            #[cfg(all(feature = "native-cuda", target_os = "linux"))]
            cuda: None,
        }
    }

    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new_cuda(
        gguf: Arc<GgufWeights>,
        expert_index: GgufExpertIndex,
        dense_names: Vec<String>,
        expert_ff: usize,
        latent: usize,
        experts: usize,
        top_k: usize,
        state_bytes: u64,
    ) -> Result<Self, EngError> {
        let cuda = NemoCuda::new(
            Arc::clone(&gguf),
            expert_index,
            dense_names,
            expert_ff,
            latent,
            experts,
            top_k,
            state_bytes,
        )?;
        Ok(Self {
            gguf: Some(GgufProjector::new(gguf)),
            checkpoint: None,
            cuda: Some(cuda),
        })
    }

    pub(crate) fn expert_slice_linear(
        &mut self,
        slice: &NemoExpertTensor<'_>,
        rows: usize,
        cols: usize,
        x: &[f32],
    ) -> Result<Vec<f32>, EngError> {
        match slice {
            NemoExpertTensor::Gguf(slice) => self
                .gguf
                .as_mut()
                .ok_or_else(|| backend_missing("GGUF"))?
                .expert_slice_linear(slice, rows, cols, x),
            NemoExpertTensor::Checkpoint(matrix) => {
                if matrix.rows() != rows || matrix.cols() != cols {
                    return Err(EngError::BadRequest(format!(
                        "checkpoint projection: expert {} is {}x{}, requested {rows}x{cols}",
                        matrix.name(),
                        matrix.rows(),
                        matrix.cols()
                    )));
                }
                self.checkpoint
                    .as_mut()
                    .ok_or_else(|| backend_missing("checkpoint"))?
                    .linear(matrix, x)
            }
        }
    }
    /// Runs one MoE layer's routed experts on the CUDA backend when one is attached.
    /// Returns `None` when the projector has no CUDA expert path, so the caller runs
    /// the host expert loop unchanged.
    #[cfg_attr(
        not(all(feature = "native-cuda", target_os = "linux")),
        allow(dead_code, reason = "host fallbacks never call the CUDA layer entry")
    )]
    pub(crate) fn moe_routed<F: FnMut(&mut [f32])>(
        &mut self,
        slot: usize,
        selected: &[(usize, f32)],
        latent: &[f32],
        activate: F,
    ) -> Result<Option<Vec<f32>>, EngError> {
        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
        if let Some(cuda) = self.cuda.as_mut() {
            return cuda.moe_routed(slot, selected, latent, activate).map(Some);
        }
        let _ = (slot, selected, latent, activate);
        Ok(None)
    }

    pub(crate) fn moe_routed_batch<F: FnMut(&mut [f32])>(
        &mut self,
        slot: usize,
        selected_rows: &[Vec<(usize, f32)>],
        latents: &[Vec<f32>],
        activate: F,
    ) -> Result<Option<Vec<Vec<f32>>>, EngError> {
        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
        if let Some(cuda) = self.cuda.as_mut() {
            return cuda
                .moe_routed_batch(slot, selected_rows, latents, activate)
                .map(Some);
        }
        let _ = (slot, selected_rows, latents, activate);
        Ok(None)
    }
}

impl Projector for NemoProjector {
    type Weight = NemoMatrix;

    fn linear(&mut self, weight: &NemoMatrix, x: &[f32]) -> Result<Vec<f32>, EngError> {
        match weight {
            NemoMatrix::Gguf(weight) => {
                #[cfg(all(feature = "native-cuda", target_os = "linux"))]
                if let Some(cuda) = self.cuda.as_mut()
                    && cuda.contains(weight.name())
                {
                    return cuda.linear(weight, x);
                }
                self.gguf
                    .as_mut()
                    .ok_or_else(|| backend_missing("GGUF"))?
                    .linear(weight, x)
            }
            NemoMatrix::Checkpoint(weight) => self
                .checkpoint
                .as_mut()
                .ok_or_else(|| backend_missing("checkpoint"))?
                .linear(weight, x),
        }
    }

    fn expert_linear(
        &mut self,
        _stack: &NemoMatrix,
        _expert: u32,
        _x: &[f32],
    ) -> Result<Vec<f32>, EngError> {
        Err(EngError::BadRequest(
            "dense NemoChonk projections do not have experts".into(),
        ))
    }

    fn rows(&mut self, table: &NemoMatrix, rows: &[u32]) -> Result<Vec<f32>, EngError> {
        match table {
            NemoMatrix::Gguf(table) => self
                .gguf
                .as_mut()
                .ok_or_else(|| backend_missing("GGUF"))?
                .rows(table, rows),
            NemoMatrix::Checkpoint(table) => self
                .checkpoint
                .as_mut()
                .ok_or_else(|| backend_missing("checkpoint"))?
                .rows(table, rows),
        }
    }
}

#[cfg(all(feature = "native-cuda", target_os = "linux"))]
mod cuda_state {
    use std::collections::BTreeMap;

    use super::*;
    use super::{CUDA_HOST_STAGING_RESERVE, cuda_demand_geometry};
    use crate::{
        expert_tier::{
            CudaBankLease, CudaStreamBanks, ExpertId, ExpertPayload, ExpertPayloadSource,
            ExpertPayloadView, GpuExpertStore, GpuLayerPlan, Placement, Residency,
            place_gpu_layers, vram_headroom_for_total,
        },
        family::expert_bank::pinned_region::read_pinned_buf,
        family::mem::{HostFacts, HostMemory},
        family::project::Projector,
        family::project::cuda::{CudaProjector, CudaWeight, CudaWeights, LoadOptions, Reserve},
        kernels::cuda::{
            CudaContext, DeviceBuffer, DeviceStream, PinnedBuf,
            resident::dense_gemv::{DenseDtype, DenseGemvCall, DenseGemvShape},
        },
        weights::{GgufType, page_cache},
    };

    /// Bytes read per pinned-layer allocation step, matching the shared pinned readers.
    const PINNED_FILL_CHUNK: usize = 64 << 20;

    struct PrefetchedPart {
        key: (ExpertId, usize),
        range: std::ops::Range<usize>,
    }

    /// One non-resident MoE layer whose two expert stacks are page-locked in host RAM. A
    /// staging refill copies the picked slices out of these buffers instead of reading the
    /// model file.
    struct PinnedLayer {
        parts: [PinnedBuf; 2],
    }

    /// The GGUF expert source of the shared CUDA stream transport. A staging refill asks for
    /// all picked experts, which copies them from the host-pinned layer when the host budget
    /// holds it, or reads their slices in file order into one bounded host buffer before the
    /// shared transport packs them into its pinned bank.
    struct GgufNemoSource {
        gguf: Arc<GgufWeights>,
        index: GgufExpertIndex,
        shapes: [[u32; 2]; 2],
        part_bytes: [usize; 2],
        prefetched: Vec<PrefetchedPart>,
        prefetch_buf: Vec<u8>,
        pinned_layers: BTreeMap<u32, PinnedLayer>,
    }

    impl GgufNemoSource {
        fn new(
            gguf: Arc<GgufWeights>,
            index: GgufExpertIndex,
            expert_ff: usize,
            latent: usize,
        ) -> Result<Self, EngError> {
            let shape = |rows: usize, cols: usize| -> Result<[u32; 2], EngError> {
                Ok([
                    u32::try_from(rows).map_err(|_| {
                        EngError::MemoryPlan("nemochonk cuda: expert shape overflow".into())
                    })?,
                    u32::try_from(cols).map_err(|_| {
                        EngError::MemoryPlan("nemochonk cuda: expert shape overflow".into())
                    })?,
                ])
            };
            Ok(Self {
                gguf,
                index,
                shapes: [shape(expert_ff, latent)?, shape(latent, expert_ff)?],
                part_bytes: [
                    mxfp4_slice_bytes(expert_ff, latent, latent, "ffn_up_exps")?,
                    mxfp4_slice_bytes(latent, expert_ff, expert_ff, "ffn_down_exps")?,
                ],
                prefetched: Vec::new(),
                prefetch_buf: Vec::new(),
                pinned_layers: BTreeMap::new(),
            })
        }

        /// Pins the two whole expert stacks of `layer` in host RAM through the shared pinned
        /// reader, then drops the layer's page cache so it is resident only once.
        fn pin_layer(&mut self, ctx: &CudaContext, layer: u32) -> Result<PinnedLayer, EngError> {
            let first = ExpertId { layer, expert: 0 };
            let (up_name, down_name) = {
                let up = self.slice(first, 0)?;
                let down = self.slice(first, 1)?;
                (up.name.to_owned(), down.name.to_owned())
            };
            let experts = self.index.experts();
            let stack_bytes = |part: usize| -> Result<usize, EngError> {
                self.part_bytes[part].checked_mul(experts).ok_or_else(|| {
                    EngError::MemoryPlan("nemochonk cuda: pinned layer size overflow".into())
                })
            };
            let up_bytes = stack_bytes(0)?;
            let down_bytes = stack_bytes(1)?;
            let label = "NemoChonk CUDA pinned experts";
            let up = read_pinned_buf(ctx, up_bytes, PINNED_FILL_CHUNK, label, |offset, data| {
                self.gguf.read_range(&up_name, offset, data)
            })?;
            let down =
                read_pinned_buf(ctx, down_bytes, PINNED_FILL_CHUNK, label, |offset, data| {
                    self.gguf.read_range(&down_name, offset, data)
                })?;
            self.release_layer(layer)?;
            Ok(PinnedLayer { parts: [up, down] })
        }

        /// Places the non-resident layers in host RAM or on disk through the shared layer
        /// planner, largest layers first against the admitted host budget, and pins the
        /// selected layers.
        fn pin_layers(
            &mut self,
            ctx: &CudaContext,
            cold_layers: &[u32],
            layer_bytes: u64,
            host_spare: u64,
        ) -> Result<(usize, u64), EngError> {
            let planned = choose_host_pinned_layers(cold_layers, layer_bytes, host_spare)?;
            let mut pinned_count = 0usize;
            let mut pinned_bytes = 0u64;
            for &layer in &planned {
                match self.pin_layer(ctx, layer) {
                    Ok(host) => {
                        pinned_bytes = pinned_bytes.checked_add(layer_bytes).ok_or_else(|| {
                            EngError::MemoryPlan("nemochonk cuda: pinned bytes overflow".into())
                        })?;
                        self.pinned_layers.insert(layer, host);
                        pinned_count += 1;
                    }
                    Err(error @ EngError::MemoryPlan(_)) => {
                        tracing::warn!(
                            layer,
                            pinned_count,
                            error = %error.describe(),
                            "nemochonk cuda: stopping host-RAM pinning after budget change; remaining layers stream from disk"
                        );
                        break;
                    }
                    Err(error) => return Err(error),
                }
            }
            Ok((pinned_count, pinned_bytes))
        }

        fn slice(&self, id: ExpertId, part: usize) -> Result<ExpertSlice<'_>, EngError> {
            if part >= 2 {
                return Err(EngError::BadRequest(format!(
                    "nemochonk expert source: part {part} is not up or down"
                )));
            }
            let slices = self
                .index
                .slices(id.layer as usize, id.expert as usize)
                .map_err(|error| {
                    EngError::BadRequest(format!("nemochonk expert source: {error}"))
                })?;
            let slice = if part == 0 { slices.up } else { slices.down };
            if slice.ty != GgufType::Mxfp4 {
                return Err(EngError::Checkpoint(format!(
                    "nemochonk expert source: tensor {} is {}, expected MXFP4",
                    slice.name,
                    slice.ty.name()
                )));
            }
            let expected = u64::try_from(self.part_bytes[part])
                .map_err(|_| EngError::MemoryPlan("nemochonk cuda: slice overflow".into()))?;
            let found = slice
                .file_range
                .end
                .checked_sub(slice.file_range.start)
                .ok_or_else(|| {
                    EngError::Checkpoint(format!(
                        "nemochonk expert source: tensor {} slice range is reversed",
                        slice.name
                    ))
                })?;
            if found != expected {
                return Err(EngError::Checkpoint(format!(
                    "nemochonk expert source: tensor {} slice is {found} bytes, expected {expected}",
                    slice.name
                )));
            }
            Ok(slice)
        }
    }

    impl ExpertPayloadSource for GgufNemoSource {
        fn parts(&self) -> usize {
            2
        }

        fn payload(&mut self, id: ExpertId, part: usize) -> Result<ExpertPayload, EngError> {
            let slice = self.slice(id, part)?;
            let len = self.part_bytes[part];
            let mut data = Vec::new();
            data.try_reserve_exact(len).map_err(|error| {
                EngError::MemoryPlan(format!(
                    "nemochonk cuda: expert payload of {len} bytes: {error}"
                ))
            })?;
            data.resize(len, 0);
            self.gguf
                .read_file_ranges(&mut [(slice.shard, slice.file_range.start, &mut data)])?;
            Ok(ExpertPayload {
                data,
                scales: Vec::new(),
                tensor_scale: 1.0,
                shape: self.shapes[part],
            })
        }

        fn with_payload<R>(
            &mut self,
            id: ExpertId,
            part: usize,
            consume: impl FnOnce(ExpertPayloadView<'_>) -> Result<R, EngError>,
        ) -> Result<R, EngError> {
            if let Some(entry) = self.prefetched.iter().find(|entry| entry.key == (id, part)) {
                let view = ExpertPayloadView {
                    data: &self.prefetch_buf[entry.range.clone()],
                    scales: &[],
                    tensor_scale: 1.0,
                    shape: self.shapes[part],
                };
                return consume(view);
            }
            let payload = self.payload(id, part)?;
            consume(payload.as_view())
        }

        fn prefetch_experts(&mut self, ids: &[ExpertId]) -> Result<(), EngError> {
            self.prefetched.clear();
            if ids.is_empty() {
                self.prefetch_buf.clear();
                return Ok(());
            }
            struct Entry {
                shard: usize,
                start: u64,
                tensor_offset: u64,
                id: ExpertId,
                part: usize,
                len: usize,
            }
            let mut entries = Vec::new();
            entries
                .try_reserve_exact(ids.len().saturating_mul(2))
                .map_err(|error| {
                    EngError::MemoryPlan(format!("nemochonk cuda: expert prefetch: {error}"))
                })?;
            for &id in ids {
                for (part, len) in self.part_bytes.into_iter().enumerate() {
                    let slice = self.slice(id, part)?;
                    entries.push(Entry {
                        shard: slice.shard,
                        start: slice.file_range.start,
                        tensor_offset: slice.tensor_offset,
                        id,
                        part,
                        len,
                    });
                }
            }
            entries.sort_unstable_by_key(|entry| (entry.shard, entry.start));
            let total = entries
                .iter()
                .try_fold(0usize, |sum, entry| sum.checked_add(entry.len))
                .ok_or_else(|| EngError::MemoryPlan("nemochonk cuda: prefetch overflow".into()))?;
            let mut buffer = std::mem::take(&mut self.prefetch_buf);
            buffer.clear();
            buffer.try_reserve_exact(total).map_err(|error| {
                EngError::MemoryPlan(format!("nemochonk cuda: expert prefetch buffer: {error}"))
            })?;
            buffer.resize(total, 0);
            let mut reads: Vec<(usize, u64, &mut [u8])> = Vec::with_capacity(entries.len());
            let mut ranges = Vec::with_capacity(entries.len());
            let mut rest = buffer.as_mut_slice();
            let mut offset = 0usize;
            let mut pinned_error: Option<EngError> = None;
            for entry in &entries {
                let (head, tail) = rest.split_at_mut(entry.len);
                if let Some(pinned) = self.pinned_layers.get(&entry.id.layer) {
                    let at = match usize::try_from(entry.tensor_offset) {
                        Ok(at) => at,
                        Err(_) => {
                            pinned_error = Some(EngError::MemoryPlan(
                                "nemochonk cuda: pinned expert offset overflow".into(),
                            ));
                            break;
                        }
                    };
                    if let Err(error) = pinned.parts[entry.part].read(at, head) {
                        pinned_error = Some(error);
                        break;
                    }
                } else {
                    reads.push((entry.shard, entry.start, head));
                }
                let end = offset + entry.len;
                ranges.push(PrefetchedPart {
                    key: (entry.id, entry.part),
                    range: offset..end,
                });
                offset = end;
                rest = tail;
            }
            if let Some(error) = pinned_error {
                drop(reads);
                self.prefetch_buf = buffer;
                return Err(error);
            }
            let read_result = if reads.is_empty() {
                Ok(())
            } else {
                self.gguf.read_file_ranges(&mut reads)
            };
            drop(reads);
            self.prefetch_buf = buffer;
            read_result?;
            self.prefetched = ranges;
            Ok(())
        }

        fn release_layer(&mut self, layer: u32) -> Result<(), EngError> {
            let experts = self.index.experts();
            if experts == 0 {
                return Ok(());
            }
            let first = self.index.slices(layer as usize, 0).map_err(|error| {
                EngError::Checkpoint(format!("nemochonk expert release: {error}"))
            })?;
            let last = self
                .index
                .slices(layer as usize, experts - 1)
                .map_err(|error| {
                    EngError::Checkpoint(format!("nemochonk expert release: {error}"))
                })?;
            let files = self.gguf.files();
            for (first, last) in [(&first.up, &last.up), (&first.down, &last.down)] {
                if first.shard == last.shard && last.file_range.end > first.file_range.start {
                    let len = last.file_range.end.saturating_sub(first.file_range.start);
                    if len > 0 {
                        page_cache::drop_file_range(
                            &files[first.shard],
                            first.file_range.start,
                            len,
                        )
                        .map_err(|error| {
                            EngError::Checkpoint(format!(
                                "nemochonk expert page-cache release: {error}"
                            ))
                        })?;
                    }
                }
            }
            Ok(())
        }

        fn release_experts(&mut self, _ids: &[ExpertId]) -> Result<(), EngError> {
            // The prefetched bytes were copied into the shared pinned bank. Clear the
            // temporary copy; host-pinned layer buffers remain in their own tier.
            self.prefetched.clear();
            self.prefetch_buf.clear();
            Ok(())
        }
    }

    struct ResidentStore<'a> {
        ctx: &'a CudaContext,
        experts: usize,
        part_bytes: [usize; 2],
        banks: &'a mut BTreeMap<u32, [Option<DeviceBuffer>; 2]>,
    }

    impl GpuExpertStore for ResidentStore<'_> {
        fn upload(
            &mut self,
            id: ExpertId,
            part: usize,
            payload: &ExpertPayload,
        ) -> Result<(), EngError> {
            let expected = self.part_bytes.get(part).copied().ok_or_else(|| {
                EngError::BadRequest("nemochonk resident store: unknown expert part".into())
            })?;
            if payload.data.len() != expected || !payload.scales.is_empty() {
                return Err(EngError::Checkpoint(format!(
                    "nemochonk resident store: expert {} part {part} is {} bytes with {} scale bytes, \
                     expected {expected} MXFP4 bytes",
                    id.expert,
                    payload.data.len(),
                    payload.scales.len()
                )));
            }
            if id.expert as usize >= self.experts {
                return Err(EngError::BadRequest(format!(
                    "nemochonk resident store: expert {} is outside 0..{}",
                    id.expert, self.experts
                )));
            }
            let slot = self
                .banks
                .entry(id.layer)
                .or_default()
                .get_mut(part)
                .ok_or_else(|| {
                    EngError::BadRequest("nemochonk resident store: unknown expert part".into())
                })?;
            if slot.is_none() {
                let bytes = expected.checked_mul(self.experts).ok_or_else(|| {
                    EngError::MemoryPlan("nemochonk resident store: bank size overflow".into())
                })?;
                *slot = Some(self.ctx.allocate(bytes)?);
            }
            let bank = slot.as_ref().expect("allocated resident bank");
            self.ctx
                .upload_at(bank, id.expert as usize * expected, &payload.data)
        }

        fn free_bytes(&self) -> Result<u64, EngError> {
            Ok(self.ctx.memory_info()?.free as u64)
        }

        fn headroom_bytes(&self) -> Result<u64, EngError> {
            Ok(vram_headroom_for_total(
                self.ctx.memory_info()?.total as u64,
            ))
        }

        fn reserved_bytes(&self) -> u64 {
            0
        }

        fn finish_placement(&mut self, _free_bytes: u64) -> Result<(), EngError> {
            Ok(())
        }
    }

    pub(super) struct NemoCuda {
        dense: CudaProjector,
        weights: CudaWeights,
        source: GgufNemoSource,
        stream: DeviceStream,
        x_buf: DeviceBuffer,
        y_buf: DeviceBuffer,
        part_bytes: [usize; 2],
        expert_ff: usize,
        latent: usize,
        top_k: usize,
        residency: Residency,
        resident: BTreeMap<u32, [Option<DeviceBuffer>; 2]>,
        banks: CudaStreamBanks,
    }

    impl NemoCuda {
        #[allow(clippy::too_many_arguments)]
        pub(super) fn new(
            gguf: Arc<GgufWeights>,
            index: GgufExpertIndex,
            dense_names: Vec<String>,
            expert_ff: usize,
            latent: usize,
            experts: usize,
            top_k: usize,
            state_bytes: u64,
        ) -> Result<Self, EngError> {
            require_discrete_cuda_host(crate::family::mem::is_integrated_uma_host())?;
            if dense_names.is_empty()
                || expert_ff == 0
                || latent == 0
                || experts == 0
                || top_k == 0
                || top_k > experts
                || index.layers() == 0
                || index.experts() != experts
            {
                return Err(EngError::BadRequest(
                    "nemochonk cuda: invalid dense or expert geometry".into(),
                ));
            }
            let cuda = cuda_demand_geometry(index.layers(), expert_ff, latent, experts, top_k)?;
            let part_bytes = cuda.part_bytes;
            let scratch_bytes = usize::try_from(cuda.scratch_bytes).map_err(|_| {
                EngError::MemoryPlan("nemochonk cuda: scratch byte overflow".into())
            })?;
            let plan = cuda.bank_plan;
            let layer_bytes = cuda.layer_bytes;
            let dense = CudaProjector::new()?;
            let context = dense.context();
            let headroom = vram_headroom_for_total(context.memory_info()?.total as u64);
            let names: Vec<&str> = dense_names.iter().map(String::as_str).collect();
            let options = LoadOptions {
                reserve: Reserve {
                    kv_cache: 0,
                    work: 0,
                    headroom,
                },
                ..LoadOptions::default()
            };
            let weights = dense.load(&gguf, &names, options)?;
            let stream = context.stream()?;
            let x_buf = context.allocate(scratch_bytes)?;
            let y_buf = context.allocate(scratch_bytes)?;
            let banks = CudaStreamBanks::new(context, plan)?;
            let mut source = GgufNemoSource::new(gguf, index, expert_ff, latent)?;
            let mut resident: BTreeMap<u32, [Option<DeviceBuffer>; 2]> = BTreeMap::new();
            let mut store = ResidentStore {
                ctx: context,
                experts,
                part_bytes,
                banks: &mut resident,
            };
            let moe_layers: Vec<u32> = (0..u32::try_from(cuda.moe_layers).map_err(|_| {
                EngError::BadRequest("nemochonk cuda: MoE layer count overflow".into())
            })?)
                .collect();
            let residency = place_gpu_layers(
                GpuLayerPlan::Auto,
                &moe_layers,
                u32::try_from(experts).map_err(|_| {
                    EngError::BadRequest("nemochonk cuda: expert count overflow".into())
                })?,
                layer_bytes,
                &mut store,
                &mut source,
            )?;
            let cold_layers: Vec<u32> = moe_layers
                .iter()
                .copied()
                .filter(|layer| !resident.contains_key(layer))
                .collect();
            let host_spare = match HostFacts::read("NemoChonk CUDA expert tier", "NemoChonk") {
                Ok(facts) => HostMemory::of(&facts)
                    .payload_spare()
                    .saturating_sub(state_bytes)
                    .saturating_sub(plan.host_bytes())
                    .saturating_sub(CUDA_HOST_STAGING_RESERVE),
                Err(error) => {
                    tracing::warn!(
                        error = ?error,
                        "nemochonk cuda: host memory is unreadable; non-resident layers are read from disk"
                    );
                    0
                }
            };
            let (pinned, pinned_bytes) =
                source.pin_layers(context, &cold_layers, layer_bytes, host_spare)?;
            eprintln!(
                "nemochonk cuda: {} of {} MoE layers resident in VRAM; {} non-resident layers stream through shared banks ({} pinned in host RAM, {} read from disk per token, {} MiB pinned)",
                resident.len(),
                moe_layers.len(),
                cold_layers.len(),
                pinned,
                cold_layers.len().saturating_sub(pinned),
                pinned_bytes >> 20
            );
            Ok(Self {
                dense,
                weights,
                source,
                stream,
                x_buf,
                y_buf,
                part_bytes,
                expert_ff,
                latent,
                top_k,
                residency,
                resident,
                banks,
            })
        }

        pub(super) fn contains(&self, name: &str) -> bool {
            self.weights.get(name).is_some()
        }

        pub(super) fn linear(
            &mut self,
            matrix: &GgufMatrix,
            x: &[f32],
        ) -> Result<Vec<f32>, EngError> {
            let Self { dense, weights, .. } = self;
            let Some(weight) = weights.get(matrix.name()) else {
                return Err(EngError::Checkpoint(format!(
                    "nemochonk cuda: tensor {} was not uploaded as a dense matrix",
                    matrix.name()
                )));
            };
            match weight {
                CudaWeight::Raw {
                    ty: GgufType::F32, ..
                } => dense.linear_f32_raw(weight, x),
                _ => Projector::linear(dense, weight, x),
            }
        }

        pub(super) fn moe_routed<F: FnMut(&mut [f32])>(
            &mut self,
            slot: usize,
            selected: &[(usize, f32)],
            latent: &[f32],
            mut activate: F,
        ) -> Result<Vec<f32>, EngError> {
            let experts = self.source.index.experts();
            if slot >= self.source.index.layers() {
                return Err(EngError::BadRequest(format!(
                    "nemochonk cuda: MoE slot {slot} is outside {}",
                    self.source.index.layers()
                )));
            }
            if latent.len() != self.latent {
                return Err(EngError::BadRequest(format!(
                    "nemochonk cuda: routed MOE takes {} latent values, got {}",
                    self.latent,
                    latent.len()
                )));
            }
            let count = selected.len();
            if count > self.top_k {
                return Err(EngError::BadRequest(format!(
                    "nemochonk cuda: routed MOE takes at most {} experts, got {count}",
                    self.top_k
                )));
            }
            for &(expert, weight) in selected {
                if expert >= experts {
                    return Err(EngError::BadRequest(format!(
                        "nemochonk cuda: selected expert {expert} is outside 0..{experts}"
                    )));
                }
                if !weight.is_finite() {
                    return Err(EngError::BadRequest(
                        "nemochonk cuda: routed expert weight is not finite".into(),
                    ));
                }
            }
            if count == 0 {
                return Ok(vec![0.0; self.latent]);
            }
            let cold_ids: Vec<ExpertId> = selected
                .iter()
                .filter_map(|&(expert, _)| {
                    let id = ExpertId {
                        layer: slot as u32,
                        expert: expert as u32,
                    };
                    (self.residency.placement(id) != Placement::Gpu).then_some(id)
                })
                .collect();
            let Self {
                dense,
                source,
                stream,
                x_buf,
                y_buf,
                part_bytes,
                expert_ff,
                latent: latent_dim,
                residency,
                resident,
                banks,
                ..
            } = self;
            let context = dense.context();
            let lease = if cold_ids.is_empty() {
                None
            } else {
                let (bank, _) = banks.slots_mut();
                bank.stage_demand(context, source, &cold_ids)?
            };
            let mut up_host = vec![0u8; count * *expert_ff * 4];
            let mut down_host = vec![0u8; count * *latent_dim * 4];
            {
                let compute = lease
                    .as_ref()
                    .map(CudaBankLease::stream)
                    .unwrap_or(&*stream);
                let mut latent_bytes = Vec::with_capacity(latent.len() * 4);
                for &value in latent {
                    latent_bytes.extend_from_slice(&value.to_le_bytes());
                }
                context.upload_at(x_buf, 0, &latent_bytes)?;
                let mut up_calls = Vec::with_capacity(count);
                for (row, &(expert, _)) in selected.iter().enumerate() {
                    let id = ExpertId {
                        layer: slot as u32,
                        expert: expert as u32,
                    };
                    let weight = if residency.placement(id) == Placement::Gpu {
                        let bank = resident
                            .get(&(slot as u32))
                            .and_then(|parts| parts[0].as_ref())
                            .ok_or_else(|| {
                                EngError::Checkpoint(format!(
                                    "nemochonk cuda: resident expert {expert} of slot {slot} has no up bank"
                                ))
                            })?;
                        bank.range(expert * part_bytes[0], part_bytes[0])?
                    } else {
                        let lease = lease.as_ref().ok_or_else(|| {
                            EngError::Checkpoint(
                                "nemochonk cuda: cold expert had no stream lease".into(),
                            )
                        })?;
                        lease.part(id, 0)?.data
                    };
                    up_calls.push(DenseGemvCall {
                        shape: DenseGemvShape::packed(1, *expert_ff, *latent_dim),
                        dtype: DenseDtype::PackedGguf(GgufType::Mxfp4),
                        w: weight,
                        x: x_buf.range(0, *latent_dim * 4)?,
                        y: y_buf.range(row * *expert_ff * 4, *expert_ff * 4)?,
                    });
                }
                context.dense_gemv_group(compute, &up_calls)?;
                compute.synchronize()?;
                context.download_range(y_buf.range(0, up_host.len())?, &mut up_host)?;
                let mut activated = Vec::with_capacity(count * *expert_ff * 4);
                for row in 0..count {
                    let start = row * *expert_ff * 4;
                    let chunk = &up_host[start..start + *expert_ff * 4];
                    let mut values: Vec<f32> = chunk
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|word| f32::from_le_bytes(*word))
                        .collect();
                    activate(&mut values);
                    for value in values {
                        activated.extend_from_slice(&value.to_le_bytes());
                    }
                }
                context.upload_at(x_buf, 0, &activated)?;
                let mut down_calls = Vec::with_capacity(count);
                for (row, &(expert, _)) in selected.iter().enumerate() {
                    let id = ExpertId {
                        layer: slot as u32,
                        expert: expert as u32,
                    };
                    let weight = if residency.placement(id) == Placement::Gpu {
                        let bank = resident
                            .get(&(slot as u32))
                            .and_then(|parts| parts[1].as_ref())
                            .ok_or_else(|| {
                                EngError::Checkpoint(format!(
                                    "nemochonk cuda: resident expert {expert} of slot {slot} has no down bank"
                                ))
                            })?;
                        bank.range(expert * part_bytes[1], part_bytes[1])?
                    } else {
                        let lease = lease.as_ref().ok_or_else(|| {
                            EngError::Checkpoint(
                                "nemochonk cuda: cold expert had no stream lease".into(),
                            )
                        })?;
                        lease.part(id, 1)?.data
                    };
                    down_calls.push(DenseGemvCall {
                        shape: DenseGemvShape::packed(1, *latent_dim, *expert_ff),
                        dtype: DenseDtype::PackedGguf(GgufType::Mxfp4),
                        w: weight,
                        x: x_buf.range(row * *expert_ff * 4, *expert_ff * 4)?,
                        y: y_buf.range(row * *latent_dim * 4, *latent_dim * 4)?,
                    });
                }
                context.dense_gemv_group(compute, &down_calls)?;
                compute.synchronize()?;
                context.download_range(y_buf.range(0, down_host.len())?, &mut down_host)?;
            }
            if let Some(lease) = lease {
                lease.finish()?;
            }
            let mut routed = vec![0.0f32; *latent_dim];
            for (row, &(_, weight)) in selected.iter().enumerate() {
                let start = row * *latent_dim * 4;
                for (index, word) in down_host[start..start + *latent_dim * 4]
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .enumerate()
                {
                    routed[index] += weight * f32::from_le_bytes(*word);
                }
            }
            Ok(routed)
        }

        /// Runs routed MXFP4 experts for a chunk of rows at MoE `slot`, staging each
        /// unique cold expert at most once per bank batch and reducing each row in
        /// its original selection order for exact parity with [`Self::moe_routed`].
        pub(super) fn moe_routed_batch<F: FnMut(&mut [f32])>(
            &mut self,
            slot: usize,
            selected_rows: &[Vec<(usize, f32)>],
            latents: &[Vec<f32>],
            mut activate: F,
        ) -> Result<Vec<Vec<f32>>, EngError> {
            let num_rows = selected_rows.len();
            if num_rows != latents.len() {
                return Err(EngError::BadRequest(format!(
                    "nemochonk cuda: moe_routed_batch got {num_rows} selections and {} latents",
                    latents.len()
                )));
            }
            if num_rows == 0 {
                return Ok(Vec::new());
            }
            if num_rows == 1 {
                return Ok(vec![self.moe_routed(
                    slot,
                    &selected_rows[0],
                    &latents[0],
                    activate,
                )?]);
            }
            let experts = self.source.index.experts();
            if slot >= self.source.index.layers() {
                return Err(EngError::BadRequest(format!(
                    "nemochonk cuda: MoE slot {slot} is outside {}",
                    self.source.index.layers()
                )));
            }
            for (row_idx, (selected, latent)) in
                selected_rows.iter().zip(latents.iter()).enumerate()
            {
                if latent.len() != self.latent {
                    return Err(EngError::BadRequest(format!(
                        "nemochonk cuda: row {row_idx} routed MOE takes {} latent values, got {}",
                        self.latent,
                        latent.len()
                    )));
                }
                if selected.len() > self.top_k {
                    return Err(EngError::BadRequest(format!(
                        "nemochonk cuda: row {row_idx} routed MOE takes at most {} experts, got {}",
                        self.top_k,
                        selected.len()
                    )));
                }
                for &(expert, weight) in selected {
                    if expert >= experts {
                        return Err(EngError::BadRequest(format!(
                            "nemochonk cuda: selected expert {expert} is outside 0..{experts}"
                        )));
                    }
                    if !weight.is_finite() {
                        return Err(EngError::BadRequest(
                            "nemochonk cuda: routed expert weight is not finite".into(),
                        ));
                    }
                }
            }

            let mut resident_items: Vec<(usize, usize, usize)> = Vec::new();
            let mut cold_map: BTreeMap<u32, Vec<(usize, usize)>> = BTreeMap::new();
            let mut down_parts: Vec<Vec<Option<Vec<f32>>>> = selected_rows
                .iter()
                .map(|sel| vec![None; sel.len()])
                .collect();

            for (row_idx, selected) in selected_rows.iter().enumerate() {
                for (sel_idx, &(expert, _)) in selected.iter().enumerate() {
                    let id = ExpertId {
                        layer: slot as u32,
                        expert: expert as u32,
                    };
                    if self.residency.placement(id) == Placement::Gpu {
                        resident_items.push((row_idx, sel_idx, expert));
                    } else {
                        cold_map
                            .entry(expert as u32)
                            .or_default()
                            .push((row_idx, sel_idx));
                    }
                }
            }

            let Self {
                dense,
                source,
                stream,
                x_buf,
                y_buf,
                part_bytes,
                expert_ff,
                latent: latent_dim,
                top_k,
                resident,
                banks,
                ..
            } = self;
            let context = dense.context();
            let chunk_cap = (*top_k).max(1);

            let run_work_chunk = |compute: &DeviceStream,
                                  lease: Option<&CudaBankLease<'_>>,
                                  items: &[(usize, usize, usize)],
                                  down_parts: &mut [Vec<Option<Vec<f32>>>],
                                  activate: &mut F|
             -> Result<(), EngError> {
                let count = items.len();
                if count == 0 {
                    return Ok(());
                }
                let mut x_up = Vec::with_capacity(count * *latent_dim * 4);
                for &(row_idx, _, _) in items {
                    for &value in &latents[row_idx] {
                        x_up.extend_from_slice(&value.to_le_bytes());
                    }
                }
                context.upload_at(x_buf, 0, &x_up)?;
                let mut up_calls = Vec::with_capacity(count);
                for (item_idx, &(_, _, expert)) in items.iter().enumerate() {
                    let id = ExpertId {
                        layer: slot as u32,
                        expert: expert as u32,
                    };
                    let weight = if let Some(lease) = lease {
                        lease.part(id, 0)?.data
                    } else {
                        let bank = resident
                            .get(&(slot as u32))
                            .and_then(|parts| parts[0].as_ref())
                            .ok_or_else(|| {
                                EngError::Checkpoint(format!(
                                    "nemochonk cuda: resident expert {expert} of slot {slot} has no up bank"
                                ))
                            })?;
                        bank.range(expert * part_bytes[0], part_bytes[0])?
                    };
                    up_calls.push(DenseGemvCall {
                        shape: DenseGemvShape::packed(1, *expert_ff, *latent_dim),
                        dtype: DenseDtype::PackedGguf(GgufType::Mxfp4),
                        w: weight,
                        x: x_buf.range(item_idx * *latent_dim * 4, *latent_dim * 4)?,
                        y: y_buf.range(item_idx * *expert_ff * 4, *expert_ff * 4)?,
                    });
                }
                context.dense_gemv_group(compute, &up_calls)?;
                compute.synchronize()?;
                let mut up_host = vec![0u8; count * *expert_ff * 4];
                context.download_range(y_buf.range(0, up_host.len())?, &mut up_host)?;
                let mut activated = Vec::with_capacity(count * *expert_ff * 4);
                for item_idx in 0..count {
                    let start = item_idx * *expert_ff * 4;
                    let mut values: Vec<f32> = up_host[start..start + *expert_ff * 4]
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|word| f32::from_le_bytes(*word))
                        .collect();
                    activate(&mut values);
                    for value in values {
                        activated.extend_from_slice(&value.to_le_bytes());
                    }
                }
                context.upload_at(x_buf, 0, &activated)?;
                let mut down_calls = Vec::with_capacity(count);
                for (item_idx, &(_, _, expert)) in items.iter().enumerate() {
                    let id = ExpertId {
                        layer: slot as u32,
                        expert: expert as u32,
                    };
                    let weight = if let Some(lease) = lease {
                        lease.part(id, 1)?.data
                    } else {
                        let bank = resident
                            .get(&(slot as u32))
                            .and_then(|parts| parts[1].as_ref())
                            .ok_or_else(|| {
                                EngError::Checkpoint(format!(
                                    "nemochonk cuda: resident expert {expert} of slot {slot} has no down bank"
                                ))
                            })?;
                        bank.range(expert * part_bytes[1], part_bytes[1])?
                    };
                    down_calls.push(DenseGemvCall {
                        shape: DenseGemvShape::packed(1, *latent_dim, *expert_ff),
                        dtype: DenseDtype::PackedGguf(GgufType::Mxfp4),
                        w: weight,
                        x: x_buf.range(item_idx * *expert_ff * 4, *expert_ff * 4)?,
                        y: y_buf.range(item_idx * *latent_dim * 4, *latent_dim * 4)?,
                    });
                }
                context.dense_gemv_group(compute, &down_calls)?;
                compute.synchronize()?;
                let mut down_host = vec![0u8; count * *latent_dim * 4];
                context.download_range(y_buf.range(0, down_host.len())?, &mut down_host)?;
                for (item_idx, &(row_idx, sel_idx, _)) in items.iter().enumerate() {
                    let start = item_idx * *latent_dim * 4;
                    let values: Vec<f32> = down_host[start..start + *latent_dim * 4]
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|word| f32::from_le_bytes(*word))
                        .collect();
                    down_parts[row_idx][sel_idx] = Some(values);
                }
                Ok(())
            };

            for chunk in resident_items.chunks(chunk_cap) {
                run_work_chunk(stream, None, chunk, &mut down_parts, &mut activate)?;
            }

            let cold_experts: Vec<u32> = cold_map.keys().copied().collect();
            for expert_chunk in cold_experts.chunks(chunk_cap) {
                let cold_ids: Vec<ExpertId> = expert_chunk
                    .iter()
                    .map(|&expert| ExpertId {
                        layer: slot as u32,
                        expert,
                    })
                    .collect();
                let (bank, _) = banks.slots_mut();
                let lease = bank.stage_demand(context, source, &cold_ids)?;
                let mut items: Vec<(usize, usize, usize)> = Vec::new();
                for &expert in expert_chunk {
                    if let Some(uses) = cold_map.get(&expert) {
                        for &(row_idx, sel_idx) in uses {
                            items.push((row_idx, sel_idx, expert as usize));
                        }
                    }
                }
                let run_result: Result<(), EngError> = (|| {
                    let compute = lease
                        .as_ref()
                        .map(CudaBankLease::stream)
                        .unwrap_or(&*stream);
                    for chunk in items.chunks(chunk_cap) {
                        run_work_chunk(
                            compute,
                            lease.as_ref(),
                            chunk,
                            &mut down_parts,
                            &mut activate,
                        )?;
                    }
                    Ok(())
                })();
                let finish_result = match lease {
                    Some(lease) => lease.finish(),
                    None => Ok(()),
                };
                run_result?;
                finish_result?;
            }

            let mut outputs = Vec::with_capacity(num_rows);
            for (row_idx, selected) in selected_rows.iter().enumerate() {
                let mut routed = vec![0.0f32; *latent_dim];
                for (sel_idx, &(_, weight)) in selected.iter().enumerate() {
                    let values = down_parts[row_idx][sel_idx].as_deref().ok_or_else(|| {
                        EngError::Checkpoint(format!(
                            "nemochonk cuda: missing routed expert output for row {row_idx} slot {slot}"
                        ))
                    })?;
                    for (acc, &value) in routed.iter_mut().zip(values) {
                        *acc += weight * value;
                    }
                }
                outputs.push(routed);
            }
            Ok(outputs)
        }
    }
}

#[cfg(all(feature = "native-cuda", target_os = "linux"))]
use cuda_state::NemoCuda;

fn backend_missing(name: &str) -> EngError {
    EngError::Checkpoint(format!(
        "nemochonk: {name} matrix used with a projector of another backend"
    ))
}

#[cfg(all(test, feature = "native-cuda", target_os = "linux"))]
mod tests {
    use super::{choose_host_pinned_layers, mxfp4_slice_bytes};

    #[test]
    fn host_pinned_layers_follow_the_shared_rung_and_host_budget() {
        let ring = 64 << 20;
        let layer = 1000u64;
        let cold: Vec<u32> = (0..19).collect();
        let pinned = choose_host_pinned_layers(&cold, layer, ring + 3 * layer).unwrap();
        assert_eq!(pinned, vec![0, 1, 2]);
        assert!(
            choose_host_pinned_layers(&cold, layer, ring)
                .unwrap()
                .is_empty()
        );
        assert_eq!(
            choose_host_pinned_layers(&cold, layer, ring + 19 * layer).unwrap(),
            cold
        );
        // Two cold layers with room for one: only one is pinned, never both.
        assert_eq!(
            choose_host_pinned_layers(&[4, 7], layer, ring + layer).unwrap(),
            vec![4]
        );
        // One cold layer and one host with room.
        assert_eq!(
            choose_host_pinned_layers(&[9], layer, ring + layer).unwrap(),
            vec![9]
        );
        assert!(
            choose_host_pinned_layers(&[9], layer, ring + layer - 1)
                .unwrap()
                .is_empty()
        );
        assert!(
            choose_host_pinned_layers(&[], layer, u64::MAX)
                .unwrap()
                .is_empty()
        );
    }

    fn error<T>(result: Result<T, crate::EngError>) -> String {
        format!("{:?}", result.err().expect("expected an error"))
    }

    #[test]
    fn mxfp4_slice_bytes_checks_geometry_and_overflow() {
        assert_eq!(
            mxfp4_slice_bytes(4096, 768, 768, "up").unwrap(),
            4096 * 24 * 17
        );
        assert_eq!(
            mxfp4_slice_bytes(768, 4096, 4096, "down").unwrap(),
            768 * 128 * 17
        );
        let bad = error(mxfp4_slice_bytes(8, 30, 30, "bad"));
        assert!(
            bad.starts_with("BadRequest") && bad.contains("needs 30 inputs"),
            "{bad}"
        );
        let mismatch = error(mxfp4_slice_bytes(8, 64, 32, "mismatch"));
        assert!(
            mismatch.starts_with("BadRequest") && mismatch.contains("got 32"),
            "{mismatch}"
        );
        let overflow = error(mxfp4_slice_bytes(usize::MAX, 64, 64, "overflow"));
        assert!(
            overflow.starts_with("MemoryPlan") && overflow.contains("slice overflow"),
            "{overflow}"
        );
        let empty = error(mxfp4_slice_bytes(0, 64, 64, "empty"));
        assert!(empty.starts_with("BadRequest"), "{empty}");
        let zero_cols = error(mxfp4_slice_bytes(8, 0, 0, "zero"));
        assert!(zero_cols.starts_with("BadRequest"), "{zero_cols}");
    }
}
