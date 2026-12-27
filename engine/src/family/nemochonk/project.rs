//! Projection wrapper for NemoChonk's two weight backends: GGUF and the
//! consolidated safetensors checkpoint. Forward-step code uses one seam.

use std::sync::{Arc, Mutex};

use crate::{
    EngError,
    family::project::{
        Projector,
        gguf::{GgufMatrix, GgufProjector},
    },
    weights::{ExpertSlice, GgufExpertIndex, GgufHeader, GgufType, GgufWeights, LocatorError},
};

use super::{
    FfnKind, MixerKind,
    checkpoint::CheckpointManifest,
    checkpoint_projector::{CheckpointMatrix, CheckpointProjector, MatrixKind, RowPermutation},
    weights::Geometry,
};

pub(crate) use crate::family::mem::CUDA_HOST_STAGING_RESERVE;

/// Bytes of one MXFP4 expert slice in the GGUF block layout using [`GgufType::Mxfp4`] geometry.
pub(crate) fn mxfp4_slice_bytes(
    rows: usize,
    cols: usize,
    x_len: usize,
    name: &str,
) -> Result<usize, EngError> {
    let block_elems = usize::try_from(GgufType::Mxfp4.block_elems())
        .map_err(|_| EngError::MemoryPlan("nemochonk cuda: block_elems overflow".into()))?;
    let block_bytes = usize::try_from(GgufType::Mxfp4.block_bytes())
        .map_err(|_| EngError::MemoryPlan("nemochonk cuda: block_bytes overflow".into()))?;
    if rows == 0 || cols == 0 || !cols.is_multiple_of(block_elems) || x_len != cols {
        return Err(EngError::BadRequest(format!(
            "nemochonk cuda: expert tensor {name} slice {rows}x{cols} needs {cols} inputs, got {x_len}"
        )));
    }
    let row_bytes = (cols / block_elems)
        .checked_mul(block_bytes)
        .ok_or_else(|| EngError::MemoryPlan("nemochonk cuda: row overflow".into()))?;
    rows.checked_mul(row_bytes)
        .ok_or_else(|| EngError::MemoryPlan("nemochonk cuda: slice overflow".into()))
}

const CUDA_MAX_PIECE: usize = 16;
const CUDA_STAGE_SLOTS: usize = 32;
const CUDA_RING_SLOTS: u64 = 16; // RING_DEPTH (4) * RING_BATCH (4) in UngatedExpertStore
const CUDA_SCRATCH_BASE_BYTES: u64 = 64 << 20;

/// Device- and host-budget arithmetic matching `CudaStep::open` and `UngatedExpertStore`,
/// shared by admission planning so both size the same tiers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct CudaDemandGeometry {
    pub(crate) moe_layers: usize,
    pub(crate) layer_bytes: u64,
    pub(crate) workspace_bytes: u64,
    pub(crate) stage_vram_bytes: u64,
    pub(crate) stage_host_ring_bytes: u64,
}

pub(crate) fn cuda_demand_geometry(
    moe_layers: usize,
    dense_ff: usize,
    vocab: usize,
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
    let up_bytes = mxfp4_slice_bytes(expert_ff, latent, latent, "ffn_up_exps")? as u64;
    let down_bytes = mxfp4_slice_bytes(latent, expert_ff, expert_ff, "ffn_down_exps")? as u64;
    let pair_bytes = up_bytes
        .checked_add(down_bytes)
        .ok_or_else(|| EngError::MemoryPlan("nemochonk cuda: expert pair size overflow".into()))?;
    let layer_bytes = pair_bytes.checked_mul(experts as u64).ok_or_else(|| {
        EngError::MemoryPlan("nemochonk cuda: resident layer size overflow".into())
    })?;
    let stage_slots = CUDA_STAGE_SLOTS.min(experts).max(top_k) as u64;
    let stage_vram_bytes = pair_bytes
        .checked_mul(2)
        .and_then(|v| v.checked_mul(stage_slots))
        .ok_or_else(|| EngError::MemoryPlan("nemochonk cuda: staging VRAM overflow".into()))?;
    let stage_host_ring_bytes = up_bytes
        .max(down_bytes)
        .checked_mul(CUDA_RING_SLOTS)
        .ok_or_else(|| EngError::MemoryPlan("nemochonk cuda: staging ring overflow".into()))?;
    let work_elems = (dense_ff.max(expert_ff) as u64)
        .checked_mul(8)
        .and_then(|v| v.checked_add(vocab as u64))
        .and_then(|v| v.checked_mul(CUDA_MAX_PIECE as u64))
        .and_then(|v| v.checked_mul(size_of::<f32>() as u64))
        .ok_or_else(|| EngError::MemoryPlan("nemochonk cuda: workspace size overflow".into()))?;
    let workspace_bytes = work_elems
        .checked_add(CUDA_SCRATCH_BASE_BYTES)
        .ok_or_else(|| EngError::MemoryPlan("nemochonk cuda: workspace size overflow".into()))?;
    Ok(CudaDemandGeometry {
        moe_layers,
        layer_bytes,
        workspace_bytes,
        stage_vram_bytes,
        stage_host_ring_bytes,
    })
}

/// Non-expert GGUF tensors that `CudaStep::open` uploads through
/// `BorrowedLoader::load_native_dense`.
pub(crate) fn cuda_dense_names_for(header: &GgufHeader, geometry: &Geometry) -> Vec<String> {
    const GLOBALS: &[&str] = &[
        "token_embd.weight",
        "output.weight",
        "output_norm.weight",
        "hc_head_read.weight",
    ];
    const GDP: &[&str] = &[
        "attn_q.weight",
        "attn_k.weight",
        "attn_v.weight",
        "attn_output.weight",
        "attn_gate.weight",
        "ssm_alpha.weight",
        "ssm_beta.weight",
        "ssm_conv1d.weight",
        "ssm_a.weight",
        "ssm_dt.bias",
        "ssm_norm.weight",
    ];
    const SPARSE: &[&str] = &[
        "attn_q.weight",
        "attn_k.weight",
        "attn_v.weight",
        "attn_output.weight",
        "indexer.attn_k.weight",
        "indexer.attn_q_b.weight",
        "indexer.proj.weight",
        "indexer.q_norm.weight",
        "indexer.q_norm.bias",
        "indexer.k_norm.weight",
        "indexer.k_norm.bias",
    ];
    const DENSE_FFN: &[&str] = &[
        "ffn_norm.weight",
        "hc_ffn_read.weight",
        "ffn_up.weight",
        "ffn_down.weight",
    ];
    const MOE_FFN: &[&str] = &[
        "ffn_norm.weight",
        "hc_ffn_read.weight",
        "hc_moe_read.weight",
        "ffn_pre_exp_norm.weight",
        "ffn_gate_inp.weight",
        "exp_probs_b.bias",
        "ffn_latent_down.weight",
        "ffn_latent_up.weight",
        "ffn_routed_norm.weight",
        "ffn_up_shexp.weight",
        "ffn_down_shexp.weight",
    ];
    let push = |name: String, out: &mut Vec<String>| {
        if header.tensor(&name).is_some() {
            out.push(name);
        }
    };
    let mut names = Vec::new();
    for &name in GLOBALS {
        push(name.to_owned(), &mut names);
    }
    for (block, plan) in geometry.blocks.iter().enumerate() {
        for &s in ["attn_norm.weight", "hc_attn_read.weight"].iter() {
            push(format!("blk.{block}.{s}"), &mut names);
        }
        let mixer = match plan.mixer {
            MixerKind::Gdp => GDP,
            MixerKind::SparseAttention => SPARSE,
        };
        let ffn = match plan.ffn {
            FfnKind::None => &[][..],
            FfnKind::Dense => DENSE_FFN,
            FfnKind::Moe => MOE_FFN,
        };
        for &s in mixer.iter().chain(ffn) {
            push(format!("blk.{block}.{s}"), &mut names);
        }
    }
    names.sort();
    names.dedup();
    names
}

/// Device bytes of all non-expert tensors and derived hyper-connection buffers
/// that `CudaStep::open` uploads.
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
    let connections = geometry
        .blocks
        .iter()
        .map(|plan| 1u64 + u64::from(plan.ffn != FfnKind::None))
        .sum::<u64>();
    let per_conn = (geometry.hyper as u64)
        .checked_mul(geometry.hyper as u64)
        .and_then(|sq| sq.checked_add(geometry.hyper as u64))
        .and_then(|elems| elems.checked_mul(CUDA_MAX_PIECE as u64))
        .and_then(|elems| elems.checked_mul(size_of::<f32>() as u64))
        .ok_or_else(|| {
            EngError::MemoryPlan("nemochonk cuda: derived hyper bytes overflow u64".into())
        })?;
    let derived = connections.checked_mul(per_conn).ok_or_else(|| {
        EngError::MemoryPlan("nemochonk cuda: derived hyper bytes overflow u64".into())
    })?;
    total
        .checked_add(derived)
        .ok_or_else(|| EngError::MemoryPlan("nemochonk cuda: dense bytes overflow u64".into()))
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

/// Chooses which non-resident MoE layers fit the admitted host budget as pinned layers.
///
/// Resident MoE layers were already placed by `place_gpu_layers`. A virtual one-layer card
/// room leaves every remaining layer to the shared layer rung. Its `Streamed` answer assigns
/// the largest layers that fit `host_spare` to pinned host RAM and the rest to disk.
#[cfg(test)]
pub(crate) fn choose_host_pinned_layers(
    cold_layers: &[u32],
    layer_bytes: u64,
    host_spare: u64,
) -> Result<Vec<u32>, EngError> {
    use crate::family::mem::layer_rung::{
        self, Home as RungHome, Placement as RungPlacement, RungBudget, RungModel,
    };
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
}

impl NemoProjector {
    pub(crate) fn new(
        gguf: Option<Arc<GgufWeights>>,
        checkpoint: Option<Arc<Mutex<CheckpointManifest>>>,
    ) -> Self {
        Self {
            gguf: gguf.map(GgufProjector::new),
            checkpoint: checkpoint.map(CheckpointProjector::new),
        }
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
}

impl Projector for NemoProjector {
    type Weight = NemoMatrix;

    fn linear(&mut self, weight: &NemoMatrix, x: &[f32]) -> Result<Vec<f32>, EngError> {
        match weight {
            NemoMatrix::Gguf(weight) => self
                .gguf
                .as_mut()
                .ok_or_else(|| backend_missing("GGUF"))?
                .linear(weight, x),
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
