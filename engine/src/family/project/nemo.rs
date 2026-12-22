//! Projection wrapper for NemoChonk's two weight backends: GGUF and the
//! consolidated safetensors checkpoint. Forward-step code uses one seam.

use std::sync::{Arc, Mutex};

use crate::{
    EngError,
    family::{
        mem::layer_rung::{
            self, Home as RungHome, Placement as RungPlacement, RungBudget, RungModel,
        },
        nemochonk::{FfnKind, MixerKind, checkpoint::CheckpointManifest, weights::Geometry},
    },
    weights::{ExpertSlice, GgufExpertIndex, GgufHeader, GgufType, GgufWeights, LocatorError},
};

use super::{
    Projector,
    checkpoint::{CheckpointMatrix, CheckpointProjector, MatrixKind, RowPermutation},
    gguf::{GgufMatrix, GgufProjector},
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
