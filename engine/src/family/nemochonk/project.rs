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
use crate::family::mem::CUDA_UNGATED_RING_SLOTS;

const CUDA_MAX_PIECE: usize = 16;
const CUDA_STAGE_SLOTS: usize = 32;
const CUDA_SCRATCH_BASE_BYTES: u64 = 64 << 20;

fn cuda_workspace_bytes(dense_ff: usize, expert_ff: usize, vocab: usize) -> Result<u64, EngError> {
    let ovf = || EngError::MemoryPlan("nemochonk cuda: workspace size overflow".into());
    (dense_ff.max(expert_ff) as u64)
        .checked_mul(8)
        .and_then(|v| v.checked_add(vocab as u64))
        .and_then(|v| v.checked_mul(CUDA_MAX_PIECE as u64))
        .and_then(|v| v.checked_mul(size_of::<f32>() as u64))
        .and_then(|v| v.checked_add(CUDA_SCRATCH_BASE_BYTES))
        .ok_or_else(ovf)
}

/// Returns the byte length of one native quantized expert slice in GGUF block layout.
pub(crate) fn gguf_slice_bytes(
    ty: GgufType,
    rows: usize,
    cols: usize,
    name: &str,
) -> Result<u64, EngError> {
    let (be, bb) = (ty.block_elems(), ty.block_bytes());
    if !ty.has_native_kernel() || rows == 0 || cols == 0 || !(cols as u64).is_multiple_of(be) {
        return Err(EngError::BadRequest(format!(
            "nemochonk cuda: expert tensor {name} ({}) invalid for {rows}x{cols}",
            ty.name()
        )));
    }
    (rows as u64)
        .checked_mul(cols as u64 / be)
        .and_then(|v| v.checked_mul(bb))
        .ok_or_else(|| EngError::MemoryPlan(format!("nemochonk cuda: slice overflow for {name}")))
}

/// Device- and host-budget demand derived from a GGUF header across mixed quantizations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct CudaDemandGeometry {
    pub(crate) layer_bytes: Vec<u64>,
    pub(crate) workspace_bytes: u64,
    pub(crate) stage_vram_bytes: u64,
    pub(crate) stage_host_ring_bytes: u64,
}

/// Reads per-layer expert byte lengths and staging demand from `header` and `g`.
pub(crate) fn cuda_demand_geometry_from_header(
    header: &GgufHeader,
    g: &Geometry,
) -> Result<CudaDemandGeometry, EngError> {
    if g.experts == 0 || g.top_k == 0 || g.top_k > g.experts {
        return Err(EngError::BadRequest(
            "nemochonk cuda: invalid MoE header geometry".into(),
        ));
    }
    let (mut layer_bytes, mut max_up, mut max_dn) = (Vec::new(), 0u64, 0u64);
    let experts = g.experts as u64;
    let ovf = |w: &str| EngError::MemoryPlan(format!("nemochonk cuda: {w} overflow"));
    for (b, _) in g
        .blocks
        .iter()
        .enumerate()
        .filter(|(_, p)| p.ffn == FfnKind::Moe)
    {
        let up_n = format!("blk.{b}.ffn_up_exps.weight");
        let dn_n = format!("blk.{b}.ffn_down_exps.weight");
        let miss = |n: &str| EngError::Checkpoint(format!("nemochonk cuda: missing {n}"));
        let up = header.tensor(&up_n).ok_or_else(|| miss(&up_n))?;
        let dn = header.tensor(&dn_n).ok_or_else(|| miss(&dn_n))?;
        let up_s = gguf_slice_bytes(up.ggml_type(), g.expert_ff, g.latent, &up_n)?;
        let dn_s = gguf_slice_bytes(dn.ggml_type(), g.latent, g.expert_ff, &dn_n)?;
        for (n, got, slice) in [(&up_n, up.byte_len(), up_s), (&dn_n, dn.byte_len(), dn_s)] {
            let want = slice
                .checked_mul(experts)
                .ok_or_else(|| ovf("tensor size"))?;
            if got != want {
                return Err(EngError::Checkpoint(format!(
                    "nemochonk cuda: tensor {n} has {got} bytes, expected {want}"
                )));
            }
        }
        max_up = max_up.max(up_s);
        max_dn = max_dn.max(dn_s);
        layer_bytes.push(
            up_s.checked_add(dn_s)
                .and_then(|p| p.checked_mul(experts))
                .ok_or_else(|| ovf("layer size"))?,
        );
    }
    if layer_bytes.is_empty() {
        return Err(EngError::BadRequest(
            "nemochonk cuda: invalid MoE header geometry".into(),
        ));
    }
    let slots = CUDA_STAGE_SLOTS.min(g.experts).max(g.top_k) as u64;
    Ok(CudaDemandGeometry {
        layer_bytes,
        workspace_bytes: cuda_workspace_bytes(g.dense_ff, g.expert_ff, g.vocab)?,
        stage_vram_bytes: max_up
            .checked_add(max_dn)
            .and_then(|p| p.checked_mul(2))
            .and_then(|v| v.checked_mul(slots))
            .ok_or_else(|| ovf("staging VRAM"))?,
        stage_host_ring_bytes: max_up
            .max(max_dn)
            .checked_mul(CUDA_UNGATED_RING_SLOTS)
            .ok_or_else(|| ovf("staging ring"))?,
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
    let mask = crate::family::mem::layer_rung::plan_host_pinned_with_spare(
        &vec![layer_bytes; cold_layers.len()],
        host_spare,
    );
    Ok(cold_layers
        .iter()
        .copied()
        .zip(mask)
        .filter_map(|(layer, pinned)| pinned.then_some(layer))
        .collect())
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

#[cfg(test)]
mod tests {
    use super::{GgufType, choose_host_pinned_layers, gguf_slice_bytes};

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
    fn gguf_slice_bytes_checks_geometry_and_overflow() {
        assert_eq!(
            gguf_slice_bytes(GgufType::Mxfp4, 4096, 768, "up").unwrap(),
            1_671_168
        );
        assert_eq!(
            gguf_slice_bytes(GgufType::Mxfp4, 768, 4096, "down").unwrap(),
            1_671_168
        );
        assert_eq!(
            gguf_slice_bytes(GgufType::Iq2Xxs, 256, 256, "iq2xxs").unwrap(),
            16_896
        );
        assert_eq!(
            gguf_slice_bytes(GgufType::Iq3S, 256, 256, "iq3s").unwrap(),
            28_160
        );
        assert_eq!(
            gguf_slice_bytes(GgufType::Q4K, 256, 256, "q4k").unwrap(),
            36_864
        );
        let non_native = error(gguf_slice_bytes(GgufType::F32, 8, 64, "f32"));
        assert!(
            non_native.starts_with("BadRequest") && non_native.contains("F32"),
            "{non_native}"
        );
        let bad_mxfp4 = error(gguf_slice_bytes(GgufType::Mxfp4, 8, 30, "bad_mxfp4"));
        assert!(
            bad_mxfp4.starts_with("BadRequest") && bad_mxfp4.contains("invalid"),
            "{bad_mxfp4}"
        );
        let bad_q4k = error(gguf_slice_bytes(GgufType::Q4K, 8, 32, "bad_q4k"));
        assert!(
            bad_q4k.starts_with("BadRequest") && bad_q4k.contains("invalid"),
            "{bad_q4k}"
        );
        let overflow = error(gguf_slice_bytes(
            GgufType::Mxfp4,
            usize::MAX,
            64,
            "overflow",
        ));
        assert!(
            overflow.starts_with("MemoryPlan") && overflow.contains("slice overflow"),
            "{overflow}"
        );
        let empty = error(gguf_slice_bytes(GgufType::Mxfp4, 0, 64, "empty"));
        assert!(empty.starts_with("BadRequest"), "{empty}");
        let zero_cols = error(gguf_slice_bytes(GgufType::Mxfp4, 8, 0, "zero"));
        assert!(zero_cols.starts_with("BadRequest"), "{zero_cols}");
    }
}
