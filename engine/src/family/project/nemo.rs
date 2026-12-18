//! Projection wrapper for NemoChonk's two weight backends: GGUF and the
//! consolidated safetensors checkpoint. Forward-step code uses one seam.

use std::sync::{Arc, Mutex};

use crate::{
    EngError,
    weights::{
        ExpertSlice, GgufExpertIndex, GgufHeader, GgufWeights, LocatorError,
        nemochonk_checkpoint::CheckpointManifest,
    },
};

use super::{
    Projector,
    checkpoint::{CheckpointMatrix, CheckpointProjector, MatrixKind, RowPermutation},
    gguf::{GgufMatrix, GgufProjector},
};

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
