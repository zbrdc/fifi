use super::{NemotronBlockKind, NemotronExecSpec, byte_len, invalid};
use crate::{
    EngError,
    tensor::{Dtype, Tensor},
};

#[derive(Clone)]
pub(super) enum BlockState {
    Mamba {
        conv: Tensor,
        ssm: Tensor,
    },
    /// The projected K/V caches live on the stack (mutable rows, one per
    /// token); the state only tracks the geometry via the block kind.
    Attention,
    Moe,
}

/// One session's zero-initialized, independently owned recurrent and attention storage.
#[derive(Clone)]
pub struct NemotronState {
    pub(super) spec: NemotronExecSpec,
    pub(super) blocks: Vec<BlockState>,
    pub(super) position: u32,
    pub(super) capacity: u32,
    bytes: u64,
}

impl NemotronState {
    pub fn new(spec: &NemotronExecSpec, context_capacity: u32) -> Result<Self, EngError> {
        let bytes = Self::planned_bytes(spec, context_capacity)?;
        let m = spec.mamba;
        let mut blocks = Vec::new();
        blocks
            .try_reserve_exact(spec.blocks.len())
            .map_err(|_| invalid("cannot allocate block states"))?;
        for kind in &spec.blocks {
            blocks.push(match kind {
                NemotronBlockKind::Mamba => BlockState::Mamba {
                    conv: zeros(&[spec.conv_dim()?, m.conv_kernel])?,
                    ssm: zeros(&[m.heads, m.head_dim, m.state_size])?,
                },
                NemotronBlockKind::Attention => BlockState::Attention,
                NemotronBlockKind::Moe => BlockState::Moe,
            });
        }
        Ok(Self {
            spec: spec.clone(),
            blocks,
            position: 0,
            capacity: context_capacity,
            bytes,
        })
    }

    /// Estimates the tensor storage allocated by `new` without allocating state tensors, backed by
    /// the canonical [`crate::family::step::layout::StepStateLayout`].
    pub fn planned_bytes(spec: &NemotronExecSpec, context_capacity: u32) -> Result<u64, EngError> {
        spec.canonical_state_layout(context_capacity)?
            .standalone_bytes()
            .map_err(|e| invalid(&format!("{e:?}")))
    }

    pub fn position(&self) -> u32 {
        self.position
    }

    /// Allocated tensor bytes: the recurrent state plus the stack-owned
    /// incremental K/V caches (accounted here although they are not state
    /// tensors). Excludes container overhead, cached weights, logits, and
    /// transient forward scratch.
    pub fn total_state_bytes(&self) -> u64 {
        self.bytes
    }

    pub fn mamba_state(&self, block: usize) -> Option<(&Tensor, &Tensor)> {
        match self.blocks.get(block)? {
            BlockState::Mamba { conv, ssm } => Some((conv, ssm)),
            _ => None,
        }
    }

    #[cfg(test)]
    pub(super) fn sync_mamba_into(
        &self,
        host: &mut crate::family::step::host_state::HostStepState,
    ) -> Result<(), EngError> {
        let mut slot = 0usize;
        for block in &self.blocks {
            if let BlockState::Mamba { conv, ssm } = block {
                let (ring, rec) = host
                    .recurrent_slot_mut(slot)
                    .ok_or_else(|| invalid("missing Mamba recurrent slot"))?;
                copy_tensor_f32(conv, ring)?;
                copy_tensor_f32(ssm, rec)?;
                slot += 1;
            }
        }
        host.set_fed(self.position as usize)
            .map_err(|e| invalid(&format!("{e:?}")))
    }

    #[cfg(test)]
    pub(super) fn load_mamba_from(
        &mut self,
        host: &crate::family::step::host_state::HostStepState,
    ) -> Result<(), EngError> {
        let m = self.spec.mamba;
        let conv_dim = self.spec.conv_dim()?;
        let mut slot = 0usize;
        for block in &mut self.blocks {
            if let BlockState::Mamba { conv, ssm } = block {
                let (ring, rec) = host
                    .recurrent_slot(slot)
                    .ok_or_else(|| invalid("missing Mamba recurrent slot"))?;
                *conv = super::tensor(&[conv_dim, m.conv_kernel], ring)?;
                *ssm = super::tensor(&[m.heads, m.head_dim, m.state_size], rec)?;
                slot += 1;
            }
        }
        self.position = u32::try_from(host.fed()).map_err(|_| invalid("position overflow"))?;
        Ok(())
    }
}

#[cfg(test)]
fn copy_tensor_f32(tensor: &Tensor, dst: &mut [f32]) -> Result<(), EngError> {
    let bytes = tensor
        .host_bytes()
        .ok_or_else(|| invalid("Mamba state tensor is not host-backed"))?;
    if bytes.len() != dst.len() * 4 {
        return Err(invalid("Mamba state tensor byte count mismatch"));
    }
    for (slot, chunk) in dst.iter_mut().zip(bytes.as_chunks::<4>().0) {
        *slot = f32::from_le_bytes(*chunk);
    }
    Ok(())
}

fn zeros(shape: &[u32]) -> Result<Tensor, EngError> {
    let len = byte_len(shape)?;
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(len)
        .map_err(|_| invalid("cannot allocate session tensor"))?;
    bytes.resize(len, 0);
    Tensor::try_from_host(Dtype::F32, shape.to_vec(), bytes)
}
