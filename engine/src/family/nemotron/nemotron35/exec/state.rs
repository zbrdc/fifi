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
    /// The projected K/V caches live on the stack (mutable rows, one per token). The state only
    /// tracks the geometry via the block kind.
    Attention,
    Moe,
}

pub(super) type MambaByteSlices<'a> = (Vec<&'a [u8]>, Vec<&'a [u8]>);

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

    /// Returns host Mamba `(conv, ssm)` tensors for `block`. While the CUDA device mirror is
    /// dirty, callers must flush via `export_state_snapshot()` before reading these tensors.
    pub fn mamba_state(&self, block: usize) -> Option<(&Tensor, &Tensor)> {
        match self.blocks.get(block)? {
            BlockState::Mamba { conv, ssm } => Some((conv, ssm)),
            _ => None,
        }
    }

    /// Borrows each Mamba block's little-endian F32 conv ring and SSM state byte slices in visit order.
    pub(super) fn mamba_byte_slices(&self) -> Result<MambaByteSlices<'_>, EngError> {
        let mut rings = Vec::new();
        let mut records = Vec::new();
        for block in &self.blocks {
            if let BlockState::Mamba { conv, ssm } = block {
                rings.push(
                    conv.host_bytes()
                        .ok_or_else(|| invalid("Mamba conv state is not host-backed"))?,
                );
                records.push(
                    ssm.host_bytes()
                        .ok_or_else(|| invalid("Mamba ssm state is not host-backed"))?,
                );
            }
        }
        Ok((rings, records))
    }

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

fn zeros(shape: &[u32]) -> Result<Tensor, EngError> {
    let len = byte_len(shape)?;
    let bytes = crate::alloc_zeroed_bytes("session tensor", len)?;
    Tensor::try_from_host(Dtype::F32, shape.to_vec(), bytes)
}
