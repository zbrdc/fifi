//! Shared paged-Q8 KV host/device residency planner over [`StepDims`] and [`KvPool`].

use std::mem::size_of;

use crate::family::decode_step::state_layout::KvPool;
use crate::family::step_dims::StepDims;
use crate::{
    EngError,
    family::AttentionKind,
    kernels::cuda::resident::attn_decode_q8::{MAX_MIN_KEYS, PAGED_SPLITS},
};

const PAGE_POSITIONS: usize = 256;

#[derive(Clone)]
pub(crate) struct PagingPlan {
    pub(crate) capacity: usize,
    pub(crate) full_layers: usize,
    pub(crate) kv_heads: usize,
    pub(crate) head_dim: usize,
    pub(crate) group_cells: usize,
    pub(crate) groups: usize,
    pub(crate) group: KvPool,
    pub(crate) slot_bytes: usize,
    pub(crate) backing_bytes: usize,
    pub(crate) device_bytes: usize,
    pub(crate) pinned_bytes: usize,
}

/// Complete KV groups that fit after fixed resources and VRAM headroom.
pub(crate) struct DeviceResidencyPlan {
    pub(crate) device_groups: usize,
    pub(crate) device_rows: usize,
    pub(crate) device_bytes: usize,
    pub(crate) host_payload_bytes: usize,
}

pub(crate) fn sized(bytes: Option<usize>) -> Result<usize, EngError> {
    bytes.ok_or_else(|| EngError::MemoryPlan("paged KV allocation size overflows".to_owned()))
}

impl PagingPlan {
    /// The cache-only budget excludes fixed resources and the existing VRAM headroom.
    pub(crate) fn device_residency(
        &self,
        available_bytes: usize,
    ) -> Result<DeviceResidencyPlan, EngError> {
        let group_bytes = sized(self.group.total.checked_mul(self.full_layers))?;
        let device_groups = sized(available_bytes.checked_div(group_bytes))?.min(self.groups);
        let device_bytes = sized(device_groups.checked_mul(group_bytes))?;
        Ok(DeviceResidencyPlan {
            device_groups,
            device_rows: sized(device_groups.checked_mul(self.group_cells))?,
            device_bytes,
            host_payload_bytes: sized(self.backing_bytes.checked_sub(device_bytes))?,
        })
    }

    pub(crate) fn new(dims: &StepDims, capacity: usize) -> Result<Self, EngError> {
        if capacity == 0 {
            return Err(EngError::BadRequest(
                "paged KV needs a positive context capacity".to_owned(),
            ));
        }
        let layers = dims.layers_of(AttentionKind::Full);
        if layers == 0 {
            return Err(EngError::Checkpoint(
                "paged KV needs a full-attention layer".to_owned(),
            ));
        }
        let group_cells = sized(
            capacity
                .div_ceil(PAGED_SPLITS)
                .checked_next_multiple_of(PAGE_POSITIONS),
        )?;
        if group_cells > MAX_MIN_KEYS {
            return Err(EngError::BadRequest(
                "paged KV transfer group exceeds the CUDA attention bound".to_owned(),
            ));
        }
        let group = KvPool::q8_staging_layer(dims, group_cells)?;
        let groups = capacity.div_ceil(group_cells);
        let slot_bytes = sized(group.total.checked_add(size_of::<i32>()))?;
        let backing_bytes = sized(
            group
                .total
                .checked_mul(groups)
                .and_then(|n| n.checked_mul(layers)),
        )?;
        let device_bytes = sized(slot_bytes.checked_mul(2))?;
        Ok(Self {
            capacity,
            full_layers: layers,
            kv_heads: dims.shape.attn.heads_kv,
            head_dim: dims.shape.attn.head_dim,
            group_cells,
            groups,
            group,
            slot_bytes,
            backing_bytes,
            device_bytes,
            pinned_bytes: device_bytes,
        })
    }
}
