//! Device-side routed-MoE hit counter tally (`CudaContext::moe_heat_tally`).
//!
//! Accumulates `total_ids` routed expert IDs (`i32`) into `n_expert` monotonic wrapping `u32`
//! counters on `stream`. CUDA-Graph-capturable, zero host allocation, zero synchronization.

use crate::EngError;
use crate::kernels::cuda::context::{
    Claim, CudaContext, DeviceRange, DeviceStream, require_apart, require_fit,
};
use crate::kernels::cuda::native::resident::moe_heat_tally::{
    MoeHeatTallyRaw, moe_heat_tally_launch,
};

/// Maximum experts per layer supported by `moe_heat_tally_kernel`.
pub(crate) const MAX_MOE_HEAT_TALLY_EXPERTS: usize = 4096;

pub(crate) struct MoeHeatTallyCall<'b> {
    pub(crate) ids: DeviceRange<'b>,
    pub(crate) counts: DeviceRange<'b>,
    pub(crate) total_ids: usize,
    pub(crate) n_expert: usize,
}

impl CudaContext {
    pub(crate) fn moe_heat_tally(
        &self,
        stream: &DeviceStream,
        call: MoeHeatTallyCall<'_>,
    ) -> Result<(), EngError> {
        self.ensure_usable()?;
        let raw = self.plan_moe_heat_tally(&call)?;
        self.launch_on(stream, |stream_raw| moe_heat_tally_launch(stream_raw, &raw))
    }

    fn plan_moe_heat_tally<'b>(
        &self,
        call: &MoeHeatTallyCall<'b>,
    ) -> Result<MoeHeatTallyRaw<'b>, EngError> {
        let (ids_raw, counts_raw) = (self.raw_range(&call.ids)?, self.raw_range(&call.counts)?);
        if !(1..=(1 << 20)).contains(&call.total_ids) {
            return Err(EngError::BadRequest(format!(
                "moe_heat_tally: total_ids {} out of [1, {}]",
                call.total_ids,
                1 << 20
            )));
        }
        if !(1..=MAX_MOE_HEAT_TALLY_EXPERTS).contains(&call.n_expert) {
            return Err(EngError::BadRequest(format!(
                "moe_heat_tally: n_expert {} out of [1, {MAX_MOE_HEAT_TALLY_EXPERTS}]",
                call.n_expert
            )));
        }
        let ids_bytes = call
            .total_ids
            .checked_mul(4)
            .ok_or_else(|| EngError::BadRequest("moe_heat_tally: ids size overflows".to_owned()))?;
        let counts_bytes = call.n_expert.checked_mul(4).ok_or_else(|| {
            EngError::BadRequest("moe_heat_tally: counts size overflows".to_owned())
        })?;
        require_fit("ids", &call.ids, ids_bytes, 4)?;
        require_fit("counts", &call.counts, counts_bytes, 4)?;
        require_apart(
            &Claim::of("ids", &call.ids, ids_bytes),
            &Claim::of("counts", &call.counts, counts_bytes),
        )?;
        Ok(MoeHeatTallyRaw {
            ids: ids_raw,
            counts: counts_raw,
            total_ids: call.total_ids,
            n_expert: call.n_expert,
        })
    }
}
