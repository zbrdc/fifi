//! The shared expert tier for any large mixture-of-experts model: routed experts split between
//! VRAM, the host CPU and the page cache. Each expert is in exactly one place.
//!
//! WHAT lives here, with no model family named anywhere:
//! - [`Residency`]: which experts of which layer are device-resident (one assignment per expert)
//!   and how a layer's picks split ([`Coverage`]). Whole-layer placement fills it today. A
//!   popularity-chosen hot set can fill it later without touching the decode path.
//! - [`place_gpu_layers`]: uploads the chosen experts once, fits the count to the free VRAM,
//!   and drops the host page cache of what it uploaded. Thus no expert counts twice.
//! - [`CpuTier`]: the CPU worker pool plus the zero-copy read-only mapped views of the experts that
//!   stay on the host, behind a format-specific [`CpuExpertKernel`].
//! - [`run_overlapped`]: the hand-off that runs the CPU experts on a scoped thread while the caller
//!   keeps the device busy with the shared expert.
//! - [`TokenSplit`] and [`TierReport`]: where each decoded token spent its time.
//!
//! WHAT a model family supplies, the whole narrow interface:
//! 1. expert id to weight views: [`ExpertPayloadSource`] reads one expert's bytes for the device
//!    upload. The family maps the host-served layers read-only ([`map_read_only`]) into whatever
//!    view type its CPU kernel takes.
//! 2. a format-specific CPU kernel: [`CpuExpertKernel`] (Nemotron: NVFP4 on AVX-512/AVX2).
//! 3. a GPU expert kernel: [`GpuExpertStore`] uploads an expert part and reports free VRAM. The
//!    family's decode step calls its own device kernel on resident keys.
//!
//! The CPU pool (`cpu_pool`), expert locator (`locator`), layer server (`server`), router
//! guess (`guess`), and tier policy (`policy`, [`PolicyMode`], [`TieredConfig`]) now live
//! directly in this shared module alongside [`MappedFile`](crate::family::mapped_file).

mod cpu;
pub mod cpu_pool;
pub mod cpu_topology;
pub(crate) mod gpu_stream;
pub mod guess;
pub mod locator;
mod overlap;
mod plan;
pub mod policy;
pub use policy::{PolicyMode, TieredConfig};
mod report;
mod residency;
pub mod server;
mod stream;
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
mod stream_cuda;
#[cfg(all(test, feature = "native-cuda", target_os = "linux"))]
pub(crate) mod stream_cuda_profile;
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
mod stream_nvfp4;
mod virtual_pool;

pub use cpu::{CpuExpertKernel, CpuTier, ExpertPick, map_read_only};
pub use overlap::{Overlap, run_overlapped};
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
pub(crate) use plan::expert_cache_reserve;
pub(crate) use plan::expert_cache_slots;
pub use plan::{
    ExpertPayload, ExpertPayloadSource, ExpertPayloadView, GpuExpertStore, GpuLayerPlan,
    VRAM_HEADROOM_BYTES, auto_fit_gpu_layers, auto_fit_gpu_layers_with_headroom, place_gpu_layers,
    vram_headroom_for_total,
};
pub use report::{TierReport, TokenSplit};
pub use residency::{
    BlockBacking, BlockDescriptor, BlockGranularity, BlockReaderKind, BlockSlotState,
    CoalesceSummary, CoalescedTransfer, Coverage, InPlaceIdentityPlan, InPlaceIdentityStep,
    InPlaceTailEvacuationPlan, LayerBlockMode, LayerBlockTable, LayerOccupancySnapshot,
    LogicalBlockId, LogicalBlockKind, Placement, Residency, TransferSpan, check_all_invariants,
    expire_all_staging, plan_coalesced_slot_copies, plan_coalesced_transfers,
    plan_in_place_identity_cycles, plan_in_place_tail_evacuation, publish_all_ready,
    sum_indexed_occupancy_snapshots, sum_occupancy_snapshots,
};
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
pub(crate) use residency::{
    copy_coalesced_d2d_buffers, copy_coalesced_pinned_slots, upload_coalesced_host_buffers,
};
pub use stream::{STREAM_PAYLOAD_ALIGNMENT, StreamBankPlan};
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
pub(crate) use stream_cuda::{CudaBankLease, CudaStreamBanks};
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
pub(crate) use stream_nvfp4::launch_device_input as project_nvfp4_batch_device;
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
pub(crate) use stream_nvfp4::launch_host_input as project_nvfp4_batch_launch;
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
pub(crate) use stream_nvfp4::project as project_nvfp4_batch;
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
pub(crate) use stream_nvfp4::read_f32_rows as project_nvfp4_read;
pub use virtual_pool::{
    CoalescedBatchStats, CoalescedTransferCost, ENV_EXPERT_RAW_STAGE_POOL,
    QUALIFIED_DEFAULT_EXPERT_RAW_STAGE_POOL, RAW_STAGE_ALIGNMENT, RawStageBankLayout,
    RawStagePoolPlan, RouteCoalescer, StagePoolTelemetry, estimate_coalesced_transfer_cost,
    parse_raw_stage_pool, parse_raw_stage_pool_override, raw_stage_pool_from_env,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ExpertId {
    pub layer: u32,
    pub expert: u32,
}
