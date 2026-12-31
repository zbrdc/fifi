//! Safe Metal kernels for Apple silicon Macs.
//!
//! The parent module declares this module under
//! `#[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))`, the
//! gate `build.rs` uses for the Objective-C++ bridge. The feature pulls in no crate: this module
//! builds and runs without MLX. Raw native calls live in `native` and its child modules, the
//! only Rust files here that contain `unsafe` or `extern "C"`.
//!
//! Failure rule, the rule of the CUDA adapter: a host with no supported device is a
//! non-terminal `Backend` error from kernel calls. Every other native failure is `Backend`
//! and terminal for the process, because the failed call's completion is unknown. Later
//! calls then return `Backend` with the operation `execute` and make no native call.
//!
//! Operation names: `metal initialize` for the device and its queue, `metal allocate` for a buffer,
//! `metal compile` for a shader, and `metal launch` for an encoded dispatch. `metal synchronize` is
//! the name for a command buffer that failed, and `metal adapter` for a failure inside the adapter
//! itself (rejected argument, caught exception).
//!
//! Memory is unified: a buffer's storage is the same memory to the host and the GPU, so there
//! is no copy stage. The host may touch a buffer only while no command buffer that uses it is
//! in flight. A launch waits for its command buffer. A frame (`frame`) keeps one command buffer
//! ahead, and the context waits for it before a host read or write of a buffer it binds.
// The module is staged: no family calls it until the Inkling 2 Mini decode step moves here.
#![allow(
    dead_code,
    unused_imports,
    reason = "staged until a family's decode step runs on this runtime"
)]

mod context;
mod frame;
mod guard;
mod native;
pub(crate) mod resident;
#[cfg(test)]
mod testkit;
mod weights;

pub(crate) use context::{DeviceBuffer, DeviceRange, MetalContext};
pub(crate) use frame::{
    Frame, MetalFrame, metal_profile_dump, metal_profile_enabled, metal_profile_reset,
};
pub(crate) use resident::ane_io::AneIoShape;
pub(crate) use resident::attn_decode::{
    AttnDecodeCall, AttnDecodeChunkCall, AttnDecodeChunkSplitCall, AttnDecodeSplitCall, AttnShape,
    AttnSpan, attn_decode_part_bytes,
};
pub(crate) use resident::attn_prep::{
    ATTN_PREP_MAX_TOKENS, ATTN_STATUS_INVALID_STEP_STATE, AttnPrepCall, AttnPrepChunkCall,
    AttnPrepShape, RopeParams, SlotMode,
};
pub(crate) use resident::block_ops::{
    ClampedRelu2Call, GatedMulCall, HcBroadcastCall, HcMeanRowsCall, HcReadCall, HcStaticReadCall,
    LayerNormCall, RdaPackCall, RmsPlainCall, SigmoidBiasRouteCall, SituRowsCall, VecAddCall,
    WeightedSumRowsCall,
};
pub(crate) use resident::dense_gemm::{GEMM_MAX_M, dense_gemm_mma_enabled};
pub(crate) use resident::dense_gemv::{
    DenseDtype, DenseGemvBytes, DenseGemvCall, DenseGemvShape, dense_gemv_bytes,
};
pub(crate) use resident::depth_attention::{
    AddCall as DepthAddCall, ControlNormCall as DepthControlNormCall,
    MAX_MIX_JOBS as DEPTH_MAX_MIX_JOBS, MixCall as DepthMixCall, MixJob as DepthMixJob,
    MixShape as DepthMixShape, MixStatesCall as DepthMixStatesCall,
    MixStatesShape as DepthMixStatesShape, NormCall as DepthNormCall,
    NormCatCall as DepthNormCatCall, SealCall as DepthSealCall, States as DepthStates,
    StreamShape as DepthStreamShape,
};
pub(crate) use resident::fp_quant_matvec::{
    FP_QUANT_MAX_MOE_EXPERTS, FP_QUANT_MOE_GROUP_TILE_M, FP_QUANT_MOE_INACTIVE_PAIR,
    FpQuantMatvecCall, FpQuantMode, FpQuantMoeCall, FpQuantMoeGroup, FpQuantMoeGroupedCall,
    FpQuantMoeRoutedCall, FpQuantMoeSlot, FpQuantMoeTokenSlot,
};
pub(crate) use resident::gdn_conv::{GdnConvCall, GdnConvShape};
pub(crate) use resident::gdn_delta::{
    GDN_EPS, GDN_HEAD_DIM, GdnDeltaCall, GdnDeltaChannelCall, GdnDeltaChannelShape, GdnDeltaGate,
    GdnDeltaL2, GdnDeltaShape, GdnDeltaWeights,
};
pub(crate) use resident::gdp_dsa::{DsaAppendScoreCall, DsaGqaCall, GdpStepCall};
pub(crate) use resident::gguf_matvec::{
    GgufExpertMatvecCall, GgufExpertSwigluCall, GgufGroupedExpertCall, GgufMatvecCall,
    GgufMoeGroupCall, MetalQuantType, moe_bounds_u32_len,
};
pub(crate) use resident::hyper::{HyperMixApplyCall, HyperShape};
pub(crate) use resident::matvec_expert::ExpertMatvecCall;
pub(crate) use resident::mla::{
    MLA_GROUP, MLA_PART_STRIDE, MLA_RANK, MLA_ROPE, MLA_TILE, MlaAttnCall, MlaKvPrepCall,
    MlaProjectCall, MlaQAbsorbCall, MlaReduceCall, mla_part_bytes,
};
pub(crate) use resident::moe_combine::{
    CombineCall, CombineOut, CombineShape, SharedTerm, combine_down_bytes, combine_row_bytes,
};
pub(crate) use resident::relative_attention::{
    HEAD_DIM as RELATIVE_HEAD_DIM, RelativeAttentionBatchCall, RelativeAttentionCall,
    RelativeAttentionShape, RelativeKvFormat,
};
pub(crate) use resident::relative_prep::{
    LogScale as RelativeLogScale, PREP_TAPS as RELATIVE_PREP_TAPS, PrepCall as RelativePrepCall,
    PrepMath as RelativePrepMath, PrepShape as RelativePrepShape,
    position_scale as relative_position_scale,
};
pub(crate) use resident::rms_norm::RmsNormCall;
pub(crate) use resident::router::{
    ROUTER_STATUS_BIT, RouterCall, RouterLogitsCall, RouterOut, RouterShape, RouterSigmoidBias,
    RouterSigmoidCall, RouterWeights, router_logits_bytes, router_packed_logits_bytes,
};
pub(crate) use resident::row_add::RowAddCall;
pub(crate) use resident::short_conv::{ShortConvBatchCall, ShortConvCall};
pub(crate) use resident::softcap::SoftcapCall;
pub(crate) use resident::swiglu_rows::{SwigluRowsCall, SwigluRowsShape};
pub(crate) use weights::{
    MetalWeight, MetalWeightEncoding, MetalWeights, WeightMap, execute_metal_cassette_op,
};

use std::sync::atomic::{AtomicBool, Ordering};

use crate::EngError;

const INITIALIZE_OPERATION: &str = "metal initialize";
const ALLOCATE_OPERATION: &str = "metal allocate";
const COMPILE_OPERATION: &str = "metal compile";
const LAUNCH_OPERATION: &str = "metal launch";
const SYNCHRONIZE_OPERATION: &str = "metal synchronize";
const ADAPTER_OPERATION: &str = "metal adapter";
/// The operation of every refusal after a native failure.
const EXECUTE_OPERATION: &str = "execute";

static TERMINAL: AtomicBool = AtomicBool::new(false);

/// A native failure latched the backend, as opposed to an unwind. Only a test reads it.
#[cfg(test)]
static NATIVE_FAILED: AtomicBool = AtomicBool::new(false);

fn ensure_usable(terminal: &AtomicBool) -> Result<(), EngError> {
    if terminal.load(Ordering::Acquire) {
        return Err(EngError::Backend {
            operation: EXECUTE_OPERATION,
            message: "Metal backend is terminal after an earlier native failure".to_owned(),
        });
    }
    Ok(())
}

/// Latches the backend terminal and names the operation of the failed native call.
fn terminal_failure(operation: &'static str) -> EngError {
    TERMINAL.store(true, Ordering::Release);
    #[cfg(test)]
    NATIVE_FAILED.store(true, Ordering::Release);
    let detail = native::last_error();
    EngError::Backend {
        operation,
        message: if detail.is_empty() {
            "the Metal bridge failed without a message".to_owned()
        } else {
            detail
        },
    }
}

/// Gives the next test a usable backend after a test failed while it held a lease. The release of
/// that lease enters a dispatch guard during the unwind, and the guard latches the terminal flag.
/// A failure under a held guard also poisons the dispatch mutex, and the reset drops that poison.
/// The slot count is restored from the leases still alive. A native failure keeps the backend
/// terminal, as in production. Only a test build calls this, once per process lease.
#[cfg(test)]
fn reset_terminal_for_test() {
    if NATIVE_FAILED.load(Ordering::Acquire) {
        return;
    }
    guard::clear_dispatch_poison_for_test();
    if TERMINAL.swap(false, Ordering::AcqRel) {
        guard::SLOTS.store(
            guard::LIVE_LEASES.load(Ordering::Acquire),
            Ordering::Release,
        );
    }
}
