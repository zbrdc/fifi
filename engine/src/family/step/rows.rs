//! The device seam, the activation rows of a chunk and the projections over them.
//!
//! [`Device`] is the small backend boundary of the shared resident step. Its associated types name
//! one backend's context, stream/frame, weight map, buffer, range, and projection weight. Its
//! methods carry the backend's norm, projection, residual add, activation join, and output head.
//! [`StepIo`], [`Map`], [`Norm`], [`Rows`], and [`Out`] default to [`DefaultDevice`] (`Cuda` on
//! `native-cuda`, `Metal` on `native-metal`). CUDA family callers thus stay unchanged while Metal
//! steps share the same walk, sites, feed-forward, and head.

use super::attend;
#[cfg(feature = "native-cuda")]
use super::conv;
use super::delta;
use super::depth::{DepthMixJob, DepthMixShape, DepthStates, DepthStreamShape};
#[cfg(feature = "native-cuda")]
use super::experts::{self, Picks};
use super::ffn;
use super::moe::{self, CombineDims, ExpertInput, ExpertStep, RouteShape};
use crate::EngError;
#[cfg(feature = "native-vulkan")]
use crate::kernels::vulkan::{
    VulkanBuffer, VulkanContext, VulkanDenseDtype, VulkanFrame, VulkanRange, VulkanUnsupported,
    VulkanWeight, VulkanWeightEncoding, VulkanWeights, elementwise as vulkan_elementwise,
    matvec as vulkan_matvec, ops as vulkan_ops,
};

#[cfg(feature = "native-cuda")]
use crate::family::project::cuda::{CudaWeight, CudaWeights};
#[cfg(feature = "native-cuda")]
use crate::kernels::cuda::prefill::attn_prefill::{
    AttnKvStorage, AttnKvView, AttnPrefillCall, AttnPrefillShape, CPF_ATTN_Q_TILE, CpfAttnGeometry,
    CpfAttnSplit, cpf_attn_launch_plan, kv8_plane_view,
};
#[cfg(feature = "native-cuda")]
use crate::kernels::cuda::prefill::attn_prep_chunk::{
    AttnPrepChunkCall, AttnPrepChunkShape, PrepChunkMode,
};
#[cfg(feature = "native-cuda")]
use crate::kernels::cuda::prefill::gdn_scan_seq::{
    GDN_SCAN_EPS, GdnChannelScanCall, GdnForm, GdnGate, GdnKeyHeads, GdnL2, GdnScanSeqCall,
    ScanShape, ScanWeights,
};
#[cfg(feature = "native-cuda")]
use crate::kernels::cuda::prefill::gemm_dq::GemmDqTypedCall;
#[cfg(feature = "native-cuda")]
use crate::kernels::cuda::prefill::gemm_q::{
    self, GemmQDenseNativeCall, GemmQIds, GemmQQuantizeCall, gemm_q_act_bytes,
};
#[cfg(feature = "native-cuda")]
use crate::kernels::cuda::prefill::swiglu_rows::{SwigluRowsCall, SwigluRowsShape};
#[cfg(feature = "native-cuda")]
use crate::kernels::cuda::resident::add_rmsnorm_q8::AddNormQ8Call;
#[cfg(feature = "native-cuda")]
use crate::kernels::cuda::resident::attn_decode::{
    AttnDecodeCall as CudaAttnDecodeCall, AttnShape as CudaAttnShape, AttnSpan as CudaAttnSpan,
    AttnSplit, attn_part_bytes,
};
#[cfg(feature = "native-cuda")]
use crate::kernels::cuda::resident::attn_decode_loop::{
    AttnDecodeLoopCall, AttnLoopShape, attn_loop_part_bytes,
};
#[cfg(feature = "native-cuda")]
use crate::kernels::cuda::resident::attn_decode_q8::{
    AttnDecodeQ8Call, AttnQ8Shape, attn_q8_part_bytes_for,
};
#[cfg(feature = "native-cuda")]
use crate::kernels::cuda::resident::attn_prep::{
    AttnPrepCall as CudaAttnPrepCall, AttnPrepRowsCall as CudaAttnPrepRowsCall,
    AttnPrepShape as CudaAttnPrepShape, RopeParams as CudaRopeParams, SlotMode as CudaSlotMode,
};
#[cfg(feature = "native-cuda")]
use crate::kernels::cuda::resident::block_ops::{
    BlockOp, HcFnDtype, RdaInputs, RdaPacked, RowOutputs,
};
#[cfg(feature = "native-cuda")]
use crate::kernels::cuda::resident::dense_gemv::{DenseDtype, DenseGemvCall, DenseGemvShape};
#[cfg(feature = "native-cuda")]
use crate::kernels::cuda::resident::depth_attention::{
    AddCall as CudaDepthAddCall, MixJob as CudaDepthMixJob,
    MixStatesCall as CudaDepthMixStatesCall, MixStatesShape as CudaDepthMixStatesShape,
    SealCall as CudaDepthSealCall, States as CudaDepthStates, StreamShape as CudaDepthStreamShape,
};
#[cfg(feature = "native-cuda")]
use crate::kernels::cuda::resident::gdn_conv::{
    ConvCall as CudaGdnConvCall, ConvShape as CudaGdnConvShape,
};
#[cfg(feature = "native-cuda")]
use crate::kernels::cuda::resident::gdn_delta::{
    DeltaCall as CudaDeltaCall, DeltaShape as CudaDeltaShape, DeltaWeights as CudaDeltaWeights,
    GDN_EPS as CUDA_GDN_EPS,
};
#[cfg(feature = "native-cuda")]
use crate::kernels::cuda::resident::gelu_ffn::{GeluFfnCall, GeluFfnQ8Call};
#[cfg(feature = "native-cuda")]
use crate::kernels::cuda::resident::hyper::{
    HyperMixApplyCall as CudaHyperMixApplyCall, HyperShape as CudaHyperShape,
};
#[cfg(feature = "native-cuda")]
use crate::kernels::cuda::resident::kv_packed_attn::{
    AttnPackedDecodeCall, AttnPackedPrefillCall, HADAMARD_SKIP_SEED, KvPackedPackCall,
    KvPackedPlane, KvPackedPlaneMode, attn_packed_part_bytes_for, sink_sidecar_plane_bytes,
};
#[cfg(feature = "native-cuda")]
use crate::kernels::cuda::resident::kv8_append::{Kv8CodeScale, Kv8Data, Kv8Shape};
#[cfg(feature = "native-cuda")]
use crate::kernels::cuda::resident::matvec_expert::ExpertMatvecCall as CudaExpertMatvecCall;
#[cfg(feature = "native-cuda")]
use crate::kernels::cuda::resident::matvec_gguf_f32::{
    DenseF32Call, DenseF32GluCall, ExpertF32Call as CudaExpertF32Call, ResolveBankHitsCall,
};
#[cfg(feature = "native-cuda")]
use crate::kernels::cuda::resident::matvec_q::QuantType;
#[cfg(feature = "native-cuda")]
use crate::kernels::cuda::resident::moe_combine::{
    CombineCall as CudaCombineCall, CombineOut as CudaCombineOut, CombineShape as CudaCombineShape,
    SharedTerm as CudaSharedTerm,
};
#[cfg(feature = "native-cuda")]
use crate::kernels::cuda::resident::pack_rows::{PackRowsCall, PackSegment};
#[cfg(feature = "native-cuda")]
use crate::kernels::cuda::resident::qsa_attn::{QSA_ATTN_MAX_SPLITS, QSA_ATTN_PART_STRIDE};
#[cfg(feature = "native-cuda")]
use crate::kernels::cuda::resident::quantize_q8_1::{QuantizeCall, q8_1_bytes};
#[cfg(feature = "native-cuda")]
use crate::kernels::cuda::resident::relative_attention::{
    RelativeAttentionCall as CudaRelativeAttentionCall,
    RelativeAttentionShape as CudaRelativeAttentionShape, RelativeKvFormat as CudaRelativeKvFormat,
};
#[cfg(feature = "native-cuda")]
use crate::kernels::cuda::resident::relative_prep::{
    PrepMath as CudaPrepMath, PrepShape as CudaPrepShape,
};
#[cfg(feature = "native-cuda")]
use crate::kernels::cuda::resident::router::{
    RouterCall as CudaRouterCall, RouterLogitsCall as CudaRouterLogitsCall,
    RouterOut as CudaRouterOut, RouterShape as CudaRouterShape,
    RouterSigmoidBias as CudaRouterSigmoidBias, RouterSigmoidCall as CudaRouterSigmoidCall,
    RouterWeights as CudaRouterWeights,
};
#[cfg(feature = "native-cuda")]
use crate::kernels::cuda::resident::row_add::{MAX_ROW_ADD_ELEMS, RowAddCall};
#[cfg(feature = "native-cuda")]
use crate::kernels::cuda::resident::short_conv::ConvCall as CudaShortConvCall;
#[cfg(feature = "native-cuda")]
use crate::kernels::cuda::resident::swiglu_q8::{
    FF_UNIT as SWIGLU_Q8_UNIT, MAX_FF as SWIGLU_Q8_MAX_FF, MAX_SLOTS as SWIGLU_Q8_MAX_SLOTS,
    SwigluQ8Call, swiglu_q8_needs,
};
#[cfg(feature = "native-cuda")]
use crate::kernels::cuda::{CudaContext, DeviceBuffer, DeviceRange, DeviceStream, NativeWeight};

#[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
use crate::kernels::metal::{
    AttnDecodeCall as MetalAttnDecodeCall, AttnDecodeChunkCall as MetalAttnDecodeChunkCall,
    AttnDecodeChunkSplitCall as MetalAttnDecodeChunkSplitCall,
    AttnDecodeSplitCall as MetalAttnDecodeSplitCall, AttnPrepCall as MetalAttnPrepCall,
    AttnPrepChunkCall as MetalAttnPrepChunkCall, AttnPrepShape as MetalAttnPrepShape,
    AttnShape as MetalAttnShape, AttnSpan as MetalAttnSpan, CombineCall as MetalCombineCall,
    CombineOut as MetalCombineOut, CombineShape as MetalCombineShape,
    DenseDtype as MetalDenseDtype, DenseGemvCall as MetalDenseGemvCall,
    DenseGemvShape as MetalDenseGemvShape, DepthAddCall as MetalDepthAddCall,
    DepthMixJob as MetalDepthMixJob, DepthMixStatesCall as MetalDepthMixStatesCall,
    DepthMixStatesShape as MetalDepthMixStatesShape, DepthSealCall as MetalDepthSealCall,
    DepthStates as MetalDepthStates, DepthStreamShape as MetalDepthStreamShape,
    DeviceBuffer as MetalBuffer, DeviceRange as MetalRange,
    ExpertMatvecCall as MetalExpertMatvecCall, GDN_EPS as METAL_GDN_EPS,
    GDN_HEAD_DIM as METAL_GDN_HEAD_DIM, GEMM_MAX_M, GatedMulCall as MetalGatedMulCall,
    GdnConvCall as MetalGdnConvCall, GdnConvShape as MetalGdnConvShape,
    GdnDeltaCall as MetalGdnDeltaCall, GdnDeltaChannelCall as MetalGdnDeltaChannelCall,
    GdnDeltaChannelShape as MetalGdnDeltaChannelShape, GdnDeltaGate as MetalGdnDeltaGate,
    GdnDeltaL2 as MetalGdnDeltaL2, GdnDeltaShape as MetalGdnDeltaShape,
    GdnDeltaWeights as MetalGdnDeltaWeights, GgufExpertMatvecCall as MetalGgufExpertMatvecCall,
    GgufExpertSwigluCall as MetalGgufExpertSwigluCall,
    GgufGroupedExpertCall as MetalGgufGroupedExpertCall, GgufMatvecCall as MetalGgufMatvecCall,
    GgufMoeGroupCall as MetalGgufMoeGroupCall, HcMeanRowsCall as MetalHcMeanRowsCall,
    HcReadCall as MetalHcReadCall, HyperMixApplyCall as MetalHyperMixApplyCall,
    HyperShape as MetalHyperShape, MLA_GROUP as METAL_MLA_GROUP, MLA_TILE as METAL_MLA_TILE,
    MetalContext, MetalFrame, MetalWeight, MetalWeightEncoding, MetalWeights,
    MlaAttnCall as MetalMlaAttnCall, MlaKvPrepCall as MetalMlaKvPrepCall,
    MlaProjectCall as MetalMlaProjectCall, MlaQAbsorbCall as MetalMlaQAbsorbCall,
    MlaReduceCall as MetalMlaReduceCall, RdaPackCall as MetalRdaPackCall,
    RelativeAttentionCall as MetalRelativeAttentionCall,
    RelativeAttentionShape as MetalRelativeAttentionShape,
    RelativeKvFormat as MetalRelativeKvFormat, RelativePrepCall as MetalRelativePrepCall,
    RelativePrepMath as MetalRelativePrepMath, RelativePrepShape as MetalRelativePrepShape,
    RmsNormCall as MetalRmsNormCall, RopeParams as MetalRopeParams, RouterCall as MetalRouterCall,
    RouterLogitsCall as MetalRouterLogitsCall, RouterOut as MetalRouterOut,
    RouterShape as MetalRouterShape, RouterSigmoidBias as MetalRouterSigmoidBias,
    RouterSigmoidCall as MetalRouterSigmoidCall, RouterWeights as MetalRouterWeights,
    RowAddCall as MetalRowAddCall, SharedTerm as MetalSharedTerm,
    ShortConvCall as MetalShortConvCall, SituRowsCall as MetalSituRowsCall,
    SlotMode as MetalSlotMode, SoftcapCall as MetalSoftcapCall,
    SwigluRowsCall as MetalSwigluRowsCall, SwigluRowsShape as MetalSwigluRowsShape,
    attn_decode_part_bytes as metal_attn_decode_part_bytes, dense_gemm_mma_enabled,
    mla_part_bytes as metal_mla_part_bytes, moe_bounds_u32_len as metal_moe_bounds_u32_len,
};

/// The default device backend for step types on this build target.
#[cfg(feature = "native-cuda")]
pub(crate) type DefaultDevice = Cuda;

/// The default device backend for step types on this build target.
#[cfg(all(
    not(feature = "native-cuda"),
    feature = "native-metal",
    target_os = "macos",
    target_arch = "aarch64"
))]
pub(crate) type DefaultDevice = Metal;

/// The default device backend for standalone Vulkan builds.
#[cfg(all(
    not(feature = "native-cuda"),
    not(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")),
    feature = "native-vulkan"
))]
pub(crate) type DefaultDevice = Vulkan;

/// Default device buffer type on this build target.
pub(crate) type DefaultBuffer = <DefaultDevice as Device>::Buffer;

/// Element encoding for raw half-precision matrices consumed by shared step ops.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum HalfDtype {
    F16,
    Bf16,
}

/// Weight encoding of a gated hyper-connection residual site.
#[cfg(any(
    feature = "native-cuda",
    all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
))]
#[allow(
    dead_code,
    reason = "shared across Metal and CUDA; BF16 norm staging and CUDA gated-hyper family callers land in follow-up slices (#166)"
)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum HyperDtype {
    F16,
    Bf16,
    Q80AndF16,
}

#[cfg(feature = "native-cuda")]
impl From<HyperDtype> for crate::kernels::cuda::resident::hyper::HyperDtype {
    fn from(dtype: HyperDtype) -> Self {
        match dtype {
            HyperDtype::F16 => Self::F16,
            HyperDtype::Bf16 => Self::Bf16,
            HyperDtype::Q80AndF16 => Self::Q80AndF16,
        }
    }
}

#[cfg(all(test, feature = "native-cuda"))]
mod hyper_dtype_tests {
    use super::HyperDtype;
    use crate::kernels::cuda::resident::hyper::HyperDtype as CudaHyperDtype;

    #[test]
    fn every_variant_maps_to_its_kernel_dtype() {
        assert!(matches!(
            CudaHyperDtype::from(HyperDtype::F16),
            CudaHyperDtype::F16
        ));
        assert!(matches!(
            CudaHyperDtype::from(HyperDtype::Bf16),
            CudaHyperDtype::Bf16
        ));
        assert!(matches!(
            CudaHyperDtype::from(HyperDtype::Q80AndF16),
            CudaHyperDtype::Q80AndF16
        ));
    }
}

/// Geometry of a gated hyper-connection residual read.
#[cfg(any(
    feature = "native-cuda",
    all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct HyperSiteShape {
    pub(crate) m: usize,
    pub(crate) branches: usize,
    pub(crate) hidden: usize,
    pub(crate) rank: usize,
}

/// Device ranges for one gated hyper-connection residual read.
#[cfg(any(
    feature = "native-cuda",
    all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
))]
pub(crate) struct HyperSiteRead<'a, D: Device> {
    pub(crate) shape: HyperSiteShape,
    pub(crate) eps: f32,
    pub(crate) x: D::Range<'a>,
    pub(crate) dtype: HyperDtype,
    pub(crate) norm: D::Range<'a>,
    pub(crate) down: D::Range<'a>,
    pub(crate) up: D::Range<'a>,
    pub(crate) inject: Option<D::Range<'a>>,
    pub(crate) normed: D::Range<'a>,
    pub(crate) low: D::Range<'a>,
    pub(crate) mix: D::Range<'a>,
    pub(crate) mixed: D::Range<'a>,
    pub(crate) gate: Option<D::Range<'a>>,
}

/// Backend boundary of the shared resident step.
pub(crate) trait Device: Copy + 'static {
    type Context;
    type Stream;
    type Weights;
    type Buffer: 'static;
    type Range<'b>: Copy;
    type Weight;
    type DenseDtype: Copy;
    type ExpertPicks<'a>;
    type PrepShape: Copy;
    type PrepMath: Copy;
    type PrepPos<'a>: Copy;
    type RelativeAttentionShape: Copy;
    type RelativeKvFormat: Copy;
    type AnePending;

    /// Whether per-token routed-expert projections read f32 rows directly instead of q8_1 rows.
    const EXPERT_READS_F32: bool = false;

    /// Whether this device runs an indexer-scored attention visit (`sparse_attend`).
    const SPARSE_ATTEND: bool = false;

    fn buffer_bytes(buffer: &Self::Buffer) -> usize;

    fn range_bytes(range: Self::Range<'_>) -> usize;

    fn buffer_range<'b>(
        buffer: &'b Self::Buffer,
        offset: usize,
        bytes: usize,
    ) -> Result<Self::Range<'b>, EngError>;

    fn range_slice<'b>(
        range: Self::Range<'b>,
        offset: usize,
        bytes: usize,
    ) -> Result<Self::Range<'b>, EngError>;

    fn zero_buffer(buffer: &Self::Buffer, stream: &Self::Stream) -> Result<(), EngError>;

    fn weight_rows(weight: &Self::Weight) -> usize;

    fn weight_k(weight: &Self::Weight) -> usize;

    fn native<'a>(
        weights: &'a Self::Weights,
        family: &str,
        name: &str,
    ) -> Result<&'a Self::Weight, EngError>;

    fn raw_range<'a>(
        weights: &'a Self::Weights,
        derived: Option<&'a Self::Weights>,
        family: &str,
        name: &str,
    ) -> Result<Self::Range<'a>, EngError>;

    fn raw_half<'a>(
        weights: &'a Self::Weights,
        derived: Option<&'a Self::Weights>,
        family: &str,
        name: &str,
    ) -> Result<(Self::Range<'a>, HalfDtype), EngError>;

    fn norm(
        io: &StepIo<'_, Self>,
        n: usize,
        norm: Norm<'_, '_, Self>,
        y: Self::Range<'_>,
        q8_out: Self::Range<'_>,
    ) -> Result<(), EngError>;

    /// RMS norm writing f32 `y` only (skipping dead `q8_1` packing for downstream projections
    /// reading f32 rows). Backends without a distinct f32-only path fall back to [`Self::norm`].
    fn norm_f32(
        io: &StepIo<'_, Self>,
        n: usize,
        norm: Norm<'_, '_, Self>,
        y: Self::Range<'_>,
        q8_out: Self::Range<'_>,
    ) -> Result<(), EngError> {
        Self::norm(io, n, norm, y, q8_out)
    }

    /// Whether [`Self::project_role_into`] reads `x.q8` for `(role, weight, n)`.
    fn role_reads_q8(
        _io: &StepIo<'_, Self>,
        _role: &str,
        _weight: &Self::Weight,
        _n: usize,
    ) -> bool {
        true
    }

    fn project_role_into(
        io: &StepIo<'_, Self>,
        _role: &str,
        weight: &Self::Weight,
        x: Rows<'_, Self>,
        n: usize,
        out: Out<'_, Self>,
    ) -> Result<(), EngError> {
        Self::project_into(io, weight, x, n, out)
    }

    fn project_into(
        io: &StepIo<'_, Self>,
        weight: &Self::Weight,
        x: Rows<'_, Self>,
        n: usize,
        out: Out<'_, Self>,
    ) -> Result<(), EngError>;

    fn reads_q8(
        _io: &StepIo<'_, Self>,
        _weight: &Self::Weight,
        _x: Rows<'_, Self>,
        _n: usize,
    ) -> bool {
        false
    }

    /// Runs `aux_work` and `main_work` concurrently across a fork/done event pair on backends with
    /// an auxiliary stream. Falls back sequentially on single-stream backends.
    fn fork_join<R>(
        io: &StepIo<'_, Self>,
        aux_work: impl FnOnce(&StepIo<'_, Self>) -> Result<(), EngError>,
        main_work: impl FnOnce(&StepIo<'_, Self>) -> Result<R, EngError>,
    ) -> Result<R, EngError> {
        aux_work(io)?;
        main_work(io)
    }

    fn row_add(
        io: &StepIo<'_, Self>,
        out: Self::Range<'_>,
        x: Self::Range<'_>,
        y: Self::Range<'_>,
        len: usize,
    ) -> Result<(), EngError>;

    /// Adds `scale * bias[d]` in place to every row of `x` (`[rows, dim]` f32).
    fn rows_add_scaled_bias(
        io: &StepIo<'_, Self>,
        _rows: usize,
        _dim: usize,
        _scale: f32,
        _x: Self::Range<'_>,
        _bias: Self::Range<'_>,
    ) -> Result<(), EngError> {
        Err(EngError::BadRequest(format!(
            "{}: this backend does not implement rows_add_scaled_bias",
            io.family
        )))
    }

    fn swiglu_join(
        io: &StepIo<'_, Self>,
        n: usize,
        width: usize,
        scratch: ffn::Scratch<'_, Self>,
        q8_rows: bool,
    ) -> Result<(), EngError>;

    /// Optional single-pass fused SwiGLU projection: `act = (up . x) * silu(gate . x)`. Returns
    /// `Ok(true)` on in-place execution. `Ok(false)` falls back to `gate` + `up` + `swiglu_join`.
    #[allow(clippy::too_many_arguments)]
    fn try_swiglu_project(
        _io: &StepIo<'_, Self>,
        _gate: &Self::Weight,
        _up: &Self::Weight,
        _x: Rows<'_, Self>,
        _n: usize,
        _act: Rows<'_, Self>,
        _reads_q8: bool,
    ) -> Result<bool, EngError> {
        Ok(false)
    }

    /// Joins gate and up rows under `gelu_tanh(gate) * up`, each in its own packed buffer.
    /// `q8_rows` reports whether a reader needs the q8_1 rows.
    fn gelu_tanh_join(
        io: &StepIo<'_, Self>,
        n: usize,
        width: usize,
        scratch: ffn::Scratch<'_, Self>,
        q8_rows: bool,
    ) -> Result<(), EngError>;

    fn situ_join(
        io: &StepIo<'_, Self>,
        n: usize,
        width: usize,
        beta: f32,
        linear_beta: f32,
        scratch: ffn::Scratch<'_, Self>,
    ) -> Result<(), EngError>;

    /// Applies ungated tanh-clamped squared ReLU (`clamp <= 0.0` runs unclamped `relu2`) to `n`
    /// packed rows of `width` floats, writing `act.f32` and optionally `act.q8`.
    fn clamped_relu2_act(
        io: &StepIo<'_, Self>,
        _n: usize,
        _width: usize,
        _clamp: f32,
        _src: &Self::Buffer,
        _act: Rows<'_, Self>,
        _q8_rows: bool,
    ) -> Result<(), EngError> {
        Err(EngError::BadRequest(format!(
            "{}: this backend does not implement ClampedRelu2",
            io.family
        )))
    }

    fn dense_head(
        io: &StepIo<'_, Self>,
        codes: Self::Range<'_>,
        dtype: Self::DenseDtype,
        rows: usize,
        cols: usize,
        input: Self::Range<'_>,
        logits: &Self::Buffer,
    ) -> Result<(), EngError>;

    fn softcap_in_place(
        io: &StepIo<'_, Self>,
        logits: Self::Range<'_>,
        vocab: usize,
        cap: f32,
    ) -> Result<(), EngError>;

    fn copy_device(
        ctx: &Self::Context,
        stream: &Self::Stream,
        src: Self::Range<'_>,
        dst: Self::Range<'_>,
    ) -> Result<(), EngError>;

    #[allow(clippy::too_many_arguments)]
    fn depth_mix_states(
        ctx: &Self::Context,
        stream: &Self::Stream,
        state: Self::Range<'_>,
        query: Option<Self::Range<'_>>,
        gamma: Option<Self::Range<'_>>,
        out: Self::Range<'_>,
        health: Self::Range<'_>,
        shape: DepthMixShape,
        states: DepthStates,
    ) -> Result<(), EngError>;

    fn depth_mix_jobs(
        ctx: &Self::Context,
        stream: &Self::Stream,
        jobs: &[DepthMixJob<'_, '_, Self>],
        health: Self::Range<'_>,
        width: usize,
        eps: f32,
    ) -> Result<(), EngError>;

    #[allow(clippy::too_many_arguments)]
    fn depth_seal_states(
        ctx: &Self::Context,
        stream: &Self::Stream,
        state: Self::Range<'_>,
        next: Self::Range<'_>,
        health: Self::Range<'_>,
        shape: DepthStreamShape,
        states: DepthStates,
    ) -> Result<(), EngError>;

    fn depth_add_states(
        ctx: &Self::Context,
        stream: &Self::Stream,
        state: Self::Range<'_>,
        row: Self::Range<'_>,
        health: Self::Range<'_>,
        width: usize,
        states: DepthStates,
    ) -> Result<(), EngError>;

    #[allow(clippy::too_many_arguments)]
    fn short_conv_row(
        ctx: &Self::Context,
        stream: &Self::Stream,
        input: Self::Range<'_>,
        taps: Self::Range<'_>,
        history: Self::Range<'_>,
        out: Self::Range<'_>,
        add: Option<Self::Range<'_>>,
        health: Self::Range<'_>,
        width: usize,
        taps_len: usize,
    ) -> Result<(), EngError>;

    #[allow(clippy::too_many_arguments)]
    fn router_sigmoid(
        io: &StepIo<'_, Self>,
        shape: RouteShape,
        x: Self::Range<'_>,
        w: Self::Range<'_>,
        bias: Option<Self::Range<'_>>,
        rule: moe::SigmoidRule,
        logits: Self::Range<'_>,
        ids: Self::Range<'_>,
        weights: Self::Range<'_>,
        status: Self::Range<'_>,
    ) -> Result<(), EngError>;

    #[allow(clippy::too_many_arguments)]
    fn router_softmax(
        io: &StepIo<'_, Self>,
        shape: RouteShape,
        x: Self::Range<'_>,
        w: Self::Range<'_>,
        w_shared: Option<Self::Range<'_>>,
        logits: Self::Range<'_>,
        ids: Self::Range<'_>,
        weights: Self::Range<'_>,
        shared_gate: Option<Self::Range<'_>>,
        status: Self::Range<'_>,
    ) -> Result<(), EngError>;

    fn matvec_expert(
        io: &StepIo<'_, Self>,
        weight: &Self::Weight,
        x: ExpertInput<'_, Self>,
        ids: Self::Range<'_>,
        y: Self::Range<'_>,
        step: ExpertStep,
    ) -> Result<(), EngError>;

    #[allow(clippy::too_many_arguments)]
    fn matvec_expert_routed(
        io: &StepIo<'_, Self>,
        weight: &Self::Weight,
        x: ExpertInput<'_, Self>,
        ids: Self::Range<'_>,
        y: Self::Range<'_>,
        step: ExpertStep,
        out_slots: Option<Self::Range<'_>>,
        y_slots_total: usize,
    ) -> Result<(), EngError> {
        if out_slots.is_some() || y_slots_total != 0 {
            return Err(EngError::BadRequest(format!(
                "{}: this backend does not implement out_slots routed expert scatter",
                io.family
            )));
        }
        Self::matvec_expert(io, weight, x, ids, y, step)
    }

    #[allow(clippy::too_many_arguments)]
    fn resolve_bank_hits(
        io: &StepIo<'_, Self>,
        _picks: Self::Range<'_>,
        _slot_row: Self::Range<'_>,
        _hit_slots: Self::Range<'_>,
        _hit_out_slots: Self::Range<'_>,
        _n_expert: usize,
        _top_k: usize,
        _n_slots: usize,
    ) -> Result<(), EngError> {
        Err(EngError::BadRequest(format!(
            "{}: this backend does not implement device-side bank hit resolution",
            io.family
        )))
    }

    fn moe_combine(
        io: &StepIo<'_, Self>,
        shape: CombineDims,
        res: Self::Range<'_>,
        down: Self::Range<'_>,
        weights: Self::Range<'_>,
        shared: Option<(Self::Range<'_>, Self::Range<'_>)>,
        out: Self::Range<'_>,
    ) -> Result<(), EngError>;

    /// Optionally launches the layer's shared expert asynchronously on an auxiliary accelerator
    /// (such as Apple Neural Engine) so it overlaps with the GPU routed experts.
    fn ane_shared_begin(
        _io: &StepIo<'_, Self>,
        _sc: &moe::Scratch<Self::Buffer>,
        _shared_gate_name: &str,
        _x_f32: Self::Range<'_>,
        _n: usize,
    ) -> Result<Option<Self::AnePending>, EngError> {
        Ok(None)
    }

    /// Joins an in-flight shared-expert job from [`Self::ane_shared_begin`] and materializes its
    /// f32 output rows into `out_shared` ahead of [`Self::moe_combine`].
    fn ane_shared_finish(
        _io: &StepIo<'_, Self>,
        _sc: &moe::Scratch<Self::Buffer>,
        _pending: Self::AnePending,
        _out_shared: Self::Range<'_>,
    ) -> Result<(), EngError> {
        Ok(())
    }

    fn moe_fused_swiglu_serves(_io: &StepIo<'_, Self>, _gate: &str, _up: &str) -> bool {
        false
    }

    #[allow(clippy::too_many_arguments)]
    fn matvec_expert_swiglu(
        io: &StepIo<'_, Self>,
        gate: &Self::Weight,
        up: &Self::Weight,
        x: Self::Range<'_>,
        ids: Self::Range<'_>,
        act: Self::Range<'_>,
        step: moe::ExpertStep,
    ) -> Result<(), EngError> {
        Self::matvec_expert_swiglu_routed(io, gate, up, x, ids, act, step, None, 0)
    }

    #[allow(clippy::too_many_arguments)]
    fn matvec_expert_swiglu_routed(
        io: &StepIo<'_, Self>,
        _gate: &Self::Weight,
        _up: &Self::Weight,
        _x: Self::Range<'_>,
        _ids: Self::Range<'_>,
        _act: Self::Range<'_>,
        _step: moe::ExpertStep,
        _out_slots: Option<Self::Range<'_>>,
        _y_slots_total: usize,
    ) -> Result<(), EngError> {
        Err(EngError::BadRequest(format!(
            "{}: this backend does not implement fused expert gate+up+SwiGLU",
            io.family
        )))
    }

    fn quantize_rows(
        io: &StepIo<'_, Self>,
        _x: Self::Range<'_>,
        _y: Self::Range<'_>,
        _k: usize,
        _ncols: usize,
    ) -> Result<(), EngError> {
        Err(EngError::BadRequest(format!(
            "{}: this backend does not implement row q8_1 quantization",
            io.family
        )))
    }

    fn moe_grouped_serves(_io: &StepIo<'_, Self>, _name: &str) -> bool {
        false
    }

    fn moe_stack_profile(io: &StepIo<'_, Self>, name: &str) -> moe::StackDispatchProfile {
        moe::StackDispatchProfile::generic(Self::moe_grouped_serves(io, name))
    }

    fn moe_grouped_picks<'a>(
        io: &StepIo<'_, Self>,
        _d: moe::Dims,
        _sc: &'a moe::Scratch<Self::Buffer>,
        _n: usize,
    ) -> Result<Self::ExpertPicks<'a>, EngError> {
        Err(EngError::BadRequest(format!(
            "{}: this backend does not implement grouped expert routing",
            io.family
        )))
    }

    #[allow(clippy::too_many_arguments)]
    fn moe_grouped_gate_up(
        io: &StepIo<'_, Self>,
        _names: [&str; 2],
        _d: moe::Dims,
        _picks: &Self::ExpertPicks<'_>,
        _x_f32: Self::Range<'_>,
        _sc: &moe::Scratch<Self::Buffer>,
        _n: usize,
    ) -> Result<(), EngError> {
        Err(EngError::BadRequest(format!(
            "{}: this backend does not implement grouped expert projections",
            io.family
        )))
    }

    fn moe_grouped_down(
        io: &StepIo<'_, Self>,
        _name: &str,
        _d: moe::Dims,
        _picks: &Self::ExpertPicks<'_>,
        _sc: &moe::Scratch<Self::Buffer>,
        _n: usize,
    ) -> Result<(), EngError> {
        Err(EngError::BadRequest(format!(
            "{}: this backend does not implement grouped expert projections",
            io.family
        )))
    }

    fn relative_query_heads(shape: Self::RelativeAttentionShape) -> usize;

    #[allow(clippy::too_many_arguments)]
    fn relative_prep_row<'a>(
        ctx: &Self::Context,
        stream: &Self::Stream,
        ranges: [Self::Range<'a>; 15],
        shape: Self::PrepShape,
        history: usize,
        math: Self::PrepMath,
        pos: Self::PrepPos<'a>,
    ) -> Result<(), EngError>;

    fn relative_attention_row<'a>(
        ctx: &Self::Context,
        stream: &Self::Stream,
        shape: Self::RelativeAttentionShape,
        kv_format: Self::RelativeKvFormat,
        hadamard_sign_seed: Option<u64>,
        ranges: [Self::Range<'a>; 12],
        split: Option<(Self::Range<'a>, usize)>,
    ) -> Result<(), EngError>;

    #[allow(clippy::too_many_arguments)]
    fn dense_matvec_row(
        ctx: &Self::Context,
        stream: &Self::Stream,
        dtype: Self::DenseDtype,
        rows: usize,
        cols: usize,
        w: Self::Range<'_>,
        x: Self::Range<'_>,
        y: Self::Range<'_>,
    ) -> Result<(), EngError>;

    #[allow(clippy::too_many_arguments)]
    fn gdn_conv_strided(
        ctx: &Self::Context,
        stream: &Self::Stream,
        m: usize,
        channels: usize,
        ld: usize,
        proj: Self::Range<'_>,
        weights: Self::Range<'_>,
        state: Self::Range<'_>,
        out: Self::Range<'_>,
    ) -> Result<(), EngError>;

    #[allow(clippy::too_many_arguments)]
    fn gdn_delta_heads(
        io: &StepIo<'_, Self>,
        shape: delta::HeadsShape,
        conv: Self::Range<'_>,
        proj: Self::Range<'_>,
        a: Self::Range<'_>,
        dt_bias: Self::Range<'_>,
        norm_w: Self::Range<'_>,
        state: Self::Range<'_>,
        out: Self::Range<'_>,
    ) -> Result<(), EngError>;

    #[allow(clippy::too_many_arguments)]
    fn gdn_delta_channels(
        io: &StepIo<'_, Self>,
        _layer: &delta::Delta<'_, Self>,
        _c: delta::Channels<'_, Self>,
        _input: Rows<'_, Self>,
        _x_f32: &Self::Buffer,
        _rows: delta::ChannelRows<'_, Self>,
        _conv: Self::Range<'_>,
        _a: Self::Range<'_>,
        _norm_w: Self::Range<'_>,
        _record: Self::Range<'_>,
        _context: usize,
        _read: Self::Range<'_>,
        _n: usize,
        _p0: usize,
    ) -> Result<(), EngError> {
        Err(EngError::BadRequest(format!(
            "{}: this backend does not implement the per-channel delta rule",
            io.family
        )))
    }

    #[allow(clippy::too_many_arguments)]
    fn gdn_delta_channels_multi_state(
        io: &StepIo<'_, Self>,
        _layer: &delta::Delta<'_, Self>,
        _c: delta::Channels<'_, Self>,
        _input: Rows<'_, Self>,
        _x_f32: &Self::Buffer,
        _rows: delta::ChannelRows<'_, Self>,
        _conv: Self::Range<'_>,
        _a: Self::Range<'_>,
        _norm_w: Self::Range<'_>,
        _states: &[delta::DeltaState<'_, Self>],
        _positions: &[usize],
        _read: Self::Range<'_>,
    ) -> Result<(), EngError> {
        Err(EngError::BadRequest(format!(
            "{}: this backend does not implement multi-state per-channel delta rule",
            io.family
        )))
    }

    #[allow(clippy::too_many_arguments)]
    fn gdn_delta_householder(
        io: &StepIo<'_, Self>,
        _dims: (usize, usize, usize, usize),
        _rule: (usize, usize),
        _params: (f32, Option<f32>),
        _inputs: (
            Self::Range<'_>,
            Self::Range<'_>,
            Self::Range<'_>,
            Self::Range<'_>,
        ),
        _weights: (
            Self::Range<'_>,
            Self::Range<'_>,
            Self::Range<'_>,
            Self::Range<'_>,
        ),
        _state_and_out: (
            Self::Range<'_>,
            Self::Range<'_>,
            Self::Range<'_>,
            Self::Range<'_>,
        ),
    ) -> Result<(), EngError> {
        Err(EngError::BadRequest(format!(
            "{}: this backend does not implement Householder DeltaProduct",
            io.family
        )))
    }

    #[allow(clippy::too_many_arguments)]
    fn rotary_attend(
        io: &StepIo<'_, Self>,
        dims: attend::Dims,
        cache: attend::Cache<'_, Self>,
        q8: Option<attend::Q8Attend<'_, Self>>,
        ld: usize,
        n: usize,
        at: attend::At<'_, Self>,
        has_gate: bool,
        proj: Self::Range<'_>,
        norms: Option<(Self::Range<'_>, Self::Range<'_>)>,
        inv_freq: Option<Self::Range<'_>>,
        sinks: Option<Self::Range<'_>>,
        query: Self::Range<'_>,
        part: &Self::Buffer,
        attended: Self::Range<'_>,
    ) -> Result<(), EngError>;

    /// Like [`Self::rotary_attend`], optionally packing normalized `q8_1` activations into
    /// `attended_q8` in the same launch (`Ok(true)` signals packed output so callers skip
    /// standalone quantization).
    #[allow(clippy::too_many_arguments)]
    fn rotary_attend_q8(
        io: &StepIo<'_, Self>,
        dims: attend::Dims,
        cache: attend::Cache<'_, Self>,
        q8: Option<attend::Q8Attend<'_, Self>>,
        ld: usize,
        n: usize,
        at: attend::At<'_, Self>,
        has_gate: bool,
        proj: Self::Range<'_>,
        norms: Option<(Self::Range<'_>, Self::Range<'_>)>,
        inv_freq: Option<Self::Range<'_>>,
        sinks: Option<Self::Range<'_>>,
        query: Self::Range<'_>,
        part: &Self::Buffer,
        attended: Self::Range<'_>,
        _attended_q8: Option<&Self::Buffer>,
    ) -> Result<bool, EngError> {
        Self::rotary_attend(
            io, dims, cache, q8, ld, n, at, has_gate, proj, norms, inv_freq, sinks, query, part,
            attended,
        )?;
        Ok(false)
    }

    /// One indexer-scored attention visit over `n` rows. Runs the rotary read's key and value
    /// append, then the indexer's queries, block scores, selection, and attention over the chosen
    /// blocks. A backend that does not run it refuses the visit by name.
    #[allow(clippy::too_many_arguments)]
    fn sparse_attend(
        io: &StepIo<'_, Self>,
        _dims: attend::Dims,
        _indexer: attend::IndexerDims,
        _read: attend::IndexerRead<'_, Self>,
        _cache: attend::Cache<'_, Self>,
        _ld: usize,
        _n: usize,
        _at: attend::At<'_, Self>,
        _proj: Self::Range<'_>,
        _norms: Option<(Self::Range<'_>, Self::Range<'_>)>,
        _inv_freq: Self::Range<'_>,
        _query: Self::Range<'_>,
        _part: &Self::Buffer,
        _attended: Self::Range<'_>,
    ) -> Result<(), EngError> {
        Err(EngError::BadRequest(format!(
            "{}: this backend does not run an indexer-scored attention",
            io.family
        )))
    }

    fn quantize_q8_1_rows(
        _io: &StepIo<'_, Self>,
        _x: Self::Range<'_>,
        _y: &Self::Buffer,
        _width: usize,
        _n: usize,
    ) -> Result<(), EngError> {
        Ok(())
    }

    fn quantize_gated_q8(
        _io: &StepIo<'_, Self>,
        _n: usize,
        _width: usize,
        _x: &Self::Buffer,
        _q8_out: &Self::Buffer,
    ) -> Result<(), EngError> {
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn hc_read(
        io: &StepIo<'_, Self>,
        _n: usize,
        _hidden: usize,
        _eps: f32,
        _magnitude: f32,
        _mix_dtype: HalfDtype,
        _resid: Self::Range<'_>,
        _mix: Self::Range<'_>,
        _base: Self::Range<'_>,
        _scale: Self::Range<'_>,
        _input: Self::Range<'_>,
        _post: Self::Range<'_>,
        _comb: Self::Range<'_>,
    ) -> Result<(), EngError> {
        Err(EngError::BadRequest(format!(
            "{}: this backend does not implement mixed hyper-connection read",
            io.family
        )))
    }

    #[cfg_attr(
        not(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")),
        allow(
            dead_code,
            reason = "called by macOS native-metal MetalStepRunner and metal_tests; CUDA head collapse uses hc_mean_rows directly"
        )
    )]
    fn hc_mean_row(
        io: &StepIo<'_, Self>,
        _row: usize,
        _hidden: usize,
        _resid: &Self::Buffer,
        _out: &Self::Buffer,
    ) -> Result<(), EngError> {
        Err(EngError::BadRequest(format!(
            "{}: this backend does not implement hyper-connection mean collapse",
            io.family
        )))
    }

    #[allow(clippy::too_many_arguments)]
    fn hyper_mix_apply(
        io: &StepIo<'_, Self>,
        _n: usize,
        _branches: usize,
        _hidden: usize,
        _x: Self::Range<'_>,
        _out: Self::Range<'_>,
        _mix: Self::Range<'_>,
        _gate: Self::Range<'_>,
        _block: Self::Range<'_>,
    ) -> Result<(), EngError> {
        Err(EngError::BadRequest(format!(
            "{}: this backend does not implement stream-mixing residual apply",
            io.family
        )))
    }

    fn gated_mul_rows(
        io: &StepIo<'_, Self>,
        _n: usize,
        _width: usize,
        _x: &Self::Buffer,
        _gate: &Self::Buffer,
        _out: Rows<'_, Self>,
    ) -> Result<(), EngError> {
        Err(EngError::BadRequest(format!(
            "{}: this backend does not implement gated row multiplication",
            io.family
        )))
    }

    #[allow(clippy::too_many_arguments)]
    fn mla_kv_prep(
        io: &StepIo<'_, Self>,
        _n: usize,
        _rank: usize,
        _rope: usize,
        _pos0: usize,
        _cells: usize,
        _eps: f32,
        _kv: Self::Range<'_>,
        _norm_w: Self::Range<'_>,
        _cache: Self::Range<'_>,
        _step_pos: Option<Self::Range<'_>>,
    ) -> Result<(), EngError> {
        Err(EngError::BadRequest(format!(
            "{}: this backend does not implement latent KV prep",
            io.family
        )))
    }

    fn mla_attend(
        io: &StepIo<'_, Self>,
        _d: attend::latent::Dims,
        _rows: &attend::latent::LatentRows<'_, Self>,
        _n: usize,
        _p0: usize,
    ) -> Result<(), EngError> {
        Err(EngError::BadRequest(format!(
            "{}: this backend does not implement absorbed latent attention",
            io.family
        )))
    }

    fn mla_attend_multi_cache(
        io: &StepIo<'_, Self>,
        _d: attend::latent::Dims,
        _rows: &attend::latent::LatentRows<'_, Self>,
        _caches: &[attend::latent::LatentCache<'_, Self>],
        _positions: &[usize],
    ) -> Result<(), EngError> {
        Err(EngError::BadRequest(format!(
            "{}: this backend does not implement multi-cache absorbed latent attention",
            io.family
        )))
    }

    #[cfg(any(
        feature = "native-cuda",
        all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
    ))]
    fn hyper_read(io: &StepIo<'_, Self>, _call: HyperSiteRead<'_, Self>) -> Result<(), EngError> {
        Err(EngError::BadRequest(format!(
            "{}: this backend does not implement gated hyper-connection sites",
            io.family
        )))
    }

    #[cfg(any(
        feature = "native-cuda",
        all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
    ))]
    fn hyper_apply(
        io: &StepIo<'_, Self>,
        _shape: HyperSiteShape,
        _x: Self::Range<'_>,
        _gate: Self::Range<'_>,
        _block: Self::Range<'_>,
    ) -> Result<(), EngError> {
        Err(EngError::BadRequest(format!(
            "{}: this backend does not implement gated hyper-connection sites",
            io.family
        )))
    }
}

/// Bytes of `rows` q8_1 rows of `width` values.
pub(crate) fn q8(width: usize, rows: usize) -> usize {
    #[cfg(feature = "native-cuda")]
    {
        q8_1_bytes(width, rows).expect("a q8_1 row size fits usize")
    }
    #[cfg(not(feature = "native-cuda"))]
    {
        let blocks = width
            .checked_add(512 - 1)
            .expect("a q8_1 row size fits usize")
            & !(512 - 1);
        blocks
            .checked_div(32)
            .and_then(|b| b.checked_mul(36))
            .and_then(|b| b.checked_mul(rows))
            .expect("a q8_1 row size fits usize")
    }
}

/// The tensor `name` of a CUDA device load, resident in the blocks of its file type. `family`
/// names the model in the refusal.
#[cfg(feature = "native-cuda")]
pub(crate) fn native<'a>(
    weights: &'a CudaWeights,
    family: &str,
    name: &str,
) -> Result<&'a NativeWeight, EngError> {
    match weights.get(name) {
        Some(CudaWeight::Native { weight, .. }) => Ok(weight),
        _ => Err(EngError::Checkpoint(format!(
            "{family}: tensor {name} is not resident as native blocks"
        ))),
    }
}

/// The tensor `name` of a CUDA device load, resident as its raw bytes.
#[cfg(feature = "native-cuda")]
pub(crate) fn raw<'a>(
    weights: &'a CudaWeights,
    family: &str,
    name: &str,
) -> Result<&'a DeviceBuffer, EngError> {
    match weights.get(name) {
        Some(CudaWeight::Raw { buffer, .. }) => Ok(buffer),
        _ => Err(EngError::Checkpoint(format!(
            "{family}: tensor {name} is not resident as a raw tensor"
        ))),
    }
}

/// The weight map of a step: tensors of the device load and tensors derived at load by a model,
/// each under its name. `family` names the model in refusals.
pub(crate) struct Map<'a, D: Device = DefaultDevice> {
    pub(crate) family: &'static str,
    pub(crate) weights: &'a D::Weights,
    pub(crate) derived: Option<&'a D::Weights>,
}

impl<D: Device> Clone for Map<'_, D> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<D: Device> Copy for Map<'_, D> {}

impl<'a, D: Device> Map<'a, D> {
    /// The tensor `name`, resident in the blocks of its file type.
    pub(crate) fn native(&self, name: &str) -> Result<&'a D::Weight, EngError> {
        D::native(self.weights, self.family, name)
    }

    /// The tensor `name`, resident as its raw bytes: a derived tensor where the model made one
    /// under that name.
    pub(crate) fn raw(&self, name: &str) -> Result<D::Range<'a>, EngError> {
        D::raw_range(self.weights, self.derived, self.family, name)
    }

    /// The tensor `name`, resident as raw F16 or BF16 bytes together with its element type.
    pub(crate) fn raw_half(&self, name: &str) -> Result<(D::Range<'a>, HalfDtype), EngError> {
        D::raw_half(self.weights, self.derived, self.family, name)
    }
}

pub(crate) use super::EXACT_BATCH_ROWS;
/// The most rows of a chunk whose every projection goes through the matvec. For up to four
/// activation columns it reads the weights once and gives every column the bits of a one-column
/// launch. On an RTX 3090 its weight sweep took 1.06 times one column at two columns and 1.45 at
/// four. Against an exact route (every weight decoded, f32 activations) on SenseNova-Loop, those
/// rows sit as close as a one-row step (mean KL 0.0015). The batched product left them at 0.0038.
pub(crate) const FEW_ROWS: usize = 4;
/// The most rows a speculative verify window carries. The limit is small enough that a mixer
/// serving few rows by the one-row rule serves every window row that way.
pub(crate) const VERIFY_WINDOW_ROWS: usize = EXACT_BATCH_ROWS;
/// The most rows the CUDA dense matvec takes, including strided destinations.
#[cfg(feature = "native-cuda")]
pub(crate) const MATVEC_ROWS: usize = EXACT_BATCH_ROWS;
/// Environment switch selecting the minimum row count for CUDA `gemm_q` below `MATVEC_ROWS`.
#[cfg_attr(
    not(any(test, feature = "native-cuda")),
    allow(dead_code, reason = "CUDA crossover switch validated by host tests")
)]
pub(crate) const GEMM_Q_MIN_ROWS_ENV: &str = "FIFI_CUDA_GEMM_Q_MIN_ROWS";
/// Lowest allowed `gemm_q` crossover row count.
#[cfg_attr(
    not(any(test, feature = "native-cuda")),
    allow(dead_code, reason = "CUDA crossover bound validated by host tests")
)]
pub(crate) const GEMM_Q_MIN_ROWS_FLOOR: usize = 2;
/// Default `gemm_q` crossover row count (above `EXACT_BATCH_ROWS` while experimental).
#[cfg_attr(
    not(any(test, feature = "native-cuda")),
    allow(dead_code, reason = "CUDA crossover default validated by host tests")
)]
pub(crate) const GEMM_Q_MIN_ROWS_DEFAULT: usize = super::EXACT_BATCH_ROWS + 1;

/// Parse `FIFI_CUDA_GEMM_Q_MIN_ROWS` with tri-state fallback to `qualified_default`.
#[cfg_attr(
    not(any(test, feature = "native-cuda")),
    allow(dead_code, reason = "CUDA crossover parser validated by host tests")
)]
pub(crate) fn parse_gemm_q_min_rows(
    raw: Option<&str>,
    qualified_default: usize,
) -> Result<usize, String> {
    let Some(text) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(qualified_default);
    };
    if text.eq_ignore_ascii_case("0")
        || text.eq_ignore_ascii_case("off")
        || text.eq_ignore_ascii_case("false")
        || text.eq_ignore_ascii_case("no")
    {
        return Ok(GEMM_Q_MIN_ROWS_DEFAULT);
    }
    let parsed = text.parse::<usize>().map_err(|_| {
        format!(
            "{GEMM_Q_MIN_ROWS_ENV} expects {GEMM_Q_MIN_ROWS_FLOOR}..={GEMM_Q_MIN_ROWS_DEFAULT} or 0, got {text:?}"
        )
    })?;
    if !(GEMM_Q_MIN_ROWS_FLOOR..=GEMM_Q_MIN_ROWS_DEFAULT).contains(&parsed) {
        return Err(format!(
            "{GEMM_Q_MIN_ROWS_ENV} expects {GEMM_Q_MIN_ROWS_FLOOR}..={GEMM_Q_MIN_ROWS_DEFAULT} or 0, got {parsed}"
        ));
    }
    Ok(parsed)
}

/// Decide whether a non-exact dense projection uses `gemm_q` below `matvec_rows`.
#[cfg_attr(
    not(any(test, feature = "native-cuda")),
    allow(dead_code, reason = "CUDA crossover gate validated by host tests")
)]
pub(crate) fn admits_gemm_q_below_matvec(
    n: usize,
    min_rows: usize,
    matvec_rows: usize,
    gemm_q_capable: bool,
    scratch_fits: bool,
) -> bool {
    gemm_q_capable && scratch_fits && n >= min_rows && n <= matvec_rows
}

#[cfg(feature = "native-cuda")]
fn gemm_q_min_rows() -> usize {
    static CACHED: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *CACHED.get_or_init(|| {
        let raw = std::env::var_os(GEMM_Q_MIN_ROWS_ENV);
        let parsed = crate::env_switch::parse_opt_utf8(GEMM_Q_MIN_ROWS_ENV, raw.as_deref())
            .and_then(|opt| parse_gemm_q_min_rows(opt, GEMM_Q_MIN_ROWS_DEFAULT));
        match parsed {
            Ok(v) => v,
            Err(msg) => {
                eprintln!("fifi: {msg}; falling back to {GEMM_Q_MIN_ROWS_DEFAULT}");
                GEMM_Q_MIN_ROWS_DEFAULT
            }
        }
    })
}

/// Width from which a row's norm takes the wide block, and the most rows of a chunk that do. A few
/// rows then norm with the bits of a one-row step, faster than in the narrow block.
#[cfg(feature = "native-cuda")]
const WIDE_NORM: usize = 4096;
#[cfg(any(test, feature = "native-cuda"))]
const WIDE_ROWS: usize = 16;

/// Returns `true` for `(n, d)` pairs routed by `Cuda::norm` through `add_rmsnorm_q8_vec128`.
#[cfg(any(test, feature = "native-cuda"))]
pub(crate) fn norm_uses_vec128(n: usize, d: usize) -> bool {
    n <= WIDE_ROWS && (512..=8192).contains(&d) && d.is_multiple_of(512)
}

/// Returns `true` for `(n, d)` pairs routed by `Cuda::norm_f32` through `add_rmsnorm_f32_vec128`.
#[cfg(any(test, feature = "native-cuda"))]
pub(crate) fn norm_f32_uses_vec128(n: usize, d: usize) -> bool {
    n <= WIDE_ROWS && (d == 256 || ((512..=8192).contains(&d) && d.is_multiple_of(512)))
}

/// Dispatches fused add+RMSNorm+Q8_1 using the shared row and width capability rule.
/// Keeps single-row and multi-row decode on the identical reduction kernel.
#[cfg(feature = "native-cuda")]
pub(crate) fn launch_rmsnorm_q8(
    ctx: &CudaContext,
    stream: &DeviceStream,
    call: AddNormQ8Call<'_>,
) -> Result<(), EngError> {
    if norm_uses_vec128(call.rows, call.n) {
        return ctx.add_rmsnorm_q8_vec128(stream, call);
    }
    if call.rows <= WIDE_ROWS && call.n >= WIDE_NORM {
        return ctx.add_rmsnorm_q8_wide(stream, call);
    }
    ctx.add_rmsnorm_q8(stream, call)
}

/// One RMS norm: rows of `d` values at `x`, plus the optional rows at `delta`, scaled by `weight`.
/// With `delta`, the sum also lands back in `x`.
pub(crate) struct Norm<'x, 'w, D: Device = DefaultDevice> {
    pub(crate) d: usize,
    pub(crate) eps: f32,
    pub(crate) x: D::Range<'x>,
    pub(crate) delta: Option<D::Range<'x>>,
    pub(crate) weight: D::Range<'w>,
}

/// The activation rows a projection reads: q8_1 rows for the quantized matvec. For a batched matrix
/// product or dense product, the struct also carries optional f32 rows written by the producer.
pub(crate) struct Rows<'a, D: Device = DefaultDevice> {
    pub(crate) q8: &'a D::Buffer,
    pub(crate) f32: Option<&'a D::Buffer>,
}

impl<D: Device> Clone for Rows<'_, D> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<D: Device> Copy for Rows<'_, D> {}

impl<'a, D: Device> Rows<'a, D> {
    pub(crate) fn q8(q8: &'a D::Buffer) -> Self {
        Self { q8, f32: None }
    }

    pub(crate) fn both(q8: &'a D::Buffer, f32: &'a D::Buffer) -> Self {
        Self { q8, f32: Some(f32) }
    }
}

/// A single f32 activation row through a native GGUF matrix. The ranges can be slices of a step
/// arena. Neither route needs chunk buffers or a weight map.
#[cfg(feature = "native-cuda")]
#[derive(Clone, Copy)]
pub(crate) struct NativeRow<'a> {
    pub(crate) weight: &'a NativeWeight,
    pub(crate) input: DeviceRange<'a>,
    pub(crate) output: DeviceRange<'a>,
}

#[cfg(feature = "native-cuda")]
impl NativeRow<'_> {
    fn require_matrix(&self) -> Result<(), EngError> {
        if self.weight.experts().is_some() {
            return Err(EngError::BadRequest(
                "a native row projection requires a matrix, not an expert stack".into(),
            ));
        }
        Ok(())
    }

    /// Decode the weight's blocks by type and multiply them by the f32 row. No scratch.
    pub(crate) fn exact(&self, ctx: &CudaContext, stream: &DeviceStream) -> Result<(), EngError> {
        self.require_matrix()?;
        let lease = self.weight.acquire_active_vmm_lease()?;
        let res = (|| -> Result<(), EngError> {
            ctx.matvec_gguf_f32(
                stream,
                DenseF32Call {
                    ty: self.weight.quant(),
                    w: self.weight.active_range(lease.as_ref())?,
                    x: self.input,
                    y: self.output,
                    k: self.weight.k(),
                    rows: self.weight.n_rows(),
                    ncols: 1,
                },
            )
        })();
        let fence = self.weight.finish_vmm_lease(ctx, stream, lease);
        res?;
        fence
    }

    /// Decode the weight's blocks by type and multiply them by `m` packed f32 rows. Column `j`
    /// of the output is bit-identical to a one-column launch (the matvec contract).
    pub(crate) fn exact_rows(
        &self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        m: usize,
    ) -> Result<(), EngError> {
        if m == 0 || m > 8 {
            return Err(EngError::BadRequest(format!(
                "an exact multi-row projection takes 1 to 8 rows, got {m}"
            )));
        }
        self.require_matrix()?;
        let lease = self.weight.acquire_active_vmm_lease()?;
        let res = (|| -> Result<(), EngError> {
            ctx.matvec_gguf_f32(
                stream,
                DenseF32Call {
                    ty: self.weight.quant(),
                    w: self.weight.active_range(lease.as_ref())?,
                    x: self.input,
                    y: self.output,
                    k: self.weight.k(),
                    rows: self.weight.n_rows(),
                    ncols: m,
                },
            )
        })();
        let fence = self.weight.finish_vmm_lease(ctx, stream, lease);
        res?;
        fence
    }

    /// Process-wide rollback switch (`FIFI_CUDA_FUSED_DENSE_GLU`) gating fused single-column dense
    /// `gate` + `up` + SwiGLU (`matvec_gguf_f32_glu`) across `step::ffn::gated` and Flash-Next
    /// shared-expert decode. Default-on within qualified scope. `0`/`false`/`off`/`no` (or any
    /// malformed value, fail-closed) rolls back to separate `gate`/`up` + `swiglu_rows`.
    pub(crate) fn fused_dense_glu_enabled() -> bool {
        static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ENABLED.get_or_init(|| crate::env_switch::rollback_default_on("FIFI_CUDA_FUSED_DENSE_GLU"))
    }

    /// Whether `gate` and `up` satisfy the single-pass fused exact SwiGLU contract.
    pub(crate) fn can_exact_swiglu(gate: &NativeWeight, up: &NativeWeight) -> bool {
        gate.experts().is_none()
            && up.experts().is_none()
            && gate.quant() == up.quant()
            && gate.k() == up.k()
            && gate.n_rows() == up.n_rows()
    }

    /// Attempts the single-pass fused exact SwiGLU projection with
    /// [`Self::fused_dense_glu_enabled`] enabled and [`Self::can_exact_swiglu`] satisfied.
    pub(crate) fn try_exact_swiglu(
        ctx: &CudaContext,
        stream: &DeviceStream,
        gate: &NativeWeight,
        up: &NativeWeight,
        input: DeviceRange<'_>,
        output: DeviceRange<'_>,
    ) -> Result<bool, EngError> {
        if !Self::fused_dense_glu_enabled() || !Self::can_exact_swiglu(gate, up) {
            return Ok(false);
        }
        Self::exact_swiglu(ctx, stream, gate, up, input, output)?;
        Ok(true)
    }

    /// Single-pass exact fused SwiGLU projection: `y[r] = (up[r] . x) * silu(gate[r] . x)`.
    /// Reads `x` once into shared memory and skips the intermediate gate/up buffer round-trip.
    pub(crate) fn exact_swiglu(
        ctx: &CudaContext,
        stream: &DeviceStream,
        gate: &NativeWeight,
        up: &NativeWeight,
        input: DeviceRange<'_>,
        output: DeviceRange<'_>,
    ) -> Result<(), EngError> {
        if !Self::can_exact_swiglu(gate, up) {
            return Err(EngError::BadRequest(
                "exact fused SwiGLU requires matching non-expert gate and up matrices".into(),
            ));
        }
        let gate_lease = gate.acquire_active_vmm_lease()?;
        let up_lease = match up.acquire_active_vmm_lease() {
            Ok(lease) => lease,
            Err(err) => {
                let _ = gate.finish_vmm_lease(ctx, stream, gate_lease);
                return Err(err);
            }
        };
        let res = (|| -> Result<(), EngError> {
            ctx.matvec_gguf_f32_glu(
                stream,
                DenseF32GluCall {
                    ty: gate.quant(),
                    up: up.active_range(up_lease.as_ref())?,
                    gate: gate.active_range(gate_lease.as_ref())?,
                    x: input,
                    y: output,
                    k: gate.k(),
                    rows: gate.n_rows(),
                },
            )
        })();
        let gate_fence = gate.finish_vmm_lease(ctx, stream, gate_lease);
        let up_fence = up.finish_vmm_lease(ctx, stream, up_lease);
        res?;
        gate_fence?;
        up_fence
    }

    /// Opt into q8_1 activation arithmetic. Verify both launches before writing scratch.
    pub(crate) fn quantized(
        &self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        scratch: DeviceRange<'_>,
    ) -> Result<(), EngError> {
        self.require_matrix()?;
        ctx.validate_native_projection(self.weight, self.input, scratch, self.output)?;
        ctx.quantize_q8_1(
            stream,
            QuantizeCall {
                x: self.input,
                y: scratch,
                k: self.weight.k(),
                ncols: 1,
            },
        )?;
        ctx.matvec_native(stream, self.weight, scratch, self.output, 1)
    }
}

#[cfg(all(test, feature = "native-cuda", target_os = "linux"))]
mod native_row_tests;

/// What the projections of one step share. `family` names the model in refusals.
pub(crate) struct StepIo<'a, D: Device = DefaultDevice> {
    pub(crate) family: &'static str,
    pub(crate) ctx: &'a D::Context,
    pub(crate) stream: &'a D::Stream,
    pub(crate) weights: &'a D::Weights,
    /// Tensors the model derived at load, looked up by name before the load's.
    pub(crate) derived: Option<&'a D::Weights>,
    /// Scratch of the batched product: the q8_1 rows of its input.
    pub(crate) product_q8: &'a D::Buffer,
    /// Scratch of the batched product: its fix-up words.
    pub(crate) fixup: &'a D::Buffer,
    /// Projections of Q4_K and Q6_K weights read the f32 rows and decode every weight value,
    /// without a q8_1 step. That path is slower and serves as the accuracy reference of the
    /// quantized routes.
    pub(crate) exact: bool,
}

impl<D: Device> Clone for StepIo<'_, D> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<D: Device> Copy for StepIo<'_, D> {}

/// Where a projection writes: row `t` lands at `col_off` of row `t` of `dst`, whose rows are
/// `ld` floats apart.
pub(crate) struct Out<'b, D: Device = DefaultDevice> {
    pub(crate) dst: D::Range<'b>,
    pub(crate) ld: usize,
    pub(crate) col_off: usize,
}

impl<D: Device> Clone for Out<'_, D> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<D: Device> Copy for Out<'_, D> {}

impl<'b, D: Device> Out<'b, D> {
    /// `n` rows of `width` floats back to back at the beginning of `buffer`.
    pub(crate) fn packed(buffer: &'b D::Buffer, n: usize, width: usize) -> Result<Self, EngError> {
        Ok(Self {
            dst: D::buffer_range(buffer, 0, n * width * 4)?,
            ld: width,
            col_off: 0,
        })
    }
}

impl<'a, D: Device> StepIo<'a, D> {
    pub(crate) fn map(&self) -> Map<'a, D> {
        Map {
            family: self.family,
            weights: self.weights,
            derived: self.derived,
        }
    }

    /// The tensor `name`, resident in the blocks of its file type.
    pub(crate) fn native(&self, name: &str) -> Result<&'a D::Weight, EngError> {
        self.map().native(name)
    }

    /// The tensor `name`, resident as its raw bytes.
    pub(crate) fn raw(&self, name: &str) -> Result<D::Range<'a>, EngError> {
        self.map().raw(name)
    }

    /// The tensor `name`, resident as raw F16 or BF16 bytes together with its element type.
    pub(crate) fn raw_half(&self, name: &str) -> Result<(D::Range<'a>, HalfDtype), EngError> {
        self.map().raw_half(name)
    }

    /// The norm of `n` rows: the f32 rows into `y` and (on CUDA) their q8_1 rows into `q8_out`.
    pub(crate) fn norm(
        &self,
        n: usize,
        norm: Norm<'_, '_, D>,
        y: D::Range<'_>,
        q8_out: D::Range<'_>,
    ) -> Result<(), EngError> {
        D::norm(self, n, norm, y, q8_out)
    }

    /// [`Self::norm`] skipping `q8_1` packing with no downstream op consuming `q8_out`.
    pub(crate) fn norm_f32(
        &self,
        n: usize,
        norm: Norm<'_, '_, D>,
        y: D::Range<'_>,
        q8_out: D::Range<'_>,
    ) -> Result<(), EngError> {
        D::norm_f32(self, n, norm, y, q8_out)
    }

    /// Whether `project_role_into` consumes `x.q8` for `(role, weight, n)`.
    pub(crate) fn role_reads_q8(&self, role: &str, weight: &D::Weight, n: usize) -> bool {
        D::role_reads_q8(self, role, weight, n)
    }

    /// [`Self::norm`] of whole buffers with no added rows.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn norm_rows(
        &self,
        n: usize,
        d: usize,
        eps: f32,
        x: &D::Buffer,
        weight: D::Range<'_>,
        y: &D::Buffer,
        q8_out: &D::Buffer,
    ) -> Result<(), EngError> {
        let x = D::buffer_range(x, 0, n * d * 4)?;
        let norm = Norm {
            d,
            eps,
            x,
            delta: None,
            weight,
        };
        self.norm(
            n,
            norm,
            D::buffer_range(y, 0, n * d * 4)?,
            D::buffer_range(q8_out, 0, q8(d, n))?,
        )
    }

    /// `y[t] = W x[t]` for `n` rows of the tensor `name`, tagged with a role for
    /// `FIFI_CUDA_DECODE_DQ_ROLES` routing.
    pub(crate) fn mv_role(
        &self,
        role: &str,
        name: &str,
        x: Rows<'_, D>,
        y: &D::Buffer,
        n: usize,
    ) -> Result<(), EngError> {
        let weight = self.native(name)?;
        self.project_role_into(
            role,
            weight,
            x,
            n,
            Out::packed(y, n, D::weight_rows(weight))?,
        )
    }

    /// `y[t] = W x[t]` for `n` rows, written back to back into `y`.
    pub(crate) fn project(
        &self,
        weight: &D::Weight,
        x: Rows<'_, D>,
        y: &D::Buffer,
        n: usize,
    ) -> Result<(), EngError> {
        self.project_into(weight, x, n, Out::packed(y, n, D::weight_rows(weight))?)
    }

    /// Projection with an explicit role tag for opt-in `FIFI_CUDA_DECODE_DQ_ROLES` routing.
    pub(crate) fn project_role_into(
        &self,
        role: &str,
        weight: &D::Weight,
        x: Rows<'_, D>,
        n: usize,
        out: Out<'_, D>,
    ) -> Result<(), EngError> {
        D::project_role_into(self, role, weight, x, n, out)
    }

    /// `y[t] = W x[t]` for `n` rows into `out`.
    pub(crate) fn project_into(
        &self,
        weight: &D::Weight,
        x: Rows<'_, D>,
        n: usize,
        out: Out<'_, D>,
    ) -> Result<(), EngError> {
        D::project_into(self, weight, x, n, out)
    }

    /// Whether the projection of `n` rows through `weight`, written back to back, reads the
    /// q8_1 rows of its input.
    pub(crate) fn reads_q8(&self, weight: &D::Weight, x: Rows<'_, D>, n: usize) -> bool {
        D::reads_q8(self, weight, x, n)
    }
}

impl StepIo<'_, DefaultDevice> {
    pub(crate) fn whole<'b>(
        buffer: &'b DefaultBuffer,
    ) -> Result<<DefaultDevice as Device>::Range<'b>, EngError> {
        DefaultDevice::buffer_range(buffer, 0, DefaultDevice::buffer_bytes(buffer))
    }
}

/// Vulkan backend marker implementing [`Device`].
///
/// Stage 0 compiles the contract implementation and its tests. No family runner constructs the
/// marker before the runner stage.
#[cfg(feature = "native-vulkan")]
#[allow(
    dead_code,
    reason = "the first family runner that selects the Vulkan device constructs the marker, and that runner belongs to the stage after Stage 0"
)]
#[derive(Clone, Copy)]
pub(crate) struct Vulkan;

/// The refusal of an operation that the Vulkan tree of Stage 0 does not serve.
#[cfg(feature = "native-vulkan")]
#[allow(
    dead_code,
    reason = "the refused methods of the contract are its only callers, and the marker is not constructed before the runner stage"
)]
fn vulkan_unsupported(operation: &'static str) -> EngError {
    EngError::Backend {
        operation,
        message: "the Vulkan tree of Stage 0 does not serve this operation".to_owned(),
    }
}

/// The Vulkan implementation of [`Device`].
///
/// Serves buffer, range, copy, zero, RMSNorm, `F32`/`Q8_0`/`Q4_K`/`Q6_K` projections, row add,
/// SwiGLU, dense `F32` head, and causal GQA attention over packed `fp16` KV caches. Other
/// operations return a `Backend` error that names them.
#[cfg(feature = "native-vulkan")]
#[allow(unused_variables)]
impl Device for Vulkan {
    type Context = VulkanContext;
    type Stream = VulkanFrame;
    type Weights = VulkanWeights;
    type Buffer = VulkanBuffer;
    type Range<'b> = VulkanRange<'b>;
    type Weight = VulkanWeight;
    type DenseDtype = VulkanDenseDtype;
    type ExpertPicks<'a> = VulkanUnsupported<'a>;
    type PrepShape = VulkanUnsupported<'static>;
    type PrepMath = VulkanUnsupported<'static>;
    type PrepPos<'a> = VulkanUnsupported<'a>;
    type RelativeAttentionShape = VulkanUnsupported<'static>;
    type RelativeKvFormat = VulkanUnsupported<'static>;
    type AnePending = VulkanUnsupported<'static>;

    fn buffer_bytes(buffer: &Self::Buffer) -> usize {
        buffer.size() as usize
    }

    fn range_bytes(range: Self::Range<'_>) -> usize {
        range.bytes()
    }

    fn buffer_range<'b>(
        buffer: &'b Self::Buffer,
        offset: usize,
        bytes: usize,
    ) -> Result<Self::Range<'b>, EngError> {
        VulkanRange::whole(buffer)
            .slice(offset, bytes)
            .ok_or_else(|| {
                EngError::BadRequest(format!(
                    "the range of {bytes} bytes at offset {offset} is outside the buffer of {} bytes",
                    buffer.size()
                ))
            })
    }

    fn range_slice<'b>(
        range: Self::Range<'b>,
        offset: usize,
        bytes: usize,
    ) -> Result<Self::Range<'b>, EngError> {
        range.slice(offset, bytes).ok_or_else(|| {
            EngError::BadRequest(format!(
                "the range of {bytes} bytes at offset {offset} is outside the range of {} bytes",
                range.bytes()
            ))
        })
    }

    fn zero_buffer(buffer: &Self::Buffer, stream: &Self::Stream) -> Result<(), EngError> {
        buffer.zero(stream)
    }

    fn weight_rows(weight: &Self::Weight) -> usize {
        weight.n_rows()
    }

    fn weight_k(weight: &Self::Weight) -> usize {
        weight.k()
    }

    fn native<'a>(
        weights: &'a Self::Weights,
        family: &str,
        name: &str,
    ) -> Result<&'a Self::Weight, EngError> {
        weights.native(family, name)
    }

    fn raw_range<'a>(
        weights: &'a Self::Weights,
        derived: Option<&'a Self::Weights>,
        family: &str,
        name: &str,
    ) -> Result<Self::Range<'a>, EngError> {
        match derived {
            Some(derived) if derived.has_raw(name) => derived.raw(family, name),
            _ => weights.raw(family, name),
        }
    }

    fn raw_half<'a>(
        _weights: &'a Self::Weights,
        _derived: Option<&'a Self::Weights>,
        _family: &str,
        _name: &str,
    ) -> Result<(Self::Range<'a>, HalfDtype), EngError> {
        Err(vulkan_unsupported("raw_half"))
    }

    fn norm(
        io: &StepIo<'_, Self>,
        n: usize,
        norm: Norm<'_, '_, Self>,
        y: Self::Range<'_>,
        _q8_out: Self::Range<'_>,
    ) -> Result<(), EngError> {
        vulkan_ops::rms_norm_f32(
            io.ctx,
            io.stream,
            vulkan_ops::RmsNormCall {
                rows: n,
                n: norm.d,
                eps: norm.eps,
                add_one_weight: false,
                x: norm.x,
                delta: norm.delta,
                weight: norm.weight,
                out: y,
            },
        )
    }

    fn role_reads_q8(
        _io: &StepIo<'_, Self>,
        _role: &str,
        _weight: &Self::Weight,
        _n: usize,
    ) -> bool {
        false
    }

    fn reads_q8(
        _io: &StepIo<'_, Self>,
        _weight: &Self::Weight,
        _x: Rows<'_, Self>,
        _n: usize,
    ) -> bool {
        false
    }

    fn project_into(
        io: &StepIo<'_, Self>,
        weight: &Self::Weight,
        x: Rows<'_, Self>,
        n: usize,
        out: Out<'_, Self>,
    ) -> Result<(), EngError> {
        if n == 0 {
            return Err(EngError::BadRequest(format!(
                "{}: a Vulkan projection needs at least one row",
                io.family
            )));
        }
        let f32_rows = x.f32.ok_or_else(|| {
            EngError::BadRequest(format!(
                "{}: Vulkan projections require f32 activation rows",
                io.family
            ))
        })?;
        let (rows, k) = (weight.n_rows(), weight.k());
        let w_range = io.weights.weight_range(weight)?;
        let x_bytes = n
            .checked_mul(k)
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| EngError::BadRequest("projection input size overflows".to_owned()))?;
        let x_range = VulkanRange::whole(f32_rows)
            .slice(0, x_bytes)
            .ok_or_else(|| {
                EngError::BadRequest("projection input buffer is shorter than expected".to_owned())
            })?;
        match weight.encoding() {
            VulkanWeightEncoding::Q80 | VulkanWeightEncoding::Q4K | VulkanWeightEncoding::Q6K => {
                vulkan_ops::matvec_gguf(
                    io.ctx,
                    io.stream,
                    vulkan_ops::GgufMatvecCall {
                        weight,
                        w_range,
                        x: x_range,
                        y: out.dst,
                        n_tokens: n,
                        ld_y: out.ld,
                        col_off: out.col_off,
                    },
                )
            }
            VulkanWeightEncoding::F32 => {
                let align = io.ctx.capabilities().min_storage_buffer_offset_alignment;
                let row_bytes = k
                    .checked_mul(4)
                    .ok_or_else(|| EngError::BadRequest("F32 input row overflows".to_owned()))?;
                let out_bytes = rows
                    .checked_mul(4)
                    .ok_or_else(|| EngError::BadRequest("F32 output row overflows".to_owned()))?;
                for tok in 0..n {
                    let x_off = tok.checked_mul(row_bytes).ok_or_else(|| {
                        EngError::BadRequest("F32 input offset overflows".to_owned())
                    })?;
                    let y_off = tok
                        .checked_mul(out.ld)
                        .and_then(|v| v.checked_add(out.col_off))
                        .and_then(|v| v.checked_mul(4))
                        .ok_or_else(|| {
                            EngError::BadRequest("F32 output offset overflows".to_owned())
                        })?;
                    if !(x_off as u64).is_multiple_of(align)
                        || !(y_off as u64).is_multiple_of(align)
                    {
                        return Err(EngError::BadRequest(format!(
                            "F32 projection slice offsets ({x_off}, {y_off}) violate min_storage_buffer_offset_alignment ({align})"
                        )));
                    }
                    let x_tok = x_range.slice(x_off, row_bytes).ok_or_else(|| {
                        EngError::BadRequest("projection token input out of range".to_owned())
                    })?;
                    let y_tok = out.dst.slice(y_off, out_bytes).ok_or_else(|| {
                        EngError::BadRequest("projection token output out of range".to_owned())
                    })?;
                    vulkan_matvec::dense_matvec_f32_on(
                        io.ctx, io.stream, w_range, x_tok, y_tok, rows, k,
                    )?;
                }
                Ok(())
            }
        }
    }

    fn row_add(
        io: &StepIo<'_, Self>,
        out: Self::Range<'_>,
        x: Self::Range<'_>,
        y: Self::Range<'_>,
        len: usize,
    ) -> Result<(), EngError> {
        vulkan_elementwise::row_add_f32_on(io.ctx, io.stream, x, y, out, len)
    }

    fn swiglu_join(
        io: &StepIo<'_, Self>,
        n: usize,
        width: usize,
        scratch: ffn::Scratch<'_, Self>,
        _q8_rows: bool,
    ) -> Result<(), EngError> {
        let act_f32 = scratch.act.f32.ok_or_else(|| {
            EngError::BadRequest(format!("{}: the swiglu rows need f32 scratch", io.family))
        })?;
        let out_bytes = n
            .checked_mul(width)
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| EngError::BadRequest("swiglu output size overflows".to_owned()))?;
        let out = VulkanRange::whole(act_f32)
            .slice(0, out_bytes)
            .ok_or_else(|| EngError::BadRequest("swiglu output buffer is too short".to_owned()))?;
        vulkan_ops::swiglu_f32(
            io.ctx,
            io.stream,
            vulkan_ops::SwigluCall {
                rows: n,
                n_ff: width,
                gate_offset: scratch.gate.col_off,
                up_offset: scratch.up.col_off,
                ld_gate: scratch.gate.ld,
                ld_up: scratch.up.ld,
                ld_out: width,
                gate: scratch.gate.dst,
                up: scratch.up.dst,
                out,
            },
        )
    }

    fn gelu_tanh_join(
        io: &StepIo<'_, Self>,
        n: usize,
        width: usize,
        scratch: ffn::Scratch<'_, Self>,
        q8_rows: bool,
    ) -> Result<(), EngError> {
        Err(vulkan_unsupported("gelu_tanh_join"))
    }

    fn situ_join(
        io: &StepIo<'_, Self>,
        n: usize,
        width: usize,
        beta: f32,
        linear_beta: f32,
        scratch: ffn::Scratch<'_, Self>,
    ) -> Result<(), EngError> {
        Err(vulkan_unsupported("situ_join"))
    }

    fn dense_head(
        io: &StepIo<'_, Self>,
        codes: Self::Range<'_>,
        dtype: Self::DenseDtype,
        rows: usize,
        cols: usize,
        input: Self::Range<'_>,
        logits: &Self::Buffer,
    ) -> Result<(), EngError> {
        let out_bytes = rows
            .checked_mul(4)
            .ok_or_else(|| EngError::BadRequest("dense_head output size overflows".to_owned()))?;
        let out = VulkanRange::whole(logits)
            .slice(0, out_bytes)
            .ok_or_else(|| {
                EngError::BadRequest("dense_head logits buffer is too short".to_owned())
            })?;
        match dtype {
            VulkanDenseDtype::F32 => {
                vulkan_matvec::dense_matvec_f32_on(io.ctx, io.stream, codes, input, out, rows, cols)
            }
        }
    }

    fn softcap_in_place(
        io: &StepIo<'_, Self>,
        logits: Self::Range<'_>,
        vocab: usize,
        cap: f32,
    ) -> Result<(), EngError> {
        Err(vulkan_unsupported("softcap_in_place"))
    }

    fn copy_device(
        ctx: &Self::Context,
        stream: &Self::Stream,
        src: Self::Range<'_>,
        dst: Self::Range<'_>,
    ) -> Result<(), EngError> {
        VulkanBuffer::copy_on(stream, src, dst)
    }

    #[allow(clippy::too_many_arguments)]
    fn depth_mix_states(
        ctx: &Self::Context,
        stream: &Self::Stream,
        state: Self::Range<'_>,
        query: Option<Self::Range<'_>>,
        gamma: Option<Self::Range<'_>>,
        out: Self::Range<'_>,
        health: Self::Range<'_>,
        shape: DepthMixShape,
        states: DepthStates,
    ) -> Result<(), EngError> {
        Err(vulkan_unsupported("depth_mix_states"))
    }

    fn depth_mix_jobs(
        ctx: &Self::Context,
        stream: &Self::Stream,
        jobs: &[DepthMixJob<'_, '_, Self>],
        health: Self::Range<'_>,
        width: usize,
        eps: f32,
    ) -> Result<(), EngError> {
        Err(vulkan_unsupported("depth_mix_jobs"))
    }

    #[allow(clippy::too_many_arguments)]
    fn depth_seal_states(
        ctx: &Self::Context,
        stream: &Self::Stream,
        state: Self::Range<'_>,
        next: Self::Range<'_>,
        health: Self::Range<'_>,
        shape: DepthStreamShape,
        states: DepthStates,
    ) -> Result<(), EngError> {
        Err(vulkan_unsupported("depth_seal_states"))
    }

    fn depth_add_states(
        ctx: &Self::Context,
        stream: &Self::Stream,
        state: Self::Range<'_>,
        row: Self::Range<'_>,
        health: Self::Range<'_>,
        width: usize,
        states: DepthStates,
    ) -> Result<(), EngError> {
        Err(vulkan_unsupported("depth_add_states"))
    }

    #[allow(clippy::too_many_arguments)]
    fn short_conv_row(
        ctx: &Self::Context,
        stream: &Self::Stream,
        input: Self::Range<'_>,
        taps: Self::Range<'_>,
        history: Self::Range<'_>,
        out: Self::Range<'_>,
        add: Option<Self::Range<'_>>,
        health: Self::Range<'_>,
        width: usize,
        taps_len: usize,
    ) -> Result<(), EngError> {
        Err(vulkan_unsupported("short_conv_row"))
    }

    #[allow(clippy::too_many_arguments)]
    fn router_sigmoid(
        io: &StepIo<'_, Self>,
        shape: RouteShape,
        x: Self::Range<'_>,
        w: Self::Range<'_>,
        bias: Option<Self::Range<'_>>,
        rule: moe::SigmoidRule,
        logits: Self::Range<'_>,
        ids: Self::Range<'_>,
        weights: Self::Range<'_>,
        status: Self::Range<'_>,
    ) -> Result<(), EngError> {
        Err(vulkan_unsupported("router_sigmoid"))
    }

    #[allow(clippy::too_many_arguments)]
    fn router_softmax(
        io: &StepIo<'_, Self>,
        shape: RouteShape,
        x: Self::Range<'_>,
        w: Self::Range<'_>,
        w_shared: Option<Self::Range<'_>>,
        logits: Self::Range<'_>,
        ids: Self::Range<'_>,
        weights: Self::Range<'_>,
        shared_gate: Option<Self::Range<'_>>,
        status: Self::Range<'_>,
    ) -> Result<(), EngError> {
        Err(vulkan_unsupported("router_softmax"))
    }

    fn matvec_expert(
        io: &StepIo<'_, Self>,
        weight: &Self::Weight,
        x: ExpertInput<'_, Self>,
        ids: Self::Range<'_>,
        y: Self::Range<'_>,
        step: ExpertStep,
    ) -> Result<(), EngError> {
        Err(vulkan_unsupported("matvec_expert"))
    }

    fn moe_combine(
        io: &StepIo<'_, Self>,
        shape: CombineDims,
        res: Self::Range<'_>,
        down: Self::Range<'_>,
        weights: Self::Range<'_>,
        shared: Option<(Self::Range<'_>, Self::Range<'_>)>,
        out: Self::Range<'_>,
    ) -> Result<(), EngError> {
        Err(vulkan_unsupported("moe_combine"))
    }

    fn relative_query_heads(shape: Self::RelativeAttentionShape) -> usize {
        0
    }

    #[allow(clippy::too_many_arguments)]
    fn relative_prep_row<'a>(
        ctx: &Self::Context,
        stream: &Self::Stream,
        ranges: [Self::Range<'a>; 15],
        shape: Self::PrepShape,
        history: usize,
        math: Self::PrepMath,
        pos: Self::PrepPos<'a>,
    ) -> Result<(), EngError> {
        Err(vulkan_unsupported("relative_prep_row"))
    }

    fn relative_attention_row<'a>(
        ctx: &Self::Context,
        stream: &Self::Stream,
        shape: Self::RelativeAttentionShape,
        kv_format: Self::RelativeKvFormat,
        hadamard_sign_seed: Option<u64>,
        ranges: [Self::Range<'a>; 12],
        split: Option<(Self::Range<'a>, usize)>,
    ) -> Result<(), EngError> {
        Err(vulkan_unsupported("relative_attention_row"))
    }

    #[allow(clippy::too_many_arguments)]
    fn dense_matvec_row(
        ctx: &Self::Context,
        stream: &Self::Stream,
        dtype: Self::DenseDtype,
        rows: usize,
        cols: usize,
        w: Self::Range<'_>,
        x: Self::Range<'_>,
        y: Self::Range<'_>,
    ) -> Result<(), EngError> {
        match dtype {
            VulkanDenseDtype::F32 => {
                vulkan_matvec::dense_matvec_f32_on(ctx, stream, w, x, y, rows, cols)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn gdn_conv_strided(
        ctx: &Self::Context,
        stream: &Self::Stream,
        m: usize,
        channels: usize,
        ld: usize,
        proj: Self::Range<'_>,
        weights: Self::Range<'_>,
        state: Self::Range<'_>,
        out: Self::Range<'_>,
    ) -> Result<(), EngError> {
        Err(vulkan_unsupported("gdn_conv_strided"))
    }

    #[allow(clippy::too_many_arguments)]
    fn gdn_delta_heads(
        io: &StepIo<'_, Self>,
        shape: delta::HeadsShape,
        conv: Self::Range<'_>,
        proj: Self::Range<'_>,
        a: Self::Range<'_>,
        dt_bias: Self::Range<'_>,
        norm_w: Self::Range<'_>,
        state: Self::Range<'_>,
        out: Self::Range<'_>,
    ) -> Result<(), EngError> {
        Err(vulkan_unsupported("gdn_delta_heads"))
    }

    #[allow(clippy::too_many_arguments)]
    fn rotary_attend(
        io: &StepIo<'_, Self>,
        dims: attend::Dims,
        cache: attend::Cache<'_, Self>,
        q8: Option<attend::Q8Attend<'_, Self>>,
        ld: usize,
        n: usize,
        at: attend::At<'_, Self>,
        has_gate: bool,
        proj: Self::Range<'_>,
        norms: Option<(Self::Range<'_>, Self::Range<'_>)>,
        inv_freq: Option<Self::Range<'_>>,
        sinks: Option<Self::Range<'_>>,
        query: Self::Range<'_>,
        _part: &Self::Buffer,
        attended: Self::Range<'_>,
    ) -> Result<(), EngError> {
        if q8.is_some() {
            return Err(EngError::BadRequest(format!(
                "{}: Vulkan Q8 rotary attention is not implemented",
                io.family
            )));
        }
        let (q_norm, k_norm) = match norms {
            Some((qn, kn)) => (Some(qn), Some(kn)),
            None => (None, None),
        };
        let (prep_pos, decode_kv_len) = match at {
            attend::At::Row {
                pos,
                kv_len,
                status,
            } => (
                vulkan_ops::PrepPosition::Device { pos, status },
                vulkan_ops::DecodeKvLen::Device(kv_len),
            ),
            attend::At::Chunk { p0, .. } => {
                let p0_i32 = i32::try_from(p0).map_err(|_| {
                    EngError::BadRequest(format!("{}: chunk p0 {p0} exceeds i32::MAX", io.family))
                })?;
                let kv_len_i32 = p0_i32.checked_add(1).ok_or_else(|| {
                    EngError::BadRequest(format!("{}: chunk p0 {p0} overflows kv_len", io.family))
                })?;
                (
                    vulkan_ops::PrepPosition::Immediate(p0_i32),
                    vulkan_ops::DecodeKvLen::Immediate(kv_len_i32),
                )
            }
        };
        let k_cache = VulkanRange::whole(cache.k);
        let v_cache = VulkanRange::whole(cache.v);
        vulkan_ops::attn_prep_rope(
            io.ctx,
            io.stream,
            vulkan_ops::AttnPrepCall {
                m: n,
                n_head: dims.heads,
                n_kv_head: dims.kv_heads,
                head_dim: dims.head_dim,
                n_rot: dims.rot_dims,
                ld,
                rows: cache.rows,
                ring: cache.ring,
                has_gate,
                eps: dims.eps,
                rope_base: dims.freq_base,
                proj,
                q_norm,
                k_norm,
                inv_freq,
                position: prep_pos,
                k_cache,
                v_cache,
                q_out: query,
            },
        )?;
        vulkan_ops::attn_decode_gqa(
            io.ctx,
            io.stream,
            vulkan_ops::AttnDecodeCall {
                m: n,
                n_head: dims.heads,
                n_kv_head: dims.kv_heads,
                head_dim: dims.head_dim,
                ld,
                cache_rows: cache.rows,
                window: cache.window.unwrap_or(0),
                ring: cache.ring,
                scale: dims.scale,
                has_gate,
                kv_len: decode_kv_len,
                q: query,
                k_cache,
                v_cache,
                proj: has_gate.then_some(proj),
                sinks,
                out: attended,
            },
        )
    }
}

/// CUDA backend marker implementing [`Device`].
#[cfg(feature = "native-cuda")]
#[derive(Clone, Copy)]
pub(crate) struct Cuda;

#[cfg(feature = "native-cuda")]
struct RotaryAttendArgs<'a> {
    dims: attend::Dims,
    cache: attend::Cache<'a, Cuda>,
    ld: usize,
    n: usize,
    has_gate: bool,
    proj: DeviceRange<'a>,
    norms: Option<(DeviceRange<'a>, DeviceRange<'a>)>,
    inv_freq: Option<DeviceRange<'a>>,
    sinks: Option<DeviceRange<'a>>,
    query: DeviceRange<'a>,
    part: &'a DeviceBuffer,
    attended: DeviceRange<'a>,
    rope: CudaRopeParams,
    slot: CudaSlotMode,
    span: CudaAttnSpan,
}

#[cfg(feature = "native-cuda")]
#[derive(Clone, Copy)]
struct RowPos<'a> {
    pos: DeviceRange<'a>,
    kv_len: DeviceRange<'a>,
    status: DeviceRange<'a>,
}

#[cfg(feature = "native-cuda")]
struct PackedKvSetup<'a> {
    k_rows: DeviceRange<'a>,
    v_rows: DeviceRange<'a>,
    k_plane: KvPackedPlane<'a>,
    v_plane: KvPackedPlane<'a>,
    k_sink: Option<DeviceRange<'a>>,
    v_sink: Option<DeviceRange<'a>>,
    sign_seed: u64,
    sink_tokens: usize,
}

#[cfg(feature = "native-cuda")]
struct ChunkPrepared<'a> {
    storage: AttnKvStorage,
    kv_views: Option<[AttnKvView<'a>; 2]>,
    k_cache: DeviceRange<'a>,
    v_cache: DeviceRange<'a>,
}

#[cfg(feature = "native-cuda")]
impl Cuda {
    fn decode_dq(role: &str, weight: &NativeWeight, n: usize) -> bool {
        n <= MATVEC_ROWS && crate::kernels::cuda::resident::matvec_dq::serves_role(role, weight)
    }

    fn prepare_packed_kv<'a>(
        cache: attend::Cache<'a, Cuda>,
        q8_cfg: &attend::Q8Attend<'a, Cuda>,
        hkv: usize,
        hd: usize,
        n: usize,
    ) -> Result<PackedKvSetup<'a>, EngError> {
        let cache_rows = cache.rows;
        let k_mode = KvPackedPlaneMode::from_kv_format(q8_cfg.k_format)?;
        let v_mode = KvPackedPlaneMode::from_kv_format(q8_cfg.v_format)?;
        let (k_lo_b, k_hi_b, k_sc_b) = k_mode.plane_buffer_bytes(hkv, cache_rows, hd)?;
        let (v_lo_b, v_hi_b, v_sc_b) = v_mode.plane_buffer_bytes(hkv, cache_rows, hd)?;
        let k_rows = q8_cfg.k_rows.range(0, n * hkv * hd * 4)?;
        let v_rows = q8_cfg.v_rows.range(0, n * hkv * hd * 4)?;
        let k_plane = KvPackedPlane {
            mode: k_mode,
            lo: cache.k.range(0, k_lo_b)?,
            hi: (k_hi_b > 0)
                .then(|| cache.k.range(q8_cfg.k_hi_offset, k_hi_b))
                .transpose()?,
            scales: cache.k.range(q8_cfg.scales_offset, k_sc_b)?,
        };
        let v_plane = KvPackedPlane {
            mode: v_mode,
            lo: cache.v.range(0, v_lo_b)?,
            hi: (v_hi_b > 0)
                .then(|| cache.v.range(q8_cfg.v_hi_offset, v_hi_b))
                .transpose()?,
            scales: cache.v.range(q8_cfg.v_scales_offset, v_sc_b)?,
        };
        let tx = q8_cfg.kv_transform;
        let sink_tokens = tx.sink_tokens();
        let (k_sink, v_sink) = if sink_tokens > 0 {
            let sb = sink_sidecar_plane_bytes(hkv, sink_tokens, hd)?;
            (
                Some(cache.k.range(q8_cfg.k_sink_offset, sb)?),
                Some(cache.v.range(q8_cfg.v_sink_offset, sb)?),
            )
        } else {
            (None, None)
        };
        let sign_seed = if tx.uses_hadamard() {
            tx.layer_seed(cache.slot)
        } else {
            HADAMARD_SKIP_SEED
        };
        Ok(PackedKvSetup {
            k_rows,
            v_rows,
            k_plane,
            v_plane,
            k_sink,
            v_sink,
            sign_seed,
            sink_tokens,
        })
    }

    fn rotary_row_q8(
        io: &StepIo<'_, Cuda>,
        args: &RotaryAttendArgs<'_>,
        q8_cfg: attend::Q8Attend<'_, Cuda>,
        row: RowPos<'_>,
        attended_q8: Option<&DeviceBuffer>,
    ) -> Result<bool, EngError> {
        let (hq, hkv, hd) = (args.dims.heads, args.dims.kv_heads, args.dims.head_dim);
        let cache_rows = args.cache.rows;
        if hq != 8 * hkv && hq != 4 * hkv && !(hd == 128 && hq == 16 * hkv) {
            return Err(EngError::BadRequest(format!(
                "{}: no one-row q8 attention for {hq} query heads per {hkv} kv heads (head_dim={hd})",
                io.family
            )));
        }
        if let Some(cow) = q8_cfg.cow {
            return cow
                .rotary_row(
                    io,
                    args.dims,
                    args.cache.slot,
                    cache_rows,
                    q8_cfg,
                    args.ld,
                    args.n,
                    args.has_gate,
                    args.proj,
                    args.norms,
                    args.inv_freq,
                    args.query,
                    args.part,
                    args.attended,
                    row.pos,
                    row.status,
                )
                .map(|()| false);
        }
        if let Some((exec, p0)) = q8_cfg.dormant {
            if args.sinks.is_some() || args.cache.ring > 0 || args.cache.window.is_some() {
                return Err(EngError::BadRequest(format!(
                    "{}: dormant Q8 attention requires rotary linear caches without sinks",
                    io.family
                )));
            }
            let Some(inv_freq) = args.inv_freq else {
                return Err(EngError::BadRequest(format!(
                    "{}: dormant Q8 attention requires RoPE frequencies",
                    io.family
                )));
            };
            return exec
                .rotary_row(
                    io,
                    args.dims,
                    args.cache,
                    q8_cfg,
                    args.ld,
                    args.n,
                    p0,
                    args.has_gate,
                    args.proj,
                    args.norms,
                    Some(inv_freq),
                    args.query,
                    args.part,
                    args.attended,
                    row.pos,
                    row.kv_len,
                    row.status,
                )
                .map(|()| false);
        }
        let use_packed =
            super::is_packed_kv_pair(crate::family::kv_format::KvPlanePair::asymmetric(
                q8_cfg.k_format,
                q8_cfg.v_format,
                q8_cfg.kv_transform,
            ));
        if use_packed {
            return Self::rotary_row_packed(io, args, &q8_cfg, row);
        }
        Self::rotary_row_int8(io, args, &q8_cfg, row, attended_q8)
    }

    fn rotary_row_packed(
        io: &StepIo<'_, Cuda>,
        args: &RotaryAttendArgs<'_>,
        q8_cfg: &attend::Q8Attend<'_, Cuda>,
        row: RowPos<'_>,
    ) -> Result<bool, EngError> {
        let (hq, hkv, hd) = (args.dims.heads, args.dims.kv_heads, args.dims.head_dim);
        let cache_rows = args.cache.rows;
        if args.cache.ring > 0 || args.cache.window.is_some() {
            return Err(EngError::BadRequest(format!(
                "{}: packed KV row decode requires linear caches (sliding-window rings use F16)",
                io.family
            )));
        }
        if q8_cfg.kv_transform.sink_tokens() > 0 && !q8_cfg.kv_transform.preserves_f16_sinks() {
            return Err(EngError::BadRequest(format!(
                "{}: packed KV row decode currently supports PreserveF16 sink sidecars only",
                io.family
            )));
        }
        let packed = Self::prepare_packed_kv(args.cache, q8_cfg, hkv, hd, args.n)?;
        io.ctx.attn_prep_rows(
            io.stream,
            CudaAttnPrepRowsCall {
                shape: CudaAttnPrepShape {
                    m: args.n,
                    n_head: hq,
                    n_kv_head: hkv,
                    head_dim: hd,
                    n_rot: args.dims.rot_dims,
                    has_gate: args.has_gate,
                    slot: args.slot,
                    rows: cache_rows,
                    ld: args.ld,
                },
                rope: args.rope,
                admit_pos: 0,
                proj: args.proj,
                norms: args.norms,
                k_rows: packed.k_rows,
                v_rows: packed.v_rows,
                q: args.query,
                pos: row.pos,
                status: row.status,
                inv_freq: args.inv_freq,
            },
        )?;
        io.ctx.kv_packed_pack(
            io.stream,
            KvPackedPackCall {
                k: packed.k_rows,
                v: packed.v_rows,
                k_plane: KvPackedPlane {
                    mode: packed.k_plane.mode,
                    lo: packed.k_plane.lo,
                    hi: packed.k_plane.hi,
                    scales: packed.k_plane.scales,
                },
                v_plane: KvPackedPlane {
                    mode: packed.v_plane.mode,
                    lo: packed.v_plane.lo,
                    hi: packed.v_plane.hi,
                    scales: packed.v_plane.scales,
                },
                k_sink: packed.k_sink,
                v_sink: packed.v_sink,
                pos_ptr: Some(row.pos),
                status_ptr: Some(row.status),
                sign_seed: packed.sign_seed,
                pos0: 0,
                rows: args.n,
                n_kv_head: hkv,
                head_dim: hd,
                cells: cache_rows,
                sink_tokens: packed.sink_tokens,
            },
        )?;
        let splits = args.dims.row_splits.clamp(1, 128);
        io.ctx
            .attn_packed_decode(
                io.stream,
                AttnPackedDecodeCall {
                    q: args.query,
                    k_plane: packed.k_plane,
                    v_plane: packed.v_plane,
                    k_sink: packed.k_sink,
                    v_sink: packed.v_sink,
                    part: args
                        .part
                        .range(0, attn_packed_part_bytes_for(args.n, hq, splits, hd)?)?,
                    out: args.attended,
                    kv_len_ptr: Some(row.kv_len),
                    proj: args.has_gate.then_some(args.proj),
                    learned_sinks: args.sinks,
                    sign_seed: packed.sign_seed,
                    scale: args.dims.scale,
                    m: args.n,
                    ld: if args.has_gate { args.ld } else { 0 },
                    n_head: hq,
                    n_kv_head: hkv,
                    head_dim: hd,
                    cells: cache_rows,
                    kv_len: 0,
                    splits,
                    sink_tokens: packed.sink_tokens,
                    apply_inverse_out: true,
                },
            )
            .map(|()| false)
    }

    fn rotary_row_int8(
        io: &StepIo<'_, Cuda>,
        args: &RotaryAttendArgs<'_>,
        q8_cfg: &attend::Q8Attend<'_, Cuda>,
        row: RowPos<'_>,
        attended_q8: Option<&DeviceBuffer>,
    ) -> Result<bool, EngError> {
        let (hq, hkv, hd) = (args.dims.heads, args.dims.kv_heads, args.dims.head_dim);
        let cache_rows = args.cache.rows;
        if args.cache.ring > 0 || args.cache.window.is_some() {
            return Err(EngError::BadRequest(format!(
                "{}: Int8G32 row decode requires linear caches (sliding-window rings use F16)",
                io.family
            )));
        }
        let code_bytes = cache_rows * hkv * hd;
        let scale_bytes = cache_rows * hkv * (hd / 32) * 2;
        let k_rows = q8_cfg.k_rows.range(0, args.n * hkv * hd * 4)?;
        let v_rows = q8_cfg.v_rows.range(0, args.n * hkv * hd * 4)?;
        let k_codes = args.cache.k.range(0, code_bytes)?;
        let k_scales = args.cache.k.range(q8_cfg.scales_offset, scale_bytes)?;
        let v_codes = args.cache.v.range(0, code_bytes)?;
        let v_scales = args.cache.v.range(q8_cfg.scales_offset, scale_bytes)?;
        io.ctx.attn_prep_rows(
            io.stream,
            CudaAttnPrepRowsCall {
                shape: CudaAttnPrepShape {
                    m: args.n,
                    n_head: hq,
                    n_kv_head: hkv,
                    head_dim: hd,
                    n_rot: args.dims.rot_dims,
                    has_gate: args.has_gate,
                    slot: args.slot,
                    rows: cache_rows,
                    ld: args.ld,
                },
                rope: args.rope,
                admit_pos: 0,
                proj: args.proj,
                norms: args.norms,
                k_rows,
                v_rows,
                q: args.query,
                pos: row.pos,
                status: row.status,
                inv_freq: args.inv_freq,
            },
        )?;
        let tx = q8_cfg.kv_transform;
        if tx.is_none() {
            io.ctx.kv8_append(
                io.stream,
                Kv8Shape::linear(args.n, hkv, hd, cache_rows, Kv8CodeScale::StoredHalf),
                Kv8Data {
                    k: k_rows,
                    v: v_rows,
                    k_codes,
                    k_scales,
                    v_codes,
                    v_scales,
                },
                row.pos,
                row.status,
            )?;
        } else if tx.uses_fused_kv8() {
            io.ctx.kv8_append_hadamard(
                io.stream,
                Kv8Shape::linear(args.n, hkv, hd, cache_rows, Kv8CodeScale::StoredHalf),
                Kv8Data {
                    k: k_rows,
                    v: v_rows,
                    k_codes,
                    k_scales,
                    v_codes,
                    v_scales,
                },
                row.pos,
                row.status,
                tx.layer_seed(args.cache.slot),
            )?;
        } else {
            return Err(EngError::BadRequest(format!(
                "loop step decode does not support KV transform {}",
                tx.tag()
            )));
        }
        let split = AttnSplit {
            max_splits: args.dims.row_splits,
            min_keys: AttnSplit::Q8.min_keys,
        };
        let call = AttnDecodeQ8Call {
            shape: AttnQ8Shape {
                m: args.n,
                n_head: hq,
                n_kv_head: hkv,
                head_dim: hd,
                cells: cache_rows,
                ld: args.ld,
            },
            span: args.span,
            split,
            scale: args.dims.scale,
            q: args.query,
            proj: args.has_gate.then_some(args.proj),
            k_codes,
            k_scales,
            v_codes,
            v_scales,
            kv_len: row.kv_len,
            part: args.part.range(
                0,
                attn_q8_part_bytes_for(args.n, hq, hd, args.dims.row_splits)?,
            )?,
            out: args.attended,
        };
        let hadamard_seed = if !tx.is_none() {
            if args.sinks.is_some() {
                return Err(EngError::Backend {
                    operation: "attn_decode_q8_hadamard",
                    message: "Hadamard Int8 KV decode with attention sinks is not supported"
                        .to_owned(),
                });
            }
            Some(tx.layer_seed(args.cache.slot))
        } else {
            None
        };
        let width = hq * hd;
        let q8_out = if width.is_multiple_of(512)
            && let Some(buf) = attended_q8
        {
            let need = q8_1_bytes(width, args.n)
                .ok_or_else(|| EngError::BadRequest("q8_1 attended row size overflow".into()))?;
            Some(buf.range(0, need)?)
        } else {
            None
        };
        if let Some(out_q8) = q8_out {
            io.ctx.attn_decode_q8_with_q8(
                io.stream,
                call,
                Some(out_q8),
                args.sinks,
                hadamard_seed,
            )?;
            return Ok(true);
        }
        if let Some(seed) = hadamard_seed {
            io.ctx.attn_decode_q8_hadamard(io.stream, call, seed)?;
            return Ok(false);
        }
        match args.sinks {
            Some(sinks) => io.ctx.attn_decode_q8_sinks(io.stream, call, sinks),
            None => io.ctx.attn_decode_q8(io.stream, call),
        }
        .map(|()| false)
    }

    fn rotary_row_f16(
        io: &StepIo<'_, Cuda>,
        args: &RotaryAttendArgs<'_>,
        row: RowPos<'_>,
    ) -> Result<bool, EngError> {
        let (_, hkv, hd) = (args.dims.heads, args.dims.kv_heads, args.dims.head_dim);
        let f16_bytes = args
            .cache
            .rows
            .checked_mul(hkv)
            .and_then(|v| v.checked_mul(hd))
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| {
                EngError::BadRequest(format!("{}: f16 cache byte size overflow", io.family))
            })?;
        let k_len = if args.cache.k.vmm().is_some() {
            f16_bytes
        } else {
            args.cache.k.bytes()
        };
        let v_len = if args.cache.v.vmm().is_some() {
            f16_bytes
        } else {
            args.cache.v.bytes()
        };
        let k_lease = args
            .cache
            .k
            .vmm()
            .map(|vmm| vmm.acquire_lease(0..k_len, vmm.backing_generation()))
            .transpose()?;
        let v_lease = args
            .cache
            .v
            .vmm()
            .map(|vmm| vmm.acquire_lease(0..v_len, vmm.backing_generation()))
            .transpose()?;
        let run_res = match args.cache.k.range_or_leased(k_lease.as_ref(), 0, k_len) {
            Ok(k_cache) => match args.cache.v.range_or_leased(v_lease.as_ref(), 0, v_len) {
                Ok(v_cache) => Self::run_row_f16(io, args, row, k_cache, v_cache),
                Err(e) => Err(e),
            },
            Err(e) => Err(e),
        };
        let k_fence = match (args.cache.k.vmm(), k_lease.as_ref()) {
            (Some(vmm), Some(l)) => vmm.record_lease_fence_if_not_capturing(io.ctx, l, io.stream),
            _ => Ok(None),
        };
        let v_fence = match (args.cache.v.vmm(), v_lease.as_ref()) {
            (Some(vmm), Some(l)) => vmm.record_lease_fence_if_not_capturing(io.ctx, l, io.stream),
            _ => Ok(None),
        };
        drop(v_lease);
        drop(k_lease);
        run_res?;
        k_fence?;
        v_fence?;
        Ok(false)
    }

    fn run_row_f16(
        io: &StepIo<'_, Cuda>,
        args: &RotaryAttendArgs<'_>,
        row: RowPos<'_>,
        k_cache: DeviceRange<'_>,
        v_cache: DeviceRange<'_>,
    ) -> Result<(), EngError> {
        let (hq, hkv, hd) = (args.dims.heads, args.dims.kv_heads, args.dims.head_dim);
        let cache_rows = args.cache.rows;
        io.ctx.attn_prep(
            io.stream,
            CudaAttnPrepCall {
                shape: CudaAttnPrepShape {
                    m: args.n,
                    n_head: hq,
                    n_kv_head: hkv,
                    head_dim: hd,
                    n_rot: args.dims.rot_dims,
                    has_gate: args.has_gate,
                    slot: args.slot,
                    rows: cache_rows,
                    ld: args.ld,
                },
                rope: args.rope,
                admit_pos: 0,
                proj: args.proj,
                norms: args.norms,
                k_cache,
                v_cache,
                q: args.query,
                pos: row.pos,
                status: row.status,
                inv_freq: args.inv_freq,
            },
        )?;
        #[cfg(all(test, feature = "native-cuda"))]
        if super::derived_attention::cuda_eval::is_active() {
            if args.cache.ring > 0 || args.cache.window.is_some() {
                return Err(EngError::BadRequest(format!(
                    "{}: derived eval requires linear caches",
                    io.family
                )));
            }
            if super::derived_attention::cuda_eval::decode_attend_if_active(
                io.ctx,
                io.stream,
                args.cache.slot,
                args.n,
                hq,
                hkv,
                hd,
                cache_rows,
                args.ld,
                args.dims.scale,
                args.has_gate,
                k_cache,
                v_cache,
                args.query,
                args.has_gate.then_some(args.proj),
                args.sinks,
                row.pos,
                row.kv_len,
                args.attended,
            )? {
                return Ok(());
            }
        }
        if args.n == 1
            && args.cache.window.is_none()
            && super::derived_attention::cuda_runtime::decode_attend_one_if_active(
                io.ctx,
                io.stream,
                args.cache.slot,
                hq,
                hkv,
                hd,
                cache_rows,
                args.ld,
                args.dims.scale,
                args.has_gate,
                k_cache,
                v_cache,
                args.query,
                args.has_gate.then_some(args.proj),
                args.sinks,
                row.kv_len,
                row.status,
                args.attended,
            )?
        {
            return Ok(());
        }
        // The kernel is chosen by the query heads that share a kv head.
        let split = AttnSplit {
            max_splits: args.dims.row_splits,
            min_keys: AttnSplit::STAGE1.min_keys,
        };
        match hq / hkv {
            4 if hd == 256 => {
                if !args.has_gate
                    || args.sinks.is_some()
                    || args.cache.ring > 0
                    || args.cache.window.is_some()
                {
                    return Err(EngError::BadRequest(format!(
                        "{}: attn_decode_loop requires gated linear caches without sinks or sliding window",
                        io.family
                    )));
                }
                io.ctx.attn_decode_loop(
                    io.stream,
                    AttnDecodeLoopCall {
                        shape: AttnLoopShape {
                            m: args.n,
                            n_head: hq,
                            n_kv_head: hkv,
                            cache_rows,
                            ld: args.ld,
                        },
                        split,
                        scale: args.dims.scale,
                        q: args.query,
                        proj: Some(args.proj),
                        k_cache,
                        v_cache,
                        kv_len: row.kv_len,
                        part: args
                            .part
                            .range(0, attn_loop_part_bytes(args.n, hkv, args.dims.row_splits)?)?,
                        out: args.attended,
                    },
                )
            }
            group @ (8 | 16) => {
                let call = CudaAttnDecodeCall {
                    shape: CudaAttnShape {
                        m: args.n,
                        n_head: hq,
                        n_kv_head: hkv,
                        head_dim: hd,
                        cache_rows,
                        ld: args.ld,
                    },
                    span: args.span,
                    split,
                    scale: args.dims.scale,
                    q: args.query,
                    proj: args.has_gate.then_some(args.proj),
                    k_cache,
                    v_cache,
                    kv_len: row.kv_len,
                    part: args.part.range(
                        0,
                        attn_part_bytes(args.n, hkv, hd, args.dims.row_splits, group)?,
                    )?,
                    out: args.attended,
                };
                match args.sinks {
                    Some(sinks) => io.ctx.attn_decode_sinks(io.stream, call, sinks),
                    None => io.ctx.attn_decode(io.stream, call),
                }
            }
            group => Err(EngError::BadRequest(format!(
                "{}: no one-row attention for {group} query heads per kv head of {hd} dims",
                io.family
            ))),
        }
    }

    fn rotary_chunk_q8(
        io: &StepIo<'_, Cuda>,
        args: &RotaryAttendArgs<'_>,
        q8_cfg: attend::Q8Attend<'_, Cuda>,
        p0: usize,
        sm_count: usize,
    ) -> Result<bool, EngError> {
        let cache_rows = args.cache.rows;
        if let Some(cow) = q8_cfg.cow {
            return cow
                .rotary_chunk(
                    io,
                    args.dims,
                    args.cache.slot,
                    cache_rows,
                    q8_cfg,
                    args.ld,
                    args.n,
                    p0,
                    args.has_gate,
                    args.proj,
                    args.norms,
                    args.inv_freq,
                    args.query,
                    args.part,
                    args.attended,
                    sm_count,
                )
                .map(|()| false);
        }
        if let Some((exec, _)) = q8_cfg.dormant {
            if exec.is_bounded_hot_pool() {
                if args.sinks.is_some() {
                    return Err(EngError::BadRequest(
                        "bounded dormant hot pool does not support learned attention sinks"
                            .to_owned(),
                    ));
                }
                return exec
                    .rotary_chunk_bounded(
                        io,
                        args.dims,
                        args.cache,
                        q8_cfg,
                        args.ld,
                        args.n,
                        p0,
                        args.has_gate,
                        args.proj,
                        args.norms,
                        args.inv_freq,
                        args.query,
                        args.part,
                        args.attended,
                        sm_count,
                    )
                    .map(|()| false);
            }
            exec.prepare_chunk(
                io.ctx,
                io.stream,
                args.cache.slot,
                args.cache.k,
                args.cache.v,
                cache_rows,
                p0,
                args.n,
            )?;
        }
        let use_packed =
            super::is_packed_kv_pair(crate::family::kv_format::KvPlanePair::asymmetric(
                q8_cfg.k_format,
                q8_cfg.v_format,
                q8_cfg.kv_transform,
            ));
        if use_packed {
            return Self::rotary_chunk_packed(io, args, &q8_cfg, p0, sm_count);
        }
        let prepared = Self::prep_chunk_int8(io, args, &q8_cfg, p0)?;
        Self::finish_rotary_chunk(io, args, p0, sm_count, prepared, q8_cfg.kv_transform, true)
            .map(|()| false)
    }

    fn rotary_chunk_packed(
        io: &StepIo<'_, Cuda>,
        args: &RotaryAttendArgs<'_>,
        q8_cfg: &attend::Q8Attend<'_, Cuda>,
        p0: usize,
        sm_count: usize,
    ) -> Result<bool, EngError> {
        let (hq, hkv, hd) = (args.dims.heads, args.dims.kv_heads, args.dims.head_dim);
        let cache_rows = args.cache.rows;
        if args.cache.ring > 0 || args.cache.window.is_some() {
            return Err(EngError::BadRequest(format!(
                "{}: packed KV chunk prefill requires linear caches (sliding-window rings use F16)",
                io.family
            )));
        }
        if q8_cfg.kv_transform.sink_tokens() > 0 && !q8_cfg.kv_transform.preserves_f16_sinks() {
            return Err(EngError::BadRequest(format!(
                "{}: packed KV chunk prefill currently supports PreserveF16 sink sidecars only",
                io.family
            )));
        }
        let packed = Self::prepare_packed_kv(args.cache, q8_cfg, hkv, hd, args.n)?;
        io.ctx.attn_prep_chunk(
            io.stream,
            AttnPrepChunkCall {
                shape: AttnPrepChunkShape {
                    m: args.n,
                    n_head: hq,
                    n_kv_head: hkv,
                    head_dim: hd,
                    n_rot: args.dims.rot_dims,
                    has_gate: args.has_gate,
                    slot: args.slot,
                    rows: cache_rows,
                    ld: args.ld,
                    p0: p0 as i64,
                },
                rope: args.rope,
                proj: args.proj,
                norms: args.norms,
                q: args.query,
                mode: PrepChunkMode::RowsOut {
                    k_rows: packed.k_rows,
                    v_rows: packed.v_rows,
                },
                status: None,
                inv_freq: args.inv_freq,
            },
        )?;
        io.ctx.kv_packed_pack(
            io.stream,
            KvPackedPackCall {
                k: packed.k_rows,
                v: packed.v_rows,
                k_plane: KvPackedPlane {
                    mode: packed.k_plane.mode,
                    lo: packed.k_plane.lo,
                    hi: packed.k_plane.hi,
                    scales: packed.k_plane.scales,
                },
                v_plane: KvPackedPlane {
                    mode: packed.v_plane.mode,
                    lo: packed.v_plane.lo,
                    hi: packed.v_plane.hi,
                    scales: packed.v_plane.scales,
                },
                k_sink: packed.k_sink,
                v_sink: packed.v_sink,
                pos_ptr: None,
                status_ptr: None,
                sign_seed: packed.sign_seed,
                pos0: p0,
                rows: args.n,
                n_kv_head: hkv,
                head_dim: hd,
                cells: cache_rows,
                sink_tokens: packed.sink_tokens,
            },
        )?;
        if q8_cfg.kv_transform.uses_hadamard() {
            crate::family::decode_step::hadamard::rotate_q_rows(
                io.ctx,
                io.stream,
                q8_cfg.kv_transform,
                args.cache.slot,
                args.n,
                hq,
                hd,
                args.query,
            )?;
        }
        let prefill_splits =
            crate::kernels::cuda::resident::kv_packed_attn::attn_packed_prefill_splits_for(
                args.part.bytes(),
                args.n,
                hq,
                hkv,
                hd,
                p0 + args.n,
                sm_count,
            );
        let prefill_part = (prefill_splits > 1)
            .then(|| args.part.range(0, args.part.bytes()))
            .transpose()?;
        io.ctx
            .attn_packed_prefill(
                io.stream,
                AttnPackedPrefillCall {
                    q: args.query,
                    k_plane: packed.k_plane,
                    v_plane: packed.v_plane,
                    k_sink: packed.k_sink,
                    v_sink: packed.v_sink,
                    part: prefill_part,
                    out: args.attended,
                    proj: args.has_gate.then_some(args.proj),
                    learned_sinks: args.sinks,
                    sign_seed: packed.sign_seed,
                    scale: args.dims.scale,
                    m: args.n,
                    ld: if args.has_gate { args.ld } else { 0 },
                    p0,
                    n_head: hq,
                    n_kv_head: hkv,
                    head_dim: hd,
                    cells: cache_rows,
                    kv_len: p0 + args.n,
                    splits: prefill_splits,
                    sink_tokens: packed.sink_tokens,
                    apply_inverse_out: true,
                    q_rotated: q8_cfg.kv_transform.uses_hadamard(),
                },
            )
            .map(|()| false)
    }

    fn prep_chunk_int8<'a>(
        io: &StepIo<'_, Cuda>,
        args: &RotaryAttendArgs<'a>,
        q8_cfg: &attend::Q8Attend<'a, Cuda>,
        p0: usize,
    ) -> Result<ChunkPrepared<'a>, EngError> {
        let (hq, hkv, hd) = (args.dims.heads, args.dims.kv_heads, args.dims.head_dim);
        let cache_rows = args.cache.rows;
        if args.cache.ring > 0 || args.cache.window.is_some() {
            return Err(EngError::BadRequest(format!(
                "{}: Int8G32 chunk prefill requires linear caches (sliding-window rings use F16)",
                io.family
            )));
        }
        let code_bytes = cache_rows * hkv * hd;
        let scale_bytes = cache_rows * hkv * (hd / 32) * 2;
        let k_rows = q8_cfg.k_rows.range(0, args.n * hkv * hd * 4)?;
        let v_rows = q8_cfg.v_rows.range(0, args.n * hkv * hd * 4)?;
        let k_codes = args.cache.k.range(0, code_bytes)?;
        let k_scales = args.cache.k.range(q8_cfg.scales_offset, scale_bytes)?;
        let v_codes = args.cache.v.range(0, code_bytes)?;
        let v_scales = args.cache.v.range(q8_cfg.scales_offset, scale_bytes)?;
        io.ctx.attn_prep_chunk(
            io.stream,
            AttnPrepChunkCall {
                shape: AttnPrepChunkShape {
                    m: args.n,
                    n_head: hq,
                    n_kv_head: hkv,
                    head_dim: hd,
                    n_rot: args.dims.rot_dims,
                    has_gate: args.has_gate,
                    slot: args.slot,
                    rows: cache_rows,
                    ld: args.ld,
                    p0: p0 as i64,
                },
                rope: args.rope,
                proj: args.proj,
                norms: args.norms,
                q: args.query,
                mode: PrepChunkMode::RowsOut { k_rows, v_rows },
                status: None,
                inv_freq: args.inv_freq,
            },
        )?;
        let tx = q8_cfg.kv_transform;
        if tx.is_none() {
            io.ctx.kv8_chunk(
                io.stream,
                Kv8Shape::linear(args.n, hkv, hd, cache_rows, Kv8CodeScale::StoredHalf),
                Kv8Data {
                    k: k_rows,
                    v: v_rows,
                    k_codes,
                    k_scales,
                    v_codes,
                    v_scales,
                },
                p0,
            )?;
        } else if tx.uses_fused_kv8() {
            crate::family::decode_step::hadamard::rotate_q_rows(
                io.ctx,
                io.stream,
                tx,
                args.cache.slot,
                args.n,
                hq,
                hd,
                args.query,
            )?;
            io.ctx.kv8_chunk_hadamard(
                io.stream,
                Kv8Shape::linear(args.n, hkv, hd, cache_rows, Kv8CodeScale::StoredHalf),
                Kv8Data {
                    k: k_rows,
                    v: v_rows,
                    k_codes,
                    k_scales,
                    v_codes,
                    v_scales,
                },
                p0,
                tx.layer_seed(args.cache.slot),
            )?;
        } else {
            return Err(EngError::BadRequest(format!(
                "loop step prefill does not support KV transform {}",
                tx.tag()
            )));
        }
        if let Some((exec, _)) = q8_cfg.dormant {
            exec.sketch_chunk(io.ctx, io.stream, args.cache.slot, k_rows, p0, args.n)?;
        }
        Ok(ChunkPrepared {
            storage: AttnKvStorage::Q8Affine {
                group_size: 32,
                signed: true,
            },
            kv_views: Some([
                kv8_plane_view(k_codes, k_scales, cache_rows, hd),
                kv8_plane_view(v_codes, v_scales, cache_rows, hd),
            ]),
            k_cache: k_codes,
            v_cache: v_codes,
        })
    }

    fn rotary_chunk_f16(
        io: &StepIo<'_, Cuda>,
        args: &RotaryAttendArgs<'_>,
        p0: usize,
        sm_count: usize,
    ) -> Result<bool, EngError> {
        let (_, hkv, hd) = (args.dims.heads, args.dims.kv_heads, args.dims.head_dim);
        let f16_bytes = args
            .cache
            .rows
            .checked_mul(hkv)
            .and_then(|v| v.checked_mul(hd))
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| {
                EngError::BadRequest(format!("{}: f16 cache byte size overflow", io.family))
            })?;
        let k_lease = args
            .cache
            .k
            .vmm()
            .map(|vmm| vmm.acquire_lease(0..f16_bytes, vmm.backing_generation()))
            .transpose()?;
        let v_lease = args
            .cache
            .v
            .vmm()
            .map(|vmm| vmm.acquire_lease(0..f16_bytes, vmm.backing_generation()))
            .transpose()?;
        let k_len = if args.cache.k.vmm().is_some() {
            f16_bytes
        } else {
            args.cache.k.bytes()
        };
        let v_len = if args.cache.v.vmm().is_some() {
            f16_bytes
        } else {
            args.cache.v.bytes()
        };
        let run_res = match args.cache.k.range_or_leased(k_lease.as_ref(), 0, k_len) {
            Ok(k_cache) => match args.cache.v.range_or_leased(v_lease.as_ref(), 0, v_len) {
                Ok(v_cache) => Self::run_chunk_f16(io, args, p0, sm_count, k_cache, v_cache),
                Err(e) => Err(e),
            },
            Err(e) => Err(e),
        };
        let k_fence = match (args.cache.k.vmm(), k_lease.as_ref()) {
            (Some(vmm), Some(l)) => vmm.record_lease_fence_if_not_capturing(io.ctx, l, io.stream),
            _ => Ok(None),
        };
        let v_fence = match (args.cache.v.vmm(), v_lease.as_ref()) {
            (Some(vmm), Some(l)) => vmm.record_lease_fence_if_not_capturing(io.ctx, l, io.stream),
            _ => Ok(None),
        };
        drop(v_lease);
        drop(k_lease);
        run_res?;
        k_fence?;
        v_fence?;
        Ok(false)
    }

    fn run_chunk_f16(
        io: &StepIo<'_, Cuda>,
        args: &RotaryAttendArgs<'_>,
        p0: usize,
        sm_count: usize,
        k_cache: DeviceRange<'_>,
        v_cache: DeviceRange<'_>,
    ) -> Result<(), EngError> {
        let (hq, hkv, hd) = (args.dims.heads, args.dims.kv_heads, args.dims.head_dim);
        io.ctx.attn_prep_chunk(
            io.stream,
            AttnPrepChunkCall {
                shape: AttnPrepChunkShape {
                    m: args.n,
                    n_head: hq,
                    n_kv_head: hkv,
                    head_dim: hd,
                    n_rot: args.dims.rot_dims,
                    has_gate: args.has_gate,
                    slot: args.slot,
                    rows: args.cache.rows,
                    ld: args.ld,
                    p0: p0 as i64,
                },
                rope: args.rope,
                proj: args.proj,
                norms: args.norms,
                q: args.query,
                mode: PrepChunkMode::AppendFp16 { k_cache, v_cache },
                status: None,
                inv_freq: args.inv_freq,
            },
        )?;
        let prepared = ChunkPrepared {
            storage: AttnKvStorage::F16,
            kv_views: None,
            k_cache,
            v_cache,
        };
        Self::finish_rotary_chunk(
            io,
            args,
            p0,
            sm_count,
            prepared,
            crate::family::kv_format::KvTransformMeta::NONE,
            false,
        )
    }

    fn finish_rotary_chunk(
        io: &StepIo<'_, Cuda>,
        args: &RotaryAttendArgs<'_>,
        p0: usize,
        sm_count: usize,
        prepared: ChunkPrepared<'_>,
        chunk_tx: crate::family::kv_format::KvTransformMeta,
        has_q8: bool,
    ) -> Result<(), EngError> {
        let (hq, hkv, hd) = (args.dims.heads, args.dims.kv_heads, args.dims.head_dim);
        let cache_rows = args.cache.rows;
        if !chunk_tx.is_none() && (!has_q8 || !chunk_tx.uses_fused_kv8()) {
            return Err(EngError::BadRequest(format!(
                "loop step chunk attention does not support KV transform {}",
                chunk_tx.tag()
            )));
        }
        #[cfg(all(test, feature = "native-cuda"))]
        let derived_eval_on = super::derived_attention::cuda_eval::is_active();
        #[cfg(not(all(test, feature = "native-cuda")))]
        let derived_eval_on = false;
        let derived_attended =
            if !has_q8 && args.cache.window.is_none() && chunk_tx.is_none() && !derived_eval_on {
                super::derived_attention::cuda_runtime::prefill_attend_if_active(
                    io.ctx,
                    io.stream,
                    args.cache.slot,
                    hq,
                    hkv,
                    hd,
                    cache_rows,
                    p0,
                    args.n,
                    args.ld,
                    args.dims.scale,
                    args.has_gate,
                    prepared.k_cache,
                    prepared.v_cache,
                    args.query,
                    args.has_gate.then_some(args.proj),
                    args.sinks,
                    args.attended,
                )?
            } else {
                false
            };
        if !derived_attended {
            let plan = cpf_attn_launch_plan(
                CpfAttnGeometry {
                    m: args.n,
                    n_head: hq,
                    n_kv_head: hkv,
                    head_dim: hd,
                },
                p0 + args.n,
                usize::try_from(args.span.window).unwrap_or(0),
                sm_count,
            )?;
            io.ctx.attn_prefill(
                io.stream,
                AttnPrefillCall {
                    storage: prepared.storage,
                    kv_views: prepared.kv_views,
                    shape: AttnPrefillShape {
                        m: args.n,
                        n_head: hq,
                        n_kv_head: hkv,
                        head_dim: hd,
                        cache_rows,
                        ld: args.ld,
                        p0: p0 as i64,
                    },
                    span: args.span,
                    split: CpfAttnSplit {
                        max_splits: plan.max_splits,
                        min_keys: plan.min_keys,
                    },
                    q_tile: CPF_ATTN_Q_TILE,
                    scale: args.dims.scale,
                    q: args.query,
                    proj: (args.has_gate && !chunk_tx.uses_hadamard()).then_some(args.proj),
                    sinks: args.sinks,
                    k_cache: prepared.k_cache,
                    v_cache: prepared.v_cache,
                    part: args.part.range(0, args.part.bytes())?,
                    out: args.attended,
                    status: None,
                },
            )?;
            crate::family::decode_step::hadamard::finish_attn_out(
                io.ctx,
                io.stream,
                chunk_tx,
                args.cache.slot,
                args.n,
                hq,
                hd,
                args.ld,
                args.attended,
                args.proj,
            )?;
        }
        #[cfg(all(test, feature = "native-cuda"))]
        let eval_handled = if !has_q8 && super::derived_attention::cuda_eval::is_active() {
            if args.cache.ring > 0 || args.cache.window.is_some() {
                return Err(EngError::BadRequest(format!(
                    "{}: derived eval requires linear prefill caches",
                    io.family
                )));
            }
            super::derived_attention::cuda_eval::after_prefill_chunk_if_active(
                io.stream,
                args.cache.slot,
                hq,
                hkv,
                hd,
                p0,
                args.n,
                prepared.k_cache,
                prepared.v_cache,
                args.query,
            )?;
            true
        } else {
            false
        };
        #[cfg(not(all(test, feature = "native-cuda")))]
        let eval_handled = false;
        if !eval_handled && !has_q8 && args.cache.window.is_none() {
            super::derived_attention::cuda_runtime::after_prefill_chunk_if_active(
                io.ctx,
                io.stream,
                args.cache.slot,
                hq,
                hkv,
                hd,
                p0,
                args.n,
                prepared.k_cache,
                prepared.v_cache,
                args.query,
            )?;
        }
        Ok(())
    }
}

#[cfg(feature = "native-cuda")]
impl Device for Cuda {
    type Context = CudaContext;
    type Stream = DeviceStream;
    type Weights = CudaWeights;
    type Buffer = DeviceBuffer;
    type Range<'b> = DeviceRange<'b>;
    type Weight = NativeWeight;
    type DenseDtype = DenseDtype;
    type ExpertPicks<'a> = GemmQIds<'a>;
    type PrepShape = CudaPrepShape;
    type PrepMath = CudaPrepMath;
    type PrepPos<'a> = DeviceRange<'a>;
    type RelativeAttentionShape = CudaRelativeAttentionShape;
    type RelativeKvFormat = CudaRelativeKvFormat;
    type AnePending = ();

    const SPARSE_ATTEND: bool = true;

    fn fork_join<R>(
        io: &StepIo<'_, Self>,
        aux_work: impl FnOnce(&StepIo<'_, Self>) -> Result<(), EngError>,
        main_work: impl FnOnce(&StepIo<'_, Self>) -> Result<R, EngError>,
    ) -> Result<R, EngError> {
        let Some((aux_stream, fork_ev, done_ev)) = io.ctx.aux_lane() else {
            aux_work(io)?;
            return main_work(io);
        };
        if io.stream.id() == aux_stream.id() {
            aux_work(io)?;
            return main_work(io);
        }
        io.stream.record(fork_ev)?;
        aux_stream.wait(fork_ev)?;
        let aux_io = StepIo {
            stream: aux_stream,
            ..*io
        };
        let aux_res = aux_work(&aux_io);
        let main_res = if aux_res.is_ok() {
            Some(main_work(io))
        } else {
            None
        };
        aux_stream.record(done_ev)?;
        io.stream.wait(done_ev)?;
        aux_res?;
        main_res.expect("checked ok")
    }

    fn buffer_bytes(buffer: &DeviceBuffer) -> usize {
        buffer.bytes()
    }

    fn range_bytes(range: DeviceRange<'_>) -> usize {
        range.bytes()
    }

    fn buffer_range<'b>(
        buffer: &'b DeviceBuffer,
        offset: usize,
        bytes: usize,
    ) -> Result<DeviceRange<'b>, EngError> {
        buffer.range(offset, bytes)
    }

    fn range_slice<'b>(
        range: Self::Range<'b>,
        offset: usize,
        bytes: usize,
    ) -> Result<Self::Range<'b>, EngError> {
        range.slice(offset, bytes)
    }

    fn zero_buffer(buffer: &DeviceBuffer, stream: &DeviceStream) -> Result<(), EngError> {
        if let Some(vmm) = buffer.vmm() {
            let mapped = usize::try_from(vmm.accounting().mapped_physical_bytes).unwrap_or(0);
            if mapped == 0 {
                return Ok(());
            }
            let lease = vmm.acquire_lease(0..mapped, vmm.backing_generation())?;
            let res = buffer.zero_at_leased(stream, 0, mapped, Some(&lease));
            // `zero_buffer` has no `&CudaContext` to attach a reusable event fence, so drain the
            // reset stream synchronously before releasing the VMM lease (reset runs once per
            // request outside the decode hot path).
            let sync_res = stream.synchronize();
            drop(lease);
            res?;
            sync_res?;
            return Ok(());
        }
        buffer.zero_at(stream, 0, buffer.bytes())
    }

    fn weight_rows(weight: &NativeWeight) -> usize {
        weight.n_rows()
    }

    fn weight_k(weight: &NativeWeight) -> usize {
        weight.k()
    }

    fn native<'a>(
        weights: &'a CudaWeights,
        family: &str,
        name: &str,
    ) -> Result<&'a NativeWeight, EngError> {
        native(weights, family, name)
    }

    fn raw_range<'a>(
        weights: &'a CudaWeights,
        derived: Option<&'a CudaWeights>,
        family: &str,
        name: &str,
    ) -> Result<DeviceRange<'a>, EngError> {
        let buffer = match derived {
            Some(derived) if derived.get(name).is_some() => raw(derived, family, name)?,
            _ => raw(weights, family, name)?,
        };
        buffer.range(0, buffer.bytes())
    }

    fn raw_half<'a>(
        weights: &'a CudaWeights,
        derived: Option<&'a CudaWeights>,
        family: &str,
        name: &str,
    ) -> Result<(DeviceRange<'a>, HalfDtype), EngError> {
        let table = match derived {
            Some(derived) if derived.get(name).is_some() => derived,
            _ => weights,
        };
        match table.get(name) {
            Some(CudaWeight::Raw { ty, buffer, .. }) => {
                let dtype = match ty {
                    crate::weights::GgufType::F16 => HalfDtype::F16,
                    crate::weights::GgufType::Bf16 => HalfDtype::Bf16,
                    other => {
                        return Err(EngError::Checkpoint(format!(
                            "{family}: tensor {name} has raw type {other:?}, expected F16 or BF16"
                        )));
                    }
                };
                Ok((buffer.range(0, buffer.bytes())?, dtype))
            }
            _ => Err(EngError::Checkpoint(format!(
                "{family}: tensor {name} is not resident as a raw half tensor"
            ))),
        }
    }

    fn norm(
        io: &StepIo<'_, Cuda>,
        n: usize,
        norm: Norm<'_, '_, Cuda>,
        y: DeviceRange<'_>,
        q8_out: DeviceRange<'_>,
    ) -> Result<(), EngError> {
        let call = AddNormQ8Call {
            n: norm.d,
            eps: norm.eps,
            h: norm.x,
            delta: norm.delta,
            weight: norm.weight,
            norm_out: y,
            q8: q8_out,
            rows: n,
        };
        launch_rmsnorm_q8(io.ctx, io.stream, call)
    }

    fn norm_f32(
        io: &StepIo<'_, Cuda>,
        n: usize,
        norm: Norm<'_, '_, Cuda>,
        y: DeviceRange<'_>,
        q8_out: DeviceRange<'_>,
    ) -> Result<(), EngError> {
        let call = AddNormQ8Call {
            n: norm.d,
            eps: norm.eps,
            h: norm.x,
            delta: norm.delta,
            weight: norm.weight,
            norm_out: y,
            q8: q8_out,
            rows: n,
        };
        if norm_f32_uses_vec128(n, norm.d) {
            return io.ctx.add_rmsnorm_f32_vec128(io.stream, call);
        }
        io.ctx.add_rmsnorm_f32(io.stream, call)
    }

    fn role_reads_q8(io: &StepIo<'_, Cuda>, role: &str, weight: &NativeWeight, n: usize) -> bool {
        !io.exact && !Self::decode_dq(role, weight, n)
    }

    fn project_role_into(
        io: &StepIo<'_, Cuda>,
        role: &str,
        weight: &NativeWeight,
        x: Rows<'_, Cuda>,
        n: usize,
        out: Out<'_, Cuda>,
    ) -> Result<(), EngError> {
        let (k, rows) = (weight.k(), weight.n_rows());
        if !io.exact
            && Self::decode_dq(role, weight, n)
            && let Some(f32_rows) = x.f32
        {
            let span = ((n - 1) * out.ld + rows) * 4;
            let y = out
                .dst
                .buffer()
                .range(out.dst.offset() + out.col_off * 4, span)?;
            #[cfg(test)]
            projection_capture::observe(io.stream, weight, x.f32, n)?;
            return io.ctx.matvec_dq_cols_native(
                io.stream,
                weight,
                f32_rows.range(0, n * k * 4)?,
                y,
                n,
                out.ld,
            );
        }
        Self::project_into(io, weight, x, n, out)
    }

    fn project_into(
        io: &StepIo<'_, Cuda>,
        weight: &NativeWeight,
        x: Rows<'_, Cuda>,
        n: usize,
        out: Out<'_, Cuda>,
    ) -> Result<(), EngError> {
        let (k, rows) = (weight.k(), weight.n_rows());
        let span = ((n - 1) * out.ld + rows) * 4;
        let y = out
            .dst
            .buffer()
            .range(out.dst.offset() + out.col_off * 4, span)?;
        #[cfg(test)]
        projection_capture::observe(io.stream, weight, x.f32, n)?;
        // A product that would read rounded rows under the exact switch is no reference.
        if io.exact && x.f32.is_none() {
            return Err(EngError::BadRequest(format!(
                "{}: the exact route has no f32 rows for a product of {k} inputs",
                io.family
            )));
        }
        #[cfg(test)]
        let exact = io.exact || exact_class::holds(weight);
        #[cfg(not(test))]
        let exact = io.exact;
        if exact
            && crate::kernels::cuda::resident::matvec_dq::serves(weight.quant())
            && k.is_multiple_of(256)
            && let Some(f32_rows) = x.f32
        {
            if n == 1 {
                return io
                    .ctx
                    .matvec_dq_native(io.stream, weight, f32_rows.range(0, k * 4)?, y);
            }
            if n <= MATVEC_ROWS {
                // Multi-column exact dq matvec is bit-identical to `matvec_dq_native` per column
                // and avoids diverging into the tiled prefill GEMM on 2..=8-row windows.
                return io.ctx.matvec_dq_cols_native(
                    io.stream,
                    weight,
                    f32_rows.range(0, n * k * 4)?,
                    y,
                    n,
                    out.ld,
                );
            }
            if matches!(weight.quant(), QuantType::Q4K | QuantType::Q6K) {
                let row_bytes = weight.quant().weight_bytes(1, k).ok_or_else(|| {
                    EngError::MemoryPlan("the dense projection size overflows".to_owned())
                })?;
                return io.ctx.gemm_dq(
                    io.stream,
                    weight.quant(),
                    GemmDqTypedCall {
                        w: weight.buffer().range(0, rows * row_bytes)?,
                        x: f32_rows.range(0, n * k * 4)?,
                        y,
                        k,
                        rows,
                        ncols: n,
                        x_col_stride: k,
                        y_col_stride: out.ld,
                        x_f32: true,
                    },
                );
            }
        }
        // Every other type on the exact route: its blocks decoded per value over the f32 row.
        if exact && let Some(f32_rows) = x.f32 {
            let row_bytes = weight.quant().weight_bytes(1, k).ok_or_else(|| {
                EngError::MemoryPlan("the dense projection size overflows".to_owned())
            })?;
            for t in 0..n {
                io.ctx.matvec_gguf_f32(
                    io.stream,
                    DenseF32Call {
                        ty: weight.quant(),
                        w: weight.buffer().range(0, rows * row_bytes)?,
                        x: f32_rows.range(t * k * 4, k * 4)?,
                        y: out.dst.slice((t * out.ld + out.col_off) * 4, rows * 4)?,
                        k,
                        rows,
                        ncols: 1,
                    },
                )?;
            }
            return Ok(());
        }
        let packed = out.ld == rows && out.col_off == 0;
        if let Some(f32_rows) = x.f32
            && let Some(product) = io.batched(weight, n)
        {
            if product == gemm_q::DenseProduct::GemmQ {
                let q8_range = io.product_q8.range(0, gemm_q_act_bytes(k, n)?)?;
                io.ctx.gemm_q_quantize(
                    io.stream,
                    GemmQQuantizeCall {
                        k,
                        row_stride: k,
                        m: n,
                        x: f32_rows.range(0, n * k * 4)?,
                        y: q8_range,
                    },
                )?;
                return io.ctx.gemm_q_dense_native(
                    io.stream,
                    GemmQDenseNativeCall {
                        weight,
                        w_seg: None,
                        m: n,
                        q8_1: q8_range,
                        dst: out.dst,
                        ld: out.ld,
                        col_off: out.col_off,
                        fixup: io.fixup.range(0, io.fixup.bytes())?,
                    },
                );
            }
            let row_bytes = weight
                .quant()
                .weight_bytes(1, k)
                .ok_or_else(|| EngError::BadRequest("batched weight size overflows".to_owned()))?;
            let dst = out
                .dst
                .slice(out.col_off * 4, ((n - 1) * out.ld + rows) * 4)?;
            return io.ctx.gemm_dq(
                io.stream,
                weight.quant(),
                GemmDqTypedCall {
                    w: weight.buffer().range(0, rows * row_bytes)?,
                    x: f32_rows.range(0, n * k * 4)?,
                    y: dst,
                    k,
                    rows,
                    ncols: n,
                    x_col_stride: k,
                    y_col_stride: out.ld,
                    x_f32: true,
                },
            );
        }
        if n > 1 && !packed {
            return io.project_apart(weight, x, n, out);
        }
        io.ctx
            .matvec_native(io.stream, weight, x.q8.range(0, q8(k, n))?, y, n)
    }

    fn reads_q8(io: &StepIo<'_, Cuda>, weight: &NativeWeight, x: Rows<'_, Cuda>, n: usize) -> bool {
        #[cfg(test)]
        let exact = (io.exact || exact_class::holds(weight)) && x.f32.is_some();
        #[cfg(not(test))]
        let exact = io.exact && x.f32.is_some();
        !exact && (x.f32.is_none() || io.batched(weight, n).is_none())
    }

    fn row_add(
        io: &StepIo<'_, Cuda>,
        out: DeviceRange<'_>,
        x: DeviceRange<'_>,
        y: DeviceRange<'_>,
        len: usize,
    ) -> Result<(), EngError> {
        if len <= MAX_ROW_ADD_ELEMS {
            return io.ctx.row_add(
                io.stream,
                RowAddCall {
                    out,
                    x,
                    y,
                    n: len,
                    flag: None,
                    fused: false,
                },
            );
        }
        if !len.is_multiple_of(32) {
            return Err(EngError::BadRequest(format!(
                "the row_add needs n as a multiple of 32, got {len}"
            )));
        }
        let total_bytes = len
            .checked_mul(size_of::<f32>())
            .ok_or_else(|| EngError::BadRequest("the row_add size overflows".to_owned()))?;
        if out.bytes() < total_bytes || x.bytes() < total_bytes || y.bytes() < total_bytes {
            return Err(EngError::BadRequest(format!(
                "the row_add ranges are smaller than {total_bytes} bytes"
            )));
        }
        for (done, take) in super::input_rows::row_add_strips(len, MAX_ROW_ADD_ELEMS) {
            let off = done.checked_mul(size_of::<f32>()).ok_or_else(|| {
                EngError::BadRequest("the row_add strip offset overflows".to_owned())
            })?;
            let bytes = take.checked_mul(size_of::<f32>()).ok_or_else(|| {
                EngError::BadRequest("the row_add strip bytes overflow".to_owned())
            })?;
            io.ctx.row_add(
                io.stream,
                RowAddCall {
                    out: out.slice(off, bytes)?,
                    x: x.slice(off, bytes)?,
                    y: y.slice(off, bytes)?,
                    n: take,
                    flag: None,
                    fused: false,
                },
            )?;
        }
        Ok(())
    }

    fn rows_add_scaled_bias(
        io: &StepIo<'_, Cuda>,
        rows: usize,
        dim: usize,
        scale: f32,
        x: DeviceRange<'_>,
        bias: DeviceRange<'_>,
    ) -> Result<(), EngError> {
        io.ctx.block_op(
            io.stream,
            BlockOp::rows_add_scaled_bias(rows, dim, scale, x, bias)?,
        )
    }

    fn gelu_tanh_join(
        io: &StepIo<'_, Cuda>,
        n: usize,
        width: usize,
        scratch: ffn::Scratch<'_, Cuda>,
        q8_rows: bool,
    ) -> Result<(), EngError> {
        let act = scratch.act;
        let (gate, up) = (scratch.gate, scratch.up);
        // Packed rows both start at offset 0 of their logical buffer; check physical range overlap
        // so disjoint `ArenaSlice` views over a shared arena backing are accepted while true
        // aliasing is rejected.
        if (gate.ld, gate.col_off) != (width, 0)
            || (up.ld, up.col_off) != (width, 0)
            || gate.dst.overlaps(&up.dst)
        {
            return Err(EngError::BadRequest(format!(
                "{}: the gelu gate and up rows need their own packed buffers",
                io.family
            )));
        }
        let act_f32 = || {
            act.f32.ok_or_else(|| {
                EngError::BadRequest(format!("{}: the gelu rows need f32 scratch", io.family))
            })
        };
        if !q8_rows {
            return io.ctx.gelu_ffn(
                io.stream,
                GeluFfnCall {
                    out: act_f32()?.range(0, n * width * 4)?,
                    gate: gate.dst,
                    up: up.dst,
                    m: n,
                    n: width,
                },
            );
        }
        let act_q8 = act.q8.range(0, q8(width, n))?;
        // gelu_ffn_q8 packs its q8_1 rows itself and takes at most 64 rows.
        if n <= 64 {
            return io.ctx.gelu_ffn_q8(
                io.stream,
                GeluFfnCall {
                    out: act_q8,
                    gate: gate.dst,
                    up: up.dst,
                    m: n,
                    n: width,
                },
            );
        }
        io.ctx.gelu_ffn_quantized(
            io.stream,
            GeluFfnQ8Call {
                mixed: act_f32()?.range(0, n * width * 4)?,
                q8: act_q8,
                gate: gate.dst,
                up: up.dst,
                m: n,
                n: width,
                fused: false,
            },
        )
    }

    fn try_swiglu_project(
        io: &StepIo<'_, Cuda>,
        gate: &NativeWeight,
        up: &NativeWeight,
        x: Rows<'_, Cuda>,
        n: usize,
        act: Rows<'_, Cuda>,
        reads_q8: bool,
    ) -> Result<bool, EngError> {
        if !NativeRow::fused_dense_glu_enabled()
            || n != 1
            || reads_q8
            || !NativeRow::can_exact_swiglu(gate, up)
        {
            return Ok(false);
        }
        #[cfg(test)]
        let exact = io.exact || (exact_class::holds(gate) && exact_class::holds(up));
        #[cfg(not(test))]
        let exact = io.exact;
        if !exact {
            return Ok(false);
        }
        if crate::kernels::cuda::resident::matvec_dq::serves(gate.quant())
            && gate.k().is_multiple_of(256)
        {
            return Ok(false);
        }
        let (Some(f32_x), Some(f32_act)) = (x.f32, act.f32) else {
            return Ok(false);
        };
        let (Some(x_bytes), Some(act_bytes)) =
            (gate.k().checked_mul(4), gate.n_rows().checked_mul(4))
        else {
            return Ok(false);
        };
        let x_range = f32_x.range(0, x_bytes)?;
        let act_range = f32_act.range(0, act_bytes)?;
        if x_range.overlaps(&act_range) {
            return Ok(false);
        }
        NativeRow::exact_swiglu(io.ctx, io.stream, gate, up, x_range, act_range)?;
        Ok(true)
    }

    fn swiglu_join(
        io: &StepIo<'_, Cuda>,
        n: usize,
        width: usize,
        scratch: ffn::Scratch<'_, Cuda>,
        q8_rows: bool,
    ) -> Result<(), EngError> {
        let act = scratch.act;
        let (gate, up) = (scratch.gate, scratch.up);
        if gate.ld != up.ld || gate.col_off != 0 || gate.dst.offset() != up.dst.offset() {
            return Err(EngError::BadRequest(format!(
                "{}: the swiglu gate and up rows do not share one buffer",
                io.family
            )));
        }
        // When the downstream projection reads q8_1 rows directly (not exact / batched / f32)
        // and the shape fits `swiglu_q8`'s layout, fuse SwiGLU + q8_1 quantization into one
        // launch, skipping the intermediate f32 buffer write and read.
        if can_fuse_swiglu_q8(
            q8_rows,
            io.exact,
            n,
            width,
            up.col_off,
            gate.ld,
            gate.dst.bytes(),
        ) {
            return io.ctx.swiglu_q8(
                io.stream,
                SwigluQ8Call {
                    gu: gate.dst,
                    q8: act.q8.range(0, q8(width, n))?,
                    n_ff: width,
                    y_slot_stride: gate.ld,
                    slots: n,
                    glu_done: false,
                },
            );
        }
        let act_f32 = act.f32.ok_or_else(|| {
            EngError::BadRequest(format!("{}: the swiglu rows need f32 scratch", io.family))
        })?;
        io.ctx.swiglu_rows(
            io.stream,
            SwigluRowsCall {
                shape: SwigluRowsShape {
                    rows: n,
                    n_ff: width,
                    up_off: up.col_off,
                    ld_in: gate.ld,
                    ld_out: width,
                },
                gu: gate.dst,
                act: act_f32.range(0, n * width * 4)?,
            },
        )?;
        if q8_rows {
            // A routed chunk joins `tokens * n_used` rows, which passes the single-launch row
            // limit on a short tail; the row-splitting entry keeps the launch geometry valid.
            io.ctx.quantize_q8_1_rows(
                io.stream,
                QuantizeCall {
                    x: act_f32.range(0, n * width * 4)?,
                    y: act.q8.range(0, q8(width, n))?,
                    k: width,
                    ncols: n,
                },
            )?;
        }
        Ok(())
    }

    fn situ_join(
        io: &StepIo<'_, Cuda>,
        n: usize,
        width: usize,
        beta: f32,
        linear_beta: f32,
        scratch: ffn::Scratch<'_, Cuda>,
    ) -> Result<(), EngError> {
        let act = scratch.act;
        let span = |o: &Out<'_, Cuda>| ((n - 1) * o.ld + width) * 4;
        let (gate, up) = (scratch.gate, scratch.up);
        io.run(BlockOp::situ_quant(
            n,
            width,
            gate.ld,
            up.ld,
            (beta, linear_beta),
            gate.dst
                .buffer()
                .range(gate.dst.offset() + gate.col_off * 4, span(&gate))?,
            up.dst
                .buffer()
                .range(up.dst.offset() + up.col_off * 4, span(&up))?,
            RowOutputs {
                q8: Some(act.q8.range(0, q8(width, n))?),
                f32: act.f32.map(|b| b.range(0, n * width * 4)).transpose()?,
            },
        )?)
    }

    fn clamped_relu2_act(
        io: &StepIo<'_, Cuda>,
        n: usize,
        width: usize,
        clamp: f32,
        src: &DeviceBuffer,
        act: Rows<'_, Cuda>,
        q8_rows: bool,
    ) -> Result<(), EngError> {
        if n == 0 || width == 0 || !clamp.is_finite() {
            return Err(EngError::BadRequest(
                "clamped_relu2_act requires n >= 1, width >= 1, and finite clamp".into(),
            ));
        }
        let count = n
            .checked_mul(width)
            .ok_or_else(|| EngError::BadRequest("clamped_relu2 count overflows".into()))?;
        let bytes = count
            .checked_mul(4)
            .ok_or_else(|| EngError::BadRequest("clamped_relu2 bytes overflow".into()))?;
        let dst = act.f32.ok_or_else(|| {
            EngError::BadRequest("clamped_relu2_act requires f32 act buffer".into())
        })?;
        let q8_y = if q8_rows {
            if !width.is_multiple_of(32) {
                return Err(EngError::BadRequest(
                    "clamped_relu2_act q8_1 requires width divisible by 32".into(),
                ));
            }
            let y_bytes = q8_1_bytes(width, n)
                .ok_or_else(|| EngError::BadRequest("clamped_relu2 q8 bytes overflow".into()))?;
            Some(act.q8.range(0, y_bytes)?)
        } else {
            None
        };
        io.run(BlockOp::clamped_relu2(
            count,
            clamp,
            src.range(0, bytes)?,
            dst.range(0, bytes)?,
        )?)?;
        if let Some(y) = q8_y {
            io.ctx.quantize_q8_1_rows(
                io.stream,
                QuantizeCall {
                    x: dst.range(0, bytes)?,
                    y,
                    k: width,
                    ncols: n,
                },
            )?;
        }
        Ok(())
    }

    fn dense_head(
        io: &StepIo<'_, Cuda>,
        codes: DeviceRange<'_>,
        dtype: DenseDtype,
        rows: usize,
        cols: usize,
        input: DeviceRange<'_>,
        logits: &DeviceBuffer,
    ) -> Result<(), EngError> {
        io.ctx.dense_gemv(
            io.stream,
            DenseGemvCall {
                shape: DenseGemvShape::packed(1, rows, cols),
                dtype,
                w: codes,
                x: input,
                y: logits.range(0, rows * 4)?,
            },
        )
    }

    fn softcap_in_place(
        io: &StepIo<'_, Cuda>,
        logits: DeviceRange<'_>,
        vocab: usize,
        cap: f32,
    ) -> Result<(), EngError> {
        io.ctx.softcap_in_place(io.stream, logits, vocab, cap)
    }

    fn copy_device(
        ctx: &CudaContext,
        stream: &DeviceStream,
        src: DeviceRange<'_>,
        dst: DeviceRange<'_>,
    ) -> Result<(), EngError> {
        ctx.copy_device_pinned(stream, src, dst)
    }

    fn depth_mix_states(
        ctx: &CudaContext,
        stream: &DeviceStream,
        state: DeviceRange<'_>,
        query: Option<DeviceRange<'_>>,
        gamma: Option<DeviceRange<'_>>,
        out: DeviceRange<'_>,
        health: DeviceRange<'_>,
        shape: DepthMixShape,
        states: DepthStates,
    ) -> Result<(), EngError> {
        ctx.depth_attention_mix_states(
            stream,
            CudaDepthMixStatesCall {
                state,
                query,
                gamma,
                out,
                health,
            },
            CudaDepthMixStatesShape {
                first_block: shape.first_block,
                blocks: shape.blocks,
                width: shape.width,
                out_stride: shape.out_stride,
                mix_eps: shape.mix_eps,
                norm_eps: shape.norm_eps,
            },
            CudaDepthStates {
                rows: states.rows,
                stride: states.stride,
            },
        )
    }

    fn depth_mix_jobs(
        ctx: &CudaContext,
        stream: &DeviceStream,
        jobs: &[DepthMixJob<'_, '_, Cuda>],
        health: DeviceRange<'_>,
        width: usize,
        eps: f32,
    ) -> Result<(), EngError> {
        let cuda_jobs: Vec<CudaDepthMixJob<'_>> = jobs
            .iter()
            .map(|job| CudaDepthMixJob {
                state: job.state,
                query: job.query,
                out: job.out,
                first_block: job.first_block,
                blocks: job.blocks,
            })
            .collect();
        ctx.depth_attention_mix_jobs(stream, &cuda_jobs, &health, (width, eps))
    }

    fn depth_seal_states(
        ctx: &CudaContext,
        stream: &DeviceStream,
        state: DeviceRange<'_>,
        next: DeviceRange<'_>,
        health: DeviceRange<'_>,
        shape: DepthStreamShape,
        states: DepthStates,
    ) -> Result<(), EngError> {
        ctx.depth_attention_seal_states(
            stream,
            CudaDepthSealCall {
                state,
                next,
                health,
            },
            CudaDepthStreamShape {
                blocks: shape.blocks,
                width: shape.width,
                eps: shape.eps,
            },
            CudaDepthStates {
                rows: states.rows,
                stride: states.stride,
            },
        )
    }

    fn depth_add_states(
        ctx: &CudaContext,
        stream: &DeviceStream,
        state: DeviceRange<'_>,
        row: DeviceRange<'_>,
        health: DeviceRange<'_>,
        width: usize,
        states: DepthStates,
    ) -> Result<(), EngError> {
        ctx.depth_attention_add_states(
            stream,
            CudaDepthAddCall { state, row, health },
            width,
            CudaDepthStates {
                rows: states.rows,
                stride: states.stride,
            },
        )
    }

    fn short_conv_row(
        ctx: &CudaContext,
        stream: &DeviceStream,
        input: DeviceRange<'_>,
        taps: DeviceRange<'_>,
        history: DeviceRange<'_>,
        out: DeviceRange<'_>,
        add: Option<DeviceRange<'_>>,
        health: DeviceRange<'_>,
        width: usize,
        taps_len: usize,
    ) -> Result<(), EngError> {
        ctx.short_conv(
            stream,
            CudaShortConvCall {
                input,
                kernel: taps,
                history,
                out,
                state: add,
                health,
            },
            (width, taps_len),
        )
    }

    fn router_sigmoid(
        io: &StepIo<'_, Cuda>,
        shape: RouteShape,
        x: DeviceRange<'_>,
        w: DeviceRange<'_>,
        bias: Option<DeviceRange<'_>>,
        rule: moe::SigmoidRule,
        logits: DeviceRange<'_>,
        ids: DeviceRange<'_>,
        weights: DeviceRange<'_>,
        status: DeviceRange<'_>,
    ) -> Result<(), EngError> {
        let bias = match (bias, rule) {
            (Some(bias), moe::SigmoidRule::Device) => {
                Some(CudaRouterSigmoidBias::KernelRounded(bias))
            }
            (Some(bias), moe::SigmoidRule::Host { floor, scale }) => {
                Some(CudaRouterSigmoidBias::HostRounded {
                    values: bias,
                    floor,
                    scale,
                })
            }
            (None, moe::SigmoidRule::Device) => None,
            (None, moe::SigmoidRule::Host { .. }) => {
                return Err(EngError::BadRequest(format!(
                    "{}: host-rounded sigmoid routing requires a router bias tensor",
                    io.family
                )));
            }
        };
        let shape = CudaRouterShape {
            m: shape.m,
            hidden: shape.hidden,
            n_expert: shape.n_expert,
            top_k: shape.top_k,
        };
        io.ctx.router_logits_rows(
            io.stream,
            CudaRouterLogitsCall {
                shape,
                x,
                w,
                logits,
            },
        )?;
        io.ctx.router_sigmoid_select_rows(
            io.stream,
            CudaRouterSigmoidCall {
                shape,
                logits,
                ids,
                weights,
                status,
                bias,
            },
        )
    }

    fn router_softmax(
        io: &StepIo<'_, Cuda>,
        shape: RouteShape,
        x: DeviceRange<'_>,
        w: DeviceRange<'_>,
        w_shared: Option<DeviceRange<'_>>,
        logits: DeviceRange<'_>,
        ids: DeviceRange<'_>,
        weights: DeviceRange<'_>,
        shared_gate: Option<DeviceRange<'_>>,
        status: DeviceRange<'_>,
    ) -> Result<(), EngError> {
        io.ctx.router(
            io.stream,
            CudaRouterCall {
                shape: CudaRouterShape {
                    m: shape.m,
                    hidden: shape.hidden,
                    n_expert: shape.n_expert,
                    top_k: shape.top_k,
                },
                x,
                weights: CudaRouterWeights { w, w_shared },
                logits,
                out: CudaRouterOut {
                    ids,
                    weights,
                    shared_gate,
                    status,
                },
            },
        )
    }

    fn matvec_expert(
        io: &StepIo<'_, Cuda>,
        weight: &NativeWeight,
        x: ExpertInput<'_, Cuda>,
        ids: DeviceRange<'_>,
        y: DeviceRange<'_>,
        step: ExpertStep,
    ) -> Result<(), EngError> {
        Self::matvec_expert_routed(io, weight, x, ids, y, step, None, 0)
    }

    fn matvec_expert_routed(
        io: &StepIo<'_, Cuda>,
        weight: &NativeWeight,
        x: ExpertInput<'_, Cuda>,
        ids: DeviceRange<'_>,
        y: DeviceRange<'_>,
        step: ExpertStep,
        out_slots: Option<DeviceRange<'_>>,
        y_slots_total: usize,
    ) -> Result<(), EngError> {
        let lease = weight.acquire_active_vmm_lease()?;
        let run_res = (|| -> Result<(), EngError> {
            let w_stack = weight.active_range(lease.as_ref())?;
            match x {
                ExpertInput::F32(x) => io.ctx.matvec_gguf_f32_expert_routed(
                    io.stream,
                    CudaExpertF32Call {
                        ty: weight.quant(),
                        w_stack,
                        ids,
                        x,
                        x_per_slot: step.x_per_slot,
                        y,
                        y_slot_stride: step.y_slot_stride,
                        k: step.k,
                        rows: step.rows,
                        n_expert: step.n_expert,
                        n_used: step.n_used,
                        glu_gate: None,
                    },
                    out_slots,
                    y_slots_total,
                ),
                ExpertInput::Q8(x_q8) => io.ctx.matvec_expert_routed(
                    io.stream,
                    CudaExpertMatvecCall {
                        ty: weight.quant(),
                        w_stack,
                        ids,
                        x_q8,
                        x_per_slot: step.x_per_slot,
                        y,
                        y_slot_stride: step.y_slot_stride,
                        k: step.k,
                        rows: step.rows,
                        n_expert: step.n_expert,
                        n_used: step.n_used,
                        glu_gate: None,
                    },
                    out_slots,
                    y_slots_total,
                ),
            }
        })();
        let fence = weight.finish_vmm_lease(io.ctx, io.stream, lease);
        run_res?;
        fence
    }

    fn resolve_bank_hits(
        io: &StepIo<'_, Cuda>,
        picks: DeviceRange<'_>,
        slot_row: DeviceRange<'_>,
        hit_slots: DeviceRange<'_>,
        hit_out_slots: DeviceRange<'_>,
        n_expert: usize,
        top_k: usize,
        n_slots: usize,
    ) -> Result<(), EngError> {
        io.ctx.resolve_bank_hits(
            io.stream,
            ResolveBankHitsCall {
                picks,
                slot_row,
                hit_slots,
                hit_out_slots,
                n_expert,
                top_k,
                n_slots,
            },
        )
    }

    fn moe_fused_swiglu_serves(io: &StepIo<'_, Cuda>, gate: &str, up: &str) -> bool {
        let (Ok(g), Ok(u)) = (io.native(gate), io.native(up)) else {
            return false;
        };
        moe::fused_swiglu_serves_weights(g, u)
    }

    fn matvec_expert_swiglu_routed(
        io: &StepIo<'_, Cuda>,
        gate: &NativeWeight,
        up: &NativeWeight,
        x: DeviceRange<'_>,
        ids: DeviceRange<'_>,
        act: DeviceRange<'_>,
        step: moe::ExpertStep,
        out_slots: Option<DeviceRange<'_>>,
        y_slots_total: usize,
    ) -> Result<(), EngError> {
        let up_lease = up.acquire_active_vmm_lease()?;
        let gate_lease = gate.acquire_active_vmm_lease()?;
        let run_res = (|| -> Result<(), EngError> {
            let call = CudaExpertMatvecCall {
                ty: up.quant(),
                w_stack: up.active_range(up_lease.as_ref())?,
                ids,
                x_q8: x,
                x_per_slot: step.x_per_slot,
                y: act,
                y_slot_stride: step.y_slot_stride,
                k: step.k,
                rows: step.rows,
                n_expert: step.n_expert,
                n_used: step.n_used,
                glu_gate: Some(gate.active_range(gate_lease.as_ref())?),
            };
            if out_slots.is_none() && y_slots_total == 0 {
                io.ctx.matvec_expert_chunks(io.stream, call)
            } else {
                io.ctx
                    .matvec_expert_routed(io.stream, call, out_slots, y_slots_total)
            }
        })();
        let gate_fence = gate.finish_vmm_lease(io.ctx, io.stream, gate_lease);
        let up_fence = up.finish_vmm_lease(io.ctx, io.stream, up_lease);
        run_res?;
        gate_fence?;
        up_fence
    }

    fn quantize_rows(
        io: &StepIo<'_, Cuda>,
        x: DeviceRange<'_>,
        y: DeviceRange<'_>,
        k: usize,
        ncols: usize,
    ) -> Result<(), EngError> {
        io.ctx
            .quantize_q8_1(io.stream, QuantizeCall { x, y, k, ncols })
    }

    fn moe_combine(
        io: &StepIo<'_, Cuda>,
        shape: CombineDims,
        res: DeviceRange<'_>,
        down: DeviceRange<'_>,
        weights: DeviceRange<'_>,
        shared: Option<(DeviceRange<'_>, DeviceRange<'_>)>,
        out: DeviceRange<'_>,
    ) -> Result<(), EngError> {
        io.ctx.moe_combine(
            io.stream,
            CudaCombineCall {
                shape: CudaCombineShape {
                    m: shape.m,
                    n: shape.n,
                    top_k: shape.top_k,
                    ld_down: shape.ld_down,
                },
                res,
                down,
                weights,
                shared: shared.map(|(gate, row)| CudaSharedTerm { gate, row }),
                out: CudaCombineOut::To(out),
            },
        )
    }

    fn moe_grouped_serves(io: &StepIo<'_, Cuda>, name: &str) -> bool {
        experts::serves(io, name)
    }

    fn moe_stack_profile(io: &StepIo<'_, Cuda>, name: &str) -> moe::StackDispatchProfile {
        io.native(name)
            .map(|w| moe::cuda_stack_profile(io.ctx, w))
            .unwrap_or_else(|_| moe::StackDispatchProfile::generic(false))
    }

    fn moe_grouped_picks<'a>(
        io: &StepIo<'_, Cuda>,
        d: moe::Dims,
        sc: &'a moe::Scratch<DeviceBuffer>,
        n: usize,
    ) -> Result<GemmQIds<'a>, EngError> {
        let picks = Picks {
            experts: d.experts,
            used: d.used,
            ids: &sc.ids,
            ids_g: &sc.ids_g,
            ids_src1: &sc.ids_src1,
            ids_dst: &sc.ids_dst,
            expert_bounds: &sc.expert_bounds,
        };
        picks.ids_with_weights(io, n, Some(&sc.weights))
    }

    fn moe_grouped_gate_up(
        io: &StepIo<'_, Cuda>,
        [gate, up]: [&str; 2],
        d: moe::Dims,
        picks: &GemmQIds<'_>,
        x_f32: DeviceRange<'_>,
        sc: &moe::Scratch<DeviceBuffer>,
        n: usize,
    ) -> Result<(), EngError> {
        let gu_row = d.used * 2 * d.inner * 4;
        let stride = 2 * d.inner;
        let rows = experts::token_rows(
            picks,
            x_f32,
            d.hidden,
            sc.routed_q8
                .range(0, moe::product_q8_bytes(d.hidden, n * d.used)?)?,
        );
        for (name, offset) in [(gate, 0), (up, d.inner * 4)] {
            let dst = sc.gate_up.range(offset, n * gu_row - offset)?;
            experts::grouped(io, name, picks, &rows, stride, dst)?;
        }
        if let Some(ids_g) = picks.inactive_ids_g() {
            io.ctx.gemm_q_zero_inactive(
                io.stream,
                crate::kernels::cuda::prefill::gemm_q::GemmQZeroInactiveCall {
                    total_cols: n * d.used,
                    rows: stride,
                    ld: stride,
                    ids_g,
                    dst: sc.gate_up.range(0, n * gu_row)?,
                },
            )?;
        }
        Ok(())
    }

    fn moe_grouped_down(
        io: &StepIo<'_, Cuda>,
        name: &str,
        d: moe::Dims,
        picks: &GemmQIds<'_>,
        sc: &moe::Scratch<DeviceBuffer>,
        n: usize,
    ) -> Result<(), EngError> {
        let rows = experts::slot_rows(
            picks,
            sc.act.range(0, n * d.used * d.inner * 4)?,
            d.inner,
            sc.act_product_q8
                .range(0, moe::product_q8_bytes(d.inner, n * d.used)?)?,
        );
        let dst = sc.down.range(0, n * d.used * d.hidden * 4)?;
        experts::grouped(io, name, picks, &rows, d.hidden, dst)?;
        if let Some(ids_g) = picks.inactive_ids_g() {
            io.ctx.gemm_q_zero_inactive(
                io.stream,
                crate::kernels::cuda::prefill::gemm_q::GemmQZeroInactiveCall {
                    total_cols: n * d.used,
                    rows: d.hidden,
                    ld: d.hidden,
                    ids_g,
                    dst,
                },
            )?;
        }
        Ok(())
    }

    fn relative_query_heads(shape: CudaRelativeAttentionShape) -> usize {
        shape.query_heads
    }

    fn relative_prep_row<'a>(
        ctx: &CudaContext,
        stream: &DeviceStream,
        ranges: [DeviceRange<'a>; 15],
        shape: CudaPrepShape,
        history: usize,
        math: CudaPrepMath,
        pos: DeviceRange<'a>,
    ) -> Result<(), EngError> {
        ctx.relative_prep_direct(
            stream,
            ranges,
            shape,
            history,
            (math, math.log.map(|_| pos)),
        )
    }

    fn relative_attention_row<'a>(
        ctx: &CudaContext,
        stream: &DeviceStream,
        shape: CudaRelativeAttentionShape,
        kv_format: CudaRelativeKvFormat,
        hadamard_sign_seed: Option<u64>,
        [
            out,
            k_cache,
            v_cache,
            status,
            q,
            k,
            v,
            relative,
            table,
            sinks,
            gates,
            pos,
        ]: [DeviceRange<'a>; 12],
        split: Option<(DeviceRange<'a>, usize)>,
    ) -> Result<(), EngError> {
        let call = CudaRelativeAttentionCall {
            shape,
            kv_format,
            hadamard_sign_seed,
            q,
            k,
            v,
            relative,
            sinks,
            gates,
            out,
            table,
            pos,
            status,
            k_cache,
            v_cache,
        };
        match split {
            Some((scratch, splits)) => ctx.relative_attention_split(stream, call, scratch, splits),
            None => ctx.relative_attention(stream, call),
        }
    }

    fn dense_matvec_row(
        ctx: &CudaContext,
        stream: &DeviceStream,
        dtype: DenseDtype,
        rows: usize,
        cols: usize,
        w: DeviceRange<'_>,
        x: DeviceRange<'_>,
        y: DeviceRange<'_>,
    ) -> Result<(), EngError> {
        ctx.dense_gemv(
            stream,
            DenseGemvCall {
                shape: DenseGemvShape::packed(1, rows, cols),
                dtype,
                w,
                x,
                y,
            },
        )
    }

    fn gdn_conv_strided(
        ctx: &CudaContext,
        stream: &DeviceStream,
        m: usize,
        channels: usize,
        ld: usize,
        proj: DeviceRange<'_>,
        weights: DeviceRange<'_>,
        state: DeviceRange<'_>,
        out: DeviceRange<'_>,
    ) -> Result<(), EngError> {
        #[cfg(all(test, feature = "native-cuda", target_os = "linux"))]
        super::spec_host::test_stages::record_ranges(
            ctx,
            stream,
            "conv.in".to_owned(),
            &[("proj", channels * 4, proj), ("ring", 0, state)],
        )?;
        let call = CudaGdnConvCall {
            shape: CudaGdnConvShape { m, channels, ld },
            proj,
            weights,
            state,
            out,
        };
        if conv::silu_uses_rows_kernel(m) {
            ctx.gdn_conv_rows(stream, call, conv::SILU_ROWS_PER_THREAD)
        } else {
            ctx.gdn_conv(stream, call)
        }
    }

    fn gdn_delta_heads(
        io: &StepIo<'_, Cuda>,
        shape: delta::HeadsShape,
        conv: DeviceRange<'_>,
        proj: DeviceRange<'_>,
        a: DeviceRange<'_>,
        dt_bias: DeviceRange<'_>,
        norm_w: DeviceRange<'_>,
        state: DeviceRange<'_>,
        out: DeviceRange<'_>,
    ) -> Result<(), EngError> {
        #[cfg(all(test, feature = "native-cuda", target_os = "linux"))]
        super::spec_host::test_stages::record_ranges(
            io.ctx,
            io.stream,
            "delta.in".to_owned(),
            &[
                ("conv_out", shape.conv_ld * 4, conv),
                ("proj", shape.ld * 4, proj),
                ("record", 0, state),
            ],
        )?;
        // A few rows run the one-step rule row after row, so each has the bits of a step of its
        // own. AddEpsSigmoid uses gdn_scan_seq_form for every row count, matching GdnForm::FLASH_NEXT_GGUF.
        if shape.form == delta::GdnHeadsForm::AddEpsSigmoid {
            io.ctx.gdn_scan_seq_form(
                io.stream,
                GdnScanSeqCall {
                    shape: ScanShape {
                        m: shape.m,
                        p0: shape.p0 as i64,
                        ctx_tokens: shape.context,
                        n_k_heads: shape.key_heads,
                        n_v_heads: shape.value_heads,
                        head_dim: shape.value_dim,
                        conv_ld: shape.conv_ld,
                        ld: shape.ld,
                        z_off: shape.z_off,
                        beta_off: shape.beta_off,
                        alpha_off: shape.alpha_off,
                    },
                    eps: GDN_SCAN_EPS,
                    conv,
                    proj,
                    weights: ScanWeights { a, dt_bias, norm_w },
                    state,
                    o_out: out,
                    status: None,
                },
                GdnForm::FLASH_NEXT_GGUF,
            )
        } else if shape.m <= FEW_ROWS {
            io.ctx.gdn_delta(
                io.stream,
                CudaDeltaCall {
                    shape: CudaDeltaShape {
                        m: shape.m,
                        n_k_heads: shape.key_heads,
                        n_v_heads: shape.value_heads,
                        conv_ld: shape.conv_ld,
                        ld: shape.ld,
                        z_off: shape.z_off,
                        beta_off: shape.beta_off,
                        alpha_off: shape.alpha_off,
                    },
                    eps: CUDA_GDN_EPS,
                    conv,
                    proj,
                    weights: CudaDeltaWeights { a, dt_bias, norm_w },
                    state,
                    out,
                },
            )
        } else {
            io.ctx.gdn_scan_seq(
                io.stream,
                GdnScanSeqCall {
                    shape: ScanShape {
                        m: shape.m,
                        p0: shape.p0 as i64,
                        ctx_tokens: shape.context,
                        n_k_heads: shape.key_heads,
                        n_v_heads: shape.value_heads,
                        head_dim: shape.value_dim,
                        conv_ld: shape.conv_ld,
                        ld: shape.ld,
                        z_off: shape.z_off,
                        beta_off: shape.beta_off,
                        alpha_off: shape.alpha_off,
                    },
                    eps: GDN_SCAN_EPS,
                    conv,
                    proj,
                    weights: ScanWeights { a, dt_bias, norm_w },
                    state,
                    o_out: out,
                    status: None,
                },
            )
        }
    }

    fn gdn_delta_householder(
        io: &StepIo<'_, Cuda>,
        dims: (usize, usize, usize, usize),
        rule: (usize, usize),
        params: (f32, Option<f32>),
        inputs: (
            DeviceRange<'_>,
            DeviceRange<'_>,
            DeviceRange<'_>,
            DeviceRange<'_>,
        ),
        weights: (
            DeviceRange<'_>,
            DeviceRange<'_>,
            DeviceRange<'_>,
            DeviceRange<'_>,
        ),
        state_and_out: (
            DeviceRange<'_>,
            DeviceRange<'_>,
            DeviceRange<'_>,
            DeviceRange<'_>,
        ),
    ) -> Result<(), EngError> {
        io.run(BlockOp::gdp_step(
            dims,
            rule,
            params,
            inputs,
            weights,
            state_and_out,
        )?)
    }

    fn gdn_delta_channels(
        io: &StepIo<'_, Cuda>,
        layer: &delta::Delta<'_, Cuda>,
        c: delta::Channels<'_, Cuda>,
        input: Rows<'_, Cuda>,
        x_f32: &DeviceBuffer,
        r: delta::ChannelRows<'_, Cuda>,
        conv: DeviceRange<'_>,
        a: DeviceRange<'_>,
        norm_w: DeviceRange<'_>,
        record: DeviceRange<'_>,
        context: usize,
        read: DeviceRange<'_>,
        n: usize,
        p0: usize,
    ) -> Result<(), EngError> {
        let (vh, vd, conv_dim) = (layer.value_heads, layer.value_dim, layer.conv_dim);
        let (width, in_dim) = (vh * vd, c.q.k());
        io.project(c.gate, input, r.gate_in, n)?;
        io.half_project(c.decay_a.0, c.decay_a.1, x_f32, r.low, n, c.rank, in_dim)?;
        io.half_project(
            c.decay_b.0,
            c.decay_b.1,
            r.low,
            r.decay_in,
            n,
            width,
            c.rank,
        )?;
        io.half_project(c.beta.0, c.beta.1, x_f32, r.beta, n, vh, in_dim)?;
        io.half_project(c.delta.0, c.delta.1, x_f32, r.delta, n, vh, in_dim)?;
        let (decay, strengths) = (
            r.decay.range(0, n * width * 4)?,
            r.strengths.range(0, n * (width + vh) * 4)?,
        );
        io.run(BlockOp::rda_pack(
            n,
            vh,
            vd,
            c.lower_bound,
            RdaInputs {
                g1: r.decay_in.range(0, n * width * 4)?,
                dt_bias: layer.dt_bias.slice(0, width * 4)?,
                a,
                beta: r.beta.range(0, n * vh * 4)?,
                delta: r.delta.range(0, n * vh * 4)?,
                g2: r.gate_in.range(0, n * width * 4)?,
            },
            RdaPacked {
                qkv: conv,
                decay,
                proj: strengths,
            },
        )?)?;
        // The q and k L2 norms in the ggml form, a sigmoid output gate over the per-head RMS norm.
        io.ctx.gdn_scan_seq_channel_decay(
            io.stream,
            GdnChannelScanCall {
                shape: ScanShape {
                    m: n,
                    p0: p0 as i64,
                    ctx_tokens: context,
                    n_k_heads: layer.key_heads,
                    n_v_heads: vh,
                    head_dim: vd,
                    conv_ld: conv_dim,
                    ld: width + vh,
                    z_off: 0,
                    beta_off: width,
                    alpha_off: width,
                },
                eps: GDN_SCAN_EPS,
                norm_eps: c.norm_eps,
                conv,
                proj: strengths,
                decay,
                norm_w,
                state: record,
                o_out: read,
                status: None,
            },
            GdnForm {
                key_heads: GdnKeyHeads::Tiled,
                l2: GdnL2::Ggml,
                gate: GdnGate::Sigmoid,
            },
        )
    }

    fn rotary_attend(
        io: &StepIo<'_, Cuda>,
        dims: attend::Dims,
        cache: attend::Cache<'_, Cuda>,
        q8: Option<attend::Q8Attend<'_, Cuda>>,
        ld: usize,
        n: usize,
        at: attend::At<'_, Cuda>,
        has_gate: bool,
        proj: DeviceRange<'_>,
        norms: Option<(DeviceRange<'_>, DeviceRange<'_>)>,
        inv_freq: Option<DeviceRange<'_>>,
        sinks: Option<DeviceRange<'_>>,
        query: DeviceRange<'_>,
        part: &DeviceBuffer,
        attended: DeviceRange<'_>,
    ) -> Result<(), EngError> {
        Self::rotary_attend_q8(
            io, dims, cache, q8, ld, n, at, has_gate, proj, norms, inv_freq, sinks, query, part,
            attended, None,
        )?;
        Ok(())
    }

    fn rotary_attend_q8(
        io: &StepIo<'_, Cuda>,
        dims: attend::Dims,
        cache: attend::Cache<'_, Cuda>,
        q8: Option<attend::Q8Attend<'_, Cuda>>,
        ld: usize,
        n: usize,
        at: attend::At<'_, Cuda>,
        has_gate: bool,
        proj: DeviceRange<'_>,
        norms: Option<(DeviceRange<'_>, DeviceRange<'_>)>,
        inv_freq: Option<DeviceRange<'_>>,
        sinks: Option<DeviceRange<'_>>,
        query: DeviceRange<'_>,
        part: &DeviceBuffer,
        attended: DeviceRange<'_>,
        attended_q8: Option<&DeviceBuffer>,
    ) -> Result<bool, EngError> {
        let rope = CudaRopeParams {
            eps: dims.eps,
            rope_base: dims.freq_base,
        };
        let slot = if cache.ring > 0 {
            CudaSlotMode::Ring(u32::try_from(cache.ring).map_err(|_| {
                EngError::BadRequest(format!(
                    "{}: ring {} exceeds u32::MAX",
                    io.family, cache.ring
                ))
            })?)
        } else {
            CudaSlotMode::Position
        };
        let span = match cache.window {
            Some(w) if w > 0 => CudaAttnSpan {
                window: i64::try_from(w).map_err(|_| {
                    EngError::BadRequest(format!("{}: window {w} overflows i64", io.family))
                })?,
                ring: i64::try_from(cache.ring).map_err(|_| {
                    EngError::BadRequest(format!(
                        "{}: ring {} overflows i64",
                        io.family, cache.ring
                    ))
                })?,
            },
            _ => CudaAttnSpan::FULL,
        };
        let args = RotaryAttendArgs {
            dims,
            cache,
            ld,
            n,
            has_gate,
            proj,
            norms,
            inv_freq,
            sinks,
            query,
            part,
            attended,
            rope,
            slot,
            span,
        };
        match at {
            attend::At::Row {
                pos,
                kv_len,
                status,
            } => {
                let row = RowPos {
                    pos,
                    kv_len,
                    status,
                };
                match q8 {
                    Some(q8_cfg) => Self::rotary_row_q8(io, &args, q8_cfg, row, attended_q8),
                    None => Self::rotary_row_f16(io, &args, row),
                }
            }
            attend::At::Chunk { p0, sm_count } => match q8 {
                Some(q8_cfg) => Self::rotary_chunk_q8(io, &args, q8_cfg, p0, sm_count),
                None => Self::rotary_chunk_f16(io, &args, p0, sm_count),
            },
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn sparse_attend(
        io: &StepIo<'_, Cuda>,
        dims: attend::Dims,
        indexer: attend::IndexerDims,
        read: attend::IndexerRead<'_, Cuda>,
        cache: attend::Cache<'_, Cuda>,
        ld: usize,
        n: usize,
        at: attend::At<'_, Cuda>,
        proj: DeviceRange<'_>,
        norms: Option<(DeviceRange<'_>, DeviceRange<'_>)>,
        inv_freq: DeviceRange<'_>,
        query: DeviceRange<'_>,
        part: &DeviceBuffer,
        attended: DeviceRange<'_>,
    ) -> Result<(), EngError> {
        use crate::kernels::cuda::resident::qsa_attn::{QsaAttnCall, QsaAttnShape};
        use crate::kernels::cuda::resident::qsa_index::{
            QsaIndexCall, QsaIndexer, QsaPosition, QsaScoreCall, QsaSelectCall,
        };

        let cache_rows = cache.rows;
        let (hq, hkv, hd) = (dims.heads, dims.kv_heads, dims.head_dim);
        let rope = CudaRopeParams {
            eps: dims.eps,
            rope_base: dims.freq_base,
        };
        let inv_freq = Some(inv_freq);
        let (k_cache, v_cache) = (
            cache.k.range(0, cache.k.bytes())?,
            cache.v.range(0, cache.v.bytes())?,
        );
        // The keys and values are appended as the rotary read appends them: the one-row form
        // reads its position from the step's device words, a chunk takes its first row's.
        let (position, status) = match at {
            attend::At::Row { pos, status, .. } => {
                io.ctx.attn_prep(
                    io.stream,
                    CudaAttnPrepCall {
                        shape: CudaAttnPrepShape {
                            m: n,
                            n_head: hq,
                            n_kv_head: hkv,
                            head_dim: hd,
                            n_rot: dims.rot_dims,
                            has_gate: true,
                            slot: CudaSlotMode::Position,
                            rows: cache_rows,
                            ld,
                        },
                        rope,
                        admit_pos: 0,
                        proj,
                        norms,
                        k_cache,
                        v_cache,
                        q: query,
                        pos,
                        status,
                        inv_freq,
                    },
                )?;
                (
                    QsaPosition::Device {
                        word: pos,
                        admit: 0,
                    },
                    Some(status),
                )
            }
            attend::At::Chunk { p0, .. } => {
                io.ctx.attn_prep_chunk(
                    io.stream,
                    AttnPrepChunkCall {
                        shape: AttnPrepChunkShape {
                            m: n,
                            n_head: hq,
                            n_kv_head: hkv,
                            head_dim: hd,
                            n_rot: dims.rot_dims,
                            has_gate: true,
                            slot: CudaSlotMode::Position,
                            rows: cache_rows,
                            ld,
                            p0: p0 as i64,
                        },
                        rope,
                        proj,
                        norms,
                        q: query,
                        mode: PrepChunkMode::AppendFp16 { k_cache, v_cache },
                        status: None,
                        inv_freq,
                    },
                )?;
                (QsaPosition::Host(p0), None)
            }
        };
        let spec = read.cache.spec;
        let (ratio, cap_blocks) = (spec.ratio as usize, spec.cap_blocks(cache_rows));
        let indexer = QsaIndexer {
            heads: indexer.heads as usize,
            dim: indexer.head_dim as usize,
            rotary_dim: indexer.rotary_dim as usize,
            theta: indexer.theta,
            eps: indexer.eps,
            ratio,
            cap_blocks,
        };
        let (keys, ring) = (
            read.cache
                .keys
                .range(0, spec.index_key_bytes(cache_rows)?)?,
            read.cache
                .rings
                .range(read.cache.ring_off, spec.raw_ring_bytes()?)?,
        );
        let idx_cols = indexer.heads * indexer.dim + indexer.dim;
        if ld < idx_cols {
            return Err(EngError::BadRequest(format!(
                "{}: the attention row of {ld} values cannot hold the indexer's {idx_cols}",
                io.family
            )));
        }
        let index_format = spec.format.kernel_format();
        io.ctx.qsa_index_in(
            io.stream,
            QsaIndexCall {
                indexer,
                m: n,
                ld,
                col_off: ld - idx_cols,
                position,
                proj,
                q_norm: read.q_norm,
                k_norm: read.k_norm,
                queries: read.queries,
                ring,
                keys,
                status,
                inv_freq,
            },
            index_format,
        )?;
        io.ctx.qsa_score_in(
            io.stream,
            QsaScoreCall {
                indexer,
                m: n,
                position,
                queries: read.queries,
                keys,
                scores: read.scores,
                status,
            },
            index_format,
        )?;
        io.ctx.qsa_select(
            io.stream,
            QsaSelectCall {
                indexer,
                m: n,
                budget_blocks: read.budget_blocks,
                position,
                scores: read.scores,
                blocks: read.chosen,
                status,
            },
        )?;
        let shape = QsaAttnShape {
            m: n,
            n_head: hq,
            n_kv_head: hkv,
            rows: cache_rows,
            ratio,
            budget_blocks: read.budget_blocks,
            // The splits the part buffer holds: `part` is a fixed scratch shared with the dense
            // read, and a split costs `n * n_head * 258 * 4` bytes.
            max_splits: {
                let per_split = n
                    .saturating_mul(hq)
                    .saturating_mul(QSA_ATTN_PART_STRIDE)
                    .saturating_mul(4);
                let fits = part.bytes().checked_div(per_split).unwrap_or(1);
                fits.clamp(1, dims.row_splits.min(QSA_ATTN_MAX_SPLITS))
            },
        };
        io.ctx.qsa_attn(
            io.stream,
            QsaAttnCall {
                shape,
                ld,
                scale: dims.scale,
                position,
                q: query,
                proj,
                k_cache,
                v_cache,
                chosen: read.chosen,
                part: part.range(0, shape.part_bytes()?)?,
                out: attended,
                status,
            },
        )
    }

    fn hyper_read(io: &StepIo<'_, Cuda>, call: HyperSiteRead<'_, Cuda>) -> Result<(), EngError> {
        use crate::kernels::cuda::resident::hyper::{
            HyperDtype as CudaHyperDtype, HyperReadCall, HyperScratch, HyperShape, HyperWeights,
        };
        let dtype = CudaHyperDtype::from(call.dtype);
        io.ctx.hyper_read(
            io.stream,
            HyperReadCall {
                shape: HyperShape {
                    m: call.shape.m,
                    branches: call.shape.branches,
                    hidden: call.shape.hidden,
                    rank: call.shape.rank,
                },
                eps: call.eps,
                x: call.x,
                weights: HyperWeights {
                    dtype,
                    norm: call.norm,
                    down: call.down,
                    up: call.up,
                    inject: call.inject,
                },
                scratch: HyperScratch {
                    normed: call.normed,
                    low: call.low,
                    mix: call.mix,
                },
                mixed: call.mixed,
                gate: call.gate,
            },
        )
    }

    fn hyper_apply(
        io: &StepIo<'_, Cuda>,
        shape: HyperSiteShape,
        x: DeviceRange<'_>,
        gate: DeviceRange<'_>,
        block: DeviceRange<'_>,
    ) -> Result<(), EngError> {
        use crate::kernels::cuda::resident::hyper::{HyperApplyCall, HyperShape};
        io.ctx.hyper_apply(
            io.stream,
            HyperApplyCall {
                shape: HyperShape {
                    m: shape.m,
                    branches: shape.branches,
                    hidden: shape.hidden,
                    rank: shape.rank,
                },
                x,
                gate,
                block,
            },
        )
    }

    fn quantize_q8_1_rows(
        io: &StepIo<'_, Cuda>,
        x: DeviceRange<'_>,
        y: &DeviceBuffer,
        width: usize,
        n: usize,
    ) -> Result<(), EngError> {
        #[cfg(all(test, feature = "native-cuda", target_os = "linux"))]
        super::spec_host::test_stages::record_ranges(
            io.ctx,
            io.stream,
            "quant.in".to_owned(),
            &[("rows", width * 4, x)],
        )?;
        io.ctx.quantize_q8_1(
            io.stream,
            QuantizeCall {
                x,
                y: y.range(0, q8(width, n))?,
                k: width,
                ncols: n,
            },
        )
    }

    fn quantize_gated_q8(
        io: &StepIo<'_, Cuda>,
        n: usize,
        width: usize,
        x: &DeviceBuffer,
        q8_out: &DeviceBuffer,
    ) -> Result<(), EngError> {
        io.quantize(n, width, x, None, Rows::q8(q8_out))
    }

    fn hc_read(
        io: &StepIo<'_, Cuda>,
        n: usize,
        hidden: usize,
        eps: f32,
        magnitude: f32,
        mix_dtype: HalfDtype,
        resid: DeviceRange<'_>,
        mix: DeviceRange<'_>,
        base: DeviceRange<'_>,
        scale: DeviceRange<'_>,
        input: DeviceRange<'_>,
        post: DeviceRange<'_>,
        comb: DeviceRange<'_>,
    ) -> Result<(), EngError> {
        let fn_dtype = match mix_dtype {
            HalfDtype::F16 => HcFnDtype::F16,
            HalfDtype::Bf16 => HcFnDtype::Bf16,
        };
        io.run(BlockOp::hc_read(
            n, hidden, eps, magnitude, fn_dtype, resid, mix, base, scale, input, post, comb,
        )?)
    }

    fn hc_mean_row(
        io: &StepIo<'_, Cuda>,
        row: usize,
        hidden: usize,
        resid: &DeviceBuffer,
        out: &DeviceBuffer,
    ) -> Result<(), EngError> {
        let resid_need = row
            .checked_add(1)
            .and_then(|r| r.checked_mul(4))
            .and_then(|r| r.checked_mul(hidden))
            .and_then(|r| r.checked_mul(4))
            .ok_or_else(|| {
                EngError::BadRequest(format!("{}: hc_mean resid size overflows", io.family))
            })?;
        io.run(BlockOp::hc_mean(
            row,
            hidden,
            resid.range(0, resid_need)?,
            out.range(0, hidden * 4)?,
        )?)
    }

    fn hyper_mix_apply(
        io: &StepIo<'_, Cuda>,
        n: usize,
        branches: usize,
        hidden: usize,
        x: DeviceRange<'_>,
        out: DeviceRange<'_>,
        mix: DeviceRange<'_>,
        gate: DeviceRange<'_>,
        block: DeviceRange<'_>,
    ) -> Result<(), EngError> {
        io.ctx.hyper_mix_apply(
            io.stream,
            CudaHyperMixApplyCall {
                shape: CudaHyperShape {
                    m: n,
                    branches,
                    hidden,
                    rank: 1,
                },
                x,
                out,
                mix,
                gate,
                block,
            },
        )
    }

    fn gated_mul_rows(
        io: &StepIo<'_, Cuda>,
        n: usize,
        width: usize,
        x: &DeviceBuffer,
        gate: &DeviceBuffer,
        out: Rows<'_, Cuda>,
    ) -> Result<(), EngError> {
        io.quantize(n, width, x, Some(gate), out)
    }

    fn mla_kv_prep(
        io: &StepIo<'_, Cuda>,
        n: usize,
        rank: usize,
        rope: usize,
        pos0: usize,
        cells: usize,
        eps: f32,
        kv: DeviceRange<'_>,
        norm_w: DeviceRange<'_>,
        cache: DeviceRange<'_>,
        step_pos: Option<DeviceRange<'_>>,
    ) -> Result<(), EngError> {
        if let Some(pos_word) = step_pos {
            if n != 1 || io.exact {
                return Err(EngError::BadRequest(format!(
                    "{}: step_pos requires a single non-exact row",
                    io.family
                )));
            }
            io.run(BlockOp::mla_kv_prep_step(
                rank, rope, cells, eps, kv, norm_w, cache, pos_word,
            )?)
        } else {
            io.run(BlockOp::mla_kv_prep(
                n, rank, rope, pos0, cells, eps, kv, norm_w, cache,
            )?)
        }
    }

    fn mla_attend(
        io: &StepIo<'_, Cuda>,
        d: attend::latent::Dims,
        rows: &attend::latent::LatentRows<'_, Cuda>,
        n: usize,
        p0: usize,
    ) -> Result<(), EngError> {
        attend::latent::attend(io, d, rows, n, p0)
    }
}

#[cfg(feature = "native-cuda")]
impl StepIo<'_, Cuda> {
    pub(crate) fn run(&self, op: BlockOp<'_>) -> Result<(), EngError> {
        self.ctx.block_op(self.stream, op)
    }

    fn has_gemm_q_scratch(&self, k: usize, n: usize) -> bool {
        gemm_q_act_bytes(k, n).is_ok_and(|need| self.product_q8.bytes() >= need)
            && self
                .ctx
                .gemm_q_fixup_bytes()
                .is_ok_and(|need| self.fixup.bytes() >= need)
    }

    fn batched_with_min_rows(
        &self,
        weight: &NativeWeight,
        n: usize,
        min_rows: usize,
    ) -> Option<gemm_q::DenseProduct> {
        if n > MATVEC_ROWS {
            return gemm_q::dense_product(self.ctx, weight);
        }
        if self.exact || n < min_rows {
            return None;
        }
        let capable = gemm_q::dense_gemm_q_serves(self.ctx, weight);
        let fits = self.has_gemm_q_scratch(weight.k(), n);
        if admits_gemm_q_below_matvec(n, min_rows, MATVEC_ROWS, capable, fits) {
            return Some(gemm_q::DenseProduct::GemmQ);
        }
        None
    }

    fn batched(&self, weight: &NativeWeight, n: usize) -> Option<gemm_q::DenseProduct> {
        self.batched_with_min_rows(weight, n, gemm_q_min_rows())
    }

    /// [`Self::project_into`] through the matvec for rows that land apart. The matvec writes its
    /// rows back to back. A few rows go there in one launch into batched-product scratch, and one
    /// copy spreads them. More rows go one at a time.
    fn project_apart(
        &self,
        weight: &NativeWeight,
        x: Rows<'_, Cuda>,
        n: usize,
        out: Out<'_, Cuda>,
    ) -> Result<(), EngError> {
        let (k, rows) = (weight.k(), weight.n_rows());
        let together = n * rows * 4;
        if n <= MATVEC_ROWS && together <= self.product_q8.bytes() {
            let spill = self.product_q8.range(0, together)?;
            self.ctx
                .matvec_native(self.stream, weight, x.q8.range(0, q8(k, n))?, spill, n)?;
            let segment = PackSegment {
                src: spill,
                n: rows,
                dst_off: out.col_off,
            };
            let span = ((n - 1) * out.ld + out.col_off + rows) * 4;
            return self.ctx.pack_rows(
                self.stream,
                PackRowsCall {
                    m: n,
                    ld: out.ld,
                    dst: out.dst.slice(0, span.min(out.dst.bytes()))?,
                    segments: vec![segment],
                },
            );
        }
        let row = q8(k, 1);
        for t in 0..n {
            let y = out.dst.slice((t * out.ld + out.col_off) * 4, rows * 4)?;
            self.ctx
                .matvec_native(self.stream, weight, x.q8.range(t * row, row)?, y, 1)?;
        }
        Ok(())
    }

    /// The projection `y[t] = W x[t]` of `n` f32 rows through the F16 or BF16 matrix `w`, `rows`
    /// by `cols`. Larger non-exact F16 chunks run on f16 tensor cores with f32 accumulation.
    /// BF16 matrices, few-row steps, and the exact route keep the scalar f32 matvec.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn half_project(
        &self,
        w: DeviceRange<'_>,
        dtype: HalfDtype,
        x: &DeviceBuffer,
        y: &DeviceBuffer,
        n: usize,
        rows: usize,
        cols: usize,
    ) -> Result<(), EngError> {
        if dtype == HalfDtype::F16
            && !self.exact
            && n > FEW_ROWS
            && n <= 65536
            && rows <= 1_048_576
            && cols <= 65536
            && w.offset().is_multiple_of(4)
        {
            return self.run(BlockOp::f16_gemm(
                n,
                rows,
                cols,
                x.range(0, n * cols * 4)?,
                w,
                y.range(0, n * rows * 4)?,
            )?);
        }
        let dense_dtype = match dtype {
            HalfDtype::F16 => DenseDtype::F16,
            HalfDtype::Bf16 => DenseDtype::Bf16,
        };
        self.ctx.dense_gemv_exact(
            self.stream,
            DenseGemvCall {
                shape: DenseGemvShape::packed(n, rows, cols),
                dtype: dense_dtype,
                w,
                x: x.range(0, n * cols * 4)?,
                y: y.range(0, n * rows * 4)?,
            },
        )
    }

    /// Quantizes `n` rows of `width` f32 values (x * sigmoid(gate) with a given gate) into q8_1
    /// rows. Also writes the f32 product for `out` buffers with f32 rows.
    pub(crate) fn quantize(
        &self,
        n: usize,
        width: usize,
        x: &DeviceBuffer,
        gate: Option<&DeviceBuffer>,
        out: Rows<'_, Cuda>,
    ) -> Result<(), EngError> {
        self.run(BlockOp::gated_quant(
            n,
            width,
            x.range(0, n * width * 4)?,
            gate.map(|g| g.range(0, n * width * 4)).transpose()?,
            RowOutputs {
                q8: Some(out.q8.range(0, q8(width, n))?),
                f32: out.f32.map(|b| b.range(0, n * width * 4)).transpose()?,
            },
        )?)
    }
}

/// Metal backend marker implementing [`Device`].
#[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
#[derive(Clone, Copy)]
pub(crate) struct Metal;

/// Grouped expert CSR index ranges produced on the Metal device for chunked MoE prefill.
#[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
pub(crate) struct MetalExpertPicks<'a> {
    expert_bounds: MetalRange<'a>,
    ids_src: MetalRange<'a>,
    ids_dst: MetalRange<'a>,
}

#[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
fn metal_fused_moe_swiglu_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("FIFI_METAL_FUSED_MOE_SWIGLU").as_deref() != Ok("0"))
}

#[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
impl Device for Metal {
    type Context = MetalContext;
    type Stream = MetalFrame;
    type Weights = MetalWeights;
    type Buffer = MetalBuffer;
    type Range<'b> = MetalRange<'b>;
    type Weight = MetalWeight;
    type DenseDtype = MetalDenseDtype;
    type ExpertPicks<'a> = MetalExpertPicks<'a>;
    type PrepShape = MetalRelativePrepShape;
    type PrepMath = MetalRelativePrepMath;
    type PrepPos<'a> = i32;
    type RelativeAttentionShape = MetalRelativeAttentionShape;
    type RelativeKvFormat = MetalRelativeKvFormat;
    #[cfg(feature = "native-ane")]
    type AnePending = super::metal_ane::AneSharedPending;
    #[cfg(not(feature = "native-ane"))]
    type AnePending = ();

    const EXPERT_READS_F32: bool = true;

    const SPARSE_ATTEND: bool = true;

    fn buffer_bytes(buffer: &MetalBuffer) -> usize {
        buffer.bytes()
    }

    fn range_bytes(range: MetalRange<'_>) -> usize {
        range.bytes()
    }

    fn buffer_range<'b>(
        buffer: &'b MetalBuffer,
        offset: usize,
        bytes: usize,
    ) -> Result<MetalRange<'b>, EngError> {
        buffer.range(offset, bytes)
    }

    fn range_slice<'b>(
        range: Self::Range<'b>,
        offset: usize,
        bytes: usize,
    ) -> Result<Self::Range<'b>, EngError> {
        range.slice(offset, bytes)
    }

    fn zero_buffer(buffer: &MetalBuffer, stream: &MetalFrame) -> Result<(), EngError> {
        buffer.zero_at(&mut stream.borrow_mut(), 0, buffer.bytes())
    }

    fn weight_rows(weight: &MetalWeight) -> usize {
        weight.n_rows()
    }

    fn weight_k(weight: &MetalWeight) -> usize {
        weight.k()
    }

    fn native<'a>(
        weights: &'a MetalWeights,
        family: &str,
        name: &str,
    ) -> Result<&'a MetalWeight, EngError> {
        weights.native(family, name)
    }

    fn raw_range<'a>(
        weights: &'a MetalWeights,
        derived: Option<&'a MetalWeights>,
        family: &str,
        name: &str,
    ) -> Result<MetalRange<'a>, EngError> {
        match derived {
            Some(derived) if derived.has_raw(name) => derived.raw(family, name),
            _ => weights.raw(family, name),
        }
    }

    fn raw_half<'a>(
        weights: &'a MetalWeights,
        derived: Option<&'a MetalWeights>,
        family: &str,
        name: &str,
    ) -> Result<(MetalRange<'a>, HalfDtype), EngError> {
        let table = match derived {
            Some(derived) if derived.has_raw(name) => derived,
            _ => weights,
        };
        let (range, ty) = table.raw_half(family, name)?;
        let dtype = match ty {
            crate::weights::GgufType::F16 => HalfDtype::F16,
            crate::weights::GgufType::Bf16 => HalfDtype::Bf16,
            other => {
                return Err(EngError::Checkpoint(format!(
                    "{family}: tensor {name} has raw type {other:?}, expected F16 or BF16"
                )));
            }
        };
        Ok((range, dtype))
    }

    fn norm(
        io: &StepIo<'_, Metal>,
        n: usize,
        norm: Norm<'_, '_, Metal>,
        y: MetalRange<'_>,
        _q8_out: MetalRange<'_>,
    ) -> Result<(), EngError> {
        io.stream.borrow_mut().rms_norm(MetalRmsNormCall {
            rows: n,
            n: norm.d,
            eps: norm.eps,
            x: norm.x,
            delta: norm.delta,
            weight: norm.weight,
            out: y,
        })
    }

    fn project_into(
        io: &StepIo<'_, Metal>,
        weight: &MetalWeight,
        x: Rows<'_, Metal>,
        n: usize,
        out: Out<'_, Metal>,
    ) -> Result<(), EngError> {
        if n == 0 {
            return Err(EngError::BadRequest(format!(
                "{}: a Metal projection needs at least one row",
                io.family
            )));
        }
        let f32_rows = x.f32.ok_or_else(|| {
            EngError::BadRequest(format!(
                "{}: Metal projections require f32 activation rows",
                io.family
            ))
        })?;
        let (k, rows) = (weight.k(), weight.n_rows());
        let w = io.weights.weight_range(weight)?;
        let mut frame = io.stream.borrow_mut();
        match weight.encoding() {
            MetalWeightEncoding::Quant(quant) => {
                let x_slice = f32_rows.range(0, n * k * 4)?;
                let y_off = out.dst.offset() + out.col_off * 4;
                let y_span = ((n - 1) * out.ld + rows) * 4;
                let y_slice = out.dst.buffer().range(y_off, y_span)?;
                frame.gguf_matvec(MetalGgufMatvecCall {
                    shape: MetalDenseGemvShape {
                        m: n,
                        rows,
                        cols: k,
                        ld_x: k,
                        ld_y: out.ld,
                    },
                    quant,
                    w,
                    x: x_slice,
                    y: y_slice,
                })?;
            }
            MetalWeightEncoding::Dense(dtype) => {
                if n >= 2 && dense_gemm_mma_enabled() {
                    let x_slice = f32_rows.range(0, n * k * 4)?;
                    let y_off = out.dst.offset() + out.col_off * 4;
                    let y_span = ((n - 1) * out.ld + rows) * 4;
                    let y_slice = out.dst.buffer().range(y_off, y_span)?;
                    frame.dense_gemm_mma(MetalDenseGemvCall {
                        shape: MetalDenseGemvShape {
                            m: n,
                            rows,
                            cols: k,
                            ld_x: k,
                            ld_y: out.ld,
                        },
                        dtype,
                        w,
                        x: x_slice,
                        y: y_slice,
                    })?;
                } else {
                    let mut at = 0;
                    while at < n {
                        let take = (n - at).min(GEMM_MAX_M);
                        let x_slice = f32_rows.range(at * k * 4, take * k * 4)?;
                        let y_off = out.dst.offset() + (at * out.ld + out.col_off) * 4;
                        let y_span = ((take - 1) * out.ld + rows) * 4;
                        let y_slice = out.dst.buffer().range(y_off, y_span)?;
                        let call = MetalDenseGemvCall {
                            shape: MetalDenseGemvShape {
                                m: take,
                                rows,
                                cols: k,
                                ld_x: k,
                                ld_y: out.ld,
                            },
                            dtype,
                            w,
                            x: x_slice,
                            y: y_slice,
                        };
                        if take == 1 {
                            frame.dense_gemv(call)?;
                        } else {
                            frame.dense_gemm(call)?;
                        }
                        at += take;
                    }
                }
            }
        }
        Ok(())
    }

    fn row_add(
        io: &StepIo<'_, Metal>,
        out: MetalRange<'_>,
        x: MetalRange<'_>,
        y: MetalRange<'_>,
        len: usize,
    ) -> Result<(), EngError> {
        io.stream.borrow_mut().row_add(MetalRowAddCall {
            out,
            x,
            y,
            n: len,
            flag: None,
            fused: false,
        })
    }

    fn rows_add_scaled_bias(
        io: &StepIo<'_, Metal>,
        rows: usize,
        dim: usize,
        scale: f32,
        x: MetalRange<'_>,
        bias: MetalRange<'_>,
    ) -> Result<(), EngError> {
        io.stream.borrow_mut().rows_add_scaled_bias(
            crate::kernels::metal::resident::block_ops::RowsAddScaledBiasCall {
                rows,
                dim,
                scale,
                x,
                bias,
            },
        )
    }

    fn gelu_tanh_join(
        io: &StepIo<'_, Metal>,
        _n: usize,
        _width: usize,
        _scratch: ffn::Scratch<'_, Metal>,
        _q8_rows: bool,
    ) -> Result<(), EngError> {
        Err(EngError::BadRequest(format!(
            "{}: the GELU-tanh join runs on CUDA only",
            io.family
        )))
    }

    fn swiglu_join(
        io: &StepIo<'_, Metal>,
        n: usize,
        width: usize,
        scratch: ffn::Scratch<'_, Metal>,
        _q8_rows: bool,
    ) -> Result<(), EngError> {
        let act_f32 = scratch.act.f32.ok_or_else(|| {
            EngError::BadRequest(format!("{}: the swiglu rows need f32 scratch", io.family))
        })?;
        let (gate, up) = (scratch.gate, scratch.up);
        if gate.ld != up.ld || gate.col_off != 0 || gate.dst.offset() != up.dst.offset() {
            return Err(EngError::BadRequest(format!(
                "{}: the swiglu gate and up rows do not share one buffer",
                io.family
            )));
        }
        io.stream.borrow_mut().swiglu_rows(MetalSwigluRowsCall {
            shape: MetalSwigluRowsShape {
                rows: n,
                n_ff: width,
                up_off: up.col_off,
                ld_in: gate.ld,
                ld_out: width,
            },
            gu: gate.dst,
            act: act_f32.range(0, n * width * 4)?,
        })
    }

    fn situ_join(
        io: &StepIo<'_, Metal>,
        n: usize,
        width: usize,
        beta: f32,
        linear_beta: f32,
        scratch: ffn::Scratch<'_, Metal>,
    ) -> Result<(), EngError> {
        let act_f32 = scratch.act.f32.ok_or_else(|| {
            EngError::BadRequest(format!("{}: the SiTU rows need f32 scratch", io.family))
        })?;
        let (gate, up) = (scratch.gate, scratch.up);
        let out_bytes = n
            .checked_mul(width)
            .and_then(|e| e.checked_mul(4))
            .ok_or_else(|| {
                EngError::BadRequest(format!("{}: SiTU output size overflows", io.family))
            })?;
        io.stream.borrow_mut().situ_rows(MetalSituRowsCall {
            rows: n,
            width,
            ld_gate: gate.ld,
            ld_up: up.ld,
            gate_off: gate.col_off,
            up_off: up.col_off,
            beta,
            linear_beta,
            gate: gate.dst,
            up: up.dst,
            out: act_f32.range(0, out_bytes)?,
        })
    }

    fn dense_head(
        io: &StepIo<'_, Metal>,
        codes: MetalRange<'_>,
        dtype: MetalDenseDtype,
        rows: usize,
        cols: usize,
        input: MetalRange<'_>,
        logits: &MetalBuffer,
    ) -> Result<(), EngError> {
        io.stream.borrow_mut().dense_gemv(MetalDenseGemvCall {
            shape: MetalDenseGemvShape::packed(1, rows, cols),
            dtype,
            w: codes,
            x: input,
            y: logits.range(0, rows * 4)?,
        })
    }

    fn softcap_in_place(
        io: &StepIo<'_, Metal>,
        logits: MetalRange<'_>,
        vocab: usize,
        cap: f32,
    ) -> Result<(), EngError> {
        io.stream.borrow_mut().softcap_in_place(MetalSoftcapCall {
            x: logits,
            n: vocab,
            cap,
        })
    }

    fn copy_device(
        _ctx: &MetalContext,
        stream: &MetalFrame,
        src: MetalRange<'_>,
        dst: MetalRange<'_>,
    ) -> Result<(), EngError> {
        stream.borrow_mut().copy_device(src, dst)
    }

    fn depth_mix_states(
        _ctx: &MetalContext,
        stream: &MetalFrame,
        state: MetalRange<'_>,
        query: Option<MetalRange<'_>>,
        gamma: Option<MetalRange<'_>>,
        out: MetalRange<'_>,
        health: MetalRange<'_>,
        shape: DepthMixShape,
        states: DepthStates,
    ) -> Result<(), EngError> {
        stream.borrow_mut().depth_attention_mix_states(
            MetalDepthMixStatesCall {
                state,
                query,
                gamma,
                out,
                health,
            },
            MetalDepthMixStatesShape {
                first_block: shape.first_block,
                blocks: shape.blocks,
                width: shape.width,
                out_stride: shape.out_stride,
                mix_eps: shape.mix_eps,
                norm_eps: shape.norm_eps,
            },
            MetalDepthStates {
                rows: states.rows,
                stride: states.stride,
            },
        )
    }

    fn depth_mix_jobs(
        _ctx: &MetalContext,
        stream: &MetalFrame,
        jobs: &[DepthMixJob<'_, '_, Metal>],
        health: MetalRange<'_>,
        width: usize,
        eps: f32,
    ) -> Result<(), EngError> {
        let metal_jobs: Vec<MetalDepthMixJob<'_>> = jobs
            .iter()
            .map(|job| MetalDepthMixJob {
                state: job.state,
                query: job.query,
                out: job.out,
                first_block: job.first_block,
                blocks: job.blocks,
            })
            .collect();
        stream
            .borrow_mut()
            .depth_attention_mix_jobs(&metal_jobs, &health, (width, eps))
    }

    fn depth_seal_states(
        _ctx: &MetalContext,
        stream: &MetalFrame,
        state: MetalRange<'_>,
        next: MetalRange<'_>,
        health: MetalRange<'_>,
        shape: DepthStreamShape,
        states: DepthStates,
    ) -> Result<(), EngError> {
        stream.borrow_mut().depth_attention_seal_states(
            MetalDepthSealCall {
                state,
                next,
                health,
            },
            MetalDepthStreamShape {
                blocks: shape.blocks,
                width: shape.width,
                eps: shape.eps,
            },
            MetalDepthStates {
                rows: states.rows,
                stride: states.stride,
            },
        )
    }

    fn depth_add_states(
        _ctx: &MetalContext,
        stream: &MetalFrame,
        state: MetalRange<'_>,
        row: MetalRange<'_>,
        health: MetalRange<'_>,
        width: usize,
        states: DepthStates,
    ) -> Result<(), EngError> {
        stream.borrow_mut().depth_attention_add_states(
            MetalDepthAddCall { state, row, health },
            width,
            MetalDepthStates {
                rows: states.rows,
                stride: states.stride,
            },
        )
    }

    fn short_conv_row(
        _ctx: &MetalContext,
        stream: &MetalFrame,
        input: MetalRange<'_>,
        taps: MetalRange<'_>,
        history: MetalRange<'_>,
        out: MetalRange<'_>,
        add: Option<MetalRange<'_>>,
        health: MetalRange<'_>,
        width: usize,
        taps_len: usize,
    ) -> Result<(), EngError> {
        stream.borrow_mut().short_conv(MetalShortConvCall {
            input,
            kernel: taps,
            history,
            out,
            state: add,
            health,
            width,
            taps: taps_len,
        })
    }

    fn router_sigmoid(
        io: &StepIo<'_, Metal>,
        shape: RouteShape,
        x: MetalRange<'_>,
        w: MetalRange<'_>,
        bias: Option<MetalRange<'_>>,
        rule: moe::SigmoidRule,
        logits: MetalRange<'_>,
        ids: MetalRange<'_>,
        weights: MetalRange<'_>,
        status: MetalRange<'_>,
    ) -> Result<(), EngError> {
        let bias = match (bias, rule) {
            (Some(bias), moe::SigmoidRule::Device) => {
                Some(MetalRouterSigmoidBias::KernelRounded(bias))
            }
            (Some(bias), moe::SigmoidRule::Host { floor, scale }) => {
                Some(MetalRouterSigmoidBias::HostRounded {
                    values: bias,
                    floor,
                    scale,
                })
            }
            (None, moe::SigmoidRule::Device) => None,
            (None, moe::SigmoidRule::Host { .. }) => {
                return Err(EngError::BadRequest(format!(
                    "{}: host-rounded sigmoid routing requires a router bias tensor",
                    io.family
                )));
            }
        };
        let shape = MetalRouterShape {
            m: shape.m,
            hidden: shape.hidden,
            n_expert: shape.n_expert,
            top_k: shape.top_k,
        };
        let mut frame = io.stream.borrow_mut();
        frame.router_logits_rows(MetalRouterLogitsCall {
            shape,
            x,
            w,
            logits,
        })?;
        frame.router_sigmoid_select_rows(MetalRouterSigmoidCall {
            shape,
            logits,
            ids,
            weights,
            status,
            bias,
        })
    }

    fn router_softmax(
        io: &StepIo<'_, Metal>,
        shape: RouteShape,
        x: MetalRange<'_>,
        w: MetalRange<'_>,
        w_shared: Option<MetalRange<'_>>,
        logits: MetalRange<'_>,
        ids: MetalRange<'_>,
        weights: MetalRange<'_>,
        shared_gate: Option<MetalRange<'_>>,
        status: MetalRange<'_>,
    ) -> Result<(), EngError> {
        io.stream.borrow_mut().router(MetalRouterCall {
            shape: MetalRouterShape {
                m: shape.m,
                hidden: shape.hidden,
                n_expert: shape.n_expert,
                top_k: shape.top_k,
            },
            x,
            weights: MetalRouterWeights { w, w_shared },
            logits,
            out: MetalRouterOut {
                ids,
                weights,
                shared_gate,
                status,
            },
        })
    }

    fn matvec_expert(
        io: &StepIo<'_, Metal>,
        weight: &MetalWeight,
        x: ExpertInput<'_, Metal>,
        ids: MetalRange<'_>,
        y: MetalRange<'_>,
        step: ExpertStep,
    ) -> Result<(), EngError> {
        let ExpertInput::F32(x) = x else {
            return Err(EngError::BadRequest(format!(
                "{}: Metal routed-expert matvec requires f32 activation rows",
                io.family
            )));
        };
        let w_stack = io.weights.weight_range(weight)?;
        match weight.encoding() {
            MetalWeightEncoding::Dense(dtype) => {
                io.stream.borrow_mut().matvec_expert(MetalExpertMatvecCall {
                    dtype,
                    w_stack,
                    ids,
                    x,
                    x_per_slot: step.x_per_slot,
                    y,
                    y_slot_stride: step.y_slot_stride,
                    k: step.k,
                    rows: step.rows,
                    n_expert: step.n_expert,
                    n_used: step.n_used,
                })
            }
            MetalWeightEncoding::Quant(quant) => {
                io.stream
                    .borrow_mut()
                    .gguf_matvec_expert(MetalGgufExpertMatvecCall {
                        quant,
                        w_stack,
                        ids,
                        x,
                        x_per_slot: step.x_per_slot,
                        y,
                        y_slot_stride: step.y_slot_stride,
                        k: step.k,
                        rows: step.rows,
                        n_expert: step.n_expert,
                        n_used: step.n_used,
                    })
            }
        }
    }

    fn moe_fused_swiglu_serves(io: &StepIo<'_, Metal>, gate: &str, up: &str) -> bool {
        if !metal_fused_moe_swiglu_enabled() {
            return false;
        }
        matches!(
            (
                io.native(gate).map(|w| w.encoding()),
                io.native(up).map(|w| w.encoding()),
            ),
            (
                Ok(MetalWeightEncoding::Quant(q_gate)),
                Ok(MetalWeightEncoding::Quant(q_up)),
            ) if q_gate == q_up
        )
    }

    fn matvec_expert_swiglu(
        io: &StepIo<'_, Metal>,
        gate: &MetalWeight,
        up: &MetalWeight,
        x: MetalRange<'_>,
        ids: MetalRange<'_>,
        act: MetalRange<'_>,
        step: moe::ExpertStep,
    ) -> Result<(), EngError> {
        let (MetalWeightEncoding::Quant(q_gate), MetalWeightEncoding::Quant(q_up)) =
            (gate.encoding(), up.encoding())
        else {
            return Err(EngError::BadRequest(format!(
                "{}: Metal fused expert SwiGLU requires quantized gate and up weights",
                io.family
            )));
        };
        if q_gate != q_up {
            return Err(EngError::BadRequest(format!(
                "{}: Metal fused expert SwiGLU requires matching quant types ({q_gate:?} vs {q_up:?})",
                io.family
            )));
        }
        io.stream
            .borrow_mut()
            .gguf_matvec_expert_swiglu(MetalGgufExpertSwigluCall {
                quant: q_gate,
                w_gate: io.weights.weight_range(gate)?,
                w_up: io.weights.weight_range(up)?,
                ids,
                x,
                x_per_slot: step.x_per_slot,
                act,
                act_slot_stride: step.y_slot_stride,
                k: step.k,
                rows: step.rows,
                n_expert: step.n_expert,
                n_used: step.n_used,
            })
    }

    fn moe_grouped_serves(io: &StepIo<'_, Metal>, name: &str) -> bool {
        io.native(name)
            .is_ok_and(|w| matches!(w.encoding(), MetalWeightEncoding::Quant(_)))
    }

    fn moe_stack_profile(io: &StepIo<'_, Metal>, name: &str) -> moe::StackDispatchProfile {
        let Ok(w) = io.native(name) else {
            return moe::StackDispatchProfile::generic(false);
        };
        match w.encoding() {
            MetalWeightEncoding::Quant(quant) => moe::StackDispatchProfile::from_gguf(
                quant.gguf(),
                true,
                false,
                metal_fused_moe_swiglu_enabled(),
            ),
            MetalWeightEncoding::Dense(_) => moe::StackDispatchProfile::generic(false),
        }
    }

    fn moe_grouped_picks<'a>(
        io: &StepIo<'_, Metal>,
        d: moe::Dims,
        sc: &'a moe::Scratch<MetalBuffer>,
        n: usize,
    ) -> Result<MetalExpertPicks<'a>, EngError> {
        let slots = n * d.used;
        let ids = sc.ids.range(0, slots * 4)?;
        let bounds_ints = metal_moe_bounds_u32_len(d.experts, slots)?;
        let expert_bounds = sc.expert_bounds.range(0, bounds_ints * 4)?;
        let ids_src = sc.ids_src1.range(0, slots * 4)?;
        let ids_dst = sc.ids_dst.range(0, slots * 4)?;
        io.stream
            .borrow_mut()
            .gguf_moe_group_ids(MetalGgufMoeGroupCall {
                ids,
                expert_bounds,
                ids_src,
                ids_dst,
                n_tokens: n,
                top_k: d.used,
                n_expert: d.experts,
            })?;
        Ok(MetalExpertPicks {
            expert_bounds,
            ids_src,
            ids_dst,
        })
    }

    fn moe_grouped_gate_up(
        io: &StepIo<'_, Metal>,
        names: [&str; 2],
        d: moe::Dims,
        picks: &MetalExpertPicks<'_>,
        x_f32: MetalRange<'_>,
        sc: &moe::Scratch<MetalBuffer>,
        n: usize,
    ) -> Result<(), EngError> {
        let slots = n * d.used;
        let stride = 2 * d.inner;
        let y = sc.gate_up.range(0, slots * stride * 4)?;
        for (name, y_col_off) in [(names[0], 0usize), (names[1], d.inner)] {
            let weight = io.native(name)?;
            let MetalWeightEncoding::Quant(quant) = weight.encoding() else {
                return Err(EngError::BadRequest(format!(
                    "{}: Metal grouped gate/up requires quantized expert weights for {name}",
                    io.family
                )));
            };
            let w_stack = io.weights.weight_range(weight)?;
            io.stream
                .borrow_mut()
                .gguf_matvec_expert_grouped(MetalGgufGroupedExpertCall {
                    quant,
                    w_stack,
                    expert_bounds: picks.expert_bounds,
                    ids_src: picks.ids_src,
                    ids_dst: picks.ids_dst,
                    x: x_f32,
                    x_per_slot: false,
                    y,
                    y_slot_stride: stride,
                    y_col_off,
                    k: d.hidden,
                    rows: d.inner,
                    n_expert: d.experts,
                    n_tokens: n,
                    top_k: d.used,
                })?;
        }
        Ok(())
    }

    fn moe_grouped_down(
        io: &StepIo<'_, Metal>,
        name: &str,
        d: moe::Dims,
        picks: &MetalExpertPicks<'_>,
        sc: &moe::Scratch<MetalBuffer>,
        n: usize,
    ) -> Result<(), EngError> {
        let slots = n * d.used;
        let weight = io.native(name)?;
        let MetalWeightEncoding::Quant(quant) = weight.encoding() else {
            return Err(EngError::BadRequest(format!(
                "{}: Metal grouped down requires quantized expert weights for {name}",
                io.family
            )));
        };
        let w_stack = io.weights.weight_range(weight)?;
        let x = sc.act.range(0, slots * d.inner * 4)?;
        let y = sc.down.range(0, slots * d.hidden * 4)?;
        io.stream
            .borrow_mut()
            .gguf_matvec_expert_grouped(MetalGgufGroupedExpertCall {
                quant,
                w_stack,
                expert_bounds: picks.expert_bounds,
                ids_src: picks.ids_src,
                ids_dst: picks.ids_dst,
                x,
                x_per_slot: true,
                y,
                y_slot_stride: d.hidden,
                y_col_off: 0,
                k: d.inner,
                rows: d.hidden,
                n_expert: d.experts,
                n_tokens: n,
                top_k: d.used,
            })
    }

    fn moe_combine(
        io: &StepIo<'_, Metal>,
        shape: CombineDims,
        res: MetalRange<'_>,
        down: MetalRange<'_>,
        weights: MetalRange<'_>,
        shared: Option<(MetalRange<'_>, MetalRange<'_>)>,
        out: MetalRange<'_>,
    ) -> Result<(), EngError> {
        io.stream.borrow_mut().moe_combine(MetalCombineCall {
            shape: MetalCombineShape {
                m: shape.m,
                n: shape.n,
                top_k: shape.top_k,
                ld_down: shape.ld_down,
            },
            res,
            down,
            weights,
            shared: shared.map(|(gate, row)| MetalSharedTerm { gate, row }),
            out: MetalCombineOut::To(out),
        })
    }

    #[cfg(feature = "native-ane")]
    fn ane_shared_begin(
        io: &StepIo<'_, Metal>,
        sc: &moe::Scratch<MetalBuffer>,
        shared_gate_name: &str,
        x_f32: MetalRange<'_>,
        n: usize,
    ) -> Result<Option<Self::AnePending>, EngError> {
        if io.exact {
            return Ok(None);
        }
        let Some(ane) = sc.ane_shared.as_ref() else {
            return Ok(None);
        };
        ane.begin(io.stream, shared_gate_name, x_f32, n)
    }

    #[cfg(feature = "native-ane")]
    fn ane_shared_finish(
        io: &StepIo<'_, Metal>,
        sc: &moe::Scratch<MetalBuffer>,
        pending: Self::AnePending,
        out_shared: MetalRange<'_>,
    ) -> Result<(), EngError> {
        let Some(ane) = sc.ane_shared.as_ref() else {
            return Err(EngError::Backend {
                operation: "metal ane shared finish",
                message: "ANE pending handle without MetalAneShared sidecar".to_owned(),
            });
        };
        ane.finish(io.stream, pending, out_shared)
    }

    fn relative_query_heads(shape: MetalRelativeAttentionShape) -> usize {
        shape.query_heads
    }

    fn relative_prep_row<'a>(
        _ctx: &MetalContext,
        stream: &MetalFrame,
        [
            q,
            relative,
            raw_k,
            raw_v,
            k,
            v,
            sinks,
            gates,
            query_scale,
            relative_scale,
            key_taps,
            value_taps,
            key_history,
            value_history,
            status,
        ]: [MetalRange<'a>; 15],
        shape: MetalRelativePrepShape,
        history: usize,
        math: MetalRelativePrepMath,
        pos: i32,
    ) -> Result<(), EngError> {
        stream.borrow_mut().relative_prep(MetalRelativePrepCall {
            q,
            relative,
            raw_k,
            raw_v,
            k,
            v,
            sinks,
            gates,
            query_scale,
            relative_scale,
            key_taps,
            value_taps,
            key_history,
            value_history,
            status,
            position: math.log.map(|_| pos),
            shape,
            history,
            math,
        })
    }

    fn relative_attention_row<'a>(
        _ctx: &MetalContext,
        stream: &MetalFrame,
        shape: MetalRelativeAttentionShape,
        kv_format: MetalRelativeKvFormat,
        _hadamard_sign_seed: Option<u64>,
        [
            out,
            k_cache,
            v_cache,
            status,
            q,
            k,
            v,
            relative,
            table,
            sinks,
            gates,
            pos,
        ]: [MetalRange<'a>; 12],
        _split: Option<(MetalRange<'a>, usize)>,
    ) -> Result<(), EngError> {
        stream
            .borrow_mut()
            .relative_attention(MetalRelativeAttentionCall {
                shape: MetalRelativeAttentionShape {
                    format: kv_format,
                    ..shape
                },
                out,
                k_cache,
                v_cache,
                status,
                q,
                k,
                v,
                relative,
                table,
                sinks,
                gates,
                pos,
            })
    }

    fn dense_matvec_row(
        _ctx: &MetalContext,
        stream: &MetalFrame,
        dtype: MetalDenseDtype,
        rows: usize,
        cols: usize,
        w: MetalRange<'_>,
        x: MetalRange<'_>,
        y: MetalRange<'_>,
    ) -> Result<(), EngError> {
        stream.borrow_mut().dense_gemv(MetalDenseGemvCall {
            shape: MetalDenseGemvShape::packed(1, rows, cols),
            dtype,
            w,
            x,
            y,
        })
    }

    fn gdn_conv_strided(
        _ctx: &MetalContext,
        stream: &MetalFrame,
        m: usize,
        channels: usize,
        ld: usize,
        proj: MetalRange<'_>,
        weights: MetalRange<'_>,
        state: MetalRange<'_>,
        out: MetalRange<'_>,
    ) -> Result<(), EngError> {
        stream.borrow_mut().gdn_conv(MetalGdnConvCall {
            shape: MetalGdnConvShape { m, channels, ld },
            proj,
            weights,
            state,
            out,
        })
    }

    fn gdn_delta_heads(
        io: &StepIo<'_, Metal>,
        shape: delta::HeadsShape,
        conv: MetalRange<'_>,
        proj: MetalRange<'_>,
        a: MetalRange<'_>,
        dt_bias: MetalRange<'_>,
        norm_w: MetalRange<'_>,
        state: MetalRange<'_>,
        out: MetalRange<'_>,
    ) -> Result<(), EngError> {
        let gate = match shape.form {
            delta::GdnHeadsForm::GgmlSilu => MetalGdnDeltaGate::Silu,
            delta::GdnHeadsForm::AddEpsSigmoid => MetalGdnDeltaGate::Sigmoid,
        };
        if shape.value_dim != METAL_GDN_HEAD_DIM {
            return Err(EngError::BadRequest(format!(
                "{}: Metal gdn_delta requires value_dim == {METAL_GDN_HEAD_DIM}, got {}",
                io.family, shape.value_dim
            )));
        }
        io.stream.borrow_mut().gdn_delta_with_gate(
            MetalGdnDeltaCall {
                shape: MetalGdnDeltaShape {
                    m: shape.m,
                    n_k_heads: shape.key_heads,
                    n_v_heads: shape.value_heads,
                    conv_ld: shape.conv_ld,
                    ld: shape.ld,
                    z_off: shape.z_off,
                    beta_off: shape.beta_off,
                    alpha_off: shape.alpha_off,
                    grouped_key_heads: false,
                },
                eps: METAL_GDN_EPS,
                conv,
                proj,
                weights: MetalGdnDeltaWeights { a, dt_bias, norm_w },
                state,
                out,
            },
            gate,
        )
    }

    fn rotary_attend(
        io: &StepIo<'_, Metal>,
        dims: attend::Dims,
        cache: attend::Cache<'_, Metal>,
        q8: Option<attend::Q8Attend<'_, Metal>>,
        ld: usize,
        n: usize,
        at: attend::At<'_, Metal>,
        has_gate: bool,
        proj: MetalRange<'_>,
        norms: Option<(MetalRange<'_>, MetalRange<'_>)>,
        inv_freq: Option<MetalRange<'_>>,
        sinks: Option<MetalRange<'_>>,
        query: MetalRange<'_>,
        part: &MetalBuffer,
        attended: MetalRange<'_>,
    ) -> Result<(), EngError> {
        let use_q8 = metal_rotary_use_q8(io.family, q8)?;
        let (q_norm, k_norm) = match norms {
            Some((q_norm, k_norm)) => (Some(q_norm), Some(k_norm)),
            None => (None, None),
        };
        let cache_rows = cache.rows;
        let (k_cache, v_cache) = (
            cache.k.range(0, cache.k.bytes())?,
            cache.v.range(0, cache.v.bytes())?,
        );
        let span = match cache.window {
            Some(w) if w > 0 => MetalAttnSpan {
                window: w,
                ring: cache.ring,
            },
            _ => MetalAttnSpan::FULL,
        };
        let slot = if cache.ring > 0 {
            MetalSlotMode::Ring(u32::try_from(cache.ring).map_err(|_| {
                EngError::BadRequest(format!(
                    "{}: ring {} exceeds u32::MAX",
                    io.family, cache.ring
                ))
            })?)
        } else {
            MetalSlotMode::Position
        };
        let prep_shape = MetalAttnPrepShape {
            m: n,
            n_head: dims.heads,
            n_kv_head: dims.kv_heads,
            head_dim: dims.head_dim,
            n_rot: dims.rot_dims,
            has_gate,
            slot,
            rows: cache_rows,
            ld,
        };
        let rope = MetalRopeParams {
            eps: dims.eps,
            rope_base: dims.freq_base,
        };
        let decode_shape = MetalAttnShape {
            m: n,
            n_head: dims.heads,
            n_kv_head: dims.kv_heads,
            head_dim: dims.head_dim,
            cache_rows,
            ld,
        };
        let mut frame = io.stream.borrow_mut();
        match at {
            attend::At::Row {
                pos,
                kv_len,
                status,
            } => encode_metal_attn_row(
                &mut frame,
                use_q8,
                dims,
                cache.slot,
                cache.window.is_none(),
                n,
                ld,
                has_gate,
                prep_shape,
                rope,
                decode_shape,
                span,
                proj,
                q_norm,
                k_norm,
                inv_freq,
                k_cache,
                v_cache,
                query,
                part,
                sinks,
                attended,
                pos,
                kv_len,
                status,
            ),
            attend::At::Chunk { p0, .. } => encode_metal_attn_chunk(
                &mut frame,
                use_q8,
                dims,
                cache.slot,
                cache.window.is_none(),
                n,
                p0,
                ld,
                has_gate,
                prep_shape,
                rope,
                decode_shape,
                span,
                proj,
                q_norm,
                k_norm,
                inv_freq,
                k_cache,
                v_cache,
                query,
                part,
                sinks,
                attended,
            ),
        }
    }

    fn gdn_delta_channels(
        io: &StepIo<'_, Metal>,
        layer: &delta::Delta<'_, Metal>,
        c: delta::Channels<'_, Metal>,
        input: Rows<'_, Metal>,
        x_f32: &MetalBuffer,
        r: delta::ChannelRows<'_, Metal>,
        conv: MetalRange<'_>,
        a: MetalRange<'_>,
        norm_w: MetalRange<'_>,
        record: MetalRange<'_>,
        _context: usize,
        read: MetalRange<'_>,
        n: usize,
        _p0: usize,
    ) -> Result<(), EngError> {
        let (vh, conv_dim) = (layer.value_heads, layer.conv_dim);
        let width = vh * layer.value_dim;
        let (decay, strengths) =
            metal_gdn_channels_prepare(io, layer, c, input, x_f32, r, conv, a, n)?;
        io.stream
            .borrow_mut()
            .gdn_delta_channels(MetalGdnDeltaChannelCall {
                shape: MetalGdnDeltaChannelShape {
                    m: n,
                    n_k_heads: layer.key_heads,
                    n_v_heads: vh,
                    conv_ld: conv_dim,
                    ld: width + vh,
                    z_off: 0,
                    beta_off: width,
                    grouped_key_heads: false,
                    l2: MetalGdnDeltaL2::Ggml,
                    gate: MetalGdnDeltaGate::Sigmoid,
                },
                eps: METAL_GDN_EPS,
                norm_eps: c.norm_eps,
                conv,
                proj: strengths,
                decay,
                norm_w,
                state: record,
                out: read,
            })
    }

    fn gdn_delta_channels_multi_state(
        io: &StepIo<'_, Metal>,
        layer: &delta::Delta<'_, Metal>,
        c: delta::Channels<'_, Metal>,
        input: Rows<'_, Metal>,
        x_f32: &MetalBuffer,
        r: delta::ChannelRows<'_, Metal>,
        conv: MetalRange<'_>,
        a: MetalRange<'_>,
        norm_w: MetalRange<'_>,
        states: &[delta::DeltaState<'_, Metal>],
        positions: &[usize],
        read: MetalRange<'_>,
    ) -> Result<(), EngError> {
        let n = states.len();
        if n == 0 || n != positions.len() {
            return Err(EngError::BadRequest(format!(
                "{}: Metal multi-state per-channel delta requires equal nonempty states and positions",
                io.family
            )));
        }
        let (vh, conv_dim) = (layer.value_heads, layer.conv_dim);
        let width = vh * layer.value_dim;
        let proj_ld = width + vh;
        let (decay, strengths) =
            metal_gdn_channels_prepare(io, layer, c, input, x_f32, r, conv, a, n)?;
        let mut frame = io.stream.borrow_mut();
        for (r_idx, state) in states.iter().enumerate() {
            frame.gdn_delta_channels(MetalGdnDeltaChannelCall {
                shape: MetalGdnDeltaChannelShape {
                    m: 1,
                    n_k_heads: layer.key_heads,
                    n_v_heads: vh,
                    conv_ld: conv_dim,
                    ld: proj_ld,
                    z_off: 0,
                    beta_off: width,
                    grouped_key_heads: false,
                    l2: MetalGdnDeltaL2::Ggml,
                    gate: MetalGdnDeltaGate::Sigmoid,
                },
                eps: METAL_GDN_EPS,
                norm_eps: c.norm_eps,
                conv: conv.slice(r_idx * conv_dim * 4, conv_dim * 4)?,
                proj: strengths.slice(r_idx * proj_ld * 4, proj_ld * 4)?,
                decay: decay.slice(r_idx * width * 4, width * 4)?,
                norm_w,
                state: state.record,
                out: read.slice(r_idx * width * 4, width * 4)?,
            })?;
        }
        Ok(())
    }

    fn hc_read(
        io: &StepIo<'_, Metal>,
        n: usize,
        hidden: usize,
        eps: f32,
        magnitude: f32,
        mix_dtype: HalfDtype,
        resid: MetalRange<'_>,
        mix: MetalRange<'_>,
        base: MetalRange<'_>,
        scale: MetalRange<'_>,
        input: MetalRange<'_>,
        post: MetalRange<'_>,
        comb: MetalRange<'_>,
    ) -> Result<(), EngError> {
        let fn_dtype = match mix_dtype {
            HalfDtype::F16 => MetalDenseDtype::F16,
            HalfDtype::Bf16 => MetalDenseDtype::Bf16,
        };
        io.stream.borrow_mut().hc_read_rows(MetalHcReadCall {
            rows: n,
            dim: hidden,
            eps,
            magnitude,
            fn_dtype,
            resid,
            fn_weights: mix,
            base,
            scale,
            branch: input,
            post,
            comb,
        })
    }

    fn hc_mean_row(
        io: &StepIo<'_, Metal>,
        row: usize,
        hidden: usize,
        resid: &MetalBuffer,
        out: &MetalBuffer,
    ) -> Result<(), EngError> {
        let row_bytes = 4usize
            .checked_mul(hidden)
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| {
                EngError::BadRequest(format!("{}: hc_mean_row size overflows", io.family))
            })?;
        let offset = row.checked_mul(row_bytes).ok_or_else(|| {
            EngError::BadRequest(format!("{}: hc_mean_row offset overflows", io.family))
        })?;
        io.stream.borrow_mut().hc_mean_rows(MetalHcMeanRowsCall {
            rows: 1,
            streams: 4,
            dim: hidden,
            resid: resid.range(offset, row_bytes)?,
            out: out.range(0, hidden * 4)?,
        })
    }

    fn hyper_mix_apply(
        io: &StepIo<'_, Metal>,
        n: usize,
        branches: usize,
        hidden: usize,
        x: MetalRange<'_>,
        out: MetalRange<'_>,
        mix: MetalRange<'_>,
        gate: MetalRange<'_>,
        block: MetalRange<'_>,
    ) -> Result<(), EngError> {
        io.stream
            .borrow_mut()
            .hyper_mix_apply(MetalHyperMixApplyCall {
                shape: MetalHyperShape {
                    m: n,
                    branches,
                    hidden,
                    rank: 1,
                },
                x,
                out,
                mix,
                gate,
                block,
            })
    }

    fn gated_mul_rows(
        io: &StepIo<'_, Metal>,
        n: usize,
        width: usize,
        x: &MetalBuffer,
        gate: &MetalBuffer,
        out: Rows<'_, Metal>,
    ) -> Result<(), EngError> {
        let out_f32 = out.f32.ok_or_else(|| {
            EngError::BadRequest(format!(
                "{}: Metal gated_mul requires f32 output rows",
                io.family
            ))
        })?;
        let count = n.checked_mul(width).ok_or_else(|| {
            EngError::BadRequest(format!("{}: Metal gated_mul count overflows", io.family))
        })?;
        let bytes = count.checked_mul(4).ok_or_else(|| {
            EngError::BadRequest(format!("{}: Metal gated_mul bytes overflow", io.family))
        })?;
        io.stream.borrow_mut().gated_mul(MetalGatedMulCall {
            count,
            x: x.range(0, bytes)?,
            g: gate.range(0, bytes)?,
            out: out_f32.range(0, bytes)?,
        })
    }

    fn mla_kv_prep(
        io: &StepIo<'_, Metal>,
        n: usize,
        rank: usize,
        rope: usize,
        pos0: usize,
        cells: usize,
        eps: f32,
        kv: MetalRange<'_>,
        norm_w: MetalRange<'_>,
        cache: MetalRange<'_>,
        step_pos: Option<MetalRange<'_>>,
    ) -> Result<(), EngError> {
        if step_pos.is_some() {
            return Err(EngError::BadRequest(format!(
                "{}: Metal mla_kv_prep does not accept device step_pos",
                io.family
            )));
        }
        io.stream.borrow_mut().mla_kv_prep(MetalMlaKvPrepCall {
            n,
            rank,
            rope,
            pos0,
            cells,
            eps,
            kv,
            w: norm_w,
            cache,
        })
    }

    fn mla_attend(
        io: &StepIo<'_, Metal>,
        d: attend::latent::Dims,
        rows: &attend::latent::LatentRows<'_, Metal>,
        n: usize,
        p0: usize,
    ) -> Result<(), EngError> {
        metal_mla_attend(io, d, rows, n, p0)
    }

    fn mla_attend_multi_cache(
        io: &StepIo<'_, Metal>,
        d: attend::latent::Dims,
        rows: &attend::latent::LatentRows<'_, Metal>,
        caches: &[attend::latent::LatentCache<'_, Metal>],
        positions: &[usize],
    ) -> Result<(), EngError> {
        metal_mla_attend_multi_cache(io, d, rows, caches, positions)
    }

    #[allow(clippy::too_many_arguments)]
    fn sparse_attend(
        io: &StepIo<'_, Metal>,
        dims: attend::Dims,
        indexer: attend::IndexerDims,
        read: attend::IndexerRead<'_, Metal>,
        cache: attend::Cache<'_, Metal>,
        ld: usize,
        n: usize,
        at: attend::At<'_, Metal>,
        proj: MetalRange<'_>,
        norms: Option<(MetalRange<'_>, MetalRange<'_>)>,
        inv_freq: MetalRange<'_>,
        query: MetalRange<'_>,
        part: &MetalBuffer,
        attended: MetalRange<'_>,
    ) -> Result<(), EngError> {
        use crate::kernels::metal::resident::qsa_attn::{
            MAX_SPLITS as QSA_ATTN_MAX_SPLITS, QSA_ATTN_PART_STRIDE, QsaAttnCall, QsaAttnShape,
        };
        use crate::kernels::metal::resident::qsa_index::{
            QsaIndexCall, QsaIndexDims, QsaIndexKeyFormat, QsaIndexRope, QsaIndexRows, QsaScoreCall,
        };
        use crate::kernels::metal::resident::qsa_select::{QsaSelectCall, QsaSelectShape};

        // Preflight every host check before encoding `attn_prep*` so a refusal leaves the frame clean.
        let cache_rows = cache.rows;
        let (hq, hkv, hd) = (dims.heads, dims.kv_heads, dims.head_dim);
        let p0_i32 = match at {
            attend::At::Row { .. } => 0i32,
            attend::At::Chunk { p0, .. } => i32::try_from(p0).map_err(|_| {
                EngError::BadRequest(format!("{}: position {p0} exceeds i32::MAX", io.family))
            })?,
        };
        let spec = read.cache.spec;
        let (ratio, cap_blocks) = (spec.ratio as usize, spec.cap_blocks(cache_rows));
        let idx_dims = QsaIndexDims {
            heads: indexer.heads as usize,
            dim: indexer.head_dim as usize,
            ratio,
            cap_blocks,
        };
        let idx_cols = idx_dims.heads * idx_dims.dim + idx_dims.dim;
        if ld < idx_cols {
            return Err(EngError::BadRequest(format!(
                "{}: the attention row of {ld} values cannot hold the indexer's {idx_cols}",
                io.family
            )));
        }
        let format = match spec.format {
            super::layout::QsaIndexFormat::F32 => QsaIndexKeyFormat::F32,
            super::layout::QsaIndexFormat::Int8G32 => QsaIndexKeyFormat::Int8G32,
        };
        let keys = read
            .cache
            .keys
            .range(0, spec.index_key_bytes(cache_rows)?)?;
        let ring = read
            .cache
            .rings
            .range(read.cache.ring_off, spec.raw_ring_bytes()?)?;
        let max_splits = {
            let per_split = n
                .saturating_mul(hq)
                .saturating_mul(QSA_ATTN_PART_STRIDE)
                .saturating_mul(4);
            let fits = part.bytes().checked_div(per_split).unwrap_or(1);
            fits.clamp(1, dims.row_splits.min(QSA_ATTN_MAX_SPLITS))
        };
        let part_bytes = n
            .checked_mul(hq)
            .and_then(|v| v.checked_mul(max_splits))
            .and_then(|v| v.checked_mul(QSA_ATTN_PART_STRIDE))
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| {
                EngError::BadRequest(format!("{}: QSA part bytes overflow", io.family))
            })?;
        let part_range = part.range(0, part_bytes)?;
        let (k_cache, v_cache) = (
            cache.k.range(0, cache.k.bytes())?,
            cache.v.range(0, cache.v.bytes())?,
        );
        let prep_shape = MetalAttnPrepShape {
            m: n,
            n_head: hq,
            n_kv_head: hkv,
            head_dim: hd,
            n_rot: dims.rot_dims,
            has_gate: true,
            slot: MetalSlotMode::Position,
            rows: cache_rows,
            ld,
        };
        let rope = MetalRopeParams {
            eps: dims.eps,
            rope_base: dims.freq_base,
        };
        let (q_norm, k_norm) = match norms {
            Some((q, k)) => (Some(q), Some(k)),
            None => (None, None),
        };
        let mut frame = io.stream.borrow_mut();
        let (pos0, pos, status) = match at {
            attend::At::Row { pos, status, .. } => {
                frame.attn_prep(MetalAttnPrepCall {
                    shape: prep_shape,
                    rope,
                    proj,
                    q_norm,
                    k_norm,
                    inv_freq: Some(inv_freq),
                    k_cache,
                    v_cache,
                    q: query,
                    pos,
                    status,
                })?;
                (0i32, Some(pos), Some(status))
            }
            attend::At::Chunk { p0, .. } => {
                frame.attn_prep_chunk(MetalAttnPrepChunkCall {
                    shape: prep_shape,
                    rope,
                    p0,
                    proj,
                    q_norm,
                    k_norm,
                    inv_freq: Some(inv_freq),
                    k_cache,
                    v_cache,
                    q: query,
                })?;
                (p0_i32, None, None)
            }
        };
        frame.qsa_index(QsaIndexCall {
            dims: idx_dims,
            rows: QsaIndexRows {
                m: n,
                ld,
                col_off: ld - idx_cols,
            },
            rope: QsaIndexRope {
                rotary_dim: indexer.rotary_dim as usize,
                theta: indexer.theta,
                eps: indexer.eps,
            },
            pos0,
            format,
            proj,
            q_norm: read.q_norm,
            k_norm: read.k_norm,
            queries: read.queries,
            ring,
            keys,
            pos,
            status,
            inv_freq: Some(inv_freq),
        })?;
        frame.qsa_score(QsaScoreCall {
            dims: idx_dims,
            m: n,
            pos0,
            format,
            queries: read.queries,
            keys,
            scores: read.scores,
            pos,
            status,
        })?;
        frame.qsa_select(QsaSelectCall {
            shape: QsaSelectShape {
                m: n,
                ratio,
                cap_blocks,
                budget_blocks: read.budget_blocks,
            },
            pos0,
            scores: read.scores,
            blocks: read.chosen,
            pos,
            status,
        })?;
        frame.qsa_attn(QsaAttnCall {
            shape: QsaAttnShape {
                m: n,
                n_head: hq,
                n_kv_head: hkv,
                rows: cache_rows,
                ratio,
                budget_blocks: read.budget_blocks,
                max_splits,
            },
            ld,
            scale: dims.scale,
            pos0,
            kv_f32: false,
            q: query,
            proj,
            k_cache,
            v_cache,
            chosen: read.chosen,
            pos,
            part: part_range,
            out: attended,
            status,
        })
    }

    fn hyper_read(io: &StepIo<'_, Metal>, call: HyperSiteRead<'_, Metal>) -> Result<(), EngError> {
        use crate::kernels::metal::resident::hyper::{
            HyperDtype as MetalHyperDtype, HyperReadCall, HyperScratch, HyperShape, HyperWeights,
        };
        let dtype = match call.dtype {
            HyperDtype::F16 => MetalHyperDtype::F16,
            HyperDtype::Bf16 => MetalHyperDtype::Bf16,
            HyperDtype::Q80AndF16 => MetalHyperDtype::Q80AndF16,
        };
        io.stream.borrow_mut().hyper_read(HyperReadCall {
            shape: HyperShape {
                m: call.shape.m,
                branches: call.shape.branches,
                hidden: call.shape.hidden,
                rank: call.shape.rank,
            },
            eps: call.eps,
            x: call.x,
            weights: HyperWeights {
                dtype,
                norm: call.norm,
                down: call.down,
                up: call.up,
                inject: call.inject,
            },
            scratch: HyperScratch {
                normed: call.normed,
                low: call.low,
                mix: call.mix,
            },
            mixed: call.mixed,
            gate: call.gate,
        })
    }

    fn hyper_apply(
        io: &StepIo<'_, Metal>,
        shape: HyperSiteShape,
        x: MetalRange<'_>,
        gate: MetalRange<'_>,
        block: MetalRange<'_>,
    ) -> Result<(), EngError> {
        use crate::kernels::metal::resident::hyper::{HyperApplyCall, HyperShape};
        io.stream.borrow_mut().hyper_apply(HyperApplyCall {
            shape: HyperShape {
                m: shape.m,
                branches: shape.branches,
                hidden: shape.hidden,
                rank: shape.rank,
            },
            x,
            gate,
            block,
        })
    }
}

#[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
#[allow(clippy::too_many_arguments)]
fn metal_gdn_channels_prepare<'a>(
    io: &StepIo<'_, Metal>,
    layer: &delta::Delta<'_, Metal>,
    c: delta::Channels<'_, Metal>,
    input: Rows<'_, Metal>,
    x_f32: &MetalBuffer,
    r: delta::ChannelRows<'a, Metal>,
    conv: MetalRange<'_>,
    a: MetalRange<'_>,
    n: usize,
) -> Result<(MetalRange<'a>, MetalRange<'a>), EngError> {
    let (vh, vd, conv_dim) = (layer.value_heads, layer.value_dim, layer.conv_dim);
    if vd != METAL_GDN_HEAD_DIM {
        return Err(EngError::BadRequest(format!(
            "{}: Metal gdn_delta_channels requires value_dim == {METAL_GDN_HEAD_DIM}, got {vd}",
            io.family
        )));
    }
    let (width, in_dim) = (vh * vd, c.q.k());
    if conv_dim != 3 * width {
        return Err(EngError::BadRequest(format!(
            "{}: Metal gdn_delta_channels requires conv_dim == 3 * width ({}), got {conv_dim}",
            io.family,
            3 * width
        )));
    }
    io.project(c.gate, input, r.gate_in, n)?;
    let half_proj = |(w, dtype): (MetalRange<'_>, HalfDtype),
                     x: &MetalBuffer,
                     y: &MetalBuffer,
                     rows: usize,
                     cols: usize|
     -> Result<(), EngError> {
        let metal_dtype = match dtype {
            HalfDtype::F16 => MetalDenseDtype::F16,
            HalfDtype::Bf16 => MetalDenseDtype::Bf16,
        };
        io.stream.borrow_mut().dense_gemv(MetalDenseGemvCall {
            shape: MetalDenseGemvShape::packed(n, rows, cols),
            dtype: metal_dtype,
            w,
            x: x.range(0, n * cols * 4)?,
            y: y.range(0, n * rows * 4)?,
        })
    };
    half_proj(c.decay_a, x_f32, r.low, c.rank, in_dim)?;
    half_proj(c.decay_b, r.low, r.decay_in, width, c.rank)?;
    half_proj(c.beta, x_f32, r.beta, vh, in_dim)?;
    half_proj(c.delta, x_f32, r.delta, vh, in_dim)?;
    let decay = r.decay.range(0, n * width * 4)?;
    let strengths = r.strengths.range(0, n * (width + vh) * 4)?;
    io.stream.borrow_mut().rda_pack_rows(MetalRdaPackCall {
        rows: n,
        heads: vh,
        head_dim: vd,
        lower_bound: c.lower_bound,
        g1: r.decay_in.range(0, n * width * 4)?,
        dt_bias: layer.dt_bias.slice(0, width * 4)?,
        a,
        beta: r.beta.range(0, n * vh * 4)?,
        delta: r.delta.range(0, n * vh * 4)?,
        g2: r.gate_in.range(0, n * width * 4)?,
        qkv: conv,
        decay,
        proj: strengths,
    })?;
    Ok((decay, strengths))
}

#[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
fn validate_metal_mla_dims(family: &str, d: attend::latent::Dims) -> Result<(), EngError> {
    if d.heads == 0
        || d.heads > 256
        || !d.heads.is_multiple_of(METAL_MLA_GROUP)
        || d.rank != 512
        || d.rot_dims != 64
        || !(1..=512).contains(&d.key_dim)
        || !(1..=1024).contains(&d.head_dim)
    {
        return Err(EngError::BadRequest(format!(
            "{family}: Metal mla_attend requires non-zero heads<=256 multiple of {METAL_MLA_GROUP}, rank=512, rope=64, key_dim in 1..=512, head_dim in 1..=1024"
        )));
    }
    Ok(())
}

#[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
fn metal_mla_attend(
    io: &StepIo<'_, Metal>,
    d: attend::latent::Dims,
    rows: &attend::latent::LatentRows<'_, Metal>,
    n: usize,
    p0: usize,
) -> Result<(), EngError> {
    if rows.step_pos.is_some() {
        return Err(EngError::BadRequest(format!(
            "{}: Metal mla_attend does not accept device step_pos",
            io.family
        )));
    }
    validate_metal_mla_dims(io.family, d)?;
    let max_rows = attend::latent::absorbed_row_cap(
        d,
        rows.absorbed.bytes(),
        rows.mixed.bytes(),
        rows.part.bytes(),
    );
    if max_rows == 0 {
        return Err(EngError::BadRequest(format!(
            "{}: absorbed latent scratch cannot hold one row",
            io.family
        )));
    }
    let (row, query_row, width) = (
        d.rank + d.rot_dims,
        d.key_dim + d.rot_dims,
        d.heads * d.head_dim,
    );
    let q_row_bytes = d.heads * query_row * 4;
    let out_row_bytes = width * 4;
    let mut done = 0;
    while done < n {
        let piece = (n - done).min(max_rows);
        let keys = p0 + done + piece;
        let single_part = metal_mla_part_bytes(piece, d.heads, 1)?;
        let cap = (rows.part.bytes() / single_part).clamp(1, 128);
        let splits = if piece == 1 {
            keys.div_ceil(METAL_MLA_TILE).clamp(1, cap)
        } else {
            keys.div_ceil(1024).clamp(1, 32).min(cap).max(1)
        };
        let keys_per_split = keys.div_ceil(splits).div_ceil(METAL_MLA_TILE) * METAL_MLA_TILE;
        let absorbed_range = rows.absorbed.range(0, piece * d.heads * row * 4)?;
        let mixed_range = rows.mixed.range(0, piece * d.heads * d.rank * 4)?;
        let part_range = rows
            .part
            .range(0, metal_mla_part_bytes(piece, d.heads, splits)?)?;
        let mut frame = io.stream.borrow_mut();
        frame.mla_q_absorb(MetalMlaQAbsorbCall {
            n: piece,
            heads: d.heads,
            nope: d.key_dim,
            rope: d.rot_dims,
            rank: d.rank,
            qb: rows.query.range(done * q_row_bytes, piece * q_row_bytes)?,
            wk_b: rows.key_factor,
            qeff: absorbed_range,
        })?;
        frame.mla_attn(MetalMlaAttnCall {
            n: piece,
            heads: d.heads,
            rank: d.rank,
            rope: d.rot_dims,
            pos0: p0 + done,
            splits,
            keys_per_split,
            scale: d.scale,
            qeff: absorbed_range,
            cache: rows.cache.slice(0, keys * row * 2)?,
            part: part_range,
        })?;
        frame.mla_reduce(MetalMlaReduceCall {
            n: piece,
            heads: d.heads,
            rank: d.rank,
            splits,
            part: part_range,
            mix: mixed_range,
        })?;
        frame.mla_project(MetalMlaProjectCall {
            n: piece,
            heads: d.heads,
            rank: d.rank,
            v: d.head_dim,
            mix: mixed_range,
            wv_b: rows.value_factor,
            out: rows
                .attended
                .range(done * out_row_bytes, piece * out_row_bytes)?,
        })?;
        done += piece;
    }
    Ok(())
}

#[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
fn metal_mla_attend_multi_cache(
    io: &StepIo<'_, Metal>,
    d: attend::latent::Dims,
    rows: &attend::latent::LatentRows<'_, Metal>,
    caches: &[attend::latent::LatentCache<'_, Metal>],
    positions: &[usize],
) -> Result<(), EngError> {
    let n = caches.len();
    if n == 0 || n != positions.len() {
        return Err(EngError::BadRequest(format!(
            "{}: Metal multi-cache mla_attend requires equal nonempty caches and positions",
            io.family
        )));
    }
    if rows.step_pos.is_some() {
        return Err(EngError::BadRequest(format!(
            "{}: Metal multi-cache mla_attend does not accept device step_pos",
            io.family
        )));
    }
    validate_metal_mla_dims(io.family, d)?;
    if attend::latent::absorbed_row_cap(
        d,
        rows.absorbed.bytes(),
        rows.mixed.bytes(),
        rows.part.bytes(),
    ) == 0
    {
        return Err(EngError::BadRequest(format!(
            "{}: absorbed latent scratch cannot hold one row",
            io.family
        )));
    }
    let (row, query_row, width) = (
        d.rank + d.rot_dims,
        d.key_dim + d.rot_dims,
        d.heads * d.head_dim,
    );
    let q_row_bytes = d.heads * query_row * 4;
    let out_row_bytes = width * 4;
    let single_part = metal_mla_part_bytes(1, d.heads, 1)?;
    let cap = (rows.part.bytes() / single_part).clamp(1, 128);
    let absorbed_1 = rows.absorbed.range(0, d.heads * row * 4)?;
    let mixed_1 = rows.mixed.range(0, d.heads * d.rank * 4)?;
    for (r_idx, (c, &pos)) in caches.iter().zip(positions).enumerate() {
        if pos >= c.cells {
            return Err(EngError::ContextLimit(format!(
                "{}: latent window slot {r_idx} position {pos} exceeds cells {}",
                io.family, c.cells
            )));
        }
    }
    let mut frame = io.stream.borrow_mut();
    for (r_idx, (c, &pos)) in caches.iter().zip(positions).enumerate() {
        let keys = pos + 1;
        let splits = keys.div_ceil(METAL_MLA_TILE).clamp(1, cap);
        let keys_per_split = keys.div_ceil(splits).div_ceil(METAL_MLA_TILE) * METAL_MLA_TILE;
        let part_range = rows
            .part
            .range(0, metal_mla_part_bytes(1, d.heads, splits)?)?;
        frame.mla_q_absorb(MetalMlaQAbsorbCall {
            n: 1,
            heads: d.heads,
            nope: d.key_dim,
            rope: d.rot_dims,
            rank: d.rank,
            qb: rows.query.range(r_idx * q_row_bytes, q_row_bytes)?,
            wk_b: rows.key_factor,
            qeff: absorbed_1,
        })?;
        frame.mla_attn(MetalMlaAttnCall {
            n: 1,
            heads: d.heads,
            rank: d.rank,
            rope: d.rot_dims,
            pos0: pos,
            splits,
            keys_per_split,
            scale: d.scale,
            qeff: absorbed_1,
            cache: c.cache.slice(0, keys * row * 2)?,
            part: part_range,
        })?;
        frame.mla_reduce(MetalMlaReduceCall {
            n: 1,
            heads: d.heads,
            rank: d.rank,
            splits,
            part: part_range,
            mix: mixed_1,
        })?;
        frame.mla_project(MetalMlaProjectCall {
            n: 1,
            heads: d.heads,
            rank: d.rank,
            v: d.head_dim,
            mix: mixed_1,
            wv_b: rows.value_factor,
            out: rows.attended.range(r_idx * out_row_bytes, out_row_bytes)?,
        })?;
    }
    Ok(())
}

#[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
fn metal_rotary_use_q8(
    family: &str,
    q8: Option<attend::Q8Attend<'_, Metal>>,
) -> Result<bool, EngError> {
    let Some(cfg) = q8 else {
        return Ok(false);
    };
    let is_int8_g32 = cfg.k_format == super::layout::KV_INT8_G32
        && cfg.v_format == super::layout::KV_INT8_G32
        && cfg.kv_transform == crate::family::kv_format::KvTransformMeta::NONE;
    if !is_int8_g32 {
        return Err(EngError::BadRequest(format!(
            "{family}: Metal rotary attention only supports F16 or Int8G32 without transform (got k={:?}, v={:?})",
            cfg.k_format, cfg.v_format
        )));
    }
    Ok(true)
}

#[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
#[allow(clippy::too_many_arguments)]
fn encode_metal_attn_row(
    frame: &mut crate::kernels::metal::Frame,
    use_q8: bool,
    dims: attend::Dims,
    slot: usize,
    is_full: bool,
    n: usize,
    ld: usize,
    has_gate: bool,
    prep_shape: MetalAttnPrepShape,
    rope: MetalRopeParams,
    decode_shape: MetalAttnShape,
    span: MetalAttnSpan,
    proj: MetalRange<'_>,
    q_norm: Option<MetalRange<'_>>,
    k_norm: Option<MetalRange<'_>>,
    inv_freq: Option<MetalRange<'_>>,
    k_cache: MetalRange<'_>,
    v_cache: MetalRange<'_>,
    query: MetalRange<'_>,
    part: &MetalBuffer,
    sinks: Option<MetalRange<'_>>,
    attended: MetalRange<'_>,
    pos: MetalRange<'_>,
    kv_len: MetalRange<'_>,
    status: MetalRange<'_>,
) -> Result<(), EngError> {
    let prep_call = MetalAttnPrepCall {
        shape: prep_shape,
        rope,
        proj,
        q_norm,
        k_norm,
        inv_freq,
        k_cache,
        v_cache,
        q: query,
        pos,
        status,
    };
    if use_q8 {
        frame.attn_prep_q8(prep_call)?;
    } else {
        frame.attn_prep(prep_call)?;
    }
    if !use_q8
        && n == 1
        && is_full
        && super::derived_attention::metal_runtime::encode_active_decode_if_ready(
            frame,
            slot,
            dims.kv_heads,
            dims.heads / dims.kv_heads,
            dims.head_dim,
            decode_shape.cache_rows,
            dims.scale,
            ld,
            query,
            k_cache,
            v_cache,
            kv_len,
            sinks,
            has_gate.then_some(proj),
            attended,
            status,
        )?
    {
        return Ok(());
    }
    let call = MetalAttnDecodeCall {
        shape: decode_shape,
        span,
        scale: dims.scale,
        q: query,
        proj: has_gate.then_some(proj),
        k_cache,
        v_cache,
        kv_len,
        sinks,
        out: attended,
    };
    let n_splits = (dims.row_splits / n).max(1);
    if n_splits > 1 {
        let part_bytes = metal_attn_decode_part_bytes(n, dims.heads, dims.head_dim, n_splits)?;
        let split_call = MetalAttnDecodeSplitCall {
            call,
            part: part.range(0, part_bytes)?,
            n_splits,
        };
        if use_q8 {
            frame.attn_decode_split_q8(split_call)
        } else {
            frame.attn_decode_split(split_call)
        }
    } else if use_q8 {
        frame.attn_decode_q8(call)
    } else {
        frame.attn_decode(call)
    }
}

#[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
#[allow(clippy::too_many_arguments)]
fn encode_metal_attn_chunk(
    frame: &mut crate::kernels::metal::Frame,
    use_q8: bool,
    dims: attend::Dims,
    slot: usize,
    is_full: bool,
    n: usize,
    p0: usize,
    ld: usize,
    has_gate: bool,
    prep_shape: MetalAttnPrepShape,
    rope: MetalRopeParams,
    decode_shape: MetalAttnShape,
    span: MetalAttnSpan,
    proj: MetalRange<'_>,
    q_norm: Option<MetalRange<'_>>,
    k_norm: Option<MetalRange<'_>>,
    inv_freq: Option<MetalRange<'_>>,
    k_cache: MetalRange<'_>,
    v_cache: MetalRange<'_>,
    query: MetalRange<'_>,
    part: &MetalBuffer,
    sinks: Option<MetalRange<'_>>,
    attended: MetalRange<'_>,
) -> Result<(), EngError> {
    let prep_call = MetalAttnPrepChunkCall {
        shape: prep_shape,
        rope,
        p0,
        proj,
        q_norm,
        k_norm,
        inv_freq,
        k_cache,
        v_cache,
        q: query,
    };
    if use_q8 {
        frame.attn_prep_chunk_q8(prep_call)?;
    } else {
        frame.attn_prep_chunk(prep_call)?;
    }
    if !use_q8 && is_full {
        super::derived_attention::metal_runtime::encode_capture_q_if_active(
            frame,
            slot,
            dims.kv_heads,
            dims.heads / dims.kv_heads,
            dims.head_dim,
            n,
            &query,
        )?;
        if super::derived_attention::metal_runtime::encode_active_prefill_if_ready(
            frame,
            slot,
            dims.kv_heads,
            dims.heads / dims.kv_heads,
            dims.head_dim,
            decode_shape.cache_rows,
            p0,
            n,
            dims.scale,
            ld,
            query,
            k_cache,
            v_cache,
            sinks,
            has_gate.then_some(proj),
            attended,
        )? {
            return Ok(());
        }
    }
    let call = MetalAttnDecodeChunkCall {
        shape: decode_shape,
        span,
        scale: dims.scale,
        kv_len: p0 + 1,
        q: query,
        proj: has_gate.then_some(proj),
        k_cache,
        v_cache,
        sinks,
        out: attended,
    };
    let n_splits = if n == 1 || p0 + n >= 256 {
        (dims.row_splits / n).max(1)
    } else {
        1
    };
    if n_splits > 1 {
        let part_bytes = metal_attn_decode_part_bytes(n, dims.heads, dims.head_dim, n_splits)?;
        let split_call = MetalAttnDecodeChunkSplitCall {
            call,
            part: part.range(0, part_bytes)?,
            n_splits,
        };
        if use_q8 {
            frame.attn_decode_chunk_split_q8(split_call)
        } else {
            frame.attn_decode_chunk_split(split_call)
        }
    } else if use_q8 {
        frame.attn_decode_chunk_q8(call)
    } else {
        frame.attn_decode_chunk(call)
    }
}

#[cfg(all(test, feature = "native-cuda"))]
pub(crate) mod projection_capture;

/// A test's switch: the weights of one shape and type take the decoding routes while every other
/// weight stays on its own. An anatomy test can thus find which products carry an error.
#[cfg(all(test, feature = "native-cuda"))]
pub(crate) mod exact_class {
    use super::{NativeWeight, QuantType};
    use std::sync::Mutex;

    static CLASS: Mutex<Option<(usize, usize, QuantType)>> = Mutex::new(None);

    /// Sets the class as `(rows, k, type)`, or clears it.
    pub(crate) fn set(class: Option<(usize, usize, QuantType)>) {
        *CLASS.lock().unwrap() = class;
    }

    pub(super) fn holds(weight: &NativeWeight) -> bool {
        *CLASS.lock().unwrap() == Some((weight.n_rows(), weight.k(), weight.quant()))
    }
}

/// Whether `Cuda::swiglu_join` can fuse `swiglu_rows` + `quantize_q8_1` into a single
/// `swiglu_q8` launch without writing intermediate f32 rows.
#[cfg(feature = "native-cuda")]
fn can_fuse_swiglu_q8(
    q8_rows: bool,
    exact: bool,
    n: usize,
    width: usize,
    up_col_off: usize,
    ld: usize,
    gu_bytes: usize,
) -> bool {
    if !q8_rows || exact {
        return false;
    }
    if !(1..=SWIGLU_Q8_MAX_SLOTS).contains(&n)
        || !(SWIGLU_Q8_UNIT..=SWIGLU_Q8_MAX_FF).contains(&width)
        || !width.is_multiple_of(SWIGLU_Q8_UNIT)
        || up_col_off != width
        || ld < 2 * width
    {
        return false;
    }
    let Some(need) = swiglu_q8_needs(width, ld, n) else {
        return false;
    };
    gu_bytes >= need.gu
}

#[cfg(all(test, feature = "native-cuda"))]
mod swiglu_fusion_tests {
    use super::*;

    #[test]
    fn can_fuse_swiglu_q8_gates_layout_and_exact_mode() {
        // Shared expert (n=1, width=512) and routed experts (n=8, width=512) fuse cleanly.
        assert!(can_fuse_swiglu_q8(true, false, 1, 512, 512, 1024, 1024 * 4));
        assert!(can_fuse_swiglu_q8(
            true,
            false,
            8,
            512,
            512,
            1024,
            8 * 1024 * 4
        ));
        // Wide dense FFN (n=1, width=12288) and padded non-512 width (n=8, width=896) fuse.
        assert!(can_fuse_swiglu_q8(
            true,
            false,
            1,
            12_288,
            12_288,
            24_576,
            24_576 * 4
        ));
        assert!(can_fuse_swiglu_q8(
            true,
            false,
            8,
            896,
            896,
            2048,
            (7 * 2048 + 2 * 896) * 4
        ));
        // Exact mode, f32-only (q8_rows=false), prefill chunks > 8, mismatched up_col_off,
        // non-multiple-of-32 width, and undersized gu buffers fall back to unfused swiglu_rows.
        assert!(!can_fuse_swiglu_q8(
            false,
            false,
            1,
            512,
            512,
            1024,
            1024 * 4
        ));
        assert!(!can_fuse_swiglu_q8(true, true, 1, 512, 512, 1024, 1024 * 4));
        assert!(!can_fuse_swiglu_q8(
            true,
            false,
            9,
            512,
            512,
            1024,
            9 * 1024 * 4
        ));
        assert!(!can_fuse_swiglu_q8(
            true,
            false,
            1,
            512,
            520,
            1040,
            1040 * 4
        ));
        assert!(!can_fuse_swiglu_q8(
            true,
            false,
            1,
            500,
            500,
            1000,
            1000 * 4
        ));
        assert!(!can_fuse_swiglu_q8(true, false, 1, 512, 512, 1024, 512 * 4));
    }

    #[test]
    fn swiglu_q8_matches_unfused_swiglu_rows_plus_quantize_bit_exact() {
        const TEST: &str =
            "family::step::rows::swiglu_q8_matches_unfused_swiglu_rows_plus_quantize_bit_exact";
        if !crate::kernels::cuda::device_present(TEST) {
            return;
        }
        let ctx = CudaContext::new().expect("CUDA context");
        let stream = ctx.stream().expect("stream");
        let mut state: u64 = 0x5187_f05e_1234_5678;
        let mut next_f32 = |scale: f32| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            let u = ((state >> 40) as f32) / ((1u32 << 24) as f32);
            (u * 2.0 - 1.0) * scale
        };

        for (n, width, ld, label) in [
            (1usize, 512usize, 1024usize, "shared n=1 width=512"),
            (8, 512, 1024, "routed n=8 width=512"),
            (8, 896, 2048, "padded n=8 width=896"),
            (1, 12_288, 24_576, "dense n=1 width=12288"),
        ] {
            let need = swiglu_q8_needs(width, ld, n).expect("needs");
            let gu_floats = need.gu / 4;
            let mut gu_host = vec![0.0f32; gu_floats];
            for slot in 0..n {
                let base = slot * ld;
                for i in 0..width {
                    gu_host[base + i] = next_f32(3.5);
                    gu_host[base + width + i] = next_f32(1.5);
                }
            }
            let gu_bytes: Vec<u8> = gu_host.iter().flat_map(|v| v.to_le_bytes()).collect();
            let gu_dev = ctx.upload(&gu_bytes).expect("upload gu");
            let act_f32 = ctx.upload(&vec![0xA5u8; n * width * 4]).expect("act");
            let q8_unfused = ctx.upload(&vec![0xA5u8; need.q8]).expect("q8_unfused");
            let q8_fused = ctx.upload(&vec![0xA5u8; need.q8]).expect("q8_fused");

            // Reference: swiglu_rows + quantize_q8_1 (previous Cuda::swiglu_join path).
            ctx.swiglu_rows(
                &stream,
                SwigluRowsCall {
                    shape: SwigluRowsShape {
                        rows: n,
                        n_ff: width,
                        up_off: width,
                        ld_in: ld,
                        ld_out: width,
                    },
                    gu: gu_dev.range(0, need.gu).expect("gu"),
                    act: act_f32.range(0, n * width * 4).expect("act"),
                },
            )
            .expect("swiglu_rows");
            ctx.quantize_q8_1(
                &stream,
                QuantizeCall {
                    x: act_f32.range(0, n * width * 4).expect("act"),
                    y: q8_unfused.range(0, need.q8).expect("q8_unfused"),
                    k: width,
                    ncols: n,
                },
            )
            .expect("quantize_q8_1");

            // Fused: swiglu_q8 (new Cuda::swiglu_join path).
            ctx.swiglu_q8(
                &stream,
                SwigluQ8Call {
                    gu: gu_dev.range(0, need.gu).expect("gu"),
                    q8: q8_fused.range(0, need.q8).expect("q8_fused"),
                    n_ff: width,
                    y_slot_stride: ld,
                    slots: n,
                    glu_done: false,
                },
            )
            .expect("swiglu_q8");

            stream.synchronize().expect("sync");
            let mut ref_bytes = vec![0u8; need.q8];
            let mut got_bytes = vec![0u8; need.q8];
            q8_unfused
                .read_at(&stream, 0, &mut ref_bytes)
                .expect("read ref");
            q8_fused
                .read_at(&stream, 0, &mut got_bytes)
                .expect("read got");
            assert_eq!(
                got_bytes, ref_bytes,
                "{label}: fused swiglu_q8 must match unfused swiglu_rows + quantize_q8_1 bit-exact"
            );
        }
        crate::kernels::cuda::record_device_test_passed(TEST);
    }

    #[test]
    fn norm_vec128_dispatch_boundaries() {
        assert!(!norm_uses_vec128(1, 256));
        assert!(norm_uses_vec128(1, 512));
        assert!(!norm_uses_vec128(1, 768));
        assert!(norm_uses_vec128(1, 2048));
        assert!(norm_uses_vec128(1, 2560));
        assert!(norm_uses_vec128(16, 4096));
        assert!(norm_uses_vec128(16, 8192));
        assert!(!norm_uses_vec128(17, 4096));
        assert!(!norm_uses_vec128(1, 8704));

        assert!(norm_f32_uses_vec128(1, 256));
        assert!(norm_f32_uses_vec128(16, 256));
        assert!(!norm_f32_uses_vec128(17, 256));
        assert!(norm_f32_uses_vec128(1, 512));
        assert!(!norm_f32_uses_vec128(1, 768));
        assert!(norm_f32_uses_vec128(8, 2560));
        assert!(norm_f32_uses_vec128(16, 8192));
        assert!(!norm_f32_uses_vec128(17, 8192));
        assert!(!norm_f32_uses_vec128(1, 8704));
    }

    #[test]
    fn fused_dense_glu_switch_and_rollback_semantics() {
        use std::ffi::OsStr;
        const VAR: &str = "FIFI_CUDA_FUSED_DENSE_GLU";
        assert_eq!(
            crate::env_switch::eval_rollback_default_on(VAR, None),
            (true, None)
        );
        for word in ["1", "true", "on", " ON "] {
            assert_eq!(
                crate::env_switch::eval_rollback_default_on(VAR, Some(OsStr::new(word))),
                (true, None),
                "expected enable for {word:?}"
            );
        }
        for word in ["0", "false", "off", "no", " FALSE "] {
            assert_eq!(
                crate::env_switch::eval_rollback_default_on(VAR, Some(OsStr::new(word))),
                (false, None),
                "expected clean rollback for {word:?}"
            );
        }
        for bad in ["", "yes", "typo"] {
            let (enabled, warn) =
                crate::env_switch::eval_rollback_default_on(VAR, Some(OsStr::new(bad)));
            assert!(!enabled, "malformed {bad:?} must fail closed");
            assert!(
                warn.as_deref().is_some_and(|w| w.contains(VAR)),
                "expected warning naming {VAR} for {bad:?}, got {warn:?}"
            );
        }
    }

    #[test]
    fn exact_swiglu_matches_unfused_exact_plus_swiglu_rows_and_refuses_mismatches() {
        const TEST: &str = "family::step::rows::exact_swiglu_matches_unfused_exact_plus_swiglu_rows_and_refuses_mismatches";
        if !crate::kernels::cuda::device_present(TEST) {
            return;
        }
        use crate::kernels::cuda::QuantTensor;
        use crate::weights::GgufType;

        let ctx = CudaContext::new().expect("CUDA context");
        let stream = ctx.stream().expect("stream");
        let mut seed: u64 = 0x9e37_79b9_7f4a_7c15;
        let mut next_u32 = || -> u32 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (seed >> 32) as u32
        };
        let upload_q80 =
            |name: &'static str, rows: usize, k: usize, next_u32: &mut dyn FnMut() -> u32| {
                let blocks = rows * (k / 32);
                let mut data = vec![0u8; blocks * 34];
                for b in 0..blocks {
                    let off = b * 34;
                    let scale_bits: u16 = 0x2c00 + ((next_u32() % 0x0800) as u16);
                    data[off..off + 2].copy_from_slice(&scale_bits.to_le_bytes());
                    for j in 0..32 {
                        data[off + 2 + j] = (next_u32() & 0xff) as u8;
                    }
                }
                let source_len = data.len();
                let mut read = |at: usize, dst: &mut [u8]| -> Result<(), EngError> {
                    dst.copy_from_slice(&data[at..at + dst.len()]);
                    Ok(())
                };
                ctx.upload_native(
                    QuantTensor {
                        name,
                        ty: GgufType::Q80,
                        n_rows: rows,
                        k,
                        source_len,
                    },
                    1 << 20,
                    &mut read,
                )
                .expect("upload q80")
            };
        let upload_q40 =
            |name: &'static str, rows: usize, k: usize, next_u32: &mut dyn FnMut() -> u32| {
                let blocks = rows * (k / 32);
                let mut data = vec![0u8; blocks * 18];
                for b in 0..blocks {
                    let off = b * 18;
                    let scale_bits: u16 = 0x2c00 + ((next_u32() % 0x0800) as u16);
                    data[off..off + 2].copy_from_slice(&scale_bits.to_le_bytes());
                    for j in 0..16 {
                        data[off + 2 + j] = (next_u32() & 0xff) as u8;
                    }
                }
                let source_len = data.len();
                let mut read = |at: usize, dst: &mut [u8]| -> Result<(), EngError> {
                    dst.copy_from_slice(&data[at..at + dst.len()]);
                    Ok(())
                };
                ctx.upload_native(
                    QuantTensor {
                        name,
                        ty: GgufType::Q40,
                        n_rows: rows,
                        k,
                        source_len,
                    },
                    1 << 20,
                    &mut read,
                )
                .expect("upload q40")
            };

        let (k, rows) = (256usize, 64usize);
        let gate_q8 = upload_q80("test.gate_q8", rows, k, &mut next_u32);
        let up_q8 = upload_q80("test.up_q8", rows, k, &mut next_u32);
        let gate_q4 = upload_q40("test.gate_q4", rows, k, &mut next_u32);
        let up_q4 = upload_q40("test.up_q4", rows, k, &mut next_u32);
        let bad_rows = upload_q80("test.bad_rows", rows / 2, k, &mut next_u32);
        let bad_k = upload_q80("test.bad_k", rows, k / 2, &mut next_u32);
        let expert_w = upload_q80("test.expert", rows, k, &mut next_u32).with_experts(Some(2));

        assert!(NativeRow::can_exact_swiglu(&gate_q8, &up_q8));
        assert!(NativeRow::can_exact_swiglu(&gate_q4, &up_q4));
        assert!(!NativeRow::can_exact_swiglu(&gate_q8, &up_q4));
        assert!(!NativeRow::can_exact_swiglu(&gate_q8, &bad_rows));
        assert!(!NativeRow::can_exact_swiglu(&gate_q8, &bad_k));
        assert!(!NativeRow::can_exact_swiglu(&expert_w, &up_q8));

        let x_host: Vec<f32> = (0..k)
            .map(|i| (((i * 17 + 3) % 31) as f32 - 15.0) * 0.05)
            .collect();
        let x_bytes: Vec<u8> = x_host.iter().flat_map(|v| v.to_le_bytes()).collect();
        let x_dev = ctx.upload(&x_bytes).expect("upload x");
        let gu_dev = ctx.upload(&vec![0xA5u8; rows * 2 * 4]).expect("gu");
        let act_ref = ctx.upload(&vec![0xA5u8; rows * 4]).expect("act_ref");
        let act_fused = ctx.upload(&vec![0xA5u8; rows * 4]).expect("act_fused");

        // Refusal check on mismatched quant types before device launch.
        assert!(
            NativeRow::exact_swiglu(
                &ctx,
                &stream,
                &gate_q8,
                &up_q4,
                x_dev.range(0, k * 4).expect("x"),
                act_fused.range(0, rows * 4).expect("act"),
            )
            .is_err()
        );

        for (label, gate_w, up_w) in [("Q8_0", &gate_q8, &up_q8), ("Q4_0", &gate_q4, &up_q4)] {
            NativeRow {
                weight: gate_w,
                input: x_dev.range(0, k * 4).expect("x"),
                output: gu_dev.range(0, rows * 4).expect("g"),
            }
            .exact(&ctx, &stream)
            .expect("unfused gate");
            NativeRow {
                weight: up_w,
                input: x_dev.range(0, k * 4).expect("x"),
                output: gu_dev.range(rows * 4, rows * 4).expect("u"),
            }
            .exact(&ctx, &stream)
            .expect("unfused up");
            ctx.swiglu_rows(
                &stream,
                SwigluRowsCall {
                    shape: SwigluRowsShape {
                        rows: 1,
                        n_ff: rows,
                        up_off: rows,
                        ld_in: rows * 2,
                        ld_out: rows,
                    },
                    gu: gu_dev.range(0, rows * 2 * 4).expect("gu"),
                    act: act_ref.range(0, rows * 4).expect("act_ref"),
                },
            )
            .expect("swiglu_rows");

            NativeRow::exact_swiglu(
                &ctx,
                &stream,
                gate_w,
                up_w,
                x_dev.range(0, k * 4).expect("x"),
                act_fused.range(0, rows * 4).expect("act_fused"),
            )
            .expect("exact_swiglu");

            stream.synchronize().expect("sync");
            let mut ref_b = vec![0u8; rows * 4];
            let mut got_b = vec![0u8; rows * 4];
            act_ref.read_at(&stream, 0, &mut ref_b).expect("read ref");
            act_fused
                .read_at(&stream, 0, &mut got_b)
                .expect("read fused");
            let ref_f: Vec<f32> = ref_b
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect();
            let got_f: Vec<f32> = got_b
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect();
            for (idx, (&r, &g)) in ref_f.iter().zip(got_f.iter()).enumerate() {
                let diff = (r - g).abs();
                let tol = 1e-5f32.max(r.abs() * 1e-5);
                assert!(
                    diff <= tol,
                    "{label} row {idx}: fused exact_swiglu={g} vs unfused={r} (diff={diff} > tol={tol})"
                );
            }
        }
        crate::kernels::cuda::record_device_test_passed(TEST);
    }

    #[test]
    fn try_swiglu_project_and_ffn_gated_cover_fused_and_fallback_gates() {
        const TEST: &str =
            "family::step::rows::try_swiglu_project_and_ffn_gated_cover_fused_and_fallback_gates";
        if !crate::kernels::cuda::device_present(TEST) {
            return;
        }
        use crate::family::step::ffn::{Join, Scratch as FfnScratch, Weights as FfnWeights, gated};
        use crate::kernels::cuda::QuantTensor;
        use crate::weights::GgufType;

        let ctx = CudaContext::new().expect("CUDA context");
        let stream = ctx.stream().expect("stream");
        let mut seed: u64 = 0x517c_c1b7_2722_0a95;
        let mut next_u32 = || -> u32 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (seed >> 32) as u32
        };
        let upload_q40 =
            |name: &'static str, rows: usize, k: usize, next_u32: &mut dyn FnMut() -> u32| {
                let blocks = rows * (k / 32);
                let mut data = vec![0u8; blocks * 18];
                for b in 0..blocks {
                    let off = b * 18;
                    let scale_bits: u16 = 0x2c00 + ((next_u32() % 0x0800) as u16);
                    data[off..off + 2].copy_from_slice(&scale_bits.to_le_bytes());
                    for j in 0..16 {
                        data[off + 2 + j] = (next_u32() & 0xff) as u8;
                    }
                }
                let source_len = data.len();
                let mut read = |at: usize, dst: &mut [u8]| -> Result<(), EngError> {
                    dst.copy_from_slice(&data[at..at + dst.len()]);
                    Ok(())
                };
                ctx.upload_native(
                    QuantTensor {
                        name,
                        ty: GgufType::Q40,
                        n_rows: rows,
                        k,
                        source_len,
                    },
                    1 << 20,
                    &mut read,
                )
                .expect("upload q40")
            };
        let upload_q80 =
            |name: &'static str, rows: usize, k: usize, next_u32: &mut dyn FnMut() -> u32| {
                let blocks = rows * (k / 32);
                let mut data = vec![0u8; blocks * 34];
                for b in 0..blocks {
                    let off = b * 34;
                    let scale_bits: u16 = 0x2c00 + ((next_u32() % 0x0800) as u16);
                    data[off..off + 2].copy_from_slice(&scale_bits.to_le_bytes());
                    for j in 0..32 {
                        data[off + 2 + j] = (next_u32() & 0xff) as u8;
                    }
                }
                let source_len = data.len();
                let mut read = |at: usize, dst: &mut [u8]| -> Result<(), EngError> {
                    dst.copy_from_slice(&data[at..at + dst.len()]);
                    Ok(())
                };
                ctx.upload_native(
                    QuantTensor {
                        name,
                        ty: GgufType::Q80,
                        n_rows: rows,
                        k,
                        source_len,
                    },
                    1 << 20,
                    &mut read,
                )
                .expect("upload q80")
            };

        let (k, rows) = (256usize, 64usize);
        let gate_q4 = upload_q40("test.try.gate_q4", rows, k, &mut next_u32);
        let up_q4 = upload_q40("test.try.up_q4", rows, k, &mut next_u32);
        let down_q4 = upload_q40("test.try.down_q4", k, rows, &mut next_u32);
        let gate_q8_dq = upload_q80("test.try.gate_q8_dq", rows, k, &mut next_u32);
        let up_q8_dq = upload_q80("test.try.up_q8_dq", rows, k, &mut next_u32);

        let empty_weights = CudaWeights::from_weights(Vec::new()).expect("empty weights");
        let product_q8 = ctx.upload(&vec![0u8; q8(k, 2)]).expect("product_q8");
        let fixup = ctx.upload(&vec![0u8; 4096]).expect("fixup");
        let io_exact = StepIo::<Cuda> {
            family: "test",
            ctx: &ctx,
            stream: &stream,
            weights: &empty_weights,
            derived: None,
            product_q8: &product_q8,
            fixup: &fixup,
            exact: true,
        };
        let io_non_exact = StepIo::<Cuda> {
            exact: false,
            ..io_exact
        };

        let x_host: Vec<f32> = (0..k)
            .map(|i| (((i * 13 + 7) % 29) as f32 - 14.0) * 0.04)
            .collect();
        let x_bytes: Vec<u8> = x_host.iter().flat_map(|v| v.to_le_bytes()).collect();
        let x_buf = ctx.upload(&x_bytes).expect("x_buf");
        let act_buf = ctx.upload(&vec![0u8; rows * 4]).expect("act_buf");
        let dummy_q8 = ctx.upload(&vec![0u8; q8(k, 2)]).expect("dummy_q8");
        let x_rows = Rows::<Cuda> {
            q8: &dummy_q8,
            f32: Some(&x_buf),
        };
        let act_rows = Rows::<Cuda> {
            q8: &dummy_q8,
            f32: Some(&act_buf),
        };

        // Fallback gates must all return Ok(false) cleanly without launching or erroring.
        assert!(
            !Cuda::try_swiglu_project(&io_exact, &gate_q4, &up_q4, x_rows, 2, act_rows, false)
                .unwrap()
        );
        assert!(
            !Cuda::try_swiglu_project(&io_exact, &gate_q4, &up_q4, x_rows, 1, act_rows, true)
                .unwrap()
        );
        assert!(
            !Cuda::try_swiglu_project(&io_non_exact, &gate_q4, &up_q4, x_rows, 1, act_rows, false)
                .unwrap()
        );
        assert!(
            !Cuda::try_swiglu_project(
                &io_exact,
                &gate_q8_dq,
                &up_q8_dq,
                x_rows,
                1,
                act_rows,
                false
            )
            .unwrap(),
            "matvec_dq::serves(Q8_0) && k % 256 == 0 must defer to matvec_dq_native"
        );
        // Same-buffer and overlapping ArenaSlice x/act ranges must return Ok(false), never
        // Err(BadRequest).
        let same_buf_act = Rows::<Cuda> {
            q8: &dummy_q8,
            f32: Some(&x_buf),
        };
        assert!(
            !Cuda::try_swiglu_project(&io_exact, &gate_q4, &up_q4, x_rows, 1, same_buf_act, false)
                .unwrap(),
            "identical x and act buffer must fall back cleanly instead of raising BadRequest"
        );
        let arena_backing = std::rc::Rc::new(crate::kernels::cuda::ArenaBacking {
            buffer: ctx.allocate(4096).expect("arena backing"),
            _credit: None,
        });
        let slice_x = DeviceBuffer::arena_slice(&arena_backing, 0, k * 4).expect("arena slice x");
        let slice_act_overlap =
            DeviceBuffer::arena_slice(&arena_backing, 256, rows * 4).expect("arena slice overlap");
        let arena_x_rows = Rows::<Cuda> {
            q8: &dummy_q8,
            f32: Some(&slice_x),
        };
        let arena_overlap_act = Rows::<Cuda> {
            q8: &dummy_q8,
            f32: Some(&slice_act_overlap),
        };
        assert!(
            !Cuda::try_swiglu_project(
                &io_exact,
                &gate_q4,
                &up_q4,
                arena_x_rows,
                1,
                arena_overlap_act,
                false
            )
            .unwrap(),
            "overlapping ArenaSlice x and act ranges must fall back cleanly instead of raising BadRequest"
        );
        let expected_fused = NativeRow::fused_dense_glu_enabled();
        assert_eq!(
            Cuda::try_swiglu_project(&io_exact, &gate_q4, &up_q4, x_rows, 1, act_rows, false)
                .unwrap(),
            expected_fused
        );

        // End-to-end ffn::gated verification: Join::Swiglu skips intermediate gate/up scratch
        // writes when fused is enabled and matches unfused output; Join::GeluTanh always runs
        // the unfused path.
        let sentinel = 0x5Au8;
        let gu_buf = ctx.upload(&vec![sentinel; rows * 2 * 4]).expect("gu_buf");
        let out_swiglu = ctx.upload(&vec![0u8; k * 4]).expect("out_swiglu");
        let scratch = FfnScratch::<Cuda> {
            gate: Out {
                dst: gu_buf.range(0, rows * 2 * 4).expect("gu"),
                col_off: 0,
                ld: rows * 2,
            },
            up: Out {
                dst: gu_buf.range(0, rows * 2 * 4).expect("gu"),
                col_off: rows,
                ld: rows * 2,
            },
            act: act_rows,
        };
        let weights = FfnWeights::<Cuda> {
            gate: &gate_q4,
            up: &up_q4,
            down: &down_q4,
        };
        gated(
            &io_exact,
            weights,
            Join::Swiglu,
            x_rows,
            1,
            scratch,
            &out_swiglu,
        )
        .expect("ffn::gated Swiglu");
        stream.synchronize().expect("sync swiglu");
        let mut gu_after_swiglu = vec![0u8; rows * 2 * 4];
        gu_buf
            .read_at(&stream, 0, &mut gu_after_swiglu)
            .expect("read gu after swiglu");
        if expected_fused {
            assert!(
                gu_after_swiglu.iter().all(|&b| b == sentinel),
                "fused ffn::gated(Swiglu) must skip writing intermediate gate/up scratch"
            );
        }

        let out_ref = ctx.upload(&vec![0u8; k * 4]).expect("out_ref");
        let act_ref_buf = ctx.upload(&vec![0u8; rows * 4]).expect("act_ref");
        NativeRow {
            weight: &gate_q4,
            input: x_buf.range(0, k * 4).expect("x"),
            output: gu_buf.range(0, rows * 4).expect("g"),
        }
        .exact(&ctx, &stream)
        .expect("ref gate");
        NativeRow {
            weight: &up_q4,
            input: x_buf.range(0, k * 4).expect("x"),
            output: gu_buf.range(rows * 4, rows * 4).expect("u"),
        }
        .exact(&ctx, &stream)
        .expect("ref up");
        ctx.swiglu_rows(
            &stream,
            SwigluRowsCall {
                shape: SwigluRowsShape {
                    rows: 1,
                    n_ff: rows,
                    up_off: rows,
                    ld_in: rows * 2,
                    ld_out: rows,
                },
                gu: gu_buf.range(0, rows * 2 * 4).expect("gu"),
                act: act_ref_buf.range(0, rows * 4).expect("act_ref"),
            },
        )
        .expect("ref swiglu");
        NativeRow {
            weight: &down_q4,
            input: act_ref_buf.range(0, rows * 4).expect("act_ref"),
            output: out_ref.range(0, k * 4).expect("out_ref"),
        }
        .exact(&ctx, &stream)
        .expect("ref down");
        stream.synchronize().expect("sync ref");
        let mut got_out = vec![0u8; k * 4];
        let mut ref_out = vec![0u8; k * 4];
        out_swiglu
            .read_at(&stream, 0, &mut got_out)
            .expect("read got out");
        out_ref
            .read_at(&stream, 0, &mut ref_out)
            .expect("read ref out");
        for (idx, (gb, rb)) in got_out
            .as_chunks::<4>()
            .0
            .iter()
            .zip(ref_out.as_chunks::<4>().0.iter())
            .enumerate()
        {
            let g = f32::from_le_bytes(*gb);
            let r = f32::from_le_bytes(*rb);
            let diff = (g - r).abs();
            let tol = 1e-4f32.max(r.abs() * 1e-4);
            assert!(
                diff <= tol,
                "ffn::gated Swiglu row {idx}: got={g} vs ref={r} (diff={diff} > tol={tol})"
            );
        }

        let gelu_gate_buf = ctx.upload(&vec![sentinel; rows * 4]).expect("gelu_gate");
        let gelu_up_buf = ctx.upload(&vec![sentinel; rows * 4]).expect("gelu_up");
        let out_gelu = ctx.upload(&vec![0u8; k * 4]).expect("out_gelu");
        let gelu_scratch =
            FfnScratch::<Cuda>::packed(&gelu_gate_buf, &gelu_up_buf, (1, rows), act_rows)
                .expect("gelu scratch");
        gated(
            &io_exact,
            weights,
            Join::GeluTanh,
            x_rows,
            1,
            gelu_scratch,
            &out_gelu,
        )
        .expect("ffn::gated GeluTanh");
        stream.synchronize().expect("sync gelu");
        let mut gelu_gate_after = vec![0u8; rows * 4];
        gelu_gate_buf
            .read_at(&stream, 0, &mut gelu_gate_after)
            .expect("read gelu gate");
        assert!(
            gelu_gate_after.iter().any(|&b| b != sentinel),
            "ffn::gated(GeluTanh) must execute unfused gate/up projection"
        );
        crate::kernels::cuda::record_device_test_passed(TEST);
    }
    #[test]
    fn exact_project_into_multi_row_matches_single_row_bits() {
        const TEST: &str =
            "family::step::rows::exact_project_into_multi_row_matches_single_row_bits";
        if !crate::kernels::cuda::device_present(TEST) {
            return;
        }
        use crate::kernels::cuda::QuantTensor;
        use crate::weights::GgufType;

        let ctx = CudaContext::new().expect("CUDA context");
        let stream = ctx.stream().expect("stream");
        let mut seed: u64 = 0x243f_6a88_85a3_08d3;
        let mut next_u32 = || -> u32 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (seed >> 32) as u32
        };

        let (k, rows) = (256usize, 64usize);
        let col_off = 12usize;
        let ld = rows + 24;
        let max_n = MATVEC_ROWS;
        let x_host: Vec<f32> = (0..max_n * k)
            .map(|i| (((i * 17 + 5) % 41) as f32 - 20.0) * 0.03)
            .collect();
        let x_bytes: Vec<u8> = x_host.iter().flat_map(|v| v.to_le_bytes()).collect();
        let x_buf = ctx.upload(&x_bytes).expect("x_buf");
        let dummy_q8 = ctx.upload(&vec![0u8; q8(k, max_n)]).expect("dummy_q8");
        let empty_weights = CudaWeights::from_weights(Vec::new()).expect("empty weights");
        let product_q8 = ctx.upload(&vec![0u8; q8(k, max_n)]).expect("product_q8");
        let fixup = ctx.upload(&vec![0u8; 4096]).expect("fixup");
        let io = StepIo::<Cuda> {
            family: "test",
            ctx: &ctx,
            stream: &stream,
            weights: &empty_weights,
            derived: None,
            product_q8: &product_q8,
            fixup: &fixup,
            exact: true,
        };
        let x_rows = Rows::<Cuda> {
            q8: &dummy_q8,
            f32: Some(&x_buf),
        };

        for (ty, block_elems, block_bytes, scale_offsets) in [
            (GgufType::Q80, 32usize, 34usize, &[0usize][..]),
            (GgufType::Q4K, 256, 144, &[0, 2][..]),
            (GgufType::Q5K, 256, 176, &[0, 2][..]),
            (GgufType::Q6K, 256, 210, &[208][..]),
        ] {
            let blocks = rows * (k / block_elems);
            let mut data = vec![0u8; blocks * block_bytes];
            for b in 0..blocks {
                let off = b * block_bytes;
                for byte in &mut data[off..off + block_bytes] {
                    *byte = (next_u32() & 0xff) as u8;
                }
                for &s_off in scale_offsets {
                    let scale_bits: u16 = 0x2c00 + ((next_u32() % 0x0600) as u16);
                    data[off + s_off..off + s_off + 2].copy_from_slice(&scale_bits.to_le_bytes());
                }
            }
            let source_len = data.len();
            let mut read = |at: usize, dst: &mut [u8]| -> Result<(), EngError> {
                dst.copy_from_slice(&data[at..at + dst.len()]);
                Ok(())
            };
            let weight = ctx
                .upload_native(
                    QuantTensor {
                        name: "test.exact_dq_cols",
                        ty,
                        n_rows: rows,
                        k,
                        source_len,
                    },
                    1 << 20,
                    &mut read,
                )
                .expect("upload native weight");

            let mut ref_cols = Vec::with_capacity(max_n);
            for col in 0..max_n {
                let x_col = ctx
                    .upload(&x_bytes[col * k * 4..(col + 1) * k * 4])
                    .expect("x col");
                let y_buf = ctx.upload(&vec![0u8; rows * 4]).expect("y single");
                Cuda::project_into(
                    &io,
                    &weight,
                    Rows::<Cuda> {
                        q8: &dummy_q8,
                        f32: Some(&x_col),
                    },
                    1,
                    Out {
                        dst: y_buf.range(0, rows * 4).expect("y range"),
                        col_off: 0,
                        ld: rows,
                    },
                )
                .expect("single-row exact project_into");
                stream.synchronize().expect("sync single");
                let mut raw = vec![0u8; rows * 4];
                y_buf.read_at(&stream, 0, &mut raw).expect("read single");
                ref_cols.push(
                    raw.as_chunks::<4>()
                        .0
                        .iter()
                        .map(|c| f32::from_le_bytes(*c))
                        .collect::<Vec<_>>(),
                );
            }

            for n in [2usize, 4, max_n] {
                let dst_elems = (n - 1) * ld + col_off + rows;
                let dst_buf = ctx.upload(&vec![0u8; dst_elems * 4]).expect("y multi");
                Cuda::project_into(
                    &io,
                    &weight,
                    x_rows,
                    n,
                    Out {
                        dst: dst_buf.range(0, dst_elems * 4).expect("dst range"),
                        col_off,
                        ld,
                    },
                )
                .expect("multi-row exact project_into");
                stream.synchronize().expect("sync multi");
                let mut raw = vec![0u8; dst_elems * 4];
                dst_buf.read_at(&stream, 0, &mut raw).expect("read multi");
                let multi: Vec<f32> = raw
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| f32::from_le_bytes(*c))
                    .collect();
                for col in 0..n {
                    for r in 0..rows {
                        let got = multi[col * ld + col_off + r];
                        let want = ref_cols[col][r];
                        assert_eq!(
                            got.to_bits(),
                            want.to_bits(),
                            "{ty:?} n={n} col={col} row={r}: got={got} want={want}"
                        );
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod exact_batch_contract_tests {
    use super::*;

    #[test]
    fn shared_row_dispatch_never_exceeds_the_proven_exact_batch() {
        assert_eq!(EXACT_BATCH_ROWS, 8);
        assert_eq!(crate::family::step::qualified_direct_rows(1), 1);
        assert_eq!(crate::family::step::qualified_direct_rows(3), 3);
        assert_eq!(crate::family::step::qualified_direct_rows(8), 8);
        assert_eq!(crate::family::step::qualified_direct_rows(16), 8);
        assert_eq!(VERIFY_WINDOW_ROWS, EXACT_BATCH_ROWS);
        #[cfg(feature = "native-cuda")]
        assert_eq!(MATVEC_ROWS, EXACT_BATCH_ROWS);
        const {
            assert!(FEW_ROWS <= EXACT_BATCH_ROWS);
        }
    }
}

#[cfg(all(
    test,
    feature = "native-metal",
    target_os = "macos",
    target_arch = "aarch64"
))]
mod metal_gdn_tests {
    use super::*;

    fn upload_f32s(ctx: &MetalContext, values: &[f32]) -> MetalBuffer {
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        ctx.upload(&bytes).expect("upload f32s")
    }

    fn read_f32s(buf: &MetalBuffer, count: usize) -> Vec<f32> {
        let raw = buf.read(0, count * 4).expect("read f32s");
        raw.as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect()
    }

    #[test]
    fn metal_gdn_delta_heads_dispatches_add_eps_sigmoid() {
        let ctx = MetalContext::new().expect("Metal context");
        let weights = MetalWeights::default();
        let q8 = ctx.allocate(64).expect("q8 scratch");
        let fixup = ctx.allocate(64).expect("fixup scratch");
        let m = 2usize;
        let key_heads = 2usize;
        let value_heads = 4usize;
        let d = METAL_GDN_HEAD_DIM;
        let conv_ld = (2 * key_heads + value_heads) * d;
        let z_off = 0usize;
        let beta_off = value_heads * d;
        let alpha_off = beta_off + value_heads;
        let ld = alpha_off + value_heads;

        let conv: Vec<f32> = (0..m * conv_ld)
            .map(|i| (((i * 23 + 11) % 29) as f32 - 14.0) * 0.05)
            .collect();
        let proj: Vec<f32> = (0..m * ld)
            .map(|i| (((i * 19 + 5) % 25) as f32 - 12.0) * 0.07)
            .collect();
        let a: Vec<f32> = (0..value_heads).map(|h| -0.25 - h as f32 * 0.15).collect();
        let dt_bias: Vec<f32> = (0..value_heads).map(|h| -0.3 + h as f32 * 0.2).collect();
        let norm_w: Vec<f32> = (0..d).map(|j| 0.85 + (j % 11) as f32 * 0.03).collect();
        let init_state: Vec<f32> = (0..value_heads * d * d)
            .map(|i| (((i * 13 + 7) % 19) as f32 - 9.0) * 0.01)
            .collect();

        let conv_buf = upload_f32s(&ctx, &conv);
        let proj_buf = upload_f32s(&ctx, &proj);
        let a_buf = upload_f32s(&ctx, &a);
        let dt_buf = upload_f32s(&ctx, &dt_bias);
        let nw_buf = upload_f32s(&ctx, &norm_w);
        let out_len = m * value_heads * d;
        let state_len = value_heads * d * d;

        let run_form = |form: delta::GdnHeadsForm, value_dim: usize| {
            let state_buf = upload_f32s(&ctx, &init_state);
            let out_buf = ctx.allocate(out_len * 4).expect("out buf");
            let frame = MetalFrame::new(ctx.frame());
            let io = StepIo {
                family: "metal-gdn-test",
                ctx: &ctx,
                stream: &frame,
                weights: &weights,
                derived: None,
                product_q8: &q8,
                fixup: &fixup,
                exact: false,
            };
            let shape = delta::HeadsShape {
                m,
                p0: 0,
                context: m,
                key_heads,
                value_heads,
                value_dim,
                conv_ld,
                ld,
                z_off,
                beta_off,
                alpha_off,
                form,
            };
            Metal::gdn_delta_heads(
                &io,
                shape,
                conv_buf.range(0, conv_buf.bytes()).expect("conv"),
                proj_buf.range(0, proj_buf.bytes()).expect("proj"),
                a_buf.range(0, a_buf.bytes()).expect("a"),
                dt_buf.range(0, dt_buf.bytes()).expect("dt_bias"),
                nw_buf.range(0, nw_buf.bytes()).expect("norm_w"),
                state_buf.range(0, state_buf.bytes()).expect("state"),
                out_buf.range(0, out_buf.bytes()).expect("out"),
            )?;
            frame.drain()?;
            Ok::<_, EngError>((
                read_f32s(&out_buf, out_len),
                read_f32s(&state_buf, state_len),
            ))
        };

        assert!(matches!(
            run_form(delta::GdnHeadsForm::AddEpsSigmoid, 64),
            Err(EngError::BadRequest(_))
        ));

        let (got_sig, got_state) =
            run_form(delta::GdnHeadsForm::AddEpsSigmoid, d).expect("AddEpsSigmoid launch");
        let (got_silu, _) = run_form(delta::GdnHeadsForm::GgmlSilu, d).expect("GgmlSilu launch");

        let max_vs_silu = got_sig
            .iter()
            .zip(&got_silu)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_vs_silu > 1e-2,
            "AddEpsSigmoid unexpectedly matched GgmlSilu (max_diff={max_vs_silu})"
        );

        let mut ref_state: Vec<f64> = init_state.iter().map(|&v| v as f64).collect();
        let mut ref_out = vec![0.0f32; out_len];
        let inv_sqrt_d = (d as f64).sqrt().recip();
        let eps = METAL_GDN_EPS as f64;
        for t in 0..m {
            for h in 0..value_heads {
                // Tiled key-head order matches GdnForm::FLASH_NEXT_GGUF.
                let kh = h % key_heads;
                let c_row = t * conv_ld;
                let p_row = t * ld;
                let q_raw = &conv[c_row + kh * d..c_row + (kh + 1) * d];
                let k_raw = &conv[c_row + (key_heads + kh) * d..c_row + (key_heads + kh + 1) * d];
                let v_row =
                    &conv[c_row + (2 * key_heads + h) * d..c_row + (2 * key_heads + h + 1) * d];
                let q_ss: f64 = q_raw.iter().map(|&x| (x as f64) * (x as f64)).sum();
                let k_ss: f64 = k_raw.iter().map(|&x| (x as f64) * (x as f64)).sum();
                let q_n: Vec<f64> = q_raw
                    .iter()
                    .map(|&x| (x as f64) / (q_ss + eps).sqrt() * inv_sqrt_d)
                    .collect();
                let k_n: Vec<f64> = k_raw
                    .iter()
                    .map(|&x| (x as f64) / (k_ss + eps).sqrt())
                    .collect();
                let beta = 1.0 / (1.0 + (-(proj[p_row + beta_off + h] as f64)).exp());
                let x_sp = proj[p_row + alpha_off + h] as f64 + dt_bias[h] as f64;
                let sp = if x_sp > 20.0 {
                    x_sp
                } else {
                    (1.0 + x_sp.exp()).ln()
                };
                let decay = (sp * a[h] as f64).exp();
                let s_base = h * d * d;
                let mut o = vec![0.0f64; d];
                for j in 0..d {
                    let mut pred = 0.0f64;
                    for i in 0..d {
                        pred += ref_state[s_base + i * d + j] * decay * k_n[i];
                    }
                    let delta = (v_row[j] as f64 - pred) * beta;
                    let mut oj = 0.0f64;
                    for i in 0..d {
                        let idx = s_base + i * d + j;
                        let s_new = ref_state[idx] * decay + k_n[i] * delta;
                        ref_state[idx] = s_new;
                        oj += s_new * q_n[i];
                    }
                    o[j] = oj;
                }
                let o_ss: f64 = o.iter().map(|&v| v * v).sum();
                let inv_rms = 1.0 / (o_ss / d as f64 + eps).sqrt();
                for j in 0..d {
                    let z = proj[p_row + z_off + h * d + j] as f64;
                    let sig = 1.0 / (1.0 + (-z).exp());
                    ref_out[(t * value_heads + h) * d + j] =
                        (o[j] * inv_rms * norm_w[j] as f64 * sig) as f32;
                }
            }
        }
        for (idx, (&got, &want)) in got_sig.iter().zip(&ref_out).enumerate() {
            assert!(
                (got - want).abs() <= 1e-4 * want.abs().max(1.0),
                "out idx={idx}: got={got} want={want}"
            );
        }
        for (idx, (&got, &want)) in got_state.iter().zip(&ref_state).enumerate() {
            let want_f32 = want as f32;
            assert!(
                (got - want_f32).abs() <= 1e-4 * want_f32.abs().max(1.0),
                "state idx={idx}: got={got} want={want_f32}"
            );
        }
    }
}

#[cfg(test)]
mod gemm_q_min_rows_tests {
    use super::*;

    #[test]
    fn parse_and_resolve_respect_tri_state_rollback_and_bounds() {
        assert_eq!(parse_gemm_q_min_rows(None, 9), Ok(9));
        assert_eq!(parse_gemm_q_min_rows(Some(""), 4), Ok(4));
        assert_eq!(parse_gemm_q_min_rows(Some("   "), 4), Ok(4));
        for rollback in ["0", "off", "OFF", "false", "False", "no", "NO"] {
            assert_eq!(parse_gemm_q_min_rows(Some(rollback), 4), Ok(9));
        }
        for valid in 2..=9 {
            let text = format!(" {valid} ");
            assert_eq!(parse_gemm_q_min_rows(Some(&text), 9), Ok(valid));
        }
        for bad in ["1", "10", "-1", "abc"] {
            let parsed = parse_gemm_q_min_rows(Some(bad), 4);
            assert!(parsed.is_err(), "{bad:?}");
            assert_eq!(parsed.unwrap_or(GEMM_Q_MIN_ROWS_DEFAULT), 9);
        }
    }

    #[test]
    fn admits_gemm_q_below_matvec_checks_capabilities_and_range() {
        for n in 0..=10 {
            let want_min4 = (4..=8).contains(&n);
            assert_eq!(
                admits_gemm_q_below_matvec(n, 4, 8, true, true),
                want_min4,
                "n={n}"
            );
            assert!(!admits_gemm_q_below_matvec(n, 9, 8, true, true));
            assert!(!admits_gemm_q_below_matvec(n, 4, 8, false, true));
            assert!(!admits_gemm_q_below_matvec(n, 4, 8, true, false));
        }
    }
}
