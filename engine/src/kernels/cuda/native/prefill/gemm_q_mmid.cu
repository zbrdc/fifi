/*
 * C ABI entry points and kernels for the in-house Ampere INT8 Tensor Core
 * grouped routed-expert prefill quantized GEMM, router id guard/builder, and
 * gather-quantizer (prefill/gemm_q.h).
 */
#include <climits>
#include <cstdint>

#define GEMM_Q_DEFINE_MMID_HELPERS
#include "abi.h"
#include "device.h"
#include "prefill/gemm_q.h"
#include "prefill/gemm_q4k.cuh"
#include "prefill/gemm_q_codebook.cuh"
#include "prefill/gemm_q_types.cuh"

namespace {

constexpr int kKActGrid = 64;
constexpr int kKGrid128 = 128;
constexpr int kKGrid = 256;
constexpr int kKMax = 32768;
constexpr int kColsMax = INFERENCE_CUDA_GEMM_Q_MAX_TOKENS * INFERENCE_CUDA_GEMM_Q_MAX_TOP_K;
constexpr int kRowStrideMax = 1 << 30;
constexpr int kGuardThreads = 128;
constexpr long long kGridLimit = 1LL << 30;

struct WeightSpec {
    int block_values;
    int block_bytes;
    int k_grid;
    size_t table_bytes;
};

WeightSpec weight_spec(int type) {
    switch (type) {
    case INFERENCE_CUDA_TYPE_Q5_0:  return {32, 22, kKActGrid, 0u};
    case INFERENCE_CUDA_TYPE_Q8_0:  return {32, 34, kKActGrid, 0u};
    case INFERENCE_CUDA_TYPE_Q4_K:  return {256, 144, kKGrid, 0u};
    case INFERENCE_CUDA_TYPE_Q5_K:  return {256, 176, kKGrid, 0u};
    case INFERENCE_CUDA_TYPE_Q6_K:  return {256, 210, kKGrid, 0u};
    case INFERENCE_CUDA_TYPE_NVFP4: return {64, 36, kKGrid128, 0u};
    case gguf::kIq2Xxs:             return {256, gguf::Iq2Xxs::kBlockBytes, kKGrid, 4u * gguf::Iq2Xxs::kHostTabWords};
    case gguf::kIq2Xs:              return {256, gguf::Iq2Xs::kBlockBytes, kKGrid, 4u * gguf::Iq2Xs::kHostTabWords};
    case gguf::kIq3Xxs:             return {256, gguf::Iq3Xxs::kBlockBytes, kKGrid, 4u * gguf::Iq3Xxs::kHostTabWords};
    case gguf::kIq1S:               return {256, gguf::Iq1S::kBlockBytes, kKGrid, 4u * gguf::Iq1S::kHostTabWords};
    case gguf::kIq4Nl:              return {32, gguf::Iq4Nl::kBlockBytes, kKActGrid, 4u * gguf::Iq4Nl::kHostTabWords};
    case gguf::kIq3S:               return {256, gguf::Iq3S::kBlockBytes, kKGrid, 4u * gguf::Iq3S::kHostTabWords};
    case gguf::kIq2S:               return {256, gguf::Iq2S::kBlockBytes, kKGrid, 4u * gguf::Iq2S::kHostTabWords};
    case gguf::kIq4Xs:              return {256, gguf::Iq4Xs::kBlockBytes, kKGrid, 4u * gguf::Iq4Xs::kHostTabWords};
    case gguf::kIq1M:               return {256, gguf::Iq1M::kBlockBytes, kKGrid, 4u * gguf::Iq1M::kHostTabWords};
    case gguf::kQ2_0:               return {64, gguf::Q2_0::kBlockBytes, kKActGrid, 4u * gguf::Q2_0::kHostTabWords};
    case gguf::kQ4_0:               return {32, gguf::Q4_0::kBlockBytes, kKActGrid, 4u * gguf::Q4_0::kHostTabWords};
    case gguf::kQ2K:                return {256, gguf::Q2K::kBlockBytes, kKGrid, 4u * gguf::Q2K::kHostTabWords};
    case gguf::kQ3K:                return {256, gguf::Q3K::kBlockBytes, kKGrid, 4u * gguf::Q3K::kHostTabWords};
    case gguf::kMxfp4:              return {32, gguf::Mxfp4::kBlockBytes, kKActGrid, 4u * gguf::Mxfp4::kHostTabWords};
    default:                        return {0, 0, 0, 0u};
    }
}

bool aligned_to(const void *p, uintptr_t a) {
    return (reinterpret_cast<uintptr_t>(p) & (a - 1u)) == 0u;
}

bool apart(const void *a, size_t a_bytes, const void *b, size_t b_bytes) {
    const uintptr_t pa = reinterpret_cast<uintptr_t>(a);
    const uintptr_t pb = reinterpret_cast<uintptr_t>(b);
    return (pa <= pb) ? (a_bytes <= pb - pa) : (b_bytes <= pa - pb);
}

size_t grouped_act_bytes_unchecked(int k, int total_cols) {
    const int k_pad = gemm_q_ampere::pad128(k);
    const size_t qs_bytes = static_cast<size_t>(k_pad) * static_cast<size_t>(total_cols);
    const size_t ds_bytes = static_cast<size_t>(k_pad / 128) * 8u *
                            static_cast<size_t>(gemm_q_ampere::pad16(total_cols)) * sizeof(float);
    return qs_bytes + ds_bytes;
}

/* ============================================================================
 * Router ID Guard & Compact Expert-Bounds Builder (all sm_70+)
 * ============================================================================ */

__global__ void gemm_q_ids_guard_kernel(
        const int * __restrict__ ids,
        const float * __restrict__ weights,
        int * __restrict__ ids_g,
        int * __restrict__ ids_src1,
        int * __restrict__ status,
        int n_experts, int m, int top_k) {
    const int row = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (row >= m) return;
    const size_t row_off = static_cast<size_t>(row) * static_cast<size_t>(top_k);
    const int *in = ids + row_off;
    const float *w_row = (weights != nullptr) ? (weights + row_off) : nullptr;
    bool fault_form = true;
    bool flagged = false;
    for (int s = 0; s < top_k; ++s) {
        const int id = in[s];
        const bool inactive = (w_row != nullptr) && (w_row[s] == 0.0f);
        fault_form = fault_form && !inactive && (id == -1);
        if (inactive) {
            continue;
        }
        flagged = flagged || (id < 0) || (id >= n_experts);
        for (int p = 0; p < s; ++p) {
            const bool p_inactive = (w_row != nullptr) && (w_row[p] == 0.0f);
            if (!p_inactive) {
                flagged = flagged || (in[p] == id);
            }
        }
    }
    int *out = ids_g + row_off;
    for (int s = 0; s < top_k; ++s) {
        const bool inactive = (w_row != nullptr) && (w_row[s] == 0.0f);
        if (flagged) {
            out[s] = s;
        } else if (inactive) {
            out[s] = -1;
            ids_src1[row_off + static_cast<size_t>(s)] = -1;
        } else {
            out[s] = in[s];
        }
    }
    if (flagged && status != nullptr) {
        atomicOr(status, fault_form ? INFERENCE_CUDA_GEMM_Q_IDS_ROUTER_FAULT
                                    : INFERENCE_CUDA_GEMM_Q_IDS_BAD_ROW);
    }
}

/* One warp per expert: scans guarded ids_g in token-ascending order, compacts matching
 * active (>= 0) token slots into dynamic SMEM (m * 4 bytes <= 16 KiB), sums lower-expert
 * counts to determine expert_bounds[e], scatters ids_dst and inverse ids_src1, and fills
 * any inactive tail entries ids_dst[active_cols..m*top_k) with -1. */
__global__ void __launch_bounds__(32)
gemm_q_build_ids_kernel(
        const int * __restrict__ ids_g,
        int * __restrict__ ids_src1,
        int * __restrict__ ids_dst,
        int * __restrict__ expert_bounds,
        int n_experts, int m, int top_k) {
    extern __shared__ uint32_t s_slots[];
    const int expert = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x);
    const uint32_t lane_mask = (1u << lane) - 1u;

    int prev_count = 0;
    int count = 0;

    for (int t0 = 0; t0 < m; t0 += 32) {
        const int t = t0 + lane;
        int hit_r = -1;
        if (t < m) {
            const int *row = ids_g + static_cast<size_t>(t) * static_cast<size_t>(top_k);
            for (int r = 0; r < top_k; ++r) {
                const int ex = row[r];
                if (ex >= 0) {
                    prev_count += (ex < expert) ? 1 : 0;
                    if (ex == expert) {
                        hit_r = r;
                    }
                }
            }
        }
        const unsigned mask = __ballot_sync(0xFFFFFFFFu, hit_r >= 0);
        if (hit_r >= 0) {
            const int local_off = __popc(mask & lane_mask);
            s_slots[count + local_off] = static_cast<uint32_t>(t * top_k + hit_r);
        }
        count += __popc(mask);
    }

    // All 32 lanes converge here; order intra-warp SMEM writes to s_slots before cross-lane reads
    // below (on sm_70+ independent thread scheduling, __shfl*_sync does not fence shared memory).
    __syncwarp(0xFFFFFFFFu);

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        prev_count += __shfl_down_sync(0xFFFFFFFFu, prev_count, off);
    }
    const int base = __shfl_sync(0xFFFFFFFFu, prev_count, 0);

    for (int i = lane; i < count; i += 32) {
        const int slot = static_cast<int>(s_slots[i]);
        ids_dst[base + i] = slot;
        ids_src1[slot] = base + i;
    }
    if (lane == 0) {
        expert_bounds[expert] = base;
    }
    if (expert == n_experts - 1) {
        const int active_cols = base + count;
        if (lane == 0) {
            expert_bounds[n_experts] = active_cols;
        }
        const int total_cols = m * top_k;
        for (int c = active_cols + lane; c < total_cols; c += 32) {
            ids_dst[c] = -1;
        }
    }
}

/* Zeroes rows of dst for inactive slots (ids_g[slot] < 0) so downstream weighted combine
 * never multiplies 0.0f by stale NaN/Inf in scratch memory. Active slots exit immediately. */
__global__ void __launch_bounds__(256)
gemm_q_zero_inactive_kernel(
        const int * __restrict__ ids_g,
        float * __restrict__ dst,
        int total_cols, int rows, int ld) {
    const int slot = static_cast<int>(blockIdx.x);
    if (slot >= total_cols || ids_g[slot] >= 0) {
        return;
    }
    float *row = dst + static_cast<size_t>(slot) * static_cast<size_t>(ld);
    for (int r = static_cast<int>(threadIdx.x); r < rows; r += static_cast<int>(blockDim.x)) {
        row[r] = 0.0f;
    }
}

/* ============================================================================
 * Gather-Quantize Kernel: x[ids_dst[col] / x_div] -> compact expert Q8_1
 * ============================================================================ */

__global__ void gemm_q_quantize_gather_kernel(
        const float * __restrict__ x,
        const int * __restrict__ ids_dst,
        int8_t * __restrict__ x_qs,
        float * __restrict__ x_ds,
        int k, int row_stride, int total_cols, int total_cols_pad,
        int x_div, int src_rows) {
    const int col = static_cast<int>(blockIdx.x);
    const int k_pad = gemm_q_ampere::pad128(k);
    const int k_base = static_cast<int>(blockIdx.y) * 512 + static_cast<int>(threadIdx.x) * 4;
    if (k_base >= k_pad) return;

    const int k128 = k_base >> 7;
    const int in128 = k_base & 127;

    const int slot = (col < total_cols) ? ids_dst[col] : -1;
    if (slot < 0) {
        if ((threadIdx.x & 7u) == 0u) {
            const int g = in128 >> 5;
            const size_t ds_base = static_cast<size_t>(k128) * 8u * static_cast<size_t>(total_cols_pad);
            x_ds[ds_base + static_cast<size_t>(g) * static_cast<size_t>(total_cols_pad) + col] = 0.0f;
            x_ds[ds_base + static_cast<size_t>(4 + g) * static_cast<size_t>(total_cols_pad) + col] = 0.0f;
        }
        return;
    }
    const int src_row = slot / x_div;
    if (src_row >= src_rows) return;

    const float4 v = (k_base < k)
        ? *reinterpret_cast<const float4 *>(
              x + static_cast<size_t>(src_row) * static_cast<size_t>(row_stride) + k_base)
        : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    gemm_q_ampere::quantize_q8_1_store_4(v, x_qs, x_ds, k128, in128, col, total_cols, total_cols_pad);
}

/* ============================================================================
 * Validation Helpers
 * ============================================================================ */

bool valid_build_ids(const inference_cuda_gemm_q_build_ids_args *a) {
    if (a == nullptr || a->pad_ != 0 || a->ids == nullptr || !aligned_to(a->ids, 4u)) {
        return false;
    }
    if (a->n_experts < 1 || a->n_experts > INFERENCE_CUDA_GEMM_Q_MAX_EXPERTS ||
        a->m < 1 || a->m > INFERENCE_CUDA_GEMM_Q_MAX_TOKENS ||
        a->top_k < 1 || a->top_k > INFERENCE_CUDA_GEMM_Q_MAX_TOP_K ||
        a->top_k > a->n_experts) {
        return false;
    }
    if (a->weights != nullptr && !aligned_to(a->weights, 4u)) {
        return false;
    }
    const size_t rows = static_cast<size_t>(a->m) * static_cast<size_t>(a->top_k) * sizeof(int);
    const size_t bounds = (static_cast<size_t>(a->n_experts) + 1u) * sizeof(int);
    const void *const out[5] = {a->ids_g, a->ids_src1, a->ids_dst, a->expert_bounds, a->status};
    const size_t bytes[5] = {rows, rows, rows, bounds, sizeof(int)};
    for (int i = 0; i < 5; ++i) {
        if (out[i] == nullptr) {
            if (i < 4) return false;
            continue;
        }
        if (!aligned_to(out[i], 4u) || !apart(out[i], bytes[i], a->ids, rows)) {
            return false;
        }
        if (a->weights != nullptr && !apart(out[i], bytes[i], a->weights, rows)) {
            return false;
        }
        for (int j = 0; j < i; ++j) {
            if (out[j] != nullptr && !apart(out[i], bytes[i], out[j], bytes[j])) {
                return false;
            }
        }
    }
    return true;
}

bool valid_zero_inactive(const inference_cuda_gemm_q_zero_inactive_args *a) {
    if (a == nullptr || a->pad_ != 0 || a->ids_g == nullptr || a->dst == nullptr) {
        return false;
    }
    if (a->total_cols < 1 || a->total_cols > kColsMax || a->rows < 1 || a->ld < a->rows) {
        return false;
    }
    if (static_cast<long long>(a->total_cols - 1) * a->ld + a->rows > INT_MAX) {
        return false;
    }
    if (!aligned_to(a->ids_g, 4u) || !aligned_to(a->dst, 4u)) {
        return false;
    }
    const size_t ids_bytes = static_cast<size_t>(a->total_cols) * sizeof(int);
    const size_t dst_bytes =
        (static_cast<size_t>(a->total_cols - 1) * static_cast<size_t>(a->ld) +
         static_cast<size_t>(a->rows)) * sizeof(float);
    return apart(a->dst, dst_bytes, a->ids_g, ids_bytes);
}

bool valid_quantize_gather(const inference_cuda_gemm_q_quantize_gather_args *a) {
    if (a == nullptr || a->pad_ != 0 || a->x == nullptr || a->ids_dst == nullptr || a->y == nullptr) {
        return false;
    }
    if (a->k < kKActGrid || a->k > kKMax || (a->k % kKActGrid) != 0) {
        return false;
    }
    if (a->row_stride < a->k || (a->row_stride % 4) != 0 || a->row_stride > kRowStrideMax) {
        return false;
    }
    if (a->total_cols < 1 || a->total_cols > kColsMax) {
        return false;
    }
    if (a->x_div < 1 || a->x_div > INFERENCE_CUDA_GEMM_Q_MAX_TOP_K ||
        (a->total_cols % a->x_div) != 0) {
        return false;
    }
    const int min_src_rows = a->total_cols / a->x_div;
    if (a->src_rows < min_src_rows || a->src_rows > kColsMax) {
        return false;
    }
    if (!aligned_to(a->x, 16u) || !aligned_to(a->ids_dst, 4u) || !aligned_to(a->y, 16u)) {
        return false;
    }
    const size_t x_bytes =
        (static_cast<size_t>(a->src_rows - 1) * static_cast<size_t>(a->row_stride) +
         static_cast<size_t>(a->k)) * sizeof(float);
    const size_t ids_bytes = static_cast<size_t>(a->total_cols) * sizeof(int);
    const size_t y_bytes = grouped_act_bytes_unchecked(a->k, a->total_cols);
    return apart(a->y, y_bytes, a->x, x_bytes) && apart(a->y, y_bytes, a->ids_dst, ids_bytes);
}

bool valid_mmid(const inference_cuda_gemm_q_mmid_args *a, WeightSpec spec) {
    if (a == nullptr || a->w == nullptr || a->y == nullptr ||
        a->ids_dst == nullptr || a->expert_bounds == nullptr || a->dst == nullptr) {
        return false;
    }
    if (spec.block_values == 0) {
        return false;
    }
    if (a->k < spec.k_grid || a->k > kKMax || (a->k % spec.k_grid) != 0) {
        return false;
    }
    if (a->n < 1 || a->n_experts < 1 || a->n_experts > INFERENCE_CUDA_GEMM_Q_MAX_EXPERTS) {
        return false;
    }
    if (a->m < 1 || a->m > INFERENCE_CUDA_GEMM_Q_MAX_TOKENS ||
        a->total_cols < a->m || (a->total_cols % a->m) != 0) {
        return false;
    }
    const int top_k = a->total_cols / a->m;
    if (top_k < 1 || top_k > INFERENCE_CUDA_GEMM_Q_MAX_TOP_K || top_k > a->n_experts) {
        return false;
    }
    if (a->col_off < 0 || static_cast<long long>(a->ld) < static_cast<long long>(a->col_off) + a->n) {
        return false;
    }
    if (static_cast<long long>(a->total_cols - 1) * a->ld + a->col_off + a->n > INT_MAX) {
        return false;
    }
    const size_t one_expert_bytes = static_cast<size_t>(a->n) *
                                    static_cast<size_t>(a->k / spec.block_values) *
                                    static_cast<size_t>(spec.block_bytes);
    if (a->expert_stride < one_expert_bytes || (a->expert_stride & 15u) != 0u) {
        return false;
    }
    if (a->n_experts > 1 &&
        static_cast<size_t>(a->n_experts - 1) > (SIZE_MAX - one_expert_bytes) / a->expert_stride) {
        return false;
    }
    const int64_t active_experts = (a->total_cols < a->n_experts) ? a->total_cols : a->n_experts;
    const int64_t worst_blocks =
        gemm_q_ampere::ceil_div_i64(a->n, 64) *
        (gemm_q_ampere::ceil_div_i64(a->total_cols, 16) + active_experts);
    if (worst_blocks >= kGridLimit) {
        return false;
    }
    if (a->y_scale != nullptr && a->type != INFERENCE_CUDA_TYPE_NVFP4) {
        return false;
    }
    if (a->table_bytes != spec.table_bytes || (a->table_bytes != 0u && a->table == nullptr) ||
        (a->table_bytes == 0u && a->table != nullptr)) {
        return false;
    }
    if (!aligned_to(a->w, 16u) || !aligned_to(a->y, 16u) ||
        !aligned_to(a->ids_dst, 4u) || !aligned_to(a->expert_bounds, 4u) ||
        !aligned_to(a->dst, 4u)) {
        return false;
    }
    if (a->y_scale != nullptr && !aligned_to(a->y_scale, 4u)) {
        return false;
    }

    const size_t w_bytes =
        static_cast<size_t>(a->n_experts - 1) * a->expert_stride + one_expert_bytes;
    const size_t y_bytes = grouped_act_bytes_unchecked(a->k, a->total_cols);
    const size_t ids_bytes = static_cast<size_t>(a->total_cols) * sizeof(int);
    const size_t bounds_bytes = (static_cast<size_t>(a->n_experts) + 1u) * sizeof(int);
    const size_t dst_bytes =
        (static_cast<size_t>(a->total_cols - 1) * static_cast<size_t>(a->ld) +
         static_cast<size_t>(a->col_off) + static_cast<size_t>(a->n)) * sizeof(float);

    if (!apart(a->dst, dst_bytes, a->w, w_bytes) ||
        !apart(a->dst, dst_bytes, a->y, y_bytes) ||
        !apart(a->dst, dst_bytes, a->ids_dst, ids_bytes) ||
        !apart(a->dst, dst_bytes, a->expert_bounds, bounds_bytes)) {
        return false;
    }
    if (a->y_scale != nullptr) {
        const size_t ys_bytes = static_cast<size_t>(a->total_cols) * sizeof(float);
        if (!apart(a->dst, dst_bytes, a->y_scale, ys_bytes)) {
            return false;
        }
    }
    return true;
}

struct DeviceInfo {
    int device = 0;
    int cc_major = 0;
};

cudaError_t query_device_info(DeviceInfo *out) {
    cudaError_t err = cudaGetDevice(&out->device);
    if (err != cudaSuccess) return err;
    return cudaDeviceGetAttribute(&out->cc_major, cudaDevAttrComputeCapabilityMajor, out->device);
}

}  // namespace

extern "C" size_t inference_cuda_gemm_q_grouped_act_bytes(int k, int total_cols) {
    if (k < kKActGrid || k > kKMax || (k % kKActGrid) != 0 || total_cols < 1 || total_cols > kColsMax) {
        return 0u;
    }
    return grouped_act_bytes_unchecked(k, total_cols);
}

extern "C" int inference_cuda_gemm_q_build_ids(const inference_cuda_gemm_q_build_ids_args *args,
                                               void *stream, int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (!valid_build_ids(args)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        Failure failure;
        const cudaStream_t s = static_cast<cudaStream_t>(stream);
        const unsigned guard_blocks =
            static_cast<unsigned>((args->m + kGuardThreads - 1) / kGuardThreads);
        gemm_q_ids_guard_kernel<<<guard_blocks, static_cast<unsigned>(kGuardThreads), 0, s>>>(
            args->ids, args->weights, args->ids_g, args->ids_src1, args->status,
            args->n_experts, args->m, args->top_k);
        failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
        if (failure.ok()) {
            const size_t smem = static_cast<size_t>(args->m) * sizeof(uint32_t);
            gemm_q_build_ids_kernel<<<static_cast<unsigned>(args->n_experts), 32u, smem, s>>>(
                args->ids_g, args->ids_src1, args->ids_dst, args->expert_bounds,
                args->n_experts, args->m, args->top_k);
            failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
        }
        report_stage(out_stage, failure.stage);
        return static_cast<int>(failure.err);
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

extern "C" int inference_cuda_gemm_q_zero_inactive(
        const inference_cuda_gemm_q_zero_inactive_args *args, void *stream, int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (!valid_zero_inactive(args)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        Failure failure;
        gemm_q_zero_inactive_kernel<<<static_cast<unsigned>(args->total_cols), 256u, 0,
                                      static_cast<cudaStream_t>(stream)>>>(
            args->ids_g, reinterpret_cast<float *>(args->dst),
            args->total_cols, args->rows, args->ld);
        failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
        report_stage(out_stage, failure.stage);
        return static_cast<int>(failure.err);
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

extern "C" int inference_cuda_gemm_q_quantize_gather(
        const inference_cuda_gemm_q_quantize_gather_args *args, void *stream, int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (!valid_quantize_gather(args)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        Failure failure;
        int device = 0;
        failure.record(cudaGetDevice(&device), INFERENCE_CUDA_STAGE_LAUNCH);
        if (failure.ok()) {
            static std::atomic<uint64_t> done_mask{0ULL};
            /* Keep MaxShared carveout matching GEMM kernels to avoid L1/SMEM carveout-switch stalls. */
            failure.record(
                gemm_q_ampere::ensure_kernel_attrs(gemm_q_quantize_gather_kernel, 0u, device, done_mask),
                INFERENCE_CUDA_STAGE_LAUNCH);
        }
        if (failure.ok()) {
            const int cols_pad = gemm_q_ampere::pad16(args->total_cols);
            const int k_pad = gemm_q_ampere::pad128(args->k);
            const size_t qs_bytes = static_cast<size_t>(k_pad) * static_cast<size_t>(args->total_cols);
            int8_t *x_qs = reinterpret_cast<int8_t *>(args->y);
            float *x_ds = reinterpret_cast<float *>(reinterpret_cast<uint8_t *>(args->y) + qs_bytes);
            const dim3 grid(static_cast<unsigned>(cols_pad),
                            static_cast<unsigned>((k_pad + 511) / 512), 1u);
            gemm_q_quantize_gather_kernel<<<grid, 128u, 0, static_cast<cudaStream_t>(stream)>>>(
                reinterpret_cast<const float *>(args->x), args->ids_dst, x_qs, x_ds,
                args->k, args->row_stride, args->total_cols, cols_pad, args->x_div, args->src_rows);
            failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
        }
        report_stage(out_stage, failure.stage);
        return static_cast<int>(failure.err);
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

extern "C" int inference_cuda_gemm_q_mmid(const inference_cuda_gemm_q_mmid_args *args,
                                          void *stream, int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        const WeightSpec spec = (args != nullptr) ? weight_spec(args->type) : WeightSpec{0, 0, 0, 0u};
        if (!valid_mmid(args, spec)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        Failure failure;
        DeviceInfo dev;
        failure.record(query_device_info(&dev), INFERENCE_CUDA_STAGE_LAUNCH);
        if (failure.ok() && dev.cc_major < 8) {
            failure.record(cudaErrorNotSupported, INFERENCE_CUDA_STAGE_LAUNCH);
        }
        if (failure.ok()) {
            const size_t qs_bytes = static_cast<size_t>(gemm_q_ampere::pad128(args->k)) *
                                    static_cast<size_t>(args->total_cols);
            const int8_t *x_qs = reinterpret_cast<const int8_t *>(args->y);
            const float *x_ds = reinterpret_cast<const float *>(
                reinterpret_cast<const uint8_t *>(args->y) + qs_bytes);
            float *dst_base = reinterpret_cast<float *>(args->dst) + args->col_off;
            const cudaStream_t s = static_cast<cudaStream_t>(stream);
            cudaError_t err = cudaErrorInvalidValue;

            switch (args->type) {
            case INFERENCE_CUDA_TYPE_Q4_K:
                err = gemm_q_ampere::launch_q4k_mmid<false>(
                    args->w, x_qs, x_ds, args->ids_dst, args->expert_bounds, dst_base,
                    args->expert_stride, args->n, args->k, args->n_experts, args->total_cols,
                    args->m, args->ld, dev.device, s);
                break;
            case INFERENCE_CUDA_TYPE_Q5_K:
                err = gemm_q_ampere::launch_q4k_mmid<true>(
                    args->w, x_qs, x_ds, args->ids_dst, args->expert_bounds, dst_base,
                    args->expert_stride, args->n, args->k, args->n_experts, args->total_cols,
                    args->m, args->ld, dev.device, s);
                break;
            case INFERENCE_CUDA_TYPE_Q8_0:
                err = gemm_q_ampere::launch_typed_mmid<gemm_q_ampere::WeightType::Q8_0>(
                    args->w, x_qs, x_ds, args->ids_dst, args->expert_bounds, dst_base, nullptr,
                    args->expert_stride, args->n, args->k, args->n_experts, args->total_cols,
                    args->m, args->ld, dev.device, s);
                break;
            case INFERENCE_CUDA_TYPE_Q5_0:
                err = gemm_q_ampere::launch_typed_mmid<gemm_q_ampere::WeightType::Q5_0>(
                    args->w, x_qs, x_ds, args->ids_dst, args->expert_bounds, dst_base, nullptr,
                    args->expert_stride, args->n, args->k, args->n_experts, args->total_cols,
                    args->m, args->ld, dev.device, s);
                break;
            case INFERENCE_CUDA_TYPE_Q6_K:
                err = gemm_q_ampere::launch_typed_mmid<gemm_q_ampere::WeightType::Q6_K>(
                    args->w, x_qs, x_ds, args->ids_dst, args->expert_bounds, dst_base, nullptr,
                    args->expert_stride, args->n, args->k, args->n_experts, args->total_cols,
                    args->m, args->ld, dev.device, s);
                break;
            case INFERENCE_CUDA_TYPE_NVFP4:
                err = gemm_q_ampere::launch_typed_mmid<gemm_q_ampere::WeightType::NVFP4>(
                    args->w, x_qs, x_ds, args->ids_dst, args->expert_bounds, dst_base, args->y_scale,
                    args->expert_stride, args->n, args->k, args->n_experts, args->total_cols,
                    args->m, args->ld, dev.device, s);
                break;
            case gguf::kIq2Xxs:
                err = gemm_q_ampere::launch_codebook_mmid<gguf::Iq2Xxs>(
                    args->w, x_qs, x_ds, args->ids_dst, args->expert_bounds, dst_base,
                    args->table, args->table_bytes, args->expert_stride, args->n, args->k,
                    args->n_experts, args->total_cols, args->m, args->ld, dev.device, s);
                break;
            case gguf::kIq2Xs:
                err = gemm_q_ampere::launch_codebook_mmid<gguf::Iq2Xs>(
                    args->w, x_qs, x_ds, args->ids_dst, args->expert_bounds, dst_base,
                    args->table, args->table_bytes, args->expert_stride, args->n, args->k,
                    args->n_experts, args->total_cols, args->m, args->ld, dev.device, s);
                break;
            case gguf::kIq3Xxs:
                err = gemm_q_ampere::launch_codebook_mmid<gguf::Iq3Xxs>(
                    args->w, x_qs, x_ds, args->ids_dst, args->expert_bounds, dst_base,
                    args->table, args->table_bytes, args->expert_stride, args->n, args->k,
                    args->n_experts, args->total_cols, args->m, args->ld, dev.device, s);
                break;
            case gguf::kIq3S:
                err = gemm_q_ampere::launch_codebook_mmid<gguf::Iq3S>(
                    args->w, x_qs, x_ds, args->ids_dst, args->expert_bounds, dst_base,
                    args->table, args->table_bytes, args->expert_stride, args->n, args->k,
                    args->n_experts, args->total_cols, args->m, args->ld, dev.device, s);
                break;
            case gguf::kIq2S:
                err = gemm_q_ampere::launch_codebook_mmid<gguf::Iq2S>(
                    args->w, x_qs, x_ds, args->ids_dst, args->expert_bounds, dst_base,
                    args->table, args->table_bytes, args->expert_stride, args->n, args->k,
                    args->n_experts, args->total_cols, args->m, args->ld, dev.device, s);
                break;
            case gguf::kIq4Xs:
                err = gemm_q_ampere::launch_codebook_mmid<gguf::Iq4Xs>(
                    args->w, x_qs, x_ds, args->ids_dst, args->expert_bounds, dst_base,
                    args->table, args->table_bytes, args->expert_stride, args->n, args->k,
                    args->n_experts, args->total_cols, args->m, args->ld, dev.device, s);
                break;
            case gguf::kIq4Nl:
                err = gemm_q_ampere::launch_codebook_mmid<gguf::Iq4Nl>(
                    args->w, x_qs, x_ds, args->ids_dst, args->expert_bounds, dst_base,
                    args->table, args->table_bytes, args->expert_stride, args->n, args->k,
                    args->n_experts, args->total_cols, args->m, args->ld, dev.device, s);
                break;
            case gguf::kQ2_0:
                err = gemm_q_ampere::launch_codebook_mmid<gguf::Q2_0>(
                    args->w, x_qs, x_ds, args->ids_dst, args->expert_bounds, dst_base,
                    args->table, args->table_bytes, args->expert_stride, args->n, args->k,
                    args->n_experts, args->total_cols, args->m, args->ld, dev.device, s);
                break;
            case gguf::kQ4_0:
                err = gemm_q_ampere::launch_codebook_mmid<gguf::Q4_0>(
                    args->w, x_qs, x_ds, args->ids_dst, args->expert_bounds, dst_base,
                    args->table, args->table_bytes, args->expert_stride, args->n, args->k,
                    args->n_experts, args->total_cols, args->m, args->ld, dev.device, s);
                break;
            case gguf::kQ2K:
                err = gemm_q_ampere::launch_codebook_mmid<gguf::Q2K>(
                    args->w, x_qs, x_ds, args->ids_dst, args->expert_bounds, dst_base,
                    args->table, args->table_bytes, args->expert_stride, args->n, args->k,
                    args->n_experts, args->total_cols, args->m, args->ld, dev.device, s);
                break;
            case gguf::kQ3K:
                err = gemm_q_ampere::launch_codebook_mmid<gguf::Q3K>(
                    args->w, x_qs, x_ds, args->ids_dst, args->expert_bounds, dst_base,
                    args->table, args->table_bytes, args->expert_stride, args->n, args->k,
                    args->n_experts, args->total_cols, args->m, args->ld, dev.device, s);
                break;
            case gguf::kMxfp4:
                err = gemm_q_ampere::launch_codebook_mmid<gguf::Mxfp4>(
                    args->w, x_qs, x_ds, args->ids_dst, args->expert_bounds, dst_base,
                    args->table, args->table_bytes, args->expert_stride, args->n, args->k,
                    args->n_experts, args->total_cols, args->m, args->ld, dev.device, s);
                break;
            case gguf::kIq1S:
                err = gemm_q_ampere::launch_codebook_mmid<gguf::Iq1S>(
                    args->w, x_qs, x_ds, args->ids_dst, args->expert_bounds, dst_base,
                    args->table, args->table_bytes, args->expert_stride, args->n, args->k,
                    args->n_experts, args->total_cols, args->m, args->ld, dev.device, s);
                break;
            case gguf::kIq1M:
                err = gemm_q_ampere::launch_codebook_mmid<gguf::Iq1M>(
                    args->w, x_qs, x_ds, args->ids_dst, args->expert_bounds, dst_base,
                    args->table, args->table_bytes, args->expert_stride, args->n, args->k,
                    args->n_experts, args->total_cols, args->m, args->ld, dev.device, s);
                break;
            default:
                return INFERENCE_CUDA_INVALID_ARGUMENT;
            }
            failure.record(err, INFERENCE_CUDA_STAGE_LAUNCH);
        }
        report_stage(out_stage, failure.stage);
        return static_cast<int>(failure.err);
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

extern "C" int inference_cuda_gemm_q_codebook_mmid_tile(
        int type, int rows, int n_experts, int total_cols, int m, int device) {
    try {
        if (rows <= 0 || n_experts <= 0 || total_cols <= 0 || m <= 0) {
            return INFERENCE_CUDA_GEMM_Q_CB_TILE_INVALID;
        }
        if (device < 0 && cudaGetDevice(&device) != cudaSuccess) {
            return INFERENCE_CUDA_GEMM_Q_CB_TILE_INVALID;
        }
        const bool compact = gemm_q_ampere::gemm_q_codebook_compact_enabled(device);
        switch (type) {
        case gguf::kIq2Xxs:
            return static_cast<int>(gemm_q_ampere::cb_select_mmid_tile<gguf::Iq2Xxs>(
                rows, n_experts, total_cols, m, compact));
        case gguf::kIq2Xs:
            return static_cast<int>(gemm_q_ampere::cb_select_mmid_tile<gguf::Iq2Xs>(
                rows, n_experts, total_cols, m, compact));
        case gguf::kIq3Xxs:
            return static_cast<int>(gemm_q_ampere::cb_select_mmid_tile<gguf::Iq3Xxs>(
                rows, n_experts, total_cols, m, compact));
        case gguf::kIq3S:
            return static_cast<int>(gemm_q_ampere::cb_select_mmid_tile<gguf::Iq3S>(
                rows, n_experts, total_cols, m, compact));
        case gguf::kIq2S:
            return static_cast<int>(gemm_q_ampere::cb_select_mmid_tile<gguf::Iq2S>(
                rows, n_experts, total_cols, m, compact));
        case gguf::kIq4Xs:
            return static_cast<int>(gemm_q_ampere::cb_select_mmid_tile<gguf::Iq4Xs>(
                rows, n_experts, total_cols, m, compact));
        case gguf::kIq4Nl:
            return static_cast<int>(gemm_q_ampere::cb_select_mmid_tile<gguf::Iq4Nl>(
                rows, n_experts, total_cols, m, compact));
        case gguf::kQ2_0:
            return static_cast<int>(gemm_q_ampere::cb_select_mmid_tile<gguf::Q2_0>(
                rows, n_experts, total_cols, m, compact));
        case gguf::kQ4_0:
            return static_cast<int>(gemm_q_ampere::cb_select_mmid_tile<gguf::Q4_0>(
                rows, n_experts, total_cols, m, compact));
        case gguf::kQ2K:
            return static_cast<int>(gemm_q_ampere::cb_select_mmid_tile<gguf::Q2K>(
                rows, n_experts, total_cols, m, compact));
        case gguf::kQ3K:
            return static_cast<int>(gemm_q_ampere::cb_select_mmid_tile<gguf::Q3K>(
                rows, n_experts, total_cols, m, compact));
        case gguf::kMxfp4:
            return static_cast<int>(gemm_q_ampere::cb_select_mmid_tile<gguf::Mxfp4>(
                rows, n_experts, total_cols, m, compact));
        case gguf::kIq1S:
            return static_cast<int>(gemm_q_ampere::cb_select_mmid_tile<gguf::Iq1S>(
                rows, n_experts, total_cols, m, compact));
        case gguf::kIq1M:
            return static_cast<int>(gemm_q_ampere::cb_select_mmid_tile<gguf::Iq1M>(
                rows, n_experts, total_cols, m, compact));
        default:
            return INFERENCE_CUDA_GEMM_Q_CB_TILE_INVALID;
        }
    } catch (...) {
        return INFERENCE_CUDA_GEMM_Q_CB_TILE_INVALID;
    }
}
