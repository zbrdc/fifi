/*
 * Pre-Ampere (sm_70 / sm_72 / sm_75) WMMA FP16-to-FP32 Tensor Core prefill GEMM
 * for dense BF16 and F16 weights with FP32 activations and FP32 accumulation.
 *
 * Included by native/resident/dense_gemv.cu behind the
 * INFERENCE_CUDA_DENSE_GEMV_FP_WMMA flag (FIFI_CUDA_GEMM_FP_WMMA, opt-in
 * default-off via crate::env_switch::eval_scoped_switch). Computes:
 *   y[t * ld_y + r] = sum_{c=0..cols-1} w[r * cols + c] * x[t * ld_x + c]
 *
 * Uses nvcuda::wmma 16x16x16 half inputs with float accumulators and +8-half
 * shared-memory row padding (BM=64, BK=64, BN=32 for m <= 32 else BN=64):
 *   - F16 weights copy directly as 16-byte uint4 loads.
 *   - BF16 weights widen via __bfloat162float and saturate to finite FP16
 *     (exact for all |w| in [2^-14 (~6.104e-5), 65504]; no sm_80-only BF16 intrinsics).
 *   - FP32 activations saturate to finite FP16 via to_half_saturated so values
 *     above 65504 clamp cleanly without producing Inf/NaN.
 *   - Zero __constant__ tables and zero global weight staging.
 */
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <type_traits>

namespace gemm_fp_wmma {

constexpr int kBM = 64;
constexpr int kBK = 64;
constexpr int kThreads = 256;
constexpr int kAStride = kBK + 8;
constexpr int kBStride = kBK + 8;

/* Saturate out-of-range and +-Inf floats to largest finite FP16; preserve NaN. */
__device__ __forceinline__ __half to_half_saturated(float v) {
    return __float2half(v > 65504.0f ? 65504.0f : (v < -65504.0f ? -65504.0f : v));
}

__device__ __forceinline__ uint32_t pack_half2_sat(float lo, float hi) {
    const __half2 h2 = __halves2half2(to_half_saturated(lo), to_half_saturated(hi));
    uint32_t bits = 0u;
    std::memcpy(&bits, &h2, sizeof(bits));
    return bits;
}

template <typename W, int BN>
__global__ void __launch_bounds__(kThreads, 2)
gemm_fp_wmma_kernel(
        const W *__restrict__ w,
        const float *__restrict__ x,
        float *__restrict__ y,
        int rows, int cols, int m, int ld_x, int ld_y) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    static_assert(BN == 32 || BN == 64, "BN must be 32 or 64");
    static_assert(std::is_same_v<W, __half> || std::is_same_v<W, __nv_bfloat16>,
                  "W must be __half or __nv_bfloat16");
    static_assert(kBM * BN * sizeof(float) <= (kBM + BN) * kAStride * sizeof(__half),
                  "epilogue output tile exceeds shared memory");
    static_assert(kBStride == kAStride, "b tile offset assumes matching row strides");

    constexpr int kFrags = BN / 32;
    __shared__ __align__(128) __half smem[(kBM + BN) * kAStride];
    __half *a = smem;
    __half *b = smem + kBM * kAStride;

    const int tx = static_cast<int>(threadIdx.x);
    const int warp = tx >> 5;
    const int warp_r = warp & 3;
    const int warp_c = warp >> 2;

    const int tile_m = static_cast<int>(blockIdx.x) * kBM;
    const int tile_n = static_cast<int>(blockIdx.y) * BN;
    if (tile_m >= rows || tile_n >= m) {
        return;
    }

    nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> acc[kFrags];
#pragma unroll
    for (int f = 0; f < kFrags; ++f) {
        nvcuda::wmma::fill_fragment(acc[f], 0.0f);
    }

    for (int k_base = 0; k_base < cols; k_base += kBK) {
        constexpr int kAChunks = kBM * (kBK / 8);
#pragma unroll
        for (int idx = tx; idx < kAChunks; idx += kThreads) {
            const int r = idx >> 3;
            const int c8 = idx & 7;
            const int grow = tile_m + r;
            const int gk = k_base + c8 * 8;
            uint4 packed = make_uint4(0u, 0u, 0u, 0u);
            if (grow < rows && gk < cols) {
                const uint4 raw = __ldg(reinterpret_cast<const uint4 *>(
                    w + static_cast<size_t>(grow) * cols + gk));
                if constexpr (std::is_same_v<W, __half>) {
                    packed = raw;
                } else {
                    __nv_bfloat16 e[8];
                    std::memcpy(e, &raw, sizeof(raw));
                    packed.x = pack_half2_sat(__bfloat162float(e[0]), __bfloat162float(e[1]));
                    packed.y = pack_half2_sat(__bfloat162float(e[2]), __bfloat162float(e[3]));
                    packed.z = pack_half2_sat(__bfloat162float(e[4]), __bfloat162float(e[5]));
                    packed.w = pack_half2_sat(__bfloat162float(e[6]), __bfloat162float(e[7]));
                }
            }
            *reinterpret_cast<uint4 *>(a + r * kAStride + c8 * 8) = packed;
        }

        constexpr int kBChunks = BN * (kBK / 4);
#pragma unroll
        for (int idx = tx; idx < kBChunks; idx += kThreads) {
            const int col_in = idx >> 4;
            const int c4 = idx & 15;
            const int gcol = tile_n + col_in;
            const int gk = k_base + c4 * 4;
            uint2 packed = make_uint2(0u, 0u);
            if (gcol < m && gk < cols) {
                const float4 v = __ldg(reinterpret_cast<const float4 *>(
                    x + static_cast<size_t>(gcol) * ld_x + gk));
                packed.x = pack_half2_sat(v.x, v.y);
                packed.y = pack_half2_sat(v.z, v.w);
            }
            *reinterpret_cast<uint2 *>(b + col_in * kBStride + c4 * 4) = packed;
        }

        __syncthreads();

#pragma unroll
        for (int kk = 0; kk < kBK / 16; ++kk) {
            nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __half,
                                   nvcuda::wmma::row_major>
                fa;
            nvcuda::wmma::load_matrix_sync(fa, a + warp_r * 16 * kAStride + kk * 16, kAStride);
#pragma unroll
            for (int f = 0; f < kFrags; ++f) {
                nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __half,
                                       nvcuda::wmma::col_major>
                    fb;
                nvcuda::wmma::load_matrix_sync(
                    fb, b + (warp_c * (BN / 2) + f * 16) * kBStride + kk * 16, kBStride);
                nvcuda::wmma::mma_sync(acc[f], fa, fb, acc[f]);
            }
        }

        __syncthreads();
    }

    float *tile_out = reinterpret_cast<float *>(smem);
#pragma unroll
    for (int f = 0; f < kFrags; ++f) {
        nvcuda::wmma::store_matrix_sync(
            tile_out + (warp_c * (BN / 2) + f * 16) * kBM + warp_r * 16,
            acc[f], kBM, nvcuda::wmma::mem_col_major);
    }
    __syncthreads();

    for (int idx = tx; idx < kBM * BN; idx += kThreads) {
        const int lr = idx & (kBM - 1);
        const int lc = idx >> 6;
        const int gr = tile_m + lr;
        const int gc = tile_n + lc;
        if (gr < rows && gc < m) {
            y[static_cast<size_t>(gc) * ld_y + gr] = tile_out[idx];
        }
    }
#else
    (void)w;
    (void)x;
    (void)y;
    (void)rows;
    (void)cols;
    (void)m;
    (void)ld_x;
    (void)ld_y;
#endif
}

/* Device supports Tensor Core WMMA FP16->FP32 (major >= 7). Production Rust
 * dispatch restricts FIFI_CUDA_GEMM_FP_WMMA to major == 7 while keeping
 * major >= 7 here so tests and sanitizers can also exercise the kernel on
 * newer GPUs. */
inline bool current_device_supports_fp_wmma() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        return false;
    }
    static std::atomic<uint64_t> checked_mask{0ULL};
    static std::atomic<uint64_t> wmma_mask{0ULL};
    const uint64_t bit = 1ULL << static_cast<unsigned>(dev);
    if ((checked_mask.load(std::memory_order_acquire) & bit) != 0ULL) {
        return (wmma_mask.load(std::memory_order_relaxed) & bit) != 0ULL;
    }
    int major = 0;
    const bool ok =
        (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess) &&
        (major >= 7);
    if (ok) {
        wmma_mask.fetch_or(bit, std::memory_order_relaxed);
    }
    checked_mask.fetch_or(bit, std::memory_order_release);
    return ok;
}

template <typename W>
inline bool try_launch_fp_wmma(
        const void *w, const void *x, void *y,
        int rows, int cols, int m, int ld_x, int ld_y,
        cudaStream_t stream, cudaError_t *out_err) {
    if (m < 16 || cols < 16 || (cols % 16) != 0) {
        return false;
    }
    if ((reinterpret_cast<uintptr_t>(w) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(x) & 15u) != 0u ||
        (ld_x & 3) != 0) {
        return false;
    }
    if (!current_device_supports_fp_wmma()) {
        return false;
    }
    const W *wp = static_cast<const W *>(w);
    const float *xp = static_cast<const float *>(x);
    float *yp = static_cast<float *>(y);
    if (m <= 32) {
        const dim3 grid(static_cast<unsigned>((rows + kBM - 1) / kBM), 1u);
        gemm_fp_wmma_kernel<W, 32><<<grid, kThreads, 0, stream>>>(
            wp, xp, yp, rows, cols, m, ld_x, ld_y);
    } else {
        const dim3 grid(static_cast<unsigned>((rows + kBM - 1) / kBM),
                        static_cast<unsigned>((m + 63) / 64));
        gemm_fp_wmma_kernel<W, 64><<<grid, kThreads, 0, stream>>>(
            wp, xp, yp, rows, cols, m, ld_x, ld_y);
    }
    *out_err = cudaGetLastError();
    return true;
}

}  // namespace gemm_fp_wmma
