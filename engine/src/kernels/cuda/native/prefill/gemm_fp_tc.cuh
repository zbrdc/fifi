/*
 * Ampere sm_80+ TF32 Tensor Core prefill GEMM for dense floating-point weights
 * (F32, BF16, F16) with FP32 activations and FP32 accumulation.
 *
 * Included by native/resident/dense_gemv.cu behind the
 * INFERENCE_CUDA_DENSE_GEMV_FP_TC flag (FIFI_CUDA_GEMM_FP_TC, fail-safe default
 * on via crate::env_switch::env_allows_default_on; 0/off/false/malformed rolls
 * back to SIMT FP32). Computes:
 *   y[t * ld_y + r] = sum_{c=0..cols-1} w[r * cols + c] * x[t * ld_x + c]
 *
 * Uses mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 with double-buffered
 * BK=32 swizzled shared memory, cp.async.cg.16, and ldmatrix.m8n8.{x4,x2}:
 *   - BF16 (7 mantissa bits) and F16 (10 mantissa bits) weights convert
 *     bit-exactly to TF32 (10 mantissa bits) when widened to FP32.
 *   - F32 weights and FP32 activations round to nearest TF32 via cvt.rna.tf32.f32.
 *   - Three zero-scratch deterministic tile configs cover tall-thin, medium,
 *     and low-rank shapes (e.g., Inkling F32 controllers 64x4608 / 2304x64 and
 *     BF16 attn_rel 384x2304) with high SM occupancy and no constant tables.
 */
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <type_traits>

#include "prefill/gemm_q_common.cuh"

namespace gemm_fp_tc {

using gemm_q_ampere::cp_async_cg_16;
using gemm_q_ampere::cp_async_commit;
using gemm_q_ampere::cp_async_wait;
using gemm_q_ampere::f32_to_tf32;
using gemm_q_ampere::ldmatrix_x2;
using gemm_q_ampere::ldmatrix_x4;
using gemm_q_ampere::mma_m16n8k8_tf32_acc;

constexpr int kBk = 32;

__device__ __forceinline__ int swiz_chunk(int row, int chunk) {
    return chunk ^ (row & 7);
}

__device__ __forceinline__ uint32_t tf32_from_f32_bits(uint32_t bits) {
    return f32_to_tf32(__uint_as_float(bits));
}

template <typename W>
__device__ __forceinline__ float widen_fp(W v);

template <>
__device__ __forceinline__ float widen_fp<__nv_bfloat16>(__nv_bfloat16 v) {
    return __bfloat162float(v);
}

template <>
__device__ __forceinline__ float widen_fp<__half>(__half v) {
    return __half2float(v);
}

template <int BN, int THREADS>
__device__ __forceinline__ void issue_x_tile(
        uint32_t *s_b, const float *__restrict__ x,
        int tile_n, int k_base, int m, int cols, int ld_x, int tx) {
    constexpr int CHUNKS = BN * 8;
#pragma unroll
    for (int idx = tx; idx < CHUNKS; idx += THREADS) {
        const int r = idx >> 3;
        const int c = idx & 7;
        const int gcol = tile_n + r;
        const int gk = k_base + c * 4;
        const bool pred = (gcol < m) && (gk < cols);
        const void *src = pred ? static_cast<const void *>(x + static_cast<size_t>(gcol) * ld_x + gk)
                               : static_cast<const void *>(x);
        cp_async_cg_16(s_b + r * kBk + swiz_chunk(r, c) * 4, src, pred);
    }
}

template <typename W, int BM, int THREADS>
__device__ __forceinline__ void load_w_tile(
        uint32_t *s_a, const W *__restrict__ w,
        int tile_m, int k_base, int rows, int cols, int tx) {
    if constexpr (std::is_same_v<W, float>) {
        constexpr int CHUNKS = BM * 8;
#pragma unroll
        for (int idx = tx; idx < CHUNKS; idx += THREADS) {
            const int r = idx >> 3;
            const int c = idx & 7;
            const int grow = tile_m + r;
            const int gk = k_base + c * 4;
            const bool pred = (grow < rows) && (gk < cols);
            const void *src = pred ? static_cast<const void *>(w + static_cast<size_t>(grow) * cols + gk)
                                   : static_cast<const void *>(w);
            cp_async_cg_16(s_a + r * kBk + swiz_chunk(r, c) * 4, src, pred);
        }
    } else {
        /* BF16 / F16: each 16B load holds 8 elements; widening to FP32 yields exact TF32 bits. */
        constexpr int LOADS = BM * 4;
#pragma unroll
        for (int idx = tx; idx < LOADS; idx += THREADS) {
            const int r = idx >> 2;
            const int c8 = idx & 3;
            const int grow = tile_m + r;
            const int gk = k_base + c8 * 8;
            uint4 lo = make_uint4(0u, 0u, 0u, 0u);
            uint4 hi = make_uint4(0u, 0u, 0u, 0u);
            if (grow < rows && gk < cols) {
                const uint4 raw = __ldg(reinterpret_cast<const uint4 *>(
                    w + static_cast<size_t>(grow) * cols + gk));
                const W *e = reinterpret_cast<const W *>(&raw);
                lo.x = __float_as_uint(widen_fp(e[0]));
                lo.y = __float_as_uint(widen_fp(e[1]));
                lo.z = __float_as_uint(widen_fp(e[2]));
                lo.w = __float_as_uint(widen_fp(e[3]));
                hi.x = __float_as_uint(widen_fp(e[4]));
                hi.y = __float_as_uint(widen_fp(e[5]));
                hi.z = __float_as_uint(widen_fp(e[6]));
                hi.w = __float_as_uint(widen_fp(e[7]));
            }
            *reinterpret_cast<uint4 *>(s_a + r * kBk + swiz_chunk(r, 2 * c8) * 4) = lo;
            *reinterpret_cast<uint4 *>(s_a + r * kBk + swiz_chunk(r, 2 * c8 + 1) * 4) = hi;
        }
    }
}

template <typename W, int BM, int BN, int WARPS_M, int WARPS_N, int MIN_BLOCKS>
__global__ void __launch_bounds__(WARPS_M * WARPS_N * 32, MIN_BLOCKS)
gemm_fp_tf32_kernel(
        const W *__restrict__ w,
        const float *__restrict__ x,
        float *__restrict__ y,
        int rows, int cols, int m, int ld_x, int ld_y) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int THREADS    = WARPS_M * WARPS_N * 32;
    constexpr int WM         = BM / WARPS_M;
    constexpr int WN         = BN / WARPS_N;
    constexpr int M_TILES    = WM / 16;
    constexpr int N_TILES    = WN / 8;
    constexpr int A_STAGE    = BM * kBk;
    constexpr int B_STAGE    = BN * kBk;
    constexpr int EPI_STRIDE = BM + 4;
    static_assert(WM % 16 == 0 && WN % 8 == 0, "tile must divide MMA shape");
    static_assert(BN * EPI_STRIDE <= 2 * (A_STAGE + B_STAGE), "epilogue exceeds main SMEM");

    __shared__ __align__(128) uint32_t smem[2 * (A_STAGE + B_STAGE)];
    uint32_t *s_a0 = smem;
    uint32_t *s_a1 = smem + A_STAGE;
    uint32_t *s_b0 = smem + 2 * A_STAGE;
    uint32_t *s_b1 = s_b0 + B_STAGE;

    const int tx         = static_cast<int>(threadIdx.x);
    const int warp_id    = tx >> 5;
    const int tid        = tx & 31;
    const int warp_m     = warp_id / WARPS_N;
    const int warp_n     = warp_id % WARPS_N;
    const int group_id   = tid >> 2;
    const int tid_in_grp = tid & 3;

    const int tile_m = static_cast<int>(blockIdx.x) * BM;
    const int tile_n = static_cast<int>(blockIdx.y) * BN;
    if (tile_m >= rows || tile_n >= m) return;

    const int n_steps = (cols + kBk - 1) / kBk;

    float acc[M_TILES][N_TILES][4];
#pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi) {
#pragma unroll
        for (int ni = 0; ni < N_TILES; ++ni) {
            acc[mi][ni][0] = 0.0f;
            acc[mi][ni][1] = 0.0f;
            acc[mi][ni][2] = 0.0f;
            acc[mi][ni][3] = 0.0f;
        }
    }

    auto sa_ptr = [&](int stage) -> uint32_t * { return (stage == 0) ? s_a0 : s_a1; };
    auto sb_ptr = [&](int stage) -> uint32_t * { return (stage == 0) ? s_b0 : s_b1; };

    /* Stage 0 prologue. */
    issue_x_tile<BN, THREADS>(sb_ptr(0), x, tile_n, 0, m, cols, ld_x, tx);
    load_w_tile<W, BM, THREADS>(sa_ptr(0), w, tile_m, 0, rows, cols, tx);
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

    for (int step = 0; step < n_steps; ++step) {
        const int cur = step & 1;
        const int nxt = cur ^ 1;
        const bool has_next = (step + 1) < n_steps;

        if (has_next) {
            const int k_next = (step + 1) * kBk;
            issue_x_tile<BN, THREADS>(sb_ptr(nxt), x, tile_n, k_next, m, cols, ld_x, tx);
            load_w_tile<W, BM, THREADS>(sa_ptr(nxt), w, tile_m, k_next, rows, cols, tx);
            cp_async_commit();
        }

        const uint32_t *sa_cur = sa_ptr(cur);
        const uint32_t *sb_cur = sb_ptr(cur);

#pragma unroll
        for (int ki = 0; ki < 4; ++ki) {
            uint32_t a_frag[M_TILES][4];
#pragma unroll
            for (int mi = 0; mi < M_TILES; ++mi) {
                const int row_a = warp_m * WM + mi * 16 + (tid & 15);
                const int ch_a = 2 * ki + (tid >> 4);
                ldmatrix_x4(a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3],
                            sa_cur + row_a * kBk + swiz_chunk(row_a, ch_a) * 4);
                if constexpr (std::is_same_v<W, float>) {
                    a_frag[mi][0] = tf32_from_f32_bits(a_frag[mi][0]);
                    a_frag[mi][1] = tf32_from_f32_bits(a_frag[mi][1]);
                    a_frag[mi][2] = tf32_from_f32_bits(a_frag[mi][2]);
                    a_frag[mi][3] = tf32_from_f32_bits(a_frag[mi][3]);
                }
            }

            uint32_t b_frag[N_TILES][2];
#pragma unroll
            for (int ni = 0; ni < N_TILES; ++ni) {
                const int row_b = warp_n * WN + ni * 8 + (tid & 7);
                const int ch_b = 2 * ki + ((tid >> 3) & 1);
                ldmatrix_x2(b_frag[ni][0], b_frag[ni][1],
                            sb_cur + row_b * kBk + swiz_chunk(row_b, ch_b) * 4);
                b_frag[ni][0] = tf32_from_f32_bits(b_frag[ni][0]);
                b_frag[ni][1] = tf32_from_f32_bits(b_frag[ni][1]);
            }

#pragma unroll
            for (int mi = 0; mi < M_TILES; ++mi) {
#pragma unroll
                for (int ni = 0; ni < N_TILES; ++ni) {
                    mma_m16n8k8_tf32_acc(
                        acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                        a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3],
                        b_frag[ni][0], b_frag[ni][1]);
                }
            }
        }

        if (has_next) {
            cp_async_wait<0>();
            __syncthreads();
        }
    }

    __syncthreads();
    float *s_out = reinterpret_cast<float *>(smem);
#pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi) {
        const int r0 = warp_m * WM + mi * 16 + group_id;
        const int r1 = r0 + 8;
#pragma unroll
        for (int ni = 0; ni < N_TILES; ++ni) {
            const int c0 = warp_n * WN + ni * 8 + 2 * tid_in_grp;
            const int c1 = c0 + 1;
            s_out[c0 * EPI_STRIDE + r0] = acc[mi][ni][0];
            s_out[c1 * EPI_STRIDE + r0] = acc[mi][ni][1];
            s_out[c0 * EPI_STRIDE + r1] = acc[mi][ni][2];
            s_out[c1 * EPI_STRIDE + r1] = acc[mi][ni][3];
        }
    }
    __syncthreads();

#pragma unroll
    for (int idx = tx; idx < BM * BN; idx += THREADS) {
        const int lr = idx % BM;
        const int lc = idx / BM;
        const int gr = tile_m + lr;
        const int gc = tile_n + lc;
        if (gr < rows && gc < m) {
            y[static_cast<size_t>(gc) * ld_y + gr] = s_out[lc * EPI_STRIDE + lr];
        }
    }
#else
    (void)w; (void)x; (void)y; (void)rows; (void)cols; (void)m; (void)ld_x; (void)ld_y;
#endif
}

inline bool current_device_is_ampere() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        return false;
    }
    static std::atomic<uint64_t> checked_mask{0ULL};
    static std::atomic<uint64_t> ampere_mask{0ULL};
    const uint64_t bit = 1ULL << static_cast<unsigned>(dev);
    if ((checked_mask.load(std::memory_order_acquire) & bit) != 0ULL) {
        return (ampere_mask.load(std::memory_order_relaxed) & bit) != 0ULL;
    }
    int major = 0;
    const bool ok = (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess)
                    && (major >= 8);
    if (ok) {
        ampere_mask.fetch_or(bit, std::memory_order_relaxed);
    }
    checked_mask.fetch_or(bit, std::memory_order_release);
    return ok;
}

template <typename W>
inline bool try_launch_fp_tc(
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
    if (!current_device_is_ampere()) {
        return false;
    }
    const W *wp = static_cast<const W *>(w);
    const float *xp = static_cast<const float *>(x);
    float *yp = static_cast<float *>(y);
    if (rows <= 64) {
        const dim3 grid(static_cast<unsigned>((rows + 15) / 16),
                        static_cast<unsigned>((m + 31) / 32));
        gemm_fp_tf32_kernel<W, 16, 32, 1, 4, 4><<<grid, 128u, 0, stream>>>(
            wp, xp, yp, rows, cols, m, ld_x, ld_y);
    } else if (rows <= 512 && m <= 512) {
        const dim3 grid(static_cast<unsigned>((rows + 31) / 32),
                        static_cast<unsigned>((m + 63) / 64));
        gemm_fp_tf32_kernel<W, 32, 64, 2, 4, 2><<<grid, 256u, 0, stream>>>(
            wp, xp, yp, rows, cols, m, ld_x, ld_y);
    } else {
        const dim3 grid(static_cast<unsigned>((rows + 63) / 64),
                        static_cast<unsigned>((m + 63) / 64));
        gemm_fp_tf32_kernel<W, 64, 64, 4, 2, 2><<<grid, 256u, 0, stream>>>(
            wp, xp, yp, rows, cols, m, ld_x, ld_y);
    }
    *out_err = cudaGetLastError();
    return true;
}

}  // namespace gemm_fp_tc
