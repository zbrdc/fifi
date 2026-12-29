/*
 * Pre-Ampere (sm_70 / sm_72 / sm_75) Tensor Core FP16-to-FP32 prefill GEMM
 * for dense BF16 and F16 weights with FP32 activations and FP32 accumulation.
 *
 * Included by native/resident/dense_gemv.cu behind the
 * INFERENCE_CUDA_DENSE_GEMV_FP_WMMA flag (FIFI_CUDA_GEMM_FP_WMMA, opt-in
 * default-off via crate::env_switch::eval_scoped_switch). Computes:
 *   y[t * ld_y + r] = sum_{c=0..cols-1} w[r * cols + c] * x[t * ld_x + c]
 *
 * Dispatches:
 *   - Volta (sm_70 / sm_72, m > 64, rows >= 64): double-buffered 128x128x32 PTX
 *     mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 with XOR-swizzled shared
 *     memory, split prefetch, and bit-level pack_bf16x2_sat / to_half_saturated.
 *   - Otherwise (m >= 16): nvcuda::wmma 16x16x16 with +8-half shared-memory row
 *     padding (BM=64, BK=64, BN=32 for m <= 32 else BN=64):
 *     - F16 weights copy directly as 16-byte uint4 loads.
 *     - BF16 weights widen via __bfloat162float and saturate to finite FP16
 *       (exact for all |w| in [2^-14 (~6.104e-5), 65504]; no sm_80-only BF16 intrinsics).
 *     - FP32 activations saturate to finite FP16 via to_half_saturated so values
 *       above 65504 clamp cleanly without producing Inf/NaN.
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

__device__ __forceinline__ uint32_t pack_bf16x2_sat(uint32_t bf2) {
    return pack_half2_sat(__uint_as_float(bf2 << 16), __uint_as_float(bf2 & 0xffff0000u));
}

__device__ __forceinline__ int swiz_zbc(int row, int c8) {
    return c8 ^ (((row & 2) >> 1) | ((row & 8) >> 2));
}

__device__ __forceinline__ void mma_m8n8k4_f32_f16(
        float d[8], const uint32_t a[2], const uint32_t b[2]) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 700 || __CUDA_ARCH__ == 720)
    asm volatile(
        "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3, %4, %5, %6, %7}, "
        "{%8, %9}, {%10, %11}, "
        "{%0, %1, %2, %3, %4, %5, %6, %7};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
          "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
        : "r"(a[0]), "r"(a[1]), "r"(b[0]), "r"(b[1]));
#else
    (void)d;
    (void)a;
    (void)b;
#endif
}

constexpr int kM8BM = 128;
constexpr int kM8BN = 128;
constexpr int kM8BK = 32;
constexpr int kM8Threads = 256;

template <typename W>
__device__ __forceinline__ uint4 load_a_m8(
        const W *__restrict__ w, int tile_m, int r, int kb, int c8, int rows, int cols) {
    const int grow = tile_m + r;
    const int gk = kb + c8 * 8;
    uint4 packed = make_uint4(0u, 0u, 0u, 0u);
    if (grow < rows && gk < cols) {
        const uint4 raw = __ldg(reinterpret_cast<const uint4 *>(
            w + static_cast<size_t>(grow) * cols + gk));
        if constexpr (std::is_same_v<W, __half>) {
            packed = raw;
        } else {
            packed.x = pack_bf16x2_sat(raw.x);
            packed.y = pack_bf16x2_sat(raw.y);
            packed.z = pack_bf16x2_sat(raw.z);
            packed.w = pack_bf16x2_sat(raw.w);
        }
    }
    return packed;
}

__device__ __forceinline__ uint4 load_b_m8(
        const float *__restrict__ x, int tile_n, int r, int kb, int c8, int m, int cols, int ld_x) {
    const int gcol = tile_n + r;
    const int gk = kb + c8 * 8;
    uint4 packed = make_uint4(0u, 0u, 0u, 0u);
    if (gcol < m && gk < cols) {
        const float *p = x + static_cast<size_t>(gcol) * ld_x + gk;
        const float4 v0 = __ldg(reinterpret_cast<const float4 *>(p));
        const float4 v1 = __ldg(reinterpret_cast<const float4 *>(p + 4));
        packed.x = pack_half2_sat(v0.x, v0.y);
        packed.y = pack_half2_sat(v0.z, v0.w);
        packed.z = pack_half2_sat(v1.x, v1.y);
        packed.w = pack_half2_sat(v1.z, v1.w);
    }
    return packed;
}

/* Volta (sm_70 / sm_72) double-buffered 128x128x32 PTX mma.sync.m8n8k4 kernel.
 * Uses single-buffered register fragments and no block swizzle to keep 0B stack/spills at 128 regs. */
template <typename W>
__global__ void __launch_bounds__(kM8Threads, 2)
gemm_fp_m8n8k4_kernel(
        const W *__restrict__ w,
        const float *__restrict__ x,
        float *__restrict__ y,
        int rows, int cols, int m, int ld_x, int ld_y) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 700 || __CUDA_ARCH__ == 720)
    static_assert(std::is_same_v<W, __half> || std::is_same_v<W, __nv_bfloat16>,
                  "W must be __half or __nv_bfloat16");
    static_assert(kM8BM == kM8BN, "epilogue assumes square tile");
    struct Tiles {
        __half sa[2][kM8BM * kM8BK];
        __half sb[2][kM8BN * kM8BK];
    };
    union Shared {
        Tiles ab;
        float epi[kM8BM * 64];
    };
    static_assert(sizeof(Shared::epi) <= sizeof(Shared::ab),
                  "epilogue output tile exceeds shared memory");
    __shared__ __align__(128) Shared smem;
    auto &sa = smem.ab.sa;
    auto &sb = smem.ab.sb;

    const int tx = static_cast<int>(threadIdx.x);
    const int warp = tx >> 5;
    const int lane = tx & 31;
    const int wr = warp >> 1;
    const int wc = warp & 1;

    const int qp_r = (lane >> 3) & 1;
    const int qp_c = (lane >> 2) & 1;
    const int hi = (lane >> 4) & 1;
    const int t = lane & 3;
    const int a_sub_row = qp_r * 8 + hi * 4 + t;
    const int b_sub_col = qp_c * 8 + hi * 4 + t;

    const int a_row0 = wr * 32 + a_sub_row;
    const int b_col0 = wc * 64 + b_sub_col;

    const int tile_m = static_cast<int>(blockIdx.x) * kM8BM;
    const int tile_n = static_cast<int>(blockIdx.y) * kM8BN;
    if (tile_m >= rows || tile_n >= m) {
        return;
    }

    float acc[2][4][8];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                acc[mi][ni][e] = 0.0f;
            }
        }
    }

    const int r0 = tx >> 2;
    const int c0 = tx & 3;
    const int st_off0 = r0 * kM8BK + swiz_zbc(r0, c0) * 8;
    constexpr int kStHalfStride = 64 * kM8BK;

    {
        const uint4 ra0 = load_a_m8(w, tile_m, r0, 0, c0, rows, cols);
        const uint4 ra1 = load_a_m8(w, tile_m, r0 + 64, 0, c0, rows, cols);
        const uint4 rb0 = load_b_m8(x, tile_n, r0, 0, c0, m, cols, ld_x);
        const uint4 rb1 = load_b_m8(x, tile_n, r0 + 64, 0, c0, m, cols, ld_x);
        *reinterpret_cast<uint4 *>(sa[0] + st_off0) = ra0;
        *reinterpret_cast<uint4 *>(sa[0] + st_off0 + kStHalfStride) = ra1;
        *reinterpret_cast<uint4 *>(sb[0] + st_off0) = rb0;
        *reinterpret_cast<uint4 *>(sb[0] + st_off0 + kStHalfStride) = rb1;
    }
    __syncthreads();

    int cur = 0;
    for (int kb = 0; kb < cols; kb += kM8BK) {
        const int next_kb = kb + kM8BK;
        uint4 pref0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 pref1 = make_uint4(0u, 0u, 0u, 0u);
        if (next_kb < cols) {
            pref0 = load_a_m8(w, tile_m, r0, next_kb, c0, rows, cols);
            pref1 = load_a_m8(w, tile_m, r0 + 64, next_kb, c0, rows, cols);
        }
#pragma unroll
        for (int c8 = 0; c8 < 4; ++c8) {
            uint4 fa[2];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int r = a_row0 + mi * 16;
                fa[mi] = *reinterpret_cast<const uint4 *>(
                    sa[cur] + r * kM8BK + swiz_zbc(r, c8) * 8);
            }
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int c = b_col0 + ni * 16;
                const uint4 fb = *reinterpret_cast<const uint4 *>(
                    sb[cur] + c * kM8BK + swiz_zbc(c, c8) * 8);
                const uint32_t b0[2] = {fb.x, fb.y};
                const uint32_t b1[2] = {fb.z, fb.w};
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    const uint32_t a0[2] = {fa[mi].x, fa[mi].y};
                    mma_m8n8k4_f32_f16(acc[mi][ni], a0, b0);
                }
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    const uint32_t a1[2] = {fa[mi].z, fa[mi].w};
                    mma_m8n8k4_f32_f16(acc[mi][ni], a1, b1);
                }
            }
            if (c8 == 1 && next_kb < cols) {
                *reinterpret_cast<uint4 *>(sa[cur ^ 1] + st_off0) = pref0;
                *reinterpret_cast<uint4 *>(sa[cur ^ 1] + st_off0 + kStHalfStride) = pref1;
                pref0 = load_b_m8(x, tile_n, r0, next_kb, c0, m, cols, ld_x);
                pref1 = load_b_m8(x, tile_n, r0 + 64, next_kb, c0, m, cols, ld_x);
            }
        }
        if (next_kb < cols) {
            *reinterpret_cast<uint4 *>(sb[cur ^ 1] + st_off0) = pref0;
            *reinterpret_cast<uint4 *>(sb[cur ^ 1] + st_off0 + kStHalfStride) = pref1;
            __syncthreads();
            cur ^= 1;
        }
    }

    __syncthreads();
    const int epi_wr = (tx >> 5) >> 1;
    const int epi_wc = (tx >> 5) & 1;
    const int epi_qp_r = ((tx & 31) >> 3) & 1;
    const int epi_qp_c = ((tx & 31) >> 2) & 1;
    const int epi_hi = ((tx & 31) >> 4) & 1;
    const int epi_t = tx & 3;
    float *epi = smem.epi;
    const int r_in_8_0 = (epi_hi * 4) + (epi_t & 1);
    const int c_in_8_0 = epi_t & 2;
    for (int half_n = 0; half_n < 2; ++half_n) {
        if (epi_wc == half_n) {
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int rbase = epi_wr * 32 + mi * 16 + epi_qp_r * 8 + r_in_8_0;
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const int cbase = ni * 16 + epi_qp_c * 8 + c_in_8_0;
                    const float *d = acc[mi][ni];
                    epi[(cbase + 0) * kM8BM + (rbase + 0)] = d[0];
                    epi[(cbase + 1) * kM8BM + (rbase + 0)] = d[1];
                    epi[(cbase + 0) * kM8BM + (rbase + 2)] = d[2];
                    epi[(cbase + 1) * kM8BM + (rbase + 2)] = d[3];
                    epi[(cbase + 4) * kM8BM + (rbase + 0)] = d[4];
                    epi[(cbase + 5) * kM8BM + (rbase + 0)] = d[5];
                    epi[(cbase + 4) * kM8BM + (rbase + 2)] = d[6];
                    epi[(cbase + 5) * kM8BM + (rbase + 2)] = d[7];
                }
            }
        }
        __syncthreads();
        for (int idx = tx; idx < kM8BM * 64; idx += kM8Threads) {
            const int lr = idx & 127;
            const int lc = idx >> 7;
            const int gr = tile_m + lr;
            const int gc = tile_n + half_n * 64 + lc;
            if (gr < rows && gc < m) {
                y[static_cast<size_t>(gc) * ld_y + gr] = epi[idx];
            }
        }
        if (half_n == 0) {
            __syncthreads();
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

inline bool current_device_is_volta() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        return false;
    }
    static std::atomic<uint64_t> checked_mask{0ULL};
    static std::atomic<uint64_t> volta_mask{0ULL};
    const uint64_t bit = 1ULL << static_cast<unsigned>(dev);
    if ((checked_mask.load(std::memory_order_acquire) & bit) != 0ULL) {
        return (volta_mask.load(std::memory_order_relaxed) & bit) != 0ULL;
    }
    int major = 0;
    int minor = 0;
    const bool ok =
        (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess) &&
        (cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess) &&
        (major == 7 && (minor == 0 || minor == 2));
    if (ok) {
        volta_mask.fetch_or(bit, std::memory_order_relaxed);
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
    if (current_device_is_volta() && m > 64 && rows >= 64) {
        const dim3 grid(static_cast<unsigned>((rows + kM8BM - 1) / kM8BM),
                        static_cast<unsigned>((m + kM8BN - 1) / kM8BN));
        gemm_fp_m8n8k4_kernel<W><<<grid, kM8Threads, 0, stream>>>(
            wp, xp, yp, rows, cols, m, ld_x, ld_y);
    } else if (m <= 32) {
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
