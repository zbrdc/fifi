/* Level-2 Quest-style per-block min/max summary sketch CUDA kernels.
 * Compiled in regular CUDA_SOURCES (NO `-use_fast_math`) so directed IEEE fp16 rounding,
 * NaN propagation, `expf`, and `atomicCAS` keep exact IEEE semantics across sm_75/sm_86/sm_89.
 */
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>

#include "abi.h"
#include "device.h"
#include "resident/sparse_block_sketch.h"

namespace {

constexpr int kWarp = 32;
constexpr int kScoreThreads = 256;
constexpr int kScoreWarps = kScoreThreads / kWarp;
constexpr float kLog2e = 1.4426950408889634f;
constexpr int kMaxM = 16;
constexpr int kMaxChunk = 65535;
constexpr int kMaxSamples = 65535;
constexpr int kMaxKvHeads = 64;
constexpr int kMaxGroup = 16;
constexpr int kMaxProjection = 4096;
constexpr int kMinHead = 32;
constexpr int kMaxHead = 1024;
constexpr int kMaxRank = 1024;
constexpr int kMaxCells = (1 << 30) - 1;
constexpr int kMaxBlocks = 1 << 24;
constexpr int kMaxScoreSplits = 64;
constexpr int kStatusInvalidStepState = 4;

constexpr unsigned short kF16QNaN = 0x7e00u;
constexpr unsigned int kPairPosInf = 0x7c007c00u;
constexpr unsigned int kPairNegInf = 0xfc00fc00u;
constexpr unsigned int kOrdPosInf = 0xff800000u;
constexpr unsigned int kOrdNegInf = 0x007fffffu;
constexpr unsigned int kOrdNaNLo = 0x00000000u;
constexpr unsigned int kOrdNaNHi = 0xffffffffu;

__device__ inline void update_ord_bounds(unsigned int *w_lo, unsigned int *w_hi, int r, float x) {
    if (isnan(x)) {
        w_lo[r] = kOrdNaNLo;
        w_hi[r] = kOrdNaNHi;
        return;
    }
    const unsigned int u = __float_as_uint(x);
    const unsigned int k = (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
    if (k < w_lo[r]) w_lo[r] = k;
    if (k > w_hi[r]) w_hi[r] = k;
}

__device__ inline unsigned short ord_f32_to_h(unsigned int k, bool is_max) {
    if (k == (is_max ? kOrdNaNHi : kOrdNaNLo)) return kF16QNaN;
    const unsigned int u = (k & 0x80000000u) ? (k ^ 0x80000000u) : ~k;
    const float x = __uint_as_float(u);
    return is_max ? __half_as_ushort(__float2half_ru(x))
                  : __half_as_ushort(__float2half_rd(x));
}

__device__ inline float h2f(unsigned short bits) { return __half2float(__ushort_as_half(bits)); }

__device__ inline bool is_nan_h(unsigned short h) {
    return (h & 0x7c00u) == 0x7c00u && (h & 0x03ffu) != 0u;
}

__device__ inline unsigned short ord_f16(unsigned short h) {
    return (h & 0x8000u) ? (unsigned short)(~h & 0xffffu) : (unsigned short)(h ^ 0x8000u);
}

__device__ inline unsigned short min_h(unsigned short a, unsigned short b) {
    if (is_nan_h(a) || is_nan_h(b)) return kF16QNaN;
    return ord_f16(a) <= ord_f16(b) ? a : b;
}

__device__ inline unsigned short max_h(unsigned short a, unsigned short b) {
    if (is_nan_h(a) || is_nan_h(b)) return kF16QNaN;
    return ord_f16(a) >= ord_f16(b) ? a : b;
}

__device__ inline unsigned short f2h_down(float x) {
    return isnan(x) ? kF16QNaN : __half_as_ushort(__float2half_rd(x));
}

__device__ inline unsigned short f2h_up(float x) {
    return isnan(x) ? kF16QNaN : __half_as_ushort(__float2half_ru(x));
}

__device__ inline void atomic_update_pair(unsigned int *addr, unsigned short v0, unsigned short v1,
                                          bool is_max) {
    unsigned int old = *addr, assumed;
    do {
        assumed = old;
        const unsigned short c0 = (unsigned short)(assumed & 0xffffu);
        const unsigned short c1 = (unsigned short)(assumed >> 16);
        const unsigned short n0 = is_max ? max_h(c0, v0) : min_h(c0, v0);
        const unsigned short n1 = is_max ? max_h(c1, v1) : min_h(c1, v1);
        const unsigned int next = (unsigned int)n0 | ((unsigned int)n1 << 16);
        if (next == assumed) break;
        old = atomicCAS(addr, assumed, next);
    } while (old != assumed);
}

__global__ void sparse_block_sketch_reset_k(unsigned int *bounds_u32, int n_kv_head, int blocks,
                                            int pairs, int blk_begin, int blk_end) {
    const int kvh = blockIdx.x;
    const int span = blk_end - blk_begin;
    const long long total = (long long)span * pairs;
    const long long idx = (long long)blockIdx.y * blockDim.x + threadIdx.x;
    if (kvh >= n_kv_head || idx >= total) return;
    const int rel_blk = (int)(idx / pairs);
    const int p = (int)(idx % pairs);
    const size_t blk = (size_t)(blk_begin + rel_blk);
    const size_t lo_off = (((size_t)kvh * blocks + blk) * 2) * pairs + p;
    bounds_u32[lo_off] = kPairPosInf;
    bounds_u32[lo_off + pairs] = kPairNegInf;
}

struct AppendArgs {
    const float *k;
    const float *basis;
    unsigned int *bounds_u32;
    const int *pos_dev;
    int *status;
    int pos0;
    int m, n_kv_head, head_dim, rank, cells, block_tokens, blocks;
};

template <int kSteps>
__global__ void sparse_block_sketch_append_fixed_k(AppendArgs a) {
    const int kvh = blockIdx.x, t = blockIdx.y, d = threadIdx.x;
    const long long base = a.pos_dev ? (long long)*a.pos_dev : (long long)a.pos0;
    if (base < 0 || base + a.m > a.cells) {
        if (a.status && blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0)
            atomicOr(a.status, kStatusInvalidStepState);
        return;
    }
    const size_t pos = (size_t)(base + t);
    const size_t blk = pos / (size_t)a.block_tokens;
    const size_t in_at = ((size_t)t * a.n_kv_head + kvh) * a.head_dim + d;
    float row[kSteps];
#pragma unroll
    for (int i = 0; i < kSteps; ++i) row[i] = a.k[in_at + (size_t)i * kWarp];
    const int pairs = a.rank / 2;
    const float *b0 = a.basis + (size_t)kvh * a.rank * a.head_dim;
    unsigned int *lo_ptr = a.bounds_u32 + (((size_t)kvh * a.blocks + blk) * 2) * pairs;
    unsigned int *hi_ptr = lo_ptr + pairs;
    for (int p = 0; p < pairs; ++p, b0 += 2 * a.head_dim) {
        const float *b1 = b0 + a.head_dim;
        float acc0 = 0.f, acc1 = 0.f;
#pragma unroll
        for (int i = 0; i < kSteps; ++i) {
            const float x = row[i];
            const size_t col = (size_t)i * kWarp + d;
            acc0 = __fmaf_rn(x, b0[col], acc0);
            acc1 = __fmaf_rn(x, b1[col], acc1);
        }
#pragma unroll
        for (int o = kWarp / 2; o > 0; o >>= 1) {
            acc0 += __shfl_xor_sync(0xffffffffu, acc0, o);
            acc1 += __shfl_xor_sync(0xffffffffu, acc1, o);
        }
        if (d == 0) {
            atomic_update_pair(lo_ptr + p, f2h_down(acc0), f2h_down(acc1), false);
            atomic_update_pair(hi_ptr + p, f2h_up(acc0), f2h_up(acc1), true);
        }
    }
}

__global__ void sparse_block_sketch_append_k(AppendArgs a) {
    const int kvh = blockIdx.x, t = blockIdx.y, d = threadIdx.x;
    const long long base = a.pos_dev ? (long long)*a.pos_dev : (long long)a.pos0;
    if (base < 0 || base + a.m > a.cells) {
        if (a.status && blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0)
            atomicOr(a.status, kStatusInvalidStepState);
        return;
    }
    const int steps = a.head_dim / kWarp;
    const size_t pos = (size_t)(base + t);
    const size_t blk = pos / (size_t)a.block_tokens;
    const size_t in_at = ((size_t)t * a.n_kv_head + kvh) * a.head_dim + d;
    float row[32];
#pragma unroll 4
    for (int i = 0; i < steps; ++i) row[i] = a.k[in_at + (size_t)i * kWarp];
    const int pairs = a.rank / 2;
    const float *b0 = a.basis + (size_t)kvh * a.rank * a.head_dim;
    unsigned int *lo_ptr = a.bounds_u32 + (((size_t)kvh * a.blocks + blk) * 2) * pairs;
    unsigned int *hi_ptr = lo_ptr + pairs;
    for (int p = 0; p < pairs; ++p, b0 += 2 * a.head_dim) {
        const float *b1 = b0 + a.head_dim;
        float acc0 = 0.f, acc1 = 0.f;
#pragma unroll 4
        for (int i = 0; i < steps; ++i) {
            const float x = row[i];
            const size_t col = (size_t)i * kWarp + d;
            acc0 = __fmaf_rn(x, b0[col], acc0);
            acc1 = __fmaf_rn(x, b1[col], acc1);
        }
#pragma unroll
        for (int o = kWarp / 2; o > 0; o >>= 1) {
            acc0 += __shfl_xor_sync(0xffffffffu, acc0, o);
            acc1 += __shfl_xor_sync(0xffffffffu, acc1, o);
        }
        if (d == 0) {
            atomic_update_pair(lo_ptr + p, f2h_down(acc0), f2h_down(acc1), false);
            atomic_update_pair(hi_ptr + p, f2h_up(acc0), f2h_up(acc1), true);
        }
    }
}

struct AppendFusedArgs {
    const float *k;
    const float *basis;
    __half *sketch;
    unsigned int *bounds_u32;
    const int *pos_dev;
    int *status;
    int pos0;
    int blk_first;
    int m, n_kv_head, head_dim, rank, cells, block_tokens, blocks;
};

__device__ inline void store_sketch_pair(__half *cell_out, int p, float acc0, float acc1) {
    reinterpret_cast<__half2 *>(cell_out)[p] =
        __halves2half2(__float2half_rn(acc0), __float2half_rn(acc1));
}

template <int kSteps>
__global__ void sparse_block_sketch_append_fused_fixed_k(AppendFusedArgs a) {
    const int kvh = blockIdx.x, t = blockIdx.y, d = threadIdx.x;
    const long long base = a.pos_dev ? (long long)*a.pos_dev : (long long)a.pos0;
    if (base < 0 || base + a.m > a.cells) {
        if (a.status && blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0)
            atomicOr(a.status, kStatusInvalidStepState);
        return;
    }
    const size_t pos = (size_t)(base + t);
    const size_t blk = pos / (size_t)a.block_tokens;
    const size_t in_at = ((size_t)t * a.n_kv_head + kvh) * a.head_dim + d;
    float row[kSteps];
#pragma unroll
    for (int i = 0; i < kSteps; ++i) row[i] = a.k[in_at + (size_t)i * kWarp];
    const int pairs = a.rank / 2;
    const float *b0 = a.basis + (size_t)kvh * a.rank * a.head_dim;
    __half *cell_out = a.sketch + (size_t)kvh * a.cells * a.rank + pos * a.rank;
    unsigned int *lo_ptr = a.bounds_u32 + (((size_t)kvh * a.blocks + blk) * 2) * pairs;
    unsigned int *hi_ptr = lo_ptr + pairs;
    for (int p = 0; p < pairs; ++p, b0 += 2 * a.head_dim) {
        const float *b1 = b0 + a.head_dim;
        float acc0 = 0.f, acc1 = 0.f;
#pragma unroll
        for (int i = 0; i < kSteps; ++i) {
            const float x = row[i];
            const size_t col = (size_t)i * kWarp + d;
            acc0 = __fmaf_rn(x, b0[col], acc0);
            acc1 = __fmaf_rn(x, b1[col], acc1);
        }
#pragma unroll
        for (int o = kWarp / 2; o > 0; o >>= 1) {
            acc0 += __shfl_xor_sync(0xffffffffu, acc0, o);
            acc1 += __shfl_xor_sync(0xffffffffu, acc1, o);
        }
        if (d == 0) {
            store_sketch_pair(cell_out, p, acc0, acc1);
            atomic_update_pair(lo_ptr + p, f2h_down(acc0), f2h_down(acc1), false);
            atomic_update_pair(hi_ptr + p, f2h_up(acc0), f2h_up(acc1), true);
        }
    }
}

__global__ void sparse_block_sketch_append_fused_k(AppendFusedArgs a) {
    const int kvh = blockIdx.x, t = blockIdx.y, d = threadIdx.x;
    const long long base = a.pos_dev ? (long long)*a.pos_dev : (long long)a.pos0;
    if (base < 0 || base + a.m > a.cells) {
        if (a.status && blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0)
            atomicOr(a.status, kStatusInvalidStepState);
        return;
    }
    const int steps = a.head_dim / kWarp;
    const size_t pos = (size_t)(base + t);
    const size_t blk = pos / (size_t)a.block_tokens;
    const size_t in_at = ((size_t)t * a.n_kv_head + kvh) * a.head_dim + d;
    float row[32];
#pragma unroll 4
    for (int i = 0; i < steps; ++i) row[i] = a.k[in_at + (size_t)i * kWarp];
    const int pairs = a.rank / 2;
    const float *b0 = a.basis + (size_t)kvh * a.rank * a.head_dim;
    __half *cell_out = a.sketch + (size_t)kvh * a.cells * a.rank + pos * a.rank;
    unsigned int *lo_ptr = a.bounds_u32 + (((size_t)kvh * a.blocks + blk) * 2) * pairs;
    unsigned int *hi_ptr = lo_ptr + pairs;
    for (int p = 0; p < pairs; ++p, b0 += 2 * a.head_dim) {
        const float *b1 = b0 + a.head_dim;
        float acc0 = 0.f, acc1 = 0.f;
#pragma unroll 4
        for (int i = 0; i < steps; ++i) {
            const float x = row[i];
            const size_t col = (size_t)i * kWarp + d;
            acc0 = __fmaf_rn(x, b0[col], acc0);
            acc1 = __fmaf_rn(x, b1[col], acc1);
        }
#pragma unroll
        for (int o = kWarp / 2; o > 0; o >>= 1) {
            acc0 += __shfl_xor_sync(0xffffffffu, acc0, o);
            acc1 += __shfl_xor_sync(0xffffffffu, acc1, o);
        }
        if (d == 0) {
            store_sketch_pair(cell_out, p, acc0, acc1);
            atomic_update_pair(lo_ptr + p, f2h_down(acc0), f2h_down(acc1), false);
            atomic_update_pair(hi_ptr + p, f2h_up(acc0), f2h_up(acc1), true);
        }
    }
}

__device__ inline void reduce_block_bounds_shared(unsigned int *s_lo, unsigned int *s_hi,
                                                  unsigned int *lo_ptr, unsigned int *hi_ptr,
                                                  int n_warps, int rank) {
    const int pairs = rank / 2;
    for (int p = threadIdx.x; p < pairs; p += blockDim.x) {
        const int r0 = 2 * p, r1 = r0 + 1;
        unsigned int l0 = kOrdPosInf, l1 = kOrdPosInf, h0 = kOrdNegInf, h1 = kOrdNegInf;
        for (int w = 0; w < n_warps; ++w) {
            const int off = w * rank;
            const unsigned int wl0 = s_lo[off + r0], wl1 = s_lo[off + r1];
            const unsigned int wh0 = s_hi[off + r0], wh1 = s_hi[off + r1];
            l0 = (wl0 < l0) ? wl0 : l0;
            l1 = (wl1 < l1) ? wl1 : l1;
            h0 = (wh0 > h0) ? wh0 : h0;
            h1 = (wh1 > h1) ? wh1 : h1;
        }
        if (l0 != kOrdPosInf || l1 != kOrdPosInf)
            atomic_update_pair(lo_ptr + p, ord_f32_to_h(l0, false), ord_f32_to_h(l1, false), false);
        if (h0 != kOrdNegInf || h1 != kOrdNegInf)
            atomic_update_pair(hi_ptr + p, ord_f32_to_h(h0, true), ord_f32_to_h(h1, true), true);
    }
}

/* Cooperative CTA(s) per `(kvh, blk)`: optional `grid.z` splits `[t_lo, t_hi)` across sub-CTAs
 * to keep SMs saturated, warps stripe over tokens belonging to `blk`, optionally write exact fp16
 * `sketch` cells once (`kWriteSketch`), accumulate order-preserving uint32 IEEE f32 keys in
 * shared memory (deferring directed fp16 conversion until block reduction), and emit at most one
 * monotonic 32-bit `atomicCAS` pair per `(kvh, blk, split_z, pair)`.
 */
template <int kSteps, bool kWriteSketch>
__global__ void sparse_block_sketch_append_chunk_coop_fixed_k(AppendFusedArgs a) {
    const int kvh = blockIdx.x;
    const int warp_id = threadIdx.x / kWarp;
    const int d = threadIdx.x % kWarp;
    const int n_warps = blockDim.x / kWarp;
    const int global_warp = (int)blockIdx.z * n_warps + warp_id;
    const int global_warps = (int)gridDim.z * n_warps;
    const long long blk = (long long)a.blk_first + (long long)blockIdx.y;
    const long long blk_start = blk * (long long)a.block_tokens;
    const long long blk_end = blk_start + (long long)a.block_tokens;
    const long long pos_end = (long long)a.pos0 + (long long)a.m;
    const int t_lo = (int)(((blk_start > (long long)a.pos0) ? blk_start : (long long)a.pos0) -
                           (long long)a.pos0);
    const int t_hi = (int)(((blk_end < pos_end) ? blk_end : pos_end) - (long long)a.pos0);

    extern __shared__ unsigned int smem_u[];
    unsigned int *s_lo = smem_u;
    unsigned int *s_hi = smem_u + n_warps * a.rank;
    unsigned int *w_lo = s_lo + warp_id * a.rank;
    unsigned int *w_hi = s_hi + warp_id * a.rank;
    for (int r = d; r < a.rank; r += kWarp) {
        w_lo[r] = kOrdPosInf;
        w_hi[r] = kOrdNegInf;
    }
    __syncwarp();

    const int pairs = a.rank / 2;
    const float *b_head = a.basis + (size_t)kvh * a.rank * a.head_dim;
    __half *sketch_head = kWriteSketch ? (a.sketch + (size_t)kvh * a.cells * a.rank) : nullptr;
    for (int t_idx = t_lo + global_warp; t_idx < t_hi; t_idx += global_warps) {
        const size_t pos = (size_t)a.pos0 + (size_t)t_idx;
        const size_t in_at = ((size_t)t_idx * a.n_kv_head + kvh) * a.head_dim + d;
        float row[kSteps];
#pragma unroll
        for (int i = 0; i < kSteps; ++i) row[i] = a.k[in_at + (size_t)i * kWarp];
        __half *cell_out = kWriteSketch ? (sketch_head + pos * a.rank) : nullptr;
        const float *b0 = b_head;
        for (int p = 0; p < pairs; ++p, b0 += 2 * a.head_dim) {
            const float *b1 = b0 + a.head_dim;
            float acc0 = 0.f, acc1 = 0.f;
#pragma unroll
            for (int i = 0; i < kSteps; ++i) {
                const float x = row[i];
                const size_t col = (size_t)i * kWarp + d;
                acc0 = __fmaf_rn(x, b0[col], acc0);
                acc1 = __fmaf_rn(x, b1[col], acc1);
            }
#pragma unroll
            for (int o = kWarp / 2; o > 0; o >>= 1) {
                acc0 += __shfl_xor_sync(0xffffffffu, acc0, o);
                acc1 += __shfl_xor_sync(0xffffffffu, acc1, o);
            }
            if (d == 0) {
                if constexpr (kWriteSketch) store_sketch_pair(cell_out, p, acc0, acc1);
                const int r0 = 2 * p, r1 = r0 + 1;
                update_ord_bounds(w_lo, w_hi, r0, acc0);
                update_ord_bounds(w_lo, w_hi, r1, acc1);
            }
        }
    }
    __syncthreads();
    unsigned int *lo_ptr = a.bounds_u32 + (((size_t)kvh * a.blocks + (size_t)blk) * 2) * pairs;
    reduce_block_bounds_shared(s_lo, s_hi, lo_ptr, lo_ptr + pairs, n_warps, a.rank);
}

template <bool kWriteSketch>
__global__ void sparse_block_sketch_append_chunk_coop_k(AppendFusedArgs a) {
    const int kvh = blockIdx.x;
    const int warp_id = threadIdx.x / kWarp;
    const int d = threadIdx.x % kWarp;
    const int n_warps = blockDim.x / kWarp;
    const int global_warp = (int)blockIdx.z * n_warps + warp_id;
    const int global_warps = (int)gridDim.z * n_warps;
    const long long blk = (long long)a.blk_first + (long long)blockIdx.y;
    const long long blk_start = blk * (long long)a.block_tokens;
    const long long blk_end = blk_start + (long long)a.block_tokens;
    const long long pos_end = (long long)a.pos0 + (long long)a.m;
    const int t_lo = (int)(((blk_start > (long long)a.pos0) ? blk_start : (long long)a.pos0) -
                           (long long)a.pos0);
    const int t_hi = (int)(((blk_end < pos_end) ? blk_end : pos_end) - (long long)a.pos0);

    extern __shared__ unsigned int smem_u[];
    unsigned int *s_lo = smem_u;
    unsigned int *s_hi = smem_u + n_warps * a.rank;
    unsigned int *w_lo = s_lo + warp_id * a.rank;
    unsigned int *w_hi = s_hi + warp_id * a.rank;
    for (int r = d; r < a.rank; r += kWarp) {
        w_lo[r] = kOrdPosInf;
        w_hi[r] = kOrdNegInf;
    }
    __syncwarp();

    const int steps = a.head_dim / kWarp;
    const int pairs = a.rank / 2;
    const float *b_head = a.basis + (size_t)kvh * a.rank * a.head_dim;
    __half *sketch_head = kWriteSketch ? (a.sketch + (size_t)kvh * a.cells * a.rank) : nullptr;
    for (int t_idx = t_lo + global_warp; t_idx < t_hi; t_idx += global_warps) {
        const size_t pos = (size_t)a.pos0 + (size_t)t_idx;
        const size_t in_at = ((size_t)t_idx * a.n_kv_head + kvh) * a.head_dim + d;
        float row[32];
#pragma unroll 4
        for (int i = 0; i < steps; ++i) row[i] = a.k[in_at + (size_t)i * kWarp];
        __half *cell_out = kWriteSketch ? (sketch_head + pos * a.rank) : nullptr;
        const float *b0 = b_head;
        for (int p = 0; p < pairs; ++p, b0 += 2 * a.head_dim) {
            const float *b1 = b0 + a.head_dim;
            float acc0 = 0.f, acc1 = 0.f;
#pragma unroll 4
            for (int i = 0; i < steps; ++i) {
                const float x = row[i];
                const size_t col = (size_t)i * kWarp + d;
                acc0 = __fmaf_rn(x, b0[col], acc0);
                acc1 = __fmaf_rn(x, b1[col], acc1);
            }
#pragma unroll
            for (int o = kWarp / 2; o > 0; o >>= 1) {
                acc0 += __shfl_xor_sync(0xffffffffu, acc0, o);
                acc1 += __shfl_xor_sync(0xffffffffu, acc1, o);
            }
            if (d == 0) {
                if constexpr (kWriteSketch) store_sketch_pair(cell_out, p, acc0, acc1);
                const int r0 = 2 * p, r1 = r0 + 1;
                update_ord_bounds(w_lo, w_hi, r0, acc0);
                update_ord_bounds(w_lo, w_hi, r1, acc1);
            }
        }
    }
    __syncthreads();
    unsigned int *lo_ptr = a.bounds_u32 + (((size_t)kvh * a.blocks + (size_t)blk) * 2) * pairs;
    reduce_block_bounds_shared(s_lo, s_hi, lo_ptr, lo_ptr + pairs, n_warps, a.rank);
}

__device__ inline float warp_max(float v) {
#pragma unroll
    for (int o = kWarp / 2; o > 0; o >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    }
    return v;
}

__device__ inline float warp_sum(float v) {
#pragma unroll
    for (int o = kWarp / 2; o > 0; o >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, o);
    }
    return v;
}

__device__ inline void unpack_u4_h8(uint4 v, float out[8]) {
    out[0] = h2f((unsigned short)(v.x & 0xffffu));
    out[1] = h2f((unsigned short)(v.x >> 16));
    out[2] = h2f((unsigned short)(v.y & 0xffffu));
    out[3] = h2f((unsigned short)(v.y >> 16));
    out[4] = h2f((unsigned short)(v.z & 0xffffu));
    out[5] = h2f((unsigned short)(v.z >> 16));
    out[6] = h2f((unsigned short)(v.w & 0xffffu));
    out[7] = h2f((unsigned short)(v.w >> 16));
}

struct ScoreArgs {
    const float *q;
    const float *basis;
    const __half *bounds;
    float *block_scores;
    int *status;
    float *partials;
    int n_samples, q_stride_floats, n_q_head, n_kv_head, head_dim, rank, blocks, past_blocks;
    float scale;
    int q_total_rows, n_splits;
};

__device__ inline bool score_block_vec8(const __half *lo, const __half *hi, const float *qz,
                                        int group, int rank, bool check_bounds,
                                        float dot[kMaxGroup]) {
    for (int lane = 0; lane < group; ++lane) dot[lane] = 0.f;
    for (int r = 0; r < rank; r += 8) {
        float lf[8], hf[8];
        unpack_u4_h8(*reinterpret_cast<const uint4 *>(lo + r), lf);
        unpack_u4_h8(*reinterpret_cast<const uint4 *>(hi + r), hf);
        if (check_bounds) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (!isfinite(lf[j]) || !isfinite(hf[j]) || lf[j] > hf[j]) return false;
            }
        }
        for (int lane = 0; lane < group; ++lane) {
            const float *lane_qz = qz + lane * rank + r;
            float d = dot[lane];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float qv = lane_qz[j];
                d = __fmaf_rn(qv, qv >= 0.f ? hf[j] : lf[j], d);
            }
            dot[lane] = d;
        }
    }
    return true;
}

__device__ inline bool score_block_scalar(const __half *lo, const __half *hi, const float *qz,
                                          int group, int rank, bool check_bounds,
                                          float dot[kMaxGroup]) {
    for (int lane = 0; lane < group; ++lane) dot[lane] = 0.f;
    for (int r = 0; r < rank; ++r) {
        const float lv = h2f(__half_as_ushort(lo[r]));
        const float hv = h2f(__half_as_ushort(hi[r]));
        if (check_bounds && (!isfinite(lv) || !isfinite(hv) || lv > hv)) return false;
        for (int lane = 0; lane < group; ++lane) {
            const float qv = qz[lane * rank + r];
            dot[lane] += fmaxf(qv * lv, qv * hv);
        }
    }
    return true;
}

__device__ inline bool compute_qz_smem(const ScoreArgs &a, int kvh, int s, int group, float *qz,
                                       int warp_id, int lane_d) {
    int bad = 0;
    const int row_s = (a.n_samples > 1 && a.q_total_rows > 0)
                          ? (int)(((long long)s * (long long)(a.q_total_rows - 1)) /
                                  (long long)(a.n_samples - 1))
                          : s;
    const float *q_base =
        a.q + (a.n_samples > 1 ? (size_t)row_s * (size_t)a.q_stride_floats : (size_t)0);
    const float scale_l2 = a.scale * kLog2e;
    const int pairs = group * a.rank;
    const bool qz_vec4 = (a.head_dim & 3) == 0 &&
                         (a.n_samples == 1 || (a.q_stride_floats & 3) == 0) &&
                         (((uintptr_t)q_base & 15u) == 0u) && (((uintptr_t)a.basis & 15u) == 0u);
    for (int p = warp_id; p < pairs; p += kScoreWarps) {
        const int lane = p / a.rank, r = p % a.rank;
        const float *qrow = q_base + (size_t)(kvh * group + lane) * a.head_dim;
        const float *brow = a.basis + ((size_t)kvh * a.rank + r) * a.head_dim;
        float acc = 0.f;
        if (qz_vec4) {
            const float4 *q4 = reinterpret_cast<const float4 *>(qrow);
            const float4 *b4 = reinterpret_cast<const float4 *>(brow);
            const int hd4 = a.head_dim >> 2;
            for (int d = lane_d; d < hd4; d += kWarp) {
                const float4 qv = q4[d];
                const float4 bv = b4[d];
                acc = __fmaf_rn(bv.x, qv.x, acc);
                acc = __fmaf_rn(bv.y, qv.y, acc);
                acc = __fmaf_rn(bv.z, qv.z, acc);
                acc = __fmaf_rn(bv.w, qv.w, acc);
            }
        } else {
            for (int d = lane_d; d < a.head_dim; d += kWarp) {
                acc = __fmaf_rn(brow[d], qrow[d], acc);
            }
        }
        acc = warp_sum(acc);
        if (lane_d == 0) {
            const float qv = acc * scale_l2;
            if (!isfinite(acc) || !isfinite(qv)) bad = 1;
            qz[p] = qv;
        }
    }
    return !__syncthreads_or(bad);
}

__device__ inline bool scan_bounds_stats(const __half *plane, const float *qz, int group, int rank,
                                         bool use_vec8, int b_begin, int b_end, int tid,
                                         float lm[kMaxGroup], float ls[kMaxGroup]) {
    int bad = 0;
    float dot[kMaxGroup];
    for (int lane = 0; lane < group; ++lane) {
        lm[lane] = -INFINITY;
        ls[lane] = 0.f;
    }
    for (int b = b_begin + tid; b < b_end; b += kScoreThreads) {
        const __half *lo = plane + ((size_t)b * 2) * rank;
        const __half *hi = lo + rank;
        const bool ok = use_vec8 ? score_block_vec8(lo, hi, qz, group, rank, true, dot)
                                 : score_block_scalar(lo, hi, qz, group, rank, true, dot);
        if (!ok) {
            bad = 1;
            break;
        }
        for (int lane = 0; lane < group; ++lane) {
            const float l = dot[lane];
            if (!isfinite(l)) {
                bad = 1;
                break;
            }
            if (lm[lane] == -INFINITY) {
                lm[lane] = l;
                ls[lane] = 1.f;
            } else if (l > lm[lane]) {
                ls[lane] = ls[lane] * exp2f(lm[lane] - l) + 1.f;
                lm[lane] = l;
            } else {
                ls[lane] += exp2f(l - lm[lane]);
            }
        }
        if (bad) break;
    }
    return !__syncthreads_or(bad);
}

__device__ inline void write_scores_range(const ScoreArgs &a, const __half *plane, const float *qz,
                                          const float *m_sh, const float *inv_s, int kvh, int group,
                                          bool use_vec8, int b_begin, int b_end, int tid) {
    float dot[kMaxGroup];
    float *out_f32 = a.block_scores + (size_t)kvh * a.blocks;
    unsigned int *out_u32 = reinterpret_cast<unsigned int *>(out_f32);
    for (int b = b_begin + tid; b < b_end; b += kScoreThreads) {
        const __half *lo = plane + ((size_t)b * 2) * a.rank;
        const __half *hi = lo + a.rank;
        if (use_vec8) {
            score_block_vec8(lo, hi, qz, group, a.rank, false, dot);
        } else {
            score_block_scalar(lo, hi, qz, group, a.rank, false, dot);
        }
        float score = 0.f;
        for (int lane = 0; lane < group; ++lane) {
            score = __fmaf_rn(exp2f(dot[lane] - m_sh[lane]), inv_s[lane], score);
        }
        if (!isfinite(score)) {
            atomicOr(a.status, kStatusInvalidStepState);
        } else {
            const float clamped = score <= 0.f ? 0.f : score;
            if (a.n_samples == 1) {
                out_f32[b] = clamped;
            } else {
                atomicMax(out_u32 + b, __float_as_uint(clamped));
            }
        }
    }
}

__global__ void sparse_block_sketch_score_k(ScoreArgs a) {
    const int kvh = blockIdx.x, s = blockIdx.y, tid = threadIdx.x;
    const int warp_id = tid >> 5, lane_d = tid & 31;
    const int group = a.n_q_head / a.n_kv_head;
    extern __shared__ float smem[];
    float *qz = smem;
    float *warp_m = qz + group * a.rank;
    float *warp_s = warp_m + group * kScoreWarps;
    float *m_sh = warp_s + group * kScoreWarps;
    float *inv_s = m_sh + group;

    if (!compute_qz_smem(a, kvh, s, group, qz, warp_id, lane_d)) {
        if (tid == 0) atomicOr(a.status, kStatusInvalidStepState);
        return;
    }

    const __half *plane = a.bounds + (size_t)kvh * a.blocks * 2 * a.rank;
    const bool use_vec8 = (a.rank & 7) == 0 && (((uintptr_t)a.bounds & 15u) == 0u);
    float lm[kMaxGroup], ls[kMaxGroup];
    if (!scan_bounds_stats(plane, qz, group, a.rank, use_vec8, 0, a.past_blocks, tid, lm, ls)) {
        if (tid == 0) atomicOr(a.status, kStatusInvalidStepState);
        return;
    }

    int bad = 0;
    for (int lane = 0; lane < group; ++lane) {
        const float wm = warp_max(lm[lane]);
        if (lane_d == 0) warp_m[lane * kScoreWarps + warp_id] = wm;
    }
    __syncthreads();
    for (int lane = 0; lane < group; ++lane) {
        float ml = -INFINITY;
#pragma unroll
        for (int w = 0; w < kScoreWarps; ++w) {
            ml = fmaxf(ml, warp_m[lane * kScoreWarps + w]);
        }
        const float contrib = (lm[lane] == -INFINITY) ? 0.f : ls[lane] * exp2f(lm[lane] - ml);
        const float ws = warp_sum(contrib);
        if (lane_d == 0) warp_s[lane * kScoreWarps + warp_id] = ws;
        if (tid == 0) m_sh[lane] = ml;
    }
    __syncthreads();
    for (int lane = 0; lane < group; ++lane) {
        float total = 0.f;
#pragma unroll
        for (int w = 0; w < kScoreWarps; ++w) total += warp_s[lane * kScoreWarps + w];
        if (!isfinite(total) || total <= 0.f) {
            bad = 1;
        } else if (tid == 0) {
            inv_s[lane] = 1.f / total;
        }
    }
    if (bad) {
        if (tid == 0) atomicOr(a.status, kStatusInvalidStepState);
        return;
    }
    __syncthreads();

    write_scores_range(a, plane, qz, m_sh, inv_s, kvh, group, use_vec8, 0, a.past_blocks, tid);
}

__device__ inline void compute_qz_global(const ScoreArgs &a, int kvh, int s, int group,
                                         float *qz_out, int warp_id, int lane_d) {
    const int row_s = (a.n_samples > 1 && a.q_total_rows > 0)
                          ? (int)(((long long)s * (long long)(a.q_total_rows - 1)) /
                                  (long long)(a.n_samples - 1))
                          : s;
    const float *q_base =
        a.q + (a.n_samples > 1 ? (size_t)row_s * (size_t)a.q_stride_floats : (size_t)0);
    const float scale_l2 = a.scale * kLog2e;
    const int pairs = group * a.rank;
    const bool qz_vec4 = (a.head_dim & 3) == 0 &&
                         (a.n_samples == 1 || (a.q_stride_floats & 3) == 0) &&
                         (((uintptr_t)q_base & 15u) == 0u) && (((uintptr_t)a.basis & 15u) == 0u);
    for (int p = warp_id; p < pairs; p += kScoreWarps) {
        const int lane = p / a.rank, r = p % a.rank;
        const float *qrow = q_base + (size_t)(kvh * group + lane) * a.head_dim;
        const float *brow = a.basis + ((size_t)kvh * a.rank + r) * a.head_dim;
        float acc = 0.f;
        if (qz_vec4) {
            const float4 *q4 = reinterpret_cast<const float4 *>(qrow);
            const float4 *b4 = reinterpret_cast<const float4 *>(brow);
            const int hd4 = a.head_dim >> 2;
            for (int d = lane_d; d < hd4; d += kWarp) {
                const float4 qv = q4[d];
                const float4 bv = b4[d];
                acc = __fmaf_rn(bv.x, qv.x, acc);
                acc = __fmaf_rn(bv.y, qv.y, acc);
                acc = __fmaf_rn(bv.z, qv.z, acc);
                acc = __fmaf_rn(bv.w, qv.w, acc);
            }
        } else {
            for (int d = lane_d; d < a.head_dim; d += kWarp) {
                acc = __fmaf_rn(brow[d], qrow[d], acc);
            }
        }
        acc = warp_sum(acc);
        if (lane_d == 0) {
            const float qv = acc * scale_l2;
            if (!isfinite(acc) || !isfinite(qv)) {
                atomicOr(a.status, kStatusInvalidStepState);
                qz_out[p] = NAN;
            } else {
                qz_out[p] = qv;
            }
        }
    }
}

__device__ inline bool load_qz_smem(const ScoreArgs &a, int kvh, int s, int group, float *qz,
                                    int tid) {
    const size_t ml_floats =
        (size_t)a.n_kv_head * (size_t)a.n_samples * (size_t)a.n_splits * (size_t)group * 2u;
    const int pairs = group * a.rank;
    const float *qz_in =
        a.partials + ml_floats + ((size_t)kvh * (size_t)a.n_samples + (size_t)s) * (size_t)pairs;
    int bad = 0;
    for (int p = tid; p < pairs; p += kScoreThreads) {
        const float v = qz_in[p];
        if (!isfinite(v)) bad = 1;
        qz[p] = v;
    }
    return !__syncthreads_or(bad);
}

__global__ void sparse_block_sketch_score_qz_k(ScoreArgs a) {
    const int kvh = blockIdx.x, s = blockIdx.y, tid = threadIdx.x;
    const int warp_id = tid >> 5, lane_d = tid & 31;
    const int group = a.n_q_head / a.n_kv_head;
    const size_t ml_floats =
        (size_t)a.n_kv_head * (size_t)a.n_samples * (size_t)a.n_splits * (size_t)group * 2u;
    const int pairs = group * a.rank;
    float *qz_out =
        a.partials + ml_floats + ((size_t)kvh * (size_t)a.n_samples + (size_t)s) * (size_t)pairs;
    compute_qz_global(a, kvh, s, group, qz_out, warp_id, lane_d);
}

__global__ void sparse_block_sketch_score_pass1_k(ScoreArgs a) {
    const int kvh = blockIdx.x, s = blockIdx.y, split = blockIdx.z, tid = threadIdx.x;
    const int warp_id = tid >> 5, lane_d = tid & 31;
    const int group = a.n_q_head / a.n_kv_head;
    const size_t part_base =
        (((size_t)kvh * (size_t)a.n_samples + (size_t)s) * (size_t)a.n_splits + (size_t)split) *
        (size_t)group * 2u;
    float *p_out = a.partials + part_base;

    extern __shared__ float smem[];
    float *qz = smem;
    float *warp_m = qz + group * a.rank;
    float *warp_s = warp_m + group * kScoreWarps;

    const int chunk = (a.past_blocks + a.n_splits - 1) / a.n_splits;
    const int b_begin = split * chunk;
    const int b_end = min(b_begin + chunk, a.past_blocks);
    if (b_begin >= b_end) {
        if (tid == 0) {
            for (int lane = 0; lane < group; ++lane) {
                p_out[lane * 2] = -INFINITY;
                p_out[lane * 2 + 1] = 0.f;
            }
        }
        return;
    }

    if (!load_qz_smem(a, kvh, s, group, qz, tid)) {
        if (tid == 0) {
            atomicOr(a.status, kStatusInvalidStepState);
            for (int lane = 0; lane < group; ++lane) {
                p_out[lane * 2] = NAN;
                p_out[lane * 2 + 1] = 0.f;
            }
        }
        return;
    }

    const __half *plane = a.bounds + (size_t)kvh * a.blocks * 2 * a.rank;
    const bool use_vec8 = (a.rank & 7) == 0 && (((uintptr_t)a.bounds & 15u) == 0u);
    float lm[kMaxGroup], ls[kMaxGroup];
    if (!scan_bounds_stats(plane, qz, group, a.rank, use_vec8, b_begin, b_end, tid, lm, ls)) {
        if (tid == 0) {
            atomicOr(a.status, kStatusInvalidStepState);
            for (int lane = 0; lane < group; ++lane) {
                p_out[lane * 2] = NAN;
                p_out[lane * 2 + 1] = 0.f;
            }
        }
        return;
    }

    for (int lane = 0; lane < group; ++lane) {
        const float wm = warp_max(lm[lane]);
        if (lane_d == 0) warp_m[lane * kScoreWarps + warp_id] = wm;
    }
    __syncthreads();
    for (int lane = 0; lane < group; ++lane) {
        float ml = -INFINITY;
#pragma unroll
        for (int w = 0; w < kScoreWarps; ++w) {
            ml = fmaxf(ml, warp_m[lane * kScoreWarps + w]);
        }
        const float contrib = (lm[lane] == -INFINITY) ? 0.f : ls[lane] * exp2f(lm[lane] - ml);
        const float ws = warp_sum(contrib);
        if (lane_d == 0) warp_s[lane * kScoreWarps + warp_id] = ws;
        if (tid == 0) p_out[lane * 2] = ml;
    }
    __syncthreads();
    if (tid == 0) {
        for (int lane = 0; lane < group; ++lane) {
            float total = 0.f;
#pragma unroll
            for (int w = 0; w < kScoreWarps; ++w) total += warp_s[lane * kScoreWarps + w];
            if (!isfinite(total) || total <= 0.f) {
                atomicOr(a.status, kStatusInvalidStepState);
                p_out[lane * 2] = NAN;
                p_out[lane * 2 + 1] = 0.f;
            } else {
                p_out[lane * 2 + 1] = total;
            }
        }
    }
}

__global__ void sparse_block_sketch_score_pass2_k(ScoreArgs a) {
    const int kvh = blockIdx.x, s = blockIdx.y, split = blockIdx.z, tid = threadIdx.x;
    const int warp_id = tid >> 5, lane_d = tid & 31;
    const int group = a.n_q_head / a.n_kv_head;
    const int chunk = (a.past_blocks + a.n_splits - 1) / a.n_splits;
    const int b_begin = split * chunk;
    const int b_end = min(b_begin + chunk, a.past_blocks);
    if (b_begin >= b_end) return;

    extern __shared__ float smem[];
    float *qz = smem;
    float *m_sh = qz + group * a.rank;
    float *inv_s = m_sh + group;

    const size_t head_sample_base =
        ((size_t)kvh * (size_t)a.n_samples + (size_t)s) * (size_t)a.n_splits * (size_t)group * 2u;
    const float *p_in = a.partials + head_sample_base;

    int bad = 0;
    for (int lane = warp_id; lane < group; lane += kScoreWarps) {
        float m0 = -INFINITY, l0 = 0.f, m1 = -INFINITY, l1 = 0.f;
        int lbad = 0;
        if (lane_d < a.n_splits) {
            m0 = p_in[((size_t)lane_d * group + lane) * 2u];
            l0 = p_in[((size_t)lane_d * group + lane) * 2u + 1u];
            if (!isfinite(l0) || l0 < 0.f || (m0 == -INFINITY ? l0 != 0.f : !isfinite(m0))) {
                lbad = 1;
            }
        }
        const int sp1 = lane_d + kWarp;
        if (sp1 < a.n_splits) {
            m1 = p_in[((size_t)sp1 * group + lane) * 2u];
            l1 = p_in[((size_t)sp1 * group + lane) * 2u + 1u];
            if (!isfinite(l1) || l1 < 0.f || (m1 == -INFINITY ? l1 != 0.f : !isfinite(m1))) {
                lbad = 1;
            }
        }
        if (__any_sync(0xffffffffu, lbad)) {
            bad = 1;
        } else {
            const float ml = warp_max(fmaxf(m0, m1));
            if (!isfinite(ml)) {
                bad = 1;
            } else {
                float c = 0.f;
                if (m0 != -INFINITY) c += l0 * exp2f(m0 - ml);
                if (m1 != -INFINITY) c += l1 * exp2f(m1 - ml);
                const float total = warp_sum(c);
                if (!isfinite(total) || total <= 0.f) {
                    bad = 1;
                } else if (lane_d == 0) {
                    m_sh[lane] = ml;
                    inv_s[lane] = 1.f / total;
                }
            }
        }
    }
    if (__syncthreads_or(bad)) {
        if (tid == 0) atomicOr(a.status, kStatusInvalidStepState);
        return;
    }

    if (!load_qz_smem(a, kvh, s, group, qz, tid)) {
        if (tid == 0) atomicOr(a.status, kStatusInvalidStepState);
        return;
    }
    const __half *plane = a.bounds + (size_t)kvh * a.blocks * 2 * a.rank;
    const bool use_vec8 = (a.rank & 7) == 0 && (((uintptr_t)a.bounds & 15u) == 0u);
    write_scores_range(a, plane, qz, m_sh, inv_s, kvh, group, use_vec8, b_begin, b_end, tid);
}

bool aligned_to(const void *p, uintptr_t n) { return ((uintptr_t)p & (n - 1)) == 0; }

bool valid_append_geom(int rows, int n_kv_head, int head_dim, int rank, int cells,
                       int block_tokens, int blocks) {
    return rows >= 1 && n_kv_head >= 1 && n_kv_head <= kMaxKvHeads && head_dim >= kMinHead &&
           head_dim <= kMaxHead && head_dim % kWarp == 0 && rank >= 2 && rank <= kMaxRank &&
           rank <= head_dim && (rank & 1) == 0 && cells >= rows && cells <= kMaxCells &&
           block_tokens >= 1 && block_tokens <= cells && blocks >= 1 && blocks <= kMaxBlocks &&
           blocks == (int)(((long long)cells + block_tokens - 1) / block_tokens);
}

Failure launch_append(const AppendArgs &a, cudaStream_t s) {
    Failure failure;
    const dim3 grid(a.n_kv_head, a.m);
    if (a.head_dim == 64) {
        sparse_block_sketch_append_fixed_k<2><<<grid, kWarp, 0, s>>>(a);
    } else if (a.head_dim == 128) {
        sparse_block_sketch_append_fixed_k<4><<<grid, kWarp, 0, s>>>(a);
    } else if (a.head_dim == 256) {
        sparse_block_sketch_append_fixed_k<8><<<grid, kWarp, 0, s>>>(a);
    } else {
        sparse_block_sketch_append_k<<<grid, kWarp, 0, s>>>(a);
    }
    failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
    return failure;
}

Failure launch_append_fused(const AppendFusedArgs &a, cudaStream_t s) {
    Failure failure;
    const dim3 grid(a.n_kv_head, a.m);
    if (a.head_dim == 64) {
        sparse_block_sketch_append_fused_fixed_k<2><<<grid, kWarp, 0, s>>>(a);
    } else if (a.head_dim == 128) {
        sparse_block_sketch_append_fused_fixed_k<4><<<grid, kWarp, 0, s>>>(a);
    } else if (a.head_dim == 256) {
        sparse_block_sketch_append_fused_fixed_k<8><<<grid, kWarp, 0, s>>>(a);
    } else {
        sparse_block_sketch_append_fused_k<<<grid, kWarp, 0, s>>>(a);
    }
    failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
    return failure;
}

template <bool kWriteSketch>
Failure launch_append_chunk_coop(const AppendFusedArgs &a, cudaStream_t s) {
    Failure failure;
    const int blk_last = (int)(((long long)a.pos0 + (long long)a.m - 1) / a.block_tokens);
    const int n_blks = blk_last - a.blk_first + 1;
    const int span = (a.block_tokens < a.m) ? a.block_tokens : a.m;
    const int n_warps = (span >= 16) ? 4 : 1;
    const long long base_ctas = (long long)a.n_kv_head * n_blks;
    const int max_split = (span >= n_warps * 2) ? (span / (n_warps * 2)) : 1;
    const int capped_max = (max_split > 32) ? 32 : max_split;
    const long long want_split = (1024 + base_ctas - 1) / base_ctas;
    const int split_z = (int)((want_split < capped_max) ? ((want_split < 1) ? 1 : want_split)
                                                        : capped_max);
    const int threads = n_warps * kWarp;
    const int shared = n_warps * 2 * a.rank * (int)sizeof(unsigned int);
    const dim3 grid(a.n_kv_head, n_blks, split_z);
    if (a.head_dim == 64) {
        sparse_block_sketch_append_chunk_coop_fixed_k<2, kWriteSketch>
            <<<grid, threads, shared, s>>>(a);
    } else if (a.head_dim == 128) {
        sparse_block_sketch_append_chunk_coop_fixed_k<4, kWriteSketch>
            <<<grid, threads, shared, s>>>(a);
    } else if (a.head_dim == 256) {
        sparse_block_sketch_append_chunk_coop_fixed_k<8, kWriteSketch>
            <<<grid, threads, shared, s>>>(a);
    } else {
        sparse_block_sketch_append_chunk_coop_k<kWriteSketch><<<grid, threads, shared, s>>>(a);
    }
    failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
    return failure;
}

}  // namespace

extern "C" int inference_cuda_sparse_block_sketch_reset_launch(
    const inference_cuda_sparse_block_sketch_reset_args *in, void *stream, int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (in == NULL || in->bounds == NULL || !aligned_to(in->bounds, 4) || in->n_kv_head < 1 ||
            in->n_kv_head > kMaxKvHeads || in->blocks < 1 || in->blocks > kMaxBlocks ||
            in->rank < 2 || in->rank > kMaxRank || (in->rank & 1) != 0 || in->blk_begin < 0 ||
            in->blk_end <= in->blk_begin || in->blk_end > in->blocks) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        const int pairs = in->rank / 2;
        const long long total = (long long)(in->blk_end - in->blk_begin) * pairs;
        const long long grid_y = (total + kScoreThreads - 1) / kScoreThreads;
        if (grid_y > 65535) return INFERENCE_CUDA_INVALID_ARGUMENT;
        Failure failure;
        const dim3 grid(in->n_kv_head, (unsigned int)grid_y);
        sparse_block_sketch_reset_k<<<grid, kScoreThreads, 0, (cudaStream_t)stream>>>(
            (unsigned int *)in->bounds, in->n_kv_head, in->blocks, pairs, in->blk_begin,
            in->blk_end);
        failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
        report_stage(out_stage, failure.stage);
        return (int)failure.err;
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

extern "C" int inference_cuda_sparse_block_sketch_append_launch(
    const inference_cuda_sparse_block_sketch_append_args *in, void *stream, int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (in == NULL || in->k == NULL || in->basis == NULL || in->bounds == NULL ||
            in->pos == NULL || in->status == NULL || !aligned_to(in->k, 4) ||
            !aligned_to(in->basis, 4) || !aligned_to(in->bounds, 4) || !aligned_to(in->pos, 4) ||
            !aligned_to(in->status, 4) || in->m > kMaxM ||
            !valid_append_geom(in->m, in->n_kv_head, in->head_dim, in->rank, in->cells,
                               in->block_tokens, in->blocks)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        AppendArgs a = {};
        a.k = (const float *)in->k;
        a.basis = (const float *)in->basis;
        a.bounds_u32 = (unsigned int *)in->bounds;
        a.pos_dev = (const int *)in->pos;
        a.status = (int *)in->status;
        a.m = in->m;
        a.n_kv_head = in->n_kv_head;
        a.head_dim = in->head_dim;
        a.rank = in->rank;
        a.cells = in->cells;
        a.block_tokens = in->block_tokens;
        a.blocks = in->blocks;
        const Failure failure = launch_append(a, (cudaStream_t)stream);
        report_stage(out_stage, failure.stage);
        return (int)failure.err;
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

extern "C" int inference_cuda_sparse_block_sketch_append_chunk_launch(
    const inference_cuda_sparse_block_sketch_append_chunk_args *in, void *stream, int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (in == NULL || in->k == NULL || in->basis == NULL || in->bounds == NULL ||
            !aligned_to(in->k, 4) || !aligned_to(in->basis, 4) || !aligned_to(in->bounds, 4) ||
            in->t > kMaxChunk || in->pos0 < 0 || (long long)in->pos0 + in->t > in->cells ||
            !valid_append_geom(in->t, in->n_kv_head, in->head_dim, in->rank, in->cells,
                               in->block_tokens, in->blocks)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        AppendFusedArgs a = {};
        a.k = (const float *)in->k;
        a.basis = (const float *)in->basis;
        a.sketch = nullptr;
        a.bounds_u32 = (unsigned int *)in->bounds;
        a.pos0 = in->pos0;
        a.blk_first = in->pos0 / in->block_tokens;
        a.m = in->t;
        a.n_kv_head = in->n_kv_head;
        a.head_dim = in->head_dim;
        a.rank = in->rank;
        a.cells = in->cells;
        a.block_tokens = in->block_tokens;
        a.blocks = in->blocks;
        const Failure failure = launch_append_chunk_coop<false>(a, (cudaStream_t)stream);
        report_stage(out_stage, failure.stage);
        return (int)failure.err;
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

extern "C" int inference_cuda_sparse_block_sketch_append_fused_launch(
    const inference_cuda_sparse_block_sketch_append_fused_args *in, void *stream, int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (in == NULL || in->k == NULL || in->basis == NULL || in->sketch == NULL ||
            in->bounds == NULL || in->pos == NULL || in->status == NULL || !aligned_to(in->k, 4) ||
            !aligned_to(in->basis, 4) || !aligned_to(in->sketch, 4) || !aligned_to(in->bounds, 4) ||
            !aligned_to(in->pos, 4) || !aligned_to(in->status, 4) || in->m > kMaxM ||
            !valid_append_geom(in->m, in->n_kv_head, in->head_dim, in->rank, in->cells,
                               in->block_tokens, in->blocks)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        AppendFusedArgs a = {};
        a.k = (const float *)in->k;
        a.basis = (const float *)in->basis;
        a.sketch = (__half *)in->sketch;
        a.bounds_u32 = (unsigned int *)in->bounds;
        a.pos_dev = (const int *)in->pos;
        a.status = (int *)in->status;
        a.m = in->m;
        a.n_kv_head = in->n_kv_head;
        a.head_dim = in->head_dim;
        a.rank = in->rank;
        a.cells = in->cells;
        a.block_tokens = in->block_tokens;
        a.blocks = in->blocks;
        const Failure failure = launch_append_fused(a, (cudaStream_t)stream);
        report_stage(out_stage, failure.stage);
        return (int)failure.err;
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

extern "C" int inference_cuda_sparse_block_sketch_append_chunk_fused_launch(
    const inference_cuda_sparse_block_sketch_append_chunk_fused_args *in, void *stream,
    int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (in == NULL || in->k == NULL || in->basis == NULL || in->sketch == NULL ||
            in->bounds == NULL || !aligned_to(in->k, 4) || !aligned_to(in->basis, 4) ||
            !aligned_to(in->sketch, 4) || !aligned_to(in->bounds, 4) || in->t > kMaxChunk ||
            in->pos0 < 0 || (long long)in->pos0 + in->t > in->cells ||
            !valid_append_geom(in->t, in->n_kv_head, in->head_dim, in->rank, in->cells,
                               in->block_tokens, in->blocks)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        AppendFusedArgs a = {};
        a.k = (const float *)in->k;
        a.basis = (const float *)in->basis;
        a.sketch = (__half *)in->sketch;
        a.bounds_u32 = (unsigned int *)in->bounds;
        a.pos0 = in->pos0;
        a.blk_first = in->pos0 / in->block_tokens;
        a.m = in->t;
        a.n_kv_head = in->n_kv_head;
        a.head_dim = in->head_dim;
        a.rank = in->rank;
        a.cells = in->cells;
        a.block_tokens = in->block_tokens;
        a.blocks = in->blocks;
        const Failure failure = launch_append_chunk_coop<true>(a, (cudaStream_t)stream);
        report_stage(out_stage, failure.stage);
        return (int)failure.err;
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

extern "C" int inference_cuda_sparse_block_sketch_score_launch(
    const inference_cuda_sparse_block_sketch_score_args *in, void *stream, int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (in == NULL || in->q == NULL || in->basis == NULL || in->bounds == NULL ||
            in->block_scores == NULL || in->status == NULL || !aligned_to(in->q, 4) ||
            !aligned_to(in->basis, 4) || !aligned_to(in->bounds, 4) ||
            !aligned_to(in->block_scores, 4) || !aligned_to(in->status, 4)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        const int group = in->n_kv_head >= 1 ? in->n_q_head / in->n_kv_head : 0;
        const long long q_row = (long long)in->n_q_head * in->head_dim;
        if (in->n_samples < 1 || in->n_samples > kMaxSamples || in->n_kv_head < 1 ||
            in->n_kv_head > kMaxKvHeads || group < 1 || group > kMaxGroup ||
            group * in->n_kv_head != in->n_q_head || in->head_dim < kMinHead ||
            in->head_dim > kMaxHead || in->head_dim % kWarp != 0 || in->rank < 2 ||
            in->rank > kMaxRank || in->rank > in->head_dim || (in->rank & 1) != 0 ||
            group * in->rank > kMaxProjection || in->blocks < 1 || in->blocks > kMaxBlocks ||
            in->past_blocks < 1 || in->past_blocks > in->blocks ||
            (in->n_samples > 1 && in->q_stride_floats < q_row) ||
            (in->q_total_rows != 0 &&
             (in->n_samples <= 1 || in->q_total_rows < in->n_samples)) ||
            !isfinite(in->scale) || !(in->scale > 0.f)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        Failure failure;
        const size_t score_bytes = (size_t)in->n_kv_head * (size_t)in->blocks * sizeof(float);
        failure.record(cudaMemsetAsync(in->block_scores, 0, score_bytes, (cudaStream_t)stream),
                       INFERENCE_CUDA_STAGE_LAUNCH);
        if (failure.err != INFERENCE_CUDA_OK) {
            report_stage(out_stage, failure.stage);
            return (int)failure.err;
        }
        ScoreArgs a = {};
        a.q = (const float *)in->q;
        a.basis = (const float *)in->basis;
        a.bounds = (const __half *)in->bounds;
        a.block_scores = (float *)in->block_scores;
        a.status = (int *)in->status;
        a.partials = nullptr;
        a.n_samples = in->n_samples;
        a.q_stride_floats = in->q_stride_floats;
        a.n_q_head = in->n_q_head;
        a.n_kv_head = in->n_kv_head;
        a.head_dim = in->head_dim;
        a.rank = in->rank;
        a.blocks = in->blocks;
        a.past_blocks = in->past_blocks;
        a.scale = in->scale;
        a.q_total_rows = in->q_total_rows;
        a.n_splits = 1;
        const int shared = (group * (a.rank + 2 * kScoreWarps + 2)) * (int)sizeof(float);
        const dim3 grid(a.n_kv_head, a.n_samples);
        sparse_block_sketch_score_k<<<grid, kScoreThreads, shared, (cudaStream_t)stream>>>(a);
        failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
        report_stage(out_stage, failure.stage);
        return (int)failure.err;
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

extern "C" int inference_cuda_sparse_block_sketch_score_split_launch(
    const inference_cuda_sparse_block_sketch_score_split_args *in, void *stream, int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (!in || !stream || !in->q || !in->basis || !in->bounds || !in->block_scores ||
            !in->status || !in->partials || !aligned_to(in->q, 4) || !aligned_to(in->basis, 4) ||
            !aligned_to(in->bounds, 4) || !aligned_to(in->block_scores, 4) ||
            !aligned_to(in->status, 4) || !aligned_to(in->partials, 4)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        const int group = in->n_kv_head >= 1 ? in->n_q_head / in->n_kv_head : 0;
        const long long q_row = (long long)in->n_q_head * in->head_dim;
        if (in->n_samples < 1 || in->n_samples > kMaxSamples || in->n_kv_head < 1 ||
            in->n_kv_head > kMaxKvHeads || group < 1 || group > kMaxGroup ||
            group * in->n_kv_head != in->n_q_head || in->head_dim < kMinHead ||
            in->head_dim > kMaxHead || in->head_dim % kWarp != 0 || in->rank < 2 ||
            in->rank > kMaxRank || in->rank > in->head_dim || (in->rank & 1) != 0 ||
            group * in->rank > kMaxProjection || in->blocks < 1 || in->blocks > kMaxBlocks ||
            in->past_blocks < 1 || in->past_blocks > in->blocks || in->n_splits < 1 ||
            in->n_splits > kMaxScoreSplits ||
            (in->n_samples > 1 && in->q_stride_floats < q_row) ||
            (in->q_total_rows != 0 &&
             (in->n_samples <= 1 || in->q_total_rows < in->n_samples)) ||
            !isfinite(in->scale) || !(in->scale > 0.f)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        Failure failure;
        if (in->n_samples > 1 || in->past_blocks < in->blocks) {
            const size_t score_bytes = (size_t)in->n_kv_head * (size_t)in->blocks * sizeof(float);
            failure.record(cudaMemsetAsync(in->block_scores, 0, score_bytes, (cudaStream_t)stream),
                           INFERENCE_CUDA_STAGE_LAUNCH);
            if (failure.err != INFERENCE_CUDA_OK) {
                report_stage(out_stage, failure.stage);
                return (int)failure.err;
            }
        }
        ScoreArgs a = {};
        a.q = (const float *)in->q;
        a.basis = (const float *)in->basis;
        a.bounds = (const __half *)in->bounds;
        a.block_scores = (float *)in->block_scores;
        a.status = (int *)in->status;
        a.partials = (float *)in->partials;
        a.n_samples = in->n_samples;
        a.q_stride_floats = in->q_stride_floats;
        a.n_q_head = in->n_q_head;
        a.n_kv_head = in->n_kv_head;
        a.head_dim = in->head_dim;
        a.rank = in->rank;
        a.blocks = in->blocks;
        a.past_blocks = in->past_blocks;
        a.scale = in->scale;
        a.q_total_rows = in->q_total_rows;
        a.n_splits = in->n_splits;
        const int shared1 = (group * (a.rank + 2 * kScoreWarps)) * (int)sizeof(float);
        const int shared2 = (group * (a.rank + 2)) * (int)sizeof(float);
        const dim3 qz_grid(a.n_kv_head, a.n_samples);
        const dim3 grid(a.n_kv_head, a.n_samples, a.n_splits);
        sparse_block_sketch_score_qz_k<<<qz_grid, kScoreThreads, 0, (cudaStream_t)stream>>>(a);
        failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
        if (failure.err == INFERENCE_CUDA_OK) {
            sparse_block_sketch_score_pass1_k<<<grid, kScoreThreads, shared1,
                                                (cudaStream_t)stream>>>(a);
            failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
        }
        if (failure.err == INFERENCE_CUDA_OK) {
            sparse_block_sketch_score_pass2_k<<<grid, kScoreThreads, shared2,
                                                (cudaStream_t)stream>>>(a);
            failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
        }
        report_stage(out_stage, failure.stage);
        return (int)failure.err;
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}
