/*
 * Shared device helpers for the in-house resident quantized matvec kernels
 * (matvec_q{4k,5k,6k,80,50,40,3k}.cu and matvec_expert_q.cu).
 *
 * Reuses resident/k4_scales.cuh for the Q4_K / Q5_K 6-bit scale-and-min packing and
 * never redefines it. Keeps alignment-safe loads explicit:
 * - Q4_K (144 B) and Q5_K (176 B) are 16-byte aligned per block whenever w is 16-byte aligned.
 * - Q4_0 (18 B), Q5_0 (22 B), Q8_0 (34 B), Q3_K (110 B), and Q6_K (210 B) are 2-byte aligned per
 *   block and use matvec_u32_align2* unless a caller proves wider alignment.
 *
 * All functions are original to fifi and pure CUDA intrinsics.
 */
#ifndef INFERENCE_CUDA_RESIDENT_MATVEC_COMMON_CUH
#define INFERENCE_CUDA_RESIDENT_MATVEC_COMMON_CUH

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdlib>
#include <stddef.h>
#include <stdint.h>

#include "l2_policy.cuh"
#include "resident/env_switch.cuh"
#include "resident/k4_scales.cuh"

namespace fifi_matvec {

constexpr int kQ81BlockBytes = 36; /* fp16 d, fp16 s, 32 int8 quants */

inline bool aligned(const void *p, size_t alignment) {
    return (reinterpret_cast<uintptr_t>(p) % alignment) == 0u;
}

inline bool range_ok(const void *p, size_t bytes) {
    const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
    return addr <= UINTPTR_MAX - bytes;
}

inline bool apart(const void *a, size_t a_bytes, const void *b, size_t b_bytes) {
    if (!range_ok(a, a_bytes) || !range_ok(b, b_bytes)) {
        return false;
    }
    const uintptr_t sa = reinterpret_cast<uintptr_t>(a);
    const uintptr_t sb = reinterpret_cast<uintptr_t>(b);
    return sa + a_bytes <= sb || sb + b_bytes <= sa;
}

__device__ __forceinline__ float half_at(const unsigned char *p) {
    return __half2float(*reinterpret_cast<const __half *>(p));
}

__device__ __forceinline__ float half_at_ldg(const unsigned char *p) {
    return __half2float(__ldg(reinterpret_cast<const __half *>(p)));
}

__device__ __forceinline__ __half2 half2_at_ldg(const unsigned char *p) {
    return __ldg(reinterpret_cast<const __half2 *>(p));
}

__device__ __forceinline__ float half_lo(uint32_t packed) {
    return __half2float(__ushort_as_half(static_cast<unsigned short>(packed & 0xFFFFu)));
}

__device__ __forceinline__ float half_hi(uint32_t packed) {
    return __half2float(__ushort_as_half(static_cast<unsigned short>(packed >> 16)));
}

/* UB-free 32-bit load for 2-byte-aligned quantized blocks. */
__device__ __forceinline__ uint32_t u32_align2(const unsigned char *p) {
    const uint16_t *q = reinterpret_cast<const uint16_t *>(p);
    return static_cast<uint32_t>(q[0]) | (static_cast<uint32_t>(q[1]) << 16);
}

__device__ __forceinline__ uint32_t u32_align2_ldg(const unsigned char *p) {
    const uint16_t *q = reinterpret_cast<const uint16_t *>(p);
    return static_cast<uint32_t>(__ldg(&q[0])) | (static_cast<uint32_t>(__ldg(&q[1])) << 16);
}

/* Streaming (evict-first) variants for one-shot unshared weight code payloads so dense/MoE
 * matvec sweeps do not evict hot activations or KV cache lines from L2. Warp-shared headers
 * and scales stay on normal/L1-cached loads.
 *
 * For 2-byte-aligned u16 weight loads on sm_80+, __ldcs sets L1::evict_first which evicts
 * active 32 B sectors mid-block across strided Q5_0/Q8_0/Q4_0/IQ* blocks (measured -30% on
 * Q8_0 GLU). Using ld.global.nc.L1::evict_last.L2::cache_hint.u16 keeps the sector resident
 * in L1 for the remaining u16 loads in the block while still marking the line L2::evict_first. */
__device__ __forceinline__ uint64_t l2_evict_first_policy() {
    return fifi_l2::evict_first_policy();
}

__device__ __forceinline__ uint16_t ld_u16_nc_l2ef(const uint16_t *p) {
    return fifi_l2::ld_u16_nc_evict_first(p);
}

__device__ __forceinline__ uint32_t u32_align2_ldcs(const unsigned char *p) {
    const uint16_t *q = reinterpret_cast<const uint16_t *>(p);
    return static_cast<uint32_t>(ld_u16_nc_l2ef(&q[0])) |
           (static_cast<uint32_t>(ld_u16_nc_l2ef(&q[1])) << 16);
}

__device__ __forceinline__ uint32_t u32_align2_opt(const unsigned char *p, bool evict_first) {
    return evict_first ? u32_align2_ldcs(p) : u32_align2(p);
}

__device__ __forceinline__ uint32_t u32_align2_ldg_opt(const unsigned char *p, bool evict_first) {
    return evict_first ? u32_align2_ldcs(p) : u32_align2_ldg(p);
}

__device__ __forceinline__ uint2 ld_u2_opt(const uint2 *p, bool evict_first) {
    return evict_first ? __ldcs(p) : *p;
}

__device__ __forceinline__ uint2 ld_u2_ldg_opt(const uint2 *p, bool evict_first) {
    return evict_first ? __ldcs(p) : __ldg(p);
}

__device__ __forceinline__ uint4 ld_u4_opt(const uint4 *p, bool evict_first) {
    return evict_first ? __ldcs(p) : *p;
}

__device__ __forceinline__ uint4 ld_u4_ldg_opt(const uint4 *p, bool evict_first) {
    return evict_first ? __ldcs(p) : __ldg(p);
}

__device__ __forceinline__ uint16_t ld_u16_ldg_opt(const uint16_t *p, bool evict_first) {
    return evict_first ? ld_u16_nc_l2ef(p) : __ldg(p);
}

__device__ __forceinline__ uint32_t ld_u32_ldg_opt(const uint32_t *p, bool evict_first) {
    return evict_first ? fifi_l2::ld_u32_nc_evict_first(p) : __ldg(p);
}

/* Branchless little-endian 8-byte load from a 2-byte-aligned global address strictly within
 * [p, p + 8): emits one aligned u32 load plus two u16 loads instead of four u16 loads.
 * Global-memory evict_first/__ldg counterpart to gguf_decode.cuh::load_words<2> (which must
 * accept __shared__ pointers for gemm_dq.cu where ld.global.nc is invalid). */
__device__ __forceinline__ void load_u32x2_align2_ldg_opt(const unsigned char *p, uint32_t &q0,
                                                          uint32_t &q1, bool evict_first) {
    const uintptr_t off2 = reinterpret_cast<uintptr_t>(p) & 2u;
    const uint32_t mid =
        ld_u32_ldg_opt(reinterpret_cast<const uint32_t *>(p + off2), evict_first);
    const uint32_t lo = static_cast<uint32_t>(
        ld_u16_ldg_opt(reinterpret_cast<const uint16_t *>(off2 ? p : (p + 4)), evict_first));
    const uint32_t hi = static_cast<uint32_t>(
        ld_u16_ldg_opt(reinterpret_cast<const uint16_t *>(p + 6), evict_first));
    q0 = off2 ? (lo | (mid << 16)) : mid;
    q1 = (off2 ? (mid >> 16) : lo) | (hi << 16);
}

/* Opt-in switch for L2 evict-first (__ldcs) on unshared resident matvec weight payloads.
 * Default off during qualification; reuses fifi_cuda_env::parse_default_off_named
 * (1/true/on enables, 0/false/off or unset disables, malformed warns and fails closed).
 * Cached once per process. */
inline bool matvec_weight_evict_first_enabled() {
    static const bool enabled = fifi_cuda_env::parse_default_off_named(
        "FIFI_CUDA_MATVEC_WEIGHT_EVICT_FIRST",
        std::getenv("FIFI_CUDA_MATVEC_WEIGHT_EVICT_FIRST"));
    return enabled;
}

/* Load a Q4_K/Q5_K 16-byte header (d, dmin, 12 scale bytes) for sub-block pair
 * (2*chunk, 2*chunk+1). Uses one 16-byte uint4 load when blk is 16-byte aligned. */
template <bool Aligned16>
__device__ __forceinline__ void load_k4_head_pair(const unsigned char *blk, int chunk,
                                                  float &d, float &dmin,
                                                  unsigned &sc0, unsigned &mn0,
                                                  unsigned &sc1, unsigned &mn1) {
    if constexpr (Aligned16) {
        const uint4 head = __ldg(reinterpret_cast<const uint4 *>(blk));
        d = half_lo(head.x);
        dmin = half_hi(head.x);
        scale_min_k4(head, 2 * chunk, sc0, mn0);
        scale_min_k4(head, 2 * chunk + 1, sc1, mn1);
    } else {
        d = half_at_ldg(blk);
        dmin = half_at_ldg(blk + 2);
        scale_min_k4(blk + 4, 2 * chunk, sc0, mn0);
        scale_min_k4(blk + 4, 2 * chunk + 1, sc1, mn1);
    }
}

/* Load a Q4_K/Q5_K 16-byte header for a single 32-value sub-block `sub8` (0..7). */
template <bool Aligned16>
__device__ __forceinline__ void load_k4_head_sub(const unsigned char *blk, int sub8,
                                                 float &d, float &dmin,
                                                 unsigned &sc, unsigned &mn) {
    if constexpr (Aligned16) {
        const uint4 head = __ldg(reinterpret_cast<const uint4 *>(blk));
        d = half_lo(head.x);
        dmin = half_hi(head.x);
        scale_min_k4(head, sub8, sc, mn);
    } else {
        d = half_at_ldg(blk);
        dmin = half_at_ldg(blk + 2);
        scale_min_k4(blk + 4, sub8, sc, mn);
    }
}

/* Load two consecutive q8_1 8-byte activation slices across a sub-block pair (2*chunk, 2*chunk+1).
 * When x_q8 is 8-byte aligned and x_row_bytes is a multiple of 8, `act0` starts on an 8-byte
 * boundary (stride 72 B) so `act1 + 4` sits at +40 B (8-byte aligned for `int2`). */
template <bool AlignedX8>
__device__ __forceinline__ void load_q8_1_pair(const unsigned char *act0, int pair,
                                               int &a0, int &a1, int &a2, int &a3,
                                               float &dx0, float &dx1) {
    const unsigned char *act1 = act0 + kQ81BlockBytes;
    const int *aq0 = reinterpret_cast<const int *>(act0 + 4);
    const int *aq1 = reinterpret_cast<const int *>(act1 + 4);
    a0 = __ldg(&aq0[2 * pair]);
    a1 = __ldg(&aq0[2 * pair + 1]);
    if constexpr (AlignedX8) {
        const int2 words = __ldg(reinterpret_cast<const int2 *>(aq1) + pair);
        a2 = words.x;
        a3 = words.y;
    } else {
        a2 = __ldg(&aq1[2 * pair]);
        a3 = __ldg(&aq1[2 * pair + 1]);
    }
    dx0 = half_at_ldg(act0);
    dx1 = half_at_ldg(act1);
}

/* Exchange a uint4 payload with the neighbor lane (lane ^ 1) within `mask`. */
__device__ __forceinline__ uint4 shfl_xor_uint4(unsigned mask, const uint4 &v, int lane_mask) {
    return make_uint4(__shfl_xor_sync(mask, v.x, lane_mask, 32),
                      __shfl_xor_sync(mask, v.y, lane_mask, 32),
                      __shfl_xor_sync(mask, v.z, lane_mask, 32),
                      __shfl_xor_sync(mask, v.w, lane_mask, 32));
}

template <int Lanes>
__device__ __forceinline__ float subwarp_reduce_sum(unsigned mask, float v) {
#pragma unroll
    for (int off = Lanes >> 1; off >= 1; off >>= 1) {
        v += __shfl_xor_sync(mask, v, off, 32);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    return subwarp_reduce_sum<32>(0xFFFFFFFFu, v);
}

/* Shared CTA epilogue for dense matvec kernels with WarpsPerRow in {1, 2, 4} and RowsPerWarp in {1, 2}.
 * Preserves column-invariance because every column reduces identically across lanes and shares. */
template <int Warps, int WarpsPerRow, int RowsPerWarp, int NCols>
__device__ __forceinline__ void finish_cta_rows(float (&acc)[RowsPerWarp][NCols],
                                                float (&ws)[Warps][RowsPerWarp][NCols],
                                                int warp, int lane, int share, int row0,
                                                int rows, bool live0, bool live1, float *y) {
#pragma unroll
    for (int r = 0; r < RowsPerWarp; ++r) {
#pragma unroll
        for (int col = 0; col < NCols; ++col) {
            const float v = warp_reduce_sum(acc[r][col]);
            if (lane == 0) {
                if constexpr (WarpsPerRow == 1) {
                    if (r == 0 || live1) {
                        y[static_cast<size_t>(col) * rows + row0 + r] = v;
                    }
                } else {
                    ws[warp][r][col] = v;
                }
            }
        }
    }
    if constexpr (WarpsPerRow > 1) {
        /* Every warp in the CTA exits the loop before this barrier. */
        __syncthreads();
        if (lane == 0 && share == 0 && live0) {
#pragma unroll
            for (int r = 0; r < RowsPerWarp; ++r) {
                if (r == 0 || live1) {
#pragma unroll
                    for (int col = 0; col < NCols; ++col) {
                        float sum = 0.0f;
#pragma unroll
                        for (int s = 0; s < WarpsPerRow; ++s) {
                            sum += ws[warp + s][r][col];
                        }
                        y[static_cast<size_t>(col) * rows + row0 + r] = sum;
                    }
                }
            }
        }
    }
}

}  // namespace fifi_matvec

#endif /* INFERENCE_CUDA_RESIDENT_MATVEC_COMMON_CUH */
