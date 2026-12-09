/* Shared compile-time-specialized packed KV append and disjoint-register key-parallel peak
 * split-KV decode attention kernels (`kv_packed_attn.h`).
 *
 * Reuses `hadamard_fwht.cuh` (orthogonal D*H_d transform) and `attn_split_reduce.cuh` (exact
 * split-KV FP32 reduction) while inheriting `attn_q8_peak_part_k`'s zero-spill, 2-blocks/SM
 * disjoint-register key-parallel architecture with:
 *   - Software-pipelined kBatch=8 (kBatch=4 for G=16) `ld.global.cs` loads hiding HBM latency
 *   - 0-ULP 0x4B000000 FP32 unpack across Int4/Int5/Int6/Int8 (zero slow I2F instructions)
 *   - Deferred group-scale multiplication (1 FMUL per head instead of kDpL FMULs per key)
 *     and scalar zero-point factoring for Int4Asym
 *   - Geometries: (D=256, G=8) [Qwen3.6], (D=256, G=4) [SenseNova],
 *                 (D=128, G=8) [Flint],   (D=128, G=16) [MiniCPM5]
 *   - Optional FP16 sink sidecar (`sink_tokens`) guarded at tile granularity so bulk tiles
 *     (`base >= sink_tokens`) execute the zero-branch hot pipelined loop.
 */
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>

#include "abi.h"
#include "device.h"
#include "resident/attn_split_reduce.cuh"
#include "resident/hadamard_fwht.cuh"
#include "resident/kv_packed_attn.h"

namespace {

constexpr int kMaxHeads = 256;
constexpr int kMaxKvHeads = 64;
constexpr int kMaxRows = 65535;
constexpr int kMaxCells = (1 << 30) - 1;
constexpr int kMaxSplits = 128;

constexpr int kModeInt4SymG32 = INFERENCE_CUDA_KV_PACKED_INT4_SYM_G32;
constexpr int kModeInt4SymG64 = INFERENCE_CUDA_KV_PACKED_INT4_SYM_G64;
constexpr int kModeInt4AsymG32 = INFERENCE_CUDA_KV_PACKED_INT4_ASYM_G32;
constexpr int kModeInt6SymG32 = INFERENCE_CUDA_KV_PACKED_INT6_SYM_G32;
constexpr int kModeInt5SymG32 = INFERENCE_CUDA_KV_PACKED_INT5_SYM_G32;
constexpr int kModeInt8SymG32 = INFERENCE_CUDA_KV_PACKED_INT8_SYM_G32;

constexpr uint32_t kF32MagicInt = 0x4B000000u;
constexpr float kF32MagicBase = 8388608.0f;

__device__ __forceinline__ float fmax_nan(float a, float b) {
    const float m = fmaxf(a, b);
    const float n = (b != b) ? b : m;
    return (a != a) ? a : n;
}

__device__ __forceinline__ float fmin_nan(float a, float b) {
    const float m = fminf(a, b);
    const float n = (b != b) ? b : m;
    return (a != a) ? a : n;
}

__device__ __forceinline__ float warp_max_a(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmax_nan(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

__device__ __forceinline__ float warp_min_a(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmin_nan(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

__device__ __forceinline__ float h2f(unsigned short bits) {
    return __half2float(__ushort_as_half(bits));
}

__device__ __forceinline__ uint8_t ld_cs_u8(const void *p) {
    unsigned int r;
    asm volatile("ld.global.cs.u8 %0, [%1];" : "=r"(r) : "l"(p));
    return static_cast<uint8_t>(r);
}

__device__ __forceinline__ uint16_t ld_cs_u16(const void *p) {
    uint16_t r;
    asm volatile("ld.global.cs.u16 %0, [%1];" : "=h"(r) : "l"(p));
    return r;
}

__device__ __forceinline__ uint32_t ld_cs_u32(const void *p) {
    uint32_t r;
    asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(r) : "l"(p));
    return r;
}

__device__ __forceinline__ uint2 ld_cs_u2(const void *p) {
    uint2 r;
    asm volatile("ld.global.cs.v2.u32 {%0, %1}, [%2];" : "=r"(r.x), "=r"(r.y) : "l"(p));
    return r;
}

__device__ __forceinline__ int quant_sym(float x, float scale, unsigned short sbits, int qmax) {
    if (sbits == 0) return 0;
    const int q = __float2int_rn(__fdiv_rn(x, scale));
    return max(-qmax, min(qmax, q));
}

/* Pack one rotated-or-plain plane of length D for one (kv_head, row) into Mode's physical layout. */
template <int D, int Mode>
__device__ __forceinline__ void pack_one_plane(float val, void *lo_ptr, void *hi_ptr,
                                               void *scales_ptr, size_t row_idx,
                                               unsigned char *s_q, float *s_wmax) {
    const int d = threadIdx.x;
    const int warp = d >> 5;
    if constexpr (Mode == kModeInt4SymG32 || Mode == kModeInt4SymG64) {
        constexpr int kGroup = (Mode == kModeInt4SymG64) ? 64 : 32;
        constexpr int kGroups = D / kGroup;
        float amax = warp_max_a(fabsf(val));
        if constexpr (Mode == kModeInt4SymG64) {
            if ((d & 31) == 0) s_wmax[warp] = amax;
            __syncthreads();
            const int pair = warp & ~1;
            amax = fmax_nan(s_wmax[pair], s_wmax[pair + 1]);
            __syncthreads();
        }
        const unsigned short sb = __half_as_ushort(__float2half_rn(__fdiv_rn(amax, 7.0f)));
        const float s = h2f(sb);
        s_q[d] = (unsigned char)(quant_sym(val, s, sb, 7) + 8);
        __syncthreads();
        if (d < D / 2) {
            const size_t at = row_idx * (D / 2) + d;
            ((unsigned char *)lo_ptr)[at] =
                (unsigned char)((s_q[2 * d] & 0x0Fu) | ((s_q[2 * d + 1] & 0x0Fu) << 4));
        }
        if ((d & (kGroup - 1)) == 0) {
            ((unsigned short *)scales_ptr)[row_idx * kGroups + (d / kGroup)] = sb;
        }
        __syncthreads();
    } else if constexpr (Mode == kModeInt4AsymG32) {
        constexpr int kGroups = D / 32;
        const float mn = warp_min_a(val);
        const float mx = warp_max_a(val);
        const unsigned short mb = __half_as_ushort(__float2half_rn(mn));
        const float fmin = h2f(mb);
        const unsigned short sb =
            __half_as_ushort(__float2half_rn(__fdiv_rn(fmaxf(mx - fmin, 0.0f), 15.0f)));
        const float fscale = h2f(sb);
        const int q =
            (sb == 0) ? 0 : max(0, min(15, __float2int_rn(__fdiv_rn(val - fmin, fscale))));
        s_q[d] = (unsigned char)q;
        __syncthreads();
        if (d < D / 2) {
            const size_t at = row_idx * (D / 2) + d;
            ((unsigned char *)lo_ptr)[at] =
                (unsigned char)((s_q[2 * d] & 0x0Fu) | ((s_q[2 * d + 1] & 0x0Fu) << 4));
        }
        if ((d & 31) == 0) {
            const uint32_t packed_sm = (uint32_t)sb | ((uint32_t)mb << 16);
            ((uint32_t *)scales_ptr)[row_idx * kGroups + (d >> 5)] = packed_sm;
        }
        __syncthreads();
    } else if constexpr (Mode == kModeInt6SymG32) {
        constexpr int kGroups = D / 32;
        const float amax = warp_max_a(fabsf(val));
        const unsigned short sb = __half_as_ushort(__float2half_rn(__fdiv_rn(amax, 31.0f)));
        const float s = h2f(sb);
        s_q[d] = (unsigned char)(quant_sym(val, s, sb, 31) + 32);
        __syncthreads();
        if (d < D / 2) {
            const size_t at = row_idx * (D / 2) + d;
            ((unsigned char *)lo_ptr)[at] =
                (unsigned char)((s_q[2 * d] & 0x0Fu) | ((s_q[2 * d + 1] & 0x0Fu) << 4));
        }
        if (d < D / 4) {
            const size_t at = row_idx * (D / 4) + d;
            const unsigned char c0 = (s_q[4 * d + 0] >> 4) & 0x03u;
            const unsigned char c1 = (s_q[4 * d + 1] >> 4) & 0x03u;
            const unsigned char c2 = (s_q[4 * d + 2] >> 4) & 0x03u;
            const unsigned char c3 = (s_q[4 * d + 3] >> 4) & 0x03u;
            ((unsigned char *)hi_ptr)[at] = (unsigned char)(c0 | (c1 << 2) | (c2 << 4) | (c3 << 6));
        }
        if ((d & 31) == 0) {
            ((unsigned short *)scales_ptr)[row_idx * kGroups + (d >> 5)] = sb;
        }
        __syncthreads();
    } else if constexpr (Mode == kModeInt5SymG32) {
        constexpr int kGroups = D / 32;
        const float amax = warp_max_a(fabsf(val));
        const unsigned short sb = __half_as_ushort(__float2half_rn(__fdiv_rn(amax, 15.0f)));
        const float s = h2f(sb);
        s_q[d] = (unsigned char)(quant_sym(val, s, sb, 15) + 16);
        __syncthreads();
        if (d < D / 2) {
            const size_t at = row_idx * (D / 2) + d;
            ((unsigned char *)lo_ptr)[at] =
                (unsigned char)((s_q[2 * d] & 0x0Fu) | ((s_q[2 * d + 1] & 0x0Fu) << 4));
        }
        if (d < D / 8) {
            const size_t at = row_idx * (D / 8) + d;
            unsigned char bits = 0;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                bits |= (unsigned char)(((s_q[8 * d + k] >> 4) & 0x01u) << k);
            }
            ((unsigned char *)hi_ptr)[at] = bits;
        }
        if ((d & 31) == 0) {
            ((unsigned short *)scales_ptr)[row_idx * kGroups + (d >> 5)] = sb;
        }
        __syncthreads();
    } else if constexpr (Mode == kModeInt8SymG32) {
        constexpr int kGroups = D / 32;
        const float amax = warp_max_a(fabsf(val));
        const unsigned short sb = __half_as_ushort(__float2half_rn(__fdiv_rn(amax, 127.0f)));
        const float s = h2f(sb);
        ((signed char *)lo_ptr)[row_idx * D + d] = (signed char)quant_sym(val, s, sb, 127);
        if ((d & 31) == 0) {
            ((unsigned short *)scales_ptr)[row_idx * kGroups + (d >> 5)] = sb;
        }
    }
}

template <int D, int KMode, int VMode>
__global__ void kv_packed_pack_k(inference_cuda_kv_packed_pack_args a) {
    __shared__ float s_fwht[D];
    __shared__ unsigned char s_q[D];
    __shared__ float s_wmax[8];
    const int kvh = blockIdx.x;
    const int t = blockIdx.y;
    const int d = threadIdx.x;
    const int base_pos = (a.pos_ptr != nullptr) ? *(const int *)a.pos_ptr : a.pos0;
    const int abs_pos = base_pos + t;
    if (abs_pos < 0 || abs_pos >= a.cells) {
        if (a.status_ptr != nullptr && d == 0) {
            *(int *)a.status_ptr = 1;
        }
        return;
    }
    const size_t in_at = ((size_t)t * a.n_kv_head + kvh) * D + d;
    const size_t row_idx = (size_t)kvh * a.cells + (size_t)abs_pos;

    float kx = ((const float *)a.k)[in_at];
    float vx = ((const float *)a.v)[in_at];
    if (a.sign_seed != INFERENCE_CUDA_PACKED_HADAMARD_SKIP_SEED) {
        const float sgn = inference::hadamard_rademacher_sign(a.sign_seed, d);
        kx = inference::fwht_block<D>(kx * sgn, s_fwht);
        __syncthreads();
        vx = inference::fwht_block<D>(vx * sgn, s_fwht);
        __syncthreads();
    }

    if (a.sink_tokens > 0 && abs_pos < a.sink_tokens) {
        const size_t sink_at = ((size_t)kvh * a.sink_tokens + (size_t)abs_pos) * D + d;
        ((__half *)a.k_sink)[sink_at] = __float2half_rn(kx);
        ((__half *)a.v_sink)[sink_at] = __float2half_rn(vx);
    }

    pack_one_plane<D, KMode>(kx, a.k_lo, a.k_hi, a.k_scales, row_idx, s_q, s_wmax);
    pack_one_plane<D, VMode>(vx, a.v_lo, a.v_hi, a.v_scales, row_idx, s_q, s_wmax);
}

/* Warp-level dot reduction for G query heads across 32 lanes. */
__device__ __forceinline__ float reduce4(const float (&dots)[4], int lane, int &out_head) {
    float v[4] = {dots[0], dots[1], dots[2], dots[3]};
    float a0 = v[0] + __shfl_xor_sync(0xffffffffu, v[0], 1);
    float a1 = v[1] + __shfl_xor_sync(0xffffffffu, v[1], 1);
    float a2 = v[2] + __shfl_xor_sync(0xffffffffu, v[2], 1);
    float a3 = v[3] + __shfl_xor_sync(0xffffffffu, v[3], 1);
    float b0 = (lane & 1) ? a1 : a0;
    float b1 = (lane & 1) ? a3 : a2;
    b0 += __shfl_xor_sync(0xffffffffu, b0, 2);
    b1 += __shfl_xor_sync(0xffffffffu, b1, 2);
    float c = (lane & 2) ? b1 : b0;
    c += __shfl_xor_sync(0xffffffffu, c, 4);
    c += __shfl_xor_sync(0xffffffffu, c, 8);
    c += __shfl_xor_sync(0xffffffffu, c, 16);
    out_head = lane & 3;
    return c;
}

__device__ __forceinline__ float reduce8(const float (&dots)[8], int lane, int &out_head) {
    float p[4];
    const int b0 = lane & 1;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float mine = b0 ? dots[2 * i + 1] : dots[2 * i];
        const float other = b0 ? dots[2 * i] : dots[2 * i + 1];
        p[i] = mine + __shfl_xor_sync(0xffffffffu, other, 1);
    }
    float q[2];
    const int b1 = (lane >> 1) & 1;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const float mine = b1 ? p[2 * i + 1] : p[2 * i];
        const float other = b1 ? p[2 * i] : p[2 * i + 1];
        q[i] = mine + __shfl_xor_sync(0xffffffffu, other, 2);
    }
    const int b2 = (lane >> 2) & 1;
    const float mine = b2 ? q[1] : q[0];
    const float other = b2 ? q[0] : q[1];
    float s = mine + __shfl_xor_sync(0xffffffffu, other, 4);
    s += __shfl_xor_sync(0xffffffffu, s, 8);
    s += __shfl_xor_sync(0xffffffffu, s, 16);
    out_head = lane & 7;
    return s;
}

__device__ __forceinline__ float reduce16(const float (&dots)[16], int lane, int &out_head) {
    float p[8];
    const int b0 = lane & 1;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float mine = b0 ? dots[2 * i + 1] : dots[2 * i];
        const float other = b0 ? dots[2 * i] : dots[2 * i + 1];
        p[i] = mine + __shfl_xor_sync(0xffffffffu, other, 1);
    }
    float q[4];
    const int b1 = (lane >> 1) & 1;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float mine = b1 ? p[2 * i + 1] : p[2 * i];
        const float other = b1 ? p[2 * i] : p[2 * i + 1];
        q[i] = mine + __shfl_xor_sync(0xffffffffu, other, 2);
    }
    float r[2];
    const int b2 = (lane >> 2) & 1;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const float mine = b2 ? q[2 * i + 1] : q[2 * i];
        const float other = b2 ? q[2 * i] : q[2 * i + 1];
        r[i] = mine + __shfl_xor_sync(0xffffffffu, other, 4);
    }
    const int b3 = (lane >> 3) & 1;
    const float mine = b3 ? r[1] : r[0];
    const float other = b3 ? r[0] : r[1];
    float s = mine + __shfl_xor_sync(0xffffffffu, other, 8);
    s += __shfl_xor_sync(0xffffffffu, s, 16);
    out_head = lane & 15;
    return s;
}

/* Mode-specialized prefetched per-key register payload (avoids dead fields in kBatch arrays). */
template <int D, int Mode>
struct PackedKeyWord {
    uint32_t lo;
    uint32_t sc;
};

template <int D>
struct PackedKeyWord<D, kModeInt6SymG32> {
    uint32_t lo;
    uint32_t hi;
    uint32_t sc;
};

template <int D>
struct PackedKeyWord<D, kModeInt5SymG32> {
    uint32_t lo;
    uint32_t hi;
    uint32_t sc;
};

template <>
struct PackedKeyWord<256, kModeInt8SymG32> {
    uint32_t lo;
    uint32_t lo2;
    uint32_t sc;
};

template <int D, int Mode>
__device__ __forceinline__ PackedKeyWord<D, Mode> fetch_key_word(const void *lo_base,
                                                                 const void *hi_base,
                                                                 const void *scale_base,
                                                                 size_t row, int lane) {
    PackedKeyWord<D, Mode> r;
    if constexpr (Mode == kModeInt4SymG32 || Mode == kModeInt4SymG64) {
        constexpr int kGroup = (Mode == kModeInt4SymG64) ? 64 : 32;
        constexpr int kGroups = D / kGroup;
        constexpr int kScaleShift = (Mode == kModeInt4SymG64)
                                        ? ((D == 256) ? 3 : 4)
                                        : ((D == 256) ? 2 : 3);
        r.sc = ld_cs_u16((const unsigned short *)scale_base + row * kGroups + (lane >> kScaleShift));
        if constexpr (D == 256) {
            r.lo = ld_cs_u32((const uint32_t *)lo_base + row * 32 + lane);
        } else {
            r.lo = ld_cs_u16((const uint16_t *)lo_base + row * 32 + lane);
        }
    } else if constexpr (Mode == kModeInt4AsymG32) {
        constexpr int kGroups = D / 32;
        constexpr int kScaleShift = (D == 256) ? 2 : 3;
        r.sc = ld_cs_u32((const uint32_t *)scale_base + row * kGroups + (lane >> kScaleShift));
        if constexpr (D == 256) {
            r.lo = ld_cs_u32((const uint32_t *)lo_base + row * 32 + lane);
        } else {
            r.lo = ld_cs_u16((const uint16_t *)lo_base + row * 32 + lane);
        }
    } else if constexpr (Mode == kModeInt6SymG32) {
        constexpr int kGroups = D / 32;
        constexpr int kScaleShift = (D == 256) ? 2 : 3;
        r.sc = ld_cs_u16((const unsigned short *)scale_base + row * kGroups + (lane >> kScaleShift));
        if constexpr (D == 256) {
            r.lo = ld_cs_u32((const uint32_t *)lo_base + row * 32 + lane);
            r.hi = ld_cs_u16((const uint16_t *)hi_base + row * 32 + lane);
        } else {
            r.lo = ld_cs_u16((const uint16_t *)lo_base + row * 32 + lane);
            r.hi = ld_cs_u8((const uint8_t *)hi_base + row * 32 + lane);
        }
    } else if constexpr (Mode == kModeInt5SymG32) {
        constexpr int kGroups = D / 32;
        constexpr int kScaleShift = (D == 256) ? 2 : 3;
        r.sc = ld_cs_u16((const unsigned short *)scale_base + row * kGroups + (lane >> kScaleShift));
        if constexpr (D == 256) {
            r.lo = ld_cs_u32((const uint32_t *)lo_base + row * 32 + lane);
            r.hi = ld_cs_u8((const uint8_t *)hi_base + row * 32 + lane);
        } else {
            r.lo = ld_cs_u16((const uint16_t *)lo_base + row * 32 + lane);
            const uint8_t hb = ld_cs_u8((const uint8_t *)hi_base + row * 16 + (lane >> 1));
            r.hi = (uint32_t)(hb >> ((lane & 1) * 4));
        }
    } else if constexpr (Mode == kModeInt8SymG32) {
        constexpr int kGroups = D / 32;
        constexpr int kScaleShift = (D == 256) ? 2 : 3;
        r.sc = ld_cs_u16((const unsigned short *)scale_base + row * kGroups + (lane >> kScaleShift));
        if constexpr (D == 256) {
            const uint2 w = ld_cs_u2((const signed char *)lo_base + row * 256 + 8 * lane);
            r.lo = w.x;
            r.lo2 = w.y;
        } else {
            r.lo = ld_cs_u32((const signed char *)lo_base + row * 128 + 4 * lane);
        }
    }
    return r;
}

/* 0-ULP __byte_perm / 0x4B000000 unscaled integer-to-FP32 unpack + scale/bias extraction. */
template <int D, int Mode>
__device__ __forceinline__ void unpack_unscaled_word(const PackedKeyWord<D, Mode> &w,
                                                     float (&out)[D / 32], float &scale_out,
                                                     float &bias_out) {
    constexpr int kDpL = D / 32;
    if constexpr (Mode == kModeInt4SymG32 || Mode == kModeInt4SymG64) {
        scale_out = h2f((unsigned short)w.sc);
        bias_out = 0.0f;
        const float neg = -(kF32MagicBase + 8.0f);
        const uint32_t ue = w.lo & 0x0F0F0F0Fu;
        const uint32_t uo = (w.lo >> 4) & 0x0F0F0F0Fu;
        out[0] = __uint_as_float(__byte_perm(ue, kF32MagicInt, 0x7650)) + neg;
        out[1] = __uint_as_float(__byte_perm(uo, kF32MagicInt, 0x7650)) + neg;
        out[2] = __uint_as_float(__byte_perm(ue, kF32MagicInt, 0x7651)) + neg;
        out[3] = __uint_as_float(__byte_perm(uo, kF32MagicInt, 0x7651)) + neg;
        if constexpr (D == 256) {
            out[4] = __uint_as_float(__byte_perm(ue, kF32MagicInt, 0x7652)) + neg;
            out[5] = __uint_as_float(__byte_perm(uo, kF32MagicInt, 0x7652)) + neg;
            out[6] = __uint_as_float(__byte_perm(ue, kF32MagicInt, 0x7653)) + neg;
            out[7] = __uint_as_float(__byte_perm(uo, kF32MagicInt, 0x7653)) + neg;
        }
    } else if constexpr (Mode == kModeInt4AsymG32) {
        scale_out = h2f((unsigned short)(w.sc & 0xFFFFu));
        bias_out = h2f((unsigned short)(w.sc >> 16));
        const float neg = -kF32MagicBase;
        const uint32_t ue = w.lo & 0x0F0F0F0Fu;
        const uint32_t uo = (w.lo >> 4) & 0x0F0F0F0Fu;
        out[0] = __uint_as_float(__byte_perm(ue, kF32MagicInt, 0x7650)) + neg;
        out[1] = __uint_as_float(__byte_perm(uo, kF32MagicInt, 0x7650)) + neg;
        out[2] = __uint_as_float(__byte_perm(ue, kF32MagicInt, 0x7651)) + neg;
        out[3] = __uint_as_float(__byte_perm(uo, kF32MagicInt, 0x7651)) + neg;
        if constexpr (D == 256) {
            out[4] = __uint_as_float(__byte_perm(ue, kF32MagicInt, 0x7652)) + neg;
            out[5] = __uint_as_float(__byte_perm(uo, kF32MagicInt, 0x7652)) + neg;
            out[6] = __uint_as_float(__byte_perm(ue, kF32MagicInt, 0x7653)) + neg;
            out[7] = __uint_as_float(__byte_perm(uo, kF32MagicInt, 0x7653)) + neg;
        }
    } else if constexpr (Mode == kModeInt6SymG32) {
        scale_out = h2f((unsigned short)w.sc);
        bias_out = 0.0f;
        const float neg = -(kF32MagicBase + 32.0f);
        const uint32_t ue = w.lo & 0x0F0F0F0Fu;
        const uint32_t uo = (w.lo >> 4) & 0x0F0F0F0Fu;
        if constexpr (D == 256) {
            const uint32_t he = ((w.hi & 0x0003u) << 4) | ((w.hi & 0x0030u) << 8) |
                                ((w.hi & 0x0300u) << 12) | ((w.hi & 0x3000u) << 16);
            const uint32_t ho = ((w.hi & 0x000Cu) << 2) | ((w.hi & 0x00C0u) << 6) |
                                ((w.hi & 0x0C00u) << 10) | ((w.hi & 0xC000u) << 14);
            const uint32_t pe = ue | he;
            const uint32_t po = uo | ho;
            out[0] = __uint_as_float(__byte_perm(pe, kF32MagicInt, 0x7650)) + neg;
            out[1] = __uint_as_float(__byte_perm(po, kF32MagicInt, 0x7650)) + neg;
            out[2] = __uint_as_float(__byte_perm(pe, kF32MagicInt, 0x7651)) + neg;
            out[3] = __uint_as_float(__byte_perm(po, kF32MagicInt, 0x7651)) + neg;
            out[4] = __uint_as_float(__byte_perm(pe, kF32MagicInt, 0x7652)) + neg;
            out[5] = __uint_as_float(__byte_perm(po, kF32MagicInt, 0x7652)) + neg;
            out[6] = __uint_as_float(__byte_perm(pe, kF32MagicInt, 0x7653)) + neg;
            out[7] = __uint_as_float(__byte_perm(po, kF32MagicInt, 0x7653)) + neg;
        } else {
            const uint32_t he = ((w.hi & 0x0003u) << 4) | ((w.hi & 0x0030u) << 8);
            const uint32_t ho = ((w.hi & 0x000Cu) << 2) | ((w.hi & 0x00C0u) << 6);
            const uint32_t pe = ue | he;
            const uint32_t po = uo | ho;
            out[0] = __uint_as_float(__byte_perm(pe, kF32MagicInt, 0x7650)) + neg;
            out[1] = __uint_as_float(__byte_perm(po, kF32MagicInt, 0x7650)) + neg;
            out[2] = __uint_as_float(__byte_perm(pe, kF32MagicInt, 0x7651)) + neg;
            out[3] = __uint_as_float(__byte_perm(po, kF32MagicInt, 0x7651)) + neg;
        }
    } else if constexpr (Mode == kModeInt5SymG32) {
        scale_out = h2f((unsigned short)w.sc);
        bias_out = 0.0f;
#pragma unroll
        for (int i = 0; i < kDpL; ++i) {
            const uint32_t q = ((w.lo >> (4 * i)) & 0x0Fu) | (((w.hi >> i) & 0x01u) << 4);
            out[i] = __uint_as_float(kF32MagicInt | q) - (kF32MagicBase + 16.0f);
        }
    } else if constexpr (Mode == kModeInt8SymG32) {
        scale_out = h2f((unsigned short)w.sc);
        bias_out = 0.0f;
        const float neg = -(kF32MagicBase + 128.0f);
        const uint32_t u0 = w.lo ^ 0x80808080u;
        out[0] = __uint_as_float(__byte_perm(u0, kF32MagicInt, 0x7650)) + neg;
        out[1] = __uint_as_float(__byte_perm(u0, kF32MagicInt, 0x7651)) + neg;
        out[2] = __uint_as_float(__byte_perm(u0, kF32MagicInt, 0x7652)) + neg;
        out[3] = __uint_as_float(__byte_perm(u0, kF32MagicInt, 0x7653)) + neg;
        if constexpr (D == 256) {
            const uint32_t u1 = w.lo2 ^ 0x80808080u;
            out[4] = __uint_as_float(__byte_perm(u1, kF32MagicInt, 0x7650)) + neg;
            out[5] = __uint_as_float(__byte_perm(u1, kF32MagicInt, 0x7651)) + neg;
            out[6] = __uint_as_float(__byte_perm(u1, kF32MagicInt, 0x7652)) + neg;
            out[7] = __uint_as_float(__byte_perm(u1, kF32MagicInt, 0x7653)) + neg;
        }
    }
}

template <int D>
__device__ __forceinline__ void load_sink_lane(const void *sink_base, int sink_pos, int lane,
                                               float (&out)[D / 32]) {
    constexpr int kDpL = D / 32;
    const __half *sp = (const __half *)sink_base + (size_t)sink_pos * D + kDpL * lane;
#pragma unroll
    for (int i = 0; i < kDpL; i += 2) {
        const __half2 h2 = *reinterpret_cast<const __half2 *>(sp + i);
        const float2 f2 = __half22float2(h2);
        out[i] = f2.x;
        out[i + 1] = f2.y;
    }
}

template <int D, int Mode>
__device__ __forceinline__ const void *plane_lo_head_base(const void *base, int kvh, int cells) {
    if constexpr (Mode == kModeInt8SymG32) {
        return (const char *)base + (size_t)kvh * cells * D;
    } else {
        return (const char *)base + (size_t)kvh * cells * (D / 2);
    }
}

template <int D, int Mode>
__device__ __forceinline__ const void *plane_hi_head_base(const void *base, int kvh, int cells) {
    if constexpr (Mode == kModeInt6SymG32) {
        return (const char *)base + (size_t)kvh * cells * (D / 4);
    } else if constexpr (Mode == kModeInt5SymG32) {
        return (const char *)base + (size_t)kvh * cells * (D / 8);
    } else {
        return nullptr;
    }
}

template <int D, int Mode>
__device__ __forceinline__ const void *plane_scale_head_base(const void *base, int kvh, int cells) {
    if constexpr (Mode == kModeInt4SymG64) {
        return (const unsigned short *)base + (size_t)kvh * cells * (D / 64);
    } else if constexpr (Mode == kModeInt4AsymG32) {
        return (const uint32_t *)base + (size_t)kvh * cells * (D / 32);
    } else {
        return (const unsigned short *)base + (size_t)kvh * cells * (D / 32);
    }
}

/* Software-pipelined disjoint-register key-parallel peak split-KV attention over packed K/V. */
template <int D, int G, int KMode, int VMode>
__global__ void __launch_bounds__(256, 2)
    attn_packed_peak_part_k(inference_cuda_attn_packed_decode_args a) {
    static_assert(D == 128 || D == 256, "head_dim 128 or 256");
    static_assert(G == 4 || G == 8 || G == 16, "G in {4, 8, 16}");
    constexpr int kDpL = D / 32;
    constexpr int kNq4 = kDpL / 4;
    constexpr int kPeakTile = (G == 4) ? 1024 : (8192 / G);
    constexpr int kFoldH = (G == 4) ? 2 : 4;
    // Choose per-phase prefetch batch depth to keep spilling specializations within 128 regs
    // at 2 blocks/SM on sm_86 without harming high-bandwidth Int4/K8V4 fast paths.
    constexpr int kKBatch = (G == 16)
                                ? 2
                                : ((D == 256 && G == 8 &&
                                    (KMode == kModeInt4AsymG32 || KMode == kModeInt6SymG32 ||
                                     KMode == kModeInt5SymG32))
                                       ? 4
                                       : 8);
    constexpr int kVBatch = (G == 16)
                                ? 2
                                : ((D == 256 && G == 8 &&
                                    (VMode == kModeInt4AsymG32 || VMode == kModeInt6SymG32 ||
                                     VMode == kModeInt5SymG32))
                                       ? 4
                                       : 8);
    constexpr int kKBlkShift = (kKBatch == 8) ? 6 : ((kKBatch == 4) ? 5 : 4);
    constexpr int kKBlkMask = -((int)1 << kKBlkShift);
    constexpr int kVBlkShift = (kVBatch == 8) ? 6 : ((kVBatch == 4) ? 5 : 4);
    constexpr int kVBlkMask = -((int)1 << kVBlkShift);

    constexpr int kSaccBytes = G * D * 4;
    constexpr int kScBytes = ((G * 4 + 15) / 16) * 16;
    constexpr int kWmMaxOff = kSaccBytes + 3 * kScBytes;
    constexpr int kWmSumOff = kWmMaxOff + 8 * G * 4;
    constexpr int kSpOff = kWmSumOff + 8 * G * 4;
    constexpr int kSpmBytes = kPeakTile * G * 4;
    static_assert(kSpOff + kSpmBytes <= 49152, "fits within 48 KiB smem for 2 blocks/SM");
    static_assert(kFoldH * 8 * D * 4 <= kSpmBytes, "s_vred overlays s_p cleanly");
    static_assert((G * D + D) * 4 <= kSpmBytes, "s_q_all + s_fwht overlays s_p cleanly");

    __shared__ __align__(16) unsigned char smem[kSpOff + kSpmBytes];
    float (*s_acc)[D] = reinterpret_cast<float (*)[D]>(smem);
    float *s_corr = reinterpret_cast<float *>(smem + kSaccBytes);
    float *s_m_run = reinterpret_cast<float *>(smem + kSaccBytes + kScBytes);
    float *s_l_run = reinterpret_cast<float *>(smem + kSaccBytes + 2 * kScBytes);
    float (*s_wm_max)[G] = reinterpret_cast<float (*)[G]>(smem + kWmMaxOff);
    float (*s_wm_sum)[G] = reinterpret_cast<float (*)[G]>(smem + kWmSumOff);
    float (*s_p)[G] = reinterpret_cast<float (*)[G]>(smem + kSpOff);
    float (*s_vred)[8][D] = reinterpret_cast<float (*)[8][D]>(smem + kSpOff);

    const int s = blockIdx.x;
    const int kvh = blockIdx.y;
    const int row = blockIdx.z;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const int base_kv_len = (a.kv_len_ptr != nullptr) ? *(const int *)a.kv_len_ptr : a.kv_len;
    const int row_kv_len = min(a.cells, max(0, base_kv_len + row));

    const int chunk = (row_kv_len + a.splits - 1) / a.splits;
    const int k_begin = s * chunk;
    const int k_end = min(row_kv_len, k_begin + chunk);
    if (k_begin >= k_end) {
        if (tid < G) {
            const size_t n_cells = (size_t)a.n_kv_head * a.splits;
            const size_t cell = (size_t)kvh * a.splits + s;
            float *part_row =
                (float *)a.part + (size_t)row * n_cells * (size_t)G * (size_t)(2 + D);
            float *ml = part_row + cell * G * 2;
            ml[tid * 2] = -INFINITY;
            ml[tid * 2 + 1] = 0.0f;
        }
        return;
    }

    if (tid < G) {
        s_m_run[tid] = -INFINITY;
        s_l_run[tid] = 0.0f;
    }
    __syncthreads();

    for (int base = k_begin; base < k_end; base += kPeakTile) {
        const int nvalid = min(kPeakTile, k_end - base);
        const int sink_in_tile =
            (a.sink_tokens > base) ? min(nvalid, a.sink_tokens - base) : 0;

        // Phase 1: Software-pipelined K dots (qv[G][kNq4] and K pointers live strictly here).
        {
            const void *k_lo_h = plane_lo_head_base<D, KMode>(a.k_lo, kvh, a.cells);
            const void *k_hi_h = plane_hi_head_base<D, KMode>(a.k_hi, kvh, a.cells);
            const void *k_sc_h = plane_scale_head_base<D, KMode>(a.k_scales, kvh, a.cells);
            const void *k_sink_h =
                (a.sink_tokens > 0)
                    ? ((const __half *)a.k_sink + (size_t)kvh * a.sink_tokens * D)
                    : nullptr;

            const float *q_row = (const float *)a.q + (size_t)row * a.n_head * D;
            float4 qv[G][kNq4];
            if (a.sign_seed != INFERENCE_CUDA_PACKED_HADAMARD_SKIP_SEED) {
                float *s_q_all = reinterpret_cast<float *>(s_p);
                float *s_fwht = s_q_all + G * D;
                const float sgn =
                    (tid < D) ? inference::hadamard_rademacher_sign(a.sign_seed, tid) : 1.0f;
                const float *q_base = q_row + (size_t)kvh * G * D;
#pragma unroll
                for (int g = 0; g < G; ++g) {
                    const float q_in = (tid < D) ? (q_base[(size_t)g * D + tid] * sgn) : 0.0f;
                    const float q_rot = inference::fwht_block<D>(q_in, s_fwht);
                    if (tid < D) s_q_all[(size_t)g * D + tid] = q_rot * a.scale;
                }
                __syncthreads();
#pragma unroll
                for (int g = 0; g < G; ++g) {
                    const float *qh = s_q_all + (size_t)g * D + kDpL * lane;
#pragma unroll
                    for (int c = 0; c < kNq4; ++c) {
                        qv[g][c] = *reinterpret_cast<const float4 *>(qh + 4 * c);
                    }
                }
                __syncthreads();
            } else {
                const float *q_kvh = q_row + (size_t)kvh * G * D + kDpL * lane;
#pragma unroll
                for (int g = 0; g < G; ++g) {
                    const float *qh = q_kvh + (size_t)g * D;
#pragma unroll
                    for (int c = 0; c < kNq4; ++c) {
                        float4 q4 = __ldg(reinterpret_cast<const float4 *>(qh + 4 * c));
                        q4.x *= a.scale;
                        q4.y *= a.scale;
                        q4.z *= a.scale;
                        q4.w *= a.scale;
                        qv[g][c] = q4;
                    }
                }
            }

            float q_sum[G];
            if constexpr (KMode == kModeInt4AsymG32) {
#pragma unroll
                for (int g = 0; g < G; ++g) {
                    float s_lane = qv[g][0].x + qv[g][0].y + qv[g][0].z + qv[g][0].w;
                    if constexpr (kNq4 == 2) {
                        s_lane += qv[g][1].x + qv[g][1].y + qv[g][1].z + qv[g][1].w;
                    }
                    q_sum[g] = s_lane;
                }
            }

            auto score_and_store = [&](int j, const float (&kf)[kDpL], float ksf, float kmn) {
                float dots[G];
#pragma unroll
                for (int g = 0; g < G; ++g) {
                    float p = qv[g][0].x * kf[0];
                    p = fmaf(qv[g][0].y, kf[1], p);
                    p = fmaf(qv[g][0].z, kf[2], p);
                    p = fmaf(qv[g][0].w, kf[3], p);
                    if constexpr (kNq4 == 2) {
                        p = fmaf(qv[g][1].x, kf[4], p);
                        p = fmaf(qv[g][1].y, kf[5], p);
                        p = fmaf(qv[g][1].z, kf[6], p);
                        p = fmaf(qv[g][1].w, kf[7], p);
                    }
                    if constexpr (KMode == kModeInt4AsymG32) {
                        dots[g] = fmaf(kmn, q_sum[g], p * ksf);
                    } else {
                        dots[g] = p * ksf;
                    }
                }
                int head;
                if constexpr (G == 4) {
                    const float sum = reduce4(dots, lane, head);
                    if (lane < 4) s_p[j][head] = sum;
                } else if constexpr (G == 8) {
                    const float sum = reduce8(dots, lane, head);
                    if (lane < 8) s_p[j][head] = sum;
                } else {
                    const float sum = reduce16(dots, lane, head);
                    if (lane < 16) s_p[j][head] = sum;
                }
            };

            // Short FP16 sink prologue (0 iterations on all bulk tiles; 1 iteration for sink<=8),
            // followed immediately by the pipelined kKBatch loop over [sink_in_tile, nvalid).
#pragma unroll 1
            for (int j = warp; j < sink_in_tile; j += 8) {
                float kf[kDpL];
                load_sink_lane<D>(k_sink_h, base + j, lane, kf);
                score_and_store(j, kf, 1.0f, 0.0f);
            }
            const int rem_k = nvalid - sink_in_tile;
            const int n_blk_k = rem_k >> kKBlkShift;
#pragma unroll 1
            for (int blk = 0; blk < n_blk_k; ++blk) {
                PackedKeyWord<D, KMode> kw[kKBatch];
                const int j0 = sink_in_tile + (blk << kKBlkShift) + warp;
#pragma unroll
                for (int b = 0; b < kKBatch; ++b) {
                    kw[b] = fetch_key_word<D, KMode>(k_lo_h, k_hi_h, k_sc_h,
                                                     (size_t)(base + j0 + 8 * b), lane);
                }
#pragma unroll
                for (int b = 0; b < kKBatch; ++b) {
                    float kf[kDpL];
                    float ksf, kmn;
                    unpack_unscaled_word<D, KMode>(kw[b], kf, ksf, kmn);
                    score_and_store(j0 + 8 * b, kf, ksf, kmn);
                }
            }
#pragma unroll 1
            for (int j = sink_in_tile + (rem_k & kKBlkMask) + warp; j < nvalid; j += 8) {
                const auto kw =
                    fetch_key_word<D, KMode>(k_lo_h, k_hi_h, k_sc_h, (size_t)(base + j), lane);
                float kf[kDpL];
                float ksf, kmn;
                unpack_unscaled_word<D, KMode>(kw, kf, ksf, kmn);
                score_and_store(j, kf, ksf, kmn);
            }
        }
        __syncthreads();

        // Phase 2: Bank-conflict-free in-place softmax across the tile.
        {
            constexpr int kKpW = 32 / G;
            constexpr int kPassKeys = 8 * kKpW;
            const int h = lane & (G - 1);
            const int k_sub = lane / G;
            const int n_pass = (nvalid + kPassKeys - 1) / kPassKeys;
            float ml_max = -INFINITY;
            for (int pass = 0; pass < n_pass; ++pass) {
                const int j = pass * kPassKeys + warp * kKpW + k_sub;
                if (j < nvalid) ml_max = fmaxf(ml_max, s_p[j][h]);
            }
            if constexpr (G == 4) {
                ml_max = fmaxf(ml_max, __shfl_xor_sync(0xffffffffu, ml_max, 4));
            }
            if constexpr (G <= 8) {
                ml_max = fmaxf(ml_max, __shfl_xor_sync(0xffffffffu, ml_max, 8));
            }
            ml_max = fmaxf(ml_max, __shfl_xor_sync(0xffffffffu, ml_max, 16));
            if (k_sub == 0) s_wm_max[warp][h] = ml_max;
            __syncthreads();

            float m_new_h = s_m_run[h];
#pragma unroll
            for (int w = 0; w < 8; ++w) m_new_h = fmaxf(m_new_h, s_wm_max[w][h]);

            float psum = 0.0f;
            for (int pass = 0; pass < n_pass; ++pass) {
                const int j = pass * kPassKeys + warp * kKpW + k_sub;
                if (j < nvalid) {
                    const float p = (m_new_h > -INFINITY) ? expf(s_p[j][h] - m_new_h) : 0.0f;
                    s_p[j][h] = p;
                    psum += p;
                }
            }
            if constexpr (G == 4) {
                psum += __shfl_xor_sync(0xffffffffu, psum, 4);
            }
            if constexpr (G <= 8) {
                psum += __shfl_xor_sync(0xffffffffu, psum, 8);
            }
            psum += __shfl_xor_sync(0xffffffffu, psum, 16);
            if (k_sub == 0) s_wm_sum[warp][h] = psum;
            __syncthreads();

            if (warp == 0 && lane < G) {
                float ps = 0.0f;
#pragma unroll
                for (int w = 0; w < 8; ++w) ps += s_wm_sum[w][lane];
                const float m_old = s_m_run[lane];
                const float corr = (m_old == -INFINITY) ? 0.0f : expf(m_old - m_new_h);
                s_l_run[lane] = s_l_run[lane] * corr + ps;
                s_m_run[lane] = m_new_h;
                s_corr[lane] = corr;
            }
            __syncthreads();
        }

        // Phase 3: Software-pipelined key-parallel V accumulate (reuses Phase 1 registers).
        {
            const void *v_lo_h = plane_lo_head_base<D, VMode>(a.v_lo, kvh, a.cells);
            const void *v_hi_h = plane_hi_head_base<D, VMode>(a.v_hi, kvh, a.cells);
            const void *v_sc_h = plane_scale_head_base<D, VMode>(a.v_scales, kvh, a.cells);
            const void *v_sink_h =
                (a.sink_tokens > 0)
                    ? ((const __half *)a.v_sink + (size_t)kvh * a.sink_tokens * D)
                    : nullptr;

            float acc_t[G][kDpL];
            float bias_t[G];
#pragma unroll
            for (int g = 0; g < G; ++g) {
                bias_t[g] = 0.0f;
#pragma unroll
                for (int i = 0; i < kDpL; ++i) acc_t[g][i] = 0.0f;
            }

            auto accum_v = [&](int j, const float (&vf)[kDpL], float vsf, float vmn) {
#pragma unroll
                for (int g4 = 0; g4 < G; g4 += 4) {
                    const float4 p4_raw = *reinterpret_cast<const float4 *>(&s_p[j][g4]);
                    if constexpr (VMode == kModeInt4AsymG32) {
                        bias_t[g4 + 0] = fmaf(p4_raw.x, vmn, bias_t[g4 + 0]);
                        bias_t[g4 + 1] = fmaf(p4_raw.y, vmn, bias_t[g4 + 1]);
                        bias_t[g4 + 2] = fmaf(p4_raw.z, vmn, bias_t[g4 + 2]);
                        bias_t[g4 + 3] = fmaf(p4_raw.w, vmn, bias_t[g4 + 3]);
                    }
                    const float p0 = p4_raw.x * vsf;
                    const float p1 = p4_raw.y * vsf;
                    const float p2 = p4_raw.z * vsf;
                    const float p3 = p4_raw.w * vsf;
#pragma unroll
                    for (int i = 0; i < kDpL; ++i) {
                        acc_t[g4 + 0][i] = fmaf(p0, vf[i], acc_t[g4 + 0][i]);
                        acc_t[g4 + 1][i] = fmaf(p1, vf[i], acc_t[g4 + 1][i]);
                        acc_t[g4 + 2][i] = fmaf(p2, vf[i], acc_t[g4 + 2][i]);
                        acc_t[g4 + 3][i] = fmaf(p3, vf[i], acc_t[g4 + 3][i]);
                    }
                }
            };

#pragma unroll 1
            for (int j = warp; j < sink_in_tile; j += 8) {
                float vf[kDpL];
                load_sink_lane<D>(v_sink_h, base + j, lane, vf);
                accum_v(j, vf, 1.0f, 0.0f);
            }
            const int rem_v = nvalid - sink_in_tile;
            const int n_blk_v = rem_v >> kVBlkShift;
#pragma unroll 1
            for (int blk = 0; blk < n_blk_v; ++blk) {
                PackedKeyWord<D, VMode> vw[kVBatch];
                const int j0 = sink_in_tile + (blk << kVBlkShift) + warp;
#pragma unroll
                for (int b = 0; b < kVBatch; ++b) {
                    vw[b] = fetch_key_word<D, VMode>(v_lo_h, v_hi_h, v_sc_h,
                                                     (size_t)(base + j0 + 8 * b), lane);
                }
#pragma unroll
                for (int b = 0; b < kVBatch; ++b) {
                    float vf[kDpL];
                    float vsf, vmn;
                    unpack_unscaled_word<D, VMode>(vw[b], vf, vsf, vmn);
                    accum_v(j0 + 8 * b, vf, vsf, vmn);
                }
            }
#pragma unroll 1
            for (int j = sink_in_tile + (rem_v & kVBlkMask) + warp; j < nvalid; j += 8) {
                const auto vw =
                    fetch_key_word<D, VMode>(v_lo_h, v_hi_h, v_sc_h, (size_t)(base + j), lane);
                float vf[kDpL];
                float vsf, vmn;
                unpack_unscaled_word<D, VMode>(vw, vf, vsf, vmn);
                accum_v(j, vf, vsf, vmn);
            }

            if constexpr (VMode == kModeInt4AsymG32) {
#pragma unroll
                for (int g = 0; g < G; ++g) {
#pragma unroll
                    for (int i = 0; i < kDpL; ++i) {
                        acc_t[g][i] += bias_t[g];
                    }
                }
            }

            const bool is_first = (base == k_begin);
            const bool is_last = (base + kPeakTile >= k_end);
            float *ac_dst = nullptr;
            if (is_last) {
                const size_t n_cells = (size_t)a.n_kv_head * a.splits;
                const size_t cell = (size_t)kvh * a.splits + s;
                float *part_row =
                    (float *)a.part + (size_t)row * n_cells * (size_t)G * (size_t)(2 + D);
                ac_dst = part_row + n_cells * G * 2 + cell * G * D;
            }

#pragma unroll
            for (int g0 = 0; g0 < G; g0 += kFoldH) {
                __syncthreads();
#pragma unroll
                for (int h = 0; h < kFoldH; ++h) {
#pragma unroll
                    for (int i = 0; i < kDpL; ++i) {
                        s_vred[h][warp][kDpL * lane + i] = acc_t[g0 + h][i];
                    }
                }
                __syncthreads();
                if (tid < D) {
#pragma unroll
                    for (int h = 0; h < kFoldH; ++h) {
                        float sum = s_vred[h][0][tid] + s_vred[h][1][tid] + s_vred[h][2][tid] +
                                    s_vred[h][3][tid] + s_vred[h][4][tid] + s_vred[h][5][tid] +
                                    s_vred[h][6][tid] + s_vred[h][7][tid];
                        const int head = g0 + h;
                        const float total =
                            is_first ? sum : fmaf(s_acc[head][tid], s_corr[head], sum);
                        if (is_last) {
                            ac_dst[(size_t)head * D + tid] = total;
                        } else {
                            s_acc[head][tid] = total;
                        }
                    }
                }
            }
            __syncthreads();
        }
    }

    if (tid < G) {
        const size_t n_cells = (size_t)a.n_kv_head * a.splits;
        const size_t cell = (size_t)kvh * a.splits + s;
        float *part_row = (float *)a.part + (size_t)row * n_cells * (size_t)G * (size_t)(2 + D);
        float *ml = part_row + cell * G * 2;
        ml[tid * 2] = s_m_run[tid];
        ml[tid * 2 + 1] = s_l_run[tid];
    }
}

/* Shared split-KV FP32 combine using `attn_split_reduce.cuh`, with optional fused inverse FWHT
 * and optional fused Qwen/LoopStep SiLU output gate (`proj`, applied strictly after inverse R^T). */
template <int D, int G>
__global__ void attn_packed_combine_k(inference_cuda_attn_packed_decode_args a) {
    __shared__ float s_w[kMaxSplits];
    __shared__ float s_l[kMaxSplits];
    __shared__ float s_red[D / 32];
    __shared__ float s_fwht[D];

    const int head_global = blockIdx.x;
    const int row = blockIdx.y;
    const int kvh = head_global / G;
    const int g = head_global % G;
    const int d = threadIdx.x;

    const size_t n_cells = (size_t)a.n_kv_head * a.splits;
    const size_t row_part_floats = n_cells * (size_t)G * (size_t)(2 + D);
    const float *part_row = (const float *)a.part + (size_t)row * row_part_floats;
    const float *ml = part_row + ((size_t)kvh * a.splits * G + g) * 2;
    const float *ac = part_row + n_cells * G * 2 +
                      ((size_t)kvh * a.splits * G + g) * D + d;
    const size_t ml_step = (size_t)G * 2;
    const size_t ac_step = (size_t)G * D;

    const float M = inference::attn_split_max<D>(d, a.splits, ml, ml_step, s_l, s_red);
    if (d < a.splits) {
        const float ms = ml[d * ml_step];
        s_w[d] = (ms == -INFINITY) ? 0.0f : expf(ms - M);
    }
    __syncthreads();

    float L = 0.0f;
    float A = 0.0f;
    inference::attn_split_sum(a.splits, 0.0f, s_w, s_l, ac, ac_step, L, A);
    float val = (L > 0.0f) ? (A / L) : 0.0f;

    if (a.apply_inverse_out != 0 && a.sign_seed != INFERENCE_CUDA_PACKED_HADAMARD_SKIP_SEED) {
        const float sgn = inference::hadamard_rademacher_sign(a.sign_seed, d);
        val = inference::fwht_block<D>(val, s_fwht) * sgn;
    }
    if (a.proj != nullptr) {
        const float gate =
            ((const float *)a.proj)[(size_t)row * a.ld + (size_t)head_global * 2 * D + D + d];
        val *= 1.0f / (1.0f + expf(-gate));
    }
    ((float *)a.out)[((size_t)row * a.n_head + head_global) * D + d] = val;
}

/* Tiled causal chunk prefill (`BQ=16` query rows x `BK=16` keys, 33 KiB smem, 16x K/V unpack reuse)
 * directly over genuine packed K/V planes with zero full-cache dequantization. */
template <int D, int KMode, int VMode>
__global__ void __launch_bounds__(256, 2)
    attn_packed_prefill_k(inference_cuda_attn_packed_decode_args a) {
    constexpr int kDpL = D / 32;
    constexpr int kBQ = 16;
    constexpr int kBK = 16;

    __shared__ float s_k[kBK][D];
    __shared__ float s_v[kBK][D];
    __shared__ float s_fwht[D];

    const int row_base = (int)blockIdx.x * kBQ;
    const int head_global = (int)blockIdx.y;
    const int g_ratio = a.n_head / a.n_kv_head;
    const int kvh = head_global / g_ratio;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int rows_in_tile = min(kBQ, a.m - row_base);
    if (rows_in_tile <= 0) return;

    const bool use_had = (a.sign_seed != INFERENCE_CUDA_PACKED_HADAMARD_SKIP_SEED);
    const float sgn = (use_had && tid < D)
                          ? inference::hadamard_rademacher_sign(a.sign_seed, tid)
                          : 1.0f;

    // Load (and optionally Hadamard-rotate) up to 16 query rows into s_k staging.
    for (int rr = 0; rr < rows_in_tile; ++rr) {
        const int r = row_base + rr;
        float q_val =
            (tid < D) ? ((const float *)a.q)[((size_t)r * a.n_head + head_global) * D + tid] : 0.0f;
        if (use_had) {
            q_val = inference::fwht_block<D>(q_val * sgn, s_fwht);
        }
        if (tid < D) {
            s_k[rr][tid] = q_val * a.scale;
        }
    }
    __syncthreads();

    // Each warp owns 2 query rows: rr0 = 2*warp, rr1 = 2*warp + 1.
    const int rr0 = 2 * warp;
    const int rr1 = rr0 + 1;
    const bool v0 = (rr0 < rows_in_tile);
    const bool v1 = (rr1 < rows_in_tile);
    const int lim0 = v0 ? min(a.kv_len, a.p0 + row_base + rr0 + 1) : 0;
    const int lim1 = v1 ? min(a.kv_len, a.p0 + row_base + rr1 + 1) : 0;

    float q0[kDpL];
    float q1[kDpL];
    float acc0[kDpL];
    float acc1[kDpL];
#pragma unroll
    for (int i = 0; i < kDpL; ++i) {
        q0[i] = v0 ? s_k[rr0][kDpL * lane + i] : 0.0f;
        q1[i] = v1 ? s_k[rr1][kDpL * lane + i] : 0.0f;
        acc0[i] = 0.0f;
        acc1[i] = 0.0f;
    }
    float m0 = -INFINITY;
    float l0 = 0.0f;
    float m1 = -INFINITY;
    float l1 = 0.0f;
    __syncthreads();

    const void *k_lo_h = plane_lo_head_base<D, KMode>(a.k_lo, kvh, a.cells);
    const void *k_hi_h = plane_hi_head_base<D, KMode>(a.k_hi, kvh, a.cells);
    const void *k_sc_h = plane_scale_head_base<D, KMode>(a.k_scales, kvh, a.cells);
    const void *v_lo_h = plane_lo_head_base<D, VMode>(a.v_lo, kvh, a.cells);
    const void *v_hi_h = plane_hi_head_base<D, VMode>(a.v_hi, kvh, a.cells);
    const void *v_sc_h = plane_scale_head_base<D, VMode>(a.v_scales, kvh, a.cells);
    const void *k_sink_h =
        (a.sink_tokens > 0) ? ((const __half *)a.k_sink + (size_t)kvh * a.sink_tokens * D) : nullptr;
    const void *v_sink_h =
        (a.sink_tokens > 0) ? ((const __half *)a.v_sink + (size_t)kvh * a.sink_tokens * D) : nullptr;

    const int max_k = min(a.kv_len, a.p0 + row_base + rows_in_tile);
    for (int k_base = 0; k_base < max_k; k_base += kBK) {
        const int tile_k = min(kBK, max_k - k_base);
        // Cooperatively unpack 16 K and 16 V rows (2 rows per warp) into s_k / s_v.
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int bk = 2 * warp + sub;
            if (bk < tile_k) {
                const int pos = k_base + bk;
                float kf[kDpL];
                float vf[kDpL];
                if (pos < a.sink_tokens) {
                    load_sink_lane<D>(k_sink_h, pos, lane, kf);
                    load_sink_lane<D>(v_sink_h, pos, lane, vf);
                } else {
                    const auto kw = fetch_key_word<D, KMode>(k_lo_h, k_hi_h, k_sc_h, (size_t)pos, lane);
                    const auto vw = fetch_key_word<D, VMode>(v_lo_h, v_hi_h, v_sc_h, (size_t)pos, lane);
                    float ksf, kmn, vsf, vmn;
                    unpack_unscaled_word<D, KMode>(kw, kf, ksf, kmn);
                    unpack_unscaled_word<D, VMode>(vw, vf, vsf, vmn);
#pragma unroll
                    for (int i = 0; i < kDpL; ++i) {
                        kf[i] = fmaf(kf[i], ksf, kmn);
                        vf[i] = fmaf(vf[i], vsf, vmn);
                    }
                }
#pragma unroll
                for (int i = 0; i < kDpL; ++i) {
                    s_k[bk][kDpL * lane + i] = kf[i];
                    s_v[bk][kDpL * lane + i] = vf[i];
                }
            }
        }
        __syncthreads();

        for (int bk = 0; bk < tile_k; ++bk) {
            const int pos = k_base + bk;
            if (v0 && pos < lim0) {
                float dot = 0.0f;
#pragma unroll
                for (int i = 0; i < kDpL; ++i) {
                    dot = fmaf(q0[i], s_k[bk][kDpL * lane + i], dot);
                }
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) {
                    dot += __shfl_xor_sync(0xffffffffu, dot, o);
                }
                const float m_new = fmaxf(m0, dot);
                const float corr = (m0 == -INFINITY) ? 0.0f : expf(m0 - m_new);
                const float w = expf(dot - m_new);
                l0 = l0 * corr + w;
                m0 = m_new;
#pragma unroll
                for (int i = 0; i < kDpL; ++i) {
                    acc0[i] = fmaf(w, s_v[bk][kDpL * lane + i], acc0[i] * corr);
                }
            }
            if (v1 && pos < lim1) {
                float dot = 0.0f;
#pragma unroll
                for (int i = 0; i < kDpL; ++i) {
                    dot = fmaf(q1[i], s_k[bk][kDpL * lane + i], dot);
                }
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) {
                    dot += __shfl_xor_sync(0xffffffffu, dot, o);
                }
                const float m_new = fmaxf(m1, dot);
                const float corr = (m1 == -INFINITY) ? 0.0f : expf(m1 - m_new);
                const float w = expf(dot - m_new);
                l1 = l1 * corr + w;
                m1 = m_new;
#pragma unroll
                for (int i = 0; i < kDpL; ++i) {
                    acc1[i] = fmaf(w, s_v[bk][kDpL * lane + i], acc1[i] * corr);
                }
            }
        }
        __syncthreads();
    }

    const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    if (v0) {
#pragma unroll
        for (int i = 0; i < kDpL; ++i) {
            s_v[rr0][kDpL * lane + i] = acc0[i] * inv0;
        }
    }
    if (v1) {
#pragma unroll
        for (int i = 0; i < kDpL; ++i) {
            s_v[rr1][kDpL * lane + i] = acc1[i] * inv1;
        }
    }
    __syncthreads();

    for (int rr = 0; rr < rows_in_tile; ++rr) {
        const int r = row_base + rr;
        float val = (tid < D) ? s_v[rr][tid] : 0.0f;
        if (a.apply_inverse_out != 0 && use_had) {
            val = inference::fwht_block<D>(val, s_fwht) * sgn;
        }
        if (tid < D) {
            if (a.proj != nullptr) {
                const float gate =
                    ((const float *)a.proj)[(size_t)r * a.ld + (size_t)head_global * 2 * D + D + tid];
                val *= 1.0f / (1.0f + expf(-gate));
            }
            ((float *)a.out)[((size_t)r * a.n_head + head_global) * D + tid] = val;
        }
    }
}

bool aligned(const void *p, size_t n) { return ((uintptr_t)p & (n - 1)) == 0; }

bool mode_needs_hi(int mode) { return mode == kModeInt6SymG32 || mode == kModeInt5SymG32; }

bool mode_pair_supported(int km, int vm) {
    return (km == kModeInt4SymG32 && vm == kModeInt4SymG32) ||
           (km == kModeInt4SymG64 && vm == kModeInt4SymG64) ||
           (km == kModeInt4AsymG32 && vm == kModeInt4AsymG32) ||
           (km == kModeInt6SymG32 && vm == kModeInt6SymG32) ||
           (km == kModeInt5SymG32 && vm == kModeInt5SymG32) ||
           (km == kModeInt8SymG32 && vm == kModeInt4SymG32) ||
           (km == kModeInt8SymG32 && vm == kModeInt4AsymG32) ||
           (km == kModeInt6SymG32 && vm == kModeInt4SymG32);
}

template <int D>
int dispatch_pack(const inference_cuda_kv_packed_pack_args &a, cudaStream_t s) {
    const dim3 grid((unsigned)a.n_kv_head, (unsigned)a.rows);
    if (a.k_mode == kModeInt4SymG32 && a.v_mode == kModeInt4SymG32) {
        kv_packed_pack_k<D, kModeInt4SymG32, kModeInt4SymG32><<<grid, D, 0, s>>>(a);
    } else if (a.k_mode == kModeInt4SymG64 && a.v_mode == kModeInt4SymG64) {
        kv_packed_pack_k<D, kModeInt4SymG64, kModeInt4SymG64><<<grid, D, 0, s>>>(a);
    } else if (a.k_mode == kModeInt4AsymG32 && a.v_mode == kModeInt4AsymG32) {
        kv_packed_pack_k<D, kModeInt4AsymG32, kModeInt4AsymG32><<<grid, D, 0, s>>>(a);
    } else if (a.k_mode == kModeInt6SymG32 && a.v_mode == kModeInt6SymG32) {
        kv_packed_pack_k<D, kModeInt6SymG32, kModeInt6SymG32><<<grid, D, 0, s>>>(a);
    } else if (a.k_mode == kModeInt5SymG32 && a.v_mode == kModeInt5SymG32) {
        kv_packed_pack_k<D, kModeInt5SymG32, kModeInt5SymG32><<<grid, D, 0, s>>>(a);
    } else if (a.k_mode == kModeInt8SymG32 && a.v_mode == kModeInt4SymG32) {
        kv_packed_pack_k<D, kModeInt8SymG32, kModeInt4SymG32><<<grid, D, 0, s>>>(a);
    } else if (a.k_mode == kModeInt8SymG32 && a.v_mode == kModeInt4AsymG32) {
        kv_packed_pack_k<D, kModeInt8SymG32, kModeInt4AsymG32><<<grid, D, 0, s>>>(a);
    } else if (a.k_mode == kModeInt6SymG32 && a.v_mode == kModeInt4SymG32) {
        kv_packed_pack_k<D, kModeInt6SymG32, kModeInt4SymG32><<<grid, D, 0, s>>>(a);
    } else {
        return INFERENCE_CUDA_INVALID_ARGUMENT;
    }
    return 0;
}

template <int D, int G>
int dispatch_decode_dg(const inference_cuda_attn_packed_decode_args &a, cudaStream_t s) {
    const unsigned m_rows = (unsigned)a.m;
    const dim3 pgrid((unsigned)a.splits, (unsigned)a.n_kv_head, m_rows);
    if (a.k_mode == kModeInt4SymG32 && a.v_mode == kModeInt4SymG32) {
        attn_packed_peak_part_k<D, G, kModeInt4SymG32, kModeInt4SymG32><<<pgrid, 256, 0, s>>>(a);
    } else if (a.k_mode == kModeInt4SymG64 && a.v_mode == kModeInt4SymG64) {
        attn_packed_peak_part_k<D, G, kModeInt4SymG64, kModeInt4SymG64><<<pgrid, 256, 0, s>>>(a);
    } else if (a.k_mode == kModeInt4AsymG32 && a.v_mode == kModeInt4AsymG32) {
        attn_packed_peak_part_k<D, G, kModeInt4AsymG32, kModeInt4AsymG32><<<pgrid, 256, 0, s>>>(a);
    } else if (a.k_mode == kModeInt6SymG32 && a.v_mode == kModeInt6SymG32) {
        attn_packed_peak_part_k<D, G, kModeInt6SymG32, kModeInt6SymG32><<<pgrid, 256, 0, s>>>(a);
    } else if (a.k_mode == kModeInt5SymG32 && a.v_mode == kModeInt5SymG32) {
        attn_packed_peak_part_k<D, G, kModeInt5SymG32, kModeInt5SymG32><<<pgrid, 256, 0, s>>>(a);
    } else if (a.k_mode == kModeInt8SymG32 && a.v_mode == kModeInt4SymG32) {
        attn_packed_peak_part_k<D, G, kModeInt8SymG32, kModeInt4SymG32><<<pgrid, 256, 0, s>>>(a);
    } else if (a.k_mode == kModeInt8SymG32 && a.v_mode == kModeInt4AsymG32) {
        attn_packed_peak_part_k<D, G, kModeInt8SymG32, kModeInt4AsymG32><<<pgrid, 256, 0, s>>>(a);
    } else if (a.k_mode == kModeInt6SymG32 && a.v_mode == kModeInt4SymG32) {
        attn_packed_peak_part_k<D, G, kModeInt6SymG32, kModeInt4SymG32><<<pgrid, 256, 0, s>>>(a);
    } else {
        return INFERENCE_CUDA_INVALID_ARGUMENT;
    }
    const cudaError_t err1 = cudaGetLastError();
    if (err1 != cudaSuccess) return (int)err1;
    const dim3 cgrid((unsigned)a.n_head, m_rows);
    attn_packed_combine_k<D, G><<<cgrid, D, 0, s>>>(a);
    return 0;
}

template <int D>
int dispatch_prefill_d(const inference_cuda_attn_packed_decode_args &a, cudaStream_t s) {
    const dim3 grid((unsigned)((a.m + 15) / 16), (unsigned)a.n_head);
    if (a.k_mode == kModeInt4SymG32 && a.v_mode == kModeInt4SymG32) {
        attn_packed_prefill_k<D, kModeInt4SymG32, kModeInt4SymG32><<<grid, 256, 0, s>>>(a);
    } else if (a.k_mode == kModeInt4SymG64 && a.v_mode == kModeInt4SymG64) {
        attn_packed_prefill_k<D, kModeInt4SymG64, kModeInt4SymG64><<<grid, 256, 0, s>>>(a);
    } else if (a.k_mode == kModeInt4AsymG32 && a.v_mode == kModeInt4AsymG32) {
        attn_packed_prefill_k<D, kModeInt4AsymG32, kModeInt4AsymG32><<<grid, 256, 0, s>>>(a);
    } else if (a.k_mode == kModeInt6SymG32 && a.v_mode == kModeInt6SymG32) {
        attn_packed_prefill_k<D, kModeInt6SymG32, kModeInt6SymG32><<<grid, 256, 0, s>>>(a);
    } else if (a.k_mode == kModeInt5SymG32 && a.v_mode == kModeInt5SymG32) {
        attn_packed_prefill_k<D, kModeInt5SymG32, kModeInt5SymG32><<<grid, 256, 0, s>>>(a);
    } else if (a.k_mode == kModeInt8SymG32 && a.v_mode == kModeInt4SymG32) {
        attn_packed_prefill_k<D, kModeInt8SymG32, kModeInt4SymG32><<<grid, 256, 0, s>>>(a);
    } else if (a.k_mode == kModeInt8SymG32 && a.v_mode == kModeInt4AsymG32) {
        attn_packed_prefill_k<D, kModeInt8SymG32, kModeInt4AsymG32><<<grid, 256, 0, s>>>(a);
    } else if (a.k_mode == kModeInt6SymG32 && a.v_mode == kModeInt4SymG32) {
        attn_packed_prefill_k<D, kModeInt6SymG32, kModeInt4SymG32><<<grid, 256, 0, s>>>(a);
    } else {
        return INFERENCE_CUDA_INVALID_ARGUMENT;
    }
    return 0;
}

}  // namespace

extern "C" int inference_cuda_kv_packed_pack_launch(const inference_cuda_kv_packed_pack_args *a,
                                                    void *stream, int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (a == nullptr || a->k == nullptr || a->v == nullptr || a->k_lo == nullptr ||
            a->k_scales == nullptr || a->v_lo == nullptr || a->v_scales == nullptr ||
            !aligned(a->k, 4) || !aligned(a->v, 4) || !aligned(a->k_lo, 4) ||
            !aligned(a->k_scales, 4) || !aligned(a->v_lo, 4) || !aligned(a->v_scales, 4) ||
            (mode_needs_hi(a->k_mode) && (a->k_hi == nullptr || !aligned(a->k_hi, 4))) ||
            (mode_needs_hi(a->v_mode) && (a->v_hi == nullptr || !aligned(a->v_hi, 4))) ||
            (a->sink_tokens < 0) ||
            (a->sink_tokens > 0 &&
             (a->k_sink == nullptr || a->v_sink == nullptr || !aligned(a->k_sink, 4) ||
              !aligned(a->v_sink, 4))) ||
            (a->pos_ptr != nullptr && !aligned(a->pos_ptr, 4)) ||
            (a->status_ptr != nullptr && !aligned(a->status_ptr, 4)) ||
            !mode_pair_supported(a->k_mode, a->v_mode) || a->rows < 1 ||
            a->rows > kMaxRows || a->n_kv_head < 1 || a->n_kv_head > kMaxKvHeads ||
            (a->head_dim != 128 && a->head_dim != 256) || a->cells < 1 || a->cells > kMaxCells ||
            (a->pos_ptr == nullptr && (a->pos0 < 0 || (long long)a->pos0 + a->rows > a->cells))) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        cudaStream_t s = static_cast<cudaStream_t>(stream);
        const int rc = (a->head_dim == 256) ? dispatch_pack<256>(*a, s) : dispatch_pack<128>(*a, s);
        if (rc != 0) return rc;
        Failure f;
        f.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
        report_stage(out_stage, f.stage);
        return (int)f.err;
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

extern "C" int inference_cuda_attn_packed_decode_launch(
    const inference_cuda_attn_packed_decode_args *a, void *stream, int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (a == nullptr || a->q == nullptr || a->k_lo == nullptr || a->k_scales == nullptr ||
            a->v_lo == nullptr || a->v_scales == nullptr || a->part == nullptr ||
            a->out == nullptr || !aligned(a->q, 4) || !aligned(a->k_lo, 4) ||
            !aligned(a->k_scales, 4) || !aligned(a->v_lo, 4) || !aligned(a->v_scales, 4) ||
            !aligned(a->part, 4) || !aligned(a->out, 4) ||
            (a->kv_len_ptr != nullptr && !aligned(a->kv_len_ptr, 4)) ||
            (a->proj != nullptr && (!aligned(a->proj, 4) || a->ld < 2 * a->n_head * a->head_dim)) ||
            (mode_needs_hi(a->k_mode) && (a->k_hi == nullptr || !aligned(a->k_hi, 4))) ||
            (mode_needs_hi(a->v_mode) && (a->v_hi == nullptr || !aligned(a->v_hi, 4))) ||
            (a->sink_tokens < 0) ||
            (a->sink_tokens > 0 &&
             (a->k_sink == nullptr || a->v_sink == nullptr || !aligned(a->k_sink, 4) ||
              !aligned(a->v_sink, 4))) ||
            !mode_pair_supported(a->k_mode, a->v_mode) || !isfinite(a->scale) ||
            a->scale <= 0.0f || a->n_head < 1 || a->n_head > kMaxHeads || a->n_kv_head < 1 ||
            a->n_kv_head > kMaxKvHeads || (a->n_head % a->n_kv_head) != 0 ||
            (a->head_dim != 128 && a->head_dim != 256) || a->cells < 1 || a->cells > kMaxCells ||
            a->m < 1 || a->m > 16 ||
            (a->kv_len_ptr == nullptr && (a->kv_len < 1 || (long long)a->kv_len + a->m - 1 > a->cells)) ||
            a->splits < 1 || a->splits > kMaxSplits ||
            (a->apply_inverse_out != 0 && a->apply_inverse_out != 1)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        const int g = a->n_head / a->n_kv_head;
        cudaStream_t s = static_cast<cudaStream_t>(stream);
        int rc = INFERENCE_CUDA_INVALID_ARGUMENT;
        if (a->head_dim == 256 && g == 8) {
            rc = dispatch_decode_dg<256, 8>(*a, s);
        } else if (a->head_dim == 256 && g == 4) {
            rc = dispatch_decode_dg<256, 4>(*a, s);
        } else if (a->head_dim == 128 && g == 8) {
            rc = dispatch_decode_dg<128, 8>(*a, s);
        } else if (a->head_dim == 128 && g == 16) {
            rc = dispatch_decode_dg<128, 16>(*a, s);
        }
        if (rc != 0) {
            report_stage(out_stage, INFERENCE_CUDA_STAGE_LAUNCH);
            return rc;
        }
        Failure f;
        f.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
        report_stage(out_stage, f.stage);
        return (int)f.err;
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

extern "C" int inference_cuda_attn_packed_prefill_launch(
    const inference_cuda_attn_packed_decode_args *a, void *stream, int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (a == nullptr || a->q == nullptr || a->k_lo == nullptr || a->k_scales == nullptr ||
            a->v_lo == nullptr || a->v_scales == nullptr || a->out == nullptr ||
            !aligned(a->q, 4) || !aligned(a->k_lo, 4) || !aligned(a->k_scales, 4) ||
            !aligned(a->v_lo, 4) || !aligned(a->v_scales, 4) || !aligned(a->out, 4) ||
            (a->proj != nullptr && (!aligned(a->proj, 4) || a->ld < 2 * a->n_head * a->head_dim)) ||
            (mode_needs_hi(a->k_mode) && (a->k_hi == nullptr || !aligned(a->k_hi, 4))) ||
            (mode_needs_hi(a->v_mode) && (a->v_hi == nullptr || !aligned(a->v_hi, 4))) ||
            (a->sink_tokens < 0) ||
            (a->sink_tokens > 0 &&
             (a->k_sink == nullptr || a->v_sink == nullptr || !aligned(a->k_sink, 4) ||
              !aligned(a->v_sink, 4))) ||
            !mode_pair_supported(a->k_mode, a->v_mode) || !isfinite(a->scale) ||
            a->scale <= 0.0f || a->n_head < 1 || a->n_head > kMaxHeads || a->n_kv_head < 1 ||
            a->n_kv_head > kMaxKvHeads || (a->n_head % a->n_kv_head) != 0 ||
            (a->head_dim != 128 && a->head_dim != 256) || a->cells < 1 || a->cells > kMaxCells ||
            a->m < 1 || a->m > kMaxRows || a->p0 < 0 || a->kv_len < 1 || a->kv_len > a->cells ||
            (long long)a->p0 + a->m > a->kv_len ||
            (a->apply_inverse_out != 0 && a->apply_inverse_out != 1)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        cudaStream_t s = static_cast<cudaStream_t>(stream);
        const int rc =
            (a->head_dim == 256) ? dispatch_prefill_d<256>(*a, s) : dispatch_prefill_d<128>(*a, s);
        if (rc != 0) {
            report_stage(out_stage, INFERENCE_CUDA_STAGE_LAUNCH);
            return rc;
        }
        Failure f;
        f.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
        report_stage(out_stage, f.stage);
        return (int)f.err;
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}
