/*
 * The decode dq matvec: y = W . x over the file's native Q4_K, Q5_K, Q6_K and Q8_0 blocks, with
 * x one f32 activation row. No vendored includes, no repack and no q8_1 quantize: the weight
 * side is the native block decoded per value, the activation is read as it lies, and the
 * arithmetic is plain f32.
 *
 * All four kernels use 4-warp (128-thread) CTAs with __launch_bounds__(128, 8) (<= 64
 * registers/thread, zero spills, zero shared memory, zero barriers) and stream 16-byte aligned
 * float4 activation loads so L1/L2 serves x while global weight reads stay coalesced:
 *   - Q6_K: 32 lanes cooperate on one 210-byte super-block (1 row/warp, unroll 4). Each lane
 *     reads 4 contiguous ql bytes and 4 qh bytes via two u16 loads (2-byte aligned) and decodes
 *     one low-nibble quarter and its +2 high-nibble quarter with two float4 activation loads.
 *   - Q4_K: 8 lanes cooperate on one 144-byte super-block (4 super-blocks/warp, 2 rows/warp,
 *     unroll 2). Each lane reads one aligned uint4 of qs (16 bytes -> 32 values) and shares
 *     streamed float4 activation loads and offset sums across two adjacent weight rows.
 *   - Q5_K: 16 lanes cooperate on one 176-byte super-block (2 super-blocks/warp, 1 row/warp,
 *     unroll 4). Each lane reads aligned uint2 qs and qh words (16 values) and streams float4 x.
 *   - Q8_0: 8 lanes cooperate on one 34-byte block (4 blocks/warp, 1 row/warp, unroll 4). Each
 *     lane reads 4 contiguous int8 quants via two u16 loads and one float4 activation vector.
 *
 * The block layouts are the CPU oracle's (weights/gguf_dequant.rs). Every code goes to f32
 * through its mantissa (code_f, code_at), which runs on the FMA pipe where __int2float_rn
 * costs a convert.
 *
 * Every exported function has C linkage, takes and returns C types only, and wraps its body
 * in try/catch, like matvec_q.cu.
 */
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdio>
#include <stddef.h>
#include <stdint.h>

#include "abi.h"
#include "device.h"
#include "resident/k4_scales.cuh"
#include "resident/matvec_common.cuh"
#include "resident/matvec_dq.h"

namespace {

constexpr int kQK = 256;          /* values per K super-block */
constexpr int kWarps = 4;         /* warps per CTA (128 threads, 8 CTAs/SM at <= 64 regs) */
constexpr int kQ4kBlockBytes = 144;
constexpr int kQ5kBlockBytes = 176;
constexpr int kQ6kBlockBytes = 210;
constexpr int kQ80BlockBytes = 34;

__device__ __forceinline__ uint4 load_line(const unsigned char *p) {
    return *reinterpret_cast<const uint4 *>(p);
}

__device__ __forceinline__ float half_at(const unsigned char *p) {
    return __half2float(*reinterpret_cast<const __half *>(p));
}

/* An integer code 0..2^23-1 as an f32 through its mantissa: 0x4B000000 | code is 2^23 + code
 * and the subtraction is exact. */
__device__ __forceinline__ float code_f(unsigned code) {
    return __int_as_float(0x4B000000u | code) - 8388608.0f;
}

/* 2^23 + a code of at most 8 bits held in byte j of `packed`: one byte perm moves the byte
 * under the exponent 0x4B. */
__device__ __forceinline__ float code_at(unsigned packed, int j) {
    return __uint_as_float(__byte_perm(packed, 0x4B000000u, 0x7540u + (unsigned)j));
}

__device__ __forceinline__ float sum4(float4 x) {
    return (x.x + x.y) + (x.z + x.w);
}

/* Four unsigned codes (0..31) packed in bytes 0..3 dotted with four f32 activations. */
__device__ __forceinline__ float dot4_u(uint32_t p, float4 x) {
    float a = fmaf(code_at(p, 0) - 8388608.0f, x.x, 0.0f);
    float b = fmaf(code_at(p, 1) - 8388608.0f, x.y, 0.0f);
    a = fmaf(code_at(p, 2) - 8388608.0f, x.z, a);
    b = fmaf(code_at(p, 3) - 8388608.0f, x.w, b);
    return a + b;
}

/* Four Q6_K codes (0..63, offset by -32 -> 2^23 + 32 = 8388640) dotted with four f32 values. */
__device__ __forceinline__ float dot4_q6k(uint32_t p, float4 x) {
    float a = fmaf(code_at(p, 0) - 8388640.0f, x.x, 0.0f);
    float b = fmaf(code_at(p, 1) - 8388640.0f, x.y, 0.0f);
    a = fmaf(code_at(p, 2) - 8388640.0f, x.z, a);
    b = fmaf(code_at(p, 3) - 8388640.0f, x.w, b);
    return a + b;
}

/* Four signed int8 quants (XOR 0x80 -> offset by -128 -> 2^23 + 128 = 8388736) dotted with x. */
__device__ __forceinline__ float dot4_s8(uint32_t p_xor80, float4 x) {
    float a = fmaf(code_at(p_xor80, 0) - 8388736.0f, x.x, 0.0f);
    float b = fmaf(code_at(p_xor80, 1) - 8388736.0f, x.y, 0.0f);
    a = fmaf(code_at(p_xor80, 2) - 8388736.0f, x.z, a);
    b = fmaf(code_at(p_xor80, 3) - 8388736.0f, x.w, b);
    return a + b;
}

/* Apply Q4_K/Q5_K super-block header (d, dmin, packed 6-bit scales/mins) for chunk `chunk`
 * (sub-blocks 2*chunk and 2*chunk+1) to dot sums (s0, s1) and activation sums (sx0, sx1). */
__device__ __forceinline__ float apply_k4_head(const unsigned char *blk, int chunk, float s0,
                                               float s1, float sx0, float sx1) {
    const uint4 head = load_line(blk);
    unsigned sc0, mn0, sc1, mn1;
    scale_min_k4(head, 2 * chunk, sc0, mn0);
    scale_min_k4(head, 2 * chunk + 1, sc1, mn1);
    const float d = __half2float(__ushort_as_half((unsigned short)head.x));
    const float dmin = __half2float(__ushort_as_half((unsigned short)(head.x >> 16)));
    return fmaf(d * code_f(sc0), s0, -(dmin * code_f(mn0)) * sx0) +
           fmaf(d * code_f(sc1), s1, -(dmin * code_f(mn1)) * sx1);
}

/* Q4_K decode dq matvec: 8 lanes per 144-byte super-block (4 super-blocks/warp), 2 rows/warp.
 * Each lane loads one aligned uint4 of qs (16 bytes -> 16 low-nibble + 16 high-nibble values)
 * per row and shares the streamed float4 activation loads and offset sums across both rows. */
template <bool EvictFirst>
__global__ void __launch_bounds__(kWarps * 32, 8)
matvec_dq_q4k_kernel(const unsigned char *__restrict__ w, const float *__restrict__ x,
                     float *__restrict__ y, int rows, int blocks) {
    const int warp = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31u);
    const int row0 = ((int)blockIdx.x * kWarps + warp) * 2;
    if (row0 >= rows) {
        return;
    }
    const bool live1 = (row0 + 1) < rows;
    const int sb_in_warp = lane >> 3; /* 0..3: super-block within the warp pass */
    const int tid = lane & 7;         /* 0..7: 16-byte uint4 lane within qs[128] */
    const int chunk = tid >> 1;       /* 0..3: sub-block pair (2*chunk, 2*chunk+1) */
    const int half_c = tid & 1;       /* 0..1: low/high 16 values of the 32-value sub-block */
    const int x_off0 = 64 * chunk + 16 * half_c;
    const int x_off1 = x_off0 + 32;

    const size_t row_bytes = (size_t)blocks * kQ4kBlockBytes;
    const unsigned char *w0 = w + (size_t)row0 * row_bytes;
    const unsigned char *w1 = live1 ? (w0 + row_bytes) : w0;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    #pragma unroll (EvictFirst ? 1 : 2)
    for (int b = sb_in_warp; b < blocks; b += 4) {
        const size_t off = (size_t)b * kQ4kBlockBytes;
        const unsigned char *b0 = w0 + off;
        const unsigned char *b1 = w1 + off;
        const uint4 qs0 = fifi_matvec::ld_u4_opt(
            reinterpret_cast<const uint4 *>(b0 + 16 + 16 * tid), EvictFirst);
        const uint4 qs1 = live1 ? fifi_matvec::ld_u4_opt(
                                      reinterpret_cast<const uint4 *>(b1 + 16 + 16 * tid), EvictFirst)
                                : make_uint4(0u, 0u, 0u, 0u);
        const uint32_t q0v[4] = {qs0.x, qs0.y, qs0.z, qs0.w};
        const uint32_t q1v[4] = {qs1.x, qs1.y, qs1.z, qs1.w};
        const float *xb0 = x + (size_t)b * kQK + x_off0;
        const float *xb1 = x + (size_t)b * kQK + x_off1;

        float s0_0 = 0.0f, s0_1 = 0.0f, sx0 = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float4 xv = *reinterpret_cast<const float4 *>(xb0 + 4 * i);
            sx0 += sum4(xv);
            s0_0 += dot4_u(q0v[i] & 0x0F0F0F0Fu, xv);
            if (live1) {
                s0_1 += dot4_u(q1v[i] & 0x0F0F0F0Fu, xv);
            }
        }
        float s1_0 = 0.0f, s1_1 = 0.0f, sx1 = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float4 xv = *reinterpret_cast<const float4 *>(xb1 + 4 * i);
            sx1 += sum4(xv);
            s1_0 += dot4_u((q0v[i] >> 4) & 0x0F0F0F0Fu, xv);
            if (live1) {
                s1_1 += dot4_u((q1v[i] >> 4) & 0x0F0F0F0Fu, xv);
            }
        }
        acc0 += apply_k4_head(b0, chunk, s0_0, s1_0, sx0, sx1);
        if (live1) {
            acc1 += apply_k4_head(b1, chunk, s0_1, s1_1, sx0, sx1);
        }
    }
    #pragma unroll
    for (int bit = 16; bit > 0; bit >>= 1) {
        acc0 += __shfl_xor_sync(0xffffffffu, acc0, bit);
        acc1 += __shfl_xor_sync(0xffffffffu, acc1, bit);
    }
    if (lane == 0) {
        y[row0] = acc0;
        if (live1) {
            y[row0 + 1] = acc1;
        }
    }
}

/* Q5_K decode dq matvec: 16 lanes per 176-byte super-block (2 super-blocks/warp), 1 row/warp.
 * Each lane reads an aligned uint2 of qs (8 bytes) and the matching aligned uint2 of qh (8 bytes),
 * decoding 8 low-nibble + 8 high-nibble values with streamed float4 activation loads. */
template <bool EvictFirst>
__global__ void __launch_bounds__(kWarps * 32, 8)
matvec_dq_q5k_kernel(const unsigned char *__restrict__ w, const float *__restrict__ x,
                     float *__restrict__ y, int rows, int blocks) {
    const int warp = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31u);
    const int row = (int)blockIdx.x * kWarps + warp;
    if (row >= rows) {
        return;
    }
    const int sb_in_warp = lane >> 4; /* 0..1: super-block within the warp pass */
    const int tid = lane & 15;        /* 0..15: 8-byte uint2 lane within qs[128] */
    const int chunk = tid >> 2;       /* 0..3: sub-block pair (2*chunk, 2*chunk+1) */
    const int pair = tid & 3;         /* 0..3: 8-value group within the 32-value sub-block */
    const int x_off0 = 64 * chunk + 8 * pair;
    const int x_off1 = x_off0 + 32;
    const unsigned bit0 = 2u * (unsigned)chunk;
    const unsigned char *wrow = w + (size_t)row * (size_t)blocks * kQ5kBlockBytes;

    float acc = 0.0f;
    #pragma unroll 4
    for (int b = sb_in_warp; b < blocks; b += 2) {
        const unsigned char *blk = wrow + (size_t)b * kQ5kBlockBytes;
        const uint2 qs = fifi_matvec::ld_u2_opt(
            reinterpret_cast<const uint2 *>(blk + 48 + 8 * tid), EvictFirst);
        const uint2 qh = *reinterpret_cast<const uint2 *>(blk + 16 + 8 * pair);
        const uint32_t h0 = qh.x >> bit0;
        const uint32_t h1 = qh.y >> bit0;
        const float *xb = x + (size_t)b * kQK;

        const float4 x0a = *reinterpret_cast<const float4 *>(xb + x_off0);
        const float4 x0b = *reinterpret_cast<const float4 *>(xb + x_off0 + 4);
        const float s0 = dot4_u((qs.x & 0x0F0F0F0Fu) | ((h0 & 0x01010101u) << 4), x0a) +
                         dot4_u((qs.y & 0x0F0F0F0Fu) | ((h1 & 0x01010101u) << 4), x0b);
        const float sx0 = sum4(x0a) + sum4(x0b);

        const float4 x1a = *reinterpret_cast<const float4 *>(xb + x_off1);
        const float4 x1b = *reinterpret_cast<const float4 *>(xb + x_off1 + 4);
        const float s1 = dot4_u(((qs.x >> 4) & 0x0F0F0F0Fu) | ((h0 & 0x02020202u) << 3), x1a) +
                         dot4_u(((qs.y >> 4) & 0x0F0F0F0Fu) | ((h1 & 0x02020202u) << 3), x1b);
        const float sx1 = sum4(x1a) + sum4(x1b);

        acc += apply_k4_head(blk, chunk, s0, s1, sx0, sx1);
    }
    #pragma unroll
    for (int bit = 16; bit > 0; bit >>= 1) {
        acc += __shfl_xor_sync(0xffffffffu, acc, bit);
    }
    if (lane == 0) {
        y[row] = acc;
    }
}

/* Q6_K decode dq matvec: all 32 lanes cooperate on one 210-byte super-block per pass (1 row/warp).
 * Lane l reads ql word l (128 contiguous bytes across the warp) and the matching 4-byte qh word
 * via two u16 loads (every 210-byte block starts on an even address), decoding 4 low-nibble values
 * in quarter q_bit and 4 high-nibble values in quarter q_bit + 2 without reloading ql or qh. */
template <bool EvictFirst>
__global__ void __launch_bounds__(kWarps * 32, 8)
matvec_dq_q6k_kernel(const unsigned char *__restrict__ w, const float *__restrict__ x,
                     float *__restrict__ y, int rows, int blocks) {
    const int warp = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31u);
    const int row = (int)blockIdx.x * kWarps + warp;
    if (row >= rows) {
        return;
    }
    const int half = lane >> 4;        /* 0 or 1: 128-value half of the super-block */
    const int q_bit = (lane >> 3) & 1; /* 0 or 1: quarter pair (0,2) or (1,3) */
    const int word = lane & 7;         /* 0..7: 4-value word within a 32-value quarter */
    const int qh_shift = 2 * q_bit;
    const int sc_off = 192 + 8 * half + 2 * q_bit + (word >> 2);
    const int x_off0 = 128 * half + 32 * q_bit + 4 * word;
    const int x_off1 = x_off0 + 64;
    const unsigned char *wrow = w + (size_t)row * (size_t)blocks * kQ6kBlockBytes;

    float acc = 0.0f;
    #pragma unroll 4
    for (int b = 0; b < blocks; ++b) {
        const unsigned char *blk = wrow + (size_t)b * kQ6kBlockBytes;
        const uint32_t vl = fifi_matvec::u32_align2_opt(blk + 4 * lane, EvictFirst);
        const uint32_t vh =
            fifi_matvec::u32_align2_opt(blk + 128 + 32 * half + 4 * word, EvictFirst) >> qh_shift;
        const float d = half_at(blk + 208);
        const float ds0 = d * (float)(signed char)blk[sc_off];
        const float ds1 = d * (float)(signed char)blk[sc_off + 4];
        const uint32_t p0 = (vl & 0x0F0F0F0Fu) | ((vh << 4) & 0x30303030u);
        const uint32_t p1 = ((vl >> 4) & 0x0F0F0F0Fu) | (vh & 0x30303030u);
        const float4 x0 = *reinterpret_cast<const float4 *>(x + (size_t)b * kQK + x_off0);
        const float4 x1 = *reinterpret_cast<const float4 *>(x + (size_t)b * kQK + x_off1);
        acc = fmaf(ds0, dot4_q6k(p0, x0), fmaf(ds1, dot4_q6k(p1, x1), acc));
    }
    #pragma unroll
    for (int bit = 16; bit > 0; bit >>= 1) {
        acc += __shfl_xor_sync(0xffffffffu, acc, bit);
    }
    if (lane == 0) {
        y[row] = acc;
    }
}

/* Q8_0 decode dq matvec: 8 lanes per 34-byte block (4 blocks/warp, 128 values/pass), 1 row/warp.
 * Each lane reads 4 contiguous int8 quants via two u16 loads (zero warp divergence across block
 * parity) and one aligned float4 activation vector. */
template <bool EvictFirst>
__global__ void __launch_bounds__(kWarps * 32, 8)
matvec_dq_q80_kernel(const unsigned char *__restrict__ w, const float *__restrict__ x,
                     float *__restrict__ y, int rows, int w_blocks) {
    const int warp = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31u);
    const int row = (int)blockIdx.x * kWarps + warp;
    if (row >= rows) {
        return;
    }
    const int blk_in_warp = lane >> 3; /* 0..3: Q8_0 block within the warp pass */
    const int sub = lane & 7;          /* 0..7: 4-value group within the 32-value block */
    const unsigned char *wrow = w + (size_t)row * (size_t)w_blocks * kQ80BlockBytes;

    float acc = 0.0f;
    #pragma unroll 4
    for (int b = blk_in_warp; b < w_blocks; b += 4) {
        const unsigned char *wb = wrow + (size_t)b * kQ80BlockBytes;
        const uint32_t v = fifi_matvec::u32_align2_opt(wb + 2 + 4 * sub, EvictFirst) ^ 0x80808080u;
        const float d = half_at(wb);
        const float4 xv = *reinterpret_cast<const float4 *>(x + (size_t)b * 32 + 4 * sub);
        acc = fmaf(d, dot4_s8(v, xv), acc);
    }
    #pragma unroll
    for (int bit = 16; bit > 0; bit >>= 1) {
        acc += __shfl_xor_sync(0xffffffffu, acc, bit);
    }
    if (lane == 0) {
        y[row] = acc;
    }
}

/* Decode Q4_K/Q5_K header scales and mins once for a super-block chunk, matching apply_k4_head. */
__device__ __forceinline__ void k4_head_factors(const unsigned char *blk, int chunk, float &ds0,
                                                float &dm0, float &ds1, float &dm1) {
    const uint4 head = load_line(blk);
    unsigned sc0, mn0, sc1, mn1;
    scale_min_k4(head, 2 * chunk, sc0, mn0);
    scale_min_k4(head, 2 * chunk + 1, sc1, mn1);
    const float d = __half2float(__ushort_as_half((unsigned short)head.x));
    const float dmin = __half2float(__ushort_as_half((unsigned short)(head.x >> 16)));
    ds0 = d * code_f(sc0);
    dm0 = -(dmin * code_f(mn0));
    ds1 = d * code_f(sc1);
    dm1 = -(dmin * code_f(mn1));
}

// R rows per warp share the activation loads without changing any column's reduction tree.
template <int R, int N>
__device__ __forceinline__ void store_cols(float (&acc)[R][N], float *y, int row, int rows,
                                          int y_ld, int lane) {
    #pragma unroll
    for (int bit = 16; bit > 0; bit >>= 1) {
        #pragma unroll
        for (int c = 0; c < N; ++c) {
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                acc[r][c] += __shfl_xor_sync(0xffffffffu, acc[r][c], bit);
            }
        }
    }
    if (lane == 0) {
        #pragma unroll
        for (int c = 0; c < N; ++c) {
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                if (row + r < rows) {
                    y[(size_t)c * y_ld + row + r] = acc[r][c];
                }
            }
        }
    }
}

template <int N, int R = 1, bool EvictFirst = false>
__global__ void __launch_bounds__(kWarps * 32, (R == 2 ? 3 : 4))
matvec_dq_q4k_cols_kernel(const unsigned char *__restrict__ w, const float *__restrict__ x,
                          float *__restrict__ y, int rows, int blocks, int y_ld) {
    const int warp = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31u);
    const int row = ((int)blockIdx.x * kWarps + warp) * R;
    if (row >= rows) {
        return;
    }
    const int sb_in_warp = lane >> 3;
    const int tid = lane & 7;
    const int chunk = tid >> 1;
    const int half_c = tid & 1;
    const int x_off0 = 64 * chunk + 16 * half_c;
    const int x_off1 = x_off0 + 32;
    const size_t k = (size_t)blocks * kQK;
    float acc[R][N] = {};
    for (int b = sb_in_warp; b < blocks; b += 4) {
        uint32_t qv[R][4];
        float ds0[R], dm0[R], ds1[R], dm1[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            // Reuse the last live row for an odd tail; never form an out-of-range block.
            const int wr = row + r < rows ? row + r : row;
            const unsigned char *blk = w + ((size_t)wr * blocks + b) * kQ4kBlockBytes;
            const uint4 qs = fifi_matvec::ld_u4_opt(
                reinterpret_cast<const uint4 *>(blk + 16 + 16 * tid), EvictFirst);
            qv[r][0] = qs.x;
            qv[r][1] = qs.y;
            qv[r][2] = qs.z;
            qv[r][3] = qs.w;
            k4_head_factors(blk, chunk, ds0[r], dm0[r], ds1[r], dm1[r]);
        }
        const size_t bx0 = (size_t)b * kQK + x_off0;
        const size_t bx1 = (size_t)b * kQK + x_off1;
        #pragma unroll
        for (int c = 0; c < N; ++c) {
            const float *xb0 = x + (size_t)c * k + bx0;
            const float *xb1 = x + (size_t)c * k + bx1;
            float s0[R] = {}, sx0 = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float4 xv = *reinterpret_cast<const float4 *>(xb0 + 4 * i);
                sx0 += sum4(xv);
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    s0[r] += dot4_u(qv[r][i] & 0x0F0F0F0Fu, xv);
                }
            }
            float s1[R] = {}, sx1 = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float4 xv = *reinterpret_cast<const float4 *>(xb1 + 4 * i);
                sx1 += sum4(xv);
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    s1[r] += dot4_u((qv[r][i] >> 4) & 0x0F0F0F0Fu, xv);
                }
            }
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                acc[r][c] += fmaf(ds0[r], s0[r], dm0[r] * sx0) + fmaf(ds1[r], s1[r], dm1[r] * sx1);
            }
        }
    }
    store_cols(acc, y, row, rows, y_ld, lane);
}

template <int N, bool EvictFirst = false>
__global__ void __launch_bounds__(kWarps * 32, 4)
matvec_dq_q5k_cols_kernel(const unsigned char *__restrict__ w, const float *__restrict__ x,
                          float *__restrict__ y, int rows, int blocks, int y_ld) {
    const int warp = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31u);
    const int row = (int)blockIdx.x * kWarps + warp;
    if (row >= rows) {
        return;
    }
    const int sb_in_warp = lane >> 4;
    const int tid = lane & 15;
    const int chunk = tid >> 2;
    const int pair = tid & 3;
    const int x_off0 = 64 * chunk + 8 * pair;
    const int x_off1 = x_off0 + 32;
    const unsigned bit0 = 2u * (unsigned)chunk;
    const size_t k = (size_t)blocks * kQK;
    const unsigned char *wrow = w + (size_t)row * (size_t)blocks * kQ5kBlockBytes;

    float acc[N];
    #pragma unroll
    for (int c = 0; c < N; ++c) {
        acc[c] = 0.0f;
    }
    for (int b = sb_in_warp; b < blocks; b += 2) {
        const unsigned char *blk = wrow + (size_t)b * kQ5kBlockBytes;
        const uint2 qs = fifi_matvec::ld_u2_opt(
            reinterpret_cast<const uint2 *>(blk + 48 + 8 * tid), EvictFirst);
        const uint2 qh = *reinterpret_cast<const uint2 *>(blk + 16 + 8 * pair);
        const uint32_t h0 = qh.x >> bit0;
        const uint32_t h1 = qh.y >> bit0;
        const uint32_t p0a = (qs.x & 0x0F0F0F0Fu) | ((h0 & 0x01010101u) << 4);
        const uint32_t p0b = (qs.y & 0x0F0F0F0Fu) | ((h1 & 0x01010101u) << 4);
        const uint32_t p1a = ((qs.x >> 4) & 0x0F0F0F0Fu) | ((h0 & 0x02020202u) << 3);
        const uint32_t p1b = ((qs.y >> 4) & 0x0F0F0F0Fu) | ((h1 & 0x02020202u) << 3);
        float ds0, dm0, ds1, dm1;
        k4_head_factors(blk, chunk, ds0, dm0, ds1, dm1);
        const size_t bx = (size_t)b * kQK;
        #pragma unroll
        for (int c = 0; c < N; ++c) {
            const float *xb = x + (size_t)c * k + bx;
            const float4 x0a = *reinterpret_cast<const float4 *>(xb + x_off0);
            const float4 x0b = *reinterpret_cast<const float4 *>(xb + x_off0 + 4);
            const float s0 = dot4_u(p0a, x0a) + dot4_u(p0b, x0b);
            const float sx0 = sum4(x0a) + sum4(x0b);

            const float4 x1a = *reinterpret_cast<const float4 *>(xb + x_off1);
            const float4 x1b = *reinterpret_cast<const float4 *>(xb + x_off1 + 4);
            const float s1 = dot4_u(p1a, x1a) + dot4_u(p1b, x1b);
            const float sx1 = sum4(x1a) + sum4(x1b);

            acc[c] += fmaf(ds0, s0, dm0 * sx0) + fmaf(ds1, s1, dm1 * sx1);
        }
    }
    #pragma unroll
    for (int bit = 16; bit > 0; bit >>= 1) {
        #pragma unroll
        for (int c = 0; c < N; ++c) {
            acc[c] += __shfl_xor_sync(0xffffffffu, acc[c], bit);
        }
    }
    if (lane == 0) {
        #pragma unroll
        for (int c = 0; c < N; ++c) {
            y[(size_t)c * (size_t)y_ld + (size_t)row] = acc[c];
        }
    }
}

template <int N, int R = 1, bool EvictFirst = false>
__global__ void __launch_bounds__(kWarps * 32, (R == 2 ? 3 : 4))
matvec_dq_q6k_cols_kernel(const unsigned char *__restrict__ w, const float *__restrict__ x,
                          float *__restrict__ y, int rows, int blocks, int y_ld) {
    const int warp = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31u);
    const int row = ((int)blockIdx.x * kWarps + warp) * R;
    if (row >= rows) {
        return;
    }
    const int half = lane >> 4;
    const int q_bit = (lane >> 3) & 1;
    const int word = lane & 7;
    const int qh_shift = 2 * q_bit;
    const int sc_off = 192 + 8 * half + 2 * q_bit + (word >> 2);
    const int x_off0 = 128 * half + 32 * q_bit + 4 * word;
    const int x_off1 = x_off0 + 64;
    const size_t k = (size_t)blocks * kQK;
    float acc[R][N] = {};
    for (int b = 0; b < blocks; ++b) {
        uint32_t p0[R], p1[R];
        float ds0[R], ds1[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            // Reuse the last live row for an odd tail; never form an out-of-range block.
            const int wr = row + r < rows ? row + r : row;
            const unsigned char *blk = w + ((size_t)wr * blocks + b) * kQ6kBlockBytes;
            const uint32_t vl = fifi_matvec::u32_align2_opt(blk + 4 * lane, EvictFirst);
            const uint32_t vh =
                fifi_matvec::u32_align2_opt(blk + 128 + 32 * half + 4 * word, EvictFirst) >> qh_shift;
            const float d = half_at(blk + 208);
            ds0[r] = d * (float)(signed char)blk[sc_off];
            ds1[r] = d * (float)(signed char)blk[sc_off + 4];
            p0[r] = (vl & 0x0F0F0F0Fu) | ((vh << 4) & 0x30303030u);
            p1[r] = ((vl >> 4) & 0x0F0F0F0Fu) | (vh & 0x30303030u);
        }
        const size_t bx0 = (size_t)b * kQK + x_off0;
        const size_t bx1 = (size_t)b * kQK + x_off1;
        #pragma unroll
        for (int c = 0; c < N; ++c) {
            const float4 x0 = *reinterpret_cast<const float4 *>(x + (size_t)c * k + bx0);
            const float4 x1 = *reinterpret_cast<const float4 *>(x + (size_t)c * k + bx1);
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                acc[r][c] = fmaf(ds0[r], dot4_q6k(p0[r], x0),
                                 fmaf(ds1[r], dot4_q6k(p1[r], x1), acc[r][c]));
            }
        }
    }
    store_cols(acc, y, row, rows, y_ld, lane);
}

template <int N, bool EvictFirst = false>
__global__ void __launch_bounds__(kWarps * 32, 4)
matvec_dq_q80_cols_kernel(const unsigned char *__restrict__ w, const float *__restrict__ x,
                          float *__restrict__ y, int rows, int w_blocks, int y_ld) {
    const int warp = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31u);
    const int row = (int)blockIdx.x * kWarps + warp;
    if (row >= rows) {
        return;
    }
    const int blk_in_warp = lane >> 3;
    const int sub = lane & 7;
    const size_t k = (size_t)w_blocks * 32;
    const unsigned char *wrow = w + (size_t)row * (size_t)w_blocks * kQ80BlockBytes;

    float acc[N];
    #pragma unroll
    for (int c = 0; c < N; ++c) {
        acc[c] = 0.0f;
    }
    for (int b = blk_in_warp; b < w_blocks; b += 4) {
        const unsigned char *wb = wrow + (size_t)b * kQ80BlockBytes;
        const uint32_t v = fifi_matvec::u32_align2_opt(wb + 2 + 4 * sub, EvictFirst) ^ 0x80808080u;
        const float d = half_at(wb);
        const size_t bx = (size_t)b * 32 + 4 * sub;
        #pragma unroll
        for (int c = 0; c < N; ++c) {
            const float4 xv = *reinterpret_cast<const float4 *>(x + (size_t)c * k + bx);
            acc[c] = fmaf(d, dot4_s8(v, xv), acc[c]);
        }
    }
    #pragma unroll
    for (int bit = 16; bit > 0; bit >>= 1) {
        #pragma unroll
        for (int c = 0; c < N; ++c) {
            acc[c] += __shfl_xor_sync(0xffffffffu, acc[c], bit);
        }
    }
    if (lane == 0) {
        #pragma unroll
        for (int c = 0; c < N; ++c) {
            y[(size_t)c * (size_t)y_ld + (size_t)row] = acc[c];
        }
    }
}

template <int N, bool Pair, bool EvictFirst>
void launch_cols_n(int type, const unsigned char *w, const float *x, float *y, int k, int rows,
                   int y_ld, cudaStream_t stream) {
    constexpr int q4_rows = Pair ? 2 : 1;
    constexpr int q6_rows = Pair && N >= 7 ? 2 : 1;
    const unsigned int grid = (unsigned int)(((size_t)rows + kWarps - 1) / kWarps);
    const unsigned int paired_grid = (grid + 1) / 2;
    const int blocks = k / kQK;
    if (type == INFERENCE_CUDA_TYPE_Q4_K) {
        matvec_dq_q4k_cols_kernel<N, q4_rows, EvictFirst>
            <<<q4_rows == 2 ? paired_grid : grid, kWarps * 32, 0, stream>>>(
                w, x, y, rows, blocks, y_ld);
    } else if (type == INFERENCE_CUDA_TYPE_Q5_K) {
        matvec_dq_q5k_cols_kernel<N, EvictFirst><<<grid, kWarps * 32, 0, stream>>>(
            w, x, y, rows, blocks, y_ld);
    } else if (type == INFERENCE_CUDA_TYPE_Q6_K) {
        matvec_dq_q6k_cols_kernel<N, q6_rows, EvictFirst>
            <<<q6_rows == 2 ? paired_grid : grid, kWarps * 32, 0, stream>>>(
                w, x, y, rows, blocks, y_ld);
    } else {
        const int w_blocks = k / 32;
        matvec_dq_q80_cols_kernel<N, EvictFirst>
            <<<grid, kWarps * 32, 0, stream>>>(w, x, y, rows, w_blocks, y_ld);
    }
}

template <int N, bool Pair>
void launch_cols_n(int type, const unsigned char *w, const float *x, float *y, int k, int rows,
                   int y_ld, cudaStream_t stream, bool evict_first) {
    if (evict_first) {
        launch_cols_n<N, Pair, true>(type, w, x, y, k, rows, y_ld, stream);
    } else {
        launch_cols_n<N, Pair, false>(type, w, x, y, k, rows, y_ld, stream);
    }
}

bool aligned(const void *p, size_t alignment) { return (uintptr_t)p % alignment == 0; }

bool apart(const void *a, size_t a_bytes, const void *b, size_t b_bytes) {
    return (uintptr_t)a + a_bytes <= (uintptr_t)b || (uintptr_t)b + b_bytes <= (uintptr_t)a;
}

}  // namespace

template <bool StreamWeights>
static int launch_one(const inference_cuda_matvec_dq_args *args, void *stream, int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (args == NULL || stream == NULL) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        const int k = args->k;
        const int rows = args->rows;
        const bool q4k = args->type == INFERENCE_CUDA_TYPE_Q4_K;
        const bool q5k = args->type == INFERENCE_CUDA_TYPE_Q5_K;
        const bool q6k = args->type == INFERENCE_CUDA_TYPE_Q6_K;
        const bool q80 = args->type == INFERENCE_CUDA_TYPE_Q8_0;
        if (args->w == NULL || args->x == NULL || args->y == NULL || k <= 0 || k % kQK != 0 ||
            rows <= 0 || !(q4k || q5k || q6k || q80)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        const size_t blocks = (size_t)k / kQK;
        const int block_bytes = q4k ? kQ4kBlockBytes
                              : q5k ? kQ5kBlockBytes
                              : q6k ? kQ6kBlockBytes
                                    : 8 * kQ80BlockBytes;
        const size_t w_bytes = (size_t)rows * blocks * (size_t)block_bytes;
        const size_t x_bytes = (size_t)k * sizeof(float);
        const size_t y_bytes = (size_t)rows * sizeof(float);
        if (!aligned(args->w, 16) || !aligned(args->x, 16) || !aligned(args->y, 4) ||
            !apart(args->y, y_bytes, args->w, w_bytes) ||
            !apart(args->y, y_bytes, args->x, x_bytes)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        const unsigned char *w = (const unsigned char *)args->w;
        const float *x = (const float *)args->x;
        cudaStream_t cu_stream = (cudaStream_t)stream;
        const bool evict_first = fifi_matvec::matvec_weight_evict_first_enabled();
        if (q4k) {
            const unsigned int grid =
                (unsigned int)(((size_t)rows + 2 * kWarps - 1) / (2 * kWarps));
#ifdef INFERENCE_CUDA_ARMS_QUALIFICATION
            if constexpr (StreamWeights) {
                int dev = 0, cache = 0, limit = 0;
                Failure f;
                f.record(cudaGetDevice(&dev), INFERENCE_CUDA_STAGE_LAUNCH);
                if (f.ok()) f.record(cudaDeviceGetAttribute(&cache, cudaDevAttrL2CacheSize, dev),
                                     INFERENCE_CUDA_STAGE_LAUNCH);
                if (f.ok()) f.record(cudaDeviceGetAttribute(&limit, cudaDevAttrMaxAccessPolicyWindowSize, dev),
                                     INFERENCE_CUDA_STAGE_LAUNCH);
                if (!f.ok()) {
                    report_stage(out_stage, f.stage);
                    return (int)f.err;
                }
                // Only a full, single-pass matrix larger than this device's L2. A launch
                // attribute follows capture without modifying the stream or reserving cache.
                if (cache > 0 && limit > 0 && w_bytes > (size_t)cache && w_bytes <= (size_t)limit) {
                    cudaLaunchAttribute hint{};
                    hint.id = cudaLaunchAttributeAccessPolicyWindow;
                    hint.val.accessPolicyWindow = {const_cast<unsigned char *>(w), w_bytes, 1.f,
                                                   cudaAccessPropertyStreaming, cudaAccessPropertyNormal};
                    cudaLaunchConfig_t config{};
                    config.gridDim = dim3(grid);
                    config.blockDim = dim3(kWarps * 32);
                    config.stream = cu_stream;
                    config.attrs = &hint;
                    config.numAttrs = 1;
                    auto kernel = evict_first ? matvec_dq_q4k_kernel<true> : matvec_dq_q4k_kernel<false>;
                    f.record(cudaLaunchKernelEx(&config, kernel, w, x, args->y, rows, (int)blocks),
                             INFERENCE_CUDA_STAGE_LAUNCH);
                    f.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
                    report_stage(out_stage, f.stage);
                    static std::atomic_flag reported = ATOMIC_FLAG_INIT;
                    if (f.ok() && !reported.test_and_set(std::memory_order_relaxed)) {
                        std::fprintf(stderr, "DQ L2 stream: submitted device=%d bytes=%zu l2=%d\n",
                                     dev, w_bytes, cache);
                    }
                    return (int)f.err;
                }
            }
#endif
            if (evict_first) {
                matvec_dq_q4k_kernel<true><<<grid, kWarps * 32, 0, cu_stream>>>(w, x, args->y, rows,
                                                                                (int)blocks);
            } else {
                matvec_dq_q4k_kernel<false><<<grid, kWarps * 32, 0, cu_stream>>>(w, x, args->y, rows,
                                                                                 (int)blocks);
            }
        } else {
            const unsigned int grid = (unsigned int)(((size_t)rows + kWarps - 1) / kWarps);
            if (q5k) {
                if (evict_first) {
                    matvec_dq_q5k_kernel<true><<<grid, kWarps * 32, 0, cu_stream>>>(w, x, args->y,
                                                                                    rows,
                                                                                    (int)blocks);
                } else {
                    matvec_dq_q5k_kernel<false><<<grid, kWarps * 32, 0, cu_stream>>>(w, x, args->y,
                                                                                     rows,
                                                                                     (int)blocks);
                }
            } else if (q6k) {
                if (evict_first) {
                    matvec_dq_q6k_kernel<true><<<grid, kWarps * 32, 0, cu_stream>>>(w, x, args->y,
                                                                                    rows,
                                                                                    (int)blocks);
                } else {
                    matvec_dq_q6k_kernel<false><<<grid, kWarps * 32, 0, cu_stream>>>(w, x, args->y,
                                                                                     rows,
                                                                                     (int)blocks);
                }
            } else {
                const int w_blocks = k / 32;
                if (evict_first) {
                    matvec_dq_q80_kernel<true><<<grid, kWarps * 32, 0, cu_stream>>>(w, x, args->y,
                                                                                    rows, w_blocks);
                } else {
                    matvec_dq_q80_kernel<false><<<grid, kWarps * 32, 0, cu_stream>>>(w, x, args->y,
                                                                                     rows,
                                                                                     w_blocks);
                }
            }
        }
        Failure failure;
        failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
        report_stage(out_stage, failure.stage);
        return (int)failure.err;
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

extern "C" int inference_cuda_matvec_dq_launch(const inference_cuda_matvec_dq_args *args,
                                                void *stream, int *out_stage) {
    return launch_one<false>(args, stream, out_stage);
}

#ifdef INFERENCE_CUDA_ARMS_QUALIFICATION
extern "C" int inference_cuda_matvec_dq_stream_launch(const inference_cuda_matvec_dq_args *args,
                                                       void *stream, int *out_stage) {
    return launch_one<true>(args, stream, out_stage);
}
#endif

template <bool Pair>
static int launch_cols(const inference_cuda_matvec_dq_cols_args *args, void *stream, int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (args == NULL || stream == NULL) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        const int k = args->k;
        const int rows = args->rows;
        const int ncols = args->ncols;
        const int y_ld = args->y_ld;
        const bool q4k = args->type == INFERENCE_CUDA_TYPE_Q4_K;
        const bool q5k = args->type == INFERENCE_CUDA_TYPE_Q5_K;
        const bool q6k = args->type == INFERENCE_CUDA_TYPE_Q6_K;
        const bool q80 = args->type == INFERENCE_CUDA_TYPE_Q8_0;
        if (args->w == NULL || args->x == NULL || args->y == NULL || k <= 0 || k % kQK != 0 ||
            rows <= 0 || ncols < 1 || ncols > 8 || y_ld < rows || !(q4k || q5k || q6k || q80)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        if (ncols == 1) {
            const inference_cuda_matvec_dq_args single = {
                args->w, args->x, args->y, k, rows, args->type,
            };
            return inference_cuda_matvec_dq_launch(&single, stream, out_stage);
        }
        const size_t blocks = (size_t)k / kQK;
        const int block_bytes = q4k ? kQ4kBlockBytes
                              : q5k ? kQ5kBlockBytes
                              : q6k ? kQ6kBlockBytes
                                    : 8 * kQ80BlockBytes;
        const size_t w_bytes = (size_t)rows * blocks * (size_t)block_bytes;
        const size_t x_bytes = (size_t)ncols * (size_t)k * sizeof(float);
        const size_t y_bytes = ((size_t)(ncols - 1) * (size_t)y_ld + (size_t)rows) * sizeof(float);
        if (!aligned(args->w, 16) || !aligned(args->x, 16) || !aligned(args->y, 4) ||
            !apart(args->y, y_bytes, args->w, w_bytes) ||
            !apart(args->y, y_bytes, args->x, x_bytes)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        const unsigned char *w = (const unsigned char *)args->w;
        const float *x = (const float *)args->x;
        cudaStream_t cu_stream = (cudaStream_t)stream;
        const bool evict_first = fifi_matvec::matvec_weight_evict_first_enabled();
        switch (ncols) {
            case 2:
                launch_cols_n<2, Pair>(args->type, w, x, args->y, k, rows, y_ld, cu_stream, evict_first);
                break;
            case 3:
                launch_cols_n<3, Pair>(args->type, w, x, args->y, k, rows, y_ld, cu_stream, evict_first);
                break;
            case 4:
                launch_cols_n<4, Pair>(args->type, w, x, args->y, k, rows, y_ld, cu_stream, evict_first);
                break;
            case 5:
                launch_cols_n<5, Pair>(args->type, w, x, args->y, k, rows, y_ld, cu_stream, evict_first);
                break;
            case 6:
                launch_cols_n<6, Pair>(args->type, w, x, args->y, k, rows, y_ld, cu_stream, evict_first);
                break;
            case 7:
                launch_cols_n<7, Pair>(args->type, w, x, args->y, k, rows, y_ld, cu_stream, evict_first);
                break;
            case 8:
                launch_cols_n<8, Pair>(args->type, w, x, args->y, k, rows, y_ld, cu_stream, evict_first);
                break;
            default:
                return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        Failure failure;
        failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
        report_stage(out_stage, failure.stage);
        return (int)failure.err;
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

extern "C" int inference_cuda_matvec_dq_cols_launch(
    const inference_cuda_matvec_dq_cols_args *args, void *stream, int *out_stage) {
    return launch_cols<false>(args, stream, out_stage);
}

#ifdef INFERENCE_CUDA_ARMS_QUALIFICATION
extern "C" int inference_cuda_matvec_dq_cols_pair_launch(
    const inference_cuda_matvec_dq_cols_args *args, void *stream, int *out_stage) {
    return launch_cols<true>(args, stream, out_stage);
}
#endif
