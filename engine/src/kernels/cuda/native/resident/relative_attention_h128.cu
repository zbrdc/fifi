/* Shared H_128 Walsh-Hadamard + symmetric Int4G32 / Int8G32 relative-attention CUDA kernels
 * for Inkling 2 (head_dim = 128, GQA group up to 8, learned relative bias, learned zero-value
 * attention sinks, and per-channel sigmoid output gate).
 *
 * Key properties:
 *  - Coalesced 64-byte warp loads for packed symmetric Int4G32 (`uint16_t` per lane = 4 nibbles
 *    all belonging to group `lane >> 3`, reading each K/V row ONCE across all G query heads).
 *  - Zero `__syncthreads()` inside the `0..kv_len` decode token loop (4 independent warps/block).
 *  - Optional exact F16 sink-token sidecar (`16 KiB` K+V per global visit for `sink_tokens = 4`)
 *    keeping the main ring pure 4-bit `72 B/head` (`-47.1%` vs `Int8G32`).
 *  - Inverse `D_l * H_128` fused directly into the 128-thread combine epilogue before `sigmoid(gate)`
 *    so decode incurs zero extra kernel launches for inverse rotation.
 */
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>

#include "abi.h"
#include "device.h"
#include "resident/hadamard_fwht.cuh"
#include "resident/relative_attention_h128.h"
#include "resident/step_params.h"

namespace {

constexpr int kHeadDim = 128;
constexpr int kHalfDim = 64;
constexpr int kGroup = 32;
constexpr int kGroups = kHeadDim / kGroup;  // 4
constexpr int kWarp = 32;
constexpr int kWarps = 4;
constexpr int kThreads = kWarps * kWarp;    // 128
constexpr int kPartWarps = 8;
constexpr int kPartThreads = kPartWarps * kWarp;  // 256
constexpr float kLog2e = 1.4426950408889634f;
constexpr float kLn2 = 0.6931471805599453f;
constexpr int kMaxHeads = 64;
constexpr int kMaxKvHeads = 32;
constexpr int kMaxGqa = 8;
constexpr int kMaxRelDims = 32;
constexpr int kMaxRows = 4096;
constexpr int kMaxCells = (1 << 30) - 1;
constexpr int kMaxSplits = INFERENCE_CUDA_REL_H128_MAX_SPLITS;
constexpr float kScale = 0.08838834764831844f;  // 1 / sqrt(128)
constexpr int kStatusInvalid = INFERENCE_CUDA_STATUS_INVALID_STEP_STATE;

using Args = inference_cuda_relative_h128_args;

__device__ __forceinline__ float rademacher_sign(uint64_t seed, int idx) {
    if (seed == INFERENCE_CUDA_REL_H128_SKIP_SEED) return 1.0f;
    return inference::hadamard_rademacher_sign(seed, idx);
}

__device__ __forceinline__ float fmax_nan(float a, float b) {
    const float m = fmaxf(a, b);
    const float n = (b != b) ? b : m;
    return (a != a) ? a : n;
}

__device__ __forceinline__ float warp_max_a(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmax_nan(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float fwht_128(float v, float *smem) {
    return inference::fwht_block<128>(v, smem);
}

__device__ __forceinline__ int quant_sym(float x, float s, unsigned short bits, int qmax) {
    if (bits == 0) return 0;
    const int q = __float2int_rn(__fdiv_rn(x, s));
    return max(-qmax, min(qmax, q));
}

/* Step 1: Rotate K/V (post-relative_prep) by R = H_128 D and write to packed Int4Sym or Int8 ring
 * (+ optional exact F16 sink sidecar for abs_pos < sink_tokens). */
template <int Fmt>
__global__ void rel_h128_append_k(Args a) {
    __shared__ float smem[kHeadDim];
    __shared__ unsigned char qk_nib[kHeadDim];
    __shared__ unsigned char qv_nib[kHeadDim];

    const int kvh = blockIdx.x;
    const int r = blockIdx.y;
    const int d = threadIdx.x;

    const long long base = a.pos_dev != nullptr ? (long long)(*a.pos_dev) : (long long)a.first_pos;
    if (base < 0 || base + a.rows > (long long)kMaxCells) {
        if (blockIdx.x == 0 && blockIdx.y == 0 && d == 0) {
            atomicOr(a.status, kStatusInvalid);
        }
        return;
    }
    const long long abs_pos = base + r;
    const size_t slot = (size_t)(abs_pos % (long long)a.capacity);
    const size_t in_at = ((size_t)r * a.kv_heads + kvh) * kHeadDim + d;

    float kx = a.k[in_at];
    float vx = a.v[in_at];
    if (a.sign_seed != INFERENCE_CUDA_REL_H128_SKIP_SEED) {
        const float sgn = rademacher_sign(a.sign_seed, d);
        kx = fwht_128(kx * sgn, smem);
        __syncthreads();
        vx = fwht_128(vx * sgn, smem);
    }

    if (a.sink_tokens > 0 && abs_pos < (long long)a.sink_tokens) {
        const size_t s_at = ((size_t)abs_pos * a.kv_heads + kvh) * kHeadDim + d;
        ((__half *)a.sink_keys)[s_at] = __float2half_rn(kx);
        ((__half *)a.sink_values)[s_at] = __float2half_rn(vx);
    }

    const int qmax = (Fmt == INFERENCE_CUDA_REL_H128_FMT_INT4_SYM) ? 7 : 127;
    const float qmax_f = (float)qmax;
    const float kmax = warp_max_a(fabsf(kx));
    const float vmax = warp_max_a(fabsf(vx));
    const unsigned short ks = __half_as_ushort(__float2half_rn(__fdiv_rn(kmax, qmax_f)));
    const unsigned short vs = __half_as_ushort(__float2half_rn(__fdiv_rn(vmax, qmax_f)));
    const float kden = __half2float(__ushort_as_half(ks));
    const float vden = __half2float(__ushort_as_half(vs));

    const size_t row_idx = slot * (size_t)a.kv_heads + (size_t)kvh;
    if constexpr (Fmt == INFERENCE_CUDA_REL_H128_FMT_INT4_SYM) {
        qk_nib[d] = (unsigned char)(quant_sym(kx, kden, ks, 7) + 8);
        qv_nib[d] = (unsigned char)(quant_sym(vx, vden, vs, 7) + 8);
        __syncthreads();
        if (d < kHalfDim) {
            const size_t pack_at = row_idx * kHalfDim + (size_t)d;
            ((unsigned char *)a.keys)[pack_at] =
                (unsigned char)((qk_nib[2 * d] & 0x0Fu) | ((qk_nib[2 * d + 1] & 0x0Fu) << 4));
            ((unsigned char *)a.values)[pack_at] =
                (unsigned char)((qv_nib[2 * d] & 0x0Fu) | ((qv_nib[2 * d + 1] & 0x0Fu) << 4));
        }
        if ((d & (kGroup - 1)) == 0) {
            const size_t sc_off = (size_t)a.capacity * a.kv_heads * kHalfDim;
            unsigned short *k_sc = reinterpret_cast<unsigned short *>((char *)a.keys + sc_off);
            unsigned short *v_sc = reinterpret_cast<unsigned short *>((char *)a.values + sc_off);
            k_sc[row_idx * kGroups + (d >> 5)] = ks;
            v_sc[row_idx * kGroups + (d >> 5)] = vs;
        }
    } else {
        ((signed char *)a.keys)[row_idx * kHeadDim + d] = (signed char)quant_sym(kx, kden, ks, 127);
        ((signed char *)a.values)[row_idx * kHeadDim + d] =
            (signed char)quant_sym(vx, vden, vs, 127);
        if ((d & (kGroup - 1)) == 0) {
            const size_t sc_off = (size_t)a.capacity * a.kv_heads * kHeadDim;
            unsigned short *k_sc = reinterpret_cast<unsigned short *>((char *)a.keys + sc_off);
            unsigned short *v_sc = reinterpret_cast<unsigned short *>((char *)a.values + sc_off);
            k_sc[row_idx * kGroups + (d >> 5)] = ks;
            v_sc[row_idx * kGroups + (d >> 5)] = vs;
        }
    }
}

/* Load 4 contiguous channels [4*lane .. 4*lane+3] (all inside group `lane >> 3`) from ring or F16 sink. */
template <int Fmt>
__device__ __forceinline__ void load_lane4(const void *ring, const void *sink_buf, int capacity,
                                           int kv_heads, int kvh, int sink_tokens,
                                           long long key_pos, int lane, float (&out)[4]) {
    if (sink_tokens > 0 && key_pos < (long long)sink_tokens) {
        const size_t base = ((size_t)key_pos * kv_heads + kvh) * kHeadDim + (size_t)lane * 4;
        const uint2 u = *reinterpret_cast<const uint2 *>((const __half *)sink_buf + base);
        out[0] = __half2float(__ushort_as_half((unsigned short)(u.x & 0xffffu)));
        out[1] = __half2float(__ushort_as_half((unsigned short)(u.x >> 16)));
        out[2] = __half2float(__ushort_as_half((unsigned short)(u.y & 0xffffu)));
        out[3] = __half2float(__ushort_as_half((unsigned short)(u.y >> 16)));
        return;
    }
    const size_t slot = (size_t)(key_pos % (long long)capacity);
    const size_t row_idx = slot * (size_t)kv_heads + (size_t)kvh;
    const int grp = lane >> 3;  // (4 * lane) / 32
    if constexpr (Fmt == INFERENCE_CUDA_REL_H128_FMT_INT4_SYM) {
        const size_t sc_off = (size_t)capacity * kv_heads * kHalfDim;
        const unsigned short *sc_ptr =
            reinterpret_cast<const unsigned short *>((const char *)ring + sc_off);
        const float s = __half2float(__ushort_as_half(sc_ptr[row_idx * kGroups + grp]));
        const unsigned short packed =
            reinterpret_cast<const unsigned short *>((const unsigned char *)ring + row_idx * kHalfDim)[lane];
        out[0] = (float)((int)(packed & 0x000Fu) - 8) * s;
        out[1] = (float)((int)((packed >> 4) & 0x000Fu) - 8) * s;
        out[2] = (float)((int)((packed >> 8) & 0x000Fu) - 8) * s;
        out[3] = (float)((int)((packed >> 12) & 0x000Fu) - 8) * s;
    } else {
        const size_t sc_off = (size_t)capacity * kv_heads * kHeadDim;
        const unsigned short *sc_ptr =
            reinterpret_cast<const unsigned short *>((const char *)ring + sc_off);
        const float s = __half2float(__ushort_as_half(sc_ptr[row_idx * kGroups + grp]));
        const uint32_t packed =
            reinterpret_cast<const uint32_t *>((const signed char *)ring + row_idx * kHeadDim)[lane];
        out[0] = (float)(signed char)(packed & 0xffu) * s;
        out[1] = (float)(signed char)((packed >> 8) & 0xffu) * s;
        out[2] = (float)(signed char)((packed >> 16) & 0xffu) * s;
        out[3] = (float)(signed char)((packed >> 24) & 0xffu) * s;
    }
}

/* Step 2: Coalesced split-K decode over 1 KV head serving ALL G query heads simultaneously.
 * Zero __syncthreads() inside the 0..kv_len token loop! */
template <int Fmt>
__device__ __forceinline__ void load_ring_raw_with_scale(
    const char *k_base, const unsigned short *k_sc_base, int kv_heads, int kvh, int slot,
    int lane, int grp, uint32_t &kcode_out, float &ks_out) {
    const size_t row_idx = (size_t)slot * (size_t)kv_heads + (size_t)kvh;
    if constexpr (Fmt == INFERENCE_CUDA_REL_H128_FMT_INT4_SYM) {
        kcode_out = (uint32_t)__ldg(
            reinterpret_cast<const unsigned short *>(k_base + row_idx * kHalfDim) + lane);
    } else {
        kcode_out = __ldg(reinterpret_cast<const uint32_t *>(k_base + row_idx * kHeadDim) + lane);
    }
    ks_out = __half2float(__ushort_as_half(__ldg(k_sc_base + row_idx * kGroups + grp)));
}

template <int Fmt>
__device__ __forceinline__ void unpack_lane4_raw(uint32_t packed, float s, float (&out)[4]) {
    if constexpr (Fmt == INFERENCE_CUDA_REL_H128_FMT_INT4_SYM) {
        out[0] = (float)((int)(packed & 0x000Fu) - 8) * s;
        out[1] = (float)((int)((packed >> 4) & 0x000Fu) - 8) * s;
        out[2] = (float)((int)((packed >> 8) & 0x000Fu) - 8) * s;
        out[3] = (float)((int)((packed >> 12) & 0x000Fu) - 8) * s;
    } else {
        out[0] = (float)(signed char)(packed & 0xffu) * s;
        out[1] = (float)(signed char)((packed >> 8) & 0xffu) * s;
        out[2] = (float)(signed char)((packed >> 16) & 0xffu) * s;
        out[3] = (float)(signed char)((packed >> 24) & 0xffu) * s;
    }
}

__device__ __forceinline__ int ring_slot_wrap(int slot0, int dist, int capacity) {
    const int s = slot0 - dist;
    return s < 0 ? s + capacity : s;
}

template <int Fmt, int kGqa>
__global__ void __launch_bounds__(kPartThreads) rel_h128_split_part_k(Args a) {
    __shared__ float s_fwht[kHeadDim];
    __shared__ float s_q[kGqa][kHeadDim];
    __shared__ float s_m[kGqa][kPartWarps];
    __shared__ float s_l[kGqa][kPartWarps];
    __shared__ float s_acc[kPartWarps][kHeadDim];

    const int kvh = blockIdx.x;
    const int sp = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int grp = lane >> 3;
    const int h0 = kvh * kGqa;

    const long long pos = (long long)(*a.pos_dev);
    if (pos < 0 || pos >= (long long)kMaxCells) {
#pragma unroll
        for (int g = 0; g < kGqa; ++g) {
            float *dst = a.split_scratch + ((size_t)(h0 + g) * a.splits + sp) * (2 + kHeadDim);
            if (tid == 0) {
                dst[0] = -INFINITY;
                dst[1] = 0.0f;
            }
            if (tid < kHeadDim) {
                dst[2 + tid] = 0.0f;
            }
        }
        return;
    }

    const int count = (int)min(pos + 1LL, (long long)a.capacity);
    const int chunk = (count + a.splits - 1) / a.splits;
    const int start = sp * chunk;
    const int end = min(start + chunk, count);
    if (start >= end) {
#pragma unroll
        for (int g = 0; g < kGqa; ++g) {
            float *dst = a.split_scratch + ((size_t)(h0 + g) * a.splits + sp) * (2 + kHeadDim);
            if (tid == 0) {
                dst[0] = -INFINITY;
                dst[1] = 0.0f;
            }
            if (tid < kHeadDim) {
                dst[2 + tid] = 0.0f;
            }
        }
        return;
    }

    /* Rotate all G query heads once in shared memory using all kPartThreads. */
    const float sgn = (tid < kHeadDim) ? rademacher_sign(a.sign_seed, tid) : 1.0f;
#pragma unroll
    for (int g = 0; g < kGqa; ++g) {
        float qv = (tid < kHeadDim) ? a.q[(size_t)(h0 + g) * kHeadDim + tid] : 0.0f;
        if (a.sign_seed != INFERENCE_CUDA_REL_H128_SKIP_SEED) {
            qv = fwht_128(qv * sgn, s_fwht);
        }
        if (tid < kHeadDim) {
            s_q[g][tid] = qv;
        }
    }
    __syncthreads();

    float q4[kGqa][4];
    float acc[kGqa][4];
    float rel[kGqa];
    float m_max[kGqa];
    float l_sum[kGqa];

    constexpr float kScaleLog2 = kScale * kLog2e;
#pragma unroll
    for (int g = 0; g < kGqa; ++g) {
        const int c0 = 4 * lane;
        q4[g][0] = s_q[g][c0 + 0] * kScaleLog2;
        q4[g][1] = s_q[g][c0 + 1] * kScaleLog2;
        q4[g][2] = s_q[g][c0 + 2] * kScaleLog2;
        q4[g][3] = s_q[g][c0 + 3] * kScaleLog2;
        rel[g] = (lane < a.relative_dims)
                     ? a.relative[(size_t)(h0 + g) * a.relative_dims + lane] * kLog2e
                     : 0.0f;
        m_max[g] = -INFINITY;
        l_sum[g] = 0.0f;
        acc[g][0] = 0.0f;
        acc[g][1] = 0.0f;
        acc[g][2] = 0.0f;
        acc[g][3] = 0.0f;
    }

    const int slot0 = (int)(pos % (long long)a.capacity);
    const size_t payload_row_bytes =
        (Fmt == INFERENCE_CUDA_REL_H128_FMT_INT4_SYM) ? (size_t)kHalfDim : (size_t)kHeadDim;
    const size_t sc_off = (size_t)a.capacity * a.kv_heads * payload_row_bytes;
    const char *const k_base = (const char *)a.keys;
    const char *const v_base = (const char *)a.values;
    const unsigned short *const k_sc_base = reinterpret_cast<const unsigned short *>(k_base + sc_off);
    const unsigned short *const v_sc_base = reinterpret_cast<const unsigned short *>(v_base + sc_off);

    const long long ring_only_end_ll =
        (a.sink_tokens > 0) ? (pos + 1LL - (long long)a.sink_tokens) : (long long)end;
    const int ring_end = (int)max((long long)start, min((long long)end, ring_only_end_ll));
    const int bias_end = min(ring_end, a.relative_extent);

    int dist = start + warp;

    /* Phase 1: biased non-sink ring tokens [start, min(ring_end, relative_extent)) */
    for (; dist < bias_end; dist += kPartWarps) {
        const int sl = ring_slot_wrap(slot0, dist, a.capacity);
        uint32_t kcode, vcode;
        float ks, vs;
        load_ring_raw_with_scale<Fmt>(k_base, k_sc_base, a.kv_heads, kvh, sl, lane, grp, kcode, ks);
        load_ring_raw_with_scale<Fmt>(v_base, v_sc_base, a.kv_heads, kvh, sl, lane, grp, vcode, vs);
        float kv[4], vv[4];
        unpack_lane4_raw<Fmt>(kcode, ks, kv);
        unpack_lane4_raw<Fmt>(vcode, vs, vv);
        const float tab =
            (lane < a.relative_dims) ? __ldg(a.table + (size_t)lane * a.relative_extent + dist) : 0.0f;
#pragma unroll
        for (int g = 0; g < kGqa; ++g) {
            float dot = fmaf(q4[g][0], kv[0], 0.0f);
            dot = fmaf(q4[g][1], kv[1], dot);
            dot = fmaf(q4[g][2], kv[2], dot);
            dot = fmaf(q4[g][3], kv[3], dot);
            const float score = warp_sum(dot) + warp_sum(rel[g] * tab);
            const float new_m = fmaxf(m_max[g], score);
            const float alpha = (m_max[g] == -INFINITY) ? 0.0f : exp2f(m_max[g] - new_m);
            const float w_j = exp2f(score - new_m);
            m_max[g] = new_m;
            l_sum[g] = fmaf(l_sum[g], alpha, w_j);
            acc[g][0] = fmaf(w_j, vv[0], acc[g][0] * alpha);
            acc[g][1] = fmaf(w_j, vv[1], acc[g][1] * alpha);
            acc[g][2] = fmaf(w_j, vv[2], acc[g][2] * alpha);
            acc[g][3] = fmaf(w_j, vv[3], acc[g][3] * alpha);
        }
    }

    /* Phase 2: unbiased non-sink hot loop [..., ring_end), kUnroll interleaved tokens */
    constexpr int kUnroll = (kGqa <= 4) ? 4 : 2;
    for (; dist + (kUnroll - 1) * kPartWarps < ring_end; dist += kUnroll * kPartWarps) {
        uint32_t kc[kUnroll], vc[kUnroll];
        float ks[kUnroll], vs[kUnroll];
#pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
            const int sl = ring_slot_wrap(slot0, dist + u * kPartWarps, a.capacity);
            load_ring_raw_with_scale<Fmt>(k_base, k_sc_base, a.kv_heads, kvh, sl, lane, grp, kc[u], ks[u]);
            load_ring_raw_with_scale<Fmt>(v_base, v_sc_base, a.kv_heads, kvh, sl, lane, grp, vc[u], vs[u]);
        }
        float kv[kUnroll][4], vv[kUnroll][4];
#pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
            unpack_lane4_raw<Fmt>(kc[u], ks[u], kv[u]);
            unpack_lane4_raw<Fmt>(vc[u], vs[u], vv[u]);
        }
#pragma unroll
        for (int g = 0; g < kGqa; ++g) {
            float sc[kUnroll];
#pragma unroll
            for (int u = 0; u < kUnroll; ++u) {
                float dot = fmaf(q4[g][0], kv[u][0], 0.0f);
                dot = fmaf(q4[g][1], kv[u][1], dot);
                dot = fmaf(q4[g][2], kv[u][2], dot);
                dot = fmaf(q4[g][3], kv[u][3], dot);
                sc[u] = warp_sum(dot);
            }
            float m_loc = sc[0];
#pragma unroll
            for (int u = 1; u < kUnroll; ++u) m_loc = fmaxf(m_loc, sc[u]);
            const float new_m = fmaxf(m_max[g], m_loc);
            if (!(new_m <= m_max[g])) {
                const float alpha = (m_max[g] == -INFINITY) ? 0.0f : exp2f(m_max[g] - new_m);
                m_max[g] = new_m;
                l_sum[g] *= alpha;
                acc[g][0] *= alpha;
                acc[g][1] *= alpha;
                acc[g][2] *= alpha;
                acc[g][3] *= alpha;
            }
            const float mx = m_max[g];
#pragma unroll
            for (int u = 0; u < kUnroll; ++u) {
                const float w_j = exp2f(sc[u] - mx);
                l_sum[g] += w_j;
                acc[g][0] = fmaf(w_j, vv[u][0], acc[g][0]);
                acc[g][1] = fmaf(w_j, vv[u][1], acc[g][1]);
                acc[g][2] = fmaf(w_j, vv[u][2], acc[g][2]);
                acc[g][3] = fmaf(w_j, vv[u][3], acc[g][3]);
            }
        }
    }

    for (; dist < ring_end; dist += kPartWarps) {
        const int sl = ring_slot_wrap(slot0, dist, a.capacity);
        uint32_t kcode, vcode;
        float ks, vs;
        load_ring_raw_with_scale<Fmt>(k_base, k_sc_base, a.kv_heads, kvh, sl, lane, grp, kcode, ks);
        load_ring_raw_with_scale<Fmt>(v_base, v_sc_base, a.kv_heads, kvh, sl, lane, grp, vcode, vs);
        float kv[4], vv[4];
        unpack_lane4_raw<Fmt>(kcode, ks, kv);
        unpack_lane4_raw<Fmt>(vcode, vs, vv);
#pragma unroll
        for (int g = 0; g < kGqa; ++g) {
            float dot = fmaf(q4[g][0], kv[0], 0.0f);
            dot = fmaf(q4[g][1], kv[1], dot);
            dot = fmaf(q4[g][2], kv[2], dot);
            dot = fmaf(q4[g][3], kv[3], dot);
            const float score = warp_sum(dot);
            const float new_m = fmaxf(m_max[g], score);
            const float alpha = (m_max[g] == -INFINITY) ? 0.0f : exp2f(m_max[g] - new_m);
            const float w_j = exp2f(score - new_m);
            m_max[g] = new_m;
            l_sum[g] = fmaf(l_sum[g], alpha, w_j);
            acc[g][0] = fmaf(w_j, vv[0], acc[g][0] * alpha);
            acc[g][1] = fmaf(w_j, vv[1], acc[g][1] * alpha);
            acc[g][2] = fmaf(w_j, vv[2], acc[g][2] * alpha);
            acc[g][3] = fmaf(w_j, vv[3], acc[g][3] * alpha);
        }
    }

    /* Phase 3: F16 sink sidecar tail [ring_end, end) (only pos - dist < sink_tokens) */
    for (; dist < end; dist += kPartWarps) {
        const long long key_pos = pos - (long long)dist;
        float kv[4], vv[4];
        load_lane4<Fmt>(a.keys, a.sink_keys, a.capacity, a.kv_heads, kvh, a.sink_tokens, key_pos,
                        lane, kv);
        load_lane4<Fmt>(a.values, a.sink_values, a.capacity, a.kv_heads, kvh, a.sink_tokens, key_pos,
                        lane, vv);
        const float tab = (dist < a.relative_extent && lane < a.relative_dims)
                              ? __ldg(a.table + (size_t)lane * a.relative_extent + dist)
                              : 0.0f;
#pragma unroll
        for (int g = 0; g < kGqa; ++g) {
            float dot = fmaf(q4[g][0], kv[0], 0.0f);
            dot = fmaf(q4[g][1], kv[1], dot);
            dot = fmaf(q4[g][2], kv[2], dot);
            dot = fmaf(q4[g][3], kv[3], dot);
            float score = warp_sum(dot);
            if (dist < a.relative_extent) {
                score += warp_sum(rel[g] * tab);
            }
            const float new_m = fmaxf(m_max[g], score);
            const float alpha = (m_max[g] == -INFINITY) ? 0.0f : exp2f(m_max[g] - new_m);
            const float w_j = exp2f(score - new_m);
            m_max[g] = new_m;
            l_sum[g] = fmaf(l_sum[g], alpha, w_j);
            acc[g][0] = fmaf(w_j, vv[0], acc[g][0] * alpha);
            acc[g][1] = fmaf(w_j, vv[1], acc[g][1] * alpha);
            acc[g][2] = fmaf(w_j, vv[2], acc[g][2] * alpha);
            acc[g][3] = fmaf(w_j, vv[3], acc[g][3] * alpha);
        }
    }

    /* Merge all kPartWarps warps in natural-log domain so combine needs no changes. */
#pragma unroll
    for (int g = 0; g < kGqa; ++g) {
        if (lane == 0) {
            s_m[g][warp] = (m_max[g] == -INFINITY) ? -INFINITY : (m_max[g] * kLn2);
            s_l[g][warp] = l_sum[g];
        }
        const int c0 = 4 * lane;
        s_acc[warp][c0 + 0] = acc[g][0];
        s_acc[warp][c0 + 1] = acc[g][1];
        s_acc[warp][c0 + 2] = acc[g][2];
        s_acc[warp][c0 + 3] = acc[g][3];
        __syncthreads();

        if (tid < kHeadDim) {
            float M = -INFINITY;
#pragma unroll
            for (int w = 0; w < kPartWarps; ++w) M = fmaxf(M, s_m[g][w]);
            float L = 0.0f;
            float A = 0.0f;
#pragma unroll
            for (int w = 0; w < kPartWarps; ++w) {
                if (s_l[g][w] > 0.0f && s_m[g][w] != -INFINITY) {
                    const float wt = expf(s_m[g][w] - M);
                    L += s_l[g][w] * wt;
                    A += s_acc[w][tid] * wt;
                }
            }
            float *dst = a.split_scratch + ((size_t)(h0 + g) * a.splits + sp) * (2 + kHeadDim);
            if (tid == 0) {
                dst[0] = M;
                dst[1] = L;
            }
            dst[2 + tid] = A;
        }
        __syncthreads();
    }
}

/* Step 3: Split combine + learned zero-value attention sink + FUSED inverse D_l * H_128 +
 * per-channel sigmoid output gate (zero extra kernel launches!). */
__global__ void __launch_bounds__(kThreads) rel_h128_split_combine_k(Args a) {
    __shared__ float s_m[kMaxSplits];
    __shared__ float s_l[kMaxSplits];
    __shared__ float s_fwht[kHeadDim];

    const int h = blockIdx.x;
    const int d = threadIdx.x;
    const long long pos = (long long)(*a.pos_dev);
    const size_t out_at = (size_t)h * kHeadDim + d;
    if (pos < 0 || pos >= (long long)kMaxCells) {
        a.out[out_at] = __int_as_float(0x7fc00000);
        if (d == 0) atomicOr(a.status, kStatusInvalid);
        return;
    }

    const float *src = a.split_scratch + (size_t)h * a.splits * (2 + kHeadDim);
    if (d < a.splits) {
        s_m[d] = src[(size_t)d * (2 + kHeadDim) + 0];
        s_l[d] = src[(size_t)d * (2 + kHeadDim) + 1];
    }
    __syncthreads();

    const float sink = a.sinks[h];
    float M = sink;
    for (int s = 0; s < a.splits; ++s) M = fmaxf(M, s_m[s]);

    float L = expf(sink - M);
    float A = 0.0f;
    for (int s = 0; s < a.splits; ++s) {
        if (s_l[s] > 0.0f && s_m[s] != -INFINITY) {
            const float wt = expf(s_m[s] - M);
            L = fmaf(s_l[s], wt, L);
            A = fmaf(src[(size_t)s * (2 + kHeadDim) + 2 + d], wt, A);
        }
    }

    float val = A / L;
    if (a.sign_seed != INFERENCE_CUDA_REL_H128_SKIP_SEED) {
        val = fwht_128(val, s_fwht) * rademacher_sign(a.sign_seed, d);
    }
    const float gate_logit = a.gates[out_at];
    const float result = val * (1.0f / (1.0f + expf(-gate_logit)));
    if (!isfinite(result) || !isfinite(gate_logit) || (d == 0 && !isfinite(sink))) {
        atomicOr(a.status, kStatusInvalid);
    }
    a.out[out_at] = result;
}

/* Causal prefill tile kernel: 1 block per (kv_head, row), 128 threads (4 warps). */
template <int Fmt, int kGqa>
__global__ void __launch_bounds__(kThreads) rel_h128_tile_k(Args a) {
    __shared__ float s_fwht[kHeadDim];
    __shared__ float s_q[kGqa][kHeadDim];
    __shared__ float s_m[kGqa][kWarps];
    __shared__ float s_l[kGqa][kWarps];
    __shared__ float s_acc[kWarps][kHeadDim];

    const int kvh = blockIdx.x;
    const int r = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int h0 = kvh * kGqa;
    const long long pos = (long long)a.first_pos + r;
    const int count = (int)min(pos + 1LL, (long long)a.capacity);

    const float sgn = rademacher_sign(a.sign_seed, tid);
#pragma unroll
    for (int g = 0; g < kGqa; ++g) {
        const size_t q_at = ((size_t)r * a.query_heads + (h0 + g)) * kHeadDim + tid;
        float qv = a.q[q_at];
        if (a.sign_seed != INFERENCE_CUDA_REL_H128_SKIP_SEED) {
            qv = fwht_128(qv * sgn, s_fwht);
        }
        s_q[g][tid] = qv;
    }
    __syncthreads();

    float q4[kGqa][4];
    float acc[kGqa][4];
    float rel[kGqa];
    float m_max[kGqa];
    float l_sum[kGqa];

#pragma unroll
    for (int g = 0; g < kGqa; ++g) {
        const int c0 = 4 * lane;
        q4[g][0] = s_q[g][c0 + 0] * kScale;
        q4[g][1] = s_q[g][c0 + 1] * kScale;
        q4[g][2] = s_q[g][c0 + 2] * kScale;
        q4[g][3] = s_q[g][c0 + 3] * kScale;
        rel[g] = (lane < a.relative_dims)
                     ? a.relative[((size_t)r * a.query_heads + (h0 + g)) * a.relative_dims + lane]
                     : 0.0f;
        m_max[g] = -INFINITY;
        l_sum[g] = 0.0f;
        acc[g][0] = 0.0f;
        acc[g][1] = 0.0f;
        acc[g][2] = 0.0f;
        acc[g][3] = 0.0f;
    }

    for (int dist = warp; dist < count; dist += kWarps) {
        const long long key_pos = pos - (long long)dist;
        float kv[4], vv[4];
        load_lane4<Fmt>(a.keys, a.sink_keys, a.capacity, a.kv_heads, kvh, a.sink_tokens, key_pos,
                        lane, kv);
        load_lane4<Fmt>(a.values, a.sink_values, a.capacity, a.kv_heads, kvh, a.sink_tokens, key_pos,
                        lane, vv);
        const float tab = (dist < a.relative_extent && lane < a.relative_dims)
                              ? a.table[(size_t)lane * a.relative_extent + dist]
                              : 0.0f;

#pragma unroll
        for (int g = 0; g < kGqa; ++g) {
            float dot = fmaf(q4[g][0], kv[0], 0.0f);
            dot = fmaf(q4[g][1], kv[1], dot);
            dot = fmaf(q4[g][2], kv[2], dot);
            dot = fmaf(q4[g][3], kv[3], dot);
            float score = warp_sum(dot);
            if (dist < a.relative_extent) {
                score += warp_sum(rel[g] * tab);
            }
            const float new_m = fmaxf(m_max[g], score);
            const float alpha = (m_max[g] == -INFINITY) ? 0.0f : expf(m_max[g] - new_m);
            const float w_j = expf(score - new_m);
            m_max[g] = new_m;
            l_sum[g] = fmaf(l_sum[g], alpha, w_j);
            acc[g][0] = fmaf(w_j, vv[0], acc[g][0] * alpha);
            acc[g][1] = fmaf(w_j, vv[1], acc[g][1] * alpha);
            acc[g][2] = fmaf(w_j, vv[2], acc[g][2] * alpha);
            acc[g][3] = fmaf(w_j, vv[3], acc[g][3] * alpha);
        }
    }

    /* Merge 4 warps, fold learned sink, fused inverse D_l * H_128 + sigmoid(gates). */
#pragma unroll
    for (int g = 0; g < kGqa; ++g) {
        if (lane == 0) {
            s_m[g][warp] = m_max[g];
            s_l[g][warp] = l_sum[g];
        }
        const int c0 = 4 * lane;
        s_acc[warp][c0 + 0] = acc[g][0];
        s_acc[warp][c0 + 1] = acc[g][1];
        s_acc[warp][c0 + 2] = acc[g][2];
        s_acc[warp][c0 + 3] = acc[g][3];
        __syncthreads();

        const int h = h0 + g;
        const float sink = a.sinks[(size_t)r * a.query_heads + h];
        float M = sink;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) M = fmaxf(M, s_m[g][w]);
        float L = expf(sink - M);
        float A = 0.0f;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            if (s_l[g][w] > 0.0f && s_m[g][w] != -INFINITY) {
                const float wt = expf(s_m[g][w] - M);
                L = fmaf(s_l[g][w], wt, L);
                A = fmaf(s_acc[w][tid], wt, A);
            }
        }
        float val = A / L;
        if (a.sign_seed != INFERENCE_CUDA_REL_H128_SKIP_SEED) {
            val = fwht_128(val, s_fwht) * sgn;
        }
        const size_t out_at = ((size_t)r * a.query_heads + h) * kHeadDim + tid;
        const float gate_logit = a.gates[out_at];
        const float result = val * (1.0f / (1.0f + expf(-gate_logit)));
        if (!isfinite(result) || !isfinite(gate_logit) || (tid == 0 && !isfinite(sink))) {
            atomicOr(a.status, kStatusInvalid);
        }
        a.out[out_at] = result;
        __syncthreads();
    }
}

bool aligned(const void *p, size_t n) { return ((uintptr_t)p & (n - 1)) == 0; }

bool valid_common(const Args *a) {
    if (a == nullptr || a->out == nullptr || a->keys == nullptr || a->values == nullptr ||
        a->status == nullptr || a->q == nullptr || a->k == nullptr || a->v == nullptr ||
        a->relative == nullptr || a->table == nullptr || a->sinks == nullptr ||
        a->gates == nullptr) {
        return false;
    }
    if (!aligned(a->out, 4) || !aligned(a->keys, 4) || !aligned(a->values, 4) ||
        !aligned(a->status, 4) || !aligned(a->q, 4) || !aligned(a->k, 4) || !aligned(a->v, 4) ||
        !aligned(a->relative, 4) || !aligned(a->table, 4) || !aligned(a->sinks, 4) ||
        !aligned(a->gates, 4)) {
        return false;
    }
    if (a->sink_tokens < 0 || a->sink_tokens > 64) return false;
    if (a->sink_tokens > 0) {
        if (a->sink_keys == nullptr || a->sink_values == nullptr || !aligned(a->sink_keys, 8) ||
            !aligned(a->sink_values, 8)) {
            return false;
        }
    }
    if (a->kv_format != INFERENCE_CUDA_REL_H128_FMT_INT8 &&
        a->kv_format != INFERENCE_CUDA_REL_H128_FMT_INT4_SYM) {
        return false;
    }
    if (a->kv_heads < 1 || a->kv_heads > kMaxKvHeads || a->query_heads < a->kv_heads ||
        a->query_heads > kMaxHeads || (a->query_heads % a->kv_heads) != 0) {
        return false;
    }
    const int g = a->query_heads / a->kv_heads;
    if (g < 1 || g > kMaxGqa) return false;
    if (a->relative_dims < 1 || a->relative_dims > kMaxRelDims || a->relative_extent < 1) {
        return false;
    }
    if (a->capacity < 1 || a->capacity > kMaxCells) return false;
    return true;
}

template <int Fmt>
void launch_split_part_by_gqa(int g, dim3 grid, cudaStream_t s, const Args &a) {
    switch (g) {
        case 1: rel_h128_split_part_k<Fmt, 1><<<grid, kPartThreads, 0, s>>>(a); break;
        case 2: rel_h128_split_part_k<Fmt, 2><<<grid, kPartThreads, 0, s>>>(a); break;
        case 3: rel_h128_split_part_k<Fmt, 3><<<grid, kPartThreads, 0, s>>>(a); break;
        case 4: rel_h128_split_part_k<Fmt, 4><<<grid, kPartThreads, 0, s>>>(a); break;
        case 5: rel_h128_split_part_k<Fmt, 5><<<grid, kPartThreads, 0, s>>>(a); break;
        case 6: rel_h128_split_part_k<Fmt, 6><<<grid, kPartThreads, 0, s>>>(a); break;
        case 7: rel_h128_split_part_k<Fmt, 7><<<grid, kPartThreads, 0, s>>>(a); break;
        default: rel_h128_split_part_k<Fmt, 8><<<grid, kPartThreads, 0, s>>>(a); break;
    }
}

template <int Fmt>
void launch_tile_by_gqa(int g, dim3 grid, cudaStream_t s, const Args &a) {
    switch (g) {
        case 1: rel_h128_tile_k<Fmt, 1><<<grid, kThreads, 0, s>>>(a); break;
        case 2: rel_h128_tile_k<Fmt, 2><<<grid, kThreads, 0, s>>>(a); break;
        case 3: rel_h128_tile_k<Fmt, 3><<<grid, kThreads, 0, s>>>(a); break;
        case 4: rel_h128_tile_k<Fmt, 4><<<grid, kThreads, 0, s>>>(a); break;
        case 5: rel_h128_tile_k<Fmt, 5><<<grid, kThreads, 0, s>>>(a); break;
        case 6: rel_h128_tile_k<Fmt, 6><<<grid, kThreads, 0, s>>>(a); break;
        case 7: rel_h128_tile_k<Fmt, 7><<<grid, kThreads, 0, s>>>(a); break;
        default: rel_h128_tile_k<Fmt, 8><<<grid, kThreads, 0, s>>>(a); break;
    }
}

}  // namespace

extern "C" int inference_cuda_relative_h128_decode_launch(const Args *a, void *stream,
                                                          int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (!valid_common(a) || a->pos_dev == nullptr || !aligned(a->pos_dev, 4) ||
            a->split_scratch == nullptr || !aligned(a->split_scratch, 4) || a->rows != 1 ||
            a->splits < 1 || a->splits > kMaxSplits) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        cudaStream_t s = static_cast<cudaStream_t>(stream);
        const dim3 agrid((unsigned)a->kv_heads, 1u);
        const dim3 pgrid((unsigned)a->kv_heads, (unsigned)a->splits);
        const int g = a->query_heads / a->kv_heads;
        Failure f;
        if (a->kv_format == INFERENCE_CUDA_REL_H128_FMT_INT4_SYM) {
            rel_h128_append_k<INFERENCE_CUDA_REL_H128_FMT_INT4_SYM><<<agrid, kThreads, 0, s>>>(*a);
            f.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
            if (f.ok()) {
                launch_split_part_by_gqa<INFERENCE_CUDA_REL_H128_FMT_INT4_SYM>(g, pgrid, s, *a);
                f.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
            }
        } else {
            rel_h128_append_k<INFERENCE_CUDA_REL_H128_FMT_INT8><<<agrid, kThreads, 0, s>>>(*a);
            f.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
            if (f.ok()) {
                launch_split_part_by_gqa<INFERENCE_CUDA_REL_H128_FMT_INT8>(g, pgrid, s, *a);
                f.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
            }
        }
        if (f.ok()) {
            rel_h128_split_combine_k<<<(unsigned)a->query_heads, kThreads, 0, s>>>(*a);
            f.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
        }
        report_stage(out_stage, f.stage);
        return (int)f.err;
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

extern "C" int inference_cuda_relative_h128_tile_launch(const Args *a, void *stream,
                                                        int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (!valid_common(a) || a->pos_dev != nullptr || a->rows < 1 || a->rows > kMaxRows ||
            a->first_pos < 0 || (long long)a->first_pos + a->rows > (long long)kMaxCells) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        cudaStream_t s = static_cast<cudaStream_t>(stream);
        const dim3 grid((unsigned)a->kv_heads, (unsigned)a->rows);
        const int g = a->query_heads / a->kv_heads;
        Failure f;
        if (a->kv_format == INFERENCE_CUDA_REL_H128_FMT_INT4_SYM) {
            rel_h128_append_k<INFERENCE_CUDA_REL_H128_FMT_INT4_SYM><<<grid, kThreads, 0, s>>>(*a);
            f.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
            if (f.ok()) {
                launch_tile_by_gqa<INFERENCE_CUDA_REL_H128_FMT_INT4_SYM>(g, grid, s, *a);
                f.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
            }
        } else {
            rel_h128_append_k<INFERENCE_CUDA_REL_H128_FMT_INT8><<<grid, kThreads, 0, s>>>(*a);
            f.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
            if (f.ok()) {
                launch_tile_by_gqa<INFERENCE_CUDA_REL_H128_FMT_INT8>(g, grid, s, *a);
                f.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
            }
        }
        report_stage(out_stage, f.stage);
        return (int)f.err;
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}
