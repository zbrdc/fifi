/* Native CUDA code-domain attention kernel for KVQ DerivedPages (K2V1 and general 0..=8-bit
 * non-increasing component allocations). Compiled in regular CUDA_SOURCES (NO `-use_fast_math`).
 *
 * Optimized v2 (mirrors the measured 5.39x M4 Max Metal win):
 * - Parallel aux validation + warp-scan bit offsets (zero tid==0 256-iter serial loop).
 * - Shared q_s[D] cache + parallel warp-reduced q_bias (zero tid==0 512-iter loop).
 * - 8-warp char4-vectorized Phase 0 (k_inv8) and Phase 2 (v_inv8) matvecs reusing u_warp
 *   (4-byte aligned k_inv8/v_inv8, D multiple of 32).
 * - Supports n_splits in 1..=256.
 */
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <type_traits>

#include "abi.h"
#include "device.h"
#include "l2_policy.cuh"
#include "resident/derived_k2v1_attn.h"
#include "resident/env_switch.cuh"

namespace {

// Opt-in L2::evict_first streaming load hint for derived KV codes and oversized FP16 exact tails
// (default-off during qualification; set FIFI_DERIVED_L2_EVICT_FIRST=1 to enable, =0 to roll back).
inline bool derived_l2_evict_first_enabled() {
    static const bool enabled = fifi_cuda_env::parse_default_off_named(
        "FIFI_DERIVED_L2_EVICT_FIRST", std::getenv("FIFI_DERIVED_L2_EVICT_FIRST"));
    return enabled;
}

template <bool EvictFirst>
__device__ __forceinline__ uint32_t ld_u32_stream(const uint32_t *ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if constexpr (EvictFirst) {
        return fifi_l2::ld_u32_nc_evict_first(ptr);
    }
#endif
    return *ptr;
}

template <bool EvictFirst>
__device__ __forceinline__ __half ld_half_stream(const __half *ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if constexpr (EvictFirst) {
        return __ushort_as_half(
            fifi_l2::ld_u16_nc_evict_first(reinterpret_cast<const uint16_t *>(ptr)));
    }
#endif
    return *ptr;
}

template <bool EvictFirst>
__device__ __forceinline__ uint4 ld_u4_stream(const uint4 *ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if constexpr (EvictFirst) {
        return fifi_l2::ld_u4_nc_evict_first(ptr);
    }
#endif
    return *ptr;
}

// Exact IEEE-754 FP16 NaN/Inf check for a packed half2 word (exponent bits all 1).
__device__ __forceinline__ bool half2_pair_nonfinite(uint32_t w) {
    return ((w & 0x7c00u) == 0x7c00u) || ((w & 0x7c000000u) == 0x7c000000u);
}

constexpr int kWarp = 32;
constexpr int kWarps = 8;
constexpr int kThreads = kWarp * kWarps;  // 256
constexpr int kMaxDim = 256;
constexpr int kMaxSteps = kMaxDim / kWarp;  // 8
constexpr int kMaxSplits = 256;
constexpr int kStatusInvalidStepState = 4;

struct Args {
    const float *q;
    const uint32_t *k_packed;
    const int8_t *k_inv8;
    const float *k_aux;
    const uint32_t *v_packed;
    const int8_t *v_inv8;
    const float *v_aux;
    float *out_m;
    float *out_l;
    float *out_v;
    int *status;
    int head_dim, rows, k_row_words, v_row_words, n_splits;
    float scale;
};

__device__ inline uint32_t read_code(const uint32_t *row, int bit_off, int bits) {
    const int w = bit_off >> 5;
    const int s = bit_off & 31;
    uint32_t u = row[w] >> s;
    if (s + bits > 32) u |= row[w + 1] << (32 - s);
    return u & ((1u << bits) - 1u);
}

__device__ inline uint32_t pack_code_meta(unsigned int bit_off, unsigned int bits) {
    if (bits == 0u) return 0u;
    const unsigned int w = bit_off >> 5u;
    const unsigned int sh = bit_off & 31u;
    const unsigned int mask = (1u << bits) - 1u;
    const unsigned int cross = (sh + bits > 32u) ? (1u << 24u) : 0u;
    return w | (sh << 8u) | (mask << 16u) | cross;
}

__device__ inline uint32_t read_code_meta(const uint32_t *row, uint32_t meta) {
    const unsigned int w = meta & 0xffu;
    const unsigned int sh = (meta >> 8u) & 0x1fu;
    uint32_t u = row[w] >> sh;
    if (meta & (1u << 24u)) u |= row[w + 1u] << (32u - sh);
    return u & ((meta >> 16u) & 0xffu);
}

// Extract a variable-width (0..=8 bit) code from a warp-preloaded row (<= 32 u32 words)
// using hardware funnel shift with zero per-step global loads or cross-word branches.
__device__ inline uint32_t extract_warp_code(uint32_t row_word, uint32_t meta) {
    const int w = (int)(meta & 0xffu);
    const unsigned int sh = (meta >> 8u) & 0x1fu;
    const uint32_t lo_w = __shfl_sync(0xffffffffu, row_word, w);
    const uint32_t hi_w = __shfl_sync(0xffffffffu, row_word, w < 31 ? w + 1 : 31);
    return __funnelshift_r(lo_w, hi_w, sh) & ((meta >> 16u) & 0xffu);
}

__device__ inline unsigned int warp_inclusive_sum(unsigned int v, int lane) {
#pragma unroll
    for (int off = 1; off < kWarp; off <<= 1) {
        const unsigned int n = __shfl_up_sync(0xffffffffu, v, off);
        if (lane >= off) v += n;
    }
    return v;
}

__device__ inline float warp_sum(float v) {
#pragma unroll
    for (int off = kWarp / 2; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__global__ void derived_k2v1_attn_k(Args a) {
    const int split = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int D = a.head_dim;
    const int D4 = D >> 2;
    const int steps = D >> 5;

    // Static shared footprint at kMaxDim=256, kWarps=8: 15,132 B (~14.8 KiB, < 48 KiB default).
    __shared__ float q_s[kMaxDim];
    __shared__ float w_k[kMaxDim];
    __shared__ float off_k[kMaxDim];
    __shared__ float off_v[kMaxDim];
    __shared__ uint16_t bit_off_k[kMaxDim];
    __shared__ uint16_t bit_off_v[kMaxDim];
    __shared__ uint8_t bits_k[kMaxDim];
    __shared__ uint8_t bits_v[kMaxDim];
    __shared__ unsigned int k_warp_sum[kWarps];
    __shared__ unsigned int v_warp_sum[kWarps];
    __shared__ unsigned int k_warp_base[kWarps];
    __shared__ unsigned int v_warp_base[kWarps];
    __shared__ float q_bias_warp[kWarps];
    __shared__ float q_bias_s;
    __shared__ unsigned int k_active_s, v_active_s, k_all_b2_s, v_all_b1_s;
    __shared__ float wm[kWarps], wl[kWarps], wpg[kWarps];
    __shared__ float u_warp[kWarps][kMaxDim];
    __shared__ float shifted_v[kMaxDim];
    __shared__ float m_blk_s, l_blk_s;

    int bad = 0;
    unsigned int bk_my = 0u;
    unsigned int bv_my = 0u;
    if (tid < D) {
        q_s[tid] = a.q[tid];
        const float bkf = a.k_aux[2 * D + tid];
        const float bvf = a.v_aux[2 * D + tid];
        if (!isfinite(bkf) || bkf < 0.f || bkf > 8.f || floorf(bkf) != bkf ||
            !isfinite(bvf) || bvf < 0.f || bvf > 8.f || floorf(bvf) != bvf) {
            bad = 1;
        } else {
            bk_my = (unsigned int)bkf;
            bv_my = (unsigned int)bvf;
            bits_k[tid] = (uint8_t)bk_my;
            bits_v[tid] = (uint8_t)bv_my;
            off_k[tid] = bk_my == 0u ? 0.f : (0.5f - (float)(1u << (bk_my - 1u)));
            off_v[tid] = bv_my == 0u ? 0.f : (0.5f - (float)(1u << (bv_my - 1u)));
        }
    }
    const unsigned int bk_inc = warp_inclusive_sum(bk_my, lane);
    const unsigned int bv_inc = warp_inclusive_sum(bv_my, lane);
    const unsigned int bk_ex = bk_inc - bk_my;
    const unsigned int bv_ex = bv_inc - bv_my;
    if (lane == kWarp - 1) {
        k_warp_sum[warp] = bk_inc;
        v_warp_sum[warp] = bv_inc;
    }
    if (__syncthreads_or(bad)) {
        if (tid == 0) atomicOr(a.status, kStatusInvalidStepState);
        return;
    }

    if (tid == 0) {
        unsigned int ck = 0u, cv = 0u;
        for (int w = 0; w < kWarps; ++w) {
            k_warp_base[w] = ck;
            v_warp_base[w] = cv;
            if (w < steps) {
                ck += k_warp_sum[w];
                cv += v_warp_sum[w];
            }
        }
        if ((ck + 31u) / 32u > (unsigned int)a.k_row_words ||
            (cv + 31u) / 32u + 1u > (unsigned int)a.v_row_words) {
            bad = 1;
        }
        k_active_s = 0u;
        v_active_s = 0u;
        k_all_b2_s = 1u;
        v_all_b1_s = 1u;
    }
    if (__syncthreads_or(bad)) {
        if (tid == 0) atomicOr(a.status, kStatusInvalidStepState);
        return;
    }

    if (tid < D) {
        bit_off_k[tid] = (uint16_t)(k_warp_base[warp] + bk_ex);
        bit_off_v[tid] = (uint16_t)(v_warp_base[warp] + bv_ex);
        if (tid > 0) {
            if (bk_my > 0u && bits_k[tid - 1] == 0u) bad = 1;
            if (bv_my > 0u && bits_v[tid - 1] == 0u) bad = 1;
        }
        if (bk_my > 0u) {
            atomicMax(&k_active_s, (unsigned int)(tid + 1));
            if (bk_my != 2u) atomicExch(&k_all_b2_s, 0u);
        }
        if (bv_my > 0u) {
            atomicMax(&v_active_s, (unsigned int)(tid + 1));
            if (bv_my != 1u) atomicExch(&v_all_b1_s, 0u);
        }
    }
    if (__syncthreads_or(bad)) {
        if (tid == 0) atomicOr(a.status, kStatusInvalidStepState);
        return;
    }

    const int k_active = (int)k_active_s;
    const int v_active = (int)v_active_s;
    const int k_all_b2 = (int)k_all_b2_s;
    const int v_all_b1 = (int)v_all_b1_s;

    // Phase 0: 8-warp char4-coalesced k_inv8^T * q matvec reusing u_warp.
    const int i_lo = (warp * D) / kWarps;
    const int i_hi = ((warp + 1) * D) / kWarps;
    const char4 *k_inv4 = reinterpret_cast<const char4 *>(a.k_inv8);
    for (int c4 = lane; c4 < D4; c4 += kWarp) {
        const int c0 = c4 << 2;
        if (c0 < k_active) {
            float ax = 0.f, ay = 0.f, az = 0.f, aw = 0.f;
#pragma unroll 4
            for (int i = i_lo; i < i_hi; ++i) {
                const float qi = q_s[i];
                const char4 v = k_inv4[(size_t)i * D4 + c4];
                ax = __fmaf_rn((float)v.x, qi, ax);
                ay = __fmaf_rn((float)v.y, qi, ay);
                az = __fmaf_rn((float)v.z, qi, az);
                aw = __fmaf_rn((float)v.w, qi, aw);
            }
            u_warp[warp][c0 + 0] = ax;
            u_warp[warp][c0 + 1] = ay;
            u_warp[warp][c0 + 2] = az;
            u_warp[warp][c0 + 3] = aw;
        } else {
            u_warp[warp][c0 + 0] = 0.f;
            u_warp[warp][c0 + 1] = 0.f;
            u_warp[warp][c0 + 2] = 0.f;
            u_warp[warp][c0 + 3] = 0.f;
        }
    }
    __syncthreads();

    float qb_lane = 0.f;
    if (tid < D) {
        qb_lane = q_s[tid] * a.k_aux[D + tid];
        if (tid < k_active) {
            float sum = 0.f;
#pragma unroll
            for (int w = 0; w < kWarps; ++w) sum += u_warp[w][tid];
            const float wc = sum * a.k_aux[tid];
            if (!isfinite(wc)) bad = 1;
            w_k[tid] = wc;
            qb_lane = __fmaf_rn(off_k[tid], wc, qb_lane);
        } else {
            w_k[tid] = 0.f;
        }
    }
    const float qb_w = warp_sum(qb_lane);
    if (lane == 0) q_bias_warp[warp] = qb_w;
    if (__syncthreads_or(bad)) {
        if (tid == 0) atomicOr(a.status, kStatusInvalidStepState);
        return;
    }
    if (tid == 0) {
        float qb = 0.f;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) qb += q_bias_warp[w];
        if (!isfinite(qb)) bad = 1;
        q_bias_s = qb;
    }
    if (__syncthreads_or(bad)) {
        if (tid == 0) atomicOr(a.status, kStatusInvalidStepState);
        return;
    }

    const int rows_per_split = (int)(((long long)a.rows + a.n_splits - 1) / a.n_splits);
    const long long row_lo_ll = (long long)split * rows_per_split;
    const int row_lo = (int)min(row_lo_ll, (long long)a.rows);
    const int row_hi = (int)min(row_lo_ll + rows_per_split, (long long)a.rows);
    const float q_bias = q_bias_s;
    const int v_gain_word = a.v_row_words - 1;

    float m_cur = -INFINITY;
    float l_cur = 0.f;
    float pg_sum = 0.f;
    float u_acc[kMaxSteps];
#pragma unroll
    for (int s = 0; s < kMaxSteps; ++s) u_acc[s] = 0.f;

    // Phase 1: warps stripe over rows; lanes own D/32 components purely in registers.
    for (int r = row_lo + warp; r < row_hi; r += kWarps) {
        const uint32_t *kr = a.k_packed + (size_t)r * a.k_row_words;
        float dot_lane = 0.f;
        if (k_all_b2 && k_active == D) {
            for (int s = 0; s < steps; ++s) {
                const int c = s * kWarp + lane;
                const uint32_t u = (kr[c >> 4] >> ((c & 15) * 2)) & 3u;
                dot_lane = __fmaf_rn((float)u, w_k[c], dot_lane);
            }
        } else {
            for (int s = 0; s < steps; ++s) {
                const int c = s * kWarp + lane;
                if (c < k_active) {
                    const uint32_t u = read_code(kr, bit_off_k[c], bits_k[c]);
                    dot_lane = __fmaf_rn((float)u, w_k[c], dot_lane);
                }
            }
        }
        const float logit = (q_bias + warp_sum(dot_lane)) * a.scale;
        if (!isfinite(logit)) {
            bad = 1;
            break;
        }

        const uint32_t *vr = a.v_packed + (size_t)r * a.v_row_words;
        const float gain = __half2float(__ushort_as_half((unsigned short)(vr[v_gain_word] & 0xffffu)));
        if (!isfinite(gain)) {
            bad = 1;
            break;
        }

        float p;
        if (logit > m_cur) {
            const float alpha = (m_cur == -INFINITY) ? 0.f : expf(m_cur - logit);
            l_cur *= alpha;
            pg_sum *= alpha;
#pragma unroll
            for (int s = 0; s < kMaxSteps; ++s) u_acc[s] *= alpha;
            m_cur = logit;
            p = 1.f;
        } else {
            p = expf(logit - m_cur);
        }
        l_cur += p;
        const float pg = p * gain;
        pg_sum += pg;

        if (v_all_b1 && v_active == D) {
            for (int s = 0; s < steps; ++s) {
                const int c = s * kWarp + lane;
                if (((vr[c >> 5] >> (c & 31)) & 1u) != 0u) u_acc[s] += pg;
            }
        } else {
            for (int s = 0; s < steps; ++s) {
                const int c = s * kWarp + lane;
                if (c < v_active) {
                    const uint32_t u = read_code(vr, bit_off_v[c], bits_v[c]);
                    u_acc[s] = __fmaf_rn(pg, (float)u, u_acc[s]);
                }
            }
        }
    }
    if (__syncthreads_or(bad)) {
        if (tid == 0) atomicOr(a.status, kStatusInvalidStepState);
        return;
    }

    if (lane == 0) {
        wm[warp] = m_cur;
        wl[warp] = l_cur;
        wpg[warp] = pg_sum;
    }
    for (int s = 0; s < steps; ++s) {
        u_warp[warp][s * kWarp + lane] = u_acc[s];
    }
    __syncthreads();

    // Phase 2: merge 8 warps and run 8-warp char4-coalesced inverse V transform.
    if (tid == 0) {
        float mb = -INFINITY;
        for (int w = 0; w < kWarps; ++w) mb = fmaxf(mb, wm[w]);
        float lb = 0.f;
        for (int w = 0; w < kWarps; ++w) {
            if (wm[w] != -INFINITY) lb += wl[w] * expf(wm[w] - mb);
        }
        m_blk_s = mb;
        l_blk_s = lb;
        a.out_m[split] = mb;
        a.out_l[split] = lb;
    }
    __syncthreads();

    const float mb = m_blk_s;
    const float lb = l_blk_s;
    if (lb <= 0.f || !isfinite(lb)) {
        for (int i = tid; i < D; i += kThreads) a.out_v[(size_t)split * D + i] = 0.f;
        return;
    }

    for (int c = tid; c < D; c += kThreads) {
        if (c < v_active) {
            float ut = 0.f;
            float pgt = 0.f;
            for (int w = 0; w < kWarps; ++w) {
                if (wm[w] != -INFINITY) {
                    const float sc = expf(wm[w] - mb);
                    ut = __fmaf_rn(u_warp[w][c], sc, ut);
                    pgt = __fmaf_rn(wpg[w], sc, pgt);
                }
            }
            shifted_v[c] = (ut + off_v[c] * pgt) * a.v_aux[c];
        } else {
            shifted_v[c] = 0.f;
        }
    }
    __syncthreads();

    const int c_lo = (warp * v_active) / kWarps;
    const int c_hi = ((warp + 1) * v_active) / kWarps;
    const char4 *v_inv4 = reinterpret_cast<const char4 *>(a.v_inv8);
    for (int i4 = lane; i4 < D4; i4 += kWarp) {
        const int i0 = i4 << 2;
        float ax = 0.f, ay = 0.f, az = 0.f, aw = 0.f;
#pragma unroll 4
        for (int c = c_lo; c < c_hi; ++c) {
            const float sc = shifted_v[c];
            const char4 v = v_inv4[(size_t)c * D4 + i4];
            ax = __fmaf_rn(sc, (float)v.x, ax);
            ay = __fmaf_rn(sc, (float)v.y, ay);
            az = __fmaf_rn(sc, (float)v.z, az);
            aw = __fmaf_rn(sc, (float)v.w, aw);
        }
        u_warp[warp][i0 + 0] = ax;
        u_warp[warp][i0 + 1] = ay;
        u_warp[warp][i0 + 2] = az;
        u_warp[warp][i0 + 3] = aw;
    }
    __syncthreads();

    if (tid < D) {
        float acc = lb * a.v_aux[D + tid];
#pragma unroll
        for (int w = 0; w < kWarps; ++w) acc += u_warp[w][tid];
        if (!isfinite(acc)) bad = 1;
        a.out_v[(size_t)split * D + tid] = acc;
    }
    if (__syncthreads_or(bad)) {
        if (tid == 0) atomicOr(a.status, kStatusInvalidStepState);
    }
}

struct GqaArgs {
    const float *q;
    const uint32_t *k_packed;
    const int8_t *k_inv8;
    const float *k_aux;
    const uint32_t *v_packed;
    const int8_t *v_inv8;
    const float *v_aux;
    float *out_m;
    float *out_l;
    float *out_v;
    int *status;
    int head_dim, rows, k_row_words, v_row_words, n_splits, gqa_group, n_pages, table_shared;
    int n_kv_head, m_rows;
    float scale;
};

__device__ inline float warp_max(float v) {
#pragma unroll
    for (int off = kWarp / 2; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

constexpr float kLog2E = 1.4426950408889634f;
constexpr float kLn2 = 0.6931471805599453f;

// Cap register use so kTileG=2 keeps 3 CTAs/SM (<=80 regs) and kTileG=4 keeps
// 2 CTAs/SM (<=128 regs) on SM86/SM89 without local spills.
// When kAccumPages is true (prefill), the CTA loops over all n_pages pages and merges each
// page's partial directly into [m_rows][n_kv_head][gqa_group][n_splits] (O(1) VRAM in n_pages).
template <int kTileG, bool kExactK2V1, bool kAccumPages = false, int kDimMax = kMaxDim,
          bool kEvictFirst = false>
__global__ void __launch_bounds__(kThreads, (kTileG == 2 ? 3 : (kTileG == 4 ? 2 : 1)))
derived_k2v1_attn_gqa_k(GqaArgs a) {
    const int split = blockIdx.x;
    const int H = (a.n_kv_head > 1) ? a.n_kv_head : 1;
    const int g_tiles = (a.gqa_group + kTileG - 1) / kTileG;
    const int q_row = kAccumPages ? (blockIdx.y / g_tiles) : 0;
    const int g_tile = kAccumPages ? (blockIdx.y % g_tiles) : blockIdx.y;
    const int g_base = g_tile * kTileG;
    const int slot_z = blockIdx.z;
    const int kvh = kAccumPages ? slot_z : ((H > 1) ? (slot_z % H) : 0);
    if (kAccumPages) {
        if (q_row >= a.m_rows || kvh >= H) return;
    } else if ((long long)slot_z >= (long long)a.n_pages * (long long)H) {
        return;
    }
    const int g_cnt = min(a.gqa_group - g_base, kTileG);
    const int tid = threadIdx.x;
    constexpr int kStepsMax = kDimMax / kWarp;
    if (a.head_dim > kDimMax) {
        if (tid == 0 && a.status != nullptr) atomicOr(a.status, kStatusInvalidStepState);
        return;
    }
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int D = a.head_dim;
    const int D4 = D >> 2;
    const int steps = D >> 5;

    // Keep GqaArgs unmodified in cmem[0] and stage per-page/output pointers plus the page index
    // in __shared__ so kAccumPages keeps zero extra 64-bit base pointers live across Phase 1.
    struct PagePtrs {
        const uint32_t *kp, *vp;
        const int8_t *ki, *vi;
        const float *ka, *va, *q;
        float *om, *ol, *ov;
        int pg;
    };

    // Static shared memory: 15,152 B (kTileG=2) / 17,224 B (kTileG=4) / 21,368 B (kTileG=8).
    // w_k is reused as shifted_v after the double-barrier __syncthreads_or(bad) ending Phase 1.
    __shared__ float w_k[kTileG][kDimMax];
    __shared__ float u_warp[kWarps][kDimMax];
    __shared__ float off_k[kDimMax];
    __shared__ float off_v[kDimMax];
    __shared__ uint32_t meta_k[kDimMax];
    __shared__ uint32_t meta_v[kDimMax];
    __shared__ uint8_t bits_k[kDimMax];
    __shared__ uint8_t bits_v[kDimMax];
    __shared__ unsigned int k_warp_sum[kWarps];
    __shared__ unsigned int v_warp_sum[kWarps];
    __shared__ unsigned int k_warp_base[kWarps];
    __shared__ unsigned int v_warp_base[kWarps];
    __shared__ float q_bias_warp[kWarps];
    __shared__ float q_bias_s[kTileG];
    __shared__ unsigned int k_active_s, v_active_s, k_all_b2_s, v_all_b1_s;
    __shared__ unsigned int k_all_b4_s, v_all_b4_s;
    __shared__ float wm[kWarps], wl[kWarps], wpg[kWarps];
    __shared__ float m_blk_s[kTileG], l_blk_s[kTileG];
    __shared__ float acc_alpha_s[kTileG], acc_beta_s[kTileG];
    __shared__ PagePtrs pp;

    if constexpr (kAccumPages) {
        if (tid == 0) pp.pg = 0;
        __syncthreads();
    }
    for (;;) {
        if (tid == 0) {
            const int pg_cur = kAccumPages ? pp.pg : 0;
            const int H_l = (a.n_kv_head > 1) ? a.n_kv_head : 1;
            const int gt_l = (a.gqa_group + kTileG - 1) / kTileG;
            const int qr_l = kAccumPages ? (blockIdx.y / gt_l) : 0;
            const int sz_l = blockIdx.z;
            const int kvh_l = kAccumPages ? sz_l : ((H_l > 1) ? (sz_l % H_l) : 0);
            const size_t slot_idx = kAccumPages ? ((size_t)pg_cur * (size_t)H_l + (size_t)kvh_l) : (size_t)sz_l;
            const size_t ml_off = kAccumPages
                                      ? (((size_t)qr_l * (size_t)H_l + (size_t)kvh_l) * (size_t)a.gqa_group * (size_t)a.n_splits)
                                      : ((size_t)sz_l * (size_t)a.gqa_group * (size_t)a.n_splits);
            pp.q = a.q + ((size_t)qr_l * (size_t)H_l + (size_t)kvh_l) * (size_t)a.gqa_group * (size_t)D;
            pp.om = a.out_m + ml_off;
            pp.ol = a.out_l + ml_off;
            pp.ov = a.out_v + ml_off * (size_t)D;
            pp.kp = a.k_packed + slot_idx * ((size_t)a.rows * (size_t)a.k_row_words);
            pp.vp = a.v_packed + slot_idx * ((size_t)a.rows * (size_t)a.v_row_words);
            const size_t inv_s = (size_t)D * (size_t)D;
            const size_t aux_s = 3u * (size_t)D;
            pp.ki = a.table_shared ? a.k_inv8 : (a.k_inv8 + slot_idx * inv_s);
            pp.vi = a.table_shared ? a.v_inv8 : (a.v_inv8 + slot_idx * inv_s);
            pp.ka = a.table_shared ? a.k_aux : (a.k_aux + slot_idx * aux_s);
            pp.va = a.table_shared ? a.v_aux : (a.v_aux + slot_idx * aux_s);
        }
        __syncthreads();

    int bad = 0;
    unsigned int bk_my = 0u, bv_my = 0u;
    if (tid < D) {
        const float bkf = pp.ka[2 * D + tid];
        const float bvf = pp.va[2 * D + tid];
        if (!isfinite(bkf) || bkf < 0.f || bkf > 8.f || floorf(bkf) != bkf ||
            !isfinite(bvf) || bvf < 0.f || bvf > 8.f || floorf(bvf) != bvf) {
            bad = 1;
        } else {
            bk_my = (unsigned int)bkf;
            bv_my = (unsigned int)bvf;
            bits_k[tid] = (uint8_t)bk_my;
            bits_v[tid] = (uint8_t)bv_my;
            off_k[tid] = bk_my == 0u ? 0.f : (0.5f - (float)(1u << (bk_my - 1u)));
            off_v[tid] = bv_my == 0u ? 0.f : (0.5f - (float)(1u << (bv_my - 1u)));
        }
    }
    const unsigned int bk_inc = warp_inclusive_sum(bk_my, lane);
    const unsigned int bv_inc = warp_inclusive_sum(bv_my, lane);
    const unsigned int bk_ex = bk_inc - bk_my;
    const unsigned int bv_ex = bv_inc - bv_my;
    if (lane == kWarp - 1) {
        k_warp_sum[warp] = bk_inc;
        v_warp_sum[warp] = bv_inc;
    }
    if (__syncthreads_or(bad)) {
        if (tid == 0) atomicOr(a.status, kStatusInvalidStepState);
        return;
    }

    if (tid == 0) {
        unsigned int ck = 0u, cv = 0u;
        for (int w = 0; w < kWarps; ++w) {
            k_warp_base[w] = ck;
            v_warp_base[w] = cv;
            if (w < steps) {
                ck += k_warp_sum[w];
                cv += v_warp_sum[w];
            }
        }
        if ((ck + 31u) / 32u > (unsigned int)a.k_row_words ||
            (cv + 31u) / 32u + 1u > (unsigned int)a.v_row_words) {
            bad = 1;
        }
        k_active_s = 0u;
        v_active_s = 0u;
        k_all_b2_s = 1u;
        v_all_b1_s = 1u;
        k_all_b4_s = 1u;
        v_all_b4_s = 1u;
    }
    if (__syncthreads_or(bad)) {
        if (tid == 0) atomicOr(a.status, kStatusInvalidStepState);
        return;
    }

    if (tid < D) {
        meta_k[tid] = pack_code_meta(k_warp_base[warp] + bk_ex, bk_my);
        meta_v[tid] = pack_code_meta(v_warp_base[warp] + bv_ex, bv_my);
        if (tid > 0) {
            if (bk_my > 0u && bits_k[tid - 1] == 0u) bad = 1;
            if (bv_my > 0u && bits_v[tid - 1] == 0u) bad = 1;
        }
        if (bk_my > 0u) {
            atomicMax(&k_active_s, (unsigned int)(tid + 1));
            if (bk_my != 2u) atomicExch(&k_all_b2_s, 0u);
            if (bk_my != 4u) atomicExch(&k_all_b4_s, 0u);
        }
        if (bv_my > 0u) {
            atomicMax(&v_active_s, (unsigned int)(tid + 1));
            if (bv_my != 1u) atomicExch(&v_all_b1_s, 0u);
            if (bv_my != 4u) atomicExch(&v_all_b4_s, 0u);
        }
    }
    if (__syncthreads_or(bad)) {
        if (tid == 0) atomicOr(a.status, kStatusInvalidStepState);
        return;
    }

    const int k_active = (int)k_active_s;
    const int v_active = (int)v_active_s;
    const int k_all_b2 = (int)k_all_b2_s;
    const int v_all_b1 = (int)v_all_b1_s;
    const int k_all_b4 = (int)k_all_b4_s;
    const int v_all_b4 = (int)v_all_b4_s;
    const float scale_log2 = a.scale * kLog2E;
    if (tid == 0 && !isfinite(scale_log2)) bad = 1;
    if constexpr (kExactK2V1) {
        if (tid == 0 && !(k_all_b2 && v_all_b1 && k_active == D && v_active == D &&
                          a.k_row_words <= kWarp && a.v_row_words <= kWarp)) {
            bad = 1;
        }
    }
    if (__syncthreads_or(bad)) {
        if (tid == 0) atomicOr(a.status, kStatusInvalidStepState);
        return;
    }

    // Phase 0: read k_inv8 once across all g_cnt heads in 128-column passes.
    const int i_lo = (warp * D) / kWarps;
    const int i_hi = ((warp + 1) * D) / kWarps;
    const int n_passes = (D4 + kWarp - 1) / kWarp;
    const char4 *k_inv4 = reinterpret_cast<const char4 *>(pp.ki);
    for (int pass = 0; pass < n_passes; ++pass) {
        const int c4 = pass * kWarp + lane;
        const int c0 = c4 << 2;
        const int col_lo = pass * 128;
        const int col_hi = min(col_lo + 128, D);
        float ax[kTileG], ay[kTileG], az[kTileG], aw[kTileG];
#pragma unroll
        for (int g = 0; g < kTileG; ++g) {
            ax[g] = 0.f;
            ay[g] = 0.f;
            az[g] = 0.f;
            aw[g] = 0.f;
        }
        if (c4 < D4 && c0 < k_active) {
#pragma unroll 4
            for (int i = i_lo; i < i_hi; ++i) {
                const char4 v = k_inv4[(size_t)i * D4 + c4];
                const float vx = (float)v.x, vy = (float)v.y, vz = (float)v.z, vw = (float)v.w;
#pragma unroll
                for (int g = 0; g < kTileG; ++g) {
                    const int g_idx = min(g_base + g, a.gqa_group - 1);
                    const float qi = pp.q[(size_t)g_idx * D + i];
                    ax[g] = __fmaf_rn(vx, qi, ax[g]);
                    ay[g] = __fmaf_rn(vy, qi, ay[g]);
                    az[g] = __fmaf_rn(vz, qi, az[g]);
                    aw[g] = __fmaf_rn(vw, qi, aw[g]);
                }
            }
        }
#pragma unroll
        for (int g = 0; g < kTileG; ++g) {
            if (g < g_cnt) {
                if (c4 < D4) {
                    u_warp[warp][c0 + 0] = ax[g];
                    u_warp[warp][c0 + 1] = ay[g];
                    u_warp[warp][c0 + 2] = az[g];
                    u_warp[warp][c0 + 3] = aw[g];
                }
                __syncthreads();
                const int col = col_lo + tid;
                if (col < col_hi) {
                    if (col < k_active) {
                        float sum = 0.f;
#pragma unroll
                        for (int w = 0; w < kWarps; ++w) sum += u_warp[w][col];
                        const float wc = (sum * pp.ka[col]) * scale_log2;
                        if (!isfinite(wc)) bad = 1;
                        w_k[g][col] = wc;
                    } else {
                        w_k[g][col] = 0.f;
                    }
                }
                __syncthreads();
            } else {
                const int col = col_lo + tid;
                if (col < col_hi) w_k[g][col] = 0.f;
            }
        }
    }
    for (int g = 0; g < g_cnt; ++g) {
        float qb_lane = 0.f;
        if (tid < D) {
            qb_lane = (pp.q[(size_t)(g_base + g) * D + tid] * pp.ka[D + tid]) * scale_log2;
            if (tid < k_active) qb_lane = __fmaf_rn(off_k[tid], w_k[g][tid], qb_lane);
        }
        const float qb_w = warp_sum(qb_lane);
        if (lane == 0) q_bias_warp[warp] = qb_w;
        __syncthreads();
        if (tid == 0) {
            float qb = 0.f;
#pragma unroll
            for (int w = 0; w < kWarps; ++w) qb += q_bias_warp[w];
            if (!isfinite(qb)) bad = 1;
            q_bias_s[g] = qb;
        }
        __syncthreads();
    }
    if (__syncthreads_or(bad)) {
        if (tid == 0) atomicOr(a.status, kStatusInvalidStepState);
        return;
    }

    const int rows_per_split = (int)(((long long)a.rows + a.n_splits - 1) / a.n_splits);
    const long long row_lo_ll = (long long)split * rows_per_split;
    const int row_lo = (int)min(row_lo_ll, (long long)a.rows);
    const int row_hi = (int)min(row_lo_ll + rows_per_split, (long long)a.rows);
    const int row_cnt = row_hi - row_lo;
    const int v_gain_word = a.v_row_words - 1;

    // Production K4V4 D=256 zero-shuffle fast path: each lane owns 1 uint32_t = 8 consecutive
    // 4-bit codes [lane*8..lane*8+7] for both K and V, eliminating all 32 __shfl_sync/row-pair.
    const bool direct4 = (!kExactK2V1) && (kDimMax == kMaxDim) && !k_all_b2 && !v_all_b1 &&
                         k_all_b4 && v_all_b4 && k_active == D && v_active == D &&
                         D == kMaxDim && a.k_row_words == kWarp && v_gain_word == kWarp;
    if constexpr (!kExactK2V1 && kDimMax == kMaxDim) {
        if (direct4) {
            for (int g = 0; g < g_cnt; ++g) {
                if (tid < D) u_warp[0][tid] = w_k[g][((tid & 31) << 3) + (tid >> 5)];
                __syncthreads();
                if (tid < D) w_k[g][tid] = u_warp[0][tid];
                __syncthreads();
            }
        }
    }

    float m_cur[kTileG], l_cur[kTileG], pg_sum[kTileG], u_acc[kTileG][kStepsMax];
#pragma unroll
    for (int g = 0; g < kTileG; ++g) {
        m_cur[g] = -INFINITY;
        l_cur[g] = 0.f;
        pg_sum[g] = 0.f;
#pragma unroll
        for (int s = 0; s < kStepsMax; ++s) u_acc[g][s] = 0.f;
    }

    // Phase 1: stream k_packed, v_packed, and gain once across all g_cnt heads in base-2 log.
    // Exact K2V1 uses compile-time 4 contiguous rows/warp ILP4 with merged m_quad rescale and
    // broadcast 1-bit V loads; generic uses 2-row ILP2 with merged m_pair rescale.
    if constexpr (kExactK2V1) {
        const int n_quads = row_cnt >> 2;
        const int quad_end = row_lo + (n_quads << 2);
        const int sh2 = (lane & 15) << 1;
        const int kw_off = lane >> 4;
        for (int r0 = row_lo + warp * 4; r0 < quad_end; r0 += kWarps * 4) {
            const uint32_t *kr0 = pp.kp + (size_t)r0 * a.k_row_words;
            const uint32_t *kr1 = kr0 + a.k_row_words;
            const uint32_t *kr2 = kr1 + a.k_row_words;
            const uint32_t *kr3 = kr2 + a.k_row_words;
            // Coalesced single LDG per row (16x fewer K LDG instructions via warp shuffle).
            const uint32_t kw0 =
                (lane < a.k_row_words) ? ld_u32_stream<kEvictFirst>(kr0 + lane) : 0u;
            const uint32_t kw1 =
                (lane < a.k_row_words) ? ld_u32_stream<kEvictFirst>(kr1 + lane) : 0u;
            const uint32_t kw2 =
                (lane < a.k_row_words) ? ld_u32_stream<kEvictFirst>(kr2 + lane) : 0u;
            const uint32_t kw3 =
                (lane < a.k_row_words) ? ld_u32_stream<kEvictFirst>(kr3 + lane) : 0u;
            float d0[kTileG], d1[kTileG], d2[kTileG], d3[kTileG];
#pragma unroll
            for (int g = 0; g < kTileG; ++g) {
                d0[g] = 0.f;
                d1[g] = 0.f;
                d2[g] = 0.f;
                d3[g] = 0.f;
            }
            for (int s = 0; s < steps; ++s) {
                const int c = s * kWarp + lane;
                const int kw = (s << 1) + kw_off;
                const float u0 = (float)((__shfl_sync(0xffffffffu, kw0, kw) >> sh2) & 3u);
                const float u1 = (float)((__shfl_sync(0xffffffffu, kw1, kw) >> sh2) & 3u);
                const float u2 = (float)((__shfl_sync(0xffffffffu, kw2, kw) >> sh2) & 3u);
                const float u3 = (float)((__shfl_sync(0xffffffffu, kw3, kw) >> sh2) & 3u);
#pragma unroll
                for (int g = 0; g < kTileG; ++g) {
                    const float w = w_k[g][c];
                    d0[g] = __fmaf_rn(u0, w, d0[g]);
                    d1[g] = __fmaf_rn(u1, w, d1[g]);
                    d2[g] = __fmaf_rn(u2, w, d2[g]);
                    d3[g] = __fmaf_rn(u3, w, d3[g]);
                }
            }
            const uint32_t *vr0 = pp.vp + (size_t)r0 * a.v_row_words;
            const uint32_t *vr1 = vr0 + a.v_row_words;
            const uint32_t *vr2 = vr1 + a.v_row_words;
            const uint32_t *vr3 = vr2 + a.v_row_words;
            // Coalesced load includes the trailing gain word at lane == v_gain_word (< kWarp; 8
            // when unpadded at D=256).
            const uint32_t vw0 =
                (lane <= v_gain_word) ? ld_u32_stream<kEvictFirst>(vr0 + lane) : 0u;
            const uint32_t vw1 =
                (lane <= v_gain_word) ? ld_u32_stream<kEvictFirst>(vr1 + lane) : 0u;
            const uint32_t vw2 =
                (lane <= v_gain_word) ? ld_u32_stream<kEvictFirst>(vr2 + lane) : 0u;
            const uint32_t vw3 =
                (lane <= v_gain_word) ? ld_u32_stream<kEvictFirst>(vr3 + lane) : 0u;
            const float gn0 = __half2float(__ushort_as_half(
                (unsigned short)(__shfl_sync(0xffffffffu, vw0, v_gain_word) & 0xffffu)));
            const float gn1 = __half2float(__ushort_as_half(
                (unsigned short)(__shfl_sync(0xffffffffu, vw1, v_gain_word) & 0xffffu)));
            const float gn2 = __half2float(__ushort_as_half(
                (unsigned short)(__shfl_sync(0xffffffffu, vw2, v_gain_word) & 0xffffu)));
            const float gn3 = __half2float(__ushort_as_half(
                (unsigned short)(__shfl_sync(0xffffffffu, vw3, v_gain_word) & 0xffffu)));
            if (!isfinite(gn0) || !isfinite(gn1) || !isfinite(gn2) || !isfinite(gn3)) {
                bad = 1;
                break;
            }
            float pg0[kTileG], pg1[kTileG], pg2[kTileG], pg3[kTileG];
#pragma unroll
            for (int g = 0; g < kTileG; ++g) {
                if (g < g_cnt) {
                    const float qb = q_bias_s[g];
                    const float l0 = qb + warp_sum(d0[g]);
                    const float l1 = qb + warp_sum(d1[g]);
                    const float l2 = qb + warp_sum(d2[g]);
                    const float l3 = qb + warp_sum(d3[g]);
                    if (!isfinite(l0) || !isfinite(l1) || !isfinite(l2) || !isfinite(l3)) {
                        bad = 1;
                        pg0[g] = 0.f;
                        pg1[g] = 0.f;
                        pg2[g] = 0.f;
                        pg3[g] = 0.f;
                    } else {
                        const float m_q = fmaxf(fmaxf(l0, l1), fmaxf(l2, l3));
                        float m_new = m_cur[g];
                        if (m_q > m_new) {
                            const float alpha = (m_new == -INFINITY) ? 0.f : exp2f(m_new - m_q);
                            l_cur[g] *= alpha;
                            pg_sum[g] *= alpha;
#pragma unroll
                            for (int s = 0; s < kStepsMax; ++s) u_acc[g][s] *= alpha;
                            m_new = m_q;
                            m_cur[g] = m_q;
                        }
                        const float p0 = exp2f(l0 - m_new);
                        const float p1 = exp2f(l1 - m_new);
                        const float p2 = exp2f(l2 - m_new);
                        const float p3 = exp2f(l3 - m_new);
                        l_cur[g] += (p0 + p1) + (p2 + p3);
                        const float g0 = p0 * gn0, g1 = p1 * gn1, g2 = p2 * gn2, g3 = p3 * gn3;
                        pg_sum[g] += (g0 + g1) + (g2 + g3);
                        pg0[g] = g0;
                        pg1[g] = g1;
                        pg2[g] = g2;
                        pg3[g] = g3;
                    }
                } else {
                    pg0[g] = 0.f;
                    pg1[g] = 0.f;
                    pg2[g] = 0.f;
                    pg3[g] = 0.f;
                }
            }
            if (bad) break;
#pragma unroll
            for (int s = 0; s < kStepsMax; ++s) {
                if (s < steps) {
                    const uint32_t b0 = (__shfl_sync(0xffffffffu, vw0, s) >> lane) & 1u;
                    const uint32_t b1 = (__shfl_sync(0xffffffffu, vw1, s) >> lane) & 1u;
                    const uint32_t b2 = (__shfl_sync(0xffffffffu, vw2, s) >> lane) & 1u;
                    const uint32_t b3 = (__shfl_sync(0xffffffffu, vw3, s) >> lane) & 1u;
#pragma unroll
                    for (int g = 0; g < kTileG; ++g) {
                        u_acc[g][s] += ((b0 ? pg0[g] : 0.f) + (b1 ? pg1[g] : 0.f)) +
                                       ((b2 ? pg2[g] : 0.f) + (b3 ? pg3[g] : 0.f));
                    }
                }
            }
        }
        for (int r = quad_end + warp; r < row_hi && !bad; r += kWarps) {
            const uint32_t *kr = pp.kp + (size_t)r * a.k_row_words;
            float dot_lane[kTileG];
#pragma unroll
            for (int g = 0; g < kTileG; ++g) dot_lane[g] = 0.f;
            for (int s = 0; s < steps; ++s) {
                const int c = s * kWarp + lane;
                const float uf = (float)((kr[(s << 1) + kw_off] >> sh2) & 3u);
#pragma unroll
                for (int g = 0; g < kTileG; ++g) {
                    dot_lane[g] = __fmaf_rn(uf, w_k[g][c], dot_lane[g]);
                }
            }
            const uint32_t *vr = pp.vp + (size_t)r * a.v_row_words;
            const float gain =
                __half2float(__ushort_as_half((unsigned short)(vr[v_gain_word] & 0xffffu)));
            if (!isfinite(gain)) {
                bad = 1;
                break;
            }
            float pg[kTileG];
#pragma unroll
            for (int g = 0; g < kTileG; ++g) {
                if (g < g_cnt) {
                    const float logit = q_bias_s[g] + warp_sum(dot_lane[g]);
                    if (!isfinite(logit)) {
                        bad = 1;
                        pg[g] = 0.f;
                    } else {
                        const float m_new = fmaxf(m_cur[g], logit);
                        const float alpha =
                            (m_cur[g] == -INFINITY) ? 0.f : exp2f(m_cur[g] - m_new);
                        const float p = exp2f(logit - m_new);
                        l_cur[g] = l_cur[g] * alpha + p;
                        const float pg_g = p * gain;
                        pg_sum[g] = pg_sum[g] * alpha + pg_g;
                        m_cur[g] = m_new;
#pragma unroll
                        for (int s = 0; s < kStepsMax; ++s) u_acc[g][s] *= alpha;
                        pg[g] = pg_g;
                    }
                } else {
                    pg[g] = 0.f;
                }
            }
            if (bad) break;
#pragma unroll
            for (int s = 0; s < kStepsMax; ++s) {
                if (s < steps) {
                    if ((vr[s] >> lane) & 1u) {
#pragma unroll
                        for (int g = 0; g < kTileG; ++g) u_acc[g][s] += pg[g];
                    }
                }
            }
        }
    } else {
        const int k_steps = (k_active + 31) >> 5;
        const int v_steps = (v_active + 31) >> 5;
        const bool k_fast2 = k_all_b2 && k_active == D;
        const bool v_fast1 = v_all_b1 && v_active == D;
        const bool k_fast4 = !k_fast2 && k_all_b4 && k_active == D;
        const bool v_fast4 = !v_fast1 && v_all_b4 && v_active == D;
        const int kw_off2 = lane >> 4;
        const int sh2 = (lane & 15) << 1;
        const int lane_div8 = lane >> 3;
        const int sh4 = (lane & 7) << 2;
        const uint32_t v_bit1 = 1u << lane;
        const bool k_warp = a.k_row_words <= kWarp;
        const bool v_warp = v_gain_word <= kWarp;
        const int n_pairs = row_cnt >> 1;
        const int pair_end = row_lo + (n_pairs << 1);
        for (int r0 = row_lo + warp * 2; r0 < pair_end; r0 += kWarps * 2) {
            const uint32_t *kr0 = pp.kp + (size_t)r0 * a.k_row_words;
            const uint32_t *kr1 = kr0 + a.k_row_words;
            float d0[kTileG], d1[kTileG];
#pragma unroll
            for (int g = 0; g < kTileG; ++g) {
                d0[g] = 0.f;
                d1[g] = 0.f;
            }
            if (k_fast2 && k_warp) {
                const uint32_t kw0 =
                    (lane < a.k_row_words) ? ld_u32_stream<kEvictFirst>(kr0 + lane) : 0u;
                const uint32_t kw1 =
                    (lane < a.k_row_words) ? ld_u32_stream<kEvictFirst>(kr1 + lane) : 0u;
                for (int s = 0; s < steps; ++s) {
                    const int c = s * kWarp + lane;
                    const int kw = (s << 1) + kw_off2;
                    const float u0 = (float)((__shfl_sync(0xffffffffu, kw0, kw) >> sh2) & 3u);
                    const float u1 = (float)((__shfl_sync(0xffffffffu, kw1, kw) >> sh2) & 3u);
#pragma unroll
                    for (int g = 0; g < kTileG; ++g) {
                        const float w = w_k[g][c];
                        d0[g] = __fmaf_rn(u0, w, d0[g]);
                        d1[g] = __fmaf_rn(u1, w, d1[g]);
                    }
                }
            } else if (k_fast2) {
                for (int s = 0; s < steps; ++s) {
                    const int c = s * kWarp + lane;
                    const int kw = (s << 1) + kw_off2;
                    const float u0 = (float)((kr0[kw] >> sh2) & 3u);
                    const float u1 = (float)((kr1[kw] >> sh2) & 3u);
#pragma unroll
                    for (int g = 0; g < kTileG; ++g) {
                        const float w = w_k[g][c];
                        d0[g] = __fmaf_rn(u0, w, d0[g]);
                        d1[g] = __fmaf_rn(u1, w, d1[g]);
                    }
                }
            } else if (direct4) {
                const uint32_t kw0 = ld_u32_stream<kEvictFirst>(kr0 + lane);
                const uint32_t kw1 = ld_u32_stream<kEvictFirst>(kr1 + lane);
#pragma unroll
                for (int s = 0; s < kStepsMax; ++s) {
                    const int c = s * kWarp + lane;
                    const int sh = s << 2;
                    const float u0 = (float)((kw0 >> sh) & 0xfu);
                    const float u1 = (float)((kw1 >> sh) & 0xfu);
#pragma unroll
                    for (int g = 0; g < kTileG; ++g) {
                        const float w = w_k[g][c];
                        d0[g] = __fmaf_rn(u0, w, d0[g]);
                        d1[g] = __fmaf_rn(u1, w, d1[g]);
                    }
                }
            } else if (k_fast4 && k_warp) {
                // Production K4V4 D=256: 1 coalesced 128 B LDG per row + warp shuffle (8x fewer LDGs).
                const uint32_t kw0 =
                    (lane < a.k_row_words) ? ld_u32_stream<kEvictFirst>(kr0 + lane) : 0u;
                const uint32_t kw1 =
                    (lane < a.k_row_words) ? ld_u32_stream<kEvictFirst>(kr1 + lane) : 0u;
                for (int s = 0; s < steps; ++s) {
                    const int c = s * kWarp + lane;
                    const int kw = (s << 2) + lane_div8;
                    const float u0 = (float)((__shfl_sync(0xffffffffu, kw0, kw) >> sh4) & 0xfu);
                    const float u1 = (float)((__shfl_sync(0xffffffffu, kw1, kw) >> sh4) & 0xfu);
#pragma unroll
                    for (int g = 0; g < kTileG; ++g) {
                        const float w = w_k[g][c];
                        d0[g] = __fmaf_rn(u0, w, d0[g]);
                        d1[g] = __fmaf_rn(u1, w, d1[g]);
                    }
                }
            } else if (k_fast4) {
                for (int s = 0; s < steps; ++s) {
                    const int c = s * kWarp + lane;
                    const int kw = (s << 2) + lane_div8;
                    const float u0 = (float)((kr0[kw] >> sh4) & 0xfu);
                    const float u1 = (float)((kr1[kw] >> sh4) & 0xfu);
#pragma unroll
                    for (int g = 0; g < kTileG; ++g) {
                        const float w = w_k[g][c];
                        d0[g] = __fmaf_rn(u0, w, d0[g]);
                        d1[g] = __fmaf_rn(u1, w, d1[g]);
                    }
                }
            } else if (k_warp) {
                const uint32_t kw0 =
                    (lane < a.k_row_words) ? ld_u32_stream<kEvictFirst>(kr0 + lane) : 0u;
                const uint32_t kw1 =
                    (lane < a.k_row_words) ? ld_u32_stream<kEvictFirst>(kr1 + lane) : 0u;
                for (int s = 0; s < k_steps; ++s) {
                    const int c = s * kWarp + lane;
                    const uint32_t km = meta_k[c];
                    const float u0 = (float)extract_warp_code(kw0, km);
                    const float u1 = (float)extract_warp_code(kw1, km);
#pragma unroll
                    for (int g = 0; g < kTileG; ++g) {
                        const float w = w_k[g][c];
                        d0[g] = __fmaf_rn(u0, w, d0[g]);
                        d1[g] = __fmaf_rn(u1, w, d1[g]);
                    }
                }
            } else {
                for (int s = 0; s < k_steps; ++s) {
                    const int c = s * kWarp + lane;
                    const uint32_t km = meta_k[c];
                    const float u0 = (float)read_code_meta(kr0, km);
                    const float u1 = (float)read_code_meta(kr1, km);
#pragma unroll
                    for (int g = 0; g < kTileG; ++g) {
                        const float w = w_k[g][c];
                        d0[g] = __fmaf_rn(u0, w, d0[g]);
                        d1[g] = __fmaf_rn(u1, w, d1[g]);
                    }
                }
            }
            const uint32_t *vr0 = pp.vp + (size_t)r0 * a.v_row_words;
            const uint32_t *vr1 = vr0 + a.v_row_words;
            const float gn0 =
                __half2float(__ushort_as_half((unsigned short)(vr0[v_gain_word] & 0xffffu)));
            const float gn1 =
                __half2float(__ushort_as_half((unsigned short)(vr1[v_gain_word] & 0xffffu)));
            if (!isfinite(gn0) || !isfinite(gn1)) {
                bad = 1;
                break;
            }
            float pg0[kTileG], pg1[kTileG];
#pragma unroll
            for (int g = 0; g < kTileG; ++g) {
                if (g < g_cnt) {
                    const float qb = q_bias_s[g];
                    const float l0 = qb + warp_sum(d0[g]);
                    const float l1 = qb + warp_sum(d1[g]);
                    if (!isfinite(l0) || !isfinite(l1)) {
                        bad = 1;
                        pg0[g] = 0.f;
                        pg1[g] = 0.f;
                    } else {
                        const float m_p = fmaxf(l0, l1);
                        float m_new = m_cur[g];
                        if (m_p > m_new) {
                            const float alpha = (m_new == -INFINITY) ? 0.f : exp2f(m_new - m_p);
                            l_cur[g] *= alpha;
                            pg_sum[g] *= alpha;
#pragma unroll
                            for (int s = 0; s < kStepsMax; ++s) u_acc[g][s] *= alpha;
                            m_new = m_p;
                            m_cur[g] = m_p;
                        }
                        const float p0 = exp2f(l0 - m_new);
                        const float p1 = exp2f(l1 - m_new);
                        l_cur[g] += p0 + p1;
                        const float g0 = p0 * gn0, g1 = p1 * gn1;
                        pg_sum[g] += g0 + g1;
                        pg0[g] = g0;
                        pg1[g] = g1;
                    }
                } else {
                    pg0[g] = 0.f;
                    pg1[g] = 0.f;
                }
            }
            if (bad) break;
            if (v_fast1 && v_warp) {
                const uint32_t vw0 =
                    (lane < v_gain_word) ? ld_u32_stream<kEvictFirst>(vr0 + lane) : 0u;
                const uint32_t vw1 =
                    (lane < v_gain_word) ? ld_u32_stream<kEvictFirst>(vr1 + lane) : 0u;
#pragma unroll
                for (int s = 0; s < kStepsMax; ++s) {
                    if (s < steps) {
                        const float u0 = (__shfl_sync(0xffffffffu, vw0, s) & v_bit1) ? 1.f : 0.f;
                        const float u1 = (__shfl_sync(0xffffffffu, vw1, s) & v_bit1) ? 1.f : 0.f;
#pragma unroll
                        for (int g = 0; g < kTileG; ++g) {
                            u_acc[g][s] = __fmaf_rn(pg0[g], u0, u_acc[g][s]);
                            u_acc[g][s] = __fmaf_rn(pg1[g], u1, u_acc[g][s]);
                        }
                    }
                }
            } else if (v_fast1) {
#pragma unroll
                for (int s = 0; s < kStepsMax; ++s) {
                    if (s < steps) {
                        const float u0 = (vr0[s] & v_bit1) ? 1.f : 0.f;
                        const float u1 = (vr1[s] & v_bit1) ? 1.f : 0.f;
#pragma unroll
                        for (int g = 0; g < kTileG; ++g) {
                            u_acc[g][s] = __fmaf_rn(pg0[g], u0, u_acc[g][s]);
                            u_acc[g][s] = __fmaf_rn(pg1[g], u1, u_acc[g][s]);
                        }
                    }
                }
            } else if (direct4) {
                const uint32_t vw0 = ld_u32_stream<kEvictFirst>(vr0 + lane);
                const uint32_t vw1 = ld_u32_stream<kEvictFirst>(vr1 + lane);
#pragma unroll
                for (int s = 0; s < kStepsMax; ++s) {
                    const int sh = s << 2;
                    const float u0 = (float)((vw0 >> sh) & 0xfu);
                    const float u1 = (float)((vw1 >> sh) & 0xfu);
#pragma unroll
                    for (int g = 0; g < kTileG; ++g) {
                        u_acc[g][s] = __fmaf_rn(pg0[g], u0, u_acc[g][s]);
                        u_acc[g][s] = __fmaf_rn(pg1[g], u1, u_acc[g][s]);
                    }
                }
            } else if (v_fast4 && v_warp) {
                // Production K4V4 D=256: 1 coalesced 128 B LDG per row + warp shuffle (8x fewer LDGs).
                const uint32_t vw0 =
                    (lane < v_gain_word) ? ld_u32_stream<kEvictFirst>(vr0 + lane) : 0u;
                const uint32_t vw1 =
                    (lane < v_gain_word) ? ld_u32_stream<kEvictFirst>(vr1 + lane) : 0u;
#pragma unroll
                for (int s = 0; s < kStepsMax; ++s) {
                    if (s < steps) {
                        const int vw = (s << 2) + lane_div8;
                        const float u0 =
                            (float)((__shfl_sync(0xffffffffu, vw0, vw) >> sh4) & 0xfu);
                        const float u1 =
                            (float)((__shfl_sync(0xffffffffu, vw1, vw) >> sh4) & 0xfu);
#pragma unroll
                        for (int g = 0; g < kTileG; ++g) {
                            u_acc[g][s] = __fmaf_rn(pg0[g], u0, u_acc[g][s]);
                            u_acc[g][s] = __fmaf_rn(pg1[g], u1, u_acc[g][s]);
                        }
                    }
                }
            } else if (v_fast4) {
#pragma unroll
                for (int s = 0; s < kStepsMax; ++s) {
                    if (s < steps) {
                        const int vw = (s << 2) + lane_div8;
                        const float u0 = (float)((vr0[vw] >> sh4) & 0xfu);
                        const float u1 = (float)((vr1[vw] >> sh4) & 0xfu);
#pragma unroll
                        for (int g = 0; g < kTileG; ++g) {
                            u_acc[g][s] = __fmaf_rn(pg0[g], u0, u_acc[g][s]);
                            u_acc[g][s] = __fmaf_rn(pg1[g], u1, u_acc[g][s]);
                        }
                    }
                }
            } else if (v_warp) {
                const uint32_t vw0 =
                    (lane < v_gain_word) ? ld_u32_stream<kEvictFirst>(vr0 + lane) : 0u;
                const uint32_t vw1 =
                    (lane < v_gain_word) ? ld_u32_stream<kEvictFirst>(vr1 + lane) : 0u;
#pragma unroll
                for (int s = 0; s < kStepsMax; ++s) {
                    if (s < v_steps) {
                        const int c = s * kWarp + lane;
                        const uint32_t vm = meta_v[c];
                        const float u0 = (float)extract_warp_code(vw0, vm);
                        const float u1 = (float)extract_warp_code(vw1, vm);
#pragma unroll
                        for (int g = 0; g < kTileG; ++g) {
                            u_acc[g][s] = __fmaf_rn(pg0[g], u0, u_acc[g][s]);
                            u_acc[g][s] = __fmaf_rn(pg1[g], u1, u_acc[g][s]);
                        }
                    }
                }
            } else {
#pragma unroll
                for (int s = 0; s < kStepsMax; ++s) {
                    if (s < v_steps) {
                        const int c = s * kWarp + lane;
                        const uint32_t vm = meta_v[c];
                        const float u0 = (float)read_code_meta(vr0, vm);
                        const float u1 = (float)read_code_meta(vr1, vm);
#pragma unroll
                        for (int g = 0; g < kTileG; ++g) {
                            u_acc[g][s] = __fmaf_rn(pg0[g], u0, u_acc[g][s]);
                            u_acc[g][s] = __fmaf_rn(pg1[g], u1, u_acc[g][s]);
                        }
                    }
                }
            }
        }
        for (int r = pair_end + warp; r < row_hi && !bad; r += kWarps) {
            const uint32_t *kr = pp.kp + (size_t)r * a.k_row_words;
            float dot_lane[kTileG];
#pragma unroll
            for (int g = 0; g < kTileG; ++g) dot_lane[g] = 0.f;
            if (k_fast2) {
                for (int s = 0; s < steps; ++s) {
                    const int c = s * kWarp + lane;
                    const float uf = (float)((kr[(s << 1) + kw_off2] >> sh2) & 3u);
#pragma unroll
                    for (int g = 0; g < kTileG; ++g) {
                        dot_lane[g] = __fmaf_rn(uf, w_k[g][c], dot_lane[g]);
                    }
                }
            } else if (direct4) {
                const uint32_t kw = ld_u32_stream<kEvictFirst>(kr + lane);
#pragma unroll
                for (int s = 0; s < kStepsMax; ++s) {
                    const int c = s * kWarp + lane;
                    const float uf = (float)((kw >> (s << 2)) & 0xfu);
#pragma unroll
                    for (int g = 0; g < kTileG; ++g) {
                        dot_lane[g] = __fmaf_rn(uf, w_k[g][c], dot_lane[g]);
                    }
                }
            } else if (k_fast4) {
                for (int s = 0; s < steps; ++s) {
                    const int c = s * kWarp + lane;
                    const float uf = (float)((kr[(s << 2) + lane_div8] >> sh4) & 0xfu);
#pragma unroll
                    for (int g = 0; g < kTileG; ++g) {
                        dot_lane[g] = __fmaf_rn(uf, w_k[g][c], dot_lane[g]);
                    }
                }
            } else {
                for (int s = 0; s < k_steps; ++s) {
                    const int c = s * kWarp + lane;
                    const float uf = (float)read_code_meta(kr, meta_k[c]);
#pragma unroll
                    for (int g = 0; g < kTileG; ++g) {
                        dot_lane[g] = __fmaf_rn(uf, w_k[g][c], dot_lane[g]);
                    }
                }
            }
            const uint32_t *vr = pp.vp + (size_t)r * a.v_row_words;
            const float gain =
                __half2float(__ushort_as_half((unsigned short)(vr[v_gain_word] & 0xffffu)));
            if (!isfinite(gain)) {
                bad = 1;
                break;
            }
            float pg[kTileG];
#pragma unroll
            for (int g = 0; g < kTileG; ++g) {
                if (g < g_cnt) {
                    const float logit = q_bias_s[g] + warp_sum(dot_lane[g]);
                    if (!isfinite(logit)) {
                        bad = 1;
                        pg[g] = 0.f;
                    } else {
                        const float m_new = fmaxf(m_cur[g], logit);
                        const float alpha =
                            (m_cur[g] == -INFINITY) ? 0.f : exp2f(m_cur[g] - m_new);
                        const float p = exp2f(logit - m_new);
                        l_cur[g] = l_cur[g] * alpha + p;
                        const float pg_g = p * gain;
                        pg_sum[g] = pg_sum[g] * alpha + pg_g;
                        m_cur[g] = m_new;
#pragma unroll
                        for (int s = 0; s < kStepsMax; ++s) u_acc[g][s] *= alpha;
                        pg[g] = pg_g;
                    }
                } else {
                    pg[g] = 0.f;
                }
            }
            if (bad) break;
            if (v_fast1) {
#pragma unroll
                for (int s = 0; s < kStepsMax; ++s) {
                    if (s < steps && (vr[s] & v_bit1)) {
#pragma unroll
                        for (int g = 0; g < kTileG; ++g) u_acc[g][s] += pg[g];
                    }
                }
            } else if (direct4) {
                const uint32_t vw = ld_u32_stream<kEvictFirst>(vr + lane);
#pragma unroll
                for (int s = 0; s < kStepsMax; ++s) {
                    const float uf = (float)((vw >> (s << 2)) & 0xfu);
#pragma unroll
                    for (int g = 0; g < kTileG; ++g) {
                        u_acc[g][s] = __fmaf_rn(pg[g], uf, u_acc[g][s]);
                    }
                }
            } else if (v_fast4) {
#pragma unroll
                for (int s = 0; s < kStepsMax; ++s) {
                    if (s < steps) {
                        const float uf = (float)((vr[(s << 2) + lane_div8] >> sh4) & 0xfu);
#pragma unroll
                        for (int g = 0; g < kTileG; ++g) {
                            u_acc[g][s] = __fmaf_rn(pg[g], uf, u_acc[g][s]);
                        }
                    }
                }
            } else {
#pragma unroll
                for (int s = 0; s < kStepsMax; ++s) {
                    if (s < v_steps) {
                        const int c = s * kWarp + lane;
                        const float uf = (float)read_code_meta(vr, meta_v[c]);
#pragma unroll
                        for (int g = 0; g < kTileG; ++g) {
                            u_acc[g][s] = __fmaf_rn(pg[g], uf, u_acc[g][s]);
                        }
                    }
                }
            }
        }
    }
    if (__syncthreads_or(bad)) {
        if (tid == 0) atomicOr(a.status, kStatusInvalidStepState);
        return;
    }

    // Phase 2a: merge 8 warps per head into shifted_v (reusing w_k).
#pragma unroll
    for (int g = 0; g < kTileG; ++g) {
        if (g < g_cnt) {
            if (lane == 0) {
                wm[warp] = m_cur[g];
                wl[warp] = l_cur[g];
                wpg[warp] = pg_sum[g];
            }
#pragma unroll
            for (int s = 0; s < kStepsMax; ++s) {
                if (s < steps) {
                    const int out_c = direct4 ? ((lane << 3) + s) : (s * kWarp + lane);
                    u_warp[warp][out_c] = u_acc[g][s];
                }
            }
            __syncthreads();
            if (tid == 0) {
                float mb = -INFINITY;
                for (int w = 0; w < kWarps; ++w) mb = fmaxf(mb, wm[w]);
                float lb = 0.f;
                for (int w = 0; w < kWarps; ++w) {
                    if (wm[w] != -INFINITY) lb += wl[w] * exp2f(wm[w] - mb);
                }
                m_blk_s[g] = mb;
                l_blk_s[g] = lb;
                const size_t ml_off = (size_t)(g_base + g) * a.n_splits + split;
                const float mp_nat = (mb == -INFINITY) ? -INFINITY : (mb * kLn2);
                if constexpr (kAccumPages) {
                    if (pp.pg == 0) {
                        acc_alpha_s[g] = 0.f;
                        acc_beta_s[g] = (lb > 0.f && isfinite(lb)) ? 1.f : 0.f;
                        pp.om[ml_off] = mp_nat;
                        pp.ol[ml_off] = lb;
                    } else {
                        const float m_prev = pp.om[ml_off];
                        const float l_prev = pp.ol[ml_off];
                        const bool has_prev = l_prev > 0.f && isfinite(l_prev) && isfinite(m_prev);
                        const bool has_cur = lb > 0.f && isfinite(lb) && isfinite(mp_nat);
                        if (!has_cur) {
                            acc_alpha_s[g] = has_prev ? 1.f : 0.f;
                            acc_beta_s[g] = 0.f;
                        } else if (!has_prev) {
                            acc_alpha_s[g] = 0.f;
                            acc_beta_s[g] = 1.f;
                            pp.om[ml_off] = mp_nat;
                            pp.ol[ml_off] = lb;
                        } else {
                            const float m_new = fmaxf(m_prev, mp_nat);
                            const float alpha = expf(m_prev - m_new);
                            const float beta = expf(mp_nat - m_new);
                            acc_alpha_s[g] = alpha;
                            acc_beta_s[g] = beta;
                            pp.om[ml_off] = m_new;
                            pp.ol[ml_off] = l_prev * alpha + lb * beta;
                        }
                    }
                } else {
                    pp.om[ml_off] = mp_nat;
                    pp.ol[ml_off] = lb;
                }
            }
            __syncthreads();
            const float mb = m_blk_s[g];
            const float lb = l_blk_s[g];
            if (lb <= 0.f || !isfinite(lb)) {
                const size_t v_off = ((size_t)(g_base + g) * a.n_splits + split) * D;
                for (int i = tid; i < D; i += kThreads) {
                    if (!kAccumPages || pp.pg == 0) pp.ov[v_off + i] = 0.f;
                    w_k[g][i] = 0.f;
                }
            } else {
                for (int c = tid; c < D; c += kThreads) {
                    if (c < v_active) {
                        float ut = 0.f, pgt = 0.f;
                        for (int w = 0; w < kWarps; ++w) {
                            if (wm[w] != -INFINITY) {
                                const float sc = exp2f(wm[w] - mb);
                                ut = __fmaf_rn(u_warp[w][c], sc, ut);
                                pgt = __fmaf_rn(wpg[w], sc, pgt);
                            }
                        }
                        w_k[g][c] = (ut + off_v[c] * pgt) * pp.va[c];
                    } else {
                        w_k[g][c] = 0.f;
                    }
                }
            }
            __syncthreads();
        }
    }

    // Phase 2b: read v_inv8 once across all g_cnt heads in 128-column passes.
    const int c_lo = (warp * v_active) / kWarps;
    const int c_hi = ((warp + 1) * v_active) / kWarps;
    const char4 *v_inv4 = reinterpret_cast<const char4 *>(pp.vi);
    for (int pass = 0; pass < n_passes; ++pass) {
        const int i4 = pass * kWarp + lane;
        const int i0 = i4 << 2;
        const int col_lo = pass * 128;
        const int col_hi = min(col_lo + 128, D);
        float ax[kTileG], ay[kTileG], az[kTileG], aw[kTileG];
#pragma unroll
        for (int g = 0; g < kTileG; ++g) {
            ax[g] = 0.f;
            ay[g] = 0.f;
            az[g] = 0.f;
            aw[g] = 0.f;
        }
        if (i4 < D4) {
#pragma unroll 4
            for (int c = c_lo; c < c_hi; ++c) {
                const char4 v = v_inv4[(size_t)c * D4 + i4];
                const float vx = (float)v.x, vy = (float)v.y, vz = (float)v.z, vw = (float)v.w;
#pragma unroll
                for (int g = 0; g < kTileG; ++g) {
                    const float sc = (g < g_cnt) ? w_k[g][c] : 0.f;
                    ax[g] = __fmaf_rn(sc, vx, ax[g]);
                    ay[g] = __fmaf_rn(sc, vy, ay[g]);
                    az[g] = __fmaf_rn(sc, vz, az[g]);
                    aw[g] = __fmaf_rn(sc, vw, aw[g]);
                }
            }
        }
#pragma unroll
        for (int g = 0; g < kTileG; ++g) {
            if (g < g_cnt) {
                if (i4 < D4) {
                    u_warp[warp][i0 + 0] = ax[g];
                    u_warp[warp][i0 + 1] = ay[g];
                    u_warp[warp][i0 + 2] = az[g];
                    u_warp[warp][i0 + 3] = aw[g];
                }
                __syncthreads();
                const float lb = l_blk_s[g];
                const int col = col_lo + tid;
                if (lb > 0.f && isfinite(lb) && col < col_hi) {
                    const size_t v_off = ((size_t)(g_base + g) * a.n_splits + split) * D;
                    float res = lb * pp.va[D + col];
#pragma unroll
                    for (int w = 0; w < kWarps; ++w) res += u_warp[w][col];
                    if (!isfinite(res)) bad = 1;
                    if constexpr (kAccumPages) {
                        if (pp.pg == 0) {
                            pp.ov[v_off + col] = res;
                        } else {
                            const float alpha = acc_alpha_s[g];
                            const float prev = (alpha > 0.f) ? pp.ov[v_off + col] : 0.f;
                            const float merged = prev * alpha + res * acc_beta_s[g];
                            if (!isfinite(merged)) bad = 1;
                            pp.ov[v_off + col] = merged;
                        }
                    } else {
                        pp.ov[v_off + col] = res;
                    }
                }
                __syncthreads();
            }
        }
    }
    if (__syncthreads_or(bad)) {
        if (tid == 0) atomicOr(a.status, kStatusInvalidStepState);
        return;
    }
    if constexpr (!kAccumPages) break;
    if (tid == 0) pp.pg += 1;
    __syncthreads();
    if (pp.pg >= a.n_pages) break;
    }  // pg
}

bool aligned_to(const void *p, uintptr_t n) { return ((uintptr_t)p & (n - 1)) == 0; }

}  // namespace

extern "C" int inference_cuda_derived_k2v1_attn_launch(
    const inference_cuda_derived_k2v1_attn_args *in, void *stream, int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (in == NULL || in->q == NULL || in->k_packed == NULL || in->k_inv8 == NULL ||
            in->k_aux == NULL || in->v_packed == NULL || in->v_inv8 == NULL || in->v_aux == NULL ||
            in->out_m == NULL || in->out_l == NULL || in->out_v == NULL || in->status == NULL ||
            !aligned_to(in->q, 4) || !aligned_to(in->k_packed, 4) || !aligned_to(in->k_inv8, 4) ||
            !aligned_to(in->k_aux, 4) || !aligned_to(in->v_packed, 4) ||
            !aligned_to(in->v_inv8, 4) || !aligned_to(in->v_aux, 4) || !aligned_to(in->out_m, 4) ||
            !aligned_to(in->out_l, 4) || !aligned_to(in->out_v, 4) || !aligned_to(in->status, 4)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        if (in->head_dim < kWarp || in->head_dim > kMaxDim || (in->head_dim % kWarp) != 0 ||
            in->rows < 1 || in->k_row_words < 1 || in->v_row_words < 2 || in->n_splits < 1 ||
            in->n_splits > kMaxSplits || in->n_splits > in->rows || !isfinite(in->scale) ||
            !(in->scale > 0.f)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        Args a = {};
        a.q = (const float *)in->q;
        a.k_packed = (const uint32_t *)in->k_packed;
        a.k_inv8 = (const int8_t *)in->k_inv8;
        a.k_aux = (const float *)in->k_aux;
        a.v_packed = (const uint32_t *)in->v_packed;
        a.v_inv8 = (const int8_t *)in->v_inv8;
        a.v_aux = (const float *)in->v_aux;
        a.out_m = (float *)in->out_m;
        a.out_l = (float *)in->out_l;
        a.out_v = (float *)in->out_v;
        a.status = (int *)in->status;
        a.head_dim = in->head_dim;
        a.rows = in->rows;
        a.k_row_words = in->k_row_words;
        a.v_row_words = in->v_row_words;
        a.n_splits = in->n_splits;
        a.scale = in->scale;
        Failure failure;
        derived_k2v1_attn_k<<<in->n_splits, kThreads, 0, (cudaStream_t)stream>>>(a);
        failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
        report_stage(out_stage, failure.stage);
        return (int)failure.err;
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

struct MergeArgs {
    const float *in_m;
    const float *in_l;
    const float *in_v;
    float *out;
    int *status;
    int head_dim, gqa_group, n_pages, n_splits;
    float sink_logit;
};

// 2-D grid `(gqa_group, head_dim / 32)` with 8 warps per block striding `total_parts` in
// parallel using coalesced 128-byte lane loads over `d` and running `(s_cur, off)` / `v_ptr`
// increments (zero per-iteration 64-bit integer divisions).
__global__ void derived_k2v1_merge_k(MergeArgs a) {
    const size_t g = (size_t)blockIdx.x;
    const size_t d_tile = (size_t)blockIdx.y;
    const size_t D = (size_t)a.head_dim;
    const size_t G = (size_t)a.gqa_group;
    const size_t S = (size_t)a.n_splits;
    if (g >= G || d_tile * 32u >= D) return;
    const size_t total_parts = (size_t)a.n_pages * S;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const size_t d = d_tile * 32u + (size_t)lane;

    __shared__ float warp_m[kWarps];
    __shared__ float warp_l[kWarps];
    __shared__ float warp_v[kWarps][32];
    __shared__ float s_w[kThreads];
    __shared__ float m_max_s, inv_l_s;

    const size_t ml_page_gap = (G - 1u) * S;
    const size_t v_page_gap = ml_page_gap * D;
    const size_t v_step = (size_t)kWarps * D;
    const bool has_sink = isfinite(a.sink_logit);
    int bad = (isnan(a.sink_logit) || a.sink_logit == INFINITY) ? 1 : 0;

    float m_loc = -INFINITY;
    if ((size_t)tid < total_parts) {
        size_t p_cur = (size_t)tid / S;
        size_t s_cur = (size_t)tid - p_cur * S;
        size_t off = (p_cur * G + g) * S + s_cur;
        for (size_t idx = (size_t)tid; idx < total_parts; idx += (size_t)kThreads) {
            const float m = a.in_m[off];
            const float l = a.in_l[off];
            if (isnan(m) || isnan(l) || m == INFINITY || !isfinite(l) || l < 0.f ||
                (m == -INFINITY && l > 0.f)) {
                bad = 1;
            } else if (l > 0.f) {
                m_loc = fmaxf(m_loc, m);
            }
            if (idx + (size_t)kThreads < total_parts) {
                s_cur += (size_t)kThreads;
                off += (size_t)kThreads;
                while (s_cur >= S) {
                    s_cur -= S;
                    off += ml_page_gap;
                }
            }
        }
    }
    if (__syncthreads_or(bad)) {
        if (tid == 0) atomicOr(a.status, kStatusInvalidStepState);
        return;
    }

    const float wm = warp_max(m_loc);
    if (lane == 0) warp_m[warp] = wm;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < kWarps) ? warp_m[lane] : -INFINITY;
        v = warp_max(v);
        if (lane == 0) m_max_s = has_sink ? fmaxf(v, a.sink_logit) : v;
    }
    __syncthreads();
    const float m_max = m_max_s;
    if (m_max == -INFINITY) {
        if (warp == 0 && d < D) a.out[g * D + d] = 0.f;
        return;
    }

    float l_loc = 0.f;
    if ((size_t)tid < total_parts) {
        size_t p_cur = (size_t)tid / S;
        size_t s_cur = (size_t)tid - p_cur * S;
        size_t off = (p_cur * G + g) * S + s_cur;
        for (size_t idx = (size_t)tid; idx < total_parts; idx += (size_t)kThreads) {
            const float l = a.in_l[off];
            if (l > 0.f) l_loc += l * expf(a.in_m[off] - m_max);
            if (idx + (size_t)kThreads < total_parts) {
                s_cur += (size_t)kThreads;
                off += (size_t)kThreads;
                while (s_cur >= S) {
                    s_cur -= S;
                    off += ml_page_gap;
                }
            }
        }
    }
    const float wl = warp_sum(l_loc);
    if (lane == 0) warp_l[warp] = wl;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < kWarps) ? warp_l[lane] : 0.f;
        v = warp_sum(v);
        if (lane == 0) {
            const float tot = has_sink ? (v + expf(a.sink_logit - m_max)) : v;
            inv_l_s = (isfinite(tot) && tot > 0.f) ? (1.f / tot) : 0.f;
        }
    }
    __syncthreads();
    const float inv_l = inv_l_s;
    if (!(inv_l > 0.f) || !isfinite(inv_l)) {
        if (tid == 0) atomicOr(a.status, kStatusInvalidStepState);
        return;
    }

    float acc = 0.f;
    size_t w_p = (size_t)tid / S;
    size_t w_s = (size_t)tid - w_p * S;
    size_t w_off = (w_p * G + g) * S + w_s;
    for (size_t base = 0u; base < total_parts; base += (size_t)kThreads) {
        const size_t idx = base + (size_t)tid;
        float w = 0.f;
        if (idx < total_parts) {
            const float l = a.in_l[w_off];
            if (l > 0.f) w = expf(a.in_m[w_off] - m_max);
            if (idx + (size_t)kThreads < total_parts) {
                w_s += (size_t)kThreads;
                w_off += (size_t)kThreads;
                while (w_s >= S) {
                    w_s -= S;
                    w_off += ml_page_gap;
                }
            }
        }
        s_w[tid] = w;
        __syncthreads();
        const size_t rem = total_parts - base;
        const int chunk = (rem < (size_t)kThreads) ? (int)rem : kThreads;
        if (d < D && warp < chunk) {
            size_t p_cur = (base + (size_t)warp) / S;
            size_t s_cur = (base + (size_t)warp) - p_cur * S;
            const float *v_ptr = a.in_v + ((p_cur * G + g) * S + s_cur) * D + d;
            for (int k = warp; k < chunk; k += kWarps) {
                const float w_k = s_w[k];
                if (w_k > 0.f) {
                    const float v = *v_ptr;
                    if (!isfinite(v)) {
                        bad = 1;
                    } else {
                        acc = __fmaf_rn(v, w_k, acc);
                    }
                }
                if (k + kWarps < chunk) {
                    s_cur += kWarps;
                    v_ptr += v_step;
                    while (s_cur >= S) {
                        s_cur -= S;
                        v_ptr += v_page_gap;
                    }
                }
            }
        }
        __syncthreads();
    }
    warp_v[warp][lane] = acc;
    __syncthreads();
    float res = 0.f;
    if (warp == 0 && d < D) {
        float sum = 0.f;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) sum += warp_v[w][lane];
        res = sum * inv_l;
        if (!isfinite(res)) bad = 1;
    }
    if (__syncthreads_or(bad)) {
        if (tid == 0) atomicOr(a.status, kStatusInvalidStepState);
        return;
    }
    if (warp == 0 && d < D) a.out[g * D + d] = res;
}

constexpr int kMaxExactSplits = 64;
constexpr int kExactTileK = 8;
static_assert(kExactTileK == kWarps, "exact-tail tile assumes 1 row per warp");

struct ExactTailArgs {
    const float *q;
    const __half *k_cache;
    const __half *v_cache;
    const __half *sink_k;
    const __half *sink_v;
    const int *kv_len;
    float *out_m;
    float *out_l;
    float *out_v;
    int *status;
    int head_dim, gqa_group, n_kv_head, cache_rows, sink_exact, sealed_rows, n_splits;
    int ring_mode, p0, m_rows;
    float scale;
};

__device__ inline void write_exact_head_status(ExactTailArgs a, int q_row, int kvh, int split,
                                               float m_val) {
    const int G = a.gqa_group;
    const int S = a.n_splits;
    const size_t base =
        ((size_t)q_row * (size_t)a.n_kv_head + (size_t)kvh) * (size_t)G * (size_t)S + (size_t)split;
    for (int g = 0; g < G; ++g) {
        a.out_m[base + (size_t)g * (size_t)S] = m_val;
        a.out_l[base + (size_t)g * (size_t)S] = 0.f;
    }
}

template <bool kEvictFirst, int kDimMax>
__global__ void derived_exact_tail_k(ExactTailArgs a) {
    const int split = blockIdx.x;
    const int kvh = blockIdx.y;
    const int q_row = (a.p0 >= 0) ? (int)blockIdx.z : 0;
    if (a.p0 >= 0 && q_row >= a.m_rows) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int D = a.head_dim;
    const int G = a.gqa_group;
    const int S = a.n_splits;
    const int d_iters = D >> 5;

    const int len = (a.p0 >= 0) ? (a.p0 + q_row + 1) : *a.kv_len;
    const bool sealed_bad =
        a.sealed_rows > 0 && ((size_t)a.sink_exact + (size_t)a.sealed_rows) > (size_t)len;
    const int sink_end = (a.sealed_rows == 0) ? 0 : (a.sink_exact < len ? a.sink_exact : len);
    const int tail_start = (a.sealed_rows == 0) ? 0 : (a.sink_exact + a.sealed_rows);
    const int tail_len = len - tail_start;
    const bool cap_bad = a.ring_mode ? (tail_len > a.cache_rows) : (len > a.cache_rows);
    const bool sink_bad =
        a.ring_mode && sink_end > 0 && (a.sink_k == NULL || a.sink_v == NULL);
    if (len < 1 || sealed_bad || cap_bad || sink_bad) {
        if (tid == 0) {
            atomicOr(a.status, kStatusInvalidStepState);
            write_exact_head_status(a, q_row, kvh, split, NAN);
        }
        return;
    }
    const int n_exact = sink_end + tail_len;
    const int chunk = (n_exact + S - 1) / S;
    const int e_begin = split * chunk;
    const int e_end = (e_begin + chunk < n_exact) ? (e_begin + chunk) : n_exact;
    if (e_begin >= e_end) {
        if (tid == 0) write_exact_head_status(a, q_row, kvh, split, -INFINITY);
        return;
    }

    extern __shared__ float q_sh[];
    const int q_elems = G * D;
    const float *q_src = a.q + ((size_t)q_row * (size_t)a.n_kv_head + (size_t)kvh) * (size_t)q_elems;
    int bad_q = 0;
    for (int i = tid; i < q_elems; i += kThreads) {
        const float qv = q_src[i];
        if (!isfinite(qv)) bad_q = 1;
        q_sh[i] = qv;
    }
    if (__syncthreads_or(bad_q)) {
        if (tid == 0) {
            atomicOr(a.status, kStatusInvalidStepState);
            write_exact_head_status(a, q_row, kvh, split, NAN);
        }
        return;
    }

    const size_t kv_stride = (size_t)a.n_kv_head * (size_t)D;
    const size_t head_off = (size_t)kvh * (size_t)D;
    __half *k_sh = (__half *)(q_sh + q_elems);
    __half *v_sh = k_sh + (size_t)kExactTileK * (size_t)D;
    constexpr int kStepsMax = kDimMax / kWarp;
    const int vec_n = D >> 3;
    for (int g_base = 0; g_base < G; g_base += kWarps) {
        const int g = g_base + warp;
        const bool active_g = (g < G);
        const float *qg = active_g ? (q_sh + (size_t)g * (size_t)D) : q_sh;
        float acc[kStepsMax];
        float q_reg[kStepsMax];
#pragma unroll
        for (int k = 0; k < kStepsMax; ++k) {
            acc[k] = 0.f;
            q_reg[k] = (active_g && k < d_iters) ? qg[lane + k * kWarp] : 0.f;
        }
        float m_w = -INFINITY;
        float l_w = 0.f;
        int lbad = 0;

        for (int e0 = e_begin; e0 < e_end; e0 += kExactTileK) {
            const int tile_n = (e0 + kExactTileK < e_end) ? kExactTileK : (e_end - e0);
            // Each of the 8 warps cooperatively loads one FP16 K/V row into shared memory so all
            // G query heads in this pass share one coalesced global read (G x fewer DRAM reads).
            int bad_tile = 0;
            if (warp < tile_n) {
                const int e = e0 + warp;
                const __half *kr;
                const __half *vr;
                if (e < sink_end && a.ring_mode) {
                    const size_t soff = (size_t)e * kv_stride + head_off;
                    kr = a.sink_k + soff;
                    vr = a.sink_v + soff;
                } else {
                    const int r_abs = (e < sink_end) ? e : (tail_start + (e - sink_end));
                    const int r = a.ring_mode ? (r_abs % a.cache_rows) : r_abs;
                    const size_t roff = (size_t)r * kv_stride + head_off;
                    kr = a.k_cache + roff;
                    vr = a.v_cache + roff;
                }
                __half *kd = k_sh + (size_t)warp * (size_t)D;
                __half *vd = v_sh + (size_t)warp * (size_t)D;
                if ((((uintptr_t)kr | (uintptr_t)vr) & 15u) == 0u) {
                    const uint4 *k4 = reinterpret_cast<const uint4 *>(kr);
                    const uint4 *v4 = reinterpret_cast<const uint4 *>(vr);
                    uint4 *kd4 = reinterpret_cast<uint4 *>(kd);
                    uint4 *vd4 = reinterpret_cast<uint4 *>(vd);
                    if (lane < vec_n) {
                        const uint4 kv = ld_u4_stream<kEvictFirst>(k4 + lane);
                        const uint4 vv = ld_u4_stream<kEvictFirst>(v4 + lane);
                        if (half2_pair_nonfinite(kv.x) || half2_pair_nonfinite(kv.y) ||
                            half2_pair_nonfinite(kv.z) || half2_pair_nonfinite(kv.w) ||
                            half2_pair_nonfinite(vv.x) || half2_pair_nonfinite(vv.y) ||
                            half2_pair_nonfinite(vv.z) || half2_pair_nonfinite(vv.w)) {
                            bad_tile = 1;
                        }
                        kd4[lane] = kv;
                        vd4[lane] = vv;
                    }
                } else {
                    for (int k = 0; k < d_iters; ++k) {
                        const int d = lane + k * kWarp;
                        const __half kh = ld_half_stream<kEvictFirst>(kr + d);
                        const __half vh = ld_half_stream<kEvictFirst>(vr + d);
                        if (!isfinite(__half2float(kh)) || !isfinite(__half2float(vh))) bad_tile = 1;
                        kd[d] = kh;
                        vd[d] = vh;
                    }
                }
            }
            if (__syncthreads_or(bad_tile)) {
                lbad = 1;
                break;
            }
            if (active_g && !lbad) {
                for (int t = 0; t < tile_n; ++t) {
                    const __half *ks = k_sh + (size_t)t * (size_t)D;
                    const __half *vs = v_sh + (size_t)t * (size_t)D;
                    float dot = 0.f;
                    float v_reg[kStepsMax];
#pragma unroll
                    for (int k = 0; k < kStepsMax; ++k) {
                        if (k < d_iters) {
                            const int d = lane + k * kWarp;
                            const float kv = __half2float(ks[d]);
                            const float vv = __half2float(vs[d]);
                            dot = __fmaf_rn(q_reg[k], kv, dot);
                            v_reg[k] = vv;
                        }
                    }
                    dot = warp_sum(dot) * a.scale;
                    if (!isfinite(dot)) {
                        lbad = 1;
                        break;
                    }
                    if (dot > m_w) {
                        const float c = (l_w > 0.f) ? expf(m_w - dot) : 0.f;
                        l_w = __fmaf_rn(l_w, c, 1.f);
                        m_w = dot;
#pragma unroll
                        for (int k = 0; k < kStepsMax; ++k) {
                            if (k < d_iters) acc[k] = __fmaf_rn(acc[k], c, v_reg[k]);
                        }
                    } else {
                        const float w = expf(dot - m_w);
                        l_w += w;
#pragma unroll
                        for (int k = 0; k < kStepsMax; ++k) {
                            if (k < d_iters) acc[k] = __fmaf_rn(w, v_reg[k], acc[k]);
                        }
                    }
                }
            }
            __syncthreads();
        }
        if (active_g) {
            int vbad = (lbad || !isfinite(m_w) || !isfinite(l_w) || l_w <= 0.f) ? 1 : 0;
#pragma unroll
            for (int k = 0; k < kStepsMax; ++k) {
                if (k < d_iters && !isfinite(acc[k])) vbad = 1;
            }
            const size_t ml_idx =
                (((size_t)q_row * (size_t)a.n_kv_head + (size_t)kvh) * (size_t)G + (size_t)g) *
                    (size_t)S +
                (size_t)split;
            if (__any_sync(0xffffffffu, vbad)) {
                if (lane == 0) {
                    atomicOr(a.status, kStatusInvalidStepState);
                    a.out_m[ml_idx] = NAN;
                    a.out_l[ml_idx] = 0.f;
                }
            } else {
                if (lane == 0) {
                    a.out_m[ml_idx] = m_w;
                    a.out_l[ml_idx] = l_w;
                }
                float *v_out = a.out_v + ml_idx * (size_t)D;
#pragma unroll
                for (int k = 0; k < kStepsMax; ++k) {
                    if (k < d_iters) v_out[lane + k * kWarp] = acc[k];
                }
            }
        }
        if (g_base + kWarps < G) __syncthreads();
    }
}

struct MergeCombineArgs {
    const float *drv_m;
    const float *drv_l;
    const float *drv_v;
    const float *ex_m;
    const float *ex_l;
    const float *ex_v;
    const float *sinks;
    const float *proj;
    float *out;
    int *status;
    int head_dim, gqa_group, n_pages, n_splits, exact_splits, head_base, ld, n_kv_head, m_rows;
};

__global__ void derived_k2v1_merge_combine_k(MergeCombineArgs a) {
    const size_t g = (size_t)blockIdx.x;
    const size_t d_tile = (size_t)blockIdx.y;
    const size_t D = (size_t)a.head_dim;
    const size_t G = (size_t)a.gqa_group;
    const size_t H = (a.n_kv_head > 1) ? (size_t)a.n_kv_head : 1u;
    const size_t q_row = (a.m_rows > 1) ? ((size_t)blockIdx.z / H) : 0u;
    const size_t kvh = (a.m_rows > 1) ? ((size_t)blockIdx.z % H) : (size_t)blockIdx.z;
    const size_t S = (size_t)a.n_splits;
    const size_t E = (size_t)a.exact_splits;
    if (kvh >= H || g >= G || d_tile * 32u >= D) return;
    if (a.m_rows > 1) {
        if (q_row >= (size_t)a.m_rows) return;
        const size_t drv_row_ml = (size_t)a.n_pages * H * G * S;
        const size_t ex_row_ml = H * G * E;
        if (a.drv_m != NULL) {
            a.drv_m += q_row * drv_row_ml;
            a.drv_l += q_row * drv_row_ml;
            a.drv_v += q_row * drv_row_ml * D;
        }
        a.ex_m += q_row * ex_row_ml;
        a.ex_l += q_row * ex_row_ml;
        a.ex_v += q_row * ex_row_ml * D;
        if (a.proj != NULL) a.proj += q_row * (size_t)a.ld;
        a.out += q_row * H * G * D;
    }
    const size_t hg = kvh * G + g;
    const size_t drv_parts = (size_t)a.n_pages * S;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const size_t d = d_tile * 32u + (size_t)lane;

    __shared__ float warp_m[kWarps];
    __shared__ float warp_l[kWarps];
    __shared__ float warp_v[kWarps][32];
    __shared__ float s_w[kThreads];
    __shared__ float m_max_s, inv_l_s;

    const float sink_logit = (a.sinks != NULL) ? a.sinks[hg] : -INFINITY;
    const bool has_sink = isfinite(sink_logit);
    int bad = (isnan(sink_logit) || sink_logit == INFINITY) ? 1 : 0;

    const size_t ml_page_gap = (H * G - 1u) * S;
    const size_t v_page_gap = ml_page_gap * D;
    const size_t v_step = (size_t)kWarps * D;
    const size_t ex_ml_base = hg * E;
    const size_t ex_v_base = ex_ml_base * D;

    float m_loc = -INFINITY;
    if (drv_parts > 0u && (size_t)tid < drv_parts) {
        size_t p_cur = (size_t)tid / S;
        size_t s_cur = (size_t)tid - p_cur * S;
        size_t off = ((p_cur * H + kvh) * G + g) * S + s_cur;
        for (size_t idx = (size_t)tid; idx < drv_parts; idx += (size_t)kThreads) {
            const float m = a.drv_m[off];
            const float l = a.drv_l[off];
            if (isnan(m) || isnan(l) || m == INFINITY || !isfinite(l) || l < 0.f ||
                (m == -INFINITY && l > 0.f)) {
                bad = 1;
            } else if (l > 0.f) {
                m_loc = fmaxf(m_loc, m);
            }
            if (idx + (size_t)kThreads < drv_parts) {
                s_cur += (size_t)kThreads;
                off += (size_t)kThreads;
                while (s_cur >= S) {
                    s_cur -= S;
                    off += ml_page_gap;
                }
            }
        }
    }
    if ((size_t)tid < E) {
        const float m = a.ex_m[ex_ml_base + (size_t)tid];
        const float l = a.ex_l[ex_ml_base + (size_t)tid];
        if (isnan(m) || isnan(l) || m == INFINITY || !isfinite(l) || l < 0.f ||
            (m == -INFINITY && l > 0.f)) {
            bad = 1;
        } else if (l > 0.f) {
            m_loc = fmaxf(m_loc, m);
        }
    }
    if (__syncthreads_or(bad)) {
        if (tid == 0) atomicOr(a.status, kStatusInvalidStepState);
        return;
    }

    const float wm = warp_max(m_loc);
    if (lane == 0) warp_m[warp] = wm;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < kWarps) ? warp_m[lane] : -INFINITY;
        v = warp_max(v);
        if (lane == 0) m_max_s = has_sink ? fmaxf(v, sink_logit) : v;
    }
    __syncthreads();
    const float m_max = m_max_s;
    if (!isfinite(m_max)) {
        if (tid == 0) atomicOr(a.status, kStatusInvalidStepState);
        return;
    }

    float l_loc = 0.f;
    if (drv_parts > 0u && (size_t)tid < drv_parts) {
        size_t p_cur = (size_t)tid / S;
        size_t s_cur = (size_t)tid - p_cur * S;
        size_t off = ((p_cur * H + kvh) * G + g) * S + s_cur;
        for (size_t idx = (size_t)tid; idx < drv_parts; idx += (size_t)kThreads) {
            const float l = a.drv_l[off];
            if (l > 0.f) l_loc += l * expf(a.drv_m[off] - m_max);
            if (idx + (size_t)kThreads < drv_parts) {
                s_cur += (size_t)kThreads;
                off += (size_t)kThreads;
                while (s_cur >= S) {
                    s_cur -= S;
                    off += ml_page_gap;
                }
            }
        }
    }
    float w_ex = 0.f;
    if ((size_t)tid < E) {
        const float l = a.ex_l[ex_ml_base + (size_t)tid];
        if (l > 0.f) {
            w_ex = expf(a.ex_m[ex_ml_base + (size_t)tid] - m_max);
            l_loc += l * w_ex;
        }
    }
    const float wl = warp_sum(l_loc);
    if (lane == 0) warp_l[warp] = wl;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < kWarps) ? warp_l[lane] : 0.f;
        v = warp_sum(v);
        if (lane == 0) {
            const float tot = has_sink ? (v + expf(sink_logit - m_max)) : v;
            inv_l_s = (isfinite(tot) && tot > 0.f) ? (1.f / tot) : 0.f;
        }
    }
    __syncthreads();
    const float inv_l = inv_l_s;
    if (!(inv_l > 0.f) || !isfinite(inv_l)) {
        if (tid == 0) atomicOr(a.status, kStatusInvalidStepState);
        return;
    }

    float acc = 0.f;
    if (drv_parts > 0u) {
        size_t w_p = (size_t)tid / S;
        size_t w_s = (size_t)tid - w_p * S;
        size_t w_off = ((w_p * H + kvh) * G + g) * S + w_s;
        for (size_t base = 0u; base < drv_parts; base += (size_t)kThreads) {
            const size_t idx = base + (size_t)tid;
            float w = 0.f;
            if (idx < drv_parts) {
                const float l = a.drv_l[w_off];
                if (l > 0.f) w = expf(a.drv_m[w_off] - m_max);
                if (idx + (size_t)kThreads < drv_parts) {
                    w_s += (size_t)kThreads;
                    w_off += (size_t)kThreads;
                    while (w_s >= S) {
                        w_s -= S;
                        w_off += ml_page_gap;
                    }
                }
            }
            s_w[tid] = w;
            __syncthreads();
            const size_t rem = drv_parts - base;
            const int chunk = (rem < (size_t)kThreads) ? (int)rem : kThreads;
            if (d < D && warp < chunk) {
                size_t p_cur = (base + (size_t)warp) / S;
                size_t s_cur = (base + (size_t)warp) - p_cur * S;
                const float *v_ptr = a.drv_v + (((p_cur * H + kvh) * G + g) * S + s_cur) * D + d;
                for (int k = warp; k < chunk; k += kWarps) {
                    const float w_k = s_w[k];
                    if (w_k > 0.f) {
                        const float v = *v_ptr;
                        if (!isfinite(v)) {
                            bad = 1;
                        } else {
                            acc = __fmaf_rn(v, w_k, acc);
                        }
                    }
                    if (k + kWarps < chunk) {
                        s_cur += kWarps;
                        v_ptr += v_step;
                        while (s_cur >= S) {
                            s_cur -= S;
                            v_ptr += v_page_gap;
                        }
                    }
                }
            }
            __syncthreads();
        }
    }
    s_w[tid] = w_ex;
    __syncthreads();
    if (d < D) {
        const float *ev_ptr = a.ex_v + ex_v_base + d;
        for (int k = warp; k < (int)E; k += kWarps) {
            const float w_k = s_w[k];
            if (w_k > 0.f) {
                const float v = ev_ptr[(size_t)k * D];
                if (!isfinite(v)) {
                    bad = 1;
                } else {
                    acc = __fmaf_rn(v, w_k, acc);
                }
            }
        }
    }
    warp_v[warp][lane] = acc;
    __syncthreads();
    float res = 0.f;
    if (warp == 0 && d < D) {
        float sum = 0.f;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) sum += warp_v[w][lane];
        res = sum * inv_l;
        if (a.proj != NULL) {
            const float gate = a.proj[(size_t)(a.head_base + (int)hg) * (2u * D) + D + d];
            if (!isfinite(gate)) {
                bad = 1;
            } else {
                res *= 1.f / (1.f + expf(-gate));
            }
        }
        if (!isfinite(res)) bad = 1;
    }
    if (__syncthreads_or(bad)) {
        if (tid == 0) atomicOr(a.status, kStatusInvalidStepState);
        return;
    }
    if (warp == 0 && d < D) a.out[hg * D + d] = res;
}

template <bool kExactK2V1, bool kAccumPages = false>
static int launch_gqa_common(const inference_cuda_derived_k2v1_attn_gqa_args *in, int n_kv_head,
                             int m_rows, void *stream, int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (in == NULL || in->q == NULL || in->k_packed == NULL || in->k_inv8 == NULL ||
            in->k_aux == NULL || in->v_packed == NULL || in->v_inv8 == NULL || in->v_aux == NULL ||
            in->out_m == NULL || in->out_l == NULL || in->out_v == NULL || in->status == NULL ||
            !aligned_to(in->q, 4) || !aligned_to(in->k_packed, 4) || !aligned_to(in->k_inv8, 4) ||
            !aligned_to(in->k_aux, 4) || !aligned_to(in->v_packed, 4) ||
            !aligned_to(in->v_inv8, 4) || !aligned_to(in->v_aux, 4) || !aligned_to(in->out_m, 4) ||
            !aligned_to(in->out_l, 4) || !aligned_to(in->out_v, 4) || !aligned_to(in->status, 4)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        if (in->head_dim < kWarp || in->head_dim > kMaxDim || (in->head_dim % kWarp) != 0 ||
            in->rows < 1 || in->k_row_words < 1 || in->v_row_words < 2 || in->n_splits < 1 ||
            in->n_splits > kMaxSplits || in->n_splits > in->rows || in->gqa_group < 1 ||
            in->gqa_group > 16 || (in->tile_g != 2 && in->tile_g != 4 && in->tile_g != 8) ||
            in->n_pages < 1 || in->n_pages > 65535 || n_kv_head < 1 || n_kv_head > 65535 ||
            m_rows < 1 || m_rows > 65535 ||
            (!kAccumPages && (long long)in->n_pages * (long long)n_kv_head > 65535LL) ||
            (in->table_shared != 0 && in->table_shared != 1) ||
            (n_kv_head > 1 && in->table_shared != 0) ||
            (kAccumPages && in->table_shared != 0) ||
            (kExactK2V1 && (in->k_row_words > kWarp || in->v_row_words > kWarp)) ||
            !isfinite(in->scale) || !(in->scale > 0.f)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        const int g_tiles = (in->gqa_group + in->tile_g - 1) / in->tile_g;
        if (kAccumPages && (long long)m_rows * (long long)g_tiles > 65535LL) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        GqaArgs a = {};
        a.q = (const float *)in->q;
        a.k_packed = (const uint32_t *)in->k_packed;
        a.k_inv8 = (const int8_t *)in->k_inv8;
        a.k_aux = (const float *)in->k_aux;
        a.v_packed = (const uint32_t *)in->v_packed;
        a.v_inv8 = (const int8_t *)in->v_inv8;
        a.v_aux = (const float *)in->v_aux;
        a.out_m = (float *)in->out_m;
        a.out_l = (float *)in->out_l;
        a.out_v = (float *)in->out_v;
        a.status = (int *)in->status;
        a.head_dim = in->head_dim;
        a.rows = in->rows;
        a.k_row_words = in->k_row_words;
        a.v_row_words = in->v_row_words;
        a.n_splits = in->n_splits;
        a.gqa_group = in->gqa_group;
        a.n_pages = in->n_pages;
        a.table_shared = in->table_shared;
        a.n_kv_head = n_kv_head;
        a.m_rows = m_rows;
        a.scale = in->scale;
        const dim3 grid(in->n_splits, kAccumPages ? (m_rows * g_tiles) : g_tiles,
                        kAccumPages ? n_kv_head : (in->n_pages * n_kv_head));
        Failure failure;
        const bool evict_first = derived_l2_evict_first_enabled();
        auto launch_gqa = [&](auto ev) {
            constexpr bool kEF = decltype(ev)::value;
            if (in->head_dim <= 128) {
                if (in->tile_g == 2) {
                    derived_k2v1_attn_gqa_k<2, kExactK2V1, kAccumPages, 128, kEF>
                        <<<grid, kThreads, 0, (cudaStream_t)stream>>>(a);
                } else if (in->tile_g == 4) {
                    derived_k2v1_attn_gqa_k<4, kExactK2V1, kAccumPages, 128, kEF>
                        <<<grid, kThreads, 0, (cudaStream_t)stream>>>(a);
                } else {
                    derived_k2v1_attn_gqa_k<8, kExactK2V1, kAccumPages, 128, kEF>
                        <<<grid, kThreads, 0, (cudaStream_t)stream>>>(a);
                }
            } else if (in->tile_g == 2) {
                derived_k2v1_attn_gqa_k<2, kExactK2V1, kAccumPages, kMaxDim, kEF>
                    <<<grid, kThreads, 0, (cudaStream_t)stream>>>(a);
            } else if (in->tile_g == 4) {
                derived_k2v1_attn_gqa_k<4, kExactK2V1, kAccumPages, kMaxDim, kEF>
                    <<<grid, kThreads, 0, (cudaStream_t)stream>>>(a);
            } else {
                derived_k2v1_attn_gqa_k<8, kExactK2V1, kAccumPages, kMaxDim, kEF>
                    <<<grid, kThreads, 0, (cudaStream_t)stream>>>(a);
            }
        };
        if (evict_first) {
            launch_gqa(std::true_type{});
        } else {
            launch_gqa(std::false_type{});
        }
        failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
        report_stage(out_stage, failure.stage);
        return (int)failure.err;
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

template <bool kExactK2V1>
static int launch_gqa_heads_impl(const inference_cuda_derived_k2v1_attn_gqa_heads_args *in,
                                 void *stream, int *out_stage) {
    if (in == NULL || in->pad != 0) {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        return INFERENCE_CUDA_INVALID_ARGUMENT;
    }
    inference_cuda_derived_k2v1_attn_gqa_args base = {
        in->q,           in->k_packed,   in->k_inv8, in->k_aux,   in->v_packed,
        in->v_inv8,      in->v_aux,      in->out_m,  in->out_l,   in->out_v,
        in->status,      in->head_dim,   in->rows,   in->k_row_words, in->v_row_words,
        in->n_splits,    in->gqa_group,  in->tile_g, in->n_pages, in->table_shared,
        in->scale,
    };
    return launch_gqa_common<kExactK2V1, false>(&base, in->n_kv_head, 1, stream, out_stage);
}

template <bool kExactK2V1>
static int launch_prefill_gqa_impl(const inference_cuda_derived_k2v1_prefill_gqa_args *in,
                                   void *stream, int *out_stage) {
    if (in == NULL) {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        return INFERENCE_CUDA_INVALID_ARGUMENT;
    }
    inference_cuda_derived_k2v1_attn_gqa_args base = {
        in->q,           in->k_packed,   in->k_inv8, in->k_aux,   in->v_packed,
        in->v_inv8,      in->v_aux,      in->out_m,  in->out_l,   in->out_v,
        in->status,      in->head_dim,   in->rows,   in->k_row_words, in->v_row_words,
        in->n_splits,    in->gqa_group,  in->tile_g, in->n_pages, 0,
        in->scale,
    };
    return launch_gqa_common<kExactK2V1, true>(&base, in->n_kv_head, in->m_rows, stream, out_stage);
}

extern "C" int inference_cuda_derived_k2v1_attn_gqa_launch(
    const inference_cuda_derived_k2v1_attn_gqa_args *in, void *stream, int *out_stage) {
    return launch_gqa_common<false, false>(in, 1, 1, stream, out_stage);
}

extern "C" int inference_cuda_derived_k2v1_attn_gqa_exact_launch(
    const inference_cuda_derived_k2v1_attn_gqa_args *in, void *stream, int *out_stage) {
    return launch_gqa_common<true, false>(in, 1, 1, stream, out_stage);
}

extern "C" int inference_cuda_derived_k2v1_attn_gqa_heads_launch(
    const inference_cuda_derived_k2v1_attn_gqa_heads_args *in, void *stream, int *out_stage) {
    return launch_gqa_heads_impl<false>(in, stream, out_stage);
}

extern "C" int inference_cuda_derived_k2v1_attn_gqa_heads_exact_launch(
    const inference_cuda_derived_k2v1_attn_gqa_heads_args *in, void *stream, int *out_stage) {
    return launch_gqa_heads_impl<true>(in, stream, out_stage);
}

extern "C" int inference_cuda_derived_k2v1_prefill_gqa_launch(
    const inference_cuda_derived_k2v1_prefill_gqa_args *in, void *stream, int *out_stage) {
    return launch_prefill_gqa_impl<false>(in, stream, out_stage);
}

extern "C" int inference_cuda_derived_k2v1_prefill_gqa_exact_launch(
    const inference_cuda_derived_k2v1_prefill_gqa_args *in, void *stream, int *out_stage) {
    return launch_prefill_gqa_impl<true>(in, stream, out_stage);
}

extern "C" int inference_cuda_derived_k2v1_merge_launch(
    const inference_cuda_derived_k2v1_merge_args *in, void *stream, int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (in == NULL || in->in_m == NULL || in->in_l == NULL || in->in_v == NULL ||
            in->out == NULL || in->status == NULL || !aligned_to(in->in_m, 4) ||
            !aligned_to(in->in_l, 4) || !aligned_to(in->in_v, 4) || !aligned_to(in->out, 4) ||
            !aligned_to(in->status, 4)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        if (in->head_dim < kWarp || in->head_dim > kMaxDim || (in->head_dim % kWarp) != 0 ||
            in->gqa_group < 1 || in->gqa_group > 16 || in->n_pages < 1 || in->n_splits < 1 ||
            isnan(in->sink_logit) || in->sink_logit == INFINITY) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        MergeArgs a = {};
        a.in_m = (const float *)in->in_m;
        a.in_l = (const float *)in->in_l;
        a.in_v = (const float *)in->in_v;
        a.out = (float *)in->out;
        a.status = (int *)in->status;
        a.head_dim = in->head_dim;
        a.gqa_group = in->gqa_group;
        a.n_pages = in->n_pages;
        a.n_splits = in->n_splits;
        a.sink_logit = in->sink_logit;
        const dim3 grid(in->gqa_group, in->head_dim / kWarp);
        Failure failure;
        derived_k2v1_merge_k<<<grid, kThreads, 0, (cudaStream_t)stream>>>(a);
        failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
        report_stage(out_stage, failure.stage);
        return (int)failure.err;
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

static int launch_exact_tail_common(const inference_cuda_derived_exact_tail_ring_args *in,
                                    void *stream, int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (in == NULL || in->q == NULL || in->k_cache == NULL || in->v_cache == NULL ||
            in->out_m == NULL || in->out_l == NULL || in->out_v == NULL || in->status == NULL ||
            !aligned_to(in->q, 4) || !aligned_to(in->k_cache, 2) || !aligned_to(in->v_cache, 2) ||
            !aligned_to(in->out_m, 4) || !aligned_to(in->out_l, 4) || !aligned_to(in->out_v, 4) ||
            !aligned_to(in->status, 4)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        if (in->head_dim < kWarp || in->head_dim > kMaxDim || (in->head_dim % kWarp) != 0 ||
            in->gqa_group < 1 || in->gqa_group > 16 || in->n_kv_head < 1 ||
            in->n_kv_head > 65535 || in->cache_rows < 1 || in->sink_exact < 0 ||
            in->sealed_rows < 0 || in->n_splits < 1 || in->n_splits > kMaxExactSplits ||
            (in->ring_mode != 0 && in->ring_mode != 1) || in->p0 < -1 || in->m_rows < 1 ||
            in->m_rows > 65535 || in->pad != 0 || !isfinite(in->scale) || !(in->scale > 0.f)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        if (in->p0 == -1) {
            if (in->m_rows != 1 || in->kv_len == NULL || !aligned_to(in->kv_len, 4)) {
                return INFERENCE_CUDA_INVALID_ARGUMENT;
            }
        } else {
            if (in->kv_len != NULL) return INFERENCE_CUDA_INVALID_ARGUMENT;
            if ((size_t)in->p0 + (size_t)in->m_rows > 2147483647u) {
                return INFERENCE_CUDA_INVALID_ARGUMENT;
            }
        }
        if ((size_t)in->sink_exact + (size_t)in->sealed_rows > 2147483647u) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        if (in->ring_mode == 0) {
            if (in->sink_k != NULL || in->sink_v != NULL) return INFERENCE_CUDA_INVALID_ARGUMENT;
        } else if (in->sink_exact > 0 && in->sealed_rows > 0) {
            if (in->sink_k == NULL || in->sink_v == NULL || !aligned_to(in->sink_k, 2) ||
                !aligned_to(in->sink_v, 2)) {
                return INFERENCE_CUDA_INVALID_ARGUMENT;
            }
        } else if ((in->sink_k != NULL && !aligned_to(in->sink_k, 2)) ||
                   (in->sink_v != NULL && !aligned_to(in->sink_v, 2)) ||
                   ((in->sink_k == NULL) != (in->sink_v == NULL))) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        ExactTailArgs a = {};
        a.q = (const float *)in->q;
        a.k_cache = (const __half *)in->k_cache;
        a.v_cache = (const __half *)in->v_cache;
        a.sink_k = (const __half *)in->sink_k;
        a.sink_v = (const __half *)in->sink_v;
        a.kv_len = (const int *)in->kv_len;
        a.out_m = (float *)in->out_m;
        a.out_l = (float *)in->out_l;
        a.out_v = (float *)in->out_v;
        a.status = (int *)in->status;
        a.head_dim = in->head_dim;
        a.gqa_group = in->gqa_group;
        a.n_kv_head = in->n_kv_head;
        a.cache_rows = in->cache_rows;
        a.sink_exact = in->sink_exact;
        a.sealed_rows = in->sealed_rows;
        a.n_splits = in->n_splits;
        a.ring_mode = in->ring_mode;
        a.p0 = in->p0;
        a.m_rows = in->m_rows;
        a.scale = in->scale;
        const size_t smem = (size_t)in->gqa_group * (size_t)in->head_dim * sizeof(float) +
                            (size_t)2 * (size_t)kExactTileK * (size_t)in->head_dim * sizeof(__half);
        const dim3 grid(in->n_splits, in->n_kv_head, in->m_rows);
        Failure failure;
        const bool evict_first = derived_l2_evict_first_enabled();
        auto launch_tail = [&](auto ev) {
            constexpr bool kEF = decltype(ev)::value;
            if (in->head_dim <= 128) {
                derived_exact_tail_k<kEF, 128><<<grid, kThreads, smem, (cudaStream_t)stream>>>(a);
            } else {
                derived_exact_tail_k<kEF, kMaxDim><<<grid, kThreads, smem, (cudaStream_t)stream>>>(a);
            }
        };
        if (evict_first) {
            launch_tail(std::true_type{});
        } else {
            launch_tail(std::false_type{});
        }
        failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
        report_stage(out_stage, failure.stage);
        return (int)failure.err;
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

extern "C" int inference_cuda_derived_exact_tail_launch(
    const inference_cuda_derived_exact_tail_args *in, void *stream, int *out_stage) {
    if (in == NULL) {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        return INFERENCE_CUDA_INVALID_ARGUMENT;
    }
    inference_cuda_derived_exact_tail_ring_args r = {
        in->q,           in->k_cache,   in->v_cache,    NULL,          NULL,
        in->kv_len,      in->out_m,     in->out_l,      in->out_v,     in->status,
        in->head_dim,    in->gqa_group, in->n_kv_head,  in->cache_rows,
        in->sink_exact,  in->sealed_rows, in->n_splits, 0,             -1,
        1,               in->scale,     0,
    };
    return launch_exact_tail_common(&r, stream, out_stage);
}

extern "C" int inference_cuda_derived_exact_tail_ring_launch(
    const inference_cuda_derived_exact_tail_ring_args *in, void *stream, int *out_stage) {
    return launch_exact_tail_common(in, stream, out_stage);
}

static int launch_merge_combine_common(const inference_cuda_derived_k2v1_merge_combine_args *in,
                                       int n_kv_head, int m_rows, void *stream, int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (in == NULL || in->ex_m == NULL || in->ex_l == NULL || in->ex_v == NULL ||
            in->out == NULL || in->status == NULL || !aligned_to(in->ex_m, 4) ||
            !aligned_to(in->ex_l, 4) || !aligned_to(in->ex_v, 4) || !aligned_to(in->out, 4) ||
            !aligned_to(in->status, 4)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        if (in->head_dim < kWarp || in->head_dim > kMaxDim || (in->head_dim % kWarp) != 0 ||
            in->gqa_group < 1 || in->gqa_group > 16 || n_kv_head < 1 || n_kv_head > 65535 ||
            m_rows < 1 || m_rows > 65535 ||
            (long long)m_rows * (long long)n_kv_head > 65535LL || in->n_pages < 0 ||
            in->exact_splits < 1 || in->exact_splits > kMaxExactSplits || in->pad != 0) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        if (in->n_pages == 0) {
            if (in->n_splits != 0 || in->drv_m != NULL || in->drv_l != NULL || in->drv_v != NULL) {
                return INFERENCE_CUDA_INVALID_ARGUMENT;
            }
        } else {
            if (in->n_splits < 1 || in->n_splits > kMaxSplits || in->drv_m == NULL ||
                in->drv_l == NULL || in->drv_v == NULL || !aligned_to(in->drv_m, 4) ||
                !aligned_to(in->drv_l, 4) || !aligned_to(in->drv_v, 4)) {
                return INFERENCE_CUDA_INVALID_ARGUMENT;
            }
        }
        if (in->sinks != NULL && !aligned_to(in->sinks, 4)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        if (in->proj != NULL) {
            if (!aligned_to(in->proj, 4) || in->head_base < 0) {
                return INFERENCE_CUDA_INVALID_ARGUMENT;
            }
            const long long need_ld =
                ((long long)in->head_base + (long long)n_kv_head * (long long)in->gqa_group) * 2LL *
                (long long)in->head_dim;
            if ((long long)in->ld < need_ld) {
                return INFERENCE_CUDA_INVALID_ARGUMENT;
            }
        }
        MergeCombineArgs a = {};
        a.drv_m = (const float *)in->drv_m;
        a.drv_l = (const float *)in->drv_l;
        a.drv_v = (const float *)in->drv_v;
        a.ex_m = (const float *)in->ex_m;
        a.ex_l = (const float *)in->ex_l;
        a.ex_v = (const float *)in->ex_v;
        a.sinks = (const float *)in->sinks;
        a.proj = (const float *)in->proj;
        a.out = (float *)in->out;
        a.status = (int *)in->status;
        a.head_dim = in->head_dim;
        a.gqa_group = in->gqa_group;
        a.n_pages = in->n_pages;
        a.n_splits = in->n_splits;
        a.exact_splits = in->exact_splits;
        a.head_base = in->head_base;
        a.ld = in->ld;
        a.n_kv_head = n_kv_head;
        a.m_rows = m_rows;
        const dim3 grid(in->gqa_group, in->head_dim / kWarp, m_rows * n_kv_head);
        Failure failure;
        derived_k2v1_merge_combine_k<<<grid, kThreads, 0, (cudaStream_t)stream>>>(a);
        failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
        report_stage(out_stage, failure.stage);
        return (int)failure.err;
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

extern "C" int inference_cuda_derived_k2v1_merge_combine_launch(
    const inference_cuda_derived_k2v1_merge_combine_args *in, void *stream, int *out_stage) {
    return launch_merge_combine_common(in, 1, 1, stream, out_stage);
}

extern "C" int inference_cuda_derived_k2v1_merge_combine_heads_launch(
    const inference_cuda_derived_k2v1_merge_combine_heads_args *in, void *stream, int *out_stage) {
    if (in == NULL || in->pad0 != 0 || in->pad1 != 0) {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        return INFERENCE_CUDA_INVALID_ARGUMENT;
    }
    inference_cuda_derived_k2v1_merge_combine_args base = {
        in->drv_m,        in->drv_l,      in->drv_v,     in->ex_m,   in->ex_l,
        in->ex_v,         in->sinks,      in->proj,      in->out,    in->status,
        in->head_dim,     in->gqa_group,  in->n_pages,   in->n_splits,
        in->exact_splits, in->head_base,  in->ld,        0,
    };
    return launch_merge_combine_common(&base, in->n_kv_head, 1, stream, out_stage);
}

extern "C" int inference_cuda_derived_k2v1_merge_combine_rows_launch(
    const inference_cuda_derived_k2v1_merge_combine_rows_args *in, void *stream, int *out_stage) {
    if (in == NULL || in->pad != 0) {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        return INFERENCE_CUDA_INVALID_ARGUMENT;
    }
    inference_cuda_derived_k2v1_merge_combine_args base = {
        in->drv_m,        in->drv_l,      in->drv_v,     in->ex_m,   in->ex_l,
        in->ex_v,         in->sinks,      in->proj,      in->out,    in->status,
        in->head_dim,     in->gqa_group,  in->n_pages,   in->n_splits,
        in->exact_splits, in->head_base,  in->ld,        0,
    };
    return launch_merge_combine_common(&base, in->n_kv_head, in->m_rows, stream, out_stage);
}

namespace {

struct QGramArgs {
    const float *q;
    double *q_gram;
    int *status;
    int n_rows, sample_cap, n_kv_head, gqa_group, head_dim, zero_first;
};

/* Deterministic tiled f64 symmetric upper-triangle accumulator for causal Q^T Q.
 * Zero atomics on q_gram; one 16x16 CTA per (upper-tri tile, kv_head). */
__global__ void derived_q_gram_accum_k(QGramArgs a) {
    const int kvh = (int)blockIdx.y;
    const int hd = a.head_dim;
    const int n_tiles = hd / 16;
    int rem = (int)blockIdx.x;
    int ti = 0;
    while (ti < n_tiles && rem >= n_tiles - ti) {
        rem -= (n_tiles - ti);
        ++ti;
    }
    const int tj = ti + rem;
    const int tid = (int)threadIdx.x;
    const int ty = tid >> 4;
    const int tx = tid & 15;
    const int i = ti * 16 + ty;
    const int j = tj * 16 + tx;
    const int samples =
        (a.sample_cap == 0) ? a.n_rows : (a.n_rows < a.sample_cap ? a.n_rows : a.sample_cap);
    const long long total_pairs = (long long)samples * (long long)a.gqa_group;
    const size_t hq = (size_t)a.n_kv_head * (size_t)a.gqa_group;

    __shared__ float si[8][16];
    __shared__ float sj[8][16];
    double acc = 0.0;
    int bad = 0;

    const int is_j = tid >> 7;
    const int p = (tid >> 4) & 7;
    const int col = tid & 15;
    const int load_dim = (is_j ? tj : ti) * 16 + col;

    for (long long base = 0; base < total_pairs; base += 8) {
        const int cnt = (int)((total_pairs - base) < 8 ? (total_pairs - base) : 8);
        if (p < cnt) {
            const long long idx = base + p;
            const long long s = idx / a.gqa_group;
            const int g = (int)(idx - s * a.gqa_group);
            const int r = (samples == 1)
                              ? (a.n_rows - 1)
                              : (int)((s * (long long)(a.n_rows - 1)) / (long long)(samples - 1));
            const size_t q_off =
                ((size_t)r * hq + (size_t)kvh * (size_t)a.gqa_group + (size_t)g) * (size_t)hd +
                (size_t)load_dim;
            const float v = a.q[q_off];
            if (!isfinite(v)) bad = 1;
            if (is_j)
                sj[p][col] = v;
            else
                si[p][col] = v;
        }
        __syncthreads();
        for (int k = 0; k < cnt; ++k) {
            acc += (double)si[k][ty] * (double)sj[k][tx];
        }
        __syncthreads();
    }
    if (__syncthreads_or(bad)) {
        if (tid == 0) atomicOr(a.status, kStatusInvalidStepState);
        return;
    }
    if (i <= j) {
        const size_t tri_len = (size_t)hd * (size_t)(hd + 1) / 2;
        const size_t tri_idx =
            (size_t)i * (size_t)(2 * hd - i + 1) / 2 + (size_t)(j - i);
        const size_t out_off = (size_t)kvh * tri_len + tri_idx;
        if (a.zero_first) {
            a.q_gram[out_off] = acc;
        } else {
            a.q_gram[out_off] += acc;
        }
    }
}

}  // namespace

extern "C" int inference_cuda_derived_q_gram_launch(
    const inference_cuda_derived_q_gram_args *in, void *stream, int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (in == NULL || in->q == NULL || in->q_gram == NULL || in->status == NULL ||
            !aligned_to(in->q, 4) || !aligned_to(in->q_gram, 8) || !aligned_to(in->status, 4)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        if (in->n_rows < 1 || in->sample_cap < 0 || in->sample_cap > 256 || in->n_kv_head < 1 ||
            in->n_kv_head > 65535 || in->gqa_group < 1 || in->gqa_group > 16 ||
            in->head_dim < kWarp || in->head_dim > kMaxDim || (in->head_dim % kWarp) != 0 ||
            (in->zero_first != 0 && in->zero_first != 1)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        const int n_tiles = in->head_dim / 16;
        const int total_tiles = n_tiles * (n_tiles + 1) / 2;
        QGramArgs a = {};
        a.q = (const float *)in->q;
        a.q_gram = (double *)in->q_gram;
        a.status = (int *)in->status;
        a.n_rows = in->n_rows;
        a.sample_cap = in->sample_cap;
        a.n_kv_head = in->n_kv_head;
        a.gqa_group = in->gqa_group;
        a.head_dim = in->head_dim;
        a.zero_first = in->zero_first;
        const dim3 grid(total_tiles, in->n_kv_head);
        Failure failure;
        derived_q_gram_accum_k<<<grid, 256, 0, (cudaStream_t)stream>>>(a);
        failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
        report_stage(out_stage, failure.stage);
        return (int)failure.err;
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

namespace {

struct KvMuArgs {
    const __half *kv_cache;
    double *mu_out;
    int *status;
    int first_row, n_rows, cache_rows, n_kv_head, head_dim, ring_mode;
};

struct KvCovArgs {
    const __half *kv_cache;
    const double *mu;
    double *cov_out;
    int *status;
    int first_row, n_rows, cache_rows, n_kv_head, head_dim, ring_mode;
};

struct VShapeArgs {
    const __half *v_cache;
    const float *mu;
    const float *fwd;
    const float *gain_den;
    double *shape_sq_out;
    int *status;
    int first_row, n_rows, cache_rows, n_kv_head, head_dim, n_splits, ring_mode;
};

struct KvPackArgs {
    const __half *kv_cache;
    const float *mu;
    const float *fwd;
    const float *step;
    const uint8_t *bits;
    const uint16_t *perm;
    const float *gain_den;
    uint32_t *out_packed;
    int *status;
    int first_row, n_rows, cache_rows, n_kv_head, head_dim, row_words, is_v, ring_mode;
};

__device__ __forceinline__ size_t ring_abs_row(int first_row, int r, int cache_rows,
                                               int ring_mode) {
    const long long abs_r = (long long)first_row + (long long)r;
    return (size_t)(ring_mode ? (abs_r % (long long)cache_rows) : abs_r);
}

/* Deterministic f64 mean reduction across [first_row..first_row+n_rows) for each (kv_head, d). */
__global__ void derived_kv_mu_k(KvMuArgs a) {
    const int kvh = (int)blockIdx.y;
    const int d = (int)blockIdx.x * 32 + ((int)threadIdx.x & 31);
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const size_t stride = (size_t)a.n_kv_head * (size_t)a.head_dim;
    const size_t col_off = (size_t)kvh * (size_t)a.head_dim + (size_t)d;
    double sum = 0.0;
    int bad = 0;
    for (int r = warp; r < a.n_rows; r += 8) {
        const size_t row = ring_abs_row(a.first_row, r, a.cache_rows, a.ring_mode);
        const float v = __half2float(a.kv_cache[row * stride + col_off]);
        if (!isfinite(v)) bad = 1;
        sum += (double)v;
    }
    __shared__ double sm[8][32];
    sm[warp][lane] = sum;
    if (__syncthreads_or(bad)) {
        if (threadIdx.x == 0) atomicOr(a.status, kStatusInvalidStepState);
        return;
    }
    if (warp == 0) {
        double total = 0.0;
#pragma unroll
        for (int w = 0; w < 8; ++w) total += sm[w][lane];
        a.mu_out[(size_t)kvh * (size_t)a.head_dim + (size_t)d] = total / (double)a.n_rows;
    }
}

__device__ __forceinline__ void df_two_sum(float a, float b, float &s, float &e) {
    s = __fadd_rn(a, b);
    const float bb = __fsub_rn(s, a);
    e = __fadd_rn(__fsub_rn(a, __fsub_rn(s, bb)), __fsub_rn(b, bb));
}

__device__ __forceinline__ float2 df_center(float fv, float mh, float ml) {
    float s, e, s2, e2;
    df_two_sum(fv, -mh, s, e);
    df_two_sum(s, -ml, s2, e2);
    return make_float2(s2, __fadd_rn(e, e2));
}

__device__ __forceinline__ void df_mac(float2 a, float2 b, float &acc_hi, float &acc_lo) {
    const float p = __fmul_rn(a.x, b.x);
    const float pe = fmaf(a.x, b.x, -p);
    const float e = fmaf(a.x, b.y, fmaf(a.y, b.x, pe));
    float s, te;
    df_two_sum(acc_hi, p, s, te);
    acc_lo = __fadd_rn(acc_lo, __fadd_rn(te, e));
    acc_hi = s;
}

/* Deterministic 32x16 tiled double-float centered upper-triangle covariance
 * sum((x - mu)(x - mu)^T), zero atomics, pure-f32 inner loop with per-32-row f64 flush.
 * Matches kvq_codec::fit covariance definition without E[xx^T] - mu*mu^T cancellation.
 * Caller guarantees head_dim >= 32 and (head_dim % 32) == 0. */
__global__ void derived_kv_cov_k(KvCovArgs a) {
    constexpr int kTile = 32;
    const int kvh = (int)blockIdx.y;
    const int hd = a.head_dim;
    const int n_ti = hd / 32;
    const int n_tj = hd / 16;
    int rem = (int)blockIdx.x;
    int ti = 0;
    while (ti < n_ti) {
        const int span = n_tj - 2 * ti;
        if (rem < span) break;
        rem -= span;
        ++ti;
    }
    const int tj = 2 * ti + rem;
    const int tid = (int)threadIdx.x;
    const int ty = tid >> 4;
    const int tx = tid & 15;
    const size_t stride = (size_t)a.n_kv_head * (size_t)hd;
    const size_t mu_base = (size_t)kvh * (size_t)hd;

    __shared__ float2 sm_mi[32];
    __shared__ float2 sm_mj[16];
    __shared__ float2 si[kTile][32];
    __shared__ float2 sj[kTile][16];
    int bad = 0;
    if (tid < 32) {
        const double m = a.mu[mu_base + (size_t)(ti * 32 + tid)];
        if (!isfinite(m)) bad = 1;
        const float mh = (float)m;
        sm_mi[tid] = make_float2(mh, (float)(m - (double)mh));
    } else if (tid < 48) {
        const int c = tid - 32;
        const double m = a.mu[mu_base + (size_t)(tj * 16 + c)];
        if (!isfinite(m)) bad = 1;
        const float mh = (float)m;
        sm_mj[c] = make_float2(mh, (float)(m - (double)mh));
    }
    if (__syncthreads_or(bad)) {
        if (tid == 0) atomicOr(a.status, kStatusInvalidStepState);
        return;
    }

    const int coli = tid & 31;
    const int pi0 = tid >> 5;
    const int ldi = ti * 32 + coli;
    const int is_j = tid >= 128;
    const int pj0 = (tid - 128) >> 4;
    const int colj = tid & 15;
    const int ldj = tj * 16 + colj;
    const float2 mi = sm_mi[coli];
    const float2 mj = is_j ? sm_mj[colj] : make_float2(0.f, 0.f);
    double d0 = 0.0;
    double d1 = 0.0;

    for (int base = 0; base < a.n_rows; base += kTile) {
        const int cnt = (a.n_rows - base) < kTile ? (a.n_rows - base) : kTile;
        for (int p = pi0; p < cnt; p += 8) {
            const size_t row = ring_abs_row(a.first_row, base + p, a.cache_rows, a.ring_mode);
            const float fv = __half2float(a.kv_cache[row * stride + mu_base + (size_t)ldi]);
            if (!isfinite(fv)) bad = 1;
            si[p][coli] = df_center(fv, mi.x, mi.y);
        }
        if (is_j) {
            for (int p = pj0; p < cnt; p += 8) {
                const size_t row = ring_abs_row(a.first_row, base + p, a.cache_rows, a.ring_mode);
                const float fv = __half2float(a.kv_cache[row * stride + mu_base + (size_t)ldj]);
                if (!isfinite(fv)) bad = 1;
                sj[p][colj] = df_center(fv, mj.x, mj.y);
            }
        }
        __syncthreads();
        float h0 = 0.f, l0 = 0.f;
        float h1 = 0.f, l1 = 0.f;
        if (cnt == kTile) {
#pragma unroll 8
            for (int k = 0; k < kTile; ++k) {
                const float2 jv = sj[k][tx];
                df_mac(si[k][ty], jv, h0, l0);
                df_mac(si[k][ty + 16], jv, h1, l1);
            }
        } else {
            for (int k = 0; k < cnt; ++k) {
                const float2 jv = sj[k][tx];
                df_mac(si[k][ty], jv, h0, l0);
                df_mac(si[k][ty + 16], jv, h1, l1);
            }
        }
        d0 += (double)h0 + (double)l0;
        d1 += (double)h1 + (double)l1;
        __syncthreads();
    }
    if (__syncthreads_or(bad)) {
        if (tid == 0) atomicOr(a.status, kStatusInvalidStepState);
        return;
    }
    const int i0 = ti * 32 + ty;
    const int i1 = i0 + 16;
    const int j = tj * 16 + tx;
    const size_t tri_len = (size_t)hd * (size_t)(hd + 1) / 2;
    double *cov_head = a.cov_out + (size_t)kvh * tri_len;
    if (i0 <= j) {
        const size_t tri_idx = (size_t)i0 * (size_t)(2 * hd - i0 + 1) / 2 + (size_t)(j - i0);
        cov_head[tri_idx] = d0;
    }
    if (i1 <= j) {
        const size_t tri_idx = (size_t)i1 * (size_t)(2 * hd - i1 + 1) / 2 + (size_t)(j - i1);
        cov_head[tri_idx] = d1;
    }
}

/* Deterministic 8-row-tiled split-row accumulator for V gain-normalized shape variance
 * sum_r (y_r[c]/g_r)^2. Reuses each global fwd_h[i, tid] load across 8 rows (bitwise exact). */
__global__ void derived_v_shape_sigma_k(VShapeArgs a) {
    constexpr int kTile = 8;
    const int kvh = (int)blockIdx.y;
    const int split = (int)blockIdx.x;
    const int hd = a.head_dim;
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const float gden = a.gain_den[kvh];
    if (!(gden > 0.f) || !isfinite(gden)) {
        if (tid == 0) atomicOr(a.status, kStatusInvalidStepState);
        return;
    }
    const int chunk = (a.n_rows + a.n_splits - 1) / a.n_splits;
    const int r_lo = split * chunk;
    const int r_hi = min(a.n_rows, r_lo + chunk);
    const size_t stride = (size_t)a.n_kv_head * (size_t)hd;
    const size_t h_off = (size_t)kvh * (size_t)hd;
    const float *mu_h = a.mu + h_off;
    const float *fwd_h = a.fwd + h_off * (size_t)hd;
    const float mu_d = (tid < hd) ? mu_h[tid] : 0.f;

    __shared__ float sm_xc[kTile][kMaxDim];
    __shared__ double sm_ss[kTile][8];
    __shared__ double sm_g[kTile];
    double acc = 0.0;
    int bad = (tid < hd && !isfinite(mu_d)) ? 1 : 0;

    for (int rb = r_lo; rb < r_hi; rb += kTile) {
        const int cnt = min(kTile, r_hi - rb);
        for (int t = 0; t < cnt; ++t) {
            if (tid < hd) {
                const size_t row = ring_abs_row(a.first_row, rb + t, a.cache_rows, a.ring_mode);
                const float xv = __half2float(a.v_cache[row * stride + h_off + (size_t)tid]);
                if (!isfinite(xv)) bad = 1;
                sm_xc[t][tid] = xv - mu_d;
            }
        }
        __syncthreads();
        float yc[kTile];
#pragma unroll
        for (int t = 0; t < kTile; ++t) yc[t] = 0.f;
        if (tid < hd) {
            if (cnt == kTile) {
                for (int i = 0; i < hd; ++i) {
                    const float w = fwd_h[(size_t)i * (size_t)hd + (size_t)tid];
#pragma unroll
                    for (int t = 0; t < kTile; ++t) {
                        yc[t] += sm_xc[t][i] * w;
                    }
                }
            } else {
                for (int i = 0; i < hd; ++i) {
                    const float w = fwd_h[(size_t)i * (size_t)hd + (size_t)tid];
#pragma unroll
                    for (int t = 0; t < kTile; ++t) {
                        if (t < cnt) yc[t] += sm_xc[t][i] * w;
                    }
                }
            }
            for (int t = 0; t < cnt; ++t) {
                if (!isfinite(yc[t])) bad = 1;
            }
        }
        for (int t = 0; t < cnt; ++t) {
            double part = (tid < hd) ? ((double)yc[t] * (double)yc[t]) : 0.0;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) part += __shfl_down_sync(0xffffffffu, part, off);
            if (lane == 0) sm_ss[t][warp] = part;
        }
        __syncthreads();
        if (tid < cnt) {
            double ss = 0.0;
#pragma unroll
            for (int w = 0; w < 8; ++w) ss += sm_ss[tid][w];
            const float g = (float)sqrt(ss / (double)gden) + 1e-8f;
            if (!(g > 0.f) || !isfinite(g)) bad = 1;
            sm_g[tid] = (double)g;
        }
        __syncthreads();
        if (tid < hd) {
            for (int t = 0; t < cnt; ++t) {
                if (sm_g[t] > 0.0) {
                    const float ys = yc[t] / (float)sm_g[t];
                    if (!isfinite(ys)) bad = 1;
                    acc += (double)ys * (double)ys;
                }
            }
        }
        __syncthreads();
    }
    if (__syncthreads_or(bad)) {
        if (tid == 0) atomicOr(a.status, kStatusInvalidStepState);
        return;
    }
    if (tid < hd) {
        a.shape_sq_out[((size_t)kvh * (size_t)a.n_splits + (size_t)split) * (size_t)hd + (size_t)tid] = acc;
    }
}

/* Transforms, quantizes, and bit-packs FP16 K/V rows directly into device u32 code words,
 * eliminating the packed-code H2D upload and host KV mirror. Matches kvq_codec::{encode,pack_rows}.
 * Processes kKvPackTileRows rows per block so each coalesced fwd_h load is reused 16x across rows
 * while metadata validation and bit-packing execute once per tile / in parallel via smem. */
constexpr int kKvPackTileRows = 16;

template <int kDimMax, int kBlockThreads>
__device__ __forceinline__ void derived_kv_encode_pack_impl(KvPackArgs a) {
    constexpr int kPackWarps = kBlockThreads / kWarp;
    constexpr int kMaxDataWords = (kDimMax * 8 + 31) / 32;
    const int r_base = (int)blockIdx.x * kKvPackTileRows;
    const int kvh = (int)blockIdx.y;
    const int hd = a.head_dim;
    const int tid = (int)threadIdx.x;
    const int r_cnt = min(kKvPackTileRows, a.n_rows - r_base);
    if (r_cnt <= 0) return;

    const size_t stride = (size_t)a.n_kv_head * (size_t)hd;
    const size_t h_off = (size_t)kvh * (size_t)hd;
    const float *mu_h = a.mu + h_off;
    const float *fwd_h = a.fwd + h_off * (size_t)hd;
    const float *step_h = a.step + h_off;
    const uint8_t *bits_h = a.bits + h_off;
    const uint16_t *perm_h = a.perm + h_off;

    __shared__ float sm_xc[kKvPackTileRows * kDimMax];
    __shared__ double sm_ss[kKvPackTileRows * kPackWarps];
    __shared__ float sm_g[kKvPackTileRows];
    __shared__ float sm_mu[kDimMax];
    __shared__ float sm_step[kDimMax];
    __shared__ uint8_t sm_bits[kDimMax];
    __shared__ uint16_t sm_perm[kDimMax];
    __shared__ uint32_t sm_off[kDimMax];
    __shared__ signed char sm_code[kDimMax];
    __shared__ uint32_t sm_out[kMaxDataWords];
    __shared__ int sm_fast_b4;
    int bad = 0;

    if (tid < hd) {
        const float mu_d = mu_h[tid];
        const uint8_t b = bits_h[tid];
        const uint16_t pc = perm_h[tid];
        sm_mu[tid] = mu_d;
        sm_bits[tid] = b;
        sm_perm[tid] = pc;
        if (!isfinite(mu_d) || b > 8u) {
            bad = 1;
            sm_step[tid] = 0.f;
        } else if (b > 0u) {
            const float st = step_h[tid];
            if (!(st > 0.f) || !isfinite(st)) bad = 1;
            sm_step[tid] = st;
        } else {
            sm_step[tid] = 0.f;
        }
    }
    float gden = 0.f;
    if (a.is_v) {
        gden = a.gain_den[kvh];
        if (!(gden > 0.f) || !isfinite(gden)) bad = 1;
    }
    if (__syncthreads_or(bad)) {
        if (tid == 0) atomicOr(a.status, kStatusInvalidStepState);
        return;
    }

    if (tid == 0) {
        uint32_t o = 0u;
        int fast_b4 = ((hd & 7) == 0) ? 1 : 0;
        for (int idx = 0; idx < hd; ++idx) {
            const int pc = (int)sm_perm[idx];
            if (pc < 0 || pc >= hd) {
                bad = 1;
                break;
            }
            const int b = (int)sm_bits[pc];
            if (b < 0 || b > 8) {
                bad = 1;
                break;
            }
            if (b != 4 || pc != idx) fast_b4 = 0;
            sm_off[idx] = o;
            o += (uint32_t)b;
        }
        const int need_words = (int)((o + 31u) / 32u) + a.is_v;
        if (need_words > a.row_words) bad = 1;
        sm_fast_b4 = fast_b4;
    }
    if (tid < hd) {
        const float mu_d = sm_mu[tid];
        for (int rr = 0; rr < r_cnt; ++rr) {
            const size_t row = ring_abs_row(a.first_row, r_base + rr, a.cache_rows, a.ring_mode);
            const float xv = __half2float(a.kv_cache[row * stride + h_off + (size_t)tid]);
            if (!isfinite(xv)) bad = 1;
            sm_xc[rr * kDimMax + tid] = xv - mu_d;
        }
    }
    if (__syncthreads_or(bad)) {
        if (tid == 0) atomicOr(a.status, kStatusInvalidStepState);
        return;
    }

    float yc[kKvPackTileRows];
#pragma unroll
    for (int rr = 0; rr < kKvPackTileRows; ++rr) yc[rr] = 0.f;
    if (tid < hd) {
        const float *fw_ptr = fwd_h + (size_t)tid;
        if (r_cnt == kKvPackTileRows) {
            for (int i = 0; i < hd; ++i) {
                const float fw = fw_ptr[(size_t)i * (size_t)hd];
#pragma unroll
                for (int rr = 0; rr < kKvPackTileRows; ++rr) {
                    yc[rr] = fmaf(sm_xc[rr * kDimMax + i], fw, yc[rr]);
                }
            }
        } else {
            for (int i = 0; i < hd; ++i) {
                const float fw = fw_ptr[(size_t)i * (size_t)hd];
#pragma unroll
                for (int rr = 0; rr < kKvPackTileRows; ++rr) {
                    if (rr < r_cnt) yc[rr] = fmaf(sm_xc[rr * kDimMax + i], fw, yc[rr]);
                }
            }
        }
#pragma unroll
        for (int rr = 0; rr < kKvPackTileRows; ++rr) {
            if (rr < r_cnt && !isfinite(yc[rr])) bad = 1;
        }
    }

    if (a.is_v) {
        const int lane = tid & 31;
        const int warp = tid >> 5;
#pragma unroll
        for (int rr = 0; rr < kKvPackTileRows; ++rr) {
            if (rr < r_cnt) {
                double part = (tid < hd) ? ((double)yc[rr] * (double)yc[rr]) : 0.0;
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) part += __shfl_down_sync(0xffffffffu, part, off);
                if (lane == 0) sm_ss[rr * kPackWarps + warp] = part;
            }
        }
        __syncthreads();
        if (tid < r_cnt) {
            double ss = 0.0;
#pragma unroll
            for (int w = 0; w < kPackWarps; ++w) ss += sm_ss[tid * kPackWarps + w];
            const float g =
                (gden > 0.f && isfinite(gden)) ? ((float)sqrt(ss / (double)gden) + 1e-8f) : 0.f;
            if (!(g > 0.f) || !isfinite(g)) bad = 1;
            sm_g[tid] = g;
        }
    }
    if (__syncthreads_or(bad)) {
        if (tid == 0) atomicOr(a.status, kStatusInvalidStepState);
        return;
    }

    const int fast_b4 = sm_fast_b4;
    const int write_words = a.is_v ? (a.row_words - 1) : a.row_words;
    const int data_words = (write_words < kMaxDataWords) ? write_words : kMaxDataWords;
    for (int rr = 0; rr < r_cnt; ++rr) {
        if (rr > 0) __syncthreads();
        if (tid < hd) {
            const uint8_t b = sm_bits[tid];
            if (b == 0u) {
                sm_code[tid] = 0;
            } else {
                float y_rr = 0.f;
#pragma unroll
                for (int k = 0; k < kKvPackTileRows; ++k) {
                    if (k == rr) y_rr = yc[k];
                }
                const float y = a.is_v ? (y_rr / sm_g[rr]) : y_rr;
                const float half_rng = (float)(1u << (b - 1u));
                float q = floorf(y / sm_step[tid]);
                if (q < -half_rng) q = -half_rng;
                if (q > half_rng - 1.f) q = half_rng - 1.f;
                sm_code[tid] = (signed char)(int)q;
            }
        }
        __syncthreads();
        uint32_t *out_row =
            a.out_packed + ((size_t)kvh * (size_t)a.n_rows + (size_t)(r_base + rr)) * (size_t)a.row_words;
        if (fast_b4 != 0) {
            const int n_b4_words = hd >> 3;
            if (tid < n_b4_words) {
                const int base = tid << 3;
                uint32_t packed = 0u;
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const uint32_t u = ((uint32_t)((int)sm_code[base + k] + 8)) & 0xfu;
                    packed |= u << (k << 2);
                }
                out_row[tid] = packed;
            }
            for (int w = n_b4_words + tid; w < write_words; w += kBlockThreads) out_row[w] = 0u;
        } else {
            if (tid < data_words) sm_out[tid] = 0u;
            __syncthreads();
            if (tid < hd) {
                const int pc = (int)sm_perm[tid];
                const int b = (int)sm_bits[pc];
                if (b != 0) {
                    const uint32_t o = sm_off[tid];
                    const uint32_t u =
                        ((uint32_t)((int)sm_code[pc] + (1 << (b - 1)))) & ((1u << b) - 1u);
                    const uint32_t word = o >> 5;
                    const uint32_t shift = o & 31u;
                    atomicOr(&sm_out[word], u << shift);
                    if (shift + (uint32_t)b > 32u) {
                        atomicOr(&sm_out[word + 1u], u >> (32u - shift));
                    }
                }
            }
            __syncthreads();
            for (int w = tid; w < write_words; w += kBlockThreads) {
                out_row[w] = (w < data_words) ? sm_out[w] : 0u;
            }
        }
        if (a.is_v && tid == 0) {
            out_row[a.row_words - 1] = (uint32_t)__half_as_ushort(__float2half_rn(sm_g[rr]));
        }
    }
}

__global__ __launch_bounds__(256) void derived_kv_encode_pack_k(KvPackArgs a) {
    derived_kv_encode_pack_impl<kMaxDim, 256>(a);
}

__global__ __launch_bounds__(128) void derived_kv_encode_pack_d128_k(KvPackArgs a) {
    derived_kv_encode_pack_impl<128, 128>(a);
}

}  // namespace

extern "C" int inference_cuda_derived_kv_mu_launch(
    const inference_cuda_derived_kv_mu_args *in, void *stream, int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (in == NULL || in->kv_cache == NULL || in->mu_out == NULL || in->status == NULL ||
            !aligned_to(in->kv_cache, 2) || !aligned_to(in->mu_out, 8) ||
            !aligned_to(in->status, 4)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        if (in->first_row < 0 || in->n_rows < 1 || in->cache_rows < 1 ||
            (in->ring_mode != 0 && in->ring_mode != 1) ||
            (in->ring_mode == 0 &&
             (long long)in->first_row + (long long)in->n_rows > (long long)in->cache_rows) ||
            (in->ring_mode == 1 && in->n_rows > in->cache_rows) ||
            in->n_kv_head < 1 || in->n_kv_head > 65535 || in->head_dim < kWarp ||
            in->head_dim > kMaxDim || (in->head_dim % kWarp) != 0) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        KvMuArgs a = {};
        a.kv_cache = (const __half *)in->kv_cache;
        a.mu_out = (double *)in->mu_out;
        a.status = (int *)in->status;
        a.first_row = in->first_row;
        a.n_rows = in->n_rows;
        a.cache_rows = in->cache_rows;
        a.n_kv_head = in->n_kv_head;
        a.head_dim = in->head_dim;
        a.ring_mode = in->ring_mode;
        const dim3 grid(in->head_dim / 32, in->n_kv_head);
        Failure failure;
        derived_kv_mu_k<<<grid, 256, 0, (cudaStream_t)stream>>>(a);
        failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
        report_stage(out_stage, failure.stage);
        return (int)failure.err;
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

extern "C" int inference_cuda_derived_kv_cov_launch(
    const inference_cuda_derived_kv_cov_args *in, void *stream, int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (in == NULL || in->kv_cache == NULL || in->mu == NULL || in->cov_out == NULL ||
            in->status == NULL || !aligned_to(in->kv_cache, 2) || !aligned_to(in->mu, 8) ||
            !aligned_to(in->cov_out, 8) || !aligned_to(in->status, 4)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        if (in->first_row < 0 || in->n_rows < 1 || in->cache_rows < 1 ||
            (in->ring_mode != 0 && in->ring_mode != 1) ||
            (in->ring_mode == 0 &&
             (long long)in->first_row + (long long)in->n_rows > (long long)in->cache_rows) ||
            (in->ring_mode == 1 && in->n_rows > in->cache_rows) ||
            in->n_kv_head < 1 || in->n_kv_head > 65535 || in->head_dim < kWarp ||
            in->head_dim > kMaxDim || (in->head_dim % kWarp) != 0) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        const int n_ti = in->head_dim / 32;
        const int total_tiles = n_ti * (n_ti + 1);
        KvCovArgs a = {};
        a.kv_cache = (const __half *)in->kv_cache;
        a.mu = (const double *)in->mu;
        a.cov_out = (double *)in->cov_out;
        a.status = (int *)in->status;
        a.first_row = in->first_row;
        a.n_rows = in->n_rows;
        a.cache_rows = in->cache_rows;
        a.n_kv_head = in->n_kv_head;
        a.head_dim = in->head_dim;
        a.ring_mode = in->ring_mode;
        const dim3 grid(total_tiles, in->n_kv_head);
        Failure failure;
        derived_kv_cov_k<<<grid, 256, 0, (cudaStream_t)stream>>>(a);
        failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
        report_stage(out_stage, failure.stage);
        return (int)failure.err;
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

extern "C" int inference_cuda_derived_v_shape_launch(
    const inference_cuda_derived_v_shape_args *in, void *stream, int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (in == NULL || in->v_cache == NULL || in->mu == NULL || in->fwd == NULL ||
            in->gain_den == NULL || in->shape_sq_out == NULL || in->status == NULL ||
            !aligned_to(in->v_cache, 2) || !aligned_to(in->mu, 4) || !aligned_to(in->fwd, 4) ||
            !aligned_to(in->gain_den, 4) || !aligned_to(in->shape_sq_out, 8) ||
            !aligned_to(in->status, 4)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        if (in->first_row < 0 || in->n_rows < 1 || in->cache_rows < 1 ||
            (in->ring_mode != 0 && in->ring_mode != 1) ||
            (in->ring_mode == 0 &&
             (long long)in->first_row + (long long)in->n_rows > (long long)in->cache_rows) ||
            (in->ring_mode == 1 && in->n_rows > in->cache_rows) ||
            in->n_kv_head < 1 || in->n_kv_head > 65535 || in->head_dim < kWarp ||
            in->head_dim > kMaxDim || (in->head_dim % kWarp) != 0 || in->n_splits < 1 ||
            in->n_splits > kMaxExactSplits || in->n_splits > in->n_rows || in->pad != 0) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        VShapeArgs a = {};
        a.v_cache = (const __half *)in->v_cache;
        a.mu = (const float *)in->mu;
        a.fwd = (const float *)in->fwd;
        a.gain_den = (const float *)in->gain_den;
        a.shape_sq_out = (double *)in->shape_sq_out;
        a.status = (int *)in->status;
        a.first_row = in->first_row;
        a.n_rows = in->n_rows;
        a.cache_rows = in->cache_rows;
        a.n_kv_head = in->n_kv_head;
        a.head_dim = in->head_dim;
        a.n_splits = in->n_splits;
        a.ring_mode = in->ring_mode;
        const dim3 grid(in->n_splits, in->n_kv_head);
        Failure failure;
        derived_v_shape_sigma_k<<<grid, 256, 0, (cudaStream_t)stream>>>(a);
        failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
        report_stage(out_stage, failure.stage);
        return (int)failure.err;
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

extern "C" int inference_cuda_derived_kv_pack_launch(
    const inference_cuda_derived_kv_pack_args *in, void *stream, int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (in == NULL || in->kv_cache == NULL || in->mu == NULL || in->fwd == NULL ||
            in->step == NULL || in->bits == NULL || in->perm == NULL || in->out_packed == NULL ||
            in->status == NULL || !aligned_to(in->kv_cache, 2) || !aligned_to(in->mu, 4) ||
            !aligned_to(in->fwd, 4) || !aligned_to(in->step, 4) || !aligned_to(in->perm, 2) ||
            !aligned_to(in->out_packed, 4) || !aligned_to(in->status, 4)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        if (in->is_v != 0 && in->is_v != 1) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        if (in->is_v) {
            if (in->gain_den == NULL || !aligned_to(in->gain_den, 4) || in->row_words < 2) {
                return INFERENCE_CUDA_INVALID_ARGUMENT;
            }
        } else {
            if (in->gain_den != NULL || in->row_words < 1) {
                return INFERENCE_CUDA_INVALID_ARGUMENT;
            }
        }
        if (in->first_row < 0 || in->n_rows < 1 || in->n_rows > 65535 || in->cache_rows < 1 ||
            (in->ring_mode != 0 && in->ring_mode != 1) ||
            (in->ring_mode == 0 &&
             (long long)in->first_row + (long long)in->n_rows > (long long)in->cache_rows) ||
            (in->ring_mode == 1 && in->n_rows > in->cache_rows) ||
            in->n_kv_head < 1 || in->n_kv_head > 65535 || in->head_dim < kWarp ||
            in->head_dim > kMaxDim || (in->head_dim % kWarp) != 0) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        KvPackArgs a = {};
        a.kv_cache = (const __half *)in->kv_cache;
        a.mu = (const float *)in->mu;
        a.fwd = (const float *)in->fwd;
        a.step = (const float *)in->step;
        a.bits = (const uint8_t *)in->bits;
        a.perm = (const uint16_t *)in->perm;
        a.gain_den = (const float *)in->gain_den;
        a.out_packed = (uint32_t *)in->out_packed;
        a.status = (int *)in->status;
        a.first_row = in->first_row;
        a.n_rows = in->n_rows;
        a.cache_rows = in->cache_rows;
        a.n_kv_head = in->n_kv_head;
        a.head_dim = in->head_dim;
        a.row_words = in->row_words;
        a.is_v = in->is_v;
        a.ring_mode = in->ring_mode;
        const dim3 grid((in->n_rows + kKvPackTileRows - 1) / kKvPackTileRows, in->n_kv_head);
        Failure failure;
        if (in->head_dim <= 128) {
            derived_kv_encode_pack_d128_k<<<grid, 128, 0, (cudaStream_t)stream>>>(a);
        } else {
            derived_kv_encode_pack_k<<<grid, 256, 0, (cudaStream_t)stream>>>(a);
        }
        failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
        report_stage(out_stage, failure.stage);
        return (int)failure.err;
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

namespace {

struct KvFitCovArgs {
    const double *q_gram;
    const double *mu_f64;
    const double *cov_f64;
    double *ws_f64;
    float *ws_f32;
    float *mu_out;
    float *fwd_out;
    float *inv_out;
    float *sigma_out;
    float *gain_den_out;
    int *status;
    int n_tok, n_kv_head, head_dim, has_q_gram, is_v;
    float qcov_reg_eps;
};

struct KvFinishTableArgs {
    const float *mu;
    const float *inv;
    float *sigma;
    const double *v_shape_sq;
    float *step_out;
    uint8_t *bits_out;
    uint16_t *perm_out;
    signed char *inv8_out;
    float *aux_out;
    int *status;
    int n_tok, n_kv_head, head_dim, v_splits, is_v;
    float avg_bits;
    int uniform_bits;
};

__device__ __forceinline__ size_t tri_upper_idx(int i, int j, int hd) {
    const int lo = (i <= j) ? i : j;
    const int hi = (i <= j) ? j : i;
    return (size_t)lo * (size_t)(2 * hd - lo + 1) / 2u + (size_t)(hi - lo);
}

/* Overflow/underflow-safe Givens rotation (c, s, r) with c = g/r, s = f/r, r = hypot(f, g).
 * Avoids subnormal 1/mx overflow by dividing (f, g) by mx in the scaled branch. */
__device__ __forceinline__ void givens_f(float f, float g, float *out_c, float *out_s,
                                         float *out_r) {
    const float af = fabsf(f), ag = fabsf(g);
    const float mx = (af > ag) ? af : ag;
    if (mx == 0.f) {
        *out_c = 1.f;
        *out_s = 0.f;
        *out_r = 0.f;
        return;
    }
    if (mx >= 1e-18f && mx <= 1e18f) {
        const float x2 = f * f + g * g;
        float inv = rsqrtf(x2);
        inv = inv * (1.5f - 0.5f * x2 * inv * inv);
        *out_r = x2 * inv;
        *out_c = g * inv;
        *out_s = f * inv;
        return;
    }
    const float fs = f / mx;
    const float gs = g / mx;
    const float t2 = fs * fs + gs * gs;
    float inv_t = rsqrtf(t2);
    inv_t = inv_t * (1.5f - 0.5f * t2 * inv_t * inv_t);
    *out_r = mx * (t2 * inv_t);
    *out_c = gs * inv_t;
    *out_s = fs * inv_t;
}

__device__ __forceinline__ float safe_hypot_f(float a, float b) {
    float c = 0.f, s = 0.f, r = 0.f;
    givens_f(a, b, &c, &s, &r);
    return r;
}

/* Relaxed GPU-scope atomic status read (avoids plain load vs cross-CTA atomicOr data race). */
__device__ __forceinline__ int status_has_error(int *status) {
    unsigned int v = 0u;
    asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(status));
    return ((int)v & kStatusInvalidStepState) != 0;
}

/* Reciprocal via rcp.approx.ftz.f64 + 2 Newton-Raphson steps (subnormal/huge fallback to IEEE). */
__device__ __forceinline__ double fast_rcp_f64(double x) {
    const double ax = fabs(x);
    if (!(ax >= 1e-290 && ax <= 1e290)) return 1.0 / x;
    double y;
    asm("rcp.approx.ftz.f64 %0, %1;" : "=d"(y) : "d"(x));
    y = y * fma(-x, y, 2.0);
    y = y * fma(-x, y, 2.0);
    return y;
}

/* Double-float (float2) primitives reusing df_two_sum for 1:64 FP64 GPUs (sm_86, sm_89).
 * Caller compiles without -use_fast_math so IEEE-754 RN intrinsics stay exact. */
__device__ __forceinline__ float2 df_from_f64(double d) {
    const float hi = (float)d;
    return make_float2(hi, (float)(d - (double)hi));
}

__device__ __forceinline__ double df_to_f64(float2 a) {
    return (double)a.x + (double)a.y;
}

__device__ __forceinline__ float2 df_norm(float2 a) {
    float hi, lo;
    df_two_sum(a.x, a.y, hi, lo);
    return make_float2(hi, lo);
}

__device__ __forceinline__ float2 df_add(float2 a, float2 b) {
    float s, e;
    df_two_sum(a.x, b.x, s, e);
    e = __fadd_rn(e, __fadd_rn(a.y, b.y));
    return df_norm(make_float2(s, e));
}

__device__ __forceinline__ float2 df_mul(float2 a, float2 b) {
    const float p = __fmul_rn(a.x, b.x);
    const float pe = fmaf(a.x, b.x, -p);
    const float lo = fmaf(a.x, b.y, fmaf(a.y, b.x, pe));
    return df_norm(make_float2(p, lo));
}

__device__ __forceinline__ void df_mac_f32(float2 a, float b, float &hi, float &lo) {
    const float p = __fmul_rn(a.x, b);
    const float pe = fmaf(a.x, b, -p);
    const float e = fmaf(a.y, b, pe);
    float s, te;
    df_two_sum(hi, p, s, te);
    lo = __fadd_rn(lo, __fadd_rn(te, e));
    hi = s;
}

__device__ __forceinline__ float2 df_rcp(float2 a) {
    const float2 q = make_float2(__fdiv_rn(1.f, a.x), 0.f);
    const float2 aq = df_mul(a, q);
    const float2 err = df_add(make_float2(1.f, 0.f), make_float2(-aq.x, -aq.y));
    return df_add(q, df_mul(q, err));
}

__device__ __forceinline__ float2 df_sqrt(float2 a) {
    const float x = sqrtf(a.x);
    const float p = __fmul_rn(x, x);
    const float pe = fmaf(x, x, -p);
    const float2 err = df_add(a, make_float2(-p, -pe));
    const float2 rx = make_float2(__fdiv_rn(0.5f, x), 0.f);
    return df_add(make_float2(x, 0.f), df_mul(rx, err));
}

/* On-device replacement for kvq_codec::fit_cov (zero-ABI-change, zero-extra-VRAM pipeline):
 *   1. derived_kv_fit_prep_k + derived_kv_fit_linv_k: 1024t pure-f32 double-float (float2)
 *      Cholesky (sentinel barrier elim) + warp-per-column df32 lower_inverse inside ws_f64.
 *   2. derived_kv_fit_tmp_k: 16x16 tiled df32 tmp = (cov / n_tok) * L.
 *   3. derived_kv_fit_s_k: 16x16 tiled df32 S = L^T * tmp -> ws_f32.
 *   4. derived_kv_trid_{init,panel,update}_k + derived_kv_sorgtr_{t,apply}_k:
 *      blocked NB=16 ssytrd (1024t panel) + multi-CTA compact WY sorgtr (0 B stack).
 *   5. derived_kv_stedc_*: zero-extra-VRAM Cuppen D&C + Gu-Eisenstat eigensolver.
 *   6. derived_kv_fit_finish_k: 16x16 tiled df32 fwd = L * U, inv = U^T * Linv, V gain_den. */
__global__ __launch_bounds__(1024) void derived_kv_fit_prep_k(KvFitCovArgs a) {
    const int kvh = (int)blockIdx.x;
    const int hd = a.head_dim;
    const int nn = hd * hd;
    const int tri_len = hd * (hd + 1) / 2;
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const double *mu_in = a.mu_f64 + (size_t)kvh * (size_t)hd;
    const double *cov_tri = a.cov_f64 + (size_t)kvh * (size_t)tri_len;
    const double *q_tri = a.has_q_gram ? (a.q_gram + (size_t)kvh * (size_t)tri_len) : NULL;
    float2 *L = (float2 *)(a.ws_f64 + (size_t)kvh * 3u * (size_t)nn);
    float2 *inv_diag = L + 2u * (size_t)nn;
    float *mu_out = a.mu_out + (size_t)kvh * (size_t)hd;

    __shared__ double sm_red[32];
    __shared__ double sm_scale;
    __shared__ float2 sm_inv_ljj;
    __shared__ float2 sm_col[kMaxDim];
    __shared__ int sm_use_q;

    int bad = 0;
    if (tid < hd) {
        const double mv = mu_in[tid];
        if (!isfinite(mv)) bad = 1;
        mu_out[tid] = (float)mv;
    }
    for (int idx = tid; idx < tri_len; idx += 1024) {
        if (!isfinite(cov_tri[idx])) bad = 1;
        if (q_tri != NULL && !isfinite(q_tri[idx])) bad = 1;
    }
    if (__syncthreads_or(bad)) {
        if (tid == 0) atomicOr(a.status, kStatusInvalidStepState);
        return;
    }

    double q_trace = 0.0;
    if (q_tri != NULL) {
        if (tid < hd) q_trace = q_tri[tri_upper_idx(tid, tid, hd)];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) q_trace += __shfl_down_sync(0xffffffffu, q_trace, off);
        if (lane == 0) sm_red[warp] = q_trace;
        __syncthreads();
        if (tid == 0) {
            double tr = 0.0;
            for (int w = 0; w < 32; ++w) tr += sm_red[w];
            sm_use_q = (isfinite(tr) && tr > 0.0) ? 1 : 0;
            sm_scale = sm_use_q ? ((double)hd / tr) : 1.0;
        }
    } else if (tid == 0) {
        sm_use_q = 0;
        sm_scale = 1.0;
    }
    __syncthreads();

    const int use_q = sm_use_q;
    const double q_scale = sm_scale;
    const double q_eps = (double)a.qcov_reg_eps;

    int chol_ok = 0;
    const int tx_rl = tid & 31;
    const int ty_rl = tid >> 5;
    for (int ri = 0; ri < 3 && !chol_ok; ++ri) {
        const double ridge = (ri == 0) ? 1e-6 : ((ri == 1) ? 1e-4 : 1e-2);
        const double ridge_add = ridge * (use_q ? (1.0 + q_eps) : 1.0);
        int init_bad = 0;
        for (int idx = tid; idx < nn; idx += 1024) {
            const int i = idx / hd;
            const int j = idx - i * hd;
            double v = 0.0;
            if (i >= j) {
                if (use_q) {
                    v = q_tri[tri_upper_idx(i, j, hd)] * q_scale;
                    if (i == j) v += q_eps + ridge_add;
                } else {
                    v = (i == j) ? (1.0 + ridge_add) : 0.0;
                }
            }
            const float2 vd = df_from_f64(v);
            if (!isfinite(vd.x) || !isfinite(vd.y)) init_bad = 1;
            L[idx] = vd;
        }
        if (__syncthreads_or(init_bad)) {
            if (tid == 0) atomicOr(a.status, kStatusInvalidStepState);
            return;
        }
        int ok = 1;
        /* Right-looking parallel df32 Cholesky (sm_inv_ljj == 0 sentinel eliminates sm_ok sync). */
        for (int j = 0; j < hd; ++j) {
            if (tid == 0) {
                const float2 sd = L[(size_t)j * (size_t)hd + (size_t)j];
                const double s = df_to_f64(sd);
                if (!(s > 1e-30) || !isfinite(s)) {
                    sm_inv_ljj = make_float2(0.f, 0.f);
                } else {
                    const float2 ljj = df_sqrt(sd);
                    const float2 inv = df_rcp(ljj);
                    if (!isfinite(ljj.x) || !isfinite(ljj.y) || !isfinite(inv.x) ||
                        !isfinite(inv.y)) {
                        sm_inv_ljj = make_float2(0.f, 0.f);
                    } else {
                        L[(size_t)j * (size_t)hd + (size_t)j] = ljj;
                        sm_inv_ljj = inv;
                    }
                }
            }
            __syncthreads();
            const float2 inv_ljj = sm_inv_ljj;
            if (inv_ljj.x == 0.f && inv_ljj.y == 0.f) {
                ok = 0;
                break;
            }
            const int m = hd - 1 - j;
            if (tid < m) {
                const int i = j + 1 + tid;
                const float2 lij = df_mul(L[(size_t)i * (size_t)hd + (size_t)j], inv_ljj);
                L[(size_t)i * (size_t)hd + (size_t)j] = lij;
                sm_col[tid] = lij;
            }
            __syncthreads();
            for (int r = ty_rl; r < m; r += 32) {
                const float2 lr = make_float2(-sm_col[r].x, -sm_col[r].y);
                float2 *row = L + (size_t)(j + 1 + r) * (size_t)hd + (size_t)(j + 1);
                for (int c = tx_rl; c <= r; c += 32) {
                    float2 acc = row[c];
                    df_mac(lr, sm_col[c], acc.x, acc.y);
                    row[c] = df_norm(acc);
                }
            }
            __syncthreads();
        }
        if (ok) chol_ok = 1;
    }
    if (!chol_ok) {
        if (tid == 0) atomicOr(a.status, kStatusInvalidStepState);
        return;
    }
    /* Precompute 1/L[i,i] once as float2 into tmp[0..hd-1] for warp-per-column linv_k. */
    int diag_bad = 0;
    if (tid < hd) {
        const float2 inv = df_rcp(L[(size_t)tid * (size_t)hd + (size_t)tid]);
        if (!isfinite(inv.x) || !isfinite(inv.y)) diag_bad = 1;
        inv_diag[tid] = inv;
    }
    if (__syncthreads_or(diag_bad)) {
        if (tid == 0) atomicOr(a.status, kStatusInvalidStepState);
    }
}

__device__ __forceinline__ void set_linv_lane_reg(
    int lane, int idx, float2 v, float2 &c0, float2 &c1, float2 &c2, float2 &c3,
    float2 &c4, float2 &c5, float2 &c6, float2 &c7) {
    if ((idx & 31) != lane) return;
    switch (idx >> 5) {
        case 0: c0 = v; break;
        case 1: c1 = v; break;
        case 2: c2 = v; break;
        case 3: c3 = v; break;
        case 4: c4 = v; break;
        case 5: c5 = v; break;
        case 6: c6 = v; break;
        default: c7 = v; break;
    }
}

/* Warp-per-column df32 lower-triangular inverse (grid = (hd, n_kv_head), 32t -> 512 warps at
 * hd=256, hkv=2 vs 16 previously; 0 B shared memory using lane-distributed registers c0..c7
 * with uniform __shfl_sync broadcast, eliminating warp-shared-memory racecheck hazards). */
__global__ __launch_bounds__(32) void derived_kv_fit_linv_k(KvFitCovArgs a) {
    const int j = (int)blockIdx.x;
    const int kvh = (int)blockIdx.y;
    const int lane = (int)threadIdx.x;
    int skip = 0;
    if (lane == 0) skip = status_has_error(a.status);
    skip = __shfl_sync(0xffffffffu, skip, 0);
    if (skip) return;

    const int hd = a.head_dim;
    const int nn = hd * hd;
    const float2 *L = (const float2 *)(a.ws_f64 + (size_t)kvh * 3u * (size_t)nn);
    float2 *Linv = (float2 *)(a.ws_f64 + (size_t)kvh * 3u * (size_t)nn + (size_t)nn);
    const float2 *inv_diag = L + 2u * (size_t)nn;

    for (int i = lane; i < j; i += 32) {
        Linv[(size_t)i * (size_t)hd + (size_t)j] = make_float2(0.f, 0.f);
    }
    float2 c0 = make_float2(0.f, 0.f), c1 = c0, c2 = c0, c3 = c0;
    float2 c4 = c0, c5 = c0, c6 = c0, c7 = c0;
    const float2 d = inv_diag[j];
    if (lane == 0) {
        Linv[(size_t)j * (size_t)hd + (size_t)j] = d;
    }
    set_linv_lane_reg(lane, j, d, c0, c1, c2, c3, c4, c5, c6, c7);

    for (int i = j + 1; i < hd; ++i) {
        const float2 *lrow = L + (size_t)i * (size_t)hd;
        float2 s = make_float2(0.f, 0.f);
        if (lane >= j && lane < i) df_mac(lrow[lane], c0, s.x, s.y);
        if (32 + lane >= j && 32 + lane < i) df_mac(lrow[32 + lane], c1, s.x, s.y);
        if (64 + lane >= j && 64 + lane < i) df_mac(lrow[64 + lane], c2, s.x, s.y);
        if (96 + lane >= j && 96 + lane < i) df_mac(lrow[96 + lane], c3, s.x, s.y);
        if (128 + lane >= j && 128 + lane < i) df_mac(lrow[128 + lane], c4, s.x, s.y);
        if (160 + lane >= j && 160 + lane < i) df_mac(lrow[160 + lane], c5, s.x, s.y);
        if (192 + lane >= j && 192 + lane < i) df_mac(lrow[192 + lane], c6, s.x, s.y);
        if (224 + lane >= j && 224 + lane < i) df_mac(lrow[224 + lane], c7, s.x, s.y);
        s = df_norm(s);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float2 o = make_float2(__shfl_down_sync(0xffffffffu, s.x, off),
                                         __shfl_down_sync(0xffffffffu, s.y, off));
            s = df_add(s, o);
        }
        float2 v = make_float2(0.f, 0.f);
        if (lane == 0) {
            v = df_mul(make_float2(-s.x, -s.y), inv_diag[i]);
            Linv[(size_t)i * (size_t)hd + (size_t)j] = v;
        }
        v = make_float2(__shfl_sync(0xffffffffu, v.x, 0), __shfl_sync(0xffffffffu, v.y, 0));
        set_linv_lane_reg(lane, i, v, c0, c1, c2, c3, c4, c5, c6, c7);
    }
}

/* 16x16 tiled df32 tmp = (cov / n_tok) * L (float2 inside ws_f64). */
__global__ __launch_bounds__(256) void derived_kv_fit_tmp_k(KvFitCovArgs a) {
    const int kvh = (int)blockIdx.z;
    const int tid = (int)threadIdx.x;
    __shared__ int sm_skip;
    if (tid == 0) sm_skip = status_has_error(a.status);
    __syncthreads();
    if (sm_skip) return;

    const int hd = a.head_dim;
    const int nn = hd * hd;
    const int tri_len = hd * (hd + 1) / 2;
    const double *cov_tri = a.cov_f64 + (size_t)kvh * (size_t)tri_len;
    const float2 *L = (const float2 *)(a.ws_f64 + (size_t)kvh * 3u * (size_t)nn);
    float2 *tmp = (float2 *)(a.ws_f64 + (size_t)kvh * 3u * (size_t)nn + 2u * (size_t)nn);
    const double inv_ntok = 1.0 / (double)a.n_tok;
    const int tx = tid & 15;
    const int ty = tid >> 4;
    const int i = (int)blockIdx.y * 16 + ty;
    const int j = (int)blockIdx.x * 16 + tx;

    __shared__ float2 sm_c[16][16];
    __shared__ float2 sm_l[16][16];
    float2 acc = make_float2(0.f, 0.f);
    for (int k0 = (int)blockIdx.x * 16; k0 < hd; k0 += 16) {
        const int kc = k0 + tx;
        const int kl = k0 + ty;
        sm_c[ty][tx] = (i < hd && kc < hd)
                           ? df_from_f64(cov_tri[tri_upper_idx(i, kc, hd)] * inv_ntok)
                           : make_float2(0.f, 0.f);
        sm_l[ty][tx] = (kl < hd && j < hd && kl >= j) ? L[(size_t)kl * (size_t)hd + (size_t)j]
                                                      : make_float2(0.f, 0.f);
        __syncthreads();
#pragma unroll
        for (int t = 0; t < 16; ++t) df_mac(sm_c[ty][t], sm_l[t][tx], acc.x, acc.y);
        __syncthreads();
    }
    if (i < hd && j < hd) tmp[(size_t)i * (size_t)hd + (size_t)j] = df_norm(acc);
}

/* 16x16 tiled df32 S = L^T * tmp -> float. */
__global__ __launch_bounds__(256) void derived_kv_fit_s_k(KvFitCovArgs a) {
    const int kvh = (int)blockIdx.z;
    const int tid = (int)threadIdx.x;
    __shared__ int sm_skip;
    if (tid == 0) sm_skip = status_has_error(a.status);
    __syncthreads();
    if (sm_skip) return;

    const int hd = a.head_dim;
    const int nn = hd * hd;
    const float2 *L = (const float2 *)(a.ws_f64 + (size_t)kvh * 3u * (size_t)nn);
    const float2 *tmp = L + 2u * (size_t)nn;
    float *S = a.ws_f32 + (size_t)kvh * 2u * (size_t)nn;
    const int tx = tid & 15;
    const int ty = tid >> 4;
    const int i_tile = (int)blockIdx.y * 16;
    const int i = i_tile + ty;
    const int j = (int)blockIdx.x * 16 + tx;

    __shared__ float2 sm_l[16][16];
    __shared__ float2 sm_t[16][16];
    float2 acc = make_float2(0.f, 0.f);
    for (int k0 = i_tile; k0 < hd; k0 += 16) {
        const int kl = k0 + ty;
        const int il = i_tile + tx;
        sm_l[ty][tx] = (kl < hd && il < hd && kl >= il) ? L[(size_t)kl * (size_t)hd + (size_t)il]
                                                        : make_float2(0.f, 0.f);
        sm_t[ty][tx] =
            (kl < hd && j < hd) ? tmp[(size_t)kl * (size_t)hd + (size_t)j] : make_float2(0.f, 0.f);
        __syncthreads();
#pragma unroll
        for (int t = 0; t < 16; ++t) df_mac(sm_l[t][ty], sm_t[t][tx], acc.x, acc.y);
        __syncthreads();
    }
    int bad = 0;
    if (i < hd && j < hd) {
        const float sv = (float)df_to_f64(acc);
        if (!isfinite(sv)) bad = 1;
        S[(size_t)i * (size_t)hd + (size_t)j] = sv;
    }
    if (__syncthreads_or(bad)) {
        if (tid == 0) atomicOr(a.status, kStatusInvalidStepState);
    }
}

static constexpr int kTridNb = 16;

/* Initialize tridiagonalization: scale & symmetrize S, set UT = I, zero d/e if scale_s == 0. */
__global__ __launch_bounds__(1024) void derived_kv_trid_init_k(KvFitCovArgs a) {
    const int kvh = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    __shared__ int sm_skip;
    if (tid == 0) sm_skip = status_has_error(a.status);
    __syncthreads();
    if (sm_skip) return;

    const int hd = a.head_dim;
    const int nn = hd * hd;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    double *tmp = a.ws_f64 + (size_t)kvh * 3u * (size_t)nn + 2u * (size_t)nn;
    float *S = a.ws_f32 + (size_t)kvh * 2u * (size_t)nn;
    float *UT = S + (size_t)nn;

    __shared__ float sm_red_f[32];
    __shared__ float sm_scale;
    float loc_max = 0.f;
    for (int idx = tid; idx < nn; idx += 1024) {
        const float av = fabsf(S[idx]);
        if (av > loc_max) loc_max = av;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float o = __shfl_down_sync(0xffffffffu, loc_max, off);
        if (o > loc_max) loc_max = o;
    }
    if (lane == 0) sm_red_f[warp] = loc_max;
    __syncthreads();
    if (tid == 0) {
        float m = 0.f;
        for (int w = 0; w < 32; ++w) {
            if (sm_red_f[w] > m) m = sm_red_f[w];
        }
        sm_scale = m;
        tmp[2 * kMaxDim] = (double)m;
    }
    __syncthreads();
    const float scale_s = sm_scale;
    for (int idx = tid; idx < nn; idx += 1024) {
        const int i = idx / hd;
        const int j = idx - i * hd;
        if (i <= j) {
            const float v =
                (scale_s > 0.f)
                    ? (0.5f * (S[idx] / scale_s + S[(size_t)j * (size_t)hd + (size_t)i] / scale_s))
                    : 0.f;
            S[idx] = v;
            S[(size_t)j * (size_t)hd + (size_t)i] = v;
        }
        UT[idx] = (i == j) ? 1.f : 0.f;
    }
    if (!(scale_s > 0.f) && tid < hd) {
        tmp[tid] = 0.0;
        tmp[kMaxDim + tid] = 0.0;
        tmp[3 * kMaxDim + tid] = 0.0;
    }
}

/* Blocked NB=16 slatrd-style Householder panel factorization (1024t for max L2/matvec hiding;
 * zero global writes to trailing S). Stores V in fwd_out, W in inv_out, tau in tmp[3*kMaxDim..]. */
__global__ __launch_bounds__(1024) void derived_kv_trid_panel_k(KvFitCovArgs a, int k0) {
    const int kvh = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    __shared__ int sm_skip;
    if (tid == 0) sm_skip = status_has_error(a.status);
    __syncthreads();
    if (sm_skip) return;

    const int hd = a.head_dim;
    const int nn = hd * hd;
    double *tmp = a.ws_f64 + (size_t)kvh * 3u * (size_t)nn + 2u * (size_t)nn;
    if (!(tmp[2 * kMaxDim] > 0.0)) return;
    float *S = a.ws_f32 + (size_t)kvh * 2u * (size_t)nn;
    const int k_end = (k0 + kTridNb < hd - 2) ? (k0 + kTridNb) : (hd - 2);
    const int nb_eff = k_end - k0;
    if (nb_eff <= 0) {
        if (tid == 0) {
            tmp[hd - 2] = (double)S[(size_t)(hd - 2) * (size_t)hd + (size_t)(hd - 2)];
            tmp[kMaxDim + hd - 2] = (double)S[(size_t)(hd - 2) * (size_t)hd + (size_t)(hd - 1)];
            tmp[hd - 1] = (double)S[(size_t)(hd - 1) * (size_t)hd + (size_t)(hd - 1)];
            tmp[kMaxDim + hd - 1] = 0.0;
        }
        return;
    }

    float *V = a.fwd_out + (size_t)kvh * (size_t)nn;
    float *W = a.inv_out + (size_t)kvh * (size_t)nn;
    double *tau_vec = tmp + 3 * kMaxDim;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    __shared__ float sm_V[kTridNb][kMaxDim + 1];
    __shared__ float sm_W[kTridNb][kMaxDim + 1];
    __shared__ float sm_red_f[32];
    __shared__ float sm_v[kMaxDim];
    __shared__ float sm_p[kMaxDim];
    __shared__ float sm_u[kTridNb];
    __shared__ float sm_q[kTridNb];
    __shared__ float sm_scalar;

    for (int t = 0; t < nb_eff; ++t) {
        const int k = k0 + t;
        const int m = hd - 1 - k;
        const int base = k + 1;
        if (tid <= m) {
            const int col = k + tid;
            float av = S[(size_t)k * (size_t)hd + (size_t)col];
            for (int s = 0; s < t; ++s) {
                av = fmaf(-sm_V[s][k], sm_W[s][col], fmaf(-sm_W[s][k], sm_V[s][col], av));
            }
            if (tid == 0) {
                tmp[k] = (double)av;
            } else {
                sm_v[tid - 1] = av;
            }
        }
        __syncthreads();

        float tail_sq = 0.f;
        if (tid >= 1 && tid < m) {
            const float x = sm_v[tid];
            tail_sq = x * x;
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            tail_sq += __shfl_down_sync(0xffffffffu, tail_sq, off);
        }
        if (lane == 0) sm_red_f[warp] = tail_sq;
        __syncthreads();
        if (warp == 0) {
            float tsq = sm_red_f[lane];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                tsq += __shfl_down_sync(0xffffffffu, tsq, off);
            }
            if (lane == 0) {
                const float x0 = sm_v[0];
                const float sum = x0 * x0 + tsq;
                const float xnorm = sqrtf(sum);
                if (xnorm == 0.f || tsq <= 1e-30f * sum) {
                    tmp[kMaxDim + k] = (double)x0;
                    tau_vec[k] = 0.0;
                    sm_scalar = 0.f;
                } else {
                    const float alpha = (x0 >= 0.f) ? -xnorm : xnorm;
                    const float v0 = x0 - alpha;
                    const float denom = tsq + v0 * v0;
                    if (!(denom > 1e-36f) || !isfinite(denom)) {
                        tmp[kMaxDim + k] = (double)x0;
                        tau_vec[k] = 0.0;
                        sm_scalar = 0.f;
                    } else {
                        const float tau = 2.f / denom;
                        tmp[kMaxDim + k] = (double)alpha;
                        sm_v[0] = v0;
                        tau_vec[k] = (double)tau;
                        sm_scalar = tau;
                    }
                }
            }
        }
        __syncthreads();
        const float tau = sm_scalar;
        if (tau == 0.f) {
            if (tid < hd) {
                sm_V[t][tid] = 0.f;
                sm_W[t][tid] = 0.f;
            }
            __syncthreads();
            continue;
        }
        if (tid < hd) {
            if (tid >= base) {
                const float vv = sm_v[tid - base];
                S[(size_t)k * (size_t)hd + (size_t)tid] = vv;
                sm_V[t][tid] = vv;
            } else {
                sm_V[t][tid] = 0.f;
            }
        }
        if (t > 0) {
            if (warp < t) {
                float du = 0.f, dq = 0.f;
                for (int j = lane; j < m; j += 32) {
                    const float vj = sm_v[j];
                    du = fmaf(sm_W[warp][base + j], vj, du);
                    dq = fmaf(sm_V[warp][base + j], vj, dq);
                }
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    du += __shfl_down_sync(0xffffffffu, du, off);
                    dq += __shfl_down_sync(0xffffffffu, dq, off);
                }
                if (lane == 0) {
                    sm_u[warp] = du;
                    sm_q[warp] = dq;
                }
            }
            __syncthreads();
        }
        for (int r = warp; r < m; r += 32) {
            const float *srow = S + (size_t)(base + r) * (size_t)hd + (size_t)base;
            float acc = 0.f;
            for (int j = lane; j < m; j += 32) acc = fmaf(srow[j], sm_v[j], acc);
            if (lane < t) {
                const int gr = base + r;
                acc = fmaf(-sm_V[lane][gr], sm_u[lane],
                           fmaf(-sm_W[lane][gr], sm_q[lane], acc));
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                acc += __shfl_down_sync(0xffffffffu, acc, off);
            }
            if (lane == 0) {
                sm_p[r] = tau * acc;
            }
        }
        __syncthreads();
        float pv = (tid < m) ? (sm_v[tid] * sm_p[tid]) : 0.f;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) pv += __shfl_down_sync(0xffffffffu, pv, off);
        if (lane == 0) sm_red_f[warp] = pv;
        __syncthreads();
        if (warp == 0) {
            float sum = sm_red_f[lane];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                sum += __shfl_down_sync(0xffffffffu, sum, off);
            }
            if (lane == 0) {
                sm_scalar = 0.5f * tau * sum;
            }
        }
        __syncthreads();
        const float coef = sm_scalar;
        if (tid < hd) {
            sm_W[t][tid] =
                (tid >= base) ? fmaf(-coef, sm_v[tid - base], sm_p[tid - base]) : 0.f;
        }
        __syncthreads();
    }
    const int fc = tid & 255;
    for (int t = tid >> 8; t < nb_eff; t += 4) {
        if (fc < hd) {
            V[(size_t)t * (size_t)hd + (size_t)fc] = sm_V[t][fc];
            W[(size_t)t * (size_t)hd + (size_t)fc] = sm_W[t][fc];
        }
    }
}

/* Multi-CTA trailing rank-2*NB update: S[i,j] -= sum_{t=0}^{nb-1} (V[t,i]*W[t,j] + W[t,i]*V[t,j]). */
__global__ __launch_bounds__(256) void derived_kv_trid_update_k(KvFitCovArgs a, int k0) {
    const int tid = (int)threadIdx.x;
    __shared__ int sm_skip;
    if (tid == 0) sm_skip = status_has_error(a.status);
    __syncthreads();
    if (sm_skip) return;

    const int hd = a.head_dim;
    const int nn = hd * hd;
    const int kvh = (int)blockIdx.z;
    const double *tmp = a.ws_f64 + (size_t)kvh * 3u * (size_t)nn + 2u * (size_t)nn;
    if (!(tmp[2 * kMaxDim] > 0.0)) return;
    const int k_end = (k0 + kTridNb < hd - 2) ? (k0 + kTridNb) : (hd - 2);
    const int nb_eff = k_end - k0;
    if (nb_eff <= 0) return;

    const int i0 = k_end + (int)blockIdx.y * 16;
    const int j0 = k_end + (int)blockIdx.x * 16;
    if (i0 >= hd || j0 >= hd) return;

    float *S = a.ws_f32 + (size_t)kvh * 2u * (size_t)nn;
    const float *V = a.fwd_out + (size_t)kvh * (size_t)nn;
    const float *W = a.inv_out + (size_t)kvh * (size_t)nn;

    const int tx = tid & 15;
    const int ty = tid >> 4;
    __shared__ float sm_vi[kTridNb][16];
    __shared__ float sm_wi[kTridNb][16];
    __shared__ float sm_vj[kTridNb][16];
    __shared__ float sm_wj[kTridNb][16];

    const int ri = i0 + tx;
    const int rj = j0 + tx;
    if (ty < nb_eff) {
        sm_vi[ty][tx] = (ri < hd) ? V[(size_t)ty * (size_t)hd + (size_t)ri] : 0.f;
        sm_wi[ty][tx] = (ri < hd) ? W[(size_t)ty * (size_t)hd + (size_t)ri] : 0.f;
        sm_vj[ty][tx] = (rj < hd) ? V[(size_t)ty * (size_t)hd + (size_t)rj] : 0.f;
        sm_wj[ty][tx] = (rj < hd) ? W[(size_t)ty * (size_t)hd + (size_t)rj] : 0.f;
    }
    __syncthreads();

    const int i = i0 + ty;
    const int j = j0 + tx;
    if (i < hd && j < hd) {
        float acc = 0.f;
        for (int t = 0; t < nb_eff; ++t) {
            acc = fmaf(sm_vi[t][ty], sm_wj[t][tx], fmaf(sm_wi[t][ty], sm_vj[t][tx], acc));
        }
        S[(size_t)i * (size_t)hd + (size_t)j] -= acc;
    }
}

/* Build compact WY factor (V in fwd_out, upper-triangular T in inv_out) for block [k_lo..k_hi]. */
__global__ __launch_bounds__(256) void derived_kv_sorgtr_t_k(KvFitCovArgs a, int k_hi) {
    const int kvh = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    __shared__ int sm_skip;
    if (tid == 0) sm_skip = status_has_error(a.status);
    __syncthreads();
    if (sm_skip) return;

    const int hd = a.head_dim;
    const int nn = hd * hd;
    const double *tmp = a.ws_f64 + (size_t)kvh * 3u * (size_t)nn + 2u * (size_t)nn;
    if (!(tmp[2 * kMaxDim] > 0.0)) return;
    const int k_lo = (k_hi - kTridNb + 1 > 0) ? (k_hi - kTridNb + 1) : 0;
    const int nb_eff = k_hi - k_lo + 1;
    const float *S = a.ws_f32 + (size_t)kvh * 2u * (size_t)nn;
    const double *tau_vec = tmp + 3 * kMaxDim;
    float *V = a.fwd_out + (size_t)kvh * (size_t)nn;
    float *T = a.inv_out + (size_t)kvh * (size_t)nn;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    __shared__ float sm_T[kTridNb][kTridNb];
    __shared__ float sm_z[kTridNb];
    __shared__ float sm_v[kMaxDim];
    sm_T[tid >> 4][tid & 15] = 0.f;
    __syncthreads();

    for (int t = 0; t < nb_eff; ++t) {
        const int k = k_hi - t;
        const int base = k + 1;
        const int m = hd - base;
        const float tau = (float)tau_vec[k];
        if (tau == 0.f) {
            if (tid < hd) V[(size_t)t * (size_t)hd + (size_t)tid] = 0.f;
            __syncthreads();
            continue;
        }
        if (tid < hd) {
            const float vv = (tid >= base) ? S[(size_t)k * (size_t)hd + (size_t)tid] : 0.f;
            V[(size_t)t * (size_t)hd + (size_t)tid] = vv;
            if (tid >= base) sm_v[tid - base] = vv;
        }
        __syncthreads();
        if (t > 0) {
            for (int s = warp; s < t; s += 8) {
                const float *vs = V + (size_t)s * (size_t)hd + (size_t)base;
                float dot = 0.f;
                for (int j = lane; j < m; j += 32) dot = fmaf(vs[j], sm_v[j], dot);
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    dot += __shfl_down_sync(0xffffffffu, dot, off);
                }
                if (lane == 0) sm_z[s] = dot;
            }
            __syncthreads();
            if (tid < t) {
                float acc = 0.f;
                for (int s = tid; s < t; ++s) acc = fmaf(sm_T[tid][s], sm_z[s], acc);
                sm_T[tid][t] = -tau * acc;
            }
        }
        if (tid == 0) sm_T[t][t] = tau;
        __syncthreads();
    }
    T[tid] = sm_T[tid >> 4][tid & 15];
}

/* Multi-CTA compact WY apply: UT[:, base_lo..hd-1] -= (UT * V) * T * V^T (1 warp per UT row,
 * single global read + single global write of UT per NB=16 reflectors, pure warp registers,
 * 0 B stack frame, zero shared-memory writes after load). */
__global__ __launch_bounds__(256) void derived_kv_sorgtr_apply_k(KvFitCovArgs a, int k_hi) {
    const int tid = (int)threadIdx.x;
    __shared__ int sm_skip;
    if (tid == 0) sm_skip = status_has_error(a.status);
    __syncthreads();
    if (sm_skip) return;

    const int hd = a.head_dim;
    const int nn = hd * hd;
    const int kvh = (int)blockIdx.y;
    const double *tmp = a.ws_f64 + (size_t)kvh * 3u * (size_t)nn + 2u * (size_t)nn;
    if (!(tmp[2 * kMaxDim] > 0.0)) return;
    const int k_lo = (k_hi - kTridNb + 1 > 0) ? (k_hi - kTridNb + 1) : 0;
    const int nb_eff = k_hi - k_lo + 1;
    const int base_lo = k_lo + 1;
    const int m = hd - base_lo;

    const float *V = a.fwd_out + (size_t)kvh * (size_t)nn;
    const float *T = a.inv_out + (size_t)kvh * (size_t)nn;
    __shared__ float sm_T[kTridNb][kTridNb];
    sm_T[tid >> 4][tid & 15] = T[tid];
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r = base_lo + (int)blockIdx.x * 8 + warp;
    if (r >= hd) return;

    float *urow = a.ws_f32 + (size_t)kvh * 2u * (size_t)nn + (size_t)nn + (size_t)r * (size_t)hd +
                  (size_t)base_lo;
    float u0 = 0.f, u1 = 0.f, u2 = 0.f, u3 = 0.f, u4 = 0.f, u5 = 0.f, u6 = 0.f, u7 = 0.f;
    if (lane < m) u0 = urow[lane];
    if (lane + 32 < m) u1 = urow[lane + 32];
    if (lane + 64 < m) u2 = urow[lane + 64];
    if (lane + 96 < m) u3 = urow[lane + 96];
    if (lane + 128 < m) u4 = urow[lane + 128];
    if (lane + 160 < m) u5 = urow[lane + 160];
    if (lane + 192 < m) u6 = urow[lane + 192];
    if (lane + 224 < m) u7 = urow[lane + 224];

    /* Keep y[0..nb_eff-1] and z[0..nb_eff-1] in lane-distributed registers (lane t owns y[t],
     * z[t]); __shfl_sync avoids shared-memory writes and eliminates the racecheck hazard. */
    float y_reg = 0.f;
    for (int t = 0; t < nb_eff; ++t) {
        const float *vt = V + (size_t)t * (size_t)hd + (size_t)base_lo;
        float yt = 0.f;
        if (lane < m) yt = fmaf(u0, vt[lane], yt);
        if (lane + 32 < m) yt = fmaf(u1, vt[lane + 32], yt);
        if (lane + 64 < m) yt = fmaf(u2, vt[lane + 64], yt);
        if (lane + 96 < m) yt = fmaf(u3, vt[lane + 96], yt);
        if (lane + 128 < m) yt = fmaf(u4, vt[lane + 128], yt);
        if (lane + 160 < m) yt = fmaf(u5, vt[lane + 160], yt);
        if (lane + 192 < m) yt = fmaf(u6, vt[lane + 192], yt);
        if (lane + 224 < m) yt = fmaf(u7, vt[lane + 224], yt);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) yt += __shfl_down_sync(0xffffffffu, yt, off);
        const float yt0 = __shfl_sync(0xffffffffu, yt, 0);
        if (lane == t) y_reg = yt0;
    }
    float z_reg = 0.f;
    for (int t = 0; t < nb_eff; ++t) {
        const float yt_t = __shfl_sync(0xffffffffu, y_reg, t);
        if (t <= lane && lane < nb_eff) z_reg = fmaf(yt_t, sm_T[t][lane], z_reg);
    }
    for (int s = 0; s < nb_eff; ++s) {
        const float zs = -__shfl_sync(0xffffffffu, z_reg, s);
        const float *vs = V + (size_t)s * (size_t)hd + (size_t)base_lo;
        if (lane < m) u0 = fmaf(zs, vs[lane], u0);
        if (lane + 32 < m) u1 = fmaf(zs, vs[lane + 32], u1);
        if (lane + 64 < m) u2 = fmaf(zs, vs[lane + 64], u2);
        if (lane + 96 < m) u3 = fmaf(zs, vs[lane + 96], u3);
        if (lane + 128 < m) u4 = fmaf(zs, vs[lane + 128], u4);
        if (lane + 160 < m) u5 = fmaf(zs, vs[lane + 160], u5);
        if (lane + 192 < m) u6 = fmaf(zs, vs[lane + 192], u6);
        if (lane + 224 < m) u7 = fmaf(zs, vs[lane + 224], u7);
    }
    if (lane < m) urow[lane] = u0;
    if (lane + 32 < m) urow[lane + 32] = u1;
    if (lane + 64 < m) urow[lane + 64] = u2;
    if (lane + 96 < m) urow[lane + 96] = u3;
    if (lane + 128 < m) urow[lane + 128] = u4;
    if (lane + 160 < m) urow[lane + 160] = u5;
    if (lane + 192 < m) urow[lane + 192] = u6;
    if (lane + 224 < m) urow[lane + 224] = u7;
}

static constexpr int kStedcLeaf = 16;

/* Zero-extra-VRAM SoA workspace inside tmp (ws_f64 + 2*nn per head).
 * Fits hd=32 (uses tmp[0..511] after leaf_qr consumes d_in/e_in; scale_s stays at tmp[2*kMaxDim])
 * and hd>=64 (uses tmp[3*kMaxDim+2*hd..]). d_work/e_split sit at tmp[3*kMaxDim..+2*hd]. */
struct StedcWs {
    double *d_work;
    double *e_split;
    double *da;
    double *za;
    double *z2;
    double *orig;
    double *tau;
    double *zhat;
    double *rho;
    double *znorm2;
    uint16_t *perm;
    int *active_k;
    int *skip;
};

__device__ __forceinline__ StedcWs stedc_ws(double *tmp, int hd) {
    const int nm_cap = hd / 32;
    StedcWs w;
    w.d_work = tmp + 3 * kMaxDim;
    w.e_split = w.d_work + hd;
    double *soa = (hd == kWarp) ? tmp : (w.e_split + hd);
    w.da = soa;
    w.za = soa + hd;
    w.z2 = soa + 2 * hd;
    w.orig = soa + 3 * hd;
    w.tau = soa + 4 * hd;
    w.zhat = soa + 5 * hd;
    w.rho = soa + 6 * hd;
    w.znorm2 = w.rho + nm_cap;
    double *tail = w.znorm2 + nm_cap;
    w.perm = (uint16_t *)tail;
    w.active_k = (int *)(tail + ((hd + 3) / 4));
    w.skip = w.active_k + nm_cap;
    return w;
}

__global__ __launch_bounds__(32) void derived_kv_stedc_leaf_k(KvFitCovArgs a) {
    const int leaf = (int)blockIdx.x;
    const int kvh = (int)blockIdx.y;
    const int lane = (int)threadIdx.x;
    int skip = 0;
    if (lane == 0) skip = status_has_error(a.status);
    skip = __shfl_sync(0xffffffffu, skip, 0);
    if (skip) return;

    const int hd = a.head_dim;
    const int nn = hd * hd;
    double *tmp = a.ws_f64 + (size_t)kvh * 3u * (size_t)nn + 2u * (size_t)nn;
    const double scale_s = tmp[2 * kMaxDim];
    const StedcWs w = stedc_ws(tmp, hd);
    const int off = leaf * kStedcLeaf;
    const int m = (off + kStedcLeaf <= hd) ? kStedcLeaf : (hd - off);
    if (!(scale_s > 0.0)) {
        if (lane < m) {
            w.d_work[off + lane] = 0.0;
            w.e_split[off + lane] = 0.0;
        }
        return;
    }

    float *qa = a.ws_f32 + (size_t)kvh * 2u * (size_t)nn;
    float *qb = a.fwd_out + (size_t)kvh * (size_t)nn;
    /* Zero off-diagonal entries of both ping-pong buffers (no separate cudaMemset). */
    for (int i = 0; i < m; ++i) {
        float *ra = qa + (size_t)(off + i) * (size_t)hd;
        float *rb = qb + (size_t)(off + i) * (size_t)hd;
        for (int c = lane; c < hd; c += 32) {
            if (c < off || c >= off + m) {
                ra[c] = 0.f;
                rb[c] = 0.f;
            }
        }
    }

    __shared__ float sm_d[kStedcLeaf];
    __shared__ float sm_e[kStedcLeaf];
    __shared__ float sm_c[kStedcLeaf];
    __shared__ float sm_s[kStedcLeaf];
    __shared__ float sm_q[kStedcLeaf][kStedcLeaf];

    if (lane < m) {
        double dv = tmp[off + lane];
        if (lane == 0 && off > 0) {
            const double bl = tmp[kMaxDim + off - 1];
            const double dl = tmp[off - 1];
            const double dr = tmp[off];
            if (fabs(bl) > 1e-12 * (fabs(dl) + fabs(dr)) && fabs(bl) > 1e-30) {
                dv -= fabs(bl);
            }
        }
        if (lane == m - 1 && off + m < hd) {
            const double br = tmp[kMaxDim + off + m - 1];
            const double dl = tmp[off + m - 1];
            const double dr = tmp[off + m];
            if (fabs(br) > 1e-12 * (fabs(dl) + fabs(dr)) && fabs(br) > 1e-30) {
                dv -= fabs(br);
                w.e_split[off + m - 1] = br;
            } else {
                w.e_split[off + m - 1] = 0.0;
            }
        } else if (lane < m - 1) {
            w.e_split[off + lane] = 0.0;
        }
        sm_d[lane] = (float)dv;
        sm_e[lane] = (lane < m - 1) ? (float)tmp[kMaxDim + off + lane] : 0.f;
        for (int i = 0; i < m; ++i) sm_q[i][lane] = (i == lane) ? 1.f : 0.f;
    }
    __syncwarp(0xffffffffu);

    for (int l = 0; l < m; ++l) {
        int iter = 0;
        for (;;) {
            int mm = l;
            int stop_i = l - 1;
            if (lane == 0) {
                for (; mm < m - 1; ++mm) {
                    const float dd = fabsf(sm_d[mm]) + fabsf(sm_d[mm + 1]);
                    if (fabsf(sm_e[mm]) <= 1e-7f * dd || fabsf(sm_e[mm]) <= 1e-30f) break;
                }
                if (mm != l) {
                    if (++iter > 64) {
                        mm = -2;
                        atomicOr(a.status, kStatusInvalidStepState);
                    } else {
                        float g = (sm_d[l + 1] - sm_d[l]) / (2.f * sm_e[l]);
                        float r = safe_hypot_f(g, 1.f);
                        g = sm_d[mm] - sm_d[l] + sm_e[l] / (g + ((g >= 0.f) ? r : -r));
                        float s = 1.f, c = 1.f, p = 0.f;
                        for (int i = mm - 1; i >= l; --i) {
                            const float ei = sm_e[i];
                            const float f = s * ei;
                            const float b = c * ei;
                            givens_f(f, g, &c, &s, &r);
                            sm_e[i + 1] = r;
                            if (r == 0.f) {
                                sm_d[i + 1] -= p;
                                sm_e[mm] = 0.f;
                                stop_i = i;
                                break;
                            }
                            g = sm_d[i + 1] - p;
                            r = (sm_d[i] - g) * s + 2.f * c * b;
                            p = s * r;
                            sm_d[i + 1] = g + p;
                            g = c * r - b;
                            sm_c[i] = c;
                            sm_s[i] = s;
                        }
                        if (stop_i < l) {
                            sm_d[l] -= p;
                            sm_e[l] = g;
                            sm_e[mm] = 0.f;
                        }
                    }
                }
            }
            mm = __shfl_sync(0xffffffffu, mm, 0);
            if (mm == -2) return;
            if (mm == l) break;
            stop_i = __shfl_sync(0xffffffffu, stop_i, 0);
            const int i_end = (stop_i >= l) ? (stop_i + 1) : l;
            __syncwarp(0xffffffffu);
            if (lane < m && mm - 1 >= i_end) {
                float qi1 = sm_q[lane][mm];
                for (int i = mm - 1; i >= i_end; --i) {
                    const float cf = sm_c[i];
                    const float sf = sm_s[i];
                    const float qi = sm_q[lane][i];
                    sm_q[lane][i + 1] = sf * qi + cf * qi1;
                    qi1 = cf * qi - sf * qi1;
                }
                sm_q[lane][i_end] = qi1;
            }
            __syncwarp(0xffffffffu);
        }
    }
    if (lane < m) {
        w.d_work[off + lane] = (double)sm_d[lane];
        for (int i = 0; i < m; ++i) {
            qa[(size_t)(off + i) * (size_t)hd + (size_t)(off + lane)] = sm_q[i][lane];
        }
    }
}

__global__ __launch_bounds__(256) void derived_kv_stedc_deflate_k(KvFitCovArgs a, int half_n,
                                                                  int q_in_fwd) {
    const int midx = (int)blockIdx.x;
    const int kvh = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    __shared__ int sm_skip;
    if (tid == 0) sm_skip = status_has_error(a.status);
    __syncthreads();
    if (sm_skip) return;

    const int hd = a.head_dim;
    const int nn = hd * hd;
    double *tmp = a.ws_f64 + (size_t)kvh * 3u * (size_t)nn + 2u * (size_t)nn;
    const double scale_s = tmp[2 * kMaxDim];
    if (!(scale_s > 0.0)) return;
    const StedcWs w = stedc_ws(tmp, hd);
    const int n1 = half_n;
    const int off = midx * (2 * half_n);
    if (off + n1 >= hd) {
        if (tid == 0) {
            w.skip[midx] = 1;
            w.active_k[midx] = 0;
        }
        return;
    }
    const double beta = w.e_split[off + n1 - 1];
    if (beta == 0.0) {
        if (tid == 0) {
            w.skip[midx] = 1;
            w.active_k[midx] = 0;
        }
        return;
    }
    const int n2 = (off + 2 * half_n <= hd) ? half_n : (hd - (off + n1));
    const int n = n1 + n2;
    float *Q = (q_in_fwd ? a.fwd_out : a.ws_f32) +
               (size_t)kvh * (q_in_fwd ? (size_t)nn : (2u * (size_t)nn));

    __shared__ double sm_d[kMaxDim];
    __shared__ double sm_z[kMaxDim];
    __shared__ double sm_sval[kMaxDim];
    __shared__ int sm_idx[kMaxDim];
    __shared__ int sm_act[kMaxDim];
    __shared__ int sm_gi[kMaxDim];
    __shared__ int sm_gj[kMaxDim];
    __shared__ float sm_gc[kMaxDim];
    __shared__ float sm_gs[kMaxDim];
    __shared__ int sm_ngiv;

    const double sgn = (beta >= 0.0) ? 1.0 : -1.0;
    const double rho = 2.0 * fabs(beta);
    const double inv_s2 = 0.7071067811865475244;
    if (tid < n) {
        const double dv = w.d_work[off + tid];
        sm_d[tid] = dv;
        sm_sval[tid] = dv;
        sm_z[tid] = (tid < n1) ? (sgn * (double)Q[(size_t)(off + n1 - 1) * (size_t)hd +
                                                  (size_t)(off + tid)] *
                                  inv_s2)
                               : ((double)Q[(size_t)(off + n1) * (size_t)hd +
                                            (size_t)(off + tid)] *
                                  inv_s2);
        sm_idx[tid] = tid;
    } else {
        sm_sval[tid] = INFINITY;
        sm_idx[tid] = tid;
    }
    __syncthreads();

    int p2 = 1;
    while (p2 < n) p2 <<= 1;
    for (int k = 2; k <= p2; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            if (tid < p2) {
                const int ixj = tid ^ j;
                if (ixj > tid) {
                    const bool asc = ((tid & k) == 0);
                    const double va = sm_sval[tid], vb = sm_sval[ixj];
                    const int ia = sm_idx[tid], ib = sm_idx[ixj];
                    if (asc ? ((va > vb) || (va == vb && ia > ib))
                            : ((va < vb) || (va == vb && ia < ib))) {
                        sm_sval[tid] = vb;
                        sm_sval[ixj] = va;
                        sm_idx[tid] = ib;
                        sm_idx[ixj] = ia;
                    }
                }
            }
            __syncthreads();
        }
    }

    if (tid == 0) {
        sm_ngiv = -1;
        double dmax = 0.0, zmax = 0.0;
        for (int i = 0; i < n; ++i) {
            dmax = fmax(dmax, fabs(sm_d[i]));
            zmax = fmax(zmax, fabs(sm_z[i]));
        }
        const double tol = 8.0 * 1.1920928955078125e-7 * fmax(dmax, 1e-30);
        const double ztol = 8.0 * 1.1920928955078125e-7 * fmax(dmax, zmax);
        for (int i = 0; i < n; ++i) {
            sm_act[i] = (rho * fabs(sm_z[sm_idx[i]]) > ztol) ? 1 : 0;
        }
        int ngiv = 0;
        int prev = -1;
        int failed = 0;
        for (int i = 0; i < n; ++i) {
            if (!sm_act[i]) continue;
            if (prev >= 0) {
                const int ip = sm_idx[prev];
                const int ic = sm_idx[i];
                if (fabs(sm_d[ic] - sm_d[ip]) <= tol) {
                    const double zp = sm_z[ip];
                    const double zc = sm_z[ic];
                    const double r = hypot(zp, zc);
                    if (!(r > 0.0) || !isfinite(r)) {
                        atomicOr(a.status, kStatusInvalidStepState);
                        sm_ngiv = -1;
                        w.skip[midx] = 1;
                        w.active_k[midx] = 0;
                        failed = 1;
                        break;
                    }
                    sm_z[ip] = 0.0;
                    sm_z[ic] = r;
                    sm_act[prev] = 0;
                    sm_gi[ngiv] = ip;
                    sm_gj[ngiv] = ic;
                    sm_gc[ngiv] = (float)(zc / r);
                    sm_gs[ngiv] = (float)(zp / r);
                    ++ngiv;
                }
            }
            if (sm_act[i]) prev = i;
        }
        if (!failed && !status_has_error(a.status)) {
            sm_ngiv = ngiv;
            int k = 0;
            double zn2 = 0.0;
            for (int i = 0; i < n; ++i) {
                if (sm_act[i]) {
                    const int ii = sm_idx[i];
                    w.da[off + k] = sm_d[ii];
                    w.za[off + k] = sm_z[ii];
                    const double zv2 = sm_z[ii] * sm_z[ii];
                    w.z2[off + k] = zv2;
                    zn2 += zv2;
                    w.perm[off + k] = (uint16_t)ii;
                    ++k;
                }
            }
            int dpos = k;
            for (int i = 0; i < n; ++i) {
                if (!sm_act[i]) {
                    const int ii = sm_idx[i];
                    w.perm[off + dpos++] = (uint16_t)ii;
                    w.d_work[off + ii] = sm_d[ii];
                }
            }
            w.rho[midx] = rho;
            w.znorm2[midx] = zn2;
            w.active_k[midx] = k;
            w.skip[midx] = (k == 0) ? 1 : 0;
        }
    }
    __syncthreads();
    const int ngiv = sm_ngiv;
    if (ngiv > 0 && tid < n) {
        float *qrow = Q + (size_t)(off + tid) * (size_t)hd + (size_t)off;
        for (int g = 0; g < ngiv; ++g) {
            const int ip = sm_gi[g];
            const int ic = sm_gj[g];
            const float cf = sm_gc[g];
            const float sf = sm_gs[g];
            const float qp = qrow[ip];
            const float qc = qrow[ic];
            qrow[ip] = cf * qp - sf * qc;
            qrow[ic] = sf * qp + cf * qc;
        }
    }
}

/* 1 warp per active root (4 warps/CTA): <= 8 register-cached terms/lane, f32 Newton + f64 polish. */
__global__ __launch_bounds__(128) void derived_kv_stedc_secular_k(KvFitCovArgs a, int half_n) {
    const int tid = (int)threadIdx.x;
    __shared__ int sm_skip;
    if (tid == 0) sm_skip = status_has_error(a.status);
    __syncthreads();
    if (sm_skip) return;

    const int w_in_b = tid >> 5;
    const int lane = tid & 31;
    const int p = (int)blockIdx.x * 4 + w_in_b;
    const int midx = (int)blockIdx.y;
    const int kvh = (int)blockIdx.z;
    const int hd = a.head_dim;
    const int nn = hd * hd;
    double *tmp = a.ws_f64 + (size_t)kvh * 3u * (size_t)nn + 2u * (size_t)nn;
    if (!(tmp[2 * kMaxDim] > 0.0)) return;
    const StedcWs w = stedc_ws(tmp, hd);
    const int off = midx * (2 * half_n);
    if (off + half_n >= hd || w.skip[midx]) return;
    const int k = w.active_k[midx];
    if (p >= k) return;

    const double *da = w.da + off;
    const double *z2 = w.z2 + off;
    const double rho = w.rho[midx];
    const double da_p = da[p];
    double origin, lo, hi;
    if (p == k - 1) {
        origin = da_p;
        lo = 0.0;
        hi = rho * w.znorm2[midx] * 1.000001 + 1e-300;
    } else {
        const double da_p1 = da[p + 1];
        const double mid = 0.5 * (da_p1 - da_p);
        double fm = 0.0;
        for (int j = lane; j < k; j += 32) {
            fm += (rho * z2[j]) * fast_rcp_f64((da[j] - da_p) - mid);
        }
#pragma unroll
        for (int s = 16; s > 0; s >>= 1) fm += __shfl_down_sync(0xffffffffu, fm, s);
        fm = __shfl_sync(0xffffffffu, 1.0 + fm, 0);
        if (fm >= 0.0) {
            origin = da_p;
            lo = 0.0;
            hi = mid;
        } else {
            origin = da_p1;
            lo = -mid;
            hi = 0.0;
        }
    }

    double r_d0[8];
    double r_rz2[8];
    float f_d0[8];
    float f_rz2[8];
    int nj = 0;
    for (int j = lane; j < k && nj < 8; j += 32, ++nj) {
        const double d0 = da[j] - origin;
        const double rz = rho * z2[j];
        r_d0[nj] = d0;
        r_rz2[nj] = rz;
        f_d0[nj] = (float)d0;
        f_rz2[nj] = (float)rz;
    }

    float lo_f = (float)lo, hi_f = (float)hi;
    float tau_f = 0.5f * (lo_f + hi_f);
    if (hi_f - lo_f > 2e-7f * ((float)fabs(origin) + fabsf(tau_f))) {
        for (int it = 0; it < 20; ++it) {
            float f = 0.f, df = 0.f;
            for (int t = 0; t < nj; ++t) {
                const float inv = 1.f / (f_d0[t] - tau_f);
                const float term = f_rz2[t] * inv;
                f += term;
                df += term * inv;
            }
#pragma unroll
            for (int s = 16; s > 0; s >>= 1) {
                f += __shfl_down_sync(0xffffffffu, f, s);
                df += __shfl_down_sync(0xffffffffu, df, s);
            }
            int stop = 0;
            if (lane == 0) {
                f += 1.f;
                if (f < 0.f) {
                    if (tau_f > lo_f) lo_f = tau_f;
                } else if (f > 0.f) {
                    if (tau_f < hi_f) hi_f = tau_f;
                } else {
                    stop = 1;
                }
                if (!stop) {
                    const float wd = hi_f - lo_f;
                    float nxt = (df > 0.f && isfinite(f) && isfinite(df)) ? (tau_f - f / df)
                                                                          : (0.5f * (lo_f + hi_f));
                    if (!(nxt > lo_f && nxt < hi_f) || fabsf(nxt - tau_f) > 0.5f * wd) {
                        nxt = 0.5f * (lo_f + hi_f);
                    }
                    if (fabsf(nxt - tau_f) <= 2e-6f * ((float)fabs(origin) + fabsf(tau_f))) {
                        stop = 1;
                    }
                    tau_f = nxt;
                }
            }
            tau_f = __shfl_sync(0xffffffffu, tau_f, 0);
            if (__shfl_sync(0xffffffffu, stop, 0)) break;
        }
    }

    double tau = (double)tau_f;
    if (!(tau > lo && tau < hi)) tau = 0.5 * (lo + hi);
    if (tau != lo && tau != hi) {
        for (int it = 0; it < 64; ++it) {
            double f = 0.0, df = 0.0;
            for (int t = 0; t < nj; ++t) {
                const double inv = fast_rcp_f64(r_d0[t] - tau);
                const double term = r_rz2[t] * inv;
                f += term;
                df += term * inv;
            }
#pragma unroll
            for (int s = 16; s > 0; s >>= 1) {
                f += __shfl_down_sync(0xffffffffu, f, s);
                df += __shfl_down_sync(0xffffffffu, df, s);
            }
            int stop = 0;
            if (lane == 0) {
                f += 1.0;
                if (f < 0.0) {
                    if (tau > lo) lo = tau;
                } else if (f > 0.0) {
                    if (tau < hi) hi = tau;
                } else if (f == 0.0) {
                    stop = 1;
                } else {
                    atomicOr(a.status, kStatusInvalidStepState);
                    stop = 1;
                }
                if (!stop) {
                    double nxt = (isfinite(f) && isfinite(df) && df > 0.0)
                                     ? (tau - f * fast_rcp_f64(df))
                                     : (0.5 * (lo + hi));
                    if (!(nxt > lo && nxt < hi)) nxt = 0.5 * (lo + hi);
                    const double tol_s = 16.0 * 2.220446049250313e-16 * (fabs(origin) + fabs(tau));
                    if (fabs(nxt - tau) <= tol_s || (hi - lo <= tol_s)) {
                        stop = 1;
                    }
                    tau = nxt;
                }
            }
            tau = __shfl_sync(0xffffffffu, tau, 0);
            if (__shfl_sync(0xffffffffu, stop, 0)) break;
        }
    }
    if (lane == 0) {
        w.orig[off + p] = origin;
        w.tau[off + p] = tau;
        w.d_work[off + (int)w.perm[off + p]] = origin + tau;
    }
}

__global__ __launch_bounds__(32) void derived_kv_stedc_zhat_k(KvFitCovArgs a, int half_n) {
    const int lane = (int)threadIdx.x;
    int skip = 0;
    if (lane == 0) skip = status_has_error(a.status);
    skip = __shfl_sync(0xffffffffu, skip, 0);
    if (skip) return;

    const int i = (int)blockIdx.x * 32 + lane;
    const int midx = (int)blockIdx.y;
    const int kvh = (int)blockIdx.z;
    const int hd = a.head_dim;
    const int nn = hd * hd;
    double *tmp = a.ws_f64 + (size_t)kvh * 3u * (size_t)nn + 2u * (size_t)nn;
    if (!(tmp[2 * kMaxDim] > 0.0)) return;
    const StedcWs w = stedc_ws(tmp, hd);
    const int off = midx * (2 * half_n);
    if (off + half_n >= hd || w.skip[midx]) return;
    const int k = w.active_k[midx];
    if (i >= k) return;

    const double *da = w.da + off;
    const double *orig = w.orig + off;
    const double *tau = w.tau + off;
    const double di = da[i];
    double mant = 1.0;
    int exp_acc = 0;
    for (int j0 = 0; j0 < k; j0 += 8) {
        const int jend = (j0 + 8 < k) ? (j0 + 8) : k;
        double num_p = 1.0, den_p = 1.0;
        for (int j = j0; j < jend; ++j) {
            num_p *= fabs((di - orig[j]) - tau[j]);
            if (j != i) den_p *= fabs(da[j] - di);
        }
        mant *= num_p * fast_rcp_f64(den_p);
        if (mant > 1e60 || (mant > 0.0 && mant < 1e-60)) {
            int e = 0;
            mant = frexp(mant, &e);
            exp_acc += e;
        }
    }
    mant *= fast_rcp_f64(w.rho[midx]);
    const double val = ldexp(mant, exp_acc);
    w.zhat[off + i] = (w.za[off + i] >= 0.0 ? 1.0 : -1.0) * sqrt(fmax(val, 0.0));
}

__global__ __launch_bounds__(32) void derived_kv_stedc_mmat_k(KvFitCovArgs a, int half_n) {
    const int lane = (int)threadIdx.x;
    int skip = 0;
    if (lane == 0) skip = status_has_error(a.status);
    skip = __shfl_sync(0xffffffffu, skip, 0);
    if (skip) return;

    const int p = (int)blockIdx.x * 32 + lane;
    const int midx = (int)blockIdx.y;
    const int kvh = (int)blockIdx.z;
    const int hd = a.head_dim;
    const int nn = hd * hd;
    double *tmp = a.ws_f64 + (size_t)kvh * 3u * (size_t)nn + 2u * (size_t)nn;
    if (!(tmp[2 * kMaxDim] > 0.0)) return;
    const StedcWs w = stedc_ws(tmp, hd);
    const int off = midx * (2 * half_n);
    if (off + half_n >= hd || w.skip[midx]) return;
    const int k = w.active_k[midx];

    __shared__ double sm_da[kMaxDim];
    __shared__ float sm_zh[kMaxDim];
    for (int j = lane; j < k; j += 32) {
        sm_da[j] = w.da[off + j];
        sm_zh[j] = (float)w.zhat[off + j];
    }
    __syncwarp(0xffffffffu);
    if (p >= k) return;

    float *M = a.inv_out + (size_t)kvh * (size_t)nn;
    const double op = w.orig[off + p];
    const double tp = w.tau[off + p];
    float nrm2 = 0.f;
    for (int j = 0; j < k; ++j) {
        const float v = sm_zh[j] / (float)((sm_da[j] - op) - tp);
        M[(size_t)(off + j) * (size_t)hd + (size_t)(off + p)] = v;
        nrm2 = fmaf(v, v, nrm2);
    }
    const float inv_n = rsqrtf(fmaxf(nrm2, 1e-36f));
    for (int j = 0; j < k; ++j) {
        M[(size_t)(off + j) * (size_t)hd + (size_t)(off + p)] *= inv_n;
    }
}

__global__ __launch_bounds__(256) void derived_kv_stedc_gemm_k(KvFitCovArgs a, int half_n,
                                                               int q_in_fwd) {
    const int tid = (int)threadIdx.x;
    __shared__ int sm_skip;
    if (tid == 0) sm_skip = status_has_error(a.status);
    __syncthreads();
    if (sm_skip) return;

    const int hd = a.head_dim;
    const int nn = hd * hd;
    const int gt = (2 * half_n + 15) / 16;
    const int midx = (int)blockIdx.y / gt;
    const int r_blk = (int)blockIdx.y % gt;
    const int kvh = (int)blockIdx.z;
    double *tmp = a.ws_f64 + (size_t)kvh * 3u * (size_t)nn + 2u * (size_t)nn;
    if (!(tmp[2 * kMaxDim] > 0.0)) return;
    const StedcWs w = stedc_ws(tmp, hd);
    const int off = midx * (2 * half_n);
    const int n = (off + 2 * half_n <= hd) ? (2 * half_n) : (hd - off);

    const float *Qin = (q_in_fwd ? a.fwd_out : a.ws_f32) +
                       (size_t)kvh * (q_in_fwd ? (size_t)nn : (2u * (size_t)nn));
    float *Qout = (q_in_fwd ? a.ws_f32 : a.fwd_out) +
                  (size_t)kvh * (q_in_fwd ? (2u * (size_t)nn) : (size_t)nn);
    const float *M = a.inv_out + (size_t)kvh * (size_t)nn;

    const int tx = tid & 15;
    const int ty = tid >> 4;
    const int r = r_blk * 16 + ty;
    const int p = (int)blockIdx.x * 16 + tx;
    if (off + half_n >= hd || w.skip[midx]) {
        if (r < n && p < n) {
            Qout[(size_t)(off + r) * (size_t)hd + (size_t)(off + p)] =
                Qin[(size_t)(off + r) * (size_t)hd + (size_t)(off + p)];
        }
        return;
    }

    const int k = w.active_k[midx];
    const uint16_t *perm = w.perm + off;
    __shared__ float sm_q[16][16];
    __shared__ float sm_m[16][16];
    float acc = 0.f;
    const bool active_col = (p < k);
    for (int j0 = 0; j0 < k; j0 += 16) {
        const int jc_q = j0 + tx;
        const int jr_m = j0 + ty;
        sm_q[ty][tx] =
            (r < n && jc_q < k)
                ? Qin[(size_t)(off + r) * (size_t)hd + (size_t)(off + (int)perm[jc_q])]
                : 0.f;
        sm_m[ty][tx] = (active_col && jr_m < k)
                           ? M[(size_t)(off + jr_m) * (size_t)hd + (size_t)(off + p)]
                           : 0.f;
        __syncthreads();
        if (r < n && active_col) {
#pragma unroll
            for (int t = 0; t < 16; ++t) acc = fmaf(sm_q[ty][t], sm_m[t][tx], acc);
        }
        __syncthreads();
    }
    if (r < n && p < n) {
        const int dst_col = (int)perm[p];
        Qout[(size_t)(off + r) * (size_t)hd + (size_t)(off + dst_col)] =
            active_col ? acc : Qin[(size_t)(off + r) * (size_t)hd + (size_t)(off + dst_col)];
    }
}

/* UT_out = Q^T * UT_in into inv_out (coalesced loads of both Q and UT_in). */
__global__ __launch_bounds__(256) void derived_kv_stedc_ut_gemm_k(KvFitCovArgs a, int q_in_fwd) {
    const int tid = (int)threadIdx.x;
    __shared__ int sm_skip;
    if (tid == 0) sm_skip = status_has_error(a.status);
    __syncthreads();
    if (sm_skip) return;

    const int hd = a.head_dim;
    const int nn = hd * hd;
    const int kvh = (int)blockIdx.z;
    const double *tmp = a.ws_f64 + (size_t)kvh * 3u * (size_t)nn + 2u * (size_t)nn;
    if (!(tmp[2 * kMaxDim] > 0.0)) return;

    const float *Q = (q_in_fwd ? a.fwd_out : a.ws_f32) +
                     (size_t)kvh * (q_in_fwd ? (size_t)nn : (2u * (size_t)nn));
    const float *UT_in = a.ws_f32 + (size_t)kvh * 2u * (size_t)nn + (size_t)nn;
    float *UT_out = a.inv_out + (size_t)kvh * (size_t)nn;

    const int tx = tid & 15;
    const int ty = tid >> 4;
    const int p_tile = (int)blockIdx.y * 16;
    const int c_tile = (int)blockIdx.x * 16;
    const int p = p_tile + ty;
    const int c = c_tile + tx;
    __shared__ float sm_q[16][16];
    __shared__ float sm_u[16][16];
    float acc = 0.f;
    for (int i0 = 0; i0 < hd; i0 += 16) {
        sm_q[ty][tx] = Q[(size_t)(i0 + ty) * (size_t)hd + (size_t)(p_tile + tx)];
        sm_u[ty][tx] = UT_in[(size_t)(i0 + ty) * (size_t)hd + (size_t)c];
        __syncthreads();
#pragma unroll
        for (int t = 0; t < 16; ++t) acc = fmaf(sm_q[t][ty], sm_u[t][tx], acc);
        __syncthreads();
    }
    UT_out[(size_t)p * (size_t)hd + (size_t)c] = acc;
}

/* Copy UT_out from inv_out back to UT + sort eigenvalues ascending into sigma_out & ord_d. */
__global__ __launch_bounds__(256) void derived_kv_stedc_finish_ut_k(KvFitCovArgs a) {
    const int tid = (int)threadIdx.x;
    const int kvh = (int)blockIdx.x;
    __shared__ int sm_skip;
    if (tid == 0) sm_skip = status_has_error(a.status);
    __syncthreads();
    if (sm_skip) return;

    const int hd = a.head_dim;
    const int nn = hd * hd;
    double *tmp = a.ws_f64 + (size_t)kvh * 3u * (size_t)nn + 2u * (size_t)nn;
    const double scale_s = tmp[2 * kMaxDim];
    const StedcWs w = stedc_ws(tmp, hd);
    if (scale_s > 0.0) {
        const float *UT_out = a.inv_out + (size_t)kvh * (size_t)nn;
        float *UT = a.ws_f32 + (size_t)kvh * 2u * (size_t)nn + (size_t)nn;
        for (int idx = tid; idx < nn; idx += 256) UT[idx] = UT_out[idx];
    }

    __shared__ double sm_lam[kMaxDim];
    __shared__ uint16_t sm_ord[kMaxDim];
    if (tid < hd) {
        sm_lam[tid] = w.d_work[tid] * scale_s;
        sm_ord[tid] = (uint16_t)tid;
    } else {
        sm_lam[tid] = INFINITY;
        sm_ord[tid] = (uint16_t)tid;
    }
    __syncthreads();

    int p2 = 1;
    while (p2 < hd) p2 <<= 1;
    for (int k = 2; k <= p2; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            if (tid < p2) {
                const int ixj = tid ^ j;
                if (ixj > tid) {
                    const bool asc = ((tid & k) == 0);
                    const double va = sm_lam[tid], vb = sm_lam[ixj];
                    const uint16_t ia = sm_ord[tid], ib = sm_ord[ixj];
                    if (asc ? ((va > vb) || (va == vb && ia > ib))
                            : ((va < vb) || (va == vb && ia < ib))) {
                        sm_lam[tid] = vb;
                        sm_lam[ixj] = va;
                        sm_ord[tid] = ib;
                        sm_ord[ixj] = ia;
                    }
                }
            }
            __syncthreads();
        }
    }

    int bad = 0;
    if (tid < hd) {
        const double raw_l = sm_lam[tid];
        if (!isfinite(raw_l)) bad = 1;
        const double lv = raw_l > 1e-30 ? raw_l : 1e-30;
        const float sv = (float)sqrt(lv);
        if (!isfinite(sv)) bad = 1;
        a.sigma_out[(size_t)kvh * (size_t)hd + (size_t)tid] = sv;
        /* Safe: all threads loaded w.d_work into sm_lam before the barrier above. */
        tmp[3 * kMaxDim + tid] = (double)sm_ord[tid];
    }
    if (__syncthreads_or(bad)) {
        if (tid == 0) atomicOr(a.status, kStatusInvalidStepState);
    }
}

/* 16x16 tiled df32 fwd = L * U, inv = U^T * Linv, and V gain_den (sm_u padded to 17). */
__global__ __launch_bounds__(256) void derived_kv_fit_finish_k(KvFitCovArgs a) {
    const int kvh = (int)blockIdx.z;
    const int tid = (int)threadIdx.x;
    __shared__ int sm_skip;
    if (tid == 0) sm_skip = status_has_error(a.status);
    __syncthreads();
    if (sm_skip) return;

    const int hd = a.head_dim;
    const int nn = hd * hd;
    const float2 *L = (const float2 *)(a.ws_f64 + (size_t)kvh * 3u * (size_t)nn);
    const float2 *Linv = L + (size_t)nn;
    const double *ord_d = a.ws_f64 + (size_t)kvh * 3u * (size_t)nn + 2u * (size_t)nn + 3 * kMaxDim;
    const float *UT = a.ws_f32 + (size_t)kvh * 2u * (size_t)nn + (size_t)nn;
    float *fwd_out = a.fwd_out + (size_t)kvh * (size_t)nn;
    float *inv_out = a.inv_out + (size_t)kvh * (size_t)nn;

    const int tx = tid & 15;
    const int ty = tid >> 4;
    const int i_tile = (int)blockIdx.y * 16;
    const int c_tile = (int)blockIdx.x * 16;
    const int i = i_tile + ty;
    const int c = c_tile + tx;
    const int u_row_c_ty = (c_tile + ty < hd) ? (int)ord_d[c_tile + ty] : 0;
    const int u_row_i = (i < hd) ? (int)ord_d[i] : 0;

    __shared__ float2 sm_m[16][16];
    __shared__ float sm_u[16][17];

    float2 f_acc = make_float2(0.f, 0.f);
    for (int k0 = 0; k0 < i_tile + 16 && k0 < hd; k0 += 16) {
        const int kl = k0 + tx;
        sm_m[ty][tx] = (i < hd && kl <= i) ? L[(size_t)i * (size_t)hd + (size_t)kl]
                                           : make_float2(0.f, 0.f);
        sm_u[ty][tx] =
            (c_tile + ty < hd && kl < hd) ? UT[(size_t)u_row_c_ty * (size_t)hd + (size_t)kl] : 0.f;
        __syncthreads();
#pragma unroll
        for (int t = 0; t < 16; ++t) df_mac_f32(sm_m[ty][t], sm_u[tx][t], f_acc.x, f_acc.y);
        __syncthreads();
    }

    float2 i_acc = make_float2(0.f, 0.f);
    for (int k0 = c_tile; k0 < hd; k0 += 16) {
        const int ku = k0 + tx;
        const int kl = k0 + ty;
        sm_u[ty][tx] = (i < hd && ku < hd) ? UT[(size_t)u_row_i * (size_t)hd + (size_t)ku] : 0.f;
        sm_m[ty][tx] = (kl < hd && c < hd && kl >= c) ? Linv[(size_t)kl * (size_t)hd + (size_t)c]
                                                      : make_float2(0.f, 0.f);
        __syncthreads();
#pragma unroll
        for (int t = 0; t < 16; ++t) df_mac_f32(sm_m[t][tx], sm_u[ty][t], i_acc.x, i_acc.y);
        __syncthreads();
    }

    int bad = 0;
    if (i < hd && c < hd) {
        const float fv = (float)df_to_f64(f_acc);
        const float iv = (float)df_to_f64(i_acc);
        if (!isfinite(fv) || !isfinite(iv)) bad = 1;
        fwd_out[(size_t)i * (size_t)hd + (size_t)c] = fv;
        inv_out[(size_t)i * (size_t)hd + (size_t)c] = iv;
    }
    if (__syncthreads_or(bad)) {
        if (tid == 0) atomicOr(a.status, kStatusInvalidStepState);
        return;
    }
    if (a.is_v && blockIdx.x == 0 && blockIdx.y == 0 && tid == 0) {
        const float *sig = a.sigma_out + (size_t)kvh * (size_t)hd;
        double den = 0.0;
        for (int d = 0; d < hd; ++d) {
            const double s = (double)sig[d];
            den += s * s;
        }
        const float den_f = (float)den;
        if (!(den > 0.0) || !isfinite(den) || !isfinite(den_f)) {
            atomicOr(a.status, kStatusInvalidStepState);
            a.gain_den_out[kvh] = 0.f;
        } else {
            a.gain_den_out[kvh] = den_f;
        }
    }
}

/* On-device replacement for v_shape reduction + kvq_codec::{fit_bits,pack_perm,pack_table}. */
__global__ void derived_kv_finish_table_k(KvFinishTableArgs a) {
    const int kvh = (int)blockIdx.x;
    const int hd = a.head_dim;
    const int nn = hd * hd;
    const int tid = (int)threadIdx.x;

    const float *mu_h = a.mu + (size_t)kvh * (size_t)hd;
    const float *inv_h = a.inv + (size_t)kvh * (size_t)nn;
    float *sig_h = a.sigma + (size_t)kvh * (size_t)hd;
    float *step_h = a.step_out + (size_t)kvh * (size_t)hd;
    uint8_t *bits_h = a.bits_out + (size_t)kvh * (size_t)hd;
    uint16_t *perm_h = a.perm_out + (size_t)kvh * (size_t)hd;
    signed char *inv8_h = a.inv8_out + (size_t)kvh * (size_t)nn;
    float *aux_h = a.aux_out + (size_t)kvh * 3u * (size_t)hd;

    __shared__ double sm_ideal[kMaxDim];
    __shared__ double sm_red[8];
    __shared__ double sm_lo;
    __shared__ double sm_hi;
    __shared__ double sm_th;
    __shared__ float sm_sig[kMaxDim];
    __shared__ float sm_step[kMaxDim];
    __shared__ uint8_t sm_bits[kMaxDim];
    __shared__ uint16_t sm_perm[kMaxDim];

    const int lane = tid & 31;
    const int warp = tid >> 5;
    int bad = 0;
    if (tid < hd) {
        if (a.is_v) {
            const double *sq_h = a.v_shape_sq + (size_t)kvh * (size_t)a.v_splits * (size_t)hd;
            double sum = 0.0;
            for (int s = 0; s < a.v_splits; ++s) {
                sum += sq_h[(size_t)s * (size_t)hd + (size_t)tid];
            }
            const float sv = (float)sqrt(sum / (double)a.n_tok);
            if (!isfinite(sv) || sv < 0.f) bad = 1;
            sig_h[tid] = sv;
            sm_sig[tid] = sv;
        } else {
            const float sv = sig_h[tid];
            if (!isfinite(sv) || sv < 0.f) bad = 1;
            sm_sig[tid] = sv;
        }
        if (!isfinite(mu_h[tid])) bad = 1;
    }
    if (__syncthreads_or(bad)) {
        if (tid == 0) atomicOr(a.status, kStatusInvalidStepState);
        return;
    }

    /* Parallel water-filling bisection (exact double) + deterministic tie-break / pack_perm. */
    const long long max_bits = 8;
    long long target = llrint((double)a.avg_bits * (double)hd);
    if (target < 0) target = 0;
    if (target > (long long)hd * max_bits) target = (long long)hd * max_bits;
    if (a.uniform_bits == 0) {
        double id = 0.0;
        double l_lo = INFINITY;
        double l_hi = -INFINITY;
        if (tid < hd) {
            const double var = (double)sm_sig[tid] * (double)sm_sig[tid];
            id = 0.5 * log2(var > 1e-30 ? var : 1e-30);
            l_lo = id;
            l_hi = id;
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const double o_lo = __shfl_down_sync(0xffffffffu, l_lo, off);
            const double o_hi = __shfl_down_sync(0xffffffffu, l_hi, off);
            if (o_lo < l_lo) l_lo = o_lo;
            if (o_hi > l_hi) l_hi = o_hi;
        }
        if (lane == 0) sm_red[warp] = l_lo;
        __syncthreads();
        if (tid == 0) {
            double mn = INFINITY;
            for (int w = 0; w < 8; ++w) if (sm_red[w] < mn) mn = sm_red[w];
            sm_lo = mn - 20.0;
        }
        __syncthreads();
        if (lane == 0) sm_red[warp] = l_hi;
        __syncthreads();
        if (tid == 0) {
            double mx = -INFINITY;
            for (int w = 0; w < 8; ++w) if (sm_red[w] > mx) mx = sm_red[w];
            sm_hi = mx + 20.0;
        }
        __syncthreads();
        for (int it = 0; it < 60; ++it) {
            if (tid == 0) sm_th = (sm_lo + sm_hi) * 0.5;
            __syncthreads();
            const double th = sm_th;
            double x = 0.0;
            if (tid < hd) {
                x = id - th;
                if (x < 0.0) x = 0.0;
                if (x > (double)max_bits) x = (double)max_bits;
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) x += __shfl_down_sync(0xffffffffu, x, off);
            if (lane == 0) sm_red[warp] = x;
            __syncthreads();
            if (tid == 0) {
                double sum = 0.0;
                for (int w = 0; w < 8; ++w) sum += sm_red[w];
                if (sum > (double)target)
                    sm_lo = th;
                else
                    sm_hi = th;
            }
            __syncthreads();
        }
        if (tid < hd) {
            const double shifted = id - sm_th;
            sm_ideal[tid] = shifted;
            double r = rint(shifted);
            if (r < 0.0) r = 0.0;
            if (r > (double)max_bits) r = (double)max_bits;
            sm_bits[tid] = (uint8_t)(int)r;
        }
        __syncthreads();
    }
    if (tid == 0) {
        if (a.uniform_bits != 0) {
            double br = rint((double)a.avg_bits);
            if (br < 0.0) br = 0.0;
            if (br > 8.0) br = 8.0;
            const uint8_t ub = (uint8_t)(int)br;
            for (int c = 0; c < hd; ++c) {
                sm_bits[c] = ub;
            }
        } else {
            long long sum = 0;
            for (int c = 0; c < hd; ++c) sum += (long long)sm_bits[c];
            while (sum != target) {
                int best = -1;
                for (int c = 0; c < hd; ++c) {
                    const bool in_range =
                        (sum > target) ? ((int)sm_bits[c] > 0) : ((int)sm_bits[c] < (int)max_bits);
                    if (!in_range) continue;
                    bool better = (best < 0);
                    if (!better) {
                        const double dc = (double)sm_bits[c] - sm_ideal[c];
                        const double db = (double)sm_bits[best] - sm_ideal[best];
                        better = (sum > target) ? (dc > db) : (dc < db);
                    }
                    if (better) best = c;
                }
                if (best < 0) break;
                if (sum > target) {
                    sm_bits[best] = (uint8_t)((int)sm_bits[best] - 1);
                    sum -= 1;
                } else {
                    sm_bits[best] = (uint8_t)((int)sm_bits[best] + 1);
                    sum += 1;
                }
            }
        }
        for (int c = 0; c < hd; ++c) {
            double gs = 0.0;
            switch (sm_bits[c]) {
                case 1: gs = 1.596; break;
                case 2: gs = 0.9957; break;
                case 3: gs = 0.5860; break;
                case 4: gs = 0.3352; break;
                case 5: gs = 0.1881; break;
                case 6: gs = 0.1041; break;
                case 7: gs = 0.0569; break;
                case 8: gs = 0.0308; break;
                default: gs = 0.0; break;
            }
            sm_step[c] = (float)(gs * (double)sm_sig[c]);
            bits_h[c] = sm_bits[c];
            step_h[c] = sm_step[c];
        }
        int out_pos = 0;
        for (int b = 8; b >= 0; --b) {
            for (int c = 0; c < hd; ++c) {
                if ((int)sm_bits[c] == b) {
                    sm_perm[out_pos] = (uint16_t)c;
                    perm_h[out_pos] = (uint16_t)c;
                    ++out_pos;
                }
            }
        }
    }
    __syncthreads();

    /* Parallel pack_table across components (K: [i][c], V: [c][i]). */
    if (tid < hd) {
        const int pc = (int)sm_perm[tid];
        const uint8_t b = sm_bits[pc];
        const float *row = inv_h + (size_t)pc * (size_t)hd;
        float m = 0.f;
        if (b != 0u) {
            for (int i = 0; i < hd; ++i) {
                const float av = fabsf(row[i]);
                if (!isfinite(row[i])) bad = 1;
                if (av > m) m = av;
            }
        }
        const float s = m / 127.f;
        for (int i = 0; i < hd; ++i) {
            signed char q = 0;
            if (s > 0.f) {
                float qf = rintf(row[i] / s);
                if (qf < -127.f) qf = -127.f;
                if (qf > 127.f) qf = 127.f;
                q = (signed char)(int)qf;
            }
            const size_t dst = a.is_v ? ((size_t)tid * (size_t)hd + (size_t)i)
                                      : ((size_t)i * (size_t)hd + (size_t)tid);
            inv8_h[dst] = q;
        }
        const float ax = (b != 0u) ? (sm_step[pc] * s) : 0.f;
        if (!isfinite(ax)) bad = 1;
        aux_h[tid] = ax;
        aux_h[hd + tid] = mu_h[tid];
        aux_h[2 * hd + tid] = (float)b;
    }
    if (__syncthreads_or(bad)) {
        if (tid == 0) atomicOr(a.status, kStatusInvalidStepState);
    }
}

}  // namespace

extern "C" int inference_cuda_derived_kv_fit_cov_launch(
    const inference_cuda_derived_kv_fit_cov_args *in, void *stream, int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (in == NULL || in->mu_f64 == NULL || in->cov_f64 == NULL || in->ws_f64 == NULL ||
            in->ws_f32 == NULL || in->mu_out == NULL || in->fwd_out == NULL || in->inv_out == NULL ||
            in->sigma_out == NULL || in->status == NULL || !aligned_to(in->mu_f64, 8) ||
            !aligned_to(in->cov_f64, 8) || !aligned_to(in->ws_f64, 8) ||
            !aligned_to(in->ws_f32, 4) || !aligned_to(in->mu_out, 4) ||
            !aligned_to(in->fwd_out, 4) || !aligned_to(in->inv_out, 4) ||
            !aligned_to(in->sigma_out, 4) || !aligned_to(in->status, 4)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        if ((in->has_q_gram != 0 && in->has_q_gram != 1) || (in->is_v != 0 && in->is_v != 1)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        if (in->has_q_gram) {
            if (in->q_gram == NULL || !aligned_to(in->q_gram, 8)) {
                return INFERENCE_CUDA_INVALID_ARGUMENT;
            }
        } else if (in->q_gram != NULL) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        if (in->is_v) {
            if (in->gain_den_out == NULL || !aligned_to(in->gain_den_out, 4)) {
                return INFERENCE_CUDA_INVALID_ARGUMENT;
            }
        } else if (in->gain_den_out != NULL) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        if (in->n_tok < 1 || in->n_kv_head < 1 || in->n_kv_head > 65535 || in->head_dim < kWarp ||
            in->head_dim > kMaxDim || (in->head_dim % kWarp) != 0 ||
            !isfinite(in->qcov_reg_eps) || !(in->qcov_reg_eps > 0.f)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        KvFitCovArgs a = {};
        a.q_gram = (const double *)in->q_gram;
        a.mu_f64 = (const double *)in->mu_f64;
        a.cov_f64 = (const double *)in->cov_f64;
        a.ws_f64 = (double *)in->ws_f64;
        a.ws_f32 = (float *)in->ws_f32;
        a.mu_out = (float *)in->mu_out;
        a.fwd_out = (float *)in->fwd_out;
        a.inv_out = (float *)in->inv_out;
        a.sigma_out = (float *)in->sigma_out;
        a.gain_den_out = (float *)in->gain_den_out;
        a.status = (int *)in->status;
        a.n_tok = in->n_tok;
        a.n_kv_head = in->n_kv_head;
        a.head_dim = in->head_dim;
        a.has_q_gram = in->has_q_gram;
        a.is_v = in->is_v;
        a.qcov_reg_eps = in->qcov_reg_eps;
        Failure failure;
        const cudaStream_t cs = (cudaStream_t)stream;
        const dim3 grid_linv(in->head_dim, in->n_kv_head);
        const dim3 grid_leaf((in->head_dim + kStedcLeaf - 1) / kStedcLeaf, in->n_kv_head);
        const dim3 grid_tile(in->head_dim / 16, in->head_dim / 16, in->n_kv_head);
        derived_kv_fit_prep_k<<<in->n_kv_head, 1024, 0, cs>>>(a);
        failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
        if (failure.err == INFERENCE_CUDA_OK) {
            derived_kv_fit_linv_k<<<grid_linv, 32, 0, cs>>>(a);
            failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
        }
        if (failure.err == INFERENCE_CUDA_OK) {
            derived_kv_fit_tmp_k<<<grid_tile, 256, 0, cs>>>(a);
            failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
        }
        if (failure.err == INFERENCE_CUDA_OK) {
            derived_kv_fit_s_k<<<grid_tile, 256, 0, cs>>>(a);
            failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
        }
        if (failure.err == INFERENCE_CUDA_OK) {
            derived_kv_trid_init_k<<<in->n_kv_head, 1024, 0, cs>>>(a);
            failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
        }
        for (int k0 = 0; k0 < in->head_dim - 2 && failure.err == INFERENCE_CUDA_OK;
             k0 += kTridNb) {
            derived_kv_trid_panel_k<<<in->n_kv_head, 1024, 0, cs>>>(a, k0);
            failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
            if (failure.err == INFERENCE_CUDA_OK) {
                const int k_end = (k0 + kTridNb < in->head_dim - 2) ? (k0 + kTridNb)
                                                                    : (in->head_dim - 2);
                const int gt_u = (in->head_dim - k_end + 15) / 16;
                derived_kv_trid_update_k<<<dim3(gt_u, gt_u, in->n_kv_head), 256, 0, cs>>>(a, k0);
                failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
            }
        }
        if (failure.err == INFERENCE_CUDA_OK) {
            derived_kv_trid_panel_k<<<in->n_kv_head, 1024, 0, cs>>>(a, in->head_dim - 2);
            failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
        }
        for (int k_hi = in->head_dim - 3; k_hi >= 0 && failure.err == INFERENCE_CUDA_OK;
             k_hi -= kTridNb) {
            const int k_lo = (k_hi - kTridNb + 1 > 0) ? (k_hi - kTridNb + 1) : 0;
            const int m_rows = in->head_dim - (k_lo + 1);
            derived_kv_sorgtr_t_k<<<in->n_kv_head, 256, 0, cs>>>(a, k_hi);
            failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
            if (failure.err == INFERENCE_CUDA_OK) {
                derived_kv_sorgtr_apply_k<<<dim3((m_rows + 7) / 8, in->n_kv_head), 256, 0, cs>>>(
                    a, k_hi);
                failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
            }
        }
        if (failure.err == INFERENCE_CUDA_OK) {
            derived_kv_stedc_leaf_k<<<grid_leaf, 32, 0, cs>>>(a);
            failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
        }
        int q_in_fwd = 0;
        for (int half_n = kStedcLeaf;
             half_n < in->head_dim && failure.err == INFERENCE_CUDA_OK; half_n *= 2) {
            const int nm = (in->head_dim + 2 * half_n - 1) / (2 * half_n);
            const int pt = (2 * half_n + 31) / 32;
            const int wt = (2 * half_n + 3) / 4;
            const int gt = (2 * half_n + 15) / 16;
            derived_kv_stedc_deflate_k<<<dim3(nm, in->n_kv_head), 256, 0, cs>>>(a, half_n,
                                                                                q_in_fwd);
            failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
            if (failure.err == INFERENCE_CUDA_OK) {
                derived_kv_stedc_secular_k<<<dim3(wt, nm, in->n_kv_head), 128, 0, cs>>>(a, half_n);
                failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
            }
            if (failure.err == INFERENCE_CUDA_OK) {
                derived_kv_stedc_zhat_k<<<dim3(pt, nm, in->n_kv_head), 32, 0, cs>>>(a, half_n);
                failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
            }
            if (failure.err == INFERENCE_CUDA_OK) {
                derived_kv_stedc_mmat_k<<<dim3(pt, nm, in->n_kv_head), 32, 0, cs>>>(a, half_n);
                failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
            }
            if (failure.err == INFERENCE_CUDA_OK) {
                derived_kv_stedc_gemm_k<<<dim3(gt, gt * nm, in->n_kv_head), 256, 0, cs>>>(
                    a, half_n, q_in_fwd);
                failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
            }
            q_in_fwd ^= 1;
        }
        if (failure.err == INFERENCE_CUDA_OK) {
            derived_kv_stedc_ut_gemm_k<<<grid_tile, 256, 0, cs>>>(a, q_in_fwd);
            failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
        }
        if (failure.err == INFERENCE_CUDA_OK) {
            derived_kv_stedc_finish_ut_k<<<in->n_kv_head, 256, 0, cs>>>(a);
            failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
        }
        if (failure.err == INFERENCE_CUDA_OK) {
            derived_kv_fit_finish_k<<<grid_tile, 256, 0, cs>>>(a);
            failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
        }
        report_stage(out_stage, failure.stage);
        return (int)failure.err;
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

extern "C" int inference_cuda_derived_kv_finish_table_launch(
    const inference_cuda_derived_kv_finish_table_args *in, void *stream, int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (in == NULL || in->mu == NULL || in->inv == NULL || in->sigma == NULL ||
            in->step_out == NULL || in->bits_out == NULL || in->perm_out == NULL ||
            in->inv8_out == NULL || in->aux_out == NULL || in->status == NULL ||
            !aligned_to(in->mu, 4) || !aligned_to(in->inv, 4) || !aligned_to(in->sigma, 4) ||
            !aligned_to(in->step_out, 4) || !aligned_to(in->perm_out, 2) ||
            !aligned_to(in->aux_out, 4) || !aligned_to(in->status, 4)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        if (in->is_v != 0 && in->is_v != 1) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        if (in->is_v) {
            if (in->v_shape_sq == NULL || !aligned_to(in->v_shape_sq, 8) || in->v_splits < 1 ||
                in->v_splits > kMaxExactSplits) {
                return INFERENCE_CUDA_INVALID_ARGUMENT;
            }
        } else if (in->v_shape_sq != NULL || in->v_splits != 0) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        if (in->n_tok < 1 || in->n_kv_head < 1 || in->n_kv_head > 65535 || in->head_dim < kWarp ||
            in->head_dim > kMaxDim || (in->head_dim % kWarp) != 0 || !isfinite(in->avg_bits) ||
            in->avg_bits < 0.f || in->avg_bits > 8.f ||
            (in->uniform_bits != 0 && in->uniform_bits != 1) || in->pad != 0) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        KvFinishTableArgs a = {};
        a.mu = (const float *)in->mu;
        a.inv = (const float *)in->inv;
        a.sigma = (float *)in->sigma;
        a.v_shape_sq = (const double *)in->v_shape_sq;
        a.step_out = (float *)in->step_out;
        a.bits_out = (uint8_t *)in->bits_out;
        a.perm_out = (uint16_t *)in->perm_out;
        a.inv8_out = (signed char *)in->inv8_out;
        a.aux_out = (float *)in->aux_out;
        a.status = (int *)in->status;
        a.n_tok = in->n_tok;
        a.n_kv_head = in->n_kv_head;
        a.head_dim = in->head_dim;
        a.v_splits = in->v_splits;
        a.is_v = in->is_v;
        a.avg_bits = in->avg_bits;
        a.uniform_bits = in->uniform_bits;
        Failure failure;
        derived_kv_finish_table_k<<<in->n_kv_head, 256, 0, (cudaStream_t)stream>>>(a);
        failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
        report_stage(out_stage, failure.stage);
        return (int)failure.err;
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}
