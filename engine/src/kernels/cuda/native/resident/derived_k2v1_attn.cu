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

#include "abi.h"
#include "device.h"
#include "resident/derived_k2v1_attn.h"

namespace {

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
template <int kTileG, bool kExactK2V1>
__global__ void __launch_bounds__(kThreads, (kTileG == 2 ? 3 : (kTileG == 4 ? 2 : 1)))
derived_k2v1_attn_gqa_k(GqaArgs a) {
    const int split = blockIdx.x;
    const int g_base = blockIdx.y * kTileG;
    const int page = blockIdx.z;
    if (page >= a.n_pages) return;
    const int g_cnt = min(a.gqa_group - g_base, kTileG);
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int D = a.head_dim;
    const int D4 = D >> 2;
    const int steps = D >> 5;

    const size_t k_page_words = (size_t)a.rows * (size_t)a.k_row_words;
    const size_t v_page_words = (size_t)a.rows * (size_t)a.v_row_words;
    a.k_packed += (size_t)page * k_page_words;
    a.v_packed += (size_t)page * v_page_words;
    if (a.table_shared == 0) {
        const size_t inv_stride = (size_t)D * (size_t)D;
        const size_t aux_stride = 3u * (size_t)D;
        a.k_inv8 += (size_t)page * inv_stride;
        a.v_inv8 += (size_t)page * inv_stride;
        a.k_aux += (size_t)page * aux_stride;
        a.v_aux += (size_t)page * aux_stride;
    }
    const size_t page_ml_base = (size_t)page * (size_t)a.gqa_group * (size_t)a.n_splits;
    a.out_m += page_ml_base;
    a.out_l += page_ml_base;
    a.out_v += page_ml_base * (size_t)D;

    // Static shared memory: 15,152 B (kTileG=2) / 17,224 B (kTileG=4) / 21,368 B (kTileG=8).
    // w_k is reused as shifted_v after the double-barrier __syncthreads_or(bad) ending Phase 1.
    __shared__ float w_k[kTileG][kMaxDim];
    __shared__ float u_warp[kWarps][kMaxDim];
    __shared__ float off_k[kMaxDim];
    __shared__ float off_v[kMaxDim];
    __shared__ uint32_t meta_k[kMaxDim];
    __shared__ uint32_t meta_v[kMaxDim];
    __shared__ uint8_t bits_k[kMaxDim];
    __shared__ uint8_t bits_v[kMaxDim];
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

    int bad = 0;
    unsigned int bk_my = 0u, bv_my = 0u;
    if (tid < D) {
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
        if (tid == 0 && !(k_all_b2 && v_all_b1 && k_active == D && v_active == D)) bad = 1;
    }
    if (__syncthreads_or(bad)) {
        if (tid == 0) atomicOr(a.status, kStatusInvalidStepState);
        return;
    }

    // Phase 0: read k_inv8 once across all g_cnt heads in 128-column passes.
    const int i_lo = (warp * D) / kWarps;
    const int i_hi = ((warp + 1) * D) / kWarps;
    const int n_passes = (D4 + kWarp - 1) / kWarp;
    const char4 *k_inv4 = reinterpret_cast<const char4 *>(a.k_inv8);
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
                    const float qi = a.q[(size_t)g_idx * D + i];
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
                        const float wc = (sum * a.k_aux[col]) * scale_log2;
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
            qb_lane = (a.q[(size_t)(g_base + g) * D + tid] * a.k_aux[D + tid]) * scale_log2;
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

    float m_cur[kTileG], l_cur[kTileG], pg_sum[kTileG], u_acc[kTileG][kMaxSteps];
#pragma unroll
    for (int g = 0; g < kTileG; ++g) {
        m_cur[g] = -INFINITY;
        l_cur[g] = 0.f;
        pg_sum[g] = 0.f;
#pragma unroll
        for (int s = 0; s < kMaxSteps; ++s) u_acc[g][s] = 0.f;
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
            const uint32_t *kr0 = a.k_packed + (size_t)r0 * a.k_row_words;
            const uint32_t *kr1 = kr0 + a.k_row_words;
            const uint32_t *kr2 = kr1 + a.k_row_words;
            const uint32_t *kr3 = kr2 + a.k_row_words;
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
                const float u0 = (float)((kr0[kw] >> sh2) & 3u);
                const float u1 = (float)((kr1[kw] >> sh2) & 3u);
                const float u2 = (float)((kr2[kw] >> sh2) & 3u);
                const float u3 = (float)((kr3[kw] >> sh2) & 3u);
#pragma unroll
                for (int g = 0; g < kTileG; ++g) {
                    const float w = w_k[g][c];
                    d0[g] = __fmaf_rn(u0, w, d0[g]);
                    d1[g] = __fmaf_rn(u1, w, d1[g]);
                    d2[g] = __fmaf_rn(u2, w, d2[g]);
                    d3[g] = __fmaf_rn(u3, w, d3[g]);
                }
            }
            const uint32_t *vr0 = a.v_packed + (size_t)r0 * a.v_row_words;
            const uint32_t *vr1 = vr0 + a.v_row_words;
            const uint32_t *vr2 = vr1 + a.v_row_words;
            const uint32_t *vr3 = vr2 + a.v_row_words;
            const float gn0 =
                __half2float(__ushort_as_half((unsigned short)(vr0[v_gain_word] & 0xffffu)));
            const float gn1 =
                __half2float(__ushort_as_half((unsigned short)(vr1[v_gain_word] & 0xffffu)));
            const float gn2 =
                __half2float(__ushort_as_half((unsigned short)(vr2[v_gain_word] & 0xffffu)));
            const float gn3 =
                __half2float(__ushort_as_half((unsigned short)(vr3[v_gain_word] & 0xffffu)));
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
                        const float m_new = fmaxf(m_cur[g], m_q);
                        const float alpha =
                            (m_cur[g] == -INFINITY) ? 0.f : exp2f(m_cur[g] - m_new);
                        const float p0 = exp2f(l0 - m_new);
                        const float p1 = exp2f(l1 - m_new);
                        const float p2 = exp2f(l2 - m_new);
                        const float p3 = exp2f(l3 - m_new);
                        l_cur[g] = l_cur[g] * alpha + ((p0 + p1) + (p2 + p3));
                        const float g0 = p0 * gn0, g1 = p1 * gn1, g2 = p2 * gn2, g3 = p3 * gn3;
                        pg_sum[g] = pg_sum[g] * alpha + ((g0 + g1) + (g2 + g3));
                        m_cur[g] = m_new;
#pragma unroll
                        for (int s = 0; s < kMaxSteps; ++s) u_acc[g][s] *= alpha;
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
            for (int s = 0; s < kMaxSteps; ++s) {
                if (s < steps) {
                    const uint32_t b0 = (vr0[s] >> lane) & 1u;
                    const uint32_t b1 = (vr1[s] >> lane) & 1u;
                    const uint32_t b2 = (vr2[s] >> lane) & 1u;
                    const uint32_t b3 = (vr3[s] >> lane) & 1u;
#pragma unroll
                    for (int g = 0; g < kTileG; ++g) {
                        u_acc[g][s] += ((b0 ? pg0[g] : 0.f) + (b1 ? pg1[g] : 0.f)) +
                                       ((b2 ? pg2[g] : 0.f) + (b3 ? pg3[g] : 0.f));
                    }
                }
            }
        }
        for (int r = quad_end + warp; r < row_hi && !bad; r += kWarps) {
            const uint32_t *kr = a.k_packed + (size_t)r * a.k_row_words;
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
            const uint32_t *vr = a.v_packed + (size_t)r * a.v_row_words;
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
                        for (int s = 0; s < kMaxSteps; ++s) u_acc[g][s] *= alpha;
                        pg[g] = pg_g;
                    }
                } else {
                    pg[g] = 0.f;
                }
            }
            if (bad) break;
#pragma unroll
            for (int s = 0; s < kMaxSteps; ++s) {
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
            const uint32_t *kr0 = a.k_packed + (size_t)r0 * a.k_row_words;
            const uint32_t *kr1 = kr0 + a.k_row_words;
            float d0[kTileG], d1[kTileG];
#pragma unroll
            for (int g = 0; g < kTileG; ++g) {
                d0[g] = 0.f;
                d1[g] = 0.f;
            }
            if (k_fast2) {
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
                const uint32_t kw0 = (lane < a.k_row_words) ? kr0[lane] : 0u;
                const uint32_t kw1 = (lane < a.k_row_words) ? kr1[lane] : 0u;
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
            const uint32_t *vr0 = a.v_packed + (size_t)r0 * a.v_row_words;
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
                        const float m_new = fmaxf(m_cur[g], m_p);
                        const float alpha =
                            (m_cur[g] == -INFINITY) ? 0.f : exp2f(m_cur[g] - m_new);
                        const float p0 = exp2f(l0 - m_new);
                        const float p1 = exp2f(l1 - m_new);
                        l_cur[g] = l_cur[g] * alpha + (p0 + p1);
                        const float g0 = p0 * gn0, g1 = p1 * gn1;
                        pg_sum[g] = pg_sum[g] * alpha + (g0 + g1);
                        m_cur[g] = m_new;
#pragma unroll
                        for (int s = 0; s < kMaxSteps; ++s) u_acc[g][s] *= alpha;
                        pg0[g] = g0;
                        pg1[g] = g1;
                    }
                } else {
                    pg0[g] = 0.f;
                    pg1[g] = 0.f;
                }
            }
            if (bad) break;
            if (v_fast1) {
#pragma unroll
                for (int s = 0; s < kMaxSteps; ++s) {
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
            } else if (v_fast4) {
#pragma unroll
                for (int s = 0; s < kMaxSteps; ++s) {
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
                const uint32_t vw0 = (lane < v_gain_word) ? vr0[lane] : 0u;
                const uint32_t vw1 = (lane < v_gain_word) ? vr1[lane] : 0u;
#pragma unroll
                for (int s = 0; s < kMaxSteps; ++s) {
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
                for (int s = 0; s < kMaxSteps; ++s) {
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
            const uint32_t *kr = a.k_packed + (size_t)r * a.k_row_words;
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
            const uint32_t *vr = a.v_packed + (size_t)r * a.v_row_words;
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
                        for (int s = 0; s < kMaxSteps; ++s) u_acc[g][s] *= alpha;
                        pg[g] = pg_g;
                    }
                } else {
                    pg[g] = 0.f;
                }
            }
            if (bad) break;
            if (v_fast1) {
#pragma unroll
                for (int s = 0; s < kMaxSteps; ++s) {
                    if (s < steps && (vr[s] & v_bit1)) {
#pragma unroll
                        for (int g = 0; g < kTileG; ++g) u_acc[g][s] += pg[g];
                    }
                }
            } else if (v_fast4) {
#pragma unroll
                for (int s = 0; s < kMaxSteps; ++s) {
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
                for (int s = 0; s < kMaxSteps; ++s) {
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
            for (int s = 0; s < kMaxSteps; ++s) {
                if (s < steps) u_warp[warp][s * kWarp + lane] = u_acc[g][s];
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
                a.out_m[ml_off] = (mb == -INFINITY) ? -INFINITY : (mb * kLn2);
                a.out_l[ml_off] = lb;
            }
            __syncthreads();
            const float mb = m_blk_s[g];
            const float lb = l_blk_s[g];
            if (lb <= 0.f || !isfinite(lb)) {
                const size_t v_off = ((size_t)(g_base + g) * a.n_splits + split) * D;
                for (int i = tid; i < D; i += kThreads) {
                    a.out_v[v_off + i] = 0.f;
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
                        w_k[g][c] = (ut + off_v[c] * pgt) * a.v_aux[c];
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
    const char4 *v_inv4 = reinterpret_cast<const char4 *>(a.v_inv8);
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
                    float res = lb * a.v_aux[D + col];
#pragma unroll
                    for (int w = 0; w < kWarps; ++w) res += u_warp[w][col];
                    if (!isfinite(res)) bad = 1;
                    a.out_v[v_off + col] = res;
                }
                __syncthreads();
            }
        }
    }
    if (__syncthreads_or(bad)) {
        if (tid == 0) atomicOr(a.status, kStatusInvalidStepState);
    }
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

struct ExactTailArgs {
    const float *q;
    const __half *k_cache;
    const __half *v_cache;
    const int *kv_len;
    float *out_m;
    float *out_l;
    float *out_v;
    int *status;
    int head_dim, gqa_group, n_kv_head, cache_rows, sink_exact, sealed_rows, n_splits;
    float scale;
};

__device__ inline void write_exact_head_status(ExactTailArgs a, int kvh, int split, float m_val) {
    const int G = a.gqa_group;
    const int S = a.n_splits;
    const size_t base = ((size_t)kvh * (size_t)G) * (size_t)S + (size_t)split;
    for (int g = 0; g < G; ++g) {
        a.out_m[base + (size_t)g * (size_t)S] = m_val;
        a.out_l[base + (size_t)g * (size_t)S] = 0.f;
    }
}

__global__ void derived_exact_tail_k(ExactTailArgs a) {
    const int split = blockIdx.x;
    const int kvh = blockIdx.y;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int D = a.head_dim;
    const int G = a.gqa_group;
    const int S = a.n_splits;
    const int d_iters = D >> 5;

    const int len = *a.kv_len;
    const bool sealed_bad =
        a.sealed_rows > 0 && ((size_t)a.sink_exact + (size_t)a.sealed_rows) > (size_t)len;
    if (len < 1 || len > a.cache_rows || sealed_bad) {
        if (tid == 0) {
            atomicOr(a.status, kStatusInvalidStepState);
            write_exact_head_status(a, kvh, split, NAN);
        }
        return;
    }
    const int sink_end = (a.sealed_rows == 0) ? 0 : (a.sink_exact < len ? a.sink_exact : len);
    const int tail_start = (a.sealed_rows == 0) ? 0 : (a.sink_exact + a.sealed_rows);
    const int tail_len = len - tail_start;
    const int n_exact = sink_end + tail_len;
    const int chunk = (n_exact + S - 1) / S;
    const int e_begin = split * chunk;
    const int e_end = (e_begin + chunk < n_exact) ? (e_begin + chunk) : n_exact;
    if (e_begin >= e_end) {
        if (tid == 0) write_exact_head_status(a, kvh, split, -INFINITY);
        return;
    }

    extern __shared__ float q_sh[];
    const int q_elems = G * D;
    const float *q_src = a.q + (size_t)kvh * (size_t)q_elems;
    int bad_q = 0;
    for (int i = tid; i < q_elems; i += kThreads) {
        const float qv = q_src[i];
        if (!isfinite(qv)) bad_q = 1;
        q_sh[i] = qv;
    }
    if (__syncthreads_or(bad_q)) {
        if (tid == 0) {
            atomicOr(a.status, kStatusInvalidStepState);
            write_exact_head_status(a, kvh, split, NAN);
        }
        return;
    }

    const size_t kv_stride = (size_t)a.n_kv_head * (size_t)D;
    const size_t head_off = (size_t)kvh * (size_t)D;
    for (int g = warp; g < G; g += kWarps) {
        const float *qg = q_sh + (size_t)g * (size_t)D;
        float acc[kMaxSteps];
#pragma unroll
        for (int k = 0; k < kMaxSteps; ++k) acc[k] = 0.f;
        float m_w = -INFINITY;
        float l_w = 0.f;
        int lbad = 0;

        for (int e = e_begin; e < e_end; ++e) {
            const int r = (e < sink_end) ? e : (tail_start + (e - sink_end));
            const size_t roff = (size_t)r * kv_stride + head_off;
            const __half *kr = a.k_cache + roff;
            const __half *vr = a.v_cache + roff;
            float dot = 0.f;
            float v_reg[kMaxSteps];
            int kbad = 0;
            for (int k = 0; k < d_iters; ++k) {
                const int d = lane + k * kWarp;
                const float kv = __half2float(kr[d]);
                const float vv = __half2float(vr[d]);
                if (!isfinite(kv) || !isfinite(vv)) kbad = 1;
                dot = __fmaf_rn(qg[d], kv, dot);
                v_reg[k] = vv;
            }
            dot = warp_sum(dot) * a.scale;
            if (__any_sync(0xffffffffu, kbad) || !isfinite(dot)) {
                lbad = 1;
                break;
            }
            if (dot > m_w) {
                const float c = (l_w > 0.f) ? expf(m_w - dot) : 0.f;
                l_w = __fmaf_rn(l_w, c, 1.f);
                m_w = dot;
                for (int k = 0; k < d_iters; ++k) {
                    acc[k] = __fmaf_rn(acc[k], c, v_reg[k]);
                }
            } else {
                const float w = expf(dot - m_w);
                l_w += w;
                for (int k = 0; k < d_iters; ++k) {
                    acc[k] = __fmaf_rn(w, v_reg[k], acc[k]);
                }
            }
        }

        int vbad = (lbad || !isfinite(m_w) || !isfinite(l_w) || l_w <= 0.f) ? 1 : 0;
        for (int k = 0; k < d_iters; ++k) {
            if (!isfinite(acc[k])) vbad = 1;
        }
        const size_t ml_idx = (((size_t)kvh * (size_t)G) + (size_t)g) * (size_t)S + (size_t)split;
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
            for (int k = 0; k < d_iters; ++k) {
                v_out[lane + k * kWarp] = acc[k];
            }
        }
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
    int head_dim, gqa_group, n_pages, n_splits, exact_splits, head_base, ld;
};

__global__ void derived_k2v1_merge_combine_k(MergeCombineArgs a) {
    const size_t g = (size_t)blockIdx.x;
    const size_t d_tile = (size_t)blockIdx.y;
    const size_t D = (size_t)a.head_dim;
    const size_t G = (size_t)a.gqa_group;
    const size_t S = (size_t)a.n_splits;
    const size_t E = (size_t)a.exact_splits;
    if (g >= G || d_tile * 32u >= D) return;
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

    const float sink_logit = (a.sinks != NULL) ? a.sinks[g] : -INFINITY;
    const bool has_sink = isfinite(sink_logit);
    int bad = (isnan(sink_logit) || sink_logit == INFINITY) ? 1 : 0;

    const size_t ml_page_gap = (G - 1u) * S;
    const size_t v_page_gap = ml_page_gap * D;
    const size_t v_step = (size_t)kWarps * D;
    const size_t ex_ml_base = g * E;
    const size_t ex_v_base = ex_ml_base * D;

    float m_loc = -INFINITY;
    if (drv_parts > 0u && (size_t)tid < drv_parts) {
        size_t p_cur = (size_t)tid / S;
        size_t s_cur = (size_t)tid - p_cur * S;
        size_t off = (p_cur * G + g) * S + s_cur;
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
        size_t off = (p_cur * G + g) * S + s_cur;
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
        size_t w_off = (w_p * G + g) * S + w_s;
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
                const float *v_ptr = a.drv_v + ((p_cur * G + g) * S + s_cur) * D + d;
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
            const float gate = a.proj[(size_t)(a.head_base + (int)g) * (2u * D) + D + d];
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
    if (warp == 0 && d < D) a.out[g * D + d] = res;
}

template <bool kExactK2V1>
static int launch_gqa_impl(const inference_cuda_derived_k2v1_attn_gqa_args *in, void *stream,
                           int *out_stage) {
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
            in->n_pages < 1 || in->n_pages > 65535 ||
            (in->table_shared != 0 && in->table_shared != 1) || !isfinite(in->scale) ||
            !(in->scale > 0.f)) {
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
        a.scale = in->scale;
        const int g_tiles = (in->gqa_group + in->tile_g - 1) / in->tile_g;
        const dim3 grid(in->n_splits, g_tiles, in->n_pages);
        Failure failure;
        if (in->tile_g == 2) {
            derived_k2v1_attn_gqa_k<2, kExactK2V1><<<grid, kThreads, 0, (cudaStream_t)stream>>>(a);
        } else if (in->tile_g == 4) {
            derived_k2v1_attn_gqa_k<4, kExactK2V1><<<grid, kThreads, 0, (cudaStream_t)stream>>>(a);
        } else {
            derived_k2v1_attn_gqa_k<8, kExactK2V1><<<grid, kThreads, 0, (cudaStream_t)stream>>>(a);
        }
        failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
        report_stage(out_stage, failure.stage);
        return (int)failure.err;
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

extern "C" int inference_cuda_derived_k2v1_attn_gqa_launch(
    const inference_cuda_derived_k2v1_attn_gqa_args *in, void *stream, int *out_stage) {
    return launch_gqa_impl<false>(in, stream, out_stage);
}

extern "C" int inference_cuda_derived_k2v1_attn_gqa_exact_launch(
    const inference_cuda_derived_k2v1_attn_gqa_args *in, void *stream, int *out_stage) {
    return launch_gqa_impl<true>(in, stream, out_stage);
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

extern "C" int inference_cuda_derived_exact_tail_launch(
    const inference_cuda_derived_exact_tail_args *in, void *stream, int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (in == NULL || in->q == NULL || in->k_cache == NULL || in->v_cache == NULL ||
            in->kv_len == NULL || in->out_m == NULL || in->out_l == NULL || in->out_v == NULL ||
            in->status == NULL || !aligned_to(in->q, 4) || !aligned_to(in->k_cache, 2) ||
            !aligned_to(in->v_cache, 2) || !aligned_to(in->kv_len, 4) ||
            !aligned_to(in->out_m, 4) || !aligned_to(in->out_l, 4) || !aligned_to(in->out_v, 4) ||
            !aligned_to(in->status, 4)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        if (in->head_dim < kWarp || in->head_dim > kMaxDim || (in->head_dim % kWarp) != 0 ||
            in->gqa_group < 1 || in->gqa_group > 16 || in->n_kv_head < 1 ||
            in->n_kv_head > 65535 || in->cache_rows < 1 || in->sink_exact < 0 ||
            in->sealed_rows < 0 || in->n_splits < 1 || in->n_splits > kMaxExactSplits ||
            !isfinite(in->scale) || !(in->scale > 0.f)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        ExactTailArgs a = {};
        a.q = (const float *)in->q;
        a.k_cache = (const __half *)in->k_cache;
        a.v_cache = (const __half *)in->v_cache;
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
        a.scale = in->scale;
        const size_t smem = (size_t)in->gqa_group * (size_t)in->head_dim * sizeof(float);
        const dim3 grid(in->n_splits, in->n_kv_head);
        Failure failure;
        derived_exact_tail_k<<<grid, kThreads, smem, (cudaStream_t)stream>>>(a);
        failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
        report_stage(out_stage, failure.stage);
        return (int)failure.err;
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

extern "C" int inference_cuda_derived_k2v1_merge_combine_launch(
    const inference_cuda_derived_k2v1_merge_combine_args *in, void *stream, int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (in == NULL || in->ex_m == NULL || in->ex_l == NULL || in->ex_v == NULL ||
            in->out == NULL || in->status == NULL || !aligned_to(in->ex_m, 4) ||
            !aligned_to(in->ex_l, 4) || !aligned_to(in->ex_v, 4) || !aligned_to(in->out, 4) ||
            !aligned_to(in->status, 4)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        if (in->head_dim < kWarp || in->head_dim > kMaxDim || (in->head_dim % kWarp) != 0 ||
            in->gqa_group < 1 || in->gqa_group > 16 || in->n_pages < 0 ||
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
            const long long need_ld = ((long long)in->head_base + (long long)in->gqa_group) * 2LL *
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
        const dim3 grid(in->gqa_group, in->head_dim / kWarp);
        Failure failure;
        derived_k2v1_merge_combine_k<<<grid, kThreads, 0, (cudaStream_t)stream>>>(a);
        failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
        report_stage(out_stage, failure.stage);
        return (int)failure.err;
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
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
    int first_row, n_rows, cache_rows, n_kv_head, head_dim;
};

struct KvCovArgs {
    const __half *kv_cache;
    const double *mu;
    double *cov_out;
    int *status;
    int first_row, n_rows, cache_rows, n_kv_head, head_dim;
};

struct VShapeArgs {
    const __half *v_cache;
    const float *mu;
    const float *fwd;
    const float *gain_den;
    double *shape_sq_out;
    int *status;
    int first_row, n_rows, cache_rows, n_kv_head, head_dim, n_splits;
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
    int first_row, n_rows, cache_rows, n_kv_head, head_dim, row_words, is_v;
};

/* Deterministic f64 mean reduction across [first_row..first_row+n_rows) for each (kv_head, d). */
__global__ void derived_kv_mu_k(KvMuArgs a) {
    const int kvh = (int)blockIdx.y;
    const int d = (int)blockIdx.x * 32 + ((int)threadIdx.x & 31);
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const size_t stride = (size_t)a.n_kv_head * (size_t)a.head_dim;
    const size_t base = (size_t)a.first_row * stride + (size_t)kvh * (size_t)a.head_dim + (size_t)d;
    double sum = 0.0;
    int bad = 0;
    for (int r = warp; r < a.n_rows; r += 8) {
        const float v = __half2float(a.kv_cache[base + (size_t)r * stride]);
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

/* Deterministic 16x16 tiled f64 centered upper-triangle covariance sum((x - mu)(x - mu)^T).
 * Zero atomics; matches kvq_codec::fit covariance definition without E[xx^T] - mu*mu^T cancellation. */
__global__ void derived_kv_cov_k(KvCovArgs a) {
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
    const size_t stride = (size_t)a.n_kv_head * (size_t)hd;
    const size_t mu_base = (size_t)kvh * (size_t)hd;

    __shared__ double sm_mui[16];
    __shared__ double sm_muj[16];
    __shared__ double si[8][16];
    __shared__ double sj[8][16];
    int bad = 0;
    if (tid < 16) {
        const double mi = a.mu[mu_base + (size_t)(ti * 16 + tid)];
        if (!isfinite(mi)) bad = 1;
        sm_mui[tid] = mi;
    } else if (tid < 32) {
        const int c = tid - 16;
        const double mj = a.mu[mu_base + (size_t)(tj * 16 + c)];
        if (!isfinite(mj)) bad = 1;
        sm_muj[c] = mj;
    }
    if (__syncthreads_or(bad)) {
        if (tid == 0) atomicOr(a.status, kStatusInvalidStepState);
        return;
    }

    const int is_j = tid >> 7;
    const int p = (tid >> 4) & 7;
    const int col = tid & 15;
    const int load_dim = (is_j ? tj : ti) * 16 + col;
    const double m_val = is_j ? sm_muj[col] : sm_mui[col];
    double acc = 0.0;

    for (int base = 0; base < a.n_rows; base += 8) {
        const int cnt = (a.n_rows - base) < 8 ? (a.n_rows - base) : 8;
        if (p < cnt) {
            const size_t off = (size_t)(a.first_row + base + p) * stride + mu_base + (size_t)load_dim;
            const float fv = __half2float(a.kv_cache[off]);
            if (!isfinite(fv)) bad = 1;
            const double centered = (double)fv - m_val;
            if (is_j)
                sj[p][col] = centered;
            else
                si[p][col] = centered;
        }
        __syncthreads();
        for (int k = 0; k < cnt; ++k) {
            acc += si[k][ty] * sj[k][tx];
        }
        __syncthreads();
    }
    if (__syncthreads_or(bad)) {
        if (tid == 0) atomicOr(a.status, kStatusInvalidStepState);
        return;
    }
    if (i <= j) {
        const size_t tri_len = (size_t)hd * (size_t)(hd + 1) / 2;
        const size_t tri_idx = (size_t)i * (size_t)(2 * hd - i + 1) / 2 + (size_t)(j - i);
        a.cov_out[(size_t)kvh * tri_len + tri_idx] = acc;
    }
}

/* Deterministic split-row accumulator for V gain-normalized shape variance sum_r (y_r[c]/g_r)^2. */
__global__ void derived_v_shape_sigma_k(VShapeArgs a) {
    const int kvh = (int)blockIdx.y;
    const int split = (int)blockIdx.x;
    const int hd = a.head_dim;
    const int tid = (int)threadIdx.x;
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

    __shared__ float sm_xc[kMaxDim];
    __shared__ double sm_ss[8];
    __shared__ double sm_g;
    double acc = 0.0;
    int bad = (tid < hd && !isfinite(mu_d)) ? 1 : 0;

    for (int r = r_lo; r < r_hi; ++r) {
        if (tid < hd) {
            const float xv = __half2float(a.v_cache[(size_t)(a.first_row + r) * stride + h_off + (size_t)tid]);
            if (!isfinite(xv)) bad = 1;
            sm_xc[tid] = xv - mu_d;
        }
        __syncthreads();
        float yc = 0.f;
        if (tid < hd) {
            for (int i = 0; i < hd; ++i) {
                yc += sm_xc[i] * fwd_h[(size_t)i * (size_t)hd + (size_t)tid];
            }
            if (!isfinite(yc)) bad = 1;
        }
        double part = (tid < hd) ? ((double)yc * (double)yc) : 0.0;
        const int lane = tid & 31;
        const int warp = tid >> 5;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) part += __shfl_down_sync(0xffffffffu, part, off);
        if (lane == 0) sm_ss[warp] = part;
        __syncthreads();
        if (tid == 0) {
            double ss = 0.0;
#pragma unroll
            for (int w = 0; w < 8; ++w) ss += sm_ss[w];
            const float g = (float)sqrt(ss / (double)gden) + 1e-8f;
            if (!(g > 0.f) || !isfinite(g)) bad = 1;
            sm_g = (double)g;
        }
        __syncthreads();
        if (tid < hd && sm_g > 0.0) {
            const float ys = yc / (float)sm_g;
            if (!isfinite(ys)) bad = 1;
            acc += (double)ys * (double)ys;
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
 * eliminating the packed-code H2D upload and host KV mirror. Matches kvq_codec::{encode,pack_rows}. */
__global__ void derived_kv_encode_pack_k(KvPackArgs a) {
    const int r = (int)blockIdx.x;
    const int kvh = (int)blockIdx.y;
    const int hd = a.head_dim;
    const int tid = (int)threadIdx.x;
    const size_t stride = (size_t)a.n_kv_head * (size_t)hd;
    const size_t h_off = (size_t)kvh * (size_t)hd;
    const float *mu_h = a.mu + h_off;
    const float *fwd_h = a.fwd + h_off * (size_t)hd;
    const float *step_h = a.step + h_off;
    const uint8_t *bits_h = a.bits + h_off;
    const uint16_t *perm_h = a.perm + h_off;

    __shared__ float sm_xc[kMaxDim];
    __shared__ double sm_ss[8];
    __shared__ float sm_g;
    __shared__ signed char sm_code[kMaxDim];
    int bad = 0;

    if (tid < hd) {
        const float mu_d = mu_h[tid];
        const float xv = __half2float(a.kv_cache[(size_t)(a.first_row + r) * stride + h_off + (size_t)tid]);
        if (!isfinite(mu_d) || !isfinite(xv)) bad = 1;
        sm_xc[tid] = xv - mu_d;
    }
    __syncthreads();
    if (__syncthreads_or(bad)) {
        if (tid == 0) atomicOr(a.status, kStatusInvalidStepState);
        return;
    }

    float yc = 0.f;
    if (tid < hd) {
        for (int i = 0; i < hd; ++i) {
            yc += sm_xc[i] * fwd_h[(size_t)i * (size_t)hd + (size_t)tid];
        }
        if (!isfinite(yc)) bad = 1;
    }
    if (a.is_v) {
        const float gden = a.gain_den[kvh];
        if (!(gden > 0.f) || !isfinite(gden)) bad = 1;
        double part = (tid < hd) ? ((double)yc * (double)yc) : 0.0;
        const int lane = tid & 31;
        const int warp = tid >> 5;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) part += __shfl_down_sync(0xffffffffu, part, off);
        if (lane == 0) sm_ss[warp] = part;
        __syncthreads();
        if (tid == 0) {
            double ss = 0.0;
#pragma unroll
            for (int w = 0; w < 8; ++w) ss += sm_ss[w];
            const float g = (gden > 0.f && isfinite(gden)) ? ((float)sqrt(ss / (double)gden) + 1e-8f) : 0.f;
            if (!(g > 0.f) || !isfinite(g)) bad = 1;
            sm_g = g;
        }
        __syncthreads();
        if (tid < hd && sm_g > 0.f) yc /= sm_g;
    }
    if (tid < hd) {
        const uint8_t b = bits_h[tid];
        if (b > 8u) {
            bad = 1;
            sm_code[tid] = 0;
        } else if (b == 0u) {
            sm_code[tid] = 0;
        } else {
            const float st = step_h[tid];
            if (!(st > 0.f) || !isfinite(st) || !isfinite(yc)) {
                bad = 1;
                sm_code[tid] = 0;
            } else {
                const float half = (float)(1u << (b - 1u));
                float q = floorf(yc / st);
                if (q < -half) q = -half;
                if (q > half - 1.f) q = half - 1.f;
                sm_code[tid] = (signed char)(int)q;
            }
        }
    }
    if (tid == 0) {
        int o = 0;
        for (int idx = 0; idx < hd; ++idx) {
            const int pc = (int)perm_h[idx];
            if (pc < 0 || pc >= hd) {
                bad = 1;
                break;
            }
            const int b = (int)bits_h[pc];
            if (b < 0 || b > 8) {
                bad = 1;
                break;
            }
            o += b;
        }
        const int need_words = (o + 31) / 32 + a.is_v;
        if (need_words > a.row_words) bad = 1;
    }
    if (__syncthreads_or(bad)) {
        if (tid == 0) atomicOr(a.status, kStatusInvalidStepState);
        return;
    }
    uint32_t *out_row =
        a.out_packed + ((size_t)kvh * (size_t)a.n_rows + (size_t)r) * (size_t)a.row_words;
    for (int w = tid; w < a.row_words; w += 256) out_row[w] = 0u;
    __syncthreads();
    if (tid == 0) {
        int o = 0;
        for (int idx = 0; idx < hd; ++idx) {
            const int pc = (int)perm_h[idx];
            const int b = (int)bits_h[pc];
            if (b == 0) continue;
            const uint32_t u =
                ((uint32_t)((int)sm_code[pc] + (1 << (b - 1)))) & ((1u << b) - 1u);
            const int word = o >> 5;
            const int shift = o & 31;
            out_row[word] |= u << shift;
            if (shift + b > 32) {
                out_row[word + 1] |= u >> (32 - shift);
            }
            o += b;
        }
        if (a.is_v) {
            out_row[a.row_words - 1] = (uint32_t)__half_as_ushort(__float2half_rn(sm_g));
        }
    }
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
            (long long)in->first_row + (long long)in->n_rows > (long long)in->cache_rows ||
            in->n_kv_head < 1 || in->n_kv_head > 65535 || in->head_dim < kWarp ||
            in->head_dim > kMaxDim || (in->head_dim % kWarp) != 0 || in->pad != 0) {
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
            (long long)in->first_row + (long long)in->n_rows > (long long)in->cache_rows ||
            in->n_kv_head < 1 || in->n_kv_head > 65535 || in->head_dim < kWarp ||
            in->head_dim > kMaxDim || (in->head_dim % kWarp) != 0 || in->pad != 0) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        const int n_tiles = in->head_dim / 16;
        const int total_tiles = n_tiles * (n_tiles + 1) / 2;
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
            (long long)in->first_row + (long long)in->n_rows > (long long)in->cache_rows ||
            in->n_kv_head < 1 || in->n_kv_head > 65535 || in->head_dim < kWarp ||
            in->head_dim > kMaxDim || (in->head_dim % kWarp) != 0 || in->n_splits < 1 ||
            in->n_splits > kMaxExactSplits || in->n_splits > in->n_rows) {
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
            (long long)in->first_row + (long long)in->n_rows > (long long)in->cache_rows ||
            in->n_kv_head < 1 || in->n_kv_head > 65535 || in->head_dim < kWarp ||
            in->head_dim > kMaxDim || (in->head_dim % kWarp) != 0 || in->pad != 0) {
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
        const dim3 grid(in->n_rows, in->n_kv_head);
        Failure failure;
        derived_kv_encode_pack_k<<<grid, 256, 0, (cudaStream_t)stream>>>(a);
        failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
        report_stage(out_stage, failure.stage);
        return (int)failure.err;
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}
