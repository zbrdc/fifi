/* Native CUDA code-domain attention kernel for KVQ DerivedPages (K2V1 and general 0..=8-bit
 * non-increasing component allocations). Compiled in regular CUDA_SOURCES (NO `-use_fast_math`).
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
constexpr int kMaxSplits = 64;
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

__global__ void derived_k2v1_attn_k(Args a) {
    const int split = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int D = a.head_dim;
    const int steps = D >> 5;

    // Static shared footprint at kMaxDim=256, kWarps=8: 13,948 B (~13.6 KiB, < 48 KiB default).
    __shared__ float w_k[kMaxDim];
    __shared__ float off_k[kMaxDim];
    __shared__ float off_v[kMaxDim];
    __shared__ uint16_t bit_off_k[kMaxDim];
    __shared__ uint16_t bit_off_v[kMaxDim];
    __shared__ uint8_t bits_k[kMaxDim];
    __shared__ uint8_t bits_v[kMaxDim];
    __shared__ float q_bias_s;
    __shared__ int k_active_s, v_active_s, k_all_b2_s, v_all_b1_s;
    __shared__ float wm[kWarps], wl[kWarps], wpg[kWarps];
    __shared__ float u_warp[kWarps][kMaxDim];
    __shared__ float shifted_v[kMaxDim];
    __shared__ float m_blk_s, l_blk_s;

    int bad = 0;
    if (tid == 0) {
        int cur_k = 0, cur_v = 0;
        int act_k = 0, act_v = 0;
        int seen_zk = 0, seen_zv = 0;
        int all_b2 = 1, all_b1 = 1;
        for (int c = 0; c < D; ++c) {
            const float bkf = a.k_aux[2 * D + c];
            const float bvf = a.v_aux[2 * D + c];
            if (!isfinite(bkf) || bkf < 0.f || bkf > 8.f || floorf(bkf) != bkf ||
                !isfinite(bvf) || bvf < 0.f || bvf > 8.f || floorf(bvf) != bvf) {
                bad = 1;
                break;
            }
            const uint8_t bk = (uint8_t)bkf;
            const uint8_t bv = (uint8_t)bvf;
            if (bk == 0) {
                seen_zk = 1;
            } else {
                if (seen_zk) {
                    bad = 1;
                    break;
                }
                act_k = c + 1;
                if (bk != 2) all_b2 = 0;
            }
            if (bv == 0) {
                seen_zv = 1;
            } else {
                if (seen_zv) {
                    bad = 1;
                    break;
                }
                act_v = c + 1;
                if (bv != 1) all_b1 = 0;
            }
            bits_k[c] = bk;
            bits_v[c] = bv;
            bit_off_k[c] = (uint16_t)cur_k;
            bit_off_v[c] = (uint16_t)cur_v;
            off_k[c] = bk == 0 ? 0.f : (0.5f - (float)(1u << (bk - 1)));
            off_v[c] = bv == 0 ? 0.f : (0.5f - (float)(1u << (bv - 1)));
            cur_k += bk;
            cur_v += bv;
        }
        if ((cur_k + 31) / 32 > a.k_row_words || (cur_v + 31) / 32 + 1 > a.v_row_words) bad = 1;
        k_active_s = act_k;
        v_active_s = act_v;
        k_all_b2_s = all_b2;
        v_all_b1_s = all_b1;
    }
    if (__syncthreads_or(bad)) {
        if (tid == 0) atomicOr(a.status, kStatusInvalidStepState);
        return;
    }

    const int k_active = k_active_s;
    const int v_active = v_active_s;
    const int k_all_b2 = k_all_b2_s;
    const int v_all_b1 = v_all_b1_s;

    // Phase 0: compute w_k[c] = aux_k[c] * sum_i inv8_k[i * D + c] * q[i] and q_bias.
    for (int c = tid; c < D; c += kThreads) {
        if (c < k_active) {
            float acc = 0.f;
#pragma unroll 4
            for (int i = 0; i < D; ++i) {
                const float qi = a.q[i];
                acc = __fmaf_rn((float)a.k_inv8[(size_t)i * D + c], qi, acc);
            }
            const float wc = acc * a.k_aux[c];
            if (!isfinite(wc)) bad = 1;
            w_k[c] = wc;
        } else {
            w_k[c] = 0.f;
        }
    }
    if (__syncthreads_or(bad)) {
        if (tid == 0) atomicOr(a.status, kStatusInvalidStepState);
        return;
    }
    if (tid == 0) {
        float qb = 0.f;
        for (int i = 0; i < D; ++i) qb = __fmaf_rn(a.q[i], a.k_aux[D + i], qb);
        for (int c = 0; c < k_active; ++c) qb = __fmaf_rn(off_k[c], w_k[c], qb);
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
#pragma unroll
        for (int o = kWarp / 2; o > 0; o >>= 1)
            dot_lane += __shfl_xor_sync(0xffffffffu, dot_lane, o);
        const float logit = (q_bias + dot_lane) * a.scale;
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
        const int c = s * kWarp + lane;
        u_warp[warp][c] = u_acc[s];
    }
    __syncthreads();

    // Phase 2: merge the 8 warps and run ONE inverse V transform per split.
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

    for (int i = tid; i < D; i += kThreads) {
        float acc = lb * a.v_aux[D + i];
        for (int c = 0; c < v_active; ++c) {
            acc = __fmaf_rn(shifted_v[c], (float)a.v_inv8[(size_t)c * D + i], acc);
        }
        if (!isfinite(acc)) bad = 1;
        a.out_v[(size_t)split * D + i] = acc;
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
            !aligned_to(in->q, 4) || !aligned_to(in->k_packed, 4) || !aligned_to(in->k_aux, 4) ||
            !aligned_to(in->v_packed, 4) || !aligned_to(in->v_aux, 4) || !aligned_to(in->out_m, 4) ||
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
