// Paged-only KV8 partial/combine. A separate translation unit preserves resident
// kernel register allocation; identity-page tests guard numerical drift.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>
#include <cstdlib>
#include <cstring>

#include "abi.h"
#include "device.h"
#include "resident/attn_decode_q8.h"
#include "resident/env_switch.cuh"
#include "resident/kv_decode_primitives.cuh"

namespace {

using kv_decode::CodeWordT;
using kv_decode::h2f;
using kv_decode::ld_cs_u16;
using kv_decode::ld_cs_u2;
using kv_decode::load_code;
using kv_decode::reduce8;
using kv_decode::reduce_gqa;
using kv_decode::unpack4_f32_exact;
using kv_decode::warp_max_a;
using kv_decode::warp_sum_a;

constexpr int kGroup = 8;   // query heads per kv head; the lane layout of reduce8 assumes 8
constexpr int kQuant = 32;  // values per fp16 scale: the frozen group of the KV8 format
constexpr int kTile = 64;   // keys per tile: the contiguous 64-cell run the kernel reads
constexpr int kMaxSplits = 128;  // one thread per split in the combine statistics step

struct Args {
    const float *q;          // [m][n_head][D] f32
    const float *proj;       // NULL (no gate) or [m][ld] f32; head h's gate is at h * 2 * D + D
    const signed char *k_codes;     // [n_kv_head][cells][D] int8
    const unsigned short *k_scales; // [n_kv_head][cells][D / 32] fp16
    const signed char *v_codes;
    const unsigned short *v_scales;
    const int *kv_len;       // device word: keys visible to token 0; token t sees kv_len + t
    float *part;
    float *out;              // [m][n_head * D] f32
    int ld, m, n_head, n_kv_head, cells, max_splits, min_keys;
    int window, ring;        // 0: all positions / linear cells; else last `window` / cell p % ring
    float scale;
};

// Key range plan from the number of keys alone, as attn_decode.cu: n_split splits of `chunk`
// keys (a multiple of the tile) cover n_keys; split s owns [s * chunk, min(n_keys, (s+1)*chunk)).
__host__ __device__ inline void split_plan(int n_keys, int max_splits, int min_keys, int &chunk,
                                           int &n_active) {
    const int want = (n_keys + min_keys - 1) / min_keys;
    const int n_split = want < 1 ? 1 : (want > max_splits ? max_splits : want);
    chunk = (((n_keys + n_split - 1) / n_split) + kTile - 1) / kTile * kTile;
    n_active = (n_keys + chunk - 1) / chunk;
}

// kv_len must leave room for the m tokens in a linear cache; a ring takes any positive length.
__device__ inline bool kv_ok(const Args &a, int kv_len) {
    return kv_len >= 1 && (a.ring > 0 ? kv_len < (1 << 30) : kv_len <= a.cells - (a.m - 1));
}

// Visible keys of token t: the last min(n_keys, window) positions. first = position of key 0.
__device__ inline void visible(const Args &a, int n_keys, int &first, int &count) {
    count = a.window > 0 ? min(n_keys, a.window) : n_keys;
    first = n_keys - count;
}

// Cache cell of the i-th visible key.
__device__ inline int cache_cell(const Args &a, int first, int i) {
    return a.ring > 0 ? (first + i) % a.ring : first + i;
}

template <int D, int G = kGroup>
__global__ void __launch_bounds__(256)
attn_q8_paged_part_k(Args a, int first_key, int key_count, int output_group, int num_splits) {
    constexpr int NCH = D / 128;  // chunks of 4 dims per lane: 2 (D 256) or 1 (D 128)
    constexpr int kHeadWaves = (G + 7) / 8;
    static_assert(D == 128 || D == 256, "head_dim 128 or 256");
    static_assert(G == 4 || G == 8 || G == 16, "query heads per kv head must be 4, 8 or 16");
    static_assert(!(D == 256 && G == 16), "head_dim 256 supports G in {4, 8}");
    __shared__ float s_sc[G][kTile + 1];      // scores of the tile, head-major, padded
    __shared__ __align__(16) float s_p[kTile][G];  // probabilities, key-major (float4 reads)
    __shared__ float s_corr[G];
    const int s = blockIdx.x, kvh = blockIdx.y, t = blockIdx.z;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    if (first_key < 0 || key_count < 1 || first_key + key_count > a.cells) {
        return;
    }
    const int first = first_key;
    const int count = key_count;
    int chunk, n_active;
    split_plan(count, num_splits, a.min_keys, chunk, n_active);
    if (s >= n_active) {
        return;
    }
    const int k_begin = s * chunk, k_end = min(count, k_begin + chunk);
    const int groups = D / kQuant;
    const size_t code_stride = (size_t)a.cells * D;    // cells of one kv head of codes
    const size_t scale_stride = (size_t)a.cells * groups;
    const bool own = tid < D;  // one dimension per thread; with D 128 only threads 0..127 own one

    // This lane's dims are 4 * lane .. +3, and for D 256 also 128 + 4 * lane .. +3; the group of
    // chunk c is 4c + lane / 8. q is pre-scaled once.
    float4 qv[G][2];
#pragma unroll
    for (int g = 0; g < G; ++g) {
        const float *qh = a.q + ((size_t)t * a.n_head + (size_t)kvh * G + g) * D;
#pragma unroll
        for (int c = 0; c < NCH; ++c) {
            qv[g][c] = *reinterpret_cast<const float4 *>(qh + 128 * c + 4 * lane);
            qv[g][c].x *= a.scale; qv[g][c].y *= a.scale; qv[g][c].z *= a.scale; qv[g][c].w *= a.scale;
        }
    }
    float acc[G];
#pragma unroll
    for (int g = 0; g < G; ++g) {
        acc[g] = 0.f;
    }
    float m_run[kHeadWaves], l_run[kHeadWaves];  // running max/sum per head owned by this warp
#pragma unroll
    for (int hw = 0; hw < kHeadWaves; ++hw) {
        m_run[hw] = -INFINITY;
        l_run[hw] = 0.f;
    }

    for (int base = k_begin; base < k_end; base += kTile) {
        const int nvalid = min(kTile, k_end - base);
        // V of this tile, one dimension per thread, codes and scale bits in registers, issued
        // first so its latency overlaps the scores; the threads that own no dimension take part
        // in score/softmax work and all barriers.
        signed char vc[kTile];
        unsigned short vs[kTile];
        if (own) {
            const signed char *vcol = a.v_codes + (size_t)kvh * code_stride + tid;
            const unsigned short *vrow =
                a.v_scales + (size_t)kvh * scale_stride + (tid / kQuant);
#pragma unroll 8
            for (int j = 0; j < kTile; ++j) {
                vc[j] = j < nvalid ? vcol[(size_t)cache_cell(a, first, base + j) * D]
                                   : (signed char)0;
                vs[j] = j < nvalid ? vrow[(size_t)cache_cell(a, first, base + j) * groups]
                                   : (unsigned short)0;
            }
        }
        // Phase 1: scores. Warp w scores keys w, w + 8, ... of the tile; each lane dequantizes
        // its 4 dims of each key in registers against the key's stored fp16 scale.
#pragma unroll
        for (int i = 0; i < kTile / 8; ++i) {
            const int j = warp + 8 * i;
            if (j < nvalid) {
                const signed char *kc =
                    a.k_codes + (size_t)kvh * code_stride +
                    (size_t)cache_cell(a, first, base + j) * D;
                const unsigned short *ks = a.k_scales + (size_t)kvh * scale_stride +
                                           (size_t)cache_cell(a, first, base + j) * groups;
                float kf[8];
#pragma unroll
                for (int c = 0; c < NCH; ++c) {
                    const float sv = h2f(ks[4 * c + (lane >> 3)]);
                    const int word = *reinterpret_cast<const int *>(kc + 128 * c + 4 * lane);
                    kf[4 * c] = sv * (float)(signed char)(word & 0xff);
                    kf[4 * c + 1] = sv * (float)(signed char)((word >> 8) & 0xff);
                    kf[4 * c + 2] = sv * (float)(signed char)((word >> 16) & 0xff);
                    kf[4 * c + 3] = sv * (float)(signed char)((word >> 24) & 0xff);
                }
                float dots[G];
#pragma unroll
                for (int g = 0; g < G; ++g) {
                    float p = qv[g][0].x * kf[0];
                    p = fmaf(qv[g][0].y, kf[1], p); p = fmaf(qv[g][0].z, kf[2], p);
                    p = fmaf(qv[g][0].w, kf[3], p);
#pragma unroll
                    for (int c = 1; c < NCH; ++c) {
                        p = fmaf(qv[g][c].x, kf[4 * c], p); p = fmaf(qv[g][c].y, kf[4 * c + 1], p);
                        p = fmaf(qv[g][c].z, kf[4 * c + 2], p); p = fmaf(qv[g][c].w, kf[4 * c + 3], p);
                    }
                    dots[g] = p;
                }
                int head;
                const float sum = reduce_gqa<G>(dots, lane, head);
                constexpr int kLaneStep = 32 / G;
                if ((lane & (kLaneStep - 1)) == 0) {
                    s_sc[head][j] = sum;
                }
            }
        }
        __syncthreads();
        // Phase 2: softmax statistics of head(s) owned by `warp` over the whole 64-key tile, in
        // two 32-lane passes with a fixed order: the exact max first, then the probabilities.
#pragma unroll
        for (int hw = 0; hw < kHeadWaves; ++hw) {
            const int head = warp + 8 * hw;
            if (head < G) {
                float m_new = m_run[hw];
                for (int half = 0; half < kTile / 32; ++half) {
                    const int j = half * 32 + lane;
                    const float sc = j < nvalid ? s_sc[head][j] : -INFINITY;
                    m_new = fmaxf(m_new, warp_max_a(sc));
                }
                const float corr = expf(m_run[hw] - m_new);
                float psum = 0.f;
                for (int half = 0; half < kTile / 32; ++half) {
                    const int j = half * 32 + lane;
                    const float sc = j < nvalid ? s_sc[head][j] : -INFINITY;
                    const float p = j < nvalid ? expf(sc - m_new) : 0.f;
                    psum += p;  // reduced below, in lane order within each half
                    s_p[j][head] = p;
                }
                l_run[hw] = l_run[hw] * corr + warp_sum_a(psum);
                m_run[hw] = m_new;
                if (lane == 0) {
                    s_corr[head] = corr;
                }
            }
        }
        __syncthreads();
        // Phase 3: acc[g] (dimension tid of head g) += p[g][j] * V[j][tid], dequantized here.
#pragma unroll
        for (int g = 0; g < G; ++g) {
            acc[g] *= s_corr[g];
        }
        // D128 lanes128..255 never loaded V registers; all lanes still join every barrier.
        if (own) {
#pragma unroll 4
            for (int j = 0; j < kTile; ++j) {
                const float v = h2f(vs[j]) * (float)vc[j];
                const float4 pa = *reinterpret_cast<const float4 *>(&s_p[j][0]);
                acc[0] = fmaf(pa.x, v, acc[0]); acc[1] = fmaf(pa.y, v, acc[1]);
                acc[2] = fmaf(pa.z, v, acc[2]); acc[3] = fmaf(pa.w, v, acc[3]);
                if constexpr (G >= 8) {
                    const float4 pb = *reinterpret_cast<const float4 *>(&s_p[j][4]);
                    acc[4] = fmaf(pb.x, v, acc[4]); acc[5] = fmaf(pb.y, v, acc[5]);
                    acc[6] = fmaf(pb.z, v, acc[6]); acc[7] = fmaf(pb.w, v, acc[7]);
                }
                if constexpr (G == 16) {
                    const float4 pc = *reinterpret_cast<const float4 *>(&s_p[j][8]);
                    const float4 pd = *reinterpret_cast<const float4 *>(&s_p[j][12]);
                    acc[8] = fmaf(pc.x, v, acc[8]); acc[9] = fmaf(pc.y, v, acc[9]);
                    acc[10] = fmaf(pc.z, v, acc[10]); acc[11] = fmaf(pc.w, v, acc[11]);
                    acc[12] = fmaf(pd.x, v, acc[12]); acc[13] = fmaf(pd.y, v, acc[13]);
                    acc[14] = fmaf(pd.z, v, acc[14]); acc[15] = fmaf(pd.w, v, acc[15]);
                }
            }
        }
    }
    // Partial of (token t, kv head, split s): all stats first, then all accumulators, as attn_decode.
    const size_t cell = ((size_t)t * a.n_kv_head + kvh) * a.max_splits + (output_group + s);
    const size_t n_cells = (size_t)a.m * a.n_kv_head * a.max_splits;
    float *ml = a.part + cell * G * 2;
    float *ac = a.part + n_cells * G * 2 + cell * G * D;
    if (lane == 0) {
#pragma unroll
        for (int hw = 0; hw < kHeadWaves; ++hw) {
            const int head = warp + 8 * hw;
            if (head < G) {
                ml[head * 2] = m_run[hw];
                ml[head * 2 + 1] = l_run[hw];
            }
        }
    }
    if (own) {
#pragma unroll
        for (int g = 0; g < G; ++g) {
            ac[(size_t)g * D + tid] = acc[g];
        }
    }
}

template <int D, int G = kGroup>
__global__ void __launch_bounds__(D) attn_q8_paged_combine_k(Args a, int visible_keys) {
    static_assert(G == 4 || G == 8 || G == 16, "query heads per kv head must be 4, 8 or 16");
    __shared__ float s_w[kMaxSplits], s_l[kMaxSplits], s_red[D / 32];
    const int h = blockIdx.x, t = blockIdx.y, d = threadIdx.x;
    const int kvh = h / G, g = h % G;
    float *o = a.out + ((size_t)t * a.n_head + h) * D + d;
    const int kv_len = visible_keys;
    if (!kv_ok(a, kv_len)) {
        *o = __int_as_float(0x7fc00000);  // NaN: the caller's non-finite check ends the job
        return;
    }
    const int n_keys = kv_len + t;
    int first, count;
    visible(a, n_keys, first, count);
    int chunk, n_active;
    split_plan(count, a.max_splits, a.min_keys, chunk, n_active);
    const size_t n_cells = (size_t)a.m * a.n_kv_head * a.max_splits;
    const size_t cell0 = ((size_t)t * a.n_kv_head + kvh) * a.max_splits;
    const float *ml = a.part + (cell0 * G + g) * 2;
    const float *ac = a.part + n_cells * G * 2 + (cell0 * G + g) * D + d;
    const size_t ml_step = (size_t)G * 2, ac_step = (size_t)G * D;
    // Statistics: thread s < n_active reads split s; the block max is exact in any order.
    float ms = -INFINITY;
    if (d < n_active) {
        ms = ml[d * ml_step];
        s_l[d] = ml[d * ml_step + 1];
    }
    const float wm = warp_max_a(ms);
    if ((d & 31) == 0) {
        s_red[d >> 5] = wm;
    }
    __syncthreads();
    float M = s_red[0];
#pragma unroll
    for (int i = 1; i < D / 32; ++i) {
        M = fmaxf(M, s_red[i]);
    }
    if (d < n_active) {
        s_w[d] = expf(ms - M);
    }
    __syncthreads();
    float L = 0.f;  // index order
    for (int s = 0; s < n_active; ++s) {
        L = fmaf(s_l[s], s_w[s], L);
    }
    float A = 0.f;  // index order; the loads do not depend on the weights, so they overlap
#pragma unroll 16
    for (int s = 0; s < n_active; ++s) {
        A = fmaf(ac[s * ac_step], s_w[s], A);
    }
    const float sig = a.proj == NULL
                          ? 1.f
                          : 1.f / (1.f + expf(-a.proj[(size_t)t * a.ld + (size_t)h * 2 * D + D + d]));
    *o = (A / L) * sig;
}

template <int D, int G = kGroup>
__global__ void __launch_bounds__(D) attn_q8_paged_combine_groups_k(Args a, int n_active) {
    static_assert(G == 4 || G == 8 || G == 16, "query heads per kv head must be 4, 8 or 16");
    __shared__ float s_w[kMaxSplits], s_l[kMaxSplits], s_red[D / 32];
    const int h = blockIdx.x, t = blockIdx.y, d = threadIdx.x;
    const int kvh = h / G, g = h % G;
    float *o = a.out + ((size_t)t * a.n_head + h) * D + d;
    if (n_active < 1 || n_active > kMaxSplits) {
        *o = __int_as_float(0x7fc00000);
        return;
    }
    const size_t n_cells = (size_t)a.m * a.n_kv_head * a.max_splits;
    const size_t cell0 = ((size_t)t * a.n_kv_head + kvh) * a.max_splits;
    const float *ml = a.part + (cell0 * G + g) * 2;
    const float *ac = a.part + n_cells * G * 2 + (cell0 * G + g) * D + d;
    const size_t ml_step = (size_t)G * 2, ac_step = (size_t)G * D;
    float ms = -INFINITY;
    if (d < n_active) {
        ms = ml[d * ml_step];
        s_l[d] = ml[d * ml_step + 1];
    }
    const float wm = warp_max_a(ms);
    if ((d & 31) == 0) {
        s_red[d >> 5] = wm;
    }
    __syncthreads();
    float M = s_red[0];
#pragma unroll
    for (int i = 1; i < D / 32; ++i) {
        M = fmaxf(M, s_red[i]);
    }
    if (d < n_active) {
        s_w[d] = expf(ms - M);
    }
    __syncthreads();
    float L = 0.f;
    for (int s = 0; s < n_active; ++s) {
        L = fmaf(s_l[s], s_w[s], L);
    }
    float A = 0.f;
#pragma unroll 16
    for (int s = 0; s < n_active; ++s) {
        A = fmaf(ac[s * ac_step], s_w[s], A);
    }
    const float sig = a.proj == NULL
                          ? 1.f
                          : 1.f / (1.f + expf(-a.proj[(size_t)t * a.ld + (size_t)h * 2 * D + D + d]));
    *o = (A / L) * sig;
}

bool aligned_to(const void *p, size_t n) { return ((uintptr_t)p % n) == 0; }

Args arguments(const inference_cuda_attn_decode_q8_args *in) {
    return {(const float *)in->q,
                        (const float *)in->proj,
                        (const signed char *)in->k_codes,
                        (const unsigned short *)in->k_scales,
                        (const signed char *)in->v_codes,
                        (const unsigned short *)in->v_scales,
                        (const int *)in->kv_len,
                        (float *)in->part,
                        (float *)in->out,
                        in->ld,
                        in->m,
                        in->n_head,
                        in->n_kv_head,
                        in->cells,
                        in->max_splits,
                        in->min_keys,
                        in->window,
                        in->ring,
                        in->scale};
}

int paged_gqa_group(const inference_cuda_attn_decode_q8_args *a) {
    if (a == NULL || a->m != 1 || a->n_kv_head < 1 || a->n_kv_head > 64 ||
        (a->head_dim != 128 && a->head_dim != 256) || a->n_head <= 0 ||
        (a->n_head % a->n_kv_head) != 0) {
        return 0;
    }
    const int g = a->n_head / a->n_kv_head;
    if (g == 4 || g == 8 || (a->head_dim == 128 && g == 16)) {
        return g;
    }
    return 0;
}

bool paged_geometry(const inference_cuda_attn_decode_q8_args *a, int visible_keys) {
    return paged_gqa_group(a) != 0 &&
           a->max_splits == kMaxSplits && a->min_keys >= kTile && a->min_keys <= (1 << 20) &&
           a->min_keys % kTile == 0 && a->cells >= 1 &&
           (long long)a->cells <= (long long)a->min_keys * kMaxSplits &&
           visible_keys >= 1 && visible_keys <= a->cells && a->window == 0 && a->ring == 0;
}

bool valid_partial(const inference_cuda_attn_decode_q8_args *a, int visible_keys, int group) {
    return paged_geometry(a, visible_keys) && a->cells == a->min_keys &&
           group >= 0 && group < kMaxSplits && a->scale > 0.f && a->scale < 1e30f &&
           a->q != NULL && aligned_to(a->q, 16) && a->part != NULL && aligned_to(a->part, 16) &&
           a->k_codes != NULL && aligned_to(a->k_codes, 4) &&
           a->k_scales != NULL && aligned_to(a->k_scales, 4) &&
           a->v_codes != NULL && aligned_to(a->v_codes, 4) &&
           a->v_scales != NULL && aligned_to(a->v_scales, 4);
}

bool valid_combine(const inference_cuda_attn_decode_q8_args *a, int visible_keys) {
    return paged_geometry(a, visible_keys) &&
           a->part != NULL && aligned_to(a->part, 16) &&
           a->out != NULL && aligned_to(a->out, 4) &&
           (a->proj == NULL || (aligned_to(a->proj, 4) &&
                               a->ld >= a->n_head * 2 * a->head_dim));
}

bool valid_partial_range(const inference_cuda_attn_decode_q8_args *a, int first_key, int key_count,
                         int group_offset, int num_splits, int &out_active) {
    if (paged_gqa_group(a) == 0 ||
        a->max_splits != kMaxSplits || a->min_keys < kTile || a->min_keys > (1 << 20) ||
        (a->min_keys % kTile) != 0 || a->cells < 1 || a->window != 0 || a->ring != 0 ||
        first_key < 0 || key_count < 1 || (long long)first_key + key_count > a->cells ||
        num_splits < 1 || num_splits > kMaxSplits || group_offset < 0 ||
        !(a->scale > 0.f && a->scale < 1e30f) ||
        a->q == NULL || !aligned_to(a->q, 16) || a->part == NULL || !aligned_to(a->part, 16) ||
        a->k_codes == NULL || !aligned_to(a->k_codes, 4) ||
        a->k_scales == NULL || !aligned_to(a->k_scales, 4) ||
        a->v_codes == NULL || !aligned_to(a->v_codes, 4) ||
        a->v_scales == NULL || !aligned_to(a->v_scales, 4)) {
        return false;
    }
    int chunk = 0;
    split_plan(key_count, num_splits, a->min_keys, chunk, out_active);
    return out_active >= 1 && group_offset + out_active <= kMaxSplits;
}

bool valid_combine_groups(const inference_cuda_attn_decode_q8_args *a, int num_groups) {
    return paged_gqa_group(a) != 0 &&
           a->max_splits == kMaxSplits && a->window == 0 && a->ring == 0 &&
           num_groups >= 1 && num_groups <= kMaxSplits &&
           a->part != NULL && aligned_to(a->part, 16) &&
           a->out != NULL && aligned_to(a->out, 4) &&
           (a->proj == NULL || (aligned_to(a->proj, 4) &&
                               a->ld >= a->n_head * 2 * a->head_dim));
}


// Bitwise twin of attn_q8_peak_part_k<D, false, false, 8> for a single paged group so paged
// D=128 and D=256 attention get the same zero-spill peak bandwidth and stay bit-exact with dense.
template <int D>
__global__ void __launch_bounds__(256, 2)
attn_q8_peak_paged_part_k(Args a, int first_key, int key_count, int output_group, int num_splits) {
    constexpr int G = kGroup;
    constexpr int kDpL = D / 32;
    constexpr int kNq4 = kDpL / 4;
    constexpr int kGroups = D / kQuant;
    constexpr int kScaleShift = (D == 256) ? 2 : 3;
    constexpr int kPeakTile = 1024;
    constexpr int kBatch = 8;
    constexpr int kBlkShift = 6;
    constexpr int kBlkMask = ~63;
    constexpr int kFoldH = 4;
    constexpr int kSaccBytes = G * D * 4;
    static_assert(D == 128 || D == 256, "peak paged kernel supports head_dim 128 or 256");

    __shared__ __align__(16) unsigned char smem[kSaccBytes + 160 + 256 + 256 + kPeakTile * G * 4];
    float (*s_acc)[D] = reinterpret_cast<float (*)[D]>(smem);
    float *s_corr = reinterpret_cast<float *>(smem + kSaccBytes);
    float *s_m_run = reinterpret_cast<float *>(smem + kSaccBytes + 32);
    float *s_l_run = reinterpret_cast<float *>(smem + kSaccBytes + 64);
    int *s_meta = reinterpret_cast<int *>(smem + kSaccBytes + 96);
    float (*s_wm_max)[G] = reinterpret_cast<float (*)[G]>(smem + kSaccBytes + 160);
    float (*s_wm_sum)[G] = reinterpret_cast<float (*)[G]>(smem + kSaccBytes + 160 + 256);
    float (*s_p)[G] = reinterpret_cast<float (*)[G]>(smem + kSaccBytes + 160 + 256 + 256);
    float (*s_vred)[8][D] =
        reinterpret_cast<float (*)[8][D]>(smem + kSaccBytes + 160 + 256 + 256);

    const int s = blockIdx.x, kvh = blockIdx.y, t = blockIdx.z;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    {
        if (first_key < 0 || key_count < 1 || first_key + key_count > a.cells) {
            return;
        }
        const int first = first_key;
        const int count = key_count;
        int chunk, n_active;
        split_plan(count, num_splits, a.min_keys, chunk, n_active);
        if (s >= n_active) {
            return;
        }
        if (tid == 0) {
            const int kb = s * chunk;
            s_meta[0] = kb;
            s_meta[1] = min(count, kb + chunk);
            s_meta[2] = first;
            s_meta[3] = a.cells;
        }
    }
    if (lane == 0) {
        s_m_run[warp] = -INFINITY;
        s_l_run[warp] = 0.f;
    }
    __syncthreads();

    for (int base = s_meta[0]; base < s_meta[1]; base += kPeakTile) {
        {
            const int nvalid = min(kPeakTile, s_meta[1] - base);
            const int first = s_meta[2];
            const int rw_cells = s_meta[3];
            const size_t code_stride = (size_t)rw_cells * D;
            const size_t scale_stride = (size_t)rw_cells * kGroups;
            const float *q_kvh =
                a.q + ((size_t)t * a.n_head + (size_t)kvh * G) * D + kDpL * lane;
            const signed char *kp = a.k_codes + (size_t)kvh * code_stride + kDpL * lane;
            const unsigned short *ksp =
                a.k_scales + (size_t)kvh * scale_stride + (lane >> kScaleShift);
            float4 qv[G][kNq4];
#pragma unroll
            for (int g = 0; g < G; ++g) {
                const float *qh = q_kvh + (size_t)g * D;
#pragma unroll
                for (int c = 0; c < kNq4; ++c) {
                    float4 q4 = __ldg(reinterpret_cast<const float4 *>(qh + 4 * c));
                    q4.x *= a.scale; q4.y *= a.scale; q4.z *= a.scale; q4.w *= a.scale;
                    qv[g][c] = q4;
                }
            }
            const int n_blk = nvalid >> kBlkShift;
#pragma unroll 1
            for (int blk = 0; blk < n_blk; ++blk) {
                CodeWordT<D> kc[kBatch];
                unsigned ks_p[kBatch / 2];
                const size_t r0 = (size_t)(first + base + (blk << kBlkShift) + warp);
                const signed char *kb = kp + r0 * D;
                const unsigned short *ksb = ksp + r0 * kGroups;
#pragma unroll
                for (int b = 0; b < kBatch; ++b) {
                    kc[b] = load_code<D>(kb + (size_t)(8 * b) * D, true);
                }
#pragma unroll
                for (int b = 0; b < kBatch / 2; ++b) {
                    ks_p[b] = (unsigned)ld_cs_u16(ksb + (size_t)(16 * b) * kGroups) |
                              ((unsigned)ld_cs_u16(ksb + (size_t)(16 * b + 8) * kGroups) << 16);
                }
#pragma unroll
                for (int b = 0; b < kBatch; ++b) {
                    const unsigned short sb =
                        (b & 1) ? (unsigned short)(ks_p[b >> 1] >> 16)
                                : (unsigned short)(ks_p[b >> 1] & 0xffffu);
                    const float ksf = h2f(sb);
                    float dots[G];
                    {
                        float kf0[4];
                        if constexpr (D == 256) {
                            unpack4_f32_exact(kc[b].x, kf0);
                        } else {
                            unpack4_f32_exact(kc[b], kf0);
                        }
#pragma unroll
                        for (int g = 0; g < G; ++g) {
                            float p = qv[g][0].x * kf0[0];
                            p = fmaf(qv[g][0].y, kf0[1], p);
                            p = fmaf(qv[g][0].z, kf0[2], p);
                            p = fmaf(qv[g][0].w, kf0[3], p);
                            dots[g] = (D == 128) ? (p * ksf) : p;
                        }
                    }
                    if constexpr (kNq4 == 2) {
                        float kf1[4];
                        unpack4_f32_exact(kc[b].y, kf1);
#pragma unroll
                        for (int g = 0; g < G; ++g) {
                            float p = fmaf(qv[g][1].x, kf1[0], dots[g]);
                            p = fmaf(qv[g][1].y, kf1[1], p);
                            p = fmaf(qv[g][1].z, kf1[2], p);
                            p = fmaf(qv[g][1].w, kf1[3], p);
                            dots[g] = p * ksf;
                        }
                    }
                    int head;
                    const float sum = reduce8(dots, lane, head);
                    if ((lane & 3) == 0) {
                        s_p[(blk << kBlkShift) + warp + 8 * b][head] = sum;
                    }
                }
            }
#pragma unroll 1
            for (int j = (nvalid & kBlkMask) + warp; j < nvalid; j += 8) {
                const size_t row = (size_t)(first + base + j);
                const CodeWordT<D> cur_kc = load_code<D>(kp + row * D, true);
                const unsigned short cur_ks = ld_cs_u16(ksp + row * kGroups);
                const float ksf = h2f(cur_ks);
                float dots[G];
                {
                    float kf0[4];
                    if constexpr (D == 256) {
                        unpack4_f32_exact(cur_kc.x, kf0);
                    } else {
                        unpack4_f32_exact(cur_kc, kf0);
                    }
#pragma unroll
                    for (int g = 0; g < G; ++g) {
                        float p = qv[g][0].x * kf0[0];
                        p = fmaf(qv[g][0].y, kf0[1], p);
                        p = fmaf(qv[g][0].z, kf0[2], p);
                        p = fmaf(qv[g][0].w, kf0[3], p);
                        dots[g] = (D == 128) ? (p * ksf) : p;
                    }
                }
                if constexpr (kNq4 == 2) {
                    float kf1[4];
                    unpack4_f32_exact(cur_kc.y, kf1);
#pragma unroll
                    for (int g = 0; g < G; ++g) {
                        float p = fmaf(qv[g][1].x, kf1[0], dots[g]);
                        p = fmaf(qv[g][1].y, kf1[1], p);
                        p = fmaf(qv[g][1].z, kf1[2], p);
                        p = fmaf(qv[g][1].w, kf1[3], p);
                        dots[g] = p * ksf;
                    }
                }
                int head;
                const float sum = reduce8(dots, lane, head);
                if ((lane & 3) == 0) {
                    s_p[j][head] = sum;
                }
            }
        }
        __syncthreads();

        {
            const int nvalid = min(kPeakTile, s_meta[1] - base);
            const int h = lane & 7;
            const int k4 = lane >> 3;
            const int n_pass = (nvalid + 31) >> 5;
            float ml_max = -INFINITY;
            for (int pass = 0; pass < n_pass; ++pass) {
                const int j = (pass << 5) + (warp << 2) + k4;
                if (j < nvalid) {
                    ml_max = fmaxf(ml_max, s_p[j][h]);
                }
            }
            ml_max = fmaxf(ml_max, __shfl_xor_sync(0xffffffffu, ml_max, 8));
            ml_max = fmaxf(ml_max, __shfl_xor_sync(0xffffffffu, ml_max, 16));
            if (k4 == 0) {
                s_wm_max[warp][h] = ml_max;
            }
            __syncthreads();
            float m_new_h = s_m_run[h];
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                m_new_h = fmaxf(m_new_h, s_wm_max[w][h]);
            }
            float psum = 0.f;
            for (int pass = 0; pass < n_pass; ++pass) {
                const int j = (pass << 5) + (warp << 2) + k4;
                if (j < nvalid) {
                    const float p = expf(s_p[j][h] - m_new_h);
                    s_p[j][h] = p;
                    psum += p;
                }
            }
            psum += __shfl_xor_sync(0xffffffffu, psum, 8);
            psum += __shfl_xor_sync(0xffffffffu, psum, 16);
            if (k4 == 0) {
                s_wm_sum[warp][h] = psum;
            }
            __syncthreads();
            const float m_new_w = __shfl_sync(0xffffffffu, m_new_h, warp);
            if (lane == 0) {
                float ps = 0.f;
#pragma unroll
                for (int w = 0; w < 8; ++w) {
                    ps += s_wm_sum[w][warp];
                }
                const float m_old = s_m_run[warp];
                const float corr = expf(m_old - m_new_w);
                s_l_run[warp] = s_l_run[warp] * corr + ps;
                s_m_run[warp] = m_new_w;
                s_corr[warp] = corr;
            }
        }

        {
            float acc_t[G][kDpL];
#pragma unroll
            for (int g = 0; g < G; ++g) {
#pragma unroll
                for (int i = 0; i < kDpL; ++i) {
                    acc_t[g][i] = 0.f;
                }
            }
            {
                const int nvalid = min(kPeakTile, s_meta[1] - base);
                const int first = s_meta[2];
                const int rw_cells = s_meta[3];
                const size_t code_stride = (size_t)rw_cells * D;
                const size_t scale_stride = (size_t)rw_cells * kGroups;
                const signed char *vp = a.v_codes + (size_t)kvh * code_stride + kDpL * lane;
                const unsigned short *vsp =
                    a.v_scales + (size_t)kvh * scale_stride + (lane >> kScaleShift);
                const int n_blk = nvalid >> kBlkShift;
#pragma unroll 1
                for (int blk = 0; blk < n_blk; ++blk) {
                    CodeWordT<D> vc[kBatch];
                    unsigned vs_p[kBatch / 2];
                    const size_t r0 = (size_t)(first + base + (blk << kBlkShift) + warp);
                    const signed char *vb = vp + r0 * D;
                    const unsigned short *vsb = vsp + r0 * kGroups;
#pragma unroll
                    for (int b = 0; b < kBatch; ++b) {
                        vc[b] = load_code<D>(vb + (size_t)(8 * b) * D, true);
                    }
#pragma unroll
                    for (int b = 0; b < kBatch / 2; ++b) {
                        vs_p[b] =
                            (unsigned)ld_cs_u16(vsb + (size_t)(16 * b) * kGroups) |
                            ((unsigned)ld_cs_u16(vsb + (size_t)(16 * b + 8) * kGroups) << 16);
                    }
#pragma unroll
                    for (int b = 0; b < kBatch; ++b) {
                        const int j = (blk << kBlkShift) + warp + 8 * b;
                        const unsigned short sb =
                            (b & 1) ? (unsigned short)(vs_p[b >> 1] >> 16)
                                    : (unsigned short)(vs_p[b >> 1] & 0xffffu);
                        const float vsf = h2f(sb);
                        {
                            float vf0[4];
                            if constexpr (D == 256) {
                                unpack4_f32_exact(vc[b].x, vf0);
                            } else {
                                unpack4_f32_exact(vc[b], vf0);
                            }
#pragma unroll
                            for (int g4 = 0; g4 < G; g4 += 4) {
                                float4 p4 = *reinterpret_cast<const float4 *>(&s_p[j][g4]);
                                p4.x *= vsf; p4.y *= vsf; p4.z *= vsf; p4.w *= vsf;
#pragma unroll
                                for (int i = 0; i < 4; ++i) {
                                    acc_t[g4 + 0][i] = fmaf(p4.x, vf0[i], acc_t[g4 + 0][i]);
                                    acc_t[g4 + 1][i] = fmaf(p4.y, vf0[i], acc_t[g4 + 1][i]);
                                    acc_t[g4 + 2][i] = fmaf(p4.z, vf0[i], acc_t[g4 + 2][i]);
                                    acc_t[g4 + 3][i] = fmaf(p4.w, vf0[i], acc_t[g4 + 3][i]);
                                }
                            }
                        }
                        if constexpr (kDpL == 8) {
                            float vf1[4];
                            unpack4_f32_exact(vc[b].y, vf1);
#pragma unroll
                            for (int g4 = 0; g4 < G; g4 += 4) {
                                float4 p4 = *reinterpret_cast<const float4 *>(&s_p[j][g4]);
                                p4.x *= vsf; p4.y *= vsf; p4.z *= vsf; p4.w *= vsf;
#pragma unroll
                                for (int i = 0; i < 4; ++i) {
                                    acc_t[g4 + 0][4 + i] = fmaf(p4.x, vf1[i], acc_t[g4 + 0][4 + i]);
                                    acc_t[g4 + 1][4 + i] = fmaf(p4.y, vf1[i], acc_t[g4 + 1][4 + i]);
                                    acc_t[g4 + 2][4 + i] = fmaf(p4.z, vf1[i], acc_t[g4 + 2][4 + i]);
                                    acc_t[g4 + 3][4 + i] = fmaf(p4.w, vf1[i], acc_t[g4 + 3][4 + i]);
                                }
                            }
                        }
                    }
                }
#pragma unroll 1
                for (int j = (nvalid & kBlkMask) + warp; j < nvalid; j += 8) {
                    const size_t row = (size_t)(first + base + j);
                    const CodeWordT<D> cur_vc = load_code<D>(vp + row * D, true);
                    const unsigned short cur_vs = ld_cs_u16(vsp + row * kGroups);
                    const float vsf = h2f(cur_vs);
                    float vf[kDpL];
                    if constexpr (D == 256) {
                        unpack4_f32_exact(cur_vc.x, reinterpret_cast<float (&)[4]>(vf[0]));
                        unpack4_f32_exact(cur_vc.y, reinterpret_cast<float (&)[4]>(vf[4]));
                    } else {
                        unpack4_f32_exact(cur_vc, reinterpret_cast<float (&)[4]>(vf[0]));
                    }
#pragma unroll
                    for (int g4 = 0; g4 < G; g4 += 4) {
                        float4 p4 = *reinterpret_cast<const float4 *>(&s_p[j][g4]);
                        p4.x *= vsf; p4.y *= vsf; p4.z *= vsf; p4.w *= vsf;
#pragma unroll
                        for (int i = 0; i < kDpL; ++i) {
                            acc_t[g4 + 0][i] = fmaf(p4.x, vf[i], acc_t[g4 + 0][i]);
                            acc_t[g4 + 1][i] = fmaf(p4.y, vf[i], acc_t[g4 + 1][i]);
                            acc_t[g4 + 2][i] = fmaf(p4.z, vf[i], acc_t[g4 + 2][i]);
                            acc_t[g4 + 3][i] = fmaf(p4.w, vf[i], acc_t[g4 + 3][i]);
                        }
                    }
                }
            }

            const bool is_first = (base == s_meta[0]);
            const bool is_last = (base + kPeakTile >= s_meta[1]);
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
                        const float sum =
                            s_vred[h][0][tid] + s_vred[h][1][tid] + s_vred[h][2][tid] +
                            s_vred[h][3][tid] + s_vred[h][4][tid] + s_vred[h][5][tid] +
                            s_vred[h][6][tid] + s_vred[h][7][tid];
                        const float val =
                            is_first ? sum : fmaf(s_acc[g0 + h][tid], s_corr[g0 + h], sum);
                        if (is_last) {
                            const size_t cell =
                                ((size_t)t * a.n_kv_head + kvh) * a.max_splits + (output_group + s);
                            const size_t n_cells = (size_t)a.m * a.n_kv_head * a.max_splits;
                            float *ac = a.part + n_cells * G * 2 + cell * G * D;
                            ac[(size_t)(g0 + h) * D + tid] = val;
                        } else {
                            s_acc[g0 + h][tid] = val;
                        }
                    }
                }
            }
            if (!is_last) {
                __syncthreads();
            }
        }
    }

    if (lane == 0) {
        const size_t cell = ((size_t)t * a.n_kv_head + kvh) * a.max_splits + (output_group + s);
        float *ml = a.part + cell * G * 2;
        ml[warp * 2] = s_m_run[warp];
        ml[warp * 2 + 1] = s_l_run[warp];
    }
}

bool paged_peak_enabled() {
    static const bool enabled = [] {
        const bool r1 = fifi_cuda_env::parse_default_on_named(
            "INFERENCE_CUDA_KV8_ATTN_R1", std::getenv("INFERENCE_CUDA_KV8_ATTN_R1"));
        const bool pref = fifi_cuda_env::parse_default_on_named(
            "INFERENCE_CUDA_KV8_ATTN_V_PREFETCH",
            std::getenv("INFERENCE_CUDA_KV8_ATTN_V_PREFETCH"));
        const bool peak = fifi_cuda_env::parse_default_on_named(
            "INFERENCE_CUDA_KV8_ATTN_PEAK", std::getenv("INFERENCE_CUDA_KV8_ATTN_PEAK"));
        return r1 && pref && peak;
    }();
    return enabled;
}

template <int D>
static void dispatch_paged_partial_dim(const Args &a, int g, int first_key, int key_count,
                                       int group_offset, int num_splits, dim3 grid,
                                       cudaStream_t s) {
    if (g == 4) {
        attn_q8_paged_part_k<D, 4><<<grid, 256, 0, s>>>(
            a, first_key, key_count, group_offset, num_splits);
    } else if (g == 8) {
        attn_q8_paged_part_k<D, 8><<<grid, 256, 0, s>>>(
            a, first_key, key_count, group_offset, num_splits);
    } else if constexpr (D == 128) {
        attn_q8_paged_part_k<128, 16><<<grid, 256, 0, s>>>(
            a, first_key, key_count, group_offset, num_splits);
    }
}

static void launch_paged_partial_grid(const Args &a, int head_dim, int first_key, int key_count,
                                      int group_offset, int num_splits, int n_active,
                                      cudaStream_t s) {
    const int g = a.n_head / a.n_kv_head;
    const dim3 grid((unsigned)n_active, (unsigned)a.n_kv_head, 1u);
    if (g == 8 && paged_peak_enabled() &&
        (head_dim == 128 || (aligned_to(a.k_codes, 8) && aligned_to(a.v_codes, 8)))) {
        if (head_dim == 128) {
            static const bool carved_128 = [] {
                cudaFuncSetAttribute(
                    reinterpret_cast<const void *>(attn_q8_peak_paged_part_k<128>),
                    cudaFuncAttributePreferredSharedMemoryCarveout,
                    cudaSharedmemCarveoutMaxShared);
                (void)cudaGetLastError();
                return true;
            }();
            (void)carved_128;
            attn_q8_peak_paged_part_k<128><<<grid, 256, 0, s>>>(
                a, first_key, key_count, group_offset, num_splits);
        } else {
            static const bool carved_256 = [] {
                cudaFuncSetAttribute(
                    reinterpret_cast<const void *>(attn_q8_peak_paged_part_k<256>),
                    cudaFuncAttributePreferredSharedMemoryCarveout,
                    cudaSharedmemCarveoutMaxShared);
                (void)cudaGetLastError();
                return true;
            }();
            (void)carved_256;
            attn_q8_peak_paged_part_k<256><<<grid, 256, 0, s>>>(
                a, first_key, key_count, group_offset, num_splits);
        }
    } else if (head_dim == 128) {
        dispatch_paged_partial_dim<128>(
            a, g, first_key, key_count, group_offset, num_splits, grid, s);
    } else {
        dispatch_paged_partial_dim<256>(
            a, g, first_key, key_count, group_offset, num_splits, grid, s);
    }
}

template <int D>
static void dispatch_paged_combine_dim(const Args &a, int g, bool by_groups, int arg,
                                       cudaStream_t s) {
    const dim3 grid((unsigned)a.n_head, 1u);
    if (g == 4) {
        if (by_groups) {
            attn_q8_paged_combine_groups_k<D, 4><<<grid, D, 0, s>>>(a, arg);
        } else {
            attn_q8_paged_combine_k<D, 4><<<grid, D, 0, s>>>(a, arg);
        }
    } else if (g == 8) {
        if (by_groups) {
            attn_q8_paged_combine_groups_k<D, 8><<<grid, D, 0, s>>>(a, arg);
        } else {
            attn_q8_paged_combine_k<D, 8><<<grid, D, 0, s>>>(a, arg);
        }
    } else if constexpr (D == 128) {
        if (by_groups) {
            attn_q8_paged_combine_groups_k<128, 16><<<grid, 128, 0, s>>>(a, arg);
        } else {
            attn_q8_paged_combine_k<128, 16><<<grid, 128, 0, s>>>(a, arg);
        }
    }
}

static void launch_paged_combine(const Args &a, int head_dim, bool by_groups, int arg,
                                 cudaStream_t s) {
    const int g = a.n_head / a.n_kv_head;
    if (head_dim == 128) {
        dispatch_paged_combine_dim<128>(a, g, by_groups, arg, s);
    } else {
        dispatch_paged_combine_dim<256>(a, g, by_groups, arg, s);
    }
}

}  // namespace

// Selective page entries: unused pointers are allowed null and are never dereferenced.
extern "C" int inference_cuda_attn_decode_q8_partial_launch(
    const inference_cuda_attn_decode_q8_args *in, int visible_keys, int group,
    void *stream, int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (!valid_partial(in, visible_keys, group)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        const Args a = arguments(in);
        const cudaStream_t s = (cudaStream_t)stream;
        launch_paged_partial_grid(a, in->head_dim, 0, visible_keys, group, 1, 1, s);
        Failure failure;
        failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
        report_stage(out_stage, failure.stage);
        return (int)failure.err;
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

extern "C" int inference_cuda_attn_decode_q8_partial_range_launch(
    const inference_cuda_attn_decode_q8_args *in, int first_key, int key_count,
    int group_offset, int num_splits, void *stream, int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        int n_active = 0;
        if (!valid_partial_range(in, first_key, key_count, group_offset, num_splits, n_active)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        const Args a = arguments(in);
        const cudaStream_t s = (cudaStream_t)stream;
        launch_paged_partial_grid(a, in->head_dim, first_key, key_count, group_offset, num_splits,
                                  n_active, s);
        Failure failure;
        failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
        report_stage(out_stage, failure.stage);
        return (int)failure.err;
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

extern "C" int inference_cuda_attn_decode_q8_combine_launch(
    const inference_cuda_attn_decode_q8_args *in, int visible_keys,
    void *stream, int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (!valid_combine(in, visible_keys)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        const Args a = arguments(in);
        const cudaStream_t s = (cudaStream_t)stream;
        launch_paged_combine(a, in->head_dim, false, visible_keys, s);
        Failure failure;
        failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
        report_stage(out_stage, failure.stage);
        return (int)failure.err;
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

extern "C" int inference_cuda_attn_decode_q8_combine_groups_launch(
    const inference_cuda_attn_decode_q8_args *in, int num_groups,
    void *stream, int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (!valid_combine_groups(in, num_groups)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        const Args a = arguments(in);
        const cudaStream_t s = (cudaStream_t)stream;
        launch_paged_combine(a, in->head_dim, true, num_groups, s);
        Failure failure;
        failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
        report_stage(out_stage, failure.stage);
        return (int)failure.err;
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}
