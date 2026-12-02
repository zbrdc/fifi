/*
 * The KV8 split-KV decode attention kernel of the resident decode step: the same split-KV
 * decode attention as attn_decode.cu, reading the int8 codes and the fp16 scales of the frozen
 * KV8 planes that kv8_append writes instead of an fp16 cache.
 *
 * The split-KV scheme with a fixed-order combine follows
 * this repository's own attn_decode.cu (the technique is public, Flash-Decoding, Dao et
 * al. 2023); the packed int8 layout with one fp16 scale per 32 values read in contiguous
 * 64-cell tiles and dequantized in registers is the design idea of Strata's laguna_kv8 flash
 * decode. The code is original CUDA C
 * for sm_86 (sm_72 compiles).
 *
 * What it computes, per token t of m and query head h (kv head h / G, G = 8):
 *   out[t][h][d] = sum_j softmax_j(scale * q[t][h] . K[j][kv]) * V[j][kv][d] * sigmoid(gate)
 * where K and V are the dequantized values code * f32(stored fp16 scale), read once per kv head
 * for all G query heads, dequantized in registers (no scratch beyond `part`). Accumulation is
 * f32, every reduction has a fixed order and there is no float atomic.
 *
 * Two launches on one stream (as attn_decode):
 *   attn_q8_part_k     grid (max_splits, n_kv_head, m), 256 threads. Tiles of 64 keys (one
 *                      contiguous 64-cell run of a linear cache); online softmax per warp-head;
 *                      one partial (max, sum, weighted V) per query head goes to `part`.
 *   attn_q8_combine_k  grid (n_head, m), head_dim threads. Merges the partials of the active
 *                      splits in index order, divides, applies the gate, writes out.
 * kv_len is read from the device when the kernels run, so one captured graph serves every
 * position. A kv_len outside [1, cells - (m - 1)] (a ring takes any positive value below 2^30)
 * writes NaN to out.
 */
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>
#include <cstdlib>
#ifdef INFERENCE_CUDA_ARMS_QUALIFICATION
#include <atomic>
#include <cstdio>
#endif

#include "abi.h"
#include "device.h"
#include "resident/attn_decode_q8.h"
#include "resident/multi_row.h"
#include "resident/attn_split_reduce.cuh"
#include "resident/hadamard_fwht.cuh"

namespace {

constexpr int kGroup = 8;   // query heads per kv head; the lane layout of reduce8 assumes 8
constexpr int kQuant = 32;  // values per fp16 scale: the frozen group of the KV8 format
constexpr int kTile = 64;   // keys per tile: the contiguous 64-cell run the kernel reads
constexpr int kMaxM = 16;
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
    const float *sinks = nullptr;  // private launch args only; the external ABI is unchanged
    // The many-rows entry: row t of the launch is one token of its own sequence (m rows, one token each);
    // rows[t] holds that sequence's planes and its step block. Null for every other launch.
    const inference_cuda_kv_row *rows = nullptr;
    uint64_t sign_seed = inference::kHadamardSkipSeed;
};

// The planes and the visible-key word of one grid row: the launch's own for a single sequence
// (token t sees kv_len + t keys), the row table's for the many-rows entry (row t sees the kv_len
// word of its own step block, 8 bytes in, and nothing else).
struct RowView {
    const signed char *k_codes;
    const unsigned short *k_scales;
    const signed char *v_codes;
    const unsigned short *v_scales;
    int kv_len;
    int cells;  // plane cells per head of this row's planes
};

template <bool kMany>
__device__ inline RowView row_of(const Args &a, int t) {
    if constexpr (kMany) {
        const inference_cuda_kv_row &r = a.rows[t];
        return {(const signed char *)r.k_codes, (const unsigned short *)r.k_scales,
                (const signed char *)r.v_codes, (const unsigned short *)r.v_scales,
                *(const int *)((const char *)r.step + INFERENCE_CUDA_STEP_KV_LEN_OFFSET),
                (int)r.cells};
    } else {
        return {a.k_codes, a.k_scales, a.v_codes, a.v_scales, *a.kv_len, a.cells};
    }
}

// Key range plan from the number of keys alone, as attn_decode.cu: n_split splits of `chunk`
// keys (a multiple of the tile) cover n_keys; split s owns [s * chunk, min(n_keys, (s+1)*chunk)).
// The qualification FFI keeps a separate HOST mirror of this arithmetic; the pin
// test pins both to exact values so the two copies cannot drift.
__device__ inline void split_plan(int n_keys, int max_splits, int min_keys, int &chunk,
                                  int &n_active) {
    const int want = (n_keys + min_keys - 1) / min_keys;
    const int n_split = min(max(want, 1), max_splits);
    chunk = (((n_keys + n_split - 1) / n_split) + kTile - 1) / kTile * kTile;
    n_active = (n_keys + chunk - 1) / chunk;
}

// kv_len must leave room for the m tokens in a linear cache; a ring takes any positive length.
template <bool kMany>
__device__ inline bool kv_ok(const Args &a, int kv_len, int cells) {
    // A many-rows launch appends one token per row, so a linear cache needs no headroom.
    return kv_len >= 1 && (a.ring > 0 ? kv_len < (1 << 30) : kv_len <= cells - (kMany ? 0 : a.m - 1));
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

__device__ inline float warp_max_a(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
__device__ inline float warp_sum_a(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ inline float h2f(unsigned short bits) { return __half2float(__ushort_as_half(bits)); }

// Reduces eight per-lane partial sums (one per query head) over the 32 lanes with 9 shuffles,
// as attn_decode.cu: lane l with (l & 3) == 0 holds the full sum of head
// ((l >> 4) & 1) * 4 + ((l >> 3) & 1) * 2 + ((l >> 2) & 1); the order is fixed.
__device__ inline float reduce8(const float (&a)[8], int lane, int &head) {
    const unsigned full = 0xffffffffu;
    const bool h16 = lane & 16, h8 = lane & 8, h4 = lane & 4;
    float b[4], c[2];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float keep = h16 ? a[i + 4] : a[i], give = h16 ? a[i] : a[i + 4];
        b[i] = keep + __shfl_xor_sync(full, give, 16);
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const float keep = h8 ? b[i + 2] : b[i], give = h8 ? b[i] : b[i + 2];
        c[i] = keep + __shfl_xor_sync(full, give, 8);
    }
    const float keep = h4 ? c[1] : c[0], give = h4 ? c[0] : c[1];
    float d = keep + __shfl_xor_sync(full, give, 4);
    d += __shfl_xor_sync(full, d, 2);
    d += __shfl_xor_sync(full, d, 1);
    head = (h16 ? 4 : 0) + (h8 ? 2 : 0) + (h4 ? 1 : 0);
    return d;
}

// Reduces four per-lane partial sums (one per query head, G = 4) over the 32 lanes with 6 shuffles
// in fixed order: lane l with (l & 7) == 0 holds the full sum of head
// ((l >> 4) & 1) * 2 + ((l >> 3) & 1).
__device__ inline float reduce4(const float (&a)[4], int lane, int &head) {
    const unsigned full = 0xffffffffu;
    const bool h16 = lane & 16, h8 = lane & 8;
    float b[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const float keep = h16 ? a[i + 2] : a[i], give = h16 ? a[i] : a[i + 2];
        b[i] = keep + __shfl_xor_sync(full, give, 16);
    }
    const float keep = h8 ? b[1] : b[0], give = h8 ? b[0] : b[1];
    float d = keep + __shfl_xor_sync(full, give, 8);
    d += __shfl_xor_sync(full, d, 4);
    d += __shfl_xor_sync(full, d, 2);
    d += __shfl_xor_sync(full, d, 1);
    head = (h16 ? 2 : 0) + (h8 ? 1 : 0);
    return d;
}

template <int D, bool kMany = false, bool kHadamard = false>
__global__ void __launch_bounds__(256) attn_q8_part_k(Args a) {
    constexpr int G = kGroup, NCH = D / 128;  // chunks of 4 dims per lane: 2 (D 256) or 1 (D 128)
    static_assert(D == 128 || D == 256, "head_dim 128 or 256");
    __shared__ float s_sc[G][kTile + 1];      // scores of the tile, head-major, padded
    __shared__ __align__(16) float s_p[kTile][G];  // probabilities, key-major (float4 reads)
    __shared__ float s_corr[G];
    __shared__ __align__(16) float s_fwht[kHadamard ? D : 1];
    const int s = blockIdx.x, kvh = blockIdx.y, t = blockIdx.z;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const RowView rw = row_of<kMany>(a, t);
    const int kv_len = rw.kv_len;
    if (!kv_ok<kMany>(a, kv_len, rw.cells)) {
        return;
    }
    const int n_keys = kMany ? kv_len : kv_len + t;
    int first, count;
    visible(a, n_keys, first, count);
    int chunk, n_active;
    split_plan(count, a.max_splits, a.min_keys, chunk, n_active);
    if (s >= n_active) {
        return;
    }
    const int k_begin = s * chunk, k_end = min(count, k_begin + chunk);
    const int groups = D / kQuant;
    const size_t code_stride = (size_t)rw.cells * D;    // cells of one kv head of codes
    const size_t scale_stride = (size_t)rw.cells * groups;
    const bool own = tid < D;  // one dimension per thread; with D 128 only threads 0..127 own one

    // This lane's dims are 4 * lane .. +3, and for D 256 also 128 + 4 * lane .. +3; the group of
    // chunk c is 4c + lane / 8. q is pre-scaled once.
    float4 qv[G][2];
    if constexpr (kHadamard) {
        const float sgn = own ? inference::hadamard_rademacher_sign(a.sign_seed, tid) : 1.0f;
#pragma unroll
        for (int g = 0; g < G; ++g) {
            const float *qh = a.q + ((size_t)t * a.n_head + (size_t)kvh * G + g) * D;
            const float q_in = own ? (qh[tid] * sgn) : 0.0f;
            const float q_rot = inference::fwht_block<D>(q_in, s_fwht);
            if (own) {
                s_fwht[tid] = q_rot * a.scale;
            }
            __syncthreads();
#pragma unroll
            for (int c = 0; c < NCH; ++c) {
                qv[g][c] = *reinterpret_cast<const float4 *>(s_fwht + 128 * c + 4 * lane);
            }
            __syncthreads();
        }
    } else {
#pragma unroll
        for (int g = 0; g < G; ++g) {
            const float *qh = a.q + ((size_t)t * a.n_head + (size_t)kvh * G + g) * D;
#pragma unroll
            for (int c = 0; c < NCH; ++c) {
                qv[g][c] = *reinterpret_cast<const float4 *>(qh + 128 * c + 4 * lane);
                qv[g][c].x *= a.scale; qv[g][c].y *= a.scale; qv[g][c].z *= a.scale; qv[g][c].w *= a.scale;
            }
        }
    }
    float acc[G];
#pragma unroll
    for (int g = 0; g < G; ++g) {
        acc[g] = 0.f;
    }
    float m_run = -INFINITY, l_run = 0.f;  // head `warp`'s running max and sum, same in every lane

    for (int base = k_begin; base < k_end; base += kTile) {
        const int nvalid = min(kTile, k_end - base);
        // V of this tile, one dimension per thread, codes and scale bits in registers, issued
        // first so its latency overlaps the scores; the threads that own no dimension take part
        // in score/softmax work and all barriers.
        signed char vc[kTile];
        unsigned short vs[kTile];
        if (own) {
            const signed char *vcol = rw.v_codes + (size_t)kvh * code_stride + tid;
            const unsigned short *vrow =
                rw.v_scales + (size_t)kvh * scale_stride + (tid / kQuant);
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
                    rw.k_codes + (size_t)kvh * code_stride +
                    (size_t)cache_cell(a, first, base + j) * D;
                const unsigned short *ks = rw.k_scales + (size_t)kvh * scale_stride +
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
                float dots[8];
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
                const float sum = reduce8(dots, lane, head);
                if ((lane & 3) == 0) {
                    s_sc[head][j] = sum;
                }
            }
        }
        __syncthreads();
        // Phase 2: softmax statistics of head `warp` over the whole 64-key tile, in two 32-lane
        // passes with a fixed order: the exact max first, then the probabilities under it.
        {
            float m_new = m_run;
            for (int half = 0; half < kTile / 32; ++half) {
                const int j = half * 32 + lane;
                const float sc = j < nvalid ? s_sc[warp][j] : -INFINITY;
                m_new = fmaxf(m_new, warp_max_a(sc));
            }
            const float corr = expf(m_run - m_new);
            float psum = 0.f;
            for (int half = 0; half < kTile / 32; ++half) {
                const int j = half * 32 + lane;
                const float sc = j < nvalid ? s_sc[warp][j] : -INFINITY;
                const float p = j < nvalid ? expf(sc - m_new) : 0.f;
                psum += p;  // reduced below, in lane order within each half
                s_p[j][warp] = p;
            }
            l_run = l_run * corr + warp_sum_a(psum);
            m_run = m_new;
            if (lane == 0) {
                s_corr[warp] = corr;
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
                const float4 pb = *reinterpret_cast<const float4 *>(&s_p[j][4]);
                acc[0] = fmaf(pa.x, v, acc[0]); acc[1] = fmaf(pa.y, v, acc[1]);
                acc[2] = fmaf(pa.z, v, acc[2]); acc[3] = fmaf(pa.w, v, acc[3]);
                acc[4] = fmaf(pb.x, v, acc[4]); acc[5] = fmaf(pb.y, v, acc[5]);
                acc[6] = fmaf(pb.z, v, acc[6]); acc[7] = fmaf(pb.w, v, acc[7]);
            }
        }
    }
    // Partial of (token t, kv head, split s): all stats first, then all accumulators, as attn_decode.
    const size_t cell = ((size_t)t * a.n_kv_head + kvh) * a.max_splits + s;
    const size_t n_cells = (size_t)a.m * a.n_kv_head * a.max_splits;
    float *ml = a.part + cell * G * 2;
    float *ac = a.part + n_cells * G * 2 + cell * G * D;
    if (lane == 0) {
        ml[warp * 2] = m_run;
        ml[warp * 2 + 1] = l_run;
    }
    if (own) {
#pragma unroll
        for (int g = 0; g < G; ++g) {
            ac[(size_t)g * D + tid] = acc[g];
        }
    }
}

#ifdef INFERENCE_CUDA_ARMS_QUALIFICATION
// Which kernel ACTUALLY executed on the device: the first thread of block (0,0,0)
// writes its identity here before any early return, and the fixture reads
// the word back after each leg. Unlike the host-side dispatch tag, this cannot pass
// if a launch statement resolves to a different kernel than intended.
__device__ int g_kernel_ran = 0;
#endif

// Separate variant preserves legacy register allocation and flag-off performance.
template <int D, bool kMany = false>
__global__ void __launch_bounds__(256, 2) attn_q8_register_v_part_k(Args a) {
    constexpr int G = kGroup, NCH = D / 128;  // chunks of 4 dims per lane: 2 (D 256) or 1 (D 128)
    static_assert(D == 256, "register V is qualified for head_dim 256");
    __shared__ float s_sc[G][kTile + 1];      // scores of the tile, head-major, padded
    __shared__ __align__(16) float s_p[kTile][G];  // probabilities, key-major (float4 reads)
    __shared__ float s_corr[G];
    const int s = blockIdx.x, kvh = blockIdx.y, t = blockIdx.z;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
#ifdef INFERENCE_CUDA_ARMS_QUALIFICATION
    if (s == 0 && kvh == 0 && t == 0 && tid == 0) { g_kernel_ran = 1; }
#endif
    const RowView rw = row_of<kMany>(a, t);
    const int kv_len = rw.kv_len;
    if (!kv_ok<kMany>(a, kv_len, rw.cells)) {
        return;
    }
    const int n_keys = kMany ? kv_len : kv_len + t;
    int first, count;
    visible(a, n_keys, first, count);
    int chunk, n_active;
    split_plan(count, a.max_splits, a.min_keys, chunk, n_active);
    if (s >= n_active) {
        return;
    }
    const int k_begin = s * chunk, k_end = min(count, k_begin + chunk);
    const int groups = D / kQuant;
    const size_t code_stride = (size_t)rw.cells * D;    // cells of one kv head of codes
    const size_t scale_stride = (size_t)rw.cells * groups;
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
    float m_run = -INFINITY, l_run = 0.f;  // head `warp`'s running max and sum, same in every lane

    for (int base = k_begin; base < k_end; base += kTile) {
        const int nvalid = min(kTile, k_end - base);
        // Phase 1: scores. Warp w scores keys w, w + 8, ... of the tile; each lane dequantizes
        // its 4 dims of each key in registers against the key's stored fp16 scale.
#pragma unroll
        for (int i = 0; i < kTile / 8; ++i) {
            const int j = warp + 8 * i;
            if (j < nvalid) {
                const signed char *kc =
                    rw.k_codes + (size_t)kvh * code_stride +
                    (size_t)cache_cell(a, first, base + j) * D;
                const unsigned short *ks = rw.k_scales + (size_t)kvh * scale_stride +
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
                float dots[8];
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
                const float sum = reduce8(dots, lane, head);
                if ((lane & 3) == 0) {
                    s_sc[head][j] = sum;
                }
            }
        }
        __syncthreads();
        // Phase 2: softmax statistics of head `warp` over the whole 64-key tile, in two 32-lane
        // passes with a fixed order: the exact max first, then the probabilities under it.
        {
            float m_new = m_run;
            for (int half = 0; half < kTile / 32; ++half) {
                const int j = half * 32 + lane;
                const float sc = j < nvalid ? s_sc[warp][j] : -INFINITY;
                m_new = fmaxf(m_new, warp_max_a(sc));
            }
            const float corr = expf(m_run - m_new);
            float psum = 0.f;
            for (int half = 0; half < kTile / 32; ++half) {
                const int j = half * 32 + lane;
                const float sc = j < nvalid ? s_sc[warp][j] : -INFINITY;
                const float p = j < nvalid ? expf(sc - m_new) : 0.f;
                psum += p;  // reduced below, in lane order within each half
                s_p[j][warp] = p;
            }
            l_run = l_run * corr + warp_sum_a(psum);
            m_run = m_new;
            if (lane == 0) {
                s_corr[warp] = corr;
            }
        }
        __syncthreads();
        // Phase 3: acc[g] (dimension tid of head g) += p[g][j] * V[j][tid], dequantized here.
#pragma unroll
        for (int g = 0; g < G; ++g) {
            acc[g] *= s_corr[g];
        }
        const signed char *vcol = rw.v_codes + (size_t)kvh * code_stride + tid;
        const unsigned short *vrow =
            rw.v_scales + (size_t)kvh * scale_stride + (tid / kQuant);
        // Eight constant-index values fit registers without changing the ascending-key FMA chain.
#pragma unroll 1
        for (int first_j = 0; first_j < kTile; first_j += 8) {
            float values[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int j = first_j + i;
                values[i] = 0.f;
                if (own && j < nvalid) {
                    const int row = cache_cell(a, first, base + j);
                    values[i] = h2f(vrow[(size_t)row * groups]) *
                                (float)vcol[(size_t)row * D];
                }
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int j = first_j + i;
                const float v = values[i];
                const float4 pa = *reinterpret_cast<const float4 *>(&s_p[j][0]);
                const float4 pb = *reinterpret_cast<const float4 *>(&s_p[j][4]);
                acc[0] = fmaf(pa.x, v, acc[0]); acc[1] = fmaf(pa.y, v, acc[1]);
                acc[2] = fmaf(pa.z, v, acc[2]); acc[3] = fmaf(pa.w, v, acc[3]);
                acc[4] = fmaf(pb.x, v, acc[4]); acc[5] = fmaf(pb.y, v, acc[5]);
                acc[6] = fmaf(pb.z, v, acc[6]); acc[7] = fmaf(pb.w, v, acc[7]);
            }
        }
    }
    // Partial of (token t, kv head, split s): all stats first, then all accumulators, as attn_decode.
    const size_t cell = ((size_t)t * a.n_kv_head + kvh) * a.max_splits + s;
    const size_t n_cells = (size_t)a.m * a.n_kv_head * a.max_splits;
    float *ml = a.part + cell * G * 2;
    float *ac = a.part + n_cells * G * 2 + cell * G * D;
    if (lane == 0) {
        ml[warp * 2] = m_run;
        ml[warp * 2 + 1] = l_run;
    }
    if (own) {
#pragma unroll
        for (int g = 0; g < G; ++g) {
            ac[(size_t)g * D + tid] = acc[g];
        }
    }
}

// Batched register-V variant: keeps pre-scaled qv in registers (zero shared-memory LDS
// traffic for Q), batches all 8 keys/warp in Phase 1 with packed fp16 scale pairs (0 local
// spills at 128 regs, 2 blocks/SM), and batches 16 raw V code/scale loads in Phase 3 with a
// hoisted linear-cache fast path. Every multiply/fmaf and ascending-key reduction order is
// identical to attn_q8_register_v_part_k (bitwise-equal on every output and partial byte).
// Enabled by default; INFERENCE_CUDA_KV8_ATTN_V_PREFETCH=0 restores the legacy kernel.
template <int D, bool kMany = false>
__global__ void __launch_bounds__(256, 2) attn_q8_register_v_prefetch_k(Args a) {
    constexpr int G = kGroup, NCH = D / 128;  // chunks of 4 dims per lane: 2 (D 256) or 1 (D 128)
    static_assert(D == 256, "register V is qualified for head_dim 256");
    __shared__ float s_sc[G][kTile + 2];      // padded scores (distinct smem size from legacy arm)
    __shared__ __align__(16) float s_p[kTile][G];  // probabilities, key-major (float4 reads)
    __shared__ float s_corr[G];
    const int s = blockIdx.x, kvh = blockIdx.y, t = blockIdx.z;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
#ifdef INFERENCE_CUDA_ARMS_QUALIFICATION
    if (s == 0 && kvh == 0 && t == 0 && tid == 0) { g_kernel_ran = 2; }
#endif
    const RowView rw = row_of<kMany>(a, t);
    const int kv_len = rw.kv_len;
    if (!kv_ok<kMany>(a, kv_len, rw.cells)) {
        return;
    }
    const int n_keys = kMany ? kv_len : kv_len + t;
    int first, count;
    visible(a, n_keys, first, count);
    int chunk, n_active;
    split_plan(count, a.max_splits, a.min_keys, chunk, n_active);
    if (s >= n_active) {
        return;
    }
    const int k_begin = s * chunk, k_end = min(count, k_begin + chunk);
    const int groups = D / kQuant;
    const size_t code_stride = (size_t)rw.cells * D;    // cells of one kv head of codes
    const size_t scale_stride = (size_t)rw.cells * groups;
    const bool own = tid < D;  // one dimension per thread; with D 128 only threads 0..127 own one
    const bool linear = a.ring == 0;

    // Keep pre-scaled qv in registers (zero shared-memory LDS traffic in Phase 1).
    float4 qv[G][2];
#pragma unroll
    for (int g = 0; g < G; ++g) {
        const float *qh = a.q + ((size_t)t * a.n_head + (size_t)kvh * G + g) * D;
#pragma unroll
        for (int c = 0; c < NCH; ++c) {
            qv[g][c] = *reinterpret_cast<const float4 *>(qh + 128 * c + 4 * lane);
            qv[g][c].x *= a.scale;
            qv[g][c].y *= a.scale;
            qv[g][c].z *= a.scale;
            qv[g][c].w *= a.scale;
        }
    }
    float acc[G];
#pragma unroll
    for (int g = 0; g < G; ++g) {
        acc[g] = 0.f;
    }
    float m_run = -INFINITY, l_run = 0.f;  // head `warp`'s running max and sum, same in every lane

    const signed char *k_head_codes = rw.k_codes + (size_t)kvh * code_stride + 4 * lane;
    const unsigned short *k_head_scales = rw.k_scales + (size_t)kvh * scale_stride + (lane >> 3);
    const signed char *vcol = rw.v_codes + (size_t)kvh * code_stride + tid;
    const unsigned short *vrow = rw.v_scales + (size_t)kvh * scale_stride + (tid / kQuant);

    for (int base = k_begin; base < k_end; base += kTile) {
        const int nvalid = min(kTile, k_end - base);
        // Phase 1: issue all 8 keys/warp in one burst with packed scale pairs (2 x fp16 in u32)
        // to saturate per-SM memory-level parallelism with zero local spills and bitwise-exact dots.
        int kc0_b[8], kc1_b[8];
        unsigned ks_p[8];
        if (linear && nvalid == kTile) {
            const size_t r0 = (size_t)(first + base + warp);
            const signed char *kp = k_head_codes + r0 * D;
            const unsigned short *sp = k_head_scales + r0 * groups;
#pragma unroll
            for (int b = 0; b < 8; ++b) {
                const signed char *kc = kp + (size_t)(8 * b) * D;
                const unsigned short *ks = sp + (size_t)(8 * b) * groups;
                kc0_b[b] = __ldg(reinterpret_cast<const int *>(kc));
                kc1_b[b] = __ldg(reinterpret_cast<const int *>(kc + 128));
                ks_p[b] = (unsigned)__ldg(ks) | ((unsigned)__ldg(ks + 4) << 16);
            }
        } else {
#pragma unroll
            for (int b = 0; b < 8; ++b) {
                const int j = warp + 8 * b;
                if (j < nvalid) {
                    const int row = linear ? (first + base + j) : cache_cell(a, first, base + j);
                    const signed char *kc = k_head_codes + (size_t)row * D;
                    const unsigned short *ks = k_head_scales + (size_t)row * groups;
                    kc0_b[b] = __ldg(reinterpret_cast<const int *>(kc));
                    kc1_b[b] = __ldg(reinterpret_cast<const int *>(kc + 128));
                    ks_p[b] = (unsigned)__ldg(ks) | ((unsigned)__ldg(ks + 4) << 16);
                } else {
                    kc0_b[b] = 0;
                    kc1_b[b] = 0;
                    ks_p[b] = 0;
                }
            }
        }
#pragma unroll
        for (int b = 0; b < 8; ++b) {
            const int j = warp + 8 * b;
            if (j < nvalid) {
                const float sv0 = h2f((unsigned short)(ks_p[b] & 0xffffu));
                const float sv1 = h2f((unsigned short)(ks_p[b] >> 16));
                const int w0 = kc0_b[b];
                const int w1 = kc1_b[b];
                float kf[8];
                kf[0] = sv0 * (float)(signed char)(w0 & 0xff);
                kf[1] = sv0 * (float)(signed char)((w0 >> 8) & 0xff);
                kf[2] = sv0 * (float)(signed char)((w0 >> 16) & 0xff);
                kf[3] = sv0 * (float)(signed char)((w0 >> 24) & 0xff);
                kf[4] = sv1 * (float)(signed char)(w1 & 0xff);
                kf[5] = sv1 * (float)(signed char)((w1 >> 8) & 0xff);
                kf[6] = sv1 * (float)(signed char)((w1 >> 16) & 0xff);
                kf[7] = sv1 * (float)(signed char)((w1 >> 24) & 0xff);
                float dots[8];
#pragma unroll
                for (int g = 0; g < G; ++g) {
                    float p = qv[g][0].x * kf[0];
                    p = fmaf(qv[g][0].y, kf[1], p);
                    p = fmaf(qv[g][0].z, kf[2], p);
                    p = fmaf(qv[g][0].w, kf[3], p);
                    p = fmaf(qv[g][1].x, kf[4], p);
                    p = fmaf(qv[g][1].y, kf[5], p);
                    p = fmaf(qv[g][1].z, kf[6], p);
                    p = fmaf(qv[g][1].w, kf[7], p);
                    dots[g] = p;
                }
                int head;
                const float sum = reduce8(dots, lane, head);
                if ((lane & 3) == 0) {
                    s_sc[head][j] = sum;
                }
            }
        }

        __syncthreads();
        // Phase 2: softmax statistics of head `warp` over the whole 64-key tile, in two 32-lane
        // passes with a fixed order: the exact max first, then the probabilities under it.
        {
            float m_new = m_run;
            for (int half = 0; half < kTile / 32; ++half) {
                const int j = half * 32 + lane;
                const float sc = j < nvalid ? s_sc[warp][j] : -INFINITY;
                m_new = fmaxf(m_new, warp_max_a(sc));
            }
            const float corr = expf(m_run - m_new);
            float psum = 0.f;
            for (int half = 0; half < kTile / 32; ++half) {
                const int j = half * 32 + lane;
                const float sc = j < nvalid ? s_sc[warp][j] : -INFINITY;
                const float p = j < nvalid ? expf(sc - m_new) : 0.f;
                psum += p;  // reduced below, in lane order within each half
                s_p[j][warp] = p;
            }
            l_run = l_run * corr + warp_sum_a(psum);
            m_run = m_new;
            if (lane == 0) {
                s_corr[warp] = corr;
            }
        }
        __syncthreads();
        // Phase 3: acc[g] (dimension tid of head g) += p[g][j] * V[j][tid], dequantized here.
#pragma unroll
        for (int g = 0; g < G; ++g) {
            acc[g] *= s_corr[g];
        }
        // Issue 16 raw V code/scale loads per batch before dequantizing and accumulating,
        // keeping the ascending-key FMA chain exact with zero local-memory spills.
#pragma unroll 1
        for (int first_j = 0; first_j < kTile; first_j += 16) {
            signed char vc[16];
            unsigned short vs[16];
            if (own && linear && first_j + 16 <= nvalid) {
                const size_t r0 = (size_t)(first + base + first_j);
                const signed char *vp = vcol + r0 * D;
                const unsigned short *sp = vrow + r0 * groups;
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    vc[i] = __ldg(vp + (size_t)i * D);
                    vs[i] = __ldg(sp + (size_t)i * groups);
                }
            } else {
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    const int j = first_j + i;
                    if (own && j < nvalid) {
                        const int row = linear ? (first + base + j) : cache_cell(a, first, base + j);
                        vc[i] = __ldg(vcol + (size_t)row * D);
                        vs[i] = __ldg(vrow + (size_t)row * groups);
                    } else {
                        vc[i] = 0;
                        vs[i] = 0;
                    }
                }
            }
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                const int j = first_j + i;
                const float v = h2f(vs[i]) * (float)vc[i];
                const float4 pa = *reinterpret_cast<const float4 *>(&s_p[j][0]);
                const float4 pb = *reinterpret_cast<const float4 *>(&s_p[j][4]);
                acc[0] = fmaf(pa.x, v, acc[0]); acc[1] = fmaf(pa.y, v, acc[1]);
                acc[2] = fmaf(pa.z, v, acc[2]); acc[3] = fmaf(pa.w, v, acc[3]);
                acc[4] = fmaf(pb.x, v, acc[4]); acc[5] = fmaf(pb.y, v, acc[5]);
                acc[6] = fmaf(pb.z, v, acc[6]); acc[7] = fmaf(pb.w, v, acc[7]);
            }
        }
    }
    // Partial of (token t, kv head, split s): all stats first, then all accumulators, as attn_decode.
    const size_t cell = ((size_t)t * a.n_kv_head + kvh) * a.max_splits + s;
    const size_t n_cells = (size_t)a.m * a.n_kv_head * a.max_splits;
    float *ml = a.part + cell * G * 2;
    float *ac = a.part + n_cells * G * 2 + cell * G * D;
    if (lane == 0) {
        ml[warp * 2] = m_run;
        ml[warp * 2 + 1] = l_run;
    }
    if (own) {
#pragma unroll
        for (int g = 0; g < G; ++g) {
            ac[(size_t)g * D + tid] = acc[g];
        }
    }
}

__device__ __forceinline__ void unpack4_f32_exact(unsigned u_raw, float (&out)[4]) {
    const unsigned magic = 0x4B000000u;
    const float neg_bias = -8388736.0f;
    const unsigned u = u_raw ^ 0x80808080u;
    out[0] = __uint_as_float(__byte_perm(u, magic, 0x7650)) + neg_bias;
    out[1] = __uint_as_float(__byte_perm(u, magic, 0x7651)) + neg_bias;
    out[2] = __uint_as_float(__byte_perm(u, magic, 0x7652)) + neg_bias;
    out[3] = __uint_as_float(__byte_perm(u, magic, 0x7653)) + neg_bias;
}

__device__ __forceinline__ uint2 ld_cs_u2(const void *ptr) {
    uint2 r;
    asm volatile("ld.global.cs.v2.u32 {%0, %1}, [%2];" : "=r"(r.x), "=r"(r.y) : "l"(ptr));
    return r;
}

__device__ __forceinline__ uint2 ld_cs_u2_4b(const signed char *ptr) {
    uint2 r;
    const unsigned int *p = reinterpret_cast<const unsigned int *>(ptr);
    asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(r.x) : "l"(p));
    asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(r.y) : "l"(p + 1));
    return r;
}

__device__ __forceinline__ unsigned short ld_cs_u16(const unsigned short *ptr) {
    unsigned short r;
    asm volatile("ld.global.cs.u16 %0, [%1];" : "=h"(r) : "l"(ptr));
    return r;
}

// Disjoint-register key-parallel peak D=256 kernel (100% FP32, 0 spills, 2 blocks/SM on sm_86).
// Keeps qv[8][2] (64 regs) and acc_t[8][8] (64 regs) in disjoint lexical scopes across a 1024-key
// tile so BOTH K and V read 8 contiguous int8 codes/lane via ld.global.cs.v2.u32 (LDG.64, zero
// LDG.E.S8 byte loads) with exact 0-ULP 0x4B000000 byte-perm FP32 unpack and bank-conflict-free
// in-place softmax. Enabled by default when register-V and prefetch are on; set
// INFERENCE_CUDA_KV8_ATTN_PEAK=0 before startup to fall back to the bitwise-equal prefetch kernel.
template <int D, bool kMany = false, bool kHadamard = false>
__global__ void __launch_bounds__(256, 2) attn_q8_peak_d256_part_k(Args a) {
    constexpr int G = kGroup;
    constexpr int kGroups = D / kQuant;
    constexpr int kPeakTile = 1024;
    constexpr int kBatch = kMany ? 4 : 8;      // 32 (many-rows) or 64 (single-seq) keys/block
    constexpr int kBlkShift = kMany ? 5 : 6;   // log2(8 * kBatch)
    constexpr int kBlkMask = kMany ? ~31 : ~63;
    constexpr int kFoldH = 4;
    static_assert(D == 256, "peak key-parallel kernel is specialized for head_dim 256");

    // 8192 (s_acc) + 32 (s_corr) + 32 (s_m_run) + 32 (s_l_run) + 64 (s_meta)
    // + 256 (s_wm_max) + 256 (s_wm_sum) + 32768 (s_p / s_vred) = 41632 B (< 48 KiB -> 2 blocks/SM).
    __shared__ __align__(16) unsigned char smem[8192 + 160 + 256 + 256 + kPeakTile * G * 4];
    float (*s_acc)[D] = reinterpret_cast<float (*)[D]>(smem);
    float *s_corr = reinterpret_cast<float *>(smem + 8192);
    float *s_m_run = reinterpret_cast<float *>(smem + 8192 + 32);
    float *s_l_run = reinterpret_cast<float *>(smem + 8192 + 64);
    int *s_meta = reinterpret_cast<int *>(smem + 8192 + 96);  // [0]=k_begin, [1]=k_end, [2]=first, [3]=cells
    float (*s_wm_max)[G] = reinterpret_cast<float (*)[G]>(smem + 8192 + 160);
    float (*s_wm_sum)[G] = reinterpret_cast<float (*)[G]>(smem + 8192 + 160 + 256);
    float (*s_p)[G] = reinterpret_cast<float (*)[G]>(smem + 8192 + 160 + 256 + 256);
    float (*s_vred)[8][D] = reinterpret_cast<float (*)[8][D]>(smem + 8192 + 160 + 256 + 256);

    const int s = blockIdx.x, kvh = blockIdx.y, t = blockIdx.z;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
#ifdef INFERENCE_CUDA_ARMS_QUALIFICATION
    if (s == 0 && kvh == 0 && t == 0 && tid == 0) { g_kernel_ran = 3; }
#endif
    {
        const int kv_len = kMany
            ? *(const int *)((const char *)a.rows[t].step + INFERENCE_CUDA_STEP_KV_LEN_OFFSET)
            : *a.kv_len;
        const int rw_cells = kMany ? (int)a.rows[t].cells : a.cells;
        if (!kv_ok<kMany>(a, kv_len, rw_cells)) {
            return;
        }
        const int n_keys = kMany ? kv_len : kv_len + t;
        int first, count;
        visible(a, n_keys, first, count);
        int chunk, n_active;
        split_plan(count, a.max_splits, a.min_keys, chunk, n_active);
        if (s >= n_active) {
            return;
        }
        if (tid == 0) {
            const int kb = s * chunk;
            s_meta[0] = kb;
            s_meta[1] = min(count, kb + chunk);
            s_meta[2] = first;
            s_meta[3] = rw_cells;
        }
    }
    if (lane == 0) {
        s_m_run[warp] = -INFINITY;
        s_l_run[warp] = 0.f;
    }
    __syncthreads();

    for (int base = s_meta[0]; base < s_meta[1]; base += kPeakTile) {
        // Phase 1: K dots (qv[8][2] and K pointers live strictly inside this scope).
        {
            const int nvalid = min(kPeakTile, s_meta[1] - base);
            const int first = s_meta[2];
            const int rw_cells = s_meta[3];
            const bool linear = (a.ring == 0);
            const signed char *k_codes =
                kMany ? (const signed char *)a.rows[t].k_codes : a.k_codes;
            const unsigned short *k_scales =
                kMany ? (const unsigned short *)a.rows[t].k_scales : a.k_scales;
            const bool aligned8 = !kMany || (((uintptr_t)k_codes & 7u) == 0u);
            const bool fast_linear = linear && aligned8;
            const size_t code_stride = (size_t)rw_cells * D;
            const size_t scale_stride = (size_t)rw_cells * kGroups;
            const float *q_kvh =
                a.q + ((size_t)t * a.n_head + (size_t)kvh * G) * D + 8 * lane;
            const signed char *kp = k_codes + (size_t)kvh * code_stride + 8 * lane;
            const unsigned short *ksp = k_scales + (size_t)kvh * scale_stride + (lane >> 2);
            float4 qv[G][2];
            if constexpr (kHadamard) {
                // Reuse s_p (32,768 B) as scratch to rotate all G=8 heads (9,216 B <= 32,768 B):
                // zero extra shared memory, preserving 41,632 B < 48 KiB (2 blocks/SM).
                float *s_q_all = reinterpret_cast<float *>(s_p);
                float *s_fwht = s_q_all + G * D;
                const float sgn = inference::hadamard_rademacher_sign(a.sign_seed, tid);
                const float *q_base = a.q + ((size_t)t * a.n_head + (size_t)kvh * G) * D;
#pragma unroll
                for (int g = 0; g < G; ++g) {
                    const float q_in = q_base[(size_t)g * D + tid] * sgn;
                    const float q_rot = inference::fwht_block<D>(q_in, s_fwht);
                    s_q_all[(size_t)g * D + tid] = q_rot * a.scale;
                }
                __syncthreads();
#pragma unroll
                for (int g = 0; g < G; ++g) {
                    const float *qh = s_q_all + (size_t)g * D + 8 * lane;
                    qv[g][0] = *reinterpret_cast<const float4 *>(qh);
                    qv[g][1] = *reinterpret_cast<const float4 *>(qh + 4);
                }
                __syncthreads();
            } else {
#pragma unroll
                for (int g = 0; g < G; ++g) {
                    const float *qh = q_kvh + (size_t)g * D;
                    float4 qa = __ldg(reinterpret_cast<const float4 *>(qh));
                    float4 qb = __ldg(reinterpret_cast<const float4 *>(qh + 4));
                    qa.x *= a.scale; qa.y *= a.scale; qa.z *= a.scale; qa.w *= a.scale;
                    qb.x *= a.scale; qb.y *= a.scale; qb.z *= a.scale; qb.w *= a.scale;
                    qv[g][0] = qa;
                    qv[g][1] = qb;
                }
            }
            const int n_blk = nvalid >> kBlkShift;
#pragma unroll 1
            for (int blk = 0; blk < n_blk; ++blk) {
                uint2 kc[kBatch];
                unsigned ks_p[kBatch / 2];
                if (fast_linear) {
                    const size_t r0 = (size_t)(first + base + (blk << kBlkShift) + warp);
                    const signed char *kb = kp + r0 * D;
                    const unsigned short *ksb = ksp + r0 * kGroups;
#pragma unroll
                    for (int b = 0; b < kBatch; ++b) {
                        kc[b] = ld_cs_u2(kb + (size_t)(8 * b) * D);
                    }
#pragma unroll
                    for (int b = 0; b < kBatch / 2; ++b) {
                        ks_p[b] = (unsigned)ld_cs_u16(ksb + (size_t)(16 * b) * kGroups) |
                                  ((unsigned)ld_cs_u16(ksb + (size_t)(16 * b + 8) * kGroups) << 16);
                    }
                } else {
#pragma unroll
                    for (int b = 0; b < kBatch; ++b) {
                        const int j = (blk << kBlkShift) + warp + 8 * b;
                        const size_t row = (size_t)(linear ? (first + base + j)
                                                           : cache_cell(a, first, base + j));
                        const signed char *kb = kp + row * D;
                        kc[b] = aligned8 ? ld_cs_u2(kb) : ld_cs_u2_4b(kb);
                    }
#pragma unroll
                    for (int b = 0; b < kBatch / 2; ++b) {
                        const int j0 = (blk << kBlkShift) + warp + 16 * b;
                        const int j1 = j0 + 8;
                        const size_t r0 = (size_t)(linear ? (first + base + j0)
                                                          : cache_cell(a, first, base + j0));
                        const size_t r1 = (size_t)(linear ? (first + base + j1)
                                                          : cache_cell(a, first, base + j1));
                        ks_p[b] = (unsigned)ld_cs_u16(ksp + r0 * kGroups) |
                                  ((unsigned)ld_cs_u16(ksp + r1 * kGroups) << 16);
                    }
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
                        unpack4_f32_exact(kc[b].x, kf0);
#pragma unroll
                        for (int g = 0; g < G; ++g) {
                            float p = qv[g][0].x * kf0[0];
                            p = fmaf(qv[g][0].y, kf0[1], p);
                            p = fmaf(qv[g][0].z, kf0[2], p);
                            p = fmaf(qv[g][0].w, kf0[3], p);
                            dots[g] = p;
                        }
                    }
                    {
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
                const size_t row = (size_t)(linear ? (first + base + j)
                                                   : cache_cell(a, first, base + j));
                const signed char *kb = kp + row * D;
                const uint2 cur_kc = aligned8 ? ld_cs_u2(kb) : ld_cs_u2_4b(kb);
                const unsigned short cur_ks = ld_cs_u16(ksp + row * kGroups);
                const float ksf = h2f(cur_ks);
                float dots[G];
                {
                    float kf0[4];
                    unpack4_f32_exact(cur_kc.x, kf0);
#pragma unroll
                    for (int g = 0; g < G; ++g) {
                        float p = qv[g][0].x * kf0[0];
                        p = fmaf(qv[g][0].y, kf0[1], p);
                        p = fmaf(qv[g][0].z, kf0[2], p);
                        p = fmaf(qv[g][0].w, kf0[3], p);
                        dots[g] = p;
                    }
                }
                {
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

        // Phase 2: Bank-conflict-free in-place softmax (32 contiguous floats = 4 keys x 8 heads/warp).
        // Separate s_wm_max and s_wm_sum buffers eliminate any WAR hazard between warps.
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
            // s_p is visible to all warps after the barrier above; s_corr is read only after
            // the first barrier inside the V-fold below.
        }

        // Phase 3: Key-parallel V accumulate (acc_t[8][8] and V pointers reuse qv's registers).
        {
            float acc_t[G][8];
#pragma unroll
            for (int g = 0; g < G; ++g) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    acc_t[g][i] = 0.f;
                }
            }
            {
                const int nvalid = min(kPeakTile, s_meta[1] - base);
                const int first = s_meta[2];
                const int rw_cells = s_meta[3];
                const bool linear = (a.ring == 0);
                const signed char *v_codes =
                    kMany ? (const signed char *)a.rows[t].v_codes : a.v_codes;
                const unsigned short *v_scales =
                    kMany ? (const unsigned short *)a.rows[t].v_scales : a.v_scales;
                const bool aligned8 = !kMany || (((uintptr_t)v_codes & 7u) == 0u);
                const bool fast_linear = linear && aligned8;
                const size_t code_stride = (size_t)rw_cells * D;
                const size_t scale_stride = (size_t)rw_cells * kGroups;
                const signed char *vp = v_codes + (size_t)kvh * code_stride + 8 * lane;
                const unsigned short *vsp =
                    v_scales + (size_t)kvh * scale_stride + (lane >> 2);
                const int n_blk = nvalid >> kBlkShift;
#pragma unroll 1
                for (int blk = 0; blk < n_blk; ++blk) {
                    uint2 vc[kBatch];
                    unsigned vs_p[kBatch / 2];
                    if (fast_linear) {
                        const size_t r0 = (size_t)(first + base + (blk << kBlkShift) + warp);
                        const signed char *vb = vp + r0 * D;
                        const unsigned short *vsb = vsp + r0 * kGroups;
#pragma unroll
                        for (int b = 0; b < kBatch; ++b) {
                            vc[b] = ld_cs_u2(vb + (size_t)(8 * b) * D);
                        }
#pragma unroll
                        for (int b = 0; b < kBatch / 2; ++b) {
                            vs_p[b] =
                                (unsigned)ld_cs_u16(vsb + (size_t)(16 * b) * kGroups) |
                                ((unsigned)ld_cs_u16(vsb + (size_t)(16 * b + 8) * kGroups) << 16);
                        }
                    } else {
#pragma unroll
                        for (int b = 0; b < kBatch; ++b) {
                            const int j = (blk << kBlkShift) + warp + 8 * b;
                            const size_t row = (size_t)(linear ? (first + base + j)
                                                               : cache_cell(a, first, base + j));
                            const signed char *vb = vp + row * D;
                            vc[b] = aligned8 ? ld_cs_u2(vb) : ld_cs_u2_4b(vb);
                        }
#pragma unroll
                        for (int b = 0; b < kBatch / 2; ++b) {
                            const int j0 = (blk << kBlkShift) + warp + 16 * b;
                            const int j1 = j0 + 8;
                            const size_t r0 = (size_t)(linear ? (first + base + j0)
                                                              : cache_cell(a, first, base + j0));
                            const size_t r1 = (size_t)(linear ? (first + base + j1)
                                                              : cache_cell(a, first, base + j1));
                            vs_p[b] = (unsigned)ld_cs_u16(vsp + r0 * kGroups) |
                                      ((unsigned)ld_cs_u16(vsp + r1 * kGroups) << 16);
                        }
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
                            unpack4_f32_exact(vc[b].x, vf0);
                            {
                                float4 pa = *reinterpret_cast<const float4 *>(&s_p[j][0]);
                                pa.x *= vsf; pa.y *= vsf; pa.z *= vsf; pa.w *= vsf;
#pragma unroll
                                for (int i = 0; i < 4; ++i) acc_t[0][i] = fmaf(pa.x, vf0[i], acc_t[0][i]);
#pragma unroll
                                for (int i = 0; i < 4; ++i) acc_t[1][i] = fmaf(pa.y, vf0[i], acc_t[1][i]);
#pragma unroll
                                for (int i = 0; i < 4; ++i) acc_t[2][i] = fmaf(pa.z, vf0[i], acc_t[2][i]);
#pragma unroll
                                for (int i = 0; i < 4; ++i) acc_t[3][i] = fmaf(pa.w, vf0[i], acc_t[3][i]);
                            }
                            {
                                float4 pb = *reinterpret_cast<const float4 *>(&s_p[j][4]);
                                pb.x *= vsf; pb.y *= vsf; pb.z *= vsf; pb.w *= vsf;
#pragma unroll
                                for (int i = 0; i < 4; ++i) acc_t[4][i] = fmaf(pb.x, vf0[i], acc_t[4][i]);
#pragma unroll
                                for (int i = 0; i < 4; ++i) acc_t[5][i] = fmaf(pb.y, vf0[i], acc_t[5][i]);
#pragma unroll
                                for (int i = 0; i < 4; ++i) acc_t[6][i] = fmaf(pb.z, vf0[i], acc_t[6][i]);
#pragma unroll
                                for (int i = 0; i < 4; ++i) acc_t[7][i] = fmaf(pb.w, vf0[i], acc_t[7][i]);
                            }
                        }
                        {
                            float vf1[4];
                            unpack4_f32_exact(vc[b].y, vf1);
                            {
                                float4 pa = *reinterpret_cast<const float4 *>(&s_p[j][0]);
                                pa.x *= vsf; pa.y *= vsf; pa.z *= vsf; pa.w *= vsf;
#pragma unroll
                                for (int i = 0; i < 4; ++i) acc_t[0][4 + i] = fmaf(pa.x, vf1[i], acc_t[0][4 + i]);
#pragma unroll
                                for (int i = 0; i < 4; ++i) acc_t[1][4 + i] = fmaf(pa.y, vf1[i], acc_t[1][4 + i]);
#pragma unroll
                                for (int i = 0; i < 4; ++i) acc_t[2][4 + i] = fmaf(pa.z, vf1[i], acc_t[2][4 + i]);
#pragma unroll
                                for (int i = 0; i < 4; ++i) acc_t[3][4 + i] = fmaf(pa.w, vf1[i], acc_t[3][4 + i]);
                            }
                            {
                                float4 pb = *reinterpret_cast<const float4 *>(&s_p[j][4]);
                                pb.x *= vsf; pb.y *= vsf; pb.z *= vsf; pb.w *= vsf;
#pragma unroll
                                for (int i = 0; i < 4; ++i) acc_t[4][4 + i] = fmaf(pb.x, vf1[i], acc_t[4][4 + i]);
#pragma unroll
                                for (int i = 0; i < 4; ++i) acc_t[5][4 + i] = fmaf(pb.y, vf1[i], acc_t[5][4 + i]);
#pragma unroll
                                for (int i = 0; i < 4; ++i) acc_t[6][4 + i] = fmaf(pb.z, vf1[i], acc_t[6][4 + i]);
#pragma unroll
                                for (int i = 0; i < 4; ++i) acc_t[7][4 + i] = fmaf(pb.w, vf1[i], acc_t[7][4 + i]);
                            }
                        }
                    }
                }
#pragma unroll 1
                for (int j = (nvalid & kBlkMask) + warp; j < nvalid; j += 8) {
                    const size_t row = (size_t)(linear ? (first + base + j)
                                                       : cache_cell(a, first, base + j));
                    const signed char *vb = vp + row * D;
                    const uint2 cur_vc = aligned8 ? ld_cs_u2(vb) : ld_cs_u2_4b(vb);
                    const unsigned short cur_vs = ld_cs_u16(vsp + row * kGroups);
                    const float vsf = h2f(cur_vs);
                    float vf[8];
                    unpack4_f32_exact(cur_vc.x, reinterpret_cast<float (&)[4]>(vf[0]));
                    unpack4_f32_exact(cur_vc.y, reinterpret_cast<float (&)[4]>(vf[4]));
                    {
                        float4 pa = *reinterpret_cast<const float4 *>(&s_p[j][0]);
                        pa.x *= vsf; pa.y *= vsf; pa.z *= vsf; pa.w *= vsf;
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            acc_t[0][i] = fmaf(pa.x, vf[i], acc_t[0][i]);
                            acc_t[1][i] = fmaf(pa.y, vf[i], acc_t[1][i]);
                            acc_t[2][i] = fmaf(pa.z, vf[i], acc_t[2][i]);
                            acc_t[3][i] = fmaf(pa.w, vf[i], acc_t[3][i]);
                        }
                    }
                    {
                        float4 pb = *reinterpret_cast<const float4 *>(&s_p[j][4]);
                        pb.x *= vsf; pb.y *= vsf; pb.z *= vsf; pb.w *= vsf;
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            acc_t[4][i] = fmaf(pb.x, vf[i], acc_t[4][i]);
                            acc_t[5][i] = fmaf(pb.y, vf[i], acc_t[5][i]);
                            acc_t[6][i] = fmaf(pb.z, vf[i], acc_t[6][i]);
                            acc_t[7][i] = fmaf(pb.w, vf[i], acc_t[7][i]);
                        }
                    }
                }
            }

            // Reduce per-warp tile accumulators into s_acc (or directly to a.part on the last tile).
            const bool is_first = (base == s_meta[0]);
            const bool is_last = (base + kPeakTile >= s_meta[1]);
#pragma unroll
            for (int g0 = 0; g0 < G; g0 += kFoldH) {
                __syncthreads();
#pragma unroll
                for (int h = 0; h < kFoldH; ++h) {
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        s_vred[h][warp][8 * lane + i] = acc_t[g0 + h][i];
                    }
                }
                __syncthreads();
#pragma unroll
                for (int h = 0; h < kFoldH; ++h) {
                    const float sum =
                        s_vred[h][0][tid] + s_vred[h][1][tid] + s_vred[h][2][tid] +
                        s_vred[h][3][tid] + s_vred[h][4][tid] + s_vred[h][5][tid] +
                        s_vred[h][6][tid] + s_vred[h][7][tid];
                    const float val =
                        is_first ? sum : fmaf(s_acc[g0 + h][tid], s_corr[g0 + h], sum);
                    if (is_last) {
                        const size_t cell = ((size_t)t * a.n_kv_head + kvh) * a.max_splits + s;
                        const size_t n_cells = (size_t)a.m * a.n_kv_head * a.max_splits;
                        float *ac = a.part + n_cells * G * 2 + cell * G * D;
                        ac[(size_t)(g0 + h) * D + tid] = val;
                    } else {
                        s_acc[g0 + h][tid] = val;
                    }
                }
            }
            if (!is_last) {
                __syncthreads();
            }
        }
    }

    if (lane == 0) {
        const size_t cell = ((size_t)t * a.n_kv_head + kvh) * a.max_splits + s;
        float *ml = a.part + cell * G * 2;
        ml[warp * 2] = s_m_run[warp];
        ml[warp * 2 + 1] = s_l_run[warp];
    }
}

template <int D, bool kMany = false, bool kHadamard = false>
__global__ void __launch_bounds__(D) attn_q8_combine_k(Args a) {
    constexpr int G = kGroup;
    __shared__ float s_w[kMaxSplits], s_l[kMaxSplits], s_red[D / 32];
    __shared__ __align__(16) float s_fwht[kHadamard ? D : 1];
    const int h = blockIdx.x, t = blockIdx.y, d = threadIdx.x;
    const int kvh = h / G, g = h % G;
    float *o = a.out + ((size_t)t * a.n_head + h) * D + d;
    const RowView rw = row_of<kMany>(a, t);
    const int kv_len = rw.kv_len;
    if (!kv_ok<kMany>(a, kv_len, rw.cells)) {
        *o = __int_as_float(0x7fc00000);  // NaN: the caller's non-finite check ends the job
        return;
    }
    const int n_keys = kMany ? kv_len : kv_len + t;
    int first, count;
    visible(a, n_keys, first, count);
    int chunk, n_active;
    split_plan(count, a.max_splits, a.min_keys, chunk, n_active);
    const size_t n_cells = (size_t)a.m * a.n_kv_head * a.max_splits;
    const size_t cell0 = ((size_t)t * a.n_kv_head + kvh) * a.max_splits;
    const float *ml = a.part + (cell0 * G + g) * 2;
    const float *ac = a.part + n_cells * G * 2 + (cell0 * G + g) * D + d;
    const size_t ml_step = (size_t)G * 2, ac_step = (size_t)G * D;
    // The merge of the split partials is the shared two-phase combine of
    // attn_split_reduce.cuh; the sink terms below fold into its phases exactly
    // as the original inline code did (same operations, same order: the weight
    // reloads ml instead of the register copy the inline version kept).
    float M = inference::attn_split_max<D>(d, n_active, ml, ml_step, s_l, s_red);
    if (a.sinks != nullptr) {
        M = fmaxf(M, a.sinks[h]);
    }
    if (d < n_active) {
        s_w[d] = expf(ml[d * ml_step] - M);
    }
    __syncthreads();
    // The zero-value sink enters the denominator once, not once per split; no QK scaling.
    const float l_init = a.sinks == nullptr ? 0.f : expf(a.sinks[h] - M);
    float L, A;
    inference::attn_split_sum(n_active, l_init, s_w, s_l, ac, ac_step, L, A);
    float y = A / L;
    if constexpr (kHadamard) {
        y = inference::fwht_block<D>(y, s_fwht) * inference::hadamard_rademacher_sign(a.sign_seed, d);
    }
    const float sig = a.proj == NULL
                          ? 1.f
                          : 1.f / (1.f + expf(-a.proj[(size_t)t * a.ld + (size_t)h * 2 * D + D + d]));
    *o = y * sig;
}

// Dedicated GQA group=4 split-KV Int8G32 kernels (leaves every group=8 kernel untouched).
// Supports head_dim 128 and 256, linear and ring/window caches, single-sequence and many-rows.
template <int D, bool kMany = false, bool kHadamard = false>
__global__ void __launch_bounds__(256, 2) attn_q8_g4_part_k(Args a) {
    constexpr int G = 4, NCH = D / 128;
    static_assert(D == 128 || D == 256, "head_dim 128 or 256");
    __shared__ float s_sc[G][kTile + 1];
    __shared__ __align__(16) float s_p[kTile][G];
    __shared__ float s_corr[G];
    __shared__ __align__(16) float s_fwht[kHadamard ? D : 1];
    const int s = blockIdx.x, kvh = blockIdx.y, t = blockIdx.z;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const RowView rw = row_of<kMany>(a, t);
    const int kv_len = rw.kv_len;
    if (!kv_ok<kMany>(a, kv_len, rw.cells)) {
        return;
    }
    const int n_keys = kMany ? kv_len : kv_len + t;
    int first, count;
    visible(a, n_keys, first, count);
    int chunk, n_active;
    split_plan(count, a.max_splits, a.min_keys, chunk, n_active);
    if (s >= n_active) {
        return;
    }
    const int k_begin = s * chunk, k_end = min(count, k_begin + chunk);
    const int groups = D / kQuant;
    const size_t code_stride = (size_t)rw.cells * D;
    const size_t scale_stride = (size_t)rw.cells * groups;
    const bool own = tid < D;

    float4 qv[G][2];
    if constexpr (kHadamard) {
        const float sgn = own ? inference::hadamard_rademacher_sign(a.sign_seed, tid) : 1.0f;
#pragma unroll
        for (int g = 0; g < G; ++g) {
            const float *qh = a.q + ((size_t)t * a.n_head + (size_t)kvh * G + g) * D;
            const float q_in = own ? (qh[tid] * sgn) : 0.0f;
            const float q_rot = inference::fwht_block<D>(q_in, s_fwht);
            if (own) {
                s_fwht[tid] = q_rot * a.scale;
            }
            __syncthreads();
#pragma unroll
            for (int c = 0; c < NCH; ++c) {
                qv[g][c] = *reinterpret_cast<const float4 *>(s_fwht + 128 * c + 4 * lane);
            }
            __syncthreads();
        }
    } else {
#pragma unroll
        for (int g = 0; g < G; ++g) {
            const float *qh = a.q + ((size_t)t * a.n_head + (size_t)kvh * G + g) * D;
#pragma unroll
            for (int c = 0; c < NCH; ++c) {
                qv[g][c] = *reinterpret_cast<const float4 *>(qh + 128 * c + 4 * lane);
                qv[g][c].x *= a.scale; qv[g][c].y *= a.scale;
                qv[g][c].z *= a.scale; qv[g][c].w *= a.scale;
            }
        }
    }
    float acc[G] = {0.f, 0.f, 0.f, 0.f};
    float m_run = -INFINITY, l_run = 0.f;

    const signed char *vcol = rw.v_codes + (size_t)kvh * code_stride + tid;
    const unsigned short *vrow =
        rw.v_scales + (size_t)kvh * scale_stride + (tid / kQuant);

    for (int base = k_begin; base < k_end; base += kTile) {
        const int nvalid = min(kTile, k_end - base);
#pragma unroll
        for (int i = 0; i < kTile / 8; ++i) {
            const int j = warp + 8 * i;
            if (j < nvalid) {
                const int cell_idx = cache_cell(a, first, base + j);
                const signed char *kc =
                    rw.k_codes + (size_t)kvh * code_stride + (size_t)cell_idx * D;
                const unsigned short *ks =
                    rw.k_scales + (size_t)kvh * scale_stride + (size_t)cell_idx * groups;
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
                    p = fmaf(qv[g][0].y, kf[1], p);
                    p = fmaf(qv[g][0].z, kf[2], p);
                    p = fmaf(qv[g][0].w, kf[3], p);
#pragma unroll
                    for (int c = 1; c < NCH; ++c) {
                        p = fmaf(qv[g][c].x, kf[4 * c], p);
                        p = fmaf(qv[g][c].y, kf[4 * c + 1], p);
                        p = fmaf(qv[g][c].z, kf[4 * c + 2], p);
                        p = fmaf(qv[g][c].w, kf[4 * c + 3], p);
                    }
                    dots[g] = p;
                }
                int head;
                const float sum = reduce4(dots, lane, head);
                if ((lane & 7) == 0) {
                    s_sc[head][j] = sum;
                }
            }
        }
        __syncthreads();
        if (warp < G) {
            float m_new = m_run;
            for (int half = 0; half < kTile / 32; ++half) {
                const int j = half * 32 + lane;
                const float sc = j < nvalid ? s_sc[warp][j] : -INFINITY;
                m_new = fmaxf(m_new, warp_max_a(sc));
            }
            const float corr = expf(m_run - m_new);
            float psum = 0.f;
            for (int half = 0; half < kTile / 32; ++half) {
                const int j = half * 32 + lane;
                const float sc = j < nvalid ? s_sc[warp][j] : -INFINITY;
                const float p = j < nvalid ? expf(sc - m_new) : 0.f;
                psum += p;
                s_p[j][warp] = p;
            }
            l_run = l_run * corr + warp_sum_a(psum);
            m_run = m_new;
            if (lane == 0) {
                s_corr[warp] = corr;
            }
        }
        __syncthreads();
#pragma unroll
        for (int g = 0; g < G; ++g) {
            acc[g] *= s_corr[g];
        }
#pragma unroll 1
        for (int first_j = 0; first_j < kTile; first_j += 8) {
            float values[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int j = first_j + i;
                values[i] = 0.f;
                if (own && j < nvalid) {
                    const int row = cache_cell(a, first, base + j);
                    values[i] = h2f(vrow[(size_t)row * groups]) *
                                (float)vcol[(size_t)row * D];
                }
            }
            if (own) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int j = first_j + i;
                    const float v = values[i];
                    const float4 pa = *reinterpret_cast<const float4 *>(&s_p[j][0]);
                    acc[0] = fmaf(pa.x, v, acc[0]);
                    acc[1] = fmaf(pa.y, v, acc[1]);
                    acc[2] = fmaf(pa.z, v, acc[2]);
                    acc[3] = fmaf(pa.w, v, acc[3]);
                }
            }
        }
        __syncthreads();
    }
    const size_t cell = ((size_t)t * a.n_kv_head + kvh) * a.max_splits + s;
    const size_t n_cells = (size_t)a.m * a.n_kv_head * a.max_splits;
    float *ml = a.part + cell * G * 2;
    float *ac = a.part + n_cells * G * 2 + cell * G * D;
    if (warp < G && lane == 0) {
        ml[warp * 2] = m_run;
        ml[warp * 2 + 1] = l_run;
    }
    if (own) {
#pragma unroll
        for (int g = 0; g < G; ++g) {
            ac[(size_t)g * D + tid] = acc[g];
        }
    }
}

// Multi-row shared-KV Int8G32 part kernel for GQA group=4 (linear full-history verification
// windows m = 2..5). Loads each 64-key int8 K/V tile once from HBM and scores/accumulates all M
// causal rows; falls back to per-token exact split_plan when kv_len crosses a chunk-size step so
// outputs remain bit-identical to sequential m=1 execution across every split boundary.
template <int D, int M>
__global__ void __launch_bounds__(256, 2) attn_q8_g4_multi_part_k(Args a) {
    constexpr int G = 4, NCH = D / 128;
    static_assert(D == 128 || D == 256, "head_dim 128 or 256");
    static_assert(M >= 2 && M <= 5, "multi-row M in 2..5");
    __shared__ __align__(16) float s_q[M][G][D];
    __shared__ float s_sc[G][kTile + 1];
    __shared__ __align__(16) float s_p[M][kTile][G];
    __shared__ float s_corr[M][G];
    const int s = blockIdx.x, kvh = blockIdx.y;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int kv_len = *a.kv_len;
    if (!kv_ok<false>(a, kv_len, a.cells)) {
        return;
    }
    int chunk0, n_active0, chunk_last, n_active_last;
    split_plan(kv_len, a.max_splits, a.min_keys, chunk0, n_active0);
    split_plan(kv_len + M - 1, a.max_splits, a.min_keys, chunk_last, n_active_last);
    const int groups = D / kQuant;
    const size_t code_stride = (size_t)a.cells * D;
    const size_t scale_stride = (size_t)a.cells * groups;
    const bool own = tid < D;
    const signed char *vcol = a.v_codes + (size_t)kvh * code_stride + tid;
    const unsigned short *vrow =
        a.v_scales + (size_t)kvh * scale_stride + (tid / kQuant);
    const size_t n_cells = (size_t)a.m * a.n_kv_head * a.max_splits;

    // Load pre-scaled queries for all M tokens into shared memory once.
    if (own) {
#pragma unroll
        for (int t = 0; t < M; ++t) {
#pragma unroll
            for (int g = 0; g < G; ++g) {
                const float *qh = a.q + ((size_t)t * a.n_head + (size_t)kvh * G + g) * D;
                s_q[t][g][tid] = qh[tid] * a.scale;
            }
        }
    }
    __syncthreads();

    if (chunk0 != chunk_last) {
        // Rare chunk-size transition boundary (<0.1% of positions): run each token with its exact
        // m=1 split_plan so split-tree rounding matches sequential m=1 bit-for-bit.
        for (int t = 0; t < M; ++t) {
            int chunk_t, n_active_t;
            split_plan(kv_len + t, a.max_splits, a.min_keys, chunk_t, n_active_t);
            if (s >= n_active_t) {
                continue;
            }
            const int k_begin = s * chunk_t;
            const int k_end = min(kv_len + t, k_begin + chunk_t);
            float acc[G] = {0.f, 0.f, 0.f, 0.f};
            float m_run = -INFINITY, l_run = 0.f;
            for (int base = k_begin; base < k_end; base += kTile) {
                const int nvalid = min(kTile, k_end - base);
#pragma unroll
                for (int i = 0; i < kTile / 8; ++i) {
                    const int j = warp + 8 * i;
                    if (j < nvalid) {
                        const int row = base + j;
                        const signed char *kc =
                            a.k_codes + (size_t)kvh * code_stride + (size_t)row * D;
                        const unsigned short *ks =
                            a.k_scales + (size_t)kvh * scale_stride + (size_t)row * groups;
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
                            const float4 q0 =
                                *reinterpret_cast<const float4 *>(&s_q[t][g][4 * lane]);
                            float p = q0.x * kf[0];
                            p = fmaf(q0.y, kf[1], p);
                            p = fmaf(q0.z, kf[2], p);
                            p = fmaf(q0.w, kf[3], p);
#pragma unroll
                            for (int c = 1; c < NCH; ++c) {
                                const float4 qc = *reinterpret_cast<const float4 *>(
                                    &s_q[t][g][128 * c + 4 * lane]);
                                p = fmaf(qc.x, kf[4 * c], p);
                                p = fmaf(qc.y, kf[4 * c + 1], p);
                                p = fmaf(qc.z, kf[4 * c + 2], p);
                                p = fmaf(qc.w, kf[4 * c + 3], p);
                            }
                            dots[g] = p;
                        }
                        int head;
                        const float sum = reduce4(dots, lane, head);
                        if ((lane & 7) == 0) {
                            s_sc[head][j] = sum;
                        }
                    }
                }
                __syncthreads();
                if (warp < G) {
                    float m_new = m_run;
                    for (int half = 0; half < kTile / 32; ++half) {
                        const int j = half * 32 + lane;
                        const float sc = j < nvalid ? s_sc[warp][j] : -INFINITY;
                        m_new = fmaxf(m_new, warp_max_a(sc));
                    }
                    const float corr = expf(m_run - m_new);
                    float psum = 0.f;
                    for (int half = 0; half < kTile / 32; ++half) {
                        const int j = half * 32 + lane;
                        const float sc = j < nvalid ? s_sc[warp][j] : -INFINITY;
                        const float p = j < nvalid ? expf(sc - m_new) : 0.f;
                        psum += p;
                        s_p[0][j][warp] = p;
                    }
                    l_run = l_run * corr + warp_sum_a(psum);
                    m_run = m_new;
                    if (lane == 0) {
                        s_corr[0][warp] = corr;
                    }
                }
                __syncthreads();
#pragma unroll
                for (int g = 0; g < G; ++g) {
                    acc[g] *= s_corr[0][g];
                }
#pragma unroll 1
                for (int first_j = 0; first_j < kTile; first_j += 8) {
                    float values[8];
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int j = first_j + i;
                        values[i] = 0.f;
                        if (own && j < nvalid) {
                            const int row = base + j;
                            values[i] = h2f(vrow[(size_t)row * groups]) *
                                        (float)vcol[(size_t)row * D];
                        }
                    }
                    if (own) {
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const int j = first_j + i;
                            const float v = values[i];
                            const float4 pa = *reinterpret_cast<const float4 *>(&s_p[0][j][0]);
                            acc[0] = fmaf(pa.x, v, acc[0]);
                            acc[1] = fmaf(pa.y, v, acc[1]);
                            acc[2] = fmaf(pa.z, v, acc[2]);
                            acc[3] = fmaf(pa.w, v, acc[3]);
                        }
                    }
                }
                __syncthreads();
            }
            const size_t cell = ((size_t)t * a.n_kv_head + kvh) * a.max_splits + s;
            float *ml = a.part + cell * G * 2;
            float *ac = a.part + n_cells * G * 2 + cell * G * D;
            if (warp < G && lane == 0) {
                ml[warp * 2] = m_run;
                ml[warp * 2 + 1] = l_run;
            }
            if (own) {
#pragma unroll
                for (int g = 0; g < G; ++g) {
                    ac[(size_t)g * D + tid] = acc[g];
                }
            }
            __syncthreads();
        }
        return;
    }

    if (s >= n_active_last) {
        return;
    }
    const int k_begin = s * chunk0;
    const int k_end_max = min(kv_len + M - 1, k_begin + chunk0);
    float acc[M][G];
    float m_run[M], l_run[M];
#pragma unroll
    for (int t = 0; t < M; ++t) {
        m_run[t] = -INFINITY;
        l_run[t] = 0.f;
#pragma unroll
        for (int g = 0; g < G; ++g) {
            acc[t][g] = 0.f;
        }
    }

    for (int base = k_begin; base < k_end_max; base += kTile) {
        const int nvalid_max = min(kTile, k_end_max - base);
        // Load K once per tile key, score all M tokens against it, and update each token's softmax.
        // We compute scores/softmax token-by-token? No: score all M tokens while kf[8] is live in
        // registers, storing into s_p[t][j][head] temporarily as scores, then softmax in place!
#pragma unroll
        for (int i = 0; i < kTile / 8; ++i) {
            const int j = warp + 8 * i;
            if (j < nvalid_max) {
                const int row = base + j;
                const signed char *kc =
                    a.k_codes + (size_t)kvh * code_stride + (size_t)row * D;
                const unsigned short *ks =
                    a.k_scales + (size_t)kvh * scale_stride + (size_t)row * groups;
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
#pragma unroll
                for (int t = 0; t < M; ++t) {
                    if (row < kv_len + t) {
                        float dots[G];
#pragma unroll
                        for (int g = 0; g < G; ++g) {
                            const float4 q0 =
                                *reinterpret_cast<const float4 *>(&s_q[t][g][4 * lane]);
                            float p = q0.x * kf[0];
                            p = fmaf(q0.y, kf[1], p);
                            p = fmaf(q0.z, kf[2], p);
                            p = fmaf(q0.w, kf[3], p);
#pragma unroll
                            for (int c = 1; c < NCH; ++c) {
                                const float4 qc = *reinterpret_cast<const float4 *>(
                                    &s_q[t][g][128 * c + 4 * lane]);
                                p = fmaf(qc.x, kf[4 * c], p);
                                p = fmaf(qc.y, kf[4 * c + 1], p);
                                p = fmaf(qc.z, kf[4 * c + 2], p);
                                p = fmaf(qc.w, kf[4 * c + 3], p);
                            }
                            dots[g] = p;
                        }
                        int head;
                        const float sum = reduce4(dots, lane, head);
                        if ((lane & 7) == 0) {
                            s_p[t][j][head] = sum;
                        }
                    }
                }
            }
        }
        __syncthreads();
        // Phase 2: online softmax in place for each token t (warps 0..3 own heads 0..3).
        if (warp < G) {
#pragma unroll
            for (int t = 0; t < M; ++t) {
                const int k_end_t = min(kv_len + t, k_begin + chunk0);
                const int nvalid_t = max(0, min(kTile, k_end_t - base));
                if (nvalid_t == 0) {
                    if (lane == 0) {
                        s_corr[t][warp] = 1.f;
                    }
                    for (int half = 0; half < kTile / 32; ++half) {
                        s_p[t][half * 32 + lane][warp] = 0.f;
                    }
                    continue;
                }
                float m_new = m_run[t];
                for (int half = 0; half < kTile / 32; ++half) {
                    const int j = half * 32 + lane;
                    const float sc = j < nvalid_t ? s_p[t][j][warp] : -INFINITY;
                    m_new = fmaxf(m_new, warp_max_a(sc));
                }
                const float corr = expf(m_run[t] - m_new);
                float psum = 0.f;
                for (int half = 0; half < kTile / 32; ++half) {
                    const int j = half * 32 + lane;
                    const float sc = j < nvalid_t ? s_p[t][j][warp] : -INFINITY;
                    const float p = j < nvalid_t ? expf(sc - m_new) : 0.f;
                    psum += p;
                    s_p[t][j][warp] = p;
                }
                l_run[t] = l_run[t] * corr + warp_sum_a(psum);
                m_run[t] = m_new;
                if (lane == 0) {
                    s_corr[t][warp] = corr;
                }
            }
        }
        __syncthreads();
        // Phase 3: load V ONCE per key in 8-key batches and accumulate across all M tokens.
#pragma unroll
        for (int t = 0; t < M; ++t) {
#pragma unroll
            for (int g = 0; g < G; ++g) {
                acc[t][g] *= s_corr[t][g];
            }
        }
#pragma unroll 1
        for (int first_j = 0; first_j < kTile; first_j += 8) {
            float values[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int j = first_j + i;
                values[i] = 0.f;
                if (own && j < nvalid_max) {
                    const int row = base + j;
                    values[i] = h2f(vrow[(size_t)row * groups]) *
                                (float)vcol[(size_t)row * D];
                }
            }
            if (own) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int j = first_j + i;
                    const float v = values[i];
#pragma unroll
                    for (int t = 0; t < M; ++t) {
                        const float4 pa = *reinterpret_cast<const float4 *>(&s_p[t][j][0]);
                        acc[t][0] = fmaf(pa.x, v, acc[t][0]);
                        acc[t][1] = fmaf(pa.y, v, acc[t][1]);
                        acc[t][2] = fmaf(pa.z, v, acc[t][2]);
                        acc[t][3] = fmaf(pa.w, v, acc[t][3]);
                    }
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int t = 0; t < M; ++t) {
        const int n_active_t = (kv_len + t + chunk0 - 1) / chunk0;
        if (s >= n_active_t) {
            continue;
        }
        const size_t cell = ((size_t)t * a.n_kv_head + kvh) * a.max_splits + s;
        float *ml = a.part + cell * G * 2;
        float *ac = a.part + n_cells * G * 2 + cell * G * D;
        if (warp < G && lane == 0) {
            ml[warp * 2] = m_run[t];
            ml[warp * 2 + 1] = l_run[t];
        }
        if (own) {
#pragma unroll
            for (int g = 0; g < G; ++g) {
                ac[(size_t)g * D + tid] = acc[t][g];
            }
        }
    }
}

template <int D, bool kMany = false, bool kHadamard = false>
__global__ void __launch_bounds__(D) attn_q8_g4_combine_k(Args a) {
    constexpr int G = 4;
    __shared__ float s_w[kMaxSplits], s_l[kMaxSplits], s_red[D / 32];
    __shared__ __align__(16) float s_fwht[kHadamard ? D : 1];
    const int h = blockIdx.x, t = blockIdx.y, d = threadIdx.x;
    const int kvh = h / G, g = h % G;
    float *o = a.out + ((size_t)t * a.n_head + h) * D + d;
    const RowView rw = row_of<kMany>(a, t);
    const int kv_len = rw.kv_len;
    if (!kv_ok<kMany>(a, kv_len, rw.cells)) {
        *o = __int_as_float(0x7fc00000);
        return;
    }
    const int n_keys = kMany ? kv_len : kv_len + t;
    int first, count;
    visible(a, n_keys, first, count);
    int chunk, n_active;
    split_plan(count, a.max_splits, a.min_keys, chunk, n_active);
    const size_t n_cells = (size_t)a.m * a.n_kv_head * a.max_splits;
    const size_t cell0 = ((size_t)t * a.n_kv_head + kvh) * a.max_splits;
    const float *ml = a.part + (cell0 * G + g) * 2;
    const float *ac = a.part + n_cells * G * 2 + (cell0 * G + g) * D + d;
    const size_t ml_step = (size_t)G * 2, ac_step = (size_t)G * D;
    float M = inference::attn_split_max<D>(d, n_active, ml, ml_step, s_l, s_red);
    if (a.sinks != nullptr) {
        M = fmaxf(M, a.sinks[h]);
    }
    if (d < n_active) {
        s_w[d] = expf(ml[d * ml_step] - M);
    }
    __syncthreads();
    const float l_init = a.sinks == nullptr ? 0.f : expf(a.sinks[h] - M);
    float L, A;
    inference::attn_split_sum(n_active, l_init, s_w, s_l, ac, ac_step, L, A);
    float y = A / L;
    if constexpr (kHadamard) {
        y = inference::fwht_block<D>(y, s_fwht) * inference::hadamard_rademacher_sign(a.sign_seed, d);
    }
    const float sig = a.proj == NULL
                          ? 1.f
                          : 1.f / (1.f + expf(-a.proj[(size_t)t * a.ld + (size_t)h * 2 * D + D + d]));
    *o = y * sig;
}

bool aligned_to(const void *p, size_t n) { return ((uintptr_t)p % n) == 0; }

bool valid(const inference_cuda_attn_decode_q8_args *a) {
    if (a == NULL || a->q == NULL || a->k_codes == NULL || a->k_scales == NULL ||
        a->v_codes == NULL || a->v_scales == NULL || a->kv_len == NULL || a->part == NULL ||
        a->out == NULL) {
        return false;
    }
    const bool d_ok = (a->head_dim == 128 || a->head_dim == 256) && a->head_dim % kQuant == 0;
    const bool gate_ok = a->proj == NULL ? true : a->ld >= a->n_head * 2 * a->head_dim;
    // A ring needs a window, must hold the window plus the m - 1 later tokens of the batch, and
    // must fit the cells: cache_cell() returns a cell below ring. 64-bit sum: window may be INT_MAX.
    const bool ring_fits = a->ring <= a->cells;
    const bool ring_ok = a->window >= 0 && a->ring >= 0 &&
                         (a->ring == 0 || (a->window > 0 && ring_fits &&
                                           (long long)a->ring >= (long long)a->window + a->m - 1));
    const bool scale_ok = a->scale > 0.f && a->scale < 1e30f;
    const bool group_ok = a->n_head == a->n_kv_head * kGroup || a->n_head == a->n_kv_head * 4;
    return d_ok && gate_ok && ring_ok && a->m >= 1 && a->m <= kMaxM && a->n_kv_head >= 1 &&
           a->n_kv_head <= 64 && group_ok && a->cells >= 1 &&
           a->max_splits >= 1 && a->max_splits <= kMaxSplits && a->min_keys >= kTile &&
           a->min_keys % kTile == 0 && a->min_keys <= (1 << 20) &&
           scale_ok && aligned_to(a->q, 16) && (a->proj == NULL || aligned_to(a->proj, 4)) &&
           aligned_to(a->k_codes, 4) && aligned_to(a->k_scales, 4) &&
           aligned_to(a->v_codes, 4) && aligned_to(a->v_scales, 4) && aligned_to(a->kv_len, 4) &&
           aligned_to(a->part, 16) && aligned_to(a->out, 4);
}

// Explicit arm control lives under INFERENCE_CUDA_ARMS_QUALIFICATION below (t_force_prefetch,
// set_arms): feature-disabled builds compile none of it.

bool register_v_enabled() {
    // Set INFERENCE_CUDA_KV8_ATTN_R1=0 before startup to restore the original kernel.
    static const bool enabled = [] {
        const char *value = std::getenv("INFERENCE_CUDA_KV8_ATTN_R1");
        return value == nullptr || (value[0] == '1' && value[1] == '\0');
    }();
    return enabled;
}

bool v_prefetch_enabled() {
    // Enabled by default; set INFERENCE_CUDA_KV8_ATTN_V_PREFETCH=0 before startup to restore
    // the legacy unbatched register-V kernel. Read ONCE per process, like register_v_enabled;
    // qualification builds toggle arms per launch through t_force_prefetch below.
    static const bool enabled = [] {
        const char *value = std::getenv("INFERENCE_CUDA_KV8_ATTN_V_PREFETCH");
        return value == nullptr || !(value[0] == '0' && value[1] == '\0');
    }();
    return enabled;
}

bool peak_enabled() {
    // Enabled by default; set INFERENCE_CUDA_KV8_ATTN_PEAK=0 before startup to fall back to
    // the bitwise-equal prefetch register-V kernel. Read ONCE per process.
    static const bool enabled = [] {
        const char *value = std::getenv("INFERENCE_CUDA_KV8_ATTN_PEAK");
        return value == nullptr || !(value[0] == '0' && value[1] == '\0');
    }();
    return enabled;
}

#ifdef INFERENCE_CUDA_ARMS_QUALIFICATION
// ---- Qualification-only machinery (cargo feature cuda-arms-qualification). Feature-disabled
// builds compile none of this: the receipt, the forced-arm override, the dispatch tag,
// and the test FFIs all live behind the define. ----

// Thread-local on purpose: only the thread that forces an arm sees the override, so a
// forced arm can never leak into another thread's launches (the device fixture
// additionally runs in a child process).
thread_local int t_force_prefetch = -1;

// Which kernel the LAST register-V launch dispatched: 0 none, 1 legacy, 2 prefetch, 3 peak.
// The fixture reads it after each leg, so a leg that silently resolved to the wrong kernel
// (or to the original non-register-V kernel) fails.
static std::atomic<int> g_dispatched{0};

// The prefetch kernel's launch receipt: an instantiation with local-memory spills or a
// 256-thread limit refuses to launch, loudly, printing regs/smem/spills once.
bool arm_receipt() {
    static const bool ok = [] {
        const void *kernel = reinterpret_cast<const void *>(attn_q8_register_v_prefetch_k<256>);
        cudaFuncAttributes attr{};
        const cudaError_t err = cudaFuncGetAttributes(&attr, kernel);
        int sms = -1;
        int device = 0;
        if (cudaGetDevice(&device) == cudaSuccess) {
            cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
        }
        std::fprintf(stderr,
                     "attn_q8 register_v prefetch receipt: %s regs=%d smem=%d spill=%d "
                     "maxThreads=%d SMs=%d\n",
                     cudaGetErrorString(err), attr.numRegs,
                     (int)attr.sharedSizeBytes, (int)attr.localSizeBytes,
                     attr.maxThreadsPerBlock, sms);
        return err == cudaSuccess && attr.localSizeBytes == 0 && attr.maxThreadsPerBlock >= 256;
    }();
    // err (and any later query status) is handled by the receipt decision above,
    // so consume whatever the slot holds instead of leaving it pending.
    (void)cudaGetLastError();
    if (!ok) {
        std::fprintf(stderr, "attn_q8 register_v prefetch receipt: REFUSING to launch\n");
    }
    return ok;
}

bool peak_arm_receipt() {
    static const bool ok = [] {
        const void *kernel = reinterpret_cast<const void *>(attn_q8_peak_d256_part_k<256>);
        cudaFuncAttributes attr{};
        const cudaError_t err = cudaFuncGetAttributes(&attr, kernel);
        int sms = -1;
        int device = 0;
        if (cudaGetDevice(&device) == cudaSuccess) {
            cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
        }
        std::fprintf(stderr,
                     "attn_q8 peak d256 receipt: %s regs=%d smem=%d spill=%d "
                     "maxThreads=%d SMs=%d\n",
                     cudaGetErrorString(err), attr.numRegs,
                     (int)attr.sharedSizeBytes, (int)attr.localSizeBytes,
                     attr.maxThreadsPerBlock, sms);
        return err == cudaSuccess && attr.localSizeBytes == 0 && attr.maxThreadsPerBlock >= 256;
    }();
    (void)cudaGetLastError();
    if (!ok) {
        std::fprintf(stderr, "attn_q8 peak d256 receipt: REFUSING to launch\n");
    }
    return ok;
}
#endif

template <int D, bool kMany = false>
Failure enqueue(const Args &a, cudaStream_t s) {
    Failure failure;
    if constexpr (D == 256) {
        if (register_v_enabled()) {
            const int arm =
#ifdef INFERENCE_CUDA_ARMS_QUALIFICATION
                t_force_prefetch >= 0 ? t_force_prefetch :
#endif
                (v_prefetch_enabled() ? (peak_enabled() ? 2 : 1) : 0);
            const bool peak_aligned =
                kMany || (aligned_to(a.k_codes, 8) && aligned_to(a.v_codes, 8));
            if (arm == 2 && peak_aligned) {
#ifdef INFERENCE_CUDA_ARMS_QUALIFICATION
                if (!peak_arm_receipt()) {
                    failure.record(cudaErrorLaunchOutOfResources, INFERENCE_CUDA_STAGE_LAUNCH);
                    return failure;
                }
#endif
                static const bool carved = [] {
                    cudaFuncSetAttribute(
                        reinterpret_cast<const void *>(attn_q8_peak_d256_part_k<D, kMany>),
                        cudaFuncAttributePreferredSharedMemoryCarveout,
                        cudaSharedmemCarveoutMaxShared);
                    (void)cudaGetLastError();
                    return true;
                }();
                (void)carved;
                attn_q8_peak_d256_part_k<D, kMany>
                    <<<dim3(a.max_splits, a.n_kv_head, a.m), 256, 0, s>>>(a);
#ifdef INFERENCE_CUDA_ARMS_QUALIFICATION
                g_dispatched.store(3, std::memory_order_relaxed);
#endif
                failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
                if (failure.ok()) {
                    attn_q8_combine_k<D, kMany><<<dim3(a.n_head, a.m), D, 0, s>>>(a);
                    failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
                }
                return failure;
            }
            if (arm >= 1) {
#ifdef INFERENCE_CUDA_ARMS_QUALIFICATION
                if (!arm_receipt()) {
                    failure.record(cudaErrorLaunchOutOfResources, INFERENCE_CUDA_STAGE_LAUNCH);
                    return failure;
                }
#endif
                attn_q8_register_v_prefetch_k<D, kMany><<<dim3(a.max_splits, a.n_kv_head, a.m), 256, 0, s>>>(a);
#ifdef INFERENCE_CUDA_ARMS_QUALIFICATION
                g_dispatched.store(2, std::memory_order_relaxed);
#endif
                failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
                if (failure.ok()) {
                    attn_q8_combine_k<D, kMany><<<dim3(a.n_head, a.m), D, 0, s>>>(a);
                    failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
                }
                return failure;
            }
            // The statement below is main's launch, verbatim (same indentation).
            attn_q8_register_v_part_k<D, kMany><<<dim3(a.max_splits, a.n_kv_head, a.m), 256, 0, s>>>(a);
#ifdef INFERENCE_CUDA_ARMS_QUALIFICATION
            g_dispatched.store(1, std::memory_order_relaxed);
#endif
        } else {
            attn_q8_part_k<D, kMany><<<dim3(a.max_splits, a.n_kv_head, a.m), 256, 0, s>>>(a);
        }
    } else {
        attn_q8_part_k<D, kMany><<<dim3(a.max_splits, a.n_kv_head, a.m), 256, 0, s>>>(a);
    }
    failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
    if (failure.ok()) {
        attn_q8_combine_k<D, kMany><<<dim3(a.n_head, a.m), D, 0, s>>>(a);
        failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
    }
    return failure;
}

template <int D, bool kMany = false>
Failure enqueue_g4(const Args &a, cudaStream_t s) {
    Failure failure;
    if constexpr (!kMany) {
        const bool multi_ok = a.ring == 0 && a.window == 0;
        if (multi_ok && a.m == 2) {
            attn_q8_g4_multi_part_k<D, 2><<<dim3(a.max_splits, a.n_kv_head), 256, 0, s>>>(a);
        } else if (multi_ok && a.m == 3) {
            attn_q8_g4_multi_part_k<D, 3><<<dim3(a.max_splits, a.n_kv_head), 256, 0, s>>>(a);
        } else if (multi_ok && a.m == 4) {
            attn_q8_g4_multi_part_k<D, 4><<<dim3(a.max_splits, a.n_kv_head), 256, 0, s>>>(a);
        } else if (multi_ok && a.m == 5) {
            attn_q8_g4_multi_part_k<D, 5><<<dim3(a.max_splits, a.n_kv_head), 256, 0, s>>>(a);
        } else {
            attn_q8_g4_part_k<D, false><<<dim3(a.max_splits, a.n_kv_head, a.m), 256, 0, s>>>(a);
        }
    } else {
        attn_q8_g4_part_k<D, true><<<dim3(a.max_splits, a.n_kv_head, a.m), 256, 0, s>>>(a);
    }
    failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
    if (failure.ok()) {
        attn_q8_g4_combine_k<D, kMany><<<dim3(a.n_head, a.m), D, 0, s>>>(a);
        failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
    }
    return failure;
}

template <int D>
Failure enqueue_hadamard(const Args &a, cudaStream_t s) {
    Failure failure;
    if constexpr (D == 256) {
        const bool peak_aligned = aligned_to(a.k_codes, 8) && aligned_to(a.v_codes, 8);
        if (register_v_enabled() && v_prefetch_enabled() && peak_enabled() && peak_aligned) {
            static const bool carved = [] {
                cudaFuncSetAttribute(
                    reinterpret_cast<const void *>(attn_q8_peak_d256_part_k<256, false, true>),
                    cudaFuncAttributePreferredSharedMemoryCarveout,
                    cudaSharedmemCarveoutMaxShared);
                (void)cudaGetLastError();
                return true;
            }();
            (void)carved;
            attn_q8_peak_d256_part_k<256, false, true>
                <<<dim3(a.max_splits, a.n_kv_head, a.m), 256, 0, s>>>(a);
        } else {
            attn_q8_part_k<256, false, true>
                <<<dim3(a.max_splits, a.n_kv_head, a.m), 256, 0, s>>>(a);
        }
    } else {
        attn_q8_part_k<D, false, true><<<dim3(a.max_splits, a.n_kv_head, a.m), 256, 0, s>>>(a);
    }
    failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
    if (failure.ok()) {
        attn_q8_combine_k<D, false, true><<<dim3(a.n_head, a.m), D, 0, s>>>(a);
        failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
    }
    return failure;
}

template <int D>
Failure enqueue_g4_hadamard(const Args &a, cudaStream_t s) {
    Failure failure;
    attn_q8_g4_part_k<D, false, true><<<dim3(a.max_splits, a.n_kv_head, a.m), 256, 0, s>>>(a);
    failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
    if (failure.ok()) {
        attn_q8_g4_combine_k<D, false, true><<<dim3(a.n_head, a.m), D, 0, s>>>(a);
        failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
    }
    return failure;
}

}  // namespace

// Floats of `part` for the rule above (the layout of attn_decode); the Rust side pins the same
// numbers.
extern "C" size_t inference_cuda_attn_decode_q8_part_floats(int m, int n_kv_head, int head_dim,
                                                            int max_splits) {
    return (size_t)m * n_kv_head * max_splits * kGroup * (2 + head_dim);
}

static int launch_decode(const inference_cuda_attn_decode_q8_args *in,
    const float *sinks, void *stream, int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (!valid(in) || (sinks != nullptr && !aligned_to(sinks, sizeof(float)))) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        const Args a = {(const float *)in->q,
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
                        in->scale, sinks};
        const cudaStream_t s = (cudaStream_t)stream;
        const bool g4 = in->n_head == 4 * in->n_kv_head;
        const Failure failure = g4
            ? (in->head_dim == 128 ? enqueue_g4<128>(a, s) : enqueue_g4<256>(a, s))
            : (in->head_dim == 128 ? enqueue<128>(a, s) : enqueue<256>(a, s));
        report_stage(out_stage, failure.stage);
        return (int)failure.err;
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}


extern "C" int inference_cuda_attn_decode_q8_launch(const inference_cuda_attn_decode_q8_args *in,
    void *stream, int *out_stage) {
    return launch_decode(in, nullptr, stream, out_stage);
}

extern "C" int inference_cuda_attn_decode_q8_hadamard_launch(
    const inference_cuda_attn_decode_q8_args *in, const float *sinks, uint64_t sign_seed,
    void *stream, int *out_stage) {
    if (sign_seed == inference::kHadamardSkipSeed) {
        return launch_decode(in, sinks, stream, out_stage);
    }
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (!valid(in) || (sinks != nullptr && !aligned_to(sinks, sizeof(float)))) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        Args a = {(const float *)in->q,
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
                  in->scale,
                  sinks};
        a.sign_seed = sign_seed;
        const cudaStream_t s = (cudaStream_t)stream;
        const bool g4 = in->n_head == 4 * in->n_kv_head;
        const Failure failure = g4
            ? (in->head_dim == 128 ? enqueue_g4_hadamard<128>(a, s) : enqueue_g4_hadamard<256>(a, s))
            : (in->head_dim == 128 ? enqueue_hadamard<128>(a, s) : enqueue_hadamard<256>(a, s));
        report_stage(out_stage, failure.stage);
        return (int)failure.err;
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

// The many-rows entry: n rows, each the single token of a sequence of its own (multi_row.h). The
// part scratch is laid out as for m = n tokens, row t in the slot token t has in a single launch.
extern "C" int inference_cuda_attn_decode_q8_multi_launch(
    const inference_cuda_attn_decode_q8_multi_args *in, void *stream, int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (in == NULL || stream == NULL || in->q == NULL || in->rows == NULL || in->part == NULL ||
            in->out == NULL || in->n < 1 || in->n > INFERENCE_CUDA_MULTI_ROW_MAX) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        // The shared rules of the single entry, on a stand-in whose kv_len word is any non-null
        // address and whose planes are placeholders of the right alignment.
        inference_cuda_attn_decode_q8_args shape = {};
        shape.q = in->q;
        shape.proj = in->proj;
        shape.k_codes = shape.k_scales = shape.v_codes = shape.v_scales = shape.kv_len = in->rows;
        shape.part = in->part;
        shape.out = in->out;
        shape.ld = in->ld;
        shape.m = 1;  // one token per row: no look-ahead headroom, as the grid's row count is not a token count
        shape.n_head = in->n_head;
        shape.n_kv_head = in->n_kv_head;
        shape.head_dim = in->head_dim;
        shape.cells = in->cells;
        shape.max_splits = in->max_splits;
        shape.min_keys = in->min_keys;
        shape.window = in->window;
        shape.ring = in->ring;
        shape.scale = in->scale;
        if (!valid(&shape) || !aligned_to(in->rows, 8)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        Args a = {};
        a.q = (const float *)in->q;
        a.proj = (const float *)in->proj;
        a.part = (float *)in->part;
        a.out = (float *)in->out;
        a.ld = in->ld;
        a.m = in->n;
        a.n_head = in->n_head;
        a.n_kv_head = in->n_kv_head;
        a.cells = in->cells;
        a.max_splits = in->max_splits;
        a.min_keys = in->min_keys;
        a.window = in->window;
        a.ring = in->ring;
        a.scale = in->scale;
        a.rows = in->rows;
        const cudaStream_t s = (cudaStream_t)stream;
        const bool g4 = in->n_head == 4 * in->n_kv_head;
        const Failure failure = g4
            ? (in->head_dim == 128 ? enqueue_g4<128, true>(a, s) : enqueue_g4<256, true>(a, s))
            : (in->head_dim == 128 ? enqueue<128, true>(a, s) : enqueue<256, true>(a, s));
        report_stage(out_stage, failure.stage);
        return (int)failure.err;
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}
#ifdef INFERENCE_CUDA_ARMS_QUALIFICATION
// Test/harness-only arm control, on THIS thread only (see t_force_prefetch).
// -1 follows env flags; 0 legacy, 1 prefetch, 2 peak.
extern "C" int inference_cuda_attn_decode_q8_set_arms(int prefetch) {
    if (prefetch < -1 || prefetch > 2) {
        return INFERENCE_CUDA_INVALID_ARGUMENT;
    }
    t_force_prefetch = prefetch;
    return 0;
}
#endif

#ifdef INFERENCE_CUDA_ARMS_QUALIFICATION
// The register count and static shared-memory bytes of the D=256 register-V/peak kernels: the
// fixture asserts they are DIFFERENT kernels before comparing their outputs.
extern "C" int inference_cuda_attn_decode_q8_arm_attrs(int prefetch, int *regs, int *smem) {
    if (regs == nullptr || smem == nullptr || prefetch < 0 || prefetch > 2) {
        return INFERENCE_CUDA_INVALID_ARGUMENT;
    }
    const void *kernel =
        prefetch == 2 ? reinterpret_cast<const void *>(attn_q8_peak_d256_part_k<256>)
        : prefetch == 1
            ? reinterpret_cast<const void *>(attn_q8_register_v_prefetch_k<256>)
            : reinterpret_cast<const void *>(attn_q8_register_v_part_k<256>);
    cudaFuncAttributes attr{};
    const cudaError_t err = cudaFuncGetAttributes(&attr, kernel);
    if (err != cudaSuccess) {
        // Consume at the handling point: the return below surfaces err, and the
        // slot must not keep it pending for the next entry's prior check.
        (void)cudaGetLastError();
        return INFERENCE_CUDA_INVALID_ARGUMENT;
    }
    *regs = attr.numRegs;
    *smem = (int)attr.sharedSizeBytes;
    return 0;
}

// Which kernel the last register-V launch dispatched (0 none, 1 legacy, 2 prefetch, 3 peak).
extern "C" int inference_cuda_attn_decode_q8_dispatched() {
    return g_dispatched.load(std::memory_order_relaxed);
}

// Reset/read the device-written kernel identity around each fixture leg.
extern "C" int inference_cuda_attn_decode_q8_kernel_identity_reset() {
    const int zero = 0;
    if (cudaMemcpyToSymbol(g_kernel_ran, &zero, sizeof(int)) != cudaSuccess) {
        // Consume at the handling point: the return surfaces the decision, not
        // the raw code, so the slot must not keep the error pending.
        (void)cudaGetLastError();
        return INFERENCE_CUDA_INVALID_ARGUMENT;
    }
    // The copy rides the default stream while fixture legs launch on the context
    // stream: order the reset against the following leg explicitly.
    if (cudaDeviceSynchronize() != cudaSuccess) {
        (void)cudaGetLastError();  // same rule as the copy above
        return INFERENCE_CUDA_INVALID_ARGUMENT;
    }
    return 0;
}

extern "C" int inference_cuda_attn_decode_q8_kernel_identity(int *ran) {
    if (ran == nullptr) {
        return INFERENCE_CUDA_INVALID_ARGUMENT;
    }
    if (cudaMemcpyFromSymbol(ran, g_kernel_ran, sizeof(int)) != cudaSuccess) {
        (void)cudaGetLastError();  // same rule as the reset above
        return INFERENCE_CUDA_INVALID_ARGUMENT;
    }
    return 0;
}

// Device-side split-plan probe: calls the same __device__ helper the kernels call,
// so the fixture can pin BOTH copies, not just the host mirror.
__global__ void attn_q8_split_plan_probe_k(int n_keys, int max_splits, int min_keys,
                                           int *chunk, int *n_active) {
    int c, n;
    split_plan(n_keys, max_splits, min_keys, c, n);
    *chunk = c;
    *n_active = n;
}

// The device split_plan computes its sums in int: any intermediate wider than INT_MAX
// wraps on device, so BOTH the host mirror and the probe below reject those inputs
// before the arithmetic, instead of accepting them and computing the wrong plan.
static bool split_plan_fits(int n_keys, int max_splits, int min_keys) {
    const long long kMax = 2147483647LL;
    const long long want = ((long long)n_keys + min_keys - 1) / min_keys;
    const long long n_split = want < 1 ? 1 : (want > max_splits ? (long long)max_splits : want);
    const long long c0 = ((long long)n_keys + n_split - 1) / n_split;
    const long long c = (c0 + kTile - 1) / kTile * kTile;
    // Every bound is on the ADDITION, not on a + b - 1: C evaluates (a + b) - 1,
    // so a + b must itself fit or the device overflows before the subtraction.
    return (long long)n_keys + min_keys <= kMax       // want's sum
        && (long long)n_keys + n_split <= kMax        // chunk's sum
        && c0 + kTile <= kMax                         // the tile round-up
        && (long long)n_keys + c <= kMax;             // n_active's sum
}

extern "C" int inference_cuda_attn_decode_q8_split_plan_device(int n_keys, int max_splits,
                                                               int min_keys, int *chunk,
                                                               int *n_active) {
    if (chunk == nullptr || n_active == nullptr || n_keys < 1 || max_splits < 1
        || min_keys < 1 || !split_plan_fits(n_keys, max_splits, min_keys)) {
        return INFERENCE_CUDA_INVALID_ARGUMENT;
    }
    int *device_out = nullptr;
    if (cudaMalloc(&device_out, 2 * sizeof(int)) != cudaSuccess) {
        // Consume at the handling point: the return surfaces the decision, not
        // the raw code, so the slot must not keep the error pending.
        (void)cudaGetLastError();
        return INFERENCE_CUDA_INVALID_ARGUMENT;
    }
    attn_q8_split_plan_probe_k<<<1, 1>>>(n_keys, max_splits, min_keys, device_out,
                                         device_out + 1);
    const cudaError_t launch_err = cudaGetLastError();
    const cudaError_t sync_err = cudaDeviceSynchronize();
    int host_out[2] = {0, 0};
    const cudaError_t copy_err =
        cudaMemcpy(host_out, device_out, 2 * sizeof(int), cudaMemcpyDeviceToHost);
    cudaFree(device_out);
    if (launch_err != cudaSuccess || sync_err != cudaSuccess || copy_err != cudaSuccess) {
        // Consume at the handling point: these codes surface only as the generic
        // refusal below, so the slot must not keep one pending.
        (void)cudaGetLastError();
        return INFERENCE_CUDA_INVALID_ARGUMENT;
    }
    *chunk = host_out[0];
    *n_active = host_out[1];
    return 0;
}

extern "C" int inference_cuda_attn_decode_q8_split_plan(int n_keys, int max_splits, int min_keys,
                                                        int *chunk, int *n_active) {
    if (chunk == nullptr || n_active == nullptr || n_keys < 1 || max_splits < 1
        || min_keys < 1) {
        return INFERENCE_CUDA_INVALID_ARGUMENT;
    }
    // Test-only host mirror of the __device__ split_plan above (which cannot be called
    // from host code), so the fixture can assert the caps 64/61/41 give distinct
    // (chunk, n_active) plans at 65,536 keys before running any device leg. Degenerate
    // inputs (n_keys < 1, max_splits < 1, min_keys < 1) are rejected HERE: the device
    // helper divides by zero on them and stays byte-identical to base.
    // Widened arithmetic throughout, and split_plan_fits rejects inputs whose int
    // intermediates would overflow on device: the mirror must not accept a plan the
    // device copy computes wrongly. The pin test asserts exact values for the shipped
    // caps, so any drift between the two copies fails loudly.
    if (!split_plan_fits(n_keys, max_splits, min_keys)) {
        return INFERENCE_CUDA_INVALID_ARGUMENT;
    }
    const long long want = ((long long)n_keys + min_keys - 1) / min_keys;
    const long long n_split = want < 1 ? 1 : (want > max_splits ? (long long)max_splits : want);
    const long long c = ((((long long)n_keys + n_split - 1) / n_split) + kTile - 1) / kTile * kTile;
    const long long n = ((long long)n_keys + c - 1) / c;
    if (c > 2147483647LL || n > 2147483647LL || c < 1 || n < 1) {
        return INFERENCE_CUDA_INVALID_ARGUMENT;
    }
    *chunk = (int)c;
    *n_active = (int)n;
    return 0;
}
#endif

extern "C" int inference_cuda_attn_decode_q8_sinks_launch(const inference_cuda_attn_decode_q8_args *in,
    const float *sinks, void *stream, int *out_stage) {
    if (sinks == nullptr) {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        return INFERENCE_CUDA_INVALID_ARGUMENT;
    }
    return launch_decode(in, sinks, stream, out_stage);
}
