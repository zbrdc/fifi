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
#include <type_traits>
#ifdef INFERENCE_CUDA_ARMS_QUALIFICATION
#include <atomic>
#include <cstdio>
#endif

#include "abi.h"
#include "device.h"
#include "quant_blocks.h"
#include "resident/attn_decode_mma.cuh"
#include "resident/attn_decode_q8.h"
#include "resident/env_switch.cuh"
#include "resident/multi_row.h"
#include "resident/attn_split_reduce.cuh"
#include "resident/hadamard_fwht.cuh"
#include "resident/kv_decode_primitives.cuh"
#include "resident/q8_1_store.cuh"

namespace {

using kv_decode::CodeWordT;
using kv_decode::h2f;
using kv_decode::ld_cs_u16;
using kv_decode::ld_cs_u2;
using kv_decode::ld_cs_u2_4b;
using kv_decode::ld_cs_u32;
using kv_decode::load_code;
using kv_decode::reduce16;
using kv_decode::reduce4;
using kv_decode::reduce8;
using kv_decode::unpack4_f32_exact;
using kv_decode::warp_max_a;
using kv_decode::warp_sum_a;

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
    void *out_q8 = nullptr;
    bool rounded_q8 = true;
    // The many-rows entry with the single-row decode's short rule on: a row whose position word
    // is below kShortPos runs the short kernel; every row takes its own position bucket's plan.
    bool short_rows = false;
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
    int pos;    // a row's own position word; 0 for a single-sequence launch
};

template <bool kMany>
__device__ inline RowView row_of(const Args &a, int t) {
    if constexpr (kMany) {
        const inference_cuda_kv_row &r = a.rows[t];
        return {(const signed char *)r.k_codes, (const unsigned short *)r.k_scales,
                (const signed char *)r.v_codes, (const unsigned short *)r.v_scales,
                *(const int *)((const char *)r.step + INFERENCE_CUDA_STEP_KV_LEN_OFFSET),
                (int)r.cells,
                *(const int *)((const char *)r.step + INFERENCE_CUDA_STEP_POS_OFFSET)};
    } else {
        return {a.k_codes, a.k_scales, a.v_codes, a.v_scales, *a.kv_len, a.cells, 0};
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

// The single-row decode buckets its graph by position and lowers its split limit on the short
// buckets (LoopStep::decode_row_splits): 1 split below position 256, 16 below 512, 32 below 2048.
// A many-rows launch keeps one position-independent graph, so every row applies the rule to its
// own position word at run time and its plan is the one that row's single-row launch takes. The
// HOST twin below ships in every build, so the pin test that ties the two runs in each test build.
constexpr int kShortPos = 256;

// Whether the short rule is on for this launch: the many-rows entry with the host's short flag,
// a plain linear span. The short kernel has no window mask, and the single-row short launch
// takes plain linear layers only (its row path refuses a window or a ring), so a windowed or
// ring launch keeps every row on the split kernels with the base limit, as without the flag.
template <bool kMany>
__host__ __device__ inline bool short_rule_on(const Args &a) {
    return kMany && a.short_rows && a.window == 0 && a.ring == 0;
}

template <bool kMany>
__host__ __device__ inline int row_split_limit(const Args &a, int pos) {
    if constexpr (!kMany) {
        return a.max_splits;
    } else {
        if (!short_rule_on<kMany>(a) || pos >= 2048) {
            return a.max_splits;
        }
        if (pos < kShortPos) {
            return (1 < a.max_splits) ? 1 : a.max_splits;  // 1.min(base)
        }
        const int bucket = (pos < 512) ? 16 : 32;
        return (bucket < a.max_splits) ? bucket : a.max_splits;
    }
}

// Whether the short kernel writes this row: the rule is on and the row sits below its range.
template <bool kMany>
__device__ inline bool short_row(const Args &a, int pos) {
    return short_rule_on<kMany>(a) && pos < kShortPos;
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

template <int D, bool kMany = false, bool kHadamard = false, int G = kGroup>
__global__ void __launch_bounds__(256, G == 8 ? 2 : 1) attn_q8_part_k(Args a) {
    constexpr int NCH = D / 128;  // chunks of 4 dims per lane: 2 (D 256) or 1 (D 128)
    constexpr int kHeadWaves = G / 8;
    static_assert(D == 128 || D == 256, "head_dim 128 or 256");
    static_assert(G == 8 || G == 16, "8 or 16 query heads per kv head");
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
    if (short_row<kMany>(a, rw.pos)) {
        return;  // the short kernel wrote this row
    }
    const int n_keys = kMany ? kv_len : kv_len + t;
    int first, count;
    visible(a, n_keys, first, count);
    int chunk, n_active;
    split_plan(count, row_split_limit<kMany>(a, rw.pos), a.min_keys, chunk, n_active);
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
    float m_run[kHeadWaves], l_run[kHeadWaves];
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
                if constexpr (G == 8) {
                    const float sum = reduce8(dots, lane, head);
                    if ((lane & 3) == 0) {
                        s_sc[head][j] = sum;
                    }
                } else {
                    const float sum = reduce16(dots, lane, head);
                    if ((lane & 1) == 0) {
                        s_sc[head][j] = sum;
                    }
                }
            }
        }
        __syncthreads();
        // Phase 2: softmax statistics of head(s) owned by `warp` over the 64-key tile.
#pragma unroll
        for (int hw = 0; hw < kHeadWaves; ++hw) {
            const int head = warp + 8 * hw;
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
    const size_t cell = ((size_t)t * a.n_kv_head + kvh) * a.max_splits + s;
    const size_t n_cells = (size_t)a.m * a.n_kv_head * a.max_splits;
    float *ml = a.part + cell * G * 2;
    float *ac = a.part + n_cells * G * 2 + cell * G * D;
    if (lane == 0) {
#pragma unroll
        for (int hw = 0; hw < kHeadWaves; ++hw) {
            const int head = warp + 8 * hw;
            ml[head * 2] = m_run[hw];
            ml[head * 2 + 1] = l_run[hw];
        }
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
    if (short_row<kMany>(a, rw.pos)) {
        return;  // the short kernel wrote this row
    }
    const int n_keys = kMany ? kv_len : kv_len + t;
    int first, count;
    visible(a, n_keys, first, count);
    int chunk, n_active;
    split_plan(count, row_split_limit<kMany>(a, rw.pos), a.min_keys, chunk, n_active);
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
    if (short_row<kMany>(a, rw.pos)) {
        return;  // the short kernel wrote this row
    }
    const int n_keys = kMany ? kv_len : kv_len + t;
    int first, count;
    visible(a, n_keys, first, count);
    int chunk, n_active;
    split_plan(count, row_split_limit<kMany>(a, rw.pos), a.min_keys, chunk, n_active);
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

// Disjoint-register key-parallel peak kernel (100% FP32, 0 spills, 2 blocks/SM on sm_86).
// Keeps qv[G][D/128] (64 regs) and acc_t[G][D/32] (64 regs for (256,8) and (128,16); 32 regs for
// (128,8)) in disjoint lexical scopes across a 8192/G-key tile so BOTH K and V read contiguous
// int8 codes/lane via ld.global.cs (LDG.64 for D=256, LDG.32 for D=128) with exact 0-ULP
// 0x4B000000 byte-perm FP32 unpack and bank-conflict-free in-place softmax. Enabled by default when
// register-V and prefetch are on; set INFERENCE_CUDA_KV8_ATTN_PEAK=0 before startup to fall back.
template <int D, bool kMany = false, bool kHadamard = false, int G = kGroup>
__global__ void __launch_bounds__(256, 2) attn_q8_peak_part_k(Args a) {
    static_assert(D == 128 || D == 256, "head_dim 128 or 256");
    static_assert(G == 8 || G == 16, "8 or 16 query heads per kv head");
    constexpr int kDpL = D / 32;              // 8 (D=256) or 4 (D=128) dims per lane
    constexpr int kNq4 = kDpL / 4;            // 2 (D=256) or 1 (D=128) float4s per head per lane
    constexpr int kGroups = D / kQuant;       // 8 (D=256) or 4 (D=128) quant groups per head
    constexpr int kScaleShift = (D == 256) ? 2 : 3;
    constexpr int kPeakTile = 8192 / G;       // 1024 (G=8) or 512 (G=16)
    constexpr int kBatch = kMany ? 4 : 8;     // 32 (many-rows) or 64 (single-seq) keys/block
    constexpr int kBlkShift = kMany ? 5 : 6;  // log2(8 * kBatch)
    constexpr int kBlkMask = kMany ? ~31 : ~63;
    constexpr int kFoldH = 4;

    constexpr int kSaccBytes = G * D * 4;
    constexpr int kScBytes = ((G * 4 + 15) / 16) * 16;
    constexpr int kMetaOff = kSaccBytes + 3 * kScBytes;
    constexpr int kWmMaxOff = kMetaOff + 32;
    constexpr int kWmSumOff = kWmMaxOff + 8 * G * 4;
    constexpr int kSpOff = kWmSumOff + 8 * G * 4;
    constexpr int kSpmBytes = kPeakTile * G * 4;
    static_assert(kSpOff + kSpmBytes <= 49152, "fits within 48 KiB smem for 2 blocks/SM");
    static_assert(kFoldH * 8 * D * 4 <= kSpmBytes, "s_vred overlays s_p cleanly");

    __shared__ __align__(16) unsigned char smem[kSpOff + kSpmBytes];
    float (*s_acc)[D] = reinterpret_cast<float (*)[D]>(smem);
    float *s_corr = reinterpret_cast<float *>(smem + kSaccBytes);
    float *s_m_run = reinterpret_cast<float *>(smem + kSaccBytes + kScBytes);
    float *s_l_run = reinterpret_cast<float *>(smem + kSaccBytes + 2 * kScBytes);
    int *s_meta = reinterpret_cast<int *>(smem + kMetaOff);  // [0]=k_begin, [1]=k_end, [2]=first, [3]=cells
    float (*s_wm_max)[G] = reinterpret_cast<float (*)[G]>(smem + kWmMaxOff);
    float (*s_wm_sum)[G] = reinterpret_cast<float (*)[G]>(smem + kWmSumOff);
    float (*s_p)[G] = reinterpret_cast<float (*)[G]>(smem + kSpOff);
    float (*s_vred)[8][D] = reinterpret_cast<float (*)[8][D]>(smem + kSpOff);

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
        const int rw_pos = kMany
                               ? *(const int *)((const char *)a.rows[t].step + INFERENCE_CUDA_STEP_POS_OFFSET)
                               : 0;
        if (short_row<kMany>(a, rw_pos)) {
            return;  // the short kernel wrote this row
        }
        const int n_keys = kMany ? kv_len : kv_len + t;
        int first, count;
        visible(a, n_keys, first, count);
        int chunk, n_active;
        split_plan(count, row_split_limit<kMany>(a, rw_pos), a.min_keys, chunk, n_active);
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
    if (tid < G) {
        s_m_run[tid] = -INFINITY;
        s_l_run[tid] = 0.f;
    }
    __syncthreads();

    for (int base = s_meta[0]; base < s_meta[1]; base += kPeakTile) {
        // Phase 1: K dots (qv[G][kNq4] and K pointers live strictly inside this scope).
        {
            const int nvalid = min(kPeakTile, s_meta[1] - base);
            const int first = s_meta[2];
            const int rw_cells = s_meta[3];
            const bool linear = (a.ring == 0);
            const signed char *k_codes =
                kMany ? (const signed char *)a.rows[t].k_codes : a.k_codes;
            const unsigned short *k_scales =
                kMany ? (const unsigned short *)a.rows[t].k_scales : a.k_scales;
            const bool aligned8 = (D == 128) || !kMany || (((uintptr_t)k_codes & 7u) == 0u);
            const bool fast_linear = linear && aligned8;
            const size_t code_stride = (size_t)rw_cells * D;
            const size_t scale_stride = (size_t)rw_cells * kGroups;
            const float *q_kvh =
                a.q + ((size_t)t * a.n_head + (size_t)kvh * G) * D + kDpL * lane;
            const signed char *kp = k_codes + (size_t)kvh * code_stride + kDpL * lane;
            const unsigned short *ksp = k_scales + (size_t)kvh * scale_stride + (lane >> kScaleShift);
            float4 qv[G][kNq4];
            if constexpr (kHadamard) {
                float *s_q_all = reinterpret_cast<float *>(s_p);
                float *s_fwht = s_q_all + G * D;
                const float sgn =
                    tid < D ? inference::hadamard_rademacher_sign(a.sign_seed, tid) : 1.0f;
                const float *q_base = a.q + ((size_t)t * a.n_head + (size_t)kvh * G) * D;
#pragma unroll
                for (int g = 0; g < G; ++g) {
                    const float q_in = tid < D ? (q_base[(size_t)g * D + tid] * sgn) : 0.0f;
                    const float q_rot = inference::fwht_block<D>(q_in, s_fwht);
                    if (tid < D) {
                        s_q_all[(size_t)g * D + tid] = q_rot * a.scale;
                    }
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
            }
            const int n_blk = nvalid >> kBlkShift;
#pragma unroll 1
            for (int blk = 0; blk < n_blk; ++blk) {
                CodeWordT<D> kc[kBatch];
                unsigned ks_p[kBatch / 2];
                if (fast_linear) {
                    const size_t r0 = (size_t)(first + base + (blk << kBlkShift) + warp);
                    const signed char *kb = kp + r0 * D;
                    const unsigned short *ksb = ksp + r0 * kGroups;
#pragma unroll
                    for (int b = 0; b < kBatch; ++b) {
                        kc[b] = load_code<D>(kb + (size_t)(8 * b) * D, aligned8);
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
                        kc[b] = load_code<D>(kp + row * D, aligned8);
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
                    if constexpr (G == 8) {
                        const float sum = reduce8(dots, lane, head);
                        if ((lane & 3) == 0) {
                            s_p[(blk << kBlkShift) + warp + 8 * b][head] = sum;
                        }
                    } else {
                        const float sum = reduce16(dots, lane, head);
                        if ((lane & 1) == 0) {
                            s_p[(blk << kBlkShift) + warp + 8 * b][head] = sum;
                        }
                    }
                }
            }
#pragma unroll 1
            for (int j = (nvalid & kBlkMask) + warp; j < nvalid; j += 8) {
                const size_t row = (size_t)(linear ? (first + base + j)
                                                   : cache_cell(a, first, base + j));
                const CodeWordT<D> cur_kc = load_code<D>(kp + row * D, aligned8);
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
                if constexpr (G == 8) {
                    const float sum = reduce8(dots, lane, head);
                    if ((lane & 3) == 0) {
                        s_p[j][head] = sum;
                    }
                } else {
                    const float sum = reduce16(dots, lane, head);
                    if ((lane & 1) == 0) {
                        s_p[j][head] = sum;
                    }
                }
            }
        }
        __syncthreads();

        // Phase 2: Bank-conflict-free in-place softmax (32 contiguous floats = (32/G) keys x G heads/warp).
        // Separate s_wm_max and s_wm_sum buffers eliminate any WAR hazard between warps.
        {
            constexpr int kKpW = 32 / G;          // 4 (G=8) or 2 (G=16)
            constexpr int kPassKeys = 8 * kKpW;   // 32 (G=8) or 16 (G=16)
            const int nvalid = min(kPeakTile, s_meta[1] - base);
            const int h = lane & (G - 1);
            const int k_sub = lane / G;
            const int n_pass = (nvalid + kPassKeys - 1) / kPassKeys;
            float ml_max = -INFINITY;
            for (int pass = 0; pass < n_pass; ++pass) {
                const int j = pass * kPassKeys + warp * kKpW + k_sub;
                if (j < nvalid) {
                    ml_max = fmaxf(ml_max, s_p[j][h]);
                }
            }
            if constexpr (G == 8) {
                ml_max = fmaxf(ml_max, __shfl_xor_sync(0xffffffffu, ml_max, 8));
            }
            ml_max = fmaxf(ml_max, __shfl_xor_sync(0xffffffffu, ml_max, 16));
            if (k_sub == 0) {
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
                const int j = pass * kPassKeys + warp * kKpW + k_sub;
                if (j < nvalid) {
                    const float p = expf(s_p[j][h] - m_new_h);
                    s_p[j][h] = p;
                    psum += p;
                }
            }
            if constexpr (G == 8) {
                psum += __shfl_xor_sync(0xffffffffu, psum, 8);
            }
            psum += __shfl_xor_sync(0xffffffffu, psum, 16);
            if (k_sub == 0) {
                s_wm_sum[warp][h] = psum;
            }
            __syncthreads();
#pragma unroll
            for (int hw = 0; hw < G / 8; ++hw) {
                const int head = warp + 8 * hw;
                const float m_new_w = __shfl_sync(0xffffffffu, m_new_h, head);
                if (lane == 0) {
                    float ps = 0.f;
#pragma unroll
                    for (int w = 0; w < 8; ++w) {
                        ps += s_wm_sum[w][head];
                    }
                    const float m_old = s_m_run[head];
                    const float corr = expf(m_old - m_new_w);
                    s_l_run[head] = s_l_run[head] * corr + ps;
                    s_m_run[head] = m_new_w;
                    s_corr[head] = corr;
                }
            }
            // s_p is visible to all warps after the barrier above; s_corr is read only after
            // the first barrier inside the V-fold below.
        }

        // Phase 3: Key-parallel V accumulate (acc_t[G][kDpL] and V pointers reuse qv's registers).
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
                const bool linear = (a.ring == 0);
                const signed char *v_codes =
                    kMany ? (const signed char *)a.rows[t].v_codes : a.v_codes;
                const unsigned short *v_scales =
                    kMany ? (const unsigned short *)a.rows[t].v_scales : a.v_scales;
                const bool aligned8 = (D == 128) || !kMany || (((uintptr_t)v_codes & 7u) == 0u);
                const bool fast_linear = linear && aligned8;
                const size_t code_stride = (size_t)rw_cells * D;
                const size_t scale_stride = (size_t)rw_cells * kGroups;
                const signed char *vp = v_codes + (size_t)kvh * code_stride + kDpL * lane;
                const unsigned short *vsp =
                    v_scales + (size_t)kvh * scale_stride + (lane >> kScaleShift);
                const int n_blk = nvalid >> kBlkShift;
#pragma unroll 1
                for (int blk = 0; blk < n_blk; ++blk) {
                    CodeWordT<D> vc[kBatch];
                    unsigned vs_p[kBatch / 2];
                    if (fast_linear) {
                        const size_t r0 = (size_t)(first + base + (blk << kBlkShift) + warp);
                        const signed char *vb = vp + r0 * D;
                        const unsigned short *vsb = vsp + r0 * kGroups;
#pragma unroll
                        for (int b = 0; b < kBatch; ++b) {
                            vc[b] = load_code<D>(vb + (size_t)(8 * b) * D, aligned8);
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
                            vc[b] = load_code<D>(vp + row * D, aligned8);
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
                    const size_t row = (size_t)(linear ? (first + base + j)
                                                       : cache_cell(a, first, base + j));
                    const CodeWordT<D> cur_vc = load_code<D>(vp + row * D, aligned8);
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

            // Reduce per-warp tile accumulators into s_acc (or directly to a.part on the last tile).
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
                            const size_t cell = ((size_t)t * a.n_kv_head + kvh) * a.max_splits + s;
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

    if (tid < G) {
        const size_t cell = ((size_t)t * a.n_kv_head + kvh) * a.max_splits + s;
        float *ml = a.part + cell * G * 2;
        ml[tid * 2] = s_m_run[tid];
        ml[tid * 2 + 1] = s_l_run[tid];
    }
}

template <int D, bool kMany = false, bool kHadamard = false, int G = kGroup,
          bool kBatchSplit = false>
__global__ void __launch_bounds__(D) attn_q8_combine_k(Args a) {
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
    if (short_row<kMany>(a, rw.pos)) {
        return;  // the short kernel wrote this row
    }
    int count;
    if constexpr (kBatchSplit && !kMany) {
        int batch_first, dummy_cnt;
        visible(a, kv_len, batch_first, dummy_cnt);
        count = (kv_len + a.m - 1) - batch_first;
    } else {
        const int n_keys = kMany ? kv_len : kv_len + t;
        int first;
        visible(a, n_keys, first, count);
    }
    int chunk, n_active;
    split_plan(count, row_split_limit<kMany>(a, rw.pos), a.min_keys, chunk, n_active);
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
        const float ms = ml[d * ml_step];
        if constexpr (kBatchSplit) {
            s_w[d] = (ms == -INFINITY) ? 0.f : expf(ms - M);
        } else {
            s_w[d] = expf(ms - M);
        }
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
    const float out_val = y * sig;
    *o = out_val;
    store_out_q8_warp(a.out_q8, a.rounded_q8, t, a.n_head, D, h, d >> 5, out_val);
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
    if (short_row<kMany>(a, rw.pos)) {
        return;  // the short kernel wrote this row
    }
    const int n_keys = kMany ? kv_len : kv_len + t;
    int first, count;
    visible(a, n_keys, first, count);
    int chunk, n_active;
    split_plan(count, row_split_limit<kMany>(a, rw.pos), a.min_keys, chunk, n_active);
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
    if (short_row<kMany>(a, rw.pos)) {
        return;  // the short kernel wrote this row
    }
    const int n_keys = kMany ? kv_len : kv_len + t;
    int first, count;
    visible(a, n_keys, first, count);
    int chunk, n_active;
    split_plan(count, row_split_limit<kMany>(a, rw.pos), a.min_keys, chunk, n_active);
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
    const float out_val = y * sig;
    *o = out_val;
    store_out_q8_warp(a.out_q8, a.rounded_q8, t, a.n_head, D, h, d >> 5, out_val);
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
    const bool group_ok = a->n_head == a->n_kv_head * kGroup || a->n_head == a->n_kv_head * 4 ||
                          (a->head_dim == 128 && a->n_head == a->n_kv_head * 16);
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
    // Set INFERENCE_CUDA_KV8_ATTN_R1=0/false/off before startup to restore the original kernel.
    static const bool enabled = fifi_cuda_env::parse_default_on_named(
        "INFERENCE_CUDA_KV8_ATTN_R1", std::getenv("INFERENCE_CUDA_KV8_ATTN_R1"));
    return enabled;
}

bool v_prefetch_enabled() {
    // Enabled by default; set INFERENCE_CUDA_KV8_ATTN_V_PREFETCH=0/false/off before startup to
    // restore the legacy unbatched register-V kernel. Read ONCE per process, like
    // register_v_enabled; qualification builds toggle arms per launch through t_force_prefetch.
    static const bool enabled = fifi_cuda_env::parse_default_on_named(
        "INFERENCE_CUDA_KV8_ATTN_V_PREFETCH",
        std::getenv("INFERENCE_CUDA_KV8_ATTN_V_PREFETCH"));
    return enabled;
}

bool peak_enabled() {
    // Enabled by default; set INFERENCE_CUDA_KV8_ATTN_PEAK=0/false/off before startup to fall
    // back to the bitwise-equal prefetch register-V kernel. Read ONCE per process.
    static const bool enabled = fifi_cuda_env::parse_default_on_named(
        "INFERENCE_CUDA_KV8_ATTN_PEAK", std::getenv("INFERENCE_CUDA_KV8_ATTN_PEAK"));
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
        const void *kernel = reinterpret_cast<const void *>(attn_q8_peak_part_k<256>);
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

/* Single-pass short-context KV8 decode kernel: launches (n_head, m) CTAs of 256 threads
 * (8 warps, 8 threads/key -> 4 keys/warp -> 32 keys/iter), accumulating per-key-lane online
 * softmax in registers, reducing once via 8-warp SMEM, applying optional gate/sinks, and writing
 * both `out` and packed `out_q8` in a single pass with zero `part` scratch or `attn_q8_combine_k`.
 * Geometry-generic over head_dim {128, 256} and every GQA group (n_head / n_kv_head). */
template <int D, bool kMany = false>
__global__ void __launch_bounds__(256) attn_q8_short_k(Args a) {
    static_assert(D == 128 || D == 256, "head_dim 128 or 256");
    constexpr int kDpT = D / 8;       // 16 (D=128) or 32 (D=256)
    constexpr int kWords = kDpT / 4;  // 4 or 8 int32 words per thread
    constexpr int kGroups = D / kQuant;
    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_o[8][D];

    const int h = (int)blockIdx.x;
    const int t = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group = a.n_head / a.n_kv_head;
    const int kvh = h / group;

    const RowView rw = row_of<kMany>(a, t);
    const int kv_len = rw.kv_len;
    if (!kv_ok<kMany>(a, kv_len, rw.cells)) {
        if (tid < D) {
            a.out[((size_t)t * a.n_head + h) * D + tid] = __int_as_float(0x7fc00000);
        }
        return;
    }
    if constexpr (kMany) {
        // The many-rows form shares this body; a row past the short range belongs to the split
        // kernels of the same launch.
        if (!short_row<kMany>(a, rw.pos)) {
            return;
        }
    }
    const int n_keys = kMany ? kv_len : kv_len + t;
    int first, count;
    visible(a, n_keys, first, count);

    const int sub = lane & 7;
    const int kid_w = lane >> 3;
    const int grp = (D == 128) ? (sub >> 1) : sub;

    float qv[kDpT];
    {
        const float *qh = a.q + ((size_t)t * a.n_head + h) * D + sub * kDpT;
#pragma unroll
        for (int c = 0; c < kWords; ++c) {
            const float4 q4 = __ldg(reinterpret_cast<const float4 *>(qh) + c);
            qv[c * 4 + 0] = q4.x * a.scale;
            qv[c * 4 + 1] = q4.y * a.scale;
            qv[c * 4 + 2] = q4.z * a.scale;
            qv[c * 4 + 3] = q4.w * a.scale;
        }
    }

    const bool linear = (a.ring == 0);
    const size_t code_stride = (size_t)rw.cells * D;
    const size_t scale_stride = (size_t)rw.cells * kGroups;
    const signed char *k_base = rw.k_codes + (size_t)kvh * code_stride + sub * kDpT;
    const unsigned short *ks_base = rw.k_scales + (size_t)kvh * scale_stride + grp;
    const signed char *v_base = rw.v_codes + (size_t)kvh * code_stride + sub * kDpT;
    const unsigned short *vs_base = rw.v_scales + (size_t)kvh * scale_stride + grp;

    float m_run = -INFINITY;
    float l_run = 0.0f;
    float vo[kDpT];
#pragma unroll
    for (int i = 0; i < kDpT; ++i) {
        vo[i] = 0.0f;
    }

    for (int base = 0; base < count; base += 32) {
        const int key_rel = base + warp * 4 + kid_w;
        float score = -INFINITY;
        size_t cell = 0;
        if (key_rel < count) {
            cell = (size_t)(linear ? (first + key_rel) : cache_cell(a, first, key_rel));
            const float ks = h2f(ld_cs_u16(ks_base + cell * kGroups));
            const int *kc = reinterpret_cast<const int *>(k_base + cell * D);
            float dot = 0.0f;
#pragma unroll
            for (int c = 0; c < kWords; ++c) {
                float kf[4];
                unpack4_f32_exact(kc[c], kf);
                dot = fmaf(qv[c * 4 + 0], kf[0], dot);
                dot = fmaf(qv[c * 4 + 1], kf[1], dot);
                dot = fmaf(qv[c * 4 + 2], kf[2], dot);
                dot = fmaf(qv[c * 4 + 3], kf[3], dot);
            }
            score = dot * ks;
        }
        score += __shfl_xor_sync(0xffffffffu, score, 1);
        score += __shfl_xor_sync(0xffffffffu, score, 2);
        score += __shfl_xor_sync(0xffffffffu, score, 4);
        if (key_rel < count) {
            const float m_new =
                isfinite(score) ? fmaxf(m_run, score) : (m_run + score);
            const float corr = (m_run == -INFINITY && !isnan(m_new)) ? 0.0f : expf(m_run - m_new);
            const float p = expf(score - m_new);
            m_run = m_new;
            l_run = l_run * corr + p;
            const float vs = h2f(ld_cs_u16(vs_base + cell * kGroups));
            const float wv = p * vs;
            const int *vc = reinterpret_cast<const int *>(v_base + cell * D);
#pragma unroll
            for (int c = 0; c < kWords; ++c) {
                float vf[4];
                unpack4_f32_exact(vc[c], vf);
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    vo[c * 4 + k] = fmaf(wv, vf[k], vo[c * 4 + k] * corr);
                }
            }
        }
    }

#pragma unroll
    for (int off = 8; off <= 16; off <<= 1) {
        const float m_other = __shfl_xor_sync(0xffffffffu, m_run, off);
        const float l_other = __shfl_xor_sync(0xffffffffu, l_run, off);
        const float m_comb =
            (isnan(m_run) || isnan(m_other)) ? (m_run + m_other) : fmaxf(m_run, m_other);
        const float c_self =
            (m_run == -INFINITY && !isnan(m_comb)) ? 0.0f : expf(m_run - m_comb);
        const float c_other =
            (m_other == -INFINITY && !isnan(m_comb)) ? 0.0f : expf(m_other - m_comb);
        m_run = m_comb;
        l_run = l_run * c_self + l_other * c_other;
#pragma unroll
        for (int i = 0; i < kDpT; ++i) {
            const float vo_other = __shfl_xor_sync(0xffffffffu, vo[i], off);
            vo[i] = vo[i] * c_self + vo_other * c_other;
        }
    }

    if (kid_w == 0) {
        if (sub == 0) {
            s_m[warp] = m_run;
            s_l[warp] = l_run;
        }
#pragma unroll
        for (int i = 0; i < kDpT; ++i) {
            s_o[warp][sub * kDpT + i] = vo[i];
        }
    }
    __syncthreads();

    if (tid < D) {
        float M = s_m[0];
#pragma unroll
        for (int w = 1; w < 8; ++w) {
            const float mw = s_m[w];
            M = (isnan(M) || isnan(mw)) ? (M + mw) : fmaxf(M, mw);
        }
        if (a.sinks != nullptr) {
            const float ms = a.sinks[h];
            M = (isnan(M) || isnan(ms)) ? (M + ms) : fmaxf(M, ms);
        }
        float w_warp[8];
        float L = (a.sinks == nullptr) ? 0.0f : expf(a.sinks[h] - M);
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            w_warp[w] = (s_m[w] == -INFINITY && !isnan(M)) ? 0.0f : expf(s_m[w] - M);
            L += s_l[w] * w_warp[w];
        }
        const int d = tid;
        float sum_o = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            sum_o += s_o[w][d] * w_warp[w];
        }
        const float y = sum_o / L;
        const float sig = a.proj == NULL
                              ? 1.0f
                              : 1.0f / (1.0f + expf(-a.proj[(size_t)t * a.ld + (size_t)h * 2 * D + D + d]));
        const float out_val = y * sig;
        a.out[((size_t)t * a.n_head + h) * D + d] = out_val;
        store_out_q8_warp(a.out_q8, a.rounded_q8, t, a.n_head, D, h, d >> 5, out_val);
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ inline uint4 dequant8_q8_to_h16(uint2 codes, float scale) {
    float f0[4], f1[4];
    unpack4_f32_exact(codes.x, f0);
    unpack4_f32_exact(codes.y, f1);
    const __half2 h0 = __floats2half2_rn(f0[0] * scale, f0[1] * scale);
    const __half2 h1 = __floats2half2_rn(f0[2] * scale, f0[3] * scale);
    const __half2 h2 = __floats2half2_rn(f1[0] * scale, f1[1] * scale);
    const __half2 h3 = __floats2half2_rn(f1[2] * scale, f1[3] * scale);
    return make_uint4(*reinterpret_cast<const unsigned *>(&h0),
                      *reinterpret_cast<const unsigned *>(&h1),
                      *reinterpret_cast<const unsigned *>(&h2),
                      *reinterpret_cast<const unsigned *>(&h3));
}
#endif /* defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 */

template <int D, int G>
__global__ void __launch_bounds__(fifi_attn_mma::kMmaThreads, D == 128 ? 3 : 2)
attn_q8_part_mma_k(Args a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int kv_len = *a.kv_len;
    if (!kv_ok<false>(a, kv_len, a.cells)) {
        return;
    }
    int batch_first, dummy_cnt;
    visible(a, kv_len, batch_first, dummy_cnt);
    const int batch_end = kv_len + a.m - 1;
    int chunk, n_active;
    split_plan(batch_end - batch_first, a.max_splits, a.min_keys, chunk, n_active);
    const int kvh = (int)blockIdx.y;
    constexpr int kGroups = D / kQuant;
    const size_t code_stride = (size_t)a.cells * D;
    const size_t scale_stride = (size_t)a.cells * kGroups;
    const signed char *k_head = a.k_codes + (size_t)kvh * code_stride;
    const unsigned short *ks_head = a.k_scales + (size_t)kvh * scale_stride;
    const signed char *v_head = a.v_codes + (size_t)kvh * code_stride;
    const unsigned short *vs_head = a.v_scales + (size_t)kvh * scale_stride;
    const auto load_kv =
        [&](__half (&ks)[fifi_attn_mma::kMmaChunk][fifi_attn_mma::DecodeMmaSmem<D>::kLD],
            __half (&vs)[fifi_attn_mma::kMmaChunk][fifi_attn_mma::DecodeMmaSmem<D>::kLD],
            int base, int p_end, int tid) {
            constexpr int kVecsPerRow = D / 8;
            constexpr int kTotalVecs = fifi_attn_mma::kMmaChunk * kVecsPerRow;
            for (int idx = tid; idx < kTotalVecs; idx += fifi_attn_mma::kMmaThreads) {
                const int cell = idx / kVecsPerRow;
                const int d8 = (idx - cell * kVecsPerRow) * 8;
                const int pos = base + cell;
                uint4 kw = make_uint4(0u, 0u, 0u, 0u);
                uint4 vw = make_uint4(0u, 0u, 0u, 0u);
                if (pos < p_end) {
                    const size_t row = (size_t)(a.ring > 0 ? (pos % a.ring) : pos);
                    const int grp = d8 / kQuant;
                    const uint2 kc = ld_cs_u2(k_head + row * D + d8);
                    const uint2 vc = ld_cs_u2(v_head + row * D + d8);
                    const float ksc = h2f(ld_cs_u16(ks_head + row * kGroups + grp));
                    const float vsc = h2f(ld_cs_u16(vs_head + row * kGroups + grp));
                    kw = dequant8_q8_to_h16(kc, ksc);
                    vw = dequant8_q8_to_h16(vc, vsc);
                }
                *reinterpret_cast<uint4 *>(&ks[cell][d8]) = kw;
                *reinterpret_cast<uint4 *>(&vs[cell][d8]) = vw;
            }
        };
    fifi_attn_mma::attn_decode_mma_part_impl<D, G>(
        a.q, a.part, a.m, a.n_head, a.n_kv_head, a.max_splits, kv_len, a.window,
        batch_first, batch_end, chunk, n_active, a.scale, load_kv);
#else
    (void)a;
    __trap();
#endif /* defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 */
}

bool q8_mma_enabled() {
    static const bool enabled = fifi_cuda_env::parse_default_off_named(
        "FIFI_CUDA_ATTN_DECODE_Q8_MMA", std::getenv("FIFI_CUDA_ATTN_DECODE_Q8_MMA"));
    return enabled;
}

template <int D, int G>
struct AttnQ8MmaCarveTag {};

template <int D, bool kMany = false, int G = kGroup>
Failure enqueue(const Args &a, cudaStream_t s) {
    Failure failure;
    if constexpr (!kMany && (G == 8 || G == 16)) {
#ifdef INFERENCE_CUDA_ARMS_QUALIFICATION
        const bool arm_allows_mma = t_force_prefetch < 0;
#else
        const bool arm_allows_mma = true;
#endif
        if (arm_allows_mma && a.m >= 2 && q8_mma_enabled() &&
            fifi_attn_mma::device_supports_mma_sm80() && aligned_to(a.k_codes, 8) &&
            aligned_to(a.v_codes, 8)) {
            if constexpr (D == 256) {
                fifi_attn_mma::ensure_mma_max_shared_carveout<AttnQ8MmaCarveTag<D, G>>(
                    reinterpret_cast<const void *>(attn_q8_part_mma_k<D, G>), s);
            }
            const int n_tiles = (a.m * G + fifi_attn_mma::kMmaRows - 1) / fifi_attn_mma::kMmaRows;
            attn_q8_part_mma_k<D, G><<<dim3(a.max_splits, a.n_kv_head, n_tiles),
                                       fifi_attn_mma::kMmaThreads, 0, s>>>(a);
            failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
            if (failure.ok()) {
                attn_q8_combine_k<D, false, false, G, true><<<dim3(a.n_head, a.m), D, 0, s>>>(a);
                failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
            }
            return failure;
        }
    }
    const bool use_peak = register_v_enabled() && v_prefetch_enabled() && peak_enabled();
    const bool peak_aligned =
        (D == 128) || kMany || (aligned_to(a.k_codes, 8) && aligned_to(a.v_codes, 8));
    if constexpr (D == 256) {
        if (register_v_enabled()) {
            const int arm =
#ifdef INFERENCE_CUDA_ARMS_QUALIFICATION
                t_force_prefetch >= 0 ? t_force_prefetch :
#endif
                (v_prefetch_enabled() ? (peak_enabled() ? 2 : 1) : 0);
            if (arm == 2 && peak_aligned) {
#ifdef INFERENCE_CUDA_ARMS_QUALIFICATION
                if (!peak_arm_receipt()) {
                    failure.record(cudaErrorLaunchOutOfResources, INFERENCE_CUDA_STAGE_LAUNCH);
                    return failure;
                }
#endif
                static const bool carved = [] {
                    cudaFuncSetAttribute(
                        reinterpret_cast<const void *>(attn_q8_peak_part_k<D, kMany, false, G>),
                        cudaFuncAttributePreferredSharedMemoryCarveout,
                        cudaSharedmemCarveoutMaxShared);
                    (void)cudaGetLastError();
                    return true;
                }();
                (void)carved;
                attn_q8_peak_part_k<D, kMany, false, G>
                    <<<dim3(a.max_splits, a.n_kv_head, a.m), 256, 0, s>>>(a);
#ifdef INFERENCE_CUDA_ARMS_QUALIFICATION
                g_dispatched.store(3, std::memory_order_relaxed);
#endif
                failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
                if (failure.ok()) {
                    attn_q8_combine_k<D, kMany, false, G><<<dim3(a.n_head, a.m), D, 0, s>>>(a);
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
    } else if (use_peak && peak_aligned) {
        static const bool carved = [] {
            cudaFuncSetAttribute(
                reinterpret_cast<const void *>(attn_q8_peak_part_k<D, kMany, false, G>),
                cudaFuncAttributePreferredSharedMemoryCarveout,
                cudaSharedmemCarveoutMaxShared);
            (void)cudaGetLastError();
            return true;
        }();
        (void)carved;
        attn_q8_peak_part_k<D, kMany, false, G>
            <<<dim3(a.max_splits, a.n_kv_head, a.m), 256, 0, s>>>(a);
    } else {
        attn_q8_part_k<D, kMany, false, G><<<dim3(a.max_splits, a.n_kv_head, a.m), 256, 0, s>>>(a);
    }
    failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
    if (failure.ok()) {
        attn_q8_combine_k<D, kMany, false, G><<<dim3(a.n_head, a.m), D, 0, s>>>(a);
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

template <int D, int G = kGroup>
Failure enqueue_hadamard(const Args &a, cudaStream_t s) {
    Failure failure;
    if constexpr (D == 256) {
        const bool peak_aligned = aligned_to(a.k_codes, 8) && aligned_to(a.v_codes, 8);
        if (register_v_enabled() && v_prefetch_enabled() && peak_enabled() && peak_aligned) {
            static const bool carved = [] {
                cudaFuncSetAttribute(
                    reinterpret_cast<const void *>(attn_q8_peak_part_k<256, false, true, 8>),
                    cudaFuncAttributePreferredSharedMemoryCarveout,
                    cudaSharedmemCarveoutMaxShared);
                (void)cudaGetLastError();
                return true;
            }();
            (void)carved;
            attn_q8_peak_part_k<256, false, true, 8>
                <<<dim3(a.max_splits, a.n_kv_head, a.m), 256, 0, s>>>(a);
        } else {
            attn_q8_part_k<256, false, true>
                <<<dim3(a.max_splits, a.n_kv_head, a.m), 256, 0, s>>>(a);
        }
    } else {
        attn_q8_part_k<D, false, true, G><<<dim3(a.max_splits, a.n_kv_head, a.m), 256, 0, s>>>(a);
    }
    failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
    if (failure.ok()) {
        attn_q8_combine_k<D, false, true, G><<<dim3(a.n_head, a.m), D, 0, s>>>(a);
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

// The Hadamard entries of the many-rows path: the kernels of the two entries above with the row
// table of the rows path, so each row is the bytes of its own single-row fused launch (the query
// is rotated in registers and pre-scaled, the combine applies the inverse and the gate). The
// group=8 head_dim 256 entry takes the single-row entry's peak arm under the same switches.
template <int D, int G = kGroup>
Failure enqueue_rows_hadamard(const Args &a, cudaStream_t s) {
    Failure failure;
    if constexpr (D == 256) {
        if (register_v_enabled() && v_prefetch_enabled() && peak_enabled()) {
            static const bool carved = [] {
                cudaFuncSetAttribute(
                    reinterpret_cast<const void *>(attn_q8_peak_part_k<256, true, true, G>),
                    cudaFuncAttributePreferredSharedMemoryCarveout,
                    cudaSharedmemCarveoutMaxShared);
                (void)cudaGetLastError();
                return true;
            }();
            (void)carved;
            attn_q8_peak_part_k<256, true, true, G>
                <<<dim3(a.max_splits, a.n_kv_head, a.m), 256, 0, s>>>(a);
            failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
            if (failure.ok()) {
                attn_q8_combine_k<D, true, true, G><<<dim3(a.n_head, a.m), D, 0, s>>>(a);
                failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
            }
            return failure;
        }
    }
    attn_q8_part_k<D, true, true, G><<<dim3(a.max_splits, a.n_kv_head, a.m), 256, 0, s>>>(a);
    failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
    if (failure.ok()) {
        attn_q8_combine_k<D, true, true, G><<<dim3(a.n_head, a.m), D, 0, s>>>(a);
        failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
    }
    return failure;
}

template <int D>
Failure enqueue_rows_g4_hadamard(const Args &a, cudaStream_t s) {
    Failure failure;
    attn_q8_g4_part_k<D, true, true><<<dim3(a.max_splits, a.n_kv_head, a.m), 256, 0, s>>>(a);
    failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
    if (failure.ok()) {
        attn_q8_g4_combine_k<D, true, true><<<dim3(a.n_head, a.m), D, 0, s>>>(a);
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

static Args make_decode_args(const inference_cuda_attn_decode_q8_args *in, const float *sinks,
                             uint64_t sign_seed, void *out_q8, bool rounded_q8) {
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
            in->scale,
            sinks,
            nullptr,
            sign_seed,
            out_q8,
            rounded_q8};
}

// The arm of one launch by carrier, KV-head ratio and head dimension. `kMany` selects the
// many-rows form of an arm; the Hadamard arms keep their own names there.
template <bool kMany, int D>
static Failure hadamard_arm(const Args &a, cudaStream_t s) {
    if constexpr (kMany) {
        return enqueue_rows_hadamard<D>(a, s);
    } else {
        return enqueue_hadamard<D>(a, s);
    }
}

template <bool kMany, int D>
static Failure hadamard_g4_arm(const Args &a, cudaStream_t s) {
    if constexpr (kMany) {
        return enqueue_rows_g4_hadamard<D>(a, s);
    } else {
        return enqueue_g4_hadamard<D>(a, s);
    }
}

template <bool kMany, int D, int G>
static Failure hadamard_g16_arm(const Args &a, cudaStream_t s) {
    if constexpr (kMany) {
        return enqueue_rows_hadamard<D, G>(a, s);
    } else {
        return enqueue_hadamard<D, G>(a, s);
    }
}

template <bool kMany>
static Failure enqueue_by_shape(const Args &a, cudaStream_t s, int head_dim, bool g4, bool g16,
                                bool hadamard) {
    return hadamard
        ? (g4 ? (head_dim == 128 ? hadamard_g4_arm<kMany, 128>(a, s)
                                 : hadamard_g4_arm<kMany, 256>(a, s))
              : (g16 ? hadamard_g16_arm<kMany, 128, 16>(a, s)
                     : (head_dim == 128 ? hadamard_arm<kMany, 128>(a, s)
                                        : hadamard_arm<kMany, 256>(a, s))))
        : (g4 ? (head_dim == 128 ? enqueue_g4<128, kMany>(a, s) : enqueue_g4<256, kMany>(a, s))
              : (g16 ? enqueue<128, kMany, 16>(a, s)
                     : (head_dim == 128 ? enqueue<128, kMany>(a, s)
                                        : enqueue<256, kMany>(a, s))));
}

static int launch_decode_opts(const inference_cuda_attn_decode_q8_args *in, void *out_q8,
                              bool rounded_q8, const float *sinks, uint64_t sign_seed, void *stream,
                              int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (!valid(in) || (sinks != nullptr && !aligned_to(sinks, sizeof(float))) ||
            (out_q8 != nullptr && (!aligned_to(out_q8, 4) || ((in->n_head * in->head_dim) % 512 != 0)))) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        const Args a = make_decode_args(in, sinks, sign_seed, out_q8, rounded_q8);
        const cudaStream_t s = (cudaStream_t)stream;
        const bool g4 = in->n_head == 4 * in->n_kv_head;
        const bool g16 = in->head_dim == 128 && in->n_head == 16 * in->n_kv_head;
        const bool hadamard = sign_seed != inference::kHadamardSkipSeed;
        if (!hadamard && a.max_splits == 1 && out_q8 != nullptr) {
            if (in->head_dim == 128) {
                attn_q8_short_k<128><<<dim3(a.n_head, a.m), 256, 0, s>>>(a);
            } else {
                attn_q8_short_k<256><<<dim3(a.n_head, a.m), 256, 0, s>>>(a);
            }
            Failure failure;
            failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
            report_stage(out_stage, failure.stage);
            return (int)failure.err;
        }
        const Failure failure = enqueue_by_shape<false>(a, s, in->head_dim, g4, g16, hadamard);
        report_stage(out_stage, failure.stage);
        return (int)failure.err;
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

static int launch_decode(const inference_cuda_attn_decode_q8_args *in,
    const float *sinks, void *stream, int *out_stage) {
    return launch_decode_opts(in, nullptr, true, sinks, inference::kHadamardSkipSeed, stream,
                              out_stage);
}


extern "C" int inference_cuda_attn_decode_q8_launch(const inference_cuda_attn_decode_q8_args *in,
    void *stream, int *out_stage) {
    return launch_decode(in, nullptr, stream, out_stage);
}

extern "C" int inference_cuda_attn_decode_q8_hadamard_launch(
    const inference_cuda_attn_decode_q8_args *in, const float *sinks, uint64_t sign_seed,
    void *stream, int *out_stage) {
    return launch_decode_opts(in, nullptr, true, sinks, sign_seed, stream, out_stage);
}

extern "C" int inference_cuda_attn_decode_q8_with_q8_launch(
    const inference_cuda_attn_decode_q8_args *in, void *out_q8, int rounded_q8, const float *sinks,
    uint64_t sign_seed, void *stream, int *out_stage) {
    return launch_decode_opts(in, out_q8, rounded_q8 != 0, sinks, sign_seed, stream, out_stage);
}

// The many-rows entry: n rows, each the single token of a sequence of its own (multi_row.h). The
// part scratch is laid out as for m = n tokens, row t in the slot token t has in a single launch.
// The body of the three many-rows entries. With a seed other than the skip seed every row runs
// the fused Hadamard kernels of the single-sequence entry (the bytes of `attn_decode_q8_hadamard`
// on that row alone); the shared-KV m = 2..5 kernel has no Hadamard form, so the rows always
// take the per-row split plan. The short rule of the single-row entry is plain Int8G32 only: a
// Hadamard carrier never takes it.
static int attn_decode_q8_multi(const inference_cuda_attn_decode_q8_multi_args *in,
                                uint64_t sign_seed, bool short_rows, void *stream, int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (in == NULL || stream == NULL || in->q == NULL || in->rows == NULL || in->part == NULL ||
            in->out == NULL || in->n < 1 || in->n > INFERENCE_CUDA_MULTI_ROW_MAX) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        if (short_rows && sign_seed != inference::kHadamardSkipSeed) {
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
        a.sign_seed = sign_seed;
        a.short_rows = short_rows;
        const cudaStream_t s = (cudaStream_t)stream;
        const bool g4 = in->n_head == 4 * in->n_kv_head;
        const bool g16 = in->head_dim == 128 && in->n_head == 16 * in->n_kv_head;
        const bool hadamard = sign_seed != inference::kHadamardSkipSeed;
        Failure failure;
        if (short_rows) {
            // The short kernel takes the rows below the range; the split kernels below skip those
            // rows, so one position-independent graph serves every row's own single-row plan.
            if (in->head_dim == 128) {
                attn_q8_short_k<128, true><<<dim3(a.n_head, a.m), 256, 0, s>>>(a);
            } else {
                attn_q8_short_k<256, true><<<dim3(a.n_head, a.m), 256, 0, s>>>(a);
            }
            failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
            if (!failure.ok()) {
                report_stage(out_stage, failure.stage);
                return (int)failure.err;
            }
        }
        failure = enqueue_by_shape<true>(a, s, in->head_dim, g4, g16, hadamard);
        report_stage(out_stage, failure.stage);
        return (int)failure.err;
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

extern "C" int inference_cuda_attn_decode_q8_multi_launch(
    const inference_cuda_attn_decode_q8_multi_args *in, void *stream, int *out_stage) {
    return attn_decode_q8_multi(in, inference::kHadamardSkipSeed, false, stream, out_stage);
}

// The plain Int8G32 entry with the single-row decode's short rule on (see row_split_limit).
extern "C" int inference_cuda_attn_decode_q8_multi_short_launch(
    const inference_cuda_attn_decode_q8_multi_args *in, void *stream, int *out_stage) {
    return attn_decode_q8_multi(in, inference::kHadamardSkipSeed, true, stream, out_stage);
}

extern "C" int inference_cuda_attn_decode_q8_multi_hadamard_launch(
    const inference_cuda_attn_decode_q8_multi_args *in, uint64_t sign_seed, void *stream,
    int *out_stage) {
    return attn_decode_q8_multi(in, sign_seed, false, stream, out_stage);
}

// HOST twin of the many-rows split limit (row_split_limit above), in every build so the Rust pin
// test runs in each test build: the limit of a row at position `pos` under the short rule.
extern "C" int inference_cuda_attn_decode_q8_row_split_limit(int pos, int max_splits) {
    Args a = {};
    a.max_splits = max_splits;
    a.short_rows = true;
    return row_split_limit<true>(a, pos);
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
        prefetch == 2 ? reinterpret_cast<const void *>(attn_q8_peak_part_k<256>)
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
