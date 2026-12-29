/*
 * Decode attention of the resident Qwen3.6 decode step.
 *
 * Split-KV decode attention with a fixed-order combine and a tuned minimum number of keys per
 * split (Flash-Decoding, Dao et al. 2023). The cache layout and the q/gate row layout are those of
 * the vendored attn_prep (xavier-qwen). The code is original CUDA C for
 * sm_86 (sm_72 compiles), written from the shapes of this repository.
 *
 * What it computes, per token t of m and query head h (kv head h / G, G = n_head / n_kv_head):
 *   out[t][h][d] = sum_j softmax_j(scale * q[t][h] . K[j][kv]) * V[j][kv][d] * sigmoid(gate[t][h][d])
 * over the keys j < kv_len + t. K and V are fp16 and are read once per kv head for all G query
 * heads. q and the gate come from attn_prep (q after RMSNorm and rope; the gate is the second
 * half of each q row of the projection). Accumulation is f32.
 * Parameters beyond the Qwen3.6 configuration (head 256, gate, linear cache), kept so that a
 * second family needs no rewrite: head_dim 128 or 256 and 8 or 16 query heads per kv head
 * (both templates), proj == NULL for no
 * output gate, and window / ring for sliding-window layers: with window W > 0 token t sees only
 * the last min(kv_len + t, W) positions (the key at the query's own position counts as the first of
 * them), and with ring R > 0 (window + m - 1 <= R <= cache_rows) position p lives in cell p % R.
 *
 * Two launches on one stream:
 *   attn_part_k    grid (max_splits, n_kv_head, m), 256 threads. A block owns one key range of one
 *                  kv head and the G query heads that share it. Tiles of 32 keys, online softmax;
 *                  one partial (max, sum, weighted V) per query head goes to `part`.
 *   attn_combine_k grid (n_head, m), 256 threads (one per head dimension). Merges the partials
 *                  of the active splits in index order, divides, applies the gate, writes out.
 * kv_len is read from device memory when the kernels run, so one captured graph serves every
 * position. The key ranges follow from kv_len, the token index t and window alone (split_plan), so
 * the two kernels agree and the grid never changes. There is no float atomic and every reduction has a fixed order.
 * A call whose kv_len is outside [1, cache_rows - (m - 1)] writes NaN to out.
 */
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>
#include <atomic>
#include <cstdlib>

#include "abi.h"
#include "resident/attn_decode.h"
#include "resident/attn_decode_mma.cuh"
#include "resident/env_switch.cuh"
#include "resident/kv_decode_primitives.cuh"
#include "resident/multi_row.h"
#include "device.h"


namespace {

using kv_decode::h2f;
using kv_decode::reduce16;
using kv_decode::reduce8;
using kv_decode::warp_max_a;
using kv_decode::warp_sum_a;

constexpr int kTile = 32;        // keys per tile; also the granule of a key range
constexpr int kMaxM = 16;
constexpr int kMaxSplits = 128;  // one thread per split in the combine statistics step

struct Args {
    const float *q;          // [m][n_head][D] f32
    const float *proj;       // NULL (no gate) or [m][ld] f32; head h's gate is at h * 2 * D + D
    const __half *k_cache;   // [cache_rows][n_kv_head][D] fp16
    const __half *v_cache;
    const int *kv_len;       // device word: keys visible to token 0; token t sees kv_len + t
    float *part;
    float *out;              // [m][n_head * D] f32
    int ld, m, n_head, n_kv_head, cache_rows, max_splits, min_keys;
    int window, ring;        // 0: all positions / linear rows; else last `window` positions / cell p % ring
    float scale;
    const float *sinks = nullptr;  // private launch args only; the external ABI is unchanged
    // The many-rows entry: row t of the launch is one token of its own sequence (m rows, one token
    // each); rows[t] holds that sequence's fp16 planes (k_codes and v_codes name the K and V planes
    // [cache_rows][n_kv_head][D]) and its step block. Null for every other launch.
    const inference_cuda_kv_row *rows = nullptr;
};

// The planes and the visible-key word of one grid row: the launch's own for a single sequence
// (token t sees kv_len + t keys), the row table's for the many-rows entry (row t sees the kv_len
// word of its own step block, 8 bytes in, and nothing else).
struct RowView {
    const __half *k_cache;
    const __half *v_cache;
    int kv_len;
    int rows;  // cache rows of this row's planes
};

template <bool kMany>
__device__ inline RowView row_of(const Args &a, int t) {
    if constexpr (kMany) {
        const inference_cuda_kv_row &r = a.rows[t];
        return {(const __half *)r.k_codes, (const __half *)r.v_codes,
                *(const int *)((const char *)r.step + INFERENCE_CUDA_STEP_KV_LEN_OFFSET),
                (int)r.cells};
    } else {
        return {a.k_cache, a.v_cache, *a.kv_len, a.cache_rows};
    }
}

// Key range plan from the number of keys alone. n_split splits of `chunk` keys (a multiple of the
// tile) cover n_keys; split s owns [s * chunk, min(n_keys, (s + 1) * chunk)). Only n_active
// splits hold keys; the other blocks of the grid exit.
__device__ inline void split_plan(int n_keys, int max_splits, int min_keys, int &chunk,
                                  int &n_active) {
    const int want = (n_keys + min_keys - 1) / min_keys;
    const int n_split = min(max(want, 1), max_splits);
    chunk = (((n_keys + n_split - 1) / n_split) + kTile - 1) / kTile * kTile;
    n_active = (n_keys + chunk - 1) / chunk;
}

// kv_len must leave room for the m tokens in a linear cache; a ring takes any positive length.
// Otherwise both kernels treat the call as invalid.
template <bool kMany>
__device__ inline bool kv_ok(const Args &a, int kv_len, int cache_rows) {
    // A many-rows launch appends one token per row, so a linear cache needs no headroom.
    return kv_len >= 1 && (a.ring > 0 ? kv_len < (1 << 30) : kv_len <= cache_rows - (kMany ? 0 : a.m - 1));
}

// Visible keys of token t: the last min(n_keys, window) positions. first = position of key 0.
__device__ inline void visible(const Args &a, int n_keys, int &first, int &count) {
    count = a.window > 0 ? min(n_keys, a.window) : n_keys;
    first = n_keys - count;
}

// Cache row of the i-th visible key.
__device__ inline int cache_row(const Args &a, int first, int i) {
    return a.ring > 0 ? (first + i) % a.ring : first + i;
}

// 128 registers (launch bound 2 blocks per SM) measured faster than 155 with one block per SM.
template <int D, int G, bool kMany = false>
__global__ void __launch_bounds__(256, G == 8 ? 2 : 1) attn_part_k(Args a) {
    constexpr int NCH = D / 128;  // NCH chunks of 4 dims per lane: 8 dims (D 256) or 4 (D 128)
    static_assert(D == 128 || D == 256, "head_dim 128 or 256");
    static_assert(G == 8 || G == 16, "8 or 16 query heads per kv head");
    __shared__ float s_sc[G][kTile + 1];  // scores of the tile, head-major, padded
    __shared__ __align__(16) float s_p[kTile][G];  // read as float4 in phase 3; probabilities, key-major so a key's 8 are contiguous
    __shared__ float s_corr[G];
    const int s = blockIdx.x, kvh = blockIdx.y, t = blockIdx.z;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const RowView rw = row_of<kMany>(a, t);
    const int kv_len = rw.kv_len;
    if (!kv_ok<kMany>(a, kv_len, rw.rows)) {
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
    const size_t row_stride = (size_t)a.n_kv_head * D;

    // This lane's dims are 4 * lane .. +3, and for D 256 also 128 + 4 * lane .. +3. q is pre-scaled once.
    float4 qv[G][NCH];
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
        // V of this tile, one dimension per thread, issued first so its latency overlaps the scores.
        // With D 128 only threads 0..127 own a dimension; the others take part in the barriers only.
        const bool own = tid < D;
        unsigned short vr[kTile];
        const unsigned short *vcol =
            reinterpret_cast<const unsigned short *>(rw.v_cache) + (size_t)kvh * D + tid;
#pragma unroll
        for (int j = 0; j < kTile; ++j) {
            vr[j] = own && j < nvalid ? vcol[(size_t)cache_row(a, first, base + j) * row_stride] : (unsigned short)0;
        }
        // Phase 1: scores. Warp w scores keys w, w + 8, w + 16, w + 24 of the tile.
#pragma unroll
        for (int i = 0; i < kTile / 8; ++i) {
            const int j = warp + 8 * i;
            if (j < nvalid) {
                const __half *kr = rw.k_cache + (size_t)cache_row(a, first, base + j) * row_stride + (size_t)kvh * D;
                float kf[4 * NCH];
#pragma unroll
                for (int c = 0; c < NCH; ++c) {
                    const uint2 k4 = *reinterpret_cast<const uint2 *>(kr + 128 * c + 4 * lane);
                    kf[4 * c] = h2f(k4.x & 0xffffu); kf[4 * c + 1] = h2f(k4.x >> 16);
                    kf[4 * c + 2] = h2f(k4.y & 0xffffu); kf[4 * c + 3] = h2f(k4.y >> 16);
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
        // Phase 2: online softmax statistics, warp w for head w (G 8) or for heads 2w and 2w + 1
        // (G 16: one head per half of the warp; a head's SEG lanes cover the tile's 2 * SEG keys,
        // so every head sees every key).
        {
            constexpr int HPW = G / 8;       // heads per warp
            constexpr int SEG = 32 / HPW;    // lanes per head
            const int head2 = warp * HPW + lane / SEG;
            const int key = lane % SEG;
            const float sc0 = key < nvalid ? s_sc[head2][key] : -INFINITY;
            const float sc1 = key + SEG < nvalid ? s_sc[head2][key + SEG] : -INFINITY;
            float m_new = fmaxf(m_run, fmaxf(sc0, sc1));
#pragma unroll
            for (int o = SEG / 2; o > 0; o >>= 1) {
                // The running maximum is shuffled, not a score: a lane's scores alone would
                // cover only its own values and its five partners.
                m_new = fmaxf(m_new, __shfl_xor_sync(0xffffffffu, m_new, o));
            }
            const float p0 = key < nvalid ? expf(sc0 - m_new) : 0.f;
            const float p1 = key + SEG < nvalid ? expf(sc1 - m_new) : 0.f;
            const float corr = expf(m_run - m_new);
            float psum = p0 + p1;
#pragma unroll
            for (int o = SEG / 2; o > 0; o >>= 1) psum += __shfl_xor_sync(0xffffffffu, psum, o);
            l_run = l_run * corr + psum;
            m_run = m_new;
            s_p[key][head2] = p0;
            if constexpr (G == 16) {
                s_p[key + SEG][head2] = p1;
            }
            if (lane % SEG == 0) {
                s_corr[head2] = corr;
            }
        }
        __syncthreads();
        // Phase 3: acc[g] (dimension tid of head g) += p[g][j] * V[j][tid].
#pragma unroll
        for (int g = 0; g < G; ++g) {
            acc[g] *= s_corr[g];
        }
#pragma unroll
        for (int j = 0; j < kTile; ++j) {
            const float v = h2f(vr[j]);
#pragma unroll
            for (int q = 0; q < G / 4; ++q) {
                const float4 pa = *reinterpret_cast<const float4 *>(&s_p[j][4 * q]);
                acc[4 * q] = fmaf(pa.x, v, acc[4 * q]);
                acc[4 * q + 1] = fmaf(pa.y, v, acc[4 * q + 1]);
                acc[4 * q + 2] = fmaf(pa.z, v, acc[4 * q + 2]);
                acc[4 * q + 3] = fmaf(pa.w, v, acc[4 * q + 3]);
            }
        }
    }
    // Partial of (token t, kv head, split s): all stats first, then all accumulators.
    const size_t cell = ((size_t)t * a.n_kv_head + kvh) * a.max_splits + s;
    const size_t n_cells = (size_t)a.m * a.n_kv_head * a.max_splits;
    float *ml = a.part + cell * G * 2;
    float *ac = a.part + n_cells * G * 2 + cell * G * D;
    if (lane % (32 / (G / 8)) == 0) {
        const int head2 = warp * (G / 8) + lane / (32 / (G / 8));
        ml[head2 * 2] = m_run;
        ml[head2 * 2 + 1] = l_run;
    }
    if (tid < D) {
#pragma unroll
        for (int g = 0; g < G; ++g) {
            ac[(size_t)g * D + tid] = acc[g];
        }
    }
}

template <int D, int G>
__global__ void __launch_bounds__(fifi_attn_mma::kMmaThreads, D == 128 ? 3 : 2)
attn_part_mma_k(Args a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int kv_len = *a.kv_len;
    if (!kv_ok<false>(a, kv_len, a.cache_rows)) {
        return;
    }
    int batch_first, dummy_cnt;
    visible(a, kv_len, batch_first, dummy_cnt);
    const int batch_end = kv_len + a.m - 1;
    int chunk, n_active;
    split_plan(batch_end - batch_first, a.max_splits, a.min_keys, chunk, n_active);
    const int kvh = (int)blockIdx.y;
    const size_t row_stride = (size_t)a.n_kv_head * D;
    const auto load_kv = [&](__half (&ks)[fifi_attn_mma::kMmaChunk][fifi_attn_mma::DecodeMmaSmem<D>::kLD],
                             __half (&vs)[fifi_attn_mma::kMmaChunk][fifi_attn_mma::DecodeMmaSmem<D>::kLD],
                             int base, int p_end, int tid) {
        constexpr int kVecsPerRow = D / 8;
        constexpr int kTotalVecs = fifi_attn_mma::kMmaChunk * kVecsPerRow;
        for (int idx = tid; idx < kTotalVecs; idx += fifi_attn_mma::kMmaThreads) {
            const int cell = idx / kVecsPerRow;
            const int d8 = (idx - cell * kVecsPerRow) * 8;
            const int pos = base + cell;
            const bool in_bounds = pos < p_end;
            const size_t row = in_bounds ? (size_t)(a.ring > 0 ? (pos % a.ring) : pos) : 0u;
            const size_t off = row * row_stride + (size_t)kvh * D + (size_t)d8;
            const int bytes = in_bounds ? 16 : 0;
            inference::mma::cp_async16(inference::mma::smem_addr(&ks[cell][d8]), a.k_cache + off, bytes);
            inference::mma::cp_async16(inference::mma::smem_addr(&vs[cell][d8]), a.v_cache + off, bytes);
        }
        inference::mma::cp_async_commit();
        inference::mma::cp_async_wait_all();
    };
    fifi_attn_mma::attn_decode_mma_part_impl<D, G>(
        a.q, a.part, a.m, a.n_head, a.n_kv_head, a.max_splits, kv_len, a.window,
        batch_first, batch_end, chunk, n_active, a.scale, load_kv);
#else
    (void)a;
    __trap();
#endif /* defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 */
}

// Element of the projection row that holds the gate of (token t, head h, dimension d).
template <int D>
__device__ inline size_t gate_index(const Args &a, int t, int h, int d) {
    const size_t row = (size_t)t * a.ld;
    return row + (size_t)h * 2 * D + D + d;
}

template <int D, int G, bool kMany = false, bool kBatchSplit = false>
__global__ void __launch_bounds__(D) attn_combine_k(Args a) {
    __shared__ float s_w[kMaxSplits], s_l[kMaxSplits], s_red[D / 32];
    const int h = blockIdx.x, t = blockIdx.y, d = threadIdx.x;
    const int kvh = h / G, g = h % G;
    float *o = a.out + ((size_t)t * a.n_head + h) * D + d;
    const RowView rw = row_of<kMany>(a, t);
    const int kv_len = rw.kv_len;
    if (!kv_ok<kMany>(a, kv_len, rw.rows)) {
        *o = __int_as_float(0x7fc00000);  // NaN: the caller's non-finite check ends the job
        return;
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
    if (a.sinks != nullptr) {
        M = fmaxf(M, a.sinks[h]);
    }
    if (d < n_active) {
        if constexpr (kBatchSplit) {
            s_w[d] = (ms == -INFINITY) ? 0.f : expf(ms - M);
        } else {
            s_w[d] = expf(ms - M);
        }
    }
    __syncthreads();
    // The zero-value sink enters the denominator once, not once per split; no QK scaling.
    float L = a.sinks == nullptr ? 0.f : expf(a.sinks[h] - M);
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
                          : 1.f / (1.f + expf(-a.proj[gate_index<D>(a, t, h, d)]));
    *o = (A / L) * sig;
}

bool aligned_to(const void *p, size_t n) { return ((uintptr_t)p % n) == 0; }

bool valid(const inference_cuda_attn_decode_args *a) {
    if (a == NULL || a->q == NULL || a->k_cache == NULL || a->v_cache == NULL ||
        a->kv_len == NULL || a->part == NULL || a->out == NULL) {
        return false;
    }
    const bool d_ok = a->head_dim == 128 || a->head_dim == 256;
    const bool gate_ok = a->proj == NULL ? true : a->ld >= a->n_head * 2 * a->head_dim;
    // A ring needs a window, must hold the window plus the m - 1 later tokens of the batch, and
    // must fit in the cache: cache_row() returns a row below ring. 64-bit sum: window may be INT_MAX.
    const bool ring_fits = a->ring <= a->cache_rows;
    const bool ring_ok = a->window >= 0 && a->ring >= 0 &&
                         (a->ring == 0 || (a->window > 0 && ring_fits &&
                                           (long long)a->ring >= (long long)a->window + a->m - 1));
    const bool scale_ok = a->scale > 0.f && a->scale < 1e30f;
    return d_ok && gate_ok && ring_ok && a->m >= 1 && a->m <= kMaxM && a->n_kv_head >= 1 &&
           a->n_kv_head <= 64 && (a->n_head == a->n_kv_head * 8 || a->n_head == a->n_kv_head * 16) &&
           a->cache_rows >= 1 &&
           a->max_splits >= 1 && a->max_splits <= kMaxSplits && a->min_keys >= kTile &&
           a->min_keys % kTile == 0 && a->min_keys <= (1 << 20) &&
           scale_ok && aligned_to(a->q, 16) && (a->proj == NULL || aligned_to(a->proj, 4)) &&
           aligned_to(a->k_cache, 16) && aligned_to(a->v_cache, 16) && aligned_to(a->kv_len, 4) &&
           aligned_to(a->part, 16) && aligned_to(a->out, 4);
}

bool mma_enabled() {
    static const bool enabled = fifi_cuda_env::parse_default_off_named(
        "FIFI_CUDA_ATTN_DECODE_MMA", std::getenv("FIFI_CUDA_ATTN_DECODE_MMA"));
    return enabled;
}

bool device_supports_mma_sm80() {
    static std::atomic<int> cap[64];  // 0 unknown, 1 supported, -1 unsupported
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void)cudaGetLastError();
        return false;
    }
    const int cached = cap[dev].load(std::memory_order_acquire);
    if (cached != 0) {
        return cached > 0;
    }
    int major = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    const int ok = (major >= 8) ? 1 : -1;
    cap[dev].store(ok, std::memory_order_release);
    return ok > 0;
}

template <int D, int G>
void ensure_mma_max_shared_carveout() {
    static std::atomic<int> carved[64];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void)cudaGetLastError();
        return;
    }
    if (carved[dev].load(std::memory_order_acquire) != 0) {
        return;
    }
    const cudaError_t err = cudaFuncSetAttribute(
        reinterpret_cast<const void *>(attn_part_mma_k<D, G>),
        cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    if (err == cudaSuccess) {
        carved[dev].store(1, std::memory_order_release);
        return;
    }
    (void)cudaGetLastError();
    if (err != cudaErrorStreamCaptureUnsupported && err != cudaErrorStreamCaptureInvalidated) {
        carved[dev].store(-1, std::memory_order_release);
    }
}

template <int D, int G, bool kMany = false>
Failure enqueue(const Args &a, cudaStream_t s) {
    Failure failure;
    if constexpr (!kMany) {
        if (a.m >= 2 && mma_enabled() && device_supports_mma_sm80()) {
            if constexpr (D == 256) {
                ensure_mma_max_shared_carveout<D, G>();
            }
            const int n_tiles = (a.m * G + fifi_attn_mma::kMmaRows - 1) / fifi_attn_mma::kMmaRows;
            attn_part_mma_k<D, G><<<dim3(a.max_splits, a.n_kv_head, n_tiles),
                                    fifi_attn_mma::kMmaThreads, 0, s>>>(a);
            failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
            if (failure.ok()) {
                attn_combine_k<D, G, false, true><<<dim3(a.n_head, a.m), D, 0, s>>>(a);
                failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
            }
            return failure;
        }
    }
    attn_part_k<D, G, kMany><<<dim3(a.max_splits, a.n_kv_head, a.m), 256, 0, s>>>(a);
    failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
    if (failure.ok()) {
        attn_combine_k<D, G, kMany, false><<<dim3(a.n_head, a.m), D, 0, s>>>(a);
        failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
    }
    return failure;
}

}  // namespace

// Floats of `part` for the rule above; the Rust side pins the same numbers.
extern "C" size_t inference_cuda_attn_decode_part_floats(int m, int n_kv_head, int group,
                                                         int head_dim, int max_splits) {
    return (size_t)m * n_kv_head * max_splits * group * (2 + head_dim);
}

static int launch_decode(const inference_cuda_attn_decode_args *in,
    const float *sinks, void *stream, int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (!valid(in) || (sinks != nullptr && !aligned_to(sinks, sizeof(float)))) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        const Args a = {(const float *)in->q, (const float *)in->proj,
                        (const __half *)in->k_cache, (const __half *)in->v_cache,
                        (const int *)in->kv_len, (float *)in->part, (float *)in->out,
                        in->ld, in->m, in->n_head, in->n_kv_head, in->cache_rows,
                        in->max_splits, in->min_keys, in->window, in->ring, in->scale, sinks};
        const cudaStream_t s = (cudaStream_t)stream;
        const bool wide = in->n_head == in->n_kv_head * 16;
        const Failure failure =
            in->head_dim == 128 ? (wide ? enqueue<128, 16>(a, s) : enqueue<128, 8>(a, s))
                                : (wide ? enqueue<256, 16>(a, s) : enqueue<256, 8>(a, s));
        report_stage(out_stage, failure.stage);
        return (int)failure.err;
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

extern "C" int inference_cuda_attn_decode_launch(const inference_cuda_attn_decode_args *in,
    void *stream, int *out_stage) {
    return launch_decode(in, nullptr, stream, out_stage);
}

extern "C" int inference_cuda_attn_decode_sinks_launch(const inference_cuda_attn_decode_args *in,
    const float *sinks, void *stream, int *out_stage) {
    if (sinks == nullptr) {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        return INFERENCE_CUDA_INVALID_ARGUMENT;
    }
    return launch_decode(in, sinks, stream, out_stage);
}

// The many-rows entry: n rows, each the single token of a sequence of its own (multi_row.h). The
// part scratch is laid out as for m = n tokens, row t in the slot token t has in a single launch.
extern "C" int inference_cuda_attn_decode_multi_launch(
    const inference_cuda_attn_decode_multi_args *in, void *stream, int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (in == NULL || stream == NULL || in->q == NULL || in->rows == NULL || in->part == NULL ||
            in->out == NULL || in->n < 1 || in->n > INFERENCE_CUDA_MULTI_ROW_MAX) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        // The shared rules of the single entry, on a stand-in whose kv_len word is any non-null
        // address and whose planes are placeholders of the right alignment.
        inference_cuda_attn_decode_args shape = {};
        shape.q = in->q;
        shape.proj = in->proj;
        // Stand-ins for the checks of the single entry: q has its 16-byte alignment, and the row
        // table stands for the kv_len word.
        shape.k_cache = shape.v_cache = in->q;
        shape.kv_len = in->rows;
        shape.part = in->part;
        shape.out = in->out;
        shape.ld = in->ld;
        shape.m = 1;  // one token per row: no look-ahead headroom
        shape.n_head = in->n_head;
        shape.n_kv_head = in->n_kv_head;
        shape.head_dim = in->head_dim;
        shape.cache_rows = in->cache_rows;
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
        a.cache_rows = in->cache_rows;
        a.max_splits = in->max_splits;
        a.min_keys = in->min_keys;
        a.window = in->window;
        a.ring = in->ring;
        a.scale = in->scale;
        a.rows = in->rows;
        const cudaStream_t s = (cudaStream_t)stream;
        const bool wide = in->n_head == in->n_kv_head * 16;
        const Failure failure =
            in->head_dim == 128 ? (wide ? enqueue<128, 16, true>(a, s) : enqueue<128, 8, true>(a, s))
                                : (wide ? enqueue<256, 16, true>(a, s) : enqueue<256, 8, true>(a, s));
        report_stage(out_stage, failure.stage);
        return (int)failure.err;
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}
