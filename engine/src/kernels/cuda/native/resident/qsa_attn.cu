// The sparse attention of Qwen3.8 Flash-Next QSA (see resident/qsa_attn.h). The split kernel
// runs one block per (kv head, split, token) with one warp per query head of the group: the
// split's attended positions go through shared memory 32 at a time, fp16 keys and values in
// 16-byte loads, and each warp keeps an online softmax (max, sum, 8 partial values per lane).
// The same kernel is instantiated for f32 caches (qsa_attn.h's kv_f32): 16 rows at a time, for
// the same shared memory, and no widening.
// The combine kernel merges the splits per (head, token) and applies the sigmoid output gate.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <stddef.h>
#include <stdint.h>

#include "abi.h"
#include "device.h"
#include "resident/qsa_attn.h"

namespace {

constexpr int kMaxM = 32768;
constexpr int kHead = 256;
constexpr int kLaneDims = kHead / 32;
constexpr int kTile = 32;
constexpr int kTileF32 = kTile / 2;  // f32 elements: the same shared memory as kTile f16 rows
constexpr int kMaxGroup = 32;
constexpr int kMaxKvHeads = 64;
constexpr int kMaxRatio = 64;
constexpr int kMaxBudget = 1 << 24;
constexpr int kMaxSplits = 128;
constexpr int kMaxRows = (1 << 30) - 1;
constexpr int kPartStride = kHead + 2;
constexpr int kStatusBits = 4;  // INFERENCE_CUDA_STATUS_INVALID_STEP_STATE of step_params.h

bool aligned(const void *p, size_t a) { return (uintptr_t)p % a == 0; }

struct Span {
    const void *p;
    size_t bytes;
};

bool apart(const Span &a, const Span &b) {
    if (a.p == NULL || b.p == NULL) return true;
    const uintptr_t x = (uintptr_t)a.p, y = (uintptr_t)b.p;
    return x <= y ? a.bytes <= y - x : b.bytes <= x - y;
}

bool shape_ok(const inference_cuda_qsa_attn_args &a) {
    if (a.n_kv_head < 1 || a.n_kv_head > kMaxKvHeads || a.n_head < a.n_kv_head ||
        a.n_head % a.n_kv_head != 0 || a.n_head / a.n_kv_head > kMaxGroup) {
        return false;
    }
    return a.m >= 1 && a.m <= kMaxM && a.rows >= 1 && a.rows <= kMaxRows && a.ratio >= 1 &&
           a.ratio <= kMaxRatio &&
           a.budget_blocks >= 1 && a.budget_blocks <= kMaxBudget && a.max_splits >= 1 &&
           a.max_splits <= kMaxSplits && (long long)a.ld >= (long long)a.n_head * 2 * kHead &&
           std::isfinite(a.scale) && (a.kv_f32 == 0 || a.kv_f32 == 1);
}

bool valid(const inference_cuda_qsa_attn_args &a, void *stream) {
    if (stream == NULL || a.q == NULL || a.proj == NULL || a.k_cache == NULL ||
        a.v_cache == NULL || a.chosen == NULL || a.part == NULL || a.out == NULL || !shape_ok(a)) {
        return false;
    }
    const void *wide[] = {a.q, a.k_cache, a.v_cache};
    for (const void *p : wide) {
        if (!aligned(p, 16)) return false;
    }
    const void *narrow[] = {a.proj, a.chosen, a.pos, a.part, a.out, a.status};
    for (const void *p : narrow) {
        if (p != NULL && !aligned(p, 4)) return false;
    }
    const size_t f = 4, m = (size_t)a.m, heads = (size_t)a.n_head;
    const size_t cache = (size_t)a.rows * a.n_kv_head * kHead * (a.kv_f32 ? 4 : 2);
    const size_t proj = ((m - 1) * a.ld + heads * 2 * kHead) * f;
    const Span written[] = {{a.part, m * heads * a.max_splits * kPartStride * f},
                            {a.out, m * heads * kHead * f},
                            {a.status, f}};
    const Span read[] = {{a.q, m * heads * kHead * f},
                         {a.proj, proj},
                         {a.k_cache, cache},
                         {a.v_cache, cache},
                         {a.chosen, m * a.budget_blocks * f},
                         {a.pos, f}};
    for (int i = 0; i < 3; ++i) {
        for (int j = i + 1; j < 3; ++j) {
            if (!apart(written[i], written[j])) return false;
        }
        for (const Span &r : read) {
            if (!apart(written[i], r)) return false;
        }
    }
    return true;
}

struct AttnArgs {
    const float *q, *proj;
    const void *k, *v;  // the caches: __half, or float when kv_f32 is set
    const int *chosen, *pos;
    float *part, *out;
    int *status;
    int ld, n_head, n_kv, rows, ratio, budget, splits, pos0, m;
    float scale;
};

/* The attended positions of token t: `count` of them, the chosen blocks' first. ok is false
 * for every token when the chunk's positions do not fit the cache. */
struct Window {
    bool ok;
    int blocks, take, count;
    const int *chosen;
};

__device__ Window window_of(const AttnArgs &a, int t) {
    const long long first = a.pos != NULL ? (long long)*a.pos : (long long)a.pos0;
    Window w{first >= 0 && first + a.m <= a.rows, 0, 0, 0, a.chosen + (size_t)t * a.budget};
    if (!w.ok) return w;
    const long long p = first + t;
    w.blocks = (int)((p + 1) / a.ratio);
    w.take = w.blocks < a.budget ? w.blocks : a.budget;
    w.count = w.take * a.ratio + (int)(p + 1 - (long long)w.blocks * a.ratio);
    return w;
}

/* The cache row of attended entry j, or -1 when its chosen block is not a completed block. */
__device__ int row_of(const AttnArgs &a, const Window &w, int j) {
    const int chosen_end = w.take * a.ratio;
    if (j >= chosen_end) return w.blocks * a.ratio + (j - chosen_end);
    const int b = w.chosen[j / a.ratio];
    return b >= 0 && b < w.blocks ? b * a.ratio + j % a.ratio : -1;
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ void widen(const __half *src, float *dst) {
    const uint4 raw = *reinterpret_cast<const uint4 *>(src);
    const __half2 *h2 = reinterpret_cast<const __half2 *>(&raw);
#pragma unroll
    for (int i = 0; i < kLaneDims / 2; ++i) {
        const float2 f2 = __half22float2(h2[i]);
        dst[2 * i] = f2.x;
        dst[2 * i + 1] = f2.y;
    }
}

/* The f32 caches need no widening: eight floats in two 16-byte loads. */
__device__ __forceinline__ void widen(const float *src, float *dst) {
    const float4 *f4 = reinterpret_cast<const float4 *>(src);
    const float4 a = f4[0], b = f4[1];
    dst[0] = a.x, dst[1] = a.y, dst[2] = a.z, dst[3] = a.w;
    dst[4] = b.x, dst[5] = b.y, dst[6] = b.z, dst[7] = b.w;
}

/* The staged cache rows: keys and values of Rows rows in the element type T. */
template <class T, int Rows>
struct Tiles {
    T k[Rows][kHead];
    T v[Rows][kHead];
    int rows[Rows];
    int bad;
};

/* Stages the cache rows of entries t0 .. t0 + n - 1 for kv head g; a bad entry stages zeros
 * and marks the block. Every thread of the block calls it. One step moves eight elements: 16
 * bytes of f16, 32 of f32. */
template <class T, int Rows>
__device__ void stage(const AttnArgs &a, const Window &w, int g, int t0, int n, Tiles<T, Rows> &s) {
    if (threadIdx.x < Rows) {
        const int r = threadIdx.x < n ? row_of(a, w, t0 + threadIdx.x) : -1;
        if (threadIdx.x < n && r < 0) s.bad = 1;
        s.rows[threadIdx.x] = r;
    }
    __syncthreads();
    constexpr int kChunks = kHead / 8;
    constexpr int kWords = 8 * sizeof(T) / 16;
    for (int i = threadIdx.x; i < 2 * n * kChunks; i += blockDim.x) {
        const bool is_v = i >= n * kChunks;
        const int rest = is_v ? i - n * kChunks : i;
        const int entry = rest / kChunks, c = rest % kChunks;
        const int r = s.rows[entry];
        uint4 *dst = reinterpret_cast<uint4 *>((T *)(is_v ? s.v[entry] : s.k[entry]) + c * 8);
        if (r < 0) {
#pragma unroll
            for (int w4 = 0; w4 < kWords; ++w4) dst[w4] = make_uint4(0u, 0u, 0u, 0u);
            continue;
        }
        const uint4 *src = reinterpret_cast<const uint4 *>(
            (const T *)(is_v ? a.v : a.k) + ((size_t)r * a.n_kv + g) * kHead + c * 8);
#pragma unroll
        for (int w4 = 0; w4 < kWords; ++w4) dst[w4] = src[w4];
    }
    __syncthreads();
}

// One block per (kv head, split, token), group * 32 threads, warp w = query head g * group + w.
// T is the cache element: __half with kTile staged rows, float with kTileF32.
template <class T, int Rows>
__global__ void __launch_bounds__(kMaxGroup * 32) qsa_attn_split_k(AttnArgs a) {
    __shared__ __align__(16) Tiles<T, Rows> s;
    const int g = blockIdx.x, split = blockIdx.y, t = blockIdx.z;
    const int group = a.n_head / a.n_kv;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int h = g * group + warp;
    const size_t th = (size_t)t * a.n_head + h;
    const Window w = window_of(a, t);
    if (!w.ok) return;
    const int per = (w.count + a.splits - 1) / a.splits;
    const int lo = split * per;
    const int hi = lo + per < w.count ? lo + per : w.count;
    float q[kLaneDims], acc[kLaneDims];
    const float4 *q4 = reinterpret_cast<const float4 *>(a.q + th * kHead + lane * kLaneDims);
    const float4 qa = q4[0], qb = q4[1];
    q[0] = qa.x, q[1] = qa.y, q[2] = qa.z, q[3] = qa.w;
    q[4] = qb.x, q[5] = qb.y, q[6] = qb.z, q[7] = qb.w;
#pragma unroll
    for (int i = 0; i < kLaneDims; ++i) acc[i] = 0.0f;
    float m = -INFINITY, l = 0.0f;
    if (threadIdx.x == 0) s.bad = 0;
    __syncthreads();
    for (int t0 = lo; t0 < hi; t0 += Rows) {
        const int n = hi - t0 < Rows ? hi - t0 : Rows;
        stage(a, w, g, t0, n, s);
        for (int j = 0; j < n; ++j) {
            if (s.rows[j] < 0) continue;
            float k[kLaneDims], v[kLaneDims];
            widen(&s.k[j][lane * kLaneDims], k);
            float dot = 0.0f;
#pragma unroll
            for (int i = 0; i < kLaneDims; ++i) dot += q[i] * k[i];
            const float score = warp_sum(dot) * a.scale;
            const float m_new = fmaxf(m, score);
            const float carry = expf(m - m_new);
            const float e = expf(score - m_new);
            widen(&s.v[j][lane * kLaneDims], v);
            l = l * carry + e;
#pragma unroll
            for (int i = 0; i < kLaneDims; ++i) acc[i] = acc[i] * carry + e * v[i];
            m = m_new;
        }
        __syncthreads();
    }
    float *part = a.part + (th * a.splits + split) * kPartStride;
    if (lane == 0) {
        part[0] = s.bad ? __int_as_float(0x7fc00000) : m;
        part[1] = l;
    }
#pragma unroll
    for (int i = 0; i < kLaneDims; ++i) part[2 + lane * kLaneDims + i] = acc[i];
}

/* The two-zone donor variant (#644, S3). Every structure and kernel below is additive: the
 * existing args, split and combine kernels stay unchanged. */
struct DonorArgs {
    const float *q, *proj;
    const void *k_own, *v_own, *k_donor, *v_donor;
    const int *chosen, *pos;
    float *part, *part_donor, *donor_out, *out;
    int *status;
    int ld, n_head, n_kv, own_rows, donor_rows, ratio, budget, splits, pos0, window, sink, ring, m;
    float scale;
    int use_adapter;
};

/* The entry list of token t: own entries first, then donor entries from `chosen` blocks.
 * A negative first position is poisoned through ok. */
struct DonorWindow {
    bool ok;
    int p, pinned, first, own_count, donor_count, donor_end, blocks;
    const int *chosen;
};

__device__ DonorWindow donor_window_of(const DonorArgs &a, int t) {
    const long long first_pos = a.pos != NULL ? (long long)*a.pos : (long long)a.pos0;
    DonorWindow w{first_pos >= 0, 0, 0, 0, 0, 0, 0, 0, a.chosen + (size_t)t * a.budget};
    if (!w.ok) return w;
    const long long p = first_pos + t;
    const int window = a.window > 1 ? a.window : 1;
    w.p = (int)p;
    w.pinned = a.sink < p + 1 ? a.sink : (int)(p + 1);
    const long long first = p + 1 - window;
    w.first = first > w.pinned ? (int)first : w.pinned;
    const long long tail = p + 1 - w.first;
    w.own_count = w.pinned + (int)(tail > 0 ? tail : 0);
    w.donor_end = w.p - window;
    w.blocks = w.donor_end >= a.sink ? w.donor_end / a.ratio + 1 : 0;
    w.donor_count = (w.blocks < a.budget ? w.blocks : a.budget) * a.ratio;
    return w;
}

/* zone: 0 own, 1 donor, -1 poison (bad chosen block), -2 skip (outside the donor zone). */
struct DonorEntry {
    int row, zone;
};

__device__ DonorEntry donor_entry_of(const DonorArgs &a, const DonorWindow &w, int j) {
    if (j < w.own_count) {
        if (j < w.pinned) return {j, 0};
        const int p = w.first + (j - w.pinned);
        return {a.sink + (p - a.sink) % a.ring, 0};
    }
    const int d = j - w.own_count;
    const int b = w.chosen[d / a.ratio];
    if (b < 0 || b >= a.donor_rows / a.ratio) return {0, -1};
    const int p = b * a.ratio + d % a.ratio;
    if (p < a.sink || p > w.donor_end) return {0, -2};
    return {p, 1};
}

template <class T, int Rows>
struct DonorTiles {
    T k[Rows][kHead];
    T v[Rows][kHead];
    int rows[Rows];
    int zone[Rows];
    int bad;
};

template <class T, int Rows>
__device__ void stage_donor(const DonorArgs &a, const DonorWindow &w, int g, int t0, int n,
                            DonorTiles<T, Rows> &s) {
    if (threadIdx.x < Rows) {
        int row = -1, zone = -2;
        if (threadIdx.x < n) {
            const DonorEntry e = donor_entry_of(a, w, t0 + threadIdx.x);
            row = e.row;
            zone = e.zone;
            if (zone == -1) atomicExch((unsigned int *)&s.bad, 1);
        }
        s.rows[threadIdx.x] = row;
        s.zone[threadIdx.x] = zone;
    }
    __syncthreads();
    constexpr int kChunks = kHead / 8;
    constexpr int kWords = 8 * sizeof(T) / 16;
    for (int i = threadIdx.x; i < 2 * n * kChunks; i += blockDim.x) {
        const bool is_v = i >= n * kChunks;
        const int rest = is_v ? i - n * kChunks : i;
        const int entry = rest / kChunks, c = rest % kChunks;
        const int r = s.rows[entry], zone = s.zone[entry];
        uint4 *dst = reinterpret_cast<uint4 *>((T *)(is_v ? s.v[entry] : s.k[entry]) + c * 8);
        if (r < 0) {
#pragma unroll
            for (int w4 = 0; w4 < kWords; ++w4) dst[w4] = make_uint4(0u, 0u, 0u, 0u);
            continue;
        }
        const void *cache =
            zone == 0 ? (is_v ? a.v_own : a.k_own) : (is_v ? a.v_donor : a.k_donor);
        const uint4 *src = reinterpret_cast<const uint4 *>(
            (const T *)cache + ((size_t)r * a.n_kv + g) * kHead + c * 8);
#pragma unroll
        for (int w4 = 0; w4 < kWords; ++w4) dst[w4] = src[w4];
    }
    __syncthreads();
}

struct Softmax {
    float m, l, acc[kLaneDims];
};

__device__ __forceinline__ void softmax_push(Softmax &s, const float *q, const float *k,
                                             const float *v, float scale) {
    float dot = 0.0f;
#pragma unroll
    for (int i = 0; i < kLaneDims; ++i) dot += q[i] * k[i];
    const float score = warp_sum(dot) * scale;
    const float m_new = fmaxf(s.m, score);
    const float carry = expf(s.m - m_new);
    const float e = expf(score - m_new);
    s.l = s.l * carry + e;
#pragma unroll
    for (int i = 0; i < kLaneDims; ++i) s.acc[i] = s.acc[i] * carry + e * v[i];
    s.m = m_new;
}

// One block per (kv head, split, token), group * 32 threads, warp w = query head g * group + w.
// The own accumulator scores raw q against the consumer plane, the donor accumulator scores raw
// q against the donor plane. use_adapter == 1 is reserved for S3d and poisons until it lands.
template <class T, int Rows>
__global__ void __launch_bounds__(kMaxGroup * 32) qsa_donor_split_k(DonorArgs a) {
    __shared__ __align__(16) DonorTiles<T, Rows> s;
    const int g = blockIdx.x, split = blockIdx.y, t = blockIdx.z;
    const int group = a.n_head / a.n_kv;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int h = g * group + warp;
    const size_t th = (size_t)t * a.n_head + h;
    const DonorWindow w = donor_window_of(a, t);
    const int count = w.ok ? w.own_count + w.donor_count : 0;
    const int per = (count + a.splits - 1) / a.splits;
    const int lo = split * per, hi = lo + per < count ? lo + per : count;
    float q[kLaneDims], qd[kLaneDims];
    const float4 *q4 = reinterpret_cast<const float4 *>(a.q + th * kHead + lane * kLaneDims);
    const float4 qa = q4[0], qb = q4[1];
    q[0] = qa.x, q[1] = qa.y, q[2] = qa.z, q[3] = qa.w;
    q[4] = qb.x, q[5] = qb.y, q[6] = qb.z, q[7] = qb.w;
#pragma unroll
    for (int i = 0; i < kLaneDims; ++i) qd[i] = q[i];
    Softmax own{-INFINITY, 0.0f, {}}, donor{-INFINITY, 0.0f, {}};
    if (threadIdx.x == 0) s.bad = (w.ok && a.use_adapter == 0) ? 0 : 1;
    __syncthreads();
    for (int t0 = lo; t0 < hi; t0 += Rows) {
        const int n = hi - t0 < Rows ? hi - t0 : Rows;
        stage_donor(a, w, g, t0, n, s);
        for (int j = 0; j < n; ++j) {
            const int zone = s.zone[j];
            if (zone < 0) continue;
            float k[kLaneDims], v[kLaneDims];
            widen(&s.k[j][lane * kLaneDims], k);
            widen(&s.v[j][lane * kLaneDims], v);
            if (zone == 0) softmax_push(own, q, k, v, a.scale);
            else softmax_push(donor, qd, k, v, a.scale);
        }
        __syncthreads();
    }
    const float nan = __int_as_float(0x7fc00000);
    float *po = a.part + (th * a.splits + split) * kPartStride;
    float *pd = a.part_donor + (th * a.splits + split) * kPartStride;
    if (lane == 0) {
        po[0] = s.bad ? nan : own.m;
        po[1] = own.l;
        pd[0] = s.bad ? nan : donor.m;
        pd[1] = donor.l;
    }
#pragma unroll
    for (int i = 0; i < kLaneDims; ++i) {
        po[2 + lane * kLaneDims + i] = own.acc[i];
        pd[2 + lane * kLaneDims + i] = donor.acc[i];
    }
}

template __global__ void qsa_donor_split_k<__half, kTile>(DonorArgs);
template __global__ void qsa_donor_split_k<float, kTileF32>(DonorArgs);

// One block per (query head, token), one thread per value. Merges the donor split partials.
__global__ void __launch_bounds__(kHead) qsa_donor_reduce_k(DonorArgs a) {
    const int h = blockIdx.x, t = blockIdx.y, d = threadIdx.x;
    const size_t th = (size_t)t * a.n_head + h;
    const float nan = __int_as_float(0x7fc00000);
    float top = -INFINITY;
    bool poisoned = false;
    for (int sp = 0; sp < a.splits; ++sp) {
        const float *p = a.part_donor + (th * a.splits + sp) * kPartStride;
        if (p[0] != p[0]) poisoned = true;
        top = fmaxf(top, p[0]);
    }
    float *dst = a.donor_out + th * kPartStride;
    if (poisoned) {
        dst[d] = nan;
        if (d == kHead - 1) {
            dst[kHead] = nan;
            dst[kPartStride - 1] = nan;
        }
        if (a.status != NULL && h == 0 && d == 0) atomicOr(a.status, kStatusBits);
        return;
    }
    float sum = 0.0f, value = 0.0f;
    for (int sp = 0; sp < a.splits; ++sp) {
        const float *p = a.part_donor + (th * a.splits + sp) * kPartStride;
        if (p[1] > 0.0f) {
            const float w = expf(p[0] - top);
            sum += p[1] * w;
            value += p[2 + d] * w;
        }
    }
    const bool empty = !(sum > 0.0f);
    dst[d] = empty ? 0.0f : value / sum;
    if (d == kHead - 1) {
        dst[kHead] = empty ? -INFINITY : top + logf(sum);
        dst[kPartStride - 1] = sum;
    }
}

// One block per (query head, token), one thread per value. Merges the own splits with donor_out.
__global__ void __launch_bounds__(kHead) qsa_donor_combine_k(DonorArgs a) {
    const int h = blockIdx.x, t = blockIdx.y, d = threadIdx.x;
    const size_t th = (size_t)t * a.n_head + h;
    const float nan = __int_as_float(0x7fc00000);
    float top = -INFINITY;
    bool poisoned = false;
    for (int sp = 0; sp < a.splits; ++sp) {
        const float *p = a.part + (th * a.splits + sp) * kPartStride;
        if (p[0] != p[0]) poisoned = true;
        top = fmaxf(top, p[0]);
    }
    const float *don = a.donor_out + th * kPartStride;
    if (don[kPartStride - 1] != don[kPartStride - 1]) poisoned = true;
    float *out = a.out + th * kHead + d;
    if (poisoned) {
        *out = nan;
        if (a.status != NULL && h == 0 && d == 0) atomicOr(a.status, kStatusBits);
        return;
    }
    float sum = 0.0f, value = 0.0f;
    for (int sp = 0; sp < a.splits; ++sp) {
        const float *p = a.part + (th * a.splits + sp) * kPartStride;
        if (p[1] > 0.0f) {
            const float w = expf(p[0] - top);
            sum += p[1] * w;
            value += p[2 + d] * w;
        }
    }
    const float own_lse = top + logf(sum);
    float merged = value / sum;
    if (don[kPartStride - 1] > 0.0f) {
        const float donor_lse = don[kHead];
        const float lse_top = fmaxf(donor_lse, own_lse);
        const float wd = expf(donor_lse - lse_top), wo = expf(own_lse - lse_top);
        merged = (wd * don[d] + wo * merged) / (wd + wo);
    }
    const float gate = a.proj[(size_t)t * a.ld + (size_t)h * 2 * kHead + kHead + d];
    *out = merged * (1.0f / (1.0f + expf(-gate)));
}

// One block per (query head, token), one thread per value.
__global__ void __launch_bounds__(kHead) qsa_attn_combine_k(AttnArgs a) {
    const int h = blockIdx.x, t = blockIdx.y, d = threadIdx.x;
    const size_t th = (size_t)t * a.n_head + h;
    const Window w = window_of(a, t);
    bool poisoned = !w.ok;
    float top = -INFINITY;
    for (int sp = 0; !poisoned && sp < a.splits; ++sp) {
        const float m = a.part[(th * a.splits + sp) * kPartStride];
        poisoned = m != m;
        top = fmaxf(top, m);
    }
    float *out = a.out + th * kHead + d;
    if (poisoned) {
        *out = __int_as_float(0x7fc00000);
        if (a.status != NULL && h == 0 && d == 0) atomicOr(a.status, kStatusBits);
        return;
    }
    float sum = 0.0f, value = 0.0f;
    for (int sp = 0; sp < a.splits; ++sp) {
        const float *part = a.part + (th * a.splits + sp) * kPartStride;
        if (part[1] > 0.0f) {
            const float f = expf(part[0] - top);
            sum += part[1] * f;
            value += part[2 + d] * f;
        }
    }
    const float gate = a.proj[(size_t)t * a.ld + (size_t)h * 2 * kHead + kHead + d];
    *out = value / sum * (1.0f / (1.0f + expf(-gate)));
}

}  // namespace

extern "C" int inference_cuda_qsa_attn_launch(const inference_cuda_qsa_attn_args *args,
                                              void *stream, int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (args == NULL || !valid(*args, stream)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        const inference_cuda_qsa_attn_args &x = *args;
        const AttnArgs a{(const float *)x.q,      (const float *)x.proj,  x.k_cache,
                         x.v_cache,                (const int *)x.chosen, (const int *)x.pos,
                         (float *)x.part,         (float *)x.out,         (int *)x.status,
                         x.ld,                    x.n_head,               x.n_kv_head,
                         x.rows,                  x.ratio,                x.budget_blocks,
                         x.max_splits,            x.pos0,                 x.m,
                         x.scale};
        const cudaStream_t s = (cudaStream_t)stream;
        const int group = x.n_head / x.n_kv_head;
        Failure failure;
        const dim3 split_grid(x.n_kv_head, x.max_splits, x.m);
        if (x.kv_f32) {
            qsa_attn_split_k<float, kTileF32><<<split_grid, group * 32, 0, s>>>(a);
        } else {
            qsa_attn_split_k<__half, kTile><<<split_grid, group * 32, 0, s>>>(a);
        }
        failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
        if (failure.err == cudaSuccess) {
            qsa_attn_combine_k<<<dim3(x.n_head, x.m), kHead, 0, s>>>(a);
            failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
        }
        report_stage(out_stage, failure.stage);
        return (int)failure.err;
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

bool shape_ok_donor(const inference_cuda_qsa_donor_args &a) {
    if (a.n_kv_head < 1 || a.n_kv_head > kMaxKvHeads || a.n_head < a.n_kv_head ||
        a.n_head % a.n_kv_head != 0 || a.n_head / a.n_kv_head > kMaxGroup) {
        return false;
    }
    const int window = a.window > 1 ? a.window : 1;
    return a.m >= 1 && a.m <= kMaxM && a.donor_rows >= 1 && a.donor_rows <= kMaxRows &&
           a.ratio >= 1 && a.ratio <= kMaxRatio && a.ratio <= window + 1 &&
           a.budget_blocks >= 1 && a.budget_blocks <= kMaxBudget && a.max_splits >= 1 &&
           a.max_splits <= kMaxSplits && a.window >= 0 && a.sink >= 0 && a.ring >= 1 &&
           (long long)a.ring >= (long long)window + a.m - 1 &&
           (long long)a.own_rows == (long long)a.sink + a.ring &&
           (long long)a.own_rows <= kMaxRows &&
           (long long)a.ld >= (long long)a.n_head * 2 * kHead && std::isfinite(a.scale) &&
           (a.kv_f32 == 0 || a.kv_f32 == 1) && a.use_adapter == 0;
}

bool valid_donor(const inference_cuda_qsa_donor_args &a, void *stream) {
    if (stream == NULL || a.q == NULL || a.proj == NULL || a.k_own == NULL || a.v_own == NULL ||
        a.k_donor == NULL || a.v_donor == NULL || a.chosen == NULL || a.part == NULL ||
        a.part_donor == NULL || a.donor_out == NULL || a.out == NULL || !shape_ok_donor(a)) {
        return false;
    }
    const void *wide[] = {a.q, a.k_own, a.v_own, a.k_donor, a.v_donor};
    for (const void *p : wide) {
        if (!aligned(p, 16)) return false;
    }
    const void *narrow[] = {a.proj,   a.chosen, a.pos,    a.part,
                            a.part_donor, a.donor_out, a.out, a.status};
    for (const void *p : narrow) {
        if (p != NULL && !aligned(p, 4)) return false;
    }
    const size_t f = 4, m = (size_t)a.m, heads = (size_t)a.n_head;
    const size_t elem = a.kv_f32 ? 4 : 2;
    const size_t own_cache = (size_t)a.own_rows * a.n_kv_head * kHead * elem;
    const size_t donor_cache = (size_t)a.donor_rows * a.n_kv_head * kHead * elem;
    const size_t proj = ((m - 1) * (size_t)a.ld + heads * 2 * kHead) * f;
    const Span written[] = {{a.part, m * heads * a.max_splits * kPartStride * f},
                            {a.part_donor, m * heads * a.max_splits * kPartStride * f},
                            {a.donor_out, m * heads * kPartStride * f},
                            {a.out, m * heads * kHead * f},
                            {a.status, f}};
    const Span read[] = {{a.q, m * heads * kHead * f},
                         {a.proj, proj},
                         {a.k_own, own_cache},
                         {a.v_own, own_cache},
                         {a.k_donor, donor_cache},
                         {a.v_donor, donor_cache},
                         {a.chosen, m * a.budget_blocks * f},
                         {a.pos, f}};
    for (int i = 0; i < 5; ++i) {
        for (int j = i + 1; j < 5; ++j) {
            if (!apart(written[i], written[j])) return false;
        }
        for (const Span &r : read) {
            if (!apart(written[i], r)) return false;
        }
    }
    return true;
}

extern "C" int inference_cuda_qsa_donor_launch(const inference_cuda_qsa_donor_args *args,
                                               void *stream, int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (args == NULL || !valid_donor(*args, stream)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        const inference_cuda_qsa_donor_args &x = *args;
        const DonorArgs a{(const float *)x.q,     (const float *)x.proj, x.k_own,
                          x.v_own,                x.k_donor,             x.v_donor,
                          (const int *)x.chosen, (const int *)x.pos,    (float *)x.part,
                          (float *)x.part_donor, (float *)x.donor_out,  (float *)x.out,
                          (int *)x.status,       x.ld,                  x.n_head,
                          x.n_kv_head,           x.own_rows,            x.donor_rows,
                          x.ratio,               x.budget_blocks,       x.max_splits,
                          x.pos0,                x.window,              x.sink,
                          x.ring,                x.m,                   x.scale,
                          x.use_adapter};
        const cudaStream_t s = (cudaStream_t)stream;
        const int group = x.n_head / x.n_kv_head;
        Failure failure;
        const dim3 split_grid(x.n_kv_head, x.max_splits, x.m);
        if (x.kv_f32) {
            qsa_donor_split_k<float, kTileF32><<<split_grid, group * 32, 0, s>>>(a);
        } else {
            qsa_donor_split_k<__half, kTile><<<split_grid, group * 32, 0, s>>>(a);
        }
        failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
        if (failure.err == cudaSuccess) {
            qsa_donor_reduce_k<<<dim3(x.n_head, x.m), kHead, 0, s>>>(a);
            failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
        }
        if (failure.err == cudaSuccess) {
            qsa_donor_combine_k<<<dim3(x.n_head, x.m), kHead, 0, s>>>(a);
            failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
        }
        report_stage(out_stage, failure.stage);
        return (int)failure.err;
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}
